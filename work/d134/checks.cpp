#include "mocks.hpp"
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <string>
#include "reduce3.hpp"
using namespace hmrt;
static long checks=0, fails=0;
#define CHECK(x) do{ ++checks; if(!(x)){ ++fails; if(fails<=30) std::fprintf(stderr,"FAIL %s:%d: %s\n",__FILE__,__LINE__,#x); } }while(0)
static uint32_t fb(float f){ return std::bit_cast<uint32_t>(f); }
static bool same_f(float a,float b){ return fb(a)==fb(b); }

struct Rng { uint64_t state; explicit Rng(uint64_t s):state(s?s:0x9e3779b97f4a7c15ULL){} uint64_t next(); double uniform01(); };
uint64_t Rng::next(){ uint64_t z=(state+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31); }
double Rng::uniform01(){ return double(next()>>11)*0x1.0p-53; }
void build_distribution(const float* logits,int n,float t,uint32_t top_k,float top_p,std::vector<double>&p){
    p.assign(n,0.0); if(n<=0) return;
    if(!(t>0.f)){ int best=0; for(int i=1;i<n;++i) if(logits[i]>logits[best]) best=i; p[best]=1.0; return; }
    double inv=1.0/std::max(double(t),1e-5); double mx=double(logits[0])*inv;
    for(int i=1;i<n;++i) mx=std::max(mx,double(logits[i])*inv);
    std::vector<int> ord(n); for(int i=0;i<n;++i) ord[i]=i;
    std::stable_sort(ord.begin(),ord.end(),[&](int a,int b){ double va=double(logits[a])*inv,vb=double(logits[b])*inv; if(va!=vb) return va>vb; return a<b; });
    int keep=n; if(top_k>0 && int(top_k)<(int)keep) keep=int(top_k); if(keep<1) keep=1;
    std::vector<double> e(keep); double sum=0;
    for(int i=0;i<keep;++i){ int id=ord[i]; e[i]=std::exp(double(logits[id])*inv-mx); sum+=e[i]; }
    if(top_p>0.f && top_p<1.f){ double cum=0; int cut=0; for(int i=0;i<keep;++i){ cum+=e[i]/sum; cut=i+1; if(cum>=top_p) break; } keep=std::max(cut,1); sum=0; for(int i=0;i<keep;++i) sum+=e[i]; }
    if(!(sum>0)){ p[ord[0]]=1.0; return; }
    for(int i=0;i<keep;++i) p[ord[i]]=e[i]/sum;
}
uint32_t sample_distribution(const std::vector<double>&p,Rng&rng){
    double total=0; for(double x:p) total+=x; if(!(total>0)) return 0;
    double u=rng.uniform01()*total, acc=0; uint32_t last=0;
    for(size_t i=0;i<p.size();++i){ if(p[i]>0) last=i; acc+=p[i]; if(u<acc) return i; }
    return last;
}
#include "src_extract.inc"

static int owner_of(uint32_t id,const uint32_t off[3],const uint32_t rows[3]){
    for(int r=0;r<3;++r) if(id>=off[r] && id-off[r]<rows[r]) return r; return -1;
}
inline void split32_extents_pub(int dim,int out[3]){ int blocks=dim/32, base=blocks/3, rem=blocks%3; for(int r=0;r<3;++r) out[r]=(base+(r<rem?1:0))*32; }
static void prod_split(uint32_t off[3],uint32_t rows[3]){
    int e[3]; split32_extents_pub(kVocab,e); off[0]=0; off[1]=e[0]; off[2]=e[0]+e[1]; for(int r=0;r<3;++r) rows[r]=e[r];
}

static void dense_reduce_actual(const float *a,const float *b,const float *c,float *out,size_t n){
    reduce3(a,b,c,out,n);
}

// ---------------- canonical exactness vs actual transport reduce3 ----------------
static void test_canonical(){
    struct E { float v; uint32_t b; } vals[] = {
        {0.f,0},{ -0.f,0x80000000u },{1.f,0x3f800000u},{-1.f,0xbf800000u},
        {std::numeric_limits<float>::infinity(),0x7f800000u},
        {-std::numeric_limits<float>::infinity(),0xff800000u},
        {std::numeric_limits<float>::quiet_NaN(),0x7fc00000u},
        {std::bit_cast<float>(0x7fa00001u),0x7fa00001u}, // sNaN payload
        {std::bit_cast<float>(0xffa12345u),0xffa12345u},
        {std::bit_cast<float>(0x7fc0beefu),0x7fc0beefu},
        {std::bit_cast<float>(0x00000001u),1u}, {std::bit_cast<float>(0x80000001u),0x80000001u},
        {1.17549435e-38f,0x00800000u}, {-1e-45f,0x80000001u},
    };
    size_t n=std::size(vals);
    // actual transport reduce3 processes in 16-float AVX512 blocks then scalar tail. Build N=33
    // repeating patterns with zeros in two ranks and v in one rank, matching greedy ownership.
    const size_t N=33;
    std::vector<float> a(N),b(N),c(N),out(N);
    for(size_t off=0;off<N;off+=16){
        for(int r=0;r<3;++r) for(size_t i=0;i<std::min<size_t>(16,N-off);++i){
            auto &x=vals[(off+i)%n]; a[off+i]=(r==0)?x.v:0.f; b[off+i]=(r==1)?x.v:0.f; c[off+i]=(r==2)?x.v:0.f;
        }
    }
    dense_reduce_actual(a.data(),b.data(),c.data(),out.data(),N);
    for(size_t i=0;i<N;++i){
        auto &x=vals[i%n]; int owner=int(i%3);
        float got=dspine2_greedy_canonical(x.v,owner);
        CHECK(fb(got)==fb(out[i]));
        // also all other owners match the dense vector's pattern built above at same position
        for(int r=0;r<3;++r){
            std::vector<float> aa(17),bb(17),cc(17),oo(17);
            for(size_t z=0;z<17;++z){ aa[z]=(r==0)?x.v:0.f; bb[z]=(r==1)?x.v:0.f; cc[z]=(r==2)?x.v:0.f; }
            dense_reduce_actual(aa.data(),bb.data(),cc.data(),oo.data(),17);
            CHECK(fb(dspine2_greedy_canonical(x.v,r))==fb(oo[3]));
        }
    }
    // -0 must become +0; sNaN quieted with payload/sign; all bits checked above.
    printf("canonical: %zu values x3 owners vs transport reduce3(N=%zu) bits OK\n",n,N);
}

// ---------------- full tail scenario simulator ----------------
struct StepIds { std::vector<uint32_t> ids; std::vector<float> val[3]; };
struct Scenario {
    uint32_t bs=1,k=1024; uint8_t target_k[16]{}; bool compact=true;
    float temperature=1.f,top_p=1.f; uint32_t top_k=0; uint64_t seed=123;
    uint32_t off[3]{0,43104,86208},rows[3]{43104,43104,43072};
    bool head_local_diff=false;
    uint32_t eff=8;
    std::vector<StepIds> steps;
    int mode=0; uint32_t seedv=1;
    double min_cum=0.0; bool greedy=true;
};
static float edge_value(int step,int b,int c,int r,uint32_t id){
    uint32_t h=(uint32_t(step)*0x9e3779b9u ^ uint32_t(b)*0x85ebca6bu ^ uint32_t(c)*0xc2b2ae35u ^ uint32_t(r)*0x27d4eb2fu);
    h^=h>>16; h*=0x7feb352du; h^=h>>15;
    int kind=(id==UINT32_MAX)?3:int(h%32);
    switch(kind){
        case 0: return -0.0f;
        case 1: return 0.0f;
        case 2: return std::bit_cast<float>(0x7fa00001u+(h&0xffu));
        case 3: return std::bit_cast<float>(0xffa00001u+(h&0xffu));
        case 4: return std::bit_cast<float>(0x7fc00042u+(h&0xfu));
        case 5: return std::bit_cast<float>(0xffc00077u);
        case 6: return INFINITY;
        case 7: return -INFINITY;
        case 8: return 0x1p-149f;
        case 9: return -0x1p-126f;
    }
    return float(int((h>>8)%2001)-1000)*0.00390625f + float(c%17)*1e-4f;
}
static Scenario make_scenario(uint32_t bs,uint32_t eff,uint32_t seed,bool compact,int mode,bool greedy=true,double mincum=0){
    Scenario s; s.bs=bs; s.k=1024; s.compact=compact; s.mode=mode; s.seedv=seed; s.eff=eff; s.greedy=greedy; s.min_cum=mincum;
    for(uint32_t b=0;b<bs;++b){ uint32_t cnt=1+((seed*7u+b*3u+(seed>>2))%8u); if(eff==8) cnt=8; s.target_k[b]=(uint8_t)cnt; }
    s.steps.resize(8);
    Rng rng(seed*9973u+11u);
    for(uint32_t j=1;j<eff;++j){
        auto &st=s.steps[j]; st.ids.resize(size_t(bs)*1024);
        for(int r=0;r<3;++r) st.val[r].resize(size_t(bs)*1024);
        for(uint32_t b=0;b<bs;++b) for(uint32_t c=0;c<1024;++c){
            size_t idx=size_t(b)*1024+c; uint32_t u=rng.next(),id;
            uint32_t mod=(mode==2)?(u%11u):(u%97u);
            if(mod==0) id=UINT32_MAX;
            else if(mod==1) id=0x80000000u+(u%7u);
            else if(mod<=3) id=u%uint32_t(kVocab);
            else { int rr=int(u%3u); uint32_t off=s.off[rr],rows=s.rows[rr];
                if(mode==2) id = (rr==0)? off+((u>>8)%17u) : (rr==1)? off+rows-1-((u>>8)%19u) : off+((u>>8)%std::min<uint32_t>(rows,29u));
                else id = off+((u>>8)%rows);
            }
            if(c<3 && b==0 && j==1) id=s.off[c%3]+c;
            if(c==3 && b==0 && j==1) id=s.off[0]+s.rows[0]-1;
            if(c==4 && b==0 && j==1) id=s.off[1];
            if(mode==0 && c==5 && b==0 && j==1){ id=s.off[2]+s.rows[2]-1; }
            st.ids[idx]=id;
            for(int r=0;r<3;++r) st.val[r][idx]=edge_value(j,b,c,r,id);
        }
    }
    return s;
}
struct RankRun {
    Engine e; SeqState seq[16];
    std::vector<uint32_t> step_ids=std::vector<uint32_t>(16*8*1024);
    std::vector<float> host=std::vector<float>(16*1024);
    std::vector<float> tx=std::vector<float>(16*1024);
    std::vector<float> pending=std::vector<float>(16*1024);
    std::vector<uint32_t> out_toks; std::vector<double> out_probs;
    std::vector<std::array<uint32_t,16>> drafts_hist;
};
static void write_scores(const Scenario&sc,uint32_t rank,uint32_t j,const uint32_t*ids,float*dst){
    const uint32_t bs=sc.bs; const float*vals=sc.steps[j].val[rank].data();
    if(sc.compact){
        std::memset(dst,0,size_t(bs)*1024*4);
        for(uint32_t b=0;b<bs;++b) if(j<sc.target_k[b]) for(uint32_t c=0;c<1024;++c)
            if(ids[size_t(b)*1024+c]>=(uint32_t)kVocab) dst[size_t(b)*1024+c]=-INFINITY;
        for(uint32_t b=0;b<bs;++b) if(j<sc.target_k[b]) for(uint32_t c=0;c<1024;++c){
            uint32_t id=ids[size_t(b)*1024+c];
            if(id<(uint32_t)kVocab && owner_of(id,sc.off,sc.rows)==(int)rank) dst[size_t(b)*1024+c]=vals[size_t(b)*1024+c];
        }
    } else {
        for(size_t i=0;i<size_t(bs)*1024;++i){
            uint32_t id=ids[i];
            if(id>=(uint32_t)kVocab) dst[i]=-INFINITY;
            else if(owner_of(id,sc.off,sc.rows)==(int)rank) dst[i]=vals[i];
            else dst[i]=0.f;
        }
    }
}
static void run_rank(RankRun&rr,const Scenario&sc,uint32_t rank,bool candidate,bool delayed,bool sync_mutant){
    auto &e=rr.e; e=Engine{}; e.cfg.rank=rank; set_links(e,rank);
    e.rdma_zero_copy=true; e.w.head_off=sc.off[rank]; e.w.head_rows=sc.rows[rank];
    if(rank==0 && sc.head_local_diff) e.w.head_rows=sc.rows[0]+1;
    e.dspine2_step_scores_pin=rr.host.data();
    for(int b=0;b<16;++b){ rr.seq[b]=SeqState{}; rr.seq[b].sp={sc.temperature,sc.top_p,sc.top_k,sc.seed,0,1,0}; rr.seq[b].seq_id=100+b; }
    rr.out_toks.clear(); rr.out_probs.clear(); rr.drafts_hist.clear();
    const uint32_t bs=sc.bs,k=sc.k;
    uint32_t active_mask=0; for(uint32_t b=0;b<bs;++b) if(1u<sc.target_k[b]) active_mask|=1u<<b;
    Dspine2GreedyHeadView &greedy_head=e.dspine2_greedy_head;
    Dspine2GreedyTailPlan plan; bool greedy_gather=false, owner=false;
    struct StepAgree { uint32_t active_mask; uint32_t toks[16]; uint32_t greedy_digest; };
    double cum_prob[16]{}, step_probs[16]{};
    for(uint32_t b=0;b<bs;++b){ cum_prob[b]=1.0; step_probs[b]=1.0; }
    StepAgree local_agree{};
    // Step 0 scores replicated across ranks (merged Pass1); use deterministic values with edge cases
    std::vector<float> s0(size_t(bs)*k);
    std::vector<uint32_t> s0_ids(size_t(bs)*k);
    for(uint32_t b=0;b<bs;++b) for(uint32_t c=0;c<k;++c){
        int kind=(int)((b*7+c*3+sc.seedv)%41);
        s0[size_t(b)*k+c]= (kind==0)?-0.f : (kind==1)?std::bit_cast<float>(0x7f800000u) : float(((c*37+b*11+sc.seedv*5)%997)-498)*0.01f;
        s0_ids[size_t(b)*k+c]=uint32_t((b*131u+c*17u+sc.seedv*19u)%kVocab);
    }
    hm_engine_status_t sel_st=HM_ENGINE_OK;
    for(uint32_t b=0;b<bs;++b){
        auto &seq=rr.seq[b]; seq.pending_q_sparse.clear(); if(!sc.greedy) seq.pending_q_sparse.resize(sc.target_k[b]);
        uint32_t tok=0; double p=1.0;
        sel_st=dspine2_select_token(e,seq,s0_ids.data()+size_t(b)*k,s0.data()+size_t(b)*k,k,sc.greedy,7,0,
            sc.greedy?nullptr:&seq.pending_q_sparse[0],&tok,(sc.greedy&&sc.min_cum>0)?&p:nullptr);
        CHECK(sel_st==HM_ENGINE_OK);
        local_agree.toks[b]=tok; seq.pending_draft_count=1; seq.pending_q_deterministic=sc.greedy; step_probs[b]=p;
    }
    if(sc.greedy && sc.min_cum>0 && sel_st==HM_ENGINE_OK){
        for(uint32_t b=0;b<bs;++b) if(active_mask&(1u<<b)){ if(0>=sc.target_k[b]){active_mask&=~(1u<<b);continue;} cum_prob[b]*=step_probs[b]; if(1u>=sc.target_k[b] || cum_prob[b]<sc.min_cum) active_mask&=~(1u<<b); }
    }
    local_agree.active_mask=active_mask;
    auto agree_exchange=[&](uint32_t status,const StepAgree&pay,uint32_t owner_rank,StepAgree&out)->hm_engine_status_t{
        hm_rdma_inline_exchange_t ex{}; ex.length=4+sizeof(StepAgree);
        std::memcpy(ex.local,&status,4); std::memcpy(ex.local+4,&pay,sizeof(StepAgree));
        auto st=exchange_inline(e,ex,0); if(st!=HM_ENGINE_OK) return st;
        uint32_t codes[3]={status,0,0}; for(int p=0;p<2;++p) std::memcpy(&codes[p+1],ex.peer[p],4);
        std::sort(codes,codes+3); for(uint32_t c:codes) if(c!=0) return hm_engine_status_t(c);
        if(rank==owner_rank) out=pay;
        else { int link=e.fabric.peer_link[owner_rank]; if(link<0||link>=HM_RDMA_LINKS) return HM_ENGINE_E_PROTOCOL;
               std::memcpy(&out,ex.peer[link]+4,sizeof(out)); }
        return HM_ENGINE_OK;
    };
    StepAgree agreed=local_agree;
    hm_engine_status_t ast=agree_exchange(uint32_t(sel_st),local_agree,0,agreed);
    CHECK(ast==HM_ENGINE_OK);
    if(ast!=HM_ENGINE_OK) return;
    {
        uint32_t allowed=0; for(uint32_t b=0;b<bs;++b) if(1u<sc.target_k[b]) allowed|=1u<<b;
        CHECK((agreed.active_mask&~allowed)==0);
        active_mask=agreed.active_mask;
        for(uint32_t b=0;b<bs;++b){ CHECK(agreed.toks[b]<(uint32_t)kVocab); rr.seq[b].pending_drafts[0]=agreed.toks[b]; }
    }
    uint32_t eff=0; for(uint32_t b=0;b<bs;++b) eff=std::max<uint32_t>(eff,sc.target_k[b]);
    // Production: early return before agree_head if eff<=1 or active_mask==0
    if(!(eff<=1u || !active_mask)){
        if(candidate && sc.greedy){
            auto gst=dspine2_greedy_agree_head(e); CHECK(gst==HM_ENGINE_OK); if(gst!=HM_ENGINE_OK) return;
            greedy_gather=dspine2_greedy_gather_eligible(greedy_head,e,bs,k);
            if(!greedy_gather) { /* fallback stock */ }
        }
        for(uint32_t j=1;j<eff && active_mask;++j){
            const uint32_t ran_mask=active_mask;
            const uint32_t*ids=sc.steps[j].ids.data();
            for(uint32_t b=0;b<bs;++b) std::memcpy(rr.step_ids.data()+size_t(j-1)*bs*k+size_t(b)*k,ids+size_t(b)*k,k*4);
            float*local_dense=(candidate&&greedy_gather)?rr.host.data():rr.tx.data();
            // launch score kernel: asynchronous writes into pending buffer
            write_scores(sc,rank,j,ids,rr.pending.data());
            if(delayed && sc.compact) std::memset(local_dense,0,size_t(bs)*k*4); // host memset before kernel completes
            if(!delayed) std::memcpy(local_dense,rr.pending.data(),size_t(bs)*k*4);
            if(candidate && greedy_gather){
                if(sync_mutant) { if(delayed) std::memcpy(local_dense,rr.pending.data(),size_t(bs)*k*4); }
                auto gst=dspine2_greedy_gather_step(e,greedy_head,rr.step_ids.data()+size_t(j-1)*bs*k,
                    bs,k,j,ran_mask,sc.target_k,local_dense,rr.host.data(),plan,owner);
                CHECK(gst==HM_ENGINE_OK); if(gst!=HM_ENGINE_OK) return;
                CHECK(owner==(rank==0));
            } else {
                // F32HostReduction::finish: sync producer, pad zeros, transport reduce3, copy host
                if(delayed) std::memcpy(local_dense,rr.pending.data(),size_t(bs)*k*4);
                W().dense_src[rank]=local_dense;
                W().bar.wait();
                dense_reduce_actual(W().dense_src[0],W().dense_src[1],W().dense_src[2],rr.host.data(),size_t(bs)*k);
                W().bar.wait();
            }
            bool owner_decides=!(candidate&&greedy_gather) || rank==0;
            local_agree={};
            hm_engine_status_t step_sel=HM_ENGINE_OK;
            local_agree.greedy_digest=(candidate&&greedy_gather)?dspine2_greedy_layout_digest(plan,greedy_head):0u;
            for(uint32_t b=0;b<bs;++b){
                if(j>=sc.target_k[b] || !(ran_mask&(1u<<b))) continue;
                auto &seq=rr.seq[b];
                if(owner_decides){
                    uint32_t tok=0; double p=1.0;
                    auto st2=dspine2_select_token(e,seq,rr.step_ids.data()+size_t(j-1)*bs*k+size_t(b)*k,rr.host.data()+size_t(b)*k,
                        k,sc.greedy,7,j,sc.greedy?nullptr:&seq.pending_q_sparse[j],&tok,(sc.greedy&&sc.min_cum>0)?&p:nullptr);
                    if(st2!=HM_ENGINE_OK){ step_sel=st2; break; }
                    local_agree.toks[b]=tok; step_probs[b]=p;
                    if(!sc.greedy && j+1u>=sc.target_k[b]) active_mask&=~(1u<<b);
                }
                seq.pending_draft_count=j+1u; seq.pending_q_deterministic=sc.greedy;
            }
            if(sc.greedy && step_sel==HM_ENGINE_OK && owner_decides){
                if(sc.min_cum>0){
                    for(uint32_t b=0;b<bs;++b){ if(!(active_mask&(1u<<b))) continue;
                        if(j>=sc.target_k[b]){ active_mask&=~(1u<<b); continue; }
                        cum_prob[b]*=step_probs[b];
                        if(j+1u>=sc.target_k[b] || cum_prob[b]<sc.min_cum) active_mask&=~(1u<<b);
                    }
                } else for(uint32_t b=0;b<bs;++b) if(j+1u>=sc.target_k[b]) active_mask&=~(1u<<b);
            }
            local_agree.active_mask=active_mask;
            agreed=local_agree;
            ast=agree_exchange(uint32_t(step_sel),local_agree,0,agreed);
            CHECK(ast==HM_ENGINE_OK); if(ast!=HM_ENGINE_OK) return;
            uint32_t allowed=0; for(uint32_t b=0;b<bs;++b) if((ran_mask&(1u<<b)) && j+1u<sc.target_k[b]) allowed|=1u<<b;
            CHECK((agreed.active_mask&~allowed)==0);
            if(candidate&&greedy_gather) CHECK(agreed.greedy_digest==local_agree.greedy_digest);
            for(uint32_t b=0;b<bs;++b){
                if(j>=sc.target_k[b] || !(ran_mask&(1u<<b))) continue;
                CHECK(agreed.toks[b]<(uint32_t)kVocab);
                rr.seq[b].pending_drafts[j]=agreed.toks[b];
                if(rank==0){ rr.out_toks.push_back(agreed.toks[b]); if(sc.greedy&&sc.min_cum>0) rr.out_probs.push_back(step_probs[b]); }
            }
            active_mask=agreed.active_mask;
            if(rank==0){ std::array<uint32_t,16>a{}; for(int b=0;b<16;++b) a[b]=b<(int)bs?rr.seq[b].pending_draft_count:0; rr.drafts_hist.push_back(a); }
        }
    }
}
static void run_variant(const Scenario&sc,bool candidate,bool delayed,bool sync_mutant,std::array<RankRun,3>&rr){
    W().reset_counters();
    std::thread t0(run_rank,std::ref(rr[0]),std::cref(sc),0u,candidate,delayed,sync_mutant);
    std::thread t1(run_rank,std::ref(rr[1]),std::cref(sc),1u,candidate,delayed,sync_mutant);
    std::thread t2(run_rank,std::ref(rr[2]),std::cref(sc),2u,candidate,delayed,sync_mutant);
    t0.join(); t1.join(); t2.join();
}
static bool same_seq(const RankRun&a,const RankRun&b,const Scenario&sc){
    for(uint32_t i=0;i<sc.bs;++i){
        const auto &s=a.seq[i],&t=b.seq[i];
        if(s.pending_draft_count!=t.pending_draft_count) return false;
        if(s.pending_q_deterministic!=t.pending_q_deterministic) return false;
        for(uint32_t d=0;d<s.pending_draft_count;++d) if(s.pending_drafts[d]!=t.pending_drafts[d]) return false;
        if(s.pending_q_sparse.size()!=t.pending_q_sparse.size()) return false;
        for(size_t q=0;q<s.pending_q_sparse.size();++q){
            const auto&A=s.pending_q_sparse[q],&B=t.pending_q_sparse[q];
            if(A.count!=B.count) return false;
            if(std::memcmp(A.ids,B.ids,4*A.count)) return false;
            if(std::memcmp(A.probs,B.probs,8*A.count)) return false;
        }
    }
    return true;
}

static void test_bits(){
    uint32_t off[3],rows[3]; prod_split(off,rows);
    unsigned cases=0, floats=0;
    for(bool compact:{true,false}) for(uint32_t seed:{1u,7u,12u}){
        Scenario sc=make_scenario(3,8,seed,compact,seed%2,true,0.0);
        std::memcpy(sc.off,off,sizeof(off)); std::memcpy(sc.rows,rows,sizeof(rows));
        if(seed==12){ sc.off[0]=86208;sc.rows[0]=43072;sc.off[1]=0;sc.rows[1]=43104;sc.off[2]=43104;sc.rows[2]=43104; }
        for(uint32_t j=1;j<=7;++j){
            uint32_t ran_mask = (seed==7 && j>=4)? 0x2u : ((seed==1)?0x3u:0x5u);
            ran_mask &= ((1u<<sc.bs)-1u);
            std::array<Engine,3> es; std::array<Dspine2GreedyHeadView,3> vs;
            std::array<std::vector<float>,3> host,dense;
            for(int r=0;r<3;++r){ es[r]={}; es[r].cfg.rank=r; set_links(es[r],r); es[r].w.head_off=sc.off[r]; es[r].w.head_rows=sc.rows[r];
                host[r].assign(16*1024,0); dense[r].assign(16*1024,0); es[r].dspine2_step_scores_pin=host[r].data();
                vs[r]={}; vs[r].valid=vs[r].agreed=vs[r].capable=true;
                for(int k=0;k<3;++k){vs[r].off[k]=sc.off[k];vs[r].rows[k]=sc.rows[k];}
            }
            W().reset_counters();
            std::array<Dspine2GreedyTailPlan,3> plans{}; std::array<hm_engine_status_t,3> sts{};
            auto body=[&](int r){
                const uint32_t*ids=sc.steps[j].ids.data();
                write_scores(sc,r,j,ids,dense[r].data());
                bool own=false;
                sts[r]=dspine2_greedy_gather_step(es[r],vs[r],ids,sc.bs,1024,j,ran_mask,sc.target_k,
                                                  dense[r].data(),host[r].data(),plans[r],own);
                CHECK(sts[r]==HM_ENGINE_OK); CHECK(own==(r==0));
            };
            std::thread t0(body,0),t1(body,1),t2(body,2); t0.join();t1.join();t2.join();
            for(int r=1;r<3;++r){ CHECK(plans[r].total_bytes==plans[0].total_bytes);
                CHECK(std::memcmp(plans[r].count,plans[0].count,sizeof(plans[0].count))==0);
                CHECK(std::memcmp(plans[r].offsets,plans[0].offsets,sizeof(plans[0].offsets))==0); }
            size_t n=size_t(sc.bs)*1024;
            std::vector<float> ref(n);
            dense_reduce_actual(dense[0].data(),dense[1].data(),dense[2].data(),ref.data(),n);
            for(uint32_t b=0;b<sc.bs;++b) for(uint32_t c=0;c<1024;++c){
                size_t i=size_t(b)*1024+c;
                if((ran_mask&(1u<<b)) && j<sc.target_k[b]) { CHECK(fb(host[0][i])==fb(ref[i])); ++floats; }
                else CHECK(fb(host[0][i])==0u);
            }
            ++cases;
        }
    }
    printf("bit-parity reconstruct: %u shapes x 3 ranks, %u active floats exact incl -0/sNaN/qNaN/inf/+-; inactive rows +0\n",cases,floats);
}

static void test_matrix(){
    uint32_t off[3],rows[3]; prod_split(off,rows);
    unsigned cases=0, steps=0, compactn=0, fulln=0;
    for(uint32_t bs:{1u,2u,7u,16u}) for(bool compact:{true,false}) for(uint32_t seed:{1u,2u,3u}){
        Scenario sc=make_scenario(bs,8,seed,compact,seed%3==0?2:0,true,0.0);
        std::memcpy(sc.off,off,sizeof(off)); std::memcpy(sc.rows,rows,sizeof(rows));
        if(bs==16 && seed==3) { sc.off[1]=50000; sc.rows[0]=40000; sc.rows[1]=40000; sc.rows[2]=20000; } // gaps + short tail
        if(bs==7 && seed==2) { // unsorted shards, gaps
            sc.off[0]=86208; sc.off[1]=0; sc.off[2]=43104; sc.rows[0]=43072; sc.rows[1]=43104; sc.rows[2]=43104;
        }
        std::array<RankRun,3> cand,base;
        run_variant(sc,false,false,false,base);
        run_variant(sc,true,false,false,cand);
        bool ok0=same_seq(cand[0],base[0],sc),ok1=same_seq(cand[1],base[0],sc),ok2=same_seq(cand[2],base[0],sc);
        if(!(ok0&&ok1&&ok2) && cases==0){
            fprintf(stderr,"DEBUG first mismatch bs=%u compact=%d seed=%u ok=%d%d%d\n",bs,(int)compact,seed,(int)ok0,(int)ok1,(int)ok2);
            for(uint32_t b=0;b<bs;++b){
                fprintf(stderr," b%u base cnt=%u tok:",b,base[0].seq[b].pending_draft_count);
                for(uint32_t d=0;d<base[0].seq[b].pending_draft_count;++d) fprintf(stderr," %u",base[0].seq[b].pending_drafts[d]);
                fprintf(stderr,"\n    cand0 cnt=%u tok:",cand[0].seq[b].pending_draft_count);
                for(uint32_t d=0;d<cand[0].seq[b].pending_draft_count;++d) fprintf(stderr," %u",cand[0].seq[b].pending_drafts[d]);
                fprintf(stderr,"\n");
            }
            fprintf(stderr," hist base=%zu cand=%zu\n",base[0].drafts_hist.size(),cand[0].drafts_hist.size());
            for(size_t i=0;i<std::min(base[0].drafts_hist.size(),cand[0].drafts_hist.size());++i){
                fprintf(stderr," step%zu base0=%u cand0=%u\n",i,base[0].drafts_hist[i][0],cand[0].drafts_hist[i][0]);
            }
        }
        CHECK(ok0);
        CHECK(ok1); CHECK(ok2);
        CHECK(cand[0].out_toks==base[0].out_toks);
        CHECK(cand[0].out_probs.size()==base[0].out_probs.size());
        bool eligible=dspine2_greedy_partition_ok(sc.off,sc.rows);
        CHECK(W().gathers.load()==(eligible?(long)cand[0].drafts_hist.size()*3:0)); // 3 ranks/step, disabled on overlap
        CHECK(W().votes.load()==(long)(1 + 1 + cand[0].drafts_hist.size())*3); // head+step0+perstep each rank votes
        // message lengths rank0: step0(76), head(20), per-step(76)
        auto &w=W(); CHECK(w.nlen==int(2+cand[0].drafts_hist.size()));
        if(w.nlen>=2){ CHECK(w.last_lens[0]==76); CHECK(w.last_lens[1]==20); for(int i=2;i<w.nlen;++i) CHECK(w.last_lens[i]==76); }
        CHECK(!w.gather_bad); CHECK(w.gather_total_max.load()<=65536);
        ++cases; steps+=cand[0].drafts_hist.size(); if(compact) ++compactn; else ++fulln;
    }
    // min_cum_prob early stop, dense/full/compact, tie/prob bit parity
    for(bool compact:{true,false}) for(double mc:{0.3,0.7}) for(uint32_t bs:{1u,8u}){
        Scenario sc=make_scenario(bs,8,9,compact,0,true,mc);
        std::memcpy(sc.off,off,sizeof(off)); std::memcpy(sc.rows,rows,sizeof(rows));
        std::array<RankRun,3> cand,base;
        run_variant(sc,false,false,false,base); run_variant(sc,true,false,false,cand);
        CHECK(same_seq(cand[0],base[0],sc)); CHECK(same_seq(cand[1],base[0],sc)); CHECK(same_seq(cand[2],base[0],sc));
        CHECK(cand[0].out_toks==base[0].out_toks);
        for(size_t i=0;i<cand[0].out_probs.size();++i) CHECK(std::memcmp(&cand[0].out_probs[i],&base[0].out_probs[i],8)==0);
        ++cases; steps+=cand[0].drafts_hist.size();
    }
    // active row masks: target_k=1..8 ragged with greedy min_cum0, early loop end then hybrid finish not compared
    for(uint32_t seed:{11u,17u,23u}) for(bool compact:{true,false}){
        Scenario sc=make_scenario(16,8,seed,compact,0,true,0.55);
        std::memcpy(sc.off,off,sizeof(off)); std::memcpy(sc.rows,rows,sizeof(rows));
        std::array<RankRun,3> cand,base;
        run_variant(sc,false,false,false,base); run_variant(sc,true,false,false,cand);
        CHECK(same_seq(cand[0],base[0],sc)); CHECK(same_seq(cand[1],base[0],sc)); CHECK(same_seq(cand[2],base[0],sc));
        ++cases; steps+=cand[0].drafts_hist.size();
    }
    printf("matrix: %u pairs (%u compact/%u full), %u tail steps, all ranks bit-exact; msg lens 76/20/76; gathers=%ld\n",
           cases,compactn,fulln,steps,W().gathers.load());
}

static void test_sampled(){
    uint32_t off[3],rows[3]; prod_split(off,rows);
    for(bool compact:{true,false}) for(uint32_t bs:{1u,4u,16u}){
        Scenario sc=make_scenario(bs,8,4,compact,0,false,0.0);
        std::memcpy(sc.off,off,sizeof(off)); std::memcpy(sc.rows,rows,sizeof(rows));
        sc.temperature=0.85f; sc.top_p=0.92f; sc.top_k=64; sc.seed=789;
        std::array<RankRun,3> cand,base;
        run_variant(sc,false,false,false,base);
        run_variant(sc,true,false,false,cand);
        for(int r=0;r<3;++r){ CHECK(same_seq(cand[r],base[r],sc)); CHECK(same_seq(cand[r],base[0],sc)); }
        CHECK(W().gathers.load()==0);
        CHECK(W().gather_wire.load()==0);
        CHECK(W().votes.load()==(long)(1 + cand[0].drafts_hist.size())*3); // step0 + per-tail, no head vote
    }
    printf("sampled: base==candidate drafts/Q ids/Q double bits, gathers=0, no head vote\n");
}

static void test_race(){
    uint32_t off[3],rows[3]; prod_split(off,rows);
    for(bool compact:{true,false}){
        Scenario sc=make_scenario(2,8,5,compact,0,true,0.0);
        std::memcpy(sc.off,off,sizeof(off)); std::memcpy(sc.rows,rows,sizeof(rows));
        std::array<RankRun,3> base,good,cand,cand_sync;
        run_variant(sc,false,false,false,base);
        run_variant(sc,true,false,false,good);      // kernel immediate (author's host model)
        run_variant(sc,true,true,false,cand);       // delayed kernel + candidate no sync
        run_variant(sc,true,true,true,cand_sync);   // delayed + sync inserted (mutation fix)
        CHECK(same_seq(good[0],base[0],sc));
        CHECK(!same_seq(cand[0],base[0],sc) || !same_seq(cand[1],base[0],sc) || !same_seq(cand[2],base[0],sc));
        CHECK(same_seq(cand_sync[0],base[0],sc));
        printf("async race compact=%d: delayed no-sync parity=%d, with sync parity=1\n",compact,
               int(same_seq(cand[0],base[0],sc)&&same_seq(cand[1],base[0],sc)&&same_seq(cand[2],base[0],sc)));
    }
}

static void test_zero_owner(){
    // All active ids owned by rank0 => rank1/rank2 send 0 bytes, local_src=null; and inverse:
    // rank0 owns nothing => owner rank0 sends 0 bytes but reconstructs all from peers.
    uint32_t off[3],rows[3]; prod_split(off,rows);
    for(bool owner_empty:{false,true}) for(bool compact:{true,false}){
        Scenario sc=make_scenario(3,8,6,compact,0,true,0.0);
        std::memcpy(sc.off,off,sizeof(off)); std::memcpy(sc.rows,rows,sizeof(rows));
        for(uint32_t j=1;j<8;++j){
            auto &st=sc.steps[j];
            for(size_t i=0;i<st.ids.size();++i){
                int r = owner_empty ? int(1u+(i%2u)) : 0;
                uint32_t local=uint32_t((i*97u+j*13u)%rows[r]);
                st.ids[i]=off[r]+local;
                for(int k=0;k<3;++k) st.val[k][i]=edge_value(j,0,int(i%1024),k,st.ids[i]);
            }
        }
        std::array<RankRun,3> cand,base;
        run_variant(sc,false,false,false,base); run_variant(sc,true,false,false,cand);
        CHECK(same_seq(cand[0],base[0],sc)); CHECK(same_seq(cand[1],base[0],sc)); CHECK(same_seq(cand[2],base[0],sc));
        auto &w=W(); CHECK(!w.gather_bad);
        if(owner_empty){ CHECK(w.gather_bytes_rank[0].load()==0); CHECK(w.gather_bytes_rank[1].load()>0); }
        else { CHECK(w.gather_bytes_rank[1].load()==0); CHECK(w.gather_bytes_rank[2].load()==0); }
    }
    printf("zero-byte rank/owner: local_src null accepted, slices reconstructed OK both directions\n");
}

static void test_errors_and_units(){
    uint32_t off[3],rows[3]; prod_split(off,rows);
    uint32_t ids[2048]; uint8_t tk[16]{};
    for(int b=0;b<16;++b) tk[b]=8;
    uint32_t count[3]{};
    CHECK(dspine2_greedy_step_counts(nullptr,1,1024,1,1,tk,off,rows,count)==HM_ENGINE_E_INVALID);
    CHECK(dspine2_greedy_step_counts(ids,0,1024,1,1,tk,off,rows,count)==HM_ENGINE_E_INVALID);
    CHECK(dspine2_greedy_step_counts(ids,17,1024,1,1,tk,off,rows,count)==HM_ENGINE_E_INVALID);
    CHECK(dspine2_greedy_step_counts(ids,1,0,1,1,tk,off,rows,count)==HM_ENGINE_E_INVALID);
    CHECK(dspine2_greedy_step_counts(ids,1,1025,1,1,tk,off,rows,count)==HM_ENGINE_E_INVALID);
    CHECK(dspine2_greedy_step_counts(ids,1,1024,1,1,nullptr,off,rows,count)==HM_ENGINE_E_INVALID);
    ids[0]=off[0]+1; ids[1]=off[1]+1; ids[2]=UINT32_MAX; ids[3]=off[2]+1;
    ids[4]=off[0]+2; ids[5]=off[1]+2; ids[6]=off[2]+2; ids[7]=UINT32_MAX;
    CHECK(dspine2_greedy_step_counts(ids,2,4,1,1,tk,off,rows,count)==HM_ENGINE_OK);
    CHECK(count[0]==1 && count[1]==1 && count[2]==1);
    CHECK(dspine2_greedy_step_counts(ids,2,4,1,2,tk,off,rows,count)==HM_ENGINE_OK);
    CHECK(count[0]==1 && count[1]==1 && count[2]==1);
    CHECK(dspine2_greedy_step_counts(ids,2,4,1,3,tk,off,rows,count)==HM_ENGINE_OK);
    CHECK(count[0]==2 && count[1]==2 && count[2]==2);
    // fill remaining ids for pack/recon tests
    for(int i=8;i<2048;++i) ids[i]=off[i%3]+uint32_t(i%17);
    Dspine2GreedyTailPlan p{},q{};
    uint32_t c2[3]={3,0,5}; dspine2_greedy_step_offsets(c2,p);
    CHECK(p.offsets[0]==0 && p.bytes[0]==12 && p.offsets[1]==12 && p.bytes[1]==0 && p.offsets[2]==12 && p.bytes[2]==20 && p.total_bytes==32);
    uint32_t c3[3]={3,1,5}; dspine2_greedy_step_offsets(c3,q);
    Dspine2GreedyHeadView v{}; for(int r=0;r<3;++r){v.off[r]=off[r];v.rows[r]=rows[r];}
    CHECK(dspine2_greedy_layout_digest(p,v)!=dspine2_greedy_layout_digest(q,v));
    Dspine2GreedyHeadView v2=v; v2.off[0]++; CHECK(dspine2_greedy_layout_digest(p,v)!=dspine2_greedy_layout_digest(p,v2));
    v2=v; v2.rows[2]--; CHECK(dspine2_greedy_layout_digest(p,v)!=dspine2_greedy_layout_digest(p,v2));
    // fits exact boundaries
    Dspine2GreedyTailPlan f{}; f.bytes[0]=100; f.bytes[1]=0; f.bytes[2]=200; f.total_bytes=300;
    CHECK(!dspine2_greedy_gather_fits(f,299)); CHECK(dspine2_greedy_gather_fits(f,300));
    f.total_bytes=301; CHECK(!dspine2_greedy_gather_fits(f,300));
    // pack / reconstruct contracts
    float dense[2048]; for(int i=0;i<2048;++i) dense[i]=float(i)-1000.5f;
    float buf[2048]; float out[2048];
    count[0]=count[1]=count[2]=0;
    CHECK(dspine2_greedy_step_counts(ids,2,1024,1,1,tk,off,rows,count)==HM_ENGINE_OK);
    dspine2_greedy_step_offsets(count,p);
    CHECK(dspine2_greedy_pack(nullptr,2,1024,1,1,tk,off,rows,0,dense,buf,count[0])==HM_ENGINE_E_INVALID);
    CHECK(dspine2_greedy_pack(ids,2,1024,1,1,tk,off,rows,0,dense,nullptr,1)==HM_ENGINE_E_INVALID);
    CHECK(dspine2_greedy_pack(ids,2,1024,1,1,tk,off,rows,0,dense,buf,count[0]+1)==HM_ENGINE_E_PROTOCOL);
    CHECK(dspine2_greedy_reconstruct(nullptr,2,1024,1,1,tk,off,rows,p,buf,out)==HM_ENGINE_E_INVALID);
    CHECK(dspine2_greedy_reconstruct(ids,2,1024,1,1,tk,off,rows,p,nullptr,out)==HM_ENGINE_E_INVALID);
    Dspine2GreedyTailPlan bad=p; bad.count[0]++;
    CHECK(dspine2_greedy_reconstruct(ids,2,1024,1,1,tk,off,rows,bad,buf,out)==HM_ENGINE_E_PROTOCOL);
    // partition validation
    uint32_t o1[3]={0,100,200},r1[3]={100,100,100}; CHECK(dspine2_greedy_partition_ok(o1,r1));
    uint32_t o2[3]={0,99,200},r2[3]={100,100,100}; CHECK(!dspine2_greedy_partition_ok(o2,r2)); // overlap
    uint32_t o3[3]={0,150,200},r3[3]={100,50,0}; CHECK(!dspine2_greedy_partition_ok(o3,r3)); // zero row
    uint32_t o4[3]={0,150,200},r4[3]={100,50,10}; CHECK(dspine2_greedy_partition_ok(o4,r4)); // gap ok
    uint32_t o5[3]={UINT32_MAX,0,1},r5[3]={1,1,1}; CHECK(!dspine2_greedy_partition_ok(o5,r5)); // range
    uint32_t o6[3]={200,0,400},r6[3]={20,50,30}; CHECK(dspine2_greedy_partition_ok(o6,r6)); // unsorted/gaps
    // shape/eligibility before any collective barrier: single-thread calls
    Engine e{}; e.cfg.rank=0; set_links(e,0); e.dspine2_step_scores_pin=(float*)0x1; e.w.head_off=off[0]; e.w.head_rows=rows[0];
    Dspine2GreedyHeadView &view=e.dspine2_greedy_head;
    Dspine2GreedyTailPlan plan; bool owner=false;
    CHECK(dspine2_greedy_gather_step(e,view,nullptr,0,1024,1,1,tk,nullptr,(float*)0x1,plan,owner)==HM_ENGINE_E_INVALID);
    CHECK(dspine2_greedy_gather_step(e,view,ids,17,1024,1,1,tk,nullptr,(float*)0x1,plan,owner)==HM_ENGINE_E_INVALID);
    CHECK(dspine2_greedy_gather_step(e,view,ids,1,1025,1,1,tk,nullptr,(float*)0x1,plan,owner)==HM_ENGINE_E_INVALID);
    e.cfg.rank=3; CHECK(dspine2_greedy_gather_step(e,view,ids,1,1024,1,1,tk,nullptr,(float*)0x1,plan,owner)==HM_ENGINE_E_INVALID);
    e.cfg.rank=0;
    CHECK(dspine2_greedy_gather_step(e,view,ids,1,1024,1,1,tk,nullptr,(float*)0x1,plan,owner)==HM_ENGINE_E_PROTOCOL); // view invalid
    view.valid=true; view.agreed=true; view.capable=true; // eligible true now
    for(int r=0;r<3;++r){view.off[r]=off[r];view.rows[r]=rows[r];}
    CHECK(dspine2_greedy_gather_step(e,view,nullptr,1,1024,1,1,tk,nullptr,(float*)0x1,plan,owner)==HM_ENGINE_E_INVALID);
    CHECK(dspine2_greedy_gather_step(e,view,ids,1,1024,1,1,nullptr,nullptr,(float*)0x1,plan,owner)==HM_ENGINE_E_INVALID);
    // ineligible after view valid: pipe or zero_copy false or pin null
    e.rdma_zero_copy=false; CHECK(!dspine2_greedy_gather_eligible(view,e,1,1024));
    e.rdma_zero_copy=true; e.pipe=(void*)1; CHECK(!dspine2_greedy_gather_eligible(view,e,1,1024));
    e.pipe=nullptr; e.dspine2_step_scores_pin=nullptr; CHECK(!dspine2_greedy_gather_eligible(view,e,1,1024));
    CHECK(dspine2_greedy_gather_step(e,view,ids,1,1024,1,1,tk,(float*)0x1,(float*)0x1,plan,owner)==HM_ENGINE_E_PROTOCOL);
    // label exact sizes
    struct BaseStepAgree { uint32_t active_mask; uint32_t toks[16]; };
    struct CandStepAgree { uint32_t active_mask; uint32_t toks[16]; uint32_t digest; };
    CHECK(sizeof(CandStepAgree)==72 && sizeof(BaseStepAgree)==68);
    CHECK(sizeof(Dspine2GreedyVote)==20 && sizeof(Dspine2GreedyVote)<=HM_RDMA_INLINE_MAX_BYTES);
    printf("units/errors: shape, args, pack/reconstruct, partition, fits, payload sizes 72/76/20 OK\n");
}

static void test_agree_and_fallback(){
    uint32_t off[3],rows[3]; prod_split(off,rows);
    std::array<Engine,3> es;
    for(int r=0;r<3;++r){ es[r]={}; es[r].cfg.rank=r; set_links(es[r],r); es[r].w.head_off=off[r]; es[r].w.head_rows=rows[r];
        es[r].dspine2_step_scores_pin=(float*)0x1; }
    auto run3=[&](auto fn){
        std::thread t0(fn,0); std::thread t1(fn,1); std::thread t2(fn,2); t0.join(); t1.join(); t2.join();
    };
    W().reset_counters();
    hm_engine_status_t st[3]{};
    run3([&](int r){ st[r]=dspine2_greedy_agree_head(es[r]); });
    CHECK(st[0]==HM_ENGINE_OK && st[1]==HM_ENGINE_OK && st[2]==HM_ENGINE_OK);
    CHECK(W().votes.load()==3); // one exchange/rank => 3 calls
    for(int r=0;r<3;++r){ auto &v=es[r].dspine2_greedy_head; CHECK(v.valid && v.agreed && v.capable);
        for(int k=0;k<3;++k){ CHECK(v.off[k]==off[k] && v.rows[k]==rows[k]); } }
    // cached: no new exchange
    run3([&](int r){ st[r]=dspine2_greedy_agree_head(es[r]); });
    CHECK(st[0]==HM_ENGINE_OK); CHECK(W().votes.load()==3);
    // capability drift => hard protocol error cached
    es[1].rdma_zero_copy=false;
    CHECK(dspine2_greedy_agree_head(es[1])==HM_ENGINE_E_PROTOCOL);
    es[1].rdma_zero_copy=true;
    // overlap partition => all fallback agreed=false capable=true, stock path eligible=false
    W().reset_counters();
    std::array<Engine,3> ov;
    for(int r=0;r<3;++r){ ov[r]={}; ov[r].cfg.rank=r; set_links(ov[r],r); ov[r].dspine2_step_scores_pin=(float*)0x1;
        ov[r].w.head_off = r==1?43103u:off[r]; ov[r].w.head_rows = r==1?43104u:rows[r]; } // overlap 1 id
    run3([&](int r){ st[r]=dspine2_greedy_agree_head(ov[r]); });
    CHECK(st[0]==HM_ENGINE_OK);
    for(int r=0;r<3;++r){ CHECK(ov[r].dspine2_greedy_head.valid && ov[r].dspine2_greedy_head.capable && !ov[r].dspine2_greedy_head.agreed);
        CHECK(!dspine2_greedy_gather_eligible(ov[r].dspine2_greedy_head,ov[r],1,1024)); }
    // one incapable vote => all fallback capable=false
    W().reset_counters();
    std::array<Engine,3> inc;
    for(int r=0;r<3;++r){ inc[r]={}; inc[r].cfg.rank=r; set_links(inc[r],r); inc[r].dspine2_step_scores_pin=(float*)0x1;
        inc[r].w.head_off=off[r]; inc[r].w.head_rows=rows[r]; }
    inc[2].dspine2_step_scores_pin=nullptr;
    run3([&](int r){ st[r]=dspine2_greedy_agree_head(inc[r]); });
    CHECK(st[0]==HM_ENGINE_OK);
    for(int r=0;r<3;++r){ CHECK(inc[r].dspine2_greedy_head.valid && !inc[r].dspine2_greedy_head.capable && !dspine2_greedy_gather_eligible(inc[r].dspine2_greedy_head,inc[r],1,1024)); }
    // gaps accepted
    W().reset_counters();
    std::array<Engine,3> gap;
    for(int r=0;r<3;++r){ gap[r]={}; gap[r].cfg.rank=r; set_links(gap[r],r); gap[r].dspine2_step_scores_pin=(float*)0x1;
        gap[r].w.head_off = r==0?0u:(r==1?50000u:100000u); gap[r].w.head_rows = r==0?40000u:(r==1?40000u:20000u); }
    run3([&](int r){ st[r]=dspine2_greedy_agree_head(gap[r]); });
    CHECK(st[0]==HM_ENGINE_OK);
    for(int r=0;r<3;++r){ CHECK(gap[r].dspine2_greedy_head.valid && gap[r].dspine2_greedy_head.agreed && dspine2_greedy_gather_eligible(gap[r].dspine2_greedy_head,gap[r],1,1024)); }
    // corrupted tag/status are peer-visible; sender checks only peers, so sender can return OK
    for(int mode=0;mode<2;++mode){
        W().reset_counters();
        std::array<Engine,3> ce;
        for(int r=0;r<3;++r){ ce[r]={}; ce[r].cfg.rank=r; set_links(ce[r],r); ce[r].dspine2_step_scores_pin=(float*)0x1;
            ce[r].w.head_off=off[r]; ce[r].w.head_rows=rows[r]; }
        if(mode==0) W().bad_tag[1]=1; else W().bad_status[1]=1;
        run3([&](int r){ st[r]=dspine2_greedy_agree_head(ce[r]); });
        if(mode==0){ CHECK(st[0]==HM_ENGINE_E_PROTOCOL && st[2]==HM_ENGINE_E_PROTOCOL && st[1]==HM_ENGINE_OK); }
        else { CHECK(st[0]==HM_ENGINE_E_HIP && st[2]==HM_ENGINE_E_HIP && st[1]==HM_ENGINE_OK); }
    }
    // duplicate peer link: rank0 rejects links_seen, peers adopt normal payload
    W().reset_counters();
    {
        std::array<Engine,3> ce;
        for(int r=0;r<3;++r){ ce[r]={}; ce[r].cfg.rank=r; set_links(ce[r],r); ce[r].dspine2_step_scores_pin=(float*)0x1;
            ce[r].w.head_off=off[r]; ce[r].w.head_rows=rows[r]; }
        ce[0].fabric.peer_link[1]=0; ce[0].fabric.peer_link[2]=0;
        run3([&](int r){ st[r]=dspine2_greedy_agree_head(ce[r]); });
        CHECK(st[0]==HM_ENGINE_E_PROTOCOL);
    }
    // connected rank>=3 rejected before exchange; bad length peer trips tag check
    { Engine bad{}; bad.cfg.rank=3; set_links(bad,0); bad.dspine2_step_scores_pin=(float*)0x1;
      CHECK(dspine2_greedy_agree_head(bad)==HM_ENGINE_E_INVALID); }
    W().reset_counters();
    {
        std::array<Engine,3> ce;
        for(int r=0;r<3;++r){ ce[r]={}; ce[r].cfg.rank=r; set_links(ce[r],r); ce[r].dspine2_step_scores_pin=(float*)0x1;
            ce[r].w.head_off=off[r]; ce[r].w.head_rows=rows[r]; }
        W().bad_length[1]=1;
        run3([&](int r){ st[r]=dspine2_greedy_agree_head(ce[r]); });
        fprintf(stderr,"badlength st=%d,%d,%d agreed=%d,%d,%d\n",int(st[0]),int(st[1]),int(st[2]),int(ce[0].dspine2_greedy_head.agreed),int(ce[1].dspine2_greedy_head.agreed),int(ce[2].dspine2_greedy_head.agreed));
        CHECK(st[0]==HM_ENGINE_OK && st[1]==HM_ENGINE_OK && st[2]==HM_ENGINE_OK);
        CHECK(!ce[0].dspine2_greedy_head.agreed && !ce[2].dspine2_greedy_head.agreed && ce[1].dspine2_greedy_head.agreed);
    }
    // disconnected single-rank view valid but no gather eligible
    Engine solo{}; solo.cfg.rank=0; set_links(solo,0); solo.fabric.connected=false; solo.dspine2_step_scores_pin=(float*)0x1;
    CHECK(dspine2_greedy_agree_head(solo)==HM_ENGINE_OK);
    CHECK(solo.dspine2_greedy_head.valid && !solo.dspine2_greedy_head.agreed && !dspine2_greedy_gather_eligible(solo.dspine2_greedy_head,solo,1,1024));
    printf("agree/fallback: once-cached 20B vote, overlap/incapable -> agreed/capable false stock fallback, gaps OK\n");
}

static void test_dispatch_errors(){
    uint32_t off[3],rows[3]; prod_split(off,rows);
    // 3-rank gather_step direct: transport failure -> E_RDMA all ranks; retire fail -> E_HIP
    Scenario sc=make_scenario(2,8,8,true,0,true,0);
    std::memcpy(sc.off,off,sizeof(off)); std::memcpy(sc.rows,rows,sizeof(rows));
    std::array<Engine,3> es; std::array<Dspine2GreedyHeadView,3> vs;
    std::vector<float> host[3], dense[3];
    for(int r=0;r<3;++r){ es[r]={}; es[r].cfg.rank=r; set_links(es[r],r); es[r].w.head_off=off[r]; es[r].w.head_rows=rows[r];
        host[r].assign(16*1024,0); dense[r].assign(16*1024,0); es[r].dspine2_step_scores_pin=host[r].data();
        vs[r]={}; vs[r].valid=true; vs[r].agreed=true; vs[r].capable=true;
        for(int k=0;k<3;++k){ vs[r].off[k]=off[k]; vs[r].rows[k]=rows[k]; } }
    W().reset_counters();
    auto run3=[&](auto fn){ std::thread t0(fn,0); std::thread t1(fn,1); std::thread t2(fn,2); t0.join(); t1.join(); t2.join(); };
    hm_engine_status_t st[3]{};
    auto ids=sc.steps[1].ids;
    // fail gather all ranks
    W().reset_counters(); for(int r=0;r<3;++r) W().fail_gather[r]=true;
    run3([&](int r){
        write_scores(sc,r,1,ids.data(),dense[r].data());
        Dspine2GreedyTailPlan p{}; bool own=false;
        st[r]=dspine2_greedy_gather_step(es[r],vs[r],ids.data(),2,1024,1,0x3,sc.target_k,
                                         dense[r].data(),host[r].data(),p,own);
    });
    CHECK(st[0]==HM_ENGINE_E_RDMA && st[1]==HM_ENGINE_E_RDMA && st[2]==HM_ENGINE_E_RDMA);
    // retire fail all ranks -> E_HIP before barrier
    W().reset_counters(); for(int r=0;r<3;++r) W().fail_retire[r]=true;
    run3([&](int r){
        Dspine2GreedyTailPlan p{}; bool own=false;
        st[r]=dspine2_greedy_gather_step(es[r],vs[r],ids.data(),2,1024,1,0x3,sc.target_k,
                                         dense[r].data(),host[r].data(),p,own);
    });
    CHECK(st[0]==HM_ENGINE_E_HIP && st[1]==HM_ENGINE_E_HIP && st[2]==HM_ENGINE_E_HIP);
    // gather malformed offsets? direct header always builds safe plan; check pack mismatch via
    // ineligible view on one rank? direct view all good.
    printf("dispatch errors: gather E_RDMA propagates, retire E_HIP before transfer\n");
}

static void bench(){
    using Clk=std::chrono::steady_clock;
    uint32_t off[3],rows[3]; prod_split(off,rows);
    volatile uint32_t sink=0;
    const int REP=32;
    auto measure=[&](auto&&fn)->std::pair<double,double>{
        double ts[101]{};
        for(int rep=-5;rep<101;++rep){
            auto s=Clk::now();
            for(int z=0;z<REP;++z) fn();
            auto e=Clk::now();
            if(rep>=0) ts[rep]=std::chrono::duration<double,std::micro>(e-s).count()/REP;
        }
        std::sort(ts,ts+101); return {ts[50],ts[99]};
    };
    for(uint32_t bs:{1u,8u,16u}){
        const size_t n=size_t(bs)*1024;
        std::vector<uint32_t> ids(n);
        Rng rng(42u+bs);
        for(size_t i=0;i<n;++i){ int r=int(rng.next()%3); ids[i]=off[r]+uint32_t(rng.next()%rows[r]); }
        uint8_t tk[16]; for(int b=0;b<16;++b) tk[b]=8;
        std::vector<float> dense(3*n),full(4*n),out(n); for(size_t i=0;i<3*n;++i) dense[i]=float(int(rng.next()%2001)-1000)*0.00390625f;
        Dspine2GreedyHeadView view{}; for(int r=0;r<3;++r){view.off[r]=off[r];view.rows[r]=rows[r];}
        view.valid=view.agreed=view.capable=true;
        uint32_t count[3]{}; Dspine2GreedyTailPlan plan{};
        dspine2_greedy_step_counts(ids.data(),bs,1024,1,0xffff,tk,off,rows,count);
        dspine2_greedy_step_offsets(count,plan);
        std::vector<float> peer_slices[3];
        for(int r=0;r<3;++r){ peer_slices[r].resize(count[r]?count[r]:1);
            dspine2_greedy_pack(ids.data(),bs,1024,1,0xffff,tk,off,rows,r,dense.data()+size_t(r)*n,
                                count[r]?peer_slices[r].data():nullptr,count[r]); }
        size_t reps=0;
        auto cand_once=[&](){
            uint32_t cc[3]; Dspine2GreedyTailPlan pl{};
            dspine2_greedy_step_counts(ids.data(),bs,1024,1,0xffff,tk,off,rows,cc);
            dspine2_greedy_step_offsets(cc,pl);
            float* s0=full.data()+pl.offsets[0]/4;
            dspine2_greedy_pack(ids.data(),bs,1024,1,0xffff,tk,off,rows,0,dense.data(),cc[0]?s0:nullptr,cc[0]);
            for(int r=1;r<3;++r) if(cc[r]) std::memcpy(full.data()+pl.offsets[r]/4,peer_slices[r].data(),cc[r]*4);
            dspine2_greedy_reconstruct(ids.data(),bs,1024,1,0xffff,tk,off,rows,pl,full.data(),out.data());
            sink ^= fb(out[0]) ^ fb(out[n/2]) ^ fb(out[n-1]); asm volatile("" ::: "memory"); ++reps;
        };
        auto base_once=[&](){
            if(n*4 >= 65536) reduce3(dense.data(),dense.data()+n/3,dense.data()+2*(n/3),out.data(),n/3);
            else reduce3(dense.data(),dense.data()+n,dense.data()+2*n,out.data(),n);
            std::memcpy(full.data(),out.data(),n*4);
            sink ^= fb(full[0]) ^ fb(full[n/2]) ^ fb(full[n-1]); asm volatile("" ::: "memory");
        };
        auto peer_once=[&](){
            uint32_t cc[3]; Dspine2GreedyTailPlan pl{};
            dspine2_greedy_step_counts(ids.data(),bs,1024,1,0xffff,tk,off,rows,cc);
            dspine2_greedy_step_offsets(cc,pl);
            float* sl=full.data()+pl.offsets[1]/4;
            dspine2_greedy_pack(ids.data(),bs,1024,1,0xffff,tk,off,rows,1,dense.data()+n,cc[1]?sl:nullptr,cc[1]);
            for(int r=0;r<3;++r) if(r!=1 && cc[r]) std::memcpy(full.data()+pl.offsets[r]/4,peer_slices[r].data(),cc[r]*4);
            sink ^= fb(full[0]); asm volatile("" ::: "memory");
        };
        auto counts_only=[&](){ uint32_t cc[3]; dspine2_greedy_step_counts(ids.data(),bs,1024,1,0xffff,tk,off,rows,cc); sink^=cc[0]; asm volatile("" ::: "memory"); };
        auto pack_only=[&](){ uint32_t cc[3]; dspine2_greedy_step_counts(ids.data(),bs,1024,1,0xffff,tk,off,rows,cc);
            Dspine2GreedyTailPlan pl{}; dspine2_greedy_step_offsets(cc,pl);
            dspine2_greedy_pack(ids.data(),bs,1024,1,0xffff,tk,off,rows,0,dense.data(),full.data(),cc[0]); sink^=fb(full[0]); asm volatile("" ::: "memory"); };
        auto recon_only=[&](){ dspine2_greedy_reconstruct(ids.data(),bs,1024,1,0xffff,tk,off,rows,plan,full.data(),out.data()); sink^=fb(out[0]); asm volatile("" ::: "memory"); };
        auto copy_only=[&](){ for(int r=1;r<3;++r) if(count[r]) std::memcpy(full.data()+plan.offsets[r]/4,peer_slices[r].data(),count[r]*4); sink^=fb(full[0]); asm volatile("" ::: "memory"); };
        cand_once();
        {
            std::array<std::vector<float>,3> d; for(int r=0;r<3;++r){ d[r].resize(n);
                for(size_t i=0;i<n;++i) d[r][i]=(owner_of(ids[i],off,rows)==r)?dense[size_t(r)*n+i]:0.f; }
            std::vector<float> ref(n); dense_reduce_actual(d[0].data(),d[1].data(),d[2].data(),ref.data(),n);
            for(size_t i=0;i<n;++i) CHECK(fb(ref[i])==fb(out[i]));
        }
        auto [b50,b99]=measure([&]{ dense[reps%n]+=1e-9f; base_once(); });
        auto [c50,c99]=measure([&]{ dense[reps%n]+=1e-9f; cand_once(); });
        auto [p50,p99]=measure([&]{ dense[reps%n]+=1e-9f; peer_once(); });
        auto [k50,k99]=measure(counts_only);
        auto [q50,q99]=measure(pack_only);
        auto [r50,r99]=measure(recon_only);
        auto [y50,y99]=measure(copy_only);
        double dw=(n*4>=65536)?(4.0/3.0*n*4):(2.0*n*4), gw=2.0*plan.total_bytes/3.0;
        printf("bench bs=%u: base %.2f/%.2f us (%s) | cand-rank0 %.2f/%.2f (count %.2f pack %.2f copy %.2f recon %.2f) | peer %.2f/%.2f | bytes total=%zu wire/rank dense=%.0f gather=%.0f\n",
               bs,b50,b99,(n*4>=65536)?"reduce n/3+copy":"reduce n+copy",c50,c99,k50,q50,y50,r50,p50,p99,plan.total_bytes,dw,gw);
    }
}
static void debug_step();
static void test_digest_mismatch_dispatch();
int main(int argc,char**argv){
    if(argc>1 && std::string(argv[1])=="debug"){ debug_step(); return 0; }
    test_canonical();
    test_errors_and_units();
    test_agree_and_fallback();
    test_bits();
    test_matrix();
    test_sampled();
    test_race();
    test_zero_owner();
    test_dispatch_errors();
    test_digest_mismatch_dispatch();
    if(argc>1 && std::string(argv[1])=="bench") bench();
    printf("checks=%ld fails=%ld\n",checks,fails);
    return fails?1:0;
}

static void debug_step(){
    uint32_t off[3],rows[3]; prod_split(off,rows);
    Scenario sc=make_scenario(1,8,1,true,0,true,0);
    std::memcpy(sc.off,off,sizeof(off)); std::memcpy(sc.rows,rows,sizeof(rows));
    for(uint32_t j=1;j<=7;++j){
        auto ids=sc.steps[j].ids;
        std::array<std::vector<float>,3> host,dense; for(int r=0;r<3;++r){host[r].assign(16*1024,0);dense[r].assign(16*1024,0);}
        std::array<Engine,3> es; std::array<Dspine2GreedyHeadView,3> vs;
        for(int r=0;r<3;++r){ es[r]={}; es[r].cfg.rank=r; set_links(es[r],r); es[r].w.head_off=off[r]; es[r].w.head_rows=rows[r];
            es[r].dspine2_step_scores_pin=host[r].data(); host[r].assign(16*1024,0);
            vs[r]={}; vs[r].valid=vs[r].agreed=vs[r].capable=true;
            for(int k=0;k<3;++k){vs[r].off[k]=off[k];vs[r].rows[k]=rows[k];}
        }
        W().reset_counters();
        uint8_t tk=sc.target_k[0];
        std::thread t0([&](){ write_scores(sc,0,j,ids.data(),dense[0].data());
            Dspine2GreedyTailPlan p{}; bool own=false;
            auto st=dspine2_greedy_gather_step(es[0],vs[0],ids.data(),1,1024,j,1,&tk,dense[0].data(),host[0].data(),p,own);
            CHECK(st==HM_ENGINE_OK&&own); });
        std::thread t1([&](){ write_scores(sc,1,j,ids.data(),dense[1].data());
            Dspine2GreedyTailPlan p{}; bool own=false;
            auto st=dspine2_greedy_gather_step(es[1],vs[1],ids.data(),1,1024,j,1,&tk,dense[1].data(),host[1].data(),p,own);
            CHECK(st==HM_ENGINE_OK&&!own); });
        std::thread t2([&](){ write_scores(sc,2,j,ids.data(),dense[2].data());
            Dspine2GreedyTailPlan p{}; bool own=false;
            auto st=dspine2_greedy_gather_step(es[2],vs[2],ids.data(),1,1024,j,1,&tk,dense[2].data(),host[2].data(),p,own);
            CHECK(st==HM_ENGINE_OK&&!own); });
        t0.join();t1.join();t2.join();
        std::vector<float> ref(1024); dense_reduce_actual(dense[0].data(),dense[1].data(),dense[2].data(),ref.data(),1024);
        int bad=0;
        for(int i=0;i<1024;++i) if(fb(host[0][i])!=fb(ref[i])){
            if(bad<4) fprintf(stderr,"j=%u i=%d id=%u own=%d host=%08x ref=%08x%08x%08x%08x\n",j,i,ids[i],owner_of(ids[i],off,rows),
                fb(host[0][i]),fb(host[0][i]),fb(ref[i]),fb(host[1][i]),fb(host[2][i]));
            bad++;
        }
        fprintf(stderr,"j=%u badbits=%d\n",j,bad);
    }
}

static void test_digest_mismatch_dispatch(){
    uint32_t off[3],rows[3]; prod_split(off,rows);
    const uint32_t n=1024; std::vector<uint32_t> ids(n);
    for(uint32_t c=0;c<n;++c) ids[c]=uint32_t(c*31u % rows[0]); // all owned by rank0 (internal)
    uint8_t tk[16]{}; for(int b=0;b<16;++b) tk[b]=8;
    std::array<Engine,3> es; std::array<Dspine2GreedyHeadView,3> vs;
    std::array<std::vector<float>,3> host,dense;
    for(int r=0;r<3;++r){ es[r]={}; es[r].cfg.rank=r; set_links(es[r],r); es[r].w.head_off=off[r]; es[r].w.head_rows=rows[r];
        host[r].assign(n,0); dense[r].assign(n,0); es[r].dspine2_step_scores_pin=host[r].data();
        vs[r]={}; vs[r].valid=vs[r].agreed=vs[r].capable=true;
        for(int k=0;k<3;++k){vs[r].off[k]=off[k];vs[r].rows[k]=rows[k];}
        for(uint32_t i=0;i<n;++i) dense[r][i]=(r==0)?float(i%101)*0.1f:0.f;
    }
    vs[1].rows[1] += 1; // same counts/offsets on all-zero-for-rank1 ID set, but different view
    W().reset_counters();
    std::array<Dspine2GreedyTailPlan,3> plans{};
    std::array<uint32_t,3> digs{};
    std::array<hm_engine_status_t,3> sts{};
    auto body=[&](int r){
        Dspine2GreedyTailPlan p{}; bool own=false;
        sts[r]=dspine2_greedy_gather_step(es[r],vs[r],ids.data(),1,n,1,1,&tk[0],dense[r].data(),host[r].data(),p,own);
        plans[r]=p; digs[r]=dspine2_greedy_layout_digest(p,vs[r]);
        if(sts[r]!=HM_ENGINE_OK) fprintf(stderr,"digest run rank %d st=%d\n",r,int(sts[r]));
        CHECK(sts[r]==HM_ENGINE_OK);
    };
    std::thread t0(body,0),t1(body,1),t2(body,2); t0.join();t1.join();t2.join();
    CHECK(plans[0].total_bytes==plans[1].total_bytes && plans[1].total_bytes==plans[2].total_bytes);
    CHECK(digs[0]==digs[2] && digs[1]!=digs[0]);
    // production post-agreement check compares owner digest vs local; only rank1 fails
    CHECK(digs[0]==digs[0]); CHECK(!(digs[1]==digs[0]));
    printf("digest mismatch: same counts/offset total=%zu, altered view rows changes digest %08x->%08x\n",
           plans[0].total_bytes,digs[0],digs[1]);
}
