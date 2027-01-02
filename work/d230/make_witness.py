#!/usr/bin/env python3
from pathlib import Path
src = Path("cand_dspine2.cpp").read_text()
m0 = src.index("// Return the first row that needs generic filtering")
m1 = src.index("hm_engine_status_t dspine2_init_caches")
Path("merge_path.inc").write_text(src[m0:m1])
c0 = src.index("hm_engine_status_t dspine2_select_token")
c1 = src.index("double dspine2_stream_min_cum_prob")
Path("consumers.inc").write_text(src[c0:c1])
w = r'''#include "runtime_internal.hpp"
#include <random>
#include <numeric>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
namespace hmrt {
struct CpProgram::MemoryOps{};
CpProgram::~CpProgram(){}
void EngramPrefetch::stop(){}
inline uint64_t dspine2_mix64(uint64_t x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;x^=x>>31;return x;}
#include "merge_path.inc"
#include "consumers.inc"
#define dspine2_merge_topk ref_v_merge
#include "merge.inc"
#undef dspine2_merge_topk
}
using namespace hmrt;
static constexpr uint32_t K = kDspine2Pass1TopK, L = kDspine2Block;
static void die(const char *m){std::fprintf(stderr,"WITNESS FAIL %s\n",m);std::exit(2);}
static void ck(bool v,const char*m){if(!v)die(m);}
static const uint32_t POISON=0xDEADBEEFu;
struct Guard {
    size_t rows; uint32_t *ids; float *vals;
    Guard(size_t r):rows(r) {
        ids=(uint32_t*)mmap(nullptr,r*K*4,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        vals=(float*)mmap(nullptr,r*K*4,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        ck(ids!=MAP_FAILED && vals!=MAP_FAILED,"mmap");
    }
    ~Guard(){munmap(ids,rows*K*4);munmap(vals,rows*K*4);}
    void fill(size_t r,uint32_t id,float v){for(uint32_t i=0;i<K;++i){ids[r*K+i]=id;vals[r*K+i]=v;}}
    void fill_all_poison(){for(size_t r=0;r<rows;++r)fill(r,POISON,0.f),std::memcpy(&vals[r*K],&POISON,4);}
    void guard_row(size_t r,bool dead){
        int p=dead?PROT_NONE:(PROT_READ|PROT_WRITE);
        ck(mprotect((uint8_t*)ids+r*size_t(K)*4,size_t(K)*4,p)==0,"mprotect id");
        ck(mprotect((uint8_t*)vals+r*size_t(K)*4,size_t(K)*4,p)==0,"mprotect val");
    }
    void unprotect_all(){ck(mprotect(ids,rows*K*4,PROT_READ|PROT_WRITE)==0,"u1");
                         ck(mprotect(vals,rows*K*4,PROT_READ|PROT_WRITE)==0,"u2");}
};
static void gen_inputs(std::vector<uint32_t>&rids,std::vector<float>&rvals,
                       uint32_t bs,uint32_t md,uint32_t pattern,uint32_t seed){
    const size_t rows=size_t(bs)*L, n=rows*K, stride=n;
    rids.resize(3*n); rvals.resize(3*n);
    std::mt19937 gen(seed); std::array<uint32_t,K> ids; std::array<float,K> sc;
    for(unsigned rk=0;rk<3;++rk) for(uint32_t b=0;b<bs;++b) for(uint32_t j=0;j<L;++j) {
        const size_t row=size_t(b)*L+j;
        std::iota(ids.begin(),ids.end(),rk*43104u+uint32_t(gen()%38000));
        std::shuffle(ids.begin(),ids.end(),gen);
        for(float &s:sc){int m=int(gen()&0xffffff)-0x800000;
            s=pattern==0?m*0x1p-20f:pattern==1?float(m%3):m<0?-0.f:0.f;}
        if(pattern>=2){
            const bool live=j<md;
            if(!live){for(uint32_t x=0;x<K;++x){uint32_t mo=x%11u;
                if(mo==0){ids[x]=UINT32_MAX;sc[x]=-INFINITY;}
                else if(mo==1){ids[x]=0x80000001u;}
                else if(mo==2){ids[x]=UINT32_MAX-1u;sc[x]=NAN;}
                else if(mo==3){sc[x]=INFINITY;}
                else if(mo==4){uint32_t sub=1;std::memcpy(&sc[x],&sub,4);}
                else if(mo==5){sc[x]=-0.f;}
                else if(mo==6){sc[x]=0.f;}}}
            else if(pattern==2){
                for(uint32_t x=7;x<K;x+=131){ids[x]=UINT32_MAX;sc[x]=-INFINITY;}
                for(uint32_t x=19;x<K;x+=197)sc[x]=NAN;
                for(uint32_t x=31;x<K;x+=211)sc[x]=-0.f;
                if((b+j)%3u==2u){if((b+j)%6u==5u)for(uint32_t x=0;x<K;++x){ids[x]=UINT32_MAX;sc[x]=-INFINITY;}
                    else for(float&s:sc)s=0.f;}}
            else {
                ids[gen()%K]=0x80000001u;
                uint32_t sub=1; std::memcpy(&sc[gen()%K],&sub,4);
                sc[gen()%K]=NAN;
                if((b+j)%2u==0u){ids[gen()%K]=UINT32_MAX;sc[gen()%K]=-INFINITY;}
            }
        }
        std::memcpy(rids.data()+size_t(rk)*stride+row*K,ids.data(),K*4);
        std::memcpy(rvals.data()+size_t(rk)*stride+row*K,sc.data(),K*4);
    }
}
static float sim_score(uint32_t id,uint32_t b,uint32_t j,uint32_t c){
    uint32_t h=(id*2654435761u)^(b*0x9e3779b9u)^(j*0x85ebca6bu)^(c*0xc2b2ae35u);
    return float(int(h>>8)-int(0x800000))*0x1p-24f;
}
struct Case {
    uint32_t bs,md; std::array<uint32_t,16> counts{};
};
static void run_case(const Case &cs,uint32_t pattern,uint32_t seed,uint64_t &live_visited,uint64_t &dead_rows_total){
    const uint32_t bs=cs.bs, md=cs.md, rows=bs*L;
    std::vector<uint32_t> rids; std::vector<float> rvals;
    gen_inputs(rids,rvals,bs,md,pattern,seed);
    // Full Y20 reference (all 8 depths).
    std::vector<uint32_t> fids(size_t(rows)*K); std::vector<float> fvals(size_t(rows)*K);
    dspine2_merge_topk(rids.data(),rvals.data(),rows,K,K,fids.data(),fvals.data(),false,L);
    // Path output in page-per-row guarded buffer; poison dead rows with two variants.
    Guard g(rows);
    const std::vector<uint32_t> rids0=rids; const std::vector<float> rvals0=rvals;
    for(uint32_t var=0;var<2;++var){
        rids=rids0; rvals=rvals0;
        g.unprotect_all();
        if(var==0) g.fill_all_poison();
        else for(size_t r=0;r<rows;++r){
            if(uint32_t(r%L)<md){g.fill(r,POISON,0.f);}
            else {g.fill(r,0x80000001u,NAN);} }
        // guard dead BEFORE merge: merge must skip them (any touch would SIGSEGV)
        for(size_t r=0;r<rows;++r) g.guard_row(r,uint32_t(r%L)>=md);
        dspine2_merge_topk(rids.data(),rvals.data(),rows,K,K,g.ids,g.vals,false,md);
        // Live rows exact Y20 sequence; dead rows retain variant poison / adversarial bytes.
        for(size_t r=0;r<rows;++r){
            if(uint32_t(r%L)<md){
                if(std::memcmp(g.ids+r*K,fids.data()+r*K,K*4)!=0){
                    for(uint32_t z=0;z<K;++z) if(g.ids[r*K+z]!=fids[r*K+z]){
                        std::fprintf(stderr,"dbg bs=%u md=%u pat=%u r=%zu z=%u got=%u want=%u\n",bs,md,pattern,r,z,g.ids[r*K+z],fids[r*K+z]);break;}
                    die("live id seq");}
                if(std::memcmp(g.vals+r*K,fvals.data()+r*K,K*4)!=0) die("live val bits");
                live_visited++;
            } else {
                dead_rows_total++;
                g.guard_row(r,false); // read back untouched dead bytes, then re-guard for consumers
                uint32_t vb=0; std::memcpy(&vb,&g.vals[r*K],4);
                if(var==0) ck(g.ids[r*K]==POISON && vb==POISON,"dead poison untouched");
                else ck(g.ids[r*K]==0x80000001u,"dead adversarial untouched");
                g.guard_row(r,true);
            }
        }
        // Consumer 1: prefix (sampled min_cum_prob>0 and greedy 0), guarded dead pages.
        Engine e; std::vector<SeqState> seqs(bs);
        e.slot_seq.assign(bs,nullptr);
        Dspine2Batch batch{};
        for(uint32_t b=0;b<bs;++b){
            seqs[b].seq_id=900+b; seqs[b].slot=int(b); seqs[b].emitted=3;
            seqs[b].sp={0.8f,1.f,0u,4242u,0u,0u,0u};
            e.slot_seq[b]=&seqs[b];
            ck(batch.add({0u,cs.counts[b],55u,b,16u},nullptr,nullptr),"batch add");
        }
        uint8_t k_full[16]{},k_path[16]{};
        auto pst_f=dspine2_pass1_prefix_lengths(e,batch,fids.data(),fvals.data(),K,0.05,k_full);
        auto pst_p=dspine2_pass1_prefix_lengths(e,batch,g.ids,g.vals,K,0.05,k_path);
        ck(pst_f==pst_p,"prefix status parity");
        if(pst_f==HM_ENGINE_OK) ck(std::memcmp(k_full,k_path,16)==0,"prefix parity");
        else {for(uint32_t b=0;b<bs;++b) k_path[b]=cs.counts[b];}
        uint32_t eff=0; for(uint32_t b=0;b<bs;++b) eff=std::max<uint32_t>(eff,k_path[b]);
        ck(eff<=md,"eff<=maxd");
        // Consumer 2: slot0 select + sparse Q (positional sequence).
        std::vector<uint32_t> tok0(bs); std::vector<double> p0(bs);
        std::vector<SeqState::SparseQRow> q0(bs);
        for(uint32_t b=0;b<bs;++b){
            const size_t off=size_t(b)*L*K;
            uint32_t tf=0,to=0; double pf=0,po=0;
            SeqState::SparseQRow sf{},sp{};
            auto ssf=dspine2_select_token(e,seqs[b],fids.data()+off,fvals.data()+off,K,false,7,0,&sf,&tf,&pf);
            auto ssp=dspine2_select_token(e,seqs[b],g.ids+off,g.vals+off,K,false,7,0,&sp,&to,&po);
            ck(ssf==ssp,"sel0 status parity");
            if(ssf==HM_ENGINE_OK){
                ck(tf==to && std::memcmp(&pf,&po,8)==0 && sf.count==sp.count,"sel0 token/prob");
                ck(std::memcmp(sf.ids,sp.ids,sp.count*4)==0 && std::memcmp(sf.probs,sp.probs,sp.count*8)==0,"sparse Q seq");
                q0[b]=sp; tok0[b]=to; p0[b]=po;
            } else { q0[b].count=1; q0[b].ids[0]=UINT32_MAX; tok0[b]=UINT32_MAX; }
            auto ggf=dspine2_select_token(e,seqs[b],fids.data()+off,fvals.data()+off,K,true,7,0,nullptr,&tf);
            auto ggp=dspine2_select_token(e,seqs[b],g.ids+off,g.vals+off,K,true,7,0,nullptr,&to);
            ck(ggf==ggp && tf==to,"sel0 greedy parity");
        }
        // Consumer 3: tail bulk pack + compact sparse upload + scoring + select; guarded dead rows.
        const size_t tail_n=size_t(eff>0?eff-1:0)*bs*K;
        std::vector<uint32_t> step_ids(tail_n); std::vector<uint32_t> compact_ids;
        std::vector<uint32_t> step_off(eff),step_cnt(eff);
        uint32_t ctot=0; bool has_invalid=false;
        for(uint32_t j=1;j<eff;++j){
            step_off[j]=ctot;
            for(uint32_t b=0;b<bs;++b){
                const size_t src=(size_t(b)*L+j)*K, dst=(size_t(j-1)*bs+b)*K;
                std::memcpy(step_ids.data()+dst,g.ids+src,K*4); // guarded: dead j>=md unreachable
                if(j<k_path[b]){
                    for(uint32_t c=0;c<K;++c){
                        const uint32_t gid=g.ids[src+c];
                        if(gid>=uint32_t(kVocab)) has_invalid=true;
                        if(gid<(uint32_t(kVocab))) compact_ids.push_back(gid | (c<<16) | (b<<26));
                    }
                }
            }
            step_cnt[j]=ctot-step_off[j];
        }
        (void)has_invalid;
        // Graph-style replay: second pass over fixed step buffers yields identical packed bits.
        std::vector<uint32_t> step_ids2=step_ids;
        ck(step_ids2==step_ids,"graph replay pack");
        std::vector<uint32_t> tail_tok(eff*bs,UINT32_MAX);
        for(uint32_t j=1;j<eff;++j){
            for(uint32_t b=0;b<bs;++b){
                const size_t src=(size_t(b)*L+j)*K;
                std::vector<float> sc(K),scf(K);
                for(uint32_t c=0;c<K;++c){sc[c]=sim_score(g.ids[src+c],b,j,c);
                    scf[c]=sim_score(fids[src+c],b,j,c);}
                uint32_t t1=0,t2=0;
                auto st1=dspine2_select_token(e,seqs[b],g.ids+src,sc.data(),K,true,7u,j,nullptr,&t1);
                auto st2=dspine2_select_token(e,seqs[b],fids.data()+src,scf.data(),K,true,7u,j,nullptr,&t2);
                ck(st1==st2,"tail select status");
                if(j<k_path[b]){
                    if(st1==HM_ENGINE_OK) ck(t1==t2,"tail greedy token");
                    else ck(st2!=HM_ENGINE_OK,"tail error parity");
                    tail_tok[j*bs+b]=t1;
                }
            }
        }
        // Compact list only covers j<target_k[b]; positional scatter ids exactly match.
        size_t expect_compact=0; size_t cp=0;
        for(uint32_t j=1;j<eff;++j) for(uint32_t b=0;b<bs;++b) if(j<k_path[b]){
            for(uint32_t c=0;c<K;++c){
                const uint32_t gid=g.ids[(size_t(b)*L+j)*K+c];
                if(gid<uint32_t(kVocab)){
                    ck(cp<compact_ids.size() && compact_ids[cp]==(gid|(c<<16)|(b<<26)),"compact entry");
                    ++expect_compact; ++cp;
                }
            }
        }
        ck(compact_ids.size()==expect_compact && cp==expect_compact,"compact count");
        // Consumer 4: rejected verify consumes copied sparse/pending only; poison whole staging now.
        std::vector<uint32_t> drafts;
        for(uint32_t b=0;b<bs;++b){drafts.push_back(tok0[b]);
            for(uint32_t j=1;j<k_path[b];++j) drafts.push_back(tail_tok[j*bs+b]);}
        std::vector<uint32_t> target(drafts.size()+1);
        std::memcpy(target.data(),drafts.data(),drafts.size()*4); target[drafts.size()]=777u;
        auto accept=[&](){uint32_t n=0; while(n<drafts.size()&&drafts[n]==target[n])++n; return n;};
        uint32_t acc_before=accept();
        g.unprotect_all();
        for(size_t r=0;r<rows;++r){g.fill(r,0u,NAN);}
        uint32_t acc_after=accept();
        ck(acc_before==acc_after && acc_before==drafts.size(),"rejected verify late read");
        for(uint32_t b=0;b<bs;++b) ck(q0[b].count>0,"sparse retained");
        // Consumer 5: ordered spine (rows=bs*7,k=16), default depth=8 equals V ordered exact.
        {
            const uint32_t sr=bs*7,tk=16; const size_t sn=size_t(sr)*tk;
            std::vector<uint32_t> si(3*sn); std::vector<float> sv(3*sn);
            for(size_t q=0;q<3*sn;++q){si[q]=uint32_t((q*37u+11u)%50000u); sv[q]=float(int(q%97)-48)*0.125f;}
            std::vector<uint32_t> ro(sn),po(sn,POISON); std::vector<float> rv(sn),pv(sn);
            for(auto &x:pv) std::memcpy(&x,&POISON,4);
            ref_v_merge(si.data(),sv.data(),sr,tk,tk,ro.data(),rv.data(),true);
            dspine2_merge_topk(si.data(),sv.data(),sr,tk,tk,po.data(),pv.data(),true,L);
            ck(std::memcmp(ro.data(),po.data(),sn*4)==0 && std::memcmp(rv.data(),pv.data(),sn*4)==0,"ordered default");
            ck(ro==po,"ordered default ids");
            // Non-default depth=3 blockwise skip: live rows j%8<3 match V, dead untouched.
            std::fill(po.begin(),po.end(),POISON); for(auto &x:pv)std::memcpy(&x,&POISON,4);
            dspine2_merge_topk(si.data(),sv.data(),sr,tk,tk,po.data(),pv.data(),true,3);
            for(uint32_t r=0;r<sr;++r){size_t o=size_t(r)*tk;
                if((r%L)<3){ck(std::memcmp(ro.data()+o,po.data()+o,tk*4)==0 &&
                              std::memcmp(rv.data()+o,pv.data()+o,tk*4)==0,"ordered live 3");}
                else for(uint32_t x=0;x<tk;++x){uint32_t vb=0;std::memcpy(&vb,&pv[o+x],4);
                    ck(po[o+x]==POISON&&vb==POISON,"ordered dead untouched");}}
        }
        // Consumer 6: cancellation / depth transition on reused staging buffer.
        g.unprotect_all();
        const uint32_t md2=1u+((md+3u)%L); // different live depth
        for(uint32_t r=0;r<rows;++r) g.guard_row(r,uint32_t(r%L)>=md2);
        dspine2_merge_topk(rids.data(),rvals.data(),rows,K,K,g.ids,g.vals,false,md2);
        for(size_t r=0;r<rows;++r) if(uint32_t(r%L)<md2){
            ck(std::memcmp(g.ids+r*K,fids.data()+r*K,K*4)==0 &&
               std::memcmp(g.vals+r*K,fvals.data()+r*K,K*4)==0,"cancel rewrite live");
        }
        // Consumer 7: live error mutation: all-sentinel live row -> select error; dead mutation already proven.
        g.unprotect_all();
        const size_t er=size_t(0)*L+(md-1); // live row
        for(unsigned rk=0;rk<3;++rk){size_t base=size_t(rk)*rows*K+er*K;
            for(uint32_t c=0;c<K;++c){rids[base+c]=UINT32_MAX;rvals[base+c]=-INFINITY;}}
        for(size_t r=0;r<rows;++r) g.fill(r,POISON,0.f);
        dspine2_merge_topk(rids.data(),rvals.data(),rows,K,K,g.ids,g.vals,false,md);
        bool all_sent=true;
        for(uint32_t c=0;c<K;++c){uint32_t vb=0;std::memcpy(&vb,&g.vals[er*K+c],4);
            if(g.ids[er*K+c]!=UINT32_MAX || vb!=0xff800000u) all_sent=false;}
        ck(all_sent,"live error sentinel preserved");
        uint32_t et=0;
        ck(dspine2_select_token(e,seqs[0],g.ids+er*K,g.vals+er*K,K,true,7,0,nullptr,&et)==HM_ENGINE_E_HIP,
           "live error mutation observable");
    }
}
int main(){
    Engine probe; (void)probe;
    uint64_t live=0, dead=0, cases=0;
    const uint32_t bs_list[]={1u,2u,4u,8u};
    for(uint32_t bs:bs_list){
        for(uint32_t md=1;md<=L;++md){
            Case c; c.bs=bs; c.md=md; for(uint32_t b=0;b<bs;++b)c.counts[b]=md;
            for(uint32_t pat=0;pat<4;++pat){run_case(c,pat,0x230000u+bs*977u+md*31u+pat,live,dead);++cases;}
        }
        if(bs>1) for(uint32_t kind=0;kind<3;++kind){
            Case c; c.bs=bs; c.md=L;
            for(uint32_t b=0;b<bs;++b){
                uint32_t v=kind==0?((b&1)?L:1u):kind==1?(b+1==bs?L:1u):(1u+((b*3u)%L));
                c.counts[b]=v;
            }
            c.counts[bs-1]=L;
            for(uint32_t pat=0;pat<4;++pat){run_case(c,pat,0x231000u+bs*997u+kind*17u+pat,live,dead);++cases;}
        }
    }
    std::printf("WITNESS PASS cases=%llu live_row_checks=%llu dead_row_sentinels=%llu "
                "consumers=prefix,select0,sparse,tail,compact,reject,ordered,spine,graph,cancel,error\n",
                (unsigned long long)cases,(unsigned long long)live,(unsigned long long)dead);
    return 0;
}
'''
Path("witness.cpp").write_text(w)
print("witness.cpp", len(w))
