// D226: independent L3 host challenge of repeated-mask W2 sharing under partial overlap.
// Strict C++20. No upstream code compiled or executed; geometry/contracts are reimplemented from pinned texts.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>
using u8=uint8_t; using u16=uint16_t; using u32=uint32_t; using u64=uint64_t; using i32=int32_t;
static constexpr int N=1536,G=224,K=7168,TOPK=10,E=512,RANKS=3,WIN=4;
static constexpr int LANES=768,TILES=24;
static constexpr int HDR=128,SS=1536,CS=768,STRIDE=26112,REC_BYTES=5849216;
static constexpr int NREC=4,MAX_R=16,LIVE=512;
enum { BAD_SHAPE=1,BAD_ACT=2,BAD_SCALE=4,BAD_RESULT=8 };
static inline u32 fb(float x){ return std::bit_cast<u32>(x); }
static inline float bf(u32 u){ return std::bit_cast<float>(u); }
static inline float fadd(float a,float b){ return a+b; }
static inline float fmul(float a,float b){ return a*b; }
static inline float ffma(float a,float b,float c){ return std::fma(a,b,c); }
static double now_ms(){ using namespace std::chrono; return duration<double,std::milli>(steady_clock::now().time_since_epoch()).count(); }
struct Rng{ u64 s; explicit Rng(u64 seed):s(seed){}
  u64 next(){ u64 z=(s+=0x9e3779b97f4a7c15ull); z=(z^(z>>30))*0xbf58476d1ce4e5b9ull; z=(z^(z>>27))*0x94d049bb133111ebull; return z^(z>>31); }
  u32 r32(){ return u32(next()>>32); }
  float unif(float lo,float hi){ return lo+(hi-lo)*float(next()>>40)*(1.0f/16777216.0f); }
};
static float CODE[16];
static void init_code(){ for(u32 c=0;c<16;++c){ u32 m=c&7u; u32 mag=m<2u?m*0x3f000000u:(252u+m)<<22; CODE[c]=bf(mag|((c&8u)<<28)); } }
static float e4m3_code(u32 c){ u32 s=(c>>7)&1u,e=(c>>3)&15u,m=c&7u; float v;
  if(e==15u&&m==7u) v=NAN; else if(e==0u) v=std::ldexp(float(m),-9); else v=std::ldexp(1.0f+0.125f*float(m),int(e)-7); return s?-v:v; }
static inline void wr16(u8* p,u16 v){ std::memcpy(p,&v,2); }
static inline void wr32(u8* p,u32 v){ std::memcpy(p,&v,4); }
static inline void wr64(u8* p,u64 v){ std::memcpy(p,&v,8); }
static u32 crc32_hdr(const u8* p,size_t n){ u32 c=0xffffffffu; for(size_t i=0;i<n;++i){ c^=p[i]; for(int k=0;k<8;++k) c=(c>>1)^(0xedb88320u&(0u-(c&1u))); } return ~c; }
static u64 fnv64(const u8* p,size_t n){ u64 h=1469598103934665603ull; for(size_t i=0;i<n;++i){ h^=p[i]; h*=1099511628211ull; } return h; }
static std::vector<u8> make_pool(){
  std::vector<u8> pool(size_t(NREC)*REC_BYTES,0); Rng r(0xD2265EEDull);
  for(int e=0;e<NREC;++e){
    u8* rec=pool.data()+size_t(e)*REC_BYTES;
    rec[0]='H'; rec[1]='M'; rec[2]='N'; rec[3]='L';
    wr16(rec+4,1); wr16(rec+6,HDR); wr16(rec+8,128); wr16(rec+10,0); wr16(rec+12,0); wr16(rec+14,0);
    wr32(rec+16,N); wr32(rec+20,G); wr32(rec+24,K); wr32(rec+28,0);
    wr64(rec+32,u64(G)*STRIDE); wr64(rec+40,SS); wr64(rec+48,CS); wr64(rec+56,STRIDE);
    for(int g=0;g<G;++g){
      u8* blk=rec+HDR+size_t(g)*STRIDE;
      for(int n=0;n<N;++n) blk[n]=u8(116u+(r.r32()%19u));
      u8* cols=blk+SS; const int nb=32*CS; for(int i=0;i+4<=nb;i+=4){ u32 v=r.r32(); std::memcpy(cols+i,&v,4); }
    }
    wr64(rec+64,fnv64(rec+HDR,u64(G)*STRIDE)); wr32(rec+120,crc32_hdr(rec,120));
  }
  return pool;
}

// ---- D187 routing (reimplemented from pinned source) ----------------------
struct TokenRoute{ std::array<i32,TOPK> id{}; std::array<float,TOPK> w{}; };
static i32 ordered_key(float x){ u32 b=fb(x); if((b&0x7fffffffu)>0x7f800000u) b=0x7f800000u; i32 s=std::bit_cast<i32>(b); u32 ob=(s<0)?(b^0x7fffffffu):b; return std::bit_cast<i32>(ob); }
static bool key_better(i32 ka,i32 kb,u32 a,u32 b){ return ka!=kb ? ka>kb : a<b; }
static float sigmoid_decl(float x){ return float(1.0/(1.0+std::exp(-(double)x))); }
static TokenRoute route_one(const float* logits,const float* bias){
  std::array<i32,E> keys{}; for(int e=0;e<E;++e){ float k=logits[e]+bias[e]; keys[e]=ordered_key(k); }
  std::array<u32,TOPK> best{}; u32 u=0;
  for(u32 e=0;e<E;++e){
    if(u<TOPK){ u32 pos=u++; while(pos>0){ if(!key_better(keys[e],keys[best[pos-1]],e,best[pos-1])) break; best[pos]=best[pos-1]; --pos; } best[pos]=e; }
    else { if(!key_better(keys[e],keys[best[TOPK-1]],e,best[TOPK-1])) continue; u32 pos=TOPK-1; while(pos>0){ if(!key_better(keys[e],keys[best[pos-1]],e,best[pos-1])) break; best[pos]=best[pos-1]; --pos; } best[pos]=e; }
  }
  TokenRoute tr; float sum=0.f;
  for(int k=0;k<TOPK;++k){ tr.id[k]=i32(best[k]); float s=sigmoid_decl(logits[best[k]]); tr.w[k]=s; sum=fadd(sum,s); }
  for(int k=0;k<TOPK;++k) tr.w[k]=fmul((tr.w[k]/sum),3.16f);
  return tr;
}
static std::vector<TokenRoute> route_batch_seed(u32 seed,int S, std::vector<float>& bias_out){
  Rng r(seed); std::vector<float> bias(E); for(float& v:bias) v=r.unif(-0.35f,0.35f);
  std::vector<float> logits(size_t(S)*E); for(float& v:logits) v=r.unif(-3.f,3.f);
  std::vector<TokenRoute> out(S); for(int m=0;m<S;++m) out[m]=route_one(logits.data()+size_t(m)*E,bias.data());
  bias_out=bias; return out;
}
static std::vector<TokenRoute> route_ids(const std::vector<int>& ids,int S){
  std::vector<TokenRoute> out(S);
  for(int m=0;m<S;++m) for(int k=0;k<TOPK;++k){ out[m].id[k]=i32(ids[k]); out[m].w[k]=0.1f; }
  return out;
}
static u32 expert_rank(u32 e){ u32 base=E/RANKS,rem=E%RANKS; u32 lo=0; for(u32 r=0;r<RANKS;++r){ u32 n=base+(r<rem?1:0); if(e<lo+n) return r; lo+=n; } return RANKS; }
static u32 rank_lo(u32 r){ u32 base=E/RANKS,rem=E%RANKS; return r*base+(r<rem?r:rem); }
struct Entry{ u32 gslot,token; };
struct Run{ u32 expert=0,rank=0,local_rec=0; std::vector<Entry> entries; };
struct Job{ u8 S=0; u32 expert=0,rank=0,local_rec=0; std::array<u32,4> gslot{{0,0,0,0}}; };
struct Plan{ int S=0; std::vector<TokenRoute> routes; std::vector<Run> wl_runs,merged_runs; std::vector<Job> wl_jobs,merged_jobs; };
static void make_jobs(const std::vector<Run>& runs,std::vector<Job>& jobs){
  jobs.clear();
  for(const Run& r:runs){
    size_t i=0,c=r.entries.size();
    while(i<c){ size_t rem=c-i; u32 s=rem>=4?4u:(rem>=2?2u:1u); Job j; j.S=u8(s); j.expert=r.expert; j.rank=r.rank; j.local_rec=r.local_rec;
      for(u32 t=0;t<s;++t) j.gslot[t]=r.entries[i+t].gslot;
      jobs.push_back(j); i+=s; }
  }
}
static Plan build_plan(const std::vector<TokenRoute>& routes,int S,bool merged_sens=false){
  Plan p; p.S=S; p.routes=routes;
  // window-local canonical runs
  int nw=(S+WIN-1)/WIN;
  for(int wi=0;wi<nw;++wi){
    int M=std::min(WIN,S-wi*WIN);
    std::vector<u32> uniq; std::vector<int> map(E,-1);
    for(int m=0;m<M;++m) for(int k=0;k<TOPK;++k){ u32 id=u32(routes[wi*WIN+m].id[k]); if(map[id]<0){ map[id]=int(uniq.size()); uniq.push_back(id); } }
    std::sort(uniq.begin(),uniq.end());
    std::vector<Run> wr(uniq.size());
    for(size_t z=0;z<uniq.size();++z){ u32 e=uniq[z]; wr[z].expert=e; wr[z].rank=expert_rank(e); wr[z].local_rec=e-rank_lo(wr[z].rank); map[e]=int(z); }
    for(int m=0;m<M;++m) for(int k=0;k<TOPK;++k){ u32 e=u32(routes[wi*WIN+m].id[k]); int z=map[e]; u32 gs=u32((wi*WIN+m)*TOPK+k); wr[z].entries.push_back(Entry{gs,u32(wi*WIN+m)}); }
    for(auto& r:wr) p.wl_runs.push_back(std::move(r));
  }
  make_jobs(p.wl_runs,p.wl_jobs);
  if(merged_sens){
    std::vector<Run> mr; std::vector<int> map(E,-1);
    for(int m=0;m<S;++m) for(int k=0;k<TOPK;++k){ u32 e=u32(routes[m].id[k]); if(map[e]<0){ map[e]=int(mr.size()); mr.push_back(Run{e,expert_rank(e),e-rank_lo(expert_rank(e)),{}}); } mr[size_t(map[e])].entries.push_back(Entry{u32(m*TOPK+k),u32(m)}); }
    std::sort(mr.begin(),mr.end(),[](const Run&a,const Run&b){ return a.expert<b.expert; });
    p.merged_runs=std::move(mr); make_jobs(p.merged_runs,p.merged_jobs);
  }
  return p;
}
// (D208 source-binding counts are checked in main.)

// ---- Masks: exact constant live count and exact pairwise overlap --------
enum Pattern { P_UNREL=0,P_IDENT=1,P25=2,P50=3,P75=4 };
static const char* pname(int p){ static const char* n[]={"unrelated","identical","p25","p50","p75"}; return n[p]; }
static int common_for(int pat){ return pat==P_IDENT?LIVE: pat==P25?LIVE/4: pat==P50?LIVE/2: pat==P75?3*LIVE/4: 0; }
static std::vector<u32> gen_token_masks(int S,int pat,u64 seed){
  std::vector<u32> masks(size_t(S)*G,0);
  auto setpos=[&](int m,int pos){ masks[size_t(m)*G+pos/32]|=1u<<(pos%32); };
  int common=common_for(pat);
  if(pat==P_UNREL){
    for(int m=0;m<S;++m){ Rng r(seed ^ (u64(m+1)*0x9e3779b97f4a7c15ull)); std::vector<int> perm(K); std::iota(perm.begin(),perm.end(),0);
      for(int i=0;i<LIVE;++i){ int j=i+r.r32()%u32(K-i); std::swap(perm[i],perm[j]); }
      for(int i=0;i<LIVE;++i) setpos(m,perm[i]); }
  } else {
    Rng r(seed ^ (u64(pat+1)*0xbf58476d1ce4e5b9ull)); std::vector<int> perm(K); std::iota(perm.begin(),perm.end(),0);
    int need=common+(pat==P_IDENT?0:S*(LIVE-common));
    if(need>K){ std::fprintf(stderr,"mask construction overflow S=%d pat=%d\n",S,pat); std::exit(3); }
    for(int i=0;i<need;++i){ int j=i+r.r32()%u32(K-i); std::swap(perm[i],perm[j]); }
    int priv=LIVE-common;
    for(int m=0;m<S;++m){ for(int i=0;i<common;++i) setpos(m,perm[i]); for(int i=0;i<priv;++i) setpos(m,perm[common+m*priv+i]); }
  }
  // exact control check
  for(int m=0;m<S;++m){ int cnt=0; for(int g=0;g<G;++g) cnt+=__builtin_popcount(masks[size_t(m)*G+g]); if(cnt!=LIVE){ std::fprintf(stderr,"live count %d != %d\n",cnt,LIVE); std::exit(3); } }
  return masks;
}
static void gen_activations(int S,const std::vector<u32>& tok_masks,u64 seed,std::vector<float>& acts,std::vector<float>& ascs){
  acts.assign(size_t(S)*TOPK*K,0.f); ascs.assign(size_t(S)*TOPK*G,1.f);
  Rng r(seed ^ 0xD202E4A3ull);
  for(int gs=0;gs<S*TOPK;++gs){ int tok=gs/TOPK; const u32* m=&tok_masks[size_t(tok)*G];
    for(int g=0;g<G;++g){ u32 w=m[g]; ascs[size_t(gs)*G+g]=bf((124u+(r.r32()%5u))<<23);
      for(int j=0;j<32;++j){ bool live=(w>>j)&1; float v;
        if(live){ u32 rv=r.r32(); if((rv&15u)==0u) v=(rv&16u)?-0.f:0.f; else { u32 mag=1u+(rv%126u); u32 code=(rv&0x80u)?(mag|0x80u):mag; v=e4m3_code(code); } }
        else v=(r.r32()&4u)?-0.f:0.f;
        acts[size_t(gs)*K+g*32+j]=v;
      }
    }
  }
}

// ---- validation prepass used by skip/grouped ------------------------------
static uint32_t prep_token(const u32* mask,const float* act,const float* asc,int K_live,std::array<u32,G>& need){
  u32 bad=0; int last_used=K_live-32*(G-1);
  for(int g=0;g<G;++g){
    int used=(g==G-1)?last_used:32; u32 um=used==32?0xffffffffu:((1u<<used)-1u); u32 m=mask[g];
    if(m&~um) bad|=BAD_ACT;
    float av=asc[g]; u32 ab=fb(av); if(ab==0u||ab>=0x7f800000u||((ab&0x7fffffu)&&(ab&(ab-1u)))) bad|=BAD_SCALE;
    bool pres=false; u32 nw=0;
    for(int j=0;j<32;++j){ float x=act[g*32+j]; u32 mag=fb(x)&0x7fffffffu; bool live=((m>>j)&1u)!=0;
      if(mag>=0x7f800000u||(mag&&(!live||j>=used))) bad|=BAD_ACT;
      pres = pres || (mag!=0u && mag<(25u<<23));
      if(live||pres) nw|=1u<<j;
    }
    need[g]=nw;
  }
  return bad;
}
static inline void finish_row(const float sums[8][2][32],int tile,int row_i,float* y,u32& bad){
  for(int l=0;l<32;++l){
    float s0=sums[0][row_i][l],s1=sums[1][row_i][l],s2=sums[2][row_i][l],s3=sums[3][row_i][l];
    float s4=sums[4][row_i][l],s5=sums[5][row_i][l],s6=sums[6][row_i][l],s7=sums[7][row_i][l];
    float v0=fadd(s0,s4),v1=fadd(s1,s5),v2=fadd(s2,s6),v3=fadd(s3,s7);
    float z=fadd(fadd(v0,v2),fadd(v1,v3));
    if((fb(z)&0x7fffffffu)>=0x7f800000u){ bad|=BAD_RESULT; continue; }
    int n=tile*64+2*l+row_i; if(n<N) y[n]=z;
  }
}
static inline void group_finalize(float p[2][4][32],const u8* block,int tile,float ascv,int wave,float sums[8][2][32],u32& bad){
  for(int l=0;l<32;++l){
    u16 sc; std::memcpy(&sc,block+tile*64+2*l,2);
    if((sc&255u)==255u||(sc>>8)==255u) bad|=BAD_SCALE;
    for(int i=0;i<2;++i){ unsigned sb=i?(sc>>8)&255u:(sc&255u); float ws=bf(sb?(sb<<23):0x00400000u);
      float v=fadd(fadd(p[i][0][l],p[i][1][l]),fadd(p[i][2][l],p[i][3][l]));
      float term=fmul(fmul(v,ascv),ws); sums[wave][i][l]=fadd(sums[wave][i][l],term);
    }
  }
}

// ---- ARM 0: scanning (A139-style full 32-bit scan/validation) ------------
static u32 run_scan(const u8* rec,const u32* mask,const float* act,const float* asc,float* y,int K_live){
  const u8* body=rec+HDR; u32 bad=0; int last_used=K_live-32*(G-1);
  for(int tile=0;tile<TILES;++tile){
    float sums[8][2][32]={};
    for(int g=0;g<G;++g){
      const u8* block=body+size_t(g)*STRIDE; int wave=g&7; int used=(g==G-1)?last_used:32; u32 um=used==32?0xffffffffu:((1u<<used)-1u); u32 m=mask[g];
      if(m&~um) bad|=BAD_ACT;
      float av=asc[g]; u32 ab=fb(av); if(ab==0u||ab>=0x7f800000u||((ab&0x7fffffu)&&(ab&(ab-1u)))) bad|=BAD_SCALE;
      float p[2][4][32]={}; bool pres=false;
      for(int j=0;j<32;++j){ float x=act[g*32+j]; u32 mag=fb(x)&0x7fffffffu; bool live=((m>>j)&1u)!=0;
        if(mag>=0x7f800000u||(mag&&(!live||j>=used))) bad|=BAD_ACT;
        pres = pres || (mag!=0u && mag<(25u<<23));
        if(!live && !pres) continue;
        const u8* col=block+SS+size_t(j)*CS+tile*32; const unsigned q=(j>>1)&3;
        for(int l=0;l<32;++l){ u8 b=col[l]; p[0][q][l]=ffma(x,CODE[b&15],p[0][q][l]); p[1][q][l]=ffma(x,CODE[b>>4],p[1][q][l]); }
      }
      group_finalize(p,block,tile,av,wave,sums,bad);
    }
    finish_row(sums,tile,0,y,bad); finish_row(sums,tile,1,y,bad);
  }
  return bad;
}

// ---- ARM 1: individually skipping (validate once, ctz active list) --------
static u32 run_skip(const u8* rec,const u32* mask,const float* act,const float* asc,float* y,int K_live){
  std::array<u32,G> need{}; u32 bad=prep_token(mask,act,asc,K_live,need);
  std::array<u16,G+1> off{}; std::array<u8,K> js{}; u16 cnt=0;
  for(int g=0;g<G;++g){ off[g]=cnt; u32 w=need[g]; while(w){ unsigned j=unsigned(__builtin_ctz(w)); js[cnt++]=u8(j); w&=w-1; } }
  off[G]=cnt;
  const u8* body=rec+HDR;
  for(int tile=0;tile<TILES;++tile){
    float sums[8][2][32]={};
    for(int g=0;g<G;++g){
      const u8* block=body+size_t(g)*STRIDE; int wave=g&7; float av=asc[g]; float p[2][4][32]={};
      for(u16 pos=off[g];pos<off[g+1];++pos){ int j=js[pos]; float x=act[g*32+j]; const u8* col=block+SS+size_t(j)*CS+tile*32; unsigned q=(j>>1)&3;
        for(int l=0;l<32;++l){ u8 b=col[l]; p[0][q][l]=ffma(x,CODE[b&15],p[0][q][l]); p[1][q][l]=ffma(x,CODE[b>>4],p[1][q][l]); }
      }
      group_finalize(p,block,tile,av,wave,sums,bad);
    }
    finish_row(sums,tile,0,y,bad); finish_row(sums,tile,1,y,bad);
  }
  return bad;
}

// ---- ARM 2: exact-mask grouped run (shared nibble load; D201 semantics) ---
struct GStats{ u64 hash_words=0,probes=0,cmp_words=0,groups=0,shared_groups=0,shared_entries=0,plan_bytes=0,active_bytes=0,group_bytes=0; };
static u32 run_grouped_run(const u8* rec,const std::vector<Entry>& ents,const std::vector<u32>& tok_masks,const std::vector<float>& acts,const std::vector<float>& ascs,std::vector<float>& y,int K_live,GStats* gst=nullptr){
  const int C=int(ents.size()); if(C<=0) return 0;
  // open-addressing exact grouping
  int cap=1; while(cap<2*C) cap<<=1; std::vector<int> table(cap,-1);
  std::vector<std::vector<int>> groups; std::vector<int> rep;
  for(int i=0;i<C;++i){
    const u32* m=&tok_masks[size_t(ents[i].token)*G]; u64 h=1469598103934665603ull;
    for(int g=0;g<G;++g){ h^=m[g]; h*=1099511628211ull; }
    if(gst) gst->hash_words+=G;
    int slot=int(h)&(cap-1); bool placed=false;
    while(true){ int idx=table[slot]; if(idx<0){ break; }
      if(gst) gst->probes++;
      const u32* rm=&tok_masks[size_t(ents[rep[idx]].token)*G]; bool eq=true;
      for(int g=0;g<G;++g){ if(gst) gst->cmp_words++; if(m[g]!=rm[g]){ eq=false; break; } }
      if(eq){ groups[idx].push_back(i); placed=true; break; }
      slot=(slot+1)&(cap-1);
    }
    if(!placed){ int idx=int(groups.size()); table[slot]=idx; groups.push_back({i}); rep.push_back(i); if(gst) gst->groups++; }
  }
  if(gst){ gst->group_bytes += u64(cap)*4u+u64(C)*8u; for(auto& gr:groups){ if(gr.size()>1){ gst->shared_groups++; gst->shared_entries+=gr.size(); } } }
  u32 badtot=0; const u8* body=rec+HDR;
  for(const auto& gr:groups){
    int R=int(gr.size()); if(R>MAX_R){ std::fprintf(stderr,"group R too large\n"); std::exit(4); }
    std::vector<std::array<u32,G>> need(R); std::vector<int> slots(R);
    for(int r=0;r<R;++r){ int ei=gr[r]; slots[r]=int(ents[ei].gslot); int tok=int(ents[ei].token);
      badtot |= prep_token(&tok_masks[size_t(tok)*G],&acts[size_t(slots[r])*K],&ascs[size_t(slots[r])*G],K_live,need[r]);
    }
    std::array<u16,G+1> off{}; std::array<u8,K> js{}; u16 cnt=0;
    for(int g=0;g<G;++g){ off[g]=cnt; u32 u=0; for(int r=0;r<R;++r) u|=need[r][g]; while(u){ unsigned j=unsigned(__builtin_ctz(u)); js[cnt++]=u8(j); u&=u-1; } }
    off[G]=cnt;
    if(gst){ gst->plan_bytes += u64(G+1)*2u+cnt; }
    for(int tile=0;tile<TILES;++tile){
      float sums[MAX_R][8][2][32]; std::memset(sums,0,sizeof(float)*size_t(R)*8*2*32);
      for(int g=0;g<G;++g){
        const u8* block=body+size_t(g)*STRIDE; int wave=g&7;
        float p[MAX_R][2][4][32]; std::memset(p,0,sizeof(float)*size_t(R)*2*4*32);
        float av[MAX_R]; for(int r=0;r<R;++r) av[r]=ascs[size_t(slots[r])*G+g];
        for(u16 pos=off[g];pos<off[g+1];++pos){ int j=js[pos]; unsigned q=(j>>1)&3;
          bool nr[MAX_R]; float xv[MAX_R]; bool any=false;
          for(int r=0;r<R;++r){ nr[r]=((need[r][g]>>j)&1u)!=0; if(nr[r]){ xv[r]=acts[size_t(slots[r])*K+g*32+j]; any=true; } }
          if(!any) continue;
          const u8* col=block+SS+size_t(j)*CS+tile*32;
          for(int l=0;l<32;++l){ u8 b=col[l]; float cl=CODE[b&15],ch=CODE[b>>4];
            for(int r=0;r<R;++r) if(nr[r]){ p[r][0][q][l]=ffma(xv[r],cl,p[r][0][q][l]); p[r][1][q][l]=ffma(xv[r],ch,p[r][1][q][l]); }
          }
        }
        for(int l=0;l<32;++l){
          u16 sc; std::memcpy(&sc,block+tile*64+2*l,2);
          if((sc&255u)==255u||(sc>>8)==255u) badtot|=BAD_SCALE;
          for(int r=0;r<R;++r){ for(int i=0;i<2;++i){ unsigned sb=i?(sc>>8)&255u:(sc&255u); float ws=bf(sb?(sb<<23):0x00400000u);
            float v=fadd(fadd(p[r][i][0][l],p[r][i][1][l]),fadd(p[r][i][2][l],p[r][i][3][l]));
            float term=fmul(fmul(v,av[r]),ws); sums[r][wave][i][l]=fadd(sums[r][wave][i][l],term);
          } }
        }
      }
      for(int r=0;r<R;++r){ finish_row(sums[r],tile,0,&y[size_t(slots[r])*N],badtot); finish_row(sums[r],tile,1,&y[size_t(slots[r])*N],badtot); }
    }
  }
  return badtot;
}

// ---- ARM 3: D189/D208 panel (S=2/4 union gate; shared scale + nibble) -----
template<int S>
static u32 run_panel_job(const u8* rec,const std::array<u32,4>& gslots,const std::vector<u32>& tok_masks,const std::vector<float>& acts,const std::vector<float>& ascs,std::vector<float>& y,int K_live){
  static_assert(S==2||S==4);
  // staging copies (mask/asc/act) to panel-contiguous layout
  alignas(64) u32 smask[S][G]; alignas(64) float sasc[S][G]; alignas(64) float sact[S][K];
  for(int s=0;s<S;++s){ int gs=int(gslots[s]); int tok=gs/TOPK;
    std::memcpy(smask[s],&tok_masks[size_t(tok)*G],sizeof(u32)*G);
    std::memcpy(sasc[s],&ascs[size_t(gs)*G],sizeof(float)*G);
    std::memcpy(sact[s],&acts[size_t(gs)*K],sizeof(float)*K);
  }
  alignas(64) float py[S][N]; for(int s=0;s<S;++s) for(int n=0;n<N;++n) py[s][n]=bf(0x7fc00001u);
  u32 bad=0; const u8* body=rec+HDR; int last_used=K_live-32*(G-1);
  for(int tile=0;tile<TILES;++tile){
    alignas(64) float sums[S][8][2][32]; std::memset(sums,0,sizeof(float)*size_t(S)*8*2*32);
    for(int g=0;g<G;++g){
      const u8* block=body+size_t(g)*STRIDE; int wave=g&7; int used=(g==G-1)?last_used:32; u32 um=used==32?0xffffffffu:((1u<<used)-1u);
      float av[S]; float p[S][2][4][32]; std::memset(p,0,sizeof(float)*size_t(S)*2*4*32);
      for(int s=0;s<S;++s){ u32 m=smask[s][g]; if(m&~um) bad|=BAD_ACT; float a=sasc[s][g]; av[s]=a; u32 ab=fb(a);
        if(ab==0u||ab>=0x7f800000u||((ab&0x7fffffu)&&(ab&(ab-1u)))) bad|=BAD_SCALE;
      }
      bool pres[S]={}; float x[S];
      for(int j=0;j<32;++j){
        bool need[S]; bool any=false;
        for(int s=0;s<S;++s){ u32 m=smask[s][g]; float xv=sact[s][g*32+j]; x[s]=xv; u32 mag=fb(xv)&0x7fffffffu; bool live=((m>>j)&1u)!=0;
          if(mag>=0x7f800000u||(mag&&(!live||j>=used))) bad|=BAD_ACT;
          pres[s]=pres[s]||(mag!=0u&&mag<(25u<<23)); need[s]=live||pres[s]; any=any||need[s];
        }
        if(!any) continue;
        const u8* col=block+SS+size_t(j)*CS+tile*32; unsigned q=(j>>1)&3;
        for(int l=0;l<32;++l){ u8 b=col[l]; float cl=CODE[b&15],ch=CODE[b>>4];
          for(int s=0;s<S;++s) if(need[s]){ p[s][0][q][l]=ffma(x[s],cl,p[s][0][q][l]); p[s][1][q][l]=ffma(x[s],ch,p[s][1][q][l]); }
        }
      }
      for(int l=0;l<32;++l){
        u16 sc; std::memcpy(&sc,block+tile*64+2*l,2); if((sc&255u)==255u||(sc>>8)==255u) bad|=BAD_SCALE;
        for(int i=0;i<2;++i){ unsigned sb=i?(sc>>8)&255u:(sc&255u); float ws=bf(sb?(sb<<23):0x00400000u);
          for(int s=0;s<S;++s){ float v=fadd(fadd(p[s][i][0][l],p[s][i][1][l]),fadd(p[s][i][2][l],p[s][i][3][l])); float term=fmul(fmul(v,av[s]),ws); sums[s][wave][i][l]=fadd(sums[s][wave][i][l],term); }
        }
      }
    }
    for(int s=0;s<S;++s){ finish_row(sums[s],tile,0,py[s],bad); finish_row(sums[s],tile,1,py[s],bad); }
  }
  for(int s=0;s<S;++s) std::memcpy(&y[size_t(gslots[s])*N],py[s],sizeof(float)*N);
  return bad;
}

// ---- execution dispatcher -------------------------------------------------
static const u32* slot_mask(const std::vector<u32>& tok_masks,int gslot){ return &tok_masks[size_t(gslot/TOPK)*G]; }
static u32 exec_arm(int arm,const Plan& p,const std::vector<u32>& tok_masks,const std::vector<float>& acts,const std::vector<float>& ascs,const std::vector<u8>& pool,int K_live,std::vector<float>& y,GStats* gst=nullptr,bool merged=false){
  const int S=p.S; y.assign(size_t(S*TOPK)*N,bf(0x7fc00001u)); u32 bad=0;
  if(arm==0){ for(int gs=0;gs<S*TOPK;++gs){ const u8* rec=pool.data()+size_t(u32(p.routes[gs/TOPK].id[gs%TOPK])&(NREC-1))*REC_BYTES; bad|=run_scan(rec,slot_mask(tok_masks,gs),&acts[size_t(gs)*K],&ascs[size_t(gs)*G],&y[size_t(gs)*N],K_live); } }
  else if(arm==1){ for(int gs=0;gs<S*TOPK;++gs){ const u8* rec=pool.data()+size_t(u32(p.routes[gs/TOPK].id[gs%TOPK])&(NREC-1))*REC_BYTES; bad|=run_skip(rec,slot_mask(tok_masks,gs),&acts[size_t(gs)*K],&ascs[size_t(gs)*G],&y[size_t(gs)*N],K_live); } }
  else if(arm==2){ const auto& runs=merged?p.merged_runs:p.wl_runs; for(const Run& r:runs){ const u8* rec=pool.data()+size_t(r.expert&(NREC-1))*REC_BYTES; bad|=run_grouped_run(rec,r.entries,tok_masks,acts,ascs,y,K_live,gst); } }
  else if(arm==3){ const auto& jobs=merged?p.merged_jobs:p.wl_jobs; for(const Job& j:jobs){ const u8* rec=pool.data()+size_t(j.expert&(NREC-1))*REC_BYTES;
      if(j.S==1) bad|=run_scan(rec,slot_mask(tok_masks,int(j.gslot[0])),&acts[size_t(j.gslot[0])*K],&ascs[size_t(j.gslot[0])*G],&y[size_t(j.gslot[0])*N],K_live);
      else if(j.S==2) bad|=run_panel_job<2>(rec,j.gslot,tok_masks,acts,ascs,y,K_live);
      else bad|=run_panel_job<4>(rec,j.gslot,tok_masks,acts,ascs,y,K_live);
    } }
  return bad;
}

// ---- pricing counters -----------------------------------------------------
struct Price{
  u64 entries=0,runs=0,jobs=0,j4=0,j2=0,j1=0;
  u64 nibble_bytes=0,scale_bytes=0,act_bytes=0,mask_bytes=0,asc_bytes=0;
  u64 read_cols=0,nibble_sectors=0,scale_sectors=0,raw_lines=0,unique_lines=0;
  u64 fma_ops=0,need_bits=0,bit_checks=0,union_ops=0,lds_bytes=0;
  u64 stage_in=0,stage_copy=0,stage_y=0,y_copy=0,list_bytes=0,sched_ops=0;
  u64 active_bytes=0,plan_bytes=0,group_hash_words=0,group_probes=0,group_cmp_words=0,groups=0,shared_groups=0,shared_entries=0,group_bytes=0;
  u64 recovery_inval=0,recovery_bytes=0;
};
static int need_cols_for_slot(const std::vector<u32>& tok_masks,int gs,int K_live){
  (void)K_live; const u32* m=slot_mask(tok_masks,gs); int c=0; for(int g=0;g<G;++g) c+=__builtin_popcount(m[g]); return c;
}
static Price price_arm(int arm,const Plan& p,const std::vector<u32>& tok_masks,int K_live){
  Price q; int S=p.S; q.entries=S*TOPK; q.runs=p.wl_runs.size(); q.jobs=p.wl_jobs.size();
  for(const Job& j:p.wl_jobs){ if(j.S==4) q.j4++; else if(j.S==2) q.j2++; else q.j1++; }
  if(arm==0||arm==1){
    for(int gs=0;gs<S*TOPK;++gs){ int c=need_cols_for_slot(tok_masks,gs,K_live); q.read_cols+=c; q.need_bits+=c;
      q.nibble_bytes+=u64(c)*LANES; q.scale_bytes+=u64(N)*G; q.nibble_sectors+=u64(TILES)*c; q.scale_sectors+=u64(TILES)*G*2;
      q.raw_lines+=u64(TILES)*(G+c)*128; q.unique_lines+=u64((N/128)*G+(CS/128)*c)*128;
      q.fma_ops+=u64(c)*LANES*2; q.act_bytes+=u64(K)*LANES*4; q.mask_bytes+=u64(G)*LANES*4; q.asc_bytes+=u64(G)*LANES*4;
      q.bit_checks+=u64(G)*32*LANES;
      if(arm==1){ q.active_bytes+=u64(2*(G+1)+c); q.plan_bytes+=u64(2*(G+1)+c); q.mask_bytes+=u64(G)*4; q.act_bytes+=u64(K)*4; }
    }
  } else if(arm==2){
    for(const Run& r:p.wl_runs){ int C=int(r.entries.size()); q.groups+=0; q.group_bytes+=u64(C)*4;
      // grouping hash/compare worst exact replay
      std::vector<int> reps; for(int i=0;i<C;++i){ const u32* m=slot_mask(tok_masks,int(r.entries[i].gslot)); q.group_hash_words+=G; bool found=false;
        for(size_t k=0;k<reps.size();++k){ const u32* rm=slot_mask(tok_masks,int(r.entries[reps[k]].gslot)); q.group_probes++; for(int g=0;g<G;++g){ q.group_cmp_words++; if(m[g]!=rm[g]) break; } if(std::memcmp(m,rm,sizeof(u32)*G)==0){ found=true; break; } }
        if(!found) reps.push_back(i);
      }
      q.groups+=reps.size(); if(reps.size()<size_t(C)){ q.shared_groups++; q.shared_entries+=C; }
      // each exact group shares nibble load (union need) but D201 reloads scales per row
      std::vector<std::vector<int>> grp(reps.size());
      for(int i=0;i<C;++i){ const u32* m=slot_mask(tok_masks,int(r.entries[i].gslot)); int idx=-1; for(size_t k=0;k<reps.size();++k){ if(std::memcmp(m,slot_mask(tok_masks,int(r.entries[reps[k]].gslot)),sizeof(u32)*G)==0){ idx=int(k); break; } } grp[idx].push_back(i); }
      for(auto& gv:grp){ int R=int(gv.size()); std::vector<u32> uni(G,0); for(int i:gv) for(int g=0;g<G;++g) uni[g]|=slot_mask(tok_masks,int(r.entries[i].gslot))[g];
        int c=0; for(int g=0;g<G;++g) c+=__builtin_popcount(uni[g]); q.read_cols+=c; q.need_bits+=c;
        q.nibble_bytes+=u64(c)*LANES; q.scale_bytes+=u64(R)*N*G; q.nibble_sectors+=u64(TILES)*c; q.scale_sectors+=u64(R)*TILES*G*2;
        q.raw_lines+=u64(TILES)*c*128+u64(R)*TILES*G*128; q.unique_lines+=u64((N/128)*G+(CS/128)*c)*128;
        q.fma_ops+=u64(c)*LANES*2*R; q.plan_bytes+=u64(G+1)*2+c; q.active_bytes+=u64(G+1)*2+c; q.group_bytes+=u64(R)*4;
        q.recovery_inval++; q.recovery_bytes+=u64(G+1)*2+c;
      }
    }
  } else {
    for(const Job& j:p.wl_jobs){ int s=j.S; std::vector<u32> uni(G,0);
      for(int i=0;i<s;++i){ const u32* m=slot_mask(tok_masks,int(j.gslot[i])); for(int g=0;g<G;++g) uni[g]|=m[g]; }
      int c=0; for(int g=0;g<G;++g) c+=__builtin_popcount(uni[g]); q.read_cols+=c; q.need_bits+=c;
      q.nibble_bytes+=u64(c)*LANES; q.scale_bytes+=u64(N)*G; q.nibble_sectors+=u64(TILES)*c; q.scale_sectors+=u64(TILES)*G*2;
      q.raw_lines+=u64(TILES)*(G+c)*128; q.unique_lines+=u64((N/128)*G+(CS/128)*c)*128;
      q.fma_ops+=u64(c)*LANES*2*s; q.act_bytes+=u64(s)*K*LANES*4; q.mask_bytes+=u64(s)*G*LANES*4; q.asc_bytes+=u64(s)*G*LANES*4;
      q.bit_checks+=u64(s)*G*32*LANES; q.lds_bytes+=u64(TILES)*s*(256*2*4+64*8*4); q.union_ops+=u64(TILES)*32u*G*32u*(s-1u);
      if(s>=2){ u64 inb=u64(s)*G*(4+4+32*4); q.stage_in+=inb; q.stage_copy+=2*inb; q.stage_y+=u64(s)*N*4; q.y_copy+=u64(s)*N*4; }
      q.list_bytes+=24+8*s+64; q.sched_ops+=4+2*s;
    }
  }
  return q;
}

// ---- main: D208 bind, matrix, controls, pricing --------------------------
static const int kSharedIds[TOPK]={12,45,78,111,144,177,210,243,276,309};
struct CtlBase{ Plan plan; std::vector<u32> tm; std::vector<float> acts,ascs; };
static CtlBase make_ctl_base(){
  CtlBase c; std::vector<int> ids(kSharedIds,kSharedIds+TOPK); auto routes=route_ids(ids,2);
  c.plan=build_plan(routes,2,false); c.tm=gen_token_masks(2,P_IDENT,0xC0FFEEu);
  gen_activations(2,c.tm,0xACE5u,c.acts,c.ascs);
  return c;
}
static bool parity4(const std::array<std::vector<float>,4>& ys,const std::array<u32,4>& bads,int S,u64& mism,u64& badmism){
  mism=0; badmism=0; const size_t n=size_t(S*TOPK)*N;
  for(int a=1;a<4;++a){
    if(bads[a]!=bads[0]) badmism++;
    for(size_t i=0;i<n;++i) if(fb(ys[a][i])!=fb(ys[0][i])) mism++;
  }
  return mism==0 && badmism==0;
}
static void exec4(const CtlBase& c,const std::vector<u8>& pool,int K_live,std::array<std::vector<float>,4>& ys,std::array<u32,4>& bads){
  for(int a=0;a<4;++a) bads[a]=exec_arm(a,c.plan,c.tm,c.acts,c.ascs,pool,K_live,ys[a]);
}
int main(int argc,char** argv){
  int reps=2; bool smoke=false;
  if(argc>1) reps=std::atoi(argv[1]);
  if(argc>2 && std::string(argv[2])=="smoke") smoke=true;
  if(reps<1) reps=1;
  init_code(); auto pool=make_pool();
  std::printf("D226 independent L3 host challenge; N=%d K=%d G=%d topk=%d live=%d reps=%d\n",N,K,G,TOPK,LIVE,reps);
  std::printf("record_bytes=%d pool_records=%d pool_bytes=%zu\n",REC_BYTES,NREC,pool.size());
  // D208 source-binding check (published window-local w4 run/job counts).
  int bind_fail=0;
  struct Exp{ u32 seed; int S; int runs,j4,j2,j1; };
  const Exp exps[]={ {1371,1,10,0,0,10},{1371,2,18,0,2,16},{1371,4,34,0,6,28},{1371,8,72,0,8,64},{1371,16,148,0,12,136},
                     {37,1,10,0,0,10},{37,2,20,0,0,20},{37,4,38,0,2,36},{37,8,77,0,3,74},{37,16,152,0,8,144} };
  for(const Exp& e:exps){ std::vector<float> b; auto routes=route_batch_seed(e.seed,e.S,b); Plan p=build_plan(routes,e.S,false);
    int j4=0,j2=0,j1=0; for(auto& j:p.wl_jobs){ if(j.S==4)j4++; else if(j.S==2)j2++; else j1++; }
    bool ok=(int(p.wl_runs.size())==e.runs&&j4==e.j4&&j2==e.j2&&j1==e.j1); if(!ok) bind_fail++;
    std::printf("D208BIND seed=%u S=%d exp=%d/%d/%d/%d got=%zu/%d/%d/%d %s\n",e.seed,e.S,e.runs,e.j4,e.j2,e.j1,p.wl_runs.size(),j4,j2,j1,ok?"PASS":"FAIL");
  }
  std::printf("D208BIND_RESULT fails=%d\n",bind_fail);
  std::printf("SCEN_HEADER\tseed\tS\tpat\truns\tC1\tC2\tC3\tC4\tjobs4\tjobs2\tjobs1\tpair_ov_pct\tmerged_jobs\tsched_ms\n");
  std::printf("ARM_HEADER\tseed\tS\tpat\tarm\tmin_ms\tmed_ms\tmax_ms\tbad\tparity_fail\tnibble_B\tscale_B\tread_cols\tnsect\tssect\traw_lines\tuniq_lines\tfma\tneed_bits\tbit_checks\tunion_ops\tlds_B\tstage_in\tstage_copy\tstage_y\tlist_B\tsched_ops\tactive_B\tplan_B\tghash\tgprobe\tgcmp\tgroups\tshared_groups\tshared_entries\tgroup_B\trecovery_ops\trecovery_B\tchecksum\n");
  u64 total_slots=0,total_parity_mism=0,total_badmism=0,total_arm_words=0; int scen_n=0;
  auto run_scenario=[&](u32 seed,int S,int pat,const std::vector<TokenRoute>& routes,bool smoke_only){
    u64 t0=now_ms(); Plan p=build_plan(routes,S,true); double plan_build_ms=now_ms()-t0;
    auto tm=gen_token_masks(S,pat,u64(seed)*0x9e3779b97f4a7c15ull ^ u64(pat+1)*0x94d049bb133111ebull);
    std::vector<float> acts,ascs; gen_activations(S,tm,u64(seed)*1000003ull+u64(S)*9176ull+u64(pat)*77ull+12345ull,acts,ascs);
    // schedule timing (wl only) repeated, includes run/job build
    double scheds[3]; for(int i=0;i<3;++i){ double a=now_ms(); Plan tp=build_plan(routes,S,false); double b=now_ms(); scheds[i]=b-a; (void)tp; }
    std::sort(scheds,scheds+3); double sched_ms=scheds[1];
    // realized mask overlap avg
    double ovavg=-1.0; if(S>=2){ double acc=0; int pairs=0; for(int a=0;a<S;++a) for(int b=a+1;b<S;++b){ int inter=0; for(int g=0;g<G;++g) inter+=__builtin_popcount(tm[size_t(a)*G+g]&tm[size_t(b)*G+g]); acc+=100.0*double(inter)/double(LIVE); pairs++; } ovavg=acc/pairs; }
    int c1=0,c2=0,c3=0,c4=0; for(auto& r:p.wl_runs){ int c=int(r.entries.size()); if(c==1)c1++; else if(c==2)c2++; else if(c==3)c3++; else c4++; }
    int j4=0,j2=0,j1=0; for(auto& j:p.wl_jobs){ if(j.S==4)j4++; else if(j.S==2)j2++; else j1++; }
    std::printf("SCEN\t%u\t%d\t%s\t%zu\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.2f\t%zu\t%.4f\n",seed,S,pname(pat),p.wl_runs.size(),c1,c2,c3,c4,j4,j2,j1,ovavg,p.merged_jobs.size(),sched_ms);
    std::array<std::vector<float>,4> y; std::array<u32,4> bad{};
    // correctness pass (also warmup)
    for(int a=0;a<4;++a) bad[a]=exec_arm(a,p,tm,acts,ascs,pool,K,y[a]);
    (void)plan_build_ms; (void)smoke_only;
    u64 mism=0,badm=0; bool par=parity4(y,bad,S,mism,badm);
    if(bad[0]!=0){ std::printf("NONZERO_BAD seed=%u S=%d pat=%s bad=%u\n",seed,S,pname(pat),bad[0]); }
    total_parity_mism+=mism; total_badmism+=badm; total_arm_words+=3ull*S*TOPK*N;
    if(par==false) std::printf("PARITY_FAIL seed=%u S=%d pat=%s mism=%llu badm=%llu bad=%u/%u/%u/%u\n",seed,S,pname(pat),(unsigned long long)mism,(unsigned long long)badm,bad[0],bad[1],bad[2],bad[3]);
    std::vector<std::vector<double>> ts(4,std::vector<double>(reps,0));
    for(int r=0;r<reps;++r){ for(int a=0;a<4;++a){ double a0=now_ms(); std::vector<float> tmp; GStats gs; u32 bb=exec_arm(a,p,tm,acts,ascs,pool,K,tmp,a==2?&gs:nullptr); double a1=now_ms(); ts[a][r]=a1-a0; (void)bb; } }
    for(int a=0;a<4;++a){
      auto v=ts[a]; std::sort(v.begin(),v.end()); double mn=v.front(),mx=v.back(),med=v[v.size()/2];
      Price q=price_arm(a,p,tm,K); u64 chk=1469598103934665603ull; for(size_t i=0;i<y[a].size();++i){ chk^=fb(y[a][i]); chk*=1099511628211ull; }
      std::printf("ARM\t%u\t%d\t%s\t%d\t%.4f\t%.4f\t%.4f\t%u\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\n",
        seed,S,pname(pat),a,mn,med,mx,bad[a],(a==0?u64(0):mism),q.nibble_bytes,q.scale_bytes,q.read_cols,q.nibble_sectors,q.scale_sectors,q.raw_lines,q.unique_lines,q.fma_ops,q.need_bits,q.bit_checks,q.union_ops,q.lds_bytes,q.stage_in,q.stage_copy,q.stage_y,q.list_bytes,q.sched_ops,q.active_bytes,q.plan_bytes,q.group_hash_words,q.group_probes,q.group_cmp_words,q.groups,q.shared_groups,q.shared_entries,q.group_bytes,q.recovery_inval,q.recovery_bytes,chk);
    }
    total_slots+=S*TOPK; scen_n++;
  };
  if(smoke){
    std::vector<float> b; auto routes=route_batch_seed(37,4,b); run_scenario(37,4,P50,routes,true);
  } else {
    for(u32 seed:{37u,1371u,239u}) for(int S:{1,2,4,8,16}){
      std::vector<float> b; auto routes=route_batch_seed(seed,S,b);
      for(int pat=0;pat<5;++pat) run_scenario(seed,S,pat,routes,false);
    }
  }
  std::printf("MATRIX_SUMMARY scenarios=%d slots=%llu parity_mism=%llu bad_mism=%llu compare_words=%llu\n",scen_n,(unsigned long long)total_slots,(unsigned long long)total_parity_mism,(unsigned long long)total_badmism,(unsigned long long)total_arm_words);
  if(smoke) return 0;
  // ---------------- controls ----------------
  CtlBase base=make_ctl_base(); int ctl_fail=0, ctl_checks=0;
  auto report_ctl=[&](const char* name,const std::array<u32,4>& bads,u32 expbad,u64 mism,u64 badm){
    bool eq=(bads[0]==bads[1]&&bads[1]==bads[2]&&bads[2]==bads[3]); bool ok=(mism==0&&badm==0&&eq&&bads[0]==expbad);
    ctl_checks++; if(!ok) ctl_fail++;
    std::printf("CONTROL\t%s\tbad=%u,%u,%u,%u\texp=%u\tmism=%llu\tbadm=%llu\t%s\n",name,bads[0],bads[1],bads[2],bads[3],expbad,(unsigned long long)mism,(unsigned long long)badm,ok?"PASS":"FAIL");
  };
  auto run_and_report=[&](const char* name,CtlBase c,int K_live,u32 expbad){
    std::array<std::vector<float>,4> ys; std::array<u32,4> bads; exec4(c,pool,K_live,ys,bads); u64 m=0,bm=0; parity4(ys,bads,2,m,bm); report_ctl(name,bads,expbad,m,bm);
  };
  // valid base
  run_and_report("valid_base",base,K,0);
  // invalid asc variants (dead group 0 of token 0 slot 0)
  for(int variant=0;variant<3;++variant){
    CtlBase c=base; c.tm[0*G+0]=0; for(int gs=0;gs<TOPK;++gs) for(int j=0;j<32;++j) c.acts[size_t(gs)*K+0*32+j]=0.f;
    float badasc=variant==0?0.f:(variant==1?1.5f:bf(0x7f800000u)); c.ascs[0*G+0]=badasc;
    u32 exp=(variant==2)?u32(BAD_SCALE|BAD_RESULT):u32(BAD_SCALE);
    char nm[64]; std::snprintf(nm,sizeof nm,"invalid_asc_v%d",variant); run_and_report(nm,c,K,exp);
  }
  // invalid weight scale 255 in last group,last row, dead last group with zero acts
  {
    CtlBase c=base;
    for(int t=0;t<2;++t) c.tm[size_t(t)*G+G-1]=0;
    for(int gs=0;gs<2*TOPK;++gs) for(int j=0;j<32;++j) c.acts[size_t(gs)*K+(G-1)*32+j]=0.f;
    std::array<u8,NREC> old{}; for(int e=0;e<NREC;++e){ u8* rec=pool.data()+size_t(e)*REC_BYTES; u8* blk=rec+HDR+size_t(G-1)*STRIDE; old[e]=blk[N-1]; blk[N-1]=255; }
    run_and_report("invalid_weight_scale_dead_last_row",c,K,BAD_SCALE|BAD_RESULT);
    for(int e=0;e<NREC;++e){ u8* rec=pool.data()+size_t(e)*REC_BYTES; u8* blk=rec+HDR+size_t(G-1)*STRIDE; blk[N-1]=old[e]; }
  }
  // tail K_live=7160 sanitized base
  int Klive=7160;
  auto tail_base=[&](){ CtlBase c=base; for(int t=0;t<2;++t){ c.tm[size_t(t)*G+G-1]&=(1u<<24)-1u; }
    for(int gs=0;gs<2*TOPK;++gs) for(int j=24;j<32;++j) c.acts[size_t(gs)*K+(G-1)*32+j]=0.f;
    return c; };
  { CtlBase c=tail_base(); run_and_report("tail_valid",c,Klive,0); }
  { CtlBase c=tail_base(); c.tm[0*G+G-1]|=1u<<31; // live bit beyond K_live tail, zero act
    run_and_report("stale_mask_tail_bit",c,Klive,BAD_ACT); }
  { CtlBase c=tail_base(); c.tm[0*G+G-1]&=~(1u<<31); for(int gs=0;gs<TOPK;++gs) c.acts[size_t(gs)*K+(G-1)*32+31]=1.0f;
    run_and_report("stale_mask_hidden_live_input",c,Klive,BAD_ACT); }
  // dead nonzero activation at K=7168
  { CtlBase c=base; c.tm[0*G+0]&=~1u; for(int gs=0;gs<TOPK;++gs) c.acts[size_t(gs)*K+0]=1.0f; run_and_report("dead_nonzero_act",c,K,BAD_ACT); }
  // preserve-zero tiny live activation with dead signed-zero columns
  { CtlBase c=base; c.tm[0*G+0]=1u; for(int gs=0;gs<TOPK;++gs){ float* a=&c.acts[size_t(gs)*K]; for(int j=0;j<32;++j) a[j]=0.f; a[0]=bf(24u<<23); a[1]=-0.f; a[2]=0.f; a[3]=-0.f; for(int j=4;j<32;++j) a[j]=(j&1)?-0.f:0.f; }
    run_and_report("preserve_zero_tiny",c,K,0); }
  // nonfinite activation live
  { CtlBase c=base; c.tm[0*G+0]=1u; for(int gs=0;gs<TOPK;++gs) for(int j=0;j<32;++j) c.acts[size_t(gs)*K+j]=0.f; c.acts[0]=bf(0x7f800000u); run_and_report("nonfinite_act",c,K,BAD_ACT|BAD_RESULT); }
  // stale-reuse negative control: step1 live bit contribution vs step2 mask cleared with hidden nonzero act
  {
    CtlBase s1=base; s1.tm[0*G+0]|=1u; for(int gs=0;gs<TOPK;++gs) for(int j=0;j<32;++j) s1.acts[size_t(gs)*K+j]=0.f;
    for(int gs=0;gs<TOPK;++gs) s1.acts[size_t(gs)*K]=1.0f;
    CtlBase s2=s1; s2.tm[0*G+0]&=~1u; // fresh masks now report dead nonzero activity; stale plan would still include bit0
    std::array<std::vector<float>,4> y1,y2; std::array<u32,4> b1{},b2{};
    exec4(s1,pool,K,y1,b1); exec4(s2,pool,K,y2,b2);
    u64 changed=0; for(size_t i=0;i<y1[2].size();++i) if(fb(y1[2][i])!=fb(y2[2][i])) changed++;
    bool ok=(changed>0 && b2[2]!=b1[2] && (b2[2]&BAD_ACT) && (b2[0]==b2[1]&&b2[1]==b2[2]&&b2[2]==b2[3]));
    ctl_checks++; if(!ok) ctl_fail++;
    std::printf("NEG\tstale_reuse_changed_outputs=%llu\tstale_bad=%u\tfresh_bad=%u\t%s\n",(unsigned long long)changed,b1[2],b2[2],ok?"PASS":"FAIL");
  }
  std::printf("CONTROL_SUMMARY checks=%d fails=%d\n",ctl_checks,ctl_fail);
  return (bind_fail||ctl_fail||total_parity_mism||total_badmism)?1:0;
}
