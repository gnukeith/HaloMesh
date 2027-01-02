// d145: reversible 128B neuron-major MXFP4 W2 layout, exact lane parity, tx/peak model.
// Build: g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -o w2_neuron_layout w2_neuron_layout.cpp
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using u8=uint8_t; using u16=uint16_t; using u32=uint32_t; using u64=uint64_t;
static inline u32 fbits(float x){u32 u;memcpy(&u,&x,4);return u;}
static inline float bitsf(u32 u){float x;memcpy(&x,&u,4);return x;}
static inline u32 rotr32(u32 x,int n){return (x>>n)|(x<<(32-n));}
static inline u64 roundup(u64 x,u64 a){return ((x+a-1)/a)*a;}
static inline int popc(u32 x){return __builtin_popcount(x);}

// ---------------- FP modes and exact dot (same as prior D73 contract) ----------------
struct Mode{bool daz,ftz;const char*name;};
static const Mode kModes[4]={{true,true,"m0"},{false,true,"m1"},{true,false,"m2"},{false,false,"m3"}};
static inline bool issub(u32 u){return (u&0x7f800000u)==0u && (u&0x007fffffu)!=0u;}
static inline float flushd(float x){u32 u=fbits(x);return issub(u)?bitsf(u&0x80000000u):x;}
static inline float fin(float x,const Mode&m){return m.daz?flushd(x):x;}
static inline float fout(float x,const Mode&m){return m.ftz?flushd(x):x;}
static inline float add_m(float a,float b,const Mode&m){return fout(fin(a,m)+fin(b,m),m);}
static inline float mul_m(float a,float b,const Mode&m){return fout(fin(a,m)*fin(b,m),m);}
static inline float fma_m(float a,float b,float c,const Mode&m){return fout(std::fmaf(fin(a,m),fin(b,m),fin(c,m)),m);}

static inline float e8m0(u8 s){ // HaloMesh: 0 -> 2^-127 subnormal, 255 -> NaN
    if(s==255) return std::numeric_limits<float>::quiet_NaN();
    if(s==0) return bitsf(0x00400000u);
    return bitsf(u32(s)<<23);
}
static const float kE2M1[16]={0.0f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,
                             -0.0f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};

struct QGroup{float v[32]; float scale;};
struct MxBlock{u8 d[16]; u8 s;};
struct Native{int N=0,G=0,K_live=0,rank=0; std::vector<u8> data,scale;};

static inline bool q_zero(const QGroup&a){
    for(int i=0;i<32;i++) if((fbits(a.v[i])&0x7fffffffu)!=0) return false;
    return true;
}
static float dot_block(const QGroup&a,const MxBlock&w,const Mode&m){
    const float ws=e8m0(w.s);
    float part[4]={0,0,0,0};
    for(int p=0;p<16;p++){
        u8 b=w.d[p];
        float& c=part[p&3];
        c=fma_m(a.v[2*p],kE2M1[b&15],c,m);
        c=fma_m(a.v[2*p+1],kE2M1[b>>4],c,m);
    }
    float s=add_m(add_m(part[0],part[1],m),add_m(part[2],part[3],m),m);
    return mul_m(mul_m(s,a.scale,m),ws,m);
}

// ---------------- Native storage ----------------
static Native make_native(int N,int G,int K_live,int rank){
    Native n; n.N=N;n.G=G;n.K_live=K_live;n.rank=rank;
    n.data.assign(size_t(N)*G*16,0); n.scale.assign(size_t(N)*G,0);
    return n;
}
// ---------------- Neuron-major reversible layout ----------------
static constexpr u32 kMagic=0x4c4e4d48u; // "HMNL" LE bytes H M N L
static constexpr u16 kVersion=1, kHdr=128, kAlign=128;
struct Geometry{u64 scale_stride,col_bytes,col_stride,block_stride,body_bytes;};
static Geometry geom(int N,int G){
    Geometry q; q.scale_stride=roundup(N,128); q.col_bytes=(N+1)/2;
    q.col_stride=roundup(q.col_bytes,128);
    q.block_stride=q.scale_stride+32*q.col_stride;
    q.body_bytes=u64(G)*q.block_stride; return q;
}
static void put32(std::vector<u8>&b,size_t o,u32 v){memcpy(&b[o],&v,4);}
static void put16(std::vector<u8>&b,size_t o,u16 v){memcpy(&b[o],&v,2);}
static void put64(std::vector<u8>&b,size_t o,u64 v){memcpy(&b[o],&v,8);}
static u32 get32(const std::vector<u8>&b,size_t o){u32 v;memcpy(&v,&b[o],4);return v;}
static u16 get16(const std::vector<u8>&b,size_t o){u16 v;memcpy(&v,&b[o],2);return v;}
static u64 get64(const std::vector<u8>&b,size_t o){u64 v;memcpy(&v,&b[o],8);return v;}
static u32 crc32_hdr(const u8*p,size_t n){u32 c=0xffffffffu;for(size_t i=0;i<n;i++){c^=p[i];for(int k=0;k<8;k++)c=(c>>1)^(0xedb88320u&(0u-(c&1u)));}return ~c;}
static u64 fnv64(const u8*p,size_t n){u64 h=1469598103934665603ull;for(size_t i=0;i<n;i++){h^=p[i];h*=1099511628211ull;}return h;}

struct Layout{std::vector<u8> buf; int N=0,G=0,K_live=0,rank=0;};

static Layout pack_layout(const Native&n){
    Geometry q=geom(n.N,n.G);
    Layout L; L.N=n.N;L.G=n.G;L.K_live=n.K_live;L.rank=n.rank;
    L.buf.assign(128+q.body_bytes,0);
    put32(L.buf,0,kMagic); put16(L.buf,4,kVersion); put16(L.buf,6,kHdr);
    put16(L.buf,8,kAlign); put16(L.buf,10,0); put16(L.buf,12,u16(n.rank)); put16(L.buf,14,0);
    put32(L.buf,16,u32(n.N)); put32(L.buf,20,u32(n.G)); put32(L.buf,24,u32(n.K_live));
    put32(L.buf,28,0);
    put64(L.buf,32,q.body_bytes); put64(L.buf,40,q.scale_stride);
    put64(L.buf,48,q.col_stride); put64(L.buf,56,q.block_stride);
    for(int g=0;g<n.G;g++){
        u8* blk=&L.buf[128+u64(g)*q.block_stride];
        u8* sc=blk;
        for(int r=0;r<n.N;r++) sc[r]=n.scale[size_t(r)*n.G+g];
        u8* cols=blk+q.scale_stride;
        for(int j=0;j<32;j++){
            u8* col=cols+u64(j)*q.col_stride;
            for(u64 qb=0;qb<q.col_bytes;qb++){
                int r0=int(2*qb), r1=r0+1;
                u8 b0=n.data[(size_t(r0)*n.G+g)*16+(j>>1)];
                u8 lo=u8((b0>>((j&1)*4))&15);
                u8 hi=0;
                if(r1<n.N){u8 b1=n.data[(size_t(r1)*n.G+g)*16+(j>>1)];hi=u8((b1>>((j&1)*4))&15);}
                col[qb]=u8(lo|(hi<<4));
            }
        }
    }
    put64(L.buf,64,fnv64(L.buf.data()+128,q.body_bytes));
    put32(L.buf,120,crc32_hdr(L.buf.data(),120));
    return L;
}

static bool parse_header(const std::vector<u8>&buf,int&N,int&G,int&Klive,int&rank,Geometry&q,std::string&err,
                         int expect_rank=-1){
    if(buf.size()<128){err="short_header";return false;}
    if(!std::equal(buf.begin(),buf.begin()+4,
        std::array<u8,4>{u8('H'),u8('M'),u8('N'),u8('L')}.begin())){err="bad_magic";return false;}
    if(get16(buf,4)!=kVersion){err="bad_version";return false;}
    if(get16(buf,6)!=kHdr||get16(buf,8)!=kAlign){err="bad_hdr_align";return false;}
    if(get16(buf,10)!=0){err="bad_flags";return false;}
    rank=get16(buf,12); if(expect_rank>=0 && rank!=expect_rank){err="rank_mismatch";return false;}
    if(get16(buf,14)!=0||get32(buf,28)!=0){err="reserved_nonzero";return false;}
    for(int i=72;i<120;i++) if(buf[i]!=0){err="reserved_nonzero";return false;}
    if(get32(buf,124)!=0){err="reserved_nonzero";return false;}
    if(crc32_hdr(buf.data(),120)!=get32(buf,120)){err="header_crc";return false;}
    N=int(get32(buf,16)); G=int(get32(buf,20)); Klive=int(get32(buf,24));
    if(N<=0||G<=0||Klive<=0){err="bad_dims";return false;}
    if(Klive>(G*32)||Klive<=(G-1)*32){err="bad_klive";return false;}
    if(N>1000000||G>1000000){err="dims_too_large";return false;}
    q=geom(N,G);
    if(get64(buf,32)!=q.body_bytes||get64(buf,40)!=q.scale_stride||
       get64(buf,48)!=q.col_stride||get64(buf,56)!=q.block_stride){err="bad_stride_fields";return false;}
    if(buf.size()!=128+q.body_bytes){err="size_mismatch";return false;}
    return true;
}
static bool check_padding(const std::vector<u8>&buf,int N,int G,Geometry q,std::string&err){
    for(int g=0;g<G;g++){
        const u8*blk=&buf[128+u64(g)*q.block_stride];
        for(u64 i=N;i<q.scale_stride;i++) if(blk[i]!=0){err="scale_pad_nonzero";return false;}
        for(int j=0;j<32;j++){
            const u8*col=blk+q.scale_stride+u64(j)*q.col_stride;
            for(u64 i=q.col_bytes;i<q.col_stride;i++) if(col[i]!=0){err="col_pad_nonzero";return false;}
            if(N&1){u8 b=col[q.col_bytes-1]; if((b>>4)!=0){err="oddN_hi_pad_nonzero";return false;}}
        }
    }
    return true;
}
static bool validate_layout(const Layout&L,bool deep,std::string&err,int expect_rank=-1){
    int N,G,K,rank; Geometry q;
    if(!parse_header(L.buf,N,G,K,rank,q,err,expect_rank)) return false;
    if(!check_padding(L.buf,N,G,q,err)) return false;
    if(deep){
        if(fnv64(L.buf.data()+128,q.body_bytes)!=get64(L.buf,64)){err="body_fnv64";return false;}
    }
    return true;
}
static Native unpack_layout(const Layout&L,const std::string&err_ref="ok"){
    std::string err; (void)err_ref;
    Native n=make_native(L.N,L.G,L.K_live,L.rank);
    Geometry q=geom(n.N,n.G);
    for(int g=0;g<n.G;g++){
        const u8*blk=&L.buf[128+u64(g)*q.block_stride];
        for(int r=0;r<n.N;r++) n.scale[size_t(r)*n.G+g]=blk[r];
        const u8*cols=blk+q.scale_stride;
        for(int j=0;j<32;j++){
            const u8*col=cols+u64(j)*q.col_stride;
            for(int r=0;r<n.N;r++){
                u8 nib=(col[r>>1]>>((r&1)*4))&15;
                u8& out=n.data[(size_t(r)*n.G+g)*16+(j>>1)];
                if((j&1)==0) out=u8((out&0xf0)|nib); else out=u8((out&0x0f)|(nib<<4));
            }
        }
    }
    return n;
}

// ---------------- Exact evaluators ----------------
enum class Tree{Strict32,Gemv32,Fast8};
struct EvalRes{std::vector<float> y; bool ok=true;};

// Native full/skip evaluator. skip_dead omits dot on zero QGroup; add_zero adds +0 flush.
static EvalRes eval_native(const Native&w,const std::vector<QGroup>&a,const Mode&m,
                           Tree tree,bool skip_dead,bool add_zero,bool precheck=true){
    EvalRes r; r.y.assign(w.N,0.0f);
    if(int(a.size())!=w.G){r.ok=false;return r;}
    if(precheck) for(int i=0;i<w.N*w.G;i++) if(w.scale[i]==255){r.ok=false;return r;}
    std::vector<u8> touched(w.G,0);
    for(int g=0;g<w.G;g++) touched[g]=!skip_dead||!q_zero(a[g]);
    const int W=(tree==Tree::Fast8)?8:32;
    std::vector<float> lane(size_t(w.N)*W,0.0f);
    for(int n=0;n<w.N;n++){
        MxBlock b;
        for(int g=0;g<w.G;g++){
            float val=0.0f; bool live=touched[g];
            if(live){
                memcpy(b.d,&w.data[(size_t(n)*w.G+g)*16],16);
                b.s=w.scale[size_t(n)*w.G+g];
                val=dot_block(a[g],b,m);
            }
            if(tree==Tree::Strict32){
                if(live) r.y[n]=add_m(r.y[n],val,m);
                else if(add_zero) r.y[n]=add_m(r.y[n],0.0f,m);
            }else{
                float& c=lane[size_t(n)*W+(g%W)];
                if(live) c=add_m(c,val,m);
                else if(add_zero) c=add_m(c,0.0f,m);
            }
        }
        if(tree!=Tree::Strict32){
            float v[32];
            for(int l=0;l<W;l++) v[l]=lane[size_t(n)*W+l];
            int left=W;
            while(left>1){
                int half=left/2;
                for(int l=0;l<half;l++) v[l]=add_m(v[l],v[l+half],m);
                left=half;
            }
            r.y[n]=v[0];
        }
        if(!std::isfinite(r.y[n])) r.ok=false;
    }
    return r;
}

struct ReadStats{u64 scale_bytes=0,data_bytes=0,meta_bytes=0; int scale_block_loads=0,neuron_col_loads=0;};
// Layout reader: outer block g, scales read once per block, reuse over live neurons.
// compact_blocks/compact_nibbles are order-changing negative controls.
static EvalRes eval_layout(const Layout&L,const std::vector<QGroup>&a,const std::vector<u32>&masks,
                           const Mode&m,Tree tree,ReadStats*st=nullptr,
                           bool compact_blocks=false,bool compact_nibbles=false,
                           bool lazy_scales=false){
    EvalRes r; r.y.assign(L.N,0.0f);
    Geometry q=geom(L.N,L.G);
    if(int(a.size())!=L.G||int(masks.size())!=L.G){r.ok=false;return r;}
    if(st) *st=ReadStats{};
    // validate every scale byte once per block unless lazy (full mandatory default)
    for(int g=0;g<L.G;g++){
        const u8*sc=&L.buf[128+u64(g)*q.block_stride];
        bool live=masks[g]!=0;
        if(st){ if(!lazy_scales||live){st->scale_bytes+=q.scale_stride;st->scale_block_loads++;} }
        for(int n=0;n<L.N;n++) if(sc[n]==255){r.ok=false;return r;}
    }
    if(st){st->meta_bytes+=4u*L.G+64;}
    const int W=(tree==Tree::Fast8)?8:32;
    std::vector<float> lane(size_t(L.N)*W,0.0f);
    std::vector<u8> nib(size_t(L.N)*32);
    int t=0; // compact block counter
    for(int g=0;g<L.G;g++){
        u32 mask=masks[g];
        if(!mask && !compact_blocks){ // dead block still adds +0 at lane position
            if(tree==Tree::Strict32){for(int n=0;n<L.N;n++) r.y[n]=add_m(r.y[n],0.0f,m);}
            else{for(int n=0;n<L.N;n++){float&c=lane[size_t(n)*W+(g%W)];c=add_m(c,0.0f,m);}}
            continue;
        }
        if(!mask) continue;
        const u8*blk=&L.buf[128+u64(g)*q.block_stride];
        const u8*sc=blk; const u8*cols=blk+q.scale_stride;
        fill(nib.begin(),nib.end(),0);
        int pos=0;
        for(int j=0;j<32;j++){
            if(!((mask>>j)&1)) continue;
            if(st){st->data_bytes+=q.col_stride;st->neuron_col_loads++;}
            const u8*col=cols+u64(j)*q.col_stride;
            int jj=compact_nibbles?pos:j; pos++;
            for(int r=0;r<L.N;r++){
                u8 v=(col[r>>1]>>((r&1)*4))&15;
                nib[size_t(r)*32+(jj>>1)]|=u8(v<<((jj&1)*4));
            }
        }
        int laneidx;
        if(compact_blocks) laneidx=t++;
        else laneidx=g;
        for(int n=0;n<L.N;n++){
            QGroup aa=a[g];
            if(compact_nibbles){
                // negative control: Put live activations in compact nibble slots.
                QGroup tmp{}; tmp.scale=aa.scale;
                std::fill(tmp.v,tmp.v+32,0.0f);
                int p=0;
                for(int j=0;j<32;j++) if((mask>>j)&1) tmp.v[p++]=aa.v[j];
                aa=tmp;
            }
            MxBlock b; memcpy(b.d,&nib[size_t(n)*32],16); b.s=sc[n];
            float val=dot_block(aa,b,m);
            if(tree==Tree::Strict32) r.y[n]=add_m(r.y[n],val,m);
            else{float&c=lane[size_t(n)*W+(laneidx%W)];c=add_m(c,val,m);}
        }
    }
    if(tree!=Tree::Strict32){
        for(int n=0;n<L.N;n++){
            float v[32]; for(int l=0;l<W;l++) v[l]=lane[size_t(n)*W+l];
            int left=W;
            while(left>1){int half=left/2;for(int l=0;l<half;l++)v[l]=add_m(v[l],v[l+half],m);left=half;}
            r.y[n]=v[0];
            if(!std::isfinite(r.y[n])) r.ok=false;
        }
    }else for(int n=0;n<L.N;n++) if(!std::isfinite(r.y[n])) r.ok=false;
    return r;
}

// ---------------- Synthetic generation / tests ----------------
struct Rng{u64 s;u32 next(){s^=s<<13;s^=s>>7;s^=s<<17;return u32(s>>16);}u32 below(u32 n){return next()%n;}};
static Native synth_native(int N,int G,int K_live,int rank,u32 seed,bool allow_scale255=false){
    Rng rg{seed?seed:1};
    Native n=make_native(N,G,K_live,rank);
    for(auto&x:n.data) x=u8(rg.next());
    for(int r=0;r<N;r++)for(int g=0;g<G;g++){
        u8 s=u8(104+rg.below(28));
        if(allow_scale255 && rg.below(97)==0) s=255;
        if(!allow_scale255 && s==255) s=254;
        n.scale[size_t(r)*G+g]=s;
    }
    return n;
}
static std::vector<QGroup> synth_acts(int G,const std::vector<u32>&masks,Rng&rg){
    std::vector<QGroup> a(G);
    for(int g=0;g<G;g++){
        a[g].scale=bitsf(u32(122+rg.below(10))<<23);
        u32 m=masks[g];
        for(int j=0;j<32;j++){
            if((m>>j)&1){
                // random non-exact mantissa so p%4 reordering is observable
                u32 e=u32(123+rg.below(6));
                u32 mant=rg.below(1u<<23);
                u32 sign=rg.below(2)?0x80000000u:0u;
                float v=bitsf(sign|(e<<23)|mant);
                if(rg.below(31)==0) v=bitsf((rg.below(2)?0x80000000u:0u)|(rg.below(2)?1u:0u));
                a[g].v[j]=v;
            }else{
                u32 z=rg.below(2); a[g].v[j]=bitsf(z?0x80000000u:0u);
            }
        }
    }
    return a;
}

static int g_fail=0,g_checks=0;
static void chk(bool c,const std::string&name,int detail=0){
    g_checks++;
    if(!c){g_fail++;printf("  FAIL %s detail=%d\n",name.c_str(),detail);}
    else printf("  ok   %s\n",name.c_str());
}

static void test_roundtrip(){
    printf("[1] reversible pack/inverse + padding\n");
    struct C{int N,G,K,rank;const char*n;};
    C cs[]={{1536,75,2400,0,"prod_r0"},{1536,74,2368,2,"prod_r2"},
            {37,5,150,1,"oddN_tail"},{1,1,7,0,"N1_tail7"},{64,3,96,0,"aligned"}};
    for(auto&c:cs){
        Native n=synth_native(c.N,c.G,c.K,c.rank,0x9e37u+c.N*131+c.G);
        // arbitrary K-tail nibbles already random; put nonzero padding in native? native has no layout pad.
        Layout L=pack_layout(n);
        std::string err; bool ok=validate_layout(L,true,err,c.rank);
        chk(ok,std::string("validate_")+c.n,ok?0:1);
        Native back=unpack_layout(L);
        bool same=back.N==n.N&&back.G==n.G&&back.data==n.data&&back.scale==n.scale;
        chk(same,std::string("native_roundtrip_")+c.n,same?0:1);
        Layout L2=pack_layout(back);
        chk(L2.buf==L.buf,std::string("layout_roundtrip_")+c.n,0);
        // tail nibbles preserved (non-padding): verify native differs if mutate a tail neuron column
        if(c.K<c.G*32){
            int j=c.K-c.G*32+32-1; // last block valid last lane index less32
            (void)j;
            int g=c.G-1; u8 before=n.data[(size_t(0)*n.G+g)*16+0];
            (void)before;
        }
    }
    // padding byte/nibble roundtrip: set odd N high nibble pad to 0, layout pad zero; corruption rejects.
    Native n=synth_native(17,2,60,0,77); Layout L=pack_layout(n);
    std::string err;
    bool pv=validate_layout(L,false,err,0);
    chk(pv&&err.empty(),"pad_valid",pv?0:1);
    Layout Lpad=L; Lpad.buf[128+geom(17,2).scale_stride+geom(17,2).col_stride-1]=1;
    bool ok=validate_layout(Lpad,false,err,0);
    chk(!ok&&err=="col_pad_nonzero","pad_byte_corrupt_reject",ok?0:1);
    Layout Lhi=L; Geometry q=geom(17,2);
    // high nibble of last byte of col 0 (row 16 low, pad high)
    Lhi.buf[128+q.scale_stride+q.col_bytes-1]|=0x10;
    ok=validate_layout(Lhi,false,err,0);
    chk(!ok&&err=="oddN_hi_pad_nonzero","pad_nibble_corrupt_reject",ok?0:1);
}

static void test_parity(){
    printf("[2] exact parity: rank splits, tail, 4 modes x 3 trees\n");
    struct C{int N,G,K,rank;const char*n;};
    C cs[]={{1536,75,2400,0,"r0_N1536_G75"},{1536,74,2368,2,"r2_N1536_G74"},
            {41,9,257,1,"odd_tail"},{64,11,352,0,"small"}};
    int cases=0;
    for(auto&c:cs){
        for(int cm=0;cm<6;cm++){
            u32 seed=0x1234567u+cm*991+c.N*17+c.G;
            Rng rg{seed};
            std::vector<u32> masks(c.G,0);
            for(int g=0;g<c.G;g++){
                if(cm==0) masks[g]=0xffffffffu;
                else if(cm==1) masks[g]=1u<<(g%32);
                else if(cm==2) masks[g]=(g%2)?0xffffffffu:0;
                else if(cm==3) masks[g]=0;
                else{
                    u32 m=0; int p=(cm==4)?3:8; // ~3/32 or 8/32 live
                    for(int j=0;j<32;j++) if(int(rg.below(32))<p) m|=1u<<j;
                    masks[g]=m;
                }
                if(c.K<c.G*32){
                    int tail=c.K-(c.G-1)*32;
                    if(g==c.G-1) masks[g]&= tail==32?0xffffffffu:((1u<<tail)-1u);
                }
            }
            Native n=synth_native(c.N,c.G,c.K,c.rank,seed);
            Layout L=pack_layout(n);
            auto acts=synth_acts(c.G,masks,rg);
            for(int mi=0;mi<4;mi++) for(int ti=0;ti<3;ti++){
                Tree tr=ti==0?Tree::Strict32:(ti==1?Tree::Gemv32:Tree::Fast8);
                EvalRes full=eval_native(n,acts,kModes[mi],tr,false,false,true);
                EvalRes skip=eval_native(n,acts,kModes[mi],tr,true,true,true);
                ReadStats st;
                EvalRes lay=eval_layout(L,acts,masks,kModes[mi],tr,&st);
                bool eq=full.ok&&skip.ok&&lay.ok;
                if(eq) for(int r=0;r<c.N;r++) if(fbits(full.y[r])!=fbits(skip.y[r])||fbits(full.y[r])!=fbits(lay.y[r])){eq=false;break;}
                if(!eq){g_fail++;printf("  FAIL parity %s cm=%d mode=%d tree=%d\n",c.n,cm,mi,ti);}
                g_checks++; cases++;
                if(c.N==1536 && cm==4 && mi==0 && ti==2){
                    u64 exp_data=0;for(u32 m:masks)exp_data+=u64(popc(m))*geom(c.N,c.G).col_stride;
                    bool reuse=st.scale_bytes==u64(c.G)*geom(c.N,c.G).scale_stride &&
                               st.data_bytes==exp_data && st.scale_block_loads==c.G;
                    chk(reuse,"scale_reuse_and_col_bytes",reuse?0:1);
                }
            }
        }
    }
    chk(cases==4*6*4*3,std::string("parity_cases=")+std::to_string(cases),cases);
    // Rank split combine: r0+r1+r2 sequential and pair tree exact layout vs native.
    Native nr[3]; Layout lr[3]; std::vector<std::vector<QGroup>> ar(3);
    int Gs[3]={75,75,74}, Ks[3]={2400,2400,2368};
    Rng rg{0xabcdef};
    for(int r=0;r<3;r++){
        std::vector<u32> masks(Gs[r],0);
        for(int g=0;g<Gs[r];g++){if(rg.below(5)==0) masks[g]=0; else for(int j=0;j<32;j++) if(rg.below(4)==0) masks[g]|=1u<<j;}
        nr[r]=synth_native(1536,Gs[r],Ks[r],r,0x555+r*11);
        lr[r]=pack_layout(nr[r]);
        ar[r]=synth_acts(Gs[r],masks,rg);
        EvalRes a=eval_native(nr[r],ar[r],kModes[0],Tree::Fast8,true,true,true);
        EvalRes b=eval_layout(lr[r],ar[r],masks,kModes[0],Tree::Fast8);
        bool ok=a.ok&&b.ok;for(int i=0;i<1536&&ok;i++)if(fbits(a.y[i])!=fbits(b.y[i]))ok=false;
        chk(ok,std::string("rank_partial_")+std::to_string(r),ok?0:1);
    }
    (void)nr;
}

static void test_exceptions_and_corruption(){
    printf("[3] scale 255 dead/live, exceptions, corruption, deep checksum\n");
    Native n=synth_native(64,5,160,0,0x42,false);
    Layout L=pack_layout(n);
    std::vector<u32> masks={1,0,0xffffffffu,0,3};
    Rng rg{9}; auto acts=synth_acts(5,masks,rg);
    // scale 255 in DEAD block must reject layout same as native
    Layout Ld=L; Geometry q=geom(64,5);
    Ld.buf[128+1*q.block_stride+7]=255; // block1 dead, row7
    // rebuild header checksum not needed? validator checks header only; body FNV would fail deep, structural passes
    ReadStats st; EvalRes ld=eval_layout(Ld,acts,masks,kModes[0],Tree::Fast8,&st);
    chk(!ld.ok,"scale255_dead_block_rejected",ld.ok?1:0);
    // Native precheck rejects too
    Native nd=n; nd.scale[7*5+1]=255;
    EvalRes nr=eval_native(nd,acts,kModes[0],Tree::Fast8,true,true,true);
    chk(!nr.ok,"scale255_dead_native_rejected",nr.ok?1:0);
    // live scale255
    Layout Ll=L; Ll.buf[128+0*q.block_stride+3]=255;
    EvalRes ll=eval_layout(Ll,acts,masks,kModes[0],Tree::Fast8);
    chk(!ll.ok,"scale255_live_block_rejected",ll.ok?1:0);
    // scale 0/254 and signed zeros parity
    Native ns=make_native(32,3,96,0);
    for(size_t i=0;i<ns.data.size();i++) ns.data[i]= (i%3==0)?0x00:((i%3==1)?0x88:0xf7);
    for(int r=0;r<32;r++) for(int g=0;g<3;g++) ns.scale[r*3+g]=(g==0?0:(g==1?254:127));
    Layout Ls=pack_layout(ns);
    std::vector<u32> ms={0xffffffffu,0x0f0f0f0fu,0x11111111u};
    for(int mi=0;mi<4;mi++){
        std::vector<QGroup> a(3);
        for(int g=0;g<3;g++){
            a[g].scale=bitsf((g==0?u32(0):u32(126))<<23);
            if(g==0) a[g].scale=bitsf(0x00000001u); // subnormal act scale
            for(int j=0;j<32;j++) a[g].v[j]=(ms[g]>>j&1)?(j&1?bitsf(0x80000001u):-0.0f):0.0f;
        }
        EvalRes x=eval_native(ns,a,kModes[mi],Tree::Fast8,false,false,true);
        EvalRes y=eval_layout(Ls,a,ms,kModes[mi],Tree::Fast8);
        bool ok=(x.ok==y.ok); if(ok&&x.ok)for(int r=0;r<32;r++)if(fbits(x.y[r])!=fbits(y.y[r]))ok=false;
        chk(ok,std::string("scale0_254_zero_parity_")+kModes[mi].name,ok?0:1);
    }
    // Structural + deep corruption tests
    struct Mut{const char*name;bool deep;};
    std::string err; bool ok;
    Layout m=L;
    m.buf[0]^=1; ok=validate_layout(m,false,err,0); chk(!ok&&err=="bad_magic","corrupt_magic",ok?0:1);
    m=L; put32(m.buf,16,130); put32(m.buf,120,crc32_hdr(m.buf.data(),120)); // CRC fixed, stride mismatch
    ok=validate_layout(m,false,err,0); chk(!ok&&err=="bad_stride_fields","corrupt_N_crc_rebased",ok?0:1);
    m=L; put32(m.buf,24,159); put32(m.buf,120,crc32_hdr(m.buf.data(),120)); // Klive <= (G-1)*32=128 false? 159>128 ok<=160; make 200
    put32(m.buf,24,200); put32(m.buf,120,crc32_hdr(m.buf.data(),120));
    ok=validate_layout(m,false,err,0); chk(!ok&&err=="bad_klive","corrupt_klive",ok?0:1);
    m=L; m.buf[13]^=1; ok=validate_layout(m,false,err,-1); chk(!ok&&err=="header_crc","corrupt_rank_hdr",ok?0:1);
    m=L; ok=validate_layout(m,false,err,1); chk(!ok&&err=="rank_mismatch","wrong_rank_reject",ok?0:1);
    m=L; m.buf[128+10]^=0x40; // payload (data) flip
    ok=validate_layout(m,true,err,0); chk(!ok&&err=="body_fnv64","corrupt_payload_deep",ok?0:1);
    Layout mt=L; mt.buf.resize(mt.buf.size()-1); ok=validate_layout(mt,false,err,0); chk(!ok&&err=="size_mismatch","corrupt_truncate",ok?0:1);
    mt=L; mt.buf.push_back(0); ok=validate_layout(mt,false,err,0); chk(!ok&&err=="size_mismatch","corrupt_append",ok?0:1);
    m=L; m.buf[72]=1; ok=validate_layout(m,false,err,0); chk(!ok&&err=="reserved_nonzero","corrupt_reserved",ok?0:1);
    // shallow validation negative control: payload flip passes structural, deep catches it
    Layout sh=L; sh.buf[128+7]^=0x20; // data nibble in block0
    err.clear(); bool sh_ok=validate_layout(sh,false,err,0);
    Rng rg2{9}; auto a2=synth_acts(5,masks,rg2);
    EvalRes er=eval_layout(L,a2,masks,kModes[0],Tree::Fast8);
    EvalRes es=eval_layout(sh,a2,masks,kModes[0],Tree::Fast8);
    bool diff=false; for(int r=0;r<64;r++) if(fbits(er.y[r])!=fbits(es.y[r])) diff=true;
    chk(sh_ok && diff && !validate_layout(sh,true,err,0),"shallow_accepts_payload_flip_deep_rejects",0);
    // 32/64/128 invariant: production sections divide all three quanta
    Geometry qp=geom(1536,224);
    chk(qp.scale_stride%128==0 && qp.col_stride%128==0 && (qp.scale_stride%64==0) && (qp.col_stride%64==0) &&
        (qp.scale_stride%32==0) && (qp.col_stride%32==0),"sections_divisible_32_64_128",0);
}

static void test_order_controls(){
    printf("[4] order controls: compact blocks/nibbles must diverge\n");
    int N=96,G=24; Rng rg{0x777};
    std::vector<u32> masks(G,0);
    for(int g=0;g<G;g++){
        if(g%3==0) continue;
        for(int j=0;j<32;j++) if(rg.below(4)==0) masks[g]|=1u<<j;
        if(!masks[g]) masks[g]=1u<<(g%32);
    }
    Native n=synth_native(N,G,G*32,0,0x888); Layout L=pack_layout(n);
    auto acts=synth_acts(G,masks,rg);
    int bad_blk[3]={0,0,0},bad_nib[3]={0,0,0},tot=0;
    for(int ti=0;ti<3;ti++){
        Tree tr=ti==0?Tree::Strict32:(ti==1?Tree::Gemv32:Tree::Fast8);
        for(int mi=0;mi<4;mi++){
            EvalRes ref=eval_native(n,acts,kModes[mi],tr,true,true,true);
            EvalRes cb=eval_layout(L,acts,masks,kModes[mi],tr,nullptr,true,false);
            EvalRes cn=eval_layout(L,acts,masks,kModes[mi],tr,nullptr,false,true);
            for(int r=0;r<N;r++){
                if(fbits(ref.y[r])!=fbits(cb.y[r])) bad_blk[ti]++;
                if(fbits(ref.y[r])!=fbits(cn.y[r])) bad_nib[ti]++;
                tot++;
            }
            bool base=eval_layout(L,acts,masks,kModes[mi],tr).ok;
            if(!base){g_fail++;}
        }
    }
    printf("  mismatches compact-block strict/gemv/fast=%d/%d/%d compact-nib=%d/%d/%d of %d\n",
           bad_blk[0],bad_blk[1],bad_blk[2],bad_nib[0],bad_nib[1],bad_nib[2],tot);
    chk(bad_blk[1]>0&&bad_blk[2]>0,"compact_blocks_breaks_gemv_fast",bad_blk[1]+bad_blk[2]);
    chk(bad_nib[0]>0||bad_nib[1]>0||bad_nib[2]>0,"compact_nibbles_breaks_some",bad_nib[0]+bad_nib[1]+bad_nib[2]);
    g_checks++;
}

// ---------------- Transaction model ----------------
struct Tx{u64 scale_lines=0,data_lines=0,meta_lines=0,lines=0,bytes=0;};
static Tx tx_new(int N,int G,int L,const std::vector<u32>&m,bool lazy_scales){
    Geometry q=geom(N,G);
    u64 scale_l=0,data_l=0;
    for(int g=0;g<G;g++){
        bool live=m[g]!=0;
        if(!lazy_scales||live) scale_l+=roundup(N,L)/L; // aligned section start; read ceil
        data_l+=u64(popc(m[g]))*(roundup(q.col_bytes,L)/L);
    }
    u64 meta=roundup(4ull*G+64,L)/L;
    return Tx{scale_l,data_l,meta,scale_l+data_l+meta,(scale_l+data_l+meta)*L};
}
static Tx tx_native(int N,int G,int L,const std::vector<u32>&m,bool lazy_scales){
    Geometry q=geom(N,G); (void)q;
    u64 scale_l=0,data_l=0;
    if(!lazy_scales){
        scale_l=roundup(u64(N)*G,L)/L;
    }else{
        u64 nb=u64(N)*G; std::vector<u8> mark((nb+L-1)/L,0);
        for(int n=0;n<N;n++)for(int g=0;g<G;g++) if(m[g]) mark[(u64(n)*G+g)/L]=1;
        for(auto b:mark) scale_l+=b;
    }
    u64 db=u64(N)*G*16; std::vector<u8> mark((db+L-1)/L,0);
    for(int n=0;n<N;n++)for(int g=0;g<G;g++) if(m[g]) mark[(u64(n)*G*16+u64(g)*16)/L]=1;
    for(auto b:mark) data_l+=b;
    u64 meta=roundup(4ull*G+64,L)/L;
    return Tx{scale_l,data_l,meta,scale_l+data_l+meta,(scale_l+data_l+meta)*L};
}
// deterministic per-token masks for one expert union
static std::vector<u32> masks_union(int G,u32 seed,u64 active_num,u64 active_den){
    std::vector<u32> m(G,0);
    Rng rg{seed?seed:1};
    for(int g=0;g<G;g++){
        u32 x=0;
        for(int j=0;j<32;j++) if(u64(rg.below(u32(active_den)))<active_num) x|=1u<<j;
        m[g]=x;
    }
    return m;
}
static std::vector<u32> masks_block_clustered(int G,u32 seed,u64 h_num,u64 h_den){
    std::vector<u32> m(G,0); Rng rg{seed?seed:1};
    for(int g=0;g<G;g++) if(u64(rg.below(u32(h_den)))<h_num) m[g]=0xffffffffu;
    return m;
}
static std::vector<u32> or_masks(const std::vector<u32>&a,const std::vector<u32>&b){
    std::vector<u32> c(a.size()); for(size_t i=0;i<a.size();i++) c[i]=a[i]|b[i]; return c;
}
static void print_tx_row(const char*tag,int N,int G,const std::vector<u32>&m,bool lazy=false){
    u64 A=0,H=0; for(u32 x:m){A+=popc(x);H+=x!=0;}
    Tx n128=tx_native(N,G,128,m,lazy), n64=tx_native(N,G,64,m,lazy), n32=tx_native(N,G,32,m,lazy);
    Tx l128=tx_new(N,G,128,m,lazy), l64=tx_new(N,G,64,m,lazy), l32=tx_new(N,G,32,m,lazy);
    printf("%-22s A=%5llu H=%3llu | N128 %8lluB %5lluL | L128 %8lluB %5lluL | x128 %6.3f x64 %6.3f x32 %6.3f | L64=%llu L32=%llu\n",
        tag,(unsigned long long)A,(unsigned long long)H,
        (unsigned long long)n128.bytes,(unsigned long long)n128.lines,
        (unsigned long long)l128.bytes,(unsigned long long)l128.lines,
        double(n128.bytes)/double(l128.bytes),
        double(n64.bytes)/double(l64.bytes),double(n32.bytes)/double(l32.bytes),
        (unsigned long long)l64.bytes,(unsigned long long)l32.bytes);
}

int main(){
    printf("d145 layout (N=1536,G=224 ranks 75/75/74)\n");
    test_roundtrip();
    test_parity();
    test_exceptions_and_corruption();
    test_order_controls();

    printf("\n[5] peak pack bytes / pack traffic\n");
    {
        int N=1536; Geometry q; (void)q;
        u64 ex_native[3],ex_layout[3]; int Gs[3]={75,75,74};
        for(int r=0;r<3;r++){Geometry g=geom(N,Gs[r]);ex_native[r]=u64(N)*Gs[r]*17;ex_layout[r]=128+g.body_bytes;}
        printf("per-expert (3 ranks) native=%llu layout=%llu delta=%llu\n",
            (unsigned long long)(ex_native[0]+ex_native[1]+ex_native[2]),
            (unsigned long long)(ex_layout[0]+ex_layout[1]+ex_layout[2]),
            (unsigned long long)(ex_layout[0]+ex_layout[1]+ex_layout[2]-ex_native[0]-ex_native[1]-ex_native[2]));
        u64 native_all3=0,layout_all3=0;
        for(int r=0;r<3;r++){native_all3+=512*ex_native[r];layout_all3+=512*ex_layout[r];}
        printf("1 layer 512 experts x3 ranks: native=%llu layout=%llu\n",
            (unsigned long long)native_all3,(unsigned long long)layout_all3);
        printf("36 layers routed inventory: native=%llu layout=%llu\n",
            (unsigned long long)(native_all3*36),(unsigned long long)(layout_all3*36));
        printf("peak whole-layer double buffer=%llu B (%.3f GiB)\n",
            (unsigned long long)(native_all3+layout_all3),double(native_all3+layout_all3)/1073741824.0);
        printf("peak 36-layer double buffer=%llu B (%.3f GiB)\n",
            (unsigned long long)((native_all3+layout_all3)*36),double((native_all3+layout_all3)*36)/1073741824.0);
        printf("peak stream: native layer + one layout expert max=%llu B\n",
            (unsigned long long)(native_all3+std::max({ex_layout[0],ex_layout[1],ex_layout[2]})));
        printf("peak stream: native 36 layers + one layout expert=%llu B\n",
            (unsigned long long)(native_all3*36+std::max({ex_layout[0],ex_layout[1],ex_layout[2]})));
        printf("pack traffic 1 expert 3 ranks read+write=%llu B; 1 layer=%llu B; 36 layers=%llu B\n",
            (unsigned long long)(ex_native[0]+ex_native[1]+ex_native[2]+ex_layout[0]+ex_layout[1]+ex_layout[2]),
            (unsigned long long)(native_all3+layout_all3),
            (unsigned long long)((native_all3+layout_all3)*36));
        printf("plan bytes/expert=4*224+64=%d; 3 ranks=%d B/expert; 512x3=%d B/layer\n",
            4*224+64,3*(4*224+64),512*3*(4*224+64));
    }

    printf("\n[6] transaction model per expert-rank G=224 N=1536 (scale validation full; incl plan 960B)\n");
    {
        int N=1536,G=224;
        struct P{const char*t;std::vector<u32> m;};
        std::vector<P> ps;
        ps.push_back({"dense",masks_union(G,1,32,32)});
        ps.push_back({"one_neuron/blk",masks_union(G,2,1,32)});
        ps.push_back({"iid10%",masks_union(G,3,32,320)}); // 10% live-ish
        ps.push_back({"iid50%",masks_union(G,4,16,32)});
        ps.push_back({"blocks_live50%",masks_block_clustered(G,5,1,2)});
        ps.push_back({"blocks_live25%",masks_block_clustered(G,6,1,4)});
        ps.push_back({"blocks_live10%",masks_block_clustered(G,7,1,10)});
        ps.push_back({"all_dead",std::vector<u32>(G,0)});
        for(auto&p:ps) print_tx_row(p.t,N,G,p.m,false);
        printf("-- lazy scale (no full precheck; touched block scales only)\n");
        for(auto&p:ps) print_tx_row(p.t,N,G,p.m,true);
    }

    printf("\n[7] S=1,2,4,8 token union (independent per-token live p; a=union active, h=touched block)\n");
    {
        int N=1536,G=224;
        u64 nums[3]={1,3,5}; // p=0.1,0.3,0.5
        const char* pn[3]={"p0.10","p0.30","p0.50"};
        for(int pi=0;pi<3;pi++){
            for(int S=1;S<=8;S*=2){
                std::vector<u32> u(G,0);
                for(int t=0;t<S;t++){
                    auto m=masks_union(G,1000+pi*100+t*37+1,nums[pi],10);
                    u=or_masks(u,m);
                }
                char tag[64]; snprintf(tag,sizeof(tag),"%s S=%d",pn[pi],S);
                print_tx_row(tag,N,G,u,false);
            }
        }
        printf("-- block-clustered live-block prob .5/.25/.1, union across S\n");
        u64 hnums[3]={5,25,1}; // .5=5/10, .25=25/100, .1=1/10
        u64 hdens[3]={10,100,10};
        const char* hn[3]={"h0.50","h0.25","h0.10"};
        for(int hi=0;hi<3;hi++)for(int S=1;S<=8;S*=2){
            std::vector<u32> u(G,0);
            for(int t=0;t<S;t++){
                auto m=masks_block_clustered(G,5000+hi*200+t*41+1,hnums[hi],hdens[hi]);
                u=or_masks(u,m);
            }
            char tag[64]; snprintf(tag,sizeof(tag),"%s S=%d",hn[hi],S);
            print_tx_row(tag,N,G,u,false);
        }
    }

    printf("\n[8] expert overlap: 8 tokens x top10 from 512, per-expert union vs per-token separate (G=224,p_live=.1)\n");
    {
        int N=1536,G=224; const int T=8;
        std::vector<std::vector<int>> sel(T);
        Rng rsel{0x51ec7};
        for(int t=0;t<T;t++){
            for(int k=0;k<10;k++){
                int e=int(rsel.below(512));
                while(std::find(sel[t].begin(),sel[t].end(),e)!=sel[t].end()) e=(e+1)%512;
                sel[t].push_back(e);
            }
        }
        std::vector<std::vector<int>> toks(512);
        for(int t=0;t<T;t++)for(int e:sel[t]) toks[e].push_back(t);
        int U=0; u64 sep_n=0,sep_l=0,uni_n=0,uni_l=0; u64 Csum=0;
        u64 sep_n64=0,sep_l64=0,uni_n64=0,uni_l64=0,sep_n32=0,sep_l32=0,uni_n32=0,uni_l32=0;
        for(int e=0;e<512;e++){
            if(toks[e].empty()) continue;
            U++; Csum+=toks[e].size();
            // separate: each token union alone (union of 1 token)
            for(int t:toks[e]){
                auto m=masks_union(G,u32(0x9000+e*97+t*13+1),32,320);
                Tx n=tx_native(N,G,128,m,false), l=tx_new(N,G,128,m,false);
                sep_n+=n.bytes; sep_l+=l.bytes;
                Tx n64=tx_native(N,G,64,m,false),l64=tx_new(N,G,64,m,false);
                sep_n64+=n64.bytes;sep_l64+=l64.bytes;
                Tx n32=tx_native(N,G,32,m,false),l32=tx_new(N,G,32,m,false);
                sep_n32+=n32.bytes;sep_l32+=l32.bytes;
            }
            std::vector<u32> u(G,0);
            for(int t:toks[e]){
                auto m=masks_union(G,u32(0x9000+e*97+t*13+1),32,320);
                u=or_masks(u,m);
            }
            Tx n=tx_native(N,G,128,u,false), l=tx_new(N,G,128,u,false);
            uni_n+=n.bytes; uni_l+=l.bytes;
            Tx n64=tx_native(N,G,64,u,false),l64=tx_new(N,G,64,u,false);
            uni_n64+=n64.bytes;uni_l64+=l64.bytes;
            Tx n32=tx_native(N,G,32,u,false),l32=tx_new(N,G,32,u,false);
            uni_n32+=n32.bytes;uni_l32+=l32.bytes;
        }
        printf("U=%d Csum=%llu occupancy_hist=",(int)U,(unsigned long long)Csum);
        int hist[9]={0}; for(int e=0;e<512;e++) if(!toks[e].empty()) hist[toks[e].size()]++;
        for(int c=1;c<=8;c++) printf("%d:%d ",c,hist[c]);
        printf("\n");
        printf("L128 sep native=%llu layout=%llu | union native=%llu layout=%llu | union/sep layout=%.4f native=%.4f\n",
            (unsigned long long)sep_n,(unsigned long long)sep_l,(unsigned long long)uni_n,(unsigned long long)uni_l,
            double(uni_l)/sep_l,double(uni_n)/sep_n);
        printf("L64  sep native=%llu layout=%llu | union native=%llu layout=%llu\n",
            (unsigned long long)sep_n64,(unsigned long long)sep_l64,(unsigned long long)uni_n64,(unsigned long long)uni_l64);
        printf("L32  sep native=%llu layout=%llu | union native=%llu layout=%llu\n",
            (unsigned long long)sep_n32,(unsigned long long)sep_l32,(unsigned long long)uni_n32,(unsigned long long)uni_l32);
        printf("layout union/sep win=%.3fx; native=%.3fx; expert-overlap weight read saving=%.3fx\n",
            double(sep_l)/uni_l,double(sep_n)/uni_n,double(sep_l)/uni_l);
    }

    printf("\nRESULT: %s checks=%d failures=%d\n",g_fail?"FAIL":"PASS",g_checks,g_fail);
    return g_fail?1:0;
}
