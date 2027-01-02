#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using u8 = uint8_t;
using u32 = uint32_t;
using std::vector;
static float fp(u32 x) { return std::bit_cast<float>(x); }
static u32 bits(float x) { return std::bit_cast<u32>(x); }
static void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", why); std::exit(1); }
}

static int mode;
static float flush(float x) { return (bits(x)&0x7fffffff)<0x800000 ? std::copysign(0.f,x) : x; }
static float in(float x) { return mode&1 ? x : flush(x); }
static float out(float x) { return mode&2 ? x : flush(x); }
static float add(float a,float b) { return out(in(a)+in(b)); }
static float mul(float a,float b) { return out(in(a)*in(b)); }
static float mac(float a,float b,float c) { return out(std::fma(in(a),in(b),in(c))); }

struct Data {
    int n,g,k,u;
    vector<u8> codes, scales, packed;
    vector<u32> mask;
    vector<float> x, scale;
    Data(int N,int G,int K,int U) : n(N),g(G),k(K),u(U),codes(n*g*u*16),scales(n*g*u,127),
        mask(g*u),x(g*u*32),scale(g*u,1) {}
    float dense(int e,int r) const {
        constexpr float table[]{0,.5,1,1.5,2,3,4,6,-0.f,-.5,-1,-1.5,-2,-3,-4,-6};
        float lane[8]{};
        for(int i=0;i<g;i++) {
            int w=(e*n+r)*g+i, a=e*g+i;
            float p[4]{};
            for(int q=0;q<16;q++) {
                u8 b=codes[16*w+q];
                auto& t=p[q%4];
                t=mac(x[32*a+2*q],table[b&15],t);
                t=mac(x[32*a+2*q+1],table[b>>4],t);
            }
            float sum=add(add(p[0],p[1]),add(p[2],p[3]));
            float term=mul(mul(sum,scale[a]),std::ldexp(1.f,int(scales[w])-127));
            lane[i%8]=add(lane[i%8],term);
        }
        for(int step=4;step;step/=2)
            for(int l=0;l<step;l++) lane[l]=add(lane[l],lane[l+step]);
        return lane[0];
    }
};

// Replay the identical block after staging every lane, emulating a single barrier.
struct Dim { unsigned x=1,y=1,z=1; };
static Dim threadIdx,blockIdx,blockDim,gridDim;
static bool staging;
static void atomicOr(u32* p,u32 x) { *p |= x; }
#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __syncthreads() do { if (staging) return; } while (false)
#define __fadd_rn add
#define __fmul_rn mul
#define __fmaf_rn mac
#include "w2.hip"

static int stride(int n) { return ((n+127)/128+32*((n+255)/256))*128; }
static void pack(Data& d) {
    int ss=(d.n+127)/128*128, cs=(d.n+255)/256*128, bs=stride(d.n);
    d.packed.assign((128+bs*d.g)*d.u,0);
    for(int e=0;e<d.u;e++) for(int r=0;r<d.n;r++) for(int i=0;i<d.g;i++) {
        int w=(e*d.n+r)*d.g+i;
        u8* b=d.packed.data()+e*(128+d.g*bs)+128+i*bs;
        b[r]=d.scales[w];
        for(int j=0;j<32;j++) {
            int nib=(d.codes[16*w+j/2]>>(4*(j%2)))&15;
            b[ss+j*cs+r/2]|=nib<<(4*(r%2));
        }
    }
}

// Walk the physical sections in order, including padding and unused K nibbles.
static bool roundtrip(const Data& d) {
    size_t pos=0;
    for(int e=0;e<d.u;e++) {
        pos+=128;
        for(int i=0;i<d.g;i++) {
            for(int r=0;r<d.n;r++)
                if(d.packed.at(pos++)!=d.scales[(e*d.n+r)*d.g+i]) return false;
            while(pos%128) if(d.packed.at(pos++)) return false;
            for(int j=0;j<32;j++) {
                for(int r=0;r<d.n;r+=2) {
                    u8 b=d.packed.at(pos++);
                    for(int h=0;h<2;h++) {
                        int w=((e*d.n+r+h)*d.g+i)*16+j/2;
                        int want=r+h<d.n ? (d.codes[w]>>(4*(j%2)))&15 : 0;
                        if(((b>>(4*h))&15)!=want) return false;
                    }
                }
                while(pos%128) if(d.packed.at(pos++)) return false;
            }
        }
    }
    return pos==d.packed.size();
}

static vector<float> y;
static u32 run(const Data& d,unsigned threads=256) {
    y.assign(d.n*d.u+2,fp(0x7fc00001));
    u32 err=0;
    blockDim={threads};
    gridDim={unsigned((d.n+63)/64),unsigned(d.u)};
    for(unsigned e=0;e<gridDim.y;e++) for(unsigned b=0;b<gridDim.x;b++) {
        blockIdx={b,e,0};
        for(bool first : {true,false}) {
            staging=first;
            for(unsigned t=0;t<threads;t++) {
                threadIdx={t,0,0};
                hm_w2_nm_fast8<75>(d.packed.data(),d.mask.data(),d.x.data(),d.scale.data(),
                                    y.data()+1,d.n,d.g,d.k,&err);
            }
        }
    }
    check(bits(y.front())==0x7fc00001 && bits(y.back())==0x7fc00001,"output bounds");
    return err;
}

static u32 seed=0xa139;
static u32 rnd() { seed=1664525*seed+1013904223; return seed; }
static int rows, cases;
static void compare(Data& d) {
    pack(d);
    check(roundtrip(d),"packed body inverse");
    for(mode=0;mode<4;mode++) {
        check(run(d)==0,"valid launch rejected");
        for(int e=0;e<d.u;e++) for(int r=0;r<d.n;r++) {
            float want=d.dense(e,r), got=y[1+d.n*e+r];
            if(!std::isfinite(want) || bits(want)!=bits(got)) {
                std::fprintf(stderr,"N=%d G=%d K=%d e=%d r=%d m=%d want=%08x got=%08x\n",
                             d.n,d.g,d.k,e,r,mode,bits(want),bits(got));
                check(false,"dense vs staged");
            }
            rows++;
        }
        cases++;
    }
}
static void differential(int n,int g,int k,int u,int pattern) {
    Data d(n,g,k,u);
    for(auto& b:d.codes) b=rnd()>>24;
    for(auto& s:d.scales) s=110+((rnd()>>16)%28);
    for(int a=0;a<u*g;a++) {
        d.scale[a]=fp((120+(rnd()>>28))<<23);
        for(int j=0;j<32;j++) {
            u32 r=rnd();
            bool active=pattern==1 || (pattern==2 && j==a%32) || (pattern==3 && a%2)
                        || (pattern==4 && (r>>28)<3);
            d.x[32*a+j]=fp(r&0x80000000u);
            if(!active || a%g*32+j>=k) continue;
            d.mask[a]|=1u<<j;
            d.x[32*a+j]=fp((r&0x807fffffu)|((118+((r>>24)%14))<<23));
        }
    }
    compare(d);
    if(pattern==4 && n==1536) {
        std::fill(d.mask.begin(),d.mask.end(),0xffffffffu);
        compare(d); // same sparse inputs, force all weight reads
    }
}
static void sign_case() {
    // In DAZ-only mode, -minsub on every lane plus a -0 block must yield -0.
    Data d(1,24,768,1);
    for(int l=0;l<8;l++) {
        for(int a : {l,l+8}) {
            d.mask[a]=1;
            d.x[32*a]=a<8 ? fp(0xbf800001) : 1;
            d.scale[a]=fp(0x00800000);
            d.codes[16*a]=2;
        }
        int a=l+16;
        d.mask[a]=0x55;
        std::fill_n(d.codes.begin()+16*a,16,0x88);
        for(int q=0;q<4;q++) {
            d.x[32*a+2*q]=fp(0x00800000);
            d.codes[16*a+q]=0x89;
        }
    }
    mode=2;
    check(bits(d.dense(0,0))==0x80000000u,"negative zero witness");
    compare(d);
}

static void controls() {
    mode=3;
    Data d(65,9,257,2);
    std::fill(d.codes.begin(),d.codes.end(),0x72);
    d.x[32*17]=1;
    d.mask[17]=1;
    pack(d);
    check(run(d)==0 && y[1]==0 && y[130]==1,"second slot");
    d.mask[17]=0;
    check(run(d)==hm_nm::activity,"missing live bit");
    d.mask[17]=3;
    check(run(d)==hm_nm::activity,"tail bit");
    d.mask[17]=1;
    d.x.back()=1;
    check(run(d)==hm_nm::activity,"tail value");
    d.x.back()=-0.f;
    d.mask[9]=0xffffffffu;
    check(run(d)==0,"conservative mask");
    d.mask[9]=0;
    for(u32 b : {0x7fc00000u,0x7f800000u,0xff800000u}) {
        d.x[32*9]=fp(b);
        check(run(d)&hm_nm::activity,"nonfinite hidden activation");
    }
    d.x[32*9]=0;
    for(float f : {0.f,-0.f,-1.f,1.5f,fp(3),fp(0x7fc00000),fp(0x7f800000)}) {
        d.scale[9]=f;
        check(run(d)&hm_nm::scale,"invalid dead activation scale");
    }
    d.scale[9]=1;
    size_t last=128+d.g*stride(d.n)+128+64;
    for(int i : {0,8}) {
        u8& sc=d.packed[last+i*stride(d.n)];
        sc=255;
        check(run(d)&hm_nm::scale,"bad weight scale dead/live");
        sc=127;
    }
    d.scale[17]=4;
    d.packed[last+8*stride(d.n)]=254;
    check(run(d)==hm_nm::result,"finite inputs overflow");
    d.packed[last+8*stride(d.n)]=127;
    d.scale[17]=1;
    check(run(d,128)==hm_nm::shape,"wrong block");
    for(int k : {-1,0,256,289,2147483647}) {
        d.k=k;
        check(run(d)==hm_nm::shape,"bad K");
    }
    d.k=257;
    d.g=76;
    check(run(d)==hm_nm::shape,"G_MAX");
    d.g=9;
    for(size_t offset : {last+1,last+128-32,last+128-31}) {
        d.packed[offset]^=0x10;
        check(!roundtrip(d),"scale, odd row or column padding corruption");
        d.packed[offset]^=0x10;
    }
    d.packed[last-64+8*stride(d.n)+128+32]^=1;
    check(!roundtrip(d),"valid code corruption");
    check(run(d)==0 && y[130]!=1,"valid-code flip must require external integrity");
    std::puts("PASS status, stale masks, tails, scales, nonfinite, overflow, dimensions, payload witness");
}
static void edges() {
    Data d(255,2,64,1);
    for(int r=0;r<255;r++) {
        d.scales[2*r]=r;
        d.codes[32*r]=2;
        for(int j=0;j<16;j++) d.codes[32*r+16+j]=u8(16*j+j);
    }
    d.mask={1,0xffffffffu};
    d.x[0]=1;
    d.scale[1]=fp(1);
    for(int j=32;j<64;j++) d.x[j]=fp((j%2?0x80000000u:0u)+(j-32));
    compare(d);
}

int main() {
    sign_case();
    controls();
    edges();
    for(int p=0;p<5;p++) {
        differential(1536,75,2400,2,p);
        differential(1536,74,2368,1,p);
        differential(65,9,257,8,p);
        differential(1,1,1,1,p);
    }
    for(int i=1;i<=32;i++) differential(31+i,11,320+i,4,4);
    std::printf("PASS bitwise cases=%d rows=%d\n",cases,rows);
}
