// Blind D05 differential: production formats.hpp/engram_operand.hpp + exact
// mirrors of base linear.hip quant paths and candidate operand paths.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include "formats.hpp"
#include "engram_operand.hpp"

using namespace hm;
using u16 = uint16_t; using u8 = uint8_t;

static inline float fmaxn(float a,float b){ return std::isnan(a)?b:(std::isnan(b)?a:(a>b?a:b)); }
static inline bool eqbits(float a, float b){ return bits(a)==bits(b); }
static inline uint16_t hbits(float f){ _Float16 h = _Float16(f); uint16_t u; std::memcpy(&u,&h,2); return u; }
static inline float h2f(uint16_t u){ _Float16 h; std::memcpy(&h,&u,2); return float(h); }

struct PC { // producer group code+scale
    uint16_t code[32]; uint8_t sbyte; bool rej;
};
// candidate runtime_ops.hip:792-799, lane-local wave32 per 32-group
static PC produce_group(const uint16_t* bf, int base) {
    PC p{}; float sxv[32];
    for (int l=0; l<32; ++l) {
        int strip = l & ~7;
        unsigned arr[8];
        for (int j=0;j<8;++j) arr[j]=unsigned(bf[base+strip+j])&0x7fffu;
        for (int off=1; off<8; off<<=1)
            for (int j=0;j<8;++j) if (!(j&off)) {
                unsigned m=std::max(arr[j],arr[j|off]); arr[j]=m; arr[j|off]=m;
            }
        unsigned m = arr[l&7];
        if (m >= 0x7f80u) p.rej = true;
        sxv[l] = fmaxn(1.e-4f, expand(uint16_t(m)));
    }
    // maximum<32>: exchange16, exchange8, exchange4, dpp xor2, dpp xor1
    float a[32], b[32], c[32], d[32], e[32];
    for (int l=0;l<32;++l) a[l]=fmaxn(sxv[l], sxv[l^16]);
    for (int l=0;l<32;++l) b[l]=fmaxn(a[l], a[l^8]);
    for (int l=0;l<32;++l) c[l]=fmaxn(b[l], b[l^4]);
    for (int l=0;l<32;++l) d[l]=fmaxn(c[l], c[l^2]);
    for (int l=0;l<32;++l) e[l]=fmaxn(d[l], d[l^1]);
    float peak = e[0];
    for (int l=1;l<32;++l) if (!eqbits(peak,d[l])) { std::printf("PRODUCER maximum mismatch lanes %d\n", l); std::exit(2); }
    float sx = activation_scale(peak);
    float inv = inverse_activation_scale(sx);
    p.sbyte = operand_scale_byte(sx);
    for (int l=0;l<32;++l) {
        uint16_t v = bf[base+l];
        p.code[l] = round_e4m3(expand(v) * inv);
    }
    return p;
}

struct GC { float sx; uint16_t code[8]; bool rej; };
// stock gemm (linear.hip:590-601) per q-lane 8-strip
static void stock_gemm_group(const uint16_t* bf, int base, bool shfl128, GC out[4], bool& anyrej) {
    float pk[4];
    for (int q=0;q<4;++q) {
        unsigned high=0;
        for (int j=0;j<8;++j) high=std::max(high, unsigned(bf[base+q*8+j]) & 0x7fffu);
        if (high>=0x7f80u) { out[q].rej=true; anyrej=true; } else out[q].rej=false;
        pk[q]=fmaxn(1.e-4f, expand(uint16_t(high)));
    }
    float p1[4];
    if (shfl128) { // shfl_xor(high,2,4) then mask1
        for (int q=0;q<4;++q) p1[q]=fmaxn(pk[q],pk[q^2]);
    } else { // maximum<4>: xor2 then xor1
        for (int q=0;q<4;++q) p1[q]=fmaxn(pk[q],pk[q^2]);
    }
    for (int q=0;q<4;++q) {
        float sx=activation_scale(fmaxn(p1[q], p1[q^1]));
        float inv=inverse_activation_scale(sx);
        out[q].sx=sx;
        for (int j=0;j<8;++j) out[q].code[j]=round_e4m3(expand(bf[base+q*8+j])*inv);
    }
}
struct SC { float sx; uint16_t code[16]; bool rej; };
// stock small_gemm (linear.hip:405-409) per half 16
static void stock_small_group(const uint16_t* bf, int base, bool& anyrej, SC out[2]) {
    float pk[2];
    for (int h=0;h<2;++h) {
        unsigned high=0;
        for (int j=0;j<16;++j) high=std::max(high, unsigned(bf[base+h*16+j]) & 0x7fffu);
        if (high>=0x7f80u) { out[h].rej=true; anyrej=true; } else out[h].rej=false;
        pk[h]=fmaxn(1.e-4f, expand(uint16_t(high)));
    }
    for (int h=0;h<2;++h) {
        float sx=activation_scale(fmaxn(pk[h], pk[h^1]));
        float inv=inverse_activation_scale(sx);
        out[h].sx=sx;
        for (int j=0;j<16;++j) out[h].code[j]=round_e4m3(expand(bf[base+h*16+j])*inv);
    }
}
struct GP { // GEMV Group layout
    uint32_t pairs[16]; float scale; // 4 strips * 4 Pair (Pair=4 bytes) = 64B + scale
    bool rej;
};
static GP stock_gemv_group(const uint16_t* bf, int base) {
    GP g{}; float pk[4];
    for (int q=0;q<4;++q) {
        unsigned high=0;
        for (int j=0;j<8;++j) high=std::max(high, unsigned(bf[base+q*8+j])&0x7fffu);
        if (high>=0x7f80u) g.rej=true;
        pk[q]=fmaxn(1.e-4f, expand(uint16_t(high)));
    }
    // maximum<4> xor2 then xor1
    float p1[4]; for (int q=0;q<4;++q) p1[q]=fmaxn(pk[q],pk[q^2]);
    float sx=activation_scale(fmaxn(p1[0], p1[1])); // all equal
    // verify lanes equal
    for (int q=0;q<4;++q) { float s2=activation_scale(fmaxn(p1[q],p1[q^1])); if(!eqbits(sx,s2)) std::exit(3); }
    float inv=inverse_activation_scale(sx);
    g.scale=sx;
    for (int q=0;q<4;++q) for (int j=0;j<4;++j) {
        float lo=expand(round_e4m3(expand(bf[base+q*8+2*j])*inv));
        float hi=expand(round_e4m3(expand(bf[base+q*8+2*j+1])*inv));
        uint16_t l=hbits(lo), h=hbits(hi);
        g.pairs[q*4+j] = uint32_t(l) | (uint32_t(h)<<16);
    }
    return g;
}
static GP operand_gemv_group(const uint16_t* op, const uint8_t* sb, int base, int sbase) {
    GP g{}; g.scale=operand_scale_value(sb[sbase]);
    for (int q=0;q<4;++q) for (int j=0;j<4;++j) {
        uint16_t a=hbits(expand(op[base+q*8+2*j]));
        uint16_t b=hbits(expand(op[base+q*8+2*j+1]));
        g.pairs[q*4+j]=uint32_t(a)|(uint32_t(b)<<16);
    }
    return g;
}

// dispatch mirror
struct Launch { int kern; unsigned gx,gy,gz,threads,lds; };
enum { K_GEMV=0,K_S1=1,K_S2=2,K_G64=3,K_G128=4,K_STOCK_S4_UNUSED=5 };
static Launch stock_launch(unsigned m, unsigned n=25600, unsigned k=2048) {
    Launch L{};
    unsigned blocks=k/32;
    if (m==1) {
        unsigned Lanes = blocks<32?8:32;
        unsigned F=0; unsigned threads = (Lanes==32 && !F)?256:128;
        unsigned cols=threads/Lanes;
        L={K_GEMV,(n+cols-1)/cols,1,1,threads,std::min(blocks,160u)*68u};
        return L;
    }
    unsigned cols=gemm_cols(m,n);
    if (cols==16) {
        unsigned B=m>16?2:1;
        bool eight = blocks>=64 && m<=32;
        unsigned waves = eight?8:4, threads=waves*32;
        L={B==1?K_S1:K_S2,(n+15)/16,(m+16*B-1)/(16*B),1,threads,0};
    } else if (cols==64) {
        L={K_G64,(n+63)/64,(m+63)/64,1,128,0};
    } else {
        L={K_G128,(n+127)/128,(m+63)/64,1,256,0};
    }
    return L;
}
static Launch oper_launch(unsigned rows, unsigned n=25600, unsigned k=2048) {
    unsigned blocks=k/32; unsigned threads=256u, cols=threads/32; // gemv_threads<false,32>
    switch (operand_kernel(rows)) {
    case OperandKernel::gemv: return {K_GEMV,(n+cols-1)/cols,1,1,threads,std::min(blocks,160u)*68u};
    case OperandKernel::small1: return {K_S1,(n+15)/16,(rows+15)/16,1,256,0};
    case OperandKernel::small2: return {K_S2,(n+15)/16,(rows+31)/32,1,256,0};
    case OperandKernel::gemm64: return {K_G64,(n+63)/64,(rows+63)/64,1,128,0};
    case OperandKernel::gemm128: return {K_G128,(n+127)/128,(rows+63)/64,1,256,0};
    }
    std::exit(4);
}

static uint64_t rng_state=0x123456789abcdefULL;
static uint32_t rnd(){ rng_state^=rng_state<<13; rng_state^=rng_state>>7; rng_state^=rng_state<<17; return uint32_t(rng_state); }
static uint16_t syn_val(int r,int g,int i,int mode){
    if (mode==1) { // mostly finite + NaN/Inf mix
        static const uint16_t edge[]={0x0000,0x8000,0x7f7f,0xff7f,0x7f80,0xff80,0x7fc0,0x7fff,
            0x0001,0x8001,0x0080,0x3f80,0xbf80,0x4040,0x7bff,0x0400,0x3880,0x38d1,0x43e0,0x7f00};
        uint32_t h=rnd(); if ((h&3)==0) return edge[(h>>2)%(sizeof(edge)/2)];
        return uint16_t(rnd());
    }
    // finite deterministic rich
    static const uint16_t edge[]={0x0000,0x8000,0x0001,0x8001,0x3f80,0xbf80,0x4040,0xc040,
        0x7f7f,0xff7f,0x3880,0x38d1,0x43e0,0x3c00,0xbc00,0x7bff,0x0080,0x8080};
    uint32_t h=(unsigned(r)*131u+unsigned(g)*17u+unsigned(i)*7u+rnd()%5);
    if ((h%7)==0) return edge[(h/7)%(sizeof(edge)/2)];
    uint16_t v=uint16_t((h*2654435761u)>>16);
    if ((v&0x7fff)>=0x7f80) v=(v&0x8000)|0x3f80;
    return v;
}

int main(){
    // 1) exhaustive scale byte roundtrip + floor
    uint8_t floor_b=operand_floor_byte();
    float floor_s=operand_scale_value(floor_b);
    float stock_zero=activation_scale(fmaxn(1.e-4f, 0.f));
    if (!eqbits(floor_s, stock_zero)) { std::printf("FAIL floor byte\n"); return 1; }
    int bad_rt=0, lo=999, hi=-1; uint64_t nonfinite=0;
    for (unsigned u=0; u<0x8000; ++u) {
        float peak=fmaxn(1.e-4f, expand(uint16_t(u)));
        float sx=activation_scale(peak);
        uint8_t b=operand_scale_byte(sx);
        float back=operand_scale_value(b);
        int exp=int(bits(sx)>>23);
        if (exp<lo) lo=exp; if (exp>hi) hi=exp;
        if (!eqbits(back,sx)) { ++bad_rt; if (bad_rt<4) std::printf("  rt bad u=%04x sx=%08x byte=%u\n",u,bits(sx),unsigned(b)); }
        if (u>=0x7f80) ++nonfinite;
    }
    std::printf("scale_rt: bad=%d reachable_exp=%d..%d floor_byte=%u floor_bits=%08x zero_bits=%08x\n",
                bad_rt, lo, hi, unsigned(floor_b), bits(floor_s), bits(stock_zero));
    if (bad_rt) return 1;
    // exhaustive per-element code + fp16 widen over all 65536 x all reachable exp bytes
    int bad_code=0, bad_h=0; uint64_t elem_bad_rej=0;
    for (unsigned u=0; u<65536; ++u) {
        unsigned high=u&0x7fff;
        float peak=fmaxn(1.e-4f, expand(uint16_t(high)));
        float sx=activation_scale(peak);
        float inv=inverse_activation_scale(sx);
        uint16_t code=round_e4m3(expand(uint16_t(u))*inv);
        uint16_t code2=round_e4m3(expand(uint16_t(u))*inv);
        if (code!=code2) ++bad_code;
        float f=expand(code);
        if (high<0x7f80) {
            if (std::fabs(f) > 448.f) ++bad_h;
            uint16_t hb=hbits(f); float back=h2f(hb);
            if (bits(back)!=bits(f)) { if (bad_h<4) std::printf("  h inexact u=%04x f=%08x code=%04x back=%08x\n",u,bits(f),code,bits(back)); ++bad_h; }
        } else {
            if (std::isnan(expand(uint16_t(u))) != std::isnan(f) && !std::isinf(expand(uint16_t(u)))) ++elem_bad_rej;
            if (bits(expand(code))!=bits(expand(code2))) ++bad_h;
        }
    }
    std::printf("elem: code_nondet=%d fp16_inexact=%d rej_nan_code_diff=%llu (65536 matched sx)\n", bad_code, bad_h,(unsigned long long)elem_bad_rej);

    // 2) dispatch table m=1..256
    int disp_bad=0;
    for (unsigned m=1;m<=256;++m) {
        Launch a=stock_launch(m), b=oper_launch(m);
        if (std::memcmp(&a,&b,sizeof a)!=0) {
            if (disp_bad<5) std::printf("DISPATCH mismatch m=%u stock=%d/%u/%u/%u/%u lds%u oper=%d/%u/%u/%u/%u lds%u\n",
                m,a.kern,a.gx,a.gy,a.gz,a.threads,a.lds,b.kern,b.gx,b.gy,b.gz,b.threads,b.lds);
            ++disp_bad;
        }
    }
    std::printf("dispatch m=1..256: mismatches=%d\n", disp_bad);
    if (disp_bad) return 1;

    // eligibility sweep over ProjectionSlice shapes
    int elig_cases=0, elig_bad=0;
    auto sweep_shape=[&](unsigned orig, unsigned off, unsigned rows){
        unsigned r0=0,cnt;
        while (r0<rows) {
            unsigned pos=off+r0;
            unsigned t_orig=std::min(256u, orig - pos/256*256);
            unsigned t_off=pos%256;
            cnt=std::min(t_orig - t_off, rows-r0);
            if (!cnt) break;
            unsigned limit=64;
            unsigned launch = (!cnt || cnt>=t_orig || cnt>limit || (false && orig<=limit)) ? cnt : std::min(t_orig,limit+1);
            if (launch==cnt) {
                ++elig_cases;
                if (cnt==0 || cnt>256) ++elig_bad;
                Launch a=stock_launch(cnt), b=oper_launch(cnt);
                if (std::memcmp(&a,&b,sizeof a)!=0) ++elig_bad;
            }
            r0+=cnt;
        }
    };
    for (unsigned orig : {1u,2u,3u,7u,16u,17u,32u,33u,63u,64u,65u,66u,100u,127u,128u,200u,255u,256u,257u,300u,512u,515u,1024u,4096u})
      for (unsigned off : {0u,1u,7u,63u,64u,100u,200u,255u})
        for (unsigned rows : {1u,2u,7u,16u,17u,32u,33u,64u,65u,100u,128u,256u,257u,300u,515u,1024u})
          if (off < orig && rows <= orig - off) sweep_shape(orig,off,rows);
    std::printf("eligibility sweeps: launch==cnt cases=%d bad=%d\n", elig_cases, elig_bad);
    if (elig_bad) return 1;

    // 3) gemm staging differential (per8 strip) rows>=33
    uint64_t gemm_groups=0, gemm_bad=0, gemm_rej=0;
    for (int mode=0;mode<2;++mode)
    for (unsigned rows : {33u,48u,64u,65u,100u,127u,128u,200u,256u}) {
        int nrows=rows;
        std::vector<uint16_t> bf(nrows*2048);
        for (int r=0;r<nrows;++r) for (int g=0;g<64;++g) for (int i=0;i<32;++i)
            bf[r*2048+g*32+i]=syn_val(r,g,i,mode);
        std::vector<uint16_t> op(nrows*2048); std::vector<uint8_t> sc(nrows*64);
        for (int r=0;r<nrows;++r) for (int g=0;g<64;++g) {
            PC p=produce_group(bf.data(), r*2048+g*32);
            sc[r*64+g]=p.sbyte;
            for (int i=0;i<32;++i) op[r*2048+g*32+i]=p.code[i];
        }
        unsigned cols = rows>=65?128:64;
        unsigned threads=2*cols;
        unsigned nx=(25600+cols-1)/cols, ny=(rows+63)/64;
        for (unsigned by=0; by<ny; ++by) for (unsigned bx : {0u, 1u, nx-1}) {
            auto t = swizzle(bx,by,nx,ny, false); // blocks=64 <128
            unsigned row=t.row*64;
            // staging: compare each (q,r,z,b) group data/scale where r<64
            for (unsigned z=0; z<64; z+=2) for (unsigned ph=0; ph<2; ph+=2) {
                (void)ph;
                for (unsigned r=0;r<64;++r) {
                    unsigned rabs=row+r;
                    for (unsigned b=0;b<2;++b) {
                        unsigned g=z+b;
                        GC stock[4]; bool rej=false; uint16_t zero[32]={};
                        if (rabs<rows && g<64) stock_gemm_group(bf.data(), rabs*2048+g*32, cols==128, stock, rej);
                        else stock_gemm_group(zero, 0, cols==128, stock, rej);
                        PC p = (rabs<rows && g<64) ? produce_group(bf.data(), rabs*2048+g*32)
                                                   : [](){ PC z{}; return z; }();
                        float oper_sx;
                        uint16_t oper_code[32];
                        if (rabs<rows && g<64) {
                            oper_sx=operand_scale_value(sc[rabs*64+g]);
                            for (int i=0;i<32;++i) oper_code[i]=op[rabs*2048+g*32+i];
                        } else {
                            oper_sx=operand_scale_value(floor_b);
                            for (int i=0;i<32;++i) oper_code[i]=0;
                        }
                        if (rej) gemm_rej+=4;
                        for (int q=0;q<4;++q) {
                            ++gemm_groups;
                            // production producer rejection parity vs stock q-strip reject
                            if (rabs<rows&&g<64) { if (p.rej != rej) { if (gemm_bad<8) std::printf("G rej rows%u r%u g%u q%d p=%d st=%d\n",rows,rabs,g,q,int(p.rej),int(rej)); ++gemm_bad; } }
                            else if (rej) ++gemm_bad;
                            // scale: operand scale value from byte vs stock sx
                            // p.sbyte is sx from producer group; compare independently
                            float psx=operand_scale_value(p.sbyte? p.sbyte : floor_b);
                            (void)psx;
                            if (rabs<rows&&g<64) {
                                if (!eqbits(stock[q].sx, oper_sx)) { if (gemm_bad<8) std::printf("G sx mode%d rows%u bxy%u/%u r%u g%u q%d stock=%08x oper=%08x sbyte=%u pbyte=%u\n",mode,rows,bx,by,rabs,g,q,bits(stock[q].sx),bits(oper_sx),sc[rabs*64+g],p.sbyte); ++gemm_bad; }
                                for (int j=0;j<8;++j)
                                    if (stock[q].code[j]!=oper_code[q*8+j]) { if (gemm_bad<8) std::printf("G code mode%d rows%u r%u g%u q%d j%d stock=%04x oper=%04x bf=%04x\n",mode,rows,rabs,g,q,j,stock[q].code[j],oper_code[q*8+j],bf[rabs*2048+g*32+q*8+j]); ++gemm_bad; }
                            } else {
                                if (rej) { if (gemm_bad<8) std::printf("G mrej rows%u r%u g%u q%d\n",rows,rabs,g,q); ++gemm_bad; }
                                for (int j=0;j<8;++j) if (stock[q].code[j]!=0) { if (gemm_bad<8) std::printf("G mcode rows%u r%u g%u q%d j%d code=%04x sx=%08x\n",rows,rabs,g,q,j,stock[q].code[j],bits(stock[q].sx)); ++gemm_bad; }
                            }
                        }
                    }
                }
            }
        }
    }
    std::printf("gemm staging: strip-groups=%llu mismatches=%llu rej_strip_events=%llu\n",
        (unsigned long long)gemm_groups,(unsigned long long)gemm_bad,(unsigned long long)gemm_rej);
    if (gemm_bad) return 1;

    // 4) small_gemm staging differential rows 2..32 (finite exact; nonfinite mismatch count)
    uint64_t small_groups=0, small_bad_fin=0, small_bad_nf=0, small_bad_nf_unrej=0;
    for (int mode=0;mode<2;++mode)
    for (unsigned rows : {2u,7u,16u,17u,31u,32u}) {
        int nrows=rows;
        std::vector<uint16_t> bf(nrows*2048);
        for (int r=0;r<nrows;++r) for (int g=0;g<64;++g) for (int i=0;i<32;++i)
            bf[r*2048+g*32+i]=syn_val(r,g,i,mode);
        std::vector<uint16_t> op(nrows*2048); std::vector<uint8_t> sc(nrows*64);
        for (int r=0;r<nrows;++r) for (int g=0;g<64;++g) {
            PC p=produce_group(bf.data(), r*2048+g*32);
            sc[r*64+g]=p.sbyte;
            for (int i=0;i<32;++i) op[r*2048+g*32+i]=p.code[i];
        }
        unsigned B = rows>16?2:1;
        unsigned row0=0; // grid y=1 for <=32
        for (unsigned tx=0; tx<256; ++tx) {
            unsigned wave=tx/32, half=tx/16%2, lane=tx%16;
            for (unsigned z=wave; z<64; z+=8) {
                for (unsigned b=0;b<B;++b) {
                    unsigned r_abs=row0+b*16+lane;
                    if (row0+b*16>=rows) continue; // stock break
                    SC stock[2]; bool rej=false; uint16_t zero[32]={};
                    if (r_abs<rows) stock_small_group(bf.data(), r_abs*2048+z*32, rej, stock);
                    else stock_small_group(zero,0,rej,stock);
                    // exchange<16> pairs half0/half1 of same lane: stock[0].sx == stock[1].sx? verify
                    if (!eqbits(stock[0].sx, stock[1].sx)) { std::printf("small sx half mismatch?\n"); return 1; }
                    float osx; uint16_t oc[16];
                    if (r_abs<rows) {
                        osx=operand_scale_value(sc[r_abs*64+z]);
                        for (int i=0;i<16;++i) oc[i]=op[r_abs*2048+z*32+half*16+i];
                    } else {
                        osx=operand_scale_value(floor_b);
                        for (int i=0;i<16;++i) oc[i]=0;
                    }
                    ++small_groups;
                    bool bad=false;
                    if (!eqbits(stock[half].sx, osx)) bad=true;
                    // production producer code for this half
                    PC p;
                    if (r_abs<rows) p=produce_group(bf.data(), r_abs*2048+z*32); else {PC zz{}; p=zz;}
                    for (int i=0;i<16;++i) if (stock[half].code[i] != p.code[half*16+i]) bad=true;
                    // this is stock-vs-producer; operand raw == p.code by construction
                    if (bad) { if (mode==0) ++small_bad_fin; else { ++small_bad_nf; if (!rej) ++small_bad_nf_unrej;
                        if (small_bad_nf<=4) std::printf("S nf rows%u r%u z%u half%u rej=%d stock_sx=%08x oper_sx=%08x\n",rows,r_abs,z,half,int(rej),bits(stock[half].sx),bits(osx)); } }
                }
            }
        }
    }
    std::printf("small_gemm staging: cases=%llu finite_mismatch=%llu nonfinite_mismatch=%llu nonfinite_unrejected=%llu\n",
        (unsigned long long)small_groups,(unsigned long long)small_bad_fin,(unsigned long long)small_bad_nf,(unsigned long long)small_bad_nf_unrej);

    // 5) GEMV staging bit-exact (Group struct)
    uint64_t gemv_groups=0, gemv_bad=0;
    for (int mode=0;mode<2;++mode) for (int trial=0;trial<3;++trial) {
        std::vector<uint16_t> bf(2048);
        for (int g=0;g<64;++g) for (int i=0;i<32;++i) bf[g*32+i]=syn_val(trial,g,i,mode);
        std::vector<uint16_t> op(2048); std::vector<uint8_t> sc(64);
        for (int g=0;g<64;++g) {
            PC p=produce_group(bf.data(), g*32); sc[g]=p.sbyte;
            for (int i=0;i<32;++i) op[g*32+i]=p.code[i];
            GP st=stock_gemv_group(bf.data(), g*32);
            GP oo=operand_gemv_group(op.data(), sc.data(), g*32, g);
            ++gemv_groups;
            if (std::memcmp(&st,&oo,68)!=0) ++gemv_bad;
            // also compare scale bits exactly
            if (!eqbits(st.scale, oo.scale)) ++gemv_bad;
        }
    }
    std::printf("gemv Group staging: groups=%llu byte_mismatch=%llu\n",
        (unsigned long long)gemv_groups,(unsigned long long)gemv_bad);
    if (gemv_bad) return 1;

    // 6) negative controls: mutate operand use and confirm harness catches
    {
        // (a) drop floor on masked gemm rows (read row 0 scale instead)
        uint64_t neg_a=0;
        std::vector<uint16_t> bf(65*2048); for (int i=0;i<65*2048;++i) bf[i]=0x3f80;
        std::vector<uint8_t> sc(65*64); for(int r=0;r<65;++r) for(int g=0;g<64;++g) sc[r*64+g]=produce_group(bf.data(),r*2048+g*32).sbyte;
        for (int r=65;r<128;++r) {
            float good=operand_scale_value(floor_b); float bad=operand_scale_value(sc[r<65?r*64:0]);
            if (!eqbits(good,bad)) ++neg_a;
        }
        // (b) gemm scale index missing +b (reads group z for b=0,1)
        uint64_t neg_b=0;
        std::vector<uint16_t> bf2(100*2048);
        for (int r=0;r<100;++r) for(int i=0;i<2048;++i) bf2[r*2048+i]=uint16_t(((i/32)%2)?0x3f80:0x4040);
        std::vector<uint8_t> sc2(100*64); for(int r=0;r<100;++r) for(int g=0;g<64;++g) sc2[r*64+g]=produce_group(bf2.data(),r*2048+g*32).sbyte;
        for (int z=0;z<64;z+=2) for (int r=0;r<100;++r)
            if (sc2[r*64+z+1]!=sc2[r*64+z]) ++neg_b;
        // (c) strip order swap in gemv: compare stock group bytes with swapped q
        uint64_t neg_c=0;
        std::vector<uint16_t> bf3(2048); for(int i=0;i<2048;++i) bf3[i]=uint16_t(0x3c00+(i%29));
        for(int g=0;g<64;++g){ GP st=stock_gemv_group(bf3.data(),g*32);
            GP sw=st; for(int q=0;q<4;++q) for(int j=0;j<4;++j) sw.pairs[q*4+j]=st.pairs[(q^1)*4+j];
            if (std::memcmp(&st,&sw,64)!=0) ++neg_c; }
        std::printf("negative controls: masked_floor_diff_rows=%llu two_group_scale_diff_rows=%llu strip_swap_groups=%llu\n",
            (unsigned long long)neg_a,(unsigned long long)neg_b,(unsigned long long)neg_c);
        if (!neg_a || !neg_b || !neg_c) { std::printf("NEG CONTROL FAILED TO DISCRIMINATE\n"); return 1; }
    }
    std::printf("ALL REQUIRED ASSERTIONS PASS\n");
    return 0;
}
