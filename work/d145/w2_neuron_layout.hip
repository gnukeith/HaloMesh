// d145 candidate, SOURCE ONLY (not compiled/executed here): gfx1151 fast8 W2 read
// from the reversible 128B neuron-major layout. Exact order: lane=L%8 owns g=L,L+8,..., 4 chains p%4,
// ordered s01/s23/sum, ((sum*a.scale)*w.scale), then shfl tree 4,2,1.
// Build (coordinator): hipcc --offload-arch=gfx1151 -O3 -ffp-contract=off -c ...
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ uint64_t ru(uint64_t x,uint64_t a){return ((x+a-1)/a)*a;}
static __device__ __forceinline__ float e8m0_f(uint8_t s){
    if(s==255) return __int_as_float(0x7fc00000);
    if(s==0)   return __int_as_float(0x00400000); // 2^-127
    return __int_as_float(uint32_t(s)<<23);
}
static __device__ __forceinline__ float e2m1_f(unsigned c){
    // branchless: sign | exponent/mantissa table
    const float mag[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    float v=mag[c&7]; return (c&8)?-v:v;
}
// layout: 128B header; for g: scales[scale_stride], then 32 cols[col_stride].
// masks: G u32 live-neuron bits (bit j -> neuron j). Dead block still flushes chain (+0).
template<int G_MAX>
__global__ void hm_w2_nm_fast8(const uint8_t* __restrict__ lay,
                               const uint32_t* __restrict__ masks,
                               const float* __restrict__ act,   // [G][32], dead lanes +-0
                               const float* __restrict__ asc,   // [G] power-of-2 scales
                               float* __restrict__ y,           // [N]
                               int N,int G,int K_live,uint8_t*err_flag){
    const int lane8=threadIdx.x&7;
    const int n=int(blockIdx.x)*32 + int(threadIdx.x>>3);
    if(n>=N) return;
    const uint64_t scale_stride=ru(uint64_t(N),128);
    const uint64_t col_bytes=(uint64_t(N)+1)>>1;
    const uint64_t col_stride=ru(col_bytes,128);
    const uint64_t block_stride=scale_stride+32*col_stride;
    const int used=K_live-(G-1)*32;
    const uint32_t tail_m=(used==32)?0xffffffffu:((1u<<used)-1u);
    float chain=0.f;
    for(int g=lane8;g<G;g+=8){ // same g%8 lane as native fast8
        const uint32_t m=masks[g] & ((g==G-1)?tail_m:0xffffffffu);
        const uint8_t* blk=lay+128+uint64_t(g)*block_stride;
        const uint8_t s=blk[n];                 // read+check ONCE, reused for all live j
        if(s==255){ if(err_flag) *err_flag=1; return; }
        if(m==0){ chain=__fadd_rn(chain,0.f); continue; } // mode2 flush parity
        uint8_t d[16]; // 32 nibbles at ORIGINAL j positions
        #pragma unroll
        for(int q=0;q<16;q++) d[q]=0;
        uint32_t mm=m;
        while(mm){
            int j=__ffs(mm)-1; mm&=mm-1;
            const uint8_t* col=blk+scale_stride+uint64_t(j)*col_stride;
            unsigned nib=(col[n>>1]>>((n&1)*4))&15u;
            d[j>>1]|=(j&1)?(uint8_t)(nib<<4):(uint8_t)nib;
        }
        const float* av=act+size_t(g)*32;
        float p0=0.f,p1=0.f,p2=0.f,p3=0.f;
        #pragma unroll
        for(int q=0;q<16;q++){
            const uint8_t b=d[q];
            if((q&3)==0){p0=__fmaf_rn(av[2*q],e2m1_f(b&15),p0);p0=__fmaf_rn(av[2*q+1],e2m1_f(b>>4),p0);}
            if((q&3)==1){p1=__fmaf_rn(av[2*q],e2m1_f(b&15),p1);p1=__fmaf_rn(av[2*q+1],e2m1_f(b>>4),p1);}
            if((q&3)==2){p2=__fmaf_rn(av[2*q],e2m1_f(b&15),p2);p2=__fmaf_rn(av[2*q+1],e2m1_f(b>>4),p2);}
            if((q&3)==3){p3=__fmaf_rn(av[2*q],e2m1_f(b&15),p3);p3=__fmaf_rn(av[2*q+1],e2m1_f(b>>4),p3);}
        }
        float ssum=__fadd_rn(__fadd_rn(p0,p1),__fadd_rn(p2,p3));
        float val=__fmul_rn(__fmul_rn(ssum,asc[g]),e8m0_f(s));
        chain=__fadd_rn(chain,val);
    }
    // exact fast8 tree: masks 4,2,1 inside each 8-lane row subgroup
    chain=__fadd_rn(chain,__shfl_xor_sync(0xffffffffu,chain,4,8));
    chain=__fadd_rn(chain,__shfl_xor_sync(0xffffffffu,chain,2,8));
    chain=__fadd_rn(chain,__shfl_xor_sync(0xffffffffu,chain,1,8));
    if(lane8==0) y[n]=chain;
}
// Per-expert launch: grid=(ceil(N/32), U), block=256.
// Recurring: scales G*N (validation+reuse), cols 768*A, masks 4G. Plan build not in kernel.
