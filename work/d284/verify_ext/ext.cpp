#include "runtime_internal.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <bit>
#include <vector>
namespace hmrt {
#include "merge_y22.inc"
}
using namespace hmrt;
static unsigned w57344, w40, wall;
static bool check_zero=true;
extern "C" void __real_explicit_bzero(void*,size_t);
extern "C" void __wrap_explicit_bzero(void *p,size_t n){
    __real_explicit_bzero(p,n);
    ++wall; if(n==57344) ++w57344; if(n==40) ++w40;
    if(check_zero){ const auto *d=static_cast<volatile unsigned char*>(p); for(size_t i=0;i<n;i++) if(d[i]) { std::puts("NONZERO WIPE"); std::exit(3); } }
}
static bool fail_new;
extern "C" void* __real__Znwm(size_t);
extern "C" void* __wrap__Znwm(size_t n){
    if(fail_new && n==24576){ fail_new=false; throw std::bad_alloc(); }
    return __real__Znwm(n);
}
static void reset(){ w57344=w40=wall=0; }
int main(){
    constexpr unsigned k=1024;
    auto fill=[&](std::vector<unsigned>&id,std::vector<float>&v,unsigned rows){
        id.resize(3*size_t(rows)*k); v.resize(3*size_t(rows)*k);
        for(unsigned rk=0;rk<3;++rk) for(unsigned r=0;r<rows;++r) for(unsigned i=0;i<k;++i){
            size_t o=(size_t(rk)*rows+r)*k+i; id[o]=rk*43104u+((i+r)%43104u); v[o]=float((i*7+r)%97);
        }
    };
    // 1) unordered high-id bad_alloc unwind
    {
        unsigned rows=1; std::vector<unsigned> id; std::vector<float> v; fill(id,v,rows);
        id[5]=0x80000001u;
        std::vector<unsigned> oi(rows*k,0xdeadc0deu); std::vector<float> ov(rows*k,std::bit_cast<float>(0xdeadc0deu));
        // Warm TLS capacities first, then fail the high-id fallback fb.reserve allocation.
        dspine2_merge_topk(id.data(),v.data(),rows,k,k,oi.data(),ov.data(),false,8);
        reset(); fail_new=true; bool thrown=false;
        try { dspine2_merge_topk(id.data(),v.data(),rows,k,k,oi.data(),ov.data(),false,8); }
        catch(const std::bad_alloc&){ thrown=true; }
        if(!thrown || w57344!=1 || w40!=1) { std::printf("FAIL alloc w57344=%u w40=%u\n",w57344,w40); return 2; }
        reset(); dspine2_merge_topk(id.data(),v.data(),rows,k,k,oi.data(),ov.data(),false,8);
        if(w57344!=1) { std::printf("FAIL reuse w57344=%u\n",w57344); return 2; }
    }
    // 2) all sentinel unordered: no scratch writes/wipes, exact sentinel outputs
    {
        unsigned rows=3; std::vector<unsigned> id; std::vector<float> v; fill(id,v,rows);
        for(size_t i=0;i<id.size();++i){ id[i]=UINT32_MAX; v[i]=-INFINITY; }
        std::vector<unsigned> oi(rows*k,0xdeadc0deu); std::vector<float> ov(rows*k,std::bit_cast<float>(0xdeadc0deu));
        reset(); dspine2_merge_topk(id.data(),v.data(),rows,k,k,oi.data(),ov.data(),false,8);
        if(wall!=0) { std::printf("FAIL allsentinel wall=%u\n",wall); return 2; }
        for(unsigned i=0;i<rows*k;++i){ uint32_t b; std::memcpy(&b,&ov[i],4); if(oi[i]!=UINT32_MAX || b!=0xff800000u){ std::puts("FAIL sentinel output"); return 2; } }
    }
    // 3) single first exceptional: one fast scratch wipe, high-water erased
    {
        unsigned rows=3; std::vector<unsigned> id; std::vector<float> v; fill(id,v,rows);
        for(unsigned rk=0;rk<3;++rk) for(unsigned i=0;i<k;++i){ size_t o=(size_t(rk)*rows+0)*k+i; id[o]=UINT32_MAX; v[o]=-INFINITY; }
        std::vector<unsigned> oi(rows*k,0xdeadc0deu); std::vector<float> ov(rows*k,std::bit_cast<float>(0xdeadc0deu));
        reset(); dspine2_merge_topk(id.data(),v.data(),rows,k,k,oi.data(),ov.data(),false,8);
        if(w57344!=1) { std::printf("FAIL first w57344=%u\n",w57344); return 2; }
    }
    // 4) repeated zero-progress exceptional rows capped at 8 fast attempts
    {
        unsigned rows=12; std::vector<unsigned> id; std::vector<float> v; fill(id,v,rows);
        for(unsigned rk=0;rk<3;++rk) for(unsigned r=0;r<rows;++r){ size_t o=(size_t(rk)*rows+r)*k+19; v[o]=NAN; }
        std::vector<unsigned> oi(rows*k,0xdeadc0deu); std::vector<float> ov(rows*k,std::bit_cast<float>(0xdeadc0deu));
        reset(); dspine2_merge_topk(id.data(),v.data(),rows,k,k,oi.data(),ov.data(),false,8);
        if(w57344!=8) { std::printf("FAIL cap w57344=%u\n",w57344); return 2; }
    }
    std::puts("PASS unordered bad_alloc unwind, all-sentinel no-wipe, single-first one-wipe, zero-progress cap8, all bzero bytes verified");
    return 0;
}
