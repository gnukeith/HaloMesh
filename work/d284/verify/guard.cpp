#include "runtime_internal.hpp"
#include <sanitizer/asan_interface.h>
#include <cstdio>
#include <bit>
#include "check.inc"
namespace hmrt {
#include "merge.inc"
namespace old {
#include "base.inc"
}
}
int main(){
    unsigned calls=0;
    constexpr unsigned rows=17;
    for(unsigned k:{16u,64u,66u,1024u}){
        const size_t n=k*rows;
        std::vector<unsigned> ids(3*n),ref(n),got(n);
        std::vector<float> vals(3*n),exp(n),act(n);
        for(unsigned i=0;i<3*n;++i){ids[i]=i;vals[i]=float(i%37);}
        auto mark=[&](bool set, unsigned d) {
            for(unsigned r=0;r<rows;r++)if(r%8>=d){
                auto apply=[&](void* p){
                    if(set) __asan_poison_memory_region(p,k*4);
                    else __asan_unpoison_memory_region(p,k*4);
                };
                for(unsigned rank=0;rank<3;rank++){
                    apply(ids.data()+rank*n+r*k);
                    apply(vals.data()+rank*n+r*k);
                }
                apply(got.data()+r*k);
                apply(act.data()+r*k);
            }
        };
        for(unsigned r:{0u,1u,7u,8u})for(unsigned j:{0u,1u,7u,8u})for(unsigned kind=0;kind<5;kind++){
            size_t o=(kind%3)*n+r*k+j;
            const uint32_t bits[]={1u,0x7f800001u,0x80000000u,0xff800000u,0u};
            float orig=vals[o];unsigned id=ids[o];
            if(kind==2)ids[o]=0xfffffffe;
            if(kind==3)ids[o]=UINT32_MAX;
            vals[o]=std::bit_cast<float>(bits[kind]);
            old::dspine2_merge_topk(ids.data(),vals.data(),rows,k,k,ref.data(),exp.data(),k==16);
            for(unsigned d=0;d<=8;d++){
                mark(true,d);
                dspine2_merge_topk(ids.data(),vals.data(),rows,k,k,got.data(),act.data(),k==16,d);
                mark(false,d);
                for(unsigned rr=0;rr<rows;rr++)if(rr%8<d){
                    CHECK(!memcmp(got.data()+rr*k,ref.data()+rr*k,k*4));
                    CHECK(!memcmp(act.data()+rr*k,exp.data()+rr*k,k*4));
                }
                ++calls;
            }
            ids[o]=id;vals[o]=orig;
        }
    }
    printf("PASS ASan-poisoned inactive input/output calls=%u k=16,64,66,1024 depth=0..8 row and entry positions=0,1,7,8\n",calls);
}
