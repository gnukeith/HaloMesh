#include "runtime_internal.hpp"
#include <bit>
#include <cstdio>
#include <cstdlib>
#include "check.inc"
namespace hmrt {
#include "merge.inc"
namespace old{
#include "base.inc"
}
}
int main(){
    struct shape {unsigned slots,k,depth,pattern;};
    for(auto [bs,k,d,p]:{shape{1,16,8,0},{8,16,8,0},{1,1024,1,0},{1,1024,8,0},
                          {8,1024,2,0},{8,1024,7,0},{8,1024,8,0},{16,1024,8,0},
                          {8,1024,8,1},{8,1024,8,2},{8,1024,8,3},{8,1024,8,4}}){
        unsigned rows=bs*(k==16?7:8),n=rows*k;
        std::vector<unsigned> id(3*n),a(n),b(n,0xc001c0de);
        std::vector<float> val(3*n),x(n),y(n,-351.f);
        unsigned seed=6151;
        for(unsigned i=0;i<3*n;i++){
            seed=1664525*seed+1013904223;
            id[i]=(i/n)*43104u+i%k;
            val[i]=float((seed>>8)%10000)*0.001f;
            if(p==1) val[i]=1.f;
            if(p==2 && i%k==0) {id[i]=UINT32_MAX;val[i]=-INFINITY;}
            if(p==3 && i%k==0) val[i]=std::bit_cast<float>(1u);
            if(p==4 && (i/k)%8==7 && i%k==0) val[i]=std::bit_cast<float>(1u);
        }
        auto run=[&](bool old_code){
            using Clock=std::chrono::steady_clock;
            const unsigned repeats=(k==16?1500u:12u)/bs+1;
            auto start=Clock::now();
            for(unsigned i=0;i<repeats;i++){
                if(old_code) old::dspine2_merge_topk(id.data(),val.data(),rows,k,k,a.data(),x.data(),k==16);
                else dspine2_merge_topk(id.data(),val.data(),rows,k,k,b.data(),y.data(),k==16,d);
            }
            return std::chrono::duration<double,std::micro>(Clock::now()-start).count()/repeats;
        };
        for(int j=-4;j<PAIRS;j++){
            double t[2];
            for(unsigned i=0;i<2;i++){unsigned side=(j&1)^i;t[side]=run(side==0);}
            for(unsigned r=0;r<rows;r++){
                if(r%8<d){
                    CHECK(!memcmp(&a[r*k],&b[r*k],k*4) && !memcmp(&x[r*k],&y[r*k],k*4));
                }else for(unsigned i=r*k;i<(r+1)*k;i++) CHECK(b[i]==0xc001c0de && y[i]==-351.f);
            }
            if(j>=0)printf("%u %u %u %u %d %.6f %.6f\n",bs,k,d,p,j,t[0],t[1]);
        }
    }
}
