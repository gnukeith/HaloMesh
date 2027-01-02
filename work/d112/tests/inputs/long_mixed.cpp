#include "spec_telemetry.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
using namespace hmrt::spec_telem;
#define REQUIRE(e) do{if(!(e)){std::fprintf(stderr,"invalid setup line %d\n",__LINE__);std::exit(2);}}while(0)
int main(){
    int bad=0;
    for (unsigned steps : {32u,128u,512u,2048u,8192u}) {
        SpecTelemetry t;
        REQUIRE(t.configure(true, 17171717u));
        uint32_t y[9]={11,12,13,14,15,16,17,18,19};
        uint64_t tick=0, count=0;
        for(unsigned j=0;j<steps;++j){
            const unsigned streams=1+(j/4)%16;
            const unsigned k=8;
            t.begin_step_at(tick+1);
            t.begin_plan(streams*(k+1));
            for (unsigned s=0;s<streams;s++){
                auto gen=uint64_t(1+j/32);
                REQUIRE(t.add_stream(s,k,k+1,true,DraftSource::DSpine2,gen));
                auto n=1+(s+7*j)%(k+1);
                uint32_t out[9];
                std::memcpy(out,y,sizeof(y));out[n-1]=31;
                auto obs=observe_verify_decision(y,k,out,n,k+1,UINT32_MAX,0,nullptr);
                TokenDelivery delivered{n,0,0,0};
                REQUIRE(t.complete_stream(s,obs,false,gen,&delivered));
                count+=n;
            }
            t.add_phase_ns(Phase::Draft,11000000);
            t.add_phase_ns(Phase::Proposal,5000000);
            t.add_phase_ns(Phase::Verify,60050000); t.add_phase_ns(Phase::Rollback,5000000);
            t.exclude_phase_ns(Phase::Verify,50000);
            tick+=100000000;
            REQUIRE(t.finalize_step(nullptr,j+1,0,tick));
        }
        REQUIRE(t.total_stats().committed==count && t.delivery_census().accepted==count);
        FILE *f=std::tmpfile(); REQUIRE(f); REQUIRE(t.emit_drain(f,steps,true)); std::rewind(f);
        std::array<char,65537> line{}; REQUIRE(std::fgets(line.data(),line.size(),f));
        const size_t n=std::strlen(line.data());
        const bool split=std::strstr(line.data(),"\"aggregate_overflow\":1");
        bool over=split && n>4096;
        std::printf("steps=%u S=1..16 K=8 committed=%llu split=%d summary_bytes=%zu too_long=%d\n",steps,(unsigned long long)count,split,n,over);
        unsigned frames=1; while(std::fgets(line.data(),line.size(),f)){REQUIRE(std::strlen(line.data())<=4096); ++frames;}
        REQUIRE(!std::ferror(f) && split==(frames>1)); std::fclose(f);
        if(over)++bad;
    }
    return bad?1:0;
}
