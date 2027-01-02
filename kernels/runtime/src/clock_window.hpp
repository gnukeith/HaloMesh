#pragma once
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>

// Private single-device diagnostic. Timestamps delimit work on the same
// HIP stream, including any time spent waiting for the host to enqueue it.
namespace phase {
enum Part { Other, RecLinear, RecState, AttnLinear, Attention, Dense, Gate, Route, Latent, Experts, Shared, Count };
struct ClockWindow {
    static constexpr unsigned size=512;
    hipEvent_t events[size]{};
    Part what[size]{};
    unsigned used=0, made=0;
    bool active=false;
    double total[Count]{};
    bool allocate(){
        if(made) return false;
        while(made<size){
            if(hipEventCreate(&events[made])!=hipSuccess)return false;
            ++made;
        }
        return true;
    }
    bool start(){
        if(active||made!=size)return false;
        used=0;
        std::fill_n(total,Count,0.);
        active=true;
        return true;
    }
    bool mark(hipStream_t stream,Part part){
        if(!active)return true;
        if(!stream||used>=size||part>=Count||hipEventRecord(events[used],stream)!=hipSuccess)return false;
        what[used++]=part;
        return true;
    }
    // The probe only calls this after the engine's end-of-step stream fence.
    bool finish(){
        if(!active||used<2)return false;
        for(unsigned i=1;i<used;++i){
            float ms=0;
            if(hipEventElapsedTime(&ms,events[i-1],events[i])!=hipSuccess||
               !std::isfinite(ms)||ms<0.f)return false;
            total[what[i]]+=ms;
        }
        active=false;
        return true;
    }
    bool release(){
        active=false;
        bool ok=true;
        while(made) if(hipEventDestroy(events[--made])!=hipSuccess)ok=false;
        return ok;
    }
};
inline thread_local ClockWindow window;
}
