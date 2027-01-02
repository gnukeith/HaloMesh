#include "spec_telemetry.hpp"
#include <cstdio>
using namespace hmrt::spec_telem;
int main(){
  SpecTelemetry t; t.configure(true,1);
  for(uint32_t i=0;i<kMaxSlotGens;++i){
    t.begin_step_at(1000ull+i*1000); t.begin_plan(1);
    t.add_stream(0,0,1,true,DraftSource::None,i+1); t.complete_plain(0,1,false,i+1);
    (void)t.finalize_step(nullptr,i+1,0,1500ull+i*1000);
  }
  printf("after fill overflow=%llu count=%u\n",(unsigned long long)t.slot_gen_overflow(),t.slot_gen_count());
  // one new generation (alloc_gen 999) observed over 5 steps, one stream each
  for(uint32_t k=0;k<5;++k){
    uint64_t st=1000000ull+k*1000;
    t.begin_step_at(st); t.begin_plan(1);
    t.add_stream(0,0,1,true,DraftSource::None,999); t.complete_plain(0,1,false,999);
    (void)t.finalize_step(nullptr,1000+k,0,st+500);
  }
  printf("after 1 new gen x5 steps overflow=%llu (want 1 unique gen)\n",(unsigned long long)t.slot_gen_overflow());
  // two streams same overflowed gen in one step
  t.begin_step_at(2000000); t.begin_plan(2);
  t.add_stream(0,0,1,true,DraftSource::None,1000); t.complete_plain(0,1,false,1000);
  t.add_stream(1,0,1,true,DraftSource::None,1000); t.complete_plain(1,1,false,1000);
  (void)t.finalize_step(nullptr,1006,0,2000500);
  printf("after another gen x2 streams overflow=%llu (want 2 unique gens)\n",(unsigned long long)t.slot_gen_overflow());
}
