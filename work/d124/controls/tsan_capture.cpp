#include "step_profile.hpp"
#include <atomic>
#include <thread>
using namespace hmrt::step_profile;
static uint64_t clk(void*) noexcept { return 0; }
static bool cr(void*,void**o) noexcept { static char x; *o=&x; return true; }
static void de(void*,void*) noexcept {}
static bool rec(void*,void*,void*) noexcept { return true; }
static bool syn(void*,void*) noexcept { return true; }
static bool el(void*,void*,void*,float*o) noexcept { *o=1.0f; return true; }
int main(){
  EventOps ops{nullptr,&cr,&de,&rec,&syn,&el};
  StepProfiler p; if(!p.init(ops,&clk)) return 2;
  {
    StepScope s(&p,Phase::Decode,8,(void*)1,2);
    std::atomic<int> ph{0};
    auto f=[&](int id){
      LaneScope l(&p);
      CaptureSuppressGuard g(&p);
      for(int i=0;i<(id?3:2);++i) p.note_moe_route_api_dispatch();
      ph.fetch_add(1); while(ph.load()<2) std::this_thread::yield();
      (void)g.route_api_dispatch();
    };
    std::thread a(f,0), b(f,1); a.join(); b.join();
    s.finish();
  }
  p.shutdown();
  return 0;
}
