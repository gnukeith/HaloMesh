#include "runtime_internal.hpp"
#include <cstdio>
using namespace hmrt;
int main(){
  StepPlan p; p.slots.resize(1); auto&s=p.slots[0]; s.kind=1; s.total_prompt_tokens=4096; s.late_flags=1; p.rows.resize(4096);
  for(unsigned i=0;i<4096;++i) p.rows[i]={1,i,0,0,0,UINT32_MAX,1};
  YocoPlan y(p,0,0,true);
  printf("%d %u\n", int(y.active()), y.late_dead(0,1));
}
