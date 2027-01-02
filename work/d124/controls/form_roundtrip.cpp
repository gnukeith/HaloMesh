#include "spec_telemetry.hpp"
#include <cstdio>
#include <cstring>
#include <string>
using namespace hmrt::spec_telem;
int main(){
  SpecState s;
  s.run_id=0x123456789abcdef0ULL; s.total.steps=1234567; s.total.decode_steps=765432; s.total.decode_streams=22222;
  s.total.spec_streams=11111; s.total.plain_streams=11111; s.total.proposed=88888; s.total.reached=77777; s.total.accepted=66666;
  s.total.committed=55555; s.total.verify_rows=99999; s.total.wasted_verify_rows=44444; s.total.all_accepted=33333; s.total.rejected=22222;
  s.total.truncated=11111; s.total.plain=11111; s.total.cancelled=7; s.total.failed_streams=3; s.total.failed_steps=2;
  s.total.draft_ns=1234567890123ULL; s.total.proposal_ns=987654321098ULL; s.total.verify_ns=2345678901234ULL; s.total.rollback_ns=111111111111ULL; s.total.wall_ns=4567890123456ULL;
  s.max_proposed_seen=5;
  for(uint32_t i=0;i<5;++i){s.total.proposed_by_pos[i]=1000+i;s.total.reached_by_pos[i]=900+i;s.total.accepted_by_pos[i]=800+i;s.total.rejection_depth_hist[i]=10+i;}
  for(uint32_t b=0;b<kBucketCount;++b){auto&c=s.buckets[b]; c.steps=1000+b;c.decode_streams=500+b;c.spec_streams=400+b;c.plain_streams=100+b;c.failed_streams=b;c.failed_steps=b;
    c.proposed=300+b;c.reached=250+b;c.accepted=200+b;c.committed=180+b;c.verify_rows=350+b;c.wasted_verify_rows=170+b;c.all_accepted=100+b;c.rejected=50+b;c.truncated=50+b;c.plain=100+b;c.cancelled=b;
    c.draft_ns=1000000+b*100;c.proposal_ns=500000+b*100;c.verify_ns=2000000+b*100;c.rollback_ns=3000000+b*100;c.wall_ns=4000000+b*100;}
  s.delivery={55555,2,1,0,55555,3}; s.callback_ns=987654321000ULL;
  s.slot_gen_overflow=12;
  s.work_buf.ensure();
  s.work_buf.clear(); s.write_aggregate_summary_form(s.work_buf,77,12345,"periodic",true,false,4,false,false);
  std::string full(s.work_buf.data,s.work_buf.size);
  s.work_buf.clear(); s.write_aggregate_summary_form(s.work_buf,77,12345,"periodic",true,false,4,true,false);
  std::string comp(s.work_buf.data,s.work_buf.size);
  s.work_buf.clear(); s.write_aggregate_summary_form(s.work_buf,77,12345,"periodic",true,false,4,true,true);
  std::string trim(s.work_buf.data,s.work_buf.size);
  auto wr=[](const char*p,const std::string&v){FILE*f=fopen(p,"wb");fwrite(v.data(),1,v.size(),f);fclose(f);};
  wr("/tmp/halomesh/f15_form_full.jsonl",full); wr("/tmp/halomesh/f15_form_compact.jsonl",comp); wr("/tmp/halomesh/f15_form_trim.jsonl",trim);
  std::printf("FORM full=%zu compact=%zu trim=%zu\n",full.size(),comp.size(),trim.size());
  // max SpecState no-summary output through real emit_json
  SpecState m; m.total.steps=~0ull;m.total.proposed=~0ull;m.total.verify_rows=~0ull;m.total.committed=~0ull;m.total.wall_ns=~0ull;
  m.max_proposed_seen=kMaxK; for(uint32_t i=0;i<kMaxK;++i){m.total.proposed_by_pos[i]=~0ull;m.total.reached_by_pos[i]=~0ull;m.total.accepted_by_pos[i]=~0ull;}
  for(uint32_t b=0;b<kBucketCount;++b){auto&c=m.buckets[b];c.steps=~0ull;c.proposed=~0ull;c.verify_rows=~0ull;c.committed=~0ull;c.wall_ns=~0ull;c.draft_ns=~0ull;c.verify_ns=~0ull;}
  m.delivery={~0ull,~0ull,~0ull,~0ull,~0ull,~0ull}; m.callback_ns=~0ull; m.slot_gen_count=64;
  for(int i=0;i<64;++i){m.slot_gens[i].slot=i;m.slot_gens[i].alloc_gen=100+i;m.slot_gens[i].steps=~0ull;m.slot_gens[i].proposed=~0ull;}
  m.work_buf.ensure();
  FILE*f=fopen("/tmp/halomesh/f15_max_nosummary.jsonl","wb");
  bool ok=m.emit_json(f,99,EmitReason::Drain); fclose(f);
  DiagnosticSnapshot ds; // no diag channel; read split directly
  std::printf("MAX emit_ok=%d split(agg=%llu summary_missing=%llu end_written=%llu end_missing=%llu)\n",(int)ok,
    (unsigned long long)m.split.aggregates,(unsigned long long)m.split.summary_missing,(unsigned long long)m.split.end_written,(unsigned long long)m.split.end_missing);
}
