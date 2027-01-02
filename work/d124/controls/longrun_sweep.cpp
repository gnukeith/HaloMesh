#include "spec_telemetry.hpp"
#include <cstdio>
using namespace hmrt::spec_telem;
int main(){
  unsigned long long ev=1;
  for(int exp=0;exp<=16;++exp){
    unsigned long long v=ev+123; if(v<1000) v=1000+exp;
    SpecState s;
    s.total.steps=v; s.total.decode_steps=v; s.total.decode_streams=v; s.total.spec_streams=v; s.total.plain_streams=v;
    s.total.proposed=v; s.total.reached=v; s.total.accepted=v; s.total.committed=v; s.total.verify_rows=v;
    s.total.wasted_verify_rows=v; s.total.all_accepted=v; s.total.rejected=v; s.total.truncated=v; s.total.plain=v;
    s.total.cancelled=v; s.total.failed_streams=v; s.total.failed_steps=v;
    unsigned long long ns=v*1000ull;
    s.total.draft_ns=ns; s.total.proposal_ns=ns; s.total.verify_ns=ns; s.total.rollback_ns=ns; s.total.wall_ns=ns;
    s.max_proposed_seen=8;
    for(uint32_t p=0;p<8;++p){s.total.proposed_by_pos[p]=v;s.total.reached_by_pos[p]=v;s.total.accepted_by_pos[p]=v;s.total.rejection_depth_hist[p]=v;}
    for(uint32_t b=0;b<kBucketCount;++b){auto&c=s.buckets[b]; c.steps=v;c.decode_streams=v;c.spec_streams=v;c.plain_streams=v;c.failed_streams=v;c.failed_steps=v;c.proposed=v;c.reached=v;c.accepted=v;c.committed=v;c.verify_rows=v;c.wasted_verify_rows=v;c.all_accepted=v;c.rejected=v;c.truncated=v;c.plain=v;c.cancelled=v;c.draft_ns=ns;c.proposal_ns=ns;c.verify_ns=ns;c.rollback_ns=ns;c.wall_ns=ns;}
    s.delivery={v,v/10,v/100,v/1000,v,v/10};
    s.callback_ns=ns;
    s.work_buf.ensure();
    auto sz=[&](bool comp,bool trim){s.work_buf.clear();s.write_aggregate_summary_form(s.work_buf,1,1,"periodic",true,false,0,comp,trim);return s.work_buf.size;};
    size_t f=sz(false,false), c=sz(true,false), t=sz(true,true);
    s.work_buf.clear(); bool ok=s.write_aggregate_summary(s.work_buf,1,1,"periodic",true,false,0);
    bool fullpick=(ok && s.work_buf.size==f), compactpick=(ok && s.work_buf.size==c), trimpick=(ok && s.work_buf.size==t);
    std::printf("v~1e%-2d full=%zu compact=%zu trim=%zu ok=%d pick=%s\n",exp,f,c,t,(int)ok,fullpick?"full":compactpick?"compact":trimpick?"trim":"NONE");
    ev*=10;
  }
}
