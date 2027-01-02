#include "spec_telemetry.hpp"
#include "step_profile.hpp"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <mutex>
#include <chrono>

using namespace hmrt::spec_telem;
static int checks=0, fails=0;
#define CK(x) do{++checks; if(!(x)){++fails; std::printf("FAIL line %d: %s\n",__LINE__,#x);} }while(0)

static int g_mode=0; // 0 real; 1 EINTR then real; 2 EINTR twice; 3 EAGAIN; 4 partial; 5 EIO; 6 allow N then EAGAIN
static int g_calls=0; static long g_allow=0;
extern "C" ssize_t __real_send(int fd,const void*buf,size_t n,int flags);
extern "C" ssize_t __wrap_send(int fd,const void*buf,size_t n,int flags){
    ++g_calls;
    if(g_mode==1 && g_calls==1){ errno=EINTR; return -1; }
    if(g_mode==2){ errno=EINTR; return -1; }
    if(g_mode==3){ errno=EAGAIN; return -1; }
    if(g_mode==4){ if(n>1) n-=1; return __real_send(fd,buf,n,flags); }
    if(g_mode==5){ errno=EIO; return -1; }
    if(g_mode==6){ if(g_allow<=0){ errno=EAGAIN; return -1; } --g_allow; }
    return __real_send(fd,buf,n,flags);
}

static void pairp(int p[2], int sndbuf=4096){
    CK(::socketpair(AF_UNIX, SOCK_SEQPACKET|SOCK_NONBLOCK|SOCK_CLOEXEC,0,p)==0);
    if(sndbuf) (void)::setsockopt(p[1],SOL_SOCKET,SO_SNDBUF,&sndbuf,sizeof(sndbuf));
}
static std::string drain(int fd){
    std::string s; char b[70000];
    for(;;){ ssize_t n=::recv(fd,b,sizeof(b),0); if(n>0){s.append(b,(size_t)n); continue;} if(n<0&&errno==EINTR) continue; break; }
    return s;
}
static std::vector<std::string> lines(const std::string& s){
    std::vector<std::string> v; size_t p=0; while(p<s.size()){ size_t e=s.find('\n',p); if(e==std::string::npos){v.push_back(s.substr(p));break;} v.push_back(s.substr(p,e-p+1)); p=e+1; } return v;
}
static std::string read_all(FILE*fp){
    std::fflush(fp); std::fseek(fp,0,SEEK_END); long n=std::ftell(fp); std::fseek(fp,0,SEEK_SET);
    std::string s((size_t)(n>0?n:0),'\0'); if(n>0){size_t got=std::fread(s.data(),1,s.size(),fp); s.resize(got);} return s;
}
static std::string cap_step(SpecTelemetry&t,uint64_t eng,int st,uint64_t end){
    FILE*fp=std::tmpfile(); CK(fp); (void)t.finalize_step(fp,eng,st,end); std::string s=read_all(fp); std::fclose(fp); return s;
}
static std::string cap_agg(SpecTelemetry&t,uint64_t eng,bool&ok){
    FILE*fp=std::tmpfile(); CK(fp); ok=t.emit_json(fp,eng,EmitReason::Drain); std::string s=read_all(fp); std::fclose(fp); return s;
}
static bool has(const std::string&s,const char*k){return s.find(k)!=std::string::npos;}

static void test_retry_denial(){
    {
        int p[2]; pairp(p); SpecTelemetry t; CK(t.configure(true,1));
        CK(t.start_output_fd(p[1]));
        g_mode=1; g_calls=0;
        const char*f="{\"a\":1}\n";
        CK(t.emit_raw_frame(f,8));
        auto h=t.output_health(); CK(h.records_attempted==1&&h.records_written==1&&h.frames_dropped==0&&h.write_failures==0);
        CK(h.bytes_attempted==8&&h.bytes_written==8&&h.bytes_dropped==0&&h.loss_consistent());
        CK(g_calls==2);
        CK(drain(p[0]).size()==8);
        g_mode=0; t.stop_output(); ::close(p[0]);
    }
    {
        int p[2]; pairp(p); SpecTelemetry t; CK(t.configure(true,2));
        CK(t.start_output_fd(p[1]));
        g_mode=2; g_calls=0; const char*f="{\"a\":2}\n";
        CK(!t.emit_raw_frame(f,8));
        auto h=t.output_health(); CK(h.records_attempted==1&&h.records_written==0&&h.frames_dropped==1&&h.write_failures==0);
        CK(h.bytes_attempted==8&&h.bytes_written==0&&h.bytes_dropped==8&&h.loss_consistent());
        CK(g_calls==2);
        g_mode=0; t.stop_output(); ::close(p[0]);
    }
    {
        int p[2]; pairp(p); SpecTelemetry t; CK(t.configure(true,3));
        CK(t.start_output_fd(p[1]));
        g_mode=3; g_calls=0; const char*f="{\"a\":3}\n";
        CK(!t.emit_raw_frame(f,8));
        auto h=t.output_health(); CK(h.records_attempted==1&&h.frames_dropped==1&&h.write_failures==0&&h.loss_consistent()&&!h.failed);
        CK(g_calls==1);
        g_mode=0; CK(t.emit_raw_frame(f,8));
        h=t.output_health(); CK(h.records_attempted==2&&h.records_written==1&&h.frames_dropped==1&&h.loss_consistent());
        CK(drain(p[0]).size()==8);
        t.stop_output(); ::close(p[0]);
    }
    {
        int p[2]; pairp(p); SpecTelemetry t; CK(t.configure(true,4));
        CK(t.start_output_fd(p[1]));
        g_mode=4; g_calls=0; const char*f="{\"a\":4}\n";
        CK(!t.emit_raw_frame(f,8));
        auto h=t.output_health(); CK(h.records_attempted==1&&h.records_written==0&&h.write_failures==1&&h.partial_messages==1&&h.frames_dropped==0);
        CK(h.bytes_attempted==8&&h.bytes_written==7&&h.bytes_dropped==1&&h.loss_consistent());
        CK(drain(p[0]).size()==7);
        g_calls=0; CK(!t.emit_raw_frame(f,8)); CK(g_calls==0);
        h=t.output_health(); CK(h.records_attempted==2&&h.write_failures==2&&h.partial_messages==1&&h.loss_consistent());
        g_mode=0; t.stop_output(); ::close(p[0]);
    }
    {
        int p[2]; pairp(p); SpecTelemetry t; CK(t.configure(true,5));
        CK(t.start_output_fd(p[1]));
        g_mode=5; g_calls=0; const char*f="{\"a\":5}\n";
        CK(!t.emit_raw_frame(f,8)); CK(g_calls==1);
        auto h=t.output_health(); CK(h.write_failures==1&&h.frames_dropped==0&&h.failed&&h.error_errno==EIO&&h.loss_consistent());
        g_mode=0; t.stop_output(); ::close(p[0]);
    }
}

static void test_callback_plain_and_prefill(){
    {
        SpecTelemetry t; CK(t.configure(true,0xA11));
        t.begin_step_at(1000);
        t.begin_plan(1);
        CK(t.add_stream(0,0,1,true,DraftSource::None,1));
        TokenDelivery d; d.accepted=1;
        CK(t.complete_plain(0,1,false,1,&d));
        std::string line=cap_step(t,1,0,2'000'000);
        CK(has(line,"\"callback_ms\":0.000000"));
        CK(has(line,"\"delivered_accepted\":1"));
        CK(has(line,"\"streams\":1"));
        t.begin_step_at(3'000'000);
        t.begin_plan(2);
        CK(t.add_stream(0,1,2,true,DraftSource::DSpark,2));
        t.add_phase_ns(Phase::Verify,5'000'000);
        t.exclude_phase_ns(Phase::Verify,2'000'000);
        VerifyObservation o{}; o.accepted=1;o.reached=1;o.committed=2;o.verify_rows=2;o.outcome=StreamOutcome::AllAccepted;o.stop=StopReason::None;
        CK(t.complete_stream(0,o,false,2,&d));
        line=cap_step(t,2,0,4'000'000);
        CK(has(line,"\"callback_ms\":2.000000"));
        CK(has(line,"\"verify_ms\":3.000000"));
    }
    {
        SpecTelemetry t; CK(t.configure(true,0xB22));
        t.begin_step_at(1000);
        t.begin_plan(1);
        std::string line=cap_step(t,1,17,2'000'000);
        CK(has(line,"\"ok\":false"));
        CK(has(line,"\"delivery\":{\"accepted\":0,\"refused\":0,\"suppressed\":0,\"unattempted\":0,\"streams\":0,\"incomplete_streams\":0,\"ok\":true}"));
    }
    // Mixed workload: prefill slot emits+refuses (omitted), decode slot emits+suppressed (counted).
    {
        SpecTelemetry t; CK(t.configure(true,0xB23));
        t.begin_step_at(1000); t.begin_plan(2);
        // runtime add_stream skips prefill kind=1 entirely
        CK(t.add_stream(1,0,1,true,DraftSource::None,9));
        VerifyObservation o{}; o.committed=1;o.verify_rows=1;o.outcome=StreamOutcome::Plain;o.stop=StopReason::None;
        TokenDelivery d; d.suppressed=1; // sink latch from prefill refusal suppresses decode callback
        CK(t.complete_stream(1,o,false,9,&d));
        std::string line=cap_step(t,1,17,2'000'000);
        // Real callbacks: refused=1 (prefill), suppressed=1 (decode), streams=2.
        // Published: refused=0, streams=1 -> prefill denial lost from denominator/counters.
        CK(has(line,"\"delivery\":{\"accepted\":0,\"refused\":0,\"suppressed\":1,\"unattempted\":0,\"streams\":1,\"incomplete_streams\":1,\"ok\":false}"));
    }

}

static void test_delivery_denominator(){
    SpecTelemetry t; CK(t.configure(true,0xC33));
    t.begin_step_at(0); t.begin_plan(2);
    CK(t.add_stream(0,2,3,true,DraftSource::DSpark,7));
    VerifyObservation o{}; o.reached=1;o.accepted=1;o.committed=2;o.verify_rows=3;o.outcome=StreamOutcome::Rejected;o.reject_depth=1;o.stop=StopReason::None;
    TokenDelivery d1; d1.accepted=1; d1.refused=1; d1.suppressed=1;
    CK(t.complete_stream(0,o,true,7,&d1));
    CK(t.add_stream(0,0,1,true,DraftSource::None,7));
    TokenDelivery d2; d2.accepted=1;
    CK(t.complete_plain(0,1,false,7,&d2));
    (void)cap_step(t,1,0,1000);
    t.begin_step_at(1000); t.begin_plan(1);
    CK(t.add_stream(0,0,1,true,DraftSource::None,7));
    TokenDelivery d3; d3.accepted=1;
    CK(t.complete_plain(0,1,false,7,&d3));
    std::string s1=cap_step(t,2,0,2000);
    CK(has(s1,"\"event\":\"step\""));
    // first step summary? we only capture second here; check second has streams=1
    CK(has(s1,"\"delivered_accepted\":1"));
    // now aggregate over both steps

    bool ok=false; std::string agg=cap_agg(t,2,ok); CK(ok);
    auto ls=lines(agg); // split likely; look at first summary and slot/gen details
    std::string all=agg;
    std::printf("DENOM step streams=1:%d agg_frames=%zu\n",(int)has(s1,"\"streams\":1"),ls.size());
    size_t gp=all.find("\"generations\":[");
    CK(gp!=std::string::npos);
    std::string gs=all.substr(gp, 420);
    std::printf("DENOM gen-row: %s\n", gs.c_str());
    CK(has(gs,"\"delivered_accepted\":3")&&!has(gs,"delivered_streams")&&!has(gs,"incomplete_streams"));
    CK(has(all,"\"alloc_gen\":7"));
    size_t p=all.find("\"alloc_gen\":7");
    CK(p!=std::string::npos);
    size_t q=all.find("\"delivered_accepted\":3",p);
    CK(q!=std::string::npos && q-p<800);
    std::string wrap=all.substr(p, 900);
    CK(!has(wrap,"delivered_streams")&&!has(wrap,"delivery_streams")&&!has(wrap,"streams\":3"));
}

static void test_longrun_summary(){
    SpecState s;
    s.total.steps=~0ull; s.total.decode_steps=~0ull; s.total.decode_streams=~0ull; s.total.spec_streams=~0ull; s.total.plain_streams=~0ull;
    s.total.proposed=~0ull; s.total.reached=~0ull; s.total.accepted=~0ull; s.total.committed=~0ull; s.total.verify_rows=~0ull;
    s.total.wasted_verify_rows=~0ull; s.total.all_accepted=~0ull; s.total.rejected=~0ull; s.total.truncated=~0ull; s.total.plain=~0ull;
    s.total.cancelled=~0ull; s.total.failed_streams=~0ull; s.total.failed_steps=~0ull;
    s.total.draft_ns=~0ull-1; s.total.proposal_ns=~0ull-1; s.total.verify_ns=~0ull-1; s.total.rollback_ns=~0ull-1; s.total.wall_ns=~0ull-1;
    s.max_proposed_seen=kMaxK;
    for(uint32_t i=0;i<kMaxK;++i){ s.total.proposed_by_pos[i]=~0ull; s.total.reached_by_pos[i]=~0ull; s.total.accepted_by_pos[i]=~0ull; s.total.rejection_depth_hist[i]=~0ull; }
    s.total.pos_overflow_proposed=~0ull; s.total.pos_overflow_reached=~0ull; s.total.pos_overflow_accepted=~0ull; s.total.rejection_depth_overflow=~0ull;
    auto maxcounts=[](Counts&c){ c.steps=~0ull;c.decode_steps=~0ull;c.decode_streams=~0ull;c.spec_streams=~0ull;c.plain_streams=~0ull;
        c.proposed=~0ull;c.reached=~0ull;c.accepted=~0ull;c.committed=~0ull;c.verify_rows=~0ull;c.wasted_verify_rows=~0ull;
        c.all_accepted=~0ull;c.rejected=~0ull;c.truncated=~0ull;c.plain=~0ull;c.cancelled=~0ull;c.failed_streams=~0ull;c.failed_steps=~0ull;
        c.draft_ns=~0ull-1;c.proposal_ns=~0ull-1;c.verify_ns=~0ull-1;c.rollback_ns=~0ull-1;c.wall_ns=~0ull-1; };
    for(uint32_t b=0;b<kBucketCount;++b) maxcounts(s.buckets[b]);
    s.slot_gen_overflow=~0ull;
    s.invalid={~0ull,~0ull,~0ull,~0ull,~0ull,~0ull,~0ull,~0ull,~0ull};
    s.unverified={~0ull,~0ull,~0ull,~0ull,~0ull,~0ull,~0ull,~0ull,~0ull};
    s.split={~0ull,~0ull,~0ull,~0ull};
    s.delivery={~0ull,~0ull,~0ull,~0ull,~0ull,~0ull};
    s.callback_ns=~0ull-1;
    s.work_buf.ensure();
    s.work_buf.clear();
    bool summary_ok=s.write_aggregate_summary(s.work_buf, 123, 456, "drain", true, true, 3);
    std::printf("LONGRUN summary_ok=%d size=%zu overflow=%d\n",(int)summary_ok,s.work_buf.size,(int)s.work_buf.overflow);
    if(summary_ok){
        CK(s.work_buf.size<=4096);
        std::string x(s.work_buf.data,s.work_buf.size);
        CK(has(x,"\"event\":\"drain\""));
        if(has(x,"\"delivery\":{\"a\":")){
            CK(has(x,"\"delivery\":{\"a\":18446744073709551615,\"r\":18446744073709551615,\"s\":18446744073709551615,\"u\":18446744073709551615,\"n\":18446744073709551615,\"i\":18446744073709551615,\"ok\":false}"));
            CK(has(x,"\"cb\":"));
            CK(has(x,"\"phase_scope\":\"batch_nonadd;no_cb\""));
        } else {
            CK(has(x,"\"delivery\":{\"accepted\":"));
            CK(has(x,"\"callback_ms\":"));
        }
        CK(has(x,"\"proposed\":18446744073709551615"));
        CK(has(x,"\"wall_ms\":")&&!has(x,"\"wall_ms\":18446744073709551616"));
    }
    s.work_buf.clear();
    s.write_aggregate_full(s.work_buf,123,456,"drain",true,true);
    std::printf("LONGRUN full_size=%zu overflow=%d\n", s.work_buf.size,(int)s.work_buf.overflow);
    s.work_buf.clear();
    s.write_aggregate_end(s.work_buf,123,3,3,0,true);
    std::printf("LONGRUN end_size=%zu fits=%d\n",s.work_buf.size,(int)fits_split_frame(s.work_buf));
    CK(fits_split_frame(s.work_buf));
    s.slot_gen_count=1; s.slot_gens[0]=SlotGenStats{}; s.slot_gens[0].slot=255; s.slot_gens[0].alloc_gen=~0ull;
    SlotStats&x=s.slot_gens[0]; x.steps=~0ull;x.spec_streams=~0ull;x.plain_streams=~0ull;x.proposed=~0ull;x.reached=~0ull;x.accepted=~0ull;x.committed=~0ull;x.verify_rows=~0ull;x.wasted_verify_rows=~0ull;x.all_accepted=~0ull;x.rejected=~0ull;x.truncated=~0ull;x.plain=~0ull;x.cancelled=~0ull;x.failed_streams=~0ull;
    s.gen_unverified[0]={~0ull,~0ull,~0ull,~0ull,~0ull};
    s.gen_delivery[0]={~0ull,~0ull,~0ull,~0ull,~0ull,~0ull};
    s.work_buf.clear(); s.write_gen_detail(s.work_buf,123,0,1,0);
    std::printf("LONGRUN gen_detail_size=%zu fits=%d\n",s.work_buf.size,(int)fits_split_frame(s.work_buf));
    CK(fits_split_frame(s.work_buf));
    // find longest slot detail too
    s.work_buf.clear(); s.write_slot_detail(s.work_buf,123,0,1,255);
    std::printf("LONGRUN slot_detail_size=%zu fits=%d\n",s.work_buf.size,(int)fits_split_frame(s.work_buf));
    CK(fits_split_frame(s.work_buf));
    // moderate long-run: 16-digit counters/times; find full summary size and compact/trim sizes
    SpecState m;
    m.total.steps=1000000000000000ULL; m.total.decode_steps=1000000000000000ULL; m.total.decode_streams=1000000000000009ULL; m.total.spec_streams=1000000000000010ULL;
    m.total.plain_streams=1000000000000011ULL; m.total.proposed=1000000000000012ULL; m.total.reached=1000000000000013ULL; m.total.accepted=1000000000000014ULL;
    m.total.committed=1000000000000015ULL; m.total.verify_rows=1000000000000016ULL; m.total.wasted_verify_rows=1000000000000017ULL; m.total.all_accepted=1000000000000018ULL;
    m.total.rejected=1000000000000019ULL; m.total.truncated=1000000000000020ULL; m.total.plain=1000000000000021ULL; m.total.cancelled=1000000000000022ULL;
    m.total.failed_streams=1000000000000023ULL; m.total.failed_steps=1000000000000024ULL;
    m.total.draft_ns=1234567890123456ULL; m.total.proposal_ns=1234567890123457ULL; m.total.verify_ns=9876543210987654ULL; m.total.rollback_ns=1234567890123458ULL; m.total.wall_ns=1234567890123456789ULL;
    m.max_proposed_seen=kMaxK;
    for(uint32_t b=0;b<kBucketCount;++b){ auto&c=m.buckets[b]; c.steps=1000000000000000ULL;c.decode_streams=1000000000000009ULL;c.spec_streams=1000000000000010ULL;c.plain_streams=1000000000000011ULL;c.failed_streams=1000000000000023ULL;c.failed_steps=1000000000000024ULL;c.proposed=1000000000000012ULL;c.reached=1000000000000013ULL;c.accepted=1000000000000014ULL;c.committed=1000000000000015ULL;c.verify_rows=1000000000000016ULL;c.wasted_verify_rows=1000000000000017ULL;c.all_accepted=1000000000000018ULL;c.rejected=1000000000000019ULL;c.truncated=1000000000000020ULL;c.plain=1000000000000021ULL;c.cancelled=1000000000000022ULL;c.draft_ns=1234567890123456ULL;c.proposal_ns=1234567890123457ULL;c.verify_ns=9876543210987654ULL;c.rollback_ns=1234567890123458ULL;c.wall_ns=1234567890123456789ULL; }
    m.delivery={1000000000000015ULL,0,0,0,1000000000000009ULL,0};
    m.callback_ns=1234567890123456789ULL;
    m.slot_gen_overflow=1000000000000001ULL;
    m.work_buf.ensure(); m.work_buf.clear();
    m.write_aggregate_summary_form(m.work_buf,1,1,"periodic",true,false,0,false,false);
    size_t fullsz=m.work_buf.size; bool fullok=fits_split_frame(m.work_buf);
    m.work_buf.clear(); m.write_aggregate_summary_form(m.work_buf,1,1,"periodic",true,false,0,true,false);
    size_t csz=m.work_buf.size; bool cok=fits_split_frame(m.work_buf);
    m.work_buf.clear(); m.write_aggregate_summary_form(m.work_buf,1,1,"periodic",true,false,0,true,true);
    size_t tsz=m.work_buf.size; bool tok=fits_split_frame(m.work_buf);
    std::printf("MID full=%zu(%d) compact=%zu(%d) trim=%zu(%d)\n",fullsz,(int)fullok,csz,(int)cok,tsz,(int)tok);
}

static void setup_split(SpecTelemetry&x,uint64_t id){
    CK(x.configure(true,id));
    for(uint32_t i=0;i<kMaxSlotGens+1;++i){ x.begin_step_at(1000ull+i*1000); x.begin_plan(1); CK(x.add_stream(0,0,1,true,DraftSource::None,i+1)); CK(x.complete_plain(0,1,false,i+1)); (void)x.finalize_step(nullptr,i+1,0,1500ull+i*1000); }
}
static void test_terminal_end_drop(){
    SpecTelemetry probe; setup_split(probe,0xE01);
    FILE*fp=std::tmpfile(); CK(fp); CK(probe.emit_drain(fp,kMaxSlotGens+2,true));
    std::string full=read_all(fp); std::fclose(fp);
    auto fl=lines(full); size_t frames=fl.size(); CK(frames>2);
    SpecTelemetry t; setup_split(t,0xE02);
    int p[2]; pairp(p,1048576); CK(t.start_output_fd(p[1]));
    std::atomic<bool> stop{false}; std::string got; std::mutex mu;
    std::thread rd([&]{ char b[70000]; for(;;){ ssize_t n=::recv(p[0],b,sizeof(b),MSG_DONTWAIT); if(n>0){std::lock_guard<std::mutex> l(mu); got.append(b,(size_t)n); continue;} if(n<0&&errno==EINTR) continue; if(stop.load()){ if(n<0&&(errno==EAGAIN||errno==EWOULDBLOCK)) break; } else { std::this_thread::yield(); continue; } } });
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    g_mode=6; g_allow=(long)frames-1;
    bool drained=t.emit_drain_queued(kMaxSlotGens+2,true);
    g_mode=0;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    stop.store(true); rd.join();
    got += drain(p[0]);
    auto gl=lines(got);
    CK(!drained);
    CK(gl.size()==frames-1);
    CK(has(gl.front(),"\"aggregate_overflow\":1"));
    CK(!has(got,"\"event\":\"aggregate_end\""));
    CK(t.split_census().end_missing==1 && t.split_census().end_written==0);
    auto h=t.output_health(); CK(h.records_attempted==frames && h.records_written==frames-1 && h.frames_dropped==1 && h.loss_consistent());
    t.stop_output();
    DiagnosticSnapshot ds; CK(t.final_diagnostics(ds));
    CK(ds.split_end_missing==1 && !ds.drain_ok && ds.split_aggregates==1);
    const char*outpath="/tmp/halomesh/f15_missing_end.jsonl";
    FILE*out=std::fopen(outpath,"wb"); CK(out); std::fwrite(got.data(),1,got.size(),out); std::fclose(out);
    std::printf("TERMINAL_END_DROP frames=%zu delivered=%zu end_missing=1 path=%s\n",frames,gl.size(),outpath);
    ::close(p[0]);
}

static void test_longrun_api(){
    SpecTelemetry t; CK(t.configure(true,0xF15F15ULL));
    const uint32_t Ss[5]={1,2,4,8,16};
    uint64_t eng=0; uint64_t start=1000;
    uint32_t drafts[8]; for(int i=0;i<8;++i) drafts[i]=100+i;
    for(int cycle=0;cycle<400000 && t.total_stats().verify_rows<12000000;++cycle){
        uint32_t S=Ss[cycle%5];
        t.begin_step_at(start);
        t.begin_plan(S*9);
        for(uint32_t i=0;i<S;++i){
            uint64_t gen=1+(i%4);
            CK(t.add_stream(i,8,9,true,DraftSource::DSpark,gen));
            uint32_t em[9]; for(int d=0;d<8;++d) em[d]=drafts[d]; em[8]=999;
            VerifyObservation o=observe_verify_decision(drafts,8,em,9,9,UINT32_MAX,0,nullptr);
            TokenDelivery d; d.accepted=1;
            CK(t.complete_stream(i,o,false,gen,&d));
        }
        t.add_phase_ns(Phase::Verify, 500000);
        start+=1000000u; ++eng;
        (void)t.finalize_step(nullptr,eng,0,start);
    }
    std::printf("LONGRUN_API verify_rows=%llu proposed=%llu steps=%llu\n",
        (unsigned long long)t.total_stats().verify_rows,(unsigned long long)t.total_stats().proposed,(unsigned long long)t.total_stats().steps);
    int p[2]; pairp(p,1048576); CK(t.start_output_fd(p[1]));
    bool drained=t.emit_drain_queued(eng,true);
    std::string out=drain(p[0]);
    auto ls=lines(out);
    std::printf("LONGRUN_API drained=%d frames=%zu summary_len=%zu compact_cb=%d full_cb=%d\n",(int)drained,ls.size(),ls.empty()?0:ls.front().size(),(int)(!ls.empty()&&has(ls.front(),"\"cb\":")),(int)(!ls.empty()&&has(ls.front(),"\"callback_ms\":")));
    const char*outp="/tmp/halomesh/f15_longrun_summary.jsonl";
    FILE*f=std::fopen(outp,"wb"); if(f){std::fwrite(out.data(),1,out.size(),f);std::fclose(f);}
    CK(drained); // summary+details+end delivered; summary switched to compact cb alias
    CK(has(out,"\"event\":\"drain\"") && ls.front().size()<=4096);
    CK(has(ls.front(),"\"cb\":") && !has(ls.front(),"\"callback_ms\":"));
    CK(has(out,"\"event\":\"aggregate_detail\""));
    CK(has(out,"\"event\":\"aggregate_end\""));
    CK(t.split_census().summary_missing==0 && t.split_census().aggregates==1 && t.split_census().end_written==1);
    DiagnosticSnapshot ds; CK(t.diagnostics(ds) && ds.drain_ok && ds.split_summary_missing==0);
    t.stop_output(); ::close(p[0]);
}

static void test_step_profile_controls(){
    using namespace hmrt::step_profile;
    struct FEv {
        struct E{double t=0; bool rec=false;};
        double t=0; std::atomic<int> recs{0};
        static bool create(void*,void**o) noexcept {*o=new E{0,false};return true;}
        static void destroy(void*,void*p) noexcept {delete (E*)p;}
        static bool record(void*c,void*p,void*) noexcept {auto*s=(FEv*)c;auto*e=(E*)p;e->t=s->t;e->rec=true;s->recs++;return true;}
        static bool sync(void*,void*) noexcept {return true;}
        static bool elapsed(void*,void*a,void*b,float*out) noexcept {auto*x=(E*)a;auto*y=(E*)b; if(!x->rec||!y->rec)return false; *out=(float)(y->t-x->t); return true;}
    };
    {
        auto now=[](void*) noexcept -> uint64_t {return 0;};
        FEv ev; EventOps ops{&ev,&FEv::create,&FEv::destroy,&FEv::record,&FEv::sync,&FEv::elapsed};
        StepProfiler p; CK(p.init(ops,now));
        {
            StepScope s(&p,hmrt::step_profile::Phase::Decode,8,(void*)1,2);
            std::thread a([&]{LaneScope l(&p); for(int i=0;i<100;++i) StageScope x(&p,Stage::MoeRouted,(void*)2);});
            std::thread b([&]{LaneScope l(&p); for(int i=0;i<100;++i) StageScope x(&p,Stage::Collectives,(void*)3);});
            a.join(); b.join();
            CK(s.finish());
        }
        auto&b=p.bucket(hmrt::step_profile::Phase::Decode,8,2);
        CK(b.host_steps==1 && b.gpu_steps==1);
        CK(p.frame_overflows()==0&&p.stack_overflows()==0);
        p.shutdown();
    }
    {
        static std::atomic<uint64_t> t{0};
        auto now=[](void*) noexcept {return t.fetch_add(1000,std::memory_order_relaxed);};
        FEv ev; EventOps ops{&ev,&FEv::create,&FEv::destroy,&FEv::record,&FEv::sync,&FEv::elapsed};
        StepProfiler p; CK(p.init(ops,now));
        {
            StepScope s(&p,hmrt::step_profile::Phase::Decode,8,(void*)1,2);
            std::atomic<int> phase{0};
            uint64_t ra=0,sa=0,rb=0,sb=0;
            auto cap=[&](int id,uint64_t&r,uint64_t&sh){
                LaneScope l(&p);
                CaptureSuppressGuard g(&p);
                p.note_graph_capture();
                for(int i=0;i<(id?3:2);++i) p.note_moe_route_api_dispatch();
                for(int i=0;i<(id?1:5);++i) p.note_moe_shared_api_dispatch();
                phase.fetch_add(1); while(phase.load()<2) std::this_thread::yield();
                r=g.route_api_dispatch(); sh=g.shared_api_dispatch();
            };
            std::thread a([&]{cap(0,ra,sa);});
            std::thread b([&]{cap(1,rb,sb);});
            a.join(); b.join();
            std::printf("CAPTURE_CONCURRENT ra=%llu sa=%llu rb=%llu sb=%llu (want 2/5 3/1)\n",
                (unsigned long long)ra,(unsigned long long)sa,(unsigned long long)rb,(unsigned long long)sb);
            {
                LaneScope l(&p);
                CaptureSuppressGuard g(&p);
                std::thread other([&]{
                    LaneScope l2(&p);
                    StageScope st(&p,Stage::AttnMla,(void*)2);
                    StageScope st2(&p,Stage::MoeRoute,(void*)2);
                });
                other.join();
            }
            CK(s.finish());
        }
        auto&b=p.bucket(hmrt::step_profile::Phase::Decode,8,2);
        std::printf("CAPTURE_CONCURRENT suppressed_frames=%llu host_steps=%llu\n",(unsigned long long)b.suppressed_frames,(unsigned long long)b.host_steps);
        p.shutdown();
    }
}

int main(){
    test_retry_denial();
    test_callback_plain_and_prefill();
    test_delivery_denominator();
    test_longrun_summary();
    test_terminal_end_drop();
    test_longrun_api();
    test_step_profile_controls();
    std::printf("controls checks=%d fails=%d\n",checks,fails);
    return fails?1:0;
}
