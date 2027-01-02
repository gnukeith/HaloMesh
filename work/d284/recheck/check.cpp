#include "runtime_internal.hpp"
#include "rdma_runtime.hpp"
#include <numeric>
#include <bit>
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include "check.inc"
#include "peek.inc"
#include "peers.inc"
static unsigned wipes[5];
extern "C" void __real_explicit_bzero(void*,size_t);
extern "C" void __wrap_explicit_bzero(void* p,size_t n) {
    __real_explicit_bzero(p,n);
    if(n==57344) ++wipes[0];
    if(n==24576) ++wipes[1];
    if(n==8192) ++wipes[2];
    if(n==384) ++wipes[3];
    ++wipes[4];
    const auto* data=static_cast<volatile unsigned char*>(p);
    for(size_t j=0;j<n;j++) CHECK(!data[j]);
}
static size_t pack_count, tail_count;
static unsigned mask_after;
namespace hmrt {
struct CpProgram::MemoryOps {};
CpProgram::~CpProgram(){std::abort();}
void EngramPrefetch::stop(){CHECK(!worker.joinable()&&!has_dma_buffers());}
using hipStream_t = void*;
constexpr int hipMemcpyDeviceToHost = 7, hipSuccess = 0;
static std::vector<uint8_t> packet;
static unsigned gathers, agreements, inject, copies, syncs;
static int hipMemcpyAsync(void* dst,const void* src,size_t len,int kind,hipStream_t){
    CHECK(src && dst && kind==hipMemcpyDeviceToHost);
    if(++copies+9==inject) return 1;
    memcpy(dst,src,len);return hipSuccess;
}
bool sync_producer(Engine&,unsigned n){CHECK(n && copies==2); ++syncs;return inject!=12;}
hm_engine_status_t allgather_equal_bytes(Engine &e,const void *local,size_t len,void *dst) {
    ++gathers;
    CHECK(packet.size()==len*3 && e.cfg.rank<3);
    CHECK(!memcmp(local,packet.data()+e.cfg.rank*len,len));
    if(inject==1) return HM_ENGINE_E_RDMA;
    memcpy(dst,packet.data(),packet.size());
    return HM_ENGINE_OK;
}
hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex, uint64_t timeout) {
    if(e.fabric.rdma){
        auto *peers=reinterpret_cast<InlinePeers*>(e.fabric.rdma);
        CHECK(peers->custom && peers->custom(peers->custom_ctx,&ex,timeout)==HM_TRANSPORT_OK);
        return HM_ENGINE_OK;
    }
    ++agreements;
    CHECK(ex.length==20||ex.length==72);
    for(auto &p:ex.peer) memcpy(p,ex.local,ex.length);
    if(inject==2) return HM_ENGINE_E_RDMA;
    if(inject==3 && ex.length==20) ex.peer[0][4]=9;
    if(inject==4 && ex.length==72) ex.peer[0][7]=255;
    return HM_ENGINE_OK;
}
#include "ngram.inc"
#include "candidate.inc"
#include "candidate_pack.inc"
namespace old {
#include "base.inc"
#define dspine2_allgather_topk v8_gather
#include "old_gather.inc"
#include "base_pack.inc"
#undef dspine2_allgather_topk
}
}
#include "tests.inc"
#include "neighboring.inc"
#include "oracle.hpp"
#include "protocol.hpp"
#include "scrub.hpp"
#include "staging.hpp"
int main(int argc,char** argv){
    if(argc==2 && !strcmp(argv[1],"staging")){staging();return 0;}
    if(argc==2 && !strcmp(argv[1],"protocol")){protocol();return 0;}
    if(argc==2 && !strcmp(argv[1],"diff")){dead_flags();differential(false);return 0;}
    if(argc==2 && !strcmp(argv[1],"scrub")){scrub();return 0;}
    if(argc==2 && !strcmp(argv[1],"negative")){differential(true);return 2;}
    test_dspine2_merge_unordered_sequence();
    test_dspine2_y20_skip_depth();
    test_dspine2_runtime_and_lossless();
    test_dspine2_early_stop_and_resolve_compact();
    puts("PASS four complete DSpine2 CPU test functions, including two new ones");
    if(argc==2){ CHECK(!strcmp(argv[1],"tests")); return 0; }
    dead_flags(); differential(false);
    protocol();
    staging();
    scrub();
}
