#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>
#include "halomesh_engine.h"
#include "halomesh_transport.h"

namespace hmrt {
constexpr int kHidden = 5120;
constexpr int kVocab = 129280;
constexpr uint32_t kDspine2Block = 8;
constexpr uint32_t kDspine2Slots = 16;
constexpr uint32_t kDspine2Pass1TopK = 1024;
constexpr uint32_t kDspine2HybridMaxRows = 16;
constexpr size_t kDspine2MaxScores = size_t(kDspine2Slots) * kDspine2Pass1TopK;
constexpr size_t kRdmaMaxPayload = size_t(4096) * kHidden * sizeof(float);

struct Barrier3 {
    std::mutex m; std::condition_variable cv; int arrived=0; uint64_t gen=0;
    void wait(int n=3){
        std::unique_lock<std::mutex> l(m); auto g=gen;
        if(++arrived==n){ arrived=0; ++gen; cv.notify_all(); }
        else cv.wait(l,[&]{return gen!=g;});
    }
};

struct SampleParams { float temperature=1.0f, top_p=1.0f; uint32_t top_k=0; uint64_t seed=0; uint32_t max_tokens=0, eos_token_id=1, flags=0; };
struct SeqState {
    struct SparseQRow { uint32_t count=0; uint32_t ids[kDspine2Pass1TopK]{}; double probs[kDspine2Pass1TopK]{}; };
    SampleParams sp;
    uint64_t seq_id=1;
    uint32_t emitted=0;
    uint32_t pending_draft_count=0;
    uint32_t pending_drafts[64]{};
    bool pending_q_deterministic=false;
    std::vector<SparseQRow> pending_q_sparse;
};

struct World {
    Barrier3 bar;
    uint8_t mailbox[3][HM_RDMA_INLINE_MAX_BYTES]{};
    uint32_t length[3]{};
    uint32_t last_lens[64]{}; int nlen=0;
    std::atomic<long> votes{0}, gathers{0}, retire{0};
    std::atomic<long> gather_wire{0}, gather_total_max{0}, gather_bytes_rank[3]{};
    bool fail_exchange[3]{};
    bool fail_gather[3]{};
    bool fail_retire[3]{};
    bool bad_length[3]{}; // mutate outgoing length/bytes
    int bad_tag[3]{};
    int bad_status[3]{};
    uint32_t peer_force_mask=UINT32_MAX;
    // gather validation accumulators
    bool gather_bad=false;
    const void *gather_src[3]{};
    const float *dense_src[3]{};
    void reset_counters(){ votes=0; gathers=0; retire=0; gather_wire=0; gather_total_max=0; nlen=0;
        for(auto&x:gather_bytes_rank)x=0;
        for(int r=0;r<3;++r){fail_exchange[r]=fail_gather[r]=fail_retire[r]=false; bad_length[r]=0; bad_tag[r]=0; bad_status[r]=0;}
        gather_bad=false; std::memset(mailbox,0,sizeof(mailbox)); }
};
inline World &W(){ static World w; return w; }

#include "dspine2_greedy_tail.hpp"
struct Engine {
    struct Cfg { uint32_t rank=0; } cfg;
    struct Fabric {
        hm_rdma_engine_t *rdma = reinterpret_cast<hm_rdma_engine_t*>(0x1);
        bool connected = true;
        int peer_link[3] = {0,0,0};
    } fabric;
    bool rdma_zero_copy = true;
    void *pipe = nullptr;
    struct { uint32_t head_off=0, head_rows=0; } w;
    float *dspine2_step_scores_pin = nullptr;
    Dspine2GreedyHeadView dspine2_greedy_head;
    std::vector<double> p_probs_buf;
    // test-local staging
    void *fabric_tag = nullptr;
    int id = 0;
};

inline void set_links(Engine &e, uint32_t me){
    // real fabric: peer_link[peer_id] = local link index
    for(uint32_t r=0;r<3;++r) e.fabric.peer_link[r] = (r < me) ? int(r) : int(r - 1);
    e.fabric.peer_link[me] = 0;
}

inline hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex, uint64_t){
    auto &w = W(); const uint32_t me = e.cfg.rank;
    if(!e.fabric.rdma || !e.fabric.connected) return HM_ENGINE_E_RDMA;
    if(ex.length == 0 || ex.length > HM_RDMA_INLINE_MAX_BYTES) return HM_ENGINE_E_INVALID;
    if(w.fail_exchange[me]) { w.bar.wait(); w.bar.wait(); return HM_ENGINE_E_RDMA; }
    uint32_t send_len = ex.length;
    if(w.bad_length[me]) send_len = ex.length > 4 ? ex.length - 4 : 1;
    // persistent mailbox: shorter send leaves stale tail like transport inline_rx
    std::memcpy(w.mailbox[me], ex.local, std::min<uint32_t>(send_len, HM_RDMA_INLINE_MAX_BYTES));
    if(w.bad_tag[me] && send_len >= 4) w.mailbox[me][3] ^= 0xffu;
    if(w.bad_status[me] && send_len >= 8){ uint32_t v=HM_ENGINE_E_HIP; std::memcpy(w.mailbox[me]+4,&v,4); }
    w.length[me] = send_len;
    w.bar.wait();
    const uint32_t seen_len = ex.length;
    if(me == 0){ // record one logical exchange length (all peers equal for valid paths)
        if(w.nlen < 64) w.last_lens[w.nlen++] = seen_len;
    }
    w.votes.fetch_add(1, std::memory_order_relaxed);
    for(uint32_t r=0; r<3; ++r) if(r != me){
        int link = e.fabric.peer_link[r];
        if(link < 0 || link >= HM_RDMA_LINKS) { w.bar.wait(); return HM_ENGINE_E_PROTOCOL; }
        std::memcpy(ex.peer[link], w.mailbox[r], seen_len);
        if(w.peer_force_mask != UINT32_MAX && seen_len == 76)
            std::memcpy(ex.peer[link] + 4, &w.peer_force_mask, 4);
    }
    w.bar.wait();
    return HM_ENGINE_OK;
}

inline hm_engine_status_t dspine2_greedy_gather_bytes(Engine &e,
        const size_t offsets[3], const size_t bytes[3], const void *local_src, void *full_dst){
    auto &w = W(); const uint32_t me = e.cfg.rank;
    if(!e.fabric.rdma || !e.fabric.connected) return HM_ENGINE_E_RDMA;
    w.retire.fetch_add(1, std::memory_order_relaxed);
    if(w.fail_retire[me]) return HM_ENGINE_E_HIP;
    // validate exact transport capacity/offset/overlap rules (rdma_fabric.cpp:4662-4730)
    uint64_t total = 0, ends[3]{};
    bool bad = false;
    for(uint32_t r=0;r<3;++r){
        if(bytes[r] > kRdmaMaxPayload || offsets[r] > kRdmaMaxPayload ||
           offsets[r] + bytes[r] > kRdmaMaxPayload || (bytes[r] % sizeof(float))) bad = true;
        ends[r] = offsets[r] + bytes[r]; total += bytes[r];
    }
    for(uint32_t a=0;a<3;++a) for(uint32_t b=a+1;b<3;++b)
        if(bytes[a] && bytes[b] && offsets[a] < ends[b] && offsets[b] < ends[a]) bad = true;
    if(total > kRdmaMaxPayload) bad = true;
    if(bytes[me] && !local_src) bad = true;
    if(!full_dst) bad = true;
    if(bad) { w.gather_bad = true; return HM_ENGINE_E_PROTOCOL; }
    if(w.fail_gather[me]) { w.bar.wait(); w.bar.wait(); return HM_ENGINE_E_RDMA; }
    // all ranks must agree on plan
    w.gather_total_max.store(std::max<long>(w.gather_total_max.load(), (long)total));
    w.gather_bytes_rank[me].store((long)bytes[me]);
    w.gather_wire.fetch_add(2 * (long)bytes[me], std::memory_order_relaxed);
    w.gathers.fetch_add(1, std::memory_order_relaxed);
    w.gather_src[me] = local_src;
    w.bar.wait();
    for(uint32_t r=0;r<3;++r) if(bytes[r]) {
        // peers hold their own local_src pointing into their own full vector, equal slice
        const void *src = nullptr;
        if(r == me) src = local_src;
        else { // other ranks fill their full_dst directly; we share via static side table below
            src = w.gather_src[r];
        }
        if(!src){ w.gather_bad = true; break; }
        std::memcpy(static_cast<uint8_t*>(full_dst) + offsets[r], src, bytes[r]);
    }
    w.bar.wait();
    return HM_ENGINE_OK;
}
} // namespace hmrt

#include "dspine2_greedy_tail_engine.hpp"
