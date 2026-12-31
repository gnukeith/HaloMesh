#pragma once

#include "halomesh_transport.h"
#include <infiniband/verbs.h>

#include <array>
#include <atomic>
#include <thread>

namespace hm_transport {

constexpr uint32_t kCreditStride = 8;
// Gather payloads use a rank or lane as the DATA chunk. This value is neither.
constexpr uint8_t kReadyChunk = HM_RDMA_MAX_LANES;
static_assert(kReadyChunk >= HM_RDMA_WORLD_SIZE && kReadyChunk < HM_RDMA_MAX_TILES);
constexpr uint32_t kMaxRecvDepth = 256;

struct OutputSlots {
    uint64_t out_base = 0;
    uint32_t rkey_out_slot[HM_RDMA_MAX_SLOTS]{};
};

// The public V2.1 codec and caller-owned structs retain their original sizes.
// V2.4 registers a third mailbox for directed revocation confirmations.
constexpr uint32_t kBootstrapVersion = 0x00020004u;
using BootstrapFrame = std::array<uint8_t, HM_RDMA_HELLO_BYTES + 8 + 4 * HM_RDMA_MAX_SLOTS>;
struct BootstrapHello {
    hm_rdma_hello_t header{};
    OutputSlots output{};
    bool encode(BootstrapFrame &frame) const;
    bool decode(const BootstrapFrame &frame);
};

bool bootstrap_mac(const uint8_t key[HM_RDMA_KEY_BYTES], const BootstrapFrame &sender,
                   const BootstrapFrame &receiver, uint8_t mac[HM_RDMA_MAC_BYTES]);

struct PeerRuntime {
    OutputSlots output{};
    uint32_t peer_id = 0;
    uint32_t rkey_credit = 0;
    uint32_t rkey_inline = 0;
    uint64_t rx_base = 0;
    uint64_t credit_base = 0;
    uint64_t inline_base = 0;
    uint64_t slot_stride = 0;
    uint64_t credit_stride = kCreditStride;
    uint32_t rkey_rx_slot[HM_RDMA_MAX_SLOTS]{};
};

struct LaneRuntime {
    struct ibv_qp *qp = nullptr;
    uint32_t psn = 0;
    uint32_t rq_depth = 0;
    uint32_t rq_outstanding = 0;
    uint64_t posted_wr_total = 0;
    uint64_t completed_wr_total = 0;
    uint64_t tx_last_wr[HM_RDMA_MAX_SLOTS]{};
    uint64_t out_last_wr[HM_RDMA_MAX_SLOTS]{};
    hm_rdma_sq_signal_state_t signal{};
    struct ibv_send_wr send_wr[HM_RDMA_MAX_TILES]{};
    struct ibv_sge send_sge[HM_RDMA_MAX_TILES]{};
    struct ibv_recv_wr recv_wr[kMaxRecvDepth]{};
    struct ibv_sge recv_sge[kMaxRecvDepth]{};
};

struct LinkRuntime {
    hm_rdma_link_config_t cfg{};
    struct ibv_context *ctx = nullptr;
    struct ibv_pd *pd = nullptr;
    struct ibv_cq *cq = nullptr;
    uint32_t qps = 1;
    LaneRuntime lanes[HM_RDMA_MAX_LANES];
    struct ibv_mr *mr_tx = nullptr;
    struct ibv_mr *mr_out_slot[HM_RDMA_MAX_SLOTS]{};
    struct ibv_mr *mr_rx_slot[HM_RDMA_MAX_SLOTS]{};
    struct ibv_mr *mr_credit_target = nullptr;
    struct ibv_mr *mr_credit_src = nullptr;
    struct ibv_mr *mr_dummy = nullptr;
    struct ibv_mr *mr_inline_rx = nullptr;
    struct ibv_mr *mr_inline_tx = nullptr;
    void *rx_pool = nullptr;
    uint8_t *credit_target = nullptr;
    uint64_t *credit_src = nullptr;
    uint8_t *dummy = nullptr;
    uint8_t *inline_rx = nullptr;
    uint8_t *inline_rx_tx = nullptr;
    uint8_t gid[16]{};
    uint8_t local_ip[4]{};
    uint8_t expected_peer_ip[4]{};
    uint32_t actual_inline = 0;
    uint64_t rx_dirty[HM_RDMA_MAX_SLOTS]{};
    hm_rdma_inline_state_t inline_state{};
    bool terminal_ready = false;
    hm_rdma_rx_state_t rx{};
    PeerRuntime peer{};
};

}  // namespace hm_transport

struct hm_rdma_engine {
    hm_rdma_config_t cfg{};
    uint64_t slot_stride = 0;
    uint64_t pool_bytes = 0;
    hm_rdma_free_fn free_pool = nullptr;
    void *alloc_ctx = nullptr;
    void *tx_pool = nullptr;
    void *out_pool = nullptr;
    void *control_ring = nullptr;
    hm_transport::LinkRuntime links[HM_RDMA_LINKS];
    uint32_t peer_link[HM_RDMA_WORLD_SIZE] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
    uint64_t next_seq = 0;
    uint64_t tx_dirty[HM_RDMA_MAX_SLOTS]{};
    uint64_t out_dirty[HM_RDMA_MAX_SLOTS]{};
    uint64_t acquired_seq = 0;
    uint64_t acquired_payload = 0;
    uint64_t acquired_wire_bytes = 0;
    uint64_t acquired_tx_slot = 0;
    uint32_t acquired_slot = 0;
    uint32_t acquired_mode = 0;
    uint32_t acquired_tile_count = 0;
    uint32_t acquired_tail_cols = 0;
    uint32_t acquired_rows = 0;
    uint32_t acquired_cols = 0;
    void *acquired_tx = nullptr;
    hm_rdma_tile_plan_t acquired_plan{};
    uint32_t acquired_input_dtype = 0;
    uint32_t acquired_output_dtype = 0;
    uint64_t acquired_input_bytes = 0;
    uint64_t acquired_output_bytes = 0;
    uint32_t acquired_stripe_lanes[HM_RDMA_LINKS][2]{}; /* phase[0]=DATA, [1]=PHASE2 */
    uint64_t next_inline_seq = 0;
    hm_rdma_control_state_t control{};
    bool connected = false;
    bool in_flight = false;
    /* Strict revocation. 0 idle, 1 first vote armed, 2 terminal confirmation armed. */
    uint8_t scrub_phase = 0;
    uint32_t scrub_ack_bytes = 0;
    uint64_t scrub_ack_seq = 0;
    std::atomic<bool> api_busy{false};
    std::atomic<bool> monitor_stop{false};
    std::atomic<int> fatal_status{0};
    std::thread monitor_thread;
};
