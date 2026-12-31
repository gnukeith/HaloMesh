// Run the real acquire, send, CQ, reduction and slot reuse paths. Only the
// verbs provider is simulated, with independent queues for both peer links.
#include "../src/rdma_runtime.hpp"

#include <arpa/inet.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace {

#define REQUIRE(cond) do { if (!(cond)) { \
    std::fprintf(stderr, "collective simulation line %d: %s\n", __LINE__, #cond); \
    std::abort(); \
} } while (0)

constexpr unsigned slots = 2;
constexpr unsigned max_payload = 8 * 1024 * 1024 + 12;
constexpr unsigned stride = 8 * 1024 * 1024 + 4096;
constexpr unsigned pool_bytes = stride * slots;
bool g_reverse_polls = false;
bool g_hold_root_broadcast = false;
int g_hold_root = -1;
std::atomic<uint32_t> g_hold_seq{0xffffffffu};

constexpr uint8_t kKindHeartbeat = 0x48;

struct Endpoint {
    std::mutex mutex;
    std::deque<ibv_wc> completions;
    ibv_cq cq{};
    ibv_qp qp[HM_RDMA_MAX_LANES]{};
    ibv_mr tx{}, dummy{}, out[slots]{}, rx[slots]{};
    ibv_mr credit_src{}, credit_dst{};
    ibv_mr inline_rx_mr{}, inline_tx_mr{};
    std::vector<uint8_t> inline_rx_buf;
    std::vector<uint8_t> inline_tx_buf;
    std::deque<ibv_wc> gated_status;
    bool gate_status = false;
    bool stall_inline_tx = false;
    std::atomic<unsigned> inline_heartbeats{0};
    std::vector<uint8_t> credit_src_buf;
    std::vector<uint8_t> credit_in_buf;
    std::vector<uint8_t> credit_target_buf;
    std::vector<uint8_t> dummy_buf;
    uint64_t last_gather[HM_RDMA_MAX_LANES][slots]{};
    Endpoint *remote = nullptr;
    hm_rdma_engine_t *engine = nullptr;
    std::vector<uint8_t> input = std::vector<uint8_t>(pool_bytes);
    std::vector<ibv_wc> deferred;
    uint32_t early_seq16 = 0xffffffffu;
    int link_index = 0;
    int first_gather_chunk = -1;
    std::deque<ibv_wc> delayed;
    bool delay_ready = false;

    void push(ibv_wc wc) {
        std::lock_guard<std::mutex> lock(mutex);
        completions.push_back(wc);
    }

    static int poll(ibv_cq *cq, int n, ibv_wc *wc) {
        auto &ep = *static_cast<Endpoint *>(cq->cq_context);
        std::lock_guard<std::mutex> lock(ep.mutex);
        int count = 0;
        if (n && !ep.delayed.empty() && ep.delayed.front().wr_id + slots <= ep.engine->next_seq + 1) {
            wc[0] = ep.delayed.front();
            ep.delayed.pop_front();
            return 1;
        }
        if (g_reverse_polls) {
            if (n > 0 && !ep.completions.empty()) {
                wc[0] = ep.completions.back();
                ep.completions.pop_back();
                return 1;
            }
            return 0;
        }
        while (count < n && !ep.completions.empty()) {
            wc[count++] = ep.completions.front();
            ep.completions.pop_front();
        }
        return count;
    }

    static int send(ibv_qp *qp, ibv_send_wr *wr, ibv_send_wr **) {
        auto &ep = *static_cast<Endpoint *>(qp->qp_context);
        auto &peer = *ep.remote;
        for (; wr; wr = wr->next) {
            REQUIRE(wr->opcode == IBV_WR_RDMA_WRITE_WITH_IMM && wr->num_sge == 1);
            uint8_t op, slot, chunk;
            uint16_t seq;
            hm_rdma_tag_decode(ntohl(wr->imm_data), &op, &slot, &chunk, &seq);
            const auto &src = *wr->sg_list;
            ibv_wc wc{};
            bool ready = false;
            if (op == HM_RDMA_TAG_OP_INLINE) {
                const auto &slink = ep.engine->links[ep.link_index];
                const auto &plink = peer.engine->links[peer.link_index];
                REQUIRE((slot == 0 || slot == 1) && chunk == 0);
                REQUIRE(seq == uint16_t(ep.engine->next_inline_seq & 0xffffu));
                REQUIRE(src.length > 0 && src.length <= HM_RDMA_INLINE_MAX_BYTES);
                REQUIRE(bool(wr->send_flags & IBV_SEND_INLINE) ==
                        (slink.actual_inline >= src.length));
                REQUIRE(src.lkey == slink.mr_inline_tx->lkey);
                const uint64_t tx_base =
                    reinterpret_cast<uint64_t>(slink.inline_rx_tx);
                REQUIRE(src.addr >= tx_base &&
                        src.addr + src.length <= tx_base + HM_RDMA_INLINE_MAX_BYTES);
                REQUIRE(wr->wr.rdma.rkey == plink.mr_inline_rx->rkey);
                const uint64_t dst_base =
                    reinterpret_cast<uint64_t>(peer.inline_rx_buf.data());
                REQUIRE(wr->wr.rdma.remote_addr >= dst_base);
                const uint64_t off = wr->wr.rdma.remote_addr - dst_base;
                REQUIRE(off + src.length <= 3u * HM_RDMA_INLINE_MAX_BYTES);
                const uint64_t parity_off =
                    uint64_t(seq & 1u) * HM_RDMA_INLINE_MAX_BYTES;
                if (slot == 0) {
                    REQUIRE(off == parity_off);
                } else {
                    REQUIRE(off == 2u * HM_RDMA_INLINE_MAX_BYTES);
                }
                std::memcpy(reinterpret_cast<void *>(wr->wr.rdma.remote_addr),
                            reinterpret_cast<const void *>(src.addr), src.length);
                wc.qp_num = qp->qp_num;
                wc.opcode = IBV_WC_RECV_RDMA_WITH_IMM;
                wc.wc_flags = IBV_WC_WITH_IMM;
                wc.imm_data = wr->imm_data;
                wc.byte_len = src.length;
                {
                    std::lock_guard<std::mutex> lock(peer.mutex);
                    if (peer.gate_status && slot == 1) {
                        peer.gated_status.push_back(wc);
                    } else {
                        if (peer.gate_status && slot == 0) {
                            for (const auto &g : peer.gated_status) {
                                peer.completions.push_back(g);
                            }
                            peer.gated_status.clear();
                        }
                        peer.completions.push_back(wc);
                        if (slot == 0 && *reinterpret_cast<const uint8_t *>(src.addr) == kKindHeartbeat) {
                            peer.inline_heartbeats.fetch_add(
                                1, std::memory_order_release);
                        }
                    }
                }
            } else {
                REQUIRE(slot < slots && seq == uint16_t(ep.engine->next_seq));
                const bool gather = op == HM_RDMA_TAG_OP_PHASE2;
                REQUIRE(gather || op == HM_RDMA_TAG_OP_DATA);
                if (gather && ep.link_index == 0 && ep.first_gather_chunk < 0) {
                    ep.first_gather_chunk = chunk;
                }
                ready = !gather && chunk == hm_transport::kReadyChunk &&
                        wr->wr.rdma.rkey == peer.credit_dst.rkey;
                auto &dst = ready ? peer.credit_dst : gather ? peer.out[slot] : peer.rx[slot];
                REQUIRE(wr->wr.rdma.rkey == dst.rkey);
                uint64_t off = wr->wr.rdma.remote_addr - reinterpret_cast<uint64_t>(dst.addr);
                if (ready) {
                    REQUIRE(qp->qp_num == 1 && off == 0 && src.length == sizeof(uint64_t));
                    const auto &link = ep.engine->links[ep.link_index];
                    REQUIRE(bool(wr->send_flags & IBV_SEND_INLINE) == (link.actual_inline >= src.length));
                    REQUIRE(src.lkey == ep.credit_src.lkey);
                    REQUIRE(src.addr ==
                            reinterpret_cast<uint64_t>(ep.credit_src_buf.data()));
                } else {
                    REQUIRE(src.lkey == (gather ? ep.out[slot].lkey : ep.tx.lkey));
                    REQUIRE(off < max_payload && src.length <= max_payload - off);
                }
                if (gather) {
                    ep.last_gather[qp->qp_num - 1][slot] = wr->wr_id;
                    REQUIRE(src.addr == reinterpret_cast<uint64_t>(ep.out[slot].addr) + off);
                    uint64_t bounds[4];
                    REQUIRE(hm_rdma_shard_bounds(ep.engine->acquired_wire_bytes, bounds) == HM_TRANSPORT_OK);
                    const unsigned owner = ep.engine->cfg.node_id;
                    const unsigned d = ep.engine->acquired_mode == HM_RDMA_MODE_PREFILL_RS_BF16_AG ? 2 : 1;
                    REQUIRE(off >= bounds[owner] / d && off + src.length <= bounds[owner + 1] / d);
                }
                std::memcpy(reinterpret_cast<void *>(wr->wr.rdma.remote_addr),
                            reinterpret_cast<const void *>(src.addr), src.length);
                wc.qp_num = qp->qp_num;
                wc.opcode = IBV_WC_RECV_RDMA_WITH_IMM;
                wc.wc_flags = IBV_WC_WITH_IMM;
                wc.imm_data = wr->imm_data;
                wc.byte_len = src.length;
                if (g_reverse_polls && !gather) {
                    if (chunk == 3) {
                        std::lock_guard<std::mutex> lock(peer.mutex);
                        for (const auto &held : ep.deferred) {
                            peer.completions.push_back(held);
                        }
                        ep.deferred.clear();
                        peer.completions.push_back(wc);
                    } else {
                        ep.deferred.push_back(wc);
                    }
                } else {
                    const uint32_t held = g_hold_seq.load();
                    bool flush_early =
                        g_hold_root_broadcast &&
                        static_cast<int>(peer.engine->cfg.node_id) == g_hold_root &&
                        seq == static_cast<uint16_t>(held + 1);
                    if (flush_early) {
                        std::lock_guard<std::mutex> lock(peer.mutex);
                        peer.early_seq16 = seq;
                        peer.completions.push_back(wc);
                        for (const auto &held_wc : peer.deferred) {
                            peer.completions.push_back(held_wc);
                        }
                        peer.deferred.clear();
                    } else {
                        peer.push(wc);
                    }
                }
            }
            if (wr->send_flags & IBV_SEND_SIGNALED) {
                if (!(op == HM_RDMA_TAG_OP_INLINE && slot == 1 &&
                      ep.stall_inline_tx)) {
                    wc.opcode = IBV_WC_RDMA_WRITE;
                    wc.wr_id = wr->wr_id;
                    const uint32_t held = g_hold_seq.load();
                    bool hold_tx =
                        g_hold_root_broadcast &&
                        static_cast<int>(ep.engine->cfg.node_id) == g_hold_root &&
                        seq == static_cast<uint16_t>(held);
                    if (ready && ep.delay_ready) {
                        ep.delayed.push_back(wc);
                    } else if (hold_tx) {
                        std::lock_guard<std::mutex> lock(ep.mutex);
                        if (ep.early_seq16 ==
                            static_cast<uint16_t>(held + 1)) {
                            ep.completions.push_back(wc);
                        } else {
                            ep.deferred.push_back(wc);
                        }
                    } else {
                        ep.push(wc);
                    }
                }
            }
        }
        return 0;
    }
};

struct Rank {
    hm_rdma_engine_t engine;
    ibv_context ctx{};
    Endpoint endpoints[HM_RDMA_LINKS];
    std::vector<uint8_t> tx = std::vector<uint8_t>(pool_bytes);
    std::vector<uint8_t> out = std::vector<uint8_t>(pool_bytes, 0xa5);

    void init(unsigned id, unsigned lanes, Rank *ranks) {
        REQUIRE(hm_rdma_config_default(&engine.cfg, id) == HM_TRANSPORT_OK);
        engine.cfg.slots = slots;
        engine.cfg.max_payload_bytes = max_payload;
        engine.cfg.collective_timeout_ns = 1000000000;
        engine.cfg.qps_per_peer = lanes;
        engine.slot_stride = stride;
        engine.tx_pool = tx.data();
        engine.out_pool = out.data();
        engine.connected = true;
        ctx.ops.post_send = Endpoint::send;
        ctx.ops.poll_cq = Endpoint::poll;
        ctx.ops.post_recv = [](ibv_qp *, ibv_recv_wr *, ibv_recv_wr **) { return 0; };
        for (unsigned i = 0; i < HM_RDMA_LINKS; ++i) {
            unsigned peer_id = (id + i + 1) % HM_RDMA_WORLD_SIZE;
            auto &ep = endpoints[i];
            auto &link = engine.links[i];
            ep.engine = &engine;
            ep.remote = &ranks[peer_id].endpoints[1 - i];
            ep.link_index = i;
            ep.cq.context = &ctx;
            ep.cq.cq_context = &ep;
            ep.tx.lkey = 10 + id;
            link.cfg.peer_id = peer_id;
            engine.peer_link[peer_id] = i;
            link.cq = &ep.cq;
            link.rx_pool = ep.input.data();
            link.mr_tx = &ep.tx;
            ep.credit_src.lkey = 4000 + id * 10 + i;
            ep.credit_src_buf.assign(4096, 0);
            ep.credit_in_buf.assign(4096, 0);
            ep.credit_target_buf.assign(4096, 0);
            ep.dummy_buf.assign(4096, 0);
            ep.credit_dst.rkey = 5000 + id * 10 + i;
            ep.credit_dst.addr = ep.credit_in_buf.data();
            ep.inline_rx_buf.assign(3u * HM_RDMA_INLINE_MAX_BYTES, 0xa5);
            ep.inline_tx_buf.assign(HM_RDMA_INLINE_MAX_BYTES, 0xa5);
            ep.inline_rx_mr.addr = ep.inline_rx_buf.data();
            ep.inline_rx_mr.rkey = 6000 + id * 10 + i;
            ep.inline_tx_mr.addr = ep.inline_tx_buf.data();
            ep.inline_tx_mr.lkey = 7000 + id * 10 + i;
            link.inline_rx = ep.inline_rx_buf.data();
            link.inline_rx_tx = ep.inline_tx_buf.data();
            link.mr_inline_rx = &ep.inline_rx_mr;
            link.mr_inline_tx = &ep.inline_tx_mr;
            hm_rdma_inline_init(&link.inline_state, HM_RDMA_INLINE_MAX_BYTES);
            link.credit_src =
                reinterpret_cast<uint64_t *>(ep.credit_src_buf.data());
            link.credit_target = ep.credit_target_buf.data();
            link.dummy = ep.dummy_buf.data();
            link.mr_credit_src = &ep.credit_src;
            link.mr_dummy = &ep.dummy;
            link.qps = lanes;
            hm_rdma_rx_init(&link.rx, slots);
            for (unsigned lane = 0; lane < lanes; ++lane) {
                auto &qp = ep.qp[lane];
                qp.context = &ctx;
                qp.qp_context = &ep;
                qp.qp_num = lane + 1;
                link.lanes[lane].qp = &qp;
                link.lanes[lane].rq_outstanding = link.lanes[lane].rq_depth = 128;
            }
            for (unsigned s = 0; s < slots; ++s) {
                const unsigned key = id * 100 + i * 10 + s;
                ep.rx[s].addr = ep.input.data() + s * stride;
                ep.rx[s].rkey = 1000 + key;
                ep.out[s].addr = out.data() + s * stride;
                ep.out[s].lkey = 2000 + key;
                ep.out[s].rkey = 3000 + key;
                link.mr_out_slot[s] = &ep.out[s];
            }
        }
    }

    void connect() {
        for (unsigned i = 0; i < HM_RDMA_LINKS; ++i) {
            auto &peer = engine.links[i].peer;
            auto &other = *endpoints[i].remote;
            peer.slot_stride = stride;
            peer.credit_base =
                reinterpret_cast<uint64_t>(other.credit_in_buf.data());
            peer.rkey_credit = other.credit_dst.rkey;
            peer.inline_base = reinterpret_cast<uint64_t>(other.inline_rx_buf.data());
            peer.rkey_inline = other.inline_rx_mr.rkey;
            peer.rx_base = reinterpret_cast<uint64_t>(other.input.data());
            peer.output.out_base = reinterpret_cast<uint64_t>(other.out[0].addr);
            for (unsigned s = 0; s < slots; ++s) {
                peer.rkey_rx_slot[s] = other.rx[s].rkey;
                peer.output.rkey_out_slot[s] = other.out[s].rkey;
            }
        }
    }

    void gather_rows() {
        hm_engram_row_t local[HM_ENGRAM_COLS_PER_RANK]{}, full[HM_ENGRAM_COLS]{};
        for (unsigned i = 0; i < HM_ENGRAM_COLS_PER_RANK; ++i)
            std::memset(local[i].payload, engine.cfg.node_id * 8 + i, sizeof(local[i].payload));
        REQUIRE(hm_rdma_engine_engram_gather(&engine, 1, local, full, 0) == HM_TRANSPORT_OK);
        for (unsigned i = 0; i < HM_ENGRAM_COLS; ++i) {
            unsigned value = hm_engram_column_owner(i) * 8 + hm_engram_column_local_index(i);
            for (auto b : full[i].payload) REQUIRE(b == value);
        }
    }

    void check_retirement() {
        // All incoming data is complete. Only the final outgoing read of
        // this output slot is outstanding, on the last lane of the last link.
        auto &ep = endpoints[HM_RDMA_LINKS - 1];
        auto &link = engine.links[HM_RDMA_LINKS - 1];
        auto &lane = link.lanes[link.qps - 1];
        const unsigned slot = engine.next_seq % slots;
        ibv_wc late{};
        late.opcode = IBV_WC_RDMA_WRITE;
        late.qp_num = lane.qp->qp_num;
        late.wr_id = ++lane.posted_wr_total;
        lane.out_last_wr[slot] = late.wr_id;
        ep.push(late);
        hm_rdma_collective_t c{};
        REQUIRE(hm_rdma_engine_acquire(&engine, 260, &c) == HM_TRANSPORT_OK);
        REQUIRE(c.slot == slot && lane.completed_wr_total == late.wr_id);
    }

    void run_collective(unsigned bytes, hm_rdma_mode_t mode) {
        const uint64_t next_seq = hm_rdma_engine_next_seq(&engine);
        REQUIRE(next_seq == engine.next_seq);
        void *layout_tx = nullptr, *layout_out = nullptr;
        uint32_t layout_in = 0, layout_out_bytes = 0;
        REQUIRE(hm_rdma_engine_slot_layout(&engine, next_seq, bytes, mode, &layout_tx,
                                           &layout_out, &layout_in, &layout_out_bytes) ==
                HM_TRANSPORT_OK);
        hm_rdma_collective_t c{};
        REQUIRE(hm_rdma_engine_acquire_ex(&engine, bytes, mode, 0, 0, 0, &c) == HM_TRANSPORT_OK);
        REQUIRE(c.seq == next_seq && c.slot == c.seq % slots && !c.result);
        REQUIRE(layout_tx == c.tx && layout_out == c.result_storage &&
                layout_in == c.input_bytes && layout_out_bytes == c.output_bytes);
        REQUIRE(c.result_storage == out.data() + c.slot * stride);
        REQUIRE(hm_rdma_collective_result_storage(&engine, &c) == c.result_storage);
        const bool bf_input = mode == HM_RDMA_MODE_ONE_ROUND_BF16 ||
            mode == HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 || mode == HM_RDMA_MODE_PREFILL_BF16_RS_AG;
        const bool bf_output = mode != HM_RDMA_MODE_ONE_ROUND_FP32 &&
            mode != HM_RDMA_MODE_ONE_ROUND_BF16 && mode != HM_RDMA_MODE_TWO_ROUND_FP32;
        REQUIRE(c.input_bytes == (bf_input ? bytes / 2 : bytes));
        REQUIRE(c.output_bytes == (bf_output ? bytes / 2 : bytes));
        REQUIRE(c.input_dtype == (bf_input ? HM_RDMA_DTYPE_BF16 : HM_RDMA_DTYPE_FP32));
        REQUIRE(c.output_dtype == (bf_output ? HM_RDMA_DTYPE_BF16 : HM_RDMA_DTYPE_FP32));
        auto value = [&](unsigned rank, unsigned i) {
            return float(int((i * (rank + 3) + c.seq + rank) % 191) - 95) / 16;
        };
        for (unsigned i = 0; i < bytes / 4; ++i) {
            float f = value(engine.cfg.node_id, i);
            if (c.input_dtype == HM_RDMA_DTYPE_FP32) static_cast<float *>(c.tx)[i] = f;
            else static_cast<uint16_t *>(c.tx)[i] = hm_rdma_f32_to_bf16_rne(f);
        }
        REQUIRE(hm_rdma_engine_allreduce(&engine, &c) == HM_TRANSPORT_OK);
        REQUIRE(hm_rdma_engine_next_seq(&engine) == next_seq + 1);
        REQUIRE(c.result == out.data() + c.slot * stride);
        REQUIRE(c.result == c.result_storage);
        REQUIRE(hm_rdma_collective_result_storage(&engine, &c) == c.result);
        {
            hm_rdma_collective_t probe = c;
            probe.result_storage = nullptr;
            REQUIRE(hm_rdma_collective_result_storage(&engine, &probe) == c.result);
            REQUIRE(hm_rdma_collective_result_storage(nullptr, &c) == c.result);
        }
        for (unsigned i = 0; i < HM_RDMA_LINKS; ++i) {
            auto &link = engine.links[i];
            for (unsigned l = 0; l < link.qps; ++l) {
                REQUIRE(link.lanes[l].out_last_wr[c.slot] == endpoints[i].last_gather[l][c.slot]);
                if (bytes == max_payload && c.protocol == 1)
                    REQUIRE(endpoints[i].last_gather[l][c.slot] != 0);
            }
        }
        for (unsigned i = 0; i < bytes / 4; ++i) {
            float sum = (value(0, i) + value(1, i)) + value(2, i);
            if (c.output_dtype == HM_RDMA_DTYPE_FP32)
                REQUIRE(static_cast<const float *>(c.result)[i] == sum);
            else REQUIRE(static_cast<const uint16_t *>(c.result)[i] == hm_rdma_f32_to_bf16_rne(sum));
        }
    }

    void run() {
        for (unsigned bytes : {260u, 2u * 1024u * 1024u + 12u, max_payload, 20480u}) {
            for (auto mode : {HM_RDMA_MODE_ONE_ROUND_FP32, HM_RDMA_MODE_ONE_ROUND_BF16,
                              HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16, HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16,
                              HM_RDMA_MODE_PREFILL_BF16_RS_AG, HM_RDMA_MODE_PREFILL_RS_BF16_AG,
                              HM_RDMA_MODE_TWO_ROUND_FP32}) {
                run_collective(bytes, mode);
                gather_rows();
            }
        }
    }
};

void test_broadcast_validation() {
    auto ranks = std::make_unique<Rank[]>(HM_RDMA_WORLD_SIZE);
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        ranks[r].init(r, 1u, ranks.get());
    }
    uint8_t byte = 0;
    hm_rdma_engine_t &engine = ranks[0].engine;
    REQUIRE(hm_rdma_broadcast_bytes(&engine, slots, 0, &byte, 1) == HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_broadcast_bytes(&engine, 0, HM_RDMA_WORLD_SIZE, &byte, 1) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_broadcast_bytes(&engine, 0, 0, nullptr, 1) == HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_broadcast_bytes(&engine, 0, 0, &byte, max_payload + 1) ==
            HM_TRANSPORT_E_CAPACITY);
    REQUIRE(hm_rdma_broadcast_bytes(nullptr, 0, 0, &byte, 1) == HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_broadcast_bytes(&engine, 1, 0, nullptr, 0) == HM_TRANSPORT_OK);
    engine.slot_stride = 1;
    REQUIRE(hm_rdma_broadcast_bytes(&engine, 0, 0, &byte, 2) == HM_TRANSPORT_E_CAPACITY);
}

void run_broadcast_case(uint32_t root, size_t nbytes) {
    auto ranks = std::make_unique<Rank[]>(HM_RDMA_WORLD_SIZE);
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        ranks[r].init(r, HM_RDMA_MAX_LANES, ranks.get());
    }
    std::thread workers[HM_RDMA_WORLD_SIZE];
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        ranks[r].connect();
        workers[r] = std::thread([&, r]() {
            std::vector<uint8_t> buf(nbytes);
            if (r == root) {
                for (size_t i = 0; i < nbytes; ++i) {
                    buf[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xffu);
                }
            } else if (nbytes > 0) {
                std::memset(buf.data(), 0x5a, nbytes);
            }
            const uint32_t slot = r == root ? 1u : 0u;
            void *ptr = nbytes == 0 ? nullptr : buf.data();
            hm_transport_status_t st =
                hm_rdma_broadcast_bytes(&ranks[r].engine, slot, root, ptr, nbytes);
            REQUIRE(st == HM_TRANSPORT_OK);
            if (r != root) {
                for (size_t i = 0; i < nbytes; ++i) {
                    const uint8_t expect = static_cast<uint8_t>((i * 131u + 7u) & 0xffu);
                    REQUIRE(buf[i] == expect);
                }
            }
        });
    }
    for (auto &w : workers) w.join();
}

void test_broadcast_bytes() {
    test_broadcast_validation();
    for (uint32_t root : {0u, 1u, 2u}) {
        for (size_t nbytes : {size_t(0), size_t(1), size_t(64), size_t(133) * 1024,
                              size_t(133) * 1024 + 7, size_t(300000)}) {
            run_broadcast_case(root, nbytes);
        }
    }
}

class RoundBarrier {
public:
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        const unsigned gen = generation_;
        if (++waiting_ == HM_RDMA_WORLD_SIZE) {
            waiting_ = 0;
            ++generation_;
            cv_.notify_all();
        } else {
            cv_.wait(lock, [&]() { return generation_ != gen; });
        }
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    unsigned waiting_ = 0;
    unsigned generation_ = 0;
};

void test_broadcast_allreduce_race() {
    constexpr size_t nbytes = 1024;
    for (int root = 0; root < 3; ++root) {
        RoundBarrier barrier;
        auto ranks = std::make_unique<Rank[]>(HM_RDMA_WORLD_SIZE);
        for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            ranks[r].init(r, HM_RDMA_MAX_LANES, ranks.get());
        }
        for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            ranks[r].connect();
        }
        g_hold_root = root;
        g_hold_root_broadcast = true;
        std::thread workers[HM_RDMA_WORLD_SIZE];
        for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            workers[r] = std::thread([&, r]() {
                std::vector<uint8_t> buf(nbytes);
                for (unsigned iter = 0; iter < 16; ++iter) {
                    barrier.wait();
                    if (static_cast<int>(r) == root) {
                        g_hold_seq.store(iter * 2u);
                        for (size_t i = 0; i < nbytes; ++i) {
                            buf[i] = static_cast<uint8_t>(
                                (iter * 31u + i * 17u + 3u) & 0xffu);
                        }
                    } else {
                        std::memset(buf.data(), 0xa5, nbytes);
                    }
                    REQUIRE(hm_rdma_broadcast_bytes(
                                &ranks[r].engine, 0, root, buf.data(), nbytes) ==
                            HM_TRANSPORT_OK);
                    for (size_t i = 0; i < nbytes; ++i) {
                        const uint8_t expect = static_cast<uint8_t>(
                            (iter * 31u + i * 17u + 3u) & 0xffu);
                        REQUIRE(buf[i] == expect);
                    }
                    hm_rdma_collective_t c{};
                    REQUIRE(hm_rdma_engine_acquire_ex(
                                &ranks[r].engine, 256,
                                HM_RDMA_MODE_ONE_ROUND_FP32, 0, 0, 0,
                                &c) == HM_TRANSPORT_OK);
                    for (unsigned i = 0; i < 64; ++i) {
                        static_cast<float *>(c.tx)[i] =
                            static_cast<float>(r + 1u);
                    }
                    REQUIRE(hm_rdma_engine_allreduce(
                                &ranks[r].engine, &c) == HM_TRANSPORT_OK);
                    for (unsigned i = 0; i < 64; ++i) {
                        REQUIRE(static_cast<const float *>(c.result)[i] ==
                                6.0f);
                    }
                }
            });
        }
        for (auto &w : workers) w.join();
        g_hold_root_broadcast = false;
        g_hold_root = -1;
    }
}

struct AllgatherCase {
    size_t offsets[HM_RDMA_WORLD_SIZE];
    size_t bytes[HM_RDMA_WORLD_SIZE];
};

void run_allgather_case(
    const AllgatherCase &spec, unsigned lanes, unsigned iterations,
    bool interleave_allreduce, bool inplace) {
    size_t max_end = 0;
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        REQUIRE(spec.offsets[r] <= max_payload);
        REQUIRE(spec.bytes[r] <= max_payload - spec.offsets[r]);
        max_end = std::max(max_end, spec.offsets[r] + spec.bytes[r]);
    }
    auto ranks = std::make_unique<Rank[]>(HM_RDMA_WORLD_SIZE);
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        ranks[r].init(r, lanes, ranks.get());
    }
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        ranks[r].connect();
    }
    std::thread workers[HM_RDMA_WORLD_SIZE];
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        workers[r] = std::thread([&, r]() {
            for (unsigned iter = 0; iter < iterations; ++iter) {
                std::vector<uint8_t> full(max_end + 64, 0xcc);
                std::vector<uint8_t> local(spec.bytes[r]);
                for (size_t i = 0; i < local.size(); ++i) {
                    local[i] = static_cast<uint8_t>(
                        (r * 37u + (spec.offsets[r] + i) * 11u + iter * 5u + 1u) &
                        0xffu);
                }
                const void *src = local.data();
                if (inplace) {
                    if (spec.bytes[r] > 0) {
                        std::memcpy(
                            full.data() + spec.offsets[r], local.data(),
                            spec.bytes[r]);
                    }
                    src = full.data() + spec.offsets[r];
                }
                REQUIRE(hm_rdma_allgather_bytes(
                            &ranks[r].engine, 0, spec.offsets, spec.bytes,
                            src, full.data()) == HM_TRANSPORT_OK);
                for (unsigned owner = 0; owner < HM_RDMA_WORLD_SIZE; ++owner) {
                    for (size_t i = 0; i < spec.bytes[owner]; ++i) {
                        const uint8_t expect = static_cast<uint8_t>(
                            (owner * 37u + (spec.offsets[owner] + i) * 11u +
                             iter * 5u + 1u) & 0xffu);
                        REQUIRE(full[spec.offsets[owner] + i] == expect);
                    }
                }
                for (size_t idx = 0; idx < full.size(); ++idx) {
                    bool covered = false;
                    for (unsigned owner = 0; owner < HM_RDMA_WORLD_SIZE;
                         ++owner) {
                        if (idx >= spec.offsets[owner] &&
                            idx < spec.offsets[owner] + spec.bytes[owner]) {
                            covered = true;
                            break;
                        }
                    }
                    if (!covered) REQUIRE(full[idx] == 0xcc);
                }
                if (interleave_allreduce) {
                    hm_rdma_collective_t c{};
                    REQUIRE(hm_rdma_engine_acquire_ex(
                                &ranks[r].engine, 256,
                                HM_RDMA_MODE_ONE_ROUND_FP32, 0, 0, 0,
                                &c) == HM_TRANSPORT_OK);
                    for (unsigned i = 0; i < 64; ++i) {
                        static_cast<float *>(c.tx)[i] =
                            static_cast<float>(r + 1u);
                    }
                    REQUIRE(hm_rdma_engine_allreduce(
                                &ranks[r].engine, &c) == HM_TRANSPORT_OK);
                    for (unsigned i = 0; i < 64; ++i) {
                        REQUIRE(static_cast<const float *>(c.result)[i] ==
                                6.0f);
                    }
                }
            }
        });
    }
    for (auto &w : workers) w.join();
}

void test_allgather_validation() {
    auto ranks = std::make_unique<Rank[]>(HM_RDMA_WORLD_SIZE);
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        ranks[r].init(r, HM_RDMA_MAX_LANES, ranks.get());
    }
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        ranks[r].connect();
    }
    hm_rdma_engine_t &engine = ranks[0].engine;
    uint8_t src[16]{};
    uint8_t dst[64]{};
    size_t off_ok[HM_RDMA_WORLD_SIZE] = {0, 16, 32};
    size_t bytes_ok[HM_RDMA_WORLD_SIZE] = {8, 8, 8};
    REQUIRE(hm_rdma_allgather_bytes(
                nullptr, 0, off_ok, bytes_ok, src, dst) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_allgather_bytes(
                &engine, 0, nullptr, bytes_ok, src, dst) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_allgather_bytes(
                &engine, 0, off_ok, nullptr, src, dst) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_allgather_bytes(
                &engine, 0, off_ok, bytes_ok, src, nullptr) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_allgather_bytes(
                &engine, slots, off_ok, bytes_ok, src, dst) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_allgather_bytes(
                &engine, 0, off_ok, bytes_ok, nullptr, dst) ==
            HM_TRANSPORT_E_INVALID);
    size_t overlap_off[HM_RDMA_WORLD_SIZE] = {0, 8, 32};
    size_t overlap_bytes[HM_RDMA_WORLD_SIZE] = {16, 8, 8};
    REQUIRE(hm_rdma_allgather_bytes(
                &engine, 0, overlap_off, overlap_bytes, src, dst) ==
            HM_TRANSPORT_E_INVALID);
    size_t edge_off[HM_RDMA_WORLD_SIZE] = {0, 999, 2000};
    size_t edge_bytes[HM_RDMA_WORLD_SIZE] = {1000, 1000, 1000};
    REQUIRE(hm_rdma_allgather_bytes(
                &engine, 0, edge_off, edge_bytes, src, dst) ==
            HM_TRANSPORT_E_INVALID);
    size_t bound_off[HM_RDMA_WORLD_SIZE] = {max_payload - 8, 16, 32};
    size_t bound_bytes[HM_RDMA_WORLD_SIZE] = {16, 8, 8};
    REQUIRE(hm_rdma_allgather_bytes(
                &engine, 0, bound_off, bound_bytes, src, dst) ==
            HM_TRANSPORT_E_CAPACITY);
    size_t huge_off[HM_RDMA_WORLD_SIZE] = {0, 16, 32};
    size_t huge_bytes[HM_RDMA_WORLD_SIZE] = {max_payload + 1, 8, 8};
    REQUIRE(hm_rdma_allgather_bytes(
                &engine, 0, huge_off, huge_bytes, src, dst) ==
            HM_TRANSPORT_E_CAPACITY);
    size_t high_off[HM_RDMA_WORLD_SIZE] = {max_payload + 8, 16, 32};
    REQUIRE(hm_rdma_allgather_bytes(
                &engine, 0, high_off, bytes_ok, src, dst) ==
            HM_TRANSPORT_E_CAPACITY);
    size_t zero_off[HM_RDMA_WORLD_SIZE] = {0, 0, 0};
    size_t zero_bytes[HM_RDMA_WORLD_SIZE] = {0, 0, 0};
    uint8_t canary[16];
    std::memset(canary, 0xcd, sizeof(canary));
    REQUIRE(hm_rdma_allgather_bytes(
                &engine, 0, zero_off, zero_bytes, nullptr, canary) ==
            HM_TRANSPORT_OK);
    for (uint8_t byte : canary) REQUIRE(byte == 0xcd);
}

void test_ready_retirement() {
    // More than a send queue's worth of rounds. The provider delays local
    // completions on receivers, so every reused slot must still track its WR.
    auto ranks = std::make_unique<Rank[]>(HM_RDMA_WORLD_SIZE);
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) ranks[r].init(r, 1, ranks.get());
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        ranks[r].connect();
        for (auto &ep : ranks[r].endpoints) ep.delay_ready = true;
        for (auto &link : ranks[r].engine.links) link.actual_inline = r == 1 ? 96 : 0;
    }
    std::thread workers[HM_RDMA_WORLD_SIZE];
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        workers[r] = std::thread([&, r] {
            auto &engine = ranks[r].engine;
            const size_t offsets[] = {0, 1, 1}, lengths[] = {1, 0, 0};
            for (unsigned i = 0; i < 600; ++i) {
                uint8_t byte = r ? 0 : static_cast<uint8_t>(i);
                const auto status = i % 2
                    ? hm_rdma_broadcast_bytes(&engine, 0, 0, &byte, 1)
                    : hm_rdma_allgather_bytes(&engine, 0, offsets, lengths, r ? nullptr : &byte, &byte);
                REQUIRE(status == HM_TRANSPORT_OK && byte == static_cast<uint8_t>(i));
                for (const auto &link : engine.links) {
                    const auto &lane = link.lanes[0];
                    REQUIRE(lane.tx_last_wr[i % slots] == lane.posted_wr_total);
                    REQUIRE(lane.posted_wr_total - lane.completed_wr_total <= slots);
                }
            }
        });
    }
    for (auto &w : workers) w.join();
}

void test_missing_receiver() {
    // A local write completion says nothing about a peer entering this round.
    for (bool broadcast : {false, true}) {
        auto ranks = std::make_unique<Rank[]>(HM_RDMA_WORLD_SIZE);
        for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            ranks[r].init(r, 1, ranks.get());
        }
        ranks[0].connect();
        auto &engine = ranks[0].engine;
        engine.cfg.collective_timeout_ns = HM_RDMA_DEFAULT_TIMEOUT_NS;
        uint8_t byte = 0x42;
        const size_t offsets[] = {0, 1, 1};
        const size_t lengths[] = {1, 0, 0};
        const auto status = broadcast
            ? hm_rdma_broadcast_bytes(&engine, 0, 0, &byte, 1)
            : hm_rdma_allgather_bytes(&engine, 0, offsets, lengths, &byte, &byte);
        REQUIRE(status == HM_TRANSPORT_E_RDMA_TIMEOUT);
        REQUIRE(hm_rdma_engine_health(&engine) == status);
    }
}

void test_allgather_bytes() {
    test_allgather_validation();
    AllgatherCase tiny{{0, 1280, 1792}, {1280, 512, 384}};
    run_allgather_case(tiny, 4, 4, false, false);
    AllgatherCase gapped{{16, 2048, 4096}, {1000, 300, 50}};
    run_allgather_case(gapped, 1, 3, false, false);
    AllgatherCase bf16_rows{{0, 3456, 6848}, {3456, 3392, 3392}};
    run_allgather_case(bf16_rows, 2, 3, false, true);
    AllgatherCase head{{0, 43104, 86208}, {43104, 43104, 43072}};
    run_allgather_case(head, 4, 3, false, false);
    AllgatherCase odd{{0, 1, 3}, {1, 2, 3}};
    run_allgather_case(odd, 4, 4, true, false);
    AllgatherCase zero_slice{{0, 1024, 1024}, {1024, 0, 512}};
    run_allgather_case(zero_slice, 4, 6, true, false);
    AllgatherCase zero_other{{0, 8192, 9000}, {0, 0, 777}};
    run_allgather_case(zero_other, 2, 5, false, false);
    AllgatherCase all_zero{{0, 0, 0}, {0, 0, 0}};
    run_allgather_case(all_zero, 4, 2, false, false);
    AllgatherCase large_striped{
        {0, 1572864, 3145728}, {1572864, 1572864, 1572864}};
    run_allgather_case(large_striped, 4, 2, false, false);
}

void test_allreduce_signal() {
    constexpr unsigned bytes = 20480;
    auto ranks = std::make_unique<Rank[]>(HM_RDMA_WORLD_SIZE);
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        ranks[r].init(r, HM_RDMA_MAX_LANES, ranks.get());
    }
    std::thread workers[HM_RDMA_WORLD_SIZE];
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        ranks[r].connect();
        workers[r] = std::thread([&, r]() {
            auto value = [](unsigned rank, unsigned i, uint64_t seq) {
                return float(int((i * (rank + 3) + seq + rank) % 191) - 95) / 16;
            };
            for (uint64_t iter = 0; iter < 6; ++iter) {
                hm_rdma_collective_t c{};
                REQUIRE(hm_rdma_engine_acquire_ex(
                            &ranks[r].engine, bytes, HM_RDMA_MODE_ONE_ROUND_FP32,
                            0, 0, 0, &c) == HM_TRANSPORT_OK);
                for (unsigned i = 0; i < bytes / 4; ++i) {
                    static_cast<float *>(c.tx)[i] =
                        value(ranks[r].engine.cfg.node_id, i, c.seq);
                }
                uint64_t signal = 0;
                const uint64_t done_seq = 1000u + iter * 7u + r;
                std::atomic<bool> observed{false};
                std::atomic<bool> ordered{true};
                std::thread consumer([&]() {
                    for (;;) {
                        uint64_t seen = __atomic_load_n(&signal, __ATOMIC_ACQUIRE);
                        if (seen >= done_seq) {
                            observed.store(true, std::memory_order_release);
                            if (seen != done_seq || c.result == nullptr) {
                                ordered.store(false, std::memory_order_release);
                                return;
                            }
                            const float *out = static_cast<const float *>(c.result);
                            for (unsigned i = 0; i < bytes / 4; ++i) {
                                float expect =
                                    (value(0, i, c.seq) + value(1, i, c.seq)) +
                                    value(2, i, c.seq);
                                if (out[i] != expect) {
                                    ordered.store(false, std::memory_order_release);
                                    return;
                                }
                            }
                            return;
                        }
                    }
                });
                REQUIRE(hm_rdma_allreduce_signal(
                            &ranks[r].engine, &c, &signal, done_seq) == HM_TRANSPORT_OK);
                consumer.join();
                REQUIRE(observed.load(std::memory_order_acquire));
                REQUIRE(ordered.load(std::memory_order_acquire));
                REQUIRE(signal == done_seq);
                const float *out = static_cast<const float *>(c.result);
                for (unsigned i = 0; i < bytes / 4; ++i) {
                    float expect =
                        (value(0, i, c.seq) + value(1, i, c.seq)) +
                        value(2, i, c.seq);
                    REQUIRE(out[i] == expect);
                }
            }
            // Failure path must publish the sentinel so a GPU GTE wait unblocks.
            hm_rdma_collective_t bad{};
            uint64_t signal = 0;
            REQUIRE(hm_rdma_allreduce_signal(
                        &ranks[r].engine, &bad, &signal, 77) != HM_TRANSPORT_OK);
            REQUIRE(signal == HM_RDMA_SIGNAL_ERROR);
            signal = 0;
            REQUIRE(hm_rdma_allreduce_signal(
                        &ranks[r].engine, &bad, &signal, HM_RDMA_SIGNAL_ERROR) ==
                    HM_TRANSPORT_E_INVALID);
            REQUIRE(signal == HM_RDMA_SIGNAL_ERROR);
            REQUIRE(hm_rdma_allreduce_signal(
                        &ranks[r].engine, &bad, nullptr, 77) == HM_TRANSPORT_E_INVALID);
        });
    }
    for (auto &w : workers) w.join();
}

void test_bootstrap() {
    using namespace hm_transport;
    BootstrapHello hello;
    auto &h = hello.header;
    h.magic = HM_RDMA_HELLO_MAGIC;
    h.version = kBootstrapVersion;
    h.peer_id = 1;
    h.qpn = h.lane_qpn[0] = 11;
    h.qps_per_peer = 1;
    h.gid_type = IBV_GID_TYPE_ROCE_V2;
    h.active_mtu = IBV_MTU_4096;
    h.max_payload_bytes = 4092;
    h.slot_stride = 4096;
    h.credit_stride = kCreditStride;
    h.rx_base = 4096;
    h.credit_base = 0x200000;
    h.inline_base = 0x201000;
    h.rkey_credit = 1;
    h.rkey_inline = 2;
    hello.output.out_base = 0x100000;
    for (unsigned count : {2u, HM_RDMA_RING_DEPTH, HM_RDMA_MAX_SLOTS}) {
        h.slots = count;
        for (unsigned s = 0; s < count; ++s) {
            h.rkey_rx_slot[s] = 100 + s;
            hello.output.rkey_out_slot[s] = 200 + s;
        }
        BootstrapFrame frame;
        REQUIRE(hello.encode(frame));
        BootstrapHello got;
        REQUIRE(got.decode(frame));
        REQUIRE(got.output.out_base == hello.output.out_base);
        REQUIRE(!std::memcmp(got.output.rkey_out_slot, hello.output.rkey_out_slot,
                             sizeof(hello.output.rkey_out_slot)));
        hm_rdma_hello_t legacy{};
        REQUIRE(hm_rdma_hello_decode(frame.data(), HM_RDMA_HELLO_BYTES, &legacy) == HM_TRANSPORT_E_INVALID);
        auto bad = frame;
        bad[4] = 3; // No dedicated confirmation slot in V2.3.
        REQUIRE(!got.decode(bad));
        bad[4] = 2; // V2.2 senders can overrun a silent receiver.
        REQUIRE(!got.decode(bad));
        bad[4] = HM_RDMA_HELLO_VERSION & 255;
        REQUIRE(!got.decode(bad));
        bad = frame;
        bad[HM_RDMA_HELLO_BYTES] |= 1;
        REQUIRE(!got.decode(bad));
        bad = frame;
        std::memset(bad.data() + HM_RDMA_HELLO_BYTES, 0, 8);
        REQUIRE(!got.decode(bad));
        bad = frame;
        std::memset(bad.data() + HM_RDMA_HELLO_BYTES + 8, 0, 4);
        REQUIRE(!got.decode(bad));
        bad = frame;
        bad[HM_RDMA_HELLO_BYTES + 8] = 100;
        REQUIRE(!got.decode(bad));
        if (count < HM_RDMA_MAX_SLOTS) {
            bad = frame;
            bad.back() = 1;
            REQUIRE(!got.decode(bad));
        }
        uint8_t key[HM_RDMA_KEY_BYTES]{}, mac[HM_RDMA_MAC_BYTES], changed[HM_RDMA_MAC_BYTES];
        auto peer = hello;
        peer.header.node_id = 1;
        peer.header.peer_id = 0;
        BootstrapFrame other;
        REQUIRE(peer.encode(other));
        REQUIRE(bootstrap_mac(key, frame, other, mac));
        REQUIRE(bootstrap_mac(key, other, frame, changed));
        REQUIRE(std::memcmp(mac, changed, sizeof(mac)) != 0);
        for (unsigned i : {HM_RDMA_HELLO_BYTES + 1, HM_RDMA_HELLO_BYTES + 8 + 4 * (count - 1)}) {
            bad = other;
            bad[i] ^= 0x10;
            REQUIRE(bootstrap_mac(key, frame, bad, changed));
            REQUIRE(std::memcmp(mac, changed, sizeof(mac)) != 0);
        }
    }
    BootstrapFrame frame;
    hello.output.out_base = h.rx_base;
    REQUIRE(!hello.encode(frame));
    hello.output.out_base = (1ULL << 56) - 4096;
    REQUIRE(!hello.encode(frame));
}


constexpr uint32_t kTermLen = 12;
constexpr uint64_t kAdminTimeoutNs = 300000000;
constexpr uint64_t kTermRecvTimeoutNs = 500000000;
constexpr uint8_t kKindVote = 0x56;
constexpr uint8_t kKindStatus = 0x53;

void fill_revoke_payload(uint8_t *out, uint8_t kind, unsigned rank,
                         unsigned cycle, uint8_t phase) {
    for (unsigned i = 0; i < kTermLen; ++i) {
        out[i] = static_cast<uint8_t>(
            (kind * 53u + rank * 29u + cycle * 17u + phase * 11u + i * 7u + 3u) &
            0xffu);
    }
    out[0] = kind;
    out[1] = static_cast<uint8_t>(rank);
    out[2] = static_cast<uint8_t>(cycle);
    out[3] = phase;
}

void add_revoke_rank_support(Rank &rank) {
    for (auto &link : rank.engine.links) {
        link.actual_inline = HM_RDMA_INLINE_MAX_BYTES;
    }
}

void init_revoke_world(std::unique_ptr<Rank[]> &ranks, uint64_t start_seq,
                       bool gate_root_status) {
    ranks = std::make_unique<Rank[]>(HM_RDMA_WORLD_SIZE);
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        ranks[r].init(r, 1u, ranks.get());
        add_revoke_rank_support(ranks[r]);
        ranks[r].engine.next_inline_seq = start_seq;
        if (start_seq > 0) {
            for (auto &link : ranks[r].engine.links) {
                link.inline_state.last_tag_seq =
                    static_cast<int64_t>(start_seq - 1u);
            }
        }
    }
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) ranks[r].connect();
    if (gate_root_status) {
        for (auto &ep : ranks[0].endpoints) ep.gate_status = true;
    }
}

void check_exchange_peers(Rank &rank, const hm_rdma_inline_exchange_t &ex,
                          uint8_t kind, unsigned cycle, uint8_t phase) {
    for (unsigned i = 0; i < HM_RDMA_LINKS; ++i) {
        const unsigned peer_id = rank.engine.links[i].cfg.peer_id;
        uint8_t want[kTermLen];
        fill_revoke_payload(want, kind, peer_id, cycle, phase);
        REQUIRE(std::memcmp(ex.peer[i], want, kTermLen) == 0);
        for (unsigned j = kTermLen; j < HM_RDMA_INLINE_MAX_BYTES; ++j) {
            REQUIRE(ex.peer[i][j] == 0);
        }
    }
}

void scrub_cycle_in_thread(Rank &rank, unsigned r, unsigned cycle) {
    auto &eng = rank.engine;
    REQUIRE(hm_rdma_engine_scrub_begin(&eng, kTermLen) == HM_TRANSPORT_OK);
    hm_rdma_inline_exchange_t vote1{};
    vote1.length = kTermLen;
    fill_revoke_payload(vote1.local, kKindVote, r, cycle, 1u);
    REQUIRE(hm_rdma_engine_scrub_exchange(&eng, &vote1, kAdminTimeoutNs) ==
            HM_TRANSPORT_OK);
    check_exchange_peers(rank, vote1, kKindVote, cycle, 1u);
    REQUIRE(hm_rdma_engine_scrub_finish(&eng) == HM_TRANSPORT_OK);
    hm_rdma_inline_exchange_t vote2{};
    vote2.length = kTermLen;
    fill_revoke_payload(vote2.local, kKindVote, r, cycle, 2u);
    REQUIRE(hm_rdma_engine_scrub_exchange(&eng, &vote2, kAdminTimeoutNs) ==
            HM_TRANSPORT_OK);
    check_exchange_peers(rank, vote2, kKindVote, cycle, 2u);
}

void complete_scrub_rounds(Rank *ranks, uint64_t start_seq, unsigned cycle = 0) {
    std::thread workers[HM_RDMA_WORLD_SIZE];
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        workers[r] = std::thread([&, r]() {
            REQUIRE(ranks[r].engine.next_inline_seq == start_seq);
            scrub_cycle_in_thread(ranks[r], r, cycle);
            REQUIRE(ranks[r].engine.next_inline_seq == start_seq + 2u);
        });
    }
    for (auto &w : workers) w.join();
}

void test_terminal_revoke_success(uint64_t start_seq, unsigned cycles,
                                  const char *label) {
    auto ranks = std::unique_ptr<Rank[]>{};
    init_revoke_world(ranks, start_seq, true);
    RoundBarrier barrier;
    std::thread workers[HM_RDMA_WORLD_SIZE];
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        workers[r] = std::thread([&, r]() {
            auto &eng = ranks[r].engine;
            uint64_t expected_seq = start_seq;
            for (unsigned cycle = 0; cycle < cycles; ++cycle) {
                const int fast = 1 + int(cycle & 1u);
                const int slow = 3 - fast;
                if (r == 0) {
                    for (auto &ep : ranks[0].endpoints) {
                        ep.inline_heartbeats.store(0, std::memory_order_release);
                        REQUIRE(ep.gated_status.empty());
                    }
                }
                barrier.wait();
                REQUIRE(eng.next_inline_seq == expected_seq);
                scrub_cycle_in_thread(ranks[r], r, cycle);
                expected_seq += 2u;
                REQUIRE(eng.next_inline_seq == expected_seq);
                if (r == 0) {
                    uint8_t statuses[HM_RDMA_LINKS][HM_RDMA_INLINE_MAX_BYTES];
                    std::memset(statuses, 0xcc, sizeof(statuses));
                    REQUIRE(hm_rdma_engine_terminal_status_recv(
                                &eng, statuses, kTermLen, kTermRecvTimeoutNs) ==
                            HM_TRANSPORT_OK);
                    for (unsigned i = 0; i < HM_RDMA_LINKS; ++i) {
                        const unsigned peer_id = eng.links[i].cfg.peer_id;
                        uint8_t want[kTermLen];
                        fill_revoke_payload(want, kKindStatus, peer_id, cycle, 3u);
                        REQUIRE(std::memcmp(statuses[i], want, kTermLen) == 0);
                        for (unsigned j = kTermLen;
                             j < HM_RDMA_INLINE_MAX_BYTES; ++j) {
                            REQUIRE(statuses[i][j] == 0);
                        }
                    }
                    REQUIRE(std::memcmp(statuses[0], statuses[1], kTermLen) != 0);
                    hm_rdma_inline_exchange_t hb{};
                    hb.length = kTermLen;
                    fill_revoke_payload(hb.local, kKindHeartbeat, 0u, cycle, 0u);
                    REQUIRE(hm_rdma_engine_exchange_inline(
                                &eng, &hb, kAdminTimeoutNs) == HM_TRANSPORT_OK);
                    check_exchange_peers(ranks[0], hb, kKindHeartbeat, cycle, 0u);
                } else {
                    if (int(r) == slow) {
                        const unsigned root_link = ranks[0].engine.peer_link[fast];
                        REQUIRE(root_link < HM_RDMA_LINKS);
                        auto &root_ep = ranks[0].endpoints[root_link];
                        const auto deadline =
                            std::chrono::steady_clock::now() +
                            std::chrono::seconds(2);
                        while (root_ep.inline_heartbeats.load(
                                   std::memory_order_acquire) == 0) {
                            REQUIRE(std::chrono::steady_clock::now() < deadline);
                            std::this_thread::yield();
                        }
                    }
                    uint8_t status[kTermLen];
                    fill_revoke_payload(status, kKindStatus, r, cycle, 3u);
                    REQUIRE(hm_rdma_engine_terminal_status_send(
                                &eng, status, kTermLen, kAdminTimeoutNs) ==
                            HM_TRANSPORT_OK);
                    hm_rdma_inline_exchange_t hb{};
                    hb.length = kTermLen;
                    fill_revoke_payload(hb.local, kKindHeartbeat, r, cycle, 0u);
                    REQUIRE(hm_rdma_engine_exchange_inline(
                                &eng, &hb, kAdminTimeoutNs) == HM_TRANSPORT_OK);
                    check_exchange_peers(ranks[r], hb, kKindHeartbeat, cycle, 0u);
                }
                expected_seq += 1u;
                REQUIRE(eng.next_inline_seq == expected_seq);
                barrier.wait();
            }
        });
    }
    for (auto &w : workers) w.join();
    std::printf("terminal revoke %s: start=%llu cycles=%u passed\n", label,
                static_cast<unsigned long long>(start_seq), cycles);
}

void test_terminal_status_validation() {
    auto ranks = std::unique_ptr<Rank[]>{};
    init_revoke_world(ranks, 0, false);
    uint8_t msg[kTermLen]{};
    uint8_t out[HM_RDMA_LINKS][HM_RDMA_INLINE_MAX_BYTES]{};
    auto &initial_root = ranks[0].engine;
    auto &initial_worker = ranks[1].engine;
    REQUIRE(hm_rdma_engine_terminal_status_send(nullptr, msg, kTermLen, 1000) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_terminal_status_send(&initial_worker, nullptr, kTermLen, 1000) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_terminal_status_send(&initial_worker, msg, 0, 1000) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_terminal_status_send(
                &initial_worker, msg, HM_RDMA_INLINE_MAX_BYTES + 1, 1000) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_terminal_status_send(&initial_worker, msg, kTermLen, 0) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_terminal_status_send(&initial_root, msg, kTermLen, 1000) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_terminal_status_recv(nullptr, out, kTermLen, 1000) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_terminal_status_recv(&initial_root, nullptr, kTermLen, 1000) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_terminal_status_recv(&initial_root, out, 0, 1000) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_terminal_status_recv(
                &initial_root, out, HM_RDMA_INLINE_MAX_BYTES + 1, 1000) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_terminal_status_recv(&initial_root, out, kTermLen, 0) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_terminal_status_recv(&initial_worker, out, kTermLen, 1000) ==
            HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_terminal_status_send(&initial_worker, msg, kTermLen,
                                                kAdminTimeoutNs) ==
            HM_TRANSPORT_E_RDMA_PROTOCOL);
    REQUIRE(hm_rdma_engine_terminal_status_recv(&initial_root, out, kTermLen,
                                                kAdminTimeoutNs) ==
            HM_TRANSPORT_E_RDMA_PROTOCOL);
    REQUIRE(hm_rdma_engine_health(&initial_root) == HM_TRANSPORT_E_RDMA_PROTOCOL);
    REQUIRE(hm_rdma_engine_health(&initial_worker) == HM_TRANSPORT_E_RDMA_PROTOCOL);

    // The previous pair of calls latched both engines fatal.
    init_revoke_world(ranks, 0, false);
    auto &root = ranks[0].engine;
    auto &w1 = ranks[1].engine;
    // After scrub_begin + round 1 (phase 1) both calls must still reject.
    std::thread workers[HM_RDMA_WORLD_SIZE];
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        workers[r] = std::thread([&, r]() {
            auto &eng = ranks[r].engine;
            REQUIRE(hm_rdma_engine_scrub_begin(&eng, kTermLen) == HM_TRANSPORT_OK);
            hm_rdma_inline_exchange_t ex{};
            ex.length = kTermLen;
            fill_revoke_payload(ex.local, kKindVote, r, 0, 1u);
            REQUIRE(hm_rdma_engine_scrub_exchange(&eng, &ex, kAdminTimeoutNs) ==
                    HM_TRANSPORT_OK);
        });
    }
    for (auto &w : workers) w.join();
    REQUIRE(hm_rdma_engine_terminal_status_send(&w1, msg, kTermLen,
                                                kAdminTimeoutNs) ==
            HM_TRANSPORT_E_RDMA_PROTOCOL);
    REQUIRE(hm_rdma_engine_terminal_status_recv(&root, out, kTermLen,
                                                kAdminTimeoutNs) ==
            HM_TRANSPORT_E_RDMA_PROTOCOL);
    REQUIRE(hm_rdma_engine_health(&root) == HM_TRANSPORT_E_RDMA_PROTOCOL);
    REQUIRE(hm_rdma_engine_health(&w1) == HM_TRANSPORT_E_RDMA_PROTOCOL);
}

void test_terminal_status_silent() {
    auto ranks = std::unique_ptr<Rank[]>{};
    init_revoke_world(ranks, 0, false);
    complete_scrub_rounds(ranks.get(), 0);
    uint8_t status[kTermLen];
    fill_revoke_payload(status, kKindStatus, 1u, 0u, 3u);
    std::thread fast([&]() {
        REQUIRE(hm_rdma_engine_terminal_status_send(
                    &ranks[1].engine, status, kTermLen, kAdminTimeoutNs) ==
                HM_TRANSPORT_OK);
    });
    uint8_t out[HM_RDMA_LINKS][HM_RDMA_INLINE_MAX_BYTES]{};
    const auto t0 = std::chrono::steady_clock::now();
    const auto st = hm_rdma_engine_terminal_status_recv(
        &ranks[0].engine, out, kTermLen, 50000000);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
    fast.join();
    REQUIRE(st == HM_TRANSPORT_E_RDMA_TIMEOUT);
    REQUIRE(elapsed >= 30 && elapsed < 2000);
    REQUIRE(hm_rdma_engine_health(&ranks[0].engine) == st);
}

void test_terminal_status_stalled_send() {
    auto ranks = std::unique_ptr<Rank[]>{};
    init_revoke_world(ranks, 0, false);
    complete_scrub_rounds(ranks.get(), 0);
    const unsigned root_link = ranks[1].engine.peer_link[0];
    REQUIRE(root_link < HM_RDMA_LINKS);
    ranks[1].endpoints[root_link].stall_inline_tx = true;
    uint8_t status[kTermLen];
    fill_revoke_payload(status, kKindStatus, 1u, 0u, 3u);
    const auto t0 = std::chrono::steady_clock::now();
    const auto st = hm_rdma_engine_terminal_status_send(
        &ranks[1].engine, status, kTermLen, 50000000);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
    REQUIRE(st == HM_TRANSPORT_E_RDMA_TIMEOUT);
    REQUIRE(elapsed >= 30 && elapsed < 2000);
    REQUIRE(hm_rdma_engine_health(&ranks[1].engine) == st);
}

void test_terminal_status_malformed_length() {
    auto ranks = std::unique_ptr<Rank[]>{};
    init_revoke_world(ranks, 0, false);
    complete_scrub_rounds(ranks.get(), 0);
    uint8_t status[8];
    std::memcpy(status, "BADLEN!!", sizeof(status));
    for (unsigned i = 0; i < HM_RDMA_LINKS; ++i) {
        Endpoint &ep = ranks[0].endpoints[i];
        std::memcpy(ep.inline_rx_buf.data() + 2u * HM_RDMA_INLINE_MAX_BYTES,
                    status, sizeof(status));
        ibv_wc wc{};
        wc.qp_num = 1;
        wc.opcode = IBV_WC_RECV_RDMA_WITH_IMM;
        wc.wc_flags = IBV_WC_WITH_IMM;
        wc.imm_data =
            htonl(hm_rdma_tag_encode(HM_RDMA_TAG_OP_INLINE, 1u, 0u, 2u));
        wc.byte_len = sizeof(status);
        ep.push(wc);
    }
    uint8_t out[HM_RDMA_LINKS][HM_RDMA_INLINE_MAX_BYTES]{};
    const auto t0 = std::chrono::steady_clock::now();
    const auto st = hm_rdma_engine_terminal_status_recv(
        &ranks[0].engine, out, kTermLen, kAdminTimeoutNs);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
    REQUIRE(st == HM_TRANSPORT_E_RDMA_PROTOCOL);
    REQUIRE(elapsed >= 0 && elapsed < 2000);
    REQUIRE(hm_rdma_engine_health(&ranks[0].engine) == st);
}

void test_terminal_status_bad_seq() {
    auto ranks = std::unique_ptr<Rank[]>{};
    init_revoke_world(ranks, 0, false);
    complete_scrub_rounds(ranks.get(), 0);
    Endpoint &ep = ranks[0].endpoints[0];
    uint8_t payload[kTermLen];
    fill_revoke_payload(payload, kKindStatus, 1u, 0u, 3u);
    std::memcpy(ep.inline_rx_buf.data() + 2u * HM_RDMA_INLINE_MAX_BYTES,
                payload, kTermLen);
    ibv_wc wc{};
    wc.qp_num = 1;
    wc.opcode = IBV_WC_RECV_RDMA_WITH_IMM;
    wc.wc_flags = IBV_WC_WITH_IMM;
    wc.imm_data = htonl(hm_rdma_tag_encode(HM_RDMA_TAG_OP_INLINE, 1u, 0u, 3u));
    wc.byte_len = kTermLen;
    ep.push(wc);
    uint8_t out[HM_RDMA_LINKS][HM_RDMA_INLINE_MAX_BYTES]{};
    const auto t0 = std::chrono::steady_clock::now();
    const auto st = hm_rdma_engine_terminal_status_recv(
        &ranks[0].engine, out, kTermLen, kAdminTimeoutNs);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
    REQUIRE(st == HM_TRANSPORT_E_RDMA_PROTOCOL);
    REQUIRE(elapsed >= 0 && elapsed < 2000);
    REQUIRE(hm_rdma_engine_health(&ranks[0].engine) == st);
}

void test_slot_layout_validation() {
    hm_rdma_engine_t e{};
    REQUIRE(hm_rdma_config_default(&e.cfg, 0) == HM_TRANSPORT_OK);
    e.cfg.slots = 4;
    e.cfg.max_payload_bytes = 4096;
    e.slot_stride = 8192;
    std::vector<uint8_t> tx(4 * 8192, 0), out(4 * 8192, 0);
    e.tx_pool = tx.data();
    e.out_pool = out.data();
    REQUIRE(hm_rdma_engine_next_seq(&e) == 0);
    void *t = nullptr, *o = nullptr;
    uint32_t in = 0, out_bytes = 0;
    REQUIRE(hm_rdma_engine_slot_layout(&e, 0, 1024, HM_RDMA_MODE_PREFILL_RS_BF16_AG,
                                       &t, &o, &in, &out_bytes) == HM_TRANSPORT_OK);
    REQUIRE(t == tx.data() && o == out.data() && in == 1024 && out_bytes == 512);
    REQUIRE(hm_rdma_engine_slot_layout(&e, 1, 1024, HM_RDMA_MODE_PREFILL_BF16_RS_AG,
                                       &t, &o, &in, &out_bytes) == HM_TRANSPORT_OK);
    REQUIRE(t == tx.data() + 8192 && o == out.data() + 8192 && in == 512 && out_bytes == 512);
    REQUIRE(hm_rdma_engine_slot_layout(&e, 5, 260, HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16,
                                       &t, &o, &in, &out_bytes) == HM_TRANSPORT_OK);
    REQUIRE(t == tx.data() + 8192 && o == out.data() + 8192 && in == 260 && out_bytes == 130);
    REQUIRE(hm_rdma_engine_slot_layout(&e, 0, 0, HM_RDMA_MODE_PREFILL_RS_BF16_AG,
                                       &t, &o, &in, &out_bytes) == HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_slot_layout(&e, 0, 1026, HM_RDMA_MODE_PREFILL_RS_BF16_AG,
                                       &t, &o, &in, &out_bytes) == HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_slot_layout(&e, 0, 4100, HM_RDMA_MODE_PREFILL_RS_BF16_AG,
                                       &t, &o, &in, &out_bytes) == HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_slot_layout(&e, 0, 1024, HM_RDMA_MODE_ENGRAM_GATHER,
                                       &t, &o, &in, &out_bytes) == HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_slot_layout(&e, 0, 1024, 99,
                                       &t, &o, &in, &out_bytes) == HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_slot_layout(&e, 0, 128, HM_RDMA_MODE_PREFILL_BF16_RS_AG,
                                       &t, &o, &in, &out_bytes) == HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_slot_layout(nullptr, 0, 1024, HM_RDMA_MODE_PREFILL_RS_BF16_AG,
                                       &t, &o, &in, &out_bytes) == HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_slot_layout(&e, 0, 1024, HM_RDMA_MODE_PREFILL_RS_BF16_AG,
                                       nullptr, &o, &in, &out_bytes) == HM_TRANSPORT_E_INVALID);
    REQUIRE(hm_rdma_engine_next_seq(nullptr) == UINT64_MAX);
    e.cfg.slots = 0;
    REQUIRE(hm_rdma_engine_slot_layout(&e, 0, 1024, HM_RDMA_MODE_PREFILL_RS_BF16_AG,
                                       &t, &o, &in, &out_bytes) == HM_TRANSPORT_E_INVALID);
}

}  // namespace

int main() {
    test_bootstrap();
    test_slot_layout_validation();
    test_ready_retirement();
    test_missing_receiver();
    for (unsigned lanes : {1u, 2u, 4u}) {
        auto ranks = std::make_unique<Rank[]>(HM_RDMA_WORLD_SIZE);
        for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) ranks[r].init(r, lanes, ranks.get());
        std::thread workers[HM_RDMA_WORLD_SIZE];
        for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            ranks[r].connect();
            workers[r] = std::thread(&Rank::run, &ranks[r]);
        }
        for (auto &w : workers) w.join();
        for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) ranks[r].check_retirement();
    }
    {
        // Reverse CQ delivery so lane 3 completes before lane 0. The pinned
        // striped path must reduce and gather chunk 3 first instead of waiting
        // for chunk 0.
        g_reverse_polls = true;
        auto ranks = std::make_unique<Rank[]>(HM_RDMA_WORLD_SIZE);
        for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) ranks[r].init(r, 4u, ranks.get());
        std::thread workers[HM_RDMA_WORLD_SIZE];
        for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) ranks[r].connect();
        for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            workers[r] = std::thread([&, r]() {
                ranks[r].run_collective(
                    max_payload, HM_RDMA_MODE_PREFILL_RS_BF16_AG);
            });
        }
        for (auto &w : workers) w.join();
        for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            REQUIRE(ranks[r].endpoints[0].first_gather_chunk == 3);
        }
        g_reverse_polls = false;
    }
    test_broadcast_bytes();
    test_broadcast_allreduce_race();
    test_allgather_bytes();
    test_allreduce_signal();
    test_terminal_status_validation();
    test_terminal_revoke_success(0, 2, "2-cycle");
    test_terminal_revoke_success(65534, 2, "tag-wrap 2-cycle");
    test_terminal_status_silent();
    test_terminal_status_stalled_send();
    test_terminal_status_malformed_length();
    test_terminal_status_bad_seq();
    std::puts("Three-rank collectives passed on 1, 2 and 4 lanes (including out-of-order chunks)");
}
