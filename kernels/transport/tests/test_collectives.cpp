// Run the real acquire, send, CQ, reduction and slot reuse paths. Only the
// verbs provider is simulated, with independent queues for both peer links.
#include "../src/rdma_runtime.hpp"

#include <arpa/inet.h>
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

struct Endpoint {
    std::mutex mutex;
    std::deque<ibv_wc> completions;
    ibv_cq cq{};
    ibv_qp qp[HM_RDMA_MAX_LANES]{};
    ibv_mr tx{}, dummy{}, out[slots]{}, rx[slots]{};
    uint64_t last_gather[HM_RDMA_MAX_LANES][slots]{};
    Endpoint *remote = nullptr;
    hm_rdma_engine_t *engine = nullptr;
    std::vector<uint8_t> input = std::vector<uint8_t>(pool_bytes);
    std::vector<ibv_wc> deferred;
    int link_index = 0;
    int first_gather_chunk = -1;

    void push(ibv_wc wc) {
        std::lock_guard<std::mutex> lock(mutex);
        completions.push_back(wc);
    }

    static int poll(ibv_cq *cq, int n, ibv_wc *wc) {
        auto &ep = *static_cast<Endpoint *>(cq->cq_context);
        std::lock_guard<std::mutex> lock(ep.mutex);
        int count = 0;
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
            REQUIRE(slot < slots && seq == uint16_t(ep.engine->next_seq));
            const bool gather = op == HM_RDMA_TAG_OP_PHASE2;
            REQUIRE(gather || op == HM_RDMA_TAG_OP_DATA);
            if (gather && ep.link_index == 0 && ep.first_gather_chunk < 0) {
                ep.first_gather_chunk = chunk;
            }
            auto &dst = gather ? peer.out[slot] : peer.rx[slot];
            const auto &src = *wr->sg_list;
            REQUIRE(wr->wr.rdma.rkey == dst.rkey);
            REQUIRE(src.lkey == (gather ? ep.out[slot].lkey : ep.tx.lkey));
            uint64_t off = wr->wr.rdma.remote_addr - reinterpret_cast<uint64_t>(dst.addr);
            REQUIRE(off < max_payload && src.length <= max_payload - off);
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
            ibv_wc wc{};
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
                peer.push(wc);
            }
            if (wr->send_flags & IBV_SEND_SIGNALED) {
                wc.opcode = IBV_WC_RDMA_WRITE;
                wc.wr_id = wr->wr_id;
                ep.push(wc);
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
        hm_rdma_collective_t c{};
        REQUIRE(hm_rdma_engine_acquire_ex(&engine, bytes, mode, 0, 0, 0, &c) == HM_TRANSPORT_OK);
        REQUIRE(c.slot == c.seq % slots && !c.result);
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
        REQUIRE(c.result == out.data() + c.slot * stride);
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

}  // namespace

int main() {
    test_bootstrap();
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
    std::puts("Three-rank collectives passed on 1, 2 and 4 lanes (including out-of-order chunks)");
}
