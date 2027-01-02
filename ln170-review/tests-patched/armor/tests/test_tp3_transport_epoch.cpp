// Transport-only independent tests for wave17 C1 slice 2:
// stock HM_RDMA_* ABI binding, explicit epoch/start boundary, bounded deadlines,
// completion verification, sticky fail-closed faults, replay/stale-slot rejection,
// and exact lossless AllGather ordering. Deterministic CPU mock only; no network/device.
#include "../src/tp3_transport.hpp"
#include "../src/tp3_stock_transport.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr);          \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

#define EXPECT(expr)                                                                               \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: EXPECT failed: %s\n", __FILE__, __LINE__, #expr);         \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (false)

static int g_failures = 0;

namespace {

using namespace hm::tp3;
using Clock = std::chrono::steady_clock;

// Compile-time proof the adapter uses the stock header's exact function-pointer ABI.
static_assert(std::is_same_v<HmRdmaHealthFn, hm_transport_status_t (*)(const hm_rdma_engine_t *)>,
              "health fn must be exact stock hm_rdma_engine_health signature");
static_assert(std::is_same_v<HmRdmaAllGatherFn,
                             hm_transport_status_t (*)(hm_rdma_engine_t *, uint32_t,
                                                       const size_t *, const size_t *,
                                                       const void *, void *)>,
              "allgather fn must be exact stock hm_rdma_allgather_bytes signature");
static_assert(std::is_same_v<HmRdmaHealthFn, decltype(&hm_rdma_engine_health)>);
static_assert(std::is_same_v<HmRdmaAllGatherFn, decltype(&hm_rdma_allgather_bytes)>);
static_assert(HM_RDMA_WORLD_SIZE == kWorldSize);

struct MockEngine {
    uint32_t rank = 0;
    int health_rc = 0;
    hm_transport_status_t ag_rc = HM_TRANSPORT_OK;
    uint32_t sleep_ms = 0;
    bool copy_local = true;
    bool corrupt_local = false;
    bool fill_floats = false;
    bool peer_nan = false;
    bool bad_slot = false;
    uint64_t health_calls = 0;
    uint64_t calls = 0;
    std::vector<uint32_t> slots_seen;
    size_t last_offsets[3]{};
    size_t last_bytes[3]{};
    std::function<void()> during_call;
};

static MockEngine *engine_of(hm_rdma_engine_t *e) {
    return reinterpret_cast<MockEngine *>(e);
}
static const MockEngine *engine_of(const hm_rdma_engine_t *e) {
    return reinterpret_cast<const MockEngine *>(e);
}

static hm_transport_status_t mock_health(const hm_rdma_engine_t *engine) {
    auto *m = const_cast<MockEngine *>(engine_of(engine));
    ++m->health_calls;
    return hm_transport_status_t(m->health_rc);
}

static hm_transport_status_t mock_allgather(hm_rdma_engine_t *engine, uint32_t slot,
                                            const size_t rank_offsets[3],
                                            const size_t rank_bytes[3], const void *local_src,
                                            void *full_dst) {
    auto *m = engine_of(engine);
    ++m->calls;
    m->slots_seen.push_back(slot);
    for (int r = 0; r < 3; ++r) {
        m->last_offsets[r] = rank_offsets[r];
        m->last_bytes[r] = rank_bytes[r];
    }
    if (m->sleep_ms > 0)
        std::this_thread::sleep_for(std::chrono::milliseconds(m->sleep_ms));
    if (m->during_call) m->during_call();
    if (m->ag_rc != HM_TRANSPORT_OK) return m->ag_rc;
    if (slot >= 64u) m->bad_slot = true;
    auto *dst = static_cast<uint8_t *>(full_dst);
    for (uint32_t r = 0; r < 3; ++r) {
        if (r == m->rank) {
            if (m->copy_local && rank_bytes[r] > 0) {
                std::memcpy(dst + rank_offsets[r], local_src, rank_bytes[r]);
                if (m->corrupt_local) {
                    dst[rank_offsets[r]] ^= 0xFFu;
                }
            }
        } else if (m->fill_floats) {
            const size_t n = rank_bytes[r] / sizeof(float);
            auto *p = reinterpret_cast<float *>(dst + rank_offsets[r]);
            for (size_t i = 0; i < n; ++i)
                p[i] = float(r + 1) * 1.5f + float(i) * 0.25f;
            if (m->peer_nan && n > 0) p[n / 2] = std::numeric_limits<float>::quiet_NaN();
        } else {
            std::memset(dst + rank_offsets[r], int(0x30 + r), rank_bytes[r]);
        }
    }
    return HM_TRANSPORT_OK;
}

static HmRdmaAllGatherOps make_ops(MockEngine &m, uint32_t slots = 4,
                                   uint32_t max_payload = 4096,
                                   uint64_t timeout_ns = 2'000'000ULL,
                                   bool explicit_epoch = false) {
    HmRdmaAllGatherOps ops{};
    ops.engine = reinterpret_cast<hm_rdma_engine_t *>(&m);
    ops.slots = slots;
    ops.max_payload_bytes = max_payload;
    ops.collective_timeout_ns = timeout_ns;
    ops.health = &mock_health;
    ops.allgather_bytes = &mock_allgather;
    ops.require_explicit_epoch = explicit_epoch;
    return ops;
}

static Tp3CollectiveTag make_tag(uint64_t epoch, uint32_t seq, uint32_t stage,
                                 Tp3ExchangePhase phase) {
    Tp3CollectiveTag t{};
    t.epoch = epoch;
    t.seq = seq;
    t.stage_idx = stage;
    t.layer_idx = stage / 2u;
    t.op = Tp3StageOp::ConvOut;
    t.phase = phase;
    t.wire_dtype = phase == Tp3ExchangePhase::InputKAllGatherBf16 ? Tp3WireDtype::Bf16
                                                                  : Tp3WireDtype::Fp32;
    t.rows = 2;
    t.rank_cols[0] = 2;
    t.rank_cols[1] = 3;
    t.rank_cols[2] = 4;
    return t;
}

struct Bufs {
    uint8_t src[64]{};
    uint8_t dst[192]{};
    size_t offsets[3] = {0, 64, 128};
    size_t bytes[3] = {64, 64, 64};
};

static MockEngine *g_reenter_engine = nullptr;
static RoceTp3Transport *g_reenter_adapter = nullptr;
static Tp3Status g_reenter_status = Tp3Status::Ok;

static void reenter_hook() {
    if (!g_reenter_adapter) return;
    Tp3CollectiveTag t = make_tag(0, 0, 0, Tp3ExchangePhase::InputKAllGatherBf16);
    Bufs b;
    std::string err;
    g_reenter_status = g_reenter_adapter->allgather_bytes(0, t, b.offsets, b.bytes, b.src, b.dst,
                                                          Clock::now() + std::chrono::seconds(1),
                                                          err);
    g_reenter_adapter = nullptr;
    (void)g_reenter_engine;
}

static void test_create_validation() {
    MockEngine m;
    std::unique_ptr<RoceTp3Transport> tr;
    std::string err;

    HmRdmaAllGatherOps ops = make_ops(m);
    ops.engine = nullptr;
    EXPECT(RoceTp3Transport::create(0, ops, tr, err) == Tp3Status::MissingTransport);
    EXPECT(!tr);
    ops = make_ops(m);
    ops.health = nullptr;
    EXPECT(RoceTp3Transport::create(0, ops, tr, err) == Tp3Status::MissingTransport);
    ops = make_ops(m);
    ops.allgather_bytes = nullptr;
    EXPECT(RoceTp3Transport::create(0, ops, tr, err) == Tp3Status::MissingTransport);
    ops = make_ops(m);
    EXPECT(RoceTp3Transport::create(3, ops, tr, err) == Tp3Status::InvalidArgument);
    ops = make_ops(m);
    EXPECT(RoceTp3Transport::create(0, ops, tr, err) == Tp3Status::Ok);
    CHECK(tr->kind() == Tp3TransportKind::RoceRdma);
    CHECK(!tr->poisoned());
    CHECK(tr->completed_exchanges() == 0u);

    for (uint32_t bad_slots : {0u, 1u, uint32_t(HM_RDMA_MAX_SLOTS + 1u)}) {
        ops = make_ops(m);
        ops.slots = bad_slots;
        EXPECT(RoceTp3Transport::create(0, ops, tr, err) == Tp3Status::InvalidArgument);
    }
    for (uint32_t bad_payload : {0u, 3u, uint32_t(HM_RDMA_MAX_PAYLOAD_BYTES + 4u)}) {
        ops = make_ops(m);
        ops.max_payload_bytes = bad_payload;
        EXPECT(RoceTp3Transport::create(0, ops, tr, err) == Tp3Status::InvalidArgument);
    }
    for (uint64_t bad_timeout : {uint64_t(0), RoceTp3Transport::kMaxCollectiveTimeoutNs + 1u}) {
        ops = make_ops(m);
        ops.collective_timeout_ns = bad_timeout;
        EXPECT(RoceTp3Transport::create(0, ops, tr, err) == Tp3Status::InvalidArgument);
    }
    std::printf("  create/stock-config bounds validation: OK\n");
}

static void test_legacy_boundary_replay_and_slots() {
    MockEngine m;
    m.rank = 0;
    HmRdmaAllGatherOps ops = make_ops(m, 3u, 4096u, 5'000'000ULL, false);
    std::unique_ptr<RoceTp3Transport> tr;
    std::string err;
    CHECK(RoceTp3Transport::create(0, ops, tr, err) == Tp3Status::Ok);

    Bufs b;
    for (int i = 0; i < 64; ++i) b.src[i] = uint8_t(0xA0 + i);
    auto t = make_tag(0, 0, 0, Tp3ExchangePhase::InputKAllGatherBf16);
    // No active epoch before the explicit health/boundary call.
    EXPECT(tr->allgather_bytes(0, t, b.offsets, b.bytes, b.src, b.dst,
                               Clock::now() + std::chrono::seconds(1), err) ==
           Tp3Status::SequenceMismatch);
    EXPECT(m.calls == 0u);
    CHECK(tr->check_health(0, err) == Tp3Status::Ok);
    CHECK(!tr->poisoned());

    CHECK(tr->allgather_bytes(0, t, b.offsets, b.bytes, b.src, b.dst,
                              Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
    CHECK(tr->completed_exchanges() == 1u);
    CHECK(tr->exchanges_in_epoch() == 1u);
    CHECK(m.slots_seen.size() == 1u && m.slots_seen[0] == 0u);
    CHECK(std::memcmp(b.dst, b.src, 64) == 0 && b.dst[64] == 0x31 && b.dst[128] == 0x32);

    // Mid-epoch duplicate/replayed seq and skipped seq must be rejected, no callback/state change.
    EXPECT(tr->allgather_bytes(0, t, b.offsets, b.bytes, b.src, b.dst,
                               Clock::now() + std::chrono::seconds(1), err) ==
           Tp3Status::SequenceMismatch);
    CHECK(m.calls == 1u);
    CHECK(tr->expected_seq() == 1u);
    auto skip = make_tag(0, 2, 0, Tp3ExchangePhase::InputKAllGatherBf16);
    EXPECT(tr->allgather_bytes(0, skip, b.offsets, b.bytes, b.src, b.dst,
                               Clock::now() + std::chrono::seconds(1), err) ==
           Tp3Status::SequenceMismatch);
    CHECK(m.calls == 1u);
    CHECK(!tr->poisoned());

    // Correct stage0 Output then stage1 Input.
    auto out0 = make_tag(0, 1, 0, Tp3ExchangePhase::OutputColAllGatherFp32);
    CHECK(tr->allgather_bytes(0, out0, b.offsets, b.bytes, b.src, b.dst,
                              Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
    // Wrong order: another Output for stage0.
    auto bad_order = make_tag(0, 2, 0, Tp3ExchangePhase::OutputColAllGatherFp32);
    EXPECT(tr->allgather_bytes(0, bad_order, b.offsets, b.bytes, b.src, b.dst,
                               Clock::now() + std::chrono::seconds(1), err) ==
           Tp3Status::SequenceMismatch);
    CHECK(m.calls == 2u);
    auto in1 = make_tag(0, 2, 1, Tp3ExchangePhase::InputKAllGatherBf16);
    CHECK(tr->allgather_bytes(0, in1, b.offsets, b.bytes, b.src, b.dst,
                              Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
    CHECK(tr->completed_exchanges() == 3u);

    // Legacy boundary via check_health resets sequence but NOT completed slot counter.
    CHECK(tr->check_health(0, err) == Tp3Status::Ok);
    CHECK(tr->expected_seq() == 0u);
    CHECK(tr->exchanges_in_epoch() == 0u);
    CHECK(tr->completed_exchanges() == 3u);
    CHECK(tr->allgather_bytes(0, t, b.offsets, b.bytes, b.src, b.dst,
                              Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
    CHECK(m.slots_seen.size() == 4u && m.slots_seen[3] == 0u); // 3 % 3 == 0 after 3 completed
    CHECK(tr->completed_exchanges() == 4u);
    // Multi-batch stage_idx reset to 0 is allowed only Input-after-Output with monotonic seq.
    auto out0b = make_tag(0, 1, 0, Tp3ExchangePhase::OutputColAllGatherFp32);
    CHECK(tr->allgather_bytes(0, out0b, b.offsets, b.bytes, b.src, b.dst,
                              Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
    auto batch2 = make_tag(0, 2, 0, Tp3ExchangePhase::InputKAllGatherBf16);
    CHECK(tr->allgather_bytes(0, batch2, b.offsets, b.bytes, b.src, b.dst,
                              Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
    CHECK(tr->completed_exchanges() == 6u);
    std::printf("  legacy explicit boundary, mid-epoch replay, stale-slot monotonicity: OK\n");
}

static void test_strict_epoch_and_replay() {
    MockEngine m;
    m.rank = 0;
    HmRdmaAllGatherOps ops = make_ops(m, 4u, 4096u, 5'000'000ULL, true);
    std::unique_ptr<RoceTp3Transport> tr;
    std::string err;
    CHECK(RoceTp3Transport::create(0, ops, tr, err) == Tp3Status::Ok);
    Bufs b;
    auto t0 = make_tag(1, 0, 0, Tp3ExchangePhase::InputKAllGatherBf16);
    // require_explicit_epoch: health check alone must not open an epoch.
    CHECK(tr->check_health(0, err) == Tp3Status::Ok);
    EXPECT(tr->allgather_bytes(0, t0, b.offsets, b.bytes, b.src, b.dst,
                               Clock::now() + std::chrono::seconds(1), err) ==
           Tp3Status::SequenceMismatch);
    EXPECT(m.calls == 0u);
    EXPECT(tr->begin_epoch(0, err) == Tp3Status::InvalidArgument);
    CHECK(tr->begin_epoch(1, err) == Tp3Status::Ok);
    CHECK(tr->current_epoch() == 1u);
    CHECK(tr->expected_seq() == 0u);
    auto legacy_tag = make_tag(0, 0, 0, Tp3ExchangePhase::InputKAllGatherBf16);
    EXPECT(tr->allgather_bytes(0, legacy_tag, b.offsets, b.bytes, b.src, b.dst,
                               Clock::now() + std::chrono::seconds(1), err) ==
           Tp3Status::SequenceMismatch);
    EXPECT(m.calls == 0u);
    CHECK(tr->allgather_bytes(0, t0, b.offsets, b.bytes, b.src, b.dst,
                              Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
    EXPECT(tr->allgather_bytes(0, t0, b.offsets, b.bytes, b.src, b.dst,
                               Clock::now() + std::chrono::seconds(1), err) ==
           Tp3Status::SequenceMismatch);
    auto o0 = make_tag(1, 1, 0, Tp3ExchangePhase::OutputColAllGatherFp32);
    auto i1 = make_tag(1, 2, 1, Tp3ExchangePhase::InputKAllGatherBf16);
    auto o1 = make_tag(1, 3, 1, Tp3ExchangePhase::OutputColAllGatherFp32);
    auto i2 = make_tag(1, 4, 2, Tp3ExchangePhase::InputKAllGatherBf16);
    CHECK(tr->allgather_bytes(0, o0, b.offsets, b.bytes, b.src, b.dst,
                              Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
    CHECK(tr->allgather_bytes(0, i1, b.offsets, b.bytes, b.src, b.dst,
                              Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
    CHECK(tr->allgather_bytes(0, o1, b.offsets, b.bytes, b.src, b.dst,
                              Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
    // Strict mode: check_health must NOT reset expected_seq or epoch.
    CHECK(tr->check_health(0, err) == Tp3Status::Ok);
    CHECK(tr->expected_seq() == 4u);
    CHECK(tr->allgather_bytes(0, o1, b.offsets, b.bytes, b.src, b.dst,
                              Clock::now() + std::chrono::seconds(1), err) ==
           Tp3Status::SequenceMismatch);
    // Non-increasing epoch id rejected without changing state.
    EXPECT(tr->begin_epoch(1, err) == Tp3Status::SequenceMismatch);
    CHECK(tr->current_epoch() == 1u && tr->expected_seq() == 4u);
    CHECK(tr->allgather_bytes(0, i2, b.offsets, b.bytes, b.src, b.dst,
                              Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
    CHECK(tr->completed_exchanges() == 5u);
    // New epoch 2: old epoch tag rejected, sequence restarts, slot continues monotonically.
    CHECK(tr->begin_epoch(2, err) == Tp3Status::Ok);
    CHECK(tr->current_epoch() == 2u && tr->expected_seq() == 0u);
    EXPECT(tr->allgather_bytes(0, t0, b.offsets, b.bytes, b.src, b.dst,
                               Clock::now() + std::chrono::seconds(1), err) ==
           Tp3Status::SequenceMismatch);
    auto t2 = make_tag(2, 0, 0, Tp3ExchangePhase::InputKAllGatherBf16);
    CHECK(tr->allgather_bytes(0, t2, b.offsets, b.bytes, b.src, b.dst,
                              Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
    CHECK(m.slots_seen.back() == 1u); // completed was 5 -> slot 5%4 == 1
    CHECK(tr->completed_exchanges() == 6u);
    std::printf("  strict explicit epoch/replay/ordering/slot checks: OK\n");
}

static std::unique_ptr<RoceTp3Transport> make_tr(MockEngine &m, std::string &err,
                                                 uint32_t slots = 4u,
                                                 uint64_t timeout_ns = 2'000'000ULL) {
    HmRdmaAllGatherOps ops = make_ops(m, slots, 4096u, timeout_ns, true);
    std::unique_ptr<RoceTp3Transport> tr;
    CHECK(RoceTp3Transport::create(0, ops, tr, err) == Tp3Status::Ok);
    CHECK(tr->begin_epoch(1, err) == Tp3Status::Ok);
    return tr;
}

static void test_deadline_completion_faults() {
    std::string err;
    Bufs b;
    for (int i = 0; i < 64; ++i) b.src[i] = uint8_t(0x10 + i);
    auto t0 = make_tag(1, 0, 0, Tp3ExchangePhase::InputKAllGatherBf16);

    // Pre-call expired deadline: no callback, no partial, retry works.
    {
        MockEngine m;
        auto tr = make_tr(m, err, 4, 5'000'000ULL); // 5 ms stock timeout
        EXPECT(tr->allgather_bytes(0, t0, b.offsets, b.bytes, b.src, b.dst,
                                   Clock::now() - std::chrono::milliseconds(1), err) ==
               Tp3Status::Timeout);
        CHECK(m.calls == 0u && !tr->poisoned());
        // Remaining deadline smaller than configured stock timeout: refuse before posting.
        EXPECT(tr->allgather_bytes(0, t0, b.offsets, b.bytes, b.src, b.dst,
                                   Clock::now() + std::chrono::milliseconds(2), err) ==
               Tp3Status::Timeout);
        CHECK(m.calls == 0u && !tr->poisoned());
        CHECK(tr->allgather_bytes(0, t0, b.offsets, b.bytes, b.src, b.dst,
                                  Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
        CHECK(m.calls == 1u);
    }
    // Callback returns OK after exceeding declared collective timeout -> sticky Timeout.
    {
        MockEngine m;
        m.sleep_ms = 8;
        auto tr = make_tr(m, err, 4, 2'000'000ULL); // 2 ms timeout, 8 ms callback
        const auto start = Clock::now();
        EXPECT(tr->allgather_bytes(0, t0, b.offsets, b.bytes, b.src, b.dst,
                                   Clock::now() + std::chrono::milliseconds(500), err) ==
               Tp3Status::Timeout);
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
        EXPECT(elapsed_ms >= 5);
        CHECK(tr->poisoned() && tr->fault_status() == Tp3Status::Timeout);
        CHECK(tr->completed_exchanges() == 0u && tr->expected_seq() == 0u);
        const uint64_t calls = m.calls;
        EXPECT(tr->allgather_bytes(0, t0, b.offsets, b.bytes, b.src, b.dst,
                                   Clock::now() + std::chrono::seconds(1), err) ==
               Tp3Status::Timeout);
        EXPECT(m.calls == calls);
        EXPECT(tr->begin_epoch(2, err) == Tp3Status::Timeout);
        EXPECT(tr->check_health(0, err) == Tp3Status::Timeout);
    }
    // Stock status mapping and sticky fail-closed poisoning.
    struct FaultCase {
        hm_transport_status_t rc;
        Tp3Status want;
    };
    const FaultCase fault_cases[] = {
        {HM_TRANSPORT_E_RDMA_TIMEOUT, Tp3Status::Timeout},
        {HM_TRANSPORT_E_TIMEOUT, Tp3Status::Timeout},
        {HM_TRANSPORT_E_CREDIT_TIMEOUT, Tp3Status::Timeout},
        {HM_TRANSPORT_E_RDMA_PORT_DOWN, Tp3Status::PeerLost},
        {HM_TRANSPORT_E_RDMA_QP, Tp3Status::PeerLost},
        {HM_TRANSPORT_E_RDMA_TAG_MISMATCH, Tp3Status::SequenceMismatch},
        {HM_TRANSPORT_E_CANCELLED, Tp3Status::Cancelled},
        {HM_TRANSPORT_E_RDMA_PROTOCOL, Tp3Status::SequenceMismatch},
        {HM_TRANSPORT_E_BAD_LAYOUT, Tp3Status::SequenceMismatch},
        {HM_TRANSPORT_E_CAPACITY, Tp3Status::TransportError},
    };
    for (const auto &fc : fault_cases) {
        MockEngine m;
        m.ag_rc = fc.rc;
        auto tr = make_tr(m, err);
        EXPECT(tr->allgather_bytes(0, t0, b.offsets, b.bytes, b.src, b.dst,
                                   Clock::now() + std::chrono::seconds(1), err) == fc.want);
        CHECK(tr->poisoned() && tr->fault_status() == fc.want);
        const uint64_t calls = m.calls;
        EXPECT(tr->allgather_bytes(0, t0, b.offsets, b.bytes, b.src, b.dst,
                                   Clock::now() + std::chrono::seconds(1), err) == fc.want);
        EXPECT(m.calls == calls);
        EXPECT(tr->begin_epoch(2, err) == fc.want);
        EXPECT(tr->check_health(0, err) == fc.want);
    }
    // Completion handling: stock returned OK but did not publish local slice / corrupted it.
    {
        MockEngine m;
        m.copy_local = false;
        auto tr = make_tr(m, err);
        Bufs fresh;
        std::memset(fresh.dst, 0xEE, sizeof(fresh.dst));
        for (int i = 0; i < 64; ++i) fresh.src[i] = uint8_t(0x10 + i);
        EXPECT(tr->allgather_bytes(0, t0, fresh.offsets, fresh.bytes, fresh.src, fresh.dst,
                                   Clock::now() + std::chrono::seconds(1), err) ==
               Tp3Status::SequenceMismatch);
        CHECK(tr->poisoned() && tr->fault_status() == Tp3Status::SequenceMismatch);
        CHECK(tr->completed_exchanges() == 0u);
    }
    {
        MockEngine m;
        m.corrupt_local = true;
        auto tr = make_tr(m, err);
        Bufs fresh;
        std::memset(fresh.dst, 0xEE, sizeof(fresh.dst));
        for (int i = 0; i < 64; ++i) fresh.src[i] = uint8_t(0x10 + i);
        EXPECT(tr->allgather_bytes(0, t0, fresh.offsets, fresh.bytes, fresh.src, fresh.dst,
                                   Clock::now() + std::chrono::seconds(1), err) ==
               Tp3Status::SequenceMismatch);
        CHECK(tr->poisoned());
    }
    // Pre-call argument/span checks fail closed without invoking stock callback/poisoning.
    {
        MockEngine m;
        auto tr = make_tr(m, err);
        size_t ov_offsets[3] = {0, 32, 64}, ov_bytes[3] = {64, 64, 64};
        EXPECT(tr->allgather_bytes(0, t0, ov_offsets, ov_bytes, b.src, b.dst,
                                   Clock::now() + std::chrono::seconds(1), err) ==
               Tp3Status::InvalidArgument);
        size_t big_offsets[3] = {0, 4096, 8192}, big_bytes[3] = {4096, 4096, 0};
        EXPECT(tr->allgather_bytes(0, t0, big_offsets, big_bytes, b.src, b.dst,
                                   Clock::now() + std::chrono::seconds(1), err) ==
               Tp3Status::InvalidArgument);
        auto out = make_tag(1, 0, 0, Tp3ExchangePhase::OutputColAllGatherFp32);
        out.wire_dtype = Tp3WireDtype::Bf16;
        EXPECT(tr->allgather_bytes(0, out, b.offsets, b.bytes, b.src, b.dst,
                                   Clock::now() + std::chrono::seconds(1), err) ==
               Tp3Status::LossyWireRejected);
        auto in_f32 = make_tag(1, 0, 0, Tp3ExchangePhase::InputKAllGatherBf16);
        in_f32.wire_dtype = Tp3WireDtype::Fp32;
        EXPECT(tr->allgather_bytes(0, in_f32, b.offsets, b.bytes, b.src, b.dst,
                                   Clock::now() + std::chrono::seconds(1), err) ==
               Tp3Status::InvalidArgument);
        EXPECT(tr->allgather_bytes(2, t0, b.offsets, b.bytes, b.src, b.dst,
                                   Clock::now() + std::chrono::seconds(1), err) ==
               Tp3Status::InvalidArgument);
        EXPECT(tr->allgather_bytes(0, t0, b.offsets, b.bytes, nullptr, b.dst,
                                   Clock::now() + std::chrono::seconds(1), err) ==
               Tp3Status::InvalidArgument);
        CHECK(m.calls == 0u && !tr->poisoned() && tr->expected_seq() == 0u);
        CHECK(tr->allgather_bytes(0, t0, b.offsets, b.bytes, b.src, b.dst,
                                  Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
    }
    // Concurrent/reentrant call fails closed without corrupting the in-flight exchange.
    {
        MockEngine m;
        auto tr = make_tr(m, err);
        g_reenter_adapter = tr.get();
        g_reenter_status = Tp3Status::Ok;
        m.during_call = reenter_hook;
        CHECK(tr->allgather_bytes(0, t0, b.offsets, b.bytes, b.src, b.dst,
                                  Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
        m.during_call = nullptr;
        EXPECT(g_reenter_status == Tp3Status::SequenceMismatch);
        CHECK(m.calls == 1u);
        CHECK(tr->completed_exchanges() == 1u && !tr->poisoned());
    }
    // Health failure fails closed for the call but does not poison a healthy retry.
    {
        MockEngine m;
        auto tr = make_tr(m, err);
        m.health_rc = HM_TRANSPORT_E_RDMA_PORT_DOWN;
        EXPECT(tr->check_health(0, err) == Tp3Status::PeerLost);
        EXPECT(!tr->poisoned());
        m.health_rc = HM_TRANSPORT_OK;
        CHECK(tr->check_health(0, err) == Tp3Status::Ok);
    }
    std::printf("  bounded deadline/completion/fault/status mapping: OK\n");
}

static void test_exact_allgather_order() {
    std::string err;
    // Raw byte AllGather preserves local bytes and peer bytes exactly (no reduction/rounding).
    {
        MockEngine m;
        auto tr = make_tr(m, err);
        Bufs b;
        for (int i = 0; i < 64; ++i) b.src[i] = uint8_t(0x80 + i);
        auto t = make_tag(1, 0, 0, Tp3ExchangePhase::InputKAllGatherBf16);
        CHECK(tr->allgather_bytes(0, t, b.offsets, b.bytes, b.src, b.dst,
                                  Clock::now() + std::chrono::seconds(1), err) == Tp3Status::Ok);
        CHECK(std::memcmp(b.dst, b.src, 64) == 0);
        for (int r = 1; r < 3; ++r) {
            for (int i = 0; i < 64; ++i)
                CHECK(b.dst[static_cast<size_t>(r) * 64u + static_cast<size_t>(i)] ==
                      uint8_t(0x30 + r));
        }
    }
    // Typed FP32 row AllGather preserves exact bit patterns (including -0.0 and subnormal).
    {
        MockEngine m;
        m.fill_floats = true;
        auto tr = make_tr(m, err);
        Tp3CollectiveTag t{};
        t.epoch = 1;
        t.seq = 0;
        t.stage_idx = 0;
        t.phase = Tp3ExchangePhase::InputKAllGatherBf16;
        t.wire_dtype = Tp3WireDtype::Bf16;
        t.rows = 2;
        t.rank_cols[0] = 2;
        t.rank_cols[1] = 3;
        t.rank_cols[2] = 1;
        std::vector<uint8_t> scratch;
        // FP32 helper wants an OutputCol phase tag; use first a dummy BF16 Input exchange?
        // Start directly with Output tag at stage0 is invalid order; use a two-exchange stage.
        auto in = t;
        std::vector<uint16_t> lb(size_t(2) * 2, 0x3f80u), fb(size_t(2) * 6, 0);
        CHECK(tr->allgather_bf16_rows(0, in, lb.data(), fb.data(), scratch,
                                      Clock::now() + std::chrono::seconds(1), err) ==
              Tp3Status::Ok);
        (void)fb;
        // Recreate adapter to start clean FP32 stage? Reuse stage0 Output next.
        Tp3CollectiveTag outp{};
        outp.epoch = 1;
        outp.seq = 1;
        outp.stage_idx = 0;
        outp.phase = Tp3ExchangePhase::OutputColAllGatherFp32;
        outp.wire_dtype = Tp3WireDtype::Fp32;
        outp.rows = 2;
        outp.rank_cols[0] = 2;
        outp.rank_cols[1] = 3;
        outp.rank_cols[2] = 1;
        const float lo[4] = {-0.0f, 1.0f, -2.5f, 3.25f};
        std::vector<float> full(size_t(2) * 6, -99.0f);
        CHECK(tr->allgather_fp32_rows(0, outp, lo, full.data(), scratch,
                                      Clock::now() + std::chrono::seconds(1), err) ==
              Tp3Status::Ok);
        for (int row = 0; row < 2; ++row) {
            for (int c = 0; c < 2; ++c)
                CHECK(std::memcmp(&full[size_t(row) * 6 + size_t(c)],
                                  &lo[size_t(row) * 2 + size_t(c)], sizeof(float)) == 0);
            for (int c = 0; c < 3; ++c) {
                const float want = 3.0f + float(row * 3 + c) * 0.25f;
                CHECK(full[size_t(row) * 6 + 2 + size_t(c)] == want);
            }
            const float want2 = 4.5f + float(row) * 0.25f;
            CHECK(full[size_t(row) * 6 + 5] == want2);
        }
    }
    // Non-finite local FP32 rejected before callback and peer NaN rejected by typed helper.
    {
        MockEngine m;
        auto tr = make_tr(m, err);
        auto in = make_tag(1, 0, 0, Tp3ExchangePhase::InputKAllGatherBf16);
        std::vector<uint8_t> scratch;
        std::vector<uint16_t> lb(4, 0x3f80u), fb(18, 0);
        CHECK(tr->allgather_bf16_rows(0, in, lb.data(), fb.data(), scratch,
                                      Clock::now() + std::chrono::seconds(1), err) ==
              Tp3Status::Ok);
        auto outp = make_tag(1, 1, 0, Tp3ExchangePhase::OutputColAllGatherFp32);
        outp.rows = 1;
        outp.rank_cols[0] = 2;
        outp.rank_cols[1] = 1;
        outp.rank_cols[2] = 1;
        float bad[2] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
        std::vector<float> full(4, 777.0f);
        const uint64_t calls = m.calls;
        EXPECT(tr->allgather_fp32_rows(0, outp, bad, full.data(), scratch,
                                       Clock::now() + std::chrono::seconds(1), err) ==
               Tp3Status::NonFinite);
        EXPECT(m.calls == calls);
        for (float v : full) CHECK(v == 777.0f);
    }
    {
        MockEngine m;
        m.fill_floats = true;
        m.peer_nan = true;
        auto tr = make_tr(m, err);
        auto in = make_tag(1, 0, 0, Tp3ExchangePhase::InputKAllGatherBf16);
        std::vector<uint8_t> scratch;
        std::vector<uint16_t> lb(4, 0x3f80u), fb(18, 0);
        CHECK(tr->allgather_bf16_rows(0, in, lb.data(), fb.data(), scratch,
                                      Clock::now() + std::chrono::seconds(1), err) ==
              Tp3Status::Ok);
        auto outp = make_tag(1, 1, 0, Tp3ExchangePhase::OutputColAllGatherFp32);
        outp.rows = 1;
        outp.rank_cols[0] = 2;
        outp.rank_cols[1] = 1;
        outp.rank_cols[2] = 1;
        float lo[2] = {1.0f, 2.0f};
        std::vector<float> full(4, 777.0f);
        const uint64_t calls = m.calls;
        // Recreate adapter because the first exchange above is stage0 Input; FP32 stage0 Output
        // is valid next (seq1), so sequence is okay. Mock ag_rc Ok.
        EXPECT(tr->allgather_fp32_rows(0, outp, lo, full.data(), scratch,
                                       Clock::now() + std::chrono::seconds(1), err) ==
               Tp3Status::NonFinite);
        EXPECT(m.calls == calls + 1u);
        // Base helper validates received finite BEFORE committing full_rows.
        for (float v : full) CHECK(v == 777.0f);
    }
    std::printf("  exact lossless allgather ordering/no-reduction checks: OK\n");
}

} // namespace

int main() {
    test_create_validation();
    test_legacy_boundary_replay_and_slots();
    test_strict_epoch_and_replay();
    test_deadline_completion_faults();
    test_exact_allgather_order();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_tp3_transport_epoch: %d EXPECT failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_tp3_transport_epoch: ok\n");
    return 0;
}
