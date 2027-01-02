// d171 CPU discriminating harness for y17 greedy DSpine2 tail gather.
// Actual candidate headers + actual Engine layout + actual collectives.o host fns,
// simulated 3-rank allgather/inline fabric, single-core CPU shard-kernel model.
#include "runtime_internal.hpp"
#include "dspine2_greedy_tail_engine.hpp"
#include <hip/hip_runtime.h>
#include <new>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
#include <string>
#include <functional>
#include <algorithm>
#include <memory>

using namespace hmrt;

static int g_fail = 0, g_checks = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_fail; \
    std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } while (0)

static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float bf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// transport/src/reduce3.hpp scalar path mirror
static float stock_rank_add(float a, float b) { return a != a ? a + a : a + b; }
static float stock_reduce3(float a, float b, float c) {
    return stock_rank_add(stock_rank_add(a, b), c);
}
// dspine2_select_token greedy branch mirror (dspine2.cpp:324-352)
static bool greedy_select(const uint32_t *ids, const float *scores, uint32_t k, uint32_t &tok) {
    uint32_t best_id = UINT32_MAX;
    float best_v = -INFINITY;
    for (uint32_t i = 0; i < k; ++i) {
        if (ids[i] >= uint32_t(kVocab) || !std::isfinite(scores[i])) continue;
        if (best_id == UINT32_MAX || scores[i] > best_v ||
            (scores[i] == best_v && ids[i] < best_id)) {
            best_v = scores[i];
            best_id = ids[i];
        }
    }
    if (best_id >= uint32_t(kVocab)) return false;
    tok = best_id;
    return true;
}

// ---------- simulated fabric / HIP ----------
struct Sim {
    int n = 3;
    std::mutex m;
    std::condition_variable cv;
    int arrived = 0, gen = 0;
    void barrier() {
        std::unique_lock<std::mutex> lk(m);
        int g = gen;
        if (++arrived == n) { arrived = 0; ++gen; cv.notify_all(); }
        else cv.wait(lk, [&] { return gen != g; });
    }

    uint8_t ex_local[3][HM_RDMA_INLINE_MAX_BYTES]{};
    uint32_t ex_len[3]{};
    uint32_t ex_calls[3]{};
    hm_transport_status_t ex_status[3]{HM_TRANSPORT_OK, HM_TRANSPORT_OK, HM_TRANSPORT_OK};
    std::function<void(int, uint8_t *, uint32_t)> corrupt_ex;

    const void *g_src[3]{};
    void *g_dst[3]{};
    size_t g_off[3]{}, g_bytes[3]{};
    uint32_t g_calls[3]{};
    uint64_t g_wire_out[3]{};
    uint64_t g_bytes_rank[3]{};
    size_t max_payload = 4096u * 5120u * 4u;
    hm_transport_status_t g_status = HM_TRANSPORT_OK;

    std::vector<void *> sync_streams;
    void *fail_sync_stream = nullptr;
    std::function<void(void *)> on_sync;
    uint32_t peek_calls = 0;
    uint64_t signal_calls = 0;
    uint64_t flag_written_seq = 0;
    void reset_counts() {
        for (int i = 0; i < 3; ++i) { ex_calls[i] = 0; g_calls[i] = 0; g_wire_out[i] = 0; g_bytes_rank[i] = 0; }
        sync_streams.clear();
        peek_calls = 0;
        signal_calls = 0;
        flag_written_seq = 0;
    }
};
static Sim *g_sim = nullptr;
thread_local int t_sim_rank = 0;

namespace hmrt {
thread_local void *g_tls_stream = nullptr;
namespace ops {
void *current_stream() { return g_tls_stream; }
bool signal_seq(void *, uint64_t *flag, uint64_t seq, const uint32_t *, uint32_t *) {
    *flag = seq;
    if (g_sim) { g_sim->signal_calls++; g_sim->flag_written_seq = seq; }
    return true;
}
} // namespace ops

void EngramPrefetch::stop() {}
hm_engine_status_t CpProgram::progress(Engine &) { return HM_ENGINE_OK; }
} // namespace hmrt

extern "C" hm_transport_status_t hm_rdma_engine_exchange_inline(
    hm_rdma_engine_t *engine, hm_rdma_inline_exchange_t *ex, uint64_t) {
    Sim &s = *g_sim;
    uintptr_t addr = reinterpret_cast<uintptr_t>(engine);
    int me = (addr >= 0x1000 && (addr - 0x1000) < 0x300) ? int((addr - 0x1000) / 0x100) : t_sim_rank;
    if (me < 0 || me >= 3) return HM_TRANSPORT_E_INVALID;
    if (ex->length == 0 || ex->length > HM_RDMA_INLINE_MAX_BYTES) return HM_TRANSPORT_E_INVALID;
    std::memset(s.ex_local[me], 0, HM_RDMA_INLINE_MAX_BYTES);
    std::memcpy(s.ex_local[me], ex->local, ex->length);
    s.ex_len[me] = ex->length;
    if (s.corrupt_ex) s.corrupt_ex(me, s.ex_local[me], ex->length);
    ++s.ex_calls[me];
    s.barrier();
    if (s.ex_len[0] != s.ex_len[1] || s.ex_len[0] != s.ex_len[2]) {
        s.barrier();
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    std::memset(ex->peer, 0, sizeof(ex->peer));
    for (int r = 0; r < 3; ++r) {
        if (r == me) continue;
        // link table is per-rank: rank0 {1->0,2->1}, rank1 {0->0,2->1}, rank2 {0->0,1->1}
        int link = (r < me) ? r : (r - 1);
        std::memcpy(ex->peer[link], s.ex_local[r], ex->length);
    }
    const hm_transport_status_t st = s.ex_status[me];
    s.barrier();
    return st;
}

extern "C" hm_transport_status_t hm_rdma_allgather_bytes(
    hm_rdma_engine_t *, uint32_t slot,
    const size_t rank_offsets[HM_RDMA_WORLD_SIZE],
    const size_t rank_bytes[HM_RDMA_WORLD_SIZE],
    const void *local_src, void *full_dst) {
    Sim &s = *g_sim;
    const int me = t_sim_rank;
    hm_transport_status_t st = HM_TRANSPORT_OK;
    if (!rank_offsets || !rank_bytes || !full_dst || slot != 0) st = HM_TRANSPORT_E_INVALID;
    if (st == HM_TRANSPORT_OK) {
        if (rank_bytes[me] > 0 && local_src == nullptr) st = HM_TRANSPORT_E_INVALID;
        uint64_t total = 0;
        size_t ends[3]{};
        for (int r = 0; r < 3; ++r) {
            if (rank_bytes[r] > s.max_payload || rank_offsets[r] > s.max_payload ||
                rank_offsets[r] > UINT64_MAX - rank_bytes[r]) st = HM_TRANSPORT_E_CAPACITY;
            ends[r] = rank_offsets[r] + rank_bytes[r];
            if (ends[r] > s.max_payload) st = HM_TRANSPORT_E_CAPACITY;
            total += rank_bytes[r];
        }
        for (int a = 0; a < 3; ++a) {
            if (!rank_bytes[a]) continue;
            for (int b = a + 1; b < 3; ++b) {
                if (!rank_bytes[b]) continue;
                if (rank_offsets[a] < ends[b] && rank_offsets[b] < ends[a])
                    st = HM_TRANSPORT_E_INVALID;
            }
        }
        if (total > s.max_payload) st = HM_TRANSPORT_E_CAPACITY;
    }
    for (int r = 0; r < 3; ++r) {
        s.g_off[r] = rank_offsets ? rank_offsets[r] : 0;
        s.g_bytes[r] = rank_bytes ? rank_bytes[r] : 0;
    }
    if (me >= 0 && me < 3) {
        s.g_src[me] = local_src;
        s.g_dst[me] = full_dst;
        ++s.g_calls[me];
        if (rank_bytes) s.g_bytes_rank[me] = rank_bytes[me];
    }
    s.barrier();
    // total 0 -> transport early-returns without writing; nonzero -> verify all peer src present.
    size_t total_bytes = 0;
    for (int r = 0; r < 3; ++r) total_bytes += s.g_bytes[r];
    if (st == HM_TRANSPORT_OK && s.g_status == HM_TRANSPORT_OK && total_bytes > 0) {
        uint8_t *dst = static_cast<uint8_t *>(full_dst);
        for (int r = 0; r < 3; ++r) {
            const size_t nb = s.g_bytes[r];
            if (!nb) continue;
            if (!s.g_src[r]) { st = HM_TRANSPORT_E_INVALID; continue; }
            if (static_cast<const uint8_t *>(s.g_src[r]) != dst + s.g_off[r])
                std::memcpy(dst + s.g_off[r], s.g_src[r], nb);
        }
        if (me >= 0 && me < 3) s.g_wire_out[me] += 2u * s.g_bytes_rank[me];
    } else if (s.g_status != HM_TRANSPORT_OK) {
        st = s.g_status;
    } else if (total_bytes > 0) {
        for (int r = 0; r < 3; ++r)
            if (s.g_bytes[r] && !s.g_src[r]) st = HM_TRANSPORT_E_INVALID;
    }
    s.barrier();
    return st;
}

extern "C" uint32_t hm_rdma_engine_peek_slot(const hm_rdma_engine_t *) {
    if (g_sim) ++g_sim->peek_calls;
    return UINT32_MAX;
}
extern "C" {
hm_transport_status_t hm_rdma_engine_acquire_ex(
    hm_rdma_engine_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, hm_rdma_collective_t *) {
    return HM_TRANSPORT_E_INVALID;
}
hm_transport_status_t hm_rdma_engine_allreduce(hm_rdma_engine_t *, hm_rdma_collective_t *) {
    return HM_TRANSPORT_E_INVALID;
}
hm_transport_status_t hm_rdma_allreduce_signal(
    hm_rdma_engine_t *, hm_rdma_collective_t *, uint64_t *, uint64_t) {
    return HM_TRANSPORT_E_INVALID;
}
const void *hm_rdma_collective_result_storage(const hm_rdma_engine_t *, const hm_rdma_collective_t *) {
    return nullptr;
}
}

extern "C" {
hipError_t hipStreamSynchronize(hipStream_t s) {
    if (g_sim) {
        g_sim->barrier(); // keep log update simple under multi-rank steps
        g_sim->sync_streams.push_back(s);
        auto hook = g_sim->on_sync;
        void *fail = g_sim->fail_sync_stream;
        const bool failed = fail && (s == fail || fail == reinterpret_cast<void *>(1));
        if (hook && !failed) hook(s);
        return failed ? 1 : hipSuccess;
    }
    return hipSuccess;
}
hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
hipError_t hipMemcpyAsync(void *d, const void *s, size_t n, hipMemcpyKind, hipStream_t) {
    if (d && s && n) std::memcpy(d, s, n);
    return hipSuccess;
}
hipError_t hipMemcpy(void *d, const void *s, size_t n, hipMemcpyKind) {
    if (d && s && n) std::memcpy(d, s, n);
    return hipSuccess;
}
hipError_t hipMemsetAsync(void *d, int v, size_t n, hipStream_t) {
    if (d && n) std::memset(d, v, n);
    return hipSuccess;
}
} // extern C

// ---------- engine helpers ----------
struct RankEng {
    Engine *e;
    std::vector<float> dense; // local kernel output / step_scores_pin
    RankEng() : e(new Engine()), dense(kDspine2MaxScores, 0.f) {}
};
static void init_eng(RankEng &re, int rank, uint32_t off, uint32_t rows) {
    Engine &e = *re.e;
    new (&e) Engine();
    e.cfg.rank = rank;
    e.cfg.world_size = 3;
    e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(uintptr_t(0x1000 + rank * 0x100));
    e.fabric.connected = true;
    e.fabric.node_id = rank;
    for (int i = 0; i < 3; ++i) e.fabric.peer_link[i] = -1;
    const int peers[3][2] = {{1, 2}, {0, 2}, {0, 1}};
    e.fabric.peer_link[peers[rank][0]] = 0;
    e.fabric.peer_link[peers[rank][1]] = 1;
    e.rdma_zero_copy = true;
    e.pipe = nullptr;
    e.gpu_spin_sync = false;
    e.dspine2_step_scores_pin = re.dense.data();
    e.w.head_off = off;
    e.w.head_rows = rows;
    e.stream = reinterpret_cast<void *>(uintptr_t(0x10000 + rank * 0x1000));
    std::fill(re.dense.begin(), re.dense.end(), 0.f);
}
void reset_sim(Sim &s) {
    s.arrived = 0; s.gen = 0; s.n = 3;
    std::memset(s.ex_local, 0, sizeof(s.ex_local));
    std::memset(s.ex_len, 0, sizeof(s.ex_len));
    std::memset(s.ex_calls, 0, sizeof(s.ex_calls));
    for (int i = 0; i < 3; ++i) s.ex_status[i] = HM_TRANSPORT_OK;
    s.corrupt_ex = nullptr;
    std::memset(s.g_src, 0, sizeof(s.g_src));
    std::memset(s.g_dst, 0, sizeof(s.g_dst));
    std::memset(s.g_off, 0, sizeof(s.g_off));
    std::memset(s.g_bytes, 0, sizeof(s.g_bytes));
    std::memset(s.g_calls, 0, sizeof(s.g_calls));
    std::memset(s.g_wire_out, 0, sizeof(s.g_wire_out));
    std::memset(s.g_bytes_rank, 0, sizeof(s.g_bytes_rank));
    s.max_payload = 4096u * 5120u * 4u;
    s.g_status = HM_TRANSPORT_OK;
    s.sync_streams.clear();
    s.fail_sync_stream = nullptr;
    s.on_sync = nullptr;
    s.peek_calls = 0; s.signal_calls = 0; s.flag_written_seq = 0;
    g_sim = &s;
}

// Owner_of replica for independent expectations.
static int owner_ref(uint32_t id, const uint32_t off[3], const uint32_t rows[3]) {
    for (int r = 0; r < 3; ++r)
        if (id >= off[r] && id - off[r] < rows[r]) return r;
    return -1;
}
static uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// ---------- parity cases ----------
enum Pattern { P_MIX = 0, P_EDGE, P_TIES, P_ALL_UNOWNED, P_ONLY_RANK0, P_ONLY_RANK1,
               P_ONLY_RANK2, P_ONLY_UNOWNED_AND_INVALID, P_ALL_OWNED };
struct Case {
    uint32_t off[3], rows[3];
    uint32_t bs, k, j, ran_mask;
    uint8_t target_k[16];
    uint64_t seed;
    Pattern pat;
    bool compact;
};

static uint32_t pick_id(const Case &c, uint32_t b, uint32_t cc, uint32_t idx) {
    uint64_t h = mix64(c.seed ^ (uint64_t(b) * 0x9e3779b97f4a7c15ULL) ^
                       (uint64_t(cc) * 0x100000001b3ULL) ^ idx);
    auto in_shard = [&](int r, uint32_t salt) -> uint32_t {
        if (!c.rows[r]) return c.off[r];
        return c.off[r] + uint32_t(mix64(h ^ (uint64_t(r + 1) * 0x1234567ULL + salt)) % c.rows[r]);
    };
    switch (c.pat) {
    case P_EDGE:
    case P_TIES:
    case P_MIX: {
        const uint32_t m = uint32_t(h % 100u);
        if (m < 4u) return uint32_t(kVocab) + uint32_t(h % 7u); // invalid
        if (m < 8u) return UINT32_MAX;
        if (m < 14u) { // deliberate unowned id in a gap if any / huge
            uint32_t probe = c.off[0] + c.rows[0];
            for (uint32_t z = 0; z < 64u; ++z) {
                uint32_t id = (probe + z) % uint32_t(kVocab);
                if (owner_ref(id, c.off, c.rows) < 0) return id;
            }
            return uint32_t(kVocab) - 1u; // may be owned; still fine
        }
        if (c.pat == P_TIES) {
            // tiny palette so values tie often
            const uint32_t pal[8] = {
                in_shard(0, 11), in_shard(1, 12), in_shard(2, 13), in_shard(0, 14),
                in_shard(1, 15), in_shard(2, 16), in_shard(0, 17), in_shard(1, 18)};
            return pal[h % 8];
        }
        int r = int(h % 3u);
        if (h & 0x80000000ULL) r = 0; else if ((h >> 4) % 5 == 0) r = 1;
        uint32_t id = in_shard(r, cc + b);
        // occasional duplicate
        if ((h >> 8) % 17 == 0) id = in_shard(0, 99);
        return id;
    }
    case P_ALL_UNOWNED:
        return 0x40000u + uint32_t(h % 1000u);
    case P_ONLY_RANK0:
        return in_shard(0, cc);
    case P_ONLY_RANK1:
        return in_shard(1, cc);
    case P_ONLY_RANK2:
        return in_shard(2, cc);
    case P_ONLY_UNOWNED_AND_INVALID:
        return (h & 1) ? uint32_t(kVocab) + 1u : 0x50000u + uint32_t(h % 50u);
    case P_ALL_OWNED:
        return in_shard(int(h % 3u), cc + b);
    }
    return 0;
}
static float dot_val(const Case &c, int rank, uint32_t b, uint32_t cc) {
    uint64_t h = mix64(c.seed ^ 0x5555ULL ^ (uint64_t(rank) << 40) ^
                       (uint64_t(b) << 20) ^ cc);
    if (c.pat == P_EDGE) {
        switch (h % 12u) {
        case 0: return -0.0f;
        case 1: return +0.0f;
        case 2: return INFINITY;
        case 3: return -INFINITY;
        case 4: return bf(0x7fc00001u);      // qNaN
        case 5: return bf(0x7f800001u);      // sNaN
        case 6: return bf(0xffc12345u);      // -NaN payload
        case 7: return bf(0x00000001u);      // subnormal
        case 8: return -bf(0x00000001u);
        default: break;
        }
    }
    if (c.pat == P_TIES) {
        // common values incl equal +0/-0 and small ints
        const float vals[6] = {0.0f, -0.0f, 1.0f, 1.0f, 2.5f, -1.5f};
        return vals[h % 6u];
    }
    int32_t iv = int32_t(h % 4001u) - 2000;
    return float(iv) / 32.0f;
}

static void build_case(const Case &c, std::vector<uint32_t> ids[3], std::vector<float> dense[3]) {
    const size_t n = size_t(c.bs) * c.k;
    for (int r = 0; r < 3; ++r) { ids[r].resize(n); dense[r].assign(n, 0.f); }
    for (uint32_t b = 0; b < c.bs; ++b) {
        for (uint32_t cc = 0; cc < c.k; ++cc) {
            const uint32_t id = pick_id(c, b, cc, 0);
            const int own = id < uint32_t(kVocab) ? owner_ref(id, c.off, c.rows) : -1;
            const bool row_comp = c.compact && (c.j >= c.target_k[b]);
            for (int r = 0; r < 3; ++r) {
                ids[r][size_t(b) * c.k + cc] = id;
                float v = 0.f;
                if (row_comp) {
                    v = 0.f;
                } else if (id >= uint32_t(kVocab)) {
                    v = -INFINITY; // both compact prefill and full kernel
                } else if (own == r) {
                    v = dot_val(c, r, b, cc);
                }
                dense[r][size_t(b) * c.k + cc] = v;
            }
        }
    }
}

struct StepRes {
    hm_engine_status_t st[3]{};
    bool owner[3]{};
    Dspine2GreedyTailPlan plan[3]{};
    float out0[kDspine2MaxScores]{};
};

static StepRes run_step(Sim &s, RankEng eng[3], const Case &c, std::vector<uint32_t> ids[3],
                        std::vector<float> dense[3], bool fill_on_sync = false) {
    s.n = 3;
    std::thread th[3];
    hm_engine_status_t st[3]{};
    bool own[3]{};
    Dspine2GreedyTailPlan plan[3]{};
    for (int r = 0; r < 3; ++r) {
        th[r] = std::thread([&, r] {
            t_sim_rank = r;
            g_tls_stream = eng[r].e->stream;
            if (!fill_on_sync) {
                std::memcpy(eng[r].e->dspine2_step_scores_pin, dense[r].data(),
                            size_t(c.bs) * c.k * sizeof(float));
            } else {
                for (size_t i = 0; i < size_t(c.bs) * c.k; ++i)
                    eng[r].e->dspine2_step_scores_pin[i] = 12345.0f;
            }
            st[r] = dspine2_greedy_gather_step(
                *eng[r].e, eng[0].e->dspine2_greedy_head, ids[r].data(), c.bs, c.k, c.j,
                c.ran_mask, c.target_k, eng[r].e->dspine2_step_scores_pin,
                eng[r].e->dspine2_step_scores_pin, plan[r], own[r]);
        });
    }
    // fill_on_sync hook: kernel writes per-rank dense when its producer stream is synced
    if (fill_on_sync) {
        s.on_sync = [&](void *stream) {
            for (int r = 0; r < 3; ++r)
                if (eng[r].e->stream == stream)
                    std::memcpy(eng[r].e->dspine2_step_scores_pin, dense[r].data(),
                                size_t(c.bs) * c.k * sizeof(float));
        };
    } else {
        s.on_sync = nullptr;
    }
    for (int r = 0; r < 3; ++r) th[r].join();
    s.on_sync = nullptr;
    StepRes res;
    for (int r = 0; r < 3; ++r) {
        res.st[r] = st[r]; res.owner[r] = own[r]; res.plan[r] = plan[r];
    }
    std::memcpy(res.out0, eng[0].e->dspine2_step_scores_pin,
                size_t(c.bs) * c.k * sizeof(float));
    return res;
}

static void check_parity(Sim &s, RankEng eng[3], const Case &c, const char *tag,
                         bool fill_on_sync = false) {
    std::vector<uint32_t> ids[3];
    std::vector<float> dense[3];
    build_case(c, ids, dense);
    s.reset_counts();
    StepRes res = run_step(s, eng, c, ids, dense, fill_on_sync);
    for (int r = 0; r < 3; ++r) {
        CHECK(res.st[r] == HM_ENGINE_OK, "%s rank%d status=%d", tag, r, int(res.st[r]));
        CHECK(res.owner[r] == (r == 0), "%s rank%d owner=%d", tag, r, int(res.owner[r]));
    }
    // expected counts/offsets
    uint32_t ec[3]{};
    size_t cursor = 0, eoff[3]{}, ebytes[3]{};
    for (uint32_t b = 0; b < c.bs; ++b) {
        if (!(((c.ran_mask >> b) & 1u) && c.j < c.target_k[b])) continue;
        for (uint32_t cc = 0; cc < c.k; ++cc) {
            uint32_t id = ids[0][size_t(b) * c.k + cc];
            if (id >= uint32_t(kVocab)) continue;
            int o = owner_ref(id, c.off, c.rows);
            if (o >= 0) ++ec[o];
        }
    }
    for (int r = 0; r < 3; ++r) { eoff[r] = cursor; ebytes[r] = size_t(ec[r]) * 4u; cursor += ebytes[r]; }
    for (int r = 0; r < 3; ++r) {
        for (int q = 0; q < 3; ++q) {
            CHECK(res.plan[r].count[q] == ec[q], "%s plan count r%d q%d %u vs %u", tag, r, q,
                  res.plan[r].count[q], ec[q]);
            CHECK(res.plan[r].offsets[q] == eoff[q], "%s plan off r%d q%d %zu vs %zu", tag, r, q,
                  res.plan[r].offsets[q], eoff[q]);
            CHECK(res.plan[r].bytes[q] == ebytes[q], "%s plan bytes r%d q%d %zu vs %zu", tag, r, q,
                  res.plan[r].bytes[q], ebytes[q]);
        }
        CHECK(res.plan[r].total_bytes == cursor, "%s total r%d %zu vs %zu", tag, r,
              res.plan[r].total_bytes, cursor);
        CHECK(s.g_calls[r] == (cursor ? 1u : 1u), "%s gather calls r%d=%u", tag, r, s.g_calls[r]);
    }
    // stock dense reduce3 bitwise vs candidate owner output; tokens compare
    for (uint32_t b = 0; b < c.bs; ++b) {
        const bool active = ((c.ran_mask >> b) & 1u) && c.j < c.target_k[b];
        for (uint32_t cc = 0; cc < c.k; ++cc) {
            size_t i = size_t(b) * c.k + cc;
            float exp = stock_reduce3(dense[0][i], dense[1][i], dense[2][i]);
            uint32_t got = fbits(res.out0[i]), eb = fbits(exp);
            if (active) {
                CHECK(got == eb, "%s bit mismatch b%u c%u id=%u got=%08x(%g) exp=%08x(%g) d=(%08x,%08x,%08x)",
                      tag, b, cc, ids[0][i], got, res.out0[i], eb, exp,
                      fbits(dense[0][i]), fbits(dense[1][i]), fbits(dense[2][i]));
            } else {
                CHECK(got == 0u, "%s inactive row nonzero b%u c%u got=%08x", tag, b, cc, got);
            }
        }
        if (active) {
            uint32_t tstock = 0, tgath = 0;
            bool ok1 = greedy_select(ids[0].data() + size_t(b) * c.k,
                                     nullptr, 0, tstock);
            (void)ok1;
            // build stock row scores
            std::vector<float> rowst(c.k), rowga(c.k);
            for (uint32_t cc = 0; cc < c.k; ++cc) {
                size_t i = size_t(b) * c.k + cc;
                rowst[cc] = stock_reduce3(dense[0][i], dense[1][i], dense[2][i]);
                rowga[cc] = res.out0[i];
            }
            bool s1 = greedy_select(ids[0].data() + size_t(b) * c.k, rowst.data(), c.k, tstock);
            bool s2 = greedy_select(ids[1].data() + size_t(b) * c.k, rowga.data(), c.k, tgath);
            CHECK(s1 == s2 && (!s1 || tstock == tgath), "%s token mismatch b%u s1=%d t=%u s2=%d t=%u",
                  tag, b, int(s1), tstock, int(s2), tgath);
        }
    }
    // wire: candidate each rank posts 2*bytes[r]
    uint64_t wire = 0;
    for (int r = 0; r < 3; ++r) {
        CHECK(s.g_wire_out[r] == 2u * ebytes[r], "%s wire r%d %llu vs %zu", tag, r,
              (unsigned long long)s.g_wire_out[r], 2u * ebytes[r]);
        wire += s.g_wire_out[r];
    }
    CHECK(wire == 2u * cursor, "%s total wire %llu vs %zu", tag, (unsigned long long)wire, 2u * cursor);
    // sync stream check: each rank's own stream synced, no cross stream
    int seen[3]{};
    for (void *sp : s.sync_streams)
        for (int r = 0; r < 3; ++r) if (eng[r].e->stream == sp) seen[r]++;
    for (int r = 0; r < 3; ++r)
        CHECK(seen[r] == 1, "%s sync stream count r%d=%d", tag, r, seen[r]);
    CHECK(s.sync_streams.size() == 3, "%s sync calls=%zu", tag, s.sync_streams.size());
}

// ---------- agreement helpers ----------
struct AgreeOut {
    hm_engine_status_t st[3]{};
    Dspine2GreedyHeadView view[3];
};
static AgreeOut run_agree(Sim &s, RankEng eng[3]) {
    s.n = 3;
    AgreeOut o;
    std::thread th[3];
    for (int r = 0; r < 3; ++r)
        th[r] = std::thread([&, r] {
            t_sim_rank = r;
            o.st[r] = dspine2_greedy_agree_head(*eng[r].e);
            o.view[r] = eng[r].e->dspine2_greedy_head;
        });
    for (int r = 0; r < 3; ++r) th[r].join();
    return o;
}
static void set_heads(RankEng eng[3], const uint32_t off[3], const uint32_t rows[3]) {
    for (int r = 0; r < 3; ++r) { init_eng(eng[r], r, off[r], rows[r]); }
}

// ---------- ordered-id divergence / digest ----------
static void test_ordered_ids(Sim &s, RankEng eng[3]) {
    // view with 3 disjoint shards; ids per rank are same set but ordered differently
    const uint32_t off[3] = {0, 100, 200}, rows[3] = {100, 100, 100};
    set_heads(eng, off, rows);
    Dspine2GreedyHeadView view{};
    view.off[0]=0; view.off[1]=100; view.off[2]=200;
    view.rows[0]=100; view.rows[1]=100; view.rows[2]=100;
    view.agreed = view.capable = view.valid = true;
    for (int r = 0; r < 3; ++r) eng[r].e->dspine2_greedy_head = view;

    Case c{};
    for (int r = 0; r < 3; ++r) { c.off[r] = off[r]; c.rows[r] = rows[r]; }
    c.bs = 1; c.k = 4; c.j = 1; c.ran_mask = 1; c.target_k[0] = 2; c.compact = true;
    std::vector<uint32_t> ids[3];
    std::vector<float> dense[3];
    // rank0 ids [0(owned0),100(owned1),101(owned1),102(owned1)]
    // rank1 ids [101(owned1),102(owned1),100(owned1),0(owned0)]  same counts, different order/positions
    ids[0] = {0, 100, 101, 102};
    ids[1] = {101, 102, 100, 0};
    ids[2] = {0, 100, 101, 102};
    for (int r = 0; r < 3; ++r) dense[r].assign(4, 0.f);
    const float vals[4] = {1.0f, 5.0f, 3.0f, 9.0f}; // distinct rank1 scores
    dense[0][0] = 2.0f; // id0 rank0 score
    // rank1 kernel writes own ids at its positions: pos0=101(pos),pos1=102,pos2=100
    dense[1][0] = 101.0f; dense[1][1] = 102.0f; dense[1][2] = 100.0f;
    (void)vals;
    // rank0 kernel writes id0 at pos0 -> 2; others unowned rank0 -> 0
    // stock dense reduce3 (positional) row: [2, 101, 102, 100]
    // candidate: plan count0=1,count1=3,count2=0 both; digest uses plan+view only.
    // rank1 pack order from ITS ids [101,102,100] values [101,102,100];
    // rank0 reconstruct uses ITS order positions: pos0 id0(owner0), pos1 id100(owner1)=101, pos2 id101(owner1)=102, pos3 id102(owner1)=100
    // -> for this symmetric numbering they coincide! Use asymmetric values:
    dense[1][0] = 10.0f; // id101
    dense[1][1] = 20.0f; // id102
    dense[1][2] = 30.0f; // id100
    // stock positional: pos1(id100)=rank1 dense[1]=20; pos2(id101)=30; pos3(id102)=0 (rank1 pos3 is id0 not owned)
    // candidate seq: pack [10,20,30]; owner pos1 id100=10, pos2 id101=20, pos3 id102=30 -> differs!
    s.reset_counts();
    StepRes res = run_step(s, eng, c, ids, dense, false);
    CHECK(res.st[0] == HM_ENGINE_OK && res.st[1] == HM_ENGINE_OK && res.st[2] == HM_ENGINE_OK,
          "ordered ids step status");
    CHECK(res.plan[0].count[0] == res.plan[1].count[0] && res.plan[0].count[1] == res.plan[1].count[1],
          "ordered ids same counts");
    uint32_t d0 = dspine2_greedy_layout_digest(res.plan[0], view);
    uint32_t d1 = dspine2_greedy_layout_digest(res.plan[1], view);
    CHECK(d0 == d1, "digest blind to ordered ids: %08x %08x", d0, d1);
    float stock_pos[4];
    for (int i = 0; i < 4; ++i) stock_pos[i] = stock_reduce3(dense[0][i], dense[1][i], dense[2][i]);
    // candidate out differs from stock at active positions 1,2,3
    CHECK(fbits(res.out0[1]) == fbits(10.0f) && fbits(res.out0[2]) == fbits(20.0f) &&
          fbits(res.out0[3]) == fbits(30.0f), "candidate reconstruct order");
    CHECK(fbits(res.out0[3]) != fbits(stock_pos[3]),
          "ordered-id divergence changes owner score: cand=%g stock=%g", res.out0[3], stock_pos[3]);
    // digest changes when counts/view change
    Dspine2GreedyTailPlan p2 = res.plan[0];
    p2.count[1]++; p2.total_bytes += 4;
    CHECK(dspine2_greedy_layout_digest(p2, view) != d0, "digest detects count change");
    Dspine2GreedyHeadView v2 = view; v2.rows[2]--;
    CHECK(dspine2_greedy_layout_digest(res.plan[0], v2) != d0, "digest detects view change");
    // restore canonical view
    for (int r = 0; r < 3; ++r) eng[r].e->dspine2_greedy_head = Dspine2GreedyHeadView{};
}

// ---------- main ----------
int main() {
    g_sim = nullptr;
    Sim sim;
    reset_sim(sim);
    RankEng eng[3];
    std::printf("=== T1/T2 parity matrix ===\n");
    struct HeadSet { uint32_t off[3], rows[3]; const char *name; };
    const HeadSet heads[] = {
        {{0, 43104, 86208}, {43104, 43104, 43072}, "real_head"},
        {{0, 1000, 101000}, {1000, 100000, 28280}, "nonuniform_gap"},
        {{0, 1, 3}, {1, 2, 1}, "tiny_gap"},
        {{0, 100, 300}, {100, 200, 300}, "uneven_contig"},
    };
    int case_no = 0;
    for (const auto &h : heads) {
        set_heads(eng, h.off, h.rows);
        // agree_head once
        sim.reset_counts();
        AgreeOut ao = run_agree(sim, eng);
        for (int r = 0; r < 3; ++r) {
            CHECK(ao.st[r] == HM_ENGINE_OK, "%s agree st r%d=%d", h.name, r, int(ao.st[r]));
            CHECK(ao.view[r].valid && ao.view[r].agreed && ao.view[r].capable,
                  "%s view r%d v%d a%d c%d", h.name, r, ao.view[r].valid, ao.view[r].agreed,
                  ao.view[r].capable);
            for (int q = 0; q < 3; ++q) {
                CHECK(ao.view[r].off[q] == h.off[q] && ao.view[r].rows[q] == h.rows[q],
                      "%s view bounds r%d q%d", h.name, r, q);
            }
            CHECK(sim.ex_calls[r] == 1, "%s ex_calls r%d=%u", h.name, r, sim.ex_calls[r]);
        }
        // single step cases
        for (Pattern pat : {P_MIX, P_EDGE, P_TIES}) {
            for (bool compact : {true, false}) {
                Case c{};
                for (int r = 0; r < 3; ++r) { c.off[r] = h.off[r]; c.rows[r] = h.rows[r]; }
                c.seed = 0x1000 + ++case_no;
                c.pat = pat; c.compact = compact;
                c.bs = 1 + uint32_t(case_no % 4);
                c.k = (case_no % 3 == 0) ? 37 : ((case_no % 3 == 1) ? 1024 : 1);
                c.bs = std::min<uint32_t>(c.bs, kDspine2Slots);
                if (c.k == 1024 && c.bs > 2) c.bs = 2; // keep quick
                c.j = 1 + uint32_t(case_no % 3);
                c.ran_mask = (1u << c.bs) - 1u;
                if (case_no % 5 == 0 && c.bs > 1) c.ran_mask &= (1u << (c.bs - 1u)) - 1u;
                for (uint32_t b = 0; b < c.bs; ++b)
                    c.target_k[b] = uint8_t(1u + ((case_no + b) % 7u));
                char tag[96];
                std::snprintf(tag, sizeof(tag), "%s/%d/pat%d/cmp%d/bs%u/k%u", h.name, case_no,
                              int(pat), int(compact), c.bs, c.k);
                check_parity(sim, eng, c, tag);
                // also fill-on-sync variant on a few
                if (case_no % 7 == 0) check_parity(sim, eng, c, tag, true);
            }
        }
        // max bs16 k1024 one step (worst case wire 65536, compact)
        {
            Case c{};
            for (int r = 0; r < 3; ++r) { c.off[r] = h.off[r]; c.rows[r] = h.rows[r]; }
            c.seed = 777 + h.off[0]; c.pat = P_MIX; c.compact = true;
            c.bs = 16; c.k = 1024; c.j = 1; c.ran_mask = 0xffff;
            for (int b = 0; b < 16; ++b) c.target_k[b] = 8;
            char tag[96]; std::snprintf(tag, sizeof(tag), "%s/max16k1024", h.name);
            check_parity(sim, eng, c, tag);
            // multi-step j=1..7 on same engine: stale scratch / repeated reuse
            for (uint32_t j = 1; j <= 7; ++j) {
                c.j = j; c.seed += j * 13;
                if (j == 4) { c.pat = P_TIES; }
                if (j == 5) { c.ran_mask = 0x0f0f; }
                std::snprintf(tag, sizeof(tag), "%s/max16k1024/j%u", h.name, j);
                check_parity(sim, eng, c, tag);
            }
        }
    }

    // zero-ownership / unowned / invalid patterns with gap head
    {
        const uint32_t off[3] = {0, 1, 3}, rows[3] = {1, 2, 1};
        set_heads(eng, off, rows);
        run_agree(sim, eng);
        for (Pattern pat : {P_ALL_UNOWNED, P_ONLY_RANK0, P_ONLY_RANK1, P_ONLY_RANK2,
                            P_ONLY_UNOWNED_AND_INVALID}) {
            for (uint32_t bs : {1u, 3u, 4u}) {
                Case c{};
                for (int r = 0; r < 3; ++r) { c.off[r] = off[r]; c.rows[r] = rows[r]; }
                c.seed = 0xABC + int(pat) * 31 + bs; c.pat = pat; c.compact = (bs != 4);
                c.bs = bs; c.k = 17; c.j = 1; c.ran_mask = (1u << bs) - 1u;
                if (bs == 3) c.ran_mask = 0b101;
                for (uint32_t b = 0; b < bs; ++b) c.target_k[b] = uint8_t(1 + (b % 3));
                char tag[96]; std::snprintf(tag, sizeof(tag), "zero/pat%d/bs%u", int(pat), bs);
                check_parity(sim, eng, c, tag);
            }
        }
    }

    std::printf("=== T3 agreement/eligibility ===\n");
    {
        // nonuniform + repeated calls -> 1 exchange total
        const uint32_t off[3] = {0, 1000, 101000}, rows[3] = {1000, 100000, 28280};
        set_heads(eng, off, rows);
        sim.reset_counts();
        for (int rep = 0; rep < 5; ++rep) {
            AgreeOut ao = run_agree(sim, eng);
            for (int r = 0; r < 3; ++r) {
                CHECK(ao.st[r] == HM_ENGINE_OK, "repeat%d st r%d", rep, r);
                CHECK(ao.view[r].agreed && ao.view[r].capable && ao.view[r].valid, "repeat%d ok r%d", rep, r);
                CHECK(sim.ex_calls[r] == 1, "repeat%d ex_calls r%d=%u", rep, r, sim.ex_calls[r]);
                CHECK(dspine2_greedy_gather_eligible(ao.view[r], *eng[r].e, 16, 1024), "eligible r%d", r);
            }
        }
        // eligibility false shapes / capability flags
        const Dspine2GreedyHeadView v = eng[0].e->dspine2_greedy_head;
        CHECK(!dspine2_greedy_gather_eligible(v, *eng[0].e, 0, 1024), "elig bs0");
        CHECK(!dspine2_greedy_gather_eligible(v, *eng[0].e, 17, 1024), "elig bs17");
        CHECK(!dspine2_greedy_gather_eligible(v, *eng[0].e, 1, 0), "elig k0");
        CHECK(!dspine2_greedy_gather_eligible(v, *eng[0].e, 1, 1025), "elig k1025");
        Engine &e2 = *eng[0].e;
        e2.rdma_zero_copy = false;
        CHECK(!dspine2_greedy_gather_eligible(v, e2, 1, 1024), "elig zerocopy");
        e2.rdma_zero_copy = true;
        { int dummy; e2.pipe = reinterpret_cast<PipeState*>(&dummy); }
        CHECK(!dspine2_greedy_gather_eligible(v, e2, 1, 1024), "elig pipe");
        e2.pipe = nullptr;
        e2.fabric.connected = false;
        CHECK(!dspine2_greedy_gather_eligible(v, e2, 1, 1024), "elig conn");
        e2.fabric.connected = true;
        float *save_pin = e2.dspine2_step_scores_pin;
        e2.dspine2_step_scores_pin = nullptr;
        CHECK(!dspine2_greedy_gather_eligible(v, e2, 1, 1024), "elig pin");
        e2.dspine2_step_scores_pin = save_pin;
        Dspine2GreedyHeadView vbad = v; vbad.agreed = false;
        CHECK(!dspine2_greedy_gather_eligible(vbad, *eng[0].e, 1, 1024), "elig agreed");
        vbad = v; vbad.valid = false;
        CHECK(!dspine2_greedy_gather_eligible(vbad, *eng[0].e, 1, 1024), "elig valid");
        vbad = v; vbad.capable = false;
        CHECK(!dspine2_greedy_gather_eligible(vbad, *eng[0].e, 1, 1024), "elig capable");
        // capability flip later on one rank -> protocol error on that rank, exchange skipped
        sim.reset_counts();
        eng[1].e->rdma_zero_copy = false;
        AgreeOut flip = run_agree(sim, eng);
        CHECK(flip.st[0] == HM_ENGINE_OK && flip.st[2] == HM_ENGINE_OK, "flip peers ok");
        CHECK(flip.st[1] == HM_ENGINE_E_PROTOCOL, "flip rank1 st=%d", int(flip.st[1]));
        for (int r = 0; r < 3; ++r) CHECK(sim.ex_calls[r] == 0, "flip no exchange r%d", r);
        eng[1].e->rdma_zero_copy = true;
    }
    {
        // fallback partitions: zero rows / overlap / out of range
        struct Bad { uint32_t off[3], rows[3]; const char *name; };
        const Bad bads[] = {
            {{0, 100, 200}, {100, 100, 0}, "zero_rows"},
            {{0, 50, 200}, {100, 100, 100}, "overlap"},
            {{0, 129000, 0}, {100, 500, 100}, "out_of_vocab"},
            {{0, 100, 200}, {100, 100, kVocab}, "overflow_rows"},
        };
        for (const auto &b : bads) {
            set_heads(eng, b.off, b.rows);
            sim.reset_counts();
            AgreeOut ao = run_agree(sim, eng);
            for (int r = 0; r < 3; ++r) {
                CHECK(ao.st[r] == HM_ENGINE_OK, "%s st r%d=%d", b.name, r, int(ao.st[r]));
                CHECK(ao.view[r].valid && !ao.view[r].agreed, "%s agreed r%d=%d", b.name, r,
                      int(ao.view[r].agreed));
                CHECK(!dspine2_greedy_gather_eligible(ao.view[r], *eng[r].e, 4, 1024),
                      "%s not eligible r%d", b.name, r);
                CHECK(sim.ex_calls[r] == 1, "%s exchange r%d", b.name, r);
            }
        }
    }
    {
        // capability vote: rank1 pipe nonnull -> all fallback, no protocol error
        const uint32_t off[3] = {0, 43104, 86208}, rows[3] = {43104, 43104, 43072};
        set_heads(eng, off, rows);
        int dummy = 0;
        eng[1].e->pipe = reinterpret_cast<PipeState *>(&dummy);
        sim.reset_counts();
        AgreeOut ao = run_agree(sim, eng);
        for (int r = 0; r < 3; ++r) {
            CHECK(ao.st[r] == HM_ENGINE_OK, "capvote st r%d", r);
            CHECK(ao.view[r].valid && ao.view[r].agreed && !ao.view[r].capable, "capvote cap r%d", r);
            CHECK(!dspine2_greedy_gather_eligible(ao.view[r], *eng[r].e, 4, 1024), "capvote elig r%d", r);
            CHECK(sim.ex_calls[r] == 1, "capvote ex r%d", r);
        }
        // disconnected: early valid, no exchange, fallback
        for (int r = 0; r < 3; ++r) init_eng(eng[r], r, off[r], rows[r]);
        eng[0].e->fabric.connected = false;
        sim.reset_counts();
        // call agree_head directly serial only rank0 (no exchange since disconnected)
        t_sim_rank = 0;
        CHECK(dspine2_greedy_agree_head(*eng[0].e) == HM_ENGINE_OK, "disconnected agree ok");
        CHECK(eng[0].e->dspine2_greedy_head.valid && !eng[0].e->dspine2_greedy_head.agreed &&
              !eng[0].e->dspine2_greedy_head.capable, "disconnected view");
        CHECK(sim.ex_calls[0] == 0, "disconnected no exchange");
        CHECK(!dspine2_greedy_gather_eligible(eng[0].e->dspine2_greedy_head, *eng[0].e, 1, 1024),
              "disconnected not eligible");
    }
    {
        // tag corruption: peers reject; corrupting rank self sees OK (asymmetric participant)
        const uint32_t off[3] = {0, 43104, 86208}, rows[3] = {43104, 43104, 43072};
        set_heads(eng, off, rows);
        sim.reset_counts();
        sim.corrupt_ex = [](int r, uint8_t *p, uint32_t len) {
            if (r == 2 && len >= 4) p[3] ^= 0x01; // corrupt tag byte of rank2 vote
        };
        AgreeOut ao = run_agree(sim, eng);
        CHECK(ao.st[0] == HM_ENGINE_E_PROTOCOL && ao.st[1] == HM_ENGINE_E_PROTOCOL,
              "corrupt tag peers protocol: %d %d", int(ao.st[0]), int(ao.st[1]));
        CHECK(ao.st[2] == HM_ENGINE_OK && ao.view[2].valid, "corrupt tag self ok=%d valid=%d",
              int(ao.st[2]), int(ao.view[2].valid));
        sim.corrupt_ex = nullptr;
        // status corruption in peer vote: peers see error, self Kenn OK -> asymmetric
        for (int r = 0; r < 3; ++r) init_eng(eng[r], r, off[r], rows[r]);
        sim.reset_counts();
        sim.corrupt_ex = [](int r, uint8_t *p, uint32_t len) {
            if (r == 2 && len >= 8) {
                uint32_t bad = HM_ENGINE_E_LOAD;
                std::memcpy(p + 4, &bad, 4);
            }
        };
        AgreeOut sbad = run_agree(sim, eng);
        CHECK(sbad.st[0] == HM_ENGINE_E_LOAD && sbad.st[1] == HM_ENGINE_E_LOAD,
              "corrupt status peers: %d %d", int(sbad.st[0]), int(sbad.st[1]));
        CHECK(sbad.st[2] == HM_ENGINE_OK && sbad.view[2].valid, "corrupt status self ok=%d",
              int(sbad.st[2]));
        sim.corrupt_ex = nullptr;
    }
    {
        // exchange failure propagation
        const uint32_t off[3] = {0, 43104, 86208}, rows[3] = {43104, 43104, 43072};
        set_heads(eng, off, rows);
        sim.reset_counts();
        sim.ex_status[1] = HM_TRANSPORT_E_INVALID;
        AgreeOut ao = run_agree(sim, eng);
        CHECK(ao.st[1] == HM_ENGINE_E_RDMA, "ex fail self");
        CHECK(ao.st[0] == HM_ENGINE_OK && ao.st[2] == HM_ENGINE_OK, "ex fail peers proceed");
        sim.ex_status[1] = HM_TRANSPORT_OK;
    }
    {
        // head bounds change after valid: stale cache accepted (document minimal)
        const uint32_t off[3] = {0, 43104, 86208}, rows[3] = {43104, 43104, 43072};
        set_heads(eng, off, rows);
        sim.reset_counts();
        AgreeOut ao1 = run_agree(sim, eng);
        CHECK(ao1.st[0] == HM_ENGINE_OK, "stale bounds first agree");
        for (int r = 0; r < 3; ++r) { eng[r].e->w.head_off += 1; eng[r].e->w.head_rows -= 2; }
        sim.reset_counts();
        AgreeOut ao = run_agree(sim, eng);
        CHECK(ao.st[0] == HM_ENGINE_OK && sim.ex_calls[0] == 0, "stale bounds no reexchange st=%d ex=%u",
              int(ao.st[0]), sim.ex_calls[0]);
        CHECK(ao.view[0].off[0] == off[0], "stale cached bounds");
    }

    std::printf("=== T4 digest/ordered ids ===\n");
    // restore g_sim after reset_sim calls
    reset_sim(sim);
    test_ordered_ids(sim, eng);

    std::printf("=== T4b persistent-thread repeated steps (scratch reuse) ===\n");
    {
        reset_sim(sim);
        const uint32_t off[3] = {0, 43104, 86208}, rows[3] = {43104, 43104, 43072};
        set_heads(eng, off, rows);
        run_agree(sim, eng);
        struct Sched { uint32_t bs, k, j, mask; uint8_t tk[16]; Pattern pat; uint64_t seed; bool compact; };
        std::vector<Sched> sched;
        auto mk = [&](uint32_t bs, uint32_t k, Pattern pat, uint64_t seed) {
            Sched x{}; x.bs = bs; x.k = k; x.j = 1; x.mask = bs == 16 ? 0xffffu : ((1u << bs) - 1u);
            for (uint32_t b = 0; b < bs; ++b) x.tk[b] = 8;
            x.pat = pat; x.seed = seed; x.compact = true; sched.push_back(x);
        };
        mk(16, 1024, P_ALL_OWNED, 1); // fills thread_local full to max
        mk(1, 4, P_EDGE, 2);          // shrinks; stale tail must not appear
        mk(4, 37, P_ALL_UNOWNED, 3);  // total bytes 0 step
        mk(8, 128, P_TIES, 4);
        sched.back().mask = 0xa5;
        mk(16, 1024, P_ALL_OWNED, 5);
        mk(16, 1024, P_EDGE, 6);
        const size_t NS = sched.size();
        constexpr size_t MAXS = 8;
        std::vector<uint32_t> ids[MAXS][3];
        std::vector<float> dense[MAXS][3];
        for (size_t si = 0; si < NS; ++si) {
            Case c{};
            for (int r = 0; r < 3; ++r) { c.off[r] = off[r]; c.rows[r] = rows[r]; }
            c.bs = sched[si].bs; c.k = sched[si].k; c.j = sched[si].j; c.ran_mask = sched[si].mask;
            std::memcpy(c.target_k, sched[si].tk, 16);
            c.pat = sched[si].pat; c.seed = sched[si].seed; c.compact = sched[si].compact;
            build_case(c, ids[si], dense[si]);
        }
        sim.reset_counts();
        sim.n = 3;
        std::vector<hm_engine_status_t> sts[MAXS];
        std::vector<Dspine2GreedyTailPlan> plans[MAXS];
        std::vector<std::vector<float>> outs[MAXS];
        for (size_t si = 0; si < NS; ++si) {
            sts[si].assign(3, HM_ENGINE_E_PROTOCOL);
            plans[si].resize(3);
            outs[si].resize(1);
        }
        std::thread th[3];
        for (int r = 0; r < 3; ++r) {
            th[r] = std::thread([&, r] {
                t_sim_rank = r;
                g_tls_stream = eng[r].e->stream;
                for (size_t si = 0; si < NS; ++si) {
                    const auto &sc = sched[si];
                    std::memcpy(eng[r].e->dspine2_step_scores_pin, dense[si][r].data(),
                                size_t(sc.bs) * sc.k * sizeof(float));
                    bool own = false;
                    Dspine2GreedyTailPlan pl{};
                    hm_engine_status_t st = dspine2_greedy_gather_step(
                        *eng[r].e, eng[0].e->dspine2_greedy_head, ids[si][r].data(),
                        sc.bs, sc.k, sc.j, sc.mask, sc.tk,
                        eng[r].e->dspine2_step_scores_pin, eng[r].e->dspine2_step_scores_pin,
                        pl, own);
                    sim.barrier();
                    if (r == 0) {
                        outs[si][0].assign(eng[0].e->dspine2_step_scores_pin,
                                           eng[0].e->dspine2_step_scores_pin + size_t(sc.bs) * sc.k);
                    }
                    sim.barrier();
                    sts[si][r] = st;
                    plans[si][r] = pl;
                }
            });
        }
        for (int r = 0; r < 3; ++r) th[r].join();
        for (size_t si = 0; si < NS; ++si) {
            const auto &sc = sched[si];
            for (int r = 0; r < 3; ++r) {
                CHECK(sts[si][r] == HM_ENGINE_OK, "persist step%zu r%d st=%d", si, r, int(sts[si][r]));
                CHECK(plans[si][r].total_bytes == plans[si][0].total_bytes, "persist plan%zu r%d", si, r);
            }
            for (uint32_t b = 0; b < sc.bs; ++b) {
                bool active = ((sc.mask >> b) & 1u) && sc.j < sc.tk[b];
                for (uint32_t cc = 0; cc < sc.k; ++cc) {
                    size_t i = size_t(b) * sc.k + cc;
                    float exp = stock_reduce3(dense[si][0][i], dense[si][1][i], dense[si][2][i]);
                    if (active)
                        CHECK(fbits(outs[si][0][i]) == fbits(exp),
                              "persist step%zu b%u c%u got=%08x exp=%08x", si, b, cc,
                              fbits(outs[si][0][i]), fbits(exp));
                    else
                        CHECK(fbits(outs[si][0][i]) == 0u, "persist step%zu inactive b%u c%u", si, b, cc);
                }
            }
        }
        // edge summary bits
        float negz = stock_reduce3(-0.0f, 0.0f, 0.0f);
        float snan = bf(0x7f800001u);
        float can = dspine2_greedy_canonical(snan, 2);
        float stk = stock_reduce3(0.f, 0.f, snan);
        std::printf("edge bits: -0 owner1 stock=%08x canonical=%08x; sNaN owner2 stock=%08x canonical=%08x\n",
                    fbits(stock_reduce3(0.f, -0.0f, 0.f)), fbits(dspine2_greedy_canonical(-0.0f, 0)),
                    fbits(stk), fbits(can));
        std::printf("edge bits: -0 owner1 stock=%08x canonical=%08x\n",
                    fbits(negz), fbits(dspine2_greedy_canonical(0.f, 1)));
    }

    std::printf("=== T5 scratch/pack/plan errors ===\n");
    {
        reset_sim(sim);
        const uint32_t off[3] = {0, 43104, 86208}, rows[3] = {43104, 43104, 43072};
        set_heads(eng, off, rows);
        run_agree(sim, eng);
        // pack/reconstruct direct
        std::vector<uint32_t> ids = {0, 43104, 86208, uint32_t(kVocab), 200000};
        std::vector<float> dense = {1.f, -0.f, bf(0x7f800001u), -INFINITY, 5.f};
        Dspine2GreedyTailPlan pl;
        uint32_t cnt[3]{};
        std::vector<uint8_t> tk(16, 0);
        t_sim_rank = 0;
        CHECK(dspine2_greedy_step_counts(nullptr, 1, 4, 1, 1, tk.data(), off, rows, cnt) == HM_ENGINE_E_INVALID, "counts null ids");
        CHECK(dspine2_greedy_step_counts(ids.data(), 0, 4, 1, 1, tk.data(), off, rows, cnt) == HM_ENGINE_E_INVALID, "counts bs0");
        CHECK(dspine2_greedy_step_counts(ids.data(), 17, 4, 1, 1, tk.data(), off, rows, cnt) == HM_ENGINE_E_INVALID, "counts bs17");
        CHECK(dspine2_greedy_step_counts(ids.data(), 1, 0, 1, 1, tk.data(), off, rows, cnt) == HM_ENGINE_E_INVALID, "counts k0");
        CHECK(dspine2_greedy_step_counts(ids.data(), 1, 1025, 1, 1, tk.data(), off, rows, cnt) == HM_ENGINE_E_INVALID, "counts k1025");
        CHECK(dspine2_greedy_step_counts(ids.data(), 1, 4, 1, 1, nullptr, off, rows, cnt) == HM_ENGINE_E_INVALID, "counts null tk");
        tk[0] = 2;
        CHECK(dspine2_greedy_step_counts(ids.data(), 1, 4, 1, 1, tk.data(), off, rows, cnt) == HM_ENGINE_OK, "counts ok");
        CHECK(cnt[0] == 1 && cnt[1] == 1 && cnt[2] == 1, "counts values %u %u %u", cnt[0], cnt[1], cnt[2]);
        dspine2_greedy_step_offsets(cnt, pl);
        std::vector<float> full(kDspine2MaxScores + 4, 99.f);
        float local[5] = {1.f, -0.f, bf(0x7f800001u), -INFINITY, 5.f};
        CHECK(dspine2_greedy_pack(ids.data(), 1, 4, 1, 1, tk.data(), off, rows, 0, local,
                                  full.data(), 2) == HM_ENGINE_E_PROTOCOL, "pack expect mismatch");
        CHECK(dspine2_greedy_pack(ids.data(), 1, 4, 1, 1, tk.data(), off, rows, 0, nullptr,
                                  full.data(), 1) == HM_ENGINE_E_INVALID, "pack null dense");
        uint8_t tk_idle[16]{};
        CHECK(dspine2_greedy_pack(ids.data(), 1, 4, 1, 1, tk_idle, off, rows, 0, local,
                                  nullptr, 0) == HM_ENGINE_OK, "pack zero no dst");
        CHECK(dspine2_greedy_pack(ids.data(), 1, 4, 1, 1, tk.data(), off, rows, 0, local,
                                  full.data(), cnt[0]) == HM_ENGINE_OK, "pack ok");
        CHECK(fbits(full[0]) == fbits(1.f), "pack rank0 value");
        full[pl.offsets[1] / sizeof(float)] = -0.0f;
        full[pl.offsets[2] / sizeof(float)] = bf(0x7f800001u);
        float out[5];
        CHECK(dspine2_greedy_reconstruct(ids.data(), 1, 4, 1, 1, tk.data(), off, rows, pl,
                                         full.data(), out) == HM_ENGINE_OK, "reconstruct ok");
        // active slots: id0 owner0, 43104 owner1(-0 -> +0), 86208 owner2(sNaN canonical), invalid -inf
        CHECK(fbits(out[0]) == fbits(1.f), "rec id0");
        CHECK(fbits(out[1]) == 0u, "rec -0 -> +0 got %08x", fbits(out[1]));
        CHECK(fbits(out[2]) == fbits(stock_reduce3(0.f, 0.f, bf(0x7f800001u))),
              "rec sNaN canonical %08x vs %08x", fbits(out[2]),
              fbits(stock_reduce3(0.f, 0.f, bf(0x7f800001u))));
        CHECK(fbits(out[3]) == fbits(-INFINITY), "rec invalid -inf");
        CHECK(fbits(out[4]) == 0u, "rec unowned 0");
        // tampered plan count -> protocol error
        Dspine2GreedyTailPlan badp = pl; badp.count[0]++; badp.total_bytes += 4;
        CHECK(dspine2_greedy_reconstruct(ids.data(), 1, 4, 1, 1, tk.data(), off, rows, badp,
                                         full.data(), out) == HM_ENGINE_E_PROTOCOL, "rec tampered count");
        // full null with total>0 invalid; total0 null ok (unowned/invalid only)
        CHECK(dspine2_greedy_reconstruct(ids.data(), 1, 4, 1, 1, tk.data(), off, rows, pl,
                                         nullptr, out) == HM_ENGINE_E_INVALID, "rec null full");
        CHECK(dspine2_greedy_reconstruct(ids.data(), 1, 4, 1, 1, tk.data(), off, rows, pl,
                                         full.data(), nullptr) == HM_ENGINE_E_INVALID, "rec null out");
        // fits
        Dspine2GreedyTailPlan fp; fp.bytes[0] = 100; fp.bytes[1] = 200; fp.bytes[2] = 50; fp.total_bytes = 350;
        CHECK(dspine2_greedy_gather_fits(fp, 350), "fits equal");
        CHECK(!dspine2_greedy_gather_fits(fp, 349), "fits total over");
        CHECK(!dspine2_greedy_gather_fits(fp, 199), "fits rank over");
        // gather_step shape errors single thread (no collective)
        float sc[8]{}; init_eng(eng[0], 0, off[0], rows[0]);
        auto v = eng[0].e->dspine2_greedy_head;
        Dspine2GreedyTailPlan gp; bool go = true;
        t_sim_rank = 0;
        CHECK(dspine2_greedy_gather_step(*eng[0].e, v, ids.data(), 0, 4, 1, 1, tk.data(),
                                         sc, sc, gp, go) == HM_ENGINE_E_INVALID, "step bs0 invalid");
        CHECK(dspine2_greedy_gather_step(*eng[0].e, v, ids.data(), 1, 0, 1, 1, tk.data(),
                                         sc, nullptr, gp, go) == HM_ENGINE_E_INVALID, "step k0 invalid");
        {
            int save_rank = eng[0].e->cfg.rank;
            eng[0].e->cfg.rank = 3;
            CHECK(dspine2_greedy_gather_step(*eng[0].e, v, ids.data(), 1, 4, 1, 1, tk.data(),
                                             sc, sc, gp, go) == HM_ENGINE_E_INVALID, "step rank>=3 invalid");
            eng[0].e->cfg.rank = save_rank;
        }
        Dspine2GreedyHeadView vno = v; vno.agreed = false;
        CHECK(dspine2_greedy_gather_step(*eng[0].e, vno, ids.data(), 1, 4, 1, 1, tk.data(),
                                         sc, sc, gp, go) == HM_ENGINE_E_PROTOCOL, "step ineligible protocol");
        CHECK(dspine2_greedy_gather_step(*eng[0].e, v, ids.data(), 1, 4, 1, 1, tk.data(),
                                         sc, sc, gp, go) == HM_ENGINE_E_PROTOCOL, "step size/cap error");
    }

    std::printf("=== T6 actual collectives.o stream/gather ===\n");
    {
        reset_sim(sim);
        sim.n = 1;
        t_sim_rank = 0;
        RankEng re; init_eng(re, 0, 0, 43104);
        Engine &e = *re.e;
        e.gpu_spin_sync = false;
        e.consume_gen = 7; e.retired_consume_gen = 0; e.consuming = true;
        g_tls_stream = e.stream;
        bool ok = sync_producer_stream(e, e.stream, 1024);
        CHECK(ok, "sync same stream ok");
        CHECK(sim.sync_streams.size() == 1 && sim.sync_streams[0] == e.stream, "sync same stream target");
        CHECK(e.retired_consume_gen == 7 && !e.consuming, "sync same stream marks retired");
        // same stream gpu-spin flag path
        sim.reset_counts();
        static uint64_t flag = 0; flag = 0;
        e.gpu_spin_sync = true; e.gpu_sync_flag = &flag; e.gpu_sync_seq = 0;
        e.consume_gen = 8; e.retired_consume_gen = 0; e.consuming = true;
        ok = sync_producer_stream(e, e.stream, 1024);
        CHECK(ok && flag == 1 && sim.signal_calls == 1 && sim.sync_streams.empty(),
              "sync same gpu-spin flag ok=%d flag=%llu sig=%llu sync=%zu", int(ok),
              (unsigned long long)flag, (unsigned long long)sim.signal_calls, sim.sync_streams.size());
        CHECK(e.retired_consume_gen == 8 && !e.consuming, "gpu-spin marks retired");
        // other stream: gpu-spin would fire early; candidate must sync producer stream only
        sim.reset_counts();
        flag = 0;
        void *alt = reinterpret_cast<void *>(0xDEAD0000);
        e.consume_gen = 9; e.retired_consume_gen = 0; e.consuming = true;
        g_tls_stream = alt;
        ok = sync_producer_stream(e, alt, 1024);
        CHECK(ok, "sync alt stream ok");
        CHECK(sim.sync_streams.size() == 1 && sim.sync_streams[0] == alt,
              "sync alt stream called alt only size=%zu", sim.sync_streams.size());
        CHECK(sim.signal_calls == 0 && flag == 0, "sync alt stream did not use e.stream gpu-spin");
        CHECK(e.retired_consume_gen == 0 && e.consuming, "sync alt stream does not mark e.stream retired");
        // negative control: stock sync_producer on wrong stream fires flag immediately
        ok = sync_producer(e, 1024);
        CHECK(ok && flag == 2 && sim.signal_calls == 1 && sim.sync_streams.size() == 1,
              "stock sync_producer fires queued flag early (negative control) flag=%llu",
              (unsigned long long)flag);
        // failure maps false
        sim.reset_counts();
        flag = 0; sim.fail_sync_stream = alt;
        e.gpu_spin_sync = true; // alt path bypasses spin
        ok = sync_producer_stream(e, alt, 1024);
        CHECK(!ok, "sync alt failure propagates");
        sim.fail_sync_stream = nullptr;

        // dspine2_greedy_gather_bytes actual collectives.o with 1-rank sim (preset peers)
        sim.reset_counts();
        static float peer1 = 11.f, peer2 = 22.f;
        sim.g_src[1] = &peer1; sim.g_src[2] = &peer2;
        init_eng(re, 0, 0, 43104);
        e.consume_gen = 2; e.retired_consume_gen = 0; e.consuming = true;
        size_t offs[3] = {0, 4, 8}, byts[3] = {4, 4, 4};
        float local = 3.f, dst[3] = {0, 0, 0};
        CHECK(dspine2_greedy_gather_bytes(e, offs, byts, &local, dst) == HM_ENGINE_OK, "gather_bytes ok");
        CHECK(dst[0] == 3.f && dst[1] == 11.f && dst[2] == 22.f, "gather copied slices");
        CHECK(sim.peek_calls == 1 && sim.g_calls[0] == 1 && !e.consuming, "gather retire+call counts peek=%u g=%u",
              sim.peek_calls, sim.g_calls[0]);
        // pipe skips retire
        sim.reset_counts();
        int d = 0; e.pipe = reinterpret_cast<PipeState *>(&d); e.consuming = true;
        CHECK(dspine2_greedy_gather_bytes(e, offs, byts, &local, dst) == HM_ENGINE_OK, "gather pipe ok");
        CHECK(sim.peek_calls == 0 && sim.g_calls[0] == 1, "gather pipe skips retire");
        e.pipe = nullptr;
        // connected false -> E_RDMA; rdma null -> E_RDMA; transport fail -> E_RDMA
        e.fabric.connected = false;
        CHECK(dspine2_greedy_gather_bytes(e, offs, byts, &local, dst) == HM_ENGINE_E_RDMA, "gather disconnected");
        e.fabric.connected = true;
        hm_rdma_engine_t *save_rdma = e.fabric.rdma;
        e.fabric.rdma = nullptr;
        CHECK(dspine2_greedy_gather_bytes(e, offs, byts, &local, dst) == HM_ENGINE_E_RDMA, "gather no rdma");
        e.fabric.rdma = save_rdma;
        sim.reset_counts(); sim.g_status = HM_TRANSPORT_E_INVALID;
        CHECK(dspine2_greedy_gather_bytes(e, offs, byts, &local, dst) == HM_ENGINE_E_RDMA, "gather transport fail");
        sim.g_status = HM_TRANSPORT_OK;
    }

    std::printf("=== T7 whole-loop / streaming failure fallback ===\n");
    {
        reset_sim(sim);
        // sync failure -> E_HIP before gather, no pack stale; all ranks same
        const uint32_t off[3] = {0, 43104, 86208}, rows[3] = {43104, 43104, 43072};
        set_heads(eng, off, rows);
        run_agree(sim, eng);
        Case c{};
        for (int r = 0; r < 3; ++r) { c.off[r] = off[r]; c.rows[r] = rows[r]; }
        c.bs = 2; c.k = 64; c.j = 1; c.ran_mask = 3; c.target_k[0] = 2; c.target_k[1] = 3;
        c.compact = true; c.pat = P_MIX; c.seed = 42;
        std::vector<uint32_t> ids[3]; std::vector<float> dense[3];
        build_case(c, ids, dense);
        sim.reset_counts();
        sim.fail_sync_stream = reinterpret_cast<void *>(1); // all ranks' producer sync fails
        StepRes r = run_step(sim, eng, c, ids, dense, false);
        for (int q = 0; q < 3; ++q) {
            CHECK(r.st[q] == HM_ENGINE_E_HIP, "sync fail rank%d E_HIP=%d", q, int(r.st[q]));
            CHECK(sim.g_calls[q] == 0, "sync fail no gather q%d", q);
        }
        sim.fail_sync_stream = nullptr;
    }
    {
        // stock dense allreduce wire vs candidate gather wire for bs=16 k=1024 active all
        reset_sim(sim);
        const uint32_t off[3] = {0, 43104, 86208}, rows[3] = {43104, 43104, 43072};
        set_heads(eng, off, rows);
        run_agree(sim, eng);
        Case c{};
        for (int r = 0; r < 3; ++r) { c.off[r] = off[r]; c.rows[r] = rows[r]; }
        c.bs = 16; c.k = 1024; c.j = 1; c.ran_mask = 0xffff;
        for (int b = 0; b < 16; ++b) c.target_k[b] = 8;
        c.compact = true; c.pat = P_ALL_OWNED; c.seed = 999;
        std::vector<uint32_t> ids[3]; std::vector<float> dense[3];
        build_case(c, ids, dense);
        sim.reset_counts();
        StepRes r = run_step(sim, eng, c, ids, dense, false);
        CHECK(r.st[0] == HM_ENGINE_OK, "wire case ok");
        uint64_t total = 0, mn = UINT64_MAX, mx = 0;
        for (int q = 0; q < 3; ++q) {
            total += r.plan[0].bytes[q];
            mn = std::min<uint64_t>(mn, r.plan[0].bytes[q]);
            mx = std::max<uint64_t>(mx, r.plan[0].bytes[q]);
        }
        uint64_t dense_payload = uint64_t(c.bs) * c.k * 4u;
        uint64_t stock_wire_one_round = 6u * dense_payload; // 3 ranks x 2 links x payload
        bool stock_two_round = dense_payload >= 65536u;
        std::printf("wire bs16k1024: dense_payload=%llu stock_mode=%s stock_send_wire(1r)=%llu "
                    "candidate_slices=%llu min=%llu max=%llu cand_send_wire=%llu\n",
                    (unsigned long long)dense_payload, stock_two_round ? "TWO_ROUND" : "ONE_ROUND",
                    (unsigned long long)stock_wire_one_round, (unsigned long long)total,
                    (unsigned long long)mn, (unsigned long long)mx,
                    (unsigned long long)(2u * total));
        CHECK(total == dense_payload, "full-coverage plan total=%llu payload=%llu",
              (unsigned long long)total, (unsigned long long)dense_payload);
        CHECK(2u * total * 3u == stock_wire_one_round, "3x wire cut");
        CHECK(!stock_two_round || 2u * total < stock_wire_one_round, "beats two-round dense");
    }

    std::printf("\nchecks=%d failures=%d\n", g_checks, g_fail);
    std::printf(g_fail ? "RESULT: FAIL\n" : "RESULT: PASS\n");
    return g_fail ? 1 : 0;
}
