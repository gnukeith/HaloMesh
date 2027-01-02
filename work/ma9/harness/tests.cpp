// tests.cpp - ma9 real-caller host tests for the repaired y15 greedy DSpine2 tail gather.
//
// The real repaired headers (dspine2_greedy_tail.hpp, dspine2_greedy_tail_engine.hpp) and the
// verbatim-extracted production functions (barrier policy, gather wrapper, decision,
// agreement) are compiled here unchanged.  Only the surrounding engine, device and fabric are
// mocked.  The step driver mirrors dspine2.cpp:2006-2116; run.sh separately gates the real
// translation unit for compilation.
#include "env.hpp"

#include "dspine2_greedy_tail.hpp" // REAL, from the tree under test

#include "engine.hpp"

#include "dspine2_greedy_tail_engine.hpp" // REAL, from the tree under test

namespace hmrt {
#include "real_hmrt.inc" // verbatim extraction
namespace ops {
#include "real_ops.inc" // verbatim extraction
}  // namespace ops
}  // namespace hmrt

#include <thread>

static int failures = 0;
static int checks = 0;
#define CHECK(x)                                                                      \
    do {                                                                              \
        ++checks;                                                                     \
        if (!(x)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x);          \
            ++failures;                                                               \
        }                                                                             \
    } while (false)

static std::vector<hmrt::MockDevice *> all_devices;

int hipStreamSynchronize(void *stream) {
    hmrt::stats.stream_sync_calls++;
    if (hmrt::inject.hip_sync_fail.load()) return 1;
    for (auto *d : all_devices) d->complete(stream);
    return hipSuccess;
}

int hipMemcpyAsync(void *dst, const void *src, size_t bytes, int, void *) {
    if (dst && src) std::memcpy(dst, src, bytes);
    return hipSuccess;
}

namespace hmrt {

namespace ops {
thread_local hipStream_t g_stream = nullptr;
thread_local uint32_t *g_err = nullptr;
}  // namespace ops

// ---- deterministic, step-dependent score values -------------------------------------------
static float score_value(uint32_t id, uint64_t step) {
    uint64_t h = (uint64_t(id) * 0x9e3779b97f4a7c15ULL) ^ (step * 0x632be59bd9b4e019ULL);
    h ^= h >> 31;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 29;
    return float(int64_t(h % 20001) - 10000) * 0.001f;
}

static uint32_t make_id(uint64_t step, uint32_t j, uint32_t b, uint32_t c) {
    uint64_t h = step * 0x9e3779b97f4a7c15ULL ^ (uint64_t(j) << 32) ^ (uint64_t(b) << 16) ^ c;
    h ^= h >> 29;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 32;
    if (c % 11u == 0u) return uint32_t(kVocab) + uint32_t(h % 5u); // invalid id
    return uint32_t(h % uint64_t(kVocab));
}

// ---- mock sampler (documented simplification: only build-independent determinism matters) --
void build_distribution(const float *logits, int n, float temperature, uint32_t, float,
                        std::vector<double> &probs) {
    probs.assign(size_t(n), 0.0);
    double maxl = -INFINITY;
    for (int i = 0; i < n; ++i) maxl = std::max(maxl, double(logits[i]));
    const double t = temperature > 0.f ? double(temperature) : 1.0;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        probs[size_t(i)] = std::exp((double(logits[i]) - maxl) / t);
        sum += probs[size_t(i)];
    }
    for (int i = 0; i < n; ++i) probs[size_t(i)] /= sum;
}

uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng) {
    const double u = rng.uniform01();
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (u < acc) return uint32_t(i);
    }
    return uint32_t(probs.size() - 1);
}

// ---- mock collectives ----------------------------------------------------------------------
template <class Post>
static hm_engine_status_t rendezvous(MockFabric &f, uint32_t rank, uint32_t &counter,
                                     uint64_t &ep, Post post) {
    if (f.solo) {
        post();
        return HM_ENGINE_OK;
    }
    std::unique_lock<std::mutex> g(f.m);
    if (inject.abort.load()) return HM_ENGINE_E_RDMA;
    const uint64_t mine = ep;
    post();
    if (++counter == HM_RDMA_WORLD_SIZE) {
        counter = 0;
        ++ep;
        f.cv.notify_all();
    } else if (!f.cv.wait_for(g, std::chrono::seconds(2),
                              [&] { return ep != mine || inject.abort.load(); })) {
        return HM_ENGINE_E_RDMA;
    }
    if (inject.abort.load()) return HM_ENGINE_E_RDMA;
    (void)rank;
    return HM_ENGINE_OK;
}

hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex, uint64_t) {
    stats.exchange_calls++;
    MockFabric &f = *e.fab;
    const hm_engine_status_t st = rendezvous(f, e.cfg.rank, f.posted, f.epoch, [&] {
        std::memcpy(f.mailbox[e.cfg.rank], ex.local, ex.length);
    });
    if (st != HM_ENGINE_OK) return st;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (r == e.cfg.rank) continue;
        std::memcpy(ex.peer[e.fabric.peer_link[r]], f.mailbox[r], HM_RDMA_INLINE_MAX_BYTES);
    }
    return HM_ENGINE_OK;
}

bool sync_producer(Engine &e, unsigned) {
    stats.sync_producer_calls++;
    if (inject.sync_fail.load() || inject.abort.load()) return false;
    e.dev->complete(e.stream); // stock semantics: waits on the engine stream only
    return true;
}

hm_engine_status_t acquire(Engine &e, uint32_t payload, uint32_t mode, hm_rdma_collective_t &c) {
    c = hm_rdma_collective_t{};
    c.slot = 0;
    c.payload_bytes = payload;
    c.mode = mode;
    c.input_bytes = payload;
    c.output_bytes = payload;
    c.input_dtype = HM_RDMA_DTYPE_FP32;
    c.output_dtype = HM_RDMA_DTYPE_FP32;
    c.tx = e.tx_buf.data();
    c.result = e.result_buf.data();
    return HM_ENGINE_OK;
}

hm_engine_status_t run(Engine &e, hm_rdma_collective_t &c) {
    stats.dense_runs++;
    MockFabric &f = *e.fab;
    const uint32_t n = c.payload_bytes / 4u;
    const float *tx = static_cast<const float *>(c.tx);
    float *out = static_cast<float *>(const_cast<void *>(c.result));
    if (f.solo) {
        std::memcpy(out, tx, size_t(n) * sizeof(float));
        return HM_ENGINE_OK;
    }
    const hm_engine_status_t st = rendezvous(f, e.cfg.rank, f.dposted, f.depoch, [&] {
        f.dense[e.cfg.rank].assign(tx, tx + n);
    });
    if (st != HM_ENGINE_OK) return st;
    for (uint32_t i = 0; i < n; ++i)
        out[i] = dspine2_rank_add(dspine2_rank_add(f.dense[0][i], f.dense[1][i]), f.dense[2][i]);
    return HM_ENGINE_OK;
}

hm_engine_status_t allreduce_f32(Engine &e, float *dev, uint32_t count) {
    hm_rdma_collective_t c{};
    const hm_engine_status_t st = acquire(e, count * 4u, HM_RDMA_MODE_ONE_ROUND_FP32, c);
    if (st != HM_ENGINE_OK) return st;
    std::memcpy(c.tx, dev, size_t(count) * sizeof(float));
    if (!sync_producer(e, count)) return HM_ENGINE_E_HIP;
    const hm_engine_status_t rst = run(e, c);
    if (rst != HM_ENGINE_OK) return rst;
    std::memcpy(dev, c.result, size_t(count) * sizeof(float));
    return HM_ENGINE_OK;
}

static hm_engine_status_t retire_slot(Engine &, uint32_t) {
    stats.retire_calls++;
    return HM_ENGINE_OK;
}

uint32_t hm_rdma_engine_peek_slot(void *) { return 0; }

hm_transport_status_t hm_rdma_allgather_bytes(void *engine, uint32_t slot,
                                              const size_t off[HM_RDMA_WORLD_SIZE],
                                              const size_t bytes[HM_RDMA_WORLD_SIZE],
                                              const void *src, void *dst) {
    Engine &e = *static_cast<Engine *>(engine);
    stats.gather_calls++;
    if (inject.gather_fail.load()) return HM_TRANSPORT_E_RDMA;
    // Validation mirroring transport/src/rdma_fabric.cpp:4662-4720 (a null destination is
    // rejected before the zero-total shortcut, which is why the scratch must never be empty).
    if (!off || !bytes || !dst || slot >= e.fabric_slots) return HM_TRANSPORT_E_INVALID;
    if (bytes[e.cfg.rank] > 0 && !src) return HM_TRANSPORT_E_INVALID;
    uint64_t ends[HM_RDMA_WORLD_SIZE]{};
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (bytes[r] > kRdmaMaxPayload || off[r] > kRdmaMaxPayload) return HM_TRANSPORT_E_CAPACITY;
        ends[r] = uint64_t(off[r]) + bytes[r];
        if (ends[r] > kRdmaMaxPayload) return HM_TRANSPORT_E_CAPACITY;
    }
    for (uint32_t a = 0; a < HM_RDMA_WORLD_SIZE; ++a)
        for (uint32_t b = a + 1; b < HM_RDMA_WORLD_SIZE; ++b)
            if (bytes[a] && bytes[b] && off[a] < ends[b] && off[b] < ends[a])
                return HM_TRANSPORT_E_INVALID;
    // The invariant under test: the caller must never hand the transport a slice it packed
    // from memory whose producer is still in flight.
    if (e.dev->inflight()) stats.violations++;
    MockFabric &f = *e.fab;
    const hm_engine_status_t st = rendezvous(f, e.cfg.rank, f.gposted, f.gepoch, [&] {
        if (bytes[e.cfg.rank])
            f.wire[e.cfg.rank].assign(static_cast<const uint8_t *>(src),
                                      static_cast<const uint8_t *>(src) + bytes[e.cfg.rank]);
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            f.woff[r] = off[r];
            f.wbytes[r] = bytes[r];
        }
    });
    if (st != HM_ENGINE_OK) return HM_TRANSPORT_E_RDMA;
    if (inject.gather_drop.load()) return HM_TRANSPORT_OK;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
        if (f.wbytes[r])
            std::memcpy(static_cast<uint8_t *>(dst) + f.woff[r], f.wire[r].data(), f.wbytes[r]);
    return HM_TRANSPORT_OK;
}

// ---- fixture ------------------------------------------------------------------------------
struct Fixture {
    uint32_t bs = 2, k_cand = 64;
    uint32_t off[HM_RDMA_WORLD_SIZE] = {0, 43104, 86208};
    uint32_t rows[HM_RDMA_WORLD_SIZE] = {43104, 43104, 43072};
    uint8_t target_k[kDspine2Slots]{};
    uint32_t depths = 7;
    bool compact = true;
    bool all_gap = false;    // every candidate id falls in a shard gap (zero-total gather)
    bool full_owner = false; // rank 0 owns the whole vocabulary (single-rank engine)

    void init(uint32_t bs_, uint32_t k_cand_, uint32_t depths_) {
        bs = bs_;
        k_cand = k_cand_;
        depths = depths_;
        for (uint32_t b = 0; b < bs; ++b) target_k[b] = uint8_t(depths + 1u);
    }
    int owner_of(uint32_t id) const {
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
            if (id >= off[r] && id - off[r] < rows[r]) return int(r);
        return -1;
    }
    uint32_t id_at(uint64_t step, uint32_t j, uint32_t b, uint32_t c) const {
        if (all_gap) {
            const uint32_t lo = off[2] + rows[2];
            return lo + uint32_t((uint64_t(c) * 7919u + b * 31u + j) % uint64_t(kVocab - lo));
        }
        return make_id(step, j, b, c);
    }
    // Reference dense vector for depth j: what the stock allreduce would have produced.
    void gold(uint64_t step, uint32_t j, uint32_t ran_mask, std::vector<float> &out) const {
        out.assign(size_t(bs) * k_cand, 0.0f);
        for (uint32_t b = 0; b < bs; ++b) {
            const bool active = ((ran_mask >> b) & 1u) && j < target_k[b];
            for (uint32_t c = 0; c < k_cand; ++c) {
                const size_t i = size_t(b) * k_cand + c;
                if (!active) { out[i] = 0.0f; continue; }
                const uint32_t id = id_at(step, j, b, c);
                if (id >= uint32_t(kVocab)) { out[i] = -INFINITY; continue; }
                const int r = owner_of(id);
                if (r < 0) { out[i] = 0.0f; continue; }
                const float v = score_value(id, step);
                const float a = r == 0 ? v : 0.0f, bb = r == 1 ? v : 0.0f, cc = r == 2 ? v : 0.0f;
                out[i] = dspine2_rank_add(dspine2_rank_add(a, bb), cc);
            }
        }
    }
};

struct RankCtx {
    Engine e;
    std::unique_ptr<MockDevice> dev;
    std::vector<uint32_t> ids;
    std::vector<float> pin;
    SeqState seq;
    std::vector<uint32_t> drafts;
    std::vector<float> recon;
    hm_engine_status_t st = HM_ENGINE_OK;
    bool owner = false;
    bool gathered = false;
    uint32_t wire_len = 0;
};

static char g_stream_a[HM_RDMA_WORLD_SIZE][8], g_stream_b[HM_RDMA_WORLD_SIZE][8];

static void setup_rank(RankCtx &rc, Fixture &fx, uint32_t rank, MockFabric *fab, bool connected,
                       bool streams_differ) {
    rc.e = Engine{};
    rc.dev = std::make_unique<MockDevice>();
    rc.e.cfg.rank = rank;
    rc.e.fabric.connected = connected;
    rc.e.fabric.rdma = &rc.e;
    rc.e.dev = rc.dev.get();
    rc.e.fab = fab;
    rc.e.w.head_off = fx.off[rank];
    rc.e.w.head_rows = fx.rows[rank];
    int link = 0;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
        rc.e.fabric.peer_link[r] = (r == rank) ? -1 : link++;
    rc.e.stream = g_stream_a[rank];
    rc.e.producer_stream = streams_differ ? static_cast<void *>(g_stream_b[rank]) : rc.e.stream;
    rc.ids.assign(size_t(fx.depths) * fx.bs * fx.k_cand, 0u);
    rc.pin.assign(size_t(fx.bs) * fx.k_cand, 12345.0f); // poison: any pre-barrier read is wrong
    rc.e.tx_buf.assign(size_t(fx.bs) * fx.k_cand + 64u, 0.0f);
    rc.e.result_buf.assign(size_t(fx.bs) * fx.k_cand + 64u, 0.0f);
    rc.e.dspine2_step_ids_pin = rc.ids.data();
    rc.e.dspine2_step_scores_pin = rc.pin.data();
    rc.e.dspine2_cand_vals = rc.e.tx_buf.data();
    rc.e.slot_seq[0] = &rc.seq;
    rc.seq.sp.seed = 17;
    rc.seq.sp.temperature = 0.9f;
    rc.seq.pending_q_sparse.resize(fx.depths + 2u);
    rc.drafts.assign(size_t(fx.depths + 1u) * kDspine2Slots, UINT32_MAX);
    all_devices.push_back(rc.dev.get());
}

// ---- the step driver: mirrors dspine2.cpp:2006-2116 --------------------------------------
struct StepAgree {
    uint32_t active_mask;
    uint32_t toks[kDspine2Slots];
    uint32_t greedy_digest;
};

static hm_engine_status_t tail_step(RankCtx &rc, Fixture &fx, uint32_t j, uint64_t step,
                                    bool greedy, bool greedy_gather, double min_cum_prob,
                                    uint32_t &active_mask, Dspine2GreedyTailPlan &plan,
                                    double *cum_prob, double *step_probs) {
    Engine &e = rc.e;
    const uint32_t bs = fx.bs, k_cand = fx.k_cand;
    uint32_t *ids = rc.ids.data() + size_t(j - 1u) * bs * k_cand;
    for (uint32_t b = 0; b < bs; ++b)
        for (uint32_t c = 0; c < k_cand; ++c)
            ids[size_t(b) * k_cand + c] = fx.id_at(step, j, b, c);

    const uint32_t ran_mask = active_mask; // repaired snapshot position

    // 4. launch the sharded score kernel on the bound producer stream
    F32HostReduction score_red;
    hm_engine_status_t st = HM_ENGINE_OK;
    if (!greedy_gather) {
        st = score_red.begin(e, bs * k_cand);
        if (st != HM_ENGINE_OK) return st;
    }
    float *local_scores =
        greedy_gather ? e.dspine2_step_scores_pin : score_red.dest(e.dspine2_cand_vals);
    {
        std::vector<float> shadow(size_t(bs) * k_cand, 0.0f);
        if (fx.compact) { // production: host memset + invalid patch before the launch
            std::memset(local_scores, 0, size_t(bs) * k_cand * sizeof(float));
            for (uint32_t b = 0; b < bs; ++b)
                for (uint32_t c = 0; c < k_cand; ++c)
                    if (ids[size_t(b) * k_cand + c] >= uint32_t(kVocab))
                        local_scores[size_t(b) * k_cand + c] = -INFINITY;
        }
        for (uint32_t b = 0; b < bs; ++b) {
            for (uint32_t c = 0; c < k_cand; ++c) {
                const size_t i = size_t(b) * k_cand + c;
                const uint32_t id = ids[i];
                if (id >= uint32_t(kVocab)) { shadow[i] = -INFINITY; continue; }
                if (id < e.w.head_off || id - e.w.head_off >= e.w.head_rows) { shadow[i] = 0.0f; continue; }
                shadow[i] = score_value(id, step);
            }
        }
        rc.dev->launch(local_scores, shadow.data(), size_t(bs) * k_cand * sizeof(float),
                       e.producer_stream);
    }

    bool owner = false;
    if (greedy_gather) {
        st = dspine2_greedy_gather_step(e, e.dspine2_greedy_head, ids, bs, k_cand, j, ran_mask,
                                        fx.target_k, local_scores, e.dspine2_step_scores_pin, plan,
                                        owner);
        if (st != HM_ENGINE_OK) return st;
        if (owner != (e.cfg.rank == 0u)) return HM_ENGINE_E_PROTOCOL;
        rc.owner = owner;
        rc.gathered = true;
    } else {
        st = score_red.finish(e, e.dspine2_cand_vals, e.dspine2_step_scores_pin);
        if (st != HM_ENGINE_OK) return st;
    }

    StepAgree local_agree{};
    hm_engine_status_t sel_st = HM_ENGINE_OK;
    const bool owner_decides = !greedy_gather || e.cfg.rank == 0u;
    local_agree.greedy_digest =
        greedy_gather ? dspine2_greedy_layout_digest(plan, e.dspine2_greedy_head) : 0u;
    for (uint32_t b = 0; b < bs; ++b) {
        if (j >= fx.target_k[b] || !(ran_mask & (1u << b))) continue;
        SeqState &seq = *e.slot_seq[0];
        if (owner_decides) {
            uint32_t tok = 0;
            double pj = 1.0;
            st = dspine2_select_token(e, seq, ids + size_t(b) * k_cand,
                                      e.dspine2_step_scores_pin + size_t(b) * k_cand, k_cand,
                                      greedy, step, j, greedy ? nullptr : &seq.pending_q_sparse[j],
                                      &tok, (greedy && min_cum_prob > 0.0) ? &pj : nullptr);
            if (st != HM_ENGINE_OK) { sel_st = st; break; }
            local_agree.toks[b] = tok;
            step_probs[b] = pj;
            if (!greedy && j + 1u >= fx.target_k[b]) active_mask &= ~(1u << b);
        }
        seq.pending_draft_count = j + 1u;
        seq.pending_q_deterministic = greedy;
    }
    if (greedy && sel_st == HM_ENGINE_OK && owner_decides) {
        if (min_cum_prob > 0.0) {
            Dspine2Batch batch{};
            batch.size = bs;
            for (uint32_t b = 0; b < bs; ++b) batch.slots[b].count = fx.target_k[b];
            dspine2_update_greedy_active(bs, batch, j, step_probs, min_cum_prob, cum_prob,
                                         active_mask);
        } else {
            for (uint32_t b = 0; b < bs; ++b)
                if (j + 1u >= fx.target_k[b]) active_mask &= ~(1u << b);
        }
    }
    local_agree.active_mask = active_mask;
    StepAgree agreed = local_agree;
    const uint32_t step_owner = greedy ? 0u : (j % HM_RDMA_WORLD_SIZE);
    st = dspine2_agree_error_and_payload(e, sel_st, &local_agree, sizeof(local_agree), &agreed,
                                         step_owner);
    if (st != HM_ENGINE_OK) return st;
    uint32_t allowed = 0;
    for (uint32_t b = 0; b < bs; ++b)
        if ((ran_mask & (1u << b)) && j + 1u < fx.target_k[b]) allowed |= (1u << b);
    if (agreed.active_mask & ~allowed) return HM_ENGINE_E_PROTOCOL;
    if (greedy_gather && agreed.greedy_digest != local_agree.greedy_digest)
        return HM_ENGINE_E_PROTOCOL;
    for (uint32_t b = 0; b < bs; ++b) {
        if (j >= fx.target_k[b] || !(ran_mask & (1u << b))) continue;
        if (agreed.toks[b] >= uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;
        rc.drafts[size_t(j) * kDspine2Slots + b] = agreed.toks[b];
    }
    rc.wire_len = uint32_t(sizeof(uint32_t) + sizeof(StepAgree));
    if (e.cfg.rank == 0u)
        rc.recon.assign(e.dspine2_step_scores_pin,
                        e.dspine2_step_scores_pin + size_t(bs) * k_cand);
    active_mask = agreed.active_mask;
    return HM_ENGINE_OK;
}

struct RunResult {
    std::vector<RankCtx> ranks;
    hm_engine_status_t st[HM_RDMA_WORLD_SIZE]{};
};

static void run_all_ranks(Fixture &fx, RunResult &out, uint32_t j, uint64_t step, bool greedy,
                          double min_cum_prob, bool connected, bool streams_differ, bool solo,
                          std::vector<uint32_t> &masks) {
    MockFabric fab;
    fab.solo = solo;
    all_devices.clear(); // previous RunResults own no live device any more
    out.ranks.clear();
    const uint32_t nranks = solo ? 1u : HM_RDMA_WORLD_SIZE;
    for (uint32_t r = 0; r < nranks; ++r) out.ranks.emplace_back();
    for (uint32_t r = 0; r < nranks; ++r)
        setup_rank(out.ranks[r], fx, r, &fab, connected, streams_differ);
    std::vector<std::thread> threads;
    for (uint32_t r = 0; r < nranks; ++r) {
        threads.emplace_back([&, r] {
            RankCtx &rc = out.ranks[r];
            ops::set_ctx(rc.e.producer_stream, nullptr);
            bool greedy_gather = false;
            Dspine2GreedyTailPlan plan{};
            double cum_prob[kDspine2Slots]{}, step_probs[kDspine2Slots]{};
            for (uint32_t b = 0; b < fx.bs; ++b) { cum_prob[b] = 1.0; step_probs[b] = 1.0; }
            if (greedy && rc.e.fabric.connected) {
                out.st[r] = dspine2_greedy_agree_head(rc.e);
                if (out.st[r] != HM_ENGINE_OK) return;
                greedy_gather = dspine2_greedy_gather_eligible(rc.e.dspine2_greedy_head, rc.e,
                                                               fx.bs, fx.k_cand);
            }
            out.st[r] = tail_step(rc, fx, j, step, greedy, greedy_gather, min_cum_prob, masks[r],
                                  plan, cum_prob, step_probs);
        });
    }
    for (auto &t : threads) t.join();
}

// ---- tests ---------------------------------------------------------------------------------
static void test_every_depth_ordering_fault() {
    Fixture fx;
    fx.init(2, 64, 7);
    uint32_t mask = 0;
    for (uint32_t b = 0; b < fx.bs; ++b) mask |= (1u << b);
    std::vector<uint32_t> masks(HM_RDMA_WORLD_SIZE, mask);
    uint32_t bad_tokens = 0, bad_bits = 0;
    for (uint32_t j = 1; j <= fx.depths; ++j) {
        const uint32_t pre = masks[0]; // mask the step actually runs with
        RunResult rr;
        run_all_ranks(fx, rr, j, 1000 + j, true, 0.0, true, false, false, masks);
        std::vector<float> g;
        fx.gold(1000 + j, j, pre, g);
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) CHECK(rr.st[r] == HM_ENGINE_OK);
        if (rr.ranks[0].recon.size() == g.size())
            for (size_t i = 0; i < g.size(); ++i)
                if (std::memcmp(&rr.ranks[0].recon[i], &g[i], 4) != 0) ++bad_bits;
        for (uint32_t b = 0; b < fx.bs; ++b) {
            SeqState seq;
            seq.sp.seed = 17;
            uint32_t tok = 0;
            double pj = 1.0;
            Engine tmp;
            std::vector<uint32_t> ids(size_t(fx.k_cand));
            for (uint32_t c = 0; c < fx.k_cand; ++c) ids[c] = fx.id_at(1000 + j, j, b, c);
            const hm_engine_status_t st = dspine2_select_token(
                tmp, seq, ids.data(), g.data() + size_t(b) * fx.k_cand, fx.k_cand, true,
                1000 + j, j, nullptr, &tok, &pj);
            CHECK(st == HM_ENGINE_OK);
            for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
                if (rr.ranks[r].drafts[size_t(j) * kDspine2Slots + b] != tok) ++bad_tokens;
        }
    }
    CHECK(stats.violations.load() == 0);
    CHECK(bad_bits == 0);
    CHECK(bad_tokens == 0);
    std::printf("every-depth ordering fault (bs=2 k=64 depths 1..7): violations=%u bad_bits=%u "
                "bad_tokens=%u\n",
                stats.violations.load(), bad_bits, bad_tokens);
}

static void test_streams_differ_parity() {
    Fixture fx;
    fx.init(2, 64, 7);
    uint32_t mask = 0;
    for (uint32_t b = 0; b < fx.bs; ++b) mask |= (1u << b);
    std::vector<uint32_t> masks(HM_RDMA_WORLD_SIZE, mask);
    const uint32_t sync_before = stats.sync_producer_calls.load();
    const uint32_t stream_before = stats.stream_sync_calls.load();
    const uint32_t pre = masks[0];
    RunResult rr;
    run_all_ranks(fx, rr, 3, 2000, true, 0.0, true, true, false, masks);
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) CHECK(rr.st[r] == HM_ENGINE_OK);
    CHECK(stats.violations.load() == 0);
    CHECK(stats.stream_sync_calls.load() - stream_before == HM_RDMA_WORLD_SIZE);
    CHECK(stats.sync_producer_calls.load() == sync_before);
    std::vector<float> g;
    fx.gold(2000, 3, pre, g);
    uint32_t bad = 0;
    for (size_t i = 0; i < g.size() && i < rr.ranks[0].recon.size(); ++i)
        if (std::memcmp(&rr.ranks[0].recon[i], &g[i], 4) != 0) ++bad;
    CHECK(bad == 0);
    std::printf("streams-differ parity: producer on a non-engine stream, waited via "
                "hipStreamSynchronize=%u, engine-stream barrier=%u, bad_bits=%u\n",
                stats.stream_sync_calls.load() - stream_before,
                stats.sync_producer_calls.load() - sync_before, bad);
}

static void test_stream_honesty_control() {
    MockDevice dev;
    float dst[4] = {1, 2, 3, 4};
    const float src[4] = {9, 9, 9, 9};
    char s1[4], s2[4];
    dev.launch(dst, src, sizeof(src), s1);
    dev.complete(s2);
    CHECK(dev.inflight() == 1);
    CHECK(dst[0] == 1.0f);
    dev.complete(s1);
    CHECK(dev.inflight() == 0);
    CHECK(dst[0] == 9.0f);
    std::printf("stream-honesty control: waiting on the wrong stream leaves the producer in "
                "flight and the buffer stale\n");
}

static void test_status_propagation() {
    Fixture fx;
    fx.init(1, 16, 1);
    MockFabric fab;
    RankCtx rc;
    all_devices.clear();
    setup_rank(rc, fx, 0, &fab, false, false);
    F32HostReduction red;
    CHECK(red.begin(rc.e, fx.bs * fx.k_cand) == HM_ENGINE_OK);
    inject.sync_fail.store(true);
    const hm_engine_status_t stock =
        red.finish(rc.e, rc.e.dspine2_cand_vals, rc.e.dspine2_step_scores_pin);
    inject.sync_fail.store(false);
    CHECK(stock == HM_ENGINE_E_HIP);
    const uint32_t gathers_before = stats.gather_calls.load();
    setup_rank(rc, fx, 0, &fab, true, false);
    ops::set_ctx(rc.e.producer_stream, nullptr);
    rc.e.dspine2_greedy_head.off[0] = fx.off[0];
    rc.e.dspine2_greedy_head.off[1] = fx.off[1];
    rc.e.dspine2_greedy_head.off[2] = fx.off[2];
    rc.e.dspine2_greedy_head.rows[0] = fx.rows[0];
    rc.e.dspine2_greedy_head.rows[1] = fx.rows[1];
    rc.e.dspine2_greedy_head.rows[2] = fx.rows[2];
    rc.e.dspine2_greedy_head.agreed = rc.e.dspine2_greedy_head.capable = true;
    rc.e.dspine2_greedy_head.valid = true;
    uint32_t *ids = rc.ids.data();
    for (uint32_t c = 0; c < fx.k_cand; ++c) ids[c] = fx.id_at(1, 1, 0, c);
    inject.sync_fail.store(true);
    Dspine2GreedyTailPlan plan{};
    bool owner = false;
    const hm_engine_status_t repaired = dspine2_greedy_gather_step(
        rc.e, rc.e.dspine2_greedy_head, ids, fx.bs, fx.k_cand, 1, 1u, fx.target_k,
        rc.e.dspine2_step_scores_pin, rc.e.dspine2_step_scores_pin, plan, owner);
    inject.sync_fail.store(false);
    CHECK(repaired == HM_ENGINE_E_HIP);
    CHECK(stats.gather_calls.load() == gathers_before);
    std::printf("status propagation: stock finish=%d repaired gather_step=%d (both "
                "HM_ENGINE_E_HIP=%d), gathers issued on failure=%u\n",
                int(stock), int(repaired), int(HM_ENGINE_E_HIP),
                stats.gather_calls.load() - gathers_before);
}

static void test_cancellation() {
    Fixture fx;
    fx.init(1, 16, 1);
    MockFabric fab;
    RankCtx rc;
    all_devices.clear();
    setup_rank(rc, fx, 0, &fab, true, false);
    ops::set_ctx(rc.e.producer_stream, nullptr);
    rc.e.dspine2_greedy_head.off[0] = fx.off[0];
    rc.e.dspine2_greedy_head.off[1] = fx.off[1];
    rc.e.dspine2_greedy_head.off[2] = fx.off[2];
    rc.e.dspine2_greedy_head.rows[0] = fx.rows[0];
    rc.e.dspine2_greedy_head.rows[1] = fx.rows[1];
    rc.e.dspine2_greedy_head.rows[2] = fx.rows[2];
    rc.e.dspine2_greedy_head.agreed = rc.e.dspine2_greedy_head.capable = true;
    rc.e.dspine2_greedy_head.valid = true;
    uint32_t *ids = rc.ids.data();
    for (uint32_t c = 0; c < fx.k_cand; ++c) ids[c] = fx.id_at(7, 1, 0, c);
    const uint32_t gathers_before = stats.gather_calls.load();
    inject.abort.store(true);
    Dspine2GreedyTailPlan plan{};
    bool owner = false;
    const hm_engine_status_t st = dspine2_greedy_gather_step(
        rc.e, rc.e.dspine2_greedy_head, ids, fx.bs, fx.k_cand, 1, 1u, fx.target_k,
        rc.e.dspine2_step_scores_pin, rc.e.dspine2_step_scores_pin, plan, owner);
    inject.abort.store(false);
    CHECK(st == HM_ENGINE_E_HIP);
    CHECK(stats.gather_calls.load() == gathers_before);
    for (uint32_t d : rc.drafts) CHECK(d == UINT32_MAX);
    inject.gather_fail.store(true);
    const hm_engine_status_t st2 = dspine2_greedy_gather_step(
        rc.e, rc.e.dspine2_greedy_head, ids, fx.bs, fx.k_cand, 1, 1u, fx.target_k,
        rc.e.dspine2_step_scores_pin, rc.e.dspine2_step_scores_pin, plan, owner);
    inject.gather_fail.store(false);
    CHECK(st2 == HM_ENGINE_E_RDMA);
    for (uint32_t d : rc.drafts) CHECK(d == UINT32_MAX);
    std::printf("cancellation: abort -> %d, transport refusal -> %d, no draft committed, no "
                "gather on abort\n",
                int(st), int(st2));
}

static void test_rejected_calls_do_not_sync() {
    Fixture fx;
    fx.init(1, 16, 1);
    MockFabric fab;
    RankCtx rc;
    all_devices.clear();
    setup_rank(rc, fx, 0, &fab, true, false);
    ops::set_ctx(rc.e.producer_stream, nullptr);
    rc.e.dspine2_greedy_head.off[0] = fx.off[0];
    rc.e.dspine2_greedy_head.off[1] = fx.off[1];
    rc.e.dspine2_greedy_head.off[2] = fx.off[2];
    rc.e.dspine2_greedy_head.rows[0] = fx.rows[0];
    rc.e.dspine2_greedy_head.rows[1] = fx.rows[1];
    rc.e.dspine2_greedy_head.rows[2] = fx.rows[2];
    rc.e.dspine2_greedy_head.agreed = rc.e.dspine2_greedy_head.capable = true;
    rc.e.dspine2_greedy_head.valid = true;
    uint32_t *ids = rc.ids.data();
    for (uint32_t c = 0; c < fx.k_cand; ++c) ids[c] = fx.id_at(9, 1, 0, c);
    const uint32_t sync_before = stats.sync_producer_calls.load();
    const uint32_t stream_before = stats.stream_sync_calls.load();
    Dspine2GreedyTailPlan plan{};
    bool owner = false;
    CHECK(dspine2_greedy_gather_step(rc.e, rc.e.dspine2_greedy_head, ids, 0, fx.k_cand, 1, 1u,
                                     fx.target_k, rc.pin.data(), rc.pin.data(), plan,
                                     owner) == HM_ENGINE_E_INVALID);
    CHECK(dspine2_greedy_gather_step(rc.e, rc.e.dspine2_greedy_head, ids, fx.bs, 0, 1, 1u,
                                     fx.target_k, rc.pin.data(), rc.pin.data(), plan,
                                     owner) == HM_ENGINE_E_INVALID);
    Dspine2GreedyHeadView bad = rc.e.dspine2_greedy_head;
    bad.capable = false;
    CHECK(dspine2_greedy_gather_step(rc.e, bad, ids, fx.bs, fx.k_cand, 1, 1u, fx.target_k,
                                     rc.pin.data(), rc.pin.data(), plan,
                                     owner) == HM_ENGINE_E_PROTOCOL);
    CHECK(stats.sync_producer_calls.load() == sync_before);
    CHECK(stats.stream_sync_calls.load() == stream_before);
    CHECK(rc.dev->inflight() == 0);
    std::printf("rejected calls: no producer wait, no producer-memory read (invalid shape and "
                "ineligible view)\n");
}

static void test_zero_total() {
    // Every candidate id lands in a shard gap: nothing to transfer, but the destination must
    // still be a valid buffer because the transport rejects a null destination first.
    Fixture fx;
    fx.init(1, 16, 1);
    fx.rows[2] = 30000; // gap [116208, 129280)
    fx.all_gap = true;
    uint32_t mask = 1u;
    std::vector<uint32_t> masks(HM_RDMA_WORLD_SIZE, mask);
    const uint32_t pre = masks[0];
    RunResult rr;
    run_all_ranks(fx, rr, 1, 5000, true, 0.0, true, false, false, masks);
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) CHECK(rr.st[r] == HM_ENGINE_OK);
    std::vector<float> g;
    fx.gold(5000, 1, pre, g);
    uint32_t bad = 0;
    for (size_t i = 0; i < g.size() && i < rr.ranks[0].recon.size(); ++i)
        if (std::memcmp(&rr.ranks[0].recon[i], &g[i], 4) != 0) ++bad;
    CHECK(bad == 0);
    CHECK(rr.ranks[0].owner);
    std::printf("zero-total gather: all three ranks OK, owner=%d, bad_bits=%u\n",
                int(rr.ranks[0].owner), bad);
}

static void test_single_stream_regression() {
    Fixture fx;
    fx.init(2, 64, 7);
    fx.off[0] = 0;
    fx.rows[0] = uint32_t(kVocab);
    fx.off[1] = fx.rows[1] = 0;
    fx.off[2] = fx.rows[2] = 0;
    uint32_t mask = 0;
    for (uint32_t b = 0; b < fx.bs; ++b) mask |= (1u << b);
    std::vector<uint32_t> masks(HM_RDMA_WORLD_SIZE, mask);
    const uint32_t gathers_before = stats.gather_calls.load();
    const uint32_t sync_before = stats.sync_producer_calls.load();
    RunResult rr;
    run_all_ranks(fx, rr, 2, 3000, true, 0.0, false, false, true, masks);
    CHECK(rr.st[0] == HM_ENGINE_OK);
    CHECK(stats.gather_calls.load() == gathers_before);
    CHECK(stats.sync_producer_calls.load() - sync_before == 1);
    std::vector<float> g;
    fx.gold(3000, 2, masks[0], g);
    uint32_t bad = 0;
    for (size_t i = 0; i < g.size() && i < rr.ranks[0].recon.size(); ++i)
        if (std::memcmp(&rr.ranks[0].recon[i], &g[i], 4) != 0) ++bad;
    CHECK(bad == 0);
    std::printf("single-stream regression: disconnected rank takes the stock dense path, "
                "gathers=%u, barriers=%u, bad_bits=%u\n",
                stats.gather_calls.load() - gathers_before,
                stats.sync_producer_calls.load() - sync_before, bad);
}

static void test_sampled_regression() {
    Fixture fx;
    fx.init(2, 64, 7);
    uint32_t mask = 0;
    for (uint32_t b = 0; b < fx.bs; ++b) mask |= (1u << b);
    std::vector<uint32_t> masks(HM_RDMA_WORLD_SIZE, mask);
    const uint32_t gathers_before = stats.gather_calls.load();
    RunResult rr;
    run_all_ranks(fx, rr, 2, 4000, false, 0.0, true, false, false, masks);
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) CHECK(rr.st[r] == HM_ENGINE_OK);
    CHECK(stats.gather_calls.load() == gathers_before);
    CHECK(rr.ranks[0].wire_len == 76u);
    std::printf("sampled regression: no gather, wire length=%u, drafts=%u/%u\n",
                rr.ranks[0].wire_len, rr.ranks[0].drafts[2 * kDspine2Slots],
                rr.ranks[1].drafts[2 * kDspine2Slots]);
}

static void test_shape_sweep_pure() {
    uint32_t cases = 0, positions = 0, bad = 0;
    for (uint32_t bs : {1u, 2u, 7u, 16u})
        for (uint32_t k : {16u, 64u, 1024u})
            for (uint32_t j = 1; j <= 7; ++j) {
                Fixture fx;
                fx.init(bs, k, 7);
                for (uint32_t b = 0; b < bs; ++b) fx.target_k[b] = uint8_t(1u + (b * 3u + j) % 8u);
                uint32_t ran_mask = 0;
                for (uint32_t b = 0; b < bs; ++b)
                    if (1u < fx.target_k[b]) ran_mask |= (1u << b);
                std::vector<uint32_t> ids(size_t(bs) * k);
                for (uint32_t b = 0; b < bs; ++b)
                    for (uint32_t c = 0; c < k; ++c) ids[size_t(b) * k + c] = fx.id_at(77, j, b, c);
                uint32_t count[HM_RDMA_WORLD_SIZE]{};
                CHECK(dspine2_greedy_step_counts(ids.data(), bs, k, j, ran_mask, fx.target_k,
                                                 fx.off, fx.rows, count) == HM_ENGINE_OK);
                Dspine2GreedyTailPlan plan{};
                dspine2_greedy_step_offsets(count, plan);
                std::vector<float> wire(plan.total_bytes / 4 + 1);
                size_t cursor = 0;
                for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
                    std::vector<float> local(size_t(bs) * k, 0.0f);
                    for (uint32_t b = 0; b < bs; ++b)
                        for (uint32_t c = 0; c < k; ++c) {
                            const uint32_t id = ids[size_t(b) * k + c];
                            if (id >= uint32_t(kVocab)) { local[size_t(b) * k + c] = -INFINITY; continue; }
                            if (fx.owner_of(id) == int(r))
                                local[size_t(b) * k + c] = score_value(id, 77);
                        }
                    CHECK(dspine2_greedy_pack(ids.data(), bs, k, j, ran_mask, fx.target_k, fx.off,
                                              fx.rows, r, local.data(), wire.data() + cursor,
                                              count[r]) == HM_ENGINE_OK);
                    cursor += count[r];
                }
                std::vector<float> out(size_t(bs) * k);
                CHECK(dspine2_greedy_reconstruct(ids.data(), bs, k, j, ran_mask, fx.target_k,
                                                 fx.off, fx.rows, plan, wire.data(),
                                                 out.data()) == HM_ENGINE_OK);
                std::vector<float> g;
                fx.gold(77, j, ran_mask, g);
                for (size_t i = 0; i < g.size(); ++i) {
                    if (std::memcmp(&out[i], &g[i], 4) != 0) ++bad;
                    if (((ran_mask >> (i / k)) & 1u) && j < fx.target_k[i / k]) ++positions;
                }
                ++cases;
            }
    CHECK(bad == 0);
    std::printf("pure shape sweep: cases=%u active_positions=%u mismatching_bits=%u\n", cases,
                positions, bad);
}

}  // namespace hmrt

int main(int argc, char **argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    auto run = [&](const char *name, void (*fn)()) {
        if (only.empty() || only == name) fn();
    };
    run("honesty", hmrt::test_stream_honesty_control);
    run("depths", hmrt::test_every_depth_ordering_fault);
    run("streams", hmrt::test_streams_differ_parity);
    run("status", hmrt::test_status_propagation);
    run("cancel", hmrt::test_cancellation);
    run("rejected", hmrt::test_rejected_calls_do_not_sync);
    run("zero", hmrt::test_zero_total);
    run("single", hmrt::test_single_stream_regression);
    run("sampled", hmrt::test_sampled_regression);
    run("shapes", hmrt::test_shape_sweep_pure);
    std::printf("checks=%d failures=%d\n", checks, failures);
    return failures ? 1 : 0;
}