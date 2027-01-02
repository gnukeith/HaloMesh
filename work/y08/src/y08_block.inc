// y08_main.cpp - differential harness: verbatim reference-v8 baseline vs the y08 certificate.
//
// Build: see run.sh.  No HIP, no network, no model files.  CPU only.
#include "y08_shim.hpp"
#include "y08_cert.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

using namespace hmrt;

// The real call site is dspine2.cpp:1803:
//   dspine2_stream_min_cum_prob(double(e.dspine2_min_cum_prob), dinkelbach_streams)
// with e.dspine2_min_cum_prob a float (runtime_internal.hpp:1518).  Mirror it exactly: the
// threshold is double(0.30f), NOT the double literal 0.30 (they differ by 4.0e-8 relative).
constexpr float kBaseMinCumProb = 0.30f;
inline double theta_for(uint32_t active_streams) {
    return dspine2_stream_min_cum_prob(double(kBaseMinCumProb), active_streams);
}

namespace {

// ---------------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------------
struct Gen {
    uint64_t s;
    explicit Gen(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double u01() { return double(next() >> 11) * 0x1.0p-53; }
    float uni(float lo, float hi) { return float(double(lo) + (double(hi) - double(lo)) * u01()); }
};

struct Log {
    std::ostringstream o;
    uint64_t checks = 0, fails = 0;
    void check(bool ok, const std::string &name) {
        ++checks;
        if (!ok) {
            ++fails;
            o << "FAIL " << name << "\n";
        }
    }
    void note(const std::string &s) { o << s << "\n"; }
};

// ---------------------------------------------------------------------------------
// Counters (modelled, never timings)
// ---------------------------------------------------------------------------------
struct Counters {
    // baseline (reference-v8 tail path)
    uint64_t b_score_payload = 0;   // RDMA payload bytes for the score allreduce
    uint64_t b_score_rounds = 0;    // RDMA rounds for the score allreduce
    uint64_t b_agree_bytes = 0;     // inline agree payload bytes
    uint64_t b_agree_rounds = 0;
    uint64_t b_host_copy = 0;       // host memcpy of the reduced score block
    uint64_t b_producer_syncs = 0;  // device->host syncs before the score reduction
    uint64_t b_inline_waits = 0;     // inline exchange completions
    uint64_t b_exp = 0;             // host std::exp evaluations (analytic, per rank)
    uint64_t b_depths = 0;
    // certificate path
    uint64_t c_wire_bytes = 0;
    uint64_t c_rounds = 0;
    uint64_t c_d2h_bests = 0;       // D2H of the per-sequence local bests
    uint64_t c_d2h_scores = 0;      // D2H of the rank's own score slice
    uint64_t c_producer_syncs = 0;
    uint64_t c_inline_waits = 0;
    uint64_t c_exp_depth0 = 0;     // depth 0 uses the replicated rows: per rank
    uint64_t c_exp_local = 0;      // partial-sum std::exp, summed over the 3 ranks
    uint64_t c_exp_combine = 0;    // tier-0 combine std::exp, paid by every rank
    uint64_t c_depths = 0;
    uint64_t c_tier0 = 0, c_tier1 = 0, c_tier2 = 0, c_tier3 = 0;
    uint64_t c_amb_groups = 0;      // (depth, set) groups that needed tier >= 2
    uint64_t c_repair_bytes = 0;
    uint64_t c_repair_rounds = 0;
    uint64_t c_journal_bytes = 0;
};

// ---------------------------------------------------------------------------------
// Synthetic block: ids from the verbatim merge (unordered, production shaped),
// dots = the true owner score per slot.
// ---------------------------------------------------------------------------------
enum class Pat { Peaked, Flat, Ties, Extremes, Wide, TwoRankGap, Tuned };

struct Case {
    uint32_t bs = 0, K = 0, k_cand = 1024;
    std::vector<uint32_t> ids;   // bs*K*k_cand
    std::vector<float> dots;     // bs*K*k_cand
    uint32_t counts[16]{};
    uint32_t target_k[16]{};
    const uint32_t *row_ids(uint32_t b, uint32_t j) const {
        return ids.data() + (size_t(b) * K + j) * k_cand;
    }
    const float *row_dots(uint32_t b, uint32_t j) const {
        return dots.data() + (size_t(b) * K + j) * k_cand;
    }
};

const y08::Vocab g_vocab = y08::make_vocab(129280);

// Score multiset for one row, then scattered over the (unordered) id row.
std::vector<float> row_scores(Gen &g, Pat pat, uint32_t k, double alpha) {
    std::vector<float> v(k);
    switch (pat) {
        case Pat::Peaked:
            for (uint32_t i = 0; i < k; ++i)
                v[i] = float(-double(i) * alpha - 0.25 * g.u01());
            break;
        case Pat::Flat:
            for (uint32_t i = 0; i < k; ++i) v[i] = g.uni(-6.0f, 6.0f);
            break;
        case Pat::Ties:
            for (uint32_t i = 0; i < k; ++i) v[i] = float(int(g.next() % 9u) - 4) * 0.5f;
            break;
        case Pat::Extremes: {
            static const float vals[] = {-std::numeric_limits<float>::max(),
                                         -1.0e30f, -1.0f, -0.0f, 0.0f,
                                         std::numeric_limits<float>::denorm_min(),
                                         1.0e-30f, 1.0f, 1.0e30f,
                                         std::numeric_limits<float>::max()};
            for (uint32_t i = 0; i < k; ++i) v[i] = vals[g.next() % (sizeof(vals) / sizeof(vals[0]))];
            break;
        }
        case Pat::Wide:
            for (uint32_t i = 0; i < k; ++i) v[i] = float(-double(i) * alpha * 4.0);
            break;
        case Pat::TwoRankGap:
            // rank 0 owns the top block, the other two ranks sit far below: the case where
            // a local-best-shifted partial sum badly overestimates the true denominator.
            for (uint32_t i = 0; i < k; ++i) v[i] = float(-double(i) * alpha - 6.0);
            v[0] = 0.0f;
            break;
        case Pat::Tuned:
            for (uint32_t i = 0; i < k; ++i) v[i] = float(-double(i) * alpha);
            break;
    }
    return v;
}

Case make_case(uint32_t bs, uint32_t K, uint64_t seed, Pat pat, double alpha,
               double alpha_first = -1.0) {
    Gen g(seed);
    Case c;
    c.bs = bs;
    c.K = K;
    const size_t rows = size_t(bs) * K;
    c.ids.assign(rows * c.k_cand, UINT32_MAX);
    c.dots.assign(rows * c.k_cand, -INFINITY);
    std::vector<uint32_t> loc_ids(3 * 1024);
    std::vector<float> loc_vals(3 * 1024);
    for (size_t row = 0; row < rows; ++row) {
        // Per-rank local top-1024 with a production-shaped permutation, then the verbatim
        // unordered merge.  The merge output order is deliberately NOT sorted.
        for (uint32_t r = 0; r < 3u; ++r) {
            uint64_t off = g.next() % uint64_t(g_vocab.size[r]);
            const uint32_t perm = 997u;
            for (uint32_t i = 0; i < 1024u; ++i) {
                uint32_t local = uint32_t((uint64_t(i) * perm + off) % uint64_t(g_vocab.size[r]));
                loc_ids[size_t(r) * 1024 + i] = uint32_t(g_vocab.off[r]) + local;
                loc_vals[size_t(r) * 1024 + i] = g.uni(-8.0f, 8.0f);
            }
        }
        dspine2_merge_topk(loc_ids.data(), loc_vals.data(), 1, 1024, 1024,
                           c.ids.data() + row * 1024, c.dots.data() + row * 1024, false);
        // Overwrite the scores with the pattern (ids keep the merged, unordered order).
        // Per-row peakedness so different depths and streams land on different denominators.
        const bool first_row = (row % K) == 0;
        const double base_a = (first_row && alpha_first >= 0.0) ? alpha_first : alpha;
        const double a_row = base_a * (0.7 + 0.6 * g.u01());
        std::vector<float> sc = row_scores(g, pat, 1024, a_row);
        for (uint32_t i = 1024; i > 1u; --i)
            std::swap(sc[i - 1], sc[size_t(g.next() % i)]);
        for (uint32_t i = 0; i < 1024u; ++i) c.dots[row * 1024 + i] = sc[i];
    }
    for (uint32_t b = 0; b < 16u; ++b) {
        c.counts[b] = K;
        c.target_k[b] = K;
    }
    return c;
}

// Local score array for one rank: the owner dot at owned positions, 0.0f elsewhere.
void build_local(const Case &c, uint32_t j, int rank, std::vector<float> &out) {
    out.assign(size_t(c.bs) * c.k_cand, 0.0f);
    for (uint32_t b = 0; b < c.bs; ++b) {
        const uint32_t *ids = c.row_ids(b, j);
        const float *dots = c.row_dots(b, j);
        for (uint32_t i = 0; i < c.k_cand; ++i) {
            if (ids[i] >= 129280u) continue;
            if (y08::owner_of(ids[i], g_vocab) == rank) out[size_t(b) * c.k_cand + i] = dots[i];
        }
    }
}

// ---------------------------------------------------------------------------------
// Vernier rows: put a row's baseline step prob on a chosen target.
// ---------------------------------------------------------------------------------
// The greedy predicate compares two doubles, so the ambiguous / repair paths can only be
// exercised by CONSTRUCTING a row whose baseline value sits on the threshold.  One float32
// score has a ~6e-8 relative grid, which places the denominator to only ~1e-7 relative.
// A cascade of vernier slots removes that floor: slot m carries the term
// t_m = exp(s_m - best_v), and its own float32 grid moves the denominator by only
// t_m * 6e-8 * |s_m|, so every stage shrinks the reachable residual by ~1e-6.
struct KnifeRow {
    std::vector<uint32_t> ids;
    std::vector<float> dots;
    uint32_t k = 1024;
    uint32_t top = 0;               // slot holding the maximum score (0.0f)
    std::vector<uint32_t> vernier;  // tuning slots, coarse to fine
    uint32_t search = 0;            // slot reserved for the boundary search
};

double row_step_prob(const uint32_t *ids, const float *dots, uint32_t k) {
    Engine e;
    SeqState s;
    uint32_t tok = 0;
    double p = 0.0;
    if (dspine2_select_token(e, s, ids, dots, k, true, 1, 1, nullptr, &tok, &p) != HM_ENGINE_OK)
        return -1.0;
    return p;
}

// Shape the row: `top` carries 0.0f (the maximum, so best_v == 0.0f), every other valid
// slot carries a strictly negative decaying score, and the vernier / search slots are
// parked far below so they contribute a negligible term until tuned.
//
// The pattern is PERMUTED over the slots, not assigned in slot order: dspine2_merge_topk
// returns a row that is blocked by rank, so a slot-ordered pattern would hand rank 0 the
// whole denominator and make the three-way combine trivial.  That defect was caught by
// CE-K: with slot-ordered scores rank 1's terms summed to 3.2e-50, so no per-rank exp
// divergence could ever move the decision.  `jitter` picks a different permutation and
// perturbs the shape, so a retry explores a different rounding pattern.
void shape_row(KnifeRow &r, double alpha, bool with_nan, uint64_t jitter = 0) {
    std::vector<uint32_t> valid;
    for (uint32_t i = 0; i < r.k; ++i)
        if (r.ids[i] < 129280u) valid.push_back(i);
    const size_t n = valid.size();
    r.top = valid.front();
    r.vernier.clear();
    for (size_t s = 0; s < 4u; ++s) r.vernier.push_back(valid[n - 1u - s]);
    r.search = valid[n - 6u];
    const uint32_t nan_slot = valid[n / 2u];
    for (uint32_t i = 0; i < r.k; ++i) r.dots[i] = -INFINITY;
    r.dots[r.top] = 0.0f;
    r.dots[r.search] = -40.0f;
    for (uint32_t v : r.vernier) r.dots[v] = -40.0f;
    if (with_nan) r.dots[nan_slot] = std::numeric_limits<float>::quiet_NaN();

    std::vector<uint32_t> pat;
    for (uint32_t i : valid) {
        if (i == r.top || i == r.search) continue;
        if (with_nan && i == nan_slot) continue;
        bool is_v = false;
        for (uint32_t v : r.vernier)
            if (i == v) is_v = true;
        if (!is_v) pat.push_back(i);
    }
    uint64_t z = 0x9e3779b97f4a7c15ULL ^ (jitter * 0xbf58476d1ce4e5b9ULL);
    for (size_t i = pat.size(); i > 1u; --i) {
        z += 0x9e3779b97f4a7c15ULL;
        uint64_t t = z;
        t = (t ^ (t >> 30)) * 0xbf58476d1ce4e5b9ULL;
        t = (t ^ (t >> 27)) * 0x94d049bb133111ebULL;
        t ^= t >> 31;
        std::swap(pat[i - 1u], pat[size_t(t % i)]);
    }
    for (size_t i = 0; i < pat.size(); ++i) {
        double v = -double(i + 1u) * alpha;
        if (jitter) {
            uint64_t w = jitter * 0x9e3779b97f4a7c15ULL + uint64_t(i + 1u) * 0xbf58476d1ce4e5b9ULL;
            w ^= w >> 31;
            v -= 0.05 * double(w % 10007u) / 10007.0;
        }
        r.dots[pat[i]] = float(v);
    }
}

// Pick alpha so the shaped row's prob is ~1% above the target: the vernier cascade can
// only ADD positive terms to the denominator, so it can only lower the prob.
double shape_alpha(KnifeRow &r, double target, bool with_nan, uint64_t jitter = 0) {
    double lo = 0.01, hi = 5.0;
    for (int it = 0; it < 200; ++it) {
        const double a = 0.5 * (lo + hi);
        shape_row(r, a, with_nan, jitter);
        const double p = row_step_prob(r.ids.data(), r.dots.data(), r.k);
        if (p > target * 1.01) hi = a; else lo = a;
    }
    const double a = 0.5 * (lo + hi);
    shape_row(r, a, with_nan, jitter);
    return a;
}

// Tune the vernier cascade so the row's step prob is as close as possible to `target`.
// Each stage bisects its own slot only; the terms are additive in the denominator, so a
// later stage can only improve on an earlier one.
double tune_row(KnifeRow &r, double target, double &rel_out) {
    double rel = 1e300, prob = 0.0;
    for (int sweep = 0; sweep < 2; ++sweep) {
        for (uint32_t slot : r.vernier) {
            double lo = 1e-4, hi = 40.0, best_x = 40.0, stage_rel = 1e300, stage_p = 0.0;
            {  // seed with the current value so a stage can never make things worse
                const double x0 = -double(r.dots[slot]);
                const double p0 = row_step_prob(r.ids.data(), r.dots.data(), r.k);
                const double rl = std::fabs(p0 - target) / target;
                if (rl < stage_rel) {
                    stage_rel = rl;
                    best_x = x0;
                    stage_p = p0;
                }
            }
            for (int it = 0; it < 200; ++it) {
                const double x = 0.5 * (lo + hi);
                if (float(-x) == float(-lo) || float(-x) == float(-hi)) break;
                r.dots[slot] = float(-x);
                const double p = row_step_prob(r.ids.data(), r.dots.data(), r.k);
                const double rl = std::fabs(p - target) / target;
                if (rl < stage_rel) {
                    stage_rel = rl;
                    best_x = x;
                    stage_p = p;
                }
                if (p > target) hi = x; else lo = x;
            }
            r.dots[slot] = float(-best_x);
            rel = stage_rel;
            prob = stage_p;
        }
    }
    rel_out = rel;
    return prob;
}

// Bisect a monotone scalar knob x (applied as the float32 score -x) for f(x) == target.
template <class Setter, class F>
double bisect_value(double lo, double hi, Setter set, F f, double target, double &achieved) {
    set(lo);
    const double flo = f();
    set(hi);
    const double fhi = f();
    const bool inc = (fhi > flo);
    double best_x = lo, best_d = std::fabs(flo - target);
    if (std::fabs(fhi - target) < best_d) {
        best_d = std::fabs(fhi - target);
        best_x = hi;
    }
    for (int it = 0; it < 200; ++it) {
        const double x = 0.5 * (lo + hi);
        if (float(-x) == float(-lo) || float(-x) == float(-hi)) break;
        set(x);
        const double fx = f();
        if (std::fabs(fx - target) < best_d) {
            best_d = std::fabs(fx - target);
            best_x = x;
        }
        if ((fx > target) == inc) hi = x; else lo = x;
    }
    set(best_x);
    achieved = f();
    return best_x;
}

// ---------------------------------------------------------------------------------
// Baseline: the verbatim v8 tail decision path, one block.
// ---------------------------------------------------------------------------------
struct StepAgree {
    uint32_t active_mask;
    uint32_t toks[16];
};

struct BlockResult {
    hm_engine_status_t st = HM_ENGINE_OK;
    std::vector<std::array<uint32_t, 16>> tokens;  // per depth
    std::vector<uint32_t> masks;                   // per depth (after the step)
    std::vector<std::array<double, 16>> cum;       // per depth
    uint32_t depths_run = 0;
};

void set_engines(Engine e[3]) {
    for (int r = 0; r < 3; ++r) {
        e[r].cfg.rank = unsigned(r);
        e[r].fabric.connected = true;
        for (int p = 0; p < 3; ++p) e[r].fabric.peer_link[p] = -1;
        for (int l = 0; l < 2; ++l) e[r].fabric.peer_link[sim().link_to_rank[r][l]] = l;
    }
}

// Two-pass simulated inline exchange so the verbatim agree function runs unmodified.
hm_engine_status_t agree_all(Engine e[3], hm_engine_status_t sel_st, const StepAgree &local,
                             uint32_t owner, StepAgree &agreed, bool &ranks_agree) {
    StepAgree tmp[3]{};
    sim().staging = true;
    for (int r = 0; r < 3; ++r)
        dspine2_agree_error_and_payload(e[r], sel_st, &local, sizeof(local), &tmp[r], owner);
    sim().staging = false;
    hm_engine_status_t st[3];
    StepAgree got[3]{};
    for (int r = 0; r < 3; ++r)
        st[r] = dspine2_agree_error_and_payload(e[r], sel_st, &local, sizeof(local), &got[r], owner);
    ranks_agree = (st[0] == st[1] && st[1] == st[2] && got[0].active_mask == got[1].active_mask &&
                   got[1].active_mask == got[2].active_mask &&
                   std::memcmp(got[0].toks, got[1].toks, sizeof(got[0].toks)) == 0 &&
                   std::memcmp(got[1].toks, got[2].toks, sizeof(got[1].toks)) == 0);
    agreed = got[0];
    return st[0];
}


// Allgather of a small payload over the existing inline exchange: every rank ends up with
// all three ranks' payloads.  dspine2_agree_error_and_payload only hands back the owner's
// payload, so the certificate needs this.  The checks mirror that function, except for the
// disconnected-fabric case: the agree helper returns local_st there, which would let the
// certificate run on one rank's data alone.  Fail fast instead.
hm_engine_status_t inline_allgather(Engine &e, hm_engine_status_t local_st, const void *payload,
                                    uint32_t bytes, void *out3) {
    if (!e.fabric.connected) return HM_ENGINE_E_RDMA;
    if (bytes && (!payload || !out3)) return HM_ENGINE_E_INVALID;
    hm_rdma_inline_exchange_t ex{};
    if (sizeof(uint32_t) + bytes > sizeof(ex.local)) return HM_ENGINE_E_INVALID;
    ex.length = uint32_t(sizeof(uint32_t)) + bytes;
    const uint32_t local_code = uint32_t(local_st);
    std::memcpy(ex.local, &local_code, sizeof(local_code));
    if (bytes) std::memcpy(ex.local + sizeof(local_code), payload, bytes);
    auto st = exchange_inline(e, ex, 0);
    if (st != HM_ENGINE_OK) return st;
    uint32_t codes[3] = {local_code, 0u, 0u};
    for (int p = 0; p < 2; ++p) std::memcpy(&codes[p + 1], ex.peer[p], sizeof(uint32_t));
    std::sort(codes, codes + 3);
    for (uint32_t c : codes)
        if (c != uint32_t(HM_ENGINE_OK)) return hm_engine_status_t(c);
    if (!bytes) return HM_ENGINE_OK;
    uint8_t *out = static_cast<uint8_t *>(out3);
    std::memcpy(out + size_t(e.cfg.rank) * bytes, ex.local + sizeof(local_code), bytes);
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (r == e.cfg.rank) continue;
        const int link = e.fabric.peer_link[r];
        if (link < 0 || unsigned(link) >= HM_RDMA_LINKS) return HM_ENGINE_E_PROTOCOL;
        std::memcpy(out + size_t(r) * bytes, ex.peer[link] + sizeof(uint32_t), bytes);
    }
    return HM_ENGINE_OK;
}

// Two-pass driver so the allgather runs on all three simulated ranks, as with agree_all.
hm_engine_status_t allgather_all(Engine e[3], const hm_engine_status_t st[3],
                                 const void *const payload[3], uint32_t bytes, void *out3[3]) {
    hm_engine_status_t r[3]{};
    sim().staging = true;
    for (int i = 0; i < 3; ++i) r[i] = inline_allgather(e[i], st[i], payload[i], bytes, out3[i]);
    sim().staging = false;
    for (int i = 0; i < 3; ++i) r[i] = inline_allgather(e[i], st[i], payload[i], bytes, out3[i]);
    return r[0];
}

BlockResult run_baseline(const Case &c, double theta, uint64_t step_id, Counters &ct,
                         bool &ranks_agree_all) {
    BlockResult out;
    ranks_agree_all = true;
    Engine e[3];
    set_engines(e);
    SeqState seqs[16];
    Dspine2Batch batch;
    batch.size = c.bs;
    for (uint32_t b = 0; b < c.bs; ++b) {
        seqs[b].seq_id = 100u + b;
        seqs[b].emitted = b;
        seqs[b].sp.temperature = 0.f;
        seqs[b].sp.top_p = 1.f;
        seqs[b].sp.top_k = 0u;
        seqs[b].sp.seed = 0xABC0ULL + b;
        batch.slots[b].count = c.counts[b];
        batch.slots[b].slot = b;
    }
    double cum[16], step_probs[16];
    uint32_t active_mask = 0;
    for (uint32_t b = 0; b < c.bs; ++b) {
        cum[b] = 1.0;
        step_probs[b] = 1.0;
        if (1u < c.target_k[b]) active_mask |= (1u << b);
    }
    std::vector<float> local[3];
    std::vector<float> merged(size_t(c.bs) * c.k_cand);

    for (uint32_t j = 0; j < c.K; ++j) {
        if (j > 0 && !active_mask) break;
        const uint32_t ran_mask = active_mask;
        const bool replicated = (j == 0);  // depth 0 uses the Pass-1 allgather result
        if (!replicated) {
            for (int r = 0; r < 3; ++r) build_local(c, j, r, local[r]);
            // merged = (p0 + p1) + p2, exactly as the reduced buffer is consumed
            for (uint32_t b = 0; b < c.bs; ++b) {
                const uint32_t *ids = c.row_ids(b, j);
                for (uint32_t i = 0; i < c.k_cand; ++i) {
                    const size_t idx = size_t(b) * c.k_cand + i;
                    if (ids[i] >= 129280u) {
                        merged[idx] = -INFINITY;
                        continue;
                    }
                    const int ow = y08::owner_of(ids[i], g_vocab);
                    const float p0 = (ow == 0) ? local[0][idx] : 0.0f;
                    const float p1 = (ow == 1) ? local[1][idx] : 0.0f;
                    const float p2 = (ow == 2) ? local[2][idx] : 0.0f;
                    const float a = p0 + p1;
                    merged[idx] = a + p2;
                }
            }
            const uint32_t n = c.bs * c.k_cand;
            const uint32_t pad = (n + 31u) & ~31u;
            const uint32_t bytes = pad * 4u;
            ct.b_score_payload += bytes;
            ct.b_score_rounds += (bytes >= kPrefillModeBytes) ? 2u : 1u;
            ct.b_host_copy += size_t(n) * 4u;
            ct.b_producer_syncs += 1;
            ct.b_inline_waits += 2;  // score-reduction completion + the agree exchange
            ct.b_agree_bytes += 4u + sizeof(StepAgree);
            ct.b_agree_rounds += 1;
            ++ct.b_depths;
        } else {
            ct.b_inline_waits += 1;
            ct.b_agree_bytes += 4u + sizeof(StepAgree);
            ct.b_agree_rounds += 1;
        }
        StepAgree local_agree{};
        hm_engine_status_t sel_st = HM_ENGINE_OK;
        for (uint32_t b = 0; b < c.bs; ++b) {
            if (j >= c.target_k[b] || !(ran_mask & (1u << b))) continue;
            const uint32_t *ids = c.row_ids(b, j);
            const float *scores = replicated ? c.row_dots(b, j) : merged.data() + size_t(b) * c.k_cand;
            uint32_t tok = 0;
            double pj = 1.0;
            hm_engine_status_t st = dspine2_select_token(
                e[0], seqs[b], ids, scores, c.k_cand, true, step_id, j, nullptr, &tok,
                (theta > 0.0) ? &pj : nullptr);
            if (st != HM_ENGINE_OK) {
                sel_st = st;
                break;
            }
            // analytic host std::exp count: one per valid candidate
            uint32_t valid = 0;
            for (uint32_t i = 0; i < c.k_cand; ++i)
                if (ids[i] < 129280u && std::isfinite(scores[i])) ++valid;
            if (theta > 0.0) ct.b_exp += valid;
            local_agree.toks[b] = tok;
            step_probs[b] = pj;
        }
        if (theta > 0.0) {
            if (sel_st == HM_ENGINE_OK)
                dspine2_update_greedy_active(c.bs, batch, j, step_probs, theta, cum, active_mask);
        } else if (sel_st == HM_ENGINE_OK) {
            for (uint32_t b = 0; b < c.bs; ++b)
                if (j + 1u >= c.target_k[b]) active_mask &= ~(1u << b);
        }
        local_agree.active_mask = active_mask;
        StepAgree agreed{};
        bool ra = true;
        const hm_engine_status_t ast = agree_all(e, sel_st, local_agree, 0u, agreed, ra);
        ranks_agree_all = ranks_agree_all && ra;
        if (ast != HM_ENGINE_OK) {
            out.st = ast;
            break;
        }
        uint32_t allowed = 0;
        for (uint32_t b = 0; b < c.bs; ++b)
            if ((ran_mask & (1u << b)) && j + 1u < c.target_k[b]) allowed |= (1u << b);
        if (agreed.active_mask & ~allowed) {
            out.st = HM_ENGINE_E_PROTOCOL;
            break;
        }
        std::array<uint32_t, 16> tk{};
        std::array<double, 16> cm{};
        for (uint32_t b = 0; b < c.bs; ++b) {
            if (j >= c.target_k[b] || !(ran_mask & (1u << b))) continue;
            if (agreed.toks[b] >= 129280u) {
                out.st = HM_ENGINE_E_PROTOCOL;
                break;
            }
            tk[b] = agreed.toks[b];
            cm[b] = cum[b];
        }
        if (out.st != HM_ENGINE_OK) break;
        out.tokens.push_back(tk);
        out.masks.push_back(agreed.active_mask);
        out.cum.push_back(cm);
        active_mask = agreed.active_mask;
        ++out.depths_run;
    }
    return out;
}

}  // namespace

// =================================================================================
// Certificate block runner
// =================================================================================
namespace {

struct CertResult {
    hm_engine_status_t st = HM_ENGINE_OK;
    std::vector<std::array<uint32_t, 16>> tokens;
    std::vector<uint32_t> masks;
    std::vector<std::array<double, 16>> cum_lo, cum_hi;
    std::vector<std::array<bool, 16>> cum_exact;
    uint32_t depths_run = 0;
    bool ranks_agree = true;
    bool needed_repair = false;
    bool failed_closed = false;
};

CertResult run_cert(const Case &c, double theta, uint64_t step_id, Counters &ct, bool journal,
                    bool compact_d2h) {
    CertResult out;
    Engine e[3];
    set_engines(e);
    SeqState seqs[16];
    Dspine2Batch batch;
    batch.size = c.bs;
    for (uint32_t b = 0; b < c.bs; ++b) {
        seqs[b].seq_id = 100u + b;
        seqs[b].emitted = b;
        seqs[b].sp.temperature = 0.f;
        seqs[b].sp.top_p = 1.f;
        seqs[b].sp.top_k = 0u;
        seqs[b].sp.seed = 0xABC0ULL + b;
        batch.slots[b].count = c.counts[b];
        batch.slots[b].slot = b;
    }
    y08::CumBox cum[16];
    uint32_t active_mask = 0;
    for (uint32_t b = 0; b < c.bs; ++b) {
        cum[b] = y08::CumBox{1.0, 1.0, true};
        if (1u < c.target_k[b]) active_mask |= (1u << b);
    }
    std::vector<float> local[3];
    // journal: this rank's own score slice per depth (kept so a repair is one exchange)
    std::vector<std::vector<float>> journal_local[3];
    std::vector<uint32_t> journal_depth;

    for (uint32_t j = 0; j < c.K; ++j) {
        if (j > 0 && !active_mask) break;
        const uint32_t ran_mask = active_mask;
        if (j == 0) {
            // Depth 0 uses the replicated Pass-1 rows: the certificate path is identical to
            // the baseline here, so cum stays exact and no traffic is added.
            double step_probs[16];
            for (uint32_t b = 0; b < 16u; ++b) step_probs[b] = 1.0;
            StepAgree local_agree{};
            hm_engine_status_t sel_st = HM_ENGINE_OK;
            for (uint32_t b = 0; b < c.bs; ++b) {
                if (j >= c.target_k[b] || !(ran_mask & (1u << b))) continue;
                uint32_t tok = 0;
                double pj = 1.0;
                hm_engine_status_t st = dspine2_select_token(
                    e[0], seqs[b], c.row_ids(b, j), c.row_dots(b, j), c.k_cand, true, step_id, j,
                    nullptr, &tok, (theta > 0.0) ? &pj : nullptr);
                if (st != HM_ENGINE_OK) {
                    sel_st = st;
                    break;
                }
                uint32_t valid = 0;
                for (uint32_t i = 0; i < c.k_cand; ++i)
                    if (c.row_ids(b, j)[i] < 129280u && std::isfinite(c.row_dots(b, j)[i])) ++valid;
                if (theta > 0.0) ct.c_exp_depth0 += valid;
                local_agree.toks[b] = tok;
                step_probs[b] = pj;
            }
            if (sel_st == HM_ENGINE_OK && theta > 0.0) {
                double cumd[16];
                for (uint32_t b = 0; b < 16u; ++b) cumd[b] = cum[b].lo;
                dspine2_update_greedy_active(c.bs, batch, 0u, step_probs, theta, cumd, active_mask);
                for (uint32_t b = 0; b < 16u; ++b) cum[b] = y08::CumBox{cumd[b], cumd[b], true};
            } else if (sel_st == HM_ENGINE_OK) {
                for (uint32_t b = 0; b < c.bs; ++b)
                    if (j + 1u >= c.target_k[b]) active_mask &= ~(1u << b);
            }
            local_agree.active_mask = active_mask;
            StepAgree agreed{};
            bool ra = true;
            const hm_engine_status_t ast = agree_all(e, sel_st, local_agree, 0u, agreed, ra);
            out.ranks_agree = out.ranks_agree && ra;
            ct.c_inline_waits += 1;
            ct.c_wire_bytes += 4u + sizeof(StepAgree);
            ct.c_rounds += 1;
            if (ast != HM_ENGINE_OK) {
                out.st = ast;
                break;
            }
            std::array<uint32_t, 16> tk{};
            std::array<bool, 16> ex{};
            std::array<double, 16> cl{}, ch{};
            for (uint32_t b = 0; b < c.bs; ++b) {
                if (j >= c.target_k[b] || !(ran_mask & (1u << b))) continue;
                tk[b] = agreed.toks[b];
                cl[b] = cum[b].lo;
                ch[b] = cum[b].hi;
                ex[b] = cum[b].exact;
            }
            out.tokens.push_back(tk);
            out.masks.push_back(agreed.active_mask);
            out.cum_lo.push_back(cl);
            out.cum_hi.push_back(ch);
            out.cum_exact.push_back(ex);
            active_mask = agreed.active_mask;
            ++out.depths_run;
            continue;
        }

        // ---- depths >= 1: certificate path ----
        for (int r = 0; r < 3; ++r) build_local(c, j, r, local[r]);
        if (journal) {
            for (int r = 0; r < 3; ++r) journal_local[r].push_back(local[r]);
            journal_depth.push_back(j);
            ct.c_journal_bytes += size_t(c.bs) * c.k_cand * 4u;  // this rank's own slice
        }
        y08::StepInputs in{};
        in.bs = c.bs;
        in.k_cand = c.k_cand;
        in.depth = j;
        in.ran_mask = ran_mask;
        in.counts = c.counts;
        in.target_k = c.target_k;
        // Rows are contiguous per b in this harness layout; pack them for StepInputs.
        std::vector<uint32_t> packed_ids(size_t(c.bs) * c.k_cand);
        for (uint32_t b = 0; b < c.bs; ++b)
            std::memcpy(packed_ids.data() + size_t(b) * c.k_cand, c.row_ids(b, j),
                        size_t(c.k_cand) * sizeof(uint32_t));
        in.ids = packed_ids.data();

        // ---- Tier 0: compact winner exchange (existing 92-byte payload) ----
        std::array<y08::CandPayload, 3> p1{};
        std::array<std::array<uint8_t, y08::kP1Bytes>, 3> p1b{};
        for (uint32_t r = 0; r < 3u; ++r) {
            in.dots = local[r].data();
            y08::build_p1(in, g_vocab, r, p1[r]);
            p1b[r] = y08::encode_p1(p1[r]);
        }
        ct.c_wire_bytes += 4u + y08::kP1Bytes;
        ct.c_rounds += 1;
        ct.c_producer_syncs += 1;
        ct.c_inline_waits += 1;
        // No D2H for the local bests: build_p1 computes them on the host from the
        // already-visible local slice (slot.tx on the zero-copy path).
        ct.c_d2h_bests += 0;
        ct.c_d2h_scores += compact_d2h ? (size_t(c.bs) * c.k_cand / 3u) * 4u
                                       : size_t(c.bs) * c.k_cand * 4u;
        // decode on every rank and combine; all three must agree bit for bit
        y08::Tier0 t0[3];
        for (int me = 0; me < 3; ++me) {
            std::array<y08::CandPayload, 3> by{};
            for (int r = 0; r < 3; ++r) {
                if (!y08::decode_p1(p1b[size_t(r)].data(), y08::kP1Bytes, by[size_t(r)]))
                    out.st = HM_ENGINE_E_PROTOCOL;
            }
            t0[me] = y08::combine_p1(in, g_vocab, by);
        }
        if (out.st == HM_ENGINE_OK && (t0[0].status != t0[1].status || t0[1].status != t0[2].status ||
                                       t0[0].tokens != t0[1].tokens || t0[1].tokens != t0[2].tokens ||
                                       t0[0].active_before != t0[1].active_before ||
                                       t0[1].active_before != t0[2].active_before))
            out.ranks_agree = false;
        if (t0[0].status != 0u) {
            out.st = t0[0].status;
            break;
        }
        uint32_t nproc = 0;
        for (uint32_t b = 0; b < c.bs; ++b)
            if (t0[0].processed[b]) ++nproc;
        ct.c_exp_combine += 4ull * nproc;  // e_max + 3 per-rank terms, on every rank

        std::array<y08::Verdict, 16> verdict{};
        std::array<y08::CumBox, 16> newcum{};
        std::array<bool, 16> decided{};
        for (uint32_t b = 0; b < c.bs; ++b) {
            verdict[b] = y08::Verdict::Ambiguous;
            decided[b] = false;
            newcum[b] = cum[b];
            if (!t0[0].processed[b]) continue;
            const bool last = (j + 1u >= c.counts[b]);
            y08::CumBox o{};
            const y08::Verdict v0 =
                y08::decide_lower_only(t0[0].denom_lo[b], cum[b], theta, last, o);
            if (v0 != y08::Verdict::Ambiguous) {
                verdict[b] = v0;
                newcum[b] = o;
                decided[b] = true;
                ++ct.c_tier0;
            }
        }
        // ---- Tier 1: per-rank partial sums with the exact best_v ----
        bool any_undecided = false;
        for (uint32_t b = 0; b < c.bs; ++b)
            if (t0[0].processed[b] && !decided[b]) any_undecided = true;
        if (any_undecided) {
            std::array<y08::P2Payload, 3> p2{};
            std::array<std::array<uint8_t, y08::kP2Bytes>, 3> p2b{};
            for (uint32_t r = 0; r < 3u; ++r) {
                in.dots = local[r].data();
                for (uint32_t b = 0; b < c.bs; ++b) {
                    if (!t0[0].processed[b] || decided[b]) continue;
                    const double s = y08::local_partial_sum(in, g_vocab, r, b, t0[0].best_v[b]);
                    p2[r].sums[b] = float(s);
                    p2[r].sum_mask |= uint16_t(1u << b);
                    uint32_t valid = 0;
                    for (uint32_t i = 0; i < c.k_cand; ++i) {
                        const uint32_t id = packed_ids[size_t(b) * c.k_cand + i];
                        if (id < 129280u && y08::owner_of(id, g_vocab) == int(r) &&
                            std::isfinite(y08::merged_score(int(r), local[r][size_t(b) * c.k_cand + i])))
                            ++valid;
                    }
                    ct.c_exp_local += valid;
                }
                p2b[r] = y08::encode_p2(p2[r]);
            }
            ct.c_wire_bytes += 4u + y08::kP2Bytes;
            ct.c_rounds += 1;
            ct.c_inline_waits += 1;
            for (uint32_t b = 0; b < c.bs; ++b) {
                if (!t0[0].processed[b] || decided[b]) continue;
                // Every rank decodes the same bytes and runs the same libm-free combine,
                // so the verdict and the box must come out identical on all three.
                y08::Verdict v[3];
                y08::CumBox o[3];
                for (int me = 0; me < 3; ++me) {
                    std::array<y08::P2Payload, 3> by{};
                    for (int r = 0; r < 3; ++r)
                        if (!y08::decode_p2(p2b[size_t(r)].data(), y08::kP2Bytes, by[size_t(r)]))
                            out.st = HM_ENGINE_E_PROTOCOL;
                    std::array<double, 3> lo{}, hi{};
                    bool ok = true;
                    std::array<float, 3> s3 = {by[0].sums[b], by[1].sums[b], by[2].sums[b]};
                    y08::f32_boxes(s3, c.k_cand, lo, hi, ok);
                    const y08::DenomBox d = y08::denom_box(lo, hi, ok, c.k_cand, t0[0].e_max[b]);
                    v[me] = y08::decide(d, cum[b], theta, j + 1u >= c.counts[b], o[me]);
                }
                if (v[0] != v[1] || v[1] != v[2] || o[0].lo != o[1].lo || o[1].lo != o[2].lo ||
                    o[0].hi != o[1].hi || o[1].hi != o[2].hi)
                    out.ranks_agree = false;
                if (v[0] != y08::Verdict::Ambiguous) {
                    verdict[b] = v[0];
                    newcum[b] = o[0];
                    decided[b] = true;
                    ++ct.c_tier1;
                }
            }
        }
        // ---- Tier 2: raw doubles for the ambiguous set ----
        std::vector<uint32_t> amb;
        for (uint32_t b = 0; b < c.bs; ++b)
            if (t0[0].processed[b] && !decided[b]) amb.push_back(b);
        if (!amb.empty()) {
            ++ct.c_amb_groups;
            for (size_t off = 0; off < amb.size(); off += y08::kT2MaxSeqs) {
                const size_t cnt = std::min<size_t>(y08::kT2MaxSeqs, amb.size() - off);
                std::array<y08::T2Payload, 3> t2{};
                std::array<std::array<uint8_t, y08::kT2Bytes>, 3> t2b{};
                for (uint32_t r = 0; r < 3u; ++r) {
                    in.dots = local[r].data();
                    t2[r].count = uint32_t(cnt);
                    for (size_t i = 0; i < cnt; ++i) {
                        const uint32_t b = amb[off + i];
                        t2[r].sums[i] = y08::local_partial_sum(in, g_vocab, r, b, t0[0].best_v[b]);
                    }
                    t2b[r] = y08::encode_t2(t2[r]);
                }
                ct.c_wire_bytes += 4u + y08::kT2Bytes;
                ct.c_rounds += 1;
                ct.c_inline_waits += 1;
                for (size_t i = 0; i < cnt; ++i) {
                    const uint32_t b = amb[off + i];
                    y08::Verdict v[3];
                    y08::CumBox o[3];
                    for (int me = 0; me < 3; ++me) {
                        std::array<y08::T2Payload, 3> by{};
                        for (int r = 0; r < 3; ++r)
                            if (!y08::decode_t2(t2b[size_t(r)].data(), y08::kT2Bytes,
                                                by[size_t(r)]))
                                out.st = HM_ENGINE_E_PROTOCOL;
                        std::array<double, 3> lo{}, hi{};
                        bool ok = true;
                        std::array<double, 3> s3 = {by[0].sums[i], by[1].sums[i], by[2].sums[i]};
                        y08::f64_boxes(s3, c.k_cand, lo, hi, ok);
                        const y08::DenomBox d =
                            y08::denom_box(lo, hi, ok, c.k_cand, t0[0].e_max[b]);
                        v[me] = y08::decide(d, cum[b], theta, j + 1u >= c.counts[b], o[me]);
                    }
                    if (v[0] != v[1] || v[1] != v[2] || o[0].lo != o[1].lo ||
                        o[1].lo != o[2].lo || o[0].hi != o[1].hi || o[1].hi != o[2].hi)
                        out.ranks_agree = false;
                    if (v[0] != y08::Verdict::Ambiguous) {
                        verdict[b] = v[0];
                        newcum[b] = o[0];
                        decided[b] = true;
                        ++ct.c_tier2;
                    }
                }
            }
        }
        // ---- Tier 3: exact repair for whatever is still ambiguous ----
        std::vector<uint32_t> rep;
        for (uint32_t b = 0; b < c.bs; ++b)
            if (t0[0].processed[b] && !decided[b]) rep.push_back(b);
        if (!rep.empty()) {
            out.needed_repair = true;
            if (!journal) {
                out.failed_closed = true;  // no rows to recover: refuse, never guess
                out.st = HM_ENGINE_E_PROTOCOL;
                break;
            }
            // One exchange carrying the journal rows for the ambiguous sequences back to
            // the first non-exact depth, then the baseline's own sequential sum.
            for (uint32_t b : rep) {
                double cumd = 1.0;  // rebuild the exact chain from depth 0
                for (uint32_t d = 0; d <= j; ++d) {
                    const float *scores = nullptr;
                    std::vector<float> merged_row(c.k_cand);
                    if (d == 0) {
                        scores = c.row_dots(b, 0);
                    } else {
                        const size_t ji = size_t(d - 1);
                        for (uint32_t i = 0; i < c.k_cand; ++i) {
                            const uint32_t id = c.row_ids(b, d)[i];
                            if (id >= 129280u) {
                                merged_row[i] = -INFINITY;
                                continue;
                            }
                            const int ow = y08::owner_of(id, g_vocab);
                            const float p0 = (ow == 0) ? journal_local[0][ji][size_t(b) * c.k_cand + i] : 0.0f;
                            const float p1 = (ow == 1) ? journal_local[1][ji][size_t(b) * c.k_cand + i] : 0.0f;
                            const float p2 = (ow == 2) ? journal_local[2][ji][size_t(b) * c.k_cand + i] : 0.0f;
                            const float a = p0 + p1;
                            merged_row[i] = a + p2;
                        }
                        scores = merged_row.data();
                        // one bulk RDMA round per recovered row (4096 B at bs = 1)
                        ct.c_repair_bytes += size_t(c.k_cand) * 4u;
                        ct.c_repair_rounds += 1;
                    }
                    uint32_t tok = 0;
                    double pj = 1.0;
                    hm_engine_status_t st = dspine2_select_token(
                        e[0], seqs[b], c.row_ids(b, d), scores, c.k_cand, true, step_id, d,
                        nullptr, &tok, &pj);
                    if (st != HM_ENGINE_OK) {
                        out.st = st;
                        break;
                    }
                    cumd *= pj;
                }
                if (out.st != HM_ENGINE_OK) break;
                cum[b] = y08::CumBox{cumd, cumd, true};
                const bool last = (j + 1u >= c.counts[b]);
                if (last || (theta > 0.0 && cumd < theta)) {
                    verdict[b] = y08::Verdict::Deactivate;
                } else {
                    verdict[b] = y08::Verdict::Stay;
                }
                newcum[b] = cum[b];
                decided[b] = true;
                ++ct.c_tier3;
            }
        }

        // ---- assemble the mask exactly as dspine2_update_greedy_active would ----
        uint32_t mask = t0[0].active_before;
        std::array<uint32_t, 16> tk{};
        std::array<double, 16> cl{}, ch{};
        std::array<bool, 16> ex{};
        for (uint32_t b = 0; b < c.bs; ++b) {
            if (!t0[0].processed[b]) continue;
            tk[b] = t0[0].tokens[b];
            if (tk[b] >= 129280u) {
                out.st = HM_ENGINE_E_PROTOCOL;
                break;
            }
            cum[b] = newcum[b];
            cl[b] = cum[b].lo;
            ch[b] = cum[b].hi;
            ex[b] = cum[b].exact;
            if (verdict[b] == y08::Verdict::Deactivate) mask &= ~(1u << b);
        }
        if (out.st != HM_ENGINE_OK) break;
        out.tokens.push_back(tk);
        out.masks.push_back(mask);
        out.cum_lo.push_back(cl);
        out.cum_hi.push_back(ch);
        out.cum_exact.push_back(ex);
        active_mask = mask;
        ++out.depths_run;
        ++ct.c_depths;
    }
    return out;
}

}  // namespace
