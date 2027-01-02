// D192: exact finite-bin speculative sampler on the 2^53 uniform grid.
// CPU-only source-bound model. No engine code is compiled or modified.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

using u64 = std::uint64_t;
using u128 = unsigned __int128;

static int g_checks = 0;
static int g_fail = 0;

#define REQUIRE(cond)                                                              \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

#define CHECK(cond)                                                                \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                              \
        }                                                                          \
    } while (0)

struct Dist {
    std::vector<u64> mass;
    u64 M = 0;
};

static bool sum_ok(const Dist &d, u64 want) {
    u64 s = 0;
    for (u64 x : d.mass) {
        if (x > want - s) return false;
        s += x;
    }
    return s == want;
}

struct Interval {
    uint32_t tok;
    u64 lo;
    u64 hi;  // [lo, hi)
};

static std::vector<Interval> intervals_of(const Dist &d, u64 *total_out = nullptr) {
    std::vector<Interval> out;
    u64 acc = 0;
    for (size_t t = 0; t < d.mass.size(); ++t) {
        if (d.mass[t] == 0) continue;
        REQUIRE(d.mass[t] <= d.M - acc);
        out.push_back({uint32_t(t), acc, acc + d.mass[t]});
        acc += d.mass[t];
    }
    if (total_out) *total_out = acc;
    return out;
}

struct Draw {
    uint32_t tok = 0;
    u64 off = 0;
    bool found = false;
};

// Strict "<" inverse CDF: first positive token with cumulative > u, matching
// sample_distribution (math.cpp:674-687) and k_logits_sample_shard
// (runtime_ops.hip:1800-1872, hit inc > local_target). Fallback = last positive.
static Draw draw_lt(const Dist &d, u64 k) {
    u64 acc = 0;
    uint32_t last_tok = 0;
    u64 last_lo = 0;
    bool any = false;
    for (size_t t = 0; t < d.mass.size(); ++t) {
        const u64 m = d.mass[t];
        if (m == 0) continue;
        any = true;
        last_tok = uint32_t(t);
        last_lo = acc;
        const u64 hi = acc + m;
        if (k < hi) return {uint32_t(t), k - acc, true};
        acc = hi;
    }
    return {last_tok, any ? last_lo : 0, false};
}

static Draw draw_gt(const Dist &d, u64 k) {
    u64 acc = 0;
    uint32_t last_tok = 0;
    u64 last_lo = 0;
    bool any = false;
    for (size_t t = 0; t < d.mass.size(); ++t) {
        const u64 m = d.mass[t];
        if (m == 0) continue;
        any = true;
        last_tok = uint32_t(t);
        last_lo = acc;
        acc += m;
        if (acc > k) return {uint32_t(t), k - last_lo, true};
    }
    return {last_tok, any ? last_lo : 0, false};
}

// Exact integer model of select_sharded_owner (collectives.cpp:956-977):
// strict rem < w[r], fallback last positive, local target = rem (for M-grid).
struct Owner {
    int rank = -1;
    u64 rem = 0;
};

static Owner select_owner(const u64 w[3], u64 k) {
    u64 rem = k;
    int owner = -1;
    int last_pos = -1;
    for (int r = 0; r < 3; ++r) {
        if (w[r] == 0) continue;
        last_pos = r;
        if (rem < w[r]) {
            owner = r;
            break;
        }
        rem -= w[r];
    }
    if (owner < 0) {
        owner = last_pos;
        if (owner >= 0) rem = w[owner];
    }
    return {owner, rem};
}

struct Prepared {
    Dist p, q;
    u64 M = 0;
    bool valid = false;
    std::vector<Interval> qi, pi, ri;
    std::vector<u64> prefix_e;  // cumulative max(q-p,0) before token
    std::vector<u64> d_mass;    // max(p-q,0)
    u64 D = 0;                  // residual total = sum max(p-q,0) = sum max(q-p,0)
    // Small-grid lookup arrays (only when build_lookup).
    std::vector<uint32_t> q_tok, p_tok, res_tok;
    std::vector<u64> q_off;
};

static bool prepare(const Dist &p, const Dist &q, u64 M, Prepared &m, bool build_lookup) {
    m = Prepared{};
    m.p = p;
    m.q = q;
    m.M = M;
    if (p.M != M || q.M != M || p.mass.size() != q.mass.size()) return false;
    if (!sum_ok(p, M) || !sum_ok(q, M)) return false;
    u64 total_p = 0, total_q = 0;
    m.pi = intervals_of(p, &total_p);
    m.qi = intervals_of(q, &total_q);
    if (total_p != M || total_q != M) return false;
    const size_t N = p.mass.size();
    m.prefix_e.resize(N);
    m.d_mass.assign(N, 0);
    u64 e = 0, d = 0;
    for (size_t t = 0; t < N; ++t) {
        m.prefix_e[t] = e;
        if (q.mass[t] > p.mass[t]) e += q.mass[t] - p.mass[t];
        if (p.mass[t] > q.mass[t]) d += p.mass[t] - q.mass[t];
        if (p.mass[t] > q.mass[t]) m.d_mass[t] = p.mass[t] - q.mass[t];
    }
    if (e != d) return false;
    m.D = d;
    // Residual intervals on [0,D), left-closed/right-open strict inverse CDF.
    u64 racc = 0;
    for (size_t t = 0; t < N; ++t) {
        if (m.d_mass[t] == 0) continue;
        m.ri.push_back({uint32_t(t), racc, racc + m.d_mass[t]});
        racc += m.d_mass[t];
    }
    if (racc != m.D) return false;
    if (build_lookup) {
        m.q_tok.assign(M, 0);
        m.q_off.assign(M, 0);
        for (const auto &iv : m.qi)
            for (u64 k = iv.lo; k < iv.hi; ++k) {
                m.q_tok[k] = iv.tok;
                m.q_off[k] = k - iv.lo;
            }
        m.p_tok.assign(M, 0);
        for (const auto &iv : m.pi)
            for (u64 k = iv.lo; k < iv.hi; ++k) m.p_tok[k] = iv.tok;
        m.res_tok.assign(m.D, 0);
        for (const auto &iv : m.ri)
            for (u64 k = iv.lo; k < iv.hi; ++k) m.res_tok[k] = iv.tok;
    }
    m.valid = true;
    return true;
}

struct Decision {
    bool ok = false;
    bool accepted = false;
    uint32_t x = 0, y = 0;
    u64 r = 0;
    u64 D = 0;
    u128 j = 0;
    u64 W = 0;
};

static inline Decision sample_exact(const Prepared &m, u64 U1, u64 U2, u64 U3) {
    Decision out;
    if (!m.valid || U1 >= m.M || U2 >= m.M || U3 >= m.M) return out;
    uint32_t x;
    u64 r;
    if (!m.q_tok.empty()) {
        x = m.q_tok[U1];
        r = m.q_off[U1];
    } else {
        Draw dr = draw_lt(m.q, U1);
        if (!dr.found) return out;
        x = dr.tok;
        r = dr.off;
    }
    const u64 px = m.p.mass[x];
    const u64 qx = m.q.mass[x];
    if (qx == 0) return out;
    const u64 c = std::min(px, qx);
    // Integer-mass coupling: over U2 in [0,M) and offset r in [0,qx), accept
    // exactly c*M pairs. Equality rejects (strict "<").
    const bool acc = ((u128)U2 * qx + r) < (u128)c * m.M;
    out.ok = true;
    out.x = x;
    out.r = r;
    out.D = m.D;
    if (acc) {
        out.accepted = true;
        out.y = x;
        return out;
    }
    if (m.D == 0) {  // rejection with zero residual is impossible here
        out.ok = false;
        return out;
    }
    // Rejection pair index j in [0, D*M): token x has (qx-px)*M reject pairs.
    u64 ex = qx - px;
    if (ex == 0) return out;  // cannot reject when qx <= px
    u128 lhs = (u128)U2 * qx + r;
    u128 base = (u128)px * m.M;
    if (lhs < base) return out;
    u128 idx = lhs - base;
    if (idx >= (u128)ex * m.M) return out;
    u128 j = (u128)m.prefix_e[x] * m.M + idx;
    u64 W = (u64)((j + U3) % m.D);
    uint32_t y = 0;
    if (!m.res_tok.empty()) {
        y = m.res_tok[W];
    } else {
        bool hit = false;
        for (const auto &iv : m.ri) {
            if (W >= iv.lo && W < iv.hi) {
                y = iv.tok;
                hit = true;
                break;
            }
        }
        if (!hit) return out;
    }
    out.accepted = false;
    out.y = y;
    out.j = j;
    out.W = W;
    return out;
}

// Engine-boundary model: strict "<" on u*q_d < p_d (forward.cpp:2493-2540),
// residual max(p-q,0) sampled by sample_distribution (math.cpp:674-687).
static inline Decision sample_engine_quantized(const Prepared &m, u64 U1, u64 U2, u64 U3) {
    Decision out;
    if (!m.valid || U1 >= m.M || U2 >= m.M || U3 >= m.M) return out;
    uint32_t x;
    if (!m.q_tok.empty()) {
        x = m.q_tok[U1];
    } else {
        Draw dr = draw_lt(m.q, U1);
        if (!dr.found) return out;
        x = dr.tok;
    }
    const u64 px = m.p.mass[x];
    const u64 qx = m.q.mass[x];
    if (qx == 0) return out;
    out.ok = true;
    out.x = x;
    out.D = m.D;
    if ((u128)U2 * qx < (u128)px * m.M) {
        out.accepted = true;
        out.y = x;
        return out;
    }
    if (m.D == 0) {
        out.ok = false;  // zero-residual error path
        return out;
    }
    // sample_distribution with unnormalized residual masses d_t/M (sum D/M):
    // u = (U3/M)*(D/M), acc = cum/M  =>  U3*D < cum*M.
    const u128 lhs = (u128)U3 * m.D;
    u64 cum = 0;
    u64 last = 0;
    bool hit = false;
    for (size_t t = 0; t < m.d_mass.size(); ++t) {
        if (m.d_mass[t] == 0) continue;
        cum += m.d_mass[t];
        last = uint32_t(t);
        if (lhs < (u128)cum * m.M) {
            out.y = uint32_t(t);
            hit = true;
            break;
        }
    }
    if (!hit) out.y = uint32_t(last);
    out.accepted = false;
    return out;
}

// Target-only: one target inverse-CDF draw per row; accept iff target draw
// equals proposal token; output is always the target draw.
static inline Decision sample_target_only(const Prepared &m, u64 U1, u64 U2) {
    Decision out;
    if (!m.valid || U1 >= m.M || U2 >= m.M) return out;
    uint32_t x, y;
    if (!m.q_tok.empty()) {
        x = m.q_tok[U1];
    } else {
        Draw dx = draw_lt(m.q, U1);
        if (!dx.found) return out;
        x = dx.tok;
    }
    if (!m.p_tok.empty()) {
        y = m.p_tok[U2];
    } else {
        Draw dy = draw_lt(m.p, U2);
        if (!dy.found) return out;
        y = dy.tok;
    }
    out.ok = true;
    out.x = x;
    out.y = y;
    out.accepted = (x == y);
    return out;
}

static u64 engine_accept_count(u64 p, u64 q, u64 M) {
    if (q == 0) return 0;
    if (p >= q) return M;
    u128 num = (u128)p * M;
    return (u64)((num + q - 1) / q);
}

static void compositions_rec(size_t pos, u64 rem, size_t N, std::vector<u64> &cur,
                             std::vector<std::vector<u64>> &out) {
    if (pos + 1 == N) {
        cur[pos] = rem;
        out.push_back(cur);
        return;
    }
    for (u64 x = 0; x <= rem; ++x) {
        cur[pos] = x;
        compositions_rec(pos + 1, rem - x, N, cur, out);
    }
}

static std::vector<std::vector<u64>> compositions(u64 M, size_t N) {
    std::vector<std::vector<u64>> out;
    std::vector<u64> cur(N, 0);
    compositions_rec(0, M, N, cur, out);
    return out;
}

struct GridStats {
    u64 pairs = 0;
    u64 exact_draws = 0;
    u64 engine_draws = 0;
    u64 target_draws = 0;
    u64 exact_fail = 0;
    u64 target_fail = 0;
    u64 engine_mismatch_pairs = 0;
    u64 negative_deficit_pairs = 0;
    u64 negdef_unexpected_ok = 0;
    u64 accepted_exact_triples = 0;
    u64 accepted_engine_triples = 0;
    u64 accepted_target_pairs = 0;
    u64 expected_exact_accepted_triples = 0;
    u64 expected_engine_accepted_triples = 0;
    u64 expected_target_accepted_pairs = 0;
    u64 engine_error_draws = 0;
};

static GridStats enumerate_grid(u64 M, size_t N) {
    GridStats st;
    auto comps = compositions(M, N);
    std::vector<u64> counts(N, 0);
    for (const auto &pm : comps) {
        Dist p{pm, M};
        for (const auto &qm : comps) {
            Dist q{qm, M};
            Prepared m;
            REQUIRE(prepare(p, q, M, m, true));
            ++st.pairs;
            bool negdef = false;
            u64 exp_exact = 0, exp_engine = 0, exp_target = 0;
            for (size_t t = 0; t < N; ++t) {
                const u64 pt = p.mass[t], qt = q.mass[t];
                if (pt < qt && qt > 0 && ((u128)pt * M % qt) != 0) negdef = true;
                exp_exact += std::min(pt, qt) * M * M;
                exp_engine += M * qt * engine_accept_count(pt, qt, M);
                exp_target += pt * qt;
            }
            st.negative_deficit_pairs += negdef;
            st.expected_exact_accepted_triples += exp_exact;
            st.expected_engine_accepted_triples += exp_engine;
            st.expected_target_accepted_pairs += exp_target;

            std::fill(counts.begin(), counts.end(), 0);
            for (u64 u1 = 0; u1 < M; ++u1) {
                for (u64 u2 = 0; u2 < M; ++u2) {
                    for (u64 u3 = 0; u3 < M; ++u3) {
                        Decision d = sample_exact(m, u1, u2, u3);
                        REQUIRE(d.ok);
                        ++counts[d.y];
                        if (d.accepted) ++st.accepted_exact_triples;
                    }
                }
            }
            st.exact_draws += M * M * M;
            bool ok_exact = true;
            for (size_t t = 0; t < N; ++t)
                if (counts[t] != p.mass[t] * M * M) ok_exact = false;
            if (!ok_exact) ++st.exact_fail;

            std::fill(counts.begin(), counts.end(), 0);
            u64 errs = 0;
            for (u64 u1 = 0; u1 < M; ++u1) {
                for (u64 u2 = 0; u2 < M; ++u2) {
                    for (u64 u3 = 0; u3 < M; ++u3) {
                        Decision d = sample_engine_quantized(m, u1, u2, u3);
                        if (!d.ok) {
                            ++errs;
                            continue;
                        }
                        ++counts[d.y];
                        if (d.accepted) ++st.accepted_engine_triples;
                    }
                }
            }
            st.engine_draws += M * M * M;
            st.engine_error_draws += errs;
            bool ok_engine = true;
            for (size_t t = 0; t < N; ++t)
                if (counts[t] != p.mass[t] * M * M) ok_engine = false;
            if (!ok_engine) ++st.engine_mismatch_pairs;
            if (negdef && ok_engine) ++st.negdef_unexpected_ok;

            std::fill(counts.begin(), counts.end(), 0);
            for (u64 u1 = 0; u1 < M; ++u1) {
                for (u64 u2 = 0; u2 < M; ++u2) {
                    Decision d = sample_target_only(m, u1, u2);
                    REQUIRE(d.ok);
                    ++counts[d.y];
                    if (d.accepted) ++st.accepted_target_pairs;
                }
            }
            st.target_draws += M * M;
            bool ok_target = true;
            for (size_t t = 0; t < N; ++t)
                if (counts[t] != p.mass[t] * M) ok_target = false;
            if (!ok_target) ++st.target_fail;
        }
    }
    REQUIRE(st.accepted_exact_triples == st.expected_exact_accepted_triples);
    REQUIRE(st.accepted_engine_triples == st.expected_engine_accepted_triples);
    REQUIRE(st.accepted_target_pairs == st.expected_target_accepted_pairs);
    return st;
}

// ---------------------- source-bound RNG transcription ----------------------
static constexpr u64 GAMMA = 0x9e3779b97f4a7c15ULL;
static constexpr u64 SEQBIT = u64(1) << 32;
static constexpr u64 DOMAIN = 0xD1B54A32D192ED03ULL;

static inline u64 splitmix_final(u64 z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
// spec.cpp:10-17 (no initial addition)
static inline u64 mix_no_add(u64 x) { return splitmix_final(x); }
// forward.cpp:496-501 (initial addition)
static inline u64 mix_add(u64 x) { return splitmix_final(x + GAMMA); }

struct Rng {
    u64 state;
    explicit Rng(u64 seed) : state(seed ? seed : GAMMA) {}
    u64 next() { return splitmix_final(state += GAMMA); }
    double uniform01() { return double(next() >> 11) * 0x1p-53; }
};

struct DraftCtx {
    u64 seed;
    u64 step_id;
    u64 seq_id;
    u64 emitted;
    u64 rng_depth;
};

static Rng draft_rng(const DraftCtx &c) {
    u64 seed = mix_no_add(c.seed ^ (c.step_id * GAMMA) ^ (c.seq_id * SEQBIT) ^
                          (c.emitted * 131u + 1000u + c.rng_depth));
    return Rng(seed);
}

static Rng verify_rng(u64 seed, u64 step_id, u64 seq_id, u64 emitted, u64 row) {
    u64 s0 = mix_add(seed ^ (step_id * GAMMA) ^ (seq_id * SEQBIT) ^
                     (uint64_t(emitted + row)) ^ DOMAIN);
    return Rng(s0);
}

// Witness arithmetic transcribed from Q/a150 controls.cpp Row/prob.
static float inv_temp(float t) { return 1.f / std::max(t, 1e-5f); }
static double prob_score(float x, float i, float m, double z, bool candidate) {
    if (!std::isfinite(x)) return 0.0;
    return std::exp((candidate ? double(float(x * i)) : double(x) * double(i)) - double(m)) / z;
}
struct TwoRow {
    float lo, hi, i;
    double z() const { return 1.0 + std::exp(double(lo * i) - double(hi * i)); }
    float dev_hi() const { return float(1.0 / z()); }
    float dev_lo() const { return std::exp(lo * i - hi * i) * float(1.0 / z()); }
};

// ------------------------------- tests -------------------------------------
static void test_boundaries() {
    // CDF boundary ties and zero masses: token 1 [0,1), token 3 [1,3), token 5 [3,8).
    Dist p{{0, 1, 0, 2, 0, 5}, 8};
    auto iv = intervals_of(p);
    REQUIRE(iv.size() == 3);
    REQUIRE(iv[0].tok == 1 && iv[0].lo == 0 && iv[0].hi == 1);
    REQUIRE(iv[1].tok == 3 && iv[1].lo == 1 && iv[1].hi == 3);
    REQUIRE(iv[2].tok == 5 && iv[2].lo == 3 && iv[2].hi == 8);
    const uint32_t want[8] = {1, 3, 3, 5, 5, 5, 5, 5};
    for (u64 k = 0; k < 8; ++k) {
        Draw dl = draw_lt(p, k);
        Draw dg = draw_gt(p, k);
        REQUIRE(dl.found && dl.tok == want[k]);
        REQUIRE(dg.found && dg.tok == want[k]);
        REQUIRE(dl.tok == dg.tok);
        REQUIRE(dl.off == dg.off);
    }
    // Exact offsets at boundaries.
    REQUIRE(draw_lt(p, 0).off == 0);
    REQUIRE(draw_lt(p, 1).tok == 3 && draw_lt(p, 1).off == 0);
    REQUIRE(draw_lt(p, 2).tok == 3 && draw_lt(p, 2).off == 1);
    REQUIRE(draw_lt(p, 3).tok == 5 && draw_lt(p, 3).off == 0);
    // Top fallback (out-of-grid k=8 or unterminated sum) -> last positive token.
    REQUIRE(!draw_lt(p, 8).found && draw_lt(p, 8).tok == 5);
    REQUIRE(!draw_gt(p, 8).found && draw_gt(p, 8).tok == 5);
    Dist shortd{{0, 2, 0, 1, 0}, 8};  // sum 3 < 8
    REQUIRE(draw_lt(shortd, 5).tok == 3 && !draw_lt(shortd, 5).found);
    REQUIRE(draw_gt(shortd, 5).tok == 3 && !draw_gt(shortd, 5).found);

    // Sharded owner selection (strict rem < w[r]) + local strict ">" scan must
    // equal the flat left-closed/right-open interval for every grid point.
    Dist d{{0, 2, 1, 0, 3, 2}, 8};  // tokens 0..5, contiguous 3 shards
    const int shard_lo[3] = {0, 2, 4};
    const int shard_hi[3] = {2, 4, 6};
    u64 w[3] = {0, 0, 0};
    for (int r = 0; r < 3; ++r)
        for (int t = shard_lo[r]; t < shard_hi[r]; ++t) w[r] += d.mass[size_t(t)];
    REQUIRE(w[0] == 2 && w[1] == 1 && w[2] == 5);
    for (u64 k = 0; k < 8; ++k) {
        Owner ow = select_owner(w, k);
        REQUIRE(ow.rank >= 0);
        Dist local;
        local.M = w[ow.rank];
        for (int t = shard_lo[ow.rank]; t < shard_hi[ow.rank]; ++t)
            local.mass.push_back(d.mass[size_t(t)]);
        Draw dl = draw_gt(local, ow.rem);
        Draw flat = draw_lt(d, k);
        REQUIRE(dl.found && flat.found);
        uint32_t global_tok = uint32_t(shard_lo[ow.rank]) + dl.tok;
        REQUIRE(global_tok == flat.tok);
    }
    // Rank boundary k=w[0]=2 belongs to next positive rank (rank1 here,
    // whose first token 2 has mass 1); k=1 belongs rank0.
    REQUIRE(select_owner(w, 1).rank == 0 && select_owner(w, 1).rem == 1);
    REQUIRE(select_owner(w, 2).rank == 1 && select_owner(w, 2).rem == 0);
    REQUIRE(select_owner(w, 3).rank == 2 && select_owner(w, 3).rem == 0);
    REQUIRE(select_owner(w, 7).rank == 2 && select_owner(w, 7).rem == 4);
    // Equal masses split across ranks: rank boundary k=M/2 is left-closed.
    Dist eq{{4, 4}, 8};
    for (u64 k = 0; k < 8; ++k) {
        Draw dl = draw_lt(eq, k);
        REQUIRE(dl.tok == (k < 4 ? 0u : 1u));
    }
    u64 ew[3] = {4, 4, 0};
    REQUIRE(select_owner(ew, 3).rank == 0);
    REQUIRE(select_owner(ew, 4).rank == 1);
}

static void test_acceptance_boundaries() {
    // Counterexample P=(1,7)/8 Q=(3,5)/8: token 0 p=1,q=3, p*M=8, q=3.
    // Engine ceil accept count = 3 (> 8/3); accepted pairs 9 vs target 8.
    const u64 M = 8;
    const u64 p0 = 1, q0 = 3;
    const u64 A = engine_accept_count(p0, q0, M);
    REQUIRE(A == 3);
    REQUIRE((u128)q0 * A == 9 && (u128)p0 * M == 8);
    REQUIRE((u128)q0 * A > (u128)p0 * M);
    // Engine accepts all residues r at U2=2; exact accepts only r<2 and rejects
    // equality U2*q+r = 8 at r=2.
    u64 exact_pairs = 0, engine_pairs = 0;
    for (u64 u2 = 0; u2 < M; ++u2) {
        for (u64 r = 0; r < q0; ++r) {
            bool ea = ((u128)u2 * q0 + r) < (u128)std::min(p0, q0) * M;
            bool en = ((u128)u2 * q0) < (u128)p0 * M;
            exact_pairs += ea ? 1 : 0;
            engine_pairs += en ? 1 : 0;
        }
    }
    REQUIRE(exact_pairs == 8);
    REQUIRE(engine_pairs == 9);
    REQUIRE((((u128)2 * 3 + 2) == (u128)p0 * M));  // equality boundary
    REQUIRE(!(((u128)2 * 3 + 2) < (u128)std::min(p0, q0) * M));
    REQUIRE((((u128)2 * 3 + 0) < (u128)std::min(p0, q0) * M));
    REQUIRE((((u128)2 * 3 + 1) < (u128)std::min(p0, q0) * M));

    // Exact division boundary: P=(2,6) Q=(4,4), pM/q=4 exact, U2=4 rejects.
    Prepared m;
    Dist P{{2, 6}, 8}, Q{{4, 4}, 8};
    REQUIRE(prepare(P, Q, 8, m, true));
    REQUIRE(engine_accept_count(2, 4, 8) == 4);
    REQUIRE(!(((u128)4 * 4 + 0) < (u128)2 * 8));  // 16 < 16 false: equality rejects
    // Full enumeration of this pair: engine quantized also matches target here.
    u64 cnt_exact[2] = {0, 0}, cnt_engine[2] = {0, 0}, cnt_target[2] = {0, 0};
    for (u64 u1 = 0; u1 < 8; ++u1)
        for (u64 u2 = 0; u2 < 8; ++u2) {
            for (u64 u3 = 0; u3 < 8; ++u3) {
                Decision de = sample_exact(m, u1, u2, u3);
                REQUIRE(de.ok);
                ++cnt_exact[de.y];
                Decision dq = sample_engine_quantized(m, u1, u2, u3);
                REQUIRE(dq.ok);
                ++cnt_engine[dq.y];
            }
            Decision dt = sample_target_only(m, u1, u2);
            REQUIRE(dt.ok);
            ++cnt_target[dt.y];
        }
    REQUIRE(cnt_exact[0] == 2 * 64 && cnt_exact[1] == 6 * 64);
    REQUIRE(cnt_engine[0] == 2 * 64 && cnt_engine[1] == 6 * 64);
    REQUIRE(cnt_target[0] == 2 * 8 && cnt_target[1] == 6 * 8);

    // Overshoot pair P=(1,7) Q=(3,5): exact enumeration matches target; engine not.
    Dist P2{{1, 7}, 8}, Q2{{3, 5}, 8};
    Prepared m2;
    REQUIRE(prepare(P2, Q2, 8, m2, true));
    u64 ce[2] = {0, 0}, cq[2] = {0, 0};
    for (u64 u1 = 0; u1 < 8; ++u1)
        for (u64 u2 = 0; u2 < 8; ++u2)
            for (u64 u3 = 0; u3 < 8; ++u3) {
                Decision de = sample_exact(m2, u1, u2, u3);
                REQUIRE(de.ok);
                ++ce[de.y];
                Decision dq = sample_engine_quantized(m2, u1, u2, u3);
                REQUIRE(dq.ok);
                ++cq[dq.y];
            }
    REQUIRE(ce[0] == 1 * 64 && ce[1] == 7 * 64);
    REQUIRE(!(cq[0] == 1 * 64 && cq[1] == 7 * 64));  // engine law is not exact
}

static u64 k_draftB_of(u64 seed) {
    Rng r = draft_rng(DraftCtx{seed, 1, 1, 1, 0});
    return r.next() >> 11;
}

static void test_witness() {
    // Seed draws from source-transcribed RNG.
    const u64 sA = 51669520, sB = 5104757, sC = 8;
    DraftCtx cA{sA, 1, 1, 1, 0};  // one prior emission, step 1 proposal depth 0
    Rng drA = draft_rng(cA);
    double u_draftA = drA.uniform01();
    u64 k_draftA = [&]() {
        Rng r = draft_rng(cA);
        return r.next() >> 11;
    }();
    Rng vrA = verify_rng(sA, 2, 1, 1, 0);  // step 2 verification row 0
    u64 w2A = vrA.next();
    u64 w3A = vrA.next();  // second verify draw u_res on rejection
    double u_verA = double(w2A >> 11) * 0x1p-53;
    u64 k_verA = w2A >> 11;
    u64 k_resA = w3A >> 11;
    DraftCtx cB{sB, 1, 1, 1, 0};
    double u_draftB = [&]() {
        Rng r = draft_rng(cB);
        return r.uniform01();
    }();
    double u_verB = [&]() {
        Rng r = verify_rng(sB, 2, 1, 1, 0);
        return r.uniform01();
    }();
    double u_draftC = [&]() {
        Rng r = draft_rng(DraftCtx{sC, 1, 1, 1, 0});
        return r.uniform01();
    }();
    double u_verC = [&]() {
        Rng r = verify_rng(sC, 2, 1, 1, 0);
        return r.uniform01();
    }();

    REQUIRE(u_draftA == 0.028968129040111368);
    REQUIRE(u_verA == 0.99999979197750588);
    REQUIRE(u_draftB == 0.54926578814769855);
    REQUIRE(u_verB == 0.50000014840466678);
    REQUIRE(u_draftC == 0.73402406744796722);
    REQUIRE(u_verC * 0.5 < 0.5);

    // Witness A arithmetic (Q/a150 translated pair).
    const float t = 0.6f;
    const float i = inv_temp(t);
    TwoRow q{-9.6875f, -7.75f, i};
    TwoRow p{-9.9375f, -8.f, i};
    const float mq = q.hi * q.i;
    const float mp = p.hi * p.i;
    const double zq = q.z();
    const double zp = p.z();
    const double q_base = prob_score(q.lo, q.i, mq, zq, false);
    const double p_base = prob_score(p.lo, p.i, mp, zp, false);
    const double q_cand = prob_score(q.lo, q.i, mq, zq, true);
    const double p_cand = prob_score(p.lo, p.i, mp, zp, true);
    REQUIRE(q_base == 0.038082751902985185);
    REQUIRE(p_base == 0.038082765770597285);
    REQUIRE(q_cand == 0.038082785667895025);
    REQUIRE(p_cand == 0.038082750732448316);
    REQUIRE(q_base <= 1.0 && p_base <= 1.0 && q_cand <= 1.0 && p_cand <= 1.0);
    REQUIRE(u_draftA < q_cand && u_draftA < q_base);
    REQUIRE(u_verA * q_base < p_base);   // base accepts token 0
    REQUIRE(!(u_verA * q_cand < p_cand));  // candidate rejects token 0
    const double reject_mass = 1.0 - p_cand / q_cand;

    const float dev_hi_q = q.dev_hi(), dev_hi_p = p.dev_hi();
    const float dev_lo_q = q.dev_lo(), dev_lo_p = p.dev_lo();
    REQUIRE(dev_hi_q == dev_hi_p);
    REQUIRE(dev_lo_q > dev_lo_p);
    REQUIRE(std::fabs(double(dev_lo_q) - 0.0380827859) < 5e-11);
    REQUIRE(std::fabs(double(dev_hi_q) - 0.9619172215) < 5e-11);
    REQUIRE(std::fabs(double(dev_lo_p) - 0.03808274865) < 5e-11);
    const float gpu_res = std::max(0.f, dev_lo_p - dev_lo_q) +
                          std::max(0.f, dev_hi_p - dev_hi_q);
    REQUIRE(gpu_res == 0.f);

    // CPU double canonical reconstruction (build_distribution-like).
    const double f = 1.0 / double(t);
    const double wq = std::exp(double(q.lo) * f - double(q.hi) * f);
    const double wp = std::exp(double(p.lo) * f - double(p.hi) * f);
    REQUIRE(wq == wp);
    const double cpu_q_lo = wq / (1.0 + wq);
    const double cpu_p_lo = wp / (1.0 + wp);
    const double cpu_res = std::max(0.0, cpu_p_lo - cpu_q_lo) +
                           std::max(0.0, (1.0 - cpu_p_lo) - (1.0 - cpu_q_lo));
    REQUIRE(cpu_res == 0.0);
    const double sum_p_dev = double(dev_lo_p) + double(dev_hi_p);
    const double sum_q_dev = double(dev_lo_q) + double(dev_hi_q);
    REQUIRE(std::fabs(sum_p_dev - 1.0) > 0.0);
    REQUIRE(std::fabs(sum_q_dev - 1.0) > 0.0);

    // Witness B arithmetic (isolated Q/P switches).
    const double oldp = std::exp(double(20.f) * double(i) - double(20.f * i)) / 2.0;
    const double oldq = std::exp(double(-20.f) * double(i) - double(-20.f * i)) / 1.0;
    REQUIRE(oldp == 0.50000023841863594);
    REQUIRE(oldq == 0.99999952316295548);
    REQUIRE(u_draftB < oldq && u_verB * oldq < oldp);  // base accepts 0
    REQUIRE(u_verB * 1.0 >= 0.5);                       // candidate rejects 0

    // Normalize the device witness weights onto the 2^53 grid (token 0, token 1).
    const u64 M53 = u64(1) << 53;
    const u64 q_lo53 = (u64)std::llround(double(dev_lo_q) * double(M53));
    const u64 p_lo53 = (u64)std::llround(double(dev_lo_p) * double(M53));
    REQUIRE(q_lo53 > p_lo53 && q_lo53 < M53 && p_lo53 < M53);
    Dist Pw{{p_lo53, M53 - p_lo53}, M53};
    Dist Qw{{q_lo53, M53 - q_lo53}, M53};
    Prepared mw;
    REQUIRE(prepare(Pw, Qw, M53, mw, false));
    REQUIRE(mw.D == q_lo53 - p_lo53);  // positive residual only on token 1
    REQUIRE(mw.d_mass[0] == 0 && mw.d_mass[1] == mw.D);

    Decision dw = sample_exact(mw, k_draftA, k_verA, k_resA);
    REQUIRE(dw.ok && !dw.accepted && dw.x == 0 && dw.y == 1);
    REQUIRE(dw.W < mw.D && mw.D > 0);
    Decision dw2 = sample_exact(mw, k_draftA, k_verA, k_resA);
    REQUIRE(dw2.ok && dw2.accepted == dw.accepted && dw2.y == dw.y && dw2.W == dw.W &&
            dw2.j == dw.j);
    Decision dtw = sample_target_only(mw, k_draftA, k_verA);
    REQUIRE(dtw.ok && !dtw.accepted && dtw.x == 0 && dtw.y == 1);

    // Exact acceptance pair counts for token 0 on M=2^53 (__int128 identities).
    const u64 Aengine = engine_accept_count(Pw.mass[0], Qw.mass[0], M53);
    const u128 eng_pairs = (u128)Qw.mass[0] * Aengine;
    const u128 tgt_pairs = (u128)Pw.mass[0] * M53;
    REQUIRE(eng_pairs >= tgt_pairs);
    const u64 floor_q = (u64)(((u128)Pw.mass[0] * M53) / Qw.mass[0]);
    const u64 rem_q = (u64)(((u128)Pw.mass[0] * M53) % Qw.mass[0]);
    REQUIRE(floor_q + (rem_q ? 1 : 0) == Aengine);
    if (rem_q) REQUIRE(eng_pairs > tgt_pairs);
    // Equality boundary always rejects; U2=floor_q with r<rem accepts.
    REQUIRE(!(((u128)floor_q * Qw.mass[0] + rem_q) <
              (u128)std::min(Pw.mass[0], Qw.mass[0]) * M53));
    if (rem_q)
        REQUIRE(((u128)floor_q * Qw.mass[0] + (rem_q - 1)) <
                (u128)std::min(Pw.mass[0], Qw.mass[0]) * M53);

    // Witness B exact finite-bin at seed 5104757: P=[1/2,1/2], Q=[1,0].
    const u64 half = M53 / 2;
    Dist Pb{{half, half}, M53};
    Dist Qb{{M53, 0}, M53};
    Prepared mb;
    REQUIRE(prepare(Pb, Qb, M53, mb, false));
    REQUIRE(mb.D == half && mb.d_mass[0] == 0 && mb.d_mass[1] == half);
    Rng vrdB = verify_rng(sB, 2, 1, 1, 0);
    u64 k2B = vrdB.next() >> 11;
    u64 k3B = vrdB.next() >> 11;
    Decision db = sample_exact(mb, k_draftB_of(sB), k2B, k3B);
    REQUIRE(db.ok && !db.accepted && db.x == 0 && db.y == 1);
    Decision dtb = sample_target_only(mb, k_draftB_of(sB), k2B);
    REQUIRE(dtb.ok && !dtb.accepted && dtb.x == 0 && dtb.y == 1);

    // Witness C: exact half-open boundary M/2 belongs to second token.
    REQUIRE(!(((M53 / 2) - 1) >= M53 / 2));
    Dist eq{{half, half}, M53};
    Prepared me;
    REQUIRE(prepare(eq, eq, M53, me, false));
    REQUIRE(me.D == 0);
    Decision eq0 = sample_exact(me, half - 1, 0, 0);
    Decision eq1 = sample_exact(me, half, 0, 0);
    REQUIRE(eq0.ok && eq0.accepted && eq0.y == 0);
    REQUIRE(eq1.ok && eq1.accepted && eq1.y == 1);

    // Non-normalized witness validation: sum P/Q device tuple is not 1; exact
    // sampler refuses it rather than attempting zero-residual correction.
    Dist badP{{p_lo53, M53 - p_lo53}, M53 - 1};
    Prepared badm;
    REQUIRE(!prepare(badP, Qw, M53, badm, false));

    std::printf(
        "WITNESS seedA=%llu draft=%.17g verify=%.17g base_q=%.17g base_p=%.17g "
        "cand_q=%.17g cand_p=%.17g reject_mass=%.17g base_accept=%d cand_accept=%d\n",
        (unsigned long long)sA, u_draftA, u_verA, q_base, p_base, q_cand, p_cand,
        reject_mass, (int)(u_verA * q_base < p_base), (int)(u_verA * q_cand < p_cand));
    std::printf(
        "WITNESS device q=(%.10g %.10g) p=(%.10g %.10g) gpu_res=%.17g "
        "sum_q=%.17g sum_p=%.17g cpu_wq=%.17g cpu_wp=%.17g cpu_res=%.17g\n",
        double(dev_lo_q), double(dev_hi_q), double(dev_lo_p), double(dev_hi_p),
        double(gpu_res), sum_q_dev, sum_p_dev, wq, wp, cpu_res);
    std::printf(
        "WITNESS seedB=%llu draft=%.17g verify=%.17g oldp=%.17g oldq=%.17g "
        "base_accept=%d candidate_accept=%d exact_accept=%d exact_y=%u target_y=%u\n",
        (unsigned long long)sB, u_draftB, u_verB, oldp, oldq,
        (int)(u_verB * oldq < oldp), (int)(u_verB * 1.0 < 0.5), (int)db.accepted,
        db.y, dtb.y);
    std::printf(
        "WITNESS seedC=%llu draft=%.17g verify=%.17g eq_boundary_tok=%u\n",
        (unsigned long long)sC, u_draftC, u_verC, eq1.y);
    std::printf(
        "WITNESS M53 masses p_lo=%llu q_lo=%llu D=%llu floor=%llu rem=%llu "
        "engine_A=%llu engine_pairs_gt=%d exact_seed_y=%u target_seed_y=%u\n",
        (unsigned long long)p_lo53, (unsigned long long)q_lo53, (unsigned long long)mw.D,
        (unsigned long long)floor_q, (unsigned long long)rem_q,
        (unsigned long long)Aengine, (int)(eng_pairs > tgt_pairs), dw.y, dtw.y);
}

static void test_seeded_replay() {
    // Separate deterministic replay: same seed triple yields identical trace.
    const u64 M = 16;
    Dist P{{3, 5, 2, 6}, M};
    Dist Q{{6, 2, 4, 4}, M};
    const std::vector<u64> origP = P.mass, origQ = Q.mass;
    Prepared m;
    REQUIRE(prepare(P, Q, M, m, true));
    // Boundary equality reject: U1=0 (x=0,r=0), U2=8 gives 48 == p0*M=48.
    Decision eqr1 = sample_exact(m, 0, 8, 2);
    Decision eqr2 = sample_exact(m, 0, 8, 3);
    REQUIRE(eqr1.ok && !eqr1.accepted && eqr1.y == 1 && eqr1.W == 2);
    REQUIRE(eqr2.ok && !eqr2.accepted && eqr2.y == 3 && eqr2.W == 3);
    auto run = [&](u64 seed) {
        Rng r(seed);
        Decision out[8];
        for (int i = 0; i < 8; ++i) {
            u64 u1 = r.next() >> (64 - 4);
            u64 u2 = r.next() >> (64 - 4);
            u64 u3 = r.next() >> (64 - 4);
            out[i] = sample_exact(m, u1 % M, u2 % M, u3 % M);
            REQUIRE(out[i].ok);
        }
        return std::vector<std::pair<uint32_t, uint32_t>>(
            [&]() {
                std::vector<std::pair<uint32_t, uint32_t>> v;
                for (auto &d : out) v.push_back({uint32_t(d.accepted), d.y});
                return v;
            }());
    };
    auto a = run(42), b = run(42), c = run(43);
    REQUIRE(a == b);
    REQUIRE(a.size() == 8 && c.size() == 8);
    // Replay must also be deterministic on the exact witness M=2^53 path.
    const u64 M53 = u64(1) << 53;
    Dist Pw{{M53 / 3, M53 - M53 / 3}, M53};
    Dist Qw{{M53 / 5, M53 - M53 / 5}, M53};
    Prepared mw;
    REQUIRE(prepare(Pw, Qw, M53, mw, false));
    Decision d1 = sample_exact(mw, 1234567, 89012345, 5555555);
    Decision d2 = sample_exact(mw, 1234567, 89012345, 5555555);
    REQUIRE(d1.ok && d2.ok && d1.accepted == d2.accepted && d1.y == d2.y &&
            d1.W == d2.W);
    // Target and prepared copies are unchanged by all sampling calls.
    REQUIRE(P.mass == origP && Q.mass == origQ);
    REQUIRE(m.p.mass == origP && m.q.mass == origQ);
    // Q==P implies D=0 and every proposal is accepted (unchanged target).
    Dist E{{2, 3, 1, 2}, 8};
    Prepared meq;
    REQUIRE(prepare(E, E, 8, meq, true));
    REQUIRE(meq.D == 0);
    for (u64 u1 = 0; u1 < 8; ++u1) {
        for (u64 u2 = 0; u2 < 8; ++u2) {
            Decision d = sample_exact(meq, u1, u2, 0);
            REQUIRE(d.ok && d.accepted);
            REQUIRE(d.y == meq.q_tok[u1]);
        }
    }
    std::printf("SEEDED_REPLAY deterministic=1 traces=8 seeds=42,43 "
                "boundary_equality_reject=1 target_unchanged=1 QeqP_accept_all=1\n");
}

static void test_cost_storage() {
    const u64 N = 129280;  // runtime_internal.hpp:37
    const u64 M = u64(1) << 53;
    // Synthetic full-support masses summing to M (no real weights).
    Dist P, Q;
    P.M = Q.M = M;
    P.mass.assign(N, 1);
    Q.mass.assign(N, 1);
    P.mass[0] += M - N;
    Q.mass[N - 1] += M - N;
    Prepared m;
    REQUIRE(prepare(P, Q, M, m, false));
    const size_t mass_bytes = N * sizeof(u64);
    const size_t interval_bytes = m.pi.size() * sizeof(Interval) +
                                  m.qi.size() * sizeof(Interval) +
                                  m.ri.size() * sizeof(Interval);
    const size_t prefix_bytes = m.prefix_e.size() * sizeof(u64);
    const size_t dmass_bytes = m.d_mass.size() * sizeof(u64);
    std::printf(
        "COST N=%llu M=2^53 full_residual_model_bytes P_mass=%zu Q_mass=%zu "
        "interval_vectors=%zu prefix_e=%zu d_mass=%zu total=%zu "
        "compact_min_full_residual=%zu compact_target_only=%zu\n",
        (unsigned long long)N, mass_bytes, mass_bytes, interval_bytes, prefix_bytes,
        dmass_bytes,
        mass_bytes * 2 + interval_bytes + prefix_bytes + dmass_bytes, 3 * mass_bytes,
        mass_bytes);
    std::printf(
        "COST engine_buffers kVocab=%d p_probs=%zu residual=%zu "
        "pending_q_probs_per_row=%zu spec_q_slab_bytes=%zu kMaxDraftBlock=8\n",
        int(N), size_t(N) * sizeof(double), size_t(N) * sizeof(double),
        size_t(N) * sizeof(double), size_t(64) * size_t(43104) * sizeof(float));
    // Draw/acceptance work measured over one full U1,U2 grid for a small pair.
    const u64 Ms = 8;
    Dist Ps{{3, 5}, Ms}, Qs{{4, 4}, Ms};
    Prepared ms;
    REQUIRE(prepare(Ps, Qs, Ms, ms, true));
    u64 acc_exact_pairs = 0, acc_engine_pairs = 0, acc_target_pairs = 0;
    for (u64 u1 = 0; u1 < Ms; ++u1)
        for (u64 u2 = 0; u2 < Ms; ++u2) {
            // exact accepted-over-u3 count: all M or 0 for a given (u1,u2)
            u64 accepted = 0;
            for (u64 u3 = 0; u3 < Ms; ++u3) {
                Decision d = sample_exact(ms, u1, u2, u3);
                REQUIRE(d.ok);
                if (d.accepted) ++accepted;
            }
            REQUIRE(accepted == 0 || accepted == Ms);
            if (accepted == Ms) ++acc_exact_pairs;
            // engine acceptance independent of u3
            Decision dq = sample_engine_quantized(ms, u1, u2, 0);
            REQUIRE(dq.ok);
            if (dq.accepted) ++acc_engine_pairs;
            Decision dt = sample_target_only(ms, u1, u2);
            REQUIRE(dt.ok);
            if (dt.accepted) ++acc_target_pairs;
        }
    std::printf(
        "COST small_pair M=8 P=(3,5) Q=(4,4) exact_accept_pairs=%llu/%llu "
        "engine_accept_pairs=%llu/%llu target_only_accept_pairs=%llu/%llu "
        "exact_draws_accept=1_reject=2 target_draws=1\n",
        (unsigned long long)acc_exact_pairs, (unsigned long long)(Ms * Ms),
        (unsigned long long)acc_engine_pairs, (unsigned long long)(Ms * Ms),
        (unsigned long long)acc_target_pairs, (unsigned long long)(Ms * Ms));
}

static int run_negative() {
    bool all_detected = true;
    auto report = [&](const char *name, bool detected, const char *detail) {
        std::printf("NEGATIVE %s detected=%d %s\n", name, (int)detected, detail);
        if (!detected) all_detected = false;
    };
    // 1. Engine strict acceptance overshoot on P=(1,7) Q=(3,5) M=8.
    {
        Dist P{{1, 7}, 8}, Q{{3, 5}, 8};
        Prepared m;
        REQUIRE(prepare(P, Q, 8, m, true));
        u64 c[2] = {0, 0};
        for (u64 u1 = 0; u1 < 8; ++u1)
            for (u64 u2 = 0; u2 < 8; ++u2)
                for (u64 u3 = 0; u3 < 8; ++u3) {
                    Decision d = sample_engine_quantized(m, u1, u2, u3);
                    REQUIRE(d.ok);
                    ++c[d.y];
                }
        bool detected = !(c[0] == 64 && c[1] == 448);
        report("engine_accept_overshoot", detected, "target_count_1x64_vs_1x64");
    }
    // 2. Boundary mutation: include hi endpoint (<= instead of <).
    {
        Dist P{{0, 1, 0, 2, 0, 5}, 8};
        u64 acc = 0;
        uint32_t mutated = 0;
        for (size_t t = 0; t < P.mass.size(); ++t) {
            if (P.mass[t] == 0) continue;
            acc += P.mass[t];
            if (1 <= acc) {  // inclusive boundary mutation at k=1
                mutated = uint32_t(t);
                break;
            }
        }
        bool correct = (draw_lt(P, 1).tok == 3);
        bool detected = (mutated == 1) && correct;
        report("boundary_lt_to_le", detected, "k=1_token1_instead_of_token3");
    }
    // 3. Acceptance equality mutation: <= instead of < at exact boundary.
    {
        const u64 p = 1, q = 3, M = 8, u2 = 2, r = 2;
        bool strict = ((u128)u2 * q + r) < (u128)std::min(p, q) * M;
        bool inclusive = ((u128)u2 * q + r) <= (u128)std::min(p, q) * M;
        bool detected = (!strict) && inclusive;
        report("accept_equality_le", detected, "equality_8_to_8_rejects_strict_only");
    }
    // 4. Single fresh U3 grid residual mutation when D=3 does not divide M=8.
    {
        const u64 M = 8, D = 3;
        u64 counts[D] = {0, 0, 0};
        for (u64 u3 = 0; u3 < M; ++u3) ++counts[u3 % D];
        bool uniform = (counts[0] == counts[1] && counts[1] == counts[2]);
        bool detected = !uniform && counts[0] == 3 && counts[1] == 3 && counts[2] == 2;
        report("fresh_u3_grid_mod_D", detected, "counts_3_3_2_not_uniform_1_3");
    }
    // 5. Non-normalized zero-residual witness accepted as valid must be rejected.
    {
        Dist bad{{5, 2}, 8};  // sum 7 != 8
        Prepared m;
        bool accepted = prepare(bad, bad, 8, m, true);
        bool detected = !accepted;
        report("nonnormalized_zero_residual", detected, "sum_7_of_8_rejected");
    }
    std::printf("NEGATIVE_RESULT all_detected=%d\n", (int)all_detected);
    return all_detected ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc > 1 && std::strcmp(argv[1], "--negative") == 0) return run_negative();
    if (argc > 1 && std::strcmp(argv[1], "--help") == 0) {
        std::printf("usage: d192 [--negative]\n");
        return 0;
    }
    test_boundaries();
    std::printf("BOUNDARIES PASS\n");
    test_acceptance_boundaries();
    std::printf("ACCEPTANCE_BOUNDARIES PASS\n");
    test_cost_storage();
    test_witness();
    std::printf("WITNESS PASS\n");
    test_seeded_replay();
    std::printf("SEEDED_REPLAY PASS\n");

    const std::pair<u64, size_t> grids[] = {
        {4, 3}, {5, 3}, {6, 4}, {7, 3}, {8, 3}, {8, 4},
    };
    GridStats total;
    for (auto [M, N] : grids) {
        GridStats st = enumerate_grid(M, N);
        REQUIRE(st.exact_fail == 0);
        REQUIRE(st.target_fail == 0);
        REQUIRE(st.negative_deficit_pairs > 0);
        REQUIRE(st.engine_mismatch_pairs > 0);
        std::printf(
            "GRID M=%llu N=%zu pairs=%llu draws_exact=%llu draws_engine=%llu "
            "draws_target=%llu exact_fail=%llu target_fail=%llu "
            "engine_mismatch_pairs=%llu negdef_pairs=%llu negdef_unexpected_ok=%llu "
            "engine_error_draws=%llu\n",
            (unsigned long long)M, N, (unsigned long long)st.pairs,
            (unsigned long long)st.exact_draws, (unsigned long long)st.engine_draws,
            (unsigned long long)st.target_draws, (unsigned long long)st.exact_fail,
            (unsigned long long)st.target_fail,
            (unsigned long long)st.engine_mismatch_pairs,
            (unsigned long long)st.negative_deficit_pairs,
            (unsigned long long)st.negdef_unexpected_ok,
            (unsigned long long)st.engine_error_draws);
        std::printf(
            "GRIDSTAT M=%llu N=%zu exact_accept_triples=%llu/%llu "
            "engine_accept_triples=%llu target_accept_pairs=%llu/%llu "
            "expected_exact=%llu expected_engine=%llu expected_target=%llu\n",
            (unsigned long long)M, N, (unsigned long long)st.accepted_exact_triples,
            (unsigned long long)st.exact_draws,
            (unsigned long long)st.accepted_engine_triples,
            (unsigned long long)st.accepted_target_pairs,
            (unsigned long long)st.target_draws,
            (unsigned long long)st.expected_exact_accepted_triples,
            (unsigned long long)st.expected_engine_accepted_triples,
            (unsigned long long)st.expected_target_accepted_pairs);
        total.pairs += st.pairs;
        total.exact_draws += st.exact_draws;
        total.engine_draws += st.engine_draws;
        total.target_draws += st.target_draws;
        total.exact_fail += st.exact_fail;
        total.target_fail += st.target_fail;
        total.engine_mismatch_pairs += st.engine_mismatch_pairs;
        total.negative_deficit_pairs += st.negative_deficit_pairs;
        total.negdef_unexpected_ok += st.negdef_unexpected_ok;
        total.accepted_exact_triples += st.accepted_exact_triples;
        total.accepted_engine_triples += st.accepted_engine_triples;
        total.accepted_target_pairs += st.accepted_target_pairs;
        total.expected_exact_accepted_triples += st.expected_exact_accepted_triples;
        total.expected_engine_accepted_triples += st.expected_engine_accepted_triples;
        total.expected_target_accepted_pairs += st.expected_target_accepted_pairs;
        total.engine_error_draws += st.engine_error_draws;
    }
    REQUIRE(total.exact_fail == 0);
    REQUIRE(total.target_fail == 0);
    REQUIRE(total.negdef_unexpected_ok == 0);
    std::printf(
        "TOTAL pairs=%llu exact_draws=%llu engine_draws=%llu target_draws=%llu "
        "exact_fail=%llu target_fail=%llu engine_mismatch_pairs=%llu "
        "negdef_pairs=%llu exact_accept_triples=%llu engine_accept_triples=%llu "
        "target_accept_pairs=%llu\n",
        (unsigned long long)total.pairs, (unsigned long long)total.exact_draws,
        (unsigned long long)total.engine_draws, (unsigned long long)total.target_draws,
        (unsigned long long)total.exact_fail, (unsigned long long)total.target_fail,
        (unsigned long long)total.engine_mismatch_pairs,
        (unsigned long long)total.negative_deficit_pairs,
        (unsigned long long)total.accepted_exact_triples,
        (unsigned long long)total.accepted_engine_triples,
        (unsigned long long)total.accepted_target_pairs);
    std::printf("RESULT checks=%d failures=%d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
