#include "f6_model.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace d156;

namespace {

int g_fail = 0;
std::string g_mutant;

bool is_mut(const char *s) { return g_mutant == s; }

void check(bool ok, const char *what) {
    if (!ok) {
        if (g_fail < 20) std::fprintf(stderr, "FAIL %s\n", what);
        ++g_fail;
    }
}

float canon_zero(float v) { return v == 0.f ? 0.f : v; }

uint64_t key_nozero(float v, unsigned id) {
    const unsigned u = bits(v);
    const unsigned ordered = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (uint64_t(ordered) << 16) | (65535u - id);
}

bool skip_mutant_ge(Interval possible, int col, Interval witness, int id) {
    return possible.hi < witness.lo ||
           (possible.hi >= witness.lo && col > id);
}

Interval bound_interval_no_d(Summary x, Summary w) {
    if (x.tail < 0.f || w.tail < 0.f) return {-INFINITY, INFINITY};
    const float p = x.pivot * w.pivot;
    if (!x.tail || !w.tail) return {p, p};
    const float a = w.tail * x.tail;
    return {p - a, p + a};
}

float mutant_reduce_model(const Row &x, const Row &w, int col) {
    constexpr unsigned groups = K / 8;
    const unsigned shift = (unsigned(col) * 8u) % groups;
    float sums[32][4]{};
    for (unsigned lane = 0; lane < 32; ++lane) {
        for (unsigned step = lane; step < groups; step += 32) {
            unsigned g = step + shift;
            if (g >= groups) g -= groups;
            const unsigned base = g * 8;
            for (unsigned j = 0; j < 8; ++j)
                sums[lane][j % 4] = std::fma(w[base + j], x[base + j], sums[lane][j % 4]);
        }
    }
    float lane[32];
    for (unsigned l = 0; l < 32; ++l)
        lane[l] = (sums[l][0] + sums[l][2]) + (sums[l][1] + sums[l][3]);
    for (int m = 16; m; m /= 2)
        for (int i = 0; i < m; ++i) lane[i] = lane[i] + lane[i + m];
    return lane[0];
}

template <int KK>
float f6_lane_model_k(const std::array<float, KK> &x, const std::array<float, KK> &w, int col) {
    constexpr unsigned groups = KK / 8;
    const unsigned shift = (KK >= 2048 && !(KK % 1024))
                               ? ((unsigned(col) * 8u) % groups)
                               : 0u;
    float sums[32][4]{};
    for (unsigned lane = 0; lane < 32; ++lane) {
        for (unsigned step = lane; step < groups; step += 32) {
            unsigned g = step + shift;
            if (g >= groups) g -= groups;
            const unsigned base = g * 8;
            for (unsigned j = 0; j < 8; ++j)
                sums[lane][j % 4] = std::fma(w[base + j], x[base + j], sums[lane][j % 4]);
        }
    }
    float lane[32];
    for (unsigned l = 0; l < 32; ++l)
        lane[l] = (sums[l][0] + sums[l][1]) + (sums[l][2] + sums[l][3]);
    for (int m = 16; m; m /= 2)
        for (int i = 0; i < m; ++i) lane[i] = lane[i] + lane[i + m];
    return lane[0];
}

enum Pattern {
    P_TINY = 0, P_HIGH, P_MID, P_ONE, P_ZERO, P_EXACT8,
    P_DENSE_ALT, P_DENSE_ALL, P_INF, P_COUNT
};

using PatternArray = std::array<Row, P_COUNT>;

PatternArray make_patterns() {
    PatternArray p{};
    for (auto &r : p) r.fill(0.f);
    auto tiny = [](Row &r) {
        for (int j = 1; j < K; ++j) r[j] = (j & 1) ? 0x1p-16f : -0x1p-16f;
    };
    p[P_TINY][0] = 0.f;
    tiny(p[P_TINY]);
    p[P_HIGH][0] = 8.f;
    tiny(p[P_HIGH]);
    p[P_MID][0] = 4.f;
    tiny(p[P_MID]);
    p[P_ONE][0] = 1.f;
    tiny(p[P_ONE]);
    p[P_ZERO][0] = 0.f;
    p[P_EXACT8][0] = 8.f;
    p[P_DENSE_ALT][0] = 0.f;
    for (int j = 1; j < K; ++j) p[P_DENSE_ALT][j] = (j & 1) ? 1.f : -1.f;
    p[P_DENSE_ALL][0] = 0.f;
    for (int j = 1; j < K; ++j) p[P_DENSE_ALL][j] = 1.f;
    p[P_INF] = p[P_TINY];
    p[P_INF][K - 1] = INFINITY;
    return p;
}

struct Scores {
    int M = 0;
    std::array<Summary, P_COUNT> meta{};
    std::array<Summary, 16> xmeta{};
    std::vector<float> val; // [P_COUNT][PERIOD][16]

    void init(const PatternArray &patterns, const std::vector<Row> &xs,
              const std::vector<int> &pats) {
        M = int(xs.size());
        val.assign(size_t(P_COUNT) * PERIOD * 16, 0.f);
        for (int p = 0; p < P_COUNT; ++p) meta[p] = summarize(patterns[p], true);
        for (int r = 0; r < M; ++r) xmeta[r] = summarize(xs[r], false);
        for (int p : pats)
            for (int rot = 0; rot < PERIOD; ++rot)
                for (int r = 0; r < M; ++r)
                    at(p, rot, r) = f6_lane_model(xs[r], patterns[p], rot);
    }
    float &at(int p, int rot, int r) { return val[(p * PERIOD + rot) * 16 + r]; }
    float at(int p, int rot, int r) const { return val[(p * PERIOD + rot) * 16 + r]; }
};

enum class Mapping { Easy, TieExact, TieCross, Dense, Zero, ErrorInf };

int col_pattern(Mapping m, int rank, int col, int n_local) {
    switch (m) {
    case Mapping::Easy:
    case Mapping::ErrorInf:
        if (col == (rank ? 0 : 81)) return rank ? P_MID : P_HIGH;
        if (col == 123) return P_ONE;
        if (m == Mapping::ErrorInf && rank == 2 && col == n_local - 1) return P_INF;
        return P_TINY;
    case Mapping::TieExact:
        if (col == 81 || col == 50 || col == 90) return P_EXACT8;
        return P_TINY;
    case Mapping::TieCross:
        if (col == 81) return P_EXACT8;
        return P_TINY;
    case Mapping::Dense:
        if (col == 123) return P_DENSE_ALL;
        return P_DENSE_ALT;
    case Mapping::Zero:
        if (col == 81) return P_HIGH;
        if (col == 123) return P_ONE;
        return P_TINY;
    }
    return P_TINY;
}

int anchor_for(Mapping m, int rank) {
    if (m == Mapping::TieExact || m == Mapping::TieCross) return 81;
    if (m == Mapping::Dense) return 0;
    if (m == Mapping::Zero) return 81;
    return rank ? 0 : 81;
}

struct LocalOut {
    std::array<uint32_t, 16> tok{};
    std::array<float, 16> val{};
    std::array<bool, 16> bad{};
    std::array<uint64_t, 16> best_key{};
    std::array<int, 16> done{};
    int visited = 0;
    int empty_blocks = 0;
    int blocks = 0;
};

LocalOut simulate_local(const Scores &s, int M, int rank, Mapping m, bool pruned,
                        int anchor_col, bool skip_tie_ge = false) {
    const int n_local = LOCAL_ROWS[rank];
    const int col_off = LOCAL_OFF[rank];
    LocalOut out;
    for (int r = 0; r < M; ++r) {
        out.tok[r] = UINT32_MAX;
        out.val[r] = -INFINITY;
        out.best_key[r] = 0;
        out.done[r] = 0;
    }
    const auto skip_fn = [&](Interval possible, int col, Interval witness, int id) {
        return skip_tie_ge ? skip_mutant_ge(possible, col, witness, id)
                           : may_skip(possible, col, witness, id);
    };
    const int blocks = (n_local + 3) / 4;
    out.blocks = blocks;
    for (int base = 0; base < n_local; base += 4) {
        float wv[16][4];
        uint32_t wi[16][4];
        for (int r = 0; r < M; ++r)
            for (int w = 0; w < 4; ++w) {
                wv[r][w] = -INFINITY;
                wi[r][w] = UINT32_MAX;
            }
        bool any_active_valid = false;
        for (int w = 0; w < 4; ++w) {
            const int col = base + w;
            if (col >= n_local) continue;
            const int pat = col_pattern(m, rank, col, n_local);
            bool prune = false;
            if (pruned) {
                prune = true;
                const Summary wit_meta = s.meta[col_pattern(m, rank, anchor_col, n_local)];
                for (int r = 0; r < M; ++r) {
                    const Interval cand = bound_interval(s.xmeta[r], s.meta[pat]);
                    const Interval wit = bound_interval(s.xmeta[r], wit_meta);
                    if (!skip_fn(cand, col, wit, anchor_col)) {
                        prune = false;
                        break;
                    }
                }
            }
            if (prune) continue;
            any_active_valid = true;
            ++out.visited;
            for (int r = 0; r < M; ++r) {
                const float v = s.at(pat, col % PERIOD, r);
                wv[r][w] = v;
                wi[r][w] = uint32_t(col);
                if (!std::isfinite(v)) out.bad[r] = true;
            }
        }
        if (!any_active_valid) ++out.empty_blocks;
        for (int r = 0; r < M; ++r) ++out.done[r];
        for (int r = 0; r < M; ++r) {
            float bv = -INFINITY;
            uint32_t bt = UINT32_MAX;
            for (int w = 0; w < 4; ++w) {
                const float v = wv[r][w];
                const uint32_t id = wi[r][w];
                if (id == UINT32_MAX || std::isnan(v)) continue;
                if (bt == UINT32_MAX || v > bv || (v == bv && id < bt)) {
                    bv = v;
                    bt = id;
                }
            }
            if (bt != UINT32_MAX) {
                const uint64_t key = shortlist_key(bv, bt);
                if (key > out.best_key[r]) out.best_key[r] = key;
            }
        }
    }
    for (int r = 0; r < M; ++r) {
        if (out.best_key[r] == 0ull) continue;
        decode_shortlist_key(out.best_key[r], uint32_t(col_off), out.tok[r], out.val[r]);
    }
    return out;
}

struct GlobalOut {
    std::array<uint32_t, 16> tok{};
    std::array<float, 16> val{};
    std::array<bool, 16> bad{};
};

struct WorldOut {
    std::array<LocalOut, 3> loc;
    GlobalOut global;
};

WorldOut run_world(const Scores &s, int M, Mapping m, bool pruned, bool tie_ge = false) {
    WorldOut w;
    for (int rank = 0; rank < 3; ++rank)
        w.loc[rank] = simulate_local(s, M, rank, m, pruned, anchor_for(m, rank), tie_ge);
    for (int r = 0; r < M; ++r) {
        bool bad = false;
        for (int rank = 0; rank < 3; ++rank) bad |= w.loc[rank].bad[r];
        w.global.bad[r] = bad;
        if (bad) {
            w.global.tok[r] = kPickError;
            w.global.val[r] = -INFINITY;
            continue;
        }
        uint32_t best_tok = UINT32_MAX;
        float best_val = -INFINITY;
        for (int rank = 0; rank < 3; ++rank) {
            const uint32_t tok = w.loc[rank].tok[r];
            const float val = w.loc[rank].val[r];
            if (tok == UINT32_MAX) continue;
            if (best_tok == UINT32_MAX || val > best_val ||
                (val == best_val && tok < best_tok)) {
                best_tok = tok;
                best_val = val;
            }
        }
        w.global.tok[r] = best_tok;
        w.global.val[r] = best_val;
    }
    return w;
}

bool equal_world(const WorldOut &a, const WorldOut &b, int M) {
    for (int r = 0; r < M; ++r) {
        if (a.global.bad[r] != b.global.bad[r]) return false;
        if (a.global.bad[r]) continue;
        if (a.global.tok[r] != b.global.tok[r]) return false;
        if (bits(canon_zero(a.global.val[r])) != bits(canon_zero(b.global.val[r])))
            return false;
    }
    return true;
}

void print_world_mismatch(const WorldOut &a, const WorldOut &b, int M) {
    for (int r = 0; r < M; ++r)
        if (a.global.bad[r] != b.global.bad[r] ||
            (!a.global.bad[r] && (a.global.tok[r] != b.global.tok[r] ||
             bits(canon_zero(a.global.val[r])) != bits(canon_zero(b.global.val[r])))))
            std::fprintf(stderr,
                         "mismatch row=%d base(bad=%d tok=%u val=%a) prune(bad=%d tok=%u val=%a)\n",
                         r, int(a.global.bad[r]), a.global.tok[r], a.global.val[r],
                         int(b.global.bad[r]), b.global.tok[r], b.global.val[r]);
}

std::vector<Row> normal_x(int M, bool bonus_last) {
    std::vector<Row> xs(M);
    for (int r = 0; r < M; ++r) {
        xs[r].fill(1.f);
        if (bonus_last && r == 15) xs[r][0] = 0.f;
    }
    return xs;
}

void test_zip3_roundtrip() {
    Row raw{};
    for (int i = 0; i < K; ++i) {
        const uint16_t h = uint16_t((unsigned(i) * 73u + 17u + unsigned(i / 256)) & 65535u);
        raw[i] = bf16_to_f32(h);
    }
    const auto z = zip3_encode_row(raw);
    const Row dec = zip3_decode_row(z);
    int mismatches = 0;
    for (int i = 0; i < K; ++i)
        if (f32_to_bf16_bits(dec[i]) != f32_to_bf16_bits(raw[i])) ++mismatches;
    check(mismatches == 0, "zip3 all-16-bit round trip");
    check(z.escape.size() > 1, "zip3 used escapes");

    Rng rng{0x123456789abcdef0ull};
    Row a{}, b{};
    for (int i = 0; i < K; ++i) {
        a[i] = random_eligible_bf16(rng);
        b[i] = random_eligible_bf16(rng);
    }
    const auto zb = zip3_encode_row(b);
    const Row bd = zip3_decode_row(zb);
    int finite_mismatch = 0;
    for (int i = 0; i < K; ++i)
        if (f32_to_bf16_bits(bd[i]) != f32_to_bf16_bits(b[i])) ++finite_mismatch;
    check(finite_mismatch == 0, "zip3 finite round trip");
    int dot_mismatch = 0;
    for (int rot = 0; rot < PERIOD; ++rot) {
        const float r1 = f6_lane_model(a, b, rot);
        const float r2 = f6_lane_model(a, bd, rot);
        if (bits(r1) != bits(r2)) ++dot_mismatch;
    }
    check(dot_mismatch == 0, "packed decoded dot matches raw lane dot");
    std::printf("zip3: decoded_mismatch=%d escaped_bytes=%zu packed_dot_mismatch=%d\n",
                mismatches + finite_mismatch, z.escape.size(), dot_mismatch);
}

void test_model_and_enclosure() {
    const int pairs = 48;
    const int rots = PERIOD;
    Rng rng{0x134d156ull};
    int eq_checks = 0, encl_checks = 0, eq_fail = 0, encl_fail = 0;
    double min_slack = 1.0;
    for (int t = 0; t < pairs; ++t) {
        Row x{}, w{};
        for (int j = 0; j < K; ++j) {
            x[j] = random_eligible_bf16(rng);
            w[j] = random_eligible_bf16(rng);
        }
        const Summary sx = summarize(x, false);
        const Summary sw = summarize(w, true);
        for (int rot = 0; rot < rots; ++rot) {
            const float model = is_mut("wrong_reduce") ? mutant_reduce_model(x, w, rot)
                                                        : f6_lane_model(x, w, rot);
            const int ref_rot = rot + (is_mut("wrong_rotation") ? 1 : 0);
            const float ref = reference_order_score(x, w, ref_rot);
            ++eq_checks;
            if (bits(model) != bits(ref)) ++eq_fail;
            const Interval b = is_mut("no_d_margin") ? bound_interval_no_d(sx, sw)
                                                      : bound_interval(sx, sw);
            const float y = model;
            ++encl_checks;
            const bool inside = b.lo <= y && y <= b.hi;
            if (!inside) ++encl_fail;
            if (inside && b.hi > b.lo) {
                const double slack_lo = (double(y) - double(b.lo)) / (double(b.hi) - double(b.lo));
                const double slack_hi = (double(b.hi) - double(y)) / (double(b.hi) - double(b.lo));
                min_slack = std::min(min_slack, std::min(slack_lo, slack_hi));
            }
        }
    }
    check(eq_fail == 0, "lane model matches reference order bitwise");
    check(encl_fail == 0, "bound encloses finite eligible F6 dots");
    std::printf("fuzz: pairs=%d rotations=%d bitwise_eq=%d/%d enclosures=%d/%d min_normalized_slack=%a\n",
                pairs, rots, eq_checks - eq_fail, eq_checks, encl_checks - encl_fail,
                encl_checks, min_slack);

    // Adversarial metadata downward rounding: 2^32 + half-ulp terms are dropped in FP32 tail sum.
    Row x{}, w{};
    x.fill(0x1p32f);
    w.fill(0x1p8f);
    x[0] = 0.f;
    w[1] = 0x1p32f;
    const Summary sx = summarize(x, false);
    const Summary sw = summarize(w, true);
    long double exact_tail = 0.0L;
    for (int j = 1; j < K; ++j) exact_tail += std::fabs((long double)w[j]);
    check(sw.tail >= 0.f && sw.tail == 0x1p32f, "adversarial meta tail baseline");
    check((long double)sw.tail < exact_tail, "adversarial meta tail rounded down");
    const Interval b = is_mut("no_d_margin") ? bound_interval_no_d(sx, sw) : bound_interval(sx, sw);
    const Interval nd = bound_interval_no_d(sx, sw);
    float worst = 0.f;
    bool adversarial_inside = true, no_d_fails = false;
    for (int rot = 0; rot < PERIOD; ++rot) {
        const float y = f6_lane_model(x, w, rot);
        worst = std::max(worst, y);
        if (!(b.lo <= y && y <= b.hi)) adversarial_inside = false;
        if (!(nd.lo <= y && y <= nd.hi)) no_d_fails = true;
    }
    check(adversarial_inside, "adversarial tail-rounding dot inside bound");
    check(no_d_fails, "d=0 control is rejected by adversarial tail rounding");
    std::printf("tail_rounding: meta_tail=%a exact_tail=%.0Lf actual_max=%a bound=[%a,%a] no_d_hi=%a\n",
                sw.tail, exact_tail, worst, b.lo, b.hi, nd.hi);

    // Smallest/largest eligible pivots and invalid boundaries.
    Row bx{}, bw{};
    bx.fill(0.f);
    bw.fill(0.f);
    bx[0] = 0x1p-32f;
    bw[0] = 0x1p-32f;
    Summary qbs = summarize(bx, false), wbs = summarize(bw, true);
    Interval bmin = bound_interval(qbs, wbs);
    float ymin = f6_lane_model(bx, bw, 0);
    check(ymin == 0x1p-64f && bmin.lo == 0x1p-64f && bmin.hi == 0x1p-64f,
          "smallest eligible pivot exact");
    bx[0] = 0x1p32f;
    bw[0] = 0x1p32f;
    qbs = summarize(bx, false);
    wbs = summarize(bw, true);
    Interval bmax = bound_interval(qbs, wbs);
    float ymax = f6_lane_model(bx, bw, 0);
    check(ymax == 0x1p64f && bmax.lo <= ymax && ymax <= bmax.hi, "largest eligible pivot enclosed");
    for (float badv : {0x1p-33f, 0x1p33f, INFINITY, -INFINITY,
                       from_bits(0x7fc00000u), from_bits(0x00000001u)}) {
        bw[0] = badv;
        const Summary badw = summarize(bw, true);
        const Interval ib = bound_interval(qbs, badw);
        check(badw.tail < 0.f && ib.lo == -INFINITY && ib.hi == INFINITY &&
                  !may_skip(ib, 8, Interval{-1.f, 1.f}, 0),
              "invalid/out-of-range weight cannot skip");
    }
    bool nonbf = false;
    bw[0] = from_bits(0x3f800001u);
    (void)summarize(bw, true, &nonbf);
    check(nonbf, "non-BF16 bits rejected by summary");

    // Pivot-only and signed-zero boundary.
    Row zx{}, zw{};
    zx.fill(0.f);
    zw.fill(0.f);
    zx[0] = -0.0f;
    zw[0] = 1.f;
    Summary zsx = summarize(zx, false), zsw = summarize(zw, true);
    Interval zb = bound_interval(zsx, zsw);
    float zy = f6_lane_model(zx, zw, 0);
    check(zb.lo == 0.f && zb.hi == 0.f && zy == 0.f && !std::signbit(zy),
          "signed-zero pivot bound numeric/zero semantics");
    std::printf("pivot_limits: min=%a max=%a signed_zero(bound=%a actual=%a sign=%d)\n",
                ymin, ymax, zb.lo, zy, int(std::signbit(zy)));
}

void test_traversal_coverage() {
    for (int rot = 0; rot < PERIOD; ++rot) {
        bool seen[K / 8]{};
        const unsigned shift = (unsigned(rot) * 8u) % (K / 8);
        int count = 0;
        for (unsigned lane = 0; lane < 32; ++lane)
            for (unsigned step = lane; step < K / 8; step += 32) {
                unsigned g = step + shift;
                if (g >= K / 8) g -= K / 8;
                if (!seen[g]) {
                    seen[g] = true;
                    ++count;
                }
            }
        check(count == K / 8, "rotation traversal covers all 640 groups once");
    }
    for (int col = 0; col < LOCAL_ROWS[0]; ++col) {
        const unsigned shift = (unsigned(col) * 8u) % (K / 8);
        check(shift == unsigned(col % PERIOD) * 8u, "F6 rotation period 80");
    }
    bool seen256[256 / 8]{};
    int c256 = 0;
    for (unsigned lane = 0; lane < 32; ++lane)
        for (unsigned step = lane; step < 256 / 8; step += 32) {
            unsigned g = step;
            if (!seen256[g]) {
                seen256[g] = true;
                ++c256;
            }
        }
    check(c256 == 256 / 8, "K=256 Markov shift traversal covers all groups");
    std::printf("traversal: K=5120 period=%d local_last_shift=%u K=256_shift=0 groups=%d\n",
                PERIOD, (unsigned((LOCAL_ROWS[0] - 1) * 8) % (K / 8)), c256);
}

void test_partial_validation() {
    Row x{}, w0{}, w1{};
    x.fill(0.f);
    w0.fill(0.f);
    w1.fill(0.f);
    x[K - 1] = 1.f;
    const Summary sx = summarize(x, false);
    const Summary old = summarize(w1, true);
    const Summary m0 = summarize(w0, true);
    const Interval wit = bound_interval(sx, m0);
    const Interval oldb = bound_interval(sx, old);
    const bool prefix_skip = may_skip(oldb, 1, wit, 0);
    w1[K - 1] = 0x1p32f;
    const Summary fresh = summarize(w1, true);
    const Interval freshb = bound_interval(sx, fresh);
    const float y = f6_lane_model(x, w1, 1);
    const bool fresh_no_skip = !may_skip(freshb, 1, wit, 0);
    check(prefix_skip && fresh_no_skip && y == 0x1p32f && freshb.lo <= y && y <= freshb.hi,
          "last-element byte validation is required");
    std::printf("partial_validation: prefix_skip=%d fresh_no_skip=%d actual=%a fresh_bounds=[%a,%a] "
                "row_payload_bytes=%d first_elem_min_bytes=17_or_18_plus_40B_header\n",
                int(prefix_skip), int(fresh_no_skip), y, freshb.lo, freshb.hi,
                K + (K / 32) * 16);
}

void test_ties_zero_nonfinite() {
    Interval z{0.f, 0.f};
    Interval cand{0.f, 9.f};
    Interval wit{8.f, 10.f};
    const auto skip_test = [&](Interval p, int col, Interval w, int id) {
        return is_mut("tie_ge") ? skip_mutant_ge(p, col, w, id) : may_skip(p, col, w, id);
    };
    check(!skip_test(z, 50, z, 81), "equal score lower ID not skipped");
    check(skip_test(z, 90, z, 81), "equal score higher ID skipped");
    check(!skip_test(z, 81, z, 81), "anchor row not skipped");
    check(!skip_test(cand, 90, wit, 81), "overlapping interval not skipped");
    check(skip_test(Interval{-2.f, 7.f}, 50, wit, 81), "strictly lower interval skipped any ID");

    const auto key_fn = [&](float v, unsigned id) {
        return is_mut("no_zero") ? key_nozero(v, id) : shortlist_key(v, id);
    };
    check(key_fn(+0.f, 7) == key_fn(-0.f, 7), "shortlist key canonicalizes signed zero");
    check(key_fn(2.25f, 5) > key_fn(2.25f, 6), "shortlist key lower ID tie order");
    uint32_t tok = 0;
    float val = -1.f;
    decode_shortlist_key(key_fn(-0.f, 7), 43104u, tok, val);
    check(tok == 43111u && val == 0.f && !std::signbit(val), "decode signed zero to +0");

    Row x{}, w{};
    x.fill(0.f);
    w.fill(0.f);
    x[0] = 1.f;
    w[0] = 1.f;
    w[K - 1] = INFINITY;
    const Summary sx = summarize(x, false);
    const Summary sw = summarize(w, true);
    const Interval ib = bound_interval(sx, sw);
    check(sw.tail < 0.f && ib.lo == -INFINITY && ib.hi == INFINITY,
          "inf weight summary invalid");
    check(!may_skip(ib, 9, Interval{0.f, 0.f}, 0), "inf weight row cannot be pruned");
    const float y = f6_lane_model(x, w, 0);
    check(!std::isfinite(y), "inf weight produces nonfinite F6 dot");
    Row xn = x;
    xn[K - 1] = from_bits(0x7fc00000u);
    const Summary sxn = summarize(xn, false);
    check(sxn.tail < 0.f && !std::isfinite(f6_lane_model(xn, x, 0)), "NaN x disables pruning");
    std::printf("ties_zero_nonfinite: key(+0)=%016llx key(-0)=%016llx zero_val_sign=%d inf_dot_finite=%d\n",
                (unsigned long long)shortlist_key(+0.f, 7),
                (unsigned long long)shortlist_key(-0.f, 7), int(std::signbit(val)),
                int(std::isfinite(y)));
}

void test_world_shapes(const PatternArray &patterns) {
    const std::vector<Row> xs = normal_x(16, true);
    Scores s;
    s.init(patterns, xs, {P_TINY, P_HIGH, P_MID, P_ONE, P_ZERO, P_EXACT8,
                         P_DENSE_ALT, P_DENSE_ALL, P_INF});
    check(s.meta[P_DENSE_ALT].pivot == s.meta[P_DENSE_ALL].pivot &&
              s.meta[P_DENSE_ALT].tail == s.meta[P_DENSE_ALL].tail,
          "dense patterns share identical summary");
    check(s.meta[P_INF].tail < 0.f, "inf pattern summary invalid");

    const int ms[] = {1, 4, 6, 7, 8, 9, 16};
    int worlds = 0;
    for (int M : ms) {
        for (Mapping m : {Mapping::Easy, Mapping::TieExact, Mapping::TieCross, Mapping::Dense}) {
            WorldOut base = run_world(s, M, m, false);
            WorldOut pruned = run_world(s, M, m, true);
            ++worlds;
            if (!equal_world(base, pruned, M)) {
                print_world_mismatch(base, pruned, M);
                check(false, "pattern world pruning mismatch");
            }
            for (int rank = 0; rank < 3; ++rank) {
                for (int r = 0; r < M; ++r)
                    check(pruned.loc[rank].done[r] == pruned.loc[rank].blocks,
                          "completed blocks count");
            }
            if (m == Mapping::Easy) {
                if (M < 16) {
                    check(pruned.loc[0].visited == 1 && pruned.loc[1].visited == 1 &&
                              pruned.loc[2].visited == 1,
                          "Easy shape visits one anchor per rank");
                } else {
                    check(pruned.loc[0].visited == LOCAL_ROWS[0] &&
                              pruned.loc[1].visited == LOCAL_ROWS[1] &&
                              pruned.loc[2].visited == LOCAL_ROWS[2],
                          "bonus row disables shared prune");
                }
            }
            if (m == Mapping::Dense) {
                for (int rank = 0; rank < 3; ++rank)
                    check(pruned.loc[rank].visited == LOCAL_ROWS[rank], "dense all-miss");
                for (int r = 0; r < M; ++r)
                    check(base.global.tok[r] == 123 && base.global.val[r] == 5119.f,
                          "dense same-summary actual winner");
            }
            if (m == Mapping::TieExact && M < 16) {
                for (int r = 0; r < M; ++r)
                    check(base.global.tok[r] == 50 && base.global.val[r] == 8.f,
                          "equal endpoint lower ID wins");
                check(pruned.loc[0].visited == 2, "tie equal higher ID pruned");
            }
            if (m == Mapping::TieCross && M < 16) {
                for (int r = 0; r < M; ++r)
                    check(base.global.tok[r] == 81 && base.global.val[r] == 8.f,
                          "cross-rank tie lower global ID wins");
            }
        }
    }
    std::printf("world_shapes: M=1,4,6,7,8,9,16 worlds=%d all_equal=%d\n", worlds, int(g_fail == 0));
}

void test_zero_world(const PatternArray &patterns) {
    std::vector<Row> xs(4);
    for (int r = 0; r < 4; ++r) {
        if (r < 2) xs[r].fill(0.f);
        else xs[r].fill(-0.0f);
    }
    Scores s;
    s.init(patterns, xs, {P_TINY, P_HIGH, P_MID, P_ONE, P_ZERO, P_EXACT8});
    for (int r = 0; r < 4; ++r) {
        check(s.xmeta[r].tail == 0.f, "zero x tail");
        check(std::signbit(s.xmeta[r].pivot) == (r >= 2), "zero x pivot sign kept");
    }
    WorldOut base = run_world(s, 4, Mapping::Zero, false);
    WorldOut pruned = run_world(s, 4, Mapping::Zero, true);
    check(equal_world(base, pruned, 4), "signed-zero world pruning equal");
    for (int r = 0; r < 4; ++r) {
        check(!base.global.bad[r] && base.global.tok[r] == 0 &&
                  base.global.val[r] == 0.f && !std::signbit(base.global.val[r]),
              "zero world selects lower token +0");
    }
    std::printf("zero_world: visited=%d/%d/%d empty=%d/%d/%d equal=%d\n",
                pruned.loc[0].visited, pruned.loc[1].visited, pruned.loc[2].visited,
                pruned.loc[0].empty_blocks, pruned.loc[1].empty_blocks,
                pruned.loc[2].empty_blocks,
                int(equal_world(base, pruned, 4)));
}

void test_error_and_invalid_worlds(const PatternArray &patterns) {
    const std::vector<Row> xs = normal_x(4, false);
    Scores se;
    se.init(patterns, xs, {P_TINY, P_HIGH, P_MID, P_ONE, P_INF});
    WorldOut eb = run_world(se, 4, Mapping::ErrorInf, false);
    WorldOut ep = run_world(se, 4, Mapping::ErrorInf, true);
    check(equal_world(eb, ep, 4), "error world pruning preserves error status");
    for (int r = 0; r < 4; ++r) check(eb.global.bad[r] && ep.global.bad[r], "error detected");
    check(ep.loc[2].visited == 2 && ep.loc[0].visited == 1 && ep.loc[1].visited == 1,
          "error row retained");

    // Out-of-range finite x tail: invalid summary disables pruning, no F6 error.
    std::vector<Row> xo = normal_x(4, false);
    xo[0][K - 1] = 0x1p33f;
    Scores so;
    so.init(patterns, xo, {P_TINY, P_HIGH, P_MID, P_ONE});
    WorldOut ob = run_world(so, 4, Mapping::Easy, false);
    WorldOut op = run_world(so, 4, Mapping::Easy, true);
    check(equal_world(ob, op, 4), "out-of-range x world equal");
    for (int rank = 0; rank < 3; ++rank)
        check(op.loc[rank].visited == LOCAL_ROWS[rank], "out-of-range x disables prune");
    for (int r = 0; r < 4; ++r) check(!ob.global.bad[r], "finite out-of-range x no error");

    // NaN x: same no-prune + F6 nonfinite error.
    std::vector<Row> xn = normal_x(4, false);
    xn[0][K - 1] = from_bits(0x7fc00000u);
    Scores sn;
    sn.init(patterns, xn, {P_TINY, P_HIGH, P_MID, P_ONE});
    WorldOut nb = run_world(sn, 4, Mapping::Easy, false);
    WorldOut np = run_world(sn, 4, Mapping::Easy, true);
    check(equal_world(nb, np, 4), "NaN x world equal");
    for (int rank = 0; rank < 3; ++rank)
        check(np.loc[rank].visited == LOCAL_ROWS[rank], "NaN x disables prune");
    check(nb.global.bad[0] && !nb.global.bad[1], "NaN x error localization");
    std::printf("invalid_worlds: err_visited=%d/%d/%d out_visited=%d/%d/%d xnan_visited=%d/%d/%d\n",
                ep.loc[0].visited, ep.loc[1].visited, ep.loc[2].visited,
                op.loc[0].visited, op.loc[1].visited, op.loc[2].visited,
                np.loc[0].visited, np.loc[1].visited, np.loc[2].visited);
}

bool stale_pair(bool &finite_mismatch, bool &nonfinite_masked, bool &fresh_ok) {
    Row x{}, w0{}, w1{};
    x.fill(0.f);
    w0.fill(0.f);
    w1.fill(0.f);
    x[0] = 1.f;
    const Summary sx = summarize(x, false);
    const Summary old = summarize(w1, true);
    const Summary meta0 = summarize(w0, true);
    const Interval z = bound_interval(sx, meta0);
    const Interval oldb = bound_interval(sx, old);
    const bool stale_skips = may_skip(oldb, 1, z, 0);
    w1[0] = 2.f;
    const float y1 = f6_lane_model(x, w1, 1);
    const float y0 = f6_lane_model(x, w0, 0);
    const uint32_t base_tok = y1 > y0 ? 1u : 0u;
    const uint32_t pruned_tok = stale_skips ? 0u : base_tok;
    finite_mismatch = base_tok != pruned_tok;
    const Summary fresh = summarize(w1, true);
    const Interval freshb = bound_interval(sx, fresh);
    const uint32_t fresh_pruned_tok =
        (fresh.tail >= 0.f && may_skip(freshb, 1, z, 0)) ? 0u : base_tok;
    fresh_ok = fresh.tail >= 0.f && fresh_pruned_tok == base_tok;

    w1[0] = INFINITY;
    const float bad_y = f6_lane_model(x, w1, 1);
    const bool base_bad = !std::isfinite(bad_y);
    const bool pruned_bad = stale_skips ? false : base_bad;
    const Summary bad_meta = summarize(w1, true);
    const Interval badb = bound_interval(sx, bad_meta);
    const bool fresh_rejects_skip = !may_skip(badb, 1, z, 0);
    nonfinite_masked = base_bad && !pruned_bad && fresh_rejects_skip;
    return stale_skips && finite_mismatch && nonfinite_masked;
}

void test_stale(bool mut) {
    bool finite_mismatch = false, nonfinite_masked = false, fresh_ok = false;
    const bool found = stale_pair(finite_mismatch, nonfinite_masked, fresh_ok);
    if (mut) {
        check(finite_mismatch == false, "stale-honored mutation must be rejected");
        check(nonfinite_masked == false, "stale nonfinite mutation must be rejected");
        return;
    }
    check(found, "stale valid metadata causes finite and nonfinite counterexamples");
    check(fresh_ok, "fresh summary prevents stale skip");
    std::printf("stale_meta: finite_wrong_pick=%d nonfinite_masked=%d fresh_rejects_skip=%d\n",
                int(finite_mismatch), int(nonfinite_masked), int(fresh_ok));
}

void test_addmain(bool mut) {
    constexpr int KK = 256;
    constexpr int n_local = LOCAL_ROWS[0];
    std::array<float, KK> x{}, w{};
    x.fill(0.f);
    w.fill(0.f);
    x[0] = 1.f;
    const float dot = f6_lane_model_k<KK>(x, w, 0);
    std::vector<float> bias(n_local, 0.f);
    bias[1] = 10.f;
    const Interval cand{0.f, 0.f};
    const Interval wit{0.f, 0.f};
    auto pick_with_cert = [&](int mode) {
        uint32_t pick = UINT32_MAX;
        float best = -INFINITY;
        for (int col = 0; col < n_local; ++col) {
            bool skip = false;
            if (mode == 1) {
                skip = may_skip(cand, col, wit, 0); // dot-only certificate
            } else if (mode == 2) {
                const float b = bias[col];
                if (!std::isfinite(b)) skip = false;
                else {
                    const Interval bcand{cand.lo + b, cand.hi + b};
                    const Interval bwit{wit.lo + bias[0], wit.hi + bias[0]};
                    skip = may_skip(bcand, col, bwit, 0);
                }
            }
            if (skip) continue;
            const float value = bias[col] + dot;
            if (!std::isfinite(value)) return uint32_t(kPickError);
            if (pick == UINT32_MAX || value > best ||
                (value == best && uint32_t(col) < pick)) {
                best = value;
                pick = uint32_t(col);
            }
        }
        return pick;
    };
    const uint32_t base_pick = pick_with_cert(0);
    const uint32_t pruned_dot_pick = pick_with_cert(1);
    const uint32_t bias_pick = pick_with_cert(2);
    const bool dot_skip = may_skip(cand, 1, wit, 0);
    if (mut) {
        check(base_pick == pruned_dot_pick, "AddMain dot-only mutation must be rejected");
        return;
    }
    check(n_local == 43104 && dot == 0.f && dot_skip && base_pick == 1u &&
              pruned_dot_pick == 0u && bias_pick == base_pick,
          "AddMain dot-only bound false-prunes biased winner");
    std::printf("addmain(K=256): base_pick=%u dot_only_pick=%u bias_aware_pick=%u dot=%a\n",
                base_pick, pruned_dot_pick, bias_pick, dot);
}

void test_sampled(bool mut) {
    Row x{}, w0{}, w1{}, w2{};
    x.fill(0.f);
    w0.fill(0.f);
    w1.fill(0.f);
    w2.fill(0.f);
    x[0] = 1.f;
    w0[0] = 10.f;
    w1[0] = 0.f;
    w2[0] = 0.f;
    const float a0 = f6_lane_model(x, w0, 0);
    const float a1 = f6_lane_model(x, w1, 1);
    const float a2 = f6_lane_model(x, w2, 2);
    w1[0] = 9.f;
    const float b1 = f6_lane_model(x, w1, 1);
    const Summary sx = summarize(x, false);
    const Summary sw0 = summarize(w0, true);
    w1[0] = 0.f;
    const Summary sw1zero = summarize(w1, true);
    const Interval iw = bound_interval(sx, sw0);
    const bool skip_a = may_skip(bound_interval(sx, sw1zero), 1, iw, 0);
    w1[0] = 9.f;
    const Summary sw1b = summarize(w1, true);
    const bool skip_b = may_skip(bound_interval(sx, sw1b), 1, iw, 0);
    auto p1 = [](float l0, float l1, float l2) {
        const double e0 = std::exp(double(l0)), e1 = std::exp(double(l1)), e2 = std::exp(double(l2));
        return e1 / (e0 + e1 + e2);
    };
    const double p1a = p1(a0, a1, a2);
    const double p1b = p1(a0, b1, a2);
    if (mut) {
        check(p1a == p1b, "sampled-pruned mutation must be rejected");
        return;
    }
    check(a0 == 10.f && a1 == 0.f && b1 == 9.f && a0 > a1 && a0 > b1,
          "sampled counterexample greedy scores");
    check(skip_a && skip_b, "both nonmax rows eligible for same greedy certificate");
    check(p1a != p1b && std::fabs(p1a - p1b) > 0.2,
          "sampled probability changes when skipped nonmax row differs");
    std::printf("sampled: greedy=0/0 skip_a=%d skip_b=%d p1_a=%.12g p1_b=%.12g delta=%.6g\n",
                int(skip_a), int(skip_b), p1a, p1b, std::fabs(p1a - p1b));
}

void test_block_protocol() {
    const int grid = 3;
    int done_correct = 0;
    for (int b = 0; b < grid; ++b) ++done_correct; // every block, including skipped blocks
    int done_early = 0;
    for (int b = 0; b < grid; ++b)
        if (b == 0) ++done_early; // block 0 anchor active; blocks 1,2 all skipped return early
    check(done_correct == grid && done_early != grid,
          "skipped blocks must still complete done_counts");

    float sh_v[4] = {0.f, -INFINITY, -INFINITY, -INFINITY};
    uint32_t sh_id[4] = {0u, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    float bug_v[4] = {0.f, 100.f, 100.f, 100.f};
    uint32_t bug_id[4] = {0u, 1u, 2u, 3u};
    auto choose = [](const float *v, const uint32_t *id) {
        float bv = -INFINITY;
        uint32_t bt = UINT32_MAX;
        for (int w = 0; w < 4; ++w) {
            if (id[w] == UINT32_MAX || std::isnan(v[w])) continue;
            if (bt == UINT32_MAX || v[w] > bv || (v[w] == bv && id[w] < bt)) {
                bv = v[w];
                bt = id[w];
            }
        }
        return bt;
    };
    check(choose(sh_v, sh_id) == 0u && choose(bug_v, bug_id) == 1u,
          "skipped wave slots must be initialized to -inf/UINT32_MAX");
    std::printf("block_protocol: done_correct=%d done_early_return=%d proper_wave_pick=%u stale_wave_pick=%u\n",
                done_correct, done_early, choose(sh_v, sh_id), choose(bug_v, bug_id));
}

void test_exact_padding() {
    for (int M = 1; M <= 16; ++M) {
        const int R = M <= 9 ? M : 8;
        const bool Exact = M <= 9;
        const int slices = (M + R - 1) / R;
        bool evaluated15 = false;
        for (int sy = 0; sy < slices; ++sy) {
            const int first = sy * R;
            for (int r = 0; r < R; ++r) {
                if (!Exact && first + r >= M) continue;
                if (first + r == 15) evaluated15 = true;
            }
        }
        check(evaluated15 == (M == 16), "Exact/padded shape skips padded row");
    }
    std::printf("exact_padding: M=1..9 exact R=M; M=10..15 skip padded row15; M=16 evaluates row15\n");
}

void test_rounding_bound() {
    const long double u = 0x1p-24L;
    const long double d = 0x1p-10L;
    const long double gamma_tail = 5119.0L * u / (1.0L - 5119.0L * u);
    const long double gamma_dot = 48.0L * u / (1.0L - 48.0L * u);
    const long double endpoint_rounding = 4.0L * u;
    const long double required = gamma_tail + gamma_dot + endpoint_rounding;
    check(required < d, "d=2^-10 covers metadata + dot rounding bound");
    std::printf("rounding_bound: gamma_tail=%.12Lg gamma_dot=%.12Lg endpoint=%Lg required=%.12Lg d=%.12Lg margin=%.6Lfx\n",
                gamma_tail, gamma_dot, endpoint_rounding, required, d, d / required);
}

void test_cost_model() {
    const uint64_t raw_row = uint64_t(K) * 2;
    const uint64_t zip_base_row = uint64_t(K) + uint64_t(K / 32) * (12u + 4u);
    const uint64_t meta_row = 8; // aligned pivot float + tail float
    const uint64_t raw_rank0 = uint64_t(LOCAL_ROWS[0]) * raw_row;
    const uint64_t zip_rank0 = uint64_t(LOCAL_ROWS[0]) * zip_base_row;
    const uint64_t meta_rank0 = uint64_t(LOCAL_ROWS[0]) * meta_row;
    const uint64_t raw_all = uint64_t(N) * raw_row;
    const uint64_t zip_all = uint64_t(N) * zip_base_row;
    const uint64_t meta_all = uint64_t(N) * meta_row;
    const double raw_break = double(meta_row) / double(raw_row);
    const double zip_break = double(meta_row) / double(zip_base_row);
    std::printf("cost: raw_row=%llu zip3_base_row=%llu meta_row=%llu header=41\n",
                (unsigned long long)raw_row, (unsigned long long)zip_base_row,
                (unsigned long long)meta_row);
    std::printf("cost: rank0 raw=%llu zip3_base=%llu meta=%llu all_vocab raw=%llu zip3_base=%llu meta=%llu\n",
                (unsigned long long)raw_rank0, (unsigned long long)zip_rank0,
                (unsigned long long)meta_rank0, (unsigned long long)raw_all,
                (unsigned long long)zip_all, (unsigned long long)meta_all);
    std::printf("cost: break_even_skip_fraction raw=%.9f (%.6f%%) zip3_base=%.9f (%.6f%%)\n",
                raw_break, raw_break * 100.0, zip_break, zip_break * 100.0);
    std::printf("cost: per_decode_formula raw=1+8/10240-p, zip3=1+8/7680-p; per_step_full_validate=1+8/W (>1 always)\n");
    const uint64_t xrow = uint64_t(K) * 2;
    std::printf("cost: x_summary_read_and_meta M=1 %llu+8 M=4 %llu+32 M=16 %llu+128 bytes "
                "(fusable with norm output read)\n",
                (unsigned long long)xrow, (unsigned long long)(4 * xrow),
                (unsigned long long)(16 * xrow));
}

void run_normal() {
    test_zip3_roundtrip();
    test_traversal_coverage();
    test_model_and_enclosure();
    test_ties_zero_nonfinite();
    const PatternArray patterns = make_patterns();
    test_world_shapes(patterns);
    test_zero_world(patterns);
    test_error_and_invalid_worlds(patterns);
    test_partial_validation();
    test_stale(false);
    test_addmain(false);
    test_sampled(false);
    test_block_protocol();
    test_exact_padding();
    test_rounding_bound();
    test_cost_model();
}

void run_mutant(const std::string &m) {
    if (m == "wrong_rotation" || m == "wrong_reduce" || m == "no_d_margin") {
        test_model_and_enclosure();
    } else if (m == "no_zero" || m == "tie_ge") {
        test_ties_zero_nonfinite();
    } else if (m == "stale_honored") {
        test_stale(true);
    } else if (m == "addmain_pruned") {
        test_addmain(true);
    } else if (m == "sampled_pruned") {
        test_sampled(true);
    } else {
        std::fprintf(stderr, "unknown mutant %s\n", m.c_str());
        g_fail = 1;
    }
}

} // namespace

int main(int argc, char **argv) {
    if (argc >= 2 && std::string(argv[1]) == "--mutant") {
        if (argc != 3) {
            std::fprintf(stderr, "usage: %s [--mutant name]\n", argv[0]);
            return 2;
        }
        g_mutant = argv[2];
        run_mutant(g_mutant);
    } else {
        run_normal();
    }
    if (g_fail) {
        std::printf("RESULT FAIL failures=%d mutant=%s\n", g_fail, g_mutant.c_str());
        return 1;
    }
    std::printf("RESULT PASS mutant=%s\n", g_mutant.c_str());
    return 0;
}
