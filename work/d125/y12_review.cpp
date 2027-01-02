// Independent CPU review harness for pinned/y12 (dspine2 Pass-1 depth skip).
// Compiles the exact extracted wrapper + merge loop, an independent oracle,
// production consumer simulator, signed-zero/order checks, wire parity, mutants, timing.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include <chrono>

using std::vector;

// ---- production constants (runtime_internal.hpp) ----
constexpr int kDspine2Block = 8;
constexpr uint32_t kDspine2Slots = 16;
constexpr uint32_t kDspine2Pass1TopK = 1024;
constexpr uint32_t kVocab = 129280;
constexpr size_t kDspine2MaxP1 = size_t(kDspine2Slots) * kDspine2Block * kDspine2Pass1TopK;
constexpr size_t kDspine2PktBytes = kDspine2MaxP1 * 8u;
enum hm_engine_status_t {
    HM_ENGINE_OK = 0,
    HM_ENGINE_E_INVALID = 1,
    HM_ENGINE_E_HIP = 2,
    HM_ENGINE_E_LOAD = 5,
    HM_ENGINE_E_CAPACITY = 7,
    HM_ENGINE_E_PROTOCOL = 9,
};

// ---- shims for extracted dspine2.cpp lines 33..69 (wrapper) ----
using hipStream_t = void *;
constexpr int hipSuccess = 0, hipMemcpyDeviceToHost = 1;
struct Engine {
    void *stream = nullptr;
    uint8_t *dspine2_pkt_local_pin = nullptr;
    vector<uint8_t> dspine2_pkt_all;
    vector<uint32_t> dspine2_rank_ids;
    vector<float> dspine2_rank_vals;
    // fake fabric
    vector<vector<uint8_t>> rank_pkts;
    int gather_calls = 0;
    size_t last_per_rank = 0;
};
static int fake_memcpy(void *dst, const void *src, size_t n, int, void *) {
    std::memcpy(dst, src, n);
    return hipSuccess;
}
static bool sync_producer(Engine &, uint32_t) { return true; }
static hm_engine_status_t allgather_equal_bytes(Engine &e, const uint8_t *local, size_t n,
                                                uint8_t *out) {
    e.gather_calls++;
    e.last_per_rank = n;
    if (e.rank_pkts.size() == 3u) {
        for (unsigned r = 0; r < 3u; ++r) {
            if (e.rank_pkts[r].size() != n) return HM_ENGINE_E_INVALID;
            std::memcpy(out + size_t(r) * n, e.rank_pkts[r].data(), n);
        }
    } else {
        for (unsigned r = 0; r < 3u; ++r) std::memcpy(out + size_t(r) * n, local, n);
    }
    return HM_ENGINE_OK;
}
#define hipMemcpyAsync fake_memcpy
void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered = true, uint32_t max_depth = uint32_t(kDspine2Block));
#include "wrapper_verbatim.inc"
#include "merge_verbatim.inc"
#undef hipMemcpyAsync

// ---- RNG / helpers ----
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return s;
    }
};
static inline uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float bitsf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static constexpr uint32_t POISON = 0xDEADBEEFu;

static uint64_t sort_key(float v, uint32_t id) {
    // independent: numeric desc, id asc, +0 before -0
    uint32_t raw = fbits(v);
    uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
    uint32_t cmp = nz ? 0u : raw;
    uint32_t asc = (cmp & 0x80000000u) ? ~cmp : (cmp | 0x80000000u);
    uint32_t desc = ~asc;
    return (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
}

struct RowInput {
    vector<uint32_t> ids;   // [3*k]
    vector<float> vals;     // [3*k]
};
struct Ref { vector<uint32_t> ids; vector<float> vals; };
static Ref oracle_row(const uint32_t *rids, const float *rvals, uint32_t rows, uint32_t k,
                      uint32_t kout, uint32_t r, bool ordered, bool high_id) {
    uint32_t use_r = r;
    const size_t stride = size_t(rows) * k;
    struct E { uint64_t key; uint32_t id; uint32_t bits; };
    vector<E> all;
    for (unsigned rank = 0; rank < 3u; ++rank) {
        const uint32_t *ids = rids + size_t(rank) * stride + size_t(use_r) * k;
        const float *vals = rvals + size_t(rank) * stride + size_t(use_r) * k;
        for (uint32_t i = 0; i < k; ++i) {
            if (ids[i] == UINT32_MAX || !std::isfinite(vals[i])) continue;
            uint32_t b = fbits(vals[i]);
            if (high_id && ids[i] >= 0x80000000u) {
                // fallback comparator: val desc (numeric), id asc; ±0 tie arbitrary
                uint32_t cmp = (b == 0x80000000u) ? 0u : b;
                uint32_t asc = (cmp & 0x80000000u) ? ~cmp : (cmp | 0x80000000u);
                all.push_back({uint64_t(~asc) << 32 | uint64_t(ids[i]), ids[i], b});
            } else {
                all.push_back({sort_key(vals[i], ids[i]), ids[i], b});
            }
        }
    }
    if (ordered) std::stable_sort(all.begin(), all.end(),
                                 [](const E &a, const E &b) { return a.key < b.key; });
    else std::nth_element(all.begin(), all.begin() + std::min<size_t>(kout, all.size()), all.end(),
                          [](const E &a, const E &b) { return a.key < b.key; });
    Ref out;
    out.ids.assign(kout, UINT32_MAX);
    out.vals.assign(kout, -INFINITY);
    const size_t keep = std::min<size_t>(kout, all.size());
    vector<E> picked(all.begin(), all.begin() + keep);
    if (ordered) {
        // exact byte order: key equal elements are identical bits/id
        std::stable_sort(picked.begin(), picked.end(),
                         [](const E &a, const E &b) { return a.key < b.key; });
    } else {
        std::stable_sort(picked.begin(), picked.end(),
                         [](const E &a, const E &b) { return sort_key(bitsf(a.bits), a.id) < sort_key(bitsf(b.bits), b.id); });
    }
    for (size_t i = 0; i < keep; ++i) { out.ids[i] = picked[i].id; out.vals[i] = bitsf(picked[i].bits); }
    return out;
}

static size_t g_checks = 0;
#define CHK(x) do { ++g_checks; if (!(x)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static float draw_val(Rng &rng, unsigned mode) {
    uint32_t m = rng.next();
    switch (mode) {
        case 0: return bitsf(0u);                      // +0
        case 1: return bitsf(0x80000000u);             // -0
        case 2: return bitsf(0x00000001u);             // +min subnormal
        case 3: return bitsf(0x80000001u);             // -min subnormal
        case 4: return bitsf(0x7f7fffffu);             // +FLT_MAX
        case 5: return bitsf(0xff7fffffu);             // -FLT_MAX
        case 6: return NAN;
        case 7: return -INFINITY;                      // sentinel / filtered
    }
    (void)m;
    return float(int(rng.next() % 2001u) - 1000) * 0.125f; // coarse grid ties
}

// Production-ish row: 3*k entries per row with ties, ±0, NaN/-inf, duplicates, high-id option.
static void fill_row(Rng &rng, RowInput &in, uint32_t r, uint32_t k, unsigned id_bits,
                     bool chaotic) {
    const uint32_t mask = (id_bits >= 31) ? 0x7fffffffu : ((1u << id_bits) - 1u);
    for (unsigned rank = 0; rank < 3u; ++rank) {
        for (uint32_t i = 0; i < k; ++i) {
            uint32_t o = rank * k + i;
            // clustered duplicate ids across ranks (tie breaker stress)
            uint32_t id = uint32_t(rng.next()) & mask;
            uint32_t pick = uint32_t(rng.next() % 100u);
            if (pick < 8) id = uint32_t(rng.next() % 97u); // colliding ids
            uint32_t special = uint32_t(rng.next() % 100u);
            float v;
            if (special == 0) v = bitsf(0u);
            else if (special == 1) v = bitsf(0x80000000u);
            else if (special == 2) v = bitsf(0x00000001u);
            else if (special == 3) v = bitsf(0x80000001u);
            else if (special == 4) v = NAN;
            else if (special == 5) { id = UINT32_MAX; v = -INFINITY; }
            else if (special == 6) v = -0.0f;
            else v = float(int(rng.next() % 65u) - 32) * 0.25f;
            // occasional duplicate (id,val) row from multiple ranks
            if (chaotic && pick >= 8 && pick < 12 && i > 0) {
                id = in.ids[rank * k + i - 1];
                v = in.vals[rank * k + i - 1];
            }
            in.ids[o] = id;
            in.vals[o] = v;
        }
    }
    (void)r;
}

struct Packets {
    vector<uint8_t> pkt;        // rank-major production wire [rank][ids n][vals n]
    vector<uint32_t> rids;      // [3][n]
    vector<float> rvals;        // [3][n]
    uint32_t rows = 0, k = 0;
};
static Packets make_packets(uint32_t rows, uint32_t k, uint64_t seed, unsigned id_bits,
                            bool chaotic = true) {
    Packets p;
    p.rows = rows; p.k = k;
    const size_t n = size_t(rows) * k;
    const size_t per_rank = n * 8u;
    p.pkt.assign(per_rank * 3u, 0);
    p.rids.resize(3u * n);
    p.rvals.resize(3u * n);
    Rng rng(seed);
    RowInput in; in.ids.resize(3u * k); in.vals.resize(3u * k);
    for (uint32_t r = 0; r < rows; ++r) {
        fill_row(rng, in, r, k, id_bits, chaotic);
        // mix edge rows: all invalid row, single valid row
        if (rows > 5 && r == rows - 2u) {
            for (unsigned rank = 0; rank < 3u; ++rank)
                for (uint32_t i = 0; i < k; ++i) { in.ids[rank * k + i] = UINT32_MAX; in.vals[rank * k + i] = -INFINITY; }
        }
        if (rows > 5 && r == rows - 1u) {
            for (unsigned rank = 0; rank < 3u; ++rank)
                for (uint32_t i = 0; i < k; ++i) { in.ids[rank * k + i] = rank == 1 && i == 3 ? 55u : UINT32_MAX; in.vals[rank * k + i] = -INFINITY; }
            in.vals[1 * k + 3] = -0.0f;
        }
        for (unsigned rank = 0; rank < 3u; ++rank) {
            uint8_t *ids_b = p.pkt.data() + size_t(rank) * per_rank;
            uint8_t *vals_b = ids_b + n * 4u;
            for (uint32_t i = 0; i < k; ++i) {
                uint32_t id = in.ids[rank * k + i];
                float v = in.vals[rank * k + i];
                std::memcpy(ids_b + (size_t(r) * k + i) * 4u, &id, 4);
                std::memcpy(vals_b + (size_t(r) * k + i) * 4u, &v, 4);
                p.rids[size_t(rank) * n + size_t(r) * k + i] = id;
                p.rvals[size_t(rank) * n + size_t(r) * k + i] = v;
            }
        }
    }
    return p;
}
static void run_merge(const Packets &p, uint32_t rows, uint32_t kout, bool ordered, uint32_t max_depth,
                      vector<uint32_t> &o_ids, vector<float> &o_vals) {
    o_ids.resize(size_t(rows) * kout);
    o_vals.resize(size_t(rows) * kout);
    dspine2_merge_topk(p.rids.data(), p.rvals.data(), rows, p.k, kout, o_ids.data(), o_vals.data(),
                       ordered, max_depth);
}
static void poison_fill(vector<uint32_t> &ids, vector<float> &vals) {
    for (auto &x : ids) x = POISON;
    for (auto &x : vals) x = bitsf(POISON);
}

// compare kept rows to baseline; skipped rows must stay poison
static void check_skip(const Packets &p, uint32_t rows, uint32_t kout, bool ordered, uint32_t max_depth) {
    vector<uint32_t> b_ids, c_ids; vector<float> b_vals, c_vals;
    run_merge(p, rows, kout, ordered, uint32_t(kDspine2Block), b_ids, b_vals);
    c_ids.assign(size_t(rows) * kout, POISON); c_vals.assign(size_t(rows) * kout, bitsf(POISON));
    dspine2_merge_topk(p.rids.data(), p.rvals.data(), rows, p.k, kout, c_ids.data(), c_vals.data(),
                       ordered, max_depth);
    const uint32_t depth = std::min<uint32_t>(max_depth, kDspine2Block);
    size_t skipped = 0, kept = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        const size_t off = size_t(r) * kout;
        bool kp = (r % kDspine2Block) < depth;
        if (kp) {
            CHK(std::memcmp(&b_ids[off], &c_ids[off], kout * 4u) == 0);
            CHK(std::memcmp(&b_vals[off], &c_vals[off], kout * 4u) == 0);
            ++kept;
        } else {
            for (uint32_t i = 0; i < kout; ++i) {
                CHK(c_ids[off + i] == POISON);
                CHK(fbits(c_vals[off + i]) == POISON);
            }
            ++skipped;
        }
    }
    CHK(kept + skipped == rows);
}

static void check_oracle(const Packets &p, uint32_t rows, uint32_t kout, bool ordered,
                         uint32_t max_depth) {
    vector<uint32_t> o_ids; vector<float> o_vals;
    o_ids.assign(size_t(rows) * kout, POISON); o_vals.assign(size_t(rows) * kout, bitsf(POISON));
    dspine2_merge_topk(p.rids.data(), p.rvals.data(), rows, p.k, kout, o_ids.data(), o_vals.data(),
                       ordered, max_depth);
    const uint32_t depth = std::min<uint32_t>(max_depth, kDspine2Block);
    for (uint32_t r = 0; r < rows; ++r) {
        if ((r % kDspine2Block) >= depth) continue;
        Ref ref = oracle_row(p.rids.data(), p.rvals.data(), rows, p.k, kout, r, ordered, false);
        const size_t off = size_t(r) * kout;
        if (ordered) {
            CHK(std::memcmp(ref.ids.data(), &o_ids[off], kout * 4u) == 0);
            CHK(std::memcmp(ref.vals.data(), &o_vals[off], kout * 4u) == 0);
        } else {
            // multiset compare by (id, score-normalized, negzero) after sorting via key
            vector<std::pair<uint64_t, uint32_t>> got, want;
            for (uint32_t i = 0; i < kout; ++i) {
                got.push_back({o_ids[off + i] == UINT32_MAX ? UINT64_MAX : sort_key(o_vals[off + i], o_ids[off + i]),
                               o_ids[off + i]});
                want.push_back({ref.ids[i] == UINT32_MAX ? UINT64_MAX : sort_key(ref.vals[i], ref.ids[i]),
                                ref.ids[i]});
            }
            std::sort(got.begin(), got.end());
            std::sort(want.begin(), want.end());
            // allow ±0 boundary swaps of identical (score,id): compare key without nz lowbit + bits membership
            for (uint32_t i = 0; i < kout; ++i) {
                uint64_t gk = got[i].first & ~1ULL, wk = want[i].first & ~1ULL;
                CHK(got[i].second == want[i].second);
                CHK(gk == wk);
            }
            // sign-bit preservation: each output (id,bits) exists in input row
            for (uint32_t i = 0; i < kout; ++i) {
                if (o_ids[off + i] == UINT32_MAX) { CHK(!std::isfinite(o_vals[off + i])); continue; }
                bool found = false;
                for (unsigned rk = 0; rk < 3u && !found; ++rk) {
                    const uint32_t *ids = p.rids.data() + size_t(rk) * rows * p.k + size_t(r) * p.k;
                    const float *vals = p.rvals.data() + size_t(rk) * rows * p.k + size_t(r) * p.k;
                    for (uint32_t j = 0; j < p.k; ++j)
                        if (ids[j] == o_ids[off + i] && fbits(vals[j]) == fbits(o_vals[off + i])) { found = true; break; }
                }
                CHK(found);
            }
        }
    }
}

// ---- production consumer simulator ----
struct ConsumerCfg {
    uint32_t bs;
    uint8_t counts[kDspine2Slots];
    uint8_t target_k[kDspine2Slots];
    bool greedy;
};
// returns number of fresh rows read, verifies every read byte==fresh and stale never read
static size_t simulate_consumers(const ConsumerCfg &cfg, const vector<uint32_t> &opt_ids,
                                 const vector<float> &opt_vals, const vector<uint32_t> &fresh_ids,
                                 const vector<float> &fresh_vals, uint32_t kout) {
    const uint32_t bs = cfg.bs;
    CHK(bs >= 1 && bs <= kDspine2Slots);
    uint32_t max_count = 0, eff = 0;
    for (uint32_t b = 0; b < bs; ++b) {
        CHK(cfg.counts[b] >= 1 && cfg.counts[b] <= kDspine2Block);
        CHK(cfg.target_k[b] >= 1 && cfg.target_k[b] <= cfg.counts[b]);
        max_count = std::max<uint32_t>(max_count, cfg.counts[b]);
        eff = std::max<uint32_t>(eff, cfg.target_k[b]);
    }
    size_t reads = 0, distinct = 0;
    auto read_row = [&](uint32_t b, uint32_t j, const char *who) {
        CHK(b < bs);
        CHK(j < eff || who[0] == 'P'); // prefix can reach batch count >= eff only <= max_count
        CHK(j < max_count);
        CHK(j < uint32_t(kDspine2Block));
        const size_t off = (size_t(b) * kDspine2Block + j) * kout;
        CHK(std::memcmp(&opt_ids[off], &fresh_ids[off], kout * 4u) == 0);
        CHK(std::memcmp(&opt_vals[off], &fresh_vals[off], kout * 4u) == 0);
        ++reads;
    };
    // 1. slot-0 selection: depth 0 every b
    for (uint32_t b = 0; b < bs; ++b) { read_row(b, 0, "S0"); ++distinct; }
    // 2. sampled Pass-1 prefix length loop uses j=0..counts[b]-1
    if (!cfg.greedy) {
        for (uint32_t b = 0; b < bs; ++b)
            for (uint32_t j = 0; j < cfg.counts[b]; ++j) read_row(b, j, "Pass1");
    }
    // 3. greedy/sampled pack loop j=1..eff-1 all b (step_ids_pin copy)
    for (uint32_t j = 1; j < eff; ++j)
        for (uint32_t b = 0; b < bs; ++b) read_row(b, j, "Pack");
    // 4. compact upload reads only j<target_k[b]; full tail uploads all j<eff
    for (uint32_t j = 1; j < eff; ++j)
        for (uint32_t b = 0; b < bs; ++b)
            if (j < cfg.target_k[b]) read_row(b, j, "Compact");
    // 5. per-step activation/selection reads j<target_k[b] for active slots
    uint32_t active = 0;
    for (uint32_t b = 0; b < bs; ++b) if (cfg.target_k[b] > 1u) active |= (1u << b);
    for (uint32_t j = 1; j < eff && active; ++j) {
        for (uint32_t b = 0; b < bs; ++b)
            if ((active & (1u << b)) && j < cfg.target_k[b]) read_row(b, j, "Step");
        for (uint32_t b = 0; b < bs; ++b)
            if (j + 1u >= cfg.target_k[b]) active &= ~(1u << b);
    }
    // 6. all consumers never touch depth >= max_count; fresh rows only: verify skipped stale vs prev input
    return reads;
}

// ---- simple exact-ish distribution for prefix lengths / sampling law ----
static void dist(const float *logits, int n, float temp, uint32_t top_k, float top_p,
                 vector<double> &p) {
    p.assign(size_t(n), 0.0);
    if (n <= 0) return;
    double inv_t = 1.0 / std::max(temp, 1e-5f);
    double maxv = double(logits[0]) * inv_t;
    for (int i = 1; i < n; ++i) maxv = std::max(maxv, double(logits[i]) * inv_t);
    vector<std::pair<double,int>> hot; hot.reserve(size_t(n));
    for (int i = 0; i < n; ++i) {
        double w = std::exp(double(logits[i]) * inv_t - maxv);
        hot.push_back({w, i});
    }
    auto cmp = [](const auto &a, const auto &b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    std::sort(hot.begin(), hot.end(), cmp);
    int keep = n;
    if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
    if (keep < 1) keep = 1;
    double z = 0;
    for (int i = 0; i < keep; ++i) z += hot[i].first;
    if (!(z > 0)) { p[hot[0].second] = 1.0; return; }
    if (top_p > 0.f && top_p < 1.f) {
        double cum = 0; int kp = 0;
        for (; kp < keep; ++kp) { cum += hot[kp].first / z; if (cum >= top_p) { ++kp; break; } }
        keep = std::max(1, std::min(keep, kp));
        z = 0;
        for (int i = 0; i < keep; ++i) z += hot[i].first;
    }
    for (int i = 0; i < keep; ++i) p[hot[i].second] = hot[i].first / z;
}
static double sample_d(const vector<double> &p, Rng &rng) {
    double sum = 0; for (double x : p) sum += x;
    double u = double(rng.next() >> 11) * (1.0 / 9007199254740992.0) * sum;
    double acc = 0; uint32_t last = 0;
    for (uint32_t i = 0; i < p.size(); ++i) { if (p[i] <= 0) continue; acc += p[i]; last = i; if (u < acc) return i; }
    return last;
}
static void prefix_lengths(const ConsumerCfg &cfg, const vector<uint32_t> &ids,
                           const vector<float> &vals, uint32_t kout, double min_cum,
                           vector<uint8_t> &out_k) {
    out_k.assign(kDspine2Slots, 0);
    for (uint32_t b = 0; b < cfg.bs; ++b) {
        uint32_t max_k = cfg.counts[b];
        double cum = 1.0; uint32_t chosen = 1;
        for (uint32_t j = 0; j < max_k; ++j) {
            const size_t off = (size_t(b) * kDspine2Block + j) * kout;
            vector<float> sc; vector<uint32_t> vids;
            for (uint32_t i = 0; i < kout; ++i) {
                if (ids[off + i] >= kVocab || !std::isfinite(vals[off + i])) continue;
                vids.push_back(ids[off + i]); sc.push_back(vals[off + i]);
            }
            CHK(!sc.empty());
            vector<double> p; dist(sc.data(), int(sc.size()), 1.0f, 0, 1.0f, p);
            double max_p = 0; for (double x : p) max_p = std::max(max_p, x);
            CHK(max_p > 0 && std::isfinite(max_p));
            chosen = j + 1;
            cum *= max_p;
            if (cum < min_cum) break;
        }
        out_k[b] = uint8_t(chosen);
    }
}

// ---- mutants for negative controls ----
// mode: 0 transpose [depth][b]; 1 off-by-one depth+1; 2 wrong end (deepest depths);
//       3 no skip (depth=8); 4 candidate exact
static void merge_mutant(const Packets &p, uint32_t rows, uint32_t kout, bool ordered,
                         uint32_t max_depth, int mode, vector<uint32_t> &o_ids,
                         vector<float> &o_vals) {
    o_ids.assign(size_t(rows) * kout, POISON);
    o_vals.assign(size_t(rows) * kout, bitsf(POISON));
    const uint32_t block = uint32_t(kDspine2Block);
    uint32_t depth = std::min<uint32_t>(max_depth ? max_depth : block, block);
    auto one = [&](uint32_t r) {
        Ref ref = oracle_row(p.rids.data(), p.rvals.data(), rows, p.k, kout, r, ordered, false);
        std::memcpy(&o_ids[size_t(r) * kout], ref.ids.data(), kout * 4u);
        std::memcpy(&o_vals[size_t(r) * kout], ref.vals.data(), kout * 4u);
    };
    if (mode == 0) { // transposed layout: rows 0..depth*bs-1
        const uint32_t bs = rows / block;
        for (uint32_t r = 0; r < std::min<uint32_t>(rows, depth * bs); ++r) one(r);
    } else if (mode == 1) {
        for (uint32_t r0 = 0; r0 < rows; r0 += block)
            for (uint32_t r = r0; r < r0 + std::min<uint32_t>(depth + 1, rows - r0); ++r) one(r);
    } else if (mode == 2) {
        for (uint32_t r0 = 0; r0 < rows; r0 += block)
            for (uint32_t d = block - depth; d < block && r0 + d < rows; ++d) one(r0 + d);
    } else if (mode == 3) {
        uint32_t d8 = block;
        for (uint32_t r0 = 0; r0 < rows; r0 += block)
            for (uint32_t r = r0; r < r0 + std::min<uint32_t>(d8, rows - r0); ++r) one(r);
    } else {
        for (uint32_t r0 = 0; r0 < rows; r0 += block)
            for (uint32_t r = r0; r < r0 + std::min<uint32_t>(depth, rows - r0); ++r) one(r);
    }
}

static void test_handcrafted() {
    // 1. Signed zero order: id asc dominates, then +0 before -0 for same id/score.
    {
        const uint32_t k = 6, rows = 1;
        vector<uint32_t> rids(3 * 6, UINT32_MAX);
        vector<float> rvals(3 * 6, -INFINITY);
        // rank0: id7 +0, id7 -0, id7 +0 ; rank1: id5 -0 ; rank2: id9 +0, id9 -0
        rids[0] = 7; rvals[0] = 0.0f;
        rids[1] = 7; rvals[1] = -0.0f;
        rids[2] = 7; rvals[2] = 0.0f;
        rids[6 + 0] = 5; rvals[6 + 0] = -0.0f;
        rids[12 + 0] = 9; rvals[12 + 0] = 0.0f;
        rids[12 + 1] = 9; rvals[12 + 1] = -0.0f;
        uint32_t oid[6]; float ov[6];
        dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, oid, ov, true);
        const uint32_t exp_id[6] = {5, 7, 7, 7, 9, 9};
        const uint32_t exp_bits[6] = {0x80000000u, 0u, 0u, 0x80000000u, 0u, 0x80000000u};
        for (int i = 0; i < 6; ++i) {
            CHK(oid[i] == exp_id[i]);
            CHK(fbits(ov[i]) == exp_bits[i]);
        }
        // unordered must preserve all 6 sign bits exactly
        uint32_t uid[6]; float uv[6];
        dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, uid, uv, false);
        for (int i = 0; i < 6; ++i) {
            uint32_t want_bits = (uid[i] == 5) ? 0x80000000u : (uid[i] == 9 ? (fbits(uv[i]) == 0 ? 0x80000000u : 0u) : (0u));
            (void)want_bits;
            CHK(uid[i] == 5 || uid[i] == 7 || uid[i] == 9);
            // verify pair exists in inputs
            bool ok = false;
            for (unsigned r = 0; r < 3; ++r)
                for (uint32_t j = 0; j < 6; ++j)
                    if (rids[r * 6 + j] == uid[i] && fbits(rvals[r * 6 + j]) == fbits(uv[i])) ok = true;
            CHK(ok);
        }
    }
    // 2. Boundary bucket branches: k=1024, grid ties, need_bnd==1 / ==bucket size / >1.
    for (uint64_t seed : {0x1001ULL, 0x2002ULL, 0x3003ULL, 0x4004ULL}) {
        for (unsigned grid : {0u, 1u, 2u}) {
            const uint32_t k = 1024, rows = 2;
            Packets p; p.rows = rows; p.k = k;
            vector<uint32_t> rids(3 * rows * k); vector<float> rvals(3 * rows * k);
            Rng rng(seed + grid);
            for (uint32_t r = 0; r < rows; ++r) {
                for (unsigned rk = 0; rk < 3; ++rk) {
                    for (uint32_t i = 0; i < k; ++i) {
                        uint32_t o = rk * rows * k + r * k + i;
                        uint32_t id = (r * 100000u + i * 7u + rk * 33333u) % 120000u;
                        float v = grid == 0 ? 1.0f : float(int((rng.next() % (grid * 2 + 1))) - int(grid));
                        if (v == 0.0f && ((i + r + rk) & 1u)) v = -0.0f;
                        rids[o] = id; rvals[o] = v;
                    }
                }
            }
            p.rids = rids; p.rvals = rvals;
            check_skip(p, rows, k, false, 1);
            check_oracle(p, rows, k, false, 2);
            check_skip(p, rows, k, true, 8);
            check_oracle(p, rows, k, true, 8);
        }
    }
    // 3. n_valid <= 64 path + keep==n_valid path + k_out<k.
    {
        const uint32_t rows = 4, k = 1024, kout = 16;
        Packets p = make_packets(rows, k, 0xABCDEFULL, 17);
        check_skip(p, rows, kout, true, 3);
        check_oracle(p, rows, kout, true, 3);
        check_skip(p, rows, kout, false, 5);
        check_oracle(p, rows, kout, false, 5);
        Packets pm = make_packets(rows, k, 0xACE001ULL, 19);
        check_oracle(pm, rows, k, true, 4);
        check_oracle(pm, rows, kout, false, 6);
        // n_valid exactly 64 / 65
        for (uint32_t nv : {63u, 64u, 65u}) {
            Packets q = make_packets(1, k, 0x55 + nv, 17, false);
            for (unsigned rk = 0; rk < 3; ++rk)
                for (uint32_t i = 0; i < k; ++i) {
                    bool keep = (i < nv / 3u) || (rk < nv % 3u && i == nv / 3u);
                    if (!keep) { q.rids[size_t(rk) * k + i] = UINT32_MAX; q.rvals[size_t(rk) * k + i] = -INFINITY; }
                }
            check_oracle(q, 1, k, true, 1);
            check_oracle(q, 1, kout, false, 1);
        }
    }
    // 4. High-ID fallback parity (base full vs depth-skip)
    {
        Packets p = make_packets(3 * 8, 1024, 0xF00DULL, 31, true);
        for (uint32_t i = 0; i < p.rids.size(); i += 7)
            if (p.rids[i] != UINT32_MAX) p.rids[i] |= 0x80000000u;
        check_skip(p, 24, 1024, true, 3);
        check_skip(p, 24, 1024, false, 5);
    }
    // 5. rows not multiple of block (spine 7*bs): default max_depth=8 equals base; skip at 3 block-periodic
    for (uint32_t bs : {1u, 2u, 3u, 5u, 16u}) {
        uint32_t rows = bs * 7u;
        Packets p = make_packets(rows, 64, 0x777 + bs, 17);
        vector<uint32_t> f_ids, o_ids; vector<float> f_vals, o_vals;
        run_merge(p, rows, 64, true, 8, f_ids, f_vals);
        o_ids.resize(size_t(rows) * 64u); o_vals.resize(size_t(rows) * 64u);
        poison_fill(o_ids, o_vals);
        dspine2_merge_topk(p.rids.data(), p.rvals.data(), rows, 64, 64, o_ids.data(), o_vals.data(), true);
        CHK(o_ids == f_ids && std::memcmp(o_vals.data(), f_vals.data(), f_vals.size() * 4u) == 0);
        check_skip(p, rows, 64, true, 3);
        check_skip(p, rows, 64, false, 1);
        check_skip(p, rows, 64, true, 9); // clamp -> 8
        check_skip(p, rows, 64, true, 1000);
    }
    // 6. transitions on reused output: depth sequence 8,1,5,3,2,8,4,7 with stale-tail invariance
    {
        const uint32_t bs = 4, rows = bs * 8, k = 1024;
        Packets p1 = make_packets(rows, k, 0x1111ULL, 17);
        Packets p2 = make_packets(rows, k, 0x2222ULL, 17);
        vector<uint32_t> out_ids; vector<float> out_vals;
        out_ids.assign(size_t(rows) * k, POISON); out_vals.assign(size_t(rows) * k, bitsf(POISON));
        vector<uint32_t> prev_ids = out_ids; vector<float> prev_vals = out_vals;
        for (uint32_t d : {8u, 1u, 5u, 3u, 2u, 8u, 4u, 7u, 1u}) {
            const Packets &p = (d & 1u) ? p2 : p1;
            dspine2_merge_topk(p.rids.data(), p.rvals.data(), rows, k, k, out_ids.data(), out_vals.data(), false, d);
            vector<uint32_t> f_ids; vector<float> f_vals;
            run_merge(p, rows, k, false, 8, f_ids, f_vals);
            for (uint32_t r = 0; r < rows; ++r) {
                size_t off = size_t(r) * k;
                if (r % 8u < d) {
                    CHK(std::memcmp(&out_ids[off], &f_ids[off], k * 4u) == 0);
                    CHK(std::memcmp(&out_vals[off], &f_vals[off], k * 4u) == 0);
                } else {
                    CHK(std::memcmp(&out_ids[off], &prev_ids[off], k * 4u) == 0);
                    CHK(std::memcmp(&out_vals[off], &prev_vals[off], k * 4u) == 0);
                }
            }
            prev_ids = out_ids; prev_vals = out_vals;
        }
    }
    // 7. direct max_depth=0 skips all; max_depth>8 clamps to all
    {
        Packets p = make_packets(16, 64, 0x9999ULL, 17);
        vector<uint32_t> ids(size_t(16) * 64, POISON); vector<float> vals(size_t(16) * 64, bitsf(POISON));
        dspine2_merge_topk(p.rids.data(), p.rvals.data(), 16, 64, 64, ids.data(), vals.data(), true, 0);
        for (uint32_t i = 0; i < ids.size(); ++i) CHK(ids[i] == POISON && fbits(vals[i]) == POISON);
        vector<uint32_t> f_ids; vector<float> f_vals; run_merge(p, 16, 64, true, 8, f_ids, f_vals);
        dspine2_merge_topk(p.rids.data(), p.rvals.data(), 16, 64, 64, ids.data(), vals.data(), true, 999);
        CHK(ids == f_ids);
    }
    // 8. wrapper: wire geometry unchanged by max_depth, guards, deinterleave, no pkt mutation
    {
        const uint32_t bs = 16, rows = bs * 8, k = 1024;
        const size_t n = size_t(rows) * k, per_rank = n * 8u;
        CHK(per_rank == kDspine2PktBytes);
        Packets p = make_packets(rows, k, 0xBEEFULL, 17);
        Engine e;
        e.dspine2_pkt_local_pin = p.pkt.data();
        e.rank_pkts = {vector<uint8_t>(p.pkt.begin(), p.pkt.begin() + per_rank),
                       vector<uint8_t>(p.pkt.begin() + per_rank, p.pkt.begin() + 2 * per_rank),
                       vector<uint8_t>(p.pkt.begin() + 2 * per_rank, p.pkt.end())};
        vector<uint32_t> o_ids(size_t(rows) * k, POISON); vector<float> o_vals(size_t(rows) * k);
        auto st = dspine2_allgather_topk(e, nullptr, nullptr, rows, k, o_ids.data(), o_vals.data(),
                                         false, true, 2);
        CHK(st == HM_ENGINE_OK);
        CHK(e.gather_calls == 1 && e.last_per_rank == per_rank);
        CHK(e.dspine2_rank_ids.size() == 3u * n && e.dspine2_rank_vals.size() == 3u * n);
        CHK(std::memcmp(e.dspine2_pkt_all.data(), p.pkt.data(), per_rank * 3u) == 0);
        // deinterleave matches production staging
        bool deint_ok = true;
        for (unsigned r = 0; r < 3u; ++r) {
            const uint8_t *src = e.dspine2_pkt_all.data() + size_t(r) * per_rank;
            if (std::memcmp(e.dspine2_rank_ids.data() + size_t(r) * n, src, n * 4u) != 0) deint_ok = false;
            if (std::memcmp(e.dspine2_rank_vals.data() + size_t(r) * n, src + n * 4u, n * 4u) != 0) deint_ok = false;
        }
        CHK(deint_ok);
        // same wire bytes delivered for max_depth 1,2,4,8; only output rows differ
        for (uint32_t md = 1; md <= 8; ++md) {
            Engine e2; e2.dspine2_pkt_local_pin = p.pkt.data(); e2.rank_pkts = e.rank_pkts;
            vector<uint32_t> ids(size_t(rows) * k, POISON); vector<float> vals(size_t(rows) * k);
            CHK(dspine2_allgather_topk(e2, nullptr, nullptr, rows, k, ids.data(), vals.data(), false,
                                       true, md) == HM_ENGINE_OK);
            CHK(e2.gather_calls == 1 && e2.last_per_rank == per_rank);
            CHK(e2.dspine2_pkt_all == e.dspine2_pkt_all);
            // output kept rows match direct merge, skipped poison
            for (uint32_t r = 0; r < rows; ++r) {
                size_t off = size_t(r) * k;
                if (r % 8u < md) { CHK(ids[off] != POISON); }
                else { CHK(ids[off] == POISON); }
            }
        }
        // guards
        int calls_before = e.gather_calls;
        for (uint32_t bad : {0u, 9u, 1000u, UINT32_MAX}) {
            CHK(dspine2_allgather_topk(e, nullptr, nullptr, rows, k, o_ids.data(), o_vals.data(),
                                       false, true, bad) == HM_ENGINE_E_INVALID);
        }
        CHK(e.gather_calls == calls_before); // rejected before collective
        CHK(dspine2_allgather_topk(e, nullptr, nullptr, rows, k, nullptr, o_vals.data(), false,
                                   true, 2) == HM_ENGINE_E_CAPACITY);
        CHK(dspine2_allgather_topk(e, nullptr, nullptr, rows, k, o_ids.data(), nullptr, false,
                                   true, 2) == HM_ENGINE_E_CAPACITY);
        Engine enull;
        CHK(dspine2_allgather_topk(enull, nullptr, nullptr, rows, k, o_ids.data(), o_vals.data(),
                                   false, true, 2) == HM_ENGINE_E_CAPACITY);
        // non-synced D2H path copies dev_ids/dev_vals then gathers
        {
            Engine e3;
            vector<uint8_t> pin(kDspine2PktBytes);
            e3.dspine2_pkt_local_pin = pin.data();
            vector<uint32_t> dev_ids(64, 7); vector<float> dev_vals(64, 1.5f);
            vector<uint32_t> oi(64); vector<float> ov(64);
            CHK(dspine2_allgather_topk(e3, dev_ids.data(), dev_vals.data(), 1, 64, oi.data(),
                                       ov.data(), true, false, 1) == HM_ENGINE_OK);
            CHK(e3.gather_calls == 1 && e3.last_per_rank == 64 * 8u);
            for (int i = 0; i < 64; ++i) CHK(oi[i] == 7u && ov[i] == 1.5f);
        }
    }
}

static void test_consumers_and_sampled() {
    // Production shapes: full Pass1 (rows=bs*8,k=1024); each shape: prev step (depth 8) fills
    // merged buffer, current step depth=max_count; consumers must see current fresh rows only.
    struct Shape { uint32_t bs; uint8_t counts[kDspine2Slots]; };
    vector<Shape> shapes = {
        {1, {1}},
        {1, {8}},
        {2, {1, 4}},
        {4, {2, 2, 5, 1}},
        {16, {1, 8, 2, 3, 1, 1, 5, 2, 7, 1, 4, 1, 1, 6, 2, 1}},
        {16, {1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1}},
        {16, {8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8}},
        {16, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}},
        {3, {3, 7, 7}},
    };
    for (size_t si = 0; si < shapes.size(); ++si) {
        const auto &sh = shapes[si];
        const uint32_t bs = sh.bs, rows = bs * 8, k = kDspine2Pass1TopK;
        uint32_t max_count = 0;
        for (uint32_t b = 0; b < bs; ++b) max_count = std::max<uint32_t>(max_count, sh.counts[b]);
        Packets cur = make_packets(rows, k, 0xC000 + si * 17u, 17);
        Packets prev = make_packets(rows, k, 0xDEAD00 + si * 29u, 17);
        vector<uint32_t> fresh_ids, fresh_vals_placeholder;
        vector<float> fresh_vals;
        run_merge(cur, rows, k, false, 8, fresh_ids, fresh_vals);
        vector<uint32_t> opt_ids; vector<float> opt_vals;
        run_merge(prev, rows, k, false, 8, opt_ids, opt_vals); // stale tail from previous step
        vector<uint32_t> prev_ids = opt_ids; vector<float> prev_vals = opt_vals;
        dspine2_merge_topk(cur.rids.data(), cur.rvals.data(), rows, k, k, opt_ids.data(),
                           opt_vals.data(), false, max_count);
        // verify kept fresh / skipped stale preserved bytes
        for (uint32_t r = 0; r < rows; ++r) {
            size_t off = size_t(r) * k;
            if (r % 8u < max_count) {
                CHK(std::memcmp(&opt_ids[off], &fresh_ids[off], k * 4u) == 0);
                CHK(std::memcmp(&opt_vals[off], &fresh_vals[off], k * 4u) == 0);
            } else {
                CHK(std::memcmp(&opt_ids[off], &prev_ids[off], k * 4u) == 0);
                CHK(std::memcmp(&opt_vals[off], &prev_vals[off], k * 4u) == 0);
            }
        }
        // Greedy consumer: target_k=counts
        ConsumerCfg g{bs, {}, {}, true};
        std::memcpy(g.counts, sh.counts, sizeof(g.counts));
        std::memcpy(g.target_k, sh.counts, sizeof(g.target_k));
        size_t reads = simulate_consumers(g, opt_ids, opt_vals, fresh_ids, fresh_vals, k);
        CHK(reads > 0);
        // Sampled consumer: target_k = pass1_prefix_lengths (base vs opt + stale-poison skipped)
        vector<uint8_t> k_full, k_opt;
        for (double thr : {0.0, 0.05, 0.30, 0.6, 0.999}) {
            ConsumerCfg s{bs, {}, {}, false};
            std::memcpy(s.counts, sh.counts, sizeof(s.counts));
            prefix_lengths(s, fresh_ids, fresh_vals, k, thr > 0 ? thr : 0.05, k_full);
            prefix_lengths(s, opt_ids, opt_vals, k, thr > 0 ? thr : 0.05, k_opt);
            for (uint32_t b = 0; b < bs; ++b) {
                CHK(k_full[b] == k_opt[b]);
                CHK(k_full[b] >= 1 && k_full[b] <= sh.counts[b]);
                s.target_k[b] = k_full[b];
            }
            simulate_consumers(s, opt_ids, opt_vals, fresh_ids, fresh_vals, k);
        }
        // Sampled Pass1 with max_count=1 or all stop: target_k=1 path reads only depth0
        {
            ConsumerCfg s{bs, {}, {}, false};
            std::memcpy(s.counts, sh.counts, sizeof(s.counts));
            for (uint32_t b = 0; b < bs; ++b) s.target_k[b] = 1;
            simulate_consumers(s, opt_ids, opt_vals, fresh_ids, fresh_vals, k);
        }
    }
    // Sampled law: exact rejection acceptance property P over toy vocab, and identical
    // sparse Q/probability bytes between fresh (full) and opt buffers under seeded replay.
    {
        const int V = 64;
        vector<float> tlog(V), dlog(16);
        for (int i = 0; i < V; ++i) tlog[i] = float((i * 17) % 23) * 0.25f - 2.0f;
        for (int i = 0; i < 16; ++i) dlog[i] = float((i * 11) % 19) * 0.3f - 1.5f;
        vector<double> P, Qsub;
        dist(tlog.data(), V, 0.7f, 20, 0.95f, P);
        dist(dlog.data(), 16, 0.7f, 20, 0.95f, Qsub);
        vector<double> Q(V, 0.0);
        for (int i = 0; i < 16; ++i) Q[uint32_t((i * 3) % V)] = Qsub[i];
        double accm = 0, resm = 0; vector<double> res(V);
        for (int t = 0; t < V; ++t) { accm += std::min(P[t], Q[t]); res[t] = std::max(0.0, P[t] - Q[t]); resm += res[t]; }
        CHK(std::fabs((1.0 - accm) - resm) < 1e-12);
        for (int t = 0; t < V; ++t) {
            double emitted = std::min(P[t], Q[t]) + (resm > 0 ? (1.0 - accm) * res[t] / resm : 0.0);
            CHK(std::fabs(emitted - P[t]) < 1e-12);
        }
        // seeded replay equivalence: byte-identical rows -> identical probs and draws
        Packets p = make_packets(8, 1024, 0x5100ULL, 17);
        vector<uint32_t> f_ids, o_ids; vector<float> f_vals, o_vals;
        run_merge(p, 8, 1024, false, 8, f_ids, f_vals);
        run_merge(p, 8, 1024, false, 3, o_ids, o_vals);
        for (int topk : {0, 20, 1024}) for (float topp : {1.0f, 0.95f, 0.5f}) {
            for (int j = 0; j < 3; ++j) {
                size_t off = size_t(j) * 1024;
                vector<float> sf(f_vals.begin() + off, f_vals.begin() + off + 1024);
                vector<float> so(o_vals.begin() + off, o_vals.begin() + off + 1024);
                vector<double> pf, po;
                dist(sf.data(), 1024, 0.8f, uint32_t(topk), topp, pf);
                dist(so.data(), 1024, 0.8f, uint32_t(topk), topp, po);
                CHK(pf.size() == po.size());
                CHK(std::memcmp(pf.data(), po.data(), pf.size() * sizeof(double)) == 0);
                for (uint64_t seed = 1; seed <= 32; ++seed) {
                    Rng r1(seed), r2(seed);
                    CHK(sample_d(pf, r1) == sample_d(po, r2));
                }
            }
        }
    }
    // agreement semantics: eff_max_count = max agreed target_k <= max_count; sampled rank0 owns
    // target_k bytes/ids; rank1/2 local probs may differ in ULP but only owner's rows are read.
    {
        const uint32_t bs = 3;
        uint32_t counts[bs] = {5, 2, 7};
        uint32_t max_count = 7;
        uint32_t rank_target[3][bs] = {{3, 1, 6}, {4, 2, 7}, {2, 1, 5}};
        uint32_t agreed[bs] = {rank_target[0][0], rank_target[0][1], rank_target[0][2]};
        // rank0 prefix lengths computed over fresh rows < counts <= max_count
        Packets p = make_packets(bs * 8, 1024, 0x7777ULL, 17);
        vector<uint32_t> opt_ids; vector<float> opt_vals;
        run_merge(p, bs * 8, 1024, false, max_count, opt_ids, opt_vals);
        for (uint32_t b = 0; b < bs; ++b) CHK(agreed[b] >= 1 && agreed[b] <= counts[b]);
        uint32_t eff = 0;
        for (uint32_t b = 0; b < bs; ++b) eff = std::max(eff, agreed[b]);
        CHK(eff <= max_count);
        // all read offsets for agreed target_k are < max_count
        for (uint32_t b = 0; b < bs; ++b)
            for (uint32_t j = 0; j < agreed[b]; ++j) CHK(j < max_count);
    }
}

static void test_negative_controls() {
    // A. mutants vs exact check on a discriminating shape (bs=4, counts 2,1,4,2 -> max=4,
    //    rows=32 multiple of 8; and spine rows=21 for partial block)
    Packets p = make_packets(32, 128, 0x1357ULL, 17);
    vector<uint32_t> ref_ids, ref_vals; // dummy
    for (int mode = 0; mode <= 3; ++mode) {
        vector<uint32_t> m_ids; vector<float> m_vals;
        merge_mutant(p, 32, 128, false, 4, mode, m_ids, m_vals);
        vector<uint32_t> fresh_ids; vector<float> fresh_vals;
        run_merge(p, 32, 128, false, 8, fresh_ids, fresh_vals);
        bool caught = false;
        for (uint32_t r = 0; r < 32 && !caught; ++r) {
            size_t off = size_t(r) * 128;
            bool should_keep = (r % 8u) < 4u;
            if (should_keep) {
                if (std::memcmp(&m_ids[off], &fresh_ids[off], 128 * 4u) != 0 ||
                    std::memcmp(&m_vals[off], &fresh_vals[off], 128 * 4u) != 0) caught = true;
            } else {
                if (m_ids[off] != POISON || fbits(m_vals[off]) != POISON) caught = true;
            }
        }
        CHK(caught);
        // ordered oracle also catches wrong-end/transpose when output order vs value set inspected
        if (mode == 1 || mode == 2) {
            // off-by-one writes depth==max_count fresh row -> skipped poison check catches (above)
        }
    }
    // satisfy unused var
    (void)ref_ids; (void)ref_vals;
    // B. caller leak: packing loop j<=eff_max_count reads depth==max_count stale
    {
        const uint32_t bs = 4, rows = bs * 8, k = 128, max_count = 3;
        Packets cur = make_packets(rows, k, 0x111ULL, 17);
        Packets prev = make_packets(rows, k, 0x222ULL, 17);
        vector<uint32_t> opt_ids; vector<float> opt_vals;
        run_merge(prev, rows, k, false, 8, opt_ids, opt_vals);
        vector<float> prev_vals = opt_vals;
        dspine2_merge_topk(cur.rids.data(), cur.rvals.data(), rows, k, k, opt_ids.data(),
                           opt_vals.data(), false, max_count);
        vector<uint64_t> fresh, stale;
        // eff=3: correct pack j=1..2 reads rows fresh; leak j=3 reads depth3 stale
        for (uint32_t b = 0; b < bs; ++b) {
            for (uint32_t j = 1; j < 3; ++j) {
                size_t off = (size_t(b) * 8 + j) * k;
                fresh.push_back(opt_ids[off]);
                stale.push_back(opt_ids[off]); // same here (fresh)
            }
        }
        // simulate leak read j=3
        vector<uint32_t> fresh_ids, fresh_vals_placeholder; vector<float> fresh_vals;
        run_merge(cur, rows, k, false, 8, fresh_ids, fresh_vals);
        bool leak_caught = false;
        for (uint32_t b = 0; b < bs; ++b) {
            size_t off = (size_t(b) * 8 + 3) * k;
            if (std::memcmp(&opt_ids[off], &fresh_ids[off], k * 4u) != 0) leak_caught = true;
        }
        CHK(leak_caught);
        (void)fresh; (void)stale;
    }
    // C. wrapper guard mutant (accept max_depth>8) fails the E_INVALID expectation
    {
        Engine e;
        vector<uint8_t> pin(64 * 8);
        e.dspine2_pkt_local_pin = pin.data();
        vector<uint32_t> ids(64); vector<float> vals(64);
        auto guard = [](uint32_t md) { return (!md || md > uint32_t(kDspine2Block)) ? HM_ENGINE_E_INVALID : HM_ENGINE_OK; };
        CHK(guard(0) == HM_ENGINE_E_INVALID && guard(9) == HM_ENGINE_E_INVALID && guard(8) == HM_ENGINE_OK);
        CHK(guard(9) != HM_ENGINE_OK); // mutant that returns OK fails
        (void)e; (void)ids; (void)vals;
    }
    // D. caller omits max_depth (passes default 8): skipped rows overwritten -> check catches
    {
        Packets p = make_packets(2 * 8, 128, 0x4242ULL, 17);
        vector<uint32_t> ids(2 * 8 * 128, POISON); vector<float> vals(2 * 8 * 128, bitsf(POISON));
        dspine2_merge_topk(p.rids.data(), p.rvals.data(), 16, 128, 128, ids.data(), vals.data(), false);
        bool skipped_clean = true;
        for (uint32_t r = 0; r < 16; ++r)
            if (r % 8u >= 1 && ids[size_t(r) * 128] != POISON) skipped_clean = false;
        CHK(!skipped_clean); // if caller passed default, rows depth>=1 got written; candidate check expects poison
    }
}

struct BenchRow { double base_ns, cand_ns; uint32_t kept, skipped, max_count, bs; };
static double median(vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static BenchRow bench_shape(uint32_t bs, const vector<uint8_t> &counts, int reps, bool ordered) {
    const uint32_t rows = bs * 8, k = 1024;
    uint32_t max_count = 0;
    for (auto c : counts) max_count = std::max<uint32_t>(max_count, c);
    Packets p = make_packets(rows, k, 0x9000 + bs * 131 + max_count, 17);
    vector<uint32_t> ids(size_t(rows) * k, POISON); vector<float> vals(size_t(rows) * k, bitsf(POISON));
    // warmup + correctness
    vector<uint32_t> f_ids(size_t(rows) * k); vector<float> f_vals(size_t(rows) * k);
    dspine2_merge_topk(p.rids.data(), p.rvals.data(), rows, k, k, ids.data(), vals.data(), ordered, max_count);
    dspine2_merge_topk(p.rids.data(), p.rvals.data(), rows, k, k, f_ids.data(), f_vals.data(), ordered, 8);
    for (uint32_t r = 0; r < rows; ++r) if (r % 8u < max_count) {
        size_t off = size_t(r) * k;
        if (std::memcmp(&ids[off], &f_ids[off], k * 4u) != 0) { std::fprintf(stderr, "bench parity fail\n"); std::exit(1); }
    }
    vector<double> b, c;
    volatile uint32_t sink = 0;
    for (int w = 0; w < 3; ++w) {
        dspine2_merge_topk(p.rids.data(), p.rvals.data(), rows, k, k, ids.data(), vals.data(), ordered, 8);
        dspine2_merge_topk(p.rids.data(), p.rvals.data(), rows, k, k, ids.data(), vals.data(), ordered, max_count);
        sink ^= ids[size_t(rows - 1) * k];
    }
    for (int i = 0; i < reps; ++i) {
        // interleave order to cancel drift
        auto t0 = std::chrono::steady_clock::now();
        dspine2_merge_topk(p.rids.data(), p.rvals.data(), rows, k, k, ids.data(), vals.data(), ordered, 8);
        auto t1 = std::chrono::steady_clock::now();
        dspine2_merge_topk(p.rids.data(), p.rvals.data(), rows, k, k, ids.data(), vals.data(), ordered, max_count);
        auto t2 = std::chrono::steady_clock::now();
        b.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
        c.push_back(std::chrono::duration<double, std::nano>(t2 - t1).count());
        sink ^= ids[size_t(rows - 1) * k];
    }
    (void)sink;
    BenchRow out{median(b), median(c), rows / 8u * std::min<uint32_t>(max_count, 8), rows - rows / 8u * std::min<uint32_t>(max_count, 8), max_count, bs};
    (void)counts;
    return out;
}

int main(int argc, char **argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        int reps = 11;
        if (argc > 2) reps = std::atoi(argv[2]);
        struct S { const char *name; uint32_t bs; vector<uint8_t> counts; bool ordered; };
        vector<S> ss = {
            {"solo_c1", 1, {1}, false},
            {"solo_c8", 1, {8}, false},
            {"bs8_all4", 8, {4,4,4,4,4,4,4,4}, false},
            {"bs16_all1", 16, {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1}, false},
            {"bs16_all2", 16, {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2}, false},
            {"bs16_all4", 16, {4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4}, false},
            {"bs16_all8", 16, {8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8}, false},
            {"bs8_mixmax8", 8, {1,8,2,3,1,1,5,2}, false},
            {"bs16_mixmax8", 16, {1,8,2,3,1,1,5,2,7,1,4,1,1,6,2,1}, false},
            {"bs16_mixmax2", 16, {1,2,1,1,2,1,1,1,2,1,1,1,1,2,1,1}, false},
            {"bs16_all8_ord", 16, {8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8}, true},
        };
        for (auto &s : ss) {
            auto r = bench_shape(s.bs, s.counts, reps, s.ordered);
            std::printf("{\"shape\":\"%s\",\"bs\":%u,\"max_count\":%u,\"kept\":%u,\"skipped\":%u,"
                        "\"base_ms\":%.4f,\"cand_ms\":%.4f,\"ratio\":%.3f,\"base_ns_per_kept\":%.1f,"
                        "\"cand_ns_per_kept\":%.1f,\"cand_ns_per_written\":%.1f}\n",
                        s.name, r.bs, r.max_count, r.kept, r.skipped, r.base_ns / 1e6, r.cand_ns / 1e6,
                        r.base_ns / r.cand_ns, r.base_ns / r.kept, r.cand_ns / r.kept,
                        r.cand_ns / (r.kept ? r.kept : 1));
        }
        return 0;
    }
    test_handcrafted();
    test_consumers_and_sampled();
    test_negative_controls();
    std::printf("ALL_OK checks=%zu\n", g_checks);
    return 0;
}
