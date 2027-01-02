// y11 bounded CPU harness for the DSpine2 Pass-1 host merge row-skip.
//
// This harness compiles the REAL, byte-identical dspine2_merge_topk and
// dspine2_merge_topk_gathered extracted from the patched runtime/src/dspine2.cpp
// (see build.sh). It contains no reimplementation of the merge.
//
// CPU only. No HIP, no device, no network, no listeners, finite generators.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

// Values copied from runtime/src/runtime_internal.hpp (verified in REPORT.md).
static constexpr int kDspine2Block = 8;
static constexpr unsigned kDspine2Rows = 8;
static constexpr uint32_t kDspine2Pass1TopK = 1024;
static constexpr uint32_t kDspine2Slots = 16;
static constexpr uint32_t kVocabModel = 129280u;

// Production declarations, verbatim from runtime/src/runtime_internal.hpp:2088-2093.
void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered = true, size_t rank_stride = 0);
void dspine2_merge_topk_gathered(const uint8_t *pkt_all, size_t per_rank_bytes, uint32_t rows,
                                 uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids,
                                 float *out_vals, bool ordered, uint32_t max_depth);

#include "gen_merge.inc"

// Reference: the UNMODIFIED pre-patch dspine2_merge_topk, extracted verbatim from
// the read-only reference-v8 source with only its symbol renamed. This makes the
// full path independent of every mutation applied to the patched code.
void pristine_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                         uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                         bool ordered = true);
#include "pristine_merge.inc"

static int g_fail = 0;
#define CHECK(expr)                                                                                 \
    do {                                                                                            \
        if (!(expr)) {                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                    \
            ++g_fail;                                                                               \
        }                                                                                           \
    } while (0)

static uint64_t g_state = 0x9E3779B97F4A7C15ULL;
static uint64_t sm64() {
    g_state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = g_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static uint32_t rnd(uint32_t n) { return uint32_t(sm64() % n); }

static inline uint32_t fbits(float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}
static inline float from_bits(uint32_t b) {
    float v;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}
static const uint32_t kPoison = 0xDEADBEEFu;

// ---------------------------------------------------------------- packet fill
// flavor 0: generic distinct-ish ids, continuous scores
// flavor 1: 8-level quantised scores -> massive boundary ties
// flavor 2: signed zeros (+0.0f / -0.0f) only
// flavor 3: sentinels (UINT32_MAX), NaN, +-inf, mixed in
// flavor 4: ids >= 2^31 -> the documented fallback path
static void fill_packet(std::vector<uint8_t> &pkt, uint32_t rows, uint32_t k, int flavor,
                        uint64_t seed) {
    g_state = seed;
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * 8u;
    pkt.assign(per_rank_bytes * 3u, 0u);
    for (unsigned rank = 0; rank < 3u; ++rank) {
        uint32_t *ids = reinterpret_cast<uint32_t *>(pkt.data() + size_t(rank) * per_rank_bytes);
        float *vals = reinterpret_cast<float *>(pkt.data() + size_t(rank) * per_rank_bytes + n * 4u);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t i = 0; i < k; ++i) {
                const size_t o = size_t(r) * k + i;
                uint32_t id = 0;
                float v = 0.f;
                switch (flavor) {
                case 0:
                    id = uint32_t(r * 1000u + rank * 40000u + i * 3u + rnd(3u)) % 300000u;
                    v = float(rnd(20001u)) * 0.001f - 10.0f;
                    break;
                case 1:
                    id = uint32_t(r * 1000u + rank * 40000u + i * 3u) % 300000u;
                    v = float(rnd(8u)) * 1.25f - 4.0f;
                    break;
                case 2:
                    id = uint32_t(rank * 43104u + i) % 300000u;
                    v = ((i + rank) & 1u) ? -0.0f : 0.0f;
                    break;
                case 3:
                    id = uint32_t(r * 1000u + rank * 40000u + i * 3u) % 300000u;
                    v = float(rnd(20001u)) * 0.001f - 10.0f;
                    if (rnd(16u) == 0u) {
                        id = UINT32_MAX;
                        v = -INFINITY;
                    } else if (rnd(16u) == 1u) {
                        v = NAN;
                    } else if (rnd(32u) == 2u) {
                        v = INFINITY;
                    } else if (rnd(32u) == 3u) {
                        v = -INFINITY;
                    }
                    break;
                default:
                    id = 0x80000000u + uint32_t(rank) * 40000u + i;
                    v = float(rnd(20001u)) * 0.001f - 10.0f;
                    break;
                }
                ids[o] = id;
                vals[o] = v;
            }
        }
    }
}

// ------------------------------------------------- FULL path (pre-patch shape)
// Exactly what dspine2_allgather_topk did before the patch: memcpy the gathered
// packet into per-rank staging arrays, then one batched merge over all rows.
static void full_path(const std::vector<uint8_t> &pkt, uint32_t rows, uint32_t k, bool ordered,
                      std::vector<uint32_t> &oids, std::vector<float> &ovals) {
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * 8u;
    std::vector<uint32_t> rids(3u * n);
    std::vector<float> rvals(3u * n);
    for (unsigned r = 0; r < 3u; ++r) {
        const uint8_t *src = pkt.data() + size_t(r) * per_rank_bytes;
        std::memcpy(rids.data() + size_t(r) * n, src, n * sizeof(uint32_t));
        std::memcpy(rvals.data() + size_t(r) * n, src + n * sizeof(uint32_t), n * sizeof(float));
    }
    oids.assign(size_t(rows) * k, kPoison);
    ovals.assign(size_t(rows) * k, from_bits(kPoison));
    pristine_merge_topk(rids.data(), rvals.data(), rows, k, k, oids.data(), ovals.data(),
                         ordered);
}

// ------------------------------------------------------- Pass-1 consumer model
// Read offsets re-derived from the real consumers:
//   C1 dspine2_pass1_prefix_lengths  dspine2.cpp:397-420  rows (b, j) with j < slots[b].count
//   C2 slot-0 selection              dspine2.cpp:1850-1851 row (b, 0)
//   C3 tail candidate packing        dspine2.cpp:1938      rows (b, j), 1 <= j < eff_max_count
struct ConsumerTrace {
    uint64_t digest = 14695981039346656037ULL;
    uint32_t max_depth_seen = 0;
    uint64_t reads = 0;
    void mix(uint64_t v) {
        digest ^= v;
        digest *= 1099511628211ULL;
    }
};

static void run_consumers(const std::vector<uint32_t> &ids, const std::vector<float> &vals,
                          const uint8_t *counts, uint32_t bs, uint32_t k, uint32_t eff_max,
                          ConsumerTrace &t) {
    // C1: prefix-length scan (counts valid entries and accumulates scores).
    for (uint32_t b = 0; b < bs; ++b) {
        for (uint32_t j = 0; j < counts[b]; ++j) {
            const size_t off = (size_t(b) * kDspine2Block + j) * k;
            t.max_depth_seen = std::max(t.max_depth_seen, j);
            uint64_t acc = 0;
            uint32_t valid = 0;
            for (uint32_t i = 0; i < k; ++i) {
                const uint32_t id = ids[off + i];
                const float v = vals[off + i];
                ++t.reads;
                if (id >= kVocabModel || !std::isfinite(v)) continue;
                ++valid;
                acc = acc * 1099511628211ULL + fbits(v);
                acc = acc * 1099511628211ULL + id;
            }
            t.mix(uint64_t(b) << 32 | j);
            t.mix(valid);
            t.mix(acc);
        }
    }
    // C2: slot-0 selection (exact greedy argmax: val desc, id asc, valid only).
    for (uint32_t b = 0; b < bs; ++b) {
        const size_t off = size_t(b) * kDspine2Block * k;
        t.max_depth_seen = std::max(t.max_depth_seen, 0u);
        uint32_t best_id = UINT32_MAX;
        float best_v = -INFINITY;
        for (uint32_t i = 0; i < k; ++i) {
            const uint32_t id = ids[off + i];
            const float v = vals[off + i];
            ++t.reads;
            if (id >= kVocabModel || !std::isfinite(v)) continue;
            if (best_id == UINT32_MAX || v > best_v || (v == best_v && id < best_id)) {
                best_v = v;
                best_id = id;
            }
        }
        t.mix(uint64_t(b) << 32 | 0xC2u);
        t.mix(best_id);
        t.mix(fbits(best_v));
    }
    // C3: tail candidate packing (raw id bytes of rows 1 .. eff_max-1).
    for (uint32_t j = 1; j < eff_max; ++j) {
        for (uint32_t b = 0; b < bs; ++b) {
            const size_t off = (size_t(b) * kDspine2Block + j) * k;
            t.max_depth_seen = std::max(t.max_depth_seen, j);
            for (uint32_t i = 0; i < k; ++i) {
                ++t.reads;
                t.mix(ids[off + i]);
                t.mix(fbits(vals[off + i]));
            }
        }
    }
}

// ------------------------------------------------- independent content oracle
// Written from the documented contract (value desc, id asc, +0.0f before -0.0f),
// deliberately not a copy of the implementation's packed key.
static uint32_t oracle_asc(float v) {
    uint32_t raw;
    std::memcpy(&raw, &v, sizeof(raw));
    if (raw == 0x80000000u) raw = 0u;
    return (raw & 0x80000000u) ? ~raw : (raw ^ 0x80000000u);
}
struct Cand {
    float v;
    uint32_t id;
};
static bool oracle_better(const Cand &a, const Cand &b) {
    const uint32_t ka = oracle_asc(a.v), kb = oracle_asc(b.v);
    if (ka != kb) return ka > kb;
    if (a.id != b.id) return a.id < b.id;
    uint32_t ra, rb;
    std::memcpy(&ra, &a.v, sizeof(ra));
    std::memcpy(&rb, &b.v, sizeof(rb));
    return (ra == 0x80000000u) < (rb == 0x80000000u);
}
struct RowOracle {
    std::vector<Cand> top;
    bool applicable = true;
};
static RowOracle oracle_row(const std::vector<uint8_t> &pkt, uint32_t rows, uint32_t k,
                            uint32_t r) {
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * 8u;
    RowOracle o;
    std::vector<Cand> all;
    for (unsigned rank = 0; rank < 3u; ++rank) {
        const uint32_t *ids =
            reinterpret_cast<const uint32_t *>(pkt.data() + size_t(rank) * per_rank_bytes) +
            size_t(r) * k;
        const float *vals = reinterpret_cast<const float *>(pkt.data() + size_t(rank) * per_rank_bytes +
                                                           n * sizeof(uint32_t)) +
                            size_t(r) * k;
        for (uint32_t i = 0; i < k; ++i) {
            if (ids[i] == UINT32_MAX || !std::isfinite(vals[i])) continue;
            if (ids[i] >= 0x80000000u) o.applicable = false;
            all.push_back({vals[i], ids[i]});
        }
    }
    std::sort(all.begin(), all.end(), oracle_better);
    if (all.size() > k) all.resize(k);
    o.top = std::move(all);
    return o;
}

// --------------------------------------------------------------- case driver
struct Case {
    const char *name;
    uint32_t bs;
    uint8_t counts[kDspine2Slots];
    int flavor;
    bool ordered;
    int eff_reduce;
};

static uint32_t max_count_of(const Case &c) {
    uint32_t m = 0;
    for (uint32_t b = 0; b < c.bs; ++b) m = std::max<uint32_t>(m, c.counts[b]);
    return m;
}

static uint64_t g_rows_merged_full = 0, g_rows_merged_opt = 0;
static uint64_t g_copy_bytes_full = 0, g_copy_bytes_opt = 0;

static void run_case(const Case &c, uint32_t k) {
    const uint32_t rows = c.bs * kDspine2Rows;
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * 8u;
    const uint32_t max_count = max_count_of(c);
    // Sampled mode shrinks per-slot target_k below count; eff_max can therefore be
    // smaller than max_count but never larger.
    uint32_t eff_max = 0;
    for (uint32_t b = 0; b < c.bs; ++b) eff_max = std::max<uint32_t>(eff_max, c.counts[b]);
    eff_max = eff_max > uint32_t(c.eff_reduce) ? eff_max - uint32_t(c.eff_reduce) : 1u;

    std::vector<uint8_t> pkt;
    fill_packet(pkt, rows, k, c.flavor, 0xC0FFEEULL + uint64_t(c.flavor) * 7919u + c.bs);

    std::vector<uint32_t> f_ids, o_ids;
    std::vector<float> f_vals, o_vals;
    full_path(pkt, rows, k, c.ordered, f_ids, f_vals);

    // Optimised path: poison the output first so untouched rows are detectable.
    o_ids.assign(size_t(rows) * k, kPoison);
    o_vals.assign(size_t(rows) * k, from_bits(kPoison));
    const std::vector<uint8_t> pkt_before = pkt;
    dspine2_merge_topk_gathered(pkt.data(), per_rank_bytes, rows, k, k, o_ids.data(),
                                o_vals.data(), c.ordered, max_count);

    // The merge must not write the gathered packet.
    CHECK(pkt == pkt_before);

    // Used rows: bit-identical ids and float bits, including -0.0f and losers.
    uint32_t untouched = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t depth = r % uint32_t(kDspine2Block);
        const size_t base = size_t(r) * k;
        if (depth < max_count) {
            if (std::memcmp(f_ids.data() + base, o_ids.data() + base, size_t(k) * 4u) != 0 ||
                std::memcmp(f_vals.data() + base, o_vals.data() + base, size_t(k) * 4u) != 0) {
                std::fprintf(stderr, "  parity mismatch case=%s row=%u depth=%u\n", c.name, r,
                             depth);
                CHECK(false);
                return;
            }
        } else {
            // Skipped row must be entirely untouched (still poison).
            for (uint32_t i = 0; i < k; ++i) {
                if (o_ids[base + i] != kPoison || fbits(o_vals[base + i]) != kPoison) {
                    std::fprintf(stderr, "  skipped row written case=%s row=%u depth=%u\n",
                                 c.name, r, depth);
                    CHECK(false);
                    return;
                }
            }
            ++untouched;
        }
    }
    CHECK(untouched == (kDspine2Block - max_count) * c.bs);

    // Independent content oracle on every used row (validates the reference too).
    for (uint32_t r = 0; r < rows; ++r) {
        if (r % uint32_t(kDspine2Block) >= max_count) continue;
        const RowOracle o = oracle_row(pkt, rows, k, r);
        if (!o.applicable) continue;
        const size_t base = size_t(r) * k;
        if (c.ordered) {
            for (uint32_t i = 0; i < k; ++i) {
                if (i < o.top.size()) {
                    CHECK(o_ids[base + i] == o.top[i].id);
                    CHECK(fbits(o_vals[base + i]) == fbits(o.top[i].v));
                } else {
                    CHECK(o_ids[base + i] == UINT32_MAX);
                    CHECK(!std::isfinite(o_vals[base + i]));
                }
            }
        } else {
            std::vector<uint64_t> got, want;
            for (uint32_t i = 0; i < k; ++i)
                got.push_back((uint64_t(o_ids[base + i]) << 32) | fbits(o_vals[base + i]));
            for (const auto &cnd : o.top)
                want.push_back((uint64_t(cnd.id) << 32) | fbits(cnd.v));
            std::sort(got.begin(), got.end());
            std::sort(want.begin(), want.end());
            for (uint32_t i = uint32_t(want.size()); i < k; ++i)
                want.push_back((uint64_t(UINT32_MAX) << 32) | fbits(-INFINITY));
            CHECK(got == want);
        }
    }

    // Non-observation: consumers must not read any skipped row, and their outputs
    // must be identical between the full and the optimised merged buffers.
    ConsumerTrace tf{}, to{};
    run_consumers(f_ids, f_vals, c.counts, c.bs, k, eff_max, tf);
    run_consumers(o_ids, o_vals, c.counts, c.bs, k, eff_max, to);
    CHECK(tf.digest == to.digest);
    CHECK(tf.reads == to.reads);
    CHECK(to.max_depth_seen < max_count);

    g_rows_merged_full += rows;
    g_rows_merged_opt += uint64_t(c.bs) * max_count;
    g_copy_bytes_full += uint64_t(3u) * n * 8u;
    if (k == kDspine2Pass1TopK)
        std::printf("    ops %-20s rows full=%-4u opt=%-4u (%.4fx)  visits full=%-8llu opt=%-8llu"
                    "  staging bytes full=%-9llu opt=0\n",
                    c.name, rows, c.bs * max_count, double(rows) / double(c.bs * max_count),
                    (unsigned long long)(uint64_t(rows) * 3ull * k),
                    (unsigned long long)(uint64_t(c.bs) * max_count * 3ull * k),
                    (unsigned long long)(uint64_t(3u) * n * 8u));
}

int main(int argc, char **argv) {
    const uint32_t k = kDspine2Pass1TopK;
    (void)argc;
    (void)argv;

    const Case cases[] = {
        {"solo-depth1", 1, {1}, 0, false, 0},
        {"solo-depth8", 1, {8}, 0, false, 0},
        {"bs2-mixed-1-4", 2, {1, 4}, 1, false, 0},
        {"bs3-mixed-1-2-8", 3, {1, 2, 8}, 0, false, 0},
        {"bs4-mixed-2-2-5-1", 4, {2, 2, 5, 1}, 1, false, 0},
        {"bs8-mixed", 8, {1, 3, 8, 2, 1, 6, 4, 1}, 3, false, 0},
        {"bs16-mixed", 16, {1, 8, 2, 3, 1, 1, 5, 2, 7, 1, 4, 1, 1, 6, 2, 1}, 0, false, 0},
        {"bs16-depth8", 16, {8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8}, 1, false, 0},
        {"bs16-signedzero", 16, {1, 2, 1, 1, 8, 1, 1, 3, 1, 1, 1, 2, 1, 1, 1, 1}, 2, false, 0},
        {"bs4-sentinel", 4, {3, 1, 8, 2}, 3, false, 0},
        {"bs4-highid", 4, {2, 8, 1, 4}, 4, false, 0},
        {"bs4-ordered", 4, {3, 1, 8, 2}, 0, true, 0},
        {"bs16-ordered", 16, {1, 8, 2, 3, 1, 1, 5, 2, 7, 1, 4, 1, 1, 6, 2, 1}, 1, true, 0},
        {"bs8-eff-shrunk", 8, {1, 3, 8, 2, 1, 6, 4, 1}, 0, false, 3},
        {"bs16-eff-min", 16, {1, 8, 2, 3, 1, 1, 5, 2, 7, 1, 4, 1, 1, 6, 2, 1}, 1, false, 7},
        // Realistic low-depth mixed batches (the shapes where the skip does work).
        {"bs16-all-depth1", 16, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 0, false, 0},
        {"bs16-mixed-max2", 16, {1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1}, 1, false, 0},
        {"bs16-mixed-max4", 16, {1, 4, 1, 2, 1, 1, 3, 1, 4, 1, 1, 2, 1, 1, 1, 1}, 0, false, 0},
        {"bs8-mixed-max3", 8, {1, 3, 2, 1, 3, 1, 2, 1}, 0, false, 0},
        {"bs8-signedzero-m2", 8, {1, 2, 1, 1, 2, 1, 1, 1}, 2, false, 0},
        {"bs16-sentinel-m3", 16, {1, 3, 1, 1, 2, 1, 1, 3, 1, 1, 1, 1, 2, 1, 1, 1}, 3, false, 0},
        {"bs16-highid-m2", 16, {1, 2, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1}, 4, false, 0},
        {"bs16-ordered-m4", 16, {1, 4, 1, 2, 1, 1, 3, 1, 4, 1, 1, 2, 1, 1, 1, 1}, 0, true, 0},
    };

    for (const auto &c : cases) {
        const int before = g_fail;
        run_case(c, k);
        std::printf("%-20s bs=%-2u max_count=%u %s\n", c.name, c.bs, max_count_of(c),
                    g_fail == before ? "ok" : "FAILED");
    }

    // Small-k edge coverage (generic merge entry point, k != kDspine2Pass1TopK).
    {
        const Case small[] = {
            {"k1-bs1", 1, {1}, 0, false, 0},
            {"k2-bs2", 2, {1, 2}, 1, false, 0},
            {"k7-bs3", 3, {1, 7, 3}, 0, false, 0},
            {"k64-bs2", 2, {2, 8}, 1, false, 0},
            {"k65-bs2", 2, {1, 8}, 1, false, 0},
        };
        const uint32_t ks[] = {1u, 2u, 7u, 64u, 65u};
        for (unsigned i = 0; i < 5u; ++i) {
            const int before = g_fail;
            run_case(small[i], ks[i]);
            std::printf("%-20s k=%-3u %s\n", small[i].name, ks[i],
                        g_fail == before ? "ok" : "FAILED");
        }
    }

    // Defensive: rows that are not a multiple of kDspine2Block must merge unchanged
    // (this is the spine-hop call shape, snd_rows = bs*7).
    {
        const uint32_t rows = 3u * 7u;
        std::vector<uint8_t> pkt;
        fill_packet(pkt, rows, 64u, 0, 0x1234u);
        std::vector<uint32_t> f_ids, o_ids;
        std::vector<float> f_vals, o_vals;
        full_path(pkt, rows, 64u, true, f_ids, f_vals);
        o_ids.assign(size_t(rows) * 64u, kPoison);
        o_vals.assign(size_t(rows) * 64u, from_bits(kPoison));
        dspine2_merge_topk_gathered(pkt.data(), size_t(rows) * 64u * 8u, rows, 64u, 64u,
                                    o_ids.data(), o_vals.data(), true, uint32_t(kDspine2Block));
        CHECK(std::memcmp(f_ids.data(), o_ids.data(), f_ids.size() * 4u) == 0);
        CHECK(std::memcmp(f_vals.data(), o_vals.data(), f_vals.size() * 4u) == 0);
        std::printf("%-20s %s\n", "snd_rows-bs*7", g_fail ? "FAILED" : "ok");
    }

    // Operation counts (exact, from measured rows written; no timing).
    std::printf("\n-- operation counts (k=%u, over all k=1024 cases) --\n", k);
    std::printf("rows merged   full=%llu  opt=%llu  ratio=%.4f\n",
                (unsigned long long)g_rows_merged_full, (unsigned long long)g_rows_merged_opt,
                double(g_rows_merged_full) / double(g_rows_merged_opt));
    std::printf("candidate visits (3*k per merged row) full=%llu opt=%llu\n",
                (unsigned long long)(g_rows_merged_full * 3ull * k),
                (unsigned long long)(g_rows_merged_opt * 3ull * k));
    std::printf("host staging memcpy bytes full=%llu opt=%llu\n",
                (unsigned long long)g_copy_bytes_full, (unsigned long long)g_copy_bytes_opt);

    if (g_fail) {
        std::fprintf(stderr, "\nHARNESS FAILED (%d)\n", g_fail);
        return 1;
    }
    std::printf("\nHARNESS OK\n");
    return 0;
}
