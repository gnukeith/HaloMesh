// D201 host prototype: exact shared read plans vs per-row scan for whole-expert
// W2 N=1536 K=7168 G=224. No HIP headers/build; w2.hip is host-replayed with
// scalar FP32 RN macros, d168_mapper.hpp builds the synthetic HMNL record.
// Compile: g++ -std=c++20 -O3 -march=native -ffp-contract=off -fno-fast-math -DNDEBUG -I Q/e224 prototype.cpp -o prototype
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <sys/resource.h>

#include "d168_mapper.hpp"

// --------------------- host replay of Q/e224/w2.hip -----------------------
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
struct ReplayDim { unsigned x = 1, y = 1, z = 1; };
static ReplayDim threadIdx{1, 1, 1}, blockIdx{0, 0, 0}, blockDim{256, 1, 1}, gridDim{1, 1, 1};
static inline void atomicOr(uint32_t *p, uint32_t x) { *p |= x; }
#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __syncthreads() do {} while (0)
#include "w2.hip"
#undef __device__
#undef __forceinline__
#undef __global__
#undef __shared__
#undef __syncthreads

static constexpr uint32_t N = 1536;
static constexpr uint32_t G = 224;
static constexpr uint32_t K = 7168;  // G*32, whole expert, no K-shard

static inline uint32_t bits_of(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}
static inline float float_of(uint32_t u) {
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

struct Rng {
    uint64_t s;
    uint64_t next64() {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint32_t next32() { return uint32_t(next64() >> 32); }
};

struct RecordInfo {
    std::vector<uint8_t> rec;
    uint32_t ss = 0, cs = 0, stride = 0;
    uint64_t body_bytes = 0;
};

static RecordInfo make_record(uint64_t seed) {
    RecordInfo ri;
    hm_d168::Geometry q;
    std::string err;
    if (!hm_d168::compute_geometry(N, G, q, err)) {
        std::fprintf(stderr, "compute_geometry: %s\n", err.c_str());
        std::exit(1);
    }
    ri.ss = uint32_t((N + 127u) / 128u * 128u);
    ri.cs = uint32_t((N + 255u) / 256u * 128u);
    ri.stride = ri.ss + 32u * ri.cs;
    ri.body_bytes = q.body_bytes;
    if (ri.ss != q.scale_stride || ri.cs != q.col_stride ||
        ri.stride != q.block_stride) {
        std::fprintf(stderr, "geometry mismatch\n");
        std::exit(1);
    }
    std::vector<uint8_t> w(size_t(N) * G * 16u), sc(size_t(N) * G);
    Rng rng{seed};
    for (auto &b : w) b = uint8_t(rng.next32());
    for (auto &b : sc) b = uint8_t(104u + (rng.next32() % 28u));
    hm_d168::NativeView nv{w.data(), sc.data(), w.size(), sc.size(), N, G};
    hm_d168::ShardSpec spec{0u, 0u, G, K};
    hm_d168::ShardMapper mapper(G);
    if (!mapper.map_shard(nv, spec, G, ri.rec, err)) {
        std::fprintf(stderr, "map_shard: %s\n", err.c_str());
        std::exit(1);
    }
    if (!hm_d168::validate_panel(ri.rec, 0, int(N), int(G), int(K), G, true, err)) {
        std::fprintf(stderr, "validate_panel: %s\n", err.c_str());
        std::exit(1);
    }
    // native vectors are dropped here; peak setup memory is counted by RSS.
    return ri;
}

// ------------------------- exact baseline w2.hip ---------------------------
static uint32_t run_w2hip_row(const RecordInfo &ri, const uint32_t *masks,
                              const float *act, const float *asc, float *y) {
    uint32_t bad = 0u;
    float partial[8][64];
    const unsigned tiles = (N + 63u) / 64u;
    for (unsigned tile = 0; tile < tiles; ++tile) {
        for (unsigned t = 0; t < 256u; ++t) {
            bad |= hm_nm::stage(partial, t, tile, 0u, ri.rec.data(), masks, act,
                                asc, int(N), int(G), int(K));
        }
        for (unsigned t = 0; t < 64u; ++t) {
            bad |= hm_nm::finish(partial, t, tile, 0u, y, N);
        }
    }
    return bad;
}

// --------------------------- whole-vector plan -----------------------------
struct WholePlan {
    std::array<uint32_t, G> key{};      // exact 224 mask words
    std::array<uint32_t, G + 1> off{};  // per-group live entry offsets
    std::array<uint8_t, K> js{};        // sorted live j entries, capacity K
    uint32_t total = 0u;
    uint64_t hash = 0u;
};

struct RowValidation {
    uint32_t bad = 0u;
    std::array<uint8_t, G> fallback{};
};

static uint64_t hash_mask(const uint32_t *m, uint64_t &word_ops) {
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t g = 0; g < G; ++g) {
        h ^= uint64_t(m[g]);
        h *= 1099511628211ULL;
        word_ops++;
    }
    return h;
}

static RowValidation validate_row(const uint32_t *mask, const float *act) {
    RowValidation v;
    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t w = mask[g];
        bool fb = false;
        for (uint32_t j = 0; j < 32u; ++j) {
            const float x = act[g * 32u + j];
            const uint32_t mag = bits_of(x) & 0x7fffffffu;
            const bool live = ((w >> j) & 1u) != 0u;
            if (mag >= 0x7f800000u || (mag && !live)) v.bad |= hm_nm::activity;
            if (mag != 0u && mag < (25u << 23)) fb = true;
        }
        v.fallback[g] = fb ? 1u : 0u;
    }
    return v;
}

static WholePlan build_whole_plan(const uint32_t *mask, uint64_t h,
                                  bool keep_key) {
    WholePlan p;
    if (keep_key) std::memcpy(p.key.data(), mask, sizeof(uint32_t) * G);
    p.hash = h;
    uint32_t pos = 0u;
    p.off[0] = 0u;
    for (uint32_t g = 0; g < G; ++g) {
        uint32_t w = mask[g];
        while (w) {
            const uint32_t j = uint32_t(__builtin_ctz(w));
            p.js[pos++] = uint8_t(j);
            w &= w - 1u;
        }
        p.off[g + 1u] = pos;
    }
    p.total = pos;
    return p;
}

struct BuildStats {
    uint64_t tag_checks = 0, invalidations = 0;
    uint64_t lookup_hash_words = 0, lookup_compare_words = 0, lookup_candidates = 0;
    uint64_t lookup_hash_ops = 0, lookup_word_idx_writes = 0;
    uint64_t create_plans = 0, create_mask_words = 0, create_bit_ops = 0;
    uint64_t create_entry_writes = 0, create_metadata_bytes = 0;
    uint64_t unique_plans = 0, plan_peak_bytes = 0;
    uint64_t table_probes = 0, table_key_compares = 0;
    uint64_t row_plan_bytes = 0;
};

static void begin_step_cache(uint32_t eid, uint32_t ever, uint64_t gen,
                             bool per_step_clear, uint32_t &ceid,
                             uint32_t &cever, uint64_t &cgen, bool &tag_valid,
                             BuildStats &st) {
    st.tag_checks++;
    const bool tag_changed = !tag_valid || eid != ceid || ever != cever || gen != cgen;
    if (tag_changed) {
        st.invalidations++;
        ceid = eid;
        cever = ever;
        cgen = gen;
        tag_valid = true;
    } else if (per_step_clear) {
        // per-step arena reset: O(1) logical invalidation, no cross-step reuse
        st.invalidations++;
    }
}

// Build whole-vector plans for M rows. If share=false, one plan per row (no
// lookup); if share=true, per-step exact equality grouping (hash+memcmp).
static void build_whole_plans(const std::vector<uint32_t> &masks, uint32_t M,
                              bool share, std::vector<WholePlan> &plans,
                              std::vector<uint32_t> &row_plan, BuildStats &st) {
    plans.clear();
    row_plan.assign(M, 0u);
    if (!share) {
        plans.reserve(M);
        for (uint32_t r = 0; r < M; ++r) {
            WholePlan p = build_whole_plan(&masks[size_t(r) * G], 0u, false);
            st.create_plans++;
            st.create_mask_words += G;
            st.create_bit_ops += p.total;
            st.create_entry_writes += p.total;
            st.create_metadata_bytes += (G + 1u) * 4u + p.total;
            plans.push_back(p);
            row_plan[r] = r;
        }
    } else {
        plans.reserve(M);
        for (uint32_t r = 0; r < M; ++r) {
            const uint32_t *m = &masks[size_t(r) * G];
            uint64_t ho = 0;
            const uint64_t h = hash_mask(m, ho);
            st.lookup_hash_words += ho;
            st.lookup_hash_ops += ho;
            int found = -1;
            for (size_t i = 0; i < plans.size(); ++i) {
                st.lookup_candidates++;
                if (plans[i].hash != h) continue;
                bool eq = true;
                for (uint32_t g = 0; g < G; ++g) {
                    st.lookup_compare_words++;
                    if (plans[i].key[g] != m[g]) { eq = false; break; }
                }
                if (eq) { found = int(i); break; }
            }
            if (found < 0) {
                WholePlan p = build_whole_plan(m, h, true);
                st.create_plans++;
                st.create_mask_words += G;
                st.create_bit_ops += p.total;
                st.create_entry_writes += p.total;
                st.create_metadata_bytes += G * 4u + (G + 1u) * 4u + p.total;
                plans.push_back(p);
                found = int(plans.size() - 1u);
            }
            row_plan[r] = uint32_t(found);
        }
    }
    st.unique_plans = plans.size();
    st.plan_peak_bytes = plans.capacity() * sizeof(WholePlan) +
                         row_plan.capacity() * sizeof(uint32_t);
    st.row_plan_bytes = row_plan.size() * sizeof(uint32_t);
}

static inline uint32_t finish_from_partial(const float partial[8][64], unsigned t,
                                           unsigned tile, float *y) {
    const unsigned n = tile * 64u + t;
    if (t >= 64u || n >= N) return 0u;
    const unsigned col = t / 2u + (t % 2u) * 32u;
    float v[4];
    for (unsigned i = 0; i < 4u; ++i)
        v[i] = __fadd_rn(partial[i][col], partial[i + 4u][col]);
    const float z = __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]));
    if ((bits_of(z) & 0x7fffffffu) >= 0x7f800000u) return hm_nm::result;
    y[n] = z;
    return 0u;
}

static uint32_t run_whole_plan_row(const RecordInfo &ri, const uint32_t *mask,
                                   const float *act, const float *asc, float *y,
                                   const WholePlan &plan,
                                   const RowValidation &val) {
    uint32_t bad = val.bad;
    const uint8_t *body = ri.rec.data() + 128u;
    const uint32_t ss = ri.ss, cs = ri.cs, stride = ri.stride;
    float partial[8][64];
    const unsigned tiles = (N + 63u) / 64u;
    for (unsigned tile = 0; tile < tiles; ++tile) {
        for (unsigned wave = 0; wave < 8u; ++wave) {
            for (unsigned lane = 0; lane < 32u; ++lane) {
                const uint32_t n = tile * 64u + 2u * lane;
                float sum[2] = {0.0f, 0.0f};
                for (uint32_t g = wave; g < G; g += 8u) {
                    const uint8_t *block = body + size_t(g) * stride;
                    uint16_t sc;
                    std::memcpy(&sc, block + n, 2);
                    if ((sc & 255u) == 255u || (sc >> 8) == 255u)
                        bad |= hm_nm::scale;
                    const float ascv = asc[g];
                    const uint32_t ab = bits_of(ascv);
                    if (ab == 0u || ab >= 0x7f800000u ||
                        ((ab & 0x7fffffu) && (ab & (ab - 1u))))
                        bad |= hm_nm::scale;
                    float p[2][4] = {};
                    if (val.fallback[g]) {
                        // Exact w2.hip per-j path including preserve_zero.
                        const uint32_t w = mask[g];
                        bool preserve = false;
                        for (uint32_t j = 0; j < 32u; ++j) {
                            const float x = act[g * 32u + j];
                            const uint32_t mag = bits_of(x) & 0x7fffffffu;
                            const bool live = ((w >> j) & 1u) != 0u;
                            preserve |= mag != 0u && mag < (25u << 23);
                            if (!live && !preserve) continue;
                            const uint8_t b = block[ss + size_t(j) * cs + n / 2u];
                            const unsigned q = (j / 2u) % 4u;
                            p[0][q] = __fmaf_rn(x, hm_nm::code(b), p[0][q]);
                            p[1][q] = __fmaf_rn(x, hm_nm::code(b >> 4), p[1][q]);
                        }
                    } else {
                        const uint32_t lo = plan.off[g], hi = plan.off[g + 1u];
                        for (uint32_t e = lo; e < hi; ++e) {
                            const uint32_t j = plan.js[e];
                            const float x = act[g * 32u + j];
                            const uint8_t b = block[ss + size_t(j) * cs + n / 2u];
                            const unsigned q = (j / 2u) % 4u;
                            p[0][q] = __fmaf_rn(x, hm_nm::code(b), p[0][q]);
                            p[1][q] = __fmaf_rn(x, hm_nm::code(b >> 4), p[1][q]);
                        }
                    }
                    for (unsigned i = 0; i < 2u; ++i) {
                        const unsigned s = (sc >> (8u * i)) & 255u;
                        const float ws = float_of(s ? (uint32_t(s) << 23) : 0x00400000u);
                        const float v = __fadd_rn(__fadd_rn(p[i][0], p[i][1]),
                                                  __fadd_rn(p[i][2], p[i][3]));
                        sum[i] = __fadd_rn(sum[i], __fmul_rn(__fmul_rn(v, ascv), ws));
                    }
                }
                partial[wave][lane] = sum[0];
                partial[wave][lane + 32u] = sum[1];
            }
        }
        for (unsigned t = 0; t < 64u; ++t)
            bad |= finish_from_partial(partial, t, tile, y);
    }
    return bad;
}

// Strongest no-plan alternative: per-row validation once, then per-lane
// direct ctz sparse scan of the row's mask words (no plan create/lookup).
static uint32_t run_ctz_row(const RecordInfo &ri, const uint32_t *mask,
                            const float *act, const float *asc, float *y,
                            const RowValidation &val) {
    uint32_t bad = val.bad;
    const uint8_t *body = ri.rec.data() + 128u;
    const uint32_t ss = ri.ss, cs = ri.cs, stride = ri.stride;
    float partial[8][64];
    const unsigned tiles = (N + 63u) / 64u;
    for (unsigned tile = 0; tile < tiles; ++tile) {
        for (unsigned wave = 0; wave < 8u; ++wave) {
            for (unsigned lane = 0; lane < 32u; ++lane) {
                const uint32_t n = tile * 64u + 2u * lane;
                float sum[2] = {0.0f, 0.0f};
                for (uint32_t g = wave; g < G; g += 8u) {
                    const uint8_t *block = body + size_t(g) * stride;
                    uint16_t sc;
                    std::memcpy(&sc, block + n, 2);
                    if ((sc & 255u) == 255u || (sc >> 8) == 255u)
                        bad |= hm_nm::scale;
                    const float ascv = asc[g];
                    const uint32_t ab = bits_of(ascv);
                    if (ab == 0u || ab >= 0x7f800000u ||
                        ((ab & 0x7fffffu) && (ab & (ab - 1u))))
                        bad |= hm_nm::scale;
                    float p[2][4] = {};
                    if (val.fallback[g]) {
                        const uint32_t w = mask[g];
                        bool preserve = false;
                        for (uint32_t j = 0; j < 32u; ++j) {
                            const float x = act[g * 32u + j];
                            const uint32_t mag = bits_of(x) & 0x7fffffffu;
                            const bool live = ((w >> j) & 1u) != 0u;
                            preserve |= mag != 0u && mag < (25u << 23);
                            if (!live && !preserve) continue;
                            const uint8_t b = block[ss + size_t(j) * cs + n / 2u];
                            const unsigned q = (j / 2u) % 4u;
                            p[0][q] = __fmaf_rn(x, hm_nm::code(b), p[0][q]);
                            p[1][q] = __fmaf_rn(x, hm_nm::code(b >> 4), p[1][q]);
                        }
                    } else {
                        uint32_t w = mask[g];
                        while (w) {
                            const uint32_t j = uint32_t(__builtin_ctz(w));
                            w &= w - 1u;
                            const float x = act[g * 32u + j];
                            const uint8_t b = block[ss + size_t(j) * cs + n / 2u];
                            const unsigned q = (j / 2u) % 4u;
                            p[0][q] = __fmaf_rn(x, hm_nm::code(b), p[0][q]);
                            p[1][q] = __fmaf_rn(x, hm_nm::code(b >> 4), p[1][q]);
                        }
                    }
                    for (unsigned i = 0; i < 2u; ++i) {
                        const unsigned s = (sc >> (8u * i)) & 255u;
                        const float ws = float_of(s ? (uint32_t(s) << 23) : 0x00400000u);
                        const float v = __fadd_rn(__fadd_rn(p[i][0], p[i][1]),
                                                  __fadd_rn(p[i][2], p[i][3]));
                        sum[i] = __fadd_rn(sum[i], __fmul_rn(__fmul_rn(v, ascv), ws));
                    }
                }
                partial[wave][lane] = sum[0];
                partial[wave][lane + 32u] = sum[1];
            }
        }
        for (unsigned t = 0; t < 64u; ++t)
            bad |= finish_from_partial(partial, t, tile, y);
    }
    return bad;
}

// ---------------------- per-32-bit-word plan cache -------------------------
struct WordPlan {
    uint32_t word = 0u;
    uint8_t count = 0u;
    std::array<uint8_t, 32> js{};
};

static void build_word_plans(const std::vector<uint32_t> &masks, uint32_t M,
                             std::vector<WordPlan> &wplans,
                             std::vector<uint32_t> &row_word_idx,
                             BuildStats &st) {
    wplans.clear();
    row_word_idx.assign(size_t(M) * G, 0u);
    const uint32_t max_unique = M * G;
    uint32_t cap = 16u;
    while (cap < max_unique * 2u) cap <<= 1u;
    std::vector<int32_t> table(cap, -1);
    st.invalidations++;  // per-step table reset
    st.plan_peak_bytes = size_t(cap) * sizeof(int32_t) +
                         size_t(M) * G * sizeof(uint32_t);
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t word = masks[size_t(r) * G + g];
            uint32_t h = word * 0x9e3779b1u;
            h ^= h >> 16;
            uint32_t slot = h & (cap - 1u);
            int found = -1;
            for (;;) {
                st.table_probes++;
                const int32_t idx = table[slot];
                if (idx < 0) break;
                st.table_key_compares++;
                if (wplans[size_t(idx)].word == word) { found = idx; break; }
                slot = (slot + 1u) & (cap - 1u);
            }
            if (found < 0) {
                WordPlan wp;
                wp.word = word;
                uint32_t w = word;
                uint32_t cnt = 0u;
                while (w) {
                    const uint32_t j = uint32_t(__builtin_ctz(w));
                    wp.js[cnt++] = uint8_t(j);
                    w &= w - 1u;
                    st.create_bit_ops++;
                }
                wp.count = uint8_t(cnt);
                const int32_t idx = int32_t(wplans.size());
                wplans.push_back(wp);
                table[slot] = idx;
                st.create_plans++;
                st.create_mask_words += 1u;
                st.create_entry_writes += cnt;
                st.create_metadata_bytes += sizeof(WordPlan);
                found = idx;
            }
            row_word_idx[size_t(r) * G + g] = uint32_t(found);
            st.lookup_word_idx_writes++;
        }
    }
    st.unique_plans = wplans.size();
    st.plan_peak_bytes += wplans.capacity() * sizeof(WordPlan);
    st.row_plan_bytes = row_word_idx.size() * sizeof(uint32_t);
}

static uint32_t run_word_plan_row(const RecordInfo &ri, const uint32_t *mask,
                                  const float *act, const float *asc, float *y,
                                  const std::vector<WordPlan> &wplans,
                                  const uint32_t *row_idx,
                                  const RowValidation &val) {
    uint32_t bad = val.bad;
    const uint8_t *body = ri.rec.data() + 128u;
    const uint32_t ss = ri.ss, cs = ri.cs, stride = ri.stride;
    float partial[8][64];
    const unsigned tiles = (N + 63u) / 64u;
    for (unsigned tile = 0; tile < tiles; ++tile) {
        for (unsigned wave = 0; wave < 8u; ++wave) {
            for (unsigned lane = 0; lane < 32u; ++lane) {
                const uint32_t n = tile * 64u + 2u * lane;
                float sum[2] = {0.0f, 0.0f};
                for (uint32_t g = wave; g < G; g += 8u) {
                    const uint8_t *block = body + size_t(g) * stride;
                    uint16_t sc;
                    std::memcpy(&sc, block + n, 2);
                    if ((sc & 255u) == 255u || (sc >> 8) == 255u)
                        bad |= hm_nm::scale;
                    const float ascv = asc[g];
                    const uint32_t ab = bits_of(ascv);
                    if (ab == 0u || ab >= 0x7f800000u ||
                        ((ab & 0x7fffffu) && (ab & (ab - 1u))))
                        bad |= hm_nm::scale;
                    float p[2][4] = {};
                    if (val.fallback[g]) {
                        const uint32_t w = mask[g];
                        bool preserve = false;
                        for (uint32_t j = 0; j < 32u; ++j) {
                            const float x = act[g * 32u + j];
                            const uint32_t mag = bits_of(x) & 0x7fffffffu;
                            const bool live = ((w >> j) & 1u) != 0u;
                            preserve |= mag != 0u && mag < (25u << 23);
                            if (!live && !preserve) continue;
                            const uint8_t b = block[ss + size_t(j) * cs + n / 2u];
                            const unsigned q = (j / 2u) % 4u;
                            p[0][q] = __fmaf_rn(x, hm_nm::code(b), p[0][q]);
                            p[1][q] = __fmaf_rn(x, hm_nm::code(b >> 4), p[1][q]);
                        }
                    } else {
                        const WordPlan &wp = wplans[row_idx[g]];
                        for (uint32_t e = 0; e < wp.count; ++e) {
                            const uint32_t j = wp.js[e];
                            const float x = act[g * 32u + j];
                            const uint8_t b = block[ss + size_t(j) * cs + n / 2u];
                            const unsigned q = (j / 2u) % 4u;
                            p[0][q] = __fmaf_rn(x, hm_nm::code(b), p[0][q]);
                            p[1][q] = __fmaf_rn(x, hm_nm::code(b >> 4), p[1][q]);
                        }
                    }
                    for (unsigned i = 0; i < 2u; ++i) {
                        const unsigned s = (sc >> (8u * i)) & 255u;
                        const float ws = float_of(s ? (uint32_t(s) << 23) : 0x00400000u);
                        const float v = __fadd_rn(__fadd_rn(p[i][0], p[i][1]),
                                                  __fadd_rn(p[i][2], p[i][3]));
                        sum[i] = __fadd_rn(sum[i], __fmul_rn(__fmul_rn(v, ascv), ws));
                    }
                }
                partial[wave][lane] = sum[0];
                partial[wave][lane + 32u] = sum[1];
            }
        }
        for (unsigned t = 0; t < 64u; ++t)
            bad |= finish_from_partial(partial, t, tile, y);
    }
    return bad;
}

// -------- grouped whole-vector plan: share weight nibble reads only -------
// Rows in a group have exact same mask; activations, asc scales, sc reads and
// FP32 sums are recomputed per row. Weight nibble byte loaded once per (g,j,lane).
static uint32_t run_grouped_whole_rows(const RecordInfo &ri,
                                       const std::vector<uint32_t> &row_ids,
                                       const std::vector<uint32_t> &masks,
                                       const std::vector<float> &acts,
                                       const std::vector<float> &ascs,
                                       const std::vector<RowValidation> &vals,
                                       std::vector<float> &ys,
                                       const WholePlan &plan,
                                       uint32_t *out_bad) {
    const uint32_t R = uint32_t(row_ids.size());
    for (uint32_t r = 0; r < R; ++r) out_bad[r] = vals[row_ids[r]].bad;
    const uint8_t *body = ri.rec.data() + 128u;
    const uint32_t ss = ri.ss, cs = ri.cs, stride = ri.stride;
    float partial[8][8][64];  // [row][wave][col]
    const unsigned tiles = (N + 63u) / 64u;
    for (unsigned tile = 0; tile < tiles; ++tile) {
        for (unsigned wave = 0; wave < 8u; ++wave) {
            for (unsigned lane = 0; lane < 32u; ++lane) {
                const uint32_t n = tile * 64u + 2u * lane;
                float sum[8][2] = {};
                for (uint32_t g = wave; g < G; g += 8u) {
                    const uint8_t *block = body + size_t(g) * stride;
                    uint16_t sc[8];
                    float ascv[8];
                    float p[8][2][4] = {};
                    bool any_fb = false;
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t s = row_ids[r];
                        std::memcpy(&sc[r], block + n, 2);
                        if ((sc[r] & 255u) == 255u || (sc[r] >> 8) == 255u)
                            out_bad[r] |= hm_nm::scale;
                        ascv[r] = ascs[size_t(s) * G + g];
                        const uint32_t ab = bits_of(ascv[r]);
                        if (ab == 0u || ab >= 0x7f800000u ||
                            ((ab & 0x7fffffu) && (ab & (ab - 1u))))
                            out_bad[r] |= hm_nm::scale;
                        any_fb |= vals[s].fallback[g] != 0u;
                    }
                    if (any_fb) {
                        const uint32_t mask = masks[size_t(row_ids[0]) * G + g];
                        bool preserve[8] = {};
                        for (uint32_t j = 0; j < 32u; ++j) {
                            const bool live = ((mask >> j) & 1u) != 0u;
                            bool need[8] = {};
                            bool any = false;
                            float x[8];
                            for (uint32_t r = 0; r < R; ++r) {
                                const uint32_t s = row_ids[r];
                                x[r] = acts[size_t(s) * K + g * 32u + j];
                                const uint32_t mag = bits_of(x[r]) & 0x7fffffffu;
                                preserve[r] |= mag != 0u && mag < (25u << 23);
                                need[r] = live || preserve[r];
                                any |= need[r];
                            }
                            if (!any) continue;
                            const uint8_t b = block[ss + size_t(j) * cs + n / 2u];
                            const float cl = hm_nm::code(b);
                            const float ch = hm_nm::code(b >> 4);
                            const unsigned q = (j / 2u) % 4u;
                            for (uint32_t r = 0; r < R; ++r) {
                                if (!need[r]) continue;
                                p[r][0][q] = __fmaf_rn(x[r], cl, p[r][0][q]);
                                p[r][1][q] = __fmaf_rn(x[r], ch, p[r][1][q]);
                            }
                        }
                    } else {
                        for (uint32_t e = plan.off[g]; e < plan.off[g + 1u]; ++e) {
                            const uint32_t j = plan.js[e];
                            const uint8_t b = block[ss + size_t(j) * cs + n / 2u];
                            const float cl = hm_nm::code(b);
                            const float ch = hm_nm::code(b >> 4);
                            const unsigned q = (j / 2u) % 4u;
                            for (uint32_t r = 0; r < R; ++r) {
                                const uint32_t s = row_ids[r];
                                const float x = acts[size_t(s) * K + g * 32u + j];
                                p[r][0][q] = __fmaf_rn(x, cl, p[r][0][q]);
                                p[r][1][q] = __fmaf_rn(x, ch, p[r][1][q]);
                            }
                        }
                    }
                    for (uint32_t r = 0; r < R; ++r) {
                        for (unsigned i = 0; i < 2u; ++i) {
                            const unsigned scb = (sc[r] >> (8u * i)) & 255u;
                            const float ws = float_of(scb ? (uint32_t(scb) << 23)
                                                         : 0x00400000u);
                            const float v = __fadd_rn(__fadd_rn(p[r][i][0], p[r][i][1]),
                                                      __fadd_rn(p[r][i][2], p[r][i][3]));
                            sum[r][i] = __fadd_rn(
                                sum[r][i],
                                __fmul_rn(__fmul_rn(v, ascv[r]), ws));
                        }
                    }
                }
                for (uint32_t r = 0; r < R; ++r) {
                    partial[r][wave][lane] = sum[r][0];
                    partial[r][wave][lane + 32u] = sum[r][1];
                }
            }
        }
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t s = row_ids[r];
            for (unsigned t = 0; t < 64u; ++t)
                out_bad[r] |= finish_from_partial(partial[r], t, tile,
                                                  ys.data() + size_t(s) * N);
        }
    }
    return 0u;
}

// ------------------------------ scenarios ----------------------------------
enum class MaskKind {
    AllActive,
    Dead,
    Repeated,
    OneBitDrift,
    Unique,
    Pairs,
    Custom
};

struct Scenario {
    std::string name;
    uint32_t M = 0;
    std::vector<uint32_t> masks;
    std::vector<float> acts;
    std::vector<float> ascs;
    std::vector<std::array<int32_t, 2>> drift_pos;  // (g,j) flipped from dead to live
};

static void gen_random_mask(Rng &rng, uint32_t *dst, int density_pct) {
    for (uint32_t g = 0; g < G; ++g) {
        uint32_t w = 0u;
        if (density_pct <= 0) {
            w = 0u;
        } else if (density_pct >= 100) {
            w = 0xffffffffu;
        } else {
            for (uint32_t j = 0; j < 32u; ++j)
                if (int(rng.next32() % 100u) < density_pct) w |= (1u << j);
        }
        dst[g] = w;
    }
}

static void fill_acts_scales(Scenario &s, Rng &rng) {
    s.acts.assign(size_t(s.M) * K, 0.0f);
    s.ascs.assign(size_t(s.M) * G, 0.0f);
    for (uint32_t r = 0; r < s.M; ++r) {
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t exp = 116u + ((g + r * 5u) % 12u);
            s.ascs[size_t(r) * G + g] = float_of(exp << 23);
            const uint32_t w = s.masks[size_t(r) * G + g];
            for (uint32_t j = 0; j < 32u; ++j) {
                if (!((w >> j) & 1u)) continue;
                const uint32_t rr = rng.next32();
                const uint32_t sign = (rr & 1u) << 31;
                const uint32_t expa = 120u + ((rr >> 1) % 10u);
                const uint32_t mant = rr & 0x7fffffu;
                s.acts[size_t(r) * K + g * 32u + j] =
                    float_of(sign | (expa << 23) | mant);
            }
        }
    }
}

static Scenario make_scenario(const std::string &name, uint32_t M, MaskKind kind,
                              int density_pct, uint64_t seed) {
    Scenario s;
    s.name = name;
    s.M = M;
    s.masks.assign(size_t(M) * G, 0u);
    s.drift_pos.assign(M, {-1, -1});
    Rng rng{seed};
    if (kind == MaskKind::AllActive) {
        for (uint32_t r = 0; r < M; ++r)
            gen_random_mask(rng, &s.masks[size_t(r) * G], 100);
    } else if (kind == MaskKind::Dead) {
        for (uint32_t r = 0; r < M; ++r)
            gen_random_mask(rng, &s.masks[size_t(r) * G], 0);
    } else if (kind == MaskKind::Repeated) {
        std::vector<uint32_t> base(G);
        gen_random_mask(rng, base.data(), density_pct);
        for (uint32_t r = 0; r < M; ++r)
            std::memcpy(&s.masks[size_t(r) * G], base.data(), sizeof(uint32_t) * G);
    } else if (kind == MaskKind::OneBitDrift) {
        std::vector<uint32_t> base(G);
        gen_random_mask(rng, base.data(), density_pct);
        for (uint32_t r = 0; r < M; ++r)
            std::memcpy(&s.masks[size_t(r) * G], base.data(), sizeof(uint32_t) * G);
        for (uint32_t r = 1; r < M; ++r) {
            bool flipped = false;
            for (uint32_t k = 0; k < G * 32u && !flipped; ++k) {
                const uint32_t g = (r * 37u + k) % G;
                const uint32_t j = (r * 7u + k / G) % 32u;
                if (!((s.masks[size_t(r) * G + g] >> j) & 1u)) {
                    s.masks[size_t(r) * G + g] |= (1u << j);
                    s.drift_pos[r] = {int32_t(g), int32_t(j)};
                    flipped = true;
                }
            }
            if (!flipped) {
                // density 100: flip a live bit to dead (not used for drift d50)
                const uint32_t g = (r * 37u) % G, j = (r * 7u) % 32u;
                s.masks[size_t(r) * G + g] &= ~(1u << j);
                s.drift_pos[r] = {int32_t(g), int32_t(j)};
            }
        }
    } else if (kind == MaskKind::Unique) {
        for (uint32_t r = 0; r < M; ++r)
            gen_random_mask(rng, &s.masks[size_t(r) * G], density_pct);
    } else if (kind == MaskKind::Pairs) {
        std::vector<std::vector<uint32_t>> bases;
        for (uint32_t r = 0; r < M; ++r) {
            const uint32_t p = r / 2u;
            if (p >= bases.size()) {
                bases.emplace_back(G);
                gen_random_mask(rng, bases.back().data(), density_pct);
            }
            std::memcpy(&s.masks[size_t(r) * G], bases[p].data(),
                        sizeof(uint32_t) * G);
        }
    }
    fill_acts_scales(s, rng);
    return s;
}

// ------------------------------ work counts --------------------------------
struct WorkCounts {
    // per step totals
    uint64_t mask_bit_decisions = 0;
    uint64_t act_loads_logical = 0;
    uint64_t mask_word_loads_logical = 0;
    uint64_t weight_nibble_bytes = 0;
    uint64_t weight_scale_bytes = 0;
    uint64_t asc_bytes = 0;
    uint64_t plan_entry_reads = 0;
    uint64_t plan_metadata_reads = 0;
    uint64_t validation_bit_checks = 0;
    uint64_t lookup_words = 0;
    uint64_t lookup_compares = 0;
    uint64_t create_mask_words = 0;
    uint64_t create_entries = 0;
    uint64_t invalidation_events = 0;
    uint64_t unique_plans = 0;
    uint64_t plan_peak_bytes = 0;
};

static uint64_t popcount_mask(const uint32_t *m) {
    uint64_t c = 0;
    for (uint32_t g = 0; g < G; ++g) c += uint64_t(__builtin_popcount(m[g]));
    return c;
}

static WorkCounts counts_baseline(const Scenario &s) {
    WorkCounts w;
    const uint64_t lanes = N / 2u;  // 768 output lane-pairs
    for (uint32_t r = 0; r < s.M; ++r) {
        const uint64_t live = popcount_mask(&s.masks[size_t(r) * G]);
        w.mask_bit_decisions += lanes * G * 32u;
        w.mask_word_loads_logical += lanes * G;
        w.act_loads_logical += lanes * K;
        w.validation_bit_checks += lanes * K;
        w.weight_nibble_bytes += lanes * live;
        w.weight_scale_bytes += lanes * G * 2u;
        w.asc_bytes += lanes * G * 4u;
    }
    return w;
}

static WorkCounts counts_ctz(const Scenario &s) {
    WorkCounts w;
    const uint64_t lanes = N / 2u;
    for (uint32_t r = 0; r < s.M; ++r) {
        const uint64_t live = popcount_mask(&s.masks[size_t(r) * G]);
        w.validation_bit_checks += K;
        w.mask_word_loads_logical += G + lanes * G;
        w.act_loads_logical += K + lanes * live;
        w.plan_entry_reads += lanes * live;
        w.mask_bit_decisions += K + lanes * live;
        w.weight_nibble_bytes += lanes * live;
        w.weight_scale_bytes += lanes * G * 2u;
        w.asc_bytes += lanes * G * 4u;
    }
    return w;
}

static WorkCounts counts_plan(const Scenario &s, bool word_plan, bool grouped,
                              const BuildStats &st) {
    WorkCounts w;
    const uint64_t lanes = N / 2u;
    if (!grouped) {
        for (uint32_t r = 0; r < s.M; ++r) {
            const uint64_t live = popcount_mask(&s.masks[size_t(r) * G]);
            w.validation_bit_checks += K;
            w.mask_word_loads_logical += G;       // validation pass
            w.act_loads_logical += K;             // validation pass
            w.act_loads_logical += lanes * live;  // execution live entries
            w.plan_entry_reads += lanes * live;
            w.plan_metadata_reads += lanes * G;
            w.weight_nibble_bytes += lanes * live;
            w.weight_scale_bytes += lanes * G * 2u;
            w.asc_bytes += lanes * G * 4u;
            w.mask_bit_decisions += lanes * live;  // plan entry iterations
        }
    } else {
        // exact equality groups of whole mask vectors
        std::vector<uint8_t> done(s.M, 0u);
        for (uint32_t r = 0; r < s.M; ++r) {
            if (done[r]) continue;
            std::vector<uint32_t> group;
            for (uint32_t q = r; q < s.M; ++q) {
                if (done[q]) continue;
                if (std::memcmp(&s.masks[size_t(r) * G],
                                &s.masks[size_t(q) * G],
                                sizeof(uint32_t) * G) == 0) {
                    group.push_back(q);
                    done[q] = 1u;
                }
            }
            const uint64_t live = popcount_mask(&s.masks[size_t(r) * G]);
            const uint64_t R = group.size();
            w.validation_bit_checks += R * K;
            w.mask_word_loads_logical += R * G + lanes * G;
            w.act_loads_logical += R * K + R * lanes * live;
            w.plan_entry_reads += lanes * live;
            w.plan_metadata_reads += lanes * G;
            w.weight_nibble_bytes += lanes * live;
            w.weight_scale_bytes += R * lanes * G * 2u;
            w.asc_bytes += R * lanes * G * 4u;
            w.mask_bit_decisions += lanes * live;
        }
    }
    w.lookup_words = st.lookup_hash_words + st.lookup_compare_words;
    w.lookup_compares = st.lookup_candidates + st.table_probes;
    w.create_mask_words = st.create_mask_words;
    w.create_entries = st.create_entry_writes;
    w.invalidation_events = st.invalidations;
    w.unique_plans = st.unique_plans;
    w.plan_peak_bytes = st.plan_peak_bytes;
    (void)word_plan;
    return w;
}

// ------------------------------- methods -----------------------------------
enum class Method { Baseline, DirectCtz, RowPlan, SharedWhole, SharedWord, SharedGrouped };

static const char *method_name(Method m) {
    switch (m) {
        case Method::Baseline: return "baseline_scan";
        case Method::DirectCtz: return "direct_ctz";
        case Method::RowPlan: return "row_plan";
        case Method::SharedWhole: return "shared_whole";
        case Method::SharedWord: return "shared_word";
        case Method::SharedGrouped: return "shared_grouped";
    }
    return "?";
}

struct StepResult {
    uint32_t bad = 0u;
    uint64_t checksum = 0u;
};

static StepResult run_method(Method method, const RecordInfo &ri,
                             const Scenario &s, std::vector<float> &ys,
                             std::vector<uint8_t> &ybad, BuildStats &st) {
    ys.assign(size_t(s.M) * N, float_of(0x7fc00001u));
    ybad.assign(s.M, 0u);
    st = BuildStats{};
    if (method == Method::Baseline) {
        for (uint32_t r = 0; r < s.M; ++r) {
            ybad[r] = run_w2hip_row(ri, &s.masks[size_t(r) * G],
                                    &s.acts[size_t(r) * K],
                                    &s.ascs[size_t(r) * G],
                                    &ys[size_t(r) * N]);
        }
    } else if (method == Method::DirectCtz) {
        std::vector<RowValidation> vals(s.M);
        for (uint32_t r = 0; r < s.M; ++r) {
            vals[r] = validate_row(&s.masks[size_t(r) * G],
                                   &s.acts[size_t(r) * K]);
            ybad[r] = run_ctz_row(ri, &s.masks[size_t(r) * G],
                                  &s.acts[size_t(r) * K],
                                  &s.ascs[size_t(r) * G],
                                  &ys[size_t(r) * N], vals[r]);
        }
    } else if (method == Method::RowPlan) {
        std::vector<WholePlan> plans;
        std::vector<uint32_t> row_plan;
        build_whole_plans(s.masks, s.M, false, plans, row_plan, st);
        std::vector<RowValidation> vals(s.M);
        for (uint32_t r = 0; r < s.M; ++r) {
            vals[r] = validate_row(&s.masks[size_t(r) * G],
                                   &s.acts[size_t(r) * K]);
            ybad[r] = run_whole_plan_row(ri, &s.masks[size_t(r) * G],
                                         &s.acts[size_t(r) * K],
                                         &s.ascs[size_t(r) * G],
                                         &ys[size_t(r) * N], plans[row_plan[r]],
                                         vals[r]);
        }
    } else if (method == Method::SharedWhole ||
               method == Method::SharedGrouped) {
        std::vector<WholePlan> plans;
        std::vector<uint32_t> row_plan;
        // per-step exact grouping; cache tag guard checked on every step
        static uint32_t ceid = 0, cever = 0;
        static uint64_t cgen = 0;
        static bool tag_valid = false;
        begin_step_cache(1u, 1u, 1u, true, ceid, cever, cgen, tag_valid, st);
        build_whole_plans(s.masks, s.M, true, plans, row_plan, st);
        std::vector<RowValidation> vals(s.M);
        for (uint32_t r = 0; r < s.M; ++r)
            vals[r] = validate_row(&s.masks[size_t(r) * G],
                                   &s.acts[size_t(r) * K]);
        if (method == Method::SharedWhole) {
            for (uint32_t r = 0; r < s.M; ++r) {
                ybad[r] = run_whole_plan_row(ri, &s.masks[size_t(r) * G],
                                             &s.acts[size_t(r) * K],
                                             &s.ascs[size_t(r) * G],
                                             &ys[size_t(r) * N],
                                             plans[row_plan[r]], vals[r]);
            }
        } else {
            // group rows by exact plan index
            std::vector<uint8_t> done(s.M, 0u);
            for (uint32_t r = 0; r < s.M; ++r) {
                if (done[r]) continue;
                std::vector<uint32_t> group;
                for (uint32_t q = r; q < s.M; ++q) {
                    if (!done[q] && row_plan[q] == row_plan[r]) {
                        group.push_back(q);
                        done[q] = 1u;
                    }
                }
                if (group.size() == 1u) {
                    const uint32_t q = group[0];
                    ybad[q] = run_whole_plan_row(
                        ri, &s.masks[size_t(q) * G], &s.acts[size_t(q) * K],
                        &s.ascs[size_t(q) * G], &ys[size_t(q) * N],
                        plans[row_plan[q]], vals[q]);
                } else {
                    uint32_t gb[8] = {};
                    run_grouped_whole_rows(ri, group, s.masks, s.acts, s.ascs,
                                           vals, ys, plans[row_plan[r]], gb);
                    for (size_t gi = 0; gi < group.size(); ++gi)
                        ybad[group[gi]] = gb[gi];
                }
            }
        }
    } else if (method == Method::SharedWord) {
        static uint32_t ceid = 0, cever = 0;
        static uint64_t cgen = 0;
        static bool tag_valid = false;
        begin_step_cache(1u, 1u, 1u, true, ceid, cever, cgen, tag_valid, st);
        std::vector<WordPlan> wplans;
        std::vector<uint32_t> row_word_idx;
        build_word_plans(s.masks, s.M, wplans, row_word_idx, st);
        for (uint32_t r = 0; r < s.M; ++r) {
            const RowValidation val = validate_row(&s.masks[size_t(r) * G],
                                                   &s.acts[size_t(r) * K]);
            ybad[r] = run_word_plan_row(
                ri, &s.masks[size_t(r) * G], &s.acts[size_t(r) * K],
                &s.ascs[size_t(r) * G], &ys[size_t(r) * N], wplans,
                &row_word_idx[size_t(r) * G], val);
        }
    }
    StepResult res;
    uint32_t bad = 0u;
    uint64_t sum = 0u;
    for (uint32_t r = 0; r < s.M; ++r) {
        bad |= ybad[r];
        for (uint32_t n = 0; n < N; ++n) {
            const uint32_t b = bits_of(ys[size_t(r) * N + n]);
            sum = (sum * 1099511628211ULL) ^ b;
        }
    }
    res.bad = bad;
    res.checksum = sum;
    return res;
}

// Compare candidate y bits and bad bits against baseline exact replay.
static bool compare_exact(const std::vector<float> &a,
                          const std::vector<uint8_t> &abad,
                          const std::vector<float> &b,
                          const std::vector<uint8_t> &bbad, uint32_t M,
                          std::string &why) {
    if (a.size() != b.size()) { why = "size"; return false; }
    for (uint32_t r = 0; r < M; ++r) {
        if (abad[r] != bbad[r]) {
            char buf[128];
            std::snprintf(buf, sizeof buf, "bad row %u: %u vs %u", r, abad[r], bbad[r]);
            why = buf;
            return false;
        }
        for (uint32_t n = 0; n < N; ++n) {
            const uint32_t x = bits_of(a[size_t(r) * N + n]);
            const uint32_t y = bits_of(b[size_t(r) * N + n]);
            if (x != y) {
                char buf[160];
                std::snprintf(buf, sizeof buf,
                              "y row %u n %u: %08x vs %08x", r, n, x, y);
                why = buf;
                return false;
            }
        }
    }
    return true;
}

struct DiffStats {
    uint64_t changed = 0;
    double max_abs = 0.0;
    bool nonfinite = false;
};

static DiffStats diff_fp32(const std::vector<float> &a,
                           const std::vector<float> &b, uint32_t M) {
    DiffStats d;
    for (size_t i = 0; i < size_t(M) * N; ++i) {
        const uint32_t x = bits_of(a[i]), y = bits_of(b[i]);
        if (x == y) continue;
        d.changed++;
        const float fx = float_of(x), fy = float_of(y);
        if (!std::isfinite(fx) || !std::isfinite(fy)) {
            d.nonfinite = true;
            continue;
        }
        const double da = std::fabs(double(fx) - double(fy));
        if (da > d.max_abs) d.max_abs = da;
    }
    return d;
}

// ------------------------- correctness / controls --------------------------
struct TestCtx {
    RecordInfo *ri = nullptr;
    int failures = 0;
    int checks = 0;
};

static void check(TestCtx &t, bool ok, const std::string &name,
                  const std::string &detail = "") {
    t.checks++;
    if (!ok) {
        t.failures++;
        std::printf("FAIL %s %s\n", name.c_str(), detail.c_str());
    }
}

static void test_exact_scenarios(TestCtx &t) {
    struct Item { const char *name; MaskKind kind; int density; uint64_t seed; };
    const Item items[] = {
        {"all_active", MaskKind::AllActive, 100, 4121},
        {"dead", MaskKind::Dead, 0, 4121},
        {"repeated_d50", MaskKind::Repeated, 50, 4121},
        {"one_bit_drift_d50", MaskKind::OneBitDrift, 50, 4121},
        {"unique_d50", MaskKind::Unique, 50, 4121},
        {"pairs_d50", MaskKind::Pairs, 50, 4121},
        {"ho_repeated_d25", MaskKind::Repeated, 25, 0x9e3779b97f4a7c15ULL ^ 4121ULL},
        {"ho_repeated_d75", MaskKind::Repeated, 75, 0x9e3779b97f4a7c15ULL ^ 4121ULL},
        {"ho_unique_d25", MaskKind::Unique, 25, 0x9e3779b97f4a7c15ULL ^ 4121ULL},
        {"ho_unique_d75", MaskKind::Unique, 75, 0x9e3779b97f4a7c15ULL ^ 4121ULL},
        {"ho_drift_d50", MaskKind::OneBitDrift, 50, 0x9e3779b97f4a7c15ULL ^ 4121ULL},
    };
    for (const auto &it : items) {
        for (uint32_t M : {1u, 2u, 4u, 8u}) {
            Scenario s = make_scenario(it.name, M, it.kind, it.density, it.seed);
            std::vector<float> yref;
            std::vector<uint8_t> bref;
            BuildStats st{};
            run_method(Method::Baseline, *t.ri, s, yref, bref, st);
            for (Method m : {Method::DirectCtz, Method::RowPlan, Method::SharedWhole,
                             Method::SharedWord, Method::SharedGrouped}) {
                std::vector<float> y;
                std::vector<uint8_t> b;
                BuildStats st2{};
                run_method(m, *t.ri, s, y, b, st2);
                std::string why;
                const bool ok = compare_exact(yref, bref, y, b, M, why);
                check(t, ok, std::string("parity_") + it.name + "_M" + std::to_string(M) +
                                 "_" + method_name(m), why);
            }
        }
    }
}

static void test_exceptional(TestCtx &t) {
    // Build sparse single-row scenarios.
    auto run_pair = [&](const Scenario &s, const char *name) {
        std::vector<float> yref;
        std::vector<uint8_t> bref;
        BuildStats st{};
        run_method(Method::Baseline, *t.ri, s, yref, bref, st);
        for (Method m : {Method::DirectCtz, Method::RowPlan, Method::SharedWhole,
                         Method::SharedWord, Method::SharedGrouped}) {
            std::vector<float> y;
            std::vector<uint8_t> b;
            BuildStats st2{};
            run_method(m, *t.ri, s, y, b, st2);
            std::string why;
            check(t, compare_exact(yref, bref, y, b, s.M, why),
                  std::string("exceptional_") + name + "_" + method_name(m), why);
        }
    };
    // 1) dead nonzero activation must still raise activity
    {
        Scenario s;
        s.name = "dead_nonzero_act";
        s.M = 1;
        s.masks.assign(G, 0u);
        s.acts.assign(K, 0.0f);
        s.ascs.assign(G, 1.0f);
        s.acts[0] = 1.0f;  // dead bit nonzero
        run_pair(s, "dead_nonzero_act");
        std::vector<float> y; std::vector<uint8_t> b; BuildStats st{};
        run_method(Method::Baseline, *t.ri, s, y, b, st);
        check(t, (b[0] & hm_nm::activity) != 0u, "dead_nonzero_act_flag");
    }
    // 2) invalid asc scale (zero / non-power-of-two / inf)
    {
        for (int variant = 0; variant < 3; ++variant) {
            Scenario s;
            s.name = "invalid_asc";
            s.M = 1;
            s.masks.assign(G, 0u);
            s.masks[0] = 1u;
            s.acts.assign(K, 0.0f);
            s.acts[0] = 1.0f;
            s.ascs.assign(G, 1.0f);
            if (variant == 0) s.ascs[0] = 0.0f;
            if (variant == 1) s.ascs[0] = float_of(0x3f800001u);
            if (variant == 2) s.ascs[0] = float_of(0x7f800000u);
            run_pair(s, ("invalid_asc" + std::to_string(variant)).c_str());
            std::vector<float> y; std::vector<uint8_t> b; BuildStats st{};
            run_method(Method::Baseline, *t.ri, s, y, b, st);
            check(t, (b[0] & hm_nm::scale) != 0u,
                  "invalid_asc_flag" + std::to_string(variant));
        }
    }
    // 3) weight scale 255 in record
    {
        Scenario s;
        s.name = "bad_weight_scale";
        s.M = 1;
        s.masks.assign(G, 0u);
        s.masks[0] = 1u;
        s.acts.assign(K, 0.0f);
        s.acts[0] = 1.0f;
        s.ascs.assign(G, 1.0f);
        const size_t off = 128u + 0u;  // group 0, row n=0 scale byte
        const uint8_t old = t.ri->rec[off];
        t.ri->rec[off] = 255u;
        run_pair(s, "bad_weight_scale");
        std::vector<float> y; std::vector<uint8_t> b; BuildStats st{};
        run_method(Method::Baseline, *t.ri, s, y, b, st);
        check(t, (b[0] & hm_nm::scale) != 0u, "bad_weight_scale_flag");
        t.ri->rec[off] = old;
    }
    // 4) preserve_zero tiny activation fallback parity
    {
        Scenario s;
        s.name = "preserve_zero";
        s.M = 2;
        s.masks.assign(size_t(2) * G, 0u);
        s.masks[0] = 1u;
        s.masks[1] = 3u;  // two live bits
        s.acts.assign(size_t(2) * K, 0.0f);
        s.ascs.assign(size_t(2) * G, 1.0f);
        s.acts[0] = float_of((24u << 23) | 0x123u);  // below 25<<23
        s.acts[K] = float_of((24u << 23) | 0x456u);
        s.acts[K + 1] = -float_of((25u << 23) - 1u);
        run_pair(s, "preserve_zero");
    }
    // 5) nonfinite result
    {
        Scenario s;
        s.name = "nonfinite_result";
        s.M = 1;
        s.masks.assign(G, 0u);
        s.masks[0] = 1u;
        s.acts.assign(K, 0.0f);
        s.acts[0] = 3.0e38f;
        s.ascs.assign(G, 1.0f);
        run_pair(s, "nonfinite_result");
    }
}

static void test_negative_controls(TestCtx &t, const RecordInfo &ri) {
    // Negative control A: ignore one mask bit during grouping, so one-bit-drift
    // row shares row0 plan and loses its extra live weight contribution.
    {
        Scenario s = make_scenario("neg_ignore_bit", 2, MaskKind::OneBitDrift,
                                   50, 4121);
        // Ensure row1 has an extra live bit vs row0 with nonzero act.
        bool okpos = s.drift_pos[1][0] >= 0;
        check(t, okpos, "neg_drift_pos");
        std::vector<float> yref; std::vector<uint8_t> bref; BuildStats st{};
        run_method(Method::Baseline, ri, s, yref, bref, st);
        // Faulty grouping: mask out the drift bit when hashing/comparing.
        const uint32_t dg = uint32_t(s.drift_pos[1][0]);
        const uint32_t dj = uint32_t(s.drift_pos[1][1]);
        std::vector<uint32_t> faulty = s.masks;
        faulty[size_t(1) * G + dg] &= ~(1u << dj);
        // Build shared plan from faulty key, but execute row1 with its real act
        // (act at drift bit is nonzero) and row0 plan (missing drift bit).
        std::vector<WholePlan> plans;
        std::vector<uint32_t> row_plan;
        BuildStats fst{};
        // Use row0's plan for both rows.
        build_whole_plans(faulty, 2, true, plans, row_plan, fst);
        // Force row1 to row0 plan if not grouped due to hash? faulty removes bit
        // so exact keys match row0; row_plan[1] must equal row_plan[0].
        check(t, row_plan[0] == row_plan[1], "neg_ignore_bit_grouped");
        std::vector<float> y(size_t(2) * N, float_of(0x7fc00001u));
        std::vector<uint8_t> b(2, 0u);
        for (uint32_t r = 0; r < 2; ++r) {
            RowValidation val = validate_row(&s.masks[size_t(r) * G],
                                             &s.acts[size_t(r) * K]);
            // Row1 is executed with row0's plan (missing drift bit), exact
            // activation/scale still row1's.
            b[r] = run_whole_plan_row(ri, &s.masks[size_t(r) * G],
                                      &s.acts[size_t(r) * K],
                                      &s.ascs[size_t(r) * G],
                                      &y[size_t(r) * N], plans[row_plan[r]], val);
        }
        DiffStats d = diff_fp32(yref, y, 2);
        char buf[160];
        std::snprintf(buf, sizeof buf, "changed=%llu max_abs=%.6g nonfinite=%d",
                      (unsigned long long)d.changed, d.max_abs, int(d.nonfinite));
        check(t, d.changed > 0u && !d.nonfinite,
              "neg_ignore_bit_changes_fp32", buf);
        std::printf("NEG ignore_bit: %s\n", buf);
    }
    // Negative control B: drop one live entry from a plan.
    {
        Scenario s = make_scenario("neg_drop_live", 1, MaskKind::Repeated,
                                   50, 4121);
        std::vector<float> yref; std::vector<uint8_t> bref; BuildStats st{};
        run_method(Method::Baseline, ri, s, yref, bref, st);
        std::vector<WholePlan> plans;
        std::vector<uint32_t> row_plan;
        BuildStats fst{};
        build_whole_plans(s.masks, 1, false, plans, row_plan, fst);
        // Drop the first live entry in the first nonempty group.
        bool dropped = false;
        for (uint32_t g = 0; g < G && !dropped; ++g) {
            if (plans[0].off[g] < plans[0].off[g + 1u]) {
                const uint32_t lo = plans[0].off[g], hi = plans[0].off[g + 1u];
                for (uint32_t e = lo + 1; e <= hi; ++e)
                    plans[0].js[e - 1] = plans[0].js[e];
                for (uint32_t gg = g + 1; gg <= G; ++gg) plans[0].off[gg]--;
                dropped = true;
            }
        }
        check(t, dropped, "neg_drop_live_dropped");
        RowValidation val = validate_row(s.masks.data(), s.acts.data());
        std::vector<float> y(size_t(N), float_of(0x7fc00001u));
        run_whole_plan_row(ri, s.masks.data(), s.acts.data(), s.ascs.data(),
                           y.data(), plans[0], val);
        DiffStats d = diff_fp32(yref, y, 1);
        char buf[160];
        std::snprintf(buf, sizeof buf, "changed=%llu max_abs=%.6g nonfinite=%d",
                      (unsigned long long)d.changed, d.max_abs, int(d.nonfinite));
        check(t, d.changed > 0u && !d.nonfinite, "neg_drop_live_changes_fp32", buf);
        std::printf("NEG drop_live: %s\n", buf);
    }
    // Negative control C: reuse row0 live activation/scale for matching row1.
    {
        Scenario s = make_scenario("neg_reuse_live", 2, MaskKind::Repeated,
                                   50, 4121);
        // Make row0/row1 scales and acts clearly distinct.
        for (uint32_t g = 0; g < G; ++g) {
            s.ascs[size_t(0) * G + g] = float_of(120u << 23);
            s.ascs[size_t(1) * G + g] = float_of(124u << 23);
        }
        for (uint32_t k = 0; k < K; ++k) {
            if (bits_of(s.acts[k]) & 0x7fffffffu)
                s.acts[size_t(1) * K + k] = s.acts[k] * 1.5f;
        }
        std::vector<float> yref; std::vector<uint8_t> bref; BuildStats st{};
        run_method(Method::Baseline, ri, s, yref, bref, st);
        std::vector<float> y(size_t(2) * N, float_of(0x7fc00001u));
        std::vector<uint8_t> b(2, 0u);
        RowValidation v0 = validate_row(s.masks.data(), s.acts.data());
        RowValidation v1 = validate_row(s.masks.data(), s.acts.data());
        // Faulty reuse: row1 uses row0 activation and row0 asc.
        std::vector<float> faulty_act(size_t(2) * K);
        std::memcpy(faulty_act.data(), s.acts.data(), sizeof(float) * K);
        std::memcpy(faulty_act.data() + K, s.acts.data(), sizeof(float) * K);
        std::vector<float> faulty_asc(size_t(2) * G);
        std::memcpy(faulty_asc.data(), s.ascs.data(), sizeof(float) * G);
        std::memcpy(faulty_asc.data() + G, s.ascs.data(), sizeof(float) * G);
        std::vector<WholePlan> plans;
        std::vector<uint32_t> row_plan;
        BuildStats fst{};
        build_whole_plans(s.masks, 2, true, plans, row_plan, fst);
        for (uint32_t r = 0; r < 2; ++r) {
            const RowValidation &vv = r == 0 ? v0 : v1;
            b[r] = run_whole_plan_row(ri, &s.masks[size_t(r) * G],
                                      &faulty_act[size_t(r) * K],
                                      &faulty_asc[size_t(r) * G],
                                      &y[size_t(r) * N], plans[row_plan[r]], vv);
        }
        DiffStats d = diff_fp32(yref, y, 2);
        char buf[160];
        std::snprintf(buf, sizeof buf, "changed=%llu max_abs=%.6g nonfinite=%d",
                      (unsigned long long)d.changed, d.max_abs, int(d.nonfinite));
        check(t, d.changed > 0u && !d.nonfinite,
              "neg_reuse_live_changes_fp32", buf);
        std::printf("NEG reuse_live: %s\n", buf);
    }
}

// ------------------------------- timing ------------------------------------
struct TimingRow {
    std::string scenario;
    uint32_t M = 0;
    double median_ms = 0.0, min_ms = 0.0, max_ms = 0.0;
    uint64_t checksum = 0u;
    uint32_t bad = 0u;
    WorkCounts work;
};

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv) {
    bool quick = (argc > 1 && std::string(argv[1]) == "--quick");
    std::printf("D201 W2 shared-plan prototype: N=%u K=%u G=%u seed=4121\n", N, K, G);
    std::printf("sizeof(WholePlan)=%zu sizeof(WordPlan)=%zu\n",
                sizeof(WholePlan), sizeof(WordPlan));
    RecordInfo ri = make_record(4121);
    std::printf("record_bytes=%zu ss=%u cs=%u stride=%u body=%llu\n",
                ri.rec.size(), ri.ss, ri.cs, ri.stride,
                (unsigned long long)ri.body_bytes);

    TestCtx t;
    t.ri = &ri;
    test_exact_scenarios(t);
    test_exceptional(t);
    test_negative_controls(t, ri);
    // invalidation tag test (without null RecordInfo call)
    {
        uint32_t ceid = 0, cever = 0;
        uint64_t cgen = 0;
        bool tag_valid = false;
        BuildStats st{};
        begin_step_cache(7u, 3u, 100u, true, ceid, cever, cgen, tag_valid, st);
        check(t, tag_valid && st.invalidations == 1u, "inval_first");
        begin_step_cache(7u, 3u, 100u, true, ceid, cever, cgen, tag_valid, st);
        check(t, st.invalidations == 2u, "inval_per_step");
        begin_step_cache(7u, 3u, 100u, false, ceid, cever, cgen, tag_valid, st);
        check(t, st.invalidations == 2u, "inval_persistent_same");
        begin_step_cache(8u, 3u, 100u, false, ceid, cever, cgen, tag_valid, st);
        check(t, st.invalidations == 3u, "inval_expert");
        begin_step_cache(8u, 4u, 100u, false, ceid, cever, cgen, tag_valid, st);
        check(t, st.invalidations == 4u, "inval_version");
        begin_step_cache(8u, 4u, 101u, false, ceid, cever, cgen, tag_valid, st);
        check(t, st.invalidations == 5u, "inval_generation");
    }
    std::printf("CORRECTNESS checks=%d failures=%d\n", t.checks, t.failures);
    if (t.failures) return 2;

    struct TItem {
        const char *name;
        MaskKind kind;
        int density;
        uint64_t seed;
        bool deliberate;
    };
    std::vector<TItem> timing_items = {
        {"all_active", MaskKind::AllActive, 100, 4121, true},
        {"dead", MaskKind::Dead, 0, 4121, true},
        {"repeated_d50", MaskKind::Repeated, 50, 4121, true},
        {"one_bit_drift_d50", MaskKind::OneBitDrift, 50, 4121, true},
        {"unique_d50", MaskKind::Unique, 50, 4121, true},
        {"ho_repeated_d25", MaskKind::Repeated, 25, 0x9e3779b97f4a7c15ULL ^ 4121ULL, false},
        {"ho_repeated_d75", MaskKind::Repeated, 75, 0x9e3779b97f4a7c15ULL ^ 4121ULL, false},
        {"ho_unique_d25", MaskKind::Unique, 25, 0x9e3779b97f4a7c15ULL ^ 4121ULL, false},
        {"ho_unique_d75", MaskKind::Unique, 75, 0x9e3779b97f4a7c15ULL ^ 4121ULL, false},
        {"ho_drift_d50", MaskKind::OneBitDrift, 50, 0x9e3779b97f4a7c15ULL ^ 4121ULL, false},
    };
    if (quick) timing_items.resize(4);
    const std::vector<Method> methods = {
        Method::Baseline, Method::DirectCtz, Method::RowPlan,
        Method::SharedWhole, Method::SharedWord, Method::SharedGrouped};
    const int reps = quick ? 2 : 5;
    std::printf("METHOD_TABLE scenario M method median_ms min_ms max_ms bad checksum\n");
    for (const auto &it : timing_items) {
        for (uint32_t M : {1u, 2u, 4u, 8u}) {
            Scenario s = make_scenario(it.name, M, it.kind, it.density, it.seed);
            std::vector<float> yref;
            std::vector<uint8_t> bref;
            BuildStats bst{};
            run_method(Method::Baseline, ri, s, yref, bref, bst);
            // warmup + parity for every method
            std::vector<std::vector<double>> times(methods.size());
            for (size_t mi = 0; mi < methods.size(); ++mi) {
                std::vector<float> y;
                std::vector<uint8_t> b;
                BuildStats st{};
                StepResult r = run_method(methods[mi], ri, s, y, b, st);
                std::string why;
                if (!compare_exact(yref, bref, y, b, M, why)) {
                    std::printf("TIMING PARITY FAIL %s M%u %s %s\n", it.name, M,
                                method_name(methods[mi]), why.c_str());
                    return 3;
                }
                (void)r;
            }
            // Interleaved measured runs.
            for (int rep = 0; rep < reps; ++rep) {
                for (size_t mi = 0; mi < methods.size(); ++mi) {
                    std::vector<float> y;
                    std::vector<uint8_t> b;
                    BuildStats st{};
                    const double t0 = now_ms();
                    StepResult r = run_method(methods[mi], ri, s, y, b, st);
                    const double t1 = now_ms();
                    (void)r;
                    times[mi].push_back(t1 - t0);
                }
            }
            for (size_t mi = 0; mi < methods.size(); ++mi) {
                auto v = times[mi];
                std::sort(v.begin(), v.end());
                const double med = v[v.size() / 2];
                const double mn = v.front();
                const double mx = v.back();
                std::vector<float> y;
                std::vector<uint8_t> b;
                BuildStats st{};
                StepResult r = run_method(methods[mi], ri, s, y, b, st);
                WorkCounts wc;
                if (methods[mi] == Method::Baseline) {
                    wc = counts_baseline(s);
                } else if (methods[mi] == Method::DirectCtz) {
                    wc = counts_ctz(s);
                } else {
                    wc = counts_plan(s, methods[mi] == Method::SharedWord,
                                     methods[mi] == Method::SharedGrouped, st);
                }
                std::printf("METHOD %s %u %s %.4f %.4f %.4f %u %llu\n",
                            it.name, M, method_name(methods[mi]), med, mn, mx,
                            r.bad, (unsigned long long)r.checksum);
                std::printf("WORK %s %u %s bit_dec=%llu act_loads=%llu "
                            "mask_loads=%llu nibble_bytes=%llu scale_bytes=%llu "
                            "asc_bytes=%llu plan_entries=%llu plan_meta=%llu "
                            "val_checks=%llu lookup_words=%llu lookup_cmp=%llu "
                            "create_words=%llu create_entries=%llu inval=%llu "
                            "unique=%llu plan_peak=%llu\n",
                            it.name, M, method_name(methods[mi]),
                            (unsigned long long)wc.mask_bit_decisions,
                            (unsigned long long)wc.act_loads_logical,
                            (unsigned long long)wc.mask_word_loads_logical,
                            (unsigned long long)wc.weight_nibble_bytes,
                            (unsigned long long)wc.weight_scale_bytes,
                            (unsigned long long)wc.asc_bytes,
                            (unsigned long long)wc.plan_entry_reads,
                            (unsigned long long)wc.plan_metadata_reads,
                            (unsigned long long)wc.validation_bit_checks,
                            (unsigned long long)wc.lookup_words,
                            (unsigned long long)wc.lookup_compares,
                            (unsigned long long)wc.create_mask_words,
                            (unsigned long long)wc.create_entries,
                            (unsigned long long)wc.invalidation_events,
                            (unsigned long long)wc.unique_plans,
                            (unsigned long long)wc.plan_peak_bytes);
            }
        }
    }
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    std::printf("PEAK_RSS_KIB %ld\n", ru.ru_maxrss);
    std::printf("DONE failures=%d\n", t.failures);
    return 0;
}
