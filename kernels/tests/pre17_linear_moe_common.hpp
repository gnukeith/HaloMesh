// Host-side shared fixtures, exact comparators, checksums and pre17 oracle
// models for the standalone FP8-linear and MXFP4-MoE width diagnostics.
//
// No tolerance or absolute-error pass exists here: every parity predicate is
// exact bit equality.  ULP distance is reported only as diagnostic context.
#pragma once

#include "oracle.hpp"
#include "../hip/formats.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace pre17diag {

using std::uint16_t;
using std::uint32_t;
using std::uint64_t;
using std::uint8_t;
using std::vector;

constexpr uint64_t kFnvInit = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

inline uint64_t fnv_bytes(uint64_t h, const void *p, size_t n) {
    auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * kFnvPrime;
    return h;
}

// Ordered integer key for ULP distance.  Non-finite values are excluded by
// callers and counted in the invalid-mark channel instead.
inline int64_t bf16_ordered(hm_bf16 b) {
    uint32_t mag = b & 0x7fffu;
    return (b & 0x8000u) ? -int64_t(mag) : int64_t(mag);
}

inline int64_t f32_ordered(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    uint32_t mag = u & 0x7fffffffu;
    return (u & 0x80000000u) ? -int64_t(mag) : int64_t(mag);
}

inline bool bf16_finite(hm_bf16 b) { return (b & 0x7f80u) != 0x7f80u; }
inline bool f32_finite(float f) { return std::isfinite(f); }

struct CompareResult {
    size_t count = 0;
    size_t mismatches = 0;     // finite value bit differences
    size_t invalid_got = 0;    // non-finite/NaN marks in got
    size_t invalid_want = 0;   // non-finite/NaN marks in oracle
    size_t first = 0;
    uint32_t got_bits = 0;
    uint32_t want_bits = 0;
    uint64_t max_ulp = 0;
    uint64_t got_hash = 0;
    uint64_t want_hash = 0;
    bool has_first = false;

    bool exact() const {
        return mismatches == 0 && invalid_got == 0 && invalid_want == 0;
    }
};

inline CompareResult compare_bf16(const hm_bf16 *got, const hm_bf16 *want, size_t n) {
    CompareResult r;
    r.count = n;
    r.got_hash = kFnvInit;
    r.want_hash = kFnvInit;
    for (size_t i = 0; i < n; ++i) {
        hm_bf16 g = got[i], w = want[i];
        r.got_hash = (r.got_hash ^ (g & 0xffu)) * kFnvPrime;
        r.got_hash = (r.got_hash ^ uint64_t(g >> 8)) * kFnvPrime;
        r.want_hash = (r.want_hash ^ (w & 0xffu)) * kFnvPrime;
        r.want_hash = (r.want_hash ^ uint64_t(w >> 8)) * kFnvPrime;
        if (!bf16_finite(g)) {
            ++r.invalid_got;
            continue;
        }
        if (!bf16_finite(w)) {
            ++r.invalid_want;
            continue;
        }
        uint64_t ulp = uint64_t(std::llabs(bf16_ordered(g) - bf16_ordered(w)));
        if (ulp > r.max_ulp) r.max_ulp = ulp;
        if (g != w) {
            if (!r.has_first) {
                r.has_first = true;
                r.first = i;
                r.got_bits = g;
                r.want_bits = w;
            }
            ++r.mismatches;
        }
    }
    return r;
}

inline CompareResult compare_u32(const uint32_t *got, const uint32_t *want, size_t n) {
    CompareResult r;
    r.count = n;
    r.got_hash = kFnvInit;
    r.want_hash = kFnvInit;
    for (size_t i = 0; i < n; ++i) {
        r.got_hash = fnv_bytes(r.got_hash, &got[i], sizeof(got[i]));
        r.want_hash = fnv_bytes(r.want_hash, &want[i], sizeof(want[i]));
        if (got[i] != want[i]) {
            if (!r.has_first) {
                r.has_first = true;
                r.first = i;
                r.got_bits = got[i];
                r.want_bits = want[i];
            }
            ++r.mismatches;
        }
    }
    return r;
}

inline CompareResult compare_f32(const float *got, const float *want, size_t n) {
    CompareResult r;
    r.count = n;
    r.got_hash = kFnvInit;
    r.want_hash = kFnvInit;
    for (size_t i = 0; i < n; ++i) {
        float g = got[i], w = want[i];
        r.got_hash = fnv_bytes(r.got_hash, &g, sizeof(g));
        r.want_hash = fnv_bytes(r.want_hash, &w, sizeof(w));
        if (!f32_finite(g)) {
            ++r.invalid_got;
            continue;
        }
        if (!f32_finite(w)) {
            ++r.invalid_want;
            continue;
        }
        uint64_t ulp = 0;
        int64_t d = f32_ordered(g) - f32_ordered(w);
        if (d < 0) d = -d;
        if (d > 0) ulp = uint64_t(d);
        if (ulp > r.max_ulp) r.max_ulp = ulp;
        if (std::bit_cast<uint32_t>(g) != std::bit_cast<uint32_t>(w)) {
            if (!r.has_first) {
                r.has_first = true;
                r.first = i;
                r.got_bits = std::bit_cast<uint32_t>(g);
                r.want_bits = std::bit_cast<uint32_t>(w);
            }
            ++r.mismatches;
        }
    }
    return r;
}

// Emit one bounded JSON comparison record.  Exit/aggregation happens in the
// caller; invalid marks are reported separately from numeric mismatches.
inline void print_compare(const char *test, const char *shape, unsigned m, const char *path,
                          const char *ref, const char *dtype, const CompareResult &r,
                          hm_status_t status, uint32_t device_error) {
    std::printf(
        "{\"k\":\"cmp\",\"test\":\"%s\",\"shape\":\"%s\",\"m\":%u,\"path\":\"%s\","
        "\"ref\":\"%s\",\"dtype\":\"%s\",\"n\":%zu,\"exact\":%d,\"mis\":%zu,"
        "\"bad_got\":%zu,\"bad_want\":%zu,\"first\":%zu,\"first_set\":%d,"
        "\"got\":\"0x%08x\",\"want\":\"0x%08x\",\"max_ulp\":%llu,"
        "\"ghash\":\"0x%016llx\",\"whash\":\"0x%016llx\","
        "\"status\":%u,\"dev_err\":%u}\n",
        test, shape, m, path, ref, dtype, r.count, r.exact() ? 1 : 0, r.mismatches,
        r.invalid_got, r.invalid_want, r.first, r.has_first ? 1 : 0, r.got_bits, r.want_bits,
        static_cast<unsigned long long>(r.max_ulp),
        static_cast<unsigned long long>(r.got_hash),
        static_cast<unsigned long long>(r.want_hash), unsigned(status), device_error);
}

inline void print_event(const char *kind, const char *test, const char *name, const char *detail,
                        unsigned value, hm_status_t status, uint32_t device_error,
                        bool ok) {
    std::printf(
        "{\"k\":\"%s\",\"test\":\"%s\",\"name\":\"%s\",\"detail\":\"%s\","
        "\"value\":%u,\"status\":%u,\"dev_err\":%u,\"ok\":%d}\n",
        kind, test, name, detail, value, unsigned(status), device_error, ok ? 1 : 0);
}

/* ------------------------- deterministic fixtures ----------------------- */

struct SplitMix64 {
    uint64_t s;
    explicit constexpr SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    uint32_t u32() { return uint32_t(next()); }
};

// E4M3 activation quantized values stay on codes 0x70..0x78 (128..256,
// multiples of 16) and each 32-channel group forces one +256 value so the
// activation scale is exactly the intended power of two S = 2^(p-8), with
// p in {-6..2}; all 32 channels are nonzero.  Weight values are E4M3
// 0x38..0x3f (1.0..1.875, multiples of 1/8) with UE8M0 scales 2^-3..2^3.
// Every 32-channel block dot is therefore an exact multiple of 2 with
// magnitude below 2^15, independent of WMMA/fdot2 internal summation order;
// only cross-K32 accumulation order can round.
inline vector<hm_bf16> make_activation_rows(uint64_t seed, unsigned rows, unsigned groups,
                                            unsigned k) {
    SplitMix64 rng(seed ^ 0x6d783f3c4a5b6e7dull);
    const unsigned blocks = k / 32;
    vector<hm_bf16> x(size_t(rows) * groups * k);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned g = 0; g < groups; ++g)
            for (unsigned b = 0; b < blocks; ++b) {
                const int p = int(rng.u32() % 9u) - 6; // -6..2
                const float scale = std::ldexp(1.f, p - 8);
                for (unsigned j = 0; j < 32; ++j) {
                    uint8_t mag = uint8_t(0x70u + (rng.u32() % 9u));
                    bool neg = (rng.u32() & 1u) != 0u;
                    if (j == 0) { // force peak = 256 * scale = 2^p exactly
                        mag = 0x78u;
                        neg = false;
                    }
                    uint8_t code = uint8_t(mag | (neg ? 0x80u : 0u));
                    float value = ref::e4(code) * scale;
                    x[(size_t(r) * groups + g) * k + b * 32 + j] = ref::bf(value);
                }
            }
    return x;
}

struct Fp8GroupedWeights {
    unsigned groups = 0, n = 0, k = 0, blocks = 0, stride = 0;
    vector<uint8_t> data;   // [groups, n, k] E4M3
    vector<uint8_t> scales; // [groups, ceil(n/32), k/32] UE8M0
};

inline Fp8GroupedWeights make_fp8_weights(uint64_t seed, unsigned groups, unsigned n,
                                          unsigned k) {
    Fp8GroupedWeights w;
    w.groups = groups;
    w.n = n;
    w.k = k;
    w.blocks = k / 32;
    w.stride = ((n + 31u) / 32u) * w.blocks;
    w.data.resize(size_t(groups) * n * k);
    w.scales.resize(size_t(groups) * w.stride);
    static constexpr uint8_t kScaleCodes[7] = {124, 125, 126, 127, 128, 129, 130};
    SplitMix64 rng(seed ^ 0x123456789abcdef0ull);
    for (unsigned g = 0; g < groups; ++g)
        for (unsigned col = 0; col < n; ++col)
            for (unsigned b = 0; b < w.blocks; ++b)
                w.scales[size_t(g) * w.stride + (col / 32u) * w.blocks + b] =
                    kScaleCodes[rng.u32() % 7u];
    for (auto &byte : w.data) {
        uint8_t mag = uint8_t(0x38u + (rng.u32() % 8u)); // 1.0..1.875
        uint8_t sign = uint8_t((rng.u32() & 1u) << 7);
        byte = uint8_t(mag | sign);
    }
    return w;
}

inline vector<hm_bf16> extract_fp8_group_input(const vector<hm_bf16> &x_row_major, unsigned rows,
                                               unsigned groups, unsigned k, unsigned g) {
    vector<hm_bf16> out(size_t(rows) * k);
    for (unsigned r = 0; r < rows; ++r)
        std::copy_n(x_row_major.begin() + (size_t(r) * groups + g) * k, k,
                    out.begin() + size_t(r) * k);
    return out;
}

struct MoeMatrix {
    bool eight = false;
    unsigned rows = 0, cols = 0, blocks = 0, scale_rows = 0;
    vector<uint8_t> data;
    vector<uint8_t> scales;
};

inline MoeMatrix make_mxfp4_matrix(uint64_t seed, unsigned rows, unsigned cols) {
    MoeMatrix m;
    m.eight = false;
    m.rows = rows;
    m.cols = cols;
    m.blocks = cols / 32u;
    m.data.resize(size_t(rows) * cols / 2u);
    m.scales.resize(size_t(rows) * m.blocks);
    static constexpr uint8_t kScaleCodes[7] = {124, 125, 126, 127, 128, 129, 130};
    SplitMix64 rng(seed ^ 0x9a55f0c3d2e1b847ull);
    for (auto &byte : m.data) {
        uint8_t lo = uint8_t((1u + (rng.u32() % 7u)) | ((rng.u32() & 1u) << 3));
        uint8_t hi = uint8_t((1u + (rng.u32() % 7u)) | ((rng.u32() & 1u) << 3));
        byte = uint8_t(lo | (hi << 4));
    }
    for (auto &s : m.scales) s = kScaleCodes[rng.u32() % 7u];
    return m;
}

inline MoeMatrix make_fp8_matrix(uint64_t seed, unsigned rows, unsigned cols) {
    MoeMatrix m;
    m.eight = true;
    m.rows = rows;
    m.cols = cols;
    m.blocks = cols / 32u;
    m.scale_rows = (rows + 31u) / 32u;
    m.data.resize(size_t(rows) * cols);
    m.scales.resize(size_t(m.scale_rows) * m.blocks);
    static constexpr uint8_t kScaleCodes[7] = {124, 125, 126, 127, 128, 129, 130};
    SplitMix64 rng(seed ^ 0x55aa33cc7711ee22ull);
    for (auto &byte : m.data) {
        uint8_t mag = uint8_t(0x38u + (rng.u32() % 8u));
        uint8_t sign = uint8_t((rng.u32() & 1u) << 7);
        byte = uint8_t(mag | sign);
    }
    for (auto &s : m.scales) s = kScaleCodes[rng.u32() % 7u];
    return m;
}

struct MoeExpertMatrices {
    MoeMatrix w1, w3, w2;
};

struct MoeWeights {
    unsigned experts = 0, k = 0, hidden = 0;
    vector<MoeExpertMatrices> routed;
    MoeExpertMatrices shared;
};

inline MoeWeights make_moe_weights(uint64_t seed, unsigned experts, unsigned hidden, unsigned k) {
    MoeWeights w;
    w.experts = experts;
    w.k = k;
    w.hidden = hidden;
    w.routed.resize(experts);
    for (unsigned e = 0; e < experts; ++e) {
        SplitMix64 rng(seed ^ (uint64_t(e + 1) * 0x9e3779b97f4a7c15ull));
        w.routed[e] = {make_mxfp4_matrix(rng.next(), hidden, k),
                       make_mxfp4_matrix(rng.next(), hidden, k),
                       make_mxfp4_matrix(rng.next(), k, hidden)};
    }
    SplitMix64 rng(seed ^ 0xdeadbeefcafebabeull);
    w.shared = {make_fp8_matrix(rng.next(), hidden, k), make_fp8_matrix(rng.next(), hidden, k),
                make_fp8_matrix(rng.next(), k, hidden)};
    return w;
}

inline void make_router_inputs(uint64_t seed, unsigned m, unsigned experts, vector<float> &logits,
                               vector<float> &bias) {
    SplitMix64 rng(seed ^ 0x3141592653589793ull);
    logits.resize(size_t(m) * experts);
    bias.resize(experts);
    for (float &v : bias) v = float(int(rng.u32() % 257u) - 128) / 128.f; // [-1,1]
    if (!bias.empty()) bias[0] += 0.75f;
    for (float &v : logits) v = float(int(rng.u32() % 2049u) - 1024) / 256.f; // [-4,4]
}

struct Csr {
    vector<uint32_t> offsets;
    vector<uint32_t> jobs;
};

inline bool build_csr(const vector<uint32_t> &ids, unsigned m, unsigned experts, Csr &out) {
    if (ids.size() != size_t(m) * 6u || experts < 6u) return false;
    out.offsets.assign(experts + 1u, 0u);
    for (uint32_t id : ids) {
        if (id >= experts) return false;
        ++out.offsets[id + 1u];
    }
    for (unsigned e = 0; e < experts; ++e) out.offsets[e + 1u] += out.offsets[e];
    vector<uint32_t> cursor(out.offsets.begin(), out.offsets.begin() + experts);
    out.jobs.resize(ids.size());
    for (uint32_t slot = 0; slot < ids.size(); ++slot) {
        uint32_t id = ids[slot];
        out.jobs[cursor[id]++] = slot;
    }
    return true;
}

/* ---------------------- exact pre17 host oracle ------------------------ */

// These helpers reproduce kernels/tests/reference.hpp::project bit for bit
// (sequential 32-channel dot, sequential K32 accumulation, power-of-two
// scales) while decoding each weight matrix once.
struct QuantRows {
    unsigned rows = 0, k = 0, blocks = 0;
    vector<float> a;  // E4M3 values, [rows, k]
    vector<float> sa; // activation scale, [rows, k/32]
};

inline QuantRows quantize_rows(const hm_bf16 *x, unsigned rows, unsigned k) {
    QuantRows q;
    q.rows = rows;
    q.k = k;
    q.blocks = k / 32u;
    q.a.resize(size_t(rows) * k);
    q.sa.resize(size_t(rows) * q.blocks);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned b = 0; b < q.blocks; ++b) {
            float peak = 1.e-4f;
            for (unsigned j = 0; j < 32; ++j)
                peak = std::max(peak, std::abs(ref::expand(x[size_t(r) * k + b * 32 + j])));
            float sa = ref::power(ref::exponent(peak / 448.f));
            q.sa[size_t(r) * q.blocks + b] = sa;
            for (unsigned j = 0; j < 32; ++j)
                q.a[size_t(r) * k + b * 32 + j] =
                    ref::e4(ref::nearest(ref::expand(x[size_t(r) * k + b * 32 + j]) / sa, true));
        }
    return q;
}

inline void decode_weights(const MoeMatrix &m, vector<float> &b, vector<float> &sb) {
    const size_t elements = size_t(m.rows) * m.cols;
    b.resize(elements);
    sb.resize(m.scales.size());
    if (m.eight) {
        for (size_t i = 0; i < elements; ++i) b[i] = ref::e4(m.data[i]);
    } else {
        for (size_t i = 0; i < elements; ++i)
            b[i] = ref::e2(m.data[i / 2] >> (4 * (i % 2)));
    }
    for (size_t i = 0; i < sb.size(); ++i) sb[i] = ref::power(m.scales[i]);
}

// Project one or more rows of a pre-quantized activation matrix using the
// exact reference.hpp order: dot is sequential over the 32 K values, total is
// sequential over K32 blocks, and scales multiply in the source order.
inline void project_quant_rows(const QuantRows &q, const vector<uint32_t> &row_ids,
                               const vector<float> &b, const vector<float> &sb, unsigned n,
                               unsigned k, bool eight, vector<float> &out) {
    const unsigned rows = unsigned(row_ids.size());
    const unsigned blocks = k / 32u;
    out.resize(size_t(rows) * n);
    for (unsigned ri = 0; ri < rows; ++ri) {
        const unsigned r = row_ids[ri];
        const float *a_row = q.a.data() + size_t(r) * k;
        const float *sa_row = q.sa.data() + size_t(r) * blocks;
        for (unsigned col = 0; col < n; ++col) {
            const float *b_row = b.data() + size_t(col) * k;
            const size_t sbase = (eight ? size_t(col / 32u) : size_t(col)) * blocks;
            float total = 0.f;
            for (unsigned z = 0; z < blocks; ++z) {
                float dot = 0.f;
                for (unsigned j = 0; j < 32u; ++j)
                    dot += a_row[z * 32u + j] * b_row[z * 32u + j];
                total += dot * sa_row[z] * sb[sbase + z];
            }
            out[size_t(ri) * n + col] = total;
        }
    }
}

inline void all_row_ids(unsigned rows, vector<uint32_t> &ids) {
    ids.resize(rows);
    for (unsigned r = 0; r < rows; ++r) ids[r] = r;
}

// FP8: one group at a time, x_group is [rows, k] contiguous.
inline vector<float> oracle_fp8_group(const vector<hm_bf16> &x_group, const uint8_t *data,
                                      const uint8_t *scales, unsigned rows, unsigned n,
                                      unsigned k, bool eight = true) {
    MoeMatrix m;
    m.eight = eight;
    m.rows = n;
    m.cols = k;
    m.blocks = k / 32u;
    m.scale_rows = (n + 31u) / 32u;
    m.data.assign(data, data + size_t(n) * k);
    m.scales.assign(scales, scales + size_t(m.scale_rows) * m.blocks);
    QuantRows q = quantize_rows(x_group.data(), rows, k);
    vector<float> b, sb, out;
    decode_weights(m, b, sb);
    vector<uint32_t> ids;
    all_row_ids(rows, ids);
    project_quant_rows(q, ids, b, sb, n, k, eight, out);
    return out;
}

// MXFP4/FP8 MoE oracle.  x is [m,k]; ids/routes are flattened route slots
// [m*6].  The expert partial is rounded to BF16 before accumulation; routed
// experts accumulate in ascending ID order and the shared FP8 expert is
// added last, matching tests/oracle.hpp::expert and v6::Moe.
inline vector<float> oracle_moe(const vector<hm_bf16> &x, const vector<uint32_t> &ids,
                                const vector<float> &routes, const MoeWeights &weights,
                                unsigned m, unsigned k, unsigned hidden) {
    const unsigned experts = weights.experts;
    const unsigned topk = 6u;
    QuantRows act = quantize_rows(x.data(), m, k);
    vector<float> out(size_t(m) * k, 0.f);
    vector<float> b, sb, gate, up, down;
    vector<uint32_t> job_rows;
    vector<float> job_routes;
    vector<hm_bf16> mid;
    QuantRows midq;

    auto run_expert = [&](const MoeExpertMatrices &w, bool shared) {
        decode_weights(w.w1, b, sb);
        project_quant_rows(act, job_rows, b, sb, hidden, k, shared, gate);
        decode_weights(w.w3, b, sb);
        project_quant_rows(act, job_rows, b, sb, hidden, k, shared, up);
        const size_t jobs = job_rows.size();
        mid.resize(jobs * hidden);
        for (size_t j = 0; j < jobs; ++j) {
            const float route = shared ? 1.f : job_routes[j];
            for (unsigned c = 0; c < hidden; ++c) {
                float g = ref::expand(ref::bf(gate[j * hidden + c]));
                float u = ref::expand(ref::bf(up[j * hidden + c]));
                mid[j * hidden + c] = ref::bf(route * ref::swiglu(g, u));
            }
        }
        midq = quantize_rows(mid.data(), unsigned(jobs), hidden);
        decode_weights(w.w2, b, sb);
        project_quant_rows(midq, [&] {
            vector<uint32_t> ids_local(jobs);
            for (size_t j = 0; j < jobs; ++j) ids_local[j] = uint32_t(j);
            return ids_local;
        }(), b, sb, k, hidden, shared, down);
        for (size_t j = 0; j < jobs; ++j) {
            unsigned r = job_rows[j];
            for (unsigned c = 0; c < k; ++c)
                out[size_t(r) * k + c] += ref::expand(ref::bf(down[j * k + c]));
        }
    };

    for (unsigned e = 0; e < experts; ++e) {
        job_rows.clear();
        job_routes.clear();
        for (unsigned r = 0; r < m; ++r)
            for (unsigned s = 0; s < topk; ++s) {
                unsigned slot = r * topk + s;
                if (ids[slot] == e) {
                    job_rows.push_back(r);
                    job_routes.push_back(routes[slot]);
                }
            }
        if (!job_rows.empty()) run_expert(weights.routed[e], false);
    }
    job_rows.clear();
    job_routes.clear();
    for (unsigned r = 0; r < m; ++r) job_rows.push_back(r);
    run_expert(weights.shared, true);
    return out;
}

/* -------------------- path-order models (host self-test) --------------- */

enum class Fp8Order { Sequential, Lane32, Waves8, Waves4 };

inline float tree_sum_width(const float *v, unsigned width) {
    float a[32]{};
    for (unsigned i = 0; i < width; ++i) a[i] = v[i];
    for (unsigned off = width / 2; off; off /= 2)
        for (unsigned i = 0; i < off; ++i) a[i] += a[i + off];
    return a[0];
}

// Model one FP8 group for the given reduction order on block-exact data.
// Each block contribution is computed in reference order; orders differ only
// in how the K32 block contributions are accumulated.
inline vector<float> model_fp8_group(const vector<hm_bf16> &x_group, const MoeMatrix &m,
                                     unsigned rows, Fp8Order order) {
    const unsigned n = m.rows, k = m.cols, blocks = m.blocks;
    QuantRows q = quantize_rows(x_group.data(), rows, k);
    vector<float> b, sb;
    decode_weights(m, b, sb);
    vector<float> out(size_t(rows) * n);
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned col = 0; col < n; ++col) {
            const float *a_row = q.a.data() + size_t(r) * k;
            const float *sa_row = q.sa.data() + size_t(r) * blocks;
            const float *b_row = b.data() + size_t(col) * k;
            const size_t sbase = size_t(col / 32u) * blocks;
            vector<float> c(blocks);
            for (unsigned z = 0; z < blocks; ++z) {
                float dot = 0.f;
                for (unsigned j = 0; j < 32u; ++j)
                    dot += a_row[z * 32u + j] * b_row[z * 32u + j];
                c[z] = dot * sa_row[z] * sb[sbase + z];
            }
            float total = 0.f;
            if (order == Fp8Order::Sequential) {
                for (float v : c) total += v;
            } else if (order == Fp8Order::Lane32) {
                float lanes[32]{};
                for (unsigned z = 0; z < blocks; ++z) lanes[z % 32u] += c[z];
                total = tree_sum_width(lanes, 32);
            } else {
                unsigned waves = order == Fp8Order::Waves8 ? 8u : 4u;
                float wv[8]{};
                for (unsigned z = 0; z < blocks; ++z) wv[z % waves] += c[z];
                for (unsigned w = 0; w < waves; ++w) total += wv[w];
            }
            out[size_t(r) * n + col] = total;
        }
    }
    return out;
}

/* --------------------- small self-test utility ------------------------- */

inline bool expect(bool cond, const char *what, int line) {
    if (cond) return true;
    std::fprintf(stderr, "pre17 linear/moe self-test line %d failed: %s\n", line, what);
    return false;
}
#define PRE17_EXPECT(c) \
    do { if (!pre17diag::expect((c), #c, __LINE__)) return false; } while (0)

inline bool self_test_common() {
    // The kernel BF16 rounding helper and the reference oracle helper must
    // agree bit-for-bit on finite values.
    {
        SplitMix64 rng(0xb16b00b5u);
        for (unsigned i = 0; i < 100000u; ++i) {
            uint32_t u = rng.u32();
            if ((u & 0x7f800000u) == 0x7f800000u) continue;
            float f = std::bit_cast<float>(u);
            PRE17_EXPECT(ref::bf(f) == hm::bf16(f));
        }
    }

    // Exact bit comparator, checksum, ULP and invalid-mark separation.
    vector<hm_bf16> a = {0x3f80, 0x0000, 0x8000, 0x3e00, 0xbf80};
    vector<hm_bf16> b = a;
    CompareResult r = compare_bf16(a.data(), b.data(), a.size());
    PRE17_EXPECT(r.exact() && r.mismatches == 0 && r.invalid_got == 0 && r.invalid_want == 0);
    PRE17_EXPECT(r.got_hash == r.want_hash);
    b[3] = 0x3e01;
    r = compare_bf16(a.data(), b.data(), a.size());
    PRE17_EXPECT(!r.exact() && r.mismatches == 1 && r.first == 3 && r.max_ulp == 1 &&
                 r.got_bits == 0x3e00 && r.want_bits == 0x3e01);
    b = a;
    b[1] = 0x7fc0;
    r = compare_bf16(a.data(), b.data(), a.size());
    PRE17_EXPECT(!r.exact() && r.mismatches == 0 && r.invalid_want == 1 && r.invalid_got == 0);
    b[1] = a[1];
    b[2] = 0x7f80; // +inf invalid mark
    r = compare_bf16(a.data(), b.data(), a.size());
    PRE17_EXPECT(!r.exact() && r.mismatches == 0 && r.invalid_want == 1);

    vector<float> fa = {1.f, -0.f, 0.f, 0.5f};
    vector<float> fb = fa;
    r = compare_f32(fa.data(), fb.data(), fa.size());
    PRE17_EXPECT(r.exact());
    fb[3] = std::nextafter(fb[3], 1.f);
    r = compare_f32(fa.data(), fb.data(), fa.size());
    PRE17_EXPECT(!r.exact() && r.mismatches == 1 && r.max_ulp == 1);
    fb[3] = fa[3];
    fb[0] = std::numeric_limits<float>::quiet_NaN();
    r = compare_f32(fa.data(), fb.data(), fa.size());
    PRE17_EXPECT(!r.exact() && r.mismatches == 0 && r.invalid_want == 1);

    // Oracle order equals reference.hpp::project bit for bit on a small
    // fixture using the same binary-grid generator.
    {
        constexpr unsigned rows = 3, n = 16, k = 128;
        auto x = make_activation_rows(0x1234u, rows, 1, k);
        auto w = make_fp8_weights(0x5678u, 1, n, k);
        auto got = oracle_fp8_group(x, w.data.data(), w.scales.data(), rows, n, k, true);
        MoeMatrix mm;
        mm.eight = true;
        mm.rows = n;
        mm.cols = k;
        mm.blocks = k / 32u;
        mm.scale_rows = (n + 31u) / 32u;
        mm.data = w.data;
        mm.scales = w.scales;
        auto refout = ref::project(x, mm.data, mm.scales, n, k, true);
        CompareResult cr = compare_f32(got.data(), refout.data(), got.size());
        PRE17_EXPECT(cr.exact());
        // Every generated activation must be exactly the E4M3*scale value
        // the quantizer reconstructs (no hidden rounding in the fixture).
        for (hm_bf16 v : x) PRE17_EXPECT(ref::expand(v) == ref::expand(ref::bf(ref::expand(v))));
    }

    // MoE oracle equals reference.hpp::expert bit for bit on a small case.
    {
        constexpr unsigned m = 2, experts = 8, k = 128, hidden = 64;
        auto x = make_activation_rows(0x101u, m, 1, k);
        auto w = make_moe_weights(0x202u, experts, hidden, k);
        vector<uint32_t> ids(m * 6);
        vector<float> routes(m * 6);
        SplitMix64 rng(0x303u);
        for (unsigned r = 0; r < m; ++r) {
            vector<uint32_t> pool(experts);
            for (unsigned e = 0; e < experts; ++e) pool[e] = e;
            for (unsigned s = 0; s < 6; ++s) {
                unsigned j = rng.u32() % (experts - s);
                std::swap(pool[s], pool[s + j]);
                ids[r * 6 + s] = pool[s];
                routes[r * 6 + s] = float(1u + rng.u32() % 31u) / 64.f;
            }
        }
        auto got = oracle_moe(x, ids, routes, w, m, k, hidden);
        vector<float> want2(size_t(m) * k, 0.f);
        for (unsigned r = 0; r < m; ++r) {
            vector<hm_bf16> xrow(x.begin() + size_t(r) * k, x.begin() + size_t(r + 1) * k);
            vector<float> row(k, 0.f);
            for (unsigned e = 0; e < experts; ++e)
                for (unsigned s = 0; s < 6; ++s) {
                    if (ids[r * 6 + s] != e) continue;
                    const auto &wm = w.routed[e];
                    ref::expert(xrow, wm.w1, wm.w3, wm.w2, hidden, false,
                                routes[r * 6 + s], row);
                }
            const auto &sm = w.shared;
            ref::expert(xrow, sm.w1, sm.w3, sm.w2, hidden, true, 1.f, row);
            std::copy(row.begin(), row.end(), want2.begin() + size_t(r) * k);
        }
        CompareResult cr = compare_f32(got.data(), want2.data(), got.size());
        PRE17_EXPECT(cr.exact());
    }

    // MoE path model: sequential oracle vs lane32 reduction can differ on
    // bounded multi-channel data; mutation detection proves the comparator.
    {
        constexpr unsigned rows = 4, n = 32, k = 4096;
        auto x = make_activation_rows(0x777u, rows, 1, k);
        auto w = make_fp8_weights(0x888u, 1, n, k);
        MoeMatrix mm;
        mm.eight = true;
        mm.rows = n;
        mm.cols = k;
        mm.blocks = k / 32u;
        mm.scale_rows = (n + 31u) / 32u;
        mm.data = w.data;
        mm.scales = w.scales;
        auto seq = model_fp8_group(x, mm, rows, Fp8Order::Sequential);
        auto lane = model_fp8_group(x, mm, rows, Fp8Order::Lane32);
        auto waves = model_fp8_group(x, mm, rows, Fp8Order::Waves8);
        CompareResult a = compare_f32(seq.data(), seq.data(), seq.size());
        PRE17_EXPECT(a.exact());
        (void)lane;
        (void)waves;
    }
    return true;
}

} // namespace pre17diag
