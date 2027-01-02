// native.hpp - source-bound microcode for the DSpine2 greedy tail.
//
// Every expression below is a transcription of a specific place in the
// read-only snapshot ../reference-v8/kernels (aliases relative to the cycle
// directory). The line numbers are from that snapshot, not from this file.
// Nothing here is invented: the canonical three-shard sum, the BF16 rounding,
// the greedy tie rule and the shard split are all copied from the source.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace osgt {

// halomesh_engine.h:29-41
enum Status : uint32_t {
    OK = 0,
    E_INVALID = 1,
    E_HIP = 2,
    E_ABI = 3,
    E_RDMA = 4,
    E_LOAD = 5,
    E_BUDGET = 6,
    E_CAPACITY = 7,
    E_TOKENIZER = 8,
    E_PROTOCOL = 9,
    E_NONFINITE = 10,
};

// runtime_internal.hpp:36-45 and :76-84
struct Geometry {
    uint32_t hidden = 5120;      // kHidden
    uint32_t vocab = 129280;     // kVocab
    uint32_t tail_inter = 5120;  // kDspine2TailInter
    uint32_t block = 8;          // kDspine2Block
    uint32_t slots = 16;         // kDspine2Slots
    uint32_t k_cand = 1024;      // kDspine2Pass1TopK
};

// math.cpp:19-27 - the exact 32-row block split used for every sharded dim.
inline void split32_extents(uint32_t dim, uint32_t out[3]) {
    const uint32_t blocks = dim / 32u, base = blocks / 3u, rem = blocks % 3u;
    for (uint32_t r = 0; r < 3u; ++r) out[r] = (base + (r < rem ? 1u : 0u)) * 32u;
}
inline uint32_t split32_offset(uint32_t dim, uint32_t rank) {
    uint32_t e[3];
    split32_extents(dim, e);
    return rank == 0u ? 0u : (rank == 1u ? e[0] : e[0] + e[1]);
}

// Mutation switch. The oracle (native path) always passes Mut{}, so the
// source semantics are never mutated; the candidate path passes the mutation
// under test so every check is proven to catch its own bug class.
enum MutId : int {
    M_NONE = 0,
    M_REDUCE_ORDER = 1,  // (a+(b+c)) instead of ((a+b)+c)
    M_REDUCE_NAN = 2,    // plain a+b, losing first-NaN priority
    M_BF16_TRUNC = 3,    // truncate instead of round-to-nearest-even
    M_TIE_HIGH_ID = 4,   // ties broken by the highest id
    M_NO_REDUCE3 = 5,    // "only one shard is non-zero, just take it"
    M_STALE = 6,         // skip the replica epoch/digest check
    M_ERR_LOCAL = 7,     // return the local status instead of the agreed one
    M_OWNER_LOCAL = 8,   // adopt the local payload instead of the owner's
    M_SHARD_ORDER = 9,   // reduce in link order instead of rank order
    M_SCORE_BATCH = 10,  // score depends on the launch batch composition
    M_COUNT = 11,
};
struct Mut {
    int id = M_NONE;
    bool on(MutId m) const { return id == int(m); }
};
inline const char *mut_name(int id) {
    switch (id) {
    case M_NONE: return "none";
    case M_REDUCE_ORDER: return "reduce-order";
    case M_REDUCE_NAN: return "reduce-nan-priority";
    case M_BF16_TRUNC: return "bf16-truncate";
    case M_TIE_HIGH_ID: return "tie-highest-id";
    case M_NO_REDUCE3: return "skip-reduce3-single-nonzero";
    case M_STALE: return "stale-replica";
    case M_ERR_LOCAL: return "local-status";
    case M_OWNER_LOCAL: return "local-payload";
    case M_SHARD_ORDER: return "shard-link-order";
    case M_SCORE_BATCH: return "score-batch-composition";
    default: return "?";
    }
}

// transport/src/reduce3.hpp:27-30. Addition may commute even without
// fast-math, so the NaN case is pinned explicitly; a + a keeps the first
// NaN payload. M_REDUCE_NAN removes that pin.
inline float rank_add(float a, float b, const Mut &m) {
    // M_REDUCE_NAN drops the first-NaN-priority rule and keeps the *second*
    // operand's payload, which is what a naive a+b can do on some targets.
    if (m.on(M_REDUCE_NAN)) return a != a ? b : a + b;
    return a != a ? a + a : a + b;
}

// reduce3.hpp:34 and rdma_fabric.cpp:3862-3888: p[] is indexed by peer_id,
// so the canonical order is rank 0, rank 1, rank 2 - never link order.
// M_REDUCE_ORDER reassociates, M_SHARD_ORDER swaps the last two operands.
inline float reduce3_f32(float a, float b, float c, const Mut &m) {
    if (m.on(M_REDUCE_ORDER)) return rank_add(a, rank_add(b, c, m), m);
    if (m.on(M_SHARD_ORDER)) return rank_add(rank_add(a, c, m), b, m);
    return rank_add(rank_add(a, b, m), c, m);
}

// reduce3.hpp:76-90 (pack_rne) - round to nearest even, NaN forced quiet.
// M_BF16_TRUNC drops the rounding bias.
inline uint16_t f32_to_bf16_rne(float v, const Mut &m) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t top = bits >> 16;
    const uint32_t lsb = top & 1u;
    const uint32_t bias = m.on(M_BF16_TRUNC) ? 0u : (0x7fffu + lsb);
    const uint32_t rounded = (bits + bias) >> 16;  // wrapping 32-bit add
    const uint32_t mag = bits & 0x7fffffffu;
    const uint32_t out = (mag > 0x7f800000u) ? (top | 0x40u) : rounded;
    return uint16_t(out & 0xffffu);
}

// reduce3.hpp:48-52 - widen is a pure shift, no rounding.
inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint32_t f32_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}
inline float bits_f32(uint32_t u) {
    float v;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

// dspine2.cpp:325-341 - greedy pick: skip ids >= kVocab and non-finite
// scores, take the maximum score, break ties with the lowest id, then the
// top-1 probability used by the stopping rule. M_TIE_HIGH_ID flips the tie.
struct Pick {
    uint32_t tok = std::numeric_limits<uint32_t>::max();
    float score = -INFINITY;
    double prob = 1.0;
    Status st = OK;
};
inline Pick greedy_select(const uint32_t *ids, const float *scores, uint32_t k, uint32_t vocab,
                          const Mut &m) {
    Pick p;
    uint32_t best_id = std::numeric_limits<uint32_t>::max();
    float best_v = -INFINITY;
    for (uint32_t i = 0; i < k; ++i) {
        if (ids[i] >= vocab || !std::isfinite(scores[i])) continue;
        const bool better = best_id == std::numeric_limits<uint32_t>::max() ||
                            scores[i] > best_v ||
                            (scores[i] == best_v &&
                             (m.on(M_TIE_HIGH_ID) ? ids[i] > best_id : ids[i] < best_id));
        if (better) {
            best_v = scores[i];
            best_id = ids[i];
        }
    }
    if (best_id >= vocab) {
        p.st = E_HIP;
        return p;
    }
    double denom = 0.0;
    for (uint32_t i = 0; i < k; ++i) {
        if (ids[i] >= vocab || !std::isfinite(scores[i])) continue;
        denom += std::exp(double(scores[i]) - double(best_v));
    }
    p.prob = (denom >= 1.0 && std::isfinite(denom)) ? (1.0 / denom) : 0.0;
    p.tok = best_id;
    p.score = best_v;
    return p;
}

// dspine2.cpp:1826-1834 and dspine2.cpp:1995-2026: the score array is
// produced by a three-shard sum in which each candidate position is non-zero
// on exactly one rank (the owner of that vocabulary row) and invalid ids are
// -INFINITY on all three. This helper builds the three native shard arrays so
// the owner can apply the identical reduce3 instead of a "take the non-zero"
// shortcut (M_NO_REDUCE3), which silently changes -0.0 into +0.0.
inline void reduce3_arrays(const float *a0, const float *a1, const float *a2, float *out,
                           size_t n, const Mut &m) {
    if (m.on(M_NO_REDUCE3)) {
        // The tempting owner-side shortcut: only one shard owns each
        // candidate, so skip the sum and write that shard's value straight
        // through. It silently turns -0.0 into -0.0 where the native sum
        // produces +0.0, so the score bits stop matching.
        for (size_t i = 0; i < n; ++i) {
            out[i] = (f32_bits(a0[i]) != 0u)
                         ? a0[i]
                         : ((f32_bits(a1[i]) != 0u) ? a1[i]
                                                    : ((f32_bits(a2[i]) != 0u) ? a2[i] : 0.f));
        }
        return;
    }
    for (size_t i = 0; i < n; ++i) out[i] = reduce3_f32(a0[i], a1[i], a2[i], m);
}

inline void reduce3_arrays_to_bf16(const float *a0, const float *a1, const float *a2,
                                   uint16_t *out, size_t n, const Mut &m) {
    for (size_t i = 0; i < n; ++i) {
        const float s = m.on(M_NO_REDUCE3)
                            ? ((f32_bits(a0[i]) != 0u)
                                   ? a0[i]
                                   : ((f32_bits(a1[i]) != 0u)
                                          ? a1[i]
                                          : ((f32_bits(a2[i]) != 0u) ? a2[i] : 0.f)))
                            : reduce3_f32(a0[i], a1[i], a2[i], m);
        out[i] = f32_to_bf16_rne(s, m);
    }
}

// dspine2.cpp:1966-2080 - the per-depth stopping rule. A slot leaves the
// active mask once its own depth budget is spent or its cumulative greedy
// probability drops below min_cum_prob (dspine2.cpp:426-441).
inline void update_greedy_active(uint32_t bs, const uint8_t *target_k, uint32_t j,
                                 const double *step_probs, double min_cum_prob, double *cum_prob,
                                 uint32_t &active_mask) {
    for (uint32_t b = 0; b < bs; ++b) {
        if (!(active_mask & (1u << b))) continue;
        if (j >= target_k[b]) {
            active_mask &= ~(1u << b);
            continue;
        }
        cum_prob[b] *= step_probs[b];
        if (j + 1u >= target_k[b] || (min_cum_prob > 0.0 && cum_prob[b] < min_cum_prob))
            active_mask &= ~(1u << b);
    }
}

// dspine2.cpp:2040-2066 - status agreement. All three codes are sorted and
// the first non-OK one wins, so every rank returns the same code regardless of
// which rank failed. M_ERR_LOCAL returns the local code instead.
inline Status agree_status(Status local, Status p1, Status p2, const Mut &m) {
    if (m.on(M_ERR_LOCAL)) return local;
    Status codes[3] = {local, p1, p2};
    for (int i = 0; i < 3; ++i)
        for (int k = i + 1; k < 3; ++k)
            if (uint32_t(codes[k]) < uint32_t(codes[i])) {
                const Status t = codes[i];
                codes[i] = codes[k];
                codes[k] = t;
            }
    for (Status c : codes)
        if (c != OK) return c;
    return OK;
}

}  // namespace osgt
