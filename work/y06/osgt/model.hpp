// model.hpp - a deterministic host stand-in for the device kernels, plus the
// round/byte-accounting fabric.
//
// The stand-in is deliberately a PURE FUNCTION of (rank, slot, depth, token,
// column): that is the property the owner-side design leans on, because the
// owner recomputes another rank's shard from its own read-only replica. The
// accumulation orders are fixed and lane-shaped so that an order error is
// observable. They are NOT a claim about the real kernel's internal order -
// the owner runs the real kernel, it does not re-implement it.
#pragma once

#include "native.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace osgt {

enum Mat : uint32_t { MAT_ACT = 1, MAT_DOWN = 2, MAT_HEAD = 3 };

// Deterministic bounded weight in [-1, 1) with 24-bit granularity, so a long
// FP32 sum over it is order sensitive.
inline float model_w(uint32_t mat, uint64_t row, uint32_t col) {
    uint64_t x = (uint64_t(mat) << 56) ^ (row << 20) ^ uint64_t(col);
    x ^= x >> 29;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 32;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 29;
    const int32_t m = int32_t(x & 0xffffffu) - 0x800000;
    return float(m) * (1.0f / 8388608.0f);
}

// runtime_ops.hip:4353-4374 - act = silu(gu_h + gu_e) * (uh + ue), computed
// in BF16 with FP32 intermediates, per rank over its own inter shard. The
// stored act is BF16, so shipping it as BF16 is lossless.
inline void model_act_row(uint32_t rank, uint32_t slot, uint32_t depth, uint32_t tok,
                          uint32_t n_cols, float *act) {
    const uint64_t row = (uint64_t(rank) << 40) ^ (uint64_t(slot) << 32) ^
                         (uint64_t(depth) << 24) ^ uint64_t(tok);
    for (uint32_t c = 0; c < n_cols; ++c) {
        const float g = bf16_to_f32(f32_to_bf16_rne(model_w(MAT_ACT, row, c), Mut{}));
        const float u = bf16_to_f32(f32_to_bf16_rne(model_w(MAT_ACT, row ^ 0x5eedULL, c), Mut{}));
        act[c] = bf16_to_f32(f32_to_bf16_rne((g / (1.f + std::exp(-g))) * u, Mut{}));
    }
}

// dspine2.cpp:1977-1987 - the column-sharded tail_down_proj partial. One
// fixed-order dot per output element over this shard's inter columns only, so
// the shard-shaped GEMM is preserved when the owner reproduces it.
inline void model_down_from_act(const float *act, uint32_t n_cols, uint32_t col_off,
                                uint32_t hidden, float *out) {
    for (uint32_t d = 0; d < hidden; ++d) {
        float acc = 0.f;
        for (uint32_t c = 0; c < n_cols; ++c) acc += act[c] * model_w(MAT_DOWN, col_off + c, d);
        out[d] = acc;
    }
}

// runtime_ops.hip:4466-4550 - one wave per candidate, 32 lanes, four partial
// accumulators indexed by lane & 3, each lane striding over kHidden/8 groups
// with stride 32. The result is a function of (candidate column, input row)
// only. M_SCORE_BATCH rotates the lane map by the entry index inside the
// launch batch, which is exactly the "the kernel result depends on the launch
// composition" failure the hardware gate has to rule out.
inline float model_score(uint32_t cand_id, const uint16_t *x_bf16, uint32_t hidden,
                         uint32_t entry_index, const Mut &m) {
    const uint32_t groups = hidden / 8u;
    float sums[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t lane = 0; lane < 32u; ++lane) {
        const uint32_t l = m.on(M_SCORE_BATCH) ? (lane + entry_index) % 32u : lane;
        float acc = 0.f;
        for (uint32_t step = l; step < groups; step += 32u)
            acc += bf16_to_f32(x_bf16[step]) * model_w(MAT_HEAD, cand_id, step);
        sums[l & 3u] += acc;
    }
    return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

// runtime_ops.hip:4376-4395 - residual + scaled down_out, BF16 rounded, then
// the exact FP32 RMS alignment against the hoisted per-row RMS.
inline void model_rms_align(const uint16_t *h_base_row, const uint16_t *down_out, float scale1,
                            float rms_hoisted, uint32_t hidden, uint16_t *dst, const Mut &m) {
    float partial[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t t = 0; t < 256u; ++t) {
        float ss = 0.f;
        for (uint32_t d = t; d < hidden; d += 256u) {
            const uint16_t mm = f32_to_bf16_rne(
                bf16_to_f32(h_base_row[d]) + scale1 * bf16_to_f32(down_out[d]), m);
            dst[d] = mm;
            const float mf = bf16_to_f32(mm);
            ss = std::fmaf(mf, mf, ss);
        }
        partial[t / 32u] += ss;
    }
    float total = 0.f;
    for (int i = 0; i < 8; ++i) total += partial[i];
    const float rms_corr = std::sqrt(std::fmax(total / float(hidden), 1e-8f));
    const float scale = rms_hoisted / rms_corr;
    for (uint32_t d = 0; d < hidden; ++d)
        dst[d] = f32_to_bf16_rne(bf16_to_f32(dst[d]) * scale, m);
}

// ---------------------------------------------------------------------------
// Fabric: counts rounds and wire bytes exactly as the transport modes do.
// ---------------------------------------------------------------------------

// halomesh_transport.h:93-100
enum Mode : uint32_t {
    ONE_ROUND_FP32 = 0,
    TWO_ROUND_FP32 = 1,
    ONE_ROUND_BF16 = 2,
    PREFILL_RS_BF16_AG = 3,
    ENGRAM_GATHER = 4,
    ONE_ROUND_BF16_TO_BF16 = 5,
    ONE_ROUND_FP32_TO_BF16 = 6,
    PREFILL_BF16_RS_AG = 7,
};
inline bool bf16_input(Mode m) {
    return m == ONE_ROUND_BF16 || m == ONE_ROUND_BF16_TO_BF16 || m == PREFILL_BF16_RS_AG;
}
inline bool bf16_output(Mode m) {
    return m == PREFILL_RS_BF16_AG || m == ONE_ROUND_BF16_TO_BF16 ||
           m == ONE_ROUND_FP32_TO_BF16 || m == PREFILL_BF16_RS_AG;
}
inline bool one_round(Mode m) {
    return m != TWO_ROUND_FP32 && m != PREFILL_RS_BF16_AG && m != PREFILL_BF16_RS_AG;
}
// runtime_internal.hpp:137-142
inline Mode bf16_mode(uint32_t n, bool fp32) {
    if (size_t(n) * (fp32 ? 4u : 2u) >= 65536u)
        return fp32 ? PREFILL_RS_BF16_AG : PREFILL_BF16_RS_AG;
    return fp32 ? ONE_ROUND_FP32_TO_BF16 : ONE_ROUND_BF16_TO_BF16;
}
// collectives.cpp:509-511
inline Mode host_f32_mode(uint32_t n) { return n * 4u >= 65536u ? TWO_ROUND_FP32 : ONE_ROUND_FP32; }

struct Fabric {
    uint64_t rounds = 0;
    uint64_t sent[3] = {0, 0, 0};
    uint64_t recv[3] = {0, 0, 0};

    static uint64_t ceil2_3(uint64_t v) { return (v * 2u + 2u) / 3u; }

    // One allreduce call models all three ranks. in[r] is rank r's partial.
    void allreduce(Mode mode, const float *const in[3], uint32_t n, float *out_f32[3],
                   uint16_t *out_bf16[3], const Mut &m) {
        const uint64_t wire = uint64_t(n) * (bf16_input(mode) ? 2u : 4u);
        const uint64_t outb = uint64_t(n) * (bf16_output(mode) ? 2u : 4u);
        if (one_round(mode)) {
            rounds += 1;
            for (int r = 0; r < 3; ++r) {
                sent[r] += 2u * wire;
                recv[r] += 2u * wire;
            }
        } else {
            rounds += 2;
            for (int r = 0; r < 3; ++r) {
                sent[r] += ceil2_3(wire) + ceil2_3(outb);
                recv[r] += ceil2_3(wire) + ceil2_3(outb);
            }
        }
        // Both protocols reduce the same three rank-ordered arrays with the
        // same reduce3, so they are bit-identical; the difference is only how
        // many bytes cross the wire. The RS+AG path is written out explicitly
        // so the equivalence is visible rather than assumed.
        const uint32_t slices = one_round(mode) ? 1u : 3u;
        for (uint32_t s = 0; s < slices; ++s) {
            const uint32_t lo = n * s / slices, hi = n * (s + 1u) / slices;
            for (uint32_t i = lo; i < hi; ++i) {
                const float v = reduce3_f32(in[0][i], in[1][i], in[2][i], m);
                if (bf16_output(mode)) {
                    const uint16_t b = f32_to_bf16_rne(v, m);
                    for (int r = 0; r < 3; ++r) out_bf16[r][i] = b;
                } else {
                    for (int r = 0; r < 3; ++r) out_f32[r][i] = v;
                }
            }
        }
    }

    // collectives.cpp:720-733 - every rank receives all three slices.
    void allgather(const void *const local[3], size_t bytes, void *const dst[3]) {
        rounds += 1;
        for (int r = 0; r < 3; ++r) {
            sent[r] += 2u * bytes;
            recv[r] += 2u * bytes;
            std::memcpy(dst[r], local[r], bytes);
        }
    }

    // collectives.cpp:825-831 - <= 96 B all-to-all.
    void exchange_inline(const void *const local[3], uint32_t len, void *const peer_out[3][2]) {
        rounds += 1;
        for (int r = 0; r < 3; ++r) {
            sent[r] += 2u * len;
            recv[r] += 2u * len;
            for (int k = 0; k < 2; ++k) {
                const int src = (r + 1 + k) % 3;
                std::memcpy(peer_out[r][k], local[src], len);
            }
        }
    }

    // collectives.cpp:738-747 - root to everyone. A null destination means
    // "account for the payload only"; the simulation already holds the data.
    void broadcast(const void *root, uint32_t bytes, uint32_t root_rank, void *const dst[3]) {
        rounds += 1;
        for (int r = 0; r < 3; ++r) {
            if (r == int(root_rank)) sent[r] += 2u * bytes;
            else recv[r] += 2u * bytes;
            if (dst[r]) std::memcpy(dst[r], root, bytes);
        }
    }
};

// ---------------------------------------------------------------------------
// Replicated pass-1 state and read-only replicas.
// ---------------------------------------------------------------------------

struct TailState {
    Geometry g;
    uint32_t bs = 1;
    uint32_t owner_rank = 0;
    uint64_t model_version = 1;
    uint32_t epoch = 1;
    float tail_scale1 = 0.1f;      // dspine2.cpp:1032 ctrl_tail_scale1
    double min_cum_prob = 0.0;     // dspine2.cpp:1848
    std::vector<uint8_t> target_k;      // [bs]  1..block
    std::vector<uint32_t> cand_ids;     // [bs*block*k_cand] canonical pass-1 order
    std::vector<uint32_t> prev_tok;     // [bs]  agreed slot-0 tokens
    std::vector<uint16_t> h_base;       // [bs*block*hidden]
    std::vector<float> tail_rms;        // [bs*(block-1)]
};

inline uint64_t shard_digest(uint32_t rank, uint32_t rows, uint32_t off, uint32_t cols,
                             uint64_t model_version) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(rank);
    mix(rows);
    mix(off);
    mix(cols);
    mix(model_version);
    return h;
}

// The owner's read-only copy of one peer shard. In the engine this is a
// gathered weight image; here it is the digest plus the epoch it was built
// under. A reload bumps model_version/epoch, which must invalidate it.
struct Replica {
    uint32_t rank = 0;
    uint32_t epoch = 0;
    uint64_t digest = 0;
};

inline Status check_replica(const Replica &rep, const TailState &s, uint32_t rows, uint32_t off,
                            const Mut &m) {
    if (m.on(M_STALE)) return OK;
    if (rep.epoch != s.epoch) return E_PROTOCOL;
    if (rep.digest != shard_digest(rep.rank, rows, off, s.g.hidden, s.model_version))
        return E_PROTOCOL;
    return OK;
}

}  // namespace osgt
