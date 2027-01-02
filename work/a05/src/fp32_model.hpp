#pragma once
// A05 host model of the reference-v8 FP32 sampling kernels (runtime_ops.hip).
// Every operation order below mirrors the device source; the only degree of
// freedom is the transcendental, which is NOT correctly rounded on the device.
// Exp::ulps perturbs expf to probe how much of the law is expf-dependent.

#include <cmath>
#include <cstdint>
#include <cstring>

namespace a05 {
namespace fp32 {

struct Exp {
    int ulps = 0;
    float operator()(float x) const {
        float v = expf(x);
        for (int i = 0; i < ulps; ++i) v = std::nextafterf(v, INFINITY);
        for (int i = 0; i > ulps; --i) v = std::nextafterf(v, -INFINITY);
        return v;
    }
};

// runtime_ops.hip:76-101. blockDim is 256 everywhere in these kernels.
// Thread t accumulates over columns t, t+256, ... sequentially, then a warp tree
// v += __shfl_down(v,o) for o = 16,8,4,2,1. The 8 warp partials are then reduced by
// the same 32-lane tree with 24 lanes of padding (0.f / -INFINITY, both exact).
inline float warp_tree_sum(const float in[32]) {
    float a[32];
    std::memcpy(a, in, sizeof a);
    for (int o = 16; o; o >>= 1)
        for (int i = 0; i < o; ++i) a[i] = a[i] + a[i + o];
    return a[0];
}
inline float warp_tree_max(const float in[32]) {
    float a[32];
    std::memcpy(a, in, sizeof a);
    for (int o = 16; o; o >>= 1)
        for (int i = 0; i < o; ++i) a[i] = fmaxf(a[i], a[i + o]);
    return a[0];
}
inline float block_sum256(const float per_thread[256]) {
    float sh[8];
    for (int w = 0; w < 8; ++w) {
        float t[32];
        std::memcpy(t, per_thread + w * 32, sizeof t);
        sh[w] = warp_tree_sum(t);
    }
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = i < 8 ? sh[i] : 0.f;
    return warp_tree_sum(t);
}
inline float block_max256(const float per_thread[256]) {
    float sh[8];
    for (int w = 0; w < 8; ++w) {
        float t[32];
        std::memcpy(t, per_thread + w * 32, sizeof t);
        sh[w] = warp_tree_max(t);
    }
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = i < 8 ? sh[i] : -INFINITY;
    return warp_tree_max(t);
}

// runtime_ops.hip:1758-1798 k_logits_verify_stats (the draft variant at 1717-1756
// differs only in that it saves the row and has no draft logit).
struct Stats {
    float local_max = -INFINITY;
    float local_sum = 0.f;
    float draft_logit = -INFINITY;
    bool bad = false;
};
inline Stats verify_stats(const float *row, uint32_t n_local, uint32_t col_off, float inv_t,
                          uint32_t draft_tok, const Exp &ex) {
    Stats s;
    float m[256];
    bool bad = false;
    for (uint32_t t = 0; t < 256u; ++t) {
        float tm = -INFINITY;
        for (uint32_t c = t; c < n_local; c += 256u) {
            float v = row[c] * inv_t;
            if (std::isnan(v) || (std::isinf(v) && v > 0.f)) bad = true;
            if (v > tm) tm = v;
        }
        m[t] = tm;
    }
    s.bad = bad;
    if (bad) return s;
    const float mx = block_max256(m);
    float acc[256];
    for (uint32_t t = 0; t < 256u; ++t) {
        float sum = 0.f;
        if (std::isfinite(mx))
            for (uint32_t c = t; c < n_local; c += 256u) sum += ex(row[c] * inv_t - mx);
        acc[t] = sum;
    }
    s.local_max = mx;
    s.local_sum = std::isfinite(mx) ? block_sum256(acc) : 0.f;
    if (draft_tok >= col_off && draft_tok - col_off < n_local) s.draft_logit = row[draft_tok - col_off];
    return s;
}

// runtime_ops.hip:1893-1931 k_logits_residual_sum.
inline float residual_sum(const float *prow, const float *qrow, uint32_t n_local, float inv_t_p,
                          float max_p, float inv_z_p, float inv_t_q, float max_q, float inv_z_q,
                          const Exp &ex) {
    float acc[256];
    for (uint32_t t = 0; t < 256u; ++t) {
        float s = 0.f;
        for (uint32_t c = t; c < n_local; c += 256u) {
            float pc = ex(prow[c] * inv_t_p - max_p) * inv_z_p;
            float qc = ex(qrow[c] * inv_t_q - max_q) * inv_z_q;
            s += fmaxf(pc - qc, 0.f);
        }
        acc[t] = s;
    }
    return block_sum256(acc);
}

// Shared body of k_logits_sample_shard (1800-1891) and k_logits_sample_residual
// (1933-2030): 256-column tiles, warp inclusive scan by __shfl_up, warp offsets
// accumulated in ascending warp order, gate on running_sum + tile_total, first hit
// in the first warp that has one, terminal fallback to the last positive column.
template <class Weight>
inline uint32_t tile_scan(uint32_t n_local, float local_target, Weight weight,
                          bool *terminal = nullptr, float *final_sum = nullptr) {
    if (terminal) *terminal = false;
    float running_sum = 0.f;
    uint32_t last_pos = UINT32_MAX;
    for (uint32_t base = 0; base < n_local; base += 256u) {
        float w[256];
        for (uint32_t t = 0; t < 256u; ++t) {
            const uint32_t c = base + t;
            w[t] = (c < n_local) ? weight(c) : 0.f;
        }
        float scan[256];
        float warp_sums[8];
        uint32_t sh_last[8];
        for (int wd = 0; wd < 8; ++wd) {
            float v[32];
            for (int l = 0; l < 32; ++l) v[l] = w[wd * 32 + l];
            for (int o = 1; o < 32; o <<= 1) {
                float old[32];
                std::memcpy(old, v, sizeof old);
                for (int l = 0; l < 32; ++l)
                    if (l >= o) v[l] = old[l] + old[l - o];
            }
            for (int l = 0; l < 32; ++l) scan[wd * 32 + l] = v[l];
            warp_sums[wd] = v[31];
            uint32_t mask = 0;
            for (int l = 0; l < 32; ++l) {
                const uint32_t c = base + uint32_t(wd * 32 + l);
                if (c < n_local && w[wd * 32 + l] > 0.f) mask |= (uint32_t(1) << l);
            }
            sh_last[wd] = mask ? (base + uint32_t(wd * 32) + (31u - uint32_t(__builtin_clz(mask))))
                               : UINT32_MAX;
        }
        for (int k = 0; k < 8; ++k)
            if (sh_last[k] != UINT32_MAX) last_pos = sh_last[k];

        float tile_total = 0.f;
        for (int k = 0; k < 8; ++k) tile_total += warp_sums[k];
        if (running_sum + tile_total > local_target) {
            uint32_t best = 256u;
            for (int wd = 0; wd < 8; ++wd) {
                float warp_off = running_sum;
                for (int k = 0; k < 8; ++k)
                    if (k < wd) warp_off += warp_sums[k];
                uint32_t hit = 0;
                for (int l = 0; l < 32; ++l) {
                    const uint32_t t = uint32_t(wd * 32 + l);
                    const uint32_t c = base + t;
                    const float inc = warp_off + scan[t];
                    if (c < n_local && w[t] > 0.f && inc > local_target) hit |= (uint32_t(1) << l);
                }
                if (hit && best == 256u) best = uint32_t(wd * 32) + uint32_t(__builtin_ctz(hit));
            }
            if (best < 256u) return base + best;
        }
        running_sum += tile_total;
    }
    if (terminal) *terminal = true;
    if (final_sum) *final_sum = running_sum;
    return (last_pos < n_local) ? last_pos : 0u;
}

inline uint32_t sample_shard(const float *row, uint32_t n_local, uint32_t col_off, float inv_t,
                             float local_max, float local_target, const Exp &ex,
                             bool *terminal = nullptr, float *final_sum = nullptr) {
    return col_off + tile_scan(n_local, local_target,
                               [&](uint32_t c) { return ex(row[c] * inv_t - local_max); },
                               terminal, final_sum);
}

inline uint32_t sample_residual(const float *prow, const float *qrow, uint32_t n_local,
                                uint32_t col_off, float inv_t_p, float max_p, float inv_z_p,
                                float inv_t_q, float max_q, float inv_z_q, float local_target,
                                const Exp &ex, bool *terminal = nullptr,
                                float *final_sum = nullptr) {
    return col_off + tile_scan(n_local, local_target,
                               [&](uint32_t c) {
                                   float pc = ex(prow[c] * inv_t_p - max_p) * inv_z_p;
                                   float qc = ex(qrow[c] * inv_t_q - max_q) * inv_z_q;
                                   return fmaxf(pc - qc, 0.f);
                               },
                               terminal, final_sum);
}

} // namespace fp32
} // namespace a05
