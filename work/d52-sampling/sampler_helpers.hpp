#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace d52 {

using u32 = uint32_t;
using u64 = uint64_t;

// Candidate geometry from kernels/runtime/src/runtime_internal.hpp at db0143e.
constexpr int kVocab = 129280;
constexpr u32 kSpecQMaxHeadRows = 43104;
constexpr u32 kSpecQSlabRows = 64;
constexpr u32 kMaxDraftBlock = 8;
constexpr u32 kEosId = 1;

constexpr u64 kGamma = 0x9e3779b97f4a7c15ULL;
constexpr u64 kMixGamma = 0x9e3779b97f4a7c15ULL;
constexpr u64 kVerifyXor = 0xD1B54A32D192ED03ULL;

// Verbatim helper copy: collectives.cpp:756-782.
struct ShardedSoftmaxGlobal {
    float max_v = 0.f;
    double sum_v = 0.0;
    double w[3] = {0.0, 0.0, 0.0};
    float local_max[3] = {0.f, 0.f, 0.f};
    float local_sum[3] = {0.f, 0.f, 0.f};
    float draft_logit = -INFINITY;
    bool has_draft = false;
};

// Verbatim helper copy: runtime_internal.hpp:334-340, math.cpp:191-204.
struct Rng {
    u64 state;
    explicit Rng(u64 seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}

    u64 next() {
        u64 z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    double uniform01() { return double(next() >> 11) * 0x1.0p-53; }

    double exponential() {
        double u = uniform01();
        if (u <= 0.0) u = 0x1.0p-53;
        return -std::log(u);
    }
};

// Verbatim helper copy: math.cpp:19-22.
inline void split32_extents(int dim, int out[3]) {
    int blocks = dim / 32, base = blocks / 3, rem = blocks % 3;
    for (int r = 0; r < 3; ++r) out[r] = (base + (r < rem ? 1 : 0)) * 32;
}

// Verbatim helper copy: forward.cpp:374-379.
inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Verbatim helper copy: collectives.cpp:756-782.
inline bool combine_sharded_softmax_stats(const float local_max[3], const float local_sum[3],
                                          ShardedSoftmaxGlobal &out) {
    float global_max = -INFINITY;
    for (int r = 0; r < 3; ++r) {
        if (std::isnan(local_max[r]) || (std::isinf(local_max[r]) && local_max[r] > 0.f))
            return false;
        if (!std::isfinite(local_sum[r]) || local_sum[r] < 0.f) return false;
        out.local_max[r] = local_max[r];
        out.local_sum[r] = local_sum[r];
        if (local_max[r] > global_max) global_max = local_max[r];
    }
    if (!std::isfinite(global_max)) return false;
    double total = 0.0;
    for (int r = 0; r < 3; ++r) {
        double wr = (local_sum[r] > 0.f && std::isfinite(local_max[r]))
                        ? double(local_sum[r]) * std::exp(double(local_max[r]) - double(global_max))
                        : 0.0;
        out.w[r] = wr;
        total += wr;
    }
    if (!(total > 0.0) || !std::isfinite(total)) return false;
    out.max_v = global_max;
    out.sum_v = total;
    out.draft_logit = -INFINITY;
    out.has_draft = false;
    return true;
}

// Verbatim helper copy: collectives.cpp:784-806.
inline void select_sharded_owner(const double w[3], const float local_sum[3], double u_unit,
                                 int &owner, float &local_target) {
    const double total = w[0] + w[1] + w[2];
    double rem = std::clamp(u_unit, 0.0, 1.0) * total;
    owner = -1;
    int last_pos = 0;
    for (int r = 0; r < 3; ++r) {
        if (w[r] > 0.0 && local_sum[r] > 0.f) {
            last_pos = r;
            if (owner < 0 && rem < w[r]) {
                owner = r;
                break;
            }
        }
        rem -= w[r];
    }
    if (owner < 0) {
        owner = last_pos;
        rem = w[owner];
    }
    const double frac = w[owner] > 0.0 ? std::clamp(rem / w[owner], 0.0, 1.0) : 0.0;
    local_target = float(frac * double(local_sum[owner]));
}

// Verbatim helper copies: runtime_internal.hpp:1362-1367 and spec.cpp:24.
struct SampleParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    u32 top_k = 0;
    u64 seed = 0;
    u32 max_tokens = 0;
    u32 eos_token_id = kEosId;
    u32 flags = 0;
};

inline bool spec_unfiltered(const SampleParams &sp) {
    return sp.temperature > 0.f && sp.top_k == 0u && !(sp.top_p > 0.f && sp.top_p < 1.f);
}
inline bool spec_greedy(const SampleParams &sp) { return !(sp.temperature > 0.f); }
inline float spec_inv_temp(float temperature) {
    return 1.f / std::max(temperature, 1e-5f);
}

// Verbatim struct copies: runtime_internal.hpp:2142-2165.
struct SoftmaxStatsParams {
    u32 src_row;
    u32 save_row;
    u32 draft_tok;
    float inv_t;
};
struct SampleShardParams {
    u32 src_row;
    float inv_t;
    float local_max;
    float local_target;
};
struct ResidualRowParams {
    u32 p_row;
    u32 q_row;
    float inv_t_p;
    float max_p;
    float inv_z_p;
    float inv_t_q;
    float max_q;
    float inv_z_q;
    float local_target;
    u32 pad;
};

// Verbatim helper copy: runtime_internal.hpp:384-392 (host FP32 analog of device gumbel_noise).
inline float gumbel_noise_fp32(u64 h) {
    if (h >> 63) {
        float v = (float(~h) + .5f) * 0x1p-64f;
        float u = 1.f - v;
        return -logf(u == 1.f ? v : -logf(u) * (v / (1.f - u)));
    }
    return -logf(-logf((float(h) + .5f) * 0x1p-64f));
}

// Explicit FP32 host analog of runtime_ops.hip block_sum/block_max.
inline float warp_tree_sum_lane0(const float in[32]) {
    float a[32];
    std::memcpy(a, in, sizeof(a));
    for (int o = 16; o; o >>= 1)
        for (int i = 0; i < o; ++i) a[i] = a[i] + a[i + o];
    return a[0];
}

inline float warp_tree_max_lane0(const float in[32]) {
    float a[32];
    std::memcpy(a, in, sizeof(a));
    for (int o = 16; o; o >>= 1)
        for (int i = 0; i < o; ++i) a[i] = fmaxf(a[i], a[i + o]);
    return a[0];
}

inline float block_sum_fp32(const std::array<float, 256> &v) {
    float ws[8];
    for (int w = 0; w < 8; ++w) {
        float tmp[32];
        for (int l = 0; l < 32; ++l) tmp[l] = v[w * 32 + l];
        ws[w] = warp_tree_sum_lane0(tmp);
    }
    for (int o = 4; o; o >>= 1)
        for (int i = 0; i < o; ++i) ws[i] = ws[i] + ws[i + o];
    return ws[0];
}

inline float block_max_fp32(const std::array<float, 256> &v) {
    float ws[8];
    for (int w = 0; w < 8; ++w) {
        float tmp[32];
        for (int l = 0; l < 32; ++l) tmp[l] = v[w * 32 + l];
        ws[w] = warp_tree_max_lane0(tmp);
    }
    for (int o = 4; o; o >>= 1)
        for (int i = 0; i < o; ++i) ws[i] = fmaxf(ws[i], ws[i + o]);
    return ws[0];
}

struct StatsResult {
    float local_max;
    float local_sum;
    float draft_logit;
};

// Explicit FP32 host analog of k_logits_verify_stats / k_logits_softmax_stats.
inline StatsResult verify_stats_fp32(const float *row, u32 n_local, float inv_t,
                                     u32 draft_tok_global = UINT32_MAX, u32 col_off = 0) {
    std::array<float, 256> m;
    m.fill(-INFINITY);
    for (int t = 0; t < 256; ++t) {
        float tm = -INFINITY;
        for (u32 c = u32(t); c < n_local; c += 256u) {
            float v = row[c] * inv_t;
            if (std::isnan(v) || (std::isinf(v) && v > 0.f)) continue;
            if (v > tm) tm = v;
        }
        m[size_t(t)] = tm;
    }
    const float mx = block_max_fp32(m);
    std::array<float, 256> sum;
    sum.fill(0.f);
    if (std::isfinite(mx)) {
        for (int t = 0; t < 256; ++t) {
            float s = 0.f;
            for (u32 c = u32(t); c < n_local; c += 256u)
                s += expf(row[c] * inv_t - mx);
            sum[size_t(t)] = s;
        }
    }
    const float ls = std::isfinite(mx) ? block_sum_fp32(sum) : 0.f;
    float dl = -INFINITY;
    if (draft_tok_global != UINT32_MAX && draft_tok_global >= col_off &&
        draft_tok_global - col_off < n_local)
        dl = row[draft_tok_global - col_off];
    return {mx, ls, dl};
}

// Explicit FP32 host analog of k_logits_residual_sum.
inline float residual_sum_fp32(const float *p_row, const float *q_row, u32 n_local,
                               const ResidualRowParams &p) {
    std::array<float, 256> sums;
    sums.fill(0.f);
    for (int t = 0; t < 256; ++t) {
        float s = 0.f;
        for (u32 c = u32(t); c < n_local; c += 256u) {
            float pc = expf(p_row[c] * p.inv_t_p - p.max_p) * p.inv_z_p;
            float qc = expf(q_row[c] * p.inv_t_q - p.max_q) * p.inv_z_q;
            s += fmaxf(pc - qc, 0.f);
        }
        sums[size_t(t)] = s;
    }
    return block_sum_fp32(sums);
}

struct SampleResult {
    u32 token;
    u32 local_idx;
};

// Explicit FP32 host analog of the scan/sampling body shared by
// k_logits_sample_shard and k_logits_sample_residual.
template <class WeightFn>
inline SampleResult sample_cdf_fp32(u32 n_local, u32 col_off, float local_target,
                                    WeightFn weight) {
    float running_sum = 0.f;
    u32 last_pos = UINT32_MAX;
    std::array<float, 256> w{};

    for (u32 base = 0; base < n_local; base += 256u) {
        for (u32 t = 0; t < 256u; ++t) {
            const u32 c = base + t;
            w[size_t(t)] = c < n_local ? weight(c) : 0.f;
        }

        float scan[256];
        float warp_sums[8];
        u32 sh_last[8];
        for (int wd = 0; wd < 8; ++wd) {
            float v[32];
            for (int lane = 0; lane < 32; ++lane) v[lane] = w[size_t(wd * 32 + lane)];
            for (int o = 1; o < 32; o <<= 1) {
                float old[32];
                std::memcpy(old, v, sizeof(old));
                for (int lane = 0; lane < 32; ++lane)
                    if (lane >= o) v[lane] = old[lane] + old[lane - o];
            }
            for (int lane = 0; lane < 32; ++lane) scan[wd * 32 + lane] = v[lane];
            warp_sums[wd] = v[31];
            u32 pos_mask = 0;
            for (int lane = 0; lane < 32; ++lane) {
                const u32 t = u32(wd * 32 + lane);
                const u32 c = base + t;
                if (c < n_local && w[size_t(t)] > 0.f) pos_mask |= (u32(1) << lane);
            }
            if (pos_mask) {
                const u32 highest = 31u - u32(__builtin_clz(pos_mask));
                sh_last[wd] = base + u32(wd * 32) + highest;
            } else {
                sh_last[wd] = UINT32_MAX;
            }
        }
        for (int k = 0; k < 8; ++k)
            if (sh_last[k] != UINT32_MAX) last_pos = sh_last[k];

        float tile_total = 0.f;
        for (int k = 0; k < 8; ++k) tile_total += warp_sums[k];
        if (running_sum + tile_total > local_target) {
            u32 best = 256u;
            for (int wd = 0; wd < 8; ++wd) {
                float warp_off = running_sum;
                for (int k = 0; k < 8; ++k)
                    if (k < wd) warp_off += warp_sums[k];
                u32 hit_mask = 0;
                for (int lane = 0; lane < 32; ++lane) {
                    const u32 t = u32(wd * 32 + lane);
                    const u32 c = base + t;
                    const float inc = warp_off + scan[t];
                    if (c < n_local && w[size_t(t)] > 0.f && inc > local_target)
                        hit_mask |= (u32(1) << lane);
                }
                if (hit_mask) {
                    const u32 first_lane = u32(__builtin_ctz(hit_mask));
                    const u32 h = u32(wd * 32) + first_lane;
                    if (best == 256u) best = h;
                }
            }
            if (best < 256u) {
                const u32 idx = base + best;
                return {col_off + idx, idx};
            }
        }
        running_sum += tile_total;
    }

    const u32 idx = (last_pos < n_local) ? last_pos : 0u;
    return {col_off + idx, idx};
}

inline SampleResult sample_shard_fp32(const float *row, u32 n_local, u32 col_off, float inv_t,
                                      float local_max, float local_target) {
    return sample_cdf_fp32(n_local, col_off, local_target, [&](u32 c) {
        return expf(row[c] * inv_t - local_max);
    });
}

inline SampleResult sample_residual_fp32(const float *p_row, const float *q_row, u32 n_local,
                                         u32 col_off, const ResidualRowParams &p) {
    return sample_cdf_fp32(n_local, col_off, p.local_target, [&](u32 c) {
        const float pc = expf(p_row[c] * p.inv_t_p - p.max_p) * p.inv_z_p;
        const float qc = expf(q_row[c] * p.inv_t_q - p.max_q) * p.inv_z_q;
        return fmaxf(pc - qc, 0.f);
    });
}

// Test-only inverse utilities for reachable-seed witnesses.
inline u64 inv_odd_u64(u64 a) {
    u64 x = a;
    for (int i = 0; i < 6; ++i) x *= 2 - a * x;
    return x;
}

inline u64 undo_rshift_xor(u64 y, unsigned s) {
    u64 x = y;
    for (unsigned shift = s; shift < 64; shift <<= 1) x ^= x >> shift;
    return x;
}

inline u64 splitmix_finalizer(u64 z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline u64 splitmix_finalizer_inv(u64 y) {
    y = undo_rshift_xor(y, 31);
    y *= inv_odd_u64(0x94d049bb133111ebULL);
    y = undo_rshift_xor(y, 27);
    y *= inv_odd_u64(0xbf58476d1ce4e5b9ULL);
    y = undo_rshift_xor(y, 30);
    return y;
}

inline u64 mix64_inv(u64 y) { return splitmix_finalizer_inv(y) - kGamma; }

inline u64 make_sp_seed_for_vrng(u64 desired_vrng_seed, u64 step_id, u32 seq_id,
                                 u32 emitted_plus_r) {
    const u64 pre = mix64_inv(desired_vrng_seed);
    return pre ^ (step_id * kGamma) ^ (u64(seq_id) << 32) ^ u64(emitted_plus_r) ^ kVerifyXor;
}

inline u64 vrng_seed_for(const SampleParams &sp, u64 step_id, u32 seq_id, u32 emitted_plus_r) {
    return mix64(sp.seed ^ (step_id * kGamma) ^ (u64(seq_id) << 32) ^ u64(emitted_plus_r) ^
                 kVerifyXor);
}

inline u64 draft_rng_seed_for(const SampleParams &sp, u64 step_id, u32 seq_id, u32 emitted,
                              u32 depth) {
    return mix64(sp.seed ^ (step_id * kGamma) ^ (u64(seq_id) << 32) ^
                 u64(emitted * 131u + 1000u + depth));
}

// Independent double-precision reference matching build_distribution(temperature>0,
// top_k=0, top_p=1) and the existing CPU fallback residual sampler.
inline std::vector<double> double_probs(const std::vector<float> &logits, float temperature) {
    std::vector<double> probs(logits.size(), 0.0);
    const double inv_t = 1.0 / double(std::max(temperature, 1e-5f));
    double maxv = -INFINITY;
    for (float x : logits) {
        const double v = double(x) * inv_t;
        if (v > maxv) maxv = v;
    }
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(double(logits[i]) * inv_t - maxv);
        sum += probs[i];
    }
    if (!(sum > 0.0)) {
        std::fill(probs.begin(), probs.end(), 0.0);
        return probs;
    }
    for (double &p : probs) p /= sum;
    return probs;
}

inline std::vector<double> residual_probs(const std::vector<double> &p,
                                          const std::vector<double> &q) {
    std::vector<double> r(p.size(), 0.0);
    for (size_t i = 0; i < p.size(); ++i)
        r[i] = p[i] > q[i] ? p[i] - q[i] : 0.0;
    return r;
}

inline double sum_probs(const std::vector<double> &p) {
    double s = 0.0;
    for (double x : p) s += x;
    return s;
}

inline u32 sample_double_cdf(const std::vector<double> &probs, double u_unit) {
    const double total = sum_probs(probs);
    if (!(total > 0.0)) return 0;
    const double u = u_unit * total;
    double acc = 0.0;
    u32 last = 0;
    bool found = false;
    u32 picked = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) last = u32(i);
        acc += probs[i];
        if (!found && u < acc) {
            picked = u32(i);
            found = true;
        }
    }
    return found ? picked : last;
}

} // namespace d52
