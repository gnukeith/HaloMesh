#ifndef HM_RUNTIME_TESTS_VISION_EXACT_HPP
#define HM_RUNTIME_TESTS_VISION_EXACT_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace vision_exact {

using Bf = uint16_t;

inline float f32_from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint32_t bits_from_f32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline Bf bf16_from_f32(float x) {
    uint32_t u = bits_from_f32(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float f32_from_bf16(Bf b) {
    return f32_from_bits(uint32_t(b) << 16);
}

inline float bf_round(float x) {
    return f32_from_bf16(bf16_from_f32(x));
}

inline float mul32(float a, float b) { return a * b; }
inline float add32(float a, float b) { return a + b; }
inline float sub32(float a, float b) { return a - b; }
inline float div32(float a, float b) { return a / b; }

/* A4's FMA probe: the exact product plus sum is formed in wider precision and
 * rounded once to FP32. */
inline float fma32(float a, float b, float c) {
    return float(double(a) * double(b) + double(c));
}

inline float exp32(double x) { return float(std::exp(x)); }
inline float exp_online(float x) { return float(std::exp(double(x))); }

struct Split3 {
    float p0, p1, p2;
};

inline Split3 split3(float p) {
    float p0 = bf_round(p);
    float r1 = sub32(p, p0);
    float p1 = bf_round(r1);
    float r2 = sub32(r1, p1);
    float p2 = bf_round(r2);
    return {p0, p1, p2};
}

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 2685821657736338717ull;
    }
    uint32_t next32() { return uint32_t(next() >> 32); }
    float unit() { return float(next32() >> 8) * (1.0f / float(1u << 24)); }
    Bf scaled_weight(uint32_t cols) {
        float amp = 1.0f / std::sqrt(float(cols));
        return bf16_from_f32((unit() - 0.5f) * 2.0f * amp);
    }
};

inline uint32_t gray4(uint32_t p) { return p ^ (p >> 1); }

inline void reduce_masks(float v[16], const int masks[4]) {
    for (int step = 0; step < 4; ++step) {
        float next[16];
        for (int i = 0; i < 16; ++i)
            next[i] = add32(v[i], v[i ^ masks[step]]);
        std::copy(std::begin(next), std::end(next), v);
    }
}

/* Simulates the 16-lane strict reduction tree and a Gray-mapped DPP tree.
 * Both return the same BF16 output for identical inputs. */
inline std::vector<Bf> attention_lanes(const std::vector<Bf> &qkv, uint32_t tokens,
                                       uint32_t heads, uint32_t head_dim, bool dpp) {
    std::vector<Bf> out(size_t(tokens) * heads * head_dim, 0);
    const size_t token_stride = size_t(3) * heads * head_dim;
    const size_t part = size_t(heads) * head_dim;
    const int strict_masks[4] = {8, 4, 2, 1};
    const int dpp_masks[4] = {15, 7, 3, 1};
    for (uint32_t h = 0; h < heads; ++h) {
        for (uint32_t qt = 0; qt < tokens; ++qt) {
            const Bf *qp = qkv.data() + size_t(qt) * token_stride + h * head_dim;
            float acc[64] = {};
            float m = -std::numeric_limits<float>::infinity();
            float l = 0.f;
            for (uint32_t kt = 0; kt < tokens; ++kt) {
                const Bf *kp = qkv.data() + size_t(kt) * token_stride + part + h * head_dim;
                const Bf *vp = qkv.data() + size_t(kt) * token_stride + 2 * part + h * head_dim;
                float partial[16] = {};
                for (uint32_t phys = 0; phys < 16; ++phys) {
                    uint32_t logical = dpp ? gray4(phys) : phys;
                    float d = 0.f;
                    for (uint32_t j = 0; j < 4; ++j) {
                        uint32_t di = logical * 4 + j;
                        d = add32(d, mul32(f32_from_bf16(qp[di]), f32_from_bf16(kp[di])));
                    }
                    partial[phys] = d;
                }
                reduce_masks(partial, dpp ? dpp_masks : strict_masks);
                float score = mul32(partial[0], 0.125f);
                float nm = std::max(m, score);
                float alpha = exp_online(m - nm);
                float p = exp_online(score - nm);
                l = add32(mul32(l, alpha), p);
                for (uint32_t d = 0; d < head_dim; ++d)
                    acc[d] = add32(mul32(acc[d], alpha),
                                   mul32(p, f32_from_bf16(vp[d])));
                m = nm;
            }
            float inv = l > 0.f ? div32(1.f, l) : 0.f;
            for (uint32_t d = 0; d < head_dim; ++d)
                out[(size_t(qt) * heads + h) * head_dim + d] =
                    bf16_from_f32(mul32(acc[d], inv));
        }
    }
    return out;
}

inline std::vector<float> attention_scores(const std::vector<Bf> &qkv, uint32_t tokens,
                                           uint32_t heads, uint32_t head_dim) {
    std::vector<float> scores(size_t(heads) * tokens * tokens, 0.f);
    const size_t token_stride = size_t(3) * heads * head_dim;
    const size_t part = size_t(heads) * head_dim;
    for (uint32_t h = 0; h < heads; ++h) {
        for (uint32_t qt = 0; qt < tokens; ++qt) {
            const Bf *qp = qkv.data() + size_t(qt) * token_stride + h * head_dim;
            for (uint32_t kt = 0; kt < tokens; ++kt) {
                const Bf *kp = qkv.data() + size_t(kt) * token_stride + part + h * head_dim;
                float partial[16] = {};
                for (uint32_t l = 0; l < 16; ++l) {
                    float d = 0.f;
                    for (uint32_t j = 0; j < 4; ++j) {
                        uint32_t di = l * 4 + j;
                        d = add32(d, mul32(f32_from_bf16(qp[di]), f32_from_bf16(kp[di])));
                    }
                    partial[l] = d;
                }
                const int masks[4] = {8, 4, 2, 1};
                reduce_masks(partial, masks);
                scores[(size_t(h) * tokens + qt) * tokens + kt] = mul32(partial[0], 0.125f);
            }
        }
    }
    return scores;
}

/* Blockwise FA-2 with exact 3-term Ozaki P splitting. Bc = 64 matches A4's
 * cancellation and 1e6 probability checks. */
inline std::vector<Bf> attention_ozaki3(const std::vector<Bf> &qkv, uint32_t tokens,
                                        uint32_t heads, uint32_t head_dim, uint32_t bc = 64,
                                        bool split_ozaki = true) {
    auto scores = attention_scores(qkv, tokens, heads, head_dim);
    std::vector<Bf> out(size_t(tokens) * heads * head_dim, 0);
    const size_t part = size_t(heads) * head_dim;
    for (uint32_t h = 0; h < heads; ++h) {
        std::vector<float> acc(size_t(tokens) * head_dim, 0.f);
        std::vector<float> m(tokens, -std::numeric_limits<float>::infinity());
        std::vector<float> l(tokens, 0.f);
        for (uint32_t b0 = 0; b0 < tokens; b0 += bc) {
            uint32_t bn = std::min(bc, tokens - b0);
            for (uint32_t qt = 0; qt < tokens; ++qt) {
                const float *row = scores.data() + (size_t(h) * tokens + qt) * tokens + b0;
                float nm = -std::numeric_limits<float>::infinity();
                for (uint32_t i = 0; i < bn; ++i) nm = std::max(nm, row[i]);
                nm = std::max(m[qt], nm);
                float alpha = exp_online(m[qt] - nm);
                std::vector<float> pv(bn);
                for (uint32_t i = 0; i < bn; ++i) pv[i] = exp_online(row[i] - nm);
                float sum = 0.f;
                for (uint32_t i = 0; i < bn; ++i) sum = add32(sum, pv[i]);
                l[qt] = fma32(l[qt], alpha, sum);
                float *a = acc.data() + size_t(qt) * head_dim;
                for (uint32_t d = 0; d < head_dim; ++d) a[d] = mul32(a[d], alpha);
                std::vector<std::array<float, 3>> pp(bn);
                if (split_ozaki) {
                    for (uint32_t i = 0; i < bn; ++i) {
                        Split3 s = split3(pv[i]);
                        pp[i] = {s.p0, s.p1, s.p2};
                    }
                } else {
                    for (uint32_t i = 0; i < bn; ++i) pp[i] = {pv[i], 0.f, 0.f};
                }
                for (int term = split_ozaki ? 2 : 0; term >= 0; --term) {
                    for (uint32_t i = 0; i < bn; ++i) {
                        const Bf *vp = qkv.data() +
                            size_t(b0 + i) * (3 * heads * head_dim) + 2 * part + h * head_dim;
                        float pi = pp[i][size_t(term)];
                        for (uint32_t d = 0; d < head_dim; ++d)
                            a[d] = add32(a[d], mul32(pi, f32_from_bf16(vp[d])));
                    }
                }
                m[qt] = nm;
            }
        }
        for (uint32_t qt = 0; qt < tokens; ++qt) {
            float inv = l[qt] > 0.f ? div32(1.f, l[qt]) : 0.f;
            for (uint32_t d = 0; d < head_dim; ++d)
                out[(size_t(qt) * heads + h) * head_dim + d] =
                    bf16_from_f32(mul32(acc[size_t(qt) * head_dim + d], inv));
        }
    }
    return out;
}

struct CancelResult {
    Bf strict;
    Bf term1;
    Bf ozaki2;
    Bf ozaki3;
};

inline CancelResult cancellation(int tokens) {
    std::vector<float> sc(tokens, 0.f), v(tokens, 0.f);
    sc[0] = -0.125f;
    v[0] = 1.f;
    v[1] = -113.f / 128.f;
    float m = -std::numeric_limits<float>::infinity();
    float l = 0.f;
    float acc = 0.f;
    for (int k = 0; k < tokens; ++k) {
        float nm = std::max(m, sc[size_t(k)]);
        float a = exp32(double(m) - double(nm));
        float p = exp32(double(sc[size_t(k)]) - double(nm));
        l = fma32(l, a, p);
        acc = fma32(p, v[size_t(k)], mul32(acc, a));
        m = nm;
    }
    float pden = 0.f;
    for (int k = 0; k < tokens; ++k) pden = add32(pden, exp32(double(sc[size_t(k)])));
    float n0 = 0.f, n1 = 0.f, n2 = 0.f;
    for (int k = 0; k < tokens; ++k) {
        float pe = exp32(double(sc[size_t(k)]));
        Split3 s = split3(pe);
        n0 = add32(n0, mul32(s.p0, v[size_t(k)]));
        n1 = add32(n1, mul32(s.p1, v[size_t(k)]));
        n2 = add32(n2, mul32(s.p2, v[size_t(k)]));
    }
    float t1 = n0;
    float t2 = add32(n1, n0);
    float t3 = add32(add32(n2, n1), n0);
    return {bf16_from_f32(div32(acc, l)),
            bf16_from_f32(div32(t1, pden)),
            bf16_from_f32(div32(t2, pden)),
            bf16_from_f32(div32(t3, pden))};
}

/* Vision block oracle. Stage boundaries match vision.cpp's unfused V1b
 * epilogue points so every rounding boundary is checked explicitly. */
struct Geometry {
    uint32_t hidden = 256;
    uint32_t heads = 4;
    uint32_t head_dim = 64;
    uint32_t inter = 128;
};

struct BlockWeights {
    std::vector<Bf> wqkv, bqkv, wo, bo, mlp_w1, mlp_w2, norm1, norm2;
};

inline BlockWeights make_weights(const Geometry &g, Rng &rng) {
    BlockWeights w;
    w.wqkv.resize(size_t(3) * g.hidden * g.hidden);
    for (auto &x : w.wqkv) x = rng.scaled_weight(g.hidden);
    w.bqkv.resize(3 * g.hidden);
    for (auto &x : w.bqkv) x = bf16_from_f32((rng.unit() - 0.5f) * 0.02f);
    w.wo.resize(size_t(g.hidden) * g.hidden);
    for (auto &x : w.wo) x = rng.scaled_weight(g.hidden);
    w.bo.resize(g.hidden);
    for (auto &x : w.bo) x = bf16_from_f32((rng.unit() - 0.5f) * 0.02f);
    w.mlp_w1.resize(size_t(2 * g.inter) * g.hidden);
    for (auto &x : w.mlp_w1) x = rng.scaled_weight(g.hidden);
    w.mlp_w2.resize(size_t(g.hidden) * g.inter);
    for (auto &x : w.mlp_w2) x = rng.scaled_weight(g.inter);
    w.norm1.resize(g.hidden);
    w.norm2.resize(g.hidden);
    for (auto &x : w.norm1) x = bf16_from_f32(1.0f + (rng.unit() - 0.5f) * 0.1f);
    for (auto &x : w.norm2) x = bf16_from_f32(1.0f + (rng.unit() - 0.5f) * 0.1f);
    return w;
}

inline std::vector<float> gemm_f32(const std::vector<Bf> &x, uint32_t rows, uint32_t cols,
                                   const std::vector<Bf> &w, uint32_t out_cols) {
    std::vector<float> y(size_t(rows) * out_cols, 0.f);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < out_cols; ++c) {
            float acc = 0.f;
            for (uint32_t k = 0; k < cols; ++k)
                acc = fma32(f32_from_bf16(x[size_t(r) * cols + k]),
                            f32_from_bf16(w[size_t(c) * cols + k]), acc);
            y[size_t(r) * out_cols + c] = acc;
        }
    }
    return y;
}

inline std::vector<Bf> cast_bf16(const std::vector<float> &x) {
    std::vector<Bf> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = bf16_from_f32(x[i]);
    return out;
}

inline std::vector<Bf> add_bf16(const std::vector<Bf> &a, const std::vector<Bf> &b) {
    std::vector<Bf> out(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        out[i] = bf16_from_f32(add32(f32_from_bf16(a[i]), f32_from_bf16(b[i])));
    return out;
}

inline std::vector<Bf> add_bias_cast(const std::vector<float> &x, const std::vector<Bf> &bias,
                                     uint32_t rows, uint32_t cols) {
    std::vector<Bf> y(x.size());
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < cols; ++c) {
            size_t i = size_t(r) * cols + c;
            y[i] = bf16_from_f32(add32(x[i], f32_from_bf16(bias[c])));
        }
    return y;
}

inline std::vector<Bf> rmsnorm(const std::vector<Bf> &x, const std::vector<Bf> &w,
                               uint32_t rows, uint32_t cols, float eps) {
    std::vector<Bf> y(x.size());
    for (uint32_t r = 0; r < rows; ++r) {
        float ss = 0.f;
        for (uint32_t c = 0; c < cols; ++c) {
            float v = f32_from_bf16(x[size_t(r) * cols + c]);
            ss = fma32(v, v, ss);
        }
        float inv = div32(1.f, float(std::sqrt(double(add32(div32(ss, float(cols)), eps)))));
        for (uint32_t c = 0; c < cols; ++c) {
            size_t i = size_t(r) * cols + c;
            y[i] = bf16_from_f32(mul32(mul32(f32_from_bf16(x[i]), inv),
                                       f32_from_bf16(w[c])));
        }
    }
    return y;
}

inline void rope_qk(std::vector<Bf> &qkv, uint32_t n_h, uint32_t n_w, uint32_t heads,
                    uint32_t head_dim) {
    static constexpr float kInv[16] = {
        1.f, 0.562341325f, 0.316227766f, 0.177827941f, 0.1f,
        0.0562341325f, 0.0316227766f, 0.0177827941f, 0.01f, 0.00562341325f,
        0.00316227766f, 0.00177827941f, 0.001f, 0.000562341325f, 0.000316227766f,
        0.000177827941f};
    uint32_t tokens = n_h * n_w;
    for (uint32_t tok = 0; tok < tokens; ++tok) {
        uint32_t ih = tok / n_w, iw = tok % n_w;
        for (uint32_t h = 0; h < heads; ++h) {
            for (uint32_t pair = 0; pair < 32; ++pair) {
                float pos = float(pair < 16 ? ih : iw);
                float phase = mul32(pos, kInv[pair % 16]);
                float s = std::sin(phase);
                float c = std::cos(phase);
                for (int part = 0; part < 2; ++part) {
                    size_t base = size_t(tok) * (3 * heads * head_dim) +
                                  size_t(part) * heads * head_dim + size_t(h) * head_dim;
                    float a = f32_from_bf16(qkv[base + pair]);
                    float b = f32_from_bf16(qkv[base + pair + 32]);
                    qkv[base + pair] = bf16_from_f32(sub32(mul32(a, c), mul32(b, s)));
                    qkv[base + pair + 32] = bf16_from_f32(add32(mul32(b, c), mul32(a, s)));
                }
            }
        }
    }
}

inline std::vector<Bf> silu_mul(const std::vector<Bf> &w1, uint32_t rows, uint32_t inter) {
    std::vector<Bf> y(size_t(rows) * inter);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t j = 0; j < inter; ++j) {
            float g = f32_from_bf16(w1[size_t(r) * 2 * inter + j]);
            float u = f32_from_bf16(w1[size_t(r) * 2 * inter + inter + j]);
            float s = bf_round(div32(g, add32(1.f, std::exp(-g))));
            y[size_t(r) * inter + j] = bf16_from_f32(mul32(s, u));
        }
    return y;
}

struct EpiloguePolicy {
    bool round_residual = true;
    bool round_w1 = true;
    bool round_w2 = true;
};

struct StageTrace {
    std::vector<std::vector<Bf>> stages;
    std::vector<Bf> final;
};

enum class AttentionMode { Strict, Dpp, Ozaki3, BlockFp32 };

/* Runs a stack of vision blocks. Baseline uses the unfused operation order;
 * the fused flag groups the same rounding boundaries into V1b's five
 * epilogues. dpp swaps the Gray-mapped lane reduction; ozaki3 swaps the
 * attention accumulation. */
inline StageTrace run_vision(const Geometry &g, const BlockWeights &w,
                             const std::vector<Bf> &patches, uint32_t tokens,
                             uint32_t n_h, uint32_t n_w, uint32_t blocks,
                             bool fused, AttentionMode mode,
                             const EpiloguePolicy &policy = {}) {
    StageTrace trace;
    std::vector<Bf> x = patches;
    for (uint32_t b = 0; b < blocks; ++b) {
        auto n1 = rmsnorm(x, w.norm1, tokens, g.hidden, 1e-6f);
        auto qkv_f = gemm_f32(n1, tokens, g.hidden, w.wqkv, 3 * g.hidden);
        auto qkv = add_bias_cast(qkv_f, w.bqkv, tokens, 3 * g.hidden);
        rope_qk(qkv, n_h, n_w, g.heads, g.head_dim);
        trace.stages.push_back(n1);
        trace.stages.push_back(qkv);

        std::vector<Bf> attn;
        if (mode == AttentionMode::Ozaki3 || mode == AttentionMode::BlockFp32)
            attn = attention_ozaki3(qkv, tokens, g.heads, g.head_dim, 64,
                                    mode == AttentionMode::Ozaki3);
        else
            attn = attention_lanes(qkv, tokens, g.heads, g.head_dim,
                                   mode == AttentionMode::Dpp);
        trace.stages.push_back(attn);

        auto wo_f = gemm_f32(attn, tokens, g.hidden, w.wo, g.hidden);
        std::vector<Bf> y = add_bias_cast(wo_f, w.bo, tokens, g.hidden);
        std::vector<Bf> x1;
        if (fused && !policy.round_residual) {
            /* Skipping the BF16 rounded wo+bias intermediate is a negative
             * control: it must differ from the baseline trace. */
            x1.resize(x.size());
            for (uint32_t r = 0; r < tokens; ++r)
                for (uint32_t c = 0; c < g.hidden; ++c) {
                    size_t i = size_t(r) * g.hidden + c;
                    float s = add32(wo_f[i], f32_from_bf16(w.bo[c]));
                    x1[i] = bf16_from_f32(add32(f32_from_bf16(x[i]), s));
                }
        } else {
            x1 = add_bf16(x, y);
        }
        trace.stages.push_back(x1);

        auto n2 = rmsnorm(x1, w.norm2, tokens, g.hidden, 1e-6f);
        trace.stages.push_back(n2);

        auto w1_f = gemm_f32(n2, tokens, g.hidden, w.mlp_w1, 2 * g.inter);
        std::vector<Bf> w1 = cast_bf16(w1_f);
        trace.stages.push_back(w1);
        std::vector<Bf> mid;
        if (fused && !policy.round_w1) {
            /* Feed unrounded gate/up values into SiLU as a negative control. */
            mid.resize(size_t(tokens) * g.inter);
            for (uint32_t r = 0; r < tokens; ++r)
                for (uint32_t j = 0; j < g.inter; ++j) {
                    float gv = w1_f[size_t(r) * 2 * g.inter + j];
                    float uv = w1_f[size_t(r) * 2 * g.inter + g.inter + j];
                    float s = bf_round(div32(gv, add32(1.f, std::exp(-gv))));
                    mid[size_t(r) * g.inter + j] = bf16_from_f32(mul32(s, uv));
                }
        } else {
            mid = silu_mul(w1, tokens, g.inter);
        }
        trace.stages.push_back(mid);

        auto w2_f = gemm_f32(mid, tokens, g.inter, w.mlp_w2, g.hidden);
        std::vector<Bf> b2 = cast_bf16(w2_f);
        std::vector<Bf> xout;
        if (fused && !policy.round_w2) {
            xout.resize(x1.size());
            for (size_t i = 0; i < x1.size(); ++i)
                xout[i] = bf16_from_f32(add32(f32_from_bf16(x1[i]), w2_f[i]));
        } else {
            xout = add_bf16(x1, b2);
        }
        trace.stages.push_back(xout);
        x = xout;
    }
    trace.final = x;
    return trace;
}

} // namespace vision_exact

#endif
