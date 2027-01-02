#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__HIPCC__)
#define GDP_WY_HD __host__ __device__
#else
#define GDP_WY_HD
#endif

namespace gdp_wy {

inline constexpr int K = 128;
inline constexpr int V = 64;
inline constexpr int R = 3;
inline constexpr int C = K + R * (K + V); // 704
inline constexpr int B = 16;              // tokens per WY chunk
inline constexpr int L = R * B;           // 48 rank-1 micro-steps per WY chunk
inline constexpr int SUPER_CHUNKS = 8;    // <= 128 tokens per MALL-resident super-chunk
inline constexpr int V_TILE = 8;          // Stage 2 output rows per CTA (8 CTAs/head)
inline constexpr int MAX_HEADS = 40;
inline constexpr int MAX_TOKENS = 4096;

inline constexpr float l2_eps = 1.0e-6f;
inline constexpr float rms_eps = 1.0e-5f;
inline constexpr float floor_log = -20.0f;
inline constexpr float inv_sqrt_k = 0.08838834764831844f; // 1.0f / sqrtf(128.0f)

inline constexpr size_t MAX_BUDGET_BYTES = 240ULL * 1024ULL * 1024ULL; // 251,658,240 B

// Distinct nonfinite quiet-NaN poison words for parity and overwrite checks.
inline constexpr uint32_t POISON_OUT_A = 0x7fc15501u;
inline constexpr uint32_t POISON_OUT_B = 0x7fc23302u;
inline constexpr uint32_t POISON_STATE_A = 0x7fc36603u;
inline constexpr uint32_t POISON_STATE_B = 0x7fc47704u;
inline constexpr uint32_t POISON_HIST_A = 0x7fc58805u;
inline constexpr uint32_t POISON_HIST_B = 0x7fc69906u;

inline constexpr uint32_t ERR_NONE = 0u;
inline constexpr uint32_t ERR_NONFINITE = 1u << 0;
inline constexpr uint32_t ERR_BAD_DECAY_A = 1u << 1;
inline constexpr uint32_t ERR_BAD_SHAPE = 1u << 2;

struct alignas(16) Row {
    float k[R][K];
    float v[R][V];
    float beta[R];
    float decay;
    float q[K];
    float gate[V];
};
static_assert(sizeof(Row) == 772 * 4);

// MALL-friendly intermediate workspace for one (chunk, head) in Arm B.
// Layouts are pre-transposed for coalesced Stage-2 reads.
struct alignas(16) ChunkWork {
    float wq_t[K][L + B]; // [128, 64]: cols 0..47 = W, cols 48..63 = Q_scaled
    float k_dec[L][K];    // [48, 128]: exp(G_end - G_u) * K_u (raw K during Stage 1)
    float u_t[V][L];      // [64, 48]:  U^T (b_u * V_u^T during Stage 1)
    float m_qk[L][B];     // [48, 16]:  causal scaled intra-chunk K-Q matrix
    float gate[B][V];     // [16, 64]:  silu(gate)
    float d_chunk;        // prod_{t=0}^{15} d_t in [0, 1]
    uint32_t pad[3];
};
static_assert(sizeof(ChunkWork) % 16 == 0);
static_assert(sizeof(ChunkWork) == (128 * 64 + 48 * 128 + 64 * 48 + 48 * 16 + 16 * 64 + 4) * 4);

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

GDP_WY_HD inline float wy_mac(float x, float y, float z) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float out;
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(out) : "v"(x), "v"(y), "v"(z));
    return out;
#else
    return ::fmaf(x, y, z);
#endif
}

GDP_WY_HD inline float wy_add(float x, float y) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float out;
    asm("v_add_f32 %0, %1, %2" : "=v"(out) : "v"(x), "v"(y));
    return out;
#else
    return x + y;
#endif
}

GDP_WY_HD inline float wy_sub(float x, float y) {
    return wy_add(x, -y);
}

GDP_WY_HD inline bool wy_isfinite(float x) {
    return std::isfinite(x);
}

GDP_WY_HD inline void advance_hist(float* history, const float* raw, int stride, int count) {
    for (int j = 0; j < 3; ++j) {
        const int pos = count + j;
        history[j] = pos < 3 ? history[pos] : raw[(pos - 3) * stride];
    }
}

GDP_WY_HD inline float wy_silu_checked(float x, uint32_t& err) {
    if (!wy_isfinite(x)) {
        err |= ERR_NONFINITE;
        return 0.0f;
    }
    const float y = x / wy_add(1.0f, ::expf(-x));
    if (!wy_isfinite(y)) {
        err |= ERR_NONFINITE;
        return 0.0f;
    }
    return y;
}

GDP_WY_HD inline float wy_sigmoid_checked(float x, uint32_t& err) {
    if (!wy_isfinite(x)) {
        err |= ERR_NONFINITE;
        return 0.0f;
    }
    const float y = 1.0f / wy_add(1.0f, ::expf(-x));
    if (!wy_isfinite(y)) {
        err |= ERR_NONFINITE;
        return 0.0f;
    }
    return y;
}

GDP_WY_HD inline float wy_decay_checked(float alpha, float bias, float a, uint32_t& err) {
    if (!wy_isfinite(alpha) || !wy_isfinite(bias) || !wy_isfinite(a)) {
        err |= ERR_NONFINITE;
        return 0.0f;
    }
    if (a >= 0.0f) {
        err |= ERR_BAD_DECAY_A;
        return 0.0f;
    }
    const float x = wy_add(alpha, bias);
    float sp;
    if (x > 20.0f) {
        sp = x;
    } else {
        const float e = ::expf(x);
        if (e < 0x1p-12f) {
            sp = wy_mac(-0.5f * e, e, e);
        } else {
            const float u = wy_add(1.0f, e);
            sp = (u == 1.0f) ? e : (::logf(u) * (e / wy_sub(u, 1.0f)));
        }
    }
    const float raw_g = a * sp;
    const float g = raw_g < floor_log ? floor_log : (raw_g > 0.0f ? 0.0f : raw_g);
    return ::expf(g == 0.0f ? 0.0f : g);
}

inline int validate_heads(int h) {
    if (h < 1 || h > MAX_HEADS) throw std::invalid_argument("head count out of range [1, 40]");
    return h;
}

inline int validate_tokens(int m) {
    if (m < 1 || m > MAX_TOKENS) throw std::invalid_argument("token count out of range [1, 4096]");
    return m;
}

inline int num_chunks_for(int m) {
    return (m + B - 1) / B;
}

inline float checked_host(float x) {
    if (!std::isfinite(x)) throw std::domain_error("non-finite GDP value");
    return x;
}

inline float silu_host(float x) {
    return checked_host(x) / wy_add(1.0f, std::exp(-x));
}

inline float decay_host(float alpha, float bias, float a) {
    if (checked_host(a) >= 0.0f) throw std::domain_error("expected negative decay coefficient");
    const float x = wy_add(checked_host(alpha), checked_host(bias));
    const float sp = x > 20.0f ? x : std::log1p(std::exp(x));
    const float g = std::clamp(a * sp, floor_log, 0.0f);
    return std::exp(g == 0.0f ? 0.0f : g);
}

template <int N>
inline float dot_host(const float* a, const float* b) {
    static_assert(N == K || N == V);
    float lanes[N / 4]{};
    for (int i = 0; i < N; ++i) lanes[i / 4] = wy_mac(a[i], b[i], lanes[i / 4]);
    for (int d = N / 8; d > 0; d /= 2) {
        for (int i = 0; i < d; ++i) lanes[i] = wy_add(lanes[i], lanes[i + d]);
    }
    return checked_host(lanes[0]);
}

inline void normalize_host(float (&x)[K]) {
    const float inv = 1.0f / std::sqrt(wy_add(dot_host<K>(x, x), l2_eps));
    for (float& y : x) y *= inv;
}

// Strict whole-token unsigned 32-bit decimal parser.
// Rejects empty strings, whitespace, signs, hex, trailing garbage, and overflow.
inline bool parse_u32_strict(const char* text, uint32_t& out) {
    if (!text || text[0] == '\0') return false;
    uint64_t val = 0;
    for (const char* p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        val = val * 10u + static_cast<uint64_t>(*p - '0');
        if (val > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
    }
    out = static_cast<uint32_t>(val);
    return true;
}

inline bool checked_mul_size(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool checked_add_size(size_t a, size_t b, size_t& out) {
    if (a > std::numeric_limits<size_t>::max() - b) return false;
    out = a + b;
    return true;
}

// Whole-run memory preflight planner. Checks total host + device bytes against MAX_BUDGET_BYTES.
struct BudgetPlan {
    size_t host_bytes = 0;
    size_t device_bytes = 0;
    size_t total_bytes = 0;
    size_t work_bytes = 0;
    size_t row_bytes = 0;
    bool fits = false;
};

inline BudgetPlan plan_bench_budget(int h, int m, size_t flush_bytes, size_t max_budget = MAX_BUDGET_BYTES) {
    BudgetPlan plan{};
    if (h < 1 || h > MAX_HEADS || m < 1 || m > MAX_TOKENS) return plan;
    const size_t H = static_cast<size_t>(h);
    const size_t M = static_cast<size_t>(m);
    const size_t nc = static_cast<size_t>(num_chunks_for(m));
    const size_t sc_slots = std::min<size_t>(nc, static_cast<size_t>(SUPER_CHUNKS));

    size_t n_raw = 0, n_alpha = 0, n_beta = 0, n_gate = 0, n_conv = 0;
    size_t n_s = 0, n_hist = 0, n_out = 0, n_rows = 0, n_work = 0;
    bool ok = true;
    ok &= checked_mul_size(M * H, C, n_raw);
    ok &= checked_mul_size(M, H, n_alpha);
    ok &= checked_mul_size(M * R, H, n_beta);
    ok &= checked_mul_size(M * H, V, n_gate);
    ok &= checked_mul_size(H * C, 4, n_conv);
    ok &= checked_mul_size(H * V, K, n_s);
    ok &= checked_mul_size(H * C, 3, n_hist);
    ok &= checked_mul_size(M * H, V, n_out);
    ok &= checked_mul_size(M, H, n_rows);
    ok &= checked_mul_size(sc_slots, H, n_work);

    size_t b_raw = 0, b_alpha = 0, b_beta = 0, b_gate = 0, b_conv = 0;
    size_t b_ab = 0, b_norm = 0, b_s = 0, b_hist = 0, b_out = 0;
    size_t b_rows = 0, b_work = 0;
    ok &= checked_mul_size(n_raw, sizeof(float), b_raw);
    ok &= checked_mul_size(n_alpha, sizeof(float), b_alpha);
    ok &= checked_mul_size(n_beta, sizeof(float), b_beta);
    ok &= checked_mul_size(n_gate, sizeof(float), b_gate);
    ok &= checked_mul_size(n_conv, sizeof(float), b_conv);
    ok &= checked_mul_size(H * 2, sizeof(float), b_ab);
    ok &= checked_mul_size(H * V, sizeof(float), b_norm);
    ok &= checked_mul_size(n_s, sizeof(float), b_s);
    ok &= checked_mul_size(n_hist, sizeof(float), b_hist);
    ok &= checked_mul_size(n_out, sizeof(float), b_out);
    ok &= checked_mul_size(n_rows, sizeof(Row), b_rows);
    ok &= checked_mul_size(n_work, sizeof(ChunkWork), b_work);

    size_t inputs = 0;
    ok &= checked_add_size(inputs, b_raw, inputs);
    ok &= checked_add_size(inputs, b_alpha, inputs);
    ok &= checked_add_size(inputs, b_beta, inputs);
    ok &= checked_add_size(inputs, b_gate, inputs);
    ok &= checked_add_size(inputs, b_conv, inputs);
    ok &= checked_add_size(inputs, b_ab, inputs);
    ok &= checked_add_size(inputs, b_norm, inputs);
    ok &= checked_add_size(inputs, b_s, inputs);
    ok &= checked_add_size(inputs, b_hist, inputs);

    // Host: inputs + ref(out, s, hist) + got(out, s, hist)
    size_t one_result = 0;
    ok &= checked_add_size(one_result, b_out, one_result);
    ok &= checked_add_size(one_result, b_s, one_result);
    ok &= checked_add_size(one_result, b_hist, one_result);

    size_t host = inputs;
    ok &= checked_add_size(host, one_result, host);
    ok &= checked_add_size(host, one_result, host);

    // Device: inputs + Arm A(rows, out, s, hist) + Arm B(work, out, s, hist) + d_err + flush
    size_t dev = inputs;
    ok &= checked_add_size(dev, b_rows, dev);
    ok &= checked_add_size(dev, one_result, dev);
    ok &= checked_add_size(dev, b_work, dev);
    ok &= checked_add_size(dev, one_result, dev);
    ok &= checked_add_size(dev, sizeof(uint32_t), dev);
    ok &= checked_add_size(dev, flush_bytes, dev);

    size_t total = 0;
    ok &= checked_add_size(host, dev, total);
    if (!ok) return plan;

    plan.host_bytes = host;
    plan.device_bytes = dev;
    plan.total_bytes = total;
    plan.work_bytes = b_work;
    plan.row_bytes = b_rows;
    plan.fits = total < max_budget;
    return plan;
}

using Floats = std::vector<float>;

struct PrefillState {
    int h;
    Floats s;    // [H, V, K]
    Floats hist; // [H*C, 3], oldest tap first
    explicit PrefillState(int heads)
        : h(validate_heads(heads)), s(size_t(h) * V * K), hist(size_t(h) * C * 3) {}
};

struct PrefillBatch {
    int h;
    int m;
    Floats raw;   // [M, H, C]
    Floats alpha; // [M, H]
    Floats beta;  // [M, R, H]
    Floats gate;  // [M, H, V]
    Floats conv;  // [H*C, 4]
    Floats a;     // [H]
    Floats bias;  // [H]
    Floats norm;  // [H, V]
    PrefillBatch(int heads, int tokens)
        : h(validate_heads(heads)),
          m(validate_tokens(tokens)),
          raw(size_t(m) * h * C),
          alpha(size_t(m) * h),
          beta(size_t(m) * R * h),
          gate(size_t(m) * h * V),
          conv(size_t(h) * C * 4),
          a(size_t(h)),
          bias(size_t(h)),
          norm(size_t(h) * V) {}
};

struct PrefillOutput {
    Floats out;  // [M, H, V]
    Floats s;    // [H, V, K]
    Floats hist; // [H*C, 3]
};

inline Row prepare_row_host(const PrefillBatch& b, const PrefillState& base, int t, int h) {
    const int H = b.h;
    const int i = t * H + h;
    auto mix = [&](int c) {
        float acc = 0.0f;
        for (int j = 0; j < 4; ++j) {
            const int gpos = t + j - 3;
            const float x = gpos < 0 ? base.hist[size_t(c) * 3 + (gpos + 3)]
                                     : b.raw[size_t(gpos) * H * C + c];
            acc = wy_mac(x, b.conv[size_t(c) * 4 + j], acc);
        }
        return silu_host(acc);
    };
    Row p{};
    for (int j = 0; j < K; ++j) p.q[j] = mix(h * K + j);
    normalize_host(p.q);
    for (int r = 0; r < R; ++r) {
        const int slot = r * H + h;
        for (int j = 0; j < K; ++j) p.k[r][j] = mix((H + slot) * K + j);
        normalize_host(p.k[r]);
        for (int j = 0; j < V; ++j) p.v[r][j] = mix((1 + R) * H * K + slot * V + j);
        p.beta[r] = 1.0f / wy_add(1.0f, std::exp(-checked_host(b.beta[size_t(t * R + r) * H + h])));
    }
    p.decay = decay_host(b.alpha[i], b.bias[h], b.a[h]);
    for (int j = 0; j < V; ++j) p.gate[j] = silu_host(b.gate[size_t(i) * V + j]);
    return p;
}

inline void update_row_host(float* s, const Row& p, int v) {
    for (int j = 0; j < K; ++j) s[j] *= p.decay;
    for (int r = 0; r < R; ++r) {
        const float delta = wy_sub(p.v[r][v], dot_host<K>(s, p.k[r])) * p.beta[r];
        for (int j = 0; j < K; ++j) s[j] = checked_host(wy_mac(delta, p.k[r][j], s[j]));
    }
}

inline void advance_all_hist_host(const PrefillBatch& b, const PrefillState& base, Floats& out_hist) {
    const int stride = b.h * C;
    out_hist = base.hist;
    for (int c = 0; c < stride; ++c) {
        float w[3] = {base.hist[size_t(c) * 3], base.hist[size_t(c) * 3 + 1],
                      base.hist[size_t(c) * 3 + 2]};
        for (int j = 0; j < 3; ++j) {
            const int pos = b.m + j;
            out_hist[size_t(c) * 3 + j] = pos < 3 ? w[pos] : b.raw[size_t(pos - 3) * stride + c];
        }
    }
}

// Arm A CPU oracle: sequential token-by-token recurrence matching gdp_m4_spec.hpp.
inline PrefillOutput gdp_prefill_seq_cpu(const PrefillBatch& b, const PrefillState& base) {
    if (b.h != base.h) throw std::invalid_argument("head count mismatch");
    const int H = b.h, M = b.m;
    PrefillOutput res{Floats(size_t(M) * H * V), Floats(size_t(H) * V * K), Floats(size_t(H) * C * 3)};
    std::vector<Row> rows(static_cast<size_t>(M));
    for (int h = 0; h < H; ++h) {
        for (int t = 0; t < M; ++t) rows[t] = prepare_row_host(b, base, t, h);
        for (int v = 0; v < V; ++v) {
            const size_t offset = (size_t(h) * V + v) * K;
            float row[K];
            std::copy_n(&base.s[offset], K, row);
            for (int t = 0; t < M; ++t) {
                const Row& p = rows[t];
                update_row_host(row, p, v);
                const float core = dot_host<K>(row, p.q) * inv_sqrt_k;
                res.out[(size_t(t) * H + h) * V + v] = core * p.gate[v];
            }
            std::copy_n(row, K, &res.s[offset]);
        }
        for (int t = 0; t < M; ++t) {
            float* g = &res.out[(size_t(t) * H + h) * V];
            const float inv = 1.0f / std::sqrt(wy_add(dot_host<V>(g, g) / float(V), rms_eps));
            for (int v = 0; v < V; ++v) g[v] = checked_host((g[v] * inv) * b.norm[size_t(h) * V + v]);
        }
    }
    advance_all_hist_host(b, base, res.hist);
    return res;
}

// Block-doubling exact inversion of unit lower-triangular (I + A) for L = 48 = 16 * 3.
// Level 0: 16 independent 3x3 blocks (closed form).
// Levels 1..4: off-diagonal T_{10} = -(T_{11} * (A_{10} * T_{00})) for block sizes 3, 6, 12, 24.
template <int Stride>
inline void invert_unit_lower_48(const float (&A)[L][Stride], float (&T)[L][Stride]) {
    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < L; ++j) T[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    for (int t = 0; t < B; ++t) {
        const int o = t * R;
        const float a10 = A[o + 1][o + 0];
        const float a20 = A[o + 2][o + 0];
        const float a21 = A[o + 2][o + 1];
        T[o + 1][o + 0] = -a10;
        T[o + 2][o + 1] = -a21;
        T[o + 2][o + 0] = wy_mac(a21, a10, -a20);
    }
    float tmp[24][24];
    for (int bs = 3; bs <= 24; bs *= 2) {
        const int pairs = L / (2 * bs);
        for (int p = 0; p < pairs; ++p) {
            const int r0 = p * 2 * bs;
            const int r1 = r0 + bs;
            for (int i = 0; i < bs; ++i) {
                for (int j = 0; j < bs; ++j) {
                    float acc = 0.0f;
                    for (int m = j; m < bs; ++m) acc = wy_mac(A[r1 + i][r0 + m], T[r0 + m][r0 + j], acc);
                    tmp[i][j] = acc;
                }
            }
            for (int i = 0; i < bs; ++i) {
                for (int j = 0; j < bs; ++j) {
                    float acc = 0.0f;
                    for (int m = 0; m <= i; ++m) acc = wy_mac(T[r1 + i][r1 + m], tmp[m][j], acc);
                    T[r1 + i][r0 + j] = -acc;
                }
            }
        }
    }
}

// Arm B CPU reference: exact FP32 Rank-3 Chunkwise WY over B = 16 tokens (L = 48 micro-steps).
// Uses exact relative decay products E[tu][tw] = prod_{i=tw+1}^{tu} d_i in [0, 1] rather than
// exp(G_u) / exp(G_w) or exp(G_u - G_w) to avoid both overflow and mantissa loss near G ~ -320.
inline PrefillOutput gdp_prefill_wy_cpu(const PrefillBatch& b, const PrefillState& base) {
    if (b.h != base.h) throw std::invalid_argument("head count mismatch");
    const int H = b.h, M = b.m;
    const int nc = num_chunks_for(M);
    PrefillOutput res{Floats(size_t(M) * H * V), base.s, Floats(size_t(H) * C * 3)};

    for (int h = 0; h < H; ++h) {
        float* s_head = &res.s[size_t(h) * V * K];
        for (int c = 0; c < nc; ++c) {
            const int t0 = c * B;
            const int len_c = std::min(B, M - t0);

            float q[B][K]{};
            float k_raw[L][K]{};
            float bv_raw[L][V]{};
            float gate[B][V]{};
            float beta[L]{};
            float d_tok[B];
            std::fill_n(d_tok, B, 1.0f);

            for (int t = 0; t < len_c; ++t) {
                const Row p = prepare_row_host(b, base, t0 + t, h);
                d_tok[t] = p.decay;
                std::copy_n(p.q, K, q[t]);
                std::copy_n(p.gate, V, gate[t]);
                for (int r = 0; r < R; ++r) {
                    const int u = t * R + r;
                    beta[u] = p.beta[r];
                    std::copy_n(p.k[r], K, k_raw[u]);
                    for (int v = 0; v < V; ++v) bv_raw[u][v] = p.beta[r] * p.v[r][v];
                }
            }

            float d_pre[B];
            float prod = 1.0f;
            for (int t = 0; t < B; ++t) {
                prod *= d_tok[t];
                d_pre[t] = prod;
            }
            float E[B][B]{};
            for (int tw = 0; tw < B; ++tw) {
                E[tw][tw] = 1.0f;
                for (int tu = tw + 1; tu < B; ++tu) E[tu][tw] = E[tu - 1][tw] * d_tok[tu];
            }

            float A[L][L]{};
            float T[L][L]{};
            for (int u = 1; u < L; ++u) {
                const int tu = u / R;
                for (int w = 0; w < u; ++w) {
                    const int tw = w / R;
                    float kk = 0.0f;
                    for (int j = 0; j < K; ++j) kk = wy_mac(k_raw[u][j], k_raw[w][j], kk);
                    A[u][w] = beta[u] * E[tu][tw] * kk;
                }
            }
            invert_unit_lower_48<L>(A, T);

            float W[L][K]{};
            float U[L][V]{};
            for (int u = 0; u < L; ++u) {
                for (int j = 0; j < K; ++j) {
                    float acc = 0.0f;
                    for (int w = 0; w <= u; ++w) {
                        const float bw = beta[w] * d_pre[w / R];
                        acc = wy_mac(T[u][w], bw * k_raw[w][j], acc);
                    }
                    W[u][j] = acc;
                }
                for (int v = 0; v < V; ++v) {
                    float acc = 0.0f;
                    for (int w = 0; w <= u; ++w) acc = wy_mac(T[u][w], bv_raw[w][v], acc);
                    U[u][v] = acc;
                }
            }

            float M_qk[B][L]{};
            for (int t = 0; t < len_c; ++t) {
                for (int u = 0; u <= t * R + (R - 1); ++u) {
                    float kq = 0.0f;
                    for (int j = 0; j < K; ++j) kq = wy_mac(k_raw[u][j], q[t][j], kq);
                    M_qk[t][u] = (inv_sqrt_k * E[t][u / R]) * kq;
                }
            }

            float Q_s[B][K]{};
            for (int t = 0; t < len_c; ++t) {
                const float sc = inv_sqrt_k * d_pre[t];
                for (int j = 0; j < K; ++j) Q_s[t][j] = sc * q[t][j];
            }

            float K_dec[L][K]{};
            for (int u = 0; u < L; ++u) {
                const float sc = E[B - 1][u / R];
                for (int j = 0; j < K; ++j) K_dec[u][j] = sc * k_raw[u][j];
            }

            const float d_chunk = d_pre[B - 1];
            float delta[V][L];
            for (int v = 0; v < V; ++v) {
                const float* sv = s_head + size_t(v) * K;
                for (int u = 0; u < L; ++u) {
                    float ws = 0.0f;
                    for (int j = 0; j < K; ++j) ws = wy_mac(sv[j], W[u][j], ws);
                    delta[v][u] = wy_sub(U[u][v], ws);
                }
                for (int t = 0; t < len_c; ++t) {
                    float o = 0.0f;
                    for (int j = 0; j < K; ++j) o = wy_mac(sv[j], Q_s[t][j], o);
                    for (int u = 0; u <= t * R + (R - 1); ++u) o = wy_mac(delta[v][u], M_qk[t][u], o);
                    res.out[(size_t(t0 + t) * H + h) * V + v] = o * gate[t][v];
                }
                float s_next[K];
                for (int j = 0; j < K; ++j) {
                    float acc = sv[j] * d_chunk;
                    for (int u = 0; u < L; ++u) acc = wy_mac(delta[v][u], K_dec[u][j], acc);
                    s_next[j] = checked_host(acc);
                }
                std::copy_n(s_next, K, s_head + size_t(v) * K);
            }

            for (int t = 0; t < len_c; ++t) {
                float* g = &res.out[(size_t(t0 + t) * H + h) * V];
                const float inv = 1.0f / std::sqrt(wy_add(dot_host<V>(g, g) / float(V), rms_eps));
                for (int v = 0; v < V; ++v) g[v] = checked_host((g[v] * inv) * b.norm[size_t(h) * V + v]);
            }
        }
    }
    advance_all_hist_host(b, base, res.hist);
    return res;
}

inline void fill_poison(Floats& dst, uint32_t word) {
    float f;
    std::memcpy(&f, &word, sizeof(float));
    std::fill(dst.begin(), dst.end(), f);
}

struct DiffStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    size_t nonfinite = 0;
    size_t poison_hits = 0;
    size_t worst_idx = 0;
};

inline DiffStats compare_buffers(const Floats& got, const Floats& ref, uint32_t poison_word) {
    if (got.size() != ref.size()) throw std::invalid_argument("buffer size mismatch");
    DiffStats st{};
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &got[i], sizeof(uint32_t));
        if (bits == poison_word) ++st.poison_hits;
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++st.nonfinite;
            continue;
        }
        const double abs_err = std::abs(double(got[i]) - double(ref[i]));
        const double denom = std::max(1.0, std::abs(double(ref[i])));
        const double rel_err = abs_err / denom;
        if (abs_err > st.max_abs) {
            st.max_abs = abs_err;
            st.worst_idx = i;
        }
        if (rel_err > st.max_rel) st.max_rel = rel_err;
    }
    return st;
}

// Deterministic synthetic fixtures covering normal, zero, extreme edge, decay=-20,
// subnormal state preservation, adversarial collinear keys, and cancellation jumps.
inline void synthetic_prefill(PrefillBatch& b, PrefillState& base, int mode, uint32_t seed = 7001u) {
    if (b.h != base.h) throw std::invalid_argument("fixture head mismatch");
    const int H = b.h, M = b.m;
    auto next_f = [&] {
        seed = seed * 1664525u + 1013904223u;
        return float(int(seed >> 16) - 32768) * 0x1p-15f;
    };
    for (auto* vec : {&b.raw, &b.alpha, &b.beta, &b.gate, &b.conv, &b.a,
                      &b.bias, &b.norm, &base.s, &base.hist}) {
        for (float& y : *vec) y = next_f();
    }
    for (float& a : b.a) a = -0.25f - std::abs(a);
    b.alpha[0] = 1000.0f;

    constexpr float tiny = std::numeric_limits<float>::denorm_min();
    if (mode == 1) {
        for (Floats* vec : {&base.s, &base.hist, &b.raw, &b.gate}) {
            std::fill(vec->begin(), vec->end(), 0.0f);
        }
    } else if (mode == 2) {
        b.raw[0] = -tiny;
        if (size_t(3) * H * C + 1 < b.raw.size()) b.raw[size_t(3) * H * C + 1] = tiny;
        base.hist[0] = -0.0f;
        base.s[0] = tiny;
        if (b.alpha.size() > 2) {
            b.alpha[1] = -std::numeric_limits<float>::max();
            b.alpha[2] = std::numeric_limits<float>::max();
        }
        b.beta[0] = -1000.0f;
        if (b.beta.size() > 1) b.beta[1] = 1000.0f;
        b.gate[0] = -1000.0f;
        if (b.gate.size() > 1) b.gate[1] = 1000.0f;
        b.raw[2] = 1.0e15f;
        if (H >= 4) {
            std::fill_n(base.s.begin() + size_t(3) * V * K, V * K, tiny);
            for (int t = 0; t < M; ++t) {
                b.alpha[size_t(t) * H + 3] = -1000.0f;
                for (int r = 0; r < R; ++r) b.beta[size_t(t * R + r) * H + 3] = -1000.0f;
            }
        }
    } else if (mode == 3) {
        // Extreme decay g_t = -20.0f on every token (G over 16 tokens reaches -320).
        std::fill(b.alpha.begin(), b.alpha.end(), 1000.0f);
        std::fill(b.a.begin(), b.a.end(), -1.0f);
        std::fill(b.bias.begin(), b.bias.end(), 0.0f);
    } else if (mode == 4) {
        // Unit decay (g_t = 0) and beta = 0 on all heads: subnormal state must survive bit-exactly.
        std::fill(base.s.begin(), base.s.end(), tiny);
        std::fill(b.alpha.begin(), b.alpha.end(), -1000.0f);
        std::fill(b.beta.begin(), b.beta.end(), -1000.0f);
    } else if (mode == 5) {
        // Adversarial collinear keys with g_t = 0 and beta = 1 (stresses T = (I + A)^{-1}).
        std::fill(b.alpha.begin(), b.alpha.end(), -1000.0f);
        std::fill(b.beta.begin(), b.beta.end(), 1000.0f);
        for (int t = 0; t < M; ++t) {
            for (int h = 0; h < H; ++h) {
                for (int r = 0; r < R; ++r) {
                    const int slot = (H + r * H + h) * K;
                    for (int j = 0; j < K; ++j) {
                        const float perturb = 0.005f * next_f();
                        b.raw[size_t(t) * H * C + slot + j] = (j == 0 ? 1.0f : 0.0f) + perturb;
                    }
                }
            }
        }
        std::fill(b.conv.begin(), b.conv.end(), 0.25f);
    } else if (mode == 6) {
        // Mantissa-cancellation stress: 14 tokens at g=-20, token 14 at g=0, token 15 at g=-1e-4.
        std::fill(b.a.begin(), b.a.end(), -1.0f);
        std::fill(b.bias.begin(), b.bias.end(), 0.0f);
        for (int t = 0; t < M; ++t) {
            const int lt = t % B;
            float alpha_val = 1000.0f;
            if (lt == 14) alpha_val = -1000.0f;
            else if (lt == 15) alpha_val = std::log(std::expm1(1.0e-4f));
            for (int h = 0; h < H; ++h) b.alpha[size_t(t) * H + h] = alpha_val;
        }
    }
}

} // namespace gdp_wy
#undef GDP_WY_HD
