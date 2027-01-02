#include "bf16_relu2_w2_v2_spec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace w2v2;

namespace {

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

template <class F>
void rejects(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("malformed input accepted");
}

inline U16 span_u16(const std::vector<uint16_t>& v) {
    return U16(v.data(), v.size());
}
inline U32 span_u32(const std::vector<uint32_t>& v) {
    return U32(v.data(), v.size());
}
inline F32 span_f32(const std::vector<float>& v) {
    return F32(v.data(), v.size());
}

uint32_t mix_u32(uint32_t i) {
    i ^= i >> 16;
    i *= 0x7feb352du;
    i ^= i >> 15;
    i *= 0x846ca68bu;
    return i ^ (i >> 16);
}

uint16_t sample_weight(uint32_t k, uint32_t r, uint32_t N) {
    const uint32_t pos = (r + 37u * k) % N;
    const uint32_t e = pos < 3u ? 130u + pos : 115u + pos % 15u;
    return uint16_t((e << 7) | (mix_u32(k * N + r) & 0x807fu));
}

std::vector<uint16_t> make_col_direct(uint32_t N, uint32_t K) {
    std::vector<uint16_t> col(size_t(N) * K);
    for (uint32_t k = 0u; k < K; ++k)
        for (uint32_t r = 0u; r < N; ++r)
            col[size_t(k) * N + r] = sample_weight(k, r, N);
    return col;
}

std::vector<float> make_activations(uint32_t K, uint32_t T, double s,
                                    double rho) {
    std::vector<float> x(size_t(K) * T, 0.0f);
    uint32_t seed = 187u;
    auto draw = [&]() { return double(mix_u32(++seed)) * 0x1p-32; };
    for (uint32_t k = 0u; k < K; ++k) {
        const bool shared = draw() < rho;
        const bool live = draw() >= s;
        for (uint32_t t = 0u; t < T; ++t)
            if (shared ? live : draw() >= s) {
                const float v = float(0.01 + draw());
                x[size_t(t) * K + k] = v * v;
            }
    }
    return x;
}

struct SweepStats {
    size_t cases = 0;
    size_t outputs = 0;
};

template <uint32_t T, uint32_t S>
void sweep_template(U16 col, F32 x, U32 force, U32 list, uint32_t N,
                    uint32_t K, const char* why, SweepStats& stats) {
    const std::vector<float> dense = reference_dense<T, S>(col, x, N, K);
    const std::vector<float> gated =
        reference_gated_with_list<T, S>(col, x, force, list, N, K);
    const uint32_t diffs = bit_diff_count(span_f32(dense), span_f32(gated));
    check(diffs == 0u, why);
    ++stats.cases;
    stats.outputs += dense.size();
}

#define W2V2_SWEEP_S_CASES(TV, COL, X, FORCE, LIST, NVAL, KVAL, WHY, STATS)  \
    switch (S) {                                                             \
        case 1u:                                                             \
            sweep_template<TV, 1u>(COL, X, FORCE, LIST, NVAL, KVAL, WHY,     \
                                   STATS);                                   \
            break;                                                           \
        case 2u:                                                             \
            sweep_template<TV, 2u>(COL, X, FORCE, LIST, NVAL, KVAL, WHY,     \
                                   STATS);                                   \
            break;                                                           \
        case 4u:                                                             \
            sweep_template<TV, 4u>(COL, X, FORCE, LIST, NVAL, KVAL, WHY,     \
                                   STATS);                                   \
            break;                                                           \
        case 8u:                                                             \
            sweep_template<TV, 8u>(COL, X, FORCE, LIST, NVAL, KVAL, WHY,     \
                                   STATS);                                   \
            break;                                                           \
        case 16u:                                                            \
            sweep_template<TV, 16u>(COL, X, FORCE, LIST, NVAL, KVAL, WHY,    \
                                    STATS);                                  \
            break;                                                           \
        default:                                                             \
            throw std::invalid_argument("split count");                      \
    }

void sweep_dispatch(uint32_t T, uint32_t S, U16 col, F32 x, U32 force,
                    U32 list, uint32_t N, uint32_t K, const char* why,
                    SweepStats& stats) {
    switch (T) {
        case 1u: {
            W2V2_SWEEP_S_CASES(1u, col, x, force, list, N, K, why, stats);
            break;
        }
        case 2u: {
            W2V2_SWEEP_S_CASES(2u, col, x, force, list, N, K, why, stats);
            break;
        }
        case 3u: {
            W2V2_SWEEP_S_CASES(3u, col, x, force, list, N, K, why, stats);
            break;
        }
        case 4u: {
            W2V2_SWEEP_S_CASES(4u, col, x, force, list, N, K, why, stats);
            break;
        }
        default:
            throw std::invalid_argument("token count");
    }
}

template <uint32_t T, uint32_t S>
void check_partials_and_outputs(U16 col, F32 x, U32 force, uint32_t N,
                                uint32_t K, const char* why) {
    const std::vector<uint32_t> list = build_active_list_host(x, K, T, force);
    std::vector<float> pd(static_cast<size_t>(S) * T * N);
    std::vector<float> pg(static_cast<size_t>(S) * T * N);
    reference_dense_partials<T, S>(col, x, N, K, pd.data());
    reference_gated_partials<T, S>(col, x, force, span_u32(list), N, K,
                                   pg.data());
    if (!equal_bits(span_f32(pd), span_f32(pg))) {
        for (size_t i = 0u; i < pd.size(); ++i)
            if (f32_to_bits(pd[i]) != f32_to_bits(pg[i])) {
                std::printf("PARTIAL_MISMATCH T=%u S=%u idx=%zu dense=%08x "
                            "gated=%08x\n",
                            T, S, i, f32_to_bits(pd[i]), f32_to_bits(pg[i]));
                break;
            }
        throw std::runtime_error(why);
    }
    std::vector<float> yd(static_cast<size_t>(T) * N);
    std::vector<float> yg(static_cast<size_t>(T) * N);
    reference_reduce_partials<T, S>(pd.data(), N, yd.data());
    reference_reduce_partials<T, S>(pg.data(), N, yg.data());
    if (!equal_bits(span_f32(yd), span_f32(yg))) {
        for (size_t i = 0u; i < yd.size(); ++i)
            if (f32_to_bits(yd[i]) != f32_to_bits(yg[i])) {
                std::printf("OUTPUT_MISMATCH T=%u S=%u idx=%zu dense=%08x "
                            "gated=%08x\n",
                            T, S, i, f32_to_bits(yd[i]), f32_to_bits(yg[i]));
                break;
            }
        throw std::runtime_error(why);
    }
}

#define W2V2_EDGE_S_CASES(TV, COL, X, FORCE, NVAL, KVAL, WHY)              \
    switch (S) {                                                           \
        case 1u:                                                           \
            check_partials_and_outputs<TV, 1u>(COL, X, FORCE, NVAL, KVAL,  \
                                               WHY);                       \
            break;                                                         \
        case 2u:                                                           \
            check_partials_and_outputs<TV, 2u>(COL, X, FORCE, NVAL, KVAL,  \
                                               WHY);                       \
            break;                                                         \
        case 4u:                                                           \
            check_partials_and_outputs<TV, 4u>(COL, X, FORCE, NVAL, KVAL,  \
                                               WHY);                       \
            break;                                                         \
        case 8u:                                                           \
            check_partials_and_outputs<TV, 8u>(COL, X, FORCE, NVAL, KVAL,  \
                                               WHY);                       \
            break;                                                         \
        case 16u:                                                          \
            check_partials_and_outputs<TV, 16u>(COL, X, FORCE, NVAL, KVAL, \
                                                WHY);                      \
            break;                                                         \
        default:                                                           \
            throw std::invalid_argument("split count");                    \
    }

void check_edge_dispatch(uint32_t T, uint32_t S, U16 col, F32 x, U32 force,
                         uint32_t N, uint32_t K, const char* why) {
    switch (T) {
        case 1u: {
            W2V2_EDGE_S_CASES(1u, col, x, force, N, K, why);
            break;
        }
        case 2u: {
            W2V2_EDGE_S_CASES(2u, col, x, force, N, K, why);
            break;
        }
        case 3u: {
            W2V2_EDGE_S_CASES(3u, col, x, force, N, K, why);
            break;
        }
        case 4u: {
            W2V2_EDGE_S_CASES(4u, col, x, force, N, K, why);
            break;
        }
        default:
            throw std::invalid_argument("token count");
    }
}

#undef W2V2_EDGE_S_CASES
#undef W2V2_SWEEP_S_CASES

void test_patterns_and_proof() {
    constexpr uint32_t N = 256u;
    constexpr uint32_t K = 256u;
    std::vector<uint16_t> row(size_t(N) * K);
    for (size_t i = 0u; i < row.size(); ++i) row[i] = uint16_t(i & 0xFFFFu);
    const std::vector<uint16_t> col = transpose_bf16(span_u16(row), N, K);
    const std::vector<uint32_t> force =
        compute_force_bits(span_u16(row), N, K);
    validate_packed(span_u16(col), span_u16(row), N, K, span_u32(force));
    for (uint32_t r = 0u; r < N; ++r)
        for (uint32_t k = 0u; k < K; ++k)
            check(col[size_t(k) * N + r] == row[size_t(r) * K + k],
                  "BF16 roundtrip");
    for (uint32_t w = 0u; w < 65536u; ++w)
        check(f32_to_bits(expand_bf16(uint16_t(w))) == (w << 16),
              "BF16 expand bits");
    std::printf("PATTERNS patterns=65536 mismatches=0\n");

    const std::array<uint32_t, 19> acc_bits = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007FFFFFu,
        0x807FFFFFu, 0x00800000u, 0x80800000u, 0x3F800000u, 0xBF800000u,
        0x7F7FFFFFu, 0xFF7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00000u,
        0x7FC01234u, 0xFFC0ABCDu, 0x7F800001u, 0xFF800001u};
    uint64_t safe_preserve = 0u;
    uint64_t signed_zero_flip = 0u;
    uint64_t nan_acc_cases = 0u;
    uint64_t nonfinite_weight_cases = 0u;
    for (uint32_t wb = 0u; wb < 65536u; ++wb) {
        const uint16_t w = uint16_t(wb);
        const float wf = expand_bf16(w);
        for (uint32_t ab : acc_bits) {
            const float acc = bits_to_f32(ab);
            const float r = std::fma(wf, 0.0f, acc);
            const bool safe = skipped_plus_zero_preserves_bits(acc, w);
            if (safe) {
                check(f32_to_bits(r) == ab,
                      "safe plus-zero skip must preserve bits");
                ++safe_preserve;
            } else if (!is_nonfinite_bf16(w) && !is_nan_bits(ab)) {
                check(is_neg_zero_bits(ab) && f32_to_bits(r) == 0u,
                      "only -0 with positive-sign finite weight may flip");
                ++signed_zero_flip;
            } else if (is_nan_bits(ab)) {
                check(is_nan_f32(r), "NaN accumulator must stay NaN");
                ++nan_acc_cases;
            } else {
                ++nonfinite_weight_cases;
            }
        }
    }
    check(safe_preserve > 0u && signed_zero_flip > 0u &&
              nan_acc_cases > 0u && nonfinite_weight_cases > 0u,
          "proof helper coverage");
    std::printf(
        "PROOF fma_zero_checks=%llu safe_preserve=%llu signed_zero_flip=%llu "
        "nan_acc=%llu nonfinite_weight=%llu\n",
        static_cast<unsigned long long>(65536ull * acc_bits.size()),
        static_cast<unsigned long long>(safe_preserve),
        static_cast<unsigned long long>(signed_zero_flip),
        static_cast<unsigned long long>(nan_acc_cases),
        static_cast<unsigned long long>(nonfinite_weight_cases));

    const float tv4[4] = {1.0e8f, 1.0f, -1.0e8f, 1.0f};
    const float tree4 = splitk_reduce_tree<4u>(tv4, 1u);
    const float seq4 = ((1.0e8f + 1.0f) + -1.0e8f) + 1.0f;
    check(f32_to_bits(tree4) == 0u, "balanced tree order");
    check(f32_to_bits(seq4) == f32_to_bits(1.0f),
          "sequential order must differ");
    float ones[16];
    for (float& v : ones) v = 1.0f;
    check(splitk_reduce_tree<16u>(ones, 1u) == 16.0f, "tree sum");
    float negz[16];
    for (float& v : negz) v = -0.0f;
    check(f32_to_bits(splitk_reduce_tree<16u>(negz, 1u)) == 0x80000000u,
          "tree negative zero");
    const float mixz[2] = {0.0f, -0.0f};
    check(f32_to_bits(splitk_reduce_tree<2u>(mixz, 1u)) == 0u,
          "tree +0 + -0");
    std::printf("TREE_ORDER tree4=0 seq4=1 sum16=16 negzero_bits=0x80000000 "
                "mixzero_bits=0x00000000\n");
}

void test_edge_cases() {
    constexpr uint32_t N = 256u;
    constexpr uint32_t K = 128u;
    std::vector<uint16_t> row(size_t(N) * K);
    for (uint32_t r = 0u; r < N; ++r)
        for (uint32_t k = 0u; k < K; ++k)
            row[size_t(r) * K + k] = sample_weight(k, r, N);

    auto set_w = [&](uint32_t r, uint32_t k, uint16_t bits) {
        row[size_t(r) * K + k] = bits;
    };
    for (uint32_t r = 0u; r < 8u; ++r) {
        set_w(r, 0u, 0x8001u);  // negative min subnormal BF16
        set_w(r, 1u, r < 4u ? 0x3F80u : 0xBF80u);  // +1 or -1
        set_w(r, 2u, 0x8000u);  // -0.0
        set_w(r, 3u, 0x0000u);  // +0.0
        set_w(r, 12u, r & 1u ? 0x8001u : 0x0001u);
    }
    set_w(0u, 8u, 0x7F80u);   // +Inf
    set_w(1u, 9u, 0x7FC1u);   // quiet NaN
    set_w(2u, 10u, 0x7F81u);  // signaling NaN
    set_w(3u, 11u, 0xFF80u);  // -Inf

    const std::vector<uint16_t> col = transpose_bf16(span_u16(row), N, K);
    const std::vector<uint32_t> force =
        compute_force_bits(span_u16(row), N, K);
    validate_packed(span_u16(col), span_u16(row), N, K, span_u32(force));
    for (uint32_t k = 8u; k <= 11u; ++k)
        check(force_bit_set(force.data(), k), "nonfinite column force bit");
    for (uint32_t k = 0u; k < 8u; ++k)
        check(!force_bit_set(force.data(), k), "finite column force bit clear");

    for (uint32_t T = 1u; T <= 4u; ++T) {
        std::vector<float> x(size_t(T) * K, 0.0f);
        check_edge_dispatch(T, 16u, span_u16(col), span_f32(x),
                            span_u32(force), N, K, "all +0 input");
    }

    {
        std::vector<float> x(size_t(K), 0.0f);
        x[0] = -0.0f;
        const std::vector<uint32_t> list =
            build_active_list_host(span_f32(x), K, 1u, span_u32(force));
        bool saw_k0 = false;
        for (uint32_t e : list)
            if (entry_k(e) == 0u) {
                check(entry_mask(e) == 1u, "negative zero active mask");
                saw_k0 = true;
            }
        check(saw_k0, "negative zero must be active");
        check_edge_dispatch(1u, 16u, span_u16(col), span_f32(x),
                            span_u32(force), N, K, "negative zero input");
    }

    {
        // Row 0..3: k=0 produces -0 from underflow; skipped k=1 is positive
        // (+1) so dense becomes +0 while gated partial is -0 and replays.
        // Row 4..7: skipped k=1 is negative (-1), which keeps -0.
        std::vector<float> x(size_t(K), 0.0f);
        x[0] = std::ldexp(1.0f, -20);
        for (uint32_t T = 1u; T <= 4u; ++T) {
            std::vector<float> xt(size_t(T) * K, 0.0f);
            for (uint32_t t = 0u; t < T; ++t) xt[size_t(t) * K + 0u] = x[0];
            check_edge_dispatch(T, 16u, span_u16(col), span_f32(xt),
                                span_u32(force), N, K,
                                "signed zero skipped weight");
        }
    }

    {
        // Every split starts with an active negative-underflow term and has
        // only negative skipped weights, so the final reduced output is -0.0.
        std::vector<uint16_t> negrow(size_t(N) * K, 0x8001u);
        const std::vector<uint16_t> negcol =
            transpose_bf16(span_u16(negrow), N, K);
        const std::vector<uint32_t> negforce =
            compute_force_bits(span_u16(negrow), N, K);
        validate_packed(span_u16(negcol), span_u16(negrow), N, K,
                        span_u32(negforce));
        std::vector<float> x(size_t(K), 0.0f);
        for (uint32_t S : {1u, 2u, 4u, 8u, 16u})
            for (uint32_t s = 0u; s < S; ++s)
                x[split_begin(K, S, s)] = std::ldexp(1.0f, -20);
        const std::vector<float> dense =
            reference_dense<1, 16u>(span_u16(negcol), span_f32(x), N, K);
        const std::vector<float> gated =
            reference_gated<1, 16u>(span_u16(negcol), span_f32(x), span_u32(negforce),
                                    N, K);
        check(equal_bits(span_f32(dense), span_f32(gated)), "all negative zero");
        check(f32_to_bits(dense[0]) == 0x80000000u, "final negative zero");
        // Check every Split-K value separately too.
        for (uint32_t S = 1u; S <= 16u; S *= 2u) {
            std::fill(x.begin(), x.end(), 0.0f);
            for (uint32_t s = 0u; s < S; ++s)
                x[split_begin(K, S, s)] = std::ldexp(1.0f, -20);
            check_edge_dispatch(1u, S, span_u16(negcol), span_f32(x),
                                span_u32(negforce), N, K, "split negative zero");
        }
    }

    {
        std::vector<uint16_t> posrow(size_t(N) * K, 0x0001u);
        const std::vector<uint16_t> poscol =
            transpose_bf16(span_u16(posrow), N, K);
        const std::vector<uint32_t> posforce =
            compute_force_bits(span_u16(posrow), N, K);
        std::vector<float> x(size_t(K), 0.0f);
        for (uint32_t s = 0u; s < 16u; ++s)
            x[split_begin(K, 16u, s)] = std::ldexp(1.0f, -20);
        const std::vector<float> dense =
            reference_dense<1, 16u>(span_u16(poscol), span_f32(x), N, K);
        const std::vector<float> gated =
            reference_gated<1, 16u>(span_u16(poscol), span_f32(x),
                                    span_u32(posforce), N, K);
        check(equal_bits(span_f32(dense), span_f32(gated)), "positive zero");
        check(f32_to_bits(dense[0]) == 0x00000000u, "final positive zero");
    }

    {
        std::vector<float> x(size_t(4u) * K, 0.0f);
        x[0u * K + 0u] = bits_to_f32(0x7FC01234u);
        x[1u * K + 1u] = bits_to_f32(0x7F800001u);
        x[2u * K + 2u] = std::numeric_limits<float>::infinity();
        x[3u * K + 3u] = -std::numeric_limits<float>::infinity();
        for (uint32_t T = 1u; T <= 4u; ++T) {
            std::vector<float> xt(x.begin(), x.begin() + size_t(T) * K);
            xt[size_t(T - 1u) * K + 4u] = bits_to_f32(0x00000001u);
            check_edge_dispatch(T, 16u, span_u16(col), span_f32(xt),
                                span_u32(force), N, K,
                                "nonfinite and subnormal inputs");
        }
    }

    {
        std::vector<float> x(size_t(K), 0.0f);
        x[0] = std::ldexp(1.0f, -20);
        x[2] = 1.0f;  // -0.0 weight * 1.0 = -0
        x[3] = 1.0f;  // +0.0 weight * 1.0 = +0
        x[12] = bits_to_f32(0x00000001u);
        x[13] = bits_to_f32(0x007FFFFFu);
        x[14] = bits_to_f32(0x00800000u);
        x[15] = -bits_to_f32(0x00800000u);
        for (uint32_t T = 1u; T <= 4u; ++T) {
            std::vector<float> xt(size_t(T) * K, 0.0f);
            for (uint32_t t = 0u; t < T; ++t)
                for (uint32_t k = 0u; k < 16u; ++k)
                    xt[size_t(t) * K + k] = x[k];
            check_edge_dispatch(T, 16u, span_u16(col), span_f32(xt),
                                span_u32(force), N, K,
                                "zero weights and subnormal inputs");
        }
    }

    std::printf("EDGE signed_zero_nan_inf_subnormal=0_diffs\n");
}

void test_negative_controls() {
    constexpr uint32_t N = 256u;
    constexpr uint32_t K = 128u;
    std::vector<uint16_t> row(size_t(N) * K, 0x3F80u);
    row[5] = 0x7F80u;  // row 0, column 5 is +Inf
    const std::vector<uint16_t> col = transpose_bf16(span_u16(row), N, K);
    const std::vector<uint32_t> force =
        compute_force_bits(span_u16(row), N, K);
    validate_packed(span_u16(col), span_u16(row), N, K, span_u32(force));
    check(force_bit_set(force.data(), 5u), "force bit 5");

    rejects([&] {
        transpose_bf16(U16(row.data(), row.size()), 0u, K);
    });
    rejects([&] {
        transpose_bf16(U16(row.data(), row.size()), 32u, K);
    });
    rejects([&] {
        transpose_bf16(U16(row.data(), row.size()), kN + kWaveRows, K);
    });
    rejects([&] {
        transpose_bf16(U16(row.data(), row.size()), N, 0u);
    });
    rejects([&] {
        transpose_bf16(U16(row.data(), row.size()), N, 129u);
    });
    rejects([&] {
        transpose_bf16(U16(row.data(), row.size()), N, kMaxK + 128u);
    });
    rejects([&] {
        transpose_bf16(U16(row.data(), row.size() - 1u), N, K);
    });
    rejects([&] {
        transpose_bf16(U16(row.data(), row.size()), N, K + 128u);
    });
    uint16_t* volatile null_col_v = nullptr;
    uint32_t* volatile null_force_v = nullptr;
    uint16_t* null_col = null_col_v;
    uint32_t* null_force = null_force_v;
    uint32_t* force_mut = const_cast<uint32_t*>(force.data());
    rejects([&] {
        pack_w_col(span_u16(row), N, K, null_col, force_mut);
    });
    rejects([&] {
        pack_w_col(span_u16(row), N, K, null_col, null_force);
    });
    {
        std::vector<uint16_t> dst(size_t(N) * K);
        rejects([&] {
            pack_w_col(span_u16(row), N, K, dst.data(), null_force);
        });
    }
    {
        std::vector<uint16_t> bad = col;
        bad[0] ^= 1u;
        rejects([&] {
            validate_packed(span_u16(bad), span_u16(row), N, K,
                            span_u32(force));
        });
    }
    {
        std::vector<uint16_t> bad = col;
        bad.pop_back();
        rejects([&] {
            validate_packed(span_u16(bad), span_u16(row), N, K,
                            span_u32(force));
        });
    }
    {
        std::vector<uint32_t> bad = force;
        bad[0] &= ~(1u << 5);
        rejects([&] {
            validate_packed(span_u16(col), span_u16(row), N, K, span_u32(bad));
        });
    }
    {
        std::vector<uint32_t> bad = force;
        bad[1] |= 1u;
        rejects([&] {
            validate_packed(span_u16(col), span_u16(row), N, K, span_u32(bad));
        });
    }
    {
        std::vector<uint32_t> bad = force;
        bad.pop_back();
        rejects([&] {
            validate_packed(span_u16(col), span_u16(row), N, K, span_u32(bad));
        });
    }

    std::vector<uint16_t> finrow(size_t(N) * K, 0x3F80u);
    const std::vector<uint16_t> fincol =
        transpose_bf16(span_u16(finrow), N, K);
    const std::vector<uint32_t> finforce =
        compute_force_bits(span_u16(finrow), N, K);
    std::vector<float> x(size_t(K), 0.0f);
    x[0] = 1.0f;
    x[1] = -0.0f;
    const std::vector<uint32_t> list =
        build_active_list_host(span_f32(x), K, 1u, span_u32(finforce));
    check(list.size() == 2u && entry_k(list[0]) == 0u &&
              entry_k(list[1]) == 1u,
          "list ordering");
    rejects([&] {
        build_active_list_host(span_f32(x), K, 0u, span_u32(finforce));
    });
    rejects([&] {
        build_active_list_host(span_f32(x), K, 5u, span_u32(finforce));
    });
    rejects([&] {
        build_active_list_host(F32(x.data(), x.size() - 1u), K, 1u,
                               span_u32(finforce));
    });
    rejects([&] {
        build_active_list_host(span_f32(x), K, 1u, U32());
    });
    rejects([&] {
        build_active_list_host(span_f32(x), 0u, 1u, U32());
    });
    {
        std::vector<uint32_t> bad(list.begin(), list.end() - 1);
        rejects([&] {
            reference_gated_with_list<1u, 16u>(
                span_u16(fincol), span_f32(x), span_u32(finforce),
                span_u32(bad), N, K);
        });
    }
    {
        std::vector<uint32_t> bad = list;
        bad.push_back(active_entry(2u, 1u));
        rejects([&] {
            reference_gated_with_list<1u, 16u>(
                span_u16(fincol), span_f32(x), span_u32(finforce),
                span_u32(bad), N, K);
        });
    }
    {
        std::vector<uint32_t> bad = list;
        std::swap(bad[0], bad[1]);
        rejects([&] {
            reference_gated_with_list<1u, 16u>(
                span_u16(fincol), span_f32(x), span_u32(finforce),
                span_u32(bad), N, K);
        });
    }
    rejects([&] {
        reference_dense<1u, 16u>(span_u16(col), span_f32(x), 32u, K);
    });
    rejects([&] {
        reference_dense<1u, 16u>(span_u16(col), span_f32(x), N, 129u);
    });
    rejects([&] {
        reference_dense<1u, 16u>(span_u16(col),
                                 F32(x.data(), x.size() - 1u), N, K);
    });
    rejects([&] {
        reference_reduce_partials<1u, 16u>(nullptr, N, nullptr);
    });
    check(valid_splits(128u, 1u) && valid_splits(128u, 16u) &&
              valid_splits(7552u, 16u) && !valid_splits(128u, 0u) &&
              !valid_splits(128u, 3u) && !valid_splits(128u, 256u) &&
              !valid_splits(0u, 16u),
          "split validators");

    // Negative control for force mask bypass: with x = +0, skipping the
    // nonfinite weight column changes Inf*0 = NaN to +0, while the proper
    // force mask makes gated match dense bit-for-bit.
    const std::vector<float> zx(size_t(K), 0.0f);
    const std::vector<uint32_t> zero_force(force_word_count(K), 0u);
    const std::vector<float> dense_inf =
        reference_dense<1u, 16u>(span_u16(col), span_f32(zx), N, K);
    const std::vector<uint32_t> empty_list =
        build_active_list_host(span_f32(zx), K, 1u, span_u32(zero_force));
    check(empty_list.empty(), "zero force list empty");
    const std::vector<float> bypass = reference_gated_with_list<1u, 16u>(
        span_u16(col), span_f32(zx), span_u32(zero_force), span_u32(empty_list),
        N, K);
    check(!equal_bits(span_f32(dense_inf), span_f32(bypass)),
          "force mask bypass must change output");
    const std::vector<float> forced = reference_gated<1u, 16u>(
        span_u16(col), span_f32(zx), span_u32(force), N, K);
    check(equal_bits(span_f32(dense_inf), span_f32(forced)),
          "force mask restores parity");
    std::printf("NEGATIVE_CONTROLS ok\n");
}

void test_sweep() {
    SweepStats stats;

    {
        constexpr uint32_t N = 256u;
        constexpr uint32_t K = 128u;
        std::vector<uint16_t> row(size_t(N) * K);
        for (uint32_t r = 0u; r < N; ++r)
            for (uint32_t k = 0u; k < K; ++k)
                row[size_t(r) * K + k] = sample_weight(k, r, N);
        const std::vector<uint16_t> col = transpose_bf16(span_u16(row), N, K);
        const std::vector<uint32_t> force =
            compute_force_bits(span_u16(row), N, K);
        validate_packed(span_u16(col), span_u16(row), N, K, span_u32(force));
        const double svals[7] = {0.0, 0.5, 0.70, 0.85, 0.90, 0.95, 1.0};
        const double rhos[4] = {0.0, 0.5, 0.70, 0.85};
        const uint32_t splits[5] = {1u, 2u, 4u, 8u, 16u};
        for (uint32_t T = 1u; T <= 4u; ++T)
            for (double s : svals)
                for (double rho : rhos) {
                    const std::vector<float> x = make_activations(K, T, s, rho);
                    const std::vector<uint32_t> list = build_active_list_host(
                        span_f32(x), K, T, span_u32(force));
                    if (s == 0.0) check(list.size() == K, "s=0 active");
                    if (s == 1.0) check(list.empty(), "s=1 active");
                    for (uint32_t S : splits)
                        sweep_dispatch(T, S, span_u16(col), span_f32(x),
                                       span_u32(force), span_u32(list), N, K,
                                       "small sweep", stats);
                }
    }

    {
        constexpr uint32_t N = 512u;
        constexpr uint32_t K = 256u;
        std::vector<uint16_t> row(size_t(N) * K);
        for (uint32_t r = 0u; r < N; ++r)
            for (uint32_t k = 0u; k < K; ++k)
                row[size_t(r) * K + k] = sample_weight(k, r, N);
        const std::vector<uint16_t> col = transpose_bf16(span_u16(row), N, K);
        const std::vector<uint32_t> force =
            compute_force_bits(span_u16(row), N, K);
        validate_packed(span_u16(col), span_u16(row), N, K, span_u32(force));
        const double svals[4] = {0.0, 0.70, 0.85, 1.0};
        const double rhos[3] = {0.0, 0.70, 0.85};
        const uint32_t splits[3] = {1u, 8u, 16u};
        for (uint32_t T = 1u; T <= 4u; ++T)
            for (double s : svals)
                for (double rho : rhos) {
                    const std::vector<float> x = make_activations(K, T, s, rho);
                    const std::vector<uint32_t> list = build_active_list_host(
                        span_f32(x), K, T, span_u32(force));
                    if (s == 0.0) check(list.size() == K, "s=0 active");
                    if (s == 1.0) check(list.empty(), "s=1 active");
                    for (uint32_t S : splits)
                        sweep_dispatch(T, S, span_u16(col), span_f32(x),
                                       span_u32(force), span_u32(list), N, K,
                                       "medium sweep", stats);
                }
    }

    {
        constexpr uint32_t K = 128u;
        std::vector<uint16_t> row(size_t(kN) * K);
        for (uint32_t r = 0u; r < kN; ++r)
            for (uint32_t k = 0u; k < K; ++k)
                row[size_t(r) * K + k] = sample_weight(k, r, kN);
        const std::vector<uint16_t> col =
            transpose_bf16(span_u16(row), kN, K);
        const std::vector<uint32_t> force =
            compute_force_bits(span_u16(row), kN, K);
        validate_packed(span_u16(col), span_u16(row), kN, K, span_u32(force));
        const double svals[3] = {0.0, 0.85, 1.0};
        const double rhos[2] = {0.0, 0.85};
        for (uint32_t T = 1u; T <= 4u; ++T)
            for (double s : svals)
                for (double rho : rhos) {
                    const std::vector<float> x = make_activations(K, T, s, rho);
                    const std::vector<uint32_t> list = build_active_list_host(
                        span_f32(x), K, T, span_u32(force));
                    if (s == 0.0) check(list.size() == K, "s=0 active");
                    if (s == 1.0) check(list.empty(), "s=1 active");
                    sweep_dispatch(T, 16u, span_u16(col), span_f32(x),
                                   span_u32(force), span_u32(list), kN, K,
                                   "full N sweep", stats);
                }
    }

    {
        constexpr uint32_t N = 256u;
        const uint32_t ks[4] = {2304u, 2432u, 7424u, 7552u};
        for (uint32_t K : ks) {
            const std::vector<uint16_t> col = make_col_direct(N, K);
            const std::vector<uint32_t> force(force_word_count(K), 0u);
            const std::vector<float> x = make_activations(K, 4u, 0.85, 0.70);
            const std::vector<uint32_t> list = build_active_list_host(
                span_f32(x), K, 4u, span_u32(force));
            sweep_dispatch(4u, 16u, span_u16(col), span_f32(x),
                           span_u32(force), span_u32(list), N, K,
                           "shard K sweep", stats);
        }
    }

    std::printf("HOST_SWEEP cases=%zu outputs=%zu diffs=0\n", stats.cases,
                stats.outputs);

    const uint32_t target_ks[2] = {2432u, 7552u};
    for (uint32_t K : target_ks) {
        const std::vector<uint16_t> col = make_col_direct(kN, K);
        const std::vector<uint32_t> force(force_word_count(K), 0u);
        const std::vector<float> x = make_activations(K, 4u, 0.85, 0.70);
        const std::vector<uint32_t> list = build_active_list_host(
            span_f32(x), K, 4u, span_u32(force));
        const std::vector<float> dense = reference_dense<4u, 16u>(
            span_u16(col), span_f32(x), kN, K);
        const std::vector<float> gated = reference_gated_with_list<4u, 16u>(
            span_u16(col), span_f32(x), span_u32(force), span_u32(list), kN, K);
        const uint32_t diffs = bit_diff_count(span_f32(dense), span_f32(gated));
        check(diffs == 0u, "full target parity");
        std::printf(
            "FULL N=%u K=%u T=4 s=0.85 rho=0.70 active=%zu outputs=%zu "
            "diffs=%u\n",
            kN, K, list.size(), dense.size(), diffs);
    }
}

void test_model_bytes() {
    check(kDenseShardCount == 12u && kSharedShardCount == 108u,
          "shard counts");
    check(w_col_bytes(5632u, 7552u) == 85065728ull, "shard 7552 bytes");
    check(w_col_bytes(5632u, 7424u) == 83623936ull, "shard 7424 bytes");
    check(w_col_bytes(5632u, 2432u) == 27394048ull, "shard 2432 bytes");
    check(w_col_bytes(5632u, 2304u) == 25952256ull, "shard 2304 bytes");
    check(kDenseW2Bytes == 1015021568ull && kSharedW2Bytes == 2906652672ull &&
              kTrunkW2Bytes == 3921674240ull,
          "model totals");
    check(force_word_count(7552u) == 236u && force_word_count(2432u) == 76u,
          "force words");
    check(split_len(7552u, 16u) == 472u && split_len(2432u, 16u) == 152u,
          "split lengths");
}

}  // namespace

int main() {
    test_model_bytes();
    test_patterns_and_proof();
    test_edge_cases();
    test_negative_controls();
    test_sweep();
    std::puts("ALL_TESTS_PASS");
    return 0;
}
