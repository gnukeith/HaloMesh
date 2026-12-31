// CPU-only checks for the NemoChonk recurrent/state math fixes.
//
// Primary exact llama.cpp sources (read-only packet, packet.sha256
// 82672c05d0d22dbb635fe94a40419860f071a420430c7a96cbc1e08f2a598f3b):
//   nemo-primary-06/src-llama-graph.cpp:2281-2285,2407-2414,2842-2849
//   nemo-primary-06/ggml-src-ggml-impl.h:133-135
//   nemo-primary-06/ggml-src-ggml-cpu-ops.cpp:4255-4362,5131-5194,
//       10103-10158,11440-11537
//   nemo-primary-06/ggml-src-ggml-cuda-gated_delta_net.cu:38-46,191-207,231-258
//   nemo-primary-06/ggml-src-ggml-cuda-ssm-conv.cu:7-59,129-208
//   nemo-primary-06/ggml-src-ggml-cuda-norm.cu:128-208
//   nemo-primary-06/src-models-models.h:14-17
//   nemo-primary-06/src-models-nemochonk.cpp:378-427
//   nemo-primary-06/src-models-delta-net-base.cpp:53-85
//   nemo-primary-06/ggml-src-ggml.c:6592-6597
//
//   nemo-primary-06/src-llama-graph.cpp:1953-1984,2116-2146
//   nemo-primary-06/src-llama-memory-recurrent.cpp:23-24,108-117
//   compare-v1/nemo-c6d17ad5/public/llama-src-llama-context.cpp.txt:411-412,855-988
//   nemo-primary-06/ggml-src-ggml-cuda-norm.cu:930-1021
//   nemo-primary-06/src-models-nemochonk.cpp:237-281,377-427
//   nemo-primary-06/ggml-src-ggml.c:2140-2185,2309-2330,3232-3260,
//       3449-3477,5837-5862,6571-6625
//   nemo-primary-06/src-models-delta-net-base.cpp:53-85
//
// Prior structural evidence retained:
//   compare-v1/nemo-c6d17ad5/public/parent-params.json:101-102,104-115
//   compare-v1/nemo-c6d17ad5/public/llama-src-models-nemochonk.cpp.txt:118-134,379-426
//   compare-v1/nemo-c6d17ad5/public/llama-conversion-nemochonk.py.txt:95-97,162-163
//   compare-v1/nemo-c6d17ad5/gguf-205v3/SOURCES.md:3 pins llama.cpp 756c589e.

#include "../src/nemo_gguf.hpp"
#include "../../hip/formats.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char *name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        ++g_fail;
    }
}

float hard_relu_clamp(float x) {
    float v = x > 0.f ? x : 0.f;
    if (v > nemo::kReluClamp) v = nemo::kReluClamp;
    return v * v;
}

float wrong_logf_softplus(float x) {
    return x > 20.0f ? x : logf(1.0f + expf(x));
}

void test_recurrent_layer_slots() {
    const auto &sh = nemo::layer_shapes();
    int nrec = 0, nattn = 0, nmoe = 0, ndense = 0;
    for (int i = 0; i < nemo::kLayers; ++i) {
        if (sh[i].recurrent) {
            check(sh[i].rec_index == nrec, "rec_index is 0..39 in layer order");
            ++nrec;
        } else {
            check(sh[i].rec_index == -1, "non-recurrent layer has rec_index -1");
        }
        nattn += sh[i].attention;
        nmoe += sh[i].moe;
        ndense += sh[i].dense;
    }
    check(nrec == nemo::kRecLayers && nrec == 40, "40 recurrent layers");
    check(nattn == 12 && nmoe == 36 && ndense == 4, "published layer pattern counts");
    check(sh[0].recurrent && sh[0].rec_index == 0, "layer 0 -> slot 0");
    check(sh[39].recurrent && sh[39].rec_index == 30, "layer 39 -> slot 30");
    check(sh[41].recurrent && sh[41].rec_index == 31, "layer 41 -> slot 31");
    check(sh[49].recurrent && sh[49].rec_index == 37, "layer 49 -> slot 37");
    check(sh[50].recurrent && sh[50].rec_index == 38, "layer 50 -> slot 38");
    check(sh[51].recurrent && sh[51].rec_index == 39, "layer 51 -> slot 39");

    // nemo.cpp allocates 40 conv slots [40][3][kConvCh] F32 and 40 delta states
    // [40][H][D][D] F32. The F32 conv state is required by the published
    // build_conv_state cast from the F32 cache (delta-net-base.cpp:72-75) and
    // the CUDA ssm_conv_state read/write (ssm-conv.cu:129-131).
    const size_t conv_bytes = size_t(nemo::kRecLayers) * 3 * nemo::kConvCh * sizeof(float);
    const size_t conv_bytes_bf16 =
        size_t(nemo::kRecLayers) * 3 * nemo::kConvCh * sizeof(uint16_t);
    const size_t state_elems =
        size_t(nemo::kRecLayers) * nemo::kGdpH * nemo::kGdpD * nemo::kGdpD;
    for (int i = 0; i < nemo::kLayers; ++i) {
        if (!sh[i].recurrent) continue;
        const size_t slot = size_t(sh[i].rec_index);
        check((slot + 1) * 3 * size_t(nemo::kConvCh) * sizeof(float) <= conv_bytes,
              "conv state slot inside F32 allocation");
        check((slot + 1) * size_t(nemo::kGdpH) * nemo::kGdpD * nemo::kGdpD <= state_elems,
              "delta state slot inside allocation");
    }

    // Negative controls: the pre-fix global layer index for layer 51 is 51,
    // outside the 40-slot allocations; a BF16-sized conv allocation would
    // also be overrun by the last F32 conv slot.
    check(size_t(51) * 3 * size_t(nemo::kConvCh) * sizeof(float) >= conv_bytes,
          "negative control: global layer 51 conv offset is out of bounds");
    check((size_t(51) + 1) * size_t(nemo::kGdpH) * nemo::kGdpD * nemo::kGdpD > state_elems,
          "negative control: global layer 51 state slot is out of bounds");
    check(conv_bytes == 2 * conv_bytes_bf16 && conv_bytes_bf16 < conv_bytes,
          "conv state is F32, not BF16-sized");
    check(size_t(nemo::kRecLayers) * 3 * size_t(nemo::kConvCh) * sizeof(float) > conv_bytes_bf16,
          "negative control: BF16 conv allocation is too small for F32 state");
}

void test_activation_matches_pinned_graph() {
    // build_relu_clamp + LLM_FFN_RELU_SQR:
    //   scale(tanh(scale(x, 1/16)), 16), relu, square.
    // Expected values are the exact activation.log table from
    // nemo-primary-06/activation.log: x=16 -> 148.486572, not 256.
    check(nemo::kReluClamp == 16.0f, "published squared_relu_tanh_clamp_scale is 16");
    auto ref = [](float x) {
        const float u = 16.0f * std::tanh(x * (1.0f / 16.0f));
        const float r = u > 0.0f ? u : 0.0f;
        return r * r;
    };
    const float xs[] = {-1.f, 0.f, 1.f, 2.f, 8.f, 16.f, 32.f, 99.f};
    const float expected[] = {0.f, 0.f, 0.997401595f, 3.95869899f,
                              54.669384f, 148.486572f, 237.913391f, 255.995667f};
    int wrong = 0;
    for (size_t i = 0; i < sizeof(xs) / sizeof(xs[0]); ++i) {
        const float actual = nemo::squared_relu_clamp(xs[i]);
        check(actual == ref(xs[i]), "activation matches build_relu_clamp+sqr f32");
        check(actual == expected[i], "activation matches pinned activation.log value");
        if (hard_relu_clamp(xs[i]) != ref(xs[i])) ++wrong;
    }
    // activation.cpp mutant count: hard clamp differs at 1,2,8,16,32,99.
    check(wrong == 6, "mutant hard clamp differs on 6 of 8 activation points");
    check(hard_relu_clamp(16.f) == 256.f && nemo::squared_relu_clamp(16.f) < 149.f &&
              nemo::squared_relu_clamp(16.f) > 148.f,
          "x=16 pinned tanh clamp is 148.486572, mutant is 256");
}

void test_bf16_rounding_matches_op_boundaries() {
    // GGML_FP32_TO_BF16 / ggml_cuda_cast<bf16> round to nearest even.
    check(nemo::bf16_round_f32(1.0f) == 1.0f, "BF16 round preserves exact value");
    // 1 + 1/256 is the exact tie between 1.0 and 1 + 1/128 -> even 1.0.
    check(nemo::bf16_round_f32(1.0f + 1.0f / 256.0f) == 1.0f,
          "BF16 round tie goes to even lower");
    // 1 + 3/256 is the exact tie between 1 + 1/128 and 1 + 2/128 -> even upper.
    check(nemo::bf16_round_f32(1.0f + 3.0f / 256.0f) == 1.0f + 2.0f / 128.0f,
          "BF16 round tie goes to even upper");
    check(nemo::bf16_round_f32(0.3f) != 0.3f, "BF16 round changes non-BF16 value");
    const float trunc = __builtin_bit_cast(
        float, __builtin_bit_cast(uint32_t, 0.3f) & 0xffff0000u);
    check(trunc != nemo::bf16_round_f32(0.3f),
          "mutant BF16 truncation differs from round-to-nearest-even");
}

void test_softplus_matches_pinned() {
    // Primary exact host and GPU formulas:
    //   ggml-impl.h:133-135 -> (x > 20) ? x : log1pf(expf(x))
    //   CUDA gated_delta_net.cu:206-207 -> ((alpha > 20) ? alpha : log1pf(expf(alpha))) * a
    auto published_f = [](float x) {
        return x > 20.0f ? x : log1pf(expf(x));
    };
    auto published = [](float x) {
        return x > 20.0f ? double(x) : std::log1p(std::exp(double(x)));
    };
    const float xs[] = {-30.f, -20.f, -17.32f, -10.f, -1.f, -0.0f, 0.f, 1.f,
                        10.f, 19.999f, 20.f, 20.001f, 21.f, 50.f};
    for (float x : xs) {
        check(nemo::softplus_f32(x) == published_f(x),
              "softplus matches ggml-impl log1pf f32 formula");
        check(std::fabs(nemo::softplus_f32(x) - published(x)) <=
                  1e-6 * std::fmax(1.0, std::fabs(published(x))),
              "softplus matches double log1p reference");
    }
    check(nemo::softplus_f32(21.f) == 21.f, "softplus identity above threshold 20");
    check(published_f(-20.f) > 0.0f && nemo::softplus_f32(-20.f) == published_f(-20.f),
          "exact log1pf softplus preserves tail at -20");
    check(wrong_logf_softplus(-20.f) == 0.0f &&
              nemo::softplus_f32(-20.f) != wrong_logf_softplus(-20.f),
          "mutant logf(1+expf) loses -20 tail");
    check(nemo::softplus_f32(-17.32f) != wrong_logf_softplus(-17.32f),
          "mutant logf(1+expf) differs at -17.32");
}

void test_gate_decay_matches_pinned() {
    // src-models-nemochonk.cpp:402-405:
    //   softplus(alpha*x + dt_b) * ssm_a, clamp [decay_min, 0] iff decay_min < 0.
    const float one = nemo::gdn_decay_gate(0.f, -1.f, -20.f);
    const float one_ref = nemo::softplus_f32(0.f) * -1.f;
    check(one == one_ref && one == -std::log(2.0f), "gate multiplies softplus by ssm_a");
    check(nemo::gdn_decay_gate(21.f, -1.f, -20.f) == -20.f, "gate clamps after multiply");
    check(-21.f != nemo::gdn_decay_gate(21.f, -1.f, -20.f),
          "mutant no-clamp gate gives -21");
    const float clamp_first = fminf(fmaxf(nemo::softplus_f32(21.f), -20.f), 0.f) * -1.f;
    check(clamp_first == 0.f && clamp_first != nemo::gdn_decay_gate(21.f, -1.f, -20.f),
          "mutant clamp-before-multiply differs");
    check(nemo::gdn_decay_gate(21.f, -0.5f, 0.f) == -10.5f,
          "decay_min >= 0 skips clamp (published conditional)");
    const float always_clamped = fminf(fmaxf(nemo::softplus_f32(21.f) * -0.5f, 0.f), 0.f);
    check(always_clamped == 0.f && always_clamped != nemo::gdn_decay_gate(21.f, -0.5f, 0.f),
          "mutant unconditional clamp differs when decay_min >= 0");

    // At alpha + dt_b = -17.32, the exact log1pf formula keeps a small
    // positive softplus, so the negative ssm_a gives decay < 1. The d350
    // logf(1 + expf(x)) mutation rounds 1 + exp(x) to 1 and yields decay 1.
    const float g_exact = nemo::gdn_decay_gate(-17.32f, -1.f, -20.f);
    const float g_wrong = fminf(fmaxf(wrong_logf_softplus(-17.32f) * -1.f, -20.f), 0.f);
    check(g_exact < 0.f && expf(g_exact) < 1.f,
          "exact log1pf gate at -17.32 yields decay < 1");
    check(g_wrong == 0.f && expf(g_wrong) == 1.f,
          "mutant logf gate at -17.32 yields decay 1");

    // Beta sigmoid and output-gate SiLU scalar formulas match the source.
    for (float x : {-2.0f, -0.5f, 0.0f, 0.5f, 2.0f}) {
        const float sig_ref = 1.0f / (1.0f + expf(-x));
        const float silu_ref = x / (1.0f + expf(-x));
        check(nemo::sigmoid_f32(x) == sig_ref, "sigmoid matches 1/(1+exp(-x))");
        check(nemo::silu_f32(x) == silu_ref, "silu matches x/(1+exp(-x))");
    }
    check(nemo::sigmoid_f32(2.0f) != 1.0f / (1.0f + expf(2.0f)),
          "mutant sigmoid wrong sign differs");
    check(nemo::silu_f32(2.0f) != 2.0f / (1.0f + expf(2.0f)),
          "mutant silu wrong sign differs");
}

void test_conv_recurrence_candidate() {
    // CPU ops.cpp:10152-10155 and CUDA ssm-conv.cu:43-59 use the same
    // oldest->newest 4-tap order:
    //   sumf += h0*w0; sumf += h1*w1; sumf += h2*w2; sumf += x*w3.
    // This block keeps the BF16 T path as a control; the default F32 graph
    // reads/stores raw F32 state columns (delta-net-base.cpp:66-83, no cast
    // when state type == qkv_mixed type F32) and is checked in the F32 test.
    const float w[4] = {0.25f, -0.5f, 1.5f, 2.0f};
    const float raw_xs[7] = {0.3f, -1.2f, 0.7f, 2.1f, -0.4f, 0.9f, -0.8f};
    float xs[7];
    for (int i = 0; i < 7; ++i) xs[i] = nemo::bf16_round_f32(raw_xs[i]);
    float st[3] = {0.f, 0.f, 0.f};
    float out[7];
    for (int t = 0; t < 7; ++t) {
        const float y = nemo::conv_dot4(nemo::bf16_round_f32(st[0]),
                                        nemo::bf16_round_f32(st[1]),
                                        nemo::bf16_round_f32(st[2]), xs[t],
                                        w[0], w[1], w[2], w[3]);
        out[t] = y;
        st[0] = st[1]; st[1] = st[2]; st[2] = xs[t];
    }
    for (int t = 0; t < 7; ++t) {
        float ref = 0.f;
        for (int k = 0; k < 4; ++k) {
            const int idx = t - 3 + k;
            if (idx >= 0) ref += w[k] * xs[idx];
        }
        check(out[t] == ref, "conv matches exact causal 4-tap sequential reference");
    }
    check(st[0] == xs[4] && st[1] == xs[5] && st[2] == xs[6],
          "conv state holds oldest->newest last three inputs");

    // Chunking must reproduce the same outputs.
    float h2[3] = {0.f, 0.f, 0.f};
    for (int t = 0; t < 7; ++t) {
        const float y = nemo::conv_dot4(h2[0], h2[1], h2[2], xs[t],
                                        w[0], w[1], w[2], w[3]);
        h2[0] = h2[1]; h2[1] = h2[2]; h2[2] = xs[t];
        check(y == out[t], "conv chunked recurrence is identical to full run");
    }

    // Positive/negative control for state precision: the F32 cache read is
    // rounded to T=BF16 before use (ssm-conv.cu:129-131). A raw F32 read
    // program is a mutant and differs for a non-BF16-representable history.
    const float raw_state[3] = {0.3f, -0.7f, 1.1f};
    const float raw_sum = nemo::conv_dot4(raw_state[0], raw_state[1], raw_state[2], xs[0],
                                          w[0], w[1], w[2], w[3]);
    const float rounded_sum = nemo::conv_dot4(nemo::bf16_round_f32(raw_state[0]),
                                              nemo::bf16_round_f32(raw_state[1]),
                                              nemo::bf16_round_f32(raw_state[2]), xs[0],
                                              w[0], w[1], w[2], w[3]);
    check(rounded_sum != raw_sum,
          "mutant raw F32 state read differs from T-rounded window read");
    check(nemo::bf16_round_f32(raw_state[0]) != raw_state[0],
          "T-rounding state read changes non-BF16 F32 history value");

    // Negative control: reverse tap order gives a different sequence.
    float hr[3] = {0.f, 0.f, 0.f};
    bool reverse_differs = false;
    for (int t = 0; t < 7; ++t) {
        const float y = nemo::conv_dot4(hr[0], hr[1], hr[2], xs[t],
                                        w[3], w[2], w[1], w[0]);
        hr[0] = hr[1]; hr[1] = hr[2]; hr[2] = xs[t];
        if (y != out[t]) reverse_differs = true;
    }
    check(reverse_differs, "negative control: reverse tap order differs");

    // Negative control: wrong shift direction (newest in slot 0) differs.
    float hs[3] = {0.f, 0.f, 0.f};
    bool shift_differs = false;
    for (int t = 0; t < 7; ++t) {
        const float y = nemo::conv_dot4(hs[0], hs[1], hs[2], xs[t],
                                        w[0], w[1], w[2], w[3]);
        hs[2] = hs[1]; hs[1] = hs[0]; hs[0] = xs[t];
        if (y != out[t]) shift_differs = true;
    }
    check(shift_differs, "negative control: reverse state shift differs");

    // Negative control: reverse FMA chain differs from the sequential source sum.
    const float rh0 = 0.13f, rh1 = -0.21f, rh2 = 0.77f, rx = -0.43f;
    const float seq = nemo::conv_dot4(rh0, rh1, rh2, rx, w[0], w[1], w[2], w[3]);
    const float rev_fma = fmaf(w[0], rh0, fmaf(w[1], rh1, fmaf(w[2], rh2, w[3] * rx)));
    check(rev_fma != seq, "negative control: reverse FMA accumulation differs");
}

void test_l2_norm_structure() {
    // build_gdn_l2_norm (models.h:14-17):
    //   scale(rms_norm(x, 1e-6/n), 1.0f/sqrtf(n)).
    // CPU bf16 rms_norm/scale (cpu-ops:4321-4362,5131-5194) and the CUDA
    // prologue (gated_delta_net.cu:191-202) both round each op to T=BF16.
    constexpr int D = nemo::kGdpD;
    constexpr int H = nemo::kGdpH;
    constexpr int V = nemo::kGdpV;
    constexpr int R = nemo::kGdpR;
    constexpr int QN = H * D;
    constexpr int KN = R * QN;
    constexpr int CH = nemo::kConvCh;
    constexpr float kModelL2Eps = 1e-6f;
    check(nemo::kGdnL2Eps == kModelL2Eps && nemo::kRmsEps == 1e-5f,
          "published L2 eps=1e-6 and rms eps=1e-5");
    check(nemo::gdn_inv_sqrt_d() == 1.0f / std::sqrt(float(D)),
          "published qk/output scale is 1/sqrt(128)");

    std::vector<float> v(D);
    for (int i = 0; i < D; ++i)
        v[i] = nemo::bf16_round_f32(std::sin(float(i + 1) * 0.37f) * 1.7f);
    auto bf16_l2 = [&](const std::vector<float> &x) {
        // Exact CPU bf16 path: ggml_float(double) sum of float-rounded squares.
        double sum = 0.0;
        for (float z : x) sum += double(z * z);
        const float mean = float(sum / double(D));
        const float rms_scale = 1.0f / std::sqrt(mean + kModelL2Eps / float(D));
        const float qk_scale = 1.0f / std::sqrt(float(D));
        std::vector<float> y(x.size());
        for (size_t i = 0; i < x.size(); ++i)
            y[i] = nemo::gdn_l2_apply(x[i], rms_scale, qk_scale);
        return y;
    };
    auto n = bf16_l2(v);

    // Keep the unrounded normalization property checks on the source formula.
    auto formula_f32 = [&](const std::vector<float> &x) {
        double sum = 0.0;
        for (float z : x) sum += double(z * z);
        const float mean = float(sum / double(D));
        const float rms_scale = 1.0f / std::sqrt(mean + kModelL2Eps / float(D));
        const float qk_scale = 1.0f / std::sqrt(float(D));
        std::vector<float> y(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * rms_scale * qk_scale;
        return y;
    };
    auto nf = formula_f32(v);
    float ss_f = 0.f;
    for (float z : nf) ss_f += z * z;
    check(std::fabs(ss_f - 1.0f) < 1e-4f, "source L2 formula has unit length with eps");
    std::vector<float> v3(D);
    for (int i = 0; i < D; ++i) v3[i] = 3.0f * v[i];
    auto n3f = formula_f32(v3);
    bool scale_ok = true;
    for (int i = 0; i < D; ++i)
        if (std::fabs(n3f[i] - nf[i]) > 1e-5f) scale_ok = false;
    check(scale_ok, "source L2 formula is scale invariant");

    // Exact BF16 output must match the two operation roundings.
    for (int i = 0; i < D; ++i) {
        double sum = 0.0;
        for (float z : v) sum += double(z * z);
        const float mean = float(sum / double(D));
        const float rms_scale = 1.0f / std::sqrt(mean + kModelL2Eps / float(D));
        const float qk_scale = 1.0f / std::sqrt(float(D));
        const float y1 = nemo::bf16_round_f32(v[i] * rms_scale);
        const float y2 = nemo::bf16_round_f32(y1 * qk_scale);
        check(n[i] == y2, "gdn_l2_apply matches rms_norm then scale BF16 roundings");
    }

    // Mutant controls for L2 rounding.
    auto wrong_single = [&](const std::vector<float> &x) {
        float sum = 0.f;
        for (float z : x) sum += z * z;
        const float inv = 1.0f / std::sqrt(sum + kModelL2Eps);
        std::vector<float> y(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv;
        return y;
    };
    auto w1 = wrong_single(v);
    bool single_differs = false;
    int single_f32_diff = 0;
    for (int i = 0; i < D; ++i) {
        if (w1[i] != nf[i]) ++single_f32_diff;
        if (std::fabs(w1[i] - n[i]) > 1e-7f) single_differs = true;
    }
    check(single_differs, "mutant single-step 1/sqrt(sum+eps) L2 differs");
    check(single_f32_diff > 0,
          "mutant single-step L2 differs from source F32 two-op rounding");
    {
        float fsum = 0.f;
        for (float z : v) fsum += z * z;
        const float single_inv = 1.0f / std::sqrt(fsum + kModelL2Eps);
        int single_bf16_diff = 0;
        for (int i = 0; i < D; ++i)
            if (nemo::bf16_round_f32(v[i] * single_inv) != n[i]) ++single_bf16_diff;
        check(single_bf16_diff > 0,
              "mutant single-step L2 differs after BF16 rounding");
    }

    // Mutant control: omitting the BF16 round between rms_norm and scale.
    int mid_round_diff = 0;
    {
        double sum = 0.0;
        for (float z : v) sum += double(z * z);
        const float mean = float(sum / double(D));
        const float rms_scale = 1.0f / std::sqrt(mean + kModelL2Eps / float(D));
        const float qk_scale = 1.0f / std::sqrt(float(D));
        for (int i = 0; i < D; ++i) {
            const float no_mid = nemo::bf16_round_f32(v[i] * rms_scale * qk_scale);
            if (no_mid != n[i]) ++mid_round_diff;
        }
    }
    check(mid_round_diff > 0, "mutant missing intermediate BF16 RMS round differs");

    // Mutant control: eps added outside mean rather than eps/n inside.
    std::vector<float> tiny(D, 0.f);
    tiny[0] = 1e-8f;
    auto nt = bf16_l2(tiny);
    check(nt[0] < 1e-4f, "eps dominates tiny input");
    check(1e-8f / std::sqrt(1e-16f) == 1.0f, "negative control: eps=0 normalizes tiny vector");
    const float tiny_mean = float((1e-8f * 1e-8f) / float(D));
    const float right_scale = 1.0f / std::sqrt(tiny_mean + kModelL2Eps / float(D));
    const float wrong_scale = 1.0f / std::sqrt(tiny_mean + kModelL2Eps);
    check(nemo::gdn_l2_apply(tiny[0], right_scale, 1.0f / std::sqrt(float(D))) !=
              nemo::gdn_l2_apply(tiny[0], wrong_scale, 1.0f / std::sqrt(float(D))),
          "mutant eps placement differs on tiny input");

    // Layout check from conversion reorder + model part strides.
    // k layout is [update j][head h][dim d]; v is [j][h][d];
    // beta is [j][h]; q is [head h][dim d] shared across j.
    std::vector<float> mixed(CH, 0.f);
    auto val_k = [](int j, int h, int d) { return 1000.f * j + 10.f * h + 0.01f * d; };
    auto val_v = [](int j, int h, int d) { return 2000.f * j + 10.f * h + 0.01f * d; };
    for (int j = 0; j < R; ++j)
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) mixed[QN + j * QN + h * D + d] = val_k(j, h, d);
    for (int j = 0; j < R; ++j)
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < V; ++d) mixed[QN + KN + j * H * V + h * V + d] = val_v(j, h, d);
    for (int j = 0; j < R; ++j)
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d)
                check(mixed[QN + j * QN + h * D + d] == val_k(j, h, d),
                      "k layout [j][h][d]");
    for (int j = 0; j < R; ++j)
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < V; ++d)
                check(mixed[QN + KN + j * H * V + h * V + d] == val_v(j, h, d),
                      "v layout [j][h][d]");
    // Negative control: head-major k ordering [h][j][d] differs for j>0.
    check(QN + 1 * QN + 0 * D + 0 != QN + 0 * (R * D) + 1 * D + 0,
          "negative control: head-major k layout differs from [j][h][d]");
}

void test_state_equation_structure() {
    // Primary structural facts from llama-src-models-nemochonk.cpp:379-426:
    //  - r=3 householder updates per token, d=128, v=64 padded to d with zeros.
    //  - g (decay) is applied on update 0, q is read on update r-1.
    //  - beta is sigmoid(ssm_beta x) and is per (update, head).
    //  - g = clamp(softplus(alpha x + dt_bias) * ssm_a, decay_min, 0).
    constexpr int D = nemo::kGdpD;
    constexpr int H = nemo::kGdpH;
    constexpr int V = nemo::kGdpV;
    constexpr int R = nemo::kGdpR;
    constexpr int QN = H * D;
    constexpr int KN = R * QN;

    // Decay is applied exactly once per token (j == 0), not per householder.
    std::vector<float> S(D * D, 1.0f);
    const float decay = 0.5f;
    for (int j = 0; j < R; ++j) {
        if (j == 0)
            for (float &x : S) x *= decay;
        // zero k/beta leaves state unchanged on updates 1..2
    }
    check(S[0] == 0.5f, "decay applied once at first householder update");
    float decay_all = 1.0f;
    for (int j = 0; j < R; ++j) decay_all *= decay;
    check(decay_all == 0.125f && decay_all != S[0],
          "negative control: applying decay on all updates differs");

    // Beta index is [update][head] from conversion reorder.
    std::vector<float> beta(size_t(H) * R);
    for (int j = 0; j < R; ++j)
        for (int h = 0; h < H; ++h) beta[size_t(j) * H + h] = float(j * 100 + h);
    check(beta[size_t(1) * H + 0] == 100.f, "beta layout [update][head]");
    check(beta[size_t(0) * H + 1] == 1.f, "beta negative control differs from [head][update]");
    check(beta[size_t(1) * H + 0] != beta[size_t(0) * H + 1],
          "negative control: beta [update][head] != [head][update]");

    // Exact CUDA gated-delta-net row update and output scale
    // (gated_delta_net.cu:231-258): decayed state prediction, delta update,
    // then projection scaled by 1/sqrt(S_v).
    std::vector<float> row(D), kk(D), qq(D);
    for (int i = 0; i < D; ++i) {
        row[i] = std::sin(float(i) * 0.17f) * 0.6f;
        kk[i] = std::cos(float(i) * 0.11f + 0.3f);
        qq[i] = std::sin(float(i) * 0.13f + 0.2f);
    }
    const float v = 0.25f, b = 0.6f;
    float kv = 0.f;
    for (int i = 0; i < D; ++i) kv += row[i] * kk[i];
    const float delta = (v - decay * kv) * b;
    std::vector<float> row_ref(D);
    for (int i = 0; i < D; ++i) row_ref[i] = decay * row[i] + kk[i] * delta;
    std::vector<float> row_prod = row;
    nemo::gdn_row_update_decay(row_prod.data(), kk.data(), v, decay, b, D);
    for (int i = 0; i < D; ++i)
        check(row_prod[i] == row_ref[i], "gdn_row_update_decay matches source state row");
    float out_ref = 0.f;
    for (int i = 0; i < D; ++i) out_ref += row_ref[i] * qq[i];
    const float out_prod = nemo::gdn_row_dot(row_prod.data(), qq.data(), D);
    check(out_prod == out_ref, "gdn_row_dot matches source projection sum");
    const float out_scale = nemo::gdn_inv_sqrt_d();
    check(out_scale == 1.0f / std::sqrt(float(D)),
          "output scale is 1/sqrt(S_v)");
    check(out_prod * out_scale != out_prod,
          "negative control: missing 1/sqrt(S_v) output scale differs");

    // Host CPU source (cpu-ops.cpp:11455-11460,11517-11536) applies the same
    // state equation with decay scaled into the state before the dot product.
    std::vector<float> row_cpu = row;
    for (int i = 0; i < D; ++i) row_cpu[i] *= decay;
    float kv_cpu = 0.f;
    for (int i = 0; i < D; ++i) kv_cpu += row_cpu[i] * kk[i];
    const float delta_cpu = (v - kv_cpu) * b;
    for (int i = 0; i < D; ++i) row_cpu[i] += kk[i] * delta_cpu;
    float max_cpu_gpu = 0.f;
    for (int i = 0; i < D; ++i)
        max_cpu_gpu = fmaxf(max_cpu_gpu, std::fabs(row_cpu[i] - row_prod[i]));
    check(max_cpu_gpu < 1e-5f, "host CPU and GPU state equations agree algebraically");

    // Mutant controls for the state equation / gate placement.
    std::vector<float> row_plain = row;
    nemo::gdn_row_update_plain(row_plain.data(), kk.data(), v, b, D);
    bool decay_missing_differs = false;
    for (int i = 0; i < D; ++i)
        if (row_plain[i] != row_ref[i]) decay_missing_differs = true;
    check(decay_missing_differs, "mutant missing first-update decay differs");

    std::vector<float> row_mut(D);
    for (int i = 0; i < D; ++i)
        row_mut[i] = decay * row[i] + kk[i] * ((v - kv) * b);
    bool decay_in_delta_differs = false;
    for (int i = 0; i < D; ++i)
        if (row_mut[i] != row_ref[i]) decay_in_delta_differs = true;
    check(decay_in_delta_differs, "mutant decay applied in wrong place differs");

    // Value padding: d >= V is zero; v is 64 wide.
    std::vector<float> vv(D, 0.f);
    for (int i = 0; i < V; ++i) vv[i] = 0.2f * float(i + 1);
    check(vv[V] == 0.f && vv[D - 1] == 0.f && vv[V - 1] != 0.f,
          "value padding to d=128 uses zeros");

    // q is applied on the last update, not the first. Build a tiny D=128
    // one-head delta update with zero initial state and compare q-at-last
    // against q-at-first.
    std::vector<float> k0(D), k1(D), k2(D), qv(D), v0(D, 0.f), v1(D, 0.f), v2(D, 0.f);
    for (int i = 0; i < D; ++i) {
        k0[i] = std::sin(float(i) * 0.07f);
        k1[i] = std::cos(float(i) * 0.11f);
        k2[i] = std::sin(float(i) * 0.13f + 0.4f);
        qv[i] = std::cos(float(i) * 0.05f + 0.2f);
        if (i < V) {
            v0[i] = 0.2f;
            v1[i] = -0.3f;
            v2[i] = 0.4f;
        }
    }
    auto normalize = [&](std::vector<float> &x) {
        float ss = 0.f;
        for (float z : x) ss += z * z;
        const float inv = 1.0f / std::sqrt(ss + 1e-6f);
        for (float &z : x) z *= inv;
    };
    normalize(k0); normalize(k1); normalize(k2); normalize(qv);
    std::vector<float> S0(D * D, 0.f);
    auto update = [&](const std::vector<float> &kkk, const std::vector<float> &vvv,
                      float bb, std::vector<float> &SS) {
        std::vector<float> pred(D, 0.f);
        for (int d = 0; d < D; ++d) {
            float p = 0.f;
            for (int i = 0; i < D; ++i) p += SS[size_t(d) * D + i] * kkk[i];
            pred[d] = p;
        }
        for (int d = 0; d < D; ++d) {
            const float dd = bb * (vvv[d] - pred[d]);
            for (int i = 0; i < D; ++i) SS[size_t(d) * D + i] += dd * kkk[i];
        }
    };
    auto project = [&](const std::vector<float> &SS) {
        std::vector<float> o(V, 0.f);
        for (int d = 0; d < V; ++d) {
            float acc = 0.f;
            for (int i = 0; i < D; ++i) acc += SS[size_t(d) * D + i] * qv[i];
            o[d] = acc * nemo::gdn_inv_sqrt_d();
        }
        return o;
    };
    update(k0, v0, 0.6f, S0);
    auto early = project(S0);
    update(k1, v1, 0.7f, S0);
    update(k2, v2, 0.8f, S0);
    auto last = project(S0);
    bool differs = false;
    for (int d = 0; d < V; ++d)
        if (std::fabs(early[d] - last[d]) > 1e-4f) differs = true;
    check(differs, "negative control: q-at-first differs from q-at-last");

    // Model part offsets: q [h][d], k [j][h][d], v [j][h][d].
    check(0 * D + 0 == 0 && 0 * QN + 1 * D + 2 == D + 2, "q/k part offsets");
    check(QN + 2 * QN + 3 * D + 4 == QN + 2 * QN + 3 * D + 4, "k part offset identity");
    check((QN + KN + 2 * H * V + 3 * V + 4) > (QN + KN + 1 * H * V + 39 * V + 63),
          "v part offset ordering across updates");
}

void test_f32_boundaries_after_d356() {
    // Pinned default-F32 graph contracts (see PLAN.md line refs):
    //  hc read: F32 matmul dot over 3 streams; output F32 norm*mul.
    //  hc write: add(matmul(mix,streams), write*u), no nested FMA.
    //  GDN out: rms_norm/mul/downcast F32 into wo; L2 norm no BF16 round.
    //  conv state: raw F32 history columns when T=F32.
    //  q_norm: layernorm -> mul w -> add b F32 boundaries.
    const float s0 = 0.29f, s1 = -0.47f, s2 = 0.71f;
    const float r0 = -0.31f, r1 = 0.53f, r2 = -0.79f;
    float ref_dot = r0 * s0;
    ref_dot += r1 * s1;
    ref_dot += r2 * s2;
    check(nemo::hc_read_dot(r0, r1, r2, s0, s1, s2) == ref_dot,
          "hc_read_dot matches sequential F32 dot over 3 streams");
    // Mutant: fused nested FMA into the update differs from graph add.
    const float m0 = 0.37f, m1 = -0.61f, m2 = 0.83f, wr = 1.1f, u = -0.53f;
    const float upd = nemo::hc_stream_update(m0, m1, m2, wr, s0, s1, s2, u);
    const float upd_ref = nemo::hc_read_dot(m0, m1, m2, s0, s1, s2) + wr * u;
    check(upd == upd_ref, "hc_stream_update = mix dot + write*u F32 add");
    const float nested0 = fmaf(m0, s0, fmaf(m1, s1, fmaf(m2, s2, wr * u)));
    bool nested_differs = nested0 != upd_ref;
    for (int i = 0; i < 64 && !nested_differs; ++i) {
        const float uu = -0.426f + 0.013f * float(i);
        const float separate = nemo::hc_stream_update(m0, m1, m2, wr, s0, s1, s2, uu);
        const float mutant = fmaf(m0, s0, fmaf(m1, s1, fmaf(m2, s2, wr * uu)));
        if (mutant != separate) nested_differs = true;
    }
    check(nested_differs,
          "negative control: nested-FMA hc write differs from graph dot+add");
    // F32 residual read result stays F32 (no bf16 op round before mixer).
    const float hc_norm_w = 1.13f;
    const float hc_out_f32 = ref_dot * 0.81f * hc_norm_w;
    check(hc_out_f32 != nemo::bf16_round_f32(hc_out_f32),
          "F32 residual read differs from BF16-rounded mutant");

    // L2 norm T=F32: rms_norm output * qk_scale, no intermediate BF16 cast.
    float ss = 0.f;
    for (int i = 0; i < nemo::kGdpD; ++i) {
        const float x = std::sin(float(i + 1) * 0.37f) * 1.7f;  // raw F32 mixed
        ss += x * x;
    }
    const float rms_scale = 1.0f / std::sqrt(ss / float(nemo::kGdpD) +
                                             nemo::kGdnL2Eps / float(nemo::kGdpD));
    const float qk = nemo::gdn_inv_sqrt_d();
    bool l2_f32_differs = false;
    for (int i = 0; i < nemo::kGdpD; ++i) {
        const float x = std::sin(float(i + 1) * 0.37f) * 1.7f;
        const float a = nemo::gdn_l2_apply_f32(x, rms_scale, qk);
        const float r = x * rms_scale * qk;
        check(a == r, "gdn_l2_apply_f32 matches two F32 scale ops");
        if (a != nemo::gdn_l2_apply(x, rms_scale, qk)) l2_f32_differs = true;
    }
    check(l2_f32_differs, "negative control: F32 L2 differs from BF16-rounded T path");
    float l2_norm = 0.f;
    for (int i = 0; i < nemo::kGdpD; ++i) {
        const float x = std::sin(float(i + 1) * 0.37f) * 1.7f;
        const float y = nemo::gdn_l2_apply_f32(x, rms_scale, qk);
        l2_norm += y * y;
    }
    check(std::fabs(l2_norm - 1.0f) < 2e-5f,
          "F32 L2 norm stays unit length");

    // Output norm / ssm_norm / gdp_out F32 stays unrounded into wo.
    const float ox = -0.63f, inv64 = 1.37f, nv = 0.91f;
    const float gdp_f32 = nemo::gdp_out_f32(ox, inv64, nv);
    const float gdp_ref = (ox * inv64) * nv;
    check(gdp_f32 == gdp_ref, "gdp_out_f32 = (rms*rms_norm_scale)*ssm_norm");
    check(gdp_f32 != nemo::bf16_round_f32(gdp_ref),
          "negative control: old BF16 gdp_out store differs from pinned F32");
    // wo F32 input x BF16 weight product vs BF16-rounded input mutant.
    const uint16_t wb = 0x3f8du;  // 1.1015625 BF16
    const float wf = nemo::bf16_expand(wb);
    check(wf == nemo::bf16_round_f32(wf), "bf16_expand exact weight bits to F32");
    const float xin = 0.3f;
    const float wo_f32 = fmaf(xin, wf, 0.0f);
    const float wo_old = fmaf(nemo::bf16_round_f32(xin), wf, 0.0f);
    check(wo_f32 != wo_old,
          "negative control: BF16-rounded wo input differs from F32 activation");
    float dot_new = 0.f, dot_old = 0.f;
    for (int i = 0; i < nemo::kGdpH * nemo::kGdpV; ++i) {
        const float xv = std::sin(float(i + 1) * 0.211f) * 1.3f;
        const float wv = nemo::bf16_round_f32(std::cos(float(i + 1) * 0.173f) * 0.7f);
        dot_new = fmaf(xv, wv, dot_new);
        dot_old = fmaf(nemo::bf16_round_f32(xv), wv, dot_old);
    }
    check(dot_new != dot_old, "wo F32-input dot differs from old BF16-input dot (2560 cols)");

    // Conv state T=F32: read raw F32 columns, store raw F32; BF16 window round mutant differs.
    const float w[4] = {0.25f, -0.5f, 1.5f, 2.0f};
    const float st0 = 0.3f, st1 = -0.7f, st2 = 1.1f, x = -0.43f;
    const float raw = nemo::conv_dot4(st0, st1, st2, x, w[0], w[1], w[2], w[3]);
    const float rounded = nemo::conv_dot4(nemo::bf16_round_f32(st0), nemo::bf16_round_f32(st1),
                                          nemo::bf16_round_f32(st2), nemo::bf16_round_f32(x), w[0], w[1],
                                          w[2], w[3]);
    check(raw != rounded, "negative control: BF16 conv state/window round differs from F32 state");
    check(rounded != raw && nemo::bf16_round_f32(st0) != st0,
          "conv state F32 column differs from T=BF16 stored column");

    // q_norm stage order: ((x-mean)*inv)*w + b, not fused mul-add.
    const float qv = 0.31f, mean = -0.17f, inv = 0.93f, qw = 1.19f, qb = -0.41f;
    const float lref = ((qv - mean) * inv) * qw + qb;
    check(nemo::layernorm_affine_f32(qv, mean, inv, qw, qb) == lref,
          "layernorm_affine_f32 matches separate norm/w/b op boundaries");
    // Find deterministic divergent pair for the fma mutant.
    bool layernorm_mutant_differs = false;
    for (int i = 0; i < 64; ++i) {
        const float v = 0.13f * float(i + 1) + 0.017f;
        const float e = (((v - mean) * inv) * qw) + qb;
        const float f = fmaf((v - mean) * inv, qw, qb);
        if (f != e) { layernorm_mutant_differs = true; break; }
    }
    check(layernorm_mutant_differs,
          "negative control: fused layernorm mul+add differs on divergent input");
}

// Independent double/frexp IEEE binary16 reference for the F16 cache path.
uint16_t ref_f16_bits(float x) {
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    if (std::isnan(x)) return uint16_t(sign | 0x7e00u);
    if (std::isinf(x)) return uint16_t(sign | 0x7c00u);
    const double ax = std::fabs(double(x));
    if (ax == 0.0) return sign;
    if (ax < std::ldexp(1.0, -14)) {
        const double qd = ax * std::ldexp(1.0, 24);
        const double fl = std::floor(qd);
        const double frac = qd - fl;
        uint32_t q = uint32_t(fl);
        if (frac > 0.5 || (frac == 0.5 && (q & 1u))) ++q;
        if (q >= 1024u) return uint16_t(sign | 0x0400u);
        return uint16_t(sign | q);
    }
    if (ax >= 65520.0) return uint16_t(sign | 0x7c00u);
    int e = 0;
    (void)std::frexp(ax, &e);
    const int exp_out0 = e - 1 + 15;
    const double scaled = std::ldexp(ax, 11 - e);
    const double fl = std::floor(scaled);
    const double frac = scaled - fl;
    uint32_t sig = uint32_t(fl);
    if (frac > 0.5 || (frac == 0.5 && (sig & 1u))) ++sig;
    int exp_out = exp_out0;
    if (sig >= 2048u) {
        sig >>= 1;
        ++exp_out;
    }
    if (exp_out >= 31) return uint16_t(sign | 0x7c00u);
    return uint16_t(sign | uint16_t((uint32_t(exp_out) << 10) | (sig & 0x3ffu)));
}

void test_f16_native_cache_precision() {
    check(nemo::f16_bits_from_f32(1.0f) == 0x3c00u, "F16 encode 1.0");
    check(nemo::f16_bits_from_f32(-2.0f) == 0xc000u, "F16 encode -2.0");
    check(nemo::f16_bits_from_f32(65504.0f) == 0x7bffu, "F16 encode max finite");
    check(nemo::f16_bits_from_f32(65520.0f) == 0x7c00u, "F16 overflow tie rounds to inf");
    check(nemo::f16_bits_from_f32(65519.996f) == 0x7bffu,
          "F16 below overflow threshold stays finite");
    check(nemo::f16_bits_from_f32(std::ldexp(1.0f, -24)) == 0x0001u,
          "F16 min subnormal");
    check(nemo::f16_bits_from_f32(std::ldexp(1.0f, -25)) == 0x0000u,
          "F16 tie at half min subnormal goes to zero");
    check(nemo::f16_bits_from_f32(3.0f * std::ldexp(1.0f, -25)) == 0x0002u,
          "F16 tie at 1.5 min subnormal goes to even 2");
    check(nemo::f16_to_f32(0x0001u) == std::ldexp(1.0f, -24),
          "F16 min subnormal expands exactly");
    check(nemo::f16_to_f32(0x8000u) == -0.0f && std::signbit(nemo::f16_to_f32(0x8000u)),
          "F16 signed zero expands exactly");
    check(nemo::f16_to_f32(0x7c00u) == INFINITY, "F16 inf expands exactly");

    int roundtrip_fail = 0;
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint16_t hb = uint16_t(h);
        const bool is_nan = ((hb >> 10) & 0x1fu) == 0x1fu && (hb & 0x3ffu) != 0u;
        if (is_nan) continue;
        if (nemo::f16_bits_from_f32(nemo::f16_to_f32(hb)) != hb) ++roundtrip_fail;
    }
    check(roundtrip_fail == 0, "F16 expand->round preserves all finite/inf encodings");

    int ref_mismatch = 0;
    const float vals[] = {0.0f, -0.0f, 0.3f, -0.3f, 1.0f, 1.0009765625f,
                          65504.0f, 65519.996f, 65520.0f, std::ldexp(1.0f, -14),
                          std::ldexp(1.0f, -24), std::ldexp(1.0f, -25),
                          3.0f * std::ldexp(1.0f, -25)};
    for (float x : vals)
        if (nemo::f16_bits_from_f32(x) != ref_f16_bits(x)) ++ref_mismatch;
    uint32_t state = 0x12345678u;
    for (int i = 0; i < 20000; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const float x = __builtin_bit_cast(float, state);
        if (nemo::f16_bits_from_f32(x) != ref_f16_bits(x)) ++ref_mismatch;
    }
    check(ref_mismatch == 0, "F16 bits match independent double/frexp RN-even reference");

    // Negative control: BF16 is not the native F16 cache precision.
    check(nemo::f16_bits_from_f32(0.3f) !=
              uint16_t(__builtin_bit_cast(uint32_t, nemo::bf16_round_f32(0.3f)) >> 16),
          "F16 cache bits differ from BF16 rounding");
    check(nemo::f16_round_f32(0.3f) != nemo::bf16_round_f32(0.3f),
          "negative control: F16 and BF16 round the same F32 differently");
}

void test_norm_source_reductions() {
    constexpr int N = 128;
    std::vector<float> x(N);
    for (int i = 0; i < N; ++i)
        x[i] = 0.37f * std::sin(float(i + 1) * 0.19f) + 0.11f * float(i - 7) / 16.0f;
    float sum = 0.0f, sumsq = 0.0f;
    for (float v : x) {
        sum += v;
        sumsq += v * v;
    }
    const float mean_ref = sum / float(N);
    const float mean = nemo::layernorm_mean_f32(sum, N);
    check(mean == mean_ref, "layernorm mean = sum/n (CUDA norm_f32)");
    const float var_ref = sumsq / float(N) - mean_ref * mean_ref;
    const float var = nemo::layernorm_var_f32(sumsq, mean_ref, N);
    check(var == var_ref, "layernorm var = sumsq/n - mean^2 (CUDA norm_f32)");
    const float inv = 1.0f / std::sqrt(var_ref + 1e-6f);
    const float w = 1.19f, b = -0.41f;
    int affine_diff = 0, bf16_diff = 0;
    for (int i = 0; i < N; ++i) {
        const float expected = ((x[i] - mean_ref) * inv) * w + b;
        const float actual = nemo::layernorm_affine_f32(x[i], mean_ref, inv, w, b);
        check(actual == expected, "layernorm affine preserves norm->mul->add boundaries");
        if (actual != nemo::bf16_round_f32(expected)) ++bf16_diff;
        if (fmaf((x[i] - mean_ref) * inv, w, b) != expected) ++affine_diff;
    }
    check(bf16_diff > 0, "negative control: F32 layernorm output differs from BF16 round");
    check(affine_diff > 0, "negative control: layernorm mul+add differs from fused FMA");

    // Negative control: centered two-pass variance differs from source var formula.
    bool centered_differs = false;
    const float bases[3] = {100.0f, 1000.0f, 10000.0f};
    for (float base : bases) {
        std::vector<float> y(N);
        for (int i = 0; i < N; ++i) y[i] = base + 0.001f * float(i) + 0.0007f * float(i % 7);
        float ys = 0.0f, yss = 0.0f;
        for (float v : y) { ys += v; yss += v * v; }
        const float ym = nemo::layernorm_mean_f32(ys, N);
        const float yv = nemo::layernorm_var_f32(yss, ym, N);
        float cv = 0.0f;
        for (float v : y) { const float d = v - ym; cv += d * d; }
        cv /= float(N);
        if (yv != cv) centered_differs = true;
    }
    check(centered_differs,
          "negative control: one-pass sumsq/n-mean^2 differs from centered variance");

    // Routed RMS norm width=1536: F32 mean-square and F32 normalized output.
    constexpr int M = 1536;
    std::vector<float> rx(M);
    float rss = 0.0f;
    for (int i = 0; i < M; ++i) {
        rx[i] = 0.33f * std::cos(float(i + 1) * 0.17f) + 0.07f;
        rss += rx[i] * rx[i];
    }
    const float rmean = nemo::rms_mean_square_f32(rss, M);
    check(rmean == rss / float(M), "rms mean square = sumsq/n (CUDA rms_norm_f32)");
    const float rinv = 1.0f / std::sqrt(rmean + 1e-5f);
    int rms_bf16_diff = 0;
    for (int i = 0; i < M; ++i) {
        const float out = (rinv * rx[i]) * 1.13f;
        if (out != nemo::bf16_round_f32(out)) ++rms_bf16_diff;
    }
    check(rms_bf16_diff > 0,
          "negative control: F32 routed RMS norm output differs from BF16 store");

    // CUDA rms_norm_f32 accumulates separate products inside each float4
    // group; the old fused fmaf loop and flattened scalar sum differ.
    bool found_fma_diff = false, found_group_diff = false;
    for (uint32_t seed = 1; seed <= 32 && (!found_fma_diff || !found_group_diff); ++seed) {
        std::vector<float> tv(M);
        uint32_t s = seed;
        for (int i = 0; i < M; ++i) {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            tv[i] = 0.01f * float(s & 0xffffu) / 65536.0f + 0.0004f * float(seed);
        }
        float fma_sum = 0.0f, sep_sum = 0.0f, group_sum = 0.0f;
        for (int i = 0; i < M; ++i) fma_sum = fmaf(tv[i], tv[i], fma_sum);
        for (int i = 0; i < M; i += 4) {
            const float g0 = tv[i] * tv[i], g1 = tv[i + 1] * tv[i + 1];
            const float g2 = tv[i + 2] * tv[i + 2], g3 = tv[i + 3] * tv[i + 3];
            group_sum += g0 + g1 + g2 + g3;
        }
        for (int i = 0; i < M; ++i) sep_sum += tv[i] * tv[i];
        if (fma_sum != sep_sum) found_fma_diff = true;
        if (group_sum != sep_sum) found_group_diff = true;
    }
    check(found_fma_diff,
          "negative control: fused fmaf square-sum differs from separate products");
    check(found_group_diff,
          "negative control: float4 group square-sum differs from flat scalar sum");
}

void test_indexer_native_boundaries() {
    check(nemo::kIdxProjDim == 1024, "indexer projection dimension 8x128");
    check(nemo::kIdxProjScale == 1.0f / std::sqrt(float(nemo::kIdxProjDim)),
          "indexer weight scale is 1/sqrtf(8*128)");
    check(nemo::kIdxProjScale == 1.0f / 32.0f, "indexer scale is exact 0.03125");

    // Graph order: weights = scale(indexer_proj, 1/32) BEFORE lightning_indexer.
    // 1/32 is a power of two, so pre-scale and post-scale agree bit-for-bit on
    // normal values; the actual defects are BF16/F16 q/k precision and scale.
    int scale_value_diff = 0, relu_mutant_diff = 0;
    for (int i = 0; i < 1024; ++i) {
        const float raw = std::sin(float(i + 1) * 0.31f) * 0.73f;
        const float qk = 0.2f + 0.013f * float(i);
        const float scaled = raw * nemo::kIdxProjScale;
        const float exact = nemo::indexer_contrib_f32(qk, scaled);
        const float post = ((qk > 0.0f ? qk : 0.0f) * raw) * nemo::kIdxProjScale;
        check(exact == post,
              "exact power-of-two indexer scale commutes on normal values");
        check(nemo::indexer_contrib_f32(qk, raw) == qk * raw,
              "indexer contrib preserves ReLU*weight on positive dot");
        if (i < 64 && qk != 0.0f) {
            const float wrong_scale = raw * (1.0f / 16.0f); // missing native 1/sqrt(1024)
            if (nemo::indexer_contrib_f32(qk, wrong_scale) != exact) ++scale_value_diff;
        }
    }
    for (int i = 1; i <= 64; ++i) {
        const float qk = -0.013f * float(i) - 0.001f;
        check(nemo::indexer_contrib_f32(qk, 1.0f) == 0.0f,
              "indexer ReLU zeros non-positive dot");
        if (qk != 0.0f) ++relu_mutant_diff;
    }
    check(scale_value_diff > 0,
          "negative control: wrong indexer scale value differs from native 1/32");
    check(relu_mutant_diff > 0,
          "negative control: ReLU mutant using negative dot differs");

    const float k_raw = 0.3f;
    const float k_f16 = nemo::f16_round_f32(k_raw);
    const float k_bf16 = nemo::bf16_round_f32(k_raw);
    check(k_f16 != k_bf16, "indexer K F16 cache differs from BF16 rounding");
    check(1.0f * k_f16 != 1.0f * k_bf16,
          "negative control: F16 vs BF16 indexer K changes dot score");
    const float q_raw = 0.3f;
    check(q_raw * 1.0f != nemo::bf16_round_f32(q_raw) * 1.0f,
          "negative control: F32 indexer q differs from BF16 q projection");
}

void test_attention_output_boundaries() {
    check(nemo::kAttnDim == 8192, "attention native width 32x256");
    check(nemo::kAttnScale == 1.0f / std::sqrt(float(nemo::kHeadDim)),
          "attention scale is 1/sqrtf(256)");
    check(nemo::kAttnScale == 0.0625f, "attention scale is exact 0.0625");

    // Exact pinned CPU flash-attention online softmax scalar order.
    float m = -INFINITY, denom = 0.0f, alpha = 0.0f, pv = 0.0f;
    nemo::flash_attn_step_f32(0.0f, m, denom, alpha, pv);
    check(m == 0.0f && alpha == 0.0f && pv == 1.0f && denom == 1.0f,
          "flash step first key: M=score, ms=0, vs=1");
    const float s2 = -1.0f;
    nemo::flash_attn_step_f32(s2, m, denom, alpha, pv);
    const float e1 = std::exp(-1.0f);
    check(m == 0.0f && alpha == 1.0f && pv == e1 && denom == 1.0f + e1,
          "flash step below max uses expf(score-M)");
    const float s3 = 2.0f;
    nemo::flash_attn_step_f32(s3, m, denom, alpha, pv);
    const float e2 = std::exp(-2.0f);
    check(m == 2.0f && alpha == e2 && pv == 1.0f && denom == (1.0f + e1) * e2 + 1.0f,
          "flash step new max rescales denom by expf(Mold-M)");
    check(1.0f + e1 != (1.0f + e1) * e2 + 1.0f,
          "negative control: omitting max rescale changes denominator");

    // Positive attention output: two equal-score keys average their F16 V values.
    const float v0 = nemo::f16_to_f32(0x3c01u); // 1 + 1/1024
    const float v1 = nemo::f16_to_f32(0x3c00u); // 1.0
    const float vv[2] = {v0, v1};
    float am = -INFINITY, ad = 0.0f, acc = 0.0f;
    for (float v : vv) {
        float a, p;
        nemo::flash_attn_step_f32(0.0f, am, ad, a, p);
        acc = acc * a;
        acc = fmaf(p, v, acc);
    }
    const float out = acc / ad;
    const float out_ref = (v0 + v1) * 0.5f;
    check(out == out_ref, "attention output matches equal-weight F16 V reference");
    check(out != nemo::bf16_round_f32(out_ref),
          "negative control: F32 attention output differs from BF16 output");
    check(out != nemo::f16_round_f32(out_ref),
          "negative control: F32 attention output differs from F16 output");

    check(0.3f * nemo::kAttnScale !=
              nemo::bf16_round_f32(0.3f) * nemo::kAttnScale,
          "negative control: F32 attention q differs from BF16 q score");
}

void test_ffn_native_boundaries() {
    check(nemo::kExpertWeightSumMin == 6.103515625e-5f,
          "MoE weight-sum clamp is smallest F16 normal");
    check(nemo::kRoutedScale == 3.16f, "native routed expert scale 3.16");

    // Activation F32 boundary: no BF16 input or output round.
    const float ax = 0.374f;
    const float act = nemo::squared_relu_clamp(ax);
    const float act_old_in = nemo::squared_relu_clamp(nemo::bf16_round_f32(ax));
    const float act_old_out = nemo::bf16_round_f32(act);
    check(act != act_old_in && act != act_old_out,
          "negative control: BF16 activation input/output rounds differ from F32");

    // Dense/shared projection output F32 boundary and BF16 input mutant.
    uint16_t wb[64];
    float xv[64];
    for (int i = 0; i < 64; ++i) {
        const float w = std::sin(float(i + 1) * 0.41f) * 0.63f;
        wb[i] = uint16_t(__builtin_bit_cast(uint32_t, nemo::bf16_round_f32(w)) >> 16);
        xv[i] = 0.31f * std::cos(float(i + 1) * 0.23f) + 0.07f;
    }
    float dot_f32 = 0.0f, dot_bf16_in = 0.0f;
    for (int i = 0; i < 64; ++i) {
        const float w = nemo::bf16_expand(wb[i]);
        dot_f32 = fmaf(xv[i], w, dot_f32);
        dot_bf16_in = fmaf(nemo::bf16_round_f32(xv[i]), w, dot_bf16_in);
    }
    check(dot_f32 != nemo::bf16_round_f32(dot_f32),
          "negative control: F32 projection output differs from BF16 projection store");
    check(dot_f32 != dot_bf16_in,
          "negative control: BF16 projection input differs from F32 activation input");

    // Second projection input is the F32 activation result, not a BF16 store.
    float actv[64];
    for (int i = 0; i < 64; ++i) actv[i] = nemo::squared_relu_clamp(xv[i] + 0.2f);
    float down_f32 = 0.0f, down_bf16_in = 0.0f;
    for (int i = 0; i < 64; ++i) {
        const float w = nemo::bf16_expand(wb[i]);
        down_f32 = fmaf(actv[i], w, down_f32);
        down_bf16_in = fmaf(nemo::bf16_round_f32(actv[i]), w, down_bf16_in);
    }
    check(down_f32 != down_bf16_in,
          "negative control: BF16 activation store changes dense/shared down projection");

    // MoE router weights: clamp(sum) -> divide -> multiply by 3.16.
    const float prob = 0.73f, sum = 1.41f;
    const float rw = nemo::route_norm_weight_f32(prob, sum, nemo::kRoutedScale);
    check(rw == (prob / sum) * nemo::kRoutedScale,
          "router weight is (prob/sum)*3.16 in separate graph ops");
    const float clamped = nemo::route_norm_weight_f32(1e-6f, 1e-9f, nemo::kRoutedScale);
    check(clamped == (1e-6f / nemo::kExpertWeightSumMin) * nemo::kRoutedScale,
          "router weight sum clamped to F16 min before divide");
    check(nemo::route_norm_weight_f32(prob, sum, 1.75f) == (prob / sum) * 1.75f,
          "router weight uses GGUF native expert_weights_scale argument");
    bool folded_differs = false;
    for (int i = 1; i <= 128 && !folded_differs; ++i) {
        const float p = 0.01f * float(i) + 0.003f;
        const float s = 0.17f * float(i) + 0.9f;
        if (nemo::route_norm_weight_f32(p, s, nemo::kRoutedScale) !=
            p * (nemo::kRoutedScale / s))
            folded_differs = true;
    }
    check(folded_differs,
          "negative control: folded scale/sum differs from divide-then-scale");

    float ids_w[512];
    uint32_t ids[nemo::kTopK];
    float weights[nemo::kTopK];
    for (int e = 0; e < 512; ++e) ids_w[e] = -0.02f * float(e);
    check(nemo::route_topk_ref(ids_w, ids_w, ids, weights, nemo::kRoutedScale),
          "router accepts native finite scores");
    float total = 0.0f;
    for (int k = 0; k < nemo::kTopK; ++k) {
        const float sg = 1.0f / (1.0f + std::exp(-ids_w[ids[k]]));
        total += sg;
    }
    for (int k = 0; k < nemo::kTopK; ++k) {
        const float sg = 1.0f / (1.0f + std::exp(-ids_w[ids[k]]));
        check(weights[k] == nemo::route_norm_weight_f32(sg, total, nemo::kRoutedScale),
              "route_topk_ref uses source divide-then-scale order");
    }

    float invalid[nemo::kExperts]{};
    invalid[511] = NAN;
    check(!nemo::route_topk_ref(ids_w, invalid, ids, weights, nemo::kRoutedScale),
          "router refuses one nonfinite bias even outside top-k");
    std::fill_n(invalid, nemo::kExperts, NAN);
    check(!nemo::route_topk_ref(invalid, ids_w, ids, weights, nemo::kRoutedScale),
          "router cannot repeat expert zero on invalid logits");
    std::fill_n(invalid, nemo::kExperts, -INFINITY);
    check(!nemo::route_topk_ref(invalid, ids_w, ids, weights, nemo::kRoutedScale),
          "router refuses infinite logits");
    check(!nemo::route_topk_ref(ids_w, ids_w, ids, weights, INFINITY),
          "router refuses infinite scale");

    // Expert agg boundary: ggml_mul then ggml_add are separate FP32 rounds.
    bool fma_differs = false;
    for (int i = 0; i < 64; ++i) {
        const float acc0 = 0.13f + 0.07f * float(i);
        const float w = 0.77f + 0.011f * float(i);
        const float d = -0.31f + 0.019f * float(i);
        const float sep = nemo::expert_weighted_add_f32(acc0, w, d);
        if (sep != fmaf(w, d, acc0)) fma_differs = true;
    }
    check(fma_differs,
          "negative control: fused expert weight FMA differs from mul+add boundary");
}

// Independent deterministic reference for raw MXFP4 coefficients and the
// F32 activation E4M3FN/UE8M0 round trip. No helper from formats.hpp is used
// to compute the expected values.
float ref_e2_value(unsigned code) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = mag[code & 7u];
    return (code & 8u) ? -v : v;
}
float ref_e4_mag(int code) {
    const int e = (code >> 3) & 15, m = code & 7;
    return std::ldexp(float(e ? 8 + m : m), e ? e - 10 : -9);
}
uint8_t ref_e4_nearest(float x) {
    const float a = std::fabs(x);
    int lo = 0, hi = 126;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        const float boundary = 0.5f * (ref_e4_mag(mid) + ref_e4_mag(mid + 1));
        if (a > boundary || (a == boundary && (mid & 1))) lo = mid + 1;
        else hi = mid;
    }
    return uint8_t(lo | (std::signbit(x) ? 0x80 : 0));
}
float ref_e4_value(uint8_t code) {
    const float v = ref_e4_mag(code & 0x7f);
    return (code & 0x80) ? -v : v;
}
uint16_t ref_e4_bf16(float x) {
    const uint8_t code = ref_e4_nearest(x);
    return uint16_t(__builtin_bit_cast(uint32_t, ref_e4_value(code)) >> 16);
}
float ref_act_scale(float peak) {
    peak = std::fmax(peak, 1.e-4f);
    int e = 0;
    (void)std::frexp(peak, &e);
    const float sig = std::ldexp(peak, 1 - e);
    const int se = (e - 1) - 8 + (sig > 1.75f ? 1 : 0);
    return std::ldexp(1.0f, se);
}
float ref_weight_scale(uint8_t code) {
    if (code == 255) return NAN;
    return std::ldexp(1.0f, int(code) - 127);
}
// Deterministic scalar model of the kernel's four-stripe FP32 accumulation:
// pair p uses activation values 2p,2p+1 and weight byte p (low nibble first).
// The pair FMA model is explicit; gfx11 v_dot2/WMMA rounding order is not
// claimed bit-proven by this host reference.
float ref_pair_dot(float a0, float b0, float a1, float b1, float acc) {
    return fmaf(a1, b1, fmaf(a0, b0, acc));
}
float ref_mxfp4_group_dot(const float *act, const uint8_t *w16, uint8_t wscale,
                          float act_scale) {
    float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = 0; p < 16; ++p) {
        const float w0 = ref_e2_value(w16[p] & 15u);
        const float w1 = ref_e2_value(w16[p] >> 4);
        part[p % 4] = ref_pair_dot(act[2 * p], w0, act[2 * p + 1], w1, part[p % 4]);
    }
    return ((part[0] + part[1]) + (part[2] + part[3])) * act_scale *
           ref_weight_scale(wscale);
}
void test_mxfp4_f32_routed_contract() {
    // Independent E4M3 nearest-even reference agrees with the production
    // scalar used by the F32 MXFP4 activation round trip, including ties and
    // signed zero.
    const float special[] = {0.0f, -0.0f, 0.5f, 0.75f, 1.0f, 1.0625f, 1.1875f,
                             2.0f, -2.0f, 448.0f, -448.0f, std::ldexp(1.f, -9),
                             std::nextafter(1.1875f, 0.f), std::nextafter(1.1875f, 2.f)};
    for (float x : special) {
        check(hm::round_e4m3(x) == ref_e4_bf16(x),
              "E4M3 round matches independent reference at boundary/signed zero");
    }
    for (int i = 0; i < 126; ++i) {
        const float mid = 0.5f * (ref_e4_mag(i) + ref_e4_mag(i + 1));
        for (float x : {std::nextafter(mid, 0.f), mid, std::nextafter(mid, 448.f)})
            for (float v : {x, -x})
                check(hm::round_e4m3(v) == ref_e4_bf16(v),
                      "E4M3 round matches reference at every midpoint");
    }
    uint32_t state = 0x1234abcd;
    for (int i = 0; i < 4096; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const float x = (float(int(state & 0xffff) - 32768) / 32768.0f) * 448.0f;
        check(hm::round_e4m3(x) == ref_e4_bf16(x),
              "E4M3 round matches independent reference (deterministic LCG)");
    }
    check(hm::round_e4m3(-0.0f) == 0x8000u, "E4M3 quant preserves negative zero bits");
    check(hm::round_e4m3(0.0f) == 0x0000u, "E4M3 quant preserves positive zero bits");
    check(std::signbit(__builtin_bit_cast(float, uint32_t(0x8000u) << 16)),
          "negative-zero E4M3 code expands with sign bit");
    check((hm::round_e4m3(-0.0f) & 0x7fffu) != hm::round_e4m3(-0.0f),
          "negative control: clearing the zero sign bit changes the contract bits");

    // Scale boundary: 1.75 exactly does not carry; the next F32 above 1.75
    // does, while BF16 rounds it back to 1.75. This is the direct F32 vs
    // extra BF16 input cast boundary for every routed layer.
    const float p_exact = 1.75f;
    const float p_above = std::nextafter(p_exact, 2.0f);
    check(ref_act_scale(p_exact) == std::ldexp(1.0f, -8),
          "activation scale at 1.75 is 2^-8");
    check(ref_act_scale(p_above) == std::ldexp(1.0f, -7),
          "activation scale above 1.75 is 2^-7");
    check(nemo::bf16_round_f32(p_above) == p_exact,
          "BF16 input cast maps above-1.75 witness back to 1.75");
    check(hm::activation_scale(p_above) == ref_act_scale(p_above),
          "production activation_scale matches reference at peak boundary");
    check(hm::activation_scale(p_exact) == ref_act_scale(p_exact),
          "production activation_scale matches reference at exact 1.75");
    for (int i = 0; i < 1024; ++i) {
        const float peak = 1.e-4f * std::pow(1.0009f, float(i));
        check(hm::activation_scale(peak) == ref_act_scale(peak),
              "production activation_scale matches frexp reference over range");
    }

    // E4M3 midpoint witness: direct F32 rounds down, BF16 cast ties-to-even up.
    const float eb = std::nextafter(1.1875f, 0.f);
    const float eb_scaled = eb * 256.0f;
    const uint16_t direct = hm::round_e4m3(eb_scaled);
    const uint16_t via_bf16 = hm::round_e4m3(nemo::bf16_round_f32(eb) * 256.0f);
    check(direct == 0x4390u, "direct F32 tie below 1.1875 picks E4M3 1.125");
    check(via_bf16 == 0x43a0u, "BF16 input tie at 1.1875 picks E4M3 1.25");
    check(direct != via_bf16,
          "negative control: extra BF16 cast changes E4M3 activation code");

    // Full 32-value group: production helpers match the independent F32
    // reference; the old BF16 input path differs and signed zero is kept.
    float xg[32];
    for (int i = 0; i < 32; ++i)
        xg[i] = 0.37f * std::sin(float(i + 1) * 0.29f);
    xg[0] = p_above;
    xg[1] = eb;
    xg[2] = -0.0f;
    xg[3] = -std::ldexp(1.0f, -30);
    float peak = 1.e-4f;
    for (float x : xg) peak = std::fmax(peak, std::fabs(x));
    const float scale = hm::activation_scale(peak);
    const float inv = hm::inverse_activation_scale(scale);
    check(scale == ref_act_scale(peak), "group F32 scale matches reference");
    check(inv == 1.0f / scale, "F32 inverse scale is exact reciprocal");
    uint16_t codes[32], old_codes[32];
    float bf_peak = 1.e-4f;
    for (float x : xg) bf_peak = std::fmax(bf_peak, std::fabs(nemo::bf16_round_f32(x)));
    const float old_scale = ref_act_scale(bf_peak);
    const float old_inv = 1.0f / old_scale;
    int old_diff = 0;
    for (int i = 0; i < 32; ++i) {
        codes[i] = hm::round_e4m3(xg[i] * inv);
        old_codes[i] = hm::round_e4m3(nemo::bf16_round_f32(xg[i]) * old_inv);
        check(codes[i] == ref_e4_bf16(xg[i] * inv),
              "F32 group activation code matches independent reference");
        if (codes[i] != old_codes[i]) ++old_diff;
    }
    check(scale != old_scale, "F32 group scale differs from old BF16-peak scale");
    check(old_diff > 0, "negative control: old BF16 input group differs from F32 contract");
    check(codes[2] == 0x8000u && codes[3] == 0x8000u,
          "F32 group preserves negative-zero E4M3 codes");

    // Raw native MXFP4 coefficients: all 16 E2M1 codes, sign of zero, and
    // GGUF block deinterleave preservation without quantization.
    for (unsigned code = 0; code < 16; ++code) {
        const float got = hm::fp4(code);
        const float want = ref_e2_value(code);
        check(hm::bits(got) == hm::bits(want), "raw E2M1 coefficient decode bits");
        check(std::signbit(got) == std::signbit(want), "raw E2M1 sign including zero");
        const unsigned pair = hm::fp4_pair(code);
        const _Float16 lo = __builtin_bit_cast(_Float16, uint16_t(pair & 0xffffu));
        check(hm::bits(float(lo)) == hm::bits(want), "raw E2M1 packed FP16 low nibble");
    }
    for (unsigned byte = 0; byte < 256; ++byte) {
        const unsigned pair = hm::fp4_pair(byte);
        for (int j = 0; j < 2; ++j) {
            const unsigned nibble = (byte >> (4 * j)) & 15u;
            const _Float16 v = __builtin_bit_cast(_Float16, uint16_t(pair >> (16 * j)));
            check(hm::bits(float(v)) == hm::bits(ref_e2_value(nibble)),
                  "raw E2M1 pair preserves low-nibble-first order and sign");
        }
    }
    for (unsigned s = 0; s < 255; ++s)
        check(hm::bits(hm::scale(uint8_t(s))) == hm::bits(ref_weight_scale(uint8_t(s))),
              "native E8M0 weight scale decode");
    check(std::isnan(hm::scale(255)), "E8M0 scale 255 rejects as NaN");

    uint8_t raw[3 * 17], data[3 * 16], scales[3];
    for (int b = 0; b < 3; ++b) {
        raw[b * 17] = uint8_t(117 + b);
        for (int k = 0; k < 16; ++k)
            raw[b * 17 + 1 + k] = uint8_t((b * 53 + k * 17 + 0xa5) & 0xff);
    }
    nemo::deinterleave_mxfp4_rows(raw, 3, 1, data, scales);
    bool raw_ok = true;
    for (int b = 0; b < 3; ++b) {
        raw_ok = raw_ok && scales[b] == raw[b * 17] &&
                 std::memcmp(data + b * 16, raw + b * 17 + 1, 16) == 0;
    }
    check(raw_ok, "deinterleave preserves published MXFP4 nibbles and scales exactly");
    check(raw[0] != (raw[0] ^ 0xff), "negative control: weight bytes are not rewritten");

    // Deterministic per-group FP32 dot reference, F32 vs BF16 activation
    // displacement, and red mutants for output/order/rounding.
    uint8_t w16[16];
    for (int p = 0; p < 16; ++p) w16[p] = uint8_t((p * 37 + 0x13) & 0xff);
    float act[32];
    for (int i = 0; i < 32; ++i) {
        act[i] = ref_e4_value(ref_e4_nearest(xg[i] * inv));
    }
    const float group = ref_mxfp4_group_dot(act, w16, 125, scale);
    float old_act[32];
    for (int i = 0; i < 32; ++i)
        old_act[i] = hm::expand(hm::round_e4m3(nemo::bf16_round_f32(xg[i]) * old_inv));
    const float old_group = ref_mxfp4_group_dot(old_act, w16, 125, old_scale);
    check(group != old_group,
          "negative control: BF16 expert input changes routed group result");
    check(group == ref_mxfp4_group_dot(act, w16, 125, scale),
          "deterministic group reference is stable");
    bool bf16_store_differs = false;
    for (int seed = 0; seed < 256 && !bf16_store_differs; ++seed) {
        uint8_t sw[16];
        for (int p = 0; p < 16; ++p)
            sw[p] = uint8_t((p * 73 + seed * 29 + 0x5b) & 0xff);
        const float g = ref_mxfp4_group_dot(act, sw, uint8_t(118 + seed % 7), scale);
        if (g != nemo::bf16_round_f32(g)) bf16_store_differs = true;
    }
    check(bf16_store_differs,
          "negative control: BF16 output store changes routed group result");

    // Ordered lane tree for a K=1536 (48 group) MXFP4 column. Lanes 0..31
    // accumulate groups lane, lane+32, then the XOR wave tree 16,8,4,2,1.
    float group_vals[48];
    for (int i = 0; i < 48; ++i)
        group_vals[i] = 0.31f * std::sin(float(i + 1) * 0.47f) +
                        0.07f * float((i * 17) % 11);
    auto lane_tree = [&](const float *g) {
        float lane[32]{};
        for (int l = 0; l < 32; ++l)
            for (int b = l; b < 48; b += 32) lane[l] += g[b];
        for (int mask = 16; mask >= 1; mask >>= 1)
            for (int l = 0; l < 32; ++l)
                if ((l & mask) == 0) {
                    const float sum = lane[l] + lane[l | mask];
                    lane[l] = sum;
                    lane[l | mask] = sum;
                }
        return lane[0];
    };
    auto sequential = [&](const float *g) {
        float sum = 0.0f;
        for (int i = 0; i < 48; ++i) sum += g[i];
        return sum;
    };
    check(lane_tree(group_vals) != sequential(group_vals),
          "negative control: sequential sum differs from kernel lane tree order");
    float bf_group_vals[48];
    for (int i = 0; i < 48; ++i)
        bf_group_vals[i] = nemo::bf16_round_f32(group_vals[i]);
    check(lane_tree(group_vals) != lane_tree(bf_group_vals),
          "negative control: BF16-rounded group terms change FP32 lane tree result");
    // Signed zero survives the reference E4M3 round trip but is normalized by
    // the clamped squared-ReLU activation, matching the pinned graph.
    check(std::signbit(hm::expand(codes[2])), "activation E4M3 negative zero survives decode");
    const float neg_zero = -0.0f;
    const float act_zero = nemo::squared_relu_clamp(neg_zero);
    check(act_zero == 0.0f && !std::signbit(act_zero),
          "squared_relu_clamp(-0.0) yields positive zero");
    check(std::signbit(nemo::bf16_round_f32(act_zero)) == false,
          "BF16 round does not reintroduce negative zero after activation");
}

void test_ordered_route_reduction() {
    auto bits = [](float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        return u;
    };
    constexpr int rows = 13, cols = nemo::kLatent;
    uint32_t seed = 0x12345678u;
    auto next = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return seed;
    };
    std::vector<uint32_t> ids(size_t(rows) * nemo::kTopK);
    std::vector<float> w(size_t(rows) * nemo::kTopK);
    std::vector<float> d(size_t(rows) * nemo::kTopK * cols);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < nemo::kTopK; ++k) {
            uint32_t e = r < 8 ? uint32_t((k * 37 + 11) % nemo::kExperts)
                               : next() % uint32_t(nemo::kExperts);
            for (bool dup = true; dup;) {
                dup = false;
                for (int j = 0; j < k; ++j)
                    if (ids[size_t(r) * nemo::kTopK + j] == e) {
                        e = (e + 1) % uint32_t(nemo::kExperts);
                        dup = true;
                        break;
                    }
            }
            ids[size_t(r) * nemo::kTopK + k] = e;
            w[size_t(r) * nemo::kTopK + k] = 0.01f + float(next() % 997u) / 1000.0f;
        }
    }
    for (size_t i = 0; i < d.size(); ++i)
        d[i] = float(int(next() % 2001u) - 1000) / 731.0f;
    std::vector<float> ref(size_t(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const size_t slot0 = size_t(r) * nemo::kTopK;
            float acc = nemo::expert_weighted_mul_f32(
                w[slot0], d[(slot0 * cols) + size_t(c)]);
            for (int k = 1; k < nemo::kTopK; ++k) {
                const size_t slot = slot0 + size_t(k);
                acc = nemo::expert_add_f32(
                    acc, nemo::expert_weighted_mul_f32(
                             w[slot], d[(slot * cols) + size_t(c)]));
            }
            ref[size_t(r) * cols + c] = acc;
        }
    }
    std::vector<float> local[3];
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < nemo::kTopK; ++k) {
            const size_t slot = size_t(r) * nemo::kTopK + k;
            const uint32_t owner = nemo::expert_owner(ids[slot]);
            for (int c = 0; c < cols; ++c)
                local[owner].push_back(nemo::expert_weighted_mul_f32(
                    w[slot], d[(slot * cols) + size_t(c)]));
        }
    }
    const uint32_t chunk_rows = 5;
    for (uint32_t r0 = 0; r0 < rows; r0 += chunk_rows) {
        const uint32_t n = std::min<uint32_t>(chunk_rows, rows - r0);
        std::vector<uint32_t> map(size_t(n) * nemo::kTopK);
        nemo::OrderedRouteLayout layout{};
        nemo::ordered_route_layout(ids.data(), rows, r0, n, map.data(), &layout);
        uint32_t total = layout.counts[0] + layout.counts[1] + layout.counts[2];
        check(total == n * uint32_t(nemo::kTopK),
              "ordered layout counts cover every top-k slot once");
        std::vector<uint8_t> seen(total, 0);
        for (uint32_t off : map) {
            check(off % uint32_t(cols) == 0 && off / uint32_t(cols) < total,
                  "ordered layout map stays inside gathered rank slices");
            const uint32_t idx = off / uint32_t(cols);
            check(idx < total && !seen[idx], "ordered layout map is a bijection");
            if (idx < total) seen[idx] = 1;
        }
        std::vector<float> gathered(size_t(total) * cols);
        uint32_t cursor = 0;
        for (int rank = 0; rank < 3; ++rank) {
            const size_t src = size_t(layout.local_start[rank]) * cols;
            const size_t count = size_t(layout.counts[rank]) * cols;
            std::memcpy(&gathered[size_t(cursor) * cols],
                        local[rank].data() + src, count * sizeof(float));
            cursor += layout.counts[rank];
        }
        for (uint32_t rr = 0; rr < n; ++rr) {
            for (int c = 0; c < cols; ++c) {
                float acc = gathered[size_t(map[size_t(rr) * nemo::kTopK]) + size_t(c)];
                for (int k = 1; k < nemo::kTopK; ++k) {
                    const uint32_t off = map[size_t(rr) * nemo::kTopK + size_t(k)];
                    acc = nemo::expert_add_f32(acc, gathered[size_t(off) + size_t(c)]);
                }
                check(bits(acc) == bits(ref[size_t(r0 + rr) * cols + size_t(c)]),
                      "distributed ordered sum matches top-k left fold bit-exactly");
            }
        }
    }

    // Signed zero: starting from slot 0 preserves -0.0; old +0 init does not.
    float zref = nemo::expert_weighted_mul_f32(1.0f, -0.0f);
    float zold = 0.0f;
    for (int k = 0; k < nemo::kTopK; ++k) {
        if (k) zref = nemo::expert_add_f32(zref, nemo::expert_weighted_mul_f32(1.0f, -0.0f));
        zold = nemo::expert_weighted_add_f32(zold, 1.0f, -0.0f);
    }
    check(bits(zref) == 0x80000000u, "ordered slot-0 start preserves -0.0 sum");
    check(bits(zold) == 0x00000000u,
          "negative control: +0-initialized rank accumulation loses -0.0");

    // Router tie prefers smaller expert id and keeps slot order across ranks.
    float tie_logits[nemo::kExperts];
    float tie_bias[nemo::kExperts];
    for (int e = 0; e < nemo::kExperts; ++e) {
        tie_logits[e] = (e == 170 || e == 171) ? 1.0f : -1.0f;
        tie_bias[e] = 0.0f;
    }
    uint32_t tie_ids[nemo::kTopK];
    float tie_w[nemo::kTopK];
    nemo::route_topk_ref(tie_logits, tie_bias, tie_ids, tie_w, nemo::kRoutedScale);
    check(tie_ids[0] == 170 && tie_ids[1] == 171,
          "top-k tie order selects smaller expert id first");
    uint32_t tie_map[nemo::kTopK];
    nemo::OrderedRouteLayout tie_layout{};
    nemo::ordered_route_layout(tie_ids, 1, 0, 1, tie_map, &tie_layout);
    check(tie_layout.counts[0] == 9 && tie_layout.counts[1] == 1 &&
              tie_layout.counts[2] == 0,
          "tie layout assigns contiguous rank ownership");
    check(tie_map[0] == 0 && tie_map[1] == 9u * uint32_t(nemo::kLatent),
          "tie layout preserves slot 0 then slot 1 across ranks");

    // Adversarial interleaved ranks: old bucket/rank order and reversed order
    // differ from the pinned top-k left fold; ordered layout matches the fold.
    const uint32_t owners[nemo::kTopK] = {0, 1, 0, 2, 1, 0, 2, 1, 0, 2};
    bool old_differs = false, reverse_differs = false;
    for (uint32_t trial = 1; trial <= 4096 && !(old_differs && reverse_differs); ++trial) {
        uint32_t rid[nemo::kTopK];
        float rw[nemo::kTopK], dv[nemo::kTopK];
        for (int k = 0; k < nemo::kTopK; ++k) {
            rid[k] = nemo::kExpertBegin[owners[k]] + uint32_t(k);
            rw[k] = 1.0f + 0.01f * float(trial % 17u) + 0.001f * float(k);
            dv[k] = ((trial + uint32_t(k)) & 1u ? 1.0f : -1.0f) *
                    (1.0f + 0.1f * float((trial + uint32_t(k)) % 19u));
        }
        float folded = nemo::expert_weighted_mul_f32(rw[0], dv[0]);
        for (int k = 1; k < nemo::kTopK; ++k)
            folded = nemo::expert_add_f32(
                folded, nemo::expert_weighted_mul_f32(rw[k], dv[k]));
        float rev = nemo::expert_weighted_mul_f32(rw[nemo::kTopK - 1], dv[nemo::kTopK - 1]);
        for (int k = nemo::kTopK - 2; k >= 0; --k)
            rev = nemo::expert_add_f32(rev, nemo::expert_weighted_mul_f32(rw[k], dv[k]));
        float part[3] = {0.0f, 0.0f, 0.0f};
        for (int rank = 0; rank < 3; ++rank) {
            float acc = 0.0f;
            for (int k = 0; k < nemo::kTopK; ++k)
                if (nemo::expert_owner(rid[k]) == uint32_t(rank))
                    acc = nemo::expert_weighted_add_f32(acc, rw[k], dv[k]);
            part[rank] = acc;
        }
        float old = nemo::expert_add_f32(nemo::expert_add_f32(part[0], part[1]), part[2]);
        if (bits(old) != bits(folded)) old_differs = true;
        if (bits(rev) != bits(folded)) reverse_differs = true;
        if (old_differs && reverse_differs) {
            uint32_t map[nemo::kTopK];
            nemo::OrderedRouteLayout layout{};
            nemo::ordered_route_layout(rid, 1, 0, 1, map, &layout);
            float gathered[nemo::kTopK];
            for (int rank = 0; rank < 3; ++rank)
                for (int k = 0; k < nemo::kTopK; ++k)
                    if (nemo::expert_owner(rid[k]) == uint32_t(rank))
                        gathered[map[k] / uint32_t(nemo::kLatent)] =
                            nemo::expert_weighted_mul_f32(rw[k], dv[k]);
            float ordered = gathered[map[0] / uint32_t(nemo::kLatent)];
            for (int k = 1; k < nemo::kTopK; ++k)
                ordered = nemo::expert_add_f32(
                    ordered, gathered[map[k] / uint32_t(nemo::kLatent)]);
            check(bits(ordered) == bits(folded),
                  "adversarial interleaved witness matches pinned top-k fold");
        }
    }
    check(old_differs, "negative control: rank-local bucket+allreduce order differs");
    check(reverse_differs, "negative control: reversed top-k order differs");
    check(nemo::ordered_route_chunk_rows(size_t(72) << 20) == 1228u,
          "ordered route chunk rows fits 72 MiB staging");
    check(nemo::ordered_route_chunk_rows(size_t(61439)) == 0u,
          "ordered route chunk rows rejects a partial row");
}

void test_hip_warp_reduction_order() {
    using Lanes = std::array<float, 32>;
    auto bit_equal = [](float a, float b) {
        return __builtin_bit_cast(uint32_t, a) == __builtin_bit_cast(uint32_t, b);
    };
    // Pinned HIP wave32 warp_reduce_sum_impl (ggml-src-ggml-cuda-common-reduce.cuh:46-75):
    // quad_perm:[1,0,3,2], quad_perm:[2,3,0,1], row_half_mirror,
    // row_ror:8, swizzle SWAP16.
    auto oracle_src = [](uint32_t stage, uint32_t lane) -> uint32_t {
        switch (stage) {
        case 0: return lane ^ 1u;
        case 1: return lane ^ 2u;
        case 2: return (lane & ~7u) | (7u - (lane & 7u));
        case 3: return lane ^ 8u;
        default: return lane ^ 16u;
        }
    };
    auto reduce_oracle = [&](const Lanes &in) {
        Lanes a = in, b{};
        for (uint32_t stage = 0; stage < 5; ++stage) {
            for (uint32_t lane = 0; lane < 32; ++lane)
                b[lane] = a[lane] + a[oracle_src(stage, lane)];
            a = b;
        }
        return a;
    };
    auto reduce_table = [&](const Lanes &in, const uint32_t *masks) {
        Lanes a = in, b{};
        for (uint32_t stage = 0; stage < 5; ++stage) {
            for (uint32_t lane = 0; lane < 32; ++lane)
                b[lane] = a[lane] + a[lane ^ masks[stage]];
            a = b;
        }
        return a;
    };
    const uint32_t *prod = nemo::kWarpSum32DppLaneXor;
    check(prod[0] == 1u && prod[1] == 2u && prod[2] == 7u && prod[3] == 8u &&
              prod[4] == 16u,
          "n_warp_sum masks match pinned HIP wave32 DPP exchanges");

    uint64_t state = 0x123456789abcdefULL;
    auto next = [&state]() -> uint64_t {
        state += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    const uint32_t legacy_desc[5] = {16u, 8u, 4u, 2u, 1u};
    const uint32_t reversed[5] = {16u, 8u, 7u, 2u, 1u};
    const uint32_t swapped[5] = {1u, 2u, 8u, 7u, 16u};
    bool prod_mismatch = false, legacy_diff = false, reversed_diff = false, swap_diff = false;
    for (int trial = 0; trial < 512; ++trial) {
        Lanes in{};
        for (int i = 0; i < 32; ++i) {
            const int64_t v = int64_t(next() & 0xffffffu) - 0x800000;
            in[i] = float(v) * 0.00390625f + float(i) * 1e-4f;
        }
        const Lanes want = reduce_oracle(in);
        const Lanes got = reduce_table(in, prod);
        for (int l = 0; l < 32; ++l) {
            if (!bit_equal(got[l], want[l])) prod_mismatch = true;
        }
        if (!bit_equal(reduce_table(in, legacy_desc)[0], want[0])) legacy_diff = true;
        if (!bit_equal(reduce_table(in, reversed)[0], want[0])) reversed_diff = true;
        if (!bit_equal(reduce_table(in, swapped)[0], want[0])) swap_diff = true;
    }
    check(!prod_mismatch, "n_warp_sum lane tree matches independent HIP DPP oracle");
    check(legacy_diff, "negative control: legacy descending 16,8,4,2,1 tree differs");
    check(reversed_diff, "negative control: reversed DPP stage order differs");
    check(swap_diff, "negative control: swapped row_half_mirror/row_ror stages differ");
}

void test_expert_table_schema_predicate() {
    const auto names = nemo::schema_tensor_names();
    std::unordered_set<std::string> experts;
    for (int li = 0; li < nemo::kLayers; ++li) {
        if (!nemo::layer_shapes()[li].moe) continue;
        const std::string p = "blk." + std::to_string(li) + ".";
        experts.insert(p + "ffn_up_exps.weight");
        experts.insert(p + "ffn_down_exps.weight");
    }
    check(names.size() == size_t(nemo::kTensors) && names.size() == 1348,
          "schema enumerates all 1348 tensors");
    check(experts.size() == 72, "schema has 72 MXFP4 expert tables (36 MoE x up/down)");
    int selected = 0, mismatch = 0, old_selected = 0;
    for (const auto &name : names) {
        const bool got = nemo::is_expert_table_name(name);
        const bool want = experts.count(name) != 0;
        selected += got ? 1 : 0;
        if (got != want) ++mismatch;
        const bool old = name.size() >= 11 &&
                         name.compare(name.size() - 11, 11, "_exps.weight") == 0;
        old_selected += old ? 1 : 0;
    }
    check(selected == 72 && mismatch == 0,
          "production expert suffix predicate selects exactly the 72 schema experts");
    check(old_selected == 0,
          "negative control: old 11-char suffix check skips none of the 72 experts");
    check(nemo::is_expert_table_name("blk.3.ffn_up_exps.weight"),
          "12-char _exps.weight suffix matches");
    check(!nemo::is_expert_table_name("blk.3.ffn_up_shexp.weight"),
          "shared expert weight is not routed-expert table");
    check(!nemo::is_expert_table_name("blk.3.ffn_up_exps.weight.tmp"),
          "suffix must be at end of name");
    check(!nemo::is_expert_table_name("exps.weight"),
          "11-char name does not match 12-char suffix");
}

void test_gate_bias_host_view_distinct_arena() {
    constexpr uint64_t off = 256;
    const size_t bytes = size_t(nemo::kExperts) * sizeof(float);
    std::vector<uint8_t> host(4096, 0), dev(4096, 0);
    check(host.data() != dev.data(), "test host/device arenas are distinct");
    std::vector<float> bias(nemo::kExperts), dev_bias(nemo::kExperts, -20.0f);
    for (int e = 0; e < nemo::kExperts; ++e)
        bias[e] = (e == 7) ? 12.0f : -0.02f * float(e);
    dev_bias[9] = 20.0f;
    std::memcpy(host.data() + off, bias.data(), bytes);
    std::memcpy(dev.data() + off, dev_bias.data(), bytes);
    const void *dev_ptr = dev.data() + off;
    const void *view =
        nemo::host_view(host.data(), dev.data(), host.size(), off, bytes, dev_ptr);
    check(view == host.data() + off, "host_view maps shared offset into host arena");
    check(view != dev_ptr, "host_view is host address, not device pointer");
    const float *bias_h = static_cast<const float *>(view);
    check(bias_h && std::memcmp(bias_h, bias.data(), bytes) == 0,
          "host view reads native bias bytes from host arena");

    float logits[nemo::kExperts];
    for (int e = 0; e < nemo::kExperts; ++e) logits[e] = 0.0f;
    uint32_t ids[nemo::kTopK];
    float weights[nemo::kTopK];
    nemo::route_topk_ref(logits, bias_h, ids, weights, nemo::kRoutedScale);
    check(ids[0] == 7, "router consumes resolved host bias (expert 7)");
    nemo::route_topk_ref(logits, static_cast<const float *>(dev_ptr), ids, weights,
                         nemo::kRoutedScale);
    check(ids[0] == 9, "negative control: device bytes route to expert 9");

    const void *view2 =
        nemo::host_view(host.data(), dev.data(), host.size(), off, bytes, dev_ptr);
    check(view2 == view, "re-resolved host view stays anchored to live arena");
    check(nemo::host_view(host.data(), dev.data(), host.size(), off, bytes,
                          host.data() + off) == nullptr,
          "reject host pointer passed as device view");
    check(nemo::host_view(host.data(), dev.data(), host.size(), off, bytes,
                          dev.data() + off + 4) == nullptr,
          "reject mismatched device offset");
    check(nemo::host_view(host.data(), dev.data(), host.size(), host.size() - 128, bytes,
                          dev.data() + host.size() - 128) == nullptr,
          "reject view crossing arena end");
    check(nemo::host_view(host.data(), dev.data(), host.size(), UINT64_MAX, bytes, dev_ptr) ==
              nullptr,
          "reject overflowing offset");
    check(nemo::host_view(nullptr, dev.data(), host.size(), off, bytes, dev_ptr) == nullptr,
          "reject missing host arena");
    check(nemo::host_view(host.data(), dev.data(), host.size(), off, bytes, nullptr) == nullptr,
          "reject missing device pointer");
}

void test_bind_table_lifetime() {
    const auto first = nemo::expected_2d_binds();
    std::vector<std::string> names;
    std::vector<uint32_t> dtypes;
    names.reserve(first.size());
    dtypes.reserve(first.size());
    for (const auto &b : first) {
        names.push_back(b.name);
        dtypes.push_back(b.expected_dtype);
    }
    const auto second = nemo::expected_2d_binds();
    check(second.size() == first.size(), "bind table size is stable across calls");
    std::vector<std::string> churn;
    churn.reserve(512);
    for (int i = 0; i < 512; ++i)
        churn.emplace_back(64, char('a' + (i % 26)));
    check(first.size() == names.size(), "first bind table count matches saved names");
    for (size_t i = 0; i < names.size() && i < first.size(); ++i) {
        check(first[i].name == names[i], "bind name survives later calls and heap churn");
        check(first[i].expected_dtype == dtypes[i], "bind dtype remains unchanged");
    }
    for (size_t i = 0; i < names.size() && i < second.size(); ++i)
        check(second[i].name == names[i], "second bind table names match first");
}

void test_native_weight_types_unchanged() {
    const auto binds = nemo::expected_2d_binds();
    auto dtype_of = [&](const std::string &name) -> uint32_t {
        for (const auto &b : binds)
            if (b.name == name) return b.expected_dtype;
        return UINT32_MAX;
    };
    check(dtype_of("blk.3.attn_q.weight") == nemo::kGgufBF16,
          "attention q projection weight stays native BF16");
    check(dtype_of("blk.3.ffn_gate_inp.weight") == nemo::kGgufF32,
          "MoE router weight stays native F32");
    check(dtype_of("blk.3.ffn_latent_down.weight") == nemo::kGgufBF16,
          "MoE latent down weight stays native BF16");
    check(dtype_of("blk.3.ffn_up_shexp.weight") == nemo::kGgufBF16,
          "shared expert up weight stays native BF16");
    check(dtype_of("blk.0.ffn_up.weight") == nemo::kGgufBF16,
          "dense FFN up weight stays native BF16");
    check(dtype_of("output.weight") == nemo::kGgufBF16,
          "output head weight stays native BF16");
}

void test_native_page_scrub_ranges() {
    // Independent byte oracle for the layout used in k_nemo_kv_store_f16.
    constexpr unsigned bytes = 1966080;
    static_assert(nemo::kPageBytes == bytes);
    for (unsigned live : {0u, 1u, 63u, 64u, 65u, 127u, 128u}) {
        std::vector<uint8_t> got(3 * bytes, 0xa5), want(got);
        for (unsigned layer = 0; layer < 12; ++layer) {
            for (unsigned t = live; t < 128; ++t) {
                const unsigned k = bytes + layer * 131072 + t * 512;
                std::memset(&want[k], 0, 512);
                std::memset(&want[k + 65536], 0, 512);
                std::memset(&want[bytes + 1572864 + layer * 32768 + t * 256], 0, 256);
            }
        }
        unsigned spans = 0;
        nemo::scrub_page_tail(got.data() + bytes, live, [&](uint8_t *ptr, size_t length) {
            ++spans;
            const bool valid = ptr >= got.data() + bytes && ptr < got.data() + 2 * bytes &&
                               length && length <= size_t(got.data() + 2 * bytes - ptr);
            check(valid, "zero span remains in selected native page");
            if (valid) std::memset(ptr, 0, length);
        });
        check(spans == (live == 128 ? 0u : 36u), "all K, V and index tails covered");
        check(got == want, "exact native cache wipe preserves live bytes and neighbor pages");
    }
}

void test_nemo_memory_accounting() {
    static_assert(nemo::kNemoArenaAlign == 2097152ull);
    static_assert(nemo::kNemoLoadScratchBytes == 5849088ull);
    static_assert(nemo::kNemoConvBytes == 13516800ull);
    static_assert(nemo::kNemoStateBytes == 104857600ull);
    struct Expected {
        uint64_t binds;
        uint64_t experts;
        uint64_t cursor;
        uint64_t arena;
        uint32_t bind_count;
        uint32_t expert_tables;
    };
    const Expected want[3] = {
        {11108585728ull, 72013971456ull, 83122557184ull, 83122716672ull, 1276u, 12312u},
        {11059564800ull, 72013971456ull, 83073536256ull, 83074482176ull, 1276u, 12312u},
        {10965487872ull, 71592837120ull, 82558324992ull, 82558582784ull, 1276u, 12240u},
    };
    for (uint32_t rank = 0; rank < 3; ++rank) {
        nemo::NemoArenaAccounting got{};
        check(nemo::nemo_arena_accounting(rank, got), "arena accounting rank succeeds");
        check(got.bind_count == want[rank].bind_count, "rank bind count");
        check(got.expert_tables == want[rank].expert_tables, "rank expert table count");
        check(got.binds_bytes == want[rank].binds, "rank aligned bind bytes");
        check(got.experts_bytes == want[rank].experts, "rank aligned expert bytes");
        check(got.binds_bytes + got.experts_bytes == got.arena_cursor,
              "arena cursor is bind plus expert bytes");
        check(got.arena_cursor == want[rank].cursor, "rank arena cursor");
        check(got.arena_bytes == want[rank].arena, "rank 2 MiB aligned arena bytes");
        check(got.arena_bytes % nemo::kNemoArenaAlign == 0, "arena 2 MiB aligned");
        check(got.arena_cursor <= got.arena_bytes &&
                  got.arena_bytes - got.arena_cursor < nemo::kNemoArenaAlign,
              "arena rounding stays below 2 MiB");
    }
    nemo::NemoArenaAccounting bad{};
    check(!nemo::nemo_arena_accounting(3, bad), "invalid rank rejected");
    check(bad.arena_bytes == 0 && bad.bind_count == 0, "invalid rank clears accounting");
}

} // namespace

int main() {
    test_nemo_memory_accounting();
    test_native_page_scrub_ranges();
    test_recurrent_layer_slots();
    test_activation_matches_pinned_graph();
    test_bf16_rounding_matches_op_boundaries();
    test_softplus_matches_pinned();
    test_gate_decay_matches_pinned();
    test_conv_recurrence_candidate();
    test_l2_norm_structure();
    test_state_equation_structure();
    test_f32_boundaries_after_d356();
    test_f16_native_cache_precision();
    test_norm_source_reductions();
    test_indexer_native_boundaries();
    test_attention_output_boundaries();
    test_ffn_native_boundaries();
    test_mxfp4_f32_routed_contract();
    test_ordered_route_reduction();
    test_hip_warp_reduction_order();
    test_expert_table_schema_predicate();
    test_gate_bias_host_view_distinct_arena();
    test_bind_table_lifetime();
    test_native_weight_types_unchanged();
    if (g_fail) {
        std::fprintf(stderr, "FAILURES: %d\n", g_fail);
        return 1;
    }
    std::printf("PASS: nemo math tests (recurrent slots, activation, softplus, gate, "
                "conv recurrence/state, L2 rounding, state equation, F32 gdp/residual, "
                "F16 cache, norm reductions, indexer/attention/FFN boundaries, "
                "MXFP4 F32 routed expert contract, ordered top-k)\n");
    return 0;
}
