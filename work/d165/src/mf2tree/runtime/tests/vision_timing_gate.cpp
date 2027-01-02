// Review-only vision timing gate. Reuses the verified parity helpers in
// vision_gate.cpp; strict on-device parity runs before any timing event.
// CPU-only by default; --run-gfx1151 is the explicit device opt-in.
#define main vision_gate_unused_main
#include "vision_gate.cpp"
#undef main

#include <cstdarg>
#include <string>

namespace {

#if defined(HM_VISION_DPP_PAIRED) && HM_VISION_DPP_PAIRED
constexpr bool kPairedTiming = true;
constexpr const char *kVariant = "paired";
constexpr const char *kDppArm = "paired_dpp";
#else
constexpr bool kPairedTiming = false;
constexpr const char *kVariant = "plain";
constexpr const char *kDppArm = "dpp";
#endif

struct TimingSet {
    const char *name = nullptr;
    const char *kind = nullptr;
    unsigned size = 0;
    const char *arm_a = nullptr;
    const char *arm_b = nullptr;
    std::array<double, 8> a_us{};
    std::array<double, 8> b_us{};
};

void append(std::string &s, const char *fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    require(n > 0 && size_t(n) < sizeof(buf), "json_format");
    require(s.size() + size_t(n) < kJsonLimit, "json_limit");
    s.append(buf, size_t(n));
}

void emit(const std::string &json) {
    require(json.size() < kJsonLimit && !json.empty(), "json_limit");
    const std::string line = json + "\n";
    require(std::fwrite(line.data(), 1, line.size(), stdout) == line.size() &&
                std::fflush(stdout) == 0,
            "json_write");
}

void enqueue_baseline_v1b(Device &g, unsigned rows, const LayerWeightsDev &W,
                          Buf<uint16_t> &x, Buf<uint16_t> &y, Buf<uint16_t> &qkv,
                          Buf<uint16_t> &attn, Buf<uint16_t> &mid, Buf<float> &f32,
                          Buf<uint16_t> &b16) {
    require(hm_rmsnorm_bf16(g.ctx, x.data(), W.norm1.data(), y.data(), rows, kWidth, 1e-6f) == HM_OK,
            "timing_base_rms1");
    require(hm_bf16_gemm(g.ctx, y.data(), W.wqkv_w.data(), f32.data(), rows, kV1bWqkv, kWidth) == HM_OK,
            "timing_base_wqkv");
    hmrt::ops::bias_cast_bf16(f32.data(), W.wqkv_b.data(), qkv.data(), rows, kV1bWqkv);
    hmrt::ops::vision_rope(qkv.data(), 1u, rows, kHeads, kHeadDim);
    hmrt::ops::vision_attention(qkv.data(), attn.data(), rows, hmrt::ops::VisionAttention::Strict);
    require(hm_bf16_gemm(g.ctx, attn.data(), W.wo_w.data(), f32.data(), rows, kWidth, kWidth) == HM_OK,
            "timing_base_wo");
    hmrt::ops::bias_cast_bf16(f32.data(), W.wo_b.data(), y.data(), rows, kWidth);
    hmrt::ops::add_bf16(x.data(), y.data(), x.data(), size_t(rows) * kWidth);
    require(hm_rmsnorm_bf16(g.ctx, x.data(), W.norm2.data(), y.data(), rows, kWidth, 1e-6f) == HM_OK,
            "timing_base_rms2");
    require(hm_bf16_gemm(g.ctx, y.data(), W.mlp_w1.data(), f32.data(), rows, 2 * kV1bInter, kWidth) == HM_OK,
            "timing_base_w1");
    hmrt::ops::cast_f32_bf16(f32.data(), b16.data(), size_t(rows) * 2 * kV1bInter);
    hmrt::ops::vision_silu_mul(b16.data(), mid.data(), rows, kV1bInter);
    require(hm_bf16_gemm(g.ctx, mid.data(), W.mlp_w2.data(), f32.data(), rows, kWidth, kV1bInter) == HM_OK,
            "timing_base_w2");
    hmrt::ops::cast_f32_bf16(f32.data(), b16.data(), size_t(rows) * kWidth);
    hmrt::ops::add_bf16(x.data(), b16.data(), x.data(), size_t(rows) * kWidth);
}

void enqueue_fused_v1b(Device &g, unsigned rows, const LayerWeightsDev &W,
                       Buf<uint16_t> &x, Buf<uint16_t> &y, Buf<uint16_t> &qkv,
                       Buf<uint16_t> &attn, Buf<uint16_t> &mid) {
    hmrt::ops::vision_v1b_norm_wqkv_rope(x.data(), W.norm1.data(), y.data(), W.wqkv_w.data(),
                                         W.wqkv_b.data(), qkv.data(), rows, rows);
    hmrt::ops::vision_attention(qkv.data(), attn.data(), rows, hmrt::ops::VisionAttention::Strict);
    hmrt::ops::vision_v1b_wo_res_norm(attn.data(), W.wo_w.data(), W.wo_b.data(), x.data(),
                                      W.norm2.data(), y.data(), rows);
    hmrt::ops::vision_v1b_mlp_w1_silu(y.data(), W.mlp_w1.data(), mid.data(), rows);
    hmrt::ops::vision_v1b_mlp_w2_res(mid.data(), W.mlp_w2.data(), x.data(), rows);
    (void)g;
}

double timed_attention_once(Device &g, unsigned n, bool use_dpp,
                            const Buf<uint16_t> &qkv, Buf<uint16_t> &out,
                            hipEvent_t e0, hipEvent_t e1) {
    g.check_budget("timing_attn");
    g.clear_err();
    if (hipStreamSynchronize(g.stream) != hipSuccess) die("timing_attn_clear_sync");
    if (hipEventRecord(e0, g.stream) != hipSuccess) die("timing_attn_event0");
    if (use_dpp) hmrt::ops::vision_attention_dpp_v2(qkv.data(), out.data(), n);
    else hmrt::ops::vision_attention(qkv.data(), out.data(), n, hmrt::ops::VisionAttention::Strict);
    if (hipEventRecord(e1, g.stream) != hipSuccess) die("timing_attn_event1");
    if (hipStreamSynchronize(g.stream) != hipSuccess) die("timing_attn_sync");
    g.sync_ok("timing_attn");
    float ms = 0.f;
    if (hipEventElapsedTime(&ms, e0, e1) != hipSuccess) die("timing_attn_elapsed");
    require(std::isfinite(ms) && ms > 0.f, "timing_attn_nonpositive");
    return double(ms) * 1000.0;
}

void time_attention_case(Device &g, unsigned n, TimingSet &set, unsigned &checks) {
    Buf<uint16_t> qkv(g, size_t(n) * kStride), out_a(g, size_t(n) * kWidth),
        out_b(g, size_t(n) * kWidth);
    qkv.upload(make_qkv(n, 0x95u + n));
    hipEvent_t e0 = nullptr, e1 = nullptr;
    require(hipEventCreate(&e0) == hipSuccess && hipEventCreate(&e1) == hipSuccess, "timing_event");
    for (unsigned w = 0; w < 4; ++w) {
        (void)timed_attention_once(g, n, false, qkv, out_a, e0, e1);
        (void)timed_attention_once(g, n, true, qkv, out_b, e0, e1);
    }
    guards(g, qkv, out_a, out_b);
    for (unsigned c = 0; c < 4; ++c) {
        set.a_us[2 * c] = timed_attention_once(g, n, false, qkv, out_a, e0, e1);
        set.b_us[2 * c] = timed_attention_once(g, n, true, qkv, out_b, e0, e1);
        set.b_us[2 * c + 1] = timed_attention_once(g, n, true, qkv, out_b, e0, e1);
        set.a_us[2 * c + 1] = timed_attention_once(g, n, false, qkv, out_a, e0, e1);
    }
    guards(g, qkv, out_a, out_b);
    require(exact_equal(out_a.read(), out_b.read()), "timing_attn_parity");
    ++checks;
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    set.kind = "attention";
    set.size = n;
    set.arm_a = "strict";
    set.arm_b = kDppArm;
    (void)kPairedTiming;
}

double timed_v1b_once(Device &g, unsigned rows, const LayerWeightsDev &W, bool fused,
                      Buf<uint16_t> &x0, Buf<uint16_t> &x_a, Buf<uint16_t> &x_b,
                      Buf<uint16_t> &y, Buf<uint16_t> &qkv, Buf<uint16_t> &attn,
                      Buf<uint16_t> &mid, Buf<float> &f32, Buf<uint16_t> &b16,
                      hipEvent_t e0, hipEvent_t e1) {
    g.check_budget("timing_v1b");
    Buf<uint16_t> &x = fused ? x_b : x_a;
    if (hipMemcpyAsync(x.data(), x0.data(), size_t(rows) * kWidth * sizeof(uint16_t),
                       hipMemcpyDeviceToDevice, g.stream) != hipSuccess)
        die("timing_v1b_reset");
    g.clear_err();
    if (hipStreamSynchronize(g.stream) != hipSuccess) die("timing_v1b_reset_sync");
    if (hipEventRecord(e0, g.stream) != hipSuccess) die("timing_v1b_event0");
    if (fused) enqueue_fused_v1b(g, rows, W, x, y, qkv, attn, mid);
    else enqueue_baseline_v1b(g, rows, W, x, y, qkv, attn, mid, f32, b16);
    if (hipEventRecord(e1, g.stream) != hipSuccess) die("timing_v1b_event1");
    if (hipStreamSynchronize(g.stream) != hipSuccess) die("timing_v1b_sync");
    g.sync_ok("timing_v1b");
    float ms = 0.f;
    if (hipEventElapsedTime(&ms, e0, e1) != hipSuccess) die("timing_v1b_elapsed");
    require(std::isfinite(ms) && ms > 0.f, "timing_v1b_nonpositive");
    return double(ms) * 1000.0;
}

void time_v1b_case(Device &g, unsigned rows, const LayerWeightsDev &W, TimingSet &set,
                   unsigned &checks) {
    Buf<uint16_t> x0(g, size_t(rows) * kWidth), x_a(g, size_t(rows) * kWidth),
        x_b(g, size_t(rows) * kWidth), y(g, size_t(rows) * kWidth),
        qkv(g, size_t(rows) * kV1bWqkv), attn(g, size_t(rows) * kWidth),
        mid(g, size_t(rows) * kV1bInter);
    Buf<float> f32(g, size_t(rows) * 2 * kV1bInter);
    Buf<uint16_t> b16(g, size_t(rows) * 2 * kV1bInter);
    x0.upload(make_activation(rows));
    hipEvent_t e0 = nullptr, e1 = nullptr;
    require(hipEventCreate(&e0) == hipSuccess && hipEventCreate(&e1) == hipSuccess, "timing_event");
    for (unsigned w = 0; w < 4; ++w) {
        (void)timed_v1b_once(g, rows, W, false, x0, x_a, x_b, y, qkv, attn, mid, f32, b16, e0, e1);
        (void)timed_v1b_once(g, rows, W, true, x0, x_a, x_b, y, qkv, attn, mid, f32, b16, e0, e1);
    }
    guards(g, x0, x_a, x_b, y, qkv, attn, mid, f32, b16);
    for (unsigned c = 0; c < 4; ++c) {
        set.a_us[2 * c] = timed_v1b_once(g, rows, W, false, x0, x_a, x_b, y, qkv, attn, mid, f32, b16, e0, e1);
        set.b_us[2 * c] = timed_v1b_once(g, rows, W, true, x0, x_a, x_b, y, qkv, attn, mid, f32, b16, e0, e1);
        set.b_us[2 * c + 1] = timed_v1b_once(g, rows, W, true, x0, x_a, x_b, y, qkv, attn, mid, f32, b16, e0, e1);
        set.a_us[2 * c + 1] = timed_v1b_once(g, rows, W, false, x0, x_a, x_b, y, qkv, attn, mid, f32, b16, e0, e1);
    }
    guards(g, x0, x_a, x_b, y, qkv, attn, mid, f32, b16);
    require(exact_equal(x_a.read(), x_b.read()), "timing_v1b_parity");
    ++checks;
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    set.kind = "v1b";
    set.size = rows;
    set.arm_a = "baseline";
    set.arm_b = "v1b";
}

int run_timing_mode() {
    Device g;
    unsigned parity_checks = 0, parity_attention = 0, parity_v1b = 0;
    uint64_t parity_hash = 0;
    for (unsigned n : {1u, 17u, 32u, 33u, 257u, 1024u, 8418u}) {
        attention_parity(g, n, make_qkv(n, 0x51u + n), parity_hash, parity_checks);
        ++parity_attention;
    }
    for (auto [n, row] : {std::pair{2u, 0u}, std::pair{32u, 0u}, std::pair{33u, 0u},
                          std::pair{4u, 2u}, std::pair{4u, 1u}}) {
        attention_parity(g, n, cancellation_qkv(n, row), parity_hash, parity_checks);
        ++parity_attention;
    }
    TimingSet sets[5];
    sets[0].name = "attn_257";
    sets[1].name = "attn_1024";
    sets[2].name = "attn_8418";
    sets[3].name = "v1b_32";
    sets[4].name = "v1b_2048";
    {
        const LayerWeightsHost wh = make_weights();
        const LayerWeightsDev W(g, wh);
        for (unsigned rows : {17u, 32u, 33u, 64u, 2048u}) {
            v1b_parity(g, rows, W, parity_checks);
            ++parity_v1b;
        }
        guards(g, W.norm1, W.norm2, W.wqkv_b, W.wo_b, W.wqkv_w, W.wo_w, W.mlp_w1, W.mlp_w2);
        // Parity re-check complete; timing starts only after this point.
        time_attention_case(g, 257u, sets[0], parity_checks);
        time_attention_case(g, 1024u, sets[1], parity_checks);
        time_attention_case(g, 8418u, sets[2], parity_checks);
        time_v1b_case(g, 32u, W, sets[3], parity_checks);
        time_v1b_case(g, 2048u, W, sets[4], parity_checks);
        guards(g, W.norm1, W.norm2, W.wqkv_b, W.wo_b, W.wqkv_w, W.wo_w, W.mlp_w1, W.mlp_w2);
    }
    const unsigned canaries = unsigned(g.canary_checks);
    const size_t peak = g.peak;
    g.close();
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_start).count();
    check_wall();
    std::string json;
    json.reserve(4096);
    append(json,
           "{\"t\":\"end\",\"v\":1,\"kind\":\"vision_timing\",\"mode\":\"gfx1151\","
           "\"variant\":\"%s\",\"correct\":true,\"unit\":\"us\",\"parity_checks\":%u,"
           "\"parity_attention_cases\":%u,\"parity_v1b_rows\":%u,"
           "\"warmups_per_arm\":4,\"abba_cycles\":4,\"observations_per_arm\":8,"
           "\"order\":\"ABBA\",\"canary_checks\":%u,\"peak_dev_b\":%zu,"
           "\"wall_s\":%.6f,\"parity_hash\":\"%016llx\",\"cases\":[",
           kVariant, parity_checks, parity_attention, parity_v1b, canaries, peak, wall,
           (unsigned long long)parity_hash);
    for (size_t i = 0; i < 5; ++i) {
        const TimingSet &c = sets[i];
        append(json, "%s{\"name\":\"%s\",\"kind\":\"%s\",\"size\":%u,"
                     "\"arm_a\":\"%s\",\"arm_b\":\"%s\",\"observations\":8,"
                     "\"a_us\":[",
               i ? "," : "", c.name, c.kind, c.size, c.arm_a, c.arm_b);
        for (size_t j = 0; j < 8; ++j) append(json, "%s%.6f", j ? "," : "", c.a_us[j]);
        append(json, "],\"b_us\":[");
        for (size_t j = 0; j < 8; ++j) append(json, "%s%.6f", j ? "," : "", c.b_us[j]);
        append(json, "]}");
    }
    append(json, "]}");
    emit(json);
    return 0;
}

int run_timing_cpu() {
    unsigned checks = 0, negative = 0;
    struct C { unsigned n, row; uint16_t expected; };
    for (C c : {C{2, 0, 0xb930}, C{32, 0, 0xb726}, C{33, 0, 0xb721},
                C{4, 2, 0xb8aa}, C{4, 1, 0xbb04}}) {
        auto out = ref_attention(cancellation_qkv(c.n, c.row), c.n);
        require(out[0] == c.expected, "cpu_cancellation");
        ++checks;
    }
    auto qkv = make_qkv(8, 0x123u);
    auto ref = ref_attention(qkv, 8);
    for (uint16_t v : ref) require(finite_bf16(v), "cpu_ref_nonfinite");
    ++checks;
    auto bad = ref;
    bad[0] ^= 1u;
    size_t mismatch = 0;
    require(!exact_equal(ref, bad, &mismatch) && mismatch == 1, "cpu_negative_control");
    ++negative;
    using namespace hmrt::vision_v1b;
    require(split_vision_rows(16).wmma_rows == 0 && split_vision_rows(16).tail_rows == 16,
            "v1b_tail16");
    require(split_vision_rows(17).wmma_rows == 17 && split_vision_rows(17).tail_rows == 0,
            "v1b_head17");
    require(split_vision_rows(2050).wmma_rows == 2048 && split_vision_rows(2050).tail_rows == 2,
            "v1b_tail2050");
    require(!aligner_uses_wmma(16) && aligner_uses_wmma(17), "v1b_aligner_boundary");
    require(v1b_dispatches(10240, 1024) == 164, "v1b_dispatches");
    require(!hmrt::vision_order::use_large_tile(256) && hmrt::vision_order::use_large_tile(257),
            "dpp_tile_boundary");
    for (unsigned lane = 0; lane < 16; ++lane)
        require(hmrt::vision_order::inv_group(hmrt::vision_order::group(lane)) == lane,
                "dpp_gray_bijection");
    require(plan_scratch(10240, 1024).total_bytes <=
                size_t(13504ull * 10240ull + 18432ull * 1024ull + 39424ull * 2048ull + 4096ull),
            "v1b_scratch_budget");
    checks += 5;
    check_wall();
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_start).count();
    std::string json;
    append(json,
           "{\"t\":\"end\",\"v\":1,\"kind\":\"vision_timing\",\"mode\":\"cpu\","
           "\"variant\":\"%s\",\"correct\":true,\"checks\":%u,\"negative_controls\":%u,"
           "\"cancellations\":5,\"peak_dev_b\":0,\"wall_s\":%.6f}",
           kVariant, checks, negative, wall);
    emit(json);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    g_start = std::chrono::steady_clock::now();
    bool run = false, abba = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--run-gfx1151")) run = true;
        else if (!std::strcmp(argv[i], "--abba")) abba = true;
        else if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) {
            std::fprintf(stderr, "usage: %s [--run-gfx1151 [--abba]]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "vision_timing_gate: unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    if (abba && !run) {
        std::fprintf(stderr, "vision_timing_gate: --abba requires --run-gfx1151\n");
        return 2;
    }
    try {
        return run ? run_timing_mode() : run_timing_cpu();
    } catch (...) {
        die("exception");
    }
}
