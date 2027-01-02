#include "../src/vision_shard.hpp"
#include "vision_exact.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>

using namespace vision_exact;

#define CHECK(expr)                                                                    \
    do {                                                                               \
        if (!(expr)) {                                                                 \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr); \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

static uint64_t trace_words(const StageTrace &t) {
    uint64_t n = t.final.size();
    for (const auto &s : t.stages) n += s.size();
    return n;
}

static uint64_t trace_diff(const StageTrace &a, const StageTrace &b) {
    CHECK(a.stages.size() == b.stages.size());
    CHECK(a.final.size() == b.final.size());
    uint64_t diff = 0;
    for (size_t i = 0; i < a.stages.size(); ++i) {
        CHECK(a.stages[i].size() == b.stages[i].size());
        for (size_t j = 0; j < a.stages[i].size(); ++j)
            diff += a.stages[i][j] != b.stages[i][j];
    }
    for (size_t i = 0; i < a.final.size(); ++i) diff += a.final[i] != b.final[i];
    return diff;
}

static int bf16_ulp_order(Bf v) {
    int u = v;
    return (u & 0x8000) ? -(u & 0x7fff) : (u & 0x7fff);
}

static int max_ulp(const std::vector<Bf> &a, const std::vector<Bf> &b) {
    CHECK(a.size() == b.size());
    int worst = 0;
    for (size_t i = 0; i < a.size(); ++i)
        worst = std::max(worst, std::abs(bf16_ulp_order(a[i]) - bf16_ulp_order(b[i])));
    return worst;
}

static double cosine(const std::vector<Bf> &a, const std::vector<Bf> &b) {
    CHECK(a.size() == b.size());
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double x = f32_from_bf16(a[i]), y = f32_from_bf16(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    CHECK(na > 0 && nb > 0);
    return dot / std::sqrt(na * nb);
}

static double rel_rms(const std::vector<Bf> &got, const std::vector<Bf> &ref) {
    CHECK(got.size() == ref.size());
    double diff = 0, norm = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        double g = f32_from_bf16(got[i]), r = f32_from_bf16(ref[i]);
        diff += (g - r) * (g - r);
        norm += r * r;
    }
    CHECK(norm > 0);
    return std::sqrt(diff / norm);
}

static void test_loader_layout_and_release() {
    constexpr uint64_t kNative = 970506240ull;
    CHECK(kNative % 3 == 0);
    constexpr uint64_t kShard = kNative / 3;
    static_assert(kShard == 323502080ull, "native vision shard split");
    CHECK(kShard == 323502080ull);
    // 308.52 MiB logical shard, 310 MiB 2 MiB-aligned loader arena.
    constexpr uint64_t kMiB = 1ull << 20;
    CHECK(kShard > 308 * kMiB && kShard < 309 * kMiB);
    CHECK(hmrt::arena_align_2m(kShard) == 310 * kMiB);

    const uint64_t block_elems =
        3072ull * 1024 + 3072 + 1024ull * 1024 + 1024 + 5632ull * 1024 +
        1024ull * 2816 + 2 * 1024;
    const uint64_t native =
        (32 * block_elems + (1024 * 588 + 1024 + 1024) +
         (5120ull * 9216 + 5120 + 5120ull * 5120 + 5120)) * 2;
    CHECK(native == kNative);
    const uint64_t gathered = native + 1024 * 608 * 2 + 3 * 5120 * 2;
    CHECK(gathered == 971782144ull);

    const uint64_t sections[4] = {123456789012ull, 45678901234ull, kShard, 0};
    const auto layout = hmrt::load_arena_layout(sections);
    uint64_t legacy = 0;
    for (int k = 0; k < 3; ++k) legacy = hmrt::arena_align_2m(legacy + sections[k]);
    CHECK(layout.vision_arena_bytes == 310 * kMiB);
    CHECK(layout.main_arena_bytes == legacy - layout.vision_arena_bytes);
    CHECK(layout.resident_total_bytes == legacy);
    CHECK(layout.base[0] == 0);
    CHECK(layout.base[1] == hmrt::arena_align_2m(sections[0]));

    // Exercise the production release template on a real mmap arena with a
    // test double for ModelWeights::Arena::release (no HIP device needed).
    struct FakeArena {
        uint8_t *host = nullptr, *dev = nullptr;
        size_t bytes = 0;
        int releases = 0;
        void release() {
            if (host) {
                CHECK(munmap(host, bytes) == 0);
                ++releases;
            }
            host = dev = nullptr;
            bytes = 0;
        }
    };
    struct FakeLocal {
        const uint8_t *ptr = nullptr;
        uint64_t bytes = 0;
    };
    struct FakeTensor {
        FakeLocal local;
    };
    struct FakeWeights {
        struct Meta { uint64_t resident_bytes = 0; } meta;
        FakeArena vision_arena;
        FakeTensor patch_w, patch_b, norm_w, aligner_w1, aligner_w1_b, aligner_w2, aligner_w2_b;
        FakeTensor image_start, image_end, image_newline;
        struct Block {
            FakeTensor wqkv_w, wqkv_b, wo_w, wo_b, mlp_w1, mlp_w2, norm1, norm2;
        };
        std::vector<Block> vision_blocks;
        struct Entry { int key; FakeLocal second; };
        std::vector<Entry> tensors;
    } w;
    w.meta.resident_bytes = layout.resident_total_bytes + 4096;
    w.vision_arena.bytes = layout.vision_arena_bytes;
    void *p = mmap(nullptr, size_t(layout.vision_arena_bytes), PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(p != MAP_FAILED);
    auto *bytes = static_cast<uint8_t *>(p);
    w.vision_arena.host = bytes;
    w.vision_arena.dev = bytes;
    w.patch_w.local.ptr = bytes;
    w.patch_w.local.bytes = 1024;
    w.vision_blocks.resize(1);
    w.vision_blocks[0].wqkv_w.local.ptr = bytes;
    w.tensors.push_back({1, {bytes + 16, 2048}});
    w.tensors.push_back({2, {bytes + layout.vision_arena_bytes, 2048}}); // outside range
    const uint64_t before = w.meta.resident_bytes;
    CHECK(hmrt::release_vision_shard_arena(w) == layout.vision_arena_bytes);
    CHECK(!w.tensors[0].second.ptr && !w.tensors[0].second.bytes);
    CHECK(w.tensors[1].second.ptr && w.tensors[1].second.bytes == 2048);
    CHECK(w.vision_arena.bytes == 0 && !w.vision_arena.host && !w.vision_arena.dev &&
          w.vision_arena.releases == 1);
    CHECK(w.meta.resident_bytes ==
          hmrt::resident_bytes_after_release(before, layout.vision_arena_bytes));
    CHECK(w.meta.resident_bytes == before - layout.vision_arena_bytes);
    CHECK(!w.patch_w.local.ptr && !w.patch_w.local.bytes);
    CHECK(!w.vision_blocks[0].wqkv_w.local.ptr);
    const uint64_t after = w.meta.resident_bytes;
    CHECK(hmrt::release_vision_shard_arena(w) == 0);
    CHECK(w.meta.resident_bytes == after && w.vision_arena.releases == 1);

    const uint64_t no_vision[4] = {sections[0], sections[1], 0, 0};
    const auto plain = hmrt::load_arena_layout(no_vision);
    CHECK(plain.vision_arena_bytes == 0);
    CHECK(plain.main_arena_bytes == plain.resident_total_bytes);
    CHECK(hmrt::resident_bytes_after_release(7, 9) == 0);

    std::printf("vision_exact: loader reclaim %llu B logical (%.2f MiB), "
                "%llu B aligned (%.2f MiB)\n",
                static_cast<unsigned long long>(kShard),
                double(kShard) / double(kMiB),
                static_cast<unsigned long long>(layout.vision_arena_bytes),
                double(layout.vision_arena_bytes) / double(kMiB));
}

static void test_bf16_conversion() {
    CHECK(bf16_from_f32(0.f) == 0x0000u);
    CHECK(bf16_from_f32(-0.f) == 0x8000u);
    CHECK(bf16_from_f32(1.f) == 0x3f80u);
    CHECK(bf16_from_f32(0.5f) == 0x3f00u);
    CHECK(bf16_from_f32(std::numeric_limits<float>::infinity()) == 0x7f80u);
    CHECK(bf16_from_f32(-std::numeric_limits<float>::infinity()) == 0xff80u);
    CHECK(bf16_from_f32(std::numeric_limits<float>::quiet_NaN()) == 0x7fc0u);
    CHECK(bf16_from_f32(f32_from_bits(0x00800001u)) == 0x0080u);
    CHECK(bf16_from_f32(f32_from_bits(0x3f808000u)) == 0x3f80u); // tie -> even
    CHECK(bf16_from_f32(f32_from_bits(0x3f818000u)) == 0x3f82u); // tie -> even
    for (uint32_t i = 0; i < 65536; ++i) {
        float f = f32_from_bf16(uint16_t(i));
        if (std::isnan(f)) CHECK(bf16_from_f32(f) == 0x7fc0u);
        else CHECK(bf16_from_f32(f) == uint16_t(i));
    }
}

static void test_ozaki_residual() {
    Rng rng(0x7a5b1c3d9e2f4a6cull);
    uint64_t exact = 0, total = 0;
    auto take = [&](float p) {
        Split3 s = split3(p);
        double recon = double(s.p0) + double(s.p1) + double(s.p2);
        if (recon == double(p)) ++exact;
        ++total;
    };
    for (int i = 0; i < 1000000; ++i) {
        uint32_t exp = 64 + (rng.next32() % 63); // normal probabilities, 2^-63..2^-1
        uint32_t mant = rng.next32() & 0x7fffffu;
        take(f32_from_bits((exp << 23) | mant));
    }
    const uint32_t edge_bits[9] = {0x3F800000, 0x3F7FFFFF, 0x3F000001, 0x3EFFFFFF,
                                   0x3F61EC39, 0x00800001, 0x3A800001, 0x35800001,
                                   0x2F7FFFFF};
    for (uint32_t u : edge_bits) take(f32_from_bits(u));
    CHECK(total == 1000009 && exact == 1000008);
    Split3 bad = split3(f32_from_bits(0x00800001u));
    CHECK(bf16_from_f32(bad.p0) == 0x0080u && bad.p1 == 0.f && bad.p2 == 0.f);
    std::printf("vision_exact: Ozaki-3 residual exact on %llu/%llu FP32 probabilities\n",
                static_cast<unsigned long long>(exact), static_cast<unsigned long long>(total));
}

static void test_cancellation() {
    struct Expect {
        int n;
        Bf strict;
        Bf ozaki2;
    };
    const Expect expected[] = {{2, 0xb930u, 0xb92fu}, {32, 0xb726u, 0xb726u},
                               {33, 0xb721u, 0xb721u}};
    for (const auto &e : expected) {
        CancelResult r = cancellation(e.n);
        CHECK(r.strict == e.strict);
        CHECK(r.term1 == 0x0000u);
        CHECK(r.ozaki2 == e.ozaki2);
        CHECK(r.ozaki3 == e.strict);
        if (e.n == 2) CHECK(r.ozaki2 == Bf(r.strict - 1));

        // The same control through the full 16-lane attention paths.
        std::vector<Bf> qkv(size_t(e.n) * 3 * 64, 0);
        for (int k = 0; k < e.n; ++k) {
            Bf *tok = qkv.data() + size_t(k) * 192;
            // Q at [0..64), K at [64..128), V at [128..192).
            if (k == 0) {
                tok[0] = bf16_from_f32(1.f);
                tok[64] = bf16_from_f32(-1.f);
                tok[128] = bf16_from_f32(1.f);
            }
            if (k == 1) tok[128] = bf16_from_f32(-113.f / 128.f);
        }
        auto strict = attention_lanes(qkv, uint32_t(e.n), 1, 64, false);
        auto dpp = attention_lanes(qkv, uint32_t(e.n), 1, 64, true);
        auto oz = attention_ozaki3(qkv, uint32_t(e.n), 1, 64, 64, true);
        CHECK(strict[0] == e.strict);
        CHECK(dpp[0] == e.strict);
        CHECK(oz[0] == e.strict);
    }
    std::printf("vision_exact: Ozaki-3 cancellation control 0 ULP at N=2,32,33; "
                "1-term=0x0000; Ozaki-2 N=2=0xb92f\n");
}

static void test_dpp_zero_ulp() {
    const uint32_t sizes[] = {1, 2, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65};
    uint64_t words = 0;
    for (uint32_t n : sizes) {
        Rng rng(0x55aa0000ull + n);
        std::vector<Bf> qkv(size_t(n) * 3 * 16 * 64);
        for (auto &x : qkv) x = bf16_from_f32((rng.unit() - 0.5f) * 1.5f);
        auto strict = attention_lanes(qkv, n, 16, 64, false);
        auto dpp = attention_lanes(qkv, n, 16, 64, true);
        CHECK(strict == dpp);
        words += strict.size();
    }
    // Negative control: a different XOR reduction basis must change the
    // exact FP32 result on a cancellation witness.
    float strict[16] = {}, wrong[16] = {};
    strict[2] = f32_from_bits(0x49800000u);
    strict[3] = f32_from_bits(0x4c000001u);
    strict[7] = f32_from_bits(0xc5801800u);
    strict[8] = f32_from_bits(0xc5801800u);
    std::copy(std::begin(strict), std::end(strict), std::begin(wrong));
    const int strict_masks[4] = {8, 4, 2, 1};
    const int dpp_masks[4] = {15, 7, 3, 1};
    reduce_masks(strict, strict_masks);
    reduce_masks(wrong, dpp_masks);
    CHECK(bits_from_f32(strict[0]) != bits_from_f32(wrong[0]));
    std::printf("vision_exact: DPP zero-ULP parity on %llu BF16 words; "
                "wrong reduction basis detected\n",
                static_cast<unsigned long long>(words));
}

static std::vector<Bf> synthetic_patches() {
    constexpr int kW = 28, kH = 28, kPatch = 14;
    std::vector<uint8_t> rgb(size_t(kW) * kH * 3);
    for (int y = 0; y < kH; ++y)
        for (int x = 0; x < kW; ++x)
            for (int c = 0; c < 3; ++c)
                rgb[(size_t(y) * kW + x) * 3 + c] =
                    uint8_t((x * 37 + y * 53 + c * 97 + ((x * y) >> 1)) & 0xff);
    std::vector<Bf> patches(size_t(4) * 588, 0);
    constexpr int kPatchK = 588;
    for (int th = 0; th < 2; ++th)
        for (int tw = 0; tw < 2; ++tw) {
            Bf *dst = patches.data() + size_t(th * 2 + tw) * kPatchK;
            for (int c = 0; c < 3; ++c)
                for (int py = 0; py < kPatch; ++py)
                    for (int px = 0; px < kPatch; ++px) {
                        int x = tw * kPatch + px, y = th * kPatch + py;
                        float v = float(rgb[(size_t(y) * kW + x) * 3 + c]) / 255.f;
                        v = (v - 0.5f) / 0.5f;
                        dst[c * 196 + py * kPatch + px] = bf16_from_f32(v);
                    }
        }
    return patches;
}

static void test_vision_image_parity() {
    const Geometry g;
    Rng rng(0x20261225ull);
    BlockWeights w = make_weights(g, rng);
    std::vector<Bf> patch_w(size_t(g.hidden) * 588);
    for (auto &x : patch_w) x = rng.scaled_weight(588);
    std::vector<Bf> patch_b(g.hidden);
    for (auto &x : patch_b) x = bf16_from_f32((rng.unit() - 0.5f) * 0.02f);
    const auto patches = synthetic_patches();
    const uint32_t tokens = 4, n_h = 2, n_w = 2, blocks = 32;
    auto embed_f = gemm_f32(patches, tokens, 588, patch_w, g.hidden);
    auto x = add_bias_cast(embed_f, patch_b, tokens, g.hidden);

    const auto baseline = run_vision(g, w, x, tokens, n_h, n_w, blocks, false,
                                     AttentionMode::Strict);
    const auto baseline_dpp = run_vision(g, w, x, tokens, n_h, n_w, blocks, false,
                                         AttentionMode::Dpp);
    const auto fused_strict = run_vision(g, w, x, tokens, n_h, n_w, blocks, true,
                                         AttentionMode::Strict);
    const auto fused_dpp = run_vision(g, w, x, tokens, n_h, n_w, blocks, true,
                                      AttentionMode::Dpp);
    CHECK(trace_diff(baseline, baseline_dpp) == 0);
    CHECK(trace_diff(baseline, fused_strict) == 0);
    CHECK(trace_diff(baseline, fused_dpp) == 0);

    // Negative controls prove the rounding boundaries are observable.
    EpiloguePolicy no_res; no_res.round_residual = false;
    EpiloguePolicy no_w1; no_w1.round_w1 = false;
    EpiloguePolicy no_w2; no_w2.round_w2 = false;
    CHECK(trace_diff(baseline, run_vision(g, w, x, tokens, n_h, n_w, blocks, true,
                                          AttentionMode::Dpp, no_res)) > 0);
    CHECK(trace_diff(baseline, run_vision(g, w, x, tokens, n_h, n_w, blocks, true,
                                          AttentionMode::Dpp, no_w1)) > 0);
    CHECK(trace_diff(baseline, run_vision(g, w, x, tokens, n_h, n_w, blocks, true,
                                          AttentionMode::Dpp, no_w2)) > 0);

    const auto block_fp32 = run_vision(g, w, x, tokens, n_h, n_w, blocks, true,
                                       AttentionMode::BlockFp32);
    const auto ozaki3 = run_vision(g, w, x, tokens, n_h, n_w, blocks, true,
                                   AttentionMode::Ozaki3);
    const uint64_t oz_strict_diff = trace_diff(baseline, ozaki3);
    const uint64_t oz_block_diff = trace_diff(block_fp32, ozaki3);
    const int oz_ulp = max_ulp(block_fp32.final, ozaki3.final);
    const double oz_cos_block = cosine(block_fp32.final, ozaki3.final);
    const double oz_cos_strict = cosine(baseline.final, ozaki3.final);
    // Ozaki-3 is same-contract FP32-acc, not 0-bit identical to strict.
    CHECK(oz_strict_diff > 0);
    CHECK(oz_cos_block >= 0.99997);
    CHECK(oz_cos_strict >= 0.99997);
    const auto base_layer = run_vision(g, w, x, tokens, n_h, n_w, 1, false,
                                       AttentionMode::Strict);
    const auto oz_layer = run_vision(g, w, x, tokens, n_h, n_w, 1, true,
                                     AttentionMode::Ozaki3);
    const double oz_layer_rel = rel_rms(oz_layer.final, base_layer.final);
    CHECK(oz_layer_rel <= 1e-5);
    std::printf("vision_exact: image parity %llu trace words (base DPP/V1b exact); "
                "Ozaki-3 vs block-FP32 diff=%llu max_ulp=%d cos=%.7f; "
                "vs strict diff=%llu cos=%.7f; single-layer rel_rms=%.2e\n",
                static_cast<unsigned long long>(trace_words(baseline)),
                static_cast<unsigned long long>(oz_block_diff), oz_ulp, oz_cos_block,
                static_cast<unsigned long long>(oz_strict_diff), oz_cos_strict,
                oz_layer_rel);
}

int main() {
    test_loader_layout_and_release();
    test_bf16_conversion();
    test_ozaki_residual();
    test_cancellation();
    test_dpp_zero_ulp();
    test_vision_image_parity();
    std::printf("vision_exact: all checks passed\n");
    return 0;
}
