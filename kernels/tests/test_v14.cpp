#include "bench_check.hpp"
#include "../hip/packed.hpp"
#include <random>

static void attention_rows() {
    constexpr unsigned m = 6, groups = 3, n = 35, k = 4096;
    vector<hm_bf16> x(m * groups * k), expected(x.size());
    vector<uint8_t> packed(x.size() / 512 * HM_WINDOW_BYTES);
    std::mt19937 rng(1151);
    for (auto &v : x) v = ref::bf((int(rng() % 4097) - 2048) / 1024.f);
    for (unsigned i = 0; i < x.size(); i += 512)
        ref::window(&x[i], &packed[i / 512 * HM_WINDOW_BYTES], &expected[i]);
    for (unsigned g = 0; g < groups; ++g) {
        vector<uint8_t> weights(n * k), scales(((n + 31) / 32) * (k / 32));
        for (auto &v : weights) v = (rng() % 127) | (rng() & 128);
        for (auto &s : scales) s = 117 + rng() % 5;
        vector<hm_bf16> group(m * k), direct(m * k);
        const auto *src = packed.data() + g * (k / 512) * HM_WINDOW_BYTES;
        for (unsigned r = 0; r < m; ++r) {
            std::copy_n(&expected[(r * groups + g) * k], k, &group[r * k]);
            for (unsigned i = 0; i < k; i += 8) {
                auto v = hm::attention_strip(src, r * groups * k + i);
                auto codes = hm::attention_codes<2>(src, r * groups * k + i);
                for (unsigned j = 0; j < 8; ++j) {
                    uint8_t u = codes.words[j / 4] >> (8 * (j % 4));
                    auto value = ref::bf(ref::e4(u) * codes.scale);
                    if (v[j] != value) fail("direct FP8 row changed BF16 input");
                    direct[r * k + i + j] = value;
                }
            }
        }
        if (direct != group) fail("packed attention changed BF16 input");
        Errors{}.exact(ref::project(direct, weights, scales, n, k, true),
                       ref::project(group, weights, scales, n, k, true));
    }
    // Cover signed zero, subnormals, rounding near underflow and invalid encodings.
    for (unsigned s = 0; s < 256; ++s) {
        std::fill_n(packed.data() + 512, 16, s);
        for (unsigned i = 0; i < 256; ++i) packed[i] = i;
        for (unsigned i = 0; i < 256; i += 8) {
            auto strip = hm::attention_strip(packed.data(), i);
            for (unsigned j = 0; j < 8; ++j) {
                float value = ref::e4(i + j) * ref::power(s);
                if (strip[j] != (std::isnan(value) ? 0x7fc0 : ref::bf(value)))
                    fail("packed attention scale or rounding mismatch");
            }
        }
    }
}

static void direct_codes() {
    // A deliberately unaligned record with all 256 byte patterns and all
    // exponent codes, including scales below the native quantizer floor.
    vector<uint8_t> bytes(HM_WINDOW_BYTES + 1);
    auto *src = bytes.data() + 1;
    for (unsigned s = 0; s < 256; ++s) {
        for (unsigned i = 0; i < 512; ++i) src[i] = i;
        std::fill_n(src + 512, 16, s);
        for (unsigned i = 0; i < 512; i += 16) {
            auto v = hm::attention_codes<4>(src, i);
            for (unsigned j = 0; j < 16; ++j) {
                float x = ref::e4(src[i + j]) * ref::power(s);
                uint8_t code = v.words[j / 4] >> (8 * (j % 4));
                if (!std::isfinite(x)) {
                    if ((code & 127) != 127) fail("nonfinite attention escaped validation");
                    continue;
                }
                float want = ref::expand(ref::bf(x));
                if (s < 105) want = ref::e4(ref::nearest(want * 0x1p22f, true)) * 0x1p-22f;
                if (hm::bits(ref::e4(code) * v.scale) != hm::bits(want))
                    fail("direct attention changed activation");
            }
        }
    }
}

static void arguments() {
    alignas(16) uint8_t src[HM_WINDOW_BYTES]{}, data[512]{};
    alignas(16) hm_bf16 y[32]{};
    unsigned error = 0;
    auto invalid = [&](const uint8_t *x, hm_bf16 *out, unsigned m, unsigned groups, unsigned n,
                       unsigned k) {
        auto status = hm_fp8_ue8m0_grouped_gemm_bf16_from_packed(
            {nullptr, &error}, x, {data, data}, out, m, groups, n, k);
        if (status != HM_INVALID_ARGUMENT || error) fail("invalid packed projection queued");
    };
    invalid(nullptr, y, 1, 1, 1, 512);
    invalid(src, nullptr, 1, 1, 1, 512);
    invalid(src, y, 0, 1, 1, 512);
    invalid(src, y, 1, 0, 1, 512);
    invalid(src, y, 1, 1, 0, 512);
    invalid(src, y, 1, 1, 1, 544);
    invalid(src, y, 1, 1, 1, 0);
    invalid(src, y, 65535 * 64, 65535, 1, 1u << 30);
    invalid(src, reinterpret_cast<hm_bf16 *>(src + 512), 1, 1, 1, 512);
}

int main() {
    direct_codes();
    arguments();
    attention_rows();
}
