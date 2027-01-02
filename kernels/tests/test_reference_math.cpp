#include "reference.hpp"
#include "../hip/formats.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);                        \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

static void formats() {
    const float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (int i = 0; i < 16; ++i) {
        float x = hm::fp4(i);
        CHECK(x == (i < 8 ? mag[i] : -mag[i - 8]));
        CHECK(std::signbit(x) == (i >= 8));
        CHECK(hm::encode4(x) == i);
    }
    for (unsigned byte = 0; byte < 256; ++byte) {
        unsigned pair = hm::fp4_pair(byte);
        unsigned word = byte * 0x01010101u ^ 0x7531feca;
        auto decoded = hm::decode8(word);
        for (int i = 0; i < 4; i++) CHECK(decoded.v[i] == hm::fp4_pair(word >> (i * 8)));
        for (int j = 0; j < 2; j++) {
            auto value = std::bit_cast<_Float16>(uint16_t(pair >> (16 * j)));
            CHECK(hm::bits(float(value)) == hm::bits(ref::e2(byte >> (4 * j))));
        }
    }
    for (int i = 0; i < 256; ++i) {
        int e = i >> 3 & 15, m = i & 7;
        float x = hm::fp8(i);
        if ((i & 127) == 127)
            CHECK(std::isnan(x));
        else {
            CHECK(std::fabs(x) == std::ldexp(float(e ? 8 + m : m), e ? e - 10 : -9));
            CHECK(std::signbit(x) == (i >= 128));
            CHECK(hm::encode8(x) == i);
        }
        if (i == 255)
            CHECK(std::isnan(hm::scale(i)));
        else
            CHECK(hm::scale(i) == std::ldexp(1.0f, i - 127));
    }
    for (int i = 0; i < 126; ++i) {
        float mid = (hm::fp8(i) + hm::fp8(i + 1)) * .5f;
        CHECK(hm::encode8(mid) == i + (i & 1));
        CHECK(hm::encode8(-mid) == 128 + i + (i & 1));
        for (float a : {std::nextafter(mid, 0.f), mid, std::nextafter(mid, 448.f)})
            for (float v : {a, -a})
                CHECK(hm::round_e4m3(v) == ref::bf(ref::e4(ref::nearest(v, true))));
    }
    for (int i = 0; i < 7; ++i)
        CHECK(hm::encode4((mag[i] + mag[i + 1]) * .5f) == i + (i & 1));
    for (unsigned i = 0; i < 65536; i++) {
        auto four = hm::fp4_bf16(i);
        unsigned packed = (i << 16) | (i ^ 65535);
        auto first = hm::fp4_bf16(packed), second = hm::fp4_bf16<true>(packed);
        CHECK(second.lo == four.lo && second.hi == four.hi);
        for (int j = 0; j < 4; j++) {
            unsigned pair = j < 2 ? four.lo : four.hi;
            CHECK(uint16_t(pair >> (16 * (j % 2))) == ref::bf(ref::e2(i >> (4 * j))));
            unsigned low = j < 2 ? first.lo : first.hi;
            CHECK(uint16_t(low >> (16 * (j % 2))) == ref::bf(ref::e2(packed >> (4 * j))));
        }
        unsigned bf = hm::fp8_bf16_pair(i);
        unsigned halves = hm::fp8_pair(i);
        for (int j = 0; j < 2; j++) {
            unsigned code = (i >> (8 * j)) & 255;
            if ((code & 127) != 127) {
                CHECK(uint16_t(bf >> (16 * j)) == ref::bf(ref::e4(code)));
                auto v = std::bit_cast<_Float16>(uint16_t(halves >> (16 * j)));
                CHECK(hm::bits(float(v)) == hm::bits(ref::e4(code)));
            }
        }
        float x = ref::expand(i);
        if (!std::isfinite(x)) continue;
        float peak = std::max(std::abs(x), 1.e-4f);
        float scale = hm::activation_scale(peak);
        CHECK(scale == ref::power(ref::exponent(peak / 448.f)));
        CHECK(hm::inverse_activation_scale(scale) == 1.f / scale);
        CHECK(hm::encode4(x) == ref::nearest(x, false));
        CHECK(hm::encode8(x) == ref::nearest(x, true));
        CHECK(hm::bf16(x) == i);
        if (std::abs(x) <= 448.f)
            CHECK(hm::round_e4m3(x) == ref::bf(ref::e4(ref::nearest(x, true))));
        if (x >= 0x1p-126f && x <= 0x1p127f) CHECK(hm::ceil_scale(x) == ref::exponent(x));
    }
    CHECK(hm::bf16(1.00390625f) == 0x3f80);
    CHECK(hm::bf16(1.01171875f) == 0x3f82);
}

static void projections() {
    CHECK(hm::swiglu(20, 30) == ref::swiglu(10, 10));
    CHECK(hm::swiglu(20, -30) == ref::swiglu(10, -10));
    CHECK(hm::swiglu(-20, 12) == ref::swiglu(-20, 10));
    // Six verify rows, ragged output tile, three K groups.
    constexpr int m = 6, n = 35, k = 96;
    std::vector<hm_bf16> x(m * k, ref::bf(1));
    x[0] = ref::bf(1.0625f); // E4M3 tie rounds down to one
    std::vector<uint8_t> data(n * k, 0x21), scales(n * 3, 127);
    scales[1] = 128;
    auto y = ref::project(x, data, scales, n, k, false);
    CHECK(y.size() == m * n);
    CHECK(y.front() == 96 && y.back() == 72);
    std::fill(data.begin(), data.end(), 0x38);
    y = ref::project(x, data, scales, n, k, true);
    CHECK(y[31] == 128 && y[32] == 96 && y.back() == 96);
    for (int width : {768, 5120}) {
        auto values = std::vector<hm_bf16>(width, ref::bf(1));
        auto packed = std::vector<uint8_t>(width / 2, 0x32);
        auto factors = std::vector<uint8_t>(width / 32, 127);
        CHECK(ref::project(values, packed, factors, 1, width, false)[0] == 1.25f * width);
    }
    CHECK(hm::reduce3(0x1p27f, -0x1p27f, 3) == 3);
    CHECK(hm::reduce3(3, 0x1p27f, -0x1p27f) == 0);
    std::vector<hm_bf16> w(3, ref::bf(2));
    auto z = ref::rms({0, 0, 0, ref::bf(1.e-10f), ref::bf(1.e-10f), ref::bf(1.e-10f)}, w, 1.e-20f);
    CHECK(z[0] == 0 && z[5] == ref::bf(std::sqrt(2.f)));
}

static void mixing() {
    float mix[24]{}, base[24]{}, s[] = {2, 1, .5f}, out[24];
    for (int i = 8; i < 24; ++i)
        mix[i] = float((i * i) % 7);
    ref::sinkhorn(mix, s, base, out);
    for (int i = 0; i < 4; ++i) {
        CHECK(out[i] == .5f + 1.e-6f && out[4 + i] == 1);
        float row = 0, col = 0;
        for (int j = 0; j < 4; ++j) {
            row += out[8 + 4 * i + j];
            col += out[8 + 4 * j + i];
        }
        CHECK(std::fabs(row - 1) < 3.e-6f && std::fabs(col - 1) < 3.e-6f);
    }
    for (int i = -400; i <= 400; i++) {
        float x = i * .25f;
        float target = x > 20 ? x : std::log1p(std::exp(x));
        CHECK(std::abs(hm::softplus(x) - target) <= 3.e-7f * target + 0x1p-148f);
    }
    float logits[] = {0, 0, 0, 0, 0, 0, -2, -100}, bias[] = {0, 0, 0, 0, 0, 0, 5, 0};
    uint32_t ids[6];
    float weight[6];
    ref::route(logits, bias, 8, ids, weight);
    CHECK(ids[0] == 6 && ids[1] == 0 && ids[5] == 4);
    CHECK(std::fabs(weight[0] / weight[1] - std::sqrt(std::log1p(std::exp(-2.f)) / std::log(2.f))) <
          1.e-6f);
    CHECK(std::fabs(std::accumulate(weight, weight + 6, 0.f) - 1.5f) < 1.e-6f);
    std::fill_n(logits, 8, -200.f);
    ref::route(logits, bias, 8, ids, weight);
    CHECK(weight[0] == 0 && weight[5] == 0);
}

static void cache() {
    CHECK(5 * HM_KV_BYTES == 2 * 890);
    CHECK(HM_WINDOW_BYTES == 528);
    hm_bf16 x[512]{}, idx[128]{}, decoded[512]{}, key[128]{};
    uint8_t packed[HM_WINDOW_BYTES]{};
    x[0] = ref::bf(6);
    x[1] = ref::bf(-.5f);
    idx[0] = ref::bf(-3);
    ref::kv(x, idx, packed, decoded, key);
    CHECK(packed[0] == 0x97 && packed[256] == 0x38 && packed[257] == 1);
    CHECK(packed[288] == 15 && packed[352] == 126 && packed[353] == 1);
    CHECK(std::equal(x, x + 512, decoded) && std::equal(idx, idx + 128, key));
    x[511] = ref::bf(-448);
    ref::window(x, packed, decoded);
    CHECK(packed[511] == 0xfe && packed[527] == 127 && packed[513] == 105);
    CHECK(std::equal(x, x + 512, decoded));
}

int main() {
    formats();
    projections();
    mixing();
    cache();
}
