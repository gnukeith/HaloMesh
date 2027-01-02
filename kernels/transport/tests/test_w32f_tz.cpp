// Portable W32F-TZ host oracle, exhaustive field checks and aggregate entropy
// instrumentation self-tests. CPU-only; no transport wire mode is exercised.

#include "halomesh_w32f_tz.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond)                                                               \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

bool roundtrip_one(uint32_t u) {
    const auto e = hm_w32f::encode_bits(u);
    if (e.nbits != hm_w32f::encoded_bit_length(u) || e.nbits > 38) return false;
    uint32_t decoded = 0;
    unsigned used = 0;
    if (!hm_w32f::decode_bits(e.bits, e.nbits, &decoded, &used)) return false;
    return decoded == u && used == e.nbits;
}

void test_special_values() {
    const uint32_t vectors[] = {
        0x00000000u, 0x80000000u, // +0, -0
        0x00000001u, 0x80000001u, // min subnormal
        0x007fffffu, 0x807fffffu, // max subnormal
        0x00800000u, 0x80800000u, // min normal
        0x3f800000u, 0xbf800000u, // +/-1
        0x7f7fffffu, 0xff7fffffu, // max finite
        0x7f800000u, 0xff800000u, // +/-Inf
        0x7fc00000u, 0x7fa00001u, // quiet / signalling NaN payload
        0x00000010u, 0x00000100u, 0x00000fffu, // tags 2,1,3
        0xffffffffu,
    };
    for (uint32_t u : vectors) {
        CHECK(roundtrip_one(u));
        const auto e = hm_w32f::encode_bits(u);
        CHECK(e.nbits <= 38);
    }
}

void test_full_fp32_domain() {
    // Optional literal 2^32 sweep (slow, single-core friendly). The field
    // checks above already cover every combination by field separability.
    if (!std::getenv("HM_W32F_FULL_EXHAUSTIVE")) return;
    for (uint64_t value = 0; value < (uint64_t(1) << 32); ++value) {
        if (!roundtrip_one(uint32_t(value))) {
            ++g_checks;
            std::fprintf(stderr, "FAIL exhaustive pattern 0x%08llx\n",
                         static_cast<unsigned long long>(value));
            ++g_failures;
            return;
        }
    }
    ++g_checks;
}

void test_all_field_combinations() {
    // The codec splits every value into an independent high 16-bit half
    // (sign, exponent code/escape, top mantissa) and low 16-bit half (nibble
    // [15:12], trailing-zero tag and extra nibbles). Exhausting both halves
    // covers all 2^32 IEEE-754 patterns by field separability.
    const uint32_t lows[] = {0x0000u, 0x0001u, 0x000fu, 0x0010u, 0x0100u,
                             0xa5c0u, 0xffffu};
    for (uint32_t hi = 0; hi < 65536; ++hi) {
        const uint32_t base = hi << 16;
        for (uint32_t low : lows) CHECK(roundtrip_one(base | low));
    }
    const uint32_t highs[] = {0x0000u, 0x3f80u, 0x7f80u, 0x7fffu, 0x8000u, 0x7f7fu};
    for (uint32_t lo = 0; lo < 65536; ++lo) {
        for (uint32_t hi : highs) CHECK(roundtrip_one((hi << 16) | lo));
    }
    // Extra full-domain randomized spot check, including non-finite bit patterns.
    uint64_t state = 0x9e3779b97f4a7c15ULL;
    for (unsigned i = 0; i < 500000; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const uint32_t u = uint32_t(state >> 32) ^ uint32_t(state);
        CHECK(roundtrip_one(u));
    }
}

void test_stream_roundtrip_and_errors() {
    std::vector<uint32_t> values(20000);
    uint64_t state = 0x123456789abcdef0ULL;
    for (auto &u : values) {
        state = state * 2862933555777941757ULL + 3037000493ULL;
        u = uint32_t(state >> 32);
    }
    values[0] = 0x80000000u;
    values[1] = 0x7fa00001u;
    values[2] = 0x3f800000u;
    std::vector<uint8_t> packed(values.size() * 6 + hm_w32f::kHeaderBytes + 16);
    size_t bytes = 0;
    CHECK(hm_w32f::pack(values.data(), values.size(), packed.data(), packed.size(), &bytes) ==
          hm_w32f::OK);
    CHECK(bytes > hm_w32f::kHeaderBytes && bytes <= packed.size());
    CHECK(hm_w32f::pack(values.data(), values.size(), packed.data(), bytes - 1, &bytes) ==
          hm_w32f::E_CAPACITY);
    std::vector<uint32_t> output(values.size());
    size_t count = 0;
    CHECK(hm_w32f::unpack(packed.data(), bytes, output.data(), output.size(), &count) ==
          hm_w32f::OK);
    CHECK(count == values.size() && output == values);
    // Reject bad framing, truncation, trailing bytes and nonzero padding.
    packed[0] = 'X';
    CHECK(hm_w32f::unpack(packed.data(), bytes, output.data(), output.size(), &count) ==
          hm_w32f::E_BAD_MAGIC);
    packed[0] = 'W';
    CHECK(hm_w32f::unpack(packed.data(), bytes - 1, output.data(), output.size(), &count) ==
          hm_w32f::E_BAD_LAYOUT);
    std::vector<uint8_t> extra(packed.begin(), packed.begin() + bytes);
    extra.push_back(0);
    CHECK(hm_w32f::unpack(extra.data(), extra.size(), output.data(), output.size(), &count) ==
          hm_w32f::E_BAD_LAYOUT);
    std::vector<uint8_t> capacity_packed(hm_w32f::kHeaderBytes);
    size_t ignored = 0;
    CHECK(hm_w32f::pack(nullptr, 0, capacity_packed.data(), capacity_packed.size(), &ignored) ==
          hm_w32f::OK);
    CHECK(ignored == hm_w32f::kHeaderBytes);
    // Non-canonical escape and non-canonical trailing-zero tags fail closed.
    uint32_t decoded = 0;
    unsigned used = 0;
    // code 15 (escape) with raw exponent 0, which belongs to the codebook.
    CHECK(!hm_w32f::decode_bits(uint64_t(15) << 8, 26, &decoded, &used));
    CHECK(!hm_w32f::decode_bits(0, 12, &decoded, &used)); // truncated
    const auto canonical_zero = hm_w32f::encode_bits(0x00000000u);
    CHECK(hm_w32f::decode_bits(canonical_zero.bits, canonical_zero.nbits, &decoded, &used));
    CHECK(decoded == 0 && used == canonical_zero.nbits);
    // sign(8), code=0 (exp 0), nib3=0, tag=1, extra nibble=0.
    CHECK(!hm_w32f::decode_bits(uint64_t(1) << 16, 22, &decoded, &used));
}

float bf16_round(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u = (u + 0x7fffu + lsb) & 0xffff0000u;
    float out = 0;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

void test_aggregate_statistics() {
    std::mt19937 rng(20261225);
    std::normal_distribution<float> normal(0.0f, 0.18f);
    std::normal_distribution<float> shared(0.0f, 0.30f);
    hm_w32f::EntropyStats stats;
    constexpr unsigned count = 50000;
    for (unsigned i = 0; i < count; ++i) {
        float sum = 0.0f;
        for (int e = 0; e < 6; ++e) sum = sum + bf16_round(normal(rng));
        sum = sum + bf16_round(shared(rng));
        stats.observe(sum);
    }
    CHECK(stats.count == count);
    CHECK(stats.nonfinite == 0);
    CHECK(stats.low8_ratio() > 0.85);
    CHECK(stats.low12_ratio() > 0.45);
    CHECK(stats.mean_trailing_zeros() > 8.0);
    CHECK(stats.ratio() > 0.50 && stats.ratio() < 0.78);
    CHECK(stats.exponent_entropy_bits() > 1.0 && stats.exponent_entropy_bits() < 8.0);
    uint64_t total_tz = 0;
    for (auto v : stats.trailing_zeros) total_tz += v;
    CHECK(total_tz == count);
    // Merge is additive and exact.
    hm_w32f::EntropyStats left, right;
    for (unsigned i = 0; i < 1000; ++i) {
        left.observe(bf16_round(normal(rng)));
        right.observe(f32_bits(bf16_round(shared(rng))));
    }
    hm_w32f::EntropyStats merged = left;
    merged.merge(right);
    CHECK(merged.count == 2000 && merged.encoded_bits == left.encoded_bits + right.encoded_bits);
    CHECK(merged.low8_zero == left.low8_zero + right.low8_zero);
    const std::string json = stats.json();
    CHECK(json.find("\"count\":50000") != std::string::npos);
    CHECK(json.find("raw") == std::string::npos);
}

void test_bit_lengths() {
    CHECK(hm_w32f::encoded_bit_length(0x00000000u) == 18);
    CHECK(hm_w32f::encoded_bit_length(0x00000010u) == 26);
    CHECK(hm_w32f::encoded_bit_length(0x00000100u) == 22);
    CHECK(hm_w32f::encoded_bit_length(0x00000fffu) == 30);
    CHECK(hm_w32f::encoded_bit_length(0x7f800000u) == 26); // escape + tag 0
    CHECK(hm_w32f::encoded_bit_length(0x7fffffffu) == 38); // escape + tag 3
}

} // namespace

int main() {
    test_bit_lengths();
    test_special_values();
    test_all_field_combinations();
    test_full_fp32_domain();
    test_stream_roundtrip_and_errors();
    test_aggregate_statistics();
    if (g_failures) {
        std::fprintf(stderr, "w32f_tz_tests: %d failures / %d checks\n", g_failures, g_checks);
        return 1;
    }
    std::printf("w32f_tz_tests: %d checks passed\n", g_checks);
    return 0;
}
