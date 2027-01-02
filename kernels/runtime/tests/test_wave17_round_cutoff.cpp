// 73,728 B one-round/two-round cutoff capacity and parity oracle.
// Host-only; links the actual bf16_mode helper and transport reduce3/shard
// bounds. No device, NIC or service calls.
#include "runtime_internal.hpp"
#include "halomesh_transport.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace hmrt;

static int g_failures = 0;
static int g_checks = 0;
static void check(bool ok, const std::string &label) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
    } else {
        std::printf("PASS: %s\n", label.c_str());
    }
}

constexpr size_t kCandidateCutoff = 73728;
// Candidate rule matching runtime_internal.hpp:83-87 with the raised cutoff.
static uint32_t candidate_mode(uint32_t n, bool fp32) {
    if (size_t(n) * (fp32 ? 4u : 2u) >= kCandidateCutoff)
        return fp32 ? HM_RDMA_MODE_PREFILL_RS_BF16_AG : HM_RDMA_MODE_PREFILL_BF16_RS_AG;
    return fp32 ? HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16 : HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16;
}

static void capacity_tests() {
    // Exact byte boundary and shape capacity.
    check(kCandidateCutoff == 72u * 1024u, "candidate cutoff is 73,728 B");
    check(candidate_mode(36863, false) == HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 &&
              candidate_mode(36864, false) == HM_RDMA_MODE_PREFILL_BF16_RS_AG,
          "candidate BF16 capacity 36863/36864 elements = 73,726/73,728 B");
    check(candidate_mode(18431, true) == HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16 &&
              candidate_mode(18432, true) == HM_RDMA_MODE_PREFILL_RS_BF16_AG,
          "candidate FP32 capacity 18431/18432 elements = 73,724/73,728 B");
    check(size_t(7) * kHidden * 2 == 71680 && 71680 < kCandidateCutoff,
          "M=7 attention payload is 71,680 B and fits 73,728 B");
    check(size_t(8) * kHidden * 2 == 81920 && 81920 >= kCandidateCutoff,
          "M=8 attention payload is 81,920 B and exceeds 73,728 B");

    // The actual bf16_mode helper must implement the candidate cutoff. At the
    // current 65,536 B cutoff these checks are concrete failing examples.
    bool table_ok = true;
    bool band_ok = true;
    for (uint32_t m = 1; m <= 16; ++m) {
        const uint32_t elems = m * uint32_t(kHidden);
        const uint32_t want = candidate_mode(elems, false);
        const uint32_t got = bf16_mode(elems, false);
        if (got != want) {
            std::fprintf(stderr, "M=%u BF16 payload=%u B got_mode=%u want_mode=%u\n", m,
                         elems * 2, got, want);
            table_ok = false;
        }
        const uint32_t want32 = candidate_mode(elems, true);
        const uint32_t got32 = bf16_mode(elems, true);
        if (got32 != want32) {
            std::fprintf(stderr, "M=%u FP32 payload=%u B got_mode=%u want_mode=%u\n", m,
                         elems * 4, got32, want32);
            band_ok = false;
        }
    }
    for (uint32_t elems : {32768u, 32769u, 35840u, 36863u}) {
        if (bf16_mode(elems, false) != HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16) {
            std::fprintf(stderr, "BF16 elems=%u bytes=%u should be one-round\n", elems,
                         elems * 2);
            band_ok = false;
        }
    }
    for (uint32_t elems : {16384u, 16385u, 17920u, 18431u}) {
        if (bf16_mode(elems, true) != HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16) {
            std::fprintf(stderr, "FP32 elems=%u bytes=%u should be one-round\n", elems,
                         elems * 4);
            band_ok = false;
        }
    }
    check(table_ok, "bf16_mode M=1..16 BF16 matches 73,728 B cutoff capacity");
    check(band_ok, "bf16_mode 65,536..73,727 B band uses one-round under 73,728 B cutoff");
    // Exact edge of the candidate cutoff itself is two-round.
    check(candidate_mode(36864, false) == HM_RDMA_MODE_PREFILL_BF16_RS_AG,
          "73,728 B exactly selects two-round");
    // Current helper edge sanity: documents the actual 65,536 B implementation.
    check(bf16_mode(32767, false) == HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 &&
              bf16_mode(32768, false) == HM_RDMA_MODE_PREFILL_BF16_RS_AG,
          "current 65,536 B edge remains one-round/two-round fail-closed");
}

static std::vector<uint16_t> make_bf16(size_t n, uint32_t salt, int mode) {
    std::vector<uint16_t> v(n);
    std::mt19937_64 rng(0x51a7u + salt);
    for (size_t i = 0; i < n; ++i) {
        if (mode == 0) {
            v[i] = uint16_t(rng());
        } else if (mode == 1) {
            // Cancellation-heavy: alternating large and tiny values.
            uint16_t e = (i % 4 == 0) ? 0x4b00 : (i % 4 == 1 ? 0x4b00 : 0x3f80);
            v[i] = uint16_t(e | (rng() & 0x007f) | ((rng() & 1) << 15));
        } else if (mode == 2) {
            // BF16 specials: zeros, subnormals, inf and NaN payloads.
            const uint16_t sp[] = {0x0000, 0x8000, 0x0001, 0x007f, 0x7f80,
                                   0xff80, 0x7fc0, 0x7fff, 0xffff, 0x3f80};
            v[i] = sp[i % 10];
        } else {
            // Near-tie values for BF16 RNE after FP32 reduction.
            v[i] = uint16_t(0x3f80 + int(rng() % 3) - 1);
        }
    }
    return v;
}

static std::vector<float> make_f32(size_t n, uint32_t salt, int mode) {
    std::vector<float> v(n);
    std::mt19937_64 rng(0x7f31u + salt);
    for (size_t i = 0; i < n; ++i) {
        if (mode == 0) {
            uint32_t bits = uint32_t(rng());
            if ((bits & 0x7f800000u) == 0x7f800000u) bits &= 0x7f7fffffu;
            std::memcpy(&v[i], &bits, 4);
        } else if (mode == 1) {
            v[i] = (i % 3 == 0) ? 1.0e20f : (i % 3 == 1 ? -1.0e20f : float(i % 17) * 1e-7f);
        } else {
            // Exact BF16 midpoint patterns to exercise RNE.
            v[i] = float(int(rng() % 5) - 2) * 1.0e-30f + 1.0f;
        }
    }
    return v;
}

static bool bit_equal_u16(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 2) == 0;
}
static bool bit_equal_f32(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

static bool bf16_to_bf16_parity(size_t n) {
    auto a = make_bf16(n, uint32_t(n), 0);
    auto b = make_bf16(n, uint32_t(n) + 1, 0);
    auto c = make_bf16(n, uint32_t(n) + 2, 0);
    std::vector<uint16_t> one(n), two(n);
    hm_rdma_reduce3_bf16_to_bf16(a.data(), b.data(), c.data(), one.data(), n);
    uint64_t bounds[4];
    if (hm_rdma_shard_bounds(n * 2, bounds) != HM_TRANSPORT_OK) return false;
    for (uint32_t r = 0; r < 3; ++r) {
        if (bounds[r] % 2 || bounds[r + 1] % 2) return false;
        size_t off = size_t(bounds[r] / 2), len = size_t((bounds[r + 1] - bounds[r]) / 2);
        if (!len) return false;
        hm_rdma_reduce3_bf16_to_bf16(a.data() + off, b.data() + off, c.data() + off,
                                     two.data() + off, len);
    }
    return bit_equal_u16(one, two);
}

static bool f32_to_bf16_parity(size_t n) {
    auto a = make_f32(n, uint32_t(n), 0);
    auto b = make_f32(n, uint32_t(n) + 3, 0);
    auto c = make_f32(n, uint32_t(n) + 5, 0);
    std::vector<uint16_t> one(n), two(n);
    hm_rdma_reduce3_to_bf16(a.data(), b.data(), c.data(), one.data(), n);
    uint64_t bounds[4];
    if (hm_rdma_shard_bounds(n * 4, bounds) != HM_TRANSPORT_OK) return false;
    for (uint32_t r = 0; r < 3; ++r) {
        if (bounds[r] % 4 || bounds[r + 1] % 4) return false;
        size_t off = size_t(bounds[r] / 4), len = size_t((bounds[r + 1] - bounds[r]) / 4);
        if (!len) return false;
        hm_rdma_reduce3_to_bf16(a.data() + off, b.data() + off, c.data() + off,
                                two.data() + off, len);
    }
    return bit_equal_u16(one, two);
}

static bool f32_to_f32_parity(size_t n) {
    auto a = make_f32(n, uint32_t(n) + 7, 1);
    auto b = make_f32(n, uint32_t(n) + 11, 1);
    auto c = make_f32(n, uint32_t(n) + 13, 1);
    std::vector<float> one(n), two(n);
    hm_rdma_reduce3_fp32(a.data(), b.data(), c.data(), one.data(), n);
    uint64_t bounds[4];
    if (hm_rdma_shard_bounds(n * 4, bounds) != HM_TRANSPORT_OK) return false;
    for (uint32_t r = 0; r < 3; ++r) {
        if (bounds[r] % 4 || bounds[r + 1] % 4) return false;
        size_t off = size_t(bounds[r] / 4), len = size_t((bounds[r + 1] - bounds[r]) / 4);
        if (!len) return false;
        hm_rdma_reduce3_fp32(a.data() + off, b.data() + off, c.data() + off,
                             two.data() + off, len);
    }
    return bit_equal_f32(one, two);
}

static bool special_parity(size_t n, uint32_t salt) {
    // NaN payload priority and cancellation must survive sharding unchanged.
    auto a = make_bf16(n, salt, 2);
    auto b = make_bf16(n, salt + 1, 1);
    auto c = make_bf16(n, salt + 2, 3);
    std::vector<uint16_t> one(n), two(n);
    hm_rdma_reduce3_bf16_to_bf16(a.data(), b.data(), c.data(), one.data(), n);
    uint64_t bounds[4];
    if (hm_rdma_shard_bounds(n * 2, bounds) != HM_TRANSPORT_OK) return false;
    for (uint32_t r = 0; r < 3; ++r) {
        size_t off = size_t(bounds[r] / 2), len = size_t((bounds[r + 1] - bounds[r]) / 2);
        if (!len) return false;
        hm_rdma_reduce3_bf16_to_bf16(a.data() + off, b.data() + off, c.data() + off,
                                     two.data() + off, len);
    }
    std::vector<uint16_t> direct(n);
    for (size_t i = 0; i < n; ++i) {
        float s = hm_rdma_bf16_to_f32(a[i]);
        s = std::isnan(s) ? s + s : s + hm_rdma_bf16_to_f32(b[i]);
        s = std::isnan(s) ? s + s : s + hm_rdma_bf16_to_f32(c[i]);
        direct[i] = hm_rdma_f32_to_bf16_rne(s);
    }
    return bit_equal_u16(one, two) && bit_equal_u16(one, direct);
}

static void parity_tests() {
    bool bf_ok = true, f32b_ok = true, f32_ok = true, special_ok = true;
    for (size_t n : {size_t(96), size_t(128), size_t(1024), size_t(32767),
                     size_t(32768), size_t(35840), size_t(36863), size_t(36864),
                     size_t(40000), size_t(65536)}) {
        if (!bf16_to_bf16_parity(n)) {
            std::fprintf(stderr, "BF16->BF16 one-round/two-round parity diff n=%zu wire=%zu\n",
                         n, n * 2);
            bf_ok = false;
        }
        if (!f32_to_f32_parity(n)) {
            std::fprintf(stderr, "FP32->FP32 two-round parity diff n=%zu bytes=%zu\n", n, n * 4);
            f32_ok = false;
        }
    }
    for (size_t n : {size_t(48), size_t(64), size_t(512), size_t(16384), size_t(17920),
                     size_t(18431), size_t(18432), size_t(20000)}) {
        if (!f32_to_bf16_parity(n)) {
            std::fprintf(stderr, "FP32->BF16 two-round parity diff n=%zu bytes=%zu\n", n, n * 4);
            f32b_ok = false;
        }
        if (!f32_to_f32_parity(n)) f32_ok = false;
    }
    for (size_t n : {size_t(96), size_t(1024), size_t(35840), size_t(36864), size_t(40000)}) {
        if (!special_parity(n, uint32_t(n))) {
            std::fprintf(stderr, "special/cancellation parity diff n=%zu\n", n);
            special_ok = false;
        }
    }
    check(bf_ok, "1-round ONE_ROUND_BF16_TO_BF16 vs 2-round PREFILL_BF16_RS_AG parity (0-bit)");
    check(f32b_ok, "1-round ONE_ROUND_FP32_TO_BF16 vs 2-round PREFILL_RS_BF16_AG parity (0-bit)");
    check(f32_ok, "1-round ONE_ROUND_FP32 vs 2-round TWO_ROUND_FP32 parity (0-bit)");
    check(special_ok, "special BF16/NaN/cancellation shard-boundary parity (0-bit)");
    // Shard bounds at the candidate boundaries: all 3 chunks nonempty and 64B aligned.
    for (uint64_t wire : {uint64_t(192), uint64_t(71680), uint64_t(73728)}) {
        uint64_t b[4]{};
        bool ok = hm_rdma_shard_bounds(wire, b) == HM_TRANSPORT_OK && b[0] == 0 &&
                  b[3] == wire && b[1] > b[0] && b[2] > b[1] && b[3] > b[2];
        for (int r = 0; r < 3; ++r) ok = ok && (b[r] % 64 == 0 || b[r] == wire);
        check(ok, "shard bounds valid and nonempty at wire=" + std::to_string(wire));
    }
}

int main() {
    capacity_tests();
    parity_tests();
    std::printf("SUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    std::puts(g_failures ? "{\"correct\": false}" : "{\"correct\": true}");
    return g_failures ? 1 : 0;
}
