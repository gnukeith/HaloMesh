// Host parity / spec / edge-case test for relu2_w2_v2 (no GPU, no hipcc).
//
// Compile (GCC / Clang / Clang UBSan / Clang ASan+UBSan):
//   g++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Wshadow -Werror
//     -ffp-contract=off -fno-fast-math -mfma -I. test_relu2_w2_v2_host.cpp
//     -o test_gcc
//   clang++ -O2 ... (same flags) -o test_clang
//   clang++ ... -fsanitize=undefined -fno-sanitize-recover=all -o test_ubsan
//   clang++ ... -g -fsanitize=address,undefined -fno-sanitize-recover=all -o test_san
//
// Run pinned to CPU 11 with a 512 MiB virtual-memory cap for non-ASan builds:
//   nice -n 19 ionice -c 3 taskset -c 11 bash -c 'ulimit -v 524288; ./test_gcc'
// ASan reserves a ~15 TiB shadow mapping, so it cannot run under ulimit -v;
// run it with the same CPU/priority pin and report peak RSS instead.

#include "relu2_w2_v2_spec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace relu2w2;

namespace {

uint64_t sm64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0u) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

uint32_t bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 0xFFFFFFFFu;
    uint32_t d = 0u;
    for (size_t i = 0; i < a.size(); ++i)
        if (f32_to_bits(a[i]) != f32_to_bits(b[i])) ++d;
    return d;
}

void set_dense_nibble(uint8_t* nibbles, uint32_t N, uint32_t G, uint32_t n, uint32_t g,
                      uint32_t j, uint8_t q) {
    uint8_t* blk = nibbles + (size_t(n) * G + g) * 16u;
    const uint32_t byte = dense_nibble_byte_index(j);
    const uint32_t shift = dense_nibble_shift(j);
    (void)N;
    blk[byte] = uint8_t((blk[byte] & ~(0x0Fu << shift)) | ((q & 0x0Fu) << shift));
}

void make_normal_expert(uint64_t seed, uint32_t N, uint32_t K, std::vector<uint8_t>& scales,
                        std::vector<uint8_t>& nibbles) {
    const uint32_t G = K / kMxfp4Block;
    scales.resize(size_t(N) * G);
    nibbles.resize(size_t(N) * G * 16u);
    for (size_t i = 0; i < scales.size(); ++i) {
        const uint64_t r = sm64(seed ^ (uint64_t(i) * 0x9E3779B97F4A7C15ull));
        scales[i] = uint8_t(120u + (r % 6u));
    }
    for (size_t b = 0; b < size_t(N) * G; ++b) {
        const uint64_t r = sm64(seed + b);
        for (uint32_t q = 0u; q < 16u; ++q)
            nibbles[b * 16u + q] = uint8_t(sm64(r + q) & 0xFFu);
    }
}

void make_mid(std::vector<float>& mid, uint32_t rows, uint32_t K, double s, uint64_t seed) {
    mid.assign(size_t(rows) * K, 0.0f);
    uint32_t active = K;
    if (s >= 1.0) {
        active = 0u;
    } else if (s > 0.0) {
        const long long zeros = static_cast<long long>(s * double(K) + 0.5);
        active = (zeros >= static_cast<long long>(K))
                     ? 0u
                     : uint32_t(static_cast<long long>(K) - zeros);
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint64_t h0 = sm64(seed ^ (uint64_t(r) * 0x9E3779B97F4A7C15ull));
        uint32_t mult = uint32_t(h0 & 0x7FFFFFFFu) | 1u;
        while (gcd_u32(mult, K) != 1u) mult += 2u;
        const uint32_t off = uint32_t(sm64(h0 + 7u) % uint64_t(K));
        for (uint32_t k = 0u; k < K; ++k) {
            const uint32_t pos = uint32_t((uint64_t(k) * mult + off) % uint64_t(K));
            if (pos < active) {
                const uint64_t hv = sm64(seed + (uint64_t(r) << 32) + k);
                mid[size_t(r) * K + k] = 0.0625f + float((hv >> 33) & 63ull) * 0.03125f;
            }
        }
    }
}

bool make_route_ids(uint32_t M, uint32_t top_k, uint32_t U_expected,
                    std::vector<int32_t>& ids) {
    ids.clear();
    if (M == 1u && top_k == 10u && U_expected == 10u) {
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(sl));
        return true;
    }
    if (M == 4u && top_k == 10u && U_expected == 36u) {
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(sl));
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(10u + sl));
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(20u + sl));
        for (uint32_t sl = 0u; sl < 6u; ++sl) ids.push_back(int32_t(30u + sl));
        for (uint32_t sl = 0u; sl < 4u; ++sl) ids.push_back(int32_t(sl));
        return true;
    }
    return false;
}

struct EvalResult {
    uint32_t diff_ref_v2d = 0u;
    uint32_t diff_ref_v2g = 0u;
    uint32_t diff_v2d_v2g = 0u;
    uint32_t err_ref = 0u;
    uint32_t err_v2d = 0u;
    uint32_t err_v2g = 0u;
    std::vector<float> out_ref;
    std::vector<float> out_v2d;
    std::vector<float> out_v2g;
    std::vector<uint8_t> v2_nibbles;
    std::vector<uint8_t> v2_scales;
    std::vector<uint32_t> force;
};

EvalResult evaluate_entry_point(const float* mid, const uint8_t* scales,
                                const uint8_t* nibbles, const CompactRouteEntry& e,
                                uint32_t M, uint32_t top_k, uint32_t N, uint32_t K,
                                uint32_t num_experts, const HostWeightTable& wt) {
    EvalResult r;
    const uint32_t G = K / kMxfp4Block;
    r.v2_nibbles.assign(v2_nibble_bytes(N, K), 0u);
    r.v2_scales.assign(v2_scale_bytes(N, K), 0u);
    r.force.assign(G, 0u);
    pack_w2_v2_layout(scales, nibbles, N, K, r.v2_nibbles.data(), r.v2_scales.data(),
                      r.force.data());
    const size_t out_n = size_t(M) * size_t(top_k) * size_t(N);
    const float sentinel = bits_to_f32(0x7FC0BEEFu);
    r.out_ref.assign(out_n, sentinel);
    r.out_v2d.assign(out_n, sentinel);
    r.out_v2g.assign(out_n, sentinel);
    r.err_ref = run_w2_canonical_dense_entry_host(
        mid, scales, nibbles, e, M, N, K, top_k, num_experts, wt, r.out_ref.data());
    r.err_v2d = run_w2_v2_dense_entry_host(mid, r.v2_nibbles.data(), r.v2_scales.data(),
                                           e, M, N, K, top_k, num_experts, wt,
                                           r.out_v2d.data());
    r.err_v2g = run_w2_v2_gated_entry_host(
        mid, r.v2_nibbles.data(), r.v2_scales.data(), r.force.data(), e, M, N, K, top_k,
        num_experts, wt, r.out_v2g.data());
    r.diff_ref_v2d = bit_diffs(r.out_ref, r.out_v2d);
    r.diff_ref_v2g = bit_diffs(r.out_ref, r.out_v2g);
    r.diff_v2d_v2g = bit_diffs(r.out_v2d, r.out_v2g);
    return r;
}

struct TestState {
    uint64_t checks = 0u;
    uint64_t failures = 0u;
    void check(bool cond, const char* what, const char* file, int line) {
        ++checks;
        if (!cond) {
            ++failures;
            std::printf("FAIL %s:%d %s\n", file, line, what);
        }
    }
};

#define CHECK(st, cond) (st).check((cond), #cond, __FILE__, __LINE__)

bool bits_all_equal(const std::vector<float>& v, uint32_t expect_bits) {
    for (float x : v)
        if (f32_to_bits(x) != expect_bits) return false;
    return true;
}


// ---------------------------------------------------------------------------
// Test sections
// ---------------------------------------------------------------------------
void test_layout_and_pack(TestState& st) {
    CHECK(st, v2_nibble_bytes(1536u, 2400u) == 1843200u);
    CHECK(st, v2_scale_bytes(1536u, 2400u) == 115200u);
    CHECK(st, v2_total_bytes(1536u, 2400u) == 1958400u);
    CHECK(st, dense_w2_bytes(1536u, 2400u) == 1958400u);
    CHECK(st, v2_total_bytes(1536u, 2368u) == 1932288u);
    CHECK(st, v2_total_bytes(32u, 64u) == 32u * 64u / 2u + 32u * 2u);
    CHECK(st, static_cast<uint64_t>(v2_total_bytes(8192u, 8192u)) ==
                  uint64_t(8192u) * 8192u / 2u + uint64_t(8192u) * 256u);

    // Exhaustive pack / unpack equivalence on a small geometry with special scales
    // and non-finite weights to exercise force_masks.
    const uint32_t N = 32u, K = 96u, G = 3u;
    std::vector<uint8_t> scales(size_t(N) * G);
    std::vector<uint8_t> nibbles(size_t(N) * G * 16u);
    for (size_t i = 0; i < scales.size(); ++i)
        scales[i] = uint8_t((i * 37u + 11u) & 0xFFu);
    for (size_t b = 0; b < size_t(N) * G; ++b) {
        const uint64_t r = sm64(0x1234u + b);
        for (uint32_t q = 0u; q < 16u; ++q)
            nibbles[b * 16u + q] = uint8_t(sm64(r + q) & 0xFFu);
    }
    scales[0] = 0xFFu;  // force group 0 bits
    scales[size_t(1u) * G + 1u] = 0xFEu;
    set_dense_nibble(nibbles.data(), N, G, 0u, 0u, 5u, 7u);
    set_dense_nibble(nibbles.data(), N, G, 1u, 1u, 0u, 7u);
    std::vector<uint8_t> v2n(v2_nibble_bytes(N, K));
    std::vector<uint8_t> v2s(v2_scale_bytes(N, K));
    std::vector<uint32_t> force(G);
    pack_w2_v2_layout(scales.data(), nibbles.data(), N, K, v2n.data(), v2s.data(),
                      force.data());
    CHECK(st, v2n.size() == size_t(K) * (N / 2u));
    CHECK(st, v2s.size() == size_t(G) * N);
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < G; ++g) {
            CHECK(st, v2_scale_at(v2s.data(), N, g, n) == scales[size_t(n) * G + g]);
            const uint8_t* blk = nibbles.data() + (size_t(n) * G + g) * 16u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint32_t k = (g << 5) + j;
                CHECK(st, v2_nibble_at(v2n.data(), N, k, n) ==
                              dense_block_nibble(blk, j));
            }
        }
    }
    std::vector<uint32_t> force_exp(G, 0u);
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < G; ++g) {
            const uint8_t sc = scales[size_t(n) * G + g];
            const uint8_t* blk = nibbles.data() + (size_t(n) * G + g) * 16u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                if (!is_finite_f32(weight_from_panel(dense_block_nibble(blk, j), sc)))
                    force_exp[g] |= (1u << j);
            }
        }
    }
    for (uint32_t g = 0u; g < G; ++g) CHECK(st, force[g] == force_exp[g]);
    CHECK(st, force[0] != 0u);
    CHECK(st, (force[1] & 1u) != 0u);

    // Full Flash rank0 geometry byte count + finite weights force mask zero.
    const uint32_t NF = kFlashExpertLatent, KF = kFlashRankNeurons[0];
    std::vector<uint8_t> scF, nbF, v2nF(v2_nibble_bytes(NF, KF)),
        v2sF(v2_scale_bytes(NF, KF));
    std::vector<uint32_t> fF(KF / kMxfp4Block);
    make_normal_expert(0xABCDull, NF, KF, scF, nbF);
    pack_w2_v2_layout(scF.data(), nbF.data(), NF, KF, v2nF.data(), v2sF.data(), fF.data());
    CHECK(st, v2nF.size() + v2sF.size() == 1958400u);
    bool all_zero_force = true;
    for (uint32_t g = 0u; g < KF / kMxfp4Block; ++g)
        if (fF[g] != 0u) all_zero_force = false;
    CHECK(st, all_zero_force);
    for (uint32_t e = 0u; e < 36u; ++e) {
        CHECK(st, (size_t(e) * v2_nibble_bytes(NF, KF) % 2u) == 0u);
        CHECK(st, (size_t(e) * v2_scale_bytes(NF, KF) % 4u) == 0u);
    }
}

void test_weight_helper(TestState& st) {
    HostWeightTable wt;
    fill_host_weight_table(wt);
    uint32_t bits_diffs = 0u, err_diffs = 0u, table_diffs = 0u;
    for (uint32_t sc = 0u; sc < 256u; ++sc) {
        for (uint32_t nib = 0u; nib < 16u; ++nib) {
            const float wc = weight_from_panel(uint8_t(nib), uint8_t(sc));
            uint32_t err_help = 0u;
            const uint32_t wb = v2_weight_bits(nib, sc, err_help);
            if (wb != f32_to_bits(wc)) ++bits_diffs;
            uint32_t err_exp = 0u;
            if (sc == 0xFFu) err_exp |= kErrScaleNaN;
            if (sc != 0xFFu && !is_finite_f32(wc)) err_exp |= kErrNonFiniteCompute;
            if (err_help != err_exp) ++err_diffs;
            uint32_t err_tbl = 0u;
            const float wtval = host_table_weight(wt, nib, sc, err_tbl);
            if (f32_to_bits(wtval) != f32_to_bits(wc) || err_tbl != err_exp)
                ++table_diffs;
        }
    }
    CHECK(st, bits_diffs == 0u);
    CHECK(st, err_diffs == 0u);
    CHECK(st, table_diffs == 0u);

    // Fast path (E8M0 1..252) must be bit-identical to the canonical weight and
    // never flag a weight error; the 4-byte scale-word classifier must be exact.
    uint32_t fast_diffs = 0u, bad_diffs = 0u;
    for (uint32_t sc = 0u; sc < 256u; ++sc) {
        for (uint32_t nib = 0u; nib < 16u; ++nib) {
            if (sc >= 1u && sc <= 252u) {
                uint32_t e2 = 0u;
                const uint32_t wf = v2_weight_fast_bits(nib, sc);
                const uint32_t ws = v2_weight_bits(nib, sc, e2);
                const uint32_t wc = f32_to_bits(weight_from_panel(uint8_t(nib), uint8_t(sc)));
                if (wf != ws || wf != wc || e2 != 0u) ++fast_diffs;
            }
        }
        const uint32_t rep = sc | (sc << 8) | (sc << 16) | (sc << 24);
        const uint32_t expect = (sc == 0u || sc >= 253u) ? 1u : 0u;
        if ((v2_scale_word_bad(rep) != 0u ? 1u : 0u) != expect) ++bad_diffs;
        for (uint32_t pos = 0u; pos < 4u; ++pos) {
            uint32_t word = 0u;
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t byte = (q == pos) ? sc : 121u;
                word |= byte << (8u * q);
            }
            const uint32_t seed_word = word;
            if ((v2_scale_word_bad(seed_word) != 0u ? 1u : 0u) != expect)
                ++bad_diffs;
        }
    }
    for (uint64_t i = 0u; i < 20000u; ++i) {
        const uint32_t word = uint32_t(sm64(0xF00Du + i));
        bool expect = false;
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t b = (word >> (8u * q)) & 0xFFu;
            if (b == 0u || b >= 253u) expect = true;
        }
        if ((v2_scale_word_bad(word) != 0u) != expect) ++bad_diffs;
    }
    CHECK(st, fast_diffs == 0u);
    CHECK(st, bad_diffs == 0u);

    // Explicit OCP E2M1 / E8M0 edge values.
    const uint32_t e2m1_bits[16] = {
        0x00000000u, 0x3F000000u, 0x3F800000u, 0x3FC00000u,
        0x40000000u, 0x40400000u, 0x40800000u, 0x40C00000u,
        0x80000000u, 0xBF000000u, 0xBF800000u, 0xBFC00000u,
        0xC0000000u, 0xC0400000u, 0xC0800000u, 0xC0C00000u};
    for (uint32_t nib = 0u; nib < 16u; ++nib)
        CHECK(st, f32_to_bits(decode_e2m1_f32(uint8_t(nib))) == e2m1_bits[nib]);
    CHECK(st, f32_to_bits(weight_from_panel(0u, 127u)) == 0x00000000u);
    CHECK(st, f32_to_bits(weight_from_panel(8u, 127u)) == 0x00000000u);
    CHECK(st, f32_to_bits(weight_from_panel(1u, 0u)) == 0x00200000u);   // +2^-128
    CHECK(st, f32_to_bits(weight_from_panel(9u, 0u)) == 0x80200000u);   // -2^-128
    CHECK(st, f32_to_bits(weight_from_panel(7u, 0xFEu)) == 0x7F800000u);  // +Inf
    CHECK(st, f32_to_bits(weight_from_panel(15u, 0xFEu)) == 0xFF800000u);  // -Inf
    CHECK(st, f32_to_bits(weight_from_panel(0u, 0xFFu)) == 0x7FC00000u);  // qNaN
    CHECK(st, f32_to_bits(weight_from_panel(2u, 127u)) == 0x3F800000u);  // 1.0

    // Underflow signed-zero check used by the replay test.
    const float wneg_tiny = bits_to_f32(0x80200000u);  // -2^-128
    const float xmin = bits_to_f32(1u);                // 2^-149
    CHECK(st, f32_to_bits(v2_fma(wneg_tiny, xmin, 0.0f)) == 0x80000000u);
    CHECK(st, f32_to_bits(v2_fma(1.0f, 0.0f, bits_to_f32(0x80000000u))) == 0x00000000u);
    CHECK(st, f32_to_bits(v2_fma(-1.0f, 0.0f, bits_to_f32(0x80000000u))) == 0x80000000u);
}

void test_validators(TestState& st) {
    CHECK(st, w2_dim_error(4u, 1536u, 2400u, 10u, 36u) == kErrNone);
    CHECK(st, (w2_dim_error(0u, 1536u, 2400u, 10u, 36u) & kErrInvalidDim) != 0u);
    CHECK(st, (w2_dim_error(5u, 1536u, 2400u, 10u, 36u) & kErrInvalidDim) != 0u);
    CHECK(st, (w2_dim_error(1u, 31u, 2400u, 10u, 36u) & kErrInvalidDim) != 0u);
    CHECK(st, (w2_dim_error(1u, 32u, 33u, 10u, 36u) & kErrInvalidDim) != 0u);
    CHECK(st, (w2_dim_error(1u, 32u, 8192u, 10u, 36u)) == kErrNone);
    CHECK(st, (w2_dim_error(1u, 32u, 8224u, 10u, 36u) & kErrInvalidDim) != 0u);
    CHECK(st, (w2_dim_error(1u, 32u, 32u, 0u, 36u) & kErrInvalidDim) != 0u);
    CHECK(st, (w2_dim_error(1u, 32u, 32u, 11u, 36u) & kErrInvalidDim) != 0u);
    CHECK(st, (w2_dim_error(1u, 32u, 32u, 10u, 0u) & kErrInvalidDim) != 0u);
    CHECK(st, (w2_dim_error(4u, 32u, 32u, 10u, 36u)) == kErrNone);

    CompactRouteEntry e{};
    e.expert_id = 0u;
    e.token_mask = 0x1u;
    e.slot_indices[0] = 0u;
    CHECK(st, route_entry_error(e, 4u, 10u, 36u) == kErrNone);
    e.reserved = 1u;
    CHECK(st, route_entry_error(e, 4u, 10u, 36u) == kErrRouteTable);
    e.reserved = 0u;
    e.token_mask = 0u;
    CHECK(st, route_entry_error(e, 4u, 10u, 36u) == kErrRouteTable);
    e.token_mask = 0x10u;
    CHECK(st, route_entry_error(e, 4u, 10u, 36u) == kErrRouteTable);
    e.token_mask = 0x1u;
    e.slot_indices[0] = 10u;
    CHECK(st, route_entry_error(e, 4u, 10u, 36u) == kErrRouteTable);
    e.slot_indices[0] = 0u;
    e.expert_id = 36u;
    CHECK(st, route_entry_error(e, 4u, 10u, 36u) == kErrExpertOob);
    CompactRouteEntry ne{};
    ne.expert_id = kNoExpert;
    CHECK(st, route_entry_error(ne, 4u, 10u, 36u) == kErrNone);
    ne.token_mask = 1u;
    CHECK(st, route_entry_error(ne, 4u, 10u, 36u) == kErrRouteTable);

    // entry_active_rows order and slot mapping.
    CompactRouteEntry e2{};
    e2.expert_id = 3u;
    e2.token_mask = 0x0Du;  // tokens 0,2,3
    e2.slot_indices[0] = 4u;
    e2.slot_indices[2] = 1u;
    e2.slot_indices[3] = 9u;
    uint32_t C = 0u, o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
    entry_active_rows(e2, 10u, C, o0, o1, o2, o3);
    CHECK(st, C == 3u);
    CHECK(st, o0 == 4u);            // token 0, slot 4
    CHECK(st, o1 == 2u * 10u + 1u); // token 2, slot 1
    CHECK(st, o2 == 3u * 10u + 9u); // token 3, slot 9
    CHECK(st, o3 == 0u);

    // compact_route_table_impl fixtures + errors.
    CompactRouteTable t{};
    uint32_t U = 0u;
    std::vector<int32_t> ids;
    CHECK(st, make_route_ids(4u, 10u, 36u, ids));
    CHECK(st, compact_route_table_impl(ids.data(), 4u, 10u, 36u, &t, &U) == kErrNone);
    CHECK(st, U == 36u);
    // 32 entries C=1 + 4 entries C=2.
    uint32_t c1 = 0u, c2 = 0u;
    for (uint32_t z = 0u; z < U; ++z) {
        const uint32_t m = uint32_t(t.entries[z].token_mask);
        const uint32_t pop = uint32_t(__builtin_popcount(m));
        if (pop == 1u) ++c1;
        if (pop == 2u) ++c2;
    }
    CHECK(st, c1 == 32u);
    CHECK(st, c2 == 4u);
    std::vector<int32_t> dup = {0, 0};
    CompactRouteTable td{};
    CHECK(st, compact_route_table_impl(dup.data(), 1u, 2u, 1u, &td, &U) ==
                  kErrRouteDuplicate);
    CHECK(st, U == 1u);
    std::vector<int32_t> oob = {5, -1};
    CHECK(st, compact_route_table_impl(oob.data(), 1u, 2u, 1u, &td, &U) ==
                  kErrExpertOob);
    CHECK(st, U == 0u);
    std::vector<int32_t> bad = {-2};
    CHECK(st, compact_route_table_impl(bad.data(), 1u, 1u, 1u, &td, &U) ==
                  kErrExpertOob);
    CHECK(st, compact_route_table_impl(nullptr, 1u, 2u, 1u, &td, &U) ==
                  kErrLaunchContract);
    CHECK(st, compact_route_table_impl(ids.data(), 0u, 10u, 36u, &t, &U) ==
                  kErrInvalidDim);

    // Launch validators.
    alignas(64) float mid[64] = {};
    alignas(64) uint8_t nibbles[256] = {};
    alignas(64) uint8_t scales[256] = {};
    alignas(64) CompactRouteTable route{};
    alignas(64) float out[64] = {};
    alignas(64) uint32_t masks[256] = {};
    alignas(64) uint16_t counts[64] = {};
    alignas(64) uint8_t glists[256] = {};
    alignas(64) uint32_t force[256] = {};
    alignas(64) uint32_t err = 0u;
    const uint32_t N = 32u;
    CHECK(st, !w2_v2_dense_bad_launch(mid, nibbles, scales, &route, out, &err, 128u, 1u,
                                      1u, 1u, 1u, 1u, N));
    CHECK(st, w2_v2_dense_bad_launch(mid, nibbles + 1, scales, &route, out, &err, 128u,
                                     1u, 1u, 1u, 1u, 1u, N));
    CHECK(st, w2_v2_dense_bad_launch(mid, nibbles, scales + 1, &route, out, &err, 128u,
                                     1u, 1u, 1u, 1u, 1u, N));
    CHECK(st, w2_v2_dense_bad_launch(mid, nibbles, scales, &route, out, &err, 64u, 1u, 1u,
                                     1u, 1u, 1u, N));
    CHECK(st, w2_v2_dense_bad_launch(mid, nibbles, scales, &route, out, &err, 128u, 1u,
                                     1u, 0u, 1u, 1u, N));
    CHECK(st, w2_v2_dense_bad_launch(mid, nibbles, scales, &route, out, &err, 128u, 1u,
                                     1u, 1u, 1u, 0u, N));
    CHECK(st, w2_v2_dense_bad_launch(mid, nibbles, scales, &route, out, &err, 128u, 1u,
                                     1u, 1u, 1u, 41u, N));
    CHECK(st, !w2_v2_gated_bad_launch(mid, nibbles, scales, &route, counts, glists, out,
                                      &err, 128u, 1u, 1u, 1u, 1u, 1u, N));
    CHECK(st, w2_v2_gated_bad_launch(mid, nibbles, scales, &route, nullptr, glists, out,
                                     &err, 128u, 1u, 1u, 1u, 1u, 1u, N));
    CHECK(st, w2_v2_gated_bad_launch(
                  mid, nibbles, scales, &route,
                  reinterpret_cast<const uint8_t*>(counts) + 1, glists, out, &err, 128u,
                  1u, 1u, 1u, 1u, 1u, N));
    CHECK(st, w2_v2_gated_bad_launch(mid, nibbles, scales, &route, counts, nullptr, out,
                                     &err, 128u, 1u, 1u, 1u, 1u, 1u, N));
    CHECK(st, !bitmask_build_bad_launch(mid, force, &route, masks, counts, glists, &err,
                                        128u, 1u, 1u, 9u, 1u, 1u, 36u));
    CHECK(st, bitmask_build_bad_launch(mid, force, &route, masks, counts, glists, &err,
                                       128u, 1u, 1u, 8u, 1u, 1u, 36u));
    CHECK(st, bitmask_build_bad_launch(mid, force, &route, masks, counts, glists, &err,
                                       128u, 1u, 1u, 9u, 1u, 2u, 36u));
}

void test_signed_zero_and_edge_cases(TestState& st) {
    HostWeightTable wt;
    fill_host_weight_table(wt);

    // ---- Signed-zero dense-replay test: N=32, K=64 (G=2), M=1, global expert 0.
    {
        const uint32_t N = 32u, K = 64u, G = 2u;
        CompactRouteTable table{};
        uint32_t U = 0u;
        const int32_t ids[1] = {0};
        CHECK(st, compact_route_table_impl(ids, 1u, 1u, 1u, &table, &U) == kErrNone);
        CHECK(st, U == 1u);
        const CompactRouteEntry e = table.entries[0];
        std::vector<float> mid(size_t(K), 0.0f);
        for (uint32_t j = 0u; j < 32u; ++j) mid[j] = bits_to_f32(1u);  // g=0, x=2^-149
        // Scales: g0 sc=0 (2^-127), g1 sc=127 (1.0).
        std::vector<uint8_t> scales(size_t(N) * G);
        for (uint32_t n = 0u; n < N; ++n) {
            scales[size_t(n) * G + 0u] = 0u;
            scales[size_t(n) * G + 1u] = 127u;
        }
        // g0: all j nibble 9 (-0.5) => w=-2^-128; g1: all j nibble 2 (+1.0).
        std::vector<uint8_t> nibbles(size_t(N) * G * 16u, 0u);
        for (uint32_t n = 0u; n < N; ++n) {
            for (uint32_t j = 0u; j < 32u; ++j) {
                set_dense_nibble(nibbles.data(), N, G, n, 0u, j, 9u);
                set_dense_nibble(nibbles.data(), N, G, n, 1u, j, 2u);
            }
        }
        EvalResult r = evaluate_entry_point(mid.data(), scales.data(), nibbles.data(), e,
                                            1u, 1u, N, K, 1u, wt);
        CHECK(st, r.diff_ref_v2d == 0u);
        CHECK(st, r.diff_ref_v2g == 0u);
        CHECK(st, r.diff_v2d_v2g == 0u);
        CHECK(st, r.err_ref == 0u && r.err_v2d == 0u && r.err_v2g == 0u);
        CHECK(st, bits_all_equal(r.out_ref, 0x00000000u));
        CHECK(st, bits_all_equal(r.out_v2g, 0x00000000u));

        // Same but g1 negative weight -1.0 (nibble 10): dense result must be -0.
        for (uint32_t n = 0u; n < N; ++n)
            for (uint32_t j = 0u; j < 32u; ++j)
                set_dense_nibble(nibbles.data(), N, G, n, 1u, j, 10u);
        EvalResult rn = evaluate_entry_point(mid.data(), scales.data(), nibbles.data(), e,
                                             1u, 1u, N, K, 1u, wt);
        CHECK(st, rn.diff_ref_v2d == 0u);
        CHECK(st, rn.diff_ref_v2g == 0u);
        CHECK(st, rn.diff_v2d_v2g == 0u);
        CHECK(st, rn.err_ref == 0u && rn.err_v2d == 0u && rn.err_v2g == 0u);
        CHECK(st, bits_all_equal(rn.out_ref, 0x80000000u));
        CHECK(st, bits_all_equal(rn.out_v2g, 0x80000000u));
    }

    // Helper for standard single-entry small tests.
    auto single_entry = [](uint32_t eid) {
        CompactRouteEntry e{};
        e.expert_id = uint16_t(eid);
        e.token_mask = 0x1u;
        e.slot_indices[0] = 0u;
        return e;
    };

    // ---- scale 0xFF force-mask test: mid all zero, group 0 row 0 has NaN weights.
    {
        const uint32_t N = 32u, K = 64u, G = 2u;
        const CompactRouteEntry e = single_entry(0u);
        std::vector<uint8_t> scales(size_t(N) * G, 127u);
        std::vector<uint8_t> nibbles(size_t(N) * G * 16u, 0u);
        for (uint32_t n = 0u; n < N; ++n)
            for (uint32_t g = 0u; g < G; ++g)
                for (uint32_t j = 0u; j < 32u; ++j)
                    set_dense_nibble(nibbles.data(), N, G, n, g, j, 2u);
        scales[size_t(0u) * G + 0u] = 0xFFu;  // row 0, g 0 -> qNaN weight for all j
        std::vector<float> mid(size_t(K), 0.0f);
        EvalResult r = evaluate_entry_point(mid.data(), scales.data(), nibbles.data(), e,
                                            1u, 1u, N, K, 1u, wt);
        CHECK(st, r.diff_ref_v2d == 0u);
        CHECK(st, r.diff_ref_v2g == 0u);
        CHECK(st, r.diff_v2d_v2g == 0u);
        const uint32_t exp_err = kErrScaleNaN | kErrNonFiniteCompute;
        CHECK(st, r.err_ref == exp_err && r.err_v2d == exp_err && r.err_v2g == exp_err);
        CHECK(st, f32_to_bits(r.out_ref[0]) == 0x7FC00000u);
        CHECK(st, f32_to_bits(r.out_v2g[0]) == 0x7FC00000u);
        for (uint32_t n = 1u; n < N; ++n)
            CHECK(st, f32_to_bits(r.out_ref[n]) == 0x00000000u);
        bool force_has_all = true;
        for (uint32_t j = 0u; j < 32u; ++j)
            if ((r.force[0u] & (1u << j)) == 0u) force_has_all = false;
        CHECK(st, force_has_all);
    }

    // ---- weight +Inf force test: row 0, g 0, j 0 sc=0xFE nib=7 -> +Inf; x=1.
    {
        const uint32_t N = 32u, K = 64u, G = 2u;
        const CompactRouteEntry e = single_entry(0u);
        std::vector<uint8_t> scales(size_t(N) * G, 127u);
        std::vector<uint8_t> nibbles(size_t(N) * G * 16u, 0u);
        for (uint32_t n = 0u; n < N; ++n)
            for (uint32_t g = 0u; g < G; ++g)
                for (uint32_t j = 0u; j < 32u; ++j)
                    set_dense_nibble(nibbles.data(), N, G, n, g, j, 2u);
        scales[size_t(0u) * G + 0u] = 0xFEu;
        set_dense_nibble(nibbles.data(), N, G, 0u, 0u, 0u, 7u);
        std::vector<float> mid(size_t(K), 0.0f);
        mid[0] = 1.0f;  // k=0 = g0,j0
        EvalResult r = evaluate_entry_point(mid.data(), scales.data(), nibbles.data(), e,
                                            1u, 1u, N, K, 1u, wt);
        CHECK(st, r.diff_ref_v2d == 0u);
        CHECK(st, r.diff_ref_v2g == 0u);
        CHECK(st, r.diff_v2d_v2g == 0u);
        CHECK(st, r.err_ref == kErrNonFiniteCompute && r.err_v2d == kErrNonFiniteCompute &&
                      r.err_v2g == kErrNonFiniteCompute);
        CHECK(st, f32_to_bits(r.out_ref[0]) == 0x7F800000u);
        CHECK(st, f32_to_bits(r.out_v2g[0]) == 0x7F800000u);
        CHECK(st, (r.force[0u] & 1u) != 0u);
        // Row >0 has finite +1 weights and x=1 at k=0 -> output 1.0.
        for (uint32_t n = 1u; n < N; ++n)
            CHECK(st, f32_to_bits(r.out_ref[n]) == 0x3F800000u);
    }

    // ---- NaN / +Inf / -Inf inputs and -0.0f inputs with unit weights.
    {
        const uint32_t N = 32u, K = 64u, G = 2u;
        const CompactRouteEntry e = single_entry(0u);
        std::vector<uint8_t> scales(size_t(N) * G, 127u);
        std::vector<uint8_t> nibbles(size_t(N) * G * 16u, 0u);
        for (uint32_t n = 0u; n < N; ++n)
            for (uint32_t g = 0u; g < G; ++g)
                for (uint32_t j = 0u; j < 32u; ++j)
                    set_dense_nibble(nibbles.data(), N, G, n, g, j, 2u);
        const uint32_t input_bits[4] = {0x7FC00000u, 0x7F800000u, 0xFF800000u,
                                        0x80000000u};  // qNaN, +Inf, -Inf, -0.0
        for (uint32_t bi = 0u; bi < 4u; ++bi) {
            std::vector<float> mid(size_t(K), 0.0f);
            mid[0] = bits_to_f32(input_bits[bi]);
            EvalResult r = evaluate_entry_point(mid.data(), scales.data(), nibbles.data(),
                                                e, 1u, 1u, N, K, 1u, wt);
            CHECK(st, r.diff_ref_v2d == 0u);
            CHECK(st, r.diff_ref_v2g == 0u);
            CHECK(st, r.diff_v2d_v2g == 0u);
            CHECK(st, r.err_ref == r.err_v2d && r.err_ref == r.err_v2g);
            if (bi < 3u) {
                const uint32_t exp = kErrNonFiniteInput | kErrNonFiniteCompute;
                CHECK(st, r.err_ref == exp);
                CHECK(st, f32_to_bits(r.out_ref[0]) == input_bits[bi]);
            } else {
                // -0.0 is equal to zero -> skipped; dense fma(w,-0,+0)=+0 RN.
                CHECK(st, r.err_ref == 0u);
                CHECK(st, f32_to_bits(r.out_ref[0]) == 0x00000000u);
                CHECK(st, bits_all_equal(r.out_ref, 0x00000000u));
            }
        }
    }

    // ---- Special scale sweep fuzz (small geometry, includes 0x00/0xFF/0xFE).
    {
        const uint32_t N = 64u, K = 96u, G = 3u;
        const CompactRouteEntry e = single_entry(0u);
        std::vector<float> mid(size_t(K), 0.0f);
        make_mid(mid, 1u, K, 0.35, 0x7777ull);
        for (uint32_t seed_i = 0u; seed_i < 6u; ++seed_i) {
            std::vector<uint8_t> scales(size_t(N) * G);
            std::vector<uint8_t> nibbles(size_t(N) * G * 16u);
            const uint32_t special[8] = {0u, 1u, 64u, 126u, 127u, 128u, 253u, 254u};
            for (uint32_t n = 0u; n < N; ++n) {
                for (uint32_t g = 0u; g < G; ++g) {
                    const uint64_t r = sm64(0x9000u + seed_i * 1000u + n * G + g);
                    scales[size_t(n) * G + g] =
                        (seed_i & 1u) ? uint8_t((r >> 3) & 0xFFu)
                                      : (uint8_t(special[(r >> 2) % 8u]) |
                                         ((r & 0x100u) ? 0xFFu : 0u));
                    if (seed_i < 2u && ((r >> 8) & 31u) == 0u)
                        scales[size_t(n) * G + g] = 0xFFu;
                }
            }
            for (size_t b = 0; b < size_t(N) * G; ++b) {
                const uint64_t r = sm64(0xA000u + seed_i * 777u + b);
                for (uint32_t q = 0u; q < 16u; ++q)
                    nibbles[b * 16u + q] = uint8_t(sm64(r + q) & 0xFFu);
            }
            EvalResult r = evaluate_entry_point(mid.data(), scales.data(), nibbles.data(),
                                                e, 1u, 1u, N, K, 1u, wt);
            CHECK(st, r.diff_ref_v2d == 0u);
            CHECK(st, r.diff_ref_v2g == 0u);
            CHECK(st, r.diff_v2d_v2g == 0u);
            CHECK(st, r.err_ref == r.err_v2d);
            CHECK(st, r.err_ref == r.err_v2g);
        }
    }
}

void test_chunks_shapes_and_routes(TestState& st) {
    HostWeightTable wt;
    fill_host_weight_table(wt);

    // C=1..4 token chunks on the same expert, small N: verify all chunk paths.
    for (uint32_t M = 1u; M <= 4u; ++M) {
        const uint32_t N = 96u, K = 64u;
        CompactRouteTable table{};
        uint32_t U = 0u;
        std::vector<int32_t> ids(M, 0);
        CHECK(st, compact_route_table_impl(ids.data(), M, 1u, 1u, &table, &U) ==
                      kErrNone);
        CHECK(st, U == 1u);
        const CompactRouteEntry e = table.entries[0];
        CHECK(st, uint32_t(e.token_mask) == ((1u << M) - 1u));
        std::vector<uint8_t> scales, nibbles;
        make_normal_expert(0x3100u + M, N, K, scales, nibbles);
        std::vector<float> mid;
        make_mid(mid, M, K, 0.35, 0x5100u + M);
        EvalResult r = evaluate_entry_point(mid.data(), scales.data(), nibbles.data(), e,
                                            M, 1u, N, K, 1u, wt);
        CHECK(st, r.diff_ref_v2d == 0u);
        CHECK(st, r.diff_ref_v2g == 0u);
        CHECK(st, r.diff_v2d_v2g == 0u);
        CHECK(st, r.err_ref == 0u && r.err_v2d == 0u && r.err_v2g == 0u);
    }

    // Mixed C entries in one compact route table (M=4, top_k=2, 4 experts).
    {
        const uint32_t M = 4u, top_k = 2u, N = 64u, K = 96u;
        std::vector<int32_t> ids = {0, 1, 0, 2, 1, 2, 0, 3};
        CompactRouteTable table{};
        uint32_t U = 0u;
        CHECK(st, compact_route_table_impl(ids.data(), M, top_k, 4u, &table, &U) ==
                      kErrNone);
        CHECK(st, U == 4u);
        uint32_t Cvals[4] = {0u, 0u, 0u, 0u};
        for (uint32_t z = 0u; z < U; ++z) {
            const CompactRouteEntry& e = table.entries[z];
            uint32_t C, o0, o1, o2, o3;
            entry_active_rows(e, top_k, C, o0, o1, o2, o3);
            Cvals[z] = C;
            const uint32_t eid = e.expert_id;
            std::vector<uint8_t> scales, nibbles;
            make_normal_expert(0x6100u + eid, N, K, scales, nibbles);
            std::vector<float> mid;
            make_mid(mid, M * top_k, K, 0.45, 0x7100u + eid);
            EvalResult r = evaluate_entry_point(mid.data(), scales.data(), nibbles.data(),
                                                e, M, top_k, N, K, 4u, wt);
            CHECK(st, r.diff_ref_v2d == 0u);
            CHECK(st, r.diff_ref_v2g == 0u);
            CHECK(st, r.diff_v2d_v2g == 0u);
            CHECK(st, r.err_ref == 0u && r.err_v2d == 0u && r.err_v2g == 0u);
        }
        // Expert 0 is in tokens 0,2,3 => C=3; expert 1 tokens 0,2 => C=2;
        // expert 2 tokens 1,2 => C=2; expert 3 token 3 => C=1.
        CHECK(st, Cvals[0] == 3u);
        CHECK(st, Cvals[1] == 2u);
        CHECK(st, Cvals[2] == 2u);
        CHECK(st, Cvals[3] == 1u);
    }

    // Non-128-multiple N and boundary K (including K=8192, G=256).
    struct Shape {
        uint32_t M, top_k, N, K;
    };
    const Shape shapes[] = {
        {1u, 1u, 32u, 32u},   {2u, 1u, 64u, 64u},   {4u, 1u, 96u, 96u},
        {2u, 1u, 160u, 160u}, {3u, 1u, 256u, 2400u}, {1u, 1u, 32u, 8192u},
    };
    for (const Shape& s : shapes) {
        CompactRouteTable table{};
        uint32_t U = 0u;
        std::vector<int32_t> ids(size_t(s.M) * s.top_k, 0);
        CHECK(st, compact_route_table_impl(ids.data(), s.M, s.top_k, 1u, &table, &U) ==
                      kErrNone);
        CHECK(st, U == 1u);
        const CompactRouteEntry e = table.entries[0];
        std::vector<uint8_t> scales, nibbles;
        make_normal_expert(0x8100u ^ (s.N << 8) ^ s.K, s.N, s.K, scales, nibbles);
        std::vector<float> mid;
        make_mid(mid, s.M * s.top_k, s.K, 0.55, 0x9100u ^ s.K);
        EvalResult r = evaluate_entry_point(mid.data(), scales.data(), nibbles.data(), e,
                                            s.M, s.top_k, s.N, s.K, 1u, wt);
        CHECK(st, r.diff_ref_v2d == 0u);
        CHECK(st, r.diff_ref_v2g == 0u);
        CHECK(st, r.diff_v2d_v2g == 0u);
        CHECK(st, r.err_ref == 0u && r.err_v2d == 0u && r.err_v2g == 0u);
    }

    // kNoExpert entry returns without writes/errors.
    {
        alignas(64) CompactRouteTable table{};
        table.entries[0].expert_id = kNoExpert;
        const uint32_t N = 32u, K = 32u;
        std::vector<uint8_t> scales(size_t(N), 127u);
        std::vector<uint8_t> nibbles(size_t(N) * 16u, 0u);
        std::vector<float> mid(size_t(K), 0.0f);
        EvalResult r =
            evaluate_entry_point(mid.data(), scales.data(), nibbles.data(), table.entries[0],
                                 1u, 1u, N, K, 1u, wt);
        CHECK(st, r.diff_ref_v2d == 0u && r.diff_ref_v2g == 0u && r.diff_v2d_v2g == 0u);
        CHECK(st, r.err_ref == 0u && r.err_v2d == 0u && r.err_v2g == 0u);
        CHECK(st, bits_all_equal(r.out_ref, 0x7FC0BEEFu));
    }
}

void test_full_geometry_sweep(TestState& st) {
    const uint32_t N = kFlashExpertLatent;  // 1536
    const uint32_t K = kFlashRankNeurons[0];  // 2400
    const uint32_t top_k = 10u;
    const uint32_t num_experts = 36u;
    const double svals[7] = {0.0, 0.5, 0.7, 0.85, 0.9, 0.95, 1.0};
    const uint32_t Ms[2] = {4u, 1u};
    const uint32_t Us[2] = {36u, 10u};
    HostWeightTable wt;
    fill_host_weight_table(wt);

    for (uint32_t cfg = 0u; cfg < 2u; ++cfg) {
        const uint32_t M = Ms[cfg];
        const uint32_t U_target = Us[cfg];
        std::vector<int32_t> ids;
        CHECK(st, make_route_ids(M, top_k, U_target, ids));
        CompactRouteTable table{};
        uint32_t U = 0u;
        CHECK(st, compact_route_table_impl(ids.data(), M, top_k, num_experts, &table,
                                           &U) == kErrNone);
        CHECK(st, U == U_target);
        const size_t max_rows = size_t(M) * top_k;
        std::vector<std::vector<float>> out_ref(7u), out_v2d(7u), out_v2g(7u);
        std::vector<std::vector<float>> mids(7u);
        std::vector<uint32_t> err_ref(7u, 0u), err_v2d(7u, 0u), err_v2g(7u, 0u);
        const float sentinel = bits_to_f32(0x7FC0BEEFu);
        for (uint32_t si = 0u; si < 7u; ++si) {
            make_mid(mids[si], M * top_k, K, svals[si],
                     0xB0000000ull ^ (uint64_t(M) << 20) ^ uint64_t(si * 0x10001u));
            out_ref[si].assign(max_rows * N, sentinel);
            out_v2d[si].assign(max_rows * N, sentinel);
            out_v2g[si].assign(max_rows * N, sentinel);
        }
        std::vector<uint8_t> scales, nibbles, v2n(v2_nibble_bytes(N, K)),
            v2s(v2_scale_bytes(N, K));
        std::vector<uint32_t> force(K / kMxfp4Block);
        for (uint32_t z = 0u; z < U; ++z) {
            const CompactRouteEntry e = table.entries[z];
            const uint32_t eid = uint32_t(e.expert_id);
            make_normal_expert(0x5151A5A5ull + (uint64_t(eid) << 40), N, K, scales,
                               nibbles);
            pack_w2_v2_layout(scales.data(), nibbles.data(), N, K, v2n.data(), v2s.data(),
                              force.data());
            for (uint32_t si = 0u; si < 7u; ++si) {
                const float* mid = mids[si].data();
                err_ref[si] |= run_w2_canonical_dense_entry_host(
                    mid, scales.data(), nibbles.data(), e, M, N, K, top_k, num_experts,
                    wt, out_ref[si].data());
                err_v2d[si] |= run_w2_v2_dense_entry_host(
                    mid, v2n.data(), v2s.data(), e, M, N, K, top_k, num_experts, wt,
                    out_v2d[si].data());
                err_v2g[si] |= run_w2_v2_gated_entry_host(
                    mid, v2n.data(), v2s.data(), force.data(), e, M, N, K, top_k,
                    num_experts, wt, out_v2g[si].data());
            }
        }
        for (uint32_t si = 0u; si < 7u; ++si) {
            const uint32_t d1 = bit_diffs(out_ref[si], out_v2d[si]);
            const uint32_t d2 = bit_diffs(out_ref[si], out_v2g[si]);
            const uint32_t d3 = bit_diffs(out_v2d[si], out_v2g[si]);
            CHECK(st, d1 == 0u && d2 == 0u && d3 == 0u);
            CHECK(st, err_ref[si] == 0u && err_v2d[si] == 0u && err_v2g[si] == 0u);
            std::printf(
                "HOST_SWEEP M=%u U=%u s=%.2f ref_vs_v2d=%u ref_vs_v2g=%u v2d_vs_v2g=%u "
                "err_ref=%u err_v2d=%u err_v2g=%u\n",
                M, U_target, svals[si], d1, d2, d3, err_ref[si], err_v2d[si],
                err_v2g[si]);
            std::fflush(stdout);
        }
    }
}

}  // namespace

long peak_rss_kb_from_proc() {
    FILE* f = std::fopen("/proc/self/status", "r");
    if (f == nullptr) return -1;
    char line[256];
    long kb = -1;
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::strncmp(line, "VmHWM:", 6) == 0) {
            (void)std::sscanf(line + 6, "%ld", &kb);
            break;
        }
    }
    std::fclose(f);
    return kb;
}

int main() {
    TestState st;
    test_layout_and_pack(st);
    test_weight_helper(st);
    test_validators(st);
    test_signed_zero_and_edge_cases(st);
    test_chunks_shapes_and_routes(st);
    test_full_geometry_sweep(st);

    std::printf("HOST_TEST checks=%llu failures=%llu peak_rss_kb=%ld result=%s\n",
                static_cast<unsigned long long>(st.checks),
                static_cast<unsigned long long>(st.failures), peak_rss_kb_from_proc(),
                st.failures == 0u ? "PASS" : "FAIL");
    return st.failures == 0u ? 0 : 1;
}
