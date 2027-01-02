// Host verification suite for the bitmask-gated neuron-major MXFP4 W2 kernel.
//
// Build/run (both compilers):
//   g++     -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror
//           test_relu2_bitmask_w2.cpp -o test_gcc && ./test_gcc
//   clang++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror
//           test_relu2_bitmask_w2.cpp -o test_clang && ./test_clang
//
// Covers: primitives, exact transposition, force masks, active mask/list build,
// s in {0, .5, .7, .85, .9, .95, 1.0}, 1..4 active tokens/expert, NaN/Inf/0xFF/0xFE
// propagation, signed-zero underflow corners, full Flash rank0/rank2 geometry,
// and negative controls (dropped active neuron / force bit / token / tree order).

#include "relu2_bitmask_w2_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace relu2w2;

namespace {

uint32_t g_checks = 0u;
uint32_t g_fails = 0u;

void check(bool cond, const char* name) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::printf("FAIL %s\n", name);
    }
}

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

struct PackedWeights {
    uint32_t N = 0u;
    uint32_t K = 0u;
    uint32_t G = 0u;
    uint32_t E = 0u;
    uint32_t tiles = 0u;
    std::vector<uint8_t> scales;      // E*N*G
    std::vector<uint8_t> nibbles;     // E*N*G*16
    std::vector<uint8_t> nm_nibbles;  // E*K*(N/2)
    std::vector<uint8_t> nm_scales;   // E*G*N
    std::vector<uint32_t> force;      // E*G
    std::vector<SwizzlePanel16> panels;  // E*tiles*G
};

void build_packed_weights(PackedWeights& w, uint32_t N, uint32_t K, uint32_t E,
                          uint64_t seed) {
    w.N = N;
    w.K = K;
    w.G = K / kMxfp4Block;
    w.E = E;
    w.tiles = N / kSwizzleTileN;
    const uint32_t G = w.G;
    w.scales.assign(size_t(E) * N * G, 0u);
    w.nibbles.assign(size_t(E) * N * G * 16u, 0u);
    for (size_t i = 0; i < w.scales.size(); ++i) {
        const uint64_t r = sm64(seed ^ (uint64_t(i) * 0x9E3779B97F4A7C15ull));
        w.scales[i] = uint8_t(120u + (r % 6u));  // finite normal scales 120..125
    }
    for (size_t i = 0; i < w.nibbles.size(); ++i) {
        const uint64_t r = sm64(seed + 0x1234ull + uint64_t(i) * 0xBF58476D1CE4E5B9ull);
        w.nibbles[i] = uint8_t(r & 0xFFu);
    }
    w.nm_nibbles.assign(size_t(E) * nm_nibble_bytes(N, K), 0u);
    w.nm_scales.assign(size_t(E) * nm_scale_bytes(N, K), 0u);
    w.force.assign(size_t(E) * G, 0u);
    w.panels.assign(size_t(E) * w.tiles * G, SwizzlePanel16{});
    for (uint32_t e = 0u; e < E; ++e) {
        pack_w2_neuron_major(w.scales.data() + size_t(e) * N * G,
                             w.nibbles.data() + size_t(e) * N * G * 16u, N, K,
                             w.nm_nibbles.data() + size_t(e) * nm_nibble_bytes(N, K),
                             w.nm_scales.data() + size_t(e) * nm_scale_bytes(N, K),
                             w.force.data() + size_t(e) * G);
        pack_dense_panels(w.scales.data() + size_t(e) * N * G,
                          w.nibbles.data() + size_t(e) * N * G * 16u, N, K,
                          w.panels.data() + size_t(e) * w.tiles * G);
    }
}

// Exact per-row zero rate s using a modular permutation (each row has exactly
// round(s*K) zero entries). Active entries are positive finite squared_relu-like
// values in [0.0625, 2.03125]; zeros are exact +0.0f.
void make_mid_zero_rate(std::vector<float>& mid, uint32_t rows, uint32_t K, double s,
                        uint64_t seed) {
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
                mid[size_t(r) * K + k] =
                    0.0625f + float((hv >> 33) & 63ull) * 0.03125f;
            }
        }
    }
}

uint32_t build_table(const std::vector<int32_t>& ids, uint32_t M, uint32_t top_k,
                     uint32_t num_experts, CompactRouteTable& table) {
    uint32_t U = 0u;
    const uint32_t err = compact_route_table_impl(ids.data(), M, top_k, num_experts,
                                                  &table, &U);
    check(err == kErrNone, "route_table_build_err0");
    return U;
}

// M=4, top_k=4, U=10, entries hit by C=4 (expert 3), C=3 (expert 2), C=2 (expert 1),
// C=1 (experts 0, 4..9).
void make_mixed_route(uint32_t& M_out, uint32_t& topk_out, uint32_t& E_out,
                      std::vector<int32_t>& ids) {
    M_out = 4u;
    topk_out = 4u;
    E_out = 10u;
    ids = {0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 5, 6, 3, 7, 8, 9};
}

struct ParityResult {
    uint32_t dense_err = 0u;
    uint32_t gated_err = 0u;
    uint32_t diffs = 0xFFFFFFFFu;
    uint32_t retries = 0u;
};

ParityResult run_parity(const PackedWeights& w, const std::vector<float>& mid,
                        const CompactRouteTable& table, uint32_t U, uint32_t M,
                        uint32_t top_k) {
    ParityResult pr;
    const size_t out_elems = size_t(M) * top_k * w.N;
    const float sentinel = bits_to_f32(0x4640E400u);  // 12345.0f
    std::vector<float> dense_out(out_elems, sentinel);
    std::vector<float> gated_out(out_elems, sentinel);
    pr.dense_err = run_w2_dense_host(mid.data(), w.scales.data(), w.nibbles.data(), table,
                                     U, M, w.N, w.K, top_k, w.E, dense_out.data());
    pr.gated_err = run_w2_gated_host(mid.data(), w.nm_nibbles.data(), w.nm_scales.data(),
                                     w.force.data(), table, U, M, w.N, w.K, top_k, w.E,
                                     gated_out.data(), &pr.retries);
    pr.diffs = bit_diffs(dense_out, gated_out);
    return pr;
}

void test_geometry_and_abi() {
    check(sizeof(CompactRouteEntry) == 8u, "abi_entry_size");
    check(offsetof(CompactRouteEntry, expert_id) == 0u, "abi_entry_expert_off");
    check(offsetof(CompactRouteEntry, token_mask) == 2u, "abi_entry_mask_off");
    check(offsetof(CompactRouteEntry, slot_indices) == 3u, "abi_entry_slot_off");
    check(sizeof(CompactRouteTable) == 320u, "abi_table_size");
    check(sizeof(SwizzlePanel16) == 272u && alignof(SwizzlePanel16) == 16u,
          "abi_panel_size_align");
    check(kFlashHiddenDim == 5632u && kFlashExpertInter == 7168u &&
              kFlashExpertLatent == 1536u,
          "flash_geometry_constants");
    check(kFlashRankNeurons[0] == 2400u && kFlashRankNeurons[1] == 2400u &&
              kFlashRankNeurons[2] == 2368u &&
              kFlashRankNeurons[0] + kFlashRankNeurons[1] + kFlashRankNeurons[2] ==
                  kFlashExpertInter,
          "flash_tp3_neuron_shards");
    check(kFlashRankBlocks[0] == 75u && kFlashRankBlocks[1] == 75u &&
              kFlashRankBlocks[2] == 74u,
          "flash_tp3_block_shards");
    check(kFlashW2BytesPerNeuronAvg == 816u &&
              kFlashW2NibbleBytesPerNeuron == 768u &&
              kFlashW2ScaleBytesPerGroup == 1536u,
          "flash_per_neuron_bytes");
    check(kFlashW2ExpertBytesFull == 5849088u, "flash_w2_expert_bytes");
    check(dense_w2_bytes(1536u, 2400u) == 1958400u &&
              nm_total_bytes(1536u, 2400u) == 1958400u,
          "rank0_bytes_equal");
    check(dense_w2_bytes(1536u, 2368u) == 1932288u &&
              nm_total_bytes(1536u, 2368u) == 1932288u,
          "rank2_bytes_equal");
    check(nm_nibble_bytes(1536u, 2400u) == 1843200u &&
              nm_scale_bytes(1536u, 2400u) == 115200u,
          "rank0_split_bytes");
}

void test_decode_primitives() {
    bool all_equal = true;
    for (uint32_t sc = 0u; sc < 256u; ++sc) {
        for (uint32_t nib = 0u; nib < 16u; ++nib) {
            const float e = (nib == 0u || nib == 8u) ? 0.0f : decode_e2m1_f32(uint8_t(nib));
            const float expected = scale_f32_ftz_safe(e, uint8_t(sc));
            if (f32_to_bits(weight_from_panel(uint8_t(nib), uint8_t(sc))) !=
                f32_to_bits(expected))
                all_equal = false;
        }
    }
    check(all_equal, "decode_table_4096");
    check(f32_to_bits(weight_from_panel(0u, 127u)) == 0u &&
              f32_to_bits(weight_from_panel(8u, 127u)) == 0u,
          "decode_zero_nibbles_canonical_plus0");
    check(f32_to_bits(decode_e2m1_f32(8u)) == 0x80000000u, "decode_signed_zero");
    check(f32_to_bits(weight_from_panel(9u, 128u)) == f32_to_bits(-1.0f),
          "decode_neg_half_scale2");
    check(f32_to_bits(weight_from_panel(5u, 0xFFu)) == 0x7FC00000u,
          "decode_scale_nan_canonical");
    check(f32_to_bits(weight_from_panel(7u, 0xFEu)) == 0x7F800000u,
          "decode_scale_fe_inf");
    check(f32_to_bits(weight_from_panel(15u, 0xFEu)) == 0xFF800000u,
          "decode_scale_fe_neg_inf");
    check(f32_to_bits(weight_from_panel(1u, 0xFEu)) == f32_to_bits(0x1p126f),
          "decode_scale_fe_finite_half");
    const float a = 1.0f + 0x1p-23f;
    const float b = 1.0f - 0x1p-23f;
    check(f32_to_bits(strict_f32_fma(a, b, -1.0f)) == f32_to_bits(-0x1p-46f),
          "strict_fma_noncontracted");
    check(f32_to_bits(strict_f32_add(1.0f, 0x1p-24f)) == f32_to_bits(1.0f),
          "strict_add_rne_tie");
}

void test_pack_and_force() {
    // Small finite fixture: exact bit parity of decoded weights across layouts.
    const uint32_t N = 128u, K = 96u, E = 2u;
    PackedWeights w;
    build_packed_weights(w, N, K, E, 0xAAA1ull);
    const uint32_t G = w.G;
    check(w.nm_nibbles.size() == size_t(E) * nm_nibble_bytes(N, K), "pack_nm_nibble_size");
    check(w.nm_scales.size() == size_t(E) * nm_scale_bytes(N, K), "pack_nm_scale_size");
    check(nm_total_bytes(N, K) == dense_w2_bytes(N, K), "pack_total_bytes_equal");
    uint32_t decode_diffs = 0u;
    uint32_t scale_diffs = 0u;
    uint32_t nib_diffs = 0u;
    for (uint32_t e = 0u; e < E; ++e) {
        for (uint32_t n = 0u; n < N; ++n) {
            for (uint32_t g = 0u; g < G; ++g) {
                const uint8_t sc_d = w.scales[size_t(e) * N * G + size_t(n) * G + g];
                const uint8_t sc_n = w.nm_scales[size_t(e) * G * N + size_t(g) * N + n];
                if (sc_d != sc_n) ++scale_diffs;
                const uint8_t* blk =
                    w.nibbles.data() + (size_t(e) * N * G + size_t(n) * G + g) * 16u;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint32_t k = g * 32u + j;
                    const uint8_t nd = dense_block_nibble(blk, j);
                    const uint8_t nn = nm_nibble(
                        w.nm_nibbles.data() + size_t(e) * nm_nibble_bytes(N, K), N, k, n);
                    if (nd != nn) ++nib_diffs;
                    const float wd = weight_from_panel(nd, sc_d);
                    const float wn = weight_from_panel(nn, sc_n);
                    if (f32_to_bits(wd) != f32_to_bits(wn)) ++decode_diffs;
                }
            }
        }
    }
    check(scale_diffs == 0u && nib_diffs == 0u && decode_diffs == 0u, "pack_lossless_parity");
    bool force_zero = true;
    for (uint32_t x : w.force)
        if (x != 0u) force_zero = false;
    check(force_zero, "pack_force_zero_for_finite");

    // Force masks for NaN scale (whole 32-neuron group) and 0xFE overflow Inf
    // (single neuron j=7).
    PackedWeights f;
    build_packed_weights(f, 64u, 64u, 1u, 0xBBB2ull);
    const uint32_t Gf = f.G;  // 2
    f.scales[size_t(3u) * Gf + 1u] = 0xFFu;
    const size_t blk_off = (size_t(5u) * Gf + 0u) * 16u;
    f.scales[size_t(5u) * Gf + 0u] = 0xFEu;
    for (uint32_t b = 0u; b < 16u; ++b) f.nibbles[blk_off + b] = 0x11u;
    f.nibbles[blk_off + 3u] = 0x71u;  // j=3 low nibble 1, j=7 high nibble 7 (6.0 -> Inf)
    pack_w2_neuron_major(f.scales.data(), f.nibbles.data(), f.N, f.K, f.nm_nibbles.data(),
                         f.nm_scales.data(), f.force.data());
    check(f.force[1] == 0xFFFFFFFFu, "force_nan_scale_group_all32");
    check(f.force[0] == (1u << 7), "force_inf_weight_single_neuron");
    uint32_t f_diffs = 0u;
    for (uint32_t n = 0u; n < f.N; ++n) {
        for (uint32_t k = 0u; k < f.K; ++k) {
            const uint32_t g = k / 32u;
            const uint32_t j = k % 32u;
            const uint8_t sc = f.scales[size_t(n) * Gf + g];
            const uint8_t nd = dense_block_nibble(
                f.nibbles.data() + (size_t(n) * Gf + g) * 16u, j);
            const uint8_t nn = nm_nibble(f.nm_nibbles.data(), f.N, k, n);
            if (f32_to_bits(weight_from_panel(nd, sc)) !=
                f32_to_bits(weight_from_panel(nn, f.nm_scales[size_t(g) * f.N + n])))
                ++f_diffs;
        }
    }
    check(f_diffs == 0u, "pack_force_fixture_decode_parity");
}

void test_mask_build() {
    const uint32_t N = 64u, K = 128u;
    PackedWeights w;
    build_packed_weights(w, N, K, 10u, 0xCCC3ull);
    uint32_t M = 0u, topk = 0u, E = 0u;
    std::vector<int32_t> ids;
    make_mixed_route(M, topk, E, ids);
    CompactRouteTable table{};
    const uint32_t U = build_table(ids, M, topk, E, table);
    check(U == 10u, "mask_route_U10");
    // Check expertise multiplicities in mixed route.
    check(table.entries[0].token_mask == 0x1u && table.entries[1].token_mask == 0x3u &&
              table.entries[2].token_mask == 0x7u &&
              table.entries[3].token_mask == 0xFu,
          "mask_route_multiplicities");

    std::vector<float> mid(size_t(M) * topk * K, 0.0f);
    // Craft sparse mid with NaN, +Inf, -0, +0 and active values.
    mid[size_t(0u) * K + 0u] = 1.0f;
    mid[size_t(0u) * K + 1u] = bits_to_f32(0x7FC00000u);  // NaN -> active
    mid[size_t(0u) * K + 2u] = bits_to_f32(0x7F800000u);  // +Inf -> active
    mid[size_t(0u) * K + 3u] = -0.0f;                     // -0 -> inactive
    mid[size_t(0u) * K + 4u] = 0.0f;                      // +0 -> inactive
    mid[size_t(0u) * K + 33u] = 0.5f;                     // g=1,j=1
    mid[size_t(1u) * K + 1u] = 0.25f;                     // token1 slot0 -> expert1
    const uint32_t G = K / 32u;
    std::vector<uint32_t> masks(G, 0u);
    std::vector<uint16_t> counts(32u, 0u);
    std::vector<uint8_t> glists(32u * G, 0u);
    // Entry 0: expert 0 token0 slot0.
    check(build_entry_masks_lists_host(mid.data(), table.entries[0], M, K, topk, E,
                                       w.force.data() + 0u * G, masks.data(),
                                       counts.data(), glists.data()) == kErrNone,
          "mask_build_entry0_ok");
    check(masks[0] == ((1u << 0u) | (1u << 1u) | (1u << 2u)), "mask_bits_nan_inf_active");
    check(masks[1] == (1u << 1u), "mask_group1_bit1");
    check((masks[0] & (1u << 3u)) == 0u && (masks[0] & (1u << 4u)) == 0u,
          "mask_signed_zero_inactive");
    check(counts[0] == 1u && counts[1] == 2u && counts[2] == 1u && counts[3] == 0u,
          "mask_counts_j");
    check(glists[0] == 0u && glists[1u * G + 0u] == 0u && glists[1u * G + 1u] == 1u &&
              glists[2u * G + 0u] == 0u,
          "mask_glists_sorted");

    // Force mask injection: force bit for neuron j=5 in g=0 must appear even
    // when mid is zero.
    std::vector<uint32_t> force(G, 0u);
    force[0] = (1u << 5u);
    check(build_entry_masks_lists_host(mid.data(), table.entries[0], M, K, topk, E,
                                       force.data(), masks.data(), counts.data(),
                                       glists.data()) == kErrNone,
          "mask_build_force_ok");
    check(masks[0] == ((1u << 0u) | (1u << 1u) | (1u << 2u) | (1u << 5u)) &&
              counts[5] == 1u && glists[5u * G + 0u] == 0u,
          "mask_force_injected");

    // Entry 1 (expert 1, tokens 0 and 1): token0 slot1 -> row 1 (k=1 active),
    // token1 slot0 -> row 4 (all zero). Union keeps k=1 active.
    check(build_entry_masks_lists_host(mid.data(), table.entries[1], M, K, topk, E,
                                       w.force.data() + 1u * G, masks.data(),
                                       counts.data(), glists.data()) == kErrNone,
          "mask_build_entry1_ok");
    check(masks[0] == (1u << 1u) && counts[1] == 1u, "mask_union_tokens");

    // Sentinel entry produces zero lists.
    CompactRouteEntry sent{};
    sent.expert_id = kNoExpert;
    check(build_entry_masks_lists_host(mid.data(), sent, M, K, topk, E, force.data(),
                                       masks.data(), counts.data(), glists.data()) ==
              kErrNone,
          "mask_sentinel_ok");
    bool sent_zero = true;
    for (uint32_t g = 0u; g < G; ++g)
        if (masks[g] != 0u) sent_zero = false;
    for (uint32_t j = 0u; j < 32u; ++j)
        if (counts[j] != 0u) sent_zero = false;
    check(sent_zero, "mask_sentinel_zero");
}

void test_zero_rate_sweep() {
    const uint32_t N = 128u, K = 128u, E = 10u;
    PackedWeights w;
    build_packed_weights(w, N, K, E, 0xDDD4ull);
    uint32_t M = 0u, topk = 0u, Eroute = 0u;
    std::vector<int32_t> ids;
    make_mixed_route(M, topk, Eroute, ids);
    CompactRouteTable table{};
    const uint32_t U = build_table(ids, M, topk, Eroute, table);
    const double svals[7] = {0.0, 0.5, 0.7, 0.85, 0.9, 0.95, 1.0};
    for (uint32_t si = 0u; si < 7u; ++si) {
        const double s = svals[si];
        std::vector<float> mid;
        make_mid_zero_rate(mid, M * topk, K, s, 0xE000ull + si);
        // Verify exact per-row zero counts from the generator.
        const uint32_t zeros_target = uint32_t(s * double(K) + 0.5);
        bool exact = true;
        for (uint32_t r = 0u; r < M * topk; ++r) {
            uint32_t zc = 0u;
            for (uint32_t k = 0u; k < K; ++k)
                if (mid[size_t(r) * K + k] == 0.0f) ++zc;
            if (zc != zeros_target) exact = false;
        }
        check(exact, "sweep_exact_zero_count");
        const ParityResult pr = run_parity(w, mid, table, U, M, topk);
        if (s == 1.0) {
            check(pr.retries == 0u, "sweep_s100_no_retries");
        }
        check(pr.dense_err == 0u && pr.gated_err == 0u, "sweep_err_zero");
        check(pr.diffs == 0u, "sweep_bit_exact_parity");
        // Compaction check on a C=1 entry: entry 4 is expert 4 = token1 slot3 (row 7).
        const uint32_t G = K / 32u;
        std::vector<uint32_t> masks(G, 0u);
        std::vector<uint16_t> counts(32u, 0u);
        std::vector<uint8_t> glists(32u * G, 0u);
        check(build_entry_masks_lists_host(mid.data(), table.entries[4], M, K, topk, E,
                                           w.force.data() + 4u * G, masks.data(),
                                           counts.data(), glists.data()) == kErrNone,
              "sweep_c1_build_ok");
        uint32_t list_total = 0u;
        for (uint32_t j = 0u; j < 32u; ++j) list_total += uint32_t(counts[j]);
        uint32_t mid_active = 0u;
        const uint32_t row7 = 1u * topk + 3u;
        for (uint32_t k = 0u; k < K; ++k)
            if (mid[size_t(row7) * K + k] != 0.0f) ++mid_active;
        check(list_total == mid_active, "sweep_c1_list_equals_mid_active");
        if (s > 0.0 && s < 1.0) check(list_total < K, "sweep_c1_skips_neurons");
    }
}

void test_c1_to_c4_tokens() {
    const uint32_t N = 96u, K = 96u, E = 10u;
    PackedWeights w;
    build_packed_weights(w, N, K, E, 0xEEE5ull);
    uint32_t M = 0u, topk = 0u, Eroute = 0u;
    std::vector<int32_t> ids;
    make_mixed_route(M, topk, Eroute, ids);
    CompactRouteTable table{};
    const uint32_t U = build_table(ids, M, topk, Eroute, table);
    check(U == 10u, "c14_route_U");
    // Count entries with each C.
    uint32_t hist[5] = {0, 0, 0, 0, 0};
    for (uint32_t z = 0u; z < U; ++z) {
        const uint32_t mask = uint32_t(table.entries[z].token_mask);
        uint32_t c = 0u;
        for (uint32_t m = 0u; m < M; ++m)
            if ((mask & (1u << m)) != 0u) ++c;
        if (c < 5u) ++hist[c];
    }
    check(hist[1] == 7u && hist[2] == 1u && hist[3] == 1u && hist[4] == 1u,
          "c14_route_histogram");
    // Cross-token union: token 0 zero at k while token 1 nonzero -> neuron active.
    std::vector<float> mid(size_t(M) * topk * K, 0.0f);
    mid[size_t(0u) * K + 10u] = 0.0f;
    mid[size_t(1u) * K + 10u] = 0.75f;  // row 4 = token1 slot0 (expert 1)
    // Entry 1 covers token 0 (slot 1 -> row 1) and token 1 (slot 0 -> row 4).
    const uint32_t G = K / 32u;
    std::vector<uint32_t> masks(G, 0u);
    std::vector<uint16_t> counts(32u, 0u);
    std::vector<uint8_t> glists(32u * G, 0u);
    check(build_entry_masks_lists_host(mid.data(), table.entries[1], M, K, topk, E,
                                       w.force.data() + 1u * G, masks.data(),
                                       counts.data(), glists.data()) == kErrNone,
          "c14_union_build_ok");
    check(masks[0] == (1u << 10u) && counts[10] == 1u, "c14_union_token_nonzero_kept");

    std::vector<float> mid2;
    make_mid_zero_rate(mid2, M * topk, K, 0.85, 0xEEE6ull);
    const ParityResult pr = run_parity(w, mid2, table, U, M, topk);
    check(pr.dense_err == 0u && pr.gated_err == 0u && pr.diffs == 0u,
          "c14_bit_exact_parity");
}

void test_nonfinite_propagation() {
    // (a) E8M0 0xFF weight scale with zero mid: force mask must keep neuron active.
    {
        const uint32_t N = 64u, K = 64u;
        PackedWeights w;
        build_packed_weights(w, N, K, 1u, 0xF001ull);
        const uint32_t G = w.G;
        w.scales[size_t(4u) * G + 1u] = 0xFFu;
        pack_w2_neuron_major(w.scales.data(), w.nibbles.data(), N, K, w.nm_nibbles.data(),
                             w.nm_scales.data(), w.force.data());
        check(w.force[1] == 0xFFFFFFFFu, "nonfinite_ff_force_all32");
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0};
        const uint32_t U = build_table(ids, 1u, 1u, 1u, table);
        std::vector<float> mid(size_t(K), 0.0f);
        const ParityResult pr = run_parity(w, mid, table, U, 1u, 1u);
        check(pr.dense_err == pr.gated_err, "nonfinite_ff_err_equal");
        check((pr.dense_err & (kErrScaleNaN | kErrNonFiniteCompute)) ==
                  (kErrScaleNaN | kErrNonFiniteCompute),
              "nonfinite_ff_err_bits");
        check(pr.diffs == 0u, "nonfinite_ff_bit_parity");
    }
    // (b) E8M0 0xFE + nibble 7 (Inf weight) with zero mid.
    {
        const uint32_t N = 64u, K = 64u;
        PackedWeights w;
        build_packed_weights(w, N, K, 1u, 0xF002ull);
        const uint32_t G = w.G;
        const size_t blk_off = (size_t(6u) * G + 0u) * 16u;
        w.scales[size_t(6u) * G + 0u] = 0xFEu;
        for (uint32_t b = 0u; b < 16u; ++b) w.nibbles[blk_off + b] = 0x11u;
        w.nibbles[blk_off + 3u] = 0x71u;  // j=7 = 7 (6.0 * 2^127 -> +Inf)
        pack_w2_neuron_major(w.scales.data(), w.nibbles.data(), N, K, w.nm_nibbles.data(),
                             w.nm_scales.data(), w.force.data());
        check(w.force[0] == (1u << 7u), "nonfinite_fe_force_bit7");
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0};
        const uint32_t U = build_table(ids, 1u, 1u, 1u, table);
        std::vector<float> mid(size_t(K), 0.0f);
        const ParityResult pr = run_parity(w, mid, table, U, 1u, 1u);
        check(pr.dense_err == pr.gated_err && pr.dense_err != 0u,
              "nonfinite_inf_err_equal");
        check((pr.dense_err & kErrNonFiniteCompute) != 0u, "nonfinite_inf_err_bit");
        check(pr.diffs == 0u, "nonfinite_inf_bit_parity");
    }
    // (c) NaN activation (NaN != 0 -> active, never skipped).
    {
        const uint32_t N = 64u, K = 64u;
        PackedWeights w;
        build_packed_weights(w, N, K, 1u, 0xF003ull);
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0};
        const uint32_t U = build_table(ids, 1u, 1u, 1u, table);
        std::vector<float> mid(size_t(K), 0.0f);
        mid[5u] = bits_to_f32(0x7FC00000u);
        const ParityResult pr = run_parity(w, mid, table, U, 1u, 1u);
        check(pr.dense_err == pr.gated_err, "nonfinite_nan_act_err_equal");
        check((pr.dense_err & (kErrNonFiniteInput | kErrNonFiniteCompute)) ==
                  (kErrNonFiniteInput | kErrNonFiniteCompute),
              "nonfinite_nan_act_err_bits");
        check(pr.diffs == 0u, "nonfinite_nan_act_bit_parity");
    }
    // (d) +Inf activation.
    {
        const uint32_t N = 64u, K = 64u;
        PackedWeights w;
        build_packed_weights(w, N, K, 1u, 0xF004ull);
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0};
        const uint32_t U = build_table(ids, 1u, 1u, 1u, table);
        std::vector<float> mid(size_t(K), 0.0f);
        mid[33u] = bits_to_f32(0x7F800000u);
        const ParityResult pr = run_parity(w, mid, table, U, 1u, 1u);
        check(pr.dense_err == pr.gated_err, "nonfinite_inf_act_err_equal");
        check((pr.dense_err & (kErrNonFiniteInput | kErrNonFiniteCompute)) != 0u,
              "nonfinite_inf_act_err_bits");
        check(pr.diffs == 0u, "nonfinite_inf_act_bit_parity");
    }
}

void test_signed_zero_corners() {
    // (a) All +0 / all -0 mid -> dense and gated both +0 (0 diffs, no retries).
    for (uint32_t variant = 0u; variant < 3u; ++variant) {
        const uint32_t N = 64u, K = 64u;
        PackedWeights w;
        build_packed_weights(w, N, K, 1u, 0xA0B0ull + variant);
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0};
        const uint32_t U = build_table(ids, 1u, 1u, 1u, table);
        std::vector<float> mid(size_t(K), 0.0f);
        if (variant == 1u)
            for (uint32_t k = 0u; k < K; ++k) mid[k] = -0.0f;
        if (variant == 2u)
            for (uint32_t k = 0u; k < K; ++k) mid[k] = (k & 1u) ? -0.0f : 0.0f;
        const ParityResult pr = run_parity(w, mid, table, U, 1u, 1u);
        check(pr.dense_err == 0u && pr.gated_err == 0u && pr.diffs == 0u &&
                  pr.retries == 0u,
              "signed_zero_all_zero_parity");
        std::vector<float> out(size_t(N), 0.0f);
        const uint32_t ge = run_w2_gated_host(
            mid.data(), w.nm_nibbles.data(), w.nm_scales.data(), w.force.data(), table, U,
            1u, N, K, 1u, 1u, out.data());
        bool all_pos_zero = (ge == 0u);
        for (float v : out)
            if (f32_to_bits(v) != 0u) all_pos_zero = false;
        check(all_pos_zero, "signed_zero_outputs_plus0");
    }

    // (b) Negative-underflow to -0 with trailing skipped positive weight:
    // dense lane0: fma(-2^-127, 2^-30, +0) = -0, then fma(+1, +0, -0) = +0.
    // Gated fast leaf gives -0 and must replay dense g-order to +0.
    {
        const uint32_t N = 32u, K = 64u;
        PackedWeights w;
        build_packed_weights(w, N, K, 1u, 0xB0C0ull);
        const uint32_t G = w.G;  // 2
        // Make row n=0, g=0 scale e=1 (2^-126); row 0 g=1 scale e=127 (1.0).
        w.scales[size_t(0u) * G + 0u] = 1u;
        w.scales[size_t(0u) * G + 1u] = 127u;
        // Zero out block nibbles for row 0 then set j=0 nibble = 9 (-0.5) in g=0
        // and nibble = 2 (+1.0) in g=1.
        const size_t b0 = (size_t(0u) * G + 0u) * 16u;
        const size_t b1 = (size_t(0u) * G + 1u) * 16u;
        for (uint32_t b = 0u; b < 16u; ++b) {
            w.nibbles[b0 + b] = 0x00u;
            w.nibbles[b1 + b] = 0x00u;
        }
        // j=0 -> byte 0 low nibble.
        w.nibbles[b0 + 0u] = 0x09u;
        w.nibbles[b1 + 0u] = 0x02u;
        pack_w2_neuron_major(w.scales.data(), w.nibbles.data(), N, K, w.nm_nibbles.data(),
                             w.nm_scales.data(), w.force.data());
        const uint32_t under_bits =
            f32_to_bits(strict_f32_fma(-0x1p-127f, 0x1p-30f, 0.0f));
        check(under_bits == 0x80000000u, "signed_zero_underflow_is_neg0");
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0};
        const uint32_t U = build_table(ids, 1u, 1u, 1u, table);
        std::vector<float> mid(size_t(K), 0.0f);
        mid[0u] = 0x1p-30f;
        const ParityResult pr = run_parity(w, mid, table, U, 1u, 1u);
        check(pr.retries > 0u, "signed_zero_replay_triggered");
        check(pr.dense_err == 0u && pr.gated_err == 0u && pr.diffs == 0u,
              "signed_zero_underflow_cleared_parity");
    }

    // (c) All 32 lanes -0 -> dense tree yields -0.0f output; gated replay matches.
    {
        const uint32_t N = 32u, K = 32u;
        PackedWeights w;
        build_packed_weights(w, N, K, 1u, 0xC0D0ull);
        w.scales.assign(size_t(N) * 1u, 1u);  // e=1 -> 2^-126
        // Every nibble 9 -> -0.5 * 2^-126 = -2^-127.
        for (uint32_t n = 0u; n < N; ++n) {
            for (uint32_t b = 0u; b < 16u; ++b) w.nibbles[size_t(n) * 16u + b] = 0x99u;
        }
        pack_w2_neuron_major(w.scales.data(), w.nibbles.data(), N, K, w.nm_nibbles.data(),
                             w.nm_scales.data(), w.force.data());
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0};
        const uint32_t U = build_table(ids, 1u, 1u, 1u, table);
        std::vector<float> mid(size_t(K), 0x1p-30f);
        const ParityResult pr = run_parity(w, mid, table, U, 1u, 1u);
        check(pr.retries > 0u, "signed_zero_all_lanes_replay");
        check(pr.dense_err == 0u && pr.gated_err == 0u && pr.diffs == 0u,
              "signed_zero_all_lanes_parity");
        std::vector<float> out(size_t(N), 0.0f);
        const uint32_t ge = run_w2_gated_host(
            mid.data(), w.nm_nibbles.data(), w.nm_scales.data(), w.force.data(), table, U,
            1u, N, K, 1u, 1u, out.data());
        bool all_neg_zero = (ge == 0u);
        for (float v : out)
            if (f32_to_bits(v) != 0x80000000u) all_neg_zero = false;
        check(all_neg_zero, "signed_zero_all_lanes_output_neg0");
    }

    // (d) Mixed signed zeros with active values -> 0 diffs.
    {
        const uint32_t N = 64u, K = 128u;
        PackedWeights w;
        build_packed_weights(w, N, K, 1u, 0xD0E0ull);
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0};
        const uint32_t U = build_table(ids, 1u, 1u, 1u, table);
        std::vector<float> mid(size_t(K), 0.0f);
        for (uint32_t k = 0u; k < K; ++k) {
            if ((k % 5u) == 0u) mid[k] = 0.5f;
            else if ((k % 5u) == 1u) mid[k] = -0.0f;
            else if ((k % 5u) == 2u) mid[k] = 0.0f;
        }
        const ParityResult pr = run_parity(w, mid, table, U, 1u, 1u);
        check(pr.dense_err == 0u && pr.gated_err == 0u && pr.diffs == 0u,
              "signed_zero_mixed_parity");
    }
}

void test_negative_controls() {
    // (a) Dropping an active neuron from the compact list must fail parity.
    {
        const uint32_t N = 64u, K = 128u;
        PackedWeights w;
        build_packed_weights(w, N, K, 1u, 0xE0F0ull);
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0};
        const uint32_t U = build_table(ids, 1u, 1u, 1u, table);
        std::vector<float> mid(size_t(K), 0.0f);
        for (uint32_t k = 0u; k < K; ++k)
            if ((k % 3u) == 0u) mid[k] = 0.5f + float(k % 7u) * 0.125f;
        const float sentinel = bits_to_f32(0x4640E400u);
        std::vector<float> dense_out(size_t(N), sentinel);
        const uint32_t de = run_w2_dense_host(mid.data(), w.scales.data(), w.nibbles.data(),
                                              table, U, 1u, N, K, 1u, 1u,
                                              dense_out.data());
        const uint32_t G = w.G;
        std::vector<uint32_t> masks(G, 0u);
        std::vector<uint16_t> counts(32u, 0u);
        std::vector<uint8_t> glists(32u * G, 0u);
        check(build_entry_masks_lists_host(mid.data(), table.entries[0], 1u, K, 1u, 1u,
                                           w.force.data(), masks.data(), counts.data(),
                                           glists.data()) == kErrNone,
              "neg_drop_build_ok");
        std::vector<float> good_out(size_t(N), sentinel);
        uint32_t run_err = run_w2_gated_with_lists_host(
            mid.data(), w.nm_nibbles.data(), w.nm_scales.data(), table, U, 1u, N, K, 1u,
            1u, counts.data(), glists.data(), good_out.data());
        check(de == 0u && run_err == 0u && bit_diffs(dense_out, good_out) == 0u,
              "neg_drop_baseline_parity");
        // Find first non-empty leaf list and drop its first g entry.
        uint32_t drop_j = 32u;
        uint32_t drop_g = 0u;
        for (uint32_t j = 0u; j < 32u; ++j) {
            if (counts[j] > 0u) {
                drop_j = j;
                drop_g = glists[size_t(j) * G];
                break;
            }
        }
        check(drop_j < 32u, "neg_drop_found_j");
        // Ensure the dropped neuron has nonzero mid so its contribution is real.
        const uint32_t drop_k = drop_g * 32u + drop_j;
        check(mid[drop_k] != 0.0f, "neg_drop_active_mid");
        std::vector<uint16_t> counts_bad = counts;
        std::vector<uint8_t> glists_bad = glists;
        const uint16_t cnt = counts_bad[drop_j];
        for (uint16_t i = 0u; i + 1u < cnt; ++i)
            glists_bad[size_t(drop_j) * G + i] =
                glists_bad[size_t(drop_j) * G + i + 1u];
        counts_bad[drop_j] = uint16_t(cnt - 1u);
        std::vector<float> bad_out(size_t(N), sentinel);
        const uint32_t bad_err = run_w2_gated_with_lists_host(
            mid.data(), w.nm_nibbles.data(), w.nm_scales.data(), table, U, 1u, N, K, 1u,
            1u, counts_bad.data(), glists_bad.data(), bad_out.data());
        check(bad_err == 0u && bit_diffs(dense_out, bad_out) > 0u,
              "neg_drop_active_neuron_fails_parity");
    }

    // (b) Dropping a forced non-finite neuron skips NaN propagation -> parity fails.
    {
        const uint32_t N = 64u, K = 64u;
        PackedWeights w;
        build_packed_weights(w, N, K, 1u, 0xF0F1ull);
        const uint32_t G = w.G;
        w.scales[size_t(4u) * G + 1u] = 0xFFu;
        pack_w2_neuron_major(w.scales.data(), w.nibbles.data(), N, K, w.nm_nibbles.data(),
                             w.nm_scales.data(), w.force.data());
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0};
        const uint32_t U = build_table(ids, 1u, 1u, 1u, table);
        std::vector<float> mid(size_t(K), 0.0f);
        const float sentinel = bits_to_f32(0x4640E400u);
        std::vector<float> dense_out(size_t(N), sentinel);
        const uint32_t de = run_w2_dense_host(mid.data(), w.scales.data(), w.nibbles.data(),
                                              table, U, 1u, N, K, 1u, 1u,
                                              dense_out.data());
        std::vector<uint32_t> masks(G, 0u);
        std::vector<uint16_t> counts(32u, 0u);
        std::vector<uint8_t> glists(32u * G, 0u);
        check(build_entry_masks_lists_host(mid.data(), table.entries[0], 1u, K, 1u, 1u,
                                           w.force.data(), masks.data(), counts.data(),
                                           glists.data()) == kErrNone,
              "neg_force_build_ok");
        check(de != 0u, "neg_force_dense_err");
        std::vector<float> bad_out(size_t(N), sentinel);
        // Zero out counts (as if force mask had been dropped and mid==0 skipped all).
        for (uint32_t j = 0u; j < 32u; ++j) counts[j] = 0u;
        const uint32_t bad_err = run_w2_gated_with_lists_host(
            mid.data(), w.nm_nibbles.data(), w.nm_scales.data(), table, U, 1u, N, K, 1u,
            1u, counts.data(), glists.data(), bad_out.data());
        check(bad_err == 0u && de != bad_err && bit_diffs(dense_out, bad_out) > 0u,
              "neg_drop_force_bit_fails_parity");
    }

    // (c) Dropping an active token from a C=2 entry changes outputs.
    {
        const uint32_t N = 64u, K = 64u;
        PackedWeights w;
        build_packed_weights(w, N, K, 1u, 0xA1A2ull);
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0, 0};  // M=2, top_k=1 -> C=2
        const uint32_t U = build_table(ids, 2u, 1u, 1u, table);
        check(U == 1u && table.entries[0].token_mask == 0x3u, "neg_token_route_c2");
        std::vector<float> mid(size_t(2u) * K, 0.0f);
        for (uint32_t k = 0u; k < K; ++k) mid[k] = 0.5f;
        for (uint32_t k = 0u; k < K; ++k) mid[K + k] = 0.25f;
        const ParityResult good = run_parity(w, mid, table, U, 2u, 1u);
        check(good.diffs == 0u, "neg_token_baseline_parity");
        const float sentinel = bits_to_f32(0x4640E400u);
        std::vector<float> dense_good(size_t(2u) * N, sentinel);
        const uint32_t de = run_w2_dense_host(mid.data(), w.scales.data(),
                                              w.nibbles.data(), table, U, 2u, N, K, 1u,
                                              1u, dense_good.data());
        CompactRouteTable bad = table;
        bad.entries[0].token_mask = 0x1u;  // drop token 1
        std::vector<float> gated_bad(size_t(2u) * N, sentinel);
        const uint32_t ge = run_w2_gated_host(
            mid.data(), w.nm_nibbles.data(), w.nm_scales.data(), w.force.data(), bad, U,
            2u, N, K, 1u, 1u, gated_bad.data());
        check(de == 0u && ge == 0u && bit_diffs(dense_good, gated_bad) > 0u,
              "neg_drop_token_fails_parity");
    }

    // (d) Tree-reassociation negative control: left-to-right differs from the
    // exact 16,8,4,2,1 lane-tree on the witness (1.0 + 2^-24 + 2^-24).
    {
        float lanes[32] = {};
        lanes[0] = 1.0f;
        lanes[1] = 0x1p-24f;
        lanes[17] = 0x1p-24f;
        const float tree = tree_reduce32_host(lanes);
        float lr = 0.0f;
        for (uint32_t i = 0u; i < 32u; ++i) lr = strict_f32_add(lr, lanes[i]);
        check(f32_to_bits(tree) != f32_to_bits(lr), "neg_tree_reassociation_differs");
        check(f32_to_bits(tree) == f32_to_bits(1.0f + 0x1p-23f),
              "neg_tree_witness_value");
    }

    // (e) Compacted-corrupted g_list (wrong g) changes outputs.
    {
        const uint32_t N = 64u, K = 128u;
        PackedWeights w;
        build_packed_weights(w, N, K, 1u, 0xB2B3ull);
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0};
        const uint32_t U = build_table(ids, 1u, 1u, 1u, table);
        std::vector<float> mid(size_t(K), 0.0f);
        for (uint32_t k = 0u; k < K; ++k)
            if ((k & 1u) == 0u) mid[k] = 0.5f;
        const uint32_t G = w.G;  // 4
        std::vector<uint32_t> masks(G, 0u);
        std::vector<uint16_t> counts(32u, 0u);
        std::vector<uint8_t> glists(32u * G, 0u);
        check(build_entry_masks_lists_host(mid.data(), table.entries[0], 1u, K, 1u, 1u,
                                           w.force.data(), masks.data(), counts.data(),
                                           glists.data()) == kErrNone,
              "neg_glist_build_ok");
        const float sentinel = bits_to_f32(0x4640E400u);
        std::vector<float> dense_out(size_t(N), sentinel);
        const uint32_t de = run_w2_dense_host(mid.data(), w.scales.data(), w.nibbles.data(),
                                              table, U, 1u, N, K, 1u, 1u,
                                              dense_out.data());
        std::vector<float> good_out(size_t(N), sentinel);
        (void)run_w2_gated_with_lists_host(mid.data(), w.nm_nibbles.data(),
                                           w.nm_scales.data(), table, U, 1u, N, K, 1u,
                                           1u, counts.data(), glists.data(),
                                           good_out.data());
        check(de == 0u && bit_diffs(dense_out, good_out) == 0u, "neg_glist_baseline");
        std::vector<uint8_t> bad_lists = glists;
        bool mutated = false;
        for (uint32_t j = 0u; j < 32u && !mutated; ++j) {
            if (counts[j] > 1u) {
                bad_lists[size_t(j) * G] = uint8_t((glists[size_t(j) * G] + 1u) % G);
                mutated = true;
            } else if (counts[j] == 1u) {
                bad_lists[size_t(j) * G] = uint8_t((glists[size_t(j) * G] + 1u) % G);
                mutated = true;
            }
        }
        check(mutated, "neg_glist_mutated");
        std::vector<float> bad_out(size_t(N), sentinel);
        const uint32_t bad_err = run_w2_gated_with_lists_host(
            mid.data(), w.nm_nibbles.data(), w.nm_scales.data(), table, U, 1u, N, K, 1u,
            1u, counts.data(), bad_lists.data(), bad_out.data());
        check(bad_err == 0u && bit_diffs(dense_out, bad_out) > 0u,
              "neg_corrupt_glist_fails_parity");
    }
}

void test_validators() {
    check(w2_dim_error(4u, 128u, 128u, 10u, 512u) == kErrNone, "dim_valid");
    check(w2_dim_error(0u, 128u, 128u, 10u, 512u) != kErrNone, "dim_m0");
    check(w2_dim_error(5u, 128u, 128u, 10u, 512u) != kErrNone, "dim_m5");
    check(w2_dim_error(4u, 127u, 128u, 10u, 512u) != kErrNone, "dim_n_not32");
    check(w2_dim_error(4u, 128u, 127u, 10u, 512u) != kErrNone, "dim_k_not32");
    check(w2_dim_error(4u, 128u, 8224u, 10u, 512u) != kErrNone, "dim_k_too_large");
    check(w2_dim_error(4u, 128u, 128u, 0u, 512u) != kErrNone, "dim_topk0");
    check(w2_dim_error(4u, 128u, 128u, 11u, 512u) != kErrNone, "dim_topk11");
    check(w2_dim_error(4u, 128u, 128u, 10u, 0u) != kErrNone, "dim_e0");
    check(w2_dim_error(4u, 128u, 128u, 10u, 65535u) != kErrNone, "dim_e65535");

    alignas(16) uint8_t pbuf[64] = {};
    alignas(8) CompactRouteTable rt{};
    alignas(4) uint32_t ibuf[8] = {};
    alignas(4) float fbuf[8] = {};
    check(!w2_dense_bad_launch(fbuf, pbuf, &rt, fbuf, ibuf, 128u, 1u, 1u, 32u, 1u, 1u,
                               128u),
          "validators_dense_ok");
    check(w2_dense_bad_launch(fbuf, pbuf, &rt, fbuf, ibuf, 64u, 1u, 1u, 32u, 1u, 1u,
                              128u),
          "validators_dense_bad_block");
    check(w2_dense_bad_launch(fbuf, pbuf, &rt, fbuf, ibuf, 128u, 1u, 1u, 31u, 1u, 1u,
                              128u),
          "validators_dense_bad_grid");
    check(w2_dense_bad_launch(reinterpret_cast<const uint8_t*>(fbuf) + 1, pbuf, &rt, fbuf,
                              ibuf, 128u, 1u, 1u, 32u, 1u, 1u, 128u),
          "validators_dense_misaligned_mid");
    check(w2_dense_bad_launch(fbuf, pbuf + 1, &rt, fbuf, ibuf, 128u, 1u, 1u, 32u, 1u,
                              1u, 128u),
          "validators_dense_misaligned_panel");
    alignas(2) uint16_t cbuf[8] = {};
    check(!w2_gated_bad_launch(fbuf, pbuf, pbuf, &rt, cbuf, pbuf, fbuf, ibuf, 128u, 1u,
                               1u, 1u, 1u, 1u, 128u),
          "validators_gated_ok");
    check(w2_gated_bad_launch(fbuf, nullptr, pbuf, &rt, cbuf, pbuf, fbuf, ibuf, 128u, 1u,
                              1u, 1u, 1u, 1u, 128u),
          "validators_gated_null_nibbles");
    check(w2_gated_bad_launch(fbuf, pbuf, pbuf, &rt,
                              reinterpret_cast<const uint8_t*>(cbuf) + 1, pbuf, fbuf,
                              ibuf, 128u, 1u, 1u, 1u, 1u, 1u, 128u),
          "validators_gated_misaligned_counts");
    check(!bitmask_build_bad_launch(fbuf, ibuf, &rt, ibuf, cbuf, pbuf, ibuf, 128u, 1u,
                                    1u, 3u, 1u, 1u, 10u),
          "validators_build_ok");
    check(bitmask_build_bad_launch(fbuf, ibuf, &rt, ibuf, cbuf, pbuf, ibuf, 128u, 1u, 1u,
                                   2u, 1u, 1u, 10u),
          "validators_build_bad_grid");

    CompactRouteEntry e{};
    e.expert_id = kNoExpert;
    check(route_entry_error(e, 4u, 10u, 512u) == kErrNone, "route_sentinel_clean");
    e.token_mask = 1u;
    check(route_entry_error(e, 4u, 10u, 512u) != kErrNone, "route_sentinel_dirty");
    e = CompactRouteEntry{};
    e.expert_id = 0u;
    e.token_mask = 1u;
    e.slot_indices[0] = 0u;
    check(route_entry_error(e, 4u, 10u, 512u) == kErrNone, "route_valid");
    e.reserved = 1u;
    check(route_entry_error(e, 4u, 10u, 512u) != kErrNone, "route_reserved");
    e.reserved = 0u;
    e.expert_id = 512u;
    check(route_entry_error(e, 4u, 10u, 512u) != kErrNone, "route_oob");
    e.expert_id = 0u;
    e.token_mask = 0u;
    check(route_entry_error(e, 4u, 10u, 512u) != kErrNone, "route_mask0");
    e.token_mask = 0x10u;
    check(route_entry_error(e, 1u, 10u, 512u) != kErrNone, "route_mask_beyond_m");
    e.token_mask = 1u;
    e.slot_indices[0] = 10u;
    check(route_entry_error(e, 4u, 10u, 512u) != kErrNone, "route_slot_oob");

    // Compact table duplicate within same token fails closed, -1 padding skipped.
    CompactRouteTable t{};
    uint32_t U = 0u;
    const int32_t dup_ids[4] = {0, 0, -1, 1};
    check(compact_route_table_impl(dup_ids, 2u, 2u, 4u, &t, &U) ==
              (kErrRouteDuplicate | kErrNone),
          "compact_duplicate_flag");
    check(U == 2u && t.entries[0].expert_id == 0u && t.entries[0].token_mask == 0x1u &&
              t.entries[1].expert_id == 1u && t.entries[1].token_mask == 0x2u,
          "compact_duplicate_first_kept");
    CompactRouteTable t2{};
    const int32_t oob_ids[2] = {4, -1};
    check(compact_route_table_impl(oob_ids, 1u, 2u, 4u, &t2, &U) == kErrExpertOob &&
              U == 0u,
          "compact_oob_flag");
}

void test_full_flash_geometry() {
    // rank0 (K=2400, G=75): C=4 single expert at s=0.90.
    {
        const uint32_t N = kFlashExpertLatent, K = kFlashRankNeurons[0];
        PackedWeights w;
        build_packed_weights(w, N, K, 1u, 0xF1F1ull);
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0, 0, 0, 0};  // M=4, top_k=1 -> C=4
        const uint32_t U = build_table(ids, 4u, 1u, 1u, table);
        check(U == 1u && table.entries[0].token_mask == 0xFu, "full_rank0_c4_route");
        std::vector<float> mid;
        make_mid_zero_rate(mid, 4u, K, 0.90, 0xF1F2ull);
        const ParityResult pr = run_parity(w, mid, table, U, 4u, 1u);
        check(pr.dense_err == 0u && pr.gated_err == 0u && pr.diffs == 0u,
              "full_rank0_c4_s090_parity");
    }
    // rank0 (K=2400, G=75): 4 C=1 experts at s=0.85.
    {
        const uint32_t N = kFlashExpertLatent, K = kFlashRankNeurons[0];
        PackedWeights w;
        build_packed_weights(w, N, K, 4u, 0xF2F1ull);
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0, 1, 2, 3};  // M=1, top_k=4 -> four C=1
        const uint32_t U = build_table(ids, 1u, 4u, 4u, table);
        check(U == 4u, "full_rank0_c1_route");
        for (uint32_t z = 0u; z < U; ++z)
            check(table.entries[z].token_mask == 0x1u, "full_rank0_c1_mask");
        std::vector<float> mid;
        make_mid_zero_rate(mid, 4u, K, 0.85, 0xF2F2ull);
        const ParityResult pr = run_parity(w, mid, table, U, 1u, 4u);
        check(pr.dense_err == 0u && pr.gated_err == 0u && pr.diffs == 0u,
              "full_rank0_c1_s085_parity");
    }
    // rank2 (K=2368, G=74): two C=2 experts at s=0.85.
    {
        const uint32_t N = kFlashExpertLatent, K = kFlashRankNeurons[2];
        PackedWeights w;
        build_packed_weights(w, N, K, 2u, 0xF3F1ull);
        CompactRouteTable table{};
        const std::vector<int32_t> ids = {0, 1, 0, 1};  // M=2, top_k=2 -> C=2 each
        const uint32_t U = build_table(ids, 2u, 2u, 2u, table);
        check(U == 2u && table.entries[0].token_mask == 0x3u &&
                  table.entries[1].token_mask == 0x3u,
              "full_rank2_c2_route");
        std::vector<float> mid;
        make_mid_zero_rate(mid, 4u, K, 0.85, 0xF3F2ull);
        const ParityResult pr = run_parity(w, mid, table, U, 2u, 2u);
        check(pr.dense_err == 0u && pr.gated_err == 0u && pr.diffs == 0u,
              "full_rank2_c2_s085_parity");
    }
}

void print_byte_table() {
    const uint32_t N = kFlashExpertLatent;
    const uint32_t K = kFlashRankNeurons[0];
    const uint32_t G = K / kMxfp4Block;
    const double dense = double(dense_w2_bytes(N, K));
    const double svals[6] = {0.0, 0.5, 0.7, 0.85, 0.9, 0.95};
    std::printf("BYTE_MODEL_BEGIN rank0 N=%u K=%u G=%u dense=%llu\n", N, K, G,
                static_cast<unsigned long long>(dense_w2_bytes(N, K)));
    std::printf("s,C1_act_neurons,C1_weight_bytes,C1_reduction_pct,C1_with_meta_bytes,"
                "M4mix_weight_bytes,M4mix_reduction_pct\n");
    bool monotonic = true;
    double prev = 1e30;
    for (uint32_t si = 0u; si < 6u; ++si) {
        const double s = svals[si];
        auto bytes_for = [&](uint32_t C) -> double {
            const double act_n = 1.0 - std::pow(s, double(C));
            const double act_g = 1.0 - std::pow(s, double(32u * C));
            return double(K) * act_n * double(N / 2u) +
                   double(G) * act_g * double(N);
        };
        const double c1 = bytes_for(1u);
        const double c2 = bytes_for(2u);
        // U=36 M=4 fixture: 32 entries C=1 + 4 entries C=2.
        const double mix = (32.0 * c1 + 4.0 * c2) / 36.0;
        const double c1_meta = c1 + 64.0 + double(K) * (1.0 - s) + 4.0 * double(G);
        std::printf("%.2f,%.2f,%.1f,%.2f,%.1f,%.1f,%.2f\n", s, double(K) * (1.0 - s), c1,
                    (1.0 - c1 / dense) * 100.0, c1_meta, mix,
                    (1.0 - mix / dense) * 100.0);
        if (c1 > prev) monotonic = false;
        prev = c1;
    }
    std::printf("BYTE_MODEL_END\n");
    check(monotonic, "byte_model_monotonic");
    check(dense_w2_bytes(N, K) == nm_total_bytes(N, K), "byte_model_total_equal");
    // s=0 -> all bytes; s=1 -> zero weights.
    check(double(K) * 1.0 * double(N / 2u) + double(G) * 1.0 * double(N) == dense,
          "byte_model_s0_dense");
    const double s1 = 1.0;
    const double zero_w = double(K) * (1.0 - std::pow(s1, 1.0)) * double(N / 2u) +
                          double(G) * (1.0 - std::pow(s1, 32.0)) * double(N);
    check(zero_w == 0.0, "byte_model_s1_zero");
}

}  // namespace

int main() {
    test_geometry_and_abi();
    test_decode_primitives();
    test_pack_and_force();
    test_mask_build();
    test_zero_rate_sweep();
    test_c1_to_c4_tokens();
    test_nonfinite_propagation();
    test_signed_zero_corners();
    test_negative_controls();
    test_validators();
    test_full_flash_geometry();
    print_byte_table();
    std::printf("RELU2W2_TEST checks=%u fails=%u verdict=%s\n", g_checks, g_fails,
                g_fails == 0u ? "PASS" : "FAIL");
    return g_fails == 0u ? 0 : 1;
}
