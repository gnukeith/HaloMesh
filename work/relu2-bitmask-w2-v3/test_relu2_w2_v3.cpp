// Host tests for relu2_w2_v3_spec.hpp. No HIP runtime is used.
//
// Build/run examples are in run.sh (GCC, Clang, and Clang ASan/UBSan).

#include "relu2_w2_v3_spec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace relu2w2;

namespace {

int g_failures = 0;

void fail(const char* file, int line, const char* what) {
    std::fprintf(stderr, "TEST_FAIL %s:%d %s\n", file, line, what);
    ++g_failures;
}

#define CHECK(cond)                                       \
    do {                                                  \
        if (!(cond)) fail(__FILE__, __LINE__, #cond);     \
    } while (0)

struct AlignedBytes {
    uint8_t* p = nullptr;
    size_t n = 0u;
    explicit AlignedBytes(size_t bytes, size_t align = 64u) {
        const size_t a = (align == 0u) ? 64u : align;
        n = ((bytes + a - 1u) / a) * a;
        if (n == 0u) n = a;
        void* raw = std::aligned_alloc(a, n);
        if (raw == nullptr) std::abort();
        std::memset(raw, 0, n);
        p = static_cast<uint8_t*>(raw);
    }
    ~AlignedBytes() { std::free(p); }
    AlignedBytes(const AlignedBytes&) = delete;
    AlignedBytes& operator=(const AlignedBytes&) = delete;
};

uint64_t sm64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

void set_dense_block_nibble(uint8_t blk[16], uint32_t j, uint8_t nib) {
    const uint32_t idx = dense_nibble_byte_index(j);
    const uint32_t sh = dense_nibble_shift(j);
    const uint8_t mask = uint8_t(0x0Fu << sh);
    blk[idx] = uint8_t((uint8_t(blk[idx]) & uint8_t(~mask)) |
                       uint8_t((nib & 0x0Fu) << sh));
}

void test_weight_helpers() {
    HostWeightTable wt;
    fill_host_weight_table(wt);
    for (uint32_t sc = 0u; sc < 256u; ++sc) {
        for (uint32_t nib = 0u; nib < 16u; ++nib) {
            const float canon = wt.v[sc][nib];
            const uint32_t cbits = f32_to_bits(canon);
            CHECK(cbits == f32_to_bits(weight_from_panel(uint8_t(nib), uint8_t(sc))));
            uint32_t err = kErrNone;
            const uint32_t sbits = v3_weight_bits(nib, sc, err);
            CHECK(sbits == cbits);
            const uint32_t expect_err =
                (sc == 0xFFu ? kErrScaleNaN : 0u) |
                (sc != 0xFFu && is_nonfinite_bits(sbits) ? kErrNonFiniteCompute : 0u);
            CHECK(err == expect_err);
            if (sc >= 1u && sc <= 252u) {
                const uint32_t fbits = v3_weight_fast_bits(nib, sc);
                CHECK(fbits == cbits);
                CHECK(err == kErrNone);
            }
            if ((nib == 0u || nib == 8u) && sc != 0xFFu) {
                CHECK(cbits == 0u);
            }
        }
    }
    CHECK(is_zero_bits(0x00000000u));
    CHECK(is_zero_bits(0x80000000u));
    CHECK(is_negative_zero_bits(0x80000000u));
    CHECK(!is_negative_zero_bits(0x00000000u));
    CHECK(is_nan_bits(0x7FC00000u));
    CHECK(!is_nan_bits(0x7F800000u));
    CHECK(is_inf_bits(0x7F800000u));
    CHECK(is_nonfinite_bits(0xFF800000u));
    CHECK(!is_nonfinite_bits(0x7F7FFFFFu));
    CHECK(is_finite_f32(0.0f));
    CHECK(!is_finite_f32(bits_to_f32(0x7FC00000u)));

    // Exact tree reduction order: (s0+s16) first, then (s1+s17), etc.
    float lanes[32];
    for (uint32_t i = 0u; i < 32u; ++i) lanes[i] = float(i + 1u);
    float t[32];
    std::memcpy(t, lanes, sizeof(t));
    for (uint32_t s = 16u; s > 0u; s >>= 1u)
        for (uint32_t j = 0u; j < s; ++j) t[j] = t[j] + t[j + s];
    CHECK(f32_to_bits(tree_reduce32_host(lanes)) == f32_to_bits(t[0]));

    // Mirror kernel reduction: wave chunk 0 + chunk 1 via LDS step 16,
    // then simultaneous shfl_xor steps 8,4,2,1 with predicate p < offset.
    float lanes2[32];
    for (uint32_t i = 0u; i < 32u; ++i)
        lanes2[i] = (i % 3u == 0u) ? 100000000.0f : float(i + 1u) * 0.125f;
    float u[16];
    for (uint32_t p = 0u; p < 16u; ++p)
        u[p] = v3_add(lanes2[p], lanes2[p + 16u]);
    for (uint32_t offset = 8u; offset > 0u; offset >>= 1u) {
        float next[16];
        for (uint32_t p = 0u; p < 16u; ++p)
            next[p] = (p < offset) ? v3_add(u[p], u[p ^ offset]) : u[p];
        for (uint32_t p = 0u; p < 16u; ++p) u[p] = next[p];
    }
    CHECK(f32_to_bits(u[0]) == f32_to_bits(tree_reduce32_host(lanes2)));

    // Signed zero: +0 + -0 is +0, -0 + -0 is -0 under strict RN add.
    CHECK(f32_to_bits(v3_add(0.0f, -0.0f)) == 0x00000000u);
    CHECK(f32_to_bits(v3_add(-0.0f, -0.0f)) == 0x80000000u);

    // A finite negative product underflow can yield -0; guard relies on it.
    const float neg_zero =
        v3_fma(bits_to_f32(0x80000001u), bits_to_f32(0x00000001u), 0.0f);
    CHECK(f32_to_bits(neg_zero) == 0x80000000u);
}

void test_pack_and_validators() {
    constexpr uint32_t N = 128u;
    constexpr uint32_t K = 96u;
    constexpr uint32_t G = K / kMxfp4Block;
    constexpr uint32_t T = v3_row_tiles(N);
    const size_t nib_bytes = v3_nibble_bytes(N, K);
    const size_t scale_bytes = v3_scale_bytes(N, K);
    CHECK(v3_total_bytes(N, K) == dense_w2_bytes(N, K));
    CHECK(nib_bytes == 6144u);
    CHECK(scale_bytes == 384u);

    std::vector<uint8_t> dense_scales(size_t(N) * G);
    std::vector<uint8_t> dense_nibbles(size_t(N) * G * 16u);
    const uint8_t pat[9] = {0u, 253u, 254u, 255u, 1u, 2u, 120u, 127u, 252u};
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < G; ++g) {
            const uint8_t sc = pat[(n + 3u * g) % 9u];
            dense_scales[size_t(n) * G + g] = sc;
            uint8_t* blk = dense_nibbles.data() + (size_t(n) * G + g) * 16u;
            for (uint32_t b = 0u; b < 16u; ++b)
                blk[b] = uint8_t(sm64(0x1234u + n * 131u + g * 17u + b) & 0xFFu);
            if (g == 0u) set_dense_block_nibble(blk, 0u, 2u);
            if (g == 1u) set_dense_block_nibble(blk, 1u, 2u);
        }
    }
    AlignedBytes v3n(nib_bytes, 64u);
    AlignedBytes v3s(scale_bytes, 64u);
    AlignedBytes force(size_t(G) * 4u, 64u);
    AlignedBytes safe(size_t(G) * 32u, 64u);
    const uint32_t perr = pack_w2_v3_layout(
        dense_scales.data(), dense_nibbles.data(), N, K, v3n.p, v3s.p,
        reinterpret_cast<uint32_t*>(force.p), safe.p);
    CHECK(perr == kErrNone);
    CHECK(v3_packed_layout_error(N, K, v3n.p, v3s.p, force.p, safe.p) == kErrNone);
    CHECK(v3_packed_layout_error(N, K, nullptr, v3s.p, force.p, safe.p) != kErrNone);
    CHECK(v3_packed_layout_error(N, K, v3n.p, v3s.p, force.p, nullptr) != kErrNone);
    CHECK(v3_packed_layout_error(N + 32u, K, v3n.p, v3s.p, force.p, safe.p) ==
          kErrInvalidDim);
    CHECK(v3_packed_layout_error(N, K + 16u, v3n.p, v3s.p, force.p, safe.p) ==
          kErrInvalidDim);

    // Every 16-byte block is covered exactly once and 16-byte aligned.
    std::vector<uint8_t> seen(nib_bytes / 16u, 0u);
    for (uint32_t g = 0u; g < G; ++g) {
        for (uint32_t tile = 0u; tile < T; ++tile) {
            for (uint32_t j = 0u; j < 32u; ++j) {
                for (uint32_t half = 0u; half < 2u; ++half) {
                    const size_t off = v3_nibble_offset(N, g, tile, j, half);
                    CHECK((off % 16u) == 0u);
                    CHECK(off + 16u <= nib_bytes);
                    CHECK((off / 16u) < seen.size());
                    seen[off / 16u] = uint8_t(seen[off / 16u] + 1u);
                }
            }
        }
    }
    for (uint8_t c : seen) CHECK(c == 1u);

    // Round-trip nibbles and scales.
    HostWeightTable wt;
    fill_host_weight_table(wt);
    uint32_t roundtrip_diffs = 0u;
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < G; ++g) {
            if (v3_scale_at(v3s.p, N, g, n) != dense_scales[size_t(n) * G + g])
                ++roundtrip_diffs;
            const uint8_t* blk = dense_nibbles.data() + (size_t(n) * G + g) * 16u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                if (v3_nibble_at(v3n.p, N, g, j, n) != dense_block_nibble(blk, j))
                    ++roundtrip_diffs;
            }
        }
    }
    CHECK(roundtrip_diffs == 0u);

    // Force mask and safe threshold must match a direct manual scan.
    const uint32_t* fm = reinterpret_cast<const uint32_t*>(force.p);
    for (uint32_t g = 0u; g < G; ++g) {
        for (uint32_t j = 0u; j < 32u; ++j) {
            bool any_nonfinite = false;
            int max_min_field = 1;
            for (uint32_t n = 0u; n < N; ++n) {
                const uint8_t sc = dense_scales[size_t(n) * G + g];
                const uint8_t nib =
                    dense_block_nibble(dense_nibbles.data() +
                                           (size_t(n) * G + g) * 16u,
                                       j);
                const uint32_t wb = f32_to_bits(wt.v[sc][nib]);
                if (is_nonfinite_bits(wb)) {
                    any_nonfinite = true;
                } else if (!is_zero_bits(wb)) {
                    int e = -126;
                    const uint32_t eb = (wb & 0x7F800000u) >> 23u;
                    if (eb != 0u) {
                        e = int(eb) - 127;
                    } else {
                        const uint32_t mant = wb & 0x007FFFFFu;
                        int top = 31;
                        while (top > 0 && ((mant >> top) & 1u) == 0u) --top;
                        e = top - 149;
                    }
                    const int field = 27 - e;
                    const int clamped =
                        (field <= 1) ? 1 : ((field >= 255) ? 255 : field);
                    if (clamped > max_min_field) max_min_field = clamped;
                }
            }
            CHECK((((fm[g] >> j) & 1u) != 0u) == any_nonfinite);
            // safe field is always 1..176 for FP32 finite weights.
            CHECK(safe.p[g * 32u + j] == uint8_t(max_min_field));
            CHECK(safe.p[g * 32u + j] <= 176u);
        }
    }

    // Dimension and launch-contract checks.
    CHECK(w2_v3_dim_error(4u, N, K, 10u, 4u) == kErrNone);
    CHECK(w2_v3_dim_error(4u, N + 32u, K, 10u, 4u) == kErrInvalidDim);
    CHECK(w2_v3_dim_error(4u, N - 32u, K, 10u, 4u) == kErrInvalidDim);
    CHECK(w2_v3_dim_error(5u, N, K, 10u, 4u) == kErrInvalidDim);
    CHECK(w2_v3_dim_error(4u, N, K, 10u, 4u) == kErrNone);
    CHECK(w2_v3_dim_error(4u, N, K + 1u, 10u, 4u) == kErrInvalidDim);
    CHECK(w2_v3_dim_error(4u, N, K, 11u, 4u) == kErrInvalidDim);
    CHECK(compact_dim_error(0u, 10u, 4u) == kErrInvalidDim);

    // Builder requires float4-aligned mid.
    AlignedBytes mid_buf(64u * 4u, 64u);
    AlignedBytes route_buf(sizeof(CompactRouteTable), 64u);
    AlignedBytes masks_buf(4u * G * 4u, 64u);
    AlignedBytes counts_buf(4u * 32u * 2u, 64u);
    AlignedBytes glists_buf(4u * 32u * G, 64u);
    CHECK(!bitmask_build_v3_bad_launch(
        mid_buf.p, force.p, safe.p, route_buf.p, masks_buf.p, counts_buf.p,
        glists_buf.p, nullptr, kBuildThreads, 1u, 1u, 1u, 1u, 1u, 1u));
    CHECK(bitmask_build_v3_bad_launch(
        mid_buf.p + 4u, force.p, safe.p, route_buf.p, masks_buf.p, counts_buf.p,
        glists_buf.p, nullptr, kBuildThreads, 1u, 1u, 1u, 1u, 1u, 1u));
    CHECK(bitmask_build_v3_bad_launch(
        mid_buf.p, nullptr, safe.p, route_buf.p, masks_buf.p, counts_buf.p,
        glists_buf.p, nullptr, kBuildThreads, 1u, 1u, 1u, 1u, 1u, 1u));
}

void test_route_and_builder() {
    constexpr uint32_t M = 2u;
    constexpr uint32_t top_k = 2u;
    constexpr uint32_t num_experts = 2u;
    constexpr uint32_t K = 96u;
    constexpr uint32_t G = K / kMxfp4Block;
    const int32_t ids[4] = {0, 1, 0, 1};
    CompactRouteTable table{};
    uint32_t U = 0u;
    CHECK(compact_route_table_impl(ids, M, top_k, num_experts, &table, &U) == kErrNone);
    CHECK(U == 2u);
    CHECK(table.entries[0].expert_id == 0u);
    CHECK(table.entries[1].expert_id == 1u);
    CHECK(table.entries[0].token_mask == 0x3u);
    CHECK(table.entries[1].token_mask == 0x3u);
    for (uint32_t z = 2u; z < kMaxCompactEntries; ++z)
        CHECK(table.entries[z].expert_id == kNoExpert);
    for (uint32_t z = 0u; z < 2u; ++z)
        CHECK(route_entry_error(table.entries[z], M, top_k, num_experts) == kErrNone);

    constexpr uint32_t rows = M * top_k;
    std::vector<float> mid(size_t(rows) * K, 0.0f);
    // Expert 0 active rows 0 and 2; expert 1 active rows 1 and 3.
    mid[size_t(0) * K + 0u] = 0.5f;   // g0 j0 active
    mid[size_t(0) * K + 1u] = -0.0f;  // g0 j1 zero
    mid[size_t(2) * K + 1u] = 1.0f;   // g0 j1 active from token1
    mid[size_t(0) * K + 32u] = 2.0f;  // g1 j0 active
    // subnormal g1 j1 on token1 -> active + unsafe -> all groups for j1
    mid[size_t(2) * K + 33u] = bits_to_f32(0x00000001u);
    // force bit j2 in g2 active even with zero input
    // NaN input g2 j3 on token0 -> active + unsafe
    mid[size_t(0) * K + 67u] = bits_to_f32(0x7FC00000u);

    std::vector<uint32_t> force(G, 0u);
    force[2] = (1u << 2u);
    std::vector<uint8_t> safe(size_t(G) * 32u, 1u);
    // Make normal exponents safe except subnormal/Inf/NaN handling.
    std::vector<uint32_t> masks(G, 0u);
    std::vector<uint16_t> counts(32u, 0u);
    std::vector<uint8_t> glists(size_t(32u) * G, 0u);
    CHECK(build_entry_masks_lists_host(
              mid.data(), table.entries[0], M, K, top_k, num_experts,
              force.data(), safe.data(), masks.data(), counts.data(), glists.data()) ==
          kErrNone);
    // g0: active j0, j1; unsafe j3 (NaN) escalates to all groups too.
    CHECK(masks[0] == ((1u << 0u) | (1u << 1u) | (1u << 3u)));
    // g1: active j0, j1; unsafe j1 and j3 -> both in all groups.
    CHECK(masks[1] == ((1u << 0u) | (1u << 1u) | (1u << 3u)));
    // g2: force j2, active NaN j3, unsafe j1 and j3.
    CHECK(masks[2] == ((1u << 1u) | (1u << 2u) | (1u << 3u)));
    // Unsafe j1 and j3 must be present in every group; j0 does not leak.
    CHECK((masks[0] & ((1u << 1u) | (1u << 3u))) ==
          ((1u << 1u) | (1u << 3u)));
    CHECK((masks[2] & (1u << 0u)) == 0u);
    CHECK(counts[1] == G && counts[3] == G);
    CHECK(glists[1u * G + 0u] == 0u && glists[1u * G + 1u] == 1u &&
          glists[1u * G + 2u] == 2u);
    CHECK(glists[3u * G + 0u] == 0u && glists[3u * G + 1u] == 1u &&
          glists[3u * G + 2u] == 2u);
    CHECK(counts[0] == 2u);
    CHECK(glists[0u * G + 0u] == 0u && glists[0u * G + 1u] == 1u);
    CHECK(counts[2] == 1u && glists[2u * G + 0u] == 2u);

    // Duplicate route test returning duplicate error.
    const int32_t dup2[4] = {0, 0, 1, 1};
    CompactRouteTable t2{};
    uint32_t u2 = 0u;
    const uint32_t e2 = compact_route_table_impl(dup2, M, top_k, num_experts, &t2, &u2);
    CHECK((e2 & kErrRouteDuplicate) != 0u);
    CHECK(u2 == 2u);
}

void make_special_weights(uint32_t e, uint32_t N, uint32_t K,
                          std::vector<uint8_t>& dense_scales,
                          std::vector<uint8_t>& dense_nibbles) {
    const uint32_t G = K / kMxfp4Block;
    const uint8_t pat[9] = {0u, 253u, 254u, 255u, 1u, 2u, 120u, 127u, 252u};
    dense_scales.resize(size_t(N) * G);
    dense_nibbles.resize(size_t(N) * G * 16u);
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < G; ++g) {
            const uint8_t sc = (g < 2u) ? 127u : pat[(n + e * 3u) % 9u];
            dense_scales[size_t(n) * G + g] = sc;
            uint8_t* blk = dense_nibbles.data() + (size_t(n) * G + g) * 16u;
            for (uint32_t b = 0u; b < 16u; ++b) {
                const uint64_t r = sm64(0x5EED1234u ^ (uint64_t(e) << 40) ^
                                        (uint64_t(n) << 16) ^ (uint64_t(g) << 8) ^ b);
                blk[b] = (g == 2u) ? uint8_t(sm64(r) & 0x77u)
                                   : uint8_t(sm64(r) & 0xFFu);
            }
            if (g == 0u) set_dense_block_nibble(blk, 0u, 2u);
            if (g == 1u) set_dense_block_nibble(blk, 1u, 2u);
        }
    }
}

void test_canonical_and_gated_parity() {
    constexpr uint32_t N = 128u;
    constexpr uint32_t K = 96u;
    constexpr uint32_t G = K / kMxfp4Block;
    constexpr uint32_t M = 4u;
    constexpr uint32_t top_k = 2u;
    constexpr uint32_t VU = 2u;
    constexpr uint32_t rows = M * top_k;

    const int32_t ids[8] = {0, 1, 0, 1, 0, 1, 0, 1};
    CompactRouteTable table{};
    uint32_t U = 0u;
    CHECK(compact_route_table_impl(ids, M, top_k, VU, &table, &U) == kErrNone);
    CHECK(U == VU);

    std::vector<uint8_t> dense_scales[VU];
    std::vector<uint8_t> dense_nibbles[VU];
    std::vector<uint8_t> v3_nibbles[VU];
    std::vector<uint8_t> v3_scales[VU];
    std::vector<uint32_t> force[VU];
    std::vector<uint8_t> safe[VU];

    for (uint32_t e = 0u; e < VU; ++e) {
        make_special_weights(e, N, K, dense_scales[e], dense_nibbles[e]);
        v3_nibbles[e].resize(v3_nibble_bytes(N, K));
        v3_scales[e].resize(v3_scale_bytes(N, K));
        force[e].resize(G);
        safe[e].resize(size_t(G) * 32u);
        CHECK(pack_w2_v3_layout(dense_scales[e].data(), dense_nibbles[e].data(), N,
                                K, v3_nibbles[e].data(), v3_scales[e].data(),
                                force[e].data(), safe[e].data()) == kErrNone);
    }

    std::vector<float> mid(size_t(rows) * K, 0.0f);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t k = 0u; k < K; ++k) {
            const uint32_t g = k / kMxfp4Block;
            if (g == 2u) {
                mid[size_t(r) * K + k] = 0.5f + float((k + r) % 8u) * 0.125f;
            } else {
                const uint64_t hv = sm64(0xC0FFEEu + (uint64_t(r) << 32) + k);
                const uint32_t sel = uint32_t(hv & 3ull);
                mid[size_t(r) * K + k] =
                    (sel == 0u) ? 0.0f
                    : (sel == 1u) ? -0.0f
                                  : (0.125f + float((hv >> 8) & 15ull) * 0.0625f);
            }
        }
    }
    auto set_bits = [&](uint32_t r, uint32_t k, uint32_t bits) {
        mid[size_t(r) * K + k] = bits_to_f32(bits);
    };
    set_bits(0u, 0u, 0x7F800000u);   // +Inf
    set_bits(0u, 2u, 0x80000000u);   // -0
    set_bits(0u, 3u, 0x00000001u);   // subnormal
    set_bits(1u, 2u, 0x80000000u);
    set_bits(1u, 3u, 0x00000001u);
    set_bits(2u, 33u, 0x7FC00000u);  // canonical NaN
    set_bits(2u, 2u, 0x80000000u);
    set_bits(2u, 3u, 0x00000001u);
    set_bits(3u, 33u, 0x7FC00000u);
    set_bits(3u, 2u, 0x80000000u);
    set_bits(3u, 3u, 0x00000001u);
    for (uint32_t r = 4u; r < rows; ++r) {
        set_bits(r, 2u, 0x80000000u);
        set_bits(r, 3u, 0x00000001u);
        set_bits(r, 5u, 0x00000002u);
    }
    for (uint32_t k = 0u; k < 64u; ++k)
        mid[size_t(6u) * K + k] = (k % 3u == 0u) ? 0.5f : 0.0f;

    HostWeightTable wt;
    fill_host_weight_table(wt);
    const size_t out_elems = size_t(rows) * N;
    std::vector<float> canon(out_elems, 0.0f);
    std::vector<float> packed_dense(out_elems, 0.0f);
    std::vector<float> gated(out_elems, 0.0f);
    uint32_t err_canon = kErrNone;
    uint32_t err_packed = kErrNone;
    uint32_t err_gated = kErrNone;
    for (uint32_t z = 0u; z < U; ++z) {
        const uint32_t eid = uint32_t(table.entries[z].expert_id);
        err_canon |= run_w2_v3_canonical_dense_entry_host(
            mid.data(), dense_scales[eid].data(), dense_nibbles[eid].data(),
            table.entries[z], M, N, K, top_k, VU, wt, canon.data());
        err_packed |= run_w2_v3_packed_dense_entry_host(
            mid.data(), v3_nibbles[eid].data(), v3_scales[eid].data(),
            table.entries[z], M, N, K, top_k, VU, wt, packed_dense.data());
        err_gated |= run_w2_v3_gated_entry_host(
            mid.data(), v3_nibbles[eid].data(), v3_scales[eid].data(),
            force[eid].data(), safe[eid].data(), table.entries[z], M, N, K, top_k,
            VU, wt, gated.data());
    }
    uint32_t d_packed = 0u;
    uint32_t d_gated = 0u;
    for (size_t i = 0; i < out_elems; ++i) {
        if (f32_to_bits(canon[i]) != f32_to_bits(packed_dense[i])) ++d_packed;
        if (f32_to_bits(canon[i]) != f32_to_bits(gated[i])) ++d_gated;
    }
    CHECK(d_packed == 0u);
    CHECK(d_gated == 0u);
    CHECK(err_packed == err_canon);
    CHECK(err_gated == err_canon);
    CHECK(err_canon != kErrNone);  // special scales/inputs must be flagged

    // Normal-scale random shape with zeros and -0: gated skips zero groups.
    std::vector<uint8_t> n_scales(size_t(N) * G);
    std::vector<uint8_t> n_nibbles(size_t(N) * G * 16u);
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < G; ++g) {
            n_scales[size_t(n) * G + g] = uint8_t(120u + ((n + g) % 6u));
            uint8_t* blk = n_nibbles.data() + (size_t(n) * G + g) * 16u;
            for (uint32_t b = 0u; b < 16u; ++b)
                blk[b] = uint8_t(sm64(0xBEEF0000u + n * 97u + g * 13u + b) & 0xFFu);
        }
    }
    std::vector<uint8_t> n_v3n(v3_nibble_bytes(N, K));
    std::vector<uint8_t> n_v3s(v3_scale_bytes(N, K));
    std::vector<uint32_t> n_force(G, 0u);
    std::vector<uint8_t> n_safe(size_t(G) * 32u, 1u);
    CHECK(pack_w2_v3_layout(n_scales.data(), n_nibbles.data(), N, K,
                            n_v3n.data(), n_v3s.data(), n_force.data(),
                            n_safe.data()) == kErrNone);
    std::vector<float> n_mid(size_t(rows) * K, 0.0f);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t k = 0u; k < K; ++k) {
            const uint64_t hv = sm64(0xFACE0000u + (uint64_t(r) << 32) + k);
            if ((hv & 3ull) == 0u) n_mid[size_t(r) * K + k] = 0.0f;
            else if ((hv & 3ull) == 1u) n_mid[size_t(r) * K + k] = -0.0f;
            else n_mid[size_t(r) * K + k] =
                0.0625f + float((hv >> 8) & 31ull) * 0.0625f;
        }
    }
    std::vector<float> n_canon(out_elems, 0.0f);
    std::vector<float> n_gated(out_elems, 0.0f);
    uint32_t n_ec = kErrNone;
    uint32_t n_eg = kErrNone;
    for (uint32_t z = 0u; z < U; ++z) {
        n_ec |= run_w2_v3_canonical_dense_entry_host(
            n_mid.data(), n_scales.data(), n_nibbles.data(), table.entries[z], M,
            N, K, top_k, VU, wt, n_canon.data());
        n_eg |= run_w2_v3_gated_entry_host(
            n_mid.data(), n_v3n.data(), n_v3s.data(), n_force.data(),
            n_safe.data(), table.entries[z], M, N, K, top_k, VU, wt,
            n_gated.data());
    }
    uint32_t n_diffs = 0u;
    for (size_t i = 0; i < out_elems; ++i)
        if (f32_to_bits(n_canon[i]) != f32_to_bits(n_gated[i])) ++n_diffs;
    CHECK(n_diffs == 0u);
    CHECK(n_ec == kErrNone);
    CHECK(n_eg == kErrNone);

    // Unsafe guard proof case: tiny finite weights and tiny input exponent.
    // The builder must escalate the affected neuron to all groups.
    constexpr uint32_t SG = 2u;
    constexpr uint32_t SK = SG * kMxfp4Block;
    std::vector<float> s_mid(size_t(rows) * SK, 0.0f);
    const uint32_t tiny_exp = 10u;  // normal but far below 2^-100 threshold
    s_mid[0u] = bits_to_f32(tiny_exp << 23u);
    std::vector<uint32_t> s_force(SG, 0u);
    std::vector<uint8_t> s_safe(size_t(SG) * 32u, 1u);
    // 2^-128 weight exponent (-128) requires E >= 155; force j0 via safe=155.
    s_safe[0u * 32u + 0u] = 155u;
    std::vector<uint32_t> s_masks(SG, 0u);
    std::vector<uint16_t> s_counts(32u, 0u);
    std::vector<uint8_t> s_lists(size_t(32u) * SG, 0u);
    CompactRouteEntry e0{};
    e0.expert_id = 0u;
    e0.token_mask = 0x1u;
    e0.slot_indices[0] = 0u;
    CHECK(build_entry_masks_lists_host(
              s_mid.data(), e0, 1u, SK, 1u, 1u, s_force.data(), s_safe.data(),
              s_masks.data(), s_counts.data(), s_lists.data()) == kErrNone);
    CHECK((s_masks[0] & 1u) != 0u);
    CHECK((s_masks[1] & 1u) != 0u);  // escalated to all groups
    CHECK(s_counts[0] == SG);
    CHECK(s_counts[1] == 0u);
}

void test_signed_zero_guard_required() {
    constexpr uint32_t N = 64u;
    constexpr uint32_t K = 64u;
    constexpr uint32_t G = 2u;
    constexpr uint32_t M = 1u;
    constexpr uint32_t top_k = 1u;
    constexpr uint32_t VU = 1u;
    std::vector<uint8_t> scales(size_t(N) * G, 0u);
    std::vector<uint8_t> nibbles(size_t(N) * G * 16u, 0u);
    for (uint32_t n = 0u; n < N; ++n) {
        scales[size_t(n) * G + 0u] = 0u;    // tiny scale
        scales[size_t(n) * G + 1u] = 127u;  // +1.0 weights
        uint8_t* b0 = nibbles.data() + (size_t(n) * G + 0u) * 16u;
        uint8_t* b1 = nibbles.data() + (size_t(n) * G + 1u) * 16u;
        for (uint32_t j = 0u; j < 32u; ++j) {
            set_dense_block_nibble(b0, j, 9u);  // -0.5 -> -2^-128
            set_dense_block_nibble(b1, j, 2u);  // +1.0
        }
    }
    std::vector<uint8_t> v3n(v3_nibble_bytes(N, K));
    std::vector<uint8_t> v3s(v3_scale_bytes(N, K));
    std::vector<uint32_t> force(G, 0u);
    std::vector<uint8_t> safe(size_t(G) * 32u, 1u);
    CHECK(pack_w2_v3_layout(scales.data(), nibbles.data(), N, K, v3n.data(),
                            v3s.data(), force.data(), safe.data()) == kErrNone);
    CHECK(force[0] == 0u && force[1] == 0u);
    // -2^-128 weight requires input exponent field >= 155.
    CHECK(safe[0u * 32u + 0u] == 155u);

    std::vector<float> mid(size_t(K), 0.0f);
    const uint32_t tiny_field = 97u;  // 2^-30: product is -2^-158 -> -0
    for (uint32_t k = 0u; k < 32u; ++k)
        mid[k] = bits_to_f32(tiny_field << 23u);
    // group 1 inputs stay +0 and are skipped when the guard is absent.

    CompactRouteEntry e{};
    e.expert_id = 0u;
    e.token_mask = 0x1u;
    e.slot_indices[0] = 0u;
    HostWeightTable wt;
    fill_host_weight_table(wt);
    std::vector<float> canon(size_t(N), 0.0f);
    std::vector<float> gated_guard(size_t(N), 0.0f);
    std::vector<float> gated_naive(size_t(N), 0.0f);
    CHECK(run_w2_v3_canonical_dense_entry_host(
              mid.data(), scales.data(), nibbles.data(), e, M, N, K, top_k, VU,
              wt, canon.data()) == kErrNone);
    CHECK(run_w2_v3_gated_entry_host(
              mid.data(), v3n.data(), v3s.data(), force.data(), safe.data(), e,
              M, N, K, top_k, VU, wt, gated_guard.data()) == kErrNone);
    CHECK(run_w2_v3_gated_entry_host(
              mid.data(), v3n.data(), v3s.data(), force.data(), nullptr, e, M, N,
              K, top_k, VU, wt, gated_naive.data()) == kErrNone);
    // Dense: group0 underflows to -0, group1 (+1.0 * +0) flips it to +0.
    CHECK(f32_to_bits(canon[0]) == 0x00000000u);
    CHECK(f32_to_bits(gated_guard[0]) == f32_to_bits(canon[0]));
    // Without escalation, both group1 terms are skipped and tree keeps -0.
    CHECK(f32_to_bits(gated_naive[0]) == 0x80000000u);
    CHECK(f32_to_bits(gated_naive[0]) != f32_to_bits(canon[0]));
}

}  // namespace

int main() {
    test_weight_helpers();
    test_pack_and_validators();
    test_route_and_builder();
    test_canonical_and_gated_parity();
    test_signed_zero_guard_required();
    if (g_failures != 0) {
        std::fprintf(stderr, "TESTS_FAILED failures=%d\n", g_failures);
        return 1;
    }
    std::printf("TESTS_PASS\n");
    return 0;
}
