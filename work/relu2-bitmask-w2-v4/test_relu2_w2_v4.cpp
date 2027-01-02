// Host tests for relu2_w2_v4_spec.hpp. No HIP runtime is used.
//
// Covers: exhaustive 4096 (scale, nibble) weight parity across canonical,
// slow and fast decoders; scale-word bad detection; layout packing/alignment/
// round-trip/force/safe/flag metadata; route compaction and validation;
// builder masks/counts/ascending glists and snake-balanced pair order;
// k-shape tree decomposition equality; bitonic wave sort equivalence; full
// CPU canonical vs packed dense vs kernel-order dense/gated bit-exact sweeps
// over C=1/2/3/4 entries, G=1..5 unroll tails, sparse inputs, special scales
// and subnormals; signed-zero guard proof and naive-guard mutation; launch/
// dimension/route/packed negative controls; and mutation coverage showing the
// parity/error checks catch reduction-order, pair-slot, force-mask, decode,
// scale-shift, metadata-flag and token-slot defects.
//
// Build/run example (pin to one CPU):
//   g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra
//     -Wpedantic -Wshadow -Werror -I. test_relu2_w2_v4.cpp -o test_v4

#include "relu2_w2_v4_spec.hpp"

#include <algorithm>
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
    AlignedBytes() = default;
    explicit AlignedBytes(size_t bytes, size_t align = 64u) { alloc(bytes, align); }
    void alloc(size_t bytes, size_t align = 64u) {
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

struct PackedExpert {
    AlignedBytes nib_buf;
    AlignedBytes sc_buf;
    AlignedBytes force_buf;
    AlignedBytes safe_buf;
    AlignedBytes flag_buf;
    PackedExpert(uint32_t N, uint32_t K) {
        const uint32_t G = K / kMxfp4Block;
        nib_buf.alloc(v4_nibble_bytes(N, K));
        sc_buf.alloc(v4_scale_bytes(N, K));
        force_buf.alloc(size_t(G) * 4u);
        safe_buf.alloc(size_t(G) * 32u);
        flag_buf.alloc(1u);
    }
    uint8_t* nib() { return nib_buf.p; }
    uint8_t* sc() { return sc_buf.p; }
    uint32_t* force() { return reinterpret_cast<uint32_t*>(force_buf.p); }
    uint8_t* safe() { return safe_buf.p; }
    uint8_t* flag() { return flag_buf.p; }
    const uint8_t* nib() const { return nib_buf.p; }
    const uint8_t* sc() const { return sc_buf.p; }
    const uint32_t* force() const { return reinterpret_cast<const uint32_t*>(force_buf.p); }
    const uint8_t* safe() const { return safe_buf.p; }
    uint8_t flag_val() const { return flag_buf.p[0]; }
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

uint32_t bit_diffs_host(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 0xFFFFFFFFu;
    uint32_t d = 0u;
    for (size_t i = 0; i < a.size(); ++i)
        if (f32_to_bits(a[i]) != f32_to_bits(b[i])) ++d;
    return d;
}

void test_weight_helpers() {
    HostWeightTable wt;
    fill_host_weight_table(wt);
    for (uint32_t sc = 0u; sc < 256u; ++sc) {
        for (uint32_t nib = 0u; nib < 16u; ++nib) {
            const uint32_t cbits = f32_to_bits(wt.v[sc][nib]);
            CHECK(cbits == f32_to_bits(weight_from_panel(uint8_t(nib), uint8_t(sc))));
            uint32_t err = kErrNone;
            const uint32_t sbits = w4_weight_bits(nib, sc, err);
            CHECK(sbits == cbits);
            const uint32_t expect_err =
                (sc == 0xFFu ? kErrScaleNaN : 0u) |
                (sc != 0xFFu && is_nonfinite_bits(sbits) ? kErrNonFiniteCompute : 0u);
            CHECK(err == expect_err);
            CHECK(f32_to_bits(bits_to_f32(kE2M1Bits[nib])) ==
                  f32_to_bits((nib == 0u || nib == 8u) ? 0.0f
                                                       : decode_e2m1_f32(uint8_t(nib))));
            if (sc >= 1u && sc <= 252u) {
                const uint32_t fbits = w4_weight_fast_bits(nib, sc);
                CHECK(fbits == cbits);
                CHECK(weight_from_panel(uint8_t(nib), uint8_t(sc)) ==
                      bits_to_f32(fbits));
            }
            if ((nib == 0u || nib == 8u) && sc != 0xFFu) CHECK(cbits == 0u);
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
    CHECK(f32_to_bits(w4_add(0.0f, -0.0f)) == 0x00000000u);
    CHECK(f32_to_bits(w4_add(-0.0f, -0.0f)) == 0x80000000u);
    const float neg_zero =
        w4_fma(bits_to_f32(0x80000001u), bits_to_f32(0x00000001u), 0.0f);
    CHECK(f32_to_bits(neg_zero) == 0x80000000u);
    // Fast path sc=1 nibble 1 is the subnormal 2^-127; must round exactly.
    CHECK(w4_weight_fast_bits(1u, 1u) == 0x00400000u);
    CHECK(w4_weight_fast_bits(9u, 1u) == 0x80400000u);
    // sc=252 nibble 7 is the largest finite normal weight.
    CHECK(w4_weight_fast_bits(7u, 252u) == 0x7F400000u);
    std::printf("TEST weight_combos=4096 fast_scales=252\n");
}

void test_scale_word_bad() {
    uint32_t checks = 0u;
    auto scalar_bad = [](uint32_t sw) {
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint32_t v = (sw >> (8u * b)) & 0xFFu;
            if (v < 1u || v > 252u) return true;
        }
        return false;
    };
    for (uint32_t v = 0u; v < 256u; ++v) {
        for (uint32_t pos = 0u; pos < 4u; ++pos) {
            const uint32_t sw = 0x7F7F7F7Fu ^ ((0x7F7F7F7Fu ^ (v << (8u * pos))) &
                                               (0xFFu << (8u * pos)));
            CHECK((w4_scale_word_bad(sw) != 0u) == scalar_bad(sw));
            ++checks;
        }
    }
    const uint32_t boundary[10] = {0x01010101u, 0x02020202u, 0xFCFCFCFCu,
                                   0xFDFDFDFDu, 0xFEFEFEFEu, 0xFFFFFFFFu,
                                   0x00000000u, 0x80FCFD01u, 0x7FFDFC01u,
                                   0x0101FD7Fu};
    for (uint32_t i = 0u; i < 10u; ++i) {
        CHECK((w4_scale_word_bad(boundary[i]) != 0u) == scalar_bad(boundary[i]));
        ++checks;
    }
    uint64_t rng = 0x5CA1E0001ull;
    for (uint32_t i = 0u; i < 20000u; ++i) {
        rng = sm64(rng);
        const uint32_t sw = uint32_t(rng);
        CHECK((w4_scale_word_bad(sw) != 0u) == scalar_bad(sw));
        ++checks;
    }
    std::printf("TEST scale_words=%u\n", checks);
}

void test_pack_layout() {
    constexpr uint32_t N = 128u;
    constexpr uint32_t K = 96u;
    constexpr uint32_t G = K / kMxfp4Block;
    const size_t nib_bytes = v4_nibble_bytes(N, K);
    const size_t scale_bytes = v4_scale_bytes(N, K);
    CHECK(v4_total_bytes(N, K) == dense_w2_bytes(N, K));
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
    PackedExpert px(N, K);
    const uint32_t perr = pack_w2_v4_layout(
        dense_scales.data(), dense_nibbles.data(), N, K, px.nib(), px.sc(),
        px.force(), px.safe(), px.flag());
    CHECK(perr == kErrNone);
    CHECK(px.flag_val() == 0u);
    CHECK(v4_packed_layout_error(N, K, px.nib(), px.sc(), px.force(), px.safe(),
                                 px.flag()) == kErrNone);
    CHECK(v4_packed_layout_error(N, K, nullptr, px.sc(), px.force(), px.safe(),
                                 px.flag()) != kErrNone);
    CHECK(v4_packed_layout_error(N, K, px.nib(), nullptr, px.force(), px.safe(),
                                 px.flag()) != kErrNone);
    CHECK(v4_packed_layout_error(N, K, px.nib(), px.sc(), nullptr, px.safe(),
                                 px.flag()) != kErrNone);
    CHECK(v4_packed_layout_error(N, K, px.nib(), px.sc(), px.force(), nullptr,
                                 px.flag()) != kErrNone);
    CHECK(v4_packed_layout_error(N, K, px.nib(), px.sc(), px.force(), px.safe(),
                                 nullptr) != kErrNone);
    CHECK(v4_packed_layout_error(N + 64u, K, px.nib(), px.sc(), px.force(),
                                 px.safe(), px.flag()) == kErrInvalidDim);
    CHECK(v4_packed_layout_error(N, K + 16u, px.nib(), px.sc(), px.force(),
                                 px.safe(), px.flag()) == kErrInvalidDim);
    CHECK(v4_packed_layout_error(0u, K, px.nib(), px.sc(), px.force(), px.safe(),
                                 px.flag()) == kErrInvalidDim);
    CHECK(v4_packed_layout_error(kMaxN, K, px.nib(), px.sc(), px.force(),
                                 px.safe(), px.flag()) == kErrNone);
    CHECK(v4_packed_layout_error(kMaxN + kTileRows, K, px.nib(), px.sc(),
                                 px.force(), px.safe(),
                                 px.flag()) == kErrInvalidDim);
    CHECK(w4_dim_error(1u, kMaxN, kMxfp4Block, 1u, 1u) == kErrNone);
    CHECK(w4_dim_error(1u, kMaxN + kTileRows, kMxfp4Block, 1u, 1u) ==
          kErrInvalidDim);
    CHECK(v4_packed_layout_error(N + 64u, K, px.nib() + 1u, px.sc(), px.force(),
                                 px.safe(), px.flag()) == kErrInvalidDim);
    CHECK(v4_packed_layout_error(N, K, px.nib() + 1u, px.sc(), px.force(),
                                 px.safe(), px.flag()) == kErrLaunchContract);
    CHECK(v4_packed_layout_error(N, K, px.nib(), px.sc() + 1u, px.force(),
                                 px.safe(), px.flag()) == kErrLaunchContract);
    CHECK(v4_packed_layout_error(N, K, px.nib(), px.sc(), px.force_buf.p + 1u,
                                 px.safe(), px.flag()) == kErrLaunchContract);
    CHECK(pack_w2_v4_layout(nullptr, dense_nibbles.data(), N, K, px.nib(), px.sc(),
                            px.force(), px.safe(), px.flag()) == kErrLaunchContract);
    CHECK(pack_w2_v4_layout(dense_scales.data(), nullptr, N, K, px.nib(), px.sc(),
                            px.force(), px.safe(), px.flag()) == kErrLaunchContract);

    // Every 64-byte chunk is covered exactly once and 64-byte aligned.
    std::vector<uint8_t> seen(nib_bytes / 64u, 0u);
    for (uint32_t g = 0u; g < G; ++g) {
        for (uint32_t tile = 0u; tile < v4_row_tiles(N); ++tile) {
            for (uint32_t j = 0u; j < 32u; ++j) {
                const size_t off = v4_nibble_chunk_offset(N, g, tile, j);
                CHECK((off % 64u) == 0u);
                CHECK(off + 64u <= nib_bytes);
                CHECK((off / 64u) < seen.size());
                seen[off / 64u] = uint8_t(seen[off / 64u] + 1u);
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
            if (v4_scale_at(px.sc(), N, g, n) != dense_scales[size_t(n) * G + g])
                ++roundtrip_diffs;
            const uint8_t* blk = dense_nibbles.data() + (size_t(n) * G + g) * 16u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                if (v4_nibble_at(px.nib(), N, g, j, n) != dense_block_nibble(blk, j))
                    ++roundtrip_diffs;
            }
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t word = v4_lane_nibble_word(
                    px.nib(), N, g, n / kTileRows, 0u, lane);
                const uint32_t tile = n / kTileRows;
                const uint32_t n0 = tile * kTileRows + lane * kRowsPerLane;
                uint32_t expect = 0u;
                for (uint32_t r = 0u; r < kRowsPerLane; ++r) {
                    const uint32_t row = n0 + r;
                    if (row < N) {
                        const uint8_t* b = dense_nibbles.data() +
                                           (size_t(row) * G + g) * 16u;
                        expect |= uint32_t(dense_block_nibble(b, 0u)) << (4u * r);
                    }
                }
                if (word != expect) ++roundtrip_diffs;
                const uint32_t sw = v4_lane_scale_word(px.sc(), N, g, tile, lane);
                uint32_t expect_s = 0u;
                for (uint32_t r = 0u; r < kRowsPerLane; ++r) {
                    const uint32_t row = n0 + r;
                    if (row < N)
                        expect_s |= uint32_t(dense_scales[size_t(row) * G + g])
                                    << (8u * r);
                }
                if (sw != expect_s) ++roundtrip_diffs;
            }
        }
    }
    CHECK(roundtrip_diffs == 0u);

    // Force mask, safe threshold and all_scales_normal must match manual scan.
    const uint32_t* fm = px.force();
    for (uint32_t g = 0u; g < G; ++g) {
        for (uint32_t j = 0u; j < 32u; ++j) {
            bool any_nonfinite = false;
            int max_min_field = 1;
            for (uint32_t n = 0u; n < N; ++n) {
                const uint8_t sc = dense_scales[size_t(n) * G + g];
                const uint8_t nib = dense_block_nibble(
                    dense_nibbles.data() + (size_t(n) * G + g) * 16u, j);
                const uint32_t wb = f32_to_bits(wt.v[sc][nib]);
                if (is_nonfinite_bits(wb)) {
                    any_nonfinite = true;
                } else if (!is_zero_bits(wb)) {
                    const uint8_t field =
                        safe_min_exp_field_from_floor_log2(
                            f32_floor_log2_nonzero_bits(wb & 0x7FFFFFFFu));
                    if (int(field) > max_min_field) max_min_field = int(field);
                }
            }
            CHECK((((fm[g] >> j) & 1u) != 0u) == any_nonfinite);
            CHECK(px.safe()[g * 32u + j] == uint8_t(max_min_field));
            CHECK(px.safe()[g * 32u + j] <= 176u);
        }
    }

    // Normal scales set all_scales_normal=1; scale 1/252 are normal.
    std::vector<uint8_t> nscales(size_t(N) * G);
    std::vector<uint8_t> nnibbles(size_t(N) * G * 16u);
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < G; ++g) {
            nscales[size_t(n) * G + g] =
                uint8_t(1u + ((n + g * 7u) % 252u));
            uint8_t* b = nnibbles.data() + (size_t(n) * G + g) * 16u;
            for (uint32_t q = 0u; q < 16u; ++q)
                b[q] = uint8_t(sm64(0x77AAu + n * 31u + g * 13u + q) & 0xFFu);
        }
    }
    PackedExpert pn(N, K);
    CHECK(pack_w2_v4_layout(nscales.data(), nnibbles.data(), N, K, pn.nib(),
                            pn.sc(), pn.force(), pn.safe(), pn.flag()) == kErrNone);
    CHECK(pn.flag_val() == 1u);
    CHECK(v4_lane_nibble_word(pn.nib(), N, 0u, 0u, 0u, 0u) ==
          (uint32_t(dense_block_nibble(nnibbles.data(), 0u)) |
           (uint32_t(dense_block_nibble(
                nnibbles.data() + (size_t(1u) * G + 0u) * 16u, 0u))
            << 4u) |
           (uint32_t(dense_block_nibble(
                nnibbles.data() + (size_t(2u) * G + 0u) * 16u, 0u))
            << 8u) |
           (uint32_t(dense_block_nibble(
                nnibbles.data() + (size_t(3u) * G + 0u) * 16u, 0u))
            << 12u)));
    // Scale 0/253/254/255 each clear the normal-scale flag.
    const uint8_t bad_sc[4] = {0u, 253u, 254u, 255u};
    for (uint32_t bi = 0u; bi < 4u; ++bi) {
        std::vector<uint8_t> bs = nscales;
        bs[size_t(7u) * G + 1u] = bad_sc[bi];
        PackedExpert pb(N, K);
        CHECK(pack_w2_v4_layout(bs.data(), nnibbles.data(), N, K, pb.nib(),
                                pb.sc(), pb.force(), pb.safe(), pb.flag()) == kErrNone);
        CHECK(pb.flag_val() == 0u);
    }

    // Multiple row-tile counts and G=1..5 layouts.
    const uint32_t ns[3] = {256u, 384u, 512u};
    const uint32_t ks[3] = {32u, 64u, 160u};
    uint32_t shapes = 4u;
    for (uint32_t si = 0u; si < 3u; ++si) {
        const uint32_t SN = ns[si], SK = ks[si];
        const uint32_t SG = SK / kMxfp4Block;
        std::vector<uint8_t> ss(size_t(SN) * SG);
        std::vector<uint8_t> sn(size_t(SN) * SG * 16u);
        for (uint32_t n = 0u; n < SN; ++n) {
            for (uint32_t g = 0u; g < SG; ++g) {
                ss[size_t(n) * SG + g] = uint8_t(120u + ((n + g) % 5u));
                uint8_t* b = sn.data() + (size_t(n) * SG + g) * 16u;
                for (uint32_t q = 0u; q < 16u; ++q)
                    b[q] = uint8_t(sm64(0x9000u + si * 1009u + n * 37u + g * 11u + q) & 0xFFu);
            }
        }
        PackedExpert ps(SN, SK);
        CHECK(pack_w2_v4_layout(ss.data(), sn.data(), SN, SK, ps.nib(), ps.sc(),
                                ps.force(), ps.safe(), ps.flag()) == kErrNone);
        CHECK(ps.flag_val() == 1u);
        for (uint32_t z = 0u; z < 400u; ++z) {
            const uint32_t n = uint32_t(sm64(0xAB00u + si * 97u + z) % SN);
            const uint32_t g = uint32_t(sm64(0xCD00u + si * 31u + z) % SG);
            const uint32_t j = uint32_t(sm64(0xEF00u + z) % 32u);
            const uint8_t* b = sn.data() + (size_t(n) * SG + g) * 16u;
            if (v4_nibble_at(ps.nib(), SN, g, j, n) != dense_block_nibble(b, j))
                ++roundtrip_diffs;
            if (v4_scale_at(ps.sc(), SN, g, n) != ss[size_t(n) * SG + g])
                ++roundtrip_diffs;
        }
        ++shapes;
    }
    CHECK(roundtrip_diffs == 0u);

    // Full Flash rank0 geometry: byte count identity and selected round-trips.
    {
        constexpr uint32_t FN = kFlashExpertLatent;
        constexpr uint32_t FK = kFlashRankNeurons[0];
        constexpr uint32_t FG = FK / kMxfp4Block;
        CHECK(v4_total_bytes(FN, FK) == 1958400u);
        CHECK(dense_w2_bytes(FN, FK) == 1958400u);
        std::vector<uint8_t> fsc(size_t(FN) * FG);
        std::vector<uint8_t> fnb(size_t(FN) * FG * 16u);
        for (uint32_t n = 0u; n < FN; ++n) {
            for (uint32_t g = 0u; g < FG; ++g) {
                fsc[size_t(n) * FG + g] = uint8_t(120u + ((n * 3u + g) % 6u));
                uint8_t* b = fnb.data() + (size_t(n) * FG + g) * 16u;
                for (uint32_t q = 0u; q < 16u; ++q)
                    b[q] = uint8_t(sm64(0xF0000000u + uint64_t(n) * 131u +
                                        uint64_t(g) * 17u + q) &
                                   0xFFu);
            }
        }
        PackedExpert fp(FN, FK);
        CHECK(pack_w2_v4_layout(fsc.data(), fnb.data(), FN, FK, fp.nib(), fp.sc(),
                                fp.force(), fp.safe(), fp.flag()) == kErrNone);
        CHECK(fp.flag_val() == 1u);
        uint32_t full_diffs = 0u;
        uint64_t rng = 0xF0110001ull;
        for (uint32_t z = 0u; z < 1024u; ++z) {
            rng = sm64(rng);
            const uint32_t n = uint32_t(rng % FN);
            rng = sm64(rng);
            const uint32_t g = uint32_t(rng % FG);
            rng = sm64(rng);
            const uint32_t j = uint32_t(rng % 32u);
            const uint8_t* b = fnb.data() + (size_t(n) * FG + g) * 16u;
            if (v4_nibble_at(fp.nib(), FN, g, j, n) != dense_block_nibble(b, j))
                ++full_diffs;
            if (v4_scale_at(fp.sc(), FN, g, n) != fsc[size_t(n) * FG + g])
                ++full_diffs;
        }
        CHECK(full_diffs == 0u);
        ++shapes;
    }
    std::printf("TEST pack_shapes=%u full_geometry_bytes=1958400\n", shapes);
}

void test_route_builder_order() {
    constexpr uint32_t M = 4u;
    constexpr uint32_t top_k = 2u;
    constexpr uint32_t num_experts = 4u;
    constexpr uint32_t K = 96u;
    constexpr uint32_t G = K / kMxfp4Block;
    const int32_t ids[8] = {0, 1, 0, 2, 0, 3, 0, 1};
    CompactRouteTable table{};
    uint32_t U = 0u;
    CHECK(compact_route_table_impl(ids, M, top_k, num_experts, &table, &U) == kErrNone);
    CHECK(U == 4u);
    CHECK(table.entries[0].expert_id == 0u && table.entries[0].token_mask == 0xFu);
    CHECK(table.entries[1].expert_id == 1u && table.entries[1].token_mask == 0x9u);
    CHECK(table.entries[2].expert_id == 2u && table.entries[2].token_mask == 0x2u);
    CHECK(table.entries[3].expert_id == 3u && table.entries[3].token_mask == 0x4u);
    for (uint32_t z = 4u; z < kMaxCompactEntries; ++z) {
        CHECK(table.entries[z].expert_id == kNoExpert);
        CHECK(route_entry_error(table.entries[z], M, top_k, num_experts) == kErrNone);
    }
    for (uint32_t z = 0u; z < 4u; ++z)
        CHECK(route_entry_error(table.entries[z], M, top_k, num_experts) == kErrNone);
    uint32_t C, o0, o1, o2, o3;
    entry_active_rows(table.entries[0], top_k, C, o0, o1, o2, o3);
    CHECK(C == 4u && o0 == 0u && o1 == 2u && o2 == 4u && o3 == 6u);
    entry_active_rows(table.entries[1], top_k, C, o0, o1, o2, o3);
    CHECK(C == 2u && o0 == 1u && o1 == 7u);
    entry_active_rows(table.entries[2], top_k, C, o0, o1, o2, o3);
    CHECK(C == 1u && o0 == 3u);
    entry_active_rows(table.entries[3], top_k, C, o0, o1, o2, o3);
    CHECK(C == 1u && o0 == 5u);

    // Duplicate route error and OOB/negative-id behavior.
    const int32_t dup[8] = {0, 0, 1, 1, 0, 1, 0, 1};
    CompactRouteTable t2{};
    uint32_t u2 = 0u;
    const uint32_t e2 = compact_route_table_impl(dup, M, top_k, num_experts, &t2, &u2);
    CHECK((e2 & kErrRouteDuplicate) != 0u);
    const int32_t oob[2] = {0, 5};
    CompactRouteTable t3{};
    uint32_t u3 = 0u;
    const uint32_t e3 = compact_route_table_impl(oob, 1u, 2u, num_experts, &t3, &u3);
    CHECK((e3 & kErrExpertOob) != 0u);
    CHECK(compact_route_table_impl(nullptr, M, top_k, num_experts, &t2, &u2) ==
          kErrLaunchContract);
    CHECK(compact_route_table_impl(ids, M, top_k, num_experts, nullptr, &u2) ==
          kErrLaunchContract);

    // Builder negative cases on a valid entry.
    constexpr uint32_t rows = M * top_k;
    std::vector<float> mid(size_t(rows) * K, 0.0f);
    mid[size_t(0) * K + 0u] = 0.5f;
    mid[size_t(0) * K + 1u] = -0.0f;
    mid[size_t(2) * K + 1u] = 1.0f;
    mid[size_t(0) * K + 32u] = 2.0f;
    mid[size_t(2) * K + 33u] = bits_to_f32(0x00000001u);
    mid[size_t(0) * K + 67u] = bits_to_f32(0x7FC00000u);
    std::vector<uint32_t> force(G, 0u);
    force[2] = (1u << 2u);
    std::vector<uint8_t> safe(size_t(G) * 32u, 1u);
    std::vector<uint32_t> masks(G, 0u);
    std::vector<uint16_t> counts(32u, 0u);
    std::vector<uint8_t> glists(size_t(32u) * G, 0u);
    uint8_t order[16];
    std::memset(order, 0, sizeof(order));
    CHECK(build_entry_masks_lists_host(
              mid.data(), table.entries[0], M, K, top_k, num_experts,
              force.data(), safe.data(), masks.data(), counts.data(), glists.data(),
              order) == kErrNone);
    CHECK(masks[0] == ((1u << 0u) | (1u << 1u) | (1u << 3u)));
    CHECK(masks[1] == ((1u << 0u) | (1u << 1u) | (1u << 3u)));
    CHECK(masks[2] == ((1u << 1u) | (1u << 2u) | (1u << 3u)));
    CHECK(counts[1] == G && counts[3] == G);
    CHECK(glists[1u * G + 0u] == 0u && glists[1u * G + 1u] == 1u &&
          glists[1u * G + 2u] == 2u);
    CHECK(glists[3u * G + 0u] == 0u && glists[3u * G + 1u] == 1u &&
          glists[3u * G + 2u] == 2u);
    CHECK(counts[0] == 2u);
    CHECK(glists[0u * G + 0u] == 0u && glists[0u * G + 1u] == 1u);
    CHECK(counts[2] == 1u && glists[2u * G + 0u] == 2u);
    // Order is a permutation and matches sorted pair work snake placement.
    uint32_t seen = 0u;
    for (uint32_t s = 0u; s < 16u; ++s) {
        CHECK(order[s] < 16u);
        if (order[s] < 16u) {
            CHECK(((seen >> order[s]) & 1u) == 0u);
            seen |= (1u << order[s]);
        }
    }
    CHECK(seen == 0xFFFFu);
    uint32_t pair_cnt[16];
    uint32_t pair_id[16];
    for (uint32_t j = 0u; j < 16u; ++j) {
        pair_cnt[j] = uint32_t(counts[j]) + uint32_t(counts[j + 16u]);
        pair_id[j] = j;
    }
    for (uint32_t p = 0u; p < 16u; ++p) {
        for (uint32_t q = p + 1u; q < 16u; ++q) {
            const bool swap = (pair_cnt[q] > pair_cnt[p]) ||
                              (pair_cnt[q] == pair_cnt[p] && pair_id[q] < pair_id[p]);
            if (swap) {
                std::swap(pair_cnt[q], pair_cnt[p]);
                std::swap(pair_id[q], pair_id[p]);
            }
        }
    }
    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint32_t slot = (p < 8u) ? (2u * p) : (31u - 2u * p);
        CHECK(order[slot] == uint8_t(pair_id[p]));
    }
    // Wave pair work sums are balanced within max(1, range of sorted tails).
    uint32_t wave_work[8];
    for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t j0 = order[w * 2u];
        const uint32_t j1 = order[w * 2u + 1u];
        wave_work[w] = uint32_t(counts[j0]) + uint32_t(counts[j0 + 16u]) +
                       uint32_t(counts[j1]) + uint32_t(counts[j1 + 16u]);
    }
    uint32_t wmin = wave_work[0], wmax = wave_work[0];
    for (uint32_t w = 1u; w < 8u; ++w) {
        wmin = std::min(wmin, wave_work[w]);
        wmax = std::max(wmax, wave_work[w]);
    }
    CHECK(wmax - wmin <= 4u);

    // No-expert entry builders zero everything.
    std::vector<uint32_t> n_masks(G, 0xFFFFFFFFu);
    std::vector<uint16_t> n_counts(32u, 0xFFFFu);
    std::vector<uint8_t> n_glists(size_t(32u) * G, 0xFFu);
    uint8_t n_order[16];
    std::memset(n_order, 0xFF, sizeof(n_order));
    const CompactRouteEntry no_e = table.entries[5];
    CHECK(no_e.expert_id == kNoExpert);
    CHECK(build_entry_masks_lists_host(mid.data(), no_e, M, K, top_k, num_experts,
                                       force.data(), safe.data(), n_masks.data(),
                                       n_counts.data(), n_glists.data(), n_order) ==
          kErrNone);
    for (uint32_t g = 0u; g < G; ++g) CHECK(n_masks[g] == 0u);
    for (uint32_t j = 0u; j < 32u; ++j) CHECK(n_counts[j] == 0u);
    for (size_t i = 0; i < n_glists.size(); ++i) CHECK(n_glists[i] == 0u);
    for (uint32_t s = 0u; s < 16u; ++s) CHECK(n_order[s] == 0u);

    // Builder rejects invalid route/entry/dim inputs.
    CompactRouteEntry bad = table.entries[0];
    bad.reserved = 1u;
    CHECK(build_entry_masks_lists_host(mid.data(), bad, M, K, top_k, num_experts,
                                       force.data(), safe.data(), masks.data(),
                                       counts.data(), glists.data(), order) ==
          kErrRouteTable);
    bad = table.entries[0];
    bad.expert_id = 7u;
    CHECK(build_entry_masks_lists_host(mid.data(), bad, M, K, top_k, num_experts,
                                       force.data(), safe.data(), masks.data(),
                                       counts.data(), glists.data(), order) ==
          kErrExpertOob);
    CHECK(build_entry_masks_lists_host(mid.data(), table.entries[0], M, K + 1u,
                                       top_k, num_experts, force.data(), safe.data(),
                                       masks.data(), counts.data(), glists.data(),
                                       order) == kErrInvalidDim);
    CHECK(build_entry_masks_lists_host(mid.data(), table.entries[0], M, 0u, top_k,
                                       num_experts, force.data(), safe.data(),
                                       masks.data(), counts.data(), glists.data(),
                                       order) == kErrInvalidDim);
    // Route entry validator exact failures.
    CompactRouteEntry re{};
    re.expert_id = 0u;
    re.token_mask = 0x1u;
    CHECK(route_entry_error(re, M, top_k, num_experts) == kErrNone);
    re.reserved = 1u;
    CHECK(route_entry_error(re, M, top_k, num_experts) == kErrRouteTable);
    re.reserved = 0u;
    re.token_mask = 0u;
    CHECK(route_entry_error(re, M, top_k, num_experts) == kErrRouteTable);
    re.token_mask = 0x1u;
    re.slot_indices[0] = 2u;
    CHECK(route_entry_error(re, M, top_k, num_experts) == kErrRouteTable);
    re.slot_indices[0] = 0u;
    re.expert_id = 4u;
    CHECK(route_entry_error(re, M, top_k, num_experts) == kErrExpertOob);
    re.expert_id = kNoExpert;
    re.token_mask = 0u;
    CHECK(route_entry_error(re, M, top_k, num_experts) == kErrNone);
    re.slot_indices[3] = 1u;
    CHECK(route_entry_error(re, M, top_k, num_experts) == kErrRouteTable);
    std::printf("TEST route_builder_order entries=4 G=%u\n", G);
}

void test_tree_and_bitonic() {
    // Pair decomposition: a_j = add(lanes[j], lanes[j+16]) then steps 8..1
    // must be bit-identical to tree_reduce32_host steps 16..1.
    uint64_t rng = 0x7E3E0001ull;
    uint32_t tree_checks = 0u;
    for (uint32_t t = 0u; t < 4096u; ++t) {
        float lanes[32];
        for (uint32_t i = 0u; i < 32u; ++i) {
            rng = sm64(rng);
            const uint32_t sel = uint32_t(rng & 7ull);
            uint32_t bits;
            if (sel == 0u) bits = 0x00000000u;
            else if (sel == 1u) bits = 0x80000000u;
            else if (sel == 2u) bits = 0x7FC00000u;
            else if (sel == 3u) bits = 0x7F800000u;
            else bits = uint32_t(sm64(rng));
            lanes[i] = bits_to_f32(bits);
        }
        float a[16];
        for (uint32_t j = 0u; j < 16u; ++j)
            a[j] = w4_add(lanes[j], lanes[j + 16u]);
        for (uint32_t step = 8u; step > 0u; step >>= 1u)
            for (uint32_t j = 0u; j < step; ++j)
                a[j] = w4_add(a[j], a[j + step]);
        CHECK(f32_to_bits(a[0]) == f32_to_bits(tree_reduce32_host(lanes)));
        ++tree_checks;
    }

    // Bitonic wave sort network equivalence to std::sort (key desc, id asc).
    uint32_t bitonic_checks = 0u;
    for (uint32_t t = 0u; t < 2000u; ++t) {
        uint32_t keys[32], ids[32], k2[32], i2[32];
        for (uint32_t i = 0u; i < 32u; ++i) {
            rng = sm64(rng);
            keys[i] = uint32_t(rng % 7ull);
            ids[i] = i;
        }
        const uint32_t keys0[32] = {
            keys[0],  keys[1],  keys[2],  keys[3],  keys[4],  keys[5],  keys[6],
            keys[7],  keys[8],  keys[9],  keys[10], keys[11], keys[12], keys[13],
            keys[14], keys[15]};
        std::vector<std::pair<uint32_t, uint32_t>> sorted;
        for (uint32_t i = 0u; i < 16u; ++i) sorted.push_back({keys0[i], i});
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        // Use the exact 32-lane network with sentinels in lanes 16..31.
        for (uint32_t i = 16u; i < 32u; ++i) keys[i] = 0u;
        for (uint32_t k = 2u; k <= 32u; k <<= 1u) {
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    k2[lane] = keys[lane ^ j];
                    i2[lane] = ids[lane ^ j];
                }
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const bool desc = ((lane & k) == 0u);
                    const bool lower = ((lane & j) == 0u);
                    const bool before = (keys[lane] > k2[lane]) ||
                                        (keys[lane] == k2[lane] &&
                                         ids[lane] < i2[lane]);
                    const bool keep = (lower == desc) ? before : !before;
                    keys[lane] = keep ? keys[lane] : k2[lane];
                    ids[lane] = keep ? ids[lane] : i2[lane];
                }
            }
        }
        for (uint32_t i = 0u; i < 16u; ++i) {
            CHECK(keys[i] == sorted[i].first);
            CHECK(ids[i] == sorted[i].second);
        }
        ++bitonic_checks;
    }
    std::printf("TEST tree_vectors=%u bitonic_cases=%u\n", tree_checks,
                bitonic_checks);
}

// Kernel-order simulator for one entry: pair step-16 chains, then steps
// 8,4,2,1; dense or gated lists; expert flag fast/slow decode simulation.
uint32_t simulate_v4_entry_host(const float* mid, const uint8_t* nib,
                                const uint8_t* sc, const uint32_t* force,
                                const uint8_t* safe, uint8_t flag,
                                const CompactRouteEntry& e, uint32_t M, uint32_t N,
                                uint32_t K, uint32_t top_k, uint32_t num_experts,
                                bool gated, bool use_flag_path,
                                const HostWeightTable& wt, float* slot_out) {
    const uint32_t ent_err = route_entry_error(e, M, top_k, num_experts);
    if (ent_err != kErrNone) return ent_err;
    if (e.expert_id == kNoExpert) return kErrNone;
    uint32_t C, o0, o1, o2, o3;
    entry_active_rows(e, top_k, C, o0, o1, o2, o3);
    const uint32_t out_idx[4] = {o0, o1, o2, o3};
    const uint32_t G = K / kMxfp4Block;
    std::vector<uint32_t> masks(size_t(G), 0u);
    std::vector<uint16_t> counts(32u, 0u);
    std::vector<uint8_t> glists(size_t(32u) * G, 0u);
    uint8_t order[kNeuronPairs];
    std::memset(order, 0, sizeof(order));
    if (gated) {
        const uint32_t berr = build_entry_masks_lists_host(
            mid, e, M, K, top_k, num_experts, force, safe, masks.data(),
            counts.data(), glists.data(), order);
        if (berr != kErrNone) return berr;
    }
    uint32_t err = kErrNone;
    auto decode = [&](uint32_t nibv, uint32_t scv) -> float {
        if (!use_flag_path) {
            const float w = wt.v[scv][nibv];
            if (scv == 0xFFu) err |= kErrScaleNaN;
            if (scv != 0xFFu && !is_finite_f32(w)) err |= kErrNonFiniteCompute;
            return w;
        }
        if (flag != 0u || (scv >= 1u && scv <= 252u))
            return bits_to_f32(w4_weight_fast_bits(nibv, scv));
        return bits_to_f32(w4_weight_bits(nibv, scv, err));
    };
    const uint32_t num_tiles = N / kTileRows;
    for (uint32_t pass = 0u; pass < C; ++pass) {
        const uint32_t row_t = out_idx[pass];
        for (uint32_t tile = 0u; tile < num_tiles; ++tile) {
            for (uint32_t lane = 0u; lane < kLanes; ++lane) {
                for (uint32_t r = 0u; r < kRowsPerLane; ++r) {
                    const uint32_t n = tile * kTileRows + lane * kRowsPerLane + r;
                    float a[kNeuronPairs];
                    for (uint32_t slot = 0u; slot < kNeuronPairs; ++slot) {
                        const uint32_t pair =
                            gated ? uint32_t(order[slot]) : slot;
                        float chain[2];
                        for (uint32_t q = 0u; q < 2u; ++q) {
                            const uint32_t neuron = pair + 16u * q;
                            float acc = 0.0f;
                            if (!gated) {
                                for (uint32_t g = 0u; g < G; ++g) {
                                    const uint32_t scv =
                                        uint32_t(v4_scale_at(sc, N, g, n));
                                    const uint32_t nibv = uint32_t(
                                        v4_nibble_at(nib, N, g, neuron, n));
                                    const float w = decode(nibv, scv);
                                    const float x =
                                        mid[size_t(row_t) * K + ((g << 5u) + neuron)];
                                    if (!is_finite_f32(x)) err |= kErrNonFiniteInput;
                                    acc = w4_fma(w, x, acc);
                                }
                            } else {
                                const uint32_t cnt = uint32_t(counts[neuron]);
                                const uint8_t* list =
                                    glists.data() + size_t(neuron) * G;
                                for (uint32_t i = 0u; i < cnt; ++i) {
                                    const uint32_t g = uint32_t(list[i]);
                                    const uint32_t scv =
                                        uint32_t(v4_scale_at(sc, N, g, n));
                                    const uint32_t nibv = uint32_t(
                                        v4_nibble_at(nib, N, g, neuron, n));
                                    const float w = decode(nibv, scv);
                                    const float x =
                                        mid[size_t(row_t) * K + ((g << 5u) + neuron)];
                                    if (!is_finite_f32(x)) err |= kErrNonFiniteInput;
                                    acc = w4_fma(w, x, acc);
                                }
                            }
                            chain[q] = acc;
                        }
                        a[pair] = w4_add(chain[0], chain[1]);
                    }
                    a[0] = w4_add(a[0], a[8]);
                    for (uint32_t j = 1u; j < 8u; ++j)
                        a[j] = w4_add(a[j], a[j + 8u]);
                    for (uint32_t j = 0u; j < 4u; ++j)
                        a[j] = w4_add(a[j], a[j + 4u]);
                    a[0] = w4_add(a[0], a[2]);
                    a[1] = w4_add(a[1], a[3]);
                    const float total = w4_add(a[0], a[1]);
                    if (!is_finite_f32(total)) err |= kErrNonFiniteCompute;
                    slot_out[size_t(row_t) * N + n] = total;
                }
            }
        }
    }
    return err;
}

void gen_fixture_weights(uint32_t e, uint32_t N, uint32_t K, bool special,
                         std::vector<uint8_t>& dense_scales,
                         std::vector<uint8_t>& dense_nibbles) {
    const uint32_t G = K / kMxfp4Block;
    const uint8_t special_pat[9] = {0u, 253u, 254u, 255u, 1u, 2u,
                                    120u, 127u, 252u};
    const uint8_t fast_pat[9] = {1u, 2u, 3u, 120u, 121u, 122u, 127u, 128u, 252u};
    dense_scales.resize(size_t(N) * G);
    dense_nibbles.resize(size_t(N) * G * 16u);
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < G; ++g) {
            uint8_t sc;
            if (special)
                sc = (g < 2u) ? 127u : special_pat[(n + e * 3u) % 9u];
            else
                sc = fast_pat[(n + e * 3u + g) % 9u];
            dense_scales[size_t(n) * G + g] = sc;
            uint8_t* blk = dense_nibbles.data() + (size_t(n) * G + g) * 16u;
            for (uint32_t b = 0u; b < 16u; ++b) {
                const uint64_t r = sm64(0x5EED1234ABCDEF01ull ^
                                        (uint64_t(e) << 44) ^
                                        (uint64_t(n) << 20) ^
                                        (uint64_t(g) << 10) ^ b);
                if (special && g == 2u)
                    blk[b] = uint8_t(sm64(r) & 0x77u);
                else
                    blk[b] = uint8_t(sm64(r) & 0xFFu);
            }
            if (special && g == 0u) set_dense_block_nibble(blk, 0u, 2u);
            if (special && g == 1u) set_dense_block_nibble(blk, 1u, 2u);
            if (!special && g == 0u) set_dense_block_nibble(blk, 7u, 8u);
        }
    }
}

void fill_fixture_mid(std::vector<float>& mid, uint32_t rows, uint32_t K,
                      bool special) {
    mid.assign(size_t(rows) * K, 0.0f);
    if (special) {
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t k = 0u; k < K; ++k) {
                const uint32_t g = k / kMxfp4Block;
                if (g == 2u) {
                    mid[size_t(r) * K + k] =
                        0.5f + float((k + r) % 8u) * 0.125f;
                } else {
                    const uint64_t hv =
                        sm64(0x5EED1234ABCDEF01ull + (uint64_t(r) << 32) + k);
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
        set_bits(0u, 0u, 0x7F800000u);
        set_bits(0u, 2u, 0x80000000u);
        set_bits(0u, 3u, 0x00000001u);
        set_bits(1u, 2u, 0x80000000u);
        set_bits(1u, 3u, 0x00000001u);
        if (K > 33u) {
            set_bits(2u, 33u, 0x7FC00000u);
            set_bits(3u, 33u, 0x7FC00000u);
        }
        set_bits(2u, 2u, 0x80000000u);
        set_bits(2u, 3u, 0x00000001u);
        set_bits(3u, 2u, 0x80000000u);
        set_bits(3u, 3u, 0x00000001u);
        for (uint32_t r = 4u; r < rows; ++r) {
            set_bits(r, 2u, 0x80000000u);
            set_bits(r, 3u, 0x00000001u);
            if (K > 5u) set_bits(r, 5u, 0x00000002u);
        }
        if (rows >= 8u && K >= 64u) {
            for (uint32_t r = 6u; r < 8u; ++r)
                for (uint32_t k = 0u; k < 64u; ++k)
                    mid[size_t(r) * K + k] = (k % 3u == 0u) ? 0.5f : 0.0f;
        }
    } else {
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t k = 0u; k < K; ++k) {
                const uint64_t hv =
                    sm64(0xFA57C0DEull + (uint64_t(r) << 32) + k);
                const uint32_t sel = uint32_t(hv & 7ull);
                float value;
                if (sel == 0u) value = 0.0f;
                else if (sel == 1u) value = -0.0f;
                else if (sel == 2u) value = bits_to_f32(0x00000001u);
                else if (sel == 3u) value = bits_to_f32(0x00000002u);
                else {
                    // Tiny finite normals (~2^-70..2^-63) keep scale 252
                    // weights finite while exercising underflow on small
                    // scales.
                    const uint32_t exp_field = 57u + ((hv >> 8) & 7ull);
                    const uint32_t mant = uint32_t((hv >> 11) & 0x7FFFFFull);
                    value = bits_to_f32((exp_field << 23u) | mant);
                }
                mid[size_t(r) * K + k] = value;
            }
        }
    }
}

void test_parity_fixture() {
    constexpr uint32_t N = 256u;
    constexpr uint32_t K = 96u;
    constexpr uint32_t M = 4u;
    constexpr uint32_t top_k = 2u;
    constexpr uint32_t VU = 4u;
    constexpr uint32_t rows = M * top_k;
    const int32_t ids[8] = {0, 1, 0, 2, 0, 3, 0, 1};
    CompactRouteTable table{};
    uint32_t U = 0u;
    CHECK(compact_route_table_impl(ids, M, top_k, VU, &table, &U) == kErrNone);
    CHECK(U == VU);
    HostWeightTable wt;
    fill_host_weight_table(wt);

    for (uint32_t mode = 0u; mode < 2u; ++mode) {
        const bool special = (mode == 0u);
        std::vector<uint8_t> dense_scales[VU];
        std::vector<uint8_t> dense_nibbles[VU];
        std::vector<PackedExpert*> packed(VU, nullptr);
        for (uint32_t e = 0u; e < VU; ++e) {
            gen_fixture_weights(e, N, K, special, dense_scales[e],
                                dense_nibbles[e]);
            packed[e] = new PackedExpert(N, K);
            CHECK(pack_w2_v4_layout(dense_scales[e].data(),
                                    dense_nibbles[e].data(), N, K, packed[e]->nib(),
                                    packed[e]->sc(), packed[e]->force(),
                                    packed[e]->safe(), packed[e]->flag()) == kErrNone);
            CHECK((packed[e]->flag_val() != 0u) == !special);
        }
        std::vector<float> mid;
        fill_fixture_mid(mid, rows, K, special);
        const size_t out_elems = size_t(rows) * N;
        std::vector<float> canon(out_elems, 0.0f);
        std::vector<float> packed_dense(out_elems, 0.0f);
        std::vector<float> sim_dense(out_elems, 0.0f);
        std::vector<float> sim_gated(out_elems, 0.0f);
        std::vector<float> sim_slow(out_elems, 0.0f);
        uint32_t err_canon = kErrNone, err_pd = kErrNone, err_sd = kErrNone,
                 err_sg = kErrNone, err_slow = kErrNone;
        for (uint32_t z = 0u; z < U; ++z) {
            const uint32_t eid = uint32_t(table.entries[z].expert_id);
            err_canon |= run_w2_v4_canonical_dense_entry_host(
                mid.data(), dense_scales[eid].data(), dense_nibbles[eid].data(),
                table.entries[z], M, N, K, top_k, VU, wt, canon.data());
            err_pd |= run_w2_v4_packed_dense_entry_host(
                mid.data(), packed[eid]->nib(), packed[eid]->sc(),
                table.entries[z], M, N, K, top_k, VU, wt, packed_dense.data());
            err_sd |= simulate_v4_entry_host(
                mid.data(), packed[eid]->nib(), packed[eid]->sc(),
                packed[eid]->force(), packed[eid]->safe(), packed[eid]->flag_val(),
                table.entries[z], M, N, K, top_k, VU, false, true, wt,
                sim_dense.data());
            err_sg |= simulate_v4_entry_host(
                mid.data(), packed[eid]->nib(), packed[eid]->sc(),
                packed[eid]->force(), packed[eid]->safe(), packed[eid]->flag_val(),
                table.entries[z], M, N, K, top_k, VU, true, true, wt,
                sim_gated.data());
            err_slow |= run_w2_v4_gated_entry_host(
                mid.data(), packed[eid]->nib(), packed[eid]->sc(),
                packed[eid]->force(), packed[eid]->safe(), table.entries[z], M, N,
                K, top_k, VU, wt, sim_slow.data());
        }
        const uint32_t d_pd = bit_diffs_host(canon, packed_dense);
        const uint32_t d_sd = bit_diffs_host(canon, sim_dense);
        const uint32_t d_sg = bit_diffs_host(canon, sim_gated);
        const uint32_t d_sg2 = bit_diffs_host(canon, sim_slow);
        const uint32_t d_dg = bit_diffs_host(sim_dense, sim_gated);
        CHECK(d_pd == 0u);
        CHECK(d_sd == 0u);
        CHECK(d_sg == 0u);
        CHECK(d_sg2 == 0u);
        CHECK(d_dg == 0u);
        CHECK(err_pd == err_canon);
        CHECK(err_sd == err_canon);
        CHECK(err_sg == err_canon);
        CHECK(err_slow == err_canon);
        if (special) CHECK(err_canon != kErrNone);
        else CHECK(err_canon == kErrNone);
        std::printf(
            "TEST parity_%s diffs=%u err_cpu=%u err_dense=%u err_gated=%u\n",
            special ? "special" : "fast", d_pd + d_sd + d_sg + d_sg2 + d_dg,
            err_canon, err_sd, err_sg);

        // Mutation: force expert_flags=1 on special weights (fast decode
        // blindly applied to scales 0/253/254/255) must be detected.
        if (special) {
            std::vector<float> mut_out(out_elems, 0.0f);
            uint32_t mut_err = kErrNone;
            for (uint32_t z = 0u; z < U; ++z) {
                const uint32_t eid = uint32_t(table.entries[z].expert_id);
                mut_err |= simulate_v4_entry_host(
                    mid.data(), packed[eid]->nib(), packed[eid]->sc(),
                    packed[eid]->force(), packed[eid]->safe(), 1u,
                    table.entries[z], M, N, K, top_k, VU, false, true, wt,
                    mut_out.data());
            }
            const uint32_t md = bit_diffs_host(canon, mut_out);
            CHECK(md > 0u || mut_err != err_canon);
        }
        for (uint32_t e = 0u; e < VU; ++e) delete packed[e];
    }
}

void test_sweep_shapes() {
    HostWeightTable wt;
    fill_host_weight_table(wt);
    const uint32_t shapes[6][2] = {{128u, 32u},  {128u, 64u},  {128u, 96u},
                                   {128u, 160u}, {256u, 64u},  {256u, 96u}};
    const double svals[5] = {0.0, 0.5, 0.85, 0.95, 1.0};
    const uint32_t routes[4][2] = {{1u, 1u}, {2u, 2u}, {4u, 3u}, {4u, 2u}};
    const int32_t route_ids[4][12] = {
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0},
        {0, 1, 2, 0, 1, 3, 0, 4, 2, 5, 1, 3},
        {0, 1, 0, 2, 0, 3, 0, 1, 0, 0, 0, 0}};
    const uint32_t route_U[4] = {1u, 2u, 6u, 4u};

    uint32_t cases = 0u;
    uint64_t outputs = 0u;
    uint32_t total_diffs = 0u;
    for (uint32_t ci = 0u; ci < 24u; ++ci) {
        const uint32_t si = ci % 6u;
        const uint32_t N = shapes[si][0];
        const uint32_t K = shapes[si][1];
        const uint32_t ri = (ci / 6u) % 4u;
        const uint32_t M = routes[ri][0];
        const uint32_t top_k = routes[ri][1];
        const uint32_t num_experts = route_U[ri];
        const uint32_t U = num_experts;
        const double s = svals[(ci + ri) % 5u];
        const bool special_weights = ((ci % 3u) == 1u);
        CompactRouteTable table{};
        uint32_t U_table = 0u;
        CHECK(compact_route_table_impl(route_ids[ri], M, top_k, num_experts, &table,
                                       &U_table) == kErrNone);
        CHECK(U_table == U);

        const uint32_t rows = M * top_k;
        const uint64_t seed = 0x5151A5A500000000ull ^ (uint64_t(ci) << 32) ^
                              uint64_t(si * 101u + ri * 17u);
        std::vector<float> mid(size_t(rows) * K, 0.0f);
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t k = 0u; k < K; ++k) {
                const uint64_t hv = sm64(seed + (uint64_t(r) << 32) + k);
                const uint32_t sel = uint32_t(hv % 1000u);
                float value;
                if (sel < uint32_t(s * 1000.0)) value = 0.0f;
                else if (sel < uint32_t(s * 1000.0) + 5u) value = -0.0f;
                else if (sel < uint32_t(s * 1000.0) + 15u)
                    value = bits_to_f32(0x00000001u + (sel % 3u));
                else value = 0.0625f + float((hv >> 20) & 31ull) * 0.0625f;
                mid[size_t(r) * K + k] = value;
            }
        }
        if (rows >= 2u && K >= 64u) {
            for (uint32_t k = 0u; k < 64u; ++k) {
                if (k % 3u == 0u) mid[size_t(1u) * K + k] = 0.25f;
                else if (k % 3u == 1u) mid[size_t(1u) * K + k] = -0.0f;
                else mid[size_t(1u) * K + k] = 0.0f;
            }
        }
        const size_t out_elems = size_t(rows) * N;
        std::vector<float> canon(out_elems, 0.0f);
        std::vector<float> sim_dense(out_elems, 0.0f);
        std::vector<float> sim_gated(out_elems, 0.0f);
        uint32_t err_canon = kErrNone, err_sd = kErrNone, err_sg = kErrNone;
        for (uint32_t z = 0u; z < U; ++z) {
            const uint32_t eid = uint32_t(table.entries[z].expert_id);
            std::vector<uint8_t> dense_scales;
            std::vector<uint8_t> dense_nibbles;
            gen_fixture_weights(eid, N, K, special_weights, dense_scales,
                                dense_nibbles);
            // Deterministic per-case variation of scales/nibbles.
            for (size_t i = 0; i < dense_scales.size(); ++i) {
                if (!special_weights) {
                    static const uint8_t fast_sc[9] = {1u, 2u, 3u, 120u, 121u,
                                                       122u, 127u, 128u, 252u};
                    dense_scales[i] = fast_sc[(i + ci) % 9u];
                } else if ((i + ci) % 5u == 0u) {
                    static const uint8_t sp[4] = {0u, 253u, 254u, 255u};
                    dense_scales[i] = sp[(i + ci) % 4u];
                }
            }
            for (size_t i = 0; i < dense_nibbles.size(); ++i)
                dense_nibbles[i] = uint8_t(dense_nibbles[i] ^ uint8_t((ci * 13u + i) & 0x0Fu));
            PackedExpert px(N, K);
            CHECK(pack_w2_v4_layout(dense_scales.data(), dense_nibbles.data(), N,
                                    K, px.nib(), px.sc(), px.force(), px.safe(),
                                    px.flag()) == kErrNone);
            // For special scale cases keep group-2 inputs positive? The
            // generated mid has finite special values; canonical/simulator use
            // identical operations so parity is the check.
            err_canon |= run_w2_v4_canonical_dense_entry_host(
                mid.data(), dense_scales.data(), dense_nibbles.data(),
                table.entries[z], M, N, K, top_k, num_experts, wt, canon.data());
            err_sd |= simulate_v4_entry_host(
                mid.data(), px.nib(), px.sc(), px.force(), px.safe(),
                px.flag_val(), table.entries[z], M, N, K, top_k, num_experts,
                false, true, wt, sim_dense.data());
            err_sg |= simulate_v4_entry_host(
                mid.data(), px.nib(), px.sc(), px.force(), px.safe(),
                px.flag_val(), table.entries[z], M, N, K, top_k, num_experts, true,
                true, wt, sim_gated.data());
        }
        const uint32_t d_sd = bit_diffs_host(canon, sim_dense);
        const uint32_t d_sg = bit_diffs_host(canon, sim_gated);
        const uint32_t d_dg = bit_diffs_host(sim_dense, sim_gated);
        total_diffs += d_sd + d_sg + d_dg;
        CHECK(d_sd == 0u);
        CHECK(d_sg == 0u);
        CHECK(d_dg == 0u);
        CHECK(err_sd == err_canon);
        CHECK(err_sg == err_canon);
        ++cases;
        outputs += uint64_t(out_elems);
    }
    std::printf("TEST sweep cases=%u outputs=%llu diffs=%u\n", cases,
                static_cast<unsigned long long>(outputs), total_diffs);
}

void test_signed_zero_guard_and_mutations() {
    HostWeightTable wt;
    fill_host_weight_table(wt);
    constexpr uint32_t N = 128u;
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
    PackedExpert px(N, K);
    CHECK(pack_w2_v4_layout(scales.data(), nibbles.data(), N, K, px.nib(), px.sc(),
                            px.force(), px.safe(), px.flag()) == kErrNone);
    CHECK(px.flag_val() == 0u);
    CHECK(px.force()[0] == 0u && px.force()[1] == 0u);
    CHECK(px.safe()[0u * 32u + 0u] == 155u);

    std::vector<float> mid(size_t(K), 0.0f);
    const uint32_t tiny_field = 97u;  // 2^-30: product is -2^-158 -> -0
    for (uint32_t k = 0u; k < 32u; ++k)
        mid[k] = bits_to_f32(tiny_field << 23u);
    CompactRouteEntry e{};
    e.expert_id = 0u;
    e.token_mask = 0x1u;
    e.slot_indices[0] = 0u;
    std::vector<float> canon(size_t(N), 0.0f);
    std::vector<float> sim_gated(size_t(N), 0.0f);
    std::vector<float> sim_naive(size_t(N), 0.0f);
    std::vector<float> cpu_gated(size_t(N), 0.0f);
    const uint32_t ec = run_w2_v4_canonical_dense_entry_host(
        mid.data(), scales.data(), nibbles.data(), e, M, N, K, top_k, VU, wt,
        canon.data());
    CHECK(ec == kErrNone);
    const uint32_t eg = simulate_v4_entry_host(
        mid.data(), px.nib(), px.sc(), px.force(), px.safe(), px.flag_val(), e, M,
        N, K, top_k, VU, true, true, wt, sim_gated.data());
    CHECK(eg == kErrNone);
    const uint32_t ecg = run_w2_v4_gated_entry_host(
        mid.data(), px.nib(), px.sc(), px.force(), px.safe(), e, M, N, K, top_k,
        VU, wt, cpu_gated.data());
    CHECK(ecg == kErrNone);
    // Dense: group0 underflows to -0, group1 (+1.0 * +0) flips it to +0.
    CHECK(f32_to_bits(canon[0]) == 0x00000000u);
    CHECK(f32_to_bits(sim_gated[0]) == f32_to_bits(canon[0]));
    CHECK(f32_to_bits(cpu_gated[0]) == f32_to_bits(canon[0]));
    // Naive gating without safe escalation skips group1 and keeps -0.
    {
        std::vector<uint32_t> masks(G, 0u);
        std::vector<uint16_t> counts(32u, 0u);
        std::vector<uint8_t> glists(size_t(32u) * G, 0u);
        uint8_t order[16];
        // Pass null safe_min_exp so safe_field defaults to 1 (no escalation).
        CHECK(build_entry_masks_lists_host(
                  mid.data(), e, M, K, top_k, VU, px.force(), nullptr, masks.data(),
                  counts.data(), glists.data(), order) == kErrNone);
        for (uint32_t n = 0u; n < N; ++n) {
            float a[kNeuronPairs];
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint32_t neurons[2] = {j, j + 16u};
                float chain[2];
                for (uint32_t q = 0u; q < 2u; ++q) {
                    const uint32_t neuron = neurons[q];
                    float acc = 0.0f;
                    const uint32_t cnt = uint32_t(counts[neuron]);
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        const uint32_t g = uint32_t(glists[size_t(neuron) * G + i]);
                        const uint8_t scv = v4_scale_at(px.sc(), N, g, n);
                        const uint8_t nibv =
                            v4_nibble_at(px.nib(), N, g, neuron, n);
                        const float w = wt.v[scv][nibv];
                        const float x = mid[(g << 5u) + neuron];
                        acc = w4_fma(w, x, acc);
                    }
                    chain[q] = acc;
                }
                a[j] = w4_add(chain[0], chain[1]);
            }
            a[0] = w4_add(a[0], a[8]);
            for (uint32_t j = 1u; j < 8u; ++j) a[j] = w4_add(a[j], a[j + 8u]);
            for (uint32_t j = 0u; j < 4u; ++j) a[j] = w4_add(a[j], a[j + 4u]);
            a[0] = w4_add(a[0], a[2]);
            a[1] = w4_add(a[1], a[3]);
            sim_naive[n] = w4_add(a[0], a[1]);
        }
    }
    CHECK(f32_to_bits(sim_naive[0]) == 0x80000000u);
    CHECK(f32_to_bits(sim_naive[0]) != f32_to_bits(canon[0]));

    // --- Mutation coverage on parity fixtures ---
    uint32_t mutations = 0u;
    uint32_t caught = 0u;
    uint32_t caught_bits = 0u;
    // Fixture A: normal scales, C=2, nonzero varied outputs.
    constexpr uint32_t MN = 128u;
    constexpr uint32_t MK = 96u;
    constexpr uint32_t MM = 2u;
    constexpr uint32_t MTopK = 2u;
    constexpr uint32_t MU = 2u;
    const int32_t m_ids[4] = {0, 1, 0, 1};
    CompactRouteTable mtab{};
    uint32_t mU = 0u;
    CHECK(compact_route_table_impl(m_ids, MM, MTopK, MU, &mtab, &mU) == kErrNone);
    CHECK(mU == MU);
    std::vector<uint8_t> m_scales[MU];
    std::vector<uint8_t> m_nibbles[MU];
    std::vector<PackedExpert*> mpx(MU, nullptr);
    for (uint32_t ee = 0u; ee < MU; ++ee) {
        gen_fixture_weights(ee, MN, MK, false, m_scales[ee], m_nibbles[ee]);
        mpx[ee] = new PackedExpert(MN, MK);
        CHECK(pack_w2_v4_layout(m_scales[ee].data(), m_nibbles[ee].data(), MN, MK,
                                mpx[ee]->nib(), mpx[ee]->sc(), mpx[ee]->force(),
                                mpx[ee]->safe(), mpx[ee]->flag()) == kErrNone);
    }
    std::vector<float> m_mid;
    fill_fixture_mid(m_mid, MM * MTopK, MK, false);
    const size_t m_elems = size_t(MM * MTopK) * MN;
    std::vector<float> m_canon(m_elems, 0.0f);
    std::vector<float> m_gated(m_elems, 0.0f);
    uint32_t m_err_c = kErrNone, m_err_g = kErrNone;
    for (uint32_t z = 0u; z < mU; ++z) {
        const uint32_t eid = uint32_t(mtab.entries[z].expert_id);
        m_err_c |= run_w2_v4_canonical_dense_entry_host(
            m_mid.data(), m_scales[eid].data(), m_nibbles[eid].data(),
            mtab.entries[z], MM, MN, MK, MTopK, MU, wt, m_canon.data());
        m_err_g |= simulate_v4_entry_host(
            m_mid.data(), mpx[eid]->nib(), mpx[eid]->sc(), mpx[eid]->force(),
            mpx[eid]->safe(), mpx[eid]->flag_val(), mtab.entries[z], MM, MN, MK,
            MTopK, MU, true, true, wt, m_gated.data());
    }
    CHECK(m_err_c == m_err_g);
    CHECK(bit_diffs_host(m_canon, m_gated) == 0u);

    auto count_diffs_against_canon = [&](const std::vector<float>& v) {
        return bit_diffs_host(m_canon, v);
    };

    // Mutation 1: sequential reduction instead of tree reduce.
    {
        float lanes[32];
        bool found = false;
        uint64_t rng = 0x123456789ull;
        for (uint32_t attempt = 0u; attempt < 1000u && !found; ++attempt) {
            for (uint32_t i = 0u; i < 32u; ++i) {
                rng = sm64(rng);
                const uint32_t sel = uint32_t(rng & 3ull);
                const uint32_t bits = (sel == 0u) ? 0x3F800000u
                                      : (sel == 1u) ? 0x4B000000u
                                      : (sel == 2u) ? 0xBF800000u
                                                    : uint32_t(rng & 0x7FFFFFFFu);
                lanes[i] = bits_to_f32(bits);
            }
            const float tr = tree_reduce32_host(lanes);
            float seq = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) seq = w4_add(seq, lanes[i]);
            if (f32_to_bits(tr) != f32_to_bits(seq)) found = true;
        }
        CHECK(found);
        ++mutations;
        if (found) { ++caught; caught_bits |= 1u << 0u; }
    }

    // Mutation 2: store pair partials at the wrong LDS slot (pair+1 mod 16).
    {
        std::vector<float> mutated(m_elems, 0.0f);
        std::vector<uint32_t> masks(size_t(MK / kMxfp4Block), 0u);
        std::vector<uint16_t> counts(32u, 0u);
        std::vector<uint8_t> glists(size_t(32u) * (MK / kMxfp4Block), 0u);
        std::vector<uint8_t> order(16u, 0u);
        for (uint32_t z = 0u; z < mU; ++z) {
            const uint32_t ez = uint32_t(mtab.entries[z].expert_id);
            const uint32_t berr = build_entry_masks_lists_host(
                m_mid.data(), mtab.entries[z], MM, MK, MTopK, MU,
                mpx[ez]->force(), mpx[ez]->safe(), masks.data(), counts.data(),
                glists.data(), order.data());
            CHECK(berr == kErrNone);
            uint32_t C, o0, o1, o2, o3;
            entry_active_rows(mtab.entries[z], MTopK, C, o0, o1, o2, o3);
            const uint32_t out_idx[4] = {o0, o1, o2, o3};
            const uint32_t MG = MK / kMxfp4Block;
            for (uint32_t pass = 0u; pass < C; ++pass) {
                for (uint32_t n = 0u; n < MN; ++n) {
                    float a[kNeuronPairs];
                    for (uint32_t j = 0u; j < kNeuronPairs; ++j) a[j] = 0.0f;
                    for (uint32_t slot = 0u; slot < kNeuronPairs; ++slot) {
                        const uint32_t pair = uint32_t(order[slot]);
                        float chain[2];
                        for (uint32_t q = 0u; q < 2u; ++q) {
                            const uint32_t neuron = pair + 16u * q;
                            float acc = 0.0f;
                            const uint32_t cnt = uint32_t(counts[neuron]);
                            const uint8_t* list =
                                glists.data() + size_t(neuron) * MG;
                            for (uint32_t i = 0u; i < cnt; ++i) {
                                const uint32_t g = uint32_t(list[i]);
                                const uint8_t scv =
                                    v4_scale_at(mpx[ez]->sc(), MN, g, n);
                                const uint8_t nibv = v4_nibble_at(
                                    mpx[ez]->nib(), MN, g, neuron, n);
                                const float w =
                                    bits_to_f32(w4_weight_fast_bits(nibv, scv));
                                const float x =
                                    m_mid[size_t(out_idx[pass]) * MK +
                                          ((g << 5u) + neuron)];
                                acc = w4_fma(w, x, acc);
                            }
                            chain[q] = acc;
                        }
                        // Mutation: alias slots 8..15 onto 0..7 (drops the
                        // upper half of the neuron pairs from the tree).
                        a[pair & 7u] = w4_add(chain[0], chain[1]);
                    }
                    a[0] = w4_add(a[0], a[8]);
                    for (uint32_t j = 1u; j < 8u; ++j)
                        a[j] = w4_add(a[j], a[j + 8u]);
                    for (uint32_t j = 0u; j < 4u; ++j)
                        a[j] = w4_add(a[j], a[j + 4u]);
                    a[0] = w4_add(a[0], a[2]);
                    a[1] = w4_add(a[1], a[3]);
                    mutated[size_t(out_idx[pass]) * MN + n] = w4_add(a[0], a[1]);
                }
            }
        }
        ++mutations;
        if (count_diffs_against_canon(mutated) > 0u) {
            ++caught;
            caught_bits |= 1u << 1u;
        }
    }

    // Mutation 3: decode nibble 3 as 1.25 instead of 1.5 (wrong E2M1 table).
    {
        std::vector<float> mutated(m_elems, 0.0f);
        const uint32_t eid = uint32_t(mtab.entries[0].expert_id);
        uint32_t C, o0, o1, o2, o3;
        entry_active_rows(mtab.entries[0], MTopK, C, o0, o1, o2, o3);
        const uint32_t out_idx[4] = {o0, o1, o2, o3};
        for (uint32_t pass = 0u; pass < C; ++pass) {
            for (uint32_t n = 0u; n < MN; ++n) {
                float lanes[32];
                for (uint32_t j = 0u; j < 32u; ++j) lanes[j] = 0.0f;
                for (uint32_t g = 0u; g < MK / kMxfp4Block; ++g) {
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        const uint8_t scv = v4_scale_at(mpx[eid]->sc(), MN, g, n);
                        const uint8_t nibv =
                            v4_nibble_at(mpx[eid]->nib(), MN, g, j, n);
                        float w = bits_to_f32(w4_weight_fast_bits(nibv, scv));
                        if (nibv == 3u) w = w4_mul(1.25f, bits_to_f32(uint32_t(scv) << 23u));
                        const float x =
                            m_mid[size_t(out_idx[pass]) * MK + ((g << 5u) + j)];
                        lanes[j] = w4_fma(w, x, lanes[j]);
                    }
                }
                mutated[size_t(out_idx[pass]) * MN + n] = tree_reduce32_host(lanes);
            }
        }
        ++mutations;
        if (bit_diffs_host(m_canon, mutated) > 0u) {
            ++caught;
            caught_bits |= 1u << 2u;
        }
    }

    // Mutation 4: clear force mask for a nonfinite weight group; gated must
    // differ from canonical (NaN missing) and error bits differ.
    {
        constexpr uint32_t FN = 128u;
        constexpr uint32_t FK = 64u;
        constexpr uint32_t FG = 2u;
        std::vector<uint8_t> f_scales(size_t(FN) * FG, 127u);
        std::vector<uint8_t> f_nibbles(size_t(FN) * FG * 16u, 0x22u);
        for (uint32_t n = 0u; n < FN; ++n)
            f_scales[size_t(n) * FG + 1u] = 255u;  // NaN weights in group 1
        PackedExpert fpx(FN, FK);
        CHECK(pack_w2_v4_layout(f_scales.data(), f_nibbles.data(), FN, FK,
                                fpx.nib(), fpx.sc(), fpx.force(), fpx.safe(),
                                fpx.flag()) == kErrNone);
        CHECK(fpx.force()[1] != 0u);
        std::vector<float> f_mid(size_t(FK), 0.0f);
        for (uint32_t j = 0u; j < 16u; ++j) f_mid[j] = 0.5f;  // only group 0
        CompactRouteEntry fe{};
        fe.expert_id = 0u;
        fe.token_mask = 0x1u;
        fe.slot_indices[0] = 0u;
        std::vector<float> f_canon(size_t(FN), 0.0f);
        std::vector<float> f_good(size_t(FN), 0.0f);
        std::vector<float> f_bad(size_t(FN), 0.0f);
        std::vector<uint32_t> zero_force(FG, 0u);
        f_canon[0] = 0.0f;
        const uint32_t fc_err = run_w2_v4_canonical_dense_entry_host(
            f_mid.data(), f_scales.data(), f_nibbles.data(), fe, 1u, FN, FK, 1u,
            1u, wt, f_canon.data());
        const uint32_t fg_err = simulate_v4_entry_host(
            f_mid.data(), fpx.nib(), fpx.sc(), fpx.force(), fpx.safe(),
            fpx.flag_val(), fe, 1u, FN, FK, 1u, 1u, true, true, wt,
            f_good.data());
        const uint32_t fb_err = simulate_v4_entry_host(
            f_mid.data(), fpx.nib(), fpx.sc(), zero_force.data(), fpx.safe(),
            fpx.flag_val(), fe, 1u, FN, FK, 1u, 1u, true, true, wt,
            f_bad.data());
        CHECK(fg_err == fc_err);
        CHECK(bit_diffs_host(f_canon, f_good) == 0u);
        ++mutations;
        if (bit_diffs_host(f_canon, f_bad) > 0u || fb_err != fc_err) {
            ++caught;
            caught_bits |= 1u << 3u;
        }
    }

    // Mutation 5: scale byte shift bug (swap row0 and row2 scales).
    {
        std::vector<float> mutated(m_elems, 0.0f);
        const uint32_t eid = uint32_t(mtab.entries[0].expert_id);
        uint32_t C, o0, o1, o2, o3;
        entry_active_rows(mtab.entries[0], MTopK, C, o0, o1, o2, o3);
        const uint32_t out_idx[4] = {o0, o1, o2, o3};
        for (uint32_t pass = 0u; pass < C; ++pass) {
            for (uint32_t n = 0u; n < MN; ++n) {
                float lanes[32];
                for (uint32_t j = 0u; j < 32u; ++j) lanes[j] = 0.0f;
                for (uint32_t g = 0u; g < MK / kMxfp4Block; ++g) {
                    uint8_t scv = v4_scale_at(mpx[eid]->sc(), MN, g, n);
                    if (n % 4u == 0u && n + 2u < MN)
                        scv = v4_scale_at(mpx[eid]->sc(), MN, g, n + 2u);
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        const uint8_t nibv =
                            v4_nibble_at(mpx[eid]->nib(), MN, g, j, n);
                        const float w = bits_to_f32(w4_weight_fast_bits(nibv, scv));
                        const float x =
                            m_mid[size_t(out_idx[pass]) * MK + ((g << 5u) + j)];
                        lanes[j] = w4_fma(w, x, lanes[j]);
                    }
                }
                mutated[size_t(out_idx[pass]) * MN + n] = tree_reduce32_host(lanes);
            }
        }
        ++mutations;
        if (bit_diffs_host(m_canon, mutated) > 0u) {
            ++caught;
            caught_bits |= 1u << 4u;
        }
    }

    // Mutation 6: gated skips zero terms without safe escalation (signed-zero
    // guard proof above) must be detected.
    {
        ++mutations;
        if (f32_to_bits(sim_naive[0]) != f32_to_bits(sim_gated[0])) {
            ++caught;
            caught_bits |= 1u << 5u;
        }
    }

    // Mutation 7: wrong expert flag (fast decode forced on special scale 255).
    {
        constexpr uint32_t WN = 128u;
        constexpr uint32_t WK = 64u;
        constexpr uint32_t WG = 2u;
        std::vector<uint8_t> w_scales(size_t(WN) * WG, 127u);
        std::vector<uint8_t> w_nibbles(size_t(WN) * WG * 16u, 0x22u);
        w_scales[size_t(0u) * WG + 0u] = 255u;
        PackedExpert wpx(WN, WK);
        CHECK(pack_w2_v4_layout(w_scales.data(), w_nibbles.data(), WN, WK,
                                wpx.nib(), wpx.sc(), wpx.force(), wpx.safe(),
                                wpx.flag()) == kErrNone);
        CHECK(wpx.flag_val() == 0u);
        std::vector<float> w_mid(size_t(WK), 0.5f);
        CompactRouteEntry we{};
        we.expert_id = 0u;
        we.token_mask = 0x1u;
        we.slot_indices[0] = 0u;
        std::vector<float> w_ref(size_t(WN), 0.0f);
        std::vector<float> w_mut(size_t(WN), 0.0f);
        const uint32_t w_re = run_w2_v4_canonical_dense_entry_host(
            w_mid.data(), w_scales.data(), w_nibbles.data(), we, 1u, WN, WK, 1u,
            1u, wt, w_ref.data());
        const uint32_t w_me = simulate_v4_entry_host(
            w_mid.data(), wpx.nib(), wpx.sc(), wpx.force(), wpx.safe(), 1u, we,
            1u, WN, WK, 1u, 1u, false, true, wt, w_mut.data());
        ++mutations;
        if (bit_diffs_host(w_ref, w_mut) > 0u || w_me != w_re) {
            ++caught;
            caught_bits |= 1u << 6u;
        }
    }

    // Mutation 8: token slot overwrite (token 1 output written to token 0).
    {
        std::vector<float> mutated = m_gated;
        uint32_t C, o0, o1, o2, o3;
        entry_active_rows(mtab.entries[0], MTopK, C, o0, o1, o2, o3);
        CHECK(C == 2u);
        for (uint32_t n = 0u; n < MN; ++n)
            mutated[size_t(o0) * MN + n] = mutated[size_t(o1) * MN + n];
        ++mutations;
        if (bit_diffs_host(m_canon, mutated) > 0u) {
            ++caught;
            caught_bits |= 1u << 7u;
        }
    }

    for (uint32_t ee = 0u; ee < MU; ++ee) delete mpx[ee];
    CHECK(mutations == 8u);
    CHECK(caught == mutations);
    std::printf("TEST signed_zero_guard naive_bits=0x%08x canon_bits=0x%08x\n",
                f32_to_bits(sim_naive[0]), f32_to_bits(canon[0]));
    std::printf("TEST mutation_coverage mutations=%u caught=%u mask=0x%02x\n",
                mutations, caught, caught_bits);
}

void test_validators_and_negative_controls() {
    CHECK(w4_dim_error(4u, 128u, 96u, 10u, 4u) == kErrNone);
    CHECK(w4_dim_error(4u, 128u + 64u, 96u, 10u, 4u) == kErrInvalidDim);
    CHECK(w4_dim_error(4u, 128u, 97u, 10u, 4u) == kErrInvalidDim);
    CHECK(w4_dim_error(5u, 128u, 96u, 10u, 4u) == kErrInvalidDim);
    CHECK(w4_dim_error(0u, 128u, 96u, 10u, 4u) == kErrInvalidDim);
    CHECK(w4_dim_error(4u, 128u, 96u, 11u, 4u) == kErrInvalidDim);
    CHECK(w4_dim_error(4u, 128u, 96u, 10u, 0u) == kErrInvalidDim);
    CHECK(compact_dim_error(0u, 10u, 4u) == kErrInvalidDim);
    CHECK(compact_dim_error(4u, 11u, 4u) == kErrInvalidDim);

    AlignedBytes mid_buf(size_t(8u) * 96u * 4u, 64u);
    AlignedBytes nib_buf(v4_nibble_bytes(256u, 96u), 64u);
    AlignedBytes sc_buf(v4_scale_bytes(256u, 96u), 64u);
    AlignedBytes force_buf(3u * 4u, 64u);
    AlignedBytes safe_buf(3u * 32u, 64u);
    AlignedBytes flags_buf(4u, 64u);
    AlignedBytes lut_buf(64u, 64u);
    AlignedBytes route_buf(sizeof(CompactRouteTable), 64u);
    AlignedBytes out_buf(size_t(8u) * 256u * 4u, 64u);
    AlignedBytes masks_buf(4u * 3u * 4u, 64u);
    AlignedBytes counts_buf(4u * 32u * 2u, 64u);
    AlignedBytes glists_buf(4u * 32u * 3u, 64u);
    AlignedBytes order_buf(4u * 16u, 64u);
    AlignedBytes err_buf(4u, 64u);
    const void* mid = mid_buf.p;
    const void* nib = nib_buf.p;
    const void* sc = sc_buf.p;
    const void* flags = flags_buf.p;
    const void* lut = lut_buf.p;
    const void* route = route_buf.p;
    const void* out = out_buf.p;
    const void* err = err_buf.p;
    const void* masks = masks_buf.p;
    const void* counts = counts_buf.p;
    const void* glists = glists_buf.p;
    const void* order = order_buf.p;
    const void* force = force_buf.p;
    const void* safe = safe_buf.p;
    // Valid launches.
    CHECK(!w4_dense_bad_launch(mid, nib, sc, flags, lut, route, out, err, 256u, 1u,
                               1u, 2u, 1u, 4u, 256u));
    CHECK(!w4_gated_bad_launch(mid, nib, sc, flags, lut, route, counts, glists, order,
                               out, err, 256u, 1u, 1u, 2u, 1u, 4u, 256u));
    CHECK(!w4_build_bad_launch(mid, force, safe, route, masks, counts, glists, order,
                               err, 256u, 1u, 1u, 4u, 1u, 1u, 4u));
    // Invalid launches.
    CHECK(w4_dense_bad_launch(mid, nib, sc, flags, lut, route, out, err, 255u, 1u,
                              1u, 2u, 1u, 4u, 256u));
    CHECK(w4_dense_bad_launch(mid, nib, sc, nullptr, lut, route, out, err, 256u, 1u,
                              1u, 2u, 1u, 4u, 256u));
    CHECK(w4_dense_bad_launch(mid, nib, sc, flags, nullptr, route, out, err, 256u, 1u,
                              1u, 2u, 1u, 4u, 256u));
    CHECK(w4_dense_bad_launch(mid, nib, sc, flags,
                              static_cast<const uint8_t*>(lut) + 2u, route, out, err,
                              256u, 1u, 1u, 2u, 1u, 4u, 256u));
    CHECK(w4_dense_bad_launch(mid, nib, sc, flags, lut, route, out, err, 256u, 1u,
                              1u, 1u, 1u, 4u, 256u));
    CHECK(w4_dense_bad_launch(mid, nib, sc, flags, lut, route, out, err, 256u, 1u,
                              1u, 2u, 1u, 0u, 256u));
    CHECK(w4_dense_bad_launch(mid, nib, sc, flags, lut, route, out, err, 256u, 1u,
                              1u, 2u, 1u, 41u, 256u));
    CHECK(w4_dense_bad_launch(static_cast<const uint8_t*>(mid) + 2u, nib, sc, flags,
                              lut, route, out, err, 256u, 1u, 1u, 2u, 1u, 4u, 256u));
    CHECK(w4_dense_bad_launch(mid, nib, static_cast<const uint8_t*>(sc) + 4u, flags,
                              lut, route, out, err, 256u, 1u, 1u, 2u, 1u, 4u, 256u));
    CHECK(w4_dense_bad_launch(mid, nib, sc, flags, lut, route, out,
                              static_cast<const uint8_t*>(err) + 1u, 256u, 1u, 1u,
                              2u, 1u, 4u, 256u));
    CHECK(w4_gated_bad_launch(mid, nib, sc, flags, lut, route, nullptr, glists, order,
                              out, err, 256u, 1u, 1u, 2u, 1u, 4u, 256u));
    CHECK(w4_gated_bad_launch(mid, nib, sc, flags, lut, route, counts, nullptr, order,
                              out, err, 256u, 1u, 1u, 2u, 1u, 4u, 256u));
    CHECK(w4_gated_bad_launch(mid, nib, sc, flags, lut, route, counts, glists, nullptr,
                              out, err, 256u, 1u, 1u, 2u, 1u, 4u, 256u));
    CHECK(w4_gated_bad_launch(mid, nib, sc, flags, lut, route,
                              static_cast<const uint8_t*>(counts) + 1u, glists, order,
                              out, err, 256u, 1u, 1u, 2u, 1u, 4u, 256u));
    CHECK(w4_build_bad_launch(mid, force, nullptr, route, masks, counts, glists,
                              order, err, 256u, 1u, 1u, 4u, 1u, 1u, 4u));
    CHECK(w4_build_bad_launch(mid, force, safe, route, masks, counts, glists, nullptr,
                              err, 256u, 1u, 1u, 4u, 1u, 1u, 4u));
    CHECK(w4_build_bad_launch(mid, force, safe, route, masks, counts, glists, order,
                              err, 256u, 1u, 1u, 3u, 1u, 1u, 4u));
    CHECK(w4_build_bad_launch(static_cast<const uint8_t*>(mid) + 4u, force, safe,
                              route, masks, counts, glists, order, err, 256u, 1u, 1u,
                              4u, 1u, 1u, 4u));
    CHECK(w4_build_bad_launch(mid, static_cast<const uint8_t*>(force) + 2u, safe,
                              route, masks, counts, glists, order, err, 256u, 1u, 1u,
                              4u, 1u, 1u, 4u));

    // Error-bit semantics on canonical reference.
    {
        HostWeightTable wt;
        fill_host_weight_table(wt);
        constexpr uint32_t N = 128u;
        constexpr uint32_t K = 64u;
        constexpr uint32_t G = 2u;
        std::vector<uint8_t> scales(size_t(N) * G, 127u);
        std::vector<uint8_t> nibbles(size_t(N) * G * 16u, 0x22u);
        for (uint32_t n = 0u; n < N; ++n) scales[size_t(n) * G + 1u] = 255u;
        std::vector<float> mid_ref(size_t(K), 0.5f);
        CompactRouteEntry e{};
        e.expert_id = 0u;
        e.token_mask = 0x1u;
        e.slot_indices[0] = 0u;
        std::vector<float> out_ref(size_t(N), 0.0f);
        const uint32_t e1 = run_w2_v4_canonical_dense_entry_host(
            mid_ref.data(), scales.data(), nibbles.data(), e, 1u, N, K, 1u, 1u, wt,
            out_ref.data());
        CHECK((e1 & kErrScaleNaN) != 0u);
        // Nonfinite input flag.
        std::vector<uint8_t> scales2(size_t(N) * G, 127u);
        std::vector<uint8_t> nibbles2(size_t(N) * G * 16u, 0x22u);
        std::vector<float> mid2(size_t(K), 0.5f);
        mid2[0] = bits_to_f32(0x7F800000u);
        const uint32_t e2 = run_w2_v4_canonical_dense_entry_host(
            mid2.data(), scales2.data(), nibbles2.data(), e, 1u, N, K, 1u, 1u, wt,
            out_ref.data());
        CHECK((e2 & kErrNonFiniteInput) != 0u);
        // Overflow weight (scale 254, nibble 6 = +4 -> 4*2^127 = inf).
        std::vector<uint8_t> scales3(size_t(N) * G, 127u);
        std::vector<uint8_t> nibbles3(size_t(N) * G * 16u, 0x22u);
        for (uint32_t n = 0u; n < N; ++n) {
            scales3[size_t(n) * G + 0u] = 254u;
        }
        // Set neuron 0 nibble 6 in every block: dense block packing helper.
        for (uint32_t n = 0u; n < N; ++n)
            set_dense_block_nibble(nibbles3.data() + size_t(n) * G * 16u, 0u, 6u);
        const uint32_t e3 = run_w2_v4_canonical_dense_entry_host(
            mid_ref.data(), scales3.data(), nibbles3.data(), e, 1u, N, K, 1u, 1u,
            wt, out_ref.data());
        CHECK((e3 & kErrNonFiniteCompute) != 0u);
        // Normal fixture: exact zero errors.
        const uint32_t e4 = run_w2_v4_canonical_dense_entry_host(
            mid_ref.data(), scales2.data(), nibbles2.data(), e, 1u, N, K, 1u, 1u,
            wt, out_ref.data());
        CHECK(e4 == kErrNone);
    }
    std::printf("TEST negative_controls validators=ok err_bits=ok\n");
}

}  // namespace

int main() {
    test_weight_helpers();
    test_scale_word_bad();
    test_pack_layout();
    test_route_builder_order();
    test_tree_and_bitonic();
    test_parity_fixture();
    test_sweep_shapes();
    test_signed_zero_guard_and_mutations();
    test_validators_and_negative_controls();
    if (g_failures != 0) {
        std::fprintf(stderr, "TESTS_FAILED failures=%d\n", g_failures);
        return 1;
    }
    std::printf("TESTS_PASS\n");
    return 0;
}
