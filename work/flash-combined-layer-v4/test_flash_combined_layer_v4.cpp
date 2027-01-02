// Host verification suite for LD-DEC14 v4 combined full-layer contract.
// Compile with GCC, Clang, and Clang UBSan; stdout is byte-identical.

#include "flash_combined_layer_v4_spec.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <span>
#include <vector>

namespace fc = flash_combined;

namespace {

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "HOST_FAIL %s\n", what);
    std::exit(1);
}
void require(bool ok, const char* what) {
    if (!ok) fail(what);
}

std::vector<float> make_positive_x(uint32_t M) {
    std::vector<float> x(size_t(M) * w1fused::kFlashW1Latent);
    for (uint32_t t = 0u; t < M; ++t) {
        for (uint32_t k = 0u; k < w1fused::kFlashW1Latent; ++k) {
            const uint32_t h = fc::mix32(t * 1536u + k + 0x7777u);
            x[size_t(t) * 1536u + k] = 0.001f + float(h & 63u) * 0.00025f;
        }
    }
    return x;
}

void test_memory_budget() {
    const fc::MemoryBudget b = fc::memory_budget();
    require(b.gpu == fc::kGpuBytes, "gpu budget alias");
    require(b.total == b.gpu + b.host, "budget sum");
    require(b.flush == 64ull * fc::kMiB, "flush budget");
    require(b.total < 240ull * fc::kMiB, "240 MiB bound");
    require(b.total < 256ull * fc::kMiB, "256 MiB bound");
    std::printf("BUDGET gpu_bytes=%llu host_bound=%llu total_bytes=%llu total_mib=%.2f\n",
                (unsigned long long)b.gpu, (unsigned long long)b.host,
                (unsigned long long)b.total, b.total_mib());
}

void test_qo_fixture() {
    const fc::QoMeta meta = fc::make_qo_meta();
    require(meta.layout.k_pad == 5632u, "QO k_pad");
    require(meta.nnz == fc::kQoN, "QO nnz");
    require(meta.layout.total_bytes == fc::kQoPackedBytes, "QO packed bytes");
    require(meta.prefix.size() == fc::kQoSmOff, "QO prefix size");
    require(meta.inv[130] == 15u, "QO outlier code");
    for (int e = 110; e <= 124; ++e) require(meta.inv[e] < 15u, "QO common code");
    for (uint32_t r = 0u; r < fc::kQoN; ++r) {
        require(meta.row_ptr[r] == r && meta.row_ptr[r + 1u] == r + 1u, "QO row_ptr");
        const uint32_t col = fc::qo_outlier_col(r);
        require(meta.csr[r] == ((uint32_t(fc::qo_bf16_bits(r, col)) << 16u) | col),
                "QO csr entry");
        require(uint32_t(meta.csr[r] & 0xFFFFu) == col, "QO csr col");
    }
    require(fc::qo_outlier_col(0u) == 0u, "QO first outlier");
    // Decode sampled full-size rows with the generated LUT/planes and patch
    // the deterministic CSR outlier, matching the packed GEMV decode contract.
    uint32_t lut_words[4] = {0u, 0u, 0u, 0u};
    for (uint32_t q = 0u; q < 4u; ++q) {
        lut_words[q] = uint32_t(meta.lut[4u * q]) |
                       (uint32_t(meta.lut[4u * q + 1u]) << 8u) |
                       (uint32_t(meta.lut[4u * q + 2u]) << 16u) |
                       (uint32_t(meta.lut[4u * q + 3u]) << 24u);
    }
    for (uint32_t row : {0u, 1u, 17u, 2815u, 5631u}) {
        std::vector<uint8_t> sm(fc::kQoK), nib(fc::kQoK / 2u);
        for (uint32_t k = 0u; k < fc::kQoK; ++k) {
            const uint16_t w = fc::qo_bf16_bits(row, k);
            const uint8_t exp = uint8_t((w >> 7u) & 0xFFu);
            const uint8_t code = meta.inv[exp];
            sm[k] = (code == 15u)
                        ? 0u
                        : uint8_t(((w >> 15u) << 7u) | (w & 0x7Fu));
            nib[k >> 1u] = uint8_t(
                (k & 1u) == 0u
                    ? code
                    : (nib[k >> 1u] | uint8_t((code & 0xFu) << 4u)));
        }
        uint32_t diffs = 0u;
        for (uint32_t base = 0u; base < fc::kQoK; base += 8u) {
            uint32_t w01, w23, w45, w67;
            const uint32_t sm_lo = bf12_csr::get32(&sm[base]);
            const uint32_t sm_hi = bf12_csr::get32(&sm[base + 4u]);
            const uint32_t nib4 = bf12_csr::get32(&nib[base >> 1u]);
            bf12_csr::decode8(sm_lo, sm_hi, nib4, lut_words[0], lut_words[1],
                              lut_words[2], lut_words[3], w01, w23, w45, w67);
            const uint16_t got[8] = {
                uint16_t(w01 & 0xFFFFu), uint16_t(w01 >> 16),
                uint16_t(w23 & 0xFFFFu), uint16_t(w23 >> 16),
                uint16_t(w45 & 0xFFFFu), uint16_t(w45 >> 16),
                uint16_t(w67 & 0xFFFFu), uint16_t(w67 >> 16)};
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t k = base + j;
                if (k == fc::qo_outlier_col(row)) {
                    if (got[j] != 0u) ++diffs;  // decoded as +0, patched via CSR
                } else if (got[j] != fc::qo_bf16_bits(row, k)) {
                    ++diffs;
                }
            }
        }
        // Verify the CSR entry carries the outlier bits at the patched column.
        require(meta.csr[row] ==
                    ((uint32_t(fc::qo_bf16_bits(row, fc::qo_outlier_col(row)))
                      << 16u) |
                     fc::qo_outlier_col(row)),
                "QO outlier csr bits");
        require(diffs == 0u, "QO decode8 roundtrip");
    }
    // Small BF12 encode/decode + raw-vs-packed matmul + corruption controls.
    constexpr uint32_t N = 128u, K = 256u, T = 4u;
    std::vector<uint16_t> w(size_t(N) * K);
    for (uint32_t i = 0u; i < N * K; ++i) {
        const uint32_t h = fc::mix32(i + 0x55u);
        w[i] = uint16_t(((110u + (h % 15u)) << 7u) | (h & 0x7fu));
    }
    w[3] = 0x0200u;  // rare exponent -> CSR outlier
    const std::vector<uint8_t> container = bf12_csr::encode(w.data(), N, K);
    bf12_csr::View view{};
    require(bf12_csr::validate_container(container.data(), container.size(), &view) ==
                bf12_csr::kValOk,
            "BF12 validate");
    require(view.nnz >= 1u, "BF12 csr exercised");
    std::vector<uint16_t> decoded(w.size());
    require(bf12_csr::decode_container(container.data(), container.size(),
                                       decoded.data(), decoded.size()) ==
                bf12_csr::kValOk,
            "BF12 decode");
    require(decoded == w, "BF12 roundtrip");
    std::vector<float> x(size_t(T) * K), y_raw(size_t(T) * N), y_pk(size_t(T) * N);
    uint32_t seed = 0x9100u;
    for (auto& v : x) v = float((fc::mix32(++seed) & 1023u) + 1u) * 0x1p-10f;
    require(bf12_csr::reference_matmul_raw<T>(w.data(), x.data(), y_raw.data(), N,
                                              K, T) == bf12_csr::kErrNone,
            "BF12 raw matmul");
    require(bf12_csr::reference_matmul_view<T>(view, x.data(), y_pk.data(), T) ==
                bf12_csr::kErrNone,
            "BF12 view matmul");
    require(fc::diff_bits(y_raw.data(), y_pk.data(), y_raw.size()) == 0u,
            "BF12 raw==packed");
    // Corrupt magic and truncated container.
    std::vector<uint8_t> bad = container;
    bad[0] ^= 0xFFu;
    require((bf12_csr::validate_container(bad.data(), bad.size()) &
             bf12_csr::kValMagic) != 0u,
            "BF12 magic negative");
    require((bf12_csr::validate_container(container.data(), container.size() - 8u) &
             bf12_csr::kValTruncated) != 0u,
            "BF12 truncated negative");
    std::printf("QO lut_head=%u inv130=%u layout_bytes=%llu csr=%u small_raw_pk_diffs=0\n",
                unsigned(meta.lut[0]), unsigned(meta.inv[130]),
                (unsigned long long)meta.layout.total_bytes,
                unsigned(bf12_csr::validate_container(container.data(), container.size()) ==
                         bf12_csr::kValOk));
}

void test_w1_w2_bridge() {
    w1fused::CompactRouteTable w1_route{};
    relu2w2::CompactRouteTable w2_route{};
    uint32_t U = 0u;
    require(fc::make_route_table(4u, &w1_route, &w2_route, U) == 0u, "route build");
    require(U == 10u, "route U");
    for (uint32_t z = 0u; z < U; ++z) {
        require(w1_route.entries[z].expert_id == z, "route eid");
        require(w1_route.entries[z].token_mask == 0x0Fu, "route mask");
        for (uint32_t m = 0u; m < 4u; ++m)
            require(w1_route.entries[z].slot_indices[m] == z, "route slot");
        require(std::memcmp(&w1_route.entries[z], &w2_route.entries[z],
                            sizeof(w1_route.entries[z])) == 0,
                "route ABI match");
    }
    std::vector<uint32_t> force_static(fc::kExpertUnion * w1fused::kFlashW1NeuronGroups, 0u);
    std::vector<float> x = make_positive_x(4u);
    const fc::W1Oracle w1 = fc::w1_reference_config(4u, 0.90, w1_route, U, x.data(),
                                                   force_static.data());
    require(w1.err == 0u, "W1 oracle err");
    w1fused_v2::CompactRouteTable w1_route_v2{};
    uint32_t U_v2 = 0u;
    require(fc::make_route_table_v2(4u, &w1_route_v2, U_v2) == 0u && U_v2 == U,
            "route v2 build");
    require(std::memcmp(&w1_route, &w1_route_v2, sizeof(w1_route)) == 0,
            "route v2 ABI bytes");
    const fc::W1Oracle w1_v2 = fc::w1_v2_reference_config(
        4u, 0.90, w1_route_v2, U_v2, x.data(), force_static.data());
    require(w1_v2.err == 0u, "W1 v2 oracle err");
    require(fc::diff_bits(w1.mid.data(), w1_v2.mid.data(), w1.mid.size()) == 0u,
            "W1 v1==v2 mid bit-exact");
    require(w1.active == w1_v2.active && w1.force == w1_v2.force,
            "W1 v1==v2 masks bit-exact");
    const uint64_t w1_v2_hash = fc::fnv64(w1_v2.mid.data(),
                                          w1_v2.mid.size() * sizeof(float));
    const uint32_t zeros_per_row =
        static_cast<uint32_t>(std::llround(0.90 * double(w1fused::kFlashW1Neurons)));
    const uint32_t active_per_row = w1fused::kFlashW1Neurons - zeros_per_row;
    uint64_t zeros = 0u;
    for (float v : w1.mid) if (fc::fc_bits(v) == 0u) ++zeros;
    require(zeros == uint64_t(fc::kMaxSlotRows) * zeros_per_row, "W1 zero rate");
    uint64_t active_bits = 0u;
    for (uint32_t z = 0u; z < U; ++z) {
        uint32_t pop = 0u;
        for (uint32_t g = 0u; g < w1fused::kFlashW1NeuronGroups; ++g)
            pop += uint32_t(__builtin_popcount(w1.active[size_t(z) * 75u + g]));
        require(pop == active_per_row, "W1 active popcount");
        active_bits += pop;
    }
    require(active_bits == uint64_t(U) * active_per_row, "W1 total active");

    const fc::W2V3Oracle w2 = fc::w2_v3_reference_config(
        4u, w2_route, U, w1.mid.data(), w1.active.data(), w1.force.data());
    require(w2.err == 0u, "W2 v3 oracle err");
    require(w2.bridge_builder_mismatch == 0u, "bridge matches v3 builder");
    for (uint32_t z = 0u; z < U; ++z) {
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint32_t cnt = w2.counts[size_t(z) * 32u + j];
            require(cnt <= relu2w2::kFlashRankBlocks[0], "bridge count bound");
            uint32_t bits = 0u;
            uint8_t prev = 0u;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint8_t g =
                    w2.glists[(size_t(z) * 32u + j) * relu2w2::kFlashRankBlocks[0] + i];
                require(i == 0u || g > prev, "bridge glist ascending");
                require(g < relu2w2::kFlashRankBlocks[0], "bridge glist range");
                prev = g;
                bits |= (1u << (uint32_t(g) & 31u));
            }
            for (uint32_t g = 0u; g < relu2w2::kFlashRankBlocks[0]; ++g) {
                const bool in_mask =
                    ((w2.masks[size_t(z) * 75u + g] >> j) & 1u) != 0u;
                bool listed = false;
                for (uint32_t i = 0u; i < cnt; ++i)
                    if (w2.glists[(size_t(z) * 32u + j) *
                                      relu2w2::kFlashRankBlocks[0] +
                                  i] == g)
                        listed = true;
                require(in_mask == listed, "bridge mask/list consistency");
            }
            (void)bits;
        }
    }
    require(w2.slot_out.size() == size_t(fc::kMaxSlotRows) * 1536u, "W2 out size");
    const uint64_t w2_hash = fc::fnv64(w2.slot_out.data(),
                                       w2.slot_out.size() * sizeof(float));

    // Underflow escalation unit test on a small shape: K=128 (G=4), one expert.
    relu2w2::CompactRouteTable small_route{};
    small_route.entries[0].expert_id = 0u;
    small_route.entries[0].token_mask = 0x0Fu;
    for (uint32_t m = 0u; m < 4u; ++m) small_route.entries[0].slot_indices[m] = 0u;
    constexpr uint32_t sk = 128u, sG = 4u;
    std::vector<float> mid(size_t(4u) * sk, 0.0f);
    mid[5] = bf12_csr::bits_f32(0x00800000u);  // exp field 1
    std::vector<uint32_t> w1_active(sG, 0u), w1_force(sG, 0u), w2_force(sG, 0u);
    w1_active[0] = (1u << 5u);
    w2_force[0] = (1u << 3u);
    std::vector<uint8_t> safe(size_t(sG) * 32u, 1u);
    safe[5] = 40u;
    std::vector<uint32_t> masks(sG, 0u), ref_masks(sG, 0u);
    std::vector<uint16_t> counts(32u, 0u), ref_counts(32u, 0u);
    std::vector<uint8_t> glists(size_t(32u) * sG, 0u), ref_glists(size_t(32u) * sG, 0u);
    const uint32_t berr = fc::bridge_entry_host(
        mid.data(), w1_active.data(), w1_force.data(), small_route.entries[0], 4u, sk,
        1u, 1u, w2_force.data(), safe.data(), masks.data(), counts.data(),
        glists.data());
    const uint32_t rberr = relu2w2::build_entry_masks_lists_host(
        mid.data(), small_route.entries[0], 4u, sk, 1u, 1u, w2_force.data(),
        safe.data(), ref_masks.data(), ref_counts.data(), ref_glists.data());
    require(berr == 0u && rberr == 0u, "bridge small err");
    require(masks == ref_masks && counts == ref_counts && glists == ref_glists,
            "bridge small matches builder");
    require(counts[5] == sG, "bridge underflow escalation all groups");
    require((masks[3] & (1u << 5u)) != 0u && (masks[0] & (1u << 3u)) != 0u,
            "bridge escalation/force bits");
    safe[5] = 1u;
    std::fill(masks.begin(), masks.end(), 0u);
    std::fill(counts.begin(), counts.end(), 0u);
    std::fill(glists.begin(), glists.end(), 0u);
    require(fc::bridge_entry_host(mid.data(), w1_active.data(), w1_force.data(),
                                  small_route.entries[0], 4u, sk, 1u, 1u,
                                  w2_force.data(), safe.data(), masks.data(),
                                  counts.data(), glists.data()) == 0u,
            "bridge small safe err");
    require(counts[5] == 1u, "bridge safe escalation off");
    require(fc::bridge_entry_host(mid.data(), w1_active.data(), w1_force.data(),
                                  small_route.entries[0], 4u, sk, 0u, 1u,
                                  w2_force.data(), safe.data(), masks.data(),
                                  counts.data(), glists.data()) != 0u,
            "bridge invalid top_k rejected");

    // M=1 route is also U=10 with C=1 token masks.
    w1fused::CompactRouteTable w1_m1{};
    relu2w2::CompactRouteTable w2_m1{};
    uint32_t U1 = 0u;
    require(fc::make_route_table(1u, &w1_m1, &w2_m1, U1) == 0u && U1 == 10u,
            "M1 route");
    for (uint32_t z = 0u; z < U1; ++z)
        require(w1_m1.entries[z].token_mask == 0x01u, "M1 token mask");
    w1fused_v2::CompactRouteTable w1_m1_v2{};
    uint32_t U1_v2 = 0u;
    require(fc::make_route_table_v2(1u, &w1_m1_v2, U1_v2) == 0u && U1_v2 == U1,
            "M1 route v2");
    require(std::memcmp(&w1_m1, &w1_m1_v2, sizeof(w1_m1)) == 0,
            "M1 route v2 ABI bytes");
    std::vector<float> x1 = make_positive_x(1u);
    const fc::W1Oracle w1_m1_ref = fc::w1_reference_config(
        1u, 0.90, w1_m1, U1, x1.data(), force_static.data());
    const fc::W1Oracle w1_m1_v2_ref = fc::w1_v2_reference_config(
        1u, 0.90, w1_m1_v2, U1_v2, x1.data(), force_static.data());
    require(w1_m1_ref.err == 0u && w1_m1_v2_ref.err == 0u, "M1 W1 oracle err");
    require(fc::diff_bits(w1_m1_ref.mid.data(), w1_m1_v2_ref.mid.data(),
                          w1_m1_ref.mid.size()) == 0u,
            "M1 W1 v1==v2 mid bit-exact");
    require(w1_m1_ref.active == w1_m1_v2_ref.active &&
                w1_m1_ref.force == w1_m1_v2_ref.force,
            "M1 W1 v1==v2 masks bit-exact");

    std::printf("W1W2 U=%u zeros=%llu active_pop=%llu w2_hash=%016llx "
                "bridge_mismatch=%u underflow_groups=%u\n",
                U, (unsigned long long)zeros, (unsigned long long)active_bits,
                (unsigned long long)w2_hash, w2.bridge_builder_mismatch,
                unsigned(sG));
    std::printf("W1_V2_ORACLE M=4 mid_diffs=0 active_diffs=0 force_diffs=0 "
                "hash=%016llx\n",
                (unsigned long long)w1_v2_hash);
    std::printf("W1_V2_ORACLE M=1 mid_diffs=0 active_diffs=0 force_diffs=0 "
                "hash=%016llx\n",
                (unsigned long long)fc::fnv64(
                    w1_m1_v2_ref.mid.data(),
                    w1_m1_v2_ref.mid.size() * sizeof(float)));
}

// Exhaustive 4096 (scale, nibble) decode + deterministic activation parity
// between w1_relu2_fused v1 and w1_relu2_fused_v2.
void test_w1_v2_parity() {
    uint32_t nib_mismatch = 0u;
    for (uint32_t nib = 0u; nib < 16u; ++nib) {
        if (w1fused_v2::w1_e2m1_valu_bits(nib) !=
            w1fused::w1_decode_e2m1_bits(nib))
            ++nib_mismatch;
        if (w1fused_v2::w1_e2m1_valu_bits(nib) !=
            w1fused_v2::w1_decode_e2m1_bits(nib))
            ++nib_mismatch;
    }
    require(nib_mismatch == 0u, "w1 v2 nibble valuation parity");
    uint32_t weight_mismatch = 0u;
    uint32_t fast_mismatch = 0u;
    for (uint32_t sc = 0u; sc < 256u; ++sc) {
        for (uint32_t nib = 0u; nib < 16u; ++nib) {
            uint32_t e1 = 0u, e2 = 0u;
            const uint32_t b1 = w1fused::w1_weight_bits(nib, sc, e1);
            const uint32_t b2 = w1fused_v2::w1_weight_bits(nib, sc, e2);
            if (b1 != b2 || e1 != e2) ++weight_mismatch;
            const bool bad = (sc == 0u || sc >= 253u);
            if (!bad) {
                const uint32_t f1 = w1fused::w1_weight_fast_bits(nib, sc);
                const uint32_t f2 = w1fused_v2::w1_weight_fast_bits(nib, sc);
                const uint32_t fv = w1fused_v2::f32_to_bits(
                    w1fused_v2::w1_mul(w1fused_v2::w1_e2m1_valu_f32(nib),
                                       w1fused_v2::bits_to_f32(sc << 23u)));
                if (f1 != f2 || f2 != fv) ++fast_mismatch;
            }
        }
    }
    require(weight_mismatch == 0u, "w1 v2 weight parity");
    require(fast_mismatch == 0u, "w1 v2 fast valuation parity");

    uint32_t act_mismatch = 0u;
    const uint32_t specials[] = {
        0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x7f800000u,
        0xff800000u, 0x7fc00000u, 0x7f800001u, 0xffc00123u, 0x7f7fffffu,
        0xff7fffffu, 0x00000001u, 0x00000010u, 0x00010000u, 0x3d000000u,
        0xbe800000u};
    for (uint32_t b : specials) {
        const float y = w1fused::bits_to_f32(b);
        if (w1fused::f32_to_bits(w1fused::w1_tanh_f32(y)) !=
            w1fused_v2::f32_to_bits(w1fused_v2::w1_tanh_f32(y)))
            ++act_mismatch;
        if (w1fused::f32_to_bits(w1fused::w1_relu2_f32(y)) !=
            w1fused_v2::f32_to_bits(w1fused_v2::w1_relu2_f32(y)))
            ++act_mismatch;
    }
    std::vector<float> act_v2(4096u);
    for (uint32_t i = 0u; i < 4096u; ++i) {
        uint32_t b = fc::mix32(i * 2654435761u + 0x5bd1e995u);
        if ((b & 0x7f800000u) == 0x7f800000u) b &= 0xfeffffffu;
        const float y = w1fused::bits_to_f32(b);
        act_v2[i] = w1fused_v2::w1_relu2_f32(y);
        if (w1fused::f32_to_bits(w1fused::w1_tanh_f32(y)) !=
            w1fused_v2::f32_to_bits(w1fused_v2::w1_tanh_f32(y)))
            ++act_mismatch;
        if (w1fused::f32_to_bits(w1fused::w1_relu2_f32(y)) !=
            w1fused_v2::f32_to_bits(act_v2[i]))
            ++act_mismatch;
    }
    require(act_mismatch == 0u, "w1 v2 activation parity");
    std::printf("W1_V2_PARITY decode_pairs=4096 nib_mismatches=0 "
                "weight_mismatches=0 fast_mismatches=0 act_mismatches=0 "
                "act_hash=%016llx\n",
                (unsigned long long)fc::fnv64(
                    act_v2.data(), act_v2.size() * sizeof(float)));
}

// Mirrors capture_arm's bridge_glists comparison contract: validate every
// lane count against the reference and G, then compare only the written
// [0 .. cnt - 1] prefix so untouched tail bytes cannot create false diffs.
uint32_t bridge_glist_prefix_diff(const std::vector<uint16_t>& counts,
                                  const std::vector<uint8_t>& glists,
                                  const std::vector<uint16_t>& ref_counts,
                                  const std::vector<uint8_t>& ref_glists) {
    if (counts.size() != ref_counts.size() ||
        glists.size() != ref_glists.size())
        return 0xFFFFFFFFu;
    constexpr size_t G = relu2w2::kFlashRankBlocks[0];
    uint32_t diff = 0u;
    for (size_t lane = 0u; lane < counts.size(); ++lane) {
        const size_t cnt = counts[lane];
        const size_t ref_cnt = ref_counts[lane];
        if (cnt != ref_cnt || cnt > G) return 0xFFFFFFFFu;
        const size_t base = lane * G;
        for (size_t i = 0u; i < cnt; ++i)
            if (glists[base + i] != ref_glists[base + i]) ++diff;
    }
    return diff;
}

uint32_t sat_add_u32(uint32_t a, uint32_t b) {
    if (a == 0xFFFFFFFFu || b == 0xFFFFFFFFu) return 0xFFFFFFFFu;
    const uint32_t s = a + b;
    return s < a ? 0xFFFFFFFFu : s;
}

template <class T>
uint32_t bridge_vec_diff(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return 0xFFFFFFFFu;
    uint32_t d = 0u;
    for (size_t i = 0u; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) ++d;
    return d;
}

// Mirrors capture_arm's df.bridge combination: sentinel diffs saturate,
// never wrap back to 0 (PASS).
uint32_t bridge_total_diff(const std::vector<uint32_t>& masks,
                           const std::vector<uint16_t>& counts,
                           const std::vector<uint8_t>& glists,
                           const std::vector<uint32_t>& ref_masks,
                           const std::vector<uint16_t>& ref_counts,
                           const std::vector<uint8_t>& ref_glists) {
    const uint32_t m_diff = bridge_vec_diff(masks, ref_masks);
    const uint32_t c_diff = bridge_vec_diff(counts, ref_counts);
    const uint32_t gl_diff =
        bridge_glist_prefix_diff(counts, glists, ref_counts, ref_glists);
    return sat_add_u32(sat_add_u32(m_diff, c_diff), gl_diff);
}

void test_bridge_glist_prefix() {
    constexpr size_t G = relu2w2::kFlashRankBlocks[0];
    const size_t lanes = size_t(fc::kExpertUnion) * 32u;
    std::vector<uint16_t> counts(lanes, 0u);
    std::vector<uint8_t> glists(lanes * G, 0xFFu);  // poisoned tail bytes
    std::vector<uint8_t> ref_glists(lanes * G, 0u);
    for (size_t lane = 0u; lane < lanes; ++lane) {
        const uint16_t cnt = uint16_t((lane * 7u) % (G + 1u));
        counts[lane] = cnt;
        for (size_t i = 0u; i < cnt; ++i) {
            glists[lane * G + i] = uint8_t(i);
            ref_glists[lane * G + i] = uint8_t(i);
        }
    }
    require(std::memcmp(glists.data(), ref_glists.data(), glists.size()) != 0,
            "bridge prefix poisoned tail differs in full buffer");
    require(bridge_glist_prefix_diff(counts, glists, counts, ref_glists) == 0u,
            "bridge prefix ignores poisoned tail");
    // Stale non-zero indices in the tail (e.g. previous sparsity) are ignored.
    for (size_t lane = 0u; lane < lanes; ++lane) {
        const size_t cnt = counts[lane];
        if (cnt < G) glists[lane * G + cnt] = uint8_t(G - 1u);
    }
    require(bridge_glist_prefix_diff(counts, glists, counts, ref_glists) == 0u,
            "bridge prefix ignores stale tail indices");
    // Corrupt an active prefix entry: must be detected.
    {
        std::vector<uint8_t> bad = glists;
        const size_t lane = lanes - 1u;
        require(counts[lane] > 0u, "bridge prefix test lane nonempty");
        bad[lane * G + 0u] ^= 0xFFu;
        require(bridge_glist_prefix_diff(counts, bad, counts, ref_glists) == 1u,
                "bridge prefix detects corrupted entry");
    }
    // Count mismatch and out-of-range count are rejected.
    {
        std::vector<uint16_t> bad_counts = counts;
        bad_counts[0] =
            uint16_t(counts[0] + 1u <= G ? counts[0] + 1u : counts[0] - 1u);
        require(bridge_glist_prefix_diff(bad_counts, glists, counts,
                                         ref_glists) == 0xFFFFFFFFu,
                "bridge prefix rejects count mismatch");
        // Counts agreeing with the reference but exceeding G are still invalid.
        std::vector<uint16_t> over_counts = counts;
        std::vector<uint16_t> over_ref = counts;
        over_counts[0] = uint16_t(G + 1u);
        over_ref[0] = uint16_t(G + 1u);
        require(bridge_glist_prefix_diff(over_counts, glists, over_ref,
                                         ref_glists) == 0xFFFFFFFFu,
                "bridge prefix rejects count greater than G");
    }
    // Combined df.bridge sum as capture_arm computes it: intact masks
    // (m_diff=0) plus one corrupted lane count (c_diff=1, gl_diff=sentinel)
    // must saturate to the sentinel rather than wrap to 0 (PASS).
    uint32_t combined_plus = 0u;
    uint32_t combined_minus = 0u;
    uint32_t combined_poison = 0u;
    {
        const std::vector<uint32_t> masks(size_t(fc::kExpertUnion) * G,
                                          0xA5A5A5A5u);
        const std::vector<uint32_t> ref_masks = masks;
        require(counts[0] < G, "bridge combined plus lane room");
        {
            std::vector<uint16_t> bad_counts = counts;
            bad_counts[0] = uint16_t(counts[0] + 1u);
            combined_plus = bridge_total_diff(masks, bad_counts, glists,
                                              ref_masks, counts, ref_glists);
            require(combined_plus == 0xFFFFFFFFu,
                    "bridge combined count+1 sentinel");
        }
        require(counts[1] > 0u, "bridge combined minus lane nonempty");
        {
            std::vector<uint16_t> bad_counts = counts;
            bad_counts[1] = uint16_t(counts[1] - 1u);
            combined_minus = bridge_total_diff(masks, bad_counts, glists,
                                               ref_masks, counts, ref_glists);
            require(combined_minus == 0xFFFFFFFFu,
                    "bridge combined count-1 sentinel");
        }
        {
            std::vector<uint16_t> bad_counts = counts;
            bad_counts[0] = 0xFFFFu;
            combined_poison = bridge_total_diff(masks, bad_counts, glists,
                                                ref_masks, counts, ref_glists);
            require(combined_poison == 0xFFFFFFFFu,
                    "bridge combined poisoned count sentinel");
        }
        require(bridge_total_diff(masks, counts, glists, ref_masks, counts,
                                  ref_glists) == 0u,
                "bridge combined intact passes");
    }
    std::printf("BRIDGE_PREFIX poisoned_tail=0 stale_tail=0 corrupted_prefix=1 "
                "count_mismatch=1 count_gt_G=1 combined_count_plus=%u "
                "combined_count_minus=%u combined_poison=%u\n",
                combined_plus, combined_minus, combined_poison);
}

void test_sat_add_u32() {
    require(sat_add_u32(0u, 0u) == 0u, "sat_add zero");
    require(sat_add_u32(2u, 3u) == 5u, "sat_add small");
    require(sat_add_u32(0u, 1u) == 1u, "sat_add one");
    require(sat_add_u32(0xFFFFFFFDu, 1u) == 0xFFFFFFFEu, "sat_add below max");
    require(sat_add_u32(0xFFFFFFFFu, 0u) == 0xFFFFFFFFu, "sat_add sentinel lhs");
    require(sat_add_u32(0u, 0xFFFFFFFFu) == 0xFFFFFFFFu, "sat_add sentinel rhs");
    require(sat_add_u32(0xFFFFFFFFu, 0x12345678u) == 0xFFFFFFFFu,
            "sat_add sentinel sticky");
    require(sat_add_u32(0xFFFFFFFEu, 1u) == 0xFFFFFFFFu, "sat_add max");
    require(sat_add_u32(0xFFFFFFFEu, 2u) == 0xFFFFFFFFu, "sat_add overflow");
    require(sat_add_u32(0x80000000u, 0x80000000u) == 0xFFFFFFFFu,
            "sat_add high overflow");
    require(sat_add_u32(0x7FFFFFFFu, 0x80000000u) == 0xFFFFFFFFu,
            "sat_add wrap sentinel");
    std::printf("SAT_ADD simple=1 overflow=1 sentinel=1 combined=bridge_prefix\n");
}

void test_shared_w2() {
    require(fc::shared_bf16_bits_finite(), "shared weights finite");
    std::vector<float> x(static_cast<size_t>(fc::kSharedK));
    std::vector<uint32_t> force((fc::kSharedK + 31u) / 32u, 0u);
    const uint32_t zero_cols =
        static_cast<uint32_t>(std::llround(0.85 * double(fc::kSharedK)));
    for (uint32_t k = 0u; k < fc::kSharedK; ++k) {
        x[k] = (k < zero_cols) ? 0.0f : (0.0625f + float(k & 31u) * 0.03125f);
    }
    const std::vector<uint32_t> list = w2v2::build_active_list_host(
        w2v2::F32(x.data(), x.size()), fc::kSharedK, 1u,
        w2v2::U32(force.data(), force.size()));
    require(list.size() == fc::kSharedK - zero_cols, "shared active list size");
    const std::vector<float> y =
        fc::shared_w2_reference<1u, w2v2::kSplits>(x.data(), force.data());
    require(y.size() == fc::kSharedN, "shared out shape");
    for (float v : y) require(std::isfinite(v), "shared out finite");
    // Independently recompute selected output rows with the same Split-K tree.
    for (uint32_t n : {0u, 17u, 2047u, 5631u}) {
        std::vector<float> part(size_t(16u) * fc::kSharedN, 0.0f);
        const uint32_t len = fc::kSharedK / 16u;
        for (uint32_t s = 0u; s < 16u; ++s) {
            float acc = 0.0f;
            for (uint32_t k = s * len; k < (s + 1u) * len; ++k) {
                const float wf = w2v2::expand_bf16(fc::shared_bf16_bits(k, n));
                acc = w2v2::w2v2_fma(wf, x[k], acc);
            }
            part[size_t(s) * fc::kSharedN + n] = acc;
        }
        const float ref =
            w2v2::splitk_reduce_tree<16u>(part.data() + n, fc::kSharedN);
        require(fc::fc_bits(ref) == fc::fc_bits(y[n]), "shared sampled row parity");
    }
    std::printf("SHARED_W2 active=%zu zeros=%u hash=%016llx sample_rows=4 parity=0\n",
                list.size(), zero_cols,
                (unsigned long long)fc::fnv64(y.data(), y.size() * sizeof(float)));
}

void test_residual() {
    std::vector<float> residual(size_t(fc::kHidden), 0.0f);
    std::vector<float> shared(size_t(fc::kHidden), 0.0f);
    std::vector<float> routed(size_t(10u) * 1536u, 0.0f);
    std::vector<float> mixer(size_t(dsa::H) * dsa::D, 0.0f);
    for (uint32_t i = 0u; i < fc::kHidden; ++i) {
        residual[i] = float(i & 31u) * 0.25f;
        shared[i] = 0.5f;
        mixer[i] = float((i * 7u) & 15u) * 0.125f;
    }
    for (uint32_t sl = 0u; sl < 10u; ++sl)
        for (uint32_t j = 0u; j < 1536u; ++j)
            routed[size_t(sl) * 1536u + j] = float((sl + j) & 3u) * 0.0625f;
    std::vector<float> out(fc::kHidden);
    fc::residual_add_reference(1u, residual.data(), shared.data(), routed.data(), 10u,
                               mixer.data(), dsa::H * dsa::D, dsa::H * dsa::D,
                               out.data());
    for (uint32_t i = 0u; i < fc::kHidden; ++i) {
        float acc = residual[i];
        float rsum = 0.0f;
        for (uint32_t sl = 0u; sl < 10u; ++sl)
            rsum = fc::fc_add(rsum, routed[size_t(sl) * 1536u + (i % 1536u)]);
        acc = fc::fc_add(acc, shared[i]);
        acc = fc::fc_add(acc, mixer[i]);
        acc = fc::fc_add(acc, rsum);
        require(fc::fc_bits(acc) == fc::fc_bits(out[i]), "residual reference parity");
    }
    const float old = out[123u];
    routed[123u] += 1.0f;
    std::vector<float> out2(fc::kHidden);
    fc::residual_add_reference(1u, residual.data(), shared.data(), routed.data(), 10u,
                               mixer.data(), dsa::H * dsa::D, dsa::H * dsa::D,
                               out2.data());
    require(fc::fc_bits(old) != fc::fc_bits(out2[123u]), "residual negative control");
    std::printf("RESIDUAL hash=%016llx negative_control=1\n",
                (unsigned long long)fc::fnv64(out.data(), out.size() * sizeof(float)));
}

void test_m1_splitk_dsa() {
    // Deterministic M=1 split assignment at the production U=2048 shape.
    constexpr uint32_t kU = 2048u;
    std::vector<dsa::Entry> plan_m1_big(kU);
    for (uint32_t p = 0u; p < kU; ++p) plan_m1_big[p] = {int(p), 1u};
    std::vector<int> bounds_m1_big;
    require(dsa::split_bounds(plan_m1_big, int(fc::kDsaSplits), bounds_m1_big),
            "M1 U=2048 bounds");
    require(bounds_m1_big.size() == size_t(fc::kDsaSplits) + 1u,
            "M1 bounds size");
    require(bounds_m1_big[1] == 103 && bounds_m1_big[3] == 307 &&
                bounds_m1_big[10] == 1024 && bounds_m1_big[20] == 2048,
            "M1 U=2048 pinned splits");

    // Scaled fixture exercising the M=1 Split-K reduction tree bit-for-bit
    // against dsa_m4_splitk on token 0 with the SAME fixed split bounds.
    constexpr uint32_t U = 128u;
    std::vector<float> q_m4(size_t(dsa::N) * dsa::D, 0.0f);
    std::vector<dsa::F16> kv(fc::kDsaRows);
    dsa::fixture(q_m4, kv);
    std::vector<float> q_m1(q_m4.begin(),
                            q_m4.begin() + size_t(dsa::H) * dsa::D);
    std::vector<dsa::Entry> plan_m1(U), plan_m4(U);
    for (uint32_t p = 0u; p < U; ++p) {
        plan_m1[p] = {int(p), 1u};
        plan_m4[p] = {int(p), 0x0Fu};
    }
    std::vector<int> bounds_m1;
    require(dsa::split_bounds(plan_m1, int(fc::kDsaSplits), bounds_m1),
            "DSA U=128 bounds");
    constexpr int S = int(fc::kDsaSplits);
    std::vector<dsa::State> split_m1(size_t(S) * dsa::H);
    std::vector<int> counts_m1(size_t(S), 0);
    std::vector<dsa::State> merged_m1(dsa::H);
    std::vector<float> out_m1(size_t(dsa::H) * dsa::D, 0.0f);
    require(fc::dsa_m1_splitk_emu<dsa::F16>(
                q_m1.data(), kv.data(), int(U), plan_m1, int(U) - 1, S,
                bounds_m1.data(), split_m1.data(), counts_m1.data(),
                merged_m1.data(), out_m1.data()) == dsa::ok,
            "DSA M1 splitk emu");
    std::vector<dsa::State> split_m4(size_t(S) * dsa::N);
    std::vector<int> counts_m4(size_t(S) * dsa::M, 0);
    std::vector<dsa::State> merged_m4(dsa::N);
    std::vector<float> out_m4(size_t(dsa::N) * dsa::D, 0.0f);
    require(dsa::dsa_m4_splitk_emu<dsa::F16>(
                q_m4.data(), kv, plan_m4, int(fc::kDsaPast), S,
                bounds_m1.data(), split_m4.data(), counts_m4.data(),
                merged_m4.data(), out_m4.data()) == dsa::ok,
            "DSA M4 splitk emu");
    const uint32_t out_diffs =
        fc::diff_bits(out_m1.data(), out_m4.data(), out_m1.size());
    require(out_diffs == 0u, "DSA M1==M4 U128 out bit-exact");
    uint32_t split_diffs = 0u;
    for (int s = 0; s < S; ++s)
        for (int h = 0; h < dsa::H; ++h)
            if (std::memcmp(&split_m1[size_t(s) * dsa::H + h],
                            &split_m4[size_t(s) * dsa::N + h],
                            sizeof(dsa::State)) != 0)
                ++split_diffs;
    uint32_t merged_diffs = 0u;
    for (int h = 0; h < dsa::H; ++h)
        if (std::memcmp(&merged_m1[h], &merged_m4[h], sizeof(dsa::State)) != 0)
            ++merged_diffs;
    uint32_t count_diffs = 0u;
    for (int s = 0; s < S; ++s)
        if (counts_m1[s] != counts_m4[s]) ++count_diffs;
    require(split_diffs == 0u, "DSA M1==M4 U128 split states bit-exact");
    require(merged_diffs == 0u, "DSA M1==M4 U128 merged states bit-exact");
    require(count_diffs == 0u, "DSA M1==M4 U128 counts bit-exact");

    std::vector<int> legacy_list(U);
    for (uint32_t p = 0u; p < U; ++p) legacy_list[p] = int(p);
    std::vector<dsa::State> legacy_states(dsa::H);
    std::vector<float> legacy_out(size_t(dsa::H) * dsa::D, 0.0f);
    require(dsa::dsa_m1_ref<dsa::F16>(
                q_m1.data(), kv, legacy_list, int(U) - 1,
                legacy_states.data(), legacy_out.data()) == dsa::ok,
            "DSA M1 legacy ref");
    require(fc::max_abs_diff(out_m1.data(), legacy_out.data(),
                             out_m1.size()) <= 2.0e-5,
            "DSA M1 splitk accuracy");

    // Production U=2048 accuracy check against the legacy serial reference.
    std::vector<int> legacy_list_big(kU);
    for (uint32_t p = 0u; p < kU; ++p) legacy_list_big[p] = int(p);
    std::vector<dsa::State> split_big(size_t(S) * dsa::H);
    std::vector<int> counts_big(size_t(S), 0);
    std::vector<dsa::State> merged_big(dsa::H), leg_states_big(dsa::H);
    std::vector<float> out_big(size_t(dsa::H) * dsa::D, 0.0f);
    std::vector<float> leg_out_big(size_t(dsa::H) * dsa::D, 0.0f);
    require(fc::dsa_m1_splitk_emu<dsa::F16>(
                q_m1.data(), kv.data(), int(kU), plan_m1_big, int(kU) - 1, S,
                bounds_m1_big.data(), split_big.data(), counts_big.data(),
                merged_big.data(), out_big.data()) == dsa::ok,
            "DSA M1 U2048 splitk emu");
    require(dsa::dsa_m1_ref<dsa::F16>(
                q_m1.data(), kv, legacy_list_big, int(kU) - 1,
                leg_states_big.data(), leg_out_big.data()) == dsa::ok,
            "DSA M1 U2048 legacy ref");
    require(fc::max_abs_diff(out_big.data(), leg_out_big.data(),
                             out_big.size()) <= 2.0e-5,
            "DSA M1 U2048 splitk accuracy");

    dsa::Plan bad_plan;
    bad_plan.push_back({0, 2u});
    require(!fc::dsa_m1_plan_valid(bad_plan, 1, 0), "M1 plan mask neg");
    bad_plan.clear();
    bad_plan.push_back({0, 1u});
    bad_plan.push_back({0, 1u});
    require(!fc::dsa_m1_plan_valid(bad_plan, 1, 0), "M1 plan order neg");
    bad_plan.clear();
    bad_plan.push_back({1, 1u});
    require(!fc::dsa_m1_plan_valid(bad_plan, 2, 0), "M1 plan query neg");
    std::vector<dsa::State> fake_states(dsa::H), fake_merged(dsa::H);
    int bad_counts[1] = {dsa::K + 1};
    require((fc::dsa_m1_splitk_merge_emu(fake_states.data(), 1, bad_counts,
                                         fake_merged.data(), nullptr) &
             dsa::invalid) != 0u,
            "M1 merge count neg");

    std::printf(
        "M1_SPLITK U2048 b1=%d b3=%d b10=%d b20=%d "
        "U128 out_diffs=%u split_diffs=%u merged_diffs=%u count_diffs=%u "
        "U2048_legacy_ok=1 hash=%016llx u2048_hash=%016llx\n",
        bounds_m1_big[1], bounds_m1_big[3], bounds_m1_big[10],
        bounds_m1_big[20], out_diffs, split_diffs, merged_diffs, count_diffs,
        (unsigned long long)fc::fnv64(out_m1.data(),
                                      out_m1.size() * sizeof(float)),
        (unsigned long long)fc::fnv64(out_big.data(),
                                      out_big.size() * sizeof(float)));
}

void test_a32_and_gdp() {
    std::vector<float> q(size_t(dsa::N) * dsa::D);
    std::vector<dsa::F16> kv(9u);
    dsa::fixture(q, kv);
    for (bool dense : {false, true}) {
        const fc::A32Schedule sch{dense};
        std::vector<float> m1;
        for (int t = 0; t < dsa::M; ++t) {
            const auto row = sch.m1(
                std::span<const float>(q.data() + t * dsa::H * dsa::D,
                                       dsa::H * dsa::D),
                std::span<const dsa::F16>(kv.data(), fc::A32Schedule::past + t + 1));
            m1.insert(m1.end(), row.begin(), row.end());
        }
        const auto m1s = sch.m1_splitk(q, kv);
        const auto m4 = sch.m4(q, kv);
        require(m1.size() == m4.size() && m1s.size() == m4.size(), "A32 size");
        const uint32_t m14 = fc::diff_bits(m1.data(), m4.data(), m1.size());
        const uint32_t m1s_m4 = fc::diff_bits(m1s.data(), m4.data(), m1s.size());
        require(m14 == 0u, "A32 M1==M4 bit-exact");
        require(m1s_m4 == 0u, "A32 M1 splitk==M4 bit-exact");
        std::printf("A32 dense=%d M1_M4_diffs=%u M1SplitK_M4_diffs=%u "
                    "hash=%016llx\n",
                    dense ? 1 : 0, m14, m1s_m4,
                    (unsigned long long)fc::fnv64(
                        m4.data(), m4.size() * sizeof(float)));
    }
    gdp::Batch b(4);
    gdp::State base(4);
    gdp::synthetic(b, base, 0);
    gdp::Cache cache;
    const gdp::Floats m4 = gdp::gdp_step_m4(b, base, cache);
    gdp::State ref = base;
    gdp::Floats m1;
    for (int t = 0; t < gdp::M; ++t) {
        const auto one = gdp::gdp_step_m1(b, ref, t);
        m1.insert(m1.end(), one.begin(), one.end());
    }
    require(m4.size() == m1.size(), "GDP size");
    require(fc::diff_bits(m4.data(), m1.data(), m4.size()) == 0u, "GDP M1==M4");
    for (float v : m4) require(std::isfinite(v), "GDP finite");
    std::printf("GDP h=4 M1_M4_diffs=0 hash=%016llx\n",
                (unsigned long long)fc::fnv64(m4.data(), m4.size() * sizeof(float)));
}

}  // namespace

int main() {
    try {
        std::printf("FLASH_COMBINED_LAYER_HOST_TESTS\n");
        test_memory_budget();
        test_qo_fixture();
        test_w1_w2_bridge();
        test_w1_v2_parity();
        test_sat_add_u32();
        test_bridge_glist_prefix();
        test_shared_w2();
        test_residual();
        test_m1_splitk_dsa();
        test_a32_and_gdp();
        std::printf("HOST_TESTS_PASS\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "HOST_EXCEPTION %s\n", e.what());
        return 1;
    }
    return 0;
}
