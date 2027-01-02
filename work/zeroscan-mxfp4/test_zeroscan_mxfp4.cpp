// Zero-scan compact-metadata MXFP4 routed-expert CPU verification suite.
//
// Verifies 0-bitdiff parity against:
//   * research128/obl/full-a/observed.hpp primitives (direct include under clang++;
//     the g++ TU uses a line-cited transcription because full observed.hpp exceeds the
//     512 MiB prlimit --as cap in g++ 16.2; both binaries print identical output), and
//   * lab/group-310 + ld320-kit host reference (flash_ld310_host.hpp/run_3d_host/
//     run_fused_host/fnv pins).
// Also prints the exact dynamic wave-instruction and memory-wait model table for
// U = 10..40 against 4x M1 and group-310.
//
// Build/run via ./run.sh (CPU 4, prlimit --as=536870912 --core=0 --cpu=90, nice 19).

#include "zeroscan_mxfp4_spec.hpp"

#if defined(ZEROSCAN_OBSERVED_DIRECT)
#include "observed.hpp"
#endif

#include "flash_ld310_host.hpp"
#include "flash_ld310_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace {

// ---------------------------------------------------------------------------
// observed.hpp reference primitives. Direct calls when ZEROSCAN_OBSERVED_DIRECT
// (clang++ build); otherwise verbatim transcription of observed.hpp:272-326.
// ---------------------------------------------------------------------------
#if defined(ZEROSCAN_OBSERVED_DIRECT)
namespace obsref {
inline float ggml_e8m0_half(uint8_t e) noexcept { return flash_ref::ggml_e8m0_half(e); }
inline int8_t mxfp4_val(uint32_t i) noexcept { return flash_ref::kMxfp4Val[i]; }
inline float reduce32(float x[32]) noexcept { return flash_ref::reduce32(x); }
inline bool clamped_relu2_checked(float x, float clamp_scale, float& out) noexcept {
    return flash_ref::clamped_relu2_checked(x, clamp_scale, out);
}
inline bool decode_mxfp4_block_32(const uint8_t blk[17], float out[32]) noexcept {
    return flash_ref::decode_mxfp4_block_32(blk, out);
}
}  // namespace obsref
#else
namespace obsref {
// Verbatim from research128/obl/full-a/observed.hpp:272-303, 318-326.
inline constexpr int8_t kMxfp4Val[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};
inline int8_t mxfp4_val(uint32_t i) noexcept { return kMxfp4Val[i]; }
inline bool is_finite_f32(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    return (u & 0x7F800000u) != 0x7F800000u;
}
inline float ggml_e8m0_half(uint8_t e) noexcept {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (uint32_t(e - 1u) << 23);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}
inline bool decode_mxfp4_block_32(const uint8_t blk[17], float out[32]) noexcept {
    const uint8_t e = blk[0];
    if (e == 0xFFu) return false;
    const float sc = ggml_e8m0_half(e);
    for (uint32_t j = 0u; j < 16u; ++j) {
        const uint8_t byte = blk[1u + j];
        const float v_lo = sc * static_cast<float>(kMxfp4Val[byte & 0x0Fu]);
        const float v_hi = sc * static_cast<float>(kMxfp4Val[byte >> 4]);
        if (!is_finite_f32(v_lo) || !is_finite_f32(v_hi)) return false;
        out[j] = v_lo;
        out[j + 16u] = v_hi;
    }
    return true;
}
inline float reduce32(float x[32]) noexcept {
    for (uint32_t s = 16u; s > 0u; s >>= 1u)
        for (uint32_t j = 0u; j < s; ++j) x[j] += x[j + s];
    return x[0];
}
inline bool clamped_relu2_checked(float x, float clamp_scale, float& out) noexcept {
    if (!is_finite_f32(x)) return false;
    const float z = clamp_scale * std::tanh(x * (1.0f / clamp_scale));
    if (!is_finite_f32(z)) return false;
    out = (z > 0.0f) ? (z * z) : 0.0f;
    return is_finite_f32(out);
}
}  // namespace obsref
#endif

static_assert(sizeof(zeroscan::SwizzlePanel16) == sizeof(flash_ld310::SwizzlePanel16));
static_assert(alignof(zeroscan::SwizzlePanel16) == alignof(flash_ld310::SwizzlePanel16));
static_assert(std::is_standard_layout_v<zeroscan::SwizzlePanel16>);
static_assert(std::is_standard_layout_v<flash_ld310::SwizzlePanel16>);
static_assert(std::is_trivially_copyable_v<zeroscan::SwizzlePanel16>);
static_assert(std::is_trivially_copyable_v<flash_ld310::SwizzlePanel16>);

inline const flash_ld310::SwizzlePanel16* as_ld_ptr(
    const zeroscan::SwizzlePanel16* p) {
    return reinterpret_cast<const flash_ld310::SwizzlePanel16*>(p);
}

int g_checks = 0;
int g_fails = 0;

void ck(bool ok, const char* name, const std::string& detail = std::string()) {
    ++g_checks;
    if (ok) {
        std::printf("PASS %s\n", name);
    } else {
        ++g_fails;
        if (detail.empty())
            std::printf("FAIL %s\n", name);
        else
            std::printf("FAIL %s %s\n", name, detail.c_str());
    }
}

int bitdiff_v(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 999999;
    int d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (zeroscan::f32_to_bits(a[i]) != zeroscan::f32_to_bits(b[i])) ++d;
    }
    return d;
}

std::vector<zeroscan::SwizzlePanel16> make_panels_zs(uint32_t E, uint32_t tiles,
                                                   uint32_t blocks, uint64_t seed) {
    std::vector<zeroscan::SwizzlePanel16> out(size_t(E) * tiles * blocks);
    for (uint32_t e = 0u; e < E; ++e) {
        for (uint32_t t = 0u; t < tiles; ++t) {
            for (uint32_t g = 0u; g < blocks; ++g) {
                zeroscan::SwizzlePanel16& p = out[(size_t(e) * tiles + t) * blocks + g];
                for (uint32_t r = 0u; r < zeroscan::kSwizzleTileN; ++r) {
                    const uint64_t z =
                        flash_ld310::sm64(seed + ((uint64_t(e) << 40) ^ (uint64_t(t) << 20) ^
                                                  (uint64_t(g) << 8) ^ r));
                    p.scales[r] = uint8_t(123u + (z % 5u));
                    for (uint32_t b = 0u; b < 16u; ++b)
                        p.data[r][b] = uint8_t(flash_ld310::sm64(z + 17u + b) & 0xFFu);
                }
            }
        }
    }
    return out;
}

// observed.hpp:2262-2280 with separate_slot_muladd = true (LD310/source combine order).
void observed_separate_combine(const float* slot, const int32_t* ids, const float* wts,
                               uint32_t M, uint32_t N, uint32_t top_k, uint32_t E,
                               float* out) {
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t col = 0u; col < N; ++col) {
            float acc = 0.0f;
            for (uint32_t sl = 0u; sl < top_k; ++sl) {
                const int32_t eid = ids[size_t(m) * top_k + sl];
                if (eid == -1) continue;
                if (eid < -1 || uint32_t(eid) >= E) continue;
                const float wv = wts[size_t(m) * top_k + sl];
                const float src =
                    slot[(size_t(m) * top_k + sl) * N + col];
                const float p = wv * src;
                acc = acc + p;
            }
            out[size_t(m) * N + col] = acc;
        }
    }
}

struct TableRun {
    std::vector<float> mid;
    std::vector<float> slot;
    std::vector<float> out;
    uint32_t err = 0u;
};

TableRun run_table_layer(const flash_ld310::Geometry& g, uint32_t M,
                         const std::vector<zeroscan::SwizzlePanel16>& w1,
                         const std::vector<zeroscan::SwizzlePanel16>& w2,
                         const std::vector<float>& x, const std::vector<int32_t>& ids,
                         const std::vector<float>& wts,
                         const zeroscan::CompactRouteTable& table, uint32_t U,
                         float clamp_scale) {
    TableRun o;
    o.mid.assign(size_t(M) * g.top_k * g.n_rank, 0.0f);
    o.slot.assign(size_t(M) * g.top_k * g.n_w2, 0.0f);
    o.out.assign(size_t(M) * g.n_w2, 0.0f);
    o.err |= zeroscan::run_w1_host(x.data(), w1.data(), table, U, M, g.n_rank, g.k_w1,
                                   g.top_k, g.num_experts, clamp_scale, o.mid.data());
    o.err |= zeroscan::run_w2_host(o.mid.data(), w2.data(), table, U, M, g.n_w2, g.n_rank,
                                   g.top_k, g.num_experts, o.slot.data());
    o.err |= zeroscan::run_combine_host(o.slot.data(), ids.data(), wts.data(), M, g.n_w2,
                                        g.top_k, g.num_experts, o.out.data());
    return o;
}

void check_layer_vs_ld(const char* tag, const zeroscan::HostLayerOutput& z,
                       const flash_ld310::LayerOutput& ref, uint32_t expect_U,
                       uint32_t expect_err_mask,
                       const flash_ld310::LayerOutput* ref3d = nullptr) {
    const int dm = bitdiff_v(z.mid, ref.mid);
    const int ds = bitdiff_v(z.slot, ref.slot);
    const int dout = bitdiff_v(z.out, ref.out);
    bool ok = (z.U == expect_U) && (z.err == ref.err) &&
              ((z.err & expect_err_mask) == expect_err_mask) && dm == 0 && ds == 0 &&
              dout == 0;
    int dm3 = 0, ds3 = 0, do3 = 0;
    if (ref3d != nullptr) {
        dm3 = bitdiff_v(z.mid, ref3d->mid);
        ds3 = bitdiff_v(z.slot, ref3d->slot);
        do3 = bitdiff_v(z.out, ref3d->out);
        ok = ok && ref3d->err == 0u && dm3 == 0 && ds3 == 0 && do3 == 0;
    }
    char detail[192];
    std::snprintf(detail, sizeof(detail),
                  "U=%u/%u err=%u/%u diffs=%d,%d,%d 3d=%d,%d,%d", z.U, expect_U, z.err,
                  ref.err, dm, ds, dout, dm3, ds3, do3);
    ck(ok, tag, detail);
}

// ---------------------------------------------------------------------------
// Primitive parity tests against observed.hpp / LD310.
// ---------------------------------------------------------------------------
void test_decode_4096() {
    int mism_obs = 0, mism_ld = 0;
    for (uint32_t e = 0u; e < 255u; ++e) {
        for (uint32_t nib = 0u; nib < 16u; ++nib) {
            const float w = zeroscan::weight_from_panel(uint8_t(nib), uint8_t(e));
            const float obs = obsref::ggml_e8m0_half(uint8_t(e)) *
                              static_cast<float>(obsref::mxfp4_val(nib));
            const float ld = flash_ld310::weight_from_panel(uint8_t(nib), uint8_t(e));
            if (zeroscan::f32_to_bits(w) != zeroscan::f32_to_bits(obs)) ++mism_obs;
            if (zeroscan::f32_to_bits(w) != zeroscan::f32_to_bits(ld)) ++mism_ld;
        }
    }
    ck(mism_obs == 0, "decode_all_4096_vs_observed",
       "mism=" + std::to_string(mism_obs));
    ck(mism_ld == 0, "decode_all_4096_vs_ld310", "mism=" + std::to_string(mism_ld));

    const float w_nan = zeroscan::weight_from_panel(2u, 0xFFu);
    const float w_nan_ld = flash_ld310::weight_from_panel(2u, 0xFFu);
    ck(zeroscan::f32_to_bits(w_nan) == 0x7FC00000u &&
           zeroscan::f32_to_bits(w_nan_ld) == 0x7FC00000u,
       "e8m0_0xff_canonical_qnan");
    uint8_t blk[17];
    std::memset(blk, 0, sizeof(blk));
    blk[0] = 0xFFu;
    float out32[32];
    ck(!obsref::decode_mxfp4_block_32(blk, out32), "observed_rejects_e8m0_0xff");

    const uint32_t zeros_e = 127u;
    ck(zeroscan::f32_to_bits(zeroscan::weight_from_panel(8u, uint8_t(zeros_e))) == 0u &&
           zeroscan::f32_to_bits(zeroscan::weight_from_panel(0u, uint8_t(zeros_e))) == 0u,
       "nibble_8_0_canonical_pos_zero");

    const uint32_t test_e[] = {0u, 1u, 2u, 17u, 126u, 127u, 128u, 200u, 252u};
    int mism_blk = 0;
    for (uint32_t e : test_e) {
        uint8_t b17[17];
        b17[0] = uint8_t(e);
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t lo = (j * 7u + 3u) & 0x0Fu;
            const uint32_t hi = (15u - j * 3u) & 0x0Fu;
            b17[1u + j] = uint8_t(lo | (hi << 4));
            out32[j] = 0.0f;
            out32[j + 16u] = 0.0f;
        }
        const bool okd = obsref::decode_mxfp4_block_32(b17, out32);
        if (!okd) {
            ++mism_blk;
            continue;
        }
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t lo = b17[1u + j] & 0x0Fu;
            const uint32_t hi = b17[1u + j] >> 4;
            if (zeroscan::f32_to_bits(out32[j]) !=
                zeroscan::f32_to_bits(zeroscan::weight_from_panel(uint8_t(lo), uint8_t(e))))
                ++mism_blk;
            if (zeroscan::f32_to_bits(out32[j + 16u]) !=
                zeroscan::f32_to_bits(zeroscan::weight_from_panel(uint8_t(hi), uint8_t(e))))
                ++mism_blk;
        }
    }
    ck(mism_blk == 0, "observed_decode_mxfp4_block_parity",
       "mism=" + std::to_string(mism_blk));

    std::memset(blk, 0, sizeof(blk));
    blk[0] = 254u;
    blk[1] = 0x77u;  // nibble 7 doubles to +inf at e=254
    ck(!obsref::decode_mxfp4_block_32(blk, out32),
       "observed_rejects_overflow_e254_nib7");
    const float w_ovf = zeroscan::weight_from_panel(7u, 254u);
    ck(!zeroscan::is_finite_f32(w_ovf), "spec_e254_nib7_nonfinite");
}

float reduce_mutated_order(const float lanes_in[32], const uint32_t order[5]) {
    float t[32];
    for (uint32_t i = 0u; i < 32u; ++i) t[i] = lanes_in[i];
    for (uint32_t k = 0u; k < 5u; ++k) {
        const uint32_t s = order[k];
        for (uint32_t j = 0u; j < s; ++j) t[j] = zeroscan::strict_f32_add(t[j], t[j + s]);
    }
    return t[0];
}

void test_reduce_relu2() {
    int mism_obs = 0, mism_ld = 0;
    for (uint32_t trial = 0u; trial < 64u; ++trial) {
        float lanes[32];
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint64_t z = flash_ld310::sm64(0x9000ull + trial * 32u + i);
            const int32_t v = int32_t((z >> 40) & 0xFFFFu) - 32768;
            lanes[i] = float(v) / 1024.0f;
            if ((i % 11u) == 0u) lanes[i] = std::ldexp(1.0f, -149);
            if ((i % 13u) == 1u) lanes[i] = 0.0f;
            if ((i % 17u) == 2u) lanes[i] = -0.0f;
        }
        const float ours = zeroscan::tree_reduce32_host(lanes);
        float copy_obs[32];
        std::memcpy(copy_obs, lanes, sizeof(copy_obs));
        const float obs = obsref::reduce32(copy_obs);
        const float ld = flash_ld310::reduce32_host(lanes);
        if (zeroscan::f32_to_bits(ours) != zeroscan::f32_to_bits(obs)) ++mism_obs;
        if (zeroscan::f32_to_bits(ours) != zeroscan::f32_to_bits(ld)) ++mism_ld;
    }
    ck(mism_obs == 0, "reduce32_tree_vs_observed", "mism=" + std::to_string(mism_obs));
    ck(mism_ld == 0, "reduce32_tree_vs_ld310", "mism=" + std::to_string(mism_ld));

    float witness[32]{};
    witness[0] = 1.0f;
    witness[8] = std::ldexp(1.0f, -24);
    witness[24] = std::ldexp(1.0f, -24);
    const float std_bits = zeroscan::tree_reduce32_host(witness);
    const uint32_t order_swap[5] = {8u, 16u, 4u, 2u, 1u};
    const float mut_bits = reduce_mutated_order(witness, order_swap);
    ck(zeroscan::f32_to_bits(std_bits) == 0x3f800001u &&
           zeroscan::f32_to_bits(mut_bits) == 0x3f800000u,
       "tree_order_witness_16_8_4_2_1",
       "std=" + std::to_string(zeroscan::f32_to_bits(std_bits)));

    const float vals[] = {0.0f, -0.0f, 0.5f, -0.5f, 1.0f, 16.0f, -16.0f, 100.0f,
                          -100.0f, 1e20f, -1e20f, std::ldexp(1.0f, -149), 6.103515625e-5f,
                          -6.103515625e-5f, 1e-30f, 15.9999f, 16.0001f};
    int mism = 0;
    for (float x : vals) {
        uint32_t err = 0u;
        const float ours = zeroscan::relu2_impl(x, 16.0f, err);
        float obs_out = 123.0f;
        const bool obs_ok = obsref::clamped_relu2_checked(x, 16.0f, obs_out);
        if (!obs_ok || zeroscan::f32_to_bits(ours) != zeroscan::f32_to_bits(obs_out) ||
            err != 0u)
            ++mism;
    }
    ck(mism == 0, "relu2_parity_vs_observed", "mism=" + std::to_string(mism));
    {
        uint32_t err = 0u;
        ck(zeroscan::f32_to_bits(zeroscan::relu2_impl(-0.0f, 16.0f, err)) == 0u && err == 0u,
           "relu2_neg_zero_clean");
        ck(zeroscan::f32_to_bits(zeroscan::relu2_impl(1e20f, 16.0f, err)) == 0x43800000u,
           "relu2_clamp_witness_256");
        err = 0u;
        const float n = zeroscan::relu2_impl(std::numeric_limits<float>::quiet_NaN(),
                                             16.0f, err);
        ck((err & zeroscan::kErrNonFiniteCompute) != 0u &&
               zeroscan::f32_to_bits(n) == 0x7FC00000u,
           "relu2_nan_fail_closed");
        err = 0u;
        const float bad_c =
            zeroscan::relu2_impl(1.0f, std::numeric_limits<float>::quiet_NaN(), err);
        ck((err & zeroscan::kErrInvalidDim) != 0u &&
               zeroscan::f32_to_bits(bad_c) == 0x7FC00000u,
           "relu2_bad_clamp_fail_closed");
        err = 0u;
        const float bad_c0 = zeroscan::relu2_impl(1.0f, 0.0f, err);
        ck((err & zeroscan::kErrInvalidDim) != 0u &&
               zeroscan::f32_to_bits(bad_c0) == 0x7FC00000u,
           "relu2_zero_clamp_fail_closed");
    }
}

void test_combine_primitives() {
    const uint32_t M = 4u, N = 48u, top_k = 10u, E = 32u;
    std::vector<int32_t> ids = flash_ld310::make_route_ids(E, M, top_k);
    std::vector<float> wts = flash_ld310::make_weights(size_t(M) * top_k, 0x777ull);
    std::vector<float> slot(size_t(M) * top_k * N);
    for (size_t i = 0u; i < slot.size(); ++i) {
        const int32_t v = int32_t((flash_ld310::sm64(0x5555ull + i) >> 40) & 0x3FFu) - 512;
        slot[i] = float(v) / 512.0f;
    }
    std::vector<float> out_zs(size_t(M) * N, 0.0f), out_ld(size_t(M) * N, 0.0f),
        out_obs(size_t(M) * N, 0.0f);
    const uint32_t err_zs = zeroscan::run_combine_host(slot.data(), ids.data(), wts.data(),
                                                       M, N, top_k, E, out_zs.data());
    const uint32_t err_ld = flash_ld310::combine_slots_host(slot.data(), ids.data(),
                                                            wts.data(), M, N, top_k, E,
                                                            out_ld.data());
    observed_separate_combine(slot.data(), ids.data(), wts.data(), M, N, top_k, E,
                              out_obs.data());
    ck(err_zs == 0u && err_ld == 0u, "combine_random_clean_err");
    ck(bitdiff_v(out_zs, out_ld) == 0, "combine_random_vs_ld310");
    ck(bitdiff_v(out_zs, out_obs) == 0, "combine_random_vs_observed_separate");

    // Signed-zero and FMA-vs-separate witness.
    const uint32_t Ms = 1u, Ns = 4u, tks = 3u, Es = 4u;
    const int32_t sids[3] = {0, 1, 2};
    const float swts[3] = {-0.0f, 1.0f, 0.0f};
    const float sslot[3 * 4] = {0.0f, -0.0f, 1.0f, -1.0f,
                                -0.0f, 0.0f, -0.0f, 2.0f,
                                0.0f, 1e20f, 1.0f, -1e20f};
    float so_zs[4], so_ld[4], so_obs[4];
    const uint32_t se_zs = zeroscan::run_combine_host(sslot, sids, swts, Ms, Ns, tks, Es, so_zs);
    const uint32_t se_ld = flash_ld310::combine_slots_host(sslot, sids, swts, Ms, Ns, tks, Es,
                                                           so_ld);
    observed_separate_combine(sslot, sids, swts, Ms, Ns, tks, Es, so_obs);
    int diff = 0;
    for (uint32_t c = 0u; c < Ns; ++c) {
        if (zeroscan::f32_to_bits(so_zs[c]) != zeroscan::f32_to_bits(so_ld[c])) ++diff;
        if (zeroscan::f32_to_bits(so_zs[c]) != zeroscan::f32_to_bits(so_obs[c])) ++diff;
    }
    ck(se_zs == 0u && se_ld == 0u && diff == 0, "combine_signed_zero_parity",
       "diff=" + std::to_string(diff));

    // Slot-order sensitivity witness from group-310 report: {1e20, 1, -1e20} gives 0
    // in order 0,1,2 and 1.0 (0x3f800000) when reordered 0,2,1.
    const uint32_t Mo = 1u, No = 1u, ko = 3u, Eo = 4u;
    const int32_t oids[3] = {0, 1, 2};
    const float owts[3] = {1.0f, 1.0f, 1.0f};
    const float oslot_a[3] = {1e20f, 1.0f, -1e20f};
    const float oslot_b[3] = {1e20f, -1e20f, 1.0f};
    float oa = 0.0f, ob = 0.0f;
    zeroscan::run_combine_host(oslot_a, oids, owts, Mo, No, ko, Eo, &oa);
    zeroscan::run_combine_host(oslot_b, oids, owts, Mo, No, ko, Eo, &ob);
    ck(zeroscan::f32_to_bits(oa) == 0x00000000u &&
           zeroscan::f32_to_bits(ob) == 0x3f800000u,
       "combine_slot_order_sensitive",
       "a=" + std::to_string(zeroscan::f32_to_bits(oa)) +
           " b=" + std::to_string(zeroscan::f32_to_bits(ob)));
}

// ---------------------------------------------------------------------------
// Compaction, table layout, validation helpers.
// ---------------------------------------------------------------------------
void test_compaction() {
    ck(sizeof(zeroscan::CompactRouteEntry) == 8u, "table_entry_size_8");
    ck(sizeof(zeroscan::CompactRouteTable) == 320u, "table_total_320_280_payload");
    ck(zeroscan::kMaxCompactEntries == 40u && zeroscan::kMaxSelections == 40u,
       "table_limits_40");

    const uint32_t Us[] = {10u, 25u, 31u, 36u, 40u};
    for (uint32_t U : Us) {
        std::vector<int32_t> ids = flash_ld310::make_route_ids(U, 4u, 10u);
        zeroscan::CompactRouteTable table{};
        uint32_t outU = 0u;
        const uint32_t err = zeroscan::compact_route_table_impl(
            ids.data(), 4u, 10u, U, &table, &outU);
        bool ok = (err == 0u && outU == U);
        // Reconstruct first-occurrence order and exact fields.
        std::vector<uint32_t> order;
        for (uint32_t q = 0u; q < 40u; ++q) {
            const int32_t e = ids[q];
            if (e == -1) continue;
            if (std::find(order.begin(), order.end(), uint32_t(e)) == order.end())
                order.push_back(uint32_t(e));
        }
        uint32_t active = 0u;
        for (uint32_t z = 0u; z < zeroscan::kMaxCompactEntries; ++z) {
            const zeroscan::CompactRouteEntry& e = table.entries[z];
            if (z < outU) {
                if (e.expert_id != uint16_t(order[z])) ok = false;
                if (zeroscan::route_entry_error(e, 4u, 10u, U) != 0u) ok = false;
                uint32_t mask = e.token_mask;
                active += uint32_t((mask >> 0) & 1u) + uint32_t((mask >> 1) & 1u) +
                          uint32_t((mask >> 2) & 1u) + uint32_t((mask >> 3) & 1u);
                for (uint32_t m = 0u; m < 4u; ++m) {
                    if ((mask & (1u << m)) == 0u) continue;
                    const uint32_t sl = e.slot_indices[m];
                    if (ids[m * 10u + sl] != int32_t(e.expert_id)) ok = false;
                }
            } else {
                if (e.expert_id != zeroscan::kNoExpert || e.token_mask != 0u ||
                    e.slot_indices[0] != 0u || e.slot_indices[1] != 0u ||
                    e.slot_indices[2] != 0u || e.slot_indices[3] != 0u || e.reserved != 0u)
                    ok = false;
                if (zeroscan::route_entry_error(e, 4u, 10u, U) != 0u) ok = false;
            }
        }
        if (active != 40u) ok = false;
        ck(ok, "compact_canonical_route",
           "U=" + std::to_string(U) + " outU=" + std::to_string(outU) +
               " err=" + std::to_string(err));
    }

    // Duplicate experts in different slot positions across tokens.
    std::vector<int32_t> ids(40);
    for (uint32_t q = 0u; q < 40u; ++q) ids[q] = int32_t(q);
    ids[1u * 10u + 7u] = 3;   // token1 slot7 = expert 3
    ids[2u * 10u + 0u] = 3;   // token2 slot0 = expert 3
    ids[3u * 10u + 9u] = 3;   // token3 slot9 = expert 3
    ids[1u * 10u + 5u] = 30;  // token1 slot5 = expert 30
    ids[3u * 10u + 0u] = 30;  // token3 slot0 = expert 30 (already base value)
    zeroscan::CompactRouteTable dup_table{};
    uint32_t dupU = 0u;
    const uint32_t dup_err =
        zeroscan::compact_route_table_impl(ids.data(), 4u, 10u, 40u, &dup_table, &dupU);
    bool dup_ok = (dup_err == 0u && dupU == 36u);
    bool saw3 = false, saw30 = false;
    for (uint32_t z = 0u; z < dupU; ++z) {
        const zeroscan::CompactRouteEntry& e = dup_table.entries[z];
        if (e.expert_id == 3u) {
            saw3 = true;
            if (e.token_mask != 0x0Fu || e.slot_indices[0] != 3u ||
                e.slot_indices[1] != 7u || e.slot_indices[2] != 0u ||
                e.slot_indices[3] != 9u)
                dup_ok = false;
        }
        if (e.expert_id == 30u) {
            saw30 = true;
            if (e.token_mask != 0x0Au || e.slot_indices[0] != 0u ||
                e.slot_indices[1] != 5u || e.slot_indices[2] != 0u ||
                e.slot_indices[3] != 0u)
                dup_ok = false;
        }
    }
    ck(dup_ok && saw3 && saw30, "compact_duplicate_slots_crafted",
       "U=" + std::to_string(dupU));

    // All-padding -> U=0, clean sentinels.
    std::vector<int32_t> pad(40, -1);
    zeroscan::CompactRouteTable pad_table{};
    uint32_t padU = 999u;
    const uint32_t pad_err =
        zeroscan::compact_route_table_impl(pad.data(), 4u, 10u, 512u, &pad_table, &padU);
    bool pad_ok = (pad_err == 0u && padU == 0u);
    for (uint32_t z = 0u; z < zeroscan::kMaxCompactEntries; ++z) {
        if (pad_table.entries[z].expert_id != zeroscan::kNoExpert ||
            pad_table.entries[z].token_mask != 0u ||
            zeroscan::route_entry_error(pad_table.entries[z], 4u, 10u, 512u) != 0u)
            pad_ok = false;
    }
    ck(pad_ok, "compact_all_padding_u0");

    // Same-token duplicate is not representable by token_mask+slot_indices[4].
    std::vector<int32_t> dup_same = flash_ld310::make_route_ids(36u, 4u, 10u);
    dup_same[1] = dup_same[0];
    zeroscan::CompactRouteTable ds_table{};
    uint32_t dsU = 0u;
    const uint32_t ds_err =
        zeroscan::compact_route_table_impl(dup_same.data(), 4u, 10u, 36u, &ds_table, &dsU);
    ck((ds_err & zeroscan::kErrRouteDuplicate) != 0u,
       "compact_same_token_duplicate_fail_closed");

    // OOB expert fail-closed while keeping valid entries.
    std::vector<int32_t> oob_ids = flash_ld310::make_route_ids(36u, 4u, 10u);
    oob_ids[10] = 36;  // row1 slot0 expert 10 appears only once in this route
    zeroscan::CompactRouteTable oob_table{};
    uint32_t oobU = 0u;
    const uint32_t oob_err =
        zeroscan::compact_route_table_impl(oob_ids.data(), 4u, 10u, 36u, &oob_table, &oobU);
    bool oob_ok = ((oob_err & zeroscan::kErrExpertOob) != 0u) && oobU == 35u;
    for (uint32_t z = 0u; z < oobU; ++z)
        if (zeroscan::route_entry_error(oob_table.entries[z], 4u, 10u, 36u) != 0u) oob_ok = false;
    ck(oob_ok, "compact_oob_ids_fail_closed", "U=" + std::to_string(oobU));

    // Invalid dimensions.
    const bool dim_bad = (zeroscan::compact_dim_error(0u, 10u, 512u) ==
                              zeroscan::kErrInvalidDim &&
                          zeroscan::compact_dim_error(5u, 10u, 512u) ==
                              zeroscan::kErrInvalidDim &&
                          zeroscan::compact_dim_error(4u, 0u, 512u) ==
                              zeroscan::kErrInvalidDim &&
                          zeroscan::compact_dim_error(4u, 11u, 512u) ==
                              zeroscan::kErrInvalidDim &&
                          zeroscan::compact_dim_error(4u, 10u, 0u) ==
                              zeroscan::kErrInvalidDim &&
                          zeroscan::compact_dim_error(4u, 10u, 0xFFFFu) ==
                              zeroscan::kErrInvalidDim);
    ck(dim_bad, "compact_invalid_dims");
}

void test_validation_helpers() {
    alignas(16) uint8_t storage[64]{};
    const void* p4 = storage;
    const void* p8 = storage + 8;
    const void* p16 = storage + 16;
    const void* mis4 = storage + 2;

    const bool w12_valid = !zeroscan::w12_bad_launch(
        p4, p16, p8, p4, p4, 128u, 1u, 1u, 600u, 1u, 40u, 2400u);
    const bool w12_bad_align =
        zeroscan::w12_bad_launch(storage + 2, p16, p8, p4, p4, 128u, 1u, 1u, 600u, 1u, 40u,
                                 2400u) &&
        zeroscan::w12_bad_launch(p4, p16, storage + 4, p4, p4, 128u, 1u, 1u, 600u, 1u, 40u,
                                 2400u) &&
        zeroscan::w12_bad_launch(p4, p16, p8, mis4, p4, 128u, 1u, 1u, 600u, 1u, 40u, 2400u);
    const bool w12_bad_grid =
        zeroscan::w12_bad_launch(p4, p16, p8, p4, p4, 64u, 1u, 1u, 600u, 1u, 40u, 2400u) &&
        zeroscan::w12_bad_launch(p4, p16, p8, p4, p4, 128u, 1u, 1u, 599u, 1u, 40u, 2400u) &&
        zeroscan::w12_bad_launch(p4, p16, p8, p4, p4, 128u, 1u, 1u, 600u, 1u, 41u, 2400u);
    ck(w12_valid && w12_bad_align && w12_bad_grid, "w12_launch_validation");

    const bool dims_ok =
        zeroscan::w12_dim_error(4u, 2400u, 1536u, 10u, 512u, 16.0f, true) == 0u &&
        zeroscan::w12_dim_error(0u, 2400u, 1536u, 10u, 512u, 16.0f, true) != 0u &&
        zeroscan::w12_dim_error(5u, 2400u, 1536u, 10u, 512u, 16.0f, true) != 0u &&
        zeroscan::w12_dim_error(4u, 2401u, 1536u, 10u, 512u, 16.0f, true) != 0u &&
        zeroscan::w12_dim_error(4u, 2400u, 1537u, 10u, 512u, 16.0f, true) != 0u &&
        zeroscan::w12_dim_error(4u, 2400u, 1536u, 11u, 512u, 16.0f, true) != 0u &&
        zeroscan::w12_dim_error(4u, 2400u, 1536u, 10u, 65535u, 16.0f, true) != 0u &&
        zeroscan::w12_dim_error(4u, 2400u, 1536u, 10u, 512u, 0.0f, true) != 0u &&
        zeroscan::w12_dim_error(4u, 2400u, 1536u, 10u, 512u,
                                std::numeric_limits<float>::quiet_NaN(), true) != 0u &&
        zeroscan::w12_dim_error(4u, 2400u, 1536u, 10u, 512u, 0.0f, false) == 0u;
    ck(dims_ok, "w12_dim_validation");

    const bool compact_bad =
        !zeroscan::compact_bad_launch(p4, p8, p4, p4, 32u, 1u, 1u, 1u, 1u, 1u) &&
        zeroscan::compact_bad_launch(p4, p8, p4, p4, 64u, 1u, 1u, 1u, 1u, 1u) &&
        zeroscan::compact_bad_launch(p4, p8, p4, p4, 32u, 1u, 1u, 2u, 1u, 1u) &&
        zeroscan::compact_bad_launch(p4, storage + 4, p4, p4, 32u, 1u, 1u, 1u, 1u, 1u);
    ck(compact_bad, "compact_launch_validation");

    const bool combine_bad =
        !zeroscan::combine_bad_launch(p4, p4, p4, p4, p4, 128u, 1u, 1u, 12u, 4u, 1u, 4u,
                                      1536u) &&
        zeroscan::combine_bad_launch(p4, p4, p4, p4, p4, 128u, 1u, 1u, 11u, 4u, 1u, 4u,
                                     1536u) &&
        zeroscan::combine_bad_launch(p4, p4, p4, p4, p4, 128u, 1u, 1u, 12u, 3u, 1u, 4u,
                                     1536u) &&
        zeroscan::combine_bad_launch(p4, p4, p4, p4, p4, 128u, 1u, 1u, 12u, 4u, 2u, 4u,
                                     1536u) &&
        zeroscan::combine_bad_launch(p4, p4, p4, p4, p4, 128u, 1u, 1u, 70000u, 4u, 1u, 4u,
                                     1536u);
    ck(combine_bad, "combine_launch_validation");

    zeroscan::CompactRouteEntry e{};
    e.expert_id = 5u;
    e.token_mask = 0x05u;
    e.slot_indices[0] = 1u;
    e.slot_indices[1] = 0u;
    e.slot_indices[2] = 2u;
    e.slot_indices[3] = 0u;
    e.reserved = 0u;
    const bool entry_ok =
        zeroscan::route_entry_error(e, 4u, 10u, 512u) == 0u;
    zeroscan::CompactRouteEntry bad = e;
    bad.reserved = 1u;
    const bool bad_res = zeroscan::route_entry_error(bad, 4u, 10u, 512u) ==
                         zeroscan::kErrRouteTable;
    bad = e;
    bad.token_mask = 0u;
    const bool bad_mask0 = zeroscan::route_entry_error(bad, 4u, 10u, 512u) ==
                           zeroscan::kErrRouteTable;
    bad = e;
    bad.token_mask = 0x15u;
    const bool bad_maskbit = zeroscan::route_entry_error(bad, 4u, 10u, 512u) ==
                             zeroscan::kErrRouteTable;
    bad = e;
    bad.slot_indices[0] = 10u;
    const bool bad_slot = zeroscan::route_entry_error(bad, 4u, 10u, 512u) ==
                          zeroscan::kErrRouteTable;
    bad = e;
    bad.expert_id = 512u;
    const bool bad_eid = zeroscan::route_entry_error(bad, 4u, 10u, 512u) ==
                         zeroscan::kErrExpertOob;
    zeroscan::CompactRouteEntry sent{};
    sent.expert_id = zeroscan::kNoExpert;
    sent.token_mask = 0u;
    sent.slot_indices[0] = 0u;
    sent.slot_indices[1] = 0u;
    sent.slot_indices[2] = 0u;
    sent.slot_indices[3] = 0u;
    sent.reserved = 0u;
    const bool sent_clean = zeroscan::route_entry_error(sent, 4u, 10u, 512u) == 0u;
    sent.slot_indices[1] = 3u;
    const bool sent_dirty = zeroscan::route_entry_error(sent, 4u, 10u, 512u) ==
                            zeroscan::kErrRouteTable;
    ck(entry_ok && bad_res && bad_mask0 && bad_maskbit && bad_slot && bad_eid &&
           sent_clean && sent_dirty,
       "route_entry_validation");
}

// ---------------------------------------------------------------------------
// Layer parity: shard-scaled real geometry (rank block counts preserved) + full pins.
// ---------------------------------------------------------------------------
void test_layers_shard_scaled() {
    const uint32_t Us[] = {10u, 25u, 31u, 36u, 40u};
    for (uint32_t rank = 0u; rank < 3u; ++rank) {
        flash_ld310::Geometry g = flash_ld310::rank_geometry(rank, 10u);
        const uint32_t expect_w2_blocks = (rank == 2u) ? 74u : 75u;
        bool blocks_ok = (g.n_rank / 32u == expect_w2_blocks);
        for (uint32_t U : Us) {
            g = flash_ld310::rank_geometry(rank, U);
            g.k_w1 = 64u;
            g.n_w2 = 32u;
            blocks_ok = blocks_ok && (g.n_rank / 32u == expect_w2_blocks);
            const uint64_t seed = 0x1000ull + uint64_t(rank) * 0x100ull + U;
            auto w1 = make_panels_zs(U, g.n_rank / 16u, g.k_w1 / 32u, seed);
            auto w2 = make_panels_zs(U, g.n_w2 / 16u, g.n_rank / 32u, seed + 0x500ull);
            auto ids = flash_ld310::make_route_ids(U, 4u, 10u);
            auto x = flash_ld310::make_act(size_t(4u) * g.k_w1, seed + 0x900ull);
            auto wts = flash_ld310::make_weights(40u, seed + 0xD00ull);
            const zeroscan::HostLayerOutput z = zeroscan::run_layer_host(
                x.data(), w1.data(), w2.data(), 4u, g.n_rank, g.k_w1, g.n_w2, 10u, U,
                ids.data(), wts.data(), g.clamp_scale);
            const flash_ld310::LayerOutput ref = flash_ld310::run_fused_host(
                g, as_ld_ptr(w1.data()), as_ld_ptr(w2.data()), 4u, x.data(), ids.data(),
                wts.data());
            const flash_ld310::LayerOutput ref3d = flash_ld310::run_3d_host(
                g, as_ld_ptr(w1.data()), as_ld_ptr(w2.data()), 4u, x.data(), ids.data(),
                wts.data());
            char tag[96];
            std::snprintf(tag, sizeof(tag), "shard_scaled_rank%u_U%u", rank, U);
            check_layer_vs_ld(tag, z, ref, U, 0u, &ref3d);
        }
        char tag[64];
        std::snprintf(tag, sizeof(tag), "rank%u_w2_blocks_%u", rank, expect_w2_blocks);
        ck(blocks_ok, tag);
    }
}

void test_layers_full_pins() {
    struct Pin {
        uint32_t rank;
        uint32_t U;
        uint64_t fnv;
    };
    const Pin pins[] = {
        {0u, 36u, 0xc3c11cada1e30fccull},
        {2u, 36u, 0x3de993692c7b2c97ull},
        {0u, 25u, 0x6e54f7daec26cf68ull},
    };
    for (const Pin& p : pins) {
        const flash_ld310::Geometry g = flash_ld310::rank_geometry(p.rank, p.U);
        auto w1 = make_panels_zs(p.U, g.n_rank / 16u, g.k_w1 / 32u, 0x1234ull);
        auto w2 = make_panels_zs(p.U, g.n_w2 / 16u, g.n_rank / 32u, 0x5678ull);
        auto ids = flash_ld310::make_route_ids(p.U, 4u, 10u);
        auto x = flash_ld310::make_act(size_t(4u) * g.k_w1, 0xABCull);
        auto wts = flash_ld310::make_weights(40u, 0xDEFull);
        const zeroscan::HostLayerOutput z = zeroscan::run_layer_host(
            x.data(), w1.data(), w2.data(), 4u, g.n_rank, g.k_w1, g.n_w2, 10u, p.U,
            ids.data(), wts.data(), g.clamp_scale);
        const uint64_t fnv = flash_ld310::fnv64(z.out.data(), z.out.size() * 4u);
        char tag[96];
        std::snprintf(tag, sizeof(tag), "full_pin_rank%u_U%u_fnv", p.rank, p.U);
        char det[128];
        std::snprintf(det, sizeof(det), "fnv=%016llx expect=%016llx err=%u U=%u",
                      static_cast<unsigned long long>(fnv),
                      static_cast<unsigned long long>(p.fnv), z.err, z.U);
        ck(z.err == 0u && z.U == p.U && fnv == p.fnv, tag, det);

        const flash_ld310::LayerOutput ref = flash_ld310::run_fused_host(
            g, as_ld_ptr(w1.data()), as_ld_ptr(w2.data()), 4u, x.data(), ids.data(),
            wts.data());
        std::snprintf(tag, sizeof(tag), "full_pin_rank%u_U%u_parity", p.rank, p.U);
        check_layer_vs_ld(tag, z, ref, p.U, 0u);
    }
}

// ---------------------------------------------------------------------------
// Edge cases: e=0xFF, NaN, overflow, signed zero, padding, OOB, clamp invalid.
// ---------------------------------------------------------------------------
void test_edge_cases() {
    flash_ld310::Geometry g = flash_ld310::rank_geometry(0u, 36u);
    g.k_w1 = 64u;
    g.n_w2 = 48u;
    g.n_rank = 96u;
    const auto base_w1 = make_panels_zs(36u, g.n_rank / 16u, g.k_w1 / 32u, 0x3333ull);
    const auto base_w2 = make_panels_zs(36u, g.n_w2 / 16u, g.n_rank / 32u, 0x4444ull);
    const auto base_ids = flash_ld310::make_route_ids(36u, 4u, 10u);
    const auto base_x = flash_ld310::make_act(size_t(4u) * g.k_w1, 0x5555ull);
    const auto base_wts = flash_ld310::make_weights(40u, 0x6666ull);

    auto run_case = [&](const char* name,
                        const std::vector<zeroscan::SwizzlePanel16>& w1,
                        const std::vector<zeroscan::SwizzlePanel16>& w2,
                        const std::vector<float>& xv, const std::vector<int32_t>& idv,
                        const std::vector<float>& wtv, uint32_t err_mask) {
        const zeroscan::HostLayerOutput z = zeroscan::run_layer_host(
            xv.data(), w1.data(), w2.data(), 4u, g.n_rank, g.k_w1, g.n_w2, 10u,
            g.num_experts, idv.data(), wtv.data(), g.clamp_scale);
        const flash_ld310::LayerOutput ref = flash_ld310::run_fused_host(
            g, as_ld_ptr(w1.data()), as_ld_ptr(w2.data()), 4u, xv.data(), idv.data(),
            wtv.data());
        check_layer_vs_ld(name, z, ref, z.U, err_mask);
    };

    run_case("edge_clean", base_w1, base_w2, base_x, base_ids, base_wts, 0u);

    auto w1 = base_w1;
    w1[0].scales[0] = 0xFFu;
    run_case("edge_scale_0xff", w1, base_w2, base_x, base_ids, base_wts,
             zeroscan::kErrScaleNaN);
    auto w2_bad = base_w2;
    w2_bad[0].scales[0] = 0xFFu;
    run_case("edge_w2_scale_0xff", base_w1, w2_bad, base_x, base_ids, base_wts,
             zeroscan::kErrScaleNaN);
    auto w1_nib8 = base_w1;
    for (uint32_t b = 0u; b < 16u; ++b) w1_nib8[0].data[0][b] = 0x88u;
    run_case("edge_panel_nibble8_signed_zero_weight", w1_nib8, base_w2, base_x,
             base_ids, base_wts, 0u);

    auto x_nan = base_x;
    x_nan[0] = std::numeric_limits<float>::quiet_NaN();
    run_case("edge_x_nan", base_w1, base_w2, x_nan, base_ids, base_wts,
             zeroscan::kErrNonFiniteInput);

    auto w1_ovf = base_w1;
    w1_ovf[0].scales[0] = 0xFEu;
    for (uint32_t b = 0u; b < 16u; ++b) w1_ovf[0].data[0][b] = 0x77u;
    run_case("edge_scale_0xfe_overflow", w1_ovf, base_w2, base_x, base_ids, base_wts,
             zeroscan::kErrNonFiniteCompute);

    auto x_zero = base_x;
    for (size_t i = 0u; i < x_zero.size(); ++i)
        x_zero[i] = ((i & 1u) == 0u) ? -0.0f : 0.0f;
    auto wts_zero = base_wts;
    wts_zero[0] = -0.0f;
    wts_zero[11] = -0.0f;
    run_case("edge_signed_zero", base_w1, base_w2, x_zero, base_ids, wts_zero, 0u);

    auto pad_ids = base_ids;
    pad_ids[2] = -1;
    pad_ids[17] = -1;
    pad_ids[39] = -1;
    run_case("edge_partial_padding", base_w1, base_w2, base_x, pad_ids, base_wts, 0u);

    std::vector<int32_t> all_pad(40, -1);
    run_case("edge_all_padding", base_w1, base_w2, base_x, all_pad, base_wts, 0u);

    auto oob_ids = base_ids;
    oob_ids[3] = int32_t(g.num_experts);
    run_case("edge_oob_expert", base_w1, base_w2, base_x, oob_ids, base_wts,
             zeroscan::kErrExpertOob);

    // Clamp invalid: fail-closed invalid dim bit, no UB.
    for (float bad_clamp :
         {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
          std::numeric_limits<float>::infinity()}) {
        const zeroscan::HostLayerOutput z = zeroscan::run_layer_host(
            base_x.data(), base_w1.data(), base_w2.data(), 4u, g.n_rank, g.k_w1, g.n_w2,
            10u, g.num_experts, base_ids.data(), base_wts.data(), bad_clamp);
        ck((z.err & zeroscan::kErrInvalidDim) != 0u, "edge_invalid_clamp_fail_closed");
    }

    // Same-token duplicate fails closed (schema cannot encode two slots per token).
    auto dup_ids = base_ids;
    dup_ids[1] = dup_ids[0];
    const zeroscan::HostLayerOutput zdup = zeroscan::run_layer_host(
        base_x.data(), base_w1.data(), base_w2.data(), 4u, g.n_rank, g.k_w1, g.n_w2, 10u,
        g.num_experts, dup_ids.data(), base_wts.data(), g.clamp_scale);
    ck((zdup.err & zeroscan::kErrRouteDuplicate) != 0u,
       "edge_same_token_duplicate_fail_closed");

    // Full layer parity with duplicate experts in different token slot positions.
    flash_ld310::Geometry gd = g;
    gd.num_experts = 40u;
    gd.k_w1 = 64u;
    gd.n_w2 = 48u;
    gd.n_rank = 96u;
    auto wd1 = make_panels_zs(40u, gd.n_rank / 16u, gd.k_w1 / 32u, 0xABABull);
    auto wd2 = make_panels_zs(40u, gd.n_w2 / 16u, gd.n_rank / 32u, 0xCDCDull);
    std::vector<int32_t> dids(40);
    for (uint32_t q = 0u; q < 40u; ++q) dids[q] = int32_t(q);
    dids[1u * 10u + 7u] = 3;
    dids[2u * 10u + 0u] = 3;
    dids[3u * 10u + 9u] = 3;
    dids[1u * 10u + 5u] = 30;
    auto dx = flash_ld310::make_act(size_t(4u) * gd.k_w1, 0xE1E1ull);
    auto dw = flash_ld310::make_weights(40u, 0xF2F2ull);
    const zeroscan::HostLayerOutput zd = zeroscan::run_layer_host(
        dx.data(), wd1.data(), wd2.data(), 4u, gd.n_rank, gd.k_w1, gd.n_w2, 10u,
        gd.num_experts, dids.data(), dw.data(), gd.clamp_scale);
    const flash_ld310::LayerOutput refd = flash_ld310::run_fused_host(
        gd, as_ld_ptr(wd1.data()), as_ld_ptr(wd2.data()), 4u, dx.data(), dids.data(),
        dw.data());
    const flash_ld310::LayerOutput ref3dd = flash_ld310::run_3d_host(
        gd, as_ld_ptr(wd1.data()), as_ld_ptr(wd2.data()), 4u, dx.data(), dids.data(),
        dw.data());
    check_layer_vs_ld("edge_duplicate_slots_layer_parity", zd, refd, 36u, 0u, &ref3dd);
}

// Trailing sentinel entries allow fixed grid.z=40 launches when host U is unknown.
void test_sentinel_fixed_grid40() {
    flash_ld310::Geometry g = flash_ld310::rank_geometry(0u, 36u);
    g.k_w1 = 64u;
    g.n_w2 = 48u;
    g.n_rank = 96u;
    const auto w1 = make_panels_zs(36u, g.n_rank / 16u, g.k_w1 / 32u, 0x5151ull);
    const auto w2 = make_panels_zs(36u, g.n_w2 / 16u, g.n_rank / 32u, 0x5252ull);
    const auto ids = flash_ld310::make_route_ids(36u, 4u, 10u);
    const auto x = flash_ld310::make_act(size_t(4u) * g.k_w1, 0x5353ull);
    const auto wts = flash_ld310::make_weights(40u, 0x5454ull);
    const zeroscan::HostLayerOutput z = zeroscan::run_layer_host(
        x.data(), w1.data(), w2.data(), 4u, g.n_rank, g.k_w1, g.n_w2, 10u, 36u,
        ids.data(), wts.data(), g.clamp_scale);
    std::vector<float> mid(size_t(4u) * 10u * g.n_rank, 0.0f);
    std::vector<float> slot(size_t(4u) * 10u * g.n_w2, 0.0f);
    const uint32_t e1 = zeroscan::run_w1_host(x.data(), w1.data(), z.table, 40u, 4u,
                                              g.n_rank, g.k_w1, 10u, 36u, g.clamp_scale,
                                              mid.data());
    const uint32_t e2 = zeroscan::run_w2_host(mid.data(), w2.data(), z.table, 40u, 4u,
                                              g.n_w2, g.n_rank, 10u, 36u, slot.data());
    bool sentinel_clean = true;
    for (uint32_t i = 36u; i < 40u; ++i)
        if (zeroscan::route_entry_error(z.table.entries[i], 4u, 10u, 36u) != 0u)
            sentinel_clean = false;
    ck(e1 == 0u && e2 == 0u && sentinel_clean &&
           bitdiff_v(mid, z.mid) == 0 && bitdiff_v(slot, z.slot) == 0,
       "sentinel_fixed_grid40_equivalence");
}

// ---------------------------------------------------------------------------
// Negative controls: mutated slot order, dropped token mask bit, wrong lane tree.
// ---------------------------------------------------------------------------
void test_negative_controls() {
    flash_ld310::Geometry g = flash_ld310::rank_geometry(0u, 36u);
    g.k_w1 = 64u;
    g.n_w2 = 48u;
    g.n_rank = 96u;
    const auto w1 = make_panels_zs(36u, g.n_rank / 16u, g.k_w1 / 32u, 0x7777ull);
    const auto w2 = make_panels_zs(36u, g.n_w2 / 16u, g.n_rank / 32u, 0x8888ull);
    const auto ids = flash_ld310::make_route_ids(36u, 4u, 10u);
    const auto x = flash_ld310::make_act(size_t(4u) * g.k_w1, 0x9999ull);
    const auto wts = flash_ld310::make_weights(40u, 0xAAAAll);
    const zeroscan::HostLayerOutput clean = zeroscan::run_layer_host(
        x.data(), w1.data(), w2.data(), 4u, g.n_rank, g.k_w1, g.n_w2, 10u, 36u, ids.data(),
        wts.data(), g.clamp_scale);

    // MUT1: mutate slot order (swap two active token slots in one compact entry).
    zeroscan::CompactRouteTable t_slot = clean.table;
    bool mutated_slot = false;
    for (uint32_t z = 0u; z < clean.U && !mutated_slot; ++z) {
        const uint32_t mask = t_slot.entries[z].token_mask;
        uint32_t first = 9u, second = 9u;
        for (uint32_t m = 0u; m < 4u; ++m) {
            if ((mask & (1u << m)) == 0u) continue;
            if (first == 9u)
                first = m;
            else if (second == 9u)
                second = m;
        }
        if (second != 9u) {
            std::swap(t_slot.entries[z].slot_indices[first],
                      t_slot.entries[z].slot_indices[second]);
            mutated_slot = (t_slot.entries[z].slot_indices[first] !=
                            t_slot.entries[z].slot_indices[second]);
            if (!mutated_slot) {
                // Same slot index for both tokens can happen only if malformed; force one.
                t_slot.entries[z].slot_indices[first] =
                    uint8_t((t_slot.entries[z].slot_indices[first] + 1u) % 10u);
                mutated_slot = true;
            }
        }
    }
    const TableRun slot_run = run_table_layer(g, 4u, w1, w2, x, ids, wts, t_slot,
                                              clean.U, g.clamp_scale);
    const int slot_d = bitdiff_v(slot_run.mid, clean.mid) +
                       bitdiff_v(slot_run.slot, clean.slot) +
                       bitdiff_v(slot_run.out, clean.out);
    ck(mutated_slot && slot_d > 0, "negative_control_slot_order_killed",
       "diff=" + std::to_string(slot_d));

    // MUT2: drop one active token mask bit.
    zeroscan::CompactRouteTable t_mask = clean.table;
    bool mutated_mask = false;
    for (uint32_t z = 0u; z < clean.U && !mutated_mask; ++z) {
        const uint32_t mask = t_mask.entries[z].token_mask;
        if ((mask & (mask - 1u)) != 0u) {
            const uint32_t bit = mask & (~mask + 1u);
            t_mask.entries[z].token_mask = uint8_t(mask & ~bit);
            mutated_mask = true;
        }
    }
    const TableRun mask_run = run_table_layer(g, 4u, w1, w2, x, ids, wts, t_mask,
                                              clean.U, g.clamp_scale);
    const int mask_d = bitdiff_v(mask_run.mid, clean.mid) +
                       bitdiff_v(mask_run.slot, clean.slot) +
                       bitdiff_v(mask_run.out, clean.out);
    ck(mutated_mask && mask_d > 0, "negative_control_dropped_mask_bit_killed",
       "diff=" + std::to_string(mask_d));

    // MUT3: wrong lane-tree order on a layer witness (1.0 + 2^-24 + 2^-24).
    flash_ld310::Geometry gw = flash_ld310::rank_geometry(0u, 1u);
    gw.top_k = 1u;
    gw.k_w1 = 64u;
    gw.n_rank = 32u;
    gw.n_w2 = 16u;
    std::vector<zeroscan::SwizzlePanel16> tw1(1u * (gw.n_rank / 16u) * (gw.k_w1 / 32u));
    for (auto& p : tw1) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            p.scales[r] = 127u;
            for (uint32_t b = 0u; b < 16u; ++b) p.data[r][b] = 0x22u;  // all nibbles 2
        }
    }
    std::vector<zeroscan::SwizzlePanel16> tw2(1u * (gw.n_w2 / 16u) * (gw.n_rank / 32u));
    for (auto& p : tw2) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            p.scales[r] = 127u;
            for (uint32_t b = 0u; b < 16u; ++b) p.data[r][b] = 0u;
        }
    }
    // W2 row 0, lane 0 = weight 1.0; all other weights 0 (nibble 0 -> +0).
    tw2[0].data[0][0] = 0x02u;
    std::vector<float> tx(size_t(1u) * gw.k_w1, 0.0f);
    tx[0] = 1.0f;
    tx[8] = std::ldexp(1.0f, -24);
    tx[24] = std::ldexp(1.0f, -24);
    std::vector<int32_t> tids(1, 0);
    std::vector<float> twts(1, 1.0f);
    const zeroscan::HostLayerOutput wz = zeroscan::run_layer_host(
        tx.data(), tw1.data(), tw2.data(), 1u, gw.n_rank, gw.k_w1, gw.n_w2, 1u, 1u,
        tids.data(), twts.data(), gw.clamp_scale);
    const flash_ld310::LayerOutput wref = flash_ld310::run_fused_host(
        gw, as_ld_ptr(tw1.data()), as_ld_ptr(tw2.data()), 1u, tx.data(), tids.data(),
        twts.data());
    const bool std_matches = (wz.err == 0u && wref.err == 0u &&
                              bitdiff_v(wz.out, wref.out) == 0);
    // Compute the same W1 row0 with mutated order [8,16,4,2,1] via spec primitives.
    alignas(64) float lanes[32]{};
    for (uint32_t gidx = 0u; gidx < gw.k_w1 / 32u; ++gidx) {
        const zeroscan::SwizzlePanel16& panel =
            tw1[size_t(0u) * (gw.n_rank / 16u) * (gw.k_w1 / 32u) + gidx];
        uint32_t words[4];
        std::memcpy(words, panel.data[0], sizeof(words));
        for (uint32_t j = 0u; j < 32u; ++j) {
            const float w = zeroscan::weight_from_panel(
                zeroscan::lane_nibble_word(words[j >> 3], j), panel.scales[0]);
            lanes[j] = zeroscan::strict_f32_fma(w, tx[gidx * 32u + j], lanes[j]);
        }
    }
    const uint32_t order_mut[5] = {8u, 16u, 4u, 2u, 1u};
    const float mut_total = reduce_mutated_order(lanes, order_mut);
    uint32_t merr = 0u;
    const float mut_mid = zeroscan::relu2_impl(mut_total, gw.clamp_scale, merr);
    float mut_out = 0.0f;
    zeroscan::run_combine_host(&mut_mid, tids.data(), twts.data(), 1u, 1u, 1u, 1u,
                               &mut_out);
    const float std_out = wz.out[0];
    ck(std_matches && zeroscan::f32_to_bits(mut_out) != zeroscan::f32_to_bits(std_out),
       "negative_control_lane_tree_order_killed",
       "std_bits=" + std::to_string(zeroscan::f32_to_bits(std_out)) +
           " mut_bits=" + std::to_string(zeroscan::f32_to_bits(mut_out)));
}

// ---------------------------------------------------------------------------
// Dynamic wave-instruction & memory-wait model (route-core per layer, rank0/1).
// Parsed 3D/group-310 constants are from lab/route-386 observed.txt / isa_model.py.
// Zeroscan body/prologue counts are the source emission budget documented in REPORT.md.
// ---------------------------------------------------------------------------
struct RouteMeta {
    uint32_t U = 0u;
    uint32_t c[4] = {0u, 0u, 0u, 0u};
    uint32_t lead_iters = 0u;
};

RouteMeta route_meta_canonical(uint32_t U) {
    RouteMeta m;
    m.U = U;
    const std::vector<int32_t> ids = flash_ld310::make_route_ids(U, 4u, 10u);
    std::vector<uint32_t> count(size_t(U), 0u);
    std::vector<int32_t> first(size_t(U), -1);
    for (uint32_t q = 0u; q < 40u; ++q) {
        const uint32_t eid = uint32_t(ids[q]);
        ++count[eid];
        if (first[eid] < 0) {
            first[eid] = int32_t(q);
            m.lead_iters += q;
        } else {
            m.lead_iters += uint32_t(first[eid] + 1);
        }
    }
    for (uint32_t e = 0u; e < U; ++e) {
        if (count[e] >= 1u && count[e] <= 4u) ++m.c[count[e] - 1u];
    }
    return m;
}

struct ModelCounts {
    uint64_t inst = 0u;
    uint64_t k_vld = 0u;
    uint64_t meta_ld = 0u;
    uint64_t scan_sld = 0u;
    uint64_t vmwait = 0u;
    uint64_t lgkmwait = 0u;
    uint64_t bytes = 0u;
};

constexpr uint64_t kNR = 2400u;
constexpr uint64_t kLAT = 1536u;
constexpr uint64_t kW1Blocks = 48u;
constexpr uint64_t kW2Blocks = 75u;
constexpr uint64_t kBlockPair = kNR * kW1Blocks + kLAT * kW2Blocks;  // 230,400
constexpr uint64_t kCombineInst = 192u * (141u + 10u * 45u + 62u);    // 125,376
constexpr uint64_t kCompactInst = 7424u;  // bounded 1-wave lane-0 compaction budget

// Zeroscan source emission budget (per K block, wave32, normal e8m0 path):
//   c=1 removes the 11 divergent load_panel_word_for_lane instructions from parsed 3D
//   body 80 -> 69; each extra active token adds x load + wait + 5 FMA/check/pointer ops
//   (+7). Prologue budget 300 inst/wave (3D parsed 251/252 + table/mask/slot checks).
constexpr uint32_t kZBodyInst[4] = {69u, 76u, 83u, 90u};
constexpr uint32_t kZBodyVld[4] = {3u, 4u, 5u, 6u};
constexpr uint32_t kZBodyWait[4] = {2u, 3u, 4u, 5u};
constexpr uint32_t kZProW1 = 300u;
constexpr uint32_t kZProW2 = 300u;
constexpr uint32_t kZRedW1 = 108u;  // parsed 3d_w1 reduction body
constexpr uint32_t kZRedW2 = 39u;   // parsed 3d_w2 reduction body

ModelCounts model_3d(uint32_t U) {
    (void)U;
    ModelCounts m;
    const uint64_t W1_WAVES = 40u * kNR;
    const uint64_t W2_WAVES = 40u * kLAT;
    const uint64_t w12 = W1_WAVES * (251u + kW1Blocks * 80u + 108u) +
                         W2_WAVES * (252u + kW2Blocks * 80u + 39u);
    m.inst = w12 + kCombineInst;
    m.k_vld = 4u * 40u * kBlockPair;
    m.meta_ld = 0u;
    m.scan_sld = 0u;
    m.vmwait = 3u * 40u * kBlockPair;
    m.lgkmwait = 2u * (W1_WAVES + W2_WAVES);
    m.bytes = 40u * (kNR * kW1Blocks + kLAT * kW2Blocks) * 17u;
    return m;
}

ModelCounts model_m1x4_fused() {
    // LD320 m1x4 arm: 4 independent M=1 calls of group-310 fused W1/W2/combine
    // (12 launches, 40 expert passes, no cross-token sharing).
    ModelCounts m;
    const uint64_t W1_OWN = 40u * kNR;
    const uint64_t W2_OWN = 40u * kLAT;
    const uint64_t lead_total = 4u * 45u;  // 4 calls x sum_{q=0..9} q = 180
    const uint64_t k = 40u * 93u * kBlockPair;
    const uint64_t pro = W1_OWN * 208u + W2_OWN * 209u;
    const uint64_t lead_inst = (kNR + kLAT) * lead_total * 15u;
    const uint64_t owner_scan =
        W1_OWN * (93u + 10u * 25u + 12u) + W2_OWN * (50u + 10u * 25u + 12u);
    const uint64_t red = 40u * kNR * 100u + 40u * kLAT * 31u;
    m.inst = k + pro + lead_inst + owner_scan + red + kCombineInst;
    m.k_vld = 40u * 4u * kBlockPair;
    m.meta_ld = (W1_OWN + W2_OWN) * 45u / 10u;  // avg 4.5 leader iters/slot
    m.scan_sld = (W1_OWN + W2_OWN) * 10u;      // total_items=10 per owner
    m.vmwait = m.meta_ld + 40u * 3u * kBlockPair;
    m.lgkmwait = m.scan_sld + 2u * (W1_OWN + W2_OWN);
    m.bytes = 40u * (kNR * kW1Blocks + kLAT * kW2Blocks) * 17u;
    return m;
}

ModelCounts model_group310(const RouteMeta& r) {
    ModelCounts m;
    const uint64_t U = r.U;
    const uint64_t c1 = r.c[0], c2 = r.c[1], c3 = r.c[2], c4 = r.c[3];
    const uint64_t lead = r.lead_iters;
    const uint64_t ksum = c1 * 93u + c2 * 100u + c3 * 106u + c4 * 114u;
    const uint64_t vsum = c1 * 4u + c2 * 5u + c3 * 6u + c4 * 7u;
    const uint64_t wsum = c1 * 3u + c2 * 4u + c3 * 5u + c4 * 6u;
    const uint64_t W1_WAVES = 40u * kNR;
    const uint64_t W2_WAVES = 40u * kLAT;
    const uint64_t fw_k = ksum * kBlockPair;
    const uint64_t fw_oh =
        40u * kNR * 208u + kNR * lead * 15u + U * kNR * (93u + 40u * 25u) +
        40u * kNR * 12u + 40u * kLAT * 209u + kLAT * lead * 15u +
        U * kLAT * (50u + 40u * 25u) + 40u * kLAT * 12u;
    const uint64_t fw_red = 40u * kNR * 100u + 40u * kLAT * 31u;
    m.inst = fw_k + fw_oh + fw_red + kCombineInst;
    m.k_vld = vsum * kBlockPair;
    const uint64_t lead_ld = lead * (kNR + kLAT);
    m.meta_ld = lead_ld;
    m.scan_sld = 40u * U * (kNR + kLAT);
    m.vmwait = lead_ld + wsum * kBlockPair;
    m.lgkmwait = m.scan_sld + 2u * (W1_WAVES + W2_WAVES);
    m.bytes = U * (kNR * kW1Blocks + kLAT * kW2Blocks) * 17u;
    return m;
}

ModelCounts model_zeroscan(const RouteMeta& r, const uint32_t body[4], uint32_t pro1,
                           uint32_t pro2) {
    ModelCounts m;
    const uint64_t U = r.U;
    uint64_t k_inst = 0u, k_vld = 0u, k_wait = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint64_t c = r.c[i];
        k_inst += c * uint64_t(body[i]) * kBlockPair;
        k_vld += c * uint64_t(kZBodyVld[i]) * kBlockPair;
        k_wait += c * uint64_t(kZBodyWait[i]) * kBlockPair;
    }
    const uint64_t pro = U * (kNR * uint64_t(pro1) + kLAT * uint64_t(pro2));
    const uint64_t red = 40u * kNR * kZRedW1 + 40u * kLAT * kZRedW2;
    m.inst = k_inst + pro + red + kCombineInst + kCompactInst;
    m.k_vld = k_vld;
    m.meta_ld = U * (kNR + kLAT);  // one 8-B entry load per wave
    m.scan_sld = 0u;
    m.vmwait = k_wait;
    m.lgkmwait = 2u * (40u * kNR + 40u * kLAT) + m.meta_ld;
    m.bytes = U * (kNR * kW1Blocks + kLAT * kW2Blocks) * 17u;
    return m;
}

void print_ratio(uint64_t num, uint64_t den) {
    const uint64_t r = den ? (num * 1000ull + den / 2ull) / den : 0ull;
    std::printf("%llu.%03llu", static_cast<unsigned long long>(r / 1000ull),
                static_cast<unsigned long long>(r % 1000ull));
}

void test_isa_model() {
    // Calibration against route-386 observed.txt published group-310 MC expectation
    // numbers (U=25/31/36/40), using their printed c(1..4)/lead_it rounded to 0.1.
    struct Cal {
        uint32_t U;
        uint32_t c10[4];
        uint32_t lead10;
        uint64_t pub_fw_inst;
    };
    const Cal cals[] = {
        {25u, {135u, 84u, 25u, 5u}, 5289u, 742620000ull},
        {31u, {231u, 69u, 9u, 1u}, 6348u, 893540000ull},
        {36u, {322u, 37u, 2u, 0u}, 7166u, 1018800000ull},
        {40u, {400u, 0u, 0u, 0u}, 7800u, 1118780000ull},
    };
    bool cal_ok = true;
    for (const Cal& c : cals) {
        const uint64_t ksum10 = uint64_t(c.c10[0]) * 93u + uint64_t(c.c10[1]) * 100u +
                                uint64_t(c.c10[2]) * 106u + uint64_t(c.c10[3]) * 114u;
        const uint64_t k = (ksum10 * kBlockPair) / 10u;
        const uint64_t oh =
            (40u * kNR * 208u + 40u * kNR * 12u + 40u * kLAT * 209u + 40u * kLAT * 12u) +
            (kNR * uint64_t(c.lead10) * 15u) / 10u +
            (kLAT * uint64_t(c.lead10) * 15u) / 10u +
            uint64_t(c.U) * kNR * (93u + 40u * 25u) +
            uint64_t(c.U) * kLAT * (50u + 40u * 25u);
        const uint64_t red = 40u * kNR * 100u + 40u * kLAT * 31u;
        const uint64_t total = k + oh + red;  // route-386 excludes combine
        const uint64_t lo = (c.pub_fw_inst > 5000000ull) ? c.pub_fw_inst - 5000000ull : 0ull;
        const uint64_t hi = c.pub_fw_inst + 5000000ull;
        if (total < lo || total > hi) cal_ok = false;
    }
    ck(cal_ok, "model_calibration_route386_published");

    const ModelCounts m1f = model_m1x4_fused();
    std::printf("ZSCAN_M1X4_FUSED inst=%llu k_vld=%llu leader_ld=%llu scan_sld=%llu "
                "vmwait=%llu lgkmwait=%llu bytes=%llu\n",
                static_cast<unsigned long long>(m1f.inst),
                static_cast<unsigned long long>(m1f.k_vld),
                static_cast<unsigned long long>(m1f.meta_ld),
                static_cast<unsigned long long>(m1f.scan_sld),
                static_cast<unsigned long long>(m1f.vmwait),
                static_cast<unsigned long long>(m1f.lgkmwait),
                static_cast<unsigned long long>(m1f.bytes));
    int group310_last_le = 9;
    int zeroscan_last_le = 9;
    uint64_t zs_ratio40_pm = 0ull;
    for (uint32_t U = 10u; U <= 40u; ++U) {
        const RouteMeta r = route_meta_canonical(U);
        const ModelCounts m1 = model_3d(U);
        const ModelCounts g310 = model_group310(r);
        const ModelCounts zs = model_zeroscan(r, kZBodyInst, kZProW1, kZProW2);
        if (g310.inst <= m1.inst) group310_last_le = int(U);
        if (zs.inst <= m1.inst) zeroscan_last_le = int(U);
        const uint64_t save_pct_x100 = 10000ull - (uint64_t(U) * 10000ull) / 40ull;
        std::printf("ZSCAN_ROW U=%u c1=%u c2=%u c3=%u c4=%u m1_inst=%llu "
                    "m1f_inst=%llu g310_inst=%llu zs_inst=%llu zs_over_m1=",
                    U, r.c[0], r.c[1], r.c[2], r.c[3],
                    static_cast<unsigned long long>(m1.inst),
                    static_cast<unsigned long long>(m1f.inst),
                    static_cast<unsigned long long>(g310.inst),
                    static_cast<unsigned long long>(zs.inst));
        print_ratio(zs.inst, m1.inst);
        std::printf(" zs_over_m1f=");
        print_ratio(zs.inst, m1f.inst);
        std::printf(" zs_over_g310=");
        print_ratio(zs.inst, g310.inst);
        std::printf(" m1_kvld=%llu g310_kvld=%llu g310_leadld=%llu g310_scanld=%llu "
                    "zs_kvld=%llu zs_metald=%llu m1_vmw=%llu g310_vmw=%llu zs_vmw=%llu "
                    "m1_lgw=%llu g310_lgw=%llu zs_lgw=%llu save_pct=%llu.%02llu\n",
                    static_cast<unsigned long long>(m1.k_vld),
                    static_cast<unsigned long long>(g310.k_vld),
                    static_cast<unsigned long long>(g310.meta_ld),
                    static_cast<unsigned long long>(g310.scan_sld),
                    static_cast<unsigned long long>(zs.k_vld),
                    static_cast<unsigned long long>(zs.meta_ld),
                    static_cast<unsigned long long>(m1.vmwait),
                    static_cast<unsigned long long>(g310.vmwait),
                    static_cast<unsigned long long>(zs.vmwait),
                    static_cast<unsigned long long>(m1.lgkmwait),
                    static_cast<unsigned long long>(g310.lgkmwait),
                    static_cast<unsigned long long>(zs.lgkmwait),
                    static_cast<unsigned long long>(save_pct_x100 / 100ull),
                    static_cast<unsigned long long>(save_pct_x100 % 100ull));
        if (U == 40u) {
            const uint64_t r1000 = (zs.inst * 1000ull + m1.inst / 2ull) / m1.inst;
            zs_ratio40_pm = r1000;
        }
    }
    const uint64_t zs40_m1f = (model_zeroscan(route_meta_canonical(40u), kZBodyInst,
                                              kZProW1, kZProW2).inst * 1000ull +
                               m1f.inst / 2ull) / m1f.inst;
    std::printf("ZSCAN_CROSSOVER group310_last_le_M1_U=%d zeroscan_last_le_M1_U=%d "
                "zeroscan_U40_ratio_x1000=%llu zeroscan_U40_vs_M1F_x1000=%llu\n",
                group310_last_le, zeroscan_last_le,
                static_cast<unsigned long long>(zs_ratio40_pm),
                static_cast<unsigned long long>(zs40_m1f));

    // Conservative emission sensitivity: body c1 and prologue sweeps.
    struct Var { uint32_t b1; uint32_t pro; };
    const Var vars[] = {
        {69u, 300u}, {76u, 300u}, {80u, 340u}, {84u, 340u}, {93u, 340u}, {93u, 300u},
    };
    for (const Var& v : vars) {
        uint32_t body[4] = {v.b1, v.b1 + 7u, v.b1 + 14u, v.b1 + 21u};
        int last_le = 9;
        uint64_t r40 = 0u;
        for (uint32_t U = 10u; U <= 40u; ++U) {
            const RouteMeta r = route_meta_canonical(U);
            const ModelCounts m1 = model_3d(U);
            const ModelCounts zs = model_zeroscan(r, body, v.pro, v.pro);
            if (zs.inst <= m1.inst) last_le = int(U);
            if (U == 40u) r40 = (zs.inst * 1000ull + m1.inst / 2ull) / m1.inst;
        }
        std::printf("ZSCAN_SENSITIVITY body_c1=%u pro=%u last_le_M1_U=%d "
                    "U40_ratio_x1000=%llu\n",
                    v.b1, v.pro, last_le, static_cast<unsigned long long>(r40));
    }

    // Measured 36-layer average window: 19 layers U=31 + 17 layers U=32 = 1133/1440.
    const uint64_t inst36_m1 = 19u * model_3d(31u).inst + 17u * model_3d(32u).inst;
    const uint64_t inst36_g310 = 19u * model_group310(route_meta_canonical(31u)).inst +
                                 17u * model_group310(route_meta_canonical(32u)).inst;
    const uint64_t inst36_zs = 19u * model_zeroscan(route_meta_canonical(31u), kZBodyInst,
                                                    kZProW1, kZProW2).inst +
                               17u * model_zeroscan(route_meta_canonical(32u), kZBodyInst,
                                                    kZProW1, kZProW2).inst;
    std::printf("ZSCAN_36L_AVG U_total=1133/1440 M1_inst=%llu G310_inst=%llu "
                "ZS_inst=%llu ZS_over_M1=",
                static_cast<unsigned long long>(inst36_m1),
                static_cast<unsigned long long>(inst36_g310),
                static_cast<unsigned long long>(inst36_zs));
    print_ratio(inst36_zs, inst36_m1);
    std::printf(" ZS_over_G310=");
    print_ratio(inst36_zs, inst36_g310);
    std::printf("\n");
}

}  // namespace

int main() {
    test_decode_4096();
    test_reduce_relu2();
    test_combine_primitives();
    test_compaction();
    test_validation_helpers();
    test_layers_shard_scaled();
    test_layers_full_pins();
    test_edge_cases();
    test_sentinel_fixed_grid40();
    test_negative_controls();
    test_isa_model();
    std::printf("ZSCAN_TEST checks=%d fails=%d verdict=%s\n", g_checks, g_fails,
                g_fails == 0 ? "PASS" : "FAIL");
    return g_fails == 0 ? 0 : 1;
}
