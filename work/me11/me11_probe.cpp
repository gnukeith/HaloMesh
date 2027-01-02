// me11_probe.cpp -- E-neuron independent comparator, host CPU, one core.
//
// Independent re-derivation of the shared-expert route and of the W2 skip masks
// from the documented arithmetic contract, plus an exact reproduction of the
// bench generator geometry, so that the analytic byte model and the bit-exact
// parity claim can be checked without any hardware.
//
// Nothing here is copied from the shipped host reference implementations: the
// route table, the mask rule, the canonical chain/tree order and the byte model
// are re-derived from the contract text in the spec headers and from the
// sanitized run outputs, then validated against those outputs.
//
// Build:  g++ -O2 -std=c++20 -ffp-contract=off -fno-fast-math -mfma me11_probe.cpp -o me11_probe
// Run:    see run.sh (flock + taskset + ulimit)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

// ---------------------------------------------------------------- utilities
static uint32_t f32_to_bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
static float bits_to_f32(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }
static uint32_t popcount32(uint32_t v) { uint32_t c = 0; while (v) { v &= v - 1u; ++c; } return c; }

// ------------------------------------------------- fixture PRNGs (exact copy)
static uint64_t sm64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
static uint32_t mix_u32(uint32_t i) {
    i ^= i >> 16; i *= 0x7feb352du; i ^= i >> 15; i *= 0x846ca68bu;
    return i ^ (i >> 16);
}
static uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0u) { const uint32_t t = a % b; a = b; b = t; }
    return a;
}

// ------------------------------------------------------- MXFP4 W2 geometry
static constexpr uint32_t kN = 1536;   // W2 output rows (expert latent dim)
static constexpr uint32_t kK = 2400;   // rank0/1 TP3 neuron shard of 7168
static constexpr uint32_t kG = kK / 32u;
static constexpr uint32_t kTopK = 10u;
static constexpr uint32_t kArena = 36u;
static constexpr uint64_t kW2Seed = 0x5151A5A5ull;

// -------------------------------------------- canonical MXFP4 weight decode
static float decode_e2m1(uint8_t nib) {
    const uint32_t m = nib & 7u;
    const uint32_t mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22u);
    const uint32_t sign = uint32_t(nib & 8u) << 28u;
    return bits_to_f32(mag | sign);
}
static float scale_ftz_safe(float val, uint8_t e8m0) {
    if (e8m0 == 0xFFu) return bits_to_f32(0x7FC00000u);
    if (e8m0 == 0x00u) { const float a = val * 0x1p-64f; return a * 0x1p-63f; }
    return val * bits_to_f32(uint32_t(e8m0) << 23u);
}
static float weight_from_panel(uint8_t nib, uint8_t sc) {
    const float e = (nib == 8u || nib == 0u) ? 0.0f : decode_e2m1(nib);
    return scale_ftz_safe(e, sc);
}
static uint32_t dense_nibble_byte_index(uint32_t j) { return (j >> 3) * 4u + (j & 3u); }
static uint32_t dense_nibble_shift(uint32_t j) { return ((j >> 2) & 1u) * 4u; }
static uint8_t dense_block_nibble(const uint8_t* blk, uint32_t j) {
    return uint8_t((blk[dense_nibble_byte_index(j)] >> dense_nibble_shift(j)) & 0x0Fu);
}

// --------------------------------------------------- exact bench generators
static void make_mid(std::vector<float>& mid, uint32_t rows, uint32_t K, double s,
                     uint64_t seed) {
    mid.assign(size_t(rows) * K, 0.0f);
    uint32_t active = K;
    if (s >= 1.0) {
        active = 0u;
    } else if (s > 0.0) {
        const long long zeros = static_cast<long long>(s * double(K) + 0.5);
        active = (zeros >= static_cast<long long>(K)) ? 0u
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
static bool make_route(uint32_t M, uint32_t top_k, uint32_t& U_out,
                       std::vector<int32_t>& ids) {
    ids.clear();
    if (M == 1u && top_k == 10u) {
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(sl));
        U_out = 10u; return true;
    }
    if (M == 4u && top_k == 10u) {
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(sl));
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(10u + sl));
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(20u + sl));
        for (uint32_t sl = 0u; sl < 6u; ++sl) ids.push_back(int32_t(30u + sl));
        for (uint32_t sl = 0u; sl < 4u; ++sl) ids.push_back(int32_t(sl));
        U_out = 36u; return true;
    }
    return false;
}
// Shared/dense BF16 weight fixture (neuron k, output row r), exact bench copy.
static uint16_t bench_weight_shared(uint32_t k, uint32_t r, uint32_t N) {
    const uint32_t pos = (r + 37u * k) % N;
    const uint32_t e = pos < 3u ? 130u + pos : 115u + pos % 15u;
    return uint16_t((e << 7) | (mix_u32(k * N + r) & 0x807fu));
}

// ------------------------------------------- my own compact route derivation
struct Entry { uint16_t eid; uint8_t tmask; uint8_t slot[4]; };
static uint32_t compact_route(const std::vector<int32_t>& ids, uint32_t M, uint32_t top_k,
                              uint32_t num_experts, std::vector<Entry>& tab, uint32_t& U) {
    U = 0u;
    tab.assign(40, Entry{0xFFFFu, 0u, {0u, 0u, 0u, 0u}});
    uint32_t err = 0u;
    for (uint32_t q = 0u; q < M * top_k; ++q) {
        const int32_t eid = ids[q];
        if (eid == -1) continue;
        if (eid < -1 || static_cast<uint32_t>(eid) >= num_experts) { err |= 1u; continue; }
        uint32_t idx = 40u;
        for (uint32_t i = 0u; i < U; ++i)
            if (tab[i].eid == static_cast<uint16_t>(eid)) { idx = i; break; }
        if (idx == 40u) { idx = U; tab[U].eid = static_cast<uint16_t>(eid); tab[U].tmask = 0u; ++U; }
        const uint32_t m = q / top_k, sl = q % top_k, bit = 1u << m;
        if ((uint32_t(tab[idx].tmask) & bit) != 0u) { err |= 2u; continue; }
        tab[idx].tmask = uint8_t(uint32_t(tab[idx].tmask) | bit);
        tab[idx].slot[m] = uint8_t(sl);
    }
    return err;
}

// ------------------------------------------ my own mask / active-list derivation
// masks[g] bit j set  <=>  neuron (g*32+j) must be physically read for this entry.
struct MaskStats { uint64_t act_neurons = 0; uint64_t act_groups = 0;
                   uint32_t unsafe_lanes = 0; uint32_t forced_lanes = 0; };
static void derive_masks(const float* mid, const Entry& e, uint32_t K, uint32_t top_k,
                         const uint32_t* force, const uint8_t* safe, uint32_t* masks,
                         uint16_t* counts, uint8_t* glists, MaskStats& st) {
    const uint32_t G = K / 32u;
    uint32_t rows[4]; uint32_t C = 0u;
    for (uint32_t m = 0u; m < 4u; ++m)
        if ((e.tmask & (1u << m)) != 0u) rows[C++] = m * top_k + uint32_t(e.slot[m]);
    uint32_t unsafe_mask = 0u, forced = 0u;
    for (uint32_t g = 0u; g < G; ++g) {
        uint32_t word = (force != nullptr) ? force[g] : 0u;
        forced |= word;
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint32_t k = (g << 5) + j;
            const uint32_t safe_field = (safe != nullptr) ? uint32_t(safe[g * 32u + j]) : 1u;
            bool act = ((word >> j) & 1u) != 0u;
            bool unsafe = false;
            for (uint32_t t = 0u; t < C; ++t) {
                const uint32_t bits = f32_to_bits(mid[size_t(rows[t]) * K + k]);
                if ((bits & 0x7FFFFFFFu) == 0u) continue;      // +-0: product is +-0
                act = true;
                const uint32_t ef = (bits >> 23) & 0xFFu;
                if (ef == 0u || ef == 255u || ef < safe_field) unsafe = true;
            }
            if (act) word |= (1u << j);
            if (unsafe) unsafe_mask |= (1u << j);
        }
        masks[g] = word;
    }
    if (unsafe_mask != 0u) for (uint32_t g = 0u; g < G; ++g) masks[g] |= unsafe_mask;
    st.unsafe_lanes = popcount32(unsafe_mask);
    st.forced_lanes = popcount32(forced);
    for (uint32_t j = 0u; j < 32u; ++j) {
        uint32_t cnt = 0u;
        for (uint32_t g = 0u; g < G; ++g)
            if (((masks[g] >> j) & 1u) != 0u) { glists[size_t(j) * G + cnt] = uint8_t(g); ++cnt; }
        counts[j] = uint16_t(cnt);
        st.act_neurons += cnt;
    }
    for (uint32_t g = 0u; g < G; ++g) if (masks[g] != 0u) ++st.act_groups;
}

// ------------------------------------------------------------- byte model
static uint64_t dense_logical_bytes(uint32_t U) {
    return uint64_t(U) * (uint64_t(kN) * kK / 2u + uint64_t(kN) * (kK / 32u));
}
static uint64_t gated_logical_bytes(const MaskStats& st, uint32_t U) {
    return st.act_neurons * (kN / 2u) + st.act_groups * uint64_t(kN) + uint64_t(U) * 64u +
           st.act_neurons;
}

// -------------------------------------------------- canonical W2 arithmetic
static void entry_rows(const Entry& e, uint32_t top_k, uint32_t rows[4], uint32_t& C) {
    C = 0u;
    for (uint32_t m = 0u; m < 4u; ++m)
        if ((e.tmask & (1u << m)) != 0u) rows[C++] = m * top_k + uint32_t(e.slot[m]);
}
static void canonical_dense(const float* mid, const uint8_t* scales, const uint8_t* nibbles,
                            const Entry& e, uint32_t N, uint32_t K, uint32_t top_k,
                            float* out) {
    const uint32_t G = K / 32u;
    uint32_t rows[4]; uint32_t C; entry_rows(e, top_k, rows, C);
    for (uint32_t n = 0u; n < N; ++n) {
        float lanes[4][32];
        for (uint32_t t = 0u; t < C; ++t)
            for (uint32_t j = 0u; j < 32u; ++j) lanes[t][j] = 0.0f;
        for (uint32_t g = 0u; g < G; ++g) {
            const uint8_t sc = scales[size_t(n) * G + g];
            const uint8_t* blk = nibbles + (size_t(n) * G + g) * 16u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                const float w = weight_from_panel(dense_block_nibble(blk, j), sc);
                const uint32_t k = (g << 5) + j;
                for (uint32_t t = 0u; t < C; ++t)
                    lanes[t][j] = std::fmaf(w, mid[size_t(rows[t]) * K + k], lanes[t][j]);
            }
        }
        for (uint32_t t = 0u; t < C; ++t) {
            float a[32];
            for (uint32_t j = 0u; j < 32u; ++j) a[j] = lanes[t][j];
            for (uint32_t s = 16u; s > 0u; s >>= 1u)
                for (uint32_t j = 0u; j < s; ++j) a[j] = a[j] + a[j + s];
            out[size_t(rows[t]) * N + n] = a[0];
        }
    }
}
static void gated_order_preserving(const float* mid, const uint8_t* scales,
                                   const uint8_t* nibbles, const Entry& e, uint32_t N,
                                   uint32_t K, uint32_t top_k, const uint16_t* counts,
                                   const uint8_t* glists, float* out) {
    const uint32_t G = K / 32u;
    uint32_t rows[4]; uint32_t C; entry_rows(e, top_k, rows, C);
    for (uint32_t pass = 0u; pass < C; ++pass) {
        const uint32_t row = rows[pass];
        for (uint32_t n = 0u; n < N; ++n) {
            float a[16];
            for (uint32_t j = 0u; j < 16u; ++j) {
                float chain[2];
                for (uint32_t q = 0u; q < 2u; ++q) {
                    const uint32_t neuron = j + 16u * q;
                    const uint32_t cnt = uint32_t(counts[neuron]);
                    const uint8_t* list = glists + size_t(neuron) * G;
                    float acc = 0.0f;
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        const uint32_t g = uint32_t(list[i]);
                        const uint8_t sc = scales[size_t(n) * G + g];
                        const uint8_t* blk = nibbles + (size_t(n) * G + g) * 16u;
                        const float w = weight_from_panel(dense_block_nibble(blk, neuron), sc);
                        acc = std::fmaf(w, mid[size_t(row) * K + ((g << 5) + neuron)], acc);
                    }
                    chain[q] = acc;
                }
                a[j] = chain[0] + chain[1];
            }
            for (uint32_t s = 8u; s > 0u; s >>= 1u)
                for (uint32_t j = 0u; j < s; ++j) a[j] = a[j] + a[j + s];
            out[size_t(row) * N + n] = a[0];
        }
    }
}
static void gated_compacting(const float* mid, const uint8_t* scales, const uint8_t* nibbles,
                             const Entry& e, uint32_t N, uint32_t K, uint32_t top_k,
                             const uint16_t* counts, const uint8_t* glists, float* out) {
    const uint32_t G = K / 32u;
    uint32_t rows[4]; uint32_t C; entry_rows(e, top_k, rows, C);
    for (uint32_t pass = 0u; pass < C; ++pass) {
        const uint32_t row = rows[pass];
        for (uint32_t n = 0u; n < N; ++n) {
            float total = 0.0f;
            for (uint32_t neuron = 0u; neuron < 32u; ++neuron) {
                const uint32_t cnt = uint32_t(counts[neuron]);
                const uint8_t* list = glists + size_t(neuron) * G;
                float acc = 0.0f;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint32_t g = uint32_t(list[i]);
                    const uint8_t sc = scales[size_t(n) * G + g];
                    const uint8_t* blk = nibbles + (size_t(n) * G + g) * 16u;
                    const float w = weight_from_panel(dense_block_nibble(blk, neuron), sc);
                    acc = std::fmaf(w, mid[size_t(row) * K + ((g << 5) + neuron)], acc);
                }
                total = total + acc;
            }
            out[size_t(row) * N + n] = total;
        }
    }
}
static void gated_tolerance(const float* mid, const uint8_t* scales, const uint8_t* nibbles,
                            const Entry& e, uint32_t N, uint32_t K, uint32_t top_k,
                            float* out) {
    const uint32_t G = K / 32u;
    uint32_t rows[4]; uint32_t C; entry_rows(e, top_k, rows, C);
    for (uint32_t pass = 0u; pass < C; ++pass) {
        const uint32_t row = rows[pass];
        for (uint32_t n = 0u; n < N; ++n) {
            float a[16];
            for (uint32_t j = 0u; j < 16u; ++j) {
                float chain[2];
                for (uint32_t q = 0u; q < 2u; ++q) {
                    const uint32_t neuron = j + 16u * q;
                    float acc = 0.0f;
                    for (uint32_t g = 0u; g < G; ++g) {
                        const float x = mid[size_t(row) * K + ((g << 5) + neuron)];
                        if (std::fabs(x) < 0x1p-40f) continue;   // tolerance skip
                        const uint8_t sc = scales[size_t(n) * G + g];
                        const uint8_t* blk = nibbles + (size_t(n) * G + g) * 16u;
                        const float w = weight_from_panel(dense_block_nibble(blk, neuron), sc);
                        acc = std::fmaf(w, x, acc);
                    }
                    chain[q] = acc;
                }
                a[j] = chain[0] + chain[1];
            }
            for (uint32_t s = 8u; s > 0u; s >>= 1u)
                for (uint32_t j = 0u; j < s; ++j) a[j] = a[j] + a[j + s];
            out[size_t(row) * N + n] = a[0];
        }
    }
}

static void gated_reverse(const float* mid, const uint8_t* scales, const uint8_t* nibbles,
                           const Entry& e, uint32_t N, uint32_t K, uint32_t top_k,
                           const uint16_t* counts, const uint8_t* glists, float* out) {
    const uint32_t G = K / 32u;
    uint32_t rows[4]; uint32_t C; entry_rows(e, top_k, rows, C);
    for (uint32_t pass = 0u; pass < C; ++pass) {
        const uint32_t row = rows[pass];
        for (uint32_t n = 0u; n < N; ++n) {
            float a[16];
            for (uint32_t j = 0u; j < 16u; ++j) {
                float chain[2];
                for (uint32_t q = 0u; q < 2u; ++q) {
                    const uint32_t neuron = j + 16u * q;
                    const uint32_t cnt = uint32_t(counts[neuron]);
                    const uint8_t* list = glists + size_t(neuron) * G;
                    float acc = 0.0f;
                    for (uint32_t i = cnt; i-- > 0u;) {          // descending g
                        const uint32_t g = uint32_t(list[i]);
                        const uint8_t sc = scales[size_t(n) * G + g];
                        const uint8_t* blk = nibbles + (size_t(n) * G + g) * 16u;
                        const float w = weight_from_panel(dense_block_nibble(blk, neuron), sc);
                        acc = std::fmaf(w, mid[size_t(row) * K + ((g << 5) + neuron)], acc);
                    }
                    chain[q] = acc;
                }
                a[j] = chain[0] + chain[1];
            }
            for (uint32_t s = 8u; s > 0u; s >>= 1u)
                for (uint32_t j = 0u; j < s; ++j) a[j] = a[j] + a[j + s];
            out[size_t(row) * N + n] = a[0];
        }
    }
}
// Same geometry, activations with a full 24-bit mantissa (not the shipped
// fixture's 6-bit grid), so that partial sums are not exactly representable.
static void make_mid_wide(std::vector<float>& mid, uint32_t rows, uint32_t K, double s,
                          uint64_t seed) {
    make_mid(mid, rows, K, s, seed);
    for (uint32_t r = 0u; r < rows; ++r)
        for (uint32_t k = 0u; k < K; ++k) {
            float& v = mid[size_t(r) * K + k];
            if (v == 0.0f) continue;
            const uint64_t hv = sm64(seed ^ (uint64_t(r) << 32) ^ k ^ 0xABCDEFull);
            v = 0.0625f + float(hv >> 40) * 0x1p-24f;
        }
}
static uint32_t bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    uint32_t d = 0u;
    for (size_t i = 0; i < a.size(); ++i)
        if (f32_to_bits(a[i]) != f32_to_bits(b[i])) ++d;
    return d;
}

// ----------------------------------------- streaming weight metadata (force/safe)
static int f32_floor_log2_nonzero_bits(uint32_t abs_bits) {
    const uint32_t e = (abs_bits >> 23) & 0xFFu;
    if (e != 0u) return int(e) - 127;
    const uint32_t mant = abs_bits & 0x007FFFFFu;
    int top = 31; while (((mant >> top) & 1u) == 0u) --top;
    return top - 149;
}
static uint8_t safe_min_exp_field_from_floor_log2(int wlog2) {
    const int f = 27 - wlog2;
    if (f <= 1) return 1u;
    if (f >= 255) return 255u;
    return uint8_t(f);
}
struct ExpertMeta { std::vector<uint32_t> force; std::vector<uint8_t> safe; bool all_normal; };
static void expert_meta(uint32_t e, uint32_t N, uint32_t K, ExpertMeta& m) {
    const uint32_t G = K / 32u;
    m.force.assign(G, 0u);
    m.safe.assign(size_t(G) * 32u, 1u);
    m.all_normal = true;
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < G; ++g) {
            const size_t idx = size_t(n) * G + g;
            const uint64_t rs = sm64(kW2Seed ^ (uint64_t(e) << 40) ^
                                     (uint64_t(idx) * 0x9E3779B97F4A7C15ull));
            const uint8_t sc = uint8_t(120u + (rs % 6u));
            if (sc == 0u || sc >= 253u) m.all_normal = false;
            uint8_t blk[16];
            const uint64_t rb = sm64(kW2Seed + (uint64_t(e) << 40) + idx);
            for (uint32_t q = 0u; q < 16u; ++q) blk[q] = uint8_t(sm64(rb + q) & 0xFFu);
            uint32_t fw = m.force[g];
            for (uint32_t j = 0u; j < 32u; ++j) {
                const float w = weight_from_panel(dense_block_nibble(blk, j), sc);
                const uint32_t wb = f32_to_bits(w);
                uint8_t* sf = m.safe.data() + g * 32u + j;
                if ((wb & 0x7F800000u) == 0x7F800000u) {
                    fw |= (1u << j);
                } else if ((wb & 0x7FFFFFFFu) != 0u) {
                    const uint8_t f = safe_min_exp_field_from_floor_log2(
                        f32_floor_log2_nonzero_bits(wb & 0x7FFFFFFFu));
                    if (f > *sf) *sf = f;
                }
            }
            m.force[g] = fw;
        }
    }
}
static void expert_weights(uint32_t e, uint32_t N, uint32_t K, std::vector<uint8_t>& scales,
                           std::vector<uint8_t>& nibbles) {
    const uint32_t G = K / 32u;
    scales.assign(size_t(N) * G, 0u);
    nibbles.assign(size_t(N) * G * 16u, 0u);
    for (uint32_t n = 0u; n < N; ++n)
        for (uint32_t g = 0u; g < G; ++g) {
            const size_t idx = size_t(n) * G + g;
            const uint64_t rs = sm64(kW2Seed ^ (uint64_t(e) << 40) ^
                                     (uint64_t(idx) * 0x9E3779B97F4A7C15ull));
            scales[idx] = uint8_t(120u + (rs % 6u));
            const uint64_t rb = sm64(kW2Seed + (uint64_t(e) << 40) + idx);
            for (uint32_t q = 0u; q < 16u; ++q)
                nibbles[idx * 16u + q] = uint8_t(sm64(rb + q) & 0xFFu);
        }
}

// ------------------------------------------------------ run-file key=value parser
struct KV { std::map<std::string, std::string> kv; std::string raw; };
static std::vector<KV> parse_runs(const std::string& path, const char* prefixes[], int np) {
    std::vector<KV> out;
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return out;
    char line[8192];
    while (std::fgets(line, sizeof(line), f)) {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        bool hit = false;
        for (int i = 0; i < np; ++i)
            if (s.rfind(prefixes[i], 0) == 0) { hit = true; break; }
        if (!hit) continue;
        KV e; e.raw = s;
        size_t i = 0;
        while (i < s.size()) {
            while (i < s.size() && s[i] == ' ') ++i;
            size_t j = i;
            while (j < s.size() && s[j] != '=' && s[j] != ' ') ++j;
            if (j >= s.size() || s[j] != '=') { i = j; continue; }
            const std::string key = s.substr(i, j - i);
            size_t k = j + 1;
            while (k < s.size() && s[k] != ' ') ++k;
            e.kv[key] = s.substr(j + 1, k - j - 1);
            i = k;
        }
        out.push_back(e);
    }
    std::fclose(f);
    return out;
}
static double num(const KV& e, const char* k, double dflt = -1.0) {
    auto it = e.kv.find(k);
    if (it == e.kv.end()) return dflt;
    return std::strtod(it->second.c_str(), nullptr);
}

// ================================================================== parts
static void part_a_byte_model() {
    std::printf("\n=== PART A: independent route+mask derivation vs sanitized runs ===\n");
    struct Ref { uint32_t M, U; double s; unsigned long long gb; };
    const Ref refs[] = {
        {4, 36, 0.00, 70591104ull}, {4, 36, 0.50, 39182118ull}, {4, 36, 0.70, 25473964ull},
        {4, 36, 0.85, 14875756ull}, {4, 36, 0.90, 11223841ull}, {4, 36, 0.95, 7284658ull},
        {4, 36, 1.00, 2304ull},    {1, 10, 0.00, 19608640ull}, {1, 10, 0.50, 10380640ull},
        {1, 10, 0.70, 6634144ull}, {1, 10, 0.85, 3921040ull},  {1, 10, 0.90, 2906080ull},
        {1, 10, 0.95, 1998640ull}, {1, 10, 1.00, 640ull},
    };
    const double svals[7] = {0.0, 0.5, 0.7, 0.85, 0.9, 0.95, 1.0};
    const uint32_t Ms[2] = {4u, 1u}, Us[2] = {36u, 10u};
    uint32_t ok = 0, bad = 0;
    for (uint32_t cfg = 0u; cfg < 2u; ++cfg) {
        const uint32_t M = Ms[cfg], Ut = Us[cfg];
        std::vector<int32_t> ids; uint32_t Uh = 0u;
        if (!make_route(M, kTopK, Uh, ids)) { std::printf("ROUTE_FAIL M=%u\n", M); continue; }
        std::vector<Entry> tab; uint32_t U = 0u;
        const uint32_t rerr = compact_route(ids, M, kTopK, kArena, tab, U);
        uint32_t c2 = 0u, c1 = 0u;
        for (uint32_t z = 0u; z < U; ++z)
            (popcount32(tab[z].tmask) == 2u ? c2 : c1) += 1u;
        std::printf("ROUTE M=%u top_k=%u U=%u entries_C1=%u entries_C2=%u err=%u\n", M,
                    kTopK, U, c1, c2, rerr);
        for (uint32_t si = 0u; si < 7u; ++si) {
            const double s = svals[si];
            const uint64_t seed = 0xB0000000ull ^ (uint64_t(M) << 20) ^ uint64_t(si * 0x10001u);
            std::vector<float> mid;
            make_mid(mid, M * kTopK, kK, s, seed);
            MaskStats tot;
            std::vector<uint32_t> masks(kG);
            std::vector<uint16_t> counts(32u);
            std::vector<uint8_t> glists(size_t(32u) * kG);
            for (uint32_t z = 0u; z < U; ++z) {
                MaskStats st;
                derive_masks(mid.data(), tab[z], kK, kTopK, nullptr, nullptr, masks.data(),
                             counts.data(), glists.data(), st);
                tot.act_neurons += st.act_neurons;
                tot.act_groups += st.act_groups;
                tot.unsafe_lanes += st.unsafe_lanes;
                tot.forced_lanes += st.forced_lanes;
            }
            const uint64_t gb = gated_logical_bytes(tot, U);
            unsigned long long ref = 0ull;
            for (const Ref& r : refs)
                if (r.M == M && r.U == Ut && r.s == s) ref = r.gb;
            const bool match = (gb == ref);
            match ? ++ok : ++bad;
            std::printf("BYTES M=%u U=%u s=%.2f act_neurons=%llu act_groups=%llu "
                        "unsafe_lanes=%u forced_lanes=%u mine=%llu run=%llu %s\n",
                        M, U, s, (unsigned long long)tot.act_neurons,
                        (unsigned long long)tot.act_groups, tot.unsafe_lanes,
                        tot.forced_lanes, (unsigned long long)gb, ref,
                        match ? "MATCH" : "MISMATCH");
        }
    }
    std::printf("PART_A_SUMMARY matched=%u mismatched=%u\n", ok, bad);
}

static void part_b_arithmetic() {
    std::printf("\n=== PART B: bit-exactness of the skip on the exact generator ===\n");
    uint32_t forced_experts = 0u, unsafe_fields = 0u, nonnormal = 0u;
    uint8_t max_safe = 0u;
    for (uint32_t e = 0u; e < kArena; ++e) {
        ExpertMeta m;
        expert_meta(e, kN, kK, m);
        uint32_t fw = 0u;
        for (uint32_t g = 0u; g < kG; ++g) fw |= m.force[g];
        if (fw != 0u) ++forced_experts;
        for (uint8_t v : m.safe) { if (v > max_safe) max_safe = v; if (v != 1u) ++unsafe_fields; }
        if (!m.all_normal) ++nonnormal;
    }
    std::printf("WEIGHTS experts=%u forced_experts=%u all_scales_normal_experts=%u "
                "max_safe_min_exp_field=%u lanes_with_safe_gt1=%u\n",
                kArena, forced_experts, kArena - nonnormal, unsigned(max_safe),
                unsafe_fields);

    std::vector<int32_t> ids; uint32_t Uh = 0u;
    make_route(1u, kTopK, Uh, ids);
    std::vector<Entry> tab; uint32_t U = 0u;
    compact_route(ids, 1u, kTopK, kArena, tab, U);
    const size_t out_elems = size_t(kTopK) * kN;
    for (double s : {0.5, 0.85, 0.95}) {
        const uint64_t seed = 0xB0000000ull ^ (uint64_t(1u) << 20);
        std::vector<float> mid;
        make_mid(mid, kTopK, kK, s, seed);
        std::vector<uint32_t> masks(kG);
        std::vector<uint16_t> counts(32u);
        std::vector<uint8_t> glists(size_t(32u) * kG);
        uint32_t diff_gated = 0u, diff_compact = 0u;
        MaskStats tot;
        for (uint32_t z = 0u; z < U; ++z) {
            const uint32_t e = uint32_t(tab[z].eid);
            std::vector<uint8_t> sc, nb;
            expert_weights(e, kN, kK, sc, nb);
            ExpertMeta m; expert_meta(e, kN, kK, m);
            MaskStats st;
            derive_masks(mid.data(), tab[z], kK, kTopK, m.force.data(), m.safe.data(),
                         masks.data(), counts.data(), glists.data(), st);
            tot.act_neurons += st.act_neurons; tot.act_groups += st.act_groups;
            std::vector<float> a(out_elems, 0.0f), b(out_elems, 0.0f), c(out_elems, 0.0f);
            canonical_dense(mid.data(), sc.data(), nb.data(), tab[z], kN, kK, kTopK, a.data());
            gated_order_preserving(mid.data(), sc.data(), nb.data(), tab[z], kN, kK, kTopK,
                                   counts.data(), glists.data(), b.data());
            gated_compacting(mid.data(), sc.data(), nb.data(), tab[z], kN, kK, kTopK,
                             counts.data(), glists.data(), c.data());
            diff_gated += bit_diffs(a, b);
            diff_compact += bit_diffs(a, c);
        }
        std::printf("PARITY M=1 U=10 s=%.2f act_neurons=%llu act_groups=%llu "
                    "order_preserving_skip_diffs=%u compacting_skip_diffs=%u\n",
                    s, (unsigned long long)tot.act_neurons,
                    (unsigned long long)tot.act_groups, diff_gated, diff_compact);
    }
    // (a) Is the shipped fixture's accumulation exact? Compare the FP32 chain
    // against the same chain evaluated in double (exact for these magnitudes).
    {
        std::vector<float> mid;
        make_mid(mid, kTopK, kK, 0.85, 0xB0000000ull ^ (uint64_t(1u) << 20) ^ uint64_t(3u * 0x10001u));
        std::vector<uint8_t> sc, nb;
        expert_weights(0u, kN, kK, sc, nb);
        std::vector<float> a(out_elems, 0.0f);
        canonical_dense(mid.data(), sc.data(), nb.data(), tab[0], kN, kK, kTopK, a.data());
        uint32_t inexact = 0u;
        const uint32_t G = kK / 32u;
        uint32_t rows[4]; uint32_t C; entry_rows(tab[0], kTopK, rows, C);
        for (uint32_t n = 0u; n < kN; ++n) {
            double lanes[32];
            for (uint32_t j = 0u; j < 32u; ++j) lanes[j] = 0.0;
            for (uint32_t g = 0u; g < G; ++g) {
                const uint8_t s8 = sc[size_t(n) * G + g];
                const uint8_t* blk = nb.data() + (size_t(n) * G + g) * 16u;
                for (uint32_t j = 0u; j < 32u; ++j)
                    lanes[j] += double(weight_from_panel(dense_block_nibble(blk, j), s8)) *
                                double(mid[size_t(rows[0]) * kK + ((g << 5) + j)]);
            }
            for (uint32_t s = 16u; s > 0u; s >>= 1u)
                for (uint32_t j = 0u; j < s; ++j) lanes[j] = lanes[j] + lanes[j + s];
            if (double(a[n]) != lanes[0]) ++inexact;
        }
        std::printf("EXACTNESS_FIXTURE fp32_vs_exact_double_diffs=%u of %u "
                    "(0 means the fixture cannot detect reassociation)\n", inexact, kN);
    }
    // (b) Discriminating order controls on a full-mantissa activation fixture.
    {
        std::vector<float> mid;
        make_mid_wide(mid, kTopK, kK, 0.85, 0xB0000000ull ^ (uint64_t(1u) << 20) ^ uint64_t(3u * 0x10001u));
        std::vector<uint8_t> sc, nb;
        expert_weights(0u, kN, kK, sc, nb);
        ExpertMeta m; expert_meta(0u, kN, kK, m);
        std::vector<uint32_t> masks(kG); std::vector<uint16_t> counts(32u);
        std::vector<uint8_t> glists(size_t(32u) * kG);
        MaskStats st;
        derive_masks(mid.data(), tab[0], kK, kTopK, m.force.data(), m.safe.data(),
                     masks.data(), counts.data(), glists.data(), st);
        std::vector<float> a(out_elems, 0.0f), b(out_elems, 0.0f), c(out_elems, 0.0f),
            d(out_elems, 0.0f);
        canonical_dense(mid.data(), sc.data(), nb.data(), tab[0], kN, kK, kTopK, a.data());
        gated_order_preserving(mid.data(), sc.data(), nb.data(), tab[0], kN, kK, kTopK,
                               counts.data(), glists.data(), b.data());
        gated_compacting(mid.data(), sc.data(), nb.data(), tab[0], kN, kK, kTopK,
                         counts.data(), glists.data(), c.data());
        gated_reverse(mid.data(), sc.data(), nb.data(), tab[0], kN, kK, kTopK,
                      counts.data(), glists.data(), d.data());
        std::printf("ORDER_CONTROLS wide_mantissa act_neurons=%llu order_preserving_diffs=%u "
                    "compacting_diffs=%u reverse_order_diffs=%u\n",
                    (unsigned long long)st.act_neurons, bit_diffs(a, b), bit_diffs(a, c),
                    bit_diffs(a, d));
    }
    // (c) Tolerance control: every non-zero input is tiny, so the whole output
    // is tiny. An exact +-0 mask must reproduce it; a tolerance mask must not.
    {
        std::vector<float> mid(size_t(kTopK) * kK, 0.0f);
        for (uint32_t k = 0u; k < kK; ++k)
            if (k % 7u == 0u) mid[size_t(0) * kK + k] = std::ldexp(1.0f, -60);
        std::vector<uint8_t> sc, nb;
        expert_weights(0u, kN, kK, sc, nb);
        ExpertMeta m; expert_meta(0u, kN, kK, m);
        std::vector<uint32_t> masks(kG); std::vector<uint16_t> counts(32u);
        std::vector<uint8_t> glists(size_t(32u) * kG);
        MaskStats st;
        derive_masks(mid.data(), tab[0], kK, kTopK, m.force.data(), m.safe.data(),
                     masks.data(), counts.data(), glists.data(), st);
        std::vector<float> a(out_elems, 0.0f), b(out_elems, 0.0f), c(out_elems, 0.0f);
        canonical_dense(mid.data(), sc.data(), nb.data(), tab[0], kN, kK, kTopK, a.data());
        gated_order_preserving(mid.data(), sc.data(), nb.data(), tab[0], kN, kK, kTopK,
                               counts.data(), glists.data(), b.data());
        gated_tolerance(mid.data(), sc.data(), nb.data(), tab[0], kN, kK, kTopK, c.data());
        uint32_t nonzero_out = 0u;
        for (size_t i = 0; i < size_t(kN); ++i) if (a[i] != 0.0f) ++nonzero_out;
        std::printf("TOLERANCE_CONTROL all_tiny_inputs nonzero_outputs=%u "
                    "exact_zero_mask_diffs=%u tolerance_mask_diffs=%u\n", nonzero_out,
                    bit_diffs(a, b), bit_diffs(a, c));
    }
    {
        std::vector<float> mid;
        make_mid(mid, kTopK, kK, 0.0, 0xB0000000ull ^ (uint64_t(1u) << 20));
        MaskStats tot;
        std::vector<uint32_t> masks(kG); std::vector<uint16_t> counts(32u);
        std::vector<uint8_t> glists(size_t(32u) * kG);
        for (uint32_t z = 0u; z < U; ++z) {
            MaskStats st;
            derive_masks(mid.data(), tab[z], kK, kTopK, nullptr, nullptr, masks.data(),
                         counts.data(), glists.data(), st);
            tot.act_neurons += st.act_neurons; tot.act_groups += st.act_groups;
        }
        std::printf("ALL_ACTIVE_CONTROL M=1 U=10 s=0.00 act_neurons=%llu act_groups=%llu "
                    "gated_bytes=%llu dense_bytes=%llu\n",
                    (unsigned long long)tot.act_neurons, (unsigned long long)tot.act_groups,
                    (unsigned long long)gated_logical_bytes(tot, U),
                    (unsigned long long)dense_logical_bytes(U));
    }
}

static void part_c_unsafe() {
    std::printf("\n=== PART C: unsafe-lane collapse from one tiny weight per lane ===\n");
    std::vector<int32_t> ids; uint32_t Uh = 0u;
    make_route(1u, kTopK, Uh, ids);
    std::vector<Entry> tab; uint32_t U = 0u;
    compact_route(ids, 1u, kTopK, kArena, tab, U);
    std::vector<float> mid;
    make_mid(mid, kTopK, kK, 0.85, 0xB0000000ull ^ (uint64_t(1u) << 20) ^ uint64_t(3u * 0x10001u));
    for (uint32_t inject : {0u, 8u, 32u, 320u, 2400u}) {
        MaskStats tot;
        std::vector<uint32_t> masks(kG); std::vector<uint16_t> counts(32u);
        std::vector<uint8_t> glists(size_t(32u) * kG);
        for (uint32_t z = 0u; z < U; ++z) {
            ExpertMeta m; expert_meta(uint32_t(tab[z].eid), kN, kK, m);
            for (uint32_t i = 0u; i < inject; ++i) {
                const uint32_t g = i / 32u, j = i % 32u;
                const uint8_t f = safe_min_exp_field_from_floor_log2(-128);
                if (f > m.safe[g * 32u + j]) m.safe[g * 32u + j] = f;
            }
            MaskStats st;
            derive_masks(mid.data(), tab[z], kK, kTopK, m.force.data(), m.safe.data(),
                         masks.data(), counts.data(), glists.data(), st);
            tot.act_neurons += st.act_neurons; tot.act_groups += st.act_groups;
            tot.unsafe_lanes += st.unsafe_lanes;
        }
        const uint64_t gb = gated_logical_bytes(tot, U);
        const uint64_t db = dense_logical_bytes(U);
        std::printf("UNSAFE injected_lanes=%u unsafe_lanes=%u act_neurons=%llu "
                    "gated_bytes=%llu reduction_pct=%.2f\n",
                    inject, tot.unsafe_lanes, (unsigned long long)tot.act_neurons,
                    (unsigned long long)gb, 100.0 * (1.0 - double(gb) / double(db)));
    }
}

static void part_d_shared() {
    std::printf("\n=== PART D: shared-expert route (C = T) and union collapse ===\n");
    static constexpr uint32_t kSN = 5632u, kSK = 2432u, kSplits = 16u;
    std::printf("UNION T s rho analytic_active_pct empirical_active_pct\n");
    for (uint32_t T : {1u, 2u, 4u}) {
        for (double s : {0.5, 0.75, 0.85}) {
            for (double rho : {0.0, 0.5, 0.7, 0.85}) {
                if (T == 1u && rho != 0.0) continue;
                const double a = 1.0 - rho * s - (1.0 - rho) * std::pow(s, double(T));
                std::vector<float> x(size_t(kSK) * T, 0.0f);
                uint32_t seed = 187u;
                auto draw = [&]() { return double(mix_u32(++seed)) * 0x1p-32; };
                for (uint32_t k = 0u; k < kSK; ++k) {
                    const bool shared = draw() < rho;
                    const bool live = draw() >= s;
                    for (uint32_t t = 0u; t < T; ++t)
                        if (shared ? live : draw() >= s) {
                            const float v = float(0.01 + draw());
                            x[size_t(t) * kSK + k] = v * v;
                        }
                }
                uint32_t act = 0u;
                for (uint32_t k = 0u; k < kSK; ++k) {
                    bool any = false;
                    for (uint32_t t = 0u; t < T; ++t)
                        if (f32_to_bits(x[size_t(t) * kSK + k]) != 0u) any = true;
                    if (any) ++act;
                }
                std::printf("UNION %u %.2f %.2f %.2f %.2f\n", T, s, rho, 100.0 * a,
                            100.0 * double(act) / double(kSK));
            }
        }
    }
    {
        const uint32_t T = 1u;
        std::vector<float> x(size_t(kSK) * T, 0.0f);
        uint32_t seed = 187u;
        auto draw = [&]() { return double(mix_u32(++seed)) * 0x1p-32; };
        for (uint32_t k = 0u; k < kSK; ++k) {
            const bool shared = draw() < 0.85;
            const bool live = draw() >= 0.85;
            for (uint32_t t = 0u; t < T; ++t)
                if (shared ? live : draw() >= 0.85) {
                    const float v = float(0.01 + draw());
                    x[size_t(t) * kSK + k] = v * v;
                }
        }
        for (int mode = 0; mode < 3; ++mode) {
            uint64_t replays = 0ull, partials = 0ull;
            for (uint32_t sidx = 0u; sidx < kSplits; ++sidx) {
                const uint32_t k0 = sidx * kSK / kSplits, k1 = (sidx + 1u) * kSK / kSplits;
                for (uint32_t n = 0u; n < 64u; ++n) {
                    float gacc = 0.0f;
                    for (uint32_t k = k0; k < k1; ++k) {
                        const uint32_t xb = f32_to_bits(x[size_t(0) * kSK + k]);
                        if (xb == 0u) continue;
                        uint16_t w = bench_weight_shared(k, n, kSN);
                        if (mode == 1) w = 0x8000u;               // all -0.0 weights
                        const float xv = (mode == 2 && k == k0) ? bits_to_f32(0x7FC00000u)
                                                                : x[size_t(0) * kSK + k];
                        gacc = std::fmaf(bits_to_f32(uint32_t(w) << 16), xv, gacc);
                    }
                    const uint32_t b = f32_to_bits(gacc);
                    const bool need = (b == 0x80000000u) ||
                                      (((b & 0x7F800000u) == 0x7F800000u) &&
                                       ((b & 0x007FFFFFu) != 0u));
                    ++partials;
                    if (need) ++replays;
                }
            }
            const char* tag = (mode == 0) ? "shipped_fixture" :
                              (mode == 1) ? "all_weights_-0.0" : "one_NaN_activation";
            std::printf("REPLAY mode=%d %s sampled_partials=%llu replays=%llu "
                        "replay_fraction=%.4f\n", mode, tag, (unsigned long long)partials,
                        (unsigned long long)replays, double(replays) / double(partials));
        }
    }
}

static void part_e_detector(const std::string& runs_dir) {
    std::printf("\n=== PART E: false-win detector on the sanitized runs ===\n");
    struct Pt { std::string run, geom; double s, dense, gated, build; bool build_in_gated;
                bool paired; double rho; };
    std::vector<Pt> pts;
    struct RunDef { const char* file; const char* kind; };
    const RunDef defs[] = {
        {"relu2_bitmask_w2_bench.txt", "mxfp4"},
        {"relu2_w2_v2_bench.txt", "mxfp4"},
        {"relu2_w2_v3_bench.txt", "mxfp4"},
        {"relu2_w2_v4_bench.txt", "mxfp4"},
        {"bf16_relu2_w2_v2_bench.txt", "bf16v2"},
        {"bf16_relu2_w2_bench.txt", "bf16v1"},
        {"w1_relu2_fused_v3_bench.txt", "w1fused"},
    };
    for (const RunDef& d : defs) {
        const std::string p = runs_dir + "/" + d.file;
        const char* prefs[2]; int np = 0;
        if (std::strcmp(d.kind, "bf16v1") == 0) { prefs[0] = "K="; np = 1; }
        else { prefs[0] = "RESULT "; prefs[1] = "POINT "; np = 2; }
        const std::vector<KV> rows = parse_runs(p, prefs, np);
        for (const KV& e : rows) {
            Pt q; q.run = d.file; q.paired = true; q.rho = -1.0; q.build = 0.0;
            q.build_in_gated = false;
            char buf[64];
            if (std::strcmp(d.kind, "mxfp4") == 0) {
                std::snprintf(buf, sizeof(buf), "N1536K2400M%uU%u", unsigned(num(e, "M")),
                              unsigned(num(e, "U")));
                q.geom = buf; q.s = num(e, "s");
                q.dense = num(e, "dense_ms"); q.gated = num(e, "gated_ms");
                q.build = num(e, "build_ms");
            } else if (std::strcmp(d.kind, "bf16v2") == 0) {
                std::snprintf(buf, sizeof(buf), "N5632K%uT%u", unsigned(num(e, "K")),
                              unsigned(num(e, "T")));
                q.geom = buf; q.s = num(e, "s"); q.rho = num(e, "rho");
                q.dense = num(e, "dense_ms"); q.gated = num(e, "gated_ms");
                q.build = num(e, "build_ms"); q.build_in_gated = true;
            } else if (std::strcmp(d.kind, "bf16v1") == 0) {
                std::snprintf(buf, sizeof(buf), "N5632K%uT%u", unsigned(num(e, "K")),
                              unsigned(num(e, "T")));
                q.geom = buf; q.s = num(e, "s"); q.rho = num(e, "rho");
                q.dense = num(e, "dense"); q.gated = num(e, "sparse");
                q.paired = false;
            } else {
                std::snprintf(buf, sizeof(buf), "W1N2400K1536M%uU%u", unsigned(num(e, "M")),
                              unsigned(num(e, "U")));
                q.geom = buf; q.s = num(e, "s");
                q.dense = num(e, "unfused_ms"); q.gated = num(e, "fused_ms");
                q.build = num(e, "build_ms");
            }
            if (q.dense < 0.0 || q.gated < 0.0) continue;
            pts.push_back(q);
        }
    }
    std::map<std::string, double> best;
    for (const Pt& q : pts)
        if (best.find(q.geom) == best.end() || q.dense < best[q.geom]) best[q.geom] = q.dense;
    uint32_t win = 0, loss = 0, falsewin = 0, noreal = 0, unpaired = 0;
    std::printf("DETECT run geom s rho dense_ms gated_ms build_ms charged_ms best_dense_ms "
                "own_speedup charged_vs_best verdict\n");
    for (const Pt& q : pts) {
        const double charged = q.gated + (q.build_in_gated ? 0.0 : q.build);
        const double own = q.dense / q.gated;
        const double bd = best[q.geom];
        const double ratio = bd / charged;
        const bool realistic = (q.s >= 0.40 && q.s <= 0.60);
        const char* v;
        if (!q.paired) { v = "NOT-COMPARABLE(unpaired)"; ++unpaired; }
        else if (own > 1.0 && ratio <= 1.0) { v = "FALSE-WIN(control weaker)"; ++falsewin; }
        else if (ratio <= 1.0) { v = "LOSS"; ++loss; }
        else if (!realistic) { v = "WIN-UNREALISTIC-S"; ++noreal; }
        else { v = "WIN"; ++win; }
        char rhobuf[8];
        if (q.rho < 0.0) std::snprintf(rhobuf, sizeof(rhobuf), "-");
        else std::snprintf(rhobuf, sizeof(rhobuf), "%.2f", q.rho);
        std::printf("DETECT %-30s %-22s %.2f %s %.4f %.4f %.5f %.4f %.4f %.3f %.3f %s\n",
                    q.run.c_str(), q.geom.c_str(), q.s, rhobuf, q.dense, q.gated, q.build,
                    charged, bd, own, ratio, v);
    }
    std::printf("DETECT_SUMMARY points=%zu WIN=%u WIN_UNREALISTIC_S=%u FALSE_WIN=%u LOSS=%u "
                "NOT_COMPARABLE=%u\n", pts.size(), win, noreal, falsewin, loss, unpaired);
}

static void part_f_cost_model(const std::string& runs_dir) {
    std::printf("\n=== PART F: calibrated shared-expert cost model and break-even ===\n");
    const char* prefs[1] = {"POINT "};
    const std::vector<KV> rows =
        parse_runs(runs_dir + "/bf16_relu2_w2_v2_bench.txt", prefs, 1);
    struct G { double K = 0, T = 0; std::vector<double> a, gp, dp, bu, dr, gr; };
    std::map<std::string, G> geo;
    for (const KV& e : rows) {
        const double K = num(e, "K"), T = num(e, "T"), act = num(e, "active");
        if (K <= 0.0 || act < 0.0) continue;
        char key[32];
        std::snprintf(key, sizeof(key), "K%uT%u", unsigned(K), unsigned(T));
        G& g = geo[key];
        g.K = K; g.T = T;
        g.a.push_back(act / K);
        g.gp.push_back(num(e, "gated_proj_ms"));
        g.dp.push_back(num(e, "dense_proj_ms"));
        g.bu.push_back(num(e, "build_ms"));
        g.dr.push_back(num(e, "dense_reduce_ms"));
        g.gr.push_back(num(e, "gated_reduce_ms"));
    }
    struct Fit { double f = 0, m = 0, dp = 0, bu = 0, dr = 0, gr = 0, K = 0, T = 0;
                 bool ok = false; };
    std::map<std::string, Fit> fits;
    for (auto& kv : geo) {
        const G& g = kv.second;
        const size_t n = g.a.size();
        double sa = 0, sg = 0, saa = 0, sag = 0;
        for (size_t i = 0; i < n; ++i) { sa += g.a[i]; sg += g.gp[i]; saa += g.a[i] * g.a[i]; sag += g.a[i] * g.gp[i]; }
        const double den = double(n) * saa - sa * sa;
        Fit f; f.K = g.K; f.T = g.T;
        if (den > 0.0) {
            f.m = (double(n) * sag - sa * sg) / den;
            f.f = (sg - f.m * sa) / double(n);
        }
        double d = 0, b = 0, dr = 0, gr = 0;
        for (size_t i = 0; i < n; ++i) { d += g.dp[i]; b += g.bu[i]; dr += g.dr[i]; gr += g.gr[i]; }
        f.dp = d / double(n); f.bu = b / double(n); f.dr = dr / double(n); f.gr = gr / double(n);
        f.ok = (den > 0.0);
        fits[kv.first] = f;
        const double be = (f.m > 0.0) ? (f.dp - f.bu - f.f) / f.m : -1.0;
        std::printf("FIT %s points=%zu gated_proj=%.6f+%.6f*active_frac dense_proj=%.6f "
                    "build=%.6f reduce=%.6f/%.6f breakeven_active_frac=%.4f\n",
                    kv.first.c_str(), n, f.f, f.m, f.dp, f.bu, f.dr, f.gr, be);
    }
    // Evaluate the shared expert at the realistic relu2 zero fraction.
    std::printf("SHARED_EVAL s T rho active_frac pred_dense_ms pred_gated_ms pred_speedup "
                "verdict (fit used)\n");
    for (double s : {0.5, 0.75}) {
        for (uint32_t T : {1u, 2u, 4u}) {
            for (double rho : {0.0, 0.5, 0.85}) {
                if (T == 1u && rho != 0.0) continue;
                const double a = 1.0 - rho * s - (1.0 - rho) * std::pow(s, double(T));
                char key[32];
                std::snprintf(key, sizeof(key), "K2432T%u", T);
                auto it = fits.find(key);
                const char* used = key;
                if (it == fits.end()) { it = fits.find("K2432T1"); used = "K2432T1(extrapolated)"; }
                if (it == fits.end() || !it->second.ok) continue;
                const Fit& f = it->second;
                const double pred_dense = f.dp + f.dr;
                const double pred_gated = f.bu + f.f + f.m * a + f.gr;
                const double sp = pred_dense / pred_gated;
                std::printf("SHARED_EVAL %.2f %u %.2f %.4f %.6f %.6f %.3f %s (%s)\n", s, T,
                            rho, a, pred_dense, pred_gated, sp,
                            sp > 1.0 ? "WIN" : "LOSS", used);
            }
        }
    }
}

static void part_g_budget() {
    std::printf("\n=== PART G: per-rank W2 byte budget and conditional whole-step gain ===\n");
    // Layer census from params.json hybrid_layer_pattern (92 characters):
    // 36 'E' (MoE with shared expert), 4 '-' (dense FFN), 40 'M' and 12 '*'
    // (no FFN W2). Matches "4 dense layers and 36 shared-expert layers" in the
    // bf16 W2 v2 spec header.
    const uint32_t moe_layers = 36u, dense_layers = 4u;
    const uint64_t routed_w2 = uint64_t(kTopK) * (uint64_t(kN) * kK / 2u + uint64_t(kN) * (kK / 32u));
    const uint64_t shared_w2 = uint64_t(5632u) * 2432u * 2ull;
    const uint64_t dense_w2 = uint64_t(5632u) * 7552u * 2ull;
    const uint64_t total = uint64_t(moe_layers) * (routed_w2 + shared_w2) +
                           uint64_t(dense_layers) * dense_w2;
    std::printf("BUDGET routed_w2_per_moe_layer=%llu shared_w2_per_moe_layer=%llu "
                "dense_w2_per_dense_layer=%llu total_w2_per_rank_per_token=%llu\n",
                (unsigned long long)routed_w2, (unsigned long long)shared_w2,
                (unsigned long long)dense_w2, (unsigned long long)total);
    std::printf("BUDGET w2_share_of_ffn_weight_bytes=0.5000 (W1 and W2 have equal size)\n");
    std::printf("CONDITIONAL f W2_speedup whole_step_gain (1/(1-f+f/s))\n");
    for (double f : {0.20, 0.35, 0.50}) {
        for (double s : {1.031, 1.309, 2.000}) {
            const double g = 1.0 / (1.0 - f + f / s);
            std::printf("CONDITIONAL %.2f %.3f %.4f\n", f, s, g);
        }
    }
}

int main(int argc, char** argv) {
    std::string runs = "runs";
    if (argc > 1) runs = argv[1];
    std::printf("ME11 probe: independent W2-skip comparator (host CPU, no hardware)\n");
    std::printf("geometry: routed N=%u K=%u G=%u top_k=%u arena=%u; "
                "shared N=5632 K=2432 splits=16\n", kN, kK, kG, kTopK, kArena);
    part_a_byte_model();
    part_b_arithmetic();
    part_c_unsafe();
    part_d_shared();
    part_e_detector(runs);
    part_f_cost_model(runs);
    part_g_budget();
    std::printf("\nME11_DONE\n");
    return 0;
}
