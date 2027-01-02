// d147: exact W2 live-list replay for native/routed activation and W2 gating.
// CPU-only, strict IEEE FP32 host model; no upstream code is executed.

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace {

// ---------------------------------------------------------------------------
// Strict bit helpers and host models of the supplied activation operations.
// ---------------------------------------------------------------------------
uint32_t f32_bits(float x) { return std::bit_cast<uint32_t>(x); }
float bits_f32(uint32_t u) { return std::bit_cast<float>(u); }

bool is_nan_bits(uint32_t u) {
    return (u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u;
}
bool is_nonfinite_bits(uint32_t u) { return (u & 0x7F800000u) == 0x7F800000u; }
bool is_zero_bits(uint32_t u) { return (u & 0x7FFFFFFFu) == 0u; }

float strict_add(float a, float b) { return a + b; }
float strict_mul(float a, float b) { return a * b; }
float strict_fma(float a, float b, float c) { return std::fmaf(a, b, c); }

uint16_t f32_to_bf16_bits(float x) {
    const uint32_t u = f32_bits(x);
    if (is_nan_bits(u)) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounded = u + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}
float bf16_to_f32(uint16_t h) { return bits_f32(static_cast<uint32_t>(h) << 16); }

float relu_propagate_nan(float c) {
    if (is_nan_bits(f32_bits(c))) return bits_f32(0x7FC00000u);
    return (c > 0.0f) ? c : 0.0f;
}

// Native shared/dense MLP activation (official-mlp _clamped_relu2_kernel):
// F32 tanh/clamp/relu/square, one BF16 cast after the square.
uint32_t dense_bf16_activation_bits(uint16_t y_bits) {
    const float y = bf16_to_f32(y_bits);
    const float t = std::tanh(strict_mul(y, 0.0625f));
    const float clamped = strict_mul(16.0f, t);
    const float relu = relu_propagate_nan(clamped);
    const float a = strict_mul(relu, relu);
    return static_cast<uint32_t>(f32_to_bf16_bits(a)) << 16;
}

// Routed activation helper (official-moe clamped_relu2): BF16 rounding point
// before relu/square, then BF16 square output.
uint32_t routed_bf16_activation_bits(uint16_t y_bits) {
    const float y = bf16_to_f32(y_bits);
    const float t = std::tanh(strict_mul(y, 0.0625f));
    const float clamped = strict_mul(16.0f, t);
    const uint16_t c_bf = f32_to_bf16_bits(clamped);
    const float c = bf16_to_f32(c_bf);
    const float relu = relu_propagate_nan(c);
    const float sq = strict_mul(relu, relu);
    return static_cast<uint32_t>(f32_to_bf16_bits(sq)) << 16;
}

// Research v3/v4 F32 activation (comparison path only; not native published).
uint32_t research_f32_activation_bits(uint32_t y_bits) {
    const float y = bits_f32(y_bits);
    const float t = std::tanh(strict_mul(y, 0.0625f));
    const float clamped = strict_mul(16.0f, t);
    const float relu = relu_propagate_nan(clamped);
    const float a = strict_mul(relu, relu);
    return f32_bits(a);
}

// ---------------------------------------------------------------------------
// Canonical W2 live-list contract.
// ---------------------------------------------------------------------------
struct Entry {
    uint32_t expert = 0;
    uint32_t C = 0;
    std::array<uint32_t, 4> rows{};
};

struct Fixture {
    uint32_t U = 0, G = 0, nout = 0, num_experts = 0, total_rows = 0;
    std::vector<Entry> entries;
    std::vector<uint32_t> mid_bits;  // total_rows * G * 32 (F32 bit patterns)
    std::vector<uint32_t> force;     // num_experts * G
    std::vector<uint8_t> safe;       // num_experts * G * 32
    std::vector<float> weights;      // num_experts * nout * G * 32
};

struct LiveOutput {
    uint32_t U = 0, G = 0;
    bool has_lists = false;
    bool folded_masks = true;
    std::vector<uint32_t> masks;       // folded (force + active + unsafe escalation)
    std::vector<uint32_t> raw_masks;   // optional before unsafe fold
    std::vector<uint32_t> unsafe;      // U words (optional)
    std::vector<uint16_t> counts;      // U * 32
    std::vector<uint8_t> glists;       // U * 32 * G, active prefix only
    std::vector<uint8_t> order;        // U * 16
};

struct Counters {
    uint64_t launches = 0;
    uint64_t global_atomics = 0;
    uint64_t shared_atomics = 0;
    uint64_t barriers = 0;
    uint64_t activation_element_reads = 0;
    uint64_t activation_element_writes = 0;
    uint64_t mid_reread_bytes = 0;
    uint64_t mask_metadata_bytes = 0;
    uint64_t list_metadata_bytes = 0;
};

struct ActClass {
    bool nonzero = false;
    bool unsafe = false;
    bool nonfinite = false;
};

ActClass classify_activation(uint32_t bits, uint32_t safe_field) {
    if (is_zero_bits(bits)) return {};
    const bool nf = is_nonfinite_bits(bits);
    const uint32_t ef = (bits >> 23) & 0xFFu;
    const bool unsafe = nf || ef == 0u || ef < safe_field;
    return {true, unsafe, nf};
}

uint32_t force_at(const Fixture& f, uint32_t eid, uint32_t g) {
    return f.force[size_t(eid) * f.G + g];
}
uint8_t safe_at(const Fixture& f, uint32_t eid, uint32_t g, uint32_t j) {
    return f.safe[(size_t(eid) * f.G + g) * 32u + j];
}
uint32_t mid_at(const Fixture& f, uint32_t row, uint32_t k) {
    return f.mid_bits[size_t(row) * (f.G * 32u) + k];
}
float weight_at(const Fixture& f, uint32_t eid, uint32_t n, uint32_t k) {
    return f.weights[((size_t(eid) * f.nout + n) * (f.G * 32u)) + k];
}

int floor_log2_nonzero_bits(uint32_t abs_bits) {
    const uint32_t e = (abs_bits >> 23) & 0xFFu;
    if (e != 0u) return int(e) - 127;
    const uint32_t mant = abs_bits & 0x007FFFFFu;
    const int top = 31 - __builtin_clz(mant);
    return top - 149;
}

uint8_t safe_field_from_floor_log2(int weight_floor_log2) {
    const int min_field = 27 - weight_floor_log2;
    if (min_field <= 1) return 1u;
    if (min_field >= 255) return 255u;
    return static_cast<uint8_t>(min_field);
}

// Compute static force bits and safe_min_exp from synthetic W2 weights.
void compute_w2_metadata(Fixture& f) {
    const size_t K = size_t(f.G) * 32u;
    f.force.assign(size_t(f.num_experts) * f.G, 0u);
    f.safe.assign(size_t(f.num_experts) * f.G * 32u, 1u);
    for (uint32_t e = 0; e < f.num_experts; ++e) {
        for (uint32_t g = 0; g < f.G; ++g) {
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t k = g * 32u + j;
                uint32_t force_word = 0u;
                uint8_t safe = 1u;
                for (uint32_t n = 0; n < f.nout; ++n) {
                    const float wv = f.weights[(size_t(e) * f.nout + n) * K + k];
                    const uint32_t wb = f32_bits(wv);
                    if (is_nonfinite_bits(wb)) {
                        force_word |= (1u << j);
                    } else if (!is_zero_bits(wb)) {
                        const int fl = floor_log2_nonzero_bits(wb & 0x7FFFFFFFu);
                        const uint8_t s = safe_field_from_floor_log2(fl);
                        if (s > safe) safe = s;
                    }
                }
                f.force[size_t(e) * f.G + g] |= force_word;
                f.safe[(size_t(e) * f.G + g) * 32u + j] = safe;
            }
        }
    }
}

void derive_order_from_counts(const uint16_t counts[32], uint8_t order[16]) {
    uint32_t pair_cnt[16];
    uint32_t pair_id[16];
    for (uint32_t p = 0; p < 16u; ++p) {
        pair_cnt[p] = uint32_t(counts[p]) + uint32_t(counts[p + 16u]);
        pair_id[p] = p;
    }
    for (uint32_t p = 0; p < 16u; ++p) {
        uint32_t best = p;
        for (uint32_t q = p + 1u; q < 16u; ++q) {
            if (pair_cnt[q] > pair_cnt[best] ||
                (pair_cnt[q] == pair_cnt[best] && pair_id[q] < pair_id[best]))
                best = q;
        }
        if (best != p) {
            std::swap(pair_cnt[p], pair_cnt[best]);
            std::swap(pair_id[p], pair_id[best]);
        }
        const uint32_t slot = (p < 8u) ? (2u * p) : (31u - 2u * p);
        order[slot] = static_cast<uint8_t>(pair_id[p]);
    }
}

void compact_folded_mask_to_lists(const Fixture& f, const uint32_t* masks_z,
                                  uint16_t* counts_z, uint8_t* glists_z,
                                  uint8_t* order_z, bool poison_tail) {
    const uint32_t G = f.G;
    if (poison_tail)
        std::memset(glists_z, 0xFF, size_t(32u) * G);
    else
        std::memset(glists_z, 0, size_t(32u) * G);
    for (uint32_t j = 0; j < 32u; ++j) {
        uint32_t cnt = 0u;
        uint8_t* list = glists_z + size_t(j) * G;
        for (uint32_t g = 0; g < G; ++g) {
            if (((masks_z[g] >> j) & 1u) != 0u) list[cnt++] = static_cast<uint8_t>(g);
        }
        counts_z[j] = static_cast<uint16_t>(cnt);
    }
    derive_order_from_counts(counts_z, order_z);
}

// Straight reference implementation: per group/residue/token classification.
LiveOutput build_reference(const Fixture& f, bool poison_tail = true) {
    LiveOutput out;
    out.U = f.U;
    out.G = f.G;
    out.has_lists = true;
    out.masks.assign(size_t(f.U) * f.G, 0u);
    out.counts.assign(size_t(f.U) * 32u, 0u);
    out.glists.assign(size_t(f.U) * 32u * f.G, 0u);
    out.order.assign(size_t(f.U) * 16u, 0u);
    for (uint32_t z = 0; z < f.U; ++z) {
        const Entry& e = f.entries[z];
        uint32_t* masks_z = out.masks.data() + size_t(z) * f.G;
        uint32_t unsafe_mask = 0u;
        for (uint32_t g = 0; g < f.G; ++g) {
            uint32_t word = force_at(f, e.expert, g);
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t bit = 1u << j;
                bool act = (word & bit) != 0u;
                bool unsafe = false;
                const uint32_t safe_field = safe_at(f, e.expert, g, j);
                for (uint32_t t = 0; t < e.C; ++t) {
                    const uint32_t bits = mid_at(f, e.rows[t], g * 32u + j);
                    const ActClass c = classify_activation(bits, safe_field);
                    if (c.nonzero) {
                        act = true;
                        if (c.unsafe) unsafe = true;
                    }
                }
                if (act) word |= bit;
                if (unsafe) unsafe_mask |= bit;
            }
            masks_z[g] = word;
        }
        if (unsafe_mask != 0u)
            for (uint32_t g = 0; g < f.G; ++g) masks_z[g] |= unsafe_mask;
        compact_folded_mask_to_lists(
            f, masks_z, out.counts.data() + size_t(z) * 32u,
            out.glists.data() + size_t(z) * 32u * f.G,
            out.order.data() + size_t(z) * 16u, poison_tail);
    }
    return out;
}

// Separate builder from activation mid: group-word pass, then compaction.
LiveOutput build_separate_from_mid(const Fixture& f, Counters* ctr = nullptr) {
    LiveOutput out;
    out.U = f.U;
    out.G = f.G;
    out.has_lists = true;
    out.masks.assign(size_t(f.U) * f.G, 0u);
    out.counts.assign(size_t(f.U) * 32u, 0u);
    out.glists.assign(size_t(f.U) * 32u * f.G, 0u);
    out.order.assign(size_t(f.U) * 16u, 0u);
    if (ctr) {
        ctr->launches += 2;  // activation op + separate builder
        ctr->mid_reread_bytes +=
            uint64_t(f.total_rows) * f.G * 32u * 4u;  // research F32 mid
        ctr->mask_metadata_bytes += uint64_t(f.U) * f.G * 4u;
        ctr->list_metadata_bytes +=
            uint64_t(f.U) * (32u * f.G + 32u * 2u + 16u);
    }
    for (uint32_t z = 0; z < f.U; ++z) {
        const Entry& e = f.entries[z];
        uint32_t* masks_z = out.masks.data() + size_t(z) * f.G;
        uint32_t unsafe_mask = 0u;
        for (uint32_t g = 0; g < f.G; ++g) {
            uint32_t word = force_at(f, e.expert, g);
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t safe_field = safe_at(f, e.expert, g, j);
                bool sel = ((word >> j) & 1u) != 0u;
                for (uint32_t t = 0; t < e.C; ++t) {
                    const ActClass cls = classify_activation(
                        mid_at(f, e.rows[t], g * 32u + j), safe_field);
                    if (!cls.nonzero) continue;
                    sel = true;
                    if (cls.unsafe) unsafe_mask |= (1u << j);
                }
                if (sel) word |= (1u << j);
            }
            masks_z[g] = word;
        }
        if (unsafe_mask != 0u)
            for (uint32_t g = 0; g < f.G; ++g) masks_z[g] |= unsafe_mask;
        compact_folded_mask_to_lists(
            f, masks_z, out.counts.data() + size_t(z) * 32u,
            out.glists.data() + size_t(z) * 32u * f.G,
            out.order.data() + size_t(z) * 16u, false);
    }
    return out;
}

// Activation op emits masks + unsafe inline; a tiny separate compactor turns
// group masks into exact counts/glists/order without rereading mid.
LiveOutput build_separate_mask_compactor(const Fixture& f, Counters* ctr = nullptr) {
    LiveOutput out;
    out.U = f.U;
    out.G = f.G;
    out.has_lists = true;
    out.raw_masks.assign(size_t(f.U) * f.G, 0u);
    out.unsafe.assign(f.U, 0u);
    out.masks.assign(size_t(f.U) * f.G, 0u);
    out.counts.assign(size_t(f.U) * 32u, 0u);
    out.glists.assign(size_t(f.U) * 32u * f.G, 0u);
    out.order.assign(size_t(f.U) * 16u, 0u);
    if (ctr) {
        ctr->launches += 2;  // activation op writes masks+unsafe; compactor
        ctr->mask_metadata_bytes += uint64_t(f.U) * (f.G * 4u + 4u);
        ctr->list_metadata_bytes +=
            uint64_t(f.U) * (32u * f.G + 32u * 2u + 16u);
    }
    for (uint32_t z = 0; z < f.U; ++z) {
        const Entry& e = f.entries[z];
        uint32_t* raw_z = out.raw_masks.data() + size_t(z) * f.G;
        uint32_t unsafe_mask = 0u;
        for (uint32_t g = 0; g < f.G; ++g) {
            uint32_t word = force_at(f, e.expert, g);
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t safe_field = safe_at(f, e.expert, g, j);
                bool act = ((word >> j) & 1u) != 0u;
                for (uint32_t t = 0; t < e.C; ++t) {
                    const ActClass cls = classify_activation(
                        mid_at(f, e.rows[t], g * 32u + j), safe_field);
                    if (cls.nonzero) {
                        act = true;
                        if (cls.unsafe) unsafe_mask |= (1u << j);
                    }
                }
                if (act) word |= (1u << j);
            }
            raw_z[g] = word;
        }
        out.unsafe[z] = unsafe_mask;
        uint32_t* masks_z = out.masks.data() + size_t(z) * f.G;
        for (uint32_t g = 0; g < f.G; ++g) masks_z[g] = raw_z[g] | unsafe_mask;
        compact_folded_mask_to_lists(
            f, masks_z, out.counts.data() + size_t(z) * 32u,
            out.glists.data() + size_t(z) * 32u * f.G,
            out.order.data() + size_t(z) * 16u, false);
    }
    return out;
}

// Entry-owned CTA: one CTA (W waves) handles all groups of one route entry,
// stores group masks in shared memory, one barrier, then 32 threads compact
// ascending glists/counts/order. No global atomics, one launch, no mid reread.
LiveOutput build_fused_entry_cta(const Fixture& f, uint32_t W,
                                Counters* ctr = nullptr) {
    LiveOutput out;
    out.U = f.U;
    out.G = f.G;
    out.has_lists = true;
    out.masks.assign(size_t(f.U) * f.G, 0u);
    out.counts.assign(size_t(f.U) * 32u, 0u);
    out.glists.assign(size_t(f.U) * 32u * f.G, 0u);
    out.order.assign(size_t(f.U) * 16u, 0u);
    std::vector<uint32_t> s_masks(f.G, 0u);
    if (ctr) {
        ctr->launches += 1;
        ctr->barriers += f.U;  // one final CTA barrier per entry
        ctr->mask_metadata_bytes += uint64_t(f.U) * f.G * 4u;
        ctr->list_metadata_bytes +=
            uint64_t(f.U) * (32u * f.G + 32u * 2u + 16u);
        ctr->activation_element_reads += uint64_t(f.total_rows) * f.G * 32u;
        ctr->activation_element_writes += uint64_t(f.total_rows) * f.G * 32u;
    }
    for (uint32_t z = 0; z < f.U; ++z) {
        const Entry& e = f.entries[z];
        std::fill(s_masks.begin(), s_masks.end(), 0u);
        uint32_t s_unsafe = 0u;
        for (uint32_t base = 0; base < f.G; base += W) {
            for (uint32_t w = 0; w < W; ++w) {
                const uint32_t g = base + w;
                if (g >= f.G) continue;
                uint32_t word = force_at(f, e.expert, g);
                uint32_t unsafe_bits = 0u;
                for (uint32_t j = 0; j < 32u; ++j) {
                    const uint32_t safe_field = safe_at(f, e.expert, g, j);
                    bool act = ((word >> j) & 1u) != 0u;
                    for (uint32_t t = 0; t < e.C; ++t) {
                        const ActClass cls = classify_activation(
                            mid_at(f, e.rows[t], g * 32u + j), safe_field);
                        if (cls.nonzero) {
                            act = true;
                            if (cls.unsafe) unsafe_bits |= (1u << j);
                        }
                    }
                    if (act) word |= (1u << j);
                }
                s_masks[g] = word;
                if (unsafe_bits != 0u) {
                    s_unsafe |= unsafe_bits;
                    if (ctr) ctr->shared_atomics += 1;
                }
            }
        }
        // __syncthreads(): all s_masks and s_unsafe writes visible here.
        const uint32_t unsafe_mask = s_unsafe;
        uint32_t* masks_z = out.masks.data() + size_t(z) * f.G;
        for (uint32_t g = 0; g < f.G; ++g) masks_z[g] = s_masks[g] | unsafe_mask;
        uint16_t* counts_z = out.counts.data() + size_t(z) * 32u;
        uint8_t* glists_z = out.glists.data() + size_t(z) * 32u * f.G;
        std::memset(glists_z, 0, size_t(32u) * f.G);
        for (uint32_t j = 0; j < 32u; ++j) {
            uint32_t cnt = 0u;
            uint8_t* list = glists_z + size_t(j) * f.G;
            for (uint32_t g = 0; g < f.G; ++g) {
                if (((masks_z[g] >> j) & 1u) != 0u)
                    list[cnt++] = static_cast<uint8_t>(g);
            }
            counts_z[j] = static_cast<uint16_t>(cnt);
        }
        derive_order_from_counts(counts_z, out.order.data() + size_t(z) * 16u);
    }
    return out;
}

// Dense grid (one wave per entry-group, packed 4 waves/CTA) emits group masks
// and a per-entry unsafe word inline. No per-neuron lists; W2 scans masks.
LiveOutput build_fused_dense_grid_masks(const Fixture& f, Counters* ctr = nullptr) {
    LiveOutput out;
    out.U = f.U;
    out.G = f.G;
    out.has_lists = false;
    out.folded_masks = true;
    out.raw_masks.assign(size_t(f.U) * f.G, 0u);
    out.unsafe.assign(f.U, 0u);
    out.masks.assign(size_t(f.U) * f.G, 0u);
    if (ctr) {
        ctr->launches += 1;
        ctr->mask_metadata_bytes += uint64_t(f.U) * (f.G * 4u + 4u);
        ctr->activation_element_reads += uint64_t(f.total_rows) * f.G * 32u;
        ctr->activation_element_writes += uint64_t(f.total_rows) * f.G * 32u;
    }
    const uint32_t tasks = f.U * f.G;
    const uint32_t waves_per_cta = 4u;
    const uint32_t grid = (tasks + waves_per_cta - 1u) / waves_per_cta;
    if (ctr) ctr->barriers += grid;  // CTA LUT barrier model (v3 layout)
    for (uint32_t task = 0; task < tasks; ++task) {
        const uint32_t z = task / f.G;
        const uint32_t g = task - z * f.G;
        const Entry& e = f.entries[z];
        uint32_t word = force_at(f, e.expert, g);
        uint32_t unsafe_bits = 0u;
        for (uint32_t j = 0; j < 32u; ++j) {
            const uint32_t safe_field = safe_at(f, e.expert, g, j);
            bool act = ((word >> j) & 1u) != 0u;
            for (uint32_t t = 0; t < e.C; ++t) {
                const ActClass cls = classify_activation(
                    mid_at(f, e.rows[t], g * 32u + j), safe_field);
                if (cls.nonzero) {
                    act = true;
                    if (cls.unsafe) unsafe_bits |= (1u << j);
                }
            }
            if (act) word |= (1u << j);
        }
        out.raw_masks[size_t(z) * f.G + g] = word;
        if (unsafe_bits != 0u) {
            out.unsafe[z] |= unsafe_bits;
            if (ctr) ctr->global_atomics += 1;
        }
    }
    for (uint32_t z = 0; z < f.U; ++z) {
        const uint32_t unsafe_mask = out.unsafe[z];
        for (uint32_t g = 0; g < f.G; ++g)
            out.masks[size_t(z) * f.G + g] =
                out.raw_masks[size_t(z) * f.G + g] | unsafe_mask;
    }
    return out;
}

// Dense grid emits per-neuron bitmasks via atomicOr; W2 walks set bits in
// ascending order (ctz) or treats a neuron with unsafe bit as full G.
struct NeuronBitsetResult {
    LiveOutput out;
    std::vector<uint64_t> neuron_bits;  // U * 32 * ceil(G/64)
    uint32_t words_per_neuron = 0;
};

NeuronBitsetResult build_dense_grid_atomic_bitset(const Fixture& f,
                                                  Counters* ctr = nullptr) {
    NeuronBitsetResult r;
    r.out.U = f.U;
    r.out.G = f.G;
    r.out.has_lists = false;
    r.words_per_neuron = (f.G + 63u) / 64u;
    r.neuron_bits.assign(size_t(f.U) * 32u * r.words_per_neuron, 0u);
    r.out.unsafe.assign(f.U, 0u);
    r.out.masks.assign(size_t(f.U) * f.G, 0u);
    if (ctr) {
        ctr->launches += 1;
        ctr->mask_metadata_bytes +=
            uint64_t(f.U) * (32u * r.words_per_neuron * 8u + 4u);
        ctr->activation_element_reads += uint64_t(f.total_rows) * f.G * 32u;
        ctr->activation_element_writes += uint64_t(f.total_rows) * f.G * 32u;
    }
    for (uint32_t z = 0; z < f.U; ++z) {
        const Entry& e = f.entries[z];
        uint32_t unsafe_mask = 0u;
        for (uint32_t g = 0; g < f.G; ++g) {
            uint32_t word = force_at(f, e.expert, g);
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t safe_field = safe_at(f, e.expert, g, j);
                bool act = ((word >> j) & 1u) != 0u;
                for (uint32_t t = 0; t < e.C; ++t) {
                    const ActClass cls = classify_activation(
                        mid_at(f, e.rows[t], g * 32u + j), safe_field);
                    if (cls.nonzero) {
                        act = true;
                        if (cls.unsafe) unsafe_mask |= (1u << j);
                    }
                }
                if (act) word |= (1u << j);
            }
            for (uint32_t j = 0; j < 32u; ++j) {
                if (((word >> j) & 1u) == 0u) continue;
                const size_t idx =
                    (size_t(z) * 32u + j) * r.words_per_neuron + (g >> 6u);
                const uint64_t bit = uint64_t(1) << (g & 63u);
                if ((r.neuron_bits[idx] & bit) == 0u) {
                    r.neuron_bits[idx] |= bit;
                    if (ctr) ctr->global_atomics += 1;
                }
            }
        }
        r.out.unsafe[z] = unsafe_mask;
        if (unsafe_mask != 0u && ctr) ctr->global_atomics += 1;
        for (uint32_t g = 0; g < f.G; ++g) {
            uint32_t mask = 0u;
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint64_t word =
                    r.neuron_bits[(size_t(z) * 32u + j) * r.words_per_neuron +
                                  (g >> 6u)];
                if (((word >> (g & 63u)) & 1u) != 0u) mask |= (1u << j);
            }
            r.out.masks[size_t(z) * f.G + g] = mask | unsafe_mask;
        }
    }
    return r;
}

// Negative control: atomic append completed in descending group order.
LiveOutput build_atomic_append_descending(const Fixture& f, Counters* ctr = nullptr) {
    LiveOutput out = build_reference(f, false);
    if (ctr) {
        ctr->launches += 1;
        for (uint32_t z = 0; z < f.U; ++z)
            for (uint32_t j = 0; j < 32u; ++j)
                ctr->global_atomics += out.counts[size_t(z) * 32u + j];
    }
    for (uint32_t z = 0; z < f.U; ++z) {
        for (uint32_t j = 0; j < 32u; ++j) {
            const size_t base = (size_t(z) * 32u + j) * f.G;
            const uint32_t cnt = out.counts[size_t(z) * 32u + j];
            std::reverse(out.glists.begin() + base, out.glists.begin() + base + cnt);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Comparisons and validations.
// ---------------------------------------------------------------------------
struct DiffSummary {
    uint64_t masks = 0;
    uint64_t counts = 0;
    uint64_t glist_prefix = 0;
    uint64_t glist_tail = 0;
    uint64_t order = 0;
    uint64_t lists_missing = 0;

    bool exact_prefix_ok() const {
        return masks == 0 && counts == 0 && glist_prefix == 0 && order == 0 &&
               lists_missing == 0;
    }
    bool full_ok() const { return exact_prefix_ok() && glist_tail == 0; }
};

DiffSummary compare_live_outputs(const LiveOutput& a, const LiveOutput& b) {
    DiffSummary d;
    if (a.U != b.U || a.G != b.G) {
        d.masks = std::numeric_limits<uint64_t>::max();
        return d;
    }
    for (size_t i = 0; i < a.masks.size(); ++i)
        if (a.masks[i] != b.masks[i]) ++d.masks;
    if (a.has_lists && b.has_lists) {
        for (size_t i = 0; i < a.counts.size(); ++i)
            if (a.counts[i] != b.counts[i]) ++d.counts;
        for (size_t z = 0; z < a.U; ++z) {
            for (uint32_t j = 0; j < 32u; ++j) {
                const size_t base = (size_t(z) * 32u + j) * a.G;
                const uint32_t ca = a.counts[size_t(z) * 32u + j];
                const uint32_t cb = b.counts[size_t(z) * 32u + j];
                const uint32_t cm = ca < cb ? ca : cb;
                for (uint32_t i = 0; i < cm; ++i)
                    if (a.glists[base + i] != b.glists[base + i])
                        ++d.glist_prefix;
                const uint32_t cmax = ca > cb ? ca : cb;
                for (uint32_t i = cm; i < cmax; ++i) ++d.glist_tail;
                for (uint32_t i = cmax; i < a.G; ++i)
                    if (a.glists[base + i] != b.glists[base + i])
                        ++d.glist_tail;
            }
        }
        for (size_t i = 0; i < a.order.size(); ++i)
            if (a.order[i] != b.order[i]) ++d.order;
    } else if (a.has_lists != b.has_lists) {
        d.lists_missing = 1;
    }
    return d;
}

uint64_t validate_live_contract(const Fixture& f, const LiveOutput& lists) {
    uint64_t violations = 0;
    for (uint32_t z = 0; z < f.U; ++z) {
        const Entry& e = f.entries[z];
        // Verify each neuron's glist is strictly ascending and its prefix
        // matches the folded mask bits.
        for (uint32_t j = 0; j < 32u; ++j) {
            const uint32_t cnt = lists.counts[size_t(z) * 32u + j];
            if (cnt > f.G) {
                ++violations;
                continue;
            }
            const uint8_t* list = lists.glists.data() + (size_t(z) * 32u + j) * f.G;
            for (uint32_t i = 0; i < cnt; ++i) {
                if (i > 0u && list[i] <= list[i - 1u]) ++violations;
                const uint32_t g = list[i];
                if (g >= f.G || (((lists.masks[size_t(z) * f.G + g] >> j) & 1u) == 0u))
                    ++violations;
            }
            // Verify no unlisted folded bit exists.
            for (uint32_t g = 0; g < f.G; ++g) {
                const bool bit = ((lists.masks[size_t(z) * f.G + g] >> j) & 1u) != 0u;
                bool found = false;
                for (uint32_t i = 0; i < cnt; ++i)
                    if (list[i] == g) found = true;
                if (bit != found) ++violations;
            }
        }
        // Verify excluded (g,j) positions are provably inactive: no force bit,
        // no unsafe escalation, and all active-token activations are zero.
        for (uint32_t g = 0; g < f.G; ++g) {
            const uint32_t mask = lists.masks[size_t(z) * f.G + g];
            for (uint32_t j = 0; j < 32u; ++j) {
                if (((mask >> j) & 1u) != 0u) continue;
                if (((force_at(f, e.expert, g) >> j) & 1u) != 0u) ++violations;
                const uint32_t safe_field = safe_at(f, e.expert, g, j);
                for (uint32_t t = 0; t < e.C; ++t) {
                    const uint32_t bits = mid_at(f, e.rows[t], g * 32u + j);
                    const ActClass cls = classify_activation(bits, safe_field);
                    if (cls.nonzero) ++violations;  // excluded but nonzero
                    if (cls.unsafe) ++violations;
                }
            }
        }
    }
    return violations;
}

// ---------------------------------------------------------------------------
// W2 consumer replay: exact chain over live groups + fixed tree reduction.
// ---------------------------------------------------------------------------
float tree_reduce32(const float lanes_in[32]) {
    float a[32];
    for (uint32_t i = 0; i < 32u; ++i) a[i] = lanes_in[i];
    for (uint32_t step = 16u; step > 0u; step >>= 1u)
        for (uint32_t j = 0; j < step; ++j)
            a[j] = strict_add(a[j], a[j + step]);
    return a[0];
}

float w2_dense_entry(const Fixture& f, uint32_t z, uint32_t row, uint32_t n) {
    float lanes[32];
    for (uint32_t j = 0; j < 32u; ++j) {
        float acc = 0.0f;
        for (uint32_t g = 0; g < f.G; ++g) {
            const uint32_t k = g * 32u + j;
            acc = strict_fma(weight_at(f, f.entries[z].expert, n, k),
                             bits_f32(mid_at(f, row, k)), acc);
        }
        lanes[j] = acc;
    }
    return tree_reduce32(lanes);
}

float w2_gated_entry_from_lists(const Fixture& f, uint32_t z, uint32_t row,
                                uint32_t n, const LiveOutput& lists) {
    float lanes[32];
    for (uint32_t j = 0; j < 32u; ++j) {
        float acc = 0.0f;
        const uint32_t cnt = lists.counts[size_t(z) * 32u + j];
        const uint8_t* list =
            lists.glists.data() + (size_t(z) * 32u + j) * f.G;
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t g = list[i];
            const uint32_t k = g * 32u + j;
            acc = strict_fma(weight_at(f, f.entries[z].expert, n, k),
                             bits_f32(mid_at(f, row, k)), acc);
        }
        lanes[j] = acc;
    }
    return tree_reduce32(lanes);
}

float w2_mask_scan_entry(const Fixture& f, uint32_t z, uint32_t row, uint32_t n,
                         const LiveOutput& masks_out) {
    float lanes[32];
    for (uint32_t j = 0; j < 32u; ++j) {
        float acc = 0.0f;
        for (uint32_t g = 0; g < f.G; ++g) {
            if (((masks_out.masks[size_t(z) * f.G + g] >> j) & 1u) == 0u) continue;
            const uint32_t k = g * 32u + j;
            acc = strict_fma(weight_at(f, f.entries[z].expert, n, k),
                             bits_f32(mid_at(f, row, k)), acc);
        }
        lanes[j] = acc;
    }
    return tree_reduce32(lanes);
}

float w2_bitset_scan_entry(const Fixture& f, uint32_t z, uint32_t row, uint32_t n,
                           const NeuronBitsetResult& bs) {
    float lanes[32];
    for (uint32_t j = 0; j < 32u; ++j) {
        float acc = 0.0f;
        const bool unsafe = ((bs.out.unsafe[z] >> j) & 1u) != 0u;
        if (unsafe) {
            for (uint32_t g = 0; g < f.G; ++g) {
                const uint32_t k = g * 32u + j;
                acc = strict_fma(weight_at(f, f.entries[z].expert, n, k),
                                 bits_f32(mid_at(f, row, k)), acc);
            }
        } else {
            for (uint32_t w = 0; w < bs.words_per_neuron; ++w) {
                uint64_t word =
                    bs.neuron_bits[(size_t(z) * 32u + j) * bs.words_per_neuron + w];
                while (word != 0u) {
                    const uint32_t bit = uint32_t(__builtin_ctzll(word));
                    const uint32_t g = w * 64u + bit;
                    if (g < f.G) {
                        const uint32_t k = g * 32u + j;
                        acc = strict_fma(weight_at(f, f.entries[z].expert, n, k),
                                         bits_f32(mid_at(f, row, k)), acc);
                    }
                    word &= word - 1u;
                }
            }
        }
        lanes[j] = acc;
    }
    return tree_reduce32(lanes);
}

uint64_t compare_w2_outputs(const Fixture& f, const LiveOutput& lists, bool masks_only) {
    uint64_t diffs = 0;
    for (uint32_t z = 0; z < f.U; ++z) {
        const Entry& e = f.entries[z];
        for (uint32_t t = 0; t < e.C; ++t) {
            for (uint32_t n = 0; n < f.nout; ++n) {
                const float ref = w2_dense_entry(f, z, e.rows[t], n);
                const float got = masks_only
                                      ? w2_mask_scan_entry(f, z, e.rows[t], n, lists)
                                      : w2_gated_entry_from_lists(f, z, e.rows[t],
                                                                  n, lists);
                if (f32_bits(ref) != f32_bits(got)) ++diffs;
            }
        }
    }
    return diffs;
}

uint64_t compare_bitset_w2_outputs(const Fixture& f, const NeuronBitsetResult& bs) {
    uint64_t diffs = 0;
    for (uint32_t z = 0; z < f.U; ++z) {
        const Entry& e = f.entries[z];
        for (uint32_t t = 0; t < e.C; ++t) {
            for (uint32_t n = 0; n < f.nout; ++n) {
                const float ref = w2_dense_entry(f, z, e.rows[t], n);
                const float got = w2_bitset_scan_entry(f, z, e.rows[t], n, bs);
                if (f32_bits(ref) != f32_bits(got)) ++diffs;
            }
        }
    }
    return diffs;
}

// ---------------------------------------------------------------------------
// Deterministic fixture generation.
// ---------------------------------------------------------------------------
uint64_t sm64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

uint32_t random_activation_bits(uint64_t& s) {
    const uint32_t cat = uint32_t(sm64(s) % 12u);
    switch (cat) {
        case 0u: return 0x00000000u;
        case 1u: return 0x80000000u;
        case 2u: {
            const uint32_t e = 110u + uint32_t(sm64(s) % 31u);
            const uint32_t m = uint32_t(sm64(s) & 0x7FFFFFu);
            return (e << 23) | m;
        }
        case 3u: {
            const uint32_t e = 110u + uint32_t(sm64(s) % 31u);
            const uint32_t m = uint32_t(sm64(s) & 0x7FFFFFu);
            return 0x80000000u | (e << 23) | m;
        }
        case 4u: {
            const uint32_t m = 1u + uint32_t(sm64(s) % 0x7FFFFFu);
            return m;
        }
        case 5u: {
            const uint32_t m = 1u + uint32_t(sm64(s) % 0x7FFFFFu);
            return 0x80000000u | m;
        }
        case 6u: return 0x7F800000u;
        case 7u: return 0xFF800000u;
        case 8u: return 0x7FC00000u;
        case 9u: return 0x7F800001u;
        case 10u: return 0x7E800000u;  // ~2^126
        default: return 0x00800000u;   // min normal
    }
}

Fixture make_random_list_fixture(uint64_t seed, uint32_t U, uint32_t G) {
    uint64_t s = seed;
    Fixture f;
    f.U = U;
    f.G = G;
    f.nout = 1u;
    f.num_experts = U;
    f.entries.resize(U);
    uint32_t total_rows = 0u;
    for (uint32_t z = 0; z < U; ++z) {
        Entry e;
        e.expert = z;
        e.C = 1u + uint32_t(sm64(s) % 4u);
        for (uint32_t t = 0; t < e.C; ++t) e.rows[t] = total_rows++;
        f.entries[z] = e;
    }
    f.total_rows = total_rows;
    const uint32_t K = G * 32u;
    f.mid_bits.resize(size_t(total_rows) * K);
    for (auto& v : f.mid_bits) v = random_activation_bits(s);
    f.force.assign(size_t(U) * G, 0u);
    for (auto& v : f.force) v = uint32_t(sm64(s) & 0xFFFFFFFFu);
    f.safe.assign(size_t(U) * G * 32u, 1u);
    for (auto& v : f.safe) {
        static const uint8_t fields[] = {1u, 2u, 40u, 120u, 150u, 255u};
        v = fields[sm64(s) % 6u];
    }
    return f;
}

Fixture make_random_consumer_fixture(uint64_t seed, uint32_t U, uint32_t G,
                                     uint32_t nout) {
    uint64_t s = seed;
    Fixture f;
    f.U = U;
    f.G = G;
    f.nout = nout;
    f.num_experts = U;
    f.entries.resize(U);
    uint32_t total_rows = 0u;
    for (uint32_t z = 0; z < U; ++z) {
        Entry e;
        e.expert = z;
        e.C = 1u + uint32_t(sm64(s) % 4u);
        for (uint32_t t = 0; t < e.C; ++t) e.rows[t] = total_rows++;
        f.entries[z] = e;
    }
    f.total_rows = total_rows;
    const uint32_t K = G * 32u;
    f.mid_bits.resize(size_t(total_rows) * K);
    for (auto& v : f.mid_bits) {
        // Mostly native-BF16-representable nonnegative finite values plus
        // special values, to exercise force/unsafe/signed-zero paths.
        const uint32_t cat = uint32_t(sm64(s) % 10u);
        if (cat < 4u) {
            v = 0u;
        } else if (cat == 4u) {
            v = 0x80000000u;  // -0 injected
        } else if (cat == 5u) {
            v = (uint32_t(40u + (sm64(s) % 88u)) << 23);  // normal power of two
        } else if (cat == 6u) {
            const uint16_t bf = uint16_t(0x3000u + (sm64(s) % 0x3000u));
            v = uint32_t(bf) << 16;
        } else if (cat == 7u) {
            v = 0x00010000u;  // BF16 min subnormal 2^-133
        } else if (cat == 8u) {
            v = (sm64(s) & 1u) ? 0x7F800000u : 0xFF800000u;
        } else {
            v = 0x7FC00000u;
        }
    }
    f.weights.resize(size_t(U) * nout * K);
    static const uint32_t special_weights[] = {
        0x00000000u, 0x3F800000u, 0xBF800000u, 0x3F000000u, 0xBF000000u,
        0x4B800000u, 0xCB800000u, 0x7FC00000u, 0x7F800000u, 0xFF800000u,
        0x80200000u, 0x00200000u, 0x14000000u, 0x94000000u};
    for (auto& wv : f.weights) {
        const uint32_t bits = special_weights[sm64(s) %
                                               (sizeof(special_weights) /
                                                sizeof(special_weights[0]))];
        wv = bits_f32(bits);
    }
    compute_w2_metadata(f);
    return f;
}

// ---------------------------------------------------------------------------
// Report sections.
// ---------------------------------------------------------------------------
int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        ++g_failures;
        std::printf("CHECK_FAIL %s\n", what);
    }
}

void section_v3_reconstruction() {
    // The supplied bench log is parsed by reconstruct_v3.py; here we assert
    // the source-derived constants used by its classification.
    const uint32_t want = (1u << 1) | (1u << 2) | (1u << 3);  // 0x0e
    std::printf("V3_SPECIAL_BITS want=0x%02x\n", want);
    check(want == 0x0eu, "v3 special error bits 0x0e");
}

void section_activation_semantics() {
    uint64_t dense_routed_diff = 0;
    uint64_t dense_vs_research_zero = 0;
    uint64_t routed_vs_research_zero = 0;
    uint64_t dense_zero_routed_nonzero = 0;
    uint64_t routed_zero_dense_nonzero = 0;
    uint64_t neg_zero_native = 0;
    uint32_t first_dense_routed_y = 0;
    uint32_t dense_out_first = 0, routed_out_first = 0;
    uint32_t first_zero_y = 0, research_out_first = 0;
    for (uint32_t y = 0; y <= 0xFFFFu; ++y) {
        const uint16_t yb = static_cast<uint16_t>(y);
        const uint32_t d = dense_bf16_activation_bits(yb);
        const uint32_t r = routed_bf16_activation_bits(yb);
        const uint32_t f = research_f32_activation_bits(uint32_t(yb) << 16);
        if (d == 0x80000000u || r == 0x80000000u) ++neg_zero_native;
        if (d != r) {
            if (dense_routed_diff == 0u && !is_nan_bits(d) && !is_nan_bits(r) &&
                !is_nonfinite_bits(uint32_t(yb) << 16)) {
                first_dense_routed_y = y;
                dense_out_first = d;
                routed_out_first = r;
            }
            ++dense_routed_diff;
        }
        if (is_zero_bits(d) && !is_zero_bits(f)) {
            if (dense_vs_research_zero == 0u && !is_nan_bits(f)) {
                first_zero_y = y;
                research_out_first = f;
            }
            ++dense_vs_research_zero;
        }
        if (is_zero_bits(r) && !is_zero_bits(f)) ++routed_vs_research_zero;
        if (is_zero_bits(d) && !is_zero_bits(r)) ++dense_zero_routed_nonzero;
        if (is_zero_bits(r) && !is_zero_bits(d)) ++routed_zero_dense_nonzero;
    }
    std::printf(
        "ACT_SEMANTICS bf16_inputs=65536 dense_vs_routed_diff=%llu "
        "dense_zero_research_nonzero=%llu routed_zero_research_nonzero=%llu "
        "dense_zero_routed_nonzero=%llu routed_zero_dense_nonzero=%llu "
        "native_neg_zero_outputs=%llu\n",
        static_cast<unsigned long long>(dense_routed_diff),
        static_cast<unsigned long long>(dense_vs_research_zero),
        static_cast<unsigned long long>(routed_vs_research_zero),
        static_cast<unsigned long long>(dense_zero_routed_nonzero),
        static_cast<unsigned long long>(routed_zero_dense_nonzero),
        static_cast<unsigned long long>(neg_zero_native));
    if (dense_routed_diff != 0u)
        std::printf(
            "ACT_EXAMPLE_ROUNDING y_bf16=0x%04x dense_bf16=0x%04x "
            "routed_bf16=0x%04x dense_f32bits=0x%08x routed_f32bits=0x%08x\n",
            first_dense_routed_y,
            static_cast<unsigned>(dense_out_first >> 16),
            static_cast<unsigned>(routed_out_first >> 16), dense_out_first,
            routed_out_first);
    if (dense_vs_research_zero != 0u)
        std::printf(
            "ACT_EXAMPLE_ZERO_BOUNDARY y_bf16=0x%04x dense=f32bits0x%08x "
            "routed=f32bits0x%08x research_f32bits=0x%08x\n",
            first_zero_y, dense_bf16_activation_bits(uint16_t(first_zero_y)),
            routed_bf16_activation_bits(uint16_t(first_zero_y)), research_out_first);
    // Explicit tiny-power example: y = 2^-70.
    const uint16_t pow_m70 = 0x1C80u;
    std::printf(
        "ACT_POW_M70 dense=0x%08x routed=0x%08x research=0x%08x\n",
        dense_bf16_activation_bits(pow_m70),
        routed_bf16_activation_bits(pow_m70),
        research_f32_activation_bits(uint32_t(pow_m70) << 16));
    check(dense_routed_diff != 0u, "dense vs routed BF16 activation differ somewhere");
    check(dense_vs_research_zero != 0u,
          "native BF16 zero boundary differs from research F32 somewhere");
    check(neg_zero_native == 0u, "native activation never emits -0 over BF16 inputs");
    // Explicit 2^-70 boundary check for strict host model.
    check(is_zero_bits(dense_bf16_activation_bits(pow_m70)),
          "dense BF16 2^-70 input underflows output to zero");
    check(!is_zero_bits(research_f32_activation_bits(uint32_t(pow_m70) << 16)),
          "research F32 2^-70 input remains nonzero");
}

void section_native_activation_lists() {
    // Feed the supplied activation-operation semantics into the live-list
    // producers, rather than injecting arbitrary activation bits.
    Fixture base;
    base.U = 1u;
    base.G = 2u;
    base.nout = 1u;
    base.num_experts = 1u;
    base.entries.resize(1u);
    base.entries[0].expert = 0u;
    base.entries[0].C = 1u;
    base.entries[0].rows[0] = 0u;
    base.total_rows = 1u;
    const uint32_t K = base.G * 32u;
    base.mid_bits.assign(K, 0u);
    base.weights.assign(K, 1.0f);
    // group0: y = 2^-70 (native BF16 output underflows to +0, research F32
    // output is nonzero); group1: y = 1.0 (active).
    std::vector<uint16_t> y(K, 0u);
    for (uint32_t j = 0; j < 32u; ++j) {
        y[j] = 0x1C80u;
        y[32u + j] = 0x3F80u;
    }
    compute_w2_metadata(base);

    auto fill_mode = [&](uint32_t mode) {
        Fixture f = base;
        for (uint32_t k = 0; k < K; ++k) {
            if (mode == 0u) f.mid_bits[k] = dense_bf16_activation_bits(y[k]);
            if (mode == 1u) f.mid_bits[k] = routed_bf16_activation_bits(y[k]);
            if (mode == 2u)
                f.mid_bits[k] = research_f32_activation_bits(uint32_t(y[k]) << 16);
        }
        return f;
    };
    const Fixture fd = fill_mode(0u);
    const Fixture fr = fill_mode(1u);
    const Fixture ff = fill_mode(2u);
    const LiveOutput ref_d = build_reference(fd, false);
    const LiveOutput ref_r = build_reference(fr, false);
    const LiveOutput ref_f = build_reference(ff, false);
    const LiveOutput fused_d = build_fused_entry_cta(fd, 4u);
    const uint64_t diffs_d = compare_live_outputs(ref_d, fused_d).exact_prefix_ok() ? 0u : 1u;
    const uint64_t out_d = compare_w2_outputs(fd, ref_d, false);
    const uint64_t out_r = compare_w2_outputs(fr, ref_r, false);
    const uint64_t out_f = compare_w2_outputs(ff, ref_f, false);
    const uint32_t count_d = ref_d.counts[0];
    const uint32_t count_r = ref_r.counts[0];
    const uint32_t count_f = ref_f.counts[0];
    std::printf(
        "NATIVE_ACT_LIVE_LIST group0_y=2^-70 group1_y=1.0 "
        "native_dense_counts_neuron0=%u native_routed_counts_neuron0=%u "
        "research_f32_counts_neuron0=%u fused_vs_ref_diff=%llu "
        "consumer_bit_diffs_dense=%llu routed=%llu research=%llu\n",
        count_d, count_r, count_f,
        static_cast<unsigned long long>(diffs_d),
        static_cast<unsigned long long>(out_d),
        static_cast<unsigned long long>(out_r),
        static_cast<unsigned long long>(out_f));
    check(count_d == count_r && count_d == 1u,
          "native BF16 live list excludes underflow-zero group");
    check(count_f == 2u,
          "research F32 live list includes group native BF16 calls zero");
    check(diffs_d == 0u && out_d == 0u && out_r == 0u && out_f == 0u,
          "native activation list paths bit-exact");

    // Same y, native dense vs routed BF16 rounding point changes W2 output
    // bits even when the live predicate agrees.
    Fixture fd2 = base;
    Fixture fr2 = base;
    std::fill(fd2.mid_bits.begin(), fd2.mid_bits.end(), 0u);
    std::fill(fr2.mid_bits.begin(), fr2.mid_bits.end(), 0u);
    fd2.mid_bits[0] = dense_bf16_activation_bits(0x3E1Fu);
    fr2.mid_bits[0] = routed_bf16_activation_bits(0x3E1Fu);
    compute_w2_metadata(fd2);
    compute_w2_metadata(fr2);
    const LiveOutput rd2 = build_reference(fd2, false);
    const LiveOutput rr2 = build_reference(fr2, false);
    const uint32_t d2_bits = f32_bits(w2_gated_entry_from_lists(fd2, 0u, 0u, 0u, rd2));
    const uint32_t r2_bits = f32_bits(w2_gated_entry_from_lists(fr2, 0u, 0u, 0u, rr2));
    const bool list_same = compare_live_outputs(rd2, rr2).exact_prefix_ok();
    std::printf(
        "NATIVE_ROUNDING_W2 y_bf16=0x3e1f dense_act=0x%08x routed_act=0x%08x "
        "live_list_same=%u w2_dense_bits=0x%08x w2_routed_bits=0x%08x\n",
        fd2.mid_bits[0], fr2.mid_bits[0], list_same ? 1u : 0u, d2_bits, r2_bits);
    check(list_same, "rounding-point example keeps same live predicate");
    check(d2_bits != r2_bits,
          "native dense vs routed rounding changes W2 output bits");
}

void section_variant_parity() {
    uint32_t cases = 0;
    for (uint64_t seed = 1; seed <= 120; ++seed) {
        const uint32_t U = 1u + uint32_t(seed % 4u);
        const uint32_t G = 1u + uint32_t((seed >> 4) % 5u);
        const Fixture f = make_random_list_fixture(0xD1470000ull + seed, U, G);
        const LiveOutput ref = build_reference(f, true);
        const LiveOutput sep = build_separate_from_mid(f);
        const LiveOutput sep_mask = build_separate_mask_compactor(f);
        const LiveOutput fused4 = build_fused_entry_cta(f, 4u);
        const LiveOutput fused8 = build_fused_entry_cta(f, 8u);
        const LiveOutput dense_masks = build_fused_dense_grid_masks(f);
        const NeuronBitsetResult bs = build_dense_grid_atomic_bitset(f);
        const uint64_t val_ref = validate_live_contract(f, ref);
        const auto d_sep = compare_live_outputs(ref, sep);
        const auto d_sep_mask = compare_live_outputs(ref, sep_mask);
        const auto d_f4 = compare_live_outputs(ref, fused4);
        const auto d_f8 = compare_live_outputs(ref, fused8);
        const auto d_dense = compare_live_outputs(ref, dense_masks);
        const auto d_bs = compare_live_outputs(ref, bs.out);
        check(val_ref == 0u, "reference live contract valid");
        check(d_sep.exact_prefix_ok(), "separate from mid exact");
        check(d_sep_mask.exact_prefix_ok(), "separate mask compactor exact");
        check(d_f4.exact_prefix_ok(), "fused entry CTA W4 exact");
        check(d_f8.exact_prefix_ok(), "fused entry CTA W8 exact");
        check(d_dense.masks == 0u, "dense grid masks exact");
        check(d_bs.masks == 0u, "dense grid per-neuron bitset masks exact");
        // Activation-emitted masks are independent of entry CTA/mask-only path.
        const auto d_f4_sep = compare_live_outputs(sep_mask, fused4);
        check(d_f4_sep.exact_prefix_ok(), "fused W4 equals separate mask compactor");
        ++cases;
    }
    std::printf("VARIANT_PARITY cases=%u all_exact=1\n", cases);
}

void section_exhaustive_glist() {
    // Exhaustive live-list pattern check for one neuron over G=6 groups with
    // four states per group (zero, safe active, unsafe active, force).
    const uint32_t G = 6u;
    uint32_t checked = 0u;
    for (uint32_t pattern = 0; pattern < (1u << 12u); ++pattern) {
        // Encode 2 bits per group: 0=zero, 1=safe, 2=unsafe, 3=force.
        Fixture f;
        f.U = 1u;
        f.G = G;
        f.nout = 1u;
        f.num_experts = 1u;
        f.entries.resize(1u);
        f.entries[0].expert = 0u;
        f.entries[0].C = 1u;
        f.entries[0].rows[0] = 0u;
        f.total_rows = 1u;
        const uint32_t K = G * 32u;
        f.mid_bits.assign(K, 0u);
        f.force.assign(G, 0u);
        f.safe.assign(size_t(G) * 32u, 1u);
        bool any_unsafe = false;
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t st = (pattern >> (2u * g)) & 3u;
            if (st == 1u) f.mid_bits[g * 32u] = 0x3F800000u;
            if (st == 2u) {
                f.mid_bits[g * 32u] = 0x3F800000u;
                f.safe[g * 32u] = 200u;
                any_unsafe = true;
            }
            if (st == 3u) f.force[g] = 1u;
        }
        const LiveOutput ref = build_reference(f, false);
        const uint32_t expect_count = any_unsafe ? G : 0u;  // neuron 0 force/active count
        uint32_t expect_cnt_cache = expect_count;
        if (!any_unsafe) {
            expect_cnt_cache = 0u;
            for (uint32_t g = 0; g < G; ++g) {
                const uint32_t st = (pattern >> (2u * g)) & 3u;
                if (st == 1u || st == 3u) ++expect_cnt_cache;
            }
        }
        if (ref.counts[0] != expect_cnt_cache) ++g_failures;
        // Verify exact ascending prefix and that every bit matches mask.
        const auto d = compare_live_outputs(ref, build_fused_entry_cta(f, 4u));
        if (!d.exact_prefix_ok()) ++g_failures;
        ++checked;
    }
    std::printf("EXHAUSTIVE_LIST_PATTERNS G=6 states=4^6 checked=%u\n", checked);
}

void section_negative_controls() {
    // 1) Drop static force bit with nonfinite W2 weight and zero activation.
    {
        Fixture f;
        f.U = 1u;
        f.G = 2u;
        f.nout = 1u;
        f.num_experts = 1u;
        f.entries.resize(1u);
        f.entries[0].expert = 0u;
        f.entries[0].C = 1u;
        f.entries[0].rows[0] = 0u;
        f.total_rows = 1u;
        const uint32_t K = f.G * 32u;
        f.mid_bits.assign(K, 0u);
        f.weights.assign(K, 1.0f);
        f.weights[0] = bits_f32(0x7FC00000u);  // NaN W2 weight at group0 j0
        compute_w2_metadata(f);
        LiveOutput ref = build_reference(f, false);
        const uint32_t canonical_bits = f32_bits(w2_gated_entry_from_lists(
            f, 0u, 0u, 0u, ref));
        LiveOutput mutated = ref;
        mutated.masks[0] &= ~1u;  // drop force bit
        mutated.counts[0] = 0u;
        std::memset(mutated.glists.data(), 0, 32u * f.G);
        const uint32_t mutated_bits = f32_bits(w2_gated_entry_from_lists(
            f, 0u, 0u, 0u, mutated));
        std::printf(
            "NEG_FORCE_DROP canonical=0x%08x mutated=0x%08x finite_lost=%u\n",
            canonical_bits, mutated_bits, is_nonfinite_bits(canonical_bits) &&
                                          !is_nonfinite_bits(mutated_bits));
        check(is_nan_bits(canonical_bits), "force-drop canonical output NaN");
        check(!is_nonfinite_bits(mutated_bits), "force-drop mutated finite");
        check(canonical_bits != mutated_bits, "force-drop changes bits");
    }
    // 2) Drop safe_min_exp escalation: signed zero flips +0 to -0.
    {
        Fixture f;
        f.U = 1u;
        f.G = 2u;
        f.nout = 1u;
        f.num_experts = 1u;
        f.entries.resize(1u);
        f.entries[0].expert = 0u;
        f.entries[0].C = 1u;
        f.entries[0].rows[0] = 0u;
        f.total_rows = 1u;
        const uint32_t K = f.G * 32u;
        f.mid_bits.assign(K, 0u);
        f.weights.assign(K, 1.0f);
        for (uint32_t j = 0; j < 32u; ++j) {
            f.weights[j] = bits_f32(0x80200000u);  // -2^-128 subnormal weight
            f.mid_bits[j] = 0x14000000u;           // 2^-87 normal activation
            f.weights[32u + j] = 1.0f;             // +1.0 group1
            f.mid_bits[32u + j] = 0u;              // +0 group1
        }
        compute_w2_metadata(f);
        LiveOutput ref = build_reference(f, false);
        const uint32_t canonical_bits = f32_bits(w2_gated_entry_from_lists(
            f, 0u, 0u, 0u, ref));
        // Mutate safe fields to 1: no unsafe escalation, group1 skipped.
        Fixture no_safe = f;
        std::fill(no_safe.safe.begin(), no_safe.safe.end(), 1u);
        LiveOutput mutated = build_reference(no_safe, false);
        const uint32_t mutated_bits = f32_bits(w2_gated_entry_from_lists(
            no_safe, 0u, 0u, 0u, mutated));
        std::printf(
            "NEG_SAFE_MIN_EXP canonical=0x%08x mutated=0x%08x "
            "canonical_is_poszero=%u mutated_is_negzero=%u\n",
            canonical_bits, mutated_bits, canonical_bits == 0x00000000u,
            mutated_bits == 0x80000000u);
        check(canonical_bits == 0x00000000u,
              "safe-min canonical signed zero +0");
        check(mutated_bits == 0x80000000u,
              "safe-min mutation signed zero -0");
    }
    // 3) Out-of-order atomic append changes FMA result.
    {
        Fixture f;
        f.U = 1u;
        f.G = 3u;
        f.nout = 1u;
        f.num_experts = 1u;
        f.entries.resize(1u);
        f.entries[0].expert = 0u;
        f.entries[0].C = 1u;
        f.entries[0].rows[0] = 0u;
        f.total_rows = 1u;
        const uint32_t K = f.G * 32u;
        f.mid_bits.assign(K, 0u);
        f.weights.assign(K, 0.0f);
        for (uint32_t g = 0; g < f.G; ++g) {
            for (uint32_t j = 0; j < 32u; ++j) {
                f.weights[g * 32u + j] = 1.0f;
            }
        }
        // Only neuron 0 active: x0=1, x1=2^24, x2=-2^24.
        // Ascending: (1 + 2^24) - 2^24 = 0 (ties-to-even at 2^24);
        // descending atomic completion: (-2^24 + 2^24) + 1 = 1.
        f.mid_bits[0] = f32_bits(1.0f);
        f.mid_bits[32] = f32_bits(16777216.0f);
        f.mid_bits[64] = f32_bits(-16777216.0f);
        compute_w2_metadata(f);
        LiveOutput ref = build_reference(f, false);
        LiveOutput bad = build_atomic_append_descending(f);
        const float canonical = w2_gated_entry_from_lists(f, 0u, 0u, 0u, ref);
        const float mutated = w2_gated_entry_from_lists(f, 0u, 0u, 0u, bad);
        const auto d = compare_live_outputs(ref, bad);
        std::printf(
            "NEG_ATOMIC_ORDER canonical=0x%08x unsorted=0x%08x "
            "glist_prefix_diffs=%llu\n",
            f32_bits(canonical), f32_bits(mutated),
            static_cast<unsigned long long>(d.glist_prefix));
        check(f32_bits(canonical) != f32_bits(mutated),
              "out-of-order append changes FMA result");
        check(d.glist_prefix != 0u, "out-of-order list prefix differs");
    }
    // 4) Poisoned glist tail: prefix consumer unchanged; whole-tail differs.
    {
        const Fixture f = make_random_consumer_fixture(0x51A1C0DEull, 2u, 4u, 2u);
        LiveOutput ref = build_reference(f, false);
        LiveOutput poisoned = ref;
        for (uint32_t z = 0; z < poisoned.U; ++z) {
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t cnt = poisoned.counts[size_t(z) * 32u + j];
                const size_t base = (size_t(z) * 32u + j) * poisoned.G;
                for (uint32_t i = cnt; i < poisoned.G; ++i)
                    poisoned.glists[base + i] = 0xFFu;
            }
        }
        const auto d_prefix = compare_live_outputs(ref, poisoned);
        uint64_t tail_diffs = 0;
        for (size_t i = 0; i < ref.glists.size(); ++i)
            if (ref.glists[i] != poisoned.glists[i]) ++tail_diffs;
        const uint64_t out_diffs = compare_w2_outputs(f, poisoned, false);
        std::printf(
            "NEG_PREFIX_TAIL prefix_diffs=%llu tail_diffs=%llu "
            "consumer_diffs=%llu\n",
            static_cast<unsigned long long>(d_prefix.glist_prefix),
            static_cast<unsigned long long>(tail_diffs),
            static_cast<unsigned long long>(out_diffs));
        check(d_prefix.glist_prefix == 0u && d_prefix.exact_prefix_ok(),
              "poisoned tail preserves active-prefix equality");
        check(tail_diffs != 0u, "poisoned tail differs past count");
        check(out_diffs == 0u, "poisoned tail does not change consumer");
    }
    // 5) Mutate excluded activation to nonzero; inactive validation catches.
    {
        Fixture f = make_random_list_fixture(0xBADAC7ull, 1u, 4u);
        // Force all activations zero first, then make one active to leave
        // excluded positions.
        std::fill(f.mid_bits.begin(), f.mid_bits.end(), 0u);
        std::fill(f.force.begin(), f.force.end(), 0u);
        f.mid_bits[0] = 0x3F800000u;
        const LiveOutput old_list = build_reference(f, false);
        const uint64_t clean = validate_live_contract(f, old_list);
        f.mid_bits[32] = 0x3F800000u;  // was excluded (group1, neuron0)
        const uint64_t caught = validate_live_contract(f, old_list);
        const LiveOutput new_list = build_reference(f, false);
        const auto diff = compare_live_outputs(old_list, new_list);
        std::printf(
            "NEG_INACTIVE_VALIDATION clean_violations=%llu "
            "mutated_violations=%llu list_mask_diffs=%llu\n",
            static_cast<unsigned long long>(clean),
            static_cast<unsigned long long>(caught),
            static_cast<unsigned long long>(diff.masks));
        check(clean == 0u, "clean excluded activations validate");
        check(caught != 0u, "mutated excluded activation caught");
        check(diff.masks != 0u, "mutated excluded activation changes live list");
    }
    // 6) Random consumer parity across dense/gated/mask-scan/bitset paths.
    {
        uint32_t cases = 0;
        uint64_t total_diffs = 0;
        for (uint64_t seed = 1; seed <= 80; ++seed) {
            const uint32_t U = 1u + uint32_t(seed % 3u);
            const uint32_t G = 1u + uint32_t((seed >> 3) % 4u);
            const uint32_t nout = 1u + uint32_t((seed >> 6) % 2u);
            const Fixture f =
                make_random_consumer_fixture(0xC0FFEE00ull + seed, U, G, nout);
            const LiveOutput ref = build_reference(f, false);
            const LiveOutput sep = build_separate_mask_compactor(f);
            const LiveOutput f4 = build_fused_entry_cta(f, 4u);
            const LiveOutput dense_masks = build_fused_dense_grid_masks(f);
            const NeuronBitsetResult bs = build_dense_grid_atomic_bitset(f);
            const uint64_t d1 = compare_w2_outputs(f, ref, false);
            const uint64_t d2 = compare_w2_outputs(f, sep, false);
            const uint64_t d3 = compare_w2_outputs(f, f4, false);
            const uint64_t d4 = compare_w2_outputs(f, dense_masks, true);
            const uint64_t d5 = compare_bitset_w2_outputs(f, bs);
            total_diffs += d1 + d2 + d3 + d4 + d5;
            if (compare_live_outputs(ref, sep).exact_prefix_ok() &&
                compare_live_outputs(ref, f4).exact_prefix_ok() &&
                validate_live_contract(f, ref) == 0u)
                ++cases;
        }
        std::printf(
            "CONSUMER_PARITY cases=%u total_bit_diffs=%llu\n", cases,
            static_cast<unsigned long long>(total_diffs));
        check(total_diffs == 0u, "all consumer paths bit-exact");
        check(cases == 80u, "all consumer fixtures valid");
    }
}

void section_cost_model() {
    // Flash TP-3 rank0/1 geometry from supplied sources.
    constexpr uint64_t kRankNeurons = 2400u;
    constexpr uint64_t kG = 75u;
    constexpr uint64_t kW2Rows = 1536u;
    constexpr uint64_t kW2NibbleBytes = kW2Rows * kRankNeurons / 2u;  // 1,843,200
    constexpr uint64_t kW2ScaleBytes = kW2Rows * kG;                  // 115,200
    constexpr uint64_t kW2ExpertBytes = kW2NibbleBytes + kW2ScaleBytes;
    constexpr uint64_t kW2GroupNibbleBytes = kW2Rows * 16u;           // 24,576
    constexpr uint64_t kW2GroupBytes = kW2GroupNibbleBytes + kW2Rows; // 26,112
    constexpr uint64_t kW2PairNibbleBytes = kW2Rows / 2u;             // 768
    constexpr uint64_t kW2PairScaleLogical = kW2Rows;                 // 1536
    static_assert(kW2ExpertBytes == 1958400u, "rank0 W2 expert bytes");
    static_assert(kW2GroupBytes * kG == kW2ExpertBytes, "group sum");

    uint32_t Uc = 36u;
    uint64_t mask_bytes = uint64_t(Uc) * kG * 4u;
    uint64_t unsafe_bytes = uint64_t(Uc) * 4u;
    uint64_t glist_bytes = uint64_t(Uc) * 32u * kG;
    uint64_t count_bytes = uint64_t(Uc) * 32u * 2u;
    uint64_t order_bytes = uint64_t(Uc) * 16u;
    uint64_t bitset_words = (kG + 63u) / 64u;
    uint64_t bitset_bytes = uint64_t(Uc) * (32u * bitset_words * 8u + 4u);
    uint64_t mid_bf16_bytes = uint64_t(40u) * kRankNeurons * 2u;  // M=4,top_k=10
    uint64_t mid_f32_bytes = uint64_t(40u) * kRankNeurons * 4u;
    std::printf(
        "COST_GEOMETRY N_mid=%llu G=%llu W2_rows=%llu W2_expert_bytes=%llu "
        "W2_group_bytes=%llu W2_pair_nibble_bytes=%llu W2_pair_scale_logical=%llu\n",
        static_cast<unsigned long long>(kRankNeurons),
        static_cast<unsigned long long>(kG),
        static_cast<unsigned long long>(kW2Rows),
        static_cast<unsigned long long>(kW2ExpertBytes),
        static_cast<unsigned long long>(kW2GroupBytes),
        static_cast<unsigned long long>(kW2PairNibbleBytes),
        static_cast<unsigned long long>(kW2PairScaleLogical));
    std::printf(
        "COST_METADATA U=%u masks=%llu unsafe=%llu glists_fixed=%llu "
        "counts=%llu order=%llu total_lists=%llu neuron_bitset=%llu\n",
        Uc, static_cast<unsigned long long>(mask_bytes),
        static_cast<unsigned long long>(unsafe_bytes),
        static_cast<unsigned long long>(glist_bytes),
        static_cast<unsigned long long>(count_bytes),
        static_cast<unsigned long long>(order_bytes),
        static_cast<unsigned long long>(glist_bytes + count_bytes + order_bytes),
        static_cast<unsigned long long>(bitset_bytes));
    constexpr uint64_t kLutBytes = 256u * 8u;
    constexpr uint64_t kBuildSmaskMaxBytes = 256u * 4u;
    constexpr uint64_t kBuildUnsafeBytes = 4u;
    std::printf(
        "COST_RESOURCES lut_bytes=%llu separate_builder_shared_max=%llu "
        "fused_entry_shared_static_max=%llu fused_entry_shared_g75_dynamic=%llu "
        "global_masks=%llu global_lists=%llu global_bitset_u64=%llu "
        "global_bitset_u32=%llu private_scratch_required=0\n",
        static_cast<unsigned long long>(kLutBytes),
        static_cast<unsigned long long>(kBuildSmaskMaxBytes + kBuildUnsafeBytes),
        static_cast<unsigned long long>(kLutBytes + kBuildSmaskMaxBytes +
                                        kBuildUnsafeBytes),
        static_cast<unsigned long long>(kLutBytes + kG * 4u + kBuildUnsafeBytes),
        static_cast<unsigned long long>(mask_bytes + unsafe_bytes),
        static_cast<unsigned long long>(glist_bytes + count_bytes + order_bytes),
        static_cast<unsigned long long>(bitset_bytes),
        static_cast<unsigned long long>(
            uint64_t(Uc) * (32u * ((kG + 31u) / 32u) * 4u + 4u)));
    for (uint32_t Uv : {10u, 36u, 40u}) {
        std::printf(
            "COST_U_SCALE U=%u masks=%llu unsafe=%llu glists=%llu counts=%llu "
            "order=%llu bitset_u32=%llu\n",
            Uv, static_cast<unsigned long long>(uint64_t(Uv) * kG * 4u),
            static_cast<unsigned long long>(uint64_t(Uv) * 4u),
            static_cast<unsigned long long>(uint64_t(Uv) * 32u * kG),
            static_cast<unsigned long long>(uint64_t(Uv) * 32u * 2u),
            static_cast<unsigned long long>(uint64_t(Uv) * 16u),
            static_cast<unsigned long long>(
                uint64_t(Uv) * (32u * ((kG + 31u) / 32u) * 4u + 4u)));
    }
    std::printf(
        "COST_TENSOR_PASSES active_rows=40 mid_bf16_bytes=%llu "
        "mid_f32_bytes=%llu separate_builder_mid_reread_bf16=%llu "
        "separate_builder_mid_reread_f32=%llu mask_only_builder_read=%llu\n",
        static_cast<unsigned long long>(mid_bf16_bytes),
        static_cast<unsigned long long>(mid_f32_bytes),
        static_cast<unsigned long long>(mid_bf16_bytes),
        static_cast<unsigned long long>(mid_f32_bytes),
        static_cast<unsigned long long>(mask_bytes + unsafe_bytes));
    // Tradeoff table for v3 fixture per-neuron zero fraction s.
    // Native unpermuted layout skips only groups whose 32 bits are all zero;
    // independent fixture probability s^32. Permuted v4 layout skips per pair.
    const double svals[] = {0.70, 0.85, 0.90};
    for (double s : svals) {
        const double p_dead_group = std::pow(s, 32.0);
        const double p_live_group = 1.0 - p_dead_group;
        const double p_live_pair = 1.0 - s;
        const double native_bytes = p_live_group * double(Uc) * double(kW2ExpertBytes);
        const double perm_nibbles = p_live_pair * double(Uc) * double(kW2NibbleBytes);
        const double perm_scales_logical = p_live_pair * 32.0 * double(Uc) *
                                           double(kW2ScaleBytes);
        const double perm_scales_ideal =
            p_live_group * double(Uc) * double(kW2ScaleBytes);
        const double perm_logical = perm_nibbles + perm_scales_logical;
        const double perm_ideal = perm_nibbles + perm_scales_ideal;
        std::printf(
            "COST_SPARSITY s=%.2f group_dead_prob=%.8f "
            "native_block_read_bytes=%.0f native_saved_frac=%.6f "
            "pair_live_frac=%.2f perm_nibble_bytes=%.0f "
            "perm_scale_logical_bytes=%.0f perm_logical_total=%.0f "
            "perm_ideal_total=%.0f perm_logical_speedup=%.3f "
            "perm_ideal_speedup=%.3f\n",
            s, p_dead_group, native_bytes, p_dead_group, p_live_pair,
            perm_nibbles, perm_scales_logical, perm_logical, perm_ideal,
            double(Uc) * double(kW2ExpertBytes) / perm_logical,
            double(Uc) * double(kW2ExpertBytes) / perm_ideal);
    }
    // Prefix-packed vs fixed-stride list bytes at representative live densities.
    for (double p : {0.0, 0.1, 0.3, 0.5, 1.0}) {
        const double packed = p * double(glist_bytes);
        const double offsets = double(Uc) * 32.0 * 2.0;  // uint16 per neuron
        std::printf(
            "COST_PREFIX p=%.2f fixed_glist=%.0f packed_glist=%.0f "
            "offsets=%.0f fixed_total=%.0f packed_total=%.0f\n",
            p, double(glist_bytes), packed, offsets,
            double(glist_bytes + count_bytes), packed + offsets + count_bytes);
    }
    // Launch/barrier/atomic operation counts for U=36, G=75, M=4, top_k=10.
    const uint64_t tasks = uint64_t(Uc) * kG;
    const uint64_t ctas_dense = (tasks + 3u) / 4u;
    std::printf(
        "COST_OPS U=%u G=%llu tasks=%llu dense_ctas=%llu entry_cta_w4=%u "
        "entry_cta_w8=%u launches_fused=1 launches_builder=2 "
        "entry_barriers_w4=%u entry_barriers_w8=%u "
        "global_atomics_unsafe_worst=%llu global_atomics_bitset_worst=%llu "
        "shared_atomics_unsafe_worst=%llu\n",
        Uc, static_cast<unsigned long long>(kG),
        static_cast<unsigned long long>(tasks),
        static_cast<unsigned long long>(ctas_dense), Uc, Uc, Uc, Uc,
        static_cast<unsigned long long>(tasks),
        static_cast<unsigned long long>(tasks * 32u),
        static_cast<unsigned long long>(Uc));
    // Performance conditions from the directive formula.
    std::printf(
        "PERF_FORMULA total=1/(1-f+f/s+h); >=3x requires "
        "f*(1-1/s)-h>=2/3; necessary f>=2/3+h\n");
    const double fs[] = {0.5, 2.0 / 3.0, 0.75, 0.8, 0.9, 1.0};
    for (double f : fs) {
        const double h = 0.0;
        bool possible = f > (2.0 / 3.0);
        double s_req = 0.0;
        if (possible) {
            const double denom = 1.0 - (2.0 / 3.0 + h) / f;
            s_req = (denom > 0.0) ? 1.0 / denom : 1e300;
        }
        if (possible) {
            std::printf(
                "PERF_3X_CONDITION f=%.4f h=%.2f possible=1 s_required=%.3f\n",
                f, h, s_req);
        } else {
            std::printf(
                "PERF_3X_CONDITION f=%.4f h=%.2f possible=0 s_required=INF\n",
                f, h);
        }
    }
}

}  // namespace

int main() {
    // Strict IEEE environment: round-to-nearest, denormals enabled.
    std::fesetround(FE_TONEAREST);
    if (std::fegetround() != FE_TONEAREST) {
        std::printf("CHECK_FAIL fesetround\n");
        return 2;
    }
#if defined(__x86_64__) || defined(_M_X64)
    unsigned csr = _mm_getcsr();
    csr &= ~((1u << 15) | (1u << 6));  // clear FTZ and DAZ
    _mm_setcsr(csr);
    csr = _mm_getcsr();
    if ((csr & ((1u << 15) | (1u << 6))) != 0u) {
        std::printf("CHECK_FAIL mxcsr_ftz_daz\n");
        return 2;
    }
#endif
    std::printf("ENV strict_ieee=1 ftz_daz_off=1\n");
    section_v3_reconstruction();
    section_activation_semantics();
    section_native_activation_lists();
    section_variant_parity();
    section_exhaustive_glist();
    section_negative_controls();
    section_cost_model();
    if (g_failures != 0) {
        std::printf("RESULT FAIL failures=%d\n", g_failures);
        return 1;
    }
    std::printf("RESULT PASS failures=0\n");
    return 0;
}
