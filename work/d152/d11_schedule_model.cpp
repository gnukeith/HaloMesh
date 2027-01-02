// D11: CPU differential model for exact reuse of active-index schedules on
// native MXFP4 W2 (non-gated clamped-ReLU^2 Mistral ML5). Synthetic inputs only.
// Build: g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra
//          -Werror -pedantic -o d11_schedule_model d11_schedule_model.cpp

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace d11 {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

constexpr u32 kBlock = 32u;
constexpr u32 kTileRows = 128u;
constexpr u32 kMaxRows = 40u;
constexpr u32 kMaxG = 256u;
constexpr u32 kMaxNeurons = kMaxG * kBlock;
constexpr u16 kNoExpert = 0xFFFFu;

constexpr u32 kErrNone = 0u;
constexpr u32 kErrInvalidDim = 1u << 0;
constexpr u32 kErrScaleNaN = 1u << 1;
constexpr u32 kErrNonFiniteInput = 1u << 2;
constexpr u32 kErrNonFiniteCompute = 1u << 3;
constexpr u32 kErrRouteTable = 1u << 7;

inline u32 fbits(float x) { u32 u; std::memcpy(&u, &x, 4); return u; }
inline float bitsf(u32 u) { float x; std::memcpy(&x, &u, 4); return x; }
inline bool is_finite_f32(float x) {
    return (fbits(x) & 0x7F800000u) != 0x7F800000u;
}
inline bool is_nonfinite_bits(u32 u) {
    return (u & 0x7F800000u) == 0x7F800000u;
}
inline bool is_zero_bits(u32 u) { return (u & 0x7FFFFFFFu) == 0u; }

inline float decode_e2m1_f32(u8 nib) {
    const u32 m = nib & 7u;
    const u32 mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22u);
    const u32 sign = u32(nib & 8u) << 28;
    return bitsf(mag | sign);
}

inline float scale_f32_ftz_safe(float v, u8 sc) {
    if (sc == 0xFFu) return bitsf(0x7FC00000u);
    if (sc == 0x00u) return (v * 0x1p-64f) * 0x1p-63f;
    return v * bitsf(u32(sc) << 23);
}

// Native GGML nibble canonicalization: code 0 and 8 are +0.
inline float weight_from_panel(u8 nib, u8 sc) {
    const float e = (nib == 0u || nib == 8u) ? 0.0f : decode_e2m1_f32(nib);
    return scale_f32_ftz_safe(e, sc);
}

struct HostWeightTable {
    float v[256][16];
};
HostWeightTable g_wt;

void fill_weight_table() {
    for (u32 sc = 0u; sc < 256u; ++sc)
        for (u32 nib = 0u; nib < 16u; ++nib)
            g_wt.v[sc][nib] = weight_from_panel(u8(nib), u8(sc));
}

inline int f32_floor_log2_nonzero_bits(u32 abs_bits) {
    const u32 e = (abs_bits >> 23) & 0xFFu;
    if (e != 0u) return int(e) - 127;
    const u32 mant = abs_bits & 0x007FFFFFu;
    return (31 - __builtin_clz(mant)) - 149;
}

inline u8 safe_min_exp_field_from_floor(int wfloor) {
    const int f = 27 - wfloor;
    if (f <= 1) return 1u;
    if (f >= 255) return 255u;
    return u8(f);
}

struct Expert {
    u32 N = 0u, K = 0u, G = 0u;
    // v4 row-tile-major nibbles: ((g*T + tile)*32 + j)*64 + r/2.
    std::vector<u8> nibbles;
    std::vector<u8> scales;  // g*N + n
    std::vector<u32> force_mask;
    std::vector<u8> safe_min_exp;
};

inline u32 tiles_of(const Expert& e) { return e.N / kTileRows; }
inline size_t nibble_offset(const Expert& e, u32 g, u32 tile, u32 j) {
    return (size_t(g) * size_t(tiles_of(e)) + size_t(tile)) * 32u * 64u +
           size_t(j) * 64u;
}
inline void expert_set_nibble(Expert& e, u32 n, u32 g, u32 j, u8 nib) {
    const u32 tile = n / kTileRows;
    const u32 r = n % kTileRows;
    const size_t off = nibble_offset(e, g, tile, j) + size_t(r >> 1);
    u8& b = e.nibbles[off];
    if ((r & 1u) == 0u)
        b = u8((b & 0xF0u) | (nib & 0x0Fu));
    else
        b = u8((b & 0x0Fu) | ((nib & 0x0Fu) << 4u));
}
inline u8 expert_nibble(const Expert& e, u32 n, u32 g, u32 j) {
    const u32 tile = n / kTileRows;
    const u32 r = n % kTileRows;
    const u8 b = e.nibbles[nibble_offset(e, g, tile, j) + size_t(r >> 1)];
    return (r & 1u) ? u8((b >> 4u) & 0x0Fu) : u8(b & 0x0Fu);
}
inline u8 expert_scale(const Expert& e, u32 n, u32 g) {
    return e.scales[size_t(g) * e.N + n];
}

Expert alloc_expert(u32 N, u32 K) {
    Expert e;
    e.N = N;
    e.K = K;
    e.G = K / kBlock;
    e.nibbles.assign(size_t(N) * size_t(K) / 2u, 0u);
    e.scales.assign(size_t(N) * e.G, 0u);
    return e;
}

// Mirrors v4 pack_w2_v4_layout metadata exactly.
void finalize_expert_metadata(Expert& e) {
    e.force_mask.assign(e.G, 0u);
    e.safe_min_exp.assign(size_t(e.G) * 32u, 1u);
    for (u32 g = 0u; g < e.G; ++g) {
        u32 force = 0u;
        for (u32 j = 0u; j < 32u; ++j) {
            u8 safe = 1u;
            for (u32 n = 0u; n < e.N; ++n) {
                const u8 sc = expert_scale(e, n, g);
                const u8 nib = expert_nibble(e, n, g, j);
                const float w = g_wt.v[sc][nib];
                const u32 wb = fbits(w);
                if (is_nonfinite_bits(wb)) {
                    force |= (1u << j);
                } else if (!is_zero_bits(wb)) {
                    const u8 f = safe_min_exp_field_from_floor(
                        f32_floor_log2_nonzero_bits(wb & 0x7FFFFFFFu));
                    if (f > safe) safe = f;
                }
            }
            e.safe_min_exp[size_t(g) * 32u + j] = safe;
        }
        e.force_mask[g] = force;
    }
}

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed) {}
    u64 next() {
        u64 z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    u32 below(u32 n) { return u32(next() % n); }
};

Expert make_random_expert(u32 N, u32 K, u64 seed, bool special) {
    if (N == 0u || (N % kTileRows) != 0u || K == 0u || (K % kBlock) != 0u ||
        K > kMaxNeurons)
        return Expert{};
    Expert e = alloc_expert(N, K);
    Rng rng(seed);
    const u8 special_sc[9] = {0u, 253u, 254u, 255u, 1u, 2u, 120u, 127u, 252u};
    const u8 normal_sc[6] = {120u, 121u, 122u, 123u, 124u, 125u};
    for (u32 g = 0u; g < e.G; ++g) {
        for (u32 n = 0u; n < N; ++n) {
            u8 sc;
            if (special && ((rng.next() & 31ull) == 0ull))
                sc = special_sc[rng.below(9u)];
            else
                sc = normal_sc[rng.below(6u)];
            e.scales[size_t(g) * N + n] = sc;
            for (u32 j = 0u; j < 32u; ++j) {
                u8 nib = u8(rng.next() & 0x0Fu);
                if (special && ((rng.next() & 15ull) == 0ull))
                    nib = (rng.next() & 1ull) ? 8u : 0u;
                expert_set_nibble(e, n, g, j, nib);
            }
        }
    }
    finalize_expert_metadata(e);
    return e;
}

// ---------------- Route table ----------------
struct RouteEntry {
    u16 expert_id = kNoExpert;
    u8 token_mask = 0u;
    u8 slot_indices[4] = {0u, 0u, 0u, 0u};
    u8 reserved = 0u;
};
struct CompactRouteTable {
    RouteEntry entries[kMaxRows];
};

u32 route_entry_error(const RouteEntry& e, u32 M, u32 top_k, u32 num_experts) {
    if (e.reserved != 0u) return kErrRouteTable;
    if (e.expert_id == kNoExpert) {
        const bool clean = e.token_mask == 0u && e.slot_indices[0] == 0u &&
                           e.slot_indices[1] == 0u &&
                           e.slot_indices[2] == 0u &&
                           e.slot_indices[3] == 0u;
        return clean ? kErrNone : kErrRouteTable;
    }
    if (u32(e.expert_id) >= num_experts) return kErrRouteTable;
    const u32 mask = e.token_mask;
    if (mask == 0u || (mask & ~((1u << M) - 1u)) != 0u) return kErrRouteTable;
    for (u32 m = 0u; m < 4u; ++m)
        if ((mask & (1u << m)) != 0u && u32(e.slot_indices[m]) >= top_k)
            return kErrRouteTable;
    return kErrNone;
}

u32 entry_active_rows(const RouteEntry& e, u32 top_k, u32* rows) {
    u32 c = 0u;
    const u32 mask = e.token_mask;
    for (u32 m = 0u; m < 4u; ++m) {
        if ((mask & (1u << m)) != 0u)
            rows[c++] = m * top_k + u32(e.slot_indices[m]);
    }
    return c;
}

u32 compact_route(const int32_t* ids, u32 M, u32 top_k, u32 num_experts,
                  CompactRouteTable& table, u32& out_U) {
    if (ids == nullptr || M == 0u || M > 4u || top_k == 0u || top_k > 10u ||
        num_experts == 0u || M * top_k > kMaxRows)
        return kErrInvalidDim;
    for (u32 i = 0u; i < kMaxRows; ++i) table.entries[i] = RouteEntry{};
    u32 U = 0u, err = kErrNone;
    for (u32 q = 0u; q < M * top_k; ++q) {
        const int32_t eid = ids[q];
        if (eid == -1) continue;
        if (eid < -1 || u32(eid) >= num_experts) {
            err |= kErrRouteTable;
            continue;
        }
        u32 idx = U;
        for (u32 i = 0u; i < U; ++i)
            if (table.entries[i].expert_id == u16(eid)) {
                idx = i;
                break;
            }
        if (idx == U) {
            table.entries[U] = RouteEntry{};
            table.entries[U].expert_id = u16(eid);
            ++U;
        }
        const u32 m = q / top_k;
        const u32 sl = q % top_k;
        const u32 bit = 1u << m;
        if ((table.entries[idx].token_mask & bit) != 0u) {
            err |= kErrRouteTable;
            continue;
        }
        table.entries[idx].token_mask =
            u8(u32(table.entries[idx].token_mask) | bit);
        table.entries[idx].slot_indices[m] = u8(sl);
    }
    out_U = U;
    return err;
}

// ---------------- Effective masks and materialization ----------------
u32 compute_masks(const Expert& e, const float* mid, const u32* rows, u32 C,
                  u32* masks_out) {
    const u32 G = e.G;
    for (u32 g = 0u; g < G; ++g) masks_out[g] = 0u;
    u32 unsafe = 0u;
    for (u32 g = 0u; g < G; ++g) {
        u32 word = e.force_mask[g];
        const u32 kbase = g << 5u;
        for (u32 j = 0u; j < 32u; ++j) {
            const u32 k = kbase + j;
            const u32 safe_field = e.safe_min_exp[size_t(g) * 32u + j];
            bool act = ((word >> j) & 1u) != 0u;
            bool uns = false;
            for (u32 t = 0u; t < C; ++t) {
                const u32 b = fbits(mid[size_t(rows[t]) * e.K + k]);
                if (is_zero_bits(b)) continue;
                act = true;
                const u32 ef = (b >> 23u) & 0xFFu;
                if (ef == 0u || ef == 255u || ef < safe_field) uns = true;
            }
            if (act) word |= (1u << j);
            if (uns) unsafe |= (1u << j);
        }
        masks_out[g] = word;
    }
    if (unsafe != 0u)
        for (u32 g = 0u; g < G; ++g) masks_out[g] |= unsafe;
    return unsafe;
}

u32 compute_masks_zero_only(const Expert& e, const float* mid, const u32* rows,
                            u32 C, u32* masks_out) {
    for (u32 g = 0u; g < e.G; ++g) {
        u32 word = e.force_mask[g];
        const u32 kbase = g << 5u;
        for (u32 j = 0u; j < 32u; ++j) {
            bool act = ((word >> j) & 1u) != 0u;
            for (u32 t = 0u; t < C && !act; ++t) {
                const u32 b = fbits(mid[size_t(rows[t]) * e.K + kbase + j]);
                if (!is_zero_bits(b)) act = true;
            }
            if (act) word |= (1u << j);
        }
        masks_out[g] = word;
    }
    return 0u;
}

void materialize_order(const u16* counts, u8* order) {
    u32 pair_cnt[16];
    u32 pair_id[16];
    for (u32 j = 0u; j < 16u; ++j) {
        pair_cnt[j] = u32(counts[j]) + u32(counts[j + 16u]);
        pair_id[j] = j;
    }
    for (u32 p = 0u; p < 16u; ++p) {
        u32 best = p;
        for (u32 q = p + 1u; q < 16u; ++q) {
            if (pair_cnt[q] > pair_cnt[best] ||
                (pair_cnt[q] == pair_cnt[best] && pair_id[q] < pair_id[best]))
                best = q;
        }
        if (best != p) {
            std::swap(pair_cnt[p], pair_cnt[best]);
            std::swap(pair_id[p], pair_id[best]);
        }
        const u32 slot = (p < 8u) ? (2u * p) : (31u - 2u * p);
        order[slot] = u8(pair_id[p]);
    }
}

void materialize_neuron(const u32* masks, u32 G, u32 j, u16& count, u8* list) {
    u32 cnt = 0u;
    const u32 bit = 1u << j;
    for (u32 g = 0u; g < G; ++g) {
        if ((masks[g] & bit) != 0u) list[cnt++] = u8(g);
    }
    count = u16(cnt);
}

void materialize_lists(const u32* masks, u32 G, u16* counts, u8* glists,
                       u8* order) {
    for (u32 j = 0u; j < 32u; ++j)
        materialize_neuron(masks, G, j, counts[j], glists + size_t(j) * G);
    materialize_order(counts, order);
}

struct SchedulePayload {
    bool valid = false;
    u32 layer = 0u, expert = 0u, G = 0u;
    u64 epoch = 0u, version = 0u;
    std::vector<u32> masks;
    std::vector<u16> counts;
    std::vector<u8> glists;
    std::array<u8, 16> order{};

    void resize(u32 G_) {
        G = G_;
        masks.assign(G, 0u);
        counts.assign(32u, 0u);
        glists.assign(size_t(32u) * G, 0u);
        order.fill(0u);
    }
};

u64 payload_hash(const SchedulePayload& p) {
    u64 h = 1469598103934665603ull;
    auto mix = [&](u8 b) {
        h ^= b;
        h *= 1099511628211ull;
    };
    for (u32 x : p.masks)
        for (int k = 0; k < 4; ++k) mix(u8((x >> (8 * k)) & 0xFFu));
    for (u16 x : p.counts)
        for (int k = 0; k < 2; ++k) mix(u8((x >> (8 * k)) & 0xFFu));
    for (u8 b : p.glists) mix(b);
    for (u8 b : p.order) mix(b);
    return h;
}

// ---------------- Blocked active-group bitset (neuron-major) ----------------
constexpr u32 kMaxW64 = kMaxG / 64u;  // 4 words = 256 bits, 128-bit aligned
struct BlockedNM {
    u64 bits[32][kMaxW64]{};
    u32 words = 0u;  // even count: 2 for G<=128, 4 for G<=256
    void build(const u32* masks, u32 G) {
        std::memset(bits, 0, sizeof(bits));
        words = (G + 63u) / 64u;
        words = (words + 1u) & ~1u;
        for (u32 g = 0u; g < G; ++g) {
            u32 word = masks[g];
            const u32 wi = g >> 6u;
            const u64 bit = 1ull << (g & 63u);
            while (word != 0u) {
                const u32 j = u32(__builtin_ctz(word));
                bits[j][wi] |= bit;
                word &= word - 1u;
            }
        }
    }
};

// ---------------- Exact W2 consumer ----------------
enum : int {
    kModeDense = 0,
    kModeGlist = 1,
    kModeBlockGM = 2,
    kModeBlockNM = 3,
    kModeWeightBlock = 4,
};

template <int MODE, u32 B>
u32 consume_entry(const Expert& e, const float* mid, const u32* rows, u32 C,
                  const SchedulePayload* sched, const u32* masks,
                  const BlockedNM* nm, float* out) {
    static_assert(MODE >= 0 && MODE <= 4, "mode");
    const u32 N = e.N, K = e.K, G = e.G;
    const u32 tiles = N / kTileRows;
    u32 err = kErrNone;
    u32 bg = 1u;
    if constexpr (MODE == kModeBlockGM || MODE == kModeBlockNM ||
                  MODE == kModeWeightBlock)
        bg = B / 32u;

    for (u32 t = 0u; t < C; ++t) {
        const u32 row = rows[t];
        const float* rowmid = mid + size_t(row) * K;
        for (u32 tile = 0u; tile < tiles; ++tile) {
            float chains[32][kTileRows];
            std::memset(chains, 0, sizeof(chains));
            auto apply = [&](u32 g, u32 j) {
                const float x = rowmid[(g << 5u) + j];
                if (!is_finite_f32(x)) err |= kErrNonFiniteInput;
                const u8* nb = e.nibbles.data() + nibble_offset(e, g, tile, j);
                const u8* scp = e.scales.data() + size_t(g) * N +
                                size_t(tile) * kTileRows;
                float* ch = chains[j];
                for (u32 r = 0u; r < kTileRows; ++r) {
                    const u8 byte = nb[r >> 1u];
                    const u8 nib = (r & 1u) ? u8((byte >> 4u) & 0x0Fu)
                                            : u8(byte & 0x0Fu);
                    const u8 sc = scp[r];
                    const float w = g_wt.v[sc][nib];
                    if (sc == 0xFFu) err |= kErrScaleNaN;
                    if (sc != 0xFFu && !is_finite_f32(w))
                        err |= kErrNonFiniteCompute;
                    ch[r] = fmaf(w, x, ch[r]);
                }
            };

            if constexpr (MODE == kModeDense) {
                for (u32 g = 0u; g < G; ++g)
                    for (u32 j = 0u; j < 32u; ++j) apply(g, j);
            } else if constexpr (MODE == kModeGlist) {
                for (u32 j = 0u; j < 32u; ++j) {
                    const u16 cnt = sched->counts[j];
                    const u8* list = sched->glists.data() + size_t(j) * G;
                    for (u32 i = 0u; i < cnt; ++i) apply(u32(list[i]), j);
                }
            } else if constexpr (MODE == kModeBlockGM) {
                for (u32 j = 0u; j < 32u; ++j) {
                    const u32 bit = 1u << j;
                    for (u32 g0 = 0u; g0 < G; g0 += bg) {
                        const u32 qmax = std::min(bg, G - g0);
                        u32 any = 0u;
                        for (u32 q = 0u; q < qmax; ++q) any |= masks[g0 + q];
                        if (any == 0u) continue;
                        for (u32 q = 0u; q < qmax; ++q) {
                            const u32 g = g0 + q;
                            if ((masks[g] & bit) != 0u) apply(g, j);
                        }
                    }
                }
            } else if constexpr (MODE == kModeBlockNM) {
                for (u32 j = 0u; j < 32u; ++j) {
                    const u64* bits = nm->bits[j];
                    if constexpr (B == 32u) {
                        const u32 wc = nm->words * 2u;
                        for (u32 wi = 0u; wi < wc; ++wi) {
                            const u64 v = bits[wi >> 1u];
                            u32 sub = (wi & 1u) ? u32(v >> 32u) : u32(v);
                            while (sub != 0u) {
                                const u32 b = u32(__builtin_ctz(sub));
                                sub &= sub - 1u;
                                apply((wi << 5u) + b, j);
                            }
                        }
                    } else if constexpr (B == 64u) {
                        for (u32 wi = 0u; wi < nm->words; ++wi) {
                            u64 v = bits[wi];
                            while (v != 0u) {
                                const u32 b = u32(__builtin_ctzll(v));
                                v &= v - 1u;
                                apply((wi << 6u) + b, j);
                            }
                        }
                    } else if constexpr (B == 128u) {
                        for (u32 wi = 0u; wi < nm->words; wi += 2u) {
                            u64 v0 = bits[wi];
                            u64 v1 = bits[wi + 1u];
                            if ((v0 | v1) == 0ull) continue;
                            while (v0 != 0ull) {
                                const u32 b = u32(__builtin_ctzll(v0));
                                v0 &= v0 - 1ull;
                                apply((wi << 6u) + b, j);
                            }
                            while (v1 != 0ull) {
                                const u32 b = u32(__builtin_ctzll(v1));
                                v1 &= v1 - 1ull;
                                apply(((wi + 1u) << 6u) + b, j);
                            }
                        }
                    }
                }
            } else if constexpr (MODE == kModeWeightBlock) {
                for (u32 g0 = 0u; g0 < G; g0 += bg) {
                    const u32 qmax = std::min(bg, G - g0);
                    u32 any = 0u;
                    for (u32 q = 0u; q < qmax; ++q) any |= masks[g0 + q];
                    if (any == 0u) continue;
                    for (u32 q = 0u; q < qmax; ++q) {
                        const u32 g = g0 + q;
                        for (u32 j = 0u; j < 32u; ++j) apply(g, j);
                    }
                }
            }

            for (u32 r = 0u; r < kTileRows; ++r) {
                float a[32];
                for (u32 j = 0u; j < 32u; ++j) a[j] = chains[j][r];
                for (u32 step = 16u; step > 0u; step >>= 1u) {
                    for (u32 j = 0u; j < step; ++j)
                        a[j] = a[j] + a[j + step];
                }
                const float total = a[0];
                if (!is_finite_f32(total)) err |= kErrNonFiniteCompute;
                out[size_t(row) * N + size_t(tile) * kTileRows + r] = total;
            }
        }
    }
    return err;
}

// Proposed fallback: masks emitted while writing W1 activations (classification
// charged; host model still reads mid because registers are not modeled).
void producer_emit_masks(const Expert& e, const float* mid, const u32* rows,
                         u32 C, u32* masks_out) {
    (void)compute_masks(e, mid, rows, C, masks_out);
}

// ---------------- Per-user schedule cache ----------------
enum class CancelStage { None = 0, AfterScan = 1, AfterDelta = 2, MidRebuild = 3, BeforeCommit = 4 };

struct CacheStats {
    u64 calls = 0u;
    u64 full_hits = 0u;
    u64 partial_hits = 0u;
    u64 misses = 0u;
    u64 commits = 0u;
    u64 cancelled = 0u;
    u64 changed_neurons = 0u;
    u64 evictions = 0u;
    u64 invalidations = 0u;
};

struct CacheResult {
    SchedulePayload* payload = nullptr;
    bool full_hit = false;
    bool partial_hit = false;
    bool cancelled = false;
    u32 changed_neurons = 0u;
};

struct CacheBucket {
    SchedulePayload buf[2];
    int active = -1;
};

struct UserCache {
    u32 G = 0u;
    u32 nbuckets = 0u;
    u64 epoch = 1u;
    u64 version = 0u;  // layout/weight metadata version; keyed entries include epoch
    std::vector<CacheBucket> table;
    CacheStats stats;

    UserCache(u32 G_, u32 nbuckets_) : G(G_), nbuckets(nbuckets_) {
        table.resize(nbuckets);
        for (auto& b : table) {
            b.buf[0].resize(G);
            b.buf[1].resize(G);
        }
    }

    u32 bucket_index(u32 layer, u32 expert) const {
        u64 x = (u64(layer) << 32u) ^ (u64(expert) * 0x9E3779B97F4A7C15ull);
        x ^= x >> 33u;
        x *= 0xFF51AFD7ED558CCDull;
        x ^= x >> 33u;
        return u32(x & (nbuckets - 1u));
    }

    static u32 popcount32(u32 x) { return u32(__builtin_popcount(x)); }

    CacheResult get_or_build(u32 layer, u32 expert, const u32* new_masks,
                             CancelStage cancel = CancelStage::None) {
        CacheResult res;
        stats.calls++;
        CacheBucket& b = table[bucket_index(layer, expert)];
        SchedulePayload* old = (b.active >= 0) ? &b.buf[b.active] : nullptr;
        const bool key_match = old != nullptr && old->valid &&
                               old->layer == layer && old->expert == expert &&
                               old->G == G && old->epoch == epoch &&
                               old->version == version;
        u32 changed = 0xFFFFFFFFu;
        bool reuse_old = false;
        if (key_match) {
            changed = 0u;
            for (u32 g = 0u; g < G; ++g)
                changed |= old->masks[g] ^ new_masks[g];
            if (changed == 0u) {
                stats.full_hits++;
                res.payload = old;
                res.full_hit = true;
                return res;
            }
            reuse_old = true;
            stats.partial_hits++;
            stats.changed_neurons += popcount32(changed);
        } else {
            stats.misses++;
            stats.changed_neurons += 32u;
        }
        if (cancel == CancelStage::AfterScan) {
            stats.cancelled++;
            res.cancelled = true;
            return res;
        }
        const int dst_idx = (b.active == 0) ? 1 : 0;
        SchedulePayload* dst = &b.buf[dst_idx];
        std::memcpy(dst->masks.data(), new_masks, size_t(G) * sizeof(u32));
        if (cancel == CancelStage::AfterDelta) {
            stats.cancelled++;
            res.cancelled = true;
            return res;
        }
        if (reuse_old) {
            for (u32 j = 0u; j < 32u; ++j) {
                if (cancel == CancelStage::MidRebuild && j == 16u) {
                    stats.cancelled++;
                    res.cancelled = true;
                    return res;
                }
                if (((changed >> j) & 1u) == 0u) {
                    dst->counts[j] = old->counts[j];
                    std::memcpy(dst->glists.data() + size_t(j) * G,
                                old->glists.data() + size_t(j) * G, G);
                } else {
                    materialize_neuron(new_masks, G, j, dst->counts[j],
                                       dst->glists.data() + size_t(j) * G);
                }
            }
        } else {
            for (u32 j = 0u; j < 32u; ++j) {
                if (cancel == CancelStage::MidRebuild && j == 16u) {
                    stats.cancelled++;
                    res.cancelled = true;
                    return res;
                }
                materialize_neuron(new_masks, G, j, dst->counts[j],
                                   dst->glists.data() + size_t(j) * G);
            }
        }
        materialize_order(dst->counts.data(), dst->order.data());
        if (cancel == CancelStage::BeforeCommit) {
            stats.cancelled++;
            res.cancelled = true;
            return res;
        }
        dst->valid = true;
        dst->layer = layer;
        dst->expert = expert;
        dst->G = G;
        dst->epoch = epoch;
        dst->version = version;
        if (old != nullptr && !key_match) stats.evictions++;
        b.active = dst_idx;
        stats.commits++;
        res.payload = dst;
        res.partial_hit = reuse_old;
        res.changed_neurons = (changed == 0xFFFFFFFFu) ? 32u : popcount32(changed);
        return res;
    }

    void invalidate_all() {
        stats.invalidations++;
        epoch++;
        for (auto& b : table) b.active = -1;
    }

    void invalidate_layer(u32 layer) {
        stats.invalidations++;
        for (auto& b : table) {
            if (b.active >= 0 && b.buf[b.active].layer == layer) b.active = -1;
        }
    }

    void scrub_all() {
        stats.invalidations++;
        for (auto& b : table) {
            b.active = -1;
            for (int k = 0; k < 2; ++k) {
                std::fill(b.buf[k].masks.begin(), b.buf[k].masks.end(), 0u);
                std::fill(b.buf[k].counts.begin(), b.buf[k].counts.end(), 0u);
                std::fill(b.buf[k].glists.begin(), b.buf[k].glists.end(), 0u);
                b.buf[k].order.fill(0u);
                b.buf[k].valid = false;
            }
        }
    }

    size_t persistent_bytes() const {
        const size_t per_buf = G * sizeof(u32) + 32u * sizeof(u16) +
                               size_t(32u) * G * sizeof(u8) + 16u;
        return table.size() * 2u * per_buf;
    }
};

// Naive negative control: caches by zero/nonzero mask only, ignoring unsafe
// exponent escalation. Invalid on changed magnitudes.
struct NaiveZeroMaskCache {
    Expert ref;
    bool have = false;
    std::vector<u32> zero_masks;
    SchedulePayload payload;

    explicit NaiveZeroMaskCache(const Expert& e) : ref(e) {
        zero_masks.resize(e.G);
        payload.resize(e.G);
    }
    SchedulePayload* get(const float* mid, const u32* rows, u32 C) {
        std::vector<u32> now(zero_masks.size());
        compute_masks_zero_only(ref, mid, rows, C, now.data());
        if (have && now == zero_masks) return &payload;
        compute_masks_zero_only(ref, mid, rows, C, payload.masks.data());
        materialize_lists(payload.masks.data(), ref.G, payload.counts.data(),
                          payload.glists.data(), payload.order.data());
        zero_masks = now;
        have = true;
        return &payload;
    }
};

}  // namespace d11

#include "d11_tests.inc"
#include "d11_bench.inc"

int main() {
    using namespace d11;
    fill_weight_table();
    int failures = run_tests();
    if (failures == 0) run_benchmarks();
    std::printf("\n%s failures=%d\n", failures ? "RESULT: FAIL" : "RESULT: PASS",
                failures);
    return failures ? 1 : 0;
}
