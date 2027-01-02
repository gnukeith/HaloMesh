// Routed U2 W2 BM64 (grouped_project<false,false,64,Panel::padded>) LDS cut
// specification, bank/lifetime checker, bit-exact CPU oracle and harness-logic
// model. Pure C++20, no HIP headers.
//
// Stock: a[4]+weights[4] = 8 * 4,384 = 35,072 B -> 3 CTAs/WGP, 6 waves/SIMD.
// Cut:   a[3]+weights[3] = 6 * 4,352 = 26,112 B -> 5 CTAs/WGP, 10 waves/SIMD
//        (XOR 2*stage on row index and 8*stage on scale index replace the
//         32 B padding stagger; K=768 -> 8 K96 chunks, 15 vs 11 barriers).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace w2v2 {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;

// ---------------------------------------------------------------------------
// 1. Exact LDS layout mirrors + occupancy + bank invariants
// ---------------------------------------------------------------------------
constexpr unsigned kRows = 64;
constexpr unsigned kBn = 64;
constexpr unsigned kLoaders = 4;
constexpr unsigned kWorkers = 256;
constexpr unsigned kWarpsPerCta = kWorkers / 32; // 8
constexpr unsigned kDepthStock = 4;
constexpr unsigned kDepthCut = 3;
constexpr unsigned kSimdsPerWgp = 4;
constexpr unsigned kWgpLdsBytes = 128u * 1024u;
constexpr unsigned kLdsGranule = 512u;
constexpr unsigned kVgprsPerSimd = 1536u;
constexpr unsigned kVgprGranule = 24u;
// Compiled cand-c-v4b-cross/runtime-isa.log W2 BM64 U2 figures.
constexpr unsigned kStockVgpr = 130;
constexpr unsigned kStockSgpr = 44;
constexpr unsigned kStockWmma = 32;

struct alignas(16) Strip {
    u16 v[8];
};
static_assert(sizeof(Strip) == 16 && alignof(Strip) == 16);

inline constexpr unsigned strip_row(unsigned row, unsigned strip) { return row ^ (2u * strip); }
inline constexpr unsigned cut_row(unsigned row, unsigned strip, unsigned stage) {
    return strip_row(row, strip) ^ (2u * stage);
}
inline constexpr unsigned cut_scale(unsigned c, unsigned stage) { return c ^ (8u * stage); }
inline constexpr unsigned stock_scale(unsigned c, unsigned, unsigned) { return c; }

struct BfTile64 {
    Strip strip[4][kRows];
    void put_strip(unsigned r, unsigned j, const Strip &v) { strip[j][cut_row(r, j, 0)] = v; }
    void put(unsigned r, unsigned half, const u16 f[16]) {
        Strip lo{}, hi{};
        for (unsigned i = 0; i < 8; ++i) {
            lo.v[i] = f[i];
            hi.v[i] = f[8 + i];
        }
        strip[2 * half][strip_row(r, 2 * half)] = lo;
        strip[2 * half + 1][strip_row(r, 2 * half + 1)] = hi;
    }
    void get(unsigned r, unsigned half, u16 out[16]) const {
        unsigned j = 2 * half;
        const Strip &lo = strip[j][strip_row(r, j)];
        const Strip &hi = strip[j + 1][strip_row(r, j + 1)];
        for (unsigned i = 0; i < 8; ++i) {
            out[i] = lo.v[i];
            out[8 + i] = hi.v[i];
        }
    }
};
static_assert(sizeof(BfTile64) == 4096 && alignof(BfTile64) == 16);

// Cut staged access: identical to BfTile but XORs the stage index into the row.
inline void cut_put(BfTile64 &d, unsigned r, unsigned half, const u16 f[16], unsigned stage) {
    Strip lo{}, hi{};
    for (unsigned i = 0; i < 8; ++i) {
        lo.v[i] = f[i];
        hi.v[i] = f[8 + i];
    }
    d.strip[2 * half][cut_row(r, 2 * half, stage)] = lo;
    d.strip[2 * half + 1][cut_row(r, 2 * half + 1, stage)] = hi;
}
inline void cut_put_strip(BfTile64 &d, unsigned r, unsigned j, const Strip &v, unsigned stage) {
    d.strip[j][cut_row(r, j, stage)] = v;
}
inline void cut_get(const BfTile64 &d, unsigned r, unsigned half, unsigned stage, u16 out[16]) {
    unsigned j = 2 * half;
    const Strip &lo = d.strip[j][cut_row(r, j, stage)];
    const Strip &hi = d.strip[j + 1][cut_row(r, j + 1, stage)];
    for (unsigned i = 0; i < 8; ++i) {
        out[i] = lo.v[i];
        out[8 + i] = hi.v[i];
    }
}

struct alignas(16) StockAct {
    BfTile64 data;
    float scale[2][kRows / 2];
    u32 padding[8];
};
struct alignas(16) StockTile {
    BfTile64 data;
    float scale[kBn];
    u32 padding[32 / kLoaders];
};
struct alignas(16) CutAct {
    BfTile64 data;
    float scale[2][kRows / 2];
};
struct alignas(16) CutTile {
    BfTile64 data;
    float scale[kBn];
};
struct StockW2Shared {
    StockAct a[kDepthStock];
    StockTile weights[kDepthStock];
};
struct CutW2Shared {
    CutAct a[kDepthCut];
    CutTile weights[kDepthCut];
};
static_assert(sizeof(StockAct) == 4096 + 256 + 32 && sizeof(StockAct) == 4384);
static_assert(sizeof(StockTile) == 4384);
static_assert(sizeof(CutAct) == 4096 + 256 && sizeof(CutAct) == 4352);
static_assert(sizeof(CutTile) == 4352);
static_assert(sizeof(StockW2Shared) == 8u * 4384 && sizeof(StockW2Shared) == 35072);
static_assert(sizeof(CutW2Shared) == 6u * 4352 && sizeof(CutW2Shared) == 26112);
static_assert(sizeof(CutW2Shared) % 128u == 0);

inline constexpr unsigned round_up(unsigned x, unsigned g) { return (x + g - 1) / g * g; }
inline constexpr unsigned lds_blocks(unsigned bytes) { return round_up(bytes, kLdsGranule); }
inline constexpr unsigned ctas_per_wgp_lds(unsigned bytes) {
    return kWgpLdsBytes / lds_blocks(bytes);
}
inline constexpr unsigned vgpr_waves_per_simd(unsigned v) {
    unsigned cap = kVgprsPerSimd / round_up(v, kVgprGranule);
    return cap < 16u ? cap : 16u;
}
inline constexpr unsigned ctas_per_wgp_vgpr(unsigned v) {
    return kSimdsPerWgp * vgpr_waves_per_simd(v) / kWarpsPerCta;
}
inline constexpr unsigned resident_ctas(unsigned lds, unsigned vgpr) {
    unsigned a = ctas_per_wgp_lds(lds), b = ctas_per_wgp_vgpr(vgpr);
    return a < b ? a : b;
}
inline constexpr unsigned waves_per_simd(unsigned ctas) {
    return ctas * kWarpsPerCta / kSimdsPerWgp;
}
constexpr unsigned kFiveCtaMaxLds = 26112;  // 51 * 512
constexpr unsigned kFourCtaMaxLds = 32768; // 64 * 512
constexpr unsigned kSixCtaMaxLds = 21504;  // 42 * 512
static_assert(ctas_per_wgp_lds(35072) == 3);
static_assert(ctas_per_wgp_lds(26112) == 5);
static_assert(ctas_per_wgp_lds(32768) == 4);
static_assert(ctas_per_wgp_lds(21504) == 6);
static_assert(ctas_per_wgp_lds(26113) == 4);
static_assert(vgpr_waves_per_simd(130) == 10 && ctas_per_wgp_vgpr(130) == 5);
static_assert(vgpr_waves_per_simd(144) == 10 && vgpr_waves_per_simd(145) == 9);
static_assert(vgpr_waves_per_simd(120) == 12 && vgpr_waves_per_simd(121) == 10);
static_assert(resident_ctas(sizeof(StockW2Shared), kStockVgpr) == 3);
static_assert(resident_ctas(sizeof(CutW2Shared), kStockVgpr) == 5);
static_assert(waves_per_simd(3) == 6 && waves_per_simd(5) == 10);
static_assert(sizeof(StockW2Shared) - kFourCtaMaxLds == 2304);
static_assert(sizeof(CutW2Shared) - kFiveCtaMaxLds == 0);

inline constexpr unsigned chunks(unsigned blocks, unsigned depth) {
    return blocks ? (blocks + depth - 1) / depth : 0;
}
// Every chunk has a post-stage barrier; every chunk after the first has a
// top barrier retiring the previous chunk's compute reads.
inline constexpr unsigned barriers(unsigned blocks, unsigned depth) {
    unsigned c = chunks(blocks, depth);
    return c ? 2 * c - 1 : 0;
}
static_assert(chunks(24, 4) == 6 && barriers(24, 4) == 11);
static_assert(chunks(24, 3) == 8 && barriers(24, 3) == 15);
static_assert(chunks(768 / 32, 3) == 8);

inline constexpr unsigned bank_of(unsigned addr) { return (addr / 4u) % 32u; }
inline constexpr unsigned group16(unsigned addr) { return (addr / 16u) % 8u; }

// Verify stock/cut bank profiles and that the XOR swizzle removes the 3-way
// weight staging conflict created by flattening the 32 B stage padding.
inline constexpr bool check_bank_invariants(const char **why = nullptr) {
    auto fail = [&](const char *m) {
        if (why) *why = m;
        return false;
    };
    if (sizeof(StockTile) % 128u != 32u) return fail("stock stride not 32 B mod 128");
    if (sizeof(CutTile) % 128u != 0u) return fail("cut stride not 0 mod 128");
    if (offsetof(CutW2Shared, weights) % 128u != 0u) return fail("cut weights base");
    // Weight staging: t/4 = column, t%4 = stage. Quarter = 8 lanes.
    auto weight_stage_max = [](bool cut, bool swizzle) {
        unsigned worst = 0;
        for (unsigned w = 0; w < 8; ++w)
            for (unsigned q = 0; q < 4; ++q) {
                unsigned g_hits[8] = {}, b_hits[32] = {};
                for (unsigned l = 0; l < 8; ++l) {
                    unsigned t = 32 * w + 8 * q + l;
                    unsigned c = t / 4, slot = t % 4;
                    if (cut && slot >= kDepthCut) continue;
                    unsigned stride = cut ? sizeof(CutTile) : sizeof(StockTile);
                    unsigned swz = (cut && swizzle) ? slot : 0;
                    unsigned addr_d = offsetof(CutW2Shared, weights) + slot * stride +
                                      offsetof(CutTile, data) +
                                      (0 * 64 + cut_row(c, 0, swz)) * 16u;
                    if (!cut)
                        addr_d = offsetof(StockW2Shared, weights) + slot * stride +
                                 offsetof(StockTile, data) +
                                 (0 * 64 + strip_row(c, 0)) * 16u;
                    ++g_hits[group16(addr_d)];
                    unsigned scale_idx = cut && swizzle ? cut_scale(c, slot) : c;
                    unsigned addr_s = offsetof(CutW2Shared, weights) + slot * stride +
                                      offsetof(CutTile, scale) + scale_idx * 4u;
                    if (!cut)
                        addr_s = offsetof(StockW2Shared, weights) + slot * stride +
                                 offsetof(StockTile, scale) + c * 4u;
                    ++b_hits[bank_of(addr_s)];
                }
                for (unsigned k = 0; k < 8; ++k)
                    if (g_hits[k] > worst) worst = g_hits[k];
                for (unsigned k = 0; k < 32; ++k)
                    if (b_hits[k] > worst) worst = b_hits[k];
            }
        return worst;
    };
    if (weight_stage_max(false, false) != 1) return fail("stock weight staging");
    if (weight_stage_max(true, false) < 3) return fail("no-swizzle cut weight conflict not observed");
    if (weight_stage_max(true, true) != 1) return fail("cut swizzled weight staging");

    // Activation strip staging: all 32 threads per warp write one strip each.
    auto act_strip_ok = [&](bool cut, unsigned depth) {
        for (unsigned b = 0; b < depth; ++b)
            for (unsigned w = 0; w < 8; ++w)
                for (unsigned q = 0; q < 4; ++q) {
                    bool used[8] = {};
                    for (unsigned l = 0; l < 8; ++l) {
                        unsigned t = 32 * w + 8 * q + l;
                        unsigned row = t / 4, j = t % 4;
                        unsigned entry = cut ? cut_row(row, j, b) : strip_row(row, j);
                        unsigned stride = cut ? sizeof(CutAct) : sizeof(StockAct);
                        unsigned base = cut ? offsetof(CutW2Shared, a) : offsetof(StockW2Shared, a);
                        unsigned addr = base + b * stride + (j * 64 + entry) * 16u;
                        unsigned g = group16(addr);
                        if (used[g]) return false;
                        used[g] = true;
                    }
                }
        return true;
    };
    if (!act_strip_ok(false, 4) || !act_strip_ok(true, 3)) return fail("act strip staging");

    // Activation scale staging keeps the stock 2-way row-pair bank profile.
    auto act_scale_profile = [&](bool cut) {
        unsigned worst = 0;
        for (unsigned w = 0; w < 8; ++w) {
            unsigned hits[32] = {};
            for (unsigned l = 0; l < 8; ++l) {
                unsigned t = 32 * w + 4 * l; // strip == 0 threads
                unsigned row = t / 4;
                unsigned addr = cut ? offsetof(CutW2Shared, a) + offsetof(CutAct, scale) +
                                          ((row & 1) * 32 + (row >> 1)) * 4u
                                    : offsetof(StockW2Shared, a) + offsetof(StockAct, scale) +
                                          ((row & 1) * 32 + (row >> 1)) * 4u;
                ++hits[bank_of(addr)];
            }
            for (unsigned k = 0; k < 32; ++k)
                if (hits[k] > worst) worst = hits[k];
        }
        return worst;
    };
    if (act_scale_profile(false) != 2 || act_scale_profile(true) != 2)
        return fail("act scale bank profile");

    // Compute reads: 16 lanes read 16 distinct weight-scale banks and 8
    // consecutive rows read 8 distinct 16 B groups.
    for (unsigned b = 0; b < 3; ++b)
        for (unsigned wave = 0; wave < 8; ++wave) {
            unsigned bc = (wave % 2) * 32;
            unsigned hits[32] = {};
            for (unsigned lane = 0; lane < 16; ++lane) {
                ++hits[bank_of(offsetof(CutW2Shared, weights) + b * sizeof(CutTile) +
                               offsetof(CutTile, scale) + cut_scale(bc + lane, b) * 4u)];
            }
            unsigned nused = 0;
            for (unsigned k = 0; k < 32; ++k) {
                if (hits[k] > 1) return fail("cut weight scale read conflict");
                nused += hits[k] != 0;
            }
            if (nused != 16) return fail("cut weight scale read");
            unsigned base = (wave / 2) * 16;
            bool used[8] = {};
            for (unsigned l = 0; l < 8; ++l) {
                unsigned addr = offsetof(CutW2Shared, a) + b * sizeof(CutAct) +
                                (0 * 64 + cut_row(base + l, 0, b)) * 16u;
                unsigned g = group16(addr);
                if (used[g]) return fail("cut act get quarter");
                used[g] = true;
            }
        }
    return true;
}
static_assert(check_bank_invariants());

// ---------------------------------------------------------------------------
// 2. LDS lifetime / barrier checker
// ---------------------------------------------------------------------------
struct LdsSlot {
    const char *name;
    unsigned begin, end;
};
struct LdsViolation {
    int step;
    std::string rule, slot;
};
struct LdsLifetimeReport {
    std::vector<LdsViolation> violations;
    unsigned barriers = 0, writes = 0, reads = 0;
    bool ok() const { return violations.empty(); }
};

class LdsLifetimeChecker {
public:
    explicit LdsLifetimeChecker(std::vector<LdsSlot> slots) : slots_(std::move(slots)) {
        for (const auto &s : slots_)
            if (s.end > bytes_) bytes_ = s.end;
        written_.assign(bytes_, -1);
        read_.assign(bytes_, -1);
    }
    void write(unsigned slot, int step) {
        const auto &s = slot_at(slot);
        bool war = false, waw = false;
        for (unsigned i = s.begin; i < s.end; ++i) {
            war |= read_[i] == epoch_;
            waw |= written_[i] == epoch_;
        }
        if (war) record(step, "write-after-read without barrier", s.name);
        if (waw) record(step, "write-after-write without barrier", s.name);
        for (unsigned i = s.begin; i < s.end; ++i) written_[i] = epoch_;
        ++writes_;
    }
    void read(unsigned slot, int step) {
        const auto &s = slot_at(slot);
        bool before_write = false, before_barrier = false;
        for (unsigned i = s.begin; i < s.end; ++i) {
            if (written_[i] < 0) before_write = true;
            else if (written_[i] == epoch_) before_barrier = true;
        }
        if (before_write) record(step, "read-before-write", s.name);
        if (before_barrier) record(step, "read-before-barrier-after-write", s.name);
        for (unsigned i = s.begin; i < s.end; ++i) read_[i] = epoch_;
        ++reads_;
    }
    void barrier(int step) {
        (void)step;
        ++epoch_;
        ++barriers_;
    }
    LdsLifetimeReport report() const {
        LdsLifetimeReport r;
        r.violations = violations_;
        r.barriers = barriers_;
        r.writes = writes_;
        r.reads = reads_;
        return r;
    }

private:
    const LdsSlot &slot_at(unsigned s) const {
        static const LdsSlot bad{"<invalid>", 0, 0};
        return s < slots_.size() ? slots_[s] : bad;
    }
    void record(int step, const char *rule, const char *slot) {
        for (const auto &v : violations_)
            if (v.step == step && v.slot == slot && v.rule == rule) return;
        violations_.push_back({step, rule, slot});
    }
    std::vector<LdsSlot> slots_;
    unsigned bytes_ = 0;
    std::vector<int> written_, read_;
    int epoch_ = 0;
    unsigned barriers_ = 0, writes_ = 0, reads_ = 0;
    std::vector<LdsViolation> violations_;
};

inline std::vector<LdsSlot> stock_slots() {
    std::vector<LdsSlot> s;
    static const char *an[4] = {"a[0]", "a[1]", "a[2]", "a[3]"};
    static const char *wn[4] = {"weights[0]", "weights[1]", "weights[2]", "weights[3]"};
    for (unsigned b = 0; b < 4; ++b) {
        unsigned x = offsetof(StockW2Shared, a) + b * sizeof(StockAct);
        s.push_back({an[b], x, x + unsigned(sizeof(StockAct))});
    }
    for (unsigned b = 0; b < 4; ++b) {
        unsigned x = offsetof(StockW2Shared, weights) + b * sizeof(StockTile);
        s.push_back({wn[b], x, x + unsigned(sizeof(StockTile))});
    }
    return s;
}
inline std::vector<LdsSlot> cut_slots() {
    std::vector<LdsSlot> s;
    static const char *an[3] = {"a[0]", "a[1]", "a[2]"};
    static const char *wn[3] = {"weights[0]", "weights[1]", "weights[2]"};
    for (unsigned b = 0; b < 3; ++b) {
        unsigned x = offsetof(CutW2Shared, a) + b * sizeof(CutAct);
        s.push_back({an[b], x, x + unsigned(sizeof(CutAct))});
    }
    for (unsigned b = 0; b < 3; ++b) {
        unsigned x = offsetof(CutW2Shared, weights) + b * sizeof(CutTile);
        s.push_back({wn[b], x, x + unsigned(sizeof(CutTile))});
    }
    return s;
}

struct ScheduleOptions {
    bool cut = false;
    unsigned blocks = 24;
    bool drop_top = false;
    bool drop_stage = false;
};
// Slot ids: 0..depth-1 = a[b], depth..2*depth-1 = weights[b].
inline LdsLifetimeReport run_lifetime_schedule(const ScheduleOptions &o) {
    const unsigned depth = o.cut ? 3 : 4;
    LdsLifetimeChecker ck(o.cut ? cut_slots() : stock_slots());
    int step = 0;
    bool first = true;
    for (unsigned z = 0; z < o.blocks; z += depth) {
        if (!first && !o.drop_top) ck.barrier(step++);
        for (unsigned b = 0; b < depth; ++b) ck.write(depth + b, step++);
        for (unsigned b = 0; b < depth; ++b) ck.write(b, step++);
        if (!o.drop_stage) ck.barrier(step++);
        for (unsigned b = 0; b < depth && z + b < o.blocks; ++b) {
            ck.read(b, step++);
            ck.read(depth + b, step++);
        }
        first = false;
    }
    return ck.report();
}

// ---------------------------------------------------------------------------
// 3. Field-exact CPU primitives (mirror formats.hpp / packed.hpp / linear.hip)
// ---------------------------------------------------------------------------
constexpr u32 kHmOk = 0u, kHmInvalidArgument = 1u, kHmNonfinite = 3u;

inline u32 bits(float x) {
    u32 u;
    std::memcpy(&u, &x, 4);
    return u;
}
inline float real(u32 u) {
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}
inline float expand(u16 b) { return real(u32(b) << 16); }
inline u16 bf16(float f) {
    u32 u = bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return u16((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float scale_u8(u8 s) {
    if (s == 255) return real(0x7fc00000u);
    return real(s ? u32(s) << 23 : 0x00400000u);
}
inline float scale_ftz(u8 s) { return scale_u8(s); }
inline unsigned perm(unsigned hi, unsigned lo, unsigned mask) {
    unsigned out = 0;
    for (int j = 0; j < 32; j += 8) {
        unsigned i = (mask >> j) & 255u;
        if (i < 8) out |= (((i < 4 ? lo : hi) >> (8 * (i % 4))) & 255u) << j;
    }
    return out;
}
struct BfPairs {
    unsigned lo, hi;
};
template <bool Upper = false, bool IntegerDot = false>
inline BfPairs fp4_bf16(unsigned code) {
    unsigned u = perm(code >> 4, code, Upper ? 0x07030602u : 0x05010400u);
    unsigned mag = u & 0x07070707u;
    unsigned lo = perm(0xc0804000u, 0xc0800000u, mag);
    unsigned hi = perm(IntegerDot ? 0x45454545u : 0x40404040u,
                       IntegerDot ? 0x44444400u : 0x3f3f3f00u, mag) |
                  ((u & 0x08080808u) << 4);
    return {perm(hi, lo, 0x05010400u), perm(hi, lo, 0x07030602u)};
}
inline void decode_fp4_integer_8(const u8 *bytes8, u16 out[16]) {
    u32 x, y;
    std::memcpy(&x, bytes8, 4);
    std::memcpy(&y, bytes8 + 4, 4);
    BfPairs p[4] = {fp4_bf16<false, true>(x), fp4_bf16<true, true>(x),
                    fp4_bf16<false, true>(y), fp4_bf16<true, true>(y)};
    for (unsigned i = 0; i < 4; ++i) {
        out[4 * i + 0] = u16(p[i].lo & 0xffffu);
        out[4 * i + 1] = u16(p[i].lo >> 16);
        out[4 * i + 2] = u16(p[i].hi & 0xffffu);
        out[4 * i + 3] = u16(p[i].hi >> 16);
    }
}
inline u16 round_e4m3(float x) {
    float mag = std::fabs(x);
    unsigned exponent = bits(std::fmax(mag, 0x1p-6f)) & 0x7f800000u;
    float bias = real(exponent + (20u << 23));
    return u16((bits((mag + bias) - bias) | (bits(x) & 0x80000000u)) >> 16);
}
inline float activation_scale(float peak) {
    return real(u32(((bits(peak) + 0x1fffffu) & 0x7f800000u) - (8u << 23)));
}
inline float inverse_activation_scale(float s) { return real((254u << 23) - bits(s)); }
inline float mx_group_scale(float sx) { return sx * 0x1p-10f; }
inline void reject_k(u32 &err, u32 code = kHmNonfinite) {
    if (err == 0u) err = code;
}
struct ExceptionPatch {
    u32 mask, base;
};
struct U2ScalesView {
    const u32 *codes = nullptr;
    u32 lut = 0;
    const u32 *pages = nullptr;
    const ExceptionPatch *exceptions = nullptr;
    const u8 *values = nullptr;
};
// Mirrors packed.hpp patch()/unpack_scale2() field-exactly, including pages.
inline u8 unpack_scale2(const U2ScalesView &s, size_t i, u32 word) {
    unsigned code = word >> (2 * (i % 16)) & 3u;
    u8 raw = u8(s.lut >> (code * 8));
    if (!s.pages) return raw;
    const ExceptionPatch &e = s.exceptions[s.pages[i / 1024] + i / 32 % 32];
    unsigned bit = 1u << (i % 32);
    if (!(e.mask & bit)) return raw;
    size_t pos = size_t(e.base) + unsigned(__builtin_popcount(e.mask & (bit - 1)));
    return s.values[pos];
}
// store(out, HM_BF16, i, v, err): isfinite(v), bf16, exponent all-ones reject.
inline void store_bf16(u16 *out, size_t i, float v, u32 &err) {
    if (!std::isfinite(v)) reject_k(err);
    u16 b = bf16(v);
    if ((b & 0x7f80u) == 0x7f80u) reject_k(err);
    out[i] = b;
}

// ---------------------------------------------------------------------------
// 4. W2 BM64 problem + stock/cut CTA oracle
// ---------------------------------------------------------------------------
struct ExpertTile {
    u32 id = 0, begin = 0, rows = 0;
};
struct U2Matrix {
    std::vector<u8> data;   // [n*blocks*16]
    std::vector<u32> codes; // [(n*blocks+15)/16]
    u32 lut = 0;
    std::vector<u32> pages;
    std::vector<ExceptionPatch> exceptions;
    std::vector<u8> values;
    bool use_patches = false;
    U2ScalesView view() const {
        U2ScalesView s;
        s.codes = codes.data();
        s.lut = lut;
        if (use_patches) {
            s.pages = pages.data();
            s.exceptions = exceptions.data();
            s.values = values.data();
        }
        return s;
    }
};
struct W2Problem {
    unsigned hidden = 0; // reduction K, multiple of 32
    unsigned k = 0;      // output N
    unsigned blocks = 0; // hidden / 32
    unsigned out_rows = 0; // job slot row count (>= max job+1)
    std::vector<u16> mid;        // [rows*hidden], pos-indexed
    std::vector<float> mid_scale; // [rows*blocks], pos-indexed
    std::vector<u32> jobs;       // [rows] -> output slot row
    std::vector<ExpertTile> tiles;
    std::vector<U2Matrix> w2; // indexed by expert id
};
inline unsigned problem_rows(const W2Problem &p) {
    return p.hidden ? unsigned(p.mid.size() / p.hidden) : 0u;
}
struct WeightLoadHost {
    u8 data[16];
    u32 code;
};
struct ThreadAcc {
    float v[2][8];
};
struct CtaResult {
    u32 err = kHmOk;
    LdsLifetimeReport lifetime;
};
// Mutation modes: 0 exact; 1 reverse b order inside each chunk; 2 drop K32
// rint; 3 cut compute skips stage swizzle (wrong-layout sensitivity).
template <bool Cut, int Mutation = 0>
CtaResult simulate_cta_impl(const W2Problem &p, unsigned tile_index, unsigned start,
                            u16 *out, std::vector<float> *raw_acc = nullptr) {
    using SharedT = std::conditional_t<Cut, CutW2Shared, StockW2Shared>;
    constexpr unsigned depth = Cut ? kDepthCut : kDepthStock;
    SharedT shared{};
    CtaResult res;
    LdsLifetimeChecker checker(Cut ? cut_slots() : stock_slots());
    u32 &err = res.err;
    const ExpertTile tile = p.tiles.at(tile_index);
    const U2Matrix &mat = p.w2.at(tile.id);
    const U2ScalesView sv = mat.view();
    const unsigned n = p.k, blocks = p.blocks, rows = tile.rows;
    const unsigned rows_all = problem_rows(p);

    std::vector<WeightLoadHost> next_w(kWorkers); // 1 load per thread
    std::vector<ThreadAcc> acc(kWorkers);
    std::memset(acc.data(), 0, kWorkers * sizeof(ThreadAcc));
    std::vector<std::array<std::array<u16, 8>, depth>> next_x(kWorkers);
    std::vector<std::array<float, depth>> next_scale(kWorkers);

    int step = 0;
    auto fetch_w = [&](unsigned z, unsigned t) {
        unsigned c_local = t / 4, slot = t % 4;
        WeightLoadHost wl{};
        if ((!Cut || slot < depth) && start + c_local < n && z + slot < blocks) {
            size_t i = size_t(start + c_local) * blocks + z + slot;
            std::memcpy(wl.data, mat.data.data() + 16 * i, 16);
            wl.code = mat.codes[i / 16];
        }
        next_w[t] = wl;
    };
    auto load_activation = [&](unsigned z, unsigned t) {
        unsigned row = t / 4, strip = t % 4;
        size_t src = tile.begin + row;
        for (unsigned b = 0; b < depth; ++b) {
            bool valid = row < rows && z + b < blocks;
            next_x[t][b].fill(0);
            next_scale[t][b] = 0.f;
            if (valid) {
                size_t i = src * blocks + z + b;
                if (i < size_t(rows_all) * blocks) {
                    next_scale[t][b] = p.mid_scale.at(i);
                    for (unsigned j = 0; j < 8; ++j)
                        next_x[t][b][j] =
                            p.mid.at((src * blocks + z + b) * 32 + 8 * strip + j);
                }
            }
        }
    };
    auto stage_weight = [&](unsigned z, unsigned t) {
        unsigned c = t / 4, slot = t % 4;
        if (Cut && slot >= depth) return;
        WeightLoadHost v = next_w[t];
        if (start + c < n && z + slot < blocks) {
            size_t idx = size_t(start + c) * blocks + z + slot;
            v.code = unpack_scale2(sv, idx, v.code);
        }
        if (v.code == 255u) reject_k(err);
        float sw = scale_u8(u8(v.code));
        u16 f0[16], f1[16];
        decode_fp4_integer_8(v.data, f0);
        decode_fp4_integer_8(v.data + 8, f1);
        if constexpr (Cut) {
            shared.weights[slot].scale[cut_scale(c, slot)] = sw;
            cut_put(shared.weights[slot].data, c, 0, f0, slot);
            cut_put(shared.weights[slot].data, c, 1, f1, slot);
        } else {
            shared.weights[slot].scale[stock_scale(c, slot, slot)] = sw;
            Strip s0{}, s1{}, s2{}, s3{};
            for (unsigned i = 0; i < 8; ++i) {
                s0.v[i] = f0[i];
                s1.v[i] = f0[8 + i];
                s2.v[i] = f1[i];
                s3.v[i] = f1[8 + i];
            }
            shared.weights[slot].data.put_strip(c, 0, s0);
            shared.weights[slot].data.put_strip(c, 1, s1);
            shared.weights[slot].data.put_strip(c, 2, s2);
            shared.weights[slot].data.put_strip(c, 3, s3);
        }
    };
    auto stage_act = [&](unsigned t) {
        unsigned row = t / 4, strip = t % 4;
        for (unsigned b = 0; b < depth; ++b) {
            Strip s{};
            for (unsigned j = 0; j < 8; ++j) s.v[j] = next_x[t][b][j];
            if constexpr (Cut)
                cut_put_strip(shared.a[b].data, row, strip, s, b);
            else
                shared.a[b].data.put_strip(row, strip, s);
            if (!strip) shared.a[b].scale[row & 1][row >> 1] = next_scale[t][b];
        }
    };
    auto compute = [&](unsigned z, unsigned t) {
        unsigned lane = t % 16, half = (t / 16) % 2, wave = t / 32;
        unsigned base = (wave / 2) * 16, bc = (wave % 2) * 32;
        unsigned col = start + bc;
        if (base >= rows || col >= n) return;
        ThreadAcc &ra = acc[t];
        for (unsigned bi = 0; bi < depth; ++bi) {
            unsigned b = (Mutation == 1) ? (depth - 1 - bi) : bi;
            if (z + b >= blocks) {
                if (Mutation == 1) continue;
                break;
            }
            // B fragments are independent of output row d; load once per block.
            unsigned c0 = bc + lane, c1 = bc + 16 + lane;
            float sw0, sw1;
            u16 w0lo[16], w0hi[16], w1lo[16], w1hi[16];
            if constexpr (Cut) {
                cut_get(shared.weights[b].data, c0, 0, b, w0lo);
                cut_get(shared.weights[b].data, c0, 1, b, w0hi);
                cut_get(shared.weights[b].data, c1, 0, b, w1lo);
                cut_get(shared.weights[b].data, c1, 1, b, w1hi);
                if constexpr (Mutation == 3) {
                    sw0 = shared.weights[b].scale[c0];
                    sw1 = shared.weights[b].scale[c1];
                } else {
                    sw0 = shared.weights[b].scale[cut_scale(c0, b)];
                    sw1 = shared.weights[b].scale[cut_scale(c1, b)];
                }
            } else {
                shared.weights[b].data.get(c0, 0, w0lo);
                shared.weights[b].data.get(c0, 1, w0hi);
                shared.weights[b].data.get(c1, 0, w1lo);
                shared.weights[b].data.get(c1, 1, w1hi);
                sw0 = shared.weights[b].scale[stock_scale(c0, b, b)];
                sw1 = shared.weights[b].scale[stock_scale(c1, b, b)];
            }
            for (unsigned d = 0; d < 8; ++d) {
                unsigned r = base + 2 * d + half;
                u16 lo[16], hi[16];
                if constexpr (Cut) {
                    if constexpr (Mutation == 3) {
                        shared.a[b].data.get(r, 0, lo);
                        shared.a[b].data.get(r, 1, hi);
                    } else {
                        cut_get(shared.a[b].data, r, 0, b, lo);
                        cut_get(shared.a[b].data, r, 1, b, hi);
                    }
                } else {
                    shared.a[b].data.get(r, 0, lo);
                    shared.a[b].data.get(r, 1, hi);
                }
                float sx = shared.a[b].scale[half][(base >> 1) + d];
                float p0 = 0.f, p1 = 0.f;
                for (unsigned kk = 0; kk < 16; ++kk) {
                    p0 = std::fma(expand(lo[kk]), expand(w0lo[kk]), p0);
                    p1 = std::fma(expand(lo[kk]), expand(w1lo[kk]), p1);
                }
                for (unsigned kk = 0; kk < 16; ++kk) {
                    p0 = std::fma(expand(hi[kk]), expand(w0hi[kk]), p0);
                    p1 = std::fma(expand(hi[kk]), expand(w1hi[kk]), p1);
                }
                if constexpr (Mutation != 2) {
                    p0 = __builtin_rintf(p0);
                    p1 = __builtin_rintf(p1);
                }
                float s0 = p0 * sx, s1 = p1 * sx;
                ra.v[0][d] = std::fma(s0, sw0, ra.v[0][d]);
                ra.v[1][d] = std::fma(s1, sw1, ra.v[1][d]);
            }
        }
    };

    for (unsigned t = 0; t < kWorkers; ++t) fetch_w(0, t);
    for (unsigned z = 0; z < blocks; z += depth) {
        for (unsigned t = 0; t < kWorkers; ++t) load_activation(z, t);
        if (z) checker.barrier(step++);
        for (unsigned t = 0; t < kWorkers; ++t) stage_weight(z, t);
        for (unsigned b = 0; b < depth; ++b) checker.write(depth + b, step++);
        for (unsigned t = 0; t < kWorkers; ++t) stage_act(t);
        for (unsigned b = 0; b < depth; ++b) checker.write(b, step++);
        checker.barrier(step++);
        if (z + depth < blocks) {
            for (unsigned t = 0; t < kWorkers; ++t) fetch_w(z + depth, t);
        }
        bool any_active = false;
        for (unsigned wave = 0; wave < 8; ++wave) {
            unsigned base = (wave / 2) * 16;
            unsigned col = start + (wave % 2) * 32;
            if (base < rows && col < n) any_active = true;
        }
        if (any_active)
            for (unsigned b = 0; b < depth && z + b < blocks; ++b) {
                checker.read(b, step++);
                checker.read(depth + b, step++);
            }
        for (unsigned t = 0; t < kWorkers; ++t) compute(z, t);
    }
    if (raw_acc) {
        raw_acc->assign(kWorkers * 2 * 8, 0.f);
        for (unsigned t = 0; t < kWorkers; ++t)
            for (unsigned j = 0; j < 2; ++j)
                for (unsigned d = 0; d < 8; ++d)
                    (*raw_acc)[(t * 2 + j) * 8 + d] = acc[t].v[j][d];
    }
    for (unsigned wave = 0; wave < 8; ++wave) {
        unsigned base = (wave / 2) * 16, bc = (wave % 2) * 32;
        unsigned col = start + bc;
        if (col >= n) continue;
        for (unsigned half = 0; half < 2; ++half)
            for (unsigned d = 0; d < 8; ++d) {
                unsigned r = base + 2 * d + half;
                if (r >= rows) continue;
                unsigned pos = tile.begin + r;
                unsigned slot = p.jobs.at(pos);
                for (unsigned lane = 0; lane < 16; ++lane) {
                    const ThreadAcc &ra = acc[32 * wave + 16 * half + lane];
                    size_t row_base = size_t(slot) * n + col;
                    if (col + lane < n)
                        store_bf16(out, row_base + lane, ra.v[0][d], err);
                    if (col + 16 + lane < n)
                        store_bf16(out, row_base + 16 + lane, ra.v[1][d], err);
                }
            }
    }
    res.lifetime = checker.report();
    return res;
}

struct CtaParity {
    bool raw_ok = false, parity_ok = false, poison_ok = false, lifetime_ok = false;
    bool error_ok = false;
    u32 err_stock = 0, err_cut = 0;
    size_t bytes_checked = 0, poison_stock = 0, poison_cut = 0;
    size_t first_diff = size_t(-1);
    std::string lifetime_detail;
};

// Compare one CTA: stock output poisoned 0xA5, cut 0x5A. Compares the written
// slots/cols plus verifies untouched bytes kept the per-arm poison.
inline CtaParity compare_cta(const W2Problem &p, unsigned tile_index, unsigned start) {
    CtaParity out;
    const size_t total = size_t(p.out_rows) * p.k;
    std::vector<u16> a(total, 0xa5a5u), b(total, 0x5a5au);
    std::vector<float> ra, rb;
    CtaResult res_a = simulate_cta_impl<false>(p, tile_index, start, a.data(), &ra);
    CtaResult res_b = simulate_cta_impl<true>(p, tile_index, start, b.data(), &rb);
    out.raw_ok = (ra.size() == rb.size()) &&
                 (std::memcmp(ra.data(), rb.data(), ra.size() * 4) == 0);
    const ExpertTile tile = p.tiles[tile_index];
    bool written_ok = true, unwritten_ok = true;
    size_t checked = 0;
    for (unsigned r = 0; r < tile.rows; ++r) {
        size_t base = size_t(p.jobs[tile.begin + r]) * p.k + start;
        for (unsigned c = 0; c < kBn && start + c < p.k; ++c) {
            u16 x = a[base + c], y = b[base + c];
            ++checked;
            if (x != y) {
                if (out.first_diff == size_t(-1)) out.first_diff = base + c;
                written_ok = false;
            }
        }
    }
    // Untouched cells must remain their own poison; check a sample-free full scan
    // over rows other than written cols by marking expected coverage span.
    // Full scan cheap for small oracle buffers.
    std::vector<u8> touched(total, 0);
    for (unsigned r = 0; r < tile.rows; ++r) {
        size_t base = size_t(p.jobs[tile.begin + r]) * p.k + start;
        for (unsigned c = 0; c < kBn && start + c < p.k; ++c) touched[base + c] = 1;
    }
    for (size_t i = 0; i < total; ++i) {
        if (touched[i]) continue;
        if (a[i] != 0xa5a5u || b[i] != 0x5a5au) unwritten_ok = false;
    }
    size_t ps = 0, pc = 0;
    for (size_t i = 0; i < total; ++i) {
        if (touched[i]) {
            if (a[i] == 0xa5a5u) ++ps;
            if (b[i] == 0x5a5au) ++pc;
        }
    }
    out.poison_stock = ps;
    out.poison_cut = pc;
    out.poison_ok = unwritten_ok && ps == 0 && pc == 0;
    out.parity_ok = written_ok && out.raw_ok && out.poison_ok;
    out.error_ok = res_a.err == res_b.err;
    out.err_stock = res_a.err;
    out.err_cut = res_b.err;
    out.lifetime_ok = res_a.lifetime.ok() && res_b.lifetime.ok();
    out.bytes_checked = checked * 2 + ra.size() * 4;
    if (!out.lifetime_ok) {
        for (const auto &v : res_a.lifetime.violations)
            out.lifetime_detail += "stock:" + v.rule + ":" + v.slot + ";";
        for (const auto &v : res_b.lifetime.violations)
            out.lifetime_detail += "cut:" + v.rule + ":" + v.slot + ";";
    }
    return out;
}

// Run every tile and column CTA over one shared output buffer (A=0xA5,
// B=0x5A), verifying full 0-ULP equality and zero surviving sentinel words.
struct ProblemParity {
    bool parity_ok = true, raw_ok = true, lifetime_ok = true, error_ok = true;
    bool poison_ok = true;
    size_t bytes_checked = 0, poison_remaining = 0;
    size_t first_diff = size_t(-1);
    u32 err_stock = 0, err_cut = 0;
};
inline ProblemParity compare_problem(const W2Problem &p, bool with_raw = false) {
    ProblemParity out;
    const size_t total = size_t(p.out_rows) * p.k;
    std::vector<u16> a(total, 0xa5a5u), b(total, 0x5a5au);
    for (unsigned ti = 0; ti < p.tiles.size(); ++ti) {
        for (unsigned start = 0; start < p.k; start += kBn) {
            std::vector<float> ra, rb;
            CtaResult res_a = simulate_cta_impl<false>(p, ti, start, a.data(),
                                                       with_raw ? &ra : nullptr);
            CtaResult res_b = simulate_cta_impl<true>(p, ti, start, b.data(),
                                                      with_raw ? &rb : nullptr);
            if (with_raw &&
                (ra.size() != rb.size() ||
                 std::memcmp(ra.data(), rb.data(), ra.size() * 4) != 0))
                out.raw_ok = false;
            if (!res_a.lifetime.ok() || !res_b.lifetime.ok()) out.lifetime_ok = false;
            if (res_a.err != res_b.err) out.error_ok = false;
            // First-wins sticky error across CTAs (all rejects use code 3).
            if (out.err_stock == 0) out.err_stock = res_a.err;
            if (out.err_cut == 0) out.err_cut = res_b.err;
        }
    }
    if (std::memcmp(a.data(), b.data(), total * 2) != 0) {
        out.parity_ok = false;
        for (size_t i = 0; i < total; ++i) {
            if (a[i] != b[i]) {
                out.first_diff = i;
                break;
            }
        }
    }
    for (size_t i = 0; i < total; ++i) {
        if (a[i] == 0xa5a5u || b[i] == 0x5a5au) ++out.poison_remaining;
    }
    out.poison_ok = out.poison_remaining == 0;
    out.parity_ok = out.parity_ok && out.raw_ok && out.poison_ok && out.lifetime_ok &&
                    out.error_ok;
    out.bytes_checked = total * 2;
    return out;
}

// Mutation sensitivity: run cut with Mutation != 0 vs stock exact.
inline bool mutation_differs(const W2Problem &p, unsigned tile_index, unsigned start,
                             int mutation) {
    const size_t total = size_t(p.out_rows) * p.k;
    std::vector<u16> a(total, 0xa5a5u), b(total, 0xa5a5u);
    std::vector<float> ra, rb;
    (void)simulate_cta_impl<false, 0>(p, tile_index, start, a.data(), &ra);
    if (mutation == 1)
        (void)simulate_cta_impl<true, 1>(p, tile_index, start, b.data(), &rb);
    else if (mutation == 2)
        (void)simulate_cta_impl<true, 2>(p, tile_index, start, b.data(), &rb);
    else if (mutation == 3)
        (void)simulate_cta_impl<true, 3>(p, tile_index, start, b.data(), &rb);
    else
        return false;
    return std::memcmp(a.data(), b.data(), total * 2) != 0 ||
           std::memcmp(ra.data(), rb.data(), ra.size() * 4) != 0;
}

// ---------------------------------------------------------------------------
// 5. Host harness logic models (plan, budget, CLI, poison, sticky error)
// ---------------------------------------------------------------------------
constexpr size_t kMemLimitBytes = 240ull << 20;
constexpr unsigned kBenchK = 5120;      // p.k (output N)
constexpr unsigned kBenchH = 768;       // p.hidden (reduction K)
constexpr unsigned kBenchBlocks = 24;
constexpr unsigned kOutBatchRows = 4096;
constexpr unsigned kCompareChunkRows = 256;
constexpr size_t kArenaFillChunk = 1u << 20;
constexpr size_t kMatrixDataBytes = size_t(kBenchK) * kBenchBlocks * 16; // 1,966,080
constexpr size_t kMatrixCodeWords = (size_t(kBenchK) * kBenchBlocks + 15) / 16;
constexpr size_t kMatrixCodeBytes = kMatrixCodeWords * 4; // 30,720
constexpr size_t kExpertStride = kMatrixDataBytes + kMatrixCodeBytes; // 1,996,800
constexpr size_t kExpertStructBytes = 3 * (8 + 40); // hm_expert_u2 = 144
static_assert(kExpertStride == 1996800 && kExpertStructBytes == 144);

constexpr unsigned kBenchE = 384;

// Strict whole-token unsigned decimal parser: no sign, whitespace, trailing
// junk, or overflow; inclusive [lo, hi].
inline bool parse_u32_strict(const char *s, unsigned lo, unsigned hi, unsigned &out) {
    if (!s || !*s || lo > hi) return false;
    uint64_t v = 0;
    for (const char *p = s; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        v = v * 10 + unsigned(*p - '0');
        if (v > hi) return false;
    }
    if (v < lo || v > hi) return false;
    out = unsigned(v);
    return true;
}
struct CliOptions {
    unsigned reps = 10, warmup = 2, flush_mb = 64, arena_experts = 20;
    bool help = false;
};
// Mirrors w2_bm64_v2_bench's whole-token parser, duplicate rejection and
// bounds (reps 1..1000, warmup 0..100, flush 1..1024, arena 1..384).
inline bool parse_cli(int argc, const char *const *argv, CliOptions &o) {
    o = CliOptions{};
    bool sr = false, sw = false, sf = false, sa = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help") {
            o.help = true;
            return true;
        } else if (a == "--reps") {
            if (sr || i + 1 >= argc || !parse_u32_strict(argv[++i], 1, 1000, o.reps))
                return false;
            sr = true;
        } else if (a == "--warmup") {
            if (sw || i + 1 >= argc || !parse_u32_strict(argv[++i], 0, 100, o.warmup))
                return false;
            sw = true;
        } else if (a == "--flush-mb") {
            if (sf || i + 1 >= argc || !parse_u32_strict(argv[++i], 1, 1024, o.flush_mb))
                return false;
            sf = true;
        } else if (a == "--arena-experts") {
            if (sa || i + 1 >= argc ||
                !parse_u32_strict(argv[++i], 1, kBenchE, o.arena_experts))
                return false;
            sa = true;
        } else {
            return false;
        }
    }
    return true;
}

struct MemPlan {
    size_t arena_bytes = 0, table_bytes = 0, flush_bytes = 0, sink_bytes = 0, err_bytes = 0;
    size_t persistent = 0, persistent_peak = 0;
    size_t per_shape_out = 0, per_shape_max = 0;
    size_t out_host_bytes = 0, chunk_host_bytes = 0;
    size_t shape_peak = 0, peak = 0, slack = 0;
    bool fits = false;
};
struct ShapeAllocation {
    unsigned m = 0, rows = 0, tiles = 0, max_batch_rows = 0;
    size_t out = 0, mid = 0, mid_scale = 0, jobs = 0, tiles_bytes = 0, count = 4;
    size_t host_load = 0, shape_dev = 0, parity_host = 0, peak = 0;
};
inline ShapeAllocation shape_allocation(unsigned m, unsigned tiles, size_t persistent,
                                        unsigned hidden = kBenchH, unsigned k = kBenchK) {
    ShapeAllocation s;
    s.m = m;
    s.rows = 6u * m;
    s.tiles = tiles;
    s.out = size_t(kOutBatchRows) * k * 2;
    s.mid = size_t(s.rows) * hidden * 2;
    s.mid_scale = size_t(s.rows) * (hidden / 32) * 4;
    s.jobs = size_t(s.rows) * 4;
    s.tiles_bytes = size_t(tiles) * 12;
    s.shape_dev = s.out + s.mid + s.mid_scale + s.jobs + s.tiles_bytes + s.count;
    // Host load: jobs+tiles metadata + chunked mid/scale upload rows.
    s.host_load = s.jobs + s.tiles_bytes +
                  size_t(64) * hidden * 2 + size_t(64) * (hidden / 32) * 4;
    // Parity host: outA (max batch rows * N * 2) + chunkB (256 rows * N * 2).
    s.parity_host = size_t(kOutBatchRows) * k * 2 + size_t(kCompareChunkRows) * k * 2;
    s.peak = persistent + s.shape_dev +
             std::max(s.host_load, s.parity_host);
    return s;
}
inline MemPlan compute_mem_plan(unsigned arena_experts, unsigned flush_mb,
                                const std::vector<std::pair<unsigned, unsigned>> &ms_tiles) {
    MemPlan p;
    p.arena_bytes = size_t(arena_experts) * kExpertStride;
    p.table_bytes = size_t(kBenchE) * kExpertStructBytes;
    p.flush_bytes = size_t(flush_mb) << 20;
    p.sink_bytes = 256 * 4;
    p.err_bytes = 4;
    p.persistent = p.arena_bytes + p.table_bytes + p.flush_bytes + p.sink_bytes + p.err_bytes;
    // Init peak: arena+arena_fill_chunk; arena+table_host+table_dev; runtime.
    p.persistent_peak = std::max(p.persistent,
                                 std::max(p.arena_bytes + kArenaFillChunk,
                                          p.arena_bytes + p.table_bytes + p.table_bytes));
    p.out_host_bytes = size_t(kOutBatchRows) * kBenchK * 2;
    p.chunk_host_bytes = size_t(kCompareChunkRows) * kBenchK * 2;
    p.peak = p.persistent_peak;
    for (auto [m, tiles] : ms_tiles) {
        ShapeAllocation s = shape_allocation(m, tiles, p.persistent);
        if (s.peak > p.peak) p.peak = s.peak;
        p.shape_peak = std::max(p.shape_peak, s.peak);
    }
    p.slack = p.peak < kMemLimitBytes ? kMemLimitBytes - p.peak : 0;
    p.fits = p.peak < kMemLimitBytes;
    return p;
}

// Uniform reserve-before-allocate budget. Failures leave state unchanged.
struct TrackedBudget {
    size_t limit = kMemLimitBytes;
    size_t current = 0, peak = 0, allocations = 0;
    bool reserve(size_t bytes, const char *what = "") {
        (void)what;
        if (bytes == 0 || current + bytes >= limit) return false;
        current += bytes;
        if (current > peak) peak = current;
        ++allocations;
        return true;
    }
    bool release(size_t bytes) {
        if (bytes > current) return false;
        current -= bytes;
        return true;
    }
    bool leak() const { return current != 0; }
};

// Sticky first-wins device error word (atomicCAS(err, 0, code)).
struct StickyErr {
    u32 word = 0;
    void reject(u32 code) { reject_k(word, code); }
    void reset() { word = 0; }
    bool ok() const { return word == 0; }
};
// Hoist one reset before warmup; subsequent timed reps never clear the word.
struct StickyPhase {
    StickyErr err;
    void begin_shape() { err.reset(); }
    void run_rep() { /* kernel may reject into err */ }
};

inline size_t count_bf16_sentinel(const u16 *v, size_t count, u16 sentinel) {
    size_t n = 0;
    for (size_t i = 0; i < count; ++i)
        if (v[i] == sentinel) ++n;
    return n;
}
constexpr u16 kPoisonA = 0xa5a5u;
constexpr u16 kPoisonB = 0x5a5au;

} // namespace w2v2
