// W13 BM64 U2 LDS stage-reuse specification, aliasing invariant checker and
// CPU bit-exact reference oracle for grouped_project<true,false,64,padded>.
//
// Pure C++20. No HIP headers. Mirrors the layouts and arithmetic of
// kernels/hip/linear.hip, packed.hpp and formats.hpp from cand-c-v4b-cross.
//
// Target: reduce Routed U2 W13 BM64 static LDS from 52,608 B (2 CTAs/WGP on
// 128 KiB WGP LDS) to 35,072 B (3 CTAs/WGP = 6 waves/SIMD, +50% occupancy)
// by serializing the W1 and W3 projection phases over one shared depth-4
// weight panel, separated by barriers that retire every read before the next
// write. Bit-exactness argument: for each output element (q, column, row) the
// V2 schedule issues the same WMMA pair, K32 rint, activation-scale multiply
// and weight-scale FMA in the same K order as stock; only the interleaving of
// independent projection accumulators changes.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace w13v2 {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;

// ---------------------------------------------------------------------------
// 1. LDS layout mirrors (byte-exact with linear.hip / packed.hpp)
// ---------------------------------------------------------------------------

constexpr unsigned kRows = 64;
constexpr unsigned kBn = 64;
constexpr unsigned kDepth = 4;
constexpr unsigned kLoaders = 4;
constexpr unsigned kWorkers = 256; // grouped_threads<64, Panel::padded>
constexpr unsigned kWarpsPerCta = kWorkers / 32; // 8
constexpr unsigned kSimdsPerWgp = 4;
constexpr unsigned kWgpLdsBytes = 128u * 1024u;
constexpr unsigned kLdsGranuleBytes = 512u;
constexpr unsigned kVgprsPerSimd = 1536u;
constexpr unsigned kVgprGranule = 24u;
// Compiled resource figures from cand-c-v4b-cross/runtime-isa.log.
constexpr unsigned kStockW13Vgpr = 175;
constexpr unsigned kStockW13Sgpr = 62;
constexpr unsigned kStockW2Vgpr = 130;

struct alignas(16) Strip {
    u16 v[8]; // BfTile::Strip = unsigned short ext_vector_type(8), 16 B
};
static_assert(sizeof(Strip) == 16 && alignof(Strip) == 16);

// strip_row() rotates rows so eight lanes touch all 32 banks.
inline constexpr unsigned strip_row(unsigned row, unsigned strip) { return row ^ (2u * strip); }

struct BfTile64 {
    Strip strip[4][kRows];

    void put_strip(unsigned r, unsigned j, const Strip &v) { strip[j][strip_row(r, j)] = v; }

    // Mirrors BfTile::put(r, half, BfFragment f): Halves{lo, hi} where lo is
    // f[0..7] and hi is f[8..15].
    void put(unsigned r, unsigned half, const u16 f[16]) {
        Strip lo, hi;
        for (unsigned i = 0; i < 8; ++i) {
            lo.v[i] = f[i];
            hi.v[i] = f[8 + i];
        }
        put_strip(r, 2 * half, lo);
        put_strip(r, 2 * half + 1, hi);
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
static_assert(sizeof(BfTile64) == 4096);

// Mirrors grouped_tile's local ActTile (Layout == Panel::padded).
struct alignas(16) ActTile64 {
    BfTile64 data;
    float scale[2][kRows / 2];
    u32 padding[8];
};
static_assert(sizeof(ActTile64) == 4096 + 256 + 32);
static_assert(sizeof(ActTile64) == 4384);

// Mirrors Tile<64, 4> (Layout == Panel::padded).
struct alignas(16) Tile64 {
    BfTile64 data;
    float scale[kBn];
    u32 padding[32 / kLoaders];
    static unsigned scale_row(unsigned c, unsigned) { return c; }
};
static_assert(sizeof(Tile64) == 4384);

// Stock shared layout: __shared__ A a[4]; __shared__ W weights[2][4];
struct StockW13Shared {
    ActTile64 a[kDepth];
    Tile64 weights[2][kDepth];
};
// V2 shared layout: one depth-4 weight panel shared by W1 and W3 phases.
struct V2W13Shared {
    ActTile64 a[kDepth];
    Tile64 weights[1][kDepth];
};
// Routed W2 BM64 (single projection) has the same size as V2 W13.
struct StockW2Shared {
    ActTile64 a[kDepth];
    Tile64 weights[1][kDepth];
};

static_assert(sizeof(StockW13Shared) == 52608);
static_assert(sizeof(V2W13Shared) == 35072);
static_assert(sizeof(StockW2Shared) == 35072);
static_assert(sizeof(V2W13Shared) <= 43520);

// ---------------------------------------------------------------------------
// 2. Occupancy model (same formula as lab/a42-400k-gpu-prefill-bottleneck-map)
// ---------------------------------------------------------------------------

constexpr unsigned round_up(unsigned x, unsigned granule) {
    return (x + granule - 1) / granule * granule;
}
// LDS is allocated in 512 B granules; use the conservative rounding.
constexpr unsigned lds_bytes_rounded(unsigned bytes) { return round_up(bytes, kLdsGranuleBytes); }
constexpr unsigned ctas_per_wgp_lds(unsigned bytes) {
    return kWgpLdsBytes / lds_bytes_rounded(bytes);
}
// VGPR file is 1536 per SIMD, allocation granularity 24, cap 16 waves/SIMD.
constexpr unsigned vgpr_waves_per_simd(unsigned vgpr) {
    unsigned cap = kVgprsPerSimd / round_up(vgpr, kVgprGranule);
    return cap < 16u ? cap : 16u;
}
constexpr unsigned ctas_per_wgp_vgpr(unsigned vgpr) {
    return kSimdsPerWgp * vgpr_waves_per_simd(vgpr) / kWarpsPerCta;
}
constexpr unsigned resident_ctas(unsigned lds_bytes, unsigned vgpr) {
    unsigned a = ctas_per_wgp_lds(lds_bytes), b = ctas_per_wgp_vgpr(vgpr);
    return a < b ? a : b;
}
constexpr unsigned waves_per_simd(unsigned ctas) { return ctas * kWarpsPerCta / kSimdsPerWgp; }

static_assert(ctas_per_wgp_lds(sizeof(StockW13Shared)) == 2);
static_assert(ctas_per_wgp_lds(sizeof(V2W13Shared)) == 3);
static_assert(ctas_per_wgp_lds(43520) == 3);
static_assert(ctas_per_wgp_lds(32768) == 4);
static_assert(ctas_per_wgp_lds(sizeof(StockW2Shared)) == 3);
static_assert(vgpr_waves_per_simd(kStockW13Vgpr) == 8);
static_assert(vgpr_waves_per_simd(kStockW2Vgpr) == 10);
static_assert(ctas_per_wgp_vgpr(kStockW13Vgpr) == 4);
static_assert(ctas_per_wgp_vgpr(kStockW2Vgpr) == 5);
static_assert(vgpr_waves_per_simd(192) == 8);
static_assert(vgpr_waves_per_simd(193) == 7);
// 3 CTAs/WGP needs >= 6 waves/SIMD: roundup(V,24) <= 256 => V <= 240.
static_assert(vgpr_waves_per_simd(240) == 6);
static_assert(vgpr_waves_per_simd(241) == 5);
static_assert(resident_ctas(sizeof(StockW13Shared), kStockW13Vgpr) == 2);
static_assert(resident_ctas(sizeof(V2W13Shared), kStockW13Vgpr) == 3);
static_assert(resident_ctas(sizeof(V2W13Shared), 240) == 3);
static_assert(waves_per_simd(2) == 4);
static_assert(waves_per_simd(3) == 6);

// Exact byte accounting of the 4384 B panel.
constexpr unsigned kPanelPayloadBytes = sizeof(BfTile64);            // 4096
constexpr unsigned kPanelScaleBytes = 64 * sizeof(float);            // 256
constexpr unsigned kPanelPaddingBytes = 8 * sizeof(u32);             // 32
static_assert(kPanelPayloadBytes + kPanelScaleBytes + kPanelPaddingBytes == sizeof(Tile64));
static_assert(sizeof(ActTile64) == sizeof(Tile64));

// ---------------------------------------------------------------------------
// 3. Bank-conflict invariant checks (no added conflicts versus stock)
// ---------------------------------------------------------------------------

inline constexpr unsigned bank_of(unsigned byte_offset) { return (byte_offset / 4u) % 32u; }

// Verify the stage stride and per-wave LDS bank patterns of the V2 layout.
// Returns true when every check passes; on failure stores a reason.
inline constexpr bool check_bank_invariants(const char **why = nullptr) {
    auto fail = [&](const char *msg) {
        if (why) *why = msg;
        return false;
    };
    // Stage bases must be staggered by 8 banks (32 B mod 128 B): padding[8].
    if (sizeof(Tile64) % 128u != 32u) return fail("Tile64 stage stride not 32 B mod 128 B");
    if (sizeof(ActTile64) % 128u != 32u) return fail("ActTile64 stage stride not 32 B mod 128 B");
    if (offsetof(V2W13Shared, weights) % 128u != 0) return fail("weights base not 128 B aligned");
    if (offsetof(V2W13Shared, a) % 128u != 0) return fail("a base not 128 B aligned");

    // Weight scale staging: a warp (32 threads) has 8 rows (c = t/4) x 4 stages
    // (b = t%4); every thread writes weights[0][b].scale[c]. All 32 banks must
    // be distinct, i.e. one scalar write per bank.
    for (unsigned wave = 0; wave < 8; ++wave) {
        unsigned hits[32] = {};
        for (unsigned l = 0; l < 32; ++l) {
            unsigned t = 32 * wave + l;
            unsigned c = t / 4, b = t % 4;
            unsigned addr = offsetof(V2W13Shared, weights) + b * sizeof(Tile64) +
                            offsetof(Tile64, scale) + c * sizeof(float);
            ++hits[bank_of(addr)];
        }
        for (unsigned k = 0; k < 32; ++k)
            if (hits[k] != 1) return fail("weight scale staging bank conflict");
    }

    // Activation strip staging: each hardware quarter of a warp (8 lanes =
    // 2 rows x 4 strips) writes 16 B strips. Every quarter must touch all 8
    // 16-byte bank groups (32 banks), matching the stock layout.
    for (unsigned stage = 0; stage < kDepth; ++stage) {
        for (unsigned wave = 0; wave < 8; ++wave) {
            for (unsigned q = 0; q < 4; ++q) {
                bool used[8] = {};
                for (unsigned l = 0; l < 8; ++l) {
                    unsigned t = 32 * wave + 8 * q + l;
                    unsigned row = t / 4, j = t % 4;
                    unsigned addr = offsetof(V2W13Shared, a) + stage * sizeof(ActTile64) +
                                    offsetof(ActTile64, data) +
                                    (j * kRows + strip_row(row, j)) * sizeof(Strip);
                    unsigned group = (addr / sizeof(Strip)) % 8;
                    if (used[group]) return fail("activation strip staging bank conflict");
                    used[group] = true;
                }
            }
        }
    }

    // Activation scale staging baseline: strip==0 threads (8 per warp) write
    // a[b].scale[row&1][row>>1]. scale[0][k] and scale[1][k] sit 32 banks
    // apart, so row pairs share a bank (2-way) in stock AND V2; the layout
    // must keep that exact profile (no worse).
    for (unsigned stage = 0; stage < kDepth; ++stage) {
        for (unsigned wave = 0; wave < 8; ++wave) {
            unsigned hits[32] = {};
            for (unsigned l = 0; l < 8; ++l) {
                unsigned t = 32 * wave + 4 * l;
                unsigned row = t / 4;
                unsigned addr = offsetof(V2W13Shared, a) + stage * sizeof(ActTile64) +
                                offsetof(ActTile64, scale) +
                                ((row & 1) * (kRows / 2) + (row >> 1)) * sizeof(float);
                ++hits[bank_of(addr)];
            }
            for (unsigned k = 0; k < 32; ++k)
                if (hits[k] > 2) return fail("activation scale staging conflict worse than stock");
        }
    }
    return true;
}

static_assert(check_bank_invariants());

// ---------------------------------------------------------------------------
// 4. LDS aliasing / stage-lifetime checker
// ---------------------------------------------------------------------------

struct LdsSlot {
    const char *name;
    unsigned begin;
    unsigned end;
};

struct LdsViolation {
    int step;
    std::string rule;
    std::string slot;
};

struct LdsLifetimeReport {
    std::vector<LdsViolation> violations;
    unsigned barriers = 0;
    unsigned writes = 0;
    unsigned reads = 0;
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
            war |= (read_[i] == epoch_);
            waw |= (written_[i] == epoch_);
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
            if (written_[i] < 0)
                before_write = true;
            else if (written_[i] == epoch_)
                before_barrier = true;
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

    const std::vector<LdsSlot> &slots() const { return slots_; }
    LdsLifetimeReport report() const {
        LdsLifetimeReport r;
        r.violations = violations_;
        r.barriers = barriers_;
        r.writes = writes_;
        r.reads = reads_;
        return r;
    }

private:
    const LdsSlot &slot_at(unsigned slot) const {
        // Invalid slot indices are a programming error in the schedule builder.
        static const LdsSlot bad{"<invalid>", 0, 0};
        if (slot >= slots_.size()) return bad;
        return slots_[slot];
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
    static const char *a_names[4] = {"a[0]", "a[1]", "a[2]", "a[3]"};
    static const char *w_names[8] = {"weights[0][0]", "weights[0][1]", "weights[0][2]",
                                     "weights[0][3]", "weights[1][0]", "weights[1][1]",
                                     "weights[1][2]", "weights[1][3]"};
    for (unsigned b = 0; b < 4; ++b) {
        unsigned begin = offsetof(StockW13Shared, a) + b * sizeof(ActTile64);
        s.push_back({a_names[b], begin, begin + unsigned(sizeof(ActTile64))});
    }
    for (unsigned q = 0; q < 2; ++q)
        for (unsigned b = 0; b < 4; ++b) {
            unsigned begin = offsetof(StockW13Shared, weights) +
                             (q * 4 + b) * sizeof(Tile64);
            s.push_back({w_names[q * 4 + b], begin, begin + unsigned(sizeof(Tile64))});
        }
    return s;
}

inline std::vector<LdsSlot> v2_slots() {
    std::vector<LdsSlot> s;
    static const char *a_names[4] = {"a[0]", "a[1]", "a[2]", "a[3]"};
    static const char *w_names[4] = {"weights[shared][0]", "weights[shared][1]",
                                     "weights[shared][2]", "weights[shared][3]"};
    for (unsigned b = 0; b < 4; ++b) {
        unsigned begin = offsetof(V2W13Shared, a) + b * sizeof(ActTile64);
        s.push_back({a_names[b], begin, begin + unsigned(sizeof(ActTile64))});
    }
    for (unsigned b = 0; b < 4; ++b) {
        unsigned begin = offsetof(V2W13Shared, weights) + b * sizeof(Tile64);
        s.push_back({w_names[b], begin, begin + unsigned(sizeof(Tile64))});
    }
    return s;
}

struct ScheduleOptions {
    bool phased = false;
    unsigned chunks = 2; // K=128 chunks (depth=4 blocks each)
    // Mutation switches used to prove the checker catches hazards.
    bool drop_top_barrier = false;
    bool drop_stage_barrier = false;
    bool drop_projection_barrier = false;
    bool drop_q1_stage_barrier = false;
};

// Models one CTA: weights[2][4] in stock, weights[1][4] shared across the W1
// and W3 phases in V2. Slot ids: 0..3 = a[b]; stock 4..11 = weights[q][b];
// V2 4..7 = shared weights[b].
inline LdsLifetimeReport run_lifetime_schedule(const ScheduleOptions &opt) {
    std::vector<LdsSlot> slots = opt.phased ? v2_slots() : stock_slots();
    LdsLifetimeChecker ck(std::move(slots));
    int step = 0;
    for (unsigned c = 0; c < opt.chunks; ++c) {
        bool first = (c == 0);
        if (!first && !opt.drop_top_barrier) ck.barrier(step++);
        if (opt.phased) {
            // q = 0: W1 weights + activations staged into the shared panel.
            for (unsigned b = 0; b < 4; ++b) ck.write(4 + b, step++);
            for (unsigned b = 0; b < 4; ++b) ck.write(b, step++);
            if (!opt.drop_stage_barrier) ck.barrier(step++);
            // q = 0 compute: reads all four stages of A and shared W.
            for (unsigned b = 0; b < 4; ++b) {
                ck.read(b, step++);
                ck.read(4 + b, step++);
            }
            // Retire every q = 0 read of the shared panel before q = 1 writes.
            if (!opt.drop_projection_barrier) ck.barrier(step++);
            for (unsigned b = 0; b < 4; ++b) ck.write(4 + b, step++);
            if (!opt.drop_q1_stage_barrier) ck.barrier(step++);
            // q = 1 compute: A is still live (written in the q = 0 staging
            // epoch); shared W was rewritten by the q = 1 phase.
            for (unsigned b = 0; b < 4; ++b) {
                ck.read(b, step++);
                ck.read(4 + b, step++);
            }
        } else {
            for (unsigned q = 0; q < 2; ++q)
                for (unsigned b = 0; b < 4; ++b) ck.write(4 + q * 4 + b, step++);
            for (unsigned b = 0; b < 4; ++b) ck.write(b, step++);
            if (!opt.drop_stage_barrier) ck.barrier(step++);
            for (unsigned b = 0; b < 4; ++b) {
                ck.read(b, step++);
                for (unsigned q = 0; q < 2; ++q) ck.read(4 + q * 4 + b, step++);
            }
        }
    }
    return ck.report();
}

// ---------------------------------------------------------------------------
// 5. Field-exact CPU primitives (mirror formats.hpp / packed.hpp / linear.hip)
// ---------------------------------------------------------------------------

constexpr u32 kHmOk = 0u;
constexpr u32 kHmInvalidArgument = 1u;
constexpr u32 kHmNonfinite = 3u;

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

// Host mirror of __builtin_amdgcn_perm(hi, lo, mask) from formats.hpp.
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

// decode_weight<false, IntegerDot=true>(uint2) -> 16 BF16 (32 bytes).
inline void decode_fp4_integer_8(const u8 *bytes8, u16 out[16]) {
    u32 x, y;
    std::memcpy(&x, bytes8, 4);
    std::memcpy(&y, bytes8 + 4, 4);
    BfPairs pairs[4] = {fp4_bf16<false, true>(x), fp4_bf16<true, true>(x),
                        fp4_bf16<false, true>(y), fp4_bf16<true, true>(y)};
    for (unsigned p = 0; p < 4; ++p) {
        out[4 * p + 0] = u16(pairs[p].lo & 0xffffu);
        out[4 * p + 1] = u16(pairs[p].lo >> 16);
        out[4 * p + 2] = u16(pairs[p].hi & 0xffffu);
        out[4 * p + 3] = u16(pairs[p].hi >> 16);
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

inline float swiglu(float gate, float up) {
    gate = std::fmin(gate, 10.0f);
    up = std::fmax(-10.0f, std::fmin(10.0f, up));
    return (gate / (1.0f + std::exp(-gate))) * up;
}
inline float projected_swiglu(float gate, float up) {
    return swiglu(expand(bf16(gate)), expand(bf16(up)));
}

inline void reject_k(u32 &err, u32 code = kHmNonfinite) {
    // atomicCAS(err, 0u, code): first error wins.
    if (err == 0u) err = code;
}

inline float finish_hidden(float gate, float up, float route, u32 &err) {
    if (!std::isfinite(expand(bf16(gate))) || !std::isfinite(expand(bf16(up)))) reject_k(err);
    return expand(bf16(projected_swiglu(gate, up) * route));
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

// Mirrors patch() and unpack_scale2() from packed.hpp.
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

// Mirrors maximum<16>() from wave.hpp: fmaxf over XOR masks 8, 4, 2, 1.
inline float maximum16(const float v[16]) {
    float a[16];
    for (int i = 0; i < 16; ++i) a[i] = v[i];
    for (int i = 0; i < 16; ++i) a[i] = std::fmax(a[i], a[i ^ 8]);
    for (int i = 0; i < 16; ++i) a[i] = std::fmax(a[i], a[i ^ 4]);
    for (int i = 0; i < 16; ++i) a[i] = std::fmax(a[i], a[i ^ 2]);
    for (int i = 0; i < 16; ++i) a[i] = std::fmax(a[i], a[i ^ 1]);
    return a[0];
}

// Deterministic reference model of the wave32 16x16x16 BF16 WMMA: fused FP32
// accumulation of 16 BF16 products. Real hardware uses its own internal
// reduction order, but stock and V2 issue the identical WMMA pair on identical
// fragments for each output element in the same order, so stock == V2 holds
// bit-for-bit under any deterministic model.
inline float wmma_dot16(const u16 *a, const u16 *b, float acc) {
    for (int k = 0; k < 16; ++k) acc = std::fma(expand(a[k]), expand(b[k]), acc);
    return acc;
}

// ---------------------------------------------------------------------------
// 6. U2 matrix / problem description and kernel simulation
// ---------------------------------------------------------------------------

struct U2Matrix {
    std::vector<u8> data; // [n * blocks * 16] packed FP4 (uint4 per (col, block))
    std::vector<u32> codes; // [(n * blocks + 15) / 16] U2 2-bit scale words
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

struct ExpertTile {
    u32 id = 0, begin = 0, rows = 0;
};

struct W13Problem {
    unsigned m = 0;      // token rows in activation buffer
    unsigned k = 0;      // W1/W3 input width, multiple of 32
    unsigned hidden = 0; // W1/W3 output width, multiple of 32
    unsigned blocks = 0; // k / 32
    std::vector<u16> act;         // [m * k] E4M3-grid BF16 activations
    std::vector<float> act_scale; // [m * blocks] mx_group_scale plane
    std::vector<u32> jobs;        // [6 * m] slot -> token row * 6 (as in CSR jobs)
    std::vector<float> routes;    // [6 * m] route weight per job
    std::vector<ExpertTile> tiles;
    std::vector<U2Matrix> w1, w3; // indexed by expert id
};

struct CtaResult {
    u32 err = kHmOk;
    LdsLifetimeReport lifetime;
};

struct WeightLoadHost {
    u8 data[16];
    u32 code;
};

// Mirrors stage_weight<Shared=false, IntegerDot=true>(Tile<64> *panel, c, v).
// WeightPanel<false,4>(t) selects stage slot = t % 4.
inline void stage_weight_tile(Tile64 *panel, unsigned t, unsigned c, const WeightLoadHost &v,
                              u32 &err) {
    const unsigned slot = t % 4;
    Tile64 &tile = panel[slot];
    if (v.code == 255u) reject_k(err);
    tile.scale[c] = scale_u8(u8(v.code));
    u16 f0[16], f1[16];
    decode_fp4_integer_8(v.data, f0);
    decode_fp4_integer_8(v.data + 8, f1);
    tile.data.put(c, 0, f0);
    tile.data.put(c, 1, f1);
}

// Mutation modes prove the oracle detects arithmetic-order regressions:
//   0: exact kernel order
//   1: reversed K32 stage order inside each z chunk
//   2: missing K32 rint before scaling
template <bool Phased, int Mutation = 0>
CtaResult simulate_cta_impl(const W13Problem &p, unsigned tile_index, unsigned start,
                            std::vector<u16> &mid, std::vector<float> &mid_scale,
                            std::vector<float> *raw_acc = nullptr) {
    using SharedT = std::conditional_t<Phased, V2W13Shared, StockW13Shared>;
    SharedT shared{};
    CtaResult out;
    LdsLifetimeChecker checker(Phased ? v2_slots() : stock_slots());
    u32 &err = out.err;
    const ExpertTile tile = p.tiles.at(tile_index);
    const U2Matrix &wm1 = p.w1.at(tile.id);
    const U2Matrix &wm3 = p.w3.at(tile.id);
    const U2ScalesView sv1 = wm1.view();
    const U2ScalesView sv3 = wm3.view();
    const unsigned n = p.hidden;
    const unsigned blocks = p.blocks;
    const unsigned rows = tile.rows;

    // Per-thread prefetch registers and accumulators.
    std::vector<std::array<WeightLoadHost, 2>> next_w(kWorkers);
    struct ThreadAcc {
        float v[2][2][8];
    };
    std::vector<ThreadAcc> acc(kWorkers);
    std::memset(acc.data(), 0, kWorkers * sizeof(ThreadAcc));
    std::vector<std::array<std::array<u16, 8>, kDepth>> next_x(kWorkers);
    std::vector<std::array<float, kDepth>> next_scale(kWorkers);

    int step = 0;

    auto fetch_plane_thread = [&](unsigned q, unsigned z, unsigned t) {
        // mirrors fetch_weight<false, 4>(matrix, start + t/4, n, blocks, z)
        const unsigned c = t / 4;
        const unsigned b = z + (t % 4);
        WeightLoadHost wl{};
        if (start + c < n && b < blocks) {
            size_t i = size_t(start + c) * blocks + b;
            const U2Matrix &mat = q ? wm3 : wm1;
            std::memcpy(wl.data, mat.data.data() + 16 * i, 16);
            wl.code = mat.codes[i / 16];
        }
        next_w[t][q] = wl;
    };

    auto stage_plane_thread = [&](unsigned q, unsigned plane, unsigned z, unsigned t) {
        const unsigned c = t / 4; // weight_row + i*(workers/loaders), loads = 1
        const unsigned b = z + (t % 4);
        WeightLoadHost v = next_w[t][q];
        if (start + c < n && b < blocks) {
            size_t index = size_t(start + c) * blocks + b;
            v.code = unpack_scale2(q ? sv3 : sv1, index, v.code);
        }
        stage_weight_tile(shared.weights[plane], t, c, v, err);
    };

    auto load_activation_thread = [&](unsigned z, unsigned t) {
        const unsigned row = t / 4, strip = t % 4;
        size_t src = tile.begin + row;
        if (row < rows) src = p.jobs[src] / 6;
        for (unsigned b = 0; b < kDepth; ++b) {
            bool valid = row < rows && z + b < blocks;
            size_t i = src * blocks + z + b;
            next_x[t][b].fill(0);
            if (valid) {
                for (unsigned j = 0; j < 8; ++j)
                    next_x[t][b][j] = p.act.at(i * 32 + 8 * strip + j);
                next_scale[t][b] = p.act_scale.at(i);
            } else {
                next_scale[t][b] = 0.f;
            }
        }
    };

    auto stage_activation_thread = [&](unsigned t) {
        const unsigned row = t / 4, strip = t % 4;
        if (row < kRows) {
            for (unsigned b = 0; b < kDepth; ++b) {
                Strip s;
                for (unsigned j = 0; j < 8; ++j) s.v[j] = next_x[t][b][j];
                shared.a[b].data.put_strip(row, strip, s);
                if (!strip) shared.a[b].scale[row & 1][row >> 1] = next_scale[t][b];
            }
        }
    };

    auto compute_step_thread = [&](unsigned q, unsigned plane, unsigned z, unsigned t) {
        const unsigned lane = t % 16, half = (t / 16) % 2, wave = t / 32;
        const unsigned base = (wave / 2) * 16, bc = (wave % 2) * 32;
        const unsigned col = start + bc;
        if (base >= rows || col >= n) return;
        ThreadAcc &ra = acc[t];
        const unsigned c0 = bc + lane, c1 = bc + 16 + lane;
        for (unsigned bi = 0; bi < kDepth; ++bi) {
            const unsigned b = (Mutation == 1) ? (kDepth - 1 - bi) : bi;
            if (z + b >= blocks) {
                if constexpr (Mutation == 1)
                    continue;
                else
                    break;
            }
            float sx[8];
            for (unsigned d = 0; d < 8; ++d)
                sx[d] = shared.a[b].scale[half][(base >> 1) + d];
            const float sw0 = shared.weights[plane][b].scale[Tile64::scale_row(c0, b)];
            const float sw1 = shared.weights[plane][b].scale[Tile64::scale_row(c1, b)];
            for (unsigned d = 0; d < 8; ++d) {
                const unsigned r = base + 2 * d + half;
                u16 a0[16], a1[16], w0lo[16], w0hi[16], w1lo[16], w1hi[16];
                shared.a[b].data.get(r, 0, a0);
                shared.a[b].data.get(r, 1, a1);
                shared.weights[plane][b].data.get(c0, 0, w0lo);
                shared.weights[plane][b].data.get(c0, 1, w0hi);
                shared.weights[plane][b].data.get(c1, 0, w1lo);
                shared.weights[plane][b].data.get(c1, 1, w1hi);
                float p0 = wmma_dot16(a0, w0lo, 0.f);
                p0 = wmma_dot16(a1, w0hi, p0);
                float p1 = wmma_dot16(a0, w1lo, 0.f);
                p1 = wmma_dot16(a1, w1hi, p1);
                if constexpr (Mutation != 2) {
                    p0 = static_cast<float>(__builtin_rintf(p0));
                    p1 = static_cast<float>(__builtin_rintf(p1));
                }
                const float s0 = p0 * sx[d];
                const float s1 = p1 * sx[d];
                ra.v[q][0][d] = std::fma(s0, sw0, ra.v[q][0][d]);
                ra.v[q][1][d] = std::fma(s1, sw1, ra.v[q][1][d]);
            }
        }
    };

    for (unsigned t = 0; t < kWorkers; ++t) {
        fetch_plane_thread(0, 0, t);
        fetch_plane_thread(1, 0, t);
    }
    for (unsigned z = 0; z < blocks; z += kDepth) {
        for (unsigned t = 0; t < kWorkers; ++t) load_activation_thread(z, t);
        if (z) checker.barrier(step++); // if (z) sync_lds();
        if constexpr (Phased) {
            // q = 0: stage shared panel from next_w[0] + activations.
            for (unsigned t = 0; t < kWorkers; ++t) stage_plane_thread(0, 0, z, t);
            for (unsigned b = 0; b < kDepth; ++b) checker.write(4 + b, step++);
            for (unsigned t = 0; t < kWorkers; ++t) stage_activation_thread(t);
            for (unsigned b = 0; b < kDepth; ++b) checker.write(b, step++);
            checker.barrier(step++); // B2
            if (z + kDepth < blocks)
                for (unsigned t = 0; t < kWorkers; ++t) fetch_plane_thread(0, z + kDepth, t);
            for (unsigned b = 0; b < kDepth; ++b) {
                if (z + b < blocks) {
                    checker.read(b, step++);
                    checker.read(4 + b, step++);
                }
            }
            for (unsigned t = 0; t < kWorkers; ++t) compute_step_thread(0, 0, z, t);
            checker.barrier(step++); // C: retire q = 0 reads of shared panel
            // q = 1: stage shared panel from next_w[1].
            for (unsigned t = 0; t < kWorkers; ++t) stage_plane_thread(1, 0, z, t);
            for (unsigned b = 0; b < kDepth; ++b) checker.write(4 + b, step++);
            checker.barrier(step++); // D
            if (z + kDepth < blocks)
                for (unsigned t = 0; t < kWorkers; ++t) fetch_plane_thread(1, z + kDepth, t);
            for (unsigned b = 0; b < kDepth; ++b) {
                if (z + b < blocks) {
                    checker.read(b, step++);
                    checker.read(4 + b, step++);
                }
            }
            for (unsigned t = 0; t < kWorkers; ++t) compute_step_thread(1, 0, z, t);
        } else {
            for (unsigned t = 0; t < kWorkers; ++t) {
                stage_plane_thread(0, 0, z, t);
                stage_plane_thread(1, 1, z, t);
            }
            for (unsigned q = 0; q < 2; ++q)
                for (unsigned b = 0; b < kDepth; ++b) checker.write(4 + q * 4 + b, step++);
            for (unsigned t = 0; t < kWorkers; ++t) stage_activation_thread(t);
            for (unsigned b = 0; b < kDepth; ++b) checker.write(b, step++);
            checker.barrier(step++); // B2
            if (z + kDepth < blocks) {
                for (unsigned t = 0; t < kWorkers; ++t) {
                    fetch_plane_thread(0, z + kDepth, t);
                    fetch_plane_thread(1, z + kDepth, t);
                }
            }
            for (unsigned b = 0; b < kDepth; ++b) {
                if (z + b < blocks) {
                    checker.read(b, step++);
                    checker.read(4 + b, step++);
                    checker.read(8 + b, step++);
                }
            }
            for (unsigned t = 0; t < kWorkers; ++t) {
                compute_step_thread(0, 0, z, t);
                compute_step_thread(1, 1, z, t);
            }
        }
    }

    if (raw_acc) {
        raw_acc->assign(kWorkers * 2 * 2 * 8, 0.f);
        for (unsigned t = 0; t < kWorkers; ++t)
            for (unsigned q = 0; q < 2; ++q)
                for (unsigned j = 0; j < 2; ++j)
                    for (unsigned d = 0; d < 8; ++d)
                        (*raw_acc)[((t * 2 + q) * 2 + j) * 8 + d] = acc[t].v[q][j][d];
    }

    // Epilogue: First && !Shared && Rows == 64 && padded (columns == 2).
    for (unsigned wave = 0; wave < 8; ++wave) {
        const unsigned base = (wave / 2) * 16, bc = (wave % 2) * 32;
        const unsigned col = start + bc;
        if (col >= n) continue;
        for (unsigned half = 0; half < 2; ++half) {
            for (unsigned d = 0; d < 8; ++d) {
                const unsigned r = base + 2 * d + half;
                if (r >= rows) continue;
                const unsigned pos = tile.begin + r;
                const float route = p.routes.at(p.jobs.at(pos));
                float lo[16], hi[16];
                for (unsigned lane = 0; lane < 16; ++lane) {
                    const unsigned t = 32 * wave + 16 * half + lane;
                    const ThreadAcc &ra = acc[t];
                    lo[lane] = finish_hidden(ra.v[0][0][d], ra.v[1][0][d], route, err);
                    hi[lane] = finish_hidden(ra.v[0][1][d], ra.v[1][1][d], route, err);
                }
                for (unsigned lane = 0; lane < 16; ++lane)
                    if (!std::isfinite(lo[lane]) || !std::isfinite(hi[lane])) reject_k(err);
                float lane_max[16];
                for (unsigned lane = 0; lane < 16; ++lane)
                    lane_max[lane] = std::fmax(std::fabs(lo[lane]), std::fabs(hi[lane]));
                const float peak = maximum16(lane_max);
                const float sc = activation_scale(std::fmax(peak, 1.e-4f));
                const size_t i = size_t(pos) * n + col;
                const float inv = inverse_activation_scale(sc);
                for (unsigned lane = 0; lane < 16; ++lane) {
                    if (!lane) mid_scale.at(i / 32) = mx_group_scale(sc);
                    mid.at(i + lane) = round_e4m3(lo[lane] * inv);
                    mid.at(i + lane + 16) = round_e4m3(hi[lane] * inv);
                }
            }
        }
    }

    out.lifetime = checker.report();
    return out;
}

struct CtaParity {
    bool parity_ok = false;
    bool raw_acc_ok = false;
    bool lifetime_ok = false;
    bool error_ok = false;
    u32 err_stock = 0, err_v2 = 0;
    size_t bytes_checked = 0;
    size_t first_diff = size_t(-1);
    std::string lifetime_detail;
};

// Run stock and V2 on one CTA (tile, column block) with 0xA5-poisoned output
// buffers and compare every output byte, error flag and lifetime report.
inline CtaParity compare_cta(const W13Problem &p, unsigned tile_index, unsigned start) {
    CtaParity out;
    const size_t mid_size = size_t(6) * p.m * p.hidden;
    const size_t scale_size = size_t(6) * p.m * (p.hidden / 32);
    std::vector<u16> mid_a(mid_size), mid_b(mid_size);
    std::vector<float> scale_a(scale_size), scale_b(scale_size);
    std::memset(mid_a.data(), 0xa5, mid_size * sizeof(u16));
    std::memset(mid_b.data(), 0xa5, mid_size * sizeof(u16));
    std::memset(scale_a.data(), 0xa5, scale_size * sizeof(float));
    std::memset(scale_b.data(), 0xa5, scale_size * sizeof(float));
    std::vector<float> raw_a, raw_b;
    CtaResult ra = simulate_cta_impl<false>(p, tile_index, start, mid_a, scale_a, &raw_a);
    CtaResult rb = simulate_cta_impl<true>(p, tile_index, start, mid_b, scale_b, &raw_b);
    out.raw_acc_ok = (raw_a.size() == raw_b.size()) &&
                     (std::memcmp(raw_a.data(), raw_b.data(), raw_a.size() * sizeof(float)) == 0);
    out.parity_ok = out.raw_acc_ok &&
                    (std::memcmp(mid_a.data(), mid_b.data(), mid_size * sizeof(u16)) == 0) &&
                    (std::memcmp(scale_a.data(), scale_b.data(), scale_size * sizeof(float)) == 0);
    out.lifetime_ok = ra.lifetime.ok() && rb.lifetime.ok();
    out.error_ok = (ra.err == rb.err);
    out.err_stock = ra.err;
    out.err_v2 = rb.err;
    out.bytes_checked =
        raw_a.size() * sizeof(float) + mid_size * sizeof(u16) + scale_size * sizeof(float);
    if (!out.parity_ok) {
        const u8 *pa = reinterpret_cast<const u8 *>(mid_a.data());
        const u8 *pb = reinterpret_cast<const u8 *>(mid_b.data());
        for (size_t i = 0; i < mid_size * sizeof(u16); ++i)
            if (pa[i] != pb[i]) {
                out.first_diff = i;
                break;
            }
        if (out.first_diff == size_t(-1)) {
            const u8 *sa = reinterpret_cast<const u8 *>(scale_a.data());
            const u8 *sb = reinterpret_cast<const u8 *>(scale_b.data());
            for (size_t i = 0; i < scale_size * sizeof(float); ++i)
                if (sa[i] != sb[i]) {
                    out.first_diff = mid_size * sizeof(u16) + i;
                    break;
                }
        }
    }
    if (!out.lifetime_ok) {
        for (const auto &v : ra.lifetime.violations)
            out.lifetime_detail += "stock:" + v.rule + ":" + v.slot + ";";
        for (const auto &v : rb.lifetime.violations)
            out.lifetime_detail += "v2:" + v.rule + ":" + v.slot + ";";
    }
    return out;
}

// Mutation sensitivity helpers (used by tests to prove the oracle catches
// reversed K32 accumulation order and dropped rint rounding).
inline bool compare_stock_vs_mutation(const W13Problem &p, unsigned tile_index, unsigned start,
                                      int mutation) {
    const size_t mid_size = size_t(6) * p.m * p.hidden;
    const size_t scale_size = size_t(6) * p.m * (p.hidden / 32);
    std::vector<u16> ref(mid_size), got(mid_size);
    std::vector<float> ref_s(scale_size), got_s(scale_size);
    std::memset(ref.data(), 0xa5, mid_size * sizeof(u16));
    std::memset(got.data(), 0xa5, mid_size * sizeof(u16));
    std::memset(ref_s.data(), 0xa5, scale_size * sizeof(float));
    std::memset(got_s.data(), 0xa5, scale_size * sizeof(float));
    std::vector<float> ref_raw, got_raw;
    simulate_cta_impl<false, 0>(p, tile_index, start, ref, ref_s, &ref_raw);
    if (mutation == 1)
        simulate_cta_impl<true, 1>(p, tile_index, start, got, got_s, &got_raw);
    else if (mutation == 2)
        simulate_cta_impl<true, 2>(p, tile_index, start, got, got_s, &got_raw);
    else
        return false;
    return std::memcmp(ref_raw.data(), got_raw.data(), ref_raw.size() * sizeof(float)) != 0 ||
           std::memcmp(ref.data(), got.data(), mid_size * sizeof(u16)) != 0 ||
           std::memcmp(ref_s.data(), got_s.data(), scale_size * sizeof(float)) != 0;
}

} // namespace w13v2
