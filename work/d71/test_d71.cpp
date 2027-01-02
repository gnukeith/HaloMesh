// D71 CPU lane-map / numerical / LDS-occupancy / wait-counter model.
// Standalone host C++20, no GPU or target build. Compile with -O2 -ffp-contract=off.
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static int failures = 0;
static void check(bool ok, const char *what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}
static void note(const char *what) { std::printf("ok: %s\n", what); }

static uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }
static float real(uint32_t u) { return std::bit_cast<float>(u); }
static float expand(uint16_t b) { return real(uint32_t(b) << 16); }

// reference-v8 formats.hpp::bf16
static uint16_t bf16(float f) {
    uint32_t u = bits(f);
    if ((u & 0x7fffffff) > 0x7f800000) return 0x7fc0;
    return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// reference-v8 formats.hpp::fp4 (E2M1 nibble -> float)
static float fp4(unsigned u) {
    unsigned m = u & 7;
    unsigned mag = m < 2 ? m * 0x3f000000u : (252 + m) << 22;
    return real(mag | (u & 8) << 28);
}
// E4M3FN decode matching formats.hpp::fp8 (finite codes; 0x7f/0xff NaN)
static float e4(unsigned u) {
    unsigned m = u & 127;
    if (m == 127) return std::numeric_limits<float>::quiet_NaN();
    unsigned mag = m < 8 ? bits(float(m) * 0x1p-9f) : (m + 960) << 20;
    return real(mag | ((u & 128) << 24));
}
// reference-v8 formats.hpp::perm
static unsigned perm(unsigned hi, unsigned lo, unsigned mask) {
    unsigned out = 0;
    for (int j = 0; j < 32; j += 8) {
        unsigned i = (mask >> j) & 255;
        if (i < 8) out |= (((i < 4 ? lo : hi) >> (8 * (i % 4))) & 255) << j;
    }
    return out;
}
// reference-v8 formats.hpp::fp4_bf16
struct BfPairs { unsigned lo, hi; };
template <bool Upper = false, bool IntegerDot = false>
static BfPairs fp4_bf16(unsigned code) {
    unsigned u = perm(code >> 4, code, Upper ? 0x07030602 : 0x05010400);
    unsigned mag = u & 0x07070707;
    unsigned lo = perm(0xc0804000, 0xc0800000, mag);
    unsigned hi = perm(IntegerDot ? 0x45454545 : 0x40404040,
                       IntegerDot ? 0x44444400 : 0x3f3f3f00, mag) |
                  ((u & 0x08080808) << 4);
    return {perm(hi, lo, 0x05010400), perm(hi, lo, 0x07030602)};
}
// reference-v8 formats.hpp::round_e4m3
static uint16_t round_e4m3(float x) {
    float mag = std::fabs(x);
    unsigned exponent = bits(std::fmax(mag, 0x1p-6f)) & 0x7f800000;
    float bias = real(exponent + (20u << 23));
    return uint16_t((bits((mag + bias) - bias) | (bits(x) & 0x80000000)) >> 16);
}
static float mxfp_group_sum(float integer_dot) {
    return std::rintf(integer_dot) * 0x1p-10f;
}
// exact float32 arithmetic (compile with -ffp-contract=off)
static float add32(float a, float b) {
    volatile float r = a + b;
    return r;
}
static float mul32(float a, float b) {
    volatile float r = a * b;
    return r;
}

static void test_numerics() {
    // Exhaustive fp4_bf16<false/true, IntegerDot=false/true> vs reference fp4/bf16.
    for (unsigned trial = 0; trial < 65536; ++trial) {
        unsigned word = (trial << 16) | (trial ^ 65535u);
        auto a = fp4_bf16<false, false>(word), b = fp4_bf16<true, false>(word);
        auto c = fp4_bf16<false, true>(word), d = fp4_bf16<true, true>(word);
        unsigned pairs[]{a.lo, a.hi, b.lo, b.hi};
        unsigned scaled[]{c.lo, c.hi, d.lo, d.hi};
        for (unsigned j = 0; j < 8; ++j) {
            float val = fp4((word >> (4 * j)) & 15);
            unsigned sh = 16 * (j % 2);
            if (uint16_t(pairs[j / 2] >> sh) != bf16(val)) {
                check(false, "fp4_bf16 plain map");
                return;
            }
            if (uint16_t(scaled[j / 2] >> sh) != bf16(val * 1024.f)) {
                check(false, "fp4_bf16 integer-scale map");
                return;
            }
        }
    }
    note("fp4_bf16 plain/integer maps over 65536 words match all 8 E2M1 nibbles");

    // Every finite E4M3 * E2M1 product after the 2^10 weight offset is an exact integer,
    // and round_e4m3 is the exact BF16 encoding of an E4M3 value.
    unsigned checked = 0;
    for (unsigned b = 0; b < 16; ++b) {
        unsigned word = b;  // nibble 0 = b, rest 0
        unsigned wbf = fp4_bf16<false, true>(word).lo & 0xffff;
        float wf = expand(uint16_t(wbf));
        float want_w = fp4(b) * 1024.f;
        if (bits(wf) != bits(want_w) && !(wf == 0.f && want_w == 0.f)) {
            check(false, "integer-scaled E2M1 bit pattern");
            return;
        }
        for (unsigned a = 0; a < 256; ++a) {
            if ((a & 127) == 127) continue;
            float x = e4(a);
            uint16_t abf = round_e4m3(x);
            if (abf != bf16(x) && !(x == 0.f && abf == bf16(x))) {
                check(false, "round_e4m3 on E4M3 grid");
                return;
            }
            float af = expand(abf);
            float prod = mul32(af, wf);
            if (prod != std::trunc(prod)) {
                check(false, "E4M3*E2M1*2^10 product not integral");
                return;
            }
            float scaled = mxfp_group_sum(prod);
            float direct = mul32(x, fp4(b));
            if (std::isfinite(prod) && prod != 0.f) {
                if (bits(scaled) != bits(direct)) {
                    check(false, "integer offset scale round trip");
                    return;
                }
            }
            ++checked;
        }
    }
    note("all finite E4M3 x E2M1 products exact integers after 2^10 offset");
    std::printf("    finite pairs checked: %u\n", checked);

    // Countercase: without IntegerDot=true, products are fractional and rintf is wrong.
    {
        float a = e4(0x3a);   // 1.25? check below
        float w_unscaled = fp4(3);  // 1.5
        float frac_prod = mul32(a, w_unscaled);
        bool counter = frac_prod != std::trunc(frac_prod);
        check(counter, "countercase: unscaled E4M3*E2M1 has fractional product");
        std::printf("    unscaled counterexample: a=%g w=%g product=%g rintf=%g\n",
                    a, w_unscaled, frac_prod, std::rintf(frac_prod));
    }

    // Finite-precision counterexample for k-permutation (upper half k8..15 then k0..7).
    // Products chosen as FP16*FP16 values that are exact in FP32.
    {
        float k[16] = {};
        // A/B factors: 4096*4096 = 2^24; 1*1 = 1; 4096*(-4096) = -2^24.
        // Place high/low terms across halves so swapping halves changes FP32 order.
        k[0] = 4096.f * 4096.f;  // +2^24
        k[1] = 1.f * 1.f;
        k[8] = 1.f * 1.f;
        k[9] = 4096.f * (-4096.f);  // -2^24
        float normal = 0.f, swapped = 0.f;
        for (int i = 0; i < 16; ++i) normal = add32(normal, k[i]);
        for (int i = 8; i < 16; ++i) swapped = add32(swapped, k[i]);
        for (int i = 0; i < 8; ++i) swapped = add32(swapped, k[i]);
        check(bits(normal) != bits(swapped), "countercase: k-half swap changes FP32 sum");
        std::printf("    k-swap FP32 counterexample: normal=%g (0x%08x) swapped=%g (0x%08x)\n",
                    normal, bits(normal), swapped, bits(swapped));
    }

    // Search for an integer-offset product vector whose FP32 sum changes under k-half swap
    // even after rintf (sum magnitude > 2^24).
    {
        // allowed_products from E4M3 values x E2M1 x 2^10, finite nonzero integers
        std::vector<float> allowed;
        for (unsigned b = 0; b < 16; ++b) {
            float wf = fp4(b) * 1024.f;
            for (unsigned a = 0; a < 256; ++a) {
                if ((a & 127) == 127) continue;
                float af = e4(a);
                float p = mul32(af, wf);
                if (p != 0.f && std::isfinite(p) && p == std::trunc(p)) allowed.push_back(p);
            }
        }
        std::sort(allowed.begin(), allowed.end());
        allowed.erase(std::unique(allowed.begin(), allowed.end(),
                                  [](float x, float y) { return bits(x) == bits(y); }),
                      allowed.end());
        check(!allowed.empty(), "allowed integer products exist");
        uint64_t s = 0x9e3779b97f4a7c15ull;
        auto next = [&]() {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            return s;
        };
        bool found = false;
        float found_vec[16] = {};
        float found_normal = 0, found_swapped = 0;
        for (int trial = 0; trial < 200000 && !found; ++trial) {
            float v[16];
            // concentrate on large magnitude products and +/-1 to cross 2^24
            for (int i = 0; i < 16; ++i) {
                auto r = next();
                if ((r & 3) == 0) v[i] = (r & 4) ? 1.f : -1.f;
                else if ((r & 3) == 1) v[i] = (r & 4) ? allowed.back() : -allowed.back();
                else v[i] = allowed[(r >> 8) % allowed.size()];
                if (r & 8) v[i] = -v[i];
            }
            float normal = 0, swapped = 0;
            for (int i = 0; i < 16; ++i) normal = add32(normal, v[i]);
            for (int i = 8; i < 16; ++i) swapped = add32(swapped, v[i]);
            for (int i = 0; i < 8; ++i) swapped = add32(swapped, v[i]);
            if (bits(normal) != bits(swapped) || bits(std::rintf(normal)) != bits(std::rintf(swapped))) {
                found = true;
                std::memcpy(found_vec, v, sizeof(v));
                found_normal = normal;
                found_swapped = swapped;
            }
        }
        check(found, "integer-offset k-swap finite-precision countercase found");
        if (found) {
            std::printf("    integer k-swap counterexample: normal=%.1f rintf=%.1f swapped=%.1f rintf=%.1f\n",
                        found_normal, std::rintf(found_normal), found_swapped, std::rintf(found_swapped));
            std::printf("    products:");
            for (int i = 0; i < 16; ++i) std::printf(" %.0f", found_vec[i]);
            std::printf("\n");
        }
    }
}

// ---------------- gfx1151 WMMA lane map vs RDNA4 vs CDNA-like ----------------
static constexpr int N = 16;
// Fragment-based model of gfx1151 WMMA:
//   input A/B fragments: lane L holds row L%16 of A and col L%16 of B, 16 k each;
//   both half-waves carry copies (lanes 0-15 and 16-31);
//   output: lane L, reg r -> row 2*r + floor(L/16), col L%16.
// Even output rows are evaluated from the lower half-wave fragments and odd rows
// from the upper half-wave fragments (empirical gfx1151 probe; ISA only says replicate).
static void frag_gfx1151(const int A[N][N], const int B[N][N], int C[N][N],
                         int mode) {
    // mode 0 = correct replicated fragments
    // mode 1 = zero upper-half fragments (countercase: replication violation)
    // mode 2 = both A and B k-halves swapped in upper half (ideal permutation invariance)
    // mode 3 = RDNA4/gfx12-style 8-element fragments loaded into the same registers
    int AF[32][16]{}, BF[32][16]{};
    for (int lane = 0; lane < 32; ++lane) {
        int l16 = lane & 15, half = lane >> 4;
        if (mode == 3) {
            for (int k = 0; k < 8; ++k) {
                AF[lane][k] = A[l16][8 * half + k];
                BF[lane][k] = B[8 * half + k][l16];
            }
        } else {
            for (int k = 0; k < 16; ++k) {
                AF[lane][k] = A[l16][k];
                BF[lane][k] = B[k][l16];
            }
        }
        if (mode == 1 && half == 1) {
            for (int k = 0; k < 16; ++k) { AF[lane][k] = 0; BF[lane][k] = 0; }
        }
        if (mode == 2 && half == 1) {
            for (int k = 0; k < 8; ++k) {
                std::swap(AF[lane][k], AF[lane][k + 8]);
                std::swap(BF[lane][k], BF[lane][k + 8]);
            }
        }
    }
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) C[i][j] = 0;
    for (int lane = 0; lane < 32; ++lane) {
        int half = lane >> 4, l16 = lane & 15;
        for (int reg = 0; reg < 8; ++reg) {
            int row = 2 * reg + half, col = l16;
            int sum = 0;
            if (mode == 3) {
                // RDNA4/gfx12 lanes hold 8 elements each: even half-wave rows
                // evaluate k=0..7, odd rows k=8..15. A gfx1151 16x16x16
                // instruction needs the full k=0..15 in every lane.
                for (int k = 0; k < 8; ++k)
                    sum += AF[16 * half + (row & 15)][k] * BF[16 * half + col][k];
            } else {
                for (int k = 0; k < 16; ++k)
                    sum += AF[16 * half + (row & 15)][k] * BF[16 * half + col][k];
            }
            C[row][col] = sum;
        }
    }
}
static void cdna_partial_32(const int A[N][N], const int B[N][N], int C[N][N]) {
    // CDNA MFMA is a 64-lane wave (wave64). If its 64-lane mapping were used with
    // only the 32 lanes present on a gfx1151 wave, only half the output rows exist.
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) C[i][j] = 0;
    for (int lane = 0; lane < 32; ++lane) {
        int col = lane & 15;
        for (int i = 0; i < 4; ++i) {
            int row = 4 * (lane >> 4) + i;
            int sum = 0;
            for (int k = 0; k < 16; ++k) sum += A[row][k] * B[k][col];
            C[row][col] = sum;
        }
    }
}

static void test_lane_maps() {
    int A[N][N], B[N][N], C[N][N]{}, D[N][N]{}, E[N][N]{};
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            A[i][j] = ((i * 7 + j * 3) % 11) - 5;
            B[i][j] = ((i * 5 + j * 2) % 9) - 4;
        }
    int ref[N][N]{};
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < N; ++k) ref[i][j] += A[i][k] * B[k][j];
    int W[N][N]{}, X[N][N]{};
    frag_gfx1151(A, B, C, 0);  // correct replicated fragments
    frag_gfx1151(A, B, D, 1);  // upper half zero -> odd rows wrong
    frag_gfx1151(A, B, W, 2);  // upper half k-swapped both A and B -> ideal-identical
    frag_gfx1151(A, B, X, 3);  // RDNA4 8-element fragments
    cdna_partial_32(A, B, E);  // CDNA 64-lane layout with only 32 lanes
    bool c_ok = true, d_same = true, w_same = true, x_same = true, e_same = true;
    bool even_preserved = true, odd_wrong = false;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            c_ok &= C[i][j] == ref[i][j];
            d_same &= D[i][j] == ref[i][j];
            w_same &= W[i][j] == ref[i][j];
            x_same &= X[i][j] == ref[i][j];
            e_same &= E[i][j] == ref[i][j];
            if ((i & 1) == 0) even_preserved &= D[i][j] == ref[i][j];
            if ((i & 1) == 1) odd_wrong |= D[i][j] != ref[i][j];
        }
    check(c_ok, "gfx1151 fragment lane map reconstructs 16x16 product");
    check(even_preserved && odd_wrong, "countercase: zeroing upper half breaks only odd output rows");
    check(w_same, "ideal arithmetic: k-half swap of both A and B in upper half is invariant");
    check(!x_same, "countercase: RDNA4/gfx12 8-element fragments fail on gfx1151");
    check(!e_same, "countercase: CDNA 64-lane mapping cannot be used on a 32-lane wave");
    note("gfx1151 lane map: A row=lane%16, B col=lane%16, C row=2*reg+lane/16, col=lane%16");
    note("A/B fragments must be replicated in lanes 0-15 and 16-31 (ISA 16.10; upper half feeds odd rows)");

    // BfTile strip mapping + replication: put/get for all rows and K halves.
    auto strip_row = [](unsigned row, unsigned strip) { return row ^ (2 * strip); };
    for (unsigned Rows : {16u, 32u, 64u}) {
        std::vector<uint16_t> strip[4];
        for (int j = 0; j < 4; ++j) strip[j].assign(Rows * 8, 0);
        auto put_strip = [&](unsigned r, unsigned j, const uint16_t v[8]) {
            unsigned at = strip_row(r, j);
            for (int t = 0; t < 8; ++t) strip[j][at * 8 + t] = v[t];
        };
        std::vector<uint16_t> logical(Rows * 32);
        for (unsigned r = 0; r < Rows; ++r)
            for (unsigned k = 0; k < 32; ++k)
                logical[r * 32 + k] = uint16_t(1000 + r * 37 + k);
        for (unsigned r = 0; r < Rows; ++r)
            for (unsigned j = 0; j < 4; ++j) {
                uint16_t v[8];
                for (int t = 0; t < 8; ++t) v[t] = logical[r * 32 + j * 8 + t];
                put_strip(r, j, v);
            }
        bool ok = true;
        for (unsigned r = 0; r < Rows; ++r)
            for (unsigned half = 0; half < 2; ++half) {
                unsigned j = 2 * half;
                unsigned a0 = strip_row(r, j), a1 = strip_row(r, j + 1);
                for (int t = 0; t < 8; ++t) {
                    ok &= strip[j][a0 * 8 + t] == logical[r * 32 + half * 16 + t];
                    ok &= strip[j + 1][a1 * 8 + t] == logical[r * 32 + half * 16 + 8 + t];
                }
            }
        check(ok, "BfTile put/get round-trips logical K32 rows");
        // Activation row scale mapping: stage writes scale[row&1][row>>1];
        // grouped_tile reads scale[half][base>>1 + d] for accumulator row
        // base + 2*d + half. Check the index algebra for all rows and bands.
        bool scale_ok = true;
        for (unsigned base = 0; base < Rows; base += 16) {
            for (unsigned half = 0; half < 2; ++half) {
                for (unsigned d = 0; d < 8; ++d) {
                    unsigned row = base + 2 * d + half;
                    if (row >= Rows) continue;
                    unsigned logical_index = row & 1u ? (Rows / 2u) + (row >> 1u) : (row >> 1u);
                    unsigned read_index = half * (Rows / 2u) + ((base >> 1u) + d);
                    scale_ok &= logical_index == read_index;
                }
            }
        }
        check(scale_ok, "ActTile scale[half][base/2+d] matches accumulator row base+2d+half");
    }
    note("BfTile strip_row(row,j)=row^(2*j) preserves logical order for Rows 16/32/64");
    note("ActTile scale indexing matches WMMA accumulator row=2*reg+(lane/16)");

    // Bank simulation: stage_activations writes (row=t/4, strip=t%4) with 16-byte strip stores.
    // 8-lane phase: lanes 0..7 = row0 strips0-3, row1 strips0-3.
    auto strip_bank = [](unsigned row, unsigned j, unsigned Rows) -> unsigned {
        // byte addr = j*Rows*16 + strip_row(row,j)*16; bank group of 4 banks per 16B;
        // we check start bank = (byte_addr/4) % 32.
        unsigned addr = (j * Rows * 16) + (row ^ (2 * j)) * 16;
        return (addr / 4) % 32;
    };
    {
        unsigned seen_xor[32] = {}, seen_noxor[32] = {};
        for (unsigned lane = 0; lane < 8; ++lane) {
            unsigned row = lane / 4, j = lane % 4;
            unsigned bx = strip_bank(row, j, 16);
            unsigned bn = ((j * 16 * 16) + row * 16) / 4 % 32;
            seen_xor[bx]++;
            seen_noxor[bn]++;
        }
        bool xor_distinct = true, noxor_conflict = false;
        for (unsigned b = 0; b < 32; ++b) {
            if (seen_xor[b] > 1) xor_distinct = false;
            if (seen_noxor[b] > 1) noxor_conflict = true;
        }
        check(xor_distinct, "BfTile XOR strip layout: 8-lane strip-write phase covers distinct bank groups");
        check(noxor_conflict, "countercase: removing row XOR causes LDS bank conflicts");
    }
}

// ---------------- LDS sizes / occupancy cliffs / bank layout ----------------
static unsigned ceil_kib(unsigned bytes) { return (bytes + 1023u) / 1024u; }
static unsigned align24(unsigned v) { return (v + 23u) / 24u * 24u; }
static unsigned waves_per_simd(unsigned vgpr) {
    if (vgpr < 24) return 16;
    unsigned aligned = align24(vgpr);
    return std::min(16u, 1536u / aligned);
}
static unsigned wgs_per_wgp_8wave(unsigned vgpr) {
    return waves_per_simd(vgpr) / 2;  // 256 threads = 8 waves over 4 SIMDs
}
static unsigned lds_wgs_per_wgp(unsigned lds_bytes) {
    unsigned per = ceil_kib(lds_bytes) * 1024u;
    if (per > 65536u) return 0;
    return 131072u / per;
}

struct LdsSizes {
    unsigned act_padded(unsigned rows) { return 64 * rows + 4 * rows + 32; }     // BfTile + scale[2][rows/2] + pad[8]
    unsigned act_nopad(unsigned rows) { return 64 * rows + 4 * rows; }
    unsigned tile_padded(unsigned bn) { return 68 * bn + 32; }
    unsigned compact_tile(unsigned bn) { return 68 * bn; }
    unsigned data_only_tile(unsigned bn) { return 64 * bn; }
};

static void print_lds_case(const char *name, unsigned lds) {
    unsigned kib = ceil_kib(lds);
    unsigned w = lds_wgs_per_wgp(lds);
    std::printf("  %-34s %6u B -> %2u KiB, LDS WGs/WGP=%u\n", name, lds, kib, w);
}

static void test_lds_occupancy() {
    LdsSizes S;
    std::printf("LDS allocation model: 128 KiB/WGP physical, 64 KiB/WG cap, 1 KiB allocation granule\n");
    // Reference-v8 routed padded configurations (depth=4, loaders=4).
    struct Case { const char *name; bool first; unsigned rows; unsigned bn; unsigned planes; bool peaks; };
    // W13: bn=64; Rows16/32 split_first peaks; Rows64 phased planes=1
    // W2: bn=128 for Rows<=32, 64 for Rows64; planes=1
    Case cases[] = {
        {"W13 Rows=16 padded", true, 16, 64, 2, true},
        {"W13 Rows=32 padded", true, 32, 64, 2, true},
        {"W13 Rows=64 padded phased", true, 64, 64, 1, false},
        {"W2  Rows=16 padded", false, 16, 128, 1, false},
        {"W2  Rows=32 padded", false, 32, 128, 1, false},
        {"W2  Rows=64 padded", false, 64, 64, 1, false},
    };
    unsigned lds_of[6]{};
    for (int i = 0; i < 6; ++i) {
        const auto &c = cases[i];
        unsigned A = 4 * S.act_padded(c.rows);
        unsigned W = c.planes * 4 * S.tile_padded(c.bn);
        unsigned P = c.peaks ? (8 * 16 * 4) : 0;
        lds_of[i] = A + W + P;
        print_lds_case(c.name, lds_of[i]);
    }
    check(ceil_kib(lds_of[0]) == 40 && lds_wgs_per_wgp(lds_of[0]) == 3, "W13 Rows16 LDS 40KiB -> 3 WGs");
    check(ceil_kib(lds_of[1]) == 44 && lds_wgs_per_wgp(lds_of[1]) == 2, "W13 Rows32 LDS 44KiB -> 2 WGs cliff");
    check(ceil_kib(lds_of[2]) == 35 && lds_wgs_per_wgp(lds_of[2]) == 3, "W13 Rows64 phased 35KiB -> 3 WGs");
    check(ceil_kib(lds_of[3]) == 39 && lds_wgs_per_wgp(lds_of[3]) == 3, "W2 Rows16 LDS 39KiB -> 3 WGs");
    check(ceil_kib(lds_of[4]) == 43 && lds_wgs_per_wgp(lds_of[4]) == 2, "W2 Rows32 LDS 43KiB -> 2 WGs cliff");
    check(ceil_kib(lds_of[5]) == 35 && lds_wgs_per_wgp(lds_of[5]) == 3, "W2 Rows64 LDS 35KiB -> 3 WGs");
    std::printf("  thresholds for 3 WGs: 3*ceil(L/1024) <= 128 -> ceil(L/1024) <= 42 -> L <= 43008 B\n");
    std::printf("  Rows32 byte gaps: W13 %d B over 43008; W2 %d B over 43008\n",
                int(lds_of[1]) - 43008, int(lds_of[4]) - 43008);

    // Stepwise non-compression LDS-layout savings (exact permutations/aliases).
    // Rows32 W13 padded = A(4*2208) + W(2*4*4384) + peaks512 = 44416
    unsigned w13_32 = lds_of[1], w2_32 = lds_of[4];
    // CompactTile replaces +32 B padding with XOR scale row: saves 32 per panel.
    unsigned w13_compact = w13_32 - 8 * 32;
    unsigned w2_compact = w2_32 - 4 * 32;
    unsigned w13_pad = w13_compact - 4 * 32;         // ActTile padding[8] removed
    unsigned w2_pad = w2_compact - 4 * 32;
    unsigned w13_peak = w13_pad - 512;               // peaks overlaid on dead A/weights
    check(w13_compact == 44160 && ceil_kib(w13_compact) == 44 && lds_wgs_per_wgp(w13_compact) == 2,
          "W13 Rows32 CompactTile alone still 44KiB cliff");
    check(w13_pad == 44032 && ceil_kib(w13_pad) == 43 && lds_wgs_per_wgp(w13_pad) == 2,
          "W13 Rows32 CompactTile+pad is 43KiB exact -> still 2 WGs");
    check(w13_peak == 43520 && ceil_kib(w13_peak) == 43 && lds_wgs_per_wgp(w13_peak) == 2,
          "countercase: W13 Rows32 all padding+peaks savings still 43KiB = 2 WGs");
    check(w2_compact == 43648 && lds_wgs_per_wgp(w2_compact) == 2, "W2 Rows32 CompactTile alone cliff");
    check(w2_pad == 43520 && ceil_kib(w2_pad) == 43 && lds_wgs_per_wgp(w2_pad) == 2,
          "countercase: W2 Rows32 CompactTile+pad still 43KiB = 2 WGs");

    // Secondary transformation candidates (computed in report, not primary):
    // 1) Extend phased_weights to W13 Rows32: planes 2 -> 1, no compression.
    unsigned w13_phased32 = 4 * S.act_padded(32) + 1 * 4 * S.compact_tile(64) + 512;
    print_lds_case("W13 Rows=32 phased+compact", w13_phased32);
    check(w13_phased32 <= 4 * 32768 && lds_wgs_per_wgp(w13_phased32) >= 4,
          "W13 Rows32 phased fits 4 LDS WGs if VGPR<=192");
    std::printf("  phased W13 Rows32 needs 4 WGs -> VGPR<=192; 3 WGs -> VGPR<=240\n");
    // 2) Exact BF16 scale storage (all scales are power-of-two values; bit-exact).
    // W13: act scales 4*128 -> 4*64 (save256); tile scale bn*2 vs bn*4 (save bn*2 per panel)
    unsigned w13_bf16 = w13_32 - 4 * 64 - 8 * 64 * 2;  // still padded Tile but bf16 scale; act scale bf16
    unsigned w2_bf16 = w2_32 - 4 * 64 - 4 * 128 * 2;
    // Better exact: compact tile removes 32B pad + bf16 scales
    unsigned w13_bf16_compact = w13_32 - 4 * 64 - 8 * (64 * 2 + 32);
    unsigned w2_bf16_compact = w2_32 - 4 * 64 - 4 * (128 * 2 + 32);
    print_lds_case("W13 Rows=32 bf16 scales", w13_bf16);
    print_lds_case("W2  Rows=32 bf16 scales", w2_bf16);
    print_lds_case("W13 Rows=32 bf16+compact", w13_bf16_compact);
    print_lds_case("W2  Rows=32 bf16+compact", w2_bf16_compact);
    check(lds_wgs_per_wgp(w13_bf16_compact) == 3 && lds_wgs_per_wgp(w2_bf16_compact) == 3,
          "exact bf16 scale+compact crosses 3-WG cliff both");
    // 3) Remove weight-scale float table from LDS entirely (defer decode to use site).
    unsigned w13_noscale = 4 * S.act_padded(32) + 8 * S.data_only_tile(64) + 512;
    unsigned w2_noscale = 4 * S.act_padded(32) + 4 * S.data_only_tile(128);
    print_lds_case("W13 Rows=32 no LDS scale table", w13_noscale);
    print_lds_case("W2  Rows=32 no LDS scale table", w2_noscale);
    check(lds_wgs_per_wgp(w13_noscale) == 3 && lds_wgs_per_wgp(w2_noscale) == 3,
          "data-only weight LDS crosses 3-WG cliff both");

    // VGPR granule occupancy cliffs (1536 physical VGPRs/SIMD, granule 24, 8-wave WG over 4 SIMDs).
    std::printf("VGPR cliff model: 8-wave WG over 4 SIMDs, granule 24, total 1536/SIMD\n");
    struct V { unsigned v, waves, wgs; };
    V vs[] = {{96,16,8},{120,12,6},{144,10,5},{168,9,4},{192,8,4},{216,7,3},{240,6,3},{241,5,2},{256,5,2}};
    for (auto v : vs) {
        unsigned wv = waves_per_simd(v.v), wg = wgs_per_wgp_8wave(v.v);
        std::printf("  VGPR %3u -> aligned %3u, waves/SIMD=%2u, WGs/WGP=%u\n", v.v, align24(v.v), wv, wg);
        check(wv == v.waves && wg == v.wgs, "VGPR occupancy cliff table");
    }
    check(wgs_per_wgp_8wave(240) == 3 && wgs_per_wgp_8wave(241) == 2,
          "register cliff at 241 VGPR drops 3 WGs -> 2 WGs");
    check(wgs_per_wgp_8wave(192) == 4 && wgs_per_wgp_8wave(193) == 3,
          "register cliff at 193 VGPR drops 4 WGs -> 3 WGs");

    // Scale-layout bank check: padded padding vs CompactTile XOR (Lanes=4).
    auto scale_row_compact = [](unsigned row, unsigned slot) { return row ^ (slot * 8u); };
    for (unsigned bn : {64u, 128u}) {
        unsigned tile_pad_words = S.tile_padded(bn) / 4;
        unsigned compact_words = S.compact_tile(bn) / 4;
        for (unsigned slot = 0; slot < 4; ++slot) {
            bool distinct = true, distinct_noxor = true;
            unsigned bank_pad[32]{}, bank_xor[32]{}, bank_bad[32]{};
            for (unsigned c = 0; c < bn; ++c) {
                unsigned at = scale_row_compact(c, slot);
                if (at >= bn || scale_row_compact(at, slot) != c) distinct = false;
                unsigned bp = (slot * tile_pad_words + c) % 32;
                unsigned bx = (slot * compact_words + at) % 32;
                unsigned bb = (slot * compact_words + c) % 32;
                bank_pad[bp]++; bank_xor[bx]++; bank_bad[bb]++;
            }
            (void)distinct_noxor;
            // 8-lane phase of stage_weight: rows 0,0,0,0,1,1,1,1, slots 0..3.
            unsigned seen_pad[32]{}, seen_xor[32]{}, seen_bad[32]{};
            for (unsigned lane = 0; lane < 8; ++lane) {
                unsigned c = lane / 4, sl = lane % 4;
                unsigned at = scale_row_compact(c, sl);
                seen_pad[(sl * tile_pad_words + c) % 32]++;
                seen_xor[(sl * compact_words + at) % 32]++;
                seen_bad[(sl * compact_words + c) % 32]++;
            }
            bool pad_ok = true, xor_ok = true, bad_conflict = false;
            for (unsigned b = 0; b < 32; ++b) {
                pad_ok &= seen_pad[b] <= 1;
                xor_ok &= seen_xor[b] <= 1;
                bad_conflict |= seen_bad[b] > 1;
            }
            check(distinct && pad_ok && xor_ok, "scale row XOR permutation and bank-clean writes");
            check(bad_conflict, "countercase: CompactTile without scale XOR collides on scale writes");
        }
    }
    note("CompactTile weight_scale_row(c,slot)=c^(slot*8) is in-range, invertible, bank-clean");
}

// ---------------- FLAT vs GLOBAL wait-counter model ----------------
static void test_wait_counters() {
    // Abstract counter model from RDNA3.5 ISA 5.6/11.1.1/11.1.2:
    //   FLAT load increments VMcnt and LGKMcnt; GLOBAL load increments VMcnt only.
    //   LDS consumer wait lgkmcnt(0) waits for all LGKMcnt events (including FLAT).
    // Prefetch issues at cycle 0 and completes at cycle 10. Twelve LDS-dependent
    // compute operations issue one per cycle; every LDS wait scans lgkmcnt(0).
    // Deterministic illustrative model only (not a hardware cycle measurement).
    auto run = [](bool flat) {
        bool vm_pending = true, lgkm_pending = flat;
        auto complete_at = [&](int cycle) {
            if (cycle >= 10) { vm_pending = false; lgkm_pending = false; }
        };
        int cycle = 0, stall = 0;
        complete_at(cycle);
        for (int r = 0; r < 12; ++r) {
            if (flat) {
                while (lgkm_pending) { ++stall; ++cycle; complete_at(cycle); }
            } else {
                // Even with a global prefetch, an LDS-dependent instruction's
                // lgkmcnt wait sees lgkm=0 and does not stall on the VMEM load.
                bool lds_ready = true;
                (void)lds_ready;
            }
            ++cycle;  // LDS read + WMMA issue
            complete_at(cycle);
        }
        while (vm_pending) { ++stall; ++cycle; complete_at(cycle); }
        return std::pair<int, int>(cycle, stall);
    };
    auto flat_r = run(true), global_r = run(false);
    std::printf("Wait-counter model (prefetch latency 10, 12 LDS-dependent compute cycles):\n");
    std::printf("  flat prefetch:   finish cycle %d, stall %d\n", flat_r.first, flat_r.second);
    std::printf("  global prefetch: finish cycle %d, stall %d\n", global_r.first, global_r.second);
    check(flat_r.second > 0 && global_r.second == 0 && global_r.first < flat_r.first,
          "flat load increments lgkmcnt and is drained by LDS wait; global does not");
    note("RDNA3.5 ISA 11.1.1/11.1.2: FLAT increments VMcnt+LGKMcnt and uses LDS bandwidth; GLOBAL uses VMcnt only");
}

int main() {
    std::fesetround(FE_TONEAREST);
    std::printf("D71 CPU model (exactness=%d, rounding=%d)\n", FE_TONEAREST, std::fegetround());
    test_numerics();
    test_lane_maps();
    test_lds_occupancy();
    test_wait_counters();
    std::printf("failures=%d\n", failures);
    return failures ? 1 : 0;
}
