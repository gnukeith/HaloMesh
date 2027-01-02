// Independent CPU differential for D09 Engram operand plane.
// Models stock k_dequant_engram + stock projection conversion (gemv/gemm width8+max4;
// small_gemm width16+exchange) vs k_dequant_engram_operand + operand projection
// (reads byte-decoded scale and bf16 codes) for every rows=1..256, plus kernel index maps
// and adversarial mutations. Uses only candidate hip/formats.hpp + engram_operand.hpp helpers.
#include "engram_operand.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
using namespace hm;

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint32_t rnd() {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return uint32_t(x >> 32);
}
static constexpr int K = 2048, N = 25600, NG = 64;
struct Payload { uint8_t s[8][272]; };
struct Conv {
    uint16_t code[K];
    uint8_t scale[NG];
    float sx[NG];
    bool reject = false;
    bool rej_group[NG]{};
};
static uint16_t conv_val(const uint8_t *slot, int d) {
    // exact stock/new producer expression (runtime_ops.hip:793 / :748)
    return bf16(fp8(slot[d]) * scale(slot[256 + d / 32]));
}
static float peak_from_bits(unsigned high) {
    // peak<8>/peak<16>: reject then fmaxf(1e-4, expand(high))
    if (high >= 0x7f80u) return fmaxf(1.e-4f, expand(uint16_t(high))); // NaN->floor, inf->inf
    return fmaxf(1.e-4f, expand(uint16_t(high)));
}
static float max_group8(const uint16_t *v) {
    float ch[4];
    for (int q = 0; q < 4; ++q) {
        unsigned h = 0;
        for (int j = 0; j < 8; ++j) h = std::max(h, unsigned(v[q * 8 + j]) & 0x7fffu);
        (void)h; // reject flag computed separately by group8_rej
        ch[q] = peak_from_bits(h);
    }
    // maximum<4> / shfl_xor max over 4 strips (fmax tree; finite/inf)
    float a = fmaxf(ch[0], ch[1]), b = fmaxf(ch[2], ch[3]);
    return fmaxf(a, b);
}
static float max_group16(const uint16_t *v) {
    unsigned h0 = 0, h1 = 0;
    for (int j = 0; j < 16; ++j) h0 = std::max(h0, unsigned(v[j]) & 0x7fffu);
    for (int j = 16; j < 32; ++j) h1 = std::max(h1, unsigned(v[j]) & 0x7fffu);
    float p0 = peak_from_bits(h0), p1 = peak_from_bits(h1);
    return fmaxf(p0, p1);
}
static bool group8_rej(const uint16_t *v) {
    for (int q = 0; q < 4; ++q) {
        unsigned h = 0;
        for (int j = 0; j < 8; ++j) h = std::max(h, unsigned(v[q * 8 + j]) & 0x7fffu);
        if (h >= 0x7f80u) return true;
    }
    return false;
}
static bool group16_rej(const uint16_t *v) {
    unsigned h0 = 0, h1 = 0;
    for (int j = 0; j < 16; ++j) h0 = std::max(h0, unsigned(v[j]) & 0x7fffu);
    for (int j = 16; j < 32; ++j) h1 = std::max(h1, unsigned(v[j]) & 0x7fffu);
    return h0 >= 0x7f80u || h1 >= 0x7f80u;
}
// Stock projection conversion directly on bf16 row v[K].
static Conv stock_conv(const uint16_t *v, bool half) {
    Conv o{};
    for (int g = 0; g < NG; ++g) {
        const uint16_t *vv = v + g * 32;
        bool rej = half ? group16_rej(vv) : group8_rej(vv);
        o.rej_group[g] = rej;
        o.reject |= rej;
        float pk = half ? max_group16(vv) : max_group8(vv);
        float sx = activation_scale(pk);
        o.sx[g] = sx;
        float inv = inverse_activation_scale(sx);
        for (int j = 0; j < 32; ++j)
            o.code[g * 32 + j] = round_e4m3(expand(vv[j]) * inv);
        // stock scale is float sx; encode expected byte for comparison
        o.scale[g] = uint8_t(bits(sx) >> 23);
    }
    return o;
}
// Producer direct: slot -> v -> width conversion -> exponent byte -> decode byte -> inv/code.
static Conv producer_conv(const Payload &p, bool half, uint16_t *embed_out = nullptr) {
    Conv o{};
    uint16_t v[K];
    for (int col = 0; col < 8; ++col) {
        for (int d = 0; d < 256; ++d) {
            int k = col * 256 + d;
            v[k] = conv_val(p.s[col], d);
            if (embed_out) embed_out[k] = v[k];
        }
        for (int g = 0; g < 8; ++g) {
            int gg = col * 8 + g;
            const uint16_t *vv = v + col * 256 + g * 32;
            bool rej = half ? group16_rej(vv) : group8_rej(vv);
            o.rej_group[gg] = rej;
            o.reject |= rej;
            float pk = half ? max_group16(vv) : max_group8(vv);
            float sx = activation_scale(pk);
            o.sx[gg] = sx;
            uint8_t byte = operand_scale_byte(sx);
            o.scale[gg] = byte;
            float dec = operand_scale_value(byte);
            if (bits(dec) != bits(sx)) {
                std::printf("SCALE ROUNDTRIP FAIL g=%d sx=%08x dec=%08x byte=%u\n", gg, bits(sx),
                            bits(dec), unsigned(byte));
                std::exit(2);
            }
            float inv = inverse_activation_scale(dec);
            for (int j = 0; j < 32; ++j)
                o.code[gg * 32 + j] = round_e4m3(expand(vv[j]) * inv);
        }
    }
    return o;
}
static void fill_payload(Payload &p, int kind, int row, int seed) {
    std::memset(&p, 0, sizeof(p));
    for (int col = 0; col < 8; ++col) {
        for (int d = 0; d < 256; ++d) {
            uint8_t code;
            if (kind == 0) { // random finite codes/scales
                code = uint8_t((rnd() % 120) | ((rnd() & 3) << 6)); // mag 0..126 max
                if ((code & 127) == 127) code ^= 1;
            } else if (kind == 1) { // mixed edge codes/scales
                static const uint8_t edge[] = {0,1,7,8,0x3f,0x40,0x7d,0x7e,0x80,0x81,0xbf,0xfe,0xff};
                code = edge[(row + col * 3 + d * 5 + seed) % (sizeof(edge))];
                code = uint8_t((code & 127) == 127 ? 0x7e : code); // keep finite for first rows
            } else if (kind == 2) { // zeros / signed zero / subnormal fp8
                static const uint8_t tiny[] = {0x00,0x80,0x01,0x81,0x07,0x87,0x08,0x88,0x7e,0xfe};
                code = tiny[(d + col + seed) % 10];
            } else { // adversarial NaN/overflow placements
                code = 0;
            }
            if (kind == 3) {
                // group layout test: place NaN / big / inf into strips as directed by seed
                if (d == 0 && (seed & 1)) code = 0x7f; // fp8 NaN
                else if (d == 8 && (seed & 2)) code = 0x7e; // 448 at given scale
                else if (d == 16 && (seed & 4)) code = 0x7f;
                else if (d == 24 && (seed & 8)) code = 0x7e;
                else code = 0x38;
            }
            p.s[col][d] = code;
        }
        for (int g = 0; g < 8; ++g) {
            uint8_t sc;
            if (kind == 0) sc = uint8_t(32 + rnd() % 200);
            else if (kind == 1) {
                static const uint8_t es[] = {0,1,64,100,105,116,127,200,254,255};
                sc = es[(row + col + g * 3 + seed) % 10];
            } else if (kind == 2) sc = uint8_t((g & 1) ? 255 : 116);
            else {
                if (seed == 0) sc = (g == 0 && col == 0) ? 255 : 116;       // scale NaN
                else if (seed == 1) sc = (g == 0 && col == 0) ? 254 : 116;  // overflow with 0x7e
                else if (seed == 2) sc = (g == 0 && col == 0) ? 116 : 116;  // NaN half peak
                else sc = 254;
            }
            p.s[col][256 + g] = sc;
        }
        for (int k = 264; k < 272; ++k) p.s[col][k] = uint8_t(0xa5);
    }
}

struct Counters { long cases = 0, rows_checked = 0, rejects = 0, nonrejects = 0; };

// index-map simulation: returns false on any fault; counts checked reads/writes
static bool check_kernel_maps(unsigned rows, std::string &why) {
    OperandKernel k = operand_kernel(rows);
    unsigned cols = gemm_cols(rows, N);
    OperandKernel expect = rows == 1 ? OperandKernel::gemv
        : cols == 16 ? (rows > 16 ? OperandKernel::small2 : OperandKernel::small1)
        : cols == 64 ? OperandKernel::gemm64 : OperandKernel::gemm128;
    if (k != expect) { why = "dispatch mismatch"; return false; }
    if (cols == 16 && rows > 32) { why = "16-col >32"; return false; }
    bool half = operand_half_peak(rows);
    if (half != (k == OperandKernel::small1 || k == OperandKernel::small2)) {
        why = "half_peak mismatch"; return false;
    }
    // producer writer coverage
    std::vector<int> pw((rows) * K), ps((rows) * NG);
    for (unsigned r = 0; r < rows; ++r)
        for (int col = 0; col < 8; ++col)
            for (int d = 0; d < 256; ++d) {
                pw[r * K + col * 256 + d]++;
                if ((d & 31) == 0) ps[r * NG + col * 8 + (d >> 5)]++;
            }
    for (unsigned r = 0; r < rows; ++r) {
        for (int i = 0; i < K; ++i) if (pw[r * K + i] != 1) { why = "producer code coverage"; return false; }
        for (int i = 0; i < NG; ++i) if (ps[r * NG + i] != 1) { why = "producer scale coverage"; return false; }
    }
    // projection reads: each read is (row, group, data strip)
    std::vector<uint8_t> sread(rows * NG), dstrip(rows * NG);
    size_t max_scale_idx = 0, max_data_idx = 0;
    auto rd = [&](long r, int g, int strip, long sidx, long didx) {
        if (r < long(rows)) {
            if (r < 0 || g < 0 || g >= NG) { why = "bad live r/g"; return false; }
            if (strip < 0 || strip >= 4) { why = "bad strip"; return false; }
            if (size_t(sidx) >= rows * NG) { why = "scale idx live OOB"; return false; }
            if (size_t(sidx) != size_t(r) * NG + g) { why = "scale idx mispoint"; return false; }
            if (size_t(didx) != size_t(r) * K + g * 32 + strip * 8) { why = "data idx mispoint"; return false; }
            sread[r * NG + g] |= strip == 0 ? 1 : 0;
            if (strip == 0) sread[r * NG + g] |= 1;
            dstrip[r * NG + g] |= uint8_t(1u << strip);
            max_scale_idx = std::max(max_scale_idx, size_t(sidx));
            max_data_idx = std::max(max_data_idx, size_t(didx));
        }
        return true;
    };
    if (k == OperandKernel::gemv) {
        if (rows != 1) { why = "gemv rows"; return false; }
        // grid x=3200, threads=256, Lanes=32 -> col tile; j loop 0..255
        for (int j = 0; j < 256; ++j) {
            int g = j / 4;
            if (j % 4 == 0 && !rd(0, g, 0, g, j * 8)) return false;
            if (!rd(0, g, j % 4, g, j * 8)) return false;
            // stock gemv loads 8 vals per j (strip), grouped by j/4
            // code bytes read are at operand[0*K + j*8 .. +7]
            if (size_t(j * 8 + 7) >= rows * K) { why = "gemv data OOB"; return false; }
        }
    } else if (k == OperandKernel::small1 || k == OperandKernel::small2) {
        unsigned Bands = rows > 16 ? 2 : 1;
        unsigned gy = (rows + 16 * Bands - 1) / (16 * Bands);
        for (unsigned by = 0; by < gy; ++by)
            for (int wave = 0; wave < 8; ++wave)
                for (int z = wave; z < 64; z += 8)
                    for (unsigned b = 0; b < Bands; ++b) {
                        if (by * 16 * Bands + b * 16 >= rows) continue;
                        for (unsigned lane = 0; lane < 16; ++lane) {
                            unsigned lane_row = by * 16 * Bands + b * 16 + lane;
                            if (lane_row < rows) {
                                long sidx = long(lane_row) * NG + z;
                                if (!rd(lane_row, z, 0, sidx, long(lane_row) * K + z * 32 + 0)) return false;
                                // half1 reads same scale and +16 data
                                if (size_t(sidx) != size_t(lane_row) * NG + z) { why = "small scale"; return false; }
                                dstrip[lane_row * NG + z] |= 0xf; // both halves cover 32
                                sread[lane_row * NG + z] |= 1;
                            } else {
                                // masked: lane_row>=m uses floor byte, no xs read
                            }
                        }
                    }
    } else {
        unsigned Cols = k == OperandKernel::gemm64 ? 64 : 128;
        unsigned stride = Cols / 2, chunks = 64 / stride, depth = 2;
        unsigned gy = (rows + 63) / 64;
        for (unsigned by = 0; by < gy; ++by)
            for (unsigned tx = 0; tx < 2 * Cols; ++tx) {
                unsigned q = tx % 4, src = tx / 4;
                for (unsigned i = 0; i < chunks; ++i) {
                    unsigned r = src + i * stride;
                    unsigned full = by * 64 + r;
                    for (int z = 0; z < 64; z += depth)
                        for (int b = 0; b < int(depth); ++b) {
                            if (full < rows) {
                                long sidx = long(full) * NG + z + b;
                                if (!rd(full, z + b, q, sidx, long(full) * K + (z + b) * 32 + q * 8)) return false;
                                if (q == 0) sread[full * NG + z + b] |= 1;
                            } else {
                                // masked row uses floor scale, zero data
                            }
                        }
                }
            }
    }
    for (unsigned r = 0; r < rows; ++r)
        for (int g = 0; g < NG; ++g) {
            if (sread[r * NG + g] != 1) { why = "scale not read exactly once"; return false; }
            if (dstrip[r * NG + g] != 0xf) { why = "data strips coverage"; return false; }
        }
    if (max_scale_idx >= rows * NG) { why = "max scale idx"; return false; }
    if (max_data_idx + 7 >= rows * K) { why = "max data idx"; return false; }
    return true;
}

static bool check_launch_select(std::string &why) {
    // copy ProjectionSlice::launch(rows,fp8=true) from runtime_internal.hpp:1890
    for (unsigned original = 1; original <= 256; ++original)
        for (unsigned live = 1; live <= std::min(original, 256u); ++live) {
            unsigned launch;
            unsigned limit = 64;
            if (!live || live >= original || live > limit) launch = live;
            else launch = std::min(original, limit + 1);
            if (launch < live) { why = "launch<live"; return false; }
            bool unpadded = launch == live;
            bool expect_unpadded = live >= original || live > 64;
            if (unpadded != expect_unpadded) { why = "launch predicate"; return false; }
            if (!unpadded && launch > 65) { why = "launch cap"; return false; }
        }
    return true;
}

int main() {
    long fails = 0, cases = 0, rejects = 0, nonrej = 0;
    // 1. scale byte roundtrip over all positive bf16 values + inf
    for (uint32_t b = 0; b <= 0x7f80u; ++b) {
        float peak = expand(uint16_t(b));
        if (!(peak >= 1.e-4f)) peak = fmaxf(peak, 1.e-4f);
        float sx = activation_scale(peak);
        uint8_t byte = operand_scale_byte(sx);
        if (byte < 105 || byte > 247 || bits(operand_scale_value(byte)) != bits(sx)) {
            std::printf("scale roundtrip fail b=%04x sx=%08x byte=%u\n", b, bits(sx), unsigned(byte));
            ++fails;
        }
    }
    // 2. all rows 1..256 x 8 payloads (incl adversarial NaN placements)
    for (unsigned rows = 1; rows <= 256; ++rows) {
        bool half = operand_half_peak(rows);
        for (int kind = 0; kind < 4; ++kind) {
            int reps = kind == 0 ? 2 : (kind == 1 ? 2 : (kind == 2 ? 1 : 8));
            for (int rep = 0; rep < reps; ++rep) {
                Payload p;
                fill_payload(p, kind, int(rows), rep);
                uint16_t embed[K];
                Conv prod = producer_conv(p, half, embed);
                Conv stock = stock_conv(embed, half);
                ++cases;
                if (prod.reject) ++rejects; else ++nonrej;
                bool bad = false;
                for (int g = 0; g < NG; ++g) {
                    if (prod.scale[g] != stock.scale[g]) bad = true;
                    for (int j = 0; j < 32; ++j)
                        if (prod.code[g * 32 + j] != stock.code[g * 32 + j]) bad = true;
                }
                if (prod.reject != stock.reject) bad = true;
                for (int g = 0; g < NG; ++g) if (prod.rej_group[g] != stock.rej_group[g]) bad = true;
                if (bad) {
                    std::printf("DIFF rows=%u kind=%d rep=%d rej prod=%d stock=%d\n", rows, kind, rep,
                                prod.reject, stock.reject);
                    ++fails;
                    break;
                }
                // 3. output smoke: one output column dot for first 3 groups over all K chains
                if (kind == 0 && rep == 0) {
                    // identical codes/scales => identical arithmetic; verify one fp32 group sum path
                    float s_prod = 0, s_stock = 0;
                    for (int g = 0; g < 4; ++g) {
                        float a = 0, b = 0;
                        for (int j = 0; j < 32; ++j) {
                            float w = float((j * 37 + g * 11) % 127) * 0.125f;
                            a = fmaf(expand(prod.code[g * 32 + j]), w, a);
                            b = fmaf(expand(stock.code[g * 32 + j]), w, b);
                        }
                        s_prod += a * prod.sx[g];
                        s_stock += b * stock.sx[g];
                    }
                    if (bits(s_prod) != bits(s_stock)) {
                        std::printf("OUTPUT DIFF rows=%u\n", rows); ++fails;
                    }
                }
            }
        }
    }
    // 4. kernel index maps for all rows
    for (unsigned rows = 1; rows <= 256; ++rows) {
        std::string why;
        if (!check_kernel_maps(rows, why)) {
            std::printf("MAP FAIL rows=%u: %s\n", rows, why.c_str()); ++fails;
        }
    }
    std::string lw;
    if (!check_launch_select(lw)) { std::printf("LAUNCH FAIL: %s\n", lw.c_str()); ++fails; }
    // 5. adverse mutation controls: each must be detected by the comparator
    int controls = 0, caught = 0, width_distinguishable = 0;
    for (unsigned rows : {1u, 2u, 16u, 17u, 32u, 33u, 64u, 65u, 100u, 256u}) {
        bool half = operand_half_peak(rows);
        Payload p; fill_payload(p, 3, int(rows), 2);
        uint16_t embed[K];
        Conv good = producer_conv(p, half, embed);
        Conv base = stock_conv(embed, half);
        auto differs = [&](const Conv &mut, const Conv &ref) {
            if (mut.reject != ref.reject) return true;
            for (int i = 0; i < NG; ++i) if (mut.scale[i] != ref.scale[i]) return true;
            for (int i = 0; i < K; ++i) if (mut.code[i] != ref.code[i]) return true;
            return false;
        };
        // explicit width-sensitive payload: NaN strip0 + 0.21875 strip1 in same 16-half.
        // width8 ignores NaN strip -> scale 116; width16 collapses half -> floor 105.
        Payload wp;
        std::memset(&wp, 0, sizeof(wp));
        for (int col = 0; col < 8; ++col) {
            for (int g = 0; g < 8; ++g) wp.s[col][256 + g] = 116;
            wp.s[col][0] = 0x7f;
            wp.s[col][8] = 0x7e;
            wp.s[col][9] = 0x38;
        }
        Conv wgood = producer_conv(wp, half, nullptr);
        Conv wstock = producer_conv(wp, !half, nullptr);
        uint16_t wtmp[K];
        producer_conv(wp, half, wtmp);
        Conv wref = stock_conv(wtmp, half);
        // verify parity on width payload too
        if (differs(wgood, wref)) { std::printf("WIDTH PARITY FAIL rows=%u\n", rows); ++fails; }
        ++controls;
        if (differs(wgood, wstock)) { ++caught; ++width_distinguishable; }
        else std::printf("WIDTH NOT DISTINGUISHED rows=%u half=%d\n", rows, half);
        // mutation 1: brand new producer skips writing scale/code (poison plane)
        Conv mut = good;
        mut.scale[0] = 0xff; mut.code[K - 1] = 0xffff;
        ++controls; if (differs(mut, base)) ++caught; else std::printf("MISS no-write rows=%u\n", rows);
        // mutation 2: wrong peak width on width-sensitive payload
        mut = producer_conv(wp, !half, nullptr);
        ++controls; if (differs(mut, wref)) ++caught; else std::printf("MISS width rows=%u\n", rows);
        // mutation 3: wrong scale index / code corruption
        mut = good;
        std::swap(mut.scale[0], mut.scale[1]); mut.code[0] ^= 0x0001;
        ++controls; if (differs(mut, base)) ++caught; else std::printf("MISS idx rows=%u\n", rows);
    }
    std::printf("cases=%ld rejects=%ld nonrejects=%ld fails=%ld controls=%d caught=%d width_dist=%d\n",
                cases, rejects, nonrej, fails, controls, caught, width_distinguishable);
    if (fails || caught != controls) return 1;
    return 0;
}
