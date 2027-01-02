// X04: CPU differential for the v8 MoE W13 -> W2 intermediate barrier.
//
// Ports, from reference-v8/kernels/hip/linear.hip and formats.hpp:
//   bf16 / expand                       formats.hpp:58-72
//   activation_scale / inverse /        formats.hpp:174-180
//   round_e4m3                          formats.hpp:184-189
//   scale(ue8m0)                        formats.hpp:74-77
//   quant_pair / quant_group            linear.hip:681-695
//   dot_mxfp4_loaded / group_product    linear.hip:95-108, 1075-1081
//   sum_wave<W>                         wave.hpp:52-61
//   finish_hidden / projected_swiglu    linear.hip:793-796, formats.hpp:246-254
//   dedup_rows W13 lane map             linear.hip:2094-2177  (32 lanes, ascending)
//   dedup_rows W2 lane map              linear.hip:2094-2171  ( 8 lanes, ascending)
//   projection<false,true> W2 lane map  linear.hip:750-784    ( 8 lanes, ascending)
//   hidden_value Fast W13 lane map      linear.hip:798-845    (32 lanes, ascending)
//   dedup_reduce                        linear.hip:2386-2396
//   expert_order                        selection.hpp:91-105
//   route_weight                        grouped.hpp:15-18
//
// Synthetic weights and activations only. No model weights, no HIP, no network.
// Build: g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra \
//            -o w13_w2_stream w13_w2_stream.cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

// ---------------------------------------------------------------- geometry
// runtime_internal.hpp:50,236 and loader.cpp:609-640 (rank-local intermediate).
constexpr unsigned K_HIDDEN = 5120;
constexpr unsigned LOCAL_INTER = 768;         // kMoeInter / 3
constexpr unsigned EXPERTS = 384;
constexpr unsigned TOPK = 6;
constexpr unsigned KG = K_HIDDEN / 32;        // 160 W13 K groups
constexpr unsigned HG = LOCAL_INTER / 32;     // 24  W2 K groups
constexpr unsigned SHARED = EXPERTS;          // sentinel id
constexpr int kGroupBytes = 68;               // HM_GROUP_BYTES

// -------------------------------------------------------------- bit helpers
inline u32 fbits(float x) { u32 u; std::memcpy(&u, &x, 4); return u; }
inline float bitsf(u32 u) { float x; std::memcpy(&x, &u, 4); return x; }

inline u16 bf16(float f) {                    // formats.hpp:68-72
    u32 u = fbits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return u16((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float expand(u16 b) { return bitsf(u32(b) << 16); }

inline float scale_ue8m0(u8 s) {              // formats.hpp:74-77
    if (s == 255) return bitsf(0x7fc00000u);
    return bitsf(s ? u32(s) << 23 : 0x00400000u);
}

inline float activation_scale(float peak) {   // formats.hpp:174-176
    u32 u = fbits(peak);
    u32 e = ((u + 0x1fffffu) & 0x7f800000u) - (8u << 23);
    return bitsf(e);
}
inline float inverse_activation_scale(float s) { return bitsf((254u << 23) - fbits(s)); }

inline u16 round_e4m3(float x) {              // formats.hpp:184-189
    float mag = std::fabs(x);
    u32 exponent = fbits(std::fmax(mag, 0x1p-6f)) & 0x7f800000u;
    float bias = bitsf(exponent + (20u << 23));
    return u16((fbits((mag + bias) - bias) | (fbits(x) & 0x80000000u)) >> 16);
}

inline float swiglu(float gate, float up) {   // formats.hpp:246-250
    gate = std::fmin(gate, 10.0f);
    up = std::fmax(-10.0f, std::fmin(10.0f, up));
    return (gate / (1.0f + std::exp(-gate))) * up;
}
inline float projected_swiglu(float gate, float up) {   // formats.hpp:252-254
    return swiglu(expand(bf16(gate)), expand(bf16(up)));
}

// ---------------------------------------------------------- deterministic RNG
inline u32 mix(u32 h) {
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return h;
}
inline u32 hash4(u32 a, u32 b, u32 c, u32 d) {
    return mix(mix(mix(mix(0x9E3779B9u ^ a) ^ (b + 0x85EBCA6Bu)) ^ (c + 0xC2B2AE35u)) ^
               (d + 0x27D4EB2Fu));
}
inline float unit(u32 h) { return float(h & 0xFFFFFFu) / float(0xFFFFFFu); }

// ------------------------------------------------- synthetic weight/activation
// E2M1 magnitudes, formats.hpp:84-88 (fp4). Values are exact in FP16 and FP32.
inline float e2m1(unsigned nib) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = mag[nib & 7u];
    return (nib & 8u) ? -v : v;
}
// E4M3 decode, formats.hpp:191-196 (fp8), finite codes only.
inline float e4m3(unsigned code) {
    unsigned m = code & 127u;
    float mag = m < 8u ? float(m) * 0x1p-9f : bitsf((m + 960u) << 20);
    if (m == 127u) mag = bitsf(0x7fc00000u);
    return (code & 128u) ? -mag : mag;
}

// Routed expert matrices are MXFP4 (E2M1 + UE8M0 per 32). Shared expert
// matrices are FP8 E4M3 with a [n/32, blocks] UE8M0 grid (decode_group<true>,
// factor<true>: weight_code index is (row/32)*blocks + b).
enum : unsigned { W1 = 0, W3 = 1, W2M = 2 };

// W1/W3 must keep gate/up inside the SwiGLU clamp (|g|,|u| < 10) or every
// hidden value saturates and the test stops discriminating. W2 has no such
// clamp, so it carries the dynamic range that real MXFP4 block scales and
// real per-expert output norms actually have.
inline int expert_w2_offset(unsigned expert) {
    return int(mix(expert * 2654435761u + 99u) % 41u) - 20;   // 2^-20 .. 2^+20
}
inline unsigned weight_scale_code(unsigned expert, unsigned mat, unsigned row, unsigned b) {
    bool shared = expert == SHARED;
    unsigned r = shared ? row / 32u : row;
    u32 h = hash4(expert, mat * 7919u + 13u, r, b);
    if (mat != W2M) return 110u + (h % 9u);            // 2^-17 .. 2^-9
    int code = 110 + int(h % 9u) + int((h >> 8) % 41u) - 20 + expert_w2_offset(expert);
    if (code < 2) code = 2;
    if (code > 250) code = 250;
    return unsigned(code);                              // 2^-55 .. 2^+31
}
inline float weight_factor(unsigned expert, unsigned mat, unsigned row, unsigned b) {
    return scale_ue8m0(u8(weight_scale_code(expert, mat, row, b)));
}
inline float weight_value(unsigned expert, unsigned mat, unsigned row, unsigned b, unsigned j) {
    u32 h = hash4(expert, mat * 104729u + 7u, row * 5120u + b, j);
    if (expert == SHARED) {
        // v8 rejects the E4M3 NaN encodings in decode_group (fp8_nan_flags,
        // linear.hip:1071). A shipped checkpoint never contains them, so the
        // synthetic generator skips m == 127 rather than exercising the reject.
        unsigned m = h & 0x7fu;
        if (m == 127u) m = 126u;
        return e4m3(m | ((h & 0x100u) ? 0x80u : 0u));
    }
    return e2m1(h & 15u);
}

// ------------------------------------------------------- 68-byte group model
struct Group {
    float pairs[32];   // 16 FP16 pairs widened to float; pair p = (x[2p], x[2p+1])
    float scale;
};
static_assert(sizeof(Group) != kGroupBytes, "Group here is a float model, not the 68B struct");

// v_dot2_f32_f16 model: FP16 operands, products exact in FP32, the two products
// summed with one rounding, then added to the accumulator with a second rounding.
// Both variants under test call this identically, so the reordering verdict is
// independent of this convention; it only has to be fixed.
inline float fdot2(float a0, float a1, float b0, float b1, float acc) {
    float s = a0 * b0 + a1 * b1;
    return acc + s;
}

// linear.hip:1075-1081 and 95-108.
inline float group_product(const Group &x, const Group &w) {
    float part[4] = {0.f, 0.f, 0.f, 0.f};
    for (unsigned i = 0; i < 16; ++i)
        part[i % 4] = fdot2(x.pairs[2 * i], x.pairs[2 * i + 1], w.pairs[2 * i], w.pairs[2 * i + 1],
                            part[i % 4]);
    float t = (part[0] + part[1]) + (part[2] + part[3]);
    return (t * x.scale) * w.scale;
}

// wave.hpp:52-61. Descending XOR tree, then the two DPP adds round separately.
inline float sum_wave(float *v, unsigned width) {
    for (unsigned mask = 16; mask >= 1; mask >>= 1) {
        if (mask >= width) continue;
        float nv[32];
        for (unsigned l = 0; l < width; ++l) nv[l] = v[l] + v[l ^ mask];
        for (unsigned l = 0; l < width; ++l) v[l] = nv[l];
    }
    return v[0];
}

// linear.hip:681-695. One activation_scale over 32 values, round_e4m3, 16 pairs.
inline bool quant_group(const float *v32, Group &dst) {
    float peak = 1.0e-4f;
    for (unsigned j = 0; j < 32; ++j) {
        if (!std::isfinite(v32[j])) return false;   // reject(err)
        peak = std::fmax(peak, std::fabs(v32[j]));
    }
    float s = activation_scale(peak);
    float inv = inverse_activation_scale(s);
    for (unsigned j = 0; j < 32; ++j) dst.pairs[j] = expand(round_e4m3(v32[j] * inv));
    dst.scale = s;
    return true;
}
// Same, but with the quantization-group bound broken: 8-wide scales.
inline bool quant_group_split8(const float *v32, Group &dst) {
    for (unsigned j = 0; j < 32; ++j) {
        float peak = 1.0e-4f;
        for (unsigned t = (j / 8) * 8; t < (j / 8) * 8 + 8; ++t) {
            if (!std::isfinite(v32[t])) return false;
            peak = std::fmax(peak, std::fabs(v32[t]));
        }
        float s = activation_scale(peak);
        dst.pairs[j] = expand(round_e4m3(v32[j] * inverse_activation_scale(s)));
        if (!(j % 8)) dst.scale = s;   // only one scale survives in the 68B layout
    }
    return true;
}

// ---------------------------------------------------------- lane ownership
// The only thing a streaming consumer is allowed to change is *when* a group is
// read, never which lane owns it or in which order that lane adds.
struct LaneMap {
    unsigned lanes;
    std::vector<unsigned> owned[32];   // ascending group indices per lane
    std::vector<unsigned> round_start; // first group index of each round
};

LaneMap canonical_w13() {
    LaneMap m; m.lanes = 32;
    for (unsigned l = 0; l < 32; ++l)
        for (unsigned b = l; b < KG; b += 32) m.owned[l].push_back(b);
    m.round_start = {0, 32, 64, 96, 128};
    return m;
}
LaneMap canonical_w2() {
    LaneMap m; m.lanes = 8;
    for (unsigned l = 0; l < 8; ++l)
        for (unsigned b = l; b < HG; b += 8) m.owned[l].push_back(b);
    m.round_start = {0, 8, 16};
    return m;
}
LaneMap regroup_w2(unsigned lanes) {          // negative control: change lane count
    LaneMap m; m.lanes = lanes;
    for (unsigned l = 0; l < lanes; ++l)
        for (unsigned b = l; b < HG; b += lanes) m.owned[l].push_back(b);
    m.round_start = {0};
    return m;
}

// ------------------------------------------------------------------- routes
inline u32 expert_order(const unsigned *ids) {     // selection.hpp:91-105
    u32 order = 0, next = 0;
    for (unsigned i = 0; i < TOPK; ++i) {
        unsigned id = EXPERTS, slot = 0;
        for (unsigned j = 0; j < TOPK; ++j)
            if (ids[j] >= next && ids[j] < id) { id = ids[j]; slot = j; }
        if (id == EXPERTS) return UINT32_MAX;
        order |= slot << (3 * i);
        next = id + 1;
    }
    return order;
}

struct Route {
    unsigned ids[TOPK];
    float w[TOPK];
    u32 order;
};

std::vector<Route> gen_routes(unsigned rows, const std::string &mode, u32 seed) {
    std::vector<Route> out(rows);
    unsigned skew_base[TOPK] = {0, 1, 2, 3, 4, 5};
    u32 s = mix(seed * 2654435761u + 17u);
    auto nxt = [&]() { s = mix(s + 0x632BE5ABu); return s; };
    for (unsigned r = 0; r < rows; ++r) {
        Route &rt = out[r];
        if (mode == "skew") {
            if (r == 0) {
                unsigned base[TOPK], picked = 0;
                while (picked < TOPK) {
                    unsigned c = nxt() % EXPERTS;
                    bool dup = false;
                    for (unsigned i = 0; i < picked; ++i) dup |= base[i] == c;
                    if (!dup) base[picked++] = c;
                }
                // Deliberately NOT sorted: sorting would make slot order and
                // ascending-expert order identical and void the reduce control.
                for (unsigned i = 0; i < TOPK; ++i) skew_base[i] = base[i];
            }
            std::memcpy(rt.ids, skew_base, sizeof skew_base);
        } else {
            unsigned picked = 0;
            while (picked < TOPK) {
                unsigned c = mode == "zipf" ? unsigned(std::pow(unit(nxt()), 3.0f) * EXPERTS)
                                            : nxt() % EXPERTS;
                if (c >= EXPERTS) c = EXPERTS - 1;
                bool dup = false;
                for (unsigned i = 0; i < picked; ++i) dup |= rt.ids[i] == c;
                if (!dup) rt.ids[picked++] = c;
            }
        }
        float total = 0.f, raw[TOPK];
        for (unsigned i = 0; i < TOPK; ++i) { raw[i] = 0.2f + 0.8f * unit(nxt()); total += raw[i]; }
        for (unsigned i = 0; i < TOPK; ++i)
            rt.w[i] = raw[i] / (total + 1.0e-20f) * 1.5f;    // grouped.hpp:15-18
        rt.order = expert_order(rt.ids);
    }
    return out;
}

// -------------------------------------------------------------- W13 (First)
// linear.hip:2094-2177 and 798-845. 32 lanes, ascending groups, sum_wave<32>,
// then finish_hidden per intermediate column, then quant_group per 32 columns.
struct Hidden {
    std::vector<Group> mid;   // [job][b], job = m + r*TOPK + slot, shared job = r
    bool ok = true;
};

Hidden run_w13(unsigned rows, const std::vector<Route> &routes,
               const std::vector<Group> &input, unsigned jobs,
               bool split8 = false) {
    Hidden h;
    h.mid.assign(size_t(jobs) * HG, Group{});
    LaneMap lm = canonical_w13();
    for (unsigned job = 0; job < jobs && h.ok; ++job) {
        unsigned r, slot, expert;
        float route;
        if (job < rows) { r = job; slot = TOPK; expert = SHARED; route = 1.f; }
        else { unsigned j = job - rows; r = j / TOPK; slot = j % TOPK;
               expert = routes[r].ids[slot]; route = routes[r].w[slot]; }
        const Group *a = input.data() + size_t(r) * KG;
        float hidden[LOCAL_INTER];
        for (unsigned col = 0; col < LOCAL_INTER; ++col) {
            float gv[32], uv[32];
            for (unsigned l = 0; l < 32; ++l) {
                float g = 0.f, u = 0.f;
                for (unsigned b : lm.owned[l]) {
                    Group w1{}, w3{};
                    for (unsigned j = 0; j < 32; ++j) {
                        w1.pairs[j] = weight_value(expert, W1, col, b, j);
                        w3.pairs[j] = weight_value(expert, W3, col, b, j);
                    }
                    w1.scale = weight_factor(expert, W1, col, b);
                    w3.scale = weight_factor(expert, W3, col, b);
                    g += group_product(a[b], w1);
                    u += group_product(a[b], w3);
                }
                gv[l] = g; uv[l] = u;
            }
            float gate = sum_wave(gv, 32), up = sum_wave(uv, 32);
            // linear.hip:793-796 finish_hidden
            if (!std::isfinite(expand(bf16(gate))) || !std::isfinite(expand(bf16(up)))) {
                std::printf("  [reject] job=%u expert=%u col=%u gate=%g up=%g\n", job, expert, col,
                            double(gate), double(up));
                h.ok = false; return h;
            }
            hidden[col] = expand(bf16(projected_swiglu(gate, up) * route));
        }
        for (unsigned b = 0; b < HG; ++b) {
            float *dst = hidden + b * 32;
            h.ok = split8 ? quant_group_split8(dst, h.mid[size_t(job) * HG + b])
                          : quant_group(dst, h.mid[size_t(job) * HG + b]);
            if (!h.ok) return h;
        }
    }
    return h;
}

// --------------------------------------------------------------- W2 (!First)
// `avail` gives, for each group index, the step at which it becomes readable.
// A streaming consumer takes each lane's groups in ascending availability step.
struct W2Spec {
    const char *name;
    LaneMap map;
    std::vector<unsigned> avail;    // avail[b] = readiness step of group b
    bool torn_scale = false;        // read the scale of the previous group
    bool torn_pairs = false;        // read half the pairs from a stale group
};

float w2_column(const W2Spec &s, const Group *mid_job, unsigned expert, unsigned col) {
    float lane_acc[32];
    for (unsigned l = 0; l < s.map.lanes; ++l) {
        // Order this lane's groups by readiness step, ties broken by group index.
        std::vector<unsigned> order = s.map.owned[l];
        std::stable_sort(order.begin(), order.end(), [&](unsigned x, unsigned y) {
            return s.avail[x] < s.avail[y];
        });
        float acc = 0.f;
        for (unsigned b : order) {
            Group x = mid_job[b];
            if (s.torn_scale && b) x.scale = mid_job[b - 1].scale;
            if (s.torn_pairs)
                for (unsigned j = 0; j < 16; ++j) x.pairs[j] = mid_job[b ? b - 1 : 0].pairs[j];
            Group w{};
            for (unsigned j = 0; j < 32; ++j) w.pairs[j] = weight_value(expert, W2M, col, b, j);
            w.scale = weight_factor(expert, W2M, col, b);
            acc += group_product(x, w);       // per-lane ascending chain
        }
        lane_acc[l] = acc;
    }
    return sum_wave(lane_acc, s.map.lanes);
}

// v8 stores the per-slot W2 result as BF16 (linear.hip:2169, 2239), so a
// K-reduction reassociation is only visible at the output when the FP32 sum
// lands within a BF16 ULP of a rounding boundary. Both levels are reported:
// the FP32 sum is the quantity a lossless change must reproduce bit for bit.
struct W2Out {
    std::vector<float> fp32;      // pre-BF16 per-slot sums
    std::vector<float> partial;   // BF16, what dedup_reduce consumes
};

W2Out run_w2(const W2Spec &s, unsigned rows, const std::vector<Route> &routes,
             const std::vector<Group> &mid, unsigned jobs, unsigned colstride) {
    W2Out o;
    o.fp32.assign(size_t(jobs) * K_HIDDEN, 0.f);
    o.partial.assign(size_t(jobs) * K_HIDDEN, 0.f);
    for (unsigned job = 0; job < jobs; ++job) {
        unsigned r, slot, expert;
        if (job < rows) { r = job; slot = TOPK; expert = SHARED; }
        else { unsigned j = job - rows; r = j / TOPK; slot = j % TOPK; expert = routes[r].ids[slot]; }
        const Group *m = mid.data() + size_t(job) * HG;
        for (unsigned col = 0; col < K_HIDDEN; col += colstride) {
            float sum = w2_column(s, m, expert, col);
            o.fp32[size_t(job) * K_HIDDEN + col] = sum;
            o.partial[size_t(job) * K_HIDDEN + col] = expand(bf16(sum));   // store(..., HM_BF16)
        }
    }
    return o;
}

// -------------------------------------------------------------- dedup_reduce
// linear.hip:2386-2396. Ascending expert order, shared added last as a separate add.
std::vector<float> reduce(unsigned rows, const std::vector<Route> &routes,
                          const W2Out &w, unsigned colstride, bool slot_order = false) {
    const std::vector<float> &partial = w.partial;
    std::vector<float> y(size_t(rows) * K_HIDDEN, 0.f);
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned col = 0; col < K_HIDDEN; col += colstride) {
            float sum = 0.f;
            u32 order = routes[r].order;
            for (unsigned j = 0; j < TOPK; ++j, order >>= 3) {
                unsigned slot = slot_order ? j : (order & 7u);
                sum += partial[size_t(rows + r * TOPK + slot) * K_HIDDEN + col];
            }
            y[size_t(r) * K_HIDDEN + col] = sum + partial[size_t(r) * K_HIDDEN + col];
        }
    }
    return y;
}

// --------------------------------------------------------------- comparison
struct Diff { size_t n = 0, differ = 0; float maxabs = 0.f; };

Diff compare(const std::vector<float> &a, const std::vector<float> &b, unsigned colstride,
              size_t period = 0) {
    Diff d;
    size_t count = period ? period : a.size();
    for (size_t i = 0; i < count; ++i) {
        if (i % colstride) continue;
        ++d.n;
        if (fbits(a[i]) != fbits(b[i])) {
            ++d.differ;
            d.maxabs = std::fmax(d.maxabs, std::fabs(a[i] - b[i]));
        }
    }
    return d;
}

// -------------------------------------------------------- minimal examples
void counterexamples() {
    std::printf("\n== minimal counterexamples (plain FP32, hand checkable) ==\n");
    const float big = 16777216.0f;   // 2^24, ULP = 2
    // (a) per-lane chain order
    float asc = (0.f + big) + 1.f;   asc = asc + (-big);
    float dsc = (0.f + big) + (-big); dsc = dsc + 1.f;
    std::printf("(a) lane chain  groups {0,1,2} = {2^24, 1, -2^24}\n");
    std::printf("    ascending  ((2^24+1)-2^24) = %.1f\n", asc);
    std::printf("    descending ((2^24-2^24)+1) = %.1f   -> arrival-order streaming is unsafe\n", dsc);
    // (b) cross-lane tree width
    float v[8] = {big, 1.f, -big, 0.f, 0.f, 0.f, 0.f, 0.f};
    float tree = sum_wave(v, 8);
    float v2[8] = {big, 1.f, -big, 0.f, 0.f, 0.f, 0.f, 0.f};
    float seq = 0.f;
    for (unsigned l = 0; l < 8; ++l) seq += v2[l];
    std::printf("(b) eight lane values {2^24, 1, -2^24, 0, 0, 0, 0, 0}\n");
    std::printf("    sum_wave<8> XOR tree = %.1f\n", tree);
    std::printf("    sequential 8-lane   = %.1f   -> lane regrouping is unsafe\n", seq);
    // (c) group scale binding
    float a32[32], b32[32];
    for (unsigned j = 0; j < 32; ++j) { a32[j] = (j == 0) ? 4.0f : 0.001f; b32[j] = 0.001f; }
    Group ga{}, gb{};
    quant_group(a32, ga); quant_group(b32, gb);
    std::printf("(c) quantization group: peak %.4f -> scale %.6g ; peak %.4f -> scale %.6g\n",
                4.0f, ga.scale, 0.001f, gb.scale);
    std::printf("    a torn read that takes pairs from one group and the scale from the\n"
                "    other multiplies every product by %.6g -> unsafe\n", gb.scale / ga.scale);
}

} // namespace

int main(int argc, char **argv) {
    unsigned max_rows = 8;
    if (argc > 1) max_rows = unsigned(std::atoi(argv[1]));
    counterexamples();

    std::printf("\n== v8 order differential, k=%u h=%u topk=%u experts=%u ==\n",
                K_HIDDEN, LOCAL_INTER, TOPK, EXPERTS);
    std::printf("fp32  = bit comparison of the per-slot W2 sums before the BF16 store\n");
    std::printf("bf16  = bit comparison of the FP32 layer output after dedup_reduce\n");
    std::printf("%-4s %-8s %-8s %-24s %8s %8s %8s %11s %s\n", "rows", "route", "cols",
                "variant", "cmp", "fp32diff", "bf16diff", "max|d|", "verdict");

    const unsigned row_set[] = {1, 2, 4, 8};
    const char *modes[] = {"uniform", "zipf", "skew"};
    unsigned failures = 0, checks = 0;

    for (unsigned rows : row_set) {
        if (rows > max_rows) break;
        unsigned jobs = rows * (TOPK + 1);
        unsigned colstride = rows <= 2 ? 1 : 4;
        const char *colname = colstride == 1 ? "all" : "stride4";
        for (const char *mode : modes) {
            std::vector<Route> routes = gen_routes(rows, mode, 1234u + rows);
            for (unsigned r = 0; r < rows; ++r)
                if (routes[r].order == UINT32_MAX) { std::printf("bad route\n"); return 2; }

            std::vector<Group> input(size_t(rows) * KG);
            for (unsigned r = 0; r < rows; ++r)
                for (unsigned b = 0; b < KG; ++b) {
                    float v[32];
                    for (unsigned j = 0; j < 32; ++j) {
                        u32 h = hash4(0xABCDEF01u, r, b, j);
                        v[j] = expand(bf16((unit(h) * 2.f - 1.f) * (1.f + float(h >> 24) / 32.f)));
                    }
                    if (!quant_group(v, input[size_t(r) * KG + b])) { std::printf("bad input\n"); return 3; }
                }

            Hidden h = run_w13(rows, routes, input, jobs);
            if (!h.ok) { std::printf("W13 rejected\n"); return 3; }

            std::vector<unsigned> asc(HG), desc(HG);
            for (unsigned b = 0; b < HG; ++b) { asc[b] = b; desc[b] = HG - 1 - b; }

            W2Spec barrier{"barrier (v8 today)", canonical_w2(), asc, false, false};
            W2Spec rounds{"stream rounds-of-8", canonical_w2(), asc, false, false};
            W2Spec arrive{"stream arrival-order", canonical_w2(), desc, false, false};
            W2Spec lanes16{"regroup 16 lanes", regroup_w2(16), asc, false, false};
            W2Spec lanes4{"regroup 4 lanes", regroup_w2(4), asc, false, false};
            W2Spec torns{"torn group scale", canonical_w2(), asc, true, false};
            W2Spec tornp{"torn group pairs", canonical_w2(), asc, false, true};

            W2Out ref = run_w2(barrier, rows, routes, h.mid, jobs, colstride);
            std::vector<float> refy = reduce(rows, routes, ref, colstride);
            size_t slot_count = size_t(jobs) * K_HIDDEN;
            size_t out_count = size_t(rows) * K_HIDDEN;

            struct Case { const W2Spec *s; bool expect_equal; const char *why; };
            const Case cases[] = {
                {&rounds, true, "lane chains stay ascending"},
                {&arrive, false, "per-lane order broken"},
                {&lanes16, false, "lane ownership broken"},
                {&lanes4, false, "lane ownership broken"},
                {&torns, false, "quantization-group bound broken"},
                {&tornp, false, "quantization-group bound broken"},
            };
            for (const Case &c : cases) {
                W2Out w = run_w2(*c.s, rows, routes, h.mid, jobs, colstride);
                std::vector<float> y = reduce(rows, routes, w, colstride);
                Diff d32 = compare(ref.fp32, w.fp32, colstride, slot_count);
                Diff dy = compare(refy, y, colstride, out_count);
                bool equal = d32.differ == 0 && dy.differ == 0;
                bool pass = equal == c.expect_equal;
                if (!pass) ++failures;
                ++checks;
                std::printf("%-4u %-8s %-8s %-24s %8zu %8zu %8zu %11.3g %s (%s)\n", rows, mode,
                            colname, c.s->name, d32.n, d32.differ, dy.differ, d32.maxabs,
                            pass ? "OK" : "FAIL", c.why);
            }
            {
                W2Out w = run_w2(barrier, rows, routes, h.mid, jobs, colstride);
                std::vector<float> y = reduce(rows, routes, w, colstride, /*slot_order=*/true);
                Diff dy = compare(refy, y, colstride, out_count);
                bool pass = dy.differ != 0;
                if (!pass) ++failures;
                ++checks;
                std::printf("%-4u %-8s %-8s %-24s %8zu %8s %8zu %11.3g %s (%s)\n", rows, mode,
                            colname, "reduce in slot order", dy.n, "-", dy.differ, dy.maxabs,
                            pass ? "OK" : "FAIL", "MoE route order");
            }
            {
                Hidden h8 = run_w13(rows, routes, input, jobs, /*split8=*/true);
                W2Out w = run_w2(barrier, rows, routes, h8.mid, jobs, colstride);
                std::vector<float> y = reduce(rows, routes, w, colstride);
                Diff d32 = compare(ref.fp32, w.fp32, colstride, slot_count);
                Diff dy = compare(refy, y, colstride, out_count);
                bool pass = d32.differ != 0 && dy.differ != 0;
                if (!pass) ++failures;
                ++checks;
                std::printf("%-4u %-8s %-8s %-24s %8zu %8zu %8zu %11.3g %s (%s)\n", rows, mode,
                            colname, "mid scale 8-wide", d32.n, d32.differ, dy.differ, d32.maxabs,
                            pass ? "OK" : "FAIL", "quantization-group bound");
            }
        }
    }
    std::printf("\nchecks=%u  negative controls that failed to discriminate=%u\n", checks, failures);
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}