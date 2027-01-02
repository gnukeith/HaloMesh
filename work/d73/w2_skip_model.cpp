// D73: CPU differential model for exact W2 load omission (BF16 + MXFP4 ReLU^2 Mistral).
// No weights or engine code are touched. Synthetic inputs only.
// Build: g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -o w2_skip_model w2_skip_model.cpp
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

inline u32 fbits(float x) { u32 u; std::memcpy(&u, &x, 4); return u; }
inline float bitsf(u32 u) { float x; std::memcpy(&x, &u, 4); return x; }
inline bool isnan_bits(u32 u) { return (u & 0x7fffffffu) > 0x7f800000u; }
inline bool isinf_bits(u32 u) { return (u & 0x7fffffffu) == 0x7f800000u; }
inline bool issub_bits(u32 u) { return (u & 0x7f800000u) == 0u && (u & 0x007fffffu) != 0u; }
inline bool iszero_bits(u32 u) { return (u & 0x7fffffffu) == 0u; }

// RDNA3.5 MODE.FP_DENORM encoding (23-July-2024 guide, Table 28):
// 0: flush input+output; 1: allow input, flush output;
// 2: flush input, allow output; 3: allow input and output.
struct Mode {
    bool daz; // flush input denormals
    bool ftz; // flush output denormals
    const char *name;
};
const Mode kModes[4] = {
    {true, true, "mode0_flush_in_out"},
    {false, true, "mode1_allow_in_flush_out"},
    {true, false, "mode2_flush_in_allow_out"},
    {false, false, "mode3_allow_in_out"},
};

inline float flush_denorm(float x) {
    u32 u = fbits(x);
    if (issub_bits(u)) return bitsf(u & 0x80000000u); // preserve sign
    return x;
}
inline float fin(float x, const Mode &m) { return m.daz ? flush_denorm(x) : x; }
inline float fout(float x, const Mode &m) { return m.ftz ? flush_denorm(x) : x; }
inline float add_m(float a, float b, const Mode &m) {
    a = fin(a, m); b = fin(b, m);
    return fout(a + b, m);
}
inline float mul_m(float a, float b, const Mode &m) {
    a = fin(a, m); b = fin(b, m);
    return fout(a * b, m);
}
inline float fma_m(float a, float b, float c, const Mode &m) {
    a = fin(a, m); b = fin(b, m); c = fin(c, m);
    return fout(std::fmaf(a, b, c), m);
}

// ---------------- BF16 ----------------
inline u16 f32_to_bf16(float f) {
    u32 u = fbits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return u16((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float bf16_to_f32(u16 b) { return bitsf(u32(b) << 16); }
inline bool bf16_finite(u16 b) { return (b & 0x7f80u) != 0x7f80u; }
inline bool bf16_zero(u16 b) { return (b & 0x7fffu) == 0u; } // both +/-0
inline bool bf16_all_zero_group(const u16 *a) {
    for (int j = 0; j < 8; ++j)
        if (!bf16_zero(a[j])) return false;
    return true;
}

// official-mlp.txt Triton path: clamp/relu/square in fp32, one BF16 cast at store.
inline u16 act_dense_triton(u16 xb) {
    const float x = bf16_to_f32(xb);
    const float clamped = 16.0f * std::tanhf(x * (1.0f / 16.0f));
    if (std::isnan(clamped)) return f32_to_bf16(clamped);
    const float relu = clamped > 0.0f ? clamped : 0.0f; // max(0, clamped); -0 squares to +0
    return f32_to_bf16(relu * relu);
}
// official-moe.txt / vllm-activation.txt path: clamp cast to BF16, relu, square in BF16.
inline u16 act_moe_roundclamp(u16 xb) {
    const float x = bf16_to_f32(xb);
    const float clamped = 16.0f * std::tanhf(x * (1.0f / 16.0f));
    const u16 cb = f32_to_bf16(clamped);
    if (!bf16_finite(cb)) return cb;              // NaN
    if ((cb & 0x8000u) || ((cb & 0x7fffu) == 0u)) return 0x0000u;
    const float c = bf16_to_f32(cb);
    return f32_to_bf16(c * c);
}

// Reference BF16 tree from reference-wave8 dense.hip dense_rows<M=1, raw hm_bf16>:
// 32 lanes, groups of 8 K values; lane owns groups g = lane, lane+32, ...; four FMA
// chains acc[j%4]; dense_sum=(a0+a1)+(a2+a3); sum_wave<32> XOR tree 16,8,4,2,1.
// skip[g]: omit the 8 FMAs/load of group g. add_zero_on_skip executes the zero-FMA
// flush effect without the load/FMA (one add of +0 per chain).
float bf16_tree(const std::vector<u16> &w, const std::vector<u16> &a,
                const std::vector<u8> *skip, const Mode &m, bool init_neg_zero = false,
                bool add_zero_on_skip = false, size_t row_index = 0) {
    const size_t K = w.size();
    if (a.size() != K || K % 8 != 0) return std::numeric_limits<float>::quiet_NaN();
    const size_t groups = K / 8;
    // dense.hip dense_rows: !Cached && k >= 2048 && !(k % 1024) rotates
    // group ownership per output row by (row*8) % groups (row = out index).
    const size_t shift =
        (K >= 2048 && (K % 1024) == 0) ? ((row_index * 8u) % groups) : 0u;
    float acc[32][4];
    for (int l = 0; l < 32; ++l)
        for (int j = 0; j < 4; ++j) acc[l][j] = init_neg_zero ? -0.0f : 0.0f;
    for (size_t step = 0; step < groups; ++step) {
        const int lane = int(step % 32);
        const size_t g = (step + shift) % groups;
        if (skip && (*skip)[g]) {
            if (add_zero_on_skip) {
                for (int j = 0; j < 4; ++j) acc[lane][j] = add_m(acc[lane][j], 0.0f, m);
            }
            continue;
        }
        for (int j = 0; j < 8; ++j) {
            const float wf = bf16_to_f32(w[g * 8 + j]);
            const float af = bf16_to_f32(a[g * 8 + j]);
            acc[lane][j % 4] = fma_m(wf, af, acc[lane][j % 4], m);
        }
    }
    float v[32];
    for (int l = 0; l < 32; ++l) {
        const float s01 = add_m(acc[l][0], acc[l][1], m);
        const float s23 = add_m(acc[l][2], acc[l][3], m);
        v[l] = add_m(s01, s23, m);
    }
    const int masks[5] = {16, 8, 4, 2, 1};
    for (int k = 0; k < 5; ++k) {
        const int mask = masks[k];
        float nv[32];
        for (int l = 0; l < 32; ++l) nv[l] = add_m(v[l], v[l ^ mask], m);
        for (int l = 0; l < 32; ++l) v[l] = nv[l];
    }
    return v[0];
}

// Naive element-level compaction: delete zero-activation K indices, repack into
// 8-wide groups, pad with zeros to a multiple of 8, rerun the same tree.
std::vector<u16> compact_bf16(const std::vector<u16> &w, const std::vector<u16> &a) {
    std::vector<u16> out;
    for (size_t i = 0; i < w.size(); ++i) {
        if (!bf16_zero(a[i])) {
            out.push_back(w[i]);
            out.push_back(a[i]);
        }
    }
    const size_t n = out.size() / 2;
    std::vector<u16> padded;
    padded.reserve(((n + 7) / 8) * 16);
    for (size_t i = 0; i < n; ++i) { padded.push_back(out[2 * i]); padded.push_back(out[2 * i + 1]); }
    while (padded.size() < (((n + 7) / 8) * 8) * 2) { padded.push_back(0); padded.push_back(0); }
    return padded;
}
std::vector<u16> compact_group_bf16(const std::vector<u16> &w, const std::vector<u16> &a) {
    std::vector<u16> out;
    for (size_t g = 0; g < w.size() / 8; ++g) {
        if (!bf16_all_zero_group(&a[g * 8])) {
            for (int j = 0; j < 8; ++j) {
                out.push_back(w[g * 8 + j]);
                out.push_back(a[g * 8 + j]);
            }
        }
    }
    if (out.empty()) { out.resize(16, 0); }
    return out;
}
bool run_compacted_bf16(const std::vector<u16> &w, const std::vector<u16> &a, const Mode &m,
                        float &ref, float &compact_elem, float &compact_group) {
    ref = bf16_tree(w, a, nullptr, m);
    auto ce = compact_bf16(w, a);
    std::vector<u16> wce, ace;
    for (size_t i = 0; i < ce.size() / 2; ++i) { wce.push_back(ce[2 * i]); ace.push_back(ce[2 * i + 1]); }
    compact_elem = bf16_tree(wce, ace, nullptr, m);
    auto cg = compact_group_bf16(w, a);
    std::vector<u16> wcg, acg;
    for (size_t i = 0; i < cg.size() / 2; ++i) { wcg.push_back(cg[2 * i]); acg.push_back(cg[2 * i + 1]); }
    compact_group = bf16_tree(wcg, acg, nullptr, m);
    return true;
}

// ---------------- MXFP4 / MXFP8 activation ----------------
// Reproduces reference-wave8 formats.hpp helpers bit for bit.
inline float activation_scale_hm(float peak) {
    u32 u = fbits(peak);
    u32 e = ((u + 0x1fffffu) & 0x7f800000u) - (8u << 23);
    return bitsf(e);
}
inline float inverse_scale_hm(float s) { return bitsf((254u << 23) - fbits(s)); }
inline u16 round_e4m3_hm(float x) {
    const float mag = std::fabs(x);
    const u32 exponent = fbits(std::fmaxf(mag, 0x1p-6f)) & 0x7f800000u;
    const float bias = bitsf(exponent + (20u << 23));
    const float rounded = (mag + bias) - bias;
    return u16((fbits(rounded) | (fbits(x) & 0x80000000u)) >> 16);
}
struct QGroup {
    std::array<float, 32> v{};
    float scale = 0.0f;
};
// Matches quant_strip/quant_pair: reject any nonfinite BF16; max |x| clamped to
// 1e-4; UE8M0 activation scale; E4M3 round-trip per element.
bool quantize_group(const u16 *a, QGroup &out) {
    u32 high = 0;
    for (int j = 0; j < 32; ++j) {
        const u32 b = a[j];
        if ((b & 0x7f80u) == 0x7f80u) return false; // Inf/NaN rejected by peak/quant_pair
        high = std::max(high, u32(b & 0x7fff));
    }
    const float peak = std::fmaxf(1.0e-4f, bitsf(high << 16));
    const float sx = activation_scale_hm(peak);
    const float inv = inverse_scale_hm(sx);
    out.scale = sx;
    for (int j = 0; j < 32; ++j) {
        const float v = bf16_to_f32(a[j]);
        out.v[j] = bf16_to_f32(round_e4m3_hm(v * inv));
    }
    return true;
}
inline bool qgroup_zero(const QGroup &q) {
    for (int j = 0; j < 32; ++j) {
        const u32 b = fbits(q.v[j]);
        if ((b & 0x7fffffffu) != 0u) return false; // +0 or -0 only
    }
    return true;
}
struct MxBlock {
    std::array<u8, 16> data{};
    u8 scale = 0;
};
enum class ScaleTable { HaloMesh, VllmPython };
inline float e8m0_value(u8 s, ScaleTable tbl) {
    if (tbl == ScaleTable::HaloMesh) {
        if (s == 255) return std::numeric_limits<float>::quiet_NaN();
        if (s == 0) return bitsf(0x00400000u); // 2^-127 (OCP E8M0 exponent -127)
        return bitsf(u32(s) << 23);
    }
    // ref_nemochonk.py / vllm-ocp dequant docstring: bits(s)<<23
    return bitsf(u32(s) << 23); // 0 -> +0.0, 255 -> +Inf
}
inline float e2m1_value(unsigned code) {
    static const float v[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return v[code & 15u];
}
// One 32-element MXFP4 block dot as in linear.hip dot_mxfp4_loaded:
// 16 pairs; 4 FP32 chains indexed p%4; each pair is two sequential FP32 adds
// of exact FP16 products (ISA V_DOT2_F32_F16 pseudocode); then sum tree and
// (((part sum) * a.scale) * w.scale).
float mx_dot_block(const QGroup &a, const MxBlock &wb, const Mode &m, ScaleTable tbl,
                   bool *scale255) {
    if (wb.scale == 255 && scale255) *scale255 = true;
    const float ws = e8m0_value(wb.scale, tbl);
    float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = 0; p < 16; ++p) {
        const u8 byte = wb.data[p];
        const float wlo = e2m1_value(byte & 15u);
        const float whi = e2m1_value(byte >> 4);
        const float alo = a.v[2 * p];
        const float ahi = a.v[2 * p + 1];
        float &c = part[p % 4];
        c = fma_m(alo, wlo, c, m);
        c = fma_m(ahi, whi, c, m);
    }
    const float s01 = add_m(part[0], part[1], m);
    const float s23 = add_m(part[2], part[3], m);
    const float sum = add_m(s01, s23, m);
    return mul_m(mul_m(sum, a.scale, m), ws, m);
}

enum class MxTree { Strict32, Gemv32, Fast8 };

struct MxEvalResult {
    float y = 0.0f;
    bool ok = false;
};

// Reference / skip evaluation for one output row.
// - skip[b]: omit block b's dot load/compute (contribution is +0).
// - add_zero_on_skip: for gate-style trees, execute add(gate, +0) to preserve
//   denormal flush semantics in mode2; for strict tree zero lanes are added anyway.
// - precheck_scales: HaloMesh behavior rejects any 0xFF scale whether or not the
//   block is skipped.
MxEvalResult mx_row(const std::vector<MxBlock> &w, const std::vector<QGroup> &a,
                    const std::vector<u8> *skip, const Mode &m, MxTree tree,
                    ScaleTable tbl = ScaleTable::HaloMesh, bool precheck_scales = true,
                    bool add_zero_on_skip = false, bool quant_valid = true) {
    MxEvalResult res;
    const size_t B = w.size();
    if (a.size() != B || !quant_valid) return res;
    bool reject = false;
    if (precheck_scales) {
        for (size_t b = 0; b < B; ++b)
            if (w[b].scale == 255) { reject = true; break; }
        if (reject) return res; // HaloMesh would reject the batch; ok=false
    }
    if (tree == MxTree::Strict32) {
        float total = 0.0f;
        for (size_t first = 0; first < B; first += 32) {
            float lanev[32];
            for (int l = 0; l < 32; ++l) {
                const size_t b = first + size_t(l);
                float v = 0.0f;
                if (b < B) {
                    if (skip && (*skip)[b]) {
                        v = 0.0f; // dot omitted; ordered tree still adds zero
                    } else {
                        v = mx_dot_block(a[b], w[b], m, tbl, &reject);
                    }
                }
                lanev[l] = v;
            }
            for (int l = 0; l < 32; ++l) total = add_m(total, lanev[l], m);
        }
        res.y = total;
    } else if (tree == MxTree::Gemv32) {
        // Exact gemv order (linear.hip gemv): lane l visits each 160-block
        // staging chunk and b = l, l+32, ... < count; gate is accumulated
        // across chunks in that lane; one sum_wave<32> after all chunks.
        const size_t capacity = 160;
        float gate_l[32] = {};
        for (int l = 0; l < 32; ++l) {
            float g = 0.0f;
            for (size_t start = 0; start < B; start += capacity) {
                const size_t count = std::min(capacity, B - start);
                for (size_t b = size_t(l); b < count; b += 32) {
                    const size_t bb = start + b;
                    if (skip && (*skip)[bb]) {
                        if (add_zero_on_skip) g = add_m(g, 0.0f, m);
                    } else {
                        g = add_m(g, mx_dot_block(a[bb], w[bb], m, tbl, &reject), m);
                    }
                }
            }
            gate_l[l] = g;
        }
        float v[32];
        for (int l = 0; l < 32; ++l) v[l] = gate_l[l];
        const int masks[5] = {16, 8, 4, 2, 1};
        for (int k = 0; k < 5; ++k) {
            float nv[32];
            for (int l = 0; l < 32; ++l) nv[l] = add_m(v[l], v[l ^ masks[k]], m);
            for (int l = 0; l < 32; ++l) v[l] = nv[l];
        }
        res.y = v[0];
    } else { // Fast8
        float v[8];
        for (int l = 0; l < 8; ++l) {
            float g = 0.0f;
            for (size_t b = size_t(l); b < B; b += 8) {
                if (skip && (*skip)[b]) {
                    if (add_zero_on_skip) g = add_m(g, 0.0f, m);
                } else {
                    g = add_m(g, mx_dot_block(a[b], w[b], m, tbl, &reject), m);
                }
            }
            v[l] = g;
        }
        const int masks[3] = {4, 2, 1};
        for (int k = 0; k < 3; ++k) {
            float nv[8];
            for (int l = 0; l < 8; ++l) nv[l] = add_m(v[l], v[l ^ masks[k]], m);
            for (int l = 0; l < 8; ++l) v[l] = nv[l];
        }
        res.y = v[0];
    }
    res.ok = !reject && std::isfinite(res.y);
    return res;
}

// Naive whole-block compaction: delete zero-activation blocks and rerun tree.
MxEvalResult mx_row_compact(const std::vector<MxBlock> &w, const std::vector<QGroup> &a,
                            const Mode &m, MxTree tree) {
    std::vector<MxBlock> wc;
    std::vector<QGroup> ac;
    for (size_t b = 0; b < w.size(); ++b) {
        if (!qgroup_zero(a[b])) { wc.push_back(w[b]); ac.push_back(a[b]); }
    }
    if (wc.empty()) { wc.resize(1); ac.resize(1); ac[0].scale = 1.0f; }
    return mx_row(wc, ac, nullptr, m, tree, ScaleTable::HaloMesh, true, false, true);
}

// ---------------- Deterministic RNG ----------------
struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed) {}
    u64 next() {
        u64 z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    u32 below(u32 n) { return u32(next() % n); }
    float u01() { return float(next() >> 40) * (1.0f / 16777216.0f); }
};
const u16 kFiniteSpecialBf16[] = {
    0x0000, 0x8000, 0x0001, 0x8001, 0x0002, 0x0080, 0x8080,
    0x3f80, 0xbf80, 0x7f7f, 0xff7f, 0x4000, 0xc000, 0x0008, 0x8008,
};
u16 random_finite_bf16(Rng &r) {
    switch (r.below(6)) {
    case 0: return kFiniteSpecialBf16[r.below(sizeof(kFiniteSpecialBf16) / sizeof(u16))];
    case 1: return u16((r.below(2) ? 0x8000 : 0) | (r.below(0x0100))); // subnormals
    default: {
        // log-uniform-ish finite norms around +/-1
        const int e = int(r.below(31)) + 112; // exponent 112..142
        const u16 m = u16(r.below(128));
        return u16(((r.below(2) ? 0x8000 : 0)) | (u16(e) << 7) | m);
    }
    }
}
u16 random_logit_bf16(Rng &r) {
    const float x = (r.u01() * 2.0f - 1.0f) * 40.0f;
    return f32_to_bf16(x);
}
bool same_float_bits(float a, float b) { return fbits(a) == fbits(b); }
bool bf16_weights_finite(const std::vector<u16> &w) {
    for (u16 b : w)
        if (!bf16_finite(b)) return false;
    return true;
}

int g_fail = 0;
void report(bool ok, const std::string &name, const std::string &detail = "") {
    std::printf("%s %-44s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
    if (!ok) ++g_fail;
}
std::string hex32(float x) {
    char b[32];
    std::snprintf(b, sizeof(b), "0x%08x", fbits(x));
    return b;
}

// ---------------- Tests ----------------
void test_activation_paths() {
    // Host-libm tanhf scan over every finite nonnegative BF16 input: compare the
    // dense Triton rounding point (after square) with the MoE BF16 round-before-square.
    size_t diffs = 0, zero_partition_diffs = 0;
    for (u32 b = 0; b < 0x7f80u; ++b) {
        const u16 x = u16(b);
        const u16 d = act_dense_triton(x);
        const u16 mo = act_moe_roundclamp(x);
        if (d != mo) ++diffs;
        if (bf16_zero(d) != bf16_zero(mo)) ++zero_partition_diffs;
    }
    report(zero_partition_diffs == 0,
           "bf16_activation_paths_zero_partition_same",
           "positive_finite_inputs=32640 value_diffs=" + std::to_string(diffs) +
               " zero_partition_diffs=" + std::to_string(zero_partition_diffs));
}

void test_bf16_target_dims_shift() {
    // Target shared-expert W2 K=7168 has shift = (row*8)%896 != 0 for row 1.
    const size_t K = 7168;
    Rng rng(0xD737168ull);
    std::vector<u16> w(K), a(K);
    for (size_t i = 0; i < K; ++i) {
        // Moderate finite BF16 weights (avoid deliberate FP32 accumulator overflow
        // over K=7168; overflow behavior is tested separately).
        const int e = int(rng.below(12)) + 118;
        w[i] = u16(((rng.below(2) ? 0x8000 : 0)) | (u16(e) << 7) | u16(rng.below(128)));
    }
    for (size_t i = 0; i < K; ++i) a[i] = act_dense_triton(random_logit_bf16(rng));
    for (size_t g = 0; g < K / 8; g += 7)
        for (int j = 0; j < 8; ++j) a[g * 8 + j] = 0x0000;
    std::vector<u8> skip(K / 8, 0);
    for (size_t g = 0; g < K / 8; ++g) skip[g] = bf16_all_zero_group(&a[g * 8]) ? 1 : 0;
    for (size_t row : {size_t(0), size_t(1), size_t(3)}) {
        const float ref = bf16_tree(w, a, nullptr, kModes[3], false, false, row);
        const float ex = bf16_tree(w, a, &skip, kModes[3], false, true, row);
        report(std::isfinite(ref) && same_float_bits(ref, ex),
               "bf16_target_K7168_shift_row" + std::to_string(row),
               "ref=" + hex32(ref) + " exact=" + hex32(ex));
    }
}

void test_bf16_fuzz() {
    Rng rng(0xD73B16ull);
    size_t total_cases = 0, skip_groups = 0;
    for (int mi = 0; mi < 4; ++mi) {
        const Mode &m = kModes[mi];
        size_t exact_mismatch = 0, addzero_mismatch = 0, cases = 0, skipped = 0;
        for (int it = 0; it < 300; ++it) {
            const size_t K = (it % 4 == 0) ? 32 : (it % 4 == 1) ? 64 : (it % 4 == 2) ? 128 : 288;
            std::vector<u16> w(K), a(K);
            for (size_t i = 0; i < K; ++i) w[i] = random_finite_bf16(rng);
            const int variant = it % 3;
            for (size_t i = 0; i < K; ++i) {
                if (variant == 0) a[i] = act_dense_triton(random_logit_bf16(rng));
                else if (variant == 1) a[i] = act_moe_roundclamp(random_logit_bf16(rng));
                else {
                    const u16 sp[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x3f80, 0xbf80, 0x7fc0};
                    a[i] = sp[rng.below(sizeof(sp) / sizeof(u16))];
                }
            }
            // Force a few whole groups to exact zero to exercise skip.
            for (size_t g = 0; g < K / 8; ++g) {
                if ((g + size_t(it)) % 5 == 0) {
                    for (int j = 0; j < 8; ++j) a[g * 8 + j] = 0x0000;
                }
            }
            std::vector<u8> skip(K / 8, 0);
            for (size_t g = 0; g < K / 8; ++g) {
                skip[g] = bf16_all_zero_group(&a[g * 8]) ? 1 : 0;
                skipped += skip[g];
            }
            const float ref = bf16_tree(w, a, nullptr, m);
            const bool ref_ok = std::isfinite(ref);
            const float ex = bf16_tree(w, a, &skip, m, false, false);
            const float az = bf16_tree(w, a, &skip, m, false, true);
            const bool ex_ok = std::isfinite(ex);
            const bool az_ok = std::isfinite(az);
            if (ref_ok != ex_ok || (ref_ok && !same_float_bits(ref, ex))) {
                ++exact_mismatch;
            }
            if (ref_ok != az_ok || (ref_ok && !same_float_bits(ref, az))) {
                ++addzero_mismatch;
            }
            ++cases;
        }
        total_cases += cases;
        skip_groups += skipped;
        report(exact_mismatch == 0,
               std::string("bf16_fuzz_noop_") + m.name,
               "cases=" + std::to_string(cases) + " skipped_groups=" + std::to_string(skipped) +
                   " mismatch=" + std::to_string(exact_mismatch));
        // add-zero token must be exact for every mode; noop may differ in mode2 if
        // an observable subnormal accumulator exists (tree-dependent).
        report(addzero_mismatch == 0, std::string("bf16_fuzz_addzero_") + m.name,
               "cases=" + std::to_string(cases) + " mismatch=" + std::to_string(addzero_mismatch));
        if (mi == 2) {
            std::printf("INFO mode2 noop mismatches=%zu (tree-dependent; addzero mismatches=%zu)\n",
                        exact_mismatch, addzero_mismatch);
        }
    }
    report(skip_groups > 100, "bf16_fuzz_skip_was_exercised",
           "total_cases=" + std::to_string(total_cases) + " skip_groups=" + std::to_string(skip_groups));
}

void test_bf16_exceptions() {
    const Mode &m3 = kModes[3];
    // Activation bit patterns for finite nonpositive inputs are +0; NaN stays NaN.
    {
        bool all_ok = true;
        for (u16 x : {u16(0x0000), u16(0x8000), u16(0xbf80), u16(0xc2c8), u16(0x0001), u16(0x7fc0)}) {
            const u16 d = act_dense_triton(x);
            const u16 mo = act_moe_roundclamp(x);
            const bool expect_nan = !bf16_finite(x);
            const bool ok = expect_nan ? (!bf16_finite(d) && !bf16_finite(mo))
                                       : (d == 0x0000u && mo == 0x0000u);
            if (!ok) {
                all_ok = false;
                report(false, "bf16_activation_zero_sign_" + std::to_string(x),
                       "dense=" + std::to_string(d) + " moe=" + std::to_string(mo));
            }
        }
        report(all_ok, "bf16_activation_zero_sign",
               "-0/neg/subnormal -> +0 in both official activation paths; NaN propagates");
    }
    // NaN/Inf weight in a skipped zero group: reference rejects, prevalidated exact rejects,
    // unchecked skip returns OK.
    for (u16 bad : {u16(0x7fc0), u16(0x7f80), u16(0xff80)}) {
        const size_t K = 32;
        std::vector<u16> w(K, 0x3f80), a(K, 0x0000);
        w[3] = bad;
        std::vector<u8> skip(K / 8, 1);
        const float ref = bf16_tree(w, a, nullptr, m3);
        const bool exact_ok = bf16_weights_finite(w);
        const float naive = bf16_tree(w, a, &skip, m3, false, false);
        report(!std::isfinite(ref) && !exact_ok && std::isfinite(naive),
               "bf16_exception_weight_bad_" + std::to_string(bad),
               "ref=" + hex32(ref) + " exact_prevalid_ok=" + std::to_string(exact_ok) +
                   " naive_unchecked=" + hex32(naive));
    }
    // Static zero weight block with NaN activation: skipping static zero weights would
    // suppress 0*NaN=NaN; exact guard must retain invalid status.
    {
        const size_t K = 32;
        std::vector<u16> w(K, 0x0000), a(K, 0x0000);
        a[5] = 0x7fc0;
        std::vector<u8> static_zero_skip(K / 8, 1);
        const float ref = bf16_tree(w, a, nullptr, m3);
        std::vector<u8> exact_skip(K / 8, 0); // activation is not finite/zero -> no skip
        const float ex = bf16_tree(w, a, &exact_skip, m3, false, true);
        const float naive = bf16_tree(w, a, &static_zero_skip, m3, false, true);
        report(!std::isfinite(ref) && !std::isfinite(ex) && std::isfinite(naive),
               "bf16_static_zero_weight_nan_activation",
               "ref=" + hex32(ref) + " exact=" + hex32(ex) + " naive_static_skip=" + hex32(naive));
    }
    // NaN activation group must not be skipped by a !(x>0) predicate.
    {
        const size_t K = 32;
        std::vector<u16> w(K, 0x3f80), a(K, 0x0000);
        a[0] = 0x7fc0; // NaN
        std::vector<u8> naive_skip(K / 8, 0);
        for (size_t g = 0; g < K / 8; ++g) {
            bool all_not_gt0 = true;
            for (int j = 0; j < 8; ++j) {
                const float x = bf16_to_f32(a[g * 8 + j]);
                if (x > 0.0f) all_not_gt0 = false; // NaN > 0 is false
            }
            naive_skip[g] = all_not_gt0 ? 1 : 0;
        }
        std::vector<u8> exact_skip(K / 8, 0);
        for (size_t g = 0; g < K / 8; ++g) exact_skip[g] = bf16_all_zero_group(&a[g * 8]) ? 1 : 0;
        const float ref = bf16_tree(w, a, nullptr, m3);
        const float ex = bf16_tree(w, a, &exact_skip, m3, false, true);
        const float naive = bf16_tree(w, a, &naive_skip, m3, false, true);
        report(!std::isfinite(ref) && !std::isfinite(ex) && std::isfinite(naive),
               "bf16_exception_nan_activation",
               "ref=" + hex32(ref) + " exact=" + hex32(ex) + " naive_gt0=" + hex32(naive));
    }
    // Negative activation (malformed/out-of-contract): naive <=0 predicate drops product.
    {
        const size_t K = 32;
        std::vector<u16> w(K, 0x3f80), a(K, 0xbf80); // weight +1, activation -1
        std::vector<u8> naive_skip(K / 8, 0);
        for (size_t g = 0; g < K / 8; ++g) {
            bool all_le0 = true;
            for (int j = 0; j < 8; ++j)
                if (bf16_to_f32(a[g * 8 + j]) > 0.0f) all_le0 = false;
            naive_skip[g] = all_le0 ? 1 : 0;
        }
        std::vector<u8> exact_skip(K / 8, 0);
        const float ref = bf16_tree(w, a, nullptr, m3);
        const float naive = bf16_tree(w, a, &naive_skip, m3, false, true);
        const float ex = bf16_tree(w, a, &exact_skip, m3, false, true);
        report(ref == -32.0f && naive == 0.0f && ex == ref,
               "bf16_exception_negative_activation_predicate",
               "ref=" + std::to_string(ref) + " exact=" + std::to_string(ex) +
                   " naive_le0=" + std::to_string(naive));
    }
    // Subnormal activation x huge finite weight: mode3 no-FTZ product is normal nonzero;
    // epsilon/subnormal skip drops it. Modes with input flush may zero the leaf.
    {
        const size_t K = 32;
        std::vector<u16> w(K, 0x0000), a(K, 0x0000);
        w[0] = 0x7f7f; // max finite BF16 ~3.39e38
        a[0] = 0x0001; // min BF16 subnormal 2^-133
        const float ref3 = bf16_tree(w, a, nullptr, kModes[3]);
        const float ref0 = bf16_tree(w, a, nullptr, kModes[0]);
        const float ref1 = bf16_tree(w, a, nullptr, kModes[1]);
        report(std::isfinite(ref3) && ref3 != 0.0f, "bf16_subnormal_leaf_noflush_nonzero",
               "mode3=" + hex32(ref3) + " mode1=" + hex32(ref1) + " mode0=" + hex32(ref0));
        report(ref3 != 0.0f && ref1 != 0.0f && ref0 == 0.0f,
               "bf16_ftz_subnormal_predicate_dependence",
               "mode3=" + hex32(ref3) + " mode1=" + hex32(ref1) + " mode0=" + hex32(ref0));
    }
    // Signed-zero control: actual +0 init matches; hypothetical -0 init differs for all-zero.
    {
        const size_t K = 32;
        std::vector<u16> w(K, 0x3f80), a(K, 0x0000);
        std::vector<u8> skip(K / 8, 1);
        const float ref_pos = bf16_tree(w, a, nullptr, m3, false, false);
        const float skip_pos = bf16_tree(w, a, &skip, m3, false, false);
        const float ref_neg = bf16_tree(w, a, nullptr, m3, true, false);
        const float skip_neg = bf16_tree(w, a, &skip, m3, true, false);
        report(same_float_bits(ref_pos, skip_pos) && fbits(ref_pos) == 0u,
               "bf16_signed_zero_init_plus0_exact",
               "ref=" + hex32(ref_pos) + " skip=" + hex32(skip_pos));
        report(fbits(ref_neg) != fbits(skip_neg),
               "bf16_signed_zero_init_minus0_control_fails",
               "ref=" + hex32(ref_neg) + " skip=" + hex32(skip_neg));
    }
    // Naive compaction/reassociation witness search (mode3, finite weights).
    {
        Rng rng(0xD73C0DEull);
        size_t elem_diff = 0, group_diff = 0, cases = 0;
        std::string witness;
        for (int it = 0; it < 2000 && (elem_diff == 0 || group_diff == 0); ++it) {
            const size_t K = 128;
            std::vector<u16> w(K), a(K);
            for (size_t i = 0; i < K; ++i) w[i] = random_finite_bf16(rng);
            for (size_t i = 0; i < K; ++i) a[i] = act_dense_triton(random_logit_bf16(rng));
            // Force one whole group and a few scattered elements to exact zero.
            const size_t zg = size_t(it % (K / 8));
            for (int j = 0; j < 8; ++j) a[zg * 8 + j] = 0x0000;
            for (size_t k = 0; k < K; k += 37) a[k] = 0x0000;
            float ref, ce, cg;
            run_compacted_bf16(w, a, m3, ref, ce, cg);
            ++cases;
            if (fbits(ref) != fbits(ce)) {
                ++elem_diff;
                if (witness.empty())
                    witness = "K=" + std::to_string(K) + " ref=" + hex32(ref) + " compact_elem=" + hex32(ce) +
                              " compact_group=" + hex32(cg);
            }
            if (fbits(ref) != fbits(cg)) ++group_diff;
        }
        report(elem_diff > 0, "bf16_naive_element_compaction_fails",
               "cases=" + std::to_string(cases) + " mismatches=" + std::to_string(elem_diff) +
                   " " + witness);
        report(group_diff > 0, "bf16_naive_group_compaction_fails",
               "cases=" + std::to_string(cases) + " mismatches=" + std::to_string(group_diff));
    }
}

void test_ftz_single_chain_hazard() {
    // Single FP32 accumulator chain (no final cross-lane reduction). Shows the
    // mode2 hazard that the actual GEMV final reductions may mask today.
    for (int mi = 0; mi < 4; ++mi) {
        const Mode &m = kModes[mi];
        float acc = 0.0f;
        // leaf0: normal BF16 operands whose exact product is an FP32 subnormal.
        acc = fma_m(bf16_to_f32(0x0080), 0.5f, acc, m); // 2^-126 * 0.5 = 2^-127
        const float after_first = acc;
        // leaf1: exact zero activation, finite weight.
        const float full = fma_m(0.0f, 1.0f, acc, m);
        const float noop = acc;
        const float addzero = add_m(acc, 0.0f, m);
        const bool noop_ok = same_float_bits(full, noop);
        const bool addzero_ok = same_float_bits(full, addzero);
        if (mi == 2) {
            report(!noop_ok && addzero_ok, "ftz_mode2_single_chain_addzero_required",
                   "after_first=" + hex32(after_first) + " full=" + hex32(full) +
                       " noop=" + hex32(noop) + " addzero=" + hex32(addzero));
        } else {
            report(noop_ok && addzero_ok, std::string("ftz_single_chain_") + m.name,
                   "full=" + hex32(full) + " noop=" + hex32(noop));
        }
    }
}

void test_prefill_tiles() {
    const Mode &m = kModes[3];
    // BF16 prefill tile model: fixed K-tile order, per-row 4-chain dot inside tile.
    // Test exact skip = all rows zero in the shared weight tile; naive = one row mask.
    {
        const size_t M = 4, K = 64, T = 16;
        std::vector<u16> w(K);
        Rng rng(77);
        for (size_t i = 0; i < K; ++i) w[i] = random_finite_bf16(rng);
        std::vector<std::vector<u16>> a(M, std::vector<u16>(K));
        for (size_t r = 0; r < M; ++r)
            for (size_t i = 0; i < K; ++i) a[r][i] = act_dense_triton(random_logit_bf16(rng));
        // Tile 1 (k=16..31) exactly zero for all rows; tile 2 zero only for row 0.
        for (size_t i = 16; i < 32; ++i)
            for (size_t r = 0; r < M; ++r) a[r][i] = 0;
        for (size_t i = 32; i < 48; ++i) a[0][i] = 0;
        auto run_tile_tree = [&](const std::vector<u8> *skip_tiles) {
            std::vector<float> out(M, 0.0f);
            for (size_t r = 0; r < M; ++r) {
                float chains[4] = {0, 0, 0, 0};
                for (size_t t = 0; t < K / T; ++t) {
                    if (skip_tiles && (*skip_tiles)[t]) continue;
                    for (size_t j = 0; j < T; ++j) {
                        const size_t i = t * T + j;
                        chains[j % 4] = fma_m(bf16_to_f32(w[i]), bf16_to_f32(a[r][i]), chains[j % 4], m);
                    }
                }
                out[r] = add_m(add_m(chains[0], chains[1], m), add_m(chains[2], chains[3], m), m);
            }
            return out;
        };
        const auto ref = run_tile_tree(nullptr);
        std::vector<u8> exact_tiles(K / T, 0), naive_row0_tiles(K / T, 0);
        for (size_t t = 0; t < K / T; ++t) {
            bool all_rows_zero = true;
            bool row0_zero = true;
            for (size_t j = 0; j < T; ++j) {
                for (size_t r = 0; r < M; ++r)
                    if (!bf16_zero(a[r][t * T + j])) all_rows_zero = false;
                if (!bf16_zero(a[0][t * T + j])) row0_zero = false;
            }
            exact_tiles[t] = all_rows_zero ? 1 : 0;
            naive_row0_tiles[t] = row0_zero ? 1 : 0;
        }
        const auto ex = run_tile_tree(&exact_tiles);
        const auto naive = run_tile_tree(&naive_row0_tiles);
        bool ex_ok = true, naive_bad = false;
        for (size_t r = 0; r < M; ++r) {
            ex_ok &= same_float_bits(ref[r], ex[r]);
            naive_bad |= !same_float_bits(ref[r], naive[r]);
        }
        report(ex_ok && naive_bad, "bf16_prefill_tile_intersection_vs_naive",
               "exact_rows_match=" + std::to_string(ex_ok) +
                   " naive_any_row_diff=" + std::to_string(naive_bad));
    }
    // MXFP4 tile/shared-weight model: skip block only when all token rows' quantized
    // group is zero; naive row-0 mask corrupts other rows.
    {
        const size_t M = 2, B = 4;
        Rng rng(991);
        std::vector<MxBlock> w(B);
        for (size_t b = 0; b < B; ++b) {
            w[b].scale = u8(120 + rng.below(8));
            for (int j = 0; j < 16; ++j) w[b].data[j] = u8(rng.next());
        }
        std::vector<std::vector<QGroup>> a(M, std::vector<QGroup>(B));
        for (size_t r = 0; r < M; ++r) {
            for (size_t b = 0; b < B; ++b) {
                u16 in[32];
                for (int j = 0; j < 32; ++j) in[j] = act_dense_triton(random_logit_bf16(rng));
                if (b == 1) for (int j = 0; j < 32; ++j) in[j] = 0; // all rows zero
                if (b == 2 && r == 0) for (int j = 0; j < 32; ++j) in[j] = 0; // row0 only
                quantize_group(in, a[r][b]);
            }
        }
        std::vector<u8> exact_skip(B, 0), naive_row0_skip(B, 0);
        for (size_t b = 0; b < B; ++b) {
            bool all = true, row0 = qgroup_zero(a[0][b]);
            for (size_t r = 0; r < M; ++r) if (!qgroup_zero(a[r][b])) all = false;
            exact_skip[b] = all ? 1 : 0;
            naive_row0_skip[b] = row0 ? 1 : 0;
        }
        bool ex_ok = true, naive_bad = false;
        for (size_t r = 0; r < M; ++r) {
            auto ref = mx_row(w, a[r], nullptr, m, MxTree::Strict32);
            auto ex = mx_row(w, a[r], &exact_skip, m, MxTree::Strict32, ScaleTable::HaloMesh, true, true, true);
            auto nv = mx_row(w, a[r], &naive_row0_skip, m, MxTree::Strict32, ScaleTable::HaloMesh, true, true, true);
            ex_ok &= (ref.ok == ex.ok) && same_float_bits(ref.y, ex.y);
            naive_bad |= (ref.ok != nv.ok) || !same_float_bits(ref.y, nv.y);
        }
        report(ex_ok && naive_bad, "mxfp4_prefill_tile_intersection_vs_naive",
               "exact_rows_match=" + std::to_string(ex_ok) +
                   " naive_row0_diff=" + std::to_string(naive_bad));
    }
}

void test_mxfp4_fuzz() {
    Rng rng(0xD73A4ull);
    const MxTree trees[3] = {MxTree::Strict32, MxTree::Gemv32, MxTree::Fast8};
    const char *tnames[3] = {"Strict32", "Gemv32", "Fast8"};
    for (int ti = 0; ti < 3; ++ti) {
        size_t cases = 0, skipped = 0, noop_mismatch[4] = {}, add_mismatch[4] = {};
        for (int it = 0; it < 200; ++it) {
            const size_t B = (it % 3 == 0) ? 2 : (it % 3 == 1) ? 4 : 36;
            std::vector<MxBlock> w(B);
            for (size_t b = 0; b < B; ++b) {
                w[b].scale = u8((it % 17 == 0) ? 0 : (it % 19 == 0) ? 254 : (110 + rng.below(20)));
                for (int j = 0; j < 16; ++j) w[b].data[j] = u8(rng.next());
            }
            std::vector<QGroup> a(B);
            bool qvalid = true;
            for (size_t b = 0; b < B; ++b) {
                u16 in[32];
                const bool make_zero = ((b + size_t(it)) % 4 == 0);
                for (int j = 0; j < 32; ++j) {
                    in[j] = make_zero ? u16(0) : act_dense_triton(random_logit_bf16(rng));
                }
                if (!quantize_group(in, a[b])) qvalid = false;
            }
            std::vector<u8> skip(B, 0);
            for (size_t b = 0; b < B; ++b) {
                skip[b] = qgroup_zero(a[b]) ? 1 : 0;
                skipped += skip[b];
            }
            for (int mi = 0; mi < 4; ++mi) {
                const Mode &m = kModes[mi];
                auto refm = mx_row(w, a, nullptr, m, trees[ti], ScaleTable::HaloMesh, true, false, qvalid);
                auto exn = mx_row(w, a, &skip, m, trees[ti], ScaleTable::HaloMesh, true, false, qvalid);
                auto exa = mx_row(w, a, &skip, m, trees[ti], ScaleTable::HaloMesh, true, true, qvalid);
                auto cmp = [](const MxEvalResult &x, const MxEvalResult &y) {
                    if (x.ok != y.ok) return false;
                    if (!x.ok) return true;
                    return same_float_bits(x.y, y.y);
                };
                if (!cmp(refm, exn)) ++noop_mismatch[mi];
                if (!cmp(refm, exa)) ++add_mismatch[mi];
            }
            ++cases;
        }
        for (int mi = 0; mi < 4; ++mi) {
            report(noop_mismatch[mi] == 0 || mi == 2,
                   std::string("mxfp4_fuzz_noop_") + tnames[ti] + "_" + kModes[mi].name,
                   "cases=" + std::to_string(cases) + " skipped_blocks=" + std::to_string(skipped) +
                       " mismatch=" + std::to_string(noop_mismatch[mi]));
            report(add_mismatch[mi] == 0,
                   std::string("mxfp4_fuzz_addzero_") + tnames[ti] + "_" + kModes[mi].name,
                   "cases=" + std::to_string(cases) + " mismatch=" + std::to_string(add_mismatch[mi]));
        }
    }
}

void test_mxfp4_exceptions() {
    const Mode &m3 = kModes[3];
    auto make_zero_group = []() {
        QGroup q;
        q.v.fill(0.0f);
        q.scale = 1.0f;
        return q;
    };
    auto make_one_block = [](u8 scale, u8 fill) {
        MxBlock w;
        w.scale = scale;
        w.data.fill(fill);
        return w;
    };
    // 0xFF scale in a zero-activation block: HaloMesh rejects, naive skip returns OK.
    {
        std::vector<MxBlock> w(1, make_one_block(255, 0x11));
        std::vector<QGroup> a(1, make_zero_group());
        std::vector<u8> skip{1};
        auto ref = mx_row(w, a, nullptr, m3, MxTree::Gemv32, ScaleTable::HaloMesh, true, false, true);
        auto ex = mx_row(w, a, &skip, m3, MxTree::Gemv32, ScaleTable::HaloMesh, true, true, true);
        auto naive = mx_row(w, a, &skip, m3, MxTree::Gemv32, ScaleTable::HaloMesh, false, false, true);
        report(!ref.ok && !ex.ok && naive.ok, "mxfp4_scale255_reject_vs_naive_skip",
               "ref_ok=" + std::to_string(ref.ok) + " exact_ok=" + std::to_string(ex.ok) +
                   " naive_unchecked_ok=" + std::to_string(naive.ok) +
                   " naive_y=" + hex32(naive.y));
    }
    // Alternate vLLM table: 0xFF -> Inf; 0*Inf -> NaN; skip suppresses NaN.
    {
        std::vector<MxBlock> w(1, make_one_block(255, 0x11));
        std::vector<QGroup> a(1, make_zero_group());
        std::vector<u8> skip{1};
        auto ref = mx_row(w, a, nullptr, m3, MxTree::Gemv32, ScaleTable::VllmPython, false, false, true);
        auto naive = mx_row(w, a, &skip, m3, MxTree::Gemv32, ScaleTable::VllmPython, false, false, true);
        report(!ref.ok && std::isnan(ref.y) && naive.ok,
               "mxfp4_scale255_vllm_inf_nan_vs_naive_skip",
               "ref=" + hex32(ref.y) + " naive=" + hex32(naive.y));
    }
    // E8M0 0x00 semantics differ between HaloMesh/OCP (2^-127) and Python ref (0.0)
    // for nonzero activation; skipping a zero activation block is safe in both.
    {
        MxBlock wb = make_one_block(0, 0x11); // codes 1 and 1 -> weight 0.5*scale
        QGroup q;
        u16 in[32];
        for (int j = 0; j < 32; ++j) in[j] = f32_to_bf16(1.0f);
        quantize_group(in, q);
        std::vector<MxBlock> w{wb};
        std::vector<QGroup> a{q};
        auto ref_h = mx_row(w, a, nullptr, m3, MxTree::Gemv32, ScaleTable::HaloMesh, false, false, true);
        auto ref_v = mx_row(w, a, nullptr, m3, MxTree::Gemv32, ScaleTable::VllmPython, false, false, true);
        std::vector<QGroup> az{make_zero_group()};
        std::vector<u8> skip{1};
        auto skip_h = mx_row(w, az, &skip, m3, MxTree::Gemv32, ScaleTable::HaloMesh, false, true, true);
        auto skip_v = mx_row(w, az, &skip, m3, MxTree::Gemv32, ScaleTable::VllmPython, false, true, true);
        auto ref_hz = mx_row(w, az, nullptr, m3, MxTree::Gemv32, ScaleTable::HaloMesh, false, false, true);
        auto ref_vz = mx_row(w, az, nullptr, m3, MxTree::Gemv32, ScaleTable::VllmPython, false, false, true);
        report(!same_float_bits(ref_h.y, ref_v.y),
               "mxfp4_scale0_reference_table_ambiguity",
               "ocp=" + hex32(ref_h.y) + " vllm_py=" + hex32(ref_v.y));
        report(same_float_bits(ref_hz.y, skip_h.y) && same_float_bits(ref_vz.y, skip_v.y),
               "mxfp4_scale0_zero_activation_skip_ok_both",
               "ocp_zero=" + hex32(ref_hz.y) + " vllm_zero=" + hex32(ref_vz.y));
    }
    // Signed zero E2M1 code 0x8 (negative zero) and zero activation: exact bitwise.
    {
        MxBlock wb = make_one_block(127, 0x88); // both nibbles code 8 = -0
        std::vector<MxBlock> w{wb};
        std::vector<QGroup> a{make_zero_group()};
        std::vector<u8> skip{1};
        auto ref = mx_row(w, a, nullptr, m3, MxTree::Gemv32, ScaleTable::HaloMesh, false, false, true);
        auto ex = mx_row(w, a, &skip, m3, MxTree::Gemv32, ScaleTable::HaloMesh, false, true, true);
        report(same_float_bits(ref.y, ex.y) && ref.y == 0.0f,
               "mxfp4_signed_zero_weight_activation",
               "ref=" + hex32(ref.y) + " exact=" + hex32(ex.y));
    }
    // NaN activation input group rejected by quantization; naive predicate skips.
    {
        u16 in[32];
        for (int j = 0; j < 32; ++j) in[j] = 0x7fc0;
        QGroup q;
        const bool valid = quantize_group(in, q);
        std::vector<MxBlock> w(1, make_one_block(127, 0x11));
        std::vector<QGroup> a(1, make_zero_group());
        std::vector<u8> naive_skip{1};
        auto ref = mx_row(w, a, nullptr, m3, MxTree::Gemv32, ScaleTable::HaloMesh, false, false, false);
        auto naive = mx_row(w, a, &naive_skip, m3, MxTree::Gemv32, ScaleTable::HaloMesh, false, true, true);
        report(!valid && !ref.ok && naive.ok, "mxfp4_nan_activation_quant_reject",
               "quant_valid=" + std::to_string(valid) + " ref_ok=" + std::to_string(ref.ok) +
                   " naive_skip_ok=" + std::to_string(naive.ok));
    }
    // Naive whole-block compaction witnesses.
    Rng rng(0xD73C0FFEEull);
    for (MxTree tree : {MxTree::Gemv32, MxTree::Fast8, MxTree::Strict32}) {
        size_t cases = 0, mismatch = 0;
        std::string witness;
        for (int it = 0; it < 300 && mismatch < 3; ++it) {
            const size_t B = 36;
            std::vector<MxBlock> w(B);
            for (size_t b = 0; b < B; ++b) {
                w[b].scale = u8(120 + rng.below(8));
                for (int j = 0; j < 16; ++j) w[b].data[j] = u8(rng.next());
            }
            std::vector<QGroup> a(B);
            for (size_t b = 0; b < B; ++b) {
                u16 in[32];
                for (int j = 0; j < 32; ++j) in[j] = act_dense_triton(random_logit_bf16(rng));
                if (b == 7) for (int j = 0; j < 32; ++j) in[j] = 0;
                quantize_group(in, a[b]);
            }
            auto ref = mx_row(w, a, nullptr, m3, tree);
            auto cmp = mx_row_compact(w, a, m3, tree);
            ++cases;
            if (ref.ok != cmp.ok || (ref.ok && !same_float_bits(ref.y, cmp.y))) {
                ++mismatch;
                if (witness.empty())
                    witness = "ref=" + hex32(ref.y) + " compact=" + hex32(cmp.y);
            }
        }
        const char *tn = tree == MxTree::Gemv32 ? "Gemv32" : tree == MxTree::Fast8 ? "Fast8" : "Strict32";
        const bool expect_fail = (tree != MxTree::Strict32);
        report(expect_fail ? mismatch > 0 : mismatch == 0,
               std::string("mxfp4_naive_block_compaction_") + tn,
               "cases=" + std::to_string(cases) + " mismatches=" + std::to_string(mismatch) +
                   " " + witness);
    }
}

void test_break_even() {
    auto pw = [](double p, double n) { return std::pow(p, n); };
    std::printf("\n=== Synthetic break-even (no hardware measurements) ===\n");
    // Cost model per group/block: baseline ops = load + FMA/dot ops; check = 1 or 2 ops.
    // BF16 group 8: 1 16B load + 8 FMA = 9 ops; MXFP4 block 32: 1 16B load + 1 scale +
    // 16 dot2 + ~4 add/mul = 22 ops (precomputed mask check counted separately).
    const double base_bf16 = 9.0, base_mx = 22.0;
    for (double check : {1.0, 2.0}) {
        std::printf("check_overhead_ops=%.0f: q_break(bf16_group8)=%.4f q_break(mxfp4_block32)=%.4f\n",
                    check, check / base_bf16, check / base_mx);
    }
    const double p = 0.5;
    const double qg8 = pw(p, 8);
    const double qg16 = pw(p, 16);
    const double qg32 = pw(p, 32);
    const double qg64 = pw(p, 64);
    const double qg256 = pw(p, 256);
    const double q_break_bf16_1 = 1.0 / base_bf16;
    const double q_break_mx_1 = 1.0 / base_mx;
    std::printf("p_act=%.2f: q(g=8)=%.6g q(16)=%.6g q(32)=%.6g q(64)=%.6g q(256)=%.6g\n",
                p, qg8, qg16, qg32, qg64, qg256);
    std::printf("native row-major, independent ReLU2 p=0.5:\n");
    std::printf("  BF16 g=8 : q_group=%.3e < q_break=%.3f ; sector(g=16)=%.3e ; bytes_saved<=%.3e\n",
                qg8, q_break_bf16_1, qg16, qg16);
    std::printf("  MXFP4 b=32: q_block=%.3e < q_break=%.3f ; sector(2 blocks=64)=%.3e ; bytes_saved<=%.3e\n",
                qg32, q_break_mx_1, qg64, qg64);
    std::printf("  project-maya 256-group: q_group=%.3e (only structured/dead blocks)\n", qg256);
    // Prefill shared-weight tile: all M rows zero.
    for (int M : {1, 16, 128}) {
        std::printf("prefill M=%3d: BF16 tile16 q=%.3e ; MXFP4 block32 q=%.3e\n",
                    M, pw(p, 16.0 * M), pw(p, 32.0 * M));
    }
    // Conditional K-major / static schemas.
    const double q_pair = p * p; // both K elements in a packed nibble pair are zero
    const double bytes_pair = (16.0 / 17.0) * q_pair;
    const double q_pair_break = (17.0 / 16.0) * q_break_mx_1;
    std::printf("conditional K-major (tree/format change, not current reference):\n");
    std::printf("  BF16 skip active row fraction=%.3f (break-even checks above)\n", p);
    std::printf("  MXFP4 pair skip fraction=%.3f effective bytes=%.3f (break-even q_pair>%.4f, p_act>%.4f)\n",
                q_pair, bytes_pair, q_pair_break, std::sqrt(q_pair_break));
    // Structured/dead whole-group fraction d vs independent dead feature fraction f.
    std::printf("group all-zero probability models (g=8, p_live_zero=0.5):\n");
    for (double d : {0.0, 0.01, 0.1, 0.3}) {
        const double q_struct = d + (1.0 - d) * qg8;
        std::printf("  block-structured dead group fraction d=%.2f => q_group=%.4f (q_break=%.3f)\n",
                    d, q_struct, q_break_bf16_1);
    }
    for (double f : {0.1, 0.5}) {
        const double q_rand = pw(f, 8) + (1.0 - pw(f, 8)) * qg8;
        std::printf("  independent dead feature fraction f=%.1f => q_group=%.6g\n", f, q_rand);
    }
    // Metadata sizes and amortized setup for actual target dims.
    const double dense_mask_bytes = 22528.0 / 8.0 / 8.0;
    const double shared_mask_bytes = 7168.0 / 8.0 / 8.0;
    const double expert_mask_bytes = 7168.0 / 32.0 / 8.0;
    std::printf("skip mask bytes/token: dense BF16=%.0f shared BF16=%.0f expert MXFP4=%.0f\n",
                dense_mask_bytes, shared_mask_bytes, expert_mask_bytes);
    std::printf("per-row check counts: dense BF16 N*G=%u shared=%u expert MXFP4=%u\n",
                5632u * (22528u / 8u), 5632u * (7168u / 8u), 1536u * (7168u / 32u));
    std::printf("W2 MACs: dense=%llu shared=%llu expert=%llu\n",
                (unsigned long long)5632 * 22528, (unsigned long long)5632 * 7168,
                (unsigned long long)1536 * 7168);
    std::printf("static zero weight packet fraction s: break-even s>q_break (unknown, no weight access)\n");
    std::printf("metadata setup per token O(K/group) vs W2 MACs: dense=%.4f%% shared=%.4f%% expert=%.4f%%\n",
                100.0 * (22528.0 / 8.0) / (5632.0 * 22528.0),
                100.0 * (7168.0 / 8.0) / (5632.0 * 7168.0),
                100.0 * (7168.0 / 32.0) / (1536.0 * 7168.0));
}

} // namespace

int main(int argc, char **argv) {
    bool run_fuzz = true, run_breakeven = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--breakeven-only") { run_fuzz = false; }
        if (a == "--falsify-only") { run_breakeven = false; }
    }
    if (run_fuzz) {
        test_activation_paths();
        test_bf16_target_dims_shift();
        test_bf16_fuzz();
        test_bf16_exceptions();
        test_ftz_single_chain_hazard();
        test_prefill_tiles();
        test_mxfp4_fuzz();
        test_mxfp4_exceptions();
    }
    if (run_breakeven) test_break_even();
    std::printf("\n%s failures=%d\n", g_fail ? "RESULT: FAIL" : "RESULT: PASS", g_fail);
    return g_fail ? 1 : 0;
}
