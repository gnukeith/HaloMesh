// E10: E09 ML5 loader descriptors -> native MXFP4 routed-expert path, 3 ranks.
//
// Host-only.  Links the unmodified E09 loader, builds a miniature published
// checkpoint from the loader's own expected table, runs one routed MoE
// operation as three rank contexts that fetch only their own spans, and
// reassembles.  Layout, scales and routing follow the official vLLM ML5
// excerpts; the GEMM contract follows the v8 native MXFP4 x E4M3 path.
//
//   e10_moe <scratch-dir> [--controls]
#include "hm_ml5_loader.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using namespace hml5;

namespace {

// ------------------------------------------------------------- bit helpers --
inline uint32_t bits_of(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float real_of(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float expand(uint16_t b) { return real_of(uint32_t(b) << 16); }

// bf16 round-to-nearest-even, NaN canonicalised: v8 kernels/hip/formats.hpp.
inline uint16_t bf16(float f) {
    const uint32_t u = bits_of(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// E2M1 -> fp32 by the official bit construction (_e2m1_to_f32).
inline float e2m1(unsigned code) {
    const unsigned ex = (code >> 1) & 3u, man = code & 1u;
    const bool nonzero = (ex > 0) || (man > 0);
    const uint32_t fexp = nonzero ? ex + 126u : 0u;
    const uint32_t fman = ex > 0 ? man : 0u;
    return real_of(((code >> 3) << 31) | (fexp << 23) | (fman << 22));
}
// Same table as v8 kernels/hip/formats.hpp::fp4, kept as a cross-check.
inline float e2m1_v8(unsigned u) {
    const unsigned m = u & 7u;
    const uint32_t mag = m < 2u ? m * 0x3f000000u : (252u + m) << 22;
    return real_of(mag | ((u & 8u) << 28));
}

// E8M0 -> fp32.  Official dequant: 0 -> 2^-127, 255 -> +inf.
inline float e8m0_official(uint8_t s) {
    return s == 0 ? real_of(0x00400000u) : real_of(uint32_t(s) << 23);
}
// v8 kernel: 255 -> NaN.
inline float e8m0_v8(uint8_t s) {
    return s == 255 ? real_of(0x7fc00000u) : real_of(s ? uint32_t(s) << 23 : 0x00400000u);
}

// E4M3FN and the E8M0 exponent picker: v8 kernels/tests/reference.hpp.
inline float e4(int u) {
    const int ex = (u >> 3) & 15, m = u & 7;
    if ((u & 127) == 127) return NAN;
    return std::ldexp(float(ex ? 8 + m : m), ex ? ex - 10 : -9) * (u & 128 ? -1.f : 1.f);
}
inline int exponent_of(float x) {
    const int e = std::ilogb(x);
    return e + 127 + (std::ldexp(1.f, e) < x);
}
inline uint8_t nearest8(float x) {
    const float a = std::fabs(x);
    int lo = 0, hi = 126;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        const float boundary = .5f * (e4(mid) + e4(mid + 1));
        if (a > boundary || (a == boundary && (mid & 1))) lo = mid + 1;
        else hi = mid;
    }
    return uint8_t(lo | (std::signbit(x) ? 128 : 0));
}

// Declared sigmoid: fp64 libm exp, rounded once to fp32.  The official
// implementation is not pinned by the supplied excerpts; see control C10.
inline float sigmoid_decl(float x) { return float(1.0 / (1.0 + std::exp(-(double)x))); }
inline float sigmoid_fp32(float x) { return 1.f / (1.f + std::exp(-x)); }

uint64_t fnv1a(std::string_view s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}

// ------------------------------------------------------------------ config --
struct Cfg {
    bool nibble_high_first = false;  // C1
    bool scale0_is_zero = false;     // C2
    bool scale255_nan = false;       // C3
    bool dequant_no_bf16 = false;    // C4
    bool tie_desc = false;           // C5
    bool act_triton = false;         // C6
    bool route_in_mid = false;       // C7
    bool rank_desc = false;          // C8
    bool dot_fma = false;            // C9
    bool sig_fp32_expf = false;      // C10
    bool sig_sum_reverse = false;    // C10
    bool expert_route_order = false; // C11
    bool tanh_fp32 = false;          // C12
    bool pad_official = false;       // P1 (must NOT change the result)
    bool pad_bad_stride = false;     // P2 (must change the result)
    bool flat_accum = false;         // C13 (no per-rank partial sums)
    bool tree_reduce = false;        // C14 (p0 + (p1 + p2))
    bool v8_router = false;         // C15 (sqrt(softplus) keys, raw/total)
    bool bias_score_space = false;  // C16 (bias on sigmoid scores)
};

// One published MXFP4 matrix: packed E2M1 rows plus E8M0 block scales.
struct Mat {
    unsigned rows = 0, cols = 0;             // cols is the unpacked width
    unsigned scale_blocks_per_row = 0;       // 0 means cols / 32
    std::vector<uint8_t> data, scales;
};

inline unsigned blocks_of(const Mat &m) {
    return m.scale_blocks_per_row ? m.scale_blocks_per_row : m.cols / 32;
}

// Official dequant_routed_mxfp4: bf16 out, low nibble first, fp32 product.
std::vector<uint16_t> dequant(const Mat &w, const Cfg &c) {
    std::vector<uint16_t> out(size_t(w.rows) * w.cols);
    const unsigned blocks = w.cols / 32;
    for (unsigned r = 0; r < w.rows; r++)
        for (unsigned b = 0; b < blocks; b++) {
            const uint8_t sb = w.scales[size_t(r) * blocks + b];
            const float sf = c.scale0_is_zero && sb == 0 ? 0.f
                            : (c.scale255_nan ? e8m0_v8(sb) : e8m0_official(sb));
            for (unsigned j = 0; j < 16; j++) {
                const unsigned packed = w.data[size_t(r) * (w.cols / 2) + b * 16 + j];
                const unsigned lo = c.nibble_high_first ? packed >> 4 : packed & 0xF;
                const unsigned hi = c.nibble_high_first ? packed & 0xF : packed >> 4;
                const float pl = e2m1(lo) * sf, ph = e2m1(hi) * sf;
                out[size_t(r) * w.cols + b * 32 + 2 * j] =
                    c.dequant_no_bf16 ? uint16_t(bits_of(pl) >> 16) : bf16(pl);
                out[size_t(r) * w.cols + b * 32 + 2 * j + 1] =
                    c.dequant_no_bf16 ? uint16_t(bits_of(ph) >> 16) : bf16(ph);
            }
        }
    return out;
}

// v8 kernels/tests/reference.hpp::project, MXFP4 weights x E4M3 activations.
std::vector<float> project(const std::vector<uint16_t> &x, const Mat &w, unsigned n,
                           unsigned k, const Cfg &c) {
    const unsigned m = unsigned(x.size() / k);
    std::vector<float> a(size_t(m) * k), sa(size_t(m) * k / 32), b(size_t(n) * k),
        sb(w.scales.size()), y(size_t(m) * n);
    for (size_t i = 0; i < sa.size(); i++) {
        float peak = 1.e-4f;
        for (int j = 0; j < 32; j++) peak = std::max(peak, std::fabs(expand(x[32 * i + j])));
        sa[i] = e8m0_official(uint8_t(exponent_of(peak / 448.f)));
        for (int j = 0; j < 32; j++)
            a[i * 32 + j] = e4(nearest8(expand(x[i * 32 + j]) / sa[i]));
    }
    for (size_t i = 0; i < b.size(); i++) {
        const unsigned packed = w.data[i / 2];
        const unsigned code = c.nibble_high_first ? packed >> (4 * (1 - (i % 2)))
                                                  : packed >> (4 * (i % 2));
        b[i] = e2m1(code & 0xF);
    }
    for (size_t i = 0; i < sb.size(); i++) sb[i] = e8m0_official(w.scales[i]);
    const unsigned wb = blocks_of(w);
    for (unsigned row = 0; row < m; row++)
        for (unsigned col = 0; col < n; col++) {
            float total = 0;
            for (unsigned z = 0; z < k; z += 32) {
                float dot = 0;
                for (int j = 0; j < 32; j++) {
                    const float p = a[row * k + z + j] * b[col * k + z + j];
                    dot = c.dot_fma ? std::fma(a[row * k + z + j], b[col * k + z + j], dot)
                                    : dot + p;
                }
                total += dot * sa[(row * k + z) / 32] * sb[(size_t(col) * wb + z / 32)];
            }
            y[row * n + col] = total;
        }
    return y;
}

// Official ML5 activation.  Torch rounding point: clamp*tanh(x/clamp) is
// rounded to bf16 before relu and square.
inline uint16_t clamped_relu2(float a, float clamp, const Cfg &c) {
    if (c.act_triton) {
        const float clamped = float((double)clamp * std::tanh((double)a / (double)clamp));
        float relu = clamped;
        if (!(relu > 0.f)) relu = (relu != relu) ? relu : 0.f;
        return bf16(relu * relu);
    }
    const float clamped = c.tanh_fp32
        ? clamp * std::tanh(a / clamp)
        : float((double)clamp * std::tanh((double)a / (double)clamp));
    float relu = expand(bf16(clamped));
    if (!(relu > 0.f)) relu = (relu != relu) ? relu : 0.f;
    return bf16(relu * relu);
}

// Official sigmoid_bias_routing, logit-space bias, renormalised, scaled.
struct Route { std::vector<unsigned> ids; std::vector<float> w; };
Route route_official(const float *logits, const float *bias, unsigned E, unsigned topk,
                     float routed_scale, const Cfg &c) {
    if (c.v8_router) {
        // v8 kernels/tests/reference.hpp::route: sqrt(softplus(z)) keys and
        // raw/total weights.  This is not the ML5 contract.
        std::vector<float> raw(E);
        for (unsigned e = 0; e < E; e++) {
            const float z = logits[e];
            raw[e] = std::sqrt(z > 20.f ? z : std::log1p(std::exp(z)));
        }
        std::vector<unsigned> ord(E);
        std::iota(ord.begin(), ord.end(), 0u);
        std::stable_sort(ord.begin(), ord.end(), [&](unsigned x, unsigned y) {
            const float kx = raw[x] + bias[x], ky = raw[y] + bias[y];
            if (kx != ky) return kx > ky;
            return x < y;
        });
        Route rv;
        float total = 0;
        for (unsigned i = 0; i < topk; i++) { rv.ids.push_back(ord[i]); total += raw[ord[i]]; }
        rv.w.resize(topk);
        for (unsigned i = 0; i < topk; i++) rv.w[i] = raw[rv.ids[i]] / (total + 1.e-20f) * 1.5f;
        return rv;
    }
    std::vector<float> keys(E);
    for (unsigned e = 0; e < E; e++) {
        float k = c.bias_score_space ? sigmoid_decl(logits[e]) + bias[e] : logits[e] + bias[e];
        if (k != k) k = INFINITY;          // official: NaN key becomes +inf
        keys[e] = k;
    }
    std::vector<unsigned> order(E);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](unsigned x, unsigned y) {
        if (keys[x] != keys[y]) return keys[x] > keys[y];
        return c.tie_desc ? x > y : x < y;  // official: lower expert id wins
    });
    Route r;
    for (unsigned i = 0; i < topk; i++) r.ids.push_back(order[i]);
    r.w.resize(topk);
    for (unsigned i = 0; i < topk; i++)
        r.w[i] = c.sig_fp32_expf ? sigmoid_fp32(logits[r.ids[i]])
                                 : sigmoid_decl(logits[r.ids[i]]);
    float sum = 0;
    if (c.sig_sum_reverse)
        for (int i = int(topk) - 1; i >= 0; i--) sum += r.w[size_t(i)];
    else
        for (unsigned i = 0; i < topk; i++) sum += r.w[i];
    for (unsigned i = 0; i < topk; i++) r.w[i] = r.w[i] / sum * routed_scale;
    return r;
}

// --------------------------------------------------------------- fixture ---
struct Ent {
    std::string name, dtype;
    std::vector<uint32_t> shape;
    std::vector<uint8_t> bytes;
};

const char *kSpec =
    "{\"dim\":64,\"n_layers\":2,\"head_dim\":32,\"hidden_dim\":64,"
    "\"n_heads\":3,\"n_kv_heads\":1,\"vocab_size\":128,\"tied_embeddings\":false,"
    "\"hybrid_layer_pattern\":\"*E\","
    "\"dsa\":{\"n_heads\":3,\"head_dim\":32,\"sharing\":\"full,off\"},"
    "\"moe\":{\"num_experts\":8,\"num_experts_per_tok\":3,\"expert_hidden_dim\":64,"
    "\"expert_latent_dim\":64,\"num_shared_experts\":1},"
    "\"gdp\":{\"n_qk_heads\":1,\"n_v_heads\":1,\"qk_head_dim\":32,"
    "\"v_head_dim\":32,\"num_householder\":1,\"conv_kernel_size\":2},"
    "\"residual\":{\"wide_residual\":{\"num_residuals\":3}},"
    "\"mtp\":{\"n_layers\":0},"
    "\"vision_encoder\":{\"num_hidden_layers\":0,\"hidden_size\":64,"
    "\"intermediate_size\":64,\"num_attention_heads\":2,\"num_channels\":3,"
    "\"patch_size\":14,\"spatial_merge_size\":2}}";

constexpr unsigned kExperts = 8, kTopK = 3, kLatent = 64, kInter = 64, kTokens = 4;
constexpr float kClamp = 16.0f, kRoutedScale = 3.16f;

bool write_all(const std::string &path, const std::vector<uint8_t> &blob) {
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t n = std::fwrite(blob.data(), 1, blob.size(), f);
    std::fclose(f);
    return n == blob.size();
}
void put_u64(std::vector<uint8_t> *b, uint64_t v) {
    for (int k = 0; k < 8; k++) b->push_back(uint8_t((v >> (8 * k)) & 0xFF));
}
uint32_t itemsize_of(const std::string &d) { return d == "BF16" ? 2 : d == "F32" ? 4 : 1; }

int expert_of(const std::string &name) {
    const size_t p = name.find("experts.");
    if (p == std::string::npos) return -1;
    return std::atoi(name.c_str() + p + 8);
}
bool ends_with(const std::string &s, const char *suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

void fill(Ent &e) {
    size_t n = 1;
    for (uint32_t s : e.shape) n *= s;
    const uint32_t isz = itemsize_of(e.dtype);
    e.bytes.assign(n * isz, 0);
    const uint64_t h = fnv1a(e.name);
    const int ex = expert_of(e.name);

    if (ex >= 0 && ends_with(e.name, ".weight_scale")) {
        // E8M0 block scales.  Ordinary rows sit near 2^-9..2^-1; expert 0
        // carries scale bytes 0 and 1; expert 7 is the unusual-scale expert.
        for (size_t i = 0; i < n; i++) e.bytes[i] = uint8_t(112 + ((h + i * 7) % 15));
        if (ex == 0 && n >= 4) { e.bytes[0] = 0; e.bytes[1] = 1; }
        // Experts 0 and 6 project down with tiny scales, so their routed
        // contribution is ~1e-7 of the others: the cross-expert and cross-rank
        // sums then round and reduction order becomes visible.
        if ((ex == 0 || ex == 6) && e.name.find("w2.weight_scale") != std::string::npos)
            for (size_t i = 0; i < n; i++) e.bytes[i] = uint8_t(100 + (i % 5));
        if (ex == 7) {
            for (size_t i = 0; i < n; i++) e.bytes[i] = uint8_t(120 + (i % 5));
            if (n >= 8) { e.bytes[2] = 255; e.bytes[3] = 255; e.bytes[4] = 0; }
        }
        return;
    }
    if (ex >= 0 && (ends_with(e.name, "w1.weight") || ends_with(e.name, "w2.weight"))) {
        // Packed E2M1, two codes per byte.  i*37 mod 256 visits every byte
        // value, so every E2M1 code including -0.0 appears.
        for (size_t i = 0; i < n; i++) e.bytes[i] = uint8_t((h >> 3) + i * 37 + (i >> 4));
        if (ex == 3 && n >= 32) for (size_t i = 0; i < 32; i++) e.bytes[i] = 0x88;  // -0.0 row
        return;
    }
    if (e.name == "layers.0.router_biases") {
        const float bias[kExperts] = {0.5f, -0.25f, 0.f, 0.75f, -0.5f, 0.25f, 0.125f, -0.125f};
        for (size_t i = 0; i < n && i < kExperts; i++) std::memcpy(&e.bytes[i * 4], &bias[i], 4);
        return;
    }
    for (size_t i = 0; i < n; i++) {
        const int v = int((h + i * 7) % 17) - 8;
        if (e.dtype == "BF16") {
            const uint16_t b = bf16(float(v));
            std::memcpy(&e.bytes[i * 2], &b, 2);
        } else if (e.dtype == "F32") {
            const float f = float(v);
            std::memcpy(&e.bytes[i * 4], &f, 4);
        } else {
            e.bytes[i] = uint8_t((h + i) & 0xFF);
        }
    }
}

std::string header_of(const std::vector<Ent> &ents, std::vector<std::pair<uint64_t, uint64_t>> *offs) {
    std::string js = "{";
    uint64_t off = 0;
    offs->clear();
    for (const Ent &e : ents) {
        const uint64_t al = itemsize_of(e.dtype);
        off = (off + al - 1) / al * al;
        offs->emplace_back(off, off + e.bytes.size());
        off += e.bytes.size();
    }
    for (size_t i = 0; i < ents.size(); i++) {
        if (i) js += ",";
        js += "\"" + ents[i].name + "\":{\"dtype\":\"" + ents[i].dtype + "\",\"shape\":[";
        for (size_t d = 0; d < ents[i].shape.size(); d++) {
            if (d) js += ",";
            js += std::to_string(ents[i].shape[d]);
        }
        js += "],\"data_offsets\":[" + std::to_string((*offs)[i].first) + "," +
              std::to_string((*offs)[i].second) + "]}";
    }
    js += "}";
    return js;
}

std::vector<uint8_t> payload_of(const std::vector<Ent> &ents) {
    std::vector<uint8_t> p;
    uint64_t off = 0;
    for (const Ent &e : ents) {
        const uint64_t al = itemsize_of(e.dtype);
        off = (off + al - 1) / al * al;
        while (p.size() < off) p.push_back(0);
        p.insert(p.end(), e.bytes.begin(), e.bytes.end());
        off += e.bytes.size();
    }
    return p;
}

bool write_shard(const std::string &path, const std::vector<Ent> &ents) {
    std::vector<std::pair<uint64_t, uint64_t>> offs;
    std::string h = header_of(ents, &offs);
    while (h.size() % 8 != 0) h += ' ';
    std::vector<uint8_t> blob;
    put_u64(&blob, h.size());
    blob.insert(blob.end(), h.begin(), h.end());
    const std::vector<uint8_t> p = payload_of(ents);
    blob.insert(blob.end(), p.begin(), p.end());
    return write_all(path, blob);
}

std::vector<Ent> ents_from_expected(Loader &L) {
    std::vector<Ent> out;
    out.reserve(L.tensors.size());
    for (uint32_t id = 0; id < L.tensors.size(); id++) {
        Ent e;
        e.name = std::string(L.tensor_name(id));
        e.dtype = dtype_name(L.tensors[id].dtype);
        for (uint32_t k = 0; k < L.tensors[id].rank; k++) e.shape.push_back(L.tensors[id].shape[k]);
        fill(e);
        out.push_back(e);
    }
    return out;
}

// ----------------------------------------------------------------- inputs ---
struct Inputs {
    std::vector<uint16_t> x;        // [T][latent] bf16
    std::vector<float> logits;      // [T][E] fp32
};

Inputs make_inputs() {
    Inputs in;
    in.x.assign(size_t(kTokens) * kLatent, 0);
    in.logits.assign(size_t(kTokens) * kExperts, 0.f);
    const float bias[kExperts] = {0.5f, -0.25f, 0.f, 0.75f, -0.5f, 0.25f, 0.125f, -0.125f};
    // Keys (logits + bias) are exact multiples of 0.125, so the fp32 add is
    // exact and the only freedom left is the tie rule.
    const float keys[kTokens][kExperts] = {
        {0.5f, 3.0f, 0.25f, 2.0f, 0.0f, -0.5f, 1.0f, -1.0f},   // t0: 1,3,6 -> all ranks
        {1.0f, 0.5f, 2.0f, 0.25f, 1.0f, 1.5f, 0.0f, -0.5f},    // t1: 2,5 then 0|4 tie
        {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},      // t2: full tie -> 0,1,2
        {0.0f, 0.0f, 0.0f, 3.0f, 2.0f, 1.0f, 0.0f, 0.125f},    // t3: 3,4,5 -> rank 1 only
    };
    for (unsigned t = 0; t < kTokens; t++)
        for (unsigned e = 0; e < kExperts; e++) in.logits[t * kExperts + e] = keys[t][e] - bias[e];
    for (unsigned t = 0; t < kTokens; t++)
        for (unsigned j = 0; j < kLatent; j++) {
            const uint64_t h = fnv1a("x" + std::to_string(t * 131 + j));
            const float v = (float(int(h % 2049)) - 1024.f) / 1024.f;
            in.x[size_t(t) * kLatent + j] = bf16(v);
        }
    // Token 3 block 0 holds the widest E4M3 spread one 32-element block can
    // carry (2^8 down to the 2^-9 subnormal), so the block dot really rounds.
    for (unsigned j = 0; j < 32 && j < kLatent; j++)
        in.x[size_t(3) * kLatent + j] = bf16((j & 1) ? 0x1p-17f : ((j & 2) ? -1.0f : 1.0f));
    return in;
}

bool write_inputs(const std::string &path, const Inputs &in) {
    std::vector<uint8_t> b;
    b.insert(b.end(), {'E', '1', '0', 'I'});
    for (uint32_t v : {kTokens, kLatent, kExperts}) {
        for (int k = 0; k < 4; k++) b.push_back(uint8_t((v >> (8 * k)) & 0xFF));
    }
    for (uint16_t v : in.x) for (int k = 0; k < 2; k++) b.push_back(uint8_t((v >> (8 * k)) & 0xFF));
    for (float f : in.logits) {
        const uint32_t u = bits_of(f);
        for (int k = 0; k < 4; k++) b.push_back(uint8_t((u >> (8 * k)) & 0xFF));
    }
    return write_all(path, b);
}

// --------------------------------------------------------------- pipeline --
struct Slot {
    Mat w1, w2;
    bool has[4] = {false, false, false, false};   // w1, w1s, w2, w2s
    unsigned rank = 0xFFFFFFFFu;
};
struct RankCtx {
    unsigned rank = 0;
    std::vector<unsigned> experts;
    std::vector<Mat> w1, w2;
};

bool is_expert_op(OpKind k) {
    return k == OP_EXPERT_W1 || k == OP_EXPERT_W1_SCALE || k == OP_EXPERT_W2 ||
           k == OP_EXPERT_W2_SCALE;
}

bool build_ranks(const Loader &L, std::vector<Slot> *slots, std::vector<float> *bias,
                 std::string *err) {
    slots->assign(kExperts, Slot{});
    bias->assign(kExperts, 0.f);
    for (uint32_t si = 0; si < L.spans.size(); si++) {
        const Span &s = L.spans[si];
        if (is_expert_op(s.op)) {
            if (s.expert >= kExperts) { *err = "span expert out of range"; return false; }
            Slot &sl = (*slots)[s.expert];
            sl.rank = s.rank;
            std::vector<uint8_t> buf(s.total_bytes);
            uint64_t got = 0;
            if (L.fetch(si, buf.data(), buf.size(), &got) != ST_OK || got != s.total_bytes) {
                *err = "fetch failed for " + std::string(L.tensor_name(s.tensor));
                return false;
            }
            Mat *m = (s.op == OP_EXPERT_W1 || s.op == OP_EXPERT_W1_SCALE) ? &sl.w1 : &sl.w2;
            const bool scale = (s.op == OP_EXPERT_W1_SCALE || s.op == OP_EXPERT_W2_SCALE);
            if (!scale) {
                m->rows = s.shape[0];
                m->cols = s.shape[1] * 2;          // unpacked width
                m->data = buf;
            } else {
                if (m->rows == 0) m->rows = s.shape[0];
                if (m->rows != s.shape[0]) { *err = "scale rows differ from weight rows"; return false; }
                m->scales = buf;
            }
            sl.has[s.op == OP_EXPERT_W1 ? 0 : s.op == OP_EXPERT_W1_SCALE ? 1
                     : s.op == OP_EXPERT_W2 ? 2 : 3] = true;
        } else if (s.op == OP_MOE_ROUTER_BIAS && s.rank == 0) {
            std::vector<uint8_t> buf(s.total_bytes);
            uint64_t got = 0;
            if (L.fetch(si, buf.data(), buf.size(), &got) != ST_OK || got != s.total_bytes) {
                *err = "fetch failed for router_biases";
                return false;
            }
            for (unsigned e = 0; e < kExperts && (e + 1) * 4 <= buf.size(); e++)
                std::memcpy(&(*bias)[e], &buf[e * 4], 4);
        }
    }
    for (unsigned e = 0; e < kExperts; e++) {
        const Slot &sl = (*slots)[e];
        for (int k = 0; k < 4; k++)
            if (!sl.has[k]) { *err = "expert " + std::to_string(e) + " is missing a tensor"; return false; }
        if (sl.rank == 0xFFFFFFFFu) { *err = "expert " + std::to_string(e) + " has no owner"; return false; }
        if (sl.w1.scales.size() * 16 != sl.w1.data.size()) { *err = "w1 scale/weight ratio"; return false; }
        if (sl.w2.scales.size() * 16 != sl.w2.data.size()) { *err = "w2 scale/weight ratio"; return false; }
    }
    return true;
}

std::vector<RankCtx> ranks_of(const std::vector<Slot> &slots, uint32_t ranks) {
    std::vector<RankCtx> out(ranks);
    for (uint32_t r = 0; r < ranks; r++) out[r].rank = r;
    for (unsigned e = 0; e < kExperts; e++) {
        RankCtx &c = out[slots[e].rank];
        c.experts.push_back(e);
        c.w1.push_back(slots[e].w1);
        c.w2.push_back(slots[e].w2);
    }
    return out;
}

// Official 128-row / 64-packed-column / 4-scale-block alignment padding.
Mat pad_mat(const Mat &m, bool bad_stride) {
    Mat p;
    p.rows = (m.rows + 127) / 128 * 128;
    const unsigned packed = m.cols / 2;
    const unsigned packed_p = (packed + 63) / 64 * 64;
    p.cols = packed_p * 2;
    p.scale_blocks_per_row = bad_stride ? m.cols / 32 : packed_p / 16;
    p.data.assign(size_t(p.rows) * packed_p, 0);
    p.scales.assign(size_t(p.rows) * (packed_p / 16), 0);
    for (unsigned r = 0; r < m.rows; r++) {
        std::memcpy(&p.data[size_t(r) * packed_p], &m.data[size_t(r) * packed], packed);
        std::memcpy(&p.scales[size_t(r) * (packed_p / 16)], &m.scales[size_t(r) * (m.cols / 32)],
                    m.cols / 32);
    }
    return p;
}

struct PathOut {
    std::vector<Route> routes;
    std::vector<std::vector<float>> y;        // [T][latent] fp32 accumulator
    std::vector<std::vector<uint16_t>> yb;    // [T][latent] bf16 store
};

PathOut run_path(const std::vector<RankCtx> &ranks, const std::vector<float> &bias,
                 const Inputs &in, const Cfg &c) {
    PathOut out;
    for (unsigned t = 0; t < kTokens; t++) {
        const Route r = route_official(&in.logits[t * kExperts], bias.data(), kExperts, kTopK,
                                       kRoutedScale, c);
        out.routes.push_back(r);
        std::vector<std::vector<float>> partial(ranks.size(), std::vector<float>(kLatent, 0.f));
        std::vector<float> flat(kLatent, 0.f);
        std::vector<unsigned> rorder(ranks.size());
        std::iota(rorder.begin(), rorder.end(), 0u);
        if (c.rank_desc) std::reverse(rorder.begin(), rorder.end());

        for (unsigned ri = 0; ri < ranks.size(); ri++) {
            const RankCtx &rc = ranks[rorder[ri]];
            std::vector<std::pair<unsigned, float>> mine;   // (expert, weight)
            for (unsigned i = 0; i < kTopK; i++)
                if (std::binary_search(rc.experts.begin(), rc.experts.end(), r.ids[i]))
                    mine.emplace_back(r.ids[i], r.w[i]);
            if (c.expert_route_order) {
                std::stable_sort(mine.begin(), mine.end(),
                                 [&](const std::pair<unsigned, float> &a,
                                     const std::pair<unsigned, float> &b) {
                                     unsigned ia = 0, ib = 0;
                                     for (unsigned i = 0; i < kTopK; i++) {
                                         if (r.ids[i] == a.first) ia = i;
                                         if (r.ids[i] == b.first) ib = i;
                                     }
                                     return ia < ib;
                                 });
            } else {
                std::sort(mine.begin(), mine.end());
            }
            std::vector<float> &acc = c.flat_accum ? flat : partial[rorder[ri]];
            for (const auto &sel : mine) {
                const size_t idx = size_t(std::find(rc.experts.begin(), rc.experts.end(),
                                                    sel.first) - rc.experts.begin());
                const Mat &w1 = rc.w1[idx], &w2 = rc.w2[idx];
                std::vector<uint16_t> xt(in.x.begin() + size_t(t) * kLatent,
                                         in.x.begin() + size_t(t + 1) * kLatent);
                std::vector<float> a, b;
                if (c.pad_official || c.pad_bad_stride) {
                    const Mat p1 = pad_mat(w1, c.pad_bad_stride), p2 = pad_mat(w2, c.pad_bad_stride);
                    xt.resize(p1.cols, 0);
                    const std::vector<float> af = project(xt, p1, p1.rows, p1.cols, c);
                    a.assign(af.begin(), af.begin() + kInter);
                    std::vector<uint16_t> mid(kInter);
                    for (unsigned i = 0; i < kInter; i++) mid[i] = clamped_relu2(a[i], kClamp, c);
                    mid.resize(p2.cols, 0);
                    const std::vector<float> bf = project(mid, p2, p2.rows, p2.cols, c);
                    b.assign(bf.begin(), bf.begin() + kLatent);
                } else {
                    a = project(xt, w1, kInter, kLatent, c);
                    std::vector<uint16_t> mid(kInter);
                    for (unsigned i = 0; i < kInter; i++) {
                        const uint16_t act = clamped_relu2(a[i], kClamp, c);
                        mid[i] = c.route_in_mid ? bf16(sel.second * expand(act)) : act;
                    }
                    b = project(mid, w2, kLatent, kInter, c);
                }
                if (c.route_in_mid) {
                    for (unsigned k = 0; k < kLatent; k++) acc[k] += expand(bf16(b[k]));
                } else {
                    for (unsigned k = 0; k < kLatent; k++) acc[k] += sel.second * expand(bf16(b[k]));
                }
            }
        }
        std::vector<float> y(kLatent, 0.f);
        if (c.flat_accum) y = flat;
        else if (c.tree_reduce && ranks.size() == 3) {
            // The other association a three-rank reduce could use.  The
            // declared contract is ((p0+p1)+p2), which is what v8
            // transport/src/reduce3.hpp::scalar_reduce computes.
            for (unsigned k = 0; k < kLatent; k++)
                y[k] = partial[0][k] + (partial[1][k] + partial[2][k]);
        } else
            for (unsigned ri = 0; ri < ranks.size(); ri++)
                for (unsigned k = 0; k < kLatent; k++) y[k] += partial[rorder[ri]][k];
        std::vector<uint16_t> yb(kLatent);
        for (unsigned k = 0; k < kLatent; k++) yb[k] = bf16(y[k]);
        out.y.push_back(y);
        out.yb.push_back(yb);
    }
    return out;
}

// ------------------------------------------------------------------ emit ----
template <class T>
bool first_diff(const std::vector<T> &a, const std::vector<T> &b, size_t *at) {
    if (a.size() != b.size()) { *at = 0; return true; }
    for (size_t i = 0; i < a.size(); i++)
        if (a[i] != b[i]) { *at = i; return true; }
    return false;
}

bool emit(const std::string &dir, const std::string &tag, const std::vector<Slot> &slots,
          const PathOut &out) {
    std::vector<uint8_t> dq;
    for (unsigned e = 0; e < kExperts; e++) {
        const Cfg base;
        for (const Mat *m : {&slots[e].w1, &slots[e].w2}) {
            const std::vector<uint16_t> v = dequant(*m, base);
            for (uint16_t b : v) for (int k = 0; k < 2; k++) dq.push_back(uint8_t((b >> (8 * k)) & 0xFF));
        }
    }
    if (!write_all(dir + "/" + tag + "_dequant.bin", dq)) return false;

    std::string rs;
    for (unsigned t = 0; t < kTokens; t++) {
        rs += "ids " + std::to_string(t);
        for (unsigned i = 0; i < kTopK; i++) rs += " " + std::to_string(out.routes[t].ids[i]);
        rs += "\nw " + std::to_string(t);
        char buf[16];
        for (unsigned i = 0; i < kTopK; i++) {
            std::snprintf(buf, sizeof buf, " %08x", bits_of(out.routes[t].w[i]));
            rs += buf;
        }
        rs += "\n";
    }
    std::vector<uint8_t> rb(rs.begin(), rs.end());
    if (!write_all(dir + "/" + tag + "_route.txt", rb)) return false;

    std::vector<uint8_t> ob;
    for (unsigned t = 0; t < kTokens; t++) {
        for (float f : out.y[t]) {
            const uint32_t u = bits_of(f);
            for (int k = 0; k < 4; k++) ob.push_back(uint8_t((u >> (8 * k)) & 0xFF));
        }
        for (uint16_t b : out.yb[t]) for (int k = 0; k < 2; k++) ob.push_back(uint8_t((b >> (8 * k)) & 0xFF));
    }
    return write_all(dir + "/" + tag + "_out.bin", ob);
}

void report(const char *name, bool differs, const char *expect) {
    std::printf("%-34s %-8s expected %s\n", name, differs ? "DIFFERS" : "same", expect);
}

// Any token whose fp32 accumulator or bf16 store changes.
bool path_differs(const PathOut &a, const PathOut &b, int *token) {
    for (unsigned t = 0; t < kTokens; t++)
        if (a.y[t] != b.y[t] || a.yb[t] != b.yb[t]) { *token = int(t); return true; }
    *token = -1;
    return false;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <scratch-dir> [--controls]\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    const bool controls = argc > 2 && std::strcmp(argv[2], "--controls") == 0;
    std::string err;

    // ---- fixture -----------------------------------------------------------
    {
        Loader L;
        if (L.load_spec_json(kSpec, std::strlen(kSpec)) != ST_OK ||
            L.build_expected() != ST_OK) {
            std::fprintf(stderr, "fixture spec: %s\n", L.err.c_str());
            return 1;
        }
        const std::vector<Ent> ents = ents_from_expected(L);
        if (!write_shard(dir + "/mini.safetensors", ents)) { std::fprintf(stderr, "shard write\n"); return 1; }
        std::vector<uint8_t> spec(kSpec, kSpec + std::strlen(kSpec));
        if (!write_all(dir + "/mini_params.json", spec)) { std::fprintf(stderr, "params write\n"); return 1; }
        // Disproof fixture: one extra published gate tensor on expert 0.
        std::vector<Ent> extra = ents;
        Ent g;
        g.name = "layers.0.experts.0.w3.weight";
        g.dtype = "U8";
        g.shape = {kInter, kLatent / 2};
        g.bytes.assign(size_t(kInter) * (kLatent / 2), 0);
        extra.push_back(g);
        if (!write_shard(dir + "/mini_gate.safetensors", extra)) { std::fprintf(stderr, "gate write\n"); return 1; }
    }
    const Inputs in = make_inputs();
    if (!write_inputs(dir + "/inputs.bin", in)) { std::fprintf(stderr, "inputs write\n"); return 1; }

    // ---- loader ------------------------------------------------------------
    Loader L;
    auto stage = [&](Status s, const char *what) {
        if (s != ST_OK) { std::fprintf(stderr, "%s: %s (%s)\n", what, L.err.c_str(), status_name(s)); return false; }
        return true;
    };
    if (!stage(L.load_spec_file(dir + "/mini_params.json"), "spec")) return 1;
    if (!stage(L.build_expected(), "expected")) return 1;
    if (!stage(L.add_shard(dir + "/mini.safetensors"), "add_shard")) return 1;
    if (!stage(L.parse_all(), "parse")) return 1;
    if (!stage(L.bind_all(), "bind")) return 1;
    if (!stage(L.verify_completeness(), "completeness")) return 1;
    if (!stage(L.shard_ranks(3), "shard")) return 1;
    if (!stage(L.verify_spans(), "verify_spans")) return 1;

    std::vector<Slot> slots;
    std::vector<float> bias;
    if (!build_ranks(L, &slots, &bias, &err)) { std::fprintf(stderr, "ranks: %s\n", err.c_str()); return 1; }
    const std::vector<RankCtx> ranks = ranks_of(slots, 3);

    std::printf("published tensors %llu  bytes %llu  spans %llu\n",
                (unsigned long long)L.census.published_tensors,
                (unsigned long long)L.census.published_bytes,
                (unsigned long long)L.census.spans);
    std::printf("expert ownership:\n");
    for (unsigned r = 0; r < 3; r++) {
        std::printf("  rank %u:", r);
        for (unsigned e : ranks[r].experts) std::printf(" %u", e);
        std::printf("\n");
    }

    const Cfg base;
    const PathOut out = run_path(ranks, bias, in, base);
    if (!emit(dir, "native", slots, out)) { std::fprintf(stderr, "emit\n"); return 1; }

    std::string meta;
    for (unsigned e = 0; e < kExperts; e++)
        meta += "own " + std::to_string(e) + " " + std::to_string(slots[e].rank) + "\n";
    for (unsigned t = 0; t < kTokens; t++) {
        meta += "route " + std::to_string(t);
        for (unsigned i = 0; i < kTopK; i++) meta += " " + std::to_string(out.routes[t].ids[i]);
        meta += "\n";
    }
    std::vector<uint8_t> mb(meta.begin(), meta.end());
    write_all(dir + "/native_meta.txt", mb);

    // ---- probes ------------------------------------------------------------
    {
        // Expert 7 carries E8M0 bytes 255 and 0: report what dequant makes of them.
        const Cfg base2;
        const std::vector<uint16_t> d7 = dequant(slots[7].w1, base2);
        unsigned ninf = 0, nnan = 0, nzero = 0;
        for (uint16_t v : d7) {
            const uint32_t u = uint32_t(v) << 16;
            if ((u & 0x7fffffffu) == 0x7f800000u) ninf++;
            else if ((u & 0x7fffffffu) > 0x7f800000u) nnan++;
            else if ((u & 0x7fffffffu) == 0) nzero++;
        }
        std::printf("probe expert 7 dequant: inf %u nan %u zero %u of %zu\n", ninf, nnan, nzero, d7.size());
        // NaN logit: the official kernel turns a NaN key into +inf.
        float lg[kExperts];
        for (unsigned e = 0; e < kExperts; e++) lg[e] = -5.f;
        lg[3] = NAN;
        const Route rn = route_official(lg, bias.data(), kExperts, kTopK, kRoutedScale, base2);
        std::printf("probe NaN key -> ids");
        for (unsigned i = 0; i < kTopK; i++) std::printf(" %u", rn.ids[i]);
        std::printf("\n");
    }

    if (!controls) { std::printf("native artifacts written to %s\n", dir.c_str()); return 0; }

    // ---- negative controls -------------------------------------------------
    std::printf("\n-- controls (each must DIFFERS unless marked) --\n");
    const std::vector<uint16_t> dq0 = dequant(slots[0].w1, base);
    const std::vector<uint16_t> dq7 = dequant(slots[7].w1, base);
    size_t at = 0;
    int tok = -1;
    { Cfg c = base; c.nibble_high_first = true;
      report("C1 high nibble first", first_diff(dq0, dequant(slots[0].w1, c), &at), "DIFFERS"); }
    { Cfg c = base; c.scale0_is_zero = true;
      report("C2 E8M0 0 read as zero", first_diff(dq0, dequant(slots[0].w1, c), &at), "DIFFERS"); }
    { Cfg c = base; c.scale255_nan = true;
      report("C3 E8M0 255 read as NaN (v8)", first_diff(dq7, dequant(slots[7].w1, c), &at), "DIFFERS"); }
    { Cfg c = base; c.dequant_no_bf16 = true;
      bool d = false; unsigned where = 0;
      for (unsigned e = 0; e + 1 < kExperts && !d; e++)   // experts 0..6 carry no NaN
          for (const Mat *m : {&slots[e].w1, &slots[e].w2})
              if (first_diff(dequant(*m, base), dequant(*m, c), &at)) { d = true; where = e; break; }
      std::printf("%-34s %-8s expert %u expected same (proved)\n",
                  "C4 no bf16 rounding, finite", d ? "DIFFERS" : "same", where);
      const bool dn = first_diff(dequant(slots[7].w1, base), dequant(slots[7].w1, c), &at);
      std::printf("%-34s %-8s expert 7 expected DIFFERS (NaN payload)\n",
                  "C4b no bf16 rounding, NaN", dn ? "DIFFERS" : "same"); }

    { Cfg c = base; c.v8_router = true;
      bool d = false;
      for (unsigned t = 0; t < kTokens; t++) d |= out.routes[t].ids != run_path(ranks, bias, in, c).routes[t].ids;
      report("C15 v8 router reused for ML5", d, "DIFFERS"); }
    { Cfg c = base; c.bias_score_space = true;
      bool d = false;
      for (unsigned t = 0; t < kTokens; t++) d |= out.routes[t].ids != run_path(ranks, bias, in, c).routes[t].ids;
      report("C16 bias applied in score space", d, "DIFFERS"); }
    { Cfg c = base; c.tie_desc = true;
      bool d = false;
      for (unsigned t = 0; t < kTokens; t++) d |= out.routes[t].ids != run_path(ranks, bias, in, c).routes[t].ids;
      report("C5 tie broken to higher id", d, "DIFFERS"); }
    { Cfg c = base; c.sig_fp32_expf = true; c.sig_sum_reverse = true;
      bool d = false;
      for (unsigned t = 0; t < kTokens; t++) {
          const PathOut o2 = run_path(ranks, bias, in, c);
          for (unsigned i = 0; i < kTopK; i++)
              d |= bits_of(o2.routes[t].w[i]) != bits_of(out.routes[t].w[i]);
      }
      report("C10 fp32 sigmoid + reversed sum", d, "DIFFERS"); }
    { Cfg c = base; c.act_triton = true;
      report("C6 triton activation rounding", path_differs(out, run_path(ranks, bias, in, c), &tok), "DIFFERS"); }
    { Cfg c = base; c.route_in_mid = true;
      report("C7 route weight before w2", path_differs(out, run_path(ranks, bias, in, c), &tok), "DIFFERS"); }
    { Cfg c = base; c.rank_desc = true;
      report("C8 ranks reduced descending", path_differs(out, run_path(ranks, bias, in, c), &tok), "DIFFERS"); }
    { Cfg c = base; c.dot_fma = true;
      report("C9 FMA in the block dot", path_differs(out, run_path(ranks, bias, in, c), &tok),
             "same (proved: products exact)"); }
    { Cfg c = base; c.expert_route_order = true;
      report("C11 experts in routing order", path_differs(out, run_path(ranks, bias, in, c), &tok),
             "same (proved: fp32 add commutes)"); }
    { Cfg c = base; c.flat_accum = true;
      report("C13 flat accumulator, no rank partials", path_differs(out, run_path(ranks, bias, in, c), &tok),
             "same (proved: blocks contiguous)"); }
    { Cfg c = base; c.tree_reduce = true;
      report("C14 tree reduce p0+(p1+p2)", path_differs(out, run_path(ranks, bias, in, c), &tok),
             "DIFFERS"); }
    { Cfg c = base; c.tanh_fp32 = true;
      report("C12 tanh in fp32", path_differs(out, run_path(ranks, bias, in, c), &tok),
             "same (absorbed by bf16)");
      unsigned differ = 0, survive = 0;
      for (int i = -64000; i <= 64000; i++) {
          const float a = float(i) * 1e-3f;
          const float v32 = kClamp * std::tanh(a / kClamp);
          const float v64 = float((double)kClamp * std::tanh((double)a / (double)kClamp));
          if (bits_of(v32) == bits_of(v64)) continue;
          differ++;
          if (bf16(v32) != bf16(v64)) survive++;
      }
      std::printf("P3 tanh fp32 vs fp64 over [-64,64]: %u differ in fp32, %u survive bf16\n",
                  differ, survive); }
    { Cfg c = base; c.pad_official = true;
      report("P1 official 128/64/4 padding", path_differs(out, run_path(ranks, bias, in, c), &tok), "same"); }
    { Cfg c = base; c.pad_bad_stride = true;
      report("P2 padded buffer, unpadded scale", path_differs(out, run_path(ranks, bias, in, c), &tok), "DIFFERS"); }

    // ---- loader-level disproofs -------------------------------------------
    std::printf("\n-- loader disproofs --\n");
    {
        Loader B;
        const char *bad =
            "{\"dim\":64,\"n_layers\":2,\"head_dim\":32,\"hidden_dim\":64,"
            "\"n_heads\":3,\"n_kv_heads\":1,\"vocab_size\":128,\"tied_embeddings\":false,"
            "\"hybrid_layer_pattern\":\"*E\","
            "\"dsa\":{\"n_heads\":3,\"head_dim\":32,\"sharing\":\"full,off\"},"
            "\"moe\":{\"num_experts\":8,\"num_experts_per_tok\":3,\"expert_hidden_dim\":64,"
            "\"expert_latent_dim\":48,\"num_shared_experts\":1},"
            "\"gdp\":{\"n_qk_heads\":1,\"n_v_heads\":1,\"qk_head_dim\":32,"
            "\"v_head_dim\":32,\"num_householder\":1,\"conv_kernel_size\":2},"
            "\"residual\":{\"wide_residual\":{\"num_residuals\":3}},"
            "\"mtp\":{\"n_layers\":0},"
            "\"vision_encoder\":{\"num_hidden_layers\":0,\"hidden_size\":64,"
            "\"intermediate_size\":64,\"num_attention_heads\":2,\"num_channels\":3,"
            "\"patch_size\":14,\"spatial_merge_size\":2}}";
        const Status s = B.load_spec_json(bad, std::strlen(bad));
        std::printf("L1 latent 48 (partial 32-block) -> %s\n", status_name(s));
    }
    {
        Loader G;
        G.load_spec_file(dir + "/mini_params.json");
        G.build_expected();
        G.add_shard(dir + "/mini_gate.safetensors");
        const Status s = G.parse_all();
        std::printf("L2 published experts.0.w3.weight -> %s\n", status_name(s));
    }
    return 0;
}
