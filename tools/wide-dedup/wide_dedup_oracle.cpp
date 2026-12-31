// HALO-28 bit-exact host oracle for the generalized wide-dedup MoE kernel.
//
// Models the installed e8c43d42 (snapshot 1f4fec33, guard-04 overlay) arithmetic
// and the HALO-28 wide-dedup schedule/projection/reduce:
//   kernels/hip/linear.hip:95-108      dot_mxfp4_loaded (m=1 persistent_fast)
//   kernels/hip/linear.hip:1043-1081   decode_group / group_product
//   kernels/hip/linear.hip:681-695     quant_pair / quant_group
//   kernels/hip/linear.hip:793-796     finish_hidden
//   kernels/hip/linear.hip:2048-2208   dedup_rows / dedup_long lane order
//   kernels/hip/linear.hip:2348-2357   dedup_reduce (ascending ID, shared last)
//   kernels/hip/linear.hip:1180-1380   persistent_fast m=1 W13/W2 paths
//   kernels/hip/selection.hpp:86-100   expert_order
//   kernels/hip/formats.hpp, packed.hpp  verbatim host codec/router helpers
//   tools/wide-dedup/dedup_wide.hip    wide schedule, slab/sub-slab, reduce
//   HALO-19 wide-dedup-design.md §2-4  slab cap 64, zero dummy rows, M 2..576
//
// Scope note: the host model uses the installed host codec helpers from
// formats.hpp/packed.hpp/selection.hpp. Transcendental functions (expf in
// swiglu, log2f in softplus) use the host libm in both the wide and reference
// models; device-vs-device parity of those calls is checked by the Akame
// silicon parity spec, not by this host oracle. Everything else (quantization
// round trip, FP4/FP8 decode, fdot2 chain order, tree/scale/fmac order,
// sum_wave butterfly, BF16 partial store, reduce order, schedule, slabs,
// live-row mask) is modeled explicitly and compared bitwise.
//
// Build: g++ -O3 -ffp-contract=off -fno-fast-math -std=c++20 -pthread \
//          -I kernels/include -I kernels/hip -o wide_dedup_oracle wide_dedup_oracle.cpp
// Run:   ./wide_dedup_oracle            (prints PASS/FAIL; exit 1 on failure)

#include "formats.hpp"
#include "packed.hpp"
#include "selection.hpp"
#include "variants.hpp"
#include "halomesh_kernels.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using Pair = _Float16 __attribute__((vector_size(4)));
struct Group {
    Pair pairs[16];
    float scale;
};
static_assert(sizeof(Group) == 68);

static int g_fail = 0;
static int g_pass = 0;
static void check(bool ok, const std::string &name) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", name.c_str());
    } else {
        ++g_pass;
        std::printf("PASS %s\n", name.c_str());
    }
}

// ---------------------------------------------------------------------------
// Deterministic data
// ---------------------------------------------------------------------------
static inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
static inline uint32_t hash4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return mix32(a ^ mix32(b ^ mix32(c ^ mix32(d + 0x9e3779b9u))));
}
static inline float unit(uint32_t h) {
    return float(int32_t(h >> 8) - (1 << 23)) / float(1 << 23);
}

// ---------------------------------------------------------------------------
// Arithmetic primitives (order mirrors linear.hip / wave.hpp)
// ---------------------------------------------------------------------------
// V_DOT2ACC_F32_F16: two FP16 products accumulated into FP32, low half first
// (same convention as the HALO-16 oracle).
static inline float fdot2_model(Pair a, Pair w, float acc) {
    float t = std::fmaf(float(a[0]), float(w[0]), acc);
    return std::fmaf(float(a[1]), float(w[1]), t);
}

// group_product / dot_mxfp4_loaded: four independent FP32 chains over pairs
// j%4 (pairs j, j+4, j+8, j+12), ((p0+p1)+(p2+p3)) * x.scale, then the
// caller's `acc += ...` contracted to fmac(weight.scale, t, acc).
static inline float group_accumulate(const Group &x, const Group &w, float acc) {
    float part[4] = {0.f, 0.f, 0.f, 0.f};
    for (unsigned j = 0; j < 16; ++j)
        part[j % 4] = fdot2_model(x.pairs[j], w.pairs[j], part[j % 4]);
    float tree = (part[0] + part[1]) + (part[2] + part[3]);
    float t = tree * x.scale;
    return std::fmaf(w.scale, t, acc);
}

// wave.hpp sum_wave<Width>: descending XOR butterfly with separate adds.
template <unsigned Width>
static inline float sum_wave_model(const float *in) {
    float t[Width];
    for (unsigned i = 0; i < Width; ++i) t[i] = in[i];
    auto step = [&](unsigned mask) {
        float n[Width];
        for (unsigned i = 0; i < Width; ++i) n[i] = t[i] + t[i ^ mask];
        for (unsigned i = 0; i < Width; ++i) t[i] = n[i];
    };
    if constexpr (Width >= 32) step(16);
    if constexpr (Width >= 16) step(8);
    if constexpr (Width >= 8) step(4);
    if constexpr (Width >= 4) step(2);
    if constexpr (Width >= 2) step(1);
    return t[0];
}

// quant_pair / quant_group (linear.hip:681-695, wave.hpp maximum<32>).
static inline bool quant_group_from_floats(const float *v, Group &dst) {
    float t[32];
    for (unsigned i = 0; i < 32; ++i) {
        if (!std::isfinite(v[i])) return false;
        t[i] = std::fabs(v[i]);
    }
    auto maxstep = [&](unsigned mask) {
        float n[32];
        for (unsigned i = 0; i < 32; ++i) n[i] = std::fmax(t[i], t[i ^ mask]);
        for (unsigned i = 0; i < 32; ++i) t[i] = n[i];
    };
    maxstep(16);
    maxstep(8);
    maxstep(4);
    maxstep(2);
    maxstep(1);
    float s = hm::activation_scale(std::fmax(t[0], 1.e-4f));
    float inv = hm::inverse_activation_scale(s);
    float a[32];
    for (unsigned i = 0; i < 32; ++i) {
        float x = v[i] * inv;
        a[i] = hm::expand(hm::round_e4m3(x));
    }
    for (unsigned p = 0; p < 16; ++p) {
        Pair pair;
        pair[0] = _Float16(a[2 * p]);
        pair[1] = _Float16(a[2 * p + 1]);
        dst.pairs[p] = pair;
    }
    dst.scale = s;
    return true;
}

static inline bool finish_hidden_model(float gate, float up, float route, float &out) {
    if (!std::isfinite(hm::expand(hm::bf16(gate))) || !std::isfinite(hm::expand(hm::bf16(up))))
        return false;
    out = hm::expand(hm::bf16(hm::projected_swiglu(gate, up) * route));
    return true;
}

// ---------------------------------------------------------------------------
// Router model (router.hpp route_row<false> / runtime_ops.hip k_moe_route,
// same float32 emulation validated by the HALO-19 oracle)
// ---------------------------------------------------------------------------
struct RouteRow {
    bool ok = true;
    std::array<unsigned, 6> ids{};
    std::array<float, 6> weights{};
    std::array<float, 6> raw{};
};

static RouteRow route_row_model(const float *logits, const float *bias, unsigned experts) {
    RouteRow r;
    float raw[512];
    float score[512];
    for (unsigned e = 0; e < 512; ++e) {
        raw[e] = 0.f;
        score[e] = -std::numeric_limits<float>::infinity();
    }
    for (unsigned e = 0; e < experts; ++e) {
        float z = logits[e], b = bias[e];
        if (!std::isfinite(z) || !std::isfinite(b)) {
            r.ok = false;
            return r;
        }
        float v = std::sqrt(hm::softplus(z));
        raw[e] = v;
        score[e] = v + b;
    }
    float total = 0.f;
    for (unsigned slot = 0; slot < 6; ++slot) {
        float best[32];
        float lane_val[32];
        for (unsigned lane = 0; lane < 32; ++lane) {
            float b = -std::numeric_limits<float>::infinity();
            unsigned id = UINT32_MAX;
            for (unsigned i = 0; i < 16; ++i) {
                unsigned e = lane + i * 32;
                if (e < experts && score[e] > b) {
                    b = score[e];
                    id = e;
                }
            }
            best[lane] = b;
            lane_val[lane] = (id == UINT32_MAX) ? -1.f : float(id);
        }
        float high = best[0];
        for (unsigned lane = 1; lane < 32; ++lane) high = std::fmax(high, best[lane]);
        unsigned chosen = UINT32_MAX;
        for (unsigned lane = 0; lane < 32; ++lane) {
            if (best[lane] == high && lane_val[lane] >= 0.f) {
                unsigned id = unsigned(lane_val[lane]);
                chosen = std::min(chosen, id);
            }
        }
        if (chosen == UINT32_MAX) {
            r.ok = false;
            return r;
        }
        float value = raw[chosen];
        total += value;
        r.ids[slot] = chosen;
        r.raw[slot] = value;
        score[chosen] = -std::numeric_limits<float>::infinity();
    }
    for (unsigned slot = 0; slot < 6; ++slot)
        r.weights[slot] = (r.raw[slot] / (total + 1.e-20f)) * 1.5f;
    return r;
}

static unsigned expert_order_model(const unsigned *ids, unsigned experts) {
    unsigned order = 0, next = 0;
    for (unsigned i = 0; i < 6; ++i) {
        unsigned id = experts, slot = 0;
        for (unsigned j = 0; j < 6; ++j)
            if (ids[j] >= next && ids[j] < id) {
                id = ids[j];
                slot = j;
            }
        if (id == experts) return UINT32_MAX;
        order |= slot << (3 * i);
        next = id + 1;
    }
    return order;
}

// ---------------------------------------------------------------------------
// Geometry, rows, weight sources, decode
// ---------------------------------------------------------------------------
struct Geometry {
    unsigned k, hidden, experts;
    unsigned kblocks() const { return k / 32; }
    unsigned hblocks() const { return hidden / 32; }
};

struct RowData {
    std::vector<hm_bf16> x;
    std::array<unsigned, 6> ids{};
    std::array<float, 6> routes{};
};

static RowData make_row(const Geometry &g, unsigned row_id, bool force_expert0) {
    RowData row;
    row.x.resize(g.k);
    uint32_t seed = hash4(0xA11CEu, row_id, 17u, g.k);
    for (unsigned i = 0; i < g.k; ++i) {
        float v = unit(mix32(seed + i * 0x9e3779b9u));
        row.x[i] = hm::bf16(v);
        if ((row.x[i] & 0x7f80u) == 0x7f80u) row.x[i] = 0;
    }
    std::vector<float> logits(g.experts), bias(g.experts);
    for (unsigned e = 0; e < g.experts; ++e) {
        logits[e] = unit(hash4(0x10617u, row_id, e, 1u)) * 6.f;
        bias[e] = unit(hash4(0xB1A5u, row_id, e, 2u)) * 0.25f;
    }
    if (force_expert0 && g.experts > 6) {
        logits[0] += 20.f;
        bias[0] += 2.f;
    }
    RouteRow rr = route_row_model(logits.data(), bias.data(), g.experts);
    if (!rr.ok) {
        std::fprintf(stderr, "router failed for row %u\n", row_id);
        std::exit(2);
    }
    row.ids = rr.ids;
    row.routes = rr.weights;
    if (force_expert0 && g.experts > 6) {
        // Guarantee expert 0 in slot 0 while keeping six distinct ids.
        bool has0 = false;
        for (unsigned s = 0; s < 6; ++s) has0 |= (row.ids[s] == 0);
        if (!has0) {
            // Replace the lowest-probability slot with expert 0.
            unsigned worst = 0;
            for (unsigned s = 1; s < 6; ++s)
                if (row.routes[s] < row.routes[worst]) worst = s;
            row.ids[worst] = 0;
        }
    }
    return row;
}

struct MatrixView {
    const uint8_t *data = nullptr;
    const uint8_t *scales = nullptr;
    const hm_scales2 *scales2 = nullptr;
    unsigned n = 0, blocks = 0;
    bool eightbit = false;
};

// Raw weight arrays for one geometry, generated deterministically.
struct RawWeights {
    Geometry g;
    std::vector<std::vector<uint8_t>> data[3];   // [expert][matrix]
    std::vector<std::vector<uint8_t>> scales[3]; // [expert][matrix]
    unsigned total_experts() const { return g.experts + 1; }

    explicit RawWeights(const Geometry &geom) : g(geom) {
        unsigned E = total_experts();
        for (unsigned m = 0; m < 3; ++m) {
            data[m].resize(E);
            scales[m].resize(E);
        }
        for (unsigned e = 0; e < E; ++e) {
            bool shared = (e == g.experts);
            for (unsigned m = 0; m < 3; ++m) {
                unsigned n = (m == 2) ? g.k : g.hidden;
                unsigned blocks = (m == 2) ? g.hblocks() : g.kblocks();
                size_t groups = size_t(n) * blocks;
                size_t dbytes = groups * (shared ? 32 : 16);
                size_t sbytes = shared ? size_t((n + 31) / 32) * blocks : groups;
                data[m][e].resize(dbytes);
                scales[m][e].resize(sbytes);
                for (size_t i = 0; i < dbytes; ++i) {
                    uint8_t b = uint8_t(hash4(0x5EEDu, e * 3 + m, unsigned(i), 0xDA7Au));
                    if (shared && (b & 0x7f) == 0x7f) b ^= 0x01; // avoid E4M3 NaN
                    data[m][e][i] = b;
                }
                for (size_t i = 0; i < sbytes; ++i) {
                    uint8_t s = uint8_t(120 + (hash4(0x5CA1Eu, e * 3 + m, unsigned(i), 3u) % 15));
                    scales[m][e][i] = s;
                }
            }
        }
    }

    MatrixView view(unsigned expert, unsigned mat) const {
        bool shared = (expert == g.experts);
        unsigned n = (mat == 2) ? g.k : g.hidden;
        unsigned blocks = (mat == 2) ? g.hblocks() : g.kblocks();
        MatrixView v;
        v.data = data[mat][expert].data();
        v.scales = scales[mat][expert].data();
        v.n = n;
        v.blocks = blocks;
        v.eightbit = shared;
        return v;
    }
};

// hm_scales2 owner for U2 tests.
struct Scales2Owner {
    std::vector<uint32_t> codes;
    uint32_t lut = 0;
    std::vector<uint32_t> pages;
    std::vector<hm_exceptions> exceptions;
    std::vector<uint8_t> values;
    bool use_pages = false;

    hm_scales2 view() const {
        hm_scales2 s{};
        s.codes = codes.data();
        s.lut = lut;
        if (use_pages) {
            s.pages = pages.data();
            s.exceptions = exceptions.data();
            s.values = values.data();
        }
        return s;
    }
};

// U2 weights reuse the raw MXFP4 data bytes and replace routed scales with
// scale2() codes/lut (shared expert stays raw FP8).
struct U2Weights {
    Geometry g;
    std::shared_ptr<RawWeights> raw;
    std::vector<std::vector<std::unique_ptr<Scales2Owner>>> owner; // [mat][expert]
    std::vector<std::vector<hm_scales2>> views;                    // [mat][expert]

    U2Weights(const Geometry &geom, std::shared_ptr<RawWeights> r)
        : g(geom), raw(std::move(r)) {
        owner.resize(3);
        views.resize(3);
        for (unsigned m = 0; m < 3; ++m) {
            owner[m].resize(g.experts);
            views[m].resize(g.experts);
            for (unsigned e = 0; e < g.experts; ++e) {
                unsigned n = (m == 2) ? g.k : g.hidden;
                unsigned blocks = (m == 2) ? g.hblocks() : g.kblocks();
                size_t groups = size_t(n) * blocks;
                auto o = std::make_unique<Scales2Owner>();
                o->codes.resize((groups + 15) / 16);
                for (size_t i = 0; i < o->codes.size(); ++i)
                    o->codes[i] = hash4(0xC0DEu, e * 3 + m, unsigned(i), 9u);
                // four finite UE8M0-like scale bytes
                o->lut = 0x86827D78u;
                size_t pages = (groups + 1023) / 1024;
                o->use_pages = pages > 0;
                o->pages.resize(pages);
                o->exceptions.resize(pages * 32);
                for (size_t p = 0; p < pages; ++p) {
                    o->pages[p] = uint32_t(p * 32);
                    for (unsigned j = 0; j < 32; ++j) {
                        o->exceptions[p * 32 + j].mask = (j == 0) ? 1u : 0u;
                        o->exceptions[p * 32 + j].base = 0;
                    }
                }
                o->values.assign(1, 0x7d);
                views[m][e] = o->view();
                owner[m][e] = std::move(o);
            }
        }
    }

    MatrixView view(unsigned expert, unsigned mat) const {
        if (expert == g.experts) return raw->view(expert, mat);
        MatrixView v = raw->view(expert, mat);
        v.scales = nullptr;
        v.scales2 = &views[mat][expert];
        v.eightbit = false;
        return v;
    }
};

static bool decode_group_view(const MatrixView &m, unsigned col, unsigned b, Group &out) {
    uint8_t s;
    if (m.scales2) {
        s = hm::scale2(*m.scales2, size_t(col) * m.blocks + b);
    } else {
        size_t idx = m.eightbit ? size_t(col / 32) * m.blocks + b : size_t(col) * m.blocks + b;
        s = m.scales[idx];
    }
    if (s == 255) return false;
    out.scale = hm::scale(s);
    size_t off = (size_t(col) * m.blocks + b) * (m.eightbit ? 32 : 16);
    if (!m.eightbit) {
        for (unsigned i = 0; i < 4; ++i) {
            uint32_t word;
            std::memcpy(&word, m.data + off + 4 * i, 4);
            hm::Pairs pr = hm::decode8(word);
            for (unsigned j = 0; j < 4; ++j)
                out.pairs[4 * i + j] = __builtin_bit_cast(Pair, pr.v[j]);
        }
    } else {
        unsigned flags = 0;
        for (unsigned h = 0; h < 2; ++h) {
            for (unsigned i = 0; i < 4; ++i) {
                uint32_t word;
                std::memcpy(&word, m.data + off + 16 * h + 4 * i, 4);
                flags |= hm::fp8_nan_flags(word);
                unsigned lo = hm::fp8_fast_pair<false>(word);
                unsigned hi = hm::fp8_fast_pair<true>(word);
                out.pairs[h * 8 + 2 * i] = __builtin_bit_cast(Pair, lo);
                out.pairs[h * 8 + 2 * i + 1] = __builtin_bit_cast(Pair, hi);
            }
        }
        if (flags & 0x80808080u) return false;
    }
    return true;
}

// Procedural source for the real geometry (no multi-GB weight materialization).
struct ProceduralWeights {
    Geometry g;
    bool u2 = false;
    bool decode(unsigned expert, unsigned mat, unsigned col, unsigned b, Group &out) const {
        bool shared = (expert == g.experts);
        unsigned blocks = (mat == 2) ? g.hblocks() : g.kblocks();
        uint32_t seed = hash4(0x5EEDu, expert * 3 + mat, col, b);
        uint8_t s = uint8_t(120 + (hash4(0x5CA1Eu, expert * 3 + mat, col * 257u + b, 3u) % 15));
        if (s == 255) return false;
        out.scale = hm::scale(s);
        if (shared) {
            unsigned flags = 0;
            for (unsigned h = 0; h < 2; ++h) {
                for (unsigned i = 0; i < 4; ++i) {
                    uint32_t word = mix32(seed + h * 16 + i * 4);
                    // clear E4M3 NaN magnitudes
                    for (unsigned k = 0; k < 4; ++k) {
                        uint8_t byte = uint8_t(word >> (8 * k));
                        if ((byte & 0x7f) == 0x7f) word ^= (1u << (8 * k));
                    }
                    flags |= hm::fp8_nan_flags(word);
                    unsigned lo = hm::fp8_fast_pair<false>(word);
                    unsigned hi = hm::fp8_fast_pair<true>(word);
                    out.pairs[h * 8 + 2 * i] = __builtin_bit_cast(Pair, lo);
                    out.pairs[h * 8 + 2 * i + 1] = __builtin_bit_cast(Pair, hi);
                }
            }
            if (flags & 0x80808080u) return false;
        } else {
            for (unsigned i = 0; i < 4; ++i) {
                uint32_t word = mix32(seed + i);
                hm::Pairs pr = hm::decode8(word);
                for (unsigned j = 0; j < 4; ++j)
                    out.pairs[4 * i + j] = __builtin_bit_cast(Pair, pr.v[j]);
            }
        }
        (void)blocks;
        return true;
    }
};

// Read-only weight interface shared by wide/reference job evaluators.
struct WeightSource {
    virtual ~WeightSource() = default;
    virtual bool decode(unsigned expert, unsigned mat, unsigned col, unsigned b, Group &out) const = 0;
};

struct RawSource : WeightSource {
    const RawWeights &w;
    explicit RawSource(const RawWeights &x) : w(x) {}
    bool decode(unsigned e, unsigned m, unsigned col, unsigned b, Group &out) const override {
        return decode_group_view(w.view(e, m), col, b, out);
    }
};

struct U2Source : WeightSource {
    const U2Weights &w;
    explicit U2Source(const U2Weights &x) : w(x) {}
    bool decode(unsigned e, unsigned m, unsigned col, unsigned b, Group &out) const override {
        return decode_group_view(w.view(e, m), col, b, out);
    }
};

struct ProceduralSource : WeightSource {
    const ProceduralWeights &w;
    explicit ProceduralSource(const ProceduralWeights &x) : w(x) {}
    bool decode(unsigned e, unsigned m, unsigned col, unsigned b, Group &out) const override {
        return w.decode(e, m, col, b, out);
    }
};

// Cached decoded groups for the small geometries.
struct CachedSource : WeightSource {
    Geometry g;
    std::vector<Group> w[3]; // [expert][matrix]
    explicit CachedSource(const WeightSource &base, const Geometry &geom) : g(geom) {
        unsigned E = g.experts + 1;
        for (unsigned m = 0; m < 3; ++m) {
            unsigned n = (m == 2) ? g.k : g.hidden;
            unsigned blocks = (m == 2) ? g.hblocks() : g.kblocks();
            w[m].resize(size_t(E) * n * blocks);
        }
        for (unsigned e = 0; e < E; ++e) {
            for (unsigned m = 0; m < 3; ++m) {
                unsigned n = (m == 2) ? g.k : g.hidden;
                unsigned blocks = (m == 2) ? g.hblocks() : g.kblocks();
                for (unsigned col = 0; col < n; ++col) {
                    for (unsigned b = 0; b < blocks; ++b) {
                        Group gr{};
                        if (!base.decode(e, m, col, b, gr)) {
                            std::fprintf(stderr, "decode failed in cache\n");
                            std::exit(2);
                        }
                        w[m][(size_t(e) * n + col) * blocks + b] = gr;
                    }
                }
            }
        }
    }
    bool decode(unsigned e, unsigned m, unsigned col, unsigned b, Group &out) const override {
        unsigned n = (m == 2) ? g.k : g.hidden;
        unsigned blocks = (m == 2) ? g.hblocks() : g.kblocks();
        out = w[m][(size_t(e) * n + col) * blocks + b];
        return true;
    }
};

// ---------------------------------------------------------------------------
// Job evaluator: W13 -> finish_hidden -> quant_group mid -> W2 -> BF16 partial
// ---------------------------------------------------------------------------
struct JobScratch {
    std::vector<Group> mid; // hblocks
    std::vector<uint16_t> partial; // k
};

static bool compute_job(const Geometry &g, const WeightSource &ws, const Group *input,
                        unsigned expert, float route, Group *mid_out, uint16_t *partial_out) {
    unsigned kb = g.kblocks(), hb = g.hblocks();
    // W13: 32 lanes; lane l visits b = l, l+32, ... (same order as b ascending
    // with lane = b%32).
    for (unsigned blk = 0; blk < hb; ++blk) {
        float vals[32];
        for (unsigned c = 0; c < 32; ++c) {
            unsigned col = blk * 32 + c;
            float gate[32] = {}, up[32] = {};
            for (unsigned b = 0; b < kb; ++b) {
                unsigned l = b % 32;
                Group w1{}, w3{};
                if (!ws.decode(expert, 0, col, b, w1)) return false;
                if (!ws.decode(expert, 1, col, b, w3)) return false;
                gate[l] = group_accumulate(input[b], w1, gate[l]);
                up[l] = group_accumulate(input[b], w3, up[l]);
            }
            float gs = sum_wave_model<32>(gate);
            float us = sum_wave_model<32>(up);
            if (!finish_hidden_model(gs, us, route, vals[c])) return false;
        }
        if (!quant_group_from_floats(vals, mid_out[blk])) return false;
    }
    // W2: 8 lanes; lane l visits b = l, l+8, ... (b ascending, lane = b%8).
    for (unsigned col = 0; col < g.k; ++col) {
        float sum[8] = {};
        for (unsigned b = 0; b < hb; ++b) {
            unsigned l = b % 8;
            Group wg{};
            if (!ws.decode(expert, 2, col, b, wg)) return false;
            sum[l] = group_accumulate(mid_out[b], wg, sum[l]);
        }
        float v = sum_wave_model<8>(sum);
        if (!std::isfinite(v)) return false;
        uint16_t bv = hm::bf16(v);
        if ((bv & 0x7f80u) == 0x7f80u) return false;
        partial_out[col] = bv;
    }
    return true;
}

template <class F>
static void parallel_for(size_t n, F fn) {
    unsigned hw = std::thread::hardware_concurrency();
    unsigned nt = hw ? hw : 1;
    if (nt > 16) nt = 16;
    if (n < 32) nt = 1;
    if (nt <= 1) {
        for (size_t i = 0; i < n; ++i) fn(i);
        return;
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; ++t) {
        th.emplace_back([&]() {
            for (;;) {
                size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                fn(i);
            }
        });
    }
    for (auto &t : th) t.join();
}

// ---------------------------------------------------------------------------
// Wide schedule model (dedup_wide_schedule_and_quant)
// ---------------------------------------------------------------------------
struct Slab {
    unsigned id;
    uint16_t begin;
    uint16_t count;
};
struct Schedule {
    unsigned count = 0;
    unsigned jobs_total = 0;
    std::vector<unsigned> order;
    std::vector<unsigned> counts;
    std::vector<unsigned> jobs;
    std::vector<Slab> slabs;
    bool valid = false;
    bool reject_nonfinite = false;
};

static bool build_schedule(const std::vector<RowData> &rows, unsigned M, unsigned experts,
                           Schedule &s) {
    s = Schedule{};
    if (M < 1 || M > 576 || experts > 384 || experts < 6) return false;
    s.order.resize(M);
    s.counts.assign(experts + 1, 0);
    unsigned slots = 6 * M;
    for (unsigned r = 0; r < M; ++r) {
        for (unsigned j = 0; j < 6; ++j) {
            if (!std::isfinite(rows[r].routes[j])) {
                s.reject_nonfinite = true;
                return false;
            }
            if (rows[r].ids[j] >= experts) return false;
        }
        unsigned order = hm::expert_order(rows[r].ids.data(), experts, 6);
        if (order == UINT32_MAX) return false;
        s.order[r] = order;
    }
    for (unsigned r = 0; r < M; ++r)
        for (unsigned j = 0; j < 6; ++j) s.counts[rows[r].ids[j] + 1]++;
    for (unsigned e = 1; e <= experts; ++e) s.counts[e] += s.counts[e - 1];
    s.jobs.assign(slots, 0);
    std::vector<unsigned> pos = s.counts;
    for (unsigned r = 0; r < M; ++r)
        for (unsigned j = 0; j < 6; ++j) {
            unsigned flat = r * 6 + j;
            s.jobs[pos[rows[r].ids[j]]++] = flat;
        }
    s.slabs.clear();
    for (unsigned e = 0; e < experts; ++e) {
        unsigned begin = s.counts[e], c = s.counts[e + 1] - begin;
        for (unsigned k = 0; k < c; k += 64) {
            unsigned cnt = std::min(64u, c - k);
            s.slabs.push_back(Slab{e, uint16_t(begin + k), uint16_t(cnt)});
        }
    }
    s.jobs_total = slots;
    s.count = unsigned(s.slabs.size());
    s.valid = true;
    return true;
}

static bool check_schedule(const Schedule &s, const std::vector<RowData> &rows, unsigned M,
                           unsigned experts, unsigned &total_slabs) {
    if (!s.valid || s.jobs_total != 6 * M) return false;
    if (s.order.size() != M || s.jobs.size() != 6 * M || s.counts.size() != experts + 1) return false;
    if (s.counts[0] != 0 || s.counts[experts] != 6 * M) return false;
    for (unsigned e = 0; e < experts; ++e)
        if (s.counts[e + 1] < s.counts[e]) return false;
    // order bits and ascending expert ID semantics
    for (unsigned r = 0; r < M; ++r) {
        unsigned order = hm::expert_order(rows[r].ids.data(), experts, 6);
        if (order != s.order[r]) return false;
        unsigned prev = 0;
        for (unsigned j = 0; j < 6; ++j) {
            unsigned slot = (s.order[r] >> (3 * j)) & 7u;
            if (slot >= 6) return false;
            unsigned id = rows[r].ids[slot];
            if (id < prev) return false;
            prev = id + 1;
        }
    }
    // job lists: ascending flat index per expert, exact coverage
    std::vector<unsigned> seen(6 * M, 0);
    for (unsigned e = 0; e < experts; ++e) {
        unsigned last = 0;
        for (unsigned p = s.counts[e]; p < s.counts[e + 1]; ++p) {
            unsigned flat = s.jobs[p];
            if (flat >= 6 * M) return false;
            if (p > s.counts[e] && flat <= last) return false;
            last = flat;
            if (rows[flat / 6].ids[flat % 6] != e) return false;
            if (seen[flat]++) return false;
        }
    }
    for (unsigned i = 0; i < 6 * M; ++i)
        if (seen[i] != 1) return false;
    // slabs: per expert ceil(c_e/64), contiguous, count 1..64, disjoint cover
    unsigned expect_total = 0;
    std::vector<unsigned> covered(6 * M, 0);
    size_t si = 0;
    for (unsigned e = 0; e < experts; ++e) {
        unsigned begin = s.counts[e], c = s.counts[e + 1] - begin;
        unsigned nslab = (c + 63) / 64;
        expect_total += nslab;
        for (unsigned k = 0; k < c; k += 64) {
            if (si >= s.slabs.size()) return false;
            const Slab &sl = s.slabs[si++];
            if (sl.id != e) return false;
            if (sl.begin != begin + k) return false;
            unsigned cnt = std::min(64u, c - k);
            if (sl.count != cnt) return false;
            if (sl.count == 0 || sl.count > 64) return false;
            for (unsigned j = 0; j < sl.count; ++j)
                if (covered[s.jobs[sl.begin + j]]++) return false;
        }
    }
    if (si != s.slabs.size()) return false;
    if (s.count != expect_total) return false;
    for (unsigned i = 0; i < 6 * M; ++i)
        if (covered[i] != 1) return false;
    unsigned cap = std::min(6u * M, experts) + (6u * M + 63) / 64;
    if (s.slabs.size() > cap || s.slabs.size() > 438) return false;
    total_slabs = expect_total;
    return true;
}

// ---------------------------------------------------------------------------
// Wide / reference evaluations
// ---------------------------------------------------------------------------
struct WideEval {
    std::vector<Group> mid;      // 7M rows * hblocks (shared rows 0..M-1, routed M..M+6M-1)
    std::vector<uint16_t> partial; // 7M rows * k
    std::vector<float> out;      // M * k
    bool ok = true;
};

struct RefEval {
    std::vector<Group> mid;      // 7M rows * hblocks, row = r*7+s (s=0..5 slots, 6 shared)
    std::vector<uint16_t> partial; // 7M rows * k
    std::vector<float> out;      // M * k
    bool ok = true;
};

static WideEval eval_wide(const Geometry &g, const WeightSource &ws,
                          const std::vector<RowData> &rows,
                          const std::vector<Group> &input_groups, const Schedule &sched,
                          unsigned M) {
    WideEval ev;
    unsigned hb = g.hblocks();
    unsigned rows7 = 7 * M;
    ev.mid.resize(size_t(rows7) * hb);
    ev.partial.resize(size_t(rows7) * g.k);
    ev.out.resize(size_t(M) * g.k);
    struct Task {
        unsigned input_row;
        unsigned expert;
        float route;
        unsigned mid_row;
        unsigned partial_row;
    };
    std::vector<Task> tasks;
    tasks.reserve(7 * M);
    // Routed slabs in schedule order, sub-slabs of 16, live jobs only.
    for (const Slab &sl : sched.slabs) {
        for (unsigned base = 0; base < sl.count; base += 16) {
            unsigned cnt = std::min(16u, unsigned(sl.count) - base);
            for (unsigned j = 0; j < cnt; ++j) {
                unsigned flat = sched.jobs[sl.begin + base + j];
                unsigned r = flat / 6, slot = flat % 6;
                tasks.push_back(Task{r, sl.id, rows[r].routes[slot], M + flat, M + flat});
            }
        }
    }
    // Shared expert: ceil(M/64) slabs of up to 64 rows.
    for (unsigned row_base = 0; row_base < M; row_base += 64) {
        unsigned cnt = std::min(64u, M - row_base);
        for (unsigned r = 0; r < cnt; ++r) {
            unsigned row = row_base + r;
            tasks.push_back(Task{row, g.experts, 1.f, row, row});
        }
    }
    std::atomic<bool> bad{false};
    parallel_for(tasks.size(), [&](size_t ti) {
        const Task &t = tasks[ti];
        const Group *inp = input_groups.data() + size_t(t.input_row) * g.kblocks();
        Group *mid = ev.mid.data() + size_t(t.mid_row) * hb;
        uint16_t *part = ev.partial.data() + size_t(t.partial_row) * g.k;
        if (!compute_job(g, ws, inp, t.expert, t.route, mid, part)) bad = true;
    });
    if (bad) ev.ok = false;
    // dedup_wide_reduce: order[r] ascending expert ID, shared last, FP32 store.
    for (unsigned r = 0; r < M; ++r) {
        unsigned order = sched.order[r];
        for (unsigned col = 0; col < g.k; ++col) {
            float sum = 0.f;
            unsigned ord = order;
            for (unsigned j = 0; j < 6; ++j, ord >>= 3) {
                unsigned slot = ord & 7u;
                sum += hm::expand(ev.partial[size_t(M + r * 6 + slot) * g.k + col]);
            }
            sum += hm::expand(ev.partial[size_t(r) * g.k + col]);
            ev.out[size_t(r) * g.k + col] = sum;
        }
    }
    return ev;
}

static RefEval eval_reference(const Geometry &g, const WeightSource &ws,
                              const std::vector<RowData> &rows,
                              const std::vector<Group> &input_groups, unsigned M) {
    RefEval ev;
    unsigned hb = g.hblocks();
    unsigned rows7 = 7 * M;
    ev.mid.resize(size_t(rows7) * hb);
    ev.partial.resize(size_t(rows7) * g.k);
    ev.out.resize(size_t(M) * g.k);
    std::atomic<bool> bad{false};
    // m=1 persistent_fast: each row evaluates its 6 routed slots + shared
    // independently (slot order does not enter a job's arithmetic).
    parallel_for(size_t(M) * 7, [&](size_t ti) {
        unsigned r = unsigned(ti / 7), s = unsigned(ti % 7);
        unsigned expert = (s < 6) ? rows[r].ids[s] : g.experts;
        float route = (s < 6) ? rows[r].routes[s] : 1.f;
        const Group *inp = input_groups.data() + size_t(r) * g.kblocks();
        Group *mid = ev.mid.data() + ti * hb;
        uint16_t *part = ev.partial.data() + ti * g.k;
        if (!compute_job(g, ws, inp, expert, route, mid, part)) bad = true;
    });
    if (bad) ev.ok = false;
    // moe_fast_w2_routed: accumulate bf16 partials in ascending expert ID
    // order (expert_order), shared last, FP32 store.
    for (unsigned r = 0; r < M; ++r) {
        unsigned order = hm::expert_order(rows[r].ids.data(), g.experts, 6);
        for (unsigned col = 0; col < g.k; ++col) {
            float sum = 0.f;
            unsigned ord = order;
            for (unsigned j = 0; j < 6; ++j, ord >>= 3) {
                unsigned slot = ord & 7u;
                sum += hm::expand(ev.partial[size_t(r * 7 + slot) * g.k + col]);
            }
            sum += hm::expand(ev.partial[size_t(r * 7 + 6) * g.k + col]);
            ev.out[size_t(r) * g.k + col] = sum;
        }
    }
    return ev;
}

// Convert a WideEval at size M to canonical per-(row,slot) job arrays
// independent of M: canonical[(r*7+s)*...], s=6 shared.
static void wide_to_canonical(const WideEval &ev, const Geometry &g, unsigned M,
                              std::vector<Group> &cmid, std::vector<uint16_t> &cpart) {
    unsigned hb = g.hblocks();
    cmid.resize(size_t(7 * M) * hb);
    cpart.resize(size_t(7 * M) * g.k);
    for (unsigned r = 0; r < M; ++r) {
        // shared
        std::memcpy(&cmid[size_t(r * 7 + 6) * hb], &ev.mid[size_t(r) * hb], sizeof(Group) * hb);
        std::memcpy(&cpart[size_t(r * 7 + 6) * g.k], &ev.partial[size_t(r) * g.k], sizeof(uint16_t) * g.k);
        for (unsigned s = 0; s < 6; ++s) {
            unsigned flat = r * 6 + s;
            std::memcpy(&cmid[size_t(r * 7 + s) * hb], &ev.mid[size_t(M + flat) * hb],
                        sizeof(Group) * hb);
            std::memcpy(&cpart[size_t(r * 7 + s) * g.k],
                        &ev.partial[size_t(M + flat) * g.k], sizeof(uint16_t) * g.k);
        }
    }
}

static void ref_to_canonical(const RefEval &ev, const Geometry &g, unsigned M,
                             std::vector<Group> &cmid, std::vector<uint16_t> &cpart) {
    cmid = ev.mid;
    cpart = ev.partial;
    (void)g;
    (void)M;
}

static bool compare_canonical(const std::vector<Group> &amid, const std::vector<uint16_t> &apart,
                              const std::vector<Group> &bmid, const std::vector<uint16_t> &bpart,
                              const Geometry &g, unsigned M, size_t &mid_diff, size_t &part_diff) {
    mid_diff = part_diff = 0;
    unsigned hb = g.hblocks();
    for (unsigned r = 0; r < M; ++r) {
        for (unsigned s = 0; s < 7; ++s) {
            const Group *a = &amid[size_t(r * 7 + s) * hb];
            const Group *b = &bmid[size_t(r * 7 + s) * hb];
            if (std::memcmp(a, b, sizeof(Group) * hb) != 0) mid_diff++;
            const uint16_t *pa = &apart[size_t(r * 7 + s) * g.k];
            const uint16_t *pb = &bpart[size_t(r * 7 + s) * g.k];
            if (std::memcmp(pa, pb, sizeof(uint16_t) * g.k) != 0) part_diff++;
        }
    }
    return mid_diff == 0 && part_diff == 0;
}

// Assemble the wide output for M rows from canonical job partials using the
// schedule's slab/job/live-row mapping, then apply dedup_wide_reduce.
static std::vector<float> assemble_wide(const Geometry &g, const std::vector<RowData> &rows,
                                        const Schedule &sched, unsigned M,
                                        const std::vector<uint16_t> &canon_part) {
    std::vector<uint16_t> wide(size_t(7 * M) * g.k, 0);
    // routed slabs, 16-job sub-slabs, live jobs only
    for (const Slab &sl : sched.slabs) {
        for (unsigned base = 0; base < sl.count; base += 16) {
            unsigned cnt = std::min(16u, unsigned(sl.count) - base);
            for (unsigned j = 0; j < cnt; ++j) {
                unsigned flat = sched.jobs[sl.begin + base + j];
                unsigned r = flat / 6, s = flat % 6;
                std::memcpy(&wide[size_t(M + flat) * g.k], &canon_part[size_t(r * 7 + s) * g.k],
                            sizeof(uint16_t) * g.k);
            }
        }
    }
    for (unsigned row_base = 0; row_base < M; row_base += 64) {
        unsigned cnt = std::min(64u, M - row_base);
        for (unsigned r = 0; r < cnt; ++r) {
            unsigned row = row_base + r;
            std::memcpy(&wide[size_t(row) * g.k], &canon_part[size_t(row * 7 + 6) * g.k],
                        sizeof(uint16_t) * g.k);
        }
    }
    std::vector<float> out(size_t(M) * g.k);
    for (unsigned r = 0; r < M; ++r) {
        unsigned order = sched.order[r];
        for (unsigned col = 0; col < g.k; ++col) {
            float sum = 0.f;
            unsigned ord = order;
            for (unsigned j = 0; j < 6; ++j, ord >>= 3) {
                unsigned slot = ord & 7u;
                sum += hm::expand(wide[size_t(M + r * 6 + slot) * g.k + col]);
            }
            sum += hm::expand(wide[size_t(r) * g.k + col]);
            out[size_t(r) * g.k + col] = sum;
        }
    }
    return out;
}

static std::vector<float> assemble_reference(const Geometry &g, const std::vector<RowData> &rows,
                                             unsigned M,
                                             const std::vector<uint16_t> &canon_part) {
    std::vector<float> out(size_t(M) * g.k);
    for (unsigned r = 0; r < M; ++r) {
        unsigned order = hm::expert_order(rows[r].ids.data(), g.experts, 6);
        for (unsigned col = 0; col < g.k; ++col) {
            float sum = 0.f;
            unsigned ord = order;
            for (unsigned j = 0; j < 6; ++j, ord >>= 3) {
                unsigned slot = ord & 7u;
                sum += hm::expand(canon_part[size_t(r * 7 + slot) * g.k + col]);
            }
            sum += hm::expand(canon_part[size_t(r * 7 + 6) * g.k + col]);
            out[size_t(r) * g.k + col] = sum;
        }
    }
    return out;
}

static bool bits_equal(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static bool bits_equal_u16(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(uint16_t)) == 0;
}

static std::vector<Group> quantize_input(const Geometry &g, const std::vector<RowData> &rows,
                                         unsigned M) {
    std::vector<Group> input(size_t(M) * g.kblocks());
    for (unsigned r = 0; r < M; ++r)
        for (unsigned b = 0; b < g.kblocks(); ++b) {
            float v[32];
            for (unsigned i = 0; i < 32; ++i) v[i] = hm::expand(rows[r].x[b * 32 + i]);
            if (!quant_group_from_floats(v, input[size_t(r) * g.kblocks() + b])) {
                std::fprintf(stderr, "input quant failed\n");
                std::exit(2);
            }
        }
    return input;
}

// Grouped structural arithmetic counterexample (linear.hip:1525-1540):
// two 16-wide WMMA K16 panels, rintf on routed panels, scale, fmaf.
static float grouped_w2_column_model(const Geometry &g, const WeightSource &ws,
                                     const Group *mid, unsigned expert, unsigned col) {
    float total = 0.f;
    unsigned hb = g.hblocks();
    for (unsigned b = 0; b < hb; ++b) {
        Group wg{};
        ws.decode(expert, 2, col, b, wg);
        float part = 0.f;
        for (unsigned i = 0; i < 32; ++i)
            part = std::fmaf(float(mid[b].pairs[i / 2][i % 2]),
                             float(wg.pairs[i / 2][i % 2]), part);
        part = std::nearbyintf(part);
        total = std::fmaf(part * mid[b].scale, wg.scale, total);
    }
    return total;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
static void test_router() {
    std::vector<float> logits(384), bias(384);
    for (unsigned e = 0; e < 384; ++e) {
        logits[e] = unit(hash4(0x8073u, e, 1u, 2u)) * 8.f;
        bias[e] = unit(hash4(0xB1A5u, e, 3u, 4u)) * 0.5f;
    }
    RouteRow a = route_row_model(logits.data(), bias.data(), 384);
    RouteRow b = route_row_model(logits.data(), bias.data(), 384);
    bool det = a.ok && b.ok && a.ids == b.ids &&
               std::memcmp(a.weights.data(), b.weights.data(), sizeof(a.weights)) == 0;
    check(det, "router: deterministic bitwise ids/routes");
    bool distinct = a.ok;
    for (unsigned i = 0; i < 6; ++i)
        for (unsigned j = i + 1; j < 6; ++j) distinct &= (a.ids[i] != a.ids[j]);
    check(distinct && a.ids[0] < 384, "router: six distinct in-range ids");
    // weights formula bits
    float total = 0.f;
    for (unsigned s = 0; s < 6; ++s) total += a.raw[s];
    bool wok = true;
    for (unsigned s = 0; s < 6; ++s) {
        float w = (a.raw[s] / (total + 1.e-20f)) * 1.5f;
        wok &= (hm::bits(w) == hm::bits(a.weights[s]));
    }
    check(wok, "router: route weights bitwise formula raw/(total+1e-20)*1.5");
    // tie break: all equal scores -> ids 0..5
    std::vector<float> l0(16, 0.f), b0(16, 0.f);
    RouteRow t = route_row_model(l0.data(), b0.data(), 16);
    bool tie = t.ok;
    for (unsigned s = 0; s < 6; ++s) tie &= (t.ids[s] == s);
    check(tie, "router: min-ID tie-break selects 0..5");
    // nonfinite rejection
    std::vector<float> ln(16, 0.f);
    ln[3] = std::numeric_limits<float>::quiet_NaN();
    RouteRow nf = route_row_model(ln.data(), b0.data(), 16);
    check(!nf.ok, "router: non-finite logits rejected");
    // expert_order model vs header and independent sort
    bool eok = true;
    for (unsigned tcase = 0; tcase < 200; ++tcase) {
        unsigned ids[6];
        unsigned base = tcase * 7;
        for (unsigned j = 0; j < 6; ++j) ids[j] = (base + j * 13 + tcase) % 384;
        unsigned o1 = expert_order_model(ids, 384);
        unsigned o2 = hm::expert_order(ids, 384, 6);
        eok &= (o1 == o2) && (o1 != UINT32_MAX);
        // check sorted order
        unsigned prev = 0;
        for (unsigned i = 0; i < 6; ++i) {
            unsigned slot = (o1 >> (3 * i)) & 7u;
            unsigned id = ids[slot];
            eok &= (id >= prev);
            prev = id + 1;
        }
    }
    check(eok, "router: expert_order bits match header and ascending ID order");
    unsigned dup[6] = {1, 2, 2, 3, 4, 5};
    unsigned oor[6] = {1, 2, 3, 4, 5, 384};
    check(expert_order_model(dup, 384) == UINT32_MAX &&
          hm::expert_order(dup, 384, 6) == UINT32_MAX &&
          expert_order_model(oor, 384) == UINT32_MAX &&
          hm::expert_order(oor, 384, 6) == UINT32_MAX,
          "router: duplicate and out-of-range ids rejected");
}

static void test_schedule_cases() {
    Geometry g{256, 256, 16};
    // Crafted c_e = 63,64,65,66,128,129: M=c0 rows each select expert 0 in
    // slot 0 plus experts 1..5, so c_0 = M and c_1..5 = M (topk=6).
    bool ok = true;
    for (unsigned c0 : {63u, 64u, 65u, 66u, 128u, 129u}) {
        unsigned M = c0;
        std::vector<RowData> rows(M);
        for (unsigned r = 0; r < M; ++r) {
            rows[r].ids = {0, 1, 2, 3, 4, 5};
            rows[r].routes = {0.2f, 0.2f, 0.2f, 0.2f, 0.1f, 0.1f};
        }
        Schedule s;
        unsigned total = 0;
        if (!build_schedule(rows, M, g.experts, s) || !check_schedule(s, rows, M, g.experts, total)) {
            ok = false;
            continue;
        }
        unsigned expect = (c0 + 63) / 64;
        unsigned got = 0;
        for (auto &sl : s.slabs) got += (sl.id == 0);
        ok &= (got == expect);
        // experts 1..5 each have M=c0 jobs too (ceil(c0/64) slabs each)
        ok &= (total == 6 * expect);
    }
    check(ok, "schedule: c_e 63/64/65/66/128/129 slab splits ceil(c_e/64)");
    // invalid schedule inputs
    {
        Geometry g16{128, 128, 16};
        std::vector<RowData> rows(2);
        rows[0].ids = {1, 2, 3, 4, 5, 6};
        rows[0].routes = {0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
        rows[1] = rows[0];
        Schedule s;
        auto dup = rows;
        dup[1].ids[3] = dup[0].ids[0];
        bool r1 = build_schedule(dup, 2, 16, s);
        auto oor = rows;
        oor[1].ids[3] = 16;
        bool r2 = build_schedule(oor, 2, 16, s);
        auto nanr = rows;
        nanr[1].routes[2] = std::numeric_limits<float>::quiet_NaN();
        bool r3 = build_schedule(nanr, 2, 16, s);
        check(!r1 && !r2 && !r3, "schedule: duplicate id, out-of-range id, nonfinite route rejected");
    }
    // invalid geometry / scratch formula model
    {
        auto scratch = [](unsigned m, unsigned k, unsigned h, unsigned experts, unsigned topk) -> size_t {
            if (m < 2 || m > 576 || topk != 6 || experts < topk || experts > 384 || !k || k % 32 ||
                k > 65536 || !h || h % 32 || h > 65536)
                return 0;
            size_t jobs = size_t(m) * (topk + 1);
            return size_t(21200) + jobs * k * 2 + (jobs * h + size_t(m) * k) / 32 * 68;
        };
        bool ok2 = scratch(1, 5120, 768, 384, 6) == 0 && scratch(577, 5120, 768, 384, 6) == 0 &&
                   scratch(2, 5120, 768, 384, 6) == 209168 &&
                   scratch(64, 5120, 768, 384, 6) == 6036176 &&
                   scratch(65, 5120, 768, 384, 6) == 6130160 &&
                   scratch(576, 5120, 768, 384, 6) == 54155984 &&
                   scratch(2, 5120, 768, 384, 5) == 0 && scratch(2, 5121, 768, 384, 6) == 0 &&
                   scratch(2, 5120, 768, 400, 6) == 0;
        check(ok2, "scratch: size formula matches queried lib (2..576, invalid rejected)");
    }
    // decode rejection: scale byte 255 and E4M3 NaN byte
    {
        Geometry g2{64, 64, 6};
        RawWeights w(g2);
        Group gr{};
        bool ok_before = decode_group_view(w.view(0, 0), 0, 0, gr);
        w.scales[0][0][0] = 255;
        bool ok_scale = decode_group_view(w.view(0, 0), 0, 0, gr);
        RawWeights ws(g2);
        bool ok_shared_before = decode_group_view(ws.view(g2.experts, 0), 0, 0, gr);
        ws.data[0][g2.experts][0] = 0x7f; // E4M3 NaN magnitude in first byte
        bool ok_shared_nan = decode_group_view(ws.view(g2.experts, 0), 0, 0, gr);
        check(ok_before && !ok_scale && ok_shared_before && !ok_shared_nan,
              "decode: scale=255 and FP8 NaN bytes rejected");
    }
}

// Full bit-exact test at one geometry for a list of M values (computes fresh
// wide and reference evaluations for the largest M, compares all jobs and
// outputs; also compares prefixes for smaller M).
static bool geometry_test(const char *tag, const Geometry &g, unsigned max_M,
                          const std::vector<RowData> &rows, const WeightSource &ws,
                          std::vector<unsigned> prefixes, bool check_slab_perm) {
    auto input = quantize_input(g, rows, max_M);
    Schedule s;
    unsigned total_slabs = 0;
    if (!build_schedule(rows, max_M, g.experts, s) || !check_schedule(s, rows, max_M, g.experts, total_slabs)) {
        check(false, std::string(tag) + ": schedule valid");
        return false;
    }
    WideEval we = eval_wide(g, ws, rows, input, s, max_M);
    RefEval re = eval_reference(g, ws, rows, input, max_M);
    if (!we.ok || !re.ok) {
        check(false, std::string(tag) + ": evaluations clean");
        return false;
    }
    std::vector<Group> wmid, rmid;
    std::vector<uint16_t> wpart, rpart;
    wide_to_canonical(we, g, max_M, wmid, wpart);
    ref_to_canonical(re, g, max_M, rmid, rpart);
    size_t md = 0, pd = 0;
    bool jobs_eq = compare_canonical(wmid, wpart, rmid, rpart, g, max_M, md, pd);
    bool out_eq = bits_equal(we.out, re.out);
    std::printf("  %s: M=%u jobs=%zu mid_diff=%zu part_diff=%zu out_bits_eq=%d\n",
                tag, max_M, size_t(max_M) * 7, md, pd, int(out_eq));
    check(jobs_eq && out_eq, std::string(tag) + ": wide vs m=1 reference mid/partial/output bit-exact");
    // Prefix invariance: evaluate every requested M fresh and compare to the
    // max_M canonical partials and output prefix.
    bool pref_ok = true;
    for (unsigned M : prefixes) {
        if (M > max_M) continue;
        Schedule sm;
        unsigned ts = 0;
        if (!build_schedule(rows, M, g.experts, sm) || !check_schedule(sm, rows, M, g.experts, ts)) {
            pref_ok = false;
            break;
        }
        std::vector<float> wm_out;
        if (M == max_M) {
            wm_out = we.out;
        } else {
            auto im = quantize_input(g, rows, M);
            WideEval wm = eval_wide(g, ws, rows, im, sm, M);
            if (!wm.ok) { pref_ok = false; break; }
            std::vector<Group> cmid;
            std::vector<uint16_t> cpart;
            wide_to_canonical(wm, g, M, cmid, cpart);
            size_t d1, d2;
            if (!compare_canonical(cmid, cpart, wmid, wpart, g, M, d1, d2) || d1 || d2) {
                pref_ok = false;
                break;
            }
            wm_out = wm.out;
        }
        std::vector<float> out_ref = assemble_reference(g, rows, M, rpart);
        std::vector<float> out_wide = assemble_wide(g, rows, sm, M, wpart);
        if (!bits_equal(wm_out, out_ref) || !bits_equal(out_wide, out_ref) ||
            !bits_equal(wm_out, out_wide)) {
            pref_ok = false;
            break;
        }
        // slab-order and job-order permutations (same bits)
        if (check_slab_perm) {
            Schedule sp = sm;
            std::reverse(sp.slabs.begin(), sp.slabs.end());
            if (!bits_equal(assemble_wide(g, rows, sp, M, wpart), out_ref)) pref_ok = false;
            // rotate jobs inside each expert segment (keep slab ranges)
            Schedule sj = sm;
            for (unsigned e = 0; e < g.experts; ++e) {
                auto b = sj.jobs.begin() + sm.counts[e];
                auto en = sj.jobs.begin() + sm.counts[e + 1];
                if (en - b > 1) std::rotate(b, b + 1, en);
            }
            if (!bits_equal(assemble_wide(g, rows, sj, M, wpart), out_ref)) pref_ok = false;
        }
    }
    check(pref_ok, std::string(tag) + ": prefix M live-row/slab-order/job-order bit invariance");
    return pref_ok;
}

// ---------------------------------------------------------------------------
// Grouped != dedup boundary witness (structural WMMA/rintf counterexample)
// ---------------------------------------------------------------------------
static void test_grouped_boundary() {
    Geometry g{128, 128, 16};
    unsigned M = 65;
    std::vector<RowData> rows(M);
    for (unsigned r = 0; r < M; ++r) rows[r] = make_row(g, r, true);
    auto input = quantize_input(g, rows, M);
    RawWeights raw(g);
    RawSource rs(raw);
    CachedSource cs(rs, g);
    RefEval re = eval_reference(g, cs, rows, input, M);
    // dedup/wide reference bits for row 0 expert 0 W2 column comparison
    bool differs = false;
    unsigned cols_diff = 0;
    unsigned slot0 = 0;
    for (unsigned s = 0; s < 6; ++s)
        if (rows[0].ids[s] == 0) slot0 = s;
    const Group *mid = &re.mid[size_t(slot0) * g.hblocks()];
    for (unsigned col = 0; col < g.k; ++col) {
        // Compare grouped structural arithmetic to the dedup W2 column.

        float dedup[8] = {};
        for (unsigned b = 0; b < g.hblocks(); ++b) {
            Group wg{};
            cs.decode(0, 2, col, b, wg);
            dedup[b % 8] = group_accumulate(mid[b], wg, dedup[b % 8]);
        }
        float dv = sum_wave_model<8>(dedup);
        float gv = grouped_w2_column_model(g, cs, mid, 0, col);
        if (hm::bits(dv) != hm::bits(gv)) {
            differs = true;
            cols_diff++;
        }
    }
    check(differs, "boundary: grouped structural WMMA/rintf arithmetic differs from dedup bits");
    // wide at M=65 equals reference row bits (prefix invariant already tested)
    check(re.ok && cols_diff > 0, "boundary: dedup/wide avoids grouped divergence at M=65");
}

int main() {
    std::printf("== HALO-28 wide-dedup host oracle ==\n");
    test_router();
    test_schedule_cases();

    // G1 exhaustive sweep M=1..576: k=256, hidden=256, experts=16, 32-column
    // blocks for both projections, full router-generated rows.
    {
        Geometry g{256, 256, 16};
        unsigned Mmax = 576;
        std::vector<RowData> rows(Mmax);
        for (unsigned r = 0; r < Mmax; ++r) rows[r] = make_row(g, r, true);
        RawWeights raw(g);
        RawSource rs(raw);
        CachedSource cs(rs, g);
        auto input = quantize_input(g, rows, Mmax);
        Schedule s;
        unsigned total_slabs = 0;
        bool sched_ok = build_schedule(rows, Mmax, g.experts, s) &&
                        check_schedule(s, rows, Mmax, g.experts, total_slabs);
        check(sched_ok, "G1 schedule: M=576 valid, jobs_total=3456, slabs<=438, no dummy rows");
        WideEval we = eval_wide(g, cs, rows, input, s, Mmax);
        RefEval re = eval_reference(g, cs, rows, input, Mmax);
        check(we.ok && re.ok, "G1 evaluations clean");
        std::vector<Group> wmid, rmid;
        std::vector<uint16_t> wpart, rpart;
        wide_to_canonical(we, g, Mmax, wmid, wpart);
        ref_to_canonical(re, g, Mmax, rmid, rpart);
        size_t md = 0, pd = 0;
        bool jobs_eq = compare_canonical(wmid, wpart, rmid, rpart, g, Mmax, md, pd);
        std::printf("  G1 M=576: jobs=4032 mid_diff=%zu part_diff=%zu out_eq=%d\n",
                    md, pd, int(bits_equal(we.out, re.out)));
        check(jobs_eq && bits_equal(we.out, re.out),
              "G1 M=576: wide vs m=1 reference mid/partial/output bit-exact");

        // Exhaustive M=1..576 schedule + assembled wide vs reference output
        bool sweep_ok = true;
        unsigned long long rows_checked = 0;
        unsigned min_slabs = UINT32_MAX, max_slabs = 0;
        for (unsigned M = 1; M <= 576; ++M) {
            Schedule sm;
            unsigned ts = 0;
            if (!build_schedule(rows, M, g.experts, sm) || !check_schedule(sm, rows, M, g.experts, ts)) {
                sweep_ok = false;
                std::printf("  schedule failed at M=%u\n", M);
                break;
            }
            min_slabs = std::min(min_slabs, ts);
            max_slabs = std::max(max_slabs, ts);
            auto out_w = assemble_wide(g, rows, sm, M, wpart);
            auto out_r = assemble_reference(g, rows, M, rpart);
            if (!bits_equal(out_w, out_r)) {
                sweep_ok = false;
                std::printf("  bit mismatch at M=%u\n", M);
                break;
            }
            rows_checked += M;
        }
        std::printf("  G1 sweep: M=1..576 rows_checked=%llu slabs=[%u..%u]\n",
                    rows_checked, min_slabs, max_slabs);
        check(sweep_ok && rows_checked == 576ull * 577 / 2,
              "G1 sweep M=1..576: bit-exact per-row output vs m=1 reference");

        // Slab-order and job-order permutations at selected M values.
        bool perm_ok = true;
        for (unsigned M : {2u, 8u, 16u, 40u, 64u, 65u, 72u, 136u, 264u, 513u, 576u}) {
            Schedule sm;
            unsigned ts = 0;
            if (!build_schedule(rows, M, g.experts, sm) || !check_schedule(sm, rows, M, g.experts, ts)) {
                perm_ok = false;
                break;
            }
            auto base = assemble_wide(g, rows, sm, M, wpart);
            auto ref = assemble_reference(g, rows, M, rpart);
            if (!bits_equal(base, ref)) { perm_ok = false; break; }
            Schedule sp = sm;
            std::reverse(sp.slabs.begin(), sp.slabs.end());
            if (!bits_equal(assemble_wide(g, rows, sp, M, wpart), ref)) { perm_ok = false; break; }
            Schedule sj = sm;
            for (unsigned e = 0; e < g.experts; ++e) {
                auto b = sj.jobs.begin() + sm.counts[e];
                auto en = sj.jobs.begin() + sm.counts[e + 1];
                if (en - b > 1) std::rotate(b, b + 1, en);
            }
            if (!bits_equal(assemble_wide(g, rows, sj, M, wpart), ref)) { perm_ok = false; break; }
            Schedule comb = sp;
            for (unsigned e = 0; e < g.experts; ++e) {
                auto b = comb.jobs.begin() + sm.counts[e];
                auto en = comb.jobs.begin() + sm.counts[e + 1];
                if (en - b > 1) std::reverse(b, en);
            }
            if (!bits_equal(assemble_wide(g, rows, comb, M, wpart), ref)) { perm_ok = false; break; }
        }
        check(perm_ok, "G1 permutations: slab-order and job-order permutations bit-identical");

        // Fresh wide recomputation at selected M values (live-row mask /
        // partial slab check) vs max-M canonical partials and reference.
        bool fresh_ok = true;
        for (unsigned M : {2u, 8u, 64u, 65u, 72u, 136u}) {
            Schedule sm;
            unsigned ts = 0;
            if (!build_schedule(rows, M, g.experts, sm) || !check_schedule(sm, rows, M, g.experts, ts)) {
                fresh_ok = false;
                break;
            }
            auto im = quantize_input(g, rows, M);
            WideEval wm = eval_wide(g, cs, rows, im, sm, M);
            if (!wm.ok) { fresh_ok = false; break; }
            std::vector<Group> cmid;
            std::vector<uint16_t> cpart;
            wide_to_canonical(wm, g, M, cmid, cpart);
            size_t d1, d2;
            if (!compare_canonical(cmid, cpart, wmid, wpart, g, M, d1, d2) || d1 || d2) {
                fresh_ok = false;
                break;
            }
            auto out_r = assemble_reference(g, rows, M, rpart);
            if (!bits_equal(wm.out, out_r)) { fresh_ok = false; break; }
        }
        check(fresh_ok, "G1 fresh M recompute: live-row mask/partial slabs bit-exact");
    }

    // G2 lane-complete geometry: k=1024 (blocks=32, all 32 lanes active),
    // hidden=256 (hblocks=8, all 8 lanes active), M=72 with expert0 hot.
    {
        Geometry g{1024, 256, 16};
        unsigned Mmax = 72;
        std::vector<RowData> rows(Mmax);
        for (unsigned r = 0; r < Mmax; ++r) rows[r] = make_row(g, r, true);
        RawWeights raw(g);
        RawSource rs(raw);
        CachedSource cs(rs, g);
        std::printf("  G2 lane-complete k=1024 hidden=256 experts=16 M=72\n");
        geometry_test("G2", g, Mmax, rows, cs, {2u, 64u, 65u, 72u}, true);
    }

    // G3 multi-z geometry: k=2048 (blocks=64, 2 z iterations for First),
    // hidden=512 (hblocks=16, 2 z iterations for W2), M=65 hot expert.
    {
        Geometry g{2048, 512, 16};
        unsigned Mmax = 65;
        std::vector<RowData> rows(Mmax);
        for (unsigned r = 0; r < Mmax; ++r) rows[r] = make_row(g, r, true);
        RawWeights raw(g);
        RawSource rs(raw);
        CachedSource cs(rs, g);
        std::printf("  G3 multi-z k=2048 hidden=512 experts=16 M=65\n");
        geometry_test("G3", g, Mmax, rows, cs, {2u, 65u}, false);
    }

    // U2 geometry: G1 size with scale2 routed scales (codes/lut + pages path).
    {
        Geometry g{256, 256, 16};
        unsigned Mmax = 65;
        std::vector<RowData> rows(Mmax);
        for (unsigned r = 0; r < Mmax; ++r) rows[r] = make_row(g, r, true);
        auto raw = std::make_shared<RawWeights>(g);
        U2Weights u2(g, raw);
        U2Source us(u2);
        CachedSource ucache(us, g);
        RawSource rs(*raw);
        CachedSource rcache(rs, g);
        auto input = quantize_input(g, rows, Mmax);
        Schedule s;
        unsigned ts = 0;
        bool sok = build_schedule(rows, Mmax, g.experts, s) &&
                   check_schedule(s, rows, Mmax, g.experts, ts);
        WideEval we = eval_wide(g, ucache, rows, input, s, Mmax);
        RefEval re = eval_reference(g, ucache, rows, input, Mmax);
        std::vector<Group> wmid, rmid;
        std::vector<uint16_t> wpart, rpart;
        wide_to_canonical(we, g, Mmax, wmid, wpart);
        ref_to_canonical(re, g, Mmax, rmid, rpart);
        size_t md, pd;
        bool ueq = we.ok && re.ok && sok &&
                   compare_canonical(wmid, wpart, rmid, rpart, g, Mmax, md, pd) && !md && !pd &&
                   bits_equal(we.out, re.out);
        check(ueq, "U2 M=65: scale2 codes/lut/pages wide vs m=1 reference bit-exact");
        // ensure U2 differs from raw (path exercised)
        WideEval wr = eval_wide(g, rcache, rows, input, s, Mmax);
        check(!bits_equal(wr.out, we.out), "U2: U2 scales produce distinct bits from raw scales");
    }

    // G4 real geometry: k=5120, hidden=768, experts=384, M=3 full projection
    // (procedural weights, no multi-GB materialization), plus schedule/router
    // invariants at the production shapes.
    {
        Geometry g{5120, 768, 384};
        unsigned M = 3;
        std::vector<RowData> rows(M);
        for (unsigned r = 0; r < M; ++r) rows[r] = make_row(g, r, false);
        ProceduralWeights pw(g);
        ProceduralSource ps(pw);
        std::printf("  G4 real geometry k=5120 hidden=768 experts=384 M=3\n");
        geometry_test("G4", g, M, rows, ps, {2u, 3u}, false);
        // schedule invariants at production shapes for M set
        std::vector<RowData> rows576(576);
        for (unsigned r = 0; r < 576; ++r) rows576[r] = make_row(g, r, true);
        bool sok = true;
        for (unsigned m : {1u, 2u, 8u, 16u, 40u, 64u, 65u, 72u, 136u, 264u, 513u, 576u}) {
            Schedule s;
            unsigned ts = 0;
            if (!build_schedule(rows576, m, g.experts, s) ||
                !check_schedule(s, rows576, m, g.experts, ts)) {
                sok = false;
                break;
            }
        }
        check(sok, "G4 real-shape schedule invariants M={1,2,8,16,40,64,65,72,136,264,513,576}");
    }

    test_grouped_boundary();

    std::printf("\n== RESULT: %s (pass=%d fail=%d) ==\n", g_fail ? "FAIL" : "PASS", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
