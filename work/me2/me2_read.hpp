#pragma once
// E2 operator: layer-0 wide-residual read + RMSNorm.
//
// Host fixture only.  Consumes E1's [T,R,D] bf16 residual streams and the two
// replicated glue vectors the loader binds for layers.0, and produces the
// [T,D] bf16 tensor that MistralGDPAttention receives as `normed`.
//
// Declared contract, from the supplied published excerpts:
//   P3 official-wide_residual.txt WideResidualReadout.read
//      factors = sigmoid(read_logit.float()) cast to the residual dtype,
//      then a matmul against the streams.
//   P4 read_normed casts the mix to norm.weight.dtype and applies RMSNorm.
//   P5 official-model.txt: the first block read has no write.
//   P7 both published paths round the mix to bf16 before the norm: the torch
//      matmul returns bf16, the fused kernel does mix.to(w.dtype).
// Everything marked "declared" below is a choice this lane makes and reports;
// the published excerpts do not pin it.
#include "hm_ml5_loader.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace me2 {

inline uint32_t bits_of(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float real_of(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float expand(uint16_t b) { return real_of(uint32_t(b) << 16); }
inline bool nan_bits(uint32_t u) { return (u & 0x7fffffffu) > 0x7f800000u; }

// Declared bf16 rounding: round-to-nearest-even, NaN canonicalised to 0x7fc0
// (the v8 kernels/hip/formats.hpp convention, as E11 uses).  Upstream's NaN
// payload behaviour under .to(bfloat16) is not pinned by any supplied excerpt.
inline uint16_t bf16_rne(float f) {
    const uint32_t u = bits_of(f);
    if (nan_bits(u)) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Test-only mutant rounding: ties away from zero instead of to even.
inline uint16_t bf16_ties_away(float f) {
    const uint32_t u = bits_of(f);
    if (nan_bits(u)) return 0x7fc0;
    return uint16_t((u + 0x8000u) >> 16);
}

// Declared sigmoid: fp64 libm exp, rounded once to fp32 (E11's declared form).
inline float sigmoid_decl(float x) { return float(1.0 / (1.0 + std::exp(-(double)x))); }

struct Cfg {
    // ---- declared contract ------------------------------------------------
    int norm_mode = 0;   // 0 one rounding of (x*r)*w; 1 round x*r to bf16 first
    int rsqrt_mode = 0;  // 0 fp64 sqrt+divide rounded once; 1 fp32 sqrt+divide
    int read_mode = 0;   // 0 plain fp32 adds; 1 std::fma
    float eps = 1e-5f;   // params.json norm_eps; E09's Spec does not carry it
    // ---- test-only mutants, never in the engine ---------------------------
    bool mix_ties_away = false;  // wrong rounding at the mix -> bf16 point
    bool mix_keep_fp32 = false;  // skip the mix -> bf16 rounding entirely
    bool stream_order = false;   // factor s multiplies stream R-1-s
    bool sum_reverse = false;    // accumulate the streams in reverse order
    bool scale_all = false;      // factor = 2*sigmoid on every stream
    bool scale_first = false;    // factor = 2*sigmoid on stream 0 only
    bool zero_read = false;      // read logits treated as zero
    bool zero_norm = false;      // norm weight treated as zero
    bool wrong_connection = false;  // use the ffn connection's read logits
};

struct Glue {
    std::vector<float> read_logit;   // [R]
    std::vector<float> norm_weight;  // [D]
    std::string read_name, norm_name;
};

// Fetch one replicated 1-D bf16 glue vector by exact tensor name.  The
// wide-residual glue op kinds are shared by the attention connection and the
// ffn connection, so the op kind alone does not identify the tensor (E11 N23).
// Every rank holds a copy; the copies must agree or the fixture is refused.
inline bool fetch_named(const hml5::Loader &l, std::string_view name, uint32_t want,
                        std::vector<float> *dst, std::string *err) {
    using namespace hml5;
    const int id = l.find_tensor(name);
    if (id < 0) { *err = "no tensor named " + std::string(name); return false; }
    bool have = false;
    std::vector<uint16_t> first;
    for (uint32_t si = 0; si < l.spans.size(); ++si) {
        const Span &s = l.spans[si];
        if (s.tensor != uint32_t(id)) continue;
        if (s.dtype != DT_BF16 || s.ndim != 1 || s.lshape[0] != want || s.start[0] != 0 ||
            s.total_bytes != uint64_t(want) * 2 || !(s.flags & SP_REPLICATED))
            { *err = "geometry/ownership mismatch for " + std::string(name); return false; }
        std::vector<uint16_t> words(want);
        uint64_t got = 0;
        if (l.fetch(si, reinterpret_cast<uint8_t *>(words.data()), s.total_bytes, &got) !=
                ST_OK || got != s.total_bytes)
            { *err = "fetch failed for " + std::string(name); return false; }
        if (!have) { first = words; have = true; }
        else if (words != first) { *err = "ranks disagree on " + std::string(name); return false; }
    }
    if (!have) { *err = "no span for " + std::string(name); return false; }
    dst->resize(want);
    for (uint32_t i = 0; i < want; ++i) (*dst)[i] = expand(first[i]);
    return true;
}

inline bool fetch_glue(const hml5::Loader &l, const Cfg &c, Glue *g, std::string *err) {
    const std::string connection =
        c.wrong_connection ? "layers.1.ffn_connection." : "layers.0.attention_connection.";
    g->read_name = connection + "reader.read_logit";
    g->norm_name = "layers.0.attention_norm.weight";
    return fetch_named(l, g->read_name, l.spec.n_residuals, &g->read_logit, err) &&
           fetch_named(l, g->norm_name, l.spec.dim, &g->norm_weight, err);
}

// Declared RMSNorm.  vLLM's layernorm.py is not in the supplied excerpts, so
// the op order is a declared choice, not a proven one.
inline uint16_t norm_one(float x, float r, float w, const Cfg &c) {
    if (c.norm_mode == 0) return bf16_rne(float(x * r) * w);
    return bf16_rne(expand(bf16_rne(float(x * r))) * w);
}

// streams is [T][R][D] little-endian bf16 words, row-major.
inline void read_norm(const std::vector<uint16_t> &streams, size_t tokens, size_t residuals,
                      size_t dim, const Glue &g, const Cfg &c, std::vector<uint16_t> *out) {
    if (streams.size() != tokens * residuals * dim) throw std::length_error("stream geometry");
    if (g.read_logit.size() != residuals || g.norm_weight.size() != dim)
        throw std::length_error("glue geometry");
    out->assign(tokens * dim, 0);

    std::vector<float> factor(residuals);
    for (size_t s = 0; s < residuals; ++s) {
        float f = c.zero_read ? sigmoid_decl(0.f) : sigmoid_decl(g.read_logit[s]);
        if (c.scale_all || (c.scale_first && s == 0)) f = 2.f * f;
        factor[s] = expand(bf16_rne(f));  // P3: factors.to(residuals.dtype)
    }

    std::vector<float> mix(dim);
    for (size_t t = 0; t < tokens; ++t) {
        for (size_t j = 0; j < dim; ++j) {
            float acc = 0.f;
            for (size_t k = 0; k < residuals; ++k) {
                const size_t s = c.sum_reverse ? residuals - 1 - k : k;
                const size_t src = c.stream_order ? residuals - 1 - s : s;
                const float x = expand(streams[(t * residuals + src) * dim + j]);
                acc = c.read_mode == 1 ? std::fma(factor[s], x, acc)
                                       : acc + factor[s] * x;
            }
            // P7: the mix is rounded to the weight dtype before the norm.
            mix[j] = c.mix_keep_fp32 ? acc
                                     : expand(c.mix_ties_away ? bf16_ties_away(acc)
                                                              : bf16_rne(acc));
        }
        float v = 0.f;
        for (size_t j = 0; j < dim; ++j) v += mix[j] * mix[j];
        v /= float(dim);
        const float r = c.rsqrt_mode == 0
                            ? float(1.0 / std::sqrt(double(v) + double(c.eps)))
                            : 1.f / std::sqrt(v + c.eps);
        for (size_t j = 0; j < dim; ++j)
            (*out)[t * dim + j] =
                norm_one(mix[j], r, c.zero_norm ? 0.f : g.norm_weight[j], c);
    }
}

}  // namespace me2
