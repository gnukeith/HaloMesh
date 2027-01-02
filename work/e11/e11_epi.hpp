// E11 epilogue operator: wide read + norm -> shared w1 -> clamped_relu2 ->
// shared w2 -> cross-rank reduce -> routed norm -> up_proj -> cross-rank
// gather -> combine -> gated 3-stream write.  Driven only by E09 spans.
#ifndef HM_E11_EPI_HPP
#define HM_E11_EPI_HPP

#include "e11_core.hpp"

namespace e11 {

// One fetched rank-local tensor.  buf is a dense row-major block of lshape,
// which is what Loader::fetch returns for both row splits and strided column
// splits.
struct Local {
    OpKind op = OP_NONE;
    unsigned rank = 0;
    DType dt = DT_UNSUPPORTED;
    uint32_t shape[4] = {0, 0, 0, 0};
    uint32_t lshape[4] = {0, 0, 0, 0};
    uint32_t start[4] = {0, 0, 0, 0};
    std::vector<uint8_t> buf;
    std::string name;
};

inline bool fetch_locals(const Loader &L, std::vector<Local> *out, std::string *err) {
    out->clear();
    for (uint32_t si = 0; si < L.spans.size(); si++) {
        const Span &s = L.spans[si];
        switch (s.op) {
            case OP_FFN_NORM: case OP_MOE_LATENT_NORM:
            case OP_RESID_READ_LOGIT: case OP_RESID_WRITE_LOGIT: case OP_RESID_RETENTION_LOGIT:
            case OP_SHARED_W1: case OP_SHARED_W2: case OP_MOE_LATENT_UP:
                break;
            default:
                continue;
        }
        Local l;
        l.op = s.op;
        l.rank = s.rank;
        l.dt = s.dtype;
        l.name = std::string(L.tensor_name(s.tensor));
        for (int k = 0; k < 4; k++) {
            l.shape[k] = s.shape[k];
            l.lshape[k] = s.lshape[k];
            l.start[k] = s.start[k];
        }
        l.buf.resize(s.total_bytes);
        uint64_t got = 0;
        if (L.fetch(si, l.buf.data(), l.buf.size(), &got) != ST_OK || got != s.total_bytes) {
            *err = "fetch failed for " + l.name;
            return false;
        }
        out->push_back(std::move(l));
    }
    return true;
}

inline const Local *pick(const std::vector<Local> &v, OpKind op, unsigned rank) {
    for (const Local &l : v)
        if (l.op == op && l.rank == rank) return &l;
    return nullptr;
}

// The wide-residual glue op kinds are shared by the attention connection and
// the ffn connection, so the op alone does not identify the tensor.  This
// operator is the ffn sub-block: select by name.
inline const Local *pick_named(const std::vector<Local> &v, OpKind op, unsigned rank,
                               const char *needle) {
    for (const Local &l : v)
        if (l.op == op && l.rank == rank && l.name.find(needle) != std::string::npos)
            return &l;
    return nullptr;
}

inline float bf16_at(const Local &l, size_t i) {
    uint16_t b;
    std::memcpy(&b, &l.buf[i * 2], 2);
    return expand(b);
}

// The three replicated 1-D glue vectors this operator needs.
struct Glue {
    std::vector<float> ffn_norm, latent_norm, read_logit, write_logit, retention_logit;
};

inline bool load_glue(const std::vector<Local> &v, Glue *g, std::string *err,
                        const char *connection) {
    auto one = [&](OpKind op, uint32_t n, std::vector<float> *dst, const char *needle) {
        const Local *l = needle ? pick_named(v, op, 0, needle) : pick(v, op, 0);
        if (!l) { *err = std::string("missing glue op ") + op_name(op); return false; }
        if (l->dt != DT_BF16 || l->lshape[0] != n) {
            *err = std::string("glue shape/dtype mismatch for ") + op_name(op);
            return false;
        }
        dst->resize(n);
        for (uint32_t i = 0; i < n; i++) (*dst)[i] = bf16_at(*l, i);
        return true;
    };
    return one(OP_FFN_NORM, kDim, &g->ffn_norm, nullptr) &&
           one(OP_MOE_LATENT_NORM, kLatent, &g->latent_norm, nullptr) &&
           one(OP_RESID_READ_LOGIT, kResiduals, &g->read_logit, connection) &&
           one(OP_RESID_WRITE_LOGIT, kResiduals, &g->write_logit, connection) &&
           one(OP_RESID_RETENTION_LOGIT, kResiduals, &g->retention_logit, connection);
}

struct EpiCfg {
    // Pinned by supplied source.
    int act_shared = 0;      // 0 official triton: fp32, one bf16 rounding
    bool act_shared_div = false;   // divide by clamp instead of multiplying by 1/clamp
    // Unpinned: each needs an explicit --accept to run.
    int act_routed = 0;      // 0 torch bf16 clamp rounding, 1 triton fp32
    int route_place = 0;     // 0 after w2, 1 folded before w2
    int ar_mode = 0;         // 0 fp32 ((p0+p1)+p2) one rounding, 1 bf16 element-wise,
                             // 2 descending, 3 tree
    int norm_mode = 0;       // 0 single rounding, 1 round x*r to bf16 before *w
    int rsqrt_mode = 0;      // 0 fp64 sqrt+divide rounded once, 1 fp32 sqrtf+divide
    int read_mode = 0;       // 0 plain fp32 adds, 1 fma
    int combine_mode = 0;    // 0 bf16 add, 1 fp32 add carried into the write
    bool combine_swap = false;
    int write_mode = 0;      // 0 torch bf16 fallback, 1 fused kernel fp32 fma
    int up_mode = 0;         // 0 row-split + gather, 1 replicated compute
    bool routed_in_fp32 = false;   // feed the fp32 routed sum to the latent norm
    bool gate_fp32_sigmoid = false;
    // Adversarial mis-wirings, all must change the result.
    bool omit_shared = false;
    bool no_gates = false;
    bool reverse_w1_rows = false;
    float max_forget = kMaxForget;
};

struct EpiOut {
    std::vector<std::vector<uint16_t>> ffn_in;    // [T][D]
    std::vector<std::vector<uint16_t>> mid;       // [T][I] shared activation
    std::vector<std::vector<uint16_t>> shared_b;  // [T][D]
    std::vector<std::vector<uint16_t>> routed_b;  // [T][D]
    std::vector<std::vector<uint16_t>> comb_b;    // [T][D]
    std::vector<std::vector<uint16_t>> streams;   // [T][R*D]
    bool rejected = false;
    std::string err;
};

inline float rsqrt_scale(float v, const EpiCfg &c) {
    if (c.rsqrt_mode == 0) return float(1.0 / std::sqrt(double(v) + double(kNormEps)));
    return 1.f / std::sqrt(v + kNormEps);
}

// Declared RMSNorm.  vLLM's layernorm.py is not in the supplied excerpts, so
// the op order is a declared choice, not a proven one.
inline void rms_norm(const std::vector<float> &x, const std::vector<float> &w, float eps,
                     const EpiCfg &c, std::vector<uint16_t> *out) {
    (void)eps;
    float v = 0.f;
    for (float f : x) v += f * f;
    v /= float(x.size());
    const float r = rsqrt_scale(v, c);
    out->resize(x.size());
    for (size_t i = 0; i < x.size(); i++) {
        if (c.norm_mode == 0) (*out)[i] = bf16(x[i] * r * w[i]);
        else (*out)[i] = bf16(expand(bf16(x[i] * r)) * w[i]);
    }
}

// Official _clamped_relu2_kernel: fp32 throughout, one rounding at the store.
inline uint16_t shared_act(float x, const EpiCfg &c) {
    const double clamp = double(kClamp);
    const double inv = double(1.0f / kClamp);
    const float clamped = float(clamp * std::tanh(c.act_shared_div ? double(x) / clamp
                                                                   : double(x) * inv));
    float relu = clamped;
    if (!(relu > 0.f)) relu = (relu != relu) ? relu : 0.f;
    return bf16(relu * relu);
}

inline EpiOut run_epilogue(const std::vector<Local> &locals, const Glue &g, const Inputs &in,
                           const PathOut &routed, const EpiCfg &c) {
    EpiOut out;
    // Rank-local views, taken from the descriptors, never from a guess.
    std::vector<const Local *> w1(kRanks, nullptr), w2(kRanks, nullptr), up(kRanks, nullptr);
    for (unsigned r = 0; r < kRanks; r++) {
        w1[r] = pick(locals, OP_SHARED_W1, r);
        w2[r] = pick(locals, OP_SHARED_W2, r);
        up[r] = pick(locals, OP_MOE_LATENT_UP, r);
        if (!w1[r] || !w2[r] || !up[r]) {
            out.rejected = true;
            out.err = "missing rank-local tensor for rank " + std::to_string(r);
            return out;
        }
    }
    // A replicated up_proj needs the whole weight; rebuild it from the slices.
    std::vector<float> up_full;
    if (c.up_mode == 1) {
        up_full.assign(size_t(kDim) * kLatent, 0.f);
        for (unsigned r = 0; r < kRanks; r++)
            for (uint32_t j = 0; j < up[r]->lshape[0]; j++)
                for (uint32_t k = 0; k < kLatent; k++)
                    up_full[size_t(up[r]->start[0] + j) * kLatent + k] = bf16_at(*up[r], size_t(j) * kLatent + k);
    }

    // Gates: published bf16, held fp32 upstream.
    std::vector<float> wf(kResiduals), rf(kResiduals), rd(kResiduals);
    for (unsigned s = 0; s < kResiduals; s++) {
        const float sw = c.gate_fp32_sigmoid ? sigmoid_fp32(g.write_logit[s])
                                             : sigmoid_decl(g.write_logit[s]);
        const float sr = c.gate_fp32_sigmoid ? sigmoid_fp32(-g.retention_logit[s])
                                             : sigmoid_decl(-g.retention_logit[s]);
        wf[s] = 2.f * sw;
        rf[s] = 1.f - c.max_forget * sr;
        rd[s] = c.gate_fp32_sigmoid ? sigmoid_fp32(g.read_logit[s])
                                    : sigmoid_decl(g.read_logit[s]);
    }

    for (unsigned t = 0; t < kTokens; t++) {
        // ---- 1. wide read -------------------------------------------------
        std::vector<float> mix(kDim, 0.f);
        for (unsigned s = 0; s < kResiduals; s++) {
            // torch: factors.to(residuals.dtype) before the matmul.
            const float f = c.read_mode == 2 ? rd[s] : expand(bf16(rd[s]));
            for (unsigned j = 0; j < kDim; j++) {
                const float xs = expand(in.streams[(size_t(t) * kResiduals + s) * kDim + j]);
                mix[j] = c.read_mode == 1 ? std::fma(f, xs, mix[j]) : mix[j] + f * xs;
            }
        }
        std::vector<float> mixb(kDim);
        for (unsigned j = 0; j < kDim; j++) mixb[j] = expand(bf16(mix[j]));
        std::vector<uint16_t> ffn;
        rms_norm(mixb, g.ffn_norm, kNormEps, c, &ffn);
        out.ffn_in.push_back(ffn);

        // ---- 2. shared w1 (row split over I) ------------------------------
        std::vector<uint16_t> pre(kInter, 0);
        for (unsigned r = 0; r < kRanks; r++) {
            const Local &l = *w1[r];
            const uint32_t rows = l.lshape[0], cols = l.lshape[1];
            const uint32_t base = l.start[0];
            for (uint32_t i = 0; i < rows; i++) {
                const uint32_t src = c.reverse_w1_rows ? rows - 1 - i : i;
                float acc = 0.f;
                for (uint32_t k = 0; k < cols; k++)
                    acc += expand(ffn[k]) * bf16_at(l, size_t(src) * cols + k);
                if (base + i < kInter) pre[base + i] = bf16(acc);
            }
        }
        std::vector<uint16_t> mid(kInter, 0);
        for (unsigned i = 0; i < kInter; i++) mid[i] = shared_act(expand(pre[i]), c);
        out.mid.push_back(mid);

        // ---- 3. shared w2 (col split over I) -> partials -------------------
        std::vector<std::vector<float>> part(kRanks, std::vector<float>(kDim, 0.f));
        for (unsigned r = 0; r < kRanks; r++) {
            const Local &l = *w2[r];
            const uint32_t rows = l.lshape[0], cols = l.lshape[1];
            const uint32_t cbase = l.start[1];
            for (uint32_t j = 0; j < rows && j < kDim; j++) {
                float acc = 0.f;
                for (uint32_t k = 0; k < cols; k++)
                    acc += expand(mid[cbase + k]) * bf16_at(l, size_t(j) * cols + k);
                part[r][j] = acc;
            }
        }
        std::vector<uint16_t> sharedb(kDim, 0);
        std::vector<float> sharedf(kDim, 0.f);
        for (unsigned j = 0; j < kDim; j++) {
            float y = 0.f;
            if (c.ar_mode == 1) {
                // torch bf16 all-reduce: bf16 operands, every add rounded.
                const float p0 = expand(bf16(part[0][j])), p1 = expand(bf16(part[1][j])),
                            p2 = expand(bf16(part[2][j]));
                y = expand(bf16(expand(bf16(p0 + p1)) + p2));
            } else if (c.ar_mode == 2) {
                y = (part[2][j] + part[1][j]) + part[0][j];
            } else if (c.ar_mode == 3) {
                y = part[0][j] + (part[1][j] + part[2][j]);
            } else {
                y = (part[0][j] + part[1][j]) + part[2][j];
            }
            if (c.omit_shared) y = 0.f;
            sharedf[j] = y;
            sharedb[j] = bf16(y);
        }
        out.shared_b.push_back(sharedb);

        // ---- 4. routed epilogue: latent norm then up_proj ------------------
        std::vector<float> lat(kLatent);
        for (unsigned k = 0; k < kLatent; k++)
            lat[k] = c.routed_in_fp32 ? routed.y[t][k] : expand(routed.yb[t][k]);
        std::vector<uint16_t> latn;
        rms_norm(lat, g.latent_norm, kNormEps, c, &latn);
        std::vector<float> routedf(kDim, 0.f);
        if (c.up_mode == 0) {
            // Row split over D: disjoint output rows, so this is a gather.
            for (unsigned r = 0; r < kRanks; r++) {
                const Local &l = *up[r];
                for (uint32_t j = 0; j < l.lshape[0]; j++) {
                    float acc = 0.f;
                    for (uint32_t k = 0; k < kLatent; k++)
                        acc += expand(latn[k]) * bf16_at(l, size_t(j) * kLatent + k);
                    if (l.start[0] + j < kDim) routedf[l.start[0] + j] = acc;
                }
            }
        } else {
            for (unsigned j = 0; j < kDim; j++) {
                float acc = 0.f;
                for (unsigned k = 0; k < kLatent; k++) acc += expand(latn[k]) * up_full[size_t(j) * kLatent + k];
                routedf[j] = acc;
            }
        }
        std::vector<uint16_t> routedb(kDim);
        for (unsigned j = 0; j < kDim; j++) routedb[j] = bf16(routedf[j]);
        out.routed_b.push_back(routedb);

        // ---- 5. combine ----------------------------------------------------
        std::vector<uint16_t> comb(kDim);
        std::vector<float> combf(kDim);
        for (unsigned j = 0; j < kDim; j++) {
            const float a = expand(routedb[j]), b = expand(sharedb[j]);
            const float s = c.combine_swap ? b + a : a + b;
            combf[j] = s;
            comb[j] = bf16(s);
        }
        out.comb_b.push_back(comb);

        // ---- 6. gated write into the R streams ----------------------------
        std::vector<uint16_t> ns(size_t(kResiduals) * kDim, 0);
        for (unsigned s = 0; s < kResiduals; s++) {
            for (unsigned j = 0; j < kDim; j++) {
                const float x = expand(in.streams[(size_t(t) * kResiduals + s) * kDim + j]);
                if (c.no_gates) {
                    ns[size_t(s) * kDim + j] = bf16(x + combf[j]);
                    continue;
                }
                if (c.write_mode == 0) {
                    // torch WideResidualConnection.write: gates rounded to the
                    // residual dtype, op-by-op bf16 rounding.
                    const float w = expand(bf16(wf[s])), r = expand(bf16(rf[s]));
                    const float keep = expand(bf16(x * r));
                    const float add = expand(bf16(expand(comb[j]) * w));
                    ns[size_t(s) * kDim + j] = bf16(keep + add);
                } else {
                    // fused kernel: fp32 gates, fp32 update, one fma, one round.
                    const float u = c.combine_mode == 1 ? combf[j] : expand(comb[j]);
                    ns[size_t(s) * kDim + j] = bf16(std::fma(u, wf[s], x * rf[s]));
                }
            }
        }
        out.streams.push_back(ns);
    }
    return out;
}

inline bool epi_differs(const EpiOut &a, const EpiOut &b, int *token) {
    for (unsigned t = 0; t < kTokens; t++) {
        if (a.ffn_in[t] != b.ffn_in[t] || a.mid[t] != b.mid[t] || a.shared_b[t] != b.shared_b[t] ||
            a.routed_b[t] != b.routed_b[t] || a.comb_b[t] != b.comb_b[t] ||
            a.streams[t] != b.streams[t]) {
            *token = int(t);
            return true;
        }
    }
    *token = -1;
    return false;
}

}  // namespace e11

#endif
