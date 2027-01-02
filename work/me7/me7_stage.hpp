// me7 stage: recurrent per-head outputs -> head-major assembly -> rank-local
// `attention.wo.weight` partials -> cross-rank reduce -> gated wide write ->
// routed read + RMSNorm -> the tensor E11's run_epilogue consumes.
//
// Host fixture only: no GPU, no network, no weights.  Every rounding point is
// named.  The declared contract is this lane's; where the supplied excerpts
// are silent the choice is a knob that must be named on the command line.
#ifndef HM_ME7_STAGE_HPP
#define HM_ME7_STAGE_HPP

#include "e11_epi.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace me7 {

// Published head geometry (params.json gdp.n_v_heads / v_head_dim) and E11's
// miniature width, so a120's per-head outputs and E11's kDim both apply
// unchanged.  D, R, ranks and tokens come from E11's constants.
constexpr unsigned kHeads = 40;
constexpr unsigned kVDim = 64;
constexpr unsigned kVV = kHeads * kVDim;
constexpr unsigned kT = e11::kTokens;
constexpr unsigned kD = e11::kDim;
constexpr unsigned kR = e11::kResiduals;
constexpr unsigned kRanks = e11::kRanks;
constexpr float kMaxForget = e11::kMaxForget;   // params.json; E09's Spec lacks it
constexpr float kNormEps = e11::kNormEps;       // params.json; E09's Spec lacks it

static_assert(kVV == 2560, "published wo input width is 40 v-heads x 64");
static_assert(kT == 6 && kD == 64 && kR == 3 && kRanks == 3, "E11 miniature");

// Adversarial mis-wirings and wrong casts.  Each must change the result or be
// refused; none of them is ever enabled in an engine.
enum Poison {
    P_NONE = 0,
    P_STALE_READ_STREAM,      // the read mixes one stream's pre-write value
    P_SWAP_CONNECTIONS,       // attention write gates <-> ffn read factors
    P_SWAP_WRITE_READ,        // write gate taken from the read logits
    P_HEAD_DIM_MAJOR,         // per-head block assembled dim-major
    P_UPDATE_FP32,            // the update is not rounded to bf16 before the write
    P_GATE_FP32,              // the write/retention gates are not rounded to bf16
    P_MIX_FP32,               // the read mix is not rounded to bf16
    P_FACTOR_FP32,            // the read factor is not rounded to bf16
    P_PARTIAL_BF16,           // each rank's partial is rounded to bf16 before the reduce
    P_NORM_ROUND_BEFORE_W,    // x*r rounded to bf16 before the norm weight
    P_WO_TRANSPOSED_READ,     // the rank-local wo block indexed as [cols][rows]
    P_COUNT
};

inline const char *poison_name(Poison p) {
    switch (p) {
        case P_NONE: return "none";
        case P_STALE_READ_STREAM: return "stale-read-stream";
        case P_SWAP_CONNECTIONS: return "swap-connections";
        case P_SWAP_WRITE_READ: return "swap-write-read";
        case P_HEAD_DIM_MAJOR: return "head-dim-major";
        case P_UPDATE_FP32: return "update-fp32";
        case P_GATE_FP32: return "gate-fp32";
        case P_MIX_FP32: return "mix-fp32";
        case P_FACTOR_FP32: return "factor-fp32";
        case P_PARTIAL_BF16: return "partial-bf16";
        case P_NORM_ROUND_BEFORE_W: return "norm-round-before-weight";
        case P_WO_TRANSPOSED_READ: return "wo-transposed-read";
        default: return "?";
    }
}

// Every unpinned decision.  -1 means "not named", and the run refuses.
struct StageCfg {
    int reduce_mode = -1;   // 0 fp32 left fold + one rounding, 1 bf16 element-wise,
                            // 2 descending, 3 tree
    int dot_mode = -1;      // 0 plain fp32 increasing k, 1 fma
    int layout_mode = -1;   // 0 head-major, 1 dim-major
    int update_mode = -1;   // 0 update rounded to bf16, 1 fp32 carried into the write
    int write_mode = -1;    // 0 addcmul one rounding, 1 op-by-op bf16, 2 fused fp32 fma
    int gate_round = -1;    // 0 gates rounded to bf16, 1 gates kept fp32
    int gate_sig = -1;      // 0 fp64 exp rounded once, 1 fp32 exp
    int read_mode = -1;     // 0 plain fp32 adds, 1 fma, 2 fp32 factor
    int mix_mode = -1;      // 0 mix rounded to bf16, 1 mix kept fp32
    int norm_mode = -1;     // 0 single rounding of (x*r)*w, 1 x*r rounded first
    int rsqrt_mode = -1;    // 0 fp64 sqrt+divide rounded once, 1 fp32
    bool complete() const {
        return reduce_mode >= 0 && dot_mode >= 0 && layout_mode >= 0 && update_mode >= 0 &&
               write_mode >= 0 && gate_round >= 0 && gate_sig >= 0 && read_mode >= 0 &&
               mix_mode >= 0 && norm_mode >= 0 && rsqrt_mode >= 0;
    }
};

// Byte accounting.  Every counter is incremented where the buffer is touched;
// temporaries are counted separately from persistent streams and weights.
struct Traffic {
    uint64_t weight_bytes = 0;        // wo bytes read, once per call
    uint64_t head_bytes = 0;          // per-head output words consumed
    uint64_t stream_read_bytes = 0;   // pre-write streams read by the write
    uint64_t stream_write_bytes = 0;  // post-write streams written
    uint64_t stream_reread_bytes = 0; // post-write streams read by the read
    uint64_t tmp_bytes = 0;           // assembled input, partials, reduced sum,
                                      // update, mix, gate vectors
    uint64_t reduce_bytes = 0;        // cross-rank payload contributed
    uint64_t out_bytes = 0;           // ffn_in written
};

struct WoBlock {
    unsigned rank = 0;
    uint32_t rows = 0, cols = 0, col0 = 0;
    uint32_t head_first = 0, head_count = 0;
    std::vector<uint16_t> w;   // dense [rows][cols], what Loader::fetch returns
};

struct Glue {
    std::vector<float> attn_read, attn_write, attn_retention;   // [kR]
    std::vector<float> ffn_read, ffn_write, ffn_retention;      // [kR]
    std::vector<float> ffn_norm;                               // [kD]
};

struct StageIn {
    std::vector<uint16_t> heads;    // [kT][kHeads][kVDim] bf16, a120's Step::output
    std::vector<uint16_t> streams;  // [kT][kR][kD] bf16, pre-write
};

struct StageOut {
    std::vector<uint16_t> attn_out;  // [kT][kD] bf16, the write's update
    std::vector<uint16_t> streams;   // [kT][kR][kD] bf16, post-write
    std::vector<uint16_t> ffn_in;    // [kT][kD] bf16, E11's routed input
    Traffic traffic;
};

inline float sigmoid_of(float x, int mode) {
    return mode == 1 ? e11::sigmoid_fp32(x) : e11::sigmoid_decl(x);
}

inline StageOut run_stage(const StageIn &in, const std::vector<WoBlock> &wo, const Glue &g,
                          const StageCfg &c, Poison p) {
    if (!c.complete()) throw std::invalid_argument("unpinned decision not named");
    if (in.heads.size() != size_t(kT) * kHeads * kVDim) throw std::length_error("head geometry");
    if (in.streams.size() != size_t(kT) * kR * kD) throw std::length_error("stream geometry");
    if (wo.size() != kRanks) throw std::length_error("rank count");
    if (g.attn_read.size() != kR || g.attn_write.size() != kR || g.attn_retention.size() != kR ||
        g.ffn_read.size() != kR || g.ffn_write.size() != kR || g.ffn_retention.size() != kR ||
        g.ffn_norm.size() != kD)
        throw std::length_error("glue geometry");

    // The rank-local column ranges must tile [0, kVV) exactly once, in rank
    // order, on v-head boundaries.  This is the published head-unit rule
    // (hm_ml5_loader.cpp:1086-1090), re-checked here rather than assumed.
    {
        uint32_t cursor = 0;
        for (unsigned r = 0; r < kRanks; r++) {
            const WoBlock &b = wo[r];
            if (b.rank != r) throw std::logic_error("wo rank order");
            if (b.rows != kD) throw std::logic_error("wo rows");
            if (b.col0 != cursor) throw std::logic_error("wo columns do not tile");
            if (b.cols != b.head_count * kVDim || b.col0 != b.head_first * kVDim)
                throw std::logic_error("wo head units");
            if (b.w.size() != size_t(b.rows) * b.cols) throw std::logic_error("wo block size");
            const uint32_t base = kHeads / kRanks, rem = kHeads % kRanks;
            const uint32_t want = base + (r < rem ? 1u : 0u);
            if (b.head_count != want) throw std::logic_error("head-unit split rule");
            cursor += b.cols;
        }
        if (cursor != kVV) throw std::logic_error("wo columns do not cover the input width");
    }

    StageOut out;
    out.attn_out.assign(size_t(kT) * kD, 0);
    out.streams.assign(size_t(kT) * kR * kD, 0);
    out.ffn_in.assign(size_t(kT) * kD, 0);

    // ---- gates ------------------------------------------------------------
    // official-wide_residual.txt WideResidualConnection.write:
    //   write     = 2 * sigmoid(write_logit.float())          .to(residuals.dtype)
    //   retention = 1 - max_forget * sigmoid(-retention_logit) .to(residuals.dtype)
    // official-wide_residual.txt WideResidualReadout.read:
    //   factors   = sigmoid(read_logit.float())               .to(residuals.dtype)
    std::vector<float> wf(kR), rf(kR), rd(kR), wf_raw(kR), rf_raw(kR);
    for (unsigned s = 0; s < kR; s++) {
        const float wl = p == P_SWAP_CONNECTIONS ? g.ffn_write[s]
                       : p == P_SWAP_WRITE_READ ? g.attn_read[s]
                       : g.attn_write[s];
        const float rl = p == P_SWAP_CONNECTIONS ? g.ffn_retention[s] : g.attn_retention[s];
        const float dl = p == P_SWAP_CONNECTIONS ? g.attn_read[s] : g.ffn_read[s];
        const float sw = sigmoid_of(wl, c.gate_sig);
        const float sr = sigmoid_of(-rl, c.gate_sig);
        wf_raw[s] = 2.f * sw;
        rf_raw[s] = 1.f - kMaxForget * sr;
        rd[s] = sigmoid_of(dl, c.gate_sig);
        const bool round_gates = c.gate_round == 0 && p != P_GATE_FP32;
        wf[s] = round_gates ? e11::expand(e11::bf16(wf_raw[s])) : wf_raw[s];
        rf[s] = round_gates ? e11::expand(e11::bf16(rf_raw[s])) : rf_raw[s];
    }

    for (unsigned r = 0; r < kRanks; r++) out.traffic.weight_bytes += uint64_t(wo[r].w.size()) * 2;
    out.traffic.tmp_bytes += uint64_t(kR) * 3 * 4;   // the three gate vectors

    for (unsigned t = 0; t < kT; t++) {
        // ---- 1. head-major assembly of the wo input ------------------------
        std::vector<uint16_t> x(kVV);
        const bool dim_major = c.layout_mode == 1 || p == P_HEAD_DIM_MAJOR;
        for (unsigned col = 0; col < kVV; col++) {
            const unsigned h = dim_major ? col % kHeads : col / kVDim;
            const unsigned j = dim_major ? col / kHeads : col % kVDim;
            x[col] = in.heads[(size_t(t) * kHeads + h) * kVDim + j];
        }
        out.traffic.head_bytes += uint64_t(kVV) * 2;
        out.traffic.tmp_bytes += uint64_t(kVV) * 2;

        // ---- 2. rank-local partials ---------------------------------------
        std::vector<std::vector<float>> part(kRanks, std::vector<float>(kD, 0.f));
        for (unsigned r = 0; r < kRanks; r++) {
            const WoBlock &b = wo[r];
            for (uint32_t j = 0; j < kD; j++) {
                float acc = 0.f;
                const uint16_t *row = &b.w[size_t(j) * b.cols];
                for (uint32_t k = 0; k < b.cols; k++) {
                    const float a = e11::expand(x[b.col0 + k]);
                    // The transposed read stays inside the fetched block: the
                    // largest index is rows*cols-1 for every rank.
                    const uint16_t wraw = p == P_WO_TRANSPOSED_READ
                                              ? b.w[size_t(k) * b.rows + j]
                                              : row[k];
                    const float w = e11::expand(wraw);
                    acc = c.dot_mode == 1 ? std::fma(a, w, acc) : acc + a * w;
                }
                part[r][j] = acc;
            }
            out.traffic.tmp_bytes += uint64_t(kD) * 4;
            out.traffic.reduce_bytes += uint64_t(kD) * 4;
        }

        // ---- 3. cross-rank reduce -----------------------------------------
        std::vector<float> red(kD);
        for (unsigned j = 0; j < kD; j++) {
            float y;
            if (p == P_PARTIAL_BF16) {
                const float q0 = e11::expand(e11::bf16(part[0][j])),
                            q1 = e11::expand(e11::bf16(part[1][j])),
                            q2 = e11::expand(e11::bf16(part[2][j]));
                y = (q0 + q1) + q2;
            } else if (c.reduce_mode == 1) {
                const float q0 = e11::expand(e11::bf16(part[0][j])),
                            q1 = e11::expand(e11::bf16(part[1][j])),
                            q2 = e11::expand(e11::bf16(part[2][j]));
                y = e11::expand(e11::bf16(e11::expand(e11::bf16(q0 + q1)) + q2));
            } else if (c.reduce_mode == 2) {
                y = (part[2][j] + part[1][j]) + part[0][j];
            } else if (c.reduce_mode == 3) {
                y = part[0][j] + (part[1][j] + part[2][j]);
            } else {
                y = (part[0][j] + part[1][j]) + part[2][j];
            }
            red[j] = y;
            out.attn_out[size_t(t) * kD + j] = e11::bf16(y);
        }
        out.traffic.tmp_bytes += uint64_t(kD) * 4 + uint64_t(kD) * 2;

        // ---- 4. gated write into the R streams ----------------------------
        const bool carry = c.update_mode == 1 || p == P_UPDATE_FP32;
        for (unsigned s = 0; s < kR; s++) {
            for (unsigned j = 0; j < kD; j++) {
                const float xo = e11::expand(in.streams[(size_t(t) * kR + s) * kD + j]);
                const float u = carry ? red[j] : e11::expand(out.attn_out[size_t(t) * kD + j]);
                float ns;
                if (c.write_mode == 2) {
                    // fused kernel: fp32 gates, fp32 update, one fma, one round
                    ns = e11::bf16(std::fma(u, wf_raw[s], xo * rf_raw[s]));
                } else if (c.write_mode == 1) {
                    // op-by-op bf16: the product is rounded before the add
                    const float keep = e11::expand(e11::bf16(xo * rf[s]));
                    const float add = e11::expand(e11::bf16(u * wf[s]));
                    ns = e11::bf16(keep + add);
                } else {
                    // addcmul: residuals*retention is a bf16 tensor, then one
                    // fp32 multiply-add and a single store rounding
                    const float keep = e11::expand(e11::bf16(xo * rf[s]));
                    ns = e11::bf16(keep + u * wf[s]);
                }
                out.streams[(size_t(t) * kR + s) * kD + j] = ns;
            }
        }
        out.traffic.stream_read_bytes += uint64_t(kR) * kD * 2;
        out.traffic.stream_write_bytes += uint64_t(kR) * kD * 2;

        // ---- 5. routed read + RMSNorm -------------------------------------
        std::vector<float> mix(kD, 0.f);
        for (unsigned s = 0; s < kR; s++) {
            const bool fp32_factor = c.read_mode == 2 || p == P_FACTOR_FP32;
            const float f = fp32_factor ? rd[s] : e11::expand(e11::bf16(rd[s]));
            for (unsigned j = 0; j < kD; j++) {
                const bool stale = p == P_STALE_READ_STREAM && s == 1;
                const float xs = stale
                    ? e11::expand(in.streams[(size_t(t) * kR + s) * kD + j])
                    : e11::expand(out.streams[(size_t(t) * kR + s) * kD + j]);
                mix[j] = c.read_mode == 1 ? std::fma(f, xs, mix[j]) : mix[j] + f * xs;
            }
        }
        out.traffic.stream_reread_bytes += uint64_t(kR) * kD * 2;
        out.traffic.tmp_bytes += uint64_t(kD) * 4;

        const bool keep_mix = c.mix_mode == 1 || p == P_MIX_FP32;
        std::vector<float> xb(kD);
        for (unsigned j = 0; j < kD; j++)
            xb[j] = keep_mix ? mix[j] : e11::expand(e11::bf16(mix[j]));
        float v = 0.f;
        for (unsigned j = 0; j < kD; j++) v += xb[j] * xb[j];
        v /= float(kD);
        const float r = c.rsqrt_mode == 0
                            ? float(1.0 / std::sqrt(double(v) + double(kNormEps)))
                            : 1.f / std::sqrt(v + kNormEps);
        const bool round_first = c.norm_mode == 1 || p == P_NORM_ROUND_BEFORE_W;
        for (unsigned j = 0; j < kD; j++) {
            const float scaled = xb[j] * r;
            out.ffn_in[size_t(t) * kD + j] = round_first
                ? e11::bf16(e11::expand(e11::bf16(scaled)) * g.ffn_norm[j])
                : e11::bf16(scaled * g.ffn_norm[j]);
        }
        out.traffic.out_bytes += uint64_t(kD) * 2;
    }
    return out;
}

}  // namespace me7

#endif
