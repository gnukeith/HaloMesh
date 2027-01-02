// Bounded fault/timeout fail-closed and 7-owner burst tests for simulated 48-core TP=3.
//
// Scope: deterministic in-process simulation on synthetic mini-d1 dimensions (H=64,
// I=240, 24 layers = 13 Conv / 5 Sliding / 6 Full, 48 reductions, MR=12 owner-aligned
// strips). No real model weights, RDMA, GPU, cluster, or hardware state are touched.
//
// Mini geometry scales the real shard structure by 1/32:
//   H=64          <- 2048/32, conv channel shards (22, 21, 21) <- (704, 672, 672)/32
//   I=240         <- 7680/32, FFN shards (80, 80, 80)
//   Q heads (6,5,5), HD=4 <- 128/32, gate rows (6,5,5)
//   KV heads {0,1}, {1,2}, {2,3} (2 per rank, boundary heads replicated)
// Layers 0..21 run on T rows; L22 runs on last min(T, 7*nq) rows (M22); L23 on the
// nq answer slots (M_out), matching the 4+40+2+2 = 48 reduction schedule. L22/L23
// pruning is simulated by row-subsetting rather than the full receptive-field mask.

#include "numerical_oracle.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

namespace {

using namespace hm::testnum;
using Clock = std::chrono::steady_clock;

constexpr int kMiniH = 64;
constexpr int kMiniI = 240;
constexpr int kMiniNH = 16;
constexpr int kMiniHD = 4;
constexpr int kMiniKV = 16;
constexpr int kMiniLayers = 24;
constexpr int kMiniIsh[3] = {80, 80, 80};
constexpr int kMiniConvShard[3] = {22, 21, 21};
constexpr int kMiniQHeads[3] = {6, 5, 5};
constexpr int kMiniKvHeads[3][2] = {{0, 1}, {1, 2}, {2, 3}};
constexpr int kMiniSliding = 8;
constexpr int kMcapStrips = 1200;
constexpr float kNormEps = 1e-5f;
static_assert(kMiniIsh[0] + kMiniIsh[1] + kMiniIsh[2] == kMiniI, "FFN shard sum");

enum class LType { Conv, Sliding, Full };
constexpr LType kTypes[kMiniLayers] = {
    LType::Conv,    LType::Conv,    LType::Full,    LType::Conv,
    LType::Sliding, LType::Conv,    LType::Full,    LType::Conv,
    LType::Sliding, LType::Conv,    LType::Full,    LType::Conv,
    LType::Sliding, LType::Conv,    LType::Full,    LType::Conv,
    LType::Sliding, LType::Conv,    LType::Full,    LType::Conv,
    LType::Sliding, LType::Conv,    LType::Full,    LType::Conv,
};

enum ErrCode {
    E_OK = 0,
    E_MISSING_RANK,
    E_TIMEOUT,
    E_NONFINITE,
    E_BAD_RANK,
    E_DEADLINE,
    E_CANCELLED,
    E_MCAP,
    E_OWNER_TIMEOUT,
    E_SEQUENCE,
};

enum ProjId {
    P_CONV_IN = 1,
    P_CONV_OUT = 2,
    P_QKVG = 3,
    P_O_PROJ = 4,
    P_W1 = 5,
    P_W3 = 6,
    P_W2 = 7,
    P_CONV_W = 8,
    P_EMB = 9,
    P_NORM = 10,
};

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

uint32_t hash_key(uint32_t seed, int layer, int proj, int row, int col) {
    uint64_t h = (uint64_t(seed) << 32) ^ (uint64_t(uint32_t(layer)) << 24) ^
                 (uint64_t(uint32_t(proj)) << 16) ^ (uint64_t(uint32_t(row)) << 8) ^
                 uint64_t(uint32_t(col));
    return uint32_t(splitmix64(h));
}

// Deterministic BF16 weights with moderate magnitude (~0.06..0.5).
uint16_t synth_bf16(uint32_t seed, int layer, int proj, int row, int col) {
    const uint32_t h = hash_key(seed, layer, proj, row, col);
    const uint16_t sign = (h & 1u) ? 0x8000u : 0x0000u;
    const uint16_t exp = uint16_t(122u + ((h >> 1) % 4u));
    const uint16_t mant = uint16_t((h >> 8) & 0x7fu);
    return uint16_t(sign | (exp << 7) | mant);
}

uint16_t synth_norm(uint32_t seed, int layer, int kind, int idx) {
    const uint32_t h = hash_key(seed, layer, P_NORM + kind, idx, 0);
    const float v = 0.75f + 0.5f * (float(h & 0xffffu) / 65535.0f);
    return f32_to_bf16(v);
}

struct PackedMat {
    int n = 0;
    int k = 0;
    std::vector<uint16_t> wp;
};

template <typename Fn>
PackedMat make_packed(int n, int k, Fn weight_fn) {
    std::vector<uint16_t> raw(size_t(n) * size_t(k));
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < k; ++c) raw[size_t(r) * size_t(k) + size_t(c)] = weight_fn(r, c);
    PackedMat pm;
    pm.n = n;
    pm.k = k;
    pm.wp.resize(packed_bf16_n32_elems(n, k));
    pack_bf16_n32k2(raw.data(), pm.wp.data(), n, k);
    return pm;
}

struct MiniLayer {
    LType type = LType::Conv;
    PackedMat conv_in, conv_out; // conv layers: [3*conv_hi, H], [H, conv_hi]
    PackedMat qkvg, o_proj;      // attn layers: [qkvg_rows, H], [H, q_heads*HD]
    PackedMat w1, w3, w2;        // FFN: [I_shard, H], [I_shard, H], [H, I_shard]
    std::vector<uint16_t> op_norm, post_op_norm, ffn_norm, post_ffn_norm;
    std::vector<uint16_t> q_norm, k_norm;
    std::vector<float> conv_w; // [7 * conv_hi]
};

struct RankModel {
    int rank = 0;
    MiniLayer layer[kMiniLayers];
};

RankModel build_rank_model(int rank, uint32_t seed) {
    RankModel rm;
    rm.rank = rank;
    const int q_heads = kMiniQHeads[rank];
    const int q_start = (rank == 0) ? 0 : (rank == 1 ? 6 : 11);
    const int conv_hi = kMiniConvShard[rank];
    const int c0 = (rank == 0) ? 0 : (rank == 1 ? 22 : 43);
    const int ish = kMiniIsh[rank];
    const int i0 = rank * ish;

    for (int li = 0; li < kMiniLayers; ++li) {
        MiniLayer &l = rm.layer[li];
        l.type = kTypes[li];
        l.op_norm.resize(kMiniH);
        l.post_op_norm.resize(kMiniH);
        l.ffn_norm.resize(kMiniH);
        l.post_ffn_norm.resize(kMiniH);
        l.q_norm.resize(kMiniHD);
        l.k_norm.resize(kMiniHD);
        for (int i = 0; i < kMiniH; ++i) {
            l.op_norm[size_t(i)] = synth_norm(seed, li, 0, i);
            l.post_op_norm[size_t(i)] = synth_norm(seed, li, 1, i);
            l.ffn_norm[size_t(i)] = synth_norm(seed, li, 2, i);
            l.post_ffn_norm[size_t(i)] = synth_norm(seed, li, 3, i);
        }
        for (int i = 0; i < kMiniHD; ++i) {
            l.q_norm[size_t(i)] = synth_norm(seed, li, 4, i);
            l.k_norm[size_t(i)] = synth_norm(seed, li, 5, i);
        }

        if (l.type == LType::Conv) {
            l.conv_in = make_packed(3 * conv_hi, kMiniH, [&](int r, int c) {
                const int block = r / conv_hi;
                const int ch = r % conv_hi;
                return synth_bf16(seed, li, P_CONV_IN, block * kMiniH + c0 + ch, c);
            });
            l.conv_out = make_packed(kMiniH, conv_hi, [&](int r, int c) {
                return synth_bf16(seed, li, P_CONV_OUT, r, c0 + c);
            });
            l.conv_w.resize(size_t(7 * conv_hi));
            for (int j = 0; j < 7; ++j)
                for (int ch = 0; ch < conv_hi; ++ch) {
                    const uint16_t w = synth_bf16(seed, li, P_CONV_W, j * kMiniH + c0 + ch, 0);
                    l.conv_w[size_t(j * conv_hi + ch)] = bf16_to_f32(w) * 0.5f;
                }
        } else {
            const int q_rows = q_heads * kMiniHD;
            const int kv_rows = 2 * kMiniHD;
            const int qkvg_rows = q_rows + 2 * kv_rows + q_heads;
            l.qkvg = make_packed(qkvg_rows, kMiniH, [&](int r, int c) {
                int abs_row = 0;
                if (r < q_rows) {
                    abs_row = q_start * kMiniHD + r;
                } else if (r < q_rows + kv_rows) {
                    const int local = r - q_rows;
                    const int slot = local / kMiniHD;
                    const int d = local % kMiniHD;
                    const int kv_abs = kMiniKvHeads[rank][slot];
                    abs_row = kMiniH + kv_abs * kMiniHD + d;
                } else if (r < q_rows + 2 * kv_rows) {
                    const int local = r - q_rows - kv_rows;
                    const int slot = local / kMiniHD;
                    const int d = local % kMiniHD;
                    const int kv_abs = kMiniKvHeads[rank][slot];
                    abs_row = kMiniH + kMiniKV + kv_abs * kMiniHD + d;
                } else {
                    const int local = r - q_rows - 2 * kv_rows;
                    abs_row = kMiniH + 2 * kMiniKV + q_start + local;
                }
                return synth_bf16(seed, li, P_QKVG, abs_row, c);
            });
            l.o_proj = make_packed(kMiniH, q_rows, [&](int r, int c) {
                return synth_bf16(seed, li, P_O_PROJ, r, q_start * kMiniHD + c);
            });
        }

        l.w1 = make_packed(ish, kMiniH, [&](int r, int c) {
            return synth_bf16(seed, li, P_W1, i0 + r, c);
        });
        l.w3 = make_packed(ish, kMiniH, [&](int r, int c) {
            return synth_bf16(seed, li, P_W3, i0 + r, c);
        });
        l.w2 = make_packed(kMiniH, ish, [&](int r, int c) {
            return synth_bf16(seed, li, P_W2, r, i0 + c);
        });
    }
    return rm;
}

struct OwnerReq {
    std::vector<int> tokens;
    int state_len = 0;
    std::vector<int> question; // -1 state, >=1 question group
    std::vector<int> answer_slots;
    int nq = 2;
    bool pre_cancelled = false;
    int cancel_after_layer = -1;
    int timeout_after_layer = -1;
};

OwnerReq make_owner(uint32_t owner_seed, int T) {
    CHECK(T >= 6);
    OwnerReq o;
    o.tokens.resize(size_t(T));
    for (int i = 0; i < T; ++i)
        o.tokens[size_t(i)] = int((owner_seed * 131u + uint32_t(i) * 17u) % 100000u);
    o.question.assign(size_t(T), -1);
    o.state_len = T - 4;
    o.question[size_t(T - 4)] = 1;
    o.question[size_t(T - 3)] = 1;
    o.question[size_t(T - 2)] = 2;
    o.question[size_t(T - 1)] = 2;
    o.answer_slots = {T - 3, T - 1};
    o.nq = 2;
    return o;
}

// ---------------------------------------------------------------------------
// Collective: bounded, fail-closed, canonical rank-order reduction
// ---------------------------------------------------------------------------
struct CollectiveOpts {
    bool missing_rank = false;
    bool use_arrival_order = false;
    int arrival[3] = {0, 1, 2};
    bool wait_peer = false;
    bool has_deadline = false;
    Clock::time_point deadline{};
};

struct CollectiveStats {
    int calls = 0;
    long long rows = 0;
};

ErrCode allreduce3(const float *const partials[3], int rows, int H, float *out,
                   const CollectiveOpts &opts, CollectiveStats &stats) {
    if (opts.missing_rank || partials[0] == nullptr || partials[1] == nullptr ||
        partials[2] == nullptr)
        return E_MISSING_RANK;
    if (rows <= 0 || H <= 0) return E_BAD_RANK;
    if (opts.has_deadline && Clock::now() >= opts.deadline) return E_TIMEOUT;

    if (opts.wait_peer) {
        // Bounded wait for a simulated peer that never arrives; must return fail-closed
        // by the supplied absolute deadline rather than spin forever.
        if (!opts.has_deadline) return E_TIMEOUT;
        std::mutex mu;
        std::condition_variable cv;
        std::unique_lock<std::mutex> lk(mu);
        cv.wait_until(lk, opts.deadline, [] { return false; });
        return E_TIMEOUT;
    }

    const size_t n = size_t(rows) * size_t(H);
    for (int r = 0; r < 3; ++r) {
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(partials[r][i])) return E_NONFINITE;
        }
    }
    if (opts.has_deadline && Clock::now() >= opts.deadline) return E_TIMEOUT;

    if (opts.use_arrival_order) {
        const float *p[3] = {partials[opts.arrival[0]], partials[opts.arrival[1]],
                             partials[opts.arrival[2]]};
        for (size_t i = 0; i < n; ++i) out[i] = (p[0][i] + p[1][i]) + p[2][i];
    } else {
        for (size_t i = 0; i < n; ++i)
            out[i] = rank_add3(partials[0][i], partials[1][i], partials[2][i]);
    }
    ++stats.calls;
    stats.rows += rows;
    return E_OK;
}

// ---------------------------------------------------------------------------
// Mini forward
// ---------------------------------------------------------------------------
struct ForwardOpts {
    CollectiveOpts coll;
    int fault_collective = -1;
    ErrCode fault_code = E_OK;
    int burst_deadline_layer = -1;
    int global_cancel_layer = -1;
    bool break_conv_owner_boundary = false;
    bool reject_before_compute = false;
};

struct SchedulerStats {
    CollectiveStats coll;
    int batch_count = 0;
};

struct OwnerOut {
    ErrCode status = E_OK;
    std::vector<float> logits;
};

void rmsnorm_row(const float *x, const uint16_t *w, float *y, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(ss / float(n) + kNormEps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * scale * bf16_to_f32(w[i]);
}

void rope_head(float *x, int pos, bool full) {
    const int half = kMiniHD / 2;
    const double theta = full ? 1e6 : 1e4;
    for (int i = 0; i < half; ++i) {
        const double finv = (i < half / 2) ? 1.0 / std::pow(theta, (2.0 * i) / kMiniHD) : 0.0;
        const float c = float(std::cos(pos * finv));
        const float s = float(std::sin(pos * finv));
        const float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x1 * c + x0 * s;
    }
}

bool owner_attention_allows(LType type, int q, int kv, int state_len, const int *question) {
    if (type == LType::Full) {
        if (q < state_len || kv < state_len) return true;
        const int gq = question[q];
        const int gk = question[kv];
        return gq >= 0 && gq == gk;
    }
    if (kv > q) return false;
    if (type == LType::Sliding && q - kv >= kMiniSliding) return false;
    return true;
}

void gemm_rows(const PackedMat &pm, const std::vector<uint16_t> &a_bf16, int rows,
               std::vector<float> &out) {
    std::vector<uint32_t> ap(packed_a_m12_u32_elems(rows, pm.k));
    pack_a_m12k2_bf16(a_bf16.data(), ap.data(), rows, pm.k);
    out.assign(size_t(rows) * size_t(pm.n), 0.0f);
    matmul_12x32_packed_ap(ap.data(), pm.wp.data(), out.data(), rows, pm.n, pm.k);
}

struct Span {
    int owner = 0;
    int base = 0;
    int count = 0;
    int padded = 0;
    std::vector<int> pos;
};

std::vector<int> select_positions(const OwnerReq &req, int layer) {
    const int T = int(req.tokens.size());
    std::vector<int> pos;
    if (layer <= 21) {
        pos.resize(size_t(T));
        for (int i = 0; i < T; ++i) pos[size_t(i)] = i;
    } else if (layer == 22) {
        const int m22 = std::min(T, 7 * req.nq);
        pos.resize(size_t(m22));
        for (int i = 0; i < m22; ++i) pos[size_t(i)] = T - m22 + i;
    } else {
        pos = req.answer_slots;
        std::sort(pos.begin(), pos.end());
        pos.erase(std::unique(pos.begin(), pos.end()), pos.end());
    }
    return pos;
}

bool build_layout(const std::vector<OwnerReq> &reqs, const std::vector<int> &active, int layer,
                  std::vector<Span> &spans, int &total_padded) {
    spans.clear();
    int base = 0;
    for (int u : active) {
        Span sp;
        sp.owner = u;
        sp.pos = select_positions(reqs[size_t(u)], layer);
        sp.count = int(sp.pos.size());
        if (sp.count <= 0) return false;
        sp.base = base;
        sp.padded = ((sp.count + kMr12 - 1) / kMr12) * kMr12;
        base += sp.padded;
        spans.push_back(std::move(sp));
    }
    total_padded = base;
    return total_padded > 0;
}

void build_norm_input(const std::vector<Span> &spans,
                      const std::vector<std::vector<float>> &h, const std::vector<uint16_t> &norm,
                      int H, std::vector<uint16_t> &a) {
    int total_rows = 0;
    for (const Span &sp : spans) total_rows = std::max(total_rows, sp.base + sp.padded);
    a.assign(size_t(total_rows) * size_t(H), 0);
    std::vector<float> tmp(H);
    for (const Span &sp : spans) {
        for (int i = 0; i < sp.count; ++i) {
            const int pos = sp.pos[size_t(i)];
            rmsnorm_row(h[size_t(sp.owner)].data() + size_t(pos) * size_t(H), norm.data(),
                        tmp.data(), H);
            uint16_t *dst = a.data() + size_t(sp.base + i) * size_t(H);
            for (int c = 0; c < H; ++c) dst[c] = f32_to_bf16(tmp[c]);
        }
    }
}

ErrCode inject_collective(const ForwardOpts &opts, CollectiveStats &stats) {
    if (opts.fault_collective >= 0 && opts.fault_collective == stats.calls)
        return opts.fault_code;
    return E_OK;
}

ErrCode reduce_partials(const float *const p[3], int rows, float *out, const ForwardOpts &opts,
                        CollectiveStats &stats) {
    const ErrCode pre = inject_collective(opts, stats);
    if (pre != E_OK) return pre;
    return allreduce3(p, rows, kMiniH, out, opts.coll, stats);
}

// Run post-op residual + FFN + post-FFN residual for all spans.
ErrCode run_post_ffn(const RankModel *const ranks[3], int li, const std::vector<Span> &spans,
                     int total_rows, std::vector<std::vector<float>> &h,
                     const std::vector<float> &op_out, const ForwardOpts &opts,
                     CollectiveStats &stats) {
    const MiniLayer &l0 = ranks[0]->layer[li];
    // Residual + post-op norm into h.
    {
        std::vector<float> tmp(kMiniH);
        for (const Span &sp : spans) {
            for (int i = 0; i < sp.count; ++i) {
                float *row = h[size_t(sp.owner)].data() +
                             size_t(sp.pos[size_t(i)]) * size_t(kMiniH);
                const float *src = op_out.data() + size_t(sp.base + i) * size_t(kMiniH);
                rmsnorm_row(src, l0.post_op_norm.data(), tmp.data(), kMiniH);
                for (int c = 0; c < kMiniH; ++c) row[c] += tmp[size_t(c)];
            }
        }
    }
    std::vector<uint16_t> a_ffn;
    build_norm_input(spans, h, l0.ffn_norm, kMiniH, a_ffn);

    // w1/w3 N-sharded locally; SwiGLU activation converted to BF16; w2 K-split reduced.
    std::vector<std::vector<float>> w2_partial(3);
    for (int r = 0; r < 3; ++r) {
        const MiniLayer &l = ranks[r]->layer[li];
        std::vector<float> y1, y3;
        gemm_rows(l.w1, a_ffn, total_rows, y1);
        gemm_rows(l.w3, a_ffn, total_rows, y3);
        const int ish = kMiniIsh[r];
        std::vector<uint16_t> a2(size_t(total_rows) * size_t(ish), 0);
        for (int row = 0; row < total_rows; ++row) {
            uint16_t *dst = a2.data() + size_t(row) * size_t(ish);
            for (int i = 0; i < ish; ++i) {
                const float v = y1[size_t(row) * ish + i];
                const float g = y3[size_t(row) * ish + i];
                const float sig = 1.0f / (1.0f + std::exp(-v));
                dst[i] = f32_to_bf16(v * sig * g);
            }
        }
        gemm_rows(l.w2, a2, total_rows, w2_partial[r]);
    }
    const float *p[3] = {w2_partial[0].data(), w2_partial[1].data(), w2_partial[2].data()};
    std::vector<float> ffn_out(size_t(total_rows) * size_t(kMiniH));
    const ErrCode err = reduce_partials(p, total_rows, ffn_out.data(), opts, stats);
    if (err != E_OK) return err;

    std::vector<float> tmp(kMiniH);
    for (const Span &sp : spans) {
        for (int i = 0; i < sp.count; ++i) {
            float *row = h[size_t(sp.owner)].data() +
                         size_t(sp.pos[size_t(i)]) * size_t(kMiniH);
            const float *src = ffn_out.data() + size_t(sp.base + i) * size_t(kMiniH);
            rmsnorm_row(src, l0.post_ffn_norm.data(), tmp.data(), kMiniH);
            for (int c = 0; c < kMiniH; ++c) row[c] += tmp[size_t(c)];
        }
    }
    return E_OK;
}

ErrCode run_conv_layer(const RankModel *const ranks[3], int li,
                       const std::vector<Span> &spans, int total_rows,
                       std::vector<std::vector<float>> &h, const ForwardOpts &opts,
                       CollectiveStats &stats) {
    const MiniLayer &l0 = ranks[0]->layer[li];
    std::vector<uint16_t> a_op;
    build_norm_input(spans, h, l0.op_norm, kMiniH, a_op);
    std::vector<std::vector<float>> conv_out_partial(3);

    for (int r = 0; r < 3; ++r) {
        const MiniLayer &l = ranks[r]->layer[li];
        const int conv_hi = kMiniConvShard[r];
        std::vector<float> p1;
        gemm_rows(l.conv_in, a_op, total_rows, p1); // [rows, 3*conv_hi] = b, c, x blocks
        std::vector<float> hv(size_t(total_rows) * size_t(conv_hi), 0.0f);
        for (const Span &sp : spans) {
            for (int i = 0; i < sp.count; ++i) {
                const int row = sp.base + i;
                const float *b = p1.data() + size_t(row) * size_t(3 * conv_hi);
                const float *x = b + 2 * conv_hi;
                float *dst = hv.data() + size_t(row) * size_t(conv_hi);
                for (int ch = 0; ch < conv_hi; ++ch) dst[ch] = b[ch] * x[ch];
            }
        }
        std::vector<uint16_t> a_conv(size_t(total_rows) * size_t(conv_hi), 0);
        for (const Span &sp : spans) {
            for (int i = 0; i < sp.count; ++i) {
                const int row = sp.base + i;
                const float *cptr = p1.data() + size_t(row) * size_t(3 * conv_hi) + conv_hi;
                uint16_t *dst = a_conv.data() + size_t(row) * size_t(conv_hi);
                for (int ch = 0; ch < conv_hi; ++ch) {
                    float acc = 0.0f;
                    for (int j = 0; j < 7; ++j) {
                        const int src_row = opts.break_conv_owner_boundary
                                                ? row - 6 + j
                                                : (i - 6 + j >= 0 ? row - 6 + j : -1);
                        if (src_row < 0) continue;
                        if (src_row >= total_rows) continue;
                        // Owner-local mode only reads rows within the owner's span.
                        if (!opts.break_conv_owner_boundary && src_row < sp.base) continue;
                        acc += l.conv_w[size_t(j * conv_hi + ch)] *
                               hv[size_t(src_row) * size_t(conv_hi) + size_t(ch)];
                    }
                    dst[ch] = f32_to_bf16(acc * cptr[ch]);
                }
            }
        }
        gemm_rows(l.conv_out, a_conv, total_rows, conv_out_partial[r]);
    }
    const float *p[3] = {conv_out_partial[0].data(), conv_out_partial[1].data(),
                         conv_out_partial[2].data()};
    std::vector<float> op_out(size_t(total_rows) * size_t(kMiniH));
    const ErrCode err = reduce_partials(p, total_rows, op_out.data(), opts, stats);
    if (err != E_OK) return err;
    return run_post_ffn(ranks, li, spans, total_rows, h, op_out, opts, stats);
}

ErrCode run_attn_layer(const RankModel *const ranks[3], int li,
                       const std::vector<OwnerReq> &reqs, const std::vector<Span> &spans,
                       int total_rows, std::vector<std::vector<float>> &h,
                       const ForwardOpts &opts, CollectiveStats &stats) {
    const MiniLayer &l0 = ranks[0]->layer[li];
    const bool full = (l0.type == LType::Full);
    std::vector<uint16_t> a_op;
    build_norm_input(spans, h, l0.op_norm, kMiniH, a_op);

    std::vector<std::vector<float>> qkvg(3);
    for (int r = 0; r < 3; ++r) {
        const MiniLayer &l = ranks[r]->layer[li];
        gemm_rows(l.qkvg, a_op, total_rows, qkvg[r]);
    }

    std::vector<std::vector<float>> o_partial(3);
    const float scale = 1.0f / std::sqrt(float(kMiniHD));
    for (int r = 0; r < 3; ++r) {
        const MiniLayer &l = ranks[r]->layer[li];
        const int q_heads = kMiniQHeads[r];
        const int q_rows = q_heads * kMiniHD;
        const int qkvg_rows = q_rows + 4 * kMiniHD + q_heads;
        const int q_start = (r == 0) ? 0 : (r == 1 ? 6 : 11);
        std::vector<uint16_t> a_attn(size_t(total_rows) * size_t(q_rows), 0);

        // Precompute K/V for each token row of each owner because keys are owner-local.
        // K is normalized and RoPE'd per KV head; V is raw.
        for (const Span &sp : spans) {
            const OwnerReq &req = reqs[size_t(sp.owner)];
            const int count = sp.count;
            std::vector<float> kbuf(size_t(count) * 2 * kMiniHD, 0.0f);
            std::vector<float> vbuf(size_t(count) * 2 * kMiniHD, 0.0f);
            for (int i = 0; i < count; ++i) {
                const int row = sp.base + i;
                const int pos_tok = sp.pos[size_t(i)];
                const float *base_row = qkvg[r].data() + size_t(row) * size_t(qkvg_rows);
                for (int slot = 0; slot < 2; ++slot) {
                    const float *k_src = base_row + q_rows + slot * kMiniHD;
                    float ktmp[kMiniHD];
                    rmsnorm_row(k_src, l.k_norm.data(), ktmp, kMiniHD);
                    rope_head(ktmp, pos_tok, full);
                    std::memcpy(kbuf.data() + (size_t(i) * 2 + size_t(slot)) * kMiniHD, ktmp,
                                sizeof(ktmp));
                    const float *v_src = base_row + q_rows + 2 * kMiniHD + slot * kMiniHD;
                    std::memcpy(vbuf.data() + (size_t(i) * 2 + size_t(slot)) * kMiniHD, v_src,
                                sizeof(ktmp));
                }
            }
            for (int i = 0; i < count; ++i) {
                const int row = sp.base + i;
                const int qtok = sp.pos[size_t(i)];
                const float *base_row = qkvg[r].data() + size_t(row) * size_t(qkvg_rows);
                for (int h = 0; h < q_heads; ++h) {
                    const int abs_q = q_start + h;
                    const int kv_need = abs_q / (kMiniNH / 4);
                    int slot = -1;
                    for (int s = 0; s < 2; ++s)
                        if (kMiniKvHeads[r][s] == kv_need) slot = s;
                    CHECK(slot >= 0);
                    float qv[kMiniHD];
                    rmsnorm_row(base_row + h * kMiniHD, l.q_norm.data(), qv, kMiniHD);
                    rope_head(qv, qtok, full);
                    const float gate = 1.0f / (1.0f + std::exp(-base_row[q_rows + 4 * kMiniHD + h]));

                    std::vector<float> scores;
                    std::vector<int> key_idx;
                    for (int j = 0; j < count; ++j) {
                        const int ktok = sp.pos[size_t(j)];
                        if (!owner_attention_allows(l.type, qtok, ktok, req.state_len,
                                                    req.question.data()))
                            continue;
                        const float *kj =
                            kbuf.data() + (size_t(j) * 2 + size_t(slot)) * kMiniHD;
                        float d = 0.0f;
                        for (int x = 0; x < kMiniHD; ++x) d += qv[x] * kj[x];
                        scores.push_back(d * scale);
                        key_idx.push_back(j);
                    }
                    if (scores.empty()) return E_SEQUENCE;
                    float mx = -INFINITY;
                    for (float v : scores) mx = std::max(mx, v);
                    float sum = 0.0f;
                    for (float &v : scores) {
                        v = std::exp(v - mx);
                        sum += v;
                    }
                    if (!(sum > 0.0f) || !std::isfinite(sum)) return E_NONFINITE;
                    const float inv = gate / sum;
                    float out[kMiniHD] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (size_t j = 0; j < scores.size(); ++j) {
                        const float w = scores[j] * inv;
                        const float *vj =
                            vbuf.data() + (size_t(key_idx[j]) * 2 + size_t(slot)) * kMiniHD;
                        for (int x = 0; x < kMiniHD; ++x) out[x] += w * vj[x];
                    }
                    uint16_t *dst = a_attn.data() + size_t(row) * size_t(q_rows) + h * kMiniHD;
                    for (int x = 0; x < kMiniHD; ++x) dst[x] = f32_to_bf16(out[x]);
                }
            }
        }
        gemm_rows(l.o_proj, a_attn, total_rows, o_partial[r]);
    }
    const float *p[3] = {o_partial[0].data(), o_partial[1].data(), o_partial[2].data()};
    std::vector<float> op_out(size_t(total_rows) * size_t(kMiniH));
    const ErrCode err = reduce_partials(p, total_rows, op_out.data(), opts, stats);
    if (err != E_OK) return err;
    return run_post_ffn(ranks, li, spans, total_rows, h, op_out, opts, stats);
}

// Run one TP=3 pass over a set of owners (all with ranks healthy unless fault-injected).
struct BatchResult {
    ErrCode err = E_OK;
    std::vector<OwnerOut> out; // indexed by owner index in reqs
    CollectiveStats stats;
};

BatchResult run_batch(const RankModel *const ranks[3], const std::vector<OwnerReq> &reqs,
                      const std::vector<int> &batch, const ForwardOpts &opts) {
    BatchResult res;
    res.out.resize(reqs.size());
    std::vector<int> active;
    for (int u : batch) {
        if (reqs[size_t(u)].pre_cancelled) {
            res.out[size_t(u)].status = E_CANCELLED;
        } else {
            active.push_back(u);
            res.out[size_t(u)].status = E_OK;
        }
    }
    if (active.empty()) return res;

    if (opts.coll.missing_rank) {
        res.err = E_MISSING_RANK;
        return res;
    }

    // Initialize residual stream embeddings for all active owners.
    std::vector<std::vector<float>> h(reqs.size());
    for (int u : active) {
        const OwnerReq &req = reqs[size_t(u)];
        const int T = int(req.tokens.size());
        h[size_t(u)].resize(size_t(T) * size_t(kMiniH));
        for (int t = 0; t < T; ++t) {
            const int tok = req.tokens[size_t(t)];
            for (int c = 0; c < kMiniH; ++c) {
                h[size_t(u)][size_t(t) * size_t(kMiniH) + size_t(c)] =
                    bf16_to_f32(synth_bf16(0xA11CEu, -1, P_EMB, tok, c));
            }
        }
    }

    for (int li = 0; li < kMiniLayers; ++li) {
        if (opts.burst_deadline_layer >= 0 && li >= opts.burst_deadline_layer) {
            res.err = E_DEADLINE;
            return res;
        }
        if (opts.global_cancel_layer >= 0 && li >= opts.global_cancel_layer) {
            res.err = E_CANCELLED;
            return res;
        }
        // Per-owner cancellation/timeout boundaries: remove owner without disturbing others.
        std::vector<int> next_active;
        for (int u : active) {
            const OwnerReq &req = reqs[size_t(u)];
            if (req.timeout_after_layer >= 0 && li >= req.timeout_after_layer) {
                res.out[size_t(u)].status = E_OWNER_TIMEOUT;
            } else if (req.cancel_after_layer >= 0 && li >= req.cancel_after_layer) {
                res.out[size_t(u)].status = E_CANCELLED;
            } else {
                next_active.push_back(u);
            }
        }
        active.swap(next_active);
        if (active.empty()) return res;

        std::vector<Span> spans;
        int total_rows = 0;
        if (!build_layout(reqs, active, li, spans, total_rows)) {
            res.err = E_SEQUENCE;
            return res;
        }
        const ErrCode err = (kTypes[li] == LType::Conv)
                                ? run_conv_layer(ranks, li, spans, total_rows, h, opts, res.stats)
                                : run_attn_layer(ranks, li, reqs, spans, total_rows, h, opts,
                                                 res.stats);
        if (err != E_OK) {
            res.err = err;
            return res;
        }
    }

    for (int u : active) {
        const OwnerReq &req = reqs[size_t(u)];
        const int T = int(req.tokens.size());
        std::vector<int> slots = req.answer_slots;
        std::sort(slots.begin(), slots.end());
        slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
        std::vector<float> logits;
        logits.reserve(slots.size() * kMiniH);
        for (int s : slots) {
            if (s < 0 || s >= T) {
                res.err = E_SEQUENCE;
                return res;
            }
            const float *row = h[size_t(u)].data() + size_t(s) * size_t(kMiniH);
            logits.insert(logits.end(), row, row + kMiniH);
        }
        res.out[size_t(u)].logits = std::move(logits);
    }
    return res;
}

// Greedy owner-aligned batching with M_cap <= 1200 padded rows.
std::vector<std::vector<int>> plan_batches(const std::vector<OwnerReq> &reqs, int cap,
                                           ErrCode &err) {
    std::vector<std::vector<int>> batches;
    std::vector<int> cur;
    int cur_rows = 0;
    err = E_OK;
    for (int u = 0; u < int(reqs.size()); ++u) {
        if (reqs[size_t(u)].pre_cancelled) continue;
        const int T = int(reqs[size_t(u)].tokens.size());
        const int padded = ((T + kMr12 - 1) / kMr12) * kMr12;
        if (padded > cap) {
            err = E_MCAP;
            return {};
        }
        if (cur_rows + padded > cap && !cur.empty()) {
            batches.push_back(cur);
            cur.clear();
            cur_rows = 0;
        }
        cur.push_back(u);
        cur_rows += padded;
    }
    if (!cur.empty()) batches.push_back(cur);
    return batches;
}

ErrCode run_scheduler(const RankModel *const ranks[3], const std::vector<OwnerReq> &reqs,
                      std::vector<std::vector<float>> &caller_out, const ForwardOpts &opts,
                      SchedulerStats &sched_stats) {
    if (opts.reject_before_compute) return E_TIMEOUT;
    ErrCode perr = E_OK;
    auto batches = plan_batches(reqs, kMcapStrips, perr);
    if (perr != E_OK) return perr;
    if (batches.empty()) return E_OK;

    std::vector<OwnerOut> merged;
    merged.resize(reqs.size());
    for (size_t u = 0; u < reqs.size(); ++u) {
        if (reqs[u].pre_cancelled) merged[u].status = E_CANCELLED;
    }
    for (const auto &b : batches) {
        BatchResult br = run_batch(ranks, reqs, b, opts);
        sched_stats.coll.calls += br.stats.calls;
        sched_stats.coll.rows += br.stats.rows;
        ++sched_stats.batch_count;
        if (br.err != E_OK) return br.err; // atomic: no caller outputs committed
        for (int u : b) merged[size_t(u)] = std::move(br.out[size_t(u)]);
    }
    // Commit only on full pass success; failed/cancelled owners keep sentinel output.
    CHECK(caller_out.size() == reqs.size());
    for (size_t u = 0; u < reqs.size(); ++u) {
        if (merged[u].status == E_OK) caller_out[u] = merged[u].logits;
    }
    return E_OK;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
bool all_sentinel(const std::vector<std::vector<float>> &bufs, size_t n, float val) {
    for (const auto &b : bufs) {
        if (b.size() != n) return false;
        for (float x : b)
            if (f32_bits(x) != f32_bits(val)) return false;
    }
    return true;
}

void test_allreduce_faults_and_deadline() {
    const int rows = 3, H = kMiniH;
    std::vector<float> r0(size_t(rows) * H, 1.0f), r1(size_t(rows) * H, 2.0f),
        r2(size_t(rows) * H, 3.0f), out(size_t(rows) * H, 777.0f);
    const float *p[3] = {r0.data(), r1.data(), r2.data()};
    CollectiveStats stats;
    CollectiveOpts co;
    CHECK(allreduce3(p, rows, H, out.data(), co, stats) == E_OK);
    CHECK(out[0] == 6.0f && stats.calls == 1);
    for (size_t i = 0; i < out.size(); ++i) CHECK(out[i] == 6.0f);

    // Missing rank fails closed and leaves output untouched.
    std::vector<float> out2 = out;
    const float *pm[3] = {r0.data(), nullptr, r2.data()};
    co = {};
    co.missing_rank = true;
    CHECK(allreduce3(pm, rows, H, out2.data(), co, stats) == E_MISSING_RANK);
    CHECK(out2 == out);

    // NaN and Inf partials fail closed without committing output.
    r1[7] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> out3 = out;
    co = {};
    CHECK(allreduce3(p, rows, H, out3.data(), co, stats) == E_NONFINITE);
    CHECK(out3 == out);
    r1[7] = std::numeric_limits<float>::infinity();
    CHECK(allreduce3(p, rows, H, out3.data(), co, stats) == E_NONFINITE);
    CHECK(out3 == out);
    r1[7] = 2.0f;

    // Expired deadline fails closed before touching output.
    co = {};
    co.has_deadline = true;
    co.deadline = Clock::now() - std::chrono::milliseconds(1);
    std::vector<float> out4 = out;
    CHECK(allreduce3(p, rows, H, out4.data(), co, stats) == E_TIMEOUT);
    CHECK(out4 == out);

    // Simulated peer that never arrives: bounded by the absolute deadline.
    co = {};
    co.wait_peer = true;
    co.has_deadline = true;
    co.deadline = Clock::now() + std::chrono::milliseconds(6);
    const auto t0 = Clock::now();
    CHECK(allreduce3(p, rows, H, out4.data(), co, stats) == E_TIMEOUT);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0);
    CHECK(elapsed.count() >= 1 && elapsed.count() < 500);
    CHECK(out4 == out);

    // Size/shape validation.
    co = {};
    CHECK(allreduce3(p, 0, H, out.data(), co, stats) == E_BAD_RANK);

    // Arrival order is not canonical; fixed rank order is stable across permutations.
    std::vector<float> canon(size_t(rows) * H);
    std::vector<float> canon2(size_t(rows) * H);
    co = {};
    r0[0] = 0x1p60f;
    r1[0] = -0x1p60f;
    r2[0] = 1.0f;
    CHECK(allreduce3(p, rows, H, canon.data(), co, stats) == E_OK);
    CHECK(allreduce3(p, rows, H, canon2.data(), co, stats) == E_OK);
    CHECK(canon == canon2);
    CHECK(canon[0] == 1.0f);
    co.use_arrival_order = true;
    co.arrival[0] = 2;
    co.arrival[1] = 1;
    co.arrival[2] = 0;
    std::vector<float> arrival(size_t(rows) * H);
    CHECK(allreduce3(p, rows, H, arrival.data(), co, stats) == E_OK);
    CHECK(arrival[0] == 0.0f);
    std::printf("  allreduce faults: missing/NaN/Inf/expired/peer-timeout fail closed, "
                "arrival-order=%g vs canonical=%g\n",
                arrival[0], canon[0]);
}

void run_and_collect(const RankModel *const ranks[3], const std::vector<OwnerReq> &owners,
                     const ForwardOpts &opts, std::vector<std::vector<float>> &out,
                     SchedulerStats &stats) {
    out.assign(owners.size(), {});
    for (size_t u = 0; u < owners.size(); ++u) {
        out[u].assign(size_t(owners[u].answer_slots.size()) * kMiniH, -1234.5f);
    }
    const ErrCode err = run_scheduler(ranks, owners, out, opts, stats);
    CHECK(err == E_OK);
}

void test_seven_owner_burst(const RankModel *const ranks[3]) {
    const int lens[7] = {9, 10, 11, 12, 13, 14, 15};
    std::vector<OwnerReq> owners;
    for (int u = 0; u < 7; ++u) owners.push_back(make_owner(uint32_t(900 + u), lens[u]));

    // Admission math at the real T=145 / T=179 sizes (no heavy compute).
    {
        int rows145 = 7 * (((145 + kMr12 - 1) / kMr12) * kMr12);
        int rows179 = 7 * (((179 + kMr12 - 1) / kMr12) * kMr12);
        CHECK(rows145 == 1092 && rows145 <= kMcapStrips);
        CHECK(rows179 == 1260 && rows179 > kMcapStrips);
        std::vector<OwnerReq> big;
        for (int u = 0; u < 7; ++u) {
            OwnerReq o;
            o.tokens.assign(179, 1);
            o.state_len = 175;
            o.question.assign(179, -1);
            o.answer_slots = {176, 178};
            big.push_back(o);
        }
        ErrCode perr = E_OK;
        auto batches = plan_batches(big, kMcapStrips, perr);
        CHECK(perr == E_OK && batches.size() == 2);
        CHECK(batches[0].size() == 6 && batches[1].size() == 1);
    }

    // Solo TP=3 baseline for each owner (48 reductions each, 336 total).
    std::vector<std::vector<std::vector<float>>> solo_out(7);
    SchedulerStats solo_stats;
    for (int u = 0; u < 7; ++u) {
        std::vector<OwnerReq> one = {owners[size_t(u)]};
        ForwardOpts opts;
        SchedulerStats st;
        run_and_collect(ranks, one, opts, solo_out[size_t(u)], st);
        CHECK(st.coll.calls == 48);
        CHECK(st.batch_count == 1);
        solo_stats.coll.calls += st.coll.calls;
        solo_stats.coll.rows += st.coll.rows;
    }
    CHECK(solo_stats.coll.calls == 7 * 48);

    // 7-owner block-diagonal burst: one pass, 48 shared reductions, bit-exact vs solo.
    std::vector<std::vector<float>> burst_out;
    ForwardOpts opts;
    SchedulerStats burst_stats;
    run_and_collect(ranks, owners, opts, burst_out, burst_stats);
    CHECK(burst_stats.batch_count == 1);
    CHECK(burst_stats.coll.calls == 48);
    CHECK(burst_stats.coll.calls < solo_stats.coll.calls);
    for (int u = 0; u < 7; ++u) {
        CHECK(burst_out[size_t(u)] == solo_out[size_t(u)][0]);
        CHECK(burst_out[size_t(u)].size() == owners[size_t(u)].answer_slots.size() * kMiniH);
    }
    std::printf("  7-owner burst: 48 shared reductions vs %d solo, all 7 owners 0-bit identical\n",
                solo_stats.coll.calls);

    // 42 ordered cross-owner mutation checks: mutating owner u must not change any v != u.
    int mutations = 0;
    for (int u = 0; u < 7; ++u) {
        for (int v = 0; v < 7; ++v) {
            if (u == v) continue;
            std::vector<OwnerReq> mut = owners;
            mut[size_t(u)].tokens[0] ^= 3;
            // Also perturb per-owner state boundary/question labels and length on some cases.
            if ((u + v) % 3 == 0) {
                mut[size_t(u)].state_len = std::max(1, mut[size_t(u)].state_len - 1);
            }
            if ((u + v) % 5 == 0) {
                mut[size_t(u)].tokens.push_back(777 + u);
                mut[size_t(u)].question.push_back(2);
                mut[size_t(u)].answer_slots = {int(mut[size_t(u)].tokens.size()) - 4,
                                               int(mut[size_t(u)].tokens.size()) - 1};
            }
            std::vector<std::vector<float>> mut_out;
            SchedulerStats st;
            run_and_collect(ranks, mut, opts, mut_out, st);
            CHECK(st.coll.calls == 48);
            CHECK(mut_out[size_t(v)] == burst_out[size_t(v)]);
            ++mutations;
        }
    }
    CHECK(mutations == 42);

    // Negative control: breaking the conv owner boundary lets the mutation leak, proving
    // the isolation test can catch cross-owner leakage.
    {
        std::vector<OwnerReq> mut = owners;
        mut[1].tokens[0] ^= 3;
        ForwardOpts broken;
        broken.break_conv_owner_boundary = true;
        std::vector<std::vector<float>> a, b;
        SchedulerStats st;
        run_and_collect(ranks, owners, broken, a, st);
        run_and_collect(ranks, mut, broken, b, st);
        bool leaked = false;
        for (int v = 0; v < 7; ++v) {
            if (v == 1) continue;
            if (a[size_t(v)] != b[size_t(v)]) leaked = true;
        }
        CHECK(leaked);
    }
    std::printf("  7-owner isolation: 42/42 ordered mutations 0-bit victim isolation, negative control "
                "leaks\n");
}

void test_burst_faults_and_timeouts(const RankModel *const ranks[3]) {
    const int lens[7] = {9, 10, 11, 12, 13, 14, 15};
    std::vector<OwnerReq> owners;
    for (int u = 0; u < 7; ++u) owners.push_back(make_owner(uint32_t(900 + u), lens[u]));
    const size_t out_sz = owners[0].answer_slots.size() * kMiniH;

    // Reference burst output.
    std::vector<std::vector<float>> ref;
    SchedulerStats ref_stats;
    run_and_collect(ranks, owners, ForwardOpts{}, ref, ref_stats);

    // Rank fault at first, middle, and last reduction: fail closed, output untouched.
    for (int fault_at : {0, 23, 47}) {
        std::vector<std::vector<float>> out(owners.size(), std::vector<float>(out_sz, 4242.5f));
        ForwardOpts opts;
        opts.fault_collective = fault_at;
        opts.fault_code = (fault_at == 23) ? E_NONFINITE : E_MISSING_RANK;
        SchedulerStats st;
        const ErrCode err = run_scheduler(ranks, owners, out, opts, st);
        CHECK(err == (fault_at == 23 ? E_NONFINITE : E_MISSING_RANK));
        CHECK(all_sentinel(out, out_sz, 4242.5f));
        CHECK(st.coll.calls == fault_at);
        CHECK(st.coll.calls <= 48);
    }

    // Missing rank before any work: no collectives, no output commit.
    {
        std::vector<std::vector<float>> out(owners.size(), std::vector<float>(out_sz, 4242.5f));
        ForwardOpts opts;
        opts.coll.missing_rank = true;
        SchedulerStats st;
        CHECK(run_scheduler(ranks, owners, out, opts, st) == E_MISSING_RANK);
        CHECK(st.coll.calls == 0);
        CHECK(all_sentinel(out, out_sz, 4242.5f));
    }

    // Whole-burst deadline exceeded mid-forward: bounded layer progress, atomic fail.
    for (int limit : {0, 5, 23}) {
        std::vector<std::vector<float>> out(owners.size(), std::vector<float>(out_sz, 4242.5f));
        ForwardOpts opts;
        opts.burst_deadline_layer = limit;
        SchedulerStats st;
        CHECK(run_scheduler(ranks, owners, out, opts, st) == E_DEADLINE);
        CHECK(all_sentinel(out, out_sz, 4242.5f));
        CHECK(st.coll.calls <= 2 * limit);
    }

    // Global cancellation mid-forward leaves no partial commit.
    {
        std::vector<std::vector<float>> out(owners.size(), std::vector<float>(out_sz, 4242.5f));
        ForwardOpts opts;
        opts.global_cancel_layer = 10;
        SchedulerStats st;
        CHECK(run_scheduler(ranks, owners, out, opts, st) == E_CANCELLED);
        CHECK(st.coll.calls == 20);
        CHECK(all_sentinel(out, out_sz, 4242.5f));
    }

    // Pre-gate admission rejection: zero compute, zero collectives, no commit.
    {
        std::vector<std::vector<float>> out(owners.size(), std::vector<float>(out_sz, 4242.5f));
        ForwardOpts opts;
        opts.reject_before_compute = true;
        SchedulerStats st;
        CHECK(run_scheduler(ranks, owners, out, opts, st) == E_TIMEOUT);
        CHECK(st.coll.calls == 0);
        CHECK(all_sentinel(out, out_sz, 4242.5f));
    }

    // Real-time peer timeout injected at collective 0 is bounded and fails closed.
    {
        std::vector<std::vector<float>> out(owners.size(), std::vector<float>(out_sz, 4242.5f));
        ForwardOpts opts;
        opts.coll.wait_peer = true;
        opts.coll.has_deadline = true;
        opts.coll.deadline = Clock::now() + std::chrono::milliseconds(5);
        SchedulerStats st;
        const auto t0 = Clock::now();
        CHECK(run_scheduler(ranks, owners, out, opts, st) == E_TIMEOUT);
        const auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
        CHECK(ms >= 1 && ms < 500);
        CHECK(st.coll.calls == 0);
        CHECK(all_sentinel(out, out_sz, 4242.5f));
    }

    // Per-owner cancellation/timeout isolation: failed owner untouched, other 6 bit-exact.
    for (int mode = 0; mode < 3; ++mode) {
        std::vector<OwnerReq> req = owners;
        if (mode == 0) req[2].pre_cancelled = true;
        if (mode == 1) req[2].cancel_after_layer = 7;
        if (mode == 2) req[2].timeout_after_layer = 22;
        std::vector<std::vector<float>> out(req.size(), std::vector<float>(out_sz, 4242.5f));
        SchedulerStats st;
        CHECK(run_scheduler(ranks, req, out, ForwardOpts{}, st) == E_OK);
        CHECK(st.coll.calls == 48);
        CHECK(all_sentinel(std::vector<std::vector<float>>{out[2]}, out_sz, 4242.5f));
        for (int v = 0; v < 7; ++v) {
            if (v == 2) continue;
            CHECK(out[size_t(v)] == ref[size_t(v)]);
        }
    }
    std::printf("  faults/timeouts: rank/NaN/deadline/cancel fail closed with zero partial commits; "
                "per-owner isolation OK\n");
}

} // namespace

int main() {
    const RankModel ranks_arr[3] = {build_rank_model(0, 0x5EEDu), build_rank_model(1, 0x5EEDu),
                                    build_rank_model(2, 0x5EEDu)};
    const RankModel *ranks[3] = {&ranks_arr[0], &ranks_arr[1], &ranks_arr[2]};
    test_allreduce_faults_and_deadline();
    test_seven_owner_burst(ranks);
    test_burst_faults_and_timeouts(ranks);
    std::printf("test_tp3_fault_burst: ok\n");
    return 0;
}
