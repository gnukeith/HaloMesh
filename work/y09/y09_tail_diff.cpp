// y09_tail_diff.cpp -- CPU execution differential for the Y09 live-row DSpine2 tail.
//
// Mirrors the reference-v8 host algorithms and the structural arithmetic of the
// tail device kernels at a reduced geometry, on three simulated ranks. It never
// touches HIP, RDMA, the engine source, model weights or the network. It runs the
// tail twice -- the original full-bs shape and the Y09 live-row shape -- on
// identical inputs and requires bit-identical tokens, probabilities, sparse Q
// rows, active masks, statuses and RNG draw sequences.
//
// build: g++ -O2 -std=c++20 -Wall -Wextra -fno-fast-math -ffp-contract=off
//            y09_tail_diff.cpp -o y09_tail_diff
// run:   taskset -c 1 ./y09_tail_diff          (summary; failures only)
//        taskset -c 1 ./y09_tail_diff -v       (name every check, for review)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

// The shipped plan header itself, not a copy: the differential has to exercise
// the same RowPlan/make_plan/target_mask/plan_digest the patch adds to the engine.
#include "b/kernels/runtime/src/dspine2_tail_live.hpp"

namespace {

// ============================================================ real geometry
// reference-v8/kernels/runtime/src/runtime_internal.hpp, collectives.cpp,
// transport/src/rdma_fabric.cpp, hip/dense.hip. Used for byte/FLOP accounting and
// for the mode-selection thresholds, which are byte thresholds in real units.
namespace real {
constexpr int kHidden = 5120;
constexpr uint32_t kBlock = 8;
constexpr uint32_t kSlots = 16;
constexpr uint32_t kPass1TopK = 1024;
constexpr uint32_t kTailInter = 5120;
constexpr size_t kModeBytes = 65536;  // kPrefillModeBytes / bf16_mode
constexpr uint32_t kInlineMax = 96;   // HM_RDMA_INLINE_MAX_BYTES
constexpr int kVocab = 129280;        // kVocab
constexpr size_t kMaxScores = 16384;  // kDspine2MaxScores
}  // namespace real

// ============================================================ shim geometry
constexpr int H = 64;      // kHidden
constexpr int INTER = 96;  // kDspine2TailInter
constexpr int SHARD = 32;  // per-rank inter / head extent
constexpr int KCAND = 16;  // kDspine2Pass1TopK
constexpr int VOCAB = 96;  // kVocab
constexpr int BLOCK = 8;   // kDspine2Block
constexpr int SLOTS = 16;  // kDspine2Slots
constexpr int RANKS = 3;   // HM_RDMA_WORLD_SIZE

enum Status : uint32_t { OK = 0, E_INVALID = 1, E_PROTOCOL = 2, E_HIP = 3, E_CAPACITY = 4 };

// ============================================================ bf16 / rounding
inline float expand(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
inline uint16_t bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0)
        return uint16_t((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}
inline uint16_t rne_scalar(float v) { return bf16(v); }  // rdma_fabric.cpp:1839
inline uint16_t rne_vector(float v) {                   // reduce3.hpp pack_rne
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t top = bits >> 16;
    const uint32_t bias = 0x7fffu + (top & 1u);
    const uint32_t rounded = (bits + bias) >> 16;
    const bool nan = (bits & 0x7fffffffu) > 0x7f800000u;
    return uint16_t(nan ? (top | 0x40u) : rounded);
}
inline float rank_add(float a, float b) { return a != a ? a + a : a + b; }  // reduce3.hpp

// ============================================================ rng / sampler
inline uint64_t mix64(uint64_t x) {  // dspine2.cpp:24
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}
struct Rng {  // math.cpp:191,197
    uint64_t state;
    explicit Rng(uint64_t s) : state(s ? s : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() { return double(next() >> 11) * 0x1.0p-53; }
};
// math.cpp:428 build_distribution, temperature > 0 with no top_k / top_p cut.
void build_distribution(const float *logits, int n, float temperature, std::vector<double> &probs) {
    probs.assign(size_t(n > 0 ? n : 0), 0.0);
    if (n <= 0) return;
    if (!(temperature > 0.f)) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n; ++i)
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        probs[size_t(best)] = 1.0;
        return;
    }
    const double inv_t = 1.0 / double(std::max(temperature, 1e-5f));
    double maxv = double(logits[0]) * inv_t;
    for (int i = 1; i < n; ++i) {
        const double v = double(logits[i]) * inv_t;
        if (v > maxv) maxv = v;
    }
    for (int i = 0; i < n; ++i) probs[size_t(i)] = std::exp(double(logits[i]) * inv_t - maxv);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += probs[size_t(i)];
    if (!(sum > 0.0)) {
        int best = 0;
        for (int i = 1; i < n; ++i)
            if (double(logits[i]) * inv_t > double(logits[best]) * inv_t) best = i;
        probs.assign(size_t(n), 0.0);
        probs[size_t(best)] = 1.0;
        return;
    }
    const double inv_sum = 1.0 / sum;
    for (int i = 0; i < n; ++i) probs[size_t(i)] *= inv_sum;
}
uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng) {  // math.cpp:674
    double total = 0.0;
    for (double p : probs) total += p;
    if (!(total > 0.0)) return 0;
    const double u = rng.uniform01() * total;
    double acc = 0.0;
    uint32_t last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) last = uint32_t(i);
        acc += probs[i];
        if (u < acc) return uint32_t(i);
    }
    return last;
}

// ============================================================ device mirrors
float butterfly32(float v[32]) {  // hip/wave.hpp sum_wave == dense.hip shfl_xor tree
    for (int mask = 16; mask; mask >>= 1)
        for (int l = 0; l < 32; ++l) v[l] += v[l ^ mask];
    return v[0];
}
inline float dense_sum(const float acc[4]) { return (acc[0] + acc[1]) + (acc[2] + acc[3]); }

// Mirror of hip/dense.hip dense_rows<M>: each batch row owns its own four FMA
// chains, the weight group order depends only on the output column and the lane,
// and the tail is dense_sum + butterfly. `positional` is the negative control
// that makes the result depend on the row's position in the batch.
void gemm_rows(const uint16_t *x, int m, const uint16_t *wt, int n, int k, float *y,
               bool positional) {
    const int groups = k / 8;
    for (int out = 0; out < n; ++out) {
        for (int r = 0; r < m; ++r) {
            float lane[32] = {};
            for (int l = 0; l < 32; ++l) {
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                for (int step = l; step < groups; step += 32) {
                    const int group = step;  // shift == 0 for k < 2048
                    for (int j = 0; j < 8; ++j)
                        acc[j % 4] = std::fmaf(expand(wt[size_t(out) * k + group * 8 + j]),
                                               expand(x[size_t(r) * k + group * 8 + j]), acc[j % 4]);
                }
                lane[l] = dense_sum(acc);
            }
            float v = butterfly32(lane);
            // 2% per row: large enough to survive the BF16 rounding of the
            // down_proj AllReduce, which resolves about 0.4%.
            if (positional) v *= (1.0f + 0.02f * float(r));
            y[size_t(r) * n + out] = v;
        }
    }
}

// Mirror of k_dspine2_tail_step_act: one block per row, row-local only.
Status step_act(const uint16_t *gu_e, const uint32_t *prev_tok, const uint32_t *row_map, int rows,
                const uint16_t *gh_all, const uint16_t *uh_all, uint32_t slot, int local_inter,
                uint16_t *act_out, uint32_t vocab) {
    for (int r = 0; r < rows; ++r) {
        const unsigned b = row_map[r];
        const uint32_t tok = prev_tok[b];
        if (tok >= vocab) return E_INVALID;
        const uint16_t *ge = gu_e + size_t(tok) * (2u * local_inter);
        const uint16_t *ue = ge + local_inter;
        const size_t h_off = (size_t(b) * (BLOCK - 1) + slot) * local_inter;
        const uint16_t *gh = gh_all + h_off;
        const uint16_t *uh = uh_all + h_off;
        uint16_t *dst = act_out + size_t(r) * local_inter;
        for (int c = 0; c < local_inter; ++c) {
            const float g = expand(bf16(expand(gh[c]) + expand(ge[c])));
            const float u = expand(bf16(expand(uh[c]) + expand(ue[c])));
            dst[c] = bf16((g / (1.f + std::exp(-g))) * u);
        }
    }
    return OK;
}

// Mirror of k_dspine2_tail_rms_align: one block per row, block-local reduction.
void rms_align(const uint16_t *h_base, const uint16_t *down_out, float tail_scale1,
               const float *rms_all, const uint32_t *row_map, int rows, uint32_t slot,
               uint16_t *h_corr_out) {
    for (int r = 0; r < rows; ++r) {
        const unsigned b = row_map[r];
        const uint16_t *hb = h_base + (size_t(b) * BLOCK + slot) * H;
        const uint16_t *dn = down_out + size_t(r) * H;
        uint16_t *dst = h_corr_out + size_t(r) * H;
        float lane[32] = {};
        for (int t = 0; t < 256; ++t) {
            float ss = 0.f;
            for (int d = t; d < H; d += 256) {
                const uint16_t mm = bf16(expand(hb[d]) + tail_scale1 * expand(dn[d]));
                dst[d] = mm;
                ss = std::fmaf(expand(mm), expand(mm), ss);
            }
            lane[t % 32] += ss;
        }
        const float rms_corr = std::sqrt(std::fmax(butterfly32(lane) / float(H), 1e-8f));
        const float scale = rms_all[size_t(b) * (BLOCK - 1) + (slot - 1)] / rms_corr;
        for (int d = 0; d < H; ++d) dst[d] = bf16(expand(dst[d]) * scale);
    }
}

// Mirror of k_dspine2_cand_score_shard_compact. Entries carry the candidate's
// shard-local column, so a rank only scores what it owns and leaves the rest of
// its tx buffer at the host-written value.
void score_shard_compact(const uint16_t *head, const uint16_t *h_corr, const uint32_t *entries,
                         uint32_t entry_count, uint32_t head_off, uint32_t head_rows, float *scores_out) {
    for (uint32_t idx = 0; idx < entry_count; ++idx) {
        const uint32_t entry = entries[idx];
        const uint32_t col = entry & 0xffffu;
        const uint32_t c = (entry >> 16) & 0x3ffu;
        const uint32_t b = (entry >> 26) & 0xfu;
        if (col >= head_rows || c >= uint32_t(KCAND)) continue;
        float lane[32] = {};
        for (int l = 0; l < 32; ++l) {
            float acc = 0.f;
            for (int d = l; d < H; d += 32)
                acc = std::fmaf(expand(head[size_t(head_off + col) * H + d]),
                                expand(h_corr[size_t(b) * H + d]), acc);
            lane[l] = acc;
        }
        scores_out[size_t(b) * KCAND + c] = butterfly32(lane);
    }
}

// ============================================================ collectives
void reduce3_f32(const float *a, const float *b, const float *c, float *out, size_t n,
                 bool misassociate) {
    for (size_t i = 0; i < n; ++i)
        out[i] = misassociate ? rank_add(a[i], rank_add(b[i], c[i]))
                              : rank_add(rank_add(a[i], b[i]), c[i]);
}
void reduce3_to_bf16(const float *a, const float *b, const float *c, uint16_t *out, size_t n,
                     bool vector_rne, bool misassociate) {
    for (size_t i = 0; i < n; ++i) {
        const float s = misassociate ? rank_add(a[i], rank_add(b[i], c[i]))
                                     : rank_add(rank_add(a[i], b[i]), c[i]);
        out[i] = vector_rne ? rne_vector(s) : rne_scalar(s);
    }
}

// ============================================================ host tail logic
struct SparseQ {
    uint32_t count = 0;
    uint32_t ids[KCAND] = {};
    double probs[KCAND] = {};
};
struct Seq {
    uint32_t seq_id = 0, emitted = 0;
    float temperature = 1.0f;
    uint64_t seed = 0;
    std::vector<SparseQ> pending_q_sparse;
    uint32_t pending_drafts[BLOCK] = {};
    uint32_t pending_draft_count = 0;
    bool pending_q_deterministic = true;
};

Status select_token(Seq &seq, const uint32_t *cand_ids, const float *cand_scores, uint32_t k_cand,
                    bool greedy, uint64_t step_id, uint32_t depth, SparseQ *out_sparse,
                    uint32_t *out_tok, double *out_prob, uint64_t *draws) {  // dspine2.cpp:323
    if (!k_cand || !out_tok) return E_INVALID;
    if (greedy) {
        uint32_t best_id = UINT32_MAX;
        float best_v = -INFINITY;
        for (uint32_t i = 0; i < k_cand; ++i) {
            if (cand_ids[i] >= uint32_t(VOCAB) || !std::isfinite(cand_scores[i])) continue;
            if (best_id == UINT32_MAX || cand_scores[i] > best_v ||
                (cand_scores[i] == best_v && cand_ids[i] < best_id)) {
                best_v = cand_scores[i];
                best_id = cand_ids[i];
            }
        }
        if (best_id >= uint32_t(VOCAB)) return E_HIP;
        if (out_prob) {
            double denom = 0.0;
            for (uint32_t i = 0; i < k_cand; ++i) {
                if (cand_ids[i] >= uint32_t(VOCAB) || !std::isfinite(cand_scores[i])) continue;
                denom += std::exp(double(cand_scores[i]) - double(best_v));
            }
            *out_prob = (denom >= 1.0 && std::isfinite(denom)) ? (1.0 / denom) : 0.0;
        }
        *out_tok = best_id;
        return OK;
    }
    uint32_t valid_ids[KCAND];
    float valid_scores[KCAND];
    uint32_t valid_n = 0;
    for (uint32_t i = 0; i < k_cand; ++i) {
        if (cand_ids[i] >= uint32_t(VOCAB) || !std::isfinite(cand_scores[i])) continue;
        valid_ids[valid_n] = cand_ids[i];
        valid_scores[valid_n] = cand_scores[i];
        ++valid_n;
    }
    if (!valid_n) return E_HIP;
    std::vector<double> probs;
    build_distribution(valid_scores, int(valid_n), seq.temperature, probs);
    if (probs.size() != valid_n) return E_HIP;
    if (out_sparse) {
        out_sparse->count = valid_n;
        for (uint32_t i = 0; i < valid_n; ++i) {
            out_sparse->ids[i] = valid_ids[i];
            out_sparse->probs[i] = probs[i];
        }
    }
    Rng rng(mix64(seq.seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(seq.seq_id) << 32) ^
                  (seq.emitted * 131u + 1000u + depth)));
    const uint32_t idx = sample_distribution(probs, rng);
    if (draws) *draws = rng.state;
    if (idx >= valid_n || !(probs[idx] > 0.0)) return E_HIP;
    if (out_prob) *out_prob = probs[idx];
    *out_tok = valid_ids[idx];
    return OK;
}

void update_greedy_active(uint32_t bs, const uint32_t *count, uint32_t j, const double *step_probs,
                          double min_cum_prob, double *cum_prob, uint32_t &active_mask) {
    for (uint32_t b = 0; b < bs; ++b) {  // dspine2.cpp:426
        if (!(active_mask & (1u << b))) continue;
        if (j >= count[b]) { active_mask &= ~(1u << b); continue; }
        cum_prob[b] *= step_probs[b];
        if (j + 1u >= count[b] || (min_cum_prob > 0.0 && cum_prob[b] < min_cum_prob))
            active_mask &= ~(1u << b);
    }
}

double stream_min_cum_prob(double base, uint32_t active_streams) {  // dspine2.cpp:441
    if (!(base > 0.0) || !std::isfinite(base)) return 0.0;
    const double clamped = std::min(base, 1.0);
    if (active_streams <= 1u) return clamped;
    constexpr double kAlphaIntra = 0.5303;
    constexpr int kExperts = 384, kTopK = 6, kLayers = 40;
    constexpr double kSharedEq = 14505089344.0 / (double(kLayers) * 18800640.0);
    constexpr double kStepP = (double(kTopK) * (1.0 - kAlphaIntra)) / double(kExperts);
    auto u_batch = [&](uint32_t s, double mm) {
        const double u_seq = double(kExperts) -
                             (double(kExperts) - double(kTopK)) * std::pow(1.0 - kStepP, mm - 1.0);
        return double(kExperts) * (1.0 - std::pow(1.0 - u_seq / double(kExperts), double(s)));
    };
    auto theta = [&](uint32_t s) {
        const double u1 = u_batch(s, 4.0), u2 = u_batch(s, 5.0);
        return (u2 - u1) / (kSharedEq + u2);
    };
    const double t1 = theta(1u);
    double best = t1;
    const uint32_t lim = std::min<uint32_t>(active_streams, real::kSlots);
    for (uint32_t s = 2u; s <= lim; ++s) best = std::max(best, theta(s));
    return std::min(1.0, clamped * (best / t1));
}

Status pass1_prefix_lengths(uint32_t bs, const uint32_t *count, Seq *seqs, const uint32_t *merged_ids,
                            const float *merged_vals, uint32_t k_cand, double min_cum_prob,
                            uint8_t *out_k) {  // dspine2.cpp:382
    for (uint32_t b = 0; b < bs; ++b) {
        const uint32_t max_k = count[b];
        if (!max_k || max_k > uint32_t(BLOCK)) return E_INVALID;
        if (!(min_cum_prob > 0.0) || max_k <= 1u) { out_k[b] = uint8_t(max_k); continue; }
        double cum = 1.0;
        uint32_t chosen = 1u;
        for (uint32_t j = 0; j < max_k; ++j) {
            const size_t off = (size_t(b) * BLOCK + j) * k_cand;
            float valid_scores[KCAND];
            uint32_t valid_n = 0;
            for (uint32_t i = 0; i < k_cand; ++i) {
                if (merged_ids[off + i] >= uint32_t(VOCAB) || !std::isfinite(merged_vals[off + i]))
                    continue;
                valid_scores[valid_n++] = merged_vals[off + i];
            }
            if (!valid_n) return E_HIP;
            std::vector<double> probs;
            build_distribution(valid_scores, int(valid_n), seqs[b].temperature, probs);
            if (probs.size() != valid_n) return E_HIP;
            double max_p = 0.0;
            for (uint32_t i = 0; i < valid_n; ++i)
                if (probs[i] > max_p) max_p = probs[i];
            if (!(max_p > 0.0 && std::isfinite(max_p))) return E_HIP;
            chosen = j + 1u;
            cum *= max_p;
            if (cum < min_cum_prob) break;
        }
        out_k[b] = uint8_t(chosen);
    }
    return OK;
}

// ============================================================ world
struct World {
    std::vector<uint16_t> gu_e, down_w, head, h_base, gu_h;
    std::vector<float> rms, merged_vals;
    std::vector<uint32_t> merged_ids;
    float ctrl_tail_scale1 = 0.5f;
    uint32_t head_off[RANKS] = {0, 32, 64};
    uint32_t head_rows[RANKS] = {32, 32, 32};
    uint32_t inter_off[RANKS] = {0, 32, 64};
    uint32_t inter_rows[RANKS] = {32, 32, 32};
};
uint64_t lcg(uint64_t &s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return s >> 17;
}
// Well-conditioned bf16 weights in [-1, 1). Raw 16-bit patterns would put inf and
// NaN into the activations and turn every score into a non-finite value, which
// select_token correctly rejects -- that would make the differential vacuous.
uint16_t rand_bf16(uint64_t &s) { return bf16(float(int(lcg(s) % 2001) - 1000) / 1000.f); }
World make_world(uint64_t seed) {
    World w;
    w.gu_e.resize(size_t(VOCAB) * 2 * INTER);
    w.down_w.resize(size_t(H) * INTER);
    w.head.resize(size_t(VOCAB) * H);
    w.h_base.resize(size_t(SLOTS) * BLOCK * H);
    w.rms.resize(size_t(SLOTS) * (BLOCK - 1));
    w.gu_h.resize(size_t(SLOTS) * (BLOCK - 1) * INTER);
    w.merged_ids.resize(size_t(SLOTS) * BLOCK * KCAND);
    w.merged_vals.resize(size_t(SLOTS) * BLOCK * KCAND);
    for (auto &v : w.gu_e) v = rand_bf16(seed);
    for (auto &v : w.down_w) v = rand_bf16(seed);
    for (auto &v : w.head) v = rand_bf16(seed);
    for (auto &v : w.h_base) v = rand_bf16(seed);
    for (auto &v : w.gu_h) v = rand_bf16(seed);
    for (auto &v : w.rms) v = 0.5f + float(lcg(seed) % 1000) / 1000.f;
    for (size_t i = 0; i < w.merged_ids.size(); ++i) {
        w.merged_ids[i] = uint32_t(lcg(seed) % VOCAB);
        // Peaked Pass-1 logits so the greedy cum-prob threshold is a real
        // decision instead of an unconditional stop at depth 1.
        w.merged_vals[i] = float(int(lcg(seed) % 2001) - 1000) / 100.f;
    }
    return w;
}

// ============================================================ plan (Y09 header)
// Used straight from the shipped header above. Its mirrored constants are bound to
// the real geometry used for accounting, exactly as dspine2.cpp binds them to the
// engine, so a drift in either file fails this build instead of resizing a step.
using hmrt::dspine2_tail::RowPlan;
using hmrt::dspine2_tail::full_mask;
using hmrt::dspine2_tail::make_plan;
using hmrt::dspine2_tail::plan_digest;
using hmrt::dspine2_tail::target_mask;
static_assert(hmrt::dspine2_tail::kBlock == real::kBlock);
static_assert(hmrt::dspine2_tail::kSlots == real::kSlots);
static_assert(hmrt::dspine2_tail::kPass1TopK == real::kPass1TopK);
static_assert(hmrt::dspine2_tail::kHidden == uint32_t(real::kHidden));
static_assert(hmrt::dspine2_tail::kVocab == uint32_t(real::kVocab));
static_assert(hmrt::dspine2_tail::kInlineMax == real::kInlineMax);
static_assert(hmrt::dspine2_tail::kScoreStageFloats == real::kMaxScores);
static_assert(hmrt::dspine2_tail::kSlots * hmrt::dspine2_tail::kPass1TopK ==
              real::kMaxScores);
// RowPlan is sized by the header's kSlots/kBlock while the shim indexes it with
// SLOTS/BLOCK. If those ever diverge the shim would run out of bounds, so bind them.
static_assert(uint32_t(SLOTS) == hmrt::dspine2_tail::kSlots);
static_assert(uint32_t(BLOCK) == hmrt::dspine2_tail::kBlock);

// ============================================================ counters
struct Work {
    uint64_t gemm_rows = 0, gemm_flops = 0;
    uint64_t down_ar_in_bytes = 0, down_ar_out_bytes = 0, score_ar_bytes = 0;
    uint64_t step_act_blocks = 0, rms_blocks = 0;
    uint64_t id_stage_bytes = 0, score_entries = 0, score_flops = 0;
    uint64_t rounds = 0, agree_rounds = 0, row_map_loads = 0;
    uint64_t invalid_fixups = 0;       // rejection fixups on rows still live at this step
    uint64_t invalid_fixups_dead = 0;  // ... on rows the plan dropped (original arm only)
};
struct TailResult {
    Status status = OK;
    uint32_t toks[SLOTS][BLOCK] = {};
    uint32_t depth[SLOTS] = {};
    double step_prob[SLOTS][BLOCK] = {};
    uint32_t mask_hist[BLOCK] = {};
    uint64_t draws[SLOTS][BLOCK] = {};
    SparseQ q[SLOTS][BLOCK] = {};
    uint64_t score_digest = 14695981039346656037ULL;  // FNV-1a over every reduced score
    Work work;
};

struct Config {
    bool greedy = true;
    double base_min_cum_prob = 0.0;
    uint64_t step = 7;
    uint32_t active_streams = 8;
    bool live_rows = false;
    bool mis_map = false;
    bool positional_gemm = false;
    bool vector_rne = false;
    bool misassociate_score = false;
    bool misassociate_down = false;
    bool poison_dead = false;
    bool peer_plan_diverges = false;
    int peer_error_rank = -1;
};

// ============================================================ the tail driver
TailResult run_tail(const World &w, const uint32_t *count, uint32_t bs, Config cfg) {
    TailResult res;
    Seq seqs[SLOTS];
    for (uint32_t b = 0; b < bs; ++b) {
        seqs[b].seq_id = b + 1;
        seqs[b].emitted = 3;
        seqs[b].temperature = 0.8f;
        seqs[b].seed = 0x1234 + b;
    }
    const uint32_t k_cand = KCAND;

    uint8_t target_k[SLOTS] = {};
    for (uint32_t b = 0; b < bs; ++b) target_k[b] = uint8_t(count[b]);
    const double min_cum_prob = stream_min_cum_prob(cfg.base_min_cum_prob, cfg.active_streams);
    if (!cfg.greedy && min_cum_prob > 0.0) {
        uint8_t local_k[SLOTS] = {};
        const Status p1 = pass1_prefix_lengths(bs, count, seqs, w.merged_ids.data(),
                                               w.merged_vals.data(), k_cand, min_cum_prob, local_k);
        if (p1 != OK) { res.status = p1; return res; }
        for (uint32_t b = 0; b < bs; ++b) target_k[b] = local_k[b];  // rank 0 owns it
    }
    uint32_t eff_max_count = 0;
    for (uint32_t b = 0; b < bs; ++b) eff_max_count = std::max<uint32_t>(eff_max_count, target_k[b]);

    // ---- Y09: plan digest, exchanged with the slot-0 agreement
    uint8_t diverged_k[SLOTS];
    std::memcpy(diverged_k, target_k, sizeof(target_k));
    if (cfg.peer_plan_diverges && bs) diverged_k[0] = uint8_t(diverged_k[0] > 1 ? diverged_k[0] - 1 : 1);
    const uint32_t digest_owner = plan_digest(bs, target_k);
    const uint32_t digest_local = cfg.peer_plan_diverges ? plan_digest(bs, diverged_k) : digest_owner;

    double cum_prob[SLOTS] = {}, step_probs[SLOTS] = {};
    uint32_t active_mask = 0;
    for (uint32_t b = 0; b < bs; ++b) {
        cum_prob[b] = 1.0;
        step_probs[b] = 1.0;
        if (1u < target_k[b]) active_mask |= (1u << b);
    }
    struct StepAgree {
        uint32_t active_mask;
        uint32_t plan_digest;
        uint32_t toks[SLOTS];
    };
    StepAgree local_agree{};
    Status sel0_st = OK;
    uint32_t prev_toks[SLOTS] = {};
    for (uint32_t b = 0; b < bs; ++b) {
        SparseQ *sq = nullptr;
        if (!cfg.greedy) { seqs[b].pending_q_sparse.resize(1); sq = &seqs[b].pending_q_sparse[0]; }
        const size_t s0_off = size_t(b) * BLOCK * k_cand;
        uint32_t tok0 = 0;
        double p0 = 1.0;
        const Status st = select_token(seqs[b], w.merged_ids.data() + s0_off, w.merged_vals.data() + s0_off,
                                       k_cand, cfg.greedy, cfg.step, 0, sq, &tok0,
                                       (cfg.greedy && min_cum_prob > 0.0) ? &p0 : nullptr,
                                       &res.draws[b][0]);
        if (st != OK) { sel0_st = st; break; }
        local_agree.toks[b] = tok0;
        res.toks[b][0] = tok0;
        res.depth[b] = 1;
        res.step_prob[b][0] = p0;
        step_probs[b] = p0;
    }
    if (cfg.greedy && min_cum_prob > 0.0 && sel0_st == OK)
        update_greedy_active(bs, count, 0u, step_probs, min_cum_prob, cum_prob, active_mask);
    local_agree.active_mask = active_mask;
    local_agree.plan_digest = digest_local;
    res.work.agree_rounds++;
    {
        uint32_t codes[RANKS] = {uint32_t(sel0_st), uint32_t(sel0_st), uint32_t(sel0_st)};
        if (cfg.peer_error_rank >= 0) codes[cfg.peer_error_rank] = uint32_t(E_HIP);
        std::sort(codes, codes + RANKS);
        for (uint32_t c : codes)
            if (c != uint32_t(OK)) { res.status = Status(c); return res; }
        if (local_agree.plan_digest != digest_owner) { res.status = E_PROTOCOL; return res; }
        uint32_t allowed = 0;
        for (uint32_t b = 0; b < bs; ++b)
            if (1u < target_k[b]) allowed |= (1u << b);
        if (local_agree.active_mask & ~allowed) { res.status = E_PROTOCOL; return res; }
        for (uint32_t b = 0; b < bs; ++b)
            if (local_agree.toks[b] >= uint32_t(VOCAB)) { res.status = E_PROTOCOL; return res; }
    }
    res.mask_hist[0] = active_mask;

    // ---- per-step plans and per-rank candidate packing
    RowPlan step_plan[BLOCK] = {};
    for (uint32_t j = 1u; j < eff_max_count; ++j)
        step_plan[j - 1u] = make_plan(bs, cfg.live_rows ? target_mask(bs, j, target_k)
                                                        : full_mask(bs));
    std::vector<uint32_t> step_ids(size_t(eff_max_count) * bs * k_cand, 0xdeadbeefu);
    std::vector<uint32_t> compact_ids[RANKS];
    uint32_t step_compact_off[RANKS][BLOCK] = {}, step_compact_cnt[RANKS][BLOCK] = {};
    bool step_has_invalid[BLOCK] = {};
    for (int rank = 0; rank < RANKS; ++rank) compact_ids[rank].assign(size_t(eff_max_count) * bs * k_cand, 0);
    for (uint32_t j = 1u; j < eff_max_count; ++j) {
        const RowPlan &plan = step_plan[j - 1u];
        for (uint32_t b = 0; b < bs; ++b) {
            const size_t src_off = (size_t(b) * BLOCK + j) * k_cand;
            const size_t dst_off = (size_t(j - 1u) * bs + b) * k_cand;
            if (!cfg.live_rows || j < target_k[b]) {
                std::memcpy(step_ids.data() + dst_off, w.merged_ids.data() + src_off,
                            k_cand * sizeof(uint32_t));
                res.work.id_stage_bytes += k_cand * sizeof(uint32_t);
            }
            if (j < target_k[b]) {
                const uint32_t row = cfg.mis_map ? b : (cfg.live_rows ? plan.dense[b] : b);
                for (uint32_t c = 0; c < k_cand; ++c) {
                    const uint32_t gid = w.merged_ids[src_off + c];
                    if (gid >= uint32_t(VOCAB)) { step_has_invalid[j - 1u] = true; continue; }
                    for (int rank = 0; rank < RANKS; ++rank) {
                        if (gid < w.head_off[rank] || gid >= w.head_off[rank] + w.head_rows[rank]) continue;
                        compact_ids[rank][step_compact_off[rank][j - 1u] + step_compact_cnt[rank][j - 1u]++] =
                            (gid - w.head_off[rank]) | (c << 16) | (row << 26);
                    }
                }
            }
        }
        for (int rank = 0; rank < RANKS; ++rank)
            step_compact_off[rank][j] = step_compact_off[rank][j - 1u] + step_compact_cnt[rank][j - 1u];
        res.work.score_entries += step_compact_cnt[0][j - 1u];
    }

    std::vector<uint16_t> h_corr(size_t(bs) * H, 0);
    std::vector<uint16_t> down_out(size_t(bs) * H);
    std::vector<float> step_scores(size_t(bs) * KCAND);

    for (uint32_t j = 1u; j < eff_max_count; ++j) {
        if (!active_mask) break;
        const size_t step_id_off = size_t(j - 1u) * bs * k_cand;
        const RowPlan &plan = step_plan[j - 1u];
        const uint32_t m = plan.count;
        if (!m) { res.status = E_PROTOCOL; return res; }
        uint32_t row_map[SLOTS] = {};
        for (uint32_t r = 0; r < m; ++r) row_map[r] = plan.row[r];
        res.work.row_map_loads += m;
        res.work.gemm_rows += m;
        res.work.step_act_blocks += m;

        // 1 + 2. per rank: step_act over its inter shard, then down_proj GEMM
        std::vector<float> part_down[RANKS];
        for (int rank = 0; rank < RANKS; ++rank) {
            const uint32_t irows = w.inter_rows[rank], ioff = w.inter_off[rank];
            std::vector<uint16_t> gh(size_t(SLOTS) * (BLOCK - 1) * irows), uh(gh.size());
            for (uint32_t b = 0; b < SLOTS; ++b)
                for (uint32_t s = 0; s < uint32_t(BLOCK - 1); ++s)
                    for (uint32_t c = 0; c < irows; ++c) {
                        gh[(size_t(b) * (BLOCK - 1) + s) * irows + c] =
                            w.gu_h[(size_t(b) * (BLOCK - 1) + s) * INTER + ioff + c];
                        uh[(size_t(b) * (BLOCK - 1) + s) * irows + c] =
                            w.gu_h[(size_t(b) * (BLOCK - 1) + s) * INTER + INTER - ioff - 1 - c];
                    }
            std::vector<uint16_t> gu_e_local(size_t(VOCAB) * 2 * irows);
            for (uint32_t t = 0; t < uint32_t(VOCAB); ++t)
                for (uint32_t c = 0; c < irows; ++c) {
                    gu_e_local[size_t(t) * 2 * irows + c] = w.gu_e[size_t(t) * 2 * INTER + ioff + c];
                    gu_e_local[size_t(t) * 2 * irows + irows + c] =
                        w.gu_e[size_t(t) * 2 * INTER + INTER + ioff + c];
                }
            std::vector<uint16_t> act(size_t(m) * irows);
            const Status e = step_act(gu_e_local.data(), prev_toks, row_map, int(m), gh.data(), uh.data(),
                                      j - 1u, int(irows), act.data(), uint32_t(VOCAB));
            if (e != OK) { res.status = e; return res; }
            std::vector<uint16_t> wshard(size_t(H) * irows);
            for (int h = 0; h < H; ++h)
                for (uint32_t c = 0; c < irows; ++c)
                    wshard[size_t(h) * irows + c] = w.down_w[size_t(h) * INTER + ioff + c];
            part_down[rank].assign(size_t(m) * H, 0.f);
            gemm_rows(act.data(), int(m), wshard.data(), H, int(irows), part_down[rank].data(),
                      cfg.positional_gemm);
            res.work.gemm_flops += uint64_t(2) * m * H * irows;
        }

        // 2b. FP32 -> BF16 AllReduce over m*H (one-round == two-round per element)
        reduce3_to_bf16(part_down[0].data(), part_down[1].data(), part_down[2].data(), down_out.data(),
                        size_t(m) * H, cfg.vector_rne, cfg.misassociate_down);
        res.work.down_ar_in_bytes += size_t(m) * real::kHidden * 4;
        res.work.down_ar_out_bytes += size_t(m) * real::kHidden * 2;
        res.work.rounds++;

        // 3. rms align
        rms_align(w.h_base.data(), down_out.data(), w.ctrl_tail_scale1, w.rms.data(), row_map, int(m), j,
                  h_corr.data());
        res.work.rms_blocks += m;
        // Charge the stale-content claim: the live-row step leaves dense slots
        // [m, bs) of h_corr, down_out and the score buffers holding whatever an
        // earlier step wrote. Poison them with qNaN; a live slot must never read
        // them, so no token, probability, mask or status may move.
        if (cfg.poison_dead)
            for (uint32_t r = m; r < bs; ++r) {
                for (int d = 0; d < H; ++d) h_corr[size_t(r) * H + d] = 0x7fc0;   // qNaN
                for (int d = 0; d < H; ++d) down_out[size_t(r) * H + d] = 0x7fc0;
                for (int c = 0; c < KCAND; ++c) step_scores[size_t(r) * KCAND + c] = NAN;
            }

        // 4. per-rank score shard + FP32 AllReduce over m*KCAND
        // The mis-map control packs canonical row indices into entries whose
        // buffer is only m rows wide; in the engine that is an out-of-bounds write
        // into the mapped RDMA buffer, so the control keeps the full-bs buffer to
        // stay in bounds and demonstrate the value difference instead.
        const uint32_t score_rows = cfg.mis_map ? bs : m;
        std::vector<float> part_score[RANKS];
        for (int rank = 0; rank < RANKS; ++rank) {
            part_score[rank].assign(size_t(score_rows) * KCAND, 0.f);
            if (step_has_invalid[j - 1u])
                for (uint32_t r = 0; r < m; ++r) {
                    const uint32_t b = row_map[r];
                    for (uint32_t c = 0; c < k_cand; ++c)
                        if (step_ids[step_id_off + size_t(b) * k_cand + c] >= uint32_t(VOCAB)) {
                            part_score[rank][size_t(r) * k_cand + c] = -INFINITY;
                            // The original arm also scrubs rows that are already dead;
                            // that is work the live-row plan removes, so charge it apart.
                            if (rank == 0) {
                                if (j < target_k[b]) ++res.work.invalid_fixups;
                                else ++res.work.invalid_fixups_dead;
                            }
                        }
                }
            score_shard_compact(w.head.data(), h_corr.data(),
                                compact_ids[rank].data() + step_compact_off[rank][j - 1u],
                                step_compact_cnt[rank][j - 1u], w.head_off[rank], w.head_rows[rank],
                                part_score[rank].data());
        }
        res.work.score_flops += uint64_t(step_compact_cnt[0][j - 1u]) * 2 * H;
        reduce3_f32(part_score[0].data(), part_score[1].data(), part_score[2].data(),
                    step_scores.data(), size_t(m) * KCAND, cfg.misassociate_score);
        res.work.score_ar_bytes += size_t(m) * real::kPass1TopK * 4;
        res.work.rounds++;

        // 5. select, dense order == ascending b
        const uint32_t ran_mask = active_mask;
        local_agree = StepAgree{};
        Status sel_st = OK;
        for (uint32_t r = 0; r < m; ++r) {
            const uint32_t b = row_map[r];
            if (j >= target_k[b] || !(ran_mask & (1u << b))) continue;
            SparseQ *sq = nullptr;
            if (!cfg.greedy) {
                if (seqs[b].pending_q_sparse.size() <= j) seqs[b].pending_q_sparse.resize(j + 1);
                sq = &seqs[b].pending_q_sparse[j];
            }
            uint32_t tok = 0;
            double pj = 1.0;
            const Status st = select_token(seqs[b], step_ids.data() + step_id_off + size_t(b) * k_cand,
                                           step_scores.data() + size_t(r) * k_cand, k_cand, cfg.greedy,
                                           cfg.step, j, sq, &tok,
                                           (cfg.greedy && min_cum_prob > 0.0) ? &pj : nullptr,
                                           &res.draws[b][j]);
            if (st != OK) { sel_st = st; break; }
            // Digest exactly the rows both shapes select, in the same ascending-b
            // order, so the two digests cover the same multiset of scores.
            for (uint32_t c = 0; c < k_cand; ++c) {
                uint32_t raw;
                std::memcpy(&raw, &step_scores[size_t(r) * k_cand + c], 4);
                res.score_digest = (res.score_digest ^ raw) * 1099511628211ULL;
            }
            local_agree.toks[b] = tok;
            res.toks[b][j] = tok;
            res.depth[b] = j + 1u;
            res.step_prob[b][j] = pj;
            seqs[b].pending_draft_count = j + 1u;
            seqs[b].pending_q_deterministic = cfg.greedy;
            step_probs[b] = pj;
            if (!cfg.greedy && j + 1u >= target_k[b]) active_mask &= ~(1u << b);
        }
        if (cfg.greedy && sel_st == OK) {
            if (min_cum_prob > 0.0)
                update_greedy_active(bs, count, j, step_probs, min_cum_prob, cum_prob, active_mask);
            else
                for (uint32_t b = 0; b < bs; ++b)
                    if (j + 1u >= target_k[b]) active_mask &= ~(1u << b);
        }
        local_agree.active_mask = active_mask;
        local_agree.plan_digest = digest_local;
        res.work.agree_rounds++;
        {
            uint32_t codes[RANKS] = {uint32_t(sel_st), uint32_t(sel_st), uint32_t(sel_st)};
            if (cfg.peer_error_rank >= 0) codes[cfg.peer_error_rank] = uint32_t(E_HIP);
            std::sort(codes, codes + RANKS);
            for (uint32_t c : codes)
                if (c != uint32_t(OK)) { res.status = Status(c); return res; }
        }
        if (local_agree.plan_digest != digest_owner) { res.status = E_PROTOCOL; return res; }
        uint32_t allowed = 0;
        for (uint32_t b = 0; b < bs; ++b)
            if ((ran_mask & (1u << b)) && j + 1u < target_k[b]) allowed |= (1u << b);
        if (local_agree.active_mask & ~allowed) { res.status = E_PROTOCOL; return res; }
        for (uint32_t b = 0; b < bs; ++b) {
            if (j >= target_k[b] || !(ran_mask & (1u << b))) continue;
            if (local_agree.toks[b] >= uint32_t(VOCAB)) { res.status = E_PROTOCOL; return res; }
            prev_toks[b] = local_agree.toks[b];
        }
        res.mask_hist[j] = active_mask;
    }
    for (uint32_t b = 0; b < bs; ++b)
        for (uint32_t j = 0; j < BLOCK; ++j)
            res.q[b][j] = seqs[b].pending_q_sparse.size() > j ? seqs[b].pending_q_sparse[j] : SparseQ{};
    return res;
}

// ============================================================ comparison
int g_fail = 0, g_checks = 0;
bool g_verbose = false;  // Y09_VERBOSE=1 prints every check name, not just failures
void check(bool cond, const char *what) {
    ++g_checks;
    if (!cond) { ++g_fail; std::printf("  FAIL %s\n", what); }
    else if (g_verbose) std::printf("  ok   %s\n", what);
}
bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
void compare(const TailResult &a, const TailResult &b, uint32_t bs, const char *tag) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s: status", tag);
    check(a.status == b.status, buf);
    for (uint32_t i = 0; i < bs; ++i) {
        std::snprintf(buf, sizeof(buf), "%s: depth[%u]", tag, i);
        check(a.depth[i] == b.depth[i], buf);
        for (uint32_t j = 0; j < BLOCK; ++j) {
            std::snprintf(buf, sizeof(buf), "%s: tok[%u][%u]", tag, i, j);
            check(a.toks[i][j] == b.toks[i][j], buf);
            std::snprintf(buf, sizeof(buf), "%s: prob[%u][%u]", tag, i, j);
            check(same_bits(a.step_prob[i][j], b.step_prob[i][j]), buf);
            std::snprintf(buf, sizeof(buf), "%s: draws[%u][%u]", tag, i, j);
            check(a.draws[i][j] == b.draws[i][j], buf);
            std::snprintf(buf, sizeof(buf), "%s: sparseQ[%u][%u]", tag, i, j);
            check(a.q[i][j].count == b.q[i][j].count, buf);
            for (uint32_t k = 0; k < a.q[i][j].count && k < uint32_t(KCAND); ++k) {
                check(a.q[i][j].ids[k] == b.q[i][j].ids[k], buf);
                check(same_bits(a.q[i][j].probs[k], b.q[i][j].probs[k]), buf);
            }
        }
    }
    for (uint32_t j = 0; j < BLOCK; ++j) {
        std::snprintf(buf, sizeof(buf), "%s: mask_hist[%u]", tag, j);
        check(a.mask_hist[j] == b.mask_hist[j], buf);
    }
    std::snprintf(buf, sizeof(buf), "%s: reduced score digest", tag);
    check(a.score_digest == b.score_digest, buf);
}
void print_work(const char *tag, const Work &w) {
    std::printf("  %-9s gemm_rows=%-4llu down_ar=%-7llu+%-6llu B score_ar=%-6llu B blocks=%-3llu+%-3llu "
                "id_stage=%-5llu B entries=%-4llu rounds=%llu\n",
                tag, (unsigned long long)w.gemm_rows, (unsigned long long)w.down_ar_in_bytes,
                (unsigned long long)w.down_ar_out_bytes, (unsigned long long)w.score_ar_bytes,
                (unsigned long long)w.step_act_blocks, (unsigned long long)w.rms_blocks,
                (unsigned long long)w.id_stage_bytes, (unsigned long long)w.score_entries,
                (unsigned long long)w.rounds);
}

}  // namespace

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "-v") g_verbose = true;
    const World w = make_world(0x9e3779b97f4a7c15ULL);
    std::printf("y09 tail differential: real H=%d KCAND=%u; shim H=%d INTER=%d KCAND=%d VOCAB=%d ranks=%d\n",
                real::kHidden, real::kPass1TopK, H, INTER, KCAND, VOCAB, RANKS);

    // ---------------------------------------------------------------- A3/A4
    std::printf("\n[A] structural invariants the patch relies on\n");
    {
        uint64_t s2 = 777;
        std::vector<uint16_t> x(size_t(16) * SHARD), wt(size_t(H) * SHARD);
        for (auto &v : x) v = rand_bf16(s2);
        for (auto &v : wt) v = rand_bf16(s2);
        std::vector<float> y16(size_t(16) * H), y3(size_t(3) * H), y1(H), ybad(size_t(3) * H);
        gemm_rows(x.data(), 16, wt.data(), H, SHARD, y16.data(), false);
        std::vector<uint16_t> xsel;
        for (int r : {3, 7, 11}) xsel.insert(xsel.end(), x.begin() + r * SHARD, x.begin() + (r + 1) * SHARD);
        gemm_rows(xsel.data(), 3, wt.data(), H, SHARD, y3.data(), false);
        gemm_rows(x.data() + 7 * SHARD, 1, wt.data(), H, SHARD, y1.data(), false);
        bool same = true;
        for (int h = 0; h < H; ++h) {
            same = same && std::memcmp(&y16[size_t(3) * H + h], &y3[0 * H + h], 4) == 0;
            same = same && std::memcmp(&y16[size_t(7) * H + h], &y3[1 * H + h], 4) == 0;
            same = same && std::memcmp(&y16[size_t(11) * H + h], &y3[2 * H + h], 4) == 0;
            same = same && std::memcmp(&y16[size_t(7) * H + h], &y1[h], 4) == 0;
        }
        check(same, "A3 gemm row value is M-invariant and position-invariant");
        gemm_rows(xsel.data(), 3, wt.data(), H, SHARD, ybad.data(), true);
        bool differs = false;
        for (int r = 0; r < 3; ++r)
            for (int h = 0; h < H; ++h)
                differs = differs || std::memcmp(&y3[size_t(r) * H + h], &ybad[size_t(r) * H + h], 4) != 0;
        check(differs, "A3 negative control: a positional gemm is detected");
    }
    {
        uint64_t s = 12345;
        bool rne_same = true;
        for (int i = 0; i < 200000; ++i) {
            uint32_t u = uint32_t(lcg(s));
            if (i % 7 == 0) u = 0x7f800001u;
            if (i % 11 == 0) u = 0x7fc00000u;
            if (i % 13 == 0) u = 0x7f800000u;
            if (i % 17 == 0) u = 0x00000000u;
            float f;
            std::memcpy(&f, &u, 4);
            rne_same = rne_same && rne_scalar(f) == rne_vector(f);
        }
        check(rne_same, "A4 scalar RNE == vector RNE over 200k values incl. sNaN/qNaN/inf/zero");
        const size_t n = 4096;
        std::vector<float> a(n), b(n), c(n);
        for (size_t i = 0; i < n; ++i) {
            a[i] = float(int(lcg(s) % 2001) - 1000) / 7.f;
            b[i] = float(int(lcg(s) % 2001) - 1000) / 11.f;
            c[i] = float(int(lcg(s) % 2001) - 1000) / 13.f;
        }
        std::vector<uint16_t> o1(n), o2(n);
        reduce3_to_bf16(a.data(), b.data(), c.data(), o1.data(), n, false, false);
        for (size_t i = 0; i < n; ++i) o2[i] = rne_scalar(rank_add(rank_add(a[i], b[i]), c[i]));
        check(std::memcmp(o1.data(), o2.data(), n * 2) == 0,
              "A4 one-round == two-round per element (FP32 -> BF16)");
        // The preserved rank-ordered association is a real FP32 property, even
        // where the tail's BF16 output happens to absorb it.
        bool reassoc_differs = false;
        for (size_t i = 0; i < n; ++i)
            reassoc_differs = reassoc_differs ||
                              rank_add(rank_add(a[i], b[i]), c[i]) != rank_add(a[i], rank_add(b[i], c[i]));
        check(reassoc_differs, "A4 the rank-ordered 3-way FP32 sum is not reassociative here");
    }

    // ---------------------------------------------------------------- shapes
    struct Shape { const char *name; uint32_t count[SLOTS]; double mcp; };
    const Shape shapes[] = {
        {"uniform K8", {8, 8, 8, 8, 8, 8, 8, 8}, 0.0},
        {"uniform K3", {3, 3, 3, 3, 3, 3, 3, 3}, 0.0},
        {"ragged", {8, 3, 2, 5, 1, 4, 2, 6}, 0.0},
        {"one live", {8, 1, 1, 1, 1, 1, 1, 1}, 0.0},
        {"all depth1", {1, 1, 1, 1, 1, 1, 1, 1}, 0.0},
        {"ragged+stop", {8, 3, 2, 5, 1, 4, 2, 6}, 0.30},
    };

    std::printf("\n[B] bit-exact differential, original full-bs vs Y09 live-row\n");
    for (const Shape &sh : shapes) {
        for (int greedy = 1; greedy >= 0; --greedy) {
            Config base;
            base.greedy = greedy != 0;
            base.base_min_cum_prob = sh.mcp;
            const TailResult ref = run_tail(w, sh.count, 8, base);
            Config cand = base;
            cand.live_rows = true;
            const TailResult got = run_tail(w, sh.count, 8, cand);
            char tag[128];
            std::snprintf(tag, sizeof(tag), "%s/%s", sh.name, greedy ? "greedy" : "sampled");
            compare(ref, got, 8, tag);
            check(ref.status == OK, tag);
            if (greedy) {
                std::printf(" %s\n", tag);
                print_work("original", ref.work);
                print_work("live-row", got.work);
            }
        }
    }

    // ---------------------------------------------------------------- controls
    std::printf("\n[C] negative controls\n");
    {
        const uint32_t count[SLOTS] = {8, 3, 2, 5, 1, 4, 2, 6};
        Config base;
        base.live_rows = true;
        const TailResult good = run_tail(w, count, 8, base);
        check(good.status == OK, "baseline live-row tail is OK");
        auto differs_from = [&](const TailResult &o) {
            for (uint32_t b = 0; b < 8; ++b)
                for (uint32_t j = 0; j < BLOCK; ++j)
                    if (o.toks[b][j] != good.toks[b][j]) return true;
            return o.status != good.status || o.score_digest != good.score_digest;
        };
        Config bad = base;
        bad.mis_map = true;
        check(differs_from(run_tail(w, count, 8, bad)),
              "N1 mis-mapped entries change the result (differential discriminates)");
        bad = base;
        bad.positional_gemm = true;
        check(differs_from(run_tail(w, count, 8, bad)),
              "N2 positional gemm changes the result (A3 violation is caught)");
        bad = base;
        bad.misassociate_score = true;
        check(!differs_from(run_tail(w, count, 8, bad)),
              "N3a reassociating the score AllReduce changes nothing (one owner per candidate)");
        bad = base;
        bad.misassociate_down = true;
        const TailResult mad = run_tail(w, count, 8, bad);
        std::printf("  note: reassociating the down_proj AllReduce changed the result: %s\n",
                    differs_from(mad) ? "yes" : "no (absorbed by BF16 output precision)");
        Config poisoned = base;
        poisoned.poison_dead = true;
        compare(good, run_tail(w, count, 8, poisoned), 8, "N4 stale/NaN dead-row content");
        Config vne = base;
        vne.vector_rne = true;
        compare(good, run_tail(w, count, 8, vne), 8, "N5 vector RNE selection");
        Config peer = base;
        peer.peer_plan_diverges = true;
        check(run_tail(w, count, 8, peer).status == E_PROTOCOL,
              "N6 plan-digest divergence returns E_PROTOCOL");
        Config err = base;
        err.peer_error_rank = 2;
        check(run_tail(w, count, 8, err).status == E_HIP,
              "N7 single peer error propagates to every rank");
        const uint32_t zero_count[SLOTS] = {1, 1, 1, 1, 1, 1, 1, 1};
        const TailResult zr = run_tail(w, zero_count, 8, base);
        check(zr.status == OK && zr.work.gemm_rows == 0 && zr.work.rounds == 0,
              "N8 zero live rows: no tail step runs, no collective is posted");
    }

    // ---------------------------------------------------------------- near tie
    std::printf("\n[D] near-tie and invalid-candidate controls\n");
    {
        World wt = w;
        for (uint32_t b = 0; b < SLOTS; ++b)
            for (uint32_t j = 0; j < BLOCK; ++j) {
                const size_t off = (size_t(b) * BLOCK + j) * KCAND;
                wt.merged_ids[off + 0] = 11;
                wt.merged_ids[off + 1] = 7;
                wt.merged_vals[off + 0] = 3.25f;
                wt.merged_vals[off + 1] = 3.25f;
                wt.merged_ids[off + 2] = uint32_t(VOCAB);  // invalid id, must be skipped
                wt.merged_vals[off + 2] = 9.0f;
                for (uint32_t c = 3; c < uint32_t(KCAND); ++c) {
                    wt.merged_ids[off + c] = (c * 7u + b + j) % uint32_t(VOCAB);
                    wt.merged_vals[off + c] = -100.0f;  // keep the tie strictly on top
                }
            }
        const uint32_t count[SLOTS] = {8, 3, 2, 5, 1, 4, 2, 6};
        Config base;
        const TailResult ref = run_tail(wt, count, 8, base);
        Config cand = base;
        cand.live_rows = true;
        const TailResult got = run_tail(wt, count, 8, cand);
        compare(ref, got, 8, "near-tie");
        check(ref.status == OK, "near-tie baseline is OK");
        check(ref.toks[0][0] == 7, "exact tie resolves to the smaller id (id ascending)");
        check(ref.toks[0][0] != 11, "exact tie does not resolve to the larger id");
        // Non-vacuity: the injected out-of-range id has to reach the rejection path,
        // otherwise this control proves nothing.
        check(ref.work.invalid_fixups > 0,
              "the injected invalid candidate id really reaches the rejection fixup");
        check(got.work.invalid_fixups == ref.work.invalid_fixups,
              "both arms reject exactly the same live-row invalid candidates");
        check(ref.work.invalid_fixups_dead > 0,
              "the original arm also rejects invalid ids on rows the plan has dropped");
        check(got.work.invalid_fixups_dead == 0,
              "the live-row arm does no rejection work on dropped rows");
    }

    // ---------------------------------------------------------------- peers
    std::printf("\n[E] membership agreement\n");
    {
        const uint32_t count[SLOTS] = {8, 3, 2, 5, 1, 4, 2, 6};
        uint8_t tk[SLOTS] = {}, tk2[SLOTS] = {};
        for (uint32_t b = 0; b < 8; ++b) tk[b] = tk2[b] = uint8_t(count[b]);
        const uint32_t d0 = plan_digest(8, tk);
        check(d0 == plan_digest(8, tk), "digest is a pure function of (bs, target_k)");
        tk2[3] = 4;
        check(d0 != plan_digest(8, tk2), "a one-row target_k change changes the digest");
        check(d0 != plan_digest(7, tk), "a bs change changes the digest");
        for (uint32_t j = 1; j < 8; ++j) {
            const RowPlan p = make_plan(8, target_mask(8, j, tk));
            check(p.count >= 1, "every step below eff_max_count has a non-empty plan");
            bool asc = true;
            for (uint32_t r = 1; r < p.count; ++r) asc = asc && p.row[r] > p.row[r - 1];
            check(asc, "plan rows are ascending in b (original visit order preserved)");
        }
    }

    // ---------------------------------------------------------------- phase
    std::printf("\n[F] real-geometry phase accounting, per rank, whole tail, bs=8\n");
    {
        // local_inter per rank: split32_extent(5120) over 3 ranks.
        const uint32_t li[RANKS] = {1728, 1696, 1696};
        struct Prof { const char *name; uint32_t count[8]; };
        const Prof profs[] = {
            {"uniform K8", {8, 8, 8, 8, 8, 8, 8, 8}},
            {"uniform K3", {3, 3, 3, 3, 3, 3, 3, 3}},
            {"ragged", {8, 3, 2, 5, 1, 4, 2, 6}},
            {"one live", {8, 1, 1, 1, 1, 1, 1, 1}},
        };
        // Column header: plain text, aligned to the row format below. It carries no
        // conversion, so the name column is a label rather than a format argument.
        std::printf("  profile     steps  rows(o/l)        down_ar B(o/l)      "
                    "  score_ar B(o/l)     GFLOP(o/l)        rounds\n");
        for (const Prof &pr : profs) {
            uint32_t eff = 0;
            for (uint32_t b = 0; b < 8; ++b) eff = std::max(eff, pr.count[b]);
            uint64_t live_rows = 0;
            for (uint32_t j = 1; j < eff; ++j) {
                uint32_t m = 0;
                for (uint32_t b = 0; b < 8; ++b)
                    if (j < pr.count[b]) ++m;
                live_rows += m;
            }
            const uint64_t steps = eff - 1;
            const uint64_t orig_rows = steps * 8;
            // per row-step: down AllReduce in 5120*4, out 5120*2; score 1024*4
            const uint64_t down_per = uint64_t(real::kHidden) * 6;
            const uint64_t score_per = uint64_t(real::kPass1TopK) * 4;
            // GEMM FLOPs use the mean local_inter; the score shard is unchanged.
            const double gflop_per_row = 2.0 * real::kHidden * double(li[1]) / 1e9;
            std::printf("  %-11s %-5llu  %-4llu/%-4llu        %-9llu/%-9llu  %-8llu/%-8llu  "
                        "%-6.2f/%-6.2f     %llu\n",
                        pr.name, (unsigned long long)steps, (unsigned long long)orig_rows,
                        (unsigned long long)live_rows, (unsigned long long)(orig_rows * down_per),
                        (unsigned long long)(live_rows * down_per),
                        (unsigned long long)(orig_rows * score_per),
                        (unsigned long long)(live_rows * score_per),
                        double(orig_rows) * gflop_per_row, double(live_rows) * gflop_per_row,
                        (unsigned long long)(steps * 3));
        }
        // Mode selection is a byte threshold (kPrefillModeBytes / bf16_mode), so
        // shrinking a payload can move it across one. Count the steps each arm would
        // run in the large-payload mode; [A] proves the two modes are bit-identical.
        bool any_down_mode_change = false;
        bool score_below_threshold = true;
        std::printf("  AllReduce steps at/above the %zu B mode threshold (orig/live):\n",
                    real::kModeBytes);
        for (const Prof &pr : profs) {
            uint32_t eff = 0;
            for (uint32_t b = 0; b < 8; ++b) eff = std::max(eff, pr.count[b]);
            uint64_t down_o = 0, down_l = 0, score_o = 0, score_l = 0;
            for (uint32_t j = 1; j < eff; ++j) {
                uint32_t m = 0;
                for (uint32_t b = 0; b < 8; ++b)
                    if (j < pr.count[b]) ++m;
                down_o += (uint64_t(8) * uint64_t(real::kHidden) * 4u >= real::kModeBytes);
                down_l += (uint64_t(m) * uint64_t(real::kHidden) * 4u >= real::kModeBytes);
                score_o += (uint64_t(8) * uint64_t(real::kPass1TopK) * 4u >= real::kModeBytes);
                score_l += (uint64_t(m) * uint64_t(real::kPass1TopK) * 4u >= real::kModeBytes);
            }
            any_down_mode_change = any_down_mode_change || (down_o != down_l);
            score_below_threshold = score_below_threshold && !score_o && !score_l;
            std::printf("    %-11s down %llu/%llu   score %llu/%llu\n", pr.name,
                        (unsigned long long)down_o, (unsigned long long)down_l,
                        (unsigned long long)score_o, (unsigned long long)score_l);
        }
        check(any_down_mode_change,
              "at least one profile moves the down AllReduce across the mode threshold");
        check(score_below_threshold,
              "the score AllReduce stays below the mode threshold at bs=8 in both arms");
        std::printf("  rounds = 2 AllReduces + 1 inline agreement per step; unchanged by the patch.\n");
    }

    std::printf("\n%d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
