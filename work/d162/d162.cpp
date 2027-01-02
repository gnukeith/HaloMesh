// D162 host experiment: V sampled rejection/correction vs V target-only.
// Source-bound: V runtime_internal.hpp and extracted V host functions are compiled
// verbatim. GPU kernels are mirrored operation-for-operation as host models (L2).
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#define CHECK(x)                                                                         \
    do {                                                                                 \
        if (!(x)) {                                                                      \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x);                    \
            std::exit(1);                                                                \
        }                                                                                \
    } while (false)

#include "runtime_internal.hpp"

namespace hmrt {
// Stubs for symbols only needed by unrelated runtime translation units.
struct CpProgram::MemoryOps {};
CpProgram::~CpProgram() { std::abort(); }
void EngramPrefetch::stop() { CHECK(!worker.joinable() && !has_dma_buffers()); }
void tokenizer_text(Engine &, SeqState &, uint32_t, std::string *) { std::abort(); }
hm_engine_status_t run_drafts(Engine &, const DraftBatch &, uint64_t) { std::abort(); }
hm_engine_status_t run_drafts_budgeted(Engine &, const DraftBatch &, uint64_t,
                                       Dspine2DraftBudget &) { std::abort(); }
SeqState *seq_lookup(Engine &, uint32_t, bool) { std::abort(); }
hm_engine_status_t inline_pick_batch(Engine &, const float *, const uint32_t *, uint32_t,
                                     uint32_t *) { std::abort(); }
namespace {
// V math.cpp exact_exp_into serial path (math.cpp 412-425). ExpPool splits only
// independent exp terms and preserves the scalar summation order.
void exact_exp_into(const float *logits, double *out, int n, double inv_t, double maxv) {
    for (int i = 0; i < n; ++i) out[i] = std::exp(double(logits[i]) * inv_t - maxv);
}
} // namespace
#include "host.inc"
} // namespace hmrt

using namespace hmrt;

namespace {

constexpr uint64_t kStepGamma = 0x9e3779b97f4a7c15ULL;

// ---------------------------------------------------------------- kernel models
// Exact k_logits_verify_stats / k_logits_softmax_stats block model (256 threads).
template <class WeightFn>
float block_sum_weights(const WeightFn &wf, uint32_t n_local) {
    float lane_sum[256];
    for (uint32_t t = 0; t < 256; ++t) {
        float s = 0.f;
        for (uint32_t c = t; c < n_local; c += 256u) s += wf(c);
        lane_sum[t] = s;
    }
    float warp[8];
    for (int w = 0; w < 8; ++w) {
        float tmp[32];
        for (int l = 0; l < 32; ++l) tmp[l] = lane_sum[w * 32 + l];
        for (int o = 16; o; o >>= 1)
            for (int l = 0; l < o; ++l) tmp[l] = tmp[l] + tmp[l + o];
        warp[w] = tmp[0];
    }
    float tmp[32];
    for (int l = 0; l < 32; ++l) tmp[l] = l < 8 ? warp[l] : 0.f;
    for (int o = 16; o; o >>= 1)
        for (int l = 0; l < o; ++l) tmp[l] = tmp[l] + tmp[l + o];
    return tmp[0];
}

struct LocalStats {
    float max_v = -INFINITY;
    float sum = 0.f;
    float draft_logit = -INFINITY;
    bool bad = false;
};

// Mirrors runtime_ops.hip k_logits_verify_stats (1758-1798) / k_logits_softmax_stats.
LocalStats sim_stats(const float *row, uint32_t n_local, uint32_t col_off, float inv_t,
                     uint32_t draft_tok) {
    LocalStats out;
    float m = -INFINITY;
    for (uint32_t c = 0; c < n_local; ++c) {
        float v = row[c] * inv_t;
        if (std::isnan(v) || (std::isinf(v) && v > 0.f)) out.bad = true;
        if (v > m) m = v;
    }
    float sum = 0.f;
    if (std::isfinite(m)) {
        auto wf = [&](uint32_t c) { return std::exp(row[c] * inv_t - m); };
        sum = block_sum_weights(wf, n_local);
    }
    out.max_v = m;
    out.sum = sum;
    if (draft_tok >= col_off && draft_tok - col_off < n_local)
        out.draft_logit = row[draft_tok - col_off];
    return out;
}

struct RowStats {
    float local_max[3];
    float local_sum[3];
    float draft_logit = -INFINITY;
    bool has_draft = false;
    ShardedSoftmaxGlobal g;
};

int shard_offsets[3];
int shard_sizes[3];

void init_shards() {
    split32_extents(kVocab, shard_sizes);
    int off = 0;
    for (int r = 0; r < 3; ++r) {
        shard_offsets[r] = off;
        off += shard_sizes[r];
    }
    CHECK(off == kVocab);
}

RowStats compute_row_stats(const std::vector<float> &logits, float inv_t, uint32_t draft_tok) {
    RowStats rs{};
    LocalStats ls[3];
    for (int r = 0; r < 3; ++r) {
        ls[r] = sim_stats(logits.data() + shard_offsets[r], uint32_t(shard_sizes[r]),
                          uint32_t(shard_offsets[r]), inv_t, draft_tok);
        CHECK(!ls[r].bad);
        rs.local_max[r] = ls[r].max_v;
        rs.local_sum[r] = ls[r].sum;
    }
    CHECK(combine_sharded_softmax_stats(rs.local_max, rs.local_sum, rs.g));
    if (draft_tok != UINT32_MAX) {
        int owner = draft_tok < uint32_t(shard_offsets[1])
                        ? 0
                        : (draft_tok < uint32_t(shard_offsets[2]) ? 1 : 2);
        rs.draft_logit = ls[owner].draft_logit;
        rs.has_draft = true;
    }
    return rs;
}

// Mirrors runtime_ops.hip k_logits_sample_shard (1800-1872) and k_logits_sample_residual
// (1893-1970): 256-thread blocks, inclusive shfl_up warp scans, first positive inc > target.
template <class WeightFn>
uint32_t sim_cdf_sample(const WeightFn &wf, uint32_t n_local, uint32_t col_off, float local_target,
                        uint32_t *last_pos_out = nullptr) {
    float running = 0.f;
    uint32_t last_pos = UINT32_MAX;
    for (uint32_t base = 0; base < n_local; base += 256u) {
        float w[256];
        for (uint32_t t = 0; t < 256u; ++t) {
            uint32_t c = base + t;
            w[t] = c < n_local ? wf(c) : 0.f;
        }
        float scan[256];
        for (uint32_t t = 0; t < 256u; ++t) scan[t] = w[t];
        for (int o : {1, 2, 4, 8, 16}) {
            float old[256];
            std::copy_n(scan, 256, old);
            for (uint32_t t = 0; t < 256u; ++t) {
                uint32_t lane = t & 31u;
                if (int(lane) >= o) scan[t] = old[t] + old[t - uint32_t(o)];
            }
        }
        float wsums[8];
        uint32_t sh_last[8];
        for (int wd = 0; wd < 8; ++wd) {
            wsums[wd] = scan[wd * 32 + 31];
            uint32_t mask = 0;
            for (int l = 0; l < 32; ++l)
                if (w[wd * 32 + l] > 0.f) mask |= (1u << l);
            sh_last[wd] = mask ? (base + uint32_t(wd) * 32u + (31u - uint32_t(__builtin_clz(mask))))
                               : UINT32_MAX;
        }
        float tile_total = 0.f;
        for (int k = 0; k < 8; ++k) {
            tile_total += wsums[k];
            if (sh_last[k] != UINT32_MAX) last_pos = sh_last[k];
        }
        if (running + tile_total > local_target) {
            uint32_t sh_hit[8];
            for (int wd = 0; wd < 8; ++wd) {
                float warp_off = running;
                for (int k = 0; k < wd; ++k) warp_off += wsums[k];
                uint32_t mask = 0;
                for (int l = 0; l < 32; ++l) {
                    uint32_t t = uint32_t(wd * 32 + l);
                    uint32_t c = base + t;
                    if (c < n_local && w[t] > 0.f && warp_off + scan[t] > local_target)
                        mask |= (1u << l);
                }
                sh_hit[wd] = mask ? (uint32_t(wd) * 32u + uint32_t(__builtin_ctz(mask))) : 256u;
            }
            uint32_t best = 256u;
            for (int k = 0; k < 8; ++k)
                if (best == 256u && sh_hit[k] < 256u) best = sh_hit[k];
            if (best < 256u) {
                if (last_pos_out) *last_pos_out = last_pos;
                return col_off + base + best;
            }
        }
        running += tile_total;
    }
    if (last_pos_out) *last_pos_out = last_pos;
    uint32_t idx = last_pos < n_local ? last_pos : 0u;
    return col_off + idx;
}

uint32_t sim_sample_shard(const float *row, uint32_t n_local, uint32_t col_off, float inv_t,
                          float local_max, float local_target, float *logit_out = nullptr) {
    auto wf = [&](uint32_t c) { return std::exp(row[c] * inv_t - local_max); };
    uint32_t tok = sim_cdf_sample(wf, n_local, col_off, local_target);
    if (logit_out) *logit_out = row[tok - col_off];
    return tok;
}

uint32_t sim_sample_residual(const float *prow, const float *qrow, uint32_t n_local,
                             uint32_t col_off, float inv_t_p, float max_p, float inv_z_p,
                             float inv_t_q, float max_q, float inv_z_q, float local_target) {
    auto wf = [&](uint32_t c) {
        float pc = std::exp(prow[c] * inv_t_p - max_p) * inv_z_p;
        float qc = std::exp(qrow[c] * inv_t_q - max_q) * inv_z_q;
        return std::fmax(pc - qc, 0.f);
    };
    return sim_cdf_sample(wf, n_local, col_off, local_target);
}

float sim_residual_sum(const float *prow, const float *qrow, uint32_t n_local, float inv_t_p,
                       float max_p, float inv_z_p, float inv_t_q, float max_q, float inv_z_q) {
    auto wf = [&](uint32_t c) {
        float pc = std::exp(prow[c] * inv_t_p - max_p) * inv_z_p;
        float qc = std::exp(qrow[c] * inv_t_q - max_q) * inv_z_q;
        return std::fmax(pc - qc, 0.f);
    };
    return block_sum_weights(wf, n_local);
}

uint64_t splitmix_gpu(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Mirrors runtime_ops.hip k_logits_gumbel (1667-1716).
void sim_gumbel_shard(const float *row, uint32_t n_local, uint32_t col_off, float inv_temp,
                      uint64_t seed, uint64_t step, uint32_t rank, uint32_t &best_tok,
                      float &best_score) {
    float bs = -INFINITY;
    uint32_t bt = UINT32_MAX;
    for (uint32_t c = 0; c < n_local; ++c) {
        uint32_t t = col_off + c;
        uint64_t h = splitmix_gpu(seed ^ (step * kStepGamma) ^ (uint64_t(rank) << 48) ^
                                  uint64_t(t));
        float g = gumbel_noise(h);
        float s = row[c] * inv_temp + g;
        if (s > bs || (s == bs && t < bt)) {
            bs = s;
            bt = t;
        }
    }
    best_tok = bt;
    best_score = bs;
}

uint32_t target_only_unfiltered(const std::vector<float> &logits, const SampleParams &sp,
                                uint64_t step_id, uint32_t seq_id, uint32_t emit_index) {
    uint64_t seed = mix64(sp.seed ^ (step_id * kStepGamma) ^ (uint64_t(seq_id) << 32) ^
                          uint64_t(emit_index));
    uint64_t counter = seed ^ (uint64_t(emit_index) * 0x517cc1b727220a95ULL);
    float inv = 1.f / std::max(sp.temperature, 1e-5f);
    float best_score = -INFINITY;
    uint32_t best_tok = UINT32_MAX;
    for (uint32_t rank = 0; rank < 3; ++rank) {
        uint32_t tok = 0;
        float score = -INFINITY;
        sim_gumbel_shard(logits.data() + shard_offsets[rank], uint32_t(shard_sizes[rank]),
                         uint32_t(shard_offsets[rank]), inv, sp.seed, counter, rank, tok, score);
        if (score > best_score || (score == best_score && tok < best_tok)) {
            best_score = score;
            best_tok = tok;
        }
    }
    return best_tok;
}

uint32_t target_only_filtered(const std::vector<float> &logits, const SampleParams &sp,
                              uint64_t step_id, uint32_t seq_id, uint32_t emit_index) {
    Rng rng = filtered_rng(sp.seed, step_id, seq_id, emit_index);
    return sample_logits(logits.data(), kVocab, sp.temperature, sp.top_k, sp.top_p, rng);
}

uint64_t verify_seed(uint64_t seed, uint64_t step_id, uint32_t seq_id, uint32_t position) {
    return mix64(seed ^ (step_id * kStepGamma) ^ (uint64_t(seq_id) << 32) ^ uint64_t(position) ^
                 0xD1B54A32D192ED03ULL);
}

uint64_t spec_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

// d106/v03 floor variant of select_sharded_owner, used only as a comparator to show
// the reported defect is independent of the prior floor narrowing fix.
float f32_floor(double target) {
    if (!(target > 0.0)) return 0.f;
    float f = static_cast<float>(target);
    if (double(f) > target) f = std::nextafterf(f, 0.f);
    return f;
}
void select_owner_floor(const double w[3], const float local_sum[3], double u_unit, int &owner,
                        float &local_target) {
    const double total = w[0] + w[1] + w[2];
    double rem = std::clamp(u_unit, 0.0, 1.0) * total;
    owner = -1;
    int last_pos = 0;
    for (int r = 0; r < 3; ++r) {
        if (w[r] > 0.0 && local_sum[r] > 0.f) {
            last_pos = r;
            if (owner < 0 && rem < w[r]) {
                owner = r;
                break;
            }
        }
        rem -= w[r];
    }
    if (owner < 0) {
        owner = last_pos;
        rem = w[owner];
    }
    const double frac = w[owner] > 0.0 ? std::clamp(rem / w[owner], 0.0, 1.0) : 0.0;
    local_target = f32_floor(frac * double(local_sum[owner]));
}

// V verify p_d formula (forward.cpp 2504-2508) and candidate float-scaled form.
double p_d_v(float logit, float inv_t_p, float max_v, double sum_v) {
    return std::exp(double(logit) * double(inv_t_p) - double(max_v)) / sum_v;
}
double p_d_fix(float logit, float inv_t_p, float max_v, double sum_v) {
    // Same FP32-scaled exponent as the target-only Gumbel kernel and sharded kernels.
    return std::exp(double(float(logit * inv_t_p)) - double(max_v)) / sum_v;
}
double q_d_v(float logit, float inv_t, float max_v, double sum_v) {
    return std::exp(double(logit) * double(inv_t) - double(max_v)) / sum_v;
}
double q_d_fix(float logit, float inv_t, float max_v, double sum_v) {
    return std::exp(double(float(logit * inv_t)) - double(max_v)) / sum_v;
}

double sum_vec(const std::vector<double> &v) {
    double s = 0.0;
    for (double x : v) s += x;
    return s;
}

// --------------------------------------------------------- filtered dense/sparse
struct FixtureFiltered {
    std::vector<float> target;
    std::vector<float> draft;
    SampleParams sp;
    std::vector<double> P, Q;
};

FixtureFiltered make_filtered_fixture() {
    FixtureFiltered f;
    f.target.assign(kVocab, -60.f);
    f.draft.assign(kVocab, -60.f);
    f.target[3] = 1.4f;
    f.target[1] = 0.7f;
    f.target[5] = -0.2f;
    f.draft[3] = 1.0f;
    f.draft[1] = 1.2f;
    f.draft[9] = 0.1f;
    f.sp.temperature = 1.0f;
    f.sp.top_k = 2;
    f.sp.top_p = 1.0f;
    f.sp.seed = 17;
    build_distribution(f.target.data(), kVocab, f.sp.temperature, f.sp.top_k, f.sp.top_p, f.P);
    build_distribution(f.draft.data(), kVocab, f.sp.temperature, f.sp.top_k, f.sp.top_p, f.Q);
    return f;
}

void filtered_dense_checks(bool mutate_accept, bool mutate_residual) {
    auto f = make_filtered_fixture();
    const double SP = sum_vec(f.P), SQ = sum_vec(f.Q);
    CHECK(SP > 0.0 && SQ > 0.0);
    // Analytical verify law for stored normalized P/Q (pre-fix V logic).
    std::vector<double> R(kVocab, 0.0);
    double ZR = 0.0;
    for (int t = 0; t < kVocab; ++t) {
        double rv = std::max(f.P[size_t(t)] - f.Q[size_t(t)], 0.0);
        if (mutate_residual) rv = f.P[size_t(t)] - f.Q[size_t(t)]; // negative mass mutant
        R[size_t(t)] = rv;
        ZR += rv;
    }
    CHECK(ZR > 0.0);
    std::vector<double> out(kVocab, 0.0);
    double reject_mass = 0.0;
    for (int d = 0; d < kVocab; ++d) {
        double qd = f.Q[size_t(d)] / SQ;
        if (!(qd > 0.0)) continue;
        double ratio = mutate_accept ? (f.P[size_t(d)] * 1.01) / f.Q[size_t(d)]
                                     : f.P[size_t(d)] / f.Q[size_t(d)];
        double a = std::min(1.0, ratio);
        out[size_t(d)] += qd * a;
        reject_mass += qd * (1.0 - a);
        for (int t = 0; t < kVocab; ++t) out[size_t(t)] += qd * (1.0 - a) * R[size_t(t)] / ZR;
    }
    double max_err_target = 0.0, tv = 0.0;
    for (int t = 0; t < kVocab; ++t) {
        double target_law = f.P[size_t(t)] / SP;
        double diff = out[size_t(t)] - target_law;
        max_err_target = std::max(max_err_target, std::abs(diff));
        tv += 0.5 * std::abs(diff);
    }
    CHECK(max_err_target < 1e-12 && tv < 1e-12);
    // Mass conservation: acceptance rejection mass vs normalized residual mass.
    CHECK(std::abs(reject_mass - ZR / SP) < 1e-12);
    // Exact double reference over retained top-k tokens.
    double m = std::max(double(f.target[3]), double(f.target[1]));
    double e3 = std::exp(double(f.target[3]) - m);
    double e1 = std::exp(double(f.target[1]) - m);
    double ref3 = e3 / (e3 + e1), ref1 = e1 / (e3 + e1);
    CHECK(std::abs(f.P[3] / SP - ref3) < 1e-15);
    CHECK(std::abs(f.P[1] / SP - ref1) < 1e-15);

    // Top ordering vs token-ID ordering coupling: same P/Q law, same Rng seed.
    int order_mismatch = 0;
    for (uint32_t pos = 0; pos < 64; ++pos) {
        Rng r1 = filtered_rng(f.sp.seed, 9, 7, pos);
        uint32_t a = sample_logits(f.target.data(), kVocab, f.sp.temperature, f.sp.top_k,
                                   f.sp.top_p, r1);
        Rng r2 = filtered_rng(f.sp.seed, 9, 7, pos);
        uint32_t b = sample_distribution(f.P, r2);
        if (a != b) ++order_mismatch;
    }
    // Different seed formulas for identical (seed, step, seq, emit).
    double u_target = filtered_rng(f.sp.seed, 3, 7, 2).uniform01();
    double u_verify = Rng(verify_seed(f.sp.seed, 3, 7, 2)).uniform01();

    // Trace a fixed dense verify sequence: 2 drafts + bonus row.
    uint32_t drafts[2] = {3u, 1u};
    std::vector<uint32_t> emitted;
    std::vector<int> draws;
    std::vector<std::string> kinds;
    std::vector<double> pd_s, qd_s, u_s, z_s;
    for (uint32_t r = 0; r < 3u; ++r) {
        Rng vrng(verify_seed(f.sp.seed, 9, 7, r));
        if (r + 1u < 3u) {
            uint32_t d = drafts[r];
            double qd = f.Q[d];
            double pd = f.P[d];
            CHECK(qd > 0.0 && qd <= 1.0);
            double u = vrng.uniform01();
            pd_s.push_back(pd);
            qd_s.push_back(qd);
            u_s.push_back(u);
            if (u * qd < pd) {
                emitted.push_back(d);
                draws.push_back(1);
                kinds.push_back("accept");
                continue;
            }
            std::vector<double> residual(kVocab, 0.0);
            double z = 0.0;
            for (int t = 0; t < kVocab; ++t) {
                double rv = std::max(f.P[size_t(t)] - f.Q[size_t(t)], 0.0);
                residual[size_t(t)] = rv;
                z += rv;
            }
            CHECK(z > 0.0);
            uint32_t tok = sample_distribution(residual, vrng);
            emitted.push_back(tok);
            draws.push_back(2);
            kinds.push_back("reject");
            z_s.push_back(z);
        } else {
            uint32_t tok = sample_distribution(f.P, vrng);
            emitted.push_back(tok);
            draws.push_back(1);
            kinds.push_back("bonus");
        }
    }
    CHECK(emitted.size() == 3u);

    // One-hot exact seeded replay control (verify_one_hot -> target-only sample).
    int onehot_matches = 0, onehot_total = 0;
    uint32_t rejected_draft[1] = {9u};
    for (uint64_t seed : {2ULL, 17ULL, 23ULL}) {
        f.sp.seed = seed;
        for (uint32_t emitted0 = 0; emitted0 < 4; ++emitted0) {
            uint64_t step = 5;
            uint32_t seq = 7;
            // Target-only sequence of 4 tokens at positions emitted0..emitted0+3.
            uint32_t expect[4];
            for (uint32_t i = 0; i < 4; ++i)
                expect[i] = target_only_filtered(f.target, f.sp, step, seq, emitted0 + i);
            // All-accept drafts = first three target tokens, bonus row is fourth.
            std::vector<uint32_t> drafts_vec(expect, expect + 3);
            std::vector<uint32_t> got;
            auto st = verify_one_hot(
                std::span<const uint32_t>(drafts_vec), 100, 0, got,
                [&](unsigned r, uint32_t *token) {
                    *token = target_only_filtered(f.target, f.sp, step, seq, emitted0 + r);
                    return HM_ENGINE_OK;
                });
            CHECK(st == HM_ENGINE_OK && got.size() == 4u);
            for (uint32_t i = 0; i < 4; ++i) {
                ++onehot_total;
                if (got[i] == expect[i]) ++onehot_matches;
            }
            // Rejection at row 0: output target-only first token and stop.
            std::vector<uint32_t> bad_draft = {rejected_draft[0]};
            std::vector<uint32_t> got_rej;
            CHECK(verify_one_hot(
                      std::span<const uint32_t>(bad_draft), 100, 0, got_rej,
                      [&](unsigned r, uint32_t *token) {
                          *token = target_only_filtered(f.target, f.sp, step, seq, emitted0 + r);
                          return HM_ENGINE_OK;
                      }) == HM_ENGINE_OK);
            // If first token differs from draft, row 0 rejects and target token is emitted.
            if (expect[0] != rejected_draft[0]) {
                CHECK(got_rej.size() == 1u && got_rej[0] == expect[0]);
                ++onehot_total;
                ++onehot_matches;
            }
        }
    }
    CHECK(onehot_matches == onehot_total);
    f.sp.seed = 17;

    // Sparse-Q residual law check (mirrors dspine2 sparse row).
    {
        std::vector<float> cand_logits = {1.4f, 1.0f, 0.2f};
        std::vector<double> sq_probs;
        build_distribution(cand_logits.data(), 3, 1.0f, 2u, 1.0f, sq_probs);
        uint32_t ids[3] = {3u, 1u, 9u};
        double SQs = sum_vec(sq_probs);
        CHECK(SQs > 0.0);
        std::vector<double> Rsp(kVocab, 0.0);
        double Zsp = 0.0;
        for (int t = 0; t < kVocab; ++t) {
            double rv = f.P[size_t(t)];
            for (int c = 0; c < 3; ++c)
                if (int(ids[c]) == t) rv -= sq_probs[size_t(c)];
            rv = std::max(rv, 0.0);
            Rsp[size_t(t)] = rv;
            Zsp += rv;
        }
        CHECK(Zsp > 0.0);
        std::vector<double> outsp(kVocab, 0.0);
        for (int c = 0; c < 3; ++c) {
            double qd = sq_probs[size_t(c)] / SQs;
            if (!(qd > 0.0)) continue;
            double a = std::min(1.0, f.P[ids[c]] / sq_probs[size_t(c)]);
            outsp[ids[c]] += qd * a;
            for (int t = 0; t < kVocab; ++t) outsp[size_t(t)] += qd * (1.0 - a) * Rsp[size_t(t)] / Zsp;
        }
        double max_err = 0.0;
        for (int t = 0; t < kVocab; ++t)
            max_err = std::max(max_err, std::abs(outsp[size_t(t)] - f.P[size_t(t)] / SP));
        CHECK(max_err < 1e-12);
    }

    std::printf(
        "FILTERED Psum=%.17g Qsum=%.17g reject_mass=%.17g residual_mass=%.17g "
        "max_err=%.3g order_mismatch=%d/64 target_u=%.17g verify_u=%.17g onehot=%d/%d\n",
        SP, SQ, reject_mass, ZR / SP, max_err_target, order_mismatch, u_target, u_verify,
        onehot_matches, onehot_total);
    std::printf("DENSE_TRACE emitted=%u,%u,%u draws=%d,%d,%d rows=", emitted[0], emitted[1],
                emitted[2], draws[0], draws[1], draws[2]);
    for (size_t i = 0; i < kinds.size(); ++i) std::printf("%s%s", i ? "," : "", kinds[i].c_str());
    std::printf(" pd/qd/u:");
    for (size_t i = 0; i < pd_s.size(); ++i)
        std::printf(" [%.6g/%.6g/u=%.6g]", pd_s[i], qd_s[i], u_s[i]);
    std::printf("\n");
    // Rejection trace at row 0: choose a step whose verification draw rejects draft 1.
    uint64_t rej_step = 0;
    double rej_u = 0.0;
    for (uint64_t step = 1; step < 512; ++step) {
        Rng probe(verify_seed(f.sp.seed, step, 7, 0));
        double u = probe.uniform01();
        if (u * f.Q[1] >= f.P[1]) {
            rej_step = step;
            rej_u = u;
            break;
        }
    }
    CHECK(rej_step != 0);
    {
        Rng vrng(verify_seed(f.sp.seed, rej_step, 7, 0));
        double u = vrng.uniform01();
        CHECK(u == rej_u && u * f.Q[1] >= f.P[1]);
        Rng probe = vrng;
        double u_res = probe.uniform01();
        std::vector<double> residual(kVocab, 0.0);
        double z = 0.0;
        for (int t = 0; t < kVocab; ++t) {
            residual[size_t(t)] = std::max(f.P[size_t(t)] - f.Q[size_t(t)], 0.0);
            z += residual[size_t(t)];
        }
        uint32_t corr = sample_distribution(residual, vrng);
        CHECK(corr == 3u || corr == 1u || corr == 5u);
        uint32_t valid_rows = spec_valid_rows(3u, 1u);
        std::printf("DENSE_REJECT step=%llu u=%.17g u_res=%.17g draws=2 residual_mass=%.17g "
                    "tok=%u valid_rows=%u\n",
                    (unsigned long long)rej_step, u, u_res, z, corr, valid_rows);
    }
    // Target-only filtered tokens at the same positions for contrast.
    uint32_t tgt0 = target_only_filtered(f.target, f.sp, 9, 7, 0);
    uint32_t tgt1 = target_only_filtered(f.target, f.sp, 9, 7, 1);
    uint32_t tgt2 = target_only_filtered(f.target, f.sp, 9, 7, 2);
    std::printf("TARGET_ONLY_FILTERED emitted=%u,%u,%u\n", tgt0, tgt1, tgt2);
}

// ------------------------------------------------------------ sharded unfiltered
void s1_protocol_check(bool mutate_fix) {
    // Representative fixture: temp 0.6, one dominant logit 20.0, rest -1000.
    // Also a compact fixture: temp 0.01, token 7 logit 0.1, rest -1.0.
    struct Case { float temp; int tok; float dom; float tail; const char *name; };
    for (const Case &c : {Case{0.6f, 1, 20.0f, -1000.0f, "temp0.6_log20"},
                          Case{0.01f, 7, 0.1f, -1.0f, "temp0.01_log0.1"}}) {
        std::vector<float> logits(kVocab, c.tail);
        logits[size_t(c.tok)] = c.dom;
        SampleParams sp;
        sp.temperature = c.temp;
        sp.top_k = 0;
        sp.top_p = 1.0f;
        sp.seed = 17;
        CHECK(spec_unfiltered(sp));
        float inv = spec_inv_temp(sp.temperature);
        RowStats qs = compute_row_stats(logits, inv, UINT32_MAX);
        // Draft draw seed from spec.cpp 128-131 (spec_mix64 has no gamma prefix).
        uint64_t spec_emit = 0;
        Rng draft_rng(spec_mix64(sp.seed ^ (3ULL * kStepGamma) ^ (uint64_t(7) << 32) ^
                                 (spec_emit * 131u + 1000u + 0u)));
        int owner = -1;
        float local_target = 0.f;
        select_sharded_owner(qs.g.w, qs.g.local_sum, draft_rng.uniform01(), owner, local_target);
        CHECK(owner == 0);
        uint32_t tok = 0;
        float sampled_logit = 0.f;
        tok = sim_sample_shard(logits.data() + shard_offsets[owner], uint32_t(shard_sizes[owner]),
                               uint32_t(shard_offsets[owner]), inv, qs.local_max[owner],
                               local_target, &sampled_logit);
        CHECK(tok == uint32_t(c.tok));
        double qd_v = q_d_v(sampled_logit, inv, qs.g.max_v, qs.g.sum_v);
        double qd_fix = q_d_fix(sampled_logit, inv, qs.g.max_v, qs.g.sum_v);
        CHECK(qd_v > 1.0);
        if (mutate_fix) {
            CHECK(qd_fix > 1.0); // expected negative-control failure
        } else {
            CHECK(qd_fix <= 1.0 && qd_fix > 0.0);
            CHECK(qd_fix == 1.0);
        }
        // Target pair: same logits; V target-only unfiltered Gumbel.
        int g_hits = 0;
        for (uint32_t emit = 0; emit < 8; ++emit) {
            uint32_t gt = target_only_unfiltered(logits, sp, 3, 7, emit);
            if (gt == uint32_t(c.tok)) ++g_hits;
        }
        // Target P (verify) p_d for the same token.
        RowStats tp = compute_row_stats(logits, inv, uint32_t(c.tok));
        double pd_v = p_d_v(tp.draft_logit, inv, tp.g.max_v, tp.g.sum_v);
        double pd_fix = p_d_fix(tp.draft_logit, inv, tp.g.max_v, tp.g.sum_v);
        CHECK(pd_v > 1.0);
        CHECK(pd_fix == 1.0);
        std::printf(
            "S1 %s inv=%.9g max_v=%.9g sum_v=%.17g float_prod=%.9g double_prod=%.17g "
            "draft_tok=%u qd_v=%.17g qd_fix=%.17g status_v=%s status_fix=%s pd_v=%.17g "
            "pd_fix=%.17g target_gumbel_hits=%d/8\n",
            c.name, inv, qs.g.max_v, qs.g.sum_v, float(sampled_logit * inv),
            double(sampled_logit) * double(inv), tok, qd_v, qd_fix,
            qd_v > 0.0 && qd_v <= 1.0 ? "OK" : "PROTOCOL", 
            qd_fix > 0.0 && qd_fix <= 1.0 ? "OK" : "PROTOCOL", pd_v, pd_fix, g_hits);
    }
}

void s2_law_check(bool mutate_accept) {
    // temp 0.3, target support {1:39.4, 2:39.3}, tail -1000.
    // Draft Q uniform over {0, 2} (logits 0,0, tail -1000).
    constexpr float temp = 0.3f;
    const std::vector<float> target = [&] {
        std::vector<float> v(kVocab, -1000.f);
        v[1] = 39.4f;
        v[2] = 39.3f;
        return v;
    }();
    const std::vector<float> draft = [&] {
        std::vector<float> v(kVocab, -1000.f);
        v[0] = 0.f;
        v[2] = 0.f;
        return v;
    }();
    const float inv = spec_inv_temp(temp);
    RowStats ts = compute_row_stats(target, inv, UINT32_MAX);
    RowStats qs = compute_row_stats(draft, inv, UINT32_MAX);
    CHECK(ts.g.sum_v > 1.0 && qs.g.sum_v > 1.0);
    // Stored draft token probabilities (spec.cpp formula) and fixed formula.
    float qlogit0 = draft[0], qlogit2 = draft[2];
    double qd_v[2] = {q_d_v(qlogit0, inv, qs.g.max_v, qs.g.sum_v),
                      q_d_v(qlogit2, inv, qs.g.max_v, qs.g.sum_v)};
    double qd_fix[2] = {q_d_fix(qlogit0, inv, qs.g.max_v, qs.g.sum_v),
                        q_d_fix(qlogit2, inv, qs.g.max_v, qs.g.sum_v)};
    CHECK(qd_v[0] == 0.5 && qd_v[1] == 0.5);
    CHECK(qd_fix[0] == 0.5 && qd_fix[1] == 0.5);
    // Actual draft sampling law under V nearest vs v03/d106 floor:
    // float(2u) rounds up to 1.0 for u in [0.5 - 2^-26, 0.5).
    double q_shift = double(0x1p-26);
    double q_law_v[2] = {0.5 - q_shift, 0.5 + q_shift};
    double q_law_floor[2] = {0.5, 0.5};
    // Target probabilities: V verify p_d, candidate fix p_d, and V target-only
    // unfiltered Gumbel underlying law (softmax over FP32-scaled logits), plus
    // the double reference for context.
    const int tids[2] = {1, 2};
    double ptarget_f32[2], ptrue_double[2];
    {
        double m32 = double(float(target[1] * inv));
        double raw32[2];
        for (int i = 0; i < 2; ++i)
            raw32[i] = std::exp(double(float(target[tids[i]] * inv)) - m32);
        double den32 = raw32[0] + raw32[1];
        for (int i = 0; i < 2; ++i) ptarget_f32[i] = raw32[i] / den32;
        double m64 = double(target[1]) * double(inv);
        double raw64[2];
        for (int i = 0; i < 2; ++i)
            raw64[i] = std::exp(double(target[tids[i]]) * double(inv) - m64);
        double den64 = raw64[0] + raw64[1];
        for (int i = 0; i < 2; ++i) ptrue_double[i] = raw64[i] / den64;
    }
    float inv_z_p = float(1.0 / ts.g.sum_v);
    double p_v[2], p_fix[2];
    for (int i = 0; i < 2; ++i) {
        p_v[i] = p_d_v(target[tids[i]], inv, ts.g.max_v, ts.g.sum_v);
        p_fix[i] = p_d_fix(target[tids[i]], inv, ts.g.max_v, ts.g.sum_v);
    }
    // Verify rejection/residual law for draft support d=0 and d=2.
    // Draft Q_fp32 kernel weights on tokens 0 and 2 (uniform):
    float inv_z_q = float(1.0 / qs.g.sum_v);
    double qfp0 = double(std::exp(draft[0] * inv - qs.g.max_v)) * double(inv_z_q);
    double qfp2 = double(std::exp(draft[2] * inv - qs.g.max_v)) * double(inv_z_q);
    CHECK(std::abs(qfp0 - 0.5) < 1e-7 && std::abs(qfp2 - 0.5) < 1e-7);
    // Kernel residual sums from actual kernel model across all 3 shards.
    float r_sums[3];
    for (int r = 0; r < 3; ++r) {
        r_sums[r] = sim_residual_sum(
            target.data() + shard_offsets[r], draft.data() + shard_offsets[r],
            uint32_t(shard_sizes[r]), inv, ts.g.max_v, inv_z_p, inv, qs.g.max_v, inv_z_q);
    }
    double Rmass_v = double(r_sums[0]) + double(r_sums[1]) + double(r_sums[2]);
    double Rmass_fix = Rmass_v;
    // Trace one correction draw at u_res=0.5 through V owner selection and kernel model.
    int corr_owner = -1;
    float corr_target = 0.f;
    double rw[3] = {double(r_sums[0]), double(r_sums[1]), double(r_sums[2])};
    select_sharded_owner(rw, r_sums, 0.5, corr_owner, corr_target);
    CHECK(corr_owner >= 0 && corr_owner < 3);
    uint32_t corr_tok = sim_sample_residual(
        target.data() + shard_offsets[corr_owner], draft.data() + shard_offsets[corr_owner],
        uint32_t(shard_sizes[corr_owner]), uint32_t(shard_offsets[corr_owner]), inv, ts.g.max_v,
        inv_z_p, inv, qs.g.max_v, inv_z_q, corr_target);
    // Orthogonality check: V vs d106/v03 floor owner selection at the uniform draft boundary.
    double qw[3] = {qs.g.w[0], qs.g.w[1], qs.g.w[2]};
    float qls[3] = {qs.local_sum[0], qs.local_sum[1], qs.local_sum[2]};
    double near_half = std::nextafter(0.5, 0.0);
    int ow_v = -1, ow_f = -1;
    float lt_v = 0.f, lt_f = 0.f;
    select_sharded_owner(qw, qls, near_half, ow_v, lt_v);
    select_owner_floor(qw, qls, near_half, ow_f, lt_f);
    uint32_t tok_v = sim_sample_shard(
        draft.data() + shard_offsets[ow_v], uint32_t(shard_sizes[ow_v]),
        uint32_t(shard_offsets[ow_v]), inv, qs.local_max[ow_v], lt_v);
    uint32_t tok_f = sim_sample_shard(
        draft.data() + shard_offsets[ow_f], uint32_t(shard_sizes[ow_f]),
        uint32_t(shard_offsets[ow_f]), inv, qs.local_max[ow_f], lt_f);
    // Residual per-token weights for support tokens (formula in sample_residual kernel).
    double Rwp[2];
    for (int i = 0; i < 2; ++i) {
        double pc = double(std::exp(target[tids[i]] * inv - ts.g.max_v)) * double(inv_z_p);
        double qc = 0.0;
        if (tids[i] == 0 || tids[i] == 2)
            qc = double(std::exp(draft[tids[i]] * inv - qs.g.max_v)) * double(inv_z_q);
        Rwp[i] = std::max(pc - qc, 0.0);
    }
    double RZ = Rwp[0] + Rwp[1];
    CHECK(RZ > 0.0);
    // Explicit token probabilities over ids {1,2}.
    auto output_probs = [&](const double pd[2], const double q_law[2], bool mutate) {
        std::array<double, 2> out{};
        double p_d2 = pd[1];
        if (mutate) p_d2 *= 1.01;
        double a2 = std::min(1.0, p_d2 / 0.5);
        double rej = q_law[0] + q_law[1] * (1.0 - a2); // d=0 always rejected (p=0)
        double rz = Rwp[0] + Rwp[1];
        for (int i = 0; i < 2; ++i) out[size_t(i)] = rej * Rwp[i] / rz;
        out[1] += q_law[1] * a2; // token id 2
        return out;
    };
    auto tv = [](const std::array<double, 2> &out, const double pt[2]) {
        double d = 0.0, s = 0.0;
        for (int i = 0; i < 2; ++i) {
            d += 0.5 * std::abs(out[size_t(i)] - pt[i]);
            s += out[size_t(i)];
        }
        CHECK(std::abs(s - 1.0) < 1e-12);
        return d;
    };
    auto out_v = output_probs(p_v, q_law_v, mutate_accept);
    auto out_fix = output_probs(p_fix, q_law_v, false);
    auto out_floor = output_probs(p_v, q_law_floor, mutate_accept);
    auto out_floor_fix = output_probs(p_fix, q_law_floor, false);
    double reject_mass_v =
        q_law_v[0] +
        q_law_v[1] * (1.0 - std::min(1.0, (mutate_accept ? p_v[1] * 1.01 : p_v[1]) / 0.5));
    double reject_mass_fix = q_law_v[0] + q_law_v[1] * (1.0 - std::min(1.0, p_fix[1] / 0.5));
    double tv_v = tv(out_v, ptarget_f32);
    double tv_fix = tv(out_fix, ptarget_f32);
    double tv_floor = tv(out_floor, ptarget_f32);
    double tv_floor_fix = tv(out_floor_fix, ptarget_f32);
    // Mass accounting: rejection mass from acceptance vs residual kernel mass.
    if (mutate_accept) CHECK(std::abs(reject_mass_v - Rmass_v) < 1e-12); // expected mutant failure
    CHECK(std::abs(reject_mass_v - Rmass_v) > 1e-12);
    CHECK(std::abs(reject_mass_fix - Rmass_fix) < std::abs(reject_mass_v - Rmass_v) / 5.0);
    CHECK(tv_v > 1e-7 && tv_fix < tv_v / 5.0);
    std::printf(
        "S2 temp=%.3g target{1,2} p_v=%.12g,%.12g p_fix=%.12g,%.12g target_f32=%.12g,%.12g "
        "double_ref=%.12g,%.12g\n",
        temp, p_v[0], p_v[1], p_fix[0], p_fix[1], ptarget_f32[0], ptarget_f32[1],
        ptrue_double[0], ptrue_double[1]);
    std::printf(
        "S2_MASS reject_v=%.17g residual_kernel_v=%.17g diff_v=%.3g reject_fix=%.17g "
        "residual_kernel_fix=%.17g diff_fix=%.3g\n",
        reject_mass_v, Rmass_v, reject_mass_v - Rmass_v, reject_mass_fix, Rmass_fix,
        reject_mass_fix - Rmass_fix);
    std::printf(
        "S2_LAW tv_v=%.6g tv_fix=%.6g tv_floor=%.6g tv_floor_fix=%.6g "
        "out_v=%.12g,%.12g out_fix=%.12g,%.12g\n",
        tv_v, tv_fix, tv_floor, tv_floor_fix, out_v[0], out_v[1], out_fix[0], out_fix[1]);
    std::printf("S2_CORRECTION u_res=0.5 owner=%d target=%.9g tok=%u boundary_u=%.9g "
                "v_tok=%u floor_tok=%u\n",
                corr_owner, corr_target, corr_tok, near_half, tok_v, tok_f);
    // Seeded draw-counter trace: draft draw, row-0 acceptance/correction, bonus row.
    uint64_t t_step = 9, t_seq = 7, t_emit = 0;
    Rng draft_rng(spec_mix64(17ULL ^ (t_step * kStepGamma) ^ (t_seq << 32) ^
                             (t_emit * 131u + 1000u + 0u)));
    int q_owner = -1;
    float q_lt = 0.f;
    select_sharded_owner(qs.g.w, qs.g.local_sum, draft_rng.uniform01(), q_owner, q_lt);
    uint32_t draft_tok = sim_sample_shard(
        draft.data() + shard_offsets[q_owner], uint32_t(shard_sizes[q_owner]),
        uint32_t(shard_offsets[q_owner]), inv, qs.local_max[q_owner], q_lt);
    CHECK(draft_tok == 0u || draft_tok == 2u);
    Rng row0(verify_seed(17ULL, t_step, uint32_t(t_seq), uint32_t(t_emit)));
    double u_row0 = row0.uniform01();
    double p_d0_row = (draft_tok == 2u) ? p_v[1] : 0.0;
    bool row0_accept = (u_row0 * 0.5 < p_d0_row);
    int row0_draws = 1;
    uint32_t row0_tok = draft_tok;
    if (!row0_accept) {
        double u_res = row0.uniform01();
        row0_draws = 2;
        int ro = -1;
        float rt = 0.f;
        select_sharded_owner(rw, r_sums, u_res, ro, rt);
        row0_tok = sim_sample_residual(
            target.data() + shard_offsets[ro], draft.data() + shard_offsets[ro],
            uint32_t(shard_sizes[ro]), uint32_t(shard_offsets[ro]), inv, ts.g.max_v, inv_z_p, inv,
            qs.g.max_v, inv_z_q, rt);
    }
    Rng bonus_rng(verify_seed(17ULL, t_step, uint32_t(t_seq), uint32_t(t_emit + 1u)));
    double u_bonus = bonus_rng.uniform01();
    int b_owner = -1;
    float b_lt = 0.f;
    double bw[3] = {ts.g.w[0], ts.g.w[1], ts.g.w[2]};
    select_sharded_owner(bw, ts.local_sum, u_bonus, b_owner, b_lt);
    uint32_t bonus_tok = sim_sample_shard(
        target.data() + shard_offsets[b_owner], uint32_t(shard_sizes[b_owner]),
        uint32_t(shard_offsets[b_owner]), inv, ts.local_max[b_owner], b_lt);
    CHECK(bonus_tok == 1u || bonus_tok == 2u);
    std::printf("S2_DRAWS draft_tok=%u draft_draws=1 draft_is_target_token2=%d p_d=%.12g "
                "q_d=0.5 u_accept=%.9g decision=%s row0_draws=%d row0_tok=%u bonus_u=%.9g "
                "bonus_draws=1 bonus_tok=%u\n",
                draft_tok, draft_tok == 2u ? 1 : 0, p_d0_row, u_row0,
                row0_accept ? "accept" : "reject", row0_draws, row0_tok, u_bonus, bonus_tok);
}

// -------------------------------------------------------------- rollback trace
void rollback_trace() {
    // Verify valid_rows/row positions for every rejection point, EOS and budget cut.
    int cases = 0;
    for (uint32_t K = 1; K <= 4; ++K) {
        uint32_t count = K + 1;
        for (uint32_t reject = 0; reject < K; ++reject) {
            // accepted drafts = reject, correction emitted, emitted tokens = reject+1
            uint32_t emitted_tokens = reject + 1;
            uint32_t valid_rows = spec_valid_rows(count, emitted_tokens);
            CHECK(valid_rows == emitted_tokens);
            // kept rows 0..valid_rows-1 = anchor + accepted drafts
            CHECK(valid_rows == 1u + reject);
            // next anchor is last emitted token at abs pos p0 + reject + 1
            uint32_t p0 = 100u;
            uint32_t processed_after = p0 + valid_rows;
            uint32_t expected_next_pos = p0 + reject + 1u;
            CHECK(processed_after == expected_next_pos);
            ++cases;
        }
        // all drafts accepted + bonus: emitted K+1, valid_rows count
        {
            uint32_t valid_rows = spec_valid_rows(count, count);
            CHECK(valid_rows == count);
            ++cases;
        }
        // EOS accepted at draft r: emitted r+1, rows kept 0..r
        for (uint32_t r = 0; r < K; ++r) {
            uint32_t emitted_tokens = r + 1;
            uint32_t valid_rows = spec_valid_rows(count, emitted_tokens);
            CHECK(valid_rows == r + 1);
            ++cases;
        }
        // budget cut at remaining m <= count after m-1 accepted rows/drafts
        for (uint32_t m = 1; m <= count; ++m) {
            uint32_t valid_rows = spec_valid_rows(count, m);
            CHECK(valid_rows == m);
            ++cases;
        }
    }
    // Exact draw-count table per emitted position.
    CHECK(spec_valid_rows(6, 0) == 1);
    CHECK(spec_valid_rows(6, 9) == 6);
    std::printf("ROLLBACK cases=%d valid_rows_eq_emitted=1 pos_advance_ok=1\n", cases);
}

void draw_counter_trace() {
    // Compare per-position draw consumption of each path for a fixed accept/reject pattern.
    struct Row { const char *path; const char *event; int draws; };
    const Row rows[] = {
        {"target_filtered", "one uniform per position", 1},
        {"one_hot", "one target uniform per row", 1},
        {"dense_filtered", "accept/uniform", 1},
        {"dense_filtered", "reject/acceptance+residual", 2},
        {"dense_filtered", "bonus/uniform", 1},
        {"sharded_unfiltered", "accept/uniform", 1},
        {"sharded_unfiltered", "reject/acceptance+residual", 2},
        {"sharded_unfiltered", "bonus/uniform", 1},
        {"sharded_unfiltered", "draft sample per draft depth", 1},
    };
    for (const auto &r : rows) std::printf("DRAW %s %s=%d\n", r.path, r.event, r.draws);
}

} // namespace

int main(int argc, char **argv) {
    std::string mode = argc > 1 ? argv[1] : "all";
    init_shards();
    bool mutate_accept = mode == "mutate_accept";
    bool mutate_residual = mode == "mutate_residual";
    bool mutate_fix = mode == "mutate_fix";
    if (mode != "all" && !mutate_accept && !mutate_residual && !mutate_fix) {
        std::fprintf(stderr, "unknown mode\n");
        return 2;
    }
    if (mode == "mutate_fix") {
        s1_protocol_check(true); // CHECK(qd_fix>1) must fail
        return 0;
    }
    if (mutate_accept) {
        filtered_dense_checks(true, false); // CHECK(law/mass) must fail
        return 0;
    }
    if (mutate_residual) {
        filtered_dense_checks(false, true); // CHECK(ZR>0 or law) must fail
        return 0;
    }
    filtered_dense_checks(false, false);
    s1_protocol_check(false);
    s2_law_check(false);
    rollback_trace();
    draw_counter_trace();
    std::printf("DONE\n");
    return 0;
}
