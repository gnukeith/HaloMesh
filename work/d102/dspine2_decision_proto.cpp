// CPU differential for DSpine2 tail score-exchange + step-agreement replacement.
// Mirrors the reference-v8 host algorithms; never touches HIP, RDMA, or engine source.
// Compile: g++ -O2 -std=c++20 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
//          work/d102/dspine2_decision_proto.cpp -o work/d102/dspine2_decision_proto

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace proto {

// Geometry from reference-v8/kernels/runtime/src/runtime_internal.hpp.
constexpr int kVocab = 129280;
constexpr int kDspine2Block = 8;
constexpr int kDspine2Slots = 16;
constexpr int kDspine2Pass1TopK = 1024;
constexpr uint32_t kDspine2CoreK = 8192;
constexpr size_t kDspine2MaxP1 =
    size_t(kDspine2Slots) * kDspine2Block * kDspine2Pass1TopK;
constexpr size_t kDspine2MaxTail =
    size_t(kDspine2Slots) * (kDspine2Block - 1u) * kDspine2Pass1TopK;
constexpr size_t kDspine2MaxScores = size_t(kDspine2Slots) * kDspine2Pass1TopK;
constexpr size_t kDspine2PktBytes = kDspine2MaxP1 * (sizeof(uint32_t) + sizeof(float));
constexpr size_t kDspine2IdsBytes = kDspine2MaxP1 * sizeof(uint32_t);
constexpr size_t kDspine2ValsBytes = kDspine2MaxP1 * sizeof(float);
constexpr size_t kDspine2TailIdsBytes = kDspine2MaxTail * sizeof(uint32_t);
constexpr size_t kDspine2ScoresBytes = kDspine2MaxScores * sizeof(float);
constexpr size_t kDspine2HostStageBytes =
    kDspine2PktBytes + kDspine2IdsBytes + kDspine2ValsBytes + 2u * kDspine2TailIdsBytes +
    kDspine2ScoresBytes;
constexpr size_t kPrefillModeBytes = 65536;
constexpr uint32_t kInlineMaxBytes = 96;
constexpr size_t kStepAgreeBytes = 4u + 16u * 4u;  // uint32 active_mask + 16 uint32 tokens
constexpr size_t kBaselineAgreePayloadBytes = 4u + kStepAgreeBytes;
constexpr int kTopKExperts = 6;
constexpr int kExperts = 384;
constexpr int kLayers = 40;

struct VocabSizes {
    int size[3];
    int off[3];
};

void split32_extents(int dim, int out[3]) {
    int blocks = dim / 32;
    int base = blocks / 3;
    int rem = blocks % 3;
    for (int r = 0; r < 3; ++r) out[r] = (base + (r < rem ? 1 : 0)) * 32;
}

int split32_offset(int dim, int rank) {
    int e[3];
    split32_extents(dim, e);
    return rank == 0 ? 0 : rank == 1 ? e[0] : e[0] + e[1];
}

VocabSizes make_vocab_sizes() {
    VocabSizes v{};
    split32_extents(kVocab, v.size);
    for (int r = 0; r < 3; ++r) v.off[r] = split32_offset(kVocab, r);
    return v;
}

int owner_of_id(uint32_t id, const VocabSizes &v) {
    if (id >= uint32_t(kVocab)) return -1;
    if (int(id) < v.size[0]) return 0;
    if (int(id) < v.size[0] + v.size[1]) return 1;
    return 2;
}

uint32_t fbits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

float bits_f32(uint32_t u) {
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

uint64_t dbits64(double x) {
    uint64_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

void put_le32(uint8_t *p, uint32_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
    p[2] = uint8_t(v >> 16);
    p[3] = uint8_t(v >> 24);
}

uint32_t get_le32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}

uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint64_t dspine2_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() { return double(next() >> 11) * 0x1.0p-53; }
};

using Status = uint32_t;
constexpr Status ST_OK = 0;
constexpr Status ST_INVALID = 1;
constexpr Status ST_HIP = 2;
constexpr Status ST_RDMA = 4;
constexpr Status ST_CAPACITY = 7;
constexpr Status ST_PROTOCOL = 9;

struct SeqParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0;
    uint64_t seed = 0;
    uint32_t seq_id = 0;
    uint32_t emitted = 0;
};

struct SparseQRow {
    uint32_t count;
    std::array<uint32_t, kDspine2Pass1TopK> ids;
    std::array<double, kDspine2Pass1TopK> probs;
};

// ---------------------------------------------------------------------------
// True-source host math replica: build_distribution / sample_distribution.
// ---------------------------------------------------------------------------

void exact_exp_into(const float *logits, double *out, int n, double inv_t, double maxv) {
    // n <= 1024 in every distributed DSpine2 path; ExpPool is only used at n >= 4096.
    for (int i = 0; i < n; ++i)
        out[i] = std::exp(double(logits[i]) * inv_t - maxv);
}

void build_distribution(const float *logits, int n, float temperature, uint32_t top_k,
                        float top_p, std::vector<double> &probs) {
    probs.assign(size_t(n > 0 ? n : 0), 0.0);
    if (n <= 0) return;
    if (!(temperature > 0.f)) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n; ++i)
            if (logits[i] > bv) {
                bv = logits[i];
                best = i;
            }
        probs[size_t(best)] = 1.0;
        return;
    }
    double inv_t = 1.0 / double(std::max(temperature, 1e-5f));
    double maxv = double(logits[0]) * inv_t;
    for (int i = 1; i < n; ++i) {
        double v = double(logits[i]) * inv_t;
        if (v > maxv) maxv = v;
    }
    int keep = n;
    if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
    if (keep < 1) keep = 1;
    bool use_top_p = (top_p > 0.f && top_p < 1.f);
    if (!use_top_p && keep == n) {
        exact_exp_into(logits, probs.data(), n, inv_t, maxv);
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
        double inv_sum = 1.0 / sum;
        for (int i = 0; i < n; ++i) probs[size_t(i)] *= inv_sum;
        return;
    }
    struct Cand {
        double k;
        double w;
        int id;
    };
    std::vector<Cand> hot;
    hot.reserve(512);
    double hot_cut = maxv - 18.0;
    auto cmp_cand = [](const Cand &a, const Cand &b) {
        if (a.k != b.k) return a.k > b.k;
        return a.id < b.id;
    };
    if (keep < n) {
        for (int i = 0; i < n; ++i) {
            double kv = double(logits[i]) * inv_t;
            if (kv >= hot_cut) hot.push_back({kv, 0.0, i});
        }
        if (int(hot.size()) >= keep) {
            bool exact_hot = false;
            if (!use_top_p) {
                std::nth_element(hot.begin(), hot.begin() + keep, hot.end(), cmp_cand);
                std::sort(hot.begin(), hot.begin() + keep, cmp_cand);
                hot.resize(size_t(keep));
                for (auto &c : hot) c.w = std::exp(c.k - maxv);
                exact_hot = true;
            } else {
                const int lim = std::min(int(hot.size()), keep);
                std::partial_sort(hot.begin(), hot.begin() + lim, hot.end(), cmp_cand);
                double total_for_p = 0.0;
                for (int i = 0; i < lim; ++i) {
                    hot[size_t(i)].w = std::exp(hot[size_t(i)].k - maxv);
                    total_for_p += hot[size_t(i)].w;
                }
                double cum = 0.0, need = double(top_p) * total_for_p;
                int kp = -1;
                for (int i = 0; i < lim; ++i) {
                    cum += hot[size_t(i)].w;
                    if (cum >= need) {
                        kp = i + 1;
                        break;
                    }
                }
                if (kp >= 1) {
                    hot.resize(size_t(kp));
                    exact_hot = true;
                }
            }
            if (exact_hot) {
                double sum = 0.0;
                for (const auto &c : hot) sum += c.w;
                if (!(sum > 0.0)) {
                    probs[size_t(hot[0].id)] = 1.0;
                    return;
                }
                double inv_sum = 1.0 / sum;
                for (const auto &c : hot) probs[size_t(c.id)] = c.w * inv_sum;
                return;
            }
        }
    } else {
        exact_exp_into(logits, probs.data(), n, inv_t, maxv);
        double sum_all = 0.0;
        for (int i = 0; i < n; ++i) {
            double w = probs[size_t(i)];
            sum_all += w;
            double kv = double(logits[i]) * inv_t;
            if (kv >= hot_cut) hot.push_back({kv, w, i});
        }
        if (!hot.empty()) {
            const int lim = std::min(int(hot.size()), keep);
            const double need = double(top_p) * sum_all;
            int kp = -1;
            size_t best = 0;
            for (size_t i = 1; i < hot.size(); ++i)
                if (cmp_cand(hot[i], hot[best])) best = i;
            if (hot[best].w >= need) {
                hot[0] = hot[best];
                kp = 1;
            } else {
                const int probe = std::min(lim, 64);
                if (lim > probe) {
                    std::partial_sort(hot.begin(), hot.begin() + probe, hot.end(), cmp_cand);
                    double cum = 0.0;
                    for (int i = 0; i < probe; ++i) {
                        cum += hot[size_t(i)].w;
                        if (cum >= need) {
                            kp = i + 1;
                            break;
                        }
                    }
                }
                if (kp < 1) {
                    std::sort(hot.begin(), hot.end(), cmp_cand);
                    double cum = 0.0;
                    for (int i = 0; i < lim; ++i) {
                        cum += hot[size_t(i)].w;
                        if (cum >= need) {
                            kp = i + 1;
                            break;
                        }
                    }
                }
                if (kp >= 1) hot.resize(size_t(kp));
            }
            if (kp >= 1) {
                hot.resize(size_t(kp));
                std::fill(probs.begin(), probs.end(), 0.0);
                double sum = 0.0;
                for (const auto &c : hot) sum += c.w;
                if (!(sum > 0.0)) {
                    probs[size_t(hot[0].id)] = 1.0;
                    return;
                }
                double inv_sum = 1.0 / sum;
                for (const auto &c : hot) probs[size_t(c.id)] = c.w * inv_sum;
                return;
            }
        }
        std::fill(probs.begin(), probs.end(), 0.0);
    }
    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    auto key = [&](int i) { return double(logits[i]) * inv_t; };
    auto cmp_order = [&](int a, int b) {
        double ka = key(a), kb = key(b);
        if (ka != kb) return ka > kb;
        return a < b;
    };
    if (keep < n)
        std::partial_sort(order.begin(), order.begin() + keep, order.end(), cmp_order);
    else
        std::sort(order.begin(), order.end(), cmp_order);
    if (use_top_p) {
        double sum = 0.0;
        std::vector<double> e(static_cast<size_t>(keep));
        for (int i = 0; i < keep; ++i) {
            e[size_t(i)] = std::exp(key(order[size_t(i)]) - maxv);
            sum += e[size_t(i)];
        }
        double cum = 0.0, need = double(top_p) * sum;
        int kp = keep;
        for (int i = 0; i < keep; ++i) {
            cum += e[size_t(i)];
            if (cum >= need) {
                kp = i + 1;
                break;
            }
        }
        if (kp < 1) kp = 1;
        keep = kp;
    }
    double sum = 0.0;
    std::vector<double> e(static_cast<size_t>(keep));
    for (int i = 0; i < keep; ++i) {
        e[size_t(i)] = std::exp(key(order[size_t(i)]) - maxv);
        sum += e[size_t(i)];
    }
    if (!(sum > 0.0)) {
        probs[size_t(order[0])] = 1.0;
        return;
    }
    for (int i = 0; i < keep; ++i)
        probs[size_t(order[size_t(i)])] = e[size_t(i)] / sum;
}

uint32_t sample_distribution_abs(const std::vector<double> &probs, double u) {
    double total = 0.0;
    for (double p : probs) total += p;
    if (!(total > 0.0)) return 0;
    double acc = 0.0;
    uint32_t last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) last = uint32_t(i);
        acc += probs[i];
        if (u < acc) return uint32_t(i);
    }
    return last;
}

uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng) {
    double total = 0.0;
    for (double p : probs) total += p;
    if (!(total > 0.0)) return 0;
    double u = rng.uniform01() * total;
    return sample_distribution_abs(probs, u);
}

// ---------------------------------------------------------------------------
// True-source dspine2_select_token replica.
// ---------------------------------------------------------------------------

struct SelectResult {
    Status st;
    uint32_t tok;
    double prob;
    SparseQRow sparse;
    bool has_sparse;
};

SelectResult baseline_select_token(const SeqParams &seq, const uint32_t *ids, const float *scores,
                                   uint32_t k_cand, bool greedy, uint64_t step_id, uint32_t depth,
                                   bool want_sparse, bool want_prob) {
    SelectResult out;
    out.st = ST_OK;
    out.tok = 0;
    out.prob = 0.0;
    out.has_sparse = false;
    out.sparse.count = 0;
    if (!k_cand || k_cand > uint32_t(kDspine2Pass1TopK)) {
        out.st = ST_INVALID;
        return out;
    }
    if (greedy) {
        uint32_t best_id = UINT32_MAX;
        float best_v = -INFINITY;
        for (uint32_t i = 0; i < k_cand; ++i) {
            if (ids[i] >= uint32_t(kVocab) || !std::isfinite(scores[i])) continue;
            if (best_id == UINT32_MAX || scores[i] > best_v ||
                (scores[i] == best_v && ids[i] < best_id)) {
                best_v = scores[i];
                best_id = ids[i];
            }
        }
        if (best_id >= uint32_t(kVocab)) {
            out.st = ST_HIP;
            return out;
        }
        if (want_prob) {
            double denom = 0.0;
            for (uint32_t i = 0; i < k_cand; ++i) {
                if (ids[i] >= uint32_t(kVocab) || !std::isfinite(scores[i])) continue;
                denom += std::exp(double(scores[i]) - double(best_v));
            }
            out.prob = (denom >= 1.0 && std::isfinite(denom)) ? (1.0 / denom) : 0.0;
        }
        out.tok = best_id;
        return out;
    }
    uint32_t valid_ids[kDspine2Pass1TopK];
    float valid_scores[kDspine2Pass1TopK];
    uint32_t valid_n = 0;
    for (uint32_t i = 0; i < k_cand; ++i) {
        if (ids[i] >= uint32_t(kVocab) || !std::isfinite(scores[i])) continue;
        valid_ids[valid_n] = ids[i];
        valid_scores[valid_n] = scores[i];
        ++valid_n;
    }
    if (!valid_n) {
        out.st = ST_HIP;
        return out;
    }
    std::vector<double> probs;
    build_distribution(valid_scores, int(valid_n), seq.temperature, seq.top_k, seq.top_p, probs);
    if (probs.size() != valid_n) {
        out.st = ST_HIP;
        return out;
    }
    if (want_sparse) {
        out.has_sparse = true;
        out.sparse.count = valid_n;
        for (uint32_t i = 0; i < valid_n; ++i) {
            out.sparse.ids[i] = valid_ids[i];
            out.sparse.probs[i] = probs[i];
        }
    }
    uint32_t emit_term = uint32_t(seq.emitted * 131u + 1000u + depth);
    Rng rng(dspine2_mix64(seq.seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^
                          (uint64_t(seq.seq_id) << 32) ^ uint64_t(emit_term)));
    uint32_t idx = sample_distribution(probs, rng);
    if (idx >= valid_n || !(probs[idx] > 0.0)) {
        out.st = ST_HIP;
        return out;
    }
    if (want_prob) out.prob = probs[idx];
    out.tok = valid_ids[idx];
    return out;
}

// ---------------------------------------------------------------------------
// True-source dspine2_merge_topk replica (ordered and unordered paths).
// ---------------------------------------------------------------------------

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered = true) {
    const size_t stride = size_t(rows) * k_per_rank;
    auto pack_key = [](float val, uint32_t id) -> uint64_t {
        uint32_t raw = fbits(val);
        const uint32_t neg_zero = (raw == 0x80000000u) ? 1u : 0u;
        const uint32_t cmp = neg_zero ? 0u : raw;
        const uint32_t asc = (cmp & 0x80000000u) ? ~cmp : (cmp ^ 0x80000000u);
        const uint32_t desc = ~asc;
        return (uint64_t(desc) << 32) | (uint64_t(id) << 1) | uint64_t(neg_zero);
    };
    auto unpack_key = [](uint64_t key, uint32_t &id, float &val) {
        id = uint32_t((key >> 1) & 0x7fffffffu);
        const uint32_t desc = uint32_t(key >> 32);
        const uint32_t asc = ~desc;
        const uint32_t cmp = (asc & 0x80000000u) ? (asc ^ 0x80000000u) : ~asc;
        const uint32_t raw = (key & 1u) ? 0x80000000u : cmp;
        val = bits_f32(raw);
    };
    std::vector<uint64_t> keys, keep_buf, tmp_buf, bnd_buf;
    const size_t max_in = 3u * size_t(k_per_rank);
    keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    uint32_t hist[2048];
    for (uint32_t r = 0; r < rows; ++r) {
        keys.clear();
        bool high_id = false;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                const uint32_t id = ids[i];
                const float v = vals[i];
                if (id == UINT32_MAX || !std::isfinite(v)) continue;
                if (id >= 0x80000000u) {
                    high_id = true;
                    break;
                }
                keys.push_back(pack_key(v, id));
            }
            if (high_id) break;
        }
        if (high_id) {
            struct Entry {
                float val;
                uint32_t id;
            };
            std::vector<Entry> fb;
            fb.reserve(max_in);
            for (unsigned rank = 0; rank < 3u; ++rank) {
                const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
                const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
                for (uint32_t i = 0; i < k_per_rank; ++i)
                    if (ids[i] != UINT32_MAX && std::isfinite(vals[i]))
                        fb.push_back({vals[i], ids[i]});
            }
            auto cmp = [](const Entry &a, const Entry &b) {
                return a.val != b.val ? a.val > b.val : a.id < b.id;
            };
            const size_t keep = std::min<size_t>(k_out, fb.size());
            if (keep < fb.size()) std::nth_element(fb.begin(), fb.begin() + keep, fb.end(), cmp);
            if (ordered) std::sort(fb.begin(), fb.begin() + keep, cmp);
            for (size_t i = 0; i < keep; ++i) {
                out_ids[size_t(r) * k_out + i] = fb[i].id;
                out_vals[size_t(r) * k_out + i] = fb[i].val;
            }
            for (size_t i = keep; i < k_out; ++i) {
                out_ids[size_t(r) * k_out + i] = UINT32_MAX;
                out_vals[size_t(r) * k_out + i] = -INFINITY;
            }
            continue;
        }
        const size_t n_valid = keys.size();
        const size_t keep = std::min<size_t>(k_out, n_valid);
        keep_buf.clear();
        if (keep == 0u) {
        } else if (keep == n_valid) {
            keep_buf.assign(keys.begin(), keys.end());
        } else if (n_valid <= 64u) {
            std::nth_element(keys.begin(), keys.begin() + keep, keys.end());
            keep_buf.assign(keys.begin(), keys.begin() + keep);
        } else {
            std::memset(hist, 0, sizeof(hist));
            for (uint64_t k : keys) ++hist[k >> 53];
            size_t acc = 0;
            uint32_t cut_b = 0;
            for (; cut_b < 2048u; ++cut_b) {
                if (acc + hist[cut_b] >= keep) break;
                acc += hist[cut_b];
            }
            const size_t need_bnd = keep - acc;
            bnd_buf.clear();
            for (uint64_t k : keys) {
                const uint32_t b = uint32_t(k >> 53);
                if (b < cut_b)
                    keep_buf.push_back(k);
                else if (b == cut_b)
                    bnd_buf.push_back(k);
            }
            if (need_bnd > 0u && need_bnd < bnd_buf.size()) {
                std::nth_element(bnd_buf.begin(), bnd_buf.begin() + (need_bnd - 1u),
                                 bnd_buf.end());
                if (!ordered) {
                    const uint64_t thresh_cmp = bnd_buf[need_bnd - 1u] & ~1ULL;
                    size_t added = 0;
                    for (uint64_t k : keys) {
                        if (uint32_t(k >> 53) == cut_b && (k & ~1ULL) < thresh_cmp) {
                            keep_buf.push_back(k);
                            ++added;
                        }
                    }
                    for (uint64_t k : keys) {
                        if (added == need_bnd) break;
                        if (uint32_t(k >> 53) == cut_b && (k & ~1ULL) == thresh_cmp) {
                            keep_buf.push_back(k);
                            ++added;
                        }
                    }
                } else {
                    keep_buf.insert(keep_buf.end(), bnd_buf.begin(),
                                    bnd_buf.begin() + need_bnd);
                }
            } else {
                keep_buf.insert(keep_buf.end(), bnd_buf.begin(), bnd_buf.begin() + need_bnd);
            }
        }
        if (ordered && keep > 1u) std::sort(keep_buf.begin(), keep_buf.end());
        for (size_t i = 0; i < keep; ++i) {
            uint32_t id = 0;
            float v = 0.f;
            unpack_key(keep_buf[i], id, v);
            out_ids[size_t(r) * k_out + i] = id;
            out_vals[size_t(r) * k_out + i] = v;
        }
        for (size_t i = keep; i < k_out; ++i) {
            out_ids[size_t(r) * k_out + i] = UINT32_MAX;
            out_vals[size_t(r) * k_out + i] = -INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------
// True-source Pass-1 prefix length, greedy active update, Dinkelbach scaling.
// ---------------------------------------------------------------------------

Status baseline_pass1_prefix_lengths(const SeqParams *seqs, uint32_t bs, const uint32_t *counts,
                                     const uint32_t *merged_ids, const float *merged_vals,
                                     uint32_t k_cand, double min_cum_prob, uint8_t *out_k) {
    if (!bs || bs > uint32_t(kDspine2Slots) || !k_cand || k_cand > uint32_t(kDspine2Pass1TopK))
        return ST_INVALID;
    std::vector<double> probs;
    for (uint32_t b = 0; b < bs; ++b) {
        const uint32_t max_k = counts[b];
        if (!max_k || max_k > uint32_t(kDspine2Block)) return ST_INVALID;
        if (!(min_cum_prob > 0.0) || max_k <= 1u) {
            out_k[b] = uint8_t(max_k);
            continue;
        }
        double cum = 1.0;
        uint32_t chosen = 1u;
        for (uint32_t j = 0; j < max_k; ++j) {
            const size_t off = (size_t(b) * kDspine2Block + j) * k_cand;
            float valid_scores[kDspine2Pass1TopK];
            uint32_t valid_n = 0;
            for (uint32_t i = 0; i < k_cand; ++i) {
                if (merged_ids[off + i] >= uint32_t(kVocab) ||
                    !std::isfinite(merged_vals[off + i]))
                    continue;
                valid_scores[valid_n++] = merged_vals[off + i];
            }
            if (!valid_n) return ST_HIP;
            build_distribution(valid_scores, int(valid_n), seqs[b].temperature, seqs[b].top_k,
                               seqs[b].top_p, probs);
            if (probs.size() != valid_n) return ST_HIP;
            double max_p = 0.0;
            for (uint32_t i = 0; i < valid_n; ++i)
                if (probs[i] > max_p) max_p = probs[i];
            if (!(max_p > 0.0 && std::isfinite(max_p))) return ST_HIP;
            chosen = j + 1u;
            cum *= max_p;
            if (cum < min_cum_prob) break;
        }
        out_k[b] = uint8_t(chosen);
    }
    return ST_OK;
}

void baseline_update_greedy_active(uint32_t bs, const uint32_t *counts, uint32_t j,
                                   const double *step_probs, double min_cum_prob, double *cum_prob,
                                   uint32_t &active_mask) {
    for (uint32_t b = 0; b < bs; ++b) {
        if (!(active_mask & (1u << b))) continue;
        if (j >= counts[b]) {
            active_mask &= ~(1u << b);
            continue;
        }
        cum_prob[b] *= step_probs[b];
        if (j + 1u >= counts[b] || (min_cum_prob > 0.0 && cum_prob[b] < min_cum_prob))
            active_mask &= ~(1u << b);
    }
}

double baseline_stream_min_cum_prob(double base_min_cum_prob, uint32_t active_streams) {
    if (!(base_min_cum_prob > 0.0) || !std::isfinite(base_min_cum_prob)) return 0.0;
    const double clamped_base = std::min(base_min_cum_prob, 1.0);
    if (active_streams <= 1u) return clamped_base;
    constexpr double kAlphaIntra = 0.5303;
    constexpr double kSharedExpertsEq = 14505089344.0 / (double(kLayers) * 18800640.0);
    constexpr double kStepP = (double(kTopKExperts) * (1.0 - kAlphaIntra)) / double(kExperts);
    auto u_batch = [](uint32_t s, double m) {
        const double u_seq =
            double(kExperts) -(double(kExperts) - double(kTopKExperts)) *
                                std::pow(1.0 - kStepP, m - 1.0);
        return double(kExperts) * (1.0 - std::pow(1.0 - u_seq / double(kExperts), double(s)));
    };
    auto theta = [&](uint32_t s) {
        const double u1 = u_batch(s, 4.0);
        const double u2 = u_batch(s, 5.0);
        return (u2 - u1) / (kSharedExpertsEq + u2);
    };
    const double t1 = theta(1u);
    double best = t1;
    const uint32_t lim = std::min<uint32_t>(active_streams, kDspine2Slots);
    for (uint32_t s = 2u; s <= lim; ++s) best = std::max(best, theta(s));
    return std::min(1.0, clamped_base * (best / t1));
}

// ---------------------------------------------------------------------------
// Transport / topology simulation.
// ---------------------------------------------------------------------------

struct World {
    int rank_to_link[3][3]{{-1, -1, -1}, {-1, -1, -1}, {-1, -1, -1}};
    int link_to_rank[3][2]{{0, 0}, {0, 0}, {0, 0}};
};

World make_world(unsigned mask) {
    World w{};
    for (int r = 0; r < 3; ++r) {
        int others[2];
        int n = 0;
        for (int s = 0; s < 3; ++s)
            if (s != r) others[n++] = s;
        if (mask & (1u << r)) std::swap(others[0], others[1]);
        for (int l = 0; l < 2; ++l) {
            w.rank_to_link[r][others[l]] = l;
            w.link_to_rank[r][l] = others[l];
        }
        w.rank_to_link[r][r] = -1;
    }
    return w;
}

struct TransportStats {
    uint32_t inline_calls_per_rank = 0;
    uint32_t inline_waits_per_rank = 0;
    uint32_t allreduce_calls_per_rank = 0;
    uint32_t allreduce_waits_per_rank = 0;
    uint32_t producer_waits_per_rank = 0;
    uint32_t allreduce_rounds = 0;
    uint64_t inline_payload_bytes_per_rank = 0;
    uint64_t allreduce_payload_bytes_per_rank = 0;
};

struct InlineMail {
    uint8_t peer[3][2][kInlineMaxBytes]{};
    uint32_t len = 0;
};

Status exchange_inline_sim(const World &w, const std::array<std::vector<uint8_t>, 3> &payloads,
                           InlineMail &mail, TransportStats &stats, bool inject_fail) {
    uint32_t len = uint32_t(payloads[0].size());
    if (len == 0 || len > kInlineMaxBytes) return ST_PROTOCOL;
    for (int r = 0; r < 3; ++r) {
        if (payloads[size_t(r)].size() != len) return ST_PROTOCOL;
    }
    stats.inline_calls_per_rank += 1;
    stats.inline_waits_per_rank += 1;
    stats.inline_payload_bytes_per_rank = len;
    if (inject_fail) return ST_RDMA;
    mail = {};
    mail.len = len;
    for (int me = 0; me < 3; ++me) {
        for (int link = 0; link < 2; ++link) {
            int src = w.link_to_rank[me][link];
            std::memcpy(mail.peer[me][link], payloads[size_t(src)].data(), len);
        }
    }
    return ST_OK;
}

struct StepAgree {
    uint32_t active_mask = 0;
    std::array<uint32_t, 16> toks{};
};

std::vector<uint8_t> encode_agree_payload(Status code, const StepAgree &p) {
    std::vector<uint8_t> b(kBaselineAgreePayloadBytes, 0);
    put_le32(b.data(), code);
    put_le32(b.data() + 4, p.active_mask);
    for (int i = 0; i < 16; ++i) put_le32(b.data() + 8 + 4 * i, p.toks[size_t(i)]);
    return b;
}

StepAgree decode_agree_payload(const uint8_t *p) {
    StepAgree s{};
    s.active_mask = get_le32(p + 4);
    for (int i = 0; i < 16; ++i) s.toks[size_t(i)] = get_le32(p + 8 + 4 * i);
    return s;
}

struct AgreeResult {
    Status st = ST_OK;
    StepAgree agreed{};
};

AgreeResult baseline_agree_exchange(const World &w, const std::array<Status, 3> &codes,
                                    const std::array<StepAgree, 3> &payloads, uint32_t owner_rank,
                                    TransportStats &stats, bool inject_fail = false) {
    std::array<std::vector<uint8_t>, 3> raw;
    for (int r = 0; r < 3; ++r) raw[size_t(r)] = encode_agree_payload(codes[size_t(r)], payloads[size_t(r)]);
    InlineMail mail{};
    Status xst = exchange_inline_sim(w, raw, mail, stats, inject_fail);
    if (xst != ST_OK) {
        AgreeResult out{};
        out.st = xst;
        return out;
    }
    // Each rank receives the other two payloads by physical link; statuses are sorted
    // ascending and the first nonzero code wins, matching dspine2_agree_error_and_payload.
    uint32_t all_codes[3] = {codes[0], codes[1], codes[2]};
    std::sort(all_codes, all_codes + 3);
    for (uint32_t c : all_codes) {
        if (c != ST_OK) {
            AgreeResult out{};
            out.st = c;
            return out;
        }
    }
    std::array<StepAgree, 3> per_rank{};
    for (int me = 0; me < 3; ++me) {
        const uint8_t *owner_bytes = nullptr;
        if (uint32_t(me) == owner_rank) {
            owner_bytes = raw[size_t(me)].data();
        } else {
            int link = w.rank_to_link[me][owner_rank];
            if (link < 0 || link >= 2) return {ST_PROTOCOL, {}};
            owner_bytes = mail.peer[me][link];
        }
        per_rank[me] = decode_agree_payload(owner_bytes);
    }
    for (int r = 1; r < 3; ++r) {
        if (per_rank[r].active_mask != per_rank[0].active_mask ||
            per_rank[r].toks != per_rank[0].toks)
            return {ST_PROTOCOL, {}};
    }
    return {ST_OK, per_rank[0]};
}

// ---------------------------------------------------------------------------
// Candidate single-decision payload (92 bytes) and decision logic.
// ---------------------------------------------------------------------------

struct CandRecord {
    float score = 0.0f;
    uint16_t slot = 0;
    bool valid = false;
    bool active = false;
};

struct CandPayload {
    Status status = ST_OK;
    std::array<CandRecord, 16> rec{};
};

// Layout (92 bytes, little-endian, no padding): status[4], 16 raw FP32 scores[64],
// 16 x 10-bit candidate slots[20], active_mask u16[2], valid_mask u16[2].
constexpr size_t kCandPayloadBytes = 92u;
constexpr size_t kCandScoreOff = 4u;
constexpr size_t kCandSlotOff = 68u;
constexpr size_t kCandActiveOff = 88u;
constexpr size_t kCandValidOff = 90u;
static_assert(kCandPayloadBytes <= kInlineMaxBytes);

void put_le16(uint8_t *p, uint16_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
}

uint16_t get_le16(const uint8_t *p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

std::array<uint8_t, kCandPayloadBytes> encode_candidate_payload(const CandPayload &p) {
    std::array<uint8_t, kCandPayloadBytes> out{};
    put_le32(out.data(), p.status);
    uint16_t active_mask = 0, valid_mask = 0;
    size_t slot_bit = 0;
    for (int i = 0; i < 16; ++i) {
        const CandRecord &r = p.rec[size_t(i)];
        put_le32(out.data() + kCandScoreOff + 4u * size_t(i), fbits(r.score));
        const uint16_t slot = uint16_t(r.slot & 0x3ffu);
        for (size_t b = 0; b < 10u; ++b, ++slot_bit) {
            if ((slot >> b) & 1u)
                out[kCandSlotOff + (slot_bit >> 3)] |= uint8_t(1u << (slot_bit & 7u));
        }
        if (r.active) active_mask |= uint16_t(1u << i);
        if (r.valid) valid_mask |= uint16_t(1u << i);
    }
    put_le16(out.data() + kCandActiveOff, active_mask);
    put_le16(out.data() + kCandValidOff, valid_mask);
    return out;
}

Status decode_candidate_payload(const uint8_t *data, size_t len, CandPayload &p) {
    if (len != kCandPayloadBytes) return ST_PROTOCOL;
    p = {};
    p.status = get_le32(data);
    const uint16_t active_mask = get_le16(data + kCandActiveOff);
    const uint16_t valid_mask = get_le16(data + kCandValidOff);
    size_t slot_bit = 0;
    for (int i = 0; i < 16; ++i) {
        CandRecord &r = p.rec[size_t(i)];
        r.score = bits_f32(get_le32(data + kCandScoreOff + 4u * size_t(i)));
        uint16_t slot = 0;
        for (size_t b = 0; b < 10u; ++b, ++slot_bit) {
            if ((data[kCandSlotOff + (slot_bit >> 3)] >> (slot_bit & 7u)) & 1u)
                slot |= uint16_t(1u << b);
        }
        r.slot = slot;
        r.valid = ((valid_mask >> i) & 1u) != 0;
        r.active = ((active_mask >> i) & 1u) != 0;
    }
    return ST_OK;
}

struct BatchInputs {
    uint32_t bs = 0;
    uint32_t k_cand = 0;
    const uint32_t *ids = nullptr;  // bs * k_cand, row-major by sequence b
    const float *dots = nullptr;    // bs * k_cand, true owner dot score per slot
    const SeqParams *seqs = nullptr;
    const uint32_t *counts = nullptr;    // batch.slots[b].count
    const uint32_t *target_k = nullptr;  // per-sequence target depth
};

struct CandDecision {
    Status st;
    uint32_t active_mask;
    std::array<uint32_t, 16> tokens;
    std::array<bool, 16> processed;
    std::array<SparseQRow, 16> sparse;
    std::array<bool, 16> has_sparse;
};

void init_decision(CandDecision &d) {
    d.st = ST_OK;
    d.active_mask = 0;
    d.tokens.fill(0);
    d.processed.fill(false);
    d.has_sparse.fill(false);
}

CandPayload build_local_payload(const BatchInputs &in, const VocabSizes &v, bool greedy,
                                uint32_t depth, uint32_t ran_mask, uint32_t rank) {
    CandPayload p{};
    p.status = ST_OK;
    std::array<bool, 16> have{};
    std::array<float, 16> best_score{};
    std::array<uint16_t, 16> best_slot{};
    std::array<bool, 16> processed{};
    uint32_t active_local = ran_mask;
    for (uint32_t b = 0; b < in.bs; ++b) {
        bool proc = depth < in.target_k[b] && ((ran_mask >> b) & 1u);
        if (!proc) continue;
        processed[b] = true;
        if (greedy) {
            bool found = false;
            float bs_v = 0.0f;
            uint32_t bid = 0;
            uint16_t bslot = 0;
            for (uint32_t c = 0; c < in.k_cand; ++c) {
                const size_t idx = size_t(b) * in.k_cand + c;
                const uint32_t id = in.ids[idx];
                if (id >= uint32_t(kVocab)) continue;
                if (owner_of_id(id, v) != int(rank)) continue;
                const float s = in.dots[idx];
                if (!std::isfinite(s)) continue;
                if (!found || s > bs_v || (s == bs_v && id < bid)) {
                    found = true;
                    bs_v = s;
                    bid = id;
                    bslot = uint16_t(c);
                }
            }
            if (found) {
                have[b] = true;
                best_score[b] = bs_v;
                best_slot[b] = bslot;
            }
        } else {
            const double inv_t = 1.0 / double(std::max(in.seqs[b].temperature, 1e-5f));
            bool found = false;
            double bk = 0.0;
            uint16_t bslot = 0;
            float bscore = 0.0f;
            for (uint32_t c = 0; c < in.k_cand; ++c) {
                const size_t idx = size_t(b) * in.k_cand + c;
                const uint32_t id = in.ids[idx];
                if (id >= uint32_t(kVocab)) continue;
                if (owner_of_id(id, v) != int(rank)) continue;
                const float s = in.dots[idx];
                if (!std::isfinite(s)) {
                    p.status = ST_HIP;  // fail closed: exact sparse Q needs the global finite mask
                    continue;
                }
                const double key = double(s) * inv_t;
                if (!found || key > bk || (key == bk && c < bslot)) {
                    found = true;
                    bk = key;
                    bslot = uint16_t(c);
                    bscore = s;
                }
            }
            if (found) {
                have[b] = true;
                best_score[b] = bscore;
                best_slot[b] = bslot;
            }
        }
        if (!greedy && depth + 1u >= in.target_k[b]) active_local &= ~(1u << b);
    }
    if (greedy) {
        for (uint32_t b = 0; b < in.bs; ++b)
            if (depth + 1u >= in.target_k[b]) active_local &= ~(1u << b);
    }
    for (uint32_t b = 0; b < 16; ++b) {
        p.rec[b].valid = b < in.bs && processed[b] && have[b];
        p.rec[b].score = p.rec[b].valid ? best_score[b] : 0.0f;
        p.rec[b].slot = p.rec[b].valid ? best_slot[b] : 0u;
        p.rec[b].active = ((active_local >> b) & 1u) != 0;
    }
    return p;
}

void candidate_combine_into(const BatchInputs &in, const VocabSizes &v, bool greedy,
                            double min_cum_prob, uint32_t depth, uint32_t ran_mask,
                            const std::array<CandPayload, 3> &by_rank, CandDecision &out) {
    (void)min_cum_prob;
    init_decision(out);
    uint32_t codes[3] = {by_rank[0].status, by_rank[1].status, by_rank[2].status};
    std::sort(codes, codes + 3);
    for (uint32_t c : codes) {
        if (c != ST_OK) {
            out.st = c;
            return;
        }
    }
    const uint32_t owner_rank = greedy ? 0u : (depth % 3u);
    for (uint32_t r = 0; r < 3; ++r) {
        for (uint32_t b = 0; b < in.bs; ++b) {
            const CandRecord &rec = by_rank[r].rec[b];
            if (rec.active != by_rank[owner_rank].rec[b].active) {
                out.st = ST_PROTOCOL;
                return;
            }
            if (!rec.valid) continue;
            if (rec.slot >= in.k_cand) {
                out.st = ST_PROTOCOL;
                return;
            }
            const uint32_t id = in.ids[size_t(b) * in.k_cand + rec.slot];
            if (id >= uint32_t(kVocab) || owner_of_id(id, v) != int(r) ||
                !std::isfinite(rec.score)) {
                out.st = ST_PROTOCOL;
                return;
            }
        }
    }
    uint32_t active_mask = 0;
    for (uint32_t b = 0; b < in.bs; ++b)
        if (by_rank[owner_rank].rec[b].active) active_mask |= (1u << b);
    uint32_t allowed = 0;
    for (uint32_t b = 0; b < in.bs; ++b)
        if ((ran_mask & (1u << b)) && depth + 1u < in.target_k[b]) allowed |= (1u << b);
    if (active_mask & ~allowed) {
        out.st = ST_PROTOCOL;
        return;
    }
    out.active_mask = active_mask;
    for (uint32_t b = 0; b < in.bs; ++b) {
        if (!(depth < in.target_k[b] && (ran_mask & (1u << b)))) continue;
        out.processed[b] = true;
        bool found = false;
        float bs_v = 0.0f;
        uint32_t best_id = 0;
        uint16_t best_slot = 0;
        double best_slot_key = 0.0;
        for (uint32_t r = 0; r < 3; ++r) {
            const CandRecord &rec = by_rank[r].rec[b];
            if (!rec.valid) continue;
            const uint32_t id = in.ids[size_t(b) * in.k_cand + rec.slot];
            if (greedy) {
                if (!found || rec.score > bs_v || (rec.score == bs_v && id < best_id)) {
                    found = true;
                    bs_v = rec.score;
                    best_id = id;
                    best_slot = rec.slot;
                }
            } else {
                const double inv_t =
                    1.0 / double(std::max(in.seqs[b].temperature, 1e-5f));
                const double key = double(rec.score) * inv_t;
                if (!found || key > best_slot_key ||
                    (key == best_slot_key && rec.slot < best_slot)) {
                    found = true;
                    best_slot_key = key;
                    best_id = id;
                    best_slot = rec.slot;
                }
            }
        }
        if (!found) {
            out.st = ST_HIP;
            return;
        }
        out.tokens[b] = best_id;
        if (!greedy) {
            out.has_sparse[b] = true;
            SparseQRow &row = out.sparse[b];
            row.count = 0;
            for (uint32_t c = 0; c < in.k_cand; ++c) {
                const uint32_t id = in.ids[size_t(b) * in.k_cand + c];
                if (id >= uint32_t(kVocab)) continue;
                const uint32_t k = row.count++;
                if (k >= uint32_t(kDspine2Pass1TopK)) {
                    out.st = ST_CAPACITY;
                    return;
                }
                row.ids[k] = id;
                row.probs[k] = (c == best_slot) ? 1.0 : 0.0;
            }
        }
    }
}

CandDecision candidate_combine(const BatchInputs &in, const VocabSizes &v, bool greedy,
                               double min_cum_prob, uint32_t depth, uint32_t ran_mask,
                               const std::array<CandPayload, 3> &by_rank) {
    CandDecision out;
    candidate_combine_into(in, v, greedy, min_cum_prob, depth, ran_mask, by_rank, out);
    return out;
}

bool candidate_qualified(bool greedy, double min_cum_prob, const SeqParams *seqs, uint32_t bs) {
    if (greedy) return min_cum_prob == 0.0;
    if (!seqs) return false;
    for (uint32_t b = 0; b < bs; ++b)
        if (seqs[b].top_k != 1) return false;
    return true;
}

// Assemble payloads received by a rank from physical links. If rank_to_link is ignored,
// this is the negative control for peer-array ordering.
std::array<CandPayload, 3> assemble_candidate_payloads(const World &w, int me,
                                                       const CandPayload &local,
                                                       const InlineMail &mail, bool wrong_link_order,
                                                       Status &st) {
    std::array<CandPayload, 3> by_rank{};
    by_rank[size_t(me)] = local;
    st = ST_OK;
    for (int link = 0; link < 2; ++link) {
        int src = wrong_link_order ? ((me + 1 + link) % 3) : w.link_to_rank[me][link];
        CandPayload p{};
        Status ds = decode_candidate_payload(mail.peer[me][link], mail.len, p);
        if (ds != ST_OK) {
            st = ds;
            return {};
        }
        by_rank[size_t(src)] = p;
    }
    return by_rank;
}

// ---------------------------------------------------------------------------
// Baseline and candidate tail-depth execution with modeled counters.
// ---------------------------------------------------------------------------

struct DepthOutcome {
    Status st;
    uint32_t active_mask;
    std::array<uint32_t, 16> tokens;
    std::array<bool, 16> processed;
    std::array<SparseQRow, 16> sparse;
    std::array<bool, 16> has_sparse;
    std::array<double, 16> cum_prob;
};

void init_depth_outcome(DepthOutcome &d) {
    d.st = ST_OK;
    d.active_mask = 0;
    d.tokens.fill(0);
    d.processed.fill(false);
    d.has_sparse.fill(false);
    d.cum_prob.fill(0.0);
}

DepthOutcome baseline_tail_depth(const World &w, const BatchInputs &in, const VocabSizes &v,
                                 bool greedy, double min_cum_prob, uint64_t step_id,
                                 uint32_t depth, uint32_t ran_mask, const double *cum_in,
                                 TransportStats &stats) {
    DepthOutcome out;
    init_depth_outcome(out);
    if (!in.bs || in.bs > uint32_t(kDspine2Slots) || !in.k_cand ||
        in.k_cand > uint32_t(kDspine2Pass1TopK) || !in.ids || !in.dots || !in.seqs ||
        !in.counts || !in.target_k) {
        out.st = ST_INVALID;
        return out;
    }
    const size_t n = size_t(in.bs) * in.k_cand;
    std::vector<float> merged(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t id = in.ids[i];
        float p0, p1, p2;
        if (id >= uint32_t(kVocab)) {
            p0 = p1 = p2 = -INFINITY;
        } else {
            int ow = owner_of_id(id, v);
            const float dot = in.dots[i];
            p0 = (ow == 0) ? dot : 0.0f;
            p1 = (ow == 1) ? dot : 0.0f;
            p2 = (ow == 2) ? dot : 0.0f;
        }
        const float a = p0 + p1;
        merged[i] = a + p2;
    }
    const uint32_t pad = (uint32_t(n) + 31u) & ~31u;
    const uint32_t payload_bytes = pad * 4u;
    stats.producer_waits_per_rank += 1;
    stats.allreduce_calls_per_rank += 1;
    stats.allreduce_waits_per_rank += 1;
    stats.allreduce_payload_bytes_per_rank += payload_bytes;
    stats.allreduce_rounds = (payload_bytes >= kPrefillModeBytes) ? 2u : 1u;

    StepAgree local{};
    Status sel_st = ST_OK;
    double step_probs[16];
    for (int i = 0; i < 16; ++i) step_probs[i] = 1.0;
    std::array<double, 16> cum_local{};
    for (int i = 0; i < 16; ++i) cum_local[i] = cum_in ? cum_in[i] : 1.0;
    uint32_t active_local = ran_mask;
    for (uint32_t b = 0; b < in.bs; ++b) {
        if (!(depth < in.target_k[b] && ((ran_mask >> b) & 1u))) continue;
        size_t off = size_t(b) * in.k_cand;
        SelectResult so = baseline_select_token(in.seqs[b], in.ids + off, merged.data() + off,
                                                in.k_cand, greedy, step_id, depth, !greedy,
                                                greedy && min_cum_prob > 0.0);
        if (so.st != ST_OK) {
            sel_st = so.st;
            break;
        }
        local.toks[b] = so.tok;
        if (!greedy && so.has_sparse) {
            out.sparse[b] = so.sparse;
            out.has_sparse[b] = true;
        }
        if (greedy && min_cum_prob > 0.0) step_probs[b] = so.prob;
        if (!greedy && depth + 1u >= in.target_k[b]) active_local &= ~(1u << b);
    }
    if (sel_st == ST_OK) {
        if (greedy) {
            if (min_cum_prob > 0.0) {
                baseline_update_greedy_active(in.bs, in.counts, depth, step_probs, min_cum_prob,
                                              cum_local.data(), active_local);
            } else {
                for (uint32_t b = 0; b < in.bs; ++b)
                    if (depth + 1u >= in.target_k[b]) active_local &= ~(1u << b);
            }
        }
    }
    local.active_mask = active_local;
    std::array<Status, 3> codes = {sel_st, sel_st, sel_st};
    std::array<StepAgree, 3> payloads = {local, local, local};
    const uint32_t owner_rank = greedy ? 0u : (depth % 3u);
    AgreeResult ar = baseline_agree_exchange(w, codes, payloads, owner_rank, stats);
    if (ar.st != ST_OK) {
        out.st = ar.st;
        return out;
    }
    uint32_t allowed = 0;
    for (uint32_t b = 0; b < in.bs; ++b)
        if ((ran_mask & (1u << b)) && depth + 1u < in.target_k[b]) allowed |= (1u << b);
    if (ar.agreed.active_mask & ~allowed) {
        out.st = ST_PROTOCOL;
        return out;
    }
    out.active_mask = ar.agreed.active_mask;
    for (uint32_t b = 0; b < in.bs; ++b) {
        if (!(depth < in.target_k[b] && ((ran_mask >> b) & 1u))) continue;
        if (ar.agreed.toks[b] >= uint32_t(kVocab)) {
            out.st = ST_PROTOCOL;
            return out;
        }
        out.processed[b] = true;
        out.tokens[b] = ar.agreed.toks[b];
    }
    out.cum_prob = cum_local;
    return out;
}

DepthOutcome candidate_tail_depth(const World &w, const BatchInputs &in, const VocabSizes &v,
                                  bool greedy, double min_cum_prob, uint32_t depth,
                                  uint32_t ran_mask, TransportStats &stats,
                                  bool inject_transport_fail = false,
                                  bool wrong_link_order = false) {
    DepthOutcome out;
    init_depth_outcome(out);
    if (!in.bs || in.bs > uint32_t(kDspine2Slots) || !in.k_cand ||
        in.k_cand > uint32_t(kDspine2Pass1TopK) || !in.ids || !in.dots || !in.seqs ||
        !in.counts || !in.target_k) {
        out.st = ST_INVALID;
        return out;
    }
    if (!candidate_qualified(greedy, min_cum_prob, in.seqs, in.bs)) {
        out.st = ST_INVALID;
        return out;
    }
    std::array<CandPayload, 3> local_payloads{};
    for (uint32_t r = 0; r < 3u; ++r)
        local_payloads[r] = build_local_payload(in, v, greedy, depth, ran_mask, r);
    std::array<std::vector<uint8_t>, 3> raw;
    for (uint32_t r = 0; r < 3u; ++r) {
        auto bytes = encode_candidate_payload(local_payloads[r]);
        raw[r].assign(bytes.begin(), bytes.end());
    }
    stats.producer_waits_per_rank += 1;  // local scoring/decision readiness on each rank
    InlineMail mail{};
    Status xst = exchange_inline_sim(w, raw, mail, stats, inject_transport_fail);
    if (xst != ST_OK) {
        out.st = xst;
        return out;
    }
    std::array<CandDecision, 3> decisions;
    for (int me = 0; me < 3; ++me) {
        Status ast = ST_OK;
        auto by_rank = assemble_candidate_payloads(w, me, local_payloads[size_t(me)], mail,
                                                   wrong_link_order, ast);
        if (ast != ST_OK) {
            out.st = ast;
            return out;
        }
        candidate_combine_into(in, v, greedy, min_cum_prob, depth, ran_mask, by_rank,
                               decisions[size_t(me)]);
        if (decisions[size_t(me)].st != ST_OK) {
            out.st = decisions[size_t(me)].st;
            return out;
        }
    }
    for (int me = 1; me < 3; ++me) {
        if (decisions[size_t(me)].active_mask != decisions[0].active_mask ||
            decisions[size_t(me)].tokens != decisions[0].tokens) {
            out.st = ST_PROTOCOL;
            return out;
        }
    }
    const CandDecision &d = decisions[0];
    out.active_mask = d.active_mask;
    out.tokens = d.tokens;
    out.processed = d.processed;
    out.sparse = d.sparse;
    out.has_sparse = d.has_sparse;
    for (int i = 0; i < 16; ++i) out.cum_prob[i] = 1.0;
    return out;
}

bool same_sparse_bits(const SparseQRow &a, const SparseQRow &b) {
    if (a.count != b.count) return false;
    for (uint32_t i = 0; i < a.count; ++i) {
        if (a.ids[i] != b.ids[i]) return false;
        if (dbits64(a.probs[i]) != dbits64(b.probs[i])) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Deterministic test data and shared runners.
// ---------------------------------------------------------------------------

struct Gen {
    uint64_t state;
    explicit Gen(uint64_t seed) : state(seed) {}
    uint64_t next() { return splitmix64(state); }
    float uniform(float lo, float hi) {
        double u = double(next() >> 11) * 0x1.0p-53;
        return float(double(lo) + (double(hi) - double(lo)) * u);
    }
};

struct CaseIds {
    uint32_t bs = 0;
    std::vector<uint32_t> merged_ids;  // bs * 8 rows * 1024
    std::vector<float> merged_vals;    // bs * 8 rows * 1024
};

CaseIds make_case_ids(uint32_t bs, uint64_t seed) {
    const VocabSizes v = make_vocab_sizes();
    Gen g(seed);
    CaseIds c;
    c.bs = bs;
    const size_t total_rows = size_t(bs) * kDspine2Block;
    c.merged_ids.assign(total_rows * kDspine2Pass1TopK, UINT32_MAX);
    c.merged_vals.assign(total_rows * kDspine2Pass1TopK, -INFINITY);
    std::vector<uint32_t> loc_ids(3 * kDspine2Pass1TopK);
    std::vector<float> loc_vals(3 * kDspine2Pass1TopK);
    for (size_t row = 0; row < total_rows; ++row) {
        for (uint32_t r = 0; r < 3u; ++r) {
            uint64_t perm_off = g.next() % uint64_t(v.size[r]);
            uint32_t perm = 997u;  // coprime with both 43104 and 43072
            for (uint32_t i = 0; i < kDspine2Pass1TopK; ++i) {
                uint32_t local = uint32_t((uint64_t(i) * perm + perm_off) % uint64_t(v.size[r]));
                loc_ids[size_t(r) * kDspine2Pass1TopK + i] = uint32_t(v.off[r]) + local;
                loc_vals[size_t(r) * kDspine2Pass1TopK + i] = g.uniform(-8.0f, 8.0f);
            }
        }
        dspine2_merge_topk(loc_ids.data(), loc_vals.data(), 1, kDspine2Pass1TopK,
                           kDspine2Pass1TopK,
                           c.merged_ids.data() + row * kDspine2Pass1TopK,
                           c.merged_vals.data() + row * kDspine2Pass1TopK, false);
    }
    return c;
}

enum class DotPattern { Uniform, QuantizedTies, Extremes, NarrowPeak };

std::vector<float> make_dots(Gen &g, uint32_t bs, uint32_t k_cand, DotPattern pat) {
    std::vector<float> d(size_t(bs) * k_cand);
    for (float &x : d) {
        switch (pat) {
            case DotPattern::Uniform:
                x = g.uniform(-6.0f, 6.0f);
                break;
            case DotPattern::QuantizedTies:
                x = float(int(g.next() % 7u) - 3) * 0.5f;
                break;
            case DotPattern::Extremes: {
                static const float vals[] = {-std::numeric_limits<float>::max(),
                                             -1.0e30f,
                                             -1.0f,
                                             -0.0f,
                                             0.0f,
                                             std::numeric_limits<float>::denorm_min(),
                                             1.0e-30f,
                                             1.0f,
                                             1.0e30f,
                                             std::numeric_limits<float>::max()};
                x = vals[g.next() % (sizeof(vals) / sizeof(vals[0]))];
                break;
            }
            case DotPattern::NarrowPeak:
                x = 100.0f + g.uniform(-0.02f, 0.02f);
                break;
        }
    }
    return d;
}

const uint32_t *case_depth_ids(const CaseIds &c, uint32_t b, uint32_t depth) {
    const size_t row = size_t(b) * kDspine2Block + depth;
    return c.merged_ids.data() + row * kDspine2Pass1TopK;
}

struct DiffSummary {
    Status b_st = ST_OK;
    Status c_st = ST_OK;
    bool matched = true;
    TransportStats b_stats{};
    TransportStats c_stats{};
};

struct DraftState {
    uint32_t pending_count = 0;
    std::array<uint32_t, 8> pending_drafts{};
    bool deterministic = false;
};

DiffSummary differential_sequence(const CaseIds &ids_case, uint32_t bs, uint32_t depth_count,
                                  const SeqParams *seqs, const uint32_t *counts,
                                  const std::vector<std::array<std::vector<float>, 16>> &dots,
                                  const uint32_t *target_k, bool greedy, double min_cum_prob,
                                  uint64_t step_id, unsigned world_mask) {
    DiffSummary sum{};
    const VocabSizes v = make_vocab_sizes();
    const World w = make_world(world_mask);
    std::array<DraftState, 16> bstate{}, cstate{};
    std::array<double, 16> bcum{}, ccum{};
    uint32_t b_active = 0, c_active = 0;
    for (uint32_t b = 0; b < bs; ++b) {
        bstate[b].pending_count = 1;
        cstate[b].pending_count = 1;
        bstate[b].deterministic = greedy;
        cstate[b].deterministic = greedy;
        bcum[b] = 1.0;
        ccum[b] = 1.0;
        if (target_k[b] > 1u) {
            b_active |= (1u << b);
            c_active |= (1u << b);
        }
    }
    for (uint32_t depth = 1u; depth < depth_count; ++depth) {
        if (!b_active) break;
        if (!c_active) {
            sum.matched = false;
            break;
        }
        BatchInputs in{};
        in.bs = bs;
        in.k_cand = kDspine2Pass1TopK;
        in.ids = ids_case.merged_ids.data();  // per-depth slices are selected below
        in.dots = nullptr;
        in.seqs = seqs;
        in.counts = counts;
        in.target_k = target_k;
        // Build per-depth packed ids and dots for the whole batch.
        std::vector<uint32_t> depth_ids(size_t(bs) * in.k_cand);
        std::vector<float> depth_dots(size_t(bs) * in.k_cand);
        for (uint32_t b = 0; b < bs; ++b) {
            const uint32_t *one = case_depth_ids(ids_case, b, depth);
            std::memcpy(depth_ids.data() + size_t(b) * in.k_cand, one,
                        size_t(in.k_cand) * sizeof(uint32_t));
            std::memcpy(depth_dots.data() + size_t(b) * in.k_cand,
                        dots[depth][b].data(), size_t(in.k_cand) * sizeof(float));
        }
        in.ids = depth_ids.data();
        in.dots = depth_dots.data();
        DepthOutcome bo = baseline_tail_depth(w, in, v, greedy, min_cum_prob, step_id, depth,
                                              b_active, bcum.data(), sum.b_stats);
        DepthOutcome co = candidate_tail_depth(w, in, v, greedy, min_cum_prob, depth, c_active,
                                               sum.c_stats);
        sum.b_st = bo.st;
        sum.c_st = co.st;
        if (bo.st != co.st) {
            sum.matched = false;
            break;
        }
        if (bo.st != ST_OK) {
            if (bo.active_mask != co.active_mask ||
                bo.processed != co.processed) {
                sum.matched = false;
            }
            break;
        }
        if (bo.active_mask != co.active_mask || bo.processed != co.processed) {
            sum.matched = false;
        }
        for (uint32_t b = 0; b < bs; ++b) {
            if (!bo.processed[b]) continue;
            if (co.processed[b] != bo.processed[b] || bo.tokens[b] != co.tokens[b]) {
                sum.matched = false;
            }
            if (!greedy) {
                if (bo.has_sparse[b] != co.has_sparse[b] ||
                    !same_sparse_bits(bo.sparse[b], co.sparse[b])) {
                    sum.matched = false;
                }
            }
            bstate[b].pending_drafts[depth] = bo.tokens[b];
            cstate[b].pending_drafts[depth] = co.tokens[b];
            bstate[b].pending_count = depth + 1u;
            cstate[b].pending_count = depth + 1u;
            bstate[b].deterministic = greedy;
            cstate[b].deterministic = greedy;
        }
        bcum = bo.cum_prob;
        ccum = co.cum_prob;
        b_active = bo.active_mask;
        c_active = co.active_mask;
    }
    for (uint32_t b = 0; b < bs; ++b) {
        if (bstate[b].pending_count != cstate[b].pending_count ||
            bstate[b].pending_drafts != cstate[b].pending_drafts ||
            bstate[b].deterministic != cstate[b].deterministic) {
            sum.matched = false;
        }
    }
    return sum;
}

// ---------------------------------------------------------------------------
// Tests and negative controls.
// ---------------------------------------------------------------------------

struct TestLog {
    uint64_t checks = 0;
    uint64_t failures = 0;
    std::ostringstream out;
    void check(bool ok, const std::string &name) {
        ++checks;
        if (!ok) {
            ++failures;
            out << "FAIL " << name << "\n";
        }
    }
};

void log_geometry(TestLog &t) {
    const VocabSizes v = make_vocab_sizes();
    t.check(v.size[0] == 43104 && v.size[1] == 43104 && v.size[2] == 43072,
            "vocab split32 extents");
    t.check(v.off[0] == 0 && v.off[1] == 43104 && v.off[2] == 86208, "vocab split offsets");
    int core_ext[3];
    split32_extents(int(kDspine2CoreK), core_ext);
    t.check(core_ext[0] == 2752 && core_ext[1] == 2720 && core_ext[2] == 2720,
            "core split32 extents");
}

void test_merge_and_pass1(TestLog &t, const CaseIds &case16) {
    // Unordered merge output must match the true winner set, preserve bits, and be unsorted.
    Gen g(0x5150D592ULL);
    for (int trial = 0; trial < 12; ++trial) {
        constexpr uint32_t k = kDspine2Pass1TopK;
        std::vector<uint32_t> rids(3 * k);
        std::vector<float> rvals(3 * k);
        std::vector<std::pair<float, uint32_t>> ref;
        for (uint32_t r = 0; r < 3u; ++r) {
            for (uint32_t i = 0; i < k; ++i) {
                uint32_t id = r * 43104u + ((i * 97u + uint32_t(trial) * 31u) % 43104u);
                float val = (trial % 3 == 0) ? float(int((r * 131u + i * 17u) % 11u) - 5) * 0.25f
                                             : g.uniform(-12.0f, 12.0f);
                rids[r * k + i] = id;
                rvals[r * k + i] = val;
                ref.push_back({val, id});
            }
        }
        // Add filtered sentinels/nonfinite entries into the first row.
        rids[0] = UINT32_MAX;
        rvals[0] = 99.0f;
        rids[1] = 12345u;
        rvals[1] = NAN;
        // Rebuild reference with filtered entries.
        ref.clear();
        for (uint32_t r = 0; r < 3u; ++r)
            for (uint32_t i = 0; i < k; ++i)
                if (rids[r * k + i] != UINT32_MAX && std::isfinite(rvals[r * k + i]))
                    ref.push_back({rvals[r * k + i], rids[r * k + i]});
        std::sort(ref.begin(), ref.end(), [](const auto &a, const auto &b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::vector<uint32_t> oids(k), uids(k);
        std::vector<float> ovals(k), uvals(k);
        dspine2_merge_topk(rids.data(), rvals.data(), 1, k, k, oids.data(), ovals.data(), true);
        dspine2_merge_topk(rids.data(), rvals.data(), 1, k, k, uids.data(), uvals.data(), false);
        bool ordered_ok = true;
        for (uint32_t i = 0; i < k; ++i) {
            if (oids[i] != ref[i].second || ovals[i] != ref[i].first) ordered_ok = false;
        }
        t.check(ordered_ok, "ordered merge matches sorted reference");
        std::vector<std::pair<float, uint32_t>> got;
        got.reserve(k);
        for (uint32_t i = 0; i < k; ++i) got.push_back({uvals[i], uids[i]});
        std::sort(got.begin(), got.end(), [](const auto &a, const auto &b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        bool set_ok = true;
        for (uint32_t i = 0; i < k; ++i)
            if (got[i].first != ref[i].first || got[i].second != ref[i].second) set_ok = false;
        t.check(set_ok, "unordered merge winner set exact");
        uint32_t inversions = 0;
        for (uint32_t i = 1; i < k; ++i)
            if (uvals[i] > uvals[i - 1]) ++inversions;
        t.check(trial == 0 ? inversions > 0 : true, "unordered merge output is unsorted");
    }
    // Signed zero preservation.
    {
        constexpr uint32_t k = 16;
        std::vector<uint32_t> zids(3 * k, UINT32_MAX), oids(k), uids(k);
        std::vector<float> zvals(3 * k, -INFINITY), ovals(k), uvals(k);
        for (uint32_t r = 0; r < 3u; ++r)
            for (uint32_t i = 0; i < k; ++i) {
                zids[r * k + i] = r * 100u + i;
                zvals[r * k + i] = ((i + r) & 1u) ? -0.0f : 0.0f;
            }
        dspine2_merge_topk(zids.data(), zvals.data(), 1, k, k, oids.data(), ovals.data(), true);
        dspine2_merge_topk(zids.data(), zvals.data(), 1, k, k, uids.data(), uvals.data(), false);
        bool zero_ok = true;
        for (uint32_t i = 0; i < k; ++i) {
            if (oids[i] != i) zero_ok = false;
            uint32_t exp = (i & 1u) ? 0x80000000u : 0u;
            if (fbits(ovals[i]) != exp) zero_ok = false;
        }
        std::vector<uint8_t> seen(k, 0);
        for (uint32_t i = 0; i < k; ++i) {
            if (uids[i] >= k || seen[uids[i]]) zero_ok = false;
            else seen[uids[i]] = 1;
            uint32_t exp = (uids[i] < k && (uids[i] & 1u)) ? 0x80000000u : 0u;
            if (fbits(uvals[i]) != exp) zero_ok = false;
        }
        t.check(zero_ok, "merge signed zero bits and filtering");
    }
    // Pass-1 unordered output from production-shaped rows is not sorted.
    {
        uint32_t inv = 0;
        const float *vals = case16.merged_vals.data();
        for (uint32_t i = 1; i < kDspine2Pass1TopK; ++i)
            if (vals[i] > vals[i - 1]) ++inv;
        t.check(inv > 0, "production-shaped Pass-1 unordered order used");
        // Verify generated merged rows are exact top-k sets.
        const float *row = case16.merged_vals.data();
        bool sorted_by_desc = true;
        for (uint32_t i = 1; i < kDspine2Pass1TopK; ++i)
            if (row[i] > row[i - 1]) sorted_by_desc = false;
        t.check(!sorted_by_desc, "production-shaped row deliberately unsorted");
    }
}

void test_select_and_early_stop(TestLog &t) {
    SeqParams s0{};
    s0.temperature = 0.f;
    s0.top_p = 1.f;
    s0.top_k = 0;
    s0.seed = 123;
    s0.seq_id = 101;
    s0.emitted = 5;
    const uint32_t ids[5] = {42u, 17u, UINT32_MAX, 9u, 99u};
    const float peaked[5] = {10.f, 0.f, 99.f, 0.f, NAN};
    SelectResult a = baseline_select_token(s0, ids, peaked, 5, true, 1, 0, false, true);
    t.check(a.st == ST_OK && a.tok == 42 && a.prob > 0.999 && a.prob <= 1.0,
            "greedy peaked top-1 probability");
    const float tied[5] = {2.f, 2.f, 10.f, 2.f, INFINITY};
    SelectResult b = baseline_select_token(s0, ids, tied, 5, true, 1, 0, false, true);
    t.check(b.st == ST_OK && b.tok == 9 && std::fabs(b.prob - (1.0 / 3.0)) < 1e-9,
            "greedy ties and invalid score filtering");
    s0.temperature = 0.8f;
    s0.top_p = 1.f;
    s0.top_k = 0;
    uint32_t sid[5] = {3u, 2u, UINT32_MAX, 1u, 4u};
    const float scores[5] = {3.f, 2.5f, 100.f, 1.f, -INFINITY};
    SelectResult c = baseline_select_token(s0, sid, scores, 5, false, 7, 2, true, true);
    t.check(c.st == ST_OK && c.has_sparse && c.sparse.count == 3, "sampled sparse valid count");
    bool found = false;
    for (uint32_t i = 0; i < c.sparse.count; ++i)
        if (c.sparse.ids[i] == c.tok) {
            t.check(dbits64(c.sparse.probs[i]) == dbits64(c.prob), "sampled sparse prob match");
            found = true;
        }
    t.check(found, "sampled sparse token present");

    // Threshold equality continues, one ULP below stops (dspine2_update_greedy_active).
    uint32_t counts2[2] = {8u, 8u};
    double cum[2] = {1.0, 1.0};
    double p_eq[2] = {0.5, 0.9};
    uint32_t mask = 0x3u;
    baseline_update_greedy_active(2, counts2, 0, p_eq, 0.5, cum, mask);
    t.check(mask == 0x3u, "greedy threshold equality continues");
    double cum_lo[2] = {1.0, 1.0};
    double p_lo[2] = {std::nextafter(0.5, 0.0), 0.9};
    uint32_t mask_lo = 0x3u;
    baseline_update_greedy_active(2, counts2, 0, p_lo, 0.5, cum_lo, mask_lo);
    t.check(mask_lo == 0x2u, "greedy threshold one ULP below stops");
    t.check(!candidate_qualified(true, 0.5, nullptr, 1), "greedy early-stop not qualified");
    t.check(!candidate_qualified(true, double(0.30f), nullptr, 1), "default greedy not qualified");
    t.check(candidate_qualified(true, 0.0, nullptr, 1), "greedy min_cum=0 qualified");

    // Sampled top_p threshold boundary is data-dependent; only top_k=1 is statically safe.
    float uniform4[4] = {0.f, 0.f, 0.f, 0.f};
    std::vector<double> p4;
    build_distribution(uniform4, 4, 1.f, 0u, 0.25f, p4);
    uint32_t pos4 = 0;
    for (double p : p4) pos4 += p > 0.0 ? 1 : 0;
    t.check(pos4 == 1, "top_p=1/n boundary yields one-hot for uniform4");
    build_distribution(uniform4, 4, 1.f, 0u, std::nextafter(0.25f, 1.f), p4);
    uint32_t pos4b = 0;
    for (double p : p4) pos4b += p > 0.0 ? 1 : 0;
    t.check(pos4b == 2, "top_p just above 1/n is not one-hot");
}

void test_single_decision_positive(TestLog &t, const CaseIds &case1, const CaseIds &case2,
                                   const CaseIds &case4, const CaseIds &case8,
                                   const CaseIds &case16) {
    const uint32_t all_counts8[16] = {8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8};
    const uint32_t varied_counts[4] = {2, 8, 1, 5};
    Gen g(0xC0FFEEULL);
    // Greedy min_cum=0 across batches, patterns, worlds.
    for (uint32_t bs : {1u, 2u, 4u, 8u, 16u}) {
        const CaseIds &c = bs == 1 ? case1
                          : bs == 2 ? case2
                          : bs == 4 ? case4
                          : bs == 8 ? case8
                                    : case16;
        SeqParams seqs[16]{};
        for (uint32_t b = 0; b < bs; ++b) {
            seqs[b].temperature = 0.f;
            seqs[b].top_p = 1.f;
            seqs[b].top_k = 0;
            seqs[b].seed = 0x1234ULL + b;
            seqs[b].seq_id = 100 + b;
            seqs[b].emitted = b + 3;
        }
        const uint32_t *counts = bs == 4 ? varied_counts : all_counts8;
        uint32_t target_k[16];
        for (uint32_t b = 0; b < bs; ++b) target_k[b] = counts[b];
        for (int pat = 0; pat < 4; ++pat) {
            std::vector<std::array<std::vector<float>, 16>> dots(8);
            for (uint32_t d = 1; d < 8; ++d)
                for (uint32_t b = 0; b < bs; ++b)
                    dots[d][b] = make_dots(g, 1, kDspine2Pass1TopK, DotPattern(pat));
            uint32_t max_count = 0;
            for (uint32_t b = 0; b < bs; ++b) max_count = std::max(max_count, target_k[b]);
            DiffSummary s = differential_sequence(c, bs, max_count, seqs, counts, dots, target_k,
                                                  true, 0.0, 77 + pat, unsigned(pat & 7));
            t.check(s.b_st == ST_OK && s.c_st == ST_OK && s.matched,
                    "greedy qualified differential exact");
            t.check(s.c_stats.allreduce_calls_per_rank == 0 &&
                        s.c_stats.inline_calls_per_rank >= 1u &&
                        s.b_stats.allreduce_calls_per_rank ==
                            s.c_stats.inline_calls_per_rank &&
                        s.b_stats.inline_calls_per_rank ==
                            s.c_stats.inline_calls_per_rank,
                    "greedy counters replaced per-depth allreduce + inline");
        }
    }
    // Sampled top_k=1 across temperatures/top_p and worlds.
    const float temps[] = {0.05f, 0.7f, 1.f, 2.5f, 1.0e5f, std::numeric_limits<float>::infinity()};
    const float topps[] = {1.f, 0.f, 0.95f, 0.5f, 1e-3f};
    for (uint32_t bs : {1u, 2u, 4u, 8u, 16u}) {
        const CaseIds &c = bs == 1 ? case1
                          : bs == 2 ? case2
                          : bs == 4 ? case4
                          : bs == 8 ? case8
                                    : case16;
        for (int ti = 0; ti < 6; ++ti) {
            SeqParams seqs[16]{};
            for (uint32_t b = 0; b < bs; ++b) {
                seqs[b].temperature = temps[(ti + int(b)) % 6];
                seqs[b].top_p = topps[(ti + int(b)) % 5];
                seqs[b].top_k = 1;
                seqs[b].seed = 0xABC000ULL + uint64_t(ti) * 17 + b;
                seqs[b].seq_id = 200 + b;
                seqs[b].emitted = uint32_t(ti) + b;
            }
            const uint32_t *counts = bs == 4 ? varied_counts : all_counts8;
            uint32_t target_k[16];
            for (uint32_t b = 0; b < bs; ++b) target_k[b] = counts[b];
            for (int pat = 0; pat < 4; ++pat) {
                std::vector<std::array<std::vector<float>, 16>> dots(8);
                for (uint32_t d = 1; d < 8; ++d)
                    for (uint32_t b = 0; b < bs; ++b)
                        dots[d][b] = make_dots(g, 1, kDspine2Pass1TopK, DotPattern(pat));
                const double min_cum = (ti % 2 == 0) ? 0.0 : double(0.30f);
                DiffSummary s = differential_sequence(c, bs, 8, seqs, counts, dots, target_k, false,
                                                      min_cum, 99 + ti, unsigned(ti & 7));
                t.check(s.b_st == ST_OK && s.c_st == ST_OK && s.matched,
                        "sampled top_k=1 qualified differential exact");
            }
        }
    }
}

void test_capacity_and_payload(TestLog &t) {
    t.check(kCandPayloadBytes == 92u, "candidate payload 92 bytes");
    t.check(4u + 16u * 6u > kInlineMaxBytes, "naive 6-byte records overflow inline limit");
    t.check(kDspine2MaxP1 == 131072u && kDspine2MaxTail == 114688u &&
                kDspine2MaxScores == 16384u,
            "DSpine2 host capacity constants");
    t.check(kDspine2HostStageBytes == 3080192u, "host stage byte count");
    Gen g(0x9090ULL);
    for (uint32_t bs = 1; bs <= 16; ++bs) {
        CandPayload p{};
        p.status = bs % 3 == 0 ? ST_HIP : ST_OK;
        for (uint32_t b = 0; b < 16; ++b) {
            p.rec[b].score = g.uniform(-1e6f, 1e6f);
            p.rec[b].slot = uint16_t((g.next() % 1024u));
            p.rec[b].valid = (g.next() & 1u) != 0;
            p.rec[b].active = (g.next() & 1u) != 0;
        }
        auto bytes = encode_candidate_payload(p);
        CandPayload q{};
        Status ds = decode_candidate_payload(bytes.data(), bytes.size(), q);
        bool ok = ds == ST_OK && q.status == p.status;
        for (int i = 0; i < 16 && ok; ++i) {
            if (fbits(q.rec[i].score) != fbits(p.rec[i].score) ||
                q.rec[i].slot != p.rec[i].slot || q.rec[i].valid != p.rec[i].valid ||
                q.rec[i].active != p.rec[i].active)
                ok = false;
        }
        t.check(ok, "candidate payload roundtrip bs=" + std::to_string(bs));
    }
    // Raw score bit preservation, including special values.
    {
        CandPayload p{};
        p.status = ST_OK;
        const float specials[8] = {NAN,
                                   INFINITY,
                                   -INFINITY,
                                   -0.0f,
                                   0.0f,
                                   std::numeric_limits<float>::denorm_min(),
                                   -std::numeric_limits<float>::max(),
                                   std::numeric_limits<float>::max()};
        for (int i = 0; i < 16; ++i) {
            p.rec[i].score = specials[i % 8];
            p.rec[i].slot = uint16_t((i * 73) & 1023);
            p.rec[i].valid = (i & 1) != 0;
            p.rec[i].active = (i & 2) != 0;
        }
        auto bytes = encode_candidate_payload(p);
        CandPayload q{};
        Status ds = decode_candidate_payload(bytes.data(), bytes.size(), q);
        bool ok = ds == ST_OK;
        for (int i = 0; i < 16 && ok; ++i) {
            if (fbits(q.rec[i].score) != fbits(p.rec[i].score) ||
                q.rec[i].slot != p.rec[i].slot || q.rec[i].valid != p.rec[i].valid ||
                q.rec[i].active != p.rec[i].active)
                ok = false;
        }
        t.check(ok, "candidate payload preserves special raw FP32 bits");
    }
    // Shape validation.
    BatchInputs in{};
    in.bs = 17;
    in.k_cand = 1024;
    CandPayload dummy{};
    (void)dummy;
    TransportStats stats{};
    World w = make_world(0);
    DepthOutcome od = candidate_tail_depth(w, in, make_vocab_sizes(), true, 0.0, 1, 1, stats);
    t.check(od.st == ST_INVALID, "bs=17 rejected at capacity");
    t.out << "Geometry/capacity table (per-rank logical values):\n";
    t.out << "bs  pass1_pkt_B  tail_score_B  allreduce_rounds  baseline_calls  baseline_waits  "
             "candidate_calls  candidate_waits  baseline_agree_B  candidate_inline_B  "
             "candidate_host_readback_B  candidate_fused_readback_B\n";
    for (uint32_t bs = 1; bs <= 16; ++bs) {
        size_t pass1_pkt = size_t(bs) * kDspine2Block * kDspine2Pass1TopK * 8u;
        size_t tail_score = size_t(bs) * kDspine2Pass1TopK * 4u;
        uint32_t rounds = tail_score >= kPrefillModeBytes ? 2u : 1u;
        t.out << bs << " " << pass1_pkt << " " << tail_score << " " << rounds << " "
              << (2u) << " " << (3u) << " " << (1u) << " " << (2u) << " "
              << kBaselineAgreePayloadBytes << " " << kCandPayloadBytes << " "
              << (size_t(bs) * kDspine2Pass1TopK * 4u) << " " << (size_t(bs) * 8u) << "\n";
    }
}

void test_invalid_slots_and_shape(TestLog &t, const CaseIds &case1) {
    const VocabSizes v = make_vocab_sizes();
    const World w = make_world(3);
    Gen g(0x123456ULL);
    std::vector<uint32_t> ids(case_depth_ids(case1, 0, 1),
                              case_depth_ids(case1, 0, 1) + kDspine2Pass1TopK);
    std::vector<float> dots = make_dots(g, 1, kDspine2Pass1TopK, DotPattern::Uniform);
    ids[0] = UINT32_MAX;
    ids[17] = uint32_t(kVocab);
    ids[1023] = uint32_t(kVocab) + 9u;
    dots[0] = NAN;
    dots[17] = INFINITY;
    dots[1023] = -INFINITY;
    uint32_t counts[1] = {2u};
    uint32_t tk[1] = {2u};
    BatchInputs in{};
    in.bs = 1;
    in.k_cand = kDspine2Pass1TopK;
    in.ids = ids.data();
    in.dots = dots.data();
    in.counts = counts;
    in.target_k = tk;
    SeqParams gsp{};
    gsp.temperature = 0.f;
    gsp.top_p = 1.f;
    gsp.top_k = 0;
    gsp.seed = 11;
    gsp.seq_id = 7;
    gsp.emitted = 2;
    in.seqs = &gsp;
    TransportStats bs{}, cs{};
    DepthOutcome bo = baseline_tail_depth(w, in, v, true, 0.0, 9, 1, 1u, nullptr, bs);
    DepthOutcome co = candidate_tail_depth(w, in, v, true, 0.0, 1, 1u, cs);
    t.check(bo.st == ST_OK && co.st == ST_OK && bo.tokens[0] == co.tokens[0] &&
                bo.tokens[0] < uint32_t(kVocab),
            "greedy ignores invalid slots and nonfinite invalid scores");
    SeqParams ssp{};
    ssp.temperature = 0.7f;
    ssp.top_p = 0.95f;
    ssp.top_k = 1u;
    ssp.seed = 13;
    ssp.seq_id = 8;
    ssp.emitted = 4;
    in.seqs = &ssp;
    TransportStats bss{}, css{};
    DepthOutcome bso = baseline_tail_depth(w, in, v, false, 0.0, 9, 1, 1u, nullptr, bss);
    DepthOutcome cso = candidate_tail_depth(w, in, v, false, 0.0, 1, 1u, css);
    t.check(bso.st == ST_OK && cso.st == ST_OK && bso.tokens[0] == cso.tokens[0] &&
                bso.has_sparse[0] && cso.has_sparse[0] &&
                same_sparse_bits(bso.sparse[0], cso.sparse[0]),
            "sampled top_k=1 with invalid slots matches sparse Q");
    t.check(cso.sparse[0].count == kDspine2Pass1TopK - 3u,
            "sampled sparse Q excludes invalid ids exactly");
    // All invalid ids fail with E_HIP on both paths.
    const uint32_t all_bad_ids[2] = {UINT32_MAX, uint32_t(kVocab)};
    const float all_bad_dots[2] = {1.0f, 2.0f};
    uint32_t c2[1] = {2u};
    BatchInputs bad_in{};
    bad_in.bs = 1;
    bad_in.k_cand = 2;
    bad_in.ids = all_bad_ids;
    bad_in.dots = all_bad_dots;
    bad_in.seqs = &gsp;
    bad_in.counts = c2;
    bad_in.target_k = tk;
    TransportStats x1{}, x2{};
    DepthOutcome bg = baseline_tail_depth(w, bad_in, v, true, 0.0, 9, 1, 1u, nullptr, x1);
    DepthOutcome cg = candidate_tail_depth(w, bad_in, v, true, 0.0, 1, 1u, x2);
    t.check(bg.st == ST_HIP && cg.st == ST_HIP, "all-invalid greedy fails E_HIP");
    bad_in.seqs = &ssp;
    TransportStats x3{}, x4{};
    DepthOutcome bsamp = baseline_tail_depth(w, bad_in, v, false, 0.0, 9, 1, 1u, nullptr, x3);
    DepthOutcome csamp = candidate_tail_depth(w, bad_in, v, false, 0.0, 1, 1u, x4);
    t.check(bsamp.st == ST_HIP && csamp.st == ST_HIP, "all-invalid sampled fails E_HIP");
    // Shape/capacity rejection before dereference.
    BatchInputs large{};
    large.bs = 1;
    large.k_cand = kDspine2Pass1TopK + 1;
    uint32_t one = 0;
    float onef = 0.f;
    uint32_t onec[1] = {1u};
    uint32_t onet[1] = {1u};
    large.ids = &one;
    large.dots = &onef;
    large.seqs = &gsp;
    large.counts = onec;
    large.target_k = onet;
    TransportStats x5{};
    DepthOutcome over = candidate_tail_depth(w, large, v, true, 0.0, 1, 1u, x5);
    t.check(over.st == ST_INVALID, "k_cand>1024 rejected");
    SeqParams bad_topk = ssp;
    bad_topk.top_k = 2u;
    in.seqs = &bad_topk;
    TransportStats x6{};
    DepthOutcome unq = candidate_tail_depth(w, in, v, false, 0.0, 1, 1u, x6);
    t.check(unq.st == ST_INVALID, "sampled top_k!=1 rejected by candidate dispatch");
}

void test_negative_controls(TestLog &t, const CaseIds &case1) {
    const VocabSizes v = make_vocab_sizes();
    const World w = make_world(0);
    Gen g(0xBADF00DULL);
    const uint32_t *ids = case_depth_ids(case1, 0, 1);

    // 1. Greedy rank-block double sum counterexample.
    {
        bool found = false;
        for (int trial = 0; trial < 200 && !found; ++trial) {
            auto dots = make_dots(g, 1, kDspine2Pass1TopK, DotPattern::Uniform);
            std::array<float, kDspine2Pass1TopK> merged{};
            for (uint32_t c = 0; c < kDspine2Pass1TopK; ++c) {
                uint32_t id = ids[c];
                if (id >= uint32_t(kVocab)) {
                    merged[c] = -INFINITY;
                    continue;
                }
                int ow = owner_of_id(id, v);
                float p0 = ow == 0 ? dots[c] : 0.f;
                float p1 = ow == 1 ? dots[c] : 0.f;
                float p2 = ow == 2 ? dots[c] : 0.f;
                merged[c] = (p0 + p1) + p2;
            }
            float best_v = -INFINITY;
            for (float x : merged)
                if (std::isfinite(x) && x > best_v) best_v = x;
            double d_base = 0.0;
            for (float x : merged)
                if (std::isfinite(x)) d_base += std::exp(double(x) - double(best_v));
            double s_rank[3] = {0.0, 0.0, 0.0};
            for (uint32_t c = 0; c < kDspine2Pass1TopK; ++c) {
                float x = merged[c];
                if (!std::isfinite(x)) continue;
                int ow = owner_of_id(ids[c], v);
                s_rank[ow] += std::exp(double(x) - double(best_v));
            }
            double d_block = (s_rank[0] + s_rank[1]) + s_rank[2];
            double p_base = 1.0 / d_base;
            double p_naive = 1.0 / d_block;
            if (p_base == p_naive) continue;
            // Find a threshold strictly between the two probabilities.
            double thr = std::nextafter(p_base, p_naive);
            bool base_stops = p_base < thr;
            bool naive_stops = p_naive < thr;
            if (base_stops == naive_stops) {
                long double mid = ((long double)p_base + (long double)p_naive) / 2.0L;
                thr = double(mid);
                base_stops = p_base < thr;
                naive_stops = p_naive < thr;
            }
            if (base_stops == naive_stops) continue;
            uint32_t counts[1] = {2u};
            double cum_b[1] = {1.0}, cum_n[1] = {1.0};
            uint32_t mask_b = 1u, mask_n = 1u;
            baseline_update_greedy_active(1, counts, 0, &p_base, thr, cum_b, mask_b);
            baseline_update_greedy_active(1, counts, 0, &p_naive, thr, cum_n, mask_n);
            t.check(mask_b != mask_n, "greedy partial-sum counterexample flips stop");
            t.out << "Negative greedy partial-sum (trial " << trial << "): "
                  << "p_base=" << std::setprecision(17) << p_base
                  << " p_naive=" << p_naive << " threshold=" << thr << " masks=" << mask_b
                  << "/" << mask_n << "\n";
            found = true;
        }
        t.check(found, "greedy partial-sum counterexample found");
    }

    // 2. Sampled partial normalization and sparse-Q probability divergence.
    {
        SeqParams sp{};
        sp.temperature = 0.7f;
        sp.top_p = 1.f;
        sp.top_k = 0u;
        sp.seed = 0x51u;
        sp.seq_id = 1;
        sp.emitted = 0;
        auto dots = make_dots(g, 1, kDspine2Pass1TopK, DotPattern::Uniform);
        std::array<float, kDspine2Pass1TopK> merged{};
        for (uint32_t c = 0; c < kDspine2Pass1TopK; ++c) {
            uint32_t id = ids[c];
            int ow = owner_of_id(id, v);
            if (id >= uint32_t(kVocab)) {
                merged[c] = -INFINITY;
            } else {
                float p0 = ow == 0 ? dots[c] : 0.f;
                float p1 = ow == 1 ? dots[c] : 0.f;
                float p2 = ow == 2 ? dots[c] : 0.f;
                merged[c] = (p0 + p1) + p2;
            }
        }
        SelectResult sr = baseline_select_token(sp, ids, merged.data(), kDspine2Pass1TopK, false,
                                                3, 1, true, true);
        t.check(sr.st == ST_OK, "sampled negative baseline success");
        std::vector<uint32_t> valid_ids;
        std::vector<float> valid_scores;
        for (uint32_t c = 0; c < kDspine2Pass1TopK; ++c) {
            if (ids[c] < uint32_t(kVocab) && std::isfinite(merged[c])) {
                valid_ids.push_back(ids[c]);
                valid_scores.push_back(merged[c]);
            }
        }
        std::vector<double> probs_base;
        build_distribution(valid_scores.data(), int(valid_scores.size()), sp.temperature, sp.top_k,
                           sp.top_p, probs_base);
        double inv_t = 1.0 / double(std::max(sp.temperature, 1e-5f));
        double maxv = double(valid_scores[0]) * inv_t;
        for (float x : valid_scores) maxv = std::max(maxv, double(x) * inv_t);
        double s_rank[3] = {0.0, 0.0, 0.0};
        std::vector<double> terms(valid_scores.size());
        for (size_t i = 0; i < valid_scores.size(); ++i) {
            terms[i] = std::exp(double(valid_scores[i]) * inv_t - maxv);
            int ow = owner_of_id(valid_ids[i], v);
            s_rank[ow] += terms[i];
        }
        double d_block = (s_rank[0] + s_rank[1]) + s_rank[2];
        std::vector<double> probs_naive(valid_scores.size());
        for (size_t i = 0; i < valid_scores.size(); ++i) probs_naive[i] = terms[i] / d_block;
        bool prob_diff = false;
        for (size_t i = 0; i < probs_base.size(); ++i)
            if (dbits64(probs_base[i]) != dbits64(probs_naive[i])) prob_diff = true;
        t.check(prob_diff, "sampled naive partial normalization changes probs");
        // Construct a draw that separates the two cumulative boundaries.
        double acc_b = 0.0, acc_n = 0.0;
        uint32_t tok_b = 0, tok_n = 0;
        bool draw_found = false;
        for (size_t i = 0; i < probs_base.size(); ++i) {
            acc_b += probs_base[i];
            acc_n += probs_naive[i];
            if (dbits64(acc_b) == dbits64(acc_n)) continue;
            double lo = std::min(acc_b, acc_n);
            double hi = std::max(acc_b, acc_n);
            double u = lo + (hi - lo) / 2.0;
            uint32_t ub = sample_distribution_abs(probs_base, u);
            uint32_t un = sample_distribution_abs(probs_naive, u);
            if (ub != un) {
                tok_b = ub;
                tok_n = un;
                draw_found = true;
                t.out << "Negative sampled partial sum: first differing prefix idx=" << i
                      << " acc_base=" << std::setprecision(17) << acc_b
                      << " acc_naive=" << acc_n << " tokens=" << tok_b << "/" << tok_n << "\n";
                break;
            }
        }
        t.check(draw_found, "sampled partial-sum adverse draw flips token");
        t.check(!candidate_qualified(false, 0.0, &sp, 1),
                "sampled non-top_k=1 not qualified");
    }

    // 3. Sampled top_k=1 tie order on unsorted candidates and temperature=+inf.
    {
        uint32_t tie_ids[3] = {900u, 100u, 500u};
        float tie_scores[3] = {2.0f, 2.0f, 2.0f};
        SeqParams sp{};
        sp.temperature = 1.0f;
        sp.top_p = 1.0f;
        sp.top_k = 1u;
        sp.seed = 7;
        sp.seq_id = 9;
        sp.emitted = 3;
        SelectResult base = baseline_select_token(sp, tie_ids, tie_scores, 3, false, 5, 1, true,
                                                  false);
        uint32_t naive_tok = 999999;
        for (uint32_t i = 0; i < 3; ++i)
            if (!std::isfinite(tie_scores[i]) || tie_ids[i] >= uint32_t(kVocab)) continue;
            else if (naive_tok == 999999 || tie_ids[i] < naive_tok) naive_tok = tie_ids[i];
        t.check(base.st == ST_OK && base.tok == 900u && naive_tok == 100u &&
                    base.tok != naive_tok,
                "sampled tie-order negative control");
        BatchInputs in{};
        uint32_t counts[1] = {2u};
        uint32_t tk[1] = {2u};
        float dots[3] = {2.0f, 2.0f, 2.0f};
        in.bs = 1;
        in.k_cand = 3;
        in.ids = tie_ids;
        in.dots = dots;
        in.seqs = &sp;
        in.counts = counts;
        in.target_k = tk;
        TransportStats st{};
        DepthOutcome co = candidate_tail_depth(w, in, v, false, 0.0, 1, 1u, st);
        t.check(co.st == ST_OK && co.tokens[0] == 900u,
                "candidate matches sampled tie order");
        // temperature = +inf makes all double(score)*inv_t keys equal zero; baseline picks
        // the earliest valid candidate, not the larger raw score.
        sp.temperature = std::numeric_limits<float>::infinity();
        uint32_t inf_ids[2] = {10u, 20u};
        float inf_scores[2] = {1.0f, 5.0f};
        SelectResult inf_base = baseline_select_token(sp, inf_ids, inf_scores, 2, false, 5, 1,
                                                      false, false);
        t.check(inf_base.st == ST_OK && inf_base.tok == 10u,
                "temperature=+inf baseline picks earliest slot");
        in.k_cand = 2;
        in.ids = inf_ids;
        float dots2[2] = {1.0f, 5.0f};
        in.dots = dots2;
        DepthOutcome co_inf = candidate_tail_depth(w, in, v, false, 0.0, 1, 1u, st);
        t.check(co_inf.st == ST_OK && co_inf.tokens[0] == 10u,
                "candidate matches temperature=+inf tie");
    }

    // 4. Non-finite valid candidate score: greedy skip matches decision; sampled fails closed.
    {
        uint32_t nf_ids[2] = {10u, 50000u};
        float nf_dots[2] = {NAN, 1.0f};
        SeqParams gsp{};
        gsp.temperature = 0.f;
        gsp.top_p = 1.f;
        gsp.top_k = 0;
        gsp.seed = 1;
        gsp.seq_id = 2;
        gsp.emitted = 0;
        SelectResult gb = baseline_select_token(gsp, nf_ids, nf_dots, 2, true, 1, 1, false, false);
        t.check(gb.st == ST_OK && gb.tok == 50000u, "greedy baseline skips nonfinite score");
        BatchInputs in{};
        uint32_t counts[1] = {2u};
        uint32_t tk[1] = {2u};
        in.bs = 1;
        in.k_cand = 2;
        in.ids = nf_ids;
        in.dots = nf_dots;
        in.seqs = &gsp;
        in.counts = counts;
        in.target_k = tk;
        TransportStats st{};
        DepthOutcome gc = candidate_tail_depth(w, in, v, true, 0.0, 1, 1u, st);
        t.check(gc.st == ST_OK && gc.tokens[0] == 50000u,
                "greedy candidate skips nonfinite score");
        SeqParams ssp = gsp;
        ssp.temperature = 1.f;
        ssp.top_k = 1u;
        SelectResult sb = baseline_select_token(ssp, nf_ids, nf_dots, 2, false, 1, 1, true, false);
        t.check(sb.st == ST_OK && sb.sparse.count == 1 && sb.sparse.ids[0] == 50000u,
                "sampled baseline excludes nonfinite score from sparse Q");
        BatchInputs sin = in;
        sin.seqs = &ssp;
        DepthOutcome sc = candidate_tail_depth(w, sin, v, false, 0.0, 1, 1u, st);
        t.check(sc.st == ST_HIP, "sampled candidate fails closed on nonfinite score");
    }

    // 5. Status consensus and malformed records.
    {
        std::array<Status, 3> codes = {ST_HIP, ST_OK, ST_PROTOCOL};
        StepAgree empty{};
        std::array<StepAgree, 3> payloads = {empty, empty, empty};
        TransportStats st{};
        AgreeResult ar = baseline_agree_exchange(w, codes, payloads, 0, st);
        t.check(ar.st == ST_HIP, "baseline agreement min nonzero status");
        CandPayload p0{}, p1{}, p2{};
        p0.status = ST_HIP;
        p1.status = ST_OK;
        p2.status = ST_PROTOCOL;
        std::array<CandPayload, 3> cp = {p0, p1, p2};
        BatchInputs in{};
        in.bs = 1;
        in.k_cand = 2;
        uint32_t dummy_ids[2] = {10u, 50000u};
        uint32_t dummy_counts[1] = {2u};
        uint32_t dummy_tk[1] = {2u};
        in.ids = dummy_ids;
        in.counts = dummy_counts;
        in.target_k = dummy_tk;
        SeqParams sp{};
        sp.top_k = 1;
        in.seqs = &sp;
        CandDecision cd = candidate_combine(in, v, false, 0.0, 1, 1, cp);
        t.check(cd.st == ST_HIP, "candidate status consensus min nonzero");
        // Malformed slot out of range.
        p0 = CandPayload{};
        p1 = CandPayload{};
        p2 = CandPayload{};
        p0.rec[0].valid = true;
        p0.rec[0].slot = 7;
        p0.rec[0].score = 1.0f;
        p0.rec[0].active = false;
        cp = {p0, p1, p2};
        CandDecision bad = candidate_combine(in, v, true, 0.0, 1, 1, cp);
        t.check(bad.st == ST_PROTOCOL, "candidate rejects out-of-range slot");
        // Malformed ownership: id 50000 belongs to rank 1, not sender rank 0.
        p0 = CandPayload{};
        p0.rec[0].valid = true;
        p0.rec[0].slot = 1;
        p0.rec[0].score = 1.0f;
        cp = {p0, p1, p2};
        CandDecision bad2 = candidate_combine(in, v, true, 0.0, 1, 1, cp);
        t.check(bad2.st == ST_PROTOCOL, "candidate rejects wrong-owner record");
        // Wrong link order control.
        std::array<std::vector<uint8_t>, 3> raw;
        CandPayload good[3]{};
        good[1].rec[0].valid = true;
        good[1].rec[0].slot = 1;  // id 50000 owned by rank 1
        good[1].rec[0].score = 3.0f;
        good[1].rec[0].active = false;
        for (int r = 0; r < 3; ++r) {
            auto bytes = encode_candidate_payload(good[r]);
            raw[r].assign(bytes.begin(), bytes.end());
        }
        InlineMail mail{};
        World wr = make_world(0x7u);
        exchange_inline_sim(wr, raw, mail, st, false);
        for (int me = 0; me < 3; ++me) {
            Status ast{};
            auto by = assemble_candidate_payloads(wr, me, good[me], mail, false, ast);
            CandDecision okd = candidate_combine(in, v, false, 0.0, 1, 1, by);
            t.check(ast == ST_OK && (okd.st == ST_OK || okd.st == ST_HIP),
                    "candidate assemble under reversed links");
        }
        Status ast{};
        auto wrong = assemble_candidate_payloads(wr, 0, good[0], mail, true, ast);
        CandDecision wd = candidate_combine(in, v, false, 0.0, 1, 1, wrong);
        t.check(wd.st == ST_PROTOCOL || wd.st == ST_HIP,
                "wrong peer-array order negative control rejected");
    }
}

void test_pass1_topk1(TestLog &t, const CaseIds &case2) {
    SeqParams seqs[2]{};
    seqs[0].temperature = 1.0f;
    seqs[0].top_p = 1.0f;
    seqs[0].top_k = 1u;
    seqs[1].temperature = 1.0e5f;
    seqs[1].top_p = 0.25f;
    seqs[1].top_k = 1u;
    uint32_t counts[2] = {8u, 8u};
    for (double threshold : {0.0, double(0.30f), 0.5, 0.999999, 1.0}) {
        uint8_t out_k[16]{};
        Status st = baseline_pass1_prefix_lengths(
            seqs, 2, counts, case2.merged_ids.data(), case2.merged_vals.data(),
            kDspine2Pass1TopK, threshold, out_k);
        t.check(st == ST_OK && out_k[0] == 8u && out_k[1] == 8u,
                "pass1 top_k=1 max_p=1 keeps full depth");
    }
    std::vector<double> probs;
    bool onehot = true;
    for (uint32_t b = 0; b < 2; ++b) {
        for (uint32_t j = 0; j < 8; ++j) {
            const size_t off = (size_t(b) * kDspine2Block + j) * kDspine2Pass1TopK;
            float valid_scores[kDspine2Pass1TopK];
            uint32_t valid_n = 0;
            for (uint32_t i = 0; i < kDspine2Pass1TopK; ++i) {
                const uint32_t id = case2.merged_ids[off + i];
                const float val = case2.merged_vals[off + i];
                if (id < uint32_t(kVocab) && std::isfinite(val))
                    valid_scores[valid_n++] = val;
            }
            if (!valid_n) {
                onehot = false;
                continue;
            }
            build_distribution(valid_scores, int(valid_n), seqs[b].temperature, 1u,
                               seqs[b].top_p, probs);
            uint32_t positive = 0;
            for (double p : probs) {
                if (p > 0.0) {
                    ++positive;
                    if (dbits64(p) != dbits64(1.0)) onehot = false;
                }
            }
            if (positive != 1u) onehot = false;
        }
    }
    t.check(onehot, "pass1 top_k=1 distributions exactly one-hot");

    // Pass-1 threshold equality and one-step-above behavior (k_cand=2).
    SeqParams s1{};
    s1.temperature = 1.0f;
    s1.top_p = 1.0f;
    s1.top_k = 0;
    std::vector<uint32_t> ids(8 * 2);
    std::vector<float> vals(8 * 2);
    for (uint32_t j = 0; j < 8; ++j) {
        ids[j * 2 + 0] = 5u;
        ids[j * 2 + 1] = 6u;
        vals[j * 2 + 0] = j == 0 ? 0.f : 100.f;
        vals[j * 2 + 1] = 0.f;
    }
    uint32_t c1[1] = {8u};
    uint8_t out_k[16]{};
    Status st_eq = baseline_pass1_prefix_lengths(&s1, 1, c1, ids.data(), vals.data(), 2u, 0.5,
                                                 out_k);
    t.check(st_eq == ST_OK && out_k[0] == 8u, "pass1 threshold equality continues");
    Status st_gt = baseline_pass1_prefix_lengths(&s1, 1, c1, ids.data(), vals.data(), 2u, 0.500001,
                                                 out_k);
    t.check(st_gt == ST_OK && out_k[0] == 1u, "pass1 threshold just above stops at one");
}

void test_link_and_error_consensus(TestLog &t, const CaseIds &case1) {
    const VocabSizes v = make_vocab_sizes();
    (void)case1;
    for (unsigned mask = 0; mask < 8; ++mask) {
        const World w = make_world(mask);
        std::array<StepAgree, 3> payloads{};
        for (int r = 0; r < 3; ++r) {
            payloads[size_t(r)].active_mask = 1u;
            payloads[size_t(r)].toks[0] = uint32_t(11 + r * 11);
        }
        std::array<Status, 3> codes = {ST_OK, ST_OK, ST_OK};
        TransportStats st{};
        AgreeResult ar = baseline_agree_exchange(w, codes, payloads, 2u, st);
        t.check(ar.st == ST_OK && ar.agreed.toks[0] == 33u && ar.agreed.active_mask == 1u,
                "baseline agreement owner fetch under link permutation");
        codes = {ST_PROTOCOL, ST_OK, ST_HIP};
        ar = baseline_agree_exchange(w, codes, payloads, 0u, st);
        t.check(ar.st == ST_HIP, "baseline agreement status precedence");
        // Candidate depth with distinct rank winners under the same link permutation.
        const uint32_t ids[4] = {10u, 50000u, 20u, 60000u};
        const float dots[4] = {1.f, 5.f, 3.f, 4.f};
        SeqParams sp{};
        sp.temperature = 0.f;
        sp.top_p = 1.f;
        sp.top_k = 0u;
        sp.seed = 4;
        sp.seq_id = 3;
        sp.emitted = 2;
        uint32_t counts[1] = {2u};
        uint32_t tk[1] = {2u};
        BatchInputs in{};
        in.bs = 1;
        in.k_cand = 4;
        in.ids = ids;
        in.dots = dots;
        in.seqs = &sp;
        in.counts = counts;
        in.target_k = tk;
        TransportStats bs{}, cs{};
        DepthOutcome bo = baseline_tail_depth(w, in, v, true, 0.0, 5, 1, 1u, nullptr, bs);
        DepthOutcome co = candidate_tail_depth(w, in, v, true, 0.0, 1, 1u, cs);
        t.check(bo.st == ST_OK && co.st == ST_OK && bo.tokens[0] == 50000u &&
                    co.tokens[0] == 50000u && bo.active_mask == co.active_mask,
                "candidate link-permuted winner matches baseline");
        // Candidate tie under top_k=1 across ranks with equal finite keys.
        SeqParams tsp{};
        tsp.temperature = 1.f;
        tsp.top_p = 1.f;
        tsp.top_k = 1u;
        tsp.seed = 8;
        tsp.seq_id = 5;
        tsp.emitted = 1;
        const uint32_t tids[2] = {10u, 50000u};
        const float tdots[2] = {1.0f, 1.0f};
        BatchInputs tin = in;
        tin.k_cand = 2;
        tin.ids = tids;
        tin.dots = tdots;
        tin.seqs = &tsp;
        TransportStats tbs{}, tcs{};
        DepthOutcome tbo = baseline_tail_depth(w, tin, v, false, 0.0, 5, 1, 1u, nullptr, tbs);
        DepthOutcome tco = candidate_tail_depth(w, tin, v, false, 0.0, 1, 1u, tcs);
        t.check(tbo.st == ST_OK && tco.st == ST_OK && tbo.tokens[0] == 10u &&
                    tco.tokens[0] == 10u &&
                    same_sparse_bits(tbo.sparse[0], tco.sparse[0]),
                "sampled tie candidate link-permuted matches baseline");
    }
}

void test_host_wait_and_transport_failure(TestLog &t, const CaseIds &case1) {
    const VocabSizes v = make_vocab_sizes();
    const World w = make_world(0);
    (void)case1;
    const uint32_t ids[2] = {10u, 50000u};
    const float dots[2] = {1.0f, 2.0f};
    SeqParams sp{};
    sp.temperature = 0.f;
    sp.top_p = 1.f;
    sp.top_k = 0;
    sp.seed = 2;
    sp.seq_id = 1;
    sp.emitted = 0;
    uint32_t counts[1] = {2u};
    uint32_t tk[1] = {2u};
    BatchInputs in{};
    in.bs = 1;
    in.k_cand = 2;
    in.ids = ids;
    in.dots = dots;
    in.seqs = &sp;
    in.counts = counts;
    in.target_k = tk;
    TransportStats bs{}, cs{};
    DepthOutcome bo = baseline_tail_depth(w, in, v, true, 0.0, 5, 1, 1u, nullptr, bs);
    DepthOutcome co = candidate_tail_depth(w, in, v, true, 0.0, 1, 1u, cs);
    t.check(bo.st == ST_OK && co.st == ST_OK && bo.tokens[0] == 50000u &&
                co.tokens[0] == 50000u,
            "host wait sample tokens match");
    t.check(bs.producer_waits_per_rank == 1 && bs.allreduce_calls_per_rank == 1 &&
                bs.allreduce_waits_per_rank == 1 && bs.inline_calls_per_rank == 1 &&
                bs.inline_waits_per_rank == 1 &&                 bs.allreduce_rounds == 1 &&
                bs.allreduce_payload_bytes_per_rank == 128 &&
                bs.inline_payload_bytes_per_rank == 72,
            "baseline per-depth wait/hop/payload counters");
    t.check(cs.producer_waits_per_rank == 1 && cs.allreduce_calls_per_rank == 0 &&
                cs.allreduce_waits_per_rank == 0 && cs.inline_calls_per_rank == 1 &&
                cs.inline_waits_per_rank == 1 && cs.inline_payload_bytes_per_rank == 92,
            "candidate per-depth wait/hop/payload counters");
    const uint32_t bwaits = bs.producer_waits_per_rank + bs.allreduce_waits_per_rank +
                            bs.inline_waits_per_rank;
    const uint32_t cwaits = cs.producer_waits_per_rank + cs.inline_waits_per_rank;
    t.check(bwaits == 3u && cwaits == 2u, "host waits reduced 3 to 2");
    TransportStats fail_stats{};
    DepthOutcome cf = candidate_tail_depth(w, in, v, true, 0.0, 1, 1u, fail_stats, true);
    t.check(cf.st == ST_RDMA && !cf.processed[0], "transport failure fails closed");
    std::array<Status, 3> codes = {ST_OK, ST_OK, ST_OK};
    std::array<StepAgree, 3> payloads{};
    TransportStats af{};
    AgreeResult ar = baseline_agree_exchange(w, codes, payloads, 0u, af, true);
    t.check(ar.st == ST_RDMA, "baseline agreement transport failure propagates");
    // bs=16 score allreduce is two-round at 65536 bytes; bs=15 is one-round.
    for (uint32_t bs_n : {15u, 16u}) {
        std::vector<uint32_t> ids_n(size_t(bs_n) * kDspine2Pass1TopK, 10u);
        std::vector<float> dots_n(size_t(bs_n) * kDspine2Pass1TopK, 1.0f);
        SeqParams seqs_n[16]{};
        uint32_t counts_n[16], tk_n[16];
        for (uint32_t b = 0; b < 16; ++b) {
            seqs_n[b].temperature = 0.f;
            counts_n[b] = 1u;
            tk_n[b] = 1u;
        }
        BatchInputs in_n{bs_n, kDspine2Pass1TopK, ids_n.data(), dots_n.data(), seqs_n, counts_n,
                         tk_n};
        TransportStats bsn{}, csn{};
        DepthOutcome bn = baseline_tail_depth(w, in_n, v, true, 0.0, 5, 1, 0u, nullptr, bsn);
        DepthOutcome cn = candidate_tail_depth(w, in_n, v, true, 0.0, 1, 0u, csn);
        t.check(bn.st == ST_OK && cn.st == ST_OK, "inactive tail depth still exchanges agreement");
        const uint32_t expect_rounds = bs_n == 16u ? 2u : 1u;
        const uint32_t expect_payload = bs_n * kDspine2Pass1TopK * 4u;
        t.check(bsn.allreduce_rounds == expect_rounds &&
                    bsn.allreduce_payload_bytes_per_rank == expect_payload,
                "allreduce rounds/payload bs boundary");
    }
}

void test_greedy_full_early_stop_comparison(TestLog &t, const CaseIds &case1) {
    // Baseline greedy with default 0.30 works; candidate must refuse and use baseline.
    const VocabSizes v = make_vocab_sizes();
    const World w = make_world(0);
    const uint32_t *ids = case_depth_ids(case1, 0, 1);
    SeqParams sp{};
    sp.temperature = 0.f;
    sp.top_p = 1.f;
    sp.top_k = 0;
    sp.seed = 5;
    sp.seq_id = 1;
    sp.emitted = 0;
    uint32_t counts[1] = {2u};
    uint32_t tk[1] = {2u};
    BatchInputs in{};
    Gen g(0x42ULL);
    auto dots = make_dots(g, 1, kDspine2Pass1TopK, DotPattern::Uniform);
    in.bs = 1;
    in.k_cand = kDspine2Pass1TopK;
    in.ids = ids;
    in.dots = dots.data();
    in.seqs = &sp;
    in.counts = counts;
    in.target_k = tk;
    TransportStats bs{};
    DepthOutcome bo = baseline_tail_depth(w, in, v, true, double(0.30f), 9, 1, 1u, nullptr, bs);
    t.check(bo.st == ST_OK && bo.processed[0] && bo.tokens[0] < uint32_t(kVocab),
            "baseline greedy default early-stop success");
    t.check(!candidate_qualified(true, double(0.30f), &sp, 1),
            "default greedy dispatch stays baseline");
    TransportStats cs{};
    DepthOutcome co = candidate_tail_depth(w, in, v, true, double(0.30f), 1, 1u, cs);
    t.check(co.st == ST_INVALID, "candidate rejects default greedy dispatch");
}

// ---------------------------------------------------------------------------
// CPU microbenchmark (host decision logic only; excludes modeled transport waits).
// ---------------------------------------------------------------------------

struct BenchResult {
    double baseline_ns = 0;
    double candidate_ns = 0;
    double candidate_fused_ns = 0;
    double baseline_spread = 0;
    double candidate_spread = 0;
    double candidate_fused_spread = 0;
};

BenchResult benchmark_one(const CaseIds &ids_case, uint32_t bs, bool greedy, uint32_t iters) {
    const VocabSizes v = make_vocab_sizes();
    const World w = make_world(0);
    Gen g(0xBEEFULL + bs);
    std::vector<uint32_t> ids(size_t(bs) * kDspine2Pass1TopK);
    std::vector<float> dots(size_t(bs) * kDspine2Pass1TopK);
    for (uint32_t b = 0; b < bs; ++b) {
        const uint32_t *one = case_depth_ids(ids_case, b, 1);
        std::memcpy(ids.data() + size_t(b) * kDspine2Pass1TopK, one,
                    sizeof(uint32_t) * kDspine2Pass1TopK);
        auto d = make_dots(g, 1, kDspine2Pass1TopK, DotPattern::Uniform);
        std::memcpy(dots.data() + size_t(b) * kDspine2Pass1TopK, d.data(),
                    sizeof(float) * kDspine2Pass1TopK);
    }
    SeqParams seqs[16]{};
    uint32_t counts[16], tk[16];
    for (uint32_t b = 0; b < 16; ++b) {
        seqs[b].temperature = greedy ? 0.f : 0.8f;
        seqs[b].top_p = 1.f;
        seqs[b].top_k = greedy ? 0u : 1u;
        seqs[b].seed = 0x123456ULL + b;
        seqs[b].seq_id = uint32_t(b);
        seqs[b].emitted = 3;
        counts[b] = 8;
        tk[b] = 8;
    }
    BatchInputs in{};
    in.bs = bs;
    in.k_cand = kDspine2Pass1TopK;
    in.ids = ids.data();
    in.dots = dots.data();
    in.seqs = seqs;
    in.counts = counts;
    in.target_k = tk;
    uint32_t ran_mask = (1u << bs) - 1u;
    // Precompute canonical merged scores for baseline host selection.
    std::vector<float> merged(size_t(bs) * kDspine2Pass1TopK);
    for (size_t i = 0; i < merged.size(); ++i) {
        uint32_t id = ids[i];
        if (id >= uint32_t(kVocab)) {
            merged[i] = -INFINITY;
        } else {
            int ow = owner_of_id(id, v);
            float p0 = ow == 0 ? dots[i] : 0.f;
            float p1 = ow == 1 ? dots[i] : 0.f;
            float p2 = ow == 2 ? dots[i] : 0.f;
            merged[i] = (p0 + p1) + p2;
        }
    }
    // Candidate peers' payloads are prepared once; per-rank critical path includes one
    // local scan, local encode, two peer decodes, and one combine.
    CandPayload peers[2];
    peers[0] = build_local_payload(in, v, greedy, 1, ran_mask, 1);
    peers[1] = build_local_payload(in, v, greedy, 1, ran_mask, 2);
    CandPayload local0 = build_local_payload(in, v, greedy, 1, ran_mask, 0);
    auto peer_bytes0 = encode_candidate_payload(peers[0]);
    auto peer_bytes1 = encode_candidate_payload(peers[1]);
    volatile uint64_t sink = 0;
    CandDecision candidate_out;
    CandDecision candidate_fused_out;
    auto baseline_op = [&]() {
        uint32_t tok_sum = 0;
        for (uint32_t b = 0; b < bs; ++b) {
            SelectResult sr = baseline_select_token(
                seqs[b], ids.data() + size_t(b) * kDspine2Pass1TopK,
                merged.data() + size_t(b) * kDspine2Pass1TopK, kDspine2Pass1TopK, greedy, 3, 1,
                !greedy, false);
            tok_sum += sr.tok;
        }
        sink ^= tok_sum;
    };
    auto candidate_op = [&]() {
        CandPayload local = build_local_payload(in, v, greedy, 1, ran_mask, 0);
        auto local_bytes = encode_candidate_payload(local);
        (void)local_bytes;
        CandPayload p0{}, p1{};
        (void)decode_candidate_payload(peer_bytes0.data(), peer_bytes0.size(), p0);
        (void)decode_candidate_payload(peer_bytes1.data(), peer_bytes1.size(), p1);
        Status ast{};
        InlineMail mail{};
        // Use the real World link order to assemble peers for rank 0.
        for (int me = 0; me < 1; ++me) {
            for (int link = 0; link < 2; ++link) {
                int src = w.link_to_rank[me][link];
                if (src == 1)
                    std::memcpy(mail.peer[me][link], peer_bytes0.data(), peer_bytes0.size());
                else if (src == 2)
                    std::memcpy(mail.peer[me][link], peer_bytes1.data(), peer_bytes1.size());
            }
        }
        mail.len = uint32_t(kCandPayloadBytes);
        auto by = assemble_candidate_payloads(w, 0, local, mail, false, ast);
        candidate_combine_into(in, v, greedy, 0.0, 1, ran_mask, by, candidate_out);
        sink ^= candidate_out.tokens[0] ^ uint64_t(candidate_out.st);
    };
    auto candidate_fused_op = [&]() {
        CandPayload local = local0;
        auto local_bytes = encode_candidate_payload(local);
        (void)local_bytes;
        CandPayload p0{}, p1{};
        (void)decode_candidate_payload(peer_bytes0.data(), peer_bytes0.size(), p0);
        (void)decode_candidate_payload(peer_bytes1.data(), peer_bytes1.size(), p1);
        Status ast{};
        InlineMail mail{};
        for (int link = 0; link < 2; ++link) {
            int src = w.link_to_rank[0][link];
            if (src == 1)
                std::memcpy(mail.peer[0][link], peer_bytes0.data(), peer_bytes0.size());
            else if (src == 2)
                std::memcpy(mail.peer[0][link], peer_bytes1.data(), peer_bytes1.size());
        }
        mail.len = uint32_t(kCandPayloadBytes);
        auto by = assemble_candidate_payloads(w, 0, local, mail, false, ast);
        candidate_combine_into(in, v, greedy, 0.0, 1, ran_mask, by, candidate_fused_out);
        sink ^= candidate_fused_out.tokens[0] ^ uint64_t(candidate_fused_out.st);
    };
    const int warm = std::max(10u, iters / 20u);
    for (int i = 0; i < warm; ++i) {
        baseline_op();
        candidate_op();
        candidate_fused_op();
    }
    auto measure = [&](auto &op) {
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < iters; ++i) op();
        auto t1 = std::chrono::steady_clock::now();
        return double(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) /
               double(iters);
    };
    std::vector<double> bvals, cvals, fvals;
    for (int trial = 0; trial < 5; ++trial) {
        bvals.push_back(measure(baseline_op));
        cvals.push_back(measure(candidate_op));
        fvals.push_back(measure(candidate_fused_op));
    }
    std::sort(bvals.begin(), bvals.end());
    std::sort(cvals.begin(), cvals.end());
    std::sort(fvals.begin(), fvals.end());
    BenchResult r;
    r.baseline_ns = bvals[2];
    r.candidate_ns = cvals[2];
    r.candidate_fused_ns = fvals[2];
    r.baseline_spread = bvals[4] - bvals[0];
    r.candidate_spread = cvals[4] - cvals[0];
    r.candidate_fused_spread = fvals[4] - fvals[0];
    (void)sink;
    return r;
}

}  // namespace proto

int main(int argc, char **argv) {
    using namespace proto;
    const std::string out_path = argc > 1 ? argv[1] : "work/d102/RESULTS.txt";
    TestLog t;
    log_geometry(t);
    CaseIds case1 = make_case_ids(1, 0x1101ULL);
    CaseIds case2 = make_case_ids(2, 0x1102ULL);
    CaseIds case4 = make_case_ids(4, 0x1104ULL);
    CaseIds case8 = make_case_ids(8, 0x1108ULL);
    CaseIds case16 = make_case_ids(16, 0x1116ULL);
    test_merge_and_pass1(t, case16);
    test_select_and_early_stop(t);
    test_pass1_topk1(t, case2);
    test_single_decision_positive(t, case1, case2, case4, case8, case16);
    test_capacity_and_payload(t);
    test_invalid_slots_and_shape(t, case1);
    test_negative_controls(t, case1);
    test_greedy_full_early_stop_comparison(t, case1);
    test_link_and_error_consensus(t, case1);
    test_host_wait_and_transport_failure(t, case1);

    t.out << "\nCPU microbenchmark (host decision path only, core pinned externally):\n";
    for (uint32_t bs : {1u, 8u, 16u}) {
        const CaseIds &c = bs == 1 ? case1 : bs == 8 ? case8 : case16;
        uint32_t iters = bs == 1 ? 2000u : bs == 8 ? 600u : 300u;
        BenchResult bg = benchmark_one(c, bs, true, iters);
        BenchResult sm = benchmark_one(c, bs, false, iters);
        t.out << "bs=" << bs << " greedy min_cum=0: baseline_ns=" << std::fixed
              << std::setprecision(1) << bg.baseline_ns << " candidate_ns=" << bg.candidate_ns
              << " candidate_fused_ns=" << bg.candidate_fused_ns << " ratio="
              << std::setprecision(3)
              << (bg.baseline_ns / std::max(1.0, bg.candidate_ns)) << " fused_ratio="
              << (bg.baseline_ns / std::max(1.0, bg.candidate_fused_ns)) << " spread_b="
              << std::setprecision(1) << bg.baseline_spread << " spread_c=" << bg.candidate_spread
              << " spread_f=" << bg.candidate_fused_spread << "\n";
        t.out << "bs=" << bs << " sampled top_k=1: baseline_ns=" << std::fixed
              << std::setprecision(1) << sm.baseline_ns << " candidate_ns=" << sm.candidate_ns
              << " candidate_fused_ns=" << sm.candidate_fused_ns << " ratio="
              << std::setprecision(3)
              << (sm.baseline_ns / std::max(1.0, sm.candidate_ns)) << " fused_ratio="
              << (sm.baseline_ns / std::max(1.0, sm.candidate_fused_ns)) << " spread_b="
              << std::setprecision(1) << sm.baseline_spread << " spread_c=" << sm.candidate_spread
              << " spread_f=" << sm.candidate_fused_spread << "\n";
    }
    t.out << "\nChecks: " << t.checks << " passed=" << (t.checks - t.failures)
          << " failed=" << t.failures << "\n";
    std::ofstream f(out_path);
    f << t.out.str();
    std::printf("D102 prototype checks=%llu failures=%llu results=%s\n",
                (unsigned long long)t.checks, (unsigned long long)t.failures, out_path.c_str());
    return t.failures ? 1 : 0;
}
