#include "runtime_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace hmrt {

static constexpr uint64_t kMultipliers[2][4] = {
    {76632096046245ULL, 4839876093313ULL, 35959672319349ULL, 73987337458391ULL},
    {67716810739261ULL, 51510806800915ULL, 30921347202721ULL, 82619226485591ULL},
};

void split32_extents(int dim, int out[3]) {
    int blocks = dim / 32, base = blocks / 3, rem = blocks % 3;
    for (int r = 0; r < 3; ++r) out[r] = (base + (r < rem ? 1 : 0)) * 32;
}
int split32_offset(int dim, int rank) {
    int e[3];
    split32_extents(dim, e);
    return rank == 0 ? 0 : rank == 1 ? e[0] : e[0] + e[1];
}
int split_rows_any_offset(int rows, int rank) {
    int base = rows / 3, rem = rows % 3;
    int off = 0;
    for (int r = 0; r < rank; ++r) off += base + (r < rem ? 1 : 0);
    return off;
}
void group_alloc(int layer_index, int rank, int *first_group, int *count) {
    int special = layer_index % 3;
    if (rank == special) {
        *first_group = 0;
        *count = 2;
        return;
    }
    int others[2], n = 0;
    for (int r = 0; r < 3; ++r)
        if (r != special) others[n++] = r;
    if (rank == others[0]) {
        *first_group = 2;
        *count = 3;
    } else {
        *first_group = 5;
        *count = 3;
    }
}
void flat_extents(uint64_t total, uint64_t out[3]) {
    uint64_t base = total / 3, rem = total % 3;
    for (int r = 0; r < 3; ++r) out[r] = base + (uint64_t(r) < rem ? 1 : 0);
}

uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float yarn_frequency(int layer, int pair) {
    bool yarn = layer >= 2 && layer < kLayers;
    float base = yarn ? 160000.f : 10000.f;
    float f = 1.f / std::pow(base, float(pair) / 32.f);
    if (!yarn) return f;
    float ramp = std::clamp((float(pair) - 15.f) / 10.f, 0.f, 1.f);
    return f * (1.f - ramp) + (f / 16.f) * ramp;
}

void rope_freq_batch(int layer, uint32_t pos, float *cos_out, float *sin_out) {
    for (int i = 0; i < 32; ++i) {
        float phase = float(pos) * yarn_frequency(layer, i);
        cos_out[i] = std::cos(phase);
        sin_out[i] = std::sin(phase);
    }
}

float sqrtsoftplus(float x) {
    if (x > 20.f) return std::sqrt(x);
    return std::sqrt(std::log1p(std::exp(x)));
}

void route_topk_ref(const float *logits, const float *bias, int experts, int topk,
                    uint32_t *ids, float *weights) {
    std::vector<float> raw(experts);
    for (int i = 0; i < experts; ++i) raw[i] = sqrtsoftplus(logits[i]);
    std::vector<uint8_t> used(experts, 0);
    float total = 0.f;
    for (int k = 0; k < topk; ++k) {
        int best = -1;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < experts; ++i) {
            if (used[i]) continue;
            float v = raw[i] + bias[i];
            if (v > best_v) {
                best_v = v;
                best = i;
            }
        }
        if (best < 0) best = 0;
        used[best] = 1;
        ids[k] = uint32_t(best);
        weights[k] = raw[best];
        total += raw[best];
    }
    if (topk > 1) {
        float denom = total + 1e-20f;
        for (int k = 0; k < topk; ++k) weights[k] /= denom;
    }
    for (int k = 0; k < topk; ++k) weights[k] *= 1.5f;
}

int plan_image_grid(int width, int height, int *n_llm_h, int *n_llm_w, int *n_vit_h, int *n_vit_w) {
    constexpr int p = 14, ds = 3, max_tok = 1024, min_pixels = 295936;
    double w = width, h = height;
    if (w * h > 0 && w * h < min_pixels) {
        double r = std::sqrt(min_pixels / (w * h));
        w = double(int(w * r));
        h = double(int(h * r));
    }
    int best_w = int(std::ceil(w / p)) * p;
    int best_h = int(std::ceil(h / p)) * p;
    auto grid = [&](int bh, int bw, int *nh, int *nw) {
        *nh = int(std::ceil(double(bh / p) / ds));
        *nw = int(std::ceil(double(bw / p) / ds));
    };
    int nh = 0, nw = 0;
    grid(best_h, best_w, &nh, &nw);
    auto tokens = [](int gh, int gw) { return gh * (gw + 1) + 2; };
    if (tokens(nh, nw) > max_tok) {
        double r = h / w, cell = double(p * ds);
        double max_w = std::sqrt(double(max_tok - 2) / r + 0.25) - 0.5;
        double max_h = max_w * r;
        if (max_w < 1.0) {
            best_h = int((max_tok - 2) / 2) * int(cell);
            best_w = int(cell);
        } else if (max_h < 1.0) {
            best_h = int(cell);
            best_w = (max_tok - 3) * int(cell);
        } else {
            double beta = std::min(std::floor(max_w) * cell / w, std::floor(max_h) * cell / h);
            best_h = int(std::floor(h * beta / p)) * p;
            best_w = int(std::floor(w * beta / p)) * p;
        }
        grid(best_h, best_w, &nh, &nw);
    }
    *n_llm_h = nh;
    *n_llm_w = nw;
    *n_vit_h = best_h / p;
    *n_vit_w = best_w / p;
    return tokens(nh, nw);
}

void engram_primes_offsets(int layer_idx, uint64_t primes[24], uint64_t offsets[24]) {
    for (int col = 0; col < 24; ++col) {
        primes[col] = hm_engram_bucket_prime(uint32_t(layer_idx), uint32_t(col));
        offsets[col] = hm_engram_bucket_offset(uint32_t(layer_idx), uint32_t(col));
    }
}

void engram_hash_row(int layer_idx, const int64_t tokens[4], uint32_t rows_out[24],
                     int64_t pad_id) {
    int64_t tok[4];
    bool blocked = false;
    for (int s = 0; s < 4; ++s) {
        blocked = blocked || tokens[s] == HM_ENGRAM_DEAD;
        tok[s] = blocked ? pad_id : tokens[s];
    }
    uint64_t primes[24], offsets[24];
    engram_primes_offsets(layer_idx, primes, offsets);
    uint64_t rolling = uint64_t(tok[0]) * kMultipliers[layer_idx][0];
    for (int i = 1; i < 4; ++i) {
        rolling ^= uint64_t(tok[i]) * kMultipliers[layer_idx][i];
        int ngram = i - 1;
        for (int head = 0; head < 8; ++head) {
            int col = ngram * 8 + head;
            rows_out[col] = uint32_t(offsets[col] + rolling % primes[col]);
        }
    }
}

uint64_t Rng::next() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
double Rng::uniform01() {
    return double(next() >> 11) * 0x1.0p-53;
}
double Rng::exponential() {
    double u = uniform01();
    if (u <= 0.0) u = 0x1.0p-53;
    return -std::log(u);
}

uint32_t sample_logits(const float *logits, int n, float temperature, uint32_t top_k, float top_p,
                       Rng &rng, uint32_t *tie_token) {
    if (n <= 0) return 0;
    auto argmax = [&]() {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n; ++i) {
            if (logits[i] > bv) {
                bv = logits[i];
                best = i;
            }
        }
        if (tie_token) *tie_token = uint32_t(best);
        return uint32_t(best);
    };
    if (!(temperature > 0.f)) return argmax();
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
    struct Cand { double k; double w; int id; };
    std::vector<Cand> hot;
    hot.reserve(512);
    double sum_all = 0.0;
    double hot_cut = maxv - 18.0;
    for (int i = 0; i < n; ++i) {
        double kv = double(logits[i]) * inv_t;
        double d = kv - maxv;
        double w = d > -40.0 ? std::exp(d) : 0.0;
        sum_all += w;
        if (kv >= hot_cut) hot.push_back({kv, w, i});
    }
    auto cmp_cand = [](const Cand &a, const Cand &b) {
        if (a.k != b.k) return a.k > b.k;
        return a.id < b.id;
    };
    bool exact_hot = false;
    if (int(hot.size()) >= keep && !use_top_p) {
        std::nth_element(hot.begin(), hot.begin() + keep, hot.end(), cmp_cand);
        std::sort(hot.begin(), hot.begin() + keep, cmp_cand);
        hot.resize(size_t(keep));
        exact_hot = true;
    } else if (use_top_p && !hot.empty() && (keep == n || int(hot.size()) >= keep)) {
        std::sort(hot.begin(), hot.end(), cmp_cand);
        int lim = std::min(int(hot.size()), keep);
        double total_for_p = sum_all;
        if (keep < n) {
            total_for_p = 0.0;
            for (int i = 0; i < lim; ++i) total_for_p += hot[size_t(i)].w;
        }
        double cum = 0.0, need = double(top_p) * total_for_p;
        int kp = -1;
        for (int i = 0; i < lim; ++i) {
            cum += hot[size_t(i)].w;
            if (cum >= need) { kp = i + 1; break; }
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
            if (tie_token) *tie_token = uint32_t(hot[0].id);
            return uint32_t(hot[0].id);
        }
        double u = rng.uniform01() * sum;
        double acc = 0.0;
        for (const auto &c : hot) {
            acc += c.w;
            if (u < acc) {
                if (tie_token) *tie_token = uint32_t(c.id);
                return uint32_t(c.id);
            }
        }
        if (tie_token) *tie_token = uint32_t(hot.back().id);
        return uint32_t(hot.back().id);
    }
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    auto key = [&](int i) { return double(logits[i]) * inv_t; };
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        double ka = key(a), kb = key(b);
        if (ka != kb) return ka > kb;
        return a < b;
    });
    if (use_top_p) {
        double sum = 0.0;
        std::vector<double> e(keep);
        for (int i = 0; i < keep; ++i) {
            e[i] = std::exp(key(order[i]) - maxv);
            sum += e[i];
        }
        double cum = 0.0, need = double(top_p) * sum;
        int kp = keep;
        for (int i = 0; i < keep; ++i) {
            cum += e[i];
            if (cum >= need) {
                kp = i + 1;
                break;
            }
        }
        if (kp < 1) kp = 1;
        keep = kp;
    }
    double sum = 0.0;
    std::vector<double> probs(keep);
    for (int i = 0; i < keep; ++i) {
        probs[i] = std::exp(key(order[i]) - maxv);
        sum += probs[i];
    }
    double u = rng.uniform01() * sum;
    double acc = 0.0;
    for (int i = 0; i < keep; ++i) {
        acc += probs[i];
        if (u < acc) {
            if (tie_token) *tie_token = uint32_t(order[i]);
            return uint32_t(order[i]);
        }
    }
    if (tie_token) *tie_token = uint32_t(order[keep - 1]);
    return uint32_t(order[keep - 1]);
}

void build_distribution(const float *logits, int n, float temperature, uint32_t top_k,
                        float top_p, std::vector<double> &probs) {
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
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            double d = double(logits[i]) * inv_t - maxv;
            double w = d > -40.0 ? std::exp(d) : 0.0;
            probs[size_t(i)] = w;
            sum += w;
        }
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
    // Fast exact hot-set path: tokens within maxv - 18 cover >99.99% of mass for real logits.
    // Fall back to full sort whenever hot set cannot strictly prove top_k / top_p exactness.
    struct Cand { double k; double w; int id; };
    std::vector<Cand> hot;
    hot.reserve(512);
    double sum_all = 0.0;
    double hot_cut = maxv - 18.0;
    for (int i = 0; i < n; ++i) {
        double kv = double(logits[i]) * inv_t;
        double d = kv - maxv;
        double w = d > -40.0 ? std::exp(d) : 0.0;
        sum_all += w;
        if (kv >= hot_cut) hot.push_back({kv, w, i});
    }
    auto cmp_cand = [](const Cand &a, const Cand &b) {
        if (a.k != b.k) return a.k > b.k;
        return a.id < b.id;
    };
    bool exact_hot = false;
    if (int(hot.size()) >= keep && !use_top_p) {
        std::nth_element(hot.begin(), hot.begin() + keep, hot.end(), cmp_cand);
        std::sort(hot.begin(), hot.begin() + keep, cmp_cand);
        hot.resize(size_t(keep));
        exact_hot = true;
    } else if (use_top_p && !hot.empty() && (keep == n || int(hot.size()) >= keep)) {
        std::sort(hot.begin(), hot.end(), cmp_cand);
        int lim = std::min(int(hot.size()), keep);
        double total_for_p = sum_all;
        if (keep < n) {
            total_for_p = 0.0;
            for (int i = 0; i < lim; ++i) total_for_p += hot[size_t(i)].w;
        }
        double cum = 0.0, need = double(top_p) * total_for_p;
        int kp = -1;
        for (int i = 0; i < lim; ++i) {
            cum += hot[size_t(i)].w;
            if (cum >= need) { kp = i + 1; break; }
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
    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    auto key = [&](int i) { return double(logits[i]) * inv_t; };
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        double ka = key(a), kb = key(b);
        if (ka != kb) return ka > kb;
        return a < b;
    });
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
            if (cum >= need) { kp = i + 1; break; }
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
    for (int i = 0; i < keep; ++i) probs[size_t(order[size_t(i)])] = e[size_t(i)] / sum;
}

uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng) {
    double total = 0.0;
    for (double p : probs) total += p;
    if (!(total > 0.0)) return 0;
    double u = rng.uniform01() * total;
    double acc = 0.0;
    uint32_t last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) last = uint32_t(i);
        acc += probs[i];
        if (u < acc) return uint32_t(i);
    }
    return last;
}

int64_t engram_comp_id(uint32_t token, bool valid, const uint32_t *engram_token_map) {
    return valid ? int64_t(engram_token_map[token]) : int64_t(-1);
}

void eng_hist_step(int64_t hist[3], int64_t comp) {
    hist[2] = hist[1];
    hist[1] = hist[0];
    hist[0] = comp;
}

void eng_hist_rollback(int64_t hist[3], const int64_t snap[3], const uint32_t *tokens,
                       const uint8_t *valid, uint32_t rows, const uint32_t *engram_token_map) {
    for (int i = 0; i < 3; ++i) hist[i] = snap[i];
    for (uint32_t r = 0; r < rows; ++r)
        eng_hist_step(hist, engram_comp_id(tokens[r], valid[r] != 0, engram_token_map));
}

double mono_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) * 1e9 + double(ts.tv_nsec);
}

} // namespace hmrt
