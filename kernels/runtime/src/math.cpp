#include "runtime_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <numeric>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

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

#if HM_NEMO_NANO
uint32_t NemoHost::sample_row(const float *logits, const SampleParams &sp, Rng &rng) {
    if (spec_unfiltered(sp)) return sample_full(logits, sp.temperature, rng);
    // Reject any invalid score before greedy or filtered selection can discard it.
    // A reduction on signless IEEE encodings can be vectorized without fast math.
    uint32_t peak = 0;
    for (int i = 0; i < nemo::kV; ++i) {
        uint32_t bits;
        std::memcpy(&bits, &logits[i], sizeof bits);
        peak = std::max(peak, bits & 0x7fffffffu);
    }
    if (peak >= 0x7f800000u) return nemo::kV;
    return sample_logits(logits, nemo::kV, sp.temperature, sp.top_k, sp.top_p, rng);
}

// For unfiltered Nano sampling the reference visits every token in
// descending score order. A positive temperature preserves the ordering
// of finite binary32 scores when scaled in binary64. Equal keys retain
// ascending token IDs, including the two encodings of zero.
uint32_t NemoHost::sample_full(const float *logits, float temperature, Rng &rng) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    if (!(temperature > 0.f) || !std::isfinite(temperature)) return nemo::kV;
    auto key = [](float x) {
        uint32_t bits;
        std::memcpy(&bits, &x, sizeof bits);
        if (x == 0.f) bits = 0;
        return (bits >> 31) ? bits : (~bits ^ 0x80000000u);
    };
    constexpr unsigned n = nemo::kV;
    uint32_t counts[3][2048]{};
    for (unsigned i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) return n;
        uint32_t k = key(logits[i]);
        ++counts[0][k & 2047];
        ++counts[1][(k >> 11) & 2047];
        ++counts[2][k >> 22];
    }
    for (auto &row : counts) {
        uint32_t base = 0;
        for (auto &count : row) {
            const auto size = count;
            count = base;
            base += size;
        }
    }
    for (unsigned i = 0; i < n; ++i)
        sort_a[counts[0][key(logits[i]) & 2047]++] = i;
    for (uint32_t i : sort_a)
        sort_b[counts[1][(key(logits[i]) >> 11) & 2047]++] = i;
    for (uint32_t i : sort_b)
        sort_a[counts[2][key(logits[i]) >> 22]++] = i;
    const double inv = 1.0 / double(std::max(temperature, 1e-5f));
    const double largest = double(logits[sort_a[0]]) * inv;
    double total = 0.0;
    for (unsigned j = 0; j < n; ++j) {
        full_weight[j] = std::exp(double(logits[sort_a[j]]) * inv - largest);
        total += full_weight[j];
    }
    const double u = rng.uniform01() * total;
    double acc = 0.0;
    for (unsigned j = 0; j < n; ++j) {
        acc += full_weight[j];
        if (u < acc) return sort_a[j];
    }
    return sort_a[n - 1];
}
#endif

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
    int keep = n;
    if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
    if (keep < 1) keep = 1;
    bool use_top_p = (top_p > 0.f && top_p < 1.f);
    struct Cand { double k; double w; int id; };
    auto cmp_cand = [](const Cand &a, const Cand &b) {
        if (a.k != b.k) return a.k > b.k;
        return a.id < b.id;
    };
    constexpr int small_k = 64;
    std::array<Cand, 4 * small_k> top;
    std::vector<Cand> storage;
    std::span<Cand> hot;
    double maxv, sum_all = 0.0;
    // With strict top-k truncation the top-p denominator uses only the
    // sorted prefix. Compact in batches to bound work on ascending logits.
    const bool sorted = keep < n && keep <= small_k &&
        std::all_of(logits, logits + n, [](float x) { return std::isfinite(x); });
    if (sorted) {
        double cutoff = -std::numeric_limits<double>::infinity();
        size_t count = 0;
        for (int i = 0; i < n; ++i) {
            double key = double(logits[i]) * inv_t;
            if (key <= cutoff) continue; // Later ids lose equal-key ties.
            top[count++] = {key, 0.0, i};
            if (count == top.size()) {
                std::nth_element(top.begin(), top.begin() + keep - 1, top.end(), cmp_cand);
                count = keep;
                cutoff = top[keep - 1].k;
            }
        }
        std::partial_sort(top.begin(), top.begin() + keep, top.begin() + count, cmp_cand);
        hot = std::span(top).first(keep);
        maxv = hot.front().k;
        for (auto &c : hot) c.w = std::exp(c.k - maxv);
    } else {
        maxv = double(logits[0]) * inv_t;
        for (int i = 1; i < n; ++i) {
            double v = double(logits[i]) * inv_t;
            if (v > maxv) maxv = v;
        }
        storage.reserve(512);
        double hot_cut = maxv - 18.0;
        for (int i = 0; i < n; ++i) {
            double kv = double(logits[i]) * inv_t;
            double w = std::exp(kv - maxv);
            sum_all += w;
            if (kv >= hot_cut) storage.push_back({kv, w, i});
        }
        hot = storage;
    }
    bool exact_hot = false;
    if (int(hot.size()) >= keep && !use_top_p) {
        if (!sorted) {
            std::nth_element(hot.begin(), hot.begin() + keep, hot.end(), cmp_cand);
            std::sort(hot.begin(), hot.begin() + keep, cmp_cand);
        }
        hot = hot.first(keep);
        exact_hot = true;
    } else if (use_top_p && !hot.empty() && (keep == n || int(hot.size()) >= keep)) {
        if (!sorted) std::sort(hot.begin(), hot.end(), cmp_cand);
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
            hot = hot.first(kp);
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

namespace {
// Persistent pool for elementwise exp. Only the independent exp terms are
// split across cores; every summation and normalization keeps the scalar
// order, so output probabilities are bit-identical to the scalar loop.
struct ExpPool {
    struct Job {
        const float *logits = nullptr;
        double *out = nullptr;
        double inv_t = 0.0, maxv = 0.0;
        int n = 0;
    };
    static constexpr unsigned kMaxParts = 16;
    Job job{};
    unsigned parts = 1;
    std::atomic<uint64_t> epoch{0};
    std::atomic<unsigned> finished{0};
    std::atomic<bool> stop{false};
    std::mutex mu;
    std::thread threads[kMaxParts];

    ExpPool() {
        unsigned hw = std::thread::hardware_concurrency();
        parts = std::clamp(hw ? hw : 1u, 1u, kMaxParts);
        for (unsigned i = 1; i < parts; ++i)
            threads[i - 1] = std::thread([this, i] { worker(i); });
    }
    ~ExpPool() {
        stop.store(true, std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_release);
        epoch.notify_all();
        for (unsigned i = 1; i < parts; ++i)
            if (threads[i - 1].joinable()) threads[i - 1].join();
    }
    static ExpPool &instance() {
        static ExpPool pool;
        return pool;
    }
    void chunk(unsigned idx) const {
        const int b = int(uint64_t(job.n) * idx / parts);
        const int e = int(uint64_t(job.n) * (idx + 1) / parts);
        for (int i = b; i < e; ++i)
            job.out[i] = std::exp(double(job.logits[i]) * job.inv_t - job.maxv);
    }
    void worker(unsigned idx) {
        uint64_t seen = 0;
        for (;;) {
            uint64_t cur;
            unsigned spins = 0;
            for (;;) {
                cur = epoch.load(std::memory_order_acquire);
                if (cur != seen) break;
                if (stop.load(std::memory_order_acquire)) return;
                if (++spins < 8192u) {
                    if ((spins & 255u) == 0) std::this_thread::yield();
                } else {
                    epoch.wait(seen, std::memory_order_acquire);
                }
            }
            if (stop.load(std::memory_order_acquire)) return;
            seen = cur;
            chunk(idx);
            finished.fetch_add(1, std::memory_order_release);
        }
    }
    void run(const float *logits, double *out, int n, double inv_t, double maxv) {
        std::lock_guard<std::mutex> lock(mu);
        job = {logits, out, inv_t, maxv, n};
        finished.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        epoch.notify_all();
        chunk(0);
        while (finished.load(std::memory_order_acquire) != parts - 1) {
#if defined(__x86_64__)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
    }
};
void exact_exp_into(const float *logits, double *out, int n, double inv_t, double maxv) {
    if (n < 4096 || std::thread::hardware_concurrency() <= 1) {
        for (int i = 0; i < n; ++i)
            out[i] = std::exp(double(logits[i]) * inv_t - maxv);
        return;
    }
    ExpPool::instance().run(logits, out, n, inv_t, maxv);
}
} // namespace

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
    // Fast exact hot-set path: tokens within maxv - 18 cover >99.99% of mass for real logits.
    // Fall back to full sort whenever hot set cannot strictly prove top_k / top_p exactness.
    struct Cand { double k; double w; int id; };
    std::vector<Cand> hot;
    hot.reserve(512);
    double hot_cut = maxv - 18.0;
    auto cmp_cand = [](const Cand &a, const Cand &b) {
        if (a.k != b.k) return a.k > b.k;
        return a.id < b.id;
    };
    // Stable radix sort on the IEEE-754 key order, starting from token order.
    // Equal keys keep ascending ids, so the result is identical to cmp_cand.
    auto sort_hot = [&](std::vector<Cand> &h) {
        const size_t m = h.size();
        if (m < 64) {
            std::sort(h.begin(), h.end(), cmp_cand);
            return;
        }
        std::vector<uint64_t> code(m);
        std::vector<uint32_t> order(m), tmp(m), count(256);
        for (size_t i = 0; i < m; ++i) {
            const double k = h[i].k;
            if (!std::isfinite(k)) {
                std::sort(h.begin(), h.end(), cmp_cand);
                return;
            }
            uint64_t u;
            std::memcpy(&u, &k, sizeof(u));
            if (k == 0.0) u = 0; /* -0.0 compares equal to +0.0 */
            const uint64_t ordered = (u >> 63) ? ~u : (u | 0x8000000000000000ULL);
            code[i] = ~ordered;
            order[i] = uint32_t(i);
        }
        for (int shift = 0; shift < 64; shift += 8) {
            std::fill(count.begin(), count.end(), 0u);
            for (size_t i = 0; i < m; ++i)
                ++count[(code[order[i]] >> shift) & 0xffu];
            uint32_t sum = 0;
            for (int b = 0; b < 256; ++b) {
                const uint32_t c = count[size_t(b)];
                count[size_t(b)] = sum;
                sum += c;
            }
            for (size_t i = 0; i < m; ++i) {
                const uint32_t idx = order[i];
                tmp[count[(code[idx] >> shift) & 0xffu]++] = idx;
            }
            order.swap(tmp);
        }
        std::vector<Cand> sorted(m);
        for (size_t i = 0; i < m; ++i) sorted[i] = h[order[i]];
        // Radix orders equal keys arbitrarily; restore id-ascending tie order.
        for (size_t i = 0; i < m;) {
            size_t j = i + 1;
            while (j < m && sorted[j].k == sorted[i].k) ++j;
            if (j - i > 1)
                std::sort(sorted.begin() + long(i), sorted.begin() + long(j),
                          [](const Cand &a, const Cand &b) { return a.id < b.id; });
            i = j;
        }
        h.swap(sorted);
    };
    if (keep < n) {
        // top_k truncation means sum_all is unused by the exact branch, and a
        // fallback recomputes exp in sorted order. Materialize exp for the hot
        // set only.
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
        }
    } else {
        // top_p with keep == n needs the exact full-vocabulary normalization sum.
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
            // The sorted head is the rank-1 token. If its weight already meets
            // top_p, the exact prefix is a single token and no sort is needed.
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
                        if (cum >= need) { kp = i + 1; break; }
                    }
                }
                if (kp < 1) {
                    sort_hot(hot);
                    double cum = 0.0;
                    for (int i = 0; i < lim; ++i) {
                        cum += hot[size_t(i)].w;
                        if (cum >= need) { kp = i + 1; break; }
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
    // Only the first `keep` order positions are read below. A partial sort
    // yields exactly the same prefix as the full sort under this total order.
    if (keep < n) std::partial_sort(order.begin(), order.begin() + keep, order.end(), cmp_order);
    else std::sort(order.begin(), order.end(), cmp_order);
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
