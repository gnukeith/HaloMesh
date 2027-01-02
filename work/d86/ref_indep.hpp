typedef enum {
    HM_ENGINE_OK = 0,
    HM_ENGINE_E_INVALID = 1,
    HM_ENGINE_E_HIP = 2,
    HM_ENGINE_E_ABI = 3,
    HM_ENGINE_E_RDMA = 4,
    HM_ENGINE_E_LOAD = 5,
    HM_ENGINE_E_BUDGET = 6,
    HM_ENGINE_E_CAPACITY = 7,
    HM_ENGINE_E_TOKENIZER = 8,
    HM_ENGINE_E_PROTOCOL = 9,
    HM_ENGINE_E_NONFINITE = 10
} hm_engine_status_t;
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next();
    double uniform01();
    double exponential();
};
inline uint32_t spec_valid_rows(uint32_t rows, uint32_t emitted) {
    uint32_t v = emitted;
    if (v == 0) v = 1;
    if (v > rows) v = rows;
    return v;
}
void split32_extents(int dim, int out[3]) {
    int blocks = dim / 32, base = blocks / 3, rem = blocks % 3;
    for (int r = 0; r < 3; ++r) out[r] = (base + (r < rem ? 1 : 0)) * 32;
}
int split32_offset(int dim, int rank) {
    int e[3];
    split32_extents(dim, e);
    return rank == 0 ? 0 : rank == 1 ? e[0] : e[0] + e[1];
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
void exact_exp_into(const float *logits, double *out, int n, double inv_t, double maxv) {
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
static uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
namespace draft {
static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}
}
