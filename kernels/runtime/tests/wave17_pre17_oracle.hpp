// Frozen original pre-Wave17 math.cpp reference oracle (header-only test helper).
// Mirrors kernels/runtime/src/math.cpp before the Wave17 patches, including
// path selection, summation order, reciprocal-vs-division normalization, and
// RNG consumption. Used by independent parity and reconciliation tests.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace pre17 {

struct RefRng {
    uint64_t state;
    explicit RefRng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() { return double(next() >> 11) * 0x1.0p-53; }
};

enum class BuildPath {
    Greedy,
    UnfilteredFast,
    ExactHot,
    Fallback
};

struct BuildInfo {
    BuildPath path = BuildPath::Fallback;
    bool use_top_p = false;
    int keep = 0;
    int limit = 0;
    std::vector<int> order; // selected sorted order (core support)
};

struct SampleResult {
    uint32_t token = 0;
    uint32_t tie_token = 0;
    uint64_t state_after = 0;
    int draws = 0;
};

inline uint64_t bits(double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, 8);
    return u;
}

// Frozen original build_distribution.
inline void build_distribution(const float *logits, int n, float temperature, uint32_t top_k,
                               float top_p, std::vector<double> &probs,
                               BuildInfo *info = nullptr) {
    if (info) *info = {};
    probs.assign(static_cast<size_t>(n > 0 ? n : 0), 0.0);
    if (n <= 0) return;
    if (!(temperature > 0.f)) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n; ++i)
            if (logits[i] > bv) {
                bv = logits[i];
                best = i;
            }
        probs[static_cast<size_t>(best)] = 1.0;
        if (info) {
            info->path = BuildPath::Greedy;
            info->order = {best};
            info->keep = 1;
            info->limit = 1;
        }
        return;
    }
    const double inv_t = 1.0 / double(std::max(temperature, 1e-5f));
    double maxv = double(logits[0]) * inv_t;
    for (int i = 1; i < n; ++i) {
        double v = double(logits[i]) * inv_t;
        if (v > maxv) maxv = v;
    }
    int keep = n;
    if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
    if (keep < 1) keep = 1;
    const bool use_top_p = (top_p > 0.f && top_p < 1.f);
    if (info) {
        info->use_top_p = use_top_p;
        info->keep = keep;
    }
    if (!use_top_p && keep == n) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            double d = double(logits[i]) * inv_t - maxv;
            double w = std::exp(d);
            probs[static_cast<size_t>(i)] = w;
            sum += w;
        }
        if (!(sum > 0.0)) {
            int best = 0;
            for (int i = 1; i < n; ++i)
                if (double(logits[i]) * inv_t > double(logits[best]) * inv_t) best = i;
            probs.assign(static_cast<size_t>(n), 0.0);
            probs[static_cast<size_t>(best)] = 1.0;
            if (info) {
                info->path = BuildPath::UnfilteredFast;
                info->order = {best};
                info->keep = 1;
                info->limit = 1;
            }
            return;
        }
        const double inv_sum = 1.0 / sum;
        for (int i = 0; i < n; ++i) probs[static_cast<size_t>(i)] *= inv_sum;
        if (info) {
            info->path = BuildPath::UnfilteredFast;
            info->order.resize(static_cast<size_t>(n));
            std::iota(info->order.begin(), info->order.end(), 0);
            info->limit = n;
        }
        return;
    }
    struct Cand {
        double k;
        double w;
        int id;
    };
    std::vector<Cand> hot;
    hot.reserve(512);
    double sum_all = 0.0;
    const double hot_cut = maxv - 18.0;
    for (int i = 0; i < n; ++i) {
        double kv = double(logits[i]) * inv_t;
        double d = kv - maxv;
        double w = std::exp(d);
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
        hot.resize(static_cast<size_t>(keep));
        exact_hot = true;
        if (info) {
            info->path = BuildPath::ExactHot;
            info->limit = keep;
            info->order.clear();
            for (const auto &c : hot) info->order.push_back(c.id);
        }
    } else if (use_top_p && !hot.empty() && (keep == n || int(hot.size()) >= keep)) {
        std::sort(hot.begin(), hot.end(), cmp_cand);
        const int lim = std::min(int(hot.size()), keep);
        double total_for_p = sum_all;
        if (keep < n) {
            total_for_p = 0.0;
            for (int i = 0; i < lim; ++i) total_for_p += hot[static_cast<size_t>(i)].w;
        }
        double cum = 0.0;
        const double need = double(top_p) * total_for_p;
        int kp = -1;
        for (int i = 0; i < lim; ++i) {
            cum += hot[static_cast<size_t>(i)].w;
            if (cum >= need) {
                kp = i + 1;
                break;
            }
        }
        if (kp >= 1) {
            hot.resize(static_cast<size_t>(kp));
            exact_hot = true;
            if (info) {
                info->path = BuildPath::ExactHot;
                info->limit = kp;
                info->order.clear();
                for (const auto &c : hot) info->order.push_back(c.id);
            }
        }
    }
    if (exact_hot) {
        double sum = 0.0;
        for (const auto &c : hot) sum += c.w;
        if (!(sum > 0.0)) {
            probs[static_cast<size_t>(hot[0].id)] = 1.0;
            if (info) {
                info->order = {hot[0].id};
                info->limit = 1;
                info->keep = 1;
            }
            return;
        }
        const double inv_sum = 1.0 / sum;
        for (const auto &c : hot) probs[static_cast<size_t>(c.id)] = c.w * inv_sum;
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
            e[static_cast<size_t>(i)] = std::exp(key(order[static_cast<size_t>(i)]) - maxv);
            sum += e[static_cast<size_t>(i)];
        }
        double cum = 0.0;
        const double need = double(top_p) * sum;
        int kp = keep;
        for (int i = 0; i < keep; ++i) {
            cum += e[static_cast<size_t>(i)];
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
        e[static_cast<size_t>(i)] = std::exp(key(order[static_cast<size_t>(i)]) - maxv);
        sum += e[static_cast<size_t>(i)];
    }
    if (!(sum > 0.0)) {
        probs[static_cast<size_t>(order[0])] = 1.0;
        if (info) {
            info->path = BuildPath::Fallback;
            info->order = {order[0]};
            info->keep = 1;
            info->limit = 1;
        }
        return;
    }
    for (int i = 0; i < keep; ++i)
        probs[static_cast<size_t>(order[static_cast<size_t>(i)])] =
            e[static_cast<size_t>(i)] / sum;
    if (info) {
        info->path = BuildPath::Fallback;
        info->keep = keep;
        info->limit = keep;
        info->order.assign(order.begin(), order.begin() + keep);
    }
}

// Frozen original sample_logits.
inline SampleResult sample_logits(const float *logits, int n, float temperature, uint32_t top_k,
                                  float top_p, uint64_t seed) {
    SampleResult out;
    RefRng rng(seed);
    out.state_after = rng.state;
    if (n <= 0) return out;
    auto argmax = [&]() {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n; ++i) {
            if (logits[i] > bv) {
                bv = logits[i];
                best = i;
            }
        }
        out.tie_token = uint32_t(best);
        return uint32_t(best);
    };
    if (!(temperature > 0.f)) {
        out.token = argmax();
        out.state_after = rng.state;
        return out;
    }
    const double inv_t = 1.0 / double(std::max(temperature, 1e-5f));
    double maxv = double(logits[0]) * inv_t;
    for (int i = 1; i < n; ++i) {
        double v = double(logits[i]) * inv_t;
        if (v > maxv) maxv = v;
    }
    int keep = n;
    if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
    if (keep < 1) keep = 1;
    const bool use_top_p = (top_p > 0.f && top_p < 1.f);
    struct Cand {
        double k;
        double w;
        int id;
    };
    std::vector<Cand> hot;
    hot.reserve(512);
    double sum_all = 0.0;
    const double hot_cut = maxv - 18.0;
    for (int i = 0; i < n; ++i) {
        double kv = double(logits[i]) * inv_t;
        double d = kv - maxv;
        double w = std::exp(d);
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
        hot.resize(static_cast<size_t>(keep));
        exact_hot = true;
    } else if (use_top_p && !hot.empty() && (keep == n || int(hot.size()) >= keep)) {
        std::sort(hot.begin(), hot.end(), cmp_cand);
        const int lim = std::min(int(hot.size()), keep);
        double total_for_p = sum_all;
        if (keep < n) {
            total_for_p = 0.0;
            for (int i = 0; i < lim; ++i) total_for_p += hot[static_cast<size_t>(i)].w;
        }
        double cum = 0.0;
        const double need = double(top_p) * total_for_p;
        int kp = -1;
        for (int i = 0; i < lim; ++i) {
            cum += hot[static_cast<size_t>(i)].w;
            if (cum >= need) {
                kp = i + 1;
                break;
            }
        }
        if (kp >= 1) {
            hot.resize(static_cast<size_t>(kp));
            exact_hot = true;
        }
    }
    if (exact_hot) {
        double sum = 0.0;
        for (const auto &c : hot) sum += c.w;
        if (!(sum > 0.0)) {
            out.tie_token = uint32_t(hot[0].id);
            out.token = uint32_t(hot[0].id);
            out.state_after = rng.state;
            return out;
        }
        const double u = rng.uniform01() * sum;
        double acc = 0.0;
        for (const auto &c : hot) {
            acc += c.w;
            if (u < acc) {
                out.tie_token = uint32_t(c.id);
                out.token = uint32_t(c.id);
                out.state_after = rng.state;
                out.draws = 1;
                return out;
            }
        }
        out.tie_token = uint32_t(hot.back().id);
        out.token = uint32_t(hot.back().id);
        out.state_after = rng.state;
        out.draws = 1;
        return out;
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
            e[static_cast<size_t>(i)] = std::exp(key(order[static_cast<size_t>(i)]) - maxv);
            sum += e[static_cast<size_t>(i)];
        }
        double cum = 0.0;
        const double need = double(top_p) * sum;
        int kp = keep;
        for (int i = 0; i < keep; ++i) {
            cum += e[static_cast<size_t>(i)];
            if (cum >= need) {
                kp = i + 1;
                break;
            }
        }
        if (kp < 1) kp = 1;
        keep = kp;
    }
    double sum = 0.0;
    std::vector<double> probs(static_cast<size_t>(keep));
    for (int i = 0; i < keep; ++i) {
        probs[static_cast<size_t>(i)] =
            std::exp(key(order[static_cast<size_t>(i)]) - maxv);
        sum += probs[static_cast<size_t>(i)];
    }
    const double u = rng.uniform01() * sum;
    out.draws = 1;
    out.state_after = rng.state;
    double acc = 0.0;
    for (int i = 0; i < keep; ++i) {
        acc += probs[static_cast<size_t>(i)];
        if (u < acc) {
            out.tie_token = uint32_t(order[static_cast<size_t>(i)]);
            out.token = uint32_t(order[static_cast<size_t>(i)]);
            return out;
        }
    }
    out.tie_token = uint32_t(order[static_cast<size_t>(keep - 1)]);
    out.token = uint32_t(order[static_cast<size_t>(keep - 1)]);
    return out;
}

// Frozen original sample_distribution.
inline SampleResult sample_distribution(const std::vector<double> &probs, uint64_t seed) {
    SampleResult out;
    RefRng rng(seed);
    double total = 0.0;
    for (double p : probs) total += p;
    if (!(total > 0.0)) {
        out.state_after = rng.state;
        return out;
    }
    const double u = rng.uniform01() * total;
    out.draws = 1;
    out.state_after = rng.state;
    double acc = 0.0;
    uint32_t last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) last = uint32_t(i);
        acc += probs[i];
        if (u < acc) {
            out.token = uint32_t(i);
            return out;
        }
    }
    out.token = last;
    return out;
}

} // namespace pre17
