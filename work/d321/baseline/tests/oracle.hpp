#pragma once
#include "reference.hpp"

namespace ref {
using std::vector;
template <class Matrix>
inline void expert(const vector<hm_bf16> &x, const Matrix &gate, const Matrix &up,
                   const Matrix &down, unsigned h, bool shared, float route, vector<float> &out) {
    unsigned k = x.size();
    auto g = project(x, gate.data, gate.scales, h, k, shared);
    auto u = project(x, up.data, up.scales, h, k, shared);
    vector<hm_bf16> mid(h);
    for (unsigned i = 0; i < h; i++)
        mid[i] = bf(route * swiglu(expand(bf(g[i])), expand(bf(u[i]))));
    auto result = project(mid, down.data, down.scales, k, h, shared);
    for (unsigned i = 0; i < k; i++) out[i] += expand(bf(result[i]));
}

struct Zip {
    vector<uint8_t> sm, escape;
    vector<unsigned> planes, prefix;
    explicit Zip(const vector<hm_bf16> &x)
        : sm(x.size()), planes(3 * x.size() / 32), prefix(x.size() / 32) {
        for (size_t i = 0; i < x.size(); i++) {
            unsigned e = (x[i] >> 7) & 255, code = e >= 120 && e <= 126 ? e - 120 : 7;
            if (!(i % 32)) prefix[i / 32] = escape.size();
            if (code == 7) escape.push_back(e);
            sm[i] = (x[i] & 127) | ((x[i] >> 8) & 128);
            for (unsigned j = 0; j < 3; j++)
                planes[3 * (i / 32) + j] |= ((code >> j) & 1) << (i % 32);
        }
        escape.push_back(0);
    }
};

struct Scales {
    vector<unsigned> codes, pages;
    vector<hm_exceptions> index;
    vector<uint8_t> values;
    static constexpr unsigned lut = 0x7e7d7c7b;
    explicit Scales(const vector<uint8_t> &x, unsigned table = lut)
        : codes((x.size() + 15) / 16), pages((x.size() + 1023) / 1024), index(32) {
        for (size_t i = 0; i < x.size(); i++) {
            unsigned code = 0;
            while (code < 4 && uint8_t(table >> (8 * code)) != x[i]) ++code;
            if (code > 3) {
                auto &page = pages[i / 1024];
                if (!page) {
                    page = index.size();
                    index.resize(page + 32);
                }
                auto &e = index[page + i / 32 % 32];
                if (!e.mask) e.base = values.size();
                e.mask |= 1u << (i % 32);
                values.push_back(x[i]);
            } else
                codes[i / 16] |= code << (2 * (i % 16));
        }
        values.push_back(0);
    }
};
inline vector<float> dense(const vector<hm_bf16> &x, const vector<hm_bf16> &w, unsigned k) {
    unsigned m = x.size() / k, n = w.size() / k;
    vector<float> y(size_t(m) * n);
    for (unsigned r = 0; r < m; r++)
        for (unsigned c = 0; c < n; c++)
            for (unsigned j = 0; j < k; j++)
                y[r * n + c] = std::fma(expand(x[r * k + j]), expand(w[c * k + j]), y[r * n + c]);
    return y;
}
inline vector<hm_bf16> merge(const vector<uint8_t> &data, const vector<uint8_t> &scales,
                             const vector<float> &a, const vector<float> &b, unsigned k) {
    vector<hm_bf16> w(data.size());
    for (size_t i = 0; i < w.size(); i++) {
        float d = 0;
        for (unsigned j = 0; j < 32; j++) d = std::fma(b[i / k * 32 + j], a[j * k + i % k], d);
        w[i] = bf(e4(data[i]) * power(scales[i / k / 32 * (k / 32) + i % k / 32]) + d);
    }
    return w;
}
inline float index(const uint8_t *q, const uint8_t *k, const float *weights) {
    float score = 0;
    for (int h = 0; h < 32; h++, q += 68) {
        float sum = 0;
        for (int b = 0; b < 4; b++) {
            float dot = 0;
            for (int j = 16 * b; j < 16 * b + 16; j++)
                dot += e2(q[j]) * e2(k[j]) + e2(q[j] >> 4) * e2(k[j] >> 4);
            sum += dot * power(q[64 + b]) * power(k[64 + b]);
        }
        score += std::max(sum, 0.f) * weights[h];
    }
    return score;
}
inline vector<int> best(const vector<float> &scores, size_t count) {
    vector<int> ids;
    for (size_t i = 0; i < scores.size(); i++)
        if (scores[i] != -INFINITY) ids.push_back(i);
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    ids.resize(std::min(ids.size(), count));
    std::sort(ids.begin(), ids.end());
    return ids;
}
inline vector<uint8_t> blocks(const vector<float> &scores, unsigned len) {
    vector<float> peak((scores.size() + 7) / 8, -INFINITY);
    for (unsigned i = 0; i < len; i++) peak[i / 8] = std::max(peak[i / 8], scores[i]);
    if (len) peak[(len - 1) / 8] = INFINITY;
    vector<uint8_t> mask(peak.size());
    for (int i : best(peak, 2048)) mask[i] = 1;
    return mask;
}
inline float frequency(unsigned layer, int j) {
    float f = 1.f / std::pow(layer < 2 ? 10000.f : 160000.f, j / 32.f);
    float blend = layer < 2 ? 0.f : std::clamp((j - 15) / 10.f, 0.f, 1.f);
    return f / 16 * blend + f * (1 - blend);
}
inline void rotate(hm_bf16 *x, unsigned layer, int position) {
    for (int i = 0; i < 32; i++) {
        float phase = position * frequency(layer, i);
        float a = expand(x[448 + 2 * i]), b = expand(x[449 + 2 * i]);
        x[448 + 2 * i] = bf(a * std::cos(phase) - b * std::sin(phase));
        x[449 + 2 * i] = bf(b * std::cos(phase) + a * std::sin(phase));
    }
}
inline vector<uint8_t> attention(hm_attention p) {
    vector<uint8_t> result(size_t(p.m) * p.heads * HM_WINDOW_BYTES);
    for (unsigned r = 0; r < p.m; r++)
        for (unsigned h = 0; h < p.heads; h++) {
            unsigned head = r * p.heads + h;
            hm_bf16 q[512], out[512], decoded[512];
            std::copy_n(p.q + head * 512, 512, q);
            rotate(q, p.layer, p.positions[r]);
            float high = -INFINITY, sum = 0, acc[512]{};
            for (unsigned j = 0; j < p.width; j += 64) {
                float prev = high, score[64];
                const hm_bf16 *keys[64]{};
                for (unsigned i = 0; i < 64 && j + i < p.width; i++) {
                    int idx = p.indices[r * p.width + j + i];
                    if (idx < 0 || (p.tree && unsigned(idx) >= p.tree_start &&
                                    !(p.tree[r] & (1u << (idx - p.tree_start)))))
                        continue;
                    keys[i] = p.kv + size_t(idx) * 512;
                    float dot = 0;
                    for (int d = 0; d < 512; d++) dot += expand(q[d]) * expand(keys[i][d]);
                    score[i] = dot / std::sqrt(512.f);
                    high = std::max(high, score[i]);
                }
                if (high == -INFINITY) continue;
                float factor = std::exp(prev - high);
                sum *= factor;
                for (float &v : acc) v *= factor;
                for (int i = 0; i < 64; i++)
                    if (keys[i]) {
                        float prob = std::exp(score[i] - high);
                        sum += prob;
                        for (int d = 0; d < 512; d++)
                            acc[d] += expand(bf(prob)) * expand(keys[i][d]);
                    }
            }
            float delta = sum ? p.sink[h] - high : 0.f;
            float factor = std::exp(-std::max(delta - 80.f, 0.f));
            float denom = sum * factor + std::exp(std::min(delta, 80.f));
            for (int d = 0; d < 512; d++) out[d] = sum ? bf(acc[d] * factor / denom) : 0;
            rotate(out, p.layer, -int(p.positions[r]));
            window(out, result.data() + head * HM_WINDOW_BYTES, decoded);
        }
    return result;
}
inline vector<hm_bf16> compress(const vector<float> &kv, const vector<float> &g,
                                const vector<hm_bf16> &weight) {
    vector<hm_bf16> x(kv.size() / 2);
    for (size_t row = 0; row < x.size(); row += 512) {
        // Compensate the serial sum independently of the device's wave tree.
        // Lost low bits can flip the final BF16 rounding near a midpoint.
        float sum = 0, correction = 0;
        for (size_t d = 0; d < 512; d++) {
            size_t j = 2 * row + d;
            float u = std::exp(g[j]), v = std::exp(g[j + 512]);
            x[row + d] = bf((kv[j] * u + kv[j + 512] * v) / (u + v));
            float a = expand(x[row + d]);
            float term = a * a - correction;
            float next = sum + term;
            correction = (next - sum) - term;
            sum = next;
        }
        float inv = 1.f / std::sqrt(sum / 512 + 1.e-6f);
        for (size_t d = 0; d < 512; d++)
            x[row + d] = bf(expand(x[row + d]) * inv * expand(weight[d]));
    }
    return x;
}
} // namespace ref
