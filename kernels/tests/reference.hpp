#pragma once
#include "halomesh_kernels.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <vector>

// Independent host oracle. Use the value tables and nearest-neighbour
// search here so the device's bit manipulations are checked independently.
namespace ref {
inline hm_bf16 bf(float f) {
    unsigned u = std::bit_cast<unsigned>(f), low = u & 65535;
    return (u >> 16) + (low > 32768 || (low == 32768 && (u & 65536)));
}
inline float expand(hm_bf16 x) {
    return std::bit_cast<float>(unsigned(x) << 16);
}
inline float power(int s) {
    return s == 255 ? NAN : std::ldexp(1.f, s - 127);
}
inline int exponent(float x) {
    int e = std::ilogb(x);
    return e + 127 + (std::ldexp(1.f, e) < x);
}
inline constexpr float mag4[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
inline float e4(int u) {
    int e = (u >> 3) & 15, m = u & 7;
    if ((u & 127) == 127) return NAN;
    return std::ldexp(float(e ? 8 + m : m), e ? e - 10 : -9) * (u & 128 ? -1.f : 1.f);
}
inline float e2(int u) {
    return mag4[u & 7] * (u & 8 ? -1.f : 1.f);
}
inline uint8_t nearest(float x, bool eight) {
    float a = std::abs(x);
    int lo = 0, hi = eight ? 126 : 7;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        float boundary = .5f * (eight ? e4(mid) + e4(mid + 1) : e2(mid) + e2(mid + 1));
        if (a > boundary || (a == boundary && (mid & 1)))
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo | (std::signbit(x) ? (eight ? 128 : 8) : 0);
}

inline void group(const hm_bf16 *x, int size, bool eight, bool compressed, uint8_t *data,
                  uint8_t &code, hm_bf16 *decoded) {
    float peak = eight ? 1.e-4f : (compressed ? 6 * 0x1p-9f : 6 * 0x1p-126f);
    for (int i = 0; i < size; i++)
        peak = std::max(peak, std::abs(expand(x[i])));
    float ratio = peak / (eight ? 448.f : 6.f);
    code = compressed ? nearest(ratio, true) : exponent(ratio);
    float s = compressed ? e4(code) : power(code);
    for (int i = 0; i < size; i++) {
        uint8_t v = nearest(expand(x[i]) / s, eight);
        if (eight)
            data[i] = v;
        else if (i & 1)
            data[i / 2] |= v << 4;
        else
            data[i / 2] = v;
        decoded[i] = bf((eight ? e4(v) : e2(v)) * s);
    }
}
inline void window(const hm_bf16 *x, uint8_t *p, hm_bf16 *y) {
    for (int j = 0; j < 16; j++)
        group(x + 32 * j, 32, true, false, p + 32 * j, p[512 + j], y + 32 * j);
}
inline void kv(const hm_bf16 *x, const hm_bf16 *key, uint8_t *p, hm_bf16 *y, hm_bf16 *out) {
    for (int j = 0; j < 32; j++)
        group(x + 16 * j, 16, false, true, p + 8 * j, p[256 + j], y + 16 * j);
    for (int j = 0; j < 4; j++)
        group(key + 32 * j, 32, false, false, p + 288 + 16 * j, p[352 + j], out + 32 * j);
}
inline float swiglu(float gate, float up) {
    float g = std::min(gate, 10.f);
    return (g / (1.f + std::exp(-g))) * std::clamp(up, -10.f, 10.f);
}

inline std::vector<float> project(const std::vector<hm_bf16> &x, const std::vector<uint8_t> &data,
                                  const std::vector<uint8_t> &scales, int n, int k, bool eight) {
    int m = x.size() / k;
    std::vector<float> a(x.size()), b(size_t(n) * k), sa(x.size() / 32), sb(scales.size()),
        y(size_t(m) * n);
    for (size_t i = 0; i < sa.size(); i++) {
        float peak = 1.e-4f;
        for (int j = 0; j < 32; j++)
            peak = std::max(peak, std::abs(expand(x[32 * i + j])));
        sa[i] = power(exponent(peak / 448.f));
        for (int j = 0; j < 32; j++)
            a[i * 32 + j] = e4(nearest(expand(x[i * 32 + j]) / sa[i], true));
    }
    for (size_t i = 0; i < b.size(); i++)
        b[i] = eight ? e4(data[i]) : e2(data[i / 2] >> (4 * (i % 2)));
    for (size_t i = 0; i < sb.size(); i++)
        sb[i] = power(scales[i]);
    for (int row = 0; row < m; row++)
        for (int col = 0; col < n; col++) {
            float total = 0;
            for (int z = 0; z < k; z += 32) {
                float dot = 0;
                for (int j = 0; j < 32; j++)
                    dot += a[row * k + z + j] * b[col * k + z + j];
                total += dot * sa[(row * k + z) / 32] * sb[((eight ? col / 32 : col) * k + z) / 32];
            }
            y[row * n + col] = total;
        }
    return y;
}

inline std::vector<hm_bf16> rms(const std::vector<hm_bf16> &x, const std::vector<hm_bf16> &w,
                                float eps) {
    std::vector<hm_bf16> y(x.size());
    for (size_t r = 0; r < x.size(); r += w.size()) {
        float ss = 0;
        for (size_t j = 0; j < w.size(); j++)
            ss += expand(x[r + j]) * expand(x[r + j]);
        float inv = 1.f / std::sqrt(ss / w.size() + eps);
        for (size_t j = 0; j < w.size(); j++)
            y[r + j] = bf(expand(x[r + j]) * inv * expand(w[j]));
    }
    return y;
}

inline void sinkhorn(const float *mix, const float *s, const float *base, float *out) {
    constexpr float eps = 1.e-6f;
    for (int i = 0; i < 24; i++) {
        float z = mix[i] * s[std::min(i / 4, 2)] + base[i];
        out[i] = i < 4 ? 1.f / (1.f + std::exp(-z)) + eps : i < 8 ? 2.f / (1.f + std::exp(-z)) : z;
    }
    float *a = out + 8;
    for (int i = 0; i < 16; i += 4) {
        float high = *std::max_element(a + i, a + i + 4), sum = 0;
        for (int j = i; j < i + 4; j++)
            sum += (a[j] = std::exp(a[j] - high));
        for (int j = i; j < i + 4; j++)
            a[j] = a[j] / sum + eps;
    }
    for (int pass = 1; pass < 40; pass++)
        for (int i = 0; i < 4; i++) {
            int start = pass % 2 ? i : 4 * i, stride = pass % 2 ? 4 : 1;
            float sum = 0;
            for (int j = 0; j < 4; j++)
                sum += a[start + j * stride];
            for (int j = 0; j < 4; j++)
                a[start + j * stride] /= sum + eps;
        }
}

inline void route(const float *logits, const float *bias, int n, uint32_t *ids, float *weights) {
    std::vector<float> raw(n);
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (int i = 0; i < n; i++)
        raw[i] = std::sqrt(logits[i] > 20 ? logits[i] : std::log1p(std::exp(logits[i])));
    std::stable_sort(order.begin(), order.end(),
                     [&](int i, int j) { return raw[i] + bias[i] > raw[j] + bias[j]; });
    float total = 0;
    for (int i = 0; i < 6; i++) {
        ids[i] = order[i];
        total += (weights[i] = raw[order[i]]);
    }
    for (int i = 0; i < 6; i++)
        weights[i] = weights[i] / (total + 1.e-20f) * 1.5f;
}
} // namespace ref
