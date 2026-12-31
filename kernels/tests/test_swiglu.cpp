#include "bench_check.hpp"
#include "../hip/formats.hpp"
#include "oracle.hpp"
#include <random>

// Mirror the fused GEMV's ordered group sums with host FP32.
static vector<float> replay(const vector<hm_bf16> &x, const vector<uint8_t> &data,
                            const vector<uint8_t> &scales, int n) {
    constexpr int k = 768;
    float a[k], sx[k / 32];
    for (int b = 0; b < k / 32; b++) {
        float peak = 1.e-4f;
        for (int j = 0; j < 32; j++) peak = std::max(peak, std::abs(hm::expand(x[b * 32 + j])));
        sx[b] = hm::scale(hm::ceil_scale(peak / 448.f));
        for (int j = 0; j < 32; j++)
            a[b * 32 + j] = hm::expand(hm::round_e4m3(hm::expand(x[b * 32 + j]) / sx[b]));
    }
    vector<float> values(n);
    for (int i = 0; i < n; i++) {
        float total = 0;
        for (int b = 0; b < k / 32; b++) {
            float dot = 0;
            for (int j = 0; j < 32; j += 8) {
                unsigned word;
                __builtin_memcpy(&word, &data[(i * k + 32 * b + j) / 2], 4);
                auto decoded = hm::decode8(word);
                for (int t = 0; t < 8; t++) {
                    uint16_t half = decoded.v[t / 2] >> (16 * (t % 2));
                    dot = std::fma(a[b * 32 + j + t], float(std::bit_cast<_Float16>(half)), dot);
                }
            }
            total += dot * sx[b] * hm::scale(scales[i * (k / 32) + b]);
        }
        values[i] = total;
    }
    return values;
}

int main() {
    // Replay the benchmark after invalid_inputs and the first pair of 768x5120 matrices.
    constexpr int n = 5120, k = 768;
    std::mt19937 rng(1151);
    rng.discard(32 + n + 2 * (n * k / 2 + n * k / 32));
    vector<hm_bf16> x(k);
    for (auto &v : x) v = ref::bf((int(rng() % 2049) - 1024) / 1024.f);
    Errors check;
    // The first three groups contribute 2^25, 1, -2^25. A butterfly fold
    // cancels the large terms first and incorrectly produces BF16 0x3f3b.
    vector<hm_bf16> ones(k, ref::bf(1));
    struct Matrix { vector<uint8_t> data, scales; };
    Matrix gate{vector<uint8_t>(k / 2), vector<uint8_t>(k / 32, 127)};
    Matrix up = gate;
    gate.data[0] = gate.data[16] = up.data[0] = 2;
    gate.data[32] = 10;
    gate.scales[0] = gate.scales[2] = 152;
    float g0 = ref::project(ones, gate.data, gate.scales, 1, k, false)[0];
    float u0 = ref::project(ones, up.data, up.scales, 1, k, false)[0];
    check.compare(g0, 0);
    check.compare(u0, 1);
    auto fused_bits = [&](float gate_sum) { return hm::bf16(hm::projected_swiglu(gate_sum, u0)); };
    check.compare(fused_bits(1), 0x3f3b);
    check.compare(fused_bits(replay(ones, gate.data, gate.scales, 1)[0]), 0);
    gate.data.resize(32 * k / 2);
    gate.scales.resize(k, 127);
    up.data.resize(32 * k / 2);
    up.scales.resize(k, 127);
    Matrix down{vector<uint8_t>(k * 16, 2), vector<uint8_t>(k, 127)};
    vector<float> persistent(k);
    ref::expert(ones, gate, up, down, 32, false, 1, persistent);
    check.exact(persistent, vector<float>(k));

    vector<float> y[2];
    for (auto &v : y) {
        vector<uint8_t> data(n * k / 2), scales(n * k / 32);
        for (auto &w : data) w = rng();
        for (auto &s : scales) s = 123 + rng() % 3;
        v = ref::project(x, data, scales, n, k, false);
        check.exact(replay(x, data, scales, n), v);
    }
    check.compare(y[1][1519], -0x1.7dp+0f);
    check.compare(y[1][3189], -0x1.89p-1f);
    // One FP32 step away from zero at either tie changes the fused BF16 result.
    for (int i : {1519, 3189}) {
        float u = y[1][i], g = y[0][i];
        auto fused = [&](float v) { return hm::expand(hm::bf16(hm::projected_swiglu(g, v))); };
        float diff = std::abs(fused(u) - fused(std::nextafter(u, -INFINITY)));
        if (i == 1519)
            check.compare(diff, .0625f);
        else
            check.compare(diff / std::abs(fused(u)), .00865800865f);
    }
    for (int i = 0; i < n; i++) {
        float g = y[0][i], u = y[1][i];
        auto expected = ref::bf(ref::swiglu(ref::expand(ref::bf(g)), ref::expand(ref::bf(u))));
        check.compare(hm::bf16(hm::projected_swiglu(g, u)), expected);
    }
    check.compare(hm::projected_swiglu(y[0][3189], y[1][3189]),
                  ref::swiglu(ref::expand(ref::bf(y[0][3189])), -0x1.88p-1f));
}
