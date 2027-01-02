#pragma once
#include "oracle.hpp"
#include "../hip/formats.hpp"
#include "bench_check.hpp"
#include <random>

namespace v6 {
using std::vector;
// Sweep each byte position independently so another NaN cannot mask a missed one.
#ifdef __HIPCC__
__host__ __device__
#endif
inline bool fp8_matches(unsigned i) {
    unsigned code = i % 256, shift = (i / 256) * 8;
    unsigned word = (0x80427e01u & ~(255u << shift)) | (code << shift);
    unsigned flags = hm::fp8_nan_flags(word) & 0x80808080u;
    if ((code & 127) == 127) return flags == (128u << shift);
    return !flags && hm::fp8_fast_pair<false>(word) == hm::fp8_pair(word) &&
           hm::fp8_fast_pair<true>(word) == hm::fp8_pair(word >> 16);
}

struct Matrix {
    vector<uint8_t> data, scales;
};

// Same native-format fixture on the build host and the target GPU.
struct Moe {
    const unsigned m, h, k;
    vector<unsigned> ids{4, 0, 5, 1, 2, 3};
    vector<float> routes{.125f, .25f, .375f, .125f, .25f, .375f};
    vector<hm_bf16> x;
    vector<float> expected, ulp_bound;
    Matrix w[7][3];

    static float bf16_ulp(float v) {
        uint16_t mag = ref::bf(std::abs(v));
        return ref::expand(uint16_t(mag + 1)) - ref::expand(mag);
    }

    float route(unsigned r, unsigned id) const {
        auto first = ids.begin() + 6 * r;
        return id == 6 ? 1.f : routes[std::find(first, first + 6, id) - ids.begin()];
    }

    explicit Moe(unsigned rows = 1, unsigned hidden = 768, unsigned width = 5120)
        : m(rows), h(hidden), k(width), x(k) {
        std::mt19937 rng(1151);
        auto input = [&] { return ref::bf((int(rng() % 2049) - 1024) / 1024.f); };
        std::generate(x.begin(), x.end(), input);
        for (unsigned id = 0; id < 7; id++) {
            bool shared = id == 6;
            for (auto &a : w[id]) {
                a.data.resize(k * h / (shared ? 1 : 2));
                a.scales.resize(k * h / (shared ? 1024 : 32));
                for (auto &v : a.data) {
                    v = rng();
                    if (shared && (v & 127) == 127) v ^= 1;
                }
                for (auto &s : a.scales) s = (shared ? 113 : 118) + rng() % 3;
            }
        }
        x.resize(m * k);
        std::generate(x.begin() + k, x.end(), input);
        for (unsigned r = 0; r < m; r++) {
            if (r) {
                for (unsigned j = 0; j < 6; j++) {
                    ids.push_back((ids[j] + r) % 6);
                    routes.push_back(routes[(j + r) % 6]);
                }
            }
            vector<hm_bf16> row(x.begin() + r * k, x.begin() + (r + 1) * k);
            vector<float> out(k), bound(k);
            for (unsigned id = 0; id < 7; id++) {
                vector<float> prev = out;
                ref::expert(row, w[id][0], w[id][1], w[id][2], h, id == 6, route(r, id), out);
                for (unsigned c = 0; c < k; c++) bound[c] += bf16_ulp(out[c] - prev[c]);
            }
            expected.insert(expected.end(), out.begin(), out.end());
            ulp_bound.insert(ulp_bound.end(), bound.begin(), bound.end());
        }
    }

    void verify(Errors &e, const vector<float> &got) const {
        if (got.size() != expected.size()) fail("wrong fast MoE output size");
        for (unsigned i = 0; i < got.size(); i++) {
            // Each expert output rounds to BF16 before summation, so a 1-FP32-ULP
            // dot2acc tie flip shifts a summand by at most one BF16 ULP of that
            // summand (even when opposite-sign experts cancel in the final sum).
            e.compare(got[i], expected[i], std::min(1.e-3f, ulp_bound[i]));
        }
    }
};
} // namespace v6
