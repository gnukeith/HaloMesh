// 0-ULP parity and contract tests for Wave 1 M=1 & Layer-Fusion Trio:
//   1. k_hc_proj_sinkhorn_m1_8blk
//   2. k_gate_route_quant_m1
//   3. k_rope_pack_q_index
//
// Runs host launcher validation + exact CPU reference parity on every build host,
// and optional live GPU parity when HALOMESH_TEST_GPU=1.

#include "runtime_internal.hpp"
#include "../../hip/formats.hpp"
#include "../../hip/packed.hpp"
#include "../../hip/grouped.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

namespace {

using namespace hmrt;

int g_failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

inline uint32_t f32_bits(float x) { return std::bit_cast<uint32_t>(x); }

inline uint32_t lcg(uint32_t &s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

inline uint16_t rand_bf16(uint32_t &s, float scale = 0.0625f) {
    int v = int((lcg(s) >> 16) % 201u) - 100;
    return hm::bf16(float(v) * scale);
}

inline float rand_f32(uint32_t &s, float scale = 0.03125f) {
    int v = int((lcg(s) >> 16) % 401u) - 200;
    return float(v) * scale;
}

inline float host_rsqrt(float x) { return 1.f / std::sqrt(x); }

// Exact IEEE-754 binary16 round-to-nearest-even encoding from FP32.
inline uint16_t f32_to_fp16_bits(float x) {
    uint32_t u = f32_bits(x);
    uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    uint32_t exp = (u >> 23) & 0xffu;
    uint32_t frac = u & 0x7fffffu;
    if (exp == 0xffu) return uint16_t(sign | 0x7c00u | (frac ? 0x0200u : 0u));
    int e = int(exp) - 127 + 15;
    if (e >= 31) return uint16_t(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return sign;
        uint32_t mant = frac | 0x800000u;
        int shift = 14 - e;
        uint32_t half = 1u << (shift - 1);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t rounded = (mant >> shift) + ((rem > half || (rem == half && ((mant >> shift) & 1u))) ? 1u : 0u);
        return uint16_t(sign | rounded);
    }
    uint32_t rem = frac & 0x1fffu;
    uint32_t mant = (frac >> 13) + ((rem > 0x1000u || (rem == 0x1000u && ((frac >> 13) & 1u))) ? 1u : 0u);
    if (mant == 0x400u) {
        mant = 0u;
        ++e;
        if (e >= 31) return uint16_t(sign | 0x7c00u);
    }
    return uint16_t(sign | (uint32_t(e) << 10) | mant);
}

inline float sim_shfl_down_sum32(const std::array<float, 32> &in) {
    std::array<float, 32> cur = in;
    for (int o = 16; o; o >>= 1) {
        std::array<float, 32> next = cur;
        for (int i = 0; i < 32; ++i) {
            int src = (i + o < 32) ? (i + o) : i;
            next[i] = cur[i] + cur[src];
        }
        cur = next;
    }
    return cur[0];
}

inline float sim_sum_wave32(const std::array<float, 32> &in) {
    std::array<float, 32> cur = in;
    for (unsigned mask : {16u, 8u, 4u, 2u, 1u}) {
        std::array<float, 32> next{};
        for (unsigned i = 0; i < 32u; ++i) next[i] = cur[i] + cur[i ^ mask];
        cur = next;
    }
    return cur[0];
}

inline float sim_max_wave32(const std::array<float, 32> &in) {
    std::array<float, 32> cur = in;
    for (unsigned mask : {16u, 8u, 4u, 2u, 1u}) {
        std::array<float, 32> next{};
        for (unsigned i = 0; i < 32u; ++i) next[i] = std::fmax(cur[i], cur[i ^ mask]);
        cur = next;
    }
    return cur[0];
}

inline float sim_hc_dot_chunk(float dot, const uint16_t *x, const float *w) {
    for (unsigned i = 0; i < 8u; ++i) dot = std::fmaf(hm::expand(x[i]), w[i], dot);
    return dot;
}

inline float sim_hc_square_chunk(float ss, const uint16_t *x) {
    for (unsigned i = 0; i < 8u; ++i) {
        float f = hm::expand(x[i]);
        ss = std::fmaf(f, f, ss);
    }
    return ss;
}

struct HcResult {
    std::array<float, 24> mix{};
    std::array<float, 24> sinkhorn{};
    bool rejected = false;
};

void run_sinkhorn_16lane(const std::array<float, 24> &mix, const std::array<float, 3> &scale,
                         const std::array<float, 24> &base, std::array<float, 24> &out,
                         bool &rejected, bool use_fma = true) {
    constexpr float eps = 1.e-6f;
    for (unsigned lane = 0; lane < 8u; ++lane) {
        float z = use_fma ? std::fmaf(mix[lane], scale[lane / 4u], base[lane])
                          : (mix[lane] * scale[lane / 4u] + base[lane]);
        if (!std::isfinite(z)) rejected = true;
        float p = 1.f / (1.f + std::exp(-z));
        out[lane] = lane < 4u ? p + eps : 2.f * p;
    }
    std::array<float, 16> a{};
    for (unsigned lane = 0; lane < 16u; ++lane) {
        a[lane] = use_fma ? std::fmaf(mix[8u + lane], scale[2], base[8u + lane])
                          : (mix[8u + lane] * scale[2] + base[8u + lane]);
        if (!std::isfinite(a[lane])) rejected = true;
    }
    // maximum<4> within each 4-lane row
    for (unsigned row = 0; row < 4u; ++row) {
        float m0 = std::fmax(a[row * 4 + 0], a[row * 4 + 2]);
        float m1 = std::fmax(a[row * 4 + 1], a[row * 4 + 3]);
        float m = std::fmax(m0, m1);
        for (unsigned c = 0; c < 4u; ++c) a[row * 4 + c] = std::exp(a[row * 4 + c] - m);
    }
    auto sum4_stride = [&](const std::array<float, 16> &in, unsigned stride) {
        std::array<float, 16> t{}, res{};
        for (unsigned i = 0; i < 16u; ++i) t[i] = in[i] + in[i ^ stride];
        for (unsigned i = 0; i < 16u; ++i) res[i] = t[i] + t[i ^ (stride * 2u)];
        return res;
    };
    auto rs = sum4_stride(a, 1u);
    for (unsigned i = 0; i < 16u; ++i) a[i] = a[i] / rs[i] + eps;
    auto cs = sum4_stride(a, 4u);
    for (unsigned i = 0; i < 16u; ++i) a[i] /= cs[i] + eps;
    for (int iter = 1; iter < 20; ++iter) {
        rs = sum4_stride(a, 1u);
        for (unsigned i = 0; i < 16u; ++i) a[i] /= rs[i] + eps;
        cs = sum4_stride(a, 4u);
        for (unsigned i = 0; i < 16u; ++i) a[i] /= cs[i] + eps;
    }
    for (unsigned lane = 0; lane < 16u; ++lane) {
        if (!std::isfinite(a[lane])) rejected = true;
        out[8u + lane] = a[lane];
    }
}

// Exact host model of unfused k_hc_proj_split<1> + ops.hip::sinkhorn.
HcResult sim_hc_unfused(const std::vector<uint16_t> &x, const std::vector<float> &fn,
                        const std::array<float, 3> &scale, const std::array<float, 24> &base) {
    constexpr unsigned chunks = kHcDim / 8;
    constexpr unsigned split_chunks = chunks / 8;
    HcResult res;
    for (unsigned m = 0; m < 24u; ++m) {
        std::array<float, 8> ss_part{}, dot_part{};
        for (unsigned split = 0; split < 8u; ++split) {
            unsigned start = split * split_chunks;
            unsigned end = start + split_chunks;
            std::array<float, 8> sh_ss{}, sh_dot{};
            for (unsigned w = 0; w < 8u; ++w) {
                std::array<float, 32> l_ss{}, l_dot{};
                for (unsigned lane = 0; lane < 32u; ++lane) {
                    unsigned t = w * 32u + lane;
                    float ss = 0.f, dot = 0.f;
                    for (unsigned i = start + t; i < end; i += 256u) {
                        const uint16_t *xp = x.data() + i * 8u;
                        const float *wp = fn.data() + (size_t(m) * chunks + i) * 8u;
                        ss = sim_hc_square_chunk(ss, xp);
                        dot = sim_hc_dot_chunk(dot, xp, wp);
                    }
                    l_ss[lane] = ss;
                    l_dot[lane] = dot;
                }
                sh_ss[w] = sim_shfl_down_sum32(l_ss);
                sh_dot[w] = sim_shfl_down_sum32(l_dot);
            }
            std::array<float, 32> top_ss{}, top_dot{};
            for (unsigned w = 0; w < 8u; ++w) {
                top_ss[w] = sh_ss[w];
                top_dot[w] = sh_dot[w];
            }
            ss_part[split] = sim_shfl_down_sum32(top_ss);
            dot_part[split] = sim_shfl_down_sum32(top_dot);
        }
        float ss_tot = 0.f, dot_tot = 0.f;
        for (unsigned s = 0; s < 8u; ++s) {
            ss_tot += ss_part[s];
            dot_tot += dot_part[s];
        }
        res.mix[m] = dot_tot * host_rsqrt(ss_tot / float(kHcDim) + 1e-20f);
    }
    run_sinkhorn_16lane(res.mix, scale, base, res.sinkhorn, res.rejected);
    return res;
}

// Exact host model of k_hc_proj_sinkhorn_m1_8blk with arbitrary block arrival order.
HcResult sim_hc_8blk(const std::vector<uint16_t> &x, const std::vector<float> &fn,
                     const std::array<float, 3> &scale, const std::array<float, 24> &base,
                     const std::array<unsigned, 8> &arrival_order, uint32_t &counter,
                     bool naive_32lane_bug = false, bool sinkhorn_fma = true) {
    constexpr unsigned chunks = kHcDim / 8;
    constexpr unsigned split_chunks = chunks / 8;
    std::array<float, 8 * 32> partial{};
    HcResult res;
    for (unsigned step = 0; step < 8u; ++step) {
        unsigned split = arrival_order[step];
        unsigned start = split * split_chunks;
        std::array<std::array<uint16_t, 8>, split_chunks> sh_x{};
        std::array<float, 8> sh_ss{};
        std::array<float, 25> sh_dot{};

        for (unsigned wave = 0; wave < 8u; ++wave) {
            std::array<float, 32> lane_ss{};
            for (unsigned lane = 0; lane < 32u; ++lane) {
                unsigned t = wave * 32u + lane;
                std::memcpy(sh_x[t].data(), x.data() + (start + t) * 8u, 16u);
                float ss = sim_hc_square_chunk(0.f, sh_x[t].data());
                if (t < 64u) {
                    std::memcpy(sh_x[256u + t].data(), x.data() + (start + 256u + t) * 8u, 16u);
                    ss = sim_hc_square_chunk(ss, sh_x[256u + t].data());
                }
                lane_ss[lane] = ss;
            }
            sh_ss[wave] = sim_sum_wave32(lane_ss);
        }
        std::array<float, 32> top_ss{};
        for (unsigned i = 0; i < 8u; ++i) top_ss[i] = sh_ss[i];
        sh_dot[24] = sim_sum_wave32(top_ss);

        for (unsigned wave = 0; wave < 8u; ++wave) {
            for (unsigned c = 0; c < 3u; ++c) {
                unsigned m = wave * 3u + c;
                if (naive_32lane_bug) {
                    std::array<float, 32> lane_d{};
                    for (unsigned lane = 0; lane < 32u; ++lane) {
                        float d = 0.f;
                        for (unsigned idx = lane; idx < split_chunks; idx += 32u) {
                            const float *w0 = fn.data() + (size_t(m) * chunks + start + idx) * 8u;
                            d = sim_hc_dot_chunk(d, sh_x[idx].data(), w0);
                        }
                        lane_d[lane] = d;
                    }
                    sh_dot[m] = sim_sum_wave32(lane_d);
                } else {
                    std::array<float, 32> wsum{};
                    for (unsigned vw = 0; vw < 8u; ++vw) {
                        std::array<float, 32> lane_d{};
                        for (unsigned lane = 0; lane < 32u; ++lane) {
                            unsigned idx = vw * 32u + lane;
                            const float *w0 = fn.data() + (size_t(m) * chunks + start + idx) * 8u;
                            float d = sim_hc_dot_chunk(0.f, sh_x[idx].data(), w0);
                            if (vw < 2u) {
                                unsigned idx2 = idx + 256u;
                                const float *w1 = fn.data() + (size_t(m) * chunks + start + idx2) * 8u;
                                d = sim_hc_dot_chunk(d, sh_x[idx2].data(), w1);
                            }
                            lane_d[lane] = d;
                        }
                        wsum[vw] = sim_sum_wave32(lane_d);
                    }
                    sh_dot[m] = sim_sum_wave32(wsum);
                }
            }
        }
        for (unsigned lane = 0; lane < 25u; ++lane) partial[split * 32u + lane] = sh_dot[lane];
        uint32_t prev = counter++;
        if (prev == 7u) {
            counter = 0u;
            std::array<float, 25> totals{};
            for (unsigned lane = 0; lane < 25u; ++lane) {
                float sum = 0.f;
                for (unsigned s = 0; s < 8u; ++s) sum += partial[s * 32u + lane];
                totals[lane] = sum;
            }
            float inv = host_rsqrt(totals[24] / float(kHcDim) + 1e-20f);
            for (unsigned m = 0; m < 24u; ++m) res.mix[m] = totals[m] * inv;
            run_sinkhorn_16lane(res.mix, scale, base, res.sinkhorn, res.rejected, sinkhorn_fma);
        }
    }
    return res;
}

// Host HMZ3 encoder matching kernels/tests/oracle.hpp:ref::Zip.
struct HostZip3 {
    std::vector<uint8_t> sm, escape;
    std::vector<uint32_t> planes, prefix;
    uint8_t first = 120;

    explicit HostZip3(const std::vector<uint16_t> &w, uint8_t base_exp = 120)
        : sm(w.size()), planes(3 * (w.size() / 32u), 0u), prefix(w.size() / 32u, 0u),
          first(base_exp) {
        for (size_t i = 0; i < w.size(); ++i) {
            unsigned e = (w[i] >> 7) & 255u;
            unsigned code = (e >= first && e < unsigned(first) + 7u) ? (e - first) : 7u;
            if ((i % 32u) == 0u) prefix[i / 32u] = uint32_t(escape.size());
            if (code == 7u) escape.push_back(uint8_t(e));
            sm[i] = uint8_t((w[i] & 0x7fu) | ((w[i] >> 8) & 0x80u));
            for (unsigned b = 0; b < 3u; ++b)
                planes[3u * (i / 32u) + b] |= ((code >> b) & 1u) << (i % 32u);
        }
        escape.push_back(0u);
    }

    hm_zip3 view() const {
        return hm_zip3{sm.data(), planes.data(), prefix.data(), escape.data(), first};
    }
};

struct GateRouteQuantResult {
    std::vector<float> logits;
    std::array<uint32_t, 6> ids{};
    std::array<float, 6> routes{};
    std::vector<uint8_t> moe_groups;
    bool rejected = false;
};

// Independent first-principles E4M3FN + UE8M0 + binary16 byte oracle for moe_groups.
// Avoids hm::activation_scale / hm::inverse_activation_scale / hm::round_e4m3 so
// quantization and layout bugs cannot cancel out against sim_quant_group_host.
void independent_quant_group_oracle(const uint16_t *x32, uint8_t *dst68, bool &rejected) {
    std::array<float, 32> v{};
    float peak = 1.e-4f;
    for (unsigned i = 0; i < 32u; ++i) {
        uint32_t bits = uint32_t(x32[i]) << 16;
        v[i] = std::bit_cast<float>(bits);
        if (!std::isfinite(v[i])) rejected = true;
        float av = std::fabs(v[i]);
        if (av > peak) peak = av;
    }
    int pe = 0;
    (void)std::frexp(peak, &pe);
    int e = pe - 9;
    while (448.f * std::ldexp(1.f, e) < peak) ++e;
    const float s = std::ldexp(1.f, e);
    auto quant_e4m3fn = [](float y) -> float {
        const bool neg = std::signbit(y);
        const float mag = std::fabs(y);
        if (mag == 0.f) return neg ? -0.f : 0.f;
        float q = 0.f;
        if (mag < 0x1p-6f) {
            q = std::nearbyint(mag * 512.f) / 512.f;
        } else {
            const int exp = std::ilogb(mag);
            q = std::ldexp(std::nearbyint(std::ldexp(mag, 3 - exp)), exp - 3);
        }
        return neg ? -q : q;
    };
    for (unsigned i = 0; i < 32u; i += 2u) {
        uint16_t ha = f32_to_fp16_bits(quant_e4m3fn(v[i] / s));
        uint16_t hb = f32_to_fp16_bits(quant_e4m3fn(v[i + 1u] / s));
        std::memcpy(dst68 + i * 2u, &ha, 2u);
        std::memcpy(dst68 + i * 2u + 2u, &hb, 2u);
    }
    std::memcpy(dst68 + 64u, &s, 4u);
}

inline float host_softplus_fma(float z) {
    if (z > 20.f) return z;
    float e = std::exp(z), t = 1.f + e;
    return std::fmaf(std::log2(t), 0x1.62e43p-1f, (e - (t - 1.f)) / t);
}

inline float host_softplus_unfused(float z) {
    if (z > 20.f) return z;
    float e = std::exp(z), t = 1.f + e;
    return std::log2(t) * 0x1.62e43p-1f + (e - (t - 1.f)) / t;
}

void sim_quant_group_host(const uint16_t *x32, uint8_t *dst68, bool &rejected) {
    std::array<float, 32> v{}, av{};
    for (unsigned lane = 0; lane < 32u; ++lane) {
        v[lane] = hm::expand(x32[lane]);
        if (!std::isfinite(v[lane])) rejected = true;
        av[lane] = std::fabs(v[lane]);
    }
    float s = hm::activation_scale(std::fmax(sim_max_wave32(av), 1.e-4f));
    float inv = hm::inverse_activation_scale(s);
    for (unsigned lane = 0; lane < 32u; lane += 2u) {
        float a = hm::expand(hm::round_e4m3(v[lane] * inv));
        float b = hm::expand(hm::round_e4m3(v[lane + 1u] * inv));
        uint16_t ha = f32_to_fp16_bits(a), hb = f32_to_fp16_bits(b);
        std::memcpy(dst68 + lane * 2u, &ha, 2u);
        std::memcpy(dst68 + lane * 2u + 2u, &hb, 2u);
    }
    std::memcpy(dst68 + 64u, &s, 4u);
}

void sim_route_row_host(const std::vector<float> &logits, const std::vector<float> &bias,
                        unsigned experts, bool rounded, std::array<uint32_t, 6> &ids,
                        std::array<float, 6> &routes, bool &rejected,
                        bool use_softplus_fma = true) {
    std::array<float, 512> raw{};
    std::array<std::array<float, 16>, 32> score{};
    for (unsigned lane = 0; lane < 32u; ++lane) {
        for (unsigned i = 0; i < 16u; ++i) {
            unsigned e = lane + i * 32u;
            score[lane][i] = -std::numeric_limits<float>::infinity();
            if (e < experts) {
                float z = logits[e], b = bias[e];
                if (!std::isfinite(z) || !std::isfinite(b)) {
                    rejected = true;
                    z = b = 0.f;
                }
                float sp = use_softplus_fma ? host_softplus_fma(z) : host_softplus_unfused(z);
                float v = std::sqrt(sp);
                raw[e] = v;
                score[lane][i] = v + b;
            }
        }
    }
    float total = 0.f;
    std::array<float, 6> mine{};
    for (unsigned slot = 0; slot < 6u; ++slot) {
        std::array<float, 32> best{};
        std::array<uint32_t, 32> id{};
        for (unsigned lane = 0; lane < 32u; ++lane) {
            best[lane] = -std::numeric_limits<float>::infinity();
            id[lane] = UINT32_MAX;
            for (unsigned i = 0; i < 16u; ++i) {
                if (score[lane][i] > best[lane]) {
                    best[lane] = score[lane][i];
                    id[lane] = lane + i * 32u;
                }
            }
        }
        float high = sim_max_wave32(best);
        uint32_t chosen = UINT32_MAX;
        for (unsigned lane = 0; lane < 32u; ++lane)
            if (best[lane] == high && id[lane] < chosen) chosen = id[lane];
        float value = raw[chosen];
        total += value;
        ids[slot] = chosen;
        mine[slot] = value;
        for (unsigned lane = 0; lane < 32u; ++lane)
            for (unsigned i = 0; i < 16u; ++i)
                if (lane + i * 32u == chosen)
                    score[lane][i] = -std::numeric_limits<float>::infinity();
    }
    for (unsigned slot = 0; slot < 6u; ++slot)
        routes[slot] = hm::route_weight(mine[slot], total, rounded);
}

// Exact host model of unfused dense_rows<1> + moe_fast_quant + hm::route_row<false>.
GateRouteQuantResult sim_gate_unfused(const std::vector<uint16_t> &x,
                                      const std::vector<uint16_t> &w_bf16,
                                      const HostZip3 *zip,
                                      const std::vector<float> &bias,
                                      unsigned experts, unsigned k, bool rounded) {
    GateRouteQuantResult res;
    res.logits.assign(experts, 0.f);
    res.moe_groups.assign((k / 32u) * HM_GROUP_BYTES, 0u);
    const unsigned groups = k / 8u;
    for (unsigned col = 0; col < experts; ++col) {
        const unsigned shift = (k >= 2048u && !(k % 1024u)) ? ((col * 8u) % groups) : 0u;
        std::array<float, 32> lane_sum{};
        for (unsigned lane = 0; lane < 32u; ++lane) {
            float acc[4]{};
            for (unsigned step = lane; step < groups; step += 32u) {
                unsigned g = step + shift;
                if (g >= groups) g -= groups;
                uint16_t w8[8];
                if (zip) {
                    size_t idx = size_t(col) * k + size_t(g) * 8u;
                    auto zs = hm::unzip8(zip->view(), hm::zip_block(zip->view(), idx / 32u), idx);
                    for (unsigned j = 0; j < 8u; ++j) w8[j] = zs[j];
                } else {
                    std::memcpy(w8, w_bf16.data() + size_t(col) * k + size_t(g) * 8u, 16u);
                }
                for (unsigned j = 0; j < 8u; ++j)
                    acc[j & 3u] = std::fmaf(hm::expand(w8[j]), hm::expand(x[size_t(g) * 8u + j]),
                                            acc[j & 3u]);
            }
            lane_sum[lane] = hm::dense_sum(acc);
        }
        float sum = sim_sum_wave32(lane_sum);
        if (!std::isfinite(sum)) res.rejected = true;
        res.logits[col] = sum;
    }
    for (unsigned g = 0; g < k / 32u; ++g)
        independent_quant_group_oracle(x.data() + size_t(g) * 32u,
                                       res.moe_groups.data() + size_t(g) * HM_GROUP_BYTES,
                                       res.rejected);
    sim_route_row_host(res.logits, bias, experts, rounded, res.ids, res.routes, res.rejected, true);
    return res;
}

// Exact host model of k_gate_route_quant_m1 with arbitrary block arrival order.
GateRouteQuantResult sim_gate_fused(const std::vector<uint16_t> &x,
                                    const std::vector<uint16_t> &w_bf16,
                                    const HostZip3 *zip,
                                    const std::vector<float> &bias,
                                    unsigned experts, unsigned k, bool rounded,
                                    const std::vector<unsigned> &block_order,
                                    uint32_t &counter, bool omit_shift_bug = false,
                                    bool use_softplus_fma = true) {
    GateRouteQuantResult res;
    res.logits.assign(experts, 0.f);
    res.moe_groups.assign((k / 32u) * HM_GROUP_BYTES, 0u);
    const unsigned grid = (experts + 3u) / 4u;
    const unsigned total_waves = grid * 4u;
    const unsigned k_groups = k / 32u;
    const unsigned groups = k / 8u;
    for (unsigned step_blk = 0; step_blk < grid; ++step_blk) {
        unsigned bx = block_order[step_blk];
        std::array<float, 4> sh_logits{};
        for (unsigned wave = 0; wave < 4u; ++wave) {
            unsigned col = bx * 4u + wave;
            for (unsigned g = col; g < k_groups; g += total_waves)
                sim_quant_group_host(x.data() + size_t(g) * 32u,
                                     res.moe_groups.data() + size_t(g) * HM_GROUP_BYTES,
                                     res.rejected);
            if (col < experts) {
                const unsigned shift =
                    (!omit_shift_bug && k >= 2048u && !(k % 1024u)) ? ((col * 8u) % groups) : 0u;
                std::array<float, 32> lane_sum{};
                for (unsigned lane = 0; lane < 32u; ++lane) {
                    float acc[4]{};
                    for (unsigned step = lane; step < groups; step += 32u) {
                        unsigned g = step + shift;
                        if (g >= groups) g -= groups;
                        uint16_t w8[8];
                        if (zip) {
                            size_t idx = size_t(col) * k + size_t(g) * 8u;
                            auto zs = hm::unzip8(zip->view(), hm::zip_block(zip->view(), idx / 32u),
                                                 idx);
                            for (unsigned j = 0; j < 8u; ++j) w8[j] = zs[j];
                        } else {
                            std::memcpy(w8, w_bf16.data() + size_t(col) * k + size_t(g) * 8u, 16u);
                        }
                        for (unsigned j = 0; j < 8u; ++j)
                            acc[j & 3u] =
                                std::fmaf(hm::expand(w8[j]), hm::expand(x[size_t(g) * 8u + j]),
                                          acc[j & 3u]);
                    }
                    lane_sum[lane] = hm::dense_sum(acc);
                }
                sh_logits[wave] = sim_sum_wave32(lane_sum);
            }
        }
        for (unsigned lane = 0; lane < 4u; ++lane) {
            unsigned out_col = bx * 4u + lane;
            if (out_col < experts) {
                if (!std::isfinite(sh_logits[lane])) res.rejected = true;
                res.logits[out_col] = sh_logits[lane];
            }
        }
        uint32_t prev = counter++;
        if (prev == grid - 1u) {
            counter = 0u;
            sim_route_row_host(res.logits, bias, experts, rounded, res.ids, res.routes,
                               res.rejected, use_softplus_fma);
        }
    }
    return res;
}

inline float host_rope_freq(int layer, int pair) {
    bool yarn = layer >= 2 && layer < 40;
    float f = hm::rope_freq[yarn ? 1 : 0][pair];
    if (!yarn) return f;
    float ramp = std::fmin(1.f, std::fmax(0.f, (float(pair) - 15.f) / 10.f));
    return f * (1.f - ramp) + (f / 16.f) * ramp;
}

// Exact host model of unfused k_rope_heads (heads=32, head_dim=128, last_dims=64) + k_pack_q_index.
std::vector<uint8_t> sim_rope_pack_unfused(const std::vector<uint16_t> &q,
                                           const std::vector<uint32_t> &positions,
                                           uint32_t rows, int layer) {
    std::vector<uint16_t> q_rot = q;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t h = 0; h < 32u; ++h) {
            uint16_t *base = q_rot.data() + (size_t(r) * 32u + h) * 128u + 64u;
            for (uint32_t i = 0; i < 32u; ++i) {
                float phase = float(positions[r]) * host_rope_freq(layer, int(i));
                float s = std::sin(phase), c = std::cos(phase);
                float a = hm::expand(base[2u * i]), b = hm::expand(base[2u * i + 1u]);
                base[2u * i] = hm::bf16(a * c - b * s);
                base[2u * i + 1u] = hm::bf16(b * c + a * s);
            }
        }
    }
    std::vector<uint8_t> out(size_t(rows) * 32u * 68u, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t h = 0; h < 32u; ++h) {
            const uint16_t *src = q_rot.data() + (size_t(r) * 32u + h) * 128u;
            uint8_t *dst = out.data() + (size_t(r) * 32u + h) * 68u;
            for (int g = 0; g < 4; ++g) {
                std::array<float, 32> xs{}, ax{};
                for (unsigned lane = 0; lane < 32u; ++lane) {
                    xs[lane] = hm::expand(src[g * 32 + int(lane)]);
                    ax[lane] = std::fabs(xs[lane]);
                }
                float peak = sim_max_wave32(ax);
                uint8_t sc = hm::ceil_scale(std::fmax(peak, 6.f * 0x1p-126f) / 6.f);
                float s = hm::scale(sc);
                for (unsigned lane = 0; lane < 32u; lane += 2u) {
                    uint8_t c0 = hm::encode4(xs[lane] / s);
                    uint8_t c1 = hm::encode4(xs[lane + 1u] / s);
                    dst[g * 16 + int(lane >> 1)] = uint8_t(c0 | (c1 << 4));
                }
                dst[64 + g] = sc;
            }
        }
    }
    return out;
}

// Exact host model of fused k_rope_pack_q_index.
std::vector<uint8_t> sim_rope_pack_fused(const std::vector<uint16_t> &q,
                                         const std::vector<uint32_t> &positions,
                                         uint32_t rows, int layer,
                                         bool omit_bf16_round_bug = false) {
    std::vector<uint8_t> out(size_t(rows) * 32u * 68u, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t by = 0; by < 4u; ++by) {
            for (uint32_t w = 0; w < 8u; ++w) {
                uint32_t head = by * 8u + w;
                const uint16_t *src = q.data() + (size_t(r) * 32u + head) * 128u;
                uint8_t *dst = out.data() + (size_t(r) * 32u + head) * 68u;
                auto pack_group = [&](int g, const std::array<float, 32> &xs) {
                    std::array<float, 32> ax{};
                    for (unsigned l = 0; l < 32u; ++l) ax[l] = std::fabs(xs[l]);
                    float peak = sim_max_wave32(ax);
                    uint8_t sc = hm::ceil_scale(std::fmax(peak, 6.f * 0x1p-126f) / 6.f);
                    float s = hm::scale(sc);
                    for (unsigned l = 0; l < 32u; l += 2u) {
                        uint8_t c0 = hm::encode4(xs[l] / s);
                        uint8_t c1 = hm::encode4(xs[l + 1u] / s);
                        dst[g * 16 + int(l >> 1)] = uint8_t(c0 | (c1 << 4));
                    }
                    dst[64 + g] = sc;
                };
                std::array<float, 32> g0{}, g1{};
                for (unsigned l = 0; l < 32u; ++l) {
                    g0[l] = hm::expand(src[l]);
                    g1[l] = hm::expand(src[32u + l]);
                }
                pack_group(0, g0);
                pack_group(1, g1);
                std::array<float, 32> s_all{}, c_all{};
                for (unsigned l = 0; l < 32u; ++l) {
                    float phase = float(positions[r]) * host_rope_freq(layer, int(l));
                    s_all[l] = std::sin(phase);
                    c_all[l] = std::cos(phase);
                }
                for (int g = 2; g < 4; ++g) {
                    std::array<float, 32> vals{};
                    for (unsigned l = 0; l < 32u; ++l) vals[l] = hm::expand(src[unsigned(g) * 32u + l]);
                    std::array<float, 32> rot{};
                    for (unsigned l = 0; l < 32u; ++l) {
                        unsigned pair = unsigned((g - 2) * 16) + (l >> 1);
                        float s = s_all[pair], c = c_all[pair];
                        float v = vals[l], other = vals[l ^ 1u];
                        float rv = (l & 1u) ? (v * c + other * s) : (v * c - other * s);
                        rot[l] = omit_bf16_round_bug ? rv : hm::expand(hm::bf16(rv));
                    }
                    pack_group(g, rot);
                }
            }
        }
    }
    return out;
}

void test_host_launcher_validation() {
    alignas(16) uint16_t x_buf[32]{};
    alignas(16) float f_buf[32]{};
    alignas(16) uint32_t u_buf[32]{};
    alignas(16) uint8_t b_buf[128]{};

    // 1. hc_proj_sinkhorn_m1_8blk null & alignment checks.
    CHECK(ops::hc_proj_sinkhorn_m1_8blk(nullptr, f_buf, f_buf, f_buf, f_buf, f_buf, f_buf, u_buf) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::hc_proj_sinkhorn_m1_8blk(x_buf, nullptr, f_buf, f_buf, f_buf, f_buf, f_buf, u_buf) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::hc_proj_sinkhorn_m1_8blk(x_buf, f_buf, nullptr, f_buf, f_buf, f_buf, f_buf, u_buf) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::hc_proj_sinkhorn_m1_8blk(x_buf, f_buf, f_buf, nullptr, f_buf, f_buf, f_buf, u_buf) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::hc_proj_sinkhorn_m1_8blk(x_buf, f_buf, f_buf, f_buf, nullptr, f_buf, f_buf, u_buf) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::hc_proj_sinkhorn_m1_8blk(x_buf, f_buf, f_buf, f_buf, f_buf, nullptr, f_buf, u_buf) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::hc_proj_sinkhorn_m1_8blk(x_buf, f_buf, f_buf, f_buf, f_buf, f_buf, nullptr, u_buf) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::hc_proj_sinkhorn_m1_8blk(x_buf, f_buf, f_buf, f_buf, f_buf, f_buf, f_buf, nullptr) ==
          HM_ENGINE_E_INVALID);
    // 16-byte alignment required on x and fn; 4-byte alignment on float/u32 pointers.
    CHECK(ops::hc_proj_sinkhorn_m1_8blk(x_buf + 1, f_buf, f_buf, f_buf, f_buf, f_buf, f_buf,
                                        u_buf) == HM_ENGINE_E_INVALID);
    CHECK(ops::hc_proj_sinkhorn_m1_8blk(x_buf, f_buf + 1, f_buf, f_buf, f_buf, f_buf, f_buf,
                                        u_buf) == HM_ENGINE_E_INVALID);
    auto *unaligned_f = reinterpret_cast<float *>(b_buf + 2);
    auto *unaligned_u = reinterpret_cast<uint32_t *>(b_buf + 2);
    CHECK(ops::hc_proj_sinkhorn_m1_8blk(x_buf, f_buf, unaligned_f, f_buf, f_buf, f_buf, f_buf,
                                        u_buf) == HM_ENGINE_E_INVALID);
    CHECK(ops::hc_proj_sinkhorn_m1_8blk(x_buf, f_buf, f_buf, f_buf, f_buf, f_buf, f_buf,
                                        unaligned_u) == HM_ENGINE_E_INVALID);

    // 2. gate_route_quant_m1 shape, dtype, null, alignment & zip3 metadata checks.
    TensorRef w{};
    w.ptr = reinterpret_cast<const uint8_t *>(x_buf);
    w.dtype = DType::BF16;
    w.rows = 384u;
    w.cols = 5120u;
    CHECK(ops::gate_route_quant_m1(nullptr, w, f_buf, f_buf, u_buf, f_buf, b_buf, u_buf, false) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::gate_route_quant_m1(x_buf, w, nullptr, f_buf, u_buf, f_buf, b_buf, u_buf, false) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::gate_route_quant_m1(x_buf, w, f_buf, nullptr, u_buf, f_buf, b_buf, u_buf, false) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::gate_route_quant_m1(x_buf, w, f_buf, f_buf, nullptr, f_buf, b_buf, u_buf, false) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::gate_route_quant_m1(x_buf, w, f_buf, f_buf, u_buf, nullptr, b_buf, u_buf, false) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::gate_route_quant_m1(x_buf, w, f_buf, f_buf, u_buf, f_buf, nullptr, u_buf, false) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::gate_route_quant_m1(x_buf, w, f_buf, f_buf, u_buf, f_buf, b_buf, nullptr, false) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::gate_route_quant_m1(x_buf + 1, w, f_buf, f_buf, u_buf, f_buf, b_buf, u_buf, false) ==
          HM_ENGINE_E_INVALID);
    CHECK(ops::gate_route_quant_m1(x_buf, w, f_buf, f_buf, u_buf, f_buf, b_buf + 4, u_buf, false) ==
          HM_ENGINE_E_INVALID);
    {
        TensorRef bad = w;
        bad.dtype = DType::F8;
        CHECK(ops::gate_route_quant_m1(x_buf, bad, f_buf, f_buf, u_buf, f_buf, b_buf, u_buf,
                                       false) == HM_ENGINE_E_INVALID);
        bad = w;
        bad.rows = 5u;
        CHECK(ops::gate_route_quant_m1(x_buf, bad, f_buf, f_buf, u_buf, f_buf, b_buf, u_buf,
                                       false) == HM_ENGINE_E_INVALID);
        bad = w;
        bad.rows = 513u;
        CHECK(ops::gate_route_quant_m1(x_buf, bad, f_buf, f_buf, u_buf, f_buf, b_buf, u_buf,
                                       false) == HM_ENGINE_E_INVALID);
        bad = w;
        bad.cols = 48u;
        CHECK(ops::gate_route_quant_m1(x_buf, bad, f_buf, f_buf, u_buf, f_buf, b_buf, u_buf,
                                       false) == HM_ENGINE_E_INVALID);
        bad = w;
        bad.cols = 65568u;
        CHECK(ops::gate_route_quant_m1(x_buf, bad, f_buf, f_buf, u_buf, f_buf, b_buf, u_buf,
                                       false) == HM_ENGINE_E_INVALID);
        bad = w;
        bad.ptr = reinterpret_cast<const uint8_t *>(x_buf + 1);
        CHECK(ops::gate_route_quant_m1(x_buf, bad, f_buf, f_buf, u_buf, f_buf, b_buf, u_buf,
                                       false) == HM_ENGINE_E_INVALID);
        bad = w;
        bad.is_zip3 = true;
        bad.zip3 = hm_zip3{b_buf, u_buf, u_buf, b_buf, 250u};
        CHECK(ops::gate_route_quant_m1(x_buf, bad, f_buf, f_buf, u_buf, f_buf, b_buf, u_buf,
                                       false) == HM_ENGINE_E_INVALID);
        bad.zip3 = hm_zip3{b_buf, unaligned_u, u_buf, b_buf, 120u};
        CHECK(ops::gate_route_quant_m1(x_buf, bad, f_buf, f_buf, u_buf, f_buf, b_buf, u_buf,
                                       false) == HM_ENGINE_E_INVALID);
        bad.zip3 = hm_zip3{nullptr, u_buf, u_buf, b_buf, 120u};
        CHECK(ops::gate_route_quant_m1(x_buf, bad, f_buf, f_buf, u_buf, f_buf, b_buf, u_buf,
                                       false) == HM_ENGINE_E_INVALID);
    }

    // 3. rope_pack_q_index empty-batch no-op, layer bounds, null & alignment checks.
    CHECK(ops::rope_pack_q_index(nullptr, nullptr, nullptr, 0u, 2) == HM_ENGINE_OK);
    CHECK(ops::rope_pack_q_index(x_buf, u_buf, b_buf, 0u, -1) == HM_ENGINE_E_INVALID);
    CHECK(ops::rope_pack_q_index(x_buf, u_buf, b_buf, 1u, -1) == HM_ENGINE_E_INVALID);
    CHECK(ops::rope_pack_q_index(nullptr, u_buf, b_buf, 1u, 2) == HM_ENGINE_E_INVALID);
    CHECK(ops::rope_pack_q_index(x_buf, nullptr, b_buf, 1u, 2) == HM_ENGINE_E_INVALID);
    CHECK(ops::rope_pack_q_index(x_buf, u_buf, nullptr, 1u, 2) == HM_ENGINE_E_INVALID);
    CHECK(ops::rope_pack_q_index(reinterpret_cast<const uint16_t *>(b_buf + 1), u_buf, b_buf, 1u,
                                 2) == HM_ENGINE_E_INVALID);
    CHECK(ops::rope_pack_q_index(x_buf, unaligned_u, b_buf, 1u, 2) == HM_ENGINE_E_INVALID);
}

void test_hc_proj_sinkhorn_m1_8blk_parity() {
    const std::array<std::array<unsigned, 8>, 3> orders = {{
        {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u},
        {7u, 6u, 5u, 4u, 3u, 2u, 1u, 0u},
        {3u, 0u, 7u, 2u, 5u, 1u, 6u, 4u},
    }};
    uint32_t counter = 0u;

    // 1. Random multi-seed vectors + all arrival orders.
    for (uint32_t seed : {0x13579bdfu, 0x2468ace0u, 0xfeedfaceu}) {
        uint32_t s = seed;
        std::vector<uint16_t> x(kHcDim);
        std::vector<float> fn(size_t(24) * kHcDim);
        for (auto &v : x) v = rand_bf16(s);
        for (auto &v : fn) v = rand_f32(s);
        std::array<float, 3> scale{0.375f, 0.625f, 0.5f};
        std::array<float, 24> base{};
        for (auto &v : base) v = rand_f32(s, 0.125f);

        auto ref = sim_hc_unfused(x, fn, scale, base);
        CHECK(!ref.rejected);
        for (const auto &ord : orders) {
            auto got = sim_hc_8blk(x, fn, scale, base, ord, counter);
            CHECK(counter == 0u);
            CHECK(got.rejected == ref.rejected);
            for (unsigned m = 0; m < 24u; ++m) {
                CHECK(f32_bits(got.mix[m]) == f32_bits(ref.mix[m]));
                CHECK(f32_bits(got.sinkhorn[m]) == f32_bits(ref.sinkhorn[m]));
            }
        }
    }

    // 2. Non-associative cancellation stress + negative control proving virtual-warp tree matters.
    {
        std::vector<uint16_t> x(kHcDim, hm::bf16(1.f));
        std::vector<float> fn(size_t(24) * kHcDim, 0.f);
        // Place large cancelling values + small residuals across virtual warps 0..7 in split 0.
        for (unsigned m = 0; m < 24u; ++m) {
            fn[size_t(m) * kHcDim + 0u * 8u] = 65536.f;       // vw=0, lane=0 -> paired w/ chunk 256
            fn[size_t(m) * kHcDim + 256u * 8u] = -65536.f;    // cancels inside vw=0 thread 0
            fn[size_t(m) * kHcDim + 32u * 8u] = 0.0625f;      // vw=1, lane=0
            fn[size_t(m) * kHcDim + 64u * 8u] = 16777216.f;   // vw=2, lane=0 -> huge
            fn[size_t(m) * kHcDim + 128u * 8u] = -16777216.f; // vw=4, lane=0 -> cancels vw=2 in tree!
            fn[size_t(m) * kHcDim + 96u * 8u] = 0.125f;       // vw=3, lane=0
            fn[size_t(m) * kHcDim + 192u * 8u] = 0.03125f;    // vw=6, lane=0
        }
        std::array<float, 3> scale{0.5f, 0.5f, 0.5f};
        std::array<float, 24> base{};
        auto ref = sim_hc_unfused(x, fn, scale, base);
        auto got = sim_hc_8blk(x, fn, scale, base, orders[2], counter);
        CHECK(counter == 0u);
        for (unsigned m = 0; m < 24u; ++m) {
            CHECK(f32_bits(got.mix[m]) == f32_bits(ref.mix[m]));
            CHECK(f32_bits(got.sinkhorn[m]) == f32_bits(ref.sinkhorn[m]));
        }
        // Negative control: naive 32-lane loop accumulates 65536 + 0.0625 + 16777216... losing low bits!
        auto bad = sim_hc_8blk(x, fn, scale, base, orders[0], counter, /*naive_32lane_bug=*/true);
        CHECK(counter == 0u);
        CHECK(f32_bits(bad.mix[0]) != f32_bits(ref.mix[0]));
    }

    // 3. Edge values: all zero, -0.0, BF16 subnormals, and NaN/Inf rejection parity.
    {
        std::vector<uint16_t> x(kHcDim, 0x8000u); // -0.0
        x[0] = 0x0001u;                           // +min BF16 subnormal
        x[1] = 0x8001u;                           // -min BF16 subnormal
        std::vector<float> fn(size_t(24) * kHcDim, 0.f);
        fn[0] = 1.f;
        fn[1] = -1.f;
        std::array<float, 3> scale{1.f, 1.f, 1.f};
        std::array<float, 24> base{};
        auto ref = sim_hc_unfused(x, fn, scale, base);
        auto got = sim_hc_8blk(x, fn, scale, base, orders[1], counter);
        CHECK(!ref.rejected && !got.rejected && counter == 0u);
        for (unsigned m = 0; m < 24u; ++m) {
            CHECK(f32_bits(got.mix[m]) == f32_bits(ref.mix[m]));
            CHECK(f32_bits(got.sinkhorn[m]) == f32_bits(ref.sinkhorn[m]));
        }
        // NaN in base -> both reject.
        base[11] = std::numeric_limits<float>::quiet_NaN();
        auto ref_bad = sim_hc_unfused(x, fn, scale, base);
        auto got_bad = sim_hc_8blk(x, fn, scale, base, orders[0], counter);
        CHECK(ref_bad.rejected && got_bad.rejected && counter == 0u);
    }

    // 4. Sinkhorn FMA contraction negative control: explicit fmaf matches ops.hip::sinkhorn
    //    at 0 ULP, while non-contracted (mv * scale + base) diverges on cancellation inputs.
    {
        std::vector<uint16_t> x(kHcDim, 0u);
        x[0] = hm::bf16(1.f);
        std::vector<float> fn(size_t(24) * kHcDim, 0.f);
        // Set mix[0] = (1 + 2^-23) / sqrt(1/20480), i.e., pick fn so mv is non-trivial.
        for (unsigned m = 0; m < 24u; ++m) fn[size_t(m) * kHcDim] = 1.f + float(m + 1u) * 0x1p-12f;
        const float mv0 = fn[0] * host_rsqrt(1.f / float(kHcDim) + 1e-20f);
        const float sc0 = 1.f + 0x1p-11f;
        const float b0 = -(mv0 * sc0); // exact cancellation in mul+add, non-zero residual in fmaf
        std::array<float, 3> scale{sc0, sc0, sc0};
        std::array<float, 24> base{};
        for (unsigned m = 0; m < 24u; ++m) {
            const float mvm = fn[size_t(m) * kHcDim] * host_rsqrt(1.f / float(kHcDim) + 1e-20f);
            base[m] = -(mvm * sc0);
        }
        CHECK(f32_bits(std::fmaf(mv0, sc0, b0)) != f32_bits(mv0 * sc0 + b0));
        auto ref = sim_hc_unfused(x, fn, scale, base);
        auto got = sim_hc_8blk(x, fn, scale, base, orders[0], counter, false, true);
        auto bad = sim_hc_8blk(x, fn, scale, base, orders[0], counter, false, false);
        CHECK(counter == 0u && !ref.rejected && !got.rejected);
        for (unsigned m = 0; m < 24u; ++m)
            CHECK(f32_bits(got.sinkhorn[m]) == f32_bits(ref.sinkhorn[m]));
        bool fma_diff_seen = false;
        for (unsigned m = 0; m < 24u; ++m)
            if (f32_bits(bad.sinkhorn[m]) != f32_bits(ref.sinkhorn[m])) fma_diff_seen = true;
        CHECK(fma_diff_seen);
    }
}

void test_gate_route_quant_m1_parity() {
    struct Shape {
        unsigned experts;
        unsigned k;
        bool use_zip3;
        bool rounded;
    };
    const std::array<Shape, 8> shapes = {{
        {384u, 5120u, false, false}, // Production raw BF16 (grid=96, block=128)
        {384u, 5120u, true, false},  // Production HMZ3 compressed (grid=96, block=128)
        {384u, 5120u, true, true},   // Production HMZ3 + BF16-rounded routes
        {6u, 32u, false, false},     // Min experts, partial tail block (grid=2)
        {7u, 64u, true, false},      // Non-multiple-of-4 experts + HMZ3
        {128u, 5120u, true, false},  // MTP shape: k_groups (160) > experts (128)
        {6u, 5120u, false, false},   // Extreme k_groups >> experts (20 quant iters/wave)
        {512u, 2048u, true, true},   // Max experts (512) + channel-shift boundary k=2048
    }};

    uint32_t counter = 0u;
    uint32_t s = 0x55aa33ccu;
    for (const auto &sh : shapes) {
        std::vector<uint16_t> x(sh.k), w(size_t(sh.experts) * sh.k);
        std::vector<float> bias(sh.experts);
        for (auto &v : x) v = rand_bf16(s, 0.125f);
        for (auto &v : w) v = rand_bf16(s, 0.0625f);
        // Inject escape exponents (> 126 or < 120), subnormals, and -0.0 to exercise zip3 escapes.
        if (w.size() >= 32u) {
            w[0] = 0x0001u;
            w[5] = 0x8000u;
            w[17] = hm::bf16(256.f);
            w[29] = hm::bf16(-0.000244140625f);
        }
        x[0] = 0x8000u;
        x[1] = 0x0001u;
        for (auto &v : bias) v = rand_f32(s, 0.0625f);

        std::unique_ptr<HostZip3> zip;
        if (sh.use_zip3) zip = std::make_unique<HostZip3>(w);

        const unsigned grid = (sh.experts + 3u) / 4u;
        std::vector<unsigned> order(grid);
        for (unsigned i = 0; i < grid; ++i) order[i] = i;
        for (unsigned i = grid; i > 1u; --i) std::swap(order[i - 1u], order[lcg(s) % i]);

        auto ref = sim_gate_unfused(x, w, zip.get(), bias, sh.experts, sh.k, sh.rounded);
        auto got = sim_gate_fused(x, w, zip.get(), bias, sh.experts, sh.k, sh.rounded, order,
                                  counter);
        CHECK(counter == 0u);
        CHECK(!ref.rejected && !got.rejected);
        CHECK(got.moe_groups == ref.moe_groups);
        CHECK(got.ids == ref.ids);
        for (unsigned e = 0; e < sh.experts; ++e)
            CHECK(f32_bits(got.logits[e]) == f32_bits(ref.logits[e]));
        for (unsigned i = 0; i < 6u; ++i)
            CHECK(f32_bits(got.routes[i]) == f32_bits(ref.routes[i]));
    }

    // Subnormal peak clamp (< 1e-4f -> scale 2^-22) checked against independent byte oracle.
    {
        const unsigned experts = 6u, k = 64u;
        std::vector<uint16_t> x(k, 0x0001u);
        std::vector<uint16_t> w(size_t(experts) * k, 0u);
        std::vector<float> bias(experts, 0.f);
        std::vector<unsigned> ord{1u, 0u};
        auto ref = sim_gate_unfused(x, w, nullptr, bias, experts, k, false);
        auto got = sim_gate_fused(x, w, nullptr, bias, experts, k, false, ord, counter);
        CHECK(counter == 0u && !ref.rejected && !got.rejected);
        CHECK(got.moe_groups == ref.moe_groups);
        float sc0 = 0.f;
        std::memcpy(&sc0, got.moe_groups.data() + 64u, 4u);
        CHECK(sc0 == std::ldexp(1.f, -22));
    }

    // Tie-breaking, softplus z > 20 / z << 0, moderate [-5, 5] + BF16 0.0289307 FMA check, and NaN.
    {
        const unsigned experts = 16u, k = 64u;
        std::vector<uint16_t> x(k, 0u);
        x[0] = hm::bf16(1.f);
        std::vector<uint16_t> w(size_t(experts) * k, 0u);
        // Rows {2,5,7,9,11,13,15}: z = 25.0 (> 20 softplus branch), tied for smallest-ID selection.
        for (unsigned e : {2u, 5u, 7u, 9u, 11u, 13u, 15u}) w[size_t(e) * k] = hm::bf16(25.f);
        // Rows {0,1,3,4}: z = -40.0 (expf underflow branch).
        for (unsigned e : {0u, 1u, 3u, 4u}) w[size_t(e) * k] = hm::bf16(-40.f);
        // Rows {6,8,10,12,14}: moderate logits in [-5, 5] including BF16 0.0289307 (0x3ced).
        const uint16_t bf_0289 = hm::bf16(0.0289307f);
        const float z_0289 = hm::expand(bf_0289);
        w[size_t(6) * k] = hm::bf16(-4.5f);
        w[size_t(8) * k] = hm::bf16(-0.5f);
        w[size_t(10) * k] = bf_0289;
        w[size_t(12) * k] = hm::bf16(1.75f);
        w[size_t(14) * k] = hm::bf16(4.75f);

        std::vector<float> bias(experts, 0.f);
        for (unsigned e : {2u, 5u, 7u, 9u, 11u, 13u, 15u}) bias[e] = 1.5f;
        std::vector<unsigned> rev{3u, 2u, 1u, 0u};
        auto ref = sim_gate_unfused(x, w, nullptr, bias, experts, k, false);
        auto got = sim_gate_fused(x, w, nullptr, bias, experts, k, false, rev, counter);
        CHECK(counter == 0u && !ref.rejected && !got.rejected);
        CHECK(got.logits[2] == 25.f && got.logits[0] == -40.f);
        CHECK(f32_bits(got.logits[10]) == f32_bits(z_0289));
        CHECK(got.ids == (std::array<uint32_t, 6>{2u, 5u, 7u, 9u, 11u, 13u}));
        CHECK(got.ids == ref.ids && got.moe_groups == ref.moe_groups);
        for (unsigned i = 0; i < 6u; ++i)
            CHECK(f32_bits(got.routes[i]) == f32_bits(ref.routes[i]));

        // Moderate-logit FMA negative control: verify BF16 0.0289307 diverges by 1 ULP in both
        // softplus and sqrtf without FMA, shifting normalized routes on {0x3ced, -0.5, -4.5, -40x3}.
        CHECK(f32_bits(host_softplus_fma(z_0289)) != f32_bits(host_softplus_unfused(z_0289)));
        CHECK(f32_bits(std::sqrt(host_softplus_fma(z_0289))) !=
              f32_bits(std::sqrt(host_softplus_unfused(z_0289))));
        std::vector<float> mod_bias(experts, -10.f);
        for (unsigned e : {10u, 8u, 6u, 0u, 1u, 3u}) mod_bias[e] = 0.f;
        auto mod_ref = sim_gate_unfused(x, w, nullptr, mod_bias, experts, k, false);
        auto mod_got = sim_gate_fused(x, w, nullptr, mod_bias, experts, k, false, rev, counter,
                                      false, true);
        auto mod_bad = sim_gate_fused(x, w, nullptr, mod_bias, experts, k, false, rev, counter,
                                      false, false);
        CHECK(counter == 0u && mod_got.ids == mod_ref.ids);
        for (unsigned i = 0; i < 6u; ++i)
            CHECK(f32_bits(mod_got.routes[i]) == f32_bits(mod_ref.routes[i]));
        bool sp_diff_seen = false;
        for (unsigned i = 0; i < 6u; ++i)
            if (f32_bits(mod_bad.routes[i]) != f32_bits(mod_ref.routes[i])) sp_diff_seen = true;
        CHECK(sp_diff_seen);

        // Batch-size invariance: M>=2 k_moe_route (using softplus_fma) produces bit-identical
        // IDs and weights for every replicated row vs M=1 gate_route_quant_m1 on BF16 0.0289307.
        for (unsigned m_batch : {2u, 4u}) {
            std::vector<std::vector<float>> batch_logits(m_batch, mod_got.logits);
            for (unsigned r = 0; r < m_batch; ++r) {
                std::array<uint32_t, 6> m_ids{};
                std::array<float, 6> m_routes{};
                bool m_rej = false;
                sim_route_row_host(batch_logits[r], mod_bias, experts, false,
                                   m_ids, m_routes, m_rej, true);
                CHECK(!m_rej && m_ids == mod_got.ids);
                for (unsigned i = 0; i < 6u; ++i)
                    CHECK(f32_bits(m_routes[i]) == f32_bits(mod_got.routes[i]));
            }
        }

        // Non-finite bias triggers rejection in both while keeping chosen IDs in [0, experts).
        bias[4] = std::numeric_limits<float>::quiet_NaN();
        auto ref_bad = sim_gate_unfused(x, w, nullptr, bias, experts, k, false);
        auto got_bad = sim_gate_fused(x, w, nullptr, bias, experts, k, false, rev, counter);
        CHECK(ref_bad.rejected && got_bad.rejected && counter == 0u);
        CHECK(got_bad.ids == ref_bad.ids);
        for (unsigned id : got_bad.ids) CHECK(id < experts);
    }

    // Negative control: omitting dense_rows<1>'s channel shift at k=5120 diverges from unfused!
    {
        const unsigned experts = 8u, k = 5120u;
        std::vector<uint16_t> x(k, hm::bf16(1.f));
        std::vector<uint16_t> w(size_t(experts) * k, 0u);
        // At col=1, shift=8:
        //   Unshifted (lane 0): ((0 + 2^22) + (-2^22)) + 0.125 = 0.125
        //   Shifted (lane 24): step=24 -> g=32 (-2^22), step=56 -> g=64 (+0.125 < half-ULP -> lost),
        //                      step=632 -> g=0 (+2^22) => (-2^22 + 0.125) + 2^22 = 0.0.
        w[size_t(1) * k + 0u * 8u] = hm::bf16(4194304.f);   // group 0 (+2^22)
        w[size_t(1) * k + 32u * 8u] = hm::bf16(-4194304.f); // group 32 (-2^22)
        w[size_t(1) * k + 64u * 8u] = hm::bf16(0.125f);     // group 64 (+2^-3)
        std::vector<float> bias(experts, 0.f);
        std::vector<unsigned> ord{0u, 1u};
        auto ref = sim_gate_unfused(x, w, nullptr, bias, experts, k, false);
        auto got = sim_gate_fused(x, w, nullptr, bias, experts, k, false, ord, counter, false);
        auto bad = sim_gate_fused(x, w, nullptr, bias, experts, k, false, ord, counter, true);
        CHECK(counter == 0u);
        CHECK(f32_bits(got.logits[1]) == f32_bits(ref.logits[1]));
        CHECK(f32_bits(bad.logits[1]) != f32_bits(ref.logits[1]));
    }
}

void test_rope_pack_q_index_parity() {
    uint32_t s = 0x9e3779b9u;
    // 1. Random & structured parity across YaRN and non-YaRN layers, multiple row counts and positions.
    const std::array<int, 10> layers = {0, 1, 2, 8, 14, 20, 24, 28, 36, 40};
    const std::array<uint32_t, 5> row_counts = {1u, 2u, 7u, 16u, 65u};
    const std::array<uint32_t, 8> pos_pool = {0u, 1u, 2u, 127u, 128u, 4095u, 65535u, 1048575u};

    for (size_t li = 0; li < layers.size(); ++li) {
        int layer = layers[li];
        uint32_t rows = row_counts[li % row_counts.size()];
        std::vector<uint16_t> q(size_t(rows) * 32u * 128u);
        for (auto &v : q) v = rand_bf16(s, 0.125f);
        std::vector<uint32_t> pos(rows);
        for (uint32_t r = 0; r < rows; ++r) pos[r] = pos_pool[(r + li) % pos_pool.size()];

        auto ref = sim_rope_pack_unfused(q, pos, rows, layer);
        auto got = sim_rope_pack_fused(q, pos, rows, layer);
        CHECK(got == ref);
    }

    // 2. Edge cases: zeros, -0.0, subnormals, saturation, and exact encode4 midpoints.
    {
        const uint32_t rows = 2u;
        std::vector<uint16_t> q(size_t(rows) * 32u * 128u, 0u);
        std::vector<uint32_t> pos = {0u, 1024u};
        // Head 0: all -0.0 -> floor clamp 6 * 2^-126.
        for (unsigned d = 0; d < 128u; ++d) q[d] = 0x8000u;
        // Head 1: subnormals and exact encode4 threshold values at scale = 1.0 (peak = 6.0).
        const std::array<float, 16> thresh = {
            6.f, -6.f, 0.25f, -0.25f, 0.75f, -0.75f, 1.25f, -1.25f,
            1.75f, -1.75f, 2.5f, -2.5f, 3.5f, -3.5f, 5.0f, -5.0f};
        for (unsigned i = 0; i < 16u; ++i) {
            q[128u + i] = hm::bf16(thresh[i]);
            q[128u + 64u + i] = hm::bf16(thresh[i]);
        }
        q[128u + 16u] = 0x0001u;
        q[128u + 17u] = 0x8001u;
        for (int layer : {0, 2, 20, 40}) {
            auto ref = sim_rope_pack_unfused(q, pos, rows, layer);
            auto got = sim_rope_pack_fused(q, pos, rows, layer);
            CHECK(got == ref);
        }
    }

    // 3. Negative control: omitting BF16 rounding after rotation flips an encode4 nibble at a boundary.
    {
        std::vector<uint16_t> q(32u * 128u, 0u);
        std::vector<uint32_t> pos = {1u};
        // Set peak = 6.0 in group 2 (channel 64+2 = 66, pair=1) so s = 1.0.
        // Choose pair=0 (phase = 1.0 rad: cos ~ 0.5403023, sin ~ 0.8414710) and search
        // for a BF16 pair (a, b) where a*c - b*s and expand(bf16(a*c - b*s)) straddle an
        // encode4 threshold (e.g., 0.75 or 1.25 or 0.25).
        float c0 = std::cos(1.f), s0 = std::sin(1.f);
        uint16_t ba = 0, bb = 0;
        bool found = false;
        for (int ia = -64; ia <= 64 && !found; ++ia) {
            for (int ib = -64; ib <= 64 && !found; ++ib) {
                uint16_t ca = hm::bf16(float(ia) * 0.125f);
                uint16_t cb = hm::bf16(float(ib) * 0.125f);
                float fa = hm::expand(ca), fb = hm::expand(cb);
                float exact = fa * c0 - fb * s0;
                float exact_odd = fb * c0 + fa * s0;
                float rounded = hm::expand(hm::bf16(exact));
                if (std::fabs(exact) < 4.5f && std::fabs(exact_odd) < 4.5f &&
                    hm::encode4(exact) != hm::encode4(rounded)) {
                    ba = ca;
                    bb = cb;
                    found = true;
                }
            }
        }
        CHECK(found);
        q[64u] = ba;
        q[65u] = bb;
        q[66u] = hm::bf16(6.f); // Fixes group 2 scale at s = 1.0 (peak in (3.0, 6.0]).
        q[67u] = hm::bf16(0.f);
        auto ref = sim_rope_pack_unfused(q, pos, 1u, 2);
        auto got = sim_rope_pack_fused(q, pos, 1u, 2, false);
        auto bad = sim_rope_pack_fused(q, pos, 1u, 2, true);
        CHECK(got == ref);
        CHECK(bad != ref);
    }
}

bool gpu_tests_enabled() {
    const char *v = std::getenv("HALOMESH_TEST_GPU");
    return v && std::string_view(v) == "1";
}

void test_gpu_live_parity() {
    if (!gpu_tests_enabled()) return;
    uint32_t *d_err = nullptr;
    CHECK(hipMalloc(&d_err, sizeof(uint32_t)) == hipSuccess);
    CHECK(hipMemset(d_err, 0, sizeof(uint32_t)) == hipSuccess);
    ops::set_ctx(nullptr, d_err);
    hm_context ctx{nullptr, d_err};

    // 1. Live GPU parity: hc_proj_sinkhorn_m1_8blk vs hc_proj + hm_mhc_sinkhorn_fp32.
    {
        uint32_t s = 0x11223344u;
        std::vector<uint16_t> hx(kHcDim);
        std::vector<float> hfn(size_t(24) * kHcDim), hscale{0.5f, 0.25f, 0.75f}, hbase(24);
        for (auto &v : hx) v = rand_bf16(s);
        for (auto &v : hfn) v = rand_f32(s);
        for (auto &v : hbase) v = rand_f32(s, 0.125f);

        uint16_t *dx = nullptr;
        float *dfn = nullptr, *ds = nullptr, *db = nullptr;
        float *mix_ref = nullptr, *mix_got = nullptr, *sink_ref = nullptr, *sink_got = nullptr;
        float *partial = nullptr;
        uint32_t *counters = nullptr;
        CHECK(hipMalloc(&dx, hx.size() * 2u) == hipSuccess);
        CHECK(hipMalloc(&dfn, hfn.size() * 4u) == hipSuccess);
        CHECK(hipMalloc(&ds, 12u) == hipSuccess);
        CHECK(hipMalloc(&db, 96u) == hipSuccess);
        CHECK(hipMalloc(&mix_ref, 96u) == hipSuccess);
        CHECK(hipMalloc(&mix_got, 96u) == hipSuccess);
        CHECK(hipMalloc(&sink_ref, 96u) == hipSuccess);
        CHECK(hipMalloc(&sink_got, 96u) == hipSuccess);
        CHECK(hipMalloc(&partial, 24u * 16u * 4u) == hipSuccess);
        CHECK(hipMalloc(&counters, 64u * 4u) == hipSuccess);
        CHECK(hipMemcpy(dx, hx.data(), hx.size() * 2u, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dfn, hfn.data(), hfn.size() * 4u, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(ds, hscale.data(), 12u, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(db, hbase.data(), 96u, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemset(counters, 0, 64u * 4u) == hipSuccess);

        ops::hc_proj(dx, dfn, 24u, 1u, 0u, 24u, mix_ref, partial, counters);
        CHECK(hm_mhc_sinkhorn_fp32(ctx, mix_ref, ds, db, sink_ref, 1u) == HM_OK);
        for (int rep = 0; rep < 2; ++rep) {
            CHECK(ops::hc_proj_sinkhorn_m1_8blk(dx, dfn, ds, db, mix_got, sink_got, partial,
                                               counters) == HM_ENGINE_OK);
            CHECK(hipDeviceSynchronize() == hipSuccess);
            std::array<float, 24> mr{}, mg{}, sr{}, sg{};
            uint32_t c0 = 99u, err = 99u;
            CHECK(hipMemcpy(mr.data(), mix_ref, 96u, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(mg.data(), mix_got, 96u, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(sr.data(), sink_ref, 96u, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(sg.data(), sink_got, 96u, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(&c0, counters, 4u, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(&err, d_err, 4u, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(std::memcmp(mr.data(), mg.data(), 96u) == 0);
            CHECK(std::memcmp(sr.data(), sg.data(), 96u) == 0);
            CHECK(c0 == 0u && err == 0u);
        }
        (void)hipFree(dx); (void)hipFree(dfn); (void)hipFree(ds); (void)hipFree(db);
        (void)hipFree(mix_ref); (void)hipFree(mix_got); (void)hipFree(sink_ref);
        (void)hipFree(sink_got); (void)hipFree(partial); (void)hipFree(counters);
    }

    // 2. Live GPU parity: gate_route_quant_m1 (raw + HMZ3) vs hm_*_gemv + hm_moe_route_topk6_fp32.
    {
        const unsigned experts = 384u, k = 5120u;
        uint32_t s = 0x22334455u;
        std::vector<uint16_t> hx(k), hw(size_t(experts) * k);
        std::vector<float> hbias(experts);
        for (auto &v : hx) v = rand_bf16(s, 0.0625f);
        for (auto &v : hw) v = rand_bf16(s, 0.015625f);
        for (auto &v : hbias) v = rand_f32(s, 0.0625f);
        // Pin rows 0..5 to {0x3ced, -0.5, -4.5, -40, -40, -40} (amplifies any 1-ULP softplus
        // FMA drift directly into normalized routes) and rows 6..7 to moderate values in [-5, 5].
        hx[0] = hm::bf16(1.f);
        const std::array<uint16_t, 8> pin_w = {
            hm::bf16(0.0289307f), hm::bf16(-0.5f), hm::bf16(-4.5f), hm::bf16(-40.f),
            hm::bf16(-40.f),      hm::bf16(-40.f), hm::bf16(1.75f), hm::bf16(4.75f),
        };
        for (unsigned e = 0; e < pin_w.size(); ++e) {
            std::fill_n(hw.data() + size_t(e) * k, k, uint16_t(0u));
            hw[size_t(e) * k] = pin_w[e];
            hbias[e] = (e < 6u) ? 10.f : 0.f;
        }
        // Suppress random rows e >= 8 so top-6 genuinely selects pinned rows 0..5
        // (including BF16 0.0289307) rather than random large-dot-product rows.
        for (unsigned e = unsigned(pin_w.size()); e < experts; ++e) hbias[e] = -100.f;
        HostZip3 zip(hw);

        uint16_t *dx = nullptr, *dw = nullptr;
        uint8_t *dsm = nullptr, *desc = nullptr, *dgroups = nullptr;
        uint32_t *dpl = nullptr, *dpfx = nullptr, *ids_ref = nullptr, *ids_got = nullptr;
        uint32_t *ids_m4 = nullptr, *dcnt = nullptr;
        float *dbias = nullptr, *l_ref = nullptr, *l_got = nullptr, *l_m4 = nullptr;
        float *r_ref = nullptr, *r_got = nullptr, *r_m4 = nullptr;
        CHECK(hipMalloc(&dx, hx.size() * 2u) == hipSuccess);
        CHECK(hipMalloc(&dw, hw.size() * 2u) == hipSuccess);
        CHECK(hipMalloc(&dsm, zip.sm.size()) == hipSuccess);
        CHECK(hipMalloc(&dpl, zip.planes.size() * 4u) == hipSuccess);
        CHECK(hipMalloc(&dpfx, zip.prefix.size() * 4u) == hipSuccess);
        CHECK(hipMalloc(&desc, zip.escape.size()) == hipSuccess);
        CHECK(hipMalloc(&dbias, hbias.size() * 4u) == hipSuccess);
        CHECK(hipMalloc(&l_ref, experts * 4u) == hipSuccess);
        CHECK(hipMalloc(&l_got, experts * 4u) == hipSuccess);
        CHECK(hipMalloc(&l_m4, 4u * experts * 4u) == hipSuccess);
        CHECK(hipMalloc(&ids_ref, 24u) == hipSuccess);
        CHECK(hipMalloc(&ids_got, 24u) == hipSuccess);
        CHECK(hipMalloc(&ids_m4, 4u * 24u) == hipSuccess);
        CHECK(hipMalloc(&r_ref, 24u) == hipSuccess);
        CHECK(hipMalloc(&r_got, 24u) == hipSuccess);
        CHECK(hipMalloc(&r_m4, 4u * 24u) == hipSuccess);
        CHECK(hipMalloc(&dgroups, (k / 32u) * HM_GROUP_BYTES) == hipSuccess);
        CHECK(hipMalloc(&dcnt, 4u) == hipSuccess);
        CHECK(hipMemcpy(dx, hx.data(), hx.size() * 2u, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dw, hw.data(), hw.size() * 2u, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dsm, zip.sm.data(), zip.sm.size(), hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dpl, zip.planes.data(), zip.planes.size() * 4u, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dpfx, zip.prefix.data(), zip.prefix.size() * 4u, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(desc, zip.escape.data(), zip.escape.size(), hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dbias, hbias.data(), hbias.size() * 4u, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemset(dcnt, 0, 4u) == hipSuccess);

        for (bool use_zip : {false, true}) {
            TensorRef gw{};
            gw.dtype = DType::BF16;
            gw.rows = experts;
            gw.cols = k;
            gw.is_zip3 = use_zip;
            gw.ptr = reinterpret_cast<const uint8_t *>(dw);
            gw.zip3 = hm_zip3{dsm, dpl, dpfx, desc, zip.first};
            if (use_zip)
                CHECK(hm_zip3_gemv(ctx, dx, gw.zip3, l_ref, experts, k) == HM_OK);
            else
                CHECK(hm_bf16_gemv(ctx, dx, dw, l_ref, experts, k) == HM_OK);
            CHECK(hm_moe_route_topk6_fp32(ctx, l_ref, dbias, ids_ref, r_ref, nullptr, nullptr,
                                          nullptr, 1u, experts) == HM_OK);
            CHECK(ops::gate_route_quant_m1(dx, gw, dbias, l_got, ids_got, r_got, dgroups, dcnt,
                                           false) == HM_ENGINE_OK);
            CHECK(hipDeviceSynchronize() == hipSuccess);

            std::vector<float> hlr(experts), hlg(experts);
            std::array<uint32_t, 6> ir{}, ig{};
            std::array<float, 6> rr{}, rg{};
            std::vector<uint8_t> hgrp((k / 32u) * HM_GROUP_BYTES);
            uint32_t c0 = 99u, err = 99u;
            CHECK(hipMemcpy(hlr.data(), l_ref, experts * 4u, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(hlg.data(), l_got, experts * 4u, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(ir.data(), ids_ref, 24u, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(ig.data(), ids_got, 24u, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(rr.data(), r_ref, 24u, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(rg.data(), r_got, 24u, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(hgrp.data(), dgroups, hgrp.size(), hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(&c0, dcnt, 4u, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(&err, d_err, 4u, hipMemcpyDeviceToHost) == hipSuccess);

            CHECK(std::memcmp(hlr.data(), hlg.data(), experts * 4u) == 0);
            CHECK(ir == ig);
            for (uint32_t id : ig) CHECK(id < 6u);
            CHECK(std::memcmp(rr.data(), rg.data(), 24u) == 0);
            CHECK(c0 == 0u && err == 0u);
            // Live M=1 vs M=4 router parity (k_moe_route vs gate_route_quant_m1) on BF16 0.0289307.
            std::vector<float> hl_m4(4u * experts);
            for (unsigned r = 0; r < 4u; ++r)
                std::copy_n(hlr.data(), experts, hl_m4.data() + size_t(r) * experts);
            CHECK(hipMemcpy(l_m4, hl_m4.data(), hl_m4.size() * 4u, hipMemcpyHostToDevice) == hipSuccess);
            ops::moe_route(l_m4, dbias, nullptr, nullptr, 4u, experts, 6u, ids_m4, r_m4, false);
            CHECK(hipDeviceSynchronize() == hipSuccess);
            std::vector<uint32_t> im4(4u * 6u);
            std::vector<float> rm4(4u * 6u);
            CHECK(hipMemcpy(im4.data(), ids_m4, im4.size() * 4u, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(rm4.data(), r_m4, rm4.size() * 4u, hipMemcpyDeviceToHost) == hipSuccess);
            for (unsigned r = 0; r < 4u; ++r) {
                CHECK(std::memcmp(im4.data() + size_t(r) * 6u, ig.data(), 24u) == 0);
                CHECK(std::memcmp(rm4.data() + size_t(r) * 6u, rg.data(), 24u) == 0);
            }
            std::vector<uint8_t> expected_grp((k / 32u) * HM_GROUP_BYTES);
            bool rej = false;
            for (unsigned g = 0; g < k / 32u; ++g)
                independent_quant_group_oracle(hx.data() + size_t(g) * 32u,
                                               expected_grp.data() + size_t(g) * HM_GROUP_BYTES,
                                               rej);
            CHECK(!rej && hgrp == expected_grp);
        }
        (void)hipFree(dx); (void)hipFree(dw); (void)hipFree(dsm); (void)hipFree(dpl);
        (void)hipFree(dpfx); (void)hipFree(desc); (void)hipFree(dbias); (void)hipFree(l_ref);
        (void)hipFree(l_got); (void)hipFree(l_m4); (void)hipFree(ids_ref); (void)hipFree(ids_got);
        (void)hipFree(ids_m4); (void)hipFree(r_ref); (void)hipFree(r_got); (void)hipFree(r_m4);
        (void)hipFree(dgroups); (void)hipFree(dcnt);
    }

    // 3. Live GPU parity: rope_pack_q_index vs rope_apply_heads + pack_q_index.
    {
        const uint32_t rows = 7u;
        uint32_t s = 0x33445566u;
        std::vector<uint16_t> hq(size_t(rows) * 32u * 128u);
        for (auto &v : hq) v = rand_bf16(s, 0.125f);
        std::vector<uint32_t> hpos{0u, 1u, 127u, 128u, 4095u, 65535u, 1048575u};

        uint16_t *dq_in = nullptr, *dq_rot = nullptr;
        uint32_t *dpos = nullptr;
        uint8_t *out_ref = nullptr, *out_got = nullptr;
        const size_t q_bytes = hq.size() * 2u;
        const size_t out_bytes = size_t(rows) * 32u * 68u;
        CHECK(hipMalloc(&dq_in, q_bytes) == hipSuccess);
        CHECK(hipMalloc(&dq_rot, q_bytes) == hipSuccess);
        CHECK(hipMalloc(&dpos, rows * 4u) == hipSuccess);
        CHECK(hipMalloc(&out_ref, out_bytes) == hipSuccess);
        CHECK(hipMalloc(&out_got, out_bytes) == hipSuccess);
        CHECK(hipMemcpy(dq_in, hq.data(), q_bytes, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dpos, hpos.data(), rows * 4u, hipMemcpyHostToDevice) == hipSuccess);

        for (int layer : {0, 2, 20, 36, 40}) {
            CHECK(hipMemcpy(dq_rot, dq_in, q_bytes, hipMemcpyDeviceToDevice) == hipSuccess);
            ops::rope_apply_heads(dq_rot, dpos, rows, 32u, 128u, 64u, layer);
            ops::pack_q_index(dq_rot, out_ref, rows);
            CHECK(ops::rope_pack_q_index(dq_in, dpos, out_got, rows, layer) == HM_ENGINE_OK);
            CHECK(hipDeviceSynchronize() == hipSuccess);
            std::vector<uint8_t> hr(out_bytes), hg(out_bytes);
            CHECK(hipMemcpy(hr.data(), out_ref, out_bytes, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(hg.data(), out_got, out_bytes, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hr == hg);
        }
        (void)hipFree(dq_in); (void)hipFree(dq_rot); (void)hipFree(dpos);
        (void)hipFree(out_ref); (void)hipFree(out_got);
    }
    (void)hipFree(d_err);
}

} // namespace

int main() {
    test_host_launcher_validation();
    test_hc_proj_sinkhorn_m1_8blk_parity();
    test_gate_route_quant_m1_parity();
    test_rope_pack_q_index_parity();
    test_gpu_live_parity();
    if (g_failures) {
        std::fprintf(stderr, "test_m1_fusions: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    if (gpu_tests_enabled()) {
        std::printf("test_m1_fusions: CPU reference-model, host-launcher, and live GPU 0-ULP "
                    "parity checks passed\n");
    } else {
        std::printf("test_m1_fusions: CPU reference-model and host-launcher checks passed "
                    "(GPU live parity SKIPPED: HALOMESH_TEST_GPU!=1)\n");
    }
    return 0;
}
