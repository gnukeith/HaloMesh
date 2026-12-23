#include "../../hip/common.hpp"
#include "runtime_internal.hpp"

namespace hmrt {
namespace ops {
namespace {

__device__ __forceinline__ uint32_t bits(float x) {
    return __builtin_bit_cast(uint32_t, x);
}
__device__ __forceinline__ float real(uint32_t u) {
    return __builtin_bit_cast(float, u);
}
__device__ __forceinline__ float expand(uint16_t b) {
    return real(uint32_t(b) << 16);
}
__device__ __forceinline__ uint16_t bf16(float f) {
    uint32_t u = bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float e8m0(uint8_t s) {
    if (s == 255) return real(0x7fc00000u);
    return real(s ? uint32_t(s) << 23 : 0x00400000u);
}
__device__ __forceinline__ uint8_t ceil_scale(float x) {
    return uint8_t((bits(x) + 0x7fffffu) >> 23);
}
__device__ __forceinline__ float fp8(unsigned u) {
    unsigned m = u & 127u;
    unsigned mag = m < 8u ? bits(float(m) * 0x1p-9f) : (m + 960u) << 20;
    if (m == 127u) mag = 0x7fc00000u;
    return real(mag | ((u & 128u) << 24));
}
__device__ __forceinline__ float fp4(unsigned u) {
    unsigned m = u & 7u;
    unsigned mag = m < 2u ? m * 0x3f000000u : (252u + m) << 22;
    return real(mag | ((u & 8u) << 28));
}
__device__ __forceinline__ uint8_t encode4(float x) {
    float a = fabsf(x);
    return uint8_t(((bits(x) >> 28) & 8u) | ((a > .25f) + (a >= .75f) + (a > 1.25f) +
                                            (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f)));
}
__device__ __forceinline__ float softplus_dev(float z) {
    if (z > 20.f) return z;
    float e = expf(z), t = 1.f + e;
    return log2f(t) * 0x1.62e43p-1f + (e - (t - 1.f)) / t;
}
__device__ __constant__ float kRopeFreq[2][32] = {
    {1.000000000e+00f, 7.498942018e-01f, 5.623413324e-01f, 4.216965139e-01f, 3.162277639e-01f,
     2.371373624e-01f, 1.778279394e-01f, 1.333521456e-01f, 1.000000015e-01f, 7.498941571e-02f,
     5.623412877e-02f, 4.216964915e-02f, 3.162277862e-02f, 2.371373586e-02f, 1.778279431e-02f,
     1.333521493e-02f, 9.999999776e-03f, 7.498942316e-03f, 5.623413250e-03f, 4.216964822e-03f,
     3.162277862e-03f, 2.371373819e-03f, 1.778279431e-03f, 1.333521446e-03f, 1.000000047e-03f,
     7.498941850e-04f, 5.623413017e-04f, 4.216964880e-04f, 3.162277862e-04f, 2.371373848e-04f,
     1.778279402e-04f, 1.333521504e-04f},
    {1.000000000e+00f, 6.876560450e-01f, 4.728707969e-01f, 3.251724541e-01f, 2.236067951e-01f,
     1.537645608e-01f, 1.057371199e-01f, 7.271077484e-02f, 5.000000075e-02f, 3.438280150e-02f,
     2.364354022e-02f, 1.625862345e-02f, 1.118034031e-02f, 7.688228041e-03f, 5.286856554e-03f,
     3.635538509e-03f, 2.499999944e-03f, 1.719140098e-03f, 1.182176988e-03f, 8.129311609e-04f,
     5.590170040e-04f, 3.844113962e-04f, 2.643428161e-04f, 1.817769371e-04f, 1.250000059e-04f,
     8.595699910e-05f, 5.910885375e-05f, 4.064655514e-05f, 2.795085129e-05f, 1.922056981e-05f,
     1.321714080e-05f, 9.088847037e-06f}};
__device__ __forceinline__ float frequency(int layer, int pair) {
    bool yarn = layer >= 2 && layer < 40;
    float f = kRopeFreq[yarn ? 1 : 0][pair];
    if (!yarn) return f;
    float ramp = fminf(1.f, fmaxf(0.f, (float(pair) - 15.f) / 10.f));
    return f * (1.f - ramp) + (f / 16.f) * ramp;
}
__device__ __forceinline__ float block_sum(float v, float *sh) {
    for (int o = 16; o; o >>= 1) v += __shfl_down(v, o, 32);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (!lane) sh[warp] = v;
    __syncthreads();
    float t = (threadIdx.x < 8) ? sh[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) t += __shfl_down(t, o, 32);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    float out = sh[0];
    __syncthreads();
    return out;
}
__device__ __forceinline__ uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void k_embed(const uint16_t *w, hm_zip3 packed, uint32_t cols, uint32_t vocab_rows,
                        const uint32_t *tokens, uint16_t *out, uint32_t col_off,
                        uint32_t out_cols, uint32_t token) {
    uint32_t r = blockIdx.x;
    uint32_t tok = tokens ? tokens[r] : token;
    uint16_t *dst = out + size_t(r) * out_cols + col_off;
    if (tok >= vocab_rows) return; // Caller clears the partial row first.
    if (!packed.sign_mantissa) {
        const uint16_t *src = w + size_t(tok) * cols;
        for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) dst[c] = src[c];
        return;
    }
    for (unsigned c = threadIdx.x; c < cols; c += blockDim.x) {
        size_t i = size_t(tok)*cols + c, block = i / 32;
        unsigned lane = i % 32, bit = 1u << lane;
        const auto *plane = packed.planes + 3*block;
        unsigned code = ((plane[0] >> lane) & 1) | (((plane[1] >> lane) & 1) << 1) |
                        (((plane[2] >> lane) & 1) << 2);
        unsigned exponent = packed.first + code;
        if (code == 7) {
            unsigned mask = plane[0] & plane[1] & plane[2];
            exponent = packed.exponents[packed.prefix[block] + __popc(mask & (bit - 1))];
        }
        unsigned sm = packed.sign_mantissa[i];
        dst[c] = uint16_t(((sm & 0x80) << 8) | (exponent << 7) | (sm & 0x7f));
    }
}
__global__ void k_cast_f2b(const float *x, uint16_t *y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16(x[i]);
}
__global__ void k_cast_b2f(const uint16_t *x, float *y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = expand(x[i]);
}
using Bf8 = uint16_t __attribute__((ext_vector_type(8)));
using Fl4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float hc_dot(float dot, Bf8 b, Fl4 lo, Fl4 hi) {
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) dot = fmaf(expand(b[i]), lo[i], dot);
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) dot = fmaf(expand(b[i+4]), hi[i], dot);
    return dot;
}

__device__ __forceinline__ float hc_square(float ss, Bf8 b) {
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) ss = fmaf(expand(b[i]), expand(b[i]), ss);
    return ss;
}

// Keep the single-token contiguous splits. For M>1 each block owns one of the
// original eight waves, so its FMA chain and the final tree both stay unchanged.
template<unsigned R>
__global__ void k_hc_proj_split(const Bf8 *x, const Fl4 *fn, unsigned col_off, unsigned out_cols,
                                float *out, float *partial, uint32_t *counters) {
    constexpr unsigned chunks = kHcDim/8;
    unsigned m = blockIdx.x, split = blockIdx.y, t = threadIdx.x;
    unsigned start = R == 1 ? split*(chunks/8) : split*32;
    unsigned end = R == 1 ? start + chunks/8 : chunks;
    float ss[R]{}, dot[R]{};
    for (unsigned i = start+t; i < end; i += 256) {
        auto *w = fn + 2*(m*chunks+i);
        Fl4 lo = w[0], hi = w[1];
#pragma unroll
        for (unsigned j = 0; j < R; ++j) {
            Bf8 v = x[j*chunks+i];
            ss[j] = hc_square(ss[j], v);
            dot[j] = hc_dot(dot[j], v, lo, hi);
        }
    }
    __shared__ float sh[8];
    partial += m*R*16;
#pragma unroll
    for (unsigned j = 0; j < R; ++j) {
        float s = R == 1 ? block_sum(ss[j], sh) : hm::sum_wave(ss[j]);
        float d = R == 1 ? block_sum(dot[j], sh) : hm::sum_wave(dot[j]);
        if (!t) {
            partial[j*16+split] = s;
            partial[j*16+8+split] = d;
        }
    }
    if (t) return;
    __threadfence();
    if (__hip_atomic_fetch_add(counters+m, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) != 7)
        return;
    counters[m] = 0;
    auto total = [&](unsigned offset) {
        float v[8];
#pragma unroll
        for (unsigned i = 0; i < 8; ++i)
            v[i] = real(__hip_atomic_load(reinterpret_cast<unsigned *>(partial)+offset+i,
                                          __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
        if constexpr (R == 1) {
            float sum = 0;
            for (float a : v) sum += a;
            return sum;
        }
        return ((v[0]+v[4])+(v[2]+v[6])) + ((v[1]+v[5])+(v[3]+v[7]));
    };
    for (unsigned j = 0; j < R; ++j)
        out[j*out_cols+col_off+m] = total(j*16+8)*rsqrtf(total(j*16)/kHcDim + 1e-20f);
}

// One workgroup owns a single 32-lane slice of the original 256-lane
// reduction. Its waves share a weight panel across four input rows each.
template<unsigned Waves>
__global__ void k_hc_proj_rows(const Bf8 *x, const Fl4 *fn, unsigned cols, unsigned rows,
                               float *partial) {
    constexpr unsigned chunks = kHcDim/8, R = 4;
    __shared__ Fl4 panel[Waves][64];
    unsigned wave = threadIdx.x/32, lane = threadIdx.x%32;
    unsigned first = (blockIdx.x*Waves+wave)*R, col = blockIdx.y*Waves;
    unsigned split = blockIdx.z;
    float ss[R]{}, dot[Waves][R]{};
    for (unsigned i = split*32+lane; i < chunks; i += 256) {
        if (i >= 256) hm::sync_lds();
        if (col+wave < cols) {
            auto *w = fn + 2*((col+wave)*chunks+i);
            panel[wave][2*lane] = w[0];
            panel[wave][2*lane+1] = w[1];
        }
        Bf8 a[R];
#pragma unroll
        for (unsigned j = 0; j < R; ++j) {
            a[j] = first+j < rows ? x[(first+j)*chunks+i] : Bf8{};
            if (!col) ss[j] = hc_square(ss[j],a[j]);
        }
        hm::sync_lds();
#pragma unroll
        for (unsigned c = 0; c < Waves; ++c) {
            if (col+c >= cols) continue;
            Fl4 lo = panel[c][2*lane], hi = panel[c][2*lane+1];
#pragma unroll
            for (unsigned j = 0; j < R; ++j)
                dot[c][j] = hc_dot(dot[c][j],a[j],lo,hi);
        }
    }
#pragma unroll
    for (unsigned j = 0; j < R; ++j) {
        if (first+j >= rows) break;
        auto store = [&](unsigned m, float value) {
            float sum = hm::sum_wave(value);
            if (!lane) partial[((first+j)*25+m)*8+split] = sum;
        };
        if (!col) store(24,ss[j]);
#pragma unroll
        for (unsigned c = 0; c < Waves; ++c)
            if (col+c < cols) store(col+c,dot[c][j]);
    }
}

// Two groups of 256 threads share each four-row input tile for prefill (n_rows > 64).
// Keeps fn resident in MALL while reading x once per four rows.
__global__ void k_hc_proj_prefill(const Bf8 *x, const Fl4 *fn, unsigned local_rows, unsigned rows,
                                  unsigned col_off, unsigned out_cols, float *out) {
    constexpr unsigned R = 4, C = 12, chunks = kHcDim/8;
    static_assert(chunks % 256 == 0);
    __shared__ Bf8 tile[R][256];
    __shared__ float sums[R][2*C+1][8];
    unsigned first = blockIdx.x*R, half = threadIdx.x/256, t = threadIdx.x%256;
    float ss[R]{}, dot[C][R]{};
    for (unsigned i = t; i < chunks; i += 256) {
        if (i >= 256) hm::sync_lds();
#pragma unroll
        for (unsigned j = 0; j < R/2; ++j) {
            unsigned r = 2*half+j;
            tile[r][t] = first+r < rows ? x[(first+r)*chunks+i] : Bf8{};
        }
        hm::sync_lds();
        Bf8 a[R];
#pragma unroll
        for (unsigned j = 0; j < R; ++j) {
            a[j] = tile[j][t];
            if (!half) ss[j] = hc_square(ss[j], a[j]);
        }
#pragma unroll
        for (unsigned c = 0; c < C; ++c) {
            unsigned m = half*C+c;
            if (m >= local_rows) continue;
            auto *w = fn + 2*(m*chunks+i);
            Fl4 lo = w[0], hi = w[1];
#pragma unroll
            for (unsigned j = 0; j < R; ++j)
                dot[c][j] = hc_dot(dot[c][j], a[j], lo, hi);
        }
    }
    unsigned lane = t%32;
#pragma unroll
    for (unsigned j = 0; j < R; ++j) {
        if (!half) {
            float v = hm::sum_wave(ss[j]);
            if (!lane) sums[j][2*C][t/32] = v;
        }
#pragma unroll
        for (unsigned c = 0; c < C; ++c) {
            float v = hm::sum_wave(dot[c][j]);
            if (!lane) sums[j][half*C+c][t/32] = v;
        }
    }
    hm::sync_lds();
    unsigned j = threadIdx.x/128;
    if (first+j >= rows) return;
    float ss_total = hm::sum_wave(lane < 8 ? sums[j][2*C][lane] : 0.f);
    float scale = rsqrtf(ss_total/kHcDim + 1e-20f);
    for (unsigned m = threadIdx.x/32%4; m < local_rows; m += 4) {
        float d = hm::sum_wave(lane < 8 ? sums[j][m][lane] : 0.f);
        if (!lane) out[(first+j)*out_cols+col_off+m] = d*scale;
    }
}

__global__ void k_hc_proj_finish(const float *partial, unsigned cols, unsigned offset,
                                 unsigned stride, float *out) {
    unsigned r = blockIdx.x, t = threadIdx.x;
    auto total = [&](unsigned m) {
        auto *v = partial+(r*25+m)*8;
        return ((v[0]+v[4])+(v[2]+v[6])) + ((v[1]+v[5])+(v[3]+v[7]));
    };
    if (t < cols) out[r*stride+offset+t] = total(t)*rsqrtf(total(24)/kHcDim + 1e-20f);
}

__global__ void k_hc_pre_rmsnorm(const Bf8 *x, const float *pre, unsigned stride,
                                 const Bf8 *weight, Bf8 *y, unsigned *err) {
    // Match hm_rmsnorm_bf16's aligned 8-wide, 256-thread traversal and wave tree.
    constexpr unsigned width = kHidden/8;
    __shared__ float sums[8];
    unsigned r = blockIdx.x, t = threadIdx.x;
    x += r*4*width;
    pre += r*stride;
    Bf8 mixed[3];
    float ss = 0;
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        unsigned i = t+j*256;
        if (i >= width) continue;
        Bf8 a = x[i], b = x[width+i], c = x[2*width+i], d = x[3*width+i];
#pragma unroll
        for (unsigned k = 0; k < 8; ++k)
            mixed[j][k] = hc_pre_value(pre, a[k], b[k], c[k], d[k]);
        ss = hc_square(ss, mixed[j]);
    }
    ss = hm::sum_wave(ss);
    if (t%32 == 0) sums[t/32] = ss;
    hm::sync_lds();
    float total = hm::sum_wave(t%32 < 8 ? sums[t%32] : 0.f);
    float inv = rsqrtf(total/kHidden + 1e-20f);
    bool bad = !isfinite(total);
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        unsigned i = t+j*256;
        if (i >= width) continue;
        Bf8 v = mixed[j], w = weight[i];
#pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
            v[k] = hc_norm_value(v[k], inv, w[k]);
            bad |= (v[k] & 0x7f80) == 0x7f80;
        }
        y[r*width+i] = v;
    }
    if (bad) hm::reject(err);
}
__global__ void k_hc_post(const Bf8 *x, const Bf8 *resid, const float *out24, Bf8 *y) {
    constexpr unsigned width = kHidden/8;
    unsigned r = blockIdx.x;
    const float *p = out24 + r*24 + 4, *c = p+4;
    for (unsigned d = threadIdx.x; d < width; d += blockDim.x) {
        unsigned off = r*4*width+d;
        Bf8 xv = x[r*width+d], a = resid[off], b = resid[off+width],
            u = resid[off+2*width], v = resid[off+3*width];
#pragma unroll
        for (unsigned h = 0; h < 4; ++h) {
            Bf8 result;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                float sum = c[h]*expand(a[i]) + c[4+h]*expand(b[i]) +
                            c[8+h]*expand(u[i]) + c[12+h]*expand(v[i]);
                result[i] = bf16(p[h]*expand(xv[i]) + sum);
            }
            y[off+h*width] = result;
        }
    }
}
__global__ void k_rope_heads(uint16_t *x, const uint32_t *positions, uint32_t heads,
                             uint32_t head_dim, uint32_t last_dims, int layer) {
    uint32_t r = blockIdx.x, h = blockIdx.y*8+threadIdx.x/32, i = threadIdx.x%32;
    if (h >= heads) return;
    uint32_t pairs = last_dims / 2;
    if (i >= pairs) return;
    float phase = float(positions[r]) * frequency(layer, int(i));
    float s, c;
    sincosf(phase, &s, &c);
    uint16_t *p = x + (size_t(r) * heads + h) * head_dim + (head_dim - last_dims) + 2 * i;
    float a = expand(p[0]), b = expand(p[1]);
    p[0] = bf16(a * c - b * s);
    p[1] = bf16(b * c + a * s);
}
__global__ void k_rope(uint16_t *x, const uint32_t *positions, uint32_t width, uint32_t last_dims,
                       int layer, int inverse) {
    uint32_t r = blockIdx.x;
    uint32_t i = threadIdx.x;
    uint32_t pairs = last_dims / 2;
    if (i >= pairs) return;
    float phase = float(positions[r]) * frequency(layer, int(i));
    float s, c;
    sincosf(phase, &s, &c);
    if (inverse) s = -s;
    uint16_t *p = x + size_t(r) * width + (width - last_dims) + 2 * i;
    float a = expand(p[0]), b = expand(p[1]);
    p[0] = bf16(a * c - b * s);
    p[1] = bf16(b * c + a * s);
}
__global__ void k_hc_mean(const uint16_t *h, uint16_t *out, uint32_t out_off, uint32_t out_stride) {
    uint32_t r = blockIdx.x;
    const uint16_t *hr = h + size_t(r) * kHcDim;
    uint16_t *o = out + size_t(r) * out_stride + out_off;
    for (uint32_t d = threadIdx.x; d < kHidden; d += blockDim.x) {
        float v = expand(hr[d]) + expand(hr[kHidden + d]) + expand(hr[2 * kHidden + d]) +
                  expand(hr[3 * kHidden + d]);
        o[d] = bf16(v * 0.25f);
    }
}
__global__ void k_swiglu(const uint16_t *gate, const uint16_t *up, const float *route,
                         uint32_t inter, uint16_t *out) {
    uint32_t r = blockIdx.x;
    for (uint32_t j = threadIdx.x; j < inter; j += blockDim.x) {
        float g = fminf(expand(gate[size_t(r) * inter + j]), 10.f);
        float u = fmaxf(-10.f, fminf(10.f, expand(up[size_t(r) * inter + j])));
        float v = (g / (1.f + expf(-g))) * u;
        if (route) v *= route[r];
        out[size_t(r) * inter + j] = bf16(v);
    }
}
__global__ void k_mul_cast(const float *x, float scale, uint16_t *y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16(x[i] * scale);
}
__global__ void k_scale_round(const uint16_t *x, float scale, float *y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = expand(bf16(expand(x[i]) * scale));
}
__global__ void k_bias_cast(const float *x, const uint16_t *bias, uint16_t *y, uint32_t cols) {
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x)
        y[size_t(r) * cols + c] = bf16(x[size_t(r) * cols + c] + expand(bias[c]));
}
__global__ void k_copy_cols_b(const uint16_t *src, uint32_t rows, uint32_t cols, uint32_t col_off,
                              uint32_t total_cols, uint16_t *dst) {
    (void)rows;
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x)
        dst[size_t(r) * total_cols + col_off + c] = src[size_t(r) * cols + c];
}
__global__ void k_copy_cols_f(const float *src, uint32_t rows, uint32_t cols, uint32_t col_off,
                              uint32_t total_cols, float *dst) {
    (void)rows;
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x)
        dst[size_t(r) * total_cols + col_off + c] = src[size_t(r) * cols + c];
}
__global__ void k_dequant_engram(const uint8_t *payload, uint16_t *out) {
    uint32_t r = blockIdx.x;
    for (int col = 0; col < 8; ++col) {
        const uint8_t *p = payload + (size_t(r) * 8 + col) * HM_ENGRAM_ROW_SLOT_BYTES;
        uint16_t *dst = out + size_t(r) * 2048 + col * 256;
        for (uint32_t d = threadIdx.x; d < 256; d += blockDim.x)
            dst[d] = bf16(fp8(p[d]) * e8m0(p[256 + d / 32]));
    }
}
__global__ void k_engram_gate(const uint16_t *x, const uint16_t *kv, const uint16_t *qw,
                              const uint16_t *kw, const uint8_t *mask, uint16_t *out) {
    __shared__ float sh[8];
    uint32_t r = blockIdx.x / 4, h = blockIdx.x % 4;
    const uint16_t *xr = x + size_t(r) * kHcDim + size_t(h) * kHidden;
    const uint16_t *key = kv + size_t(r) * 25600 + size_t(h) * kHidden;
    const uint16_t *val = kv + size_t(r) * 25600 + size_t(4) * kHidden;
    const uint16_t *qp = qw + size_t(h) * kHidden;
    const uint16_t *kp = kw + size_t(h) * kHidden;
    float sh2 = 0, sk2 = 0, dot = 0;
    for (uint32_t d = threadIdx.x; d < kHidden; d += blockDim.x) {
        float xv = expand(xr[d]), kvv = expand(key[d]);
        float w = expand(qp[d]) * expand(kp[d]);
        sh2 += xv * xv;
        sk2 += kvv * kvv;
        dot += xv * w * kvv;
    }
    sh2 = block_sum(sh2, sh);
    sk2 = block_sum(sk2, sh);
    dot = block_sum(dot, sh);
    float rstd = rsqrtf(sh2 / float(kHidden) + 1e-20f) * rsqrtf(sk2 / float(kHidden) + 1e-20f);
    dot *= rstd * rsqrtf(float(kHidden));
    float g = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot)));
    if (!mask[r]) g = 0.f;
    uint16_t *o = out + size_t(r) * kHcDim + size_t(h) * kHidden;
    for (uint32_t d = threadIdx.x; d < kHidden; d += blockDim.x)
        o[d] = bf16(expand(xr[d]) + g * expand(val[d]));
}
__global__ void k_compress_step(const float *kv, const float *gate, uint32_t rows,
                                uint32_t start_pos, float *state_kv, float *state_gate,
                                float *kv_pairs, float *gate_pairs, const DecodeState *decode,
                                unsigned compressor) {
    uint32_t d = threadIdx.x;
    if (decode) {
        start_pos = decode->p0;
        state_kv = decode->state + compressor*4*kKVDim;
        state_gate = state_kv + 2*kKVDim;
        if (rows == 1 && !(start_pos & 1)) {
            kv_pairs[d] = kv_pairs[kKVDim+d] = 0.f;
            gate_pairs[d] = gate_pairs[kKVDim+d] = 0.f;
        }
    }
    // Only block zero reads an incoming half pair. It also commits the
    // final state so no other block can overwrite that half before it is read.
    unsigned g = blockIdx.x, end = pair_end(start_pos,g);
    if (end < rows) {
        unsigned to = 2*g*kKVDim+d, from = end*kKVDim+d;
        kv_pairs[to] = end ? kv[from-kKVDim] : state_kv[d];
        gate_pairs[to] = end ? gate[from-kKVDim] : state_gate[d];
        kv_pairs[to+kKVDim] = kv[from];
        gate_pairs[to+kKVDim] = gate[from];
    }
    if (g == 0) {
        for (unsigned r = rows > 1 ? rows-2 : 0; r < rows; ++r) {
            unsigned slot = ((start_pos+r)&1u)*kKVDim+d;
            state_kv[slot] = kv[r*kKVDim+d];
            state_gate[slot] = gate[r*kKVDim+d];
        }
    }
}
__global__ void k_pack_q_index(const uint16_t *q, uint8_t *out) {
    uint32_t r = blockIdx.x, head = blockIdx.y*8+threadIdx.x/32, lane = threadIdx.x%32;
    const uint16_t *src = q + (size_t(r) * 32 + head) * 128;
    uint8_t *dst = out + (size_t(r) * 32 + head) * 68;
    for (int g = 0; g < 4; ++g) {
        float x = expand(src[g * 32 + lane]);
        float peak = fabsf(x);
        for (int o = 16; o; o >>= 1) peak = fmaxf(peak, __shfl_xor(peak, o, 32));
        uint8_t sc = ceil_scale(fmaxf(peak, 6.f * 0x1p-126f) / 6.f);
        float s = e8m0(sc);
        uint8_t code = encode4(x / s);
        uint8_t other = uint8_t(__shfl_xor(unsigned(code), 1, 32));
        if (!(lane & 1u)) dst[g * 16 + lane / 2] = uint8_t(code | (other << 4));
        if (lane == 0) dst[64 + g] = sc;
    }
    (void)lane;
}
__global__ void k_table_fill(uint32_t *dst, const uint32_t *src, uint32_t stride, unsigned used) {
    uint32_t r = blockIdx.x;
    uint32_t *d = dst + size_t(r) * stride;
    for (uint32_t c = threadIdx.x; c < used; c += blockDim.x) d[c] = src[c];
}
__global__ void k_fill_index_lengths(const uint32_t *pos, uint32_t cr, uint32_t rows,
                                     uint32_t *lengths) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) lengths[i] = cr ? (pos[i] + 1u) / cr : 0u;
}
__global__ void k_fill_identity_topk(const uint32_t *pos, uint32_t cr, uint32_t *topk_pos,
                                     uint32_t *cand_ids) {
    uint32_t r = blockIdx.x;
    uint32_t len = cr ? (pos[r] + 1u) / cr : 0u;
    if (len > uint32_t(kIndexTopK)) len = uint32_t(kIndexTopK);
    uint32_t *dst = topk_pos + size_t(r) * kIndexTopK;
    for (uint32_t c = threadIdx.x; c < uint32_t(kIndexTopK); c += blockDim.x)
        dst[c] = c < len ? c : UINT32_MAX;
    if (cand_ids) {
        uint32_t blocks = (len + 7u) / 8u;
        uint32_t *cd = cand_ids + size_t(r) * kCandidateBlocks;
        for (uint32_t c = threadIdx.x; c < uint32_t(kCandidateBlocks); c += blockDim.x)
            cd[c] = c < blocks ? c : UINT32_MAX;
    }
}
__device__ void group_bounds(unsigned p0, unsigned cr, unsigned j, unsigned *last, unsigned *start) {
    if (cr == 1u) {
        last[j] = p0 + j;
        start[j] = p0 + j;
    } else {
        uint32_t p = ((p0 & 1u) ? p0 : p0 + 1u) + 2u * j;
        last[j] = p;
        start[j] = p - 1u;
    }
}
__global__ void k_fill_group_bounds(uint32_t p0, uint32_t cr, uint32_t gcount, uint32_t *last,
                                    uint32_t *start) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < gcount) group_bounds(p0,cr,j,last,start);
}

__global__ void k_decode_groups(const DecodeState *d, unsigned cr, unsigned count, unsigned scratch,
                                unsigned *last, unsigned *start, unsigned *tables) {
    unsigned t = threadIdx.x;
    bool empty = cr == 2 && d->rows == 1 && !(d->p0 & 1);
    if (t < count) group_bounds(empty ? 0 : d->p0,cr,t,last,start);
    if (t < count*kDecodePages) tables[t] = empty ? scratch : d->table[t%kDecodePages];
}

__global__ void k_shared_kv_indices(int32_t *out, const uint32_t *positions, uint32_t width,
                                    uint32_t w_start, uint32_t win_span, uint32_t cr,
                                    const uint32_t *picks, const int32_t *unpacked) {
    unsigned r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < width)
        out[size_t(r)*width+c] = shared_kv_index(positions[r], c, w_start, win_span, cr,
                                               picks ? picks + r*kIndexTopK : nullptr, unpacked);
}
__global__ void k_signal_seq(uint64_t *flag, uint64_t seq) {
    __threadfence_system();
    __hip_atomic_store(flag,seq,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void k_store_u32(uint32_t *dst, uint32_t value) { *dst = value; }
__global__ void k_gather_rows(const uint16_t *src, uint32_t cols, const uint32_t *rows,
                              uint16_t *dst) {
    uint32_t r = blockIdx.x;
    const uint16_t *s = src + size_t(rows[r]) * cols;
    uint16_t *d = dst + size_t(r) * cols;
    if (((uintptr_t(s) | uintptr_t(d)) & 15u) == 0u) {
        const Bf8 *sv = reinterpret_cast<const Bf8 *>(s);
        Bf8 *dv = reinterpret_cast<Bf8 *>(d);
        for (uint32_t j = threadIdx.x; j < cols / 8; j += blockDim.x) dv[j] = sv[j];
    } else {
        for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) d[c] = s[c];
    }
}
__global__ void k_scatter_add_rows_f32(const uint16_t *src, uint32_t cols, const uint32_t *rows,
                                       float *dst) {
    uint32_t r = blockIdx.x;
    const uint16_t *s = src + size_t(r) * cols;
    float *d = dst + size_t(rows ? rows[r] : r) * cols;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) d[c] += expand(s[c]);
}
__global__ void k_window_temp(uint8_t *temp, const uint8_t *ring, const uint8_t *cur,
                              uint32_t w_start, uint32_t p0, uint32_t *anchor, uint8_t *save) {
    uint32_t t = blockIdx.x, pos = w_start + t;
    const uint32_t *src;
    if (pos < p0) src = reinterpret_cast<const uint32_t *>(ring + size_t(pos % kWindow) * kWindowBytes);
    else src = reinterpret_cast<const uint32_t *>(cur + size_t(pos - p0) * kWindowBytes);
    uint32_t *dst = reinterpret_cast<uint32_t *>(temp + size_t(t) * kWindowBytes);
    if (threadIdx.x < kWindowBytes / 4) dst[threadIdx.x] = src[threadIdx.x];
    if (anchor && pos == p0) anchor[threadIdx.x] = src[threadIdx.x];
    if (save && pos >= p0) {
        auto *saved = reinterpret_cast<uint32_t *>(save + size_t(pos-p0)*kWindowBytes);
        auto *old = reinterpret_cast<const uint32_t *>(ring + size_t(pos%kWindow)*kWindowBytes);
        saved[threadIdx.x] = pos < kWindow ? 0 : old[threadIdx.x];
    }
}
__global__ void k_window_update(uint8_t *ring, const uint8_t *cur, uint32_t p0) {
    uint32_t r = blockIdx.x, pos = p0 + r;
    const uint32_t *src = reinterpret_cast<const uint32_t *>(cur + size_t(r) * kWindowBytes);
    uint32_t *dst = reinterpret_cast<uint32_t *>(ring + size_t(pos % kWindow) * kWindowBytes);
    if (threadIdx.x < kWindowBytes / 4) dst[threadIdx.x] = src[threadIdx.x];
}
__global__ void k_window_snap(uint8_t *snap, uint8_t *ring, uint32_t p0, int save) {
    uint32_t r = blockIdx.x, cnt = gridDim.x;
    uint32_t slot = (p0 + r) % kWindow;
    uint32_t *sn = reinterpret_cast<uint32_t *>(snap + size_t(r) * kWindowBytes);
    uint32_t *rg = reinterpret_cast<uint32_t *>(ring + size_t(slot) * kWindowBytes);
    if (threadIdx.x < kWindowBytes / 4) {
        if (save) sn[threadIdx.x] = rg[threadIdx.x];
        else rg[threadIdx.x] = sn[threadIdx.x];
    }
    (void)cnt;
}
/* Restores only the ring slots written by speculative rows past valid_rows,
 * across all 40 layers in one launch. ring/snap layout: [kLayers][kWindow][528]. */
__global__ void k_window_restore_span(uint8_t *ring, const uint8_t *snap, uint32_t p0,
                                      uint32_t row_start, uint32_t rows, uint32_t packed_start) {
    uint32_t layer = blockIdx.y, j = blockIdx.x;
    if (j >= rows) return;
    uint32_t slot = (p0 + row_start + j) % uint32_t(kWindow);
    const uint32_t *s = reinterpret_cast<const uint32_t *>(
        snap + (size_t(layer)*kWindow +
                (packed_start == UINT32_MAX ? slot : packed_start+row_start+j))*kWindowBytes);
    uint32_t *d = reinterpret_cast<uint32_t *>(
        ring + (size_t(layer) * kWindow + slot) * kWindowBytes);
    if (threadIdx.x < kWindowBytes / 4) d[threadIdx.x] = s[threadIdx.x];
}
__global__ void k_spec_comp_save(float *save_kv, float *save_gate, const float *kv,
                                 const float *gate, uint32_t row0, uint32_t rows) {
    uint32_t r = blockIdx.x, d = threadIdx.x;
    if (r >= rows || d >= uint32_t(kKVDim)) return;
    save_kv[(size_t(row0) + r) * kKVDim + d] = kv[size_t(r) * kKVDim + d];
    save_gate[(size_t(row0) + r) * kKVDim + d] = gate[size_t(r) * kKVDim + d];
}
__global__ void k_unpack_fp8(const uint8_t *src, uint16_t *dst, uint32_t rows) {
    (void)rows;
    uint32_t r = blockIdx.x;
    const uint8_t *s = src + size_t(r) * 528;
    uint16_t *d = dst + size_t(r) * 512;
    for (uint32_t i = threadIdx.x; i < 512; i += blockDim.x)
        d[i] = bf16(fp8(s[i]) * e8m0(s[512 + i / 32]));
}
/* 256-thread blocks: lane t unpacks outputs 2t and 2t+1, sharing the scale
 * byte (one UE8M0 scale per 32 FP8 values, one E4M3 scale per 16 FP4). */
__device__ __forceinline__ void unpack_window_row(const uint8_t *s, uint16_t *d, uint32_t t) {
    uint16_t two;
    __builtin_memcpy(&two, s + 2u * t, sizeof(two));
    float sc = e8m0(s[512u + t / 16u]);
    d[2u * t] = bf16(fp8(two & 0xffu) * sc);
    d[2u * t + 1u] = bf16(fp8(two >> 8) * sc);
}
__device__ __forceinline__ void unpack_latent_row(const uint8_t *lat, uint16_t *d, uint32_t t) {
    uint8_t byte = lat[t];
    float sc = fp8(lat[256u + t / 8u]);
    d[2u * t] = bf16(fp4(byte & 15u) * sc);
    d[2u * t + 1u] = bf16(fp4(byte >> 4) * sc);
}
__device__ __forceinline__ void zero_kv_row(uint16_t *kv, int32_t *idx) {
    uint32_t t = threadIdx.x;
    kv[2u * t] = 0;
    kv[2u * t + 1u] = 0;
    if (t == 0) *idx = -1;
}
__device__ __forceinline__ void gather_latent(const uint8_t *pages, const uint32_t *table,
        unsigned page_count, unsigned source, unsigned pos, uint16_t *d, int32_t *idx, unsigned row) {
    uint32_t ratio = source == HM_SOURCE_20 ? 1u : 2u;
    uint32_t rows_per_page = kWindow / ratio;
    uint32_t group = uint32_t(pos);
    uint32_t logical = group / rows_per_page;
    uint32_t page = logical < kPageTableStride ? table[logical] : UINT32_MAX;
    if (page >= page_count) {
        zero_kv_row(d, idx);
        return;
    }
    size_t base = size_t(page) * HM_KV_PAGE_BYTES;
    uint32_t rp = 64 * source + group % rows_per_page;
    const uint8_t *lat = pages + base + size_t(rp) * HM_LATENT_BYTES;
    unpack_latent_row(lat, d, threadIdx.x);
    if (threadIdx.x == 0) *idx = int32_t(row);
}

template<bool Keys>
__device__ __forceinline__ const AttentionBatch::Entry &find_run(const AttentionBatch &batch,
                                                                 unsigned id) {
    unsigned lo = 0, hi = batch.size;
    while (lo+1 < hi) {
        unsigned mid = (lo+hi)/2;
        const auto &run = batch.entries[mid];
        if ((Keys ? run.offset : run.row) <= id) lo = mid;
        else hi = mid;
    }
    return batch.entries[lo];
}

// Unpack the union before any ring slot can be overwritten. Keep indices
// local until the query pass so a missing page stays masked at every offset.
__global__ void k_multi_kv(AttentionBatch batch, const uint8_t *ring, const uint8_t *packed,
        const uint8_t *pages, const unsigned *tables, unsigned page_count, unsigned source,
        unsigned layer, uint16_t *kv, int32_t *idx) {
    unsigned key = blockIdx.x, t = threadIdx.x;
    const auto &a = find_run<true>(batch,key);
    unsigned local = key-a.offset;
    auto *d = kv+key*kHeadDim;
    if (local >= a.span) {
        gather_latent(pages,tables+a.slot*kPageTableStride,page_count,source,local-a.span,
                      d,idx+key,local);
        return;
    }
    unsigned pos = a.start+local;
    auto *src = pos < a.pos
        ? ring+((a.slot*kLayers+layer)*kWindow+pos%kWindow)*kWindowBytes
        : packed+(a.row+pos-a.pos)*kWindowBytes;
    unpack_window_row(src,d,t);
    if (!t) idx[key] = local;
    if (a.prefix && pos < a.prefix_end && pos+kWindow >= a.prefix_end && t < kWindowBytes/4) {
        auto *dst = a.prefix+(layer*kWindow+pos%kWindow)*kWindowBytes;
        reinterpret_cast<unsigned *>(dst)[t] = reinterpret_cast<const unsigned *>(src)[t];
    }
}

__global__ void k_multi_window(AttentionBatch batch, uint8_t *ring, const uint8_t *packed,
        uint8_t *snap, unsigned layer, unsigned cr, const unsigned *topk,
        const int32_t *idx, int32_t *out) {
    unsigned r = blockIdx.x, t = threadIdx.x;
    const auto &a = find_run<false>(batch,r);
    unsigned pos = a.pos+r-a.row;
    if (t < kWindowBytes/4 && pos+kWindow >= a.pos+a.count) {
        auto *dst = reinterpret_cast<unsigned *>(ring+
            ((a.slot*kLayers+layer)*kWindow+pos%kWindow)*kWindowBytes);
        if (a.save) {
            auto *save = reinterpret_cast<unsigned *>(snap+(layer*kWindow+r)*kWindowBytes);
            save[t] = pos < kWindow ? 0 : dst[t];
        }
        dst[t] = reinterpret_cast<const unsigned *>(packed+r*kWindowBytes)[t];
    }
    const auto *picks = a.groups > kIndexTopK ? topk+r*kIndexTopK : nullptr;
    for (unsigned c = t; c < batch.width; c += blockDim.x) {
        int local = shared_kv_index(pos,c,a.start,a.span,cr,picks,idx+a.offset);
        out[r*batch.width+c] = local < 0 ? -1 : int(a.offset)+local;
    }
}

template<bool Decode = false>
__global__ void k_attn_kv_build(const uint8_t *win, uint32_t win_count, const uint8_t *pages,
                                const uint32_t *table, uint32_t page_count, uint32_t source,
                                const int32_t *topk, uint32_t topk_n, uint16_t *kv, int32_t *idx,
                                const DecodeState *desc, unsigned layer, unsigned cr) {
    uint32_t row = blockIdx.x;
    if constexpr (Decode) {
        win_count = desc->span;
        topk_n = desc->groups(cr);
        if (row >= win_count+topk_n) return;
        table = desc->table;
    }
    uint16_t *d = kv + size_t(row) * 512;
    if (row < win_count) {
        const uint8_t *s;
        if constexpr (Decode) {
            unsigned pos = desc->start+row;
            s = pos < desc->p0 ? desc->ring + (layer*kWindow+pos%kWindow)*kWindowBytes
                               : win + (pos-desc->p0)*kWindowBytes;
        } else s = win + size_t(row)*kWindowBytes;
        unpack_window_row(s, d, threadIdx.x);
        if (threadIdx.x == 0) idx[row] = int32_t(row);
        return;
    }
    uint32_t j = row - win_count;
    if (j >= topk_n) {
        zero_kv_row(d, idx + row);
        return;
    }
    int32_t pos = topk ? topk[j] : int32_t(j);
    if (pos < 0) {
        zero_kv_row(d, idx + row);
        return;
    }
    gather_latent(pages,table,page_count,source,pos,d,idx+row,row);
}
/* Consecutive queries share one unpacked window span, followed by private top-k rows. */
// Every old window read has completed before this launch overwrites the ring.
__global__ void k_decode_update(const DecodeState *d, unsigned layer, unsigned cr, unsigned width,
                                const uint8_t *packed, const int32_t *index, int32_t *out,
                                int stage, int32_t *saved) {
    unsigned r = blockIdx.x, t = threadIdx.x, pos = d->p0+r;
    if (t < kWindowBytes/4) {
        auto *dst = d->ring+(layer*kWindow+pos%kWindow)*kWindowBytes;
        reinterpret_cast<uint32_t *>(dst)[t] = reinterpret_cast<const uint32_t *>(packed+r*kWindowBytes)[t];
    }
    for (unsigned i = t; i < width; i += blockDim.x)
        out[r*width+i] = shared_kv_index(pos,i,d->start,d->span,cr,nullptr,index);
    if (stage >= 0) {
        auto *picks = d->rows == 1 ? d->picks+stage*kIndexTopK
                                  : saved+(stage*kSpecCompMaxRows+r)*kIndexTopK;
        for (unsigned i = t; i < kIndexTopK; i += blockDim.x) picks[i] = i <= pos ? int(i) : -1;
    }
}

__global__ void k_attn_kv_build_batch(const uint8_t *win, LongKvBatch batch,
                                      const uint8_t *pages, const uint32_t *table,
                                      uint32_t page_count, uint32_t source,
                                      const int32_t *topk, uint16_t *kv, int32_t *idx) {
    uint32_t bi = blockIdx.y, t = blockIdx.x;
    auto row = batch.row(bi);
    int32_t *indices = idx + bi * batch.stride;
    if (t >= batch.max_picks) {
        uint32_t slot = (t - batch.max_picks) * batch.rows + bi;
        if (slot >= batch.span) return;
        unpack_window_row(win + slot * kWindowBytes, kv + slot * kHeadDim, threadIdx.x);
        if (t == batch.max_picks) {
            uint32_t col = threadIdx.x;
            if (col < row.windows) indices[col] = int32_t(row.window + col);
            else if (col + batch.max_picks < batch.stride) indices[col + batch.max_picks] = -1;
        }
        return;
    }
    uint32_t slot = row.selected + t;
    uint16_t *d = kv + slot * kHeadDim;
    int32_t *out_idx = indices + row.windows + t;
    if (t >= row.picks) {
        zero_kv_row(d, out_idx);
        return;
    }
    int32_t group = topk[size_t(bi) * kIndexTopK + t];
    if (group < 0) {
        zero_kv_row(d, out_idx);
        return;
    }
    uint32_t ratio = source == HM_SOURCE_20 ? 1u : 2u;
    uint32_t rows_per_page = kWindow / ratio;
    uint32_t logical = uint32_t(group) / rows_per_page;
    uint32_t page = logical < uint32_t(kPageTableStride) ? table[logical] : UINT32_MAX;
    if (page >= page_count) {
        zero_kv_row(d, out_idx);
        return;
    }
    size_t base = size_t(page) * HM_KV_PAGE_BYTES;
    uint32_t rp = 64 * source + uint32_t(group) % rows_per_page;
    const uint8_t *lat = pages + base + size_t(rp) * HM_LATENT_BYTES;
    unpack_latent_row(lat, d, threadIdx.x);
    if (threadIdx.x == 0) *out_idx = int32_t(slot);
}
__global__ void k_moe_route(const float *logits, const float *bias, const float *bias_vl,
                            const uint8_t *mask, uint32_t rows, uint32_t experts, uint32_t topk,
                            uint32_t *ids, float *weights, bool round_bf16) {
    /* 1 wave32 per row, 4 waves/block: holds up to 512 experts in registers (16/lane). */
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t r = blockIdx.x * 4u + warp;
    if (r >= rows) return;
    __shared__ float raw[4][512];
    const float *bptr = (mask && mask[r] && bias_vl) ? bias_vl : bias;
    float score[16];
#pragma unroll
    for (uint32_t i = 0; i < 16; ++i) {
        uint32_t e = lane + i * 32u;
        score[i] = -INFINITY;
        if (e < experts) {
            float v = sqrtf(softplus_dev(logits[size_t(r) * experts + e]));
            raw[warp][e] = v;
            score[i] = v + bptr[e];
        }
    }
    __builtin_amdgcn_wave_barrier();
    float total = 0.f;
    float mine = 0.f;
    for (uint32_t slot = 0; slot < topk; ++slot) {
        float best = -INFINITY;
        uint32_t best_id = UINT32_MAX;
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) {
            if (score[i] > best) {
                best = score[i];
                best_id = lane + i * 32u;
            }
        }
        float high = best;
#pragma unroll
        for (int o = 16; o; o >>= 1) high = fmaxf(high, __shfl_xor(high, o, 32));
        uint32_t chosen = (best == high) ? best_id : UINT32_MAX;
#pragma unroll
        for (int o = 16; o; o >>= 1) chosen = min(chosen, __shfl_xor(chosen, o, 32));
        float val = chosen < experts ? raw[warp][chosen] : 0.f;
        total += val;
        if (lane == slot) {
            ids[size_t(r) * topk + slot] = chosen;
            mine = val;
        }
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i)
            if (lane + i * 32u == chosen) score[i] = -INFINITY;
    }
    if (lane < topk) {
        float w = (topk > 1) ? (mine / (total + 1e-20f)) : mine;
        float route = w * 1.5f;
        weights[size_t(r) * topk + lane] = round_bf16 ? expand(bf16(route)) : route;
    }
}
__global__ void k_logits_argmax(const float *logits, uint32_t n_local, uint32_t col_off,
                                uint32_t *tokens, float *vals, const uint32_t *ids,
                                const uint32_t *error) {
    __shared__ float sv[8];
    __shared__ uint32_t st[8];
    uint32_t r = blockIdx.x;
    float bv = -INFINITY;
    uint32_t bt = UINT32_MAX;
    for (uint32_t c = threadIdx.x; c < n_local; c += blockDim.x) {
        float v = logits[size_t(r) * n_local + c];
        uint32_t t = col_off + (ids ? ids[c] : c);
        if (v > bv || (v == bv && t < bt)) {
            bv = v;
            bt = t;
        }
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o; o >>= 1) {
        float ov = __shfl_xor(bv, o, 32);
        uint32_t ot = __shfl_xor(bt, o, 32);
        if (ov > bv || (ov == bv && ot < bt)) {
            bv = ov;
            bt = ot;
        }
    }
    if (lane == 0) {
        sv[warp] = bv;
        st[warp] = bt;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        bv = threadIdx.x < 8 ? sv[threadIdx.x] : -INFINITY;
        bt = threadIdx.x < 8 ? st[threadIdx.x] : UINT32_MAX;
        for (int o = 16; o; o >>= 1) {
            float ov = __shfl_xor(bv, o, 32);
            uint32_t ot = __shfl_xor(bt, o, 32);
            if (ov > bv || (ov == bv && ot < bt)) {
                bv = ov;
                bt = ot;
            }
        }
        if (threadIdx.x == 0) {
            tokens[r] = !r && *error ? kPickError : bt;
            vals[r] = bv;
        }
    }
}
__global__ void k_logits_gumbel(const float *logits, uint32_t n_local, uint32_t col_off,
                                float inv_temp, uint64_t seed, uint64_t step, uint32_t rank,
                                uint32_t *tokens, float *scores, const uint32_t *error) {
    __shared__ float sv[8];
    __shared__ uint32_t st[8];
    uint32_t r = blockIdx.x;
    float bs = -INFINITY;
    uint32_t bt = UINT32_MAX;
    for (uint32_t c = threadIdx.x; c < n_local; c += blockDim.x) {
        uint32_t t = col_off + c;
        uint64_t h = splitmix(seed ^ (step * 0x9e3779b97f4a7c15ULL) ^
                              (uint64_t(rank) << 48) ^ (uint64_t(r) << 32) ^ uint64_t(t));
        float u = float((h >> 40) & 0xffffffu) * 0x1p-24f + 0x1p-24f;
        if (u >= 1.f) u = 0x1.fffffep-1f;
        float g = -logf(-logf(u));
        float s = logits[size_t(r) * n_local + c] * inv_temp + g;
        if (s > bs || (s == bs && t < bt)) {
            bs = s;
            bt = t;
        }
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o; o >>= 1) {
        float os = __shfl_xor(bs, o, 32);
        uint32_t ot = __shfl_xor(bt, o, 32);
        if (os > bs || (os == bs && ot < bt)) {
            bs = os;
            bt = ot;
        }
    }
    if (lane == 0) {
        sv[warp] = bs;
        st[warp] = bt;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        bs = threadIdx.x < 8 ? sv[threadIdx.x] : -INFINITY;
        bt = threadIdx.x < 8 ? st[threadIdx.x] : UINT32_MAX;
        for (int o = 16; o; o >>= 1) {
            float os = __shfl_xor(bs, o, 32);
            uint32_t ot = __shfl_xor(bt, o, 32);
            if (os > bs || (os == bs && ot < bt)) {
                bs = os;
                bt = ot;
            }
        }
        if (threadIdx.x == 0) {
            tokens[r] = !r && *error ? kPickError : bt;
            scores[r] = bs;
        }
    }
}
__global__ void k_draft_metadata(DraftBatch batch, unsigned *tokens, unsigned *positions) {
    auto s = batch.slots[blockIdx.x];
    unsigned i = threadIdx.x;
    if (i >= s.count) return;
    tokens[s.base+i] = i ? kNoiseToken : s.anchor;
    positions[s.base+i] = s.pos+i;
}

__global__ void k_draft_context(DraftBatch batch, const uint16_t *rings, unsigned stage,
                                const uint16_t *values, uint16_t *keys, int32_t *indices) {
    auto s = batch.slots[blockIdx.y];
    unsigned c = blockIdx.x, t = threadIdx.x, key = s.key(c);
    unsigned row = blockIdx.y*batch.width+c;
    if (t < s.count) indices[(s.base+t)*batch.width+c] = key == UINT32_MAX ? -1 : int(row);
    if (key == UINT32_MAX) return;
    auto *src = key < kWindow
        ? rings+((s.slot*kMtpStages+stage)*kWindow+key)*kKVDim
        : values+(s.base+key-kWindow)*kKVDim;
    for (unsigned d = t; d < kKVDim; d += blockDim.x) keys[row*kKVDim+d] = src[d];
}

__global__ void k_head_add(const float *a, const float *b, uint32_t n_local,
                           const uint32_t *indices, float *out) {
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < n_local; c += blockDim.x)
        out[size_t(r)*n_local+c] = a[size_t(indices[r])*n_local+c] + b[size_t(r)*n_local+c];
}
__global__ void k_slice_cols(const uint16_t *src, uint32_t src_cols, uint32_t col_off,
                             uint32_t cols, uint16_t *dst) {
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x)
        dst[size_t(r) * cols + c] = src[size_t(r) * src_cols + col_off + c];
}
__global__ void k_ring_scatter(uint16_t *ring, const uint16_t *values, const uint32_t *pos) {
    uint32_t r = blockIdx.x;
    uint32_t slot = pos[r] & 127u;
    uint16_t *dst = ring + size_t(slot) * kKVDim;
    const uint16_t *src = values + size_t(r) * kKVDim;
    for (uint32_t d = threadIdx.x; d < kKVDim; d += blockDim.x) dst[d] = src[d];
}
__global__ void k_add_f32(float *dst, const float *src, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}
__global__ void k_image_merge(uint16_t *emb, const uint8_t *kinds, const uint32_t *erows,
                              const uint16_t *start, const uint16_t *end, const uint16_t *nl,
                              const uint16_t *embeds) {
    uint32_t r = blockIdx.x, kind = kinds[r];
    if (kind == 0) return;
    const uint16_t *src = nullptr;
    if (kind == 1) src = start;
    else if (kind == 4) src = end;
    else if (kind == 3) src = nl;
    else if (kind == 2) src = embeds + size_t(erows[r]) * kHidden;
    if (!src) return;
    uint16_t *dst = emb + size_t(r) * kHidden;
    for (uint32_t d = threadIdx.x; d < kHidden; d += blockDim.x) dst[d] = src[d];
}
__device__ __constant__ float kVisionInv[16] = {
    1.f, 0.562341325f, 0.316227766f, 0.177827941f, 0.1f, 0.0562341325f, 0.0316227766f,
    0.0177827941f, 0.01f, 0.00562341325f, 0.00316227766f, 0.00177827941f, 0.001f,
    0.000562341325f, 0.000316227766f, 0.000177827941f};
__global__ void k_vision_rope(uint16_t *x, uint32_t n_h, uint32_t n_w, uint32_t heads,
                              uint32_t head_dim) {
    uint32_t tok = blockIdx.x, t = threadIdx.x;
    uint32_t pair = t % 32, h = t / 32;
    if (h >= heads) return;
    uint32_t ih = tok / n_w, iw = tok % n_w;
    float pos = float(pair < 16 ? ih : iw);
    float phase = pos * kVisionInv[pair % 16];
    float s, c;
    sincosf(phase, &s, &c);
    for (int part = 0; part < 2; ++part) {
        uint16_t *p = x + size_t(tok) * 3 * heads * head_dim +
                      size_t(part) * heads * head_dim + size_t(h) * head_dim;
        float a = expand(p[pair]), b = expand(p[pair + 32]);
        p[pair] = bf16(a * c - b * s);
        p[pair + 32] = bf16(b * c + a * s);
    }
    (void)n_h;
}
__global__ void k_vision_attn(const uint16_t *qkv, uint16_t *out, uint32_t n_tokens,
                              uint32_t heads, uint32_t head_dim) {
    /* 16 heads x 16 lanes; each lane owns 4 of the 64 head dims; 4 queries per
       block to reuse each key/value pair in registers. */
    uint32_t h = threadIdx.x / 16, lane = threadIdx.x % 16;
    if (h >= heads) return;
    uint32_t q0 = blockIdx.x * 4;
    float q[4][4], acc[4][4], m[4], l[4];
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        uint32_t qt = q0 + qi;
        if (qt < n_tokens) {
            const uint16_t *qp = qkv + size_t(qt) * 3 * heads * head_dim + h * head_dim +
                                 lane * 4;
            for (int d = 0; d < 4; ++d) q[qi][d] = expand(qp[d]);
        } else {
            for (int d = 0; d < 4; ++d) q[qi][d] = 0.f;
        }
        m[qi] = -INFINITY;
        l[qi] = 0.f;
        for (int d = 0; d < 4; ++d) acc[qi][d] = 0.f;
    }
    const float scale = 0.125f;
    for (uint32_t k = 0; k < n_tokens; ++k) {
        const uint16_t *kp = qkv + size_t(k) * 3 * heads * head_dim + heads * head_dim +
                             h * head_dim + lane * 4;
        const uint16_t *vp = kp + heads * head_dim;
        float kv[4], vv[4];
        for (int d = 0; d < 4; ++d) {
            kv[d] = expand(kp[d]);
            vv[d] = expand(vp[d]);
        }
#pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            if (q0 + qi >= n_tokens) continue;
            float dot = 0.f;
            for (int d = 0; d < 4; ++d) dot += q[qi][d] * kv[d];
            for (int o = 8; o; o >>= 1) dot += __shfl_xor(dot, o, 16);
            float sc = dot * scale;
            float nm = fmaxf(m[qi], sc);
            float alpha = expf(m[qi] - nm);
            float p = expf(sc - nm);
            l[qi] = l[qi] * alpha + p;
            for (int d = 0; d < 4; ++d) acc[qi][d] = acc[qi][d] * alpha + p * vv[d];
            m[qi] = nm;
        }
    }
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        uint32_t qt = q0 + qi;
        if (qt >= n_tokens) continue;
        uint16_t *op = out + size_t(qt) * heads * head_dim + h * head_dim + lane * 4;
        float inv = l[qi] > 0.f ? 1.f / l[qi] : 0.f;
        for (int d = 0; d < 4; ++d) op[d] = bf16(acc[qi][d] * inv);
    }
}
__global__ void k_vision_silu(const uint16_t *w1, uint16_t *y, uint32_t inter) {
    uint32_t r = blockIdx.x;
    for (uint32_t j = threadIdx.x; j < inter; j += blockDim.x) {
        float g = expand(w1[size_t(r) * 2 * inter + j]);
        float u = expand(w1[size_t(r) * 2 * inter + inter + j]);
        float s = expand(bf16(g / (1.f + expf(-g))));
        y[size_t(r) * inter + j] = bf16(s * u);
    }
}
__global__ void k_vision_gelu(const float *x, uint16_t *y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = expand(bf16(x[i]));
        y[i] = bf16(0.5f * v * (1.f + erff(v * 0.7071067811865476f)));
    }
}
__global__ void k_vision_grid(const uint16_t *x, uint16_t *out, uint32_t n_h, uint32_t n_w,
                              uint32_t dim, uint32_t ratio) {
    uint32_t nllm_w = (n_w + ratio - 1) / ratio;
    uint32_t l = blockIdx.x;
    uint32_t oh = l / nllm_w, ow = l % nllm_w;
    uint32_t col_stride = dim * ratio * ratio;
    uint16_t *dst = out + size_t(l) * col_stride;
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        for (uint32_t dy = 0; dy < ratio; ++dy)
            for (uint32_t dx = 0; dx < ratio; ++dx) {
                uint32_t ih = oh * ratio + dy, iw = ow * ratio + dx;
                uint16_t v = 0;
                if (ih < n_h && iw < n_w) v = x[size_t(ih * n_w + iw) * dim + c];
                dst[c * ratio * ratio + dy * ratio + dx] = v;
            }
    }
}
__global__ void k_rms_f32(const float *x, const uint16_t *w, uint16_t *y, uint32_t width,
                          float eps) {
    __shared__ float sh[8];
    uint32_t r = blockIdx.x;
    const float *xr = x + size_t(r) * width;
    uint16_t *yr = y + size_t(r) * width;
    float ss = 0.f;
    for (uint32_t d = threadIdx.x; d < width; d += blockDim.x) ss += xr[d] * xr[d];
    ss = block_sum(ss, sh);
    float inv = rsqrtf(ss / float(width) + eps);
    for (uint32_t d = threadIdx.x; d < width; d += blockDim.x)
        yr[d] = bf16(xr[d] * inv * expand(w[d]));
}
__global__ void k_add_bias_b(const uint16_t *x, const uint16_t *bias, uint16_t *y, uint32_t cols) {
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x)
        y[size_t(r) * cols + c] = bf16(expand(x[size_t(r) * cols + c]) + expand(bias[c]));
}
__global__ void k_add_bf16(const uint16_t *a, const uint16_t *b, uint16_t *y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16(expand(a[i]) + expand(b[i]));
}
__global__ void k_expand_hc(const uint16_t *src, uint16_t *dst) {
    uint32_t r = blockIdx.x;
    const uint16_t *s = src + size_t(r) * kHidden;
    uint16_t *d = dst + size_t(r) * kHcDim;
    for (uint32_t x = threadIdx.x; x < kHidden; x += blockDim.x) {
        uint16_t v = s[x];
        d[x] = v;
        d[kHidden + x] = v;
        d[2 * kHidden + x] = v;
        d[3 * kHidden + x] = v;
    }
}
__global__ void k_pad_rows(const uint16_t *src, uint16_t *dst, uint32_t cols, uint32_t out_cols) {
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < out_cols; c += blockDim.x)
        dst[size_t(r) * out_cols + c] = c < cols ? src[size_t(r) * cols + c] : 0;
}
__global__ void k_bias_gelu(const float *x, const uint16_t *bias, uint16_t *y, uint32_t cols) {
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = x[size_t(r) * cols + c] + expand(bias[c]);
        v = expand(bf16(v));
        y[size_t(r) * cols + c] = bf16(0.5f * v * (1.f + erff(v * 0.7071067811865476f)));
    }
}
__global__ void k_dfly_norm(const uint16_t *x, const uint16_t *w, uint16_t *out) {
    __shared__ float sums[8];
    x += blockIdx.x * kHidden;
    out += blockIdx.x * kHidden;
    float ss = 0;
    for (unsigned i = threadIdx.x; i < kHidden; i += 256) {
        float a = expand(x[i]);
        ss = fmaf(a, a, ss);
    }
    float inv = rsqrtf(block_sum(ss, sums) / kHidden + 1e-20f);
    for (unsigned i = threadIdx.x; i < kHidden; i += 256)
        out[i] = dfly_norm_value(x[i], inv, w[i]);
}

// Preserve the draft norm's scalar traversal, reduction tree and two BF16 roundings.
__global__ void k_dfly_pre_norm(const uint16_t *x, const float *pre, const uint16_t *w,
                                uint16_t *out) {
    __shared__ float sums[8];
    x += blockIdx.x*kHcDim;
    pre += blockIdx.x*24;
    out += blockIdx.x*kHidden;
    constexpr unsigned n = kHidden/256;
    uint16_t mixed[n];
    float ss = 0;
#pragma unroll
    for (unsigned j = 0; j < n; ++j) {
        unsigned i = threadIdx.x + j*256;
        mixed[j] = hc_pre_value(pre, x[i], x[kHidden+i], x[2*kHidden+i], x[3*kHidden+i]);
        float a = expand(mixed[j]);
        ss = fmaf(a, a, ss);
    }
    float inv = rsqrtf(block_sum(ss, sums) / kHidden + 1e-20f);
#pragma unroll
    for (unsigned j = 0; j < n; ++j) {
        unsigned i = threadIdx.x + j*256;
        out[i] = dfly_norm_value(mixed[j], inv, w[i]);
    }
}

__global__ void k_dfly_fuse(uint16_t *x, const uint16_t *gate, const uint16_t *y) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    x[i] = bf16(expand(x[i]) + expand(bf16(expand(gate[i])*expand(y[i]))));
}

constexpr unsigned context_rows = kIndexTopK + kWindow;
constexpr unsigned draft_width = context_rows + 6;

__global__ void k_dfly_global_kv_store(uint16_t *pool, unsigned cap, const unsigned *table,
                                       const unsigned *positions, const uint16_t *latent) {
    unsigned r = blockIdx.x, pos = positions[r];
    auto *dst = dfly_global_row(pool, cap, table[pos/kWindow], pos);
    if (!dst) return;
    auto *src = reinterpret_cast<const Bf8 *>(latent + size_t(r)*kKVDim);
    for (unsigned i = threadIdx.x; i < kKVDim/8; i += 32)
        reinterpret_cast<Bf8 *>(dst)[i] = src[i];
}

// Global picks and the window are distinct records even at identical positions.
__global__ void k_dfly_context(const int32_t *picks, const uint16_t *ring, const uint8_t *pages,
                               const uint32_t *table, uint32_t page_count, uint32_t pos,
                               const uint16_t *side, unsigned cap, const uint16_t *local,
                               uint16_t *kv, int32_t *idx, uint32_t *err) {
    unsigned r = blockIdx.x, lane = threadIdx.x;
    uint16_t *dst = kv + r * kHeadDim;
    bool valid = true;
    if (r < kIndexTopK) {
        int32_t t = pos ? picks[r] : -1;
        valid = t >= 0 && unsigned(t) < pos;
        if (valid) {
            unsigned page = table[t / kWindow];
            if (page >= page_count) {
                if (!lane) atomicExch(err, uint32_t(HM_INVALID_ARGUMENT));
                valid = false;
            } else if (auto *exact = dfly_global_row(side, cap, page, t)) {
                dst[lane] = exact[lane];
                dst[lane+256] = exact[lane+256];
            } else {
                auto *record = pages + size_t(page)*HM_KV_PAGE_BYTES +
                               (64*HM_SOURCE_20 + t % kWindow)*HM_LATENT_BYTES;
                unpack_latent_row(record, dst, lane);
            }
        } else if (t != -1 && !lane) atomicExch(err, uint32_t(HM_INVALID_ARGUMENT));
    } else if (r < context_rows) {
        valid = pos + r >= context_rows;
        if (valid) {
            auto *src = ring + ((pos+r-context_rows)%kWindow)*kHeadDim;
            dst[lane] = src[lane];
            dst[lane+256] = src[lane+256];
        }
    } else {
        const auto *src = local + (r-context_rows)*kHeadDim;
        dst[lane] = src[lane];
        dst[lane+256] = src[lane+256];
    }
    if (lane < 6) idx[lane*draft_width + r] = valid ? int32_t(r) : -1;
}

// Save the four live FMA chains per lane, not a rounded half-dot product.
// A serial embedding then continues exactly where dense_rows would have left off.
struct Projection {
    const uint16_t *raw;
    hm_zip3 packed;
    uint16_t *output;
};

struct Correction {
    Projection kv, query, gate, up, block;
    unsigned intermediate, width;

    __device__ Projection select(unsigned &row) const {
        if (row < kKVDim) return kv;
        row -= kKVDim;
        if (row < kQLora) return query;
        row -= kQLora;
        if (row < intermediate) return gate;
        row -= intermediate;
        if (row < intermediate) return up;
        row -= intermediate;
        return block;
    }
};

template<bool Hidden>
__global__ void k_dfly_project(Correction p, const hm::ZipStrip *input, Fl4 *partial,
                               unsigned slot, unsigned *err) {
    unsigned out = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    unsigned row = out;
    Projection w = p.select(row);
    constexpr unsigned rows = Hidden ? kDflyRows : 1;
    float acc[rows][4]{};
    if constexpr (!Hidden) {
        auto initial = partial[(slot*p.width + out)*32 + lane];
        __builtin_memcpy(acc[0], &initial, sizeof(initial));
    }
    for (unsigned c = lane*8; c < kHidden; c += 256) {
        auto v = correction_weights(w.raw, w.packed, row, c, !Hidden);
#pragma unroll
        for (unsigned j = 0; j < rows; ++j) {
            if (Hidden && !j && out >= kKVDim) continue;
            hm::dense_accumulate(acc[j], v, input[(j*kHidden + c)/8]);
        }
    }
    if constexpr (Hidden) {
#pragma unroll
        for (unsigned j = 0; j < rows; ++j) {
            if (!j && out >= kKVDim) continue;
            partial[(j*p.width + out)*32 + lane] = __builtin_bit_cast(Fl4, acc[j]);
        }
    } else {
        auto &a = acc[0];
        float value = hm::sum_wave((a[0]+a[1])+(a[2]+a[3]));
        if (!lane) hm::store(w.output, HM_BF16, row, value, err);
    }
}

// The six backbone queries see every local key under one sink. Correction
// instead uses a separate, causal distribution over the corrected prefix.
template<bool Correct>
__global__ void k_dfly_scores(const uint16_t *query, const uint16_t *context, const int32_t *idx,
                               const uint16_t *keys, const float *rel, unsigned slot, float *scores) {
    unsigned h = blockIdx.y, t = threadIdx.x, lane = t%32;
    scores += h*draft_width;
    float q[kHeadDim/32];
#pragma unroll
    for (unsigned i = 0; i < kHeadDim/32; ++i) q[i] = expand(query[h*kHeadDim+lane+i*32]);
    for (unsigned r = (blockIdx.x*blockDim.x+t)/32; r < draft_width; r += gridDim.x*blockDim.x/32) {
        bool block = Correct && r >= context_rows;
        bool valid = block ? r - context_rows <= slot : idx[r] >= 0;
        float dot = 0;
        if (valid) {
            auto *k = block ? keys + (r-context_rows)*kHeadDim : context + r*kHeadDim;
#pragma unroll
            for (unsigned i = 0; i < kHeadDim/32; ++i) dot = fmaf(q[i], expand(k[lane+i*32]), dot);
            dot = hm::sum_wave(dot);
            dot *= rsqrtf(float(kHeadDim));
            if (block) dot += rel[h*16 + slot - (r-context_rows)];
        }
        if (!lane) scores[r] = valid ? dot : -INFINITY;
    }
}

template<bool Correct>
__global__ void k_dfly_normalize(float *weights, const float *sink, const float *block_sink,
                                  unsigned slot, unsigned heads) {
    __shared__ float scores[draft_width], sums[8], peak[2], denom[2];
    unsigned h = blockIdx.x, t = threadIdx.x, lane = t%32;
    weights += h*draft_width;
    for (unsigned r = t; r < draft_width; r += 256) scores[r] = weights[r];
    __syncthreads();
    constexpr unsigned length = Correct ? context_rows : draft_width;
    float best = sink[h%heads];
    for (unsigned r = t; r < length; r += 256) best = fmaxf(best, scores[r]);
    for (int off = 16; off; off >>= 1) best = fmaxf(best, __shfl_down(best, off, 32));
    if (!lane) sums[t/32] = best;
    __syncthreads();
    if (!t) {
        peak[0] = sums[0];
        for (unsigned i = 1; i < 8; ++i) peak[0] = fmaxf(peak[0], sums[i]);
        if constexpr (Correct) {
            peak[1] = block_sink[h];
            for (unsigned r = 0; r <= slot; ++r) peak[1] = fmaxf(peak[1], scores[context_rows+r]);
        }
    }
    __syncthreads();
    float total = 0;
    for (unsigned r = t; r < length; r += 256) {
        scores[r] = expf(scores[r] - peak[0]);
        total += scores[r];
    }
    float sum = block_sum(total, sums);
    if (!t) {
        denom[0] = sum + expf(sink[h%heads]-peak[0]);
        if constexpr (Correct) {
            denom[1] = expf(block_sink[h]-peak[1]);
            for (unsigned r = 0; r <= slot; ++r) {
                auto &v = scores[context_rows+r];
                v = expf(v-peak[1]);
                denom[1] += v;
            }
        }
    }
    __syncthreads();
    for (unsigned r = t; r < (Correct ? context_rows+slot+1 : draft_width); r += 256)
        weights[r] = scores[r]/denom[Correct && r >= context_rows];
}

// Split output pairs across blocks, keeping the serial context order of each sum.
template<bool Correct>
__global__ void k_dfly_correction(uint16_t *query, const uint16_t *context, const int32_t *idx,
                                  const uint16_t *keys, const uint16_t *gate, const float *scores,
                                  const float *bias, unsigned slot, unsigned pos, unsigned heads) {
    unsigned h = blockIdx.y, t = blockIdx.x*blockDim.x+threadIdx.x;
    uint16_t *row = query + h*kHeadDim;
    scores += h*draft_width;
    constexpr unsigned length = Correct ? context_rows : draft_width;
    float c0 = 0, c1 = 0;
    for (unsigned r = 0; r < length; ++r) {
        if (idx[r] < 0) continue;
        float a = scores[r];
        const auto *v = context + r*kHeadDim + 2*t;
        c0 = fmaf(a, expand(v[0]), c0);
        c1 = fmaf(a, expand(v[1]), c1);
    }
    float x = expand(bf16(c0)), y = expand(bf16(c1));
    if constexpr (Correct) {
        float p0 = 0, p1 = 0;
        for (unsigned r = 0; r <= slot; ++r) {
            float a = scores[context_rows+r];
            const auto *v = keys + r*kHeadDim + 2*t;
            p0 = fmaf(a, expand(v[0]), p0);
            p1 = fmaf(a, expand(v[1]), p1);
        }
        float g = tanhf(expand(gate[h]) + bias[h*16 + slot]);
        x = expand(bf16(x + g*p0));
        y = expand(bf16(y + g*p1));
    } else {
        pos += h/heads;
    }
    if (t >= 224) {
        float sn, cs;
        sincosf(float(pos)*frequency(28, t-224), &sn, &cs);
        row[2*t] = bf16(x*cs + y*sn);
        row[2*t+1] = bf16(y*cs - x*sn);
    } else {
        row[2*t] = bf16(x);
        row[2*t+1] = bf16(y);
    }
}

// Candidate order is immaterial. The final argmax compares actual token IDs.
__global__ void k_shortlist(const float *logits, unsigned n, unsigned k, uint32_t *ids, unsigned *err) {
    __shared__ unsigned bins[256], remaining, written;
    __shared__ uint64_t threshold;
    unsigned t = threadIdx.x;
    logits += blockIdx.x * n;
    ids += blockIdx.x * k;
    if (!t) { remaining = k; written = 0; threshold = 0; }
    for (int shift = 40; shift >= 0; shift -= 8) {
        bins[t] = 0;
        __syncthreads();
        uint64_t prefix = threshold >> (shift+8);
        for (unsigned i = t; i < n; i += 256) {
            uint64_t key = shortlist_key(logits[i], i);
            if (key >> (shift+8) == prefix) atomicAdd(&bins[(key >> shift) & 255], 1u);
        }
        __syncthreads();
        if (!t) {
            for (int b = 255; b >= 0; --b) {
                if (remaining <= bins[b]) {
                    threshold |= uint64_t(b) << shift;
                    break;
                }
                remaining -= bins[b];
            }
        }
        __syncthreads();
    }
    for (unsigned i = t; i < n; i += 256) {
        if (shortlist_key(logits[i], i) < threshold) continue;
        unsigned dst = atomicAdd(&written, 1u);
        if (dst < k) ids[dst] = i;
    }
    __syncthreads();
    if (!t && written != k) hm::reject(err, HM_INVALID_ARGUMENT);
}
} // namespace

static thread_local hipStream_t g_stream = nullptr;
static thread_local uint32_t *g_err = nullptr;

bool signal_seq(void *stream, uint64_t *flag, uint64_t seq) {
    k_signal_seq<<<1,1,0,static_cast<hipStream_t>(stream)>>>(flag,seq);
    return hipGetLastError() == hipSuccess;
}

void set_ctx(void *stream, uint32_t *device_error) {
    g_stream = static_cast<hipStream_t>(stream);
    g_err = device_error;
}

void dfly_norm(const uint16_t *x, const uint16_t *w, uint16_t *out, uint32_t rows) {
    k_dfly_norm<<<rows, 256, 0, g_stream>>>(x, w, out);
}
void dfly_fuse(uint16_t *anchor, const uint16_t *gate, const uint16_t *projection) {
    k_dfly_fuse<<<kHidden/256, 256, 0, g_stream>>>(anchor, gate, projection);
}
void dfly_pre_norm(const uint16_t *x, const float *pre, const uint16_t *weight, uint16_t *out) {
    k_dfly_pre_norm<<<kDflyRows, 256, 0, g_stream>>>(x, pre, weight, out);
}
void dfly_global_kv_store(Engine &e, uint32_t slot, uint32_t rows, bool decode) {
    auto *table = decode ? e.seq_page_table_tmp : e.page_table_dev + size_t(slot)*kPageTableStride;
    k_dfly_global_kv_store<<<rows, 32, 0, g_stream>>>(e.dfly_global_kv, e.dfly_kv_page_cap,
        table, e.group_last_dev, e.comp_latent);
}
void dfly_context(Engine &e, const SeqState &s, uint32_t stage, uint32_t pos) {
    const auto *ring = e.dfly_window + (size_t(s.slot)*3+stage)*kWindow*kHeadDim;
    k_dfly_context<<<draft_width, 256, 0, g_stream>>>(
        s.dfly_prev_topk + stage*kIndexTopK, ring, e.kv_pages,
        e.page_table_dev + size_t(s.slot)*kPageTableStride, e.kv_page_slot_count, s.dfly_prev_valid ? pos : 0,
        e.dfly_global_kv, e.dfly_kv_page_cap, e.kv_full, e.attn_kv, e.attn_idx_batch, g_err);
}
hm_engine_status_t dfly_project(Engine &e, const uint16_t *input, int slot) {
    const auto &w = *e.w.dfly;
    const auto &l = w.correction;
    auto matrix = [](const TensorRef &t, uint16_t *dest) {
        return Projection{reinterpret_cast<const uint16_t *>(t.ptr), t.zip3, dest};
    };
    unsigned j = slot < 0 ? 0 : unsigned(slot);
    unsigned width = kKVDim + kQLora + 2*w.gate_proj.rows + l.local_heads;
    // Every local matrix has a multiple of four output rows. MoE scratch is dead
    // from the end of backbone until the next target step.
    static_assert(size_t(kDflyRows)*(kKVDim+kQLora+2*kHidden+kHeads)*32*4 <= size_t(kMaxRows)*kHidden);
    Correction p{matrix(l.wkv, e.kv_full+j*kKVDim), matrix(l.wq_a, e.qr_full),
                 matrix(w.gate_proj, e.comp_in), matrix(w.up_proj, e.comp_in+w.gate_proj.rows),
                 matrix(w.block_gate, e.comp_key), w.gate_proj.rows, width};
    auto *x = reinterpret_cast<const hm::ZipStrip *>(input);
    auto *partial = reinterpret_cast<Fl4 *>(e.moe_f32);
    if (slot < 0)
        k_dfly_project<true><<<width/4, 128, 0, g_stream>>>(p, x, partial, j, g_err);
    else
        k_dfly_project<false><<<(j ? width : kKVDim)/4, 128, 0, g_stream>>>(p, x, partial, j, g_err);
    return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}
void dfly_attention(Engine &e, const ModelWeights::LayerW &l, uint32_t pos) {
    unsigned n = kDflyRows*l.local_heads;
    auto *scores = e.comp_gate_f32;
    k_dfly_scores<false><<<dim3(16,n),128,0,g_stream>>>(
        e.q_buf,e.attn_kv,e.attn_idx_batch,nullptr,nullptr,0,scores);
    k_dfly_normalize<false><<<n,256,0,g_stream>>>(
        scores,reinterpret_cast<const float *>(l.sink.ptr),nullptr,0,l.local_heads);
    k_dfly_correction<false><<<dim3(4,n),64,0,g_stream>>>(
        e.q_buf,e.attn_kv,e.attn_idx_batch,nullptr,nullptr,scores,nullptr,0,pos,l.local_heads);
}
void dfly_correction(Engine &e, uint32_t slot, uint32_t pos, const uint16_t *gate) {
    const auto &w = *e.w.dfly;
    unsigned heads = w.correction.local_heads;
    auto *scores = e.comp_gate_f32;
    k_dfly_scores<true><<<dim3(16, heads), 128, 0, g_stream>>>(
        e.q_buf, e.attn_kv, e.attn_idx_batch, e.kv_full,
        reinterpret_cast<const float *>(w.rel_bias.ptr), slot, scores);
    k_dfly_normalize<true><<<heads, 256, 0, g_stream>>>(scores,
        reinterpret_cast<const float *>(w.correction.sink.ptr),
        reinterpret_cast<const float *>(w.block_sink.ptr), slot, heads);
    k_dfly_correction<true><<<dim3(4, heads), 64, 0, g_stream>>>(
        e.q_buf, e.attn_kv, e.attn_idx_batch, e.kv_full, gate, scores,
        reinterpret_cast<const float *>(w.gate_bias.ptr), slot, pos, heads);
}
void dfly_shortlist(const float *logits, uint32_t n, uint32_t k, uint32_t *ids) {
    k_shortlist<<<5, 256, 0, g_stream>>>(logits, n, k, ids, g_err);
}
void embed_gather(const TensorRef &w, uint32_t rows, const uint32_t *tokens, uint16_t *out,
                  uint32_t out_cols, uint32_t token) {
    if (rows)
        k_embed<<<rows, 256, 0, g_stream>>>(reinterpret_cast<const uint16_t *>(w.ptr), w.zip3,
                                            w.cols, w.rows, tokens, out, w.col_off, out_cols, token);
}
void pack_group_cols_bf16(const uint16_t *src, uint32_t rows, uint32_t src_stride,
                          uint32_t col_off, uint32_t cols, uint16_t *dst) {
    if (rows) k_slice_cols<<<rows, 256, 0, g_stream>>>(src, src_stride, col_off, cols, dst);
}
void scatter_group_cols_bf16(const uint16_t *src, uint32_t rows, uint32_t cols, uint32_t col_off,
                             uint32_t dst_stride, uint16_t *dst) {
    if (rows) k_copy_cols_b<<<rows, 256, 0, g_stream>>>(src, rows, cols, col_off, dst_stride, dst);
}
void add_bf16(const uint16_t *a, const uint16_t *b, uint16_t *y, size_t n) {
    size_t bl = (n + 255) / 256;
    if (bl) k_add_bf16<<<unsigned(bl), 256, 0, g_stream>>>(a, b, y, n);
}
void expand_hc(const uint16_t *src, uint16_t *dst, uint32_t rows) {
    if (rows) k_expand_hc<<<rows, 256, 0, g_stream>>>(src, dst);
}
void pad_rows_bf16(const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t cols,
                   uint32_t out_cols) {
    if (rows) k_pad_rows<<<rows, 256, 0, g_stream>>>(src, dst, cols, out_cols);
}
void bias_gelu_bf16(const float *x, const uint16_t *bias, uint16_t *y, uint32_t rows,
                    uint32_t cols) {
    if (rows) k_bias_gelu<<<rows, 256, 0, g_stream>>>(x, bias, y, cols);
}
void cast_f32_bf16(const float *src, uint16_t *dst, size_t n) {
    size_t b = (n + 255) / 256;
    if (b) k_cast_f2b<<<unsigned(b), 256, 0, g_stream>>>(src, dst, n);
}
void cast_bf16_f32(const uint16_t *src, float *dst, size_t n) {
    size_t b = (n + 255) / 256;
    if (b) k_cast_b2f<<<unsigned(b), 256, 0, g_stream>>>(src, dst, n);
}
void fill_zero(void *dst, size_t bytes) {
    if (bytes) (void)hipMemsetAsync(dst, 0, bytes, g_stream);
}
void hc_proj(const uint16_t *x, const float *fn, uint32_t local_rows, uint32_t n_rows,
             uint32_t col_off, uint32_t out_cols, float *out, float *partial,
             uint32_t *counters) {
    if (!n_rows || !local_rows) return;
    // Loader tensor offsets and workspace rows are all 16-byte aligned.
    auto *a = reinterpret_cast<const Bf8 *>(x);
    auto *w = reinterpret_cast<const Fl4 *>(fn);
    if (n_rows > 64) {
        k_hc_proj_prefill<<<(n_rows+3)/4, 512, 0, g_stream>>>(
            a, w, local_rows, n_rows, col_off, out_cols, out);
        return;
    }
    if (n_rows > 8) {
        dim3 grid((n_rows+7)/8, (local_rows+1)/2, 8);
        k_hc_proj_rows<2><<<grid, 64, 0, g_stream>>>(a, w, local_rows, n_rows, partial);
        k_hc_proj_finish<<<n_rows, 32, 0, g_stream>>>(partial, local_rows, col_off, out_cols, out);
        return;
    }
    auto launch = [&]<unsigned R>() {
        k_hc_proj_split<R><<<dim3(local_rows, 8), R == 1 ? 256 : 32, 0, g_stream>>>(
            a, w, col_off, out_cols, out, partial, counters);
    };
    switch (n_rows) {
    case 1: return launch.template operator()<1>();
    case 2: return launch.template operator()<2>();
    case 3: return launch.template operator()<3>();
    case 4: return launch.template operator()<4>();
    case 5: return launch.template operator()<5>();
    case 6: return launch.template operator()<6>();
    case 7: return launch.template operator()<7>();
    case 8: return launch.template operator()<8>();
    }
}
hm_engine_status_t hc_pre_rmsnorm(const uint16_t *x, const float *pre, uint32_t pre_stride,
                                 const uint16_t *weight, uint32_t rows, uint16_t *y) {
    k_hc_pre_rmsnorm<<<rows, 256, 0, g_stream>>>(reinterpret_cast<const Bf8 *>(x), pre, pre_stride,
        reinterpret_cast<const Bf8 *>(weight), reinterpret_cast<Bf8 *>(y), g_err);
    return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}
void hc_post(const uint16_t *x, const uint16_t *resid, const float *out24, uint32_t rows,
             uint16_t *y) {
    if (rows) k_hc_post<<<rows, 256, 0, g_stream>>>(reinterpret_cast<const Bf8 *>(x),
        reinterpret_cast<const Bf8 *>(resid), out24, reinterpret_cast<Bf8 *>(y));
}
void rope_apply_heads(uint16_t *x, const uint32_t *positions, uint32_t rows, uint32_t heads,
                      uint32_t head_dim, uint32_t last_dims, int layer) {
    if (rows) k_rope_heads<<<dim3(rows, (heads+7)/8), 256, 0, g_stream>>>(x, positions, heads, head_dim,
                                                                  last_dims, layer);
}
void rope_apply(uint16_t *x, const uint32_t *positions, uint32_t rows, uint32_t width,
                uint32_t last_dims, int layer, int inverse) {
    if (rows) k_rope<<<rows, 32, 0, g_stream>>>(x, positions, width, last_dims, layer, inverse);
}
void hc_mean(const uint16_t *h, uint32_t rows, uint16_t *out, uint32_t out_off,
             uint32_t out_stride) {
    if (rows) k_hc_mean<<<rows, 256, 0, g_stream>>>(h, out, out_off, out_stride);
}
void swiglu_bf16(const uint16_t *gate, const uint16_t *up, const float *route, uint32_t rows,
                 uint32_t inter, uint16_t *out) {
    if (rows) k_swiglu<<<rows, 256, 0, g_stream>>>(gate, up, route, inter, out);
}
void mul_cast_bf16(const float *x, float scale, uint16_t *y, size_t n) {
    size_t b = (n + 255) / 256;
    if (b) k_mul_cast<<<unsigned(b), 256, 0, g_stream>>>(x, scale, y, n);
}
void scale_round_bf16_to_f32(const uint16_t *x, float scale, float *y, size_t n) {
    size_t b = (n + 255) / 256;
    if (b) k_scale_round<<<unsigned(b), 256, 0, g_stream>>>(x, scale, y, n);
}
void bias_cast_bf16(const float *x, const uint16_t *bias, uint16_t *y, uint32_t rows,
                    uint32_t cols) {
    if (rows) k_bias_cast<<<rows, 256, 0, g_stream>>>(x, bias, y, cols);
}
void copy_cols_bf16(const uint16_t *src, uint32_t rows, uint32_t cols, uint32_t col_off,
                    uint32_t total_cols, uint16_t *dst) {
    if (rows) k_copy_cols_b<<<rows, 256, 0, g_stream>>>(src, rows, cols, col_off, total_cols, dst);
}
void copy_cols_f32(const float *src, uint32_t rows, uint32_t cols, uint32_t col_off,
                   uint32_t total_cols, float *dst) {
    if (rows) k_copy_cols_f<<<rows, 256, 0, g_stream>>>(src, rows, cols, col_off, total_cols, dst);
}
void dequant_engram_rows(const uint8_t *payload, uint16_t *out, uint32_t rows) {
    if (rows) k_dequant_engram<<<rows, 256, 0, g_stream>>>(payload, out);
}
void engram_gate(const uint16_t *x, const uint16_t *kv, const uint16_t *qw, const uint16_t *kw,
                 const uint8_t *mask, uint32_t rows, uint16_t *out) {
    if (rows) k_engram_gate<<<rows * 4, 256, 0, g_stream>>>(x, kv, qw, kw, mask, out);
}
void compression_step(const float *kv_cur, const float *gate_cur, uint32_t rows,
                      uint32_t start_pos, float *state_kv, float *state_gate, float *kv_pairs,
                      float *gate_pairs, const DecodeState *decode, unsigned compressor) {
    if (!rows) return;
    unsigned pairs = (rows+(decode ? 1u : start_pos&1u))/2;
    k_compress_step<<<pairs ? pairs : 1, 512, 0, g_stream>>>(kv_cur, gate_cur, rows, start_pos, state_kv,
                                             state_gate, kv_pairs, gate_pairs, decode, compressor);
}
void pack_q_index(const uint16_t *q, uint8_t *out, uint32_t rows) {
    if (rows) k_pack_q_index<<<dim3(rows, 4), 256, 0, g_stream>>>(q, out);
}
void table_fill_rows(uint32_t *dst, const uint32_t *src, uint32_t rows, uint32_t stride, unsigned used) {
    if (rows && used) k_table_fill<<<rows, used <= 32 ? 32 : 256, 0, g_stream>>>(dst, src, stride, used);
}
void fill_index_lengths(const uint32_t *positions, uint32_t cr, uint32_t rows, uint32_t *lengths) {
    if (rows) {
        uint32_t blocks = (rows + 255) / 256;
        k_fill_index_lengths<<<blocks, 256, 0, g_stream>>>(positions, cr, rows, lengths);
    }
}
void fill_identity_topk(const uint32_t *positions, uint32_t cr, uint32_t rows, uint32_t *topk_pos,
                        uint32_t *cand_ids) {
    if (rows) k_fill_identity_topk<<<rows, 256, 0, g_stream>>>(positions, cr, topk_pos, cand_ids);
}
void fill_group_bounds(uint32_t p0, uint32_t cr, uint32_t gcount, uint32_t *last,
                       uint32_t *start) {
    if (gcount) {
        uint32_t blocks = (gcount + 255) / 256;
        k_fill_group_bounds<<<blocks, 256, 0, g_stream>>>(p0, cr, gcount, last, start);
    }
}
void shared_kv_indices(int32_t *out, const uint32_t *positions, uint32_t rows, uint32_t width,
                       uint32_t w_start, uint32_t win_span, uint32_t cr,
                       const uint32_t *picks, const int32_t *unpacked) {
    if (rows && width)
        k_shared_kv_indices<<<dim3((width + 255) / 256, rows), 256, 0, g_stream>>>(
            out, positions, width, w_start, win_span, cr, picks, unpacked);
}
void store_u32(uint32_t *dst, uint32_t value) { k_store_u32<<<1, 1, 0, g_stream>>>(dst, value); }
void gather_rows_bf16(const uint16_t *src, uint32_t src_cols, const uint32_t *rows,
                      uint32_t count, uint16_t *dst) {
    if (count) k_gather_rows<<<count, 256, 0, g_stream>>>(src, src_cols, rows, dst);
}
void scatter_add_rows_bf16_to_f32(const uint16_t *src, uint32_t cols, const uint32_t *rows,
                                  uint32_t count, float *dst) {
    if (count) k_scatter_add_rows_f32<<<count, 256, 0, g_stream>>>(src, cols, rows, dst);
}
void window_build_temp(uint8_t *packed_window, const uint8_t *ring, const uint8_t *cur_packed,
                       uint32_t w_start, uint32_t p0, uint32_t rows, uint8_t *anchor, uint8_t *save) {
    if (!rows) return;
    uint32_t total = p0 + rows - w_start;
    k_window_temp<<<total, kWindowBytes / 4, 0, g_stream>>>(
        packed_window, ring, cur_packed, w_start, p0, reinterpret_cast<uint32_t *>(anchor), save);
}
void window_ring_update(uint8_t *ring, const uint8_t *cur_packed, uint32_t p0, uint32_t rows) {
    if (!rows) return;
    uint32_t tail = rows > uint32_t(kWindow) ? uint32_t(kWindow) : rows;
    uint32_t skip = rows - tail;
    k_window_update<<<tail, kWindowBytes / 4, 0, g_stream>>>(
        ring, cur_packed + size_t(skip) * kWindowBytes, p0 + skip);
}
void window_snapshot(uint8_t *snap, uint8_t *ring, uint32_t p0, uint32_t rows, int save) {
    if (rows) k_window_snap<<<rows, kWindowBytes / 4, 0, g_stream>>>(snap, ring, p0, save);
}
void window_restore_span(uint8_t *ring, const uint8_t *snap, uint32_t p0, uint32_t row_start,
                         uint32_t rows, uint32_t packed_start) {
    if (rows) k_window_restore_span<<<dim3(rows, kLayers), kWindowBytes / 4, 0, g_stream>>>(
        ring, snap, p0, row_start, rows, packed_start);
}
void spec_comp_save(float *save_kv, float *save_gate, const float *kv_cur, const float *gate_cur,
                    uint32_t row0, uint32_t rows) {
    if (rows) k_spec_comp_save<<<rows, 512, 0, g_stream>>>(save_kv, save_gate, kv_cur, gate_cur,
                                                           row0, rows);
}
void unpack_fp8_rows(const uint8_t *src, uint16_t *dst, uint32_t rows) {
    if (rows) k_unpack_fp8<<<rows, 256, 0, g_stream>>>(src, dst, rows);
}
void attention_kv_build_multi(Engine &e, const AttentionBatch &batch, unsigned layer,
                              unsigned source, unsigned cr, unsigned base) {
    k_multi_kv<<<batch.keys,256,0,g_stream>>>(batch,e.window_ring,e.packed_qkv,e.kv_pages,
        e.page_table_dev,e.kv_page_slot_count,source,layer,e.attn_kv,e.attn_idx);
    k_multi_window<<<batch.rows,256,0,g_stream>>>(batch,e.window_ring,e.packed_qkv,e.spec_snap,
        layer,cr,e.topk_pos+base*kIndexTopK,e.attn_idx,e.attn_idx_batch);
}

void attention_kv_build(const uint8_t *window_packed, uint32_t win_count, const uint8_t *pages,
                        const uint32_t *table, uint32_t page_count, uint32_t source,
                        const int32_t *topk_pos, uint32_t topk_n, uint16_t *kv_out,
                        int32_t *idx_out) {
    k_attn_kv_build<<<win_count + topk_n, 256, 0, g_stream>>>(
        window_packed, win_count, pages, table, page_count, source, topk_pos, topk_n, kv_out,
        idx_out, nullptr, 0, 0);
}

void decode_groups(Engine &e, unsigned cr, unsigned groups) {
    k_decode_groups<<<1,64,0,g_stream>>>(e.decode,cr,groups,e.kv_page_slot_count,
                                        e.group_last_dev,e.group_start_dev,e.seq_page_table_tmp);
}

void decode_gather(Engine &e, unsigned layer, unsigned source, unsigned rows, int stage) {
    unsigned cr = compress_ratio(layer), width = decode_width(cr);
    k_attn_kv_build<true><<<width+rows-1,256,0,g_stream>>>(
        e.packed_qkv,0,e.kv_pages,nullptr,e.kv_page_slot_count,source,nullptr,0,
        e.attn_kv,e.attn_idx,e.decode,layer,cr);
    k_decode_update<<<rows,256,0,g_stream>>>(e.decode,layer,cr,width,e.packed_qkv,e.attn_idx,
                                            e.attn_idx_batch,stage,e.dfly_topk_save);
}

void attention_kv_build_batch(const uint8_t *window_packed, LongKvBatch batch,
                              const uint8_t *pages, const uint32_t *table, uint32_t page_count,
                              uint32_t source, const int32_t *topk_pos, uint16_t *kv_out,
                              int32_t *idx_out) {
    uint32_t windows = (batch.span + batch.rows - 1) / batch.rows;
    k_attn_kv_build_batch<<<dim3(batch.max_picks + windows, batch.rows), 256, 0, g_stream>>>(
        window_packed, batch, pages, table, page_count, source, topk_pos, kv_out, idx_out);
}
void moe_route(const float *logits, const float *bias, const float *bias_vl,
               const uint8_t *image_mask, uint32_t rows, uint32_t experts, uint32_t topk,
               uint32_t *ids, float *weights, bool round_bf16) {
    if (rows)
        k_moe_route<<<(rows + 3u) / 4u, 128, 0, g_stream>>>(logits, bias, bias_vl, image_mask,
                                                            rows, experts, topk, ids, weights, round_bf16);
}
void logits_local_argmax(const float *logits, uint32_t rows, uint32_t n_local, uint32_t col_off,
                         uint32_t *tokens, float *vals, const uint32_t *ids) {
    if (rows)
        k_logits_argmax<<<rows, 256, 0, g_stream>>>(logits, n_local, col_off, tokens, vals, ids, g_err);
}
void logits_local_gumbel(const float *logits, uint32_t rows, uint32_t n_local, uint32_t col_off,
                         float inv_temp, uint64_t seed, uint64_t step, uint32_t rank,
                         uint32_t *tokens, float *scores) {
    if (rows)
        k_logits_gumbel<<<rows, 256, 0, g_stream>>>(logits, n_local, col_off, inv_temp, seed, step,
                                                    rank, tokens, scores, g_err);
}
void draft_metadata(Engine &e, const DraftBatch &batch) {
    k_draft_metadata<<<batch.size,32,0,g_stream>>>(batch,e.group_start_dev,e.group_last_dev);
}
void draft_context(Engine &e, const DraftBatch &batch, unsigned stage) {
    static_assert(size_t(kSpecSlots)*(kWindow+kMtpBlock)*kHeadDim*2 <= kAttnKvBytes);
    k_draft_context<<<dim3(batch.width,batch.size),256,0,g_stream>>>(batch,
        reinterpret_cast<const uint16_t *>(e.mtp_ring),stage,e.kv_full,e.attn_kv,e.attn_idx_batch);
}
void head_add_markov(const float *main_logits, const float *markov_bias, uint32_t rows,
                     uint32_t n_local, const uint32_t *indices, float *out) {
    if (rows) k_head_add<<<rows,256,0,g_stream>>>(main_logits,markov_bias,n_local,indices,out);
}
void slice_cols_bf16(const uint16_t *src, uint32_t rows, uint32_t src_cols, uint32_t col_off,
                     uint32_t cols, uint16_t *dst) {
    if (rows) k_slice_cols<<<rows, 256, 0, g_stream>>>(src, src_cols, col_off, cols, dst);
}
void ring_scatter_bf16(uint16_t *ring, const uint16_t *values, const uint32_t *positions,
                       uint32_t rows) {
    if (rows) k_ring_scatter<<<rows, 256, 0, g_stream>>>(ring, values, positions);
}
void add_f32_inplace(float *dst, const float *src, size_t n) {
    size_t blocks = (n + 255) / 256;
    if (blocks) k_add_f32<<<unsigned(blocks), 256, 0, g_stream>>>(dst, src, n);
}
void image_merge(uint16_t *emb, const uint8_t *kinds, const uint32_t *embed_rows,
                 uint32_t rows, const uint16_t *img_start, const uint16_t *img_end,
                 const uint16_t *img_newline, const uint16_t *img_embeds) {
    if (rows) k_image_merge<<<rows, 256, 0, g_stream>>>(emb, kinds, embed_rows, img_start, img_end,
                                                       img_newline, img_embeds);
}
void vision_rope(uint16_t *x, uint32_t n_h, uint32_t n_w, uint32_t heads, uint32_t head_dim) {
    uint32_t tokens = n_h * n_w;
    if (tokens) k_vision_rope<<<tokens, heads * 32, 0, g_stream>>>(x, n_h, n_w, heads, head_dim);
}
void vision_attention(const uint16_t *qkv, uint16_t *out, uint32_t n_tokens, uint32_t heads,
                      uint32_t head_dim) {
    if (n_tokens)
        k_vision_attn<<<(n_tokens + 3) / 4, 256, 0, g_stream>>>(qkv, out, n_tokens, heads, head_dim);
}
void vision_silu_mul(const uint16_t *w1out, uint16_t *y, uint32_t rows, uint32_t inter) {
    if (rows) k_vision_silu<<<rows, 256, 0, g_stream>>>(w1out, y, inter);
}
void vision_gelu_bf16(const float *x, uint16_t *y, size_t n) {
    size_t b = (n + 255) / 256;
    if (b) k_vision_gelu<<<unsigned(b), 256, 0, g_stream>>>(x, y, n);
}
void vision_aligner_grid(const uint16_t *x, uint16_t *out, uint32_t n_h, uint32_t n_w,
                         uint32_t dim, uint32_t ratio) {
    uint32_t nllm = ((n_h + ratio - 1) / ratio) * ((n_w + ratio - 1) / ratio);
    if (nllm) k_vision_grid<<<nllm, 256, 0, g_stream>>>(x, out, n_h, n_w, dim, ratio);
}
void rms_norm_f32_bf16(const float *x, const uint16_t *w, uint16_t *y, uint32_t rows,
                       uint32_t width, float eps) {
    if (rows) k_rms_f32<<<rows, 256, 0, g_stream>>>(x, w, y, width, eps);
}
void add_bias_bf16(const uint16_t *x, const uint16_t *bias, uint16_t *y, uint32_t rows,
                   uint32_t cols) {
    if (rows) k_add_bias_b<<<rows, 256, 0, g_stream>>>(x, bias, y, cols);
}
} // namespace ops
} // namespace hmrt
