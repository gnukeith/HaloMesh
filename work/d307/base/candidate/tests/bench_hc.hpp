// Independent controls for the three mathematical steps and the existing
// two-launch schedule. Preserve the original shuffle reduction as a check.
using HcStrip = hm_bf16 __attribute__((ext_vector_type(8)));

__global__ void post_control(const hm_bf16 *x, const hm_bf16 *resid, const float *mix,
                             hm_bf16 *state, unsigned width) {
    size_t row = size_t(blockIdx.x) * width;
    mix += blockIdx.x * 24;
    for (unsigned i = threadIdx.x * 8; i < width; i += 2048) {
        size_t pos = 4 * row + i;
        auto input = hm::load<HcStrip>(x + row + i);
        HcStrip r[4];
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) r[j] = hm::load<HcStrip>(resid + pos + j * width);
#pragma unroll
        for (unsigned h = 0; h < 4; ++h) {
            HcStrip values;
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                float residual = mix[h + 8] * hm::expand(r[0][j]) + mix[h + 12] * hm::expand(r[1][j]) +
                                 mix[h + 16] * hm::expand(r[2][j]) + mix[h + 20] * hm::expand(r[3][j]);
                values[j] = hm::bf16(mix[4 + h] * hm::expand(input[j]) + residual);
            }
            __builtin_memcpy(__builtin_assume_aligned(state + pos + h * width, 16), &values, 16);
        }
    }
}

template <bool Norm>
__global__ void collapse_control(const hm_bf16 *state, const float *mix, const hm_bf16 *weight,
                                 hm_bf16 *out, unsigned width, float eps) {
    unsigned t = threadIdx.x;
    size_t row = size_t(blockIdx.x) * width;
    mix += blockIdx.x * 24;
    HcStrip cached[3];
    float ss = 0;
#pragma unroll
    for (unsigned k = 0; k < 3; ++k) {
        unsigned i = t * 8 + 2048 * k;
        if (i >= width) continue;
        HcStrip r[4], values;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            r[j] = hm::load<HcStrip>(state + 4 * row + i + j * width);
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            float value = mix[1] * hm::expand(r[1][j]);
            value = fmaf(mix[0], hm::expand(r[0][j]), value);
            value = fmaf(mix[2], hm::expand(r[2][j]), value);
            values[j] = hm::bf16(fmaf(mix[3], hm::expand(r[3][j]), value));
            if constexpr (Norm) ss = fmaf(hm::expand(values[j]), hm::expand(values[j]), ss);
        }
        if constexpr (Norm)
            cached[k] = values;
        else
            __builtin_memcpy(__builtin_assume_aligned(out + row + i, 16), &values, 16);
    }
    if constexpr (Norm) {
        __shared__ float sums[8];
        for (unsigned d = 16; d; d >>= 1) ss += __shfl_xor(ss, d, 32);
        if (!(t % 32)) sums[t / 32] = ss;
        __syncthreads();
        float total = t % 32 < 8 ? sums[t % 32] : 0.f;
        for (unsigned d = 16; d; d >>= 1) total += __shfl_xor(total, d, 32);
        float inv = rsqrtf(total / width + eps);
#pragma unroll
        for (unsigned k = 0; k < 3; ++k) {
            unsigned i = t * 8 + 2048 * k;
            if (i >= width) continue;
            auto w = hm::load<HcStrip>(weight + i);
            HcStrip norm;
#pragma unroll
            for (unsigned j = 0; j < 8; ++j)
                norm[j] = hm::bf16(hm::expand(cached[k][j]) * inv * hm::expand(w[j]));
            __builtin_memcpy(__builtin_assume_aligned(out + row + i, 16), &norm, 16);
        }
    }
}

void hc_bench(Bench &b, unsigned m, unsigned width) {
    constexpr float eps = 1.e-20f;
    size_t size = size_t(m) * width;
    Buffer<hm_bf16> x(inputs(size)), residual(inputs(4 * size)), w(inputs(width));
    Buffer<float> mix(random_floats(24 * m));
    Buffer<hm_bf16> next(4 * size), collapsed(size), output(size);
    auto separate = [&](bool combined) {
        post_control<<<m, 256>>>(x.p, residual.p, mix.p, next.p, width);
        if (hm::launched() != HM_OK) return HM_HIP_ERROR;
        if (combined) {
            collapse_control<true><<<m, 256>>>(next.p, mix.p, w.p, output.p, width, eps);
            return hm::launched();
        }
        collapse_control<false><<<m, 256>>>(next.p, mix.p, w.p, collapsed.p, width, eps);
        if (hm::launched() != HM_OK) return HM_HIP_ERROR;
        return hm_rmsnorm_bf16(b.ctx, collapsed.p, w.p, output.p, m, width, eps);
    };
    auto fused = [&] {
        return hm_hc_post_collapse_rmsnorm_bf16(b.ctx, x.p, residual.p, mix.p, w.p, next.p,
                                                output.p, m, width, eps);
    };
    check(separate(false));
    auto state = next.read(), norm = output.read();
    if (b.error.read()[0]) fail("HC materialized reference failed");
    for (bool combine : {b.reverse, !b.reverse}) {
        next.poison();
        output.poison();
        size_t bytes = 2 * ((combine ? 10 : 14) * size + width) + 4 * mix.size;
        b.run(combine ? "hc_post_collapse_rms_fused" : "hc_post_then_collapse_rms",
              m, width, 4, bytes, 0, [&] { return combine ? fused() : separate(true); },
              [&](Errors &e) {
                  exact_bits(e, next.read(), state);
                  exact_bits(e, output.read(), norm);
              });
    }
    if (width != 2056) return;
    auto invalid = residual.read();
    for (hm_bf16 bad : {0x7fc0, 0x7f80, 0xff80}) {
        invalid.back() = bad;
        Buffer<hm_bf16> bad_state(invalid);
        check(hm_hc_post_collapse_rmsnorm_bf16(b.ctx, x.p, bad_state.p, mix.p, w.p, next.p,
                                               output.p, m, width, eps));
        device_error(b, HM_NONFINITE);
    }
}
