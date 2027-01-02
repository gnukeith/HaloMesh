#include "v14_pairs.hpp"
void packed_fp8_bench(Bench &b, unsigned m, unsigned groups, unsigned n, unsigned k) {
    size_t rows = size_t(m) * groups * (k / 512);
    Buffer<hm_bf16> x(inputs(rows * 512)), unpacked(x.size);
    Buffer<hm_bf16> reference(m * groups * n), y(reference.size);
    Buffer<uint8_t> packed(rows * HM_WINDOW_BYTES);
    check(hm_window_kv_quant_fp8(b.ctx, x.p, packed.p, rows));
    Matrix matrix(groups * ((n + 31) / 32 * 32), k, true);
    matrix.data.resize(size_t(groups) * n * k);
    Buffer<uint8_t> data(matrix.data), codes(matrix.scales);
    hm_weights w{data.p, codes.p};
    auto baseline = [&] {
        check(hm_window_kv_unpack_fp8(b.ctx, packed.p, unpacked.p, rows));
        return hm_fp8_ue8m0_grouped_gemm_bf16(b.ctx, unpacked.p, w, reference.p, m, groups, n, k);
    };
    auto fused = [&] {
        return hm_fp8_ue8m0_grouped_gemm_bf16_from_packed(b.ctx, packed.p, w, y.p, m, groups, n, k);
    };
    size_t bytes = packed.size + data.size + codes.size + 2 * y.size;
    size_t work = 2ull * m * groups * n * k;
    vector<hm_bf16> want;
    b.run("unpack_grouped_fp8", m, groups * n, k, bytes + 4 * x.size, work, baseline,
          [&](Errors &) {
              want = reference.read();
              for (auto v : want)
                  if (!std::isfinite(ref::expand(v))) fail("nonfinite grouped FP8 reference");
          });
    b.run("packed_grouped_fp8", m, groups * n, k, bytes, work, fused,
          [&](Errors &e) { exact_bits(e, y.read(), want); });
    check(hipMemsetAsync(packed.p + packed.size - 1, 255, 1));
    check(fused());
    device_error(b, HM_NONFINITE);
}

template <bool Banked>
__global__ void lookup_pairs(const uint8_t *codes, unsigned *out) {
    __shared__ unsigned lut[Banked ? 64 * 32 : 256];
    unsigned t = threadIdx.x;
    for (unsigned i = t; i < (Banked ? 64 * 32 : 256); i += 128)
        lut[i] = Banked ? v14::fp4_pair_magnitude(i / 32) : hm::fp4_bf16(i).lo;
    __syncthreads();
    for (unsigned i = blockIdx.x * 4096 + t; i < (blockIdx.x + 1) * 4096; i += 128)
        out[i] = Banked ? v14::fp4_lookup(lut, codes[i], t % 32) : lut[codes[i]];
}

void pair_bench(Bench &b) {
    constexpr unsigned count = 1 << 20;
    vector<uint8_t> codes(count);
    vector<unsigned> want(count);
    for (unsigned i = 0; i < count; ++i) {
        codes[i] = i < 256 * 32 ? i / 32 : rng();
        want[i] = hm::fp4_bf16(codes[i]).lo;
    }
    Buffer<uint8_t> input(codes);
    Buffer<unsigned> out(count);
    auto run = [&]<bool Banked>() {
        b.run(Banked ? "fp4_pairs_banked" : "fp4_pairs_256", 1, count, 2, 5 * count, 0,
              [&] {
                  lookup_pairs<Banked><<<count / 4096, 128>>>(input.p, out.p);
                  check(hipGetLastError());
                  return HM_OK;
              },
              [&](Errors &e) { e.exact(out.read(), want); });
    };
    run.template operator()<false>();
    run.template operator()<true>();
}
