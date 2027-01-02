// Standalone probe for the original raw BF16 APIs. Define HM_TEST_ORDERED
// when linking the optional GEMV-order projection as a third arm.
#include "reference.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace {
using std::vector;
constexpr unsigned k = 5120, n = 512, seed = 0x170512;
struct Inputs {
    vector<hm_bf16> x, w;
    Inputs(unsigned rows, bool paired) : x(rows * k), w(n * k) {
        std::mt19937 rng(seed);
        auto fill = [&](auto &v, unsigned exponent) {
            for (auto &b : v) {
                unsigned u = rng();
                b = (u & 0x8000) | ((exponent - (u >> 16) % 6) << 7) | (1 + (u & 127) % 127);
            }
        };
        fill(x, 127);
        fill(w, 121);
        if (!paired) return;
        // Cancel adjacent K16 blocks except for a one-bit perturbation per
        // output column. This stress fixture is separate from the random arm.
        for (size_t i = 0; i < x.size(); i += 32) std::copy_n(x.data() + i, 16, x.data() + i + 16);
        for (size_t i = 0; i < w.size(); i += 32)
            for (unsigned j = 0; j < 16; ++j) w[i + 16 + j] = w[i + j] ^ 0x8000;
        for (unsigned c = 0; c < n; ++c) {
            auto &v = w[c * k + k - 16 + c % 16];
            v ^= (v & 127) == 1 ? 2 : 1;
        }
    }
};

void check(hipError_t rc) {
    if (rc == hipSuccess) return;
    std::fprintf(stderr, "HIP failure %s\n", hipGetErrorString(rc));
    std::exit(2);
}
void check(hm_status_t rc) {
    if (rc == HM_OK) return;
    std::fprintf(stderr, "projection failure %d\n", rc);
    std::exit(2);
}
template <class T> struct Buffer {
    T *p;
    explicit Buffer(size_t size) { check(hipMalloc(&p, size * sizeof(T))); }
    explicit Buffer(const vector<T> &v) : Buffer(v.size()) {
        check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { check(hipFree(p)); }
    vector<T> read(unsigned count) const {
        vector<T> v(count);
        check(hipMemcpy(v.data(), p, count * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};

struct Output {
    vector<hm_bf16> bf;
    vector<float> fp;
};

int run(bool paired) {
    const unsigned rows = paired ? 17 : 512;
    const char *name = paired ? "paired" : "random";
    Inputs in(rows, paired);
    Buffer<hm_bf16> x(in.x), w(in.w), b(rows * n);
    Buffer<float> f(rows * n);
    Buffer<unsigned> error(1);
    hm_context ctx{nullptr, error.p};
    auto device_status = [&] {
        unsigned status = error.read(1)[0];
        if (status) {
            std::fprintf(stderr, "projection device_error=%u\n", status);
            std::exit(2);
        }
    };
    auto project = [&](unsigned m, bool gemv) {
        check(hipMemset(error.p, 0, sizeof(unsigned)));
        check(hipMemset(b.p, 0xff, m * n * sizeof(*b.p)));
        check(hipMemset(f.p, 0xff, m * n * sizeof(*f.p)));
        if (gemv) {
            for (unsigned r = 0; r < m; ++r) {
                check(hm_bf16_gemv_bf16(ctx, x.p + r * k, w.p, b.p + r * n, n, k));
                check(hm_bf16_gemv(ctx, x.p + r * k, w.p, f.p + r * n, n, k));
            }
        } else {
            check(hm_bf16_gemm_bf16(ctx, x.p, w.p, b.p, m, n, k));
            check(hm_bf16_gemm(ctx, x.p, w.p, f.p, m, n, k));
        }
        Output out{b.read(m * n), f.read(m * n)};
        device_status();
        for (unsigned i = 0; i < m * n; ++i) {
            if (!std::isfinite(out.fp[i]) || !std::isfinite(ref::expand(out.bf[i]))) {
                std::fprintf(stderr, "nonfinite %s gemv=%d M=%u i=%u\n", name, gemv, m, i);
                std::exit(2);
            }
        }
        return out;
    };
    auto ref_row = project(rows, true);
    int result = 0;
    for (unsigned m :
         {1u, 6u, 8u, 12u, 15u, 16u, 17u, 18u, 31u, 32u, 33u, 64u, 65u, 128u, 257u, 512u}) {
        if (m > rows) break;
        auto actual = project(m, false);
        unsigned first = m * n, bf = 0, fp = 0, store_diff = 0;
        for (unsigned i = 0; i < m * n; ++i) {
            store_diff +=
                ref::bf(actual.fp[i]) != actual.bf[i] || ref::bf(ref_row.fp[i]) != ref_row.bf[i];
            fp += std::bit_cast<unsigned>(ref_row.fp[i]) != std::bit_cast<unsigned>(actual.fp[i]);
            if (ref_row.bf[i] == actual.bf[i]) continue;
            if (!bf) first = i;
            ++bf;
        }
        std::printf("%s M=%u outputs=%u BF16_diff=%u FP32_diff=%u store_diff=%u", name, m, m * n,
                    bf, fp, store_diff);
        if (bf) {
            std::printf(" first=(%u,%u) GEMV/GEMM=%04x/%04x floats=%08x/%08x", first / n, first % n,
                        ref_row.bf[first], actual.bf[first],
                        std::bit_cast<unsigned>(ref_row.fp[first]),
                        std::bit_cast<unsigned>(actual.fp[first]));
            result |= 1;
        }
#ifdef HM_TEST_ORDERED
        if (m > 16) {
            check(hipMemset(b.p, 0xff, m * n * sizeof(*b.p)));
            check(hm_bf16_gemm_ordered_bf16(ctx, x.p, w.p, b.p, m, n, k));
            auto ordered = b.read(m * n);
            device_status();
            unsigned mismatch = 0;
            for (unsigned i = 0; i < m * n; ++i) {
                if (!std::isfinite(ref::expand(ordered[i]))) check(HM_NONFINITE);
                mismatch += ordered[i] != ref_row.bf[i];
            }
            std::printf(" ordered_diff=%u", mismatch);
            if (mismatch) result |= 4;
        }
#endif
        std::puts("");
    }
    return result;
}
} // namespace

int main() {
    std::printf("seed=%u N=%u K=%u\n", seed, n, k);
    int status = run(false);
    return status | run(true);
}
