// CPU-only reduction benchmark. Compare each timed pair before reporting it.
#include "halomesh_transport.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

void scalar(const volatile float *a, const volatile float *b, const volatile float *c,
            float *out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = (a[i] + b[i]) + c[i];
    }
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    size_t mid = values.size() / 2;
    return values.size() % 2 == 0 ? (values[mid - 1] + values[mid]) * 0.5 : values[mid];
}

bool measure(size_t n, size_t repeats) {
    std::vector<float> a(n), b(n), c(n), ref(n), out(n);
    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<int>(i % 31) * 0.011f;
        b[i] = static_cast<int>(i % 37) * -0.023f;
        c[i] = static_cast<int>(i % 41) * 0.057f;
    }
    auto time = [&](auto fn, float *dst) {
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        for (size_t i = 0; i < repeats; ++i) {
            fn(a.data(), b.data(), c.data(), dst, n);
        }
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / repeats;
    };
    constexpr int kWarmup = 5;
    constexpr int kRuns = 32;
    std::vector<double> scalar_us, reduce_us;
    scalar_us.reserve(kRuns);
    reduce_us.reserve(kRuns);
    for (int run = -kWarmup; run < kRuns; ++run) {
        double baseline, candidate;
        if (run % 2 == 0) {
            baseline = time(scalar, ref.data());
            candidate = time(hm_rdma_reduce3_fp32, out.data());
        } else {
            candidate = time(hm_rdma_reduce3_fp32, out.data());
            baseline = time(scalar, ref.data());
        }
        bool correct = std::memcmp(ref.data(), out.data(), n * sizeof(float)) == 0;
        if (run < 0) {
            if (!correct) return false;
            continue;
        }
        scalar_us.push_back(baseline);
        reduce_us.push_back(candidate);
        std::printf("{\"elements\":%zu,\"run\":%d,\"scalar_us\":%.4f,\"reduce_us\":%.4f,"
                    "\"correct\":%s}\n",
                    n, run, baseline, candidate, correct ? "true" : "false");
        if (!correct) return false;
    }
    std::printf("{\"summary\":true,\"elements\":%zu,\"runs\":%d,\"scalar_median_us\":%.4f,"
                "\"scalar_min_us\":%.4f,\"scalar_max_us\":%.4f,\"reduce_median_us\":%.4f,"
                "\"reduce_min_us\":%.4f,\"reduce_max_us\":%.4f,\"correct\":true}\n",
                n, kRuns, median(scalar_us),
                *std::min_element(scalar_us.begin(), scalar_us.end()),
                *std::max_element(scalar_us.begin(), scalar_us.end()), median(reduce_us),
                *std::min_element(reduce_us.begin(), reduce_us.end()),
                *std::max_element(reduce_us.begin(), reduce_us.end()));
    return true;
}

}  // namespace

int main() {
    return measure(6 * 5120, 256) && measure(48 * 5120, 256) &&
                   measure(64 * 5120, 256) && measure(2048 * 5120, 1)
               ? 0
               : 1;
}
