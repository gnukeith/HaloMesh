// L3 single-core host timing (overhead only; not an end-to-end speed claim).
#include "common.hpp"
#include "funcs.inc"

using MergeFn = void (*)(const uint32_t *, const float *, uint32_t, uint32_t, uint32_t,
                         uint32_t *, float *, bool);

static void fill_bench(std::vector<U> &ids, std::vector<float> &vals, U rows, U k, bool sub) {
    const size_t n = size_t(3u) * rows * k;
    ids.resize(n);
    vals.resize(n);
    for (size_t i = 0; i < n; ++i) {
        ids[i] = U((i * 2654435761u) % 0x7fffffff);
        if (sub) {
            vals[i] = val((i & 1u) ? 0x00000001u : 0x80000001u);
        } else {
            const U r = 0x3f000000u | U((i * 2246822519u) & 0x00ffffffu);
            vals[i] = val(r);
        }
    }
}

__attribute__((noinline)) static double bench_one(MergeFn fn, const U *ids, const float *vals,
                                                  U rows, U k, U w, bool ordered, int reps,
                                                  uint64_t *sink) {
    std::vector<U> oi(size_t(rows) * w, 0xdeadbeefu);
    std::vector<float> ov(size_t(rows) * w, -1.0f);
    for (int i = 0; i < 2; ++i) fn(ids, vals, rows, k, w, oi.data(), ov.data(), ordered);
    uint64_t acc = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) {
        fn(ids, vals, rows, k, w, oi.data(), ov.data(), ordered);
        acc ^= oi[0] ^ uint64_t(raw(ov[0]));
    }
    const auto t1 = std::chrono::steady_clock::now();
    *sink ^= acc;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() /
           double(reps);
}

static double median(std::vector<double> x) {
    std::sort(x.begin(), x.end());
    return x[x.size() / 2];
}

static void run_shape(const char *label, U rows, U k, U w, bool ordered, bool sub, int reps) {
    std::vector<U> ids;
    std::vector<float> vals;
    fill_bench(ids, vals, rows, k, sub);
    const MergeFn fns[3] = {base_ref::dspine2_merge_topk, y16::dspine2_merge_topk,
                            d166::dspine2_merge_topk};
    double t[3][5];
    uint64_t sink = 0;
    for (int round = 0; round < 5; ++round) {
        for (int j = 0; j < 3; ++j) {
            const int idx = (round & 1) ? (2 - j) : j;
            t[idx][round] = bench_one(fns[idx], ids.data(), vals.data(), rows, k, w, ordered,
                                      reps, &sink);
        }
    }
    double m[3];
    for (int j = 0; j < 3; ++j) {
        std::vector<double> v(t[j], t[j] + 5);
        m[j] = median(v);
    }
    std::printf("%-18s rows=%3u k=%4u w=%4u ordered=%u base_ns=%.0f y16_ns=%.0f "
                "d166_ns=%.0f d166/base=%.3f d166/y16=%.3f\n",
                label, rows, k, w, int(ordered), m[0], m[1], m[2], m[2] / m[0],
                m[2] / m[1]);
}

int main() {
    run_shape("unordered", 1, 1024, 1024, false, false, 200);
    run_shape("unordered", 8, 1024, 1024, false, false, 100);
    run_shape("unordered", 64, 1024, 1024, false, false, 20);
    run_shape("unordered", 128, 1024, 1024, false, false, 8);
    run_shape("ordered", 1, 16, 16, true, false, 500);
    run_shape("ordered", 8, 16, 16, true, false, 200);
    run_shape("ordered", 16, 16, 16, true, false, 100);
    run_shape("ordered", 112, 16, 16, true, false, 20);
    run_shape("subnormal", 8, 1024, 1024, false, true, 20);
    return 0;
}
