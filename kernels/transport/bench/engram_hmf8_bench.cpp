// Noise-controlled single-thread CPU microbenchmark for flat HMF8-Engram (HME8)
// row decode & 8-column gather on synthetic Engram-like rows.
// Reports median, p95, min, max us/row (scalar vs AVX-512) and verifies 100%
// bit-exact output on every measured run. Zero real weight file access.

#include "halomesh_engram_hmf8.h"

#include <time.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next()); }
};

uint64_t mono_ns() {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(ts.tv_nsec);
}

/* Generates synthetic rows matching A5 measured Engram entropy (H(exp) ~ 2.59,
 * top-4 scales 99.99% coverage). Zero real weight access. */
void gen_synthetic_rows(uint64_t count, bool uniform_exp, std::vector<uint8_t> &out) {
    /* Skewed weights match A5 measured H(exp) ~ 2.59 bits (~216.6 B/row payload). */
    static constexpr uint16_t kExpWeights[16] = {
        1, 1, 2, 7, 28, 95, 215, 280, 210, 90, 28, 7, 2, 1, 1, 1
    };
    uint32_t cdf[16];
    uint32_t total = 0;
    for (uint32_t i = 0; i < 16u; ++i) {
        total += kExpWeights[i];
        cdf[i] = total;
    }
    static constexpr uint8_t kScales[4] = {120, 119, 121, 118};

    SplitMix64 rng(uniform_exp ? 0x20261225FFULL : 0x20261225A5ULL);
    out.assign(static_cast<size_t>(count) * HM_ENGRAM_ROW_SLOT_BYTES, 0u);
    for (uint64_t r = 0; r < count; ++r) {
        uint8_t *rp = out.data() + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES;
        for (uint32_t i = 0; i < HM_ENGRAM_WEIGHT_BYTES; ++i) {
            uint8_t e = 0;
            if (uniform_exp) {
                e = static_cast<uint8_t>(rng.next_u32() & 0x0Fu);
            } else {
                const uint32_t v = rng.next_u32() % total;
                while (e < 15u && v >= cdf[e]) ++e;
            }
            const uint8_t sign = static_cast<uint8_t>(rng.next_u32() & 1u);
            const uint8_t mant = static_cast<uint8_t>(rng.next_u32() & 7u);
            rp[i] = static_cast<uint8_t>((sign << 7u) | (e << 3u) | mant);
        }
        for (uint32_t j = 0; j < HM_ENGRAM_SCALE_BYTES; ++j) {
            const uint32_t p = rng.next_u32() % 100000u;
            if (p < 46000u) rp[HM_ENGRAM_WEIGHT_BYTES + j] = kScales[0];
            else if (p < 79000u) rp[HM_ENGRAM_WEIGHT_BYTES + j] = kScales[1];
            else if (p < 95000u) rp[HM_ENGRAM_WEIGHT_BYTES + j] = kScales[2];
            else if (p < 99995u) rp[HM_ENGRAM_WEIGHT_BYTES + j] = kScales[3];
            else rp[HM_ENGRAM_WEIGHT_BYTES + j] = 117u;
        }
    }
}

struct BenchSummary {
    double min_us = 0.0;
    double median_us = 0.0;
    double p95_us = 0.0;
    double max_us = 0.0;
    bool correct = false;
};

BenchSummary summarize(std::vector<double> samples, bool correct) {
    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    BenchSummary s{};
    s.min_us = samples.front();
    s.median_us = samples[n / 2u];
    s.p95_us = samples[(n * 95u) / 100u];
    s.max_us = samples.back();
    s.correct = correct;
    return s;
}

}  // namespace

int main(int argc, char **argv) {
    uint64_t n_rows = 16384u;
    uint32_t iters = 15u;
    uint32_t warmup = 3u;
    double gate_us = 0.50;
    bool uniform_mode = false;
    if (argc >= 2) n_rows = static_cast<uint64_t>(std::strtoull(argv[1], nullptr, 10));
    if (argc >= 3) iters = static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10));
    if (argc >= 4 && std::strcmp(argv[3], "--uniform") == 0) uniform_mode = true;
    if (n_rows < 64u) n_rows = 64u;
    if (iters < 5u) iters = 5u;

    std::vector<uint8_t> raw_rows;
    gen_synthetic_rows(n_rows, uniform_mode, raw_rows);

    /* Build table + pre-encoded rows for direct row-decode benchmark. */
    uint64_t exp_hist[16] = {};
    uint64_t scale_hist[256] = {};
    for (uint64_t r = 0; r < n_rows; ++r) {
        const uint8_t *rp = raw_rows.data() + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES;
        for (uint32_t i = 0; i < HM_ENGRAM_WEIGHT_BYTES; ++i) ++exp_hist[(rp[i] >> 3u) & 0x0Fu];
        for (uint32_t j = 0; j < HM_ENGRAM_SCALE_BYTES; ++j) ++scale_hist[rp[HM_ENGRAM_WEIGHT_BYTES + j]];
    }
    hm_engram_hmf8_table_t tbl{};
    if (hm_engram_hmf8_build_table(exp_hist, scale_hist, &tbl) != HM_TRANSPORT_OK) {
        std::fprintf(stderr, "build_table failed\n");
        return 1;
    }

    std::vector<uint8_t> packed;
    packed.reserve(static_cast<size_t>(n_rows) * 224u);
    std::vector<size_t> offs(static_cast<size_t>(n_rows + 1u), 0u);
    uint8_t tmp[HM_ENGRAM_HMF8_MAX_ROW_BYTES];
    for (uint64_t r = 0; r < n_rows; ++r) {
        size_t len = 0;
        const uint8_t *rp = raw_rows.data() + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES;
        if (hm_engram_hmf8_encode_row(&tbl, rp, tmp, sizeof(tmp), &len) != HM_TRANSPORT_OK) {
            std::fprintf(stderr, "encode_row failed\n");
            return 1;
        }
        packed.insert(packed.end(), tmp, tmp + len);
        offs[static_cast<size_t>(r + 1u)] = packed.size();
    }

    /* Random access permutation so benchmark reflects realistic hash-lookup access. */
    SplitMix64 perm_rng(0x51515151ULL);
    std::vector<uint64_t> order(static_cast<size_t>(n_rows));
    for (uint64_t i = 0; i < n_rows; ++i) order[static_cast<size_t>(i)] = i;
    for (uint64_t i = n_rows - 1u; i > 0u; --i) {
        const uint64_t j = perm_rng.next() % (i + 1u);
        std::swap(order[static_cast<size_t>(i)], order[static_cast<size_t>(j)]);
    }

    std::vector<uint8_t> out_buf(static_cast<size_t>(n_rows) * HM_ENGRAM_ROW_SLOT_BYTES, 0u);
    auto run_row_bench = [&](auto decode_fn) -> BenchSummary {
        std::vector<double> samples;
        samples.reserve(iters);
        bool all_exact = true;
        for (uint32_t run = 0; run < warmup + iters; ++run) {
            const uint64_t t0 = mono_ns();
            for (uint64_t k = 0; k < n_rows; ++k) {
                const uint64_t r = order[static_cast<size_t>(k)];
                const size_t o0 = offs[static_cast<size_t>(r)];
                const size_t o1 = offs[static_cast<size_t>(r + 1u)];
                uint8_t *dst = out_buf.data() + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES;
                if (decode_fn(&tbl, packed.data() + o0, o1 - o0, dst) != HM_TRANSPORT_OK) {
                    all_exact = false;
                }
            }
            const uint64_t t1 = mono_ns();
            if (std::memcmp(out_buf.data(), raw_rows.data(), raw_rows.size()) != 0) {
                all_exact = false;
            }
            if (run >= warmup) {
                const double us_per_row =
                    static_cast<double>(t1 - t0) / 1000.0 / static_cast<double>(n_rows);
                samples.push_back(us_per_row);
            }
        }
        return summarize(std::move(samples), all_exact);
    };

    const BenchSummary scalar_s = run_row_bench(hm_engram_hmf8_decode_row_scalar);
    const BenchSummary avx_s = run_row_bench(hm_engram_hmf8_decode_row_avx512);

    /* Benchmark full O(1) arena lookup for stride=1 and stride=8. */
    auto run_arena_bench = [&](uint32_t stride, hm_engram_hmf8_arena_stats_t &st_out) -> BenchSummary {
        hm_engram_hmf8_arena_config_t cfg{};
        cfg.layer_idx = 0u;
        cfg.rank = 0u;
        cfg.ngram_idx = 0u;
        cfg.offset_stride = stride;
        cfg.local_row_start = 0u;
        cfg.row_count = n_rows;
        hm_engram_hmf8_arena_t *arena = nullptr;
        if (hm_engram_hmf8_arena_build_from_rows(&cfg, raw_rows.data(), &arena) != HM_TRANSPORT_OK) {
            return BenchSummary{};
        }
        hm_engram_hmf8_arena_stats(arena, &st_out);
        std::vector<double> samples;
        samples.reserve(iters);
        bool all_exact = true;
        for (uint32_t run = 0; run < warmup + iters; ++run) {
            const uint64_t t0 = mono_ns();
            for (uint64_t k = 0; k < n_rows; ++k) {
                const uint64_t r = order[static_cast<size_t>(k)];
                uint8_t *dst = out_buf.data() + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES;
                int hit = 0;
                if (hm_engram_hmf8_arena_lookup(arena, r, dst, &hit) != HM_TRANSPORT_OK || hit != 1) {
                    all_exact = false;
                }
            }
            const uint64_t t1 = mono_ns();
            if (std::memcmp(out_buf.data(), raw_rows.data(), raw_rows.size()) != 0) {
                all_exact = false;
            }
            if (run >= warmup) {
                samples.push_back(static_cast<double>(t1 - t0) / 1000.0 /
                                  static_cast<double>(n_rows));
            }
        }
        hm_engram_hmf8_arena_destroy(arena);
        return summarize(std::move(samples), all_exact);
    };

    hm_engram_hmf8_arena_stats_t st1{}, st8{};
    const BenchSummary arena1 = run_arena_bench(1u, st1);
    const BenchSummary arena8 = run_arena_bench(8u, st8);

    const double mean_payload_b = static_cast<double>(packed.size()) / static_cast<double>(n_rows);
    std::printf(
        "{\"synthetic_rows\": %llu, \"measured_runs\": %u, \"warmup\": %u, \"avx512\": %d, "
        "\"mean_payload_bytes\": %.3f, \"gate_us_per_row\": %.2f}\n",
        static_cast<unsigned long long>(n_rows), iters, warmup, hm_engram_hmf8_has_avx512(),
        mean_payload_b, gate_us);
    std::printf(
        "{\"path\": \"row_scalar\", \"median_us_row\": %.4f, \"p95_us_row\": %.4f, "
        "\"min_us_row\": %.4f, \"max_us_row\": %.4f, \"us_per_8col\": %.4f, \"correct\": %s}\n",
        scalar_s.median_us, scalar_s.p95_us, scalar_s.min_us, scalar_s.max_us,
        scalar_s.median_us * 8.0, scalar_s.correct ? "true" : "false");
    std::printf(
        "{\"path\": \"row_avx512\", \"median_us_row\": %.4f, \"p95_us_row\": %.4f, "
        "\"min_us_row\": %.4f, \"max_us_row\": %.4f, \"us_per_8col\": %.4f, "
        "\"speedup_vs_scalar\": %.2f, \"correct\": %s}\n",
        avx_s.median_us, avx_s.p95_us, avx_s.min_us, avx_s.max_us, avx_s.median_us * 8.0,
        scalar_s.median_us / avx_s.median_us, avx_s.correct ? "true" : "false");
    std::printf(
        "{\"path\": \"arena_stride1\", \"mean_total_bytes_row\": %.3f, "
        "\"median_us_row\": %.4f, \"p95_us_row\": %.4f, \"us_per_8col\": %.4f, \"correct\": %s}\n",
        st1.mean_row_bytes, arena1.median_us, arena1.p95_us, arena1.median_us * 8.0,
        arena1.correct ? "true" : "false");
    std::printf(
        "{\"path\": \"arena_stride8\", \"mean_total_bytes_row\": %.3f, "
        "\"median_us_row\": %.4f, \"p95_us_row\": %.4f, \"us_per_8col\": %.4f, \"correct\": %s}\n",
        st8.mean_row_bytes, arena8.median_us, arena8.p95_us, arena8.median_us * 8.0,
        arena8.correct ? "true" : "false");

    const bool pass = scalar_s.correct && avx_s.correct && arena1.correct && arena8.correct &&
                      avx_s.median_us < gate_us && arena1.median_us < gate_us &&
                      arena8.median_us < gate_us;
    std::printf("GATE_VERDICT=%s (avx512=%.4f us/row, arena_s1=%.4f us/row, arena_s8=%.4f us/row < %.2f us/row)\n",
                pass ? "PASS" : "FAIL", avx_s.median_us, arena1.median_us, arena8.median_us, gate_us);
    return pass ? 0 : 1;
}
