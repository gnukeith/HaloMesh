#pragma once

#include "halomesh_transport.h"
#include "cpu_affinity.hpp"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <exception>
#include <thread>
#include <type_traits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace {

inline float widen(float value) { return value; }
inline float widen(uint16_t value) { return hm_rdma_bf16_to_f32(value); }

// Addition may commute even without fast-math. Preserve the first NaN payload
// when both operands are NaNs, including an invalid sum from the first add.
inline float rank_add(float a, float b) {
    return a != a ? a + a : a + b;
}

template <typename In, typename Out>
void scalar_reduce(const In *a, const In *b, const In *c, Out *out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float s = rank_add(rank_add(widen(a[i]), widen(b[i])), widen(c[i]));
        if constexpr (std::is_same_v<Out, float>) out[i] = s;
        else out[i] = hm_rdma_f32_to_bf16_rne(s);
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define HM_AVX512 __attribute__((target("avx512f,avx512bw")))

HM_AVX512 inline __m512 load16(const float *p) {
    return _mm512_loadu_ps(p);
}

HM_AVX512 inline __m512 load16(const uint16_t *p) {
    __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
    __m512i wide = _mm512_maskz_cvtepu16_epi32(0xffff, packed);
    return _mm512_castsi512_ps(_mm512_maskz_slli_epi32(0xffff, wide, 16));
}

HM_AVX512 inline __m512 rank_add(__m512 a, __m512 b) {
    // Pin instruction operand order for NaN priority. _mm512_add_ps can swap it.
    __m512 result;
    asm("vaddps {%2, %1, %0|%0, %1, %2}" : "=v"(result) : "v"(a), "vm"(b));
    return result;
}

HM_AVX512 inline __m256i pack_rne(__m512 value) {
    __m512i bits = _mm512_castps_si512(value);
    __m512i top = _mm512_maskz_srli_epi32(0xffff, bits, 16);
    __m512i lsb = _mm512_and_si512(top, _mm512_set1_epi32(1));
    __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7fff), lsb);
    __m512i rounded = _mm512_maskz_srli_epi32(0xffff, _mm512_add_epi32(bits, bias), 16);
    __m512i mag = _mm512_and_si512(bits, _mm512_set1_epi32(0x7fffffff));
    __mmask16 nan = _mm512_cmp_epu32_mask(mag, _mm512_set1_epi32(0x7f800000), _MM_CMPINT_GT);
    __m512i quiet = _mm512_or_si512(top, _mm512_set1_epi32(0x40));
    return _mm512_maskz_cvtepi32_epi16(0xffff, _mm512_mask_mov_epi32(rounded, nan, quiet));
}

template <typename In, typename Out, bool stream = false>
HM_AVX512 void vector_reduce(const In *a, const In *b, const In *c, Out *out, size_t n) {
    size_t i = 0;
    if constexpr (stream) {
        // Only full aligned cache lines may use non-temporal stores.
        i = std::min(n, (-reinterpret_cast<uintptr_t>(out) & 63) / sizeof(Out));
        scalar_reduce(a, b, c, out, i);
    }
    const size_t end = i + ((n - i) & ~size_t(15));
    for (; i < end; i += 16) {
        __m512 s = rank_add(rank_add(load16(a + i), load16(b + i)), load16(c + i));
        if constexpr (stream) {
            _mm512_stream_ps(out + i, s);
        } else if constexpr (std::is_same_v<Out, float>) {
            _mm512_storeu_ps(out + i, s);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i), pack_rne(s));
        }
    }
    if (i != n) scalar_reduce(a + i, b + i, c + i, out + i, n - i);
    // Drain this core's writes before publishing completion to the sender.
    if constexpr (stream) _mm_sfence();
}
#undef HM_AVX512
#endif

// One synchronous job at a time. A concurrent engine can still reduce locally
// without queuing behind another caller or sharing its stack-owned arguments.
class ReductionPool {
    // The submitting thread computes the last slice.
    static constexpr unsigned kWorkers = 7;
    static constexpr unsigned kSmallWorkers = 4;
    // Workers spin briefly before blocking; back-to-back collectives then skip
    // the futex wakeup cost that dominates 1 MiB shards.
    static constexpr uint32_t kWorkerSpin = 4000;
    std::thread workers[kWorkers];
    unsigned count = 0;
    unsigned limit = kWorkers;
    std::mutex mutex;
    std::condition_variable ready, extra_ready;
    bool job_active = false;
    unsigned sleeper_small = 0;
    unsigned sleeper_extra = 0;
    std::fenv_t env{};
    void (*run)(const void *, size_t, size_t) = nullptr;
    const void *job = nullptr;
    size_t chunk = 0;
    std::atomic<uint64_t> epoch{0};
    std::atomic<unsigned> pending{0};
    std::atomic<unsigned> active{0};
    std::atomic<bool> stop_flag{false};

    static void pause() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        _mm_pause();
#endif
    }

    void worker(unsigned id, uint64_t start_epoch) {
        hm_affinity::apply_reducer_worker_affinity(id);
        uint64_t seen = start_epoch;
        auto &wake = id < kSmallWorkers ? ready : extra_ready;
        for (;;) {
            bool dispatched = false;
            for (uint32_t spin = 0; spin < kWorkerSpin; ++spin) {
                if (stop_flag.load(std::memory_order_acquire)) return;
                uint64_t cur = epoch.load(std::memory_order_acquire);
                if (cur != seen && id < active.load(std::memory_order_relaxed)) {
                    seen = cur;
                    dispatched = true;
                    break;
                }
                pause();
            }
            if (!dispatched) {
                std::unique_lock<std::mutex> lock(mutex);
                unsigned &sleepers =
                    id < kSmallWorkers ? sleeper_small : sleeper_extra;
                ++sleepers;
                wake.wait(lock, [&] {
                    return stop_flag.load(std::memory_order_acquire) ||
                           (id < active.load(std::memory_order_relaxed) &&
                            epoch.load(std::memory_order_relaxed) != seen);
                });
                --sleepers;
                if (stop_flag.load(std::memory_order_acquire)) return;
                seen = epoch.load(std::memory_order_relaxed);
                lock.unlock();
            }
            std::fesetenv(&env);
            run(job, id * chunk, chunk);
            pending.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    // Do not start the extra helpers for a decode-only process.
    void start_workers(unsigned target) {
        try {
            const uint64_t current = epoch.load(std::memory_order_relaxed);
            for (; count < target; ++count) {
                workers[count] =
                    std::thread(&ReductionPool::worker, this, count, current);
            }
        } catch (const std::exception &e) {
            limit = count;
            std::fprintf(stderr, "halomesh: started %u reduction workers: %s\n", count, e.what());
        }
    }

public:
    ~ReductionPool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop_flag.store(true, std::memory_order_release);
        }
        ready.notify_all();
        extra_ready.notify_all();
        for (unsigned i = 0; i < count; ++i) workers[i].join();
    }

    template <typename Fn>
    void split(size_t n, bool large, const Fn &fn) {
        std::unique_lock<std::mutex> lock(mutex);
        const unsigned target = std::min(limit, large ? kWorkers : kSmallWorkers);
        if (!job_active && count < target) start_workers(target);
        if (job_active || !count) {
            lock.unlock();
            fn(0, n);
            return;
        }
        std::fegetenv(&env);
        job = &fn;
        run = [](const void *ptr, size_t start, size_t len) {
            (*static_cast<const Fn *>(ptr))(start, len);
        };
        const unsigned act = std::min(count, target);
        active.store(act, std::memory_order_relaxed);
        // The caller can start immediately. Give it a head start on medium
        // jobs to cover the time the other cores spend waking up.
        const size_t extra = large ? 0 : 16384;
        const size_t usable = n > extra ? n - extra : n;
        chunk = (usable / (act + 1)) & ~size_t(31);
        pending.store(act, std::memory_order_relaxed);
        job_active = true;
        const bool wake_small = sleeper_small != 0;
        const bool wake_extra = act > kSmallWorkers && sleeper_extra != 0;
        epoch.fetch_add(1, std::memory_order_release);
        lock.unlock();
        if (wake_small) ready.notify_all();
        if (wake_extra) extra_ready.notify_all();
        fn(act * chunk, n - act * chunk);
        while (pending.load(std::memory_order_acquire) != 0) {
            pause();
        }
        lock.lock();
        job_active = false;
    }
};

ReductionPool &reduction_pool() {
    static ReductionPool pool;
    return pool;
}

template <typename In, typename Out>
void reduce3(const In *a, const In *b, const In *c, Out *out, size_t n) noexcept {
    auto reduce = scalar_reduce<In, Out>;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
        reduce = vector_reduce<In, Out>;
        // At 128 MiB of FP32 inputs plus output, avoid reading the destination
        // into cache just to overwrite it. Smaller shards keep cached stores.
        if constexpr (std::is_same_v<In, float> && std::is_same_v<Out, float>) {
            if (n >= (32u << 20) / sizeof(float)) reduce = vector_reduce<In, Out, true>;
        }
    }
#endif
    // M=6 (30,720 elements) is faster single-threaded; M>=7 amortizes the
    // worker wakeup and wins by splitting the slice across cores.
    if (n < 32768) {
        reduce(a, b, c, out, n);
        return;
    }
    const bool large = n >= (1u << 20) / sizeof(In);
    reduction_pool().split(n, large, [&](size_t i, size_t len) {
        reduce(a + i, b + i, c + i, out + i, len);
    });
}

// Canonical rank-major reduction over one contiguous typed byte span. Each
// element is independent, so callers may reduce 64-byte-aligned chunks in any
// completion order and get byte-identical output to one full-span pass.
// Pointers must be element-aligned and bytes a multiple of the element width.
inline void reduce3_span(const void *p0, const void *p1, const void *p2,
                         void *out, size_t bytes, bool input_bf16,
                         bool output_bf16) noexcept {
    const uint8_t *a = static_cast<const uint8_t *>(p0);
    const uint8_t *b = static_cast<const uint8_t *>(p1);
    const uint8_t *c = static_cast<const uint8_t *>(p2);
    if (input_bf16) {
        const auto *x = reinterpret_cast<const uint16_t *>(a);
        const auto *y = reinterpret_cast<const uint16_t *>(b);
        const auto *z = reinterpret_cast<const uint16_t *>(c);
        if (output_bf16) {
            reduce3(x, y, z, reinterpret_cast<uint16_t *>(out), bytes / 2);
        } else {
            reduce3(x, y, z, reinterpret_cast<float *>(out), bytes / 2);
        }
    } else {
        const auto *x = reinterpret_cast<const float *>(a);
        const auto *y = reinterpret_cast<const float *>(b);
        const auto *z = reinterpret_cast<const float *>(c);
        if (output_bf16) {
            reduce3(x, y, z, reinterpret_cast<uint16_t *>(out), bytes / 4);
        } else {
            reduce3(x, y, z, reinterpret_cast<float *>(out), bytes / 4);
        }
    }
}

}  // namespace
