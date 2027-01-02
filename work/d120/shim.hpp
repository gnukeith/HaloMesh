#pragma once
// CPU host emulation for q05 production lines (single CTA at a time, real threads).
#include <atomic>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <malloc.h>
#include <mutex>
#include <pthread.h>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>
#include "formats.hpp"
#include "grouped.hpp"
#include "selection.hpp"

namespace hm::bench { enum class Panel { padded, compact_bk128, compact_bk64 }; }

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(x)
#define __builtin_amdgcn_sched_barrier(x) ((void)0)
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32 wmma_bf16
#define __syncthreads() sync_lds()
#define __builtin_rintf(x) rintf(x)

namespace hm {
using std::isfinite;
using Acc = std::array<float, 8>;
struct uint4 { uint32_t x, y, z, w; };
struct float4 { float x, y, z, w; };
struct TwoWords { uint32_t x, y; };
struct Strip { uint16_t v[8]{}; };
using Eight = Strip;
struct Fragment { uint16_t v[16]{}; };

struct Shadow {
    uint64_t wb[4]{}, rb[4]{};
    uint32_t wgen = 0, rgen = 0;
};
inline std::mutex sh_mu;
inline uint64_t g_hazards = 0;
inline std::atomic<uint32_t> g_epoch{1};
inline std::unordered_map<uintptr_t, Shadow> sh_map;

inline void shadow_touch(uintptr_t key, bool write, unsigned tid) {
    uint32_t gen = g_epoch.load(std::memory_order_relaxed);
    unsigned w = tid / 64, bit = tid % 64;
    uint64_t mask = 1ull << bit;
    std::lock_guard<std::mutex> lk(sh_mu);
    Shadow &s = sh_map[key];
    if (write) {
        if (s.rgen == gen)
            for (unsigned k = 0; k < 4; ++k)
                if (s.rb[k] & ~(k == w ? mask : 0ull)) { ++g_hazards; break; }
        if (s.wgen != gen) { s.wgen = gen; std::fill(s.wb, s.wb + 4, 0); }
        s.wb[w] |= mask;
    } else {
        if (s.wgen == gen)
            for (unsigned k = 0; k < 4; ++k)
                if (s.wb[k] & ~(k == w ? mask : 0ull)) { ++g_hazards; break; }
        if (s.rgen != gen) { s.rgen = gen; std::fill(s.rb, s.rb + 4, 0); }
        s.rb[w] |= mask;
    }
}

struct Dim3 { unsigned x = 0, y = 0, z = 1; };
inline thread_local Dim3 threadIdx;
inline thread_local Dim3 blockIdx, gridDim;

template <unsigned Rows> struct BfTile {
    Strip strip[4][Rows];
    void put_strip(unsigned r, unsigned j, Strip v) {
        auto &dst = strip[j][strip_row(r, j)];
        shadow_touch(uintptr_t(&dst), true, threadIdx.x);
        dst = v;
    }
    Strip get_strip(unsigned r, unsigned j) const {
        auto &src = strip[j][strip_row(r, j)];
        shadow_touch(uintptr_t(&src), false, threadIdx.x);
        return src;
    }
    void put(unsigned r, unsigned half, Fragment f) {
        Strip a{}, b{};
        for (int i = 0; i < 8; ++i) { a.v[i] = f.v[i]; b.v[i] = f.v[i + 8]; }
        put_strip(r, 2 * half, a);
        put_strip(r, 2 * half + 1, b);
    }
    Fragment get(unsigned r, unsigned half) const {
        Strip a = get_strip(r, 2 * half), b = get_strip(r, 2 * half + 1);
        Fragment f{};
        for (int i = 0; i < 8; ++i) { f.v[i] = a.v[i]; f.v[i + 8] = b.v[i]; }
        return f;
    }
};

inline std::atomic<unsigned long> g_barriers{0};

struct CBarrier {
    unsigned n, count = 0, gen = 0;
    bool stat;
    std::mutex mu;
    std::condition_variable cv;
    CBarrier(unsigned n_, bool stat_) : n(n_), stat(stat_) {}
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        unsigned g = gen;
        if (++count == n) {
            count = 0;
            ++gen;
            g_epoch.fetch_add(1, std::memory_order_relaxed);
            if (stat) g_barriers.fetch_add(1, std::memory_order_relaxed);
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return gen != g; });
        }
    }
};
inline CBarrier *g_bar = nullptr;
inline void sync_lds() {
    if (!g_bar) std::abort();
    g_bar->wait();
}
inline std::array<float, 8> wmma_bf16(const Fragment &x, const Fragment &w, const Acc &acc) {
    Acc r = acc;
    for (int i = 0; i < 8; ++i) {
        float p = 0.f;
        for (int j = 0; j < 16; ++j)
            p = fmaf(expand(x.v[j]), expand(w.v[(j + 3 * i) & 15]), p);
        r[i] = r[i] + p;
    }
    return r;
}
inline unsigned atomicExch(unsigned *p, unsigned v) { return __atomic_exchange_n(p, v, __ATOMIC_RELAXED); }
inline unsigned atomicOr(unsigned *p, unsigned v) { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
inline unsigned atomicAdd(unsigned *p, unsigned v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
inline void reject(uint32_t *err, hm_status_t code = HM_NONFINITE) {
    uint32_t expected = 0;
    __atomic_compare_exchange_n(err, &expected, uint32_t(code), false, __ATOMIC_RELAXED,
                                __ATOMIC_RELAXED);
}

// hooks
inline std::vector<uint32_t> *g_store_counts = nullptr;
inline std::vector<uint32_t> *g_mid_counts = nullptr;
inline std::vector<uint32_t> *g_scale_counts = nullptr;
inline uint64_t g_fetches = 0;
inline int trace_mid(size_t i) {
    if (g_mid_counts && i < g_mid_counts->size()) ++(*g_mid_counts)[i];
    return 0;
}
inline int trace_mid_scale(size_t i) {
    if (g_scale_counts && i < g_scale_counts->size()) ++(*g_scale_counts)[i];
    return 0;
}

template <class T> inline T load(const void *p) {
    T v;
    __builtin_memcpy(&v, p, sizeof(T));
    return v;
}
inline void store(void *y, hm_dtype_t type, size_t i, float v, uint32_t *err) {
    if (!isfinite(v)) reject(err);
    if (type == HM_FP32) static_cast<float *>(y)[i] = v;
    else {
        uint16_t b = bf16(v);
        if ((b & 0x7f80) == 0x7f80) reject(err);
        static_cast<hm_bf16 *>(y)[i] = b;
    }
    if (g_store_counts && i < g_store_counts->size()) ++(*g_store_counts)[i];
}

inline std::array<std::unique_ptr<CBarrier>, 16> wave_bars;
inline float wave_buf[16][16];
inline void init_wave_bars() {
    for (auto &b : wave_bars) b = std::make_unique<CBarrier>(16, false);
}
template <unsigned Width> inline float maximum(float v) {
    static_assert(Width == 16);
    unsigned w = threadIdx.x / 32, slot = threadIdx.x % 32;
    unsigned hi = (slot < 16) ? 0 : 1, lane = slot % 16, idx = w * 2 + hi;
    wave_buf[idx][lane] = v;
    wave_bars[idx]->wait();
    float m = wave_buf[idx][0];
    for (unsigned i = 1; i < 16; ++i) m = fmaxf(m, wave_buf[idx][i]);
    wave_bars[idx]->wait();
    return m;
}
inline unsigned scan_buf[16][32];
template <bool Suffix> inline unsigned scan_wave(unsigned value, unsigned lane) {
    unsigned w = threadIdx.x / 32;
    scan_buf[w][lane] = value;
    sync_lds();
    unsigned sum = 0;
    for (unsigned i = 0; i <= lane; ++i) sum += scan_buf[w][i];
    return sum;
}

// decode_weight shim: exact call shapes, deterministic finite bf16 fragments.
inline uint16_t byte_code(unsigned nib) {
    static const float tab[16] = {-2, -1.5f, -1, -.5f, -.25f, 0, .25f, .5f,
                                  1, 1.5f, 2, 2.5f, 3, 3.5f, 4, 5};
    return bf16(tab[nib & 15]);
}
template <bool EightBit, bool IntegerDot = false>
inline Fragment decode_weight(std::conditional_t<EightBit, uint4, TwoWords> p, unsigned *err) {
    Fragment f{};
    if constexpr (!EightBit) {
        unsigned w[2] = {p.x, p.y};
        for (int i = 0; i < 16; ++i) {
            unsigned nib = (w[i / 8] >> (4 * (i % 8))) & 15;
            f.v[i] = byte_code(nib);
        }
    } else {
        if ((p.x & 0x7f7f7f7fu) == 0x7f7f7f7fu || (p.y & 0x7f7f7f7fu) == 0x7f7f7f7fu ||
            (p.z & 0x7f7f7f7fu) == 0x7f7f7f7fu || (p.w & 0x7f7f7f7fu) == 0x7f7f7f7fu)
            reject(err);
        unsigned w[4] = {p.x, p.y, p.z, p.w};
        for (int i = 0; i < 16; ++i) {
            unsigned nib = (w[i / 4] >> (8 * (i % 4))) & 15;
            f.v[i] = byte_code(nib);
        }
    }
    (void)err;
    return f;
}
inline bool valid_matrix(hm_weights w) { return w.data && w.scales; }
inline bool valid_expert(const hm_expert &w) {
    return valid_matrix(w.w1) && valid_matrix(w.w3) && valid_matrix(w.w2);
}
template <bool Shared = false>
inline const auto &expert(const auto &p, unsigned id) {
    if constexpr (!Shared && requires { p.routed; }) return p.routed[id];
    else return p.expert[id];
}
inline float finish_hidden(float gate, float up, float route, unsigned *err) {
    if (!isfinite(expand(bf16(gate))) || !isfinite(expand(bf16(up)))) reject(err);
    return expand(bf16(projected_swiglu(gate, up) * route));
}
} // namespace hm

// One thread group runs the whole grid; a block barrier retires LDS/shadow epoch.
template <class F>
void run_grid(unsigned nthr, unsigned gridx, unsigned gridy, F fn) {
    hm::g_epoch.fetch_add(1, std::memory_order_relaxed);
    hm::CBarrier cta(nthr, true), blk(nthr, false);
    hm::g_bar = &cta;
    struct Arg { unsigned i, gx, gy; F *fn; hm::CBarrier *blk; };
    std::vector<pthread_t> th(nthr);
    std::vector<Arg> args(nthr);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 96 * 1024);
    auto body = [](void *p) -> void * {
        Arg *a = static_cast<Arg *>(p);
        hm::threadIdx.x = a->i;
        hm::threadIdx.y = hm::threadIdx.z = 0;
        hm::gridDim.x = a->gx;
        hm::gridDim.y = a->gy;
        hm::gridDim.z = 1;
        unsigned blocks = a->gx * a->gy;
        for (unsigned b = 0; b < blocks; ++b) {
            hm::blockIdx.x = b % a->gx;
            hm::blockIdx.y = b / a->gx;
            hm::blockIdx.z = 0;
            a->blk->wait();
            (*a->fn)();
        }
        return nullptr;
    };
    for (unsigned i = 0; i < nthr; ++i) {
        args[i] = {i, gridx, gridy, &fn, &blk};
        int rc = pthread_create(&th[i], &attr, body, &args[i]);
        if (rc != 0) {
            std::fprintf(stderr, "pthread_create(%u) rc=%d\n", nthr, rc);
            std::abort();
        }
    }
    for (auto &t : th) pthread_join(t, nullptr);
    pthread_attr_destroy(&attr);
    hm::g_bar = nullptr;
}
