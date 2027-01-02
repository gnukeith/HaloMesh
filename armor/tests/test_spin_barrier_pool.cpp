#include "../src/kernels.hpp"
#include "../src/thread_pool.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr);          \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

using hm::pool::BoundedSpinBarrier;
using hm::pool::CpuTopology;
using hm::pool::PersistentThreadPool;
using hm::pool::PoolConfig;
using hm::pool::PoolStatus;

static void check_topology_and_validation() {
    const CpuTopology topo = hm::pool::detect_cpu_topology();
    CHECK(!topo.physical_cores.empty());
    CHECK(topo.num_ccds >= 1u);
    CHECK(!topo.allowed_physical_cores.empty());
    CHECK(hm::kernels::default_threads() >= 1);

    // Invalid barrier arguments fail closed.
    BoundedSpinBarrier b;
    CHECK(b.init(0, 64) == PoolStatus::InvalidArgument);
    CHECK(b.init(BoundedSpinBarrier::kMaxParticipants + 1u, 64) == PoolStatus::InvalidArgument);
    CHECK(b.init(2, BoundedSpinBarrier::kHardMaxSpinIters + 1u) == PoolStatus::InvalidArgument);
    CHECK(b.init_grouped({}, 64) == PoolStatus::InvalidArgument);
    CHECK(b.init(2, 64) == PoolStatus::Ok);
    CHECK(b.arrive_and_wait(2) == PoolStatus::InvalidArgument); // tid out of range

    // Invalid pool configurations fail closed (never silently fallback).
    std::unique_ptr<PersistentThreadPool> pool;
    std::string err;
    PoolConfig bad{};
    bad.num_threads = 0;
    CHECK(PersistentThreadPool::create(bad, pool, err) == PoolStatus::InvalidArgument);
    CHECK(!pool);

    bad.num_threads = 2;
    bad.idle_spin_iters = BoundedSpinBarrier::kHardMaxSpinIters + 1u;
    CHECK(PersistentThreadPool::create(bad, pool, err) == PoolStatus::InvalidArgument);

    bad.idle_spin_iters = 64;
    bad.cpu_ids = {0}; // length mismatch
    CHECK(PersistentThreadPool::create(bad, pool, err) == PoolStatus::InvalidArgument);

    // Impossible pin CPU outside affinity mask must fail closed.
    PoolConfig bad_pin{};
    bad_pin.num_threads = 1;
    bad_pin.pin_threads = true;
    bad_pin.cpu_ids = {999999u};
    CHECK(PersistentThreadPool::create(bad_pin, pool, err) == PoolStatus::AffinityUnavailable);
    CHECK(!pool);
}

static void check_barrier_flat_and_ccd_grouped() {
    // Test both 1-CCD flat and synthetic 2-CCD / 3-CCD hierarchical barriers across 150 rounds.
    const std::vector<std::vector<uint32_t>> layouts = {
        {0},
        {0, 0, 0, 0},
        {0, 0, 1, 1},
        {0, 0, 1, 1, 2, 2},
    };
    for (const auto &groups : layouts) {
        const uint32_t P = uint32_t(groups.size());
        constexpr uint32_t kRounds = 120;
        BoundedSpinBarrier bar;
        CHECK(bar.init_grouped(groups, 256u) == PoolStatus::Ok);

        std::vector<uint64_t> slots(P, 0);
        std::atomic<uint64_t> checksum{0};
        std::vector<std::thread> threads;
        threads.reserve(P);
        for (uint32_t tid = 0; tid < P; ++tid) {
            threads.emplace_back([&, tid] {
                for (uint32_t r = 0; r < kRounds; ++r) {
                    slots[tid] = uint64_t(r + 1u) * 131u + tid;
                    CHECK(bar.arrive_and_wait(tid) == PoolStatus::Ok);
                    // Every peer's write for round r must be visible after barrier.
                    uint64_t s = 0;
                    for (uint32_t p = 0; p < P; ++p) s += slots[p];
                    if (tid == 0) checksum.fetch_add(s, std::memory_order_relaxed);
                    CHECK(bar.arrive_and_wait(tid) == PoolStatus::Ok);
                }
            });
        }
        for (auto &t : threads) t.join();

        uint64_t want = 0;
        for (uint32_t r = 0; r < kRounds; ++r) {
            for (uint32_t p = 0; p < P; ++p) want += uint64_t(r + 1u) * 131u + p;
        }
        CHECK(checksum.load() == want);
        const auto st = bar.stats();
        CHECK(st.generations == uint64_t(kRounds) * 2u);
        CHECK(!st.poisoned);
    }
}

static void check_bounded_futex_transition_and_timeout_poison() {
    // 1. Prove spin is bounded and transitions to futex sleep (max_spin_iters = 0 forces sleep).
    {
        BoundedSpinBarrier bar;
        CHECK(bar.init(2, 0u) == PoolStatus::Ok);
        std::atomic<bool> t0_entered{false};
        std::thread t0([&] {
            t0_entered.store(true, std::memory_order_release);
            CHECK(bar.arrive_and_wait(0) == PoolStatus::Ok);
        });
        while (!t0_entered.load(std::memory_order_acquire)) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(bar.arrive_and_wait(1) == PoolStatus::Ok);
        t0.join();
        const auto st = bar.stats();
        CHECK(st.generations == 1u);
        CHECK(st.futex_sleeps >= 1u);
        CHECK(st.futex_wakes >= 1u);
    }

    // 2. Prove timeout poisons barrier fail-closed and wakes peer without hanging.
    {
        BoundedSpinBarrier bar;
        CHECK(bar.init(2, 32u) == PoolStatus::Ok);
        PoolStatus s0 = bar.arrive_and_wait(0, 3'000'000ULL); // 3 ms timeout with missing peer
        CHECK(s0 == PoolStatus::Timeout);
        CHECK(bar.is_poisoned());
        // Any subsequent arrival fails closed immediately with Cancelled.
        CHECK(bar.arrive_and_wait(1, 0) == PoolStatus::Cancelled);
    }

    // 3. Prove cancel() wakes a futex-parked waiter cleanly.
    {
        BoundedSpinBarrier bar;
        CHECK(bar.init(2, 16u) == PoolStatus::Ok);
        std::atomic<int> got{0};
        std::thread t0([&] { got.store(int(bar.arrive_and_wait(0)), std::memory_order_release); });
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        bar.cancel();
        t0.join();
        CHECK(got.load(std::memory_order_acquire) == int(PoolStatus::Cancelled));
        CHECK(bar.is_poisoned());
    }
}

static void check_persistent_pool_zero_ulp_and_reentry() {
    // Test 1, 2, 4 threads (including synthetic 2-CCD layout) against 0-ULP VDPBF16PS oracle.
    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    const int m = 25, n = 96, k = 2048, inter = 64;
    std::vector<uint16_t> a(size_t(m) * size_t(k));
    std::vector<uint16_t> w(size_t(n) * size_t(k));
    std::vector<uint16_t> w1(size_t(inter) * size_t(k));
    std::vector<uint16_t> w3(size_t(inter) * size_t(k));
    for (auto &x : a) x = hm::kernels::f32_to_bf16(dist(rng));
    for (auto &x : w) x = hm::kernels::f32_to_bf16(dist(rng));
    for (auto &x : w1) x = hm::kernels::f32_to_bf16(dist(rng));
    for (auto &x : w3) x = hm::kernels::f32_to_bf16(dist(rng));

    std::vector<uint16_t> wp(hm::kernels::packed_bf16_elems(n, k));
    std::vector<uint16_t> w1p(hm::kernels::packed_bf16_elems(inter, k));
    std::vector<uint16_t> w3p(hm::kernels::packed_bf16_elems(inter, k));
    hm::kernels::pack_bf16_n32k2(w.data(), wp.data(), n, k);
    hm::kernels::pack_bf16_n32k2(w1.data(), w1p.data(), inter, k);
    hm::kernels::pack_bf16_n32k2(w3.data(), w3p.data(), inter, k);

    std::vector<float> gemm_ref(size_t(m) * size_t(n));
    hm::kernels::matmul_bf16_dpbf16_oracle(a.data(), w.data(), gemm_ref.data(), m, n, k);
    std::vector<uint16_t> ffn_ref(size_t(m) * size_t(inter));
    hm::kernels::ffn_swiglu_bf16_oracle(a.data(), w1.data(), w3.data(), ffn_ref.data(), m, inter,
                                        k);
    std::vector<uint32_t> ap_i_ref(hm::kernels::packed_a_u32_elems(m, inter), 0x55555555u);
    hm::kernels::pack_a_m12k2_bf16(ffn_ref.data(), ap_i_ref.data(), m, inter, 1);

    const std::vector<std::vector<uint32_t>> configs = {
        {0},
        {0, 0},
        {0, 0, 1, 1},
    };
    for (const auto &ccd_groups : configs) {
        PoolConfig cfg{};
        cfg.num_threads = uint32_t(ccd_groups.size());
        cfg.idle_spin_iters = 256;
        cfg.work_spin_iters = 256;
        cfg.ccd_groups = ccd_groups;
        std::unique_ptr<PersistentThreadPool> pool;
        std::string err;
        CHECK(PersistentThreadPool::create(cfg, pool, err) == PoolStatus::Ok);
        CHECK(pool->num_threads() == cfg.num_threads);

        // Verify re-entrancy fails closed.
        std::atomic<int> nested_st{0};
        CHECK(pool->parallel_for(int(cfg.num_threads), [&](int tid, int, int) {
                  if (tid == 0) {
                      PoolStatus s = pool->parallel_for(4, [](int, int, int) {});
                      nested_st.store(int(s), std::memory_order_release);
                  }
              }) == PoolStatus::Ok);
        CHECK(nested_st.load() == int(PoolStatus::ReentryForbidden));

        // Verify 0-ULP GEMM & FFN through persistent pool.
        std::vector<uint32_t> ap(hm::kernels::packed_a_u32_elems(m, k));
        std::vector<float> got(size_t(m) * size_t(n), -1.0f);
        std::vector<uint32_t> ap_i(hm::kernels::packed_a_u32_elems(m, inter), 0x55555555u);
        hm::kernels::pack_a_m12k2_bf16(a.data(), ap.data(), m, k, pool.get());
        hm::kernels::matmul_bf16_packed_ap(ap.data(), wp.data(), got.data(), m, n, k, pool.get());
        hm::kernels::ffn_swiglu_pack_a(ap.data(), w1p.data(), w3p.data(), ap_i.data(), m, inter, k,
                                       pool.get());

        CHECK(std::memcmp(got.data(), gemm_ref.data(), gemm_ref.size() * sizeof(float)) == 0);
        CHECK(ap_i == ap_i_ref);

        // Verify clean repeated dispatches and shutdown.
        std::vector<int> touched(100, 0);
        for (int iter = 0; iter < 50; ++iter) {
            CHECK(pool->parallel_for(100, [&](int /*tid*/, int b, int e) {
                      for (int i = b; i < e; ++i) touched[size_t(i)] += 1;
                  }) == PoolStatus::Ok);
        }
        for (int v : touched) CHECK(v == 50);
        pool->shutdown();
        CHECK(pool->parallel_for(4, [](int, int, int) {}) == PoolStatus::Cancelled);
    }
}

int main() {
    check_topology_and_validation();
    check_barrier_flat_and_ccd_grouped();
    check_bounded_futex_transition_and_timeout_poison();
    check_persistent_pool_zero_ulp_and_reentry();
    std::printf("test_spin_barrier_pool: ok\n");
    return 0;
}
