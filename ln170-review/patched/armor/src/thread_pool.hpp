#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <thread>
#include <vector>

namespace hm::pool {

enum class PoolStatus : int {
    Ok = 0,
    InvalidArgument = -1,
    Cancelled = -2,
    Timeout = -3,
    ReentryForbidden = -4,
    AffinityUnavailable = -5,
    SpawnFailed = -6
};

struct DispatchError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct CoreInfo {
    uint32_t cpu_id = 0;
    uint32_t package_id = 0;
    uint32_t core_id = 0;
    uint32_t ccd_id = 0;
};

struct CpuTopology {
    // One logical CPU per online physical core (SMT siblings excluded),
    // ordered by (package_id, ccd_id, core_id) for contiguous CCD partitioning.
    std::vector<CoreInfo> physical_cores;
    // Distinct L3/CCD domain count among physical_cores.
    uint32_t num_ccds = 1;
    // Physical cores currently allowed by the process CPU affinity mask.
    std::vector<CoreInfo> allowed_physical_cores;
};

// Inspects Linux sysfs topology and process CPU affinity mask without assuming
// any fixed core count or hardware model.
CpuTopology detect_cpu_topology();

// Two-level CCD-aware bounded persistent spin barrier.
// - Spins up to max_spin_iters (strictly bounded) with CPU relax before parking in futex.
// - Degenerates cleanly to 1-level when num_groups == 1.
// - Any timeout or cancel poisons the barrier fail-closed and wakes all peers.
class BoundedSpinBarrier {
public:
    static constexpr uint32_t kDefaultSpinIters = 4096;
    static constexpr uint32_t kHardMaxSpinIters = 4'000'000;
    static constexpr uint32_t kMaxParticipants = 256;

    struct Stats {
        uint64_t generations = 0;
        uint64_t spin_completions = 0;
        uint64_t futex_sleeps = 0;
        uint64_t futex_wakes = 0;
        bool poisoned = false;
    };

    BoundedSpinBarrier() = default;
    ~BoundedSpinBarrier() = default;
    BoundedSpinBarrier(const BoundedSpinBarrier &) = delete;
    BoundedSpinBarrier &operator=(const BoundedSpinBarrier &) = delete;

    // Flat 1-level initialization. Fails closed on invalid participants or unbounded spin.
    PoolStatus init(uint32_t participants, uint32_t max_spin_iters = kDefaultSpinIters);

    // Hierarchical 2-level CCD-aware initialization: group_of_tid[tid] maps each
    // participant to its local L3/CCD group index (0..num_groups-1).
    PoolStatus init_grouped(const std::vector<uint32_t> &group_of_tid,
                            uint32_t max_spin_iters = kDefaultSpinIters);

    // Wait for all participants. timeout_ns == 0 waits until release or cancel();
    // timeout_ns > 0 poisons the barrier fail-closed on expiry and wakes all peers.
    PoolStatus arrive_and_wait(uint32_t tid = 0, uint64_t timeout_ns = 0);

    // Permanently poisons the barrier and wakes every spinning or futex-parked peer.
    void cancel();

    bool is_poisoned() const;
    uint32_t participants() const { return participants_; }
    uint32_t num_groups() const { return num_groups_; }
    uint32_t max_spin_iters() const { return max_spin_iters_; }
    Stats stats() const;

private:
    static constexpr uint32_t kPoisonBit = 0x80000000u;
    static constexpr uint32_t kGenMask = 0x7FFFFFFFu;

    struct alignas(64) GroupCounter {
        std::atomic<uint32_t> arrived{0};
        uint32_t size = 0;
    };

    uint32_t participants_ = 0;
    uint32_t num_groups_ = 0;
    uint32_t max_spin_iters_ = 0;
    std::vector<uint32_t> group_of_tid_;
    std::unique_ptr<GroupCounter[]> groups_;

    alignas(64) std::atomic<uint32_t> global_arrived_{0};
    alignas(64) std::atomic<uint32_t> phase_{0};
    alignas(64) std::atomic<uint32_t> waiters_{0};
    alignas(64) std::atomic<uint64_t> generations_{0};
    alignas(64) std::atomic<uint64_t> spin_completions_{0};
    alignas(64) std::atomic<uint64_t> futex_sleeps_{0};
    alignas(64) std::atomic<uint64_t> futex_wakes_{0};
};

struct PoolConfig {
    uint32_t num_threads = 1;
    // Bounded spin counts before parking in futex (start = idle wait, end = active work join).
    uint32_t idle_spin_iters = BoundedSpinBarrier::kDefaultSpinIters;
    uint32_t work_spin_iters = BoundedSpinBarrier::kDefaultSpinIters;
    // Explicit opt-in CPU pinning; if true, fails closed when requested CPUs are unavailable.
    bool pin_threads = false;
    // Optional explicit CPU IDs (length == num_threads) and CCD group IDs (length == num_threads).
    std::vector<uint32_t> cpu_ids;
    std::vector<uint32_t> ccd_groups;
};

// Persistent worker pool backed by two BoundedSpinBarriers (start + end).
// Caller thread participates as tid 0; threads 1..N-1 persist across regions with
// zero per-region allocations, static CCD-contiguous partitioning, and fail-closed guards.
class PersistentThreadPool {
public:
    PersistentThreadPool() = default;
    ~PersistentThreadPool();
    PersistentThreadPool(const PersistentThreadPool &) = delete;
    PersistentThreadPool &operator=(const PersistentThreadPool &) = delete;

    static PoolStatus create(const PoolConfig &cfg, std::unique_ptr<PersistentThreadPool> &out,
                             std::string &err);

    void shutdown();

    uint32_t num_threads() const { return num_threads_; }
    uint32_t num_ccds() const { return start_barrier_.num_groups(); }
    BoundedSpinBarrier::Stats start_barrier_stats() const { return start_barrier_.stats(); }
    BoundedSpinBarrier::Stats end_barrier_stats() const { return end_barrier_.stats(); }

    // Execute fn(int tid, int begin, int end) across static contiguous slices of [0, total_items).
    // Fails closed if called concurrently (ReentryForbidden) or after shutdown/poison.
    // A throwing slice poisons the pool. Rethrow on the caller only after every slice joins.
    template <typename Fn>
    PoolStatus parallel_for(int total_items, Fn &&fn) {
        auto thunk = [](void *ctx, int tid, int begin, int end) {
            (*static_cast<std::remove_reference_t<Fn> *>(ctx))(tid, begin, end);
        };
        return dispatch_static(total_items, thunk, static_cast<void *>(&fn));
    }

    // Kernel callers cannot consume partial results from a failed dispatch.
    template <typename Fn>
    void parallel_for_checked(int total_items, Fn &&fn) {
        PoolStatus status;
        try {
            status = parallel_for(total_items, fn);
        } catch (...) {
            std::throw_with_nested(DispatchError("Armor worker task failed"));
        }
        if (status != PoolStatus::Ok)
            throw DispatchError(status == PoolStatus::ReentryForbidden
                                    ? "Armor pool reentry forbidden" : "Armor pool cancelled");
    }

private:
    using TaskFn = void (*)(void *ctx, int tid, int begin, int end);

    PoolStatus init(const PoolConfig &cfg, std::string &err);
    PoolStatus dispatch_static(int total_items, TaskFn fn, void *ctx);
    void run_slice(uint32_t tid, int total_items, TaskFn fn, void *ctx) noexcept;
    void worker_loop(uint32_t tid);

    uint32_t num_threads_ = 0;
    bool initialized_ = false;
    bool pin_threads_ = false;
    std::vector<uint32_t> cpu_ids_;
    std::vector<std::thread> workers_;

    BoundedSpinBarrier start_barrier_;
    BoundedSpinBarrier end_barrier_;

    alignas(64) std::atomic<bool> in_use_{false};
    alignas(64) std::atomic<bool> shutdown_flag_{false};
    alignas(64) std::atomic<bool> pin_failed_{false};
    std::atomic_flag failed_ = ATOMIC_FLAG_INIT;
    std::exception_ptr failure_;
    TaskFn task_fn_ = nullptr;
    void *task_ctx_ = nullptr;
    int task_items_ = 0;
};

} // namespace hm::pool
