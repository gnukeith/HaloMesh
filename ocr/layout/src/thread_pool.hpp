#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace hm::ocr_pool {

enum class PoolStatus : int {
    Ok = 0,
    InvalidArgument = -1,
    Cancelled = -2,
    Timeout = -3,
    ReentryForbidden = -4,
    SpawnFailed = -5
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
    std::vector<CoreInfo> allowed_physical_cores;
    uint32_t num_ccds = 1;
};

// Inspects Linux sysfs topology and process CPU affinity mask without assuming
// any fixed core count or hardware model.
CpuTopology detect_cpu_topology();

// Two-level CCD-aware bounded persistent spin barrier.
// Spins up to max_spin_iters with CPU relax before parking in futex.
// Any timeout or cancel poisons the barrier fail-closed and wakes all peers.
class BoundedSpinBarrier {
public:
    static constexpr uint32_t kDefaultSpinIters = 4096;
    static constexpr uint32_t kHardMaxSpinIters = 4'000'000;
    static constexpr uint32_t kMaxParticipants = 256;

    BoundedSpinBarrier() = default;
    ~BoundedSpinBarrier() = default;
    BoundedSpinBarrier(const BoundedSpinBarrier &) = delete;
    BoundedSpinBarrier &operator=(const BoundedSpinBarrier &) = delete;

    PoolStatus init_grouped(const std::vector<uint32_t> &group_of_tid,
                            uint32_t max_spin_iters = kDefaultSpinIters);

    PoolStatus arrive_and_wait(uint32_t tid = 0, uint64_t timeout_ns = 0);
    void cancel();
    bool is_poisoned() const;
    uint32_t num_groups() const { return num_groups_; }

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
};

// Reusable per-worker scratch kept resident across calls and scrubbed via
// explicit_bzero on owner purge, engine close, and thread teardown.
struct alignas(64) WorkerScratch {
    std::vector<uint16_t> panels;
    std::vector<uint32_t> ap;
    std::vector<float> col;
    std::vector<float> bpack;

    ~WorkerScratch() { scrub(); }
    void scrub() noexcept;
};

// Persistent worker pool backed by two BoundedSpinBarriers (start + end).
// Caller thread participates as tid 0; workers 1..N-1 persist across regions.
class PersistentThreadPool {
public:
    PersistentThreadPool() = default;
    ~PersistentThreadPool();
    PersistentThreadPool(const PersistentThreadPool &) = delete;
    PersistentThreadPool &operator=(const PersistentThreadPool &) = delete;

    static PoolStatus create(uint32_t num_threads,
                             std::unique_ptr<PersistentThreadPool> &out,
                             std::string &err);

    void shutdown();
    uint32_t num_threads() const { return num_threads_; }
    bool is_poisoned() const noexcept;

    template <typename Fn>
    PoolStatus parallel_for(int total_items, uint32_t active_threads, Fn &&fn) {
        auto thunk = [](void *ctx, int tid, int begin, int end) {
            (*static_cast<std::remove_reference_t<Fn> *>(ctx))(tid, begin, end);
        };
        return dispatch_static(total_items, active_threads, thunk, static_cast<void *>(&fn));
    }

private:
    using TaskFn = void (*)(void *ctx, int tid, int begin, int end);

    PoolStatus init(uint32_t num_threads, std::string &err);
    PoolStatus dispatch_static(int total_items, uint32_t active_threads, TaskFn fn, void *ctx);
    void run_slice(uint32_t tid, uint32_t active_threads, int total_items, TaskFn fn,
                   void *ctx) noexcept;
    void worker_loop(uint32_t tid);

    uint32_t num_threads_ = 0;
    bool initialized_ = false;
    std::vector<std::thread> workers_;

    BoundedSpinBarrier start_barrier_;
    BoundedSpinBarrier end_barrier_;

    alignas(64) std::atomic<bool> in_use_{false};
    alignas(64) std::atomic<bool> shutdown_flag_{false};
    std::atomic_flag failed_ = ATOMIC_FLAG_INIT;
    std::exception_ptr failure_;
    TaskFn task_fn_ = nullptr;
    void *task_ctx_ = nullptr;
    int task_items_ = 0;
    uint32_t task_active_threads_ = 0;
};

// Separate roles guarantee crop-level workers never re-enter the calling
// thread's inner compute pool.
enum class PoolRole : uint8_t {
    Compute = 0,
    CropPrep = 1
};

class PoolSlot;

// RAII lease guarding one thread-local PoolSlot against concurrent owner purge
// scrubbing and accidental same-thread reentry.
class SlotLease {
public:
    SlotLease(PoolSlot &slot, uint32_t active_threads);
    ~SlotLease();
    SlotLease(const SlotLease &) = delete;
    SlotLease &operator=(const SlotLease &) = delete;

    uint32_t threads() const noexcept { return active_threads_; }
    WorkerScratch &scratch(uint32_t tid) noexcept;

    template <typename Fn>
    void parallel_for(int total_items, Fn &&fn) {
        if (total_items <= 0) return;
        const int nt = static_cast<int>(active_threads_);
        if (nt <= 1 || total_items == 1) {
            fn(0, 0, total_items);
            return;
        }
        dispatch(total_items, [](void *ctx, int tid, int begin, int end) {
            (*static_cast<std::remove_reference_t<Fn> *>(ctx))(tid, begin, end);
        }, static_cast<void *>(&fn));
    }

private:
    void dispatch(int total_items, void (*fn)(void *, int, int, int), void *ctx);

    PoolSlot &slot_;
    uint32_t active_threads_ = 1;
};

// Acquires the calling thread's persistent pool for `role`, sized for `threads`.
// Fails closed on reentry or pool creation failure.
SlotLease acquire_slot(PoolRole role, uint32_t threads);

// Synchronously waits for any active dispatch on registered slots to finish and
// explicit_bzero-scrubs every WorkerScratch buffer across all live threads.
void scrub_all_thread_pools() noexcept;

} // namespace hm::ocr_pool
