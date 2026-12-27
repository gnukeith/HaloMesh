#include "thread_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <tuple>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace hm::ocr_pool {

namespace {

static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t), "atomic<uint32_t> size mismatch");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "atomic<uint32_t> must be lock-free");

constexpr uint32_t kStateInUse = 1u;
constexpr uint32_t kStateScrubbing = 2u;
constexpr uint32_t kScrubReqStep = 4u;

inline void cpu_relax() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

#if defined(__linux__)
inline void futex_wake_all(std::atomic<uint32_t> *addr) {
    (void)::syscall(SYS_futex, reinterpret_cast<uint32_t *>(addr), FUTEX_WAKE_PRIVATE, INT32_MAX,
                    nullptr, nullptr, 0);
}

inline void futex_wait_indefinite(std::atomic<uint32_t> *addr, uint32_t expected) {
    (void)::syscall(SYS_futex, reinterpret_cast<uint32_t *>(addr), FUTEX_WAIT_PRIVATE, expected,
                    nullptr, nullptr, 0);
}

inline void futex_wait_rel(std::atomic<uint32_t> *addr, uint32_t expected,
                           std::chrono::nanoseconds rem) {
    if (rem <= std::chrono::nanoseconds::zero()) return;
    struct timespec ts {};
    const auto ns = rem.count();
    ts.tv_sec = static_cast<time_t>(ns / 1'000'000'000LL);
    ts.tv_nsec = static_cast<long>(ns % 1'000'000'000LL);
    (void)::syscall(SYS_futex, reinterpret_cast<uint32_t *>(addr), FUTEX_WAIT_PRIVATE, expected,
                    &ts, nullptr, 0);
}

bool read_uint_file(const std::string &path, uint32_t &out) {
    std::ifstream f(path);
    if (!f) return false;
    uint64_t v = 0;
    if (!(f >> v) || v > 0xFFFFFFFFu) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool read_line_file(const std::string &path, std::string &out) {
    std::ifstream f(path);
    if (!f) return false;
    return static_cast<bool>(std::getline(f, out));
}

std::vector<uint32_t> parse_cpu_list(const std::string &s) {
    std::vector<uint32_t> cpus;
    const char *p = s.c_str();
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (*p == '\0' || *p == '\n') break;
        if (*p < '0' || *p > '9') return {};
        uint64_t a = 0;
        while (*p >= '0' && *p <= '9') {
            a = a * 10 + static_cast<uint64_t>(*p - '0');
            if (a >= CPU_SETSIZE) return {};
            ++p;
        }
        uint64_t b = a;
        if (*p == '-') {
            ++p;
            if (*p < '0' || *p > '9') return {};
            b = 0;
            while (*p >= '0' && *p <= '9') {
                b = b * 10 + static_cast<uint64_t>(*p - '0');
                if (b >= CPU_SETSIZE) return {};
                ++p;
            }
        }
        if (b < a) return {};
        for (uint64_t c = a; c <= b; ++c) cpus.push_back(static_cast<uint32_t>(c));
    }
    return cpus;
}
#else
inline void futex_wake_all(std::atomic<uint32_t> *) {}
inline void futex_wait_indefinite(std::atomic<uint32_t> *, uint32_t) { std::this_thread::yield(); }
inline void futex_wait_rel(std::atomic<uint32_t> *, uint32_t, std::chrono::nanoseconds) {
    std::this_thread::yield();
}
#endif

template <typename T>
void scrub_vector(std::vector<T> &v) noexcept {
    if (!v.empty()) ::explicit_bzero(v.data(), v.size() * sizeof(T));
}

struct SlotRegistry {
    std::mutex mu;
    std::vector<std::shared_ptr<PoolSlot>> slots;
    bool destroyed = false;

    ~SlotRegistry() {
        std::vector<std::shared_ptr<PoolSlot>> dead;
        {
            std::lock_guard<std::mutex> lk(mu);
            destroyed = true;
            dead.swap(slots);
        }
        // Drop remaining slots outside mu so joins and scrubs never hold mu.
    }
};

SlotRegistry &registry() {
    static SlotRegistry reg;
    return reg;
}

} // namespace

void WorkerScratch::scrub() noexcept {
    scrub_vector(panels);
    scrub_vector(ap);
    scrub_vector(col);
    scrub_vector(bpack);
}

class PoolSlot {
public:
    explicit PoolSlot(PoolRole role) : role_(role) {}

    ~PoolSlot() {
        pool_.reset();
        scrub_all_unlocked();
    }

    PoolSlot(const PoolSlot &) = delete;
    PoolSlot &operator=(const PoolSlot &) = delete;

    PoolRole role() const noexcept { return role_; }

    void acquire_for(uint32_t active_threads) {
        if (active_threads == 0u || active_threads > BoundedSpinBarrier::kMaxParticipants) {
            throw DispatchError("OCR pool thread count out of range");
        }
        const auto self = std::this_thread::get_id();
        if (owner_tid_.load(std::memory_order_acquire) == self) {
            throw DispatchError("OCR pool reentry forbidden");
        }
        for (;;) {
            uint32_t expected = 0u;
            if (state_.compare_exchange_weak(expected, kStateInUse,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
                break;
            }
            state_.wait(expected, std::memory_order_relaxed);
        }
        owner_tid_.store(self, std::memory_order_release);
        try {
            if (scratches_.size() < active_threads) {
                scratches_.resize(active_threads);
            }
            const bool need_pool =
                active_threads > 1u &&
                (!pool_ || pool_->is_poisoned() || active_threads > pool_->num_threads());
            if (need_pool) {
                // Tear down any smaller or poisoned pool before spawning the replacement
                // so old and new workers are never live at once.
                pool_.reset();
                std::unique_ptr<PersistentThreadPool> next;
                std::string err;
                PoolStatus st = PersistentThreadPool::create(active_threads, next, err);
                if (st != PoolStatus::Ok) {
                    throw DispatchError(err.empty() ? "failed to create OCR thread pool" : err);
                }
                pool_ = std::move(next);
            } else if (pool_ && pool_->is_poisoned()) {
                pool_.reset();
            }
        } catch (...) {
            release();
            throw;
        }
    }

    void release() noexcept {
        owner_tid_.store(std::thread::id{}, std::memory_order_release);
        const uint32_t prev = state_.fetch_and(~kStateInUse, std::memory_order_acq_rel);
        if ((prev & ~kStateInUse) != 0u) {
            state_.notify_all();
        }
    }

    void reset_pool() noexcept { pool_.reset(); }

    void scrub_sync() noexcept {
        // Same-thread reentry guard: never self-deadlock if called while this
        // thread actively holds the slot lease. Slots leased by other threads
        // always wait until release and are scrubbed synchronously.
        if (owner_tid_.load(std::memory_order_acquire) == std::this_thread::get_id()) {
            return;
        }
        uint32_t s = state_.fetch_add(kScrubReqStep, std::memory_order_acq_rel) + kScrubReqStep;
        for (;;) {
            if ((s & (kStateInUse | kStateScrubbing)) == 0u) {
                if (state_.compare_exchange_weak(s, s | kStateScrubbing,
                                                 std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
                    break;
                }
                continue;
            }
            state_.wait(s, std::memory_order_relaxed);
            s = state_.load(std::memory_order_acquire);
        }
        scrub_all_unlocked();
        state_.fetch_sub(kStateScrubbing + kScrubReqStep, std::memory_order_acq_rel);
        state_.notify_all();
    }

    WorkerScratch &scratch(uint32_t tid) noexcept { return scratches_[tid]; }
    PersistentThreadPool *pool() const noexcept { return pool_.get(); }

private:
    void scrub_all_unlocked() noexcept {
        for (auto &ws : scratches_) ws.scrub();
    }

    PoolRole role_;
    std::atomic<uint32_t> state_{0u};
    std::atomic<std::thread::id> owner_tid_{std::thread::id{}};
    std::unique_ptr<PersistentThreadPool> pool_;
    std::vector<WorkerScratch> scratches_;
};

namespace {

struct SlotHolder {
    std::shared_ptr<PoolSlot> slot;

    explicit SlotHolder(PoolRole role) {
        SlotRegistry &reg = registry();
        auto sp = std::make_shared<PoolSlot>(role);
        {
            std::lock_guard<std::mutex> lk(reg.mu);
            if (!reg.destroyed) {
                reg.slots.push_back(sp);
            }
        }
        slot = std::move(sp);
    }

    ~SlotHolder() {
        SlotRegistry &reg = registry();
        {
            std::lock_guard<std::mutex> lk(reg.mu);
            if (!reg.destroyed) {
                std::erase(reg.slots, slot);
            }
        }
        slot.reset();
    }
};

PoolSlot &thread_slot(PoolRole role) {
    if (role == PoolRole::CropPrep) {
        thread_local SlotHolder prep_slot(PoolRole::CropPrep);
        return *prep_slot.slot;
    }
    thread_local SlotHolder compute_slot(PoolRole::Compute);
    return *compute_slot.slot;
}

} // namespace

SlotLease::SlotLease(PoolSlot &slot, uint32_t active_threads)
    : slot_(slot), active_threads_(active_threads) {
    slot_.acquire_for(active_threads_);
}

SlotLease::~SlotLease() { slot_.release(); }

WorkerScratch &SlotLease::scratch(uint32_t tid) noexcept { return slot_.scratch(tid); }

void SlotLease::dispatch(int total_items, void (*fn)(void *, int, int, int), void *ctx) {
    PersistentThreadPool *p = slot_.pool();
    if (!p) throw DispatchError("OCR pool not initialized");
    PoolStatus st = PoolStatus::Ok;
    try {
        st = p->parallel_for(total_items, active_threads_, [&](int tid, int begin, int end) {
            fn(ctx, tid, begin, end);
        });
    } catch (...) {
        if (p->is_poisoned()) slot_.reset_pool();
        throw;
    }
    if (st != PoolStatus::Ok) {
        if (st != PoolStatus::ReentryForbidden || p->is_poisoned()) {
            slot_.reset_pool();
        }
        if (st == PoolStatus::ReentryForbidden) throw DispatchError("OCR pool reentry forbidden");
        if (st == PoolStatus::InvalidArgument) throw DispatchError("OCR pool invalid argument");
        throw DispatchError("OCR pool cancelled");
    }
}

SlotLease acquire_slot(PoolRole role, uint32_t threads) {
    return SlotLease(thread_slot(role), threads == 0u ? 1u : threads);
}

void scrub_all_thread_pools() noexcept {
    // Scrub CropPrep (outer) slots before Compute (inner) slots so every
    // pre-existing or newly first-touched Compute slot used by a drained
    // CropPrep worker is scrubbed in pass 2 without holding registry().mu.
    std::vector<std::shared_ptr<PoolSlot>> snapshot;
    for (PoolRole role : {PoolRole::CropPrep, PoolRole::Compute}) {
        snapshot.clear();
        {
            std::lock_guard<std::mutex> lk(registry().mu);
            if (registry().destroyed) return;
            for (const auto &slot : registry().slots) {
                if (slot->role() == role) snapshot.push_back(slot);
            }
        }
        for (const auto &slot : snapshot) {
            slot->scrub_sync();
        }
    }
}

CpuTopology detect_cpu_topology() {
    CpuTopology topo;
#if defined(__linux__)
    std::string online_str;
    std::vector<uint32_t> online;
    if (read_line_file("/sys/devices/system/cpu/online", online_str)) {
        online = parse_cpu_list(online_str);
    }
    if (online.empty()) {
        long n = ::sysconf(_SC_NPROCESSORS_ONLN);
        if (n < 1) n = 1;
        for (long i = 0; i < n; ++i) online.push_back(static_cast<uint32_t>(i));
    }

    cpu_set_t aff_set;
    CPU_ZERO(&aff_set);
    const bool have_aff = (::sched_getaffinity(0, sizeof(aff_set), &aff_set) == 0);

    std::map<std::string, uint32_t> l3_domain_ids;
    std::map<std::pair<uint32_t, uint32_t>, CoreInfo> allowed_cores;

    for (uint32_t cpu : online) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        uint32_t pkg = 0;
        uint32_t core = cpu;
        (void)read_uint_file(base + "/topology/physical_package_id", pkg);
        (void)read_uint_file(base + "/topology/core_id", core);

        uint32_t ccd = 0;
        std::string l3_list;
        if (read_line_file(base + "/cache/index3/shared_cpu_list", l3_list) && !l3_list.empty()) {
            auto it = l3_domain_ids.find(l3_list);
            if (it == l3_domain_ids.end()) {
                ccd = static_cast<uint32_t>(l3_domain_ids.size());
                l3_domain_ids.emplace(l3_list, ccd);
            } else {
                ccd = it->second;
            }
        }

        if (!have_aff || (cpu < CPU_SETSIZE && CPU_ISSET(cpu, &aff_set))) {
            const auto key = std::make_pair(pkg, core);
            if (allowed_cores.find(key) == allowed_cores.end() ||
                cpu < allowed_cores[key].cpu_id) {
                allowed_cores[key] = CoreInfo{cpu, pkg, core, ccd};
            }
        }
    }

    topo.allowed_physical_cores.reserve(allowed_cores.size());
    for (const auto &kv : allowed_cores) topo.allowed_physical_cores.push_back(kv.second);
    std::sort(topo.allowed_physical_cores.begin(), topo.allowed_physical_cores.end(),
              [](const CoreInfo &a, const CoreInfo &b) {
                  return std::tie(a.package_id, a.ccd_id, a.core_id, a.cpu_id) <
                         std::tie(b.package_id, b.ccd_id, b.core_id, b.cpu_id);
              });
    std::set<uint32_t> distinct_ccds;
    for (const auto &c : topo.allowed_physical_cores) distinct_ccds.insert(c.ccd_id);
    topo.num_ccds = distinct_ccds.empty() ? 1u : static_cast<uint32_t>(distinct_ccds.size());
#else
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    for (unsigned i = 0; i < hw; ++i) {
        topo.allowed_physical_cores.push_back(CoreInfo{uint32_t(i), 0u, uint32_t(i), 0u});
    }
    topo.num_ccds = 1;
#endif
    return topo;
}

PoolStatus BoundedSpinBarrier::init_grouped(const std::vector<uint32_t> &group_of_tid,
                                            uint32_t max_spin_iters) {
    const size_t n = group_of_tid.size();
    if (n == 0u || n > kMaxParticipants || max_spin_iters > kHardMaxSpinIters) {
        return PoolStatus::InvalidArgument;
    }
    std::map<uint32_t, uint32_t> remap;
    std::vector<uint32_t> mapped(n, 0u);
    std::vector<uint32_t> counts;
    for (size_t i = 0; i < n; ++i) {
        auto it = remap.find(group_of_tid[i]);
        if (it == remap.end()) {
            const uint32_t gid = static_cast<uint32_t>(counts.size());
            remap.emplace(group_of_tid[i], gid);
            counts.push_back(1u);
            mapped[i] = gid;
        } else {
            mapped[i] = it->second;
            counts[it->second] += 1u;
        }
    }

    participants_ = static_cast<uint32_t>(n);
    num_groups_ = static_cast<uint32_t>(counts.size());
    max_spin_iters_ = max_spin_iters;
    group_of_tid_ = std::move(mapped);
    groups_.reset(new GroupCounter[num_groups_]);
    for (uint32_t g = 0; g < num_groups_; ++g) {
        groups_[g].arrived.store(0u, std::memory_order_relaxed);
        groups_[g].size = counts[g];
    }
    global_arrived_.store(0u, std::memory_order_relaxed);
    phase_.store(0u, std::memory_order_relaxed);
    waiters_.store(0u, std::memory_order_relaxed);
    return PoolStatus::Ok;
}

PoolStatus BoundedSpinBarrier::arrive_and_wait(uint32_t tid, uint64_t timeout_ns) {
    if (participants_ == 0u || tid >= participants_) {
        return PoolStatus::InvalidArgument;
    }
    using Clock = std::chrono::steady_clock;
    auto deadline = Clock::time_point::max();
    if (timeout_ns) {
        const auto start = Clock::now();
        const auto room = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - start);
        if (timeout_ns < static_cast<uint64_t>(room.count())) {
            deadline = start + std::chrono::nanoseconds(timeout_ns);
        }
    }
    const uint32_t cur_phase = phase_.load(std::memory_order_acquire);
    if ((cur_phase & kPoisonBit) != 0u) return PoolStatus::Cancelled;

    if (participants_ == 1u) {
        const uint32_t next = (cur_phase + 1u) & kGenMask;
        uint32_t expected = cur_phase;
        if (!phase_.compare_exchange_strong(expected, next, std::memory_order_seq_cst,
                                            std::memory_order_acquire)) {
            return PoolStatus::Cancelled;
        }
        return PoolStatus::Ok;
    }

    bool is_global_last = false;
    if (num_groups_ <= 1u) {
        const uint32_t arr = global_arrived_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        if (arr == participants_) {
            global_arrived_.store(0u, std::memory_order_relaxed);
            is_global_last = true;
        }
    } else {
        const uint32_t g = group_of_tid_[tid];
        GroupCounter &gc = groups_[g];
        const uint32_t local_arr = gc.arrived.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        if (local_arr == gc.size) {
            gc.arrived.store(0u, std::memory_order_relaxed);
            const uint32_t garr = global_arrived_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
            if (garr == num_groups_) {
                global_arrived_.store(0u, std::memory_order_relaxed);
                is_global_last = true;
            }
        }
    }

    if (is_global_last) {
        uint32_t expected = cur_phase;
        for (;;) {
            if ((expected & kPoisonBit) != 0u) return PoolStatus::Cancelled;
            const uint32_t next = (expected + 1u) & kGenMask;
            if (phase_.compare_exchange_weak(expected, next, std::memory_order_seq_cst,
                                             std::memory_order_acquire)) {
                break;
            }
        }
        if (waiters_.load(std::memory_order_seq_cst) > 0u) {
            futex_wake_all(&phase_);
        }
        return PoolStatus::Ok;
    }

    for (uint32_t spin = 0; spin < max_spin_iters_; ++spin) {
        const uint32_t now = phase_.load(std::memory_order_acquire);
        if (now != cur_phase) {
            return ((now & kPoisonBit) != 0u) ? PoolStatus::Cancelled : PoolStatus::Ok;
        }
        if (timeout_ns && (spin & 63u) == 0u && Clock::now() >= deadline) {
            cancel();
            return PoolStatus::Timeout;
        }
        cpu_relax();
    }

    waiters_.fetch_add(1u, std::memory_order_seq_cst);
    PoolStatus status = PoolStatus::Ok;
    for (;;) {
        const uint32_t now = phase_.load(std::memory_order_seq_cst);
        if (now != cur_phase) {
            status = ((now & kPoisonBit) != 0u) ? PoolStatus::Cancelled : PoolStatus::Ok;
            break;
        }
        if (timeout_ns > 0u) {
            const auto rem = deadline - std::chrono::steady_clock::now();
            if (rem <= std::chrono::nanoseconds::zero()) {
                cancel();
                status = PoolStatus::Timeout;
                break;
            }
            futex_wait_rel(&phase_, cur_phase, rem);
        } else {
            futex_wait_indefinite(&phase_, cur_phase);
        }
    }
    waiters_.fetch_sub(1u, std::memory_order_acq_rel);
    return status;
}

void BoundedSpinBarrier::cancel() {
    phase_.fetch_or(kPoisonBit, std::memory_order_seq_cst);
    futex_wake_all(&phase_);
}

bool BoundedSpinBarrier::is_poisoned() const {
    return (phase_.load(std::memory_order_acquire) & kPoisonBit) != 0u;
}

PersistentThreadPool::~PersistentThreadPool() { shutdown(); }

PoolStatus PersistentThreadPool::create(uint32_t num_threads,
                                        std::unique_ptr<PersistentThreadPool> &out,
                                        std::string &err) {
    out.reset();
    auto pool = std::make_unique<PersistentThreadPool>();
    PoolStatus st = pool->init(num_threads, err);
    if (st != PoolStatus::Ok) return st;
    out = std::move(pool);
    return PoolStatus::Ok;
}

PoolStatus PersistentThreadPool::init(uint32_t num_threads, std::string &err) {
    if (num_threads == 0u || num_threads > BoundedSpinBarrier::kMaxParticipants) {
        err = "num_threads must be in [1, 256]";
        return PoolStatus::InvalidArgument;
    }

    // Assign barrier group IDs from detected CCD domains (workers are not pinned).
    const CpuTopology topo = detect_cpu_topology();
    std::vector<uint32_t> groups(num_threads, 0u);
    if (!topo.allowed_physical_cores.empty()) {
        for (uint32_t t = 0; t < num_threads; ++t) {
            groups[t] = topo.allowed_physical_cores[t % topo.allowed_physical_cores.size()].ccd_id;
        }
    }

    PoolStatus st = start_barrier_.init_grouped(groups, BoundedSpinBarrier::kDefaultSpinIters);
    if (st != PoolStatus::Ok) {
        err = "failed to initialize start barrier";
        return st;
    }
    st = end_barrier_.init_grouped(groups, BoundedSpinBarrier::kDefaultSpinIters);
    if (st != PoolStatus::Ok) {
        err = "failed to initialize end barrier";
        return st;
    }

    num_threads_ = num_threads;
    shutdown_flag_.store(false, std::memory_order_relaxed);
    in_use_.store(false, std::memory_order_relaxed);

    if (num_threads_ > 1u) {
        workers_.reserve(num_threads_ - 1u);
        try {
            for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
                workers_.emplace_back(&PersistentThreadPool::worker_loop, this, tid);
            }
        } catch (const std::exception &e) {
            shutdown_flag_.store(true, std::memory_order_release);
            start_barrier_.cancel();
            end_barrier_.cancel();
            for (auto &w : workers_) {
                if (w.joinable()) w.join();
            }
            workers_.clear();
            num_threads_ = 0;
            err = std::string("failed to spawn worker threads: ") + e.what();
            return PoolStatus::SpawnFailed;
        }
    }

    initialized_ = true;
    return PoolStatus::Ok;
}

bool PersistentThreadPool::is_poisoned() const noexcept {
    return start_barrier_.is_poisoned() || end_barrier_.is_poisoned();
}

void PersistentThreadPool::shutdown() {
    if (!initialized_) return;
    initialized_ = false;
    if (num_threads_ > 1u && !workers_.empty()) {
        shutdown_flag_.store(true, std::memory_order_release);
        task_fn_ = nullptr;
        task_ctx_ = nullptr;
        task_items_ = 0;
        task_active_threads_ = 0u;
        if (!start_barrier_.is_poisoned()) {
            (void)start_barrier_.arrive_and_wait(0u);
        } else {
            start_barrier_.cancel();
            end_barrier_.cancel();
        }
        for (auto &w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
    }
    num_threads_ = 0;
}

void PersistentThreadPool::run_slice(uint32_t tid, uint32_t active_threads, int total_items,
                                     TaskFn fn, void *ctx) noexcept {
    const int nt = static_cast<int>(active_threads);
    const int base = total_items / nt;
    const int rem = total_items % nt;
    const int itid = static_cast<int>(tid);
    const int begin = itid * base + std::min(itid, rem);
    const int end = begin + base + (itid < rem ? 1 : 0);
    try {
        if (begin < end) fn(ctx, itid, begin, end);
    } catch (...) {
        if (!failed_.test_and_set(std::memory_order_relaxed)) failure_ = std::current_exception();
    }
}

void PersistentThreadPool::worker_loop(uint32_t tid) {
    for (;;) {
        PoolStatus st = start_barrier_.arrive_and_wait(tid);
        if (st != PoolStatus::Ok || shutdown_flag_.load(std::memory_order_acquire)) {
            return;
        }
        if (task_fn_ && tid < task_active_threads_) {
            run_slice(tid, task_active_threads_, task_items_, task_fn_, task_ctx_);
        }
        if (end_barrier_.arrive_and_wait(tid) != PoolStatus::Ok) {
            return;
        }
    }
}

PoolStatus PersistentThreadPool::dispatch_static(int total_items, uint32_t active_threads,
                                                 TaskFn fn, void *ctx) {
    if (!initialized_ || shutdown_flag_.load(std::memory_order_acquire)) {
        return PoolStatus::Cancelled;
    }
    if (active_threads == 0u || active_threads > num_threads_) {
        return PoolStatus::InvalidArgument;
    }
    bool expected = false;
    if (!in_use_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return PoolStatus::ReentryForbidden;
    }
    struct Guard {
        std::atomic<bool> &flag;
        ~Guard() { flag.store(false, std::memory_order_release); }
    } guard{in_use_};

    if (is_poisoned()) return PoolStatus::Cancelled;
    if (fn && (total_items <= 1 || active_threads == 1u)) {
        if (total_items > 0) fn(ctx, 0, 0, total_items);
        return PoolStatus::Ok;
    }

    task_fn_ = fn;
    task_ctx_ = ctx;
    task_items_ = total_items;
    task_active_threads_ = active_threads;
    failed_.clear(std::memory_order_relaxed);
    failure_ = nullptr;

    PoolStatus st = start_barrier_.arrive_and_wait(0u);
    if (st != PoolStatus::Ok) {
        task_fn_ = nullptr;
        task_ctx_ = nullptr;
        task_items_ = 0;
        task_active_threads_ = 0u;
        end_barrier_.cancel();
        return st;
    }
    if (fn) {
        run_slice(0u, active_threads, total_items, fn, ctx);
    }
    st = end_barrier_.arrive_and_wait(0u);
    // All workers have exited end_barrier_ when st == Ok, so resetting task state
    // leaves the persistent pool healthy even if a worker threw an exception.
    std::exception_ptr ex = std::move(failure_);
    failure_ = nullptr;
    failed_.clear(std::memory_order_relaxed);
    task_fn_ = nullptr;
    task_ctx_ = nullptr;
    task_items_ = 0;
    task_active_threads_ = 0u;
    if (st != PoolStatus::Ok) {
        start_barrier_.cancel();
        end_barrier_.cancel();
    }
    if (ex) {
        std::rethrow_exception(ex);
    }
    return st;
}

} // namespace hm::ocr_pool
