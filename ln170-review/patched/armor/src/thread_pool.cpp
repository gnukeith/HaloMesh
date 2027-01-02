#include "thread_pool.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <tuple>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace hm::pool {

namespace {

static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t), "atomic<uint32_t> size mismatch");
static_assert(alignof(std::atomic<uint32_t>) == alignof(uint32_t),
              "atomic<uint32_t> alignment mismatch");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "atomic<uint32_t> must be lock-free");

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
    out = uint32_t(v);
    return true;
}

bool read_line_file(const std::string &path, std::string &out) {
    std::ifstream f(path);
    if (!f) return false;
    if (!std::getline(f, out)) return false;
    return true;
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
            a = a * 10 + uint64_t(*p - '0');
            if (a >= CPU_SETSIZE) return {};
            ++p;
        }
        uint64_t b = a;
        if (*p == '-') {
            ++p;
            if (*p < '0' || *p > '9') return {};
            b = 0;
            while (*p >= '0' && *p <= '9') {
                b = b * 10 + uint64_t(*p - '0');
                if (b >= CPU_SETSIZE) return {};
                ++p;
            }
        }
        if (b < a) return {};
        for (uint64_t c = a; c <= b; ++c) cpus.push_back(uint32_t(c));
    }
    return cpus;
}

bool cpu_in_process_affinity(uint32_t cpu_id) {
    if (cpu_id >= CPU_SETSIZE) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (::sched_getaffinity(0, sizeof(set), &set) != 0) return false;
    return CPU_ISSET(cpu_id, &set) != 0;
}

bool pin_current_thread_strict(uint32_t cpu_id) {
    if (!cpu_in_process_affinity(cpu_id)) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    return ::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set) == 0;
}
#else
inline void futex_wake_all(std::atomic<uint32_t> *) {}
inline void futex_wait_indefinite(std::atomic<uint32_t> *, uint32_t) { std::this_thread::yield(); }
inline void futex_wait_rel(std::atomic<uint32_t> *, uint32_t, std::chrono::nanoseconds) {
    std::this_thread::yield();
}
bool cpu_in_process_affinity(uint32_t) { return false; }
bool pin_current_thread_strict(uint32_t) { return false; }
#endif

} // namespace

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
        for (long i = 0; i < n; ++i) online.push_back(uint32_t(i));
    }

    cpu_set_t aff_set;
    CPU_ZERO(&aff_set);
    const bool have_aff = (::sched_getaffinity(0, sizeof(aff_set), &aff_set) == 0);

    std::map<std::string, uint32_t> l3_domain_ids;
    std::map<std::pair<uint32_t, uint32_t>, CoreInfo> unique_cores;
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
                ccd = uint32_t(l3_domain_ids.size());
                l3_domain_ids.emplace(l3_list, ccd);
            } else {
                ccd = it->second;
            }
        }

        CoreInfo info{cpu, pkg, core, ccd};
        const auto key = std::make_pair(pkg, core);
        if (unique_cores.find(key) == unique_cores.end() || cpu < unique_cores[key].cpu_id) {
            unique_cores[key] = info;
        }
        if (!have_aff || (cpu < CPU_SETSIZE && CPU_ISSET(cpu, &aff_set))) {
            if (allowed_cores.find(key) == allowed_cores.end() || cpu < allowed_cores[key].cpu_id) {
                allowed_cores[key] = info;
            }
        }
    }

    auto collect_sorted = [](const std::map<std::pair<uint32_t, uint32_t>, CoreInfo> &src) {
        std::vector<CoreInfo> out;
        out.reserve(src.size());
        for (const auto &kv : src) out.push_back(kv.second);
        std::sort(out.begin(), out.end(), [](const CoreInfo &a, const CoreInfo &b) {
            return std::tie(a.package_id, a.ccd_id, a.core_id, a.cpu_id) <
                   std::tie(b.package_id, b.ccd_id, b.core_id, b.cpu_id);
        });
        return out;
    };

    topo.physical_cores = collect_sorted(unique_cores);
    topo.allowed_physical_cores = collect_sorted(allowed_cores);
    std::set<uint32_t> distinct_ccds;
    for (const auto &c : topo.physical_cores) distinct_ccds.insert(c.ccd_id);
    topo.num_ccds = distinct_ccds.empty() ? 1u : uint32_t(distinct_ccds.size());
#else
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    for (unsigned i = 0; i < hw; ++i) {
        CoreInfo info{uint32_t(i), 0u, uint32_t(i), 0u};
        topo.physical_cores.push_back(info);
        topo.allowed_physical_cores.push_back(info);
    }
    topo.num_ccds = 1;
#endif
    return topo;
}

PoolStatus BoundedSpinBarrier::init(uint32_t participants, uint32_t max_spin_iters) {
    if (participants == 0u || participants > kMaxParticipants) {
        return PoolStatus::InvalidArgument;
    }
    std::vector<uint32_t> flat(participants, 0u);
    return init_grouped(flat, max_spin_iters);
}

PoolStatus BoundedSpinBarrier::init_grouped(const std::vector<uint32_t> &group_of_tid,
                                            uint32_t max_spin_iters) {
    const size_t n = group_of_tid.size();
    if (n == 0u || n > kMaxParticipants || max_spin_iters > kHardMaxSpinIters) {
        return PoolStatus::InvalidArgument;
    }
    // Compress arbitrary group labels into contiguous 0..G-1 indices.
    std::map<uint32_t, uint32_t> remap;
    std::vector<uint32_t> mapped(n, 0u);
    std::vector<uint32_t> counts;
    for (size_t i = 0; i < n; ++i) {
        auto it = remap.find(group_of_tid[i]);
        if (it == remap.end()) {
            const uint32_t gid = uint32_t(counts.size());
            remap.emplace(group_of_tid[i], gid);
            counts.push_back(1u);
            mapped[i] = gid;
        } else {
            mapped[i] = it->second;
            counts[it->second] += 1u;
        }
    }

    participants_ = uint32_t(n);
    num_groups_ = uint32_t(counts.size());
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
    generations_.store(0u, std::memory_order_relaxed);
    spin_completions_.store(0u, std::memory_order_relaxed);
    futex_sleeps_.store(0u, std::memory_order_relaxed);
    futex_wakes_.store(0u, std::memory_order_relaxed);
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
        if (timeout_ns < uint64_t(room.count())) deadline = start + std::chrono::nanoseconds(timeout_ns);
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
        generations_.fetch_add(1u, std::memory_order_relaxed);
        spin_completions_.fetch_add(1u, std::memory_order_relaxed);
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
        // Two-level CCD arrive: intra-CCD threads update only their local GroupCounter.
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
        generations_.fetch_add(1u, std::memory_order_relaxed);
        spin_completions_.fetch_add(1u, std::memory_order_relaxed);
        if (waiters_.load(std::memory_order_seq_cst) > 0u) {
            futex_wakes_.fetch_add(1u, std::memory_order_relaxed);
            futex_wake_all(&phase_);
        }
        return PoolStatus::Ok;
    }

    // Phase 1: strictly bounded spin before parking.
    for (uint32_t spin = 0; spin < max_spin_iters_; ++spin) {
        const uint32_t now = phase_.load(std::memory_order_acquire);
        if (now != cur_phase) {
            if ((now & kPoisonBit) != 0u) return PoolStatus::Cancelled;
            spin_completions_.fetch_add(1u, std::memory_order_relaxed);
            return PoolStatus::Ok;
        }
        if (timeout_ns && (spin & 63u) == 0 && Clock::now() >= deadline) {
            cancel();
            return PoolStatus::Timeout;
        }
        cpu_relax();
    }

    // Phase 2: futex sleep (seq_cst Dekker ordering prevents lost wakeups).
    waiters_.fetch_add(1u, std::memory_order_seq_cst);
    futex_sleeps_.fetch_add(1u, std::memory_order_relaxed);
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

BoundedSpinBarrier::Stats BoundedSpinBarrier::stats() const {
    Stats s;
    s.generations = generations_.load(std::memory_order_relaxed);
    s.spin_completions = spin_completions_.load(std::memory_order_relaxed);
    s.futex_sleeps = futex_sleeps_.load(std::memory_order_relaxed);
    s.futex_wakes = futex_wakes_.load(std::memory_order_relaxed);
    s.poisoned = is_poisoned();
    return s;
}

PersistentThreadPool::~PersistentThreadPool() { shutdown(); }

PoolStatus PersistentThreadPool::create(const PoolConfig &cfg,
                                        std::unique_ptr<PersistentThreadPool> &out,
                                        std::string &err) {
    out.reset();
    auto pool = std::make_unique<PersistentThreadPool>();
    PoolStatus st = pool->init(cfg, err);
    if (st != PoolStatus::Ok) return st;
    out = std::move(pool);
    return PoolStatus::Ok;
}

PoolStatus PersistentThreadPool::init(const PoolConfig &cfg, std::string &err) {
    if (cfg.num_threads == 0u || cfg.num_threads > BoundedSpinBarrier::kMaxParticipants) {
        err = "num_threads must be in [1, 256]";
        return PoolStatus::InvalidArgument;
    }
    if (cfg.idle_spin_iters > BoundedSpinBarrier::kHardMaxSpinIters ||
        cfg.work_spin_iters > BoundedSpinBarrier::kHardMaxSpinIters) {
        err = "spin iteration bound exceeds hard limit";
        return PoolStatus::InvalidArgument;
    }
    if (!cfg.cpu_ids.empty() && cfg.cpu_ids.size() != cfg.num_threads) {
        err = "cpu_ids length must match num_threads";
        return PoolStatus::InvalidArgument;
    }
    if (!cfg.ccd_groups.empty() && cfg.ccd_groups.size() != cfg.num_threads) {
        err = "ccd_groups length must match num_threads";
        return PoolStatus::InvalidArgument;
    }

    const CpuTopology topo = detect_cpu_topology();
    std::vector<uint32_t> groups(cfg.num_threads, 0u);
    std::vector<uint32_t> cpus;

    if (!cfg.ccd_groups.empty()) {
        groups = cfg.ccd_groups;
    } else if (!topo.allowed_physical_cores.empty()) {
        for (uint32_t t = 0; t < cfg.num_threads; ++t) {
            groups[t] = topo.allowed_physical_cores[t % topo.allowed_physical_cores.size()].ccd_id;
        }
    }

    if (cfg.pin_threads) {
        if (!cfg.cpu_ids.empty()) {
            cpus = cfg.cpu_ids;
        } else {
            if (topo.allowed_physical_cores.size() < cfg.num_threads) {
                err = "pin_threads requested more threads than affinity-allowed physical cores";
                return PoolStatus::AffinityUnavailable;
            }
            cpus.reserve(cfg.num_threads);
            for (uint32_t t = 0; t < cfg.num_threads; ++t) {
                cpus.push_back(topo.allowed_physical_cores[t].cpu_id);
            }
        }
        for (uint32_t c : cpus) {
            if (!cpu_in_process_affinity(c)) {
                err = "requested pin CPU " + std::to_string(c) + " is not in process affinity mask";
                return PoolStatus::AffinityUnavailable;
            }
        }
    }

    PoolStatus st = start_barrier_.init_grouped(groups, cfg.idle_spin_iters);
    if (st != PoolStatus::Ok) {
        err = "failed to initialize start barrier";
        return st;
    }
    st = end_barrier_.init_grouped(groups, cfg.work_spin_iters);
    if (st != PoolStatus::Ok) {
        err = "failed to initialize end barrier";
        return st;
    }

    num_threads_ = cfg.num_threads;
    pin_threads_ = cfg.pin_threads;
    cpu_ids_ = std::move(cpus);
    shutdown_flag_.store(false, std::memory_order_relaxed);
    in_use_.store(false, std::memory_order_relaxed);
    pin_failed_.store(false, std::memory_order_relaxed);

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

    if (pin_threads_ && !cpu_ids_.empty()) {
        if (!pin_current_thread_strict(cpu_ids_[0])) {
            shutdown();
            err = "failed to pin caller thread to CPU " + std::to_string(cpu_ids_[0]);
            return PoolStatus::AffinityUnavailable;
        }
        if (num_threads_ > 1u) {
            // Confirm every worker completed strict pinning before returning Ok.
            PoolStatus sync_st = dispatch_static(0, nullptr, nullptr);
            if (sync_st != PoolStatus::Ok || pin_failed_.load(std::memory_order_acquire)) {
                shutdown();
                err = "worker thread failed strict CPU affinity pinning";
                return PoolStatus::AffinityUnavailable;
            }
        }
    }

    return PoolStatus::Ok;
}

void PersistentThreadPool::shutdown() {
    if (!initialized_) return;
    initialized_ = false;
    if (num_threads_ > 1u && !workers_.empty()) {
        shutdown_flag_.store(true, std::memory_order_release);
        task_fn_ = nullptr;
        task_ctx_ = nullptr;
        task_items_ = 0;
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

void PersistentThreadPool::run_slice(uint32_t tid, int total_items, TaskFn fn, void *ctx) noexcept {
    const int nt = int(num_threads_);
    const int base = total_items / nt;
    const int rem = total_items % nt;
    const int itid = int(tid);
    const int begin = itid * base + std::min(itid, rem);
    const int end = begin + base + (itid < rem ? 1 : 0);
    try {
        if (begin < end) fn(ctx, itid, begin, end);
    } catch (...) {
        // One writer. The end barrier publishes its exception and protects the task context.
        if (!failed_.test_and_set(std::memory_order_relaxed)) failure_ = std::current_exception();
    }
}

void PersistentThreadPool::worker_loop(uint32_t tid) {
    if (pin_threads_ && tid < cpu_ids_.size()) {
        if (!pin_current_thread_strict(cpu_ids_[tid])) {
            pin_failed_.store(true, std::memory_order_release);
        }
    }
    for (;;) {
        PoolStatus st = start_barrier_.arrive_and_wait(tid);
        if (st != PoolStatus::Ok || shutdown_flag_.load(std::memory_order_acquire)) {
            return;
        }
        if (task_fn_) {
            run_slice(tid, task_items_, task_fn_, task_ctx_);
        }
        if (end_barrier_.arrive_and_wait(tid) != PoolStatus::Ok) {
            return;
        }
    }
}

PoolStatus PersistentThreadPool::dispatch_static(int total_items, TaskFn fn, void *ctx) {
    if (!initialized_ || shutdown_flag_.load(std::memory_order_acquire)) {
        return PoolStatus::Cancelled;
    }
    bool expected = false;
    if (!in_use_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return PoolStatus::ReentryForbidden;
    }
    struct Guard {
        std::atomic<bool> &flag;
        ~Guard() { flag.store(false, std::memory_order_release); }
    } guard{in_use_};

    if (start_barrier_.is_poisoned()) return PoolStatus::Cancelled;
    if (fn && (total_items <= 1 || num_threads_ == 1)) {
        try {
            if (total_items > 0) fn(ctx, 0, 0, total_items);
        } catch (...) {
            start_barrier_.cancel();
            end_barrier_.cancel();
            throw;
        }
        return PoolStatus::Ok;
    }

    task_fn_ = fn;
    task_ctx_ = ctx;
    task_items_ = total_items;

    PoolStatus st = start_barrier_.arrive_and_wait(0u);
    if (st != PoolStatus::Ok) {
        end_barrier_.cancel();
        return st;
    }
    if (fn) {
        run_slice(0u, total_items, fn, ctx);
    }
    st = end_barrier_.arrive_and_wait(0u);
    if (failure_) {
        start_barrier_.cancel();
        end_barrier_.cancel();
        std::rethrow_exception(failure_);
    }
    if (st != PoolStatus::Ok) {
        start_barrier_.cancel();
    }
    return st;
}

} // namespace hm::pool
