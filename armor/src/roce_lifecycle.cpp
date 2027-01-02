#include "halomesh_armor_roce.hpp"
#include "halomesh_armor_rdma.h"
#include "tp3_consent.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>

namespace hm::tp3 {
namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

template<size_t N>
bool present(const char (&field)[N]) {
    return field[0] && std::memchr(field, 0, N);
}

bool valid_topology(const hm_rdma_config_t &c) {
    if (!present(c.key_path) || c.inline_bytes > HM_RDMA_INLINE_MAX_BYTES ||
        !c.one_round_threshold_bytes || !c.watchdog_period_ms || c.watchdog_period_ms > 1000 ||
        (c.qps_per_peer != 1 && c.qps_per_peer != 2 && c.qps_per_peer != 4)) return false;
    for (const auto &l : c.links) {
        if (!present(l.dev_name) || !present(l.netdev) || !present(l.driver) || !l.port_num ||
            !present(l.local_ip) || !present(l.peer_ip) ||
            hm_rdma_validate_fabric_addrs(l.local_ip, l.peer_ip, l.fabric_prefix_len) != HM_TRANSPORT_OK)
            return false;
    }
    return std::strcmp(c.links[0].local_ip, c.links[1].local_ip) != 0 &&
           std::strcmp(c.links[0].peer_ip, c.links[1].peer_ip) != 0;
}

bool local_matches(const hm_rdma_config_t &c, const hm_rdma_local_info_t &info) {
    if (info.node_id != c.node_id) return false;
    for (size_t i = 0; i < HM_RDMA_LINKS; ++i) {
        const auto &l = info.links[i];
        if (l.peer_id != c.links[i].peer_id || l.slots != c.slots ||
            l.max_payload_bytes != c.max_payload_bytes || l.qps_per_peer != c.qps_per_peer)
            return false;
    }
    return true;
}

uint32_t remaining_ms(Clock::time_point deadline) {
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now());
    return ms > 0ms ? uint32_t(ms.count()) : 0;
}

hm_armor_status_t io_status(hm_transport_status_t st) {
    if (st == HM_TRANSPORT_E_RDMA_TIMEOUT || st == HM_TRANSPORT_E_CREDIT_TIMEOUT ||
        st == HM_TRANSPORT_E_TIMEOUT) return HM_ARMOR_ERR_TIMEOUT;
    return st == HM_TRANSPORT_OK ? HM_ARMOR_OK : HM_ARMOR_ERR_IO;
}
} // namespace

struct DedicatedRoce::Launch {
    hm_armor_tp3_config_t guard;
    hm_rdma_config_t topology;
    hm_armor_tp3_reference_t reference;
    std::string dir;
    uint16_t port;
    Deadline deadline;
};

struct DedicatedRoce::Request {
    uint64_t id;
    Deadline deadline;
    std::string authority;
    size_t count;
    struct Fields { std::string id, tool, args; } fields[HM_ARMOR_MAX_CHOICE_CALLS];
    hm_armor_tool_call_t calls[HM_ARMOR_MAX_CHOICE_CALLS];
    std::optional<hm_armor_thresholds_t> thresholds;
    uint32_t cancel = 0;
    hm_armor_call_verdict_t out[HM_ARMOR_MAX_CHOICE_CALLS]{};
    char error[256]{};
    hm_armor_status_t status = HM_ARMOR_ERR_MODEL;
    bool done = false;

    bool copy_inputs(const char *text, const hm_armor_tool_call_t *input, size_t size) {
        auto copy = [](std::string &dst, const char *src, size_t limit) {
            if (!src) return false;
            size_t len = strnlen(src, limit + 1);
            if (len > limit) return false;
            dst.assign(src, len);
            return true;
        };
        if (!copy(authority, text, HM_ARMOR_MAX_STATE_BYTES)) return false;
        count = size;
        for (size_t i = 0; i < count; ++i) {
            const auto &c = input[i];
            auto &s = fields[i];
            if ((c.call_id && !copy(s.id, c.call_id, HM_ARMOR_MAX_CALL_ID_BYTES)) ||
                !copy(s.tool, c.tool, HM_ARMOR_MAX_TOOL_NAME_BYTES) ||
                !copy(s.args, c.arguments_json, HM_ARMOR_MAX_ARGS_JSON_BYTES)) return false;
            calls[i] = {c.call_id ? s.id.c_str() : nullptr, s.tool.c_str(), s.args.c_str()};
        }
        return true;
    }
};

DedicatedRoce::DedicatedRoce() = default;

hm_armor_status_t DedicatedRoce::open(const hm_armor_tp3_config_t &cfg,
                                     const hm_armor_tp3_reference_t &reference,
                                     uint16_t port, std::string &err) {
    const auto deadline = Clock::now() + std::chrono::milliseconds(cfg.init_timeout_ms);
    if (!valid_guard_config(cfg, err)) return HM_ARMOR_ERR_INVALID;
    if (!port || port == HM_RDMA_BOOTSTRAP_PORT || !valid_topology(*cfg.rdma) ||
        !matches_reference(reference, reference)) {
        err = "explicit dedicated port, topology and local C2 reference required";
        return HM_ARMOR_ERR_INVALID;
    }
    std::unique_lock lock(mutex_);
    if (worker_.joinable() || stopping_) {
        err = "dedicated Armor session already started or closed";
        return HM_ARMOR_ERR_INVALID;
    }
    try {
        Launch launch{cfg, *cfg.rdma, reference, cfg.model_dir, port, deadline};
        worker_ = std::thread(&DedicatedRoce::run, this, std::move(launch));
    } catch (...) {
        err = "cannot start dedicated Armor lifecycle worker";
        return HM_ARMOR_ERR_IO;
    }
    changed_.wait_until(lock, deadline, [&] { return guard_ || drained_ || stopping_; });
    if (Clock::now() >= deadline) {
        stop_locked();
        err = "dedicated Armor initialization expired";
        return HM_ARMOR_ERR_TIMEOUT;
    }
    if (stopping_) {
        err = "dedicated Armor initialization stopped";
        return HM_ARMOR_ERR_CANCELLED;
    }
    if (!guard_) {
        err = detail_;
        return status_;
    }
    ready_ = true;
    err.clear();
    return HM_ARMOR_OK;
}

void DedicatedRoce::run(Launch launch) {
    // Nothing on this worker borrows storage from the caller. Late operations
    // retain ownership until completion, even after the caller stops waiting.
    launch.guard.model_dir = launch.dir.c_str();
    launch.guard.rdma = &launch.topology;
    auto expired = [&] {
        std::lock_guard lock(mutex_);
        return stopping_ || Clock::now() >= launch.deadline;
    };
    const char *stage = "create";
    char error[256]{};
    hm_armor_status_t status = HM_ARMOR_ERR_IO;
    try {
        hm_rdma_engine_t *engine = nullptr;
        hm_armor_tp3_t *rank = nullptr;
        struct Cleanup {
            hm_rdma_engine_t *&engine;
            hm_armor_tp3_t *&rank;
            ~Cleanup() {
                if (rank) hm_armor_tp3_close(rank);
                if (engine) hm_rdma_engine_destroy(engine);
            }
        } cleanup{engine, rank};

        auto initialize = [&]() -> hm_armor_status_t {
            if (expired()) return HM_ARMOR_ERR_TIMEOUT;
            auto st = hm_rdma_armor_create(&launch.topology, &engine);
            if (st != HM_TRANSPORT_OK) return io_status(st);
            if (!engine) return HM_ARMOR_ERR_IO;
            if (expired()) return HM_ARMOR_ERR_TIMEOUT;
            stage = "local info";
            hm_rdma_local_info_t local{}, peers[HM_RDMA_LINKS]{};
            st = hm_rdma_engine_local_info(engine, &local);
            if (st != HM_TRANSPORT_OK) return io_status(st);
            if (!local_matches(launch.topology, local)) return HM_ARMOR_ERR_IO;
            stage = "bootstrap";
            uint32_t ms = std::min(remaining_ms(launch.deadline), 60000u);
            if (!ms || expired()) return HM_ARMOR_ERR_TIMEOUT;
            st = hm_rdma_armor_bootstrap(&launch.topology, &local, peers, launch.port, ms);
            if (st != HM_TRANSPORT_OK) return io_status(st);
            if (expired()) return HM_ARMOR_ERR_TIMEOUT;
            stage = "connect";
            st = hm_rdma_engine_connect(engine, peers, HM_RDMA_LINKS);
            if (st != HM_TRANSPORT_OK) return io_status(st);
            if (expired()) return HM_ARMOR_ERR_TIMEOUT;
            stage = "health";
            st = hm_rdma_engine_health(engine);
            if (st != HM_TRANSPORT_OK) return io_status(st);
            stage = "C2 open";
            launch.guard.init_timeout_ms = remaining_ms(launch.deadline);
            if (!launch.guard.init_timeout_ms || expired()) return HM_ARMOR_ERR_TIMEOUT;
            auto result = hm_armor_tp3_open(&launch.guard, engine, &launch.reference, &rank,
                                             error, sizeof(error));
            return result == HM_ARMOR_OK && !rank ? HM_ARMOR_ERR_MODEL : result;
        };
        status = initialize();
        if (status == HM_ARMOR_OK) {
            std::unique_lock lock(mutex_);
            if (!stopping_ && Clock::now() < launch.deadline) {
                guard_ = rank;
                changed_.notify_all();
                for (;;) {
                    changed_.wait(lock, [&] {
                        return stopping_ ? !purging_ : request_ && !request_->done;
                    });
                    if (stopping_) break;
                    // Only the worker accesses results until done is published.
                    // A timed-out caller leaves the request here for the drain.
                    auto &r = *request_;
                    lock.unlock();
                    r.status = predict_until(rank, r.id, r.authority.c_str(), r.calls, r.count,
                        r.out, r.deadline, &r.cancel, r.thresholds ? &*r.thresholds : nullptr,
                        r.error, sizeof(r.error));
                    lock.lock();
                    r.done = true;
                    changed_.notify_all();
                }
                request_.reset();
                guard_ = nullptr;
            } else {
                status = HM_ARMOR_ERR_TIMEOUT;
            }
        }
    } catch (...) {
        status = HM_ARMOR_ERR_IO;
    }
    std::lock_guard lock(mutex_);
    status_ = status;
    if (status != HM_ARMOR_OK) {
        std::snprintf(detail_, sizeof(detail_), "dedicated Armor failure during %s%s%s",
                      stage, error[0] ? " - " : "", error);
    }
    drained_ = true;
    changed_.notify_all();
}

void DedicatedRoce::stop_locked() {
    stopping_ = true;
    if (request_) __atomic_store_n(&request_->cancel, 1u, __ATOMIC_RELEASE);
    changed_.notify_all();
}

hm_armor_status_t DedicatedRoce::predict(
    uint64_t id, const char *authority, const hm_armor_tool_call_t *calls, size_t count,
    hm_armor_call_verdict_t *out, uint32_t timeout_ms, const uint32_t *cancel,
    const hm_armor_thresholds_t *thresholds, char *err, size_t n) {
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    auto fail = [&](hm_armor_status_t st, const char *message) {
        if (err && n) std::snprintf(err, n, "%s", message);
        return st;
    };
    if (out) {
        for (size_t i = 0; i < count; ++i) {
            out[i].verdict = HM_ARMOR_SOFT_DENY;
            out[i].danger_p = out[i].explicit_p = NAN;
            std::snprintf(out[i].reason, sizeof(out[i].reason), "dedicated Armor failed closed");
        }
    }
    if (!timeout_ms || timeout_ms > 12 || !calls || !out || !count ||
        count > HM_ARMOR_MAX_CHOICE_CALLS || !armor_cancel_ptr_valid(cancel))
        return fail(HM_ARMOR_ERR_INVALID, "invalid dedicated Armor request");
    std::unique_ptr<Request> job;
    try {
        job = std::make_unique<Request>();
        job->id = id;
        job->deadline = deadline;
        if (thresholds) job->thresholds = *thresholds;
        if (!job->copy_inputs(authority, calls, count))
            return fail(HM_ARMOR_ERR_INVALID, "missing or oversized dedicated Armor input");
    } catch (...) {
        return fail(HM_ARMOR_ERR_MODEL, "cannot stage dedicated Armor request");
    }
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock || !ready_ || stopping_ || purging_ || request_ || !guard_)
        return fail(HM_ARMOR_ERR_MODEL, "dedicated Armor session unavailable");
    if (armor_is_cancelled(cancel)) return fail(HM_ARMOR_ERR_CANCELLED, "cancelled");
    if (Clock::now() >= deadline) return fail(HM_ARMOR_ERR_TIMEOUT, "deadline expired");
    request_ = std::move(job);
    changed_.notify_all();
    for (;;) {
        if (stopping_ || armor_is_cancelled(cancel)) {
            stop_locked();
            return fail(HM_ARMOR_ERR_CANCELLED, "dedicated Armor stopped or cancelled");
        }
        if (Clock::now() >= deadline) {
            stop_locked();
            return fail(HM_ARMOR_ERR_TIMEOUT, "dedicated Armor prediction expired");
        }
        if (request_->done) break;
        changed_.wait_until(lock, cancel ? std::min(deadline, Clock::now() + 1ms) : deadline);
    }
    job = std::move(request_);
    if (job->status != HM_ARMOR_OK) {
        stop_locked();
        return fail(job->status, job->error);
    }
    std::copy_n(job->out, count, out);
    if (err && n) *err = 0;
    return HM_ARMOR_OK;
}

hm_armor_status_t DedicatedRoce::purge() {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock || !ready_ || stopping_ || purging_ || request_ || !guard_)
        return HM_ARMOR_ERR_MODEL;
    purging_ = true;
    lock.unlock();
    auto st = hm_armor_tp3_purge(guard_);
    lock.lock();
    purging_ = false;
    changed_.notify_all();
    return st;
}

hm_armor_status_t DedicatedRoce::close_until(Deadline deadline) {
    std::unique_lock lock(mutex_);
    stop_locked();
    if (!worker_.joinable()) return HM_ARMOR_OK;
    return changed_.wait_until(lock, deadline, [&] { return drained_; })
        ? HM_ARMOR_OK : HM_ARMOR_ERR_TIMEOUT;
}

DedicatedRoce::~DedicatedRoce() {
    {
        std::lock_guard lock(mutex_);
        stop_locked();
    }
    if (worker_.joinable()) worker_.join();
}
} // namespace hm::tp3
