#pragma once

#include "halomesh_armor_tp3.h"

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace hm::tp3 {

// One dedicated engine and verified C2 guard per rank. Single-use, no raw engine
// access. Keep the owner alive until close_until succeeds. Destruction joins the
// worker and is a final drain, never a way to cancel a blocked verbs operation.
class DedicatedRoce final {
public:
    using Deadline = std::chrono::steady_clock::time_point;
    DedicatedRoce();
    DedicatedRoce(const DedicatedRoce &) = delete;
    DedicatedRoce &operator=(const DedicatedRoce &) = delete;
    ~DedicatedRoce();

    // One init_timeout_ms covers creation, bootstrap, connection and exactness probe.
    hm_armor_status_t open(const hm_armor_tp3_config_t &cfg,
                           const hm_armor_tp3_reference_t &reference,
                           uint16_t bootstrap_port, std::string &err);
    // One request at a time. A timeout or cancellation in flight retires this
    // session. Caller buffers may be released immediately after return.
    hm_armor_status_t predict(uint64_t id, const char *authority,
                              const hm_armor_tool_call_t *calls, size_t count,
                              hm_armor_call_verdict_t *out, uint32_t timeout_ms,
                              const uint32_t *cancel, const hm_armor_thresholds_t *thresholds,
                              char *err, size_t n);
    hm_armor_status_t purge();
    // Immediately revoke admission. On timeout, retry the drain on this owner.
    hm_armor_status_t close_until(Deadline deadline);

private:
    struct Launch;
    void run(Launch launch);
    struct Request;
    void stop_locked();
    std::unique_ptr<Request> request_;

    std::mutex mutex_;
    std::condition_variable changed_;
    std::thread worker_;
    hm_armor_tp3_t *guard_ = nullptr;
    bool ready_ = false, purging_ = false, stopping_ = false, drained_ = false;
    hm_armor_status_t status_ = HM_ARMOR_ERR_MODEL;
    char detail_[384]{};
};

} // namespace hm::tp3
