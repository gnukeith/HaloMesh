#include "tp3_consent.hpp"
#include "tp3_stock_transport.hpp"

#include <cmath>
#include <cstdio>

struct hm_armor_tp3 {
    std::unique_ptr<hm::tp3::RoceTp3Transport> data, control;
    hm::tp3::ConsentRank model;
};

namespace {
using Clock = std::chrono::steady_clock;
using namespace hm::tp3;

hm_armor_status_t fail(hm_armor_status_t st, char *err, size_t n, const char *msg) {
    if (err && n) std::snprintf(err, n, "%s", msg);
    return st;
}

bool same_engine(const hm_rdma_config_t &cfg, const hm_rdma_local_info_t &local) {
    if (local.node_id != cfg.node_id) return false;
    for (size_t i = 0; i < HM_RDMA_LINKS; ++i) {
        const auto &l = local.links[i];
        if (l.peer_id != cfg.links[i].peer_id || l.slots != cfg.slots ||
            l.max_payload_bytes != cfg.max_payload_bytes) return false;
    }
    return true;
}
} // namespace

extern "C" hm_armor_status_t hm_armor_tp3_bootstrap(
    const hm_armor_tp3_config_t *cfg, const hm_rdma_local_info_t *local,
    hm_rdma_local_info_t peers[HM_RDMA_LINKS], uint32_t timeout_ms, char *err, size_t n) try {
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    if (!cfg || !local || !peers || !timeout_ms || timeout_ms > 60000)
        return fail(HM_ARMOR_ERR_INVALID, err, n, "explicit stock bootstrap timeout required");
    std::string detail;
    if (!valid_guard_config(*cfg, detail))
        return fail(HM_ARMOR_ERR_INVALID, err, n, detail.c_str());
    if (!same_engine(*cfg->rdma, *local))
        return fail(HM_ARMOR_ERR_INVALID, err, n, "engine differs from approved configuration");
    hm_rdma_local_info_t staged[HM_RDMA_LINKS]{};
    auto st = hm_rdma_engine_bootstrap(cfg->rdma, local, staged, timeout_ms);
    if (Clock::now() >= deadline || st == HM_TRANSPORT_E_TIMEOUT || st == HM_TRANSPORT_E_RDMA_TIMEOUT)
        return fail(HM_ARMOR_ERR_TIMEOUT, err, n, "stock bootstrap expired");
    if (st != HM_TRANSPORT_OK)
        return fail(HM_ARMOR_ERR_IO, err, n, "stock bootstrap failed");
    std::copy_n(staged, HM_RDMA_LINKS, peers);
    return HM_ARMOR_OK;
} catch (...) {
    return fail(HM_ARMOR_ERR_IO, err, n, "stock bootstrap exception");
}

extern "C" hm_armor_status_t hm_armor_tp3_open(
    const hm_armor_tp3_config_t *cfg, hm_rdma_engine_t *engine,
    const hm_armor_tp3_reference_t *reference, hm_armor_tp3_t **out, char *err, size_t n) try {
    if (out) *out = nullptr;
    if (!cfg || !engine || !out || !reference || !matches_reference(*reference, *reference))
        return fail(HM_ARMOR_ERR_INVALID, err, n, "connected engine and local C2 reference required");
    auto deadline = Clock::now() + std::chrono::milliseconds(cfg->init_timeout_ms);
    std::string detail;
    if (!valid_guard_config(*cfg, detail))
        return fail(HM_ARMOR_ERR_INVALID, err, n, detail.c_str());
    hm_rdma_local_info_t info{};
    if (hm_rdma_engine_local_info(engine, &info) != HM_TRANSPORT_OK ||
        !same_engine(*cfg->rdma, info))
        return fail(HM_ARMOR_ERR_INVALID, err, n, "engine differs from approved configuration");
    auto handle = std::make_unique<hm_armor_tp3>();
    for (auto *stream : {&handle->data, &handle->control}) {
        if (create_stock_rdma_transport(cfg->rank, engine, *cfg->rdma, *stream, detail, true) !=
            Tp3Status::Ok || (*stream)->check_health(cfg->rank, detail) != Tp3Status::Ok)
            return fail(HM_ARMOR_ERR_IO, err, n, detail.c_str());
    }
    auto st = handle->model.open(*cfg, *handle->data, *handle->control, *reference, deadline, detail);
    if (Clock::now() >= deadline)
        return fail(HM_ARMOR_ERR_TIMEOUT, err, n, "TP3 initialization deadline exceeded");
    if (st != HM_ARMOR_OK) return fail(st, err, n, detail.c_str());
    *out = handle.release();
    return HM_ARMOR_OK;
} catch (...) {
    return fail(HM_ARMOR_ERR_LOAD, err, n, "TP3 open failed");
}

extern "C" hm_armor_status_t hm_armor_tp3_predict(
    hm_armor_tp3_t *rank, uint64_t id, const char *authority,
    const hm_armor_tool_call_t *calls, size_t count, hm_armor_call_verdict_t *out,
    uint32_t timeout_ms, const uint32_t *cancel, const hm_armor_thresholds_t *thresholds,
    char *err, size_t n) {
    auto deadline = timeout_ms && timeout_ms <= 12
        ? Clock::now() + std::chrono::milliseconds(timeout_ms) : Clock::time_point{};
    return hm::tp3::predict_until(rank, id, authority, calls, count, out, deadline,
                                  cancel, thresholds, err, n);
}

hm_armor_status_t hm::tp3::predict_until(
    hm_armor_tp3_t *rank, uint64_t id, const char *authority,
    const hm_armor_tool_call_t *calls, size_t count, hm_armor_call_verdict_t *out,
    Clock::time_point deadline, const uint32_t *cancel, const hm_armor_thresholds_t *thresholds,
    char *err, size_t n) noexcept try {
    if (out) {
        for (size_t i = 0; i < count; ++i) {
            out[i].verdict = HM_ARMOR_SOFT_DENY;
            out[i].danger_p = out[i].explicit_p = NAN;
            std::snprintf(out[i].reason, sizeof(out[i].reason), "TP3 guard failed closed");
        }
    }
    if (!rank || !out || deadline == Clock::time_point{} || !armor_cancel_ptr_valid(cancel))
        return fail(HM_ARMOR_ERR_INVALID, err, n, "invalid TP3 handle, output or live timeout");
    hm_armor_call_verdict_t staged[HM_ARMOR_MAX_CHOICE_CALLS]{};
    std::string detail;
    auto st = rank->model.predict(id, authority, calls, count, staged, deadline, cancel,
                                  thresholds, detail);
    if (st != HM_ARMOR_OK) return fail(st, err, n, detail.c_str());
    if (armor_is_cancelled(cancel))
        return fail(HM_ARMOR_ERR_CANCELLED, err, n, "cancelled before TP3 result commit");
    if (Clock::now() >= deadline)
        return fail(HM_ARMOR_ERR_TIMEOUT, err, n, "late TP3 result discarded");
    std::copy_n(staged, count, out);
    return HM_ARMOR_OK;
} catch (...) {
    return fail(HM_ARMOR_ERR_MODEL, err, n, "TP3 prediction failed");
}

extern "C" hm_armor_status_t hm_armor_tp3_purge(hm_armor_tp3_t *rank) try {
    return rank ? rank->model.purge() : HM_ARMOR_ERR_INVALID;
} catch (...) {
    return HM_ARMOR_ERR_MODEL;
}

extern "C" void hm_armor_tp3_close(hm_armor_tp3_t *rank) { delete rank; }
