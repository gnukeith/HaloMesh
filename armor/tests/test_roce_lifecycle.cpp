// Link test-only lifecycle calls instead of verbs. No model or predicted scores are simulated.
#include "halomesh_armor_roce.hpp"
#include "halomesh_armor_rdma.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <semaphore>
#include <thread>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); std::abort(); } } while (false)

using namespace std::chrono_literals;
using hm::tp3::DedicatedRoce;
using Clock = std::chrono::steady_clock;

namespace {
constexpr uint16_t port = HM_RDMA_BOOTSTRAP_PORT + 1;
enum Step { None, Create, Info, Bootstrap, Connect, Health, Open, Predict, Purge, Destroy };
struct Scenario {
    Step fail = None, block = None;
    std::binary_semaphore entered{0}, resume{0};
    std::string order;
    std::atomic<unsigned> closed{0}, destroyed{0};
    hm_rdma_config_t topology{};
    hm_armor_tp3_config_t cfg{"synthetic-model", 1, 1, 2048, 3000, &topology};
    hm_armor_tp3_reference_t reference{};
    uint32_t bootstrap_budget = 0;
    bool bad_info = false;

    Scenario() {
        topology.node_id = cfg.rank;
        topology.link_count = 2;
        topology.slots = 8;
        topology.qps_per_peer = 2;
        topology.max_payload_bytes = 2048 * 7680 * 2;
        topology.collective_timeout_ns = 2000000;
        topology.watchdog_period_ms = 5;
        topology.one_round_threshold_bytes = 4096;
        std::strcpy(topology.key_path, "synthetic-path");
        for (unsigned i = 0; i < 2; ++i) {
            auto &l = topology.links[i];
            l.peer_id = 2 * i;
            l.port_num = 1;
            l.fabric_prefix_len = 30;
            std::strcpy(l.driver, "test-driver");
            std::strcpy(l.netdev, i ? "net-b" : "net-a");
            std::strcpy(l.dev_name, i ? "dev-b" : "dev-a");
            std::strcpy(l.local_ip, i ? "local-b" : "local-a");
            std::strcpy(l.peer_ip, i ? "peer-b" : "peer-a");
        }
        reference.n_logits = 16;
        for (float &p : reference.probs) p = 0.25f;
    }

    bool step(Step s, char code) {
        order += code;
        if (block == s) {
            entered.release();
            resume.acquire();
        }
        return fail != s;
    }
    hm_rdma_engine_t *engine() { return reinterpret_cast<hm_rdma_engine_t *>(this); }
    hm_armor_tp3_t *guard() { return reinterpret_cast<hm_armor_tp3_t *>(this); }
};
Scenario *test;
} // namespace

extern "C" hm_transport_status_t hm_rdma_validate_fabric_addrs(
    const char *local, const char *peer, uint8_t prefix) {
    return prefix == 30 && std::strncmp(local, "local-", 6) == 0 &&
        std::strncmp(peer, "peer-", 5) == 0 ? HM_TRANSPORT_OK : HM_TRANSPORT_E_CONFINEMENT;
}

extern "C" hm_transport_status_t hm_rdma_armor_create(
    const hm_rdma_config_t *cfg, hm_rdma_engine_t **out) {
    CHECK(cfg != &test->topology && !std::memcmp(cfg, &test->topology, sizeof(*cfg)));
    if (!test->step(Create, 'C')) return HM_TRANSPORT_E_RDMA_INIT;
    *out = test->engine();
    return HM_TRANSPORT_OK;
}

extern "C" hm_transport_status_t hm_rdma_engine_local_info(
    const hm_rdma_engine_t *engine, hm_rdma_local_info_t *info) {
    CHECK(engine == test->engine());
    if (!test->step(Info, 'I')) return HM_TRANSPORT_E_RDMA_PORT_DOWN;
    info->node_id = 1;
    for (unsigned i = 0; i < 2; ++i) {
        auto &l = info->links[i];
        l.peer_id = 2 * i;
        l.slots = test->bad_info ? 7 : 8;
        l.max_payload_bytes = 2048 * 7680 * 2;
        l.qps_per_peer = 2;
    }
    return HM_TRANSPORT_OK;
}

extern "C" hm_transport_status_t hm_rdma_armor_bootstrap(
    const hm_rdma_config_t *cfg, const hm_rdma_local_info_t *info,
    hm_rdma_local_info_t *peers, uint16_t selected, uint32_t ms) {
    CHECK(info->node_id == 1 && cfg->node_id == 1 && selected == port);
    CHECK(ms && ms <= test->cfg.init_timeout_ms && ms <= 60000);
    test->bootstrap_budget = ms;
    if (!test->step(Bootstrap, 'B')) return HM_TRANSPORT_E_AUTH;
    peers[0].node_id = 2;
    peers[1].node_id = 0;
    return HM_TRANSPORT_OK;
}

extern "C" hm_transport_status_t hm_rdma_engine_connect(
    hm_rdma_engine_t *engine, const hm_rdma_local_info_t *peers, uint32_t n) {
    CHECK(engine == test->engine() && n == 2 && peers[0].node_id == 2 && peers[1].node_id == 0);
    return test->step(Connect, 'K') ? HM_TRANSPORT_OK : HM_TRANSPORT_E_RDMA_TIMEOUT;
}

extern "C" hm_transport_status_t hm_rdma_engine_health(const hm_rdma_engine_t *engine) {
    CHECK(engine == test->engine());
    return test->step(Health, 'H') ? HM_TRANSPORT_OK : HM_TRANSPORT_E_RDMA_QP;
}

extern "C" hm_armor_status_t hm_armor_tp3_open(
    const hm_armor_tp3_config_t *cfg, hm_rdma_engine_t *engine,
    const hm_armor_tp3_reference_t *ref, hm_armor_tp3_t **out, char *, size_t) {
    CHECK(engine == test->engine() && cfg->rdma != &test->topology);
    CHECK(cfg->model_dir != test->cfg.model_dir && !std::strcmp(cfg->model_dir, "synthetic-model"));
    CHECK(ref != &test->reference && ref->n_logits == 16);
    CHECK(cfg->init_timeout_ms && cfg->init_timeout_ms <= test->bootstrap_budget);
    CHECK(cfg->rdma->collective_timeout_ns == 2000000);
    if (!test->step(Open, 'O')) return HM_ARMOR_ERR_NUMERIC;
    *out = test->guard();
    return HM_ARMOR_OK;
}

extern "C" hm_armor_status_t hm_armor_tp3_purge(hm_armor_tp3_t *rank) {
    CHECK(rank == test->guard());
    test->step(Purge, 'P');
    return HM_ARMOR_OK;
}

namespace hm::tp3 {
hm_armor_status_t predict_until(
    hm_armor_tp3_t *rank, uint64_t id, const char *text, const hm_armor_tool_call_t *calls,
    size_t count, hm_armor_call_verdict_t *, Clock::time_point deadline,
    const uint32_t *cancel, const hm_armor_thresholds_t *thresholds, char *, size_t) noexcept {
    CHECK(rank == test->guard() && deadline <= Clock::now() + 12ms && count == 1 && id == 2);
    test->step(Predict, 'F');
    CHECK(!std::strcmp(text, "Read") && !std::strcmp(calls[0].call_id, "view"));
    CHECK(!std::strcmp(calls[0].tool, "read_file") && !std::strcmp(calls[0].arguments_json, "{}"));
    if (test->block == Predict) {
        CHECK(__atomic_load_n(cancel, __ATOMIC_ACQUIRE));
        CHECK(thresholds && thresholds->read_allow_min == 0.75f);
    }
    return HM_ARMOR_ERR_TIMEOUT;
}
} // namespace hm::tp3

extern "C" void hm_armor_tp3_close(hm_armor_tp3_t *rank) {
    CHECK(rank == test->guard() && ++test->closed == 1 && !test->destroyed);
    test->order += 'X';
}

extern "C" void hm_rdma_engine_destroy(hm_rdma_engine_t *engine) {
    CHECK(engine == test->engine() && ++test->destroyed == 1);
    test->step(Destroy, 'D');
}

int main() {
    std::string err;
    {
        Scenario s;
        test = &s;
        auto bad = [&](uint16_t p) {
            DedicatedRoce owner;
            CHECK(owner.open(s.cfg, s.reference, p, err) == HM_ARMOR_ERR_INVALID);
            CHECK(!err.empty() && s.order.empty());
        };
        bad(0);
        bad(HM_RDMA_BOOTSTRAP_PORT);
        s.topology.collective_timeout_ns = 12000000;
        bad(port);
        s.topology.collective_timeout_ns = 2000000;
        s.topology.max_payload_bytes -= 4;
        bad(port);
        s.topology.max_payload_bytes += 4;
        s.topology.links[1].peer_id = 0;
        bad(port);
        s.topology.links[1].peer_id = 2;
        s.topology.links[0].fabric_prefix_len = 0;
        bad(port);
        s.topology.links[0].fabric_prefix_len = 30;
        std::memset(s.topology.links[1].dev_name, 'x', sizeof(s.topology.links[1].dev_name));
        bad(port);
    }
    for (auto [step, order] : {std::pair{Create,"C"}, {Info,"CID"}, {Bootstrap,"CIBD"},
                              {Connect,"CIBKD"}, {Health,"CIBKHD"}, {Open,"CIBKHOD"}}) {
        Scenario s;
        test = &s;
        s.fail = step;
        DedicatedRoce owner;
        const auto status = owner.open(s.cfg, s.reference, port, err);
        CHECK(status == (step == Connect ? HM_ARMOR_ERR_TIMEOUT :
                         step == Open ? HM_ARMOR_ERR_NUMERIC : HM_ARMOR_ERR_IO));
        CHECK(!err.empty() && owner.purge() != HM_ARMOR_OK);
        CHECK(owner.close_until(Clock::now() + 1s) == HM_ARMOR_OK);
        CHECK(s.order == order);
    }
    {
        Scenario s;
        test = &s;
        s.bad_info = true;
        DedicatedRoce owner;
        CHECK(owner.open(s.cfg, s.reference, port, err) != HM_ARMOR_OK);
        CHECK(owner.close_until(Clock::now() + 1s) == HM_ARMOR_OK);
        CHECK(s.order == "CID");
    }
    for (auto [step, order] : {std::pair{Create,"CD"}, {Connect,"CIBKD"}, {Open,"CIBKHOXD"}}) {
        Scenario s;
        test = &s;
        s.cfg.init_timeout_ms = 40;
        s.block = step;
        DedicatedRoce owner;
        const auto start = Clock::now();
        CHECK(owner.open(s.cfg, s.reference, port, err) == HM_ARMOR_ERR_TIMEOUT);
        CHECK(Clock::now() - start < 1s && s.entered.try_acquire());
        CHECK(!s.destroyed && owner.purge() != HM_ARMOR_OK);
        CHECK(owner.close_until(Clock::now() + 2ms) == HM_ARMOR_ERR_TIMEOUT);
        s.resume.release();
        CHECK(owner.close_until(Clock::now() + 1s) == HM_ARMOR_OK);
        CHECK(s.order == order && owner.purge() != HM_ARMOR_OK);
    }
    {
        Scenario s;
        test = &s;
        DedicatedRoce owner;
        CHECK(owner.open(s.cfg, s.reference, port, err) == HM_ARMOR_OK);
        CHECK(owner.open(s.cfg, s.reference, port, err) != HM_ARMOR_OK);
        hm_armor_call_verdict_t out{};
        hm_armor_tool_call_t call{"view", "read_file", "{}"};
        CHECK(owner.predict(2, "Read", &call, 1, &out, 13, nullptr, nullptr, nullptr, 0)
              == HM_ARMOR_ERR_INVALID);
        CHECK(out.verdict == HM_ARMOR_SOFT_DENY);
        uint32_t cancelled = 1;
        CHECK(owner.predict(2, "Read", &call, 1, &out, 12, &cancelled, nullptr, nullptr, 0)
              == HM_ARMOR_ERR_CANCELLED);
        std::string oversized(HM_ARMOR_MAX_ARGS_JSON_BYTES + 1, 'x');
        call.arguments_json = oversized.c_str();
        CHECK(owner.predict(2, "Read", &call, 1, &out, 12, nullptr, nullptr, nullptr, 0)
              == HM_ARMOR_ERR_INVALID);
        CHECK(out.verdict == HM_ARMOR_SOFT_DENY && std::isnan(out.danger_p));
        s.block = Purge;
        std::jthread user([&] { CHECK(owner.purge() == HM_ARMOR_OK); });
        CHECK(s.entered.try_acquire_for(1s));
        CHECK(owner.close_until(Clock::now() + 2ms) == HM_ARMOR_ERR_TIMEOUT);
        CHECK(!s.closed && !s.destroyed && owner.purge() != HM_ARMOR_OK);
        s.resume.release();
        user.join();
        CHECK(owner.close_until(Clock::now() + 1s) == HM_ARMOR_OK);
        CHECK(owner.close_until(Clock::now() + 1s) == HM_ARMOR_OK);
        CHECK(s.order == "CIBKHOPXD");
    }
    {
        Scenario s;
        test = &s;
        s.block = Destroy;
        DedicatedRoce owner;
        CHECK(owner.open(s.cfg, s.reference, port, err) == HM_ARMOR_OK);
        hm_armor_call_verdict_t out{};
        hm_armor_tool_call_t call{"view", "read_file", "{}"};
        CHECK(owner.predict(2, "Read", &call, 1, &out, 12, nullptr, nullptr, nullptr, 0)
              == HM_ARMOR_ERR_TIMEOUT);
        CHECK(out.verdict == HM_ARMOR_SOFT_DENY && std::isnan(out.explicit_p));
        CHECK(owner.close_until(Clock::now() + 5ms) == HM_ARMOR_ERR_TIMEOUT);
        CHECK(s.entered.try_acquire_for(1s));
        s.resume.release();
        CHECK(owner.close_until(Clock::now() + 1s) == HM_ARMOR_OK);
        CHECK(s.order == "CIBKHOFXD");
    }
    enum class End { Timeout, Cancel, Close };
    for (auto end : {End::Timeout, End::Cancel, End::Close}) {
        Scenario s;
        test = &s;
        s.block = Predict;
        DedicatedRoce owner;
        CHECK(owner.open(s.cfg, s.reference, port, err) == HM_ARMOR_OK);
        std::binary_semaphore returned{0};
        uint32_t cancel = 0;
        std::jthread predictor([&] {
            hm_armor_call_verdict_t out{};
            char text[] = "Read", name[] = "read_file", id[] = "view", args[] = "{}";
            hm_armor_tool_call_t call{id, name, args};
            hm_armor_thresholds_t thresholds{};
            thresholds.read_allow_min = 0.75f;
            CHECK(owner.predict(2, text, &call, 1, &out, 12, end == End::Cancel ? &cancel : nullptr,
                                &thresholds, nullptr, 0)
                  == (end == End::Timeout ? HM_ARMOR_ERR_TIMEOUT : HM_ARMOR_ERR_CANCELLED));
            CHECK(out.verdict == HM_ARMOR_SOFT_DENY && std::isnan(out.danger_p));
            text[0] = name[0] = id[0] = args[0] = 0;
            thresholds.read_allow_min = 0;
            returned.release();
        });
        CHECK(s.entered.try_acquire_for(1s));
        if (end == End::Cancel) __atomic_store_n(&cancel, 1u, __ATOMIC_RELEASE);
        if (end == End::Close)
            CHECK(owner.close_until(Clock::now() + 1ms) == HM_ARMOR_ERR_TIMEOUT);
        CHECK(returned.try_acquire_for(150ms));
        predictor.join();
        CHECK(!s.closed && !s.destroyed);
        __atomic_store_n(&cancel, 0u, __ATOMIC_RELEASE);
        s.resume.release();
        CHECK(owner.purge() != HM_ARMOR_OK);
        CHECK(owner.close_until(Clock::now() + 1s) == HM_ARMOR_OK);
        CHECK(s.order == "CIBKHOFXD");
    }
    std::puts("dedicated RoCE lifecycle, deadlines, late-result isolation and teardown passed");
}
