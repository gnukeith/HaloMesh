// Real production archives. No link doubles, credentials, network or verbs.
#include "halomesh_armor_roce.hpp"
#include <cmath>
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (false)

int main() {
    hm::tp3::DedicatedRoce owner;
    std::string err;
    hm_rdma_config_t topology{};
    topology.link_count = 2;
    topology.links[0].peer_id = 1;
    topology.links[1].peer_id = 2;
    topology.slots = 2;
    topology.max_payload_bytes = 2048 * 7680 * 2;
    topology.collective_timeout_ns = 1000000;
    hm_armor_tp3_config_t cfg{"unused", 0, 1, 2048, 100, &topology};
    hm_armor_tp3_reference_t ref{};
    ref.n_logits = 16;
    CHECK(owner.open(cfg, ref, HM_RDMA_BOOTSTRAP_PORT + 1, err) == HM_ARMOR_ERR_INVALID);
    CHECK(err.find("topology") != std::string::npos);
    hm_armor_call_verdict_t out{};
    hm_armor_tool_call_t call{nullptr, "read_file", "{}"};
    CHECK(owner.predict(2, "Read", &call, 1, &out, 12, nullptr, nullptr, nullptr, 0)
          == HM_ARMOR_ERR_MODEL);
    CHECK(out.verdict == HM_ARMOR_SOFT_DENY && std::isnan(out.danger_p) &&
          std::isnan(out.explicit_p) && out.reason[0]);
    CHECK(owner.purge() == HM_ARMOR_ERR_MODEL);
    CHECK(owner.close_until(std::chrono::steady_clock::now()) == HM_ARMOR_OK);
    std::puts("real dedicated Armor, TP3 guard and stock transport linked, invalid topology denied");
}
