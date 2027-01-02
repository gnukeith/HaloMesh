#include "tp3_consent.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (false)

int main() {
    using namespace hm::tp3;
    std::string err;
    hm_rdma_config_t rdma{};
    rdma.node_id = 1;
    rdma.slots = 8;
    rdma.link_count = 2;
    rdma.links[0].peer_id = 0;
    rdma.links[1].peer_id = 2;
    rdma.max_payload_bytes = 2048u * 7680 * 2;
    rdma.collective_timeout_ns = HM_RDMA_DEFAULT_TIMEOUT_NS;
    hm_armor_tp3_config_t cfg{};
    cfg.model_dir = "unused";
    cfg.rank = 1;
    cfg.threads = 1;
    cfg.max_tokens = 2048;
    cfg.init_timeout_ms = 30000;
    cfg.rdma = &rdma;
    CHECK(!valid_guard_config(cfg, err)); // stock 20 ms exceeds the entire live budget
    rdma.collective_timeout_ns = 1000000;
    CHECK(valid_guard_config(cfg, err));
    rdma.max_payload_bytes -= 4;
    CHECK(!valid_guard_config(cfg, err));
    rdma.max_payload_bytes += 4;
    cfg.rank = 0;
    CHECK(!valid_guard_config(cfg, err));
    cfg.rank = 1;
    rdma.links[0].peer_id = 2;
    CHECK(!valid_guard_config(cfg, err));
    rdma.links[0].peer_id = 0;
    cfg.init_timeout_ms = 0;
    CHECK(!valid_guard_config(cfg, err));

    hm_armor_tp3_reference_t a{};
    CHECK(!matches_reference(a, a));
    a.n_logits = 16;
    for (int i = 0; i < 16; ++i) a.logits[i] = float(i + 1);
    for (float &p : a.probs) p = 0.25f;
    CHECK(matches_reference(a, a));
    auto b = a;
    b.logits[15] = std::nextafter(a.logits[15], 0.f);
    CHECK(!matches_reference(a, b));
    b = a;
    b.probs[6] = std::nextafter(a.probs[6], 0.f);
    CHECK(!matches_reference(a, b));
    b.probs[6] = NAN;
    CHECK(!matches_reference(b, b));
    std::puts("TP3 strict config and one-ULP rejection passed");
}
