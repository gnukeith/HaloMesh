#include "halomesh_armor_rdma.h"
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (false)

int main() {
    // All paths must reject before key, affinity, network or verbs access.
    hm_rdma_config_t cfg{};
    hm_rdma_engine_t *engine = nullptr;
    CHECK(hm_rdma_armor_create(&cfg, &engine) == HM_TRANSPORT_E_INVALID && !engine);
    CHECK(hm_rdma_engine_create(&cfg, &engine) == HM_TRANSPORT_E_INVALID && !engine);
    hm_rdma_local_info_t local{}, peers[HM_RDMA_LINKS]{};
    CHECK(hm_rdma_armor_bootstrap(&cfg, &local, peers, 0, 500) == HM_TRANSPORT_E_INVALID);
    CHECK(hm_rdma_armor_bootstrap(&cfg, &local, peers, HM_RDMA_BOOTSTRAP_PORT, 500)
          == HM_TRANSPORT_E_INVALID);
    CHECK(hm_rdma_armor_bootstrap(&cfg, &local, peers, HM_RDMA_BOOTSTRAP_PORT + 1, 0)
          == HM_TRANSPORT_E_INVALID);
    CHECK(hm_rdma_armor_bootstrap(&cfg, &local, peers, HM_RDMA_BOOTSTRAP_PORT + 1, 60001)
          == HM_TRANSPORT_E_INVALID);
    std::puts("stock Armor RDMA rejected incomplete config, shared port and invalid timeouts");
}
