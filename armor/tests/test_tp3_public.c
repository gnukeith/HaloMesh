#include "halomesh_armor_tp3.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%d: %s\n", __LINE__, #x); return 1; } } while (0)

int main(void) {
    hm_armor_tp3_t *rank = NULL;
    char err[256] = {0};
    hm_armor_call_verdict_t out[2] = {0};
    hm_armor_tp3_config_t cfg = {0};
    hm_rdma_local_info_t local = {0}, peers[HM_RDMA_LINKS] = {0};
    hm_rdma_config_t rdma = {0};
    cfg.rdma = &rdma;
    cfg.model_dir = "unused";
    cfg.max_tokens = 2048;
    cfg.threads = 1;
    cfg.init_timeout_ms = 30000;
    rdma.link_count = 2;
    rdma.links[0].peer_id = 1;
    rdma.links[1].peer_id = 2;
    rdma.slots = 8;
    rdma.max_payload_bytes = 2048u * 7680 * 2;
    rdma.collective_timeout_ns = HM_RDMA_DEFAULT_TIMEOUT_NS;
    CHECK(hm_armor_tp3_bootstrap(&cfg, &local, peers, 1, err, sizeof(err)) == HM_ARMOR_ERR_INVALID);
    CHECK(strstr(err, "collective timeout"));
    rdma.collective_timeout_ns = 1000000;
    CHECK(hm_armor_tp3_bootstrap(&cfg, &local, peers, 0, err, sizeof(err)) == HM_ARMOR_ERR_INVALID);
    CHECK(hm_armor_tp3_bootstrap(&cfg, &local, peers, 60001, err, sizeof(err)) == HM_ARMOR_ERR_INVALID);
    CHECK(hm_armor_tp3_bootstrap(&cfg, &local, peers, 1, err, sizeof(err)) == HM_ARMOR_ERR_INVALID);
    CHECK(hm_armor_tp3_open(&cfg, NULL, NULL, &rank, err, sizeof(err)) == HM_ARMOR_ERR_INVALID);
    CHECK(rank == NULL && err[0]);
    CHECK(hm_armor_tp3_predict(NULL, 2, "", NULL, 2, out, 12, NULL, NULL,
                               err, sizeof(err)) == HM_ARMOR_ERR_INVALID);
    for (int i = 0; i < 2; ++i) {
        CHECK(out[i].verdict == HM_ARMOR_SOFT_DENY);
        CHECK(isnan(out[i].danger_p) && isnan(out[i].explicit_p) && out[i].reason[0]);
    }
    CHECK(hm_armor_tp3_purge(NULL) == HM_ARMOR_ERR_INVALID);
    hm_armor_tp3_close(NULL);
    puts("TP3 stock-linked C API invalid open, bootstrap and atomic denial passed");
    return 0;
}
