#ifndef HALOMESH_ARMOR_RDMA_H
#define HALOMESH_ARMOR_RDMA_H

#include "halomesh_transport.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opt-in dedicated Armor engine. Uses the stock RoCE v2 checks and system
 * allocator without applying global reducer or thread affinity settings. */
hm_transport_status_t hm_rdma_armor_create(
    const hm_rdma_config_t *cfg, hm_rdma_engine_t **out_engine);

/* The authenticated bootstrap must use a dedicated caller-approved port.
 * All tensor data continues to use the engine's RC QPs. */
hm_transport_status_t hm_rdma_armor_bootstrap(
    const hm_rdma_config_t *cfg, const hm_rdma_local_info_t *local,
    hm_rdma_local_info_t peers[HM_RDMA_LINKS], uint16_t port, uint32_t timeout_ms);

#ifdef __cplusplus
}
#endif
#endif
