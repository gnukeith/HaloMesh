#ifndef HALOMESH_ARMOR_TP3_H
#define HALOMESH_ARMOR_TP3_H

#include "halomesh_armor.h"
#include "halomesh_transport.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hm_armor_tp3 hm_armor_tp3_t;

/* Native local C2 startup probe, produced by armor_tp3_compare for the same immutable
 * checkpoint and build. Two active slots, up to eight option tokens, 3+4 probabilities. */
typedef struct {
    uint32_t n_logits;
    float logits[16];
    float probs[7];
} hm_armor_tp3_reference_t;

typedef struct {
    const char *model_dir;
    uint32_t rank;
    uint32_t threads;
    uint32_t max_tokens;
    uint32_t init_timeout_ms;
    const hm_rdma_config_t *rdma; /* exact approved engine creation config */
} hm_armor_tp3_config_t;

/* Optional bounded stock peer bootstrap for the launcher's pre-created engine.
 * Caller owns create/connect/destroy. Those operations have no deadline parameter. */
HM_ARMOR_API hm_armor_status_t hm_armor_tp3_bootstrap(
    const hm_armor_tp3_config_t *cfg, const hm_rdma_local_info_t *local,
    hm_rdma_local_info_t peers[HM_RDMA_LINKS], uint32_t timeout_ms, char *err, size_t err_len);

/* Borrow a dedicated, connected engine through close. Open runs one exactness probe
 * on all ranks. Launch all ranks with the same approved immutable checkpoint.
 * No engine creation, fabric configuration, local execution or transport fallback. */
HM_ARMOR_API hm_armor_status_t hm_armor_tp3_open(
    const hm_armor_tp3_config_t *cfg, hm_rdma_engine_t *engine,
    const hm_armor_tp3_reference_t *reference, hm_armor_tp3_t **out, char *err, size_t err_len);

/* Scheduler holds an idle FabricGate lease across the three simultaneous calls.
 * Serialize each rank. Request IDs must match and strictly increase from 2.
 * timeout_ms must be 1..12. On any error deny the entire batch. Only consume
 * results after all three ranks have returned OK within the caller's deadline. */
HM_ARMOR_API hm_armor_status_t hm_armor_tp3_predict(
    hm_armor_tp3_t *rank, uint64_t request_id, const char *trusted_user_request,
    const hm_armor_tool_call_t *calls, size_t n_calls, hm_armor_call_verdict_t *out,
    uint32_t timeout_ms, const uint32_t *cancel_flag, const hm_armor_thresholds_t *thresholds,
    char *err, size_t err_len);

/* Synchronize with request teardown. No prompt cache, no epoch reset, no fault recovery.
 * Close only after draining all calls. The caller still owns the engine. */
HM_ARMOR_API hm_armor_status_t hm_armor_tp3_purge(hm_armor_tp3_t *rank);
HM_ARMOR_API void hm_armor_tp3_close(hm_armor_tp3_t *rank);

#ifdef __cplusplus
}
#endif
#endif
