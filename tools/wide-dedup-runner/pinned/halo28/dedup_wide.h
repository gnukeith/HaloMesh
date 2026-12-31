// HALO-28 standalone prototype public declarations. Not added to the shared
// runtime ABI; the reviewed dispatch proposal lists the eventual header edits.
#pragma once
#include "halomesh_kernels.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
size_t hm_moe_decode_dedup_wide_scratch_bytes(uint32_t m, uint32_t k, uint32_t hidden,
                                              uint32_t experts, uint32_t topk);
hm_status_t hm_moe_decode_dedup_wide(hm_context, hm_moe_dedup);
hm_status_t hm_moe_decode_dedup_wide_u2(hm_context, hm_moe_dedup_u2);
#ifdef HM_WIDE_ENABLE_LIMIT128
hm_status_t hm_moe_decode_dedup_wide_l128(hm_context, hm_moe_dedup);
#endif
#ifdef __cplusplus
}
#endif
