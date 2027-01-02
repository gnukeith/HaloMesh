#ifndef HALOMESH_KERNELS_INTERNAL_H
#define HALOMESH_KERNELS_INTERNAL_H
#include "halomesh_kernels.h"

// Internal side descriptor for a two-base attention KV bank. hm_attention and
// the hm_sparse_mla symbol are deliberately untouched, so every existing
// caller, every prebuilt caller and every old object file keeps its exact byte
// layout. Slots [0,kv_split) resolve inside p.kv and slots [kv_split,p.n)
// resolve inside kv_hi at (slot-kv_split). p.n still bounds every index.
#ifdef __cplusplus
namespace hm {
struct attention_split {
    const hm_bf16 *kv_hi;
    uint32_t kv_split;
};
__attribute__((visibility("default")))
hm_status_t hm_sparse_mla_split(hm_context, hm_attention, attention_split);
} // namespace hm
#endif
#endif
