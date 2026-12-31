#include "../transport/include/halomesh_hmidx.h"
#include "halomesh_engine.h"
#include "halomesh_kernels.h"

_Static_assert(offsetof(hm_step_batch_t, reserved0) == 20, "reserved");
_Static_assert(offsetof(hm_step_slot_t, total_prompt_tokens) == 40, "slot tail");
_Static_assert(offsetof(hm_step_slot_t, late_flags) == 44, "slot late flags");
_Static_assert(offsetof(hm_step_batch_t, inline_tokens) == 12536, "inline tokens");
_Static_assert(sizeof(hm_step_batch_t) == 13560, "step");
_Static_assert(sizeof(hm_load_shards_req_t) == 80, "load shards request");
_Static_assert(offsetof(hm_load_shards_req_t, gguf_paths) == 64, "gguf paths");
_Static_assert(offsetof(hm_load_shards_req_t, gguf_count) == 72, "gguf count");
_Static_assert(sizeof(hm_hmidx_header_t) == 128, "index header");
_Static_assert(sizeof(hm_hmidx_section_t) == 64, "section");
_Static_assert(sizeof(hm_hmidx_tensor_t) == 152, "tensor");
_Static_assert(offsetof(hm_moe_dedup, ids) == 40, "dedup shared weights");
_Static_assert(offsetof(hm_moe_dedup, scratch_bytes) == 64, "dedup workspace");
_Static_assert(offsetof(hm_moe_dedup, m) == 80, "dedup dimensions");
_Static_assert(sizeof(hm_moe_dedup) == 104, "dedup descriptor");
_Static_assert(sizeof(hm_expert) == 48, "raw expert");
_Static_assert(sizeof(hm_moe) == 72, "persistent descriptor");
_Static_assert(sizeof(hm_moe_grouped) == 80, "grouped descriptor");
_Static_assert(sizeof(hm_weights_u2) == 48 && sizeof(hm_expert_u2) == 144, "HMU2 weights");
_Static_assert(offsetof(hm_moe_u2, routed) == sizeof(hm_moe), "persistent HMU2 extension");
_Static_assert(offsetof(hm_moe_dedup_u2, routed) == sizeof(hm_moe_dedup), "dedup HMU2 extension");
_Static_assert(offsetof(hm_moe_grouped_u2, routed) == sizeof(hm_moe_grouped), "grouped HMU2 extension");

int main(void) {
    hm_step_batch_t step = {.step_id = 1, .abi_version = HM_ENGINE_ABI_VERSION};
    return step.abi_version != HM_ENGINE_ABI_VERSION || HM_ENGINE_ABI_VERSION != 4 ||
           sizeof(step) != 13560 || sizeof(hm_load_shards_req_t) != 80;
}
