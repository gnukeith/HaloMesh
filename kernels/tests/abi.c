#include "../transport/include/halomesh_hmidx.h"
#include "halomesh_engine.h"
#include "halomesh_kernels.h"

_Static_assert(offsetof(hm_step_batch_t, reserved0) == 20, "reserved");
_Static_assert(sizeof(hm_step_batch_t) == 3576, "step");
_Static_assert(sizeof(hm_hmidx_header_t) == 128, "index header");
_Static_assert(sizeof(hm_hmidx_section_t) == 64, "section");
_Static_assert(sizeof(hm_hmidx_tensor_t) == 152, "tensor");
_Static_assert(offsetof(hm_moe_dedup, ids) == 40, "dedup shared weights");
_Static_assert(offsetof(hm_moe_dedup, scratch_bytes) == 64, "dedup workspace");
_Static_assert(offsetof(hm_moe_dedup, m) == 80, "dedup dimensions");
_Static_assert(sizeof(hm_moe_dedup) == 104, "dedup descriptor");

int main(void) {
    hm_step_batch_t step = {.step_id = 1, .abi_version = HM_ENGINE_ABI_VERSION};
    return step.abi_version != 2 || sizeof(step) > 4096;
}
