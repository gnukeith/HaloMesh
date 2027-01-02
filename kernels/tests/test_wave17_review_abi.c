#include "halomesh_zip3v2.h"
#include "halomesh_engine.h"
#include "halomesh_hmidx.h"
#include "halomesh_kernels.h"

#include <stddef.h>
#include <stdint.h>

_Static_assert(HM_HMIDX_STORAGE_ZIPSERV3B_V2 == 4, "v2 storage enum value");
_Static_assert(HM_HMIDX_STORAGE_MODE_A == 3, "mode A enum stable");
_Static_assert(offsetof(hm_zip3_v2, sign_mantissa) == 0, "v2 sign_mantissa offset");
_Static_assert(offsetof(hm_zip3_v2, planes) == 8, "v2 planes offset");
_Static_assert(offsetof(hm_zip3_v2, super_prefix) == 16, "v2 super_prefix offset");
_Static_assert(offsetof(hm_zip3_v2, exponents) == 24, "v2 exponents offset");
_Static_assert(offsetof(hm_zip3_v2, first) == 32, "v2 first offset");
_Static_assert(sizeof(hm_zip3_v2) == 40, "v2 view size");

int main(void) {
    hm_status_t (*gemv)(hm_context, const hm_bf16 *, hm_zip3_v2, float *, uint32_t, uint32_t) =
        hm_zip3_v2_gemv;
    hm_status_t (*gemv_bf16)(hm_context, const hm_bf16 *, hm_zip3_v2, hm_bf16 *, uint32_t,
                             uint32_t) = hm_zip3_v2_gemv_bf16;
    hm_status_t (*gemv_idx)(hm_context, const hm_bf16 *, hm_zip3_v2, const uint32_t *, float *,
                            uint32_t, uint32_t, uint32_t) = hm_zip3_v2_gemv_indexed;
    hm_status_t (*gemm)(hm_context, const hm_bf16 *, hm_zip3_v2, float *, uint32_t, uint32_t,
                        uint32_t) = hm_zip3_v2_gemm;
    hm_status_t (*gemm_bf16)(hm_context, const hm_bf16 *, hm_zip3_v2, hm_bf16 *, uint32_t, uint32_t,
                             uint32_t) = hm_zip3_v2_gemm_bf16;
    hm_status_t (*pair)(hm_context, const hm_bf16 *, hm_zip3_v2, hm_zip3_v2, hm_bf16 *, hm_bf16 *,
                        uint32_t, uint32_t, uint32_t, uint32_t) = hm_zip3_v2_gemm_pair_bf16;
    hm_status_t (*rows)(hm_context, const hm_bf16 *, hm_zip3_v2, const uint32_t *, uint32_t, void *,
                        hm_dtype_t, uint32_t, uint32_t, uint32_t) = hm_zip3_v2_dense_rows;
    hm_status_t (*embed)(hm_context, hm_zip3_v2, uint32_t, uint32_t, const uint32_t *, uint32_t,
                         hm_bf16 *, uint32_t, uint32_t, uint32_t) = hm_zip3_v2_embed_gather;
    return (gemv && gemv_bf16 && gemv_idx && gemm && gemm_bf16 && pair && rows && embed) ? 0 : 1;
}
