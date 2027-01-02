#include "halomesh_kernels.h"

/* Compile only. The public entry keeps its exact signature and C linkage, so
 * every prebuilt caller still resolves it. */
static hm_status_t (*const sparse_mla_entry)(hm_context, hm_attention) = hm_sparse_mla;
int main(void) { return sparse_mla_entry != 0; }
