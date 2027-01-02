#include "halomesh_kernels.h"
int main(void) {
    hm_context c = {0, 0};
    hm_index p = {0};
    uint32_t *maxima = 0;
    hm_status_t (*f)(hm_context, hm_index, uint32_t *) = hm_index_iu8_shared_with_maxima;
    (void)c; (void)p; (void)maxima;
    return f == 0;
}
