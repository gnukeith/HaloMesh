// ---- hip/common.hpp:41-43  hm::reject
__device__ inline void reject(uint32_t *err, hm_status_t code = HM_NONFINITE) {
    atomicCAS(err, 0u, uint32_t(code));
}
