#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
namespace hmrt {
typedef void *hipStream_t;
typedef int hm_engine_status_t;
enum { hipSuccess = 0, hipMemcpyDeviceToHost = 2 };
constexpr hm_engine_status_t HM_ENGINE_OK = 0;
constexpr hm_engine_status_t HM_ENGINE_E_HIP = -1;
constexpr hm_engine_status_t HM_ENGINE_E_CAPACITY = -2;
constexpr size_t kDspine2MaxP1 = 131072u;
struct Engine {
    void *stream = nullptr;
    uint8_t *dspine2_pkt_local_pin = nullptr;
    std::vector<uint8_t> dspine2_pkt_all;
    std::vector<uint32_t> dspine2_rank_ids;
    std::vector<float> dspine2_rank_vals;
};
static inline int hipMemcpyAsync(void *, const void *, size_t, int, hipStream_t) { return hipSuccess; }
static inline bool sync_producer(Engine &, unsigned) { return true; }
static inline hm_engine_status_t allgather_equal_bytes(Engine &, const void *, size_t, void *) { return HM_ENGINE_OK; }
void dspine2_merge_topk(const uint32_t *, const float *, uint32_t, uint32_t, uint32_t,
                        uint32_t *, float *, bool, uint32_t, uint32_t) {}
#include "y10_allgather_extracted.inc"
} // namespace hmrt
int main() {
    hmrt::Engine e;
    uint32_t ids[8]{};
    float vals[8]{};
    // Old 8-argument call sites must still compile against the new defaults.
    hmrt::dspine2_allgather_topk(e, ids, vals, 2u, 4u, ids, vals);
    hmrt::dspine2_allgather_topk(e, ids, vals, 2u, 4u, ids, vals,
                                 false, true);
    // New 10-argument Pass-1 call site.
    hmrt::dspine2_allgather_topk(e, ids, vals, 2u, 4u, ids, vals,
                                 false, true, 1u, 7u);
    return 0;
}
