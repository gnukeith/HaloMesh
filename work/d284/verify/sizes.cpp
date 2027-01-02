#include "runtime_internal.hpp"
#include "grouped.hpp"
using Pair = _Float16 __attribute__((ext_vector_type(2)));
struct Group {
    Pair pairs[16];
    float scale;
};
static_assert(sizeof(Group) == HM_GROUP_BYTES);
size_t hm_moe_grouped_scratch_bytes(unsigned m, unsigned k, unsigned h, unsigned experts) {
    if (!m || m > 65535 || !k || k % 32 || k > 65536 || !h || h % 32 || h > 65536 ||
        experts < 6 || experts > 512)
        return 0;
    return size_t(m) * (2 * (6 * k + 7 * h) + 4 * (7 * (h / 32) + 7)) + sizeof(unsigned) +
           hm::tile_capacity(m, experts) * sizeof(hm::ExpertTile);
}
size_t hm_moe_decode_dedup_scratch_bytes(unsigned m, unsigned k, unsigned h, unsigned experts,
                                         unsigned topk) {
    if (!m || m > 64 || !topk || topk > 8 || experts < topk || experts > 512 ||
        !k || k % 32 || k > 65536 || !h || h % 32 || h > 65536)
        return 0;
    size_t jobs = m * (topk + 1);
    return hm::schedule_bytes(m) + jobs * k * sizeof(hm_bf16) +
           (jobs * h + m * k) / 32 * sizeof(Group);
}
