#include "runtime_internal.hpp"
namespace hmrt {
// Exact signature introduced by the patch in forward.cpp (no default yoco).
hm_engine_status_t do_attention_layer(Engine &, ModelWeights::LayerW &, int, uint32_t,
                                      const uint16_t *, std::span<const Run>, uint32_t,
                                      const uint16_t **, OutputReduction *,
                                      ProjectionSlice, bool, bool, const YocoPlan *) {
    return HM_ENGINE_OK;
}
}
