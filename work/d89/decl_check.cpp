#include "scratch/kernels/runtime/src/runtime_internal.hpp"
#include <type_traits>

// Exact declared signature including the new 12th (YocoPlan*) parameter.
using AttentionFn = hm_engine_status_t (*)(
    hmrt::Engine &, hmrt::ModelWeights::LayerW &, int, uint32_t, const uint16_t *,
    std::span<const hmrt::Run>, uint32_t, const uint16_t **, hmrt::OutputReduction *,
    hmrt::ProjectionSlice, bool, bool, const hmrt::YocoPlan *);
static_assert(std::is_same_v<decltype(&hmrt::do_attention_layer), AttentionFn>,
              "do_attention_layer declaration must have all 13 parameters");

// Undefined reference generator: compiles only, proves default arguments support the
// old 10-argument callers (including tests/test_runtime.cpp).
hm_engine_status_t decl_only_call(hmrt::Engine &e, hmrt::ModelWeights::LayerW &L,
                                  const uint16_t *x, std::span<const hmrt::Run> runs,
                                  const uint16_t **direct) {
    return hmrt::do_attention_layer(e, L, 20, 1u, x, runs, 0u, direct, nullptr);
}
// 13-arg call matching target_stage's &yoco passage.
hm_engine_status_t decl_only_call_full(hmrt::Engine &e, hmrt::ModelWeights::LayerW &L,
                                       const uint16_t *x, std::span<const hmrt::Run> runs,
                                       const uint16_t **direct, const hmrt::YocoPlan *yoco) {
    return hmrt::do_attention_layer(e, L, 20, 1u, x, runs, 0u, direct, nullptr, {}, false,
                                    false, yoco);
}
