#include "runtime_internal.hpp"
void probe_call(hmrt::Engine &e, hmrt::ModelWeights::LayerW &l, const uint16_t *x,
                std::span<const hmrt::Run> runs, const uint16_t **direct) {
    (void)hmrt::do_attention_layer(e, l, 20, 1u, x, runs, 0u, direct, nullptr);
}
