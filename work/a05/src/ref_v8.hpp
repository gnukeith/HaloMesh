#pragma once
// A05 host prototype. Verbatim extracts from the designated read-only input
// ../reference-v8 (kernels/runtime/src), plus the minimum scaffolding to call them.
//
//   math.cpp        191-204  Rng::next / uniform01 / exponential
//   math.cpp        418-425  exact_exp_into  (see note below)
//   math.cpp        428-687  build_distribution + sample_distribution
//   forward.cpp     496-501  mix64 used for the VERIFY rng seed
//   spec.cpp         12-19   mix64 used for the DRAFT rng seed  (a DIFFERENT function)
//   collectives.cpp 928-978  combine_sharded_softmax_stats + select_sharded_owner
//   runtime_internal.hpp 375-381, 2001-2009, 2442-2465  struct layouts
//
// Nothing here is re-derived: every arithmetic expression below is the engine's own.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

namespace a05 {
namespace ref {

constexpr uint64_t kGamma = 0x9e3779b97f4a7c15ULL;
constexpr uint64_t kVerifyXor = 0xD1B54A32D192ED03ULL;

// runtime_internal.hpp:375-381
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next();
    double uniform01();
    double exponential();
};

#include "ref_math_rng.inc"

// math.cpp:418-425 uses a thread pool for n >= 4096. The pool evaluates the
// identical per-element expression std::exp(double(logits[i]) * inv_t - maxv),
// so the single-thread branch below is arithmetically identical for every n.
inline void exact_exp_into(const float *logits, double *out, int n, double inv_t, double maxv) {
    for (int i = 0; i < n; ++i) out[i] = std::exp(double(logits[i]) * inv_t - maxv);
}

#include "ref_math_build_sample.inc"

namespace fwd {
#include "ref_forward_mix64.inc"
} // namespace fwd
namespace spc {
#include "ref_spec_mix64.inc"
} // namespace spc

// runtime_internal.hpp:2001-2009
struct ShardedSoftmaxGlobal {
    float max_v = 0.f;
    double sum_v = 0.0;
    double w[3] = {0.0, 0.0, 0.0};
    float local_max[3] = {0.f, 0.f, 0.f};
    float local_sum[3] = {0.f, 0.f, 0.f};
    float draft_logit = -INFINITY;
    bool has_draft = false;
};

#include "ref_collectives_owner.inc"

// runtime_internal.hpp:1621-1626
struct SampleParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0;
    uint64_t seed = 0;
    uint32_t max_tokens = 0;
    uint32_t eos_token_id = 1;
    uint32_t flags = 0;
};
inline bool spec_unfiltered(const SampleParams &sp) {
    return sp.temperature > 0.f && sp.top_k == 0u && !(sp.top_p > 0.f && sp.top_p < 1.f);
}
inline float spec_inv_temp(float temperature) { return 1.f / std::max(temperature, 1e-5f); }

// math.cpp:19-22
inline void split32_extents(int dim, int out[3]) {
    int blocks = dim / 32, base = blocks / 3, rem = blocks % 3;
    for (int r = 0; r < 3; ++r) out[r] = (base + (r < rem ? 1 : 0)) * 32;
}

} // namespace ref
} // namespace a05
