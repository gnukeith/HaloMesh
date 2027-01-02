#pragma once
#include "halomesh_kernels.h"

// Per-launch choices for the statically linked benchmark. No global mode
// or tuning state is shared with callers of the public C interface.
namespace hm::bench {
enum class Panel { padded, compact_bk128, compact_bk64, a36 };
hm_status_t grouped(hm_context, hm_moe_grouped, Panel gate, Panel down);
hm_status_t grouped_u2(hm_context, hm_moe_grouped_u2, Panel gate, Panel down);

enum class Load { normal, slc, slc_dlc, nt, sm_nt, meta_nt };
template <unsigned Lanes, unsigned Columns> struct Fp8Shape {
    static_assert(Columns == 1 || Columns == 2);
    static constexpr unsigned threads = 512 / Columns, cols = threads / Lanes * Columns;
#ifdef __HIPCC__
    __host__ __device__
#endif
    static unsigned column(unsigned block, unsigned thread) {
        return block * cols + (thread / Lanes) * Columns;
    }
};

template <class Run> hm_status_t with_load(Load mode, Run run) {
    switch (mode) {
    case Load::normal: return run.template operator()<Load::normal>();
    case Load::slc: return run.template operator()<Load::slc>();
    case Load::slc_dlc: return run.template operator()<Load::slc_dlc>();
    case Load::nt: return run.template operator()<Load::nt>();
    case Load::sm_nt:
    case Load::meta_nt: return HM_INVALID_ARGUMENT; // HMZ3 only
    }
    return HM_INVALID_ARGUMENT;
}

hm_status_t dense(hm_context, const hm_bf16 *, const hm_bf16 *, hm_bf16 *, unsigned m,
                  unsigned n, unsigned k, Load);
hm_status_t dense(hm_context, const hm_bf16 *, hm_zip3, hm_bf16 *, unsigned m, unsigned n,
                  unsigned k, Load);
hm_status_t fixed_prefill(hm_context, const hm_bf16 *, const hm_bf16 *, float *, unsigned m,
                          unsigned n, unsigned k);
hm_status_t fp8(hm_context, const hm_bf16 *, hm_weights, hm_bf16 *, unsigned m, unsigned groups,
                unsigned n, unsigned k, Load, bool two_columns);
hm_status_t dedup(hm_context, hm_moe_dedup, Load, bool split_k = true);
hm_status_t index_rows(hm_context, hm_index, unsigned rows, bool waves10);
hm_status_t separate_selection(hm_context, hm_selection, const unsigned *maxima);
} // namespace hm::bench
