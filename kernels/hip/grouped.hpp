#pragma once
#include "selection.hpp"

namespace hm {
#ifdef __HIPCC__
#define HM_GROUPED __host__ __device__ __forceinline__
#else
#define HM_GROUPED inline
#endif

HM_GROUPED bool valid_grouped_input(float x, float route) {
    return __builtin_isfinite(x) && __builtin_isfinite(route);
}

template <unsigned Rows> struct ExpertJobs {
    unsigned id, count, jobs[Rows];
};

// expert_order guarantees at most one match per row.
HM_GROUPED bool first_job(const unsigned *ids, unsigned i) {
    for (unsigned j = 0; j < i; ++j)
        if (ids[j] == ids[i]) return false;
    return true;
}

template <unsigned Rows>
HM_GROUPED void collect_jobs(ExpertJobs<Rows> &a, const unsigned *ids, unsigned slots, unsigned i) {
    unsigned id = ids[i], count = 0;
    for (unsigned j = i; j < slots; ++j)
        if (ids[j] == id) a.jobs[count++] = j;
    a.id = id;
    a.count = count;
}

HM_GROUPED bool long_list(const unsigned *ids, unsigned slots, unsigned first) {
    unsigned hits = 1;
    for (unsigned j = first + 1; j < slots; ++j)
        if (ids[j] == ids[first] && ++hits == 4) return true;
    return false;
}

template <unsigned Rows> struct alignas(16) DecodeSchedule {
    unsigned count, order[Rows];
    ExpertJobs<Rows> active[8 * Rows];
    unsigned long_count; // Fits in the original alignment padding.
};

HM_GROUPED size_t schedule_bytes(unsigned m) {
    return m <= 16 ? sizeof(DecodeSchedule<16>) : sizeof(DecodeSchedule<64>);
}

struct ExpertTile {
    unsigned id, begin, rows;
};

HM_GROUPED unsigned expert_rows(unsigned m, unsigned experts) {
    if (6 * m <= 16 * experts) return 16;
    return 6 * m <= 32 * experts ? 32 : 64;
}

HM_GROUPED unsigned tile_limit(unsigned m, unsigned experts) {
    // One initial tile per active expert. Every further tile needs
    // another full tile's worth of jobs, even for skewed routing.
    unsigned active = 6 * m < experts ? 6 * m : experts;
    return active + (6 * m - active) / expert_rows(m, experts);
}

inline unsigned tile_capacity(unsigned m, unsigned experts) {
    // A workspace sized for the maximum batch must also fit smaller ones.
    if (6 * m <= 16 * experts) return tile_limit(m, experts);
    unsigned dense = experts + (6 * m + 31) / 32;
    return dense < 2 * experts ? 2 * experts : dense;
}

HM_GROUPED bool valid_span(unsigned e, unsigned begin, unsigned end, unsigned m, unsigned experts) {
    return (e || !begin) && begin <= end && end <= 6 * m && end - begin <= m &&
           (e + 1 != experts || end == 6 * m);
}

// The routed output replaces the quantized input after the first projection.
struct GroupedScratch {
    hm_bf16 *out, *mid;
    float *mid_scale;
    unsigned *ids, *order, *count;
    ExpertTile *tiles;

    HM_GROUPED explicit GroupedScratch(hm_moe_grouped p) {
        size_t m = p.m;
        out = static_cast<hm_bf16 *>(p.scratch);
        mid = out + 6 * m * p.k;
        mid_scale = reinterpret_cast<float *>(mid + 7 * m * p.hidden);
        ids = reinterpret_cast<unsigned *>(mid_scale + 7 * m * (p.hidden / 32));
        order = ids + 6 * m;
        count = order + m;
        tiles = reinterpret_cast<ExpertTile *>(count + 1);
    }
};
#undef HM_GROUPED
} // namespace hm
