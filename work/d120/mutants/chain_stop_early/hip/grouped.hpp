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

HM_GROUPED float route_weight(float raw, float total, bool rounded) {
    float value = raw / (total + 1.e-20f) * 1.5f;
    return rounded ? expand(bf16(value)) : value;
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

// At most eight rows of six validated routes. One mask gives the owner,
// queue and ordered job list without rescanning the IDs for each decision.
HM_GROUPED uint64_t job_mask(const unsigned *ids, unsigned slots, unsigned i) {
    uint64_t mask = 0;
    for (unsigned j = 0; j < slots; ++j)
        mask |= uint64_t(ids[j] == ids[i]) << j;
    return mask;
}

HM_GROUPED void collect_mask(ExpertJobs<16> &a, unsigned id, uint64_t mask) {
    a.id = id;
    a.count = __builtin_popcountll(mask);
    for (unsigned i = 0; mask; mask &= mask - 1)
        a.jobs[i++] = __builtin_ctzll(mask);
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
    // Chain head that stages this tile's expert weights. The tiles of one
    // expert are contiguous, so a chain is Chain tiles counted from the
    // expert's first tile. UINT32_MAX until grouped_schedule stamps it.
    unsigned head;
};

HM_GROUPED ExpertTile expert_tile(unsigned id, unsigned begin, unsigned end, unsigned rows) {
    return {id, begin, end - begin < rows ? end - begin : rows, UINT32_MAX};
}

// Head of the chain serving the offset-th tile of the expert that starts at
// first. Every tile of the expert belongs to exactly one chain, so no tile is
// staged twice and none is skipped.
HM_GROUPED unsigned chain_head(unsigned first, unsigned offset, unsigned chain) {
    return first + offset / chain * chain;
}

// A chain never crosses an expert and never runs past the tile count.
HM_GROUPED unsigned chain_length(const ExpertTile *tiles, unsigned count, unsigned head,
                                 unsigned chain) {
    if (head >= count) return 0;
    unsigned length = 1;
    while (length + 1 < chain && head + length < count && tiles[head + length].id == tiles[head].id)
        ++length;
    return length;
}

// Each worker owns its initial (tile, column) pair. Even an extremely
// skewed valid CSR needs six distinct experts and ceil(6*M/Rows) tiles.
inline unsigned grouped_blocks(unsigned m, unsigned rows, unsigned cols, unsigned capacity) {
    unsigned full = (6 * m + rows - 1) / rows;
    unsigned minimum = (full < 6 ? 6 : full) * cols;
    return minimum < capacity ? minimum : capacity;
}

HM_GROUPED TilePosition grouped_task(unsigned work, unsigned cols) {
    return {work / cols, work % cols};
}

HM_GROUPED unsigned shared_k_block(unsigned lane, unsigned part) { return 2 * lane + part; }

// Each projected value needs four partial sums (gate/up, even/odd).
// The split-K benchmark borrows dedup's unused BF16 partials.
inline bool shared_split_fits(unsigned k, unsigned h, unsigned topk, unsigned wgps) {
    unsigned words = (topk + 1) * k / 2;
    return k >= 2048 && h / 32 < 2 * wgps && words >= 4 * h;
}

template <unsigned Lanes> HM_GROUPED unsigned weight_scale_row(unsigned row, unsigned slot) {
    static_assert(Lanes == 2 || Lanes == 4);
    return row ^ (slot * (32 / Lanes));
}

HM_GROUPED unsigned expert_rows(unsigned m, unsigned experts) {
    if (6 * m <= 16 * experts) return 16;
    return 6 * m < 32 * experts ? 32 : 64;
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

    // Once the schedule has consumed every slot ID, reuse its first
    // two words for independent gate/up and down work counters.
    HM_GROUPED unsigned *cursor(bool first) const { return ids + (first ? 0 : 1); }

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
