// Q01 schedule model. Ports the v8 step-shaping decisions that decide which rows
// share an expert tile, then adds the candidate cohort schedules.
//
// Ported from reference-v8/kernels:
//   runtime_internal.hpp:1735 split_prefill
//   runtime_internal.hpp:1767 PrefillSchedule
//   runtime_internal.hpp:1861 ProjectionSlice
//   runtime_internal.hpp:1875 prompt_block
//   runtime_internal.hpp:1921 prompt_partition
//   runtime_internal.hpp:1938 prompt_tile_end
//   forward.cpp:1500-1631 do_ffn path selection
//   forward.cpp:2102-2199 target_layers ordered / batch loop
//   pipeline.hpp:83-95 PipeTurns::boundary (full two-lane barrier)
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "q01_planner.hpp"

namespace q01 {

struct SlotSpec {
    uint32_t seq = 0;
    bool prefill = false;              // SlotMeta::kind == 1
    uint32_t total_prompt_tokens = 0;  // 0 for decode slots
    uint32_t start_pos = 0;
    uint32_t rows = 0;                 // token_count
    uint32_t tag = 0;
};

struct StepSpec { std::vector<SlotSpec> slots; };

struct Slice { uint32_t original = 0, offset = 0; };

constexpr uint32_t kWindow = 128; // kWindow, used by PrefillSchedule::begin

// runtime_internal.hpp:1875. Physical cuts stay on the absolute 4096 grid.
inline Slice prompt_block(const SlotSpec &s, uint32_t pos) {
    if (!s.prefill || pos >= s.total_prompt_tokens) return {};
    const uint32_t offset = pos % kGroupedChunk;
    return {std::min(kGroupedChunk, s.total_prompt_tokens - (pos - offset)), offset};
}

inline std::vector<RowRef> build_rows(const StepSpec &step) {
    std::vector<RowRef> rows;
    for (uint32_t si = 0; si < step.slots.size(); ++si) {
        const auto &s = step.slots[si];
        for (uint32_t i = 0; i < s.rows; ++i) {
            RowRef r;
            r.seq = s.seq;
            r.slot = si;
            r.pos = s.start_pos + i;
            r.prefill = s.prefill;
            r.tag = s.tag;
            rows.push_back(r);
        }
    }
    return rows;
}

// runtime_internal.hpp:1938. A prefill tile is one slot bounded by its 4096
// block; a decode tile is the run of consecutive decode rows.
inline std::vector<std::vector<uint32_t>> prompt_tiles(const StepSpec &step,
                                                       const std::vector<RowRef> &rows) {
    std::vector<std::vector<uint32_t>> tiles;
    uint32_t first = 0;
    const uint32_t n = uint32_t(rows.size());
    while (first < n) {
        const auto &row = rows[first];
        const auto &slot = step.slots[row.slot];
        uint32_t stop = first + 1;
        while (stop < n) {
            const uint32_t next = rows[stop].slot;
            if (slot.prefill ? next != row.slot : step.slots[next].prefill) break;
            ++stop;
        }
        const Slice part = prompt_block(slot, row.pos);
        uint32_t end = stop;
        if (part.original) end = std::min(stop, first + part.original - part.offset);
        else if (stop - first > kGroupedChunk) end = first + (stop - first + kWindow) / (2 * kWindow) * kWindow;
        std::vector<uint32_t> t;
        for (uint32_t i = first; i < end; ++i) t.push_back(i);
        tiles.push_back(std::move(t));
        first = end;
    }
    return tiles;
}

// forward.cpp:1500-1631. One MoE launch set for a row range at one layer.
inline void emit_ffn(std::vector<Dispatch> &out, const std::vector<Route> &routes,
                     const std::vector<uint32_t> &rows, uint32_t layer,
                     uint32_t cohort, uint32_t slice_original, uint32_t slice_offset,
                     uint32_t tile_policy = 0) {
    const uint32_t n = uint32_t(rows.size());
    if (!n) return;
    if (slice_original >= kGroupedMin) {
        for (uint32_t r0 = 0; r0 < n; r0 += kGroupedChunk) {
            const uint32_t cnt = std::min(kGroupedChunk, n - r0);
            Dispatch d;
            d.path = Path::Grouped;
            d.layer = layer;
            d.cohort = cohort;
            d.m = cnt;
            d.rows.assign(rows.begin() + r0, rows.begin() + r0 + cnt);
            build_grouped(d, routes, tile_policy);
            out.push_back(std::move(d));
        }
        return;
    }
    for (uint32_t r0 = 0; r0 < n;) {
        const uint32_t pos = slice_offset + r0;
        const uint32_t tile_original =
            std::min(kDedupChunk, slice_original - (pos / kDedupChunk) * kDedupChunk);
        const uint32_t tile_offset = pos % kDedupChunk;
        const uint32_t cnt = std::min(tile_original - tile_offset, n - r0);
        Dispatch d;
        d.layer = layer;
        d.cohort = cohort;
        d.m = cnt;
        d.rows.assign(rows.begin() + r0, rows.begin() + r0 + cnt);
        if (tile_original > 1) {
            d.path = Path::Dedup;
            build_dedup(d, routes);
        } else {
            d.path = Path::M1;
            build_m1(d, routes);
        }
        out.push_back(std::move(d));
        r0 += cnt;
    }
}

inline Slice slice_for(const StepSpec &step, const std::vector<RowRef> &rows,
                       const std::vector<uint32_t> &tile) {
    const auto &row = rows[tile.front()];
    const auto &slot = step.slots[row.slot];
    const Slice s = prompt_block(slot, row.pos);
    if (s.original && uint32_t(tile.size()) <= s.original - s.offset) return s;
    return {uint32_t(tile.size()), 0}; // prompt_shape fallback {batch.count, 0}
}

// v8: ordered when a prefill slot coexists with another run (prompt_partition).
struct V8Plan {
    bool ordered = false;
    std::vector<std::vector<uint32_t>> tiles;
    std::vector<Dispatch> dispatches; // execution order
};

inline V8Plan plan_v8(const StepSpec &step, const std::vector<Route> &routes,
                      uint32_t tile_policy = 0) {
    const auto rows = build_rows(step);
    V8Plan p;
    uint32_t nruns = 0;
    bool any_prefill = false;
    for (uint32_t i = 0; i < rows.size(); ++i) {
        if (!i || rows[i].slot != rows[i - 1].slot) ++nruns;
        if (rows[i].prefill) any_prefill = true;
    }
    p.ordered = nruns > 1 && any_prefill;
    if (p.ordered) {
        p.tiles = prompt_tiles(step, rows);
        for (uint32_t c = 0; c < p.tiles.size(); ++c) {
            const Slice s = slice_for(step, rows, p.tiles[c]);
            for (uint32_t layer = 0; layer < kLayers; ++layer)
                emit_ffn(p.dispatches, routes, p.tiles[c], layer, c, s.original, s.offset,
                         tile_policy);
        }
        return p;
    }
    std::vector<uint32_t> all(rows.size());
    for (uint32_t i = 0; i < rows.size(); ++i) all[i] = i;
    p.tiles.push_back(all);
    // PrefillSchedule{rows, batches}: 2 batches only when rows > 4096.
    const uint32_t batches = rows.size() > kGroupedChunk ? 2u : 1u;
    const uint32_t cut = batches == 2 ? uint32_t(((rows.size() + kWindow) / (2 * kWindow)) * kWindow) : uint32_t(rows.size());
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
        for (uint32_t b = 0; b < batches; ++b) {
            std::vector<uint32_t> part;
            const uint32_t lo = b ? cut : 0, hi = b ? uint32_t(rows.size()) : cut;
            for (uint32_t i = lo; i < hi; ++i) part.push_back(i);
            const Slice s = slice_for(step, rows, part);
            emit_ffn(p.dispatches, routes, part, layer, b, s.original, s.offset, tile_policy);
        }
    }
    return p;
}

// ------------------------------------------------------------- candidates
enum class Sched {
    V8Ordered,       // v8 as shipped for a mixed step
    V8Single,        // v8 for a single-cohort step
    Staggered,       // two cohorts, one lane, layer-interleaved, per-row release
    Rendezvous,      // Staggered + later cohort joins a resident (layer,expert) tile
    CrossStep,       // two cohorts one whole step apart, joining each other's tiles
    CoResident,      // one merged grouped dispatch per layer over both cohorts
    CoResidentEsrs,  // CoResident with expert-stationary staging (B03 r_max)
    FullBatchOracle, // every row of the whole run in one dispatch per layer
};

inline const char *sched_name(Sched s) {
    switch (s) {
    case Sched::V8Ordered: return "v8-ordered";
    case Sched::V8Single: return "v8-single";
    case Sched::Staggered: return "staggered";
    case Sched::Rendezvous: return "rendezvous";
    case Sched::CrossStep: return "cross-step";
    case Sched::CoResident: return "co-resident";
    case Sched::CoResidentEsrs: return "co-resident+esrs";
    case Sched::FullBatchOracle: return "full-batch-oracle";
    }
    return "?";
}

struct PlanResult {
    Sched sched = Sched::V8Ordered;
    std::vector<Dispatch> dispatches;    // execution order
    std::vector<uint32_t> release;       // per row: dispatch index where it is released
    uint64_t routed_reads = 0, shared_reads = 0, bytes = 0;
    uint64_t joined_reads = 0;           // reads a rendezvous eliminated
    uint64_t bytes_between = 0;          // streamed between two visits to one tile
};

// Cohort partition: cohort 0 = prefill rows, cohort 1 = decode rows.
inline std::vector<std::vector<uint32_t>> cohorts_of(const std::vector<RowRef> &rows) {
    std::vector<std::vector<uint32_t>> c(2);
    for (uint32_t i = 0; i < rows.size(); ++i)
        c[rows[i].prefill ? 0 : 1].push_back(i);
    return c;
}

inline void tally(PlanResult &r) {
    r.routed_reads = r.shared_reads = 0;
    for (const auto &d : r.dispatches) {
        r.routed_reads += d.routed_reads;
        r.shared_reads += d.shared_reads;
    }
    r.bytes = r.routed_reads * kRoutedBundle + r.shared_reads * kSharedBundle;
}

// Build one schedule. `staging` is the rows-per-weight-staging for the ESRS
// variants (B03's r_max); `residency` is the byte capacity a staged tile is
// assumed to survive (A2, a parameter, never a measured hardware value).
inline PlanResult plan(const StepSpec &step, const std::vector<Route> &routes,
                       Sched sched, uint32_t staging = 0, uint64_t residency = 0,
                       uint32_t tile_policy = 0) {
    const auto rows = build_rows(step);
    const uint32_t n = uint32_t(rows.size());
    PlanResult res;
    res.sched = sched;
    res.release.assign(n, UINT32_MAX);

    if (sched == Sched::V8Ordered || sched == Sched::V8Single) {
        const V8Plan p = plan_v8(step, routes, tile_policy);
        res.dispatches = p.dispatches;
        if (staging) // expert-stationary staging window (B03's r_max)
            for (auto &d : res.dispatches)
                if (d.path == Path::Grouped) { d.tile_rows = staging; count_reads(d, routes); }
        // A row is released when the last dispatch that covers it finishes.
        for (uint32_t i = 0; i < res.dispatches.size(); ++i)
            for (uint32_t r : res.dispatches[i].rows) res.release[r] = i;
        tally(res);
        return res;
    }

    if (sched == Sched::FullBatchOracle) {
        std::vector<uint32_t> all(n);
        for (uint32_t i = 0; i < n; ++i) all[i] = i;
        for (uint32_t layer = 0; layer < kLayers; ++layer) {
            Dispatch d;
            d.path = Path::Grouped;
            d.layer = layer;
            d.m = n;
            d.rows = all;
            build_grouped(d, routes, tile_policy);
            if (staging) { // expert-stationary staging window
                d.tile_rows = staging;
                count_reads(d, routes);
            }
            res.dispatches.push_back(std::move(d));
        }
        for (uint32_t i = 0; i < res.dispatches.size(); ++i)
            for (uint32_t r : res.dispatches[i].rows) res.release[r] = i;
        tally(res);
        return res;
    }

    // For the cross-step variant the two cohorts are two different steps, so
    // they are separated by slot parity rather than by prefill/decode.
    std::vector<std::vector<uint32_t>> co;
    if (sched == Sched::CrossStep) {
        co.assign(2, {});
        for (uint32_t i = 0; i < n; ++i) co[rows[i].slot & 1u].push_back(i);
    } else {
        co = cohorts_of(rows);
    }
    if (sched == Sched::CoResident || sched == Sched::CoResidentEsrs) {
        // One merged grouped dispatch per layer, chunked at 4096, with the
        // decode rows placed inside the prefill chunk so they share its tiles.
        std::vector<uint32_t> merged;
        for (uint32_t r : co[0]) merged.push_back(r);
        // Interleave decode rows into the prefill chunk rather than appending,
        // so they land inside the first 4096-row chunk.
        for (uint32_t i = 0; i < co[1].size(); ++i) {
            const size_t at = co[0].empty() ? 0 : (size_t(i) * (co[0].size() / (co[1].size() + 1)));
            merged.insert(merged.begin() + std::min(at + i, merged.size()), co[1][i]);
        }
        for (uint32_t layer = 0; layer < kLayers; ++layer) {
            for (uint32_t r0 = 0; r0 < merged.size(); r0 += kGroupedChunk) {
                const uint32_t cnt = std::min<uint32_t>(kGroupedChunk, uint32_t(merged.size()) - r0);
                Dispatch d;
                d.path = Path::Grouped;
                d.layer = layer;
                d.m = cnt;
                d.rows.assign(merged.begin() + r0, merged.begin() + r0 + cnt);
                build_grouped(d, routes, tile_policy);
                if (sched == Sched::CoResidentEsrs) {
                    d.tile_rows = staging;
                    count_reads(d, routes);
                }
                res.dispatches.push_back(std::move(d));
            }
        }
        for (uint32_t i = 0; i < res.dispatches.size(); ++i)
            for (uint32_t r : res.dispatches[i].rows) res.release[r] = i;
        tally(res);
        return res;
    }

    // Staggered / Rendezvous: two cohorts, one lane, layer-interleaved, and a
    // cohort's rows are released at the end of its own dispatch.
    //
    // `cross_step` makes the second cohort arrive one whole step later, which
    // is the hypothesis under test: cohorts rendezvous at the same expert tile
    // across staggered steps. `residency` is the byte capacity a staged tile
    // is assumed to survive (assumption A2, a parameter, never a measurement).
    const bool cross_step = sched == Sched::CrossStep;
    uint64_t streamed = 0;
    std::vector<uint64_t> staged_at(size_t(kLayers) * kExperts, UINT64_MAX);
    uint64_t worst_gap = 0;
    for (uint32_t pass = 0; pass < (cross_step ? 2u : 1u); ++pass) {
        for (uint32_t layer = 0; layer < kLayers; ++layer) {
            // In the cross-step variant cohort 1 only runs on the second pass,
            // and cohort 0 only on the first, so the two are a step apart.
            for (uint32_t c = 0; c < 2; ++c) {
                if (co[c].empty()) continue;
                if (cross_step && ((pass == 0 && c == 1) || (pass == 1 && c == 0))) continue;
                Dispatch d;
                d.layer = layer;
                d.cohort = c;
                d.m = uint32_t(co[c].size());
                d.rows = co[c];
                if (d.m >= kGroupedMin) {
                    d.path = Path::Grouped;
                    build_grouped(d, routes, tile_policy);
                } else if (d.m > 1) {
                    d.path = Path::Dedup;
                    build_dedup(d, routes);
                } else {
                    d.path = Path::M1;
                    build_m1(d, routes);
                }
                const Bucket b = bucketize(routes, d.rows);
                const bool try_join = sched == Sched::Rendezvous ||
                                      (cross_step && pass == 1);
                if (try_join) {
                    uint64_t drop = 0, keep = 0;
                    for (uint32_t e = 0; e < kExperts; ++e) {
                        if (!b.count[e]) continue;
                        const uint64_t reads = d.path == Path::Dedup
                                                   ? 1ull
                                                   : (uint64_t(b.count[e]) + d.tile_rows - 1) / d.tile_rows;
                        const uint64_t at = staged_at[size_t(layer) * kExperts + e];
                        const bool resident = at != UINT64_MAX && streamed - at < residency;
                        if (resident) keep += reads;
                        else {
                            drop += reads;
                            if (at != UINT64_MAX) worst_gap = std::max(worst_gap, streamed - at);
                        }
                    }
                    d.routed_reads = drop;
                    res.joined_reads += keep;
                }
                for (uint32_t e = 0; e < kExperts; ++e)
                    if (b.count[e]) staged_at[size_t(layer) * kExperts + e] = streamed;
                streamed += d.bytes();
                const uint32_t idx = uint32_t(res.dispatches.size());
                for (uint32_t r : d.rows) res.release[r] = idx;
                res.dispatches.push_back(std::move(d));
            }
        }
    }
    res.bytes_between = worst_gap;
    tally(res);
    return res;
}

} // namespace q01
