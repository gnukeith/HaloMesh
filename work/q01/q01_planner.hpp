// Q01 host planner. Binds to the real v8 grouping descriptors by including the
// shipped headers unmodified and filling the shipped structures:
//   hip/selection.hpp : hm::expert_order
//   hip/grouped.hpp   : hm::ExpertJobs, hm::DecodeSchedule, hm::ExpertTile,
//                       hm::job_mask, hm::collect_mask, hm::first_job,
//                       hm::collect_jobs, hm::long_list, hm::expert_rows,
//                       hm::expert_tile, hm::tile_limit, hm::tile_capacity,
//                       hm::valid_span, hm::schedule_bytes
// No device, no HIP, no network. Header-only so the checker can include it.
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "selection.hpp"
#include "grouped.hpp"

namespace q01 {

// ---------------------------------------------------------------- geometry
// reference-v8/kernels/runtime/src/runtime_internal.hpp:36-52,236-237
constexpr uint32_t kHidden = 5120;
constexpr uint32_t kMoeInter = 2304;
constexpr uint32_t kLocalInter = kMoeInter / 3; // 768, loader.cpp split32
constexpr uint32_t kExperts = 384;
constexpr uint32_t kTopK = 6;
constexpr uint32_t kLayers = 40;
constexpr uint32_t kGroupedMin = 65;      // Engine::grouped_min
constexpr uint32_t kGroupedChunk = 4096;  // kMoeGroupedMaxRows = kAttnBatchRows
constexpr uint32_t kDedupChunk = 64;      // kDedupChunkRows
constexpr uint32_t kMaxDraftBlock = 8;    // kMaxDraftBlock
constexpr uint32_t kShared = 0xffffffffu; // sentinel, not a real expert id

// ------------------------------------------------------------- byte model
// Rank-local shards only. w1/w3 = [768,5120], w2 = [5120,768].
constexpr uint64_t mxfp4_bytes(uint64_t n, uint64_t k) { return n * k / 2 + n * (k / 32); }
constexpr uint64_t fp8_bytes(uint64_t n, uint64_t k) {
    return n * k + ((n + 31) / 32) * (k / 32);
}
constexpr uint64_t kRoutedMatrix = mxfp4_bytes(kLocalInter, kHidden);   // 2,088,960
constexpr uint64_t kRoutedBundle = 3 * kRoutedMatrix;                   // 6,266,880
constexpr uint64_t kSharedMatrix = fp8_bytes(kLocalInter, kHidden);     // 3,936,000
constexpr uint64_t kSharedBundle = 3 * kSharedMatrix;                   // 11,808,000
static_assert(kRoutedMatrix == 2088960ull, "routed matrix bytes");
static_assert(kRoutedBundle == 6266880ull, "routed bundle bytes");
static_assert(kSharedMatrix == 3936000ull, "shared matrix bytes");
static_assert(kSharedBundle == 11808000ull, "shared bundle bytes");

// ------------------------------------------------------------------- rng
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return uint32_t(next() % n); }
    double unit() { return double(next() >> 11) / 9007199254740992.0; }
};

// ----------------------------------------------------------------- routes
struct Route {
    uint32_t ids[kTopK];
    float w[kTopK];
};

enum class Mode { Uniform, Zipf, Skew, Disjoint };

// Deterministic valid routes: kTopK distinct in-range ids per row.
inline std::vector<Route> gen_routes(uint32_t rows, Mode mode, uint64_t seed,
                                     double alpha = 1.1) {
    Rng rng(seed);
    std::vector<Route> out(rows);
    std::vector<double> zipf;
    if (mode == Mode::Zipf) {
        zipf.resize(kExperts);
        double total = 0;
        for (uint32_t i = 0; i < kExperts; ++i) {
            zipf[i] = 1.0 / double(i + 1) * 1.0;
            zipf[i] = 1.0 / std::pow(double(i + 1), alpha);
            total += zipf[i];
        }
        for (auto &v : zipf) v /= total;
    }
    std::vector<uint32_t> pool;
    if (mode == Mode::Disjoint) {
        pool.resize(kExperts);
        for (uint32_t i = 0; i < kExperts; ++i) pool[i] = i;
        for (uint32_t i = kExperts; i > 1; --i)
            std::swap(pool[i - 1], pool[rng.below(i)]);
    }
    uint32_t base[kTopK];
    if (mode == Mode::Skew) {
        for (uint32_t i = 0; i < kTopK; ++i) base[i] = rng.below(kExperts);
        std::sort(base, base + kTopK);
        for (uint32_t i = 1; i < kTopK; ++i)
            if (base[i] == base[i - 1]) base[i] = (base[i] + 1) % kExperts;
        std::sort(base, base + kTopK);
        for (uint32_t i = 1; i < kTopK; ++i)
            if (base[i] == base[i - 1]) { // repair after modulo collision
                for (uint32_t j = kExperts; j-- > 0;) {
                    bool used = false;
                    for (uint32_t q = 0; q < i; ++q) used |= base[q] == j;
                    if (!used) { base[i] = j; break; }
                }
            }
    }
    for (uint32_t r = 0; r < rows; ++r) {
        Route &rt = out[r];
        if (mode == Mode::Skew) {
            for (uint32_t i = 0; i < kTopK; ++i) rt.ids[i] = base[i];
        } else if (mode == Mode::Disjoint) {
            if (uint64_t(r + 1) * kTopK > kExperts) {
                std::fprintf(stderr, "disjoint needs rows*topk <= experts\n");
                std::abort();
            }
            for (uint32_t i = 0; i < kTopK; ++i)
                rt.ids[i] = pool[r * kTopK + i];
        } else if (mode == Mode::Uniform) {
            uint32_t n = 0;
            while (n < kTopK) {
                uint32_t c = rng.below(kExperts);
                bool dup = false;
                for (uint32_t i = 0; i < n; ++i) dup |= rt.ids[i] == c;
                if (!dup) rt.ids[n++] = c;
            }
        } else {
            uint32_t n = 0;
            while (n < kTopK) {
                double u = rng.unit(), acc = 0;
                uint32_t c = kExperts - 1;
                for (uint32_t i = 0; i < kExperts; ++i) {
                    acc += zipf[i];
                    if (u <= acc) { c = i; break; }
                }
                bool dup = false;
                for (uint32_t i = 0; i < n; ++i) dup |= rt.ids[i] == c;
                if (!dup) rt.ids[n++] = c;
            }
        }
        // router.hpp route_weight: raw/(total+1e-20)*1.5, raw > 0.
        float raw[kTopK];
        double total = 0;
        for (uint32_t i = 0; i < kTopK; ++i) {
            raw[i] = float(0.2 + 0.8 * rng.unit());
            total += raw[i];
        }
        for (uint32_t i = 0; i < kTopK; ++i)
            rt.w[i] = float(double(raw[i]) / (total + 1e-20) * 1.5);
    }
    return out;
}

inline bool routes_valid(const std::vector<Route> &routes) {
    for (const auto &rt : routes) {
        for (uint32_t i = 0; i < kTopK; ++i) {
            if (rt.ids[i] >= kExperts) return false;
            for (uint32_t j = 0; j < i; ++j)
                if (rt.ids[i] == rt.ids[j]) return false;
        }
        // Reject exactly the way the device does.
        if (hm::expert_order(rt.ids, kExperts, kTopK) == UINT32_MAX) return false;
    }
    return true;
}

// ------------------------------------------------------------------- rows
struct RowRef {
    uint32_t seq = 0;      // session id
    uint32_t slot = 0;     // plan slot index
    uint32_t pos = 0;      // absolute sequence position
    bool prefill = false;  // SlotMeta::kind == 1
    uint32_t tag = 0;      // opaque token id, for identity checks
};

// --------------------------------------------------------------- dispatch
enum class Path { M1, Dedup, Grouped };

// One kernel launch over `rows` at one layer. Field names mirror the shipped
// descriptors: grouped uses hm_moe_grouped{offsets,jobs,routes,m}; dedup uses
// hm::DecodeSchedule<Rows>{count,order,active,long_count}.
struct Dispatch {
    Path path = Path::Dedup;
    uint32_t layer = 0;
    uint32_t cohort = 0;
    uint32_t m = 0;             // rows in the launch
    uint32_t tile_rows = 0;     // hm::expert_rows(m,384) | kDedupChunk | 1
    uint32_t shared_rpr = 1;    // rows per shared staging
    std::vector<uint32_t> rows; // global row indices, launch order

    // grouped CSR
    std::vector<uint32_t> offsets; // [kExperts+1]
    std::vector<uint32_t> jobs;    // [m*kTopK], flattened slot row*kTopK+slot
    std::vector<hm::ExpertTile> tiles;

    // dedup schedule, filled into the real hm::DecodeSchedule<Rows>
    uint32_t dedup_count = 0, dedup_long_count = 0;
    std::vector<uint32_t> dedup_ids, dedup_counts;
    std::vector<std::vector<uint32_t>> dedup_jobs;

    uint64_t routed_reads = 0, shared_reads = 0;
    uint64_t bytes() const {
        return routed_reads * kRoutedBundle + shared_reads * kSharedBundle;
    }
};

// Distinct-expert count of a row set, and the tile-capped read count.
struct Bucket {
    std::vector<uint32_t> count; // [kExperts]
    uint32_t distinct = 0;
};

inline Bucket bucketize(const std::vector<Route> &routes,
                        const std::vector<uint32_t> &rows) {
    Bucket b;
    b.count.assign(kExperts, 0);
    for (uint32_t r : rows)
        for (uint32_t s = 0; s < kTopK; ++s) b.count[routes[r].ids[s]]++;
    for (uint32_t e = 0; e < kExperts; ++e)
        if (b.count[e]) b.distinct++;
    return b;
}

// Reads a dispatch really performs, from the shipped tile rule.
inline void count_reads(Dispatch &d, const std::vector<Route> &routes) {
    const Bucket b = bucketize(routes, d.rows);
    d.routed_reads = 0;
    d.shared_reads = 0;
    if (d.path == Path::M1) {
        d.routed_reads = uint64_t(d.m) * kTopK;
        d.shared_reads = d.m;
        return;
    }
    if (d.path == Path::Dedup) {
        // Every active list stages its expert once: list.count <= m <= Limit.
        d.routed_reads = b.distinct;
        d.shared_reads = 1;
        return;
    }
    for (uint32_t e = 0; e < kExperts; ++e) {
        if (!b.count[e]) continue;
        d.routed_reads += (b.count[e] + d.tile_rows - 1) / d.tile_rows;
    }
    d.shared_reads = (uint64_t(d.m) + d.shared_rpr - 1) / d.shared_rpr;
}

// Tile policy for a grouped dispatch.
//   0 = v8 rule, hm::expert_rows(m, kExperts)
//   1 = tile-aware: the smallest shipped tile (16/32/64) that holds the
//       busiest expert, so reads collapse to the distinct-expert count
//   n = a fixed tile of n rows, for the fixed-T impossibility control
// grouped_project is instantiated for Rows in {16,32,64} only.
inline uint32_t choose_tile(uint32_t m, uint32_t max_count, uint32_t policy) {
    if (policy == 1) return max_count <= 16 ? 16 : (max_count <= 32 ? 32 : 64);
    if (policy >= 16) return policy;
    return hm::expert_rows(m, kExperts);
}

// ------------------------------------------------------------ grouped CSR
// Mirrors hm_moe_route_topk6_fp32 + grouped_schedule: ascending expert id,
// jobs are a permutation of the flattened route slots.
inline void build_grouped(Dispatch &d, const std::vector<Route> &routes, uint32_t tile_policy = 0) {
    const uint32_t m = d.m;
    uint32_t max_count = 0;
    {
        std::vector<uint32_t> cnt(kExperts, 0);
        for (uint32_t r : d.rows)
            for (uint32_t s = 0; s < kTopK; ++s) cnt[routes[r].ids[s]]++;
        for (uint32_t e = 0; e < kExperts; ++e) max_count = std::max(max_count, cnt[e]);
    }
    d.tile_rows = choose_tile(m, max_count, tile_policy);
    d.shared_rpr = 64;
    d.offsets.assign(kExperts + 1, 0);
    for (uint32_t r : d.rows)
        for (uint32_t s = 0; s < kTopK; ++s) d.offsets[routes[r].ids[s] + 1]++;
    for (uint32_t e = 0; e < kExperts; ++e) d.offsets[e + 1] += d.offsets[e];
    d.jobs.assign(size_t(m) * kTopK, 0);
    std::vector<uint32_t> cursor(d.offsets.begin(), d.offsets.end() - 1);
    for (uint32_t i = 0; i < m; ++i) {
        const uint32_t r = d.rows[i];
        for (uint32_t s = 0; s < kTopK; ++s)
            d.jobs[cursor[routes[r].ids[s]]++] = i * kTopK + s;
    }
    d.tiles.clear();
    for (uint32_t e = 0; e < kExperts; ++e) {
        const uint32_t begin = d.offsets[e], end = d.offsets[e + 1];
        if (begin == end) continue;
        for (uint32_t b = begin; b < end; b += d.tile_rows)
            d.tiles.push_back(hm::expert_tile(e, b, end, d.tile_rows));
    }
    // linear.hip:1468 validates the whole expert span, not each tile.
    for (uint32_t e = 0; e < kExperts; ++e)
        if (!hm::valid_span(e, d.offsets[e], d.offsets[e + 1], m, kExperts)) {
            std::fprintf(stderr, "grouped expert span invalid e=%u begin=%u end=%u m=%u\n",
                         e, d.offsets[e], d.offsets[e + 1], m);
            std::abort();
        }
    for (const auto &t : d.tiles)
        if (!t.rows || t.rows > d.tile_rows || t.begin < d.offsets[t.id] ||
            t.begin + t.rows > d.offsets[t.id + 1]) {
            std::fprintf(stderr, "grouped tile bounds invalid e=%u begin=%u rows=%u\n",
                         t.id, t.begin, t.rows);
            std::abort();
        }
    if (d.tiles.size() > hm::tile_capacity(m, kExperts)) {
        std::fprintf(stderr, "grouped tiles %zu exceed capacity %u\n",
                     d.tiles.size(), hm::tile_capacity(m, kExperts));
        std::abort();
    }
    count_reads(d, routes);
}

// ------------------------------------------------------------ dedup schedule
// Faithful host port of hip/linear.hip build_schedule<Rows,Split,Short>,
// writing the real hm::DecodeSchedule<Rows>.
struct DedupShape { uint32_t M, Size, Limit; bool split, mask_path; };

// launch_dedup template selection, hm_moe_decode_dedup (native=0, allow_split=0).
inline DedupShape dedup_shape(uint32_t m) {
    if (m >= 9) {
        if (m <= 16) return {3, 16, 16, true, false};
        if (m <= 32) return {3, 64, 32, true, false};
        return {3, 64, 64, true, false};
    }
    if (m >= 5 && m <= 8) return {1, 16, 8, true, true};
    if (m <= 4) return {4, 16, 16, false, false};
    if (m <= 8) return {8, 16, 16, false, false};
    if (m <= 16) return {16, 16, 16, false, false};
    return {16, 64, 32, false, false};
}

template <uint32_t Rows>
static void fill_schedule(const std::vector<uint32_t> &ids, uint32_t m,
                          const DedupShape &sh, Dispatch &d) {
    const uint32_t slots = m * kTopK;
    std::vector<unsigned char> raw(hm::schedule_bytes(m), 0);
    auto *sched = reinterpret_cast<hm::DecodeSchedule<Rows> *>(raw.data());
    sched->count = 0;
    sched->long_count = 0;
    for (uint32_t t = 0; t < m; ++t) {
        uint32_t order = hm::expert_order(ids.data() + size_t(t) * kTopK, kExperts, kTopK);
        if (order == UINT32_MAX) {
            std::fprintf(stderr, "dedup schedule rejected a route\n");
            std::abort();
        }
        sched->order[t] = order;
    }
    const uint32_t short_cap = sh.M <= 2 ? sh.M : 3;
    // The shipped mask path is instantiated only for Rows == 16
    // (build_schedule: static_assert(Rows == 16 && Split)), and hm::collect_mask
    // takes ExpertJobs<16>&. Anything else must use the first_job path.
    uint32_t count = 0, heavy = 0;
    for (uint32_t t = 0; t < slots; ++t) {
        bool active = true, large = false;
        uint64_t mask = 0;
        if constexpr (Rows == 16) {
            if (sh.mask_path) { // Short < 3, Rows == 16 only
                mask = hm::job_mask(ids.data(), slots, t);
                active = uint32_t(__builtin_ctzll(mask)) == t;
                large = uint32_t(__builtin_popcountll(mask)) > short_cap;
            } else {
                active = hm::first_job(ids.data(), t);
                large = sh.split && hm::long_list(ids.data(), slots, t);
            }
        } else {
            active = hm::first_job(ids.data(), t);
            large = sh.split && hm::long_list(ids.data(), slots, t);
        }
        if (!active) continue;
        const uint32_t i = large ? 8 * Rows - 1 - heavy++ : count++;
        if constexpr (Rows == 16) {
            if (sh.mask_path) { hm::collect_mask(sched->active[i], ids[t], mask); continue; }
        }
        hm::collect_jobs(sched->active[i], ids.data(), slots, t);
    }
    sched->count = count + (sh.split ? heavy : 0);
    sched->long_count = sh.split ? heavy : 0;

    d.dedup_count = sched->count;
    d.dedup_long_count = sched->long_count;
    d.dedup_ids.clear();
    d.dedup_counts.clear();
    d.dedup_jobs.clear();
    // The device addresses the short queue from index 0 and the long queue
    // from 8*Rows-1 downward (dedup_shared_long: active[8*Size - entry]), so a
    // plain 0..count-1 walk would miss every long list.
    const uint32_t short_n = sched->count - sched->long_count;
    for (uint32_t i = 0; i < short_n; ++i) {
        const auto &a = sched->active[i];
        d.dedup_ids.push_back(a.id);
        d.dedup_counts.push_back(a.count);
        d.dedup_jobs.emplace_back(a.jobs, a.jobs + a.count);
    }
    for (uint32_t i = 0; i < sched->long_count; ++i) {
        const auto &a = sched->active[8 * Rows - 1 - i];
        d.dedup_ids.push_back(a.id);
        d.dedup_counts.push_back(a.count);
        d.dedup_jobs.emplace_back(a.jobs, a.jobs + a.count);
    }
    // Structural invariant: the active lists are exactly the distinct experts,
    // and their union is exactly the m*kTopK slots.
    uint64_t total = 0;
    for (auto c : d.dedup_counts) total += c;
    if (total != slots) {
        std::fprintf(stderr, "dedup schedule lost slots: %llu != %u\n",
                     (unsigned long long)total, slots);
        std::abort();
    }
}

inline void build_dedup(Dispatch &d, const std::vector<Route> &routes) {
    const uint32_t m = d.m;
    const DedupShape sh = dedup_shape(m);
    std::vector<uint32_t> ids(size_t(m) * kTopK);
    for (uint32_t i = 0; i < m; ++i) {
        const uint32_t r = d.rows[i];
        for (uint32_t s = 0; s < kTopK; ++s) ids[i * kTopK + s] = routes[r].ids[s];
    }
    if (sh.Size == 16) fill_schedule<16>(ids, m, sh, d);
    else fill_schedule<64>(ids, m, sh, d);
    d.tile_rows = kDedupChunk;
    d.shared_rpr = kDedupChunk;
    count_reads(d, routes);
}

inline void build_m1(Dispatch &d, const std::vector<Route> &routes) {
    d.tile_rows = 1;
    d.shared_rpr = 1;
    d.dedup_count = 0;
    d.dedup_long_count = 0;
    d.dedup_ids.clear();
    d.dedup_counts.clear();
    d.dedup_jobs.clear();
    count_reads(d, routes);
}

// ------------------------------------------------------- structural checks
// Every row must end up with exactly its own six routed slots staged against
// its own expert ids, plus one shared slot. Independent of float behaviour.
inline std::vector<std::string> structural_violations(
    const std::vector<Dispatch> &plan, const std::vector<Route> &routes,
    uint32_t total_rows) {
    // produced[(row,slot)] = staged expert id
    std::vector<int64_t> produced(size_t(total_rows) * (kTopK + 1), -1);
    auto mark = [&](uint32_t row, uint32_t slot, uint32_t expert) {
        produced[size_t(row) * (kTopK + 1) + slot] = int64_t(expert);
    };
    for (const auto &d : plan) {
        for (uint32_t i = 0; i < d.m; ++i) {
            const uint32_t r = d.rows[i];
            if (r >= total_rows) return {"row index out of range"};
        }
        if (d.path == Path::Grouped) {
            for (uint32_t j = 0; j < d.jobs.size(); ++j) {
                const uint32_t flat = d.jobs[j];
                const uint32_t i = flat / kTopK, s = flat % kTopK;
                const uint32_t e = routes[d.rows[i]].ids[s];
                mark(d.rows[i], s, e);
            }
            for (uint32_t i = 0; i < d.m; ++i) mark(d.rows[i], kTopK, kShared);
        } else if (d.path == Path::Dedup) {
            for (uint32_t l = 0; l < d.dedup_ids.size(); ++l)
                for (uint32_t flat : d.dedup_jobs[l]) {
                    const uint32_t i = flat / kTopK, s = flat % kTopK;
                    mark(d.rows[i], s, d.dedup_ids[l]);
                }
            for (uint32_t i = 0; i < d.m; ++i) mark(d.rows[i], kTopK, kShared);
        } else {
            for (uint32_t i = 0; i < d.m; ++i) {
                const uint32_t r = d.rows[i];
                for (uint32_t s = 0; s < kTopK; ++s) mark(r, s, routes[r].ids[s]);
                mark(r, kTopK, kShared);
            }
        }
    }
    std::vector<std::string> bad;
    for (uint32_t r = 0; r < total_rows; ++r) {
        for (uint32_t s = 0; s < kTopK; ++s) {
            int64_t got = produced[size_t(r) * (kTopK + 1) + s];
            if (got < 0) bad.push_back("missing row " + std::to_string(r) + " slot " + std::to_string(s));
            else if (uint32_t(got) != routes[r].ids[s])
                bad.push_back("wrong expert row " + std::to_string(r) + " slot " + std::to_string(s));
        }
        int64_t sh = produced[size_t(r) * (kTopK + 1) + kTopK];
        if (sh != int64_t(kShared)) bad.push_back("shared missing row " + std::to_string(r));
    }
    return bad;
}

} // namespace q01
