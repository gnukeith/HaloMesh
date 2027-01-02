// Q01 exactness model. Emulates the v8 MoE cross-expert reduction in FP32 with
// the shipped BF16 rounding (hm::bf16 / hm::expand from hip/formats.hpp) so a
// plan can be checked bit-for-bit.
//
// Source contract, hip/linear.hip:
//   dedup_reduce:      sum = 0; for j in 0..topk: sum += expand(partial[order&7]);
//                      store(y, FP32, i, sum + expand(shared_partial))
//   grouped_tile<Shared>: sum = 0; for e in 0..5: sum += expand(out[6*pos+
//                      ((order>>3e)&7)]); store(y, FP32, i, sum + v_shared)
// Both use order = hm::expert_order(ids) = ascending expert id, shared last.
#pragma once

#include <cstdint>
#include <vector>

#include "formats.hpp"
#include "q01_planner.hpp"

namespace q01 {

constexpr uint32_t kNcol = 4; // output columns carried by the differential

// Deterministic per-key values, independent of dispatch grouping.
inline void hash_parts(uint32_t row, uint32_t expert, float out[kNcol][4]) {
    for (uint32_t c = 0; c < kNcol; ++c) {
        uint32_t h = 0x9E3779B9u;
        for (uint32_t key : {row, expert, 11u, c}) {
            h ^= key + 0x7F4A7C15u;
            h *= 0x85EBCA6Bu;
            h ^= h >> 13;
        }
        for (uint32_t p = 0; p < 4; ++p) {
            uint32_t g = h + p * 0x27D4EB2Fu;
            g ^= g >> 15;
            g *= 0x2C1B3C6Du;
            g ^= g >> 12;
            out[c][p] = (float(g & 0xFFFFFFu) / 16777215.0f) * 2.0f - 1.0f;
        }
    }
}

// The shipped group_product / dot_mxfp4_loaded tree.
inline float tree_native(const float p[4]) { return ((p[0] + p[1]) + (p[2] + p[3])); }
// A reassociated FP32 projection sum, i.e. what hm_moe_persistent_fast is
// documented to do (halomesh_kernels.h). Used only as a mutant.
inline float tree_reassoc(const float p[4]) { return ((p[0] + p[1]) + p[2]) + p[3]; }

enum class ReduceMode { Canonical, SlotOrder, SharedFirst };
enum class TreeMode { Native, Reassoc, RawPartial };
enum class PanelMode { Honest, Alias, Drop, DropSmall };

// One (row, expert) W2 contribution, BF16-rounded exactly as the kernel stores
// it, with a wide dynamic range so the seven-term FP32 sum is order sensitive.
inline void contribution(uint32_t row, uint32_t slot, uint32_t expert,
                         const Route &rt, TreeMode tree, float out[kNcol]) {
    const uint32_t e = expert == kShared ? kExperts : expert;
    const float route = expert == kShared ? 1.0f : rt.w[slot];
    float parts[kNcol][4];
    hash_parts(row, e, parts);
    for (uint32_t c = 0; c < kNcol; ++c) {
        const float base = tree == TreeMode::Reassoc ? tree_reassoc(parts[c]) : tree_native(parts[c]);
        float v = base * route;
        // Real W2 outputs span a wide range across experts. Without the spread
        // the FP32 sum is exact and a wrong order would pass silently.
        uint32_t h = (row * 73856093u) ^ (e * 19349663u) ^ 0x5BD1E995u;
        h ^= h >> 15;
        h *= 0x2C1B3C6Du;
        float scale = 1.0f;
        int exp2 = int(h % 41u) - 20;
        for (int i = 0; i < (exp2 < 0 ? -exp2 : exp2); ++i)
            scale *= exp2 < 0 ? 0.5f : 2.0f;
        out[c] = tree == TreeMode::RawPartial ? v * scale : hm::expand(hm::bf16(v * scale));
    }
}

// The reduction sequence a reducer applies to one row.
inline void reduce_sequence(const Route &rt, uint32_t row, ReduceMode mode,
                            uint32_t seq[kTopK + 1], uint32_t &n) {
    const uint32_t order = hm::expert_order(rt.ids, kExperts, kTopK);
    n = 0;
    if (mode == ReduceMode::SharedFirst) seq[n++] = kTopK; // shared slot
    if (mode == ReduceMode::Canonical || mode == ReduceMode::SharedFirst)
        for (uint32_t i = 0; i < kTopK; ++i) seq[n++] = (order >> (3 * i)) & 7u;
    else
        for (uint32_t i = 0; i < kTopK; ++i) seq[n++] = i;
    if (mode != ReduceMode::SharedFirst) seq[n++] = kTopK; // shared last
}

// Execute a plan: produced[(row,slot)] = staged expert, then reduce.
struct Produced {
    std::vector<int64_t> staged; // [rows*(kTopK+1)], -1 = absent
    explicit Produced(uint32_t rows) : staged(size_t(rows) * (kTopK + 1), -1) {}
};

inline void produced_from_plan(const std::vector<Dispatch> &plan, Produced &p,
                               const std::vector<Route> &routes,
                               PanelMode panel) {
    for (const auto &d : plan) {
        if (d.path == Path::Grouped) {
            for (uint32_t j = 0; j < d.jobs.size(); ++j) {
                const uint32_t flat = d.jobs[j], i = flat / kTopK, s = flat % kTopK;
                p.staged[size_t(d.rows[i]) * (kTopK + 1) + s] =
                    int64_t(routes[d.rows[i]].ids[s]);
            }
            for (uint32_t i = 0; i < d.m; ++i)
                p.staged[size_t(d.rows[i]) * (kTopK + 1) + kTopK] = int64_t(kShared);
        } else if (d.path == Path::Dedup) {
            for (uint32_t l = 0; l < d.dedup_ids.size(); ++l)
                for (uint32_t flat : d.dedup_jobs[l]) {
                    const uint32_t i = flat / kTopK, s = flat % kTopK;
                    p.staged[size_t(d.rows[i]) * (kTopK + 1) + s] =
                        int64_t(d.dedup_ids[l]);
                }
            for (uint32_t i = 0; i < d.m; ++i)
                p.staged[size_t(d.rows[i]) * (kTopK + 1) + kTopK] = int64_t(kShared);
        } else {
            for (uint32_t i = 0; i < d.m; ++i) {
                const uint32_t r = d.rows[i];
                for (uint32_t s = 0; s < kTopK; ++s)
                    p.staged[size_t(r) * (kTopK + 1) + s] = int64_t(routes[r].ids[s]);
                p.staged[size_t(r) * (kTopK + 1) + kTopK] = int64_t(kShared);
            }
        }
    }
    if (panel == PanelMode::Alias) {
        for (auto &v : p.staged)
            if (v >= 0 && uint32_t(v) != kShared) v = int64_t(uint32_t(v) - 1);
    } else if (panel == PanelMode::Drop || panel == PanelMode::DropSmall) {
        uint32_t best = 0;
        if (panel == PanelMode::Drop) {
            float best_mag = -1.0f;
            for (uint32_t s = 0; s < kTopK; ++s) {
                float c[kNcol];
                contribution(0, s, routes[0].ids[s], routes[0], TreeMode::Native, c);
                float mag = 0;
                for (uint32_t q = 0; q < kNcol; ++q) mag += c[q] * c[q];
                if (mag > best_mag) { best_mag = mag; best = s; }
            }
        }
        p.staged[size_t(0) * (kTopK + 1) + best] = -1;
    }
}

inline void forward(const Produced &p, const std::vector<Route> &routes,
                    uint32_t total_rows, ReduceMode rmode, TreeMode tmode,
                    std::vector<float> &y) {
    y.assign(size_t(total_rows) * kNcol, 0.0f);
    for (uint32_t r = 0; r < total_rows; ++r) {
        uint32_t seq[kTopK + 1], n = 0;
        reduce_sequence(routes[r], r, rmode, seq, n);
        float total[kNcol] = {0, 0, 0, 0};
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t slot = seq[i];
            const int64_t staged = p.staged[size_t(r) * (kTopK + 1) + slot];
            if (staged < 0) continue;
            float c[kNcol];
            contribution(r, slot == kTopK ? kTopK : slot, uint32_t(staged),
                         routes[r], tmode, c);
            for (uint32_t q = 0; q < kNcol; ++q) total[q] += c[q];
        }
        for (uint32_t q = 0; q < kNcol; ++q) y[size_t(r) * kNcol + q] = total[q];
    }
}

inline bool bit_equal(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

} // namespace q01
