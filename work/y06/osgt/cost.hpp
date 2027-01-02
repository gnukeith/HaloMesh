// cost.hpp - the analytical round / wire / memory model, derived from the
// transport mode table and the shard geometry. tests.cpp cross-checks it
// against the counted simulation, so the numbers in REPORT.md are not
// hand-waved arithmetic.
#pragma once

#include "model.hpp"
#include "tail.hpp"

#include <algorithm>
#include <cstdint>

namespace osgt {

struct Cost {
    uint32_t rounds = 0;
    uint64_t sent[3] = {0, 0, 0};
    uint64_t recv[3] = {0, 0, 0};
    uint64_t down_macs[3] = {0, 0, 0};
    uint64_t scored[3] = {0, 0, 0};  // candidate dot products, each kHidden MACs
};

inline uint64_t ceil2_3(uint64_t v) { return (v * 2u + 2u) / 3u; }

// One allreduce of n elements: rounds and per-rank wire bytes.
inline void add_allreduce(Cost &c, Mode mode, uint32_t n) {
    const uint64_t wire = uint64_t(n) * (bf16_input(mode) ? 2u : 4u);
    const uint64_t outb = uint64_t(n) * (bf16_output(mode) ? 2u : 4u);
    if (one_round(mode)) {
        c.rounds += 1;
        for (int r = 0; r < 3; ++r) {
            c.sent[r] += 2u * wire;
            c.recv[r] += 2u * wire;
        }
    } else {
        c.rounds += 2;
        for (int r = 0; r < 3; ++r) {
            c.sent[r] += ceil2_3(wire) + ceil2_3(outb);
            c.recv[r] += ceil2_3(wire) + ceil2_3(outb);
        }
    }
}

// active == nullptr reproduces the shipped sizing, which pays for all bs
// slots at every depth even when only a few are still active. Passing the
// per-depth active counts models the ragged-aware alternative, which needs a
// row-compaction step that is not built here.
inline Cost model_cost(int variant, const Geometry &g, uint32_t bs, uint32_t depths,
                       const uint32_t *active = nullptr, uint32_t owner = 0) {
    Cost c;
    uint32_t head_rows[3], inter_ext[3];
    split32_extents(g.vocab, head_rows);
    split32_extents(g.tail_inter, inter_ext);
    for (uint32_t d = 0; d < depths; ++d) {
        const uint32_t rows = active ? active[d] : bs;
        const uint32_t n_down = rows * g.hidden;
        const uint32_t n_score = rows * g.k_cand;
        if (variant == V_BASELINE) {
            add_allreduce(c, bf16_mode(n_down, true), n_down);
            add_allreduce(c, host_f32_mode(n_score), n_score);
            c.rounds += 1;  // symmetric inline agreement
            for (int r = 0; r < 3; ++r) {
                c.sent[r] += 2u * 72u;
                c.recv[r] += 2u * 72u;
                c.down_macs[r] += uint64_t(rows) * inter_ext[r] * g.hidden;
                c.scored[r] += uint64_t(rows) * (uint64_t(g.k_cand) * head_rows[r] / g.vocab);
            }
        } else if (variant == V1_HEAD_REPLICA) {
            add_allreduce(c, bf16_mode(n_down, true), n_down);
            // The agreement stays the existing symmetric inline exchange: the
            // peers can still fail in their act/down GEMM, so the owner has to
            // learn their status. Only the score allreduce disappears.
            c.rounds += 1;
            for (int r = 0; r < 3; ++r) {
                c.sent[r] += 2u * 72u;
                c.recv[r] += 2u * 72u;
                c.down_macs[r] += uint64_t(rows) * inter_ext[r] * g.hidden;
            }
            c.scored[owner] += uint64_t(rows) * g.k_cand;
        } else if (variant == V1B_ACT_GATHER) {
            c.rounds += 1;  // act-shard allgather
            for (int r = 0; r < 3; ++r) {
                const uint64_t b = uint64_t(rows) * inter_ext[r] * sizeof(uint16_t);
                c.sent[r] += 2u * b;
                c.recv[r] += uint64_t(rows) * (inter_ext[(r + 1) % 3] + inter_ext[(r + 2) % 3]) *
                             sizeof(uint16_t);
            }
            c.rounds += 1;  // symmetric inline agreement, unchanged
            for (int r = 0; r < 3; ++r) {
                c.sent[r] += 2u * 72u;
                c.recv[r] += 2u * 72u;
            }
            c.down_macs[owner] += uint64_t(rows) * g.tail_inter * g.hidden;
            c.scored[owner] += uint64_t(rows) * g.k_cand;
        } else {
            c.down_macs[owner] += uint64_t(rows) * g.tail_inter * g.hidden;
            c.scored[owner] += uint64_t(rows) * g.k_cand;
        }
    }
    if (variant == V2_FULL_REPLICA) {
        c.rounds += 1;  // one broadcast of status + mask + counts + selected ids
        const uint64_t bytes = 8u + uint64_t(bs) * 4u + uint64_t(bs) * g.block * 4u;
        c.sent[owner] += 2u * bytes;
        for (int r = 0; r < 3; ++r)
            if (r != int(owner)) c.recv[r] += bytes;
    }
    return c;
}

// Critical-path GPU work in FLOPs: the slowest rank decides.
inline double critical_flops(const Cost &c, uint32_t hidden) {
    double worst = 0.0;
    for (int r = 0; r < 3; ++r) {
        const double f = 2.0 * (double(c.down_macs[r]) + double(c.scored[r]) * double(hidden));
        if (f > worst) worst = f;
    }
    return worst;
}

// Extra resident bytes the owner must hold, by variant.
inline uint64_t owner_extra_bytes(int variant, const Geometry &g, uint32_t owner) {
    uint32_t head_rows[3], inter_ext[3];
    split32_extents(g.vocab, head_rows);
    split32_extents(g.tail_inter, inter_ext);
    uint64_t total = 0;
    for (uint32_t r = 0; r < 3; ++r) {
        if (r == owner) continue;
        total += uint64_t(head_rows[r]) * g.hidden * 2u;      // head shard
        if (variant == V1_HEAD_REPLICA) continue;
        total += uint64_t(g.hidden) * inter_ext[r] * 2u;      // tail_down_proj shard
        if (variant == V1B_ACT_GATHER) continue;
        total += uint64_t(g.vocab) * 2u * inter_ext[r] * 2u;  // tail_gu_e_cache shard
        total += uint64_t(2u * inter_ext[r]) * g.hidden * 2u; // tail_gu_h shard
        total += uint64_t(2u * inter_ext[r]) * g.hidden * 2u; // E-side gate/up shard
    }
    return total;
}

// The same bytes have to cross the fabric once at load.
inline uint64_t owner_load_bytes(int variant, const Geometry &g, uint32_t owner) {
    return owner_extra_bytes(variant, g, owner);
}

// Breakeven round latency: the candidate wins when
//   (R_b - R_c) * L + (B_b - B_c) / W  >=  (G_c - G_b) / F
inline double breakeven_latency_us(const Cost &base, const Cost &cand, uint32_t hidden,
                                   double flops_per_s, double wire_bytes_per_s) {
    const double d_rounds = double(base.rounds) - double(cand.rounds);
    const double d_bytes = double(base.sent[0]) - double(cand.sent[0]);
    const double d_flops = critical_flops(cand, hidden) - critical_flops(base, hidden);
    if (d_rounds <= 0.0) return -1.0;  // never wins on rounds
    const double rhs = d_flops / flops_per_s - d_bytes / wire_bytes_per_s;
    return 1e6 * rhs / d_rounds;
}

}  // namespace osgt
