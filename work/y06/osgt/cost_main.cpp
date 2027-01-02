// cost_main.cpp - the report tables. Every number here comes from cost.hpp,
// which tests.cpp cross-checks against the counted simulation.
#include "cost.hpp"
#include "fixture.hpp"

#include <cstdio>
#include <vector>

using namespace osgt;

static void print_shards(const Geometry &g) {
    uint32_t head_rows[3], inter_ext[3];
    split32_extents(g.vocab, head_rows);
    split32_extents(g.tail_inter, inter_ext);
    std::printf("geometry: hidden=%u vocab=%u tail_inter=%u block=%u slots=%u k_cand=%u\n",
                g.hidden, g.vocab, g.tail_inter, g.block, g.slots, g.k_cand);
    for (int r = 0; r < 3; ++r)
        std::printf("  rank %d: head rows %6u (off %6u)  inter cols %5u (off %5u)\n", r,
                    head_rows[r], split32_offset(g.vocab, uint32_t(r)), inter_ext[r],
                    split32_offset(g.tail_inter, uint32_t(r)));
    std::printf("  mode flips: down allreduce is one round while bs*%u*4 < 65536 (bs <= 3),\n"
                "              score allreduce is one round while bs*%u*4 < 65536 (bs <= 15)\n",
                g.hidden, g.k_cand);
}

static void print_uniform(const Geometry &g) {
    std::printf("\n== uniform full-depth greedy batch, %u depths ==\n", g.block - 1u);
    std::printf("%-4s %-20s %7s %14s %14s %14s\n", "bs", "variant", "rounds", "sent rank0",
                "sent rank1", "crit GFLOP");
    for (uint32_t bs : {1u, 8u, 16u}) {
        for (int v : {int(V_BASELINE), int(V1_HEAD_REPLICA), int(V1B_ACT_GATHER),
                      int(V2_FULL_REPLICA)}) {
            const Cost c = model_cost(v, g, bs, g.block - 1u);
            std::printf("%-4u %-20s %7u %14llu %14llu %14.3f\n", bs, variant_name(v), c.rounds,
                        (unsigned long long)c.sent[0], (unsigned long long)c.sent[1],
                        critical_flops(c, g.hidden) / 1e9);
        }
    }
}

static void print_ragged(const Geometry &g) {
    const std::vector<uint8_t> tk = {8, 8, 8, 8, 4, 4, 2, 1};
    const uint32_t bs = uint32_t(tk.size());
    std::vector<uint32_t> active(g.block - 1u, 0u);
    for (uint32_t j = 1; j < g.block; ++j)
        for (uint8_t k : tk)
            if (j < k) ++active[j - 1u];
    uint32_t slot_depths = 0;
    for (uint32_t a : active) slot_depths += a;
    std::printf("\n== ragged 8-session batch, target_k = 8,8,8,8,4,4,2,1 ==\n");
    std::printf("  active slots per depth:");
    for (uint32_t a : active) std::printf(" %u", a);
    std::printf("  (sum %u of %u uniform slot-depths)\n", slot_depths, bs * (g.block - 1u));
    std::printf("%-34s %7s %14s %14s\n", "variant", "rounds", "sent rank0", "sent rank1");
    struct Row {
        const char *name;
        int variant;
        const uint32_t *active;
    };
    const Row rows[] = {
        {"baseline as shipped (bs-sized)", V_BASELINE, nullptr},
        {"baseline ragged-aware (not built)", V_BASELINE, active.data()},
        {"V1 head replica (bs-sized)", V1_HEAD_REPLICA, nullptr},
        {"V1 ragged-aware (not built)", V1_HEAD_REPLICA, active.data()},
        {"V1b act allgather ragged-aware", V1B_ACT_GATHER, active.data()},
        {"V2 full replica", V2_FULL_REPLICA, nullptr},
    };
    for (const Row &row : rows) {
        const Cost c = model_cost(row.variant, g, bs, g.block - 1u, row.active);
        std::printf("%-34s %7u %14llu %14llu\n", row.name, c.rounds,
                    (unsigned long long)c.sent[0], (unsigned long long)c.sent[1]);
    }
}

static void print_memory(const Geometry &g) {
    std::printf("\n== owner memory and one-time load cost (rank 0) ==\n");
    std::printf("%-20s %16s %16s\n", "variant", "extra resident B", "load gather B");
    for (int v : {int(V1_HEAD_REPLICA), int(V1B_ACT_GATHER), int(V2_FULL_REPLICA)}) {
        const uint64_t b = owner_extra_bytes(v, g, 0);
        std::printf("%-20s %16llu %16llu  (%.1f MiB)\n", variant_name(v),
                    (unsigned long long)b, (unsigned long long)owner_load_bytes(v, g, 0),
                    double(b) / (1024.0 * 1024.0));
    }
    std::printf("  for reference, the E-cache this rank already holds is %llu B\n",
                (unsigned long long)(uint64_t(g.vocab) * 2u * 1728u * 2u));
}

static void print_breakeven(const Geometry &g) {
    std::printf("\n== breakeven round latency L* (microseconds) ==\n");
    std::printf("  candidate wins when (rounds saved)*L + (bytes saved)/W >= (extra FLOPs)/F\n");
    std::printf("  F and W are UNMEASURED here; the rows are assumption grids, not results.\n");
    const double F[] = {1e12, 5e12, 10e12};
    const double W[] = {10e9, 25e9};
    for (uint32_t bs : {1u, 8u}) {
        const Cost base = model_cost(V_BASELINE, g, bs, g.block - 1u);
        std::printf("  bs=%u (baseline %u rounds, %llu B sent/rank)\n", bs, base.rounds,
                    (unsigned long long)base.sent[0]);
        for (int v : {int(V1_HEAD_REPLICA), int(V1B_ACT_GATHER), int(V2_FULL_REPLICA)}) {
            const Cost c = model_cost(v, g, bs, g.block - 1u);
            std::printf("    %-20s", variant_name(v));
            for (double f : F)
                for (double w : W) {
                    const double l = breakeven_latency_us(base, c, g.hidden, f, w);
                    std::printf(" %8.2f", l);
                }
            std::printf("   [F=1/5/10 TF, W=10/25 GB/s]\n");
        }
    }
}

static void print_savings(const Geometry &g) {
    std::printf("\n== per-draft-batch saving in microseconds, at assumed L/F/W ==\n");
    std::printf("  saving = (rounds saved)*L + (bytes saved)/W - (extra FLOPs)/F\n");
    std::printf("  negative means the candidate LOSES at that assumption\n");
    const double F = 5e12, W = 25e9;
    for (uint32_t bs : {1u, 8u}) {
        const Cost base = model_cost(V_BASELINE, g, bs, g.block - 1u);
        for (double L_us : {5.0, 10.0, 50.0}) {
            std::printf("  bs=%u L=%5.1f us (F=5 TF, W=25 GB/s):", bs, L_us);
            for (int v : {int(V1_HEAD_REPLICA), int(V1B_ACT_GATHER), int(V2_FULL_REPLICA)}) {
                const Cost c = model_cost(v, g, bs, g.block - 1u);
                const double d_rounds = double(base.rounds) - double(c.rounds);
                const double d_bytes = double(base.sent[0]) - double(c.sent[0]);
                const double d_flops = critical_flops(c, g.hidden) - critical_flops(base, g.hidden);
                const double us = d_rounds * L_us + 1e6 * d_bytes / W - 1e6 * d_flops / F;
                std::printf("  %s %8.1f", variant_name(v), us);
            }
            std::printf("\n");
        }
    }
}

int main() {
    const Geometry g = production_geometry();
    print_shards(g);
    print_uniform(g);
    print_ragged(g);
    print_memory(g);
    print_breakeven(g);
    print_savings(g);
    return 0;
}
