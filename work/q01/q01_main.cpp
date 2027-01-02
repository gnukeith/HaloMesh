// Q01 experiments and controls. One job, CPU only, no device, no network.
// Build: see build.sh. Every number printed is a logical read count, a byte
// count, or a model output. None of them is a hardware measurement.
#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "q01_planner.hpp"
#include "q01_exact.hpp"
#include "q01_sched.hpp"

using namespace q01;

static void hdr(const char *s) { std::printf("\n=== %s ===\n", s); }

// --------------------------------------------------------------- layout
static void exp_layout() {
    hdr("layout: byte model and shipped tile geometry");
    std::printf("routed bundle/rank  %12" PRIu64 " B  (3 x mxfp4[768,5120])\n", kRoutedBundle);
    std::printf("shared bundle/rank  %12" PRIu64 " B  (3 x fp8[768,5120])\n", kSharedBundle);
    std::printf("experts=%u topk=%u layers=%u grouped_min=%u grouped_chunk=%u dedup_chunk=%u\n",
                kExperts, kTopK, kLayers, kGroupedMin, kGroupedChunk, kDedupChunk);
    std::printf("hm::expert_rows  m=1:%u 8:%u 64:%u 65:%u 72:%u 1024:%u 1025:%u 2048:%u 4096:%u\n",
                hm::expert_rows(1, kExperts), hm::expert_rows(8, kExperts), hm::expert_rows(64, kExperts),
                hm::expert_rows(65, kExperts), hm::expert_rows(72, kExperts), hm::expert_rows(1024, kExperts),
                hm::expert_rows(1025, kExperts), hm::expert_rows(2048, kExperts), hm::expert_rows(4096, kExperts));
    std::printf("hm::tile_limit(4096)=%u  hm::tile_capacity(4096)=%u\n",
                hm::tile_limit(4096, kExperts), hm::tile_capacity(4096, kExperts));
    std::printf("hm::schedule_bytes(8)=%zu  (64)=%zu\n", hm::schedule_bytes(8), hm::schedule_bytes(64));
}

// ---------------------------------------------------------------- reads
static uint64_t reads_for(const std::vector<Route> &routes, const std::vector<uint32_t> &rows,
                          Path path, uint32_t tile_rows, uint64_t *shared_out) {
    Dispatch d;
    d.path = path;
    d.m = uint32_t(rows.size());
    d.rows = rows;
    d.tile_rows = tile_rows;
    d.shared_rpr = path == Path::Grouped ? 64 : (path == Path::Dedup ? kDedupChunk : 1);
    count_reads(d, routes);
    if (shared_out) *shared_out = d.shared_reads;
    return d.routed_reads;
}

static const char *mode_name(Mode m) {
    return m == Mode::Uniform ? "uniform" : m == Mode::Zipf ? "zipf"
         : m == Mode::Skew ? "skew" : "disjoint";
}

static void exp_reads() {
    hdr("reads per layer vs rows in one dispatch (v8 rule, uniform routing)");
    std::printf("%6s %6s %9s %9s %10s %12s %10s\n", "rows", "tile", "distinct", "routed",
                "shared", "MiB/rank", "reads/row");
    for (uint32_t m : {1u, 2u, 4u, 8u, 16u, 32u, 64u, 72u, 128u, 256u, 512u, 1024u, 2048u, 4096u}) {
        auto routes = gen_routes(m, Mode::Uniform, 1);
        std::vector<uint32_t> rows(m);
        for (uint32_t i = 0; i < m; ++i) rows[i] = i;
        const Path path = m == 1 ? Path::M1 : (m >= kGroupedMin ? Path::Grouped : Path::Dedup);
        const uint32_t tile = path == Path::Grouped ? hm::expert_rows(m, kExperts)
                                                    : (path == Path::Dedup ? kDedupChunk : 1);
        uint64_t sh = 0;
        const uint64_t rd = reads_for(routes, rows, path, tile, &sh);
        const double mib = double(rd * kRoutedBundle + sh * kSharedBundle) / 1048576.0;
        std::printf("%6u %6u %9u %9" PRIu64 " %10" PRIu64 " %12.1f %10.3f\n", m, tile,
                    bucketize(routes, rows).distinct, rd, sh, mib, double(rd) / m);
    }
    std::printf("\n(72 rows is 8 sessions x 9 rows, the most a step carries with kMaxDraftBlock=8)\n");
    std::printf("\nrouting-mode sensitivity at 8 rows and 72 rows\n");
    std::printf("%6s %-9s %9s %9s %12s\n", "rows", "mode", "distinct", "routed", "MiB/rank");
    for (uint32_t m : {8u, 72u}) {
        for (Mode mode : {Mode::Uniform, Mode::Zipf, Mode::Skew}) {
            auto routes = gen_routes(m, mode, 1);
            std::vector<uint32_t> rows(m);
            for (uint32_t i = 0; i < m; ++i) rows[i] = i;
            const Path path = m >= kGroupedMin ? Path::Grouped : Path::Dedup;
            const uint32_t tile = path == Path::Grouped ? hm::expert_rows(m, kExperts) : kDedupChunk;
            uint64_t sh = 0;
            const uint64_t rd = reads_for(routes, rows, path, tile, &sh);
            std::printf("%6u %-9s %9u %9" PRIu64 " %12.1f\n", m, mode_name(mode),
                        bucketize(routes, rows).distinct, rd,
                        double(rd * kRoutedBundle + sh * kSharedBundle) / 1048576.0);
        }
    }
    std::printf("\nDivergent experts: 8 sessions whose routes are pairwise disjoint.\n");
    {
        auto routes = gen_routes(8, Mode::Disjoint, 1);
        std::vector<uint32_t> rows(8);
        for (uint32_t i = 0; i < 8; ++i) rows[i] = i;
        uint64_t sh = 0;
        const uint64_t rd = reads_for(routes, rows, Path::Dedup, kDedupChunk, &sh);
        std::printf("  disjoint 8 rows: distinct %u routed %" PRIu64 " shared %" PRIu64
                    " = %.1f MiB/rank, %.3f reads/row (no rendezvous can help)\n",
                    bucketize(routes, rows).distinct, rd, sh,
                    double(rd * kRoutedBundle + sh * kSharedBundle) / 1048576.0,
                    double(rd) / 8);
    }
}

// ------------------------------------------------- impossibility control
static uint64_t block_reads(const std::vector<Route> &routes, const std::vector<uint32_t> &blk) {
    const uint32_t m = uint32_t(blk.size());
    if (!m) return 0;
    const Path path = m == 1 ? Path::M1 : (m >= kGroupedMin ? Path::Grouped : Path::Dedup);
    const uint32_t tile = path == Path::Grouped ? hm::expert_rows(m, kExperts)
                                                : (path == Path::Dedup ? kDedupChunk : 1);
    uint64_t sh = 0;
    const uint64_t rd = reads_for(routes, blk, path, tile, &sh);
    return rd + sh;
}

// Routed reads for a row set with a FIXED tile, independent of the row count.
static uint64_t routed_fixed(const std::vector<Route> &routes,
                             const std::vector<uint32_t> &blk, uint32_t T) {
    const Bucket b = bucketize(routes, blk);
    uint64_t r = 0;
    for (uint32_t e = 0; e < kExperts; ++e)
        if (b.count[e]) r += (uint64_t(b.count[e]) + T - 1) / T;
    return r;
}

struct PartitionGen {
    uint32_t n, k = 0, T = 16;
    bool v8_rule = false;
    std::vector<uint32_t> a;
    uint64_t count = 0, worse = 0, better = 0, equal = 0;
    const std::vector<Route> *routes = nullptr;
    uint64_t single = 0;

    void run() { a.assign(n, 0); k = 0; rec(0); }
    void rec(uint32_t i) {
        if (i == n) { evaluate(); return; }
        for (uint32_t v = 0; v <= k + 1 && v < n; ++v) {
            a[i] = v;
            const uint32_t oldk = k;
            if (v > k) k = v;
            rec(i + 1);
            k = oldk;
        }
    }
    uint64_t reads(const std::vector<uint32_t> &blk) const {
        return v8_rule ? block_reads(*routes, blk) : routed_fixed(*routes, blk, T);
    }
    void evaluate() {
        std::vector<std::vector<uint32_t>> blocks(k + 1);
        for (uint32_t i = 0; i < n; ++i) blocks[a[i]].push_back(i);
        uint64_t total = 0;
        for (auto &b : blocks) total += reads(b);
        ++count;
        if (total > single) ++worse;
        else if (total == single) ++equal;
        else ++better;
    }
};

static void exp_impossible() {
    hdr("impossibility control: splitting one dispatch");
    std::printf("Part A. Fixed tile T. ceil(a/T)+ceil(b/T) >= ceil((a+b)/T) and |union| <= sum\n"
                "of sizes, so no partition can remove a read. Exhaustive over every set\n"
                "partition of R rows.\n");
    std::printf("%5s %5s %11s %8s %8s %8s %8s\n", "R", "T", "partitions", "single", "worse",
                "equal", "better");
    uint64_t fixed_better = 0;
    for (uint32_t T : {16u, 32u, 64u}) {
        for (uint32_t R : {4u, 5u, 6u, 7u, 8u, 9u}) {
            auto routes = gen_routes(R, Mode::Uniform, 7);
            std::vector<uint32_t> all(R);
            for (uint32_t i = 0; i < R; ++i) all[i] = i;
            PartitionGen g;
            g.n = R; g.T = T; g.routes = &routes;
            g.single = routed_fixed(routes, all, T);
            g.run();
            fixed_better += g.better;
            std::printf("%5u %5u %11" PRIu64 " %8" PRIu64 " %8" PRIu64 " %8" PRIu64 " %8" PRIu64 "\n",
                        R, T, g.count, g.single, g.worse, g.equal, g.better);
        }
    }
    std::printf("\nPart B. v8's m-dependent rule (grouped tile = hm::expert_rows(m), dedup below\n"
                "65). Here a partition CAN win, because the tile shrinks with m. 20000 random\n"
                "partitions per size.\n");
    std::printf("%6s %-9s %10s %10s %10s %12s\n", "R", "mode", "single", "worse", "equal", "best delta");
    Rng rng(20260101);
    uint64_t v8_better = 0;
    for (uint32_t R : {8u, 16u, 32u, 64u, 72u, 128u, 512u}) {
        for (Mode mode : {Mode::Uniform, Mode::Zipf, Mode::Skew}) {
            auto routes = gen_routes(R, mode, 11);
            std::vector<uint32_t> all(R);
            for (uint32_t i = 0; i < R; ++i) all[i] = i;
            const uint64_t single = block_reads(routes, all);
            uint64_t worse = 0, equal = 0, better = 0, best = 0;
            for (uint32_t t = 0; t < 20000; ++t) {
                const uint32_t k = 2 + rng.below(7);
                std::vector<std::vector<uint32_t>> blocks(k);
                for (uint32_t i = 0; i < R; ++i) blocks[rng.below(k)].push_back(i);
                uint64_t total = 0;
                for (auto &b : blocks) total += block_reads(routes, b);
                if (total > single) ++worse;
                else if (total == single) ++equal;
                else { ++better; best = std::max(best, single - total); }
            }
            v8_better += better;
            std::printf("%6u %-9s %10" PRIu64 " %10" PRIu64 " %10" PRIu64 " %12" PRIu64 "\n", R,
                        mode_name(mode), single, worse, equal, best);
        }
    }
    std::printf("\npartitions that beat the single dispatch: fixed tile %" PRIu64
                ", v8 rule %" PRIu64 "\n", fixed_better, v8_better);
    std::printf("The v8-rule wins are not cross-step rendezvous. They are same-step splits that\n"
                "cross the 65-row dedup/grouped boundary or shrink hm::expert_rows. That is a\n"
                "tile-choice defect, not a scheduling opportunity, and it is measured next.\n");
}

// ------------------------------------------------------- tile choice lever
static void exp_tile() {
    hdr("tile choice: v8 hm::expert_rows(m) against the smallest tile holding the busiest expert");
    std::printf("grouped_project exists for Rows in {16,32,64}. reads(T) = sum_e ceil(c_e/T) is\n"
                "non-increasing in T, so a larger tile never costs more reads. v8 picks 16 for\n"
                "m <= 1024 and 32 for m < 2048 without looking at the routing.\n\n");
    std::printf("%6s %-9s %7s %8s %9s %8s %9s %9s %8s\n", "rows", "mode", "max c_e", "v8 tile",
                "v8 reads", "aw tile", "aw reads", "GiB v8", "ratio");
    for (uint32_t m : {72u, 128u, 256u, 512u, 1024u, 2048u, 4096u}) {
        for (Mode mode : {Mode::Uniform, Mode::Zipf, Mode::Skew}) {
            auto routes = gen_routes(m, mode, 31);
            std::vector<uint32_t> rows(m);
            for (uint32_t i = 0; i < m; ++i) rows[i] = i;
            Dispatch a, b;
            for (auto *d : {&a, &b}) { d->path = Path::Grouped; d->m = m; d->rows = rows; }
            build_grouped(a, routes, 0);
            build_grouped(b, routes, 1);
            const Bucket bk = bucketize(routes, rows);
            uint32_t mx = 0;
            for (uint32_t e = 0; e < kExperts; ++e) mx = std::max(mx, bk.count[e]);
            std::printf("%6u %-9s %7u %8u %9" PRIu64 " %8u %9" PRIu64 " %9.2f %7.3fx\n", m,
                        mode_name(mode), mx, a.tile_rows, a.routed_reads, b.tile_rows,
                        b.routed_reads, double(a.bytes()) / 1073741824.0,
                        double(a.bytes()) / double(b.bytes()));
        }
    }
    std::printf("\nBit-exactness: the grouped per-(row,expert) contribution accumulates over K in\n"
                "ascending order into one accumulator per output element, independent of Rows.\n"
                "The cross-expert reduction reads fixed slots. So the tile shape is free.\n");
}

// ------------------------------------------------ speculative breakeven
static void exp_spec() {
    hdr("rows per layer visit is the only lever: speculative breakeven at 8 sessions");
    std::printf("%7s %6s %8s %11s %16s\n", "drafts", "rows", "routed", "reads/row", "acc to break even");
    double base = 0;
    for (uint32_t D : {0u, 1u, 2u, 3u, 5u, 8u}) {
        const uint32_t m = 8 * (D + 1);
        auto routes = gen_routes(m, Mode::Uniform, 41);
        std::vector<uint32_t> rows(m);
        for (uint32_t i = 0; i < m; ++i) rows[i] = i;
        const bool grp = m >= kGroupedMin;
        uint64_t sh = 0;
        const uint64_t rd = reads_for(routes, rows, grp ? Path::Grouped : Path::Dedup,
                                      grp ? hm::expert_rows(m, kExperts) : kDedupChunk, &sh);
        if (!D) base = double(rd) / 8.0; // same seed, so the breakeven is self-consistent
        const double need = double(rd) / 8.0 / base - 1.0;
        std::printf("%7u %6u %8" PRIu64 " %11.3f %16.2f\n", D, m, rd, double(rd) / m, need);
    }
    std::printf("\nreads/token = routed / (8 * (1 + accepted)). At 8 sessions the grouped path\n"
                "saturates the expert set, so drafting only pays above the printed acceptance.\n"
                "Below it, more drafts cost more expert reads per emitted token.\n");
}

// ------------------------------------------------------- residency control
static StepSpec mixed_step(uint32_t prefill_rows, uint32_t decode_sessions,
                           uint32_t decode_rows_each);

static void exp_residency() {
    hdr("cross-step rendezvous: bytes a staged tile must survive");
    for (uint32_t dec : {1u, 8u}) {
        StepSpec step;
        SlotSpec a;
        a.seq = 1; a.rows = dec; a.start_pos = 409600; a.tag = 1;
        SlotSpec b;
        b.seq = 2; b.rows = dec; b.start_pos = 409600; b.tag = 2;
        step.slots = {a, b};
        auto routes = gen_routes(2 * dec, Mode::Uniform, 3);
        for (uint64_t res : {uint64_t(1) << 20, uint64_t(8) << 20, uint64_t(32) << 20,
                             uint64_t(256) << 20, uint64_t(1) << 30, uint64_t(4) << 30,
                             uint64_t(64) << 30}) {
            PlanResult p = plan(step, routes, Sched::CrossStep, 0, res);
            std::printf("decode cohorts of %u rows, residency %6" PRIu64 " MiB: "
                        "routed %6" PRIu64 " joined %5" PRIu64 " worst gap %9.1f MiB\n",
                        dec, res >> 20, p.routed_reads, p.joined_reads,
                        double(p.bytes_between) / 1048576.0);
        }
        PlanResult base = plan(step, routes, Sched::CrossStep, 0, 1);
        std::printf("  same rows, residency 1 MiB (no join possible): routed %" PRIu64 "\n\n",
                    base.routed_reads);
    }
    std::printf("\\nSame-step rendezvous: the decode cohort joins the prefill cohort's tiles from\\n"
                "the same layer. The gap is one prefill dispatch, not one step.\\n");
    {
        StepSpec step = mixed_step(4096, 8, 1);
        auto routes = gen_routes(4104, Mode::Uniform, 5);
        for (uint64_t res : {uint64_t(64) << 20, uint64_t(256) << 20, uint64_t(1) << 30,
                             uint64_t(4) << 30, uint64_t(8) << 30, uint64_t(64) << 30}) {
            PlanResult p = plan(step, routes, Sched::Rendezvous, 0, res);
            std::printf("  residency %6" PRIu64 " MiB: routed %6" PRIu64 " joined %5" PRIu64
                        " GiB/rank %8.2f\n", res >> 20, p.routed_reads, p.joined_reads,
                        double(p.bytes) / 1073741824.0);
        }
    }
    std::printf("\nA join needs residency above the bytes streamed since staging.\n");
    std::printf("One 8-session decode step streams %.2f GiB/rank, so any residency below that\n"
                "saves zero reads.\n",
                double(40 * (45 * kRoutedBundle + kSharedBundle)) / 1073741824.0);
}

// ------------------------------------------------------------- mixed step
static StepSpec mixed_step(uint32_t prefill_rows, uint32_t decode_sessions,
                           uint32_t decode_rows_each) {
    StepSpec s;
    SlotSpec p;
    p.seq = 100; p.prefill = true; p.total_prompt_tokens = 409600; p.start_pos = 0;
    p.rows = prefill_rows; p.tag = 7;
    s.slots.push_back(p);
    for (uint32_t i = 0; i < decode_sessions; ++i) {
        SlotSpec d;
        d.seq = i; d.start_pos = 409600 + i;
        d.rows = decode_rows_each; d.tag = 100 + i;
        s.slots.push_back(d);
    }
    return s;
}

static void exp_mixed() {
    hdr("mixed step: one 4096-row prefill chunk plus 8 decode sessions");
    const uint32_t P = 4096, S = 8, D = 1;
    StepSpec step = mixed_step(P, S, D);
    auto routes = gen_routes(P + S * D, Mode::Uniform, 5);
    if (!routes_valid(routes)) { std::printf("route generation failed\n"); return; }
    std::printf("rows=%u  prefill=%u  decode=%u\n", P + S * D, P, S * D);
    std::printf("%-26s %10s %10s %12s %10s %10s\n", "schedule", "routed", "shared",
                "GiB/rank", "vs v8", "joined");
    PlanResult v8 = plan(step, routes, Sched::V8Ordered);
    const struct { const char *name; Sched s; uint32_t staging; uint32_t tile; } cases[] = {
        {"v8-ordered", Sched::V8Ordered, 0, 0},
        {"v8-ordered tile-aware", Sched::V8Ordered, 0, 1},
        {"staggered", Sched::Staggered, 0, 0},
        {"rendezvous", Sched::Rendezvous, 0, 0},
        {"co-resident", Sched::CoResident, 0, 0},
        {"v8-ordered+esrs256", Sched::V8Ordered, 256, 0},
        {"co-resident+esrs256", Sched::CoResidentEsrs, 256, 0},
        {"full-batch oracle", Sched::FullBatchOracle, 0, 0},
        {"full-batch+esrs256", Sched::FullBatchOracle, 256, 0},
    };
    for (auto &c : cases) {
        PlanResult p = plan(step, routes, c.s, c.staging, UINT64_MAX, c.tile);
        std::printf("%-26s %10" PRIu64 " %10" PRIu64 " %12.2f %9.3fx %10" PRIu64 "\n",
                    c.name, p.routed_reads, p.shared_reads,
                    double(p.bytes) / 1073741824.0, double(p.bytes) / double(v8.bytes),
                    p.joined_reads);
    }
    std::printf("\nRelease point of the decode rows. Byte-time is the weight bytes streamed\n"
                "before the row leaves the MoE stage; under a bandwidth-bound model it is the\n"
                "wait. The v8-ordered decode tile is the last dispatch of the step.\n");
    std::printf("%-26s %14s %14s %12s\n", "schedule", "dispatch", "of", "byte-time GiB");
    for (auto &c : cases) {
        PlanResult p = plan(step, routes, c.s, c.staging, UINT64_MAX, c.tile);
        uint32_t last = 0;
        for (uint32_t r = P; r < P + S * D; ++r) last = std::max(last, p.release[r]);
        uint64_t bt = 0;
        for (uint32_t i = 0; i <= last && i < p.dispatches.size(); ++i) bt += p.dispatches[i].bytes();
        std::printf("%-26s %14u %14zu %12.2f\n", c.name, last, p.dispatches.size(),
                    double(bt) / 1073741824.0);
    }
    std::printf("\nA row cannot leave a dispatch before that dispatch finishes, so per-row\n"
                "release only separates cohorts that sit in different dispatches.\n");
}

// -------------------------------------------------------------- exactness
static void exp_exact() {
    hdr("exactness: bit-identical MoE output and discriminating mutants");
    struct Case { const char *name; uint32_t P, S, D; };
    const Case cases[] = {{"decode only 8x1", 0, 8, 1}, {"decode only 8x9", 0, 8, 9},
                          {"mixed 512+8", 512, 8, 1}, {"mixed 4096+8", 4096, 8, 1}};
    for (const auto &c : cases) {
        StepSpec step;
        uint32_t total = 0;
        if (c.P) {
            SlotSpec p;
            p.seq = 100; p.prefill = true; p.total_prompt_tokens = 409600; p.rows = c.P;
            p.tag = 7;
            step.slots.push_back(p);
            total += c.P;
        }
        for (uint32_t i = 0; i < c.S; ++i) {
            SlotSpec d;
            d.seq = i; d.rows = c.D; d.start_pos = 409600 + i; d.tag = 100 + i;
            step.slots.push_back(d);
            total += c.D;
        }
        auto routes = gen_routes(total, Mode::Uniform, 9);
        PlanResult a = plan(step, routes, Sched::V8Ordered, 0, 0, 0);
        PlanResult b = plan(step, routes, Sched::CoResident, 0, 0, 0);
        PlanResult e = plan(step, routes, Sched::Staggered, 0, 0, 0);
        PlanResult t = plan(step, routes, Sched::V8Ordered, 0, 0, 1);
        Produced pa(total), pb(total), pe(total), pt(total);
        produced_from_plan(a.dispatches, pa, routes, PanelMode::Honest);
        produced_from_plan(b.dispatches, pb, routes, PanelMode::Honest);
        produced_from_plan(e.dispatches, pe, routes, PanelMode::Honest);
        produced_from_plan(t.dispatches, pt, routes, PanelMode::Honest);
        std::vector<float> ya, yb, ye, yt;
        forward(pa, routes, total, ReduceMode::Canonical, TreeMode::Native, ya);
        forward(pb, routes, total, ReduceMode::Canonical, TreeMode::Native, yb);
        forward(pe, routes, total, ReduceMode::Canonical, TreeMode::Native, ye);
        forward(pt, routes, total, ReduceMode::Canonical, TreeMode::Native, yt);
        std::printf("%-18s rows=%-5u v8 vs co-resident=%s  vs staggered=%s  vs tile-aware=%s\n",
                    c.name, total, bit_equal(ya, yb) ? "same" : "DIFF",
                    bit_equal(ya, ye) ? "same" : "DIFF", bit_equal(ya, yt) ? "same" : "DIFF");
        std::vector<float> ym;
        Produced pm(total);
        produced_from_plan(a.dispatches, pm, routes, PanelMode::Alias);
        forward(pm, routes, total, ReduceMode::Canonical, TreeMode::Native, ym);
        std::printf("    mutant aliased expert          detected=%s\n", !bit_equal(ya, ym) ? "yes" : "NO");
        produced_from_plan(a.dispatches, pm, routes, PanelMode::Drop);
        forward(pm, routes, total, ReduceMode::Canonical, TreeMode::Native, ym);
        std::printf("    mutant dropped hottest slot    detected=%s\n", !bit_equal(ya, ym) ? "yes" : "NO");
        produced_from_plan(a.dispatches, pm, routes, PanelMode::DropSmall);
        forward(pm, routes, total, ReduceMode::Canonical, TreeMode::Native, ym);
        std::printf("    mutant dropped slot 0          detected=%s\n", !bit_equal(ya, ym) ? "yes" : "NO");
        forward(pa, routes, total, ReduceMode::SlotOrder, TreeMode::Native, ym);
        std::printf("    mutant slot-order reduction    detected=%s\n", !bit_equal(ya, ym) ? "yes" : "NO");
        forward(pa, routes, total, ReduceMode::SharedFirst, TreeMode::Native, ym);
        std::printf("    mutant shared-first reduction  detected=%s\n", !bit_equal(ya, ym) ? "yes" : "NO");
        forward(pa, routes, total, ReduceMode::Canonical, TreeMode::Reassoc, ym);
        std::printf("    mutant reassociated FP32 tree  detected=%s  (the BF16 round of each\n"
                    "        routed partial absorbs a relative change below 2^-9, so this control\n"
                    "        does not discriminate; it bounds what the emulator can see)\n",
                    !bit_equal(ya, ym) ? "yes" : "NO");
        forward(pa, routes, total, ReduceMode::Canonical, TreeMode::RawPartial, ym);
        std::printf("    mutant partial not BF16-rounded detected=%s\n", !bit_equal(ya, ym) ? "yes" : "NO");
    }
}

// -------------------------------------------------------------- isolation
static void exp_isolation() {
    hdr("session and cache isolation, including cancellation");
    StepSpec step;
    for (uint32_t i = 0; i < 8; ++i) {
        SlotSpec d;
        d.seq = i; d.rows = 2; d.start_pos = 409600 + i; d.tag = 100 + i;
        step.slots.push_back(d);
    }
    SlotSpec cancelled;
    cancelled.seq = 999; cancelled.rows = 0; cancelled.tag = 999;
    step.slots.push_back(cancelled);
    const uint32_t total = 16;
    auto routes = gen_routes(total, Mode::Uniform, 13);
    PlanResult p = plan(step, routes, Sched::V8Ordered);
    auto bad = structural_violations(p.dispatches, routes, total);
    std::printf("rows=%u  cancelled slot contributes %u rows\n", total, cancelled.rows);
    std::printf("structural violations: %zu\n", bad.size());
    for (auto &b : bad) std::printf("  %s\n", b.c_str());
    std::vector<int> seen(total, -1);
    uint32_t dup = 0, foreign = 0;
    for (const auto &d : p.dispatches)
        for (uint32_t r : d.rows) {
            if (r >= total) { ++foreign; continue; }
            if (seen[r] == int(d.layer)) ++dup;
            seen[r] = int(d.layer);
        }
    std::printf("rows in two dispatches of one layer: %u   rows outside the plan: %u\n", dup, foreign);
    StepSpec leak = step;
    leak.slots.back().rows = 2;
    auto routes2 = gen_routes(total + 2, Mode::Uniform, 13);
    PlanResult q = plan(leak, routes2, Sched::V8Ordered);
    uint32_t leaked = 0;
    for (const auto &d : q.dispatches)
        for (uint32_t r : d.rows)
            if (r >= total) ++leaked;
    std::printf("mutant: cancelled session keeps 2 rows -> %u leaked row slots, "
                "structural violations over the live set = %zu\n", leaked,
                structural_violations(q.dispatches, routes2, total).size());
    std::printf("step_plan_build pushes SlotMeta for a kind==3 slot and continues before any\n"
                "RowPlan, so a cancelled session contributes no row and no KV work.\n");
}

// --------------------------------------------------------------- cold sim
struct ColdCfg {
    double bw = 99.4e9;
    double prefill_floor = 2.85;
    uint32_t prefill_rows = 409600;
    uint32_t chunk = 4096;
    uint32_t sessions = 8;
    uint32_t decode_rows = 1;
    double acc = 0.0;
};

struct ColdOut {
    double wall = 0;
    std::vector<std::vector<double>> emit;
    double cold_first = 0;
};

static ColdOut sim_cold(const ColdCfg &c, int mode) {
    const uint32_t chunks = c.prefill_rows / c.chunk;
    auto routes_p = gen_routes(c.chunk, Mode::Uniform, 21);
    auto routes_d = gen_routes(c.sessions * c.decode_rows, Mode::Uniform, 22);
    std::vector<uint32_t> rp(c.chunk), rd(c.sessions * c.decode_rows);
    for (uint32_t i = 0; i < c.chunk; ++i) rp[i] = i;
    for (uint32_t i = 0; i < rd.size(); ++i) rd[i] = i;
    const uint32_t tile_p = hm::expert_rows(c.chunk, kExperts);
    uint64_t shp = 0, shd = 0;
    const uint64_t rdp = reads_for(routes_p, rp, Path::Grouped, tile_p, &shp);
    const bool dgroup = rd.size() >= kGroupedMin;
    const uint64_t rdd = reads_for(routes_d, rd, dgroup ? Path::Grouped : Path::Dedup,
                                   dgroup ? hm::expert_rows(uint32_t(rd.size()), kExperts) : kDedupChunk,
                                   &shd);
    const double bytes_p = double(rdp * kRoutedBundle + shp * kSharedBundle) * kLayers;
    const double bytes_d = double(rdd * kRoutedBundle + shd * kSharedBundle) * kLayers;
    std::vector<Route> merged(c.chunk + rd.size());
    for (uint32_t i = 0; i < c.chunk; ++i) merged[i] = routes_p[i];
    for (uint32_t i = 0; i < rd.size(); ++i) merged[c.chunk + i] = routes_d[i];
    std::vector<uint32_t> rm(c.chunk + rd.size());
    for (uint32_t i = 0; i < rm.size(); ++i) rm[i] = i;
    const uint32_t tile_m = hm::expert_rows(uint32_t(rm.size()), kExperts);
    uint64_t shm = 0;
    const uint64_t rdm = reads_for(merged, rm, Path::Grouped, tile_m, &shm);
    const double bytes_m = double(rdm * kRoutedBundle + shm * kSharedBundle) * kLayers;

    ColdOut o;
    o.emit.assign(c.sessions, {});
    double t = 0;
    for (uint32_t k = 0; k < chunks; ++k) {
        double step_s;
        if (mode == 0) step_s = c.prefill_floor + bytes_d / c.bw;
        else if (mode == 1) step_s = std::max(c.prefill_floor, (bytes_p + bytes_d) / c.bw);
        else step_s = std::max(c.prefill_floor, bytes_m / c.bw);
        t += step_s;
        for (uint32_t s = 0; s < c.sessions; ++s)
            for (uint32_t e = 0; e < 1 + uint32_t(c.acc); ++e) o.emit[s].push_back(t);
    }
    o.wall = t;
    o.cold_first = t;
    return o;
}

static void report_cold(const char *name, const ColdOut &o, const ColdCfg &c) {
    std::vector<double> itl;
    double slowest = 1e30, agg = 0;
    for (uint32_t s = 0; s < c.sessions; ++s) {
        const double rate = double(o.emit[s].size()) / o.wall;
        agg += rate;
        slowest = std::min(slowest, rate);
        for (size_t i = 1; i < o.emit[s].size(); ++i)
            itl.push_back(o.emit[s][i] - o.emit[s][i - 1]);
    }
    std::sort(itl.begin(), itl.end());
    const double p50 = itl.empty() ? 0 : itl[itl.size() / 2];
    const double p99 = itl.empty() ? 0 : itl[size_t(double(itl.size()) * 0.99)];
    // Worst rolling 10 s window, counting only windows that are actually full.
    double worst = 1e30;
    for (uint32_t s = 0; s < c.sessions; ++s) {
        const auto &e = o.emit[s];
        double best = 1e30;
        for (size_t j = 0; j < e.size(); ++j) {
            if (e.back() - e[j] < 10.0) break;
            size_t i = j;
            while (i + 1 < e.size() && e[i + 1] - e[j] <= 10.0) ++i;
            best = std::min(best, double(i - j + 1));
        }
        if (best < 1e30) worst = std::min(worst, best);
    }
    if (worst > 1e29) worst = 0;
    std::printf("%-26s wall %7.1f s  slowest %6.3f tok/s  aggregate %7.3f tok/s  "
                "ITL p50 %6.3f p99 %6.3f s  worst 10s window %5.0f tok\n",
                name, o.wall, slowest, agg, p50, p99, worst);
}

static void exp_cold() {
    hdr("cold arrival: 8 sessions at 409,600 tokens plus one 409,600-token prefill");
    std::printf("Cost model: time = max(prefill compute floor, bytes/BW). BW calibrated so an\n"
                "8-session decode step reproduces the archived 8.64 tok/s slowest stream.\n"
                "These are model outputs, not measurements.\n\n");
    ColdCfg c;
    std::printf("prefill chunk %u rows, %u chunks, floor %.2f s/chunk, BW %.1f GB/s\n",
                c.chunk, c.prefill_rows / c.chunk, c.prefill_floor, c.bw / 1e9);
    auto r0 = sim_cold(c, 0);
    auto r1 = sim_cold(c, 1);
    auto r2 = sim_cold(c, 2);
    report_cold("v8 ordered (serialised)", r0, c);
    report_cold("two lanes (overlapped)", r1, c);
    report_cold("co-resident (merged)", r2, c);
    std::printf("slowest-stream ratio overlapped/ordered: %.3fx\n",
                (double(r1.emit[0].size()) / r1.wall) / (double(r0.emit[0].size()) / r0.wall));
    std::printf("cold request first event: v8 %.1f s, two lanes %.1f s, co-resident %.1f s "
                "(the prefill floor dominates)\n", r0.cold_first, r1.cold_first, r2.cold_first);
    std::printf("All tokens of one step become visible together in this model, so ITL p50 is 0\\n"
                "by construction under drafting; p99 is the meaningful tail.\\n");
    std::printf("\\nSensitivity of the slowest stream to the prefill floor and to BW.\\n");
    std::printf("%10s %10s %14s %14s %10s\\n", "floor s", "BW GB/s", "v8 tok/s", "2-lane tok/s", "ratio");
    for (double floor_s : {1.73, 2.85, 4.00}) {
        for (double bw : {66.0e9, 99.4e9, 150.0e9, 200.0e9}) {
            ColdCfg s = c;
            s.prefill_floor = floor_s;
            s.bw = bw;
            auto a0 = sim_cold(s, 0);
            auto a1 = sim_cold(s, 1);
            const double v0 = double(a0.emit[0].size()) / a0.wall;
            const double v1 = double(a1.emit[0].size()) / a1.wall;
            std::printf("%10.2f %10.1f %14.3f %14.3f %9.3fx\\n", floor_s, bw / 1e9, v0, v1, v1 / v0);
        }
    }
    std::printf("\\nThe floor is the archived 409,647-token cold first event (283.822 s over 100\\n"
                "chunks). Its concurrency is not stated in my inputs; if it was solo, the\\n"
                "concurrent floor is higher and every rate here is lower.\\n");
    std::printf("\nWith speculative decoding at %u rows per session and 3 accepted:\n",
                kMaxDraftBlock + 1);
    ColdCfg d = c;
    d.decode_rows = kMaxDraftBlock + 1;
    d.acc = 3.0;
    auto s0 = sim_cold(d, 0);
    auto s1 = sim_cold(d, 1);
    auto s2 = sim_cold(d, 2);
    report_cold("v8 ordered (serialised)", s0, d);
    report_cold("two lanes (overlapped)", s1, d);
    report_cold("co-resident (merged)", s2, d);
    std::printf("\nAdmission: kMaxRows=8192 and HM_STEP_MAX_SLOTS=256 bound a step. A 4096-row\n"
                "prefill chunk plus %u decode rows fits, so a queued request is not starved by\n"
                "the row budget; it is starved by the prefill floor.\n", 8u * (kMaxDraftBlock + 1));
}

int main(int argc, char **argv) {
    const std::string what = argc > 1 ? argv[1] : "all";
    auto on = [&](const char *s) { return what == "all" || what == s; };
    if (on("layout")) exp_layout();
    if (on("reads")) exp_reads();
    if (on("impossible")) exp_impossible();
    if (on("tile")) exp_tile();
    if (on("spec")) exp_spec();
    if (on("residency")) exp_residency();
    if (on("mixed")) exp_mixed();
    if (on("exact")) exp_exact();
    if (on("isolation")) exp_isolation();
    if (on("cold")) exp_cold();
    return 0;
}
