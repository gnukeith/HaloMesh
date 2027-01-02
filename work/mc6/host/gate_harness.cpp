// MC6 host eligibility control.
//
// Exercises the real hmrt::ops::split_kv_plan against an independent
// re-derivation of the gate and of the per-batch row accounting, over a
// (p0, count, cr, flags) grid. Any disagreement, any accepted shape that
// violates a capacity or arithmetic invariant, and any accepted shape that
// does not strictly beat the prior route is a failure.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "runtime_internal.hpp"

namespace hmrt {
namespace {

using ops::SplitKvPlan;
using ops::SplitKvRequest;

// Independent re-derivation from the documented batch geometry.
struct Oracle {
    bool use = false;
    uint64_t batch_rows = 0, split_rows = 0;
    uint32_t win_span = 0, n_run = 0, dense = 0, overflow = 0, split = 0, slots = 0;
};

Oracle oracle(const SplitKvRequest &q) {
    Oracle o{};
    const uint32_t kWin = 128, kTop = 512, kSolo = 164000, kDim = 512;
    const uint64_t kScratch = 64ull << 20;
    const uint32_t kBatchRows = 4096, kLong = 64;
    if (q.graph || q.multi || q.distributed || q.selected || !q.prefill || !q.scratch_aligned)
        return o;
    if (q.cr != 2 || q.count < 2 || q.count > kBatchRows || q.p0 > 1048576u - q.count) return o;
    const uint32_t w_end = q.p0 + q.count - 1;
    const uint32_t w_start = q.p0 >= kWin - 1 ? q.p0 - (kWin - 1) : 0;
    o.win_span = w_end - w_start + 1;
    o.n_run = (w_end + 1) / 2;
    if (o.win_span > kSolo) return o;
    o.dense = o.n_run < kSolo - o.win_span ? o.n_run : kSolo - o.win_span;
    o.overflow = o.n_run - o.dense;
    o.split = o.win_span + o.dense;
    o.slots = o.win_span + o.n_run;
    if (o.overflow == 0) return o;
    if (uint64_t(o.overflow) * (uint64_t(kDim) * 2u + 4u) > kScratch) return o;
    for (uint32_t off = 0; off < q.count;) {
        const uint32_t pos = q.p0 + off, remaining = q.count - off;
        uint32_t rows = remaining < kLong ? remaining : kLong;
        if (rows > 32 && (rows <= 48 || pos + 32 < (kWin > q.cr * kTop ? kWin : q.cr * kTop)))
            rows = 32;
        const uint32_t window_start = pos + 1 - (pos + 1 < kWin ? pos + 1 : kWin);
        const uint32_t span = pos + rows - window_start;
        const uint32_t picks = (pos + rows) / q.cr < kTop ? (pos + rows) / q.cr : kTop;
        o.batch_rows += uint64_t(rows) * picks + span;
        off += rows;
    }
    o.split_rows = uint64_t(o.win_span) + o.n_run;
    o.use = o.split_rows * 2u <= o.batch_rows;
    return o;
}

struct Counters {
    uint64_t shapes = 0, accepted = 0, rejected = 0, failures = 0;
};

void fail(Counters &c, const char *what, const SplitKvRequest &q) {
    std::printf("FAIL %s p0=%u count=%u cr=%u prefill=%d selected=%d graph=%d multi=%d dist=%d "
                "aligned=%d\n",
                what, q.p0, q.count, q.cr, int(q.prefill), int(q.selected), int(q.graph),
                int(q.multi), int(q.distributed), int(q.scratch_aligned));
    ++c.failures;
}

void check(Counters &c, const SplitKvRequest &q) {
    ++c.shapes;
    const SplitKvPlan plan = ops::split_kv_plan(q);
    const Oracle o = oracle(q);
    if (plan.use != o.use) return fail(c, "gate disagrees with independent derivation", q);
    if (plan.batch_rows != o.batch_rows || plan.split_rows != o.split_rows)
        return fail(c, "row accounting disagrees with independent derivation", q);
    // A rejected plan may clear its layout; an accepted one may not.
    if (plan.use && (plan.layout.win_span != o.win_span || plan.layout.dense != o.dense ||
                     plan.layout.overflow != o.overflow || plan.layout.split != o.split ||
                     plan.layout.slots != o.slots))
        return fail(c, "layout disagrees with independent derivation", q);
    if (!plan.use) {
        ++c.rejected;
        return;
    }
    ++c.accepted;
    const ops::SplitKv &l = plan.layout;
    if (l.overflow == 0) return fail(c, "accepted without genuine overflow", q);
    if (q.graph || q.multi || q.distributed || q.selected || !q.prefill || !q.scratch_aligned)
        return fail(c, "accepted under an excluded flag", q);
    if (q.cr != 2) return fail(c, "accepted outside ratio two", q);
    if (l.win_span + l.dense != l.split || l.split > kSoloKvWidth)
        return fail(c, "low bank bound violated", q);
    if (l.dense + l.overflow != o.n_run || l.slots != l.win_span + o.n_run)
        return fail(c, "slot arithmetic violated", q);
    if (uint64_t(l.overflow) * (uint64_t(kHeadDim) * 2u + 4u) > kTmpBf16Bytes)
        return fail(c, "tail exceeds the scratch budget", q);
    if (l.win_span > uint32_t(kAttnBatchRows + kWindow))
        return fail(c, "window span exceeds window_tmp", q);
    if (l.slots > uint32_t(INT32_MAX)) return fail(c, "slot count exceeds the index bound", q);
    if (plan.split_rows != uint64_t(l.win_span) + o.n_run)
        return fail(c, "split row count is not the materialized set", q);
    if (plan.split_rows * ops::kSplitMinGain > plan.batch_rows)
        return fail(c, "accepted without the required saving", q);
    if (plan.split_rows >= plan.batch_rows) return fail(c, "accepted with no saving at all", q);
}

int run() {
    Counters c{};
    if (kWindow != 128 || kIndexTopK != 512 || kHeadDim != 512 || kSoloKvWidth != 164000 ||
        kAttnBatchRows != 4096 || kAttnLongRowBatch != 64 || kTmpBf16Bytes != (64u << 20)) {
        std::printf("FAIL geometry constants changed\n");
        return 1;
    }

    // The per-batch loop must cover exactly the run.
    for (uint32_t p0 : {0u, 127u, 1000u, 405504u, 409600u}) {
        for (uint32_t count : {2u, 3u, 63u, 64u, 65u, 1000u, 4096u}) {
            uint32_t covered = 0;
            for (uint32_t off = 0; off < count;) {
                const LongKvBatch batch(p0 + off, count - off, 2);
                if (!batch.rows) return (std::printf("FAIL empty batch\n"), 1);
                covered += batch.rows;
                off += batch.rows;
            }
            if (covered != count) {
                std::printf("FAIL batch loop covers %u of %u rows\n", covered, count);
                return 1;
            }
        }
    }

    const uint32_t p0s[] = {0u,      1u,      126u,    127u,    128u,     1000u,   327000u,
                            327744u, 327745u, 330000u, 400000u, 405504u,  409600u, 500000u,
                            1000000u, 1048576u - 4096u, 1048576u - 2u};
    const uint32_t counts[] = {1u,   2u,   3u,   15u,  16u,  17u,  31u,   32u,   33u,  48u,
                               49u,  63u,  64u,  65u,  100u, 256u, 257u,  512u,  796u, 797u,
                               798u, 1024u, 2048u, 4095u, 4096u, 4097u};
    for (uint32_t p0 : p0s)
        for (uint32_t count : counts)
            for (uint32_t cr : {0u, 1u, 2u})
                for (int flags = 0; flags < 7; ++flags) {
                    SplitKvRequest q{};
                    q.p0 = p0;
                    q.count = count;
                    q.cr = cr;
                    q.prefill = flags != 1;
                    q.selected = flags == 2;
                    q.graph = flags == 3;
                    q.multi = flags == 4;
                    q.distributed = flags == 5;
                    q.scratch_aligned = flags != 6;
                    check(c, q);
                }

    // Named protections.
    SplitKvRequest two_row{};
    two_row.p0 = 409600;
    two_row.count = 2;
    two_row.cr = 2;
    two_row.scratch_aligned = true;
    for (int prefill = 0; prefill < 2; ++prefill)
        for (int selected = 0; selected < 2; ++selected) {
            two_row.prefill = bool(prefill);
            two_row.selected = bool(selected);
            if (ops::split_kv_plan(two_row).use) {
                std::printf("FAIL two-row continuation at 409600 accepted\n");
                ++c.failures;
            }
        }
    // Selected reuse must stay on the selected route for every stable shape.
    for (uint32_t p0 : {409600u, 405504u, 100000u})
        for (uint32_t count : {2u, 16u, 64u, 256u}) {
            SplitKvRequest q{};
            q.p0 = p0;
            q.count = count;
            q.cr = 2;
            q.prefill = true;
            q.selected = true;
            q.scratch_aligned = true;
            if (ops::split_kv_plan(q).use) {
                std::printf("FAIL selected reuse displaced p0=%u count=%u\n", p0, count);
                ++c.failures;
            }
        }
    // The gate must not be vacuous.
    if (!ops::split_kv_plan(SplitKvRequest{405504, 4096, 2, true, false, false, false, false, true})
             .use) {
        std::printf("FAIL the target prefill shape is not reachable\n");
        ++c.failures;
    }

    std::printf("break-even table (ratio two, prefill, overflow present)\n");
    std::printf("  p0      count  batch_rows  split_rows  ratio  use\n");
    for (uint32_t p0 : {405504u, 409600u})
        for (uint32_t count : {2u, 64u, 256u, 797u, 1024u, 4096u}) {
            SplitKvRequest q{};
            q.p0 = p0;
            q.count = count;
            q.cr = 2;
            q.prefill = true;
            q.scratch_aligned = true;
            const SplitKvPlan p = ops::split_kv_plan(q);
            std::printf("  %-8u %-6u %-11llu %-11llu %-6.2f %d\n", p0, count,
                        (unsigned long long)p.batch_rows, (unsigned long long)p.split_rows,
                        p.batch_rows ? double(p.batch_rows) / double(p.split_rows) : 0.0,
                        int(p.use));
        }

    std::printf("shapes %llu accepted %llu rejected %llu failures %llu\n",
                (unsigned long long)c.shapes, (unsigned long long)c.accepted,
                (unsigned long long)c.rejected, (unsigned long long)c.failures);
    std::printf("kSplitMinGain %u\n", ops::kSplitMinGain);
    std::printf("%s\n", c.failures ? "GATE CONTROL FAILED" : "GATE CONTROL PASSED");
    return c.failures ? 1 : 0;
}

} // namespace
} // namespace hmrt

int main() { return hmrt::run(); }
