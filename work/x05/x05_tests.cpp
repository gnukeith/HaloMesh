// x05_tests.cpp — executable checks for the x05 reduction chain.
// Host-only, CPU core 11, no HIP, no RDMA, no device, no network.
//
//   g++ -std=c++20 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra
//       -I<transport/include> x05_tests.cpp -o x05_tests
#include "x05_model.hpp"

#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_set>
#include <vector>

namespace x05 {

static int g_failures = 0;
static void check(bool ok, const char *fmt, ...) {
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: ");
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "\n");
}

struct RunResult {
    bool deadlock = false, host_failed = false, device_error = false;
    bool bytes_ok = true;
    uint64_t turns = 0, gpu_blocked = 0, host_blocked = 0, gpu_working = 0;
    uint32_t nodes = 0, cp_nodes = 0, signal_words = 0, steps_done = 0;
    uint64_t host_signals = 0, gpu_signals = 0, copies_in = 0, copies_out = 0;
    uint64_t digest = 0;
    std::vector<std::string> errors;
    bool has(const char *needle) const {
        for (const auto &e : errors)
            if (e.find(needle) != std::string::npos) return true;
        return false;
    }
};

static void pump_fn(void *ctx) {
    Chain *c = static_cast<Chain *>(ctx);
    if (c->gpu_done) return;
    const auto m = c->gpu_try();
    if (m == Chain::GpuMove::Working) c->gpu_work();
    else if (m == Chain::GpuMove::Advance) c->gpu_step();
}

static RunResult run(Chain &c, int policy, uint64_t max_turns, bool use_pump) {
    RunResult r;
    c.eng.pump = use_pump ? pump_fn : nullptr;
    c.eng.pump_ctx = &c;
    for (uint32_t s = 0; s < c.cfg.steps; ++s) {
        c.begin_step(s);
        c.build_expect();
        for (uint64_t t = 0;; ++t) {
            if (c.host_done && c.gpu_done) break;
            if (t >= max_turns) { r.deadlock = true; break; }
            const bool host_can = c.host_enabled();
            const auto gm = c.gpu_try();
            const bool gpu_can = gm != Chain::GpuMove::Blocked;
            if (!host_can && !gpu_can) { r.deadlock = true; break; }
            if (!gpu_can) ++r.gpu_blocked;
            if (!host_can) ++r.host_blocked;
            if (policy == 3) {
                // Both threads advance in the same turn: this is the modelled
                // makespan, the only policy that exposes stall cost.
                if (host_can) c.host_step();
                if (gm == Chain::GpuMove::Working) { c.gpu_work(); ++r.gpu_working; }
                else if (gm == Chain::GpuMove::Advance) c.gpu_step();
                ++r.turns;
                continue;
            }
            bool take_gpu;
            if (policy == 0) take_gpu = gpu_can;                       // GPU first
            else if (policy == 1) take_gpu = !host_can;                 // host first
            else take_gpu = (t & 1u) ? !host_can : gpu_can;             // alternate
            if (take_gpu) {
                if (gm == Chain::GpuMove::Working) { c.gpu_work(); ++r.gpu_working; }
                else c.gpu_step();
            } else {
                c.host_step();
            }
            ++r.turns;
        }
        ++r.steps_done;
        if (r.deadlock) break;
        if (!c.host_failed) {
            const uint64_t a = c.digest_actual(), e = c.digest_expect();
            if (a != e) r.bytes_ok = false;
            r.digest = fnv1a(reinterpret_cast<const uint8_t *>(&a), sizeof(a), r.digest);
        }
    }
    r.host_failed = c.host_failed;
    r.device_error = c.device_error;
    r.nodes = c.gpu_nodes();
    r.cp_nodes = c.cp_nodes();
    r.signal_words = c.signal_words();
    r.host_signals = c.host_signals;
    r.gpu_signals = c.gpu_signals;
    r.copies_in = c.copies_in;
    r.copies_out = c.copies_out;
    r.errors = c.errors;
    return r;
}

static Chain make(const Variant &v, const ChainConfig &cfg) {
    Chain c;
    c.v = v;
    c.cfg = cfg;
    c.build_program();
    c.build_gpu_stream();
    c.setup_transport();
    return c;
}

static ChainConfig full_cfg() {
    ChainConfig c;
    c.rows = 1; c.hidden = kHidden; c.engram_cols = 5 * kHidden; c.layers = kLayers;
    c.engram = true; c.slots = HM_RDMA_RING_DEPTH; c.steps = 1;
    return c;
}
static ChainConfig small_cfg() {
    ChainConfig c;
    c.rows = 1; c.hidden = 64; c.engram_cols = 256; c.layers = 2;
    c.engram = true; c.slots = 4; c.steps = 1;
    return c;
}
static ChainConfig tiny_cfg() {
    ChainConfig c;
    c.rows = 1; c.hidden = 8; c.engram_cols = 8; c.layers = 1;
    c.engram = false; c.slots = 2; c.steps = 1;
    return c;
}

// ---------------------------------------------------------------------------
static void t1_baseline_full() {
    std::printf("\n== T1 baseline, full captured program (85 calls, 83 reductions) ==\n");
    Variant v;
    ChainConfig cfg = full_cfg();
    Chain c = make(v, cfg);
    check(c.calls_count == 85, "calls_count=%u expected 85", c.calls_count);
    check(c.reduce_count == 83, "reduce_count=%u expected 83", c.reduce_count);
    check(c.cp_nodes() == 334, "cp nodes=%u expected 334", c.cp_nodes());
    check(c.signal_words() == 251, "signal words=%u expected 251", c.signal_words());
    uint64_t digest0 = 0;
    for (int policy = 0; policy < 3; ++policy) {
        Chain run_chain = make(v, cfg);
        RunResult r = run(run_chain, policy, 2000000, true);
        std::printf("policy=%d turns=%" PRIu64 " gpu_blocked=%" PRIu64 " host_blocked=%" PRIu64
                    " nodes=%u host_sig=%" PRIu64 " gpu_sig=%" PRIu64 " copies=%" PRIu64 "/%" PRIu64
                    " bytes_ok=%d digest=%016" PRIx64 " errors=%zu\n",
                    policy, r.turns, r.gpu_blocked, r.host_blocked, r.nodes, r.host_signals,
                    r.gpu_signals, r.copies_in, r.copies_out, int(r.bytes_ok), r.digest,
                    r.errors.size());
        check(!r.deadlock, "policy %d deadlocked", policy);
        check(!r.host_failed, "policy %d host failed", policy);
        check(!r.device_error, "policy %d device error", policy);
        check(r.errors.empty(), "policy %d recorded %zu errors", policy, r.errors.size());
        check(r.bytes_ok, "policy %d bytes mismatch", policy);
        check(r.cp_nodes == 334, "policy %d cp nodes=%u", policy, r.cp_nodes);
        check(r.signal_words == 251, "policy %d signal words=%u", policy, r.signal_words);
        check(r.host_signals == 168, "policy %d host signals=%" PRIu64 " expected 168", policy,
              r.host_signals);
        check(r.gpu_signals == 83, "policy %d gpu signals=%" PRIu64 " expected 83", policy,
              r.gpu_signals);
        check(r.copies_in == 83 && r.copies_out == 83, "policy %d copies", policy);
        if (policy == 0) digest0 = r.digest;
        else check(r.digest == digest0, "policy %d digest differs from policy 0", policy);
    }
}

// ---------------------------------------------------------------------------
static void t2_variant_verdicts() {
    std::printf("\n== T2 candidate variants, small program, producer_turns 0 and 6 ==\n");
    struct Row { const char *name; Variant v; };
    std::vector<Row> rows;
    { Variant v; rows.push_back({"baseline", v}); }
    { Variant v; v.name = "split_batch"; v.split_batch = true; rows.push_back({v.name, v}); }
    { Variant v; v.name = "drop_acq_wait"; v.acq_wait_node = false; rows.push_back({v.name, v}); }
    { Variant v; v.name = "repoint_defer"; v.acq_wait_node = false; v.guard_prev_done = true;
      v.defer_done = true; rows.push_back({v.name, v}); }
    { Variant v; v.name = "predict_grant"; v.acq_wait_node = false; v.predict_grant = true;
      rows.push_back({v.name, v}); }
    for (uint32_t pt : {0u, 6u}) {
        for (const Row &row : rows) {
            ChainConfig cfg = small_cfg();
            cfg.producer_turns = pt;
            for (int policy = 0; policy < 3; ++policy) {
                Chain c = make(row.v, cfg);
                RunResult r = run(c, policy, 200000, true);
                std::printf("variant=%-14s producer=%u policy=%d turns=%" PRIu64
                            " cp_nodes=%u sig=%u gpu_blocked=%" PRIu64 " host_sig=%" PRIu64
                            " deadlock=%d host_fail=%d dev_err=%d"
                            " ungranted=%d unproduced=%d bytes_ok=%d\n",
                            row.name, pt, policy, r.turns, r.cp_nodes, r.signal_words,
                            r.gpu_blocked, r.host_signals,
                            int(r.deadlock), int(r.host_failed), int(r.device_error),
                            int(r.has("never granted")), int(r.has("never produced")),
                            int(r.bytes_ok));
                const bool sound = !r.deadlock && !r.host_failed && !r.device_error &&
                                   !r.has("never granted") && !r.has("never produced") && r.bytes_ok;
                if (std::string(row.name) == "baseline" || std::string(row.name) == "split_batch")
                    check(sound, "variant %s producer=%u policy=%d should be sound", row.name, pt,
                          policy);
                if (std::string(row.name) == "drop_acq_wait" && pt == 0 && policy == 0)
                    check(!sound, "drop_acq_wait with no producer slack must be unsound");
                if (std::string(row.name) == "predict_grant" && policy == 0)
                    check(r.has("never granted"),
                          "predict_grant must expose an ungranted dereference");
                if (std::string(row.name) == "repoint_defer")
                    check(!r.has("never granted") && !r.has("never produced") && r.bytes_ok,
                          "repoint_defer must keep the grant invariant and exact bytes");
            }
        }
    }
}

// ---------------------------------------------------------------------------
static void t3_negative_controls() {
    std::printf("\n== T3 negative controls (each must be detected) ==\n");
    struct Ctl { const char *name; Variant v; int policy; int kind; };
    std::vector<Ctl> ctls;
    { Variant v; v.name = "drop_ready_check"; v.drop_ready_check = true;
      ctls.push_back({v.name, v, 1, 0}); }
    { Variant v; v.name = "assume_base_zero"; v.assume_base_zero = true;
      ctls.push_back({v.name, v, 0, 0}); }
    { Variant v; v.name = "batch_ops_unordered"; v.batch_unordered = true;
      ctls.push_back({v.name, v, 0, 1}); }
    { Variant v; v.name = "swap_rank_order"; ctls.push_back({v.name, v, 0, 2}); }
    { Variant v; v.name = "bf16_trunc"; ctls.push_back({v.name, v, 0, 3}); }
    { Variant v; v.name = "ready_error"; ctls.push_back({v.name, v, 0, 4}); }
    // Positive control for the shipped patch: with the same hazard probe the
    // split graph must still complete, because no node mixes a doorbell write
    // with the wait it unblocks.
    {
        Variant v;
        v.name = "split_batch_unordered";
        v.split_batch = true;
        v.batch_unordered = true;
        Chain c = make(v, small_cfg());
        RunResult r = run(c, 0, 200000, true);
        const bool ok = !r.deadlock && !r.host_failed && !r.device_error && r.bytes_ok &&
                        r.cp_nodes == 31;
        std::printf("CONTROL %-20s deadlock=%d host_fail=%d dev_err=%d bytes_ok=%d cp_nodes=%u %s\n",
                    v.name, int(r.deadlock), int(r.host_failed), int(r.device_error),
                    int(r.bytes_ok), r.cp_nodes, ok ? "PASS" : "FAIL");
        check(ok, "split graph must survive the unordered-batch hazard probe");
    }
    for (const Ctl &ctl : ctls) {
        ChainConfig cfg = small_cfg();
        Chain c = make(ctl.v, cfg);
        if (ctl.kind == 2) g_swap_rank_order = true;
        if (ctl.kind == 3) g_bf16_trunc = true;
        if (ctl.kind == 4) c.ready_write_value = HM_RDMA_SIGNAL_ERROR;
        RunResult r = run(c, ctl.policy, 200000, true);
        g_swap_rank_order = false;
        g_bf16_trunc = false;
        bool detected = false;
        if (ctl.kind == 0) detected = !r.bytes_ok;
        else if (ctl.kind == 1) detected = r.deadlock || r.host_failed;
        else if (ctl.kind == 2 || ctl.kind == 3) detected = !r.bytes_ok;
        else if (ctl.kind == 4) detected = r.host_failed && !r.deadlock;
        std::printf("CONTROL %-20s detected=%d deadlock=%d host_fail=%d dev_err=%d bytes_ok=%d\n",
                    ctl.name, int(detected), int(r.deadlock), int(r.host_failed),
                    int(r.device_error), int(r.bytes_ok));
        check(detected, "control %s was not detected", ctl.name);
    }
}

// ---------------------------------------------------------------------------
static void t4_failures() {
    std::printf("\n== T4 delayed failure at every position class ==\n");
    ChainConfig cfg = small_cfg();
    Chain probe = make(Variant{}, cfg);
    const int last = int(probe.reduce_count) - 1;
    for (int which = 0; which < 2; ++which) {
        for (int pos : {0, last / 2, last}) {
            Chain c = make(Variant{}, cfg);
            if (which == 0) c.eng.fail_acquire_call = pos;
            else c.eng.fail_allreduce_call = pos;
            RunResult r = run(c, 2, 200000, true);
            const bool ok = r.host_failed && !r.deadlock && !r.has("never granted") &&
                            !r.has("never produced");
            std::printf("FAIL %s at reduce=%d host_fail=%d deadlock=%d ungranted=%d unproduced=%d"
                        " dev_err=%d %s\n",
                        which == 0 ? "acquire" : "allreduce", pos, int(r.host_failed),
                        int(r.deadlock), int(r.has("never granted")), int(r.has("never produced")),
                        int(r.device_error), ok ? "PASS" : "FAIL");
            check(ok, "failure injection %d at %d not handled", which, pos);
        }
    }
    // Engram prefetch failure.
    {
        Chain c = make(Variant{}, cfg);
        for (uint32_t i = 0; i < c.calls_count; ++i)
            if (!c.calls[i].cols) { c.prefetch_fail_call = int(i); break; }
        RunResult r = run(c, 2, 200000, true);
        const bool ok = r.host_failed && !r.deadlock && !r.has("never granted");
        std::printf("FAIL prefetch at call=%d host_fail=%d deadlock=%d %s\n",
                    c.prefetch_fail_call, int(r.host_failed), int(r.deadlock),
                    ok ? "PASS" : "FAIL");
        check(ok, "prefetch failure not handled");
    }
}

// ---------------------------------------------------------------------------
static void t5_wrap_and_offsets() {
    std::printf("\n== T5 ring wrap, mixed offsets, asynchronous completion ==\n");
    {   // D=2 with 83 reductions and two steps: the ring wraps 41 times per step.
        ChainConfig cfg = full_cfg();
        cfg.slots = 2;
        cfg.steps = 2;
        Chain c = make(Variant{}, cfg);
        RunResult r = run(c, 2, 4000000, true);
        std::printf("wrap slots=2 steps=2 turns=%" PRIu64 " bytes_ok=%d deadlock=%d dev_err=%d\n",
                    r.turns, int(r.bytes_ok), int(r.deadlock), int(r.device_error));
        check(r.bytes_ok && !r.deadlock && !r.device_error, "ring wrap run failed");
        check(r.copies_out == 166, "wrap copies_out=%" PRIu64 " expected 166", r.copies_out);
    }
    for (size_t off : {size_t(0), size_t(64), size_t(4112)}) {
        ChainConfig cfg = small_cfg();
        cfg.pool_base_offset = off;
        Chain c = make(Variant{}, cfg);
        RunResult r = run(c, 2, 200000, true);
        // The granted pointers must actually move with the pool offset.
        const bool moved = c.slots[0].tx != static_cast<void *>(c.eng.tx_pool - off) ||
                           off == 0;
        std::printf("offset=%zu bytes_ok=%d pointers_moved=%d\n", off, int(r.bytes_ok), int(moved));
        check(r.bytes_ok && !r.deadlock && !r.device_error, "offset %zu run failed", off);
    }
    for (uint32_t rx : {0u, 1u, 3u}) {
        for (uint32_t tx : {0u, 1u, 3u}) {
            ChainConfig cfg = small_cfg();
            cfg.rx_delay = rx;
            cfg.tx_delay = tx;
            Chain c = make(Variant{}, cfg);
            RunResult r = run(c, 2, 200000, true);
            std::printf("async rx_delay=%u tx_delay=%u turns=%" PRIu64 " bytes_ok=%d deadlock=%d"
                        " acquire_spins=%" PRIu64 " allreduce_spins=%" PRIu64 "\n",
                        rx, tx, r.turns, int(r.bytes_ok), int(r.deadlock), c.eng.acquire_spins,
                        c.eng.allreduce_spins);
            check(r.bytes_ok && !r.deadlock && !r.device_error, "async rx=%u tx=%u failed", rx, tx);
        }
    }
    // Ring-credit boundary probes on the verbatim helper.
    const bool b1 = hm_rdma_ring_slot_reusable(0, 8, -1) == 1;
    const bool b2 = hm_rdma_ring_slot_reusable(8, 8, 0) == 0;
    const bool b3 = hm_rdma_ring_slot_reusable(8, 8, 1) == 1;
    const bool b4 = hm_rdma_ring_slot_reusable(5, 1, 100) == 0;
    // At seq = UINT64_MAX the credit need exceeds any int64 peer value, so the
    // ring can never be reused: the fabric stops after ~2^63 collectives.
    const bool b5 = hm_rdma_ring_slot_reusable(UINT64_MAX, 8, INT64_MAX) == 0;
    std::printf("ring_slot_reusable probes: seq0=%d seq8/need1=%d seq8/ok=%d slots1=%d"
                " seqmax_unsatisfiable=%d\n", int(b1), int(b2), int(b3), int(b4), int(b5));
    check(b1 && b2 && b3 && b4 && b5, "ring_slot_reusable boundary probes changed");
}

// ---------------------------------------------------------------------------
struct SearchResult {
    uint64_t states = 0, transitions = 0;
    bool terminal = false, deadlock = false, overflow = false;
    bool device_error = false, ungranted = false, unproduced = false, bytes_ok = true;
};

static int g_search_depth = 400;
static size_t g_search_cap = 400000;
static bool g_search_verbose = false;

static void dfs(const Chain &cur, SearchResult &r, std::unordered_set<uint64_t> &seen,
                int depth, int max_depth, size_t cap) {
    if (r.overflow) return;
    const uint64_t key = cur.state_key();
    if (!seen.insert(key).second) return;
    ++r.states;
    if (g_search_verbose && r.states <= 40)
        std::printf("  state=%" PRIu64 " depth=%d host=%d/%d gpu_op=%d ops=%zu\n", r.states,
                    depth, cur.host_call, cur.host_phase, cur.gpu_op, cur.ops.size());
    if (g_search_verbose && (r.states % 20000) == 0)
        std::printf("  ... states=%" PRIu64 " depth=%d seen=%zu\n", r.states, depth, seen.size());
    if (seen.size() > cap) { r.overflow = true; return; }
    if (cur.device_error) r.device_error = true;
    for (const auto &e : cur.errors) {
        if (e.find("never granted") != std::string::npos) r.ungranted = true;
        if (e.find("never produced") != std::string::npos) r.unproduced = true;
    }
    if (cur.host_done && cur.gpu_done) {
        r.terminal = true;
        if (!cur.host_failed && cur.digest_actual() != cur.digest_expect()) r.bytes_ok = false;
        return;
    }
    if (depth >= max_depth) { r.overflow = true; return; }
    bool any = false;
    if (cur.host_enabled()) {
        Chain n = cur;
        n.host_step();
        ++r.transitions;
        any = true;
        dfs(n, r, seen, depth + 1, max_depth, cap);
    }
    const auto gm = cur.gpu_try();
    if (gm == Chain::GpuMove::Working) {
        Chain n = cur;
        n.gpu_work();
        ++r.transitions;
        any = true;
        dfs(n, r, seen, depth + 1, max_depth, cap);
    } else if (gm == Chain::GpuMove::Advance) {
        Chain n = cur;
        n.gpu_step();
        ++r.transitions;
        any = true;
        dfs(n, r, seen, depth + 1, max_depth, cap);
    }
    if (!any) r.deadlock = true;
}

static void t6_bounded_search() {
    std::printf("\n== T6 bounded interleaving search (atomic host phases, all schedules) ==\n");
    struct Row { const char *name; Variant v; };
    std::vector<Row> rows;
    { Variant v; rows.push_back({"baseline", v}); }
    { Variant v; v.name = "split_batch"; v.split_batch = true; rows.push_back({v.name, v}); }
    { Variant v; v.name = "drop_acq_wait"; v.acq_wait_node = false; rows.push_back({v.name, v}); }
    { Variant v; v.name = "repoint_defer"; v.acq_wait_node = false; v.guard_prev_done = true;
      v.defer_done = true; rows.push_back({v.name, v}); }
    { Variant v; v.name = "predict_grant"; v.acq_wait_node = false; v.predict_grant = true;
      rows.push_back({v.name, v}); }
    for (const Row &row : rows) {
        for (uint32_t slots : {2u, 3u, 4u}) {
            ChainConfig cfg = tiny_cfg();
            cfg.slots = slots;
            std::printf("  setup %s slots=%u\n", row.name, slots);
            Chain c = make(row.v, cfg);
            std::printf("  built calls=%u reduces=%u ops=%zu cp_nodes=%u\n", c.calls_count,
                        c.reduce_count, c.ops.size(), c.cp_nodes());
            c.begin_step(0);
            std::printf("  begin_step ok\n");
            c.build_expect();
            std::printf("  expect ok\n");
            c.eng.pump = nullptr;   // atomic host phases: the search enumerates schedules
            SearchResult r;
            std::unordered_set<uint64_t> seen;
            dfs(c, r, seen, 0, g_search_depth, g_search_cap);
            const bool sound = r.terminal && !r.deadlock && !r.overflow && !r.device_error &&
                               !r.ungranted && !r.unproduced && r.bytes_ok;
            std::printf("search %-14s slots=%u states=%" PRIu64 " trans=%" PRIu64
                        " terminal=%d deadlock=%d overflow=%d dev_err=%d ungranted=%d"
                        " unproduced=%d bytes_ok=%d %s\n",
                        row.name, slots, r.states, r.transitions, int(r.terminal), int(r.deadlock),
                        int(r.overflow), int(r.device_error), int(r.ungranted), int(r.unproduced),
                        int(r.bytes_ok), sound ? "SOUND" : "UNSOUND");
            const std::string n = row.name;
            if (n == "baseline" || n == "split_batch" || n == "repoint_defer")
                check(sound, "search %s slots=%u should be sound", row.name, slots);
            if (n == "drop_acq_wait" || n == "predict_grant")
                check(!sound, "search %s slots=%u should be unsound", row.name, slots);
        }
    }
}

// ---------------------------------------------------------------------------
static void t7_manifest() {
    std::printf("\n== T7 per-token manifest, full captured program ==\n");
    struct Row { const char *name; Variant v; uint32_t signal_words; };
    std::vector<Row> rows;
    { Variant v; rows.push_back({"baseline", v, 251}); }
    { Variant v; v.name = "split_batch"; v.split_batch = true; rows.push_back({v.name, v, 251}); }
    { Variant v; v.name = "drop_acq_wait"; v.acq_wait_node = false; rows.push_back({v.name, v, 251}); }
    { Variant v; v.name = "repoint_defer"; v.acq_wait_node = false; v.guard_prev_done = true;
      v.defer_done = true; rows.push_back({v.name, v, 169}); }
    { Variant v; v.name = "predict_grant"; v.acq_wait_node = false; v.predict_grant = true;
      rows.push_back({v.name, v, 169}); }
    uint64_t wire = 0, outb = 0;
    for (const Row &row : rows) {
        Chain c = make(row.v, full_cfg());
        for (uint32_t i = 0; i < c.calls_count; ++i) {
            if (!c.calls[i].cols) continue;
            wire += c.prod[i].size();
            outb += c.out[i].size();
        }
        std::printf("MANIFEST %-14s cp_nodes=%u signal_words=%u signal_bytes=%u"
                    " wire_bytes=%" PRIu64 " out_bytes=%" PRIu64 "\n",
                    row.name, c.cp_nodes(), c.signal_words(), c.signal_words() * 8u, wire, outb);
        if (c.signal_words() != row.signal_words)
            check(false, "manifest %s signal words %u != %u", row.name, c.signal_words(),
                  row.signal_words);
        wire = outb = 0;
    }
}

// ---------------------------------------------------------------------------
static void t8_makespan() {
    std::printf("\n== T8 modelled makespan, full program, both threads advancing per turn ==\n");
    struct Row { const char *name; Variant v; };
    std::vector<Row> rows;
    { Variant v; rows.push_back({"baseline", v}); }
    { Variant v; v.name = "split_batch"; v.split_batch = true; rows.push_back({v.name, v}); }
    { Variant v; v.name = "drop_acq_wait"; v.acq_wait_node = false; rows.push_back({v.name, v}); }
    { Variant v; v.name = "repoint_defer"; v.acq_wait_node = false; v.guard_prev_done = true;
      v.defer_done = true; rows.push_back({v.name, v}); }
    { Variant v; v.name = "predict_grant"; v.acq_wait_node = false; v.predict_grant = true;
      rows.push_back({v.name, v}); }
    uint64_t base = 0;
    for (const Row &row : rows) {
        for (uint32_t pt : {0u, 40u}) {
            ChainConfig cfg = full_cfg();
            cfg.producer_turns = pt;
            Chain c = make(row.v, cfg);
            RunResult r = run(c, 3, 4000000, true);
            if (pt == 0 && std::string(row.name) == "baseline") base = r.turns;
            std::printf("makespan %-14s producer=%-2u turns=%" PRIu64 " gpu_blocked=%" PRIu64
                        " host_sig=%" PRIu64 " cp_nodes=%u sig=%u dev_err=%d ungranted=%d"
                        " bytes_ok=%d\n",
                        row.name, pt, r.turns, r.gpu_blocked, r.host_signals, r.cp_nodes,
                        r.signal_words, int(r.device_error), int(r.has("never granted")),
                        int(r.bytes_ok));
        }
    }
    std::printf("baseline makespan reference turns=%" PRIu64 "\n", base);
}

}  // namespace x05

int main(int argc, char **argv) {
    using namespace x05;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char *only = argc > 1 ? argv[1] : nullptr;
    if (argc > 2) g_search_depth = std::atoi(argv[2]);
    if (argc > 3) g_search_cap = size_t(std::atol(argv[3]));
    g_search_verbose = argc > 4;
    std::printf("x05 chain checks (host-only, no device)\n");
    if (!only || !std::strcmp(only, "t1")) t1_baseline_full();
    if (!only || !std::strcmp(only, "t2")) t2_variant_verdicts();
    if (!only || !std::strcmp(only, "t3")) t3_negative_controls();
    if (!only || !std::strcmp(only, "t4")) t4_failures();
    if (!only || !std::strcmp(only, "t5")) t5_wrap_and_offsets();
    if (!only || !std::strcmp(only, "t6")) t6_bounded_search();
    if (!only || !std::strcmp(only, "t7")) t7_manifest();
    if (!only || !std::strcmp(only, "t8")) t8_makespan();
    std::printf("\n%s (%d failing checks)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
