// D01 host-only event/protocol model for the v8 single-lane decode collective path.
//
// No HIP, no device, no transport library, no network, no threads. This replays the
// ORDERING RULES read out of reference-v8 and checks, with a two-sided hazard detector,
// whether the GPU->host consumer-fence class is load-bearing at a given ring depth.
//
// v8 sites modelled, in the order they execute:
//   forward.cpp:1945  OutputReduction::begin  -> collectives.cpp:200 acquire()
//   collectives.cpp:211 acquire() -> retire_next_slot -> retire_slot -> hipEventSynchronize
//   forward.cpp:1994  graph replay / launch   -> hipGraphLaunch
//   forward.cpp:1996  OutputReduction::finish -> collectives.cpp:434 sync_producer, :440 run
//   forward.cpp:1985  post-collapse kernel    -> reads slot.result (mapped zero-copy)
//   forward.cpp:1999  record_consumed(e)      -> collectives.cpp:235 hipEventRecord
//   collectives.cpp:124 sync_producer_impl captures gen_before, then mark_retired_through
//
// Two hazard directions are checked on every transport slot:
//   H_tx : NIC reads  slot.tx  while the GPU is still writing it  (producer hazard)
//   H_out: NIC writes slot.out while the GPU is still reading  it  (consumer hazard)
//
// Build:  g++ -std=c++17 -O2 -Wall -Wextra -o d01_event_model d01_event_model.cpp
// Run:    taskset -c 8 ./d01_event_model --all

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// ------------------------------------------------------------------ cost model
// Every latency here is an ASSUMPTION used only to place the host and the GPU in a
// relative regime. The model decides ORDERING, never a speedup. The regime sweep is
// the point: a hazard detector that only ever runs in the host-bound regime proves
// nothing, so both extremes are exercised.
struct Cost {
    double acquire_us    = 1.5;    // host verbs slot acquire, credit already granted
    double launch_us     = 8.0;    // hipGraphLaunch CPU time
    double signal_us     = 2.0;    // k_signal_seq<<<1,1>>> CPU enqueue
    double signal_gpu_us = 1.5;    // k_signal_seq GPU-side latency (one thread)
    double nic_us        = 5.0;    // wire + host reduce3, blocks the host
    double post_us       = 1.0;    // post-collapse CPU enqueue
    double post_gpu_us   = 6.0;    // post-collapse GPU time
    double record_us     = 1.5;    // hipEventRecord CPU time
    double record_gpu_us = 1.0;    // event packet incl. system-scope acquire/release fence
    double stage_gpu_us  = 300.0;  // per-stage GPU work; see regime() for the sweep
    double host_jitter   = 0.0;    // randomised extra host delay per action
};

double now = 0.0;  // host clock; the host is one thread

// ------------------------------------------------------------------ GPU stream
struct GpuOp {
    enum Kind { Stage, Signal, Post, EventRec } kind;
    int    collective = -1;
    int    slot       = -1;
    double enq = 0, dur = 0, begin = 0, end = 0;
};

// Strictly in-order engine. Two instances exist only for the dual-lane control.
struct Stream {
    std::vector<GpuOp> ops;
    double cursor = 0.0;

    void submit(GpuOp op) {
        op.enq   = now;
        op.begin = std::max(cursor, op.enq);
        op.end   = op.begin + op.dur;
        cursor   = op.end;
        ops.push_back(op);
    }
    double retire(size_t i) {  // host spins until op i has executed
        const double t = ops[i].end;
        if (t > now) now = t;
        return t;
    }
    double latest_end() const { return ops.empty() ? 0.0 : ops.back().end; }
};

// ------------------------------------------------------------------ hazards
struct Hazard {
    const char *kind;  // "H_tx" or "H_out"
    int    slot, reader_collective, writer_collective;
    double gpu_begin, gpu_end, nic_at;
};

struct Win { int collective; double begin, end; };

struct SlotState {
    std::vector<Win> gpu_writes_tx;  // stage graph writes tx
    std::vector<Win> gpu_reads_out;  // post-collapse reads out
    std::vector<double> nic_reads_tx;
    std::vector<int>    nic_reads_tx_by;
    std::vector<double> nic_writes_out;
    std::vector<int>    nic_writes_out_by;
};

// ------------------------------------------------------------------ v8 bookkeeping
// collectives.cpp:117-119 and :179-191 and :235-248, transcribed.
struct Book {
    uint64_t consume_gen = 0, retired_consume_gen = 0;
    bool     consuming = false;
    std::vector<uint64_t> slot_consume_gen;
    explicit Book(unsigned slots) : slot_consume_gen(slots, 0) {}

    void mark_retired_through(uint64_t gen) {
        if (gen > retired_consume_gen) retired_consume_gen = gen;
        if (retired_consume_gen >= consume_gen && consume_gen > 0) consuming = false;
    }
    void record_consumed(int slot) {
        slot_consume_gen[slot] = ++consume_gen;
        consuming = true;
    }
    // retire_slot: slot_consumed[s] is non-null for every s < fabric_slots, so the
    // retire_all_consumed fallback is unreachable on the decode path.
    bool retire_slot_fires(int slot) const {
        if (!consuming) return false;
        if (slot < (int)slot_consume_gen.size())
            return slot_consume_gen[slot] > retired_consume_gen;
        return true;
    }
};

// ------------------------------------------------------------------ policies
enum class Policy {
    V8,           // v8 as written
    Candidate,    // consumer-fence class deleted; producer fence untouched
    NoProdFence,  // CONTROL: producer fence removed as well
};

struct Config {
    Policy   policy = Policy::V8;
    unsigned ring = 8;             // HM_RDMA_RING_DEPTH
    int      collectives = 83;     // 1 embed + 80 stage + 2 engram, from kCpOps = 85
    int      steps = 1;            // >1 exercises slot state carried across steps
    bool     dual_lane = false;    // CONTROL: two in-order streams
    bool     unfenced_gather = false; // CONTROL: post with no producer fence
    bool     latch = true;         // candidate keeps an explicit fence on un-fenced posts
    int      abort_at = -1;        // cancellation: fence fails at this collective
    uint64_t seed = 1;
    Cost     cost;
};

struct Counters {
    uint64_t host_blocking_waits = 0;
    uint64_t producer_fences = 0;
    uint64_t event_records = 0;
    uint64_t event_syncs = 0;        // hipEventSynchronize calls issued
    uint64_t event_syncs_fired = 0;   // reached the call inside retire_slot
    uint64_t nic_posts = 0, acquires = 0;
    uint64_t host_dispatches = 0;
    double   gpu_busy_us = 0.0, wall_us = 0.0;
    uint64_t hazards_tx = 0, hazards_out = 0;
    std::vector<Hazard> first_hazards;
    std::string seq_digest;
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double uni() { return double(next() >> 11) / 9007199254740992.0; }
};

// ------------------------------------------------------------------ simulation
struct Sim {
    Config cfg;
    Counters c;
    Rng rng;
    std::vector<SlotState> slots;
    Book book;
    Stream sa, sb;
    int collective = 0;   // global collective counter, survives across steps
    uint64_t ring_pos = 0;  // transport next_seq; slot = seq % cfg.slots
    uint64_t digest = 1469598103934665603ull;

    explicit Sim(const Config &cfg_)
        : cfg(cfg_), rng(cfg_.seed), slots(cfg_.ring), book(cfg_.ring) {}

    void mix(uint64_t v) { digest = (digest ^ v) * 1099511628211ull; }
    void tick(double us) { now += us + cfg.cost.host_jitter * rng.uni(); }

    // A raw byte gather / broadcast: it consumes a transport sequence number, uses
    // slot seq % cfg.slots, has NO producer fence of its own, and in v8 is fenced only
    // by retire_next_slot (collectives.cpp:58, :726, :742). Host bytes, so no H_tx.
    void gather_step() {
        const int slot = (int)(ring_pos++ % cfg.ring);
        if (cfg.policy == Policy::V8 || cfg.latch) {
            ++c.event_syncs;
            ++c.host_blocking_waits;
            double latest = 0.0;
            for (const auto &w : slots[slot].gpu_reads_out) latest = std::max(latest, w.end);
            if (latest > now) now = latest;
        }
        ++c.nic_posts;
        ++c.host_blocking_waits;
        tick(cfg.cost.nic_us);
        slots[slot].nic_writes_out.push_back(now);
        slots[slot].nic_writes_out_by.push_back(-1);
    }

    // One collective, in v8 order.
    void collective_once(bool &aborted) {
        // A mid-step gather is covered by the preceding stage's producer fence.
        // A step-initial gather is not: it is the first post of the step.
        if (cfg.unfenced_gather &&
            (collective % cfg.collectives == 0 || collective % 17 == 5))
            gather_step();
        const int t = collective++;
        const int slot = (int)(ring_pos++ % cfg.ring);
        Stream *s = (cfg.dual_lane && (t & 1)) ? &sb : &sa;

        // -- acquire: transport-internal credit + WR-completion spin (out of scope)
        ++c.acquires;
        ++c.host_blocking_waits;
        tick(cfg.cost.acquire_us);
        if (cfg.policy == Policy::V8 && book.retire_slot_fires(slot)) {
            ++c.event_syncs_fired;
            ++c.event_syncs;
            ++c.host_blocking_waits;
            double latest = 0.0;
            for (const auto &w : slots[slot].gpu_reads_out) latest = std::max(latest, w.end);
            if (latest > now) now = latest;
            book.mark_retired_through(book.slot_consume_gen[slot]);
        }

        // -- launch the stage graph; it writes slot.tx
        ++c.host_dispatches;
        tick(cfg.cost.launch_us);
        s->submit({GpuOp::Stage, t, slot, 0, cfg.cost.stage_gpu_us, 0, 0});
        slots[slot].gpu_writes_tx.push_back({t, s->ops.back().begin, s->ops.back().end});

        // -- producer fence: k_signal_seq then host spin
        if (cfg.policy != Policy::NoProdFence) {
            ++c.host_dispatches;
            tick(cfg.cost.signal_us);
            const size_t sig = s->ops.size();
            s->submit({GpuOp::Signal, t, slot, 0, cfg.cost.signal_gpu_us, 0, 0});
            ++c.producer_fences;
            ++c.host_blocking_waits;
            s->retire(sig);
            const uint64_t gen_before = book.consume_gen;
            book.mark_retired_through(gen_before);
            if (cfg.abort_at == t) { aborted = true; return; }
        }

        // -- NIC post: reads slot.tx, writes slot.out, blocks the host
        ++c.nic_posts;
        ++c.host_blocking_waits;
        tick(cfg.cost.nic_us);
        slots[slot].nic_reads_tx.push_back(now);
        slots[slot].nic_reads_tx_by.push_back(t);
        slots[slot].nic_writes_out.push_back(now);
        slots[slot].nic_writes_out_by.push_back(t);
        mix((uint64_t)t * 1000003ull + (uint64_t)slot);

        // -- post-collapse reads slot.out (mapped zero-copy: *direct = slot.result)
        ++c.host_dispatches;
        tick(cfg.cost.post_us);
        s->submit({GpuOp::Post, t, slot, 0, cfg.cost.post_gpu_us, 0, 0});
        slots[slot].gpu_reads_out.push_back({t, s->ops.back().begin, s->ops.back().end});

        // -- record_consumed
        if (cfg.policy == Policy::V8) {
            ++c.event_records;
            ++c.host_dispatches;
            tick(cfg.cost.record_us);
            s->submit({GpuOp::EventRec, t, slot, 0, cfg.cost.record_gpu_us, 0, 0});
            book.record_consumed(slot);
        }
    }

    void finish() {
        // A read must observe exactly its own write.
        //  H_tx : the NIC read of slot.tx by collective c must start after the GPU write
        //         by c has ended, and no other GPU write to that slot may start before
        //         the NIC read completes.
        //  H_out: the GPU read of slot.out by collective c must start after the NIC write
        //         by c, and no other NIC write to that slot may land before that read ends.
        for (unsigned s = 0; s < cfg.ring; ++s) {
            auto &sl = slots[s];
            // ---- H_tx: the NIC read of slot.tx by collective owner must observe exactly
            // the GPU write by owner.
            for (size_t i = 0; i < sl.nic_reads_tx.size(); ++i) {
                const int owner = sl.nic_reads_tx_by[i];
                const double at = sl.nic_reads_tx[i];
                const Win *own = nullptr;
                for (const auto &w : sl.gpu_writes_tx)
                    if (w.collective == owner) own = &w;
                if (!own) {           // no producer at all
                    ++c.hazards_tx;
                    continue;
                }
                const bool own_late = at < own->end;
                bool other_early = false;
                int culprit = -1;
                for (const auto &w : sl.gpu_writes_tx)
                    if (w.collective != owner && w.begin >= own->begin && w.begin < at) {
                        other_early = true;
                        culprit = w.collective;
                    }
                if (own_late || other_early) {
                    ++c.hazards_tx;
                    if (c.first_hazards.size() < 6)
                        c.first_hazards.push_back({"H_tx", (int)s,
                                                   own_late ? owner : culprit, owner,
                                                   own->begin, own->end, at});
                }
            }
            // ---- H_out: the GPU read of slot.out by collective rd.collective must
            // observe exactly the NIC write by that same collective.
            for (const auto &rd : sl.gpu_reads_out) {
                double own_at = -1.0;
                for (size_t k = 0; k < sl.nic_writes_out.size(); ++k)
                    if (sl.nic_writes_out_by[k] == rd.collective) own_at = sl.nic_writes_out[k];
                if (own_at < 0.0) {    // read of a result that was never published
                    ++c.hazards_out;
                    continue;
                }
                const bool own_late = own_at > rd.begin;
                bool other_early = false;
                int culprit = -1;
                for (size_t k = 0; k < sl.nic_writes_out.size(); ++k) {
                    const double at = sl.nic_writes_out[k];
                    if (sl.nic_writes_out_by[k] != rd.collective && at > own_at && at < rd.end) {
                        other_early = true;
                        culprit = sl.nic_writes_out_by[k];
                    }
                }
                if (own_late || other_early) {
                    ++c.hazards_out;
                    if (c.first_hazards.size() < 6)
                        c.first_hazards.push_back({"H_out", (int)s, rd.collective,
                                                   own_late ? rd.collective : culprit,
                                                   rd.begin, rd.end, own_at});
                }
            }
        }
        c.wall_us = std::max(sa.latest_end(), sb.latest_end());
        c.wall_us = std::max(c.wall_us, now);
        for (const Stream *s : {&sa, &sb})
            for (const auto &op : s->ops) c.gpu_busy_us += op.dur;
        char buf[32];
        std::snprintf(buf, sizeof buf, "%016llx", (unsigned long long)digest);
        c.seq_digest = buf;
    }
};

Counters run(const Config &cfg) {
    now = 0.0;
    Sim sim(cfg);
    for (int step = 0; step < cfg.steps; ++step) {
        bool aborted = false;
        for (int i = 0; i < cfg.collectives && !aborted; ++i) sim.collective_once(aborted);
        // An aborted step leaves the stream unfenced. v8 does not stream-fence here
        // either; the next step's producer fence is what re-establishes order, and the
        // model carries the still-running GPU reads into it.
    }
    sim.finish();
    return sim.c;
}

// ------------------------------------------------------------------ regimes
// The detector is only meaningful if the GPU can fall behind the host. Three regimes.
struct Regime { const char *name; double stage_gpu_us; double host_scale; };
const Regime kRegimes[] = {
    {"host-bound ", 60.0, 1.0},   // GPU far ahead of the host
    {"balanced   ", 300.0, 1.0},  // close to the archived 25.4 ms/token anchor
    {"gpu-bound  ", 900.0, 0.4},  // host much faster than the GPU
};

Config with_regime(Config c, const Regime &r) {
    c.cost.stage_gpu_us = r.stage_gpu_us;
    c.cost.acquire_us *= r.host_scale;
    c.cost.launch_us *= r.host_scale;
    c.cost.signal_us *= r.host_scale;
    c.cost.nic_us *= r.host_scale;
    c.cost.post_us *= r.host_scale;
    c.cost.record_us *= r.host_scale;
    return c;
}

// ------------------------------------------------------------------ cases
struct Case {
    std::string name;
    Config cfg;
    int expect;  // +1 must fire, 0 must be clean, -1 informational / not modelled
    const char *note = "";
};

std::vector<Case> build_cases() {
    std::vector<Case> v;
    Config base;
    base.cost.host_jitter = 6.0;
    for (const auto &rg : kRegimes) {
        const std::string rn = rg.name;
        for (unsigned ring : {1u, 2u, 8u}) {
            Config c = with_regime(base, rg); c.ring = ring; c.policy = Policy::V8;
            v.push_back({rn + " v8 R=" + std::to_string(ring), c, 0});
            c.policy = Policy::Candidate;
            v.push_back({rn + " candidate R=" + std::to_string(ring), c, 0});
        }
        { Config c = with_regime(base, rg); c.policy = Policy::NoProdFence;
          v.push_back({rn + " CONTROL no_producer_fence R=8", c, +1}); }
        // Two in-order streams are modelled, but the host is still ONE clock. v8's
        // dual-lane path posts from the prefill worker thread (post_transfer /
        // run_pipe), which this model cannot represent. Reported, never asserted.
        for (unsigned ring : {3u, 7u}) {
            Config c = with_regime(base, rg); c.policy = Policy::Candidate;
            c.dual_lane = true; c.ring = ring;
            v.push_back({rn + " not-modelled candidate dual_lane R=" + std::to_string(ring),
                         c, -1, "worker thread not modelled"});
            c.policy = Policy::V8;
            v.push_back({rn + " not-modelled v8 dual_lane R=" + std::to_string(ring),
                         c, -1, "worker thread not modelled"});
        }
        // A raw gather/broadcast posts with no producer fence of its own. The model
        // cannot expose a hazard for it because v8 also fences at the step boundary
        // (drain_reduction + check_device_error), so the host is never behind the GPU
        // at the first post of a step. Reported, never asserted; the patch keeps an
        // explicit fence at these sites because the model cannot prove them safe.
        { Config c = with_regime(base, rg); c.policy = Policy::Candidate; c.steps = 2;
          c.unfenced_gather = true; c.latch = false;
          v.push_back({rn + " not-modelled unfenced_post no_latch", c, -1,
                       "step-boundary fence not modelled"}); }
        { Config c = with_regime(base, rg); c.policy = Policy::Candidate; c.steps = 2;
          c.unfenced_gather = true; c.latch = true;
          v.push_back({rn + " not-modelled unfenced_post with_latch", c, -1,
                       "step-boundary fence not modelled"}); }
        { Config c = with_regime(base, rg); c.policy = Policy::Candidate; c.steps = 2;
          v.push_back({rn + " candidate two_steps R=8", c, 0}); }
        { Config c = with_regime(base, rg); c.policy = Policy::Candidate;
          c.steps = 2; c.abort_at = 40;
          v.push_back({rn + " candidate abort_then_next_step R=8", c, 0,
                       "next step's producer fence re-establishes order"}); }
        { Config c = with_regime(base, rg); c.policy = Policy::Candidate;
          c.steps = 2; c.abort_at = 40; c.unfenced_gather = true; c.latch = false;
          v.push_back({rn + " not-modelled abort_then_unfenced_post", c, -1,
                       "step-boundary fence not modelled"}); }
    }
    return v;
}

int selftest() {
    int fails = 0;
    std::printf("%-52s %4s %6s %6s %6s %6s %6s %6s %9s %8s\n",
                "case", "ring", "H_tx", "H_out", "prodF", "evRec", "evSync", "fires",
                "wall_us", "gpuBusy");
    for (const auto &cs : build_cases()) {
        const int seeds = 64;
        double htx = 0, hout = 0, prod = 0, evrec = 0, evsync = 0, fires = 0, wall = 0, busy = 0;
        Counters first;
        for (int s = 1; s <= seeds; ++s) {
            Config c = cs.cfg;
            c.seed = (uint64_t)s * 7919ull;
            Counters r = run(c);
            htx += (double)r.hazards_tx; hout += (double)r.hazards_out;
            prod += (double)r.producer_fences; evrec += (double)r.event_records;
            evsync += (double)r.event_syncs; fires += (double)r.event_syncs_fired;
            wall += r.wall_us; busy += r.gpu_busy_us;
            if (s == 1) first = r;
        }
        const double n = seeds, per = 1.0 / (n * cs.cfg.steps);
        std::printf("%-52s %4u %6.2f %6.2f %6.1f %6.1f %6.1f %6.1f %9.0f %8.0f\n",
                    cs.name.c_str(), cs.cfg.ring, htx * per, hout * per, prod * per,
                    evrec * per, evsync * per, fires * per, wall / n, busy / n);
        const double haz = htx + hout;
        if (cs.expect < 0 && cs.note[0])
            std::printf("  note: %s\n", cs.note);
        if (cs.expect > 0 && haz == 0) {
            std::printf("  FAIL: detector did not fire for %s\n", cs.name.c_str());
            ++fails;
        }
        if (cs.expect == 0 && haz != 0) {
            std::printf("  FAIL: %.0f hazards for %s\n", haz, cs.name.c_str());
            for (const auto &h : first.first_hazards)
                std::printf("    %s slot=%d reader=%d writer=%d gpu=[%.1f,%.1f] nic@%.1f\n",
                            h.kind, h.slot, h.reader_collective, h.writer_collective,
                            h.gpu_begin, h.gpu_end, h.nic_at);
            ++fails;
        }
    }
    // exactness: identical collective sequence across policies
    std::string d[2];
    for (int i = 0; i < 2; ++i) {
        Config c; c.policy = i ? Policy::Candidate : Policy::V8; c.ring = 8;
        d[i] = run(c).seq_digest;
    }
    if (d[0] != d[1]) {
        std::printf("  FAIL: collective sequence differs between v8 and candidate\n");
        ++fails;
    } else {
        std::printf("exactness: collective sequence digest identical (%s)\n", d[0].c_str());
    }
    std::printf(fails ? "SELFTEST FAIL (%d)\n" : "SELFTEST PASS\n", fails);
    return fails ? 1 : 0;
}

// Host inventory for one decode token at the shipped ring depth.
void inventory() {
    std::printf("\n== per-decode-token host inventory, ring=8, 83 collectives, balanced regime ==\n");
    std::printf("%-30s %10s %10s %10s\n", "metric", "v8", "candidate", "delta");
    Counters a, b;
    { Config c = with_regime(Config{}, kRegimes[1]); c.policy = Policy::V8; a = run(c); }
    { Config c = with_regime(Config{}, kRegimes[1]); c.policy = Policy::Candidate; b = run(c); }
    auto row = [](const char *k, double x, double y) {
        std::printf("%-30s %10.0f %10.0f %10.0f\n", k, x, y, y - x);
    };
    row("host blocking waits", (double)a.host_blocking_waits, (double)b.host_blocking_waits);
    row("  producer fences", (double)a.producer_fences, (double)b.producer_fences);
    row("  event syncs issued", (double)a.event_syncs, (double)b.event_syncs);
    row("  event syncs fired", (double)a.event_syncs_fired, (double)b.event_syncs_fired);
    row("  NIC posts", (double)a.nic_posts, (double)b.nic_posts);
    row("  acquires", (double)a.acquires, (double)b.acquires);
    row("hipEventRecord calls", (double)a.event_records, (double)b.event_records);
    row("host dispatches", (double)a.host_dispatches, (double)b.host_dispatches);
    row("GPU busy us (model)", a.gpu_busy_us, b.gpu_busy_us);
    row("wall us (model)", a.wall_us, b.wall_us);
    std::printf("\n");
}

// Ring-depth threshold: when does retire_slot actually reach hipEventSynchronize?
void threshold() {
    std::printf("== v8 retire_slot -> hipEventSynchronize, per decode token ==\n");
    std::printf("%6s %16s %16s\n", "ring", "event_syncs_fired", "event_records");
    for (unsigned ring = 1; ring <= 8; ++ring) {
        Config c = with_regime(Config{}, kRegimes[1]);
        c.policy = Policy::V8; c.ring = ring;
        Counters r = run(c);
        std::printf("%6u %16llu %16llu\n", ring,
                    (unsigned long long)r.event_syncs_fired,
                    (unsigned long long)r.event_records);
    }
    std::printf("\n");
}

} // namespace

int main(int argc, char **argv) {
    bool do_self = false, do_inv = false, do_thr = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--selftest")) do_self = true;
        else if (!std::strcmp(argv[i], "--inventory")) do_inv = true;
        else if (!std::strcmp(argv[i], "--threshold")) do_thr = true;
        else if (!std::strcmp(argv[i], "--all")) do_self = do_inv = do_thr = true;
    }
    if (!do_self && !do_inv && !do_thr) do_self = do_inv = do_thr = true;
    int rc = 0;
    if (do_thr) threshold();
    if (do_inv) inventory();
    if (do_self) rc = selftest();
    return rc;
}