#!/usr/bin/env python3
"""C01 wavefront event-DAG model for the reference-v8 cold 409,600-token prefill.

CPU only, one job, no network. No engine code is executed or imported: every
structural constant below is transcribed from reference-v8 source and cited.

What this is: a scheduling-structure model. What this is NOT: a speed
measurement. Absolute times printed here are model outputs under the cost
parameters in COSTS, which are all marked UNKNOWN. Only the structural outputs
(op counts, edges, wire bytes, ring occupancy, deadlock/hazard verdicts,
microcase equivalence) are exact.
"""
from __future__ import annotations
import argparse, hashlib, heapq, math, struct, sys
from dataclasses import dataclass, field

# ------------------------------------------------------------- source constants
# kernels/runtime/src/runtime_internal.hpp:36-107
K_HIDDEN, K_LAYERS, K_KVDIM = 5120, 40, 512
K_ENGRAM_LAYERS = (1, 14)
K_INDEX_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)
K_CANDIDATE_LAYER, K_WINDOW, K_INDEX_TOPK = 20, 128, 512
# control-plane/src/ffi.rs:61  HM_STEP_PREFILL_RING_TOKENS
RING_TOKENS = 8192
# runtime_internal.hpp:109  kAttnBatchRows = kMaxRows / 2
ATTN_BATCH_ROWS = RING_TOKENS // 2
# kernels/transport/include/halomesh_transport.h:66
RDMA_RING_DEPTH = 8
PROMPT_TOKENS = 409600
STEPS = PROMPT_TOKENS // RING_TOKENS
CHUNKS = 2
# runtime_internal.hpp:1522,1527: pingpong_min=256 and pingpong=true by default,
# so split_prefill() (runtime_internal.hpp:1735) is true for every 8192-row solo
# prefill step and dual_prefill() (forward.cpp:2010) is the live path.
DUAL_LANE = True

# ------------------------------------------------------------------ cost model
# g    = GPU seconds for one (step,chunk,layer,stage) compute op at 4096 rows
# w_*  = seconds of the collective that op posts
# All UNKNOWN until measured on the cluster. Defaults only exercise the model.
COSTS = {
    "g":        ("UNKNOWN", 0.020),
    "w_attn":   ("UNKNOWN", 0.004),
    "w_ffn":    ("UNKNOWN", 0.006),
    "w_gate":   ("UNKNOWN", 0.0004),
    "w_index":  ("UNKNOWN", 0.0010),
    "w_engram": ("UNKNOWN", 0.0008),
    "w_embed":  ("UNKNOWN", 0.004),
    # Fraction of a compute op's cost removed when two lanes compute at the
    # same instant. 0.0 = two concurrent 4096-row stages share the same CUs and
    # gain nothing, which is the honest default for one device.
    "gpu_overlap_gain": ("UNKNOWN", 0.0),
    # Fraction of one collective's time that is per-phase latency rather than
    # link bandwidth. Latency can overlap with other collectives; bandwidth
    # cannot, because a fixed link is a shared resource. UNKNOWN until measured.
    "lat_frac": ("UNKNOWN", 0.10),
}


def wire_bytes_per_rank(rows: int, fp32: bool) -> int:
    """Bytes one rank puts on the wire for one two-phase 3-rank collective.

    collectives.cpp:421-431 selects bf16_mode(); at 4096 rows both branches are
    the two-round reduce-scatter + allgather family, so in each phase a rank
    sends its own shard to both peers: 2*(B/3). Phase 2 is BF16, so for the
    FP32-input mode it is half the phase-1 width (rdma_fabric.cpp:2278).
    """
    b = rows * K_HIDDEN * (4 if fp32 else 2)
    phase1 = 2 * (b // 3)
    phase2 = 2 * ((b // 2) // 3) if fp32 else phase1
    return phase1 + phase2


def yoco_full_rows(layer: int, first: int, last: int, prompt: int) -> int:
    """Rows of a step doing full (non KV-only) work at a layer.

    schedule.cpp:60-88: begin(layer,end) = page - (kLayers-layer)*kWindow with
    page = end/kWindow*kWindow. Rows before begin are dropped entirely, rows in
    [begin-127, begin) are KV-only, the rest are full.
    """
    if layer <= K_CANDIDATE_LAYER:
        return last - first
    page = (prompt // K_WINDOW) * K_WINDOW
    begin = page - (K_LAYERS - layer) * K_WINDOW
    if begin <= first:
        return last - first
    return max(0, last - max(first, begin))


# ------------------------------------------------------------------------ ops
@dataclass
class Op:
    key: tuple
    lane: int
    kind: str                    # "compute" | "transfer"
    dur: float
    deps: set = field(default_factory=set)
    start: float = 0.0
    end: float = 0.0


def build_ops(costs: dict, steps: int = STEPS, chunks: int = CHUNKS):
    """Ops plus DATA dependencies only.

      chain  (s,c,L,attn) -> (s,c,L,ffn) -> (s,c,L+1,attn)   residual / HCC state
      cache  (s,0,L,attn) -> (s,1,L,attn)                    forward.cpp:924-939
      step   last op of step s -> first op of step s+1        run.p0 == processed
    """
    ops: dict[tuple, Op] = {}

    def add(key, lane, kind, dur, deps=()):
        if key not in ops:
            ops[key] = Op(key, lane, kind, dur, set())
        ops[key].deps.update(d for d in deps if d is not None and d in ops)

    last_of_step: dict[int, list] = {}
    for s in range(steps):
        p0 = s * RING_TOKENS
        gate = [k for k in last_of_step.get(s - 1, [])]
        for c in range(chunks):
            add((s, c, -1, 0, "x"), c, "transfer", costs["w_embed"], gate)
        for l in range(K_LAYERS):
            if yoco_full_rows(l, p0, p0 + RING_TOKENS, PROMPT_TOKENS) == 0:
                continue
            for t in (0, 1):
                for c in range(chunks):
                    key = (s, c, l, t)
                    deps = set()
                    if t == 1:
                        deps.add((s, c, l, 0))
                    elif l:
                        deps.add((s, c, l - 1, 1))
                    else:
                        deps.add((s, c, -1, 0, "x"))
                    if t == 0 and c:
                        deps.add((s, c - 1, l, 0))
                    add(key, c, "compute", costs["g"], deps)
                    extra = 0.0
                    if t == 0 and l in K_INDEX_SOURCES:
                        extra += costs["w_index"]
                    if t == 1:
                        extra += costs["w_gate"]
                    if l in K_ENGRAM_LAYERS and t == 0:
                        extra += costs["w_engram"]
                    base = costs["w_ffn"] if t else costs["w_attn"]
                    add((s, c, l, t, "x"), c, "transfer", base + extra, {key})
        last_of_step[s] = [k for k in ops if k[0] == s and k[-1] == "x"]
    return ops


# ------------------------------------------------------------------- schedules
def lane_orders(ops, steps=STEPS, chunks=CHUNKS):
    """Per-lane stream order. Both schedules use the same per-lane order; the
    difference between them is entirely in the cross-lane edges."""
    lanes = {c: [] for c in range(chunks)}
    for s in range(steps):
        for c in range(chunks):
            if (s, c, -1, 0, "x") in ops:
                lanes[c].append((s, c, -1, 0, "x"))
        for l in range(K_LAYERS):
            for t in (0, 1):
                for c in range(chunks):
                    for suffix in ("", "x"):
                        k = (s, c, l, t) if suffix == "" else (s, c, l, t, "x")
                        if k in ops:
                            lanes[c].append(k)
    return lanes


def lockstep_barriers(ops, lanes, steps=STEPS):
    """Barriers of the current v8 dual-lane path.

    dual_prefill (forward.cpp:2030-2046) calls cache_boundary after every
    attention stage and pipe.turns.boundary after every stage, so:
      * lane B may not touch cache state until lane A finished that attention
        stage (forward.cpp:924-939);
      * neither lane may start the next stage until both finished this one
        (PipeTurns::boundary, pipeline.hpp:92-106).
    """
    stages = []
    for s in range(steps):
        for l in range(K_LAYERS):
            for t in (0, 1):
                a = [k for k in lanes[0] if k[:4] == (s, 0, l, t)]
                b = [k for k in lanes[1] if k[:4] == (s, 1, l, t)]
                if a and b:
                    stages.append(((s, l, t), a, b))
    for i, ((s, l, t), a, b) in enumerate(stages):
        if t == 0:
            ops[b[0]].deps.add(a[-1])          # cache: B waits for A's write
        if i + 1 < len(stages):
            nxt = stages[i + 1]
            ops[nxt[2][0]].deps.add(a[-1])     # A done -> B may start next
            ops[nxt[1][0]].deps.add(b[-1])     # B done -> A may start next
    return ops


def static_order(ops, lanes):
    """Deterministic total op order: lane heads, alternating, deps respected.

    This is the schedule. It is a pure function of the plan, never of arrival
    times, which is what makes the collective posting order identical on all
    three ranks. The transfer subsequence is the collective sequence.
    """
    pos = {c: 0 for c in lanes}
    indeg = {k: len(v.deps) for k, v in ops.items()}
    rev: dict[tuple, list] = {}
    for k, v in ops.items():
        for d in v.deps:
            rev.setdefault(d, []).append(k)
    ready = {k for k, n in indeg.items() if n == 0}
    order, turn = [], 0
    while len(order) < len(ops):
        picked = None
        for c in ((turn, turn ^ 1) if len(lanes) > 1 else (0,)):
            if pos[c] >= len(lanes[c]):
                continue
            k = lanes[c][pos[c]]
            if k in ready:
                picked = (c, k)
                break
        if picked is None:
            blocked = {c: (lanes[c][pos[c]] if pos[c] < len(lanes[c]) else None)
                       for c in lanes}
            missing = {c: [d for d in ops[k].deps if d not in order]
                       for c, k in blocked.items() if k is not None}
            print(f"  static_order stuck after {len(order)}/{len(ops)} ops")
            for c, k in blocked.items():
                print(f"    lane {c} head {k} unmet {missing.get(c)}")
            break                                   # deadlock
        c, k = picked
        pos[c] += 1
        ready.discard(k)
        order.append(k)
        for n in rev.get(k, ()):
            indeg[n] -= 1
            if indeg[n] == 0:
                ready.add(n)
        turn ^= 1
    return order, len(order) == len(ops)


# ------------------------------------------------------------------ simulation
def simulate(ops, lanes, order, gpu_overlap_gain=0.0, wire_depth=1, lat_frac=0.1):
    """Timing of a fixed static order over one GPU, one wire, one RDMA ring.

    GPU work is serialised: two lanes share one device. wire_depth=1 is the
    current drain_pipe behaviour (collectives.cpp:325): one RDMA collective in
    flight at a time, even though the ring has RDMA_RING_DEPTH slots. A transfer
    blocks only its own lane, which is the wait_flag(done) semantics of
    post_transfer (collectives.cpp:361-366).
    """
    seq = [k for k in order if ops[k].kind == "transfer"]
    seq_idx = {k: i for i, k in enumerate(seq)}
    posted = 0
    for k in seq:
        ops[k].deps.discard(seq[seq.index(k) - 1]) if seq.index(k) else None
    lane_pos = {c: 0 for c in lanes}
    lane_ops = {c: [k for k in order if ops[k].lane == c] for c in lanes}
    done: dict[tuple, float] = {}
    running: dict[tuple, str] = {}
    events: list[tuple[float, tuple]] = []
    gpu_free = wire_free = 0.0
    inflight: list[tuple] = []
    max_ring = 0
    log: list[tuple] = []

    def head(c):
        if lane_pos[c] >= len(lane_ops[c]):
            return None
        k = lane_ops[c][lane_pos[c]]
        if k in running or any(d not in done for d in ops[k].deps):
            return None
        return k

    def launch(now):
        nonlocal gpu_free, wire_free, max_ring, posted
        moved = True
        while moved:
            moved = False
            for c in sorted(lane_ops):
                k = head(c)
                if k is None:
                    continue
                op = ops[k]
                if op.kind == "compute":
                    if gpu_free > now:
                        continue
                    dur = op.dur * (1.0 - gpu_overlap_gain)
                    op.start, gpu_free = now, now + dur
                    op.end = gpu_free
                else:
                    # Fixed posting order: the collective sequence must be
                    # identical on all ranks, so transfer i may not post before
                    # transfer i-1 has posted. The bandwidth part of a transfer
                    # always serialises on the link; only the latency part can
                    # overlap, and wire_depth=1 (drain_pipe) forbids even that.
                    if seq_idx[k] != posted:
                        continue
                    if wire_depth == 1:
                        if inflight:
                            continue
                    else:
                        if len(inflight) >= min(RDMA_RING_DEPTH, wire_depth):
                            continue
                        if wire_free > now:
                            continue
                    op.start = now
                    op.end = now + op.dur
                    wire_free = now + op.dur * (1.0 - lat_frac)
                    inflight.append(k)
                    posted += 1
                    max_ring = max(max_ring, len(inflight))
                lane_pos[c] += 1
                running[k] = op.kind
                heapq.heappush(events, (op.end, k))
                log.append(k)
                moved = True

    launch(0.0)
    while events:
        t, k = heapq.heappop(events)
        running.pop(k, None)
        done[k] = t
        if k in inflight:
            inflight.remove(k)
        launch(t)
    stalled = any(lane_pos[c] < len(lane_ops[c]) for c in lane_ops)
    return (max(done.values()) if done else 0.0), max_ring, log, stalled


def acyclic(ops):
    indeg = {k: len(v.deps) for k, v in ops.items()}
    rev: dict[tuple, list] = {}
    for k, v in ops.items():
        for d in v.deps:
            rev.setdefault(d, []).append(k)
    q = [k for k, n in indeg.items() if n == 0]
    seen = 0
    while q:
        k = q.pop()
        seen += 1
        for n in rev.get(k, ()):
            indeg[n] -= 1
            if indeg[n] == 0:
                q.append(n)
    return seen == len(ops), seen


def order_respects_deps(ops, log):
    pos = {k: i for i, k in enumerate(log)}
    return [(d, k) for k in ops for d in ops[k].deps
            if d in pos and k in pos and pos[d] > pos[k]]


# ------------------------------------------------------------ numeric microcase
def microcase(order, drop_cache_edge=False, seed=7):
    """2 chunks x 2 layers, float64, driven by a schedule's own op order.

    The allreduce summation order is fixed, so any schedule that reorders a
    reduction changes the output bits. Dropping the cross-chunk cache edge lets
    chunk B read only its own keys, which must change the output if the edge is
    load-bearing.
    """
    import random
    rnd = random.Random(seed)
    H, D = 4, 2
    Wq = [[rnd.uniform(-1, 1) for _ in range(H)] for _ in range(H)]
    Wkv = [[rnd.uniform(-1, 1) for _ in range(H)] for _ in range(D)]
    Wo = [[rnd.uniform(-1, 1) for _ in range(H)] for _ in range(D)]
    W1 = [[rnd.uniform(-1, 1) for _ in range(H)] for _ in range(H)]
    W2 = [[rnd.uniform(-1, 1) for _ in range(H)] for _ in range(H)]
    cur = [[rnd.uniform(-1, 1) for _ in range(H)] for _ in range(4)]

    def mm(a, w):
        return [sum(a[k] * w[k][j] for k in range(len(w))) for j in range(len(w[0]))]

    def rms(v):
        n = math.sqrt(sum(t * t for t in v) / len(v)) or 1.0
        return [t / n for t in v]

    def ar3(p):
        return [p[0][i] + p[1][i] + p[2][i] for i in range(len(p[0]))]

    ck, cv = {}, {}
    for key in order:
        s, c, l, t = key[:4]
        rows = ((0, 1), (2, 3))[c]
        if t == 0:
            for r in rows:
                xn = rms(cur[r])
                q = mm(xn, Wq)
                k = mm(xn, Wkv)
                ck[(l, r)], cv[(l, r)] = k, k[:]
                keys = [p for p in range(r + 1) if (l, p) in ck]
                if drop_cache_edge:
                    keys = [p for p in keys if p in rows]
                sc = [sum(q[i] * ck[(l, p)][i] for i in range(D)) for p in keys]
                m = max(sc)
                e = [math.exp(v - m) for v in sc]
                z = sum(e)
                att = [sum(e[j] * cv[(l, keys[j])][i] for j in range(len(keys))) / z
                       for i in range(D)]
                o = mm(att, Wo)
                part = [[o[i] for i in range(H)] for _ in range(3)]
                a = ar3(part)
                cur[r] = [cur[r][i] + a[i] for i in range(H)]
        else:
            for r in rows:
                xn = rms(cur[r])
                h = [max(0.0, v) for v in mm(xn, W1)]
                o = mm(h, W2)
                part = [[o[i] for i in range(H)] for _ in range(3)]
                a = ar3(part)
                cur[r] = [cur[r][i] + a[i] for i in range(H)]
    return cur


def bits(v):
    return b"".join(struct.pack("<d", t) for row in v for t in row)


MICRO_LOCKSTEP = [(0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1), (0, 1, 0, 1),
                  (0, 0, 1, 0), (0, 1, 1, 0), (0, 0, 1, 1), (0, 1, 1, 1)]
MICRO_WAVEFRONT = [(0, 0, 0, 0),
                   (0, 0, 0, 1), (0, 1, 0, 0),
                   (0, 0, 1, 0), (0, 1, 0, 1),
                   (0, 0, 1, 1), (0, 1, 1, 0),
                   (0, 1, 1, 1)]


def selfcheck():
    a = microcase(MICRO_LOCKSTEP)
    b = microcase(MICRO_WAVEFRONT)
    c = microcase(MICRO_WAVEFRONT, drop_cache_edge=True)
    h = lambda v: hashlib.sha256(bits(v)).hexdigest()[:16]
    print("== microcase equivalence ==")
    print(f"lockstep vs wavefront, bitwise identical     {bits(a) == bits(b)}")
    print(f"cache edge removed -> output changes          {bits(b) != bits(c)}")
    print(f"lockstep sha256                              {h(a)}")
    print(f"wavefront sha256                             {h(b)}")
    print(f"no-cache-edge sha256                         {h(c)}")
    return bits(a) == bits(b) and bits(b) != bits(c)


# ------------------------------------------------------------- FLOP estimate
def flops_per_token_per_layer():
    """Estimated FLOPs per token per full layer. ESTIMATE, not measured.

    Shapes from runtime_internal.hpp:36-107. The attention core assumes the
    kWindow(128) + kIndexTopK(512) = 640 keys per query that the MLA path reads.
    """
    p = {}
    p["q_a 5120->1280"] = 2 * 5120 * 1280
    p["q_b 1280->64*512"] = 2 * 1280 * 64 * 512
    p["wkv 5120->512"] = 2 * 5120 * 512
    p["wo_a 8x(4096->1024)"] = 2 * 8 * 4096 * 1024
    p["wo_b 8192->5120"] = 2 * 8192 * 5120
    p["attn core 640 keys"] = 2 * 64 * 512 * (K_WINDOW + K_INDEX_TOPK) * 2
    p["moe 7 experts x 3 x 768 x 5120"] = 2 * 7 * 3 * 768 * 5120
    p["gate 5120->384"] = 2 * 5120 * 384
    return sum(p.values()), p


def requirements(steps=STEPS, chunks=CHUNKS):
    """What sub-60s demands, split into what is known and what is not."""
    per_tok, brk = flops_per_token_per_layer()
    rows_full = 0
    wire = 0
    for s in range(steps):
        wire += chunks * wire_bytes_per_rank(ATTN_BATCH_ROWS, False)
        for l in range(K_LAYERS):
            r = yoco_full_rows(l, s * RING_TOKENS, (s + 1) * RING_TOKENS, PROMPT_TOKENS)
            rows_full += r
            if r:
                r //= chunks
                wire += chunks * (wire_bytes_per_rank(r, False) + wire_bytes_per_rank(r, True))
    flops = per_tok * rows_full
    print("== sub-60s requirement (60 s, 409,600 tokens, 3 ranks) ==")
    print(f"full rows across all layers  {rows_full:,}")
    print(f"FLOP estimate                {flops/1e15:.3f} PFLOP  (ESTIMATE, at least +-30%)")
    for k, v in brk.items():
        print(f"    {k:32s} {v/1e6:8.1f} MFLOP/token/layer")
    print(f"required cluster throughput  {flops/60/1e12:.1f} TFLOP/s")
    print(f"required per-rank throughput {flops/60/1e12/3:.1f} TFLOP/s   <- MEASURE THIS FIRST")
    print(f"wire per rank                {wire/2**30:.1f} GiB (exact from shapes)")
    print(f"required link bandwidth      {wire/60/2**30:.2f} GiB/s per rank "
          f"({wire/60*8/1e9:.0f} Gb/s)   <- MEASURE THIS SECOND")
    print("")
    print("Necessary condition, independent of any scheduler:")
    print("  max(FLOPs/throughput, wire/bandwidth) <= 60 s")
    print("Every overlap scheme is bounded below by that max, so overlap can only")
    print("remove min(FLOPs/throughput, wire/bandwidth) from the current wall time.")


def sweep(steps, chunks=CHUNKS, wire_depth=1):
    """Wavefront speedup as a function of the wire/compute ratio w/g."""
    print(f"== sweep: speedup vs wire/compute ratio (wire_depth={wire_depth}) ==")
    print(f"{'w/g':>8} {'lockstep':>10} {'wavefront':>10} {'speedup':>9} {'bound':>9}")
    for ratio in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        costs = {k: v[1] for k, v in COSTS.items()}
        costs["g"] = 0.020
        for k in ("w_attn", "w_ffn", "w_embed"):
            costs[k] = 0.020 * ratio
        for k in ("w_gate", "w_index", "w_engram"):
            costs[k] = 0.0
        base = build_ops(costs, steps)
        res = {}
        for name in ("lockstep", "wavefront"):
            o = {k: Op(v.key, v.lane, v.kind, v.dur, set(v.deps)) for k, v in base.items()}
            lanes = lane_orders(o, steps)
            if name == "lockstep":
                lockstep_barriers(o, lanes, steps)
            order, _ = static_order(o, lanes)
            ms, _, _, _ = simulate(o, lanes, order, costs["gpu_overlap_gain"],
                                    wire_depth, costs["lat_frac"])
            res[name] = ms
        gpu = sum(v.dur for v in base.values() if v.kind == "compute")
        wire = sum(v.dur for v in base.values() if v.kind == "transfer")
        bound = (gpu + wire) / max(gpu, wire)
        print(f"{ratio:8.2f} {res['lockstep']:10.4f} {res['wavefront']:10.4f} "
              f"{res['lockstep']/res['wavefront']:8.3f}x {bound:8.3f}x")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--require", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--wire-depth", type=int, default=1)
    ap.add_argument("--scale", type=float, default=0.0,
                    help="rescale model units so the lockstep makespan equals this many seconds")
    args = ap.parse_args()
    if args.selfcheck:
        sys.exit(0 if selfcheck() else 1)
    if args.require:
        requirements(args.steps)
        sys.exit(0)
    if args.sweep:
        sweep(args.steps, wire_depth=args.wire_depth)
        sys.exit(0)

    costs = {k: v[1] for k, v in COSTS.items()}
    base = build_ops(costs, args.steps)
    ok, seen = acyclic(base)
    n_c = sum(1 for v in base.values() if v.kind == "compute")
    n_x = sum(1 for v in base.values() if v.kind == "transfer")

    print("== structure (exact, transcribed from reference-v8) ==")
    print(f"prompt tokens             {PROMPT_TOKENS}")
    print(f"steps x rows              {args.steps} x {RING_TOKENS}")
    print(f"chunks per step           {CHUNKS} x {ATTN_BATCH_ROWS} rows (dual lane)")
    print(f"ops                       {n_c} compute, {n_x} transfer")
    print(f"data dependency edges     {sum(len(v.deps) for v in base.values())}")
    print(f"data dag acyclic          {ok} ({seen}/{len(base)})")
    print(f"rdma ring depth           {RDMA_RING_DEPTH} slots")

    per_step = 0
    for s in range(args.steps):
        for c in range(CHUNKS):
            per_step += wire_bytes_per_rank(ATTN_BATCH_ROWS, False)
        for l in range(K_LAYERS):
            r = yoco_full_rows(l, s * RING_TOKENS, (s + 1) * RING_TOKENS, PROMPT_TOKENS)
            if not r:
                continue
            r //= CHUNKS
            per_step += CHUNKS * (wire_bytes_per_rank(r, False) + wire_bytes_per_rank(r, True))
    print(f"wire per rank, all steps   {per_step / 2**30:.1f} GiB (backbone allreduces)")

    out = {}
    for name in ("lockstep", "wavefront"):
        o = {k: Op(v.key, v.lane, v.kind, v.dur, set(v.deps)) for k, v in base.items()}
        lanes = lane_orders(o, args.steps)
        if name == "lockstep":
            lockstep_barriers(o, lanes, args.steps)
        order, complete = static_order(o, lanes)
        ok2, _ = acyclic(o)
        ms, ring, log, stalled = simulate(o, lanes, order, costs["gpu_overlap_gain"])
        viol = order_respects_deps(o, log)
        out[name] = ms
        print(f"\n== {name} ==")
        print(f"dag acyclic (data+barrier+collective order) {ok2}")
        print(f"static order complete                        {complete}")
        print(f"stalled / deadlocked                        {stalled}")
        print(f"max in-flight collectives                   {ring} / {RDMA_RING_DEPTH}")
        print(f"collective order violations                 {len(viol)}")
        print(f"makespan (model units, NOT a measurement)   {ms:.4f}")

    gpu = sum(v.dur for v in base.values() if v.kind == "compute")
    wire = sum(v.dur for v in base.values() if v.kind == "transfer")
    l, w = out["lockstep"], out["wavefront"]
    print("\n== bounds (model units, NOT a measurement) ==")
    print(f"total GPU work           {gpu:.4f}")
    print(f"total serialised wire    {wire:.4f}")
    print(f"floor max(gpu, wire)     {max(gpu, wire):.4f}")
    print(f"lockstep                 {l:.4f}")
    print(f"wavefront                {w:.4f}")
    print(f"speedup                  {l / w:.3f}x  (ceiling 2.000x, reached only at g == w)")
    print(f"recovered                {l - w:.4f} = {100 * (l - w) / min(gpu, wire):.1f}% of min(gpu,wire)")
    if args.scale:
        k = args.scale / l
        print(f"\n== rescaled to a measured lockstep of {args.scale:.1f} s ==")
        print(f"implied total GPU work   {gpu * k:.1f} s")
        print(f"implied serialised wire  {wire * k:.1f} s")
        print(f"implied wavefront        {w * k:.1f} s   (saves {args.scale - w * k:.1f} s)")
        print(f"hard floor               {max(gpu, wire) * k:.1f} s")
        print(f"lockstep needed for 60 s {60 / (w / l):.1f} s")


if __name__ == "__main__":
    main()
