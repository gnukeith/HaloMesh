"""Disaggregated per-call counts for dense peak replay. CPU only, no timing.

Reproduces a63's aggregate ledger for the 8192- and 4096-step scenarios, then
splits it per call and runs the C06 guard on every call, so the fallback path
can be compared with the original and with a63's unguarded replay.
"""
from collections import Counter

from guard import (ATTN_BATCH_ROWS, ELIGIBLE_N, K, LAUNCH_GATE, NEW_PER_CHUNK,
                   OLD_PER_CHUNK, V2_MIN_ROWS, Call, chunks, eligible, guard,
                   index_chunk_rows, owners, replay_chunk_rows, row_delta)

N = 409600 + 47
HALF_LAYERS = (2, 8, 14)
STEPS = (8192, 4096, 2048, 1024, 1000, 4097)


def lanes(p, m):
    """PrefillSchedule::begin with kWindow = 128, skipping an empty second lane."""
    cut = ((m + 128) // 256) * 128 if m >= 256 else m
    return [(a, b) for a, b in ((p, p + cut), (p + cut, p + m)) if b > a]


def calls(step, distributed):
    """Every dense index call of a solo cold prefill, in schedule order."""
    for p in range(0, N, step):
        for start, stop in lanes(p, min(N - p, step)):
            rows = stop - start
            assert rows <= ATTN_BATCH_ROWS, (step, rows)
            for layer in HALF_LAYERS + (20,):
                cr = 1 if layer == 20 else 2
                n = stop // cr
                yield Call(layer, start, rows, n, cr,
                           distributed=distributed and eligible(True, rows, n))


def a63_eligible(call):
    """a63's own admission rule, minus the layer-20 dead-slice gate."""
    if call.layer not in HALF_LAYERS or call.n < ELIGIBLE_N:
        return False
    loads = owners(call.rows) if call.distributed else [call.rows] * 3
    cap = index_chunk_rows(call.n, False, call.cr)
    return bool(cap) and min(m for load in loads for m in chunks(load, cap)) >= V2_MIN_ROWS


def measure(call, use_replay):
    loads = owners(call.rows) if call.distributed else [call.rows] * 3
    cap = replay_chunk_rows(call.n) if use_replay else index_chunk_rows(call.n, False, call.cr)
    sizes = [m for load in loads for m in chunks(load, cap)]
    per_chunk = NEW_PER_CHUNK if use_replay else OLD_PER_CHUNK
    if use_replay:
        scores = sum(8 * min(K, ((call.p0 + i + 1) // call.cr - 1) // 8 + 1)
                     for i in range(call.rows))
    else:
        scores = call.n * sum(loads)
    return per_chunk * len(sizes), scores


def run(step, distributed, weight=1.0):
    agg, shapes, reasons = Counter(), {}, Counter()
    for call in calls(step, distributed):
        call.scatter_weight = weight
        d = guard(call)
        unguarded = a63_eligible(call)
        half = call.layer in HALF_LAYERS
        key = (call.rows, call.n, call.distributed) if half else None
        if key is not None:
            shape = shapes.setdefault(key, Counter(calls=0, min_delta=1 << 62, ratio=1 << 62))
            shape["calls"] += 1
            shape["min_delta"] = min(shape["min_delta"], d.min_row_delta)
            if d.new_launches:
                shape["ratio"] = min(shape["ratio"], d.old_launches / d.new_launches)
            shape["guard_accept"] += bool(d.use_replay)
        for tag, use in (("orig", False), ("a63", unguarded), ("guard", d.use_replay)):
            launches, scores = measure(call, use)
            agg[tag + "_launch"] += launches
            agg[tag + "_scores"] += scores
            if use:
                agg[tag + "_calls"] += 1
                agg[tag + "_before"] += measure(call, False)[0]
                agg[tag + "_after"] += launches
                agg[tag + "_saved"] += d.sum_row_delta
            if key is not None:
                shapes[key][tag + "_launch"] += launches
        agg["calls"] += 1
        agg["half_calls"] += half
        if unguarded:
            agg["a63_worst_delta"] = min(agg["a63_worst_delta"] or 1 << 62, d.min_row_delta)
            agg["a63_byte_regression"] += d.min_row_delta <= 0
            agg["a63_launch_fail"] += d.old_launches < LAUNCH_GATE * d.new_launches
        if d.use_replay:
            agg["guard_accept"] += 1
        else:
            for reason in d.reasons:
                reasons[reason.split(":")[0]] += 1
    return agg, shapes, reasons


def gate(before, after):
    if not after:
        return "no call"
    return "%d/%d = %.3f %s" % (before, after, before / after,
                                "PASS" if before >= LAUNCH_GATE * after else "FAIL")


def report(step, distributed, weight=1.0):
    agg, shapes, reasons = run(step, distributed, weight)
    print("step %-5d distributed %-5s scatter weight %.1f" % (step, distributed, weight))
    print("  dense calls %d (half rate %d)   a63-eligible %d   guard-accepted %d"
          % (agg["calls"], agg["half_calls"], agg["a63_calls"], agg["guard_accept"]))
    print("  index launches    original %d   a63 %d   guard %d"
          % (agg["orig_launch"], agg["a63_launch"], agg["guard_launch"]))
    print("  FP32 score slots  original %d   a63 %d   guard %d"
          % (agg["orig_scores"], agg["a63_scores"], agg["guard_scores"]))
    print("  modelled bytes saved by replay  a63 %d   guard %d"
          % (agg["a63_saved"], agg["guard_saved"]))
    print("  4x launch gate, a63 rule over its eligible calls:  %s"
          % gate(agg["a63_before"], agg["a63_after"]))
    print("  4x launch gate, over the guard-accepted calls:     %s"
          % gate(agg["guard_before"], agg["guard_after"]))
    print("  a63-eligible calls with a per-row byte regression: %d   worst row delta %d B"
          % (agg["a63_byte_regression"], agg["a63_worst_delta"]))
    print("  a63-eligible calls failing the per-call 4x gate:   %d" % agg["a63_launch_fail"])
    print("  guard fallback reasons: %s" % (dict(reasons) or "none"))
    return agg, shapes


def table(shapes):
    print("  %-6s %-8s %-5s %-6s %-9s %-9s %-9s %-11s %-7s %s"
          % ("rows", "n", "dist", "calls", "orig_l", "a63_l", "guard_l",
             "worst_delta", "ratio", "accept"))
    for key in sorted(shapes, key=lambda k: (k[1], k[0])):
        rows, n, dist = key
        s = shapes[key]
        print("  %-6d %-8d %-5d %-6d %-9d %-9d %-9d %-11d %-7.2f %d"
              % (rows, n, int(dist), s["calls"], s["orig_launch"], s["a63_launch"],
                 s["guard_launch"], s["min_delta"], s["ratio"], s["guard_accept"]))


def breakeven(weight):
    """Smallest n whose worst row still saves bytes at this scatter weight."""
    lo, hi = 1, 1 << 20
    while lo < hi:
        mid = (lo + hi) // 2
        if row_delta(mid, mid, weight) > 0:
            hi = mid
        else:
            lo = mid + 1
    return lo


def regress_tail(step):
    """409600 + 47: the last lane must end exactly at N and stay on the fallback."""
    tail = [c for c in calls(step, True) if c.layer == 2][-1]
    assert tail.p0 + tail.rows == N, (step, tail)
    if 409600 % step == 0:
        assert (tail.p0, tail.rows, tail.n) == (409600, 47, 204823), (step, tail)
        assert owners(tail.rows) == [16, 16, 15]
    d = guard(tail)
    assert not d.use_replay and any(r.startswith("launches:") for r in d.reasons), (step, d)
    return tail


def main():
    assert __debug__, "run with checks enabled"
    assert N == 409600 + 47 and owners(47) == [16, 16, 15]
    for step in STEPS:
        regress_tail(step)
    agg, shapes = report(8192, True)
    # a63's published half-rate columns, reproduced from source constants.
    assert (agg["orig_launch"], agg["a63_launch"]) == (21462, 12906), agg
    assert (agg["orig_scores"], agg["a63_scores"]) == (218839807308, 107679226017), agg
    assert (agg["a63_before"], agg["a63_after"]) == (11232, 2676), agg
    table(shapes)
    for step in STEPS[1:]:
        agg, _ = report(step, True)
        if step == 4096:
            assert (agg["a63_before"], agg["a63_after"]) == (12033, 4968), agg
    print()
    report(8192, False)
    print()
    for weight in (1.0, 1.25, 1.5, 2.0, 3.0, 4.0):
        print("scatter weight %.2f -> worst-row byte break-even n = %d"
              % (weight, breakeven(weight)))


if __name__ == "__main__":
    main()
