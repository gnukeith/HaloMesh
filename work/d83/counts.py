"""Disaggregated per-call counts for dense peak replay. CPU only, no timing.

Uses the exact solo-prefill schedule from reference-v8:
  prompt_block/prompt_partition/prompt_tile_end runtime_internal.hpp:1858-1950
  PrefillSchedule                           runtime_internal.hpp:1767-1778
  split_prefill                             runtime_internal.hpp:1735-1739
  target_layers dual/ordered branches        forward.cpp:2100-2205
  distributed ownership/eligibility          dist_index.hpp:88-101
Prints bounded summaries only; no snapshot of large arrays is retained.
"""
from collections import Counter

from guard import (ATTN_BATCH_ROWS, ELIGIBLE_N, HALF_LAYERS, K, LAUNCH_GATE,
                   NEW_PER_CHUNK, OLD_PER_CHUNK, V2_MIN_ROWS, Call, chunks,
                   eligible, guard, index_chunk_rows, owners,
                   replay_chunk_rows, shortlist_selection, worst_row_delta)

N = 409600 + 47
STEPS = (8192, 4096, 2048, 1024, 1000, 4097)
K_WINDOW = 128
PREFILL_BLOCK = 4096
PINGPONG_MIN = 256


def prompt_block(p, total=N):
    offset = p % PREFILL_BLOCK
    block_start = p - offset
    original = min(PREFILL_BLOCK, total - block_start)
    return offset, original, original - offset


def ordered_tiles(p, rows, total=N):
    tiles, first = [], 0
    while first < rows:
        pos = p + first
        _, _, left = prompt_block(pos, total)
        if left <= 0:
            left = rows - first
        stop = min(rows, first + left)
        tiles.append((pos, stop - first))
        first = stop
    return tiles


def partition(p, rows, total=N, pingpong=True):
    offset, original, left = prompt_block(p, total)
    if left and left < rows:
        if rows - left > ATTN_BATCH_ROWS:
            return ordered_tiles(p, rows, total), "ordered"
        return [(p, left), (p + left, rows - left)], "boundary"
    dual = pingpong and rows >= 2 * K_WINDOW and rows >= PINGPONG_MIN
    split = dual or rows > ATTN_BATCH_ROWS
    if split:
        cut = ((rows + K_WINDOW) // (2 * K_WINDOW)) * K_WINDOW
        if 0 < cut < rows:
            return [(p, cut), (p + cut, rows - cut)], (
                "pingpong" if dual else "overflow")
    return [(p, rows)], "single"


def step_runs(step, total=N, pingpong=True):
    runs = []
    for p in range(0, total, step):
        rows = min(step, total - p)
        lanes, kind = partition(p, rows, total, pingpong)
        for p0, count in lanes:
            runs.append((p0, count, kind))
    return runs


def naive_lanes(p, rows):
    """C06's schedule model, kept only to quantify the unaligned-step error."""
    cut = ((rows + K_WINDOW) // (2 * K_WINDOW)) * K_WINDOW if rows >= 256 else rows
    return [(a, b) for a, b in ((p, p + cut), (p + cut, p + rows)) if b > a]


def naive_step_runs(step, total=N):
    out = []
    for p in range(0, total, step):
        rows = min(step, total - p)
        out += [(a, b - a) for a, b in naive_lanes(p, rows)]
    return out


def calls(step, distributed, pingpong=True, total=N):
    for p0, rows, _ in step_runs(step, total, pingpong):
        for layer in HALF_LAYERS + (20,):
            cr = 1 if layer == 20 else 2
            n = (p0 + rows) // cr
            yield Call(layer, p0, rows, n, cr,
                       distributed=distributed and eligible(True, rows, n),
                       single_slot=True, private_launch=True, sticky_scan=True,
                       in_graph=False, is_prefill=True)


def plan_sizes(call, cap):
    rank_loads = owners(call.rows) if call.distributed else [call.rows] * 3
    return [m for load in rank_loads for m in chunks(load, cap)]


def scores_for(call):
    copies = 1 if call.distributed else 3
    old = call.n * call.rows * copies
    min_len = (call.p0 + 1) // call.cr
    if min_len >= 8 * K - 7:
        new = copies * 8 * K * call.rows
    else:
        new = copies * sum(
            8 * min(K, ((call.p0 + i + 1) // call.cr - 1) // 8 + 1)
            if (call.p0 + i + 1) // call.cr > 0 else 0
            for i in range(call.rows))
    return old, new


def a63_admit(call, cap_old, cap_new, sizes_orig, sizes_new):
    if call.layer not in HALF_LAYERS or call.n < ELIGIBLE_N:
        return False
    if not cap_old or not cap_new or not sizes_orig or not sizes_new:
        return False
    if min(sizes_orig) < V2_MIN_ROWS or min(sizes_new) < V2_MIN_ROWS:
        return False
    if min(call.p0 // call.cr, call.n) < 8 * K:
        return False
    return True


def quant(vals, pct):
    if not vals:
        return None
    s = sorted(vals)
    pos = (len(s) - 1) * pct / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def fmt_q(vals):
    if not vals:
        return "n/a"
    return "[%s %s %s %s %s %s]" % (
        ("%g" % min(vals)), ("%g" % quant(vals, 10)),
        ("%g" % quant(vals, 50)), ("%g" % quant(vals, 90)),
        ("%g" % quant(vals, 99)), ("%g" % max(vals)))


def fmt_sizes(counter):
    if not counter:
        return "none"
    items = sorted(counter.items())
    top = sorted(items, key=lambda kv: (-kv[1], kv[0]))[:4]
    return "n=%d min=%d max=%d top=%s" % (
        sum(counter.values()), items[0][0], items[-1][0],
        ",".join("%d:%d" % kv for kv in top))


def analyze(step, distributed, weight=1.0, pingpong=True, verbose=True):
    agg = Counter()
    reasons = Counter()
    chunk_sizes = {"orig": Counter(), "a63": Counter(), "guard": Counter()}
    acc_o_chunks, acc_n_chunks = [], []
    acc_ratios, acc_min_rank, acc_deltas, acc_chunks, acc_saved = [], [], [], [], []
    a63_min_deltas = []
    tiny_runs = Counter()
    for call in calls(step, distributed, pingpong):
        call.scatter_weight = weight
        agg["calls"] += 1
        cap_old = index_chunk_rows(call.n, False, call.cr)
        sizes_orig = plan_sizes(call, cap_old)
        old_scores, new_scores = scores_for(call)
        d = guard(call)
        if call.layer in HALF_LAYERS:
            cap_new = replay_chunk_rows(call.n)
            sizes_new = plan_sizes(call, cap_new)
            admit = a63_admit(call, cap_old, cap_new, sizes_orig, sizes_new)
        else:
            sizes_new, admit = [], False
        o_l = OLD_PER_CHUNK * len(sizes_orig)
        n_l = NEW_PER_CHUNK * len(sizes_new) if sizes_new else 0
        for tag, use in (("orig", False), ("a63", admit), ("guard", d.use_replay)):
            sizes = sizes_new if use else sizes_orig
            launches = (NEW_PER_CHUNK if use else OLD_PER_CHUNK) * len(sizes)
            agg[tag + "_launch"] += launches
            agg[tag + "_chunks"] += len(sizes)
            agg[tag + "_scores"] += new_scores if use else old_scores
            if use:
                agg[tag + "_calls"] += 1
                agg[tag + "_before"] += o_l
                agg[tag + "_after"] += n_l
        if call.layer not in HALF_LAYERS:
            continue
        agg["half_rows"] += call.rows
        agg["half_orig_launch"] += o_l
        agg["half_a63_launch"] += (NEW_PER_CHUNK * len(sizes_new)) if admit else o_l
        agg["half_guard_launch"] += (NEW_PER_CHUNK * len(sizes_new)) if d.use_replay else o_l
        agg["half_calls"] += 1
        if call.distributed:
            agg["half_distributed"] += 1
        for tag, sizes in (("orig", sizes_orig),
                           ("a63", sizes_new if admit else sizes_orig),
                           ("guard", sizes_new if d.use_replay else sizes_orig)):
            chunk_sizes[tag].update(sizes)
        if admit:
            agg["a63_eligible"] += 1
            agg["a63_saved"] += d.sum_row_delta
            agg["a63_byte_regress"] += d.min_row_delta <= 0
            agg["a63_launch_fail"] += o_l < LAUNCH_GATE * n_l
            if d.min_row_delta <= 0 or o_l < LAUNCH_GATE * n_l:
                agg["a63_percall_fail"] += 1
            a63_min_deltas.append(d.min_row_delta)
        if d.use_replay:
            agg["guard_accept"] += 1
            agg["guard_rows"] += call.rows
            agg["guard_before"] += o_l
            agg["guard_after"] += n_l
            agg["guard_saved"] += d.sum_row_delta
            acc_o_chunks.append(len(sizes_orig))
            acc_n_chunks.append(len(sizes_new))
            acc_ratios.append(o_l / n_l if n_l else 0.0)
            acc_min_rank.append(d.min_rank_launch_ratio)
            acc_deltas.append(d.min_row_delta)
            acc_chunks.append(call.rows)
            acc_saved.append(d.sum_row_delta)
            tiny_runs["accepted_rows_min"] = min(
                tiny_runs.get("accepted_rows_min", 1 << 30), call.rows)
            tiny_runs["accepted_rows_max"] = max(
                tiny_runs.get("accepted_rows_max", 0), call.rows)
            tiny_runs["accepted_n_min"] = min(
                tiny_runs.get("accepted_n_min", 1 << 30), call.n)
            tiny_runs["accepted_n_max"] = max(
                tiny_runs.get("accepted_n_max", 0), call.n)
        else:
            for reason in d.reasons:
                reasons[reason.split(":")[0]] += 1
        if call.rows < 256:
            tiny_runs["half_rows_lt256"] += 1
            if d.use_replay:
                tiny_runs["half_rows_lt256_accept"] += 1
        if call.rows < V2_MIN_ROWS:
            tiny_runs["half_rows_lt9"] += 1
            if d.use_replay:
                tiny_runs["half_rows_lt9_accept"] += 1
    if verbose:
        print("step %-5d distributed %-5s weight %.2f pingpong %-5s"
              % (step, distributed, weight, pingpong))
        print("  calls %d  half %d (dist %d)  a63-elig %d  guard-accept %d"
              % (agg["calls"], agg["half_calls"], agg["half_distributed"],
                 agg["a63_eligible"], agg["guard_accept"]))
        print("  dense launches orig %d  a63 %d  guard %d" %
              (agg["orig_launch"], agg["a63_launch"], agg["guard_launch"]))
        print("  half launches  orig %d  a63 %d  guard %d"
              % (agg["half_orig_launch"], agg["half_a63_launch"],
                 agg["half_guard_launch"]))
        print("  score slots orig %d  a63 %d  guard %d"
              % (agg["orig_scores"], agg["a63_scores"], agg["guard_scores"]))
        print("  saved bytes (corrected) a63 %d  guard %d  accepted rows %d/%d (%.1f%%)"
              % (agg["a63_saved"], agg["guard_saved"], agg["guard_rows"],
                 agg["half_rows"],
                 100.0 * agg["guard_rows"] / max(1, agg["half_rows"])))
        print("  a63 per-call regressions: bytes<=0 %d  launch<4x %d  either %d"
              % (agg["a63_byte_regress"], agg["a63_launch_fail"],
                 agg["a63_percall_fail"]))
        print("  a63 launch gate all eligible %d/%d=%.3f  guard %d/%d=%.3f"
              % (agg["a63_before"], agg["a63_after"],
                 agg["a63_before"] / max(1, agg["a63_after"]),
                 agg["guard_before"], agg["guard_after"],
                 agg["guard_before"] / max(1, agg["guard_after"])))
        print("  guard fallback reasons %s" % (dict(reasons) or "none"))
        print("  resolved chunk sizes: orig %s" % fmt_sizes(chunk_sizes["orig"]))
        print("                        a63 %s" % fmt_sizes(chunk_sizes["a63"]))
        print("                       guard %s" % fmt_sizes(chunk_sizes["guard"]))
        print("  accepted per-call: old_chunks %s new_chunks %s"
              % (fmt_q(acc_o_chunks), fmt_q(acc_n_chunks)))
        print("  accepted per-call: launch_ratio %s min_rank_ratio %s strict4x %d"
              % (fmt_q(acc_ratios), fmt_q(acc_min_rank),
                 sum(r >= LAUNCH_GATE for r in acc_min_rank)))
        print("  accepted per-call: min_row_delta %s row_ops %s"
              % (fmt_q(acc_deltas), fmt_q(acc_chunks)))
        print("  accepted per-call: saved_call %s  a63_min_row_delta %s"
              % (fmt_q(acc_saved), fmt_q(a63_min_deltas)))
        vals = []
        for key in ("accepted_rows_min", "accepted_rows_max",
                    "accepted_n_min", "accepted_n_max",
                    "half_rows_lt256", "half_rows_lt256_accept",
                    "half_rows_lt9", "half_rows_lt9_accept"):
            if key in tiny_runs:
                vals.append("%s=%d" % (key, tiny_runs[key]))
        if vals:
            print("  accepted bounds/tiny: %s" % " ".join(vals))
        print()
    return agg, reasons, chunk_sizes, {
        "acc_o_chunks": acc_o_chunks, "acc_n_chunks": acc_n_chunks,
        "acc_ratios": acc_ratios, "acc_min_rank": acc_min_rank,
        "acc_deltas": acc_deltas, "acc_saved": acc_saved,
        "a63_min_deltas": a63_min_deltas, "tiny": tiny_runs,
    }


def tail_report(step, distributed=True):
    runs = step_runs(step)
    last_lane = runs[-1]
    last_half = None
    for c in calls(step, distributed):
        if c.layer in HALF_LAYERS:
            last_half = c
    d = guard(last_half)
    cap_old = index_chunk_rows(last_half.n, False, last_half.cr)
    cap_new = replay_chunk_rows(last_half.n)
    sizes_orig = plan_sizes(last_half, cap_old)
    sizes_new = plan_sizes(last_half, cap_new)
    admit = a63_admit(last_half, cap_old, cap_new, sizes_orig, sizes_new)
    print("tail step %-5d runs %-4d last_lane p0=%d rows=%d  last half call "
          "layer=%d n=%d dist=%s guard=%s a63=%s old_launch=%d new_launch=%d "
          "delta=%d reasons=%s"
          % (step, len(runs), last_lane[0], last_lane[1], last_half.layer,
             last_half.n, last_half.distributed, d.use_replay, admit,
             OLD_PER_CHUNK * len(sizes_orig), NEW_PER_CHUNK * len(sizes_new),
             d.sum_row_delta, "; ".join(d.reasons) or "none"))
    exact = [(p0, r) for p0, r, _ in runs]
    naive = naive_step_runs(step)
    same = exact == naive
    print("  schedule exact vs c06 naive: %s  exact_lanes=%d naive_lanes=%d"
          % ("same" if same else "DIFFER", len(exact), len(naive)))
    if not same:
        small = [r for _, r in exact if r < 256]
        print("  exact small-lane rows (<256): count=%d min=%d max=%d  "
              "exact rows min/max %d/%d  naive min/max %d/%d"
              % (len(small), min(small) if small else 0,
                 max(small) if small else 0,
                 min(r for _, r in exact), max(r for _, r in exact),
                 min(r for _, r in naive) if naive else 0,
                 max(r for _, r in naive) if naive else 0))


def breakeven(weight, cr=2, **kw):
    """Smallest n with monotone worst-row delta > 0 (span 1, >=513 blocks)."""
    lo, hi = 1, 1 << 20
    while lo < hi:
        mid = (lo + hi) // 2
        if mid >= 8 * K + 1 and worst_row_delta(mid, weight, cr, **kw) > 0:
            hi = mid
        else:
            lo = mid + 1
    return lo


def error_sensitivity():
    print("error-path sensitivity (model, no device):")
    for eff in (65536, 204823):
        # Old shortlist fallback reads stored logits up to 4 cutoff passes + scatter.
        old_rescan = 5 * eff * 4
        print("  eff %d: old fallback dense-logit reads <= %d B/row; "
              "new peak pass rejects in pass 1 and has no dense rescan"
              % (eff, old_rescan))
    print("  reachable nan/inf/-inf or head-group nonfinite: peak pass sticky "
          "reject in both; bad page: peak tile locate reject; unreachable poison "
          "masked without reject; error words never published.")


def main():
    assert __debug__, "run with checks enabled"
    assert N == 409647 and owners(47) == [16, 16, 15]
    assert owners(4096) == [1366, 1365, 1365]
    assert shortlist_selection(9, 65536) and shortlist_selection(2, 40961)
    print("== full input N=%d, exact solo-prefill schedule ==" % N)
    for step in STEPS:
        tail_report(step, True)
    print()
    results = {}
    for step in STEPS:
        results[step] = analyze(step, True, 1.0)[0]
    assert (results[8192]["orig_launch"], results[8192]["a63_launch"],
            results[8192]["guard_launch"]) == (21462, 12906, 15795)
    assert (results[8192]["orig_scores"], results[8192]["a63_scores"]) == (
        218839807308, 107679226017)
    assert (results[8192]["a63_before"], results[8192]["a63_after"]) == (
        11232, 2676)
    assert (results[4096]["a63_before"], results[4096]["a63_after"]) == (
        12033, 4968)
    assert results[8192]["guard_accept"] == 111
    print("== distributed off (3 replicas) ==")
    analyze(8192, False, 1.0)
    print("== scatter-weight sweep, step 8192 distributed ==")
    for w in (1.0, 1.25, 1.5, 2.0, 3.0, 4.0):
        agg, reasons, _, stats = analyze(8192, True, w, verbose=False)
        print("  w=%-4.2f accept %-3d (strict4x %-3d) a63 %-3d guard_saved %-12d "
              "a63_byte_regress %-3d a63_launch_fail %-3d"
              % (w, agg["guard_accept"],
                 sum(r >= LAUNCH_GATE for r in stats["acc_min_rank"]),
                 agg["a63_eligible"], agg["guard_saved"],
                 agg["a63_byte_regress"], agg["a63_launch_fail"]))
    print("  worst-row break-even (span1,>=513 blocks):")
    for w in (1.0, 1.25, 1.5, 2.0, 3.0, 4.0):
        print("    w=%.2f -> n=%d groups" % (w, breakeven(w)))
    print("  sensitivity w=1: table_write=False -> n=%d; id_reads=False -> n=%d"
          % (breakeven(1.0, table_write=False),
             breakeven(1.0, id_reads=False)))
    print("  corrected worst-row delta at n=65536: %d B/row; n=131072: %d B/row"
          % (worst_row_delta(65536), worst_row_delta(131072)))
    print()
    error_sensitivity()


if __name__ == "__main__":
    main()
