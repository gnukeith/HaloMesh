#!/usr/bin/env python3
"""Independent D112 v1 frame reconstruction and lossless-format checks.

Usage:
  reconstruct_check.py STREAM.jsonl [...]
  reconstruct_check.py --compare BASE.jsonl ALT.jsonl
"""
import decimal
import json
import sys

D = decimal.Decimal
MAX_U64 = (1 << 64) - 1
BUCKETS = [
    ("1", lambda s: s <= 1),
    ("2", lambda s: s == 2),
    ("3-4", lambda s: 3 <= s <= 4),
    ("5-8", lambda s: 5 <= s <= 8),
    ("9+", lambda s: s >= 9),
]
GROUP_INT = [
    "steps", "decode_streams", "spec_streams", "plain_streams", "failed_streams",
    "failed_steps", "proposed", "reached", "accepted", "committed", "verify_rows",
    "wasted", "all_accepted", "rejected", "truncated", "plain", "cancelled",
]
GROUP_MS = ["draft_ms", "draft_gen_ms", "verify_ms", "rollback_ms", "wall_ms"]
GROUP_DBL = GROUP_MS + ["committed_per_ms"]
GROUP_ALL = set(GROUP_INT + GROUP_DBL)
SUMMARY_INT = set(GROUP_INT)
DETAIL_KINDS = {"by_S", "slot", "generation"}


def sat_add(a, b):
    return min(MAX_U64, a + b)


def dec(x):
    return D(x) if not isinstance(x, float) else D(str(x))


def ns6(x):
    d = dec(x) * 1000000
    n = int(d)
    assert d == n, f"value {x!r} has more than 6 decimal places"
    return n


def load_lines(path, enforce_bound=True):
    raw = open(path, "rb").read()
    assert raw.endswith(b"\n") or b"\n" not in raw
    lines = raw.split(b"\n")
    assert lines and lines[-1] == b""
    lines = lines[:-1]
    assert lines, "empty stream"
    for i, line in enumerate(lines, 1):
        if enforce_bound:
            assert len(line) + 1 <= 4096, f"{path}: line {i} = {len(line)+1} > 4096"
        assert b"\n" not in line
        obj = json.loads(line, parse_float=D)
        assert isinstance(obj, dict), f"{path}: line {i} not object"
        assert obj.get("schema") == "halomesh.spec_telemetry.v1"
        assert obj.get("rank") == 0
        run = obj.get("run")
        assert isinstance(run, str) and len(run) == 16 and all(
            c in "0123456789abcdef" for c in run)
        assert obj.get("event") in (
            "step", "periodic", "drain", "aggregate_detail", "aggregate_end")
    return lines, [json.loads(l, parse_float=D) for l in lines]


def group_check(value, where):
    assert isinstance(value, dict), f"{where}: value not object"
    assert set(value.keys()) == GROUP_ALL, f"{where}: keys differ {set(value.keys())^GROUP_ALL}"
    for k in GROUP_INT:
        assert isinstance(value[k], int) and 0 <= value[k] <= MAX_U64, (where, k, value[k])
    for k in GROUP_DBL:
        assert isinstance(value[k], (int, D, float)), (where, k, type(value[k]))


def reconstruct_from_details(details):
    by_s = {}
    for d in details:
        if d["kind"] == "by_S":
            s = int(d["key"])
            assert s not in by_s, f"duplicate by_S key {s}"
            group_check(d["value"], f"by_S[{s}]")
            by_s[s] = d["value"]
    rec_int = {b: {f: 0 for f in GROUP_INT} for b, _ in BUCKETS}
    rec_ns = {b: {f: 0 for f in GROUP_MS} for b, _ in BUCKETS}
    for s, v in by_s.items():
        matched = False
        for b, cond in BUCKETS:
            if cond(s):
                matched = True
                for f in GROUP_INT:
                    rec_int[b][f] = sat_add(rec_int[b][f], v[f])
                for f in GROUP_MS:
                    rec_ns[b][f] = sat_add(rec_ns[b][f], ns6(v[f]))
        assert matched, f"slot {s} not in any v1 bucket"
    return by_s, rec_int, rec_ns


def check_bucket_reconstruction(summary, rec_int, rec_ns, allow_missing_buckets=False):
    buckets = summary.get("buckets")
    assert isinstance(buckets, dict), "summary missing buckets object"
    if allow_missing_buckets and not buckets:
        return False
    assert list(buckets.keys()) == [b for b, _ in BUCKETS], list(buckets.keys())
    for b, _ in BUCKETS:
        bv = buckets[b]
        group_check(bv, f"bucket[{b}]")
        for f in GROUP_INT:
            assert bv[f] == rec_int[b][f], (b, f, bv[f], rec_int[b][f])
        for f in GROUP_MS:
            assert ns6(bv[f]) == rec_ns[b][f], (b, f, bv[f], rec_ns[b][f])
        committed = rec_int[b]["committed"]
        wall_ns = rec_ns[b]["wall_ms"]
        want_rate = 0.0 if wall_ns == 0 else float(committed) / (wall_ns / 1000000.0)
        want_q = D(f"{want_rate:.6f}")
        assert abs(dec(bv["committed_per_ms"]) - want_q) <= D("0.000001"), (
            b, bv["committed_per_ms"], want_q)
    return True


def check_outcome(name, lines, objs):
    events = {}
    for o in objs:
        events[o["event"]] = events.get(o["event"], 0) + 1
    assert events.get("aggregate_end") == 1, (name, events)
    summary = next((o for o in objs if o["event"] in ("periodic", "drain")), None)
    details = [o for o in objs if o["event"] == "aggregate_detail"]
    end = next(o for o in objs if o["event"] == "aggregate_end")
    assert end["detail_chunks"] == len(details) == end["detail_sent"] + end["detail_dropped"]
    assert end["detail_sent"] == len(details)
    assert end["detail_dropped"] == 0
    prev_idx = -1
    for i, d in enumerate(details):
        assert d["detail_index"] == i, (name, i, d["detail_index"])
        assert d["detail_total"] == len(details)
        assert d["kind"] in DETAIL_KINDS, (name, d["kind"])
        assert isinstance(d["detail_total"], int) and d["detail_total"] > 0
        assert d["detail_index"] < d["detail_total"]
        assert d["detail_index"] > prev_idx
        prev_idx = d["detail_index"]
        assert isinstance(d["value"], dict)
        assert d["aggregate_id"] == end["aggregate_id"] and d["run"] == end["run"]
    if summary is None:
        assert end["summary_written"] is False
        assert end["event"] == "aggregate_end"
        for d in details:
            if d["kind"] == "by_S":
                group_check(d["value"], f"failure by_S[{d['key']}]")
        by_s, rec_int, rec_ns = reconstruct_from_details(details)
        assert by_s, "failure stream lost its by_S detail rows"
        total_steps = 0
        for b, _ in BUCKETS:
            total_steps = sat_add(total_steps, rec_int[b]["steps"])
        print(f"{name}: explicit summary failure stream OK; max_frame={max(len(l)+1 for l in lines)} "
              f"details={len(details)} reconstructed_steps={total_steps} "
              f"by_S_rows={len(by_s)} summary_written=false")
        return False
    assert end["summary_written"] is True
    assert summary["event"] in ("drain", "periodic")
    assert summary["aggregate_overflow"] == 1
    assert summary["detail_dropped"] is None
    assert summary["detail_chunks"] == len(details)
    if summary["event"] == "drain":
        assert summary["complete"] is True
    else:
        assert "complete" not in summary
    # v1 bucket names/metadata/units and exact detail-based reconstruction.
    by_s, rec_int, rec_ns = reconstruct_from_details(details)
    check_bucket_reconstruction(summary, rec_int, rec_ns)
    # Totals must equal the saturated sum across all v1 buckets.
    for f in GROUP_INT:
        total = 0
        for b, _ in BUCKETS:
            total = sat_add(total, rec_int[b][f])
        assert summary[f] == total, (name, f, summary[f], total)
    # Compact delivery summary and full-name terminator must agree.
    sd = summary["delivery"]
    ed = end["delivery"]
    assert sd["a"] == ed["accepted"] and sd["r"] == ed["refused"]
    assert sd["s"] == ed["suppressed"] and sd["u"] == ed["unattempted"]
    assert sd["n"] == ed["streams"] and sd["i"] == ed["incomplete_streams"]
    assert sd["ok"] == ed["ok"] == (ed["refused"] == 0 and ed["suppressed"] == 0 and
                                    ed["unattempted"] == 0)
    if "cb" in summary:
        assert "callback_ms" not in summary
        assert summary["phase_scope"] == "batch_nonadd;no_cb"
        assert end["phase_scope"] == (
            "shared_batch_non_additive;verify_excludes_client_callback")
        assert dec(summary["cb"]) == dec(end["callback_ms"])
    else:
        assert dec(summary["callback_ms"]) == dec(end["callback_ms"])
        assert summary["phase_scope"] == (
            "shared_batch_non_additive;verify_excludes_client_callback")
    summary_bytes = len(lines[0]) + 1
    max_frame = max(len(l) + 1 for l in lines)
    print(f"{name}: OK frames={len(lines)} summary_bytes={summary_bytes} "
          f"max_frame={max_frame} details={len(details)} by_S_rows={len(by_s)} "
          f"buckets_exact=true totals_exact=true delivery_match=true")
    return True


def check_stream(path):
    lines, objs = load_lines(path)
    return check_outcome(path, lines, objs)


def compare_lossless(base_path, alt_path):
    bl, bo = load_lines(base_path, enforce_bound=False)
    al, ao = load_lines(alt_path)
    assert len(bo) == len(ao) and len(bo) >= 2
    assert bo[0] == ao[0], "summary JSON values differ between base and alternative"
    assert bo[1:-1] == ao[1:-1], "detail frames differ between base and alternative"
    eb, ea = bo[-1], ao[-1]
    diffs = {k: (eb.get(k), ea.get(k)) for k in eb.keys() | ea.keys() if eb.get(k) != ea.get(k)}
    assert set(diffs.keys()) <= {"bytes_attempted", "bytes_written"}, diffs
    assert eb["bytes_attempted"] - ea["bytes_attempted"] == len(bl[0]) - len(al[0])
    assert eb["bytes_written"] - ea["bytes_written"] == len(bl[0]) - len(al[0])
    assert len(al[0]) + 1 <= 4096
    print(f"compare: summary JSON deep-equal; all details equal; "
          f"bytes={'%d -> %d' % (len(bl[0])+1, len(al[0])+1)}; only health byte ledger changed")


def main(argv):
    if len(argv) >= 2 and argv[1] == "--compare":
        if len(argv) != 4:
            print(__doc__, file=sys.stderr)
            return 2
        compare_lossless(argv[2], argv[3])
        return 0
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    for path in argv[1:]:
        check_stream(path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
