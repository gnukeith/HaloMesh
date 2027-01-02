#!/usr/bin/env python3
"""Validate telemetry JSONL frames and aggregate protocol invariants.

Usage: validate_frames.py FRAMES.jsonl
"""
import collections
import json
import sys


def main(path: str) -> int:
    errors = []
    events = collections.Counter()
    groups = collections.OrderedDict()
    lines = [l for l in open(path, "rb").read().split(b"\n") if l.strip()]
    if not lines:
        print("no frames", file=sys.stderr)
        return 1
    for lineno, raw in enumerate(lines, 1):
        try:
            obj = json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"line {lineno}: invalid JSON: {exc}")
            continue
        if not isinstance(obj, dict):
            errors.append(f"line {lineno}: not a JSON object")
            continue
        if obj.get("schema") != "halomesh.spec_telemetry.v1":
            errors.append(f"line {lineno}: bad schema {obj.get('schema')!r}")
        if obj.get("rank") != 0:
            errors.append(f"line {lineno}: rank != 0")
        run = obj.get("run")
        if not (isinstance(run, str) and len(run) == 16 and
                all(c in "0123456789abcdef" for c in run)):
            errors.append(f"line {lineno}: bad run {run!r}")
        ev = obj.get("event")
        events[ev] += 1
        if ev not in ("step", "periodic", "drain", "aggregate_detail", "aggregate_end"):
            errors.append(f"line {lineno}: unexpected event {ev!r}")
            continue
        # Ledger fields exist on step/summary/end frames.
        if "records_attempted" in obj:
            att = obj.get("records_attempted")
            wr = obj.get("records_written")
            fr = obj.get("frames_dropped")
            wf = obj.get("write_failures")
            if None not in (att, wr, fr, wf) and att != wr + fr + wf:
                errors.append(f"line {lineno}: record ledger {wr}+{fr}+{wf} != {att}")
            ba = obj.get("bytes_attempted")
            bw = obj.get("bytes_written")
            bd = obj.get("bytes_dropped")
            if None not in (ba, bw, bd) and ba != bw + bd:
                errors.append(f"line {lineno}: byte ledger {bw}+{bd} != {ba}")
            pm = obj.get("partial_messages")
            if pm is not None and wf is not None and pm > wf:
                errors.append(f"line {lineno}: partial_messages {pm} > write_failures {wf}")
        for census in ("invalid", "unverified", "split"):
            if census in obj and not isinstance(obj[census], dict):
                errors.append(f"line {lineno}: {census} is not an object")
            if census in obj and isinstance(obj[census], dict):
                for k, v in obj[census].items():
                    if not isinstance(v, int) or v < 0:
                        errors.append(f"line {lineno}: {census}.{k} not uint: {v!r}")
        if ev == "step":
            if not isinstance(obj.get("slots"), list):
                errors.append(f"line {lineno}: step slots not a list")
            if obj.get("ok") not in (True, False):
                errors.append(f"line {lineno}: step ok not bool")
        else:
            agg_id = obj.get("aggregate_id")
            if not isinstance(agg_id, int) or agg_id < 1:
                errors.append(f"line {lineno}: bad aggregate_id {agg_id!r}")
                continue
            key = (run, agg_id)
            groups.setdefault(key, []).append((lineno, obj))
    for (run, agg_id), frames in groups.items():
        summary = [o for _, o in frames if o["event"] in ("periodic", "drain")]
        details = [o for _, o in frames if o["event"] == "aggregate_detail"]
        ends = [o for _, o in frames if o["event"] == "aggregate_end"]
        if len(summary) > 1 or len(ends) > 1:
            errors.append(f"{run}/{agg_id}: duplicate summary/end ({len(summary)},{len(ends)})")
        # Relative order: summary (0) <= details (1) <= end (2).
        rank = {"drain": 0, "periodic": 0, "aggregate_detail": 1, "aggregate_end": 2}
        seq = [rank[o["event"]] for _, o in frames]
        if seq != sorted(seq):
            errors.append(f"{run}/{agg_id}: frame order not summary<details<end")
        prev_idx = -1
        detail_chunks = None
        if summary:
            dc = summary[0].get("detail_chunks")
            if not isinstance(dc, int) or dc < 0:
                errors.append(f"{run}/{agg_id}: bad summary detail_chunks {dc!r}")
            else:
                detail_chunks = dc
            overflow = summary[0].get("aggregate_overflow")
            if overflow == 1:
                if summary[0].get("detail_dropped") is not None:
                    errors.append(f"{run}/{agg_id}: split summary detail_dropped must be null")
            elif overflow == 0:
                if summary[0].get("detail_dropped") != 0:
                    errors.append(f"{run}/{agg_id}: inline summary detail_dropped must be 0")
                if detail_chunks != 0 or details or ends:
                    errors.append(f"{run}/{agg_id}: inline aggregate has split frames")
            else:
                errors.append(f"{run}/{agg_id}: bad aggregate_overflow {overflow!r}")
            if summary[0]["event"] == "drain":
                if "complete" not in summary[0]:
                    errors.append(f"{run}/{agg_id}: drain summary lacks complete")
            else:
                if "complete" in summary[0]:
                    errors.append(f"{run}/{agg_id}: periodic summary has complete")
        for d in details:
            idx = d.get("detail_index")
            total = d.get("detail_total")
            if not isinstance(idx, int) or not isinstance(total, int) or idx < 0 or total <= 0:
                errors.append(f"{run}/{agg_id}: bad detail index/total {idx}/{total}")
                continue
            if idx >= total:
                errors.append(f"{run}/{agg_id}: detail_index {idx} >= detail_total {total}")
            if idx <= prev_idx:
                errors.append(f"{run}/{agg_id}: detail indices not strictly increasing")
            prev_idx = idx
            if detail_chunks is not None and total != detail_chunks:
                errors.append(f"{run}/{agg_id}: detail_total {total} != detail_chunks {detail_chunks}")
            if d.get("kind") not in ("by_S", "slot", "generation"):
                errors.append(f"{run}/{agg_id}: bad detail kind {d.get('kind')!r}")
            if not isinstance(d.get("value"), dict):
                errors.append(f"{run}/{agg_id}: detail value not object")
        if ends:
            e = ends[0]
            dc = e.get("detail_chunks")
            sent = e.get("detail_sent")
            dropped = e.get("detail_dropped")
            sw = e.get("summary_written")
            if not all(isinstance(x, int) and x >= 0 for x in (dc, sent, dropped)):
                errors.append(f"{run}/{agg_id}: bad end counts dc={dc} sent={sent} drop={dropped}")
            else:
                if sent + dropped != dc:
                    errors.append(f"{run}/{agg_id}: detail_sent+detail_dropped != detail_chunks")
                if sent != len(details):
                    errors.append(f"{run}/{agg_id}: detail_sent {sent} != captured details {len(details)}")
                if detail_chunks is not None and dc != detail_chunks:
                    errors.append(f"{run}/{agg_id}: end detail_chunks {dc} != summary {detail_chunks}")
            if not isinstance(sw, bool):
                errors.append(f"{run}/{agg_id}: summary_written not bool")
            elif sw != bool(summary):
                errors.append(f"{run}/{agg_id}: summary_written {sw} != captured summary {bool(summary)}")
    print(f"frames={len(lines)} groups={len(groups)} events={dict(events)}")
    for e in errors[:25]:
        print(f"ERROR: {e}")
    if errors:
        print(f"validation_errors={len(errors)}", file=sys.stderr)
        return 1
    print("validation_errors=0")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: validate_frames.py FRAMES.jsonl", file=sys.stderr)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
