#!/usr/bin/env python3
"""Validate telemetry JSONL frames and aggregate protocol invariants.

Repaired consumer (mf3). Every d90 validation is retained; the 4096-byte
split-frame gate is enforced unchanged. Added, fail-closed checks cover:
missing terminator, missing summary, committed-vs-delivered accounting,
missing or duplicate slot/generation identities, overflow disclosure, chunk
regrouping, and invalid or truncated histories.

Severity model
  ERROR  structural impossibility or undisclosed defect: the history must not be used
  LOSS   frames or aggregates are missing/dropped: the history is incomplete
  GAP    cannot be proven from the frames alone (reported, never silently passed)
Exit status is 1 on any ERROR, and on any LOSS unless --allow-loss is given.

Usage: validate_frames_v2.py FRAMES.jsonl [--final-snapshot SNAPSHOT.json]
                                     [--allow-loss] [--json REPORT.json]
"""
import argparse
import collections
import json
import sys

SCHEMA = "halomesh.spec_telemetry.v1"
FINAL_SCHEMA = "halomesh.spec_telemetry.final.v1"
MAX_SPLIT_FRAME = 4096        # unchanged framing gate for every split piece
MAX_INLINE_AGGREGATE = 12288  # inline aggregate bound
MAX_RECORD = 65536            # line buffer bound for any single frame
MAX_SLOTS = 256
MAX_SLOT_GENS = 256
MAX_K = 16
EVENTS = ("step", "periodic", "drain", "aggregate_detail", "aggregate_end")
SUMMARIES = ("periodic", "drain")
COMPLETED = ("plain", "all_accepted", "rejected", "truncated")
UNPROVEN = (
    "tail truncation: nothing in the frames discloses a frame lost after the last "
    "captured one; only out-of-band evidence (--final-snapshot) closes it",
    "the last frame's own write outcome is absent from every frame, because each "
    "ledger snapshot is taken before that frame is written",
    "frames carry no integrity tag: a mutated frame is detectable only through the "
    "byte/record ledger, never through its content",
    "delivery.accepted means 'client callback returned 0', not 'client received the "
    "token'; client receipt is out of band",
    "committed counts come from producer counters only; no independent target logit, "
    "activation, RNG or per-token client tape exists in this packet",
    "an emission the producer never attempted cannot be distinguished from one that "
    "was attempted and lost, except through the attempted/written counters",
)

TOTALS = ("steps", "decode_steps", "decode_streams", "spec_streams", "plain_streams",
          "failed_streams", "cancelled", "failed_steps", "proposed", "reached",
          "accepted", "committed", "verify_rows", "wasted", "all_accepted",
          "rejected", "truncated", "plain")
LEDGER = ("records_attempted", "records_written", "frames_dropped", "write_failures",
          "bytes_attempted", "bytes_written", "bytes_dropped", "partial_messages")
DELIVERY = ("accepted", "refused", "suppressed", "unattempted")
RECORD_DELIVERY = tuple("delivered_" + k for k in DELIVERY)
HEALTH_FRAMES = ("step", "periodic", "drain", "aggregate_end")


def is_uint(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


class Report:
    def __init__(self):
        self.items = []

    def add(self, severity, code, msg):
        self.items.append({"severity": severity, "code": code, "message": msg})

    def error(self, code, msg):
        self.add("ERROR", code, msg)

    def loss(self, code, msg):
        self.add("LOSS", code, msg)

    def gap(self, code, msg):
        self.add("GAP", code, msg)

    def count(self, severity):
        return sum(1 for i in self.items if i["severity"] == severity)


def read_frames(path, rep):
    """Return [(lineno, raw_bytes_without_newline, obj)] preserving write order."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if not raw:
        rep.error("empty", "no frames")
        return []
    lines = raw.split(b"\n")
    ends_with_nl = raw.endswith(b"\n")
    if ends_with_nl:
        lines = lines[:-1]
    frames = []
    for lineno, line in enumerate(lines, 1):
        if not line.strip():
            continue
        if lineno == len(lines) and not ends_with_nl:
            rep.error("truncated_line",
                      f"line {lineno}: final frame has no newline terminator "
                      f"(truncated history, {len(line)} bytes)")
        try:
            obj = json.loads(line)
        except Exception as exc:  # noqa: BLE001
            rep.error("invalid_json", f"line {lineno}: invalid JSON: {exc}")
            continue
        if not isinstance(obj, dict):
            rep.error("not_object", f"line {lineno}: not a JSON object")
            continue
        frames.append((lineno, line, obj))
    if not frames:
        rep.error("empty", "no frames")
    return frames


def frame_size(lineno, raw, rep, obj):
    """Enforce the producer's own framing bounds; a larger frame is not v1."""
    size = len(raw) + 1
    ev = obj.get("event")
    if ev == "step":
        bound, what = MAX_RECORD, "step frame"
    elif ev == "aggregate_detail":
        bound, what = MAX_SPLIT_FRAME, "split detail frame"
    elif ev == "aggregate_end":
        bound, what = MAX_SPLIT_FRAME, "split terminator frame"
    elif ev in SUMMARIES:
        if obj.get("aggregate_overflow") == 1:
            bound, what = MAX_SPLIT_FRAME, "split summary frame"
        else:
            bound, what = MAX_INLINE_AGGREGATE, "inline aggregate frame"
    else:
        return size
    if size > bound:
        rep.error("frame_too_large",
                  f"line {lineno}: {what} is {size} bytes, above the {bound}-byte bound")
    return size


def check_common(lineno, obj, rep):
    if obj.get("schema") != SCHEMA:
        rep.error("bad_schema", f"line {lineno}: bad schema {obj.get('schema')!r}")
    if obj.get("rank") != 0:
        rep.error("bad_rank", f"line {lineno}: rank != 0")
    run = obj.get("run")
    if not (isinstance(run, str) and len(run) == 16 and
            all(c in "0123456789abcdef" for c in run)):
        rep.error("bad_run", f"line {lineno}: bad run {run!r}")
    ev = obj.get("event")
    if ev not in EVENTS:
        rep.error("bad_event", f"line {lineno}: unexpected event {ev!r}")
        return None
    return ev


def check_ledger(lineno, obj, rep):
    """Retained d90 ledger equalities plus presence, drop identity and errno."""
    for key in LEDGER + ("output_failed", "output_errno", "dropped_records"):
        if key not in obj:
            rep.error("ledger_missing", f"line {lineno}: ledger field {key} absent")
            return
    att = obj.get("records_attempted")
    wr = obj.get("records_written")
    fr = obj.get("frames_dropped")
    wf = obj.get("write_failures")
    if None not in (att, wr, fr, wf):
        if att != wr + fr + wf:
            rep.error("record_ledger",
                      f"line {lineno}: record ledger {wr}+{fr}+{wf} != {att}")
        if not is_uint(att) or not is_uint(wr) or not is_uint(fr) or not is_uint(wf):
            rep.error("ledger_type", f"line {lineno}: record ledger field not uint")
        if att < wr:
            rep.error("ledger_impossible", f"line {lineno}: records_written > records_attempted")
    ba = obj.get("bytes_attempted")
    bw = obj.get("bytes_written")
    bd = obj.get("bytes_dropped")
    if None not in (ba, bw, bd) and ba != bw + bd:
        rep.error("byte_ledger", f"line {lineno}: byte ledger {bw}+{bd} != {ba}")
    pm = obj.get("partial_messages")
    if pm is not None and wf is not None and pm > wf:
        rep.error("partial_messages", f"line {lineno}: partial_messages {pm} > write_failures {wf}")
    dr = obj.get("dropped_records")
    if None not in (dr, fr, wf) and dr != fr + wf:
        rep.error("dropped_records",
                  f"line {lineno}: dropped_records {dr} != frames_dropped+write_failures {fr + wf}")
    failed = obj.get("output_failed")
    errno = obj.get("output_errno")
    if isinstance(failed, bool) and is_uint(errno):
        if failed != (errno != 0):
            rep.error("output_errno",
                      f"line {lineno}: output_failed {failed} disagrees with output_errno {errno}")


def check_censuses(lineno, obj, rep):
    for census in ("invalid", "unverified", "split"):
        if census in obj and not isinstance(obj[census], dict):
            rep.error("census_type", f"line {lineno}: {census} is not an object")
        if census in obj and isinstance(obj[census], dict):
            for k, v in obj[census].items():
                if not is_uint(v):
                    rep.error("census_value", f"line {lineno}: {census}.{k} not uint: {v!r}")


def check_positions(lineno, obj, rep):
    arrays = ("proposed_by_pos", "reached_by_pos", "accepted_by_pos", "cond_survival_by_pos")
    lengths = set()
    for name in arrays:
        v = obj.get(name)
        if not isinstance(v, list):
            rep.error("positions", f"line {lineno}: {name} is not a list")
            return
        lengths.add(len(v))
        if len(v) > MAX_K:
            rep.error("positions", f"line {lineno}: {name} has {len(v)} entries, above kMaxK")
    if len(lengths) > 1:
        rep.error("positions", f"line {lineno}: position arrays disagree in length {sorted(lengths)}")
    hist = obj.get("rejection_depth_hist")
    if not isinstance(hist, list) or len(hist) != MAX_K:
        rep.error("depth_hist", f"line {lineno}: rejection_depth_hist is not a {MAX_K}-entry list")
    pos_overflow = obj.get("pos_overflow")
    if not isinstance(pos_overflow, dict) or not all(
            is_uint(pos_overflow.get(k)) for k in ("proposed", "reached", "accepted")):
        rep.error("pos_overflow", f"line {lineno}: pos_overflow malformed")
    else:
        if any(pos_overflow[k] for k in ("proposed", "reached", "accepted")):
            rep.gap("pos_overflow",
                    f"line {lineno}: position arrays are truncated by pos_overflow "
                    f"{pos_overflow}; per-position analysis is incomplete")
    rdo = obj.get("rejection_depth_overflow")
    if not is_uint(rdo):
        rep.error("depth_overflow", f"line {lineno}: rejection_depth_overflow not uint")
    elif rdo:
        rep.gap("depth_overflow",
                f"line {lineno}: rejection depth histogram truncated by {rdo} entries")


def check_step(lineno, obj, rep, run_state):
    recs = obj.get("slots")
    if not isinstance(recs, list):
        rep.error("step_slots", f"line {lineno}: step slots not a list")
        return
    if obj.get("ok") not in (True, False):
        rep.error("step_ok", f"line {lineno}: step ok not bool")
    status = obj.get("status")
    if not isinstance(status, int) or isinstance(status, bool):
        rep.error("step_status", f"line {lineno}: step status not an integer: {status!r}")
    elif (status == 0) != (obj.get("ok") is True):
        rep.error("step_status",
                  f"line {lineno}: ok={obj.get('ok')!r} disagrees with status {status}")
    for key in ("step", "engine_steps", "S", "cancels", "plan_rows", "verify_rows",
                "proposed", "reached", "accepted", "committed", "wasted"):
        if not is_uint(obj.get(key)):
            rep.error("step_field", f"line {lineno}: step {key} not uint: {obj.get(key)!r}")
    seq = obj.get("step")
    if is_uint(seq):
        if run_state["last_step_seq"] is not None and seq <= run_state["last_step_seq"]:
            rep.error("step_order",
                      f"line {lineno}: step {seq} does not follow {run_state['last_step_seq']}")
        run_state["last_step_seq"] = seq

    completed = []
    outcome_counts = collections.Counter()
    for idx, r in enumerate(recs):
        if not isinstance(r, dict):
            rep.error("record_type", f"line {lineno}: record {idx} is not an object")
            continue
        outcome = r.get("outcome")
        if outcome not in COMPLETED + ("cancelled", "failed"):
            rep.error("record_outcome", f"line {lineno}: record {idx} bad outcome {outcome!r}")
            continue
        outcome_counts[outcome] += 1
        if outcome in ("cancelled", "failed"):
            for key in RECORD_DELIVERY + ("reached", "accepted", "committed"):
                if r.get(key) is not None:
                    rep.error("unknown_as_value",
                              f"line {lineno}: record {idx} ({outcome}) reports {key}="
                              f"{r.get(key)!r}; unknown must stay null")
            if r.get("stop") != "unknown":
                rep.error("unknown_as_value",
                          f"line {lineno}: record {idx} ({outcome}) stop={r.get('stop')!r}, want 'unknown'")
            continue
        completed.append(r)
        for key in ("K", "M", "reached", "accepted", "committed", "wasted") + RECORD_DELIVERY:
            if not is_uint(r.get(key)):
                rep.error("record_field",
                          f"line {lineno}: record {idx} {key} not uint: {r.get(key)!r}")
        delivered = sum(r.get(k, 0) for k in RECORD_DELIVERY if is_uint(r.get(k)))
        committed = r.get("committed")
        if is_uint(committed) and is_uint(delivered) and delivered > committed:
            rep.error("delivery_overreport",
                      f"line {lineno}: record {idx} delivered {delivered} tokens but committed "
                      f"only {committed}")
        if is_uint(committed) and is_uint(delivered) and delivered < committed:
            rep.gap("delivery_unattributed",
                    f"line {lineno}: record {idx} committed {committed} but only {delivered} "
                    f"callback outcomes are reported; {committed - delivered} commits are unknown")

    if is_uint(obj.get("S")) and is_uint(obj.get("cancels")) and len(recs) != obj["S"] + obj["cancels"]:
        rep.error("record_count",
                  f"line {lineno}: {len(recs)} records != S {obj['S']} + cancels {obj['cancels']}")

    outcomes = obj.get("outcomes")
    if isinstance(outcomes, dict):
        for name in ("all_accepted", "rejected", "truncated", "plain", "cancelled", "failed"):
            if outcomes.get(name) != outcome_counts.get(name, 0):
                rep.error("outcomes",
                          f"line {lineno}: outcomes.{name} {outcomes.get(name)} != "
                          f"{outcome_counts.get(name, 0)} records")
    else:
        rep.error("outcomes", f"line {lineno}: outcomes is not an object")

    for field, key in (("committed", "committed"), ("proposed", "K"), ("reached", "reached"),
                       ("accepted", "accepted"), ("verify_rows", "M"), ("wasted", "wasted")):
        want = obj.get(field)
        got = sum(r.get(key, 0) for r in completed if is_uint(r.get(key)))
        if is_uint(want) and want != got:
            rep.error("step_sum",
                      f"line {lineno}: step {field} {want} != sum of completed records {got}")

    delivery = obj.get("delivery")
    if not isinstance(delivery, dict):
        rep.error("delivery", f"line {lineno}: step delivery is not an object")
        return
    for key in DELIVERY + ("streams", "incomplete_streams"):
        if not is_uint(delivery.get(key)):
            rep.error("delivery", f"line {lineno}: step delivery.{key} not uint")
            return
    if delivery["streams"] != len(completed):
        rep.error("delivery_streams",
                  f"line {lineno}: delivery.streams {delivery['streams']} != "
                  f"{len(completed)} completed records")
    for key in DELIVERY:
        got = sum(r.get("delivered_" + key, 0) for r in completed if is_uint(r.get("delivered_" + key)))
        if delivery[key] != got:
            rep.error("delivery_sum",
                      f"line {lineno}: delivery.{key} {delivery[key]} != sum of records {got}")
    incomplete = sum(1 for r in completed
                     if sum(r.get("delivered_" + k, 0) for k in ("refused", "suppressed", "unattempted")) > 0)
    if delivery["incomplete_streams"] != incomplete:
        rep.error("delivery_incomplete",
                  f"line {lineno}: delivery.incomplete_streams {delivery['incomplete_streams']} != "
                  f"{incomplete} records with refused/suppressed/unattempted tokens")
    want_ok = (delivery["refused"] == 0 and delivery["suppressed"] == 0
               and delivery["unattempted"] == 0)
    if delivery.get("ok") is not want_ok:
        rep.error("delivery_ok",
                  f"line {lineno}: delivery.ok {delivery.get('ok')!r} disagrees with its counters")
    if not is_uint(obj.get("callback_ms")) and not isinstance(obj.get("callback_ms"), (int, float)):
        rep.error("callback_ms", f"line {lineno}: callback_ms missing or not numeric")


def detail_identity(lineno, obj, rep):
    """Detail key must describe the value it carries; catches regrouped chunks."""
    kind = obj.get("kind")
    key = obj.get("key")
    value = obj.get("value")
    if not isinstance(key, str):
        rep.error("detail_key", f"line {lineno}: detail key is not a string")
        return None
    if kind == "by_S":
        if not key.isdigit() or not (1 <= int(key) <= MAX_SLOTS):
            rep.error("detail_key", f"line {lineno}: by_S key {key!r} out of range")
            return None
        return ("by_S", int(key))
    if kind == "slot":
        if not key.isdigit() or int(key) >= MAX_SLOTS:
            rep.error("detail_key", f"line {lineno}: slot key {key!r} out of range")
            return None
        if not isinstance(value, dict) or value.get("slot") != int(key):
            rep.error("detail_identity",
                      f"line {lineno}: slot detail key {key} != value.slot "
                      f"{value.get('slot') if isinstance(value, dict) else None}")
            return None
        return ("slot", int(key))
    if kind == "generation":
        parts = key.split(":")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            rep.error("detail_key", f"line {lineno}: generation key {key!r} malformed")
            return None
        want = (int(parts[0]), int(parts[1]))
        if not isinstance(value, dict) or (value.get("slot"), value.get("alloc_gen")) != want:
            rep.error("detail_identity",
                      f"line {lineno}: generation detail key {key} != value "
                      f"{(value.get('slot'), value.get('alloc_gen')) if isinstance(value, dict) else None}")
            return None
        if want[0] >= MAX_SLOTS:
            rep.error("detail_key", f"line {lineno}: generation slot {want[0]} out of range")
            return None
        return ("generation", want)
    return None


def check_group(run, agg_id, items, rep, run_state):
    """items: [(lineno, obj)] in file order for one (run, aggregate_id)."""
    summary = [(l, o) for l, o in items if o["event"] in SUMMARIES]
    details = [(l, o) for l, o in items if o["event"] == "aggregate_detail"]
    ends = [(l, o) for l, o in items if o["event"] == "aggregate_end"]
    tag = f"{run}/{agg_id}"
    if len(summary) > 1 or len(ends) > 1:
        rep.error("duplicate_frames",
                  f"{tag}: duplicate summary/end ({len(summary)},{len(ends)})")
    rank = {"drain": 0, "periodic": 0, "aggregate_detail": 1, "aggregate_end": 2}
    seq = [rank[o["event"]] for _, o in items]
    if seq != sorted(seq):
        rep.error("frame_order", f"{tag}: frame order not summary<details<end")

    detail_chunks = None
    overflow = None
    gen_overflow = None
    if summary:
        s_line, s = summary[0]
        dc = s.get("detail_chunks")
        if not is_uint(dc):
            rep.error("detail_chunks", f"{tag}: bad summary detail_chunks {dc!r}")
        else:
            detail_chunks = dc
        overflow = s.get("aggregate_overflow")
        gen_overflow = s.get("generation_overflow")
        if not is_uint(gen_overflow):
            rep.error("generation_overflow", f"{tag}: generation_overflow not uint")
            gen_overflow = None
        elif gen_overflow:
            rep.loss("generation_overflow",
                     f"{tag}: generation table overflowed by {gen_overflow} entries; the "
                     f"per-generation breakdown is incomplete")
        if overflow == 1:
            if s.get("detail_dropped") is not None:
                rep.error("split_summary", f"{tag}: split summary detail_dropped must be null")
            if s.get("by_S") != {} or s.get("slots") != [] or s.get("generations") != []:
                rep.error("split_summary",
                          f"{tag}: split summary must carry empty by_S/slots/generations")
        elif overflow == 0:
            if s.get("detail_dropped") != 0:
                rep.error("inline_summary", f"{tag}: inline summary detail_dropped must be 0")
            if detail_chunks != 0 or details or ends:
                rep.error("inline_summary", f"{tag}: inline aggregate has split frames")
            check_inline_identities(tag, s, rep)
        else:
            rep.error("aggregate_overflow", f"{tag}: bad aggregate_overflow {overflow!r}")
        if s["event"] == "drain":
            if "complete" not in s:
                rep.error("drain_complete", f"{tag}: drain summary lacks complete")
        else:
            if "complete" in s:
                rep.error("periodic_complete", f"{tag}: periodic summary has complete")
        check_totals_monotonic(tag, s, run_state, rep)
    else:
        if ends and ends[0][1].get("summary_written") is False:
            rep.loss("missing_summary",
                     f"{tag}: split aggregate has no summary frame; the terminator discloses "
                     f"summary_written=false")
        else:
            rep.error("missing_summary", f"{tag}: aggregate has no summary frame")

    seen_index = set()
    seen_key = set()
    prev_idx = -1
    totals_seen = set()
    for line, d in details:
        idx = d.get("detail_index")
        total = d.get("detail_total")
        if not is_uint(idx) or not is_uint(total) or total <= 0:
            rep.error("detail_index", f"{tag}: bad detail index/total {idx}/{total}")
            continue
        if idx >= total:
            rep.error("detail_index", f"{tag}: detail_index {idx} >= detail_total {total}")
        if idx <= prev_idx:
            rep.error("detail_order", f"{tag}: detail indices not strictly increasing")
        prev_idx = idx
        if detail_chunks is not None and total != detail_chunks:
            rep.error("detail_total", f"{tag}: detail_total {total} != detail_chunks {detail_chunks}")
        totals_seen.add(total)
        if idx in seen_index:
            rep.error("detail_duplicate", f"{tag}: duplicate detail_index {idx}")
        seen_index.add(idx)
        if d.get("kind") not in ("by_S", "slot", "generation"):
            rep.error("detail_kind", f"{tag}: bad detail kind {d.get('kind')!r}")
            continue
        if not isinstance(d.get("value"), dict):
            rep.error("detail_value", f"{tag}: detail value not object")
            continue
        ident = detail_identity(line, d, rep)
        if ident is not None:
            if ident in seen_key:
                rep.error("detail_duplicate_key", f"{tag}: duplicate {ident[0]} key {ident[1]}")
            seen_key.add(ident)
    if len(totals_seen) > 1:
        rep.error("chunk_regroup",
                  f"{tag}: details disagree on detail_total {sorted(totals_seen)}; chunks were regrouped")

    if ends:
        e_line, e = ends[0]
        dc = e.get("detail_chunks")
        sent = e.get("detail_sent")
        dropped = e.get("detail_dropped")
        sw = e.get("summary_written")
        if not all(is_uint(x) for x in (dc, sent, dropped)):
            rep.error("end_counts", f"{tag}: bad end counts dc={dc} sent={sent} drop={dropped}")
        else:
            if sent + dropped != dc:
                rep.error("end_counts", f"{tag}: detail_sent+detail_dropped != detail_chunks")
            if sent != len(details):
                rep.error("end_counts",
                          f"{tag}: detail_sent {sent} != captured details {len(details)}")
            if detail_chunks is not None and dc != detail_chunks:
                rep.error("end_counts", f"{tag}: end detail_chunks {dc} != summary {detail_chunks}")
            absent = set(range(dc)) - seen_index
            if len(absent) != dropped:
                rep.error("detail_coverage",
                          f"{tag}: {len(absent)} detail indices are absent but the terminator "
                          f"discloses {dropped} dropped chunks; absent {sorted(absent)[:8]}")
            if dropped:
                rep.loss("detail_dropped",
                         f"{tag}: terminator discloses {dropped} dropped detail chunks")
        if not isinstance(sw, bool):
            rep.error("summary_written", f"{tag}: summary_written not bool")
        elif sw != bool(summary):
            rep.error("summary_written",
                      f"{tag}: summary_written {sw} != captured summary {bool(summary)}")
    elif overflow == 1 or details:
        rep.error("missing_terminal",
                  f"{tag}: split aggregate has {len(details)} details but no terminator frame; "
                  f"the aggregate cannot be trusted as complete")
    return summary[0][1] if summary else None, ends[0][1] if ends else None


def check_inline_identities(tag, s, rep):
    by_s = s.get("by_S")
    slots = s.get("slots")
    gens = s.get("generations")
    if not isinstance(by_s, dict) or not isinstance(slots, list) or not isinstance(gens, list):
        rep.error("inline_shape", f"{tag}: inline aggregate by_S/slots/generations malformed")
        return
    if len(slots) > MAX_SLOTS or len(gens) > MAX_SLOT_GENS:
        rep.error("inline_bounds", f"{tag}: inline lists exceed the slot/generation table bounds")
    seen_slots = set()
    for entry in slots:
        if not isinstance(entry, dict) or not is_uint(entry.get("slot")):
            rep.error("inline_slot", f"{tag}: inline slot entry malformed")
            continue
        if entry["slot"] in seen_slots:
            rep.error("duplicate_slot", f"{tag}: duplicate inline slot {entry['slot']}")
        seen_slots.add(entry["slot"])
    seen_gens = set()
    for entry in gens:
        if not isinstance(entry, dict) or not is_uint(entry.get("slot")) or not is_uint(entry.get("alloc_gen")):
            rep.error("inline_generation", f"{tag}: inline generation entry malformed")
            continue
        key = (entry["slot"], entry["alloc_gen"])
        if key in seen_gens:
            rep.error("duplicate_generation", f"{tag}: duplicate inline generation {key}")
        seen_gens.add(key)


def group_keys(items):
    """Slot and generation identities an aggregate exposes, and whether it is whole."""
    summ = [o for _, o in items if o["event"] in SUMMARIES]
    dets = [o for _, o in items if o["event"] == "aggregate_detail"]
    ends = [o for _, o in items if o["event"] == "aggregate_end"]
    if summ and summ[0].get("aggregate_overflow") == 0:
        slots = {e["slot"] for e in summ[0].get("slots", [])
                 if isinstance(e, dict) and is_uint(e.get("slot"))}
        gens = {(e["slot"], e["alloc_gen"]) for e in summ[0].get("generations", [])
                if isinstance(e, dict) and is_uint(e.get("slot")) and is_uint(e.get("alloc_gen"))}
        return slots, gens, True
    slots = {int(o["key"]) for o in dets
             if o.get("kind") == "slot" and isinstance(o.get("key"), str) and o["key"].isdigit()}
    gens = set()
    for o in dets:
        if o.get("kind") != "generation" or not isinstance(o.get("key"), str):
            continue
        parts = o["key"].split(":")
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            gens.add((int(parts[0]), int(parts[1])))
    whole = bool(ends) and ends[0].get("detail_dropped") == 0 and \
        ends[0].get("detail_sent") == len(dets)
    return slots, gens, whole


def check_key_monotonic(run, groups, rep):
    """Slot and generation identities are cumulative: a later aggregate may not
    lose a key an earlier one already reported (catches regrouped chunks)."""
    prev_slots = set()
    prev_gens = set()
    for aid in sorted(groups):
        slots, gens, whole = group_keys(groups[aid])
        if whole:
            if prev_slots - slots:
                rep.error("key_regression",
                          f"{run}/{aid}: slot keys {sorted(prev_slots - slots)[:8]} reported by an "
                          f"earlier aggregate are missing")
            if prev_gens - gens:
                rep.error("key_regression",
                          f"{run}/{aid}: generation keys {sorted(prev_gens - gens)[:8]} reported by "
                          f"an earlier aggregate are missing")
            prev_slots |= slots
            prev_gens |= gens


def check_census_monotonic(lineno, obj, state, rep):
    """Aggregate census and delivery are cumulative; a fall means a stale frame."""
    for census in ("invalid", "unverified", "split"):
        block = obj.get(census)
        if not isinstance(block, dict):
            continue
        for k, v in block.items():
            if not is_uint(v):
                continue
            pk = f"{census}.{k}"
            if pk in state["totals"] and v < state["totals"][pk]:
                rep.error("census_regression",
                          f"line {lineno}: cumulative {pk} fell from {state['totals'][pk]} to {v}")
            state["totals"][pk] = v
    delivery = obj.get("delivery")
    if isinstance(delivery, dict):
        for k in DELIVERY + ("streams", "incomplete_streams"):
            v = delivery.get(k)
            if not is_uint(v):
                continue
            pk = "delivery." + k
            if pk in state["totals"] and v < state["totals"][pk]:
                rep.error("total_regression",
                          f"line {lineno}: cumulative {pk} fell from {state['totals'][pk]} to {v}")
            state["totals"][pk] = v


def check_totals_monotonic(tag, s, run_state, rep):
    prev = run_state["totals"]
    for key in TOTALS:
        v = s.get(key)
        if not is_uint(v):
            rep.error("total_field", f"{tag}: total {key} not uint: {v!r}")
            continue
        if key in prev and v < prev[key]:
            rep.error("total_regression",
                      f"{tag}: cumulative {key} fell from {prev[key]} to {v}")
        prev[key] = v


def check_run(run, frames, rep, snapshot):
    """frames: [(lineno, raw, obj)] for one run, in file order."""
    state = {"last_step_seq": None, "totals": {}, "last_agg_id": None,
             "last_engine_steps": None, "captured": 0, "captured_bytes": 0,
             "reported_missing": False, "reported_bytes": False, "reported_drop": False}
    groups = collections.OrderedDict()
    step_frames = []
    record_slots = set()
    record_gens = set()
    losses = 0

    for lineno, raw, obj in frames:
        ev = obj.get("event")
        size = frame_size(lineno, raw, rep, obj)
        if ev in HEALTH_FRAMES:
            check_ledger(lineno, obj, rep)
            if "records_written" in obj and is_uint(obj["records_written"]):
                if obj["records_written"] < state["captured"]:
                    rep.error("frame_duplication",
                              f"line {lineno}: ledger says {obj['records_written']} frames were "
                              f"written before this one but {state['captured']} were captured")
                elif obj["records_written"] > state["captured"]:
                    missing = obj["records_written"] - state["captured"]
                    losses += 1
                    if not state["reported_missing"]:
                        state["reported_missing"] = True
                        rep.loss("frames_missing",
                                 f"line {lineno}: {missing} frame(s) written before this one never "
                                 f"reached the capture (ledger {obj['records_written']}, captured "
                                 f"{state['captured']})")
            if "bytes_written" in obj and is_uint(obj["bytes_written"]):
                if obj["bytes_written"] < state["captured_bytes"]:
                    rep.error("byte_mismatch",
                              f"line {lineno}: ledger bytes_written {obj['bytes_written']} < "
                              f"captured bytes {state['captured_bytes']}")
                elif obj["bytes_written"] > state["captured_bytes"]:
                    losses += 1
                    if not state["reported_bytes"]:
                        state["reported_bytes"] = True
                        rep.loss("bytes_missing",
                                 f"line {lineno}: {obj['bytes_written'] - state['captured_bytes']} "
                                 f"bytes written before this frame are absent from the capture")
            for key in LEDGER:
                v = obj.get(key)
                if is_uint(v):
                    pk = "ledger." + key
                    if pk in state["totals"] and v < state["totals"][pk]:
                        rep.error("ledger_regression",
                                  f"line {lineno}: cumulative {key} fell from "
                                  f"{state['totals'][pk]} to {v}")
                    state["totals"][pk] = v
            if obj.get("frames_dropped") or obj.get("write_failures"):
                losses += 1
                if not state["reported_drop"]:
                    state["reported_drop"] = True
                    rep.loss("producer_drop",
                             f"line {lineno}: producer discloses frames_dropped="
                             f"{obj.get('frames_dropped')} write_failures={obj.get('write_failures')}")
            if obj.get("output_failed") is True:
                losses += 1
                rep.loss("output_failed", f"line {lineno}: producer reports output_failed")
        check_censuses(lineno, obj, rep)
        if ev in ("step", "periodic", "drain"):
            check_positions(lineno, obj, rep)
        if ev in SUMMARIES or ev == "aggregate_end":
            check_census_monotonic(lineno, obj, state, rep)
        if ev == "step":
            check_step(lineno, obj, rep, state)
            step_frames.append(obj)
            for r in obj.get("slots", []) if isinstance(obj.get("slots"), list) else []:
                if isinstance(r, dict) and is_uint(r.get("slot")) and is_uint(r.get("alloc_gen")):
                    record_slots.add(r["slot"])
                    record_gens.add((r["slot"], r["alloc_gen"]))
        elif ev in EVENTS:
            aid = obj.get("aggregate_id")
            if not is_uint(aid) or aid < 1:
                rep.error("aggregate_id", f"line {lineno}: bad aggregate_id {aid!r}")
            else:
                if state["last_agg_id"] is not None and aid < state["last_agg_id"]:
                    rep.error("aggregate_order",
                              f"line {lineno}: aggregate_id {aid} follows "
                              f"{state['last_agg_id']}; groups must be contiguous and ordered")
                state["last_agg_id"] = aid
                groups.setdefault(aid, []).append((lineno, obj))
        es = obj.get("engine_steps")
        if is_uint(es):
            if state["last_engine_steps"] is not None and es < state["last_engine_steps"]:
                rep.error("engine_steps",
                          f"line {lineno}: engine_steps {es} < previous {state['last_engine_steps']}")
            state["last_engine_steps"] = es
        state["captured"] += 1
        state["captured_bytes"] += size

    check_key_monotonic(run, groups, rep)

    terminal = None
    terminal_last_line = None
    for aid, items in groups.items():
        summ, end = check_group(run, aid, items, rep, state)
        for line, o in items:
            if o["event"] == "drain":
                if terminal is not None:
                    rep.error("multiple_terminals", f"{run}: more than one drain frame")
                terminal = o
                terminal_last_line = max(l for l, _ in items)

    if terminal is None:
        rep.error("missing_terminal", f"{run}: history has no drain frame; the run is unterminated")
    else:
        if terminal.get("complete") is not True:
            rep.loss("incomplete_run",
                     f"{run}: terminal drain reports complete={terminal.get('complete')!r}")
        for lineno, raw, obj in frames:
            if lineno > terminal_last_line:
                rep.error("post_terminal",
                          f"line {lineno}: frame follows the terminal aggregate of {run}")

    complete = (terminal is not None and terminal.get("complete") is True and losses == 0)
    if not complete:
        rep.gap("completeness_unproven",
                f"{run}: history is not proven complete; run-level total and identity "
                f"cross-checks are skipped")
    else:
        cross_check_run(run, terminal, groups, step_frames, record_slots, record_gens, rep)

    if snapshot is not None:
        check_snapshot(run, snapshot, frames, terminal, state, rep)
    return {"run": run, "frames": len(frames), "steps": len(step_frames),
            "complete": complete, "terminal": terminal is not None}


def cross_check_run(run, terminal, groups, step_frames, record_slots, record_gens, rep):
    if is_uint(terminal.get("steps")) and terminal["steps"] != len(step_frames):
        rep.error("run_total",
                  f"{run}: terminal steps {terminal['steps']} != {len(step_frames)} captured "
                  f"step frames")
    for field in ("committed", "proposed", "reached", "accepted", "verify_rows", "wasted"):
        want = terminal.get(field)
        got = sum(f.get(field, 0) for f in step_frames if is_uint(f.get(field)))
        if is_uint(want) and want != got:
            rep.error("run_total",
                      f"{run}: terminal {field} {want} != sum over {len(step_frames)} step "
                      f"frames {got}")
    for key in DELIVERY + ("streams", "incomplete_streams"):
        want = terminal.get("delivery", {}).get(key)
        got = sum(f.get("delivery", {}).get(key, 0) for f in step_frames)
        if is_uint(want) and want != got:
            rep.error("run_delivery",
                      f"{run}: terminal delivery.{key} {want} != sum over step frames {got}")

    aid = terminal.get("aggregate_id")
    items = groups.get(aid, [])
    dets = [o for _, o in items if o["event"] == "aggregate_detail"]
    if terminal.get("aggregate_overflow") == 0:
        agg_slots = {e["slot"] for e in terminal.get("slots", []) if isinstance(e, dict) and is_uint(e.get("slot"))}
        agg_gens = {(e["slot"], e["alloc_gen"]) for e in terminal.get("generations", [])
                    if isinstance(e, dict) and is_uint(e.get("slot")) and is_uint(e.get("alloc_gen"))}
    else:
        agg_slots = {int(o["key"]) for o in dets if o.get("kind") == "slot" and str(o.get("key", "")).isdigit()}
        agg_gens = {tuple(int(p) for p in o["key"].split(":")) for o in dets
                    if o.get("kind") == "generation" and isinstance(o.get("key"), str)
                    and len(o["key"].split(":")) == 2 and all(p.isdigit() for p in o["key"].split(":"))}
    if agg_slots != record_slots:
        rep.error("slot_identity",
                  f"{run}: aggregate slots {len(agg_slots)} != record slots {len(record_slots)}; "
                  f"missing {sorted(record_slots - agg_slots)[:8]} extra {sorted(agg_slots - record_slots)[:8]}")
    if terminal.get("generation_overflow"):
        rep.gap("generation_identity",
                f"{run}: generation identity cross-check skipped, table overflowed")
    elif agg_gens != record_gens:
        rep.error("generation_identity",
                  f"{run}: aggregate generations {len(agg_gens)} != record generations "
                  f"{len(record_gens)}; missing {sorted(record_gens - agg_gens)[:8]} "
                  f"extra {sorted(agg_gens - record_gens)[:8]}")


def check_snapshot(run, snap, frames, terminal, state, rep):
    """Out-of-band evidence: the producer's own final diagnostic snapshot."""
    if snap.get("schema") != FINAL_SCHEMA:
        rep.error("snapshot_schema", f"snapshot schema {snap.get('schema')!r} is not {FINAL_SCHEMA}")
        return
    if snap.get("run") != run:
        rep.error("snapshot_run", f"snapshot run {snap.get('run')!r} != {run}")
    if snap.get("final") is not True:
        rep.error("snapshot_final", "snapshot is not a terminal (final) publish")
    if snap.get("post_final_publishes"):
        rep.error("snapshot_superseded",
                  f"snapshot was superseded by {snap.get('post_final_publishes')} later publishes")
    captured = state["captured"]
    if snap.get("records_written") != captured:
        rep.error("snapshot_frames",
                  f"snapshot records_written {snap.get('records_written')} != captured frames {captured}")
    if snap.get("bytes_written") != state["captured_bytes"]:
        rep.error("snapshot_bytes",
                  f"snapshot bytes_written {snap.get('bytes_written')} != captured bytes "
                  f"{state['captured_bytes']}")
    if snap.get("frames_dropped") or snap.get("write_failures"):
        rep.loss("snapshot_drop",
                 f"snapshot discloses frames_dropped={snap.get('frames_dropped')} "
                 f"write_failures={snap.get('write_failures')}")
    if snap.get("split_summary_missing") or snap.get("split_end_missing") or snap.get("detail_dropped"):
        rep.loss("snapshot_split",
                 f"snapshot discloses summary_missing={snap.get('split_summary_missing')} "
                 f"end_missing={snap.get('split_end_missing')} detail_dropped={snap.get('detail_dropped')}")
    if snap.get("drain_ok") is not True:
        rep.error("snapshot_drain", "snapshot reports drain_ok=false")
    if snap.get("final_complete") is not True:
        rep.loss("snapshot_incomplete", "snapshot reports final_complete=false")
    if terminal is not None:
        for field in ("committed", "steps", "proposed", "verify_rows"):
            if is_uint(snap.get(field)) and is_uint(terminal.get(field)) and snap[field] != terminal[field]:
                rep.error("snapshot_total",
                          f"snapshot {field} {snap[field]} != terminal {terminal[field]}")
        for key in DELIVERY:
            s_val = snap.get("delivery_" + key)
            t_val = terminal.get("delivery", {}).get(key)
            if is_uint(s_val) and is_uint(t_val) and s_val != t_val:
                rep.error("snapshot_delivery",
                          f"snapshot delivery_{key} {s_val} != terminal {t_val}")


def accounting(frames_by_run):
    """Committed vs emitted vs refused vs callback, kept strictly separate."""
    out = {}
    for run, frames in frames_by_run.items():
        committed = 0
        delivered = collections.Counter()
        callback_ms = 0.0
        steps = 0
        for _, _, obj in frames:
            if obj.get("event") != "step":
                continue
            steps += 1
            committed += obj.get("committed", 0) if is_uint(obj.get("committed")) else 0
            d = obj.get("delivery")
            if isinstance(d, dict):
                for k in DELIVERY:
                    delivered[k] += d.get(k, 0) if is_uint(d.get(k)) else 0
            cm = obj.get("callback_ms")
            if isinstance(cm, (int, float)) and not isinstance(cm, bool):
                callback_ms += float(cm)
        attributed = sum(delivered[k] for k in DELIVERY)
        out[run] = {
            "step_frames": steps,
            "committed_tokens": committed,
            "emitted_tokens_delivery_accepted": delivered["accepted"],
            "refused_tokens": delivered["refused"],
            "suppressed_tokens": delivered["suppressed"],
            "unattempted_tokens": delivered["unattempted"],
            "unattributed_commits_unknown": max(0, committed - attributed),
            "callback_ms": round(callback_ms, 6),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("frames")
    ap.add_argument("--final-snapshot")
    ap.add_argument("--allow-loss", action="store_true",
                    help="downgrade disclosed loss to a warning (never downgrades ERROR)")
    ap.add_argument("--json")
    args = ap.parse_args(argv)

    rep = Report()
    frames = read_frames(args.frames, rep)
    events = collections.Counter()
    by_run = collections.OrderedDict()
    for lineno, raw, obj in frames:
        ev = check_common(lineno, obj, rep)
        if ev is None:
            continue
        events[ev] += 1
        by_run.setdefault(obj.get("run"), []).append((lineno, raw, obj))

    snapshot = None
    if args.final_snapshot:
        try:
            with open(args.final_snapshot, "rb") as fh:
                snapshot = json.loads(fh.read())
        except Exception as exc:  # noqa: BLE001
            rep.error("snapshot_unreadable", f"cannot read snapshot: {exc}")

    runs = []
    for run, run_frames in by_run.items():
        if not isinstance(run, str):
            continue
        runs.append(check_run(run, run_frames, rep, snapshot))

    if snapshot is None:
        rep.gap("no_out_of_band_evidence",
                "no --final-snapshot supplied: tail truncation and the last frame's own "
                "write outcome cannot be checked")

    errors = rep.count("ERROR")
    losses = rep.count("LOSS")
    gaps = rep.count("GAP")
    failed = errors > 0 or (losses > 0 and not args.allow_loss)

    print(f"frames={len(frames)} runs={len(by_run)} events={dict(events)}")
    for r in runs:
        print(f"run={r['run']} frames={r['frames']} steps={r['steps']} "
              f"terminal={r['terminal']} proven_complete={r['complete']}")
    for item in rep.items:
        if item["severity"] == "LOSS" and args.allow_loss:
            print(f"WARNING [{item['code']}] {item['message']}")
        else:
            print(f"{item['severity']} [{item['code']}] {item['message']}")
    print("cannot_be_proven_from_frames:")
    for line in UNPROVEN:
        print(f"  - {line}")
    print(f"validation_errors={errors} loss_findings={losses} gaps={gaps}")
    print("verdict=" + ("clean" if not failed else ("errors" if errors else "loss")))

    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"frames": len(frames), "events": dict(events), "runs": runs,
                       "findings": rep.items, "accounting": accounting(by_run),
                       "validation_errors": errors, "loss_findings": losses, "gaps": gaps,
                       "verdict": "clean" if not failed else ("errors" if errors else "loss"),
                       "cannot_be_proven_from_frames": list(UNPROVEN)}, fh, indent=1)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())