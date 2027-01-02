#!/usr/bin/env python3
"""Validate telemetry JSONL frames and aggregate protocol invariants.

Repaired consumer (mf3, mf7 v3, d194 v4). Every d90 validation is retained; the
4096-byte split-frame gate is enforced unchanged. Added, fail-closed checks cover:
missing terminator, missing summary, committed-vs-delivered accounting,
missing or duplicate slot/generation identities, overflow disclosure, chunk
regrouping, and invalid or truncated histories.

Severity model
  ERROR   structural impossibility or undisclosed defect: the history must not be used
  LOSS    frames or aggregates are missing/dropped: the history is incomplete
  UNKNOWN a quantity this history cannot supply; it is never reported as zero,
          never downgrades the telemetry verdict, and blocks performance eligibility
  GAP     cannot be proven from the frames alone (reported, never silently passed)

verdict is "errors" > "loss" > "clean" and describes the telemetry history only.
A failed or cancelled record whose commits no frame supplies, or an engine step
that emitted no record, stays reported as UNKNOWN and its accounting stays null:
clean telemetry is not task success and not performance eligibility. `task_success`
is always unknown (null) because no frame carries task completion; `eligibility`
is reported separately, where an accounted failure or unknown quantity leaves the
capture valid and blocks qualification. Exit status is 1 on any ERROR and on any
LOSS unless --allow-loss; 0 otherwise (the telemetry gate, not a qualification gate).
This reader implements v1 only: a v2 frame is a schema error, and a v1 frame or
snapshot carrying an MF8 v2 key is refused instead of silently ignored.

Usage: validate_frames_v4.py FRAMES.jsonl [--final-snapshot SNAPSHOT.json]
                                     [--allow-loss] [--json REPORT.json]
"""
import argparse
import collections
import json
import math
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
    "a step that emitted no record and made no callback leaves no trace in v1: an "
    "unrecorded step is detectable only when the engine step counter advances past "
    "the last step record, or when callback time exists that no step record accounts for",
    "clean telemetry is not task success: no frame carries task completion, client "
    "receipt or output content, and truncated output or reasoning-only caps cannot "
    "establish it",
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
# MF8 producer schema v2 adds these keys (mf6c INTERFACE_F §3). This reader
# implements v1 only, so a v1 frame or snapshot carrying one is refused, never
# silently ignored (INTERFACE_F §2 and §5).
V2_FRAME_KEYS = frozenset(("interrupted", "prefill", "observed", "accepted_uncommitted"))

# --- mf7: typed counts, unknown accounting, eligibility ----------------------
# Every count the producer writes is an unsigned integer. v2 guarded each read
# with is_uint() and silently skipped whatever failed it, so a negative or
# fractional count read as clean. These inventories come from the producer's own
# writers (spec_telemetry.hpp write_step_line / write_aggregate_base / write_slot
# / write_health / write_census); no field is invented here.
COUNT_KEYS = frozenset(
    TOTALS + LEDGER + DELIVERY + RECORD_DELIVERY + (
        "slot", "alloc_gen", "K", "M", "S", "cancels", "plan_rows", "verify_rows",
        "engine_steps", "step", "aggregate_id", "detail_chunks", "detail_sent",
        "detail_index", "detail_total", "generation_overflow",
        "rejection_depth_overflow", "dropped_records", "output_errno",
        "planned_proposed", "planned_verify_rows", "verified_rows", "reject_depth",
        "streams", "incomplete_streams", "failed", "failed_proposed", "failed_rows",
        "cancelled", "cancelled_proposed", "cancelled_rows", "cancelled_unknown",
        "partial", "partial_unreached", "summary_missing", "end_written",
        "end_missing", "aggregates", "capacity", "capacity_proposed",
        "capacity_rows", "capacity_cancels", "unmatched", "clamps",
        "slot_proposed", "slot_rows", "unverified_streams", "unverified_proposed",
        "unverified_rows",
    ))
BOOL_KEYS = frozenset((
    "ok", "complete", "summary_written", "rollback", "greedy", "output_configured",
    "output_active", "exclusive_owner", "output_failed",
))
NUM_KEYS = frozenset((
    "draft_ms", "draft_gen_ms", "verify_ms", "rollback_ms", "wall_ms",
    "committed_per_ms", "row_proxy_value", "callback_ms", "cb",
))
NULLABLE_COUNT_KEYS = frozenset(("detail_dropped",))
NULLABLE_NUM_KEYS = frozenset(("device_elapsed_ms",))
RECORD_NULLABLE_KEYS = frozenset((
    "slot", "alloc_gen", "planned_proposed", "planned_verify_rows", "reached",
    "accepted", "committed", "verified_rows", "wasted", "reject_depth",
) + RECORD_DELIVERY)
DELIVERY_FULL = ("accepted", "refused", "suppressed", "unattempted", "streams",
                 "incomplete_streams")
DELIVERY_COMPACT = {"accepted": "a", "refused": "r", "suppressed": "s",
                    "unattempted": "u", "streams": "n", "incomplete_streams": "i"}
SNAPSHOT_TOTALS = {          # snapshot key -> terminal frame key
    "steps": "steps", "decode_steps": "decode_steps",
    "decode_streams": "decode_streams", "spec_streams": "spec_streams",
    "plain_streams": "plain_streams", "proposed": "proposed", "reached": "reached",
    "accepted": "accepted", "committed": "committed", "verify_rows": "verify_rows",
    "wasted": "wasted", "all_accepted": "all_accepted", "rejected": "rejected",
    "truncated": "truncated", "plain": "plain", "cancelled": "cancelled",
    "failed_streams": "failed_streams", "failed_steps": "failed_steps",
    "drain_engine_steps": "engine_steps",
}
SNAPSHOT_DELIVERY = {        # snapshot key -> delivery key
    "delivery_accepted": "accepted", "delivery_refused": "refused",
    "delivery_suppressed": "suppressed", "delivery_unattempted": "unattempted",
    "delivery_streams": "streams",
    "delivery_incomplete_streams": "incomplete_streams",
}
SNAPSHOT_UNVERIFIED = {      # snapshot key -> terminal "unverified" key
    "unverified_failed_streams": "failed",
    "unverified_cancelled_streams": "cancelled",
    "unverified_cancelled_planned_unknown": "cancelled_unknown",
    "unverified_partial_streams": "partial",
    "unverified_partial_unreached": "partial_unreached",
}
SNAPSHOT_NONCOUNT = frozenset((
    "schema", "run", "rank", "final", "drain_ok", "final_complete", "configured",
    "active", "failed",
))
REQUIRED_INDEPENDENT_RECORD = (
    "a per-record commit ledger for failed and cancelled records, or a matching "
    "independent client/engine record keyed by (run, step, slot, alloc_gen): the "
    "v1 frame keeps those counts null by design and no frame can supply them",
    "a producer census category for a step that emits no telemetry record: v1 has "
    "none, so such a step's commits, callbacks and delivery are outside the schema",
    "the producer's own final DiagnosticSnapshot (--final-snapshot): it closes tail "
    "truncation and the last frame's own write outcome",
)


def is_uint(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def v2_frame_keys(obj):
    """Every MF8 v2 key reachable in a v1 frame (recursive; nothing skipped)."""
    found = set()
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in V2_FRAME_KEYS:
                found.add(key)
            found.update(v2_frame_keys(value))
    elif isinstance(obj, list):
        for value in obj:
            found.update(v2_frame_keys(value))
    return found


def v2_snapshot_keys(obj):
    """MF8 v2 snapshot counters: interrupted_*, prefill_*, *accepted_uncommitted."""
    found = set()
    if isinstance(obj, dict):
        for key in obj:
            if isinstance(key, str) and (
                    key.startswith(("interrupted_", "prefill_"))
                    or key == "accepted_uncommitted"
                    or key.endswith("_accepted_uncommitted")):
                found.add(key)
    return found


def check_counts(obj, where, rep, nullable=frozenset()):
    """A present count must be a uint, a present time a finite non-negative
    number, a present flag a bool. Nothing is skipped: an unusable value is a
    finding, never a silent pass."""
    if not isinstance(obj, dict):
        return
    for key, v in obj.items():
        if key in BOOL_KEYS:
            if not isinstance(v, bool):
                rep.error("count_type", f"{where}: {key} is not a bool: {v!r}")
        elif key in NUM_KEYS:
            if not (is_num(v) and v >= 0):
                rep.error("count_type",
                          f"{where}: {key} is not a non-negative number: {v!r}")
        elif key in NULLABLE_NUM_KEYS:
            if v is not None and not (is_num(v) and v >= 0):
                rep.error("count_type",
                          f"{where}: {key} is neither a number nor null: {v!r}")
        elif key in COUNT_KEYS:
            if v is None:
                if key not in nullable and key not in NULLABLE_COUNT_KEYS:
                    rep.error("count_type",
                              f"{where}: {key} is null; only a declared unknown slot may be null")
            elif not is_uint(v):
                rep.error("count_type", f"{where}: {key} is not a uint: {v!r}")


def check_positions_types(lineno, obj, rep):
    for name in ("proposed_by_pos", "reached_by_pos", "accepted_by_pos"):
        arr = obj.get(name)
        if isinstance(arr, list):
            for i, v in enumerate(arr):
                if not is_uint(v):
                    rep.error("count_type", f"line {lineno}: {name}[{i}] is not a uint: {v!r}")
    arr = obj.get("cond_survival_by_pos")
    if isinstance(arr, list):
        for i, v in enumerate(arr):
            if not (is_num(v) and 0.0 <= v <= 1.0):
                rep.error("count_type",
                          f"line {lineno}: cond_survival_by_pos[{i}] is not a survival rate: {v!r}")
    arr = obj.get("rejection_depth_hist")
    if isinstance(arr, list):
        for i, v in enumerate(arr):
            if not is_uint(v):
                rep.error("count_type",
                          f"line {lineno}: rejection_depth_hist[{i}] is not a uint: {v!r}")


def check_frame_types(lineno, obj, rep):
    """Typed-count pass over one frame and every count block it carries."""
    where = f"line {lineno}"
    check_counts(obj, where, rep)
    for name in ("invalid", "unverified", "split", "pos_overflow"):
        block = obj.get(name)
        if isinstance(block, dict):
            check_counts(block, f"{where}: {name}", rep)
    for name in ("by_S", "buckets"):
        block = obj.get(name)
        if isinstance(block, dict):
            for k, v in block.items():
                check_counts(v, f"{where}: {name}[{k}]", rep)
    if obj.get("event") != "step":
        for name in ("slots", "generations"):
            arr = obj.get(name)
            if isinstance(arr, list):
                for i, entry in enumerate(arr):
                    check_counts(entry, f"{where}: {name}[{i}]", rep)
    if obj.get("event") == "aggregate_detail" and isinstance(obj.get("value"), dict):
        check_counts(obj["value"], f"{where}: detail value", rep)
    check_positions_types(lineno, obj, rep)


def frame_callback_ms(obj):
    """Run-cumulative callback time of a frame, in either producer spelling.

    A split summary that would break the 4096-byte gate carries it as "cb"
    (write_delivery_compact); every other frame carries "callback_ms".
    """
    for key in ("callback_ms", "cb"):
        v = obj.get(key)
        if is_num(v):
            return float(v)
    return None


def read_delivery(lineno, obj, rep, where):
    """Delivery census with full field names, or None when it is unusable.

    The producer writes either the full names or, on a split summary that would
    otherwise break the 4096-byte gate, the compact aliases. v2 read only the
    full names and skipped the rest, so every delivery cross-check silently
    disappeared for exactly those frames.
    """
    d = obj.get("delivery")
    if d is None:
        return None
    if not isinstance(d, dict):
        rep.error("delivery", f"{where}: delivery is not an object")
        return None
    full = all(k in d for k in DELIVERY_FULL)
    compact = all(a in d for a in DELIVERY_COMPACT.values())
    if not (full or compact):
        rep.error("delivery", f"{where}: delivery is neither the full nor the compact form")
        return None
    out = {}
    for name in DELIVERY_FULL:
        key = name if full else DELIVERY_COMPACT[name]
        v = d.get(key)
        if not is_uint(v):
            rep.error("count_type", f"{where}: delivery.{key} is not a uint: {v!r}")
            return None
        out[name] = v
        alias = DELIVERY_COMPACT[name]
        if full and alias in d and d[alias] != v:
            rep.error("delivery", f"{where}: delivery.{name} disagrees with its alias {alias}")
    ok = d.get("ok")
    if not isinstance(ok, bool):
        rep.error("delivery", f"{where}: delivery.ok is not a bool")
        return None
    out["ok"] = ok
    want_ok = out["refused"] == 0 and out["suppressed"] == 0 and out["unattempted"] == 0
    if ok is not want_ok:
        rep.error("delivery_ok",
                  f"{where}: delivery.ok {ok!r} disagrees with its counters")
    return out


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

    def unknown(self, code, msg):
        self.add("UNKNOWN", code, msg)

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
    else:
        v2 = v2_frame_keys(obj)
        if v2:
            rep.error("v2_key_on_v1",
                      f"line {lineno}: v1 frame carries reader-unknown MF8 v2 key(s) "
                      f"{sorted(v2)}; refusing instead of ignoring them")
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
        check_counts(r, f"line {lineno}: record {idx}", rep, RECORD_NULLABLE_KEYS)
        outcome = r.get("outcome")
        if outcome not in COMPLETED + ("cancelled", "failed"):
            rep.error("record_outcome", f"line {lineno}: record {idx} bad outcome {outcome!r}")
            continue
        outcome_counts[outcome] += 1
        if outcome in ("cancelled", "failed"):
            for key in RECORD_DELIVERY + ("reached", "accepted", "committed", "verified_rows"):
                if r.get(key) is not None:
                    rep.error("unknown_as_value",
                              f"line {lineno}: record {idx} ({outcome}) reports {key}="
                              f"{r.get(key)!r}; unknown must stay null")
            if r.get("stop") != "unknown":
                rep.error("unknown_as_value",
                          f"line {lineno}: record {idx} ({outcome}) stop={r.get('stop')!r}, want 'unknown'")
            if outcome == "failed":
                # The producer writes a failed record's plan twice, from the same
                # two fields (write_slot): K/M and planned_proposed/planned_verify_rows.
                for k, p in (("K", "planned_proposed"), ("M", "planned_verify_rows")):
                    if is_uint(r.get(k)) and is_uint(r.get(p)) and r[k] != r[p]:
                        rep.error("record_plan",
                                  f"line {lineno}: record {idx} (failed) {k}={r[k]} != {p}={r[p]}")
                if not is_uint(r.get("planned_proposed")) or not is_uint(r.get("planned_verify_rows")):
                    rep.error("record_field",
                              f"line {lineno}: record {idx} (failed) planned work is not a uint pair: "
                              f"{r.get('planned_proposed')!r}/{r.get('planned_verify_rows')!r}")
            run_state["unknown_records"].append(
                {"line": lineno, "step": obj.get("step"), "slot": r.get("slot"),
                 "alloc_gen": r.get("alloc_gen"), "outcome": outcome})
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

    # The step's unverified census must be the fold of its own records. v2 never
    # read this block, so a failed record's planned work could be rewritten freely.
    failed_recs = [r for r in recs if isinstance(r, dict) and r.get("outcome") == "failed"]
    cancelled_recs = [r for r in recs if isinstance(r, dict) and r.get("outcome") == "cancelled"]
    partial_recs = [r for r in completed
                    if is_uint(r.get("K")) and is_uint(r.get("reached")) and r["K"] > r["reached"]]
    want_unv = {
        "failed": len(failed_recs),
        "failed_proposed": sum(r["planned_proposed"] for r in failed_recs
                               if is_uint(r.get("planned_proposed"))),
        "failed_rows": sum(r["planned_verify_rows"] for r in failed_recs
                           if is_uint(r.get("planned_verify_rows"))),
        "cancelled": len(cancelled_recs),
        "cancelled_proposed": sum(r["planned_proposed"] for r in cancelled_recs
                                  if is_uint(r.get("planned_proposed"))),
        "cancelled_rows": sum(r["planned_verify_rows"] for r in cancelled_recs
                              if is_uint(r.get("planned_verify_rows"))),
        "cancelled_unknown": sum(1 for r in cancelled_recs
                                 if r.get("planned_proposed") is None),
        "partial": len(partial_recs),
        "partial_unreached": sum(r["K"] - r["reached"] for r in partial_recs),
    }
    unv = obj.get("unverified")
    if unv is None:
        if any(want_unv.values()):
            rep.error("unverified_census",
                      f"line {lineno}: step carries unverified work {want_unv} but no unverified census")
    elif isinstance(unv, dict):
        for k, want in want_unv.items():
            got = unv.get(k)
            if not is_uint(got):
                rep.error("unverified_census", f"line {lineno}: unverified.{k} is not a uint: {got!r}")
            elif got != want:
                rep.error("unverified_census",
                          f"line {lineno}: unverified.{k} {got} != fold of the step's records {want}")

    for field, key in (("committed", "committed"), ("proposed", "K"), ("reached", "reached"),
                       ("accepted", "accepted"), ("verify_rows", "M"), ("wasted", "wasted")):
        want = obj.get(field)
        got = sum(r.get(key, 0) for r in completed if is_uint(r.get(key)))
        if is_uint(want) and want != got:
            rep.error("step_sum",
                      f"line {lineno}: step {field} {want} != sum of completed records {got}")

    delivery = read_delivery(lineno, obj, rep, f"line {lineno}")
    if delivery is None:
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
    # delivery.ok is validated once, in read_delivery (code delivery_ok).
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
    delivery = state.get("delivery", {}).get(id(obj))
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
             "reported_missing": False, "reported_bytes": False, "reported_drop": False,
             "unknown_records": [], "detail_frames": 0, "delivery": {}}
    groups = collections.OrderedDict()
    step_frames = []
    record_slots = set()
    record_gens = set()
    losses = 0

    for lineno, raw, obj in frames:
        ev = obj.get("event")
        size = frame_size(lineno, raw, rep, obj)
        check_frame_types(lineno, obj, rep)
        if "delivery" in obj:
            state["delivery"][id(obj)] = read_delivery(lineno, obj, rep, f"line {lineno}")
        if ev == "aggregate_detail":
            state["detail_frames"] += 1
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
        cross_check_run(run, terminal, groups, step_frames, record_slots, record_gens,
                        rep, state)

    # Unknown quantities. These are never rendered as zero and never folded into
    # a measured total: they are reported, and they block qualification.
    unknown_records = state["unknown_records"]
    if unknown_records:
        n_failed = sum(1 for r in unknown_records if r["outcome"] == "failed")
        n_cancelled = sum(1 for r in unknown_records if r["outcome"] == "cancelled")
        rep.unknown("unknown_record_counts",
                    f"{run}: {len(unknown_records)} record(s) ({n_failed} failed, "
                    f"{n_cancelled} cancelled) keep reached/accepted/committed/verified_rows "
                    f"and delivery null; the tokens they may have committed and delivered are "
                    f"unknown and appear in no total")
    steps_without_record = False
    counter_last_record = None
    counter_terminal = None
    callback_time_unaccounted = False
    if terminal is not None:
        # The engine step counter is the caller's own unit, not a step count: a
        # caller may advance it by any amount per step. What is sound is that the
        # terminal must not report a counter beyond the last step record; if it
        # does, at least one engine step produced no telemetry record.
        term_es = terminal.get("engine_steps")
        last_es = max((f["engine_steps"] for f in step_frames
                       if is_uint(f.get("engine_steps"))), default=None)
        counter_terminal = term_es if is_uint(term_es) else None
        counter_last_record = last_es
        if is_uint(term_es) and (last_es is None or term_es > last_es):
            steps_without_record = True
            how = ("no step record exists at all" if last_es is None
                   else f"the counter advanced from {last_es} to {term_es} after the last step record")
            rep.unknown("steps_without_telemetry_record",
                        f"{run}: the terminal reports engine_steps={term_es} while {how}; at "
                        f"least one engine step produced no telemetry record, so its commits, "
                        f"callbacks and delivery are unknown. v1 has no census category for such "
                        f"a step, and the counter's unit is the caller's, not a step count.")
        t_cb = frame_callback_ms(terminal)
        step_cb = sum(frame_callback_ms(f) or 0.0 for f in step_frames)
        if is_num(t_cb) and t_cb > step_cb + 1e-9:
            callback_time_unaccounted = True
            rep.unknown("callback_time_without_step_record",
                        f"{run}: the terminal frame reports callback_ms={t_cb} while its step "
                        f"frames account for {step_cb}; callback time exists that no step record "
                        f"explains")

    if snapshot is not None:
        check_snapshot(run, snapshot, frames, terminal, state, rep)

    tdel = state["delivery"].get(id(terminal)) if terminal is not None else None
    unv_block = terminal.get("unverified") if terminal is not None else None

    def term(key):
        return terminal.get(key) if terminal is not None and is_uint(terminal.get(key)) else None

    def unv_value(key):
        if isinstance(unv_block, dict) and is_uint(unv_block.get(key)):
            return unv_block[key]
        if terminal is not None and unv_block is None:
            return 0
        if terminal is None:
            return sum(f["unverified"][key] for f in step_frames
                       if isinstance(f.get("unverified"), dict) and is_uint(f["unverified"].get(key)))
        return None

    return {"run": run, "frames": len(frames), "steps": len(step_frames),
            "complete": complete, "terminal": terminal is not None,
            "unknown_records": len(unknown_records),
            "steps_without_telemetry_record": steps_without_record,
            "engine_step_counter_last_record": counter_last_record,
            "engine_step_counter_terminal": counter_terminal,
            "callback_time_unaccounted": callback_time_unaccounted,
            "detail_frames": state["detail_frames"],
            "failed_steps": term("failed_steps"),
            "failed_streams": term("failed_streams"),
            "cancelled": term("cancelled"),
            "unverified_failed": unv_value("failed"),
            "unverified_cancelled": unv_value("cancelled"),
            "unverified_partial": unv_value("partial"),
            "delivery": tdel}


def cross_check_run(run, terminal, groups, step_frames, record_slots, record_gens,
                    rep, state):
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
    tdel = state["delivery"].get(id(terminal))
    for key in DELIVERY + ("streams", "incomplete_streams"):
        want = tdel.get(key) if isinstance(tdel, dict) else None
        got = sum(state["delivery"].get(id(f), {}).get(key, 0) for f in step_frames)
        if is_uint(want) and want != got:
            rep.error("run_delivery",
                      f"{run}: terminal delivery.{key} {want} != sum over step frames {got}")

    # Totals the producer derives from the step records themselves. Each rule is
    # the producer's own (spec_telemetry.hpp finalize_step): failed_steps counts
    # steps whose status is not 0; decode_streams counts completed plus failed
    # records and excludes cancels; spec_streams counts completed records with
    # K > 0; plain_streams equals the plain outcome count.
    def outcome_total(name):
        return sum(f["outcomes"][name] for f in step_frames
                   if isinstance(f.get("outcomes"), dict) and is_uint(f["outcomes"].get(name)))

    completed_records = [r for f in step_frames if isinstance(f.get("slots"), list)
                         for r in f["slots"]
                         if isinstance(r, dict) and r.get("outcome") in COMPLETED]
    derived = {
        "decode_steps": sum(1 for f in step_frames if is_uint(f.get("S")) and f["S"] > 0),
        "failed_steps": sum(1 for f in step_frames
                            if isinstance(f.get("status"), int)
                            and not isinstance(f.get("status"), bool) and f["status"] != 0),
        "failed_streams": outcome_total("failed"),
        "cancelled": outcome_total("cancelled"),
        "decode_streams": sum(f["S"] for f in step_frames if is_uint(f.get("S"))),
        "spec_streams": sum(1 for r in completed_records
                            if is_uint(r.get("K")) and r["K"] > 0),
        "plain_streams": outcome_total("plain"),
        "all_accepted": outcome_total("all_accepted"),
        "rejected": outcome_total("rejected"),
        "truncated": outcome_total("truncated"),
        "plain": outcome_total("plain"),
    }
    for field, got in derived.items():
        want = terminal.get(field)
        if is_uint(want) and want != got:
            rep.error("run_total",
                      f"{run}: terminal {field} {want} != {got} derived from "
                      f"{len(step_frames)} step frame(s)")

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
    if isinstance(snap, dict):
        v2 = v2_snapshot_keys(snap)
        if v2:
            rep.error("v2_key_on_v1_snapshot",
                      f"snapshot carries reader-unknown MF8 v2 key(s) {sorted(v2)}; "
                      f"refusing instead of ignoring them")
    if snap.get("schema") != FINAL_SCHEMA:
        rep.error("snapshot_schema", f"snapshot schema {snap.get('schema')!r} is not {FINAL_SCHEMA}")
        return
    if snap.get("run") != run:
        rep.error("snapshot_run", f"snapshot run {snap.get('run')!r} != {run}")
    if snap.get("final") is not True:
        rep.error("snapshot_final", "snapshot is not a terminal (final) publish")
    if snap.get("rank") != 0:
        rep.error("snapshot_rank", f"snapshot rank {snap.get('rank')!r} != 0")
    for key, v in snap.items():
        if key in SNAPSHOT_NONCOUNT:
            if key in ("final", "drain_ok", "final_complete", "configured", "active", "failed") \
                    and not isinstance(v, bool):
                rep.error("count_type", f"snapshot {key} is not a bool: {v!r}")
            continue
        if not is_uint(v):
            rep.error("count_type", f"snapshot {key} is not a uint: {v!r}")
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
    if not snap.get("frames_dropped") and not snap.get("write_failures"):
        if is_uint(snap.get("detail_written")) and snap["detail_written"] != state["detail_frames"]:
            rep.error("snapshot_detail",
                      f"snapshot detail_written {snap['detail_written']} != "
                      f"{state['detail_frames']} captured detail frame(s)")

    if terminal is not None:
        # Every counter both records carry must agree. v2 compared four totals and
        # four delivery counters, so a snapshot that disagreed about failed steps
        # or streams passed clean.
        for s_key, t_key in SNAPSHOT_TOTALS.items():
            sv, tv = snap.get(s_key), terminal.get(t_key)
            if not is_uint(sv) or not is_uint(tv):
                rep.error("snapshot_total",
                          f"snapshot {s_key} {sv!r} and terminal {t_key} {tv!r} must both be uint")
            elif sv != tv:
                rep.error("snapshot_total", f"snapshot {s_key} {sv} != terminal {t_key} {tv}")
        tdel = state["delivery"].get(id(terminal))
        for s_key, d_key in SNAPSHOT_DELIVERY.items():
            sv = snap.get(s_key)
            tv = tdel.get(d_key) if isinstance(tdel, dict) else None
            if not is_uint(sv) or not is_uint(tv):
                rep.error("snapshot_delivery",
                          f"snapshot {s_key} {sv!r} and terminal delivery.{d_key} {tv!r} "
                          f"must both be uint")
            elif sv != tv:
                rep.error("snapshot_delivery",
                          f"snapshot {s_key} {sv} != terminal delivery.{d_key} {tv}")
        unv = terminal.get("unverified")
        for s_key, u_key in SNAPSHOT_UNVERIFIED.items():
            sv = snap.get(s_key)
            tv = unv.get(u_key) if isinstance(unv, dict) else 0
            if not is_uint(sv):
                continue
            if not is_uint(tv):
                rep.error("snapshot_unverified",
                          f"terminal unverified.{u_key} is not a uint: {tv!r}")
            elif sv != tv:
                rep.error("snapshot_unverified",
                          f"snapshot {s_key} {sv} != terminal unverified.{u_key} {tv}")
    else:
        # No terminal frame: the out-of-band record can still be checked against
        # the step frames that did arrive.
        step_frames = [o for _, _, o in frames if o.get("event") == "step"]
        if is_uint(snap.get("steps")) and snap["steps"] != len(step_frames):
            rep.error("snapshot_total",
                      f"snapshot steps {snap['steps']} != {len(step_frames)} captured step frame(s)")
        for field in ("committed", "proposed", "reached", "accepted", "verify_rows", "wasted"):
            want = snap.get(field)
            got = sum(f.get(field, 0) for f in step_frames if is_uint(f.get(field)))
            if is_uint(want) and want != got:
                rep.error("snapshot_total",
                          f"snapshot {field} {want} != sum over step frames {got}")


def accounting(frames_by_run):
    """Committed vs emitted vs refused vs callback, kept strictly separate.

    Every number here is measured over the step records that exist. A quantity
    the history cannot supply is reported as null, never as zero: a failed or
    cancelled record keeps its commits and delivery unknown, and an engine step
    that emitted no record contributes nothing to any total.
    """
    out = {}
    for run, frames in frames_by_run.items():
        steps = [obj for _, _, obj in frames if obj.get("event") == "step"]
        terminal = None
        for _, _, obj in frames:
            if obj.get("event") == "drain":
                terminal = obj
        committed = 0
        committed_known = True
        delivered = collections.Counter()
        delivery_known = True
        step_cb = 0.0
        unknown = []
        for obj in steps:
            c = obj.get("committed")
            if is_uint(c):
                committed += c
            else:
                committed_known = False
            d = obj.get("delivery")
            if isinstance(d, dict) and all(is_uint(d.get(k)) for k in DELIVERY):
                for k in DELIVERY:
                    delivered[k] += d[k]
            else:
                delivery_known = False
            if is_num(obj.get("callback_ms")):
                step_cb += float(obj["callback_ms"])
            recs = obj.get("slots")
            for r in recs if isinstance(recs, list) else []:
                if isinstance(r, dict) and r.get("outcome") in ("failed", "cancelled"):
                    unknown.append(r)
        # The terminal frame carries the run-cumulative callback time; a run whose
        # only frame is the terminal must not report 0.0 for work it did measure.
        t_cb = frame_callback_ms(terminal) if terminal is not None else None
        if t_cb is not None:
            callback_ms, cb_source = round(float(t_cb), 6), "terminal_frame"
        elif steps:
            callback_ms, cb_source = round(step_cb, 6), "step_fold"
        else:
            callback_ms, cb_source = None, "absent"
        attributed = sum(delivered[k] for k in DELIVERY)
        last_es = max((o["engine_steps"] for o in steps if is_uint(o.get("engine_steps"))),
                      default=None)
        term_es = terminal.get("engine_steps") if terminal is not None else None
        steps_without_record = bool(is_uint(term_es) and (last_es is None or term_es > last_es))
        recorded_unattributed = (max(0, committed - attributed)
                                 if committed_known and delivery_known else None)
        complete = (committed_known and delivery_known and not unknown
                    and not steps_without_record and callback_ms is not None)
        out[run] = {
            "step_frames": len(steps),
            "scope": "all_recorded_steps" if complete else "recorded_steps_only",
            "accounting_complete": complete,
            "committed_tokens": committed if committed_known else None,
            "committed_tokens_run_total": committed if complete else None,
            "emitted_tokens_delivery_accepted": delivered["accepted"] if delivery_known else None,
            "refused_tokens": delivered["refused"] if delivery_known else None,
            "suppressed_tokens": delivered["suppressed"] if delivery_known else None,
            "unattempted_tokens": delivered["unattempted"] if delivery_known else None,
            "unattributed_commits_recorded": recorded_unattributed,
            "unattributed_commits_unknown": recorded_unattributed if not unknown else None,
            "unknown_records": len(unknown),
            "unknown_record_outcomes": {
                "failed": sum(1 for r in unknown if r.get("outcome") == "failed"),
                "cancelled": sum(1 for r in unknown if r.get("outcome") == "cancelled"),
            },
            "unknown_fields": (["reached", "accepted", "committed", "verified_rows"]
                               + list(RECORD_DELIVERY)) if unknown else [],
            "steps_without_telemetry_record": steps_without_record,
            "engine_step_counter_last_record": last_es,
            "engine_step_counter_terminal": term_es if is_uint(term_es) else None,
            "callback_ms": callback_ms,
            "callback_ms_source": cb_source,
        }
    return out


def eligibility(rep, runs, snapshot_present):
    """May this history be used to qualify a performance result?

    An accounted failure leaves the capture valid: the producer disclosed it, the
    counts are measured, nothing is unknown. It still blocks qualification,
    because a run that failed, lost delivery or left planned work unreached is
    not a complete matched run.
    """
    reasons = []

    def add(code, message):
        reasons.append({"code": code, "message": message})

    if rep.count("ERROR"):
        add("capture_invalid", "the history has structural errors and must not be used")
    if rep.count("LOSS"):
        add("capture_incomplete", "frames or aggregates are missing or disclosed as dropped")
    if rep.count("UNKNOWN"):
        add("unknown_accounting",
            "at least one quantity this history reports cannot be established")
    if not snapshot_present:
        add("no_out_of_band_evidence",
            "no final snapshot: tail truncation and the last frame's own write outcome "
            "cannot be proven from the frames")
    if any(i["code"] == "delivery_unattributed" for i in rep.items):
        add("commits_without_delivery_outcome",
            "a completed record committed more tokens than it reports callback outcomes for")
    for r in runs:
        if r.get("unknown_records"):
            add("unknown_record_counts",
                f"{r['run']}: {r['unknown_records']} record(s) with unknown commits and delivery")
        if r.get("steps_without_telemetry_record"):
            add("steps_without_telemetry_record",
                f"{r['run']}: at least one engine step produced no telemetry record")
        if r.get("callback_time_unaccounted"):
            add("callback_time_unaccounted",
                f"{r['run']}: callback time that no step record accounts for")
        if r.get("failed_steps"):
            add("accounted_failure",
                f"{r['run']}: {r['failed_steps']} step(s) ended with a non-zero status")
        if r.get("failed_streams"):
            add("accounted_failure", f"{r['run']}: {r['failed_streams']} stream(s) failed")
        if r.get("cancelled"):
            add("accounted_failure", f"{r['run']}: {r['cancelled']} stream(s) cancelled")
        if r.get("unverified_partial"):
            add("unreached_planned_work",
                f"{r['run']}: {r['unverified_partial']} completed stream(s) left planned "
                f"proposals unreached")
        d = r.get("delivery")
        if isinstance(d, dict):
            missing = {k: d[k] for k in DELIVERY if k != "accepted" and d[k]}
            if missing or d.get("incomplete_streams") or d.get("ok") is False:
                add("delivery_incomplete",
                    f"{r['run']}: delivery is not complete ({missing}, incomplete_streams="
                    f"{d.get('incomplete_streams')}, ok={d.get('ok')})")
    return {"performance_eligible": not reasons,
            "block_reasons": reasons,
            "required_independent_record": list(REQUIRED_INDEPENDENT_RECORD)}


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
    unknowns = rep.count("UNKNOWN")
    if errors:
        verdict = "errors"
    elif losses:
        verdict = "loss"
    else:
        verdict = "clean"
    exit_code = 0 if verdict == "clean" else 1
    if verdict == "loss" and args.allow_loss:
        exit_code = 0
    elig = eligibility(rep, runs, snapshot is not None)
    acc = accounting(by_run)
    capture_validity = "invalid" if (errors or losses) else "valid"

    print(f"frames={len(frames)} runs={len(by_run)} events={dict(events)}")
    for r in runs:
        print(f"run={r['run']} frames={r['frames']} steps={r['steps']} "
              f"terminal={r['terminal']} proven_complete={r['complete']} "
              f"unknown_records={r['unknown_records']}")
    for item in rep.items:
        if item["severity"] == "LOSS" and args.allow_loss:
            print(f"WARNING [{item['code']}] {item['message']}")
        else:
            print(f"{item['severity']} [{item['code']}] {item['message']}")
    print("cannot_be_proven_from_frames:")
    for line in UNPROVEN:
        print(f"  - {line}")
    print(f"validation_errors={errors} loss_findings={losses} "
          f"unknown_findings={unknowns} gaps={gaps}")
    print("verdict=" + verdict)
    print("capture_validity=" + capture_validity)
    print("task_success=unknown")
    print("performance_eligible=" + ("true" if elig["performance_eligible"] else "false"))
    for reason in elig["block_reasons"]:
        print(f"  BLOCK [{reason['code']}] {reason['message']}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"frames": len(frames), "events": dict(events), "runs": runs,
                       "findings": rep.items, "accounting": acc,
                       "validation_errors": errors, "loss_findings": losses,
                       "unknown_findings": unknowns, "gaps": gaps,
                       "verdict": verdict, "capture_validity": capture_validity,
                       "task_success": None,
                       "eligibility": elig,
                       "cannot_be_proven_from_frames": list(UNPROVEN)}, fh, indent=1)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())