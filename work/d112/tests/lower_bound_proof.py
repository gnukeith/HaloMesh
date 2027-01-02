#!/usr/bin/env python3
"""Executable lower bound: a value-complete v1 split summary cannot represent
the saturated-counter worst case inside kMaxSplitSummaryBytes (4096).

Conservative assumptions (all shrink the bound):
  - every nonzero wide field is a 64-bit saturated integer (20 digits);
  - every derived double is replaced by the shortest possible JSON number '0';
  - the compact v1 delivery aliases are used (shortest schema-supported names);
  - the empty split containers may even be omitted entirely.
If the result still exceeds 4096, no value-complete v1 summary can fit.
"""
import json

MAX_U64 = (1 << 64) - 1
BOUND = 4096
BUCKET_NAMES = ["1", "2", "3-4", "5-8", "9+"]
GROUP_INT = [
    "steps", "decode_streams", "spec_streams", "plain_streams", "failed_streams",
    "failed_steps", "proposed", "reached", "accepted", "committed", "verify_rows",
    "wasted", "all_accepted", "rejected", "truncated", "plain", "cancelled",
]
GROUP_DBL = ["draft_ms", "draft_gen_ms", "verify_ms", "rollback_ms", "wall_ms",
             "committed_per_ms"]
TOP_INT = [
    "aggregate_id", "engine_steps", "steps", "decode_steps", "decode_streams",
    "spec_streams", "plain_streams", "failed_streams", "cancelled", "failed_steps",
    "proposed", "reached", "accepted", "committed", "verify_rows", "wasted",
    "all_accepted", "rejected", "truncated", "plain",
]
HEALTH = [
    ("output_configured", True), ("output_active", True), ("exclusive_owner", True),
    ("output_failed", True), ("output_errno", MAX_U64), ("write_failures", MAX_U64),
    ("frames_dropped", MAX_U64), ("dropped_records", MAX_U64),
    ("records_attempted", MAX_U64), ("records_written", MAX_U64),
    ("bytes_attempted", MAX_U64), ("bytes_written", MAX_U64),
    ("bytes_dropped", MAX_U64), ("partial_messages", MAX_U64),
]
obj = {
    "schema": "halomesh.spec_telemetry.v1",
    "event": "drain",
    "complete": True,
    "run": "ffffffffffffffff",
    "rank": 0,
    **{k: MAX_U64 for k in TOP_INT},
    "draft_ms": 0, "draft_gen_ms": 0, "verify_ms": 0, "rollback_ms": 0,
    "wall_ms": 0, "committed_per_ms": 0,
    "device_elapsed_ms": None,
    "timing_scope": "host_wall_no_added_sync",
    "expert_traffic": "unavailable",
    "row_proxy": "verify_rows_per_committed_tok",
    "row_proxy_value": 0,
    **{k: v for k, v in HEALTH},
    "generation_overflow": MAX_U64,
    "aggregate_overflow": 1,
    "detail_chunks": MAX_U64,
    "detail_dropped": None,
    "proposed_by_pos": [MAX_U64] * 16,
    "reached_by_pos": [MAX_U64] * 16,
    "accepted_by_pos": [MAX_U64] * 16,
    "cond_survival_by_pos": [0] * 16,
    "rejection_depth_hist": [MAX_U64] * 16,
    "rejection_depth_overflow": MAX_U64,
    "pos_overflow": {"proposed": MAX_U64, "reached": MAX_U64, "accepted": MAX_U64},
    "invalid": {
        "slot": MAX_U64, "slot_proposed": MAX_U64, "slot_rows": MAX_U64,
        "capacity": MAX_U64, "capacity_proposed": MAX_U64,
        "capacity_rows": MAX_U64, "capacity_cancels": MAX_U64,
        "unmatched": MAX_U64, "clamps": MAX_U64,
    },
    "unverified": {
        "failed": MAX_U64, "failed_proposed": MAX_U64, "failed_rows": MAX_U64,
        "cancelled": MAX_U64, "cancelled_proposed": MAX_U64,
        "cancelled_rows": MAX_U64, "cancelled_unknown": MAX_U64,
        "partial": MAX_U64, "partial_unreached": MAX_U64,
    },
    "split": {
        "aggregates": MAX_U64, "summary_missing": MAX_U64,
        "end_written": MAX_U64, "end_missing": MAX_U64,
    },
    "delivery": {"a": MAX_U64, "r": MAX_U64, "s": MAX_U64, "u": MAX_U64,
                 "n": MAX_U64, "i": MAX_U64, "ok": False},
    "cb": 0,
    "phase_scope": "batch_nonadd;no_cb",
    "buckets": {
        b: {**{k: MAX_U64 for k in GROUP_INT}, **{k: 0 for k in GROUP_DBL}}
        for b in BUCKET_NAMES
    },
    "by_S": {},
    "slots": [],
    "generations": [],
}
full = json.dumps(obj, separators=(",", ":"))
# Even dropping the three empty split containers cannot rescue the bound.
minimal = json.dumps({k: v for k, v in obj.items()
                      if k not in ("by_S", "slots", "generations")}, separators=(",", ":"))
bucket_only = json.dumps(obj["buckets"], separators=(",", ":"))
print(f"saturated v1 lower bound: full={len(full)+1} bytes, "
      f"no-empty-containers={len(minimal)+1} bytes, "
      f"bucket_groups_alone={len(bucket_only)} bytes, bound={BOUND}")
assert len(minimal) + 1 > BOUND
print(f"PROVED: saturated v1 summary >= {len(minimal)+1} > {BOUND} "
      f"(margin +{len(minimal)+1-BOUND}); worst case must fail explicitly")
