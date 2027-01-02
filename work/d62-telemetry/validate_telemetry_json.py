#!/usr/bin/env python3
"""Strict shape/privacy/consistency/loss validator for halomesh.spec_telemetry.v1 JSONL."""

import json
import math
import re
import sys

SCHEMA = "halomesh.spec_telemetry.v1"
RUN_RE = re.compile(r"^[0-9a-f]{16}$")
FORBIDDEN_KEYS = {
    "seq_id", "token_id", "token_ids", "tokens", "text", "prompt", "content",
    "input", "output", "model", "sequence", "ids", "utf8",
}
FORBIDDEN_RAW = ("424242", "777777", "888888", "NaN", "Infinity", "inf", "nan")
POSITION_KEYS = (
    "proposed_by_pos", "reached_by_pos", "accepted_by_pos", "cond_survival_by_pos",
)
OUTCOMES = ("all_accepted", "rejected", "truncated", "plain", "cancelled", "failed")
STOPS = ("none", "eos", "remaining", "other")
SOURCES = ("none", "suffix", "external", "dspark", "dfly", "dspine2")
BUCKET_KEYS = ("1", "2", "3-4", "5-8", "9+")
SLOT_FIELDS = (
    "steps", "spec_streams", "plain_streams", "proposed", "reached", "accepted",
    "committed", "verify_rows", "wasted", "all_accepted", "rejected", "truncated",
    "plain", "cancelled", "failed_streams",
)
DETAIL_KINDS = ("by_S", "slot", "generation")
HEALTH_COUNTERS = (
    "records_attempted", "records_written", "frames_dropped", "write_failures",
    "dropped_records", "bytes_attempted", "bytes_written", "bytes_dropped",
    "partial_messages",
)
HEALTH_KEYS = (
    "output_configured", "output_active", "exclusive_owner", "output_failed",
    "output_errno", "write_failures", "frames_dropped", "dropped_records",
    "records_attempted", "records_written", "bytes_attempted", "bytes_written",
    "bytes_dropped", "partial_messages",
)


class Invalid(Exception):
    pass


def need(cond, msg):
    if not cond:
        raise Invalid(msg)


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def nonneg_int(v, name):
    need(isinstance(v, int) and not isinstance(v, bool) and v >= 0,
         f"{name} must be nonnegative int")
    return v


def nonneg_num(v, name):
    need(is_num(v) and v >= 0.0, f"{name} must be finite nonnegative number")
    return v


def check_keys_recursive(v, path):
    if isinstance(v, dict):
        for k, item in v.items():
            need(k not in FORBIDDEN_KEYS, f"forbidden key {k!r} at {path}")
            check_keys_recursive(item, f"{path}.{k}")
    elif isinstance(v, list):
        for i, item in enumerate(v):
            check_keys_recursive(item, f"{path}[{i}]")


def check_health(obj, prefix):
    for k in ("output_configured", "output_active", "exclusive_owner", "output_failed"):
        need(isinstance(obj.get(k), bool), f"{prefix}.{k} must bool")
    for k in HEALTH_KEYS[4:]:
        need(k in obj, f"{prefix} missing {k}")
        nonneg_int(obj[k], f"{prefix}.{k}")
    if obj["output_active"]:
        need(obj["output_configured"] and obj["exclusive_owner"],
             f"{prefix}.output_active requires configured exclusive sink")
    if obj["exclusive_owner"]:
        need(obj["output_configured"], f"{prefix}.exclusive_owner without configured sink")
    need(obj["dropped_records"] == obj["write_failures"] + obj["frames_dropped"],
         f"{prefix}.dropped_records != write_failures + frames_dropped")
    need(obj["records_attempted"] == obj["records_written"] + obj["dropped_records"],
         f"{prefix}.records_attempted != records_written + dropped_records")
    need(obj["bytes_attempted"] == obj["bytes_written"] + obj["bytes_dropped"],
         f"{prefix}.bytes_attempted != bytes_written + bytes_dropped")
    need(obj["records_written"] <= obj["records_attempted"],
         f"{prefix}.records_written > attempted")
    need(obj["bytes_written"] <= obj["bytes_attempted"],
         f"{prefix}.bytes_written > attempted")
    need(obj["partial_messages"] <= obj["write_failures"],
         f"{prefix}.partial_messages > write_failures")
    if obj["output_failed"]:
        need(obj["write_failures"] >= 1, f"{prefix}.output_failed without write_failures")
        need(obj["output_errno"] > 0, f"{prefix}.output_failed without errno")
    else:
        need(obj["write_failures"] == 0, f"{prefix}.write_failures without output_failed")
        need(obj["output_errno"] == 0, f"{prefix}.output_errno without output_failed")
    if obj["partial_messages"] > 0:
        need(obj["output_failed"], f"{prefix}.partial_messages without output_failed")
    snap = {k: obj[k] for k in HEALTH_KEYS}
    return snap


def check_monotone(previous, snap, line):
    if previous is None:
        return
    for k in HEALTH_COUNTERS:
        need(snap[k] >= previous[k], f"line {line} health.{k} decreased")
    if previous["output_failed"]:
        need(snap["output_failed"], f"line {line} output_failed cleared")
        need(snap["output_errno"] == previous["output_errno"],
             f"line {line} output_errno changed after terminal failure")
    need(not (previous["output_active"] and not snap["output_configured"]),
         f"line {line} output_configured cleared")


def check_positions(obj, prefix, max_len=16):
    arrays = {k: obj[k] for k in POSITION_KEYS}
    for k, a in arrays.items():
        need(isinstance(a, list), f"{prefix}.{k} must be list")
        need(len(a) <= max_len, f"{prefix}.{k} too long")
    lengths = {len(a) for a in arrays.values()}
    need(len(lengths) == 1, f"{prefix} position arrays differ in length")
    n = lengths.pop()
    for i in range(n):
        for k in ("proposed_by_pos", "reached_by_pos", "accepted_by_pos"):
            nonneg_int(arrays[k][i], f"{prefix}.{k}[{i}]")
        need(arrays["accepted_by_pos"][i] <= arrays["reached_by_pos"][i] <=
             arrays["proposed_by_pos"][i], f"{prefix} position counts out of order at {i}")
        c = arrays["cond_survival_by_pos"][i]
        need(is_num(c) and 0.0 <= c <= 1.0, f"{prefix}.cond_survival_by_pos[{i}] out of range")
        re_ = arrays["reached_by_pos"][i]
        ac_ = arrays["accepted_by_pos"][i]
        expected = 0.0 if re_ == 0 else ac_ / re_
        need(abs(c - expected) <= 1e-5, f"{prefix}.cond_survival_by_pos[{i}] mismatch")
    return arrays


def check_hist(obj, prefix):
    hist = obj["rejection_depth_hist"]
    need(isinstance(hist, list) and len(hist) == 16, f"{prefix}.rejection_depth_hist must have 16")
    for i, n in enumerate(hist):
        nonneg_int(n, f"{prefix}.rejection_depth_hist[{i}]")
    nonneg_int(obj["rejection_depth_overflow"], f"{prefix}.rejection_depth_overflow")


def check_overflow(obj, prefix):
    ov = obj["pos_overflow"]
    need(isinstance(ov, dict), f"{prefix}.pos_overflow must object")
    for k in ("proposed", "reached", "accepted"):
        need(k in ov, f"{prefix}.pos_overflow missing {k}")
        nonneg_int(ov[k], f"{prefix}.pos_overflow.{k}")
    return ov


def check_overflow_sums(obj, positions, ov, prefix):
    for short, arr in (("proposed", "proposed_by_pos"),
                       ("reached", "reached_by_pos"),
                       ("accepted", "accepted_by_pos")):
        need(sum(positions[arr]) + ov[short] == obj[short],
             f"{prefix} position+overflow {short} mismatch")


def check_slot(s, idx, prefix):
    need(isinstance(s, dict), f"{prefix}.slots[{idx}] must object")
    need("slot" in s and (s["slot"] is None or
                           (isinstance(s["slot"], int) and not isinstance(s["slot"], bool) and
                            0 <= s["slot"] < 256)), f"{prefix}.slots[{idx}].slot invalid")
    need("outcome" in s, f"{prefix}.slots[{idx}] missing outcome")
    need("alloc_gen" in s and (s["alloc_gen"] is None or
        (isinstance(s["alloc_gen"], int) and not isinstance(s["alloc_gen"], bool) and
         s["alloc_gen"] >= 0)), f"{prefix}.slots[{idx}].alloc_gen invalid")
    if s["slot"] is None:
        need(s["alloc_gen"] is None, f"{prefix}.slots[{idx}] null slot must have null alloc_gen")
    else:
        need(isinstance(s["alloc_gen"], int), f"{prefix}.slots[{idx}] alloc_gen must be int")
    out = s["outcome"]
    need(out in OUTCOMES, f"{prefix}.slots[{idx}] bad outcome {out!r}")
    if out == "cancelled":
        return {"outcome": out}
    need("K" in s and "M" in s, f"{prefix}.slots[{idx}] missing K/M")
    K = nonneg_int(s["K"], f"{prefix}.slots[{idx}].K")
    M = nonneg_int(s["M"], f"{prefix}.slots[{idx}].M")
    if out == "failed":
        return {"outcome": out, "K": K, "M": M}
    for k in ("reached", "accepted", "committed", "wasted"):
        need(k in s, f"{prefix}.slots[{idx}] missing {k}")
        nonneg_int(s[k], f"{prefix}.slots[{idx}].{k}")
    reached = s["reached"]
    accepted = s["accepted"]
    committed = s["committed"]
    wasted = s["wasted"]
    need(s["stop"] in STOPS, f"{prefix}.slots[{idx}].stop invalid")
    need(s["source"] in SOURCES, f"{prefix}.slots[{idx}].source invalid")
    need(isinstance(s["greedy"], bool) and isinstance(s["rollback"], bool),
         f"{prefix}.slots[{idx}] greedy/rollback must bool")
    need(accepted <= reached <= K, f"{prefix}.slots[{idx}] accepted/reached/K order")
    need(committed <= M, f"{prefix}.slots[{idx}] committed > M")
    need(K <= M, f"{prefix}.slots[{idx}] K>M")
    if K == 0:
        need(M >= 1 and reached == 0 and accepted == 0 and committed == 1 and
             wasted == M - 1, f"{prefix}.slots[{idx}] plain invariant")
        need(out == "plain" and s["stop"] == "none", f"{prefix}.slots[{idx}] K0 must be plain/none")
    else:
        need(M == K + 1, f"{prefix}.slots[{idx}] M must equal K+1")
        need(accepted <= committed, f"{prefix}.slots[{idx}] accepted > committed")
        need(wasted == M - committed, f"{prefix}.slots[{idx}] waste invariant")
        if out == "all_accepted":
            need(accepted == K and reached == K and committed == K + 1,
                 f"{prefix}.slots[{idx}] all_accepted invariant")
            need(s["stop"] in ("none", "eos"), f"{prefix}.slots[{idx}] all_accepted stop")
        elif out == "rejected":
            need(reached == accepted + 1 and accepted < K and committed == accepted + 1,
                 f"{prefix}.slots[{idx}] rejected invariant")
            need(isinstance(s.get("reject_depth"), int) and not isinstance(s["reject_depth"], bool)
                 and s["reject_depth"] == accepted, f"{prefix}.slots[{idx}] reject_depth invariant")
            need(s["stop"] in ("none", "eos", "remaining"),
                 f"{prefix}.slots[{idx}] rejected stop")
        elif out == "truncated":
            need(reached == accepted and committed == accepted and committed <= K,
                 f"{prefix}.slots[{idx}] truncated invariant")
            need(s["stop"] in ("eos", "remaining", "other"),
                 f"{prefix}.slots[{idx}] truncated stop")
        else:
            raise Invalid(f"{prefix}.slots[{idx}] invalid decode outcome {out!r}")
    pos = s["pos"]
    need(isinstance(pos, list) and len(pos) == min(K, 16), f"{prefix}.slots[{idx}].pos length")
    for p, entry in enumerate(pos):
        need(isinstance(entry, list) and len(entry) == 4, f"{prefix}.slots[{idx}].pos[{p}] shape")
        for j, v in enumerate(entry[:3]):
            need(v in (0, 1), f"{prefix}.slots[{idx}].pos[{p}][{j}] must 0/1")
        need(entry[0] == 1, f"{prefix}.slots[{idx}].pos[{p}] proposed must 1")
        need(entry[1] == (1 if p < reached else 0), f"{prefix}.slots[{idx}].pos[{p}] reached")
        need(entry[2] == (1 if p < accepted else 0), f"{prefix}.slots[{idx}].pos[{p}] accepted")
        cond = 0.0 if entry[1] == 0 else entry[2] / entry[1]
        need(is_num(entry[3]) and abs(entry[3] - cond) <= 1e-5,
             f"{prefix}.slots[{idx}].pos[{p}] cond")
    return {
        "outcome": out, "K": K, "M": M, "reached": reached,
        "accepted": accepted, "committed": committed, "wasted": wasted,
    }


def check_stream_invariants(obj, prefix):
    check_counts(obj, prefix, require_decode=True)
    need(obj["verify_rows"] == obj["committed"] + obj["wasted"],
         f"{prefix} verify_rows != committed + wasted")
    need(obj["accepted"] <= obj["reached"] <= obj["proposed"],
         f"{prefix} accepted/reached/proposed order")
    need(obj["reached"] <= obj["committed"] <= obj["verify_rows"],
         f"{prefix} reached/committed/verify_rows order")
    need(obj["spec_streams"] == obj["all_accepted"] + obj["rejected"] + obj["truncated"],
         f"{prefix} spec stream outcome partition")
    need(obj["plain_streams"] == obj["plain"], f"{prefix} plain_streams != plain")
    need(obj["decode_streams"] == obj["spec_streams"] + obj["plain_streams"] +
         obj["failed_streams"], f"{prefix} stream partition")


def check_step(obj, raw):
    required = (
        "schema", "event", "run", "rank", "engine_steps", "step", "S", "plan_rows",
        "verify_rows", "proposed", "reached", "accepted", "committed", "wasted",
        "draft_ms", "draft_gen_ms", "verify_ms", "rollback_ms", "wall_ms",
        "committed_per_ms", "device_elapsed_ms", "timing_scope",
        "expert_traffic", "row_proxy", "row_proxy_value", "proposed_by_pos",
        "reached_by_pos", "accepted_by_pos", "cond_survival_by_pos",
        "rejection_depth_hist", "rejection_depth_overflow", "pos_overflow",
        "outcomes", "slots", "ok", "status", "cancels",
    ) + HEALTH_KEYS
    for k in required:
        need(k in obj, f"step missing {k}")
    for k in ("engine_steps", "step", "S", "plan_rows", "verify_rows", "proposed", "reached",
              "accepted", "committed", "wasted", "cancels"):
        nonneg_int(obj[k], f"step.{k}")
    for k in ("draft_ms", "draft_gen_ms", "verify_ms", "rollback_ms", "wall_ms",
              "committed_per_ms", "row_proxy_value"):
        nonneg_num(obj[k], f"step.{k}")
    health = check_health(obj, "step")
    need(obj["draft_gen_ms"] <= obj["draft_ms"] + 1e-6, "step draft_gen_ms > draft_ms")
    need(obj["device_elapsed_ms"] is None, "step.device_elapsed_ms must be null")
    need(obj["timing_scope"] == "host_wall_no_added_sync", "step.timing_scope")
    need(obj["expert_traffic"] == "unavailable", "step.expert_traffic")
    need(obj["row_proxy"] == "verify_rows_per_committed_tok", "step.row_proxy")
    need(isinstance(obj["ok"], bool), "step.ok must bool")
    need(isinstance(obj["status"], int) and not isinstance(obj["status"], bool), "step.status int")
    positions = check_positions(obj, "step")
    check_hist(obj, "step")
    ov = check_overflow(obj, "step")
    check_overflow_sums(obj, positions, ov, "step")
    need(isinstance(obj["outcomes"], dict), "step.outcomes object")
    for k in OUTCOMES:
        need(k in obj["outcomes"], f"step.outcomes missing {k}")
        nonneg_int(obj["outcomes"][k], f"step.outcomes.{k}")
    need(isinstance(obj["slots"], list), "step.slots list")
    parsed = [check_slot(s, i, "step") for i, s in enumerate(obj["slots"])]
    completed = [p for p in parsed if p["outcome"] not in ("cancelled", "failed")]
    need(obj["outcomes"]["cancelled"] == sum(p["outcome"] == "cancelled" for p in parsed),
         "step cancelled count")
    need(obj["outcomes"]["failed"] == sum(p["outcome"] == "failed" for p in parsed),
         "step failed count")
    need(sum(obj["outcomes"].values()) == len(parsed), "step outcomes sum")
    need(obj["cancels"] == sum(p["outcome"] == "cancelled" for p in parsed), "step cancels")
    need(obj["S"] == len(parsed) - obj["cancels"], "step S")
    for field in ("proposed", "reached", "accepted", "committed", "wasted"):
        src = "K" if field == "proposed" else field
        need(obj[field] == sum(p[src] for p in completed), f"step.{field} slot sum")
    need(obj["verify_rows"] == sum(p["M"] for p in completed), "step.verify_rows slot sum")
    need(obj["verify_rows"] == obj["committed"] + obj["wasted"],
         "step verify_rows != committed + wasted")
    need(obj["accepted"] <= obj["reached"] <= obj["proposed"],
         "step accepted/reached/proposed order")
    need(obj["reached"] <= obj["committed"] <= obj["verify_rows"],
         "step reached/committed/verify_rows order")
    for k in ("all_accepted", "rejected", "truncated", "plain"):
        need(obj["outcomes"][k] == sum(p["outcome"] == k for p in completed),
             f"step.outcomes.{k} sum")
    need(obj["wall_ms"] >= 0.0 and obj["committed_per_ms"] >= 0.0, "step rates")
    expected_rate = 0.0 if obj["wall_ms"] == 0 else obj["committed"] / obj["wall_ms"]
    need(abs(obj["committed_per_ms"] - expected_rate) <= 1e-4, "step committed_per_ms")
    proxy = 0.0 if obj["committed"] == 0 else obj["verify_rows"] / obj["committed"]
    need(abs(obj["row_proxy_value"] - proxy) <= 1e-4, "step row proxy")
    need(sum(obj["rejection_depth_hist"]) + obj["rejection_depth_overflow"] ==
         obj["outcomes"]["rejected"], "step rejection depth sum")
    return "step", health


def check_counts(obj, prefix, require_decode=False):
    keys = ["proposed", "reached", "accepted", "committed", "verify_rows", "wasted",
            "all_accepted", "rejected", "truncated", "plain", "cancelled", "failed_streams"]
    if require_decode:
        keys += ["steps", "decode_steps", "decode_streams", "spec_streams", "plain_streams",
                 "failed_steps"]
    for k in keys:
        need(k in obj, f"{prefix} missing {k}")
        nonneg_int(obj[k], f"{prefix}.{k}")
    for k in ("draft_ms", "draft_gen_ms", "verify_ms", "rollback_ms", "wall_ms",
              "committed_per_ms"):
        need(k in obj, f"{prefix} missing {k}")
        nonneg_num(obj[k], f"{prefix}.{k}")
    need(obj["draft_gen_ms"] <= obj["draft_ms"] + 1e-6, f"{prefix}.draft_gen_ms > draft_ms")
    expected = 0.0 if obj["wall_ms"] == 0 else obj["committed"] / obj["wall_ms"]
    need(abs(obj["committed_per_ms"] - expected) <= 1e-4, f"{prefix}.committed_per_ms")
    need(obj["accepted"] <= obj["reached"] <= obj["proposed"],
         f"{prefix} accepted/reached/proposed order")


def check_slot_stats(s, prefix, require_identity, require_gen=False):
    need(isinstance(s, dict), f"{prefix} must object")
    if require_identity:
        need(isinstance(s.get("slot"), int) and not isinstance(s.get("slot"), bool) and
             0 <= s["slot"] < 256, f"{prefix}.slot")
    if require_gen:
        need(isinstance(s.get("alloc_gen"), int) and not isinstance(s.get("alloc_gen"), bool) and
             s["alloc_gen"] >= 0, f"{prefix}.alloc_gen")
    for k in SLOT_FIELDS:
        need(k in s, f"{prefix} missing {k}")
        nonneg_int(s[k], f"{prefix}.{k}")
    need(s["accepted"] <= s["reached"] <= s["proposed"], f"{prefix} count order")
    need(s["reached"] <= s["committed"] <= s["verify_rows"], f"{prefix} commit order")
    need(s["verify_rows"] == s["committed"] + s["wasted"], f"{prefix} waste mismatch")


def reconcile_slot_gens(slots, gens, generation_overflow, prefix):
    slot_fields = SLOT_FIELDS
    physical = {}
    for i, s in enumerate(slots):
        need(isinstance(s, dict), f"{prefix}.slots[{i}] object")
        check_slot_stats(s, f"{prefix}.slots[{i}]", True)
        need(s["slot"] not in physical, f"{prefix}.slots duplicate slot {s['slot']}")
        physical[s["slot"]] = s
    gen_sum = {}
    seen_keys = set()
    for i, s in enumerate(gens):
        need(isinstance(s, dict), f"{prefix}.generations[{i}] object")
        check_slot_stats(s, f"{prefix}.generations[{i}]", True, True)
        key = (s["slot"], s["alloc_gen"])
        need(key not in seen_keys, f"{prefix}.generations duplicate {key}")
        seen_keys.add(key)
        acc = gen_sum.setdefault(s["slot"], {k: 0 for k in slot_fields})
        for k in slot_fields:
            acc[k] += s[k]
    if generation_overflow == 0:
        need(set(physical.keys()) == set(gen_sum.keys()),
             f"{prefix} generations slot set differs from physical slots")
        for slot, p in physical.items():
            for k in slot_fields:
                need(p[k] == gen_sum[slot][k],
                     f"{prefix} generations sum mismatch slot {slot} {k}")
    return physical


def check_total_slot_sums(obj, physical, prefix):
    for k in ("proposed", "reached", "accepted", "committed", "verify_rows", "wasted",
              "all_accepted", "rejected", "truncated", "plain", "failed_streams",
              "spec_streams", "plain_streams"):
        need(obj[k] == sum(s[k] for s in physical.values()),
             f"{prefix} physical slot sum mismatch {k}")
    need(obj["decode_streams"] == sum(s["steps"] for s in physical.values()),
         f"{prefix} physical slot steps != decode_streams")
    need(obj["cancelled"] >= sum(s["cancelled"] for s in physical.values()),
         f"{prefix} physical slot cancelled > total")


def check_by_s_totals(obj, groups, prefix):
    for k in ("decode_streams", "spec_streams", "plain_streams",
              "failed_streams", "proposed", "reached", "accepted", "committed",
              "verify_rows", "wasted", "all_accepted", "rejected", "truncated", "plain"):
        need(obj[k] == sum(g[k] for g in groups.values()),
             f"{prefix} by_S sum mismatch {k}")


def check_aggregate(obj, raw):
    required = (
        "schema", "event", "run", "rank", "aggregate_id", "steps", "decode_steps",
        "decode_streams", "spec_streams", "plain_streams", "proposed", "reached",
        "accepted", "committed", "verify_rows", "wasted", "all_accepted", "rejected",
        "truncated", "plain", "cancelled", "failed_streams", "failed_steps",
        "draft_ms", "draft_gen_ms", "verify_ms", "rollback_ms", "wall_ms",
        "committed_per_ms", "generation_overflow", "aggregate_overflow",
        "detail_chunks", "detail_dropped", "device_elapsed_ms", "timing_scope",
        "expert_traffic", "row_proxy", "row_proxy_value", "proposed_by_pos",
        "reached_by_pos", "accepted_by_pos", "cond_survival_by_pos",
        "rejection_depth_hist", "rejection_depth_overflow", "pos_overflow",
        "by_S", "buckets", "slots", "generations",
    ) + HEALTH_KEYS
    if obj["event"] == "drain":
        required += ("complete",)
    for k in required:
        need(k in obj, f"aggregate missing {k}")
    nonneg_int(obj["aggregate_id"], "aggregate.aggregate_id")
    need(obj["aggregate_id"] >= 1, "aggregate.aggregate_id must be positive")
    need(isinstance(obj.get("complete", True), bool), "aggregate.complete bool")
    need(obj["device_elapsed_ms"] is None, "aggregate.device_elapsed_ms null")
    need(obj["timing_scope"] == "host_wall_no_added_sync", "aggregate.timing_scope")
    need(obj["expert_traffic"] == "unavailable", "aggregate.expert_traffic")
    need(obj["row_proxy"] == "verify_rows_per_committed_tok", "aggregate.row_proxy")
    nonneg_num(obj["row_proxy_value"], "aggregate.row_proxy_value")
    health = check_health(obj, "aggregate")
    nonneg_int(obj["generation_overflow"], "aggregate.generation_overflow")
    nonneg_int(obj["aggregate_overflow"], "aggregate.aggregate_overflow")
    need(obj["aggregate_overflow"] in (0, 1), "aggregate.aggregate_overflow not 0/1")
    nonneg_int(obj["detail_chunks"], "aggregate.detail_chunks")
    if obj["aggregate_overflow"] == 0:
        need(isinstance(obj["detail_dropped"], int) and not isinstance(obj["detail_dropped"], bool)
             and obj["detail_dropped"] == 0, "inline aggregate detail_dropped must be 0")
        need(obj["detail_chunks"] == 0, "inline aggregate detail_chunks")
    else:
        need(obj["detail_chunks"] > 0, "aggregate overflow without detail chunks")
        need(obj["detail_dropped"] is None,
             "summary-first aggregate must report detail_dropped as null (unknown until end)")
    proxy = 0.0 if obj["committed"] == 0 else obj["verify_rows"] / obj["committed"]
    need(abs(obj["row_proxy_value"] - proxy) <= 1e-4, "aggregate row proxy")
    check_counts(obj, "aggregate", require_decode=True)
    check_stream_invariants(obj, "aggregate")
    positions = check_positions(obj, "aggregate")
    check_hist(obj, "aggregate")
    ov = check_overflow(obj, "aggregate")
    check_overflow_sums(obj, positions, ov, "aggregate")
    need(sum(obj["rejection_depth_hist"]) + obj["rejection_depth_overflow"] ==
         obj["rejected"], "aggregate rejection depth sum")
    for field in ("by_S", "buckets"):
        need(isinstance(obj[field], dict), f"aggregate.{field} object")
    need(set(obj["buckets"].keys()) == set(BUCKET_KEYS), "aggregate bucket keys")
    for name, group in obj["buckets"].items():
        check_counts(group, f"aggregate.buckets.{name}")
        for k in ("steps", "decode_streams", "spec_streams", "plain_streams",
                  "failed_streams", "failed_steps", "cancelled"):
            need(k in group, f"aggregate.buckets.{name} missing {k}")
            nonneg_int(group[k], f"aggregate.buckets.{name}.{k}")
    for name, group in obj["by_S"].items():
        need(name.isdigit() and 1 <= int(name) <= 256, f"bad by_S key {name}")
        for k in ("steps", "decode_streams", "spec_streams", "plain_streams",
                  "failed_streams", "failed_steps", "cancelled",
                  "proposed", "accepted", "committed", "reached",
                  "verify_rows", "wasted", "all_accepted", "rejected",
                  "truncated", "draft_ms", "draft_gen_ms", "verify_ms",
                  "rollback_ms", "wall_ms", "committed_per_ms"):
            need(k in group, f"aggregate.by_S.{name} missing {k}")
        check_counts(group, f"aggregate.by_S.{name}")
    need(isinstance(obj["slots"], list), "aggregate.slots list")
    need(isinstance(obj["generations"], list), "aggregate.generations list")
    if obj["aggregate_overflow"] == 0:
        need(not obj["by_S"] is None, "aggregate by_S")
        physical = reconcile_slot_gens(obj["slots"], obj["generations"],
                                       obj["generation_overflow"], "aggregate")
        check_total_slot_sums(obj, physical, "aggregate")
        check_by_s_totals(obj, obj["by_S"], "aggregate")
    else:
        need(obj["by_S"] == {} and obj["slots"] == [] and obj["generations"] == [],
             "aggregate split summary must have empty detail lists")
    return obj["event"], health


def check_detail(obj, raw):
    required = ("schema", "event", "run", "rank", "aggregate_id", "detail_index",
                "detail_total", "kind", "key", "value")
    for k in required:
        need(k in obj, f"detail missing {k}")
    need(len(raw) <= 4097, "detail frame exceeds bounded size")
    nonneg_int(obj["aggregate_id"], "detail.aggregate_id")
    need(obj["aggregate_id"] >= 1, "detail.aggregate_id positive")
    idx = nonneg_int(obj["detail_index"], "detail.detail_index")
    total = nonneg_int(obj["detail_total"], "detail.detail_total")
    need(total >= 1 and idx < total, "detail index/total")
    kind = obj["kind"]
    need(kind in DETAIL_KINDS, f"detail bad kind {kind!r}")
    key = obj["key"]
    need(isinstance(key, str) and key, "detail key must nonempty string")
    val = obj["value"]
    need(isinstance(val, dict), "detail value must object")
    if kind == "by_S":
        need(key.isdigit() and 1 <= int(key) <= 256, f"detail bad by_S key {key!r}")
        for k in ("steps", "decode_streams"):
            need(k in val, f"detail by_S missing {k}")
            nonneg_int(val[k], f"detail by_S.{k}")
        check_counts(val, "detail.by_S")
        need(val["spec_streams"] == val["all_accepted"] + val["rejected"] + val["truncated"],
             "detail by_S spec partition")
        need(val["plain_streams"] == val["plain"], "detail by_S plain partition")
    else:
        if kind == "generation":
            check_slot_stats(val, f"detail.{kind}", True, True)
            need(isinstance(val.get("alloc_gen"), int) and not isinstance(val["alloc_gen"], bool),
                 "detail.generation missing alloc_gen")
        else:
            check_slot_stats(val, f"detail.{kind}", True, False)
        slot = val["slot"]
        if kind == "slot":
            need(key == str(slot), "detail slot key mismatch")
        else:
            need(key == f"{slot}:{val['alloc_gen']}", "detail generation key mismatch")
    return {
        "agg": obj["aggregate_id"], "index": idx, "total": total,
        "kind": kind, "key": key, "value": val,
    }


def check_end(obj, raw):
    required = ("schema", "event", "run", "rank", "aggregate_id", "detail_chunks",
                "detail_sent", "detail_dropped", "summary_written") + HEALTH_KEYS
    for k in required:
        need(k in obj, f"end missing {k}")
    need(len(raw) <= 4097, "end frame exceeds bounded size")
    nonneg_int(obj["aggregate_id"], "end.aggregate_id")
    need(obj["aggregate_id"] >= 1, "end.aggregate_id positive")
    chunks = nonneg_int(obj["detail_chunks"], "end.detail_chunks")
    sent = nonneg_int(obj["detail_sent"], "end.detail_sent")
    dropped = nonneg_int(obj["detail_dropped"], "end.detail_dropped")
    need(sent + dropped == chunks, "end detail_sent + detail_dropped != detail_chunks")
    need(isinstance(obj["summary_written"], bool), "end.summary_written bool")
    health = check_health(obj, "end")
    return {
        "agg": obj["aggregate_id"], "chunks": chunks, "sent": sent,
        "dropped": dropped, "summary_written": obj["summary_written"], "health": health,
    }


def new_agg(aid):
    return {
        "id": aid, "summary": None, "chunks": None, "detail_first": False,
        "received": {}, "end": None, "closed": False,
    }


def reconcile_details(summary, details, dropped, prefix):
    chunks = summary["detail_chunks"]
    need(chunks == len(details) + dropped, f"{prefix} detail chunk count mismatch")
    if dropped == 0:
        need([d["index"] for d in details] == list(range(chunks)),
             f"{prefix} detail indices must cover 0..chunks-1")
        by_s = {}
        slots = []
        gens = []
        seen_keys = set()
        for d in details:
            key = (d["kind"], d["key"])
            need(key not in seen_keys, f"{prefix} duplicate detail {key}")
            seen_keys.add(key)
            if d["kind"] == "by_S":
                by_s[str(d["key"])] = d["value"]
            elif d["kind"] == "slot":
                slots.append(d["value"])
            else:
                gens.append(d["value"])
        physical = reconcile_slot_gens(slots, gens, summary["generation_overflow"],
                                       f"{prefix}.detail")
        check_total_slot_sums(summary, physical, f"{prefix}.detail")
        check_by_s_totals(summary, by_s, f"{prefix}.detail")
    else:
        seen = set()
        for d in details:
            key = (d["kind"], d["key"])
            need(key not in seen, f"{prefix} duplicate detail survivor {key}")
            seen.add(key)


def finish_agg(st, missing, reason):
    if st is None or st["closed"]:
        return missing
    st["closed"] = True
    chunks = st["chunks"]
    if chunks is None and st["summary"] is not None:
        chunks = st["summary"]["detail_chunks"]
    if chunks is None:
        chunks = next((d["total"] for d in st["received"].values()), 0)
    got = len(st["received"])
    missing += max(0, chunks - got)
    return missing


def validate_stats(raw_lines):
    count = 0
    events = []
    missing_details = 0
    health_prev = {}
    agg_runs = {}

    def run_state(run):
        return agg_runs.setdefault(run, {"last": 0, "cur": None, "closed": set()})

    def close_current(run, reason):
        nonlocal missing_details
        st = agg_runs.get(run)
        if st is not None and st["cur"] is not None:
            missing_details = finish_agg(st["cur"], missing_details, reason)
            st["cur"] = None

    for lineno, raw in enumerate(raw_lines, 1):
        need(raw.endswith("\n"), f"line {lineno} missing newline")
        body = raw[:-1]
        need(body and "\n" not in body and "\r" not in body, f"line {lineno} not single line")
        need(body.startswith("{") and body.endswith("}"), f"line {lineno} not bare JSON object")
        need('": ' not in body and ', "' not in body, f"line {lineno} not compact JSON")
        for bad in FORBIDDEN_RAW:
            need(bad not in body, f"line {lineno} contains forbidden token {bad!r}")
        try:
            obj = json.loads(body, parse_constant=lambda x: (_ for _ in ()).throw(Invalid(x)))
        except Exception as exc:
            raise Invalid(f"line {lineno} invalid JSON: {exc}") from exc
        need(isinstance(obj, dict), f"line {lineno} not object")
        check_keys_recursive(obj, f"line{lineno}")
        need(obj.get("schema") == SCHEMA, f"line {lineno} schema")
        need(RUN_RE.match(obj.get("run", "")), f"line {lineno} run")
        need(obj.get("rank") == 0, f"line {lineno} rank")
        run = obj["run"]
        st = run_state(run)
        event = obj.get("event")
        need(event in ("step", "periodic", "drain", "aggregate_detail", "aggregate_end"),
             f"line {lineno} event {event!r}")
        if event == "step":
            close_current(run, "step")
            ev, health = check_step(obj, body)
        elif event == "aggregate_detail":
            d = check_detail(obj, body)
            aid = d["agg"]
            need(aid >= st["last"], f"line {lineno} stale aggregate_id {aid}")
            if aid > st["last"]:
                close_current(run, "new_detail")
                st["cur"] = new_agg(aid)
                st["last"] = aid
            cur = st["cur"]
            need(cur is not None and cur["id"] == aid, f"line {lineno} detail id mismatch")
            need(cur["end"] is None, f"line {lineno} detail after aggregate_end")
            if cur["summary"] is not None:
                need(cur["chunks"] == d["total"], f"line {lineno} detail_total != summary chunks")
            elif cur["chunks"] is None and not cur["received"]:
                cur["chunks"] = d["total"]
            need(cur["chunks"] == d["total"], f"line {lineno} detail_total changed")
            if cur["summary"] is None:
                cur["detail_first"] = True
            need(d["index"] not in cur["received"], f"line {lineno} duplicate detail index")
            cur["received"][d["index"]] = d
            ev = "detail"
            health = None
        elif event == "aggregate_end":
            e = check_end(obj, body)
            aid = e["agg"]
            need(aid >= st["last"], f"line {lineno} stale end aggregate_id {aid}")
            if aid > st["last"]:
                close_current(run, "new_end")
                st["cur"] = new_agg(aid)
                st["last"] = aid
            cur = st["cur"]
            need(cur is not None and cur["id"] == aid, f"line {lineno} end id mismatch")
            need(cur["end"] is None, f"line {lineno} duplicate aggregate_end")
            if cur["chunks"] is not None:
                need(cur["chunks"] == e["chunks"], f"line {lineno} end chunks mismatch")
            cur["chunks"] = e["chunks"]
            has_summary = cur["summary"] is not None
            need(e["summary_written"] == has_summary,
                 f"line {lineno} end summary_written disagrees with observed summary")
            got = len(cur["received"])
            need(got == e["sent"], f"line {lineno} end detail_sent != received details")
            need(e["sent"] + e["dropped"] == e["chunks"],
                 f"line {lineno} end detail accounting")
            details = [cur["received"][i] for i in sorted(cur["received"])]
            if cur["summary"] is not None:
                reconcile_details(cur["summary"], details, e["dropped"], f"line {lineno}")
            else:
                seen = set()
                for d in details:
                    key = (d["kind"], d["key"])
                    need(key not in seen, f"line {lineno} duplicate orphan detail {key}")
                    seen.add(key)
            cur["end"] = e
            missing_details = finish_agg(cur, missing_details, "end")
            st["closed"].add(aid)
            st["cur"] = None
            ev = "end"
            health = e["health"]
        else:
            close_current(run, "aggregate")
            ev, health = check_aggregate(obj, body)
            aid = obj["aggregate_id"]
            need(aid > st["last"], f"line {lineno} aggregate_id not strictly increasing")
            need(aid not in st["closed"], f"line {lineno} aggregate_id reused")
            st["last"] = aid
            if obj["aggregate_overflow"] == 1:
                cur = new_agg(aid)
                cur["summary"] = obj
                cur["chunks"] = obj["detail_chunks"]
                st["cur"] = cur
        if health is not None:
            check_monotone(health_prev.get(run), health, lineno)
            health_prev[run] = health
        events.append((lineno, ev))
        count += 1
    for run in list(agg_runs):
        close_current(run, "eof")
    need(count > 0, "no JSON lines")
    return count, events, missing_details

def validate(raw_lines):
    count, events, _ = validate_stats(raw_lines)
    return count, events


def self_test():
    def health(attempted=0, written=0, frames=0, fails=0, bytes_a=0, bytes_w=0,
               bytes_d=0, failed=False, errno=0, partial=0, configured=True,
               active=False, owner=True):
        return {
            "output_configured": configured, "output_active": active,
            "exclusive_owner": owner, "output_failed": failed, "output_errno": errno,
            "write_failures": fails, "frames_dropped": frames,
            "dropped_records": frames + fails, "records_attempted": attempted,
            "records_written": written, "bytes_attempted": bytes_a,
            "bytes_written": bytes_w, "bytes_dropped": bytes_d,
            "partial_messages": partial,
        }

    def base_step():
        o = {
            "schema": SCHEMA, "event": "step", "run": "0123456789abcdef", "rank": 0,
            "engine_steps": 1, "step": 1, "S": 0, "plan_rows": 1, "verify_rows": 0,
            "proposed": 0, "reached": 0, "accepted": 0, "committed": 0, "wasted": 0,
            "draft_ms": 0.0, "draft_gen_ms": 0.0, "verify_ms": 0.0, "rollback_ms": 0.0,
            "wall_ms": 0.0, "committed_per_ms": 0.0,
            "device_elapsed_ms": None, "timing_scope": "host_wall_no_added_sync",
            "expert_traffic": "unavailable", "row_proxy": "verify_rows_per_committed_tok",
            "row_proxy_value": 0.0, "proposed_by_pos": [], "reached_by_pos": [],
            "accepted_by_pos": [], "cond_survival_by_pos": [],
            "rejection_depth_hist": [0] * 16, "rejection_depth_overflow": 0,
            "pos_overflow": {"proposed": 0, "reached": 0, "accepted": 0},
            "outcomes": {"all_accepted": 0, "rejected": 0, "truncated": 0, "plain": 0,
                         "cancelled": 0, "failed": 0},
            "slots": [], "ok": True, "status": 0, "cancels": 0,
        }
        o.update(health())
        return o

    def line(o):
        return json.dumps(o, separators=(",", ":")) + "\n"

    validate([line(base_step())])
    bad_health = [
        lambda o: o.__setitem__("write_failures", 1),
        lambda o: o.__setitem__("output_failed", True),
        lambda o: (o.__setitem__("output_failed", True),
                   o.__setitem__("output_errno", 28)),
        lambda o: o.__setitem__("frames_dropped", 1),
        lambda o: o.__setitem__("partial_messages", 1),
        lambda o: (o.update(health(attempted=1, written=0, frames=0, fails=1, failed=True,
                                   errno=5, partial=1)),
                   o.__setitem__("partial_messages", 2)),
        lambda o: (o.update(health(attempted=1, written=1, frames=0, bytes_a=4,
                                   bytes_w=4, bytes_d=1))),
        lambda o: (o.update(health(attempted=2, written=1, frames=0, bytes_a=1,
                                   bytes_w=1, bytes_d=0, configured=False,
                                   active=False, owner=True))),
    ]
    for mutate in bad_health:
        bad = base_step()
        mutate(bad)
        try:
            validate([line(bad)])
        except Invalid:
            continue
        raise SystemExit("self-test failed to reject health mutation")
    partial_ok = base_step()
    partial_ok.update(health(attempted=1, written=0, fails=1, failed=True, errno=5,
                             bytes_a=10, bytes_w=4, bytes_d=6, partial=1))
    validate([line(partial_ok)])
    for bad_fail in (
        dict(failed=True, errno=5, fails=1, attempted=1, written=0, bytes_a=10, bytes_d=4),
        dict(failed=True, errno=0, fails=1, attempted=1, written=0, bytes_a=4, bytes_d=4),
        dict(partial=1, failed=True, errno=5, fails=1, attempted=1, written=0,
             bytes_a=10, bytes_w=4, bytes_d=6),
    ):
        bad = base_step()
        bad.update(health(**bad_fail))
        if bad["partial_messages"] == 1:
            bad["partial_messages"] = 2
        try:
            validate([line(bad)])
            raise SystemExit("self-test failed to reject failure/partial accounting")
        except Invalid:
            pass
    # Monotonic health across consecutive records.
    h0 = base_step()
    h0.update(health(attempted=2, written=1, frames=1, bytes_a=10, bytes_w=4, bytes_d=6))
    h1 = base_step()
    h1.update(health(attempted=1, written=1, frames=0, bytes_a=4, bytes_w=4, bytes_d=0))
    try:
        validate([line(h0), line(h1)])
        raise SystemExit("self-test failed to reject decreasing health")
    except Invalid:
        pass
    fail0 = base_step()
    fail0.update(health(attempted=1, written=0, fails=1, failed=True, errno=32,
                        bytes_a=4, bytes_d=4))
    fail_clear = base_step()
    fail_clear.update(health(attempted=2, written=2, bytes_a=8, bytes_w=8, bytes_d=0))
    for bad_fail in (fail_clear,):
        try:
            validate([line(fail0), line(bad_fail)])
            raise SystemExit("self-test failed to reject cleared failure")
        except Invalid:
            pass
    # Position overflow sum and stop semantics gates.
    for mut in (
        lambda o: o.update({"proposed_by_pos": [1], "reached_by_pos": [1],
                            "accepted_by_pos": [1], "cond_survival_by_pos": [1.0],
                            "proposed": 2, "reached": 2, "accepted": 2,
                            "committed": 2, "verify_rows": 2, "wasted": 0}),
    ):
        bad = base_step()
        mut(bad)
        try:
            validate([line(bad)])
            raise SystemExit("self-test failed to reject overflow sum")
        except Invalid:
            pass
    # Split aggregate with summary first, details with id/index/total, end.
    def group(active=False):
        return {"steps": 1 if active else 0, "decode_streams": 1 if active else 0,
                "spec_streams": 0, "plain_streams": 1 if active else 0,
                "failed_streams": 0, "failed_steps": 0,
                "proposed": 0, "reached": 0, "accepted": 0,
                "committed": 1 if active else 0, "verify_rows": 1 if active else 0,
                "wasted": 0, "all_accepted": 0, "rejected": 0,
                "truncated": 0, "plain": 1 if active else 0, "cancelled": 0,
                "draft_ms": 0.0, "draft_gen_ms": 0.0, "verify_ms": 0.0,
                "rollback_ms": 0.0, "wall_ms": 1.0 if active else 0.0,
                "committed_per_ms": 1.0 if active else 0.0}

    def detail(aid=1, index=0, total=1, val=None, kind="by_S", key="1"):
        return {"schema": SCHEMA, "event": "aggregate_detail", "run": "0123456789abcdef",
                "rank": 0, "aggregate_id": aid, "detail_index": index,
                "detail_total": total, "kind": kind, "key": key,
                "value": group(False) if val is None else val}

    def agg(split=False, aid=1, chunks=0, by_s_inline=None, h=None):
        o = {
            "schema": SCHEMA, "event": "periodic", "run": "0123456789abcdef", "rank": 0,
            "aggregate_id": aid, "engine_steps": 1, "steps": 1, "decode_steps": 0,
            "decode_streams": 0, "spec_streams": 0, "plain_streams": 0,
            "failed_streams": 0, "proposed": 0, "reached": 0, "accepted": 0,
            "committed": 0, "verify_rows": 0, "wasted": 0, "all_accepted": 0,
            "rejected": 0, "truncated": 0, "plain": 0, "cancelled": 0, "failed_steps": 0,
            "draft_ms": 0.0, "draft_gen_ms": 0.0, "verify_ms": 0.0, "rollback_ms": 0.0,
            "wall_ms": 0.0, "committed_per_ms": 0.0,
            "generation_overflow": 0, "aggregate_overflow": 1 if split else 0,
            "detail_chunks": chunks,
            "detail_dropped": None if split else 0,
            "device_elapsed_ms": None, "timing_scope": "host_wall_no_added_sync",
            "expert_traffic": "unavailable", "row_proxy": "verify_rows_per_committed_tok",
            "row_proxy_value": 0.0, "proposed_by_pos": [], "reached_by_pos": [],
            "accepted_by_pos": [], "cond_survival_by_pos": [],
            "rejection_depth_hist": [0] * 16, "rejection_depth_overflow": 0,
            "pos_overflow": {"proposed": 0, "reached": 0, "accepted": 0},
            "by_S": {} if split else (by_s_inline if by_s_inline is not None else {"1": group()}),
            "buckets": {k: group() for k in BUCKET_KEYS},
            "slots": [], "generations": [],
        }
        o.update(h or health())
        return o

    def end(aid=1, chunks=1, sent=1, dropped=0, summary_written=True, h=None):
        o = {"schema": SCHEMA, "event": "aggregate_end", "run": "0123456789abcdef",
             "rank": 0, "aggregate_id": aid, "detail_chunks": chunks,
             "detail_sent": sent, "detail_dropped": dropped,
             "summary_written": summary_written}
        o.update(h or health())
        return o

    validate([line(agg())])
    validate([line(agg(split=True, chunks=1)),
              line(detail(index=0, total=1)),
              line(end(chunks=1, sent=1))])
    # Interrupted aggregate (no end) followed by next step: accepted, missing counted.
    c, _, miss = validate_stats(
        [line(agg(split=True, chunks=3)),
         line(detail(index=0, total=3)),
         line(base_step())])
    need(c == 3 and miss == 2, "self-test interrupted aggregate missing count")
    # Summary frame lost: orphan details + end recover with summary_written false.
    c, _, miss = validate_stats(
        [line(detail(index=0, total=1)),
         line(end(chunks=1, sent=1, summary_written=False))])
    need(c == 2 and miss == 0, "self-test orphan detail recovery")
    # Missing detail + end claiming drop: received count must match sent.
    try:
        validate([line(agg(split=True, chunks=2)),
                  line(detail(index=0, total=2)),
                  line(end(chunks=2, sent=2, dropped=0))])
        raise SystemExit("self-test failed to reject missing detail before end")
    except Invalid:
        pass
    c, _, miss = validate_stats([line(agg(split=True, chunks=2)),
                                 line(detail(index=0, total=2)),
                                 line(end(chunks=2, sent=1, dropped=1))])
    need(c == 3 and miss == 1, "self-test dropped detail missing count")
    bad_sets = [
        [line(detail(index=0, total=1)), line(agg(split=True, chunks=1))],
        [line(agg(split=True, chunks=1)), line(detail(index=0, total=1)),
         line(detail(index=0, total=1)), line(end())],
        [line(agg(split=True, chunks=1)), line(detail(index=0, total=2)), line(end(chunks=2, sent=1, dropped=1))],
        [line(agg(split=True, chunks=1)), line(detail(index=0, total=1)), line(end()),
         line(detail(index=1, total=1))],
        [line(agg(split=True, chunks=1)), line(detail(index=0, total=1)),
         line(end(summary_written=False))],
        [line(detail(index=0, total=1)), line(end(summary_written=True))],
        [line(agg(split=True, chunks=1)), line(detail(index=0, total=1)), line(end()),
         line(agg(split=True, aid=1, chunks=1))],
    ]
    for lines in bad_sets:
        try:
            validate(lines)
            raise SystemExit("self-test failed to reject malformed split aggregate")
        except Invalid:
            pass
    # Inline aggregate with non-empty detail list still reconciles physical/gens.
    bad_inline = agg()
    bad_inline["by_S"] = {"1": group(True)}
    bad_inline["slots"] = []
    try:
        validate([line(bad_inline)])
        raise SystemExit("self-test failed to reject inline by_S mismatch")
    except Invalid:
        pass
    print("OK self-test")


def main():
    if len(sys.argv) > 2:
        raise SystemExit("usage: validate_telemetry_json.py [jsonl|--self-test]")
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        self_test()
        return
    data = open(sys.argv[1], "rb").read() if len(sys.argv) == 2 else sys.stdin.buffer.read()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SystemExit(f"invalid utf-8: {exc}")
    lines = text.splitlines(keepends=True)
    try:
        count, events, missing_details = validate_stats(lines)
    except Invalid as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(f"OK lines={count} steps={sum(e == 'step' for _, e in events)} "
          f"periodic={sum(e == 'periodic' for _, e in events)} "
          f"detail={sum(e == 'detail' for _, e in events)} "
          f"end={sum(e == 'end' for _, e in events)} "
          f"drain={sum(e == 'drain' for _, e in events)} "
          f"missing_detail={missing_details}")


if __name__ == "__main__":
    main()
