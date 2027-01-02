#!/usr/bin/env python3
"""Strict shape/privacy/consistency validator for halomesh.spec_telemetry.v1 JSONL."""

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


class Invalid(Exception):
    pass


def need(cond, msg):
    if not cond:
        raise Invalid(msg)


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def nonneg_int(v, name):
    need(isinstance(v, int) and not isinstance(v, bool) and v >= 0, f"{name} must be nonnegative int")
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
    need(isinstance(obj.get("output_failed"), bool), f"{prefix}.output_failed must bool")
    nonneg_int(obj.get("output_errno"), f"{prefix}.output_errno")
    nonneg_int(obj.get("write_failures"), f"{prefix}.write_failures")
    nonneg_int(obj.get("dropped_records"), f"{prefix}.dropped_records")
    need(obj["dropped_records"] >= obj["write_failures"],
         f"{prefix}.dropped_records < write_failures")
    if obj["output_failed"]:
        need(obj["write_failures"] >= 1, f"{prefix}.output_failed without write_failures")
        need(obj["output_errno"] > 0, f"{prefix}.output_failed without errno")
    else:
        need(obj["write_failures"] == 0, f"{prefix}.write_failures without output_failed")
        need(obj["output_errno"] == 0, f"{prefix}.output_errno without output_failed")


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
    need(K <= M, f"{prefix}.slots[{idx}] K>M")
    if K == 0:
        need(M >= 1 and reached == 0 and accepted == 0 and committed == 1 and
             wasted == M - 1, f"{prefix}.slots[{idx}] plain invariant")
        need(out == "plain", f"{prefix}.slots[{idx}] K0 must be plain")
    else:
        need(M == K + 1, f"{prefix}.slots[{idx}] M must equal K+1")
        need(reached <= K and accepted <= reached and accepted <= committed,
             f"{prefix}.slots[{idx}] count order")
        need(committed <= M and wasted == M - committed, f"{prefix}.slots[{idx}] waste invariant")
        if out == "all_accepted":
            need(accepted == K and reached == K and committed == K + 1,
                 f"{prefix}.slots[{idx}] all_accepted invariant")
        elif out == "rejected":
            need(reached == accepted + 1 and accepted < K and committed == accepted + 1,
                 f"{prefix}.slots[{idx}] rejected invariant")
            need(isinstance(s.get("reject_depth"), int) and not isinstance(s["reject_depth"], bool)
                 and s["reject_depth"] == accepted, f"{prefix}.slots[{idx}] reject_depth invariant")
        elif out == "truncated":
            need(reached == accepted and committed == accepted and committed <= K,
                 f"{prefix}.slots[{idx}] truncated invariant")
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


def check_step(obj, raw):
    required = (
        "schema", "event", "run", "rank", "engine_steps", "step", "S", "plan_rows",
        "verify_rows", "proposed", "reached", "accepted", "committed", "wasted",
        "draft_ms", "draft_gen_ms", "verify_ms", "rollback_ms", "wall_ms",
        "committed_per_ms", "dropped_records", "output_failed", "output_errno",
        "write_failures", "device_elapsed_ms", "timing_scope",
        "expert_traffic", "row_proxy", "row_proxy_value", "proposed_by_pos",
        "reached_by_pos", "accepted_by_pos", "cond_survival_by_pos",
        "rejection_depth_hist", "rejection_depth_overflow", "pos_overflow",
        "outcomes", "slots", "ok", "status", "cancels",
    )
    for k in required:
        need(k in obj, f"step missing {k}")
    for k in ("engine_steps", "step", "S", "plan_rows", "verify_rows", "proposed", "reached",
              "accepted", "committed", "wasted", "cancels"):
        nonneg_int(obj[k], f"step.{k}")
    for k in ("draft_ms", "draft_gen_ms", "verify_ms", "rollback_ms", "wall_ms",
              "committed_per_ms", "row_proxy_value"):
        nonneg_num(obj[k], f"step.{k}")
    check_health(obj, "step")
    need(obj["draft_gen_ms"] <= obj["draft_ms"] + 1e-6, "step draft_gen_ms > draft_ms")
    need(obj["device_elapsed_ms"] is None, "step.device_elapsed_ms must be null")
    need(obj["timing_scope"] == "host_wall_no_added_sync", "step.timing_scope")
    need(obj["expert_traffic"] == "unavailable", "step.expert_traffic")
    need(obj["row_proxy"] == "verify_rows_per_committed_tok", "step.row_proxy")
    need(isinstance(obj["ok"], bool), "step.ok must bool")
    need(isinstance(obj["status"], int) and not isinstance(obj["status"], bool), "step.status int")
    check_positions(obj, "step")
    check_hist(obj, "step")
    check_overflow(obj, "step")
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
    for k in ("all_accepted", "rejected", "truncated", "plain"):
        need(obj["outcomes"][k] == sum(p["outcome"] == k for p in completed),
             f"step.outcomes.{k} sum")
    need(obj["wall_ms"] >= 0.0 and obj["committed_per_ms"] >= 0.0, "step rates")
    expected_rate = 0.0 if obj["wall_ms"] == 0 else obj["committed"] / obj["wall_ms"]
    need(abs(obj["committed_per_ms"] - expected_rate) <= 1e-4,
         "step committed_per_ms")
    proxy = 0.0 if obj["committed"] == 0 else obj["verify_rows"] / obj["committed"]
    need(abs(obj["row_proxy_value"] - proxy) <= 1e-4, "step row proxy")
    need(sum(obj["rejection_depth_hist"]) + obj["rejection_depth_overflow"] ==
         obj["outcomes"]["rejected"], "step rejection depth sum")
    return "step"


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


def check_slot_stats(s, prefix, require_identity, require_gen=False):
    need(isinstance(s, dict), f"{prefix} must object")
    if require_identity:
        need(isinstance(s.get("slot"), int) and not isinstance(s.get("slot"), bool) and
             0 <= s["slot"] < 256, f"{prefix}.slot")
    if require_identity or require_gen:
        need(isinstance(s.get("alloc_gen"), int) and not isinstance(s.get("alloc_gen"), bool) and
             s["alloc_gen"] >= 0, f"{prefix}.alloc_gen")
    for k in SLOT_FIELDS:
        need(k in s, f"{prefix} missing {k}")
        nonneg_int(s[k], f"{prefix}.{k}")


def reconcile_slot_gens(slots, gens, generation_overflow, prefix):
    slot_fields = SLOT_FIELDS
    physical = {}
    for i, s in enumerate(slots):
        need(isinstance(s, dict), f"{prefix}.slots[{i}] object")
        need(isinstance(s.get("slot"), int) and not isinstance(s.get("slot"), bool) and
             0 <= s["slot"] < 256, f"{prefix}.slots[{i}].slot")
        need(s["slot"] not in physical, f"{prefix}.slots duplicate slot {s['slot']}")
        for k in slot_fields:
            need(k in s, f"{prefix}.slots[{i}] missing {k}")
            nonneg_int(s[k], f"{prefix}.slots[{i}].{k}")
        physical[s["slot"]] = s
    gen_sum = {}
    seen_keys = set()
    for i, s in enumerate(gens):
        need(isinstance(s, dict), f"{prefix}.generations[{i}] object")
        need(isinstance(s.get("slot"), int) and not isinstance(s.get("slot"), bool) and
             0 <= s["slot"] < 256, f"{prefix}.generations[{i}].slot")
        need(isinstance(s.get("alloc_gen"), int) and not isinstance(s.get("alloc_gen"), bool) and
             s["alloc_gen"] >= 0, f"{prefix}.generations[{i}].alloc_gen")
        key = (s["slot"], s["alloc_gen"])
        need(key not in seen_keys, f"{prefix}.generations duplicate {key}")
        seen_keys.add(key)
        for k in slot_fields:
            need(k in s, f"{prefix}.generations[{i}] missing {k}")
            nonneg_int(s[k], f"{prefix}.generations[{i}].{k}")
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
        "schema", "event", "run", "rank", "steps", "decode_steps", "decode_streams",
        "spec_streams", "plain_streams", "proposed", "reached", "accepted", "committed",
        "verify_rows", "wasted", "all_accepted", "rejected", "truncated", "plain",
        "cancelled", "failed_streams", "failed_steps", "draft_ms", "draft_gen_ms",
        "verify_ms", "rollback_ms", "wall_ms", "committed_per_ms", "dropped_records",
        "output_failed", "output_errno", "write_failures", "generation_overflow",
        "aggregate_overflow", "detail_chunks", "detail_dropped",
        "device_elapsed_ms", "timing_scope", "expert_traffic",
        "row_proxy", "row_proxy_value", "proposed_by_pos", "reached_by_pos",
        "accepted_by_pos", "cond_survival_by_pos", "rejection_depth_hist",
        "rejection_depth_overflow", "pos_overflow", "by_S", "buckets", "slots",
        "generations",
    )
    if obj["event"] == "drain":
        required += ("complete",)
    for k in required:
        need(k in obj, f"aggregate missing {k}")
    need(isinstance(obj.get("complete", True), bool), "aggregate.complete bool")
    need(obj["device_elapsed_ms"] is None, "aggregate.device_elapsed_ms null")
    need(obj["timing_scope"] == "host_wall_no_added_sync", "aggregate.timing_scope")
    need(obj["expert_traffic"] == "unavailable", "aggregate.expert_traffic")
    need(obj["row_proxy"] == "verify_rows_per_committed_tok", "aggregate.row_proxy")
    nonneg_num(obj["row_proxy_value"], "aggregate.row_proxy_value")
    check_health(obj, "aggregate")
    nonneg_int(obj["generation_overflow"], "aggregate.generation_overflow")
    nonneg_int(obj["aggregate_overflow"], "aggregate.aggregate_overflow")
    need(obj["aggregate_overflow"] in (0, 1), "aggregate.aggregate_overflow not 0/1")
    nonneg_int(obj["detail_chunks"], "aggregate.detail_chunks")
    nonneg_int(obj["detail_dropped"], "aggregate.detail_dropped")
    need(obj["detail_dropped"] <= obj["detail_chunks"], "aggregate detail drops > chunks")
    if obj["aggregate_overflow"] == 0:
        need(obj["detail_chunks"] == 0 and obj["detail_dropped"] == 0,
             "aggregate inline with detail chunks")
    else:
        need(obj["detail_chunks"] > 0, "aggregate overflow without detail chunks")
    proxy = 0.0 if obj["committed"] == 0 else obj["verify_rows"] / obj["committed"]
    need(abs(obj["row_proxy_value"] - proxy) <= 1e-4, "aggregate row proxy")
    check_counts(obj, "aggregate", require_decode=True)
    check_positions(obj, "aggregate")
    check_hist(obj, "aggregate")
    check_overflow(obj, "aggregate")
    need(sum(obj["rejection_depth_hist"]) + obj["rejection_depth_overflow"] ==
         obj["rejected"], "aggregate rejection depth sum")
    need(obj["decode_streams"] == obj["spec_streams"] + obj["plain_streams"] +
         obj["failed_streams"], "aggregate stream partition")
    for field in ("by_S", "buckets"):
        need(isinstance(obj[field], dict), f"aggregate.{field} object")
    need(set(obj["buckets"].keys()) == set(BUCKET_KEYS), "aggregate bucket keys")
    for name, group in obj["buckets"].items():
        check_counts(group, f"aggregate.buckets.{name}")
        for k in ("steps", "decode_streams"):
            need(k in group, f"aggregate.buckets.{name} missing {k}")
            nonneg_int(group[k], f"aggregate.buckets.{name}.{k}")
    for name, group in obj["by_S"].items():
        need(name.isdigit() and 1 <= int(name) <= 256, f"bad by_S key {name}")
        for k in ("steps", "decode_streams", "proposed", "accepted", "committed",
                  "verify_rows", "wasted", "spec_streams", "plain_streams",
                  "all_accepted", "rejected", "truncated", "draft_ms",
                  "draft_gen_ms", "verify_ms", "rollback_ms", "wall_ms",
                  "committed_per_ms"):
            need(k in group, f"aggregate.by_S.{name} missing {k}")
        check_counts(group, f"aggregate.by_S.{name}")
    need(isinstance(obj["slots"], list), "aggregate.slots list")
    need(isinstance(obj["generations"], list), "aggregate.generations list")
    if obj["aggregate_overflow"] == 0:
        physical = reconcile_slot_gens(obj["slots"], obj["generations"],
                                       obj["generation_overflow"], "aggregate")
        check_total_slot_sums(obj, physical, "aggregate")
        check_by_s_totals(obj, obj["by_S"], "aggregate")
    else:
        need(obj["by_S"] == {} and obj["slots"] == [] and obj["generations"] == [],
             "aggregate split summary must have empty detail lists")
    return obj["event"]


def check_detail(obj, raw):
    required = ("schema", "event", "run", "rank", "kind", "key", "value")
    for k in required:
        need(k in obj, f"detail missing {k}")
    need(len(raw) <= 4097, "detail frame exceeds bounded size")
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
        return ("by_S", int(key), val)
    if kind == "generation":
        check_slot_stats(val, f"detail.{kind}", True, True)
        need(isinstance(val.get("alloc_gen"), int) and not isinstance(val["alloc_gen"], bool),
             "detail.generation missing alloc_gen")
    else:
        check_slot_stats(val, f"detail.{kind}", False, False)
    slot = val["slot"]
    if kind == "slot":
        need(key == str(slot), "detail slot key mismatch")
    else:
        need(key == f"{slot}:{val['alloc_gen']}", "detail generation key mismatch")
    return (kind, key, val)


def reconcile_details(obj, pending):
    chunks = obj["detail_chunks"]
    dropped = obj["detail_dropped"]
    need(chunks == len(pending) + dropped, "aggregate detail chunk count mismatch")
    if obj["aggregate_overflow"] == 0:
        need(not pending and dropped == 0, "aggregate inline has stray details")
        return
    if dropped > 0:
        # Explicitly reported outage: validate uniqueness/shape of survivors only.
        keys = set()
        for kind, key, _ in pending:
            need((kind, key) not in keys, f"duplicate detail {kind}:{key}")
            keys.add((kind, key))
        return
    by_s = {}
    slots = []
    gens = []
    seen_keys = set()
    for kind, key, val in pending:
        need((kind, key) not in seen_keys, f"duplicate detail {kind}:{key}")
        seen_keys.add((kind, key))
        if kind == "by_S":
            by_s[str(key)] = val
        elif kind == "slot":
            slots.append(val)
        else:
            gens.append(val)
    physical = reconcile_slot_gens(slots, gens, obj["generation_overflow"], "aggregate.detail")
    check_total_slot_sums(obj, physical, "aggregate.detail")
    check_by_s_totals(obj, by_s, "aggregate.detail")


def validate(raw_lines):
    count = 0
    events = []
    pending = []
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
        event = obj.get("event")
        need(event in ("step", "periodic", "drain", "aggregate_detail"),
             f"line {lineno} event {event!r}")
        if event == "step":
            need(not pending, f"line {lineno} dangling aggregate_detail before step")
            ev = check_step(obj, body)
        elif event == "aggregate_detail":
            pending.append(check_detail(obj, body))
            ev = "detail"
        else:
            ev = check_aggregate(obj, body)
            reconcile_details(obj, pending)
            pending.clear()
        events.append((lineno, ev))
        count += 1
    need(not pending, "dangling aggregate_detail at end of stream")
    need(count > 0, "no JSON lines")
    return count, events


def self_test():
    def base_step():
        return {
            "schema": SCHEMA, "event": "step", "run": "0123456789abcdef", "rank": 0,
            "engine_steps": 1, "step": 1, "S": 0, "plan_rows": 1, "verify_rows": 0,
            "proposed": 0, "reached": 0, "accepted": 0, "committed": 0, "wasted": 0,
            "draft_ms": 0.0, "draft_gen_ms": 0.0, "verify_ms": 0.0, "rollback_ms": 0.0,
            "wall_ms": 0.0, "committed_per_ms": 0.0, "dropped_records": 0,
            "output_failed": False, "output_errno": 0, "write_failures": 0,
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
    def line(o):
        return json.dumps(o, separators=(",", ":")) + "\n"
    validate([line(base_step())])
    for mutate in (
        lambda o: o.__setitem__("write_failures", 1),
        lambda o: o.__setitem__("output_failed", True),
        lambda o: o.__setitem__("output_failed", True) or o.__setitem__("output_errno", 28),
        lambda o: o.__setitem__("dropped_records", 0) or o.__setitem__("write_failures", 1),
    ):
        bad = base_step()
        mutate(bad)
        try:
            validate([line(bad)])
        except Invalid:
            continue
        raise SystemExit("self-test failed to reject step mutation")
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
    detail = {"schema": SCHEMA, "event": "aggregate_detail", "run": "0123456789abcdef",
              "rank": 0, "kind": "by_S", "key": "1", "value": group()}
    detail_active = dict(detail, value=group(True))
    try:
        validate([line(detail)])
        raise SystemExit("self-test failed to reject dangling detail")
    except Invalid:
        pass
    def agg(split=False, chunks=0, dropped=0, by_s_inline=None):
        return {
            "schema": SCHEMA, "event": "periodic", "run": "0123456789abcdef", "rank": 0,
            "engine_steps": 1, "steps": 1, "decode_steps": 0, "decode_streams": 0,
            "spec_streams": 0, "plain_streams": 0, "failed_streams": 0,
            "proposed": 0, "reached": 0, "accepted": 0, "committed": 0,
            "verify_rows": 0, "wasted": 0, "all_accepted": 0, "rejected": 0,
            "truncated": 0, "plain": 0, "cancelled": 0, "failed_steps": 0,
            "draft_ms": 0.0, "draft_gen_ms": 0.0, "verify_ms": 0.0, "rollback_ms": 0.0,
            "wall_ms": 0.0, "committed_per_ms": 0.0, "dropped_records": 0,
            "output_failed": False, "output_errno": 0, "write_failures": 0,
            "generation_overflow": 0, "aggregate_overflow": 1 if split else 0,
            "detail_chunks": chunks, "detail_dropped": dropped,
            "device_elapsed_ms": None, "timing_scope": "host_wall_no_added_sync",
            "expert_traffic": "unavailable", "row_proxy": "verify_rows_per_committed_tok",
            "row_proxy_value": 0.0, "proposed_by_pos": [], "reached_by_pos": [],
            "accepted_by_pos": [], "cond_survival_by_pos": [],
            "rejection_depth_hist": [0] * 16, "rejection_depth_overflow": 0,
            "pos_overflow": {"proposed": 0, "reached": 0, "accepted": 0},
            "by_S": {} if split else (by_s_inline or {"1": group()}),
            "buckets": {k: group() for k in BUCKET_KEYS},
            "slots": [], "generations": [],
        }
    validate([line(agg())])
    validate([line(detail), line(agg(split=True, chunks=1))])
    validate([line(detail), line(agg(split=True, chunks=2, dropped=1))])
    nonempty_split = agg(split=True, chunks=1)
    nonempty_split["by_S"] = {"1": group()}
    bad_sets = [
        [line(detail_active), line(agg(split=True, chunks=1))],
        [line(detail), line(agg(split=True, chunks=2))],
        [line(detail), line(agg(split=True, chunks=1, dropped=1))],
        [line(detail), line(nonempty_split)],
        [line(agg(split=True, chunks=0)), line(detail)],
        [line(detail), line(agg())],
    ]
    for lines in bad_sets:
        try:
            validate(lines)
        except Invalid:
            continue
        raise SystemExit("self-test failed to reject split mismatch")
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
        count, events = validate(lines)
    except Invalid as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(f"OK lines={count} steps={sum(e == 'step' for _, e in events)} "
          f"periodic={sum(e == 'periodic' for _, e in events)} "
          f"detail={sum(e == 'detail' for _, e in events)} "
          f"drain={sum(e == 'drain' for _, e in events)}")


if __name__ == "__main__":
    main()
