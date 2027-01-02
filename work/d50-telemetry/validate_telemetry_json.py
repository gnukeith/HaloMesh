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
        "committed_per_ms", "dropped_records", "device_elapsed_ms", "timing_scope",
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
    nonneg_int(obj["dropped_records"], "step.dropped_records")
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
    need(obj["rejection_depth_hist"][0:16] is not None, "step hist")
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


def check_aggregate(obj, raw):
    required = (
        "schema", "event", "run", "rank", "steps", "decode_steps", "decode_streams",
        "spec_streams", "plain_streams", "proposed", "reached", "accepted", "committed",
        "verify_rows", "wasted", "all_accepted", "rejected", "truncated", "plain",
        "cancelled", "failed_streams", "failed_steps", "draft_ms", "draft_gen_ms",
        "verify_ms", "rollback_ms", "wall_ms", "committed_per_ms", "dropped_records",
        "generation_overflow", "device_elapsed_ms", "timing_scope", "expert_traffic",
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
    nonneg_int(obj["dropped_records"], "aggregate.dropped_records")
    nonneg_int(obj["generation_overflow"], "aggregate.generation_overflow")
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
    slot_fields = ("steps", "spec_streams", "plain_streams", "proposed", "reached",
                   "accepted", "committed", "verify_rows", "wasted", "all_accepted",
                   "rejected", "truncated", "plain", "cancelled", "failed_streams")
    physical = {}
    for i, s in enumerate(obj["slots"]):
        need(isinstance(s, dict), f"aggregate.slots[{i}] object")
        need(isinstance(s.get("slot"), int) and not isinstance(s.get("slot"), bool) and
             0 <= s["slot"] < 256, f"aggregate.slots[{i}].slot")
        need(s["slot"] not in physical, f"aggregate.slots duplicate slot {s['slot']}")
        for k in slot_fields:
            need(k in s, f"aggregate.slots[{i}] missing {k}")
            nonneg_int(s[k], f"aggregate.slots[{i}].{k}")
        physical[s["slot"]] = s
    need(isinstance(obj["generations"], list), "aggregate.generations list")
    gen_sum = {}
    seen_keys = set()
    for i, s in enumerate(obj["generations"]):
        need(isinstance(s, dict), f"aggregate.generations[{i}] object")
        need(isinstance(s.get("slot"), int) and not isinstance(s.get("slot"), bool) and
             0 <= s["slot"] < 256, f"aggregate.generations[{i}].slot")
        need(isinstance(s.get("alloc_gen"), int) and not isinstance(s.get("alloc_gen"), bool) and
             s["alloc_gen"] >= 0, f"aggregate.generations[{i}].alloc_gen")
        key = (s["slot"], s["alloc_gen"])
        need(key not in seen_keys, f"aggregate.generations duplicate {key}")
        seen_keys.add(key)
        for k in slot_fields:
            need(k in s, f"aggregate.generations[{i}] missing {k}")
            nonneg_int(s[k], f"aggregate.generations[{i}].{k}")
        acc = gen_sum.setdefault(s["slot"], {k: 0 for k in slot_fields})
        for k in slot_fields:
            acc[k] += s[k]
    if obj["generation_overflow"] == 0:
        need(set(physical.keys()) == set(gen_sum.keys()),
             "aggregate generations slot set differs from physical slots")
        for slot, p in physical.items():
            for k in slot_fields:
                need(p[k] == gen_sum[slot][k],
                     f"aggregate generations sum mismatch slot {slot} {k}")
    return obj["event"]


def validate(raw_lines):
    count = 0
    events = []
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
        need(event in ("step", "periodic", "drain"), f"line {lineno} event {event!r}")
        if event == "step":
            ev = check_step(obj, body)
        else:
            ev = check_aggregate(obj, body)
        events.append((lineno, ev))
        count += 1
    need(count > 0, "no JSON lines")
    return count, events


def main():
    if len(sys.argv) > 2:
        raise SystemExit("usage: validate_telemetry_json.py [jsonl]")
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
          f"drain={sum(e == 'drain' for _, e in events)}")


if __name__ == "__main__":
    main()
