#!/usr/bin/env python3
"""Content-free reducer/validator for one isolated first-solo b8 generation.

Consumes the synthetic issuer document (schema halomesh.b8.solo.v1): two admin
Prometheus snapshots + raw SSE/JSON client bytes + client monotonic timings, and
optional issuer_truth for hidden-vs-displayed cross-checks.  Stdlib only.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct

SCHEMA = "halomesh.b8.solo.v1"
MIN_ACTUAL_POSITIONS = 131_072

GLOBAL_INT = (
    "halomesh_requests_total",
    "halomesh_ttft_ms_min",
    "halomesh_ttft_ms_avg",
    "halomesh_ttft_ms_max",
    "halomesh_input_tokens_total",
    "halomesh_output_tokens_total",
    "halomesh_prefix_cache_hits_total",
    "halomesh_armor_opt_outs_total",
    "halomesh_prefix_lookups_total",
    "halomesh_prefix_first_diff_page_last",
    "halomesh_prefix_diverged_before_system_tools_total",
    "halomesh_prefix_hit_ratio_milli_avg",
)
MILLI_METRICS = (
    "halomesh_tokens_per_second_min",
    "halomesh_tokens_per_second_avg",
    "halomesh_tokens_per_second_max",
    "halomesh_decode_tokens_per_second_min",
    "halomesh_decode_tokens_per_second_avg",
    "halomesh_decode_tokens_per_second_max",
)
MILLI_RE = re.compile(r"^(\d+)\.(\d{3})$")
LABEL_RE = re.compile(r'^halomesh_(user|model)_(input_tokens|output_tokens|requests)_total\{(.*)\} (\d+)$')


class BadDoc(ValueError):
    pass


def _pairs_ok(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise BadDoc(f"duplicate_json_key:{k}")
        obj[k] = v
    return obj


def strict_json(text: str):
    if not isinstance(text, str):
        raise BadDoc("json_not_text")
    try:
        return json.loads(text, object_pairs_hook=_pairs_ok)
    except BadDoc:
        raise
    except Exception as e:
        raise BadDoc(f"json_parse:{type(e).__name__}") from e


def _unescape_label(raw: str) -> str:
    out = []
    i = 0
    while i < len(raw):
        c = raw[i]
        if c == "\\":
            if i + 1 >= len(raw):
                raise BadDoc("label_trailing_backslash")
            n = raw[i + 1]
            out.append({"\\": "\\", '"': '"', "n": "\n", "r": "\r"}.get(n, None) or "")
            if n not in ("\\", '"', "n", "r"):
                raise BadDoc("label_bad_escape")
            i += 2
        else:
            if c == '"':
                raise BadDoc("label_unescaped_quote")
            out.append(c)
            i += 1
    return "".join(out)


def parse_prometheus(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise BadDoc("metrics_empty")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    snap = {
        "int": {}, "milli": {}, "per_user": {}, "per_model": {},
    }
    seen = set()
    for line in lines:
        if not line:
            raise BadDoc("metrics_blank_line")
        m = LABEL_RE.match(line)
        if m:
            kind, field, inner, val = m.groups()
            key = f"{kind}:{field}:{inner}"
            if key in seen:
                raise BadDoc("metrics_duplicate_series")
            seen.add(key)
            km = re.fullmatch(r'(user_id|model)="(.*)"', inner)
            if not km:
                raise BadDoc("metrics_bad_label")
            attr, raw = km.groups()
            if kind == "user":
                if attr != "user_id" or not raw.isdigit():
                    raise BadDoc("metrics_bad_user_label")
                ident = int(raw)
                bucket = snap["per_user"].setdefault(ident, {"input_tokens": 0, "output_tokens": 0, "requests": 0})
            else:
                if attr != "model":
                    raise BadDoc("metrics_bad_model_label")
                ident = _unescape_label(raw)
                bucket = snap["per_model"].setdefault(ident, {"input_tokens": 0, "output_tokens": 0, "requests": 0})
            bucket[field] = int(val)
            continue
        if "{" in line:
            raise BadDoc("metrics_unknown_series")
        name, _, raw = line.partition(" ")
        if not raw or " " in raw:
            raise BadDoc("metrics_bad_line")
        if name in GLOBAL_INT:
            if not re.fullmatch(r"-?\d+", raw):
                raise BadDoc("metrics_bad_int")
            snap["int"][name] = int(raw)
        elif name in MILLI_METRICS:
            mm = MILLI_RE.match(raw)
            if not mm:
                raise BadDoc("metrics_bad_milli")
            snap["milli"][name] = int(mm.group(1)) * 1000 + int(mm.group(2))
        else:
            raise BadDoc(f"metrics_unknown:{name}")
        if name in seen:
            raise BadDoc("metrics_duplicate")
        seen.add(name)
    missing = [n for n in (*GLOBAL_INT, *MILLI_METRICS) if n not in snap["int"] and n not in snap["milli"]]
    if missing:
        raise BadDoc("metrics_missing:" + missing[0])
    # b8 invariants: ttft_ms>=1 per recorded request, output>=1/request, input>=1/request;
    # ranges have min<=avg<=max and are all zero with zero recorded requests.
    req = snap["int"]["halomesh_requests_total"]
    if req < 0:
        raise BadDoc("metrics_negative_requests")
    for pfx in ("halomesh_ttft_ms", "halomesh_tokens_per_second", "halomesh_decode_tokens_per_second"):
        if pfx == "halomesh_ttft_ms":
            lo, av, hi = (snap["int"][f"{pfx}_{s}"] for s in ("min", "avg", "max"))
        else:
            lo, av, hi = (snap["milli"][f"{pfx}_{s}"] for s in ("min", "avg", "max"))
        if lo < 0 or not (lo <= av <= hi):
            raise BadDoc("metrics_range_order")
        if req == 0 and (lo or av or hi):
            raise BadDoc("metrics_range_nonzero_before_first_request")
    if req > 0:
        if snap["int"]["halomesh_ttft_ms_min"] < 1:
            raise BadDoc("metrics_ttft_min_zero_with_requests")
        if snap["int"]["halomesh_output_tokens_total"] < req:
            raise BadDoc("metrics_output_below_requests")
        if snap["int"]["halomesh_input_tokens_total"] < req:
            raise BadDoc("metrics_input_below_requests")
    if req == 0:
        for k in ("halomesh_input_tokens_total", "halomesh_output_tokens_total",
                  "halomesh_prefix_cache_hits_total", "halomesh_armor_opt_outs_total"):
            if snap["int"][k] != 0:
                raise BadDoc("metrics_counter_nonzero_before_first_request")
        if snap["per_user"] or snap["per_model"]:
            raise BadDoc("metrics_series_before_first_request")
    total_u = sum(v["requests"] for v in snap["per_user"].values())
    total_m = sum(v["requests"] for v in snap["per_model"].values())
    if total_u != req or total_m != req:
        # Model buckets can merge into __other__ (still one per request); refresh can
        # race in real b8 but synthetic snapshots are strict.
        raise BadDoc("metrics_per_series_requests_mismatch")
    return snap


def _range_bounds(numerator: int, div: int, denom_rate: int) -> tuple[int, int]:
    """floor(numerator/denom) == div  =>  div+1? bounds for denom."""
    # div <= N/D < div+1  =>  N/(div+1) < D <= N/div (integer D)
    if div <= 0:
        raise ValueError("zero rate")
    lo = numerator // (div + 1) + 1
    hi = numerator // div
    return lo, hi


def _int_delta(before: dict, after: dict, name: str) -> int:
    return after["int"][name] - before["int"][name]


def _norm_model(model: str) -> str:
    return "".join("_" if c in "\n\r\0" else c for c in model[:128])


def _chunk_parse_stream(request: dict, client: dict) -> dict:
    frames = client.get("frames")
    eof = client.get("eof")
    include_usage = bool(request.get("include_usage"))
    if not isinstance(frames, list):
        raise BadDoc("frames_not_list")
    out = {
        "kind": "stream", "usage": None, "finish_reason": None, "error": None,
        "complete": False, "protocol_reasons": [], "ambiguous_reasons": [],
        "invalid_reasons": [], "frame_times": [], "keepalive_times": [],
        "first_visible_at": None, "last_visible_at": None, "done_at": None,
        "visible_content_frames": 0, "content_text": "", "id": None,
        "role_chunks": 0, "finish_chunks": 0, "usage_chunks": 0, "done_chunks": 0,
        "json_chunks": 0, "chunk_ids": set(),
    }
    prev_t = -1
    done_idx = None
    for idx, fr in enumerate(frames):
        if not isinstance(fr, dict) or not isinstance(fr.get("raw"), str) or not isinstance(fr.get("at_ns"), int):
            raise BadDoc("bad_frame_shape")
        at = fr["at_ns"]
        if at < 0 or at < prev_t:
            raise BadDoc("frame_time_not_monotonic")
        prev_t = at
        raw = fr["raw"]
        out["frame_times"].append(at)
        if raw.startswith(":"):
            if raw == ": keepalive\n\n":
                out["keepalive_times"].append(at)
                if done_idx is not None:
                    out["invalid_reasons"].append("frame_after_done")
                continue
            raise BadDoc("bad_sse_comment")
        if not raw.startswith("data: ") or not raw.endswith("\n\n"):
            raise BadDoc("bad_sse_frame")
        payload = raw[6:-2]
        if "\n" in payload or "\r" in payload:
            raise BadDoc("bad_sse_payload")
        if payload == "[DONE]":
            out["done_chunks"] += 1
            if done_idx is not None:
                out["protocol_reasons"].append("duplicate_done")
                out["ambiguous_reasons"].append("frame_after_done")
            else:
                out["done_at"] = at
                done_idx = idx
            continue
        if done_idx is not None:
            out["ambiguous_reasons"].append("frame_after_done")
            continue
        try:
            obj = strict_json(payload)
        except BadDoc as e:
            out["ambiguous_reasons"].append(f"bad_json_frame:{e}")
            continue
        if not isinstance(obj, dict):
            out["ambiguous_reasons"].append("frame_not_object")
            continue
        if "error" in obj:
            err = obj.get("error")
            out["error"] = err if isinstance(err, dict) else {"message": str(err)}
            if out["json_chunks"] or out["finish_chunks"] or out["usage_chunks"]:
                out["ambiguous_reasons"].append("error_frame_after_data")
            continue
        out["json_chunks"] += 1
        if obj.get("object") != "chat.completion.chunk":
            out["ambiguous_reasons"].append("bad_chunk_object")
            continue
        cid = obj.get("id")
        if not isinstance(cid, str) or not cid:
            out["ambiguous_reasons"].append("bad_chunk_id")
        else:
            out["chunk_ids"].add(cid)
            out["id"] = cid
        if obj.get("model") != request.get("model"):
            out["ambiguous_reasons"].append("chunk_model_mismatch")
        choices = obj.get("choices")
        if not isinstance(choices, list):
            out["ambiguous_reasons"].append("bad_choices")
            continue
        usage = obj.get("usage")
        if "usage" in obj and usage is not None:
            # usage-only chunk
            if len(choices) != 0:
                out["ambiguous_reasons"].append("usage_chunk_with_choices")
            if not include_usage:
                out["ambiguous_reasons"].append("stream_include_usage_false_no_client_usage")
            if out["usage_chunks"]:
                out["protocol_reasons"].append("duplicate_usage_chunk")
            if out["finish_chunks"] != 1:
                out["ambiguous_reasons"].append("usage_chunk_not_after_finish")
            out["usage_chunks"] += 1
            out["usage"] = usage
            continue
        if "usage" in obj and usage is None and not include_usage:
            pass
        if len(choices) != 1 or not isinstance(choices[0], dict):
            out["ambiguous_reasons"].append("chunk_choices_not_one")
            continue
        ch = choices[0]
        if ch.get("index") != 0:
            out["ambiguous_reasons"].append("chunk_index_not_zero")
        delta = ch.get("delta")
        fr_reason = ch.get("finish_reason")
        if fr_reason is not None:
            if out["finish_chunks"]:
                out["protocol_reasons"].append("duplicate_finish_chunk")
            out["finish_chunks"] += 1
            out["finish_reason"] = fr_reason
            if delta != {}:
                out["ambiguous_reasons"].append("finish_chunk_nonempty_delta")
            if fr_reason not in ("stop", "length", "tool_calls"):
                out["ambiguous_reasons"].append("invalid_finish_reason")
            if out["usage_chunks"]:
                out["ambiguous_reasons"].append("delta_after_usage")
            out["last_visible_at"] = at if out["last_visible_at"] is None else max(out["last_visible_at"], at)
            if out["first_visible_at"] is None:
                out["first_visible_at"] = at
            continue
        if out["finish_chunks"]:
            out["ambiguous_reasons"].append("delta_after_finish")
        if not isinstance(delta, dict):
            out["ambiguous_reasons"].append("bad_delta")
            continue
        if "role" in delta:
            out["role_chunks"] += 1
            if delta.get("role") != "assistant":
                out["ambiguous_reasons"].append("bad_role")
            if out["role_chunks"] > 1 or out["json_chunks"] > 1:
                out["protocol_reasons"].append("duplicate_or_late_role_chunk")
            if delta.get("content", "") != "":
                out["ambiguous_reasons"].append("role_content_nonempty")
            continue
        visible = False
        text = delta.get("content")
        if text is not None:
            if not isinstance(text, str) or text == "":
                out["ambiguous_reasons"].append("empty_or_bad_content_delta")
            else:
                visible = True
                out["content_text"] += text
        rc = delta.get("reasoning_content")
        if rc is not None:
            if not isinstance(rc, str) or rc == "":
                out["ambiguous_reasons"].append("bad_reasoning_delta")
            else:
                visible = True
        tc = delta.get("tool_calls")
        if tc is not None:
            if not isinstance(tc, list) or not tc:
                out["ambiguous_reasons"].append("bad_tool_delta")
            else:
                visible = True
        extra = set(delta) - {"role", "content", "reasoning_content", "tool_calls"}
        if extra:
            out["ambiguous_reasons"].append("unknown_delta_key")
        if not visible and "role" not in delta:
            out["ambiguous_reasons"].append("noop_delta_chunk")
        if visible:
            out["visible_content_frames"] += 1
            if out["first_visible_at"] is None:
                out["first_visible_at"] = at
            out["last_visible_at"] = at
    if out["role_chunks"] != 1:
        out["protocol_reasons"].append("role_chunk_count_not_one")
    if out["role_chunks"] > 1:
        out["protocol_reasons"].append("duplicate_role_chunk")
    if len(out["chunk_ids"]) > 1:
        out["ambiguous_reasons"].append("chunk_id_mismatch")
    if out["finish_chunks"] != 1:
        out["protocol_reasons"].append("finish_chunk_count_not_one")
    if out["done_chunks"] != 1:
        out["protocol_reasons"].append("done_count_not_one")
    if out["done_chunks"] > 1:
        out["protocol_reasons"].append("duplicate_done")
    if include_usage and out["usage_chunks"] != 1:
        out["protocol_reasons"].append("usage_chunk_count_not_one")
    if out["done_at"] is None or not eof:
        out["protocol_reasons"].append("stream_incomplete")
    if out["error"] is not None:
        out["complete"] = False
    else:
        out["complete"] = (not out["protocol_reasons"] and not out["ambiguous_reasons"]
                           and out["done_chunks"] == 1 and bool(eof))
    if out["usage"] is not None:
        validate_usage(out["usage"], out)
    validate_finish(out, request)
    return out


def validate_usage(usage, out: dict) -> None:
    if not isinstance(usage, dict):
        out["ambiguous_reasons"].append("usage_not_object")
        return
    need = {"prompt_tokens": int, "completion_tokens": int, "total_tokens": int}
    for k, typ in need.items():
        v = usage.get(k)
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            out["ambiguous_reasons"].append(f"usage_bad_{k}")
            return
    p, c, t = usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]
    if t != p + c:
        out["ambiguous_reasons"].append("usage_total_tokens_mismatch")
    pd = usage.get("prompt_tokens_details")
    cd = usage.get("completion_tokens_details")
    if not isinstance(pd, dict) or not isinstance(pd.get("cached_tokens"), int) or pd["cached_tokens"] < 0:
        out["ambiguous_reasons"].append("usage_bad_cached_tokens")
    elif pd["cached_tokens"] > p:
        out["ambiguous_reasons"].append("usage_cached_tokens_exceeds_prompt")
    if not isinstance(cd, dict) or not isinstance(cd.get("reasoning_tokens"), int) or cd["reasoning_tokens"] < 0:
        out["ambiguous_reasons"].append("usage_bad_reasoning_tokens")


def validate_finish(out: dict, request: dict) -> None:
    fr = out.get("finish_reason")
    if fr is None:
        return
    if fr not in ("stop", "length", "tool_calls"):
        out["ambiguous_reasons"].append("invalid_finish_reason_value")
    u = out.get("usage")
    if fr == "length" and isinstance(u, dict) and isinstance(u.get("completion_tokens"), int):
        if u["completion_tokens"] != request.get("max_tokens"):
            out["ambiguous_reasons"].append("finish_length_with_completion_below_max_tokens")


def _parse_nonstream(request: dict, client: dict) -> dict:
    raw = client.get("body_raw")
    if isinstance(raw, str):
        obj = strict_json(raw)
    elif isinstance(client.get("body"), dict):
        obj = client["body"]
    else:
        raise BadDoc("nonstream_body_missing")
    out = {
        "kind": "nonstream", "usage": None, "finish_reason": None, "error": None,
        "complete": False, "protocol_reasons": [], "ambiguous_reasons": [],
        "invalid_reasons": [], "frame_times": [], "keepalive_times": [],
        "first_visible_at": None, "last_visible_at": None, "done_at": None,
        "visible_content_frames": 0, "content_text": "", "body": obj,
        "halomesh": None,
    }
    if not isinstance(obj, dict):
        raise BadDoc("nonstream_not_object")
    if "error" in obj:
        out["error"] = obj["error"] if isinstance(obj["error"], dict) else {"message": str(obj["error"])}
        return out
    if obj.get("object") != "chat.completion":
        out["ambiguous_reasons"].append("bad_completion_object")
    if obj.get("model") != request.get("model"):
        out["ambiguous_reasons"].append("body_model_mismatch")
    choices = obj.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        out["ambiguous_reasons"].append("body_choices")
        return out
    ch = choices[0]
    msg = ch.get("message")
    if not isinstance(msg, dict) or msg.get("role") != "assistant":
        out["ambiguous_reasons"].append("body_message")
    else:
        content = msg.get("content")
        if content is not None and not isinstance(content, str):
            out["ambiguous_reasons"].append("body_content_type")
        elif isinstance(content, str):
            out["content_text"] = content
            if content:
                out["visible_content_frames"] = 1
        tc = msg.get("tool_calls")
        if tc is not None and not isinstance(tc, list):
            out["ambiguous_reasons"].append("body_tool_calls_type")
        rc = msg.get("reasoning_content")
        if rc is not None and not isinstance(rc, str):
            out["ambiguous_reasons"].append("body_reasoning_type")
    fr = ch.get("finish_reason")
    out["finish_reason"] = fr
    if fr not in ("stop", "length", "tool_calls"):
        out["ambiguous_reasons"].append("invalid_finish_reason")
    u = obj.get("usage")
    out["usage"] = u
    if u is None:
        out["ambiguous_reasons"].append("nonstream_missing_usage")
    else:
        validate_usage(u, out)
    h = obj.get("halomesh")
    if isinstance(h, dict):
        out["halomesh"] = h
        if "cache_hit_tokens" in h and not isinstance(h["cache_hit_tokens"], int):
            out["ambiguous_reasons"].append("halomesh_bad_cache_hit_tokens")
        if "armor_opt_out" in h and not isinstance(h["armor_opt_out"], bool):
            out["ambiguous_reasons"].append("halomesh_bad_armor_opt_out")
    validate_finish(out, request)
    out["eof_ok"] = bool(client.get("eof", True))
    if not out["eof_ok"]:
        out["protocol_reasons"].append("body_incomplete")
    out["complete"] = (not out["protocol_reasons"] and not out["ambiguous_reasons"])
    return out


def _timing_validate(request: dict, client: dict, parsed: dict, truth: dict | None) -> tuple[dict, list, list, list]:
    """Returns timing summary, ambiguous, partial, invalid reason lists."""
    amb: list[str] = []
    part: list[str] = []
    inv: list[str] = []
    t = client.get("client_timing_ns") if client else None
    timing = {"fields": t, "producer": None, "client_observed": None,
              "clock_domains": {"producer": "handler_start_relative", "client": "submitted_relative"},
              "client_substitutable_for_producer": False}
    if not isinstance(t, dict):
        part.append("client_timing_missing")
        return timing, amb, part, inv
    need = ("submitted", "headers", "first_visible", "last_visible", "done")
    if any(not isinstance(t.get(k), int) or isinstance(t.get(k), bool) or t[k] < 0 for k in need):
        inv.append("bad_client_timing_fields")
        return timing, amb, part, inv
    if not (t["submitted"] <= t["headers"] <= t["first_visible"] <= t["last_visible"] <= t["done"]):
        amb.append("client_timing_not_monotonic")
    timing["client_observed"] = {
        "basis": "client_observed_submitted_relative",
        "headers_lag_ns": t["headers"] - t["submitted"],
        "first_visible_lag_ns": t["first_visible"] - t["submitted"],
        "visible_span_ns": t["last_visible"] - t["first_visible"],
        "tail_to_done_ns": t["done"] - t["last_visible"],
        "total_ns": t["done"] - t["submitted"],
    }
    if parsed["kind"] == "stream":
        ft = parsed["frame_times"]
        if ft:
            if any(ft[i] > ft[i + 1] for i in range(len(ft) - 1)):
                inv.append("frame_times_not_monotonic")
            idle = 120_000_000_000
            proto = request.get("_protocol") or {}
            if isinstance(proto, dict):
                idle = int(proto.get("stream_idle_timeout_ns", idle))
            gaps = [ft[i + 1] - ft[i] for i in range(len(ft) - 1)]
            max_gap = max(gaps) if gaps else 0
            timing["client_observed"]["max_interframe_gap_ns"] = max_gap
            timing["client_observed"]["stream_idle_timeout_ns"] = idle
            if max_gap > idle:
                amb.append("stream_interframe_gap_exceeds_idle_timeout")
        fv, lv = parsed.get("first_visible_at"), parsed.get("last_visible_at")
        if parsed["complete"]:
            if fv is not None and t["first_visible"] != fv:
                amb.append("client_first_visible_does_not_match_frame_timestamp")
            if lv is not None and t["last_visible"] != lv:
                amb.append("client_last_visible_does_not_match_frame_timestamp")
        if parsed.get("done_at") is not None and t["done"] < parsed["done_at"]:
            amb.append("client_done_precedes_done_frame")
        if ft and t["headers"] > ft[0]:
            # role chunk is the first visible HTTP frame; headers cannot arrive after it
            amb.append("client_headers_after_first_frame")
    if truth and isinstance(truth.get("server_started_from_submitted_ns"), int):
        s0 = truth["server_started_from_submitted_ns"]
        fe = truth.get("first_emit_ns")
        fin = truth.get("finish_ns")
        if isinstance(fe, int):
            # first visible content cannot appear before producer emits token 0
            if parsed["kind"] == "stream" and parsed.get("first_visible_at") is not None:
                if t["first_visible"] < s0 + fe:
                    inv.append("client_first_visible_precedes_producer_emit")
        if isinstance(fin, int):
            if t["done"] < s0 + fin:
                inv.append("client_done_precedes_producer_finish")
            if parsed["kind"] == "nonstream" and t["first_visible"] < s0 + fin:
                inv.append("client_body_delivery_precedes_producer_finish")
            timing["producer"] = {"server_started_from_submitted_ns": s0,
                                  "server_finished_from_submitted_ns": truth.get("server_finished_from_submitted_ns")}
    return timing, amb, part, inv


def _derive_producer(request: dict, before: dict, after: dict, n: int, decoded: dict,
                     truth: dict | None, amb: list, part: list, inv: list) -> dict:
    prod = {"ttft_ms": None, "ttft_bounds_ms": None, "elapsed_ms_bounds": None,
            "decode_duration_ns_bounds": None, "decode_tps_displayed_milli": None,
            "single_samples": {"decode": False, "ttft": False, "overall_tps": False}}
    prior_req = before["int"]["halomesh_requests_total"]
    prior_out = before["int"]["halomesh_output_tokens_total"]
    prior_all_single = prior_out == prior_req  # each recorded displayed output>=1
    fresh_origin = (prior_req == 0 and before["int"]["halomesh_prefix_lookups_total"] == 0
                    and not before["per_user"] and not before["per_model"])
    if prior_req == 0 and before["int"]["halomesh_prefix_lookups_total"] > 0:
        part.append("prefix_lookup_before_measurement_without_recorded_request")
    if not prior_all_single:
        part.append("nonfresh_decode_range_prior_multi_token_request")
    if prior_req > 0:
        part.append("warmup_mixes_ttft_and_tps_ranges")
    a_int, a_milli = after["int"], after["milli"]
    dmin, davg, dmax = (a_milli[f"halomesh_decode_tokens_per_second_{s}"] for s in ("min", "avg", "max"))
    prod["decode_tps_displayed_milli"] = dmin
    if decoded["usage"] is None:
        return prod
    if n <= 1:
        if fresh_origin and (dmin or davg or dmax):
            amb.append("decode_range_present_for_single_token")
        if prior_all_single:
            part.append("completion_tokens_one_cannot_distinguish_b8_clamp_of_zero")
    else:
        A = (n - 1) * 1_000_000_000_000
        single_expected = prior_all_single
        if fresh_origin or prior_all_single:
            if not (dmin == davg == dmax):
                amb.append("fresh_single_request_decode_range_min_avg_max_not_equal")
        if single_expected and dmin == davg == dmax and dmin > 0:
            lo, hi = _range_bounds(A, dmin, dmin)
            prod["single_samples"]["decode"] = True
            prod["decode_duration_ns_bounds"] = {
                "lower_inclusive": lo, "upper_inclusive": hi, "exact": False,
                "formula": "floor((N-1)*1e12/Q)",
            }
        elif dmin == 0 and single_expected:
            part.append("zero_decode_range_sample_ambiguous")
    # TTFT and overall TPS ranges are sampled for every recorded request, including
    # a 1-token warmup; only a truly fresh process isolates them.
    if fresh_origin:
        tmin, tavg, tmax = (a_int[f"halomesh_ttft_ms_{s}"] for s in ("min", "avg", "max"))
        if not (tmin == tavg == tmax) and tmin > 0:
            amb.append("fresh_single_request_ttft_range_min_avg_max_not_equal")
        else:
            prod["single_samples"]["ttft"] = True
            prod["ttft_ms"] = tmin
            prod["ttft_bounds_ms"] = {"lower_inclusive": tmin, "upper_inclusive": tmin,
                                      "clamp_lt_2ms": tmin == 1}
        pmin, pavg, pmax = (a_milli[f"halomesh_tokens_per_second_{s}"] for s in ("min", "avg", "max"))
        if not (pmin == pavg == pmax):
            amb.append("fresh_single_request_tps_range_min_avg_max_not_equal")
        elif pmin > 0:
            prod["single_samples"]["overall_tps"] = True
            A_ms = n * 1_000_000
            lo_ms, hi_ms = _range_bounds(A_ms, pmin, pmin)
            prod["elapsed_ms_bounds"] = {"lower_inclusive": lo_ms, "upper_inclusive": hi_ms,
                                         "exact": False, "formula": "floor(N*1e6/T)"}
            tt = a_int["halomesh_ttft_ms_min"]
            if tt > hi_ms:
                amb.append("ttft_exceeds_overall_elapsed_bounds")
    else:
        # Range is cumulative over warmup+measured; report displayed range only.
        prod["ttft_bounds_ms"] = {"displayed_range_min": a_int["halomesh_ttft_ms_min"],
                                  "displayed_range_avg": a_int["halomesh_ttft_ms_avg"],
                                  "displayed_range_max": a_int["halomesh_ttft_ms_max"],
                                  "mixed": True}
        prod["elapsed_ms_bounds"] = {"displayed_tps_range_milli": [pmin0(after), pmin1(after), pmin2(after)],
                                     "mixed": True}
    if truth:
        td = truth.get("decode_ns")
        if isinstance(td, int):
            bounds = prod["decode_duration_ns_bounds"]
            if bounds:
                inside = bounds["lower_inclusive"] <= td <= bounds["upper_inclusive"]
                bounds["contains_truth_decode_ns"] = inside
                if not inside:
                    amb.append("truth_decode_ns_outside_derived_bounds")
            prod["truth_decode_ns"] = td
        if fresh_origin and isinstance(truth.get("ttft_ms"), int):
            if prod["ttft_ms"] is not None and truth["ttft_ms"] != prod["ttft_ms"]:
                amb.append("truth_ttft_mismatch_displayed")
        if fresh_origin and isinstance(truth.get("handler_elapsed_ms"), int) and prod["elapsed_ms_bounds"]:
            e = truth["handler_elapsed_ms"]
            eb = prod["elapsed_ms_bounds"]
            if not (eb["lower_inclusive"] <= e <= eb["upper_inclusive"]):
                amb.append("truth_elapsed_ms_outside_derived_bounds")
    return prod


def pmin0(s): return s["milli"]["halomesh_tokens_per_second_min"]
def pmin1(s): return s["milli"]["halomesh_tokens_per_second_avg"]
def pmin2(s): return s["milli"]["halomesh_tokens_per_second_max"]


def determinism_key(doc: dict) -> dict:
    """Token-identity key for repeated runs: greedy ignores RNG coords; sampled needs them."""
    req = doc.get("request") or {}
    truth = doc.get("issuer_truth") or {}
    temp = float(req.get("temperature", 1.0))
    greedy = temp <= 0.0
    key = {
        "model": req.get("model"),
        "max_tokens": req.get("max_tokens"),
        "prompt_digest": req.get("prompt_digest"),
        "mode": "greedy" if greedy else "sampled",
        "sampling": {"temperature": temp, "top_p": float(req.get("top_p", 1.0)),
                     "top_k": int(req.get("top_k", 0))},
        "eos_token_id": truth.get("eos_token_id"),
        "eos_emitted_at": truth.get("eos_emitted_at"),
        "finish_kind": truth.get("finish_kind"),
    }
    if not greedy:
        key["seed"] = int(req.get("effective_seed", req.get("seed") or 0)) & ((1 << 64) - 1)
        key["engine_coords"] = {
            "seq_id": truth.get("seq_id"),
            "step_ids_digest": truth.get("step_ids_digest"),
            "step_id_first_emit": truth.get("step_id_first_emit"),
            "prefill_steps": truth.get("prefill_steps"),
            "cached_tokens": truth.get("cached_tokens"),
        }
    return key


def reduce_run(doc: dict) -> dict:
    res = {
        "schema_out": "halomesh.b8.solo.reduced.v1",
        "status": "invalid",
        "reasons": [],
        "notes": [],
        "limitations": [],
        "counts": {
            "prompt_tokens": None, "cached_tokens": None, "full_input_positions": None,
            "displayed_completion_tokens": None, "committed_tokens": None,
            "post_ttft_decode_tokens": None, "clamp_possible": False,
        },
        "parity": {},
        "warmup": {},
        "sample": {},
        "timing": {},
        "identity": {},
        "admin_delta": {},
    }
    amb: list[str] = []
    part: list[str] = []
    inv: list[str] = []

    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        res["reasons"] = ["bad_schema"]
        return res
    req = doc.get("request")
    client = doc.get("client")
    if not isinstance(req, dict) or not isinstance(client, dict):
        res["reasons"] = ["request_or_client_missing"]
        return res
    client = dict(client)
    client["client_timing_ns"] = doc.get("client_timing_ns")
    # required request fields/types
    for k, typ in (("stream", bool), ("include_usage", bool), ("model", str),
                   ("authenticated_user_id", int), ("image_count", int), ("max_tokens", int),
                   ("temperature", (int, float)), ("top_p", (int, float)), ("top_k", int)):
        v = req.get(k)
        if not isinstance(v, typ) or (typ is int and isinstance(v, bool)):
            res["reasons"] = [f"bad_request_field:{k}"]
            return res
    if req["max_tokens"] <= 0 or req["image_count"] < 0:
        res["reasons"] = ["bad_request_bounds"]
        return res
    tval = float(req["temperature"])
    if not math.isfinite(tval) or not (0.0 <= tval <= 2.0):
        res["reasons"] = ["bad_temperature"]
        return res
    if not math.isfinite(float(req["top_p"])) or not (0.0 < float(req["top_p"]) <= 1.0):
        res["reasons"] = ["bad_top_p"]
        return res
    if req["top_k"] < 0 or req["top_k"] > 129_280:
        res["reasons"] = ["bad_top_k"]
        return res
    if req["stream"] and not req["include_usage"]:
        amb.append("stream_include_usage_false_no_client_usage")
    try:
        before = parse_prometheus(doc.get("admin_before"))
        after = parse_prometheus(doc.get("admin_after"))
    except BadDoc as e:
        res["reasons"] = [f"admin_metrics_invalid:{e}"]
        return res

    truth = doc.get("issuer_truth") if isinstance(doc.get("issuer_truth"), dict) else None
    req = dict(req)
    req["_protocol"] = doc.get("protocol") or {}
    http_status = client.get("http_status")
    if not isinstance(http_status, int) or isinstance(http_status, bool):
        res["reasons"] = ["bad_http_status"]
        return res

    # Parse client wire bytes.
    try:
        if req["stream"]:
            parsed = _chunk_parse_stream(req, client)
        else:
            parsed = _parse_nonstream(req, client)
    except BadDoc as e:
        res["reasons"] = [f"client_parse_invalid:{e}"]
        return res

    client_failed = (http_status != 200 or parsed["error"] is not None or not parsed["complete"])
    if http_status != 200:
        parsed["error"] = parsed["error"] or {"message": f"http_{http_status}"}

    # Admin deltas.
    names = {
        "requests": "halomesh_requests_total", "input_tokens": "halomesh_input_tokens_total",
        "output_tokens": "halomesh_output_tokens_total",
        "cache_hits": "halomesh_prefix_cache_hits_total",
        "armor_opt_outs": "halomesh_armor_opt_outs_total",
        "prefix_lookups": "halomesh_prefix_lookups_total",
        "prefix_diverged": "halomesh_prefix_diverged_before_system_tools_total",
    }
    ad = {k: _int_delta(before, after, v) for k, v in names.items()}
    for k in ("requests", "input_tokens", "output_tokens", "cache_hits", "armor_opt_outs",
              "prefix_lookups", "prefix_diverged"):
        if ad[k] < 0:
            inv.append(f"admin_counter_decreased:{k}")
    # per-user/model deltas
    du, dm = {}, {}
    for uid in set(before["per_user"]) | set(after["per_user"]):
        b = before["per_user"].get(uid, {"input_tokens": 0, "output_tokens": 0, "requests": 0})
        a = after["per_user"].get(uid, {"input_tokens": 0, "output_tokens": 0, "requests": 0})
        du[uid] = {k: a[k] - b[k] for k in ("input_tokens", "output_tokens", "requests")}
    for model in set(before["per_model"]) | set(after["per_model"]):
        b = before["per_model"].get(model, {"input_tokens": 0, "output_tokens": 0, "requests": 0})
        a = after["per_model"].get(model, {"input_tokens": 0, "output_tokens": 0, "requests": 0})
        dm[model] = {k: a[k] - b[k] for k in ("input_tokens", "output_tokens", "requests")}
    res["admin_delta"] = {"global": ad, "per_user": du, "per_model": dm}
    if ad["requests"] > 1:
        amb.append("admin_requests_delta_gt_one_multiple_requests")
    if ad["prefix_lookups"] > 1:
        amb.append("prefix_lookups_delta_not_one_possible_other_or_failed_request")

    # Prior warmup/sample accounting (visible in the before snapshot).
    prior_req = before["int"]["halomesh_requests_total"]
    prior_out = before["int"]["halomesh_output_tokens_total"]
    fresh_origin = (prior_req == 0 and before["int"]["halomesh_prefix_lookups_total"] == 0)
    res["warmup"] = {
        "prior_requests": prior_req,
        "prior_output_tokens": prior_out,
        "prior_all_single_token": prior_out == prior_req,
        "prior_decode_samples_min": 0 if prior_out == prior_req else 1,
        "fresh_process_origin": fresh_origin,
    }

    # Failure vs recorded-success classification.
    if client_failed:
        if ad["requests"] == 0:
            if http_status == 200 and parsed["error"] is None and not parsed["protocol_reasons"]:
                # should not happen: complete false without cause
                amb.append("client_incomplete_unknown")
            if ad["prefix_lookups"] not in (0, 1):
                amb.append("failed_request_lookup_delta_impossible")
        else:
            amb.append("server_recorded_success_but_client_incomplete_or_failed")
    else:
        if ad["requests"] == 0:
            amb.append("client_complete_success_but_admin_recorded_no_request")
        elif ad["requests"] != 1:
            amb.append("admin_requests_delta_not_one")
        if ad["prefix_lookups"] != 1:
            amb.append("prefix_lookups_delta_not_one_on_success")

    # Client protocol reasons fold into ambiguous/partial.
    for r in parsed["protocol_reasons"]:
        if r in ("duplicate_usage_chunk", "duplicate_finish_chunk", "duplicate_done",
                 "duplicate_role_chunk", "duplicate_or_late_role_chunk"):
            amb.append(r)
        elif r == "stream_incomplete":
            part.append(r) if client_failed else amb.append(r)
        elif r in ("role_chunk_count_not_one", "finish_chunk_count_not_one",
                   "usage_chunk_count_not_one", "done_count_not_one"):
            amb.append(r)
        else:
            amb.append(r)
    for r in parsed["ambiguous_reasons"]:
        if r == "stream_include_usage_false_no_client_usage":
            continue
        amb.append(r)

    # Usage/count parity.
    usage = parsed.get("usage")
    N = P = cached = None
    complete_success = (not client_failed and http_status == 200 and ad["requests"] == 1 and usage is not None)
    parity = {}
    if usage is not None and not client_failed:
        P, N = usage["prompt_tokens"], usage["completion_tokens"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        parity["client_total_tokens"] = usage["total_tokens"] == P + N
        parity["admin_input_tokens"] = ad["input_tokens"] == P
        parity["admin_output_tokens"] = ad["output_tokens"] == N
        parity["admin_cache_hits"] = ad["cache_hits"] == cached
        parity["admin_armor_opt_out"] = ad["armor_opt_outs"] == (1 if req.get("armor_opt_out") else 0)
        auth_uid = req["authenticated_user_id"]
        for uid, d in du.items():
            if uid == auth_uid:
                parity["per_user"] = (d["requests"] == ad["requests"] and d["input_tokens"] == ad["input_tokens"]
                                      and d["output_tokens"] == ad["output_tokens"])
            elif any(d.values()):
                amb.append(f"unrelated_user_series_changed:{uid}")
        mkey = _norm_model(req["model"])
        m_delta = dm.get(mkey)
        if m_delta is None:
            # Another bucket could only be __other__ if 64 labels existed on fresh process.
            if dm.get("__other__", {}).get("requests", 0) > 0:
                amb.append("admin_model_bucket_is_other_not_measurement_model")
            else:
                amb.append("admin_model_bucket_missing")
        else:
            parity["per_model"] = (m_delta["requests"] == 1 and m_delta["input_tokens"] == P
                                   and m_delta["output_tokens"] == N)
            if m_delta["requests"] > 1:
                amb.append("admin_requests_delta_not_one_per_model")
        for model, d in dm.items():
            if model != mkey and any(d.values()):
                amb.append("unrelated_model_series_changed")
        for k, ok in parity.items():
            if not ok:
                amb.append(f"admin_client_parity_mismatch:{k}")
        if not parity.get("client_total_tokens", False):
            amb.append("client_total_tokens_mismatch")
        if ad["input_tokens"] != P:
            amb.append("admin_client_input_count_mismatch")
        if ad["output_tokens"] != N:
            amb.append("admin_client_output_count_mismatch")
        if ad["cache_hits"] != cached:
            amb.append("admin_client_cached_count_mismatch")
        if ad["armor_opt_outs"] != (1 if req.get("armor_opt_out") else 0):
            amb.append("admin_armor_opt_out_mismatch")
        h = parsed.get("halomesh")
        if isinstance(h, dict):
            if "cache_hit_tokens" in h and h["cache_hit_tokens"] != cached:
                amb.append("halomesh_cache_hit_tokens_mismatch")
            if "armor_opt_out" in h and bool(h["armor_opt_out"]) != bool(req.get("armor_opt_out")):
                amb.append("halomesh_armor_opt_out_mismatch")
        # Plan positions (text-only actual positions == plan.tokens.len()).
        if req["image_count"] == 0:
            if req.get("prompt_positions") is not None and req["prompt_positions"] != P:
                amb.append("prompt_positions_count_mismatch")
            if P < MIN_ACTUAL_POSITIONS:
                part.append("full_input_positions_below_131072")
            full_input = P
        else:
            full_input = None
            part.append("image_expansion_positions_not_reported_by_admin_or_client_counters")
            budget = P + 1024 * req["image_count"]
            res["notes"].append(f"admission_budget_positions={budget} is not actual runtime positions")
        res["parity"] = parity
        res["counts"].update({
            "prompt_tokens": P,
            "cached_tokens": cached,
            "full_input_positions": full_input,
            "displayed_completion_tokens": N,
            "post_ttft_decode_tokens": max(0, N - 1),
            "clamp_possible": N == 1,
        })
        if N == 1:
            part.append("completion_tokens_one_cannot_distinguish_b8_clamp_of_zero")
        elif N > req["max_tokens"]:
            amb.append("completion_tokens_exceeds_max_tokens")
        elif N > 1:
            res["counts"]["committed_tokens"] = N
        # live-prefix streaming header trap (http.rs 1429-1434)
        if req["stream"] and req["image_count"] == 0:
            hdr = (client.get("headers") or {}).get("x-halomesh-cached-tokens")
            if cached and hdr == "0":
                res["notes"].append("stream_header_x_halomesh_cached_tokens_0_while_usage_reports_live_cache")
        if req["stream"] and req["include_usage"] is False:
            res["counts"].update(prompt_tokens=None, cached_tokens=None,
                                 full_input_positions=None, displayed_completion_tokens=None,
                                 post_ttft_decode_tokens=None)
    else:
        if usage is None and http_status == 200 and parsed["error"] is None:
            if req["stream"] and not req["include_usage"]:
                amb.append("stream_include_usage_false_no_client_usage")
            elif not client_failed:
                amb.append("client_usage_missing")

    # Producer timing/sample bounds.
    dec_for_bounds = {"usage": usage if (usage is not None and not client_failed and ad["requests"] == 1) else None}
    prod = _derive_producer(req, before, after, N if dec_for_bounds["usage"] is not None else 0,
                            dec_for_bounds, truth, amb, part, inv)
    timing, amb2, part2, inv2 = _timing_validate(req, client, parsed, truth)
    amb += amb2
    part += part2
    inv += inv2
    timing["producer"] = {**(timing.get("producer") or {}),
                          "displayed_ttft_ms": prod["ttft_ms"],
                          "ttft_bounds_ms": prod["ttft_bounds_ms"],
                          "elapsed_ms_bounds": prod["elapsed_ms_bounds"],
                          "decode_duration_ns_bounds": prod["decode_duration_ns_bounds"],
                          "decode_tps_displayed_milli": prod["decode_tps_displayed_milli"],
                          "single_samples": prod["single_samples"],
                          "truth_decode_ns": prod.get("truth_decode_ns")}
    res["timing"] = timing
    res["sample"] = {
        "decode_single_sample_proven": prod["single_samples"]["decode"],
        "ttft_single_sample_proven": prod["single_samples"]["ttft"],
        "overall_tps_single_sample_proven": prod["single_samples"]["overall_tps"],
        "decode_range_displayed_milli": [after["milli"]["halomesh_decode_tokens_per_second_min"],
                                         after["milli"]["halomesh_decode_tokens_per_second_avg"],
                                         after["milli"]["halomesh_decode_tokens_per_second_max"]],
        "decode_duration_ns_bounds": prod["decode_duration_ns_bounds"],
        "range_samples_exposed_by_prometheus": False,
        "truth_samples_after": ({k: truth.get(k) for k in
                                 ("ttft_samples_after", "tps_samples_after", "decode_samples_after")}
                                if truth else None),
    }
    res["timing"]["producer"] = timing["producer"]

    # Token identity, truth cross-check and EOS/Length rules.
    identity = {
        "counts_only_for_unmodified_admin_client": True,
        "token_ids_exposed_by_metrics": False,
        "token_digest_truth": truth.get("token_digest") if truth else None,
        "client_digest_observed": client.get("token_digest_observed"),
        "token_identity": "counts_only",
    }
    res["limitations"].append("admin_client_counters_expose_no_token_ids_or_token_digest")
    if truth:
        if truth.get("status") != http_status:
            amb.append("truth_status_mismatch")
        if http_status == 200 and truth.get("status") == 200:
            ids = truth.get("emitted_token_ids")
            if isinstance(ids, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in ids):
                digest = hashlib.sha256(b"".join(struct.pack("<I", x & 0xFFFFFFFF) for x in ids)).hexdigest()
                if digest != truth.get("token_digest"):
                    amb.append("truth_token_digest_inconsistent")
                if len(ids) != truth.get("raw_committed_tokens"):
                    amb.append("truth_token_count_inconsistent")
                raw = truth.get("raw_committed_tokens")
                if isinstance(raw, int) and N is not None and max(1, raw) != N:
                    amb.append("truth_displayed_count_mismatch")
                if req.get("prompt_positions") is not None and truth.get("prompt_positions") != req["prompt_positions"]:
                    amb.append("truth_prompt_positions_mismatch")
                if req.get("prompt_digest") is not None and truth.get("prompt_digest") != req["prompt_digest"]:
                    amb.append("truth_prompt_digest_mismatch")
                if N is not None and truth.get("finish_reason") != parsed.get("finish_reason"):
                    amb.append("truth_finish_reason_mismatch")
                if N is not None and truth.get("cached_tokens") != cached:
                    amb.append("truth_cached_tokens_mismatch")
                kind = truth.get("finish_kind")
                if kind == "eos":
                    if truth.get("eos_emitted_at") != raw - 1 or raw < 1:
                        amb.append("truth_eos_position_inconsistent")
                    elif ids and ids[-1] != truth.get("eos_token_id"):
                        amb.append("truth_eos_token_id_inconsistent")
                    if parsed.get("finish_reason") != "stop":
                        amb.append("truth_eos_finish_reason_not_stop")
                elif kind == "length":
                    if truth.get("eos_emitted_at") is not None or raw != req["max_tokens"]:
                        amb.append("truth_length_termination_inconsistent")
                    if parsed.get("finish_reason") != "length":
                        amb.append("truth_length_finish_reason_not_length")
                elif kind == "zero_output":
                    if raw != 0 or N is not None and N != 1:
                        amb.append("truth_zero_output_clamp_inconsistent")
                else:
                    amb.append("truth_unknown_finish_kind")
                # EOS token included in count; zero-output clamp check
                if isinstance(raw, int) and raw == 0:
                    res["notes"].append("raw_committed_zero_clamped_to_1_by_http_max_1")
            if isinstance(truth.get("decode_samples_after"), int) and prod["single_samples"]["decode"]:
                before_samples = truth.get("decode_samples_before")
                if isinstance(before_samples, int) and N is not None:
                    expected_delta = 1 if (N > 1 and prod["decode_duration_ns_bounds"] is not None) else 0
                    if truth["decode_samples_after"] - before_samples != expected_delta:
                        amb.append("truth_decode_sample_delta_mismatch")
        obs = client.get("token_digest_observed")
        if isinstance(obs, str) and isinstance(truth.get("token_digest"), str):
            if obs == truth["token_digest"]:
                identity["token_identity"] = "client_digest_matches_truth"
            else:
                identity["token_identity"] = "client_digest_mismatch"
                amb.append("client_token_digest_mismatch")
        elif isinstance(obs, str):
            identity["token_identity"] = "client_digest_unverified_no_truth"
            res["limitations"].append("client_token_digest_without_independent_truth")
    else:
        res["limitations"].append("no_issuer_truth_hidden_producer_ns_and_samples_unverified")
    # EOS/Length inference without truth.
    if parsed.get("finish_reason") == "stop" and N is not None:
        identity["eos_like_stop_unobservable_from_counters"] = True
    elif parsed.get("finish_reason") == "length" and N is not None and N != req["max_tokens"]:
        amb.append("finish_length_with_completion_below_max_tokens")
    res["identity"] = identity

    # Determinism key (single doc) and sampled coordinate sensitivity warning.
    dk = determinism_key(doc)
    res["determinism"] = {
        "key": dk,
        "greedy_ignores_seed_step_seq": dk["mode"] == "greedy",
        "sampled_depends_on_step_id_seq_id_cache": dk["mode"] == "sampled",
    }
    if dk["mode"] == "sampled":
        res["notes"].append("sampled_tokens_depend_on_step_id_and_seq_id_not_seed_alone")
    if parsed.get("finish_reason") == "tool_calls":
        res["limitations"].append("tool_calls_finish_reason_overrides_length_in_http")

    # Status.
    reasons = []
    if inv:
        status = "invalid"
        reasons += inv
    elif client_failed and ad["requests"] == 0:
        status = "failed"
        reasons += ["client_failed_admin_recorded_no_request"] + amb + part
    elif amb or (client_failed and ad["requests"] >= 1) or (ad["requests"] != 1 and not client_failed):
        status = "ambiguous"
        reasons += amb
        if not amb:
            reasons += ["admin_requests_delta_not_one"]
        reasons += part
    elif part:
        status = "partial"
        reasons += part
    else:
        status = "ok"
    res["status"] = status
    res["reasons"] = list(dict.fromkeys(reasons))
    return res


def main(argv: list[str]) -> int:
    import sys
    if len(argv) != 1:
        print("usage: reduce.py <evidence.json>", file=sys.stderr)
        return 2
    try:
        with open(argv[0], "r", encoding="utf-8") as f:
            doc = json.load(f)
    except Exception as e:
        print(json.dumps({"status": "invalid", "reasons": [f"input_error:{type(e).__name__}"]}))
        return 2
    out = reduce_run(doc)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv[1:]))
