#!/usr/bin/env python3
"""Compact stdlib evaluation harness for the 12 Department C/F complete-task workloads.

Development-only: streaming SSE/JSON/think/tool parser, explicit token-tick timing,
exact rolling-10s floor, S=1/2/4/8 concurrency overlap, long-history fixtures with
synthetic tokenizer/framing counts (not native v3d counts), validators that never
execute model code/commands.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import http.client
import json
import math
import random
import re
import secrets
import statistics
import sys
import threading
import time
import urllib.parse
import zlib
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path

HARNESS_VERSION = "d77-workload-eval-v1"
SECOND_NS = 1_000_000_000
WINDOW_NS = 10 * SECOND_NS
MIN_ROLLING_TOKENS = 400
LIMIT_POSITIONS = 1_048_576
DEFAULT_LONG_TARGET = 409_600
DEFAULT_RESERVE = 16_384
DEFAULT_SPECULATIVE = 256
DONE = "[DONE]"
CHANNELS = ("reasoning", "visible", "tool")
V3D_CHUNK_OBJECT = "chat.completion.chunk"
V3D_COMPLETION_ID_RE = re.compile(r"^chatcmpl-[0-9a-f]{24}$")
V3D_SESSION_ID_RE = re.compile(r"^[0-9a-fA-F]{32}$")
POSITIONS_KIND = "synthetic"


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def pct(values, p):
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def ms(ns):
    return None if ns is None else round(ns / 1e6, 3)


def is_v3d_wire_session_id(value):
    return isinstance(value, str) and V3D_SESSION_ID_RE.fullmatch(value) is not None


def new_wire_session_id():
    """Fresh lowercase 32-hex v3d session header value for one return chain."""
    return secrets.token_hex(16)


def new_completion_id():
    """Mock/test completion id in the exact shape emitted by v3d completion_id()."""
    return "chatcmpl-" + secrets.token_hex(12)


def _valid_tool_call_id(value):
    return (isinstance(value, str) and bool(value)
            and all(33 <= ord(ch) <= 126 for ch in value))


class _CompletionIdentityRegistry:
    """Per-transport replay gate: each v3d completion id may appear once per run."""

    def __init__(self):
        self._lock = threading.Lock()
        self._seen = set()

    def claim(self, completion_id):
        with self._lock:
            if completion_id in self._seen:
                return False
            self._seen.add(completion_id)
            return True


def _claim_transport_completion_id(transport, completion_id):
    registry = getattr(transport, "_completion_registry", None)
    if isinstance(registry, _CompletionIdentityRegistry):
        return registry.claim(completion_id)
    return True


def _elapsed_ms(ns, origin):
    if type(ns) is not int or type(origin) is not int:
        return None
    return ms(ns - origin)


def gap_stats(times_ns):
    gaps = [b - a for a, b in zip(times_ns, times_ns[1:])]
    return {
        "n": len(gaps),
        "p50_ms": ms(pct(gaps, 50)),
        "p95_ms": ms(pct(gaps, 95)),
        "p99_ms": ms(pct(gaps, 99)),
        "max_ms": ms(max(gaps)) if gaps else None,
        "mean_ms": round(statistics.fmean(gaps) / 1e6, 3) if gaps else None,
    }


def worst_window(times, start, end, window=WINDOW_NS):
    """Exact minimum count in any [t, t+window) with t in [start, end-window]."""
    if type(start) is not int or type(end) is not int or end - start < window:
        raise ValueError("span shorter than window")
    n = len(times)
    left = right = 0
    t = start
    last = end - window
    best_count = n + 1
    best_t = start
    while True:
        while left < n and times[left] < t:
            left += 1
        while right < n and times[right] < t + window:
            right += 1
        count = right - left
        if count < best_count:
            best_count, best_t = count, t
        if t == last:
            return best_count, best_t
        t = min(last, times[left] + 1) if left < n else last


def rolling_10s(ticks, start, end, window=WINDOW_NS):
    """Continuous-time exact floor over [start, end); integer-ns closed-left/open-right."""
    span = end - start
    if span < window:
        return {"eligible_10s": False, "duration_s": round(span / 1e9, 3),
                "reason": "active span < 10s"}
    inside = [t for t in ticks if start <= t < end]
    count, witness = worst_window(inside, start, end, window)
    return {
        "eligible_10s": True,
        "method": "exact-continuous-closed-left-open-right-ns",
        "duration_s": round(span / 1e9, 3),
        "worst_10s_tokens": count,
        "worst_10s_tok_s": round(count / (window / 1e9), 2),
        "passed_400": count >= MIN_ROLLING_TOKENS,
        "witness_offset_s": round((witness - start) / 1e9, 3),
    }


# ---------------------------------------------------------------------------
# SSE decoder + stream assembly
# ---------------------------------------------------------------------------

@dataclass
class SseEvent:
    event: str
    data: str


class SseDecoder:
    """Incremental SSE decoder tolerant of arbitrary byte splits/CRLF/comments."""

    def __init__(self):
        self.buf = b""
        self.data_lines = []
        self.event_name = ""
        self._started_event = False

    def _dispatch(self):
        if not self._started_event and not self.data_lines:
            self.event_name = ""
            return None
        payload = "\n".join(self.data_lines)
        ev = SseEvent(self.event_name or "message", payload)
        self.data_lines = []
        self.event_name = ""
        self._started_event = False
        return ev

    def feed(self, data):
        if isinstance(data, str):
            data = data.encode("utf-8", errors="strict")
        self.buf += data
        out = []
        while b"\n" in self.buf:
            line, self.buf = self.buf.split(b"\n", 1)
            if line.endswith(b"\r"):
                line = line[:-1]
            if line == b"":
                ev = self._dispatch()
                if ev is not None:
                    out.append(ev)
                continue
            if line.startswith(b":"):
                continue
            text = line.decode("utf-8", errors="replace")
            field, sep, value = text.partition(":")
            if sep and value.startswith(" "):
                value = value[1:]
            if field == "data":
                self.data_lines.append(value)
                self._started_event = True
            elif field == "event":
                self.event_name = value
                self._started_event = True
            # id/retry ignored
        return out

    def finish(self):
        """Return leftover bytes or any pending unterminated SSE event (non-empty = truncated)."""
        leftover = self.buf
        self.buf = b""
        if self.data_lines or self._started_event or self.event_name:
            pending = "\n".join(self.data_lines).encode("utf-8", errors="replace")
            if leftover and pending:
                leftover = leftover + b"\n" + pending
            else:
                leftover = leftover or pending or b":incomplete"
        self.data_lines = []
        self.event_name = ""
        self._started_event = False
        return leftover


class ThinkSplitter:
    """Routes content to reasoning inside <think>...</think>, handling split tags."""

    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self):
        self.mode = "start"
        self.buf = ""
        self.unclosed_think = False
        self.dangling_tag_prefix = False

    @staticmethod
    def _longest_suffix_prefix(buf, tag):
        for k in range(min(len(buf), len(tag) - 1), 0, -1):
            if buf.endswith(tag[:k]):
                return k
        return 0

    def _emit_held(self, eof=False):
        if self.mode == "start":
            if not self.buf:
                return []
            if eof:
                text, self.buf = self.buf, ""
                self.mode = "visible"
                self.dangling_tag_prefix = True
                return [("visible", text)]
            if self.OPEN.startswith(self.buf):
                return []
            text, self.buf = self.buf, ""
            self.mode = "visible"
            return [("visible", text)]
        if self.mode == "reasoning":
            if not self.buf:
                return []
            if not eof:
                keep = self._longest_suffix_prefix(self.buf, self.CLOSE)
                drain = len(self.buf) - keep
                if drain <= 0:
                    return []
                text, self.buf = self.buf[:drain], self.buf[drain:]
                return [("reasoning", text)]
            text, self.buf = self.buf, ""
            return [("reasoning", text)] if text else []
        if self.mode == "visible":
            if not self.buf or not eof:
                return []
            text, self.buf = self.buf, ""
            self.dangling_tag_prefix = True
            return [("visible", text)]
        return []

    def feed(self, text):
        if not text:
            return []
        self.buf += text
        out = []
        while self.buf:
            if self.mode == "start":
                if self.buf.startswith(self.OPEN):
                    self.buf = self.buf[len(self.OPEN):]
                    self.mode = "reasoning"
                    continue
                if self.OPEN.startswith(self.buf):
                    break
                # Not a think start.
                self.mode = "visible"
                continue
            if self.mode == "reasoning":
                idx = self.buf.find(self.CLOSE)
                if idx >= 0:
                    text = self.buf[:idx]
                    if text:
                        out.append(("reasoning", text))
                    self.buf = self.buf[idx + len(self.CLOSE):]
                    self.mode = "visible"
                    continue
                out.extend(self._emit_held(eof=False))
                break
            if self.mode == "visible":
                idx = self.buf.find(self.OPEN)
                if idx >= 0:
                    if idx:
                        out.append(("visible", self.buf[:idx]))
                    self.buf = self.buf[idx + len(self.OPEN):]
                    self.mode = "reasoning"
                    continue
                keep = self._longest_suffix_prefix(self.buf, self.OPEN)
                drain = len(self.buf) - keep
                if drain > 0:
                    out.append(("visible", self.buf[:drain]))
                    self.buf = self.buf[drain:]
                break
        return out

    def finish(self):
        out = self._emit_held(eof=True)
        if self.mode == "reasoning":
            self.unclosed_think = True
        if self.mode == "start":
            self.mode = "visible"
        self.buf = ""
        return out


@dataclass
class RawStream:
    offer_ns: int
    start_ns: int
    end_ns: int
    status: int
    headers: dict
    events: list  # [(arrival_ns, dict | DONE)]
    error: str | None
    echo_model: bool = False  # scripted mock: bind model to the request like v3d


@dataclass
class ParsedStream:
    offer_ns: int
    start_ns: int
    end_ns: int
    status: int
    headers: dict
    errors: list = field(default_factory=list)
    server_error: dict | None = None
    done_seen: bool = False
    finish_reason: str | None = None
    finish_ns: int | None = None
    usage: dict = field(default_factory=dict)
    reasoning_text: str = ""
    visible_text: str = ""
    tool_calls: list = field(default_factory=list)
    tool_fragments: int = 0
    chunk_times: list = field(default_factory=list)
    chunk_kinds: list = field(default_factory=list)
    first_delta_ns: int | None = None
    first_reasoning_ns: int | None = None
    first_visible_ns: int | None = None
    first_tool_fragment_ns: int | None = None
    token_ticks: list = field(default_factory=list)
    queue_ms: float | None = None
    engine_ms: float | None = None
    queue_engine_observable: bool = False
    queue_engine_source: str | None = None
    unclosed_think: bool = False
    completion_id: str | None = None
    completion_object: str | None = None
    completion_created: int | None = None
    completion_model: str | None = None


def _header(headers, name):
    for key, value in (headers or {}).items():
        if key.lower() == name.lower():
            return value
    return None


def _parse_ms_value(value, label, errors):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"invalid {label}: not a number")
        return None
    num = float(value)
    if not math.isfinite(num) or num < 0:
        errors.append(f"invalid {label}: must be finite >= 0")
        return None
    return num


def _read_explicit_timings(container, parsed, source):
    if not isinstance(container, dict):
        parsed.errors.append(f"invalid {source}: not an object")
        return
    found = False
    for key, attr in (("queue_ms", "queue_ms"), ("engine_ms", "engine_ms")):
        if key in container and container[key] is not None:
            value = _parse_ms_value(container[key], f"{source}.{key}", parsed.errors)
            if value is not None:
                setattr(parsed, attr, value)
                found = True
    if found:
        parsed.queue_engine_observable = True
        parsed.queue_engine_source = source


def _error_once(parsed, message):
    if message not in parsed.errors:
        parsed.errors.append(message)


def _validate_completion_identity(parsed, payload):
    missing = [key for key in ("id", "object", "created", "model") if key not in payload]
    if missing:
        _error_once(parsed, "missing completion identity field(s): " + ",".join(missing))
        return
    cid = payload.get("id")
    obj = payload.get("object")
    created = payload.get("created")
    model = payload.get("model")
    if not isinstance(cid, str) or V3D_COMPLETION_ID_RE.fullmatch(cid) is None:
        _error_once(parsed, "invalid completion identity: id")
        return
    if obj != V3D_CHUNK_OBJECT:
        _error_once(parsed, "invalid completion identity: object")
        return
    if type(created) is not int or created < 0:
        _error_once(parsed, "invalid completion identity: created")
        return
    if not isinstance(model, str) or not model.strip():
        _error_once(parsed, "invalid completion identity: model")
        return
    if parsed.completion_id is None:
        parsed.completion_id = cid
        parsed.completion_object = obj
        parsed.completion_created = created
        parsed.completion_model = model
    elif (cid, obj, created, model) != (parsed.completion_id, parsed.completion_object,
                                        parsed.completion_created, parsed.completion_model):
        _error_once(parsed, "completion identity mismatch across stream frames")


def _sanitize_usage(usage, errors):
    """Validate and keep only typed usage fields; malformed values are errors, never raw."""
    if not isinstance(usage, dict):
        errors.append("invalid usage object")
        return {}
    out = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if key in usage and usage[key] is not None:
            value = usage[key]
            if type(value) is not int or value < 0:
                errors.append(f"invalid usage {key}: must be nonnegative integer")
            else:
                out[key] = value
    for dkey, field in (("prompt_tokens_details", "cached_tokens"),
                        ("completion_tokens_details", "reasoning_tokens")):
        if dkey in usage and usage[dkey] is not None:
            value = usage[dkey]
            if not isinstance(value, dict):
                errors.append(f"invalid usage {dkey}: must be object")
                continue
            cleaned = {}
            if field in value and value[field] is not None:
                item = value[field]
                if type(item) is not int or item < 0:
                    errors.append(f"invalid usage {dkey}.{field}: must be nonnegative integer")
                else:
                    cleaned[field] = item
            out[dkey] = cleaned
    return out


def analyze_raw(raw: RawStream) -> ParsedStream:
    p = ParsedStream(offer_ns=raw.offer_ns, start_ns=raw.start_ns, end_ns=raw.end_ns,
                     status=raw.status, headers=dict(raw.headers or {}))
    # Timeline bounds are part of the wire contract; fail closed on impossible clocks.
    if (not all(type(v) is int for v in (raw.offer_ns, raw.start_ns, raw.end_ns))
            or raw.offer_ns < 0):
        p.errors.append("invalid stream timeline bounds")
    elif not (raw.offer_ns <= raw.start_ns <= raw.end_ns):
        p.errors.append("inconsistent stream timeline bounds")
    # Explicit header timings (only if present).
    hdr = {}
    if _header(p.headers, "x-halomesh-queue-ms") is not None:
        hdr["queue_ms"] = _header(p.headers, "x-halomesh-queue-ms")
    if _header(p.headers, "x-halomesh-engine-ms") is not None:
        hdr["engine_ms"] = _header(p.headers, "x-halomesh-engine-ms")
    if hdr:
        for k, v in list(hdr.items()):
            try:
                hdr[k] = float(v)
            except (TypeError, ValueError):
                p.errors.append(f"invalid header {k}")
        _read_explicit_timings(hdr, p, "headers")
    if raw.error:
        p.errors.insert(0, raw.error)
        return p
    splitter = ThinkSplitter()
    tools = {}
    tick_prev = None
    prev_ns = -1
    usage_seen = False
    for ns, payload in raw.events or []:
        if type(ns) is not int or ns < prev_ns:
            p.errors.append("non-monotone stream event timestamps")
            break
        prev_ns = ns
        if (all(type(v) is int for v in (p.start_ns, p.end_ns))
                and not (p.start_ns <= ns <= p.end_ns)):
            if "event timestamp outside stream bounds" not in p.errors:
                p.errors.append("event timestamp outside stream bounds")
        if payload == DONE:
            if p.done_seen:
                p.errors.append("duplicate [DONE]")
            p.done_seen = True
            continue
        if p.done_seen:
            p.errors.append("event after [DONE]")
            break
        if not isinstance(payload, dict):
            p.errors.append("non-object SSE data")
            continue
        if "error" in payload and payload["error"] is not None:
            p.server_error = payload["error"]
            msg = payload["error"].get("message") if isinstance(payload["error"], dict) else str(payload["error"])
            p.errors.append(f"server error frame: {msg}")
            continue
        _validate_completion_identity(p, payload)
        if payload.get("halomesh_timings") is not None:
            _read_explicit_timings(payload["halomesh_timings"], p, "chunk.halomesh_timings")
        if payload.get("timings") is not None:
            _read_explicit_timings(payload["timings"], p, "chunk.timings")
        if payload.get("token_ticks") is not None:
            ticks = payload["token_ticks"]
            if not isinstance(ticks, list):
                p.errors.append("token_ticks must be a list")
            elif p.finish_reason is not None:
                p.errors.append("token_tick after finish_reason")
            else:
                for item in ticks:
                    if (not isinstance(item, dict) or type(item.get("tick_ns")) is not int
                            or item.get("channel") not in CHANNELS):
                        p.errors.append("invalid token_tick entry")
                        continue
                    tick_ns = item["tick_ns"]
                    if tick_ns < 0 or (tick_prev is not None and tick_ns < tick_prev):
                        p.errors.append("non-monotone or negative token_tick timestamp")
                        continue
                    if type(p.offer_ns) is int and tick_ns < p.offer_ns:
                        p.errors.append("token_tick before offer")
                        continue
                    if type(p.start_ns) is int and tick_ns < p.start_ns:
                        p.errors.append("token_tick before stream start")
                        continue
                    if tick_ns > ns:
                        p.errors.append("token_tick after delivery")
                        continue
                    tick_prev = tick_ns
                    p.token_ticks.append({"tick_ns": tick_ns, "channel": item["channel"]})
        if payload.get("usage") is not None:
            if usage_seen:
                p.errors.append("duplicate usage frame")
            else:
                usage_seen = True
                usage = payload["usage"]
                if not isinstance(usage, dict):
                    p.errors.append("invalid usage object")
                else:
                    p.usage = _sanitize_usage(usage, p.errors)
        choices = payload.get("choices")
        if choices is None:
            continue
        if not isinstance(choices, list):
            p.errors.append("choices must be a list")
            continue
        if not choices:
            continue
        if len(choices) != 1 or not isinstance(choices[0], dict):
            p.errors.append("expected exactly one choice")
            continue
        choice = choices[0]
        choice_index = choice.get("index", 0)
        if type(choice_index) is not int or choice_index != 0:
            p.errors.append(f"incompatible choice index {choice_index!r}")
            continue
        finished_before = p.finish_reason is not None
        fr = choice.get("finish_reason")
        if fr:
            if p.finish_reason is not None:
                p.errors.append("duplicate finish_reason")
            p.finish_reason = str(fr)
            p.finish_ns = ns
        delta = choice.get("delta") or {}
        if not isinstance(delta, dict):
            p.errors.append("delta must be an object")
            continue
        if finished_before:
            if delta.get("reasoning_content") or delta.get("content") or delta.get("tool_calls"):
                if "delta after finish_reason" not in p.errors:
                    p.errors.append("delta after finish_reason")
            continue
        chunk_had_fragment = False
        chunk_kinds = []
        r = delta.get("reasoning_content")
        if r:
            if not isinstance(r, str):
                p.errors.append("reasoning_content must be a string")
            else:
                chunk_had_fragment = True
                chunk_kinds.append("reasoning")
                if p.first_reasoning_ns is None:
                    p.first_reasoning_ns = ns
                p.reasoning_text += r
        c = delta.get("content")
        if c:
            if not isinstance(c, str):
                p.errors.append("content must be a string")
            else:
                chunk_had_fragment = True
                for ch, text in splitter.feed(c):
                    if not text:
                        continue
                    chunk_kinds.append(ch)
                    if ch == "reasoning":
                        if p.first_reasoning_ns is None:
                            p.first_reasoning_ns = ns
                        p.reasoning_text += text
                    else:
                        if p.first_visible_ns is None:
                            p.first_visible_ns = ns
                        p.visible_text += text
        tcs = delta.get("tool_calls")
        if tcs:
            if not isinstance(tcs, list):
                p.errors.append("tool_calls must be a list")
            else:
                for tc in tcs:
                    if not isinstance(tc, dict):
                        p.errors.append("invalid tool_call fragment")
                        continue
                    idx = tc.get("index", 0)
                    if type(idx) is not int or idx < 0:
                        p.errors.append("invalid tool_call index")
                        continue
                    fn = tc.get("function") or {}
                    if not isinstance(fn, dict):
                        p.errors.append("invalid tool_call function")
                        continue
                    name_frag = fn.get("name") or ""
                    args_frag = fn.get("arguments") or ""
                    if not all(isinstance(x, str) for x in (name_frag, args_frag)):
                        p.errors.append("non-string tool_call fragment")
                        continue
                    is_start = idx not in tools
                    entry = tools.setdefault(idx, {
                        "index": idx, "id": "", "type": "", "name": "", "arguments": ""})
                    if is_start:
                        # v3d tool_start_chunk carries id + type; args fragments omit both.
                        if "id" not in tc:
                            p.errors.append("missing tool_call id")
                        elif not _valid_tool_call_id(tc["id"]):
                            p.errors.append("invalid tool_call id")
                        else:
                            entry["id"] = tc["id"]
                        if "type" not in tc:
                            p.errors.append("missing tool_call type")
                        elif type(tc["type"]) is not str or tc["type"] != "function":
                            p.errors.append("invalid tool_call type")
                        else:
                            entry["type"] = "function"
                    else:
                        if "id" in tc:
                            if not _valid_tool_call_id(tc["id"]):
                                p.errors.append("invalid tool_call id")
                            elif tc["id"] != entry["id"]:
                                p.errors.append("conflicting tool_call id")
                        if "type" in tc:
                            if type(tc["type"]) is not str or tc["type"] != "function":
                                p.errors.append("invalid tool_call type")
                            elif entry["type"] and entry["type"] != tc["type"]:
                                p.errors.append("conflicting tool_call type")
                    entry["name"] += name_frag
                    entry["arguments"] += args_frag
                    chunk_had_fragment = True
                    chunk_kinds.append("tool")
                    p.tool_fragments += 1
                    if p.first_tool_fragment_ns is None:
                        p.first_tool_fragment_ns = ns
        if chunk_had_fragment:
            p.chunk_times.append(ns)
            p.chunk_kinds.append(chunk_kinds[0] if chunk_kinds else "tool")
            if p.first_delta_ns is None:
                p.first_delta_ns = ns
    # EOF flush of think buffer.
    for ch, text in splitter.finish():
        if not text:
            continue
        if ch == "reasoning":
            p.reasoning_text += text
        else:
            p.visible_text += text
    p.unclosed_think = splitter.unclosed_think
    if p.unclosed_think:
        p.errors.append("unclosed <think> tag")
    if splitter.dangling_tag_prefix:
        p.errors.append("dangling <think> tag prefix")
    # Tool call finalize (strict JSON object).
    calls = []
    seen_tool_ids = set()
    for idx in sorted(tools):
        entry = dict(tools[idx])
        if entry["id"]:
            if entry["id"] in seen_tool_ids:
                p.errors.append("duplicate tool_call id")
            seen_tool_ids.add(entry["id"])
        raw_args = entry["arguments"]
        entry["args_error"] = None
        entry["parsed_args"] = None
        if raw_args.strip() == "":
            entry["args_error"] = "empty tool arguments"
        else:
            try:
                parsed_args = json.loads(raw_args)
                if not isinstance(parsed_args, dict):
                    entry["args_error"] = "tool arguments must be a JSON object"
                else:
                    entry["parsed_args"] = parsed_args
            except (ValueError, TypeError) as exc:
                entry["args_error"] = f"invalid tool arguments JSON: {exc}"
        calls.append(entry)
    p.tool_calls = calls
    # Usage is mandatory for include_usage streams; check it is present, typed and plausible.
    if not usage_seen:
        p.errors.append("missing usage")
    else:
        for key in ("prompt_tokens", "completion_tokens"):
            if (type(p.usage.get(key)) is not int
                    and not any(f"invalid usage {key}" in e for e in p.errors)):
                p.errors.append(f"missing usage {key}")
        prompt = p.usage.get("prompt_tokens")
        completion = p.usage.get("completion_tokens")
        if type(prompt) is int and type(completion) is int:
            total = p.usage.get("total_tokens")
            if type(total) is int and total != prompt + completion:
                p.errors.append("usage total_tokens mismatch")
            pd = p.usage.get("prompt_tokens_details")
            if isinstance(pd, dict) and type(pd.get("cached_tokens")) is int and pd["cached_tokens"] > prompt:
                p.errors.append("usage cached_tokens exceeds prompt_tokens")
            cd = p.usage.get("completion_tokens_details")
            if isinstance(cd, dict) and type(cd.get("reasoning_tokens")) is int \
                    and cd["reasoning_tokens"] > completion:
                p.errors.append("usage reasoning_tokens exceeds completion_tokens")
            has_output = bool(p.visible_text.strip() or p.reasoning_text.strip()
                              or p.tool_fragments or p.tool_calls or p.token_ticks)
            if completion == 0 and has_output:
                p.errors.append("usage completion_tokens zero for nonempty output")
    # Post-parse tick bounds: ticks may never land after the finish frame.
    if (p.finish_ns is not None and p.token_ticks
            and p.token_ticks[-1]["tick_ns"] > p.finish_ns
            and "token_tick after finish_reason" not in p.errors):
        p.errors.append("token_tick after finish_reason")
    # Tick consistency checks.
    if p.token_ticks:
        completion = p.usage.get("completion_tokens") if isinstance(p.usage, dict) else None
        if type(completion) is int and completion != len(p.token_ticks):
            p.errors.append(f"token_ticks count {len(p.token_ticks)} != completion_tokens {completion}")
        details = p.usage.get("completion_tokens_details") if isinstance(p.usage, dict) else None
        if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
            r_count = sum(1 for t in p.token_ticks if t["channel"] == "reasoning")
            if r_count != details["reasoning_tokens"]:
                p.errors.append(
                    f"reasoning token_ticks {r_count} != usage.reasoning_tokens {details['reasoning_tokens']}")
        has_output = {
            "reasoning": bool(p.reasoning_text),
            "visible": bool(p.visible_text),
            "tool": bool(p.tool_fragments),
        }
        for ch in CHANNELS:
            count = sum(1 for t in p.token_ticks if t["channel"] == ch)
            if count and not has_output[ch]:
                p.errors.append(f"token_tick channel {ch} has no {ch} output")
            elif has_output[ch] and not count:
                p.errors.append(f"{ch} output has no token_tick channel {ch}")
    if (p.token_ticks and type(p.end_ns) is int and p.end_ns >= 0
            and p.token_ticks[-1]["tick_ns"] > p.end_ns):
        p.errors.append("token_tick after stream end")
    if not p.done_seen:
        p.errors.append("stream ended without [DONE]") if not p.errors else None
    if raw.status == 200 and p.server_error is None and p.completion_id is None:
        _error_once(p, "missing completion identity")
    return p


def _ticks_in(ticks, start=None, end=None):
    out = []
    for t in ticks:
        ns = t["tick_ns"]
        if start is not None and ns < start:
            continue
        if end is not None and ns >= end:
            continue
        out.append(t)
    return out


def measure_ticks(ticks, start, end, window=WINDOW_NS):
    """Exact token-tick metrics over [start, end); caller guarantees exact ticks."""
    inside = _ticks_in(ticks, start, end)
    times = [t["tick_ns"] for t in inside]
    channel_counts = {ch: sum(1 for t in inside if t["channel"] == ch) for ch in CHANNELS}
    span = end - start
    out = {
        "exact_token_ticks": len(times),
        "channel_ticks": channel_counts,
        "active_span_s": round(span / 1e9, 3),
        "active_tok_s": round(len(times) / (span / 1e9), 2) if span > 0 else None,
        "itl_ms": gap_stats(times),
        "silence_ms": ms(max([times[0] - start if times else span,
                              end - times[-1] if times else 0]
                             + [b - a for a, b in zip(times, times[1:])]))
        if times else ms(span),
        "rolling_10s": rolling_10s(times, start, end, window),
    }
    if len(times) >= 2 and times[-1] > times[0]:
        out["decode_tok_s"] = round((len(times) - 1) / ((times[-1] - times[0]) / 1e9), 2)
    else:
        out["decode_tok_s"] = None
    if len(times) >= 2:
        out["first_tick_ns"] = times[0]
        out["last_tick_ns"] = times[-1]
    return out


_TIMING_ERROR_MARKERS = (
    "timeline bounds", "non-monotone stream event", "event timestamp outside",
    "token_tick", "usage", "choice", "completion identity", "completion model",
    "tool_call id", "tool_call type",
)


def _timing_trustworthy(parsed):
    return not any(marker in err for err in parsed.errors for marker in _TIMING_ERROR_MARKERS)


def _starvation_view(rolling):
    rolling = rolling if isinstance(rolling, dict) else {}
    eligible = bool(rolling.get("eligible_10s"))
    passed = bool(rolling.get("passed_400"))
    return {
        "eligible_10s": eligible,
        "passed_400": passed,
        "starved": eligible and not passed,
        "worst_10s_tokens": rolling.get("worst_10s_tokens"),
        "worst_10s_tok_s": rolling.get("worst_10s_tok_s"),
        "reason": rolling.get("reason"),
    }


def _diagnostic_metrics(measure):
    out = dict(measure)
    out["starvation"] = _starvation_view(measure.get("rolling_10s"))
    return out


def timing_summary(parsed: ParsedStream, completed_tool_ns=None,
                   active_start_ns=None, active_end_ns=None, qualify=True):
    offer = parsed.offer_ns
    t = {
        "offer_ns": offer,
        "first_delta_ns": parsed.first_delta_ns,
        "first_reasoning_ns": parsed.first_reasoning_ns,
        "first_visible_ns": parsed.first_visible_ns,
        "first_tool_fragment_ns": parsed.first_tool_fragment_ns,
        "completed_tool_ns": completed_tool_ns,
        "end_ns": parsed.end_ns,
        "first_delta_ms": _elapsed_ms(parsed.first_delta_ns, offer),
        "first_reasoning_ms": _elapsed_ms(parsed.first_reasoning_ns, offer),
        "first_visible_ms": _elapsed_ms(parsed.first_visible_ns, offer),
        "first_tool_fragment_ms": _elapsed_ms(parsed.first_tool_fragment_ns, offer),
        "completed_tool_ms": _elapsed_ms(completed_tool_ns, offer),
        "end_ms": _elapsed_ms(parsed.end_ns, offer),
        "queue_ms": parsed.queue_ms,
        "engine_ms": parsed.engine_ms,
        "queue_engine_observable": parsed.queue_engine_observable,
        "queue_engine_source": parsed.queue_engine_source,
        "chunk_count": len(parsed.chunk_times),
        "chunk_gap_ms": gap_stats(parsed.chunk_times),
        "chunk_kinds": parsed.chunk_kinds,
        "reasoning_chars": len(parsed.reasoning_text),
        "visible_chars": len(parsed.visible_text),
        "tool_fragments": parsed.tool_fragments,
        "tool_calls": len(parsed.tool_calls),
        "reasoning_sha256": hashlib.sha256(parsed.reasoning_text.encode()).hexdigest()[:16],
        "visible_sha256": hashlib.sha256(parsed.visible_text.encode()).hexdigest()[:16],
    }
    ticks = parsed.token_ticks
    usage = parsed.usage if isinstance(parsed.usage, dict) else {}
    completion = usage.get("completion_tokens")
    observable = (bool(ticks) and type(completion) is int and completion == len(ticks)
                  and _timing_trustworthy(parsed))
    measure = first_tick_ms = tokens_per_chunk = None
    if observable:
        start = ticks[0]["tick_ns"] if active_start_ns is None else active_start_ns
        end = parsed.end_ns if active_end_ns is None else active_end_ns
        measure = measure_ticks(ticks, start, end)
        first_tick_ms = _elapsed_ms(ticks[0]["tick_ns"], offer)
        tokens_per_chunk = (round(len(ticks) / len(parsed.chunk_times), 3)
                            if parsed.chunk_times else None)
        diag = _diagnostic_metrics(measure)
        diag["first_token_tick_ms"] = first_tick_ms
        diag["tokens_per_chunk"] = tokens_per_chunk
        t["token_timing_observable"] = True
        t["diagnostic_token_timing"] = {"observable": True, **diag}
    else:
        reason = ("exact token ticks incomplete or inconsistent" if ticks
                  else "exact token ticks unavailable")
        t["token_timing_observable"] = False
        t["diagnostic_token_timing"] = {
            "observable": False, "reason": reason, "exact_token_ticks": None,
            "channel_ticks": None, "decode_tok_s": None, "active_tok_s": None,
            "itl_ms": None, "silence_ms": None, "rolling_10s": None, "starvation": None,
        }
    if observable and qualify:
        t.update(measure)
        t["first_token_tick_ms"] = first_tick_ms
        t["tokens_per_chunk"] = tokens_per_chunk
        t["exact_token_timing"] = True
    else:
        reason = ("stream did not qualify" if observable
                  else ("exact token ticks incomplete or inconsistent" if ticks
                        else "exact token ticks unavailable"))
        t.update({
            "exact_token_timing": False,
            "exact_token_ticks": None,
            "channel_ticks": None,
            "first_token_tick_ms": None,
            "decode_tok_s": None,
            "active_tok_s": None,
            "itl_ms": None,
            "silence_ms": None,
            "tokens_per_chunk": None,
            "rolling_10s": {"eligible_10s": False, "reason": reason},
        })
        details = usage.get("completion_tokens_details")
        rt = details.get("reasoning_tokens") if isinstance(details, dict) else None
        if type(rt) is int:
            t["reasoning_tokens_usage"] = rt
    return t


# ---------------------------------------------------------------------------
# Synthetic stdlib tokenizer + synthetic chat framing + long-history fixtures
# ---------------------------------------------------------------------------

TOKENIZER_ID = "hm-synth-regex-v1"
FRAMING_ID = "hm-synthetic-chat-framing-v1"
_TOKEN_RE = re.compile(r"\n|[ \t]+|[A-Za-z_][A-Za-z0-9_]*|[0-9]+|.", re.S)
_FRAME_IDS = {
    "BOS": 0x10, "USER": 0x11, "ASSISTANT": 0x12, "TOOL": 0x13,
    "SYSTEM": 0x14, "MSG_END": 0x15, "TOOLS_OPEN": 0x16, "TOOLS_CLOSE": 0x17,
    "GEN": 0x18, "THINK_OPEN": 0x19,
}
TOOL_PREAMBLE = (
    "\n\n## Tools\n\nYou have access to a set of tools. Emit calls as a DSML calls block; "
    "string parameters are raw, non-string parameters are JSON.\n\n### Available Tool Schemas\n"
)


class SyntheticTokenizer:
    """Deterministic regex tokenizer with explicit synthetic vocabulary (not DeepSeek)."""
    id = TOKENIZER_ID

    def __init__(self):
        self._cache = {"\n": 0x10000001, " ": 0x10000002}

    def _id(self, token):
        val = self._cache.get(token)
        if val is None:
            val = 0x10000000 | (zlib.crc32(token.encode("utf-8")) & 0x0FFFFFFF)
            self._cache[token] = val
        return val

    def encode(self, text):
        return [self._id(m.group(0)) for m in _TOKEN_RE.finditer(text or "")]

    def count(self, text):
        return sum(1 for _ in _TOKEN_RE.finditer(text or ""))


def _role_id(role):
    return {"user": _FRAME_IDS["USER"], "assistant": _FRAME_IDS["ASSISTANT"],
            "tool": _FRAME_IDS["TOOL"], "system": _FRAME_IDS["SYSTEM"]}[role]


def native_layout(tok, messages, tools=None, thinking=False):
    """Count synthetic framing separately from content/tool tokens; not DeepSeek native framing."""
    content_ids = []
    framing_ids = list([_FRAME_IDS["BOS"]])
    tool_ids = []
    if tools:
        blob = json.dumps(tools, sort_keys=True, separators=(",", ":"))
        tool_ids = tok.encode(blob)
        framing_ids.append(_FRAME_IDS["TOOLS_OPEN"])
        framing_ids.extend(tok.encode(TOOL_PREAMBLE))
        framing_ids.append(_FRAME_IDS["TOOLS_CLOSE"])
    for msg in messages:
        framing_ids.append(_role_id(msg["role"]))
        content_ids.extend(tok.encode(msg.get("content") or ""))
        if msg.get("tool_calls"):
            blob = json.dumps(msg["tool_calls"], sort_keys=True, separators=(",", ":"))
            tool_ids.extend([_FRAME_IDS["TOOLS_OPEN"]] + tok.encode(blob))
        framing_ids.append(_FRAME_IDS["MSG_END"])
    framing_ids.extend([_FRAME_IDS["ASSISTANT"], _FRAME_IDS["GEN"]])
    if thinking:
        framing_ids.append(_FRAME_IDS["THINK_OPEN"])
    rendered = framing_ids + tool_ids + content_ids
    return {
        "content_tokens": len(content_ids),
        "framing_tokens": len(framing_ids),
        "tool_tokens": len(tool_ids),
        "total": len(rendered),
        "_rendered": rendered,
        "_content": content_ids,
    }


def count_native_positions(tok, messages, tools=None, thinking=False):
    """Synthetic position count (name kept for test compatibility; not a native v3d count)."""
    layout = native_layout(tok, messages, tools, thinking)
    # Independent sum path must equal rendered IDs.
    assert layout["content_tokens"] + layout["framing_tokens"] + layout["tool_tokens"] == len(layout["_rendered"])
    return {k: layout[k] for k in ("content_tokens", "framing_tokens", "tool_tokens", "total")}


def _token_digest(ids):
    import struct as _struct
    return hashlib.sha256(_struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


_LONG_WORDS = (
    "sensor", "ledger", "ring", "cache", "route", "shard", "pipe", "quota",
    "window", "prefetch", "token", "draft", "verify", "queue", "budget", "epoch",
)
_LONG_ACTIONS = ("observed", "deferred", "committed", "released", "pinned", "evicted", "replayed", "clamped")


def _long_block(stream, i, rng):
    # ~30-36 tokens/block; variable token count enables exact whole-block tail fill.
    n = rng.randint(10, 99)
    extra = " ".join(rng.choice(_LONG_WORDS) for _ in range(rng.randint(0, 4)))
    return (
        f"r{stream:02x}-{i:05d} {rng.choice(_LONG_WORDS)} {rng.choice(_LONG_ACTIONS)} "
        f"{rng.choice(_LONG_WORDS)}#{n} at step {rng.randrange(100000)} "
        f"delta={rng.randrange(1, 999)}.{rng.randrange(10)} "
        f"note={rng.choice(_LONG_ACTIONS)}-{rng.choice(_LONG_WORDS)} extra={extra}\n"
    )


def build_long_history(stream, target=DEFAULT_LONG_TARGET, task=None, tools=None,
                       thinking=False, tok=None, reserve=DEFAULT_RESERVE,
                       speculative=DEFAULT_SPECULATIVE):
    """Build user content = whole blocks + task with exact synthetic positions == target."""
    if type(stream) is not int or stream < 0:
        raise ValueError("stream must be nonnegative int")
    if type(target) is not int or target < 64:
        raise ValueError("target too small")
    tok = tok or SyntheticTokenizer()
    task = task if task is not None else "Summarize the key evidence in the ledger and give the next step."
    tail = "\n" + task
    task_ids = tok.encode(tail)
    empty = native_layout(tok, [{"role": "user", "content": ""}], tools, thinking)
    desired = target - (empty["framing_tokens"] + empty["tool_tokens"]) - len(task_ids)
    if desired < 4:
        raise ValueError("target smaller than mandatory framing + task")
    rng = random.Random(0xD39 + stream * 100003)
    blocks, counts = [], []
    used = 0
    idx = 0
    while desired - used > 1024:
        b = _long_block(stream, idx, rng)
        idx += 1
        c = tok.count(b)
        blocks.append(b); counts.append(c); used += c
    for attempt in range(6):
        gap = desired - used
        if gap == 0:
            break
        pool, reachable = [], {0: None}
        found = False
        for _ in range(4096):
            b = _long_block(stream, idx, rng)
            idx += 1
            c = tok.count(b)
            if c <= gap:
                pool.append(b)
                for s in list(reachable):
                    ns = s + c
                    if ns <= gap and ns not in reachable:
                        reachable[ns] = (s, len(pool) - 1)
                if gap in reachable:
                    found = True
                    break
        if found:
            selected = []
            cur = gap
            while cur:
                prev, pi = reachable[cur]
                selected.append(pool[pi])
                cur = prev
            selected.reverse()
            for b in selected:
                blocks.append(b); counts.append(tok.count(b)); used += tok.count(b)
            break
        if not blocks:
            raise ValueError("cannot fill exact token gap")
        removed = blocks.pop()
        used -= counts.pop()
    if used != desired:
        raise ValueError(f"long history exact fill failed: {used} != {desired}")
    history_text = "".join(blocks)
    content = history_text + tail
    if len(tok.encode(history_text)) != desired:
        raise ValueError("block additivity failed")
    whole = tok.encode(content)
    layout = native_layout(tok, [{"role": "user", "content": content}], tools, thinking)
    if len(whole) + layout["framing_tokens"] + layout["tool_tokens"] != target:
        raise ValueError("synthetic positions mismatch")
    if layout["total"] != target or len(layout["_rendered"]) != target:
        raise ValueError(f"long history positions {layout['total']} != {target}")
    if layout["_content"] != whole:
        raise ValueError("content count path mismatch")
    anchors = []
    acc = 0
    for i, c in enumerate(counts):
        if i in (0, len(counts) // 2, len(counts) - 1):
            anchors.append(acc)
        acc += c
    remaining = LIMIT_POSITIONS - target - reserve - speculative
    if remaining < 0:
        raise ValueError("long history does not fit limit/reserve")
    receipt = {
        "stream": stream,
        "tokenizer": tok.id,
        "framing": FRAMING_ID,
        "positions_kind": POSITIONS_KIND,
        "native_count_verified": False,
        "target": target,
        "positions": layout["total"],
        "content_tokens": len(whole),
        "history_tokens": desired,
        "task_tokens": len(task_ids),
        "framing_tokens": layout["framing_tokens"],
        "tool_tokens": layout["tool_tokens"],
        "blocks": len(blocks),
        "anchors": anchors,
        "sha256": _token_digest(layout["_rendered"]),
        "reserve": reserve,
        "speculative": speculative,
        "remaining": remaining,
        "fits": target + reserve + speculative <= LIMIT_POSITIONS,
        "tools": bool(tools),
        "thinking": bool(thinking),
    }
    return {
        "messages": [{"role": "user", "content": content}],
        "receipt": receipt,
        "_content_ids": whole,
        "_rendered_ids": layout["_rendered"],
    }


def verify_long_histories(streams=8, target=DEFAULT_LONG_TARGET, tasks=None, tools=None,
                          thinking=False):
    """Build independent histories, verify synthetic counts and pairwise content prefix."""
    receipts = []
    contents = []
    for stream in range(streams):
        task = tasks[stream] if tasks else None
        h = build_long_history(stream, target=target, task=task, tools=tools, thinking=thinking)
        receipts.append(h["receipt"])
        contents.append(h["_content_ids"])
    lcps = []
    for i in range(len(contents)):
        for j in range(i + 1, len(contents)):
            a, b = contents[i], contents[j]
            k = 0
            while k < min(len(a), len(b)) and a[k] == b[k]:
                k += 1
            lcps.append(k)
    if lcps and any(lcps):
        raise ValueError(f"long histories share content prefixes: {max(lcps)}")
    if len({r["sha256"] for r in receipts}) != len(receipts):
        raise ValueError("duplicate long history digest")
    return {
        "target": target,
        "tokenizer": TOKENIZER_ID,
        "framing": FRAMING_ID,
        "positions_kind": POSITIONS_KIND,
        "native_count_verified": False,
        "sessions": receipts,
        "pairwise_content_lcp": {"pairs": len(lcps), "min": min(lcps) if lcps else 0,
                                 "max": max(lcps) if lcps else 0},
        "shared_blocks": 0,
    }


# ---------------------------------------------------------------------------
# JSON schema + safe AST interpreter (never exec/eval model Python)
# ---------------------------------------------------------------------------

class CodeRejected(ValueError):
    pass


def _strict_equal(got, want):
    """Recursive type-strict equality (bool/int/float/list/dict never alias across types)."""
    if type(got) is not type(want):
        return False
    if isinstance(want, (list, tuple)):
        return len(got) == len(want) and all(_strict_equal(a, b) for a, b in zip(got, want))
    if isinstance(want, dict):
        return (got.keys() == want.keys()
                and all(_strict_equal(got[k], want[k]) for k in want))
    return got == want


def validate_schema(schema, value, path="$"):
    if not isinstance(schema, dict):
        return False, f"{path}: bad schema"
    expected = schema.get("type")
    if expected is not None:
        if expected == "object":
            if not isinstance(value, dict):
                return False, f"{path}: expected object"
        elif expected == "array":
            if not isinstance(value, list):
                return False, f"{path}: expected array"
        elif expected == "string":
            if not isinstance(value, str):
                return False, f"{path}: expected string"
        elif expected == "boolean":
            if type(value) is not bool:
                return False, f"{path}: expected boolean"
        elif expected == "integer":
            if type(value) is not int:
                return False, f"{path}: expected integer"
        elif expected == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False, f"{path}: expected number"
        else:
            return False, f"{path}: unsupported schema type {expected}"
    if "enum" in schema and not any(_strict_equal(value, item) for item in schema["enum"]):
        return False, f"{path}: not in enum"
    if "minimum" in schema and isinstance(value, (int, float)) and not isinstance(value, bool) and value < schema["minimum"]:
        return False, f"{path}: below minimum"
    if "maximum" in schema and isinstance(value, (int, float)) and not isinstance(value, bool) and value > schema["maximum"]:
        return False, f"{path}: above maximum"
    if expected == "object":
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in value:
                return False, f"{path}: missing required {req}"
        if schema.get("additionalProperties") is False:
            extra = set(value) - set(props)
            if extra:
                return False, f"{path}: unexpected properties {sorted(extra)}"
        for key, sub in props.items():
            if key in value:
                ok, reason = validate_schema(sub, value[key], f"{path}.{key}")
                if not ok:
                    return False, reason
    if expected == "array":
        if "minItems" in schema and len(value) < schema["minItems"]:
            return False, f"{path}: too few items"
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            return False, f"{path}: too many items"
        if "items" in schema:
            for i, item in enumerate(value):
                ok, reason = validate_schema(schema["items"], item, f"{path}[{i}]")
                if not ok:
                    return False, reason
    if expected == "string" and "minLength" in schema and len(value) < schema["minLength"]:
        return False, f"{path}: too short"
    return True, "ok"


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _SafePy:
    BUILTINS = {
        "len": len, "sum": sum, "min": min, "max": max, "abs": abs,
        "sorted": sorted, "range": range, "enumerate": enumerate, "zip": zip,
        "reversed": reversed, "list": list, "tuple": tuple, "dict": dict,
        "set": set, "str": str, "int": int, "float": float, "bool": bool,
    }
    MAX_STEPS = 50_000
    MAX_DEPTH = 24
    MAX_INT_BITS = 4096
    MAX_SEQ_LEN = 4096
    MAX_STR_LEN = 16_384
    MAX_VALUE_DEPTH = 32

    def __init__(self, tree):
        self.funcs = {}
        self.globals = {}
        self.steps = 0
        self.depth = 0
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                self.funcs[node.name] = node
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue  # module docstring
            elif isinstance(node, ast.Assign):
                self.assign(node.targets[0], self.eval_expr(node.value, self.globals), self.globals)
            else:
                raise CodeRejected(f"top-level {type(node).__name__} not allowed")

    def _step(self):
        self.steps += 1
        if self.steps > self.MAX_STEPS:
            raise CodeRejected("step limit exceeded")

    def _check_value(self, value, depth=0):
        t = type(value)
        if t is bool or value is None:
            return value
        if t is int:
            if value.bit_length() > self.MAX_INT_BITS:
                raise CodeRejected("integer size limit exceeded")
            return value
        if t is float:
            if not math.isfinite(value):
                raise CodeRejected("non-finite float")
            return value
        if t is str:
            if len(value) > self.MAX_STR_LEN:
                raise CodeRejected("string size limit exceeded")
            return value
        if t is complex:
            raise CodeRejected("complex number not allowed")
        if isinstance(value, (list, tuple, set, dict)):
            if len(value) > self.MAX_SEQ_LEN:
                raise CodeRejected("container size limit exceeded")
            if depth >= self.MAX_VALUE_DEPTH:
                raise CodeRejected("value nesting too deep")
            if isinstance(value, dict):
                for k, v in value.items():
                    self._check_value(k, depth + 1)
                    self._check_value(v, depth + 1)
            else:
                for item in value:
                    self._check_value(item, depth + 1)
            return value
        return value  # bounded ranges/iterators are checked at construction/use

    @staticmethod
    def _int_arg(value):
        if type(value) is not int:
            raise CodeRejected("integer argument required")
        return value

    def _safe_range(self, *args, **kwargs):
        if kwargs or not (1 <= len(args) <= 3):
            raise CodeRejected("range args")
        vals = [self._int_arg(a) for a in args]
        if len(vals) == 3 and vals[2] == 0:
            raise CodeRejected("range step zero")
        try:
            r = range(*vals)
            if len(r) > self.MAX_SEQ_LEN:
                raise CodeRejected("range too long")
            return r
        except CodeRejected:
            raise
        except Exception as exc:
            raise CodeRejected(f"range: {exc}")

    def _call_builtin(self, name, args, kwargs):
        if name == "range":
            return self._safe_range(*args, **kwargs)
        try:
            result = self.BUILTINS[name](*args, **kwargs)
        except Exception as exc:
            raise CodeRejected(f"builtin {name}: {exc}")
        if name in ("enumerate", "zip", "reversed"):
            return result
        return self._check_value(result)

    def run(self, name, args):
        return self._call_name(name, list(args), {})

    def _call_name(self, name, args, kwargs):
        if name not in self.funcs:
            raise CodeRejected(f"unknown function {name}")
        fn = self.funcs[name]
        if self.depth > self.MAX_DEPTH:
            raise CodeRejected("recursion limit")
        self.depth += 1
        env = dict(self.globals)
        pos = fn.args.args
        defaults = fn.args.defaults
        if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs:
            raise CodeRejected("complex signatures not allowed")
        if len(args) > len(pos):
            raise CodeRejected("too many args")
        for i, arg in enumerate(pos):
            aname = arg.arg
            if aname.startswith("__"):
                raise CodeRejected("dunder name")
            if i < len(args):
                env[aname] = args[i]
            elif aname in kwargs:
                env[aname] = kwargs.pop(aname)
            else:
                di = i - (len(pos) - len(defaults))
                if di >= 0:
                    env[aname] = self.eval_expr(defaults[di], env)
                else:
                    raise CodeRejected(f"missing arg {aname}")
        if kwargs:
            raise CodeRejected("unexpected kwargs")
        try:
            self.exec_body(fn.body, env)
        except _Return as ret:
            return ret.value
        finally:
            self.depth -= 1
        return None

    def exec_body(self, body, env):
        for stmt in body:
            self._step()
            try:
                self.exec_stmt(stmt, env)
            except (_Break, _Continue):
                raise
            except _Return:
                raise
        return None

    def exec_stmt(self, node, env):
        if isinstance(node, ast.Return):
            raise _Return(self.eval_expr(node.value, env) if node.value is not None else None)
        if isinstance(node, ast.Assign):
            val = self.eval_expr(node.value, env)
            for target in node.targets:
                self.assign(target, val, env)
            return
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                self.assign(node.target, self.eval_expr(node.value, env), env)
            return
        if isinstance(node, ast.AugAssign):
            cur = self.eval_expr(node.target, env)
            rhs = self.eval_expr(node.value, env)
            self.assign(node.target, self.binop(node.op, cur, rhs), env)
            return
        if isinstance(node, ast.Expr):
            self.eval_expr(node.value, env)
            return
        if isinstance(node, ast.Pass):
            return
        if isinstance(node, ast.Break):
            raise _Break()
        if isinstance(node, ast.Continue):
            raise _Continue()
        if isinstance(node, ast.If):
            self.exec_body(node.body if self.eval_expr(node.test, env) else node.orelse, env)
            return
        if isinstance(node, ast.For):
            it = self.eval_expr(node.iter, env)
            if isinstance(it, (list, tuple, str, range)):
                for item in it:
                    self._step()
                    self.assign(node.target, item, env)
                    try:
                        self.exec_body(node.body, env)
                    except _Continue:
                        continue
                    except _Break:
                        break
                else:
                    self.exec_body(node.orelse, env)
                return
            raise CodeRejected("unsupported for iterator")
        if isinstance(node, ast.While):
            while self.eval_expr(node.test, env):
                self._step()
                try:
                    self.exec_body(node.body, env)
                except _Continue:
                    continue
                except _Break:
                    break
            else:
                self.exec_body(node.orelse, env)
            return
        raise CodeRejected(f"statement {type(node).__name__} not allowed")

    def assign(self, target, value, env):
        if isinstance(target, ast.Name):
            if target.id.startswith("__"):
                raise CodeRejected("dunder name")
            env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(value, (list, tuple)) or len(value) != len(target.elts):
                raise CodeRejected("unpack mismatch")
            for t, v in zip(target.elts, value):
                self.assign(t, v, env)
            return
        if isinstance(target, ast.Subscript):
            obj = self.eval_expr(target.value, env)
            key = self.eval_expr(target.slice, env)
            try:
                obj[key] = value
            except Exception as exc:
                raise CodeRejected(f"subscript assign: {exc}")
            self._check_value(obj)
            return
        raise CodeRejected(f"assign target {type(target).__name__} not allowed")

    def binop(self, op, a, b):
        if isinstance(op, ast.Pow):
            if (isinstance(a, bool) or isinstance(b, bool)
                    or not isinstance(a, (int, float)) or not isinstance(b, (int, float))):
                raise CodeRejected("pow requires numbers")
            if type(a) is int and type(b) is int:
                if b < 0:
                    if a in (-1, 0, 1):
                        return self._check_value(a ** b)
                    raise CodeRejected("negative exponent")
                if b > self.MAX_INT_BITS or abs(a).bit_length() * b > self.MAX_INT_BITS:
                    raise CodeRejected("power too large")
                return self._check_value(a ** b)
            try:
                res = a ** b
            except Exception as exc:
                raise CodeRejected(f"pow: {exc}")
            return self._check_value(res)
        if isinstance(op, ast.LShift):
            if type(a) is not int or type(b) is not int:
                raise CodeRejected("shift requires ints")
            if b < 0 or b > self.MAX_INT_BITS or a.bit_length() + b > self.MAX_INT_BITS:
                raise CodeRejected("left shift too large")
            return self._check_value(a << b)
        if isinstance(op, ast.RShift):
            if type(a) is not int or type(b) is not int or b < 0 or b > self.MAX_INT_BITS * 2:
                raise CodeRejected("right shift invalid")
            return self._check_value(a >> b)
        if isinstance(op, ast.Mult):
            if type(a) is int and type(b) is int and a and b:
                if a.bit_length() + b.bit_length() > self.MAX_INT_BITS + 1:
                    raise CodeRejected("multiplication too large")
            seq_limit = (self.MAX_STR_LEN
                         if isinstance(a, str) or isinstance(b, str) else self.MAX_SEQ_LEN)
            if isinstance(a, (str, list, tuple)) and type(b) is int:
                if b > 0 and len(a) * b > seq_limit:
                    raise CodeRejected("replication too large")
            if isinstance(b, (str, list, tuple)) and type(a) is int:
                if a > 0 and len(b) * a > seq_limit:
                    raise CodeRejected("replication too large")
        if isinstance(op, ast.Add) and (
                (isinstance(a, str) and isinstance(b, str))
                or (isinstance(a, (list, tuple)) and type(a) is type(b))):
            limit = self.MAX_STR_LEN if isinstance(a, str) else self.MAX_SEQ_LEN
            if len(a) + len(b) > limit:
                raise CodeRejected("concatenation too large")
        try:
            if isinstance(op, ast.Add): res = a + b
            elif isinstance(op, ast.Sub): res = a - b
            elif isinstance(op, ast.Mult): res = a * b
            elif isinstance(op, ast.Div): res = a / b
            elif isinstance(op, ast.FloorDiv): res = a // b
            elif isinstance(op, ast.Mod): res = a % b
            elif isinstance(op, ast.BitAnd): res = a & b
            elif isinstance(op, ast.BitOr): res = a | b
            elif isinstance(op, ast.BitXor): res = a ^ b
            else: raise CodeRejected(f"binop {type(op).__name__} not allowed")
        except CodeRejected:
            raise
        except Exception as exc:
            raise CodeRejected(f"binop error: {exc}")
        return self._check_value(res)

    def eval_expr(self, node, env):
        self._step()
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool, str, type(None))):
                return self._check_value(node.value)
            raise CodeRejected("constant type")
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in self.BUILTINS:
                return self.BUILTINS[node.id]
            if node.id in self.funcs:
                return ("__fn__", node.id)
            raise CodeRejected(f"unknown name {node.id}")
        if isinstance(node, ast.BinOp):
            return self.binop(node.op, self.eval_expr(node.left, env), self.eval_expr(node.right, env))
        if isinstance(node, ast.UnaryOp):
            v = self.eval_expr(node.operand, env)
            if isinstance(node.op, ast.USub): return self._check_value(-v)
            if isinstance(node.op, ast.UAdd): return self._check_value(+v)
            if isinstance(node.op, ast.Not): return not v
            raise CodeRejected("unary op")
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                val = True
                for item in node.values:
                    val = self.eval_expr(item, env)
                    if not val: return val
                return val
            val = False
            for item in node.values:
                val = self.eval_expr(item, env)
                if val: return val
            return val
        if isinstance(node, ast.Compare):
            left = self.eval_expr(node.left, env)
            for op, comp in zip(node.ops, node.comparators):
                right = self.eval_expr(comp, env)
                if isinstance(op, ast.Lt): ok = left < right
                elif isinstance(op, ast.LtE): ok = left <= right
                elif isinstance(op, ast.Gt): ok = left > right
                elif isinstance(op, ast.GtE): ok = left >= right
                elif isinstance(op, ast.Eq): ok = left == right
                elif isinstance(op, ast.NotEq): ok = left != right
                elif isinstance(op, ast.In): ok = left in right
                elif isinstance(op, ast.NotIn): ok = left not in right
                elif isinstance(op, ast.Is): ok = left is right
                elif isinstance(op, ast.IsNot): ok = left is not right
                else: raise CodeRejected("compare op")
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return self.eval_expr(node.body if self.eval_expr(node.test, env) else node.orelse, env)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            vals = [self.eval_expr(e, env) for e in node.elts]
            res = (list(vals) if isinstance(node, ast.List)
                   else tuple(vals) if isinstance(node, ast.Tuple) else set(vals))
            return self._check_value(res)
        if isinstance(node, ast.Dict):
            res = {self.eval_expr(k, env): self.eval_expr(v, env)
                   for k, v in zip(node.keys, node.values)}
            return self._check_value(res)
        if isinstance(node, ast.Subscript):
            obj = self.eval_expr(node.value, env)
            if isinstance(node.slice, ast.Slice):
                def part(p):
                    return self.eval_expr(p, env) if p is not None else None
                res = obj[slice(part(node.slice.lower), part(node.slice.upper), part(node.slice.step))]
            else:
                res = obj[self.eval_expr(node.slice, env)]
            return self._check_value(res)
        if isinstance(node, ast.ListComp):
            if len(node.generators) != 1:
                raise CodeRejected("only single-generator listcomp")
            gen = node.generators[0]
            if gen.is_async or not isinstance(gen.target, ast.Name) or gen.ifs and len(gen.ifs) > 2:
                raise CodeRejected("complex listcomp")
            it = self.eval_expr(gen.iter, env)
            if not isinstance(it, (list, tuple, range, str)):
                raise CodeRejected("listcomp iterator")
            out = []
            for item in it:
                self._step()
                local = dict(env)
                local[gen.target.id] = item
                if all(self.eval_expr(cond, local) for cond in gen.ifs):
                    if len(out) >= self.MAX_SEQ_LEN:
                        raise CodeRejected("listcomp result too large")
                    out.append(self.eval_expr(node.elt, local))
            return self._check_value(out)
        if isinstance(node, ast.JoinedStr):
            parts = []
            for v in node.values:
                if isinstance(v, ast.Constant):
                    parts.append(str(v.value))
                elif isinstance(v, ast.FormattedValue):
                    parts.append(str(self.eval_expr(v.value, env)))
                else:
                    raise CodeRejected("fstring part")
            return self._check_value("".join(parts))
        if isinstance(node, ast.Call):
            fn = node.func
            args = [self.eval_expr(a, env) for a in node.args]
            kwargs = {kw.arg: self.eval_expr(kw.value, env) for kw in node.keywords if kw.arg}
            if len(kwargs) != len(node.keywords):
                raise CodeRejected("**kwargs not allowed")
            if isinstance(fn, ast.Name):
                if fn.id.startswith("__"):
                    raise CodeRejected("dunder call")
                if fn.id in self.BUILTINS:
                    return self._call_builtin(fn.id, args, kwargs)
                return self._call_name(fn.id, args, kwargs)
            if isinstance(fn, ast.Attribute):
                obj = self.eval_expr(fn.value, env)
                meth = fn.attr
                if meth.startswith("__"):
                    raise CodeRejected("dunder method")
                if isinstance(obj, list) and meth in ("append", "extend", "pop", "insert", "copy"):
                    try:
                        res = getattr(obj, meth)(*args, **kwargs)
                    except Exception as exc:
                        raise CodeRejected(f"list.{meth}: {exc}")
                    self._check_value(obj)
                    return self._check_value(res)
                if isinstance(obj, dict) and meth in ("get", "items", "keys", "values", "copy"):
                    try:
                        res = getattr(obj, meth)(*args, **kwargs)
                    except Exception as exc:
                        raise CodeRejected(f"dict.{meth}: {exc}")
                    self._check_value(obj)
                    return self._check_value(res)
                if isinstance(obj, str) and meth in ("strip", "lstrip", "rstrip", "split", "lower", "upper", "replace", "startswith", "endswith"):
                    if meth == "replace" and len(args) >= 2 and isinstance(args[0], str) and isinstance(args[1], str):
                        old, new = args[0], args[1]
                        projected = len(obj) + obj.count(old) * (len(new) - len(old))
                        if projected > self.MAX_STR_LEN:
                            raise CodeRejected("str.replace result too long")
                    try:
                        res = getattr(obj, meth)(*args, **kwargs)
                    except Exception as exc:
                        raise CodeRejected(f"str.{meth}: {exc}")
                    return self._check_value(res)
                if isinstance(obj, set) and meth in ("add", "discard", "copy"):
                    try:
                        res = getattr(obj, meth)(*args, **kwargs)
                    except Exception as exc:
                        raise CodeRejected(f"set.{meth}: {exc}")
                    self._check_value(obj)
                    return self._check_value(res)
                raise CodeRejected(f"attribute call {type(obj).__name__}.{meth}")
            raise CodeRejected("call target")
        raise CodeRejected(f"expression {type(node).__name__} not allowed")


def safe_py_call(code, func_name, arg_tuples):
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise CodeRejected(f"syntax error: {exc.msg}")
    interp = _SafePy(tree)
    if func_name not in interp.funcs:
        raise CodeRejected(f"missing function {func_name}")
    out = []
    for args in arg_tuples:
        interp.steps = 0
        try:
            out.append(interp._check_value(interp.run(func_name, args)))
        except _Return as ret:
            out.append(interp._check_value(ret.value))
        except (_Break, _Continue) as exc:
            raise CodeRejected(f"stray control flow: {exc}")
        except CodeRejected:
            raise
        except Exception as exc:
            raise CodeRejected(f"eval error: {exc}")
    return out


# ---------------------------------------------------------------------------
# 12 deterministic varied workloads + real validators
# ---------------------------------------------------------------------------

WORKLOAD_IDS = (
    "unfamiliar_code", "new_implementation", "multi_hunk_edits",
    "repository_refactor", "math", "logical_deduction", "natural_prose",
    "long_reasoning", "structured_tool_invocation", "unfamiliar_debugging",
    "multi_turn_workflow", "repetitive_edits_isolated",
)
ISOLATED_WORKLOADS = frozenset({"repetitive_edits_isolated"})


def _json_visible(obj):
    return "```json\n" + json.dumps(obj, indent=2, sort_keys=True) + "\n```"


_JSON_FENCE_RE = re.compile(r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```\s*", re.S | re.I)
_CODE_FENCE_RE = re.compile(
    r"\s*```(?:python|py|rust|rs)[ \t]*\r?\n(.*?)\r?\n?```\s*", re.S | re.I)


def _code_fence_re(label):
    return re.compile(
        r"\s*```" + re.escape(label) + r"[ \t]*\r?\n(.*?)\r?\n?```\s*", re.S | re.I)


def extract_json(text):
    text = text or ""
    if "```" in text:
        match = _JSON_FENCE_RE.fullmatch(text)
        if not match:
            raise ValueError("JSON output must be one complete fenced block with no surrounding text")
        raw = match.group(1).strip()
    else:
        raw = text.strip()
    if not raw:
        raise ValueError("no JSON output")
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid JSON output: {exc}")
    if not isinstance(obj, dict):
        raise ValueError("JSON answer must be an object")
    return obj


def extract_code(text, label=None):
    text = text or ""
    if "```" not in text:
        raise ValueError("code output must be one complete fenced block with no surrounding text")
    regex = _code_fence_re(label) if label is not None else _CODE_FENCE_RE
    match = regex.fullmatch(text)
    if not match:
        raise ValueError("code output must be one complete fenced block with no surrounding text")
    return _norm_code(match.group(1))


def _norm_code(text):
    lines = (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines = [ln.rstrip() for ln in lines]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _canon(visible="", reasoning="", tool_calls=None):
    return {"reasoning": reasoning, "visible": visible,
            "tool_calls": tool_calls or [],
            "finish_reason": "tool_calls" if tool_calls else "stop"}


def _tool_call(cid, name, args):
    if not isinstance(args, str):
        args = json.dumps(args, sort_keys=True, separators=(",", ":"))
    return {"id": cid, "name": name, "arguments": args}


def _make_case(wid, stream, variant, turns, expected, isolated=False):
    digest_obj = {
        "id": wid, "stream": stream, "variant": variant,
        "turns": [{"messages": t["messages"], "tools": t.get("tools", []),
                   "max_tokens": t["max_tokens"], "thinking": t.get("thinking", False),
                   "validator": t["validator"], "canonical": t["canonical"]}
                  for t in turns],
        "expected": expected,
    }
    digest = hashlib.sha256(json.dumps(digest_obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"id": wid, "stream": stream, "variant": variant, "isolated": isolated,
            "turns": turns, "expected": expected, "fixture_digest": digest, "long": None,
            "prompt_tokens": None}


def _turn(messages, validator, expected, canonical, max_tokens=320, tools=None, thinking=False, seed=0):
    return {"messages": messages, "tools": tools or [], "validator": validator,
            "expected": expected, "canonical": canonical, "max_tokens": max_tokens,
            "temperature": 0.0, "thinking": thinking, "seed": seed}


def _build_unfamiliar_code(stream, variant):
    rng = random.Random(101 + stream * 37 + variant * 11)
    a, b = rng.randint(2, 15), rng.randint(2, 9)
    def ref(seed, rounds):
        x = (seed ^ a) & 255
        for r in range(rounds):
            x = ((x * b + r * 7) ^ (x >> 1)) & 255
        return x
    inputs = [(rng.randrange(16, 240), rng.randint(2, 5)) for _ in range(3)]
    outputs = [ref(*i) for i in inputs]
    expected = {"outputs": outputs, "checksum": sum(outputs)}
    code = (f"def mix(seed, rounds):\n"
            f"    x = (seed ^ {a}) & 255\n"
            f"    for r in range(rounds):\n"
            f"        x = ((x * {b} + r * 7) ^ (x >> 1)) & 255\n"
            f"    return x\n")
    prompt = (
        "You are handed an unfamiliar helper. Trace it exactly (Python semantics, &\n"
        "binds looser than >>). Return only a ```json block with keys `outputs`\n"
        "(list of ints in input order) and `checksum` (their integer sum).\n\n"
        f"```python\n{code}```\n\nCalls: {json.dumps(inputs)}\n"
    )
    visible = _json_visible({"outputs": outputs, "checksum": sum(outputs)})
    turn = _turn([{"role": "user", "content": prompt}], "unfamiliar_code", expected,
                 _canon(visible, "Apply mask 255 after each iteration; evaluate right shift before xor.", ),
                 max_tokens=256, seed=100 + stream)
    return _make_case("unfamiliar_code", stream, variant, [turn], expected)


def _build_new_implementation(stream, variant):
    rng = random.Random(202 + stream * 41 + variant * 7)
    def ref(xs, low, high):
        out, cur = [], low
        for x in xs:
            if x > cur:
                cur = x
            if cur > high:
                cur = high
            out.append(cur)
        return out
    sample_inputs = []
    for _ in range(4):
        n = rng.randint(3, 7)
        xs = [rng.randint(-9, 19) for _ in range(n)]
        low = rng.randint(-6, 3)
        high = low + rng.randint(3, 12)
        sample_inputs.append([xs, low, high])
    hidden_inputs = []
    for _ in range(3):
        xs = [rng.randint(-15, 25) for _ in range(rng.randint(2, 8))]
        low = rng.randint(-8, 2)
        high = low + rng.randint(4, 14)
        hidden_inputs.append([xs, low, high])
    sample_outputs = [ref(*i) for i in sample_inputs]
    hidden_outputs = [ref(*i) for i in hidden_inputs]
    expected = {"func": "clamped_running_max", "sample_inputs": sample_inputs,
                "sample_outputs": sample_outputs, "hidden_inputs": hidden_inputs,
                "hidden_outputs": hidden_outputs}
    code = ("def clamped_running_max(xs, low, high):\n"
            "    out = []\n"
            "    cur = low\n"
            "    for x in xs:\n"
            "        if x > cur:\n"
            "            cur = x\n"
            "        if cur > high:\n"
            "            cur = high\n"
            "        out.append(cur)\n"
            "    return out\n")
    prompt = (
        "Implement a standalone pure Python 3 function\n"
        "`clamped_running_max(xs, low, high)` with no imports. It returns a list whose\n"
        "i-th value is the running maximum of xs[0..i], seeded with `low`, clamped above\n"
        "at `high` (values below low never lower the running max). Return JSON with keys\n"
        "`code` (source string containing the function) and `results` (the function's\n"
        "outputs for the sample calls below).\n\n"
        f"Sample calls (xs, low, high): {json.dumps(sample_inputs)}\n"
    )
    visible = _json_visible({"code": code, "results": sample_outputs})
    turn = _turn([{"role": "user", "content": prompt}], "new_implementation", expected,
                 _canon(visible, "Track cur starting at low; update with x then clamp high."),
                 max_tokens=420, seed=200 + stream)
    return _make_case("new_implementation", stream, variant, [turn], expected)


def _build_multi_hunk_edits(stream, variant):
    rng = random.Random(303 + stream * 43 + variant * 5)
    tag = f"m{stream:02x}"
    limit = rng.randint(40, 90)
    limit2 = limit + rng.randint(3, 17)
    a = rng.randint(2, 9); a2 = a + rng.randint(1, 6)
    c = rng.randint(2, 9); c2 = c + rng.randint(1, 5)
    e = rng.randint(11, 30); f = rng.randint(2, 6); f2 = f + rng.randint(1, 3)
    d = rng.randint(3, 8)
    source = (
        f"# module {tag}\n"
        f"LIMIT = {limit}\n"
        f"def alpha_{tag}(x):\n"
        f"    return (x + {a}) % LIMIT\n"
        f"def beta_{tag}(x):\n"
        f"    y = x * {rng.randint(3, 7)}\n"
        f"    return y - {c}\n"
        f"def gamma_{tag}(x):\n"
        f"    total = x + {d}\n"
        f"    if total > LIMIT:\n"
        f"        total -= LIMIT\n"
        f"    return total\n"
        f"def delta_{tag}(x):\n"
        f"    return ({e} - x) * {f}\n"
    )
    hunks = [
        {"old": f"LIMIT = {limit}", "new": f"LIMIT = {limit2}"},
        {"old": f"    return (x + {a}) % LIMIT", "new": f"    return (x + {a2}) % LIMIT"},
        {"old": f"    return y - {c}", "new": f"    return y + {c2}"},
        {"old": f"    return ({e} - x) * {f}", "new": f"    return ({e} - x) * {f2}"},
    ]
    expected_code = source
    for h in hunks:
        assert source.count(h["old"]) == 1, h
        expected_code = expected_code.replace(h["old"], h["new"], 1)
    expected = {"code": expected_code, "hunks": hunks}
    prompt = (
        "Apply every hunk to the file. Change only the specified lines; keep all other\n"
        "lines verbatim. Return the complete updated file in one ```python fence.\n\n"
        f"```python\n{source}```\n\nHunks (old -> new):\n"
        + "\n".join(f"{i+1}. `{h['old']}` -> `{h['new']}`" for i, h in enumerate(hunks))
        + "\n"
    )
    turn = _turn([{"role": "user", "content": prompt}], "multi_hunk_edits", expected,
                 _canon("```python\n" + expected_code + "```", "Apply four line hunks and preserve the rest."),
                 max_tokens=420, seed=300 + stream)
    return _make_case("multi_hunk_edits", stream, variant, [turn], expected)


def _build_repository_refactor(stream, variant):
    rng = random.Random(404 + stream * 47 + variant * 3)
    tag = f"repo{stream:02x}"
    old_name = f"compute_{tag}_fee"
    new_name = f"quote_{tag}_total"
    const = f"DEFAULT_{tag.upper()}"
    default_val = rng.randint(80, 260)
    amount1, bps1 = rng.randint(500, 5000), rng.randint(50, 900)
    files = {
        f"src/{tag}/pricing.py": (
            f"{const} = {default_val}\n"
            f"def {old_name}(amount, basis_points):\n"
            f"    return amount + amount * basis_points // 10000\n"
        ),
        f"src/{tag}/orders.py": (
            f"from {tag}.pricing import {old_name}, {const}\n"
            f"def order_total(amount, basis_points):\n"
            f"    base = {old_name}(amount, basis_points=basis_points)\n"
            f"    return {old_name}(base, basis_points={const})\n"
        ),
        f"tests/test_{tag}.py": (
            f"from {tag}.pricing import {old_name}, {const}\n"
            f"def test_{tag}():\n"
            f"    assert {old_name}({amount1}, basis_points={bps1}) == "
            f"{amount1 + amount1 * bps1 // 10000}\n"
            f"    assert {old_name}({amount1}, basis_points={const}) == "
            f"{amount1 + amount1 * default_val // 10000}\n"
        ),
    }
    expected_files = {p: s.replace(old_name, new_name).replace("basis_points", "bps")
                      for p, s in files.items()}
    expected = {"old_name": old_name, "new_name": new_name,
                "old_param": "basis_points", "new_param": "bps",
                "files": expected_files, "paths": list(expected_files)}
    prompt = (
        f"Refactor the virtual repository: rename `{old_name}` to `{new_name}` and\n"
        f"rename keyword parameter `basis_points` to `bps` at every definition, call\n"
        "site and test. Return JSON `{\"files\": {path: full_content}}` for exactly the\n"
        "three files below.\n\n"
        + "\n".join(f"### {p}\n```python\n{s}```" for p, s in files.items())
    )
    visible = _json_visible({"files": expected_files})
    turn = _turn([{"role": "user", "content": prompt}], "repository_refactor", expected,
                 _canon(visible, "Rename symbol and keyword parameter in all three files."),
                 max_tokens=520, seed=400 + stream)
    return _make_case("repository_refactor", stream, variant, [turn], expected)


def _build_math(stream, variant):
    rng = random.Random(505 + stream * 53 + variant * 5)
    n = rng.randint(17, 45)
    a = rng.randint(2, 9)
    b = rng.randint(1, 11)
    m = rng.randint(7, 23)
    total = sum(((a * k + b) % m) * ((k - 1) % 5) for k in range(1, n + 1))
    f1 = Fraction(rng.randint(2, 9), rng.randint(3, 13))
    f2 = Fraction(rng.randint(2, 9), rng.randint(3, 13))
    frac = (f1 - f2) * Fraction(a + 1, m) + Fraction(b, n)
    frac_s = f"{frac.numerator}/{frac.denominator}"
    expected = {"sum": total, "fraction": frac_s}
    prompt = (
        "Compute exactly, showing no code needed in the final answer:\n"
        f"  S = sum over k=1..{n} of (((({a}*k + {b}) mod {m}) * ((k-1) mod 5)))\n"
        f"  P = ({f1.numerator}/{f1.denominator} - {f2.numerator}/{f2.denominator}) * "
        f"({a+1}/{m}) + {b}/{n}\n"
        "Return JSON `{\"sum\": S, \"fraction\": \"p/q\"}` with P reduced, positive\n"
        "denominator, and canonical `p/q` (even if q is 1).\n"
    )
    visible = _json_visible({"sum": total, "fraction": frac_s})
    turn = _turn([{"role": "user", "content": prompt}], "math", expected,
                 _canon(visible, "Evaluate the finite sum term-wise; combine fractions with gcd reduction."),
                 max_tokens=360, seed=500 + stream)
    return _make_case("math", stream, variant, [turn], expected)


def _build_logical_deduction(stream, variant):
    rng = random.Random(606 + stream * 59 + variant * 7)
    names = ["Alden", "Bryn", "Cora", "Dax", "Elin"]
    order = names[:]
    rng.shuffle(order)
    pos = {n: i for i, n in enumerate(order)}
    all_perms = []

    def permute(prefix, rest):
        if not rest:
            all_perms.append(tuple(prefix)); return
        for i, x in enumerate(rest):
            permute(prefix + [x], rest[:i] + rest[i + 1:])
    permute([], names)

    def holds(clue, perm):
        idx = {n: i for i, n in enumerate(perm)}
        kind, args = clue
        if kind == "immediate":
            return idx[args[1]] == idx[args[0]] + 1
        if kind == "left":
            return idx[args[0]] < idx[args[1]]
        if kind == "pos":
            return idx[args[0]] == args[1]
        if kind == "not_first":
            return idx[args[0]] != 0
        if kind == "between":
            lo, mid, hi = idx[args[0]], idx[args[1]], idx[args[2]]
            return min(lo, hi) < mid < max(lo, hi)
        if kind == "end":
            return idx[args[0]] in (0, 4)
        raise ValueError(kind)

    def text(clue):
        k, args = clue
        if k == "immediate": return f"{args[0]} is immediately to the left of {args[1]}."
        if k == "left": return f"{args[0]} is somewhere to the left of {args[1]}."
        if k == "pos": return f"{args[0]} is in position {args[1] + 1} (positions counted from the left)."
        if k == "not_first": return f"{args[0]} is not first."
        if k == "between": return f"{args[1]} is strictly between {args[0]} and {args[2]}."
        if k == "end": return f"{args[0]} is at one of the two ends."
        raise ValueError(k)

    pool = []
    for i in range(4):
        pool.append(("immediate", (order[i], order[i + 1])))
    for _ in range(5):
        i, j = sorted(rng.sample(range(5), 2))
        pool.append(("left", (order[i], order[j])))
    for _ in range(3):
        i, j, k = sorted(rng.sample(range(5), 3))
        pool.append(("between", (order[i], order[j], order[k])))
    pool.append(("not_first", (order[1],)))
    pool.append(("end", (order[3],)))
    clues = []
    survivors = all_perms
    for clue in pool:
        trial = clues + [clue]
        new_surv = [p for p in all_perms if all(holds(c, p) for c in trial)]
        if len(new_surv) < len(survivors):
            clues, survivors = trial, new_surv
        if len(survivors) == 1 and len(clues) >= 3:
            break
    for i in range(5):
        if len(survivors) == 1 and len(clues) >= 3:
            break
        clue = ("pos", (order[i], pos[order[i]]))
        if clue not in clues:
            clues.append(clue)
            survivors = [p for p in survivors if holds(clue, p)]
    rng.shuffle(clues)
    clue_texts = [text(c) for c in clues]
    expected = {"order": order, "clues": clue_texts}
    prompt = (
        "Deduce the left-to-right order of five shelves from these exact clues:\n"
        + "\n".join(f"- {t}" for t in clue_texts)
        + "\nReturn JSON `{\"order\": [five names left to right]}` using only "
        + ", ".join(names) + ".\n"
    )
    visible = _json_visible({"order": order})
    turn = _turn([{"role": "user", "content": prompt}], "logical_deduction", expected,
                 _canon(visible, "Cross out permutations that violate each clue."),
                 max_tokens=360, thinking=True, seed=600 + stream)
    return _make_case("logical_deduction", stream, variant, [turn], expected)


def _build_natural_prose(stream, variant):
    rng = random.Random(707 + stream * 61 + variant * 3)
    topics = ["harbor ferry", "kiln batch", "archive restore", "orchard frost"]
    topic = topics[(stream + variant) % len(topics)]
    v0 = rng.randint(12, 96)
    v1 = rng.randint(20, 480)
    v2 = rng.randint(2, 9)
    facts = [f"{v0}%", str(v1), f"{v2}x"]
    evidence = [
        f"{topic} observation: the tightest pause is {v0}% of the budget.",
        f"Across the test window there are {v1} completed units.",
        f"Queue depth fell by about {v2}x after the first change.",
    ]
    expected = {"required_facts": facts, "min_words": 90, "max_words": 170,
                "topic": topic, "summary_label": "SUMMARY:"}
    body = (
        f"For a new teammate, think of {topic} as a shared pipeline with one scarce slot. "
        f"The measured pause reaches {facts[0]} of the budget before work resumes, so even a short stall is visible. "
        f"In the same window the team finishes {facts[1]} units while keeping ordering intact. "
        f"After the change, queue depth drops by {facts[2]}, which keeps latency predictable and makes the next fix easy to judge. "
        f"Keep the evidence separate from guesses: record the pause, the completed units, and the depth change together, "
        f"then verify the fix with the same measurement before changing the budget again.\n"
        f"SUMMARY: {topic} improves when the {facts[0]} pause and {facts[2]} depth drop are tracked with {facts[1]} completed units."
    )
    prompt = (
        "Write a clear prose explanation for a new teammate, 90-170 words, using only\n"
        "these notes. Mention every numeric fact. End with one line beginning\n"
        "`SUMMARY:`. No JSON, no code fences.\n\n"
        + "\n".join(f"- {e}" for e in evidence)
    )
    turn = _turn([{"role": "user", "content": prompt}], "natural_prose", expected,
                 _canon(body, "Explain the three measurements plainly and end with a summary line."),
                 max_tokens=420, seed=700 + stream)
    return _make_case("natural_prose", stream, variant, [turn], expected)


def _schedule_oracle(jobs, preds):
    names = [j["name"] for j in jobs]
    dur = {j["name"]: j["duration"] for j in jobs}
    wt = {j["name"]: j["weight"] for j in jobs}
    best = None
    import itertools
    for perm in itertools.permutations(names):
        seen = set()
        ok = True
        for n in perm:
            if any(p not in seen for p in preds.get(n, [])):
                ok = False
                break
            seen.add(n)
        if not ok:
            continue
        t = 0
        cost = 0
        for n in perm:
            t += dur[n]
            cost += wt[n] * t
        if best is None or cost < best[0]:
            best = (cost, list(perm))
    return best


def _build_long_reasoning(stream, variant):
    rng = random.Random(808 + stream * 67 + variant * 5)
    base_names = ["inspect", "label", "pack", "test", "invoice", "ship", "audit"]
    names = [f"{n}_{stream:02x}" for n in base_names]
    jobs = []
    for n in names:
        jobs.append({"name": n, "duration": rng.randint(2, 9), "weight": rng.randint(1, 5), "preds": []})
    preds = {}
    edges = []
    # DAG edges always low index -> higher index.
    for _ in range(6):
        i = rng.randrange(0, 5)
        j = rng.randrange(i + 1, 7)
        if (i, j) not in edges:
            edges.append((i, j))
    for i, j in sorted(edges):
        jobs[j]["preds"].append(names[i])
        preds.setdefault(names[j], []).append(names[i])
    cost, order = _schedule_oracle(jobs, preds)
    expected = {"jobs": jobs, "cost": cost, "order": order, "preds": preds}
    listing = "\n".join(
        f"- {j['name']}: duration={j['duration']}, weight={j['weight']}, "
        f"prerequisites={j['preds'] or 'none'}" for j in jobs)
    prompt = (
        "A single machine runs seven non-preemptive jobs. Completion time is measured\n"
        "from t=0; never start a job before all prerequisites finish. Minimize total\n"
        "weighted completion time = sum(weight * completion_time). Find the exact\n"
        "minimum, schedule order, and verify the cost. Return JSON `{\"cost\": int,\n"
        "\"order\": [names], \"scan\": ...}` -- include fields cost and order.\n\n"
        + listing + "\n"
    )
    order_obj = {"cost": cost, "order": order}
    reason = ("The jobs are few enough to search all precedence-respecting orders; "
              "evaluate each order's cumulative duration and weight it by elapsed time, keeping the minimum.")
    turn = _turn([{"role": "user", "content": prompt}], "long_reasoning", expected,
                 _canon(_json_visible(order_obj), reason),
                 max_tokens=1024, thinking=True, seed=800 + stream)
    return _make_case("long_reasoning", stream, variant, [turn], expected)


def _build_structured_tool(stream, variant):
    rng = random.Random(909 + stream * 71 + variant * 3)
    tool_name = "schedule_batch_job"
    schema = {
        "type": "object",
        "properties": {
            "queue": {"type": "string", "enum": ["nightly", "priority", "archive"]},
            "target": {"type": "string", "minLength": 3},
            "retries": {"type": "integer", "minimum": 0, "maximum": 5},
            "dry_run": {"type": "boolean"},
            "labels": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
        },
        "required": ["queue", "target", "retries", "dry_run", "labels"],
        "additionalProperties": False,
    }
    args = {
        "queue": rng.choice(["nightly", "priority", "archive"]),
        "target": f"shard-{stream:02d}-{variant}",
        "retries": rng.randint(0, 5),
        "dry_run": bool(stream % 2),
        "labels": [f"env-{(stream + variant) % 3}", rng.choice(["gold", "silver", "bronze"])],
    }
    tools = [{"type": "function", "function": {
        "name": tool_name, "description": "Schedule one synthetic batch job.",
        "parameters": schema}}]
    expected = {"name": tool_name, "args": args, "schema": schema}
    prompt = (
        f"Call `{tool_name}` exactly once with these values: queue={args['queue']}, "
        f"target={args['target']}, retries={args['retries']}, dry_run={str(args['dry_run']).lower()}, "
        f"labels={json.dumps(args['labels'])}. Do not answer in prose; emit only the tool call.\n"
    )
    canonical_call = _tool_call("call_sched", tool_name, args)
    turn = _turn([{"role": "user", "content": prompt}], "structured_tool", expected,
                 _canon("", "All five arguments are explicit; emit one structured call.", [canonical_call]),
                 max_tokens=256, tools=tools, thinking=False, seed=900 + stream)
    return _make_case("structured_tool_invocation", stream, variant, [turn], expected)


def _build_unfamiliar_debugging(stream, variant):
    rng = random.Random(1010 + stream * 73 + variant * 3)
    tag = f"d{stream:02x}"
    func = f"normalize_{tag}"
    lines = [
        f"def {func}(xs, lo, hi):",
        "    out = []",
        "    for x in xs:",
        "        if x > hi:",
        "            x = hi",
        "        if x < lo:",
        "            x = lo",
        "        out.append(x)",
        "    return out",
    ]
    kind = (stream + variant) % 2
    if kind == 0:
        bug_idx = lines.index("        if x < lo:")
        lines[bug_idx] = "        if x > lo:"
        cause = "lower_bound_comparison"
        fixed_line = "        if x < lo:"
    else:
        bug_idx = lines.index("        if x > hi:")
        lines[bug_idx] = "        if x < hi:"
        cause = "upper_bound_comparison"
        fixed_line = "        if x > hi:"
    bug_line_no = bug_idx + 1
    source = "\n".join(lines) + "\n"
    buggy = safe_py_call(source, func, [([-5, 3, 12], 0, 10)])[0]
    good_source = "\n".join(fixed_line if i == bug_idx else ln for i, ln in enumerate(lines)) + "\n"
    hidden_inputs = [
        ([rng.randint(-20, -1), rng.randint(2, 8), rng.randint(11, 25), rng.randint(-5, 15)],
         rng.randint(-4, 1), rng.randint(5, 12)),
        ([rng.randint(-10, 20) for _ in range(4)], -3, 9),
    ]
    hidden_outputs = safe_py_call(good_source, func, hidden_inputs)
    expected = {"source": source, "bug_line": bug_line_no, "cause": cause,
                "fixed_line": fixed_line, "func": func, "hidden_inputs": hidden_inputs,
                "hidden_outputs": hidden_outputs, "sample_expected": [0, 3, 10],
                "sample_actual": buggy}
    numbered = "\n".join(f"{i+1:2d}: {ln}" for i, ln in enumerate(source.splitlines()))
    prompt = (
        f"This function has one wrong line. Failing trace: {func}([-5, 3, 12], 0, 10) "
        f"returned {buggy}, expected {expected['sample_expected']}.\n"
        "Return JSON `{\"bug_line\": 1-based int, \"cause\": one of "
        "`lower_bound_comparison` or `upper_bound_comparison`, \"fixed_line\": replacement source line}`.\n\n"
        f"```python\n{numbered}\n```\n"
    )
    visible = _json_visible({"bug_line": bug_line_no, "cause": cause, "fixed_line": fixed_line})
    turn = _turn([{"role": "user", "content": prompt}], "unfamiliar_debugging", expected,
                 _canon(visible, "Trace the clamp clauses: one comparison points the wrong way."),
                 max_tokens=360, thinking=True, seed=1000 + stream)
    return _make_case("unfamiliar_debugging", stream, variant, [turn], expected)


def _workflow_tools():
    def fn(name, props, req):
        return {"type": "function", "function": {
            "name": name, "description": f"Synthetic {name} tool (never executed).",
            "parameters": {"type": "object", "properties": props, "required": req,
                           "additionalProperties": False}}}
    return [
        fn("read_file", {"path": {"type": "string", "minLength": 1}}, ["path"]),
        fn("edit_file", {"path": {"type": "string", "minLength": 1},
                         "old": {"type": "string", "minLength": 1},
                         "new": {"type": "string", "minLength": 1}}, ["path", "old", "new"]),
        fn("terminal", {"command": {"type": "string", "minLength": 1}}, ["command"]),
    ]


def _build_multi_turn_workflow(stream, variant):
    rng = random.Random(1111 + stream * 79 + variant * 7)
    tag = f"w{stream:02x}"
    path = f"svc/{tag}.py"
    func = f"total_{tag}"
    old_line = "    return cents - cents * pct // 100"
    new_line = "    return cents + cents * pct // 100"
    file_content = f"def {func}(cents, pct):\n{old_line}\n"
    test_cmd = f"python3 -m unittest tests.test_{tag}"
    passed = rng.randint(8, 40)
    tools = _workflow_tools()
    t0_expected = {"name": "read_file", "args": {"path": path}, "schema": tools[0]["function"]["parameters"]}
    t1_expected = {"name": "edit_file", "args": {"path": path, "old": old_line, "new": new_line},
                   "schema": tools[1]["function"]["parameters"]}
    t2_expected = {"name": "terminal", "args": {"command": test_cmd},
                   "schema": tools[2]["function"]["parameters"]}
    final_obj = {"status": "fixed", "tests_passed": passed, "path": path}
    t3_expected = {"status": "fixed", "tests_passed": passed, "path": path}
    # Each turn: messages list holds the user prompt appended after prior tool result.
    turns = [
        _turn([{"role": "user", "content": f"The unit test is failing. Read {path} before changing anything."}],
              "workflow_read", t0_expected,
              _canon("", "Read the file first.", [_tool_call("call_read", "read_file", {"path": path})]),
              max_tokens=192, tools=tools, seed=1100),
        _turn([{"role": "user", "content": f"The test expects addition. Apply the minimal one-line fix to {path}.",
                "_tool_result": json.dumps({"content": file_content}, sort_keys=True)}],
              "workflow_edit", t1_expected,
              _canon("", "Use old/new as exact lines.",
                     [_tool_call("call_edit", "edit_file", {"path": path, "old": old_line, "new": new_line})]),
              max_tokens=256, tools=tools, seed=1101),
        _turn([{"role": "user", "content": f"Run {test_cmd} with the terminal tool.",
                "_tool_result": json.dumps({"ok": True, "path": path, "revision": 2}, sort_keys=True)}],
              "workflow_terminal", t2_expected,
              _canon("", "Run the exact suite command.", [_tool_call("call_term", "terminal", {"command": test_cmd})]),
              max_tokens=192, tools=tools, seed=1102),
        _turn([{"role": "user", "content": "Report the finished status as JSON fields status, tests_passed and path.",
                "_tool_result": json.dumps({"exit_code": 0, "passed": passed, "failed": 0}, sort_keys=True)}],
              "workflow_final", t3_expected,
              _canon(_json_visible(final_obj), "Tests passed; report exact fields."),
              max_tokens=192, tools=tools, seed=1103),
    ]
    expected = {"path": path, "func": func, "file_content": file_content, "old_line": old_line,
                "new_line": new_line, "test_cmd": test_cmd, "final": final_obj,
                "turns": [t0_expected, t1_expected, t2_expected, t3_expected]}
    return _make_case("multi_turn_workflow", stream, variant, turns, expected)


def _build_repetitive(stream, variant):
    rng = random.Random(1212 + stream * 83 + variant * 5)
    tag = f"s{stream:02x}"
    old, new = rng.choice([("1.00025", "1.00050"), ("0.99875", "0.99750"),
                           ("1.00250", "1.00500"), ("0.98400", "0.96800")])
    n_funcs = 16
    lines = [f"pub fn lane_step_{tag}_{i:02d}(x: f32, y: f32) -> f32 {{ "
             f"x.mul_add({old}, y * 0.00390625 + {i}.0) }}" for i in range(n_funcs)]
    source = "\n".join(lines) + "\n"
    expected_code = source.replace(old, new)
    expected = {"old": old, "new": new, "code": expected_code, "count": n_funcs, "tag": tag}
    prompt = (
        f"Repeat all {n_funcs} functions `lane_step_{tag}_00` through `lane_step_{tag}_{n_funcs-1:02d}` "
        f"verbatim, changing ONLY `{old}` to `{new}` in each function. Output code only in one ```rust fence.\n\n"
        f"```rust\n{source}```\n"
    )
    turn = _turn([{"role": "user", "content": prompt}], "repetitive_edits", expected,
                 _canon("```rust\n" + expected_code + "```", "Repeat each line with only the constant replaced."),
                 max_tokens=900, seed=1200 + stream)
    case = _make_case("repetitive_edits_isolated", stream, variant, [turn], expected, isolated=True)
    return case


_BUILDERS = {
    "unfamiliar_code": _build_unfamiliar_code,
    "new_implementation": _build_new_implementation,
    "multi_hunk_edits": _build_multi_hunk_edits,
    "repository_refactor": _build_repository_refactor,
    "math": _build_math,
    "logical_deduction": _build_logical_deduction,
    "natural_prose": _build_natural_prose,
    "long_reasoning": _build_long_reasoning,
    "structured_tool_invocation": _build_structured_tool,
    "unfamiliar_debugging": _build_unfamiliar_debugging,
    "multi_turn_workflow": _build_multi_turn_workflow,
    "repetitive_edits_isolated": _build_repetitive,
}


def build_case(wid, stream=0, variant=0, long_target=0):
    if wid not in _BUILDERS:
        raise ValueError(f"unknown workload {wid}")
    case = _BUILDERS[wid](stream, variant)
    tok = SyntheticTokenizer()
    t0 = case["turns"][0]
    case["prompt_tokens"] = count_native_positions(
        tok, t0["messages"], t0.get("tools"), t0.get("thinking", False))["total"]
    case["long_target"] = long_target
    if long_target:
        task = t0["messages"][0]["content"]
        h = build_long_history(stream, target=long_target, task=task, tools=t0.get("tools"),
                               thinking=t0.get("thinking", False), tok=tok)
        t0["messages"] = h["messages"]
        case["long"] = h["receipt"]
        case["prompt_tokens"] = h["receipt"]["positions"]
        # Recompute fixture digest with attached long receipt identity.
        case["fixture_digest"] = hashlib.sha256(
            (case["fixture_digest"] + h["receipt"]["sha256"]).encode()).hexdigest()
    return case


# ---------------------------------------------------------------------------
# Turn validators (pure: parsed stream + fixture expected -> verdict)
# ---------------------------------------------------------------------------

TOOL_VALIDATORS = frozenset({"structured_tool", "workflow_read", "workflow_edit", "workflow_terminal"})


def _one_exact_tool(parsed, expected):
    if parsed.visible_text.strip():
        return False, "unexpected visible text on tool turn", []
    if len(parsed.tool_calls) != 1:
        return False, f"expected 1 tool call, got {len(parsed.tool_calls)}", []
    call = parsed.tool_calls[0]
    if not _valid_tool_call_id(call.get("id")):
        return False, "missing or invalid tool call id", []
    if call.get("type") != "function":
        return False, "invalid tool call type", []
    if call.get("args_error"):
        return False, call["args_error"], []
    if call.get("name") != expected["name"]:
        return False, f"wrong tool name {call.get('name')}", []
    ok, reason = validate_schema(expected["schema"], call["parsed_args"])
    if not ok:
        return False, reason, []
    if not _strict_equal(call["parsed_args"], expected["args"]):
        return False, "tool args mismatch", []
    return True, "ok", [0]


def validate_turn(parsed, turn):
    name = turn["validator"]
    exp = turn["expected"]
    vis = parsed.visible_text
    if name not in TOOL_VALIDATORS and parsed.tool_calls:
        return False, "unexpected tool calls", []
    try:
        if name == "unfamiliar_code":
            obj = extract_json(vis)
            outs = obj.get("outputs")
            if (not isinstance(outs, list) or len(outs) != len(exp["outputs"])
                    or any(type(a) is not int or a != b for a, b in zip(outs, exp["outputs"]))):
                return False, "outputs mismatch", []
            if type(obj.get("checksum")) is not int or obj["checksum"] != exp["checksum"]:
                return False, "checksum mismatch", []
            return True, "ok", []
        if name == "new_implementation":
            obj = extract_json(vis)
            code = obj.get("code")
            if not isinstance(code, str) or not code.strip():
                return False, "missing code", []
            if not _strict_equal(obj.get("results"), exp["sample_outputs"]):
                return False, "sample results mismatch", []
            got_sample = safe_py_call(code, exp["func"], exp["sample_inputs"])
            if not _strict_equal(got_sample, exp["sample_outputs"]):
                return False, "code fails sample inputs", []
            got_hidden = safe_py_call(code, exp["func"], exp["hidden_inputs"])
            if not _strict_equal(got_hidden, exp["hidden_outputs"]):
                return False, "code fails hidden inputs", []
            return True, "ok", []
        if name in ("multi_hunk_edits", "repetitive_edits"):
            got = extract_code(vis, "python" if name == "multi_hunk_edits" else "rust")
            if got != _norm_code(exp["code"]):
                return False, "code differs from expected edited file", []
            if name == "repetitive_edits":
                if got.count("fn ") != exp["count"] or got.count(exp["new"]) != exp["count"] or exp["old"] in got:
                    return False, "repetitive edit count/constant check failed", []
            return True, "ok", []
        if name == "repository_refactor":
            obj = extract_json(vis)
            files = obj.get("files")
            if not isinstance(files, dict) or set(files) != set(exp["files"]):
                return False, "wrong file set", []
            for path, want in exp["files"].items():
                got = files[path]
                if not isinstance(got, str):
                    return False, f"{path}: not text", []
                try:
                    got_ast = ast.dump(ast.parse(got))
                    want_ast = ast.dump(ast.parse(want))
                except SyntaxError:
                    return False, f"{path}: syntax error", []
                if got_ast != want_ast:
                    return False, f"{path}: AST differs", []
            return True, "ok", []
        if name == "math":
            obj = extract_json(vis)
            if type(obj.get("sum")) is not int or obj["sum"] != exp["sum"]:
                return False, "sum mismatch", []
            frac = obj.get("fraction")
            if not isinstance(frac, str) or not re.fullmatch(r"-?\d+/\d+", frac):
                return False, "fraction not p/q", []
            num_s, den_s = frac.split("/")
            if int(den_s) <= 0:
                return False, "denominator not positive", []
            if math.gcd(abs(int(num_s)), int(den_s)) != 1:
                return False, "fraction not reduced", []
            if frac != exp["fraction"]:
                return False, "fraction mismatch", []
            return True, "ok", []
        if name == "logical_deduction":
            obj = extract_json(vis)
            if not _strict_equal(obj.get("order"), exp["order"]):
                return False, "order mismatch", []
            return True, "ok", []
        if name == "natural_prose":
            text = vis.strip()
            if not text:
                return False, "empty prose", []
            if "```" in text:
                return False, "code fence in prose", []
            words = text.split()
            if not (exp["min_words"] <= len(words) <= exp["max_words"]):
                return False, f"word count {len(words)} outside range", []
            lowered = text.lower()
            for fact in exp["required_facts"]:
                pattern = (r"(?<![0-9a-z_.,+\-\u2212])" + re.escape(fact.lower())
                           + r"(?![0-9a-z_%]|[.,][0-9])")
                if not re.search(pattern, lowered):
                    return False, f"missing fact {fact}", []
            tokens = re.findall(r"[a-z0-9]+", lowered)
            if len(tokens) >= 20 and len(set(tokens)) < max(12, int(len(tokens) * 0.4)):
                return False, "prose too repetitive", []
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if not lines or not lines[-1].lower().startswith("summary:"):
                return False, "missing final SUMMARY line", []
            summary = lines[-1].split(":", 1)[1].strip()
            if len(summary.split()) < 4:
                return False, "summary too short", []
            if "todo" in text.lower():
                return False, "placeholder TODO", []
            return True, "ok", []
        if name == "long_reasoning":
            obj = extract_json(vis)
            cost = obj.get("cost")
            order = obj.get("order")
            if type(cost) is not int:
                return False, "cost not int", []
            jobs = {j["name"]: j for j in exp["jobs"]}
            if not isinstance(order, list) or sorted(order) != sorted(jobs):
                return False, "order not a permutation", []
            pos = {n: i for i, n in enumerate(order)}
            for n, j in jobs.items():
                for p in j["preds"]:
                    if pos[p] >= pos[n]:
                        return False, f"precedence violated {p}->{n}", []
            t = 0
            calc = 0
            for n in order:
                t += jobs[n]["duration"]
                calc += jobs[n]["weight"] * t
            if calc != exp["cost"]:
                return False, f"schedule cost {calc} != optimum {exp['cost']}", []
            if cost != calc:
                return False, f"claimed cost {cost} != schedule cost {calc}", []
            return True, "ok", []
        if name == "structured_tool":
            return _one_exact_tool(parsed, exp)
        if name == "unfamiliar_debugging":
            obj = extract_json(vis)
            if type(obj.get("bug_line")) is not int or obj["bug_line"] != exp["bug_line"]:
                return False, "wrong bug_line", []
            if obj.get("cause") != exp["cause"]:
                return False, "wrong cause", []
            fixed = obj.get("fixed_line")
            if not isinstance(fixed, str) or not fixed.strip() or "\n" in fixed or "import " in fixed:
                return False, "invalid fixed_line", []
            lines = exp["source"].splitlines()
            if not (1 <= exp["bug_line"] <= len(lines)):
                return False, "bad fixture line", []
            lines[exp["bug_line"] - 1] = fixed
            new_source = "\n".join(lines) + "\n"
            got = safe_py_call(new_source, exp["func"], exp["hidden_inputs"])
            if not _strict_equal(got, exp["hidden_outputs"]):
                return False, "fixed line fails hidden clamp cases", []
            return True, "ok", []
        if name in ("workflow_read", "workflow_edit", "workflow_terminal"):
            return _one_exact_tool(parsed, exp)
        if name == "workflow_final":
            obj = extract_json(vis)
            if not _strict_equal(obj, exp):
                return False, "final JSON mismatch", []
            return True, "ok", []
    except Exception as exc:  # hostile output must fail closed, never crash eval
        return False, f"invalid output: {type(exc).__name__}: {exc}", []
    return False, f"unknown validator {name}", []


# ---------------------------------------------------------------------------
# Mock scripted SSE transport + runner
# ---------------------------------------------------------------------------

def _script_call(call):
    args = call.get("arguments", "")
    if not isinstance(args, str):
        args = json.dumps(args, sort_keys=True, separators=(",", ":"))
    return {"id": call.get("id", ""), "name": call.get("name", ""), "args": args}


def _split_chars(text, seed):
    if not text:
        return []
    rng = random.Random(seed)
    out, i = [], 0
    delta = 15
    while i < len(text):
        n = min(len(text) - i, rng.randint(1, delta))
        out.append(text[i:i + n])
        i += n
    return out


def _distribute(total, weights):
    """Split integer total across weights proportionally, exact sum."""
    if not weights:
        return []
    if total <= 0:
        return [0] * len(weights)
    s = sum(weights) or 1
    out, cum, prev = [], 0, 0
    for w in weights:
        cum += w
        target = round(total * cum / s)
        out.append(max(0, target - prev))
        prev += out[-1]
    # rounding may leave a few ticks unassigned; put on last nonzero weight
    remainder = total - sum(out)
    if remainder:
        for j in range(len(out) - 1, -1, -1):
            if weights[j]:
                out[j] += remainder
                break
    return out


def _scripted_turn_raw(canon, offer_ns, prompt_tokens, *, rate_tps=60.0,
                       think_tags=False, omit_done=False, no_ticks=False,
                       headers=None, timings=None, seed=0,
                       completion_id=None, model="mock-model", created=1_700_000_000):
    tok = SyntheticTokenizer()
    cid = completion_id or new_completion_id()

    def frame(choices, **extra):
        obj = {"id": cid, "object": V3D_CHUNK_OBJECT, "created": created,
               "model": model, "choices": choices, "usage": None}
        obj.update(extra)
        return obj
    reasoning = canon.get("reasoning") or ""
    visible = canon.get("visible") or ""
    calls = [_script_call(c) for c in (canon.get("tool_calls") or [])]
    finish_reason = canon.get("finish_reason") or ("tool_calls" if calls else "stop")
    interval_ns = max(1, int(round(1e9 / rate_tps)))
    first_tick_ns = offer_ns + 25_000_000  # server first-token delay
    counts = {
        "reasoning": tok.count(reasoning),
        "visible": tok.count(visible),
        "tool": sum(tok.count(c["name"] + " " + c["args"]) for c in calls),
    }
    ticks = []
    gidx = 0
    for channel in ("reasoning", "visible", "tool"):
        for _ in range(counts[channel]):
            ticks.append({"tick_ns": first_tick_ns + gidx * interval_ns, "channel": channel})
            gidx += 1
    # Build channel emission plans: (channel, payload_kind, fragments, weights, tick_offset_base)
    plans = []
    reasoning_all = []
    if reasoning:
        if think_tags:
            wrapped = "<think>" + reasoning + "</think>"
            frags = _split_chars(wrapped, seed + 11)
            per = _distribute(counts["reasoning"], [len(f) for f in frags])
            reasoning_all.append({"channel": "reasoning", "mode": "think_tags",
                                  "frags": frags, "tick_counts": per,
                                  "base_idx": 0, "weights": [len(f) for f in frags]})
        else:
            frags = _split_chars(reasoning, seed + 11)
            per = _distribute(counts["reasoning"], [len(f) for f in frags])
            reasoning_all.append({"channel": "reasoning", "mode": "explicit",
                                  "frags": frags, "tick_counts": per,
                                  "base_idx": 0, "weights": [len(f) for f in frags]})
    if reasoning:
        plans.extend(reasoning_all)
    tick_channel_start = {"reasoning": 0, "visible": counts["reasoning"],
                          "tool": counts["reasoning"] + counts["visible"]}
    if visible:
        frags = _split_chars(visible, seed + 23)
        per = _distribute(counts["visible"], [len(f) for f in frags])
        plans.append({"channel": "visible", "mode": "explicit", "frags": frags,
                      "tick_counts": per, "base_idx": tick_channel_start["visible"],
                      "weights": [len(f) for f in frags]})
    tool_cursor = tick_channel_start["tool"]
    for ci, call in enumerate(calls):
        name = call["name"]
        args = call["args"]
        afrags = _split_chars(args, seed + 37 + ci) if args else [""]
        weights = [len(name) + 1] + [max(1, len(f)) for f in afrags]
        per = _distribute(counts["tool"] if len(calls) == 1 else 0, weights)  # multi-call handled below
        if len(calls) > 1:
            # Allocate tool ticks proportionally across calls by text weight.
            call_weights = [len(c["name"]) + 1 + len(c["args"]) for c in calls]
            per_call = _distribute(counts["tool"], call_weights)
            per = _distribute(per_call[ci], weights)
        plans.append({"channel": "tool", "mode": "tool", "call": call, "ci": ci,
                      "start": (name, ""), "args_frags": afrags, "tick_counts": per,
                      "base_idx": tool_cursor, "weights": weights})
        tool_cursor += sum(per)
    # Emit events with explicit token_ticks on each chunk.
    role_ns = offer_ns + 1_000_000
    events = [(role_ns, frame([{"index": 0, "delta": {"role": "assistant", "content": ""},
                                "finish_reason": None}]))]
    prev_arrival = role_ns
    delivery_ns = 2_000_000
    for plan in plans:
        base = plan["base_idx"]
        channel = plan["channel"]
        local = 0
        if plan["mode"] == "tool":
            pieces = ["start"] + ["args"] * len(plan["args_frags"])
            for pi, pkind in enumerate(pieces):
                nt = plan["tick_counts"][pi] if pi < len(plan["tick_counts"]) else 0
                chunk_ticks = ticks[base + local: base + local + nt]
                local += nt
                ns = max(prev_arrival + 1_000_000,
                         (chunk_ticks[-1]["tick_ns"] + delivery_ns) if chunk_ticks else prev_arrival + 1_000_000)
                frag = ""
                if pkind == "start":
                    delta = {"tool_calls": [{"index": plan["ci"], "id": plan["call"]["id"],
                                             "type": "function",
                                             "function": {"name": plan["call"]["name"], "arguments": ""}}]}
                else:
                    frag = plan["args_frags"][pi - 1]
                    delta = {"tool_calls": [{"index": plan["ci"],
                                             "function": {"arguments": frag}}]}
                if pkind == "args" and frag == "":
                    continue
                obj = frame([{"index": 0, "delta": delta, "finish_reason": None}])
                if not no_ticks and chunk_ticks:
                    obj["token_ticks"] = chunk_ticks
                events.append((ns, obj))
                prev_arrival = ns
        else:
            for fi, frag in enumerate(plan["frags"]):
                nt = plan["tick_counts"][fi]
                chunk_ticks = ticks[base + local: base + local + nt]
                local += nt
                ns = max(prev_arrival + 1_000_000,
                         (chunk_ticks[-1]["tick_ns"] + delivery_ns) if chunk_ticks else prev_arrival + 1_000_000)
                if not frag:
                    continue
                delta = ({"reasoning_content": frag} if channel == "reasoning" and plan["mode"] == "explicit"
                         else {"content": frag})
                obj = frame([{"index": 0, "delta": delta, "finish_reason": None}])
                if not no_ticks and chunk_ticks:
                    obj["token_ticks"] = chunk_ticks
                events.append((ns, obj))
                prev_arrival = ns
    last_tick = ticks[-1]["tick_ns"] if ticks else prev_arrival
    finish_ns = max(prev_arrival + 4_000_000, last_tick + 4_000_000)
    finish_obj = frame([{"index": 0, "delta": {}, "finish_reason": finish_reason}])
    if timings:
        finish_obj["halomesh_timings"] = timings
    events.append((finish_ns, finish_obj))
    usage_ns = finish_ns + 1_000_000
    cached = min(prompt_tokens, 0)
    events.append((usage_ns, frame([], usage={
        "prompt_tokens": prompt_tokens,
        "completion_tokens": len(ticks),
        "total_tokens": prompt_tokens + len(ticks),
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": counts["reasoning"]},
    })))
    end_ns = usage_ns
    if not omit_done:
        end_ns = usage_ns + 1_000_000
        events.append((end_ns, DONE))
    hdrs = dict(headers or {})
    if timings:
        if "queue_ms" in timings and "x-halomesh-queue-ms" not in hdrs:
            hdrs["x-halomesh-queue-ms"] = str(timings["queue_ms"])
        if "engine_ms" in timings and "x-halomesh-engine-ms" not in hdrs:
            hdrs["x-halomesh-engine-ms"] = str(timings["engine_ms"])
    return RawStream(offer_ns=offer_ns, start_ns=offer_ns + 500_000, end_ns=end_ns,
                     status=200, headers=hdrs, events=events, error=None, echo_model=True)


def _apply_turn_override(turn, override):
    canon = dict(turn["canonical"])
    canon["tool_calls"] = [dict(c) for c in canon.get("tool_calls", [])]
    omit_done = False
    no_ticks = False
    headers = None
    timings = None
    if override:
        for k in ("visible", "reasoning", "finish_reason"):
            if k in override:
                canon[k] = override[k]
        if override.get("drop_visible"):
            canon["visible"] = ""
        if "tool_calls" in override:
            canon["tool_calls"] = [dict(c) for c in override["tool_calls"]]
        if "raw_tool_args" in override:
            if not canon["tool_calls"]:
                canon["tool_calls"] = [{"id": "call_x", "name": turn["expected"].get("name", "tool"),
                                        "arguments": override["raw_tool_args"]}]
            else:
                canon["tool_calls"][0]["arguments"] = override["raw_tool_args"]
        omit_done = bool(override.get("omit_done"))
        no_ticks = bool(override.get("no_ticks"))
        headers = override.get("headers")
        timings = override.get("timings")
    return canon, omit_done, no_ticks, headers, timings


def mock_raws_for_case(case, session_id="s1", base_ns=1_000_000_000, rate_tps=60.0,
                       turn_overrides=None, think_in_content=None, gap_ms=2.0,
                       session_offset_ms=0.0, extra_headers=None, no_ticks=False,
                       model="mock-model"):
    turn_overrides = turn_overrides or {}
    think_tags = ((case["stream"] % 2 == 0) if think_in_content is None else think_in_content)
    raws = []
    offer_ns = base_ns + int(session_offset_ms * 1e6)
    prev_turn = None
    prompt_base = case["prompt_tokens"] or 0
    for i, turn in enumerate(case["turns"]):
        if i > 0:
            ext = prev_turn.get("external_after_ms", 0) or 0
            offer_ns = raws[-1].end_ns + int(ext * 1e6) + int(gap_ms * 1e6)
        override = turn_overrides.get(i)
        canon, omit_done, nt, headers, timings = _apply_turn_override(turn, override)
        nt = nt or no_ticks
        prompt_tokens = prompt_base + (i * 64 if i else 0)
        raw = _scripted_turn_raw(canon, offer_ns, prompt_tokens, rate_tps=rate_tps,
                                 think_tags=think_tags, omit_done=omit_done, no_ticks=nt,
                                 headers={**(extra_headers or {}), **(headers or {})},
                                 timings=timings,
                                 seed=case["stream"] * 97 + i * 13 + case["variant"],
                                 model=model)
        raws.append(raw)
        prev_turn = turn
    return raws


def mock_case_transport(case, session_id="s1", base_ns=1_000_000_000, rate_tps=60.0,
                        turn_overrides=None, think_in_content=None, gap_ms=2.0,
                        session_offset_ms=0.0, extra_headers=None, no_ticks=False,
                        model="mock-model"):
    return ScriptedTransport({session_id: mock_raws_for_case(
        case, session_id=session_id, base_ns=base_ns, rate_tps=rate_tps,
        turn_overrides=turn_overrides, think_in_content=think_in_content, gap_ms=gap_ms,
        session_offset_ms=session_offset_ms, extra_headers=extra_headers, no_ticks=no_ticks,
        model=model)})


class ScriptedTransport:
    def __init__(self, raws_by_session):
        self.raws = raws_by_session
        self._counts = {}
        self._lock = threading.Lock()
        self.requests = []
        self.wire_requests = []
        self._completion_registry = _CompletionIdentityRegistry()

    def post_stream(self, payload, session_id=None, timeout=None, wire_session_id=None):
        if wire_session_id is not None and not is_v3d_wire_session_id(wire_session_id):
            raise ValueError("wire_session_id must be exactly 32 hexadecimal characters")
        with self._lock:
            self.requests.append((session_id, json.loads(json.dumps(payload))))
            self.wire_requests.append((session_id, wire_session_id))
            idx = self._counts.get(session_id, 0)
            self._counts[session_id] = idx + 1
            seq = self.raws.get(session_id)
            if not seq or idx >= len(seq):
                return RawStream(offer_ns=0, start_ns=0, end_ns=0, status=0, headers={},
                                 events=[], error=f"no scripted response for {session_id}[{idx}]")
            raw = seq[idx]
            if raw.echo_model and isinstance(payload, dict) and isinstance(payload.get("model"), str):
                model = payload["model"]
                events = []
                for ns, obj in raw.events:
                    if isinstance(obj, dict) and "model" in obj:
                        obj = dict(obj, model=model)
                    events.append((ns, obj))
                raw = replace(raw, events=events, echo_model=False)
            return raw


def _classify(parsed, ok, valid_idx, turn, raw, prompt_mismatch=False):
    if raw.error:
        return "HTTP_ERROR" if raw.error.startswith("HTTP ") else "TRANSPORT_ERROR"
    if parsed.server_error is not None:
        return "SERVER_ERROR"
    if not parsed.done_seen or parsed.finish_reason is None:
        return "TRUNCATED"
    if prompt_mismatch:
        return "PROMPT_TOKEN_MISMATCH"
    if parsed.finish_reason == "length":
        usage = parsed.usage if isinstance(parsed.usage, dict) else {}
        details = usage.get("completion_tokens_details")
        details = details if isinstance(details, dict) else {}
        has_reasoning = bool(parsed.reasoning_text.strip()) or \
            any(t["channel"] == "reasoning" for t in parsed.token_ticks) or \
            (type(details.get("reasoning_tokens")) is int and details["reasoning_tokens"] > 0)
        has_completion = bool(parsed.visible_text.strip()) or bool(valid_idx)
        if has_reasoning and not has_completion:
            return "INCOMPLETE_REASONING_BUDGET"
        return "INCOMPLETE_LENGTH"
    if parsed.finish_reason not in ("stop", "tool_calls"):
        return "FINISH_ERROR"
    usage = parsed.usage if isinstance(parsed.usage, dict) else {}
    completion = usage.get("completion_tokens")
    max_tokens = turn.get("max_tokens")
    if type(max_tokens) is int:
        if type(completion) is int and completion > max_tokens:
            return "INCOMPLETE_LENGTH"
        if len(parsed.token_ticks) > max_tokens:
            return "INCOMPLETE_LENGTH"
    if parsed.errors:
        if any("without [DONE]" in e for e in parsed.errors):
            return "TRUNCATED"
        return "PROTOCOL_ERROR"
    expected_tool = turn["validator"] in TOOL_VALIDATORS
    if expected_tool:
        if not ok or not valid_idx or parsed.finish_reason != "tool_calls":
            return "INVALID_TOOL_CALL"
    else:
        if parsed.tool_calls:
            return "INVALID_TOOL_CALL"
        if parsed.finish_reason == "tool_calls":
            return "WRONG_ANSWER"
    if ok:
        return "PASS"
    if parsed.tool_calls:
        return "INVALID_TOOL_CALL"
    if not parsed.visible_text.strip() and not parsed.reasoning_text.strip():
        return "EMPTY"
    return "WRONG_ANSWER"


def _verify_long_fixture(case, conversation, turn, expected_target=None):
    receipt = case.get("long")
    if not isinstance(receipt, dict):
        return False, "missing or invalid long receipt"
    positions = receipt.get("positions")
    target = receipt.get("target")
    digest = receipt.get("sha256")
    if type(positions) is not int or positions <= 0:
        return False, "invalid long receipt positions"
    if type(target) is not int or target <= 0:
        return False, "invalid long receipt target"
    if positions != target:
        return False, f"receipt positions {positions} != target {target}"
    if expected_target is not None:
        if type(expected_target) is not int or expected_target <= 0:
            return False, "long receipt present for non-long plan"
        if positions != expected_target or target != expected_target:
            return False, f"receipt positions {positions} != plan target {expected_target}"
    case_target = case.get("long_target")
    if case_target is not None and case_target != positions:
        return False, f"case long_target {case_target} != receipt positions {positions}"
    if case.get("prompt_tokens") != positions:
        return False, f"case prompt_tokens {case.get('prompt_tokens')} != receipt positions {positions}"
    if type(receipt.get("stream")) is not int or receipt.get("stream") != case.get("stream"):
        return False, "long receipt stream mismatch"
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        return False, "invalid long receipt sha256"
    if receipt.get("tokenizer") != TOKENIZER_ID or receipt.get("framing") != FRAMING_ID:
        return False, "invalid long receipt tokenizer or framing"
    if receipt.get("positions_kind") != POSITIONS_KIND or receipt.get("native_count_verified") is not False:
        return False, "long receipt must mark synthetic positions, not native counts"
    counts = {}
    for key in ("content_tokens", "framing_tokens", "tool_tokens", "history_tokens",
                "task_tokens", "remaining"):
        value = receipt.get(key)
        if type(value) is not int or value < 0:
            return False, f"invalid long receipt {key}"
        counts[key] = value
    if counts["content_tokens"] != counts["history_tokens"] + counts["task_tokens"]:
        return False, "long receipt content_tokens != history_tokens + task_tokens"
    if counts["history_tokens"] <= 0 or counts["task_tokens"] <= 0:
        return False, "invalid long receipt history/task length"
    blocks = receipt.get("blocks")
    anchors = receipt.get("anchors")
    if type(blocks) is not int or blocks <= 0:
        return False, "invalid long receipt blocks"
    if (not isinstance(anchors, list) or not anchors
            or any(type(a) is not int or a < 0 or a >= counts["history_tokens"] for a in anchors)
            or anchors != sorted(set(anchors))):
        return False, "invalid long receipt anchors"
    if counts["content_tokens"] + counts["framing_tokens"] + counts["tool_tokens"] != positions:
        return False, "long receipt component counts != positions"
    reserve = receipt.get("reserve")
    speculative = receipt.get("speculative")
    fits = receipt.get("fits")
    if type(reserve) is not int or reserve < 0 or type(speculative) is not int or speculative < 0:
        return False, "invalid long receipt reserve/speculative"
    expected_remaining = LIMIT_POSITIONS - target - reserve - speculative
    if counts["remaining"] != expected_remaining:
        return False, "long receipt remaining mismatch"
    if type(fits) is not bool or fits != (expected_remaining >= 0):
        return False, "long receipt fits mismatch"
    if type(receipt.get("tools")) is not bool or receipt.get("tools") != bool(turn.get("tools")):
        return False, "long receipt tools mismatch"
    if (type(receipt.get("thinking")) is not bool
            or receipt.get("thinking") != bool(turn.get("thinking", False))):
        return False, "long receipt thinking mismatch"
    tok = SyntheticTokenizer()
    actual_layout = native_layout(
        tok, [{"role": m["role"], "content": m["content"]} for m in conversation],
        turn.get("tools"), turn.get("thinking", False))
    if actual_layout["total"] != positions:
        return False, f"fixture positions {actual_layout['total']} != receipt"
    for key in ("content_tokens", "framing_tokens", "tool_tokens"):
        if receipt.get(key) != actual_layout[key]:
            return False, f"receipt {key} {receipt.get(key)} != fixture {actual_layout[key]}"
    if _token_digest(actual_layout["_rendered"]) != digest:
        return False, "fixture digest mismatch"
    return True, "ok"


def _verify_long_turn(case, conversation, turn, parsed, expected_target=None):
    ok, reason = _verify_long_fixture(case, conversation, turn, expected_target)
    if not ok:
        return False, reason
    positions = case["long"]["positions"]
    usage = parsed.usage if isinstance(parsed.usage, dict) else {}
    prompt_tokens = usage.get("prompt_tokens")
    if type(prompt_tokens) is not int:
        return False, "usage prompt_tokens missing or non-integer"
    if prompt_tokens != positions:
        return False, f"usage prompt_tokens {prompt_tokens} != synthetic fixture positions {positions}"
    return True, "ok"


def run_case(transport, case, session_id=None, model="mock-model", timeout=900,
             expected_long_target=None):
    sid = session_id or f"{case['id']}-s{case['stream']}-v{case['variant']}"
    wire_sid = new_wire_session_id()
    seen_completion_ids = set()
    conversation = []
    turn_results = []
    prev_turn = None
    prev_end_ns = None
    prev_calls = None
    all_ticks = []
    workflow_broken = False
    first_offer_ns = None
    prompt_matches = []
    for i, turn in enumerate(case["turns"]):
        if i == 0:
            conversation = [{"role": m["role"], "content": m["content"]} for m in turn["messages"]]
        else:
            if workflow_broken:
                break
            # Append assistant tool call message + tool results, then this turn's user prompt.
            assistant_msg = {"role": "assistant", "content": prev_parsed.visible_text or ""}
            if prev_calls:
                assistant_msg["tool_calls"] = [
                    {"id": c["id"], "type": c["type"],
                     "function": {"name": c["name"], "arguments": c["arguments"]}}
                    for c in prev_calls]
            conversation.append(assistant_msg)
            tool_content = turn["messages"][0].get("_tool_result")
            for j, c in enumerate(prev_calls or []):
                conversation.append({
                    "role": "tool",
                    "tool_call_id": c["id"],
                    "content": tool_content if tool_content is not None else "{}",
                })
            for m in turn["messages"]:
                if m["role"] == "user":
                    conversation.append({"role": "user", "content": m["content"]})
        payload = {
            "model": model,
            "messages": [dict(m) for m in conversation],
            "max_tokens": turn["max_tokens"],
            "temperature": turn["temperature"],
            "seed": turn["seed"],
            "stream": True,
            "stream_options": {"include_usage": True},
            "thinking_mode": "thinking" if turn.get("thinking") else "chat",
        }
        if turn.get("tools"):
            payload["tools"] = turn["tools"]
        try:
            raw = transport.post_stream(payload, session_id=sid, timeout=timeout,
                                        wire_session_id=wire_sid)
        except Exception as exc:  # fail closed; message never includes auth headers
            raw = RawStream(offer_ns=0, start_ns=0, end_ns=0, status=0, headers={},
                            events=[], error=f"transport error: {type(exc).__name__}: {exc}")
        parsed = analyze_raw(raw)
        if parsed.completion_model is not None and parsed.completion_model != model:
            _error_once(parsed, "completion model mismatch with request")
        if parsed.completion_id is not None:
            if parsed.completion_id in seen_completion_ids:
                _error_once(parsed, "replayed completion identity within return chain")
            else:
                seen_completion_ids.add(parsed.completion_id)
                if not _claim_transport_completion_id(transport, parsed.completion_id):
                    _error_once(parsed, "replayed completion identity in transport run")
        if i == 0:
            first_offer_ns = raw.offer_ns
        if i > 0 and prev_end_ns is not None and type(raw.offer_ns) is int:
            ext = (prev_turn.get("external_after_ms", 0) or 0)
            ready_ns = prev_end_ns + int(round(ext * 1e6))
            ready_ns = max(ready_ns, prev_end_ns)
            if raw.offer_ns < ready_ns:
                parsed.errors.append(
                    f"turn {i} offer {raw.offer_ns} precedes prior turn ready {ready_ns}")
        ok, reason, valid_idx = False, "", []
        try:
            ok, reason, valid_idx = validate_turn(parsed, turn)
        except Exception as exc:  # hostile model output must fail, never crash eval
            ok, reason, valid_idx = False, f"validator error: {type(exc).__name__}: {exc}", []
        # Long-history qualification: exact fixture positions and receipt digest are re-verified.
        prompt_mismatch = False
        long_expected = (case.get("long") is not None
                         or case.get("long_target") not in (None, 0)
                         or (expected_long_target or 0) > 0)
        if i == 0 and long_expected:
            long_ok, long_reason = _verify_long_turn(
                case, conversation, turn, parsed, expected_long_target)
            if not long_ok:
                ok, reason = False, long_reason
                prompt_mismatch = True
        prompt_matches.append(not prompt_mismatch)
        status = _classify(parsed, ok, valid_idx, turn, raw, prompt_mismatch)
        if status == "PASS" and not ok:
            status = "WRONG_ANSWER"
        successful = status == "PASS"
        raw_valid_calls = [parsed.tool_calls[k] for k in valid_idx if 0 <= k < len(parsed.tool_calls)]
        valid_calls = raw_valid_calls if successful else []
        completed_tool_ns = parsed.finish_ns if successful and valid_calls else None
        timing = timing_summary(parsed, completed_tool_ns=completed_tool_ns,
                                qualify=successful)
        # Followup delay measured from previous tool result ready to next visible/valid action.
        followup_delay_ms = None
        followup_first_delta_ms = None
        if successful and i > 0 and prev_end_ns is not None:
            ext = (prev_turn.get("external_after_ms", 0) or 0)
            ready_ns = prev_end_ns + int(round(ext * 1e6))
            ready_ns = max(ready_ns, prev_end_ns)
            action_ns = None
            if valid_calls and parsed.finish_ns is not None:
                action_ns = parsed.finish_ns
            elif parsed.visible_text.strip() and parsed.first_visible_ns is not None:
                action_ns = parsed.first_visible_ns
            if action_ns is not None:
                followup_delay_ms = ms(action_ns - ready_ns)
            if parsed.first_delta_ns is not None:
                followup_first_delta_ms = ms(parsed.first_delta_ns - ready_ns)
        timing["followup_delay_ms"] = followup_delay_ms
        timing["followup_first_delta_ms"] = followup_first_delta_ms
        timing["prior_external_configured_ms"] = (prev_turn.get("external_after_ms", 0) or 0) if i > 0 else None
        usage = parsed.usage if isinstance(parsed.usage, dict) else {}
        tr = {
            "turn": i,
            "status": status,
            "pass": status == "PASS",
            "reason": reason if status != "PASS" else "ok",
            "finish_reason": parsed.finish_reason,
            "done_seen": parsed.done_seen,
            "validator_ok": ok,
            "timing": timing,
            "followup_delay_ms": followup_delay_ms,
            "followup_first_delta_ms": followup_first_delta_ms,
            "exact_token_timing": timing["exact_token_timing"],
            "first_delta_ms": timing["first_delta_ms"],
            "first_reasoning_ms": timing["first_reasoning_ms"],
            "first_visible_ms": timing["first_visible_ms"],
            "first_tool_fragment_ms": timing["first_tool_fragment_ms"],
            "completed_tool_ms": timing["completed_tool_ms"],
            "queue_ms": timing["queue_ms"],
            "engine_ms": timing["engine_ms"],
            "queue_engine_observable": timing["queue_engine_observable"],
            "token_timing_observable": timing.get("token_timing_observable", False),
            "diagnostic_token_timing": timing.get("diagnostic_token_timing"),
            "itl_ms": timing["itl_ms"],
            "silence_ms": timing["silence_ms"],
            "rolling_10s": timing["rolling_10s"],
            "chunk_gap_ms": timing["chunk_gap_ms"],
            "chunk_count": timing["chunk_count"],
            "tokens_per_chunk": timing["tokens_per_chunk"],
            "exact_token_ticks": timing["exact_token_ticks"],
            "decode_tok_s": timing["decode_tok_s"],
            "active_tok_s": timing["active_tok_s"],
            "channel_ticks": timing["channel_ticks"],
            "reasoning_chars": timing["reasoning_chars"],
            "visible_chars": timing["visible_chars"],
            "reasoning_sha256": timing["reasoning_sha256"],
            "visible_sha256": timing["visible_sha256"],
            "tool_fragments": timing["tool_fragments"],
            "tool_calls_raw": len(parsed.tool_calls),
            "tool_calls_validated": len(valid_calls),
            "validated_calls": [{"id": c.get("id"), "name": c.get("name"),
                                 "args_sha256": hashlib.sha256(
                                     json.dumps(c.get("parsed_args"), sort_keys=True).encode()).hexdigest()[:16]}
                                for c in valid_calls],
            "usage": {"prompt_tokens": usage.get("prompt_tokens"),
                      "completion_tokens": usage.get("completion_tokens"),
                      "cached_tokens": ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                                        if isinstance(usage.get("prompt_tokens_details"), dict) else None),
                      "reasoning_tokens": ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                                           if isinstance(usage.get("completion_tokens_details"), dict) else None)},
            "errors": list(parsed.errors),
        }
        turn_results.append(tr)
        for t in parsed.token_ticks:
            all_ticks.append(t)
        prev_turn = turn
        prev_end_ns = raw.end_ns
        prev_parsed = parsed
        prev_calls = parsed.tool_calls if valid_calls else None
        if status != "PASS":
            workflow_broken = True
    statuses = [t["status"] for t in turn_results]
    case_status = "PASS" if statuses and all(s == "PASS" for s in statuses) and len(turn_results) == len(case["turns"]) else None
    if case_status is None:
        case_status = next((s for s in statuses if s != "PASS"), "SKIPPED")
    # Aggregate session-level exact-tick metrics only when every turn passed with complete coverage.
    session_exact = (case_status == "PASS" and bool(turn_results)
                     and len(turn_results) == len(case["turns"])
                     and all(t["exact_token_timing"] for t in turn_results))
    session_metrics = None
    session_metrics_diagnostic = {
        "observable": False,
        "complete_session": len(turn_results) == len(case["turns"]),
        "turns_observed": len(turn_results),
        "turns_expected": len(case["turns"]),
        "exact_token_ticks": None,
        "channel_ticks": None,
        "decode_tok_s": None,
        "active_tok_s": None,
        "itl_ms": None,
        "silence_ms": None,
        "rolling_10s": None,
        "starvation": None,
        "reason": "no turns observed",
    }
    if turn_results and all(t.get("token_timing_observable") for t in turn_results):
        obs_ticks = sorted(all_ticks, key=lambda t: t["tick_ns"])
        if obs_ticks:
            start = obs_ticks[0]["tick_ns"]
            end = prev_end_ns if type(prev_end_ns) is int else obs_ticks[-1]["tick_ns"]
            if end < obs_ticks[-1]["tick_ns"]:
                end = obs_ticks[-1]["tick_ns"]
            session_metrics_diagnostic = {
                "observable": True,
                "complete_session": len(turn_results) == len(case["turns"]),
                "turns_observed": len(turn_results),
                "turns_expected": len(case["turns"]),
                **_diagnostic_metrics(measure_ticks(obs_ticks, start, end)),
            }
            if session_exact:
                session_metrics = measure_ticks(obs_ticks, start, end)
        else:
            session_metrics_diagnostic["reason"] = "no token ticks observed"
    elif turn_results:
        session_metrics_diagnostic["reason"] = "one or more turns lack observable token ticks"
    followups = [t["followup_delay_ms"] for t in turn_results if t["followup_delay_ms"] is not None]
    queue_obs = [t["queue_engine_observable"] for t in turn_results]
    return {
        "id": case["id"],
        "stream": case["stream"],
        "variant": case["variant"],
        "session_id": sid,
        "wire_session_id": wire_sid,
        "status": case_status,
        "reason": next((t["reason"] for t in turn_results if not t["pass"]), "ok"),
        "turns": turn_results,
        "fixture_digest": case["fixture_digest"],
        "long": case.get("long"),
        "prompt_tokens_expected": case["prompt_tokens"],
        "prompt_tokens_match": all(prompt_matches),
        "exact_token_timing": session_exact,
        "session_metrics": session_metrics,
        "session_metrics_diagnostic": session_metrics_diagnostic,
        "followup_delays_ms": followups,
        "queue_engine_observable": all(queue_obs) if queue_obs else False,
        "tool_calls_validated": sum(t["tool_calls_validated"] for t in turn_results),
        "_ticks": all_ticks,
        "_session_offer_ns": first_offer_ns,
        "_session_end_ns": prev_end_ns,
    }


# ---------------------------------------------------------------------------
# Concurrency S=1/2/4/8, plan/suite runner, report, loopback HTTP, CLI
# ---------------------------------------------------------------------------

SCALE_ROSTER = {
    1: ("long_reasoning",),
    2: ("unfamiliar_code", "structured_tool_invocation"),
    4: ("new_implementation", "multi_hunk_edits", "repository_refactor", "unfamiliar_debugging"),
    8: ("unfamiliar_code", "new_implementation", "multi_hunk_edits", "repository_refactor",
        "math", "logical_deduction", "natural_prose", "multi_turn_workflow"),
}
MOCK_SCALE_RATES = {1: 88.0, 2: 66.0, 4: 50.0, 8: 38.0}
LIMITATIONS = [
    "Development-only mock/loopback verification; no live model or cluster run was performed or approved.",
    "Prompt positions use the synthetic hm-synth-regex-v1 tokenizer and synthetic framing, not DeepSeek-V4.1 native tokenization/framing or v3d HfTokenizer counts; mock prompt_tokens_match is self-consistent, not native verification.",
    "v3d streaming frames carry no token_ticks; token ITL/silence/decode and rolling-10s qualification require explicit token_ticks on the same monotonic clock and are unobservable on the real v3d wire.",
    "Queue/engine timings require explicit metadata (halomesh_timings/timings or x-halomesh-*-ms headers); v3d does not emit them.",
    "Multi-turn tool commands/results are fixture-provided and never executed; followup excludes configured external tool time and reports it separately.",
    "Completion identity validation enforces v3d framing and per-run uniqueness; replay across separate client processes cannot be detected client-side.",
    "Mock scaling timing is a deterministic simulated schedule (chosen rates), not measured model/hardware throughput.",
    "Validators grade strict contracts (JSON/code fences/prose facts); natural prose grading is lexical, and the safe Python AST interpreter supports a compact pure-Python subset.",
    "Mock short answers usually finish under 10 s, so per-session rolling_10s is ineligible in the mock report; the exact floor is exercised by long/repetitive and unit fixtures.",
]


def build_plan(workloads=WORKLOAD_IDS, variant=0, ss=(1, 2, 4, 8), long_target=0,
               solo=True, scale=True):
    workloads = tuple(workloads)
    for wid in workloads:
        if wid not in _BUILDERS:
            raise ValueError(f"unknown workload {wid}")
    plan = {"variant": variant, "long_target": long_target, "workloads": workloads,
            "ss": tuple(ss), "solo": [], "scale": {}}
    if solo:
        for idx, wid in enumerate(workloads):
            stream = idx
            case = build_case(wid, stream=stream, variant=variant, long_target=long_target)
            sid = f"solo-{wid}-st{stream}-v{variant}"
            plan["solo"].append({"case": case, "session_id": sid, "workload": wid, "stream": stream})
    if scale:
        for s in ss:
            if s not in SCALE_ROSTER or len(SCALE_ROSTER[s]) != s:
                raise ValueError(f"no roster for S={s}")
            entries = []
            for pos, wid in enumerate(SCALE_ROSTER[s]):
                if wid in ISOLATED_WORKLOADS:
                    raise ValueError(f"{wid} is isolated and cannot enter S={s}")
                stream = pos
                case = build_case(wid, stream=stream, variant=variant, long_target=long_target)
                sid = f"scale-s{s}-st{stream}-{wid}-v{variant}"
                entries.append({"case": case, "session_id": sid, "workload": wid, "stream": stream})
            plan["scale"][str(s)] = entries
    return plan


def build_mock_transport(plan, base_ns=1_000_000_000, turn_overrides=None, no_ticks=False):
    turn_overrides = turn_overrides or {}
    raws = {}
    for entry in plan["solo"]:
        sid = entry["session_id"]
        raws[sid] = mock_raws_for_case(entry["case"], session_id=sid, base_ns=base_ns,
                                       rate_tps=60.0, turn_overrides=turn_overrides.get(sid),
                                       no_ticks=no_ticks)
    for s_key, entries in plan["scale"].items():
        s = int(s_key)
        for pos, entry in enumerate(entries):
            sid = entry["session_id"]
            rate = MOCK_SCALE_RATES[s] * [1.0, 0.84, 0.93, 0.78][pos % 4]
            raws[sid] = mock_raws_for_case(entry["case"], session_id=sid, base_ns=base_ns,
                                           rate_tps=rate, turn_overrides=turn_overrides.get(sid),
                                           no_ticks=no_ticks)
    return ScriptedTransport(raws)


def run_concurrent(transport, entries, model="mock-model", expected_long_target=None):
    if not entries:
        return []
    barrier = threading.Barrier(len(entries))

    def worker(entry):
        barrier.wait(timeout=30)
        return run_case(transport, entry["case"], session_id=entry["session_id"], model=model,
                        expected_long_target=expected_long_target)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(entries)) as pool:
        return list(pool.map(worker, entries))


def _result_exact(res):
    return res.get("status") == "PASS" and bool(res.get("exact_token_timing"))


def _result_diagnostic_observable(res):
    diag = res.get("session_metrics_diagnostic")
    if isinstance(diag, dict):
        return bool(diag.get("observable"))
    return _result_exact(res)


def _session_first(res, key_ms, key_ns=None):
    turns = res.get("turns") or []
    session_offer = res.get("_session_offer_ns")
    if session_offer is None and turns:
        session_offer = (turns[0].get("timing") or {}).get("offer_ns")
    if type(session_offer) is not int:
        return None
    values = []
    for turn in turns:
        timing = turn.get("timing") or {}
        abs_ns = timing.get(key_ns) if key_ns else None
        if abs_ns is None:
            value_ms = turn.get(key_ms)
            if value_ms is None:
                value_ms = timing.get(key_ms)
            turn_offer = timing.get("offer_ns")
            if value_ms is not None and type(turn_offer) is int:
                abs_ns = turn_offer + int(round(value_ms * 1_000_000))
        if type(abs_ns) is int:
            values.append(abs_ns)
    return ms(min(values) - session_offer) if values else None


def session_summary(res):
    exact = _result_exact(res)
    metrics = (res.get("session_metrics") or {}) if exact else {}
    turns = res.get("turns") or []
    turn_times = [t["timing"] for t in turns]
    completion = 0
    for t in turns:
        usage = t.get("usage") if isinstance(t.get("usage"), dict) else {}
        value = usage.get("completion_tokens")
        if type(value) is int:
            completion += value
    diag_src = res.get("session_metrics_diagnostic")
    if not isinstance(diag_src, dict):
        diag_src = {"observable": False, "reason": "diagnostic session metrics unavailable"}
    diag = dict(diag_src)
    if diag.get("observable"):
        diag["starvation"] = _starvation_view(diag.get("rolling_10s"))
    else:
        diag.setdefault("starvation", None)
    return {
        "session_id": res["session_id"],
        "id": res["id"],
        "stream": res["stream"],
        "status": res["status"],
        "reason": res["reason"],
        "turns": len(turns),
        "first_delta_ms": _session_first(res, "first_delta_ms", "first_delta_ns"),
        "first_reasoning_ms": _session_first(res, "first_reasoning_ms", "first_reasoning_ns"),
        "first_visible_ms": _session_first(res, "first_visible_ms", "first_visible_ns"),
        "first_tool_fragment_ms": _session_first(res, "first_tool_fragment_ms", "first_tool_fragment_ns"),
        "completed_tool_ms": _session_first(res, "completed_tool_ms", "completed_tool_ns"),
        "followup_delays_ms": res["followup_delays_ms"],
        "followup_max_ms": max(res["followup_delays_ms"]) if res["followup_delays_ms"] else None,
        "queue_ms": [t["queue_ms"] for t in turns],
        "engine_ms": [t["engine_ms"] for t in turns],
        "queue_engine_observable": res["queue_engine_observable"],
        "exact_token_timing": exact,
        "exact_token_ticks": metrics.get("exact_token_ticks") if exact else None,
        "channel_ticks": metrics.get("channel_ticks"),
        "decode_tok_s": metrics.get("decode_tok_s"),
        "active_tok_s": metrics.get("active_tok_s"),
        "itl_ms": metrics.get("itl_ms"),
        "silence_ms": metrics.get("silence_ms"),
        "rolling_10s": metrics.get("rolling_10s") or {
            "eligible_10s": False, "reason": "exact token ticks unavailable"},
        "diagnostic": diag,
        "chunk_gap_ms": [t["chunk_gap_ms"] for t in turn_times],
        "chunk_count": sum(t["chunk_count"] for t in turn_times),
        "usage_completion_tokens": completion,
        "prompt_tokens": res["prompt_tokens_expected"],
        "prompt_tokens_match": res["prompt_tokens_match"],
        "tool_calls_validated": res["tool_calls_validated"],
    }


def _session_rows(results):
    rows = []
    for r in results:
        ticks = r.get("_ticks") or []
        if not ticks or any(type(t.get("tick_ns")) is not int for t in ticks):
            return None
        ticks_sorted = sorted(ticks, key=lambda t: t["tick_ns"])
        first = ticks_sorted[0]["tick_ns"]
        end = r.get("_session_end_ns")
        if type(end) is not int:
            end = ticks_sorted[-1]["tick_ns"]
        end = max(end, ticks_sorted[-1]["tick_ns"])
        m = measure_ticks(ticks_sorted, first, end)
        rows.append((r, ticks_sorted, first, end, m))
    return rows


def _common_overlap(session_rows, offers, require_all_pass):
    # Common overlap = intersection of every session's active [first_tick, end) interval.
    ov_start = max(row[2] for row in session_rows)
    ov_end = min(row[3] for row in session_rows)
    duration_ns = max(0, ov_end - ov_start)
    base_offer = min(offers) if offers else 0
    per_stream = []
    total_ov = 0
    for r, ticks_sorted, first, end, _m in session_rows:
        inside = [t for t in ticks_sorted if ov_start <= t["tick_ns"] < ov_end]
        cnt = len(inside)
        total_ov += cnt
        row = {"session_id": r["session_id"], "id": r["id"], "stream": r["stream"],
               "tokens": cnt,
               "active_tok_s": round(cnt / (duration_ns / 1e9), 2) if duration_ns > 0 else None}
        if duration_ns >= WINDOW_NS:
            times = [t["tick_ns"] for t in inside]
            count, witness = worst_window(times, ov_start, ov_end)
            row["rolling_10s"] = {
                "eligible_10s": True,
                "method": "exact-continuous-closed-left-open-right-ns",
                "worst_10s_tokens": count,
                "worst_10s_tok_s": round(count / 10.0, 2),
                "passed_400": count >= MIN_ROLLING_TOKENS,
                "witness_offset_s": round((witness - ov_start) / 1e9, 3),
            }
        else:
            row["rolling_10s"] = {"eligible_10s": False, "duration_s": round(duration_ns / 1e9, 3),
                                  "reason": "common overlap < 10s"}
        row["starvation"] = _starvation_view(row["rolling_10s"])
        per_stream.append(row)
    common = {
        "observable": True,
        "start_rel_ms": ms(ov_start - base_offer),
        "end_rel_ms": ms(ov_end - base_offer),
        "duration_ms": ms(duration_ns),
        "duration_s": round(duration_ns / 1e9, 3),
        "tokens_per_stream": {row["session_id"]: row["tokens"] for row in per_stream},
        "active_tok_s_per_stream": {row["session_id"]: row["active_tok_s"] for row in per_stream},
        "aggregate_tok_s": round(total_ov / (duration_ns / 1e9), 2) if duration_ns > 0 else None,
        "per_stream_rolling_10s": {row["session_id"]: row["rolling_10s"] for row in per_stream},
        "per_stream_starvation": {row["session_id"]: row["starvation"] for row in per_stream},
    }
    if duration_ns >= WINDOW_NS and per_stream:
        common["worst_10s_tok_s"] = min(row["rolling_10s"]["worst_10s_tok_s"] for row in per_stream)
        ticks_passed = all(row["rolling_10s"]["passed_400"] for row in per_stream)
        common["all_passed_400_in_10s"] = bool(ticks_passed and require_all_pass)
        common["worst_stream"] = min(per_stream,
                                     key=lambda row: row["rolling_10s"]["worst_10s_tokens"])["session_id"]
    else:
        common["worst_10s_tok_s"] = None
        common["all_passed_400_in_10s"] = False
        common["worst_stream"] = None
    return common


def summarize_concurrency(results, s_count):
    results = list(results)
    roster_errors = []
    if type(s_count) is not int or s_count <= 0:
        roster_errors.append(f"invalid requested concurrency {s_count}")
    if len(results) != s_count:
        roster_errors.append(f"expected {s_count} streams, got {len(results)}")
    if len({r.get("session_id") for r in results}) != len(results):
        roster_errors.append("duplicate session_id in results")
    if len({r.get("stream") for r in results}) != len(results):
        roster_errors.append("duplicate stream in results")
    roster_ok = not roster_errors
    streams = [session_summary(r) for r in results]
    all_pass = roster_ok and bool(results) and all(r["status"] == "PASS" for r in results)
    failures = [{"session_id": r["session_id"], "id": r["id"], "status": r["status"],
                 "reason": r["reason"]} for r in results if r["status"] != "PASS"]
    for issue in roster_errors:
        failures.append({"session_id": None, "id": None, "status": "ROSTER_ERROR",
                         "reason": issue})
    followups = [d for r in results for d in r["followup_delays_ms"]]
    total_completion = sum(s["usage_completion_tokens"] for s in streams)
    offers = [r.get("_session_offer_ns") for r in results
              if type(r.get("_session_offer_ns")) is int]
    ends = [r.get("_session_end_ns") for r in results
            if type(r.get("_session_end_ns")) is int]
    wall_span_ns = (max(ends) - min(offers)) if offers and ends else None
    summary = {
        "concurrency": s_count,
        "all_pass": all_pass,
        "failures": failures,
        "streams": streams,
        "total_completion_tokens": total_completion,
        "wall_span_ms": ms(wall_span_ns),
        "aggregate_tok_s_coarse": round(total_completion / (wall_span_ns / 1e9), 2)
        if wall_span_ns and wall_span_ns > 0 else None,
        "followup_delays_ms": followups,
        "followup_max_ms": max(followups) if followups else None,
        "queue_engine_observable_sessions": sum(1 for s in streams if s["queue_engine_observable"]),
        "worst_chunk_gap_ms": max((g["max_ms"] for s in streams for g in s["chunk_gap_ms"]
                                   if g and g.get("max_ms") is not None), default=None),
    }
    # Diagnostic observability: works for failed/incomplete streams if every stream has direct ticks.
    diag_sessions = {}
    for r, s in zip(results, streams):
        entry = dict(s["diagnostic"])
        entry["status"] = r["status"]
        diag_sessions.setdefault(r["session_id"], entry)
    diag_reason = None
    diag_common = None
    if not results:
        diag_reason = "no streams"
    elif not all(_result_diagnostic_observable(r) for r in results):
        diag_reason = "one or more streams lack observable token ticks"
    else:
        diag_rows = _session_rows(results)
        if diag_rows is None:
            diag_reason = "observable token ticks unavailable"
        else:
            diag_common = _common_overlap(diag_rows, offers, require_all_pass=False)
    if diag_common is not None:
        diag_rolling = diag_common.get("per_stream_rolling_10s") or {}
        diag_starvation = {
            "observable": True,
            "eligible_10s": bool(diag_rolling) and all(
                r.get("eligible_10s") for r in diag_rolling.values()),
            "all_passed_400_in_10s": bool(diag_common.get("all_passed_400_in_10s")),
            "worst_10s_tok_s": diag_common.get("worst_10s_tok_s"),
            "worst_stream": diag_common.get("worst_stream"),
            "starved_streams": [sid for sid, r in diag_rolling.items()
                                if r.get("eligible_10s") and not r.get("passed_400")],
        }
    else:
        diag_starvation = {
            "observable": False,
            "eligible_10s": False,
            "all_passed_400_in_10s": False,
            "worst_10s_tok_s": None,
            "worst_stream": None,
            "starved_streams": [],
            "reason": diag_reason,
        }
    summary["diagnostic"] = {
        "observable": diag_common is not None,
        "reason": diag_reason,
        "sessions": diag_sessions,
        "common_overlap": diag_common if diag_common is not None else {
            "observable": False,
            "all_passed_400_in_10s": False,
            "worst_10s_tok_s": None,
            "worst_stream": None,
            "reason": diag_reason,
        },
        "starvation": diag_starvation,
    }
    all_exact = (roster_ok and bool(results)
                 and all(_result_exact(r) and r.get("_ticks") for r in results))
    if not all_exact:
        if roster_errors:
            reason = "roster invalid or incomplete"
        elif not all_pass:
            reason = "one or more streams did not pass"
        else:
            reason = "exact token ticks unavailable for all sessions"
        summary.update({
            "slowest_stream": None, "slowest_session_id": None, "slowest_workload": None,
            "slowest_active_tok_s": None, "slowest_decode_tok_s": None,
            "worst_itl_p99_ms": None, "worst_silence_ms": None, "min_rolling_10s_tok_s": None,
            "all_passed_400_in_10s": False,
            "common_overlap": {
                "observable": False,
                "all_passed_400_in_10s": False,
                "worst_10s_tok_s": None,
                "worst_stream": None,
                "reason": reason,
            },
        })
        return summary
    # Per-session exact metrics + slowest.
    session_rows = _session_rows(results)
    slow_row = min(session_rows, key=lambda row: (row[4]["active_tok_s"] is None,
                                                  row[4]["active_tok_s"] if row[4]["active_tok_s"] is not None else 0))
    summary["slowest_stream"] = slow_row[0]["session_id"]
    summary["slowest_session_id"] = slow_row[0]["session_id"]
    summary["slowest_workload"] = slow_row[0]["id"]
    summary["slowest_active_tok_s"] = slow_row[4]["active_tok_s"]
    summary["slowest_decode_tok_s"] = slow_row[4]["decode_tok_s"]
    summary["worst_itl_p99_ms"] = max(
        (row[4]["itl_ms"]["p99_ms"] for row in session_rows
         if row[4]["itl_ms"] and row[4]["itl_ms"]["p99_ms"] is not None), default=None)
    summary["worst_silence_ms"] = max(
        (row[4]["silence_ms"] for row in session_rows
         if row[4]["silence_ms"] is not None), default=None)
    rolling = [row[4]["rolling_10s"] for row in session_rows]
    all_rolling_eligible = all(r.get("eligible_10s") for r in rolling)
    summary["min_rolling_10s_tok_s"] = (
        min((r["worst_10s_tok_s"] for r in rolling), default=None)
        if all_rolling_eligible else None)
    common = _common_overlap(session_rows, offers, require_all_pass=all_pass)
    summary["common_overlap"] = common
    summary["all_passed_400_in_10s"] = bool(
        all_pass and all_rolling_eligible
        and all(r.get("passed_400") for r in rolling)
        and common["all_passed_400_in_10s"])
    return summary


def run_plan(transport, plan, model="mock-model"):
    solo = {}
    expected_long = plan.get("long_target")
    for entry in plan["solo"]:
        res = run_case(transport, entry["case"],
                       session_id=entry["session_id"], model=model,
                       expected_long_target=expected_long)
        key = entry["workload"]
        if key in solo:
            base = f"{key}#{entry.get('session_id') or 'duplicate'}"
            key = base
            suffix = 2
            while key in solo:
                key = f"{base}#{suffix}"
                suffix += 1
        solo[key] = res
    scale = {}
    for s_key, entries in plan["scale"].items():
        results = run_concurrent(transport, entries, model=model,
                                 expected_long_target=expected_long)
        scale[str(s_key)] = {"results": results,
                             "summary": summarize_concurrency(results, int(s_key))}
    return {"solo": solo, "scale": scale}


def compact_result(res):
    turns = []
    for t in res["turns"]:
        turns.append({
            "turn": t["turn"], "status": t["status"], "reason": t["reason"],
            "finish_reason": t["finish_reason"], "done_seen": t["done_seen"],
            "first_delta_ms": t["first_delta_ms"],
            "first_reasoning_ms": t["first_reasoning_ms"],
            "first_visible_ms": t["first_visible_ms"],
            "first_tool_fragment_ms": t["first_tool_fragment_ms"],
            "completed_tool_ms": t["completed_tool_ms"],
            "followup_delay_ms": t["followup_delay_ms"],
            "followup_first_delta_ms": t["followup_first_delta_ms"],
            "queue_ms": t["queue_ms"], "engine_ms": t["engine_ms"],
            "queue_engine_observable": t["queue_engine_observable"],
            "exact_token_timing": t["exact_token_timing"],
            "token_timing_observable": t.get("token_timing_observable", False),
            "diagnostic_token_timing": t.get("diagnostic_token_timing"),
            "exact_token_ticks": t["exact_token_ticks"],
            "decode_tok_s": t["decode_tok_s"], "active_tok_s": t["active_tok_s"],
            "itl_ms": t["itl_ms"], "silence_ms": t["silence_ms"],
            "rolling_10s": t["rolling_10s"], "chunk_gap_ms": t["chunk_gap_ms"],
            "chunk_count": t["chunk_count"], "tokens_per_chunk": t["tokens_per_chunk"],
            "reasoning_chars": t["reasoning_chars"], "visible_chars": t["visible_chars"],
            "reasoning_sha256": t["reasoning_sha256"], "visible_sha256": t["visible_sha256"],
            "tool_fragments": t["tool_fragments"], "tool_calls_raw": t["tool_calls_raw"],
            "tool_calls_validated": t["tool_calls_validated"],
            "validated_calls": t["validated_calls"], "usage": t["usage"],
            "errors": t["errors"],
        })
    return {
        "id": res["id"], "stream": res["stream"], "variant": res["variant"],
        "session_id": res["session_id"], "status": res["status"], "reason": res["reason"],
        "fixture_digest": res["fixture_digest"], "long": res["long"],
        "prompt_tokens_expected": res["prompt_tokens_expected"],
        "prompt_tokens_match": res["prompt_tokens_match"],
        "followup_delays_ms": res["followup_delays_ms"],
        "queue_engine_observable": res["queue_engine_observable"],
        "tool_calls_validated": res["tool_calls_validated"],
        "exact_token_timing": bool(res.get("exact_token_timing", False)),
        "session_metrics": res["session_metrics"],
        "session_metrics_diagnostic": res.get("session_metrics_diagnostic"),
        "turns": turns,
    }


def _plan_receipt_errors(plan):
    errors = []
    target = plan.get("long_target")
    if type(target) is not int or target < 0:
        return [f"invalid plan long_target {target!r}"]
    entries = list(plan.get("solo") or [])
    entries += [e for es in (plan.get("scale") or {}).values() for e in es]
    for entry in entries:
        sid = entry.get("session_id")
        case = entry.get("case")
        if not isinstance(case, dict):
            errors.append(f"{sid}: missing plan case")
            continue
        if target == 0:
            if case.get("long") is not None or case.get("long_target") not in (None, 0):
                errors.append(f"{sid}: unexpected long fixture in non-long plan")
            continue
        rec = case.get("long")
        if not isinstance(rec, dict):
            errors.append(f"{sid}: missing long receipt")
            continue
        try:
            turn = case["turns"][0]
            conversation = [{"role": m["role"], "content": m["content"]}
                            for m in turn["messages"]]
            ok, reason = _verify_long_fixture(case, conversation, turn, target)
        except (KeyError, IndexError, TypeError) as exc:
            ok, reason = False, f"invalid long fixture: {type(exc).__name__}: {exc}"
        if not ok:
            errors.append(f"{sid}: {reason}")
    return errors


def build_report(plan, run, model="mock-model", mock=False):
    solo = {wid: compact_result(res) for wid, res in run["solo"].items()}
    scale = {s: run["scale"][s]["summary"] for s in run["scale"]}
    solo_complete = len(run["solo"]) == len(plan["solo"])
    scale_keys_ok = set(run["scale"]) == set(plan["scale"])
    has_stage = bool(plan["solo"]) or bool(plan["scale"])
    receipt_errors = _plan_receipt_errors(plan)
    all_ok = (has_stage and solo_complete and scale_keys_ok and not receipt_errors
              and all(r["status"] == "PASS" for r in run["solo"].values())
              and all(run["scale"][s]["summary"]["all_pass"] for s in plan["scale"]))
    long_receipts = {}
    for stage in list(plan["solo"]) + [e for entries in plan["scale"].values() for e in entries]:
        rec = stage["case"].get("long")
        if (isinstance(rec, dict) and type(rec.get("stream")) is int
                and isinstance(rec.get("sha256"), str)):
            long_receipts[(rec["stream"], rec["sha256"])] = dict(rec, workload=stage["workload"])
    return {
        "harness": HARNESS_VERSION,
        "model": model,
        "mock": bool(mock),
        "tokenizer": TOKENIZER_ID,
        "framing": FRAMING_ID,
        "provenance": {
            "prompt_positions": POSITIONS_KIND,
            "native_prompt_tokens_verified": False,
            "token_timestamps": "explicit_token_ticks_only",
            "v3d_wire_token_ticks": False,
            "completion_identity": "v3d_envelope_per_completion",
            "wire_session_ids": "fresh_32_hex_per_run_return_chain",
        },
        "workloads": list(plan["workloads"]),
        "variant": plan["variant"],
        "long_target": plan["long_target"],
        "all_pass": all_ok,
        "plan_receipt_errors": receipt_errors,
        "solo": solo,
        "scaling": scale,
        "long_receipts": sorted(long_receipts.values(), key=lambda r: (r["stream"], r["workload"])),
        "limitations": list(LIMITATIONS),
    }


class HttpTransport:
    """Stdlib streaming client matching bench_3node_4d/steady SSE + headers."""

    def __init__(self, base_url, api_key, timeout=900.0, clock=time.monotonic_ns):
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("base_url must be http(s)://host:port")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if self.scheme == "https" else 18080)
        self.path = (parsed.path.rstrip("/") or "") + "/v1/chat/completions"
        self.api_key = api_key
        self.timeout = timeout
        self.clock = clock
        self._wire_session_lock = threading.Lock()
        self._logical_wire_sessions = {}
        self._completion_registry = _CompletionIdentityRegistry()

    def _resolve_wire_session_id(self, session_id, wire_session_id):
        if wire_session_id is not None:
            if not is_v3d_wire_session_id(wire_session_id):
                raise ValueError("wire_session_id must be exactly 32 hexadecimal characters")
            return wire_session_id
        if not session_id:
            return None
        if is_v3d_wire_session_id(session_id):
            return session_id
        with self._wire_session_lock:
            resolved = self._logical_wire_sessions.get(session_id)
            if resolved is None:
                resolved = new_wire_session_id()
                self._logical_wire_sessions[session_id] = resolved
            return resolved

    def post_stream(self, payload, session_id=None, timeout=None, wire_session_id=None):
        offer = self.clock()
        body = json.dumps(payload).encode("utf-8")
        wire_session_id = self._resolve_wire_session_id(session_id, wire_session_id)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "text/event-stream",
        }
        if wire_session_id:
            headers["x-halomesh-session-id"] = wire_session_id
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        conn = cls(self.host, self.port, timeout=timeout or self.timeout)
        try:
            conn.request("POST", self.path, body=body, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            if status != 200:
                snippet = resp.read(400).decode("utf-8", errors="replace")
                return RawStream(offer_ns=offer, start_ns=offer, end_ns=self.clock(),
                                 status=status, headers=resp_headers, events=[],
                                 error=f"HTTP {status}: {snippet}")
            dec = SseDecoder()
            events = []
            protocol_error = None
            while True:
                chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(4096)
                if not chunk:
                    break
                now = self.clock()
                for ev in dec.feed(chunk):
                    data = ev.data.strip()
                    if not data:
                        continue
                    if data == DONE:
                        events.append((now, DONE))
                        continue
                    try:
                        events.append((now, json.loads(data)))
                    except (ValueError, TypeError) as exc:
                        protocol_error = f"invalid SSE JSON: {str(exc).splitlines()[0][:120]}"
                        break
                if protocol_error:
                    break
            leftover = dec.finish()
            end = self.clock()
            err = protocol_error or ("truncated SSE frame" if leftover else None)
            return RawStream(offer_ns=offer, start_ns=offer, end_ns=end, status=status,
                             headers=resp_headers, events=events, error=err)
        except Exception as exc:
            return RawStream(offer_ns=offer, start_ns=offer, end_ns=self.clock(),
                             status=0, headers={}, events=[],
                             error=f"transport error: {type(exc).__name__}: {str(exc)[:160]}")
        finally:
            conn.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compact stdlib 12-workload eval harness (D39).")
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--api-key-file", default="/tmp/hm-bench-local-key.txt")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--mock", action="store_true", help="deterministic in-memory scripted SSE; no network/model")
    ap.add_argument("--suite", choices=("all", "solo", "scale"), default="all")
    ap.add_argument("--workloads", default="all", help="comma list or all")
    ap.add_argument("--sessions", default="1,2,4,8", help="comma concurrency counts (roster has 1,2,4,8)")
    ap.add_argument("--variant", type=int, default=0)
    ap.add_argument("--long-target", type=int, default=0,
                    help="attach independent long-history fixture at this synthetic position target (e.g. 409600)")
    ap.add_argument("--verify-long-history", type=int, default=0,
                    help="only build+verify independent histories at this target; no network")
    ap.add_argument("--long-streams", type=int, default=8)
    ap.add_argument("--no-ticks", action="store_true", help="mock: omit explicit token_ticks (test unobservable path)")
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args(argv)
    if args.verify_long_history:
        result = verify_long_histories(streams=args.long_streams, target=args.verify_long_history)
        text = json.dumps(result, indent=2, sort_keys=True) + "\n"
        if args.out_json:
            Path(args.out_json).write_text(text)
        else:
            print(text, end="")
        return 0
    model = args.model or ("mock-scripted-model" if args.mock else "deepseek-v4.1-flash-1214")
    workloads = list(WORKLOAD_IDS) if args.workloads == "all" else tuple(
        w.strip() for w in args.workloads.split(",") if w.strip())
    try:
        ss = tuple(int(x) for x in args.sessions.split(",") if x.strip())
    except ValueError:
        ap.error("--sessions must be comma ints")
    solo = args.suite in ("all", "solo")
    scale = args.suite in ("all", "scale")
    plan = build_plan(workloads=workloads, variant=args.variant,
                      ss=ss if scale else (), long_target=args.long_target,
                      solo=solo, scale=scale)
    if args.mock:
        transport = build_mock_transport(plan, no_ticks=args.no_ticks)
    else:
        try:
            api_key = Path(args.api_key_file).read_text().strip()
        except OSError as exc:
            print(f"error: cannot read api key file: {exc}", file=sys.stderr)
            return 2
        if not api_key:
            print("error: empty api key file", file=sys.stderr)
            return 2
        transport = HttpTransport(args.base_url, api_key, timeout=args.timeout)
    run = run_plan(transport, plan, model=model)
    report = build_report(plan, run, model=model, mock=args.mock)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out_json:
        Path(args.out_json).write_text(text)
    else:
        print(text, end="")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
