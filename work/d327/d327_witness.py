#!/usr/bin/env python3
"""D327: offline witness for exact H SSE output versus solo-observer meter.

Synthetic bytes and a fake monotonic clock only. No sockets, listeners, network,
credentials, prompts, model files, or real clock reads. Imports are bound to the
hash-verified local copies under work/d327/local.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import runpy
from pathlib import Path

assert __debug__

HERE = Path(__file__).resolve().parent
LOCAL = HERE / "local" / "solo-observer"
ISSUER = HERE / "lab" / "solo-200" / "issuer.py"
REDUCE = HERE / "lab" / "solo-200" / "reduce.py"

EXPECTED_LOCAL = {
    "meter.py": "fdd41c3c585eb14d396620ca86238f68b01870b5d1042e2eeb34bff25c855de6",
    "client.py": "5fb22663b9c9a535dee907e3c1ada2849aaa83d23406bd0a7d6d2ec42989ed71",
    "test_meter.py": "c475b34ee3301ca313d6fa99d43fffd4acabf51c39390dc7078f25bb0a0ab277",
}
for _name, _digest in EXPECTED_LOCAL.items():
    _path = LOCAL / _name
    assert not _path.is_symlink(), _path
    assert hashlib.sha256(_path.read_bytes()).hexdigest() == _digest, _name
for _path, _digest in (
    (ISSUER, "11537eb8f268769c29d73f6088327087e6ab367f580dda693b2b3c04646f08ce"),
    (REDUCE, "7acd20b9f50e3468ef71d85fa5f9dc0c5262365265029f6f2922c05d5fe415f0"),
):
    assert not _path.is_symlink(), _path
    assert hashlib.sha256(_path.read_bytes()).hexdigest() == _digest, _path

CLIENT = runpy.run_path(str(LOCAL / "client.py"))
M = CLIENT["m"]
METRICS = runpy.run_path(str(ISSUER))["Metrics"]
CLIENT_GLOBALS = CLIENT["Protocol"].decode.__globals__
assert CLIENT_GLOBALS["now"] is CLIENT["now"]

MODEL = "deepseek-v4.1-flash-1214"
POSITIONS = 131072
RESERVE = 8192
NS = 10**9
PROMPT_SENTINEL = "synthetic-placeholder-key-not-a-credential"
ADMIN_SENTINEL = "synthetic-admin-placeholder-not-a-credential"
SYNTHETIC_KEY = "hm1_" + "0" * 64

CASES: list[dict] = []


def record(name: str, expected, observed, ok: bool, detail: str | None = None) -> None:
    CASES.append(
        {
            "name": name,
            "expected": expected,
            "observed": observed,
            "status": "PASS" if ok else "FAIL",
            "detail": detail,
        }
    )


def check_case(name: str, expected, observed, ok: bool, detail: str | None = None) -> None:
    record(name, expected, observed, ok, detail)
    if not ok:
        raise AssertionError(f"{name}: expected {expected!r}, observed {observed!r} {detail or ''}")


def attempt(fn, *args, **kwargs):
    try:
        return {"raised": False, "value": fn(*args, **kwargs), "error": None}
    except Exception as exc:  # noqa: BLE001 - witness records exact rejection class
        return {
            "raised": True,
            "value": None,
            "is_value_error": isinstance(exc, ValueError),
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }


def h_json(value) -> bytes:
    # Field and value shape of H wire.rs writers. Key order and byte escaping are
    # not asserted; meter parses JSON, never raw key order.
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sse_json(value) -> bytes:
    return b"data: " + h_json(value) + b"\n\n"


def chunk_meta(*, ident="chatcmpl-0123456789abcdef01234567", created=1700000000, model=MODEL):
    return {"id": ident, "created": created, "model": model, "object": "chat.completion.chunk"}


def role_frame(*, include_usage=True, ident=None, created=None, model=MODEL) -> bytes:
    row = chunk_meta(**(dict() if ident is None and created is None else {
        k: v for k, v in (("ident", ident), ("created", created)) if v is not None
    }), model=model)
    row["choices"] = [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]
    if include_usage:
        row["usage"] = None
    return sse_json(row)


def delta_frame(kind: str, text: str, *, include_usage=True, ident=None, created=None, model=MODEL) -> bytes:
    # kind is reasoning_content, content, or tool_calls delta object
    row = chunk_meta(**(dict() if ident is None and created is None else {
        k: v for k, v in (("ident", ident), ("created", created)) if v is not None
    }), model=model)
    if kind in ("reasoning_content", "content"):
        row["choices"] = [{"index": 0, "delta": {kind: text}, "finish_reason": None}]
    else:
        row["choices"] = [{"index": 0, "delta": text, "finish_reason": None}]
    if include_usage:
        row["usage"] = None
    return sse_json(row)


def tool_start_frame(index: int, ident: str, name: str, *, include_usage=True, model=MODEL) -> bytes:
    delta = {"tool_calls": [{
        "index": index,
        "id": ident,
        "type": "function",
        "function": {"name": name, "arguments": ""},
    }]}
    return delta_frame("tool_calls", delta, include_usage=include_usage, model=model)


def tool_args_frame(index: int, args: str, *, include_usage=True, model=MODEL) -> bytes:
    delta = {"tool_calls": [{"index": index, "function": {"arguments": args}}]}
    return delta_frame("tool_calls", delta, include_usage=include_usage, model=model)


def finish_frame(reason: str, *, include_usage=True, model=MODEL) -> bytes:
    row = chunk_meta(model=model)
    row["choices"] = [{"index": 0, "delta": {}, "finish_reason": reason}]
    if include_usage:
        row["usage"] = None
    return sse_json(row)


def usage_frame(*, prompt, completion, cached=0, reasoning=0, model=MODEL) -> bytes:
    row = chunk_meta(model=model)
    row["choices"] = []
    row["usage"] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": min(cached, prompt)},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    }
    return sse_json(row)


DONE = b"data: [DONE]\n\n"
KEEPALIVE = b": keepalive\n\n"


def wire_frame(frame: bytes) -> bytes:
    # client.decode splits on \n\n and passes frame bytes without the delimiter
    return frame[:-2] if frame.endswith(b"\n\n") else frame


def error_frame(message: str, kind: str, code: int) -> bytes:
    return sse_json({"error": {"message": message, "type": kind, "code": code}})


def h_frames(
    *,
    include_usage=True,
    content=(),
    reasoning=(),
    tools=(),
    finish_reason="stop",
    prompt=POSITIONS,
    completion=2,
    cached=0,
    reasoning_tokens=0,
    model=MODEL,
):
    frames = [role_frame(include_usage=include_usage, model=model)]
    for text in reasoning:
        if text:
            frames.append(delta_frame("reasoning_content", text, include_usage=include_usage, model=model))
    for text in content:
        if text:
            frames.append(delta_frame("content", text, include_usage=include_usage, model=model))
    for event in tools:
        if event[0] == "start":
            _, index, call_id, name = event
            frames.append(tool_start_frame(index, call_id, name, include_usage=include_usage, model=model))
        elif event[0] == "args":
            _, index, args = event
            frames.append(tool_args_frame(index, args, include_usage=include_usage, model=model))
        else:
            raise ValueError(event)
    frames.append(finish_frame(finish_reason, include_usage=include_usage, model=model))
    if include_usage:
        frames.append(usage_frame(
            prompt=prompt, completion=completion, cached=cached,
            reasoning=reasoning_tokens, model=model,
        ))
    frames.append(DONE)
    return frames


def h_snapshot(
    *,
    uid=7,
    model=MODEL,
    prompt=POSITIONS,
    completion=1,
    ttft_ms=1,
    elapsed_ms=1,
    decode_ns=None,
    cached=0,
    request=True,
    prefix_lookup=True,
) -> str:
    metrics = METRICS()
    if request:
        if prefix_lookup:
            metrics.record_prefix_lookup(-1, False, 0)
        decode_x = None
        if completion > 1 and decode_ns is not None and decode_ns > 0:
            decode_x = (completion - 1) * 10**12 // decode_ns
        tps_x = completion * 1_000_000 // elapsed_ms
        metrics.record(
            user_id=uid,
            model=model,
            input_tokens=prompt,
            output_tokens=completion,
            ttft_ms=ttft_ms,
            tps_x1000=tps_x,
            decode_x1000=decode_x,
            cache_hit_tokens=cached,
            armor_opt_out=False,
        )
    return metrics.render()


EMPTY_SNAPSHOT = h_snapshot(request=False)
PARSE = M["metrics"]


class FakeClock:
    def __init__(self, t: int):
        self.t = t

    def now(self) -> int:
        return self.t


class FakeJSONResponse:
    def __init__(self, payload: bytes, status: int = 200):
        self.payload = payload
        self.pos = 0
        self.status = status
        self.length = len(payload)
        self.chunked = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = len(self.payload) - self.pos
        out = self.payload[self.pos:self.pos + n]
        self.pos += len(out)
        self.length = len(self.payload) - self.pos
        return out


class FakeStreamResponse:
    def __init__(self, clock: FakeClock, chunks):
        self.clock = clock
        self.chunks = list(chunks)
        self.pos = 0
        self.status = 200
        self.length = None
        self.chunked = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read1(self, n: int) -> bytes:
        if self.pos >= len(self.chunks):
            return b""
        when, data = self.chunks[self.pos]
        self.pos += 1
        if len(data) > n:
            raise AssertionError("scripted read longer than read1 limit")
        self.clock.t = when
        return data


class FakeHAPI:
    """In-memory transport stub for actual client.py Protocol methods."""

    def __init__(self, scenario: dict, clock: FakeClock):
        self.scenario = scenario
        self.clock = clock
        self.completed_request = False
        self.calls: list[tuple[str, bytes | None]] = []

    def send_one(self, route, expect, mime, auth=None, data=None):
        self.calls.append((route, data))
        scenario = self.scenario
        if route == "/health":
            status, actual_mime, payload = 200, "application/json", h_json({"status": "ok"})
        elif route == "/ready":
            status = scenario.get("ready_http", 200)
            actual_mime = "application/json"
            payload = h_json(scenario["ready_payload"])
        elif route == "/admin/keys":
            status, actual_mime = 201, "application/json"
            payload = h_json({
                "id": 5,
                "user_id": 7,
                "armor_default": True,
                "admin": False,
                "raw_key": SYNTHETIC_KEY,
            })
        elif route == "/metrics":
            status, actual_mime = 200, "text/plain"
            body_text = scenario["after"] if self.completed_request else scenario["before"]
            payload = body_text.encode("utf-8")
        elif route == "/admin/keys/5/revoke":
            status, actual_mime, payload = 200, "application/json", h_json({"revoked": 5})
        elif route == "/v1/chat/completions":
            if scenario.get("completion_http", 200) != 200:
                status = scenario["completion_http"]
                raise ValueError("unexpected status " + str(status))
            if expect != 200 or mime != "text/event-stream":
                raise ValueError("unexpected completion expectations")
            headers_time, chunks = scenario["handler"](data)
            self.clock.t = headers_time
            self.completed_request = True
            return FakeStreamResponse(self.clock, chunks)
        else:
            raise ValueError("unexpected route " + route)
        if status != expect:
            raise ValueError("unexpected status " + str(status))
        if actual_mime != mime:
            raise ValueError("unexpected mime " + actual_mime)
        return FakeJSONResponse(payload, status)

    def bind(self, api) -> None:
        api.send_one = self.send_one
        api.guard = lambda: None


def make_api(scenario: dict, start_time: int) -> tuple[FakeHAPI, object, FakeClock]:
    clock = FakeClock(start_time)
    CLIENT_GLOBALS["now"] = clock.now
    api = object.__new__(CLIENT["Protocol"])
    fake = FakeHAPI(scenario, clock)
    fake.bind(api)
    return fake, api, clock


def solo_body(*, include_usage=True, model=MODEL) -> bytes:
    body = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": include_usage},
        "temperature": 0,
        "thinking_mode": "chat",
    }
    return json.dumps(body, separators=(",", ":")).encode("utf-8")


def timing_scenario(
    *,
    completion=2,
    content=("a",),
    reasoning=(),
    tools=(),
    finish_reason="stop",
    cached=0,
    reasoning_tokens=0,
    prompt=POSITIONS,
    include_usage=True,
    model=MODEL,
    uid=7,
    ttft_ns=2_000_000_000,
    decode_ns=20_000_000,
    post_ns=1_000_000,
    t0=1_000_000_000,
    req_delay_ns=2_000_000,
    net_delay_ns=200_000,
    eof_delay_ns=50_000,
    coalesce_final=True,
    keepalive_before_first=False,
    body=None,
):
    handler_start = t0 + req_delay_ns
    first_emit = handler_start + ttft_ns
    last_emit = first_emit + decode_ns
    finish_abs = last_emit + post_ns
    elapsed_actual_ns = finish_abs - handler_start
    ttft_ms = max(1, ttft_ns // 1_000_000)
    elapsed_ms = max(1, elapsed_actual_ns // 1_000_000)
    headers_abs = handler_start + max(1, min(500_000, max(1, ttft_ns // 2)))
    role_read = headers_abs + max(1, min(100_000, max(1, ttft_ns // 4)))

    frames = h_frames(
        include_usage=include_usage,
        content=content,
        reasoning=reasoning,
        tools=tools,
        finish_reason=finish_reason,
        prompt=prompt,
        completion=completion,
        cached=cached,
        reasoning_tokens=reasoning_tokens,
        model=model,
    )
    # Split frame list into role, live deltas, and finalize queue.
    role = frames[0]
    if include_usage:
        usage_idx = len(frames) - 2
        done_idx = len(frames) - 1
    else:
        usage_idx = None
        done_idx = len(frames) - 1
    finish_idx = done_idx - (1 if include_usage else 0) - 0
    # finish is immediately before usage (or DONE when usage omitted)
    finish_idx = (usage_idx - 1) if include_usage else done_idx - 1
    tool_count = sum(1 for e in tools if e[0] in ("start", "args"))
    live_delta_frames = frames[1:finish_idx - tool_count]
    tool_frames = frames[finish_idx - tool_count:finish_idx]
    finish_f = frames[finish_idx]
    usage_f = frames[usage_idx] if include_usage else None
    done_f = frames[done_idx]

    chunks = []
    chunks.append((role_read, role))
    if keepalive_before_first:
        chunks.append((role_read + 50_000, KEEPALIVE))
    k = len(live_delta_frames)
    if k:
        start_delivery = first_emit + net_delay_ns
        end_delivery = last_emit + net_delay_ns if decode_ns > 0 else start_delivery
        if k == 1:
            delta_times = [start_delivery]
        else:
            delta_times = [
                start_delivery + (end_delivery - start_delivery) * i // (k - 1)
                for i in range(k)
            ]
        for frame, when in zip(live_delta_frames, delta_times):
            chunks.append((when, frame))
    finalize_read = finish_abs + net_delay_ns
    if tool_count:
        # H flushes pending tool events in finalize before finish.
        tool_bytes = b"".join(tool_frames)
    else:
        tool_bytes = b""
    final_parts = [p for p in (tool_bytes, finish_f, usage_f, done_f) if p]
    if coalesce_final:
        chunks.append((finalize_read, b"".join(final_parts)))
    else:
        when = finalize_read
        for part in final_parts:
            chunks.append((when, part))
            when += 1_000
    eof_time = chunks[-1][0] + eof_delay_ns
    chunks.append((eof_time, b""))
    # Chunks must be time-monotonic for the fake clock.
    for (a, _), (b, _) in zip(chunks, chunks[1:]):
        assert b >= a, (a, b)
    after = h_snapshot(
        uid=uid,
        model=model,
        prompt=prompt,
        completion=completion,
        ttft_ms=ttft_ms,
        elapsed_ms=elapsed_ms,
        decode_ns=decode_ns if (completion > 1 and decode_ns > 0) else None,
        cached=cached,
    )
    if body is None:
        body = solo_body(include_usage=include_usage, model=model)
    return {
        "t0": t0,
        "headers_time": headers_abs,
        "chunks": chunks,
        "before": EMPTY_SNAPSHOT,
        "after": after,
        "ready_payload": {"status": "ready", "backend": True, "armor": True, "audio": True},
        "handler": lambda _data: (headers_abs, chunks),
        "body": body,
        "true": {
            "ttft_ns": ttft_ns,
            "decode_ns": decode_ns,
            "elapsed_ns": elapsed_actual_ns,
            "ttft_ms": ttft_ms,
            "elapsed_ms": elapsed_ms,
            "decode_x1000": ((completion - 1) * 10**12 // decode_ns)
            if completion > 1 and decode_ns > 0 else None,
            "tokens_per_second_x1000": completion * 1_000_000 // elapsed_ms,
        },
        "prompt": prompt,
        "completion": completion,
        "model": model,
        "finish_reason": finish_reason,
        "include_usage": include_usage,
    }


def run_solo(scenario: dict, body: bytes | None = None):
    fake, api, clock = make_api(scenario, scenario["t0"])
    result = api.solo(ADMIN_SENTINEL, scenario["body"] if body is None else body)
    return {"result": result, "fake": fake, "clock": clock}


def run_decode(scenario: dict, body: bytes | None = None, start_time: int | None = None):
    start = scenario["t0"] if start_time is None else start_time
    fake, api, clock = make_api(scenario, start)
    body = scenario["body"] if body is None else body
    return {"stream": api.decode(body, PROMPT_SENTINEL), "fake": fake, "clock": clock}


def compact_result(result: dict) -> dict:
    client = result["client"]
    return {
        "output": result["output"],
        "input": result["input"],
        "finish": client["finish"],
        "producer_ttft_ns_bounds": result["producer_ttft_ns_bounds"],
        "decode_ns_bounds": result["decode_ns_bounds"],
        "total_producer_ms_bounds": result["total_producer_ms_bounds"],
        "total_producer_ns_bounds": result["total_producer_ns_bounds"],
        "screen_rate_milli_floor": result["screen_rate_milli_floor"],
        "rate_withheld": result["rate_withheld"],
        "post_first_commits": result["post_first_commits"],
        "client": {
            "headers_ns": client["headers_ns"],
            "done_ns": client["done_ns"],
            "eof_ns": client["eof_ns"],
            "keepalives": client["keepalives"],
            "channels": {
                k: {
                    "first_ns": v["first_ns"],
                    "last_ns": v["last_ns"],
                    "events": v["events"],
                    "gaps": v["gaps"],
                }
                for k, v in client["channels"].items()
            },
            "validated_action_complete_ns": client["validated_action_complete_ns"],
        },
    }


def contain(bounds, value) -> bool:
    return bounds[0] <= value <= bounds[1]


def main() -> int:
    # ------------------------------------------------------------------
    # A. Exact H frame shape checks
    # ------------------------------------------------------------------
    inc_role = json.loads(role_frame(include_usage=True)[6:-2])
    noinc_role = json.loads(role_frame(include_usage=False)[6:-2])
    check_case(
        "h_shape_role_include_usage_key",
        {"include_usage_has_usage_key": True, "no_include_usage_has_usage_key": False},
        {"include_usage_has_usage_key": "usage" in inc_role, "no_include_usage_has_usage_key": "usage" in noinc_role},
        ("usage" in inc_role) and ("usage" not in noinc_role) and inc_role["usage"] is None,
    )
    inc_content = json.loads(delta_frame("content", "x", include_usage=True)[6:-2])
    noinc_content = json.loads(delta_frame("content", "x", include_usage=False)[6:-2])
    check_case(
        "h_shape_delta_usage_key",
        {"with_include_usage_keys": ["choices", "created", "id", "model", "object", "usage"], "without": ["choices", "created", "id", "model", "object"]},
        {"with_include_usage_keys": sorted(inc_content), "without": sorted(noinc_content)},
        "usage" in inc_content and inc_content["usage"] is None and "usage" not in noinc_content,
    )
    use = json.loads(usage_frame(prompt=10, completion=3, cached=12, reasoning=1)[6:-2])
    check_case(
        "h_shape_usage_frame_clamped_fields",
        {"choices": [], "total_tokens": 13, "cached_tokens": 10, "reasoning_tokens": 1},
        {"choices": use["choices"], "total_tokens": use["usage"]["total_tokens"],
         "cached_tokens": use["usage"]["prompt_tokens_details"]["cached_tokens"],
         "reasoning_tokens": use["usage"]["completion_tokens_details"]["reasoning_tokens"]},
        use["choices"] == [] and use["usage"]["total_tokens"] == 13
        and use["usage"]["prompt_tokens_details"]["cached_tokens"] == 10
        and use["usage"]["completion_tokens_details"]["reasoning_tokens"] == 1,
    )
    fin = json.loads(finish_frame("stop")[6:-2])
    check_case(
        "h_shape_finish_frame",
        {"delta": {}, "finish_reason": "stop", "usage": None, "len_choices": 1},
        {"delta": fin["choices"][0]["delta"], "finish_reason": fin["choices"][0]["finish_reason"],
         "usage": fin.get("usage"), "len_choices": len(fin["choices"])},
        fin["choices"][0]["delta"] == {} and fin["choices"][0]["finish_reason"] == "stop"
        and fin["usage"] is None and len(fin["choices"]) == 1,
    )
    err = json.loads(error_frame("model request cancelled", "server_error", 500)[6:-2])
    check_case(
        "h_shape_error_frame",
        {"error_keys": ["code", "message", "type"], "code": 500, "type": "server_error"},
        {"error_keys": sorted(err["error"]), "code": err["error"]["code"], "type": err["error"]["type"]},
        sorted(err["error"]) == ["code", "message", "type"] and err["error"]["code"] == 500
        and err["error"]["type"] == "server_error",
    )
    check_case(
        "h_shape_sse_delimiters",
        {"sse_prefix": "data: ", "sse_suffix": "\n\n", "done": "data: [DONE]\n\n", "keepalive": ": keepalive\n\n"},
        {"sse_prefix": role_frame(include_usage=True)[:6].decode(), "sse_suffix": role_frame(include_usage=True)[-2:].decode(),
         "done": DONE.decode(), "keepalive": KEEPALIVE.decode()},
        role_frame(include_usage=True)[:6] == b"data: " and role_frame(include_usage=True)[-2:] == b"\n\n"
        and DONE == b"data: [DONE]\n\n" and KEEPALIVE == b": keepalive\n\n",
    )

    # ------------------------------------------------------------------
    # B. Original meter controls in local scratch (no sockets)
    # ------------------------------------------------------------------
    def run_original_test_meter():
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(LOCAL / "test_meter.py"), run_name="__main__")
        return out.getvalue().strip()

    original = attempt(run_original_test_meter)
    check_case(
        "original_test_meter_controls",
        {"raised": False, "stdout_tail": "timing gates pass"},
        {"raised": original["raised"], "stdout": original["value"], "error": original["error"]},
        (not original["raised"]) and "meter pass" in original["value"] and "timing gates pass" in original["value"],
    )

    # ------------------------------------------------------------------
    # C. Exact H valid solo cases, bounds, rate withholding
    # ------------------------------------------------------------------
    # C1: non-thinking greedy stop, n=401 (400 non-EOS tokens + EOS), 20ms decode, 2s ttft
    sc = timing_scenario(completion=401, content=("tok",) * 400, finish_reason="stop",
                         ttft_ns=2_000_000_000, decode_ns=20_000_000)
    got = run_solo(sc)
    r = got["result"]
    t = sc["true"]
    ok = (
        r["output"] == 401
        and r["client"]["finish"] == "stop"
        and r["client"]["channels"]["visible"]["events"] == 400
        and contain(r["producer_ttft_ns_bounds"], t["ttft_ns"])
        and contain(r["decode_ns_bounds"], t["decode_ns"])
        and contain(r["total_producer_ms_bounds"], t["elapsed_ms"])
        and contain(r["total_producer_ns_bounds"], t["elapsed_ns"])
        and r["screen_rate_milli_floor"] is None
        and "short_interval" in r["rate_withheld"]
    )
    check_case(
        "h_valid_n401_stop_bounds",
        {"accepted": True, "output": 401, "visible_events": 400,
         "contains_true_intervals": True, "rate_withheld": ["short_interval"]},
        compact_result(r),
        ok,
    )

    # C2: short stop n=2 (EOS last: one visible chunk), 20ms decode
    sc = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                         ttft_ns=2_000_000_000, decode_ns=20_000_000)
    got = run_solo(sc)
    r = got["result"]
    t = sc["true"]
    check_case(
        "h_valid_short_n2_stop",
        {"accepted": True, "output": 2, "rate_withheld_has_short": "short_interval",
         "bounds_contain_true": True},
        compact_result(r),
        r["output"] == 2
        and contain(r["decode_ns_bounds"], 20_000_000)
        and contain(r["producer_ttft_ns_bounds"], t["ttft_ns"])
        and contain(r["total_producer_ns_bounds"], t["elapsed_ns"])
        and r["screen_rate_milli_floor"] is None
        and "short_interval" in r["rate_withheld"],
    )

    # C3: short stop n=2, 11s decode qualifies screen rate
    sc = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                         ttft_ns=2_000_000_000, decode_ns=11_000_000_000)
    got = run_solo(sc)
    r = got["result"]
    check_case(
        "h_valid_n2_11s_screen_rate",
        {"accepted": True, "screen_rate_milli_floor": 90, "rate_withheld": [],
         "decode_bounds_contain_11s": True},
        compact_result(r),
        r["screen_rate_milli_floor"] == 90
        and r["rate_withheld"] == []
        and contain(r["decode_ns_bounds"], 11_000_000_000),
    )

    # C4: burst < 1ms decode n=2, 101ns -> short_interval + possible_burst
    sc = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                         ttft_ns=2_000_000_000, decode_ns=101)
    got = run_solo(sc)
    r = got["result"]
    check_case(
        "h_valid_burst_101ns_withheld",
        {"accepted": True, "rate_withheld_has": ["short_interval", "possible_burst"]},
        compact_result(r),
        r["screen_rate_milli_floor"] is None
        and "short_interval" in r["rate_withheld"]
        and "possible_burst" in r["rate_withheld"],
    )

    # C5: coarse quantization: n=2, d=101*NS (101s)
    sc = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                         ttft_ns=2_000_000_000, decode_ns=101 * NS)
    got = run_solo(sc)
    r = got["result"]
    check_case(
        "h_valid_coarse_quantization_withheld",
        {"accepted": True, "rate_withheld_has": "coarse_quantization"},
        compact_result(r),
        r["screen_rate_milli_floor"] is None and "coarse_quantization" in r["rate_withheld"],
    )

    # C6: length n=8192 is the only accepted length finish (reserve)
    sc = timing_scenario(completion=8192, content=("x",) * 8192, finish_reason="length",
                         ttft_ns=2_000_000_000, decode_ns=5_000_000_000)
    got = run_solo(sc)
    r = got["result"]
    check_case(
        "h_valid_length_n8192_reserve",
        {"accepted": True, "output": 8192, "finish": "length"},
        {"output": r["output"], "finish": r["client"]["finish"],
         "decode_bounds": r["decode_ns_bounds"], "withheld": r["rate_withheld"]},
        r["output"] == 8192 and r["client"]["finish"] == "length"
        and contain(r["decode_ns_bounds"], 5_000_000_000),
    )

    # C7: byte-by-byte fragmentation accepted
    sc = timing_scenario(completion=3, content=("Aλ", "BC"), finish_reason="stop",
                         ttft_ns=2_000_000_000, decode_ns=20_000_000)
    pieces = []
    for when, data in sc["chunks"]:
        if not data:
            pieces.append((when, b""))
            continue
        for i in range(len(data)):
            pieces.append((when, data[i:i + 1]))
    sc_byte = dict(sc)
    sc_byte["chunks"] = pieces
    sc_byte["handler"] = lambda _data: (sc_byte["headers_time"], sc_byte["chunks"])
    got_byte = run_solo(sc_byte)
    rb = got_byte["result"]
    check_case(
        "h_valid_byte_fragmented_stream",
        {"accepted": True, "output": 3, "finish": "stop", "synthetic_channel_sha256_present": True},
        {"output": rb["output"], "finish": rb["client"]["finish"], "withheld": rb["rate_withheld"],
         "sha": rb["client"]["synthetic_channel_sha256"]},
        rb["output"] == 3 and rb["client"]["finish"] == "stop"
        and contain(rb["decode_ns_bounds"], 20_000_000)
        and bool(rb["client"]["synthetic_channel_sha256"]),
        detail="every byte delivered in its own read",
    )

    # C8: keepalive before first visible accepted
    sc = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                         ttft_ns=2_000_000_000, decode_ns=20_000_000, keepalive_before_first=True)
    got = run_solo(sc)
    r = got["result"]
    check_case(
        "h_valid_keepalive_stream",
        {"accepted": True, "keepalives": 1, "output": 2},
        {"keepalives": r["client"]["keepalives"], "output": r["output"],
         "withheld": r["rate_withheld"]},
        r["client"]["keepalives"] == 1 and r["output"] == 2,
    )

    # C9: reasoning-first thinking-shape control (wire supports reasoning chunks)
    sc = timing_scenario(completion=3, content=("V",), reasoning=("R",), finish_reason="stop",
                         ttft_ns=2_000_000_000, decode_ns=20_000_000)
    got = run_solo(sc)
    r = got["result"]
    obs = compact_result(r)
    check_case(
        "h_reasoning_first_channels",
        {"accepted": True, "reasoning_events": 1, "visible_events": 1,
         "reasoning_first_lt_visible_first": True},
        obs,
        r["client"]["channels"]["reasoning"]["events"] == 1
        and r["client"]["channels"]["visible"]["events"] == 1
        and r["client"]["channels"]["reasoning"]["first_ns"]
        < r["client"]["channels"]["visible"]["first_ns"],
    )

    # C10: tool delta shape, H finalize coalescing
    tool_events = [
        ("start", 0, "call_123_1", "read_dataset"),
        ("args", 0, '{"x":1'),
        ("args", 0, '}'),
    ]
    sc = timing_scenario(completion=5, content=(), tools=tool_events, finish_reason="tool_calls",
                         ttft_ns=2_000_000_000, decode_ns=20_000_000)
    got = run_solo(sc)
    r = got["result"]
    obs = compact_result(r)
    va = r["client"]["channels"]["validated_action"]
    check_case(
        "h_tool_delta_coalesced_finalize",
        {"accepted": True, "finish": "tool_calls", "validated_action_events": 1,
         "action_complete_equals_first_due_to_coalescing": True,
         "visible_events_absent": True},
        {**obs, "validated_arguments_events": r["client"]["channels"].get("validated_arguments", {}).get("events")},
        r["client"]["finish"] == "tool_calls"
        and va["events"] == 1
        and "visible" not in r["client"]["channels"]
        and r["client"]["validated_action_complete_ns"] == va["first_ns"],
        detail="H queues tool events, finish, usage, DONE in one finalize flush",
    )

    # C11: H finalize coalescing default already in C1; split final frames
    sc = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                         ttft_ns=2_000_000_000, decode_ns=20_000_000, coalesce_final=False)
    got = run_solo(sc)
    r = got["result"]
    check_case(
        "h_valid_split_final_frames",
        {"accepted": True, "output": 2, "done_ns_gt_headers_ns": True},
        compact_result(r),
        r["output"] == 2 and r["client"]["done_ns"] > r["client"]["headers_ns"]
        and contain(r["decode_ns_bounds"], 20_000_000),
    )

    # ------------------------------------------------------------------
    # I2. Ported client transport/metric controls (original test_client overlap/status)
    # ------------------------------------------------------------------
    sc_overlap = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                                 ttft_ns=2_000_000_000, decode_ns=20_000_000)
    # before snapshot already has one prefix lookup (overlap mode in test_client)
    before_m = METRICS()
    before_m.record_prefix_lookup(-1, False, 0)
    sc_overlap = dict(sc_overlap)
    sc_overlap["before"] = before_m.render()
    res = attempt(run_solo, sc_overlap)
    check_case(
        "client_overlap_before_prefix_lookup_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
    )
    sc_status = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                                ttft_ns=2_000_000_000, decode_ns=20_000_000)
    sc_status = dict(sc_status)
    sc_status["completion_http"] = 500
    res = attempt(run_solo, sc_status)
    check_case(
        "client_completion_status_500_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
    )

    # ------------------------------------------------------------------
    # D. Exact H short/edge cases versus the meter (protocol limits)
    # ------------------------------------------------------------------
    # D1: include_usage false from exact H is rejected on first role chunk
    sc_no = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                            ttft_ns=2_000_000_000, decode_ns=20_000_000,
                            include_usage=False, body=b"{}")
    got_no = attempt(run_solo, sc_no, b"{}")
    check_case(
        "h_no_include_usage_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": got_no["raised"], "error": got_no["error"]},
        got_no["raised"] and got_no["error"]["type"] == "ValueError",
    )

    # D2: same frames with include_usage requested pass with body {} vs field
    sc_yes = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                             ttft_ns=2_000_000_000, decode_ns=20_000_000,
                             include_usage=True, body=solo_body(include_usage=True))
    got_yes = attempt(run_solo, sc_yes, sc_yes["body"])
    check_case(
        "h_include_usage_request_field_sufficient",
        {"raised": False, "output": 2},
        {"raised": got_yes["raised"], "output": got_yes["value"]["result"]["output"] if not got_yes["raised"] else None,
         "error": got_yes["error"]},
        (not got_yes["raised"]) and got_yes["value"]["result"]["output"] == 2,
    )

    # D3: short length finish n=2 rejected (meter requires length n == reserve)
    sc_len2 = timing_scenario(completion=2, content=("a", "b"), finish_reason="length",
                              ttft_ns=2_000_000_000, decode_ns=20_000_000)
    got_len2 = attempt(run_solo, sc_len2)
    check_case(
        "h_short_length_n2_rejected_by_reserve_rule",
        {"raised": True, "error_type": "ValueError", "reason": "finish length requires n==8192"},
        {"raised": got_len2["raised"], "error": got_len2["error"]},
        got_len2["raised"] and got_len2["error"]["type"] == "ValueError",
    )

    # D4: single visible token length n=1 rejected (1 < n required)
    sc_len1 = timing_scenario(completion=1, content=("x",), finish_reason="length",
                              ttft_ns=2_000_000_000, decode_ns=0)
    got_len1 = attempt(run_solo, sc_len1)
    check_case(
        "h_single_token_length_n1_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": got_len1["raised"], "error": got_len1["error"]},
        got_len1["raised"] and got_len1["error"]["type"] == "ValueError",
    )

    # D5: EOS-first / zero raw content (usage clamped to 1, no visible channel): rejected
    sc_zero = timing_scenario(completion=1, content=(), finish_reason="stop",
                              ttft_ns=2_000_000_000, decode_ns=0)
    got_zero = attempt(run_solo, sc_zero)
    check_case(
        "h_zero_raw_tokens_clamped_stop_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": got_zero["raised"], "error": got_zero["error"]},
        got_zero["raised"] and got_zero["error"]["type"] == "ValueError",
        detail="no visible/validated_action channel and no decode sample",
    )

    # D6: cached tokens > 0 rejected
    sc_cached = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                                ttft_ns=2_000_000_000, decode_ns=20_000_000, cached=1)
    got_cached = attempt(run_solo, sc_cached)
    check_case(
        "h_cached_tokens_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": got_cached["raised"], "error": got_cached["error"]},
        got_cached["raised"] and got_cached["error"]["type"] == "ValueError",
    )

    # D7: prompt != 131072 rejected by default client.solo positions
    sc_prompt = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                                prompt=131071, ttft_ns=2_000_000_000, decode_ns=20_000_000)
    got_prompt = attempt(run_solo, sc_prompt)
    check_case(
        "h_short_prompt_131071_rejected_default_positions",
        {"raised": True, "error_type": "ValueError"},
        {"raised": got_prompt["raised"], "error": got_prompt["error"]},
        got_prompt["raised"] and got_prompt["error"]["type"] == "ValueError",
    )

    # D7b: single(positions=131071) parameterized accepts same stream
    sc_prompt_direct = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                                       prompt=131071, ttft_ns=2_000_000_000, decode_ns=20_000_000)
    dec = run_decode(sc_prompt_direct, sc_prompt_direct["body"])
    before = PARSE(sc_prompt_direct["before"])
    after = PARSE(sc_prompt_direct["after"])
    res_param = attempt(M["single"], before, after, dec["stream"], 7, positions=131071)
    check_case(
        "single_parameter_positions_131071_accepts",
        {"raised": False, "output": 2},
        {"raised": res_param["raised"], "error": res_param["error"],
         "output": res_param["value"]["output"] if not res_param["raised"] else None},
        (not res_param["raised"]) and res_param["value"]["output"] == 2,
    )

    # D8: wrong request model echoed by H rejected (meter requires fixed model)
    sc_model = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                               ttft_ns=2_000_000_000, decode_ns=20_000_000, model="other-model",
                               body=solo_body(include_usage=True, model="other-model"))
    got_model = attempt(run_solo, sc_model)
    check_case(
        "h_wrong_model_string_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": got_model["raised"], "error": got_model["error"]},
        got_model["raised"] and got_model["error"]["type"] == "ValueError",
    )

    # D9: chunk id/created changes mid-stream rejected
    def stream_from_frames(frames, *, start=1_000_000, opened=1_000_002):
        s = M["Stream"](start)
        s.opened(opened)
        t = opened + 1
        for f in frames:
            s.frame(wire_frame(f), t)
            t += 1
        return s

    # insert mismatched frame before finish
    mismatched_id = sse_json({**json.loads(delta_frame("content", "b")[6:-2]), "id": "chatcmpl-other"})
    bad_id_seq = [role_frame(include_usage=True), delta_frame("content", "a"), mismatched_id,
                  finish_frame("stop"), usage_frame(prompt=POSITIONS, completion=2), DONE]
    res = attempt(lambda: stream_from_frames(bad_id_seq))
    check_case(
        "protocol_id_change_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
    )
    mismatched_created = sse_json({**json.loads(delta_frame("content", "b")[6:-2]), "created": 1700000001})
    bad_created_seq = [role_frame(include_usage=True), delta_frame("content", "a"), mismatched_created,
                       finish_frame("stop"), usage_frame(prompt=POSITIONS, completion=2), DONE]
    res = attempt(lambda: stream_from_frames(bad_created_seq))
    check_case(
        "protocol_created_change_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
    )
    bad_model_seq = [role_frame(include_usage=True), delta_frame("content", "a"),
                     sse_json({**json.loads(delta_frame("content", "b")[6:-2]), "model": "other"}),
                     finish_frame("stop"), usage_frame(prompt=POSITIONS, completion=2), DONE]
    res = attempt(lambda: stream_from_frames(bad_model_seq))
    check_case(
        "protocol_model_change_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
    )

    # missing/duplicate/early usage, keepalive after finish, frames after DONE
    invalid_frame_seqs = {
        "missing_usage_before_done": [role_frame(include_usage=True), delta_frame("content", "a"), finish_frame("stop"), DONE],
        "duplicate_usage": [role_frame(include_usage=True), delta_frame("content", "a"), finish_frame("stop"),
                            usage_frame(prompt=POSITIONS, completion=2),
                            usage_frame(prompt=POSITIONS, completion=2), DONE],
        "usage_before_finish": [role_frame(include_usage=True), delta_frame("content", "a"),
                                usage_frame(prompt=POSITIONS, completion=2), finish_frame("stop"), DONE],
        "frame_after_done": [role_frame(include_usage=True), delta_frame("content", "a"), finish_frame("stop"),
                             usage_frame(prompt=POSITIONS, completion=2), DONE, DONE],
        "keepalive_after_finish": [role_frame(include_usage=True), delta_frame("content", "a"), finish_frame("stop"),
                                   KEEPALIVE, usage_frame(prompt=POSITIONS, completion=2), DONE],
        "finish_missing_usage_field": [role_frame(include_usage=True), delta_frame("content", "a"),
                                       sse_json({k: v for k, v in json.loads(finish_frame("stop")[6:-2]).items() if k != "usage"}),
                                       usage_frame(prompt=POSITIONS, completion=2), DONE],
        "duplicate_json_key": [role_frame(include_usage=True),
                               b'data: {"id":"x","created":1,"model":"' + MODEL.encode() +
                               b'","object":"chat.completion.chunk","usage":null,"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":null}],"id":"y"}\n\n',
                               finish_frame("stop"), usage_frame(prompt=POSITIONS, completion=2), DONE],
        "nonfinite_json": [role_frame(include_usage=True), b'data: {"id":"x","created":1,"model":"' + MODEL.encode() +
                           b'","object":"chat.completion.chunk","usage":NaN,"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":null}]}\n\n'],
        "bad_utf8_complete_frame": [role_frame(include_usage=True),
                                    b'data: {"id":"x","created":1,"model":"' + MODEL.encode() +
                                    b'","object":"chat.completion.chunk","usage":null,"choices":[{"index":0,"delta":{"content":"\xff"},"finish_reason":null}]}\n\n'],
    }
    for name, seq in invalid_frame_seqs.items():
        res = attempt(lambda seq=seq: stream_from_frames(seq))
        check_case(name, {"raised": True}, {"raised": res["raised"], "error": res["error"]},
                   res["raised"], detail="fail-closed frame control")

    # empty delta non-role with no finish -> rejected (delta length 1 rule)
    empty_delta = sse_json({
        **json.loads(role_frame(include_usage=True)[6:-2]),
        "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
    })
    res = attempt(lambda: stream_from_frames([role_frame(include_usage=True), empty_delta]))
    check_case(
        "empty_delta_without_finish_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
        detail="exact H emits empty delta only on finish chunk; non-finish empty delta rejected",
    )
    # empty content string delta is ignored (no channel event) and accepted if other visible exists
    empty_content = delta_frame("content", "")
    seq = [role_frame(include_usage=True), empty_content, delta_frame("content", "a"), finish_frame("stop"),
           usage_frame(prompt=POSITIONS, completion=2), DONE]
    s = stream_from_frames(seq)
    s.close(10_000_000)
    rep = attempt(s.report)
    check_case(
        "empty_content_delta_ignored_not_channel_event",
        {"raised": False, "visible_events": 1},
        {"raised": rep["raised"],
         "visible_events": rep["value"]["channels"]["visible"]["events"] if not rep["raised"] else None},
        (not rep["raised"]) and rep["value"]["channels"]["visible"]["events"] == 1,
    )

    # ------------------------------------------------------------------
    # E. Interval inversion and rate screening controls
    # ------------------------------------------------------------------
    failures = []
    checked = 0
    for n in (2, 4, 401, 1001):
        for d in (1, 101, 999_999, 1_000_000, 5_000_000, 9_999_800_000,
                  10_000_000_000, 11_000_000_000, 13_000_000_000):
            for tt in (1, 1_999_999, 2_000_000_000):
                ttft_ms = max(1, tt // 1_000_000)
                post = 1_000_000
                elapsed_ns = tt + d + post
                elapsed_ms = max(1, elapsed_ns // 1_000_000)
                frames = [role_frame(include_usage=True), delta_frame("content", "a"), finish_frame("stop"),
                          usage_frame(prompt=POSITIONS, completion=n), DONE]
                start = 1_000_000
                s = M["Stream"](start)
                s.opened(start + 1)
                s.frame(wire_frame(frames[0]), start + 2)
                s.frame(wire_frame(frames[1]), 500_000_000_000_000)
                s.frame(wire_frame(frames[2]), 900_000_000_000_000)
                s.frame(wire_frame(frames[3]), 900_000_000_000_001)
                s.frame(wire_frame(frames[4]), 900_000_000_000_002)
                s.close(900_000_000_000_003)
                before = PARSE(EMPTY_SNAPSHOT)
                after_text = h_snapshot(prompt=POSITIONS, completion=n, ttft_ms=ttft_ms,
                                        elapsed_ms=elapsed_ms, decode_ns=d)
                after = PARSE(after_text)
                res = attempt(M["single"], before, after, s, 7)
                checked += 1
                if res["raised"]:
                    failures.append((n, d, tt, "raised", res["error"]))
                    continue
                v = res["value"]
                q = ((n - 1) * 10**12) // d
                lo = ((n - 1) * 10**12) // (q + 1) + 1
                hi = ((n - 1) * 10**12) // q
                expected_withheld = []
                if lo < 10**10:
                    expected_withheld.append("short_interval")
                if lo < 10**6:
                    expected_withheld.append("possible_burst")
                if (hi - lo) * 10000 > 500 * lo:
                    expected_withheld.append("coarse_quantization")
                expected_screen = None if expected_withheld else q
                if not (v["decode_ns_bounds"] == [lo, hi]
                        and contain(v["producer_ttft_ns_bounds"], tt)
                        and contain(v["total_producer_ns_bounds"], elapsed_ns)
                        and v["rate_withheld"] == expected_withheld
                        and v["screen_rate_milli_floor"] == expected_screen
                        and v["post_first_commits"] == n - 1):
                    failures.append((n, d, tt, "mismatch", {
                        "decode": v["decode_ns_bounds"], "expected_decode": [lo, hi],
                        "withheld": v["rate_withheld"], "expected_withheld": expected_withheld,
                        "screen": v["screen_rate_milli_floor"], "expected_screen": expected_screen,
                        "ttft_bounds": v["producer_ttft_ns_bounds"],
                        "total_bounds": v["total_producer_ns_bounds"],
                    }))
    check_case(
        "interval_inversion_and_rate_screen_grid",
        {"checked": checked, "failures": 0},
        {"checked": checked, "failures": len(failures), "first_failures": failures[:3]},
        len(failures) == 0,
    )

    # rate screening threshold cases individually
    def direct_bounded(n, d, tt_ms=1, elapsed_ms=None):
        if elapsed_ms is None:
            elapsed_ms = max(1, tt_ms + d // 1_000_000)
        frames = [role_frame(include_usage=True), delta_frame("content", "a"), finish_frame("stop"),
                  usage_frame(prompt=POSITIONS, completion=n), DONE]
        s = M["Stream"](1_000_000)
        s.opened(1_000_002)
        s.frame(wire_frame(frames[0]), 1_000_003)
        s.frame(wire_frame(frames[1]), 5 * 10**13)
        s.frame(wire_frame(frames[2]), 10**14)
        s.frame(wire_frame(frames[3]), 10**14 + 1)
        s.frame(wire_frame(frames[4]), 10**14 + 2)
        s.close(10**14 + 3)
        after = PARSE(h_snapshot(prompt=POSITIONS, completion=n, ttft_ms=tt_ms,
                                 elapsed_ms=elapsed_ms, decode_ns=d))
        res = attempt(M["single"], PARSE(EMPTY_SNAPSHOT), after, s, 7)
        return res

    for label, args, expect in (
        ("short_interval_withheld", (4, 7, 1), ["short_interval", "possible_burst"]),
        ("burst_boundary_999999_withheld", (4, 999_999, 1), ["short_interval", "possible_burst"]),
        ("at_1ms_still_short", (4, 1_000_000, 1), ["short_interval"]),
        ("at_10s_lower_boundary_still_short", (4, 10_000_000_000, 1), ["short_interval"]),
        ("qualifying_1001_11s", (1001, 11_000_000_000, 1), []),
        ("coarse_quantization_101s", (2, 101 * NS, 1), ["coarse_quantization"]),
    ):
        res = direct_bounded(*args)
        if res["raised"]:
            check_case("rate_" + label, {"raised": False}, res, False)
        else:
            v = res["value"]
            if expect == []:
                ok = v["screen_rate_milli_floor"] is not None and v["rate_withheld"] == []
            else:
                ok = v["screen_rate_milli_floor"] is None and all(x in v["rate_withheld"] for x in expect)
            check_case(
                "rate_" + label,
                {"withheld_contains": expect, "screen_nonnull": expect == []},
                {"withheld": v["rate_withheld"], "screen": v["screen_rate_milli_floor"],
                 "decode_bounds": v["decode_ns_bounds"]},
                ok,
            )

    # ------------------------------------------------------------------
    # F. Client timestamping probes through actual client.decode
    # ------------------------------------------------------------------
    # F1: headers, first body byte/role, first visible field
    t0 = 1_000_000_000
    ms = 1_000_000
    sc = {
        "t0": t0,
        "headers_time": t0 + 5 * ms,
        "chunks": [
            (t0 + 6 * ms, role_frame(include_usage=True)),
            (t0 + 10 * ms, delta_frame("content", "V")),
            (t0 + 12 * ms, finish_frame("stop") + usage_frame(prompt=POSITIONS, completion=2) + DONE),
            (t0 + 13 * ms, b""),
        ],
        "before": EMPTY_SNAPSHOT,
        "after": h_snapshot(prompt=POSITIONS, completion=2, ttft_ms=1, elapsed_ms=1, decode_ns=1_000_000),
        "handler": None,
        "body": solo_body(),
    }
    sc["handler"] = lambda _d, sc=sc: (sc["headers_time"], sc["chunks"])
    dec = run_decode(sc)
    rep = dec["stream"].report()
    obs = {
        "headers_ns": rep["headers_ns"],
        "done_ns": rep["done_ns"],
        "eof_ns": rep["eof_ns"],
        "visible_first_ns": rep["channels"]["visible"]["first_ns"],
        "channels": list(rep["channels"]),
    }
    check_case(
        "timestamp_headers_first_byte_first_visible",
        {"headers_ns": 5 * ms, "visible_first_ns": 10 * ms, "done_ns": 12 * ms,
         "eof_ns": 13 * ms, "channels": ["visible"]},
        obs,
        rep["headers_ns"] == 5 * ms and rep["channels"]["visible"]["first_ns"] == 10 * ms
        and rep["done_ns"] == 12 * ms and rep["eof_ns"] == 13 * ms
        and list(rep["channels"]) == ["visible"],
        detail="role/first body byte at 6ms creates no channel event; first visible frame completed at 10ms",
    )

    # F2: one content frame fragmented across three reads; timestamp is completion read
    frame = delta_frame("content", "AB")
    cut1 = 10
    cut2 = len(frame) - 1
    sc_frag = {
        "t0": t0,
        "headers_time": t0 + 5 * ms,
        "chunks": [
            (t0 + 6 * ms, role_frame(include_usage=True)),
            (t0 + 7 * ms, frame[:cut1]),
            (t0 + 9 * ms, frame[cut1:cut2]),
            (t0 + 11 * ms, frame[cut2:]),
            (t0 + 12 * ms, finish_frame("stop") + usage_frame(prompt=POSITIONS, completion=2) + DONE),
            (t0 + 13 * ms, b""),
        ],
        "before": EMPTY_SNAPSHOT,
        "after": h_snapshot(prompt=POSITIONS, completion=2, ttft_ms=1, elapsed_ms=1, decode_ns=1_000_000),
        "handler": None,
        "body": solo_body(),
    }
    sc_frag["handler"] = lambda _d, sc=sc_frag: (sc["headers_time"], sc["chunks"])
    rep_frag = run_decode(sc_frag)["stream"].report()
    check_case(
        "timestamp_fragmented_frame_completion_read",
        {"visible_first_ns": 11 * ms, "not_first_byte_7ms": True, "not_mid_9ms": True},
        {"visible_first_ns": rep_frag["channels"]["visible"]["first_ns"],
         "headers_ns": rep_frag["headers_ns"], "done_ns": rep_frag["done_ns"]},
        rep_frag["channels"]["visible"]["first_ns"] == 11 * ms,
        detail="first byte of visible frame arrives at 7ms; event stamped when final byte completes frame at 11ms",
    )

    # F3: usage time not stored; DONE time stored
    usage_bytes = usage_frame(prompt=POSITIONS, completion=2)
    sc_usage = {
        "t0": t0,
        "headers_time": t0 + 5 * ms,
        "chunks": [
            (t0 + 6 * ms, role_frame(include_usage=True)),
            (t0 + 8 * ms, delta_frame("content", "V")),
            (t0 + 10 * ms, finish_frame("stop")),
            (t0 + 11 * ms, usage_bytes),
            (t0 + 12 * ms, DONE),
            (t0 + 13 * ms, b""),
        ],
        "before": EMPTY_SNAPSHOT,
        "after": h_snapshot(prompt=POSITIONS, completion=2, ttft_ms=1, elapsed_ms=1, decode_ns=1_000_000),
        "handler": None,
        "body": solo_body(),
    }
    sc_usage["handler"] = lambda _d, sc=sc_usage: (sc["headers_time"], sc["chunks"])
    rep_usage = run_decode(sc_usage)["stream"].report()
    check_case(
        "timestamp_final_usage_not_stored_done_stored",
        {"usage_time_key_absent": True, "done_ns": 12 * ms, "visible_first_ns": 8 * ms},
        {"report_keys": sorted(rep_usage), "done_ns": rep_usage["done_ns"],
         "visible_first_ns": rep_usage["channels"]["visible"]["first_ns"]},
        not any("usage" in k for k in rep_usage)
        and rep_usage["done_ns"] == 12 * ms
        and rep_usage["channels"]["visible"]["first_ns"] == 8 * ms,
    )

    # F4: token burst coalesced into one read: same timestamps, zero gaps, meter accepts if metrics consistent
    burst_t0 = 1_000_000_000
    burst_sc = timing_scenario(completion=4, content=("a", "b", "c"), finish_reason="stop",
                               ttft_ns=2_000_000_000, decode_ns=20_000_000,
                               t0=burst_t0)
    role_bytes = burst_sc["chunks"][0][1]
    all_rest = b"".join(data for _, data in burst_sc["chunks"][1:] if data)
    burst_time = burst_sc["chunks"][-2][0]  # finalize read time
    burst_sc["chunks"] = [
        (burst_time, role_bytes + all_rest),
        (burst_time + 50_000, b""),
    ]
    burst_sc["handler"] = lambda _d, sc=burst_sc: (sc["headers_time"], sc["chunks"])
    got_burst = run_solo(burst_sc)
    rb = got_burst["result"]
    vis = rb["client"]["channels"]["visible"]
    obs = compact_result(rb)
    check_case(
        "timestamp_token_burst_same_time_zero_gap",
        {"accepted": True, "visible_events": 3, "visible_first_eq_last": True,
         "longest_gap_ns": 0, "post_first_commits": 3},
        obs,
        rb["output"] == 4 and vis["events"] == 3 and vis["first_ns"] == vis["last_ns"]
        and vis["gaps"]["longest_ns"] == 0 and rb["post_first_commits"] == 3,
        detail="coalesced read stamps all frames with the same completion time",
    )

    # F5: exact H cancellation/error frame at various points rejected through client.decode
    for name, prefix in (
        ("cancellation_error_only", b""),
        ("cancellation_after_role", role_frame(include_usage=True)),
        ("cancellation_after_delta", role_frame(include_usage=True) + delta_frame("content", "a")),
    ):
        err_bytes = error_frame("model request cancelled", "server_error", 500)
        sc_err = {
            "t0": t0,
            "headers_time": t0 + 5 * ms,
            "chunks": [
                (t0 + 6 * ms, prefix + err_bytes) if prefix else (t0 + 6 * ms, err_bytes),
                (t0 + 7 * ms, b""),
            ],
            "before": EMPTY_SNAPSHOT,
            "after": EMPTY_SNAPSHOT,
            "handler": None,
            "body": solo_body(),
        }
        sc_err["handler"] = lambda _d, sc=sc_err: (sc["headers_time"], sc["chunks"])
        res = attempt(run_decode, sc_err)
        check_case(
            name,
            {"raised": True, "error_type": "ValueError"},
            {"raised": res["raised"], "error": res["error"]},
            res["raised"] and res["error"]["type"] == "ValueError",
        )

    # F6: truncated reads
    base_frames = h_frames(include_usage=True, content=("a",), finish_reason="stop",
                           prompt=POSITIONS, completion=2)
    role_b, content_b, finish_b, usage_b, done_b = base_frames

    def decode_chunks(chunks, after_text=None, headers_time=None):
        sc = {
            "t0": t0,
            "headers_time": headers_time if headers_time is not None else t0 + 5 * ms,
            "chunks": chunks,
            "before": EMPTY_SNAPSHOT,
            "after": after_text or EMPTY_SNAPSHOT,
            "handler": None,
            "body": solo_body(),
        }
        sc["handler"] = lambda _d, sc=sc: (sc["headers_time"], sc["chunks"])
        return attempt(run_decode, sc)

    res = decode_chunks([(t0 + 6 * ms, role_b + content_b + finish_b), (t0 + 9 * ms, b"")])
    check_case(
        "truncated_eof_after_finish_no_usage_done",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
    )
    res = decode_chunks([(t0 + 6 * ms, role_b + content_b + finish_b + usage_b), (t0 + 9 * ms, b"")])
    check_case(
        "truncated_eof_after_usage_no_done",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
    )
    res = decode_chunks([(t0 + 6 * ms, role_b + content_b[:10]), (t0 + 9 * ms, b"")])
    check_case(
        "truncated_eof_mid_frame",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
    )
    res = decode_chunks([(t0 + 6 * ms, b"".join(base_frames) + b"X"), (t0 + 9 * ms, b"")])
    check_case(
        "truncated_trailing_byte_after_done",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
    )
    res = decode_chunks([(t0 + 6 * ms, b"".join(base_frames) * 2), (t0 + 9 * ms, b"")])
    check_case(
        "duplicate_stream_after_done_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
    )
    # invalid UTF-8 in complete frame and in trailing partial
    invalid_frame = b'data: {"id":"x","created":1,"model":"' + MODEL.encode() + \
                    b'","object":"chat.completion.chunk","usage":null,"choices":[{"index":0,"delta":{"content":"\xff"},"finish_reason":null}]}\n\n'
    res = decode_chunks([(t0 + 6 * ms, role_b + invalid_frame), (t0 + 9 * ms, b"")])
    check_case(
        "invalid_utf8_complete_frame_rejected",
        {"raised": True, "error_type": "UnicodeDecodeError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "UnicodeDecodeError",
    )
    res = decode_chunks([(t0 + 6 * ms, role_b + b"data: \xff"), (t0 + 9 * ms, b"")])
    check_case(
        "invalid_utf8_partial_trailing_eof_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
    )
    # valid multibyte UTF-8 split across reads accepted
    utf8_frame = delta_frame("content", "λ😀")
    after_ok = h_snapshot(prompt=POSITIONS, completion=2, ttft_ms=1, elapsed_ms=1, decode_ns=1_000_000)
    split_chunks = [(t0 + 6 * ms, role_b)]
    when = t0 + 7 * ms
    for b in utf8_frame:
        split_chunks.append((when, bytes([b])))
        when += 1000
    split_chunks.append((when, finish_b + usage_b + done_b))
    split_chunks.append((when + 1000, b""))
    res = decode_chunks(split_chunks, after_text=after_ok)
    check_case(
        "valid_utf8_split_across_reads_accepted",
        {"raised": False},
        {"raised": res["raised"], "error": res["error"],
         "visible_first_ns": res["value"]["stream"].report()["channels"]["visible"]["first_ns"]
         if not res["raised"] else None},
        not res["raised"],
    )

    # F7: tool delta timing with split frames and H-coalesced shapes
    tool_frames = h_frames(include_usage=True, completion=5,
                           tools=[("start", 0, "call_1_1", "read_dataset"),
                                  ("args", 0, '{"a":1'), ("args", 0, '}')],
                           finish_reason="tool_calls", prompt=POSITIONS)
    tool_role = tool_frames[0]
    tool_rest = b"".join(tool_frames[1:])
    sc_tool_split = {
        "t0": t0,
        "headers_time": t0 + 5 * ms,
        "chunks": [
            (t0 + 6 * ms, tool_role),
            (t0 + 7 * ms, tool_frames[1]),
            (t0 + 8 * ms, tool_frames[2] + tool_frames[3]),
            (t0 + 9 * ms, tool_frames[4] + tool_frames[5] + tool_frames[6]),
            (t0 + 10 * ms, b""),
        ],
        "before": EMPTY_SNAPSHOT,
        "after": EMPTY_SNAPSHOT,
        "handler": None,
        "body": solo_body(),
    }
    sc_tool_split["handler"] = lambda _d, sc=sc_tool_split: (sc["headers_time"], sc["chunks"])
    rep_tool = run_decode(sc_tool_split)["stream"].report()
    check_case(
        "tool_delta_timestamp_split",
        {"validated_action_first_ns": 7 * ms, "validated_arguments_first_ns": 8 * ms,
         "validated_action_complete_ns": 9 * ms},
        {
            "validated_action_first_ns": rep_tool["channels"]["validated_action"]["first_ns"],
            "validated_arguments_first_ns": rep_tool["channels"]["validated_arguments"]["first_ns"],
            "validated_action_complete_ns": rep_tool["validated_action_complete_ns"],
        },
        rep_tool["channels"]["validated_action"]["first_ns"] == 7 * ms
        and rep_tool["channels"]["validated_arguments"]["first_ns"] == 8 * ms
        and rep_tool["validated_action_complete_ns"] == 9 * ms,
        detail="action_complete is stamped on finish frame, not args frame",
    )
    # invalid tool controls: wrong name, malformed args, tool_calls finish without tools
    bad_tool_seqs = {
        "tool_wrong_name": h_frames(include_usage=True, completion=5,
                                    tools=[("start", 0, "call_1_1", "not_read_dataset"),
                                           ("args", 0, "{}")],
                                    finish_reason="tool_calls", prompt=POSITIONS),
        "tool_bad_json_args": h_frames(include_usage=True, completion=5,
                                       tools=[("start", 0, "call_1_1", "read_dataset"),
                                              ("args", 0, "[]")],
                                       finish_reason="tool_calls", prompt=POSITIONS),
        "tool_finish_without_call": h_frames(include_usage=True, completion=2, content=("a",),
                                             finish_reason="tool_calls", prompt=POSITIONS),
        "tool_missing_start_args": h_frames(include_usage=True, completion=5,
                                            tools=[("args", 0, "{}")],
                                            finish_reason="tool_calls", prompt=POSITIONS),
    }
    for name, frames in bad_tool_seqs.items():
        res = attempt(lambda frames=frames: stream_from_frames(frames))
        check_case(name, {"raised": True}, {"raised": res["raised"], "error": res["error"]},
                   res["raised"])

    # ------------------------------------------------------------------
    # G. Metrics and timing falsification controls
    # ------------------------------------------------------------------
    # G1: take valid base scenario and mutate after snapshot text
    base_sc = timing_scenario(completion=401, content=("a",) * 401, finish_reason="stop",
                              ttft_ns=2_000_000_000, decode_ns=20_000_000)
    after_text = base_sc["after"]
    mutations = {
        "ttft_min_off_by_1": ("halomesh_ttft_ms_min 2000", "halomesh_ttft_ms_min 2001"),
        "ttft_avg_off_by_1": ("halomesh_ttft_ms_avg 2000", "halomesh_ttft_ms_avg 2001"),
        "ttft_max_off_by_1": ("halomesh_ttft_ms_max 2000", "halomesh_ttft_ms_max 2001"),
        "decode_min_off_by_1": ("halomesh_decode_tokens_per_second_min 20000.000",
                                "halomesh_decode_tokens_per_second_min 20000.001"),
        "requests_off_by_1": ("halomesh_requests_total 1", "halomesh_requests_total 2"),
        "input_tokens_off_by_1": ("halomesh_input_tokens_total 131072",
                                  "halomesh_input_tokens_total 131073"),
        "output_tokens_off_by_1": ("halomesh_output_tokens_total 401",
                                   "halomesh_output_tokens_total 402"),
        "prefix_lookups_off_by_1": ("halomesh_prefix_lookups_total 1",
                                    "halomesh_prefix_lookups_total 2"),
        "prefix_cache_hits_off_by_1": ("halomesh_prefix_cache_hits_total 0",
                                       "halomesh_prefix_cache_hits_total 1"),
        "per_user_extra": ('halomesh_user_requests_total{user_id="7"} 1',
                           'halomesh_user_requests_total{user_id="7"} 1\nhalomesh_user_requests_total{user_id="8"} 1'),
        "per_model_extra": (f'halomesh_model_requests_total{{model="{MODEL}"}} 1',
                            f'halomesh_model_requests_total{{model="{MODEL}"}} 1\nhalomesh_model_requests_total{{model="other"}} 1'),
    }
    for name, (old, new) in mutations.items():
        if old not in after_text:
            check_case("metrics_" + name, {"old_present": True}, {"old": old, "found": False}, False)
            continue
        sc_m = dict(base_sc)
        mutated = after_text.replace(old, new, 1)
        sc_m["after"] = mutated
        res = attempt(run_solo, sc_m)
        check_case(
            "metrics_" + name,
            {"raised": True, "error_is_value_error": True},
            {"raised": res["raised"], "error": res["error"]},
            res["raised"] and res.get("is_value_error") is True,
        )

    # G2: ttft too high vs earliest visible and overall/decode inconsistency
    base_sc = timing_scenario(completion=2, content=("a",), finish_reason="stop",
                              ttft_ns=2_000_000_000, decode_ns=20_000_000)
    # ttft raised to 5000ms while client earliest ~2.0s -> lower bound exceeds earliest
    after_ttft = h_snapshot(prompt=POSITIONS, completion=2, ttft_ms=5000,
                            elapsed_ms=max(1, (5_000_000_000 + 20_000_000 + 1_000_000) // 1_000_000),
                            decode_ns=20_000_000)
    sc_bad_ttft = dict(base_sc)
    sc_bad_ttft["after"] = after_ttft
    res = attempt(run_solo, sc_bad_ttft)
    check_case(
        "timing_ttft_lower_bound_exceeds_earliest_visible",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
    )
    # decode metric claims slower decode (dec lower bound makes first+dec > elapsed upper)
    # q_claimed = floor((n-1)*1e12 / (20ms*2)) = 25_000_000 -> bounds ~[40ms]
    after_slow = h_snapshot(prompt=POSITIONS, completion=2, ttft_ms=2000,
                            elapsed_ms=2021, decode_ns=40_000_000)
    sc_bad_dec = dict(base_sc)
    sc_bad_dec["after"] = after_slow
    res = attempt(run_solo, sc_bad_dec)
    check_case(
        "timing_decode_slower_bound_breaks_consistency",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
    )
    # done timestamp before first+decode lower bound
    frames = [role_frame(include_usage=True), delta_frame("content", "a"), finish_frame("stop"),
              usage_frame(prompt=POSITIONS, completion=2), DONE]
    s = M["Stream"](1_000_000)
    s.opened(1_000_001)
    s.frame(wire_frame(frames[0]), 1_000_002)
    s.frame(wire_frame(frames[1]), 2_010_000_000)
    s.frame(wire_frame(frames[2]), 2_010_000_001)
    s.frame(wire_frame(frames[3]), 2_010_000_002)
    s.frame(wire_frame(frames[4]), 2_010_000_003)  # done before producer first+decode lower bound
    s.close(2_010_000_004)
    pair_after = PARSE(h_snapshot(prompt=POSITIONS, completion=2, ttft_ms=2000,
                                  elapsed_ms=2021, decode_ns=20_000_000))
    res = attempt(M["single"], PARSE(EMPTY_SNAPSHOT), pair_after, s, 7)
    check_case(
        "timing_done_before_producer_lower_bound_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res["raised"], "error": res["error"]},
        res["raised"] and res["error"]["type"] == "ValueError",
    )
    # direct stamp nonmonotonic
    s2 = M["Stream"](100)
    s2.opened(101)
    res2 = attempt(s2.frame, role_frame(include_usage=True), 100)
    check_case(
        "timestamp_nonmonotonic_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": res2["raised"], "error": res2["error"]},
        res2["raised"] and res2["error"]["type"] == "ValueError",
    )

    # ------------------------------------------------------------------
    # H. Readiness controls using actual client.ready()
    # ------------------------------------------------------------------
    def ready_probe(payload, http_code=200):
        sc = {
            "t0": t0,
            "headers_time": t0 + 1,
            "chunks": [],
            "before": EMPTY_SNAPSHOT,
            "after": EMPTY_SNAPSHOT,
            "ready_payload": payload,
            "ready_http": http_code,
            "handler": lambda _d: (t0 + 1, []),
            "body": solo_body(),
        }
        fake, api, _ = make_api(sc, t0)
        return attempt(api.ready)

    r_all = ready_probe({"status": "ready", "backend": True, "armor": True, "audio": True})
    check_case(
        "readiness_all_true_passes",
        {"raised": False},
        {"raised": r_all["raised"], "error": r_all["error"]},
        not r_all["raised"],
    )
    r_audio_false = ready_probe({"status": "ready", "backend": True, "armor": True, "audio": False})
    check_case(
        "readiness_audio_false_rejected_by_client",
        {"raised": True, "error_type": "ValueError"},
        {"raised": r_audio_false["raised"], "error": r_audio_false["error"]},
        r_audio_false["raised"] and r_audio_false["error"]["type"] == "ValueError",
        detail="H /ready status only requires backend; client requires audio True too",
    )
    r_armor_false = ready_probe({"status": "ready", "backend": True, "armor": False, "audio": True})
    check_case(
        "readiness_armor_false_rejected_by_client",
        {"raised": True, "error_type": "ValueError"},
        {"raised": r_armor_false["raised"], "error": r_armor_false["error"]},
        r_armor_false["raised"] and r_armor_false["error"]["type"] == "ValueError",
        detail="H /ready status only requires backend; client requires armor True too",
    )
    r_backend_false = ready_probe({"status": "not_ready", "backend": False, "armor": True, "audio": True}, 503)
    check_case(
        "readiness_backend_false_503_rejected",
        {"raised": True, "error_type": "ValueError"},
        {"raised": r_backend_false["raised"], "error": r_backend_false["error"]},
        r_backend_false["raised"] and r_backend_false["error"]["type"] == "ValueError",
    )

    # ------------------------------------------------------------------
    # I. Ported client control modes without sockets (original test_client modes)
    # ------------------------------------------------------------------
    # valid ok/fragment/split already covered; reproduce extra/partial/error/double/unfinished/abort
    def decode_mode(chunks, scope_metrics=None):
        sc = {
            "t0": t0,
            "headers_time": t0 + 5 * ms,
            "chunks": chunks,
            "before": EMPTY_SNAPSHOT,
            "after": scope_metrics or EMPTY_SNAPSHOT,
            "handler": None,
            "body": b"{}",
        }
        sc["handler"] = lambda _d, sc=sc: (sc["headers_time"], sc["chunks"])
        return attempt(run_decode, sc, b"{}")

    # base H-like stream with include_usage true, completion 2, prompt sentinel
    base_frames = h_frames(include_usage=True, content=("a",), finish_reason="stop",
                           prompt=POSITIONS, completion=2)
    modes = {
        "client_mode_extra_trailing_byte": [(t0 + 6 * ms, b"".join(base_frames) + b"X"), (t0 + 7 * ms, b"")],
        "client_mode_partial_trailing": [(t0 + 6 * ms, b"".join(base_frames)[:-1]), (t0 + 7 * ms, b"")],
        "client_mode_error_frame": [(t0 + 6 * ms, error_frame("model request cancelled", "server_error", 500)), (t0 + 7 * ms, b"")],
        "client_mode_double_stream": [(t0 + 6 * ms, b"".join(base_frames) * 2), (t0 + 7 * ms, b"")],
        "client_mode_unfinished": [(t0 + 6 * ms, b"".join(base_frames[:-1])), (t0 + 7 * ms, b"")],
    }
    for name, chunks in modes.items():
        res = decode_mode(chunks)
        check_case(
            name,
            {"raised": True, "error_type": "ValueError"},
            {"raised": res["raised"], "error": res["error"]},
            res["raised"] and res["error"]["type"] == "ValueError",
        )

    # ------------------------------------------------------------------
    # Write outputs
    # ------------------------------------------------------------------
    out_dir = HERE / "out"
    out_dir.mkdir(exist_ok=True)
    passed = sum(1 for c in CASES if c["status"] == "PASS")
    failed = len(CASES) - passed
    payload = {
        "schema": "halomesh.d327.v1",
        "status": "PASS" if failed == 0 else "FAIL",
        "checks_total": len(CASES),
        "checks_passed": passed,
        "checks_failed": failed,
        "model": MODEL,
        "positions": POSITIONS,
        "reserve": RESERVE,
        "cases": CASES,
        "limitations": [
            "L2 offline synthetic bytes and fake monotonic clock only; no live H server, socket, network, model, or hardware.",
            "H frame field/value shapes derived from source; JSON key order and byte escaping are not asserted.",
            "HTTP chunking is scripted read1 returns; no real TCP fragmentation or cancellation timing.",
            "Metrics snapshots use the pinned issuer.py Metrics model verified against H metrics.rs structure.",
        ],
    }
    (out_dir / "cases.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    lines = [
        f"D327 witness status: {payload['status']}",
        f"checks: {passed}/{len(CASES)} passed, {failed} failed",
    ]
    for case in CASES:
        lines.append(f"{case['status']} {case['name']}")
        if case["status"] != "PASS":
            lines.append(f"  expected={case['expected']!r}")
            lines.append(f"  observed={case['observed']!r}")
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:2]))
    if failed:
        print(f"FAILED: {failed} case(s)")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
