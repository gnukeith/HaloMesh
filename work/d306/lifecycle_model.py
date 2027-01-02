#!/usr/bin/env python3
"""D306 independent synthetic lifecycle model: cancellation/cleanup bound.

Source-only inspection of H/src plus read-only use of assigned D267 and D253
test modules. No service, socket, signal, network, compiler, upstream engine
execution, instrumentation installation, or ordinary traffic collection.
All bytes, IDs, timelines and states are synthetic (L2).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
START_NS = time.perf_counter_ns()

CYCLE = Path(os.environ.get(
    "HM_D306_CYCLE", "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"))
Q = CYCLE / "compare-v1"
H = Path(os.environ.get(
    "HM_D306_H", str(CYCLE.parent / "reference-v8" / "control-plane")))
H_SRC = H / "src"
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HM_D306_OUT", str(HERE / "out")))

SCHEMA = "halomesh-d306-lifecycle-v1"
CLAIMS = {
    "synthetic_only": True,
    "authorized": False,
    "qualified": False,
    "owner_approved": False,
    "agent_approved": False,
    "evidence_level": "L2",
}
MS = 1_000_000
SEC = 1_000_000_000
CLEANUP_BOUND_NS = 120 * SEC       # H/src/http.rs:77 stream_idle_timeout default
ARMOR_CANCEL_GRACE_NS = 100 * MS   # H/src/http.rs:623 ARMOR_CANCEL_GRACE_MS
KEEPALIVE_NS = 15 * SEC            # H/src/http.rs:78 stream_keepalive default
ID = "chatcmpl-d306-synthetic-fixture"
TOOL_ID = "call-d306-synthetic-fixture-0"
CREATED = 1700000000
MODEL = "synthetic-model-echo-not-identity"
REASONING = "syn-reason"
CONTENT = "syn-visible-answer"
HEADERS = {
    "content-type": "text/event-stream; charset=utf-8",
    "cache-control": "no-cache",
    "x-accel-buffering": "no",
    "x-halomesh-cached-tokens": "0",
    "x-halomesh-prefix-first-diff-page": "0",
    "x-halomesh-system-tools-page": "0",
}

# ----------------------------------------------------------------------------
# At-outset input accessibility (no other workspaces accessed)
# ----------------------------------------------------------------------------
REQUIRED_INPUTS = [
    Q / "d267" / "sse_client_adapter.py",
    Q / "d280" / "d280_join.py",
    Q / "md8" / "md8_e2e.py",
    Q / "md9" / "md9_task_join.py",
    Q / "d253" / "armor.py",
    Q / "d253" / "events.py",
    Q / "d253" / "integrate.py",
    Q / "d239" / "d239_adapter.py",
    Q / "d261" / "d261_check.py",
    H_SRC / "http.rs",
    H_SRC / "ffi.rs",
    H_SRC / "scheduler.rs",
    H_SRC / "wire.rs",
    H_SRC / "session.rs",
    H_SRC / "speculation.rs",
    H_SRC / "metrics.rs",
]
MISSING_INPUTS = [str(p) for p in REQUIRED_INPUTS if not p.is_file()]
if MISSING_INPUTS:
    print("MISSING_INPUTS " + json.dumps(MISSING_INPUTS))
    sys.exit(2)


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


SSE = _load_module("d306_d267_sse", Q / "d267" / "sse_client_adapter.py")
D253_DIR = str(Q / "d253")
if D253_DIR not in sys.path:
    sys.path.insert(0, D253_DIR)
import armor as D253_ARMOR       # noqa: E402
import events as D253_EVENTS     # noqa: E402
import integrate as D253_INTEGRATE  # noqa: E402


# ----------------------------------------------------------------------------
# Source anchors (read-only H/src)
# ----------------------------------------------------------------------------
SOURCE_LINE_ANCHORS: list[tuple[str, int, str, str]] = [
    ("http.rs", 454, "async fn read_body(req: Request, limit: usize) -> Result<Bytes, ApiError> {",
     "public request bytes complete boundary"),
    ("http.rs", 1578, "impl Drop for SseState {", "client stream Drop"),
    ("http.rs", 1580, "self.cancel.store(true, Ordering::Release);",
     "Drop sets only the per-request cancel flag"),
    ("http.rs", 1715, "fn fail(&mut self, message: &str, kind: &str, code: u16) {",
     "terminal fail path"),
    ("http.rs", 1716, "self.cancel.store(true, Ordering::Release);",
     "fail sets cancel"),
    ("http.rs", 1721, ".push_back(Bytes::from(sse_error_frame(message, kind, code)));",
     "fail queues only an error frame"),
    ("http.rs", 1909, "self.fail(&message, failure.kind(), failure.status().as_u16());",
     "Armor gate failure fails stream"),
    ("http.rs", 1916, "let pending = std::mem::take(&mut self.pending_tool_events);",
     "pending tool events held until after allow"),
    ("http.rs", 1921, "self.push_json(finish_chunk(&self.meta, finish_reason));",
     "finish chunk after Armor allow"),
    ("http.rs", 1940, 'self.queue.push_back(Bytes::from("data: [DONE]\\n\\n"));',
     "DONE queued after finish/usage"),
    ("http.rs", 2063, 'self.fail("stream idle timeout", "timeout", 504);',
     "idle timeout terminal error frame"),
    ("http.rs", 335, "async fn ready(State(state): State<AppState>) -> (StatusCode, Json<Value>) {",
     "/ready handler"),
    ("http.rs", 346, '"backend": backend,', "/ready backend boolean"),
    ("http.rs", 347, '"armor": state.armor.is_available(),', "/ready armor boolean"),
    ("http.rs", 348, '"audio": state.audio.is_available(),', "/ready audio boolean"),
    ("http.rs", 623, "const ARMOR_CANCEL_GRACE_MS: u64 = 100;", "Armor cancel grace bound"),
    ("http.rs", 684,
     "let _ = tokio::time::timeout(Duration::from_millis(ARMOR_CANCEL_GRACE_MS), &mut handle)",
     "bounded wait; blocking worker may outlive grace"),
    ("http.rs", 758, "async fn armor_gate(", "single fail-closed Armor gate"),
    ("http.rs", 790, "Ok(ArmorVerdict::Allow) => (0, ARMOR_FAIL_NONE),",
     "Armor allow receipt path"),
    ("http.rs", 794,
     "match halomesh_core::armor_final_decision(armor_decision, has_calls, verdict, failure) {",
     "final Armor allow decision"),
    ("http.rs", 77, "stream_idle_timeout: Duration::from_secs(120),",
     "default idle timeout"),
    ("http.rs", 78, "stream_keepalive: Duration::from_secs(15),",
     "default keepalive"),
    ("http.rs", 431, "park_on_finish: true,", "session header requests parking"),
    ("http.rs", 2632,
     "async fn metrics(State(state): State<AppState>, headers: HeaderMap) -> Result<Response, ApiError> {",
     "/metrics route"),
    ("http.rs", 2634,
     "let mut response = (StatusCode::OK, state.metrics.render_prometheus()).into_response();",
     "/metrics only renders scalar metrics"),
    ("ffi.rs", 56, "pub const HM_ENGINE_WORLD_SIZE: u16 = 3;", "world size constant"),
    ("ffi.rs", 111, "pub const HM_ENGINE_WORLD_RANK: u32 = 0;", "rank-0 constant"),
    ("ffi.rs", 275, "pub struct HmTokenEvent {", "token event definition"),
    ("ffi.rs", 1259, "impl Drop for GuardedCompletion {", "completion guard"),
    ("ffi.rs", 1262, "self.broken.store(true, Ordering::Release);",
     "abandoned completion only marks broken"),
    ("ffi.rs", 1401,
     "fn complete_job(mut job: Job, result: Result<BatchResult, BackendError>, parked: bool) {",
     "completion callback entry"),
    ("ffi.rs", 1403, "completion.complete(BackendCompletion { result, parked });",
     "parked bit passed to completion callback"),
    ("ffi.rs", 1898, "worker: Mutex<Option<std::thread::JoinHandle<()>>>,",
     "private engine worker handle"),
    ("ffi.rs", 1914, "impl Drop for FfiBackend {", "global backend teardown"),
    ("ffi.rs", 1927, "self.queue.shutdown();", "teardown closes queue"),
    ("ffi.rs", 1940, "let _ = handle.join();", "teardown joins worker"),
    ("ffi.rs", 2115, "fn start_worker(&self) -> Result<(), BackendError> {",
     "lazy worker start"),
    ("ffi.rs", 2175, "fn submit_async_inner(", "async submission"),
    ("ffi.rs", 2207, "self.start_worker()?;", "submission starts worker"),
    ("ffi.rs", 2337, "struct PendingCancel {", "pending cancel owns job completion"),
    ("ffi.rs", 2345, "fn complete(self) {", "pending cancel success path"),
    ("ffi.rs", 2350, "completion.complete(BackendCompletion {",
     "cancel success invokes completion callback"),
    ("ffi.rs", 3134,
     "fn park_seq(&mut self, mut seq: ActiveSeq, result: BatchResult) -> Option<PendingCancel> {",
     "session parking"),
    ("ffi.rs", 3173, "complete_job(job, Ok(result), true);",
     "parked completion callback before ParkedSeq retained"),
    ("ffi.rs", 3214, "fn drain_terminals(", "terminal drain"),
    ("ffi.rs", 3229, "&& seq.park_on_finish", "parking condition"),
    ("ffi.rs", 3257,
     "fn execute_cancels(&mut self, pending: &mut Vec<PendingCancel>) -> Option<BackendError> {",
     "cancel-step execution"),
    ("ffi.rs", 3289, "slot.kind = HM_STEP_KIND_CANCEL;", "HM cancel step kind"),
    ("ffi.rs", 3307, "item.complete();", "complete only after step status Ok"),
    ("ffi.rs", 3311, "self.broken.store(true, Ordering::Release);",
     "cancel-step failure marks broken"),
    ("ffi.rs", 3348, "fn complete_staged_cancels(&mut self) {",
     "staged cancel success"),
    ("ffi.rs", 3350, "item.complete();", "staged cancel completes"),
    ("ffi.rs", 3354, "fn fail_staged_cancels(&mut self, err: &BackendError) {",
     "staged cancel failure"),
    ("ffi.rs", 4733, "fn purge_sessions_ack(", "purge acknowledgement path"),
    ("ffi.rs", 4750, "if !started {", "missing worker path"),
    ("ffi.rs", 4751, "if canonical_scope == 0 {", "no-scope purge"),
    ("ffi.rs", 4752, "return Ok(0);", "missing worker returns Ok(0)"),
    ("ffi.rs", 4777, "match rx.recv_timeout(self.purge_timeout) {",
     "purge bounded wait"),
    ("ffi.rs", 4780, "self.broken.store(true, Ordering::Release);",
     "purge timeout marks broken"),
    ("ffi.rs", 4788, "fn is_available(&self) -> bool {", "availability check"),
    ("ffi.rs", 4789, "if self.broken.load(Ordering::Acquire) {",
     "availability broken check"),
    ("ffi.rs", 4792, "if let Some(health) = self.engine_health {",
     "availability health check"),
    ("ffi.rs", 4801, "true", "availability can be true with worker absent"),
    ("ffi.rs", 4867, "fn discard_parked_session(&self, key: SessionKey) {",
     "discard parked session control"),
    ("ffi.rs", 4870, ".push_control(QueueControl::DiscardSession { key });",
     "discard is async with no completion ack"),
    ("scheduler.rs", 948, "pub fn running(&self) -> u32 {",
     "internal running count (not routed)"),
    ("scheduler.rs", 984, "pub fn discard_parked_session(&self, key: crate::session::SessionKey) {",
     "scheduler discard"),
    ("scheduler.rs", 993, "pub fn purge_user(&self, user_id: u32) -> usize {",
     "per-user purge"),
    ("scheduler.rs", 1000, "pub fn try_purge_user(", "checked per-user purge"),
    ("scheduler.rs", 1228, "pub fn submit_async_with_prefix_hints(",
     "submission driver"),
    ("scheduler.rs", 1339,
     "let driver: BackendCompletionFn = Box::new(move |outcome: BackendCompletion| {",
     "completion driver"),
    ("scheduler.rs", 1340, "if !outcome.parked {", "lease release conditional"),
    ("scheduler.rs", 1341, "completion_lease.release();",
     "lease released only when not parked"),
    ("session.rs", 8, 'pub const SESSION_HEADER: &str = "x-halomesh-session-id";',
     "session header"),
    ("session.rs", 39, "pub park_on_finish: bool,", "park flag"),
    ("speculation.rs", 291, "pub fn purge_user(&mut self, user_id: u32) -> usize {",
     "speculator purge is per user"),
    ("wire.rs", 2198, "pub fn finish_chunk(meta: &ChunkMeta, finish_reason: &str) -> String {",
     "finish writer"),
    ("wire.rs", 2215, "pub fn usage_chunk(", "usage writer"),
    ("wire.rs", 2243, "pub fn sse_error_frame(message: &str, kind: &str, code: u16) -> String {",
     "error frame writer"),
]

# Exact source-supported fields that must remain unknown from existing public
# client/HTTP evidence for this assignment. Every entry is tested.
RELEASE_PROOF_UNKNOWN_FIELDS: list[dict[str, str]] = [
    {"field": "worker_thread_present",
     "anchor": "H/src/ffi.rs:1898,4788-4802",
     "why": "worker handle is private; is_available checks only broken/engine_health"},
    {"field": "worker_thread_joined_or_destroyed",
     "anchor": "H/src/ffi.rs:1914-1949",
     "why": "only global FfiBackend Drop joins/destroys; no per-request query"},
    {"field": "worker_queue_depth",
     "anchor": "H/src/ffi.rs:1495-1505,4740-4783",
     "why": "JobQueue state is private; no public endpoint/metric"},
    {"field": "active_sequence_count",
     "anchor": "H/src/ffi.rs:4529-4537; scheduler.rs:948-950",
     "why": "active Vec is a worker local; Scheduler.running is not routed"},
    {"field": "pending_cancel_count",
     "anchor": "H/src/ffi.rs:4530-4537",
     "why": "pending_cancels is a worker local"},
    {"field": "parked_session_count",
     "anchor": "H/src/ffi.rs:2624,3193-3208",
     "why": "EngineWorker.parked is private; no per-session query"},
    {"field": "engine_sequence_released",
     "anchor": "H/src/ffi.rs:3257-3328,3348-3352",
     "why": "cancel step status/seq release stays internal to worker"},
    {"field": "per_request_cancel_step_status",
     "anchor": "H/src/ffi.rs:3257-3328",
     "why": "call_engine_step c_int status is used only inside the worker"},
    {"field": "per_request_completion_callback_invoked",
     "anchor": "H/src/ffi.rs:1207-1265,1401-1410",
     "why": "GuardedCompletion/BackendCompletion callbacks are not exposed"},
    {"field": "per_request_admission_lease_released",
     "anchor": "H/src/scheduler.rs:1338-1343,948-950",
     "why": "AdmissionLease/driver is internal; running count is not routed"},
    {"field": "rank_agreement_state",
     "anchor": "H/src/ffi.rs:56,111,182-292",
     "why": "step_batch status is one c_int; no rank/agreement record"},
    {"field": "per_rank_ready_inventory",
     "anchor": "H/src/http.rs:335-350",
     "why": "/ready exposes only backend/armor/audio booleans"},
    {"field": "late_rank_agreement_time",
     "anchor": "H/src/ffi.rs:275-284; H/src/http.rs:335-350",
     "why": "HmTokenEvent and SSE/ready carry no rank or rank timestamp"},
    {"field": "speculator_residual_state",
     "anchor": "H/src/speculation.rs:202-300",
     "why": "suffix stores/warm experts are private and purge_user is per user"},
    {"field": "prefix_cache_residual_state",
     "anchor": "H/src/http.rs:1526-1530; H/src/scheduler.rs:988-1018",
     "why": "cache is private; cached header is 0 under live prefix cache"},
    {"field": "backend_broken_or_panic_state",
     "anchor": "H/src/ffi.rs:1259-1265,4788-4802",
     "why": "broken is private; /ready boolean is not per-request release evidence"},
    {"field": "service_release_watermark",
     "anchor": "H/src/http.rs:335-350,2632-2640; H/src/metrics.rs:83-98",
     "why": "no worker/parked/active/release timestamp appears in metrics or ready"},
]
UNKNOWN_FIELD_NAMES = [entry["field"] for entry in RELEASE_PROOF_UNKNOWN_FIELDS]


def verify_source() -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]]]:
    texts: dict[str, list[str]] = {}
    checks: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for rel, line_no, snippet, fact in SOURCE_LINE_ANCHORS:
        if rel not in texts:
            texts[rel] = (H_SRC / rel).read_text(encoding="utf-8").splitlines()
        lines = texts[rel]
        actual = lines[line_no - 1] if 0 < line_no <= len(lines) else ""
        ok = snippet in actual
        row = {"file": f"H/src/{rel}", "line": line_no, "snippet": snippet,
               "fact": fact, "ok": ok}
        checks.append({"name": f"anchor:{rel}:{line_no}",
                       "ok": ok, "detail": fact})
        details.append(row)
    # HmTokenEvent must not carry a rank field.
    ffi_lines = texts["ffi.rs"]
    token_block = "\n".join(ffi_lines[274:284])
    block_ok = ("pub struct HmTokenEvent" in token_block
                and "rank" not in token_block)
    checks.append({"name": "anchor:ffi:HmTokenEvent_no_rank",
                   "ok": block_ok,
                   "detail": "HmTokenEvent fields have no rank"})
    details.append({"file": "H/src/ffi.rs", "line": 275,
                    "snippet": token_block, "fact": "no rank in HmTokenEvent",
                    "ok": block_ok})
    # /ready JSON surface has only backend/armor/audio and no worker/rank fields.
    ready_block = "\n".join(texts["http.rs"][343:349])
    ready_ok = ("\"backend\": backend" in ready_block
                and "\"armor\"" in ready_block and "\"audio\"" in ready_block
                and all(w not in ready_block.lower()
                        for w in ("worker", "rank", "active", "parked", "running")))
    checks.append({"name": "anchor:http:ready_no_worker_rank_fields",
                   "ok": ready_ok,
                   "detail": "/ready has only backend/armor/audio"})
    details.append({"file": "H/src/http.rs", "line": 335,
                    "snippet": ready_block, "fact": "/ready surface",
                    "ok": ready_ok})
    # MetricsSnapshot and whole metrics.rs contain no worker/parked/rank/active/running
    # release field names.
    metrics_text = (H_SRC / "metrics.rs").read_text(encoding="utf-8")
    metrics_ok = not any(w in metrics_text.lower()
                         for w in ("worker", "parked", "rank", "active", "running"))
    checks.append({"name": "anchor:metrics:no_release_field",
                   "ok": metrics_ok,
                   "detail": "metrics.rs has no worker/parked/rank/active/running"})
    details.append({"file": "H/src/metrics.rs", "line": 83,
                    "snippet": "MetricsSnapshot", "fact": "no release fields",
                    "ok": metrics_ok})
    # World rank is 0 and world size 3; no per-rank ready route.
    rank_ok = ("pub const HM_ENGINE_WORLD_SIZE: u16 = 3;" in "\n".join(ffi_lines)
               and "pub const HM_ENGINE_WORLD_RANK: u32 = 0;" in "\n".join(ffi_lines))
    checks.append({"name": "anchor:ffi:world_rank_constants",
                   "ok": rank_ok,
                   "detail": "world size 3 / local rank 0 constants"})
    ok = all(c["ok"] for c in checks)
    return ok, checks, details


SOURCE_OK, SOURCE_CHECKS, SOURCE_DETAILS = verify_source()


# ----------------------------------------------------------------------------
# Synthetic H-shape SSE helpers and D267 adapter calls
# ----------------------------------------------------------------------------
def sse_frame(obj: dict[str, Any]) -> bytes:
    return ("data: " + json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
            + "\n\n").encode("utf-8")


def chunk_base() -> dict[str, Any]:
    return {"id": ID, "object": "chat.completion.chunk",
            "created": CREATED, "model": MODEL}


def role_chunk() -> bytes:
    obj = chunk_base()
    obj["choices"] = [{"index": 0,
                       "delta": {"role": "assistant", "content": ""},
                       "finish_reason": None}]
    obj["usage"] = None
    return sse_frame(obj)


def delta_chunk(delta: dict[str, Any]) -> bytes:
    obj = chunk_base()
    obj["choices"] = [{"index": 0, "delta": delta, "finish_reason": None}]
    obj["usage"] = None
    return sse_frame(obj)


def finish_chunk(reason: str = "stop") -> bytes:
    obj = chunk_base()
    obj["choices"] = [{"index": 0, "delta": {}, "finish_reason": reason}]
    obj["usage"] = None
    return sse_frame(obj)


def usage_chunk(prompt: int = 409647, completion: int = 192, cached: int = 0,
                reasoning: int = 17) -> bytes:
    obj = chunk_base()
    obj["choices"] = []
    obj["usage"] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    }
    return sse_frame(obj)


def error_frame(message: str, kind: str, code: int) -> bytes:
    return sse_frame({"error": {"message": message, "type": kind, "code": code}})


DONE = b"data: [DONE]\n\n"


def clean_frames(*, with_tool: bool = False, reasoning: str = REASONING,
                 content: str = CONTENT) -> list[bytes]:
    frames = [role_chunk()]
    if reasoning:
        frames.append(delta_chunk({"reasoning_content": reasoning}))
    if not with_tool and content:
        frames.append(delta_chunk({"content": content}))
    if with_tool:
        frames.append(delta_chunk({"tool_calls": [{
            "index": 0, "id": TOOL_ID, "type": "function",
            "function": {"name": "read", "arguments": ""},
        }]}))
        frames.append(delta_chunk({"tool_calls": [{
            "index": 0, "function": {"arguments": '{"path":"a"}'},
        }]}))
    frames.append(finish_chunk("tool_calls" if with_tool else "stop"))
    frames.append(usage_chunk())
    frames.append(DONE)
    return frames


def whole_chunks(frames: list[bytes], t0: int = 0) -> list[dict[str, Any]]:
    return [{"bytes": b"".join(frames), "time_ns": t0}]


def timed_chunks(frames: list[bytes], times: list[int]) -> list[dict[str, Any]]:
    return [{"bytes": b, "time_ns": t} for b, t in zip(frames, times)]


def sse_receipt(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    return SSE.evaluate_sse_stream(chunks, dict(HEADERS), {"include_usage": True})


# ----------------------------------------------------------------------------
# Lifecycle evidence, release assessment, unknown fields, gate
# ----------------------------------------------------------------------------
def in_half_open_window(t_ns: int, start_ns: int, end_ns: int) -> bool:
    return (type(t_ns) is int and type(start_ns) is int and type(end_ns) is int
            and start_ns < end_ns and start_ns <= t_ns < end_ns)


def make_evidence(**over: Any) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "name": "synthetic-case",
        "public_request_bytes_complete": True,
        "first_visible_callback": True,
        "allow_receipt": False,
        "no_further_output": True,
        "client_terminal_state": "COMPLETE",
        "final_byte_seen": True,
        "partial_trailing_bytes": 0,
        "client_closed": False,
        "client_closed_after_final_byte": False,
        "cancel_flag_set": False,
        "terminal_timeout": False,
        "timeout_kind": None,
        "armor_timeout_grace_exceeded": False,
        "session_requested": False,
        "parked_after_completion": False,
        "touched_engine": True,
        "cancellation_callback_success": True,
        "completion_callback_invoked": True,
        "admission_lease_released": True,
        "worker_present": True,       # synthetic ground truth, not public observation
        "worker_broken": False,
        "ready_backend": True,
        "ready_armor": True,
        "ready_audio": True,
        "service_evidence_null": False,
        "health_only_evidence": False,
        "guard_requested": False,
        "guard_allowed": None,
        "allow_receipt_present": False,
        "continuation_complete": None,
        "task_success": True,
        "late_rank_agreement": False,
        "rank_agreement_observable": False,
        "observed_known_fields": [],
        "isolated_owner_backend": False,
        "unrelated_clients_share_user": True,
        "global_cleanup_used": False,
        "per_user_purge_used": False,
        "owner_reviewed": False,
        "operator": "unreviewed",
        "agent_approved": False,
        "source_pins_verified": True,
        "window_start_ns": 0,
        "window_end_ns": CLEANUP_BOUND_NS,
        "event_time_ns": 1 * SEC,
    }
    ev.update(over)
    return ev


def internal_sequence_witness(ev: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not ev["public_request_bytes_complete"]:
        reasons.append("public_request_bytes_incomplete")
    if ev["worker_broken"]:
        reasons.append("worker_broken_or_panicked")
    if ev["terminal_timeout"]:
        reasons.append("terminal_timeout:" + str(ev["timeout_kind"]))
    if ev["parked_after_completion"]:
        reasons.append("parked_session_retains_engine_sequence_and_lease")
    if ev["admission_lease_released"] is not True:
        reasons.append("admission_lease_not_released")
    if ev["completion_callback_invoked"] is not True:
        reasons.append("completion_callback_not_invoked")
    if ev["touched_engine"] is False:
        ok = not reasons
        return ok, reasons
    if ev["touched_engine"] is True:
        if ev["cancellation_callback_success"] is not True:
            reasons.append("cancellation_callback_success_absent")
        ok = not reasons
        return ok, reasons
    reasons.append("touched_engine_unknown")
    return False, reasons


def assess_release(ev: dict[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    distinctions: list[str] = []
    if not ev["public_request_bytes_complete"]:
        reasons.append("public_request_bytes_incomplete")
    if ev["client_terminal_state"] != "COMPLETE":
        reasons.append("client_terminal_state:" + str(ev["client_terminal_state"]))
    if ev["client_closed"] and not ev["final_byte_seen"]:
        reasons.append("client_close_no_release_witness")
    if ev["client_closed"] and ev["final_byte_seen"]:
        distinctions.append("client_closed_after_final_byte")
    if ev["service_evidence_null"]:
        reasons.append("service_evidence_null")
    if ev["health_only_evidence"]:
        reasons.append("service_health_only_not_release_proof")
    if ev["ready_backend"] is True and ev["worker_present"] is False:
        reasons.append("ready_true_with_missing_worker")
    if ev["terminal_timeout"]:
        reasons.append("terminal_timeout:" + str(ev["timeout_kind"]))
    if ev["armor_timeout_grace_exceeded"]:
        reasons.append("armor_worker_may_outlive_cancel_grace")
    if not ev["first_visible_callback"]:
        reasons.append("first_visible_callback_absent")
    if ev["guard_requested"]:
        if not ev["allow_receipt_present"]:
            reasons.append("allow_receipt_absent")
        if ev["guard_allowed"] is not True:
            reasons.append("guard_not_allowed")
        if ev["guard_allowed"] is True and ev["continuation_complete"] is not True:
            reasons.append("task_true_missing_guard_continuation")
    if ev["task_success"] is False:
        reasons.append("task_success_false")
    if ev["late_rank_agreement"] and not ev["rank_agreement_observable"]:
        reasons.append("late_rank_agreement_unobservable")
    if ev["worker_present"] is False:
        reasons.append("missing_worker_not_distinguishable_from_ready")
    if ev["worker_broken"]:
        reasons.append("worker_broken_or_panicked")
    if ev["session_requested"]:
        reasons.append("session_requested_parking_possible")
    if ev["parked_after_completion"]:
        reasons.append("parked_session_retains_engine_sequence_and_lease")
    if ev["touched_engine"] and ev["cancellation_callback_success"] is not True:
        reasons.append("cancellation_callback_success_absent")
    if ev["completion_callback_invoked"] is not True:
        reasons.append("completion_callback_not_invoked")
    if ev["admission_lease_released"] is not True:
        reasons.append("admission_lease_not_released")

    # Half-open synthetic window boundary (D261/events.md semantics).
    if not in_half_open_window(ev["event_time_ns"],
                               ev["window_start_ns"], ev["window_end_ns"]):
        if ev["event_time_ns"] >= ev["window_end_ns"]:
            reasons.append("event_at_or_after_open_window_end")
        else:
            reasons.append("event_before_window_start")
    span = ev["window_end_ns"] - ev["window_start_ns"]
    censored = span < CLEANUP_BOUND_NS
    if censored:
        reasons.append("window_censored_short")

    witness_ok, witness_reasons = internal_sequence_witness(ev)
    if not witness_ok:
        for r in witness_reasons:
            if r not in reasons:
                reasons.append("internal_witness:" + r)
    # Public/client evidence cannot prove all release fields; always unknown.
    unknown_fields: dict[str, dict[str, str]] = {}
    claimed = set(ev["observed_known_fields"])
    for entry in RELEASE_PROOF_UNKNOWN_FIELDS:
        field = entry["field"]
        if field in claimed:
            unknown_fields[field] = {
                "status": "CLAIMED_KNOWN_INVALID",
                "anchor": entry["anchor"],
                "why": entry["why"],
            }
            reasons.append("unknown_field_claimed_known:" + field)
        else:
            unknown_fields[field] = {
                "status": "UNKNOWN",
                "anchor": entry["anchor"],
                "why": entry["why"],
            }
    # Deduplicate reasons while preserving order.
    seen: set[str] = set()
    ordered_reasons: list[str] = []
    for r in reasons:
        if r not in seen:
            seen.add(r)
            ordered_reasons.append(r)
    public_proof = False
    all_released_public = False
    return {
        "synthetic_only": True,
        "public_observable_release_proof": public_proof,
        "all_work_released_proven_from_public_evidence": all_released_public,
        "source_supported_internal_sequence_witness": witness_ok,
        "public_release_proof_status": (
            "INTERNAL_SEQUENCE_WITNESS_ONLY_NOT_PUBLIC"
            if witness_ok else "NO_SOURCE_SUPPORTED_RELEASE_PROOF"),
        "reasons": ordered_reasons,
        "distinctions": distinctions,
        "unknown_fields": unknown_fields,
        "window": {
            "start_ns": ev["window_start_ns"],
            "end_ns": ev["window_end_ns"],
            "bound_ns": CLEANUP_BOUND_NS,
            "span_ns": span,
            "censored": censored,
            "event_time_ns": ev["event_time_ns"],
            "event_inside": in_half_open_window(
                ev["event_time_ns"], ev["window_start_ns"], ev["window_end_ns"]),
            "keepalive_ns": KEEPALIVE_NS,
            "armor_cancel_grace_ns": ARMOR_CANCEL_GRACE_NS,
        },
        "milestones": {
            "public_request_bytes_complete": ev["public_request_bytes_complete"],
            "first_visible_callback": ev["first_visible_callback"],
            "allow_receipt": ev["allow_receipt"],
            "no_further_output": ev["no_further_output"],
            "cancellation_callback_success": ev["cancellation_callback_success"],
            "late_rank_agreement": ev["late_rank_agreement"],
            "missing_worker": ev["worker_present"] is False,
        },
    }


def reference_preflight_gate(ev: dict[str, Any]) -> dict[str, Any]:
    assessment = assess_release(ev)
    reasons = list(assessment["reasons"])
    if not ev["source_pins_verified"] or not SOURCE_OK:
        reasons.append("source_pins_unverified")
    if ev["owner_reviewed"] is not True or ev["operator"] != "reviewed_owner":
        reasons.append("owner_review_required")
    if ev["agent_approved"] is True:
        reasons.append("agent_approval_forbidden")
    if not ev["isolated_owner_backend"]:
        reasons.append("not_isolated_dedicated_backend")
    if ev["unrelated_clients_share_user"]:
        reasons.append("unrelated_clients_share_scope")
    if ev["global_cleanup_used"] or ev["per_user_purge_used"]:
        reasons.append("cleanup_would_touch_unrelated_clients")
    if ev["source_pins_verified"] is False:
        reasons.append("source_pins_unverified")
    # Deduplicate preserving order.
    seen: set[str] = set()
    ordered: list[str] = []
    for r in reasons:
        if r not in seen:
            seen.add(r)
            ordered.append(r)
    allowed = not ordered and assessment["source_supported_internal_sequence_witness"]
    if allowed:
        verdict = "ALLOW_OWNER_ONLY_ISOLATED_REFERENCE_PREFLIGHT_SYNTHETIC_ONLY"
    else:
        verdict = "DENY_REFERENCE_PREFLIGHT"
    return {
        "synthetic_only": True,
        "verdict": verdict,
        "reasons": ordered,
        "owner_sole_operator": bool(
            allowed and ev["owner_reviewed"] and ev["operator"] == "reviewed_owner"),
        "agent_approved": False,
        "all_work_released_claim_allowed": False,
        "release_scope": (
            "isolated_owner_process_teardown_only_no_shared_clients"
            if allowed else "denied_no_public_release_proof"),
        "claims": dict(CLAIMS),
        "unknown_fields": assessment["unknown_fields"],
        "assessment": assessment,
    }


def reference_window_answer() -> dict[str, Any]:
    return {
        "original_reference_window_public_release_proof": False,
        "existing_source_supported_public_way": False,
        "existing_source_supported_internal_sequence_witness": True,
        "source_supported_way_without_unrelated_clients": "ONLY_IF_DEDICATED_ISOLATED_BACKEND_PROCESS_HAS_NO_UNRELATED_CLIENTS_AND_OWNER_TEARS_DOWN",
        "unknown_field_count": len(UNKNOWN_FIELD_NAMES),
        "unknown_fields": list(UNKNOWN_FIELD_NAMES),
        "cleanup_paths": [
            {"path": "per-request cancel flag (SseState::Drop/fail)",
             "touches_unrelated_clients": False,
             "source": "http.rs:1578-1582,1715-1724",
             "proves_release": False,
             "why": "sets only request cancel flag; no completion/worker observation"},
            {"path": "internal cancel-step completion callback",
             "touches_unrelated_clients": False,
             "source": "ffi.rs:3257-3328,2337-2369; scheduler.rs:1339-1343",
             "proves_release": True,
             "scope": "stateless non-parked active sequence; internal only, not public",
             "why": "cancel step status Ok precedes PendingCancel::complete and lease release"},
            {"path": "session parking (park_on_finish)",
             "touches_unrelated_clients": False,
             "source": "http.rs:431; ffi.rs:3134-3208,3173",
             "proves_release": False,
             "why": "completion callback with parked=true runs before ParkedSeq insertion; lease/sequence retained"},
            {"path": "QueueControl::DiscardSession",
             "touches_unrelated_clients": False,
             "source": "ffi.rs:4543,4867-4871; scheduler.rs:984-986",
             "proves_release": False,
             "why": "internal async control with no completion acknowledgement; not public"},
            {"path": "per-user purge / admin revocation",
             "touches_unrelated_clients": True,
             "source": "scheduler.rs:993-1013; ffi.rs:4546-4630,4733-4783",
             "proves_release": False,
             "why": "cancels/clears all sessions/speculation/queues for user; failure can mark backend broken"},
            {"path": "global FfiBackend shutdown/drop",
             "touches_unrelated_clients": True,
             "source": "ffi.rs:1914-1949; main.rs:560-575",
             "proves_release": True,
             "scope": "all clients in that backend/process",
             "why": "joins worker and destroys engine; cannot be used while unrelated clients share process"},
        ],
    }


# ----------------------------------------------------------------------------
# Independent task oracle/guard-continuation check (from assigned md9 rules)
# ----------------------------------------------------------------------------
CONTINUATION_KINDS = ("tool_result_receipt", "ingestion",
                      "resumed_engine_generation", "resumed_visible_answer")


def make_tape(full_continuation: bool = True) -> list[dict[str, Any]]:
    t = D253_EVENTS.Tape(arm="d306", repeat=0)
    req_a = "req-syn-d306-allow"
    req_d = "req-syn-d306-deny"
    auth = D253_ARMOR.build_armor_authority([
        {"role": "user", "content": "syn prior user"},
        {"role": "assistant", "content": "syn assistant"},
        {"role": "user", "content": "syn current prompt"},
    ])
    calls = [{"id": TOOL_ID, "name": "read", "arguments": '{"path":"a"}'}]
    allow = D253_ARMOR.armor_gate(7, 7, True, False, auth, calls, 0)
    t.emit(req_a, "engine_callback", 1, slot=0, stream=0, outcome="accepted",
           token_id=1000, abs_pos=0, flags=1)
    t.emit(req_a, "target_commit", 1, slot=0, token_id=1000, abs_pos=0,
           prior_digest="0" * 16)
    t.emit(req_a, "first_reasoning", 1, slot=None, chunk="syn-reason")
    t.emit(req_a, "first_visible_response", 1, slot=None, chunk="syn-visible")
    t.emit(req_a, "tool_request", 1, slot=None, call_id=TOOL_ID, name="read",
           args='{"path":"a"}', pending=True)
    t.emit(req_a, "guard_decision", 1, slot=None, decision=allow["final"],
           allowed=allow["allowed"], has_calls=allow["has_calls"],
           armor_decision=2, verdict=0, failure=allow["failure"],
           timeout_ms=allow["timeout_ms"], gate_kind=allow["kind"],
           status=allow["status"])
    t.emit(req_a, "guarded_tool_receipt", 1, slot=None,
           call_id=TOOL_ID, call_count=1)
    t.emit(req_a, "tool_execution", 1, slot=None, call_id=TOOL_ID,
           executions=1)
    if full_continuation:
        t.emit(req_a, "tool_result_receipt", 2, slot=None,
               call_id=TOOL_ID, marker="TOOL_RESULT:ok")
        t.emit(req_a, "ingestion", 2, slot=None, input_count=96,
               tool_result_excluded_from_armor=True)
        t.emit(req_a, "resumed_engine_generation", 2, slot=None,
               token_id=2000, abs_pos=0)
        t.emit(req_a, "resumed_visible_answer", 2, slot=None,
               chunk="syn-resumed-visible")
        t.emit(req_a, "completion", 2, slot=None, finish_reason="stop",
               task_success=True)
    else:
        t.emit(req_a, "completion", 1, slot=None, finish_reason="stop",
               task_success=True)
    # Companion denied request for the frozen D253 event_order predicate.
    t.emit(req_d, "engine_callback", 1, slot=0, stream=0, outcome="accepted",
           token_id=9001, abs_pos=0, flags=1)
    t.emit(req_d, "target_commit", 1, slot=0, token_id=9001, abs_pos=0,
           prior_digest="0" * 16)
    t.emit(req_d, "first_reasoning", 1, slot=None, chunk="deny-reason")
    t.emit(req_d, "first_visible_response", 1, slot=None, chunk="syn-deny-visible")
    t.emit(req_d, "tool_request", 1, slot=None, call_id="call-d306-deny",
           name="read", args='{"path":"b"}', pending=True)
    t.emit(req_d, "guard_decision", 1, slot=None, decision=0, allowed=False,
           has_calls=True, armor_decision=2, verdict=1, failure=0,
           timeout_ms=2000, gate_kind="armor_denied", status=403)
    t.emit(req_d, "failure", 1, slot=None, gate_kind="armor_denied", status=403)
    return t.events


def task_join(tape: list[dict[str, Any]],
              client_visible: bool = True) -> dict[str, Any]:
    reqs: dict[str, list[dict[str, Any]]] = {}
    for ev in tape:
        reqs.setdefault(ev["request"], []).append(ev)
    allow_req = next(r for r in reqs if r.endswith("allow"))
    evs = reqs[allow_req]
    kinds: dict[str, list[dict[str, Any]]] = {}
    for ev in evs:
        kinds.setdefault(ev["kind"], []).append(ev)
    comp = kinds.get("completion", [])[-1] if kinds.get("completion") else None
    if comp is None:
        outcome, source = "UNKNOWN", "tape:completion_event_absent"
    elif "task_success" not in comp:
        outcome, source = "UNKNOWN", "tape:completion.task_success_absent"
    elif comp.get("task_success") is True:
        outcome, source = "TRUE", "tape:completion.task_success"
    else:
        outcome, source = "FALSE", "tape:completion.task_success"
    tool_requested = "tool_request" in kinds
    guard = kinds.get("guard_decision", [None])[0]
    guard_allowed = guard.get("allowed") if guard else None
    cont_present = [k for k in CONTINUATION_KINDS if k in kinds]
    cont_complete = len(cont_present) == len(CONTINUATION_KINDS)
    reasons: list[str] = []
    if outcome == "FALSE":
        reasons.append("task_outcome_false:" + source)
    elif outcome == "UNKNOWN":
        reasons.append("task_outcome_missing:" + source)
    if tool_requested:
        if guard is None:
            reasons.append("guard_decision_absent:tool_requested_without_decision")
        elif guard_allowed is not True:
            reasons.append("guard_denied:tape:guard_decision.allowed=%s,gate_kind=%s"
                           % (guard_allowed, guard.get("gate_kind")))
        elif not cont_complete:
            missing = [k for k in CONTINUATION_KINDS if k not in cont_present]
            reasons.append("tool_allowed_without_continuation:missing=" + ",".join(missing))
    if not client_visible:
        reasons.append("no_visible_answer:client_first_visible_absent")
    if "first_reasoning" not in kinds or "first_visible_response" not in kinds:
        reasons.append("no_visible_answer:tape_first_visible_response_absent")
    real_guarded_unknown = []
    if outcome == "UNKNOWN":
        real_guarded_unknown.append("task_success_unknown:" + source)
    if tool_requested and guard is None:
        real_guarded_unknown.append("guard_decision_absent")
    if tool_requested and guard_allowed is True and not cont_complete:
        real_guarded_unknown.append("continuation_unknown")
    visible_unknown = [] if client_visible else ["client_first_visible_absent"]
    verdict = ("ELIGIBLE_TASK_QUALIFIED_SYNTHETIC_ONLY" if not reasons
               else "DENY_TASK_INELIGIBLE")
    return {
        "synthetic_only": True,
        "verdict": verdict,
        "primary_reason": reasons[0] if reasons else None,
        "reasons": reasons,
        "task_outcome": outcome,
        "outcome_source": source,
        "task_success_field_present": bool(comp is not None and "task_success" in comp),
        "task_success_value": comp.get("task_success") if comp else None,
        "tool_requested": tool_requested,
        "guard_allowed": guard_allowed,
        "continuation_complete": cont_complete,
        "missing_continuation": [k for k in CONTINUATION_KINDS if k not in cont_present],
        "unknown": {"visible_unknown": visible_unknown,
                    "real_guarded_unknown": real_guarded_unknown},
        "claims": dict(CLAIMS),
    }


# ----------------------------------------------------------------------------
# Cases
# ----------------------------------------------------------------------------
def add_check(checks: list[dict[str, Any]], name: str, cond: Any, detail: Any = "") -> None:
    checks.append({"name": name, "ok": bool(cond), "detail": str(detail)[:400]})


def new_case(results: list[dict[str, Any]], name: str, category: str,
             expected: Any, observed: Any, checks: list[dict[str, Any]]) -> None:
    ok = all(c["ok"] for c in checks)
    results.append({
        "name": name,
        "category": category,
        "expected": expected,
        "observed": observed,
        "checks": checks,
        "ok": ok,
        "check_count": len(checks),
    })


def run_cases() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cases: list[dict[str, Any]] = []
    checks_all: list[dict[str, Any]] = []

    # ---- Case 1: source anchors -------------------------------------------
    c: list[dict[str, Any]] = list(SOURCE_CHECKS)
    add_check(c, "source_all_anchors_ok", SOURCE_OK,
              f"anchors={len(SOURCE_DETAILS)}")
    add_check(c, "unknown_fields_exact_count",
              len(UNKNOWN_FIELD_NAMES) == 17 and len(set(UNKNOWN_FIELD_NAMES)) == 17,
              UNKNOWN_FIELD_NAMES)
    add_check(c, "missing_inputs_empty", MISSING_INPUTS == [], MISSING_INPUTS)
    new_case(cases, "source_anchors_and_inputs", "source", "all anchors OK",
             {"anchors": len(SOURCE_DETAILS), "source_ok": SOURCE_OK,
              "missing_inputs": MISSING_INPUTS}, c)
    checks_all.extend(c)

    # ---- Case 2: public request bytes incomplete (no window start) --------
    ev_no_body = make_evidence(
        name="public_request_bytes_incomplete",
        public_request_bytes_complete=False,
        first_visible_callback=False,
        client_terminal_state="DISCONNECTED",
        final_byte_seen=False,
        client_closed=True,
        cancel_flag_set=False,
        cancellation_callback_success=False,
        completion_callback_invoked=False,
        admission_lease_released=False,
        event_time_ns=0,
    )
    a_no_body = assess_release(ev_no_body)
    gate_no_body = reference_preflight_gate(make_evidence(
        name="gate_public_bytes_incomplete",
        public_request_bytes_complete=False,
        first_visible_callback=False,
        client_terminal_state="DISCONNECTED",
        final_byte_seen=False,
        client_closed=True,
        cancellation_callback_success=False,
        completion_callback_invoked=False,
        admission_lease_released=False,
        isolated_owner_backend=True,
        unrelated_clients_share_user=False,
        owner_reviewed=True,
        operator="reviewed_owner",
        event_time_ns=0,
    ))
    c = []
    add_check(c, "no_body_public_bytes_incomplete_reason",
              "public_request_bytes_incomplete" in a_no_body["reasons"])
    add_check(c, "no_body_internal_witness_false",
              a_no_body["source_supported_internal_sequence_witness"] is False)
    add_check(c, "no_body_gate_denied",
              gate_no_body["verdict"] == "DENY_REFERENCE_PREFLIGHT"
              and "public_request_bytes_incomplete" in gate_no_body["reasons"])
    add_check(c, "no_body_read_body_boundary_present",
              "async fn read_body(req: Request, limit: usize) -> Result<Bytes, ApiError> {"
              in (H_SRC / "http.rs").read_text(encoding="utf-8"))
    new_case(cases, "public_request_bytes_incomplete", "lifecycle",
             "window cannot start before read_body completes; gate denies",
             {"reasons": a_no_body["reasons"],
              "gate": gate_no_body["verdict"]}, c)
    checks_all.extend(c)

    # ---- Case 3: complete stateless SSE + internal witness only -----------
    frames = clean_frames()
    times = [0, 20 * MS, 30 * MS, 35 * MS, 40 * MS, 40 * MS]
    clean_chunks = timed_chunks(frames, times)
    clean_receipt = sse_receipt(clean_chunks)
    ev_complete = make_evidence(
        name="complete_stateless",
        first_visible_callback=bool(clean_receipt["visible"]["has_visible"]),
        client_terminal_state=clean_receipt["terminal_state"],
        final_byte_seen=True,
        cancellation_callback_success=True,
        completion_callback_invoked=True,
        admission_lease_released=True,
        touched_engine=True,
        event_time_ns=41 * MS,
    )
    a_complete = assess_release(ev_complete)
    c = []
    add_check(c, "receipt_COMPLETE",
              clean_receipt["terminal_state"] == "COMPLETE",
              clean_receipt["terminal_state"])
    add_check(c, "receipt_visible_present",
              clean_receipt["visible"]["has_visible"] is True)
    add_check(c, "receipt_first_visible_time",
              clean_receipt["attestation"]["first_reasoning_visible_time"]
              ["client_receipt_times_ns"]["first_visible"] == 30 * MS)
    add_check(c, "receipt_denies_observable",
              clean_receipt["requested_decision"] == "DENY_INSUFFICIENT_OBSERVABLE")
    add_check(c, "internal_witness_true",
              a_complete["source_supported_internal_sequence_witness"] is True)
    add_check(c, "public_release_proof_false",
              a_complete["public_observable_release_proof"] is False
              and a_complete["all_work_released_proven_from_public_evidence"] is False)
    add_check(c, "public_status_internal_only",
              a_complete["public_release_proof_status"]
              == "INTERNAL_SEQUENCE_WITNESS_ONLY_NOT_PUBLIC")
    add_check(c, "complete_unknown_fields_all_unknown",
              set(a_complete["unknown_fields"]) == set(UNKNOWN_FIELD_NAMES)
              and all(v["status"] == "UNKNOWN"
                      for v in a_complete["unknown_fields"].values()))
    add_check(c, "complete_reasons_empty", a_complete["reasons"] == [],
              a_complete["reasons"])
    new_case(cases, "sse_complete_stateless", "client+release",
             "COMPLETE; D267 denies observable; internal witness only; 17 unknown",
             {"terminal": clean_receipt["terminal_state"],
              "decision": clean_receipt["requested_decision"],
              "internal_witness": a_complete["source_supported_internal_sequence_witness"],
              "reasons": a_complete["reasons"]}, c)
    checks_all.extend(c)

    # ---- Case 3: complete session stream is parked after callback --------
    ev_parked = make_evidence(
        name="complete_session_parked",
        session_requested=True,
        parked_after_completion=True,
        cancellation_callback_success=False,
        completion_callback_invoked=True,
        admission_lease_released=False,
        touched_engine=True,
        event_time_ns=41 * MS,
    )
    a_parked = assess_release(ev_parked)
    c = []
    add_check(c, "parked_internal_witness_false",
              a_parked["source_supported_internal_sequence_witness"] is False)
    add_check(c, "parked_reason",
              "parked_session_retains_engine_sequence_and_lease" in a_parked["reasons"],
              a_parked["reasons"])
    add_check(c, "session_reason",
              "session_requested_parking_possible" in a_parked["reasons"])
    add_check(c, "parked_lease_not_released",
              "admission_lease_not_released" in a_parked["reasons"])
    add_check(c, "parked_final_byte_not_release_proof",
              ev_parked["final_byte_seen"] is True
              and a_parked["public_observable_release_proof"] is False)
    new_case(cases, "complete_session_parked", "release",
             "final byte not proof; parked retains seq+lease",
             {"reasons": a_parked["reasons"]}, c)
    checks_all.extend(c)

    # ---- Case 4: disconnected before final byte (same last byte value) ----
    complete_bytes = b"".join(frames)
    cut_bytes = complete_bytes[:-1]
    before_receipt = sse_receipt(whole_chunks([cut_bytes], 1000))
    ev_before = make_evidence(
        name="disconnect_before_final_byte",
        first_visible_callback=bool(before_receipt["visible"]["has_visible"]),
        client_terminal_state=before_receipt["terminal_state"],
        final_byte_seen=False,
        partial_trailing_bytes=before_receipt["partial_trailing_bytes"],
        client_closed=True,
        client_closed_after_final_byte=False,
        cancel_flag_set=True,
        cancellation_callback_success=False,
        completion_callback_invoked=False,
        admission_lease_released=False,
        event_time_ns=41 * MS,
    )
    a_before = assess_release(ev_before)
    c = []
    add_check(c, "same_last_byte_value",
              complete_bytes[-1:] == cut_bytes[-1:] == b"\n"
              and len(complete_bytes) == len(cut_bytes) + 1)
    add_check(c, "before_terminal_DISCONNECTED",
              before_receipt["terminal_state"] == "DISCONNECTED",
              before_receipt["terminal_state"])
    add_check(c, "before_partial_trailing_positive",
              before_receipt["partial_trailing_bytes"] > 0)
    add_check(c, "before_reason_incomplete_frame",
              "disconnect_incomplete_trailing_frame"
              in before_receipt["decision_reasons"],
              before_receipt["decision_reasons"])
    add_check(c, "before_client_close_reason",
              "client_close_no_release_witness" in a_before["reasons"])
    add_check(c, "before_internal_witness_false",
              a_before["source_supported_internal_sequence_witness"] is False)
    add_check(c, "before_visible_partial_answer",
              ev_before["first_visible_callback"] is True
              and before_receipt["terminal_state"] != "COMPLETE")
    new_case(cases, "disconnect_before_final_byte", "negative",
             "DISCONNECTED; partial trailing; client close sets cancel only",
             {"terminal": before_receipt["terminal_state"],
              "partial": before_receipt["partial_trailing_bytes"],
              "reasons": a_before["reasons"]}, c)
    checks_all.extend(c)

    # ---- Case 5: client close after final byte ----------------------------
    after_receipt = sse_receipt(clean_chunks)
    ev_after = make_evidence(
        name="disconnect_after_final_byte",
        first_visible_callback=True,
        client_terminal_state=after_receipt["terminal_state"],
        final_byte_seen=True,
        partial_trailing_bytes=0,
        client_closed=True,
        client_closed_after_final_byte=True,
        cancel_flag_set=True,
        cancellation_callback_success=True,
        completion_callback_invoked=True,
        admission_lease_released=True,
        event_time_ns=60 * MS,
    )
    a_after = assess_release(ev_after)
    c = []
    add_check(c, "after_terminal_COMPLETE",
              after_receipt["terminal_state"] == "COMPLETE")
    add_check(c, "after_partial_zero",
              after_receipt["partial_trailing_bytes"] == 0)
    add_check(c, "after_close_not_incomplete_reason",
              "disconnect_incomplete_trailing_frame"
              not in after_receipt["decision_reasons"])
    add_check(c, "after_distinction_recorded",
              "client_closed_after_final_byte" in a_after["distinctions"])
    add_check(c, "after_not_before_reason",
              "client_close_no_release_witness" not in a_after["reasons"],
              a_after["reasons"])
    add_check(c, "after_no_public_proof",
              a_after["public_observable_release_proof"] is False
              and all(v["status"] == "UNKNOWN"
                      for v in a_after["unknown_fields"].values()))
    new_case(cases, "disconnect_after_final_byte", "negative",
             "COMPLETE after final byte; close-after is not release proof",
             {"terminal": after_receipt["terminal_state"],
              "distinctions": a_after["distinctions"],
              "reasons": a_after["reasons"]}, c)
    checks_all.extend(c)

    # ---- Case 6: last visible event then silence before final byte --------
    partial_frames = [role_chunk(),
                      delta_chunk({"reasoning_content": REASONING}),
                      delta_chunk({"content": CONTENT})]
    partial_receipt = sse_receipt(whole_chunks([b"".join(partial_frames)], 1000))
    ev_after_last_visible = make_evidence(
        name="disconnect_after_last_visible",
        first_visible_callback=bool(partial_receipt["visible"]["has_visible"]),
        client_terminal_state=partial_receipt["terminal_state"],
        final_byte_seen=False,
        partial_trailing_bytes=partial_receipt["partial_trailing_bytes"],
        client_closed=True,
        cancel_flag_set=True,
        no_further_output=True,
        cancellation_callback_success=False,
        completion_callback_invoked=False,
        admission_lease_released=False,
        event_time_ns=50 * MS,
    )
    a_last_visible = assess_release(ev_after_last_visible)
    c = []
    add_check(c, "last_visible_terminal_DISCONNECTED",
              partial_receipt["terminal_state"] == "DISCONNECTED")
    add_check(c, "last_visible_present",
              partial_receipt["visible"]["has_visible"] is True
              and partial_receipt["visible"]["content_text"] == CONTENT)
    add_check(c, "last_visible_missing_done_finish",
              "disconnect_missing_done" in partial_receipt["decision_reasons"]
              and "disconnect_missing_finish" in partial_receipt["decision_reasons"])
    add_check(c, "last_visible_no_release_proof",
              a_last_visible["source_supported_internal_sequence_witness"] is False
              and "client_close_no_release_witness" in a_last_visible["reasons"])
    add_check(c, "last_visible_no_further_output_milestone",
              a_last_visible["milestones"]["no_further_output"] is True
              and a_last_visible["milestones"]["first_visible_callback"] is True)
    new_case(cases, "disconnect_after_last_visible_before_final", "negative",
             "visible partial answer then disconnect; no release proof",
             {"terminal": partial_receipt["terminal_state"],
              "reasons": a_last_visible["reasons"]}, c)
    checks_all.extend(c)

    # ---- Case 7: terminal idle timeout error frame ------------------------
    idle_frames = [role_chunk(),
                   delta_chunk({"reasoning_content": REASONING}),
                   delta_chunk({"content": CONTENT}),
                   error_frame("stream idle timeout", "timeout", 504)]
    idle_receipt = sse_receipt(whole_chunks([b"".join(idle_frames)], 1000))
    ev_idle = make_evidence(
        name="stream_idle_timeout",
        first_visible_callback=True,
        client_terminal_state=idle_receipt["terminal_state"],
        final_byte_seen=False,
        cancel_flag_set=True,
        terminal_timeout=True,
        timeout_kind="stream_idle_timeout",
        cancellation_callback_success=False,
        completion_callback_invoked=False,
        admission_lease_released=False,
        event_time_ns=CLEANUP_BOUND_NS,
        window_end_ns=CLEANUP_BOUND_NS,
    )
    a_idle = assess_release(ev_idle)
    c = []
    add_check(c, "idle_terminal_INTERRUPTED",
              idle_receipt["terminal_state"] == "INTERRUPTED_ERROR_FRAME")
    add_check(c, "idle_error_preserved",
              idle_receipt["error_frames"][0]["message"] == "stream idle timeout"
              and idle_receipt["error_frames"][0]["code"] == 504)
    add_check(c, "idle_timeout_reason",
              "terminal_timeout:stream_idle_timeout" in a_idle["reasons"])
    add_check(c, "idle_event_open_edge_outside",
              a_idle["window"]["event_inside"] is False)
    add_check(c, "idle_internal_witness_false",
              a_idle["source_supported_internal_sequence_witness"] is False)
    new_case(cases, "terminal_stream_idle_timeout", "negative",
             "INTERRUPTED_ERROR_FRAME timeout 504; no release proof",
             {"terminal": idle_receipt["terminal_state"],
              "error": idle_receipt["error_frames"][0],
              "reasons": a_idle["reasons"]}, c)
    checks_all.extend(c)

    # ---- Case 8: backend timeout error frame distinguished -----------------
    backend_frames = [role_chunk(),
                      delta_chunk({"reasoning_content": REASONING}),
                      delta_chunk({"content": CONTENT}),
                      error_frame("model backend timed out", "timeout", 504)]
    backend_receipt = sse_receipt(whole_chunks([b"".join(backend_frames)], 1000))
    ev_backend_timeout = make_evidence(
        name="backend_timeout",
        first_visible_callback=True,
        client_terminal_state=backend_receipt["terminal_state"],
        final_byte_seen=False,
        cancel_flag_set=True,
        terminal_timeout=True,
        timeout_kind="backend_timeout",
        cancellation_callback_success=False,
        completion_callback_invoked=False,
        admission_lease_released=False,
        event_time_ns=50 * MS,
    )
    a_backend_timeout = assess_release(ev_backend_timeout)
    c = []
    add_check(c, "backend_terminal_INTERRUPTED",
              backend_receipt["terminal_state"] == "INTERRUPTED_ERROR_FRAME")
    add_check(c, "backend_error_message_preserved",
              backend_receipt["error_frames"][0]["message"] == "model backend timed out")
    add_check(c, "timeout_sources_distinct",
              idle_receipt["error_frames"][0]["message"]
              != backend_receipt["error_frames"][0]["message"]
              and "terminal_timeout:backend_timeout" in a_backend_timeout["reasons"])
    add_check(c, "backend_timeout_not_complete",
              backend_receipt["terminal_state"] != "COMPLETE")
    new_case(cases, "terminal_backend_timeout", "negative",
             "backend timeout error frame distinct from idle timeout",
             {"terminal": backend_receipt["terminal_state"],
              "error": backend_receipt["error_frames"][0],
              "reasons": a_backend_timeout["reasons"]}, c)
    checks_all.extend(c)

    # ---- Case 9: Armor cancel grace after last visible event --------------
    armor_timeout_receipt = sse_receipt(whole_chunks([
        b"".join([role_chunk(), delta_chunk({"reasoning_content": REASONING}),
                  delta_chunk({"content": CONTENT}),
                  error_frame("Tool Armor timed out", "service_unavailable", 503)])
    ], 1000))
    ev_armor_timeout = make_evidence(
        name="armor_timeout_grace",
        first_visible_callback=True,
        client_terminal_state=armor_timeout_receipt["terminal_state"],
        final_byte_seen=False,
        cancel_flag_set=True,
        terminal_timeout=True,
        timeout_kind="armor_timeout_grace",
        armor_timeout_grace_exceeded=True,
        cancellation_callback_success=False,
        completion_callback_invoked=False,
        admission_lease_released=False,
        event_time_ns=50 * MS,
    )
    a_armor_timeout = assess_release(ev_armor_timeout)
    c = []
    add_check(c, "armor_timeout_terminal_INTERRUPTED",
              armor_timeout_receipt["terminal_state"] == "INTERRUPTED_ERROR_FRAME")
    add_check(c, "armor_timeout_grace_reason",
              "armor_worker_may_outlive_cancel_grace" in a_armor_timeout["reasons"])
    add_check(c, "armor_grace_bound_100ms",
              ARMOR_CANCEL_GRACE_NS == 100 * MS
              and "const ARMOR_CANCEL_GRACE_MS: u64 = 100;"
              in (H_SRC / "http.rs").read_text(encoding="utf-8"))
    add_check(c, "armor_timeout_no_release_proof",
              a_armor_timeout["source_supported_internal_sequence_witness"] is False)
    new_case(cases, "armor_timeout_cancel_grace", "negative",
             "Armor timeout waits 100ms grace; worker may outlive; error frame denies",
             {"terminal": armor_timeout_receipt["terminal_state"],
              "reasons": a_armor_timeout["reasons"]}, c)
    checks_all.extend(c)

    # ---- Case 10: reasoning-only stream (no first visible callback) -------
    reasoning_only_frames = [role_chunk(),
                             delta_chunk({"reasoning_content": REASONING}),
                             finish_chunk("stop"), usage_chunk(),
                             DONE]
    reasoning_only_receipt = sse_receipt(
        whole_chunks([b"".join(reasoning_only_frames)], 1000))
    ev_reasoning = make_evidence(
        name="reasoning_only",
        first_visible_callback=bool(reasoning_only_receipt["visible"]["has_visible"]),
        client_terminal_state=reasoning_only_receipt["terminal_state"],
        final_byte_seen=True,
        event_time_ns=50 * MS,
    )
    a_reasoning = assess_release(ev_reasoning)
    c = []
    add_check(c, "reasoning_MISSING_VISIBLE",
              reasoning_only_receipt["terminal_state"] == "MISSING_VISIBLE")
    add_check(c, "reasoning_only_cap_reason",
              "reasoning_only_cap" in reasoning_only_receipt["decision_reasons"])
    add_check(c, "reasoning_first_visible_absent_reason",
              "first_visible_callback_absent" in a_reasoning["reasons"])
    add_check(c, "reasoning_unknown_fields_still_unknown",
              all(v["status"] == "UNKNOWN"
                  for v in a_reasoning["unknown_fields"].values()))
    new_case(cases, "reasoning_only_no_visible", "negative",
             "MISSING_VISIBLE; no first visible callback; deny",
             {"terminal": reasoning_only_receipt["terminal_state"],
              "reasons": a_reasoning["reasons"]}, c)
    checks_all.extend(c)

    # ---- Case 11: tool call first visible callback + allow receipt gate ---
    tool_frames = clean_frames(with_tool=True)
    tool_receipt = sse_receipt(whole_chunks([b"".join(tool_frames)], 1000))
    c = []
    add_check(c, "tool_terminal_COMPLETE",
              tool_receipt["terminal_state"] == "COMPLETE")
    add_check(c, "tool_visible_present",
              tool_receipt["visible"]["has_visible"] is True
              and len(tool_receipt["visible"]["tool_calls"]) == 1)
    add_check(c, "tool_first_visible_time_set",
              tool_receipt["attestation"]["first_reasoning_visible_time"]
              ["client_receipt_times_ns"]["first_tool"] == 1000
              and tool_receipt["attestation"]["first_reasoning_visible_time"]
              ["client_receipt_times_ns"]["first_visible"] == 1000)
    add_check(c, "tool_id_preserved",
              tool_receipt["visible"]["tool_calls"][0]["id"] == TOOL_ID)
    ev_tool = make_evidence(
        name="tool_first_visible_allow_continuation",
        first_visible_callback=True,
        guard_requested=True,
        guard_allowed=True,
        allow_receipt=True,
        allow_receipt_present=True,
        continuation_complete=True,
        task_success=True,
        event_time_ns=50 * MS,
    )
    a_tool = assess_release(ev_tool)
    add_check(c, "tool_allow_continuation_reasons_clean",
              a_tool["reasons"] == [], a_tool["reasons"])
    add_check(c, "tool_allow_receipt_milestone",
              a_tool["milestones"]["allow_receipt"] is True
              and a_tool["milestones"]["first_visible_callback"] is True)
    ev_no_allow = make_evidence(
        name="tool_no_allow_receipt",
        first_visible_callback=True,
        guard_requested=True,
        guard_allowed=True,
        allow_receipt=False,
        allow_receipt_present=False,
        continuation_complete=True,
        task_success=True,
        event_time_ns=50 * MS,
    )
    a_no_allow = assess_release(ev_no_allow)
    gate_no_allow = reference_preflight_gate(make_evidence(
        name="gate_no_allow_receipt",
        first_visible_callback=True,
        guard_requested=True,
        guard_allowed=True,
        allow_receipt=False,
        allow_receipt_present=False,
        continuation_complete=True,
        isolated_owner_backend=True,
        unrelated_clients_share_user=False,
        owner_reviewed=True,
        operator="reviewed_owner",
        event_time_ns=50 * MS,
    ))
    add_check(c, "allow_receipt_absent_reason",
              "allow_receipt_absent" in a_no_allow["reasons"],
              a_no_allow["reasons"])
    add_check(c, "allow_receipt_absent_gate_denied",
              gate_no_allow["verdict"] == "DENY_REFERENCE_PREFLIGHT"
              and "allow_receipt_absent" in gate_no_allow["reasons"])
    new_case(cases, "tool_first_visible_callback", "client+lifecycle",
             "tool call is first visible callback; allow+continuation clean",
             {"terminal": tool_receipt["terminal_state"],
              "first_visible": tool_receipt["attestation"]
              ["first_reasoning_visible_time"]["client_receipt_times_ns"],
              "reasons": a_tool["reasons"]}, c)
    checks_all.extend(c)

    # ---- Case 12: client close vs null service evidence / health only -----
    ev_close_only = make_evidence(
        name="client_close_only",
        first_visible_callback=True,
        client_terminal_state="DISCONNECTED",
        final_byte_seen=False,
        client_closed=True,
        cancel_flag_set=True,
        service_evidence_null=False,
        cancellation_callback_success=False,
        completion_callback_invoked=False,
        admission_lease_released=False,
        event_time_ns=50 * MS,
    )
    a_close_only = assess_release(ev_close_only)
    ev_null_only = make_evidence(
        name="null_service_only",
        first_visible_callback=False,
        client_terminal_state="HEALTH_ONLY",
        final_byte_seen=False,
        client_closed=False,
        service_evidence_null=True,
        cancellation_callback_success=False,
        completion_callback_invoked=False,
        admission_lease_released=False,
        event_time_ns=50 * MS,
    )
    a_null_only = assess_release(ev_null_only)
    health_evidence = {
        "health": {"status": "ok"},
        "ready": {"status": "ready", "backend": True, "armor": True, "audio": True},
    }
    health_receipt = SSE.evaluate_health_only(health_evidence)
    ev_health = make_evidence(
        name="health_only",
        first_visible_callback=False,
        client_terminal_state=health_receipt["terminal_state"],
        final_byte_seen=False,
        health_only_evidence=True,
        service_evidence_null=False,
        cancellation_callback_success=False,
        completion_callback_invoked=False,
        admission_lease_released=False,
        event_time_ns=50 * MS,
    )
    a_health = assess_release(ev_health)
    c = []
    add_check(c, "close_only_has_close_reason",
              "client_close_no_release_witness" in a_close_only["reasons"])
    add_check(c, "close_only_not_null_service_reason",
              "service_evidence_null" not in a_close_only["reasons"])
    add_check(c, "null_only_has_null_reason",
              "service_evidence_null" in a_null_only["reasons"])
    add_check(c, "null_only_not_close_reason",
              "client_close_no_release_witness" not in a_null_only["reasons"])
    add_check(c, "health_only_D267_denied",
              health_receipt["terminal_state"] == "HEALTH_ONLY"
              and health_receipt["requested_decision"] == "DENY_SERVICE_HEALTH_ONLY"
              and "service_health_not_per_rank_readiness"
              in health_receipt["absence_reasons"])
    add_check(c, "health_only_release_reason",
              "service_health_only_not_release_proof" in a_health["reasons"])
    add_check(c, "health_only_ready_no_worker_inventory",
              "per_rank_ready_inventory" in a_health["unknown_fields"]
              and a_health["unknown_fields"]["per_rank_ready_inventory"]["status"]
              == "UNKNOWN")
    new_case(cases, "client_close_vs_null_service_evidence", "negative",
             "client close, null service and health-only remain distinct denials",
             {"close_reasons": a_close_only["reasons"],
              "null_reasons": a_null_only["reasons"],
              "health_decision": health_receipt["requested_decision"],
              "health_reasons": a_health["reasons"]}, c)
    checks_all.extend(c)

    # ---- Case 13: missing worker while /ready would be true ---------------
    ev_missing_worker = make_evidence(
        name="missing_worker_ready_true",
        client_terminal_state="INTERRUPTED_ERROR_FRAME",
        final_byte_seen=False,
        worker_present=False,
        worker_broken=False,
        ready_backend=True,
        cancel_flag_set=True,
        cancellation_callback_success=False,
        completion_callback_invoked=False,
        admission_lease_released=False,
        event_time_ns=50 * MS,
    )
    a_missing_worker = assess_release(ev_missing_worker)
    c = []
    add_check(c, "ready_true_with_missing_worker_reason",
              "ready_true_with_missing_worker" in a_missing_worker["reasons"])
    add_check(c, "missing_worker_not_distinguishable_reason",
              "missing_worker_not_distinguishable_from_ready"
              in a_missing_worker["reasons"])
    add_check(c, "missing_worker_worker_field_unknown",
              a_missing_worker["unknown_fields"]["worker_thread_present"]["status"]
              == "UNKNOWN")
    add_check(c, "missing_worker_internal_witness_false",
              a_missing_worker["source_supported_internal_sequence_witness"] is False)
    add_check(c, "source_is_available_has_no_worker_check",
              "fn is_available(&self) -> bool {" in (H_SRC / "ffi.rs").read_text()
              and "worker" not in "\n".join(
                  (H_SRC / "ffi.rs").read_text().splitlines()[4787:4801]))
    new_case(cases, "missing_worker_ready_true", "negative",
             "missing worker can coexist with ready=true; no release proof",
             {"reasons": a_missing_worker["reasons"],
              "ready_backend": ev_missing_worker["ready_backend"]}, c)
    checks_all.extend(c)

    # ---- Case 14: late rank agreement and half-open window boundary -------
    ev_late = make_evidence(
        name="late_rank_agreement_at_end",
        late_rank_agreement=True,
        rank_agreement_observable=False,
        event_time_ns=CLEANUP_BOUND_NS,
        window_start_ns=0,
        window_end_ns=CLEANUP_BOUND_NS,
    )
    a_late = assess_release(ev_late)
    c = []
    add_check(c, "late_rank_unobservable_reason",
              "late_rank_agreement_unobservable" in a_late["reasons"])
    add_check(c, "late_rank_field_unknown",
              a_late["unknown_fields"]["rank_agreement_state"]["status"] == "UNKNOWN"
              and a_late["unknown_fields"]["late_rank_agreement_time"]["status"]
              == "UNKNOWN")
    add_check(c, "window_inside_end_minus_1",
              in_half_open_window(CLEANUP_BOUND_NS - 1, 0, CLEANUP_BOUND_NS) is True)
    add_check(c, "window_end_open_excluded",
              in_half_open_window(CLEANUP_BOUND_NS, 0, CLEANUP_BOUND_NS) is False)
    add_check(c, "window_after_end_excluded",
              in_half_open_window(CLEANUP_BOUND_NS + 1, 0, CLEANUP_BOUND_NS) is False)
    add_check(c, "window_before_start_excluded",
              in_half_open_window(-1, 0, CLEANUP_BOUND_NS) is False)
    add_check(c, "late_event_outside_window",
              a_late["window"]["event_inside"] is False
              and "event_at_or_after_open_window_end" in a_late["reasons"])
    ev_short = make_evidence(
        name="short_window",
        event_time_ns=1,
        window_start_ns=0,
        window_end_ns=CLEANUP_BOUND_NS - 1,
    )
    a_short = assess_release(ev_short)
    add_check(c, "short_window_censored",
              a_short["window"]["censored"] is True
              and "window_censored_short" in a_short["reasons"])
    add_check(c, "cleanup_bound_is_120s_default",
              CLEANUP_BOUND_NS == 120 * SEC
              and "stream_idle_timeout: Duration::from_secs(120),"
              in (H_SRC / "http.rs").read_text())
    add_check(c, "keepalive_is_15s_default",
              KEEPALIVE_NS == 15 * SEC
              and "stream_keepalive: Duration::from_secs(15),"
              in (H_SRC / "http.rs").read_text())
    add_check(c, "late_rank_internal_witness_present",
              a_late["source_supported_internal_sequence_witness"] is True)
    new_case(cases, "late_rank_agreement_and_window_boundary", "negative+math",
             "late rank agreement unobservable; [start,end) excludes end",
             {"reasons": a_late["reasons"],
              "window": a_late["window"]}, c)
    checks_all.extend(c)

    # ---- Case 15: task true but missing guard continuation ----------------
    pos_tape = make_tape(full_continuation=True)
    pos_eo = D253_INTEGRATE.event_order(pos_tape)
    pos_task = task_join(pos_tape, client_visible=True)
    miss_tape = make_tape(full_continuation=False)
    miss_eo = D253_INTEGRATE.event_order(miss_tape)
    miss_task = task_join(miss_tape, client_visible=True)
    c = []
    add_check(c, "positive_tape_missing_allow_empty",
              pos_eo["missing_allow"] == [], pos_eo["missing_allow"])
    add_check(c, "positive_tape_checks_all_ok",
              all(x["ok"] for x in pos_eo["checks"]),
              [x["name"] for x in pos_eo["checks"] if not x["ok"]])
    add_check(c, "positive_task_join_eligible",
              pos_task["verdict"] == "ELIGIBLE_TASK_QUALIFIED_SYNTHETIC_ONLY"
              and pos_task["continuation_complete"] is True
              and pos_task["unknown"]["real_guarded_unknown"] == [])
    add_check(c, "missing_tape_requires_four_continuation_fields",
              miss_eo["missing_allow"] == list(CONTINUATION_KINDS),
              miss_eo["missing_allow"])
    add_check(c, "missing_tape_task_outcome_TRUE",
              miss_task["task_outcome"] == "TRUE"
              and miss_task["task_success_field_present"] is True
              and miss_task["task_success_value"] is True)
    expected_reason = ("tool_allowed_without_continuation:missing="
                       + ",".join(CONTINUATION_KINDS))
    add_check(c, "missing_tape_task_join_denies_exact_reason",
              miss_task["verdict"] == "DENY_TASK_INELIGIBLE"
              and miss_task["primary_reason"] == expected_reason,
              {"verdict": miss_task["verdict"],
               "primary_reason": miss_task["primary_reason"],
               "expected": expected_reason})
    add_check(c, "missing_tape_continuation_unknown_separate",
              miss_task["unknown"]["real_guarded_unknown"] == ["continuation_unknown"]
              and miss_task["unknown"]["visible_unknown"] == [])
    add_check(c, "missing_tape_not_task_outcome_failure",
              not any(r.startswith("task_outcome_") for r in miss_task["reasons"]),
              miss_task["reasons"])
    add_check(c, "missing_tape_guard_allowed_and_receipt_present",
              "guard_decision" in {e["kind"] for e in miss_tape
                                   if e["request"].endswith("allow")}
              and "guarded_tool_receipt" in {e["kind"] for e in miss_tape
                                             if e["request"].endswith("allow")})
    new_case(cases, "task_true_missing_guard_continuation", "negative+guard",
             "task_success=true plus allow receipt but missing continuation -> deny exact",
             {"positive": pos_task["verdict"],
              "missing_outcome": miss_task["task_outcome"],
              "missing_verdict": miss_task["verdict"],
              "missing_primary": miss_task["primary_reason"],
              "missing_allow": miss_eo["missing_allow"]}, c)
    checks_all.extend(c)

    # ---- Case 16: reference-only preflight gate ---------------------------
    base_gate_ev = make_evidence(
        name="gate_positive",
        isolated_owner_backend=True,
        unrelated_clients_share_user=False,
        owner_reviewed=True,
        operator="reviewed_owner",
        agent_approved=False,
        source_pins_verified=True,
        event_time_ns=60 * MS,
    )
    gate_ok = reference_preflight_gate(base_gate_ev)
    shared = reference_preflight_gate(make_evidence(
        name="gate_shared",
        isolated_owner_backend=False,
        unrelated_clients_share_user=True,
        owner_reviewed=True,
        operator="reviewed_owner",
        event_time_ns=60 * MS,
    ))
    unreviewed = reference_preflight_gate(make_evidence(
        name="gate_unreviewed",
        isolated_owner_backend=True,
        unrelated_clients_share_user=False,
        owner_reviewed=False,
        operator="agent",
        agent_approved=False,
        event_time_ns=60 * MS,
    ))
    cleanup = reference_preflight_gate(make_evidence(
        name="gate_cleanup",
        isolated_owner_backend=True,
        unrelated_clients_share_user=False,
        owner_reviewed=True,
        operator="reviewed_owner",
        global_cleanup_used=True,
        event_time_ns=60 * MS,
    ))
    gate_missing_worker = reference_preflight_gate(make_evidence(
        name="gate_missing_worker",
        isolated_owner_backend=True,
        unrelated_clients_share_user=False,
        owner_reviewed=True,
        operator="reviewed_owner",
        worker_present=False,
        completion_callback_invoked=False,
        cancellation_callback_success=False,
        admission_lease_released=False,
        client_terminal_state="INTERRUPTED_ERROR_FRAME",
        final_byte_seen=False,
        event_time_ns=60 * MS,
    ))
    gate_parked = reference_preflight_gate(make_evidence(
        name="gate_parked",
        isolated_owner_backend=True,
        unrelated_clients_share_user=False,
        owner_reviewed=True,
        operator="reviewed_owner",
        session_requested=True,
        parked_after_completion=True,
        admission_lease_released=False,
        cancellation_callback_success=False,
        event_time_ns=60 * MS,
    ))
    gate_guard_missing = reference_preflight_gate(make_evidence(
        name="gate_guard_missing",
        isolated_owner_backend=True,
        unrelated_clients_share_user=False,
        owner_reviewed=True,
        operator="reviewed_owner",
        guard_requested=True,
        guard_allowed=True,
        allow_receipt_present=True,
        continuation_complete=False,
        event_time_ns=60 * MS,
    ))
    c = []
    add_check(c, "gate_positive_allowed",
              gate_ok["verdict"]
              == "ALLOW_OWNER_ONLY_ISOLATED_REFERENCE_PREFLIGHT_SYNTHETIC_ONLY",
              gate_ok["verdict"])
    add_check(c, "gate_positive_claims",
              gate_ok["claims"]["synthetic_only"] is True
              and gate_ok["claims"]["authorized"] is False
              and gate_ok["claims"]["qualified"] is False
              and gate_ok["claims"]["agent_approved"] is False)
    add_check(c, "gate_positive_owner_sole_operator",
              gate_ok["owner_sole_operator"] is True
              and gate_ok["agent_approved"] is False)
    add_check(c, "gate_positive_all_work_release_claim_false",
              gate_ok["all_work_released_claim_allowed"] is False
              and gate_ok["release_scope"]
              == "isolated_owner_process_teardown_only_no_shared_clients")
    add_check(c, "gate_positive_unknown_fields_all_unknown",
              len(gate_ok["unknown_fields"]) == 17
              and all(v["status"] == "UNKNOWN"
                      for v in gate_ok["unknown_fields"].values()))
    add_check(c, "gate_shared_denied",
              shared["verdict"] == "DENY_REFERENCE_PREFLIGHT"
              and "not_isolated_dedicated_backend" in shared["reasons"]
              and "unrelated_clients_share_scope" in shared["reasons"])
    add_check(c, "gate_unreviewed_denied",
              unreviewed["verdict"] == "DENY_REFERENCE_PREFLIGHT"
              and "owner_review_required" in unreviewed["reasons"])
    add_check(c, "gate_cleanup_denied",
              cleanup["verdict"] == "DENY_REFERENCE_PREFLIGHT"
              and "cleanup_would_touch_unrelated_clients" in cleanup["reasons"])
    add_check(c, "gate_missing_worker_denied",
              gate_missing_worker["verdict"] == "DENY_REFERENCE_PREFLIGHT"
              and any("missing_worker" in r for r in gate_missing_worker["reasons"]))
    add_check(c, "gate_parked_denied",
              gate_parked["verdict"] == "DENY_REFERENCE_PREFLIGHT"
              and any("parked" in r for r in gate_parked["reasons"]))
    add_check(c, "gate_guard_missing_denied",
              gate_guard_missing["verdict"] == "DENY_REFERENCE_PREFLIGHT"
              and "task_true_missing_guard_continuation"
              in gate_guard_missing["reasons"])
    new_case(cases, "reference_preflight_gate", "gate",
             "isolated reviewed owner positive; shared/unreviewed/purge/worker/parked/guard denied",
             {"allow": gate_ok["verdict"], "shared": shared["verdict"],
              "unreviewed": unreviewed["verdict"], "cleanup": cleanup["verdict"],
              "missing_worker": gate_missing_worker["verdict"],
              "parked": gate_parked["verdict"],
              "guard_missing": gate_guard_missing["verdict"]}, c)
    checks_all.extend(c)

    # ---- Case 17: exact unknown field set and claim rejection -------------
    receipt_text = json.dumps(clean_receipt, sort_keys=True)
    health_text = json.dumps(health_receipt, sort_keys=True)
    c = []
    add_check(c, "unknown_fields_unique_and_17",
              len(UNKNOWN_FIELD_NAMES) == 17
              and len(set(UNKNOWN_FIELD_NAMES)) == 17)
    add_check(c, "unknown_fields_all_have_anchor_and_why",
              all(e.get("anchor") and e.get("why")
                  for e in RELEASE_PROOF_UNKNOWN_FIELDS))
    add_check(c, "client_receipt_contains_no_release_fields",
              all(name not in receipt_text for name in UNKNOWN_FIELD_NAMES))
    add_check(c, "health_receipt_contains_no_release_fields",
              all(name not in health_text for name in UNKNOWN_FIELD_NAMES))
    add_check(c, "complete_assessment_has_exact_field_set",
              set(a_complete["unknown_fields"]) == set(UNKNOWN_FIELD_NAMES)
              and all(v["status"] == "UNKNOWN"
                      for v in a_complete["unknown_fields"].values()))
    claim_failures = []
    for name in UNKNOWN_FIELD_NAMES:
        ev_claim = make_evidence(observed_known_fields=[name], event_time_ns=60 * MS)
        res_claim = assess_release(ev_claim)
        gate_claim = reference_preflight_gate(make_evidence(
            observed_known_fields=[name], event_time_ns=60 * MS,
            isolated_owner_backend=True, unrelated_clients_share_user=False,
            owner_reviewed=True, operator="reviewed_owner"))
        ok = (("unknown_field_claimed_known:" + name) in res_claim["reasons"]
              and res_claim["unknown_fields"][name]["status"] == "CLAIMED_KNOWN_INVALID"
              and ("unknown_field_claimed_known:" + name) in gate_claim["reasons"])
        if not ok:
            claim_failures.append(name)
    add_check(c, "all_unknown_field_claims_rejected", claim_failures == [],
              claim_failures)
    answer = reference_window_answer()
    add_check(c, "reference_window_answer_public_no",
              answer["original_reference_window_public_release_proof"] is False
              and answer["existing_source_supported_public_way"] is False
              and answer["existing_source_supported_internal_sequence_witness"] is True)
    add_check(c, "reference_window_unknown_count",
              answer["unknown_field_count"] == 17)
    add_check(c, "cleanup_paths_no_unrelated_required",
              any(p["path"].startswith("global FfiBackend")
                  and p["touches_unrelated_clients"] is True for p in answer["cleanup_paths"])
              and any(p["path"].startswith("per-user purge")
                      and p["touches_unrelated_clients"] is True
                      for p in answer["cleanup_paths"]))
    new_case(cases, "exact_unknown_field_set", "unknown",
             "17 exact release fields unknown; any claimed-known rejected",
             {"unknown_fields": UNKNOWN_FIELD_NAMES,
              "reference_window_answer": answer}, c)
    checks_all.extend(c)

    # ---- Case 18: required milestone coverage -----------------------------
    milestone_checks = []
    all_milestone_text = json.dumps(cases, sort_keys=True) + json.dumps(
        [a_complete, a_missing_worker, a_late], sort_keys=True)
    for milestone in ("public_request_bytes_complete", "first_visible_callback",
                      "allow_receipt", "no_further_output",
                      "cancellation_callback_success", "late_rank_agreement",
                      "missing_worker"):
        ok = milestone in all_milestone_text
        add_check(milestone_checks, "milestone_present:" + milestone, ok)
    new_case(cases, "required_lifecycle_milestones", "coverage",
             "all dispatched milestones explicitly represented",
             {"milestones": ["public_request_bytes_complete",
                             "first_visible_callback", "allow_receipt",
                             "no_further_output", "cancellation_callback_success",
                             "late_rank_agreement", "missing_worker"]},
             milestone_checks)
    checks_all.extend(milestone_checks)

    return cases, checks_all


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cases, checks = run_cases()
    failures = [c for c in checks if not c["ok"]]
    answer = reference_window_answer()
    gate_positive = reference_preflight_gate(make_evidence(
        name="summary_gate_positive",
        isolated_owner_backend=True,
        unrelated_clients_share_user=False,
        owner_reviewed=True,
        operator="reviewed_owner",
        agent_approved=False,
        source_pins_verified=True,
        event_time_ns=60 * MS,
    ))
    report = {
        "schema": SCHEMA,
        "claims": dict(CLAIMS),
        "source_ok": SOURCE_OK,
        "source_anchors": SOURCE_DETAILS,
        "cases": cases,
        "totals": {
            "cases": len(cases),
            "checks": len(checks),
            "failures": len(failures),
            "ok": len(failures) == 0 and SOURCE_OK,
        },
        "reference_window_answer": answer,
        "reference_preflight_gate_summary": {
            "verdict": gate_positive["verdict"],
            "owner_sole_operator": gate_positive["owner_sole_operator"],
            "agent_approved": gate_positive["agent_approved"],
            "all_work_released_claim_allowed":
                gate_positive["all_work_released_claim_allowed"],
            "release_scope": gate_positive["release_scope"],
        },
        "milestones": ["public_request_bytes_complete", "first_visible_callback",
                       "allow_receipt", "no_further_output",
                       "cancellation_callback_success", "late_rank_agreement",
                       "missing_worker"],
        "cost_scope": "python stdlib + read-only assigned D267/D253 modules; "
                      "synthetic bytes/ticks only; no service/socket/signal",
    }
    cases_path = OUT / "cases.json"
    summary_path = OUT / "summary.txt"
    time_path = OUT / "time.txt"
    cases_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n",
                          encoding="utf-8")
    summary_lines = [
        "D306 schema=%s source_ok=%s cases=%d checks=%d failures=%d"
        % (SCHEMA, SOURCE_OK, len(cases), len(checks), len(failures)),
        "REFERENCE_WINDOW public_release_proof=%s internal_sequence_witness=%s "
        "public_way=%s unknown_fields=%d"
        % (answer["original_reference_window_public_release_proof"],
           answer["existing_source_supported_internal_sequence_witness"],
           answer["existing_source_supported_public_way"],
           answer["unknown_field_count"]),
        "GATE %s owner_sole_operator=%s agent_approved=%s "
        "all_work_released_claim_allowed=%s"
        % (gate_positive["verdict"], gate_positive["owner_sole_operator"],
           gate_positive["agent_approved"],
           gate_positive["all_work_released_claim_allowed"]),
    ]
    for case in cases:
        summary_lines.append("CASE %s ok=%s checks=%d"
                             % (case["name"], case["ok"], case["check_count"]))
    if failures:
        summary_lines.append("FAILURES " + "; ".join(
            "%s:%s" % (c["name"], c["detail"]) for c in failures[:20]))
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    elapsed_ns = time.perf_counter_ns() - START_NS
    ru = resource.getrusage(resource.RUSAGE_SELF)
    time_lines = [
        "wall_s=%.6f" % (elapsed_ns / 1e9),
        "user_s=%.6f" % ru.ru_utime,
        "sys_s=%.6f" % ru.ru_stime,
        "peak_rss_kib=%d" % ru.ru_maxrss,
        "cases_bytes=%d" % cases_path.stat().st_size,
        "summary_bytes=%d" % summary_path.stat().st_size,
        "timed_scope=import+source_checks+synthetic_generation+all_cases+"
        "cases_json+summary_write",
    ]
    time_path.write_text("\n".join(time_lines) + "\n", encoding="utf-8")
    print(summary_lines[0])
    print(summary_lines[1])
    print(summary_lines[2])
    return 0 if not failures and SOURCE_OK else 1


if __name__ == "__main__":
    sys.exit(main())
