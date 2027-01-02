#!/usr/bin/env python3
"""D310: bind acknowledged release to the owned reference request.

Development-only in-memory completion witness built from actual H cleanup
transitions (source-read only). All values, times and counts are synthetic.
No service, socket, traffic, signal, logging, compiler or upstream execution.
"""
from __future__ import annotations

import hashlib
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
    "HM_D310_CYCLE", "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"))
Q = CYCLE / "compare-v1"
H_SRC = CYCLE.parent / "reference-v8" / "control-plane" / "src"
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HM_D310_OUT", str(HERE / "out")))
D306_CONTROL = OUT / "d306_control"

SCHEMA = "halomesh-d310-release-witness-v1"
CLAIMS = {
    "synthetic_only": True,
    "authorized": False,
    "qualified": False,
    "owner_approved": False,
    "agent_approved": False,
    "evidence_level": "L2",
    "h_evidence_positive_allowed": False,
}
MS = 1_000_000
SEC = 1_000_000_000
CANCEL_WAIT_BOUND_NS = 120 * SEC
PEER_ACK_BOUND_NS = 120 * SEC
WORLD_SIZE = 3
UNKNOWN_FIELD_COUNT = 17

# ----------------------------------------------------------------------------
# At-outset input accessibility (no other workspaces accessed)
# ----------------------------------------------------------------------------
REQUIRED_INPUTS = [
    Q / "d306" / "lifecycle_model.py",
    Q / "d267" / "sse_client_adapter.py",
    Q / "d280" / "d280_join.py",
    Q / "d286" / "REPORT.md",
    Q / "md9" / "md9_task_join.py",
    H_SRC / "http.rs",
    H_SRC / "ffi.rs",
    H_SRC / "scheduler.rs",
    H_SRC / "session.rs",
]
MISSING_INPUTS = [str(p) for p in REQUIRED_INPUTS if not p.is_file()]
if MISSING_INPUTS:
    print("MISSING_INPUTS " + json.dumps(MISSING_INPUTS))
    sys.exit(2)

# ----------------------------------------------------------------------------
# Source anchors and structural absence checks (read-only H/src)
# ----------------------------------------------------------------------------
SOURCE_LINE_ANCHORS: list[tuple[str, int, str, str]] = [
    ("http.rs", 454, "async fn read_body(req: Request, limit: usize) -> Result<Bytes, ApiError> {",
     "public request bytes complete before parsing/admission"),
    ("http.rs", 431, "park_on_finish: true,", "session header requests parking"),
    ("http.rs", 234, "impl Drop for PrefixLease {", "prefix checkpoint lease guard"),
    ("http.rs", 237, "let _ = cache.release_checkpoint(self.owner, self.checkpoint_id);",
     "prefix lease drop releases checkpoint reference"),
    ("http.rs", 1217, "if success && use_prefix_cache {",
     "checkpoint publish before prefix lease drop (non-stream)"),
    ("http.rs", 1228, "drop(lease);", "prefix lease drop in non-stream completion"),
    ("http.rs", 1433, "if success && use_prefix_cache {",
     "checkpoint publish before prefix lease drop (stream)"),
    ("http.rs", 1444, "drop(lease);", "prefix lease drop in stream completion"),
    ("http.rs", 1453, "ring_for_task.finish(ring_result);",
     "completion callback finishes ring before DONE finalization"),
    ("http.rs", 1541, "struct SseState {", "client stream state"),
    ("http.rs", 1578, "impl Drop for SseState {", "client stream Drop"),
    ("http.rs", 1580, "self.cancel.store(true, Ordering::Release);",
     "Drop sets only per-request cancel flag"),
    ("http.rs", 1715, "fn fail(&mut self, message: &str, kind: &str, code: u16) {",
     "terminal fail path"),
    ("http.rs", 1716, "self.cancel.store(true, Ordering::Release);", "fail sets cancel"),
    ("http.rs", 1717, "self.ring.discard();", "fail discards unread ring slots"),
    ("http.rs", 1721, ".push_back(Bytes::from(sse_error_frame(message, kind, code)));",
     "fail queues only an error frame"),
    ("http.rs", 1830, "async fn finalize(&mut self) {", "stream finalize"),
    ("http.rs", 1838, "let result = match self.ring.take_result() {",
     "finalize waits for completion ring result"),
    ("http.rs", 1940, 'self.queue.push_back(Bytes::from("data: [DONE]\\n\\n"));',
     "DONE queued after ring result and armor gate"),
    ("http.rs", 335, "async fn ready(State(state): State<AppState>) -> (StatusCode, Json<Value>) {",
     "/ready handler"),
    ("http.rs", 346, '"backend": backend,', "/ready backend boolean"),
    ("http.rs", 347, '"armor": state.armor.is_available(),', "/ready armor boolean"),
    ("http.rs", 348, '"audio": state.audio.is_available(),', "/ready audio boolean"),
    ("ffi.rs", 56, "pub const HM_ENGINE_WORLD_SIZE: u16 = 3;", "world size constant"),
    ("ffi.rs", 111, "pub const HM_ENGINE_WORLD_RANK: u32 = 0;", "local rank-0 constant"),
    ("ffi.rs", 1200, "pub struct BackendCompletion {", "backend completion payload"),
    ("ffi.rs", 1201, "pub result: Result<BatchResult, BackendError>,",
     "completion carries only result"),
    ("ffi.rs", 1202, "pub parked: bool,", "completion carries only parked bit"),
    ("ffi.rs", 1401, "fn complete_job(mut job: Job, result: Result<BatchResult, BackendError>, parked: bool) {",
     "completion callback entry"),
    ("ffi.rs", 1403, "completion.complete(BackendCompletion { result, parked });",
     "completion callback receives result+parked only"),
    ("ffi.rs", 2345, "fn complete(self) {", "PendingCancel success path"),
    ("ffi.rs", 2350, "completion.complete(BackendCompletion {",
     "cancel completion invokes callback"),
    ("ffi.rs", 2463, "struct ParkedSeq {", "parked session entry"),
    ("ffi.rs", 2475, "lease: Option<Arc<AdmissionLease>>,",
     "ParkedSeq retains admission lease while idle"),
    ("ffi.rs", 2677, "fn call_engine_step(", "single engine step call"),
    ("ffi.rs", 2694, "let status =", "one step status value"),
    ("ffi.rs", 2863, "if let Some(entry) = self.parked.remove(&key) {",
     "expiry removes parked entry"),
    ("ffi.rs", 2865, "drop(entry);", "parked drop releases retained lease"),
    ("ffi.rs", 3134, "fn park_seq(&mut self, mut seq: ActiveSeq, result: BatchResult) -> Option<PendingCancel> {",
     "session parking entry"),
    ("ffi.rs", 3173, "complete_job(job, Ok(result), true);",
     "parked completion callback runs before ParkedSeq insert"),
    ("ffi.rs", 3193, "self.parked.insert(", "ParkedSeq retained after callback"),
    ("ffi.rs", 3241, "if seq.touched_engine && !self.broken.load(Ordering::Acquire) {",
     "touched engine terminal creates pending cancel"),
    ("ffi.rs", 3257, "fn execute_cancels(&mut self, pending: &mut Vec<PendingCancel>) -> Option<BackendError> {",
     "standalone cancel step execution"),
    ("ffi.rs", 3289, "slot.kind = HM_STEP_KIND_CANCEL;", "cancel step slot kind"),
    ("ffi.rs", 3307, "item.complete();", "complete only after cancel step status Ok"),
    ("ffi.rs", 3311, "self.broken.store(true, Ordering::Release);",
     "cancel step failure marks backend broken"),
    ("ffi.rs", 3348, "fn complete_staged_cancels(&mut self) {",
     "staged cancel completion after batch step"),
    ("ffi.rs", 3350, "item.complete();", "staged cancel completes"),
    ("ffi.rs", 3784, "fn send_cancel_only(&mut self, cancels: &[(u32, u32)]) -> Result<(), BackendError> {",
     "orphan cancel-only step"),
    ("ffi.rs", 3811, ".map_err(|status| {", "cancel-only failure maps to broken"),
    ("ffi.rs", 4681, "if seq.terminal.is_none() && seq.cancel.load(Ordering::Acquire) {",
     "worker observes per-request cancel flag"),
    ("ffi.rs", 4685, "self.drain_terminals(&mut active, &mut pending_cancels);",
     "worker drains terminals into pending cancels"),
    ("ffi.rs", 4694, "if self.execute_cancels(&mut pending_cancels).is_some() {",
     "idle worker executes pending cancels"),
    ("ffi.rs", 4750, "if !started {", "purge missing-worker path"),
    ("ffi.rs", 4777, "match rx.recv_timeout(self.purge_timeout) {",
     "purge bounded ack wait"),
    ("ffi.rs", 4780, "self.broken.store(true, Ordering::Release);",
     "purge ack timeout marks backend broken"),
    ("ffi.rs", 4867, "fn discard_parked_session(&self, key: SessionKey) {",
     "discard parked session control"),
    ("ffi.rs", 4870, ".push_control(QueueControl::DiscardSession { key });",
     "discard is async with no completion ack"),
    ("scheduler.rs", 794, "/// Shared admission reservation released when a request completes, fails, or",
     "AdmissionLease contract"),
    ("scheduler.rs", 837, "pub fn release(&self) {", "lease release entry"),
    ("scheduler.rs", 838, "if self.running_held.swap(false, Ordering::AcqRel)",
     "running slot released exactly once"),
    ("scheduler.rs", 843, "let bytes = self.kv_bytes.lock().ok().and_then(|mut guard| guard.take());",
     "reserved KV bytes released once"),
    ("scheduler.rs", 1338, "let completion_lease = lease.clone();",
     "completion driver owns lease clone"),
    ("scheduler.rs", 1339, "let driver: BackendCompletionFn = Box::new(move |outcome: BackendCompletion| {",
     "scheduler completion driver"),
    ("scheduler.rs", 1340, "if !outcome.parked {", "lease release conditional on parked"),
    ("scheduler.rs", 1341, "completion_lease.release();",
     "lease released only for non-parked completion"),
    ("scheduler.rs", 1343, "on_complete(outcome.result.map_err(SchedulerError::Backend));",
     "HTTP completion callback after lease decision"),
    ("session.rs", 8, 'pub const SESSION_HEADER: &str = "x-halomesh-session-id";',
     "session header"),
    ("session.rs", 39, "pub park_on_finish: bool,", "park flag"),
    ("session.rs", 117, "pub const DEFAULT_SESSION_TTL_SECS: u64 = 300;",
     "parked idle prefix retention TTL"),
]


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
        checks.append({"name": f"anchor:{rel}:{line_no}", "ok": ok, "detail": fact})
        details.append({"file": f"H/src/{rel}", "line": line_no, "snippet": snippet,
                        "fact": fact, "ok": ok})

    def structural(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    ffi = texts["ffi.rs"]
    http = texts["http.rs"]
    sched = texts["scheduler.rs"]

    token_block = "\n".join(ffi[274:284])
    structural("struct:ffi:HmTokenEvent_no_rank",
               "pub struct HmTokenEvent" in token_block and "rank" not in token_block,
               "HmTokenEvent carries no rank/peer field")
    step_fn = "\n".join(ffi[287:293])
    structural("struct:ffi:HmStepBatchFn_single_status",
               "pub type HmStepBatchFn" in step_fn and ") -> i32;" in step_fn,
               "step_batch returns one c_int status, no per-rank result")
    batch_block = "\n".join(ffi[184:203])
    structural("struct:ffi:HmStepBatch_shared_no_ack",
               "pub struct HmStepBatch" in batch_block
               and "world_size: u16" in batch_block
               and "ack" not in batch_block.lower(),
               "one HmStepBatch sent to all ranks; no per-rank ack field")
    comp_block = "\n".join(ffi[1199:1204])
    structural("struct:ffi:BackendCompletion_no_generation_or_rank",
               "pub struct BackendCompletion" in comp_block
               and "generation" not in comp_block.lower()
               and "rank" not in comp_block.lower()
               and "peer" not in comp_block.lower(),
               "completion payload has no request generation or peer ack")
    ready_block = "\n".join(http[343:349])
    structural("struct:http:ready_only_backend_armor_audio",
               '"backend": backend' in ready_block and '"armor"' in ready_block
               and '"audio"' in ready_block
               and all(w not in ready_block.lower()
                       for w in ("worker", "rank", "active", "parked", "running")),
               "/ready has only backend/armor/audio booleans")
    parked_block = "\n".join(ffi[2462:2477])
    structural("struct:ffi:ParkedSeq_holds_admission_lease",
               "struct ParkedSeq" in parked_block
               and "lease: Option<Arc<AdmissionLease>>" in parked_block,
               "idle parked prefix retains AdmissionLease")
    cancel_block = "\n".join(ffi[3256:3328])
    structural("struct:ffi:execute_cancels_complete_after_ok",
               "HM_STEP_KIND_CANCEL" in cancel_block
               and "match status" in cancel_block
               and "Ok(()) =>" in cancel_block
               and "item.complete();" in cancel_block,
               "cancel completion only on Ok(()) step status")
    cancel_only = "\n".join(ffi[3783:3817])
    structural("struct:ffi:send_cancel_only_no_completion_ack",
               "fn send_cancel_only" in cancel_only
               and ".complete(" not in cancel_only,
               "orphan cancel-only has no per-request completion callback")
    driver_block = "\n".join(sched[1337:1344])
    structural("struct:scheduler:lease_release_only_when_not_parked",
               "if !outcome.parked" in driver_block
               and "completion_lease.release();" in driver_block
               and "on_complete(" in driver_block,
               "parked completion skips lease release before HTTP callback")
    return all(c["ok"] for c in checks), checks, details


SOURCE_OK, SOURCE_CHECKS, SOURCE_DETAILS = verify_source()

# ----------------------------------------------------------------------------
# Evidence classes: public vs private metadata vs absent in H
# ----------------------------------------------------------------------------
PUBLIC_FIELDS = [
    "public_done_seen", "public_ready_backend", "public_ready_armor",
    "public_ready_audio", "public_idle_socket_snapshot", "public_error_frame",
    "public_health_only", "disconnect_after_last_byte",
]
PRIVATE_METADATA_FIELDS = [
    "admitted", "touched_engine", "session_requested", "park_on_finish",
    "request_generation", "admitted_generation", "completion_receipt_generation",
    "completion_receipt_role", "output_bound_to_generation",
    "accepted_output_tokens", "final_output_tokens", "final_flag_seen",
    "sink_rejected", "cancel_flag_set", "cancel_phase", "cancel_wait_started",
    "cancel_wait_deadline_ns", "cancel_ack_time_ns",
    "cancel_wait_completed_before_deadline", "cancel_wait_abandoned",
    "staged_cancel_completed", "cancel_step_status_ok",
    "backend_completion_callback_invoked", "backend_completion_parked",
    "backend_step_status_ok", "backend_broken",
    "admission_lease_running_held", "admission_lease_kv_bytes_held",
    "admission_lease_released", "prefix_lease_dropped",
    "prefix_checkpoint_retained", "lease_retained_by_idle_prefix",
    "parked_count", "owned_active_count", "queue_depth", "queue_empty",
    "orphan_cancel_pending", "discard_async_no_ack",
    "forced_close", "forced_close_kind", "global_cleanup",
    "unrelated_clients_present",
]
MISSING_IN_H_FIELDS = [
    "peer_acknowledgement", "peer_ack_generation", "peer_ack_time_ns",
    "per_rank_acknowledgement", "late_acknowledgement_time",
]
EVIDENCE_CLASSES = {
    **{f: "PUBLIC" for f in PUBLIC_FIELDS},
    **{f: "PRIVATE_METADATA" for f in PRIVATE_METADATA_FIELDS},
    **{f: "MISSING_IN_H" for f in MISSING_IN_H_FIELDS},
}


def make_witness(**over: Any) -> dict[str, Any]:
    w: dict[str, Any] = {
        "decision_source": "SYNTHETIC_DECISION",
        "role": "owned_reference_request",
        "request_generation": 1,
        "admitted_generation": 1,
        "completion_receipt_role": "backend_completion",
        "completion_receipt_generation": 1,
        "peer_ack_role": "peer_ack",
        "peer_ack_generation": 1,
        "peer_ack_source": "SYNTHETIC_PRIVATE",
        "peer_acknowledgement": "ACKNOWLEDGED",
        "peer_ack_time_ns": 4 * MS,
        "peer_ack_deadline_ns": PEER_ACK_BOUND_NS,
        "per_rank_acknowledgement": [True, True, True],
        "world_size": WORLD_SIZE,
        "receipt_stale": False,
        "seq_reused_across_generation": False,
        "output_bound_to_generation": True,
        "public_request_bytes_complete": True,
        "admitted": True,
        "disconnect_phase": "none",
        "disconnect_after_last_byte": False,
        "cancel_flag_set": False,
        "touched_engine": True,
        "session_requested": False,
        "park_on_finish": False,
        "accepted_output_tokens": 2,
        "final_output_tokens": 2,
        "final_flag_seen": True,
        "sink_rejected": False,
        "cancel_phase": "acked",
        "cancel_wait_started": True,
        "cancel_wait_deadline_ns": CANCEL_WAIT_BOUND_NS,
        "cancel_ack_time_ns": 5 * MS,
        "cancel_wait_completed_before_deadline": True,
        "cancel_wait_abandoned": False,
        "staged_cancel_completed": True,
        "cancel_step_status_ok": True,
        "backend_completion_callback_invoked": True,
        "backend_completion_parked": False,
        "backend_step_status_ok": True,
        "backend_broken": False,
        "admission_lease_running_held": False,
        "admission_lease_kv_bytes_held": False,
        "admission_lease_released": True,
        "prefix_lease_dropped": True,
        "prefix_checkpoint_retained": True,
        "lease_retained_by_idle_prefix": False,
        "parked_count": 0,
        "owned_active_count": 0,
        "queue_depth": 0,
        "queue_empty": True,
        "orphan_cancel_pending": False,
        "discard_async_no_ack": False,
        "public_done_seen": True,
        "public_ready_backend": True,
        "public_ready_armor": True,
        "public_ready_audio": True,
        "public_idle_socket_snapshot": True,
        "public_error_frame": False,
        "public_health_only": False,
        "forced_close": False,
        "forced_close_kind": "none",
        "global_cleanup": False,
        "unrelated_clients_present": False,
    }
    w.update(over)
    return w


def h_witness(kind: str) -> dict[str, Any]:
    """Witness derived only from actual H cleanup transitions.

    Peer acknowledgement is absent in H (one shared HmStepBatch, one c_int
    status, HmTokenEvent/BackendCompletion without rank/peer fields), so it is
    recorded as MISSING_IN_H, never emulated as positive.
    """
    base = make_witness(
        decision_source="H_CLEANUP_TRANSITIONS",
        peer_acknowledgement="UNAVAILABLE_IN_H",
        peer_ack_source="H_ABSENT",
        peer_ack_generation=None,
        peer_ack_time_ns=None,
        per_rank_acknowledgement=None,
        prefix_checkpoint_retained=True,
        lease_retained_by_idle_prefix=False,
        unrelated_clients_present=False,
    )
    if kind == "done_stateless":
        return base
    if kind == "disconnect_after_last_byte_stateless":
        return {**base, "disconnect_phase": "after_last_byte",
                "disconnect_after_last_byte": True, "cancel_flag_set": True}
    if kind == "disconnect_after_last_byte_parked":
        return {**base,
                "disconnect_phase": "after_last_byte",
                "disconnect_after_last_byte": True,
                "cancel_flag_set": True,
                "session_requested": True,
                "park_on_finish": True,
                "backend_completion_parked": True,
                "admission_lease_running_held": True,
                "admission_lease_kv_bytes_held": True,
                "admission_lease_released": False,
                "lease_retained_by_idle_prefix": True,
                "parked_count": 1,
                "queue_empty": True,
                "queue_depth": 0,
                "owned_active_count": 0}
    if kind == "disconnect_before_admission":
        return {**base,
                "public_request_bytes_complete": False,
                "admitted": False,
                "admitted_generation": None,
                "disconnect_phase": "before_admission",
                "cancel_flag_set": True,
                "touched_engine": False,
                "accepted_output_tokens": 0,
                "final_output_tokens": 0,
                "final_flag_seen": False,
                "output_bound_to_generation": False,
                "cancel_phase": "none",
                "cancel_wait_started": False,
                "cancel_ack_time_ns": None,
                "cancel_wait_completed_before_deadline": False,
                "staged_cancel_completed": False,
                "cancel_step_status_ok": False,
                "backend_completion_callback_invoked": False,
                "backend_step_status_ok": False,
                "admission_lease_released": True,
                "prefix_lease_dropped": True,
                "prefix_checkpoint_retained": False,
                "public_done_seen": False}
    raise ValueError(kind)


def decide_release(w: dict[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    distinctions: list[str] = []
    missing: list[str] = []

    def add(cond: bool, reason: str) -> None:
        if cond and reason not in reasons:
            reasons.append(reason)

    public_true = all([
        w["public_done_seen"], w["public_ready_backend"],
        w["public_ready_armor"], w["public_ready_audio"],
        w["public_idle_socket_snapshot"],
    ])
    private_bound = all([
        w["backend_completion_callback_invoked"] is True,
        w["cancel_step_status_ok"] is True,
        w["admission_lease_released"] is True,
        w["prefix_lease_dropped"] is True,
        w["owned_active_count"] == 0,
        w["parked_count"] == 0,
    ])

    # 1. Request boundary and admission.
    add(not w["public_request_bytes_complete"], "public_request_bytes_incomplete")
    add(not w["admitted"], "disconnect_before_admission_no_owned_request")
    if not w["admitted"]:
        missing.append("admission_binding")
    add(w["disconnect_phase"] == "before_admission", "disconnect_before_admission")

    # 2. Request generation and cross-request binding.
    if w["admitted_generation"] != w["request_generation"]:
        add(True, "request_generation_not_bound_at_admission")
        missing.append("request_generation")
    add(w["completion_receipt_generation"] != w["request_generation"],
        "stale_or_cross_generation_completion_receipt")
    add(w["completion_receipt_role"] != "backend_completion",
        "completion_receipt_role_mismatch")
    add(w["receipt_stale"], "stale_receipt_same_role")
    add(w["seq_reused_across_generation"], "cross_request_reuse")
    add(not w["output_bound_to_generation"], "output_not_bound_to_request_generation")

    # 3. Accepted/final outputs.
    add(w["sink_rejected"], "sink_rejected_output")
    add(w["accepted_output_tokens"] != w["final_output_tokens"],
        "accepted_final_output_mismatch")
    add(w["final_output_tokens"] > 0 and not w["final_flag_seen"],
        "final_flag_not_bound")

    # 4. Cancel wait and cancel step.
    add(w["cancel_flag_set"] and w["cancel_phase"] == "none",
        "client_close_only_sets_cancel_flag")
    add(w["cancel_wait_abandoned"], "cancel_wait_abandoned")
    add(w["cancel_phase"] == "timed_out", "cancel_wait_timed_out")
    add(not w["cancel_wait_started"], "cancel_wait_not_started")
    add(not w["cancel_wait_completed_before_deadline"],
        "cancel_wait_not_completed_before_deadline")
    if w["cancel_ack_time_ns"] is None:
        missing.append("cancel_ack_time")
    elif w["cancel_ack_time_ns"] >= w["cancel_wait_deadline_ns"]:
        add(True, "late_acknowledgement")
    add(not w["cancel_step_status_ok"], "cancel_step_status_not_ok")
    add(not w["staged_cancel_completed"], "staged_cancel_not_completed")

    # 5. Backend acknowledgement.
    add(w["backend_broken"], "backend_broken")
    add(not w["backend_completion_callback_invoked"],
        "backend_completion_callback_absent")
    add(w["backend_completion_parked"], "parked_completion_not_release")
    add(not w["backend_step_status_ok"], "backend_step_status_not_ok")

    # 6. Peer acknowledgement.
    pa = w["peer_acknowledgement"]
    if w["peer_ack_source"] == "H_ABSENT" or pa == "UNAVAILABLE_IN_H":
        add(True, "peer_acknowledgement_unavailable_in_H_step_status")
        missing.append("peer_acknowledgement")
    else:
        add(pa == "MISSING", "lost_peer_acknowledgement_missing")
        add(pa == "LOST", "lost_peer")
        add(pa == "LATE", "late_acknowledgement")
        add(pa not in ("ACKNOWLEDGED", "MISSING", "LOST", "LATE"),
            "peer_acknowledgement_not_acknowledged:" + str(pa))
        add(w["peer_ack_generation"] != w["request_generation"],
            "stale_receipt_same_role_peer_ack_generation")
        if w["peer_ack_time_ns"] is None:
            missing.append("peer_ack_time")
        elif w["peer_ack_time_ns"] >= w["peer_ack_deadline_ns"]:
            add(True, "late_peer_acknowledgement")
        add(w["world_size"] != WORLD_SIZE, "world_size_not_3")
        add(w["per_rank_acknowledgement"] != [True, True, True],
            "per_rank_acknowledgement_incomplete")

    # 7. Lease release and idle prefix retention.
    add(not w["admission_lease_released"]
        or w["admission_lease_running_held"]
        or w["admission_lease_kv_bytes_held"],
        "admission_lease_not_released")
    add(not w["prefix_lease_dropped"], "prefix_lease_not_dropped")
    add(w["lease_retained_by_idle_prefix"], "idle_prefix_lease_retained")
    if w["prefix_checkpoint_retained"]:
        distinctions.append("idle_prefix_cache_checkpoint_retained_not_lease")

    # 8. Queue-empty vs owned work.
    add(not w["queue_empty"] or w["queue_depth"] != 0, "queue_not_empty")
    add(w["owned_active_count"] != 0, "owned_active_work_present")
    add(w["parked_count"] != 0, "owned_parked_work_present")
    add(w["orphan_cancel_pending"], "orphan_cancel_pending_without_ack")
    add(w["discard_async_no_ack"], "discard_async_no_ack")
    add(w["queue_empty"] and (w["owned_active_count"] > 0 or w["parked_count"] > 0),
        "queue_empty_does_not_prove_owned_work_released")

    # 9. Forced close and global cleanup.
    add(w["forced_close"], "forced_close_without_release_witness")
    add(w["global_cleanup"] or w["forced_close_kind"] == "backend_global",
        "global_cleanup_touches_unrelated_clients")
    add(w["global_cleanup"] and w["unrelated_clients_present"],
        "unrelated_clients_affected")

    # 10. Public evidence cannot substitute for private release witness.
    add(public_true and not private_bound,
        "public_state_true_but_private_release_witness_absent")
    add(w["public_health_only"], "health_only_not_release_proof")
    if w["public_error_frame"]:
        distinctions.append("public_error_frame_present")
    if public_true and w["decision_source"] == "H_CLEANUP_TRANSITIONS":
        distinctions.append("public_state_true_even_with_h_cleanup_transitions")

    missing_order = [
        "admission_binding", "request_generation", "cancel_ack_time",
        "peer_acknowledgement", "peer_ack_time",
    ]
    missing_unique = [m for m in missing_order if m in set(missing)]
    allowed = not reasons
    if allowed and w["decision_source"] == "SYNTHETIC_DECISION":
        verdict = "ALLOW_SYNTHETIC_DECISION_ONLY_NOT_H_EVIDENCE"
    elif allowed:
        verdict = "DENY_RELEASE_WITNESS"  # H evidence can never allow while peer ack absent
    else:
        verdict = "DENY_RELEASE_WITNESS"
    return {
        "verdict": verdict,
        "allowed_synthetic_decision_only":
            verdict == "ALLOW_SYNTHETIC_DECISION_ONLY_NOT_H_EVIDENCE",
        "h_evidence_release_allowed": False,
        "reasons": reasons,
        "first_blocking_reason": reasons[0] if reasons else None,
        "missing_signals": missing_unique,
        "first_missing_signal": missing_unique[0] if missing_unique else None,
        "distinctions": distinctions,
        "public_state_true": public_true,
        "private_release_witness_present": private_bound,
        "claims": dict(CLAIMS),
    }


# ----------------------------------------------------------------------------
# Case harness
# ----------------------------------------------------------------------------
def add_check(checks: list[dict[str, Any]], name: str, cond: Any,
              detail: Any = "") -> None:
    checks.append({"name": name, "ok": bool(cond), "detail": detail})


def run_case(name: str, expected_verdict: str, w: dict[str, Any],
             expect_reasons: list[str] | None = None,
             expect_missing: list[str] | None = None,
             expect_first_missing: str | None = None,
             expect_distinctions: list[str] | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    decision = decide_release(w)
    checks: list[dict[str, Any]] = []
    add_check(checks, "verdict", decision["verdict"] == expected_verdict,
              {"expected": expected_verdict, "observed": decision["verdict"]})
    for r in (expect_reasons or []):
        add_check(checks, "reason:" + r, r in decision["reasons"], decision["reasons"])
    for m in (expect_missing or []):
        add_check(checks, "missing:" + m, m in decision["missing_signals"],
                  decision["missing_signals"])
    if expect_first_missing is not None:
        add_check(checks, "first_missing",
                  decision["first_missing_signal"] == expect_first_missing,
                  {"expected": expect_first_missing,
                   "observed": decision["first_missing_signal"]})
    for d in (expect_distinctions or []):
        add_check(checks, "distinction:" + d, d in decision["distinctions"],
                  decision["distinctions"])
    if w["decision_source"] == "H_CLEANUP_TRANSITIONS":
        add_check(checks, "h_evidence_never_positive",
                  decision["h_evidence_release_allowed"] is False)
        add_check(checks, "peer_ack_not_emulated_positive",
                  "peer_acknowledgement" in decision["missing_signals"]
                  or w["peer_ack_source"] != "H_ABSENT")
    if expected_verdict == "DENY_RELEASE_WITNESS":
        add_check(checks, "deny_has_reason", bool(decision["reasons"]))
    case = {
        "name": name,
        "expected_verdict": expected_verdict,
        "observed_verdict": decision["verdict"],
        "ok": all(c["ok"] for c in checks),
        "check_count": len(checks),
        "decision": decision,
        "public_state": {
            "done": w["public_done_seen"],
            "ready_backend": w["public_ready_backend"],
            "ready_armor": w["public_ready_armor"],
            "ready_audio": w["public_ready_audio"],
            "idle_socket_snapshot": w["public_idle_socket_snapshot"],
        },
        "witness_source": w["decision_source"],
        "evidence_classes_used": {
            "public": sorted(PUBLIC_FIELDS),
            "private_metadata": sorted(PRIVATE_METADATA_FIELDS),
            "missing_in_h": sorted(MISSING_IN_H_FIELDS),
        },
    }
    return case, checks


def verify_d306_control() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    cases_path = D306_CONTROL / "cases.json"
    if not cases_path.is_file():
        add_check(checks, "d306_control_present", False, str(cases_path))
        return checks, {}
    control = json.loads(cases_path.read_text(encoding="utf-8"))
    totals = control.get("totals", {})
    add_check(checks, "d306_schema",
              control.get("schema") == "halomesh-d306-lifecycle-v1",
              control.get("schema"))
    add_check(checks, "d306_source_ok", control.get("source_ok") is True)
    add_check(checks, "d306_cases_19", totals.get("cases") == 19, totals)
    add_check(checks, "d306_checks_206", totals.get("checks") == 206, totals)
    add_check(checks, "d306_failures_0", totals.get("failures") == 0, totals)
    add_check(checks, "d306_ok", totals.get("ok") is True, totals)
    answer = control.get("reference_window_answer", {})
    add_check(checks, "d306_unknown_fields_17",
              answer.get("unknown_field_count") == UNKNOWN_FIELD_COUNT,
              answer.get("unknown_field_count"))
    gate = control.get("reference_preflight_gate_summary", {})
    add_check(checks, "d306_gate_allowed_unchanged",
              gate.get("verdict")
              == "ALLOW_OWNER_ONLY_ISOLATED_REFERENCE_PREFLIGHT_SYNTHETIC_ONLY",
              gate.get("verdict"))
    add_check(checks, "d306_no_all_work_released_claim",
              gate.get("all_work_released_claim_allowed") is False,
              gate)
    # Pin D306 model hash against its manifest value.
    d306_model = Q / "d306" / "lifecycle_model.py"
    actual = hashlib.sha256(d306_model.read_bytes()).hexdigest()
    add_check(checks, "d306_model_hash_unchanged",
              actual == "ee987a63ade45df84ea155a91892f3344f1cdd2e51616528c6ccd450890c487e",
              actual)
    return checks, {
        "schema": control.get("schema"),
        "source_ok": control.get("source_ok"),
        "totals": totals,
        "unknown_field_count": answer.get("unknown_field_count"),
        "gate_verdict": gate.get("verdict"),
        "gate_all_work_released_claim_allowed":
            gate.get("all_work_released_claim_allowed"),
        "model_sha256": actual,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    all_checks: list[dict[str, Any]] = []
    all_checks.extend(SOURCE_CHECKS)

    d306_checks, d306_summary = verify_d306_control()
    all_checks.extend(d306_checks)
    cases.append({
        "name": "unchanged_d306_control",
        "expected_verdict": "D306_CONTROL_UNCHANGED",
        "observed_verdict": "D306_CONTROL_UNCHANGED" if all(c["ok"] for c in d306_checks)
        else "D306_CONTROL_MISMATCH",
        "ok": all(c["ok"] for c in d306_checks),
        "check_count": len(d306_checks),
        "summary": d306_summary,
    })

    # H-derived witnesses (actual cleanup transitions; peer ack missing).
    h_cases = [
        ("h_done_stateless", "done_stateless", "DENY_RELEASE_WITNESS",
         ["peer_acknowledgement_unavailable_in_H_step_status"],
         ["peer_acknowledgement"], "peer_acknowledgement",
         ["public_state_true_even_with_h_cleanup_transitions"]),
        ("h_disconnect_after_last_byte_stateless",
         "disconnect_after_last_byte_stateless", "DENY_RELEASE_WITNESS",
         ["peer_acknowledgement_unavailable_in_H_step_status"],
         ["peer_acknowledgement"], "peer_acknowledgement",
         ["public_state_true_even_with_h_cleanup_transitions"]),
        ("h_disconnect_after_last_byte_parked",
         "disconnect_after_last_byte_parked", "DENY_RELEASE_WITNESS",
         ["parked_completion_not_release", "admission_lease_not_released",
          "idle_prefix_lease_retained",
          "peer_acknowledgement_unavailable_in_H_step_status"],
         ["peer_acknowledgement"], "peer_acknowledgement",
         ["idle_prefix_cache_checkpoint_retained_not_lease"]),
        ("h_disconnect_before_admission", "disconnect_before_admission",
         "DENY_RELEASE_WITNESS",
         ["public_request_bytes_incomplete",
          "disconnect_before_admission_no_owned_request",
          "peer_acknowledgement_unavailable_in_H_step_status"],
         ["admission_binding", "peer_acknowledgement"], "admission_binding", []),
    ]
    for name, kind, verdict, reasons, missing, first_missing, dist in h_cases:
        w = h_witness(kind)
        case, checks = run_case(name, verdict, w, reasons, missing,
                                first_missing, dist)
        cases.append(case)
        all_checks.extend(checks)

    # Synthetic positive and edge controls (explicitly not H evidence).
    w_pos = make_witness()
    case, checks = run_case("synthetic_positive_all_bound",
                            "ALLOW_SYNTHETIC_DECISION_ONLY_NOT_H_EVIDENCE",
                            w_pos, [], [],
                            None,
                            ["idle_prefix_cache_checkpoint_retained_not_lease"])
    cases.append(case)
    all_checks.extend(checks)

    w_cache = make_witness(prefix_checkpoint_retained=True,
                           lease_retained_by_idle_prefix=False)
    case, checks = run_case("synthetic_idle_prefix_cache_retained_no_lease",
                            "ALLOW_SYNTHETIC_DECISION_ONLY_NOT_H_EVIDENCE",
                            w_cache, [], [], None,
                            ["idle_prefix_cache_checkpoint_retained_not_lease"])
    cases.append(case)
    all_checks.extend(checks)

    # Adverse cases: public state is true in every one.
    adverse = [
        ("stale_receipt_same_role",
         make_witness(completion_receipt_role="backend_completion",
                      completion_receipt_generation=0, receipt_stale=True),
         ["stale_or_cross_generation_completion_receipt",
          "stale_receipt_same_role"], [], None, []),
        ("stale_receipt_peer_role",
         make_witness(peer_ack_role="peer_ack", peer_ack_generation=0,
                      peer_acknowledgement="ACKNOWLEDGED",
                      peer_ack_source="SYNTHETIC_PRIVATE",
                      peer_ack_time_ns=4 * MS),
         ["stale_receipt_same_role_peer_ack_generation"], [], None, []),
        ("lost_peer",
         make_witness(peer_acknowledgement="LOST", peer_ack_generation=1),
         ["lost_peer"], [], None, []),
        ("lost_peer_missing_ack",
         make_witness(peer_acknowledgement="MISSING", peer_ack_generation=1,
                      peer_ack_time_ns=None),
         ["lost_peer_acknowledgement_missing"], ["peer_ack_time"], None, []),
        ("forced_close_client_socket",
         make_witness(forced_close=True, forced_close_kind="client_socket",
                      cancel_flag_set=True, cancel_phase="none",
                      cancel_wait_started=False,
                      cancel_wait_completed_before_deadline=False,
                      cancel_step_status_ok=False,
                      backend_completion_callback_invoked=False),
         ["forced_close_without_release_witness",
          "client_close_only_sets_cancel_flag",
          "cancel_wait_not_started",
          "cancel_wait_not_completed_before_deadline",
          "backend_completion_callback_absent"], [], None, []),
        ("forced_close_backend_global",
         make_witness(forced_close=True, forced_close_kind="backend_global",
                      global_cleanup=True, unrelated_clients_present=True),
         ["forced_close_without_release_witness",
          "global_cleanup_touches_unrelated_clients",
          "unrelated_clients_affected"], [], None, []),
        ("late_acknowledgement",
         make_witness(peer_acknowledgement="LATE",
                      peer_ack_time_ns=PEER_ACK_BOUND_NS,
                      peer_ack_deadline_ns=PEER_ACK_BOUND_NS,
                      cancel_ack_time_ns=CANCEL_WAIT_BOUND_NS,
                      cancel_wait_deadline_ns=CANCEL_WAIT_BOUND_NS,
                      cancel_wait_completed_before_deadline=False),
         ["late_acknowledgement", "late_peer_acknowledgement",
          "cancel_wait_not_completed_before_deadline"], [], None, []),
        ("cross_request_reuse",
         make_witness(completion_receipt_generation=2,
                      request_generation=1, admitted_generation=1,
                      seq_reused_across_generation=True,
                      output_bound_to_generation=False),
         ["stale_or_cross_generation_completion_receipt",
          "cross_request_reuse",
          "output_not_bound_to_request_generation"], [], None, []),
        ("cancel_wait_timed_out",
         make_witness(cancel_phase="timed_out", cancel_wait_abandoned=True,
                      cancel_wait_completed_before_deadline=False,
                      cancel_ack_time_ns=None),
         ["cancel_wait_abandoned", "cancel_wait_timed_out",
          "cancel_wait_not_completed_before_deadline"],
         ["cancel_ack_time"], None, []),
        ("cancel_step_failure",
         make_witness(cancel_step_status_ok=False,
                      backend_step_status_ok=False, backend_broken=True),
         ["cancel_step_status_not_ok", "backend_broken",
          "backend_step_status_not_ok"], [], None, []),
        ("staged_cancel_failure",
         make_witness(staged_cancel_completed=False, backend_broken=True),
         ["staged_cancel_not_completed", "backend_broken"], [], None, []),
        ("output_mismatch",
         make_witness(accepted_output_tokens=3, final_output_tokens=2),
         ["accepted_final_output_mismatch"], [], None, []),
        ("output_sink_rejected",
         make_witness(sink_rejected=True),
         ["sink_rejected_output"], [], None, []),
        ("queue_empty_but_owned_active_work",
         make_witness(queue_empty=True, queue_depth=0,
                      owned_active_count=1),
         ["owned_active_work_present",
          "queue_empty_does_not_prove_owned_work_released"], [], None, []),
        ("idle_prefix_parked_lease_retained",
         make_witness(session_requested=True, park_on_finish=True,
                      backend_completion_parked=True,
                      admission_lease_running_held=True,
                      admission_lease_kv_bytes_held=True,
                      admission_lease_released=False,
                      lease_retained_by_idle_prefix=True,
                      parked_count=1, queue_empty=True, queue_depth=0),
         ["parked_completion_not_release",
          "admission_lease_not_released",
          "idle_prefix_lease_retained",
          "owned_parked_work_present"], [], None,
         ["idle_prefix_cache_checkpoint_retained_not_lease"]),
        ("public_state_only_no_private_witness",
         make_witness(backend_completion_callback_invoked=False,
                      cancel_step_status_ok=False,
                      backend_step_status_ok=False,
                      admission_lease_released=False,
                      admission_lease_running_held=True,
                      admission_lease_kv_bytes_held=True,
                      prefix_lease_dropped=False,
                      owned_active_count=1, parked_count=1,
                      peer_acknowledgement="MISSING",
                      peer_ack_generation=None, peer_ack_time_ns=None,
                      peer_ack_source="SYNTHETIC_PRIVATE"),
         ["public_state_true_but_private_release_witness_absent",
          "backend_completion_callback_absent",
          "admission_lease_not_released",
          "owned_active_work_present",
          "owned_parked_work_present"], [], None, []),
        ("disconnect_before_admission_synthetic_public_true",
         make_witness(public_request_bytes_complete=False, admitted=False,
                      admitted_generation=None,
                      disconnect_phase="before_admission",
                      disconnect_after_last_byte=False,
                      touched_engine=False, accepted_output_tokens=0,
                      final_output_tokens=0, final_flag_seen=False,
                      output_bound_to_generation=False,
                      cancel_phase="none", cancel_wait_started=False,
                      cancel_ack_time_ns=None,
                      cancel_wait_completed_before_deadline=False,
                      staged_cancel_completed=False,
                      cancel_step_status_ok=False,
                      backend_completion_callback_invoked=False,
                      backend_step_status_ok=False,
                      admission_lease_released=True,
                      prefix_lease_dropped=True,
                      prefix_checkpoint_retained=False,
                      public_done_seen=True),
         ["public_request_bytes_incomplete",
          "disconnect_before_admission_no_owned_request"],
         ["admission_binding"], None, []),
    ]
    for name, w, reasons, missing, first_missing, dist in adverse:
        case, checks = run_case(name, "DENY_RELEASE_WITNESS", w, reasons,
                                missing, first_missing, dist)
        cases.append(case)
        all_checks.extend(checks)

    # Explicit check that public true state never flips an adverse case.
    public_only_cases = [c for c in cases
                         if c.get("public_state", {}).get("done") is True
                         and c.get("public_state", {}).get("ready_backend") is True
                         and c.get("public_state", {}).get("idle_socket_snapshot") is True]
    add_check(all_checks, "adverse_cases_have_true_public_state",
              len(public_only_cases) >= 12, len(public_only_cases))
    add_check(all_checks, "no_h_evidence_positive_allowed",
              all(c.get("decision", {}).get("h_evidence_release_allowed") is False
                  for c in cases if "decision" in c))
    add_check(all_checks, "only_synthetic_positive_allowed",
              all(c["observed_verdict"] == "DENY_RELEASE_WITNESS"
                  for c in cases
                  if c["name"] not in (
                      "unchanged_d306_control",
                      "synthetic_positive_all_bound",
                      "synthetic_idle_prefix_cache_retained_no_lease")))

    failures = [c for c in all_checks if not c["ok"]]
    report = {
        "schema": SCHEMA,
        "claims": dict(CLAIMS),
        "source_ok": SOURCE_OK,
        "source_anchors": SOURCE_DETAILS,
        "evidence_classes": EVIDENCE_CLASSES,
        "d306_control": d306_summary,
        "cases": cases,
        "totals": {
            "cases": len(cases),
            "checks": len(all_checks),
            "failures": len(failures),
            "ok": len(failures) == 0 and SOURCE_OK,
        },
        "first_missing_signal_for_h_evidence": "peer_acknowledgement",
        "h_seam_absent_signals": [
            "peer_acknowledgement",
            "per_rank_acknowledgement",
            "late_acknowledgement_time",
        ],
        "cost_scope": "python stdlib; synthetic integer state only; "
                      "read-only H/src source anchors; unchanged D306 control "
                      "run in out/d306_control; no service/socket/signal",
    }
    cases_path = OUT / "cases.json"
    summary_path = OUT / "summary.txt"
    time_path = OUT / "time.txt"
    cases_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n",
                          encoding="utf-8")
    h_first_missing = sorted({
        c["decision"]["first_missing_signal"] for c in cases
        if c.get("witness_source") == "H_CLEANUP_TRANSITIONS"
        and c.get("decision", {}).get("first_missing_signal")
    })
    h_positive = any(
        c.get("decision", {}).get("h_evidence_release_allowed") is True
        for c in cases)
    summary_lines = [
        "D310 schema=%s source_ok=%s cases=%d checks=%d failures=%d"
        % (SCHEMA, SOURCE_OK, len(cases), len(all_checks), len(failures)),
        "D306_CONTROL cases=%s checks=%s failures=%s unknown_fields=%s gate=%s"
        % (d306_summary.get("totals", {}).get("cases"),
           d306_summary.get("totals", {}).get("checks"),
           d306_summary.get("totals", {}).get("failures"),
           d306_summary.get("unknown_field_count"),
           d306_summary.get("gate_verdict")),
        "H_EVIDENCE first_missing_signals=%s h_positive_allowed=%s"
        % (",".join(h_first_missing) or "none", h_positive),
    ]
    for case in cases:
        summary_lines.append("CASE %s ok=%s checks=%d verdict=%s"
                             % (case["name"], case["ok"], case["check_count"],
                                case.get("observed_verdict")))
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
        "timed_scope=import+source_checks+d306_control_parse+synthetic_cases+"
        "cases_json+summary_write",
    ]
    time_path.write_text("\n".join(time_lines) + "\n", encoding="utf-8")
    print(summary_lines[0])
    print(summary_lines[1])
    print(summary_lines[2])
    return 0 if not failures and SOURCE_OK else 1


if __name__ == "__main__":
    sys.exit(main())
