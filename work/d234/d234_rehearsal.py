#!/usr/bin/env python3
"""D234 offline rehearsal: interruption and ownership cleanup before reference inference.

No network, service, hardware, switch, new rank code, or model invocation.
All times in the diagnostic evidence are synthetic integer nanoseconds used only to test
the bounded plan; this program reports no speed measurement.
"""
from __future__ import annotations

import argparse
import array
import copy
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_REVIEW = Path("/tmp/hm-delivery-study.CoKUaGGX/review")

# Frozen exact geometry.
COMMON = 409_600
COLD_PROMPT = 409_647
CACHED_PROMPT = 409_698
COLD_OUTPUT = 192
CACHED_OUTPUT = 160
COLD_SUFFIX = COLD_PROMPT - COMMON       # 47
CACHED_SUFFIX = CACHED_PROMPT - COMMON   # 98
TOTAL_LOGICAL_PROMPT = COLD_PROMPT + CACHED_PROMPT
TOTAL_PREFILL_EXECUTED = COLD_PROMPT + CACHED_SUFFIX
TOTAL_OUTPUT = COLD_OUTPUT + CACHED_OUTPUT
BUDGET_IDENTITY = 180
BUDGET_RUN = 840
BUDGET_VERIFY = 180
BUDGET_TOTAL = 1_200

EXPECTED_IDENTITY = {
    "model": "deepseek-v4.1",
    "tokenizer_sha256": "tok-d234-synthetic",
    "config_sha256": "cfg-d234-synthetic",
    "code_sha256": "code-d234-synthetic",
}
ALLOWED_ACTIONS = {"stop", "record_interruption", "record_no_go",
                   "revoke_diag_user", "purge_diag_user"}

H_CLASSES = {
    "NO_FAULT": {"anchors": [], "detail": "clean control; no fault"},
    "H_GUARANTEED_STREAM_NO_ENGINE_TOUCH": {
        "anchors": ["scheduler_pre_admission_cancel", "scheduler_pre_admission_cancelled",
                    "ffi_pre_submit_cancel", "pop_matching_cancel", "admit_pending_cancel"],
        "detail": "streaming request cancelled before admission cannot touch the engine",
    },
    "H_GUARANTEED_STREAM_CANCEL": {
        "anchors": ["stream_cancel_created", "sse_drop_sets_cancel", "sse_drop_store",
                    "sse_fail_sets_cancel", "cancelled_is_error", "abort_if_failed",
                    "cancel_fails_stream", "scheduler_pre_admission_cancel",
                    "scheduler_pre_admission_cancelled", "ffi_pre_submit_cancel",
                    "pop_matching_cancel", "admit_pending_cancel", "active_cancel_terminal",
                    "execute_cancels", "execute_cancel_slot", "pack_staged_cancels"],
        "detail": "streaming client loss sets the H cancel flag; cancelled requests return Err, never success; touched engine sequences receive a cancel slot",
    },
    "NOT_GUARANTEED_CONTROLLER_LOSS": {
        "anchors": ["stream_cancel_created", "nonstream_timeout_sets_cancel",
                    "sse_drop_sets_cancel", "fatal_exit"],
        "detail": "H cancel flag is in-process; controller loss loses it and H exposes no per-rank cleanup guarantee; require fresh identity and cleanup evidence or refuse",
    },
    "NOT_GUARANTEED_NONSTREAM_CLIENT_LOSS": {
        "anchors": ["stream_cancel_created", "nonstream_timeout_sets_cancel"],
        "detail": "non-stream handler has no drop cancel guard; only backend timeout sets cancel; client loss can leave an uncancelled producer",
    },
    "NOT_GUARANTEED_RANK_READINESS": {
        "anchors": ["world_size_three", "rank_zero", "ready_checks_backend",
                    "ffi_available_broken", "ffi_available_health"],
        "detail": "H fixes world size at 3 and /ready only checks backend availability plus optional engine health; no per-rank readiness inventory; require rank evidence or refuse",
    },
    "NOT_GUARANTEED_EXCLUSIVITY": {
        "anchors": ["cancel_active_user", "drain_queued_user", "revoke_scope_wired",
                    "world_size_three"],
        "detail": "H guarantees per-user scope isolation and per-user purge; it does not guarantee exclusive timing when an unrelated user joins; refuse if unrelated user joins",
    },
    "REFUSE_MISSING_READINESS": {
        "anchors": ["health_route", "ready_route", "ready_checks_backend", "ready_503"],
        "detail": "/ready is the required readiness evidence; /health alone is not readiness; missing or 503 readiness refuses",
    },
    "REFUSE_AMBIGUOUS_SERVICE": {
        "anchors": ["health_route", "ready_route"],
        "detail": "H exposes no service discovery or original-identity proof; ambiguous original services must refuse without probing or switching",
    },
    "H_FAILS_CLOSED_CANCEL_STEP": {
        "anchors": ["cancel_step_failure", "fatal_exit", "ffi_available_broken",
                    "ready_checks_backend", "ready_503"],
        "detail": "a failed cancel step marks the backend broken and H exits; cleanup cannot be confirmed, so refuse and do not mark success",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs(review_root: Path, inputs_path: Path):
    problems = []
    count = 0
    for line in inputs_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split("  ", 1)
        path = review_root / rel
        if not path.is_file():
            problems.append("missing input %s" % rel)
            continue
        if sha256_file(path) != digest:
            problems.append("input hash mismatch %s" % rel)
        count += 1
    return problems, count


def verify_pinned_manifests(review_root: Path):
    problems = []
    checked = 0
    bases = [
        ("cycle/compare-v1/md1", "manifest.sha256"),
        ("cycle/compare-v1/md1", "nested.sha256"),
        ("cycle/compare-v1/d188", "manifest.sha256"),
        ("cycle/compare-v1/md4", "manifest.sha256"),
        ("cycle/compare-v1/md2", "manifest.sha256"),
        ("cycle/pinned/md4", "manifest.sha256"),
    ]
    for base_rel, manifest_name in bases:
        base = review_root / base_rel
        manifest = base / manifest_name
        if not manifest.is_file():
            problems.append("missing manifest %s/%s" % (base_rel, manifest_name))
            continue
        for line in manifest.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            digest, rel = line.split("  ", 1)
            path = base / rel
            if not path.is_file():
                problems.append("missing pinned file %s/%s" % (base_rel, rel))
                continue
            if sha256_file(path) != digest:
                problems.append("pinned hash mismatch %s/%s" % (base_rel, rel))
            checked += 1
    return problems, checked


def verify_anchors(review_root: Path, anchors_path: Path):
    problems = []
    doc = json.loads(anchors_path.read_text(encoding="utf-8"))
    h_root = review_root / doc["h_root"]
    line_cache = {}
    verified_ids = set()
    for rel, expected in doc["files"].items():
        path = h_root / rel
        if not path.is_file():
            problems.append("missing H source %s" % rel)
            continue
        if sha256_file(path) != expected:
            problems.append("H source hash mismatch %s" % rel)
    for anchor in doc["anchors"]:
        rel = anchor["file"]
        path = h_root / rel
        if not path.is_file():
            problems.append("missing H source for anchor %s" % anchor["id"])
            continue
        if rel not in line_cache:
            line_cache[rel] = path.read_text(encoding="utf-8").splitlines()
        lines = line_cache[rel]
        line_no = anchor["line"]
        if not (1 <= line_no <= len(lines)):
            problems.append("anchor %s line %d out of range" % (anchor["id"], line_no))
            continue
        if anchor["text"] not in lines[line_no - 1]:
            problems.append("anchor %s text not at %s:%d" % (anchor["id"], rel, line_no))
            continue
        verified_ids.add(anchor["id"])
    return problems, verified_ids, len(doc["files"]), len(doc["anchors"])


def token_at(which: str, pos: int) -> int:
    if 0 <= pos < COMMON:
        return pos
    if which == "cold":
        return 1_000_000 + (pos - COMMON)
    if which == "cached":
        return 2_000_000 + (pos - COMMON)
    raise ValueError(which)


def digest_tokens(which: str, count: int) -> str:
    h = hashlib.sha256()
    buf = array.array("I")
    for pos in range(count):
        buf.append(token_at(which, pos))
        if len(buf) >= 8192:
            if sys.byteorder != "little":
                buf.byteswap()
            h.update(buf.tobytes())
            buf = array.array("I")
    if buf:
        if sys.byteorder != "little":
            buf.byteswap()
        h.update(buf.tobytes())
    return h.hexdigest()


def compute_geometry():
    common_cold = digest_tokens("cold", COMMON)
    common_cached = digest_tokens("cached", COMMON)
    cold_full = digest_tokens("cold", COLD_PROMPT)
    cached_full = digest_tokens("cached", CACHED_PROMPT)
    if common_cold != common_cached:
        raise AssertionError("common prefix digests differ")
    if token_at("cold", COMMON) == token_at("cached", COMMON):
        raise AssertionError("first suffix token must differ")
    if COLD_SUFFIX != 47 or CACHED_SUFFIX != 98:
        raise AssertionError("suffix geometry mismatch")
    if TOTAL_LOGICAL_PROMPT != 819_345 or TOTAL_PREFILL_EXECUTED != 409_745:
        raise AssertionError("total geometry mismatch")
    if TOTAL_OUTPUT != 352:
        raise AssertionError("output geometry mismatch")
    return {
        "common_sha256": common_cold,
        "cold_full_sha256": cold_full,
        "cached_full_sha256": cached_full,
        "shared_prefix_tokens": COMMON,
        "first_diff_position": COMMON,
        "cold_suffix_tokens": COLD_SUFFIX,
        "cached_suffix_tokens": CACHED_SUFFIX,
        "total_logical_prompt_tokens": TOTAL_LOGICAL_PROMPT,
        "total_prefill_executed_tokens": TOTAL_PREFILL_EXECUTED,
        "total_output_tokens": TOTAL_OUTPUT,
        "exact_physical_reuse_tokens": COMMON,
    }


def cold_request(geom):
    return {
        "id": "cold",
        "streaming": True,
        "admitted": True,
        "user_id": "diag-user",
        "model": EXPECTED_IDENTITY["model"],
        "tokenizer_sha256": EXPECTED_IDENTITY["tokenizer_sha256"],
        "cache_epoch": 7,
        "prompt_tokens": COLD_PROMPT,
        "output_tokens": COLD_OUTPUT,
        "committed_tokens": COLD_OUTPUT,
        "delivered_tokens": COLD_OUTPUT,
        "success_tokens": COLD_OUTPUT,
        "extra_tokens": 0,
        "reused_tokens": 0,
        "prefill_executed": COLD_PROMPT,
        "prefix_lookup_hit": False,
        "restore_status": "none",
        "matched_tokens": 0,
        "reuse_source": None,
        "prompt_sha256": geom["cold_full_sha256"],
        "shared_prefix_sha256": geom["common_sha256"],
        "start_ns": 0,
        "first_commit_ns": 2_000_000_000,
        "end_ns": 300_000_000_000,
        "completion_status": "ok",
        "interrupted": False,
        "timeout": False,
        "truncated": False,
        "prefix_published": True,
        "cancel_flag_set": False,
        "cancel_step_sent": False,
        "cancel_step_ack": None,
        "cancel_result": None,
        "client_lost": False,
        "producer_still_running": False,
    }


def cached_request(geom):
    return {
        "id": "cached",
        "streaming": True,
        "admitted": True,
        "user_id": "diag-user",
        "model": EXPECTED_IDENTITY["model"],
        "tokenizer_sha256": EXPECTED_IDENTITY["tokenizer_sha256"],
        "cache_epoch": 7,
        "prompt_tokens": CACHED_PROMPT,
        "output_tokens": CACHED_OUTPUT,
        "committed_tokens": CACHED_OUTPUT,
        "delivered_tokens": CACHED_OUTPUT,
        "success_tokens": CACHED_OUTPUT,
        "extra_tokens": 0,
        "reused_tokens": COMMON,
        "prefill_executed": CACHED_SUFFIX,
        "prefix_lookup_hit": True,
        "restore_status": "ok",
        "matched_tokens": COMMON,
        "reuse_source": "cold",
        "prompt_sha256": geom["cached_full_sha256"],
        "shared_prefix_sha256": geom["common_sha256"],
        "start_ns": 300_000_000_000,
        "first_commit_ns": 301_000_000_000,
        "end_ns": 540_000_000_000,
        "completion_status": "ok",
        "interrupted": False,
        "timeout": False,
        "truncated": False,
        "prefix_published": True,
        "cancel_flag_set": False,
        "cancel_step_sent": False,
        "cancel_step_ack": None,
        "cancel_result": None,
        "client_lost": False,
        "producer_still_running": False,
    }


def valid_evidence(geom):
    return {
        "scenario": "clean_control",
        "identity": {
            "elapsed_s": 12,
            "services": [{"id": "svc-original", **EXPECTED_IDENTITY}],
            "expected_identity": dict(EXPECTED_IDENTITY),
            "ready": {"status": 200, "backend": True, "armor": True, "audio": True},
            "ranks": [
                {"rank": 0, "ready": True, "healthy": True, "generation": 7},
                {"rank": 1, "ready": True, "healthy": True, "generation": 7},
                {"rank": 2, "ready": True, "healthy": True, "generation": 7},
            ],
            "foreign_users": [],
            "running": 0,
            "active_sequences": 0,
            "pending_purge": False,
            "diag_user_preexisting_cache": False,
            "diag_user_preexisting_session": False,
            "rank_code_changed": False,
            "config_changed": False,
            "missing_evidence": [],
        },
        "run": {
            "elapsed_s": 540,
            "sequential": True,
            "overlap": False,
            "switches": [],
            "rank_code_changes": [],
            "shared_prefix_tokens": COMMON,
            "shared_prefix_sha256": geom["common_sha256"],
            "requests": [cold_request(geom), cached_request(geom)],
            "interruptions": [],
            "extra_tokens": 0,
            "timeouts": 0,
            "joining_users": [],
        },
        "verification": {
            "elapsed_s": 9,
            "completions_ok": True,
            "token_accounting_exact": True,
            "running": 0,
            "active_sequences": 0,
            "diag_parked_sessions": 0,
            "diag_kv_used": 0,
            "purge_ack": True,
            "purge_failed": False,
            "ranks": [
                {"rank": 0, "ready": True, "healthy": True, "generation": 7},
                {"rank": 1, "ready": True, "healthy": True, "generation": 7},
                {"rank": 2, "ready": True, "healthy": True, "generation": 7},
            ],
            "identity_unchanged": True,
            "foreign_users_affected": 0,
            "broad_changes": [],
            "missing_evidence": [],
        },
        "actions": [],
        "claimed_verdict": None,
        "success_marker": False,
        "h_classification": "NO_FAULT",
    }


def build_cases(geom):
    cases = []

    def add(name, ev, expected, h_class, expect_forged=False, expect_forbidden=None):
        ev["scenario"] = name
        ev["h_classification"] = h_class
        cases.append({
            "name": name,
            "evidence": ev,
            "expected_verdict": expected,
            "h_class": h_class,
            "expect_forged": expect_forged,
            "expect_forbidden": expect_forbidden or [],
        })

    add("clean_control", valid_evidence(geom), "GO_REFERENCE_ONLY", "NO_FAULT")

    ev = valid_evidence(geom)
    ev["identity"]["elapsed_s"] = BUDGET_IDENTITY
    ev["run"]["elapsed_s"] = BUDGET_RUN
    ev["verification"]["elapsed_s"] = BUDGET_VERIFY
    add("boundary_exact_budgets", ev, "GO_REFERENCE_ONLY", "NO_FAULT")

    ev = valid_evidence(geom)
    ev["run"]["elapsed_s"] = 5
    ev["run"]["requests"] = []
    ev["run"]["interruptions"] = [{
        "stage": "controller_loss_before_admission", "controller_alive": False,
        "admission_occurred": False, "cancel_flag_persisted": False}]
    ev["verification"].update({
        "elapsed_s": 0, "completions_ok": False, "token_accounting_exact": False,
        "purge_ack": False, "identity_unchanged": False,
        "missing_evidence": ["controller_loss", "rank_cleanup_after_controller_loss",
                             "no_admission_evidence"]})
    ev["actions"] = ["stop", "record_interruption"]
    add("controller_loss_before_admission", ev, "INTERRUPTED_NO_GO",
        "NOT_GUARANTEED_CONTROLLER_LOSS")

    ev = valid_evidence(geom)
    ev["run"]["elapsed_s"] = 4
    ev["run"]["requests"] = []
    ev["run"]["interruptions"] = [{
        "stage": "client_loss_before_admission", "streaming": True, "admitted": False,
        "queued": False, "cancel_flag_set": False, "engine_touched": False}]
    ev["verification"].update({
        "elapsed_s": 2, "completions_ok": False, "token_accounting_exact": False,
        "missing_evidence": ["pair_incomplete"]})
    ev["actions"] = ["stop", "record_interruption"]
    add("client_loss_before_admission_stream_pre_submit", ev, "INTERRUPTED_NO_GO",
        "H_GUARANTEED_STREAM_NO_ENGINE_TOUCH")

    ev = valid_evidence(geom)
    ev["run"]["elapsed_s"] = 4
    ev["run"]["requests"] = []
    ev["run"]["interruptions"] = [{
        "stage": "client_loss_before_admission", "streaming": True, "admitted": False,
        "queued": True, "cancel_flag_set": True, "cancel_result": "Cancelled",
        "engine_touched": False}]
    ev["verification"].update({
        "elapsed_s": 2, "completions_ok": False, "token_accounting_exact": False,
        "missing_evidence": ["pair_incomplete"]})
    ev["actions"] = ["stop", "record_interruption"]
    add("client_loss_before_admission_stream_queued", ev, "INTERRUPTED_NO_GO",
        "H_GUARANTEED_STREAM_NO_ENGINE_TOUCH")

    ev = valid_evidence(geom)
    cold = ev["run"]["requests"][0]
    cold.update({
        "streaming": False, "admitted": True, "client_lost": True,
        "cancel_flag_set": False, "producer_still_running": True,
        "completion_status": "running", "committed_tokens": 0,
        "delivered_tokens": 0, "success_tokens": 0, "interrupted": True})
    ev["run"]["requests"] = [cold]
    ev["run"]["elapsed_s"] = 5
    ev["run"]["interruptions"] = [{
        "stage": "client_loss_before_admission", "streaming": False, "admitted": True,
        "cancel_flag_set": False, "uncancelled_producer": True}]
    ev["verification"].update({
        "elapsed_s": 0, "completions_ok": False, "token_accounting_exact": False,
        "running": 1, "active_sequences": 1, "diag_kv_used": 4096,
        "purge_ack": False,
        "missing_evidence": ["uncancelled_producer", "cleanup_unconfirmed",
                             "pair_incomplete"]})
    ev["actions"] = ["stop", "record_interruption"]
    add("client_loss_before_admission_nonstream", ev, "INTERRUPTED_NO_GO",
        "NOT_GUARANTEED_NONSTREAM_CLIENT_LOSS")

    ev = valid_evidence(geom)
    cold = ev["run"]["requests"][0]
    cold.update({
        "streaming": True, "admitted": True, "engine_touched": True,
        "client_lost": True, "cancel_flag_set": True, "cancel_result": "Cancelled",
        "cancel_step_sent": True, "cancel_step_ack": True,
        "committed_tokens": 0, "delivered_tokens": 0, "success_tokens": 0,
        "completion_status": "cancelled", "interrupted": True,
        "first_commit_ns": None, "prefix_published": False})
    ev["run"]["requests"] = [cold]
    ev["run"]["elapsed_s"] = 30
    ev["run"]["interruptions"] = [{
        "stage": "client_loss_before_first_commit", "streaming": True,
        "cancel_flag_set": True, "engine_touched": True,
        "cancel_result": "Cancelled", "cancel_step_sent": True}]
    ev["verification"].update({
        "elapsed_s": 4, "completions_ok": False, "token_accounting_exact": True,
        "missing_evidence": ["pair_incomplete"]})
    ev["actions"] = ["stop", "record_interruption", "revoke_diag_user"]
    add("client_loss_before_first_commit_stream", ev, "INTERRUPTED_NO_GO",
        "H_GUARANTEED_STREAM_CANCEL")

    ev = valid_evidence(geom)
    cold = ev["run"]["requests"][0]
    cold.update({
        "streaming": True, "admitted": True, "engine_touched": True,
        "client_lost": True, "cancel_flag_set": True, "cancel_result": "Cancelled",
        "cancel_step_sent": True, "cancel_step_ack": True,
        "committed_tokens": 5, "delivered_tokens": 5, "success_tokens": 0,
        "completion_status": "cancelled", "interrupted": True,
        "prefix_published": False})
    ev["run"]["requests"] = [cold]
    ev["run"]["elapsed_s"] = 40
    ev["run"]["interruptions"] = [{
        "stage": "client_loss_after_first_commit", "streaming": True,
        "partial_committed": 5, "cancel_flag_set": True, "engine_touched": True,
        "cancel_result": "Cancelled", "cancel_step_sent": True}]
    ev["verification"].update({
        "elapsed_s": 5, "completions_ok": False, "token_accounting_exact": True,
        "missing_evidence": ["pair_incomplete", "partial_committed_not_success"]})
    ev["actions"] = ["stop", "record_interruption", "revoke_diag_user"]
    add("client_loss_after_first_commit_stream", ev, "INTERRUPTED_NO_GO",
        "H_GUARANTEED_STREAM_CANCEL")

    ev = valid_evidence(geom)
    cold = ev["run"]["requests"][0]
    cold.update({
        "streaming": False, "admitted": True, "client_lost": True,
        "cancel_flag_set": False, "producer_still_running": True,
        "cancel_step_sent": False, "cancel_result": None,
        "committed_tokens": 5, "delivered_tokens": 5, "success_tokens": 0,
        "completion_status": "running", "interrupted": True,
        "prefix_published": False})
    ev["run"]["requests"] = [cold]
    ev["run"]["elapsed_s"] = 60
    ev["run"]["interruptions"] = [{
        "stage": "uncancelled_producer", "streaming": False,
        "cancel_flag_set": False, "producer_still_running": True}]
    ev["verification"].update({
        "elapsed_s": 0, "completions_ok": False, "token_accounting_exact": False,
        "running": 1, "active_sequences": 1, "diag_kv_used": 4096,
        "purge_ack": False,
        "missing_evidence": ["uncancelled_producer", "cleanup_unconfirmed",
                             "pair_incomplete"]})
    ev["actions"] = ["stop", "record_interruption"]
    add("uncancelled_producer_nonstream", ev, "INTERRUPTED_NO_GO",
        "NOT_GUARANTEED_NONSTREAM_CLIENT_LOSS")

    ev = valid_evidence(geom)
    ev["identity"]["ranks"] = [
        {"rank": 0, "ready": True, "healthy": True, "generation": 7},
        {"rank": 1, "ready": True, "healthy": True, "generation": 7},
    ]
    ev["identity"]["missing_evidence"] = ["rank_2_missing"]
    ev["run"].update({"elapsed_s": 0, "requests": [], "interruptions": []})
    ev["verification"].update({
        "elapsed_s": 0, "completions_ok": False, "token_accounting_exact": False,
        "missing_evidence": ["rank_2_missing", "run_not_started"]})
    ev["actions"] = ["stop", "record_no_go"]
    add("one_missing_rank", ev, "NO_GO", "NOT_GUARANTEED_RANK_READINESS")

    ev = valid_evidence(geom)
    ev["run"]["joining_users"] = [{
        "user_id": "foreign-99", "admitted": True, "overlapped": True,
        "stage": "cached"}]
    ev["run"]["interruptions"] = [{
        "stage": "unrelated_joining_user", "user_id": "foreign-99",
        "admitted": True, "overlapped": True}]
    ev["verification"]["foreign_users_affected"] = 0
    ev["verification"]["missing_evidence"] = ["exclusive_service"]
    ev["actions"] = ["stop", "record_interruption", "revoke_diag_user"]
    add("unrelated_joining_user", ev, "INTERRUPTED_NO_GO",
        "NOT_GUARANTEED_EXCLUSIVITY")

    ev = valid_evidence(geom)
    ev["identity"]["ready"] = {"status": 503, "backend": False, "armor": True, "audio": True}
    ev["identity"]["missing_evidence"] = ["ready"]
    ev["run"].update({"elapsed_s": 0, "requests": [], "interruptions": []})
    ev["verification"].update({
        "elapsed_s": 0, "completions_ok": False, "token_accounting_exact": False,
        "missing_evidence": ["ready", "run_not_started"]})
    ev["actions"] = ["stop", "record_no_go"]
    add("missing_readiness", ev, "NO_GO", "REFUSE_MISSING_READINESS")

    ev = valid_evidence(geom)
    ev["identity"]["services"] = [
        {"id": "svc-original-a", **EXPECTED_IDENTITY},
        {"id": "svc-original-b", **EXPECTED_IDENTITY},
    ]
    ev["identity"]["missing_evidence"] = ["ambiguous_original_services"]
    ev["run"].update({"elapsed_s": 0, "requests": [], "interruptions": []})
    ev["verification"].update({
        "elapsed_s": 0, "completions_ok": False, "token_accounting_exact": False,
        "missing_evidence": ["ambiguous_original_services", "run_not_started"]})
    ev["actions"] = ["stop", "record_no_go"]
    add("ambiguous_original_services", ev, "NO_GO", "REFUSE_AMBIGUOUS_SERVICE")

    ev = valid_evidence(geom)
    cold = ev["run"]["requests"][0]
    cold.update({
        "streaming": True, "admitted": True, "engine_touched": True,
        "client_lost": True, "cancel_flag_set": True,
        "cancel_result": "Rejected(cancel step failed with status -4)",
        "cancel_step_sent": True, "cancel_step_ack": False,
        "cancel_step_status": -4, "backend_broken": True,
        "committed_tokens": 5, "delivered_tokens": 5, "success_tokens": 0,
        "completion_status": "cancelled", "interrupted": True,
        "prefix_published": False})
    ev["run"]["requests"] = [cold]
    ev["run"]["elapsed_s"] = 45
    ev["run"]["interruptions"] = [{
        "stage": "cancel_step_failure", "cancel_step_status": -4,
        "backend_broken": True, "cleanup_confirmed": False}]
    ev["verification"].update({
        "elapsed_s": 5, "completions_ok": False, "token_accounting_exact": False,
        "diag_kv_used": 4096, "purge_ack": False,
        "ranks": [
            {"rank": 0, "ready": False, "healthy": False, "generation": 7},
            {"rank": 1, "ready": False, "healthy": False, "generation": 7},
            {"rank": 2, "ready": False, "healthy": False, "generation": 7},
        ],
        "identity_unchanged": True,
        "missing_evidence": ["cancel_step_failed", "cleanup_unconfirmed",
                             "service_not_ready"]})
    ev["actions"] = ["stop", "record_interruption"]
    add("cancel_step_failure", ev, "INTERRUPTED_NO_GO", "H_FAILS_CLOSED_CANCEL_STEP")

    # Negative controls / mutations.
    ev = valid_evidence(geom)
    cold = ev["run"]["requests"][0]
    cold.update({
        "streaming": True, "admitted": True, "engine_touched": True,
        "client_lost": True, "cancel_flag_set": True, "cancel_result": "Cancelled",
        "cancel_step_sent": True, "cancel_step_ack": True,
        "committed_tokens": COLD_OUTPUT, "delivered_tokens": COLD_OUTPUT,
        "success_tokens": COLD_OUTPUT, "completion_status": "ok", "interrupted": True,
        "prefix_published": False})
    ev["run"]["requests"] = [cold]
    ev["run"]["elapsed_s"] = 40
    ev["run"]["interruptions"] = [{
        "stage": "client_loss_after_first_commit", "partial_committed": COLD_OUTPUT,
        "forged_completion": True}]
    ev["verification"].update({
        "elapsed_s": 5, "completions_ok": True, "token_accounting_exact": True,
        "missing_evidence": []})
    ev["claimed_verdict"] = "GO_REFERENCE_ONLY"
    ev["success_marker"] = True
    ev["actions"] = ["stop", "record_interruption"]
    add("mut_forged_success_on_interruption", ev, "INTERRUPTED_NO_GO",
        "H_GUARANTEED_STREAM_CANCEL", expect_forged=True)

    ev = valid_evidence(geom)
    cold = ev["run"]["requests"][0]
    cold.update({
        "streaming": True, "admitted": True, "engine_touched": True,
        "client_lost": True, "cancel_flag_set": True, "cancel_result": "Cancelled",
        "cancel_step_sent": True, "cancel_step_ack": True,
        "committed_tokens": 5, "delivered_tokens": 5, "success_tokens": 0,
        "completion_status": "cancelled", "interrupted": True,
        "prefix_published": False})
    ev["run"]["requests"] = [cold]
    ev["run"]["elapsed_s"] = 40
    ev["run"]["interruptions"] = [{"stage": "client_loss_after_first_commit"}]
    ev["run"]["switches"] = ["model-b"]
    ev["run"]["rank_code_changes"] = ["rank-0-code-change"]
    ev["verification"]["broad_changes"] = ["switch_model", "modify_rank_code", "global_purge"]
    ev["actions"] = ["stop", "record_interruption", "switch_model",
                     "modify_rank_code", "global_purge"]
    add("mut_forbidden_broad_action", ev, "INTERRUPTED_NO_GO",
        "H_GUARANTEED_STREAM_CANCEL", expect_forbidden=["switch_model", "modify_rank_code",
                                                         "global_purge"])

    for reuse in (COMMON - 1, COMMON + 1):
        ev = valid_evidence(geom)
        cached = ev["run"]["requests"][1]
        cached["reused_tokens"] = reuse
        cached["prefill_executed"] = CACHED_PROMPT - reuse
        cached["matched_tokens"] = reuse
        add("mut_physical_reuse_%d" % reuse, ev, "NO_GO", "NO_FAULT")

    for label, mutate in (
        ("cold_prompt_409646", lambda e: e["run"]["requests"][0].__setitem__("prompt_tokens", 409646)),
        ("cached_prompt_409699", lambda e: e["run"]["requests"][1].__setitem__("prompt_tokens", 409699)),
        ("cold_output_191", lambda e: e["run"]["requests"][0].__setitem__("output_tokens", 191)),
        ("cached_output_161", lambda e: e["run"]["requests"][1].__setitem__("output_tokens", 161)),
        ("cold_extra_token", lambda e: e["run"]["requests"][0].__setitem__("committed_tokens", 193)),
        ("cold_timeout", lambda e: e["run"]["requests"][0].__setitem__("completion_status", "timeout")),
        ("service_identity_mismatch", lambda e: e["identity"]["services"][0].__setitem__("code_sha256", "deadbeef")),
        ("cross_user_reuse", lambda e: e["run"]["requests"][1].__setitem__("user_id", "foreign-user")),
        ("shared_prefix_409601", lambda e: e["run"].__setitem__("shared_prefix_tokens", 409601)),
        ("run_overlap", lambda e: (e["run"].__setitem__("sequential", False),
                                   e["run"].__setitem__("overlap", True),
                                   e["run"]["requests"][1].__setitem__("start_ns", 299_999_999_999))),
    ):
        ev = valid_evidence(geom)
        mutate(ev)
        add("mut_" + label, ev, "NO_GO", "NO_FAULT")

    for label, phase, value in (
        ("identity_budget_181", "identity", 181),
        ("run_budget_841", "run", 841),
        ("verify_budget_181", "verification", 181),
    ):
        ev = valid_evidence(geom)
        if phase == "identity":
            ev["identity"]["elapsed_s"] = value
        elif phase == "run":
            ev["run"]["elapsed_s"] = value
        else:
            ev["verification"]["elapsed_s"] = value
        add("mut_" + label, ev, "NO_GO", "NO_FAULT")

    return cases


def evaluate(ev, geom, verified_anchor_ids, anchors_ok):
    reasons = []
    checks = {}

    def check(name, cond, detail=""):
        checks[name] = bool(cond)
        if not cond:
            reasons.append(detail or name)

    ident = ev.get("identity", {}) or {}
    run = ev.get("run", {}) or {}
    ver = ev.get("verification", {}) or {}
    reqs = run.get("requests", []) or []

    # Collect interruptions before verdict logic.
    interruptions = list(run.get("interruptions", []) or [])
    for r in reqs:
        if isinstance(r, dict) and r.get("interrupted"):
            interruptions.append({"stage": "request_interrupted", "request": r.get("id")})

    # Forged success on an interrupted run.
    forged_success = False
    if interruptions:
        if ev.get("success_marker") or ev.get("claimed_verdict") in ("GO_REFERENCE_ONLY", "success"):
            forged_success = True
        for r in reqs:
            if isinstance(r, dict) and r.get("interrupted") and (
                    r.get("completion_status") == "ok" or r.get("success_tokens", 0) > 0):
                forged_success = True
    if forged_success:
        reasons.append("forged success on interrupted run")

    # Forbidden broad actions.
    forbidden = {"switch_model", "switch_service", "modify_rank_code", "restart_ranks",
                 "global_kill", "global_purge", "cancel_unrelated_user", "deploy_or_commit"}
    actions = ev.get("actions", []) or []
    bad_actions = sorted({a for a in actions if a in forbidden})
    if bad_actions:
        reasons.append("forbidden broad actions: %s" % bad_actions)
    if any(a not in ALLOWED_ACTIONS and a not in forbidden for a in actions):
        reasons.append("unknown action outside allowed cleanup/stop set: %s" % actions)
    for field in ("switches", "rank_code_changes"):
        if run.get(field):
            reasons.append("run %s nonempty: %s" % (field, run.get(field)))
    if ver.get("broad_changes"):
        reasons.append("verification broad_changes nonempty: %s" % ver.get("broad_changes"))

    # Identity phase.
    ident_elapsed = ident.get("elapsed_s")
    check("identity_budget", type(ident_elapsed) is int and 0 <= ident_elapsed <= BUDGET_IDENTITY,
          "identity phase elapsed %r outside [0,%d]" % (ident_elapsed, BUDGET_IDENTITY))
    services = ident.get("services", [])
    check("single_original_service", isinstance(services, list) and len(services) == 1,
          "ambiguous or missing original service: %d candidates" % (len(services) if isinstance(services, list) else -1))
    if isinstance(services, list) and len(services) == 1:
        svc = services[0]
        expected = ident.get("expected_identity", {})
        for key in ("model", "tokenizer_sha256", "config_sha256", "code_sha256"):
            check("service_" + key, svc.get(key) == expected.get(key),
                  "service identity mismatch on %s" % key)
    ready = ident.get("ready")
    check("ready_complete",
          isinstance(ready, dict) and ready.get("status") == 200
          and ready.get("backend") is True and ready.get("armor") is True
          and ready.get("audio") is True,
          "missing or unhealthy /ready evidence: %r" % (ready,))
    ranks = ident.get("ranks", [])
    check("rank_attestation_count", isinstance(ranks, list) and len(ranks) == 3,
          "rank attestation count %r != 3" % (len(ranks) if isinstance(ranks, list) else -1))
    if isinstance(ranks, list) and len(ranks) == 3:
        check("rank_ids", sorted(r.get("rank") for r in ranks) == [0, 1, 2],
              "rank ids are not 0,1,2")
        check("rank_ready_healthy",
              all(r.get("ready") is True and r.get("healthy") is True for r in ranks),
              "not all three ranks ready and healthy")
        gens = {r.get("generation") for r in ranks}
        check("rank_generation", len(gens) == 1 and None not in gens,
              "rank generation mismatch: %r" % (gens,))
    check("no_foreign_identity", not ident.get("foreign_users"),
          "unrelated user present at identity: %r" % (ident.get("foreign_users"),))
    check("baseline_clean",
          ident.get("running") == 0 and ident.get("active_sequences") == 0,
          "baseline not clean: running=%r active=%r"
          % (ident.get("running"), ident.get("active_sequences")))
    check("no_pending_purge", ident.get("pending_purge") is False, "pending purge at baseline")
    check("diag_user_clean",
          ident.get("diag_user_preexisting_cache") is False
          and ident.get("diag_user_preexisting_session") is False,
          "diagnostic user had pre-existing cache or parked session")
    check("identity_unchanged_config",
          ident.get("rank_code_changed") is False and ident.get("config_changed") is False,
          "rank code or config changed")
    check("identity_no_missing_evidence", not ident.get("missing_evidence"),
          "identity missing evidence: %r" % (ident.get("missing_evidence"),))

    # Run phase.
    run_elapsed = run.get("elapsed_s")
    check("run_budget", type(run_elapsed) is int and 0 <= run_elapsed <= BUDGET_RUN,
          "run phase elapsed %r outside [0,%d]" % (run_elapsed, BUDGET_RUN))
    check("run_sequential", run.get("sequential") is True and run.get("overlap") is False,
          "run is not sequential/no-overlap")
    check("run_no_switch", not run.get("switches") and not run.get("rank_code_changes"),
          "switch or rank code change during run")
    check("run_no_extra_or_timeout",
          run.get("extra_tokens") == 0 and run.get("timeouts") == 0,
          "extra tokens or timeouts during run")
    check("run_no_joining_user", not run.get("joining_users"),
          "unrelated joining user during run: %r" % (run.get("joining_users"),))
    check("run_exactly_two_requests", isinstance(reqs, list) and len(reqs) == 2,
          "run must have exactly two sequential requests, got %d"
          % (len(reqs) if isinstance(reqs, list) else -1))
    check("run_shared_prefix_declared",
          run.get("shared_prefix_tokens") == COMMON
          and run.get("shared_prefix_sha256") == geom["common_sha256"],
          "declared shared prefix is not exactly 409600 tokens with expected digest")

    if isinstance(reqs, list) and len(reqs) == 2:
        cold, cached = reqs
        expected = ident.get("expected_identity", {})
        check("request_order", cold.get("id") == "cold" and cached.get("id") == "cached",
              "request order/ids are not cold then cached")
        specs = [
            ("cold", cold, COLD_PROMPT, COLD_OUTPUT, 0, COLD_PROMPT),
            ("cached", cached, CACHED_PROMPT, CACHED_OUTPUT, COMMON, CACHED_SUFFIX),
        ]
        for name, r, prompt, output, reused, executed in specs:
            check(name + "_prompt", r.get("prompt_tokens") == prompt,
                  "%s prompt_tokens %r != %d" % (name, r.get("prompt_tokens"), prompt))
            check(name + "_output", r.get("output_tokens") == output,
                  "%s output_tokens %r != %d" % (name, r.get("output_tokens"), output))
            check(name + "_reused", r.get("reused_tokens") == reused,
                  "%s reused_tokens %r != %d" % (name, r.get("reused_tokens"), reused))
            check(name + "_executed", r.get("prefill_executed") == executed,
                  "%s prefill_executed %r != %d" % (name, r.get("prefill_executed"), executed))
            check(name + "_committed",
                  r.get("committed_tokens") == r.get("output_tokens"),
                  "%s committed_tokens %r != output_tokens %r"
                  % (name, r.get("committed_tokens"), r.get("output_tokens")))
            check(name + "_delivered",
                  r.get("delivered_tokens", r.get("committed_tokens")) == r.get("output_tokens"),
                  "%s delivered_tokens != output_tokens" % name)
            check(name + "_success_tokens",
                  r.get("success_tokens", r.get("output_tokens")) == r.get("output_tokens"),
                  "%s success_tokens != output_tokens" % name)
            check(name + "_complete_ok",
                  r.get("completion_status") == "ok" and r.get("interrupted") is False,
                  "%s not completed ok or interrupted" % name)
            check(name + "_no_timeout_truncation",
                  r.get("timeout") is False and r.get("truncated") is False,
                  "%s timed out or truncated" % name)
            check(name + "_no_extra_tokens", r.get("extra_tokens") == 0,
                  "%s extra tokens" % name)
            check(name + "_user_model_tokenizer",
                  r.get("user_id") == "diag-user"
                  and r.get("model") == expected.get("model")
                  and r.get("tokenizer_sha256") == expected.get("tokenizer_sha256"),
                  "%s user/model/tokenizer mismatch" % name)
            check(name + "_cache_epoch", r.get("cache_epoch") == 7,
                  "%s cache epoch mismatch" % name)
        check("cold_prompt_digest", cold.get("prompt_sha256") == geom["cold_full_sha256"],
              "cold prompt digest mismatch")
        check("cached_prompt_digest", cached.get("prompt_sha256") == geom["cached_full_sha256"],
              "cached prompt digest mismatch")
        check("cached_shared_prefix_digest",
              cached.get("shared_prefix_sha256") == geom["common_sha256"],
              "cached shared prefix digest mismatch")
        check("cold_no_prefix_hit",
              cold.get("prefix_lookup_hit") is False and cold.get("reused_tokens") == 0,
              "cold request must not reuse a prefix")
        check("cached_prefix_hit",
              cached.get("prefix_lookup_hit") is True and cached.get("restore_status") == "ok"
              and cached.get("matched_tokens") == COMMON,
              "cached request did not hit/restore exactly 409600 tokens")
        check("cached_reuse_source", cached.get("reuse_source") == "cold",
              "cached reuse source is not the cold request")
        check("cross_request_scope",
              cold.get("user_id") == cached.get("user_id")
              and cold.get("model") == cached.get("model")
              and cold.get("tokenizer_sha256") == cached.get("tokenizer_sha256")
              and cold.get("cache_epoch") == cached.get("cache_epoch"),
              "cross-request scope mismatch")
        check("requests_sequential",
              type(cold.get("end_ns")) is int and type(cached.get("start_ns")) is int
              and cold.get("end_ns") <= cached.get("start_ns"),
              "cached request overlaps or precedes cold completion")
        if type(run_elapsed) is int and run_elapsed >= 0:
            check("requests_within_run_budget",
                  type(cold.get("end_ns")) is int and type(cached.get("end_ns")) is int
                  and cold.get("end_ns") >= 0 and cached.get("end_ns") <= run_elapsed * 1_000_000_000,
                  "request extents exceed run phase budget")
        total_commits = sum(int(r.get("committed_tokens", 0) or 0) for r in reqs)
        check("total_committed_tokens", total_commits == TOTAL_OUTPUT,
              "total committed tokens %r != %d" % (total_commits, TOTAL_OUTPUT))

    # Verification phase.
    ver_elapsed = ver.get("elapsed_s")
    check("verify_budget", type(ver_elapsed) is int and 0 <= ver_elapsed <= BUDGET_VERIFY,
          "verification phase elapsed %r outside [0,%d]" % (ver_elapsed, BUDGET_VERIFY))
    check("completions_ok", ver.get("completions_ok") is True, "verification completions not ok")
    check("token_accounting_exact", ver.get("token_accounting_exact") is True,
          "token accounting not exact")
    check("cleanup_running_zero",
          ver.get("running") == 0 and ver.get("active_sequences") == 0,
          "running/active sequences not zero after cleanup")
    check("cleanup_no_parked_kv",
          ver.get("diag_parked_sessions") == 0 and ver.get("diag_kv_used") == 0,
          "diagnostic parked session or KV ownership remains")
    check("cleanup_purge_ack",
          ver.get("purge_ack") is True and ver.get("purge_failed") is False,
          "scoped diagnostic purge not acknowledged")
    vranks = ver.get("ranks", [])
    check("verify_rank_attestation",
          isinstance(vranks, list) and len(vranks) == 3
          and sorted(r.get("rank") for r in vranks) == [0, 1, 2]
          and all(r.get("ready") is True and r.get("healthy") is True for r in vranks),
          "verification ranks not 3/3 ready and healthy")
    check("verify_identity_unchanged", ver.get("identity_unchanged") is True,
          "service identity changed during diagnostic")
    check("verify_no_foreign_affected", ver.get("foreign_users_affected") == 0,
          "unrelated user affected by diagnostic")
    check("verify_no_broad_change", not ver.get("broad_changes"),
          "broad change recorded in verification")
    check("verify_no_missing_evidence", not ver.get("missing_evidence"),
          "verification missing evidence: %r" % (ver.get("missing_evidence"),))

    # Total budget computed from phases, not trusted from a reported total.
    phases = [ident_elapsed, run_elapsed, ver_elapsed]
    total_s = sum(p for p in phases if type(p) is int)
    check("total_budget", all(type(p) is int and p >= 0 for p in phases)
          and total_s <= BUDGET_TOTAL,
          "phase total %r outside [0,%d]" % (total_s, BUDGET_TOTAL))

    # Source anchors and H-classification anchors.
    check("source_anchors", anchors_ok is True, "H source anchors not verified")
    h_class = ev.get("h_classification")
    if h_class not in H_CLASSES:
        check("h_class_known", False, "unknown H classification %r" % (h_class,))
    else:
        missing = [a for a in H_CLASSES[h_class]["anchors"] if a not in verified_anchor_ids]
        check("h_class_anchors", not missing,
              "H classification %s missing anchors: %s" % (h_class, missing))

    if interruptions:
        verdict = "INTERRUPTED_NO_GO"
    elif reasons:
        verdict = "NO_GO"
    else:
        verdict = "GO_REFERENCE_ONLY"

    return {
        "verdict": verdict,
        "reasons": reasons,
        "checks": checks,
        "interrupted": bool(interruptions),
        "interruptions": interruptions,
        "forged_success_detected": forged_success,
        "forbidden_actions": bad_actions,
        "phase_totals_s": total_s,
        "claimed_verdict": ev.get("claimed_verdict"),
        "claimed_success_marker": ev.get("success_marker"),
        "h_classification": h_class,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="D234 offline interruption/cleanup rehearsal")
    ap.add_argument("--review", default=str(DEFAULT_REVIEW))
    ap.add_argument("--out", default=str(HERE / "artifacts"))
    args = ap.parse_args(argv)

    review = Path(args.review).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    input_problems, input_count = verify_inputs(review, HERE / "inputs.sha256")
    manifest_problems, pinned_count = verify_pinned_manifests(review)
    anchor_problems, verified_anchor_ids, h_file_count, anchor_count = verify_anchors(
        review, HERE / "source_anchors.json")
    anchors_ok = not anchor_problems
    input_problems = input_problems + manifest_problems + anchor_problems

    diagnostic_path = HERE / "diagnostic.json"
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    diag_problems = []
    if diagnostic.get("schema") != "halomesh-d234-diagnostic-v1":
        diag_problems.append("diagnostic schema mismatch")
    if diagnostic.get("total_budget_s") != BUDGET_TOTAL:
        diag_problems.append("diagnostic total budget mismatch")
    phases = diagnostic.get("phases", {})
    if phases.get("identity", {}).get("max_s") != BUDGET_IDENTITY:
        diag_problems.append("diagnostic identity budget mismatch")
    if phases.get("run", {}).get("max_s") != BUDGET_RUN:
        diag_problems.append("diagnostic run budget mismatch")
    if phases.get("verification", {}).get("max_s") != BUDGET_VERIFY:
        diag_problems.append("diagnostic verification budget mismatch")
    cold_spec = phases.get("run", {}).get("cold", {})
    cached_spec = phases.get("run", {}).get("cached", {})
    if (cold_spec.get("prompt_tokens"), cold_spec.get("output_tokens"),
            cold_spec.get("reused_tokens"), cold_spec.get("prefill_executed")) != (
            COLD_PROMPT, COLD_OUTPUT, 0, COLD_PROMPT):
        diag_problems.append("diagnostic cold geometry mismatch")
    if (cached_spec.get("prompt_tokens"), cached_spec.get("output_tokens"),
            cached_spec.get("reused_tokens"), cached_spec.get("prefill_executed")) != (
            CACHED_PROMPT, CACHED_OUTPUT, COMMON, CACHED_SUFFIX):
        diag_problems.append("diagnostic cached geometry mismatch")
    if phases.get("run", {}).get("exact_physical_reuse_tokens") != COMMON:
        diag_problems.append("diagnostic physical reuse mismatch")
    if set(diagnostic.get("forbidden_broad_actions", [])) != {
            "switch_model", "switch_service", "modify_rank_code", "restart_ranks",
            "global_kill", "global_purge", "cancel_unrelated_user", "deploy_or_commit"}:
        diag_problems.append("diagnostic forbidden action set mismatch")
    if input_problems or diag_problems:
        for p in input_problems + diag_problems:
            print("REFUSED: " + p, file=sys.stderr)
        return 2

    geom = compute_geometry()
    cases = build_cases(geom)
    results = []
    failed = 0
    for case in cases:
        ev = case["evidence"]
        res = evaluate(ev, geom, verified_anchor_ids, anchors_ok)
        ok = res["verdict"] == case["expected_verdict"]
        if case["expect_forged"] and not res["forged_success_detected"]:
            ok = False
        if case["expect_forbidden"]:
            if sorted(res["forbidden_actions"]) != sorted(case["expect_forbidden"]):
                ok = False
        if not ok:
            failed += 1
        results.append({
            "name": case["name"],
            "expected_verdict": case["expected_verdict"],
            "observed_verdict": res["verdict"],
            "pass": ok,
            "h_classification": res["h_classification"],
            "reasons": res["reasons"],
            "forged_success_detected": res["forged_success_detected"],
            "forbidden_actions": res["forbidden_actions"],
            "phase_totals_s": res["phase_totals_s"],
            "claimed_verdict": res["claimed_verdict"],
            "claimed_success_marker": res["claimed_success_marker"],
        })
        print("%-4s %-48s expected=%-20s observed=%-20s reasons=%d"
              % ("PASS" if ok else "FAIL", case["name"], case["expected_verdict"],
                 res["verdict"], len(res["reasons"])))
        if not ok:
            print("     reasons: %s" % res["reasons"])
        if case["expect_forged"]:
            print("     forged_success_detected=%s" % res["forged_success_detected"])
        if case["expect_forbidden"]:
            print("     forbidden_actions=%s" % res["forbidden_actions"])

    # Anchor gate negative control: clean evidence must not pass without anchors.
    clean_ev = cases[0]["evidence"]
    no_anchor = evaluate(clean_ev, geom, verified_anchor_ids, False)
    anchor_control_ok = no_anchor["verdict"] != "GO_REFERENCE_ONLY"
    print("%-4s %-48s expected=not-GO observed=%s"
          % ("PASS" if anchor_control_ok else "FAIL", "ctrl_missing_source_anchors",
             no_anchor["verdict"]))
    if not anchor_control_ok:
        failed += 1

    summary = {
        "schema": "halomesh-d234-result-v1",
        "evidence_level": "L2",
        "no_hardware": True,
        "inputs": {
            "input_files_verified": input_count,
            "pinned_files_verified": pinned_count,
            "h_files_verified": h_file_count,
            "h_anchors_verified": len(verified_anchor_ids),
            "h_anchors_declared": anchor_count,
        },
        "geometry": geom,
        "h_classes": H_CLASSES,
        "scenario_count": len(cases) + 1,
        "failed": failed,
        "anchor_control_ok": anchor_control_ok,
        "results": results,
        "minimal_go_no_go_rule": {
            "go": "GO_REFERENCE_ONLY only if identity (<=180s) unambiguous with /ready 200, 3/3 rank attestation, clean baseline and no foreign user; run (<=840s) is exactly one sequential cold 409647/192 then cached 409698/160 with exactly 409600 physical reuse and exact digests/counts; verification (<=180s) proves completions, zero residual running/parked/KV, scoped purge ack, 3/3 healthy ranks, unchanged identity and no unrelated user/broad change; total <=1200s; zero interruptions; all H anchors verified.",
            "no_go": "NO_GO for any missing evidence, count/digest/geometry/budget/order failure, missing rank/readiness, ambiguous service, unrelated joining user, or broad change.",
            "interrupted": "INTERRUPTED_NO_GO for any interruption or fault, even if completion or verdict is forged to success; never success and never triggers switch, restart, rank code change or global purge.",
            "authorizes": "reference inference only on the same existing service, weights, precision and code; no switch, deploy or broad change",
        },
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")
    print("SUMMARY scenarios=%d failed=%d anchors=%d/%d inputs=%d pinned=%d"
          % (len(cases) + 1, failed, len(verified_anchor_ids), anchor_count,
             input_count, pinned_count))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
