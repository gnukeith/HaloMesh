#!/usr/bin/env python3
"""md1 local fixture-only comparison controller.

Runs the mandated comparison protocol for one candidate arm against the original:
ten balanced pairs, independent histories, cache separation and an interruption
between arms, predefined change/noise decisions, and a negative control.

This file contains no operational, service, remote or target capability. It opens no
socket, spawns no process and touches no device. Its only inputs are local files and
local fixture data structures.

Nothing it prints or writes is a hardware speed measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import md1_fixture as fx

SECOND_NS = 1_000_000_000
WINDOW_NS = 10 * SECOND_NS
MIN_ROLLING_TOKENS = 400
LIMIT_POSITIONS = 1_048_576
PRIMARY_HISTORY_TOKENS = 409_600
RESERVE_TOKENS = 16_384
SPECULATIVE_TOKENS = 256
RUN_SEED = 0x6D643131
DEFAULT_INTERRUPTION_NS = 2_000_000_000

FORBIDDEN_MODULES = frozenset({
    "socket", "subprocess", "http", "urllib", "pty", "paramiko", "requests",
    "ftplib", "telnetlib", "smtplib", "asyncio", "multiprocessing", "ctypes",
})
FORBIDDEN_ATTRS = frozenset({
    "system", "popen", "execv", "execve", "spawnv", "spawnl", "fork", "forkpty",
})

REQUIRED_FIELDS = {
    "prefix_lookup": ("key", "hit", "epoch"),
    "restore": ("key", "status", "epoch"),
    "prefill_begin": ("input_count",),
    "prefill_end": ("input_count", "reused", "executed"),
    "proposal_offer": ("offered",),
    "realized_draft": ("realized",),
    "verification": ("eligible", "executed", "rejected", "discarded", "unused", "replay"),
    "accepted_prefix": ("accepted",),
    "target_commit": ("tokens", "token"),
    "client_receipt": ("tokens",),
    "completion": ("status",),
}


# --------------------------------------------------------------------------
# timing helpers, re-implemented to mirror d64/workload_eval.py
# --------------------------------------------------------------------------

def pct(values, p):
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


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
    """Continuous-time exact floor over [start, end); closed-left, open-right, ns."""
    span = end - start
    if span < window:
        return {"eligible_10s": False, "duration_s": round(span / 1e9, 3),
                "reason": "active span < 10s", "passed_400": None}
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


# --------------------------------------------------------------------------
# integrity
# --------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_and_verify(manifest_path: Path, rules_path: Path):
    problems = []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    claimed = manifest.get("self_sha256")
    body = dict(manifest)
    body.pop("self_sha256", None)
    recomputed = sha256_bytes(
        (json.dumps(body, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    if claimed != recomputed:
        problems.append("manifest self_sha256 mismatch: frozen manifest was altered")
    rules_sha = sha256_bytes(rules_path.read_bytes())
    if manifest.get("decision_rules", {}).get("sha256") != rules_sha:
        problems.append("decision rules hash does not match the hash frozen in the manifest")
    return manifest, rules, problems


def audit_source(paths):
    """Refuse any operational, service, remote or target capability in our own source."""
    import ast
    problems = []
    for p in paths:
        tree = ast.parse(Path(p).read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in FORBIDDEN_MODULES:
                        problems.append("forbidden import %s in %s" % (alias.name, p))
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root in FORBIDDEN_MODULES:
                    problems.append("forbidden import from %s in %s" % (node.module, p))
            elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
                problems.append("forbidden attribute %s in %s" % (node.attr, p))
    return problems


# --------------------------------------------------------------------------
# journal
# --------------------------------------------------------------------------

def journal_state(path: Path):
    """Strict closed-state check over the append-only journal."""
    problems = []
    if not path.exists():
        return True, problems, 0
    records = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            problems.append("journal line %d is not valid JSON" % (i + 1))
            return False, problems, len(records)
    if not records:
        problems.append("journal exists but holds no records")
        return False, problems, 0
    if records[-1].get("type") != "run_close":
        problems.append("last journal record is %r, not run_close" % records[-1].get("type"))
    open_arms, open_leases = {}, {}
    closed = False
    for r in records:
        t = r.get("type")
        if closed and t != "run_open":
            problems.append("record %r follows run_close" % (t,))
            continue
        if t == "run_open":
            if open_arms or open_leases:
                problems.append("run_open while arms or leases were open")
            closed = False
        elif t == "arm_open":
            key = (r.get("pair"), r.get("slot"))
            if key in open_arms:
                problems.append("arm_open twice for pair %s slot %s" % key)
            open_arms[key] = r
        elif t == "arm_close":
            key = (r.get("pair"), r.get("slot"))
            if key not in open_arms:
                problems.append("arm_close without arm_open for pair %s slot %s" % key)
            else:
                del open_arms[key]
        elif t == "lease_open":
            open_leases[r.get("epoch")] = r
        elif t == "lease_close":
            if r.get("epoch") not in open_leases:
                problems.append("lease_close without lease_open for epoch %s" % r.get("epoch"))
            else:
                del open_leases[r.get("epoch")]
        elif t == "interruption":
            if r.get("ns") is None:
                problems.append("interruption record without a duration")
        elif t == "attempt_interrupted":
            problems.append("attempt was interrupted at pair %s and can never be resumed"
                            % (r.get("pair"),))
        elif t == "run_close":
            closed = True
        else:
            problems.append("unknown journal record type %r" % (t,))
    for key in sorted(open_arms):
        problems.append("arm left open: pair %s slot %s" % key)
    for epoch in sorted(open_leases):
        problems.append("cache lease left open: epoch %s" % epoch)
    if not closed:
        problems.append("run was never closed")
    return (not problems), problems, len(records)


def journal_append(path: Path, record: dict):
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


# --------------------------------------------------------------------------
# arm analysis
# --------------------------------------------------------------------------

def analyse_arm(run, expected_tree_sha, rules):
    gates, problems = {}, []
    declared = run["declared"]
    events = run["events"]
    n_streams = declared["streams"]

    gates["identity"] = run.get("tree_sha256") == expected_tree_sha
    if not gates["identity"]:
        problems.append("arm tree sha256 does not match the pinned tree for this arm")

    declared_hist_tokens = declared.get("history_tokens")
    history_declared_ok = (
        isinstance(declared_hist_tokens, list)
        and len(declared_hist_tokens) == n_streams
        and all(type(h) is int and h > 0 for h in declared_hist_tokens))
    hist_iter = declared_hist_tokens if history_declared_ok else []
    if not history_declared_ok:
        problems.append("declared history_tokens must be one positive integer per stream")

    raw_history_ids = run.get("history_ids")
    raw_seeds = run.get("seeds")
    raw_cache_keys = run.get("cache_keys")
    history_ids = list(raw_history_ids) if isinstance(raw_history_ids, list) else []
    seeds = list(raw_seeds) if isinstance(raw_seeds, list) else []
    declared_cache_keys = list(raw_cache_keys) if isinstance(raw_cache_keys, list) else []
    declared_cache_ok = (
        len(declared_cache_keys) == n_streams
        and len(set(declared_cache_keys)) == n_streams
        and all(isinstance(k, str) and k for k in declared_cache_keys))
    identities_ok = (
        len(history_ids) == n_streams and len(set(history_ids)) == n_streams
        and all(isinstance(x, str) and x for x in history_ids)
        and len(seeds) == n_streams and len(set(seeds)) == n_streams
        and all(type(x) is int for x in seeds))
    if not identities_ok:
        problems.append("arm must hold one unique history id and seed per stream")

    domains = sorted({e["domain"] for e in events})
    gates["single_domain"] = len(domains) == 1
    if not gates["single_domain"]:
        problems.append("arm mixes monotonic domains: %s" % domains)

    missing = sorted({"%s.%s" % (e["kind"], f) for e in events
                      for f in REQUIRED_FIELDS.get(e["kind"], ()) if f not in e})
    gates["required_fields"] = not missing
    if missing:
        problems.append("required fields absent: %s" % missing)

    # headroom
    headroom_ok = True
    for h in hist_iter:
        if h + declared["reserve_tokens"] + declared["speculative_tokens"] > LIMIT_POSITIONS:
            headroom_ok = False
            problems.append("history %d + reserve + speculative exceeds %d positions"
                            % (h, LIMIT_POSITIONS))
    primary_history = bool(hist_iter) and all(h >= PRIMARY_HISTORY_TOKENS for h in hist_iter)

    # token accounting
    commits = {}
    accepted = {}
    tokens = set()
    dup_tokens = []
    receipts = {}
    for e in events:
        key = (e["stream"], e["step"])
        if e["kind"] == "target_commit":
            commits[key] = commits.get(key, 0) + int(e["tokens"])
            tok = e["token"]
            if tok in tokens:
                dup_tokens.append(tok)
            tokens.add(tok)
        elif e["kind"] == "accepted_prefix":
            accepted[key] = int(e["accepted"])
        elif e["kind"] == "client_receipt":
            receipts.setdefault(e["stream"], []).append((e["time_ns"], int(e["tokens"])))

    accounting = True
    for key, n in commits.items():
        if key not in accepted:
            accounting = False
            problems.append("commit without accepted_prefix at stream %s step %s" % key)
        elif n != accepted[key] + 1:
            accounting = False
            problems.append("stream %s step %s committed %d but accepted %d"
                            % (key[0], key[1], n, accepted[key]))
    for key in accepted:
        if key not in commits:
            accounting = False
            problems.append("accepted prefix without any commit at stream %s step %s" % key)
    if dup_tokens:
        accounting = False
        problems.append("target token counted more than once: %d duplicates" % len(dup_tokens))
    gates["token_accounting"] = accounting

    prefill_rows = []
    prefill_evidence_ok = True
    prefill_consistent_ok = True
    for i in range(n_streams):
        begins = [e for e in events
                  if e.get("stream") == i and e.get("kind") == "prefill_begin"]
        ends = [e for e in events
                if e.get("stream") == i and e.get("kind") == "prefill_end"]
        if len(begins) != 1 or len(ends) != 1:
            prefill_evidence_ok = False
            prefill_consistent_ok = False
            problems.append("stream %d requires exactly one prefill_begin and one prefill_end" % i)
            prefill_rows.append(None)
            continue
        b_in = begins[0].get("input_count")
        e_in = ends[0].get("input_count")
        reused = ends[0].get("reused")
        executed = ends[0].get("executed")
        if not all(type(v) is int and v >= 0 for v in (b_in, e_in, reused, executed)):
            prefill_evidence_ok = False
            prefill_consistent_ok = False
            problems.append("stream %d prefill counts are absent or not nonnegative integers" % i)
            prefill_rows.append(None)
            continue
        declared_h = hist_iter[i] if history_declared_ok else None
        row_ok = (declared_h is not None and b_in == declared_h and e_in == declared_h
                  and reused + executed == e_in)
        if not row_ok:
            prefill_consistent_ok = False
            problems.append("stream %d prefill input/reused/executed do not match its declared history" % i)
        prefill_rows.append({"stream": i, "declared": declared_h,
                             "input_count": b_in, "reused": reused,
                             "executed": executed})

    # per-stream restore/prefill/visibility/terminal bindings
    stream_evidence_ok = True
    restore_binding_ok = True
    restore_invalid = False
    prefill_division_ok = True
    prefill_division_invalid = False
    visible_ok = True
    visible_invalid = False
    completion_ok = True
    completion_invalid = False
    by_stream = {}
    for e in events:
        if e.get("stream") is not None:
            by_stream.setdefault(e["stream"], []).append(e)

    for i in range(n_streams):
        rows_i = by_stream.get(i, [])
        lookups = [e for e in rows_i if e.get("kind") == "prefix_lookup"]
        restores_i = [e for e in rows_i if e.get("kind") == "restore"]
        begins_i = [e for e in rows_i if e.get("kind") == "prefill_begin"]
        ends_i = [e for e in rows_i if e.get("kind") == "prefill_end"]
        first_tokens = [e["time_ns"] for e in rows_i
                        if e.get("kind") == "first_engine_token"]
        visibles = [e for e in rows_i if e.get("kind") == "first_visible_answer"]
        completions_i = [e for e in rows_i if e.get("kind") == "completion"]
        declared_key = declared_cache_keys[i] if declared_cache_ok else None
        hit = None

        if len(lookups) != 1:
            stream_evidence_ok = False
            restore_binding_ok = False
            if len(lookups) > 1:
                restore_invalid = True
            problems.append("stream %d requires exactly one prefix_lookup event" % i)
        else:
            lookup = lookups[0]
            if "hit" not in lookup:
                stream_evidence_ok = False
                restore_binding_ok = False
                problems.append("stream %d prefix_lookup.hit is absent" % i)
            elif type(lookup["hit"]) is not bool:
                restore_binding_ok = False
                restore_invalid = True
                problems.append("stream %d prefix_lookup.hit is not a boolean" % i)
            else:
                hit = lookup["hit"]
            if "key" not in lookup or "epoch" not in lookup:
                stream_evidence_ok = False
                restore_binding_ok = False
                problems.append("stream %d prefix_lookup lacks key or epoch" % i)
            else:
                lkey = lookup["key"]
                if not isinstance(lkey, str) or not lkey:
                    restore_binding_ok = False
                    restore_invalid = True
                    problems.append("stream %d prefix_lookup.key is invalid" % i)
                elif declared_key is not None and lkey != declared_key:
                    restore_binding_ok = False
                    restore_invalid = True
                    problems.append(
                        "stream %d prefix_lookup key differs from its declared cache key" % i)
                if lookup["epoch"] != run["cache_epoch"]:
                    restore_binding_ok = False
                    restore_invalid = True
                    problems.append(
                        "stream %d prefix_lookup epoch differs from the arm epoch" % i)

        if hit is True:
            if len(restores_i) == 0:
                stream_evidence_ok = False
                restore_binding_ok = False
                problems.append("stream %d warm prefix_lookup requires one restore" % i)
            elif len(restores_i) > 1:
                stream_evidence_ok = False
                restore_binding_ok = False
                restore_invalid = True
                problems.append("stream %d has %d restore events; expected one"
                                % (i, len(restores_i)))
            else:
                restore = restores_i[0]
                if "key" not in restore or "epoch" not in restore:
                    stream_evidence_ok = False
                    restore_binding_ok = False
                    problems.append("stream %d restore lacks key or epoch" % i)
                else:
                    if len(lookups) == 1 and restore["key"] != lookups[0].get("key"):
                        restore_binding_ok = False
                        restore_invalid = True
                        problems.append("stream %d restore key differs from its prefix_lookup" % i)
                    if declared_key is not None and restore["key"] != declared_key:
                        restore_binding_ok = False
                        restore_invalid = True
                        problems.append(
                            "stream %d restore key differs from its declared cache key" % i)
                    if restore["epoch"] != run["cache_epoch"] or (
                            len(lookups) == 1 and restore["epoch"] != lookups[0].get("epoch")):
                        restore_binding_ok = False
                        restore_invalid = True
                        problems.append(
                            "stream %d restore epoch differs from lookup/arm epoch" % i)
        elif hit is False and restores_i:
            stream_evidence_ok = False
            restore_binding_ok = False
            restore_invalid = True
            problems.append("stream %d cold prefix_lookup must not carry restore events" % i)

        prow = prefill_rows[i]
        if prow is None or hit is None:
            prefill_division_ok = False
        else:
            if hit:
                division_ok = (prow["reused"] == prow["input_count"]
                               and prow["executed"] == 0)
            else:
                division_ok = (prow["reused"] == 0
                               and prow["executed"] == prow["input_count"])
            if not division_ok:
                prefill_division_ok = False
                prefill_division_invalid = True
                problems.append(
                    "stream %d prefill reused/executed division disagrees with lookup hit" % i)
            if (len(begins_i) == 1 and len(ends_i) == 1
                    and begins_i[0]["time_ns"] >= ends_i[0]["time_ns"]):
                prefill_division_ok = False
                prefill_division_invalid = True
                problems.append("stream %d prefill_end does not follow prefill_begin" % i)

        if len(visibles) == 0:
            visible_ok = False
            stream_evidence_ok = False
            problems.append("stream %d has no first_visible_answer event" % i)
        elif len(visibles) > 1:
            visible_ok = False
            visible_invalid = True
            stream_evidence_ok = False
            problems.append("stream %d has %d first_visible_answer events; expected one"
                            % (i, len(visibles)))
        else:
            visible = visibles[0]
            v_time = visible.get("time_ns")
            if type(v_time) is not int:
                visible_ok = False
                visible_invalid = True
                problems.append("stream %d first_visible_answer time is not an integer" % i)
            else:
                if first_tokens and v_time < min(first_tokens):
                    visible_ok = False
                    visible_invalid = True
                    problems.append(
                        "stream %d first_visible_answer precedes first_engine_token" % i)
                if len(completions_i) == 1:
                    c_time = completions_i[0].get("time_ns")
                    if type(c_time) is int and v_time >= c_time:
                        visible_ok = False
                        visible_invalid = True
                        problems.append(
                            "stream %d first_visible_answer is not before completion" % i)
            if "status" in visible and visible.get("status") != "ok":
                visible_ok = False
                visible_invalid = True
                problems.append("stream %d first_visible_answer status is not ok" % i)

        if len(completions_i) == 0:
            completion_ok = False
            stream_evidence_ok = False
            problems.append("stream %d has no completion event" % i)
        elif len(completions_i) > 1:
            completion_ok = False
            completion_invalid = True
            stream_evidence_ok = False
            problems.append("stream %d has %d completion events; expected one"
                            % (i, len(completions_i)))
        else:
            completion = completions_i[0]
            c_time = completion.get("time_ns")
            if "status" not in completion:
                completion_ok = False
                stream_evidence_ok = False
                problems.append("stream %d completion lacks status" % i)
            elif completion.get("status") != "ok":
                completion_ok = False
                completion_invalid = True
                problems.append("stream %d completion status is %r, not ok"
                                % (i, completion.get("status")))
            if type(c_time) is not int:
                completion_ok = False
                completion_invalid = True
                problems.append("stream %d completion time is not an integer" % i)
            else:
                if first_tokens and c_time <= min(first_tokens):
                    completion_ok = False
                    completion_invalid = True
                    problems.append(
                        "stream %d completion does not follow first_engine_token" % i)
                if len(visibles) == 1:
                    v_time = visibles[0].get("time_ns")
                    if type(v_time) is int and c_time <= v_time:
                        completion_ok = False
                        completion_invalid = True
                        problems.append(
                            "stream %d completion does not follow first_visible_answer" % i)
                receipt_times = [e["time_ns"] for e in rows_i
                                 if e.get("kind") == "client_receipt"]
                if receipt_times and c_time < max(receipt_times):
                    completion_ok = False
                    completion_invalid = True
                    problems.append(
                        "stream %d completion precedes its last client_receipt" % i)
        if any(e.get("kind") == "failure" for e in rows_i):
            completion_ok = False
            completion_invalid = True
            stream_evidence_ok = False
            problems.append("stream %d records failure evidence" % i)

    # steps
    step_bounds = {}
    for e in events:
        if e["step"] is None:
            continue
        b = step_bounds.setdefault(e["step"], [e["time_ns"], e["time_ns"]])
        b[0] = min(b[0], e["time_ns"])
        b[1] = max(b[1], e["time_ns"])
    step_ids = sorted(step_bounds)
    gates["has_steps"] = bool(step_ids)
    if not step_ids:
        problems.append("arm produced no steps")

    step_periods = []
    for i, s in enumerate(step_ids):
        if i + 1 < len(step_ids):
            step_periods.append(step_bounds[step_ids[i + 1]][0] - step_bounds[s][0])
        else:
            step_periods.append(step_bounds[s][1] - step_bounds[s][0])
    total_step_time = sum(step_periods)
    total_commits = sum(commits.values())
    commits_per_step = (total_commits / len(step_ids)) if step_ids else None

    zero_steps = [s for s in step_ids
                  if sum(v for k, v in commits.items() if k[1] == s) == 0]
    gates["every_step_commits"] = not zero_steps
    if zero_steps:
        problems.append("steps with zero committed tokens: %s" % zero_steps[:8])

    # streams
    streams_out = []
    floor_ok = True
    evidence_complete = True
    for i in range(n_streams):
        first_token = [e["time_ns"] for e in events
                       if e["stream"] == i and e["kind"] == "first_engine_token"]
        completion = [e for e in events
                      if e["stream"] == i and e["kind"] == "completion"]
        recs = sorted(receipts.get(i, []))
        delivered = sum(n for _, n in recs)
        committed_i = sum(v for k, v in commits.items() if k[0] == i)
        row = {"stream": i, "delivered_tokens": delivered, "committed_tokens": committed_i,
               "receipts": len(recs)}
        if delivered != committed_i:
            gates["token_accounting"] = False
            problems.append("stream %d delivered %d but committed %d"
                            % (i, delivered, committed_i))
        if not first_token or not completion:
            evidence_complete = False
            row["censored"] = True
            row["reason"] = "missing first_engine_token or completion"
            streams_out.append(row)
            continue
        a_start = min(first_token)
        a_end = completion[0]["time_ns"]
        if a_end <= a_start:
            evidence_complete = False
            row["censored"] = True
            row["reason"] = "active interval is not positive"
            streams_out.append(row)
            continue
        if any(t < a_start for t, _ in recs):
            gates["token_accounting"] = False
            problems.append("stream %d delivered before its first engine token" % i)
        ticks = []
        for t, n in recs:
            ticks.extend([t] * n)
        span = a_end - a_start
        row["active_start_ns"] = a_start
        row["active_end_ns"] = a_end
        row["active_s"] = round(span / 1e9, 3)
        row["committed_tok_s"] = round(delivered / (span / 1e9), 3)
        if delivered > declared["reserve_tokens"]:
            headroom_ok = False
            problems.append("stream %d generated %d tokens, above its reserve %d"
                            % (i, delivered, declared["reserve_tokens"]))
        gaps = []
        if ticks:
            gaps.append(ticks[0] - a_start)
            gaps.extend(b - a for a, b in zip(ticks, ticks[1:]))
            gaps.append(a_end - ticks[-1])
        row["gap_p99_token_ns"] = pct(gaps, 99)
        row["max_stall_ns"] = max(gaps) if gaps else None
        receipt_times = [t for t, _ in recs]
        rgaps = []
        if receipt_times:
            rgaps.append(receipt_times[0] - a_start)
            rgaps.extend(b - a for a, b in zip(receipt_times, receipt_times[1:]))
            rgaps.append(a_end - receipt_times[-1])
        row["gap_p99_receipt_ns"] = pct(rgaps, 99)
        row["rolling"] = rolling_10s(ticks, a_start, a_end)
        if row["rolling"]["eligible_10s"]:
            if not row["rolling"]["passed_400"]:
                floor_ok = False
                problems.append("stream %d worst rolling 10 s holds %d tokens"
                                % (i, row["rolling"]["worst_10s_tokens"]))
        else:
            evidence_complete = False
            problems.append("stream %d active span is below the 10 s window" % i)
        if row["committed_tok_s"] < rules["floor"]["min_committed_tok_s_per_stream"]:
            floor_ok = False
            problems.append("stream %d committed %.3f tok/s, below the floor"
                            % (i, row["committed_tok_s"]))
        row["censored"] = False
        streams_out.append(row)

    gates["headroom"] = headroom_ok
    gates["floor"] = floor_ok
    gates["history_declared"] = history_declared_ok
    gates["history_identities"] = identities_ok
    gates["prefill_evidence"] = prefill_evidence_ok
    gates["prefill_counts"] = prefill_consistent_ok and prefill_evidence_ok
    gates["primary_history"] = (not bool(declared.get("primary"))) or primary_history
    gates["evidence_complete"] = (evidence_complete and gates["required_fields"]
                                  and gates["single_domain"] and prefill_evidence_ok
                                  and stream_evidence_ok)

    restores = [e for e in events if e["kind"] == "restore"]
    failed = [e for e in restores if e.get("status") != "ok"]
    gates["restoration"] = not failed
    gates["cache_stream_binding"] = restore_binding_ok
    gates["prefill_division"] = prefill_division_ok
    gates["visible_answer"] = visible_ok
    gates["task_completion"] = completion_ok
    if failed:
        problems.append("restoration failed for %d stream(s); evidence preserved"
                        % len(failed))

    epochs = sorted({e["epoch"] for e in events
                     if e["kind"] in ("prefix_lookup", "restore")
                     and "epoch" in e})
    cache_keys = sorted({e["key"] for e in events
                         if e["kind"] in ("prefix_lookup", "restore")
                         and "key" in e})
    cache_identities_ok = declared_cache_ok and sorted(declared_cache_keys) == cache_keys
    if not cache_identities_ok:
        problems.append("arm must declare one unique cache key per stream matching its events")
    gates["cache_identities"] = cache_identities_ok
    gates["single_epoch"] = len(epochs) == 1 and epochs == [run["cache_epoch"]]
    if not gates["single_epoch"]:
        problems.append("arm cache epochs %s do not match the declared epoch %s"
                        % (epochs, run["cache_epoch"]))

    max_time = max((e["time_ns"] for e in events), default=0)
    min_time = min((e["time_ns"] for e in events), default=0)
    gates["within_declared_duration"] = max_time <= declared["duration_ns"]
    if not gates["within_declared_duration"]:
        problems.append("arm events reach %d ns, past its declared duration %d ns"
                        % (max_time, declared["duration_ns"]))

    if failed:
        status = "failed"
    elif not (gates["identity"] and gates["headroom"] and gates["token_accounting"]
              and gates["within_declared_duration"] and gates["single_epoch"]
              and gates["every_step_commits"] and gates["has_steps"]
              and gates["history_declared"] and gates["history_identities"]
              and gates["cache_identities"] and gates["primary_history"]
              and not restore_invalid and not prefill_division_invalid
              and not visible_invalid and not completion_invalid
              and (not gates["prefill_evidence"] or gates["prefill_counts"])):
        status = "invalid"
    elif not gates["evidence_complete"]:
        status = "incomplete"
    elif not gates["floor"]:
        status = "invalid"
    else:
        status = "ok"

    return {
        "arm": run["arm"],
        "slot": run["slot"],
        "tree_sha256": run["tree_sha256"],
        "expected_tree_sha256": expected_tree_sha,
        "status": status,
        "gates": gates,
        "problems": problems,
        "steps": len(step_ids),
        "total_commits": total_commits,
        "commits_per_step": commits_per_step,
        "total_step_time_ns": total_step_time,
        "streams": streams_out,
        "history_ids": history_ids,
        "seeds": seeds,
        "declared_history_tokens": list(declared_hist_tokens)
        if history_declared_ok else None,
        "declared_streams": n_streams,
        "prefill_counts": prefill_rows,
        "cache_keys": cache_keys,
        "cache_epoch": run["cache_epoch"],
        "declared_duration_ns": declared["duration_ns"],
        "min_event_ns": min_time,
        "max_event_ns": max_time,
        "primary_history": primary_history,
        "fixture": bool(declared.get("fixture")),
    }


# --------------------------------------------------------------------------
# comparison
# --------------------------------------------------------------------------

def _arm_upper_bound(profile):
    """Conservative upper bound of one fixture arm's declared duration in ns."""
    p = dict(fx.DEFAULT_PROFILE)
    p.update(profile or {})
    max_period = (p["base_period_ns"] * (10_000 + p["period_jitter_bp"])) // 10_000
    steps = p["steps"]
    if p.get("violation") == "stall":
        steps += 40 * 24
    bound = 3_000_000 + p["prefill_ns"] + 1_000 + steps * max_period + 1_000
    if p.get("violation") == "overrun":
        bound += 5_000_000_000
    return bound


def build_pair(manifest, rules, candidate_arm, pair, candidate_profile,
               interruption_ns, negative=False):
    orig = manifest["original"]
    cand_tree = orig["tree_sha256"] if negative else \
        manifest["arms"][candidate_arm]["candidate_tree_sha256"]
    base_profile = {}
    order = "AB" if pair % 2 == 0 else "BA"
    base_seed = fx.derive(RUN_SEED, "pair", pair, "original")
    cand_seed = fx.derive(RUN_SEED, "pair", pair, "candidate")

    base_run = fx.make_arm("original", orig["tree_sha256"], pair, "baseline",
                           pair * 2 + 1, base_seed, base_profile)
    foreign = {"history_ids": base_run["history_ids"], "seeds": base_run["seeds"],
               "cache_keys": base_run["cache_keys"]}
    cand_run = fx.make_arm(candidate_arm if not negative else "original", cand_tree,
                           pair, "candidate", pair * 2 + 2, cand_seed,
                           candidate_profile, foreign)

    if order == "AB":
        first, second = base_run, cand_run
    else:
        first, second = cand_run, base_run

    max_arm_ns = max(_arm_upper_bound({}), _arm_upper_bound(candidate_profile))
    layout_gap = interruption_ns if type(interruption_ns) is int and interruption_ns > 0 else 0
    offset = pair * (2 * max_arm_ns + 2 * layout_gap)
    placed = []
    for run in (first, second):
        for e in run["events"]:
            e["time_ns"] += offset
        run["declared"]["duration_ns"] += offset
        run["placed_offset_ns"] = offset
        placed.append(run)
        offset = run["declared"]["duration_ns"] + interruption_ns

    return {"pair": pair, "order": order, "base": base_run, "cand": cand_run,
            "first": first, "second": second, "interruption_ns": interruption_ns}


def pair_result(pair, order, base, cand, interruption_ns):
    """Pair-level gates and the c/(b*r) metric over two already analysed arms."""
    gates, pair_problems = {}, []
    expected_order = "AB" if pair % 2 == 0 else "BA"
    gates["order_schedule"] = order == expected_order
    if not gates["order_schedule"]:
        pair_problems.append("pair %d order %r does not match the frozen order schedule %r"
                             % (pair, order, expected_order))

    base_hids = list(base.get("history_ids", []))
    cand_hids = list(cand.get("history_ids", []))
    base_seeds = list(base.get("seeds", []))
    cand_seeds = list(cand.get("seeds", []))
    base_streams = base.get("declared_streams", len(base_hids))
    cand_streams = cand.get("declared_streams", len(cand_hids))
    gates["independent_histories"] = (
        base_streams == cand_streams
        and len(base_hids) == base_streams == len(set(base_hids))
        and len(cand_hids) == cand_streams == len(set(cand_hids))
        and len(base_seeds) == base_streams == len(set(base_seeds))
        and len(cand_seeds) == cand_streams == len(set(cand_seeds))
        and not (set(base_hids) & set(cand_hids))
        and not (set(base_seeds) & set(cand_seeds)))
    if not gates["independent_histories"]:
        pair_problems.append("arms share history ids or seeds, or history counts do not match streams")

    base_cache = list(base.get("cache_keys", []))
    cand_cache = list(cand.get("cache_keys", []))
    gates["cache_separation"] = (
        base_streams == cand_streams
        and len(base_cache) == base_streams and len(cand_cache) == cand_streams
        and not (set(base_cache) & set(cand_cache))
        and base.get("cache_epoch") != cand.get("cache_epoch"))
    if not gates["cache_separation"]:
        pair_problems.append("arms share cache keys or cache epoch")

    def history_signature(rows):
        if not isinstance(rows, list):
            return None
        out = []
        for r in rows:
            if not isinstance(r, dict):
                return None
            out.append((r.get("stream"), r.get("declared"), r.get("input_count"),
                        r.get("reused"), r.get("executed")))
        return out

    base_hist = base.get("declared_history_tokens")
    cand_hist = cand.get("declared_history_tokens")
    base_sig = history_signature(base.get("prefill_counts"))
    cand_sig = history_signature(cand.get("prefill_counts"))
    gates["history_counts"] = (
        base_streams == cand_streams
        and base_hist is not None and base_hist == cand_hist
        and base_sig is not None and base_sig == cand_sig)
    if not gates["history_counts"]:
        pair_problems.append("arms do not match on declared history or prefill input/reused/executed counts")

    a_lo, a_hi = base["min_event_ns"], base["max_event_ns"]
    b_lo, b_hi = cand["min_event_ns"], cand["max_event_ns"]
    if order == "AB":
        observed_gap = b_lo - a_hi
    elif order == "BA":
        observed_gap = a_lo - b_hi
    else:
        observed_gap = (b_lo - a_hi) if a_lo <= b_lo else (a_lo - b_hi)
    gates["no_overlap"] = order in ("AB", "BA") and observed_gap >= 0
    if not gates["no_overlap"]:
        pair_problems.append("observed arm event extents overlap or are out of order")
    gates["interruption"] = (type(interruption_ns) is int and interruption_ns > 0
                             and gates["no_overlap"]
                             and observed_gap >= interruption_ns)
    if not gates["interruption"]:
        pair_problems.append("observed gap %d ns is below the declared interruption %d ns"
                             % (observed_gap, interruption_ns))

    problems = list(base["problems"]) + list(cand["problems"]) + pair_problems

    base_ok = base["status"] == "ok"
    cand_ok = cand["status"] == "ok"
    if "failed" in (base["status"], cand["status"]) or \
            "invalid" in (base["status"], cand["status"]):
        ratio = log_ratio = None
        pair_status = "invalid"
    elif not (base_ok and cand_ok):
        ratio = log_ratio = None
        pair_status = "incomplete"
    elif not all(gates.values()):
        ratio = log_ratio = None
        pair_status = "invalid"
    else:
        b = base["commits_per_step"]
        c = cand["commits_per_step"]
        base_time = base["total_step_time_ns"]
        cand_time = cand["total_step_time_ns"]
        if not base_time or not cand_time or not b or not c:
            ratio = log_ratio = None
            pair_status = "invalid"
        else:
            r = cand_time / base_time
            ratio = c / (b * r)
            if not math.isfinite(ratio) or ratio <= 0:
                ratio = log_ratio = None
                pair_status = "invalid"
            else:
                log_ratio = math.log(ratio)
                pair_status = "ok"

    return {
        "pair": pair,
        "order": order,
        "status": pair_status,
        "b_commits_per_step": base["commits_per_step"],
        "c_commits_per_step": cand["commits_per_step"],
        "r_step_time_ratio": (cand["total_step_time_ns"] / base["total_step_time_ns"])
        if base["total_step_time_ns"] else None,
        "ratio": ratio,
        "log_ratio": log_ratio,
        "baseline": base,
        "candidate": cand,
        "gates": gates,
        "observed_interruption_ns": observed_gap,
        "problems": problems,
    }


def evaluate_pair(manifest, rules, candidate_arm, pair, candidate_profile,
                  interruption_ns, negative=False):
    built = build_pair(manifest, rules, candidate_arm, pair, candidate_profile,
                       interruption_ns, negative)
    base = analyse_arm(built["base"], manifest["original"]["tree_sha256"], rules)
    cand_tree = manifest["original"]["tree_sha256"] if negative else \
        manifest["arms"][candidate_arm]["candidate_tree_sha256"]
    cand = analyse_arm(built["cand"], cand_tree, rules)
    return pair_result(pair, built["order"], base, cand, interruption_ns)


def run_comparison(manifest, rules, candidate_arm, out_dir: Path, candidate_profile=None,
                   interruption_ns=DEFAULT_INTERRUPTION_NS, negative=False,
                   pairs=None, run_id="md1", noise_band=None, interrupt_after=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    journal = out_dir / "journal.jsonl"
    pairs = rules["plan"]["pairs"] if pairs is None else pairs

    closed, jproblems, _ = journal_state(journal)
    if not closed:
        return {"outcome": "void", "reason": "restart state is not strictly closed",
                "journal_problems": jproblems, "run_id": run_id}

    journal_append(journal, {"type": "run_open", "run_id": run_id,
                             "candidate": candidate_arm, "negative": negative})

    results = []
    epoch = 0
    for p in range(pairs):
        journal_append(journal, {"type": "lease_open", "epoch": epoch})
        res = evaluate_pair(manifest, rules, candidate_arm, p, candidate_profile,
                            interruption_ns, negative)
        journal_append(journal, {"type": "arm_open", "pair": p, "slot": "baseline",
                                 "arm": "original"})
        journal_append(journal, {"type": "arm_close", "pair": p, "slot": "baseline",
                                 "status": res["baseline"]["status"]})
        journal_append(journal, {"type": "interruption", "pair": p,
                                 "ns": interruption_ns})
        journal_append(journal, {"type": "arm_open", "pair": p, "slot": "candidate",
                                 "arm": candidate_arm})
        journal_append(journal, {"type": "arm_close", "pair": p, "slot": "candidate",
                                 "status": res["candidate"]["status"]})
        journal_append(journal, {"type": "lease_close", "epoch": epoch})
        epoch += 1
        results.append(res)
        if interrupt_after is not None and p == interrupt_after:
            journal_append(journal, {"type": "attempt_interrupted", "run_id": run_id,
                                     "pair": p, "reason": "fail-stop"})
            return {"run_id": run_id, "candidate_arm": candidate_arm,
                    "negative_control": negative, "outcome": "interrupted",
                    "reason": "attempt interrupted after pair %d; it can never be resumed" % p,
                    "pairs_completed": p + 1,
                    "manifest_self_sha256": manifest["self_sha256"],
                    "decision_rules_sha256": manifest["decision_rules"]["sha256"],
                    "claims": {"hardware_speed": None, "primary": False,
                               "evidence_level": "L2",
                               "reason": "fixture-only controller; no checkpoint, target or "
                                         "per-token tape exists"}}

    orders = [r["order"] for r in results]
    balance = {"AB": orders.count("AB"), "BA": orders.count("BA")}
    th = rules["thresholds"]
    balance_ok = balance == rules["plan"]["required_order_balance"]

    inter_pair_problems = []
    prev_hi = None
    for idx, res in enumerate(results):
        lo = min(res["baseline"]["min_event_ns"], res["candidate"]["min_event_ns"])
        hi = max(res["baseline"]["max_event_ns"], res["candidate"]["max_event_ns"])
        if prev_hi is not None:
            gap = lo - prev_hi
            if not (type(interruption_ns) is int and interruption_ns > 0
                    and gap >= interruption_ns):
                inter_pair_problems.append(
                    "pairs %d and %d are separated by %d ns, below the declared interruption %d ns"
                    % (idx - 1, idx, gap, interruption_ns))
        prev_hi = hi

    usable = [r for r in results if r["status"] == "ok"]
    incomplete = [r for r in results if r["status"] == "incomplete"]
    invalid = [r for r in results if r["status"] == "invalid"]
    logs = [r["log_ratio"] for r in usable if r["log_ratio"] is not None]
    own_band = max((abs(x) for x in logs), default=None)
    if noise_band is None:
        noise_band = own_band
    threshold = None
    if noise_band is not None:
        threshold = max(th["min_effect_log_ratio"], noise_band)
    up = sum(1 for x in logs if x > threshold) if threshold is not None else 0
    down = sum(1 for x in logs if x < -threshold) if threshold is not None else 0

    direction = None
    if not balance_ok:
        outcome, reason = "void", "pair order balance does not match the frozen plan"
    elif inter_pair_problems:
        outcome, reason = "inconclusive", inter_pair_problems[0]
    elif len(incomplete) > th["max_incomplete_pairs"]:
        outcome = "inconclusive"
        reason = "%d incomplete pairs exceed the frozen limit" % len(incomplete)
    elif len(invalid) > th["max_incomplete_pairs"]:
        outcome = "inconclusive"
        reason = "%d invalid pairs exceed the frozen limit" % len(invalid)
    elif len(usable) < th["required_agreement_of"]:
        outcome = "inconclusive"
        reason = ("only %d of %d pairs are usable; %d incomplete, %d invalid"
                  % (len(usable), th["required_agreement_of"], len(incomplete), len(invalid)))
    elif noise_band is not None and noise_band > th["max_noise_log_ratio"]:
        outcome, reason = "void", "measured noise exceeds the frozen noise ceiling"
    elif up >= th["required_agreement_pairs"]:
        outcome, reason, direction = "change", "agreement above threshold", "improvement"
    elif down >= th["required_agreement_pairs"]:
        outcome, reason, direction = "change", "agreement below threshold", "regression"
    else:
        outcome, reason, direction = "no_change", "no agreement above threshold", None

    journal_append(journal, {"type": "run_close", "run_id": run_id, "outcome": outcome})

    cand_tree = manifest["original"]["tree_sha256"] if negative else \
        manifest["arms"][candidate_arm]["candidate_tree_sha256"]

    decision = {
        "run_id": run_id,
        "candidate_arm": candidate_arm,
        "negative_control": negative,
        "manifest_self_sha256": manifest["self_sha256"],
        "decision_rules_sha256": manifest["decision_rules"]["sha256"],
        "plan": {"pairs": pairs, "interruption_ns": interruption_ns,
                 "order_balance": balance},
        "arm_identity": {
            "original_tree_sha256": manifest["original"]["tree_sha256"],
            "candidate_tree_sha256": cand_tree,
            "candidate_role": ("negative_control" if negative
                               else manifest["arms"][candidate_arm]["role"]),
            "packet_used_unchanged": True,
        },
        "outcome": outcome,
        "reason": reason,
        "direction": direction if outcome == "change" else None,
        "noise_band_log_ratio": noise_band,
        "own_band_log_ratio": own_band,
        "threshold_log_ratio": threshold,
        "pairs_up": up,
        "pairs_down": down,
        "usable_pairs": len(usable),
        "incomplete_pairs": len(incomplete),
        "invalid_pairs": len(invalid),
        "pairs": results,
        "claims": {
            "hardware_speed": None,
            "primary": False,
            "evidence_level": "L2",
            "reason": "fixture-only controller; no checkpoint, target or per-token tape exists",
        },
        "unresolved": manifest.get("unresolved", []),
    }
    (out_dir / "decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return decision


def run_full(manifest, rules, candidate_arm, out_dir: Path, candidate_profile=None,
             interruption_ns=DEFAULT_INTERRUPTION_NS, pairs=None, run_id="md1",
             interrupt_after=None):
    """Negative control first, then the candidate comparison against its noise band."""
    out_dir.mkdir(parents=True, exist_ok=True)
    neg = run_comparison(manifest, rules, candidate_arm, out_dir / "negative", None,
                         interruption_ns, negative=True, pairs=pairs,
                         run_id=run_id + "-negative", interrupt_after=interrupt_after)
    if neg.get("outcome") == "interrupted":
        # An interrupted attempt yields no decision at all: no file, no pair results.
        return {"run_id": run_id, "candidate_arm": candidate_arm, "outcome": "interrupted",
                "reason": "negative control was interrupted; the attempt cannot be resumed",
                "pairs_completed": neg.get("pairs_completed"),
                "manifest_self_sha256": manifest["self_sha256"],
                "decision_rules_sha256": manifest["decision_rules"]["sha256"],
                "claims": {"hardware_speed": None, "primary": False, "evidence_level": "L2",
                           "reason": "fixture-only controller; no checkpoint, target or "
                                     "per-token tape exists"}}
    if neg.get("outcome") != "no_change":
        summary = {
            "run_id": run_id,
            "candidate_arm": candidate_arm,
            "outcome": "void",
            "reason": "negative control did not report no change",
            "negative_control_result": {k: neg.get(k) for k in
                                        ("outcome", "reason", "noise_band_log_ratio",
                                         "usable_pairs", "invalid_pairs",
                                         "incomplete_pairs", "journal_problems")},
            "manifest_self_sha256": manifest["self_sha256"],
            "decision_rules_sha256": manifest["decision_rules"]["sha256"],
            "claims": {"hardware_speed": None, "primary": False, "evidence_level": "L2",
                       "reason": "fixture-only controller; no checkpoint, target or "
                                 "per-token tape exists"},
            "unresolved": manifest.get("unresolved", []),
        }
        (out_dir / "decision.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return summary

    dec = run_comparison(manifest, rules, candidate_arm, out_dir / "candidate",
                         candidate_profile, interruption_ns, negative=False, pairs=pairs,
                         run_id=run_id, noise_band=neg["noise_band_log_ratio"],
                         interrupt_after=interrupt_after)
    if dec.get("outcome") == "interrupted":
        return dec
    if "pairs" not in dec:
        (out_dir / "decision.json").write_text(
            json.dumps(dec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return dec
    dec["negative_control_result"] = {
        "outcome": neg["outcome"],
        "noise_band_log_ratio": neg["noise_band_log_ratio"],
        "usable_pairs": neg["usable_pairs"],
        "invalid_pairs": neg["invalid_pairs"],
        "incomplete_pairs": neg["incomplete_pairs"],
    }
    (out_dir / "decision.json").write_text(
        json.dumps(dec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dec

def main(argv=None):
    ap = argparse.ArgumentParser(description="md1 local fixture-only comparison controller")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="y12", choices=("y12", "c13"))
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--profile", default="{}",
                    help="JSON fixture profile overrides for the candidate arm")
    ap.add_argument("--interruption-ns", type=int, default=DEFAULT_INTERRUPTION_NS)
    ap.add_argument("--run-id", default="md1")
    args = ap.parse_args(argv)

    manifest, rules, problems = load_and_verify(Path(args.manifest), Path(args.rules))
    problems += audit_source([Path(__file__), Path(fx.__file__)])
    if problems:
        for p in problems:
            print("REFUSED: " + p, file=sys.stderr)
        return 2

    out = Path(args.out)
    if args.negative:
        decision = run_comparison(manifest, rules, args.arm, out, None,
                                  args.interruption_ns, negative=True,
                                  run_id=args.run_id)
    else:
        decision = run_full(manifest, rules, args.arm, out, json.loads(args.profile),
                            args.interruption_ns, run_id=args.run_id)
    print("outcome: %s (%s)" % (decision.get("outcome"), decision.get("reason")))
    print("usable pairs: %s, noise band: %s, threshold: %s"
          % (decision.get("usable_pairs"), decision.get("noise_band_log_ratio"),
             decision.get("threshold_log_ratio")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())