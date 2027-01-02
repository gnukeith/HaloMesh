#!/usr/bin/env python3
"""D238 stream-validation negatives through the pinned md1/md4 scorers.

Usage:
  python3 -B test_d238.py <root_md1> [--out results.json]

Builds bounded synthetic warm/cold pairs whose fields follow the frozen event
schema and runs them through the actual copied `md1_controller.analyse_arm`,
`md1_controller.pair_result` and `md4_gate` scoring helpers. No pinned input is
edited; no hardware, service, network, model or real workload is used.
"""
from __future__ import annotations

import json
import math
import resource
import sys
import time
from pathlib import Path

if len(sys.argv) < 2:
    raise SystemExit("usage: test_d238.py <root_md1> [--out results.json]")
ROOT = Path(sys.argv[1]).resolve()
OUT = None
if "--out" in sys.argv:
    OUT = Path(sys.argv[sys.argv.index("--out") + 1]).resolve()

SRC = ROOT / "src"
VENDOR = ROOT.parent / "vendor"
MANIFEST_PATH = ROOT / "manifest" / "comparison_manifest.json"
RULES_PATH = ROOT / "manifest" / "decision_rules.json"
sys.path.insert(0, str(SRC))
import md1_controller as mc  # noqa: E402
import md4_gate as G  # noqa: E402
import md1_fixture as fx  # noqa: E402

BASE_P = 250_000_000
CAND_P = 230_000_000
GAP = 2_000_000_000
STREAMS = 2
STEPS = 50
COMMITS = 12
HISTORY = 4096
RESERVE = 16_384
SPEC = 256
EXPECTED_RATIO = 25.0 / 23.0
EXPECTED_LOG = math.log(EXPECTED_RATIO)


def need(cond, msg):
    if not cond:
        raise AssertionError(msg)


def sha256_file(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_run(arm_name, tree_sha256, pair, slot, epoch, label, period_ns,
             hit=True, restore_present=None, visible=True, history=HISTORY):
    """Independent bounded synthetic run; mirrors the frozen event contract."""
    need(period_ns % 100 == 0, "period must be a multiple of 100 ns")
    u = period_ns // 100
    history_ids = ["hist-%s-%d-%d" % (label, pair, i) for i in range(STREAMS)]
    seeds = [fx.derive(label, pair, i, "seed") for i in range(STREAMS)]
    cache_keys = ["pfx-%s-%d-%d" % (label, pair, i) for i in range(STREAMS)]
    events = []
    first_engine = 12 * u
    arm_end = first_engine + STEPS * 100 * u
    if restore_present is None:
        restore_present = bool(hit)

    def emit(kind, t, stream=None, step=None, **extra):
        ev = {
            "arm": arm_name,
            "repeat": pair,
            "slot": slot,
            "request": None if stream is None else "req-%d-%d" % (pair, stream),
            "stream": stream,
            "step": step,
            "engine_slot": stream,
            "rank": 0,
            "domain": "arm",
            "time_ns": int(t),
            "kind": kind,
        }
        ev.update(extra)
        events.append(ev)

    for i in range(STREAMS):
        emit("arrival", 0, i)
        emit("queue", 1 * u, i)
        emit("prefix_lookup", 2 * u, i, key=cache_keys[i], hit=bool(hit), epoch=epoch)
        if restore_present:
            emit("restore", 3 * u, i, key=cache_keys[i], status="ok", epoch=epoch)
        reused = history if hit else 0
        executed = history - reused
        emit("prefill_begin", 4 * u, i, input_count=history)
        emit("prefill_end", 10 * u, i, input_count=history,
             reused=reused, executed=executed)
        emit("first_engine_token", 12 * u, i)

    for s in range(STEPS):
        for i in range(STREAMS):
            st = first_engine + s * 100 * u
            accepted = COMMITS - 1
            emit("proposal_offer", st, i, s, offered=COMMITS)
            emit("realized_draft", st + 10 * u, i, s, realized=COMMITS)
            emit("verification", st + 25 * u, i, s,
                 eligible=COMMITS, executed=COMMITS, rejected=1,
                 discarded=0, unused=0, replay=0)
            emit("accepted_prefix", st + 50 * u, i, s, accepted=accepted)
            emit("bonus" if accepted == COMMITS else "correction",
                 st + 52 * u, i, s, tokens=1)
            for j in range(COMMITS):
                emit("target_commit", st + 60 * u + j, i, s,
                     tokens=1, token="tok-%s-%d-%d-%d-%d" % (label, pair, i, s, j))
            emit("callback", st + 80 * u, i, s)
            emit("client_receipt", st + 90 * u, i, s, tokens=COMMITS)
            if visible and s == 2:
                emit("reasoning_event", st + 95 * u, i)
                emit("first_visible_answer", st + 95 * u, i)

    for i in range(STREAMS):
        emit("completion", arm_end, i, status="ok")

    run = {
        "arm": arm_name,
        "tree_sha256": tree_sha256,
        "pair": pair,
        "slot": slot,
        "cache_epoch": epoch,
        "declared": {
            "streams": STREAMS,
            "steps": STEPS,
            "history_tokens": [history] * STREAMS,
            "reserve_tokens": RESERVE,
            "speculative_tokens": SPEC,
            "duration_ns": arm_end,
            "primary": False,
            "fixture": True,
        },
        "history_ids": history_ids,
        "seeds": seeds,
        "cache_keys": cache_keys,
        "events": events,
    }
    normalize(run)
    return run


def normalize(run):
    """Canonical order plus contiguous per-stream ordinals (mutations keep them)."""
    run["events"].sort(key=lambda e: (e["time_ns"],
                                      -1 if e["stream"] is None else e["stream"],
                                      e["kind"]))
    ords = {}
    for ev in run["events"]:
        if ev["stream"] is None:
            ev["ordinal"] = None
            ev["count"] = None
        else:
            n = ords.get(ev["stream"], 0)
            ev["ordinal"] = n
            ev["count"] = n + 1
            ords[ev["stream"]] = n + 1


def build_pair(manifest, warm=True):
    orig = manifest["original"]["tree_sha256"]
    cand_tree = manifest["arms"]["y12"]["candidate_tree_sha256"]
    base = make_run("original", orig, 0, "baseline", 1, "base", BASE_P,
                    hit=warm)
    cand = make_run("y12", cand_tree, 0, "candidate", 2, "cand", CAND_P,
                    hit=warm)
    base_end = max(e["time_ns"] for e in base["events"])
    for ev in cand["events"]:
        ev["time_ns"] += base_end + GAP
    cand["declared"]["duration_ns"] += base_end + GAP
    return base, cand


def score(manifest, rules, base, cand):
    orig = manifest["original"]["tree_sha256"]
    cand_tree = manifest["arms"]["y12"]["candidate_tree_sha256"]
    b = mc.analyse_arm(base, orig, rules)
    c = mc.analyse_arm(cand, cand_tree, rules)
    p = mc.pair_result(0, "AB", b, c, GAP)
    return b, c, p


def mutations_for(name):
    """Mutators applied to candidate (and sometimes both) arms."""

    def find(run, stream, kind):
        return next(e for e in run["events"]
                    if e["stream"] == stream and e["kind"] == kind)

    if name == "restore_key_substitution":
        def mut(base, cand):
            r = find(cand, 1, "restore")
            r["key"] = cand["cache_keys"][0]
        return mut, "reject", "cache_stream_binding", "invalid"

    if name == "missing_restore":
        def mut(base, cand):
            cand["events"] = [e for e in cand["events"]
                              if not (e["stream"] == 0 and e["kind"] == "restore")]
            normalize(cand)
        return mut, "reject", "cache_stream_binding", "incomplete"

    if name == "duplicated_restore":
        def mut(base, cand):
            r = find(cand, 1, "restore")
            cand["events"].append(dict(r, time_ns=r["time_ns"] + 1))
            normalize(cand)
        return mut, "reject", "cache_stream_binding", "invalid"

    if name == "warm_labeled_cold_both_arms":
        def mut(base, cand):
            for run in (base, cand):
                for ev in run["events"]:
                    if ev["stream"] == 0 and ev["kind"] == "prefix_lookup":
                        ev["hit"] = False
                        break
        return mut, "reject", "prefill_division", "invalid"

    if name == "warm_labeled_cold_one_arm":
        def mut(base, cand):
            for ev in cand["events"]:
                if ev["stream"] == 0 and ev["kind"] == "prefix_lookup":
                    ev["hit"] = False
                    break
        return mut, "reject", "prefill_division", "invalid"

    if name == "wrong_prefill_division_both_arms":
        def mut(base, cand):
            for run in (base, cand):
                for ev in run["events"]:
                    if ev["stream"] == 0 and ev["kind"] == "prefill_end":
                        ev["reused"] = HISTORY // 2
                        ev["executed"] = HISTORY // 2
                        break
        return mut, "reject", "prefill_division", "invalid"

    if name == "missing_first_visible":
        def mut(base, cand):
            for run in (base, cand):
                run["events"] = [e for e in run["events"]
                                 if not (e["stream"] == 0
                                         and e["kind"] in ("first_visible_answer",
                                                           "reasoning_event"))]
                normalize(run)
        return mut, "reject", "visible_answer", "incomplete"

    if name == "invalid_first_visible_before_token":
        def mut(base, cand):
            token = find(cand, 0, "first_engine_token")
            vis = find(cand, 0, "first_visible_answer")
            vis["time_ns"] = token["time_ns"] - 1
            normalize(cand)
        return mut, "reject", "visible_answer", "invalid"

    if name == "invalid_first_visible_at_completion":
        def mut(base, cand):
            comp = find(cand, 0, "completion")
            vis = find(cand, 0, "first_visible_answer")
            vis["time_ns"] = comp["time_ns"]
            normalize(cand)
        return mut, "reject", "visible_answer", "invalid"

    if name == "reasoning_only":
        def mut(base, cand):
            cand["events"] = [e for e in cand["events"]
                              if not (e["stream"] == 0 and e["kind"] == "first_visible_answer")]
            normalize(cand)
            need(any(e["stream"] == 0 and e["kind"] == "reasoning_event"
                     for e in cand["events"]), "reasoning-only witness lost reasoning event")
        return mut, "reject", "visible_answer", "incomplete"

    if name == "wrong_task_completion_status":
        def mut(base, cand):
            find(cand, 0, "completion")["status"] = "failed"
        return mut, "reject", "task_completion", "invalid"

    if name == "missing_completion":
        def mut(base, cand):
            cand["events"] = [e for e in cand["events"]
                              if not (e["stream"] == 0 and e["kind"] == "completion")]
            normalize(cand)
        return mut, "reject", "task_completion", "incomplete"

    if name == "completion_before_visible":
        def mut(base, cand):
            vis = find(cand, 0, "first_visible_answer")
            comp = find(cand, 0, "completion")
            comp["time_ns"] = vis["time_ns"] - 1
            normalize(cand)
        return mut, "reject", "task_completion", "invalid"

    if name == "task_failure_event":
        def mut(base, cand):
            comp = find(cand, 0, "completion")
            cand["events"].append(dict(comp, kind="failure", status="failed",
                                       time_ns=comp["time_ns"] - 1))
            normalize(cand)
        return mut, "reject", "task_completion", "invalid"

    raise KeyError(name)


def md4_contract(run, label):
    failures = []
    G.arm_contract(run, label, 0, failures)
    order, ordinal = G.event_contract(run)
    return {
        "contract_failures": [list(x) for x in failures],
        "order": order,
        "ordinal": ordinal,
        "paths": [G.stream_path(run, i) for i in range(run["declared"]["streams"])],
    }


def main():
    start = time.monotonic()
    manifest, rules, problems = mc.load_and_verify(MANIFEST_PATH, RULES_PATH)
    need(not problems, "manifest/rules problems: %r" % (problems,))
    controller_sha = sha256_file(SRC / "md1_controller.py")
    gate_sha = sha256_file(SRC / "md4_gate.py")
    cases = []

    print("SETUP root=%s controller_sha=%s gate_sha=%s"
          % (ROOT, controller_sha[:12], gate_sha[:12]))

    # Legitimate synthetic warm and cold workflows must remain accepted.
    for label, warm in (("valid_warm_pair", True), ("valid_cold_pair", False)):
        base, cand = build_pair(manifest, warm=warm)
        b, c, p = score(manifest, rules, base, cand)
        md4 = {"base": md4_contract(base, "base"), "candidate": md4_contract(cand, "candidate")}
        ok = (
            b["status"] == "ok" and c["status"] == "ok"
            and p["status"] == "ok"
            and all(p["gates"].values())
            and math.isclose(p["ratio"], EXPECTED_RATIO, rel_tol=0.0, abs_tol=1e-12)
            and math.isclose(p["log_ratio"], EXPECTED_LOG, rel_tol=0.0, abs_tol=1e-12)
            and all(not x["contract_failures"] and not x["order"] and not x["ordinal"]
                    for x in md4.values())
            and md4["base"]["paths"] == (["warm", "warm"] if warm else ["cold", "cold"])
            and md4["candidate"]["paths"] == (["warm", "warm"] if warm else ["cold", "cold"])
        )
        cases.append({
            "name": label, "expect": "accept", "passed": bool(ok),
            "observed": {"base_status": b["status"], "cand_status": c["status"],
                         "pair_status": p["status"], "ratio": p["ratio"],
                         "base_gates": b["gates"], "cand_gates": c["gates"],
                         "pair_gates": p["gates"], "md4": md4},
        })
        print("CASE %-36s expect=accept passed=%s pair=%s ratio=%r"
              % (label, ok, p["status"], p["ratio"]))

    # Actual md4_gate derive path on the pinned fixture must still pass.
    ctx = G.load_frozen(MANIFEST_PATH, RULES_PATH, VENDOR, sources=(G.__file__,))
    recipe = G.canonical_plan(10, {"base_period_ns": 18_000_000},
                              mc.DEFAULT_INTERRUPTION_NS)
    der = G.derive(ctx, "y12", recipe, G.matched_work())
    der_failures = [list(x) for x in der["failures"]]
    der_ok = (
        not der_failures
        and all(r["status"] == "ok" and all(r["gates"].values())
                for r in der["results"])
    )
    cases.append({
        "name": "valid_md4_derive_fixture", "expect": "accept",
        "passed": bool(der_ok),
        "observed": {"failures": der_failures, "n_records": der["n_records"],
                     "n_results": len(der["results"])},
    })
    print("CASE %-36s expect=accept passed=%s failures=%s results=%d"
          % ("valid_md4_derive_fixture", der_ok, der_failures, len(der["results"])))

    # Named D224/D238 stream-validation defects.
    defect_names = [
        "restore_key_substitution",
        "missing_restore",
        "duplicated_restore",
        "warm_labeled_cold_both_arms",
        "warm_labeled_cold_one_arm",
        "wrong_prefill_division_both_arms",
        "missing_first_visible",
        "invalid_first_visible_before_token",
        "invalid_first_visible_at_completion",
        "reasoning_only",
        "wrong_task_completion_status",
        "missing_completion",
        "completion_before_visible",
        "task_failure_event",
    ]
    for name in defect_names:
        mut, expect, gate, expected_status = mutations_for(name)
        base, cand = build_pair(manifest, warm=True)
        mut(base, cand)
        normalize(base)
        normalize(cand)
        b, c, p = score(manifest, rules, base, cand)
        md4 = {"base": md4_contract(base, "base"), "candidate": md4_contract(cand, "candidate")}
        bad_gates = {
            "base": sorted(k for k, v in b["gates"].items() if not v),
            "candidate": sorted(k for k, v in c["gates"].items() if not v),
            "pair": sorted(k for k, v in p["gates"].items() if not v),
        }
        gate_seen = (b["gates"].get(gate) is False or c["gates"].get(gate) is False)
        scored = (p["ratio"] is not None or p["log_ratio"] is not None)
        eligible = (
            p["status"] == "ok"
            and scored
            and G.combine("change", "improvement",
                          "faster" if p["ratio"] and p["ratio"] > 1 else "slower")[0]
            == "improvement"
        )
        status_ok = (
            b["status"] != "ok" or c["status"] != "ok"
        ) and p["status"] == expected_status and not scored
        ok = gate_seen and not eligible and status_ok
        cases.append({
            "name": name, "expect": "reject", "expected_gate": gate,
            "expected_status": expected_status, "passed": bool(ok),
            "observed": {
                "base_status": b["status"], "cand_status": c["status"],
                "pair_status": p["status"], "ratio": p["ratio"],
                "log_ratio": p["log_ratio"],
                "bad_gates": bad_gates,
                "expected_gate_false": gate_seen,
                "scored": scored, "eligible": eligible,
                "problems": p["problems"][:8],
                "md4": md4,
            },
        })
        print("CASE %-36s expect=reject passed=%s status=%s/%s pair=%s ratio=%r gate=%s"
              % (name, ok, b["status"], c["status"], p["status"], p["ratio"],
                 gate_seen))

    elapsed = round(time.monotonic() - start, 3)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    payload = {
        "root": str(ROOT),
        "controller_sha256": controller_sha,
        "gate_sha256": gate_sha,
        "elapsed_s": elapsed,
        "peak_rss_kib": rss,
        "cases": cases,
        "total": len(cases),
        "passed": sum(1 for c in cases if c["passed"]),
        "failed": sum(1 for c in cases if not c["passed"]),
    }
    if OUT:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")
    print("SUMMARY total=%d passed=%d failed=%d elapsed_s=%s peak_rss_kib=%s"
          % (payload["total"], payload["passed"], payload["failed"], elapsed, rss))
    return 0 if payload["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
