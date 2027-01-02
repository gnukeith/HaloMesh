#!/usr/bin/env python3
"""D224 independent vectors for valid and injected pairs through both scoring entries.

Only reads the private copy under work/d224/private/scratch (pinned md4 candidate
plus Q/d188 md1_controller delta). Does not edit any scorer, pinned input or tracked
file. Writes bounded synthetic artifacts under work/d224/artifacts only.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import resource
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIV = HERE / "private" / "scratch"
SRC = PRIV / "md1" / "src"
VENDOR = PRIV / "vendor"
MANIFEST_PATH = PRIV / "md1" / "manifest" / "comparison_manifest.json"
RULES_PATH = PRIV / "md1" / "manifest" / "decision_rules.json"
ART = HERE / "artifacts"

sys.path.insert(0, str(SRC))
import md1_controller as mc  # noqa: E402
import md1_fixture as fx  # noqa: E402
import md4_gate as G  # noqa: E402

CONTROLLER_SHA = "7ad555b4a3f446e7ce8e9ee5812db0c888422f343f54621a018f149f10940e7d"
GATE_SHA = "2f2fcd2b630ead2d39ccc00a4cd6771975bbc2c99ebf4b86824e7195fb23e6a3"
BASE_P = 250_000_000
CAND_P = 230_000_000
GAP = 2_000_000_000
STREAMS = 2
STEPS = 50
COMMITS = 12
WORK = STEPS * COMMITS
HISTORY = 4096
RESERVE = 16_384
SPEC = 256
EXPECTED_RATIO = 25.0 / 23.0
EXPECTED_LOG = math.log(EXPECTED_RATIO)
NOISE_ASSUMED = 1e-4


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(cond, msg):
    if not cond:
        raise AssertionError(msg)


def make_custom_run(arm_name, tree_sha256, pair, slot, epoch, label, period_ns,
                    steps=STEPS, commits=COMMITS, history=HISTORY,
                    visible=True, hit=True, restore_present=True,
                    reused_override=None):
    need(period_ns % 100 == 0, "period must be a multiple of 100 ns")
    u = period_ns // 100
    history_ids = ["hist-%s-%d-%d" % (label, pair, i) for i in range(STREAMS)]
    seeds = [fx.derive(label, pair, i, "seed") for i in range(STREAMS)]
    cache_keys = ["pfx-%s-%d-%d" % (label, pair, i) for i in range(STREAMS)]
    events = []
    first_engine = 12 * u
    arm_end = first_engine + steps * 100 * u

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
        reused = history if (hit and restore_present) else 0
        if reused_override is not None:
            reused = reused_override
        executed = history - reused
        emit("prefill_begin", 4 * u, i, input_count=history)
        emit("prefill_end", 10 * u, i, input_count=history,
             reused=reused, executed=executed)
        emit("first_engine_token", 12 * u, i)

    for s in range(steps):
        for i in range(STREAMS):
            st = first_engine + s * 100 * u
            accepted = commits - 1
            emit("proposal_offer", st, i, s, offered=commits)
            emit("realized_draft", st + 10 * u, i, s, realized=commits)
            emit("verification", st + 25 * u, i, s,
                 eligible=commits, executed=commits, rejected=1,
                 discarded=0, unused=0, replay=0)
            emit("accepted_prefix", st + 50 * u, i, s, accepted=accepted)
            emit("bonus" if accepted == commits else "correction",
                 st + 52 * u, i, s, tokens=1)
            for j in range(commits):
                emit("target_commit", st + 60 * u + j, i, s,
                     tokens=1, token="tok-%s-%d-%d-%d-%d" % (label, pair, i, s, j))
            emit("callback", st + 80 * u, i, s)
            emit("client_receipt", st + 90 * u, i, s, tokens=commits)
            if visible and s == 2:
                emit("reasoning_event", st + 95 * u, i)
                emit("first_visible_answer", st + 95 * u, i)

    for i in range(STREAMS):
        emit("completion", arm_end, i, status="ok")

    # Chronological file order, then per-stream ordinal/count in that order.
    events.sort(key=lambda e: (e["time_ns"], -1 if e["stream"] is None else e["stream"],
                               e["kind"]))
    ords = {}
    for ev in events:
        if ev["stream"] is None:
            ev["ordinal"] = None
            ev["count"] = None
        else:
            n = ords.get(ev["stream"], 0)
            ev["ordinal"] = n
            ev["count"] = n + 1
            ords[ev["stream"]] = n + 1

    return {
        "arm": arm_name,
        "tree_sha256": tree_sha256,
        "pair": pair,
        "slot": slot,
        "cache_epoch": epoch,
        "declared": {
            "streams": STREAMS,
            "steps": steps,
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


def shift_run(run, offset):
    if offset == 0:
        return
    for ev in run["events"]:
        ev["time_ns"] += offset
    run["declared"]["duration_ns"] += offset


def build_custom_pair(ctx, pair, base_period=BASE_P, cand_period=CAND_P,
                      gap=GAP, start_offset=0, steps=STEPS, commits=COMMITS,
                      base_kwargs=None, cand_kwargs=None, candidate_arm="y12"):
    orig = ctx.manifest["original"]["tree_sha256"]
    cand_tree = ctx.manifest["arms"][candidate_arm]["candidate_tree_sha256"]
    order = "AB" if pair % 2 == 0 else "BA"
    base = make_custom_run("original", orig, pair, "baseline", pair * 2 + 1,
                           "base", base_period, steps=steps, commits=commits,
                           **(base_kwargs or {}))
    cand = make_custom_run(candidate_arm, cand_tree, pair, "candidate", pair * 2 + 2,
                           "cand", cand_period, steps=steps, commits=commits,
                           **(cand_kwargs or {}))
    first, second = (base, cand) if order == "AB" else (cand, base)
    first_end = max(e["time_ns"] for e in first["events"])
    shift_run(first, start_offset)
    second_offset = start_offset + first_end + gap
    shift_run(second, second_offset)
    return {
        "pair": pair, "order": order, "base": base, "cand": cand,
        "first": first, "second": second, "interruption_ns": gap,
    }


def build_custom_dataset(ctx, gap_fn=None, steps=STEPS, commits=COMMITS):
    gap_fn = gap_fn or (lambda p: GAP)
    max_u = max(BASE_P, CAND_P) // 100
    max_duration = (12 + steps * 100) * max_u
    max_gap = max(gap_fn(p) for p in range(10))
    stride = 2 * max_duration + 2 * max_gap
    return [build_custom_pair(ctx, p, gap=gap_fn(p), start_offset=p * stride,
                              steps=steps, commits=commits) for p in range(10)]


def normalize_ordinals(run):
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


def resort_run(run):
    run["events"].sort(key=lambda e: (e["time_ns"],
                                      -1 if e["stream"] is None else e["stream"],
                                      e["kind"]))
    normalize_ordinals(run)


def analyse_pair(ctx, pair):
    orig = ctx.manifest["original"]["tree_sha256"]
    cand_tree = ctx.manifest["arms"]["y12"]["candidate_tree_sha256"]
    base = mc.analyse_arm(pair["base"], orig, ctx.rules)
    cand = mc.analyse_arm(pair["cand"], cand_tree, ctx.rules)
    pres = mc.pair_result(pair["pair"], pair["order"], base, cand, pair["interruption_ns"])
    return base, cand, pres


def md4_derive_precheck(ctx, pairs, work_target):
    """Same gate sequence as md4_gate.derive, over independently built pairs."""
    failures = []
    rows = []
    for pair in pairs:
        b, c, pres = analyse_pair(ctx, pair)
        bd = G.arm_domain(pair["base"])
        cd = G.arm_domain(pair["cand"])
        if not (bd == cd and len(bd) == 1):
            failures.append(("cross_arm_domain", "pair %d arms observed on %s and %s"
                             % (pair["pair"], sorted(bd), sorted(cd))))
        for side, run in (("base", pair["base"]), ("candidate", pair["cand"])):
            order, ordinal = G.event_contract(run)
            if order:
                failures.append(("event_order", "pair %d %s: %s"
                                 % (pair["pair"], side, "; ".join(order))))
            if ordinal:
                failures.append(("event_ordinals", "pair %d %s: %s"
                                 % (pair["pair"], side, "; ".join(ordinal))))
        if b["status"] != "ok" or c["status"] != "ok":
            failures.append(("matched_work", "pair %d arm status base=%s candidate=%s"
                             % (pair["pair"], b["status"], c["status"])))
            continue
        for i in range(pair["base"]["declared"]["streams"]):
            bp = G.stream_path(pair["base"], i)
            cp = G.stream_path(pair["cand"], i)
            if bp != cp or bp not in ("warm", "cold"):
                failures.append(("cross_arm_path", "pair %d stream %d path base=%s candidate=%s"
                                 % (pair["pair"], i, bp, cp)))
        for side, run, an, lab in (("base", pair["base"], b, "base"),
                                   ("candidate", pair["cand"], c, "candidate")):
            try:
                side_rows = G.arm_rows(run, an, lab, work_target)
            except G.Invalid as exc:
                failures.extend(exc.failures)
                continue
            for r in side_rows:
                if len(r["client_ticks"]) != work_target:
                    failures.append(("matched_work",
                                     "pair %d %s stream %d delivered %d, matched target %d"
                                     % (pair["pair"], lab, r["stream"],
                                        len(r["client_ticks"]), work_target)))
            rows.extend(side_rows)
    return failures, rows


def evaluate_custom(ctx, pairs, work_target, forced_rows=None):
    analyses = []
    pair_statuses = []
    ratios = []
    gates_failed = []
    for pair in pairs:
        b, c, pres = analyse_pair(ctx, pair)
        analyses.append((pair, b, c, pres))
        pair_statuses.append(pres["status"])
        if pres["ratio"] is not None:
            ratios.append(pres["ratio"])
        bad = [k for k, v in pres["gates"].items() if not v]
        if bad or pres["status"] != "ok":
            gates_failed.append({"pair": pair["pair"], "status": pres["status"],
                                 "bad_pair_gates": bad,
                                 "base_status": b["status"], "cand_status": c["status"],
                                 "base_bad": [k for k, v in b["gates"].items() if not v],
                                 "cand_bad": [k for k, v in c["gates"].items() if not v],
                                 "problems": pres["problems"][:4]})
    all_ok = all(s == "ok" for s in pair_statuses)
    md1 = {
        "pair_statuses": pair_statuses,
        "all_ok": all_ok,
        "ratios": ratios,
        "bad_pairs": gates_failed,
        "would_change": all_ok and bool(ratios)
        and all(math.log(r) > max(ctx.rules["thresholds"]["min_effect_log_ratio"],
                                  NOISE_ASSUMED) for r in ratios),
    }
    failures, rows = md4_derive_precheck(ctx, pairs, work_target)
    if forced_rows is not None:
        rows = forced_rows
    paired = None
    paired_error = None
    if not failures:
        try:
            res, bal = G.paired_gate(ctx, rows)
            paired = {
                "verdict": bal.get("verdict"),
                "ratio": bal.get("ratio"),
                "ci": bal.get("ci"),
                "n_pairs": bal.get("n_pairs"),
                "delivery_ok": bal.get("delivery_ok"),
                "issues": bal.get("issues"),
                "delivery_issues": bal.get("delivery_issues"),
            }
        except G.Invalid as exc:
            paired_error = [list(x) for x in exc.failures]
    md4 = {
        "derive_failures": failures,
        "derive_accepts": not failures and paired is not None,
        "paired": paired,
        "paired_error": paired_error,
    }
    md1_outcome = ("change", "improvement") if md1["would_change"] else ("inconclusive", None)
    pv = paired.get("verdict") if paired else None
    combined = G.combine(md1_outcome[0], md1_outcome[1], pv) if pv else None
    return {"md1": md1, "md4": md4, "md4_combined": combined}


def oracle_ticks_and_window(run):
    """Independent exact delivery-window/rate oracle from raw event times."""
    ticks_by_stream = {}
    for ev in run["events"]:
        if ev["kind"] == "client_receipt":
            ticks_by_stream.setdefault(ev["stream"], []).extend(
                [ev["time_ns"]] * int(ev["tokens"]))
    out = []
    for i in range(run["declared"]["streams"]):
        first = min(e["time_ns"] for e in run["events"]
                    if e["stream"] == i and e["kind"] == "first_engine_token")
        comp = next(e["time_ns"] for e in run["events"]
                    if e["stream"] == i and e["kind"] == "completion")
        ticks = sorted(ticks_by_stream.get(i, []))
        width = 10_000_000_000
        last = comp - width
        edges = {first, last} if first <= last else set()
        for t in ticks:
            if first <= t < last:
                edges.add(t + 1)
        if first <= last:
            floor = None
            for e in edges:
                count = sum(1 for t in ticks if e <= t < e + width)
                floor = count if floor is None else min(floor, count)
        else:
            floor = None
        rate_ok = len(ticks) * 1_000_000_000 >= 40 * (comp - first)
        out.append({"stream": i, "ticks": len(ticks), "elapsed_ns": comp - first,
                    "floor": floor, "rate_ok": rate_ok})
    return out


def run_fixture_checks(ctx, cases):
    """Actual entry checks over the pinned fixture/attempt/replay paths."""
    out = {}
    valid_dir = ART / "md1_valid"
    shutil.rmtree(valid_dir, ignore_errors=True)
    dec = mc.run_full(ctx.manifest, ctx.rules, "y12", valid_dir,
                      {"base_period_ns": 18_000_000}, run_id="d224-valid")
    out["md1_valid_run_full"] = {
        "outcome": dec.get("outcome"), "direction": dec.get("direction"),
        "usable_pairs": dec.get("usable_pairs"),
        "invalid_pairs": dec.get("invalid_pairs"),
        "incomplete_pairs": dec.get("incomplete_pairs"),
        "negative": dec.get("negative_control_result"),
    }

    for name, profile, gap, neg in (
        ("shared_history", {"base_period_ns": 18_000_000,
                            "violation": "shared_history"}, GAP, False),
        ("zero_gap", {"base_period_ns": 18_000_000}, 0, False),
        ("no_completion", {"base_period_ns": 18_000_000,
                           "violation": "no_completion"}, GAP, False),
    ):
        d = ART / ("md1_" + name)
        shutil.rmtree(d, ignore_errors=True)
        r = mc.run_comparison(ctx.manifest, ctx.rules, "y12", d, profile, gap,
                              negative=neg, run_id="d224-" + name,
                              noise_band=NOISE_ASSUMED if name == "shared_history" else None)
        out["md1_reject_" + name] = {
            "outcome": r.get("outcome"), "direction": r.get("direction"),
            "usable_pairs": r.get("usable_pairs"),
            "invalid_pairs": r.get("invalid_pairs"),
            "incomplete_pairs": r.get("incomplete_pairs"),
            "reason": r.get("reason"),
            "ratios_present": sum(1 for p in r.get("pairs", [])
                                  if p.get("ratio") is not None),
            "bad_gate": (r.get("pairs") or [{}])[0].get("gates", {}) if r.get("pairs") else {},
        }

    # md1 interrupted run and negative control interruption.
    idir = ART / "md1_interrupted"
    shutil.rmtree(idir, ignore_errors=True)
    ir = mc.run_comparison(ctx.manifest, ctx.rules, "y12", idir, None,
                           negative=True, interrupt_after=0, run_id="d224-int")
    out["md1_interrupted"] = {
        "outcome": ir.get("outcome"), "pairs_completed": ir.get("pairs_completed"),
        "decision_file": (idir / "decision.json").exists(),
        "journal_closed": mc.journal_state(idir / "journal.jsonl")[0],
        "journal_last": (idir / "journal.jsonl").read_text().splitlines()[-1],
    }

    # md4 valid attempt + replay.
    good = ART / "md4" / "good"
    shutil.rmtree(ART / "md4", ignore_errors=True)
    good.parent.mkdir(parents=True, exist_ok=True)
    fast = {"base_period_ns": 18_000_000}
    r_good = G.run_attempt(ctx, "y12", good, 1, candidate_profile=fast,
                           run_id="d224-good")
    rp_good = G.replay(ctx, good)
    out["md4_valid_attempt"] = {
        "status": r_good.get("status"), "verdict": r_good.get("verdict"),
        "paired": r_good.get("paired"),
        "replay_verdict": rp_good.get("verdict"),
        "replay_paired": rp_good.get("paired"),
    }

    # md4 interrupted at candidate stage, replay/resume refusal.
    stop = ART / "md4" / "interrupted"
    r_stop = G.run_attempt(ctx, "y12", stop, 1, candidate_profile=fast,
                           run_id="d224-stop", stop_after="candidate")
    stop_replay = None
    try:
        G.replay(ctx, stop)
        stop_replay = "ACCEPTED"
    except G.Invalid as exc:
        stop_replay = {"refused": [list(x) for x in exc.failures]}
    stop_resume = None
    try:
        G.run_attempt(ctx, "y12", stop, 1, candidate_profile=fast, run_id="d224-resume")
        stop_resume = "ACCEPTED"
    except G.Invalid as exc:
        stop_resume = {"refused": [list(x) for x in exc.failures]}
    out["md4_interrupted"] = {
        "status": r_stop.get("status"), "authorized": r_stop.get("authorized"),
        "stage": r_stop.get("stage"),
        "evidence_exists": (stop / "evidence.json").exists(),
        "journal_last": (stop / "attempt.jsonl").read_text().splitlines()[-1],
        "replay": stop_replay, "resume": stop_resume,
    }

    # md4 full attempt refusals supported by the fixture.
    for name, profile, gap in (
        ("zero_gap", fast, 0),
        ("shared_history", fast | {"violation": "shared_history"}, GAP),
        ("no_completion", fast | {"violation": "no_completion"}, GAP),
        ("prefix_mismatch", fast | {"prefix_hit": False}, GAP),
    ):
        d = ART / "md4" / ("refuse_" + name)
        res = None
        try:
            r = G.run_attempt(ctx, "y12", d, 1, candidate_profile=profile,
                              interruption_ns=gap, run_id="d224-" + name)
            res = {"accepted": True, "verdict": r.get("verdict")}
        except G.Invalid as exc:
            res = {"accepted": False, "refused": [list(x) for x in exc.failures]}
        out["md4_refuse_" + name] = res

    # md4 direct derive ignores pair_result failures for zero gap / shared history.
    direct = {}
    for name, profile, gap in (
        ("zero_gap", fast, 0),
        ("shared_history", fast | {"violation": "shared_history"}, GAP),
    ):
        recipe = G.make_recipe(10, profile, gap)
        der = G.derive(ctx, "y12", recipe, G.matched_work())
        direct[name] = {
            "failures": [list(x) for x in der["failures"]],
            "results_statuses": sorted({r["status"] for r in der["results"]}),
            "n_records": der["n_records"],
        }
        try:
            _, bal = G.paired_gate(ctx, der["rows"])
            direct[name]["paired_verdict"] = bal.get("verdict")
            direct[name]["paired_ratio"] = bal.get("ratio")
        except G.Invalid as exc:
            direct[name]["paired_refused"] = [list(x) for x in exc.failures]
    out["md4_derive_pair_gate_gap"] = direct

    # Flip: honest slow vs one-field profile/recipe mismatch on good evidence.
    slow = fast | {"prefill_ns": 2_000_000_000}
    honest = ART / "md4" / "honest_slow"
    r_honest = G.run_attempt(ctx, "y12", honest, 1, candidate_profile=slow,
                             run_id="d224-slow")
    flip = ART / "md4" / "flip"
    shutil.copytree(good, flip)
    ev = json.loads((flip / "evidence.json").read_bytes())
    ev["candidate_profile"] = dict(slow)
    ev_bytes = (json.dumps(ev, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (flip / "evidence.json").write_bytes(ev_bytes)
    lines = (flip / "attempt.jsonl").read_bytes().splitlines(keepends=True)
    proof = []
    while lines and G._label(lines[0]) in G.RECOVERY_STAGES:
        proof.append(lines.pop(0))
    (flip / "attempt.jsonl").write_bytes(
        b"".join(G.expected_lines(ctx, ev, ev_bytes, proof)))
    flip_replay = None
    try:
        rp = G.replay(ctx, flip)
        flip_replay = {"accepted": True, "verdict": rp.get("verdict"),
                       "paired": rp.get("paired")}
    except G.Invalid as exc:
        flip_replay = {"accepted": False, "refused": [list(x) for x in exc.failures]}
    out["flip_0_93837_vs_1_11086"] = {
        "honest_verdict": r_honest.get("verdict"),
        "honest_md1": r_honest.get("md1"),
        "honest_paired": r_honest.get("paired"),
        "good_verdict": r_good.get("verdict"),
        "good_paired": r_good.get("paired"),
        "flip_replay": flip_replay,
    }

    checks = []
    def cc(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    v = out["md1_valid_run_full"]
    cc("md1_valid_run_full", v["outcome"] == "change" and v["direction"] == "improvement"
       and v["usable_pairs"] == 10 and v["invalid_pairs"] == 0
       and v["incomplete_pairs"] == 0 and v["negative"]["outcome"] == "no_change", v)
    sh = out["md1_reject_shared_history"]
    cc("md1_reject_shared_history", sh["outcome"] not in ("change", "no_change")
       and sh["direction"] is None and sh["usable_pairs"] == 0
       and sh["invalid_pairs"] == 10 and sh["ratios_present"] == 0
       and sh["bad_gate"].get("independent_histories") is False, sh)
    zg = out["md1_reject_zero_gap"]
    cc("md1_reject_zero_gap", zg["outcome"] not in ("change", "no_change")
       and zg["direction"] is None and zg["usable_pairs"] == 0
       and zg["invalid_pairs"] == 10 and zg["ratios_present"] == 0
       and zg["bad_gate"].get("interruption") is False, zg)
    nc = out["md1_reject_no_completion"]
    cc("md1_reject_no_completion", nc["outcome"] not in ("change", "no_change")
       and nc["direction"] is None and nc["usable_pairs"] == 0
       and nc["incomplete_pairs"] == 10 and nc["ratios_present"] == 0, nc)
    mi = out["md1_interrupted"]
    cc("md1_interrupted", mi["outcome"] == "interrupted" and mi["decision_file"] is False
       and mi["journal_closed"] is False and "attempt_interrupted" in mi["journal_last"], mi)
    mv = out["md4_valid_attempt"]
    cc("md4_valid_attempt", mv["status"] == "synthetic_only"
       and mv["verdict"] == "improvement" and mv["replay_verdict"] == "improvement"
       and math.isclose(mv["paired"]["ratio"], 1.110859761086557,
                        rel_tol=0.0, abs_tol=1e-9), mv)
    mii = out["md4_interrupted"]
    cc("md4_interrupted", mii["status"] == "interrupted"
       and mii["authorized"] is False and mii["evidence_exists"] is False
       and "attempt_interrupted" in mii["journal_last"]
       and isinstance(mii["replay"], dict)
       and mii["replay"]["refused"][0][0] == "replay"
       and isinstance(mii["resume"], dict)
       and mii["resume"]["refused"][0][0] == "no_resume", mii)
    for name, gate in (("zero_gap", "negative_control"),
                       ("shared_history", "md1_outcome"),
                       ("no_completion", "md1_outcome"),
                       ("prefix_mismatch", "md1_outcome")):
        r = out["md4_refuse_" + name]
        gates = [x[0] for x in r.get("refused", [])]
        cc("md4_refuse_" + name, r.get("accepted") is False and gate in gates, r)
    out["checks"] = checks
    out["all_expected_ok"] = all(c["ok"] for c in checks)
    out["derive_pair_gate_gap_detected"] = all(
        not out["md4_derive_pair_gate_gap"][k]["failures"]
        and out["md4_derive_pair_gate_gap"][k].get("paired_verdict") == "faster"
        and out["md4_derive_pair_gate_gap"][k]["results_statuses"] == ["invalid"]
        for k in ("zero_gap", "shared_history"))
    return out


def main():
    start = time.monotonic()
    ART.mkdir(parents=True, exist_ok=True)
    need(sha256_file(SRC / "md1_controller.py") == CONTROLLER_SHA,
         "private controller is not the d188-patched copy")
    need(sha256_file(SRC / "md4_gate.py") == GATE_SHA, "md4_gate differs from pin")
    manifest, rules, problems = mc.load_and_verify(MANIFEST_PATH, RULES_PATH)
    need(not problems, "manifest/rules problems: %r" % (problems,))
    ctx = G.load_frozen(MANIFEST_PATH, RULES_PATH, VENDOR,
                        sources=(G.__file__,))

    results = {}
    print("SETUP controller_sha=%s gate_sha=%s" % (CONTROLLER_SHA[:12], GATE_SHA[:12]))

    # ---------- 1. independent valid pair + exact client timing oracle ----------
    valid_pair = build_custom_pair(ctx, 0)
    b, c, pres = analyse_pair(ctx, valid_pair)
    oracle = oracle_ticks_and_window(valid_pair["base"]) + \
        oracle_ticks_and_window(valid_pair["cand"])
    rows = (G.arm_rows(valid_pair["base"], b, "base", WORK)
            + G.arm_rows(valid_pair["cand"], c, "candidate", WORK))
    res1 = ctx.d133.compare_campaign({"name": "d224", "runs": rows})
    bal = res1["balanced"]
    expected_row = {
        "md1_pair_status": pres["status"], "md1_gates": pres["gates"],
        "md1_ratio": pres["ratio"], "md1_log": pres["log_ratio"],
        "md1_base_status": b["status"], "md1_cand_status": c["status"],
        "oracle": oracle,
        "d133_ratio": bal.get("ratio"), "d133_ci": bal.get("ci"),
        "d133_verdict": bal.get("verdict"), "d133_delivery_ok": bal.get("delivery_ok"),
        "d133_issues": bal.get("issues"),
        "expected_ratio": EXPECTED_RATIO,
    }
    valid_ok = (
        b["status"] == "ok" and c["status"] == "ok" and pres["status"] == "ok"
        and all(pres["gates"].values())
        and math.isclose(pres["ratio"], EXPECTED_RATIO, rel_tol=0.0, abs_tol=1e-12)
        and math.isclose(bal["ratio"], EXPECTED_RATIO, rel_tol=0.0, abs_tol=1e-12)
        and bal["delivery_ok"] is True and not bal.get("issues")
        and all(x["floor"] >= 400 and x["rate_ok"] for x in oracle)
    )
    results["valid_pair_exact_oracle"] = {
        "expected": "accept; md1 and d133 exact ratio 25/23; delivery floors >=400",
        "status": "PASS" if valid_ok else "FAIL",
        "observed": expected_row,
    }
    print("CASE valid_pair_exact_oracle status=%s md1_ratio=%r d133_ratio=%r"
          % (results["valid_pair_exact_oracle"]["status"], pres["ratio"], bal.get("ratio")))

    # 10-pair valid dataset through both entries (md1 pair_result + d133 paired gate).
    base_ds = build_custom_dataset(ctx)
    ev_valid = evaluate_custom(ctx, base_ds, WORK)
    valid10_ok = (
        ev_valid["md1"]["all_ok"] and ev_valid["md1"]["would_change"]
        and math.isclose(min(ev_valid["md1"]["ratios"]), EXPECTED_RATIO,
                         rel_tol=0.0, abs_tol=1e-12)
        and ev_valid["md4"]["derive_accepts"]
        and ev_valid["md4"]["paired"]["verdict"] == "faster"
        and math.isclose(ev_valid["md4"]["paired"]["ratio"], EXPECTED_RATIO,
                         rel_tol=0.0, abs_tol=1e-12)
        and ev_valid["md4_combined"][0] == "improvement"
    )
    results["valid_10pairs_both_entries"] = {
        "expected": "accept; all 10 pairs ok; md1 change/improvement; d133 faster 25/23; combined improvement",
        "status": "PASS" if valid10_ok else "FAIL",
        "observed": ev_valid,
    }
    print("CASE valid_10pairs_both_entries status=%s md1_all_ok=%s paired=%s combined=%s"
          % (results["valid_10pairs_both_entries"]["status"], ev_valid["md1"]["all_ok"],
             ev_valid["md4"].get("paired"), ev_valid["md4_combined"]))

    # ---------- 2. injections on independent 10-pair vector ----------
    def run_case(name, expected, mutate, work_target=WORK, special=None):
        ds = copy.deepcopy(base_ds)
        if mutate:
            for pair in ds:
                mutate(pair)
        if special:
            obs = special(ds)
        else:
            obs = evaluate_custom(ctx, ds, work_target)
        accepted_both = (obs["md1"]["all_ok"] and obs["md1"]["would_change"]
                         and obs["md4"]["derive_accepts"]
                         and obs["md4"]["paired"] is not None
                         and obs["md4"]["paired"]["verdict"] == "faster"
                         and obs["md4_combined"][0] == "improvement")
        status = ("PASS" if expected == "reject" and not accepted_both
                  else "UNHANDLED" if expected == "reject" and accepted_both
                  else "INFO")
        results[name] = {"expected": expected, "status": status, "observed": obs}
        print("CASE %-32s status=%-9s md1_all_ok=%s paired=%s combined=%s"
              % (name, status, obs["md1"]["all_ok"],
                 (obs["md4"].get("paired") or {}).get("verdict")
                 if obs["md4"].get("paired") else obs["md4"].get("paired_error"),
                 obs["md4_combined"]))
        return obs

    # interrupted arm (truncated after step 9, no completion)
    def mut_truncated(pair):
        r = pair["cand"]
        r["events"] = [e for e in r["events"]
                       if (e["step"] is None and e["kind"] != "completion")
                       or (e["step"] is not None and e["step"] < 10)]
        normalize_ordinals(r)
    obs_int = run_case("interrupted_arm_truncated", "reject", mut_truncated)
    need(all(s == "incomplete" for s in obs_int["md1"]["pair_statuses"]),
         "truncated arm should be incomplete")

    # cache generation changes
    def mut_epoch_within(pair):
        for ev in pair["cand"]["events"]:
            if ev["stream"] == 0 and ev["kind"] in ("prefix_lookup", "restore"):
                ev["epoch"] = pair["cand"]["cache_epoch"] - 1
                break
    obs_epoch = run_case("cache_generation_within_arm", "reject", mut_epoch_within)
    need(any("single_epoch" in p["cand_bad"] for p in obs_epoch["md1"]["bad_pairs"]),
         "within-arm epoch change not flagged")

    def mut_epoch_same(pair):
        r = pair["cand"]
        e = pair["base"]["cache_epoch"]
        r["cache_epoch"] = e
        for ev in r["events"]:
            if ev["kind"] in ("prefix_lookup", "restore"):
                ev["epoch"] = e
    obs_cache = run_case("cache_generation_same_across_arms", "reject", mut_epoch_same)
    need(any("cache_separation" in p["bad_pair_gates"] for p in obs_cache["md1"]["bad_pairs"]),
         "same cache epoch not flagged")

    def mut_cache_keys_shared(pair):
        r = pair["cand"]
        r["cache_keys"] = list(pair["base"]["cache_keys"])
        for ev in r["events"]:
            if ev["kind"] in ("prefix_lookup", "restore"):
                ev["key"] = r["cache_keys"][ev["stream"]]
    run_case("cache_keys_shared_across_arms", "reject", mut_cache_keys_shared)

    # warm attach mislabeled cold: one arm, then both arms
    def mut_hit_false_base(pair):
        for ev in pair["base"]["events"]:
            if ev["stream"] == 0 and ev["kind"] == "prefix_lookup":
                ev["hit"] = False
                break

    def mut_hit_false_cand(pair):
        for ev in pair["cand"]["events"]:
            if ev["stream"] == 0 and ev["kind"] == "prefix_lookup":
                ev["hit"] = False
                break
    obs_mis1 = run_case("warm_mislabeled_cold_one_arm", "reject", mut_hit_false_cand)
    need(obs_mis1["md1"]["all_ok"] is True,
         "md1 should accept one-arm cold mislabel while d133 rejects path mismatch")

    def mut_hit_false_both(pair):
        mut_hit_false_base(pair)
        mut_hit_false_cand(pair)
    obs_mis2 = run_case("warm_mislabeled_cold_both_arms", "reject", mut_hit_false_both)

    # shared history (one stream id+seed shared, arms individually unique)
    def mut_shared_history(pair):
        c_run, b_run = pair["cand"], pair["base"]
        c_run["history_ids"][0] = b_run["history_ids"][0]
        c_run["seeds"][0] = b_run["seeds"][0]
    obs_hist = run_case("shared_history", "reject", mut_shared_history)
    need(any("independent_histories" in p["bad_pair_gates"]
             for p in obs_hist["md1"]["bad_pairs"]), "shared history not flagged")

    # prefill count/divisor variants
    def mut_prefill_sum(pair):
        for ev in pair["cand"]["events"]:
            if ev["stream"] == 0 and ev["kind"] == "prefill_end":
                ev["executed"] = 1
                break
    obs_pref = run_case("prefill_divisor_sum_mismatch", "reject", mut_prefill_sum)
    need(any("prefill_counts" in p["cand_bad"] for p in obs_pref["md1"]["bad_pairs"]),
         "prefill conservation mismatch not flagged")

    def mut_prefill_input(pair):
        for ev in pair["cand"]["events"]:
            if ev["stream"] == 0 and ev["kind"] == "prefill_end":
                ev["input_count"] = ev["input_count"] // 2
                ev["reused"] = ev["input_count"]
                ev["executed"] = 0
                break
    run_case("prefill_divisor_input_mismatch", "reject", mut_prefill_input)

    def mut_prefill_split_one(pair):
        for ev in pair["cand"]["events"]:
            if ev["stream"] == 0 and ev["kind"] == "prefill_end":
                ev["reused"] = 2048
                ev["executed"] = 2048
                break
    run_case("prefill_split_candidate_only", "reject", mut_prefill_split_one)

    def mut_prefill_split_both(pair):
        for run in (pair["base"], pair["cand"]):
            for ev in run["events"]:
                if ev["stream"] == 0 and ev["kind"] == "prefill_end":
                    ev["reused"] = 2048
                    ev["executed"] = 2048
                    break
    run_case("prefill_split_both_arms", "reject", mut_prefill_split_both)

    # missing completion
    def mut_missing_completion(pair):
        r = pair["cand"]
        r["events"] = [e for e in r["events"]
                       if not (e["stream"] == 0 and e["kind"] == "completion")]
        normalize_ordinals(r)
    obs_comp = run_case("missing_completion", "reject", mut_missing_completion)
    need(all(s == "incomplete" for s in obs_comp["md1"]["pair_statuses"]),
         "missing completion should be incomplete")

    # no visible event (remove first_visible_answer on candidate stream 0)
    def mut_no_visible(pair):
        r = pair["cand"]
        r["events"] = [e for e in r["events"]
                       if not (e["stream"] == 0 and e["kind"] == "first_visible_answer")]
        normalize_ordinals(r)
    obs_vis = run_case("no_visible_event", "reject", mut_no_visible)

    # stale restore: old epoch vs wrong key vs missing restore
    def mut_stale_epoch(pair):
        for ev in pair["cand"]["events"]:
            if ev["stream"] == 0 and ev["kind"] == "restore":
                ev["epoch"] = pair["cand"]["cache_epoch"] - 1
                break
    obs_ste = run_case("stale_restore_epoch", "reject", mut_stale_epoch)
    need(any("single_epoch" in p["cand_bad"] for p in obs_ste["md1"]["bad_pairs"]),
         "stale restore epoch not flagged")

    def mut_stale_key(pair):
        r = pair["cand"]
        for ev in r["events"]:
            if ev["stream"] == 1 and ev["kind"] == "restore":
                ev["key"] = r["cache_keys"][0]
                break
    obs_stk = run_case("stale_restore_wrong_key", "reject", mut_stale_key)

    def mut_missing_restore(pair):
        r = pair["cand"]
        r["events"] = [e for e in r["events"]
                       if not (e["stream"] == 0 and e["kind"] == "restore")]
        normalize_ordinals(r)
    run_case("missing_restore", "reject", mut_missing_restore)

    # shortened rolling window: span < 10s
    short_ds = build_custom_dataset(ctx, steps=30, commits=16)
    short_wt = 30 * 16
    short_obs = evaluate_custom(ctx, short_ds, short_wt)
    # Also test d133 alone on censored rows (bypassing md1 arm status).
    short_rows = []
    for pair in short_ds:
        b, c, pres = analyse_pair(ctx, pair)
        short_rows += G.arm_rows(pair["base"], b, "base", short_wt)
        short_rows += G.arm_rows(pair["cand"], c, "candidate", short_wt)
    d133_short = ctx.d133.compare_campaign({"name": "d224-short", "runs": short_rows})["balanced"]
    short_obs_extra = {
        "md1": short_obs["md1"],
        "md4_derive_failures": short_obs["md4"]["derive_failures"],
        "d133_direct_censored": {
            "verdict": d133_short.get("verdict"), "ratio": d133_short.get("ratio"),
            "delivery_ok": d133_short.get("delivery_ok"),
            "delivery_issues": d133_short.get("delivery_issues"),
            "issues": d133_short.get("issues"),
            "n_pairs": d133_short.get("n_pairs"),
        },
    }
    accepted_md1_short = short_obs["md1"]["all_ok"]
    accepted_d133_short = (d133_short.get("verdict") == "faster"
                           and d133_short.get("delivery_ok") is True
                           and not d133_short.get("issues"))
    results["shortened_rolling_window"] = {
        "expected": "reject/incomplete (active span < 10s)",
        "status": "PASS" if not accepted_md1_short and not accepted_d133_short
        else "UNHANDLED",
        "md1_rejects": not accepted_md1_short,
        "d133_direct_accepts_censored": accepted_d133_short,
        "observed": short_obs_extra,
    }
    print("CASE shortened_rolling_window status=%s md1_all_ok=%s d133_direct=%s delivery_ok=%s"
          % (results["shortened_rolling_window"]["status"], accepted_md1_short,
             d133_short.get("verdict"), d133_short.get("delivery_ok")))

    # per-stream delivery gap (only candidate stream 0)
    def mut_stream_gap(pair):
        r = pair["cand"]
        comp = max(e["time_ns"] for e in r["events"] if e["kind"] == "completion")
        for ev in r["events"]:
            if ev["stream"] == 0 and ev["kind"] == "client_receipt" and ev["step"] >= 10:
                ev["time_ns"] = comp - 1
        resort_run(r)
    obs_gap = run_case("per_stream_gap", "reject", mut_stream_gap)
    need(not obs_gap["md1"]["all_ok"], "per-stream gap not rejected by md1")
    gap_ds = copy.deepcopy(base_ds)
    for pair in gap_ds:
        mut_stream_gap(pair)
    gap_rows = []
    for pair in gap_ds:
        gb, gc, gpres = analyse_pair(ctx, pair)
        gap_rows += G.arm_rows(pair["base"], gb, "base", WORK)
        gap_rows += G.arm_rows(pair["cand"], gc, "candidate", WORK)
    gap_bal = ctx.d133.compare_campaign({"name": "d224-gap", "runs": gap_rows})["balanced"]
    results["per_stream_gap"]["d133_direct"] = {
        "verdict": gap_bal.get("verdict"), "ratio": gap_bal.get("ratio"),
        "delivery_ok": gap_bal.get("delivery_ok"),
        "delivery_issues": gap_bal.get("delivery_issues"),
        "issues": gap_bal.get("issues"),
        "n_pairs": gap_bal.get("n_pairs"),
    }
    results["per_stream_gap"]["d133_rejects"] = (
        gap_bal.get("verdict") == "rejected" and gap_bal.get("delivery_ok") is False)
    print("CASE per_stream_gap_d133_direct verdict=%s delivery_ok=%s"
          % (gap_bal.get("verdict"), gap_bal.get("delivery_ok")))

    # one zero gap among ten pairs
    def gap_fn_zero_pair4(p):
        return 0 if p == 4 else GAP
    zero_ds = build_custom_dataset(ctx, gap_fn=gap_fn_zero_pair4)
    zero_obs = evaluate_custom(ctx, zero_ds, WORK)
    p4 = zero_obs["md1"]["pair_statuses"][4]
    other = zero_obs["md1"]["pair_statuses"][:4] + zero_obs["md1"]["pair_statuses"][5:]
    zero_accepts_md1 = all(s == "ok" for s in zero_obs["md1"]["pair_statuses"])
    zero_accepts_md4 = zero_obs["md4"]["derive_accepts"] and \
        (zero_obs["md4"]["paired"] or {}).get("verdict") == "faster"
    results["one_zero_gap"] = {
        "expected": "pair 4 invalid interruption gate; md1 run inconclusive; md4 must refuse",
        "status": "PASS" if not zero_accepts_md1 and not zero_accepts_md4 else "UNHANDLED",
        "pair4_status": p4, "other_statuses": sorted(set(other)),
        "md1_would_reject_run": not zero_accepts_md1,
        "md4_derive_accepts": zero_accepts_md4,
        "observed": zero_obs,
    }
    print("CASE one_zero_gap status=%s pair4=%s other=%s md4_derive_accepts=%s md1_all_ok=%s"
          % (results["one_zero_gap"]["status"], p4, sorted(set(other)),
             zero_accepts_md4, zero_accepts_md1))

    # ---------- 3. actual entry checks, interrupted, flip ----------
    fixture_obs = run_fixture_checks(ctx, results)
    results["fixture_entry_checks"] = {
        "expected": "valid accepted/replay; shared_history/zero_gap/no_completion/prefix_mismatch refused; interrupted unauthorized/no decision",
        "status": "PASS" if fixture_obs["all_expected_ok"] else "FAIL",
        "observed": fixture_obs,
    }
    fl = fixture_obs["flip_0_93837_vs_1_11086"]
    flip_reachable = fl["flip_replay"]["accepted"] is True
    results["flip_0_93837_vs_1_11086"] = {
        "expected": "reject resealed profile/recipe mismatch (prefill 2s vs 12ms)",
        "status": "UNHANDLED" if flip_reachable else "PASS",
        "reachable": flip_reachable,
        "observed": fl,
    }
    print("CASE flip_0_93837_vs_1_11086 status=%s honest=%s/%r flip_accepts=%s/%r"
          % (results["flip_0_93837_vs_1_11086"]["status"],
             fl["honest_verdict"], (fl["honest_paired"] or {}).get("ratio"),
             fl["flip_replay"].get("accepted"),
             (fl["flip_replay"].get("paired") or {}).get("ratio")))

    # ---------- 4. smallest unhandled input ----------
    # One string field change: candidate stream 1 restore.key reuses stream 0 key.
    smallest = {
        "case": "stale_restore_wrong_key",
        "change_count": 1,
        "path": ["candidate", "events", "stream=1", "kind=restore", "key"],
        "original": "pfx-cand-0-1",
        "injected": "pfx-cand-0-0",
        "effect": "cache key set stays {pfx-cand-0-0,pfx-cand-0-1}; arm status ok; pair gates all true; md1 ratio scored; d133 path warm and paired faster",
        "expected": "reject restore key/generation mismatch with prefix_lookup",
        "observed_md1_all_ok": obs_stk["md1"]["all_ok"],
        "observed_md1_ratio": (obs_stk["md1"]["ratios"] or [None])[0],
        "observed_d133": obs_stk["md4"].get("paired"),
        "observed_combined": obs_stk["md4_combined"],
    }
    results["smallest_unhandled_input"] = smallest
    (ART / "smallest_unhandled_vector.json").write_text(
        json.dumps(smallest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (ART / "valid_pair_oracle.json").write_text(
        json.dumps(results["valid_pair_exact_oracle"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    # ---------- 5. summary + hashes ----------
    tally = {}
    for k, v in results.items():
        st = v.get("status")
        if st:
            tally[st] = tally.get(st, 0) + 1
    summary = {
        "controller_sha256": CONTROLLER_SHA,
        "gate_sha256": GATE_SHA,
        "elapsed_s": round(time.monotonic() - start, 3),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "tally": tally,
        "results": results,
    }
    (ART / "vectors.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("SUMMARY tally=%s elapsed_s=%s peak_rss_kib=%s"
          % (tally, summary["elapsed_s"], summary["peak_rss_kib"]))
    # Rejections/acceptances expected by contract; unhandled ones are findings, not crashes.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
