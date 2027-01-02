#!/usr/bin/env python3
"""D271: independently exercise the frozen comparison paths + MD7 receipt adapter.

Development-only, bounded synthetic CPU. Reads pinned inputs read-only; writes only
under work/d271. No network, service, target, hardware or existing input writes.
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True

CYCLE = Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
Q = CYCLE / "compare-v1"
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
TMP = HERE / "tmp"
RUN = OUT / "run"


def _observer_only_main(out_dir_str: str) -> int:
    """Tiny standalone observation benchmark for separate observer peak memory."""
    out_dir = Path(out_dir_str)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    sys.path.insert(0, str(Q / "d239"))
    import d239_adapter as A
    import d239_observer_fixture as F

    reads = 0
    orig_rb = Path.read_bytes
    orig_rt = Path.read_text

    def rb(self):
        nonlocal reads
        data = orig_rb(self)
        reads += len(data)
        return data

    def rt(self, *args, **kwargs):
        nonlocal reads
        data = orig_rt(self, *args, **kwargs)
        reads += len(data.encode(kwargs.get("encoding") or "utf-8"))
        return data

    Path.read_bytes = rb
    Path.read_text = rt
    rss_after_import = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    controller = "c" * 32
    attempt = "a" * 32
    metadata = F.make_metadata(controller, attempt, arm="y12", epoch=1)
    ledger = F.ObserverLedger(out_dir / "observer.jsonl")
    receipt = out_dir / "receipt"
    t0 = time.perf_counter_ns()
    F.write_local_attempt(receipt, metadata)
    ledger.append_open(metadata)
    ledger.append_close(metadata, receipt)
    res = A.evaluate_attempt(
        receipt, ledger.path, expect_arm="y12", expect_epoch=1,
        expect_controller_id=controller, expect_attempt_id=attempt)
    wall_ns = time.perf_counter_ns() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    lines = orig_rb(out_dir / "observer.jsonl").splitlines(keepends=True)
    metrics = {
        "eligible": bool(res.get("eligible")),
        "reasons": res.get("reasons", []),
        "wall_ns": wall_ns,
        "bytes_read": reads,
        "rss_after_import_kib": rss_after_import,
        "peak_rss_kib": peak,
        "incremental_peak_kib": peak - rss_after_import,
        "ledger_records": len(lines),
        "ledger_max_record_bytes": max((len(x) for x in lines), default=0),
        "observer_record_limit_bytes": A.MAX_RECORD_BYTES,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if metrics["eligible"] else 1


if len(sys.argv) > 1 and sys.argv[1] == "--observer-only":
    raise SystemExit(_observer_only_main(sys.argv[2]))

os.environ["HM_MD7_CYCLE"] = str(CYCLE)
os.environ["HM_MD7_OUT"] = str(OUT / "md7_module")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TMPDIR"] = str(TMP)

sys.path.insert(0, str(Q / "md7"))
import md7_compare as M  # noqa: E402

# Read-only load of the independent D235 integer-ns oracle under a non-colliding name.
_spec = importlib.util.spec_from_file_location("d235_oracle", Q / "d235" / "oracle.py")
D235 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D235)


class Meter:
    def __init__(self):
        self.stack = []
        self.exclusive_ns = Counter()
        self.calls = Counter()
        self.bytes_read = Counter()
        self.bytes_written = Counter()

    @contextlib.contextmanager
    def span(self, category, call_name=None):
        if call_name is not None:
            self.calls[call_name] += 1
        frame = {"cat": category, "start": time.perf_counter_ns(), "child": 0}
        self.stack.append(frame)
        try:
            yield
        finally:
            end = time.perf_counter_ns()
            self.stack.pop()
            dt = end - frame["start"]
            exclusive = dt - frame["child"]
            if exclusive > 0:
                self.exclusive_ns[category] += exclusive
            if self.stack:
                self.stack[-1]["child"] += dt

    def current(self):
        return self.stack[-1]["cat"] if self.stack else "unclassified"

    def add_read(self, n):
        self.bytes_read[self.current()] += n

    def add_write(self, n):
        self.bytes_written[self.current()] += n


METER = Meter()
_ORIG_READ_BYTES = Path.read_bytes
_ORIG_READ_TEXT = Path.read_text
_ORIG_WRITE_BYTES = Path.write_bytes
_ORIG_WRITE_TEXT = Path.write_text


def _metered_read_bytes(self):
    data = _ORIG_READ_BYTES(self)
    METER.add_read(len(data))
    return data


def _metered_read_text(self, *args, **kwargs):
    data = _ORIG_READ_TEXT(self, *args, **kwargs)
    METER.add_read(len(data.encode(kwargs.get("encoding") or "utf-8")))
    return data


def _metered_write_bytes(self, data):
    result = _ORIG_WRITE_BYTES(self, data)
    METER.add_write(len(data))
    return result


def _metered_write_text(self, data, *args, **kwargs):
    result = _ORIG_WRITE_TEXT(self, data, *args, **kwargs)
    METER.add_write(len(data.encode(kwargs.get("encoding") or "utf-8")))
    return result


Path.read_bytes = _metered_read_bytes
Path.read_text = _metered_read_text
Path.write_bytes = _metered_write_bytes
Path.write_text = _metered_write_text


def wrap_attr(obj, name, category, call_name=None):
    orig = getattr(obj, name)

    def wrapped(*args, **kwargs):
        with METER.span(category, call_name or name):
            return orig(*args, **kwargs)

    setattr(obj, name, wrapped)


CURRENT_CASE = None
FLOOR_CHECKS = []
E1_CHECKS = {}
EXTRA_RESULTS = {}
CASE_METRICS = {}
EXPECTATION_FAILURES = []


def _install_wrappers():
    # setup
    wrap_attr(M, "build_ctx", "setup/load_frozen", "build_ctx")
    wrap_attr(M, "pins_agree", "setup/pins_agree", "pins_agree")
    # scoring paths
    wrap_attr(M, "run_eligible", "scoring/run_eligible", "md7_run_eligible")
    wrap_attr(M, "run_interrupted", "scoring/run_interrupted", "md7_run_interrupted")
    wrap_attr(M.G, "run_attempt", "scoring/path_b_run_attempt", "md4_run_attempt")
    wrap_attr(M.G, "replay", "scoring/path_b_replay", "md4_replay")
    wrap_attr(M.G, "replay_content", "scoring/path_b_replay_content", "md4_replay_content")
    wrap_attr(M.G, "derive", "scoring/md4_derive", "md4_derive")
    wrap_attr(M.G, "derive_pair", "scoring/md4_derive_pair", "md4_derive_pair")
    wrap_attr(M.G, "paired_gate", "scoring/md4_paired_gate", "md4_paired_gate")
    wrap_attr(M.G, "arm_contract", "scoring/md4_arm_contract", "md4_arm_contract")
    wrap_attr(M.G, "arm_rows", "scoring/md4_arm_rows", "md4_arm_rows")
    wrap_attr(M.G, "event_contract", "scoring/md4_event_contract", "md4_event_contract")
    wrap_attr(M.mc, "run_comparison", "scoring/md1_run_comparison", "md1_run_comparison")
    wrap_attr(M.mc, "evaluate_pair", "scoring/md1_evaluate_pair", "md1_evaluate_pair")
    wrap_attr(M.mc, "build_pair", "scoring/md1_build_pair", "md1_build_pair")
    wrap_attr(M.mc, "analyse_arm", "scoring/md1_analyse_arm", "md1_analyse_arm")
    wrap_attr(M.mc, "pair_result", "scoring/md1_pair_result", "md1_pair_result")
    wrap_attr(M.mc, "rolling_10s", "scoring/md1_rolling_10s", "md1_rolling_10s")
    wrap_attr(M.mc, "worst_window", "scoring/md1_worst_window", "md1_worst_window")
    wrap_attr(M, "cohort_pair", "scoring/cohort_pair", "md7_cohort_pair")
    wrap_attr(M.C6, "compare", "scoring/md6_compare", "md6_compare")
    wrap_attr(M.FX, "build_arm", "scoring/md6_build_arm", "md6_build_arm")
    # observation / receipt adapter
    wrap_attr(M, "attempt_identity", "observation/attempt_identity", "md7_attempt_identity")
    wrap_attr(M, "receipt_and_close", "observation/receipt_and_close",
              "md7_receipt_and_close")
    wrap_attr(M, "evaluate_receipt", "observation/evaluate_receipt",
              "md7_evaluate_receipt")
    wrap_attr(M.F, "write_local_attempt", "observation/local_receipt_write",
              "d239_write_local_attempt")
    wrap_attr(M.F.ObserverLedger, "append_open", "observation/ledger_open",
              "d239_ledger_append_open")
    wrap_attr(M.F.ObserverLedger, "append_close", "observation/ledger_close",
              "d239_ledger_append_close")
    wrap_attr(M.F.ObserverLedger, "append_interrupt", "observation/ledger_interrupt",
              "d239_ledger_append_interrupt")
    wrap_attr(M.A, "evaluate_attempt", "observation/d239_evaluate_attempt",
              "d239_evaluate_attempt")
    wrap_attr(M.A, "parse_ledger_bytes", "observation/d239_parse_ledger",
              "d239_parse_ledger")
    wrap_attr(M.A, "local_attempt_problems", "observation/d239_local_attempt_problems",
              "d239_local_attempt_problems")
    wrap_attr(M.A, "evidence_problems", "observation/d239_evidence_problems",
              "d239_evidence_problems")
    wrap_attr(M.A, "metadata_problems", "observation/d239_metadata_problems",
              "d239_metadata_problems")
    wrap_attr(M.A, "digest_dir", "observation/d239_digest_dir", "d239_digest_dir")
    wrap_attr(M.A, "read_ledger", "observation/d239_read_ledger", "d239_read_ledger")

    # per-stream floor check wrapper: frozen helper result vs independent D235 oracle
    orig_psf = M.per_stream_floors

    def psf(rows):
        with METER.span("scoring/per_stream_floors", "md7_per_stream_floors"):
            out = orig_psf(rows)
        with METER.span("verification/floor_oracle", "d235_floor_check"):
            failures = []
            checked = 0
            min_floor = None
            min_span = None
            for row, entry in zip(rows, out):
                pair, arm_label, stream, res = entry
                ticks = row["client_ticks"]
                sb = row["active_begin"]
                se = row["active_end"]
                if pair != row["pair"] or arm_label != row["arm"] or stream != row["stream"]:
                    failures.append("row ordering mismatch")
                if not (type(sb) is int and type(se) is int):
                    failures.append("active bounds not int")
                    continue
                if not all(type(t) is int for t in ticks):
                    failures.append("non-int client tick")
                    continue
                if any(a > b for a, b in zip(ticks, ticks[1:])):
                    failures.append("client ticks not ordered")
                if any(t < sb or t >= se for t in ticks):
                    failures.append("client tick outside [active_begin,active_end)")
                span = se - sb
                min_span = span if min_span is None else min(min_span, span)
                if span < D235.WINDOW_NS:
                    failures.append("active span below 10s: pair=%s stream=%s" % (pair, stream))
                oracle_floor, oracle_start = D235.exact_window_floor(ticks, sb, se)
                ctrl_floor = res.get("worst_10s_tokens")
                if oracle_floor != ctrl_floor:
                    failures.append("floor mismatch pair=%s arm=%s stream=%s ctrl=%r oracle=%r"
                                    % (pair, arm_label, stream, ctrl_floor, oracle_floor))
                if res.get("eligible_10s") is not True:
                    failures.append("frozen rolling_10s ineligible")
                if res.get("passed_400") != (oracle_floor >= M.mc.MIN_ROLLING_TOKENS):
                    failures.append("passed_400 mismatch")
                if min_floor is None or oracle_floor < min_floor:
                    min_floor = oracle_floor
                checked += 1
            FLOOR_CHECKS.append({
                "case": CURRENT_CASE,
                "rows": len(rows),
                "checked": checked,
                "min_floor": min_floor,
                "min_span_ns": min_span,
                "failures": failures[:12],
            })
        return out

    M.per_stream_floors = psf


def fresh(path):
    p = Path(path)
    shutil.rmtree(p, ignore_errors=True)
    p.mkdir(parents=True)
    return p


def snapshot():
    return {
        "exclusive_ns": dict(METER.exclusive_ns),
        "bytes_read": dict(METER.bytes_read),
        "calls": dict(METER.calls),
    }


def _dict_delta(after, before):
    keys = set(after) | set(before)
    return {k: after.get(k, 0) - before.get(k, 0) for k in keys
            if after.get(k, 0) - before.get(k, 0) != 0}


def summarize(before, after):
    ex = _dict_delta(after["exclusive_ns"], before["exclusive_ns"])
    br = _dict_delta(after["bytes_read"], before["bytes_read"])
    calls = _dict_delta(after["calls"], before["calls"])
    return {
        "scoring_s": round(sum(v for k, v in ex.items()
                               if k.startswith("scoring/")) / 1e9, 6),
        "observation_s": round(sum(v for k, v in ex.items()
                                   if k.startswith("observation/")) / 1e9, 6),
        "verification_s": round(sum(v for k, v in ex.items()
                                    if k.startswith("verification/")) / 1e9, 6),
        "setup_s": round(sum(v for k, v in ex.items()
                             if k.startswith("setup/")) / 1e9, 6),
        "limit_s": round(sum(v for k, v in ex.items()
                             if k.startswith("limit/")) / 1e9, 6),
        "scoring_bytes_read": sum(v for k, v in br.items() if k.startswith("scoring/")),
        "observation_bytes_read": sum(v for k, v in br.items()
                                      if k.startswith("observation/")),
        "calls": calls,
        "exclusive_ns": ex,
        "bytes_read_by_category": br,
    }


def check_case(case):
    ok = (case.expect == "eligible") == case.eligible
    if not ok:
        EXPECTATION_FAILURES.append(
            "%s expected=%s eligible=%s first=%s" %
            (case.name, case.expect, case.eligible, case.first_missing()))
    return ok


def run_eligible_case(ctx, case, root, ledger, **kwargs):
    global CURRENT_CASE
    CURRENT_CASE = case.name
    before = snapshot()
    try:
        M.run_eligible(ctx, case, root, ledger=ledger, **kwargs)
    finally:
        after = snapshot()
        CASE_METRICS[case.name] = summarize(before, after)
    check_case(case)
    return case


def run_interrupted_case(ctx, case, root, ledger, **kwargs):
    global CURRENT_CASE
    CURRENT_CASE = case.name
    before = snapshot()
    try:
        result = M.run_interrupted(ctx, case, root, ledger=ledger, **kwargs)
    finally:
        after = snapshot()
        CASE_METRICS[case.name] = summarize(before, after)
    check_case(case)
    return result


def main():
    global CURRENT_CASE
    RUN_RSS_START = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if RUN.exists():
        shutil.rmtree(RUN)
    RUN.mkdir(parents=True)
    TMP.mkdir(parents=True, exist_ok=True)
    _install_wrappers()

    rss_after_import = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    setup_before = snapshot()
    ctx = M.build_ctx()
    ok_pins, missing_pins = M.pins_agree(ctx)
    setup_after = snapshot()
    SETUP_METRICS = summarize(setup_before, setup_after)
    PIN_CHECK = {"ok": ok_pins, "missing": missing_pins}
    if not ok_pins:
        EXPECTATION_FAILURES.append("observer pins do not cover frozen pins: %s" % missing_pins)
    rss_after_setup = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    ledger = M.F.ObserverLedger(RUN / "observer.jsonl")
    cold, warm = M.pick_scenarios()
    cases = []

    # ---- E1: smaller/default valid fixture through both paths + receipt ------
    c1 = M.Case("D271_E1_default_valid_10pair_2stream_3rank", "eligible",
                "default fixture 2 streams x 600 steps x 10 pairs, FAST 18ms; "
                "3-rank MD6 cohort; synthetic only")
    run_eligible_case(ctx, c1, RUN / "cases" / "e1", ledger,
                      profile=dict(M.FAST), cohort_scenario=cold,
                      cohort_repeat=0, run_id="d271-e1")
    cases.append(c1)

    # Independent E1 checks: path equality, integer arithmetic, floors, receipt.
    e1_attempt = RUN / "cases" / "e1" / "attempt"
    e1_receipt = RUN / "cases" / "e1" / "receipt"
    e1_checks = {"failures": []}
    with METER.span("verification/e1_independent", "e1_independent_checks"):
        try:
            b_dec = json.loads((e1_attempt / "candidate" / "decision.json").read_bytes())
            a_dec = json.loads((RUN / "cases" / "e1" / "path_a" / "candidate" /
                                "decision.json").read_bytes())
            neg_a = json.loads((RUN / "cases" / "e1" / "path_a" / "negative" /
                                "decision.json").read_bytes())
            ev = json.loads((e1_attempt / "evidence.json").read_bytes())
            entry = c1.entry or {}
            # Both frozen scoring paths must agree on the full pair observations.
            if not M.G.strict_equal(a_dec["pairs"], b_dec["pairs"]):
                e1_checks["failures"].append("path A and path B pair observations differ")
            for key in ("outcome", "direction", "usable_pairs", "incomplete_pairs",
                        "invalid_pairs", "noise_band_log_ratio", "threshold_log_ratio"):
                if a_dec.get(key) != b_dec.get(key):
                    e1_checks["failures"].append("path A/B %s differs" % key)
            if neg_a.get("outcome") != "no_change":
                e1_checks["failures"].append("path A negative control not no_change")
            if c1.entry is None:
                e1_checks["failures"].append("E1 produced no entry")
            else:
                for key in ("md1_outcome", "md1_direction", "pairs", "work_target",
                            "paired_verdict", "paired_ratio", "per_stream_floor_min"):
                    if key not in entry:
                        e1_checks["failures"].append("entry missing %s" % key)
                if entry.get("md1_outcome") != ev.get("md1", {}).get("outcome") or \
                        entry.get("md1_direction") != ev.get("md1", {}).get("direction"):
                    e1_checks["failures"].append("entry md1 != sealed md1")
                if entry.get("paired_verdict") != ev.get("paired", {}).get("verdict") or \
                        entry.get("paired_ratio") != ev.get("paired", {}).get("ratio"):
                    e1_checks["failures"].append("entry paired != sealed paired")
                if entry.get("pairs") != 10 or entry.get("work_target") != 1350:
                    e1_checks["failures"].append("entry pair/work target mismatch")
                if entry.get("order_balance") != {"AB": 5, "BA": 5}:
                    e1_checks["failures"].append("entry order_balance mismatch")
                if entry.get("cohort", {}).get("pairs_verified") != 10 or \
                        entry.get("cohort", {}).get("ranks") != [0, 1, 2]:
                    e1_checks["failures"].append("entry cohort summary mismatch")
                if not (isinstance(entry.get("paired_ratio"), float)
                        and math.isfinite(entry["paired_ratio"])
                        and entry["paired_ratio"] > 0):
                    e1_checks["failures"].append("non-finite paired ratio")

            if ev.get("pairs") != 10:
                e1_checks["failures"].append("sealed pairs != 10")
            if ev.get("work_target") != 1350:
                e1_checks["failures"].append("sealed work target != 1350")
            if ev.get("n_records") != 40:
                e1_checks["failures"].append("sealed n_records != 40 (2 streams x 10 pairs x 2 arms)")
            expected_counts = [[0, 27000, 27000, 12000], [1, 27000, 27000, 12000]]
            if ev.get("stream_counts") != expected_counts:
                e1_checks["failures"].append(
                    "stream_counts %r != expected %r" % (ev.get("stream_counts"),
                                                        expected_counts))
            dig_d = M.G.sha256_bytes(M.G.canonical(M.G.results_projection(b_dec["pairs"])))
            if dig_d != ev.get("results_digest"):
                e1_checks["failures"].append("decision results_digest != sealed")
            if len(ev.get("arm_digests", {})) != 20:
                e1_checks["failures"].append("arm_digests count != 20")

            # Pair/estimator/integer time arithmetic on every pair.
            span_ub = max(M.mc._arm_upper_bound({}),
                          M.mc._arm_upper_bound(dict(M.FAST)))
            gap = M.mc.DEFAULT_INTERRUPTION_NS
            min_floor = None
            pair1 = None
            for pair in b_dec["pairs"]:
                p = pair["pair"]
                want_order = "AB" if p % 2 == 0 else "BA"
                if pair["order"] != want_order:
                    e1_checks["failures"].append("pair %d order %s != %s"
                                                 % (p, pair["order"], want_order))
                if pair["status"] != "ok" or not all(pair["gates"].values()):
                    e1_checks["failures"].append("pair %d not ok/gates: %s"
                                                 % (p, pair["gates"]))
                ratio = pair["ratio"]
                if not (isinstance(ratio, float) and math.isfinite(ratio) and ratio > 0):
                    e1_checks["failures"].append("pair %d bad ratio %r" % (p, ratio))
                    continue
                if pair["log_ratio"] != math.log(ratio):
                    e1_checks["failures"].append("pair %d log_ratio mismatch" % p)
                base = pair["baseline"]
                cand = pair["candidate"]
                r_expected = cand["total_step_time_ns"] / base["total_step_time_ns"]
                if pair["r_step_time_ratio"] != r_expected:
                    e1_checks["failures"].append("pair %d r_step_time_ratio mismatch" % p)
                ratio_expected = (cand["commits_per_step"] /
                                  (base["commits_per_step"] * r_expected))
                if ratio != ratio_expected:
                    e1_checks["failures"].append("pair %d ratio recomputation mismatch" % p)
                expected_start = 2 * p * (span_ub + gap)
                first, second = (base, cand) if want_order == "AB" else (cand, base)
                for arm_name, arm_sum in (("baseline", base), ("candidate", cand)):
                    for field in ("min_event_ns", "max_event_ns", "total_step_time_ns",
                                  "declared_duration_ns"):
                        if type(arm_sum.get(field)) is not int:
                            e1_checks["failures"].append(
                                "pair %d %s %s not int" % (p, arm_name, field))
                    for srow in arm_sum.get("streams", []):
                        for field in ("active_start_ns", "active_end_ns"):
                            if type(srow.get(field)) is not int:
                                e1_checks["failures"].append(
                                    "pair %d %s stream %s %s not int"
                                    % (p, arm_name, srow.get("stream"), field))
                        roll = srow.get("rolling", {})
                        wf = roll.get("worst_10s_tokens")
                        if type(wf) is not int:
                            e1_checks["failures"].append(
                                "pair %d %s stream %s floor not int"
                                % (p, arm_name, srow.get("stream")))
                        elif min_floor is None or wf < min_floor:
                            min_floor = wf
                if first["min_event_ns"] != expected_start:
                    e1_checks["failures"].append(
                        "pair %d first placement %r != %r"
                        % (p, first["min_event_ns"], expected_start))
                if second["min_event_ns"] != first["declared_duration_ns"] + gap:
                    e1_checks["failures"].append(
                        "pair %d second placement mismatch" % p)
                if first["max_event_ns"] != first["declared_duration_ns"]:
                    e1_checks["failures"].append(
                        "pair %d first max != declared duration" % p)
                if second["min_event_ns"] - first["max_event_ns"] != gap:
                    e1_checks["failures"].append(
                        "pair %d observed gap %r != %r"
                        % (p, second["min_event_ns"] - first["max_event_ns"], gap))
                if pair["observed_interruption_ns"] != gap:
                    e1_checks["failures"].append("pair %d observed_interruption_ns != gap" % p)
                if p == 1:
                    pair1 = {
                        "order": pair["order"], "status": pair["status"],
                        "ratio": ratio, "observed_interruption_ns":
                            pair["observed_interruption_ns"],
                        "candidate_first_min_ns": cand["min_event_ns"],
                        "baseline_second_min_ns": base["min_event_ns"],
                        "candidate_max_ns": cand["max_event_ns"],
                        "baseline_min_ns": base["min_event_ns"],
                        "gates": dict(pair["gates"]),
                    }
            if min_floor is not None and c1.entry and \
                    c1.entry.get("per_stream_floor_min") != min_floor:
                e1_checks["failures"].append(
                    "entry per_stream_floor_min %r != decision min %r"
                    % (c1.entry.get("per_stream_floor_min"), min_floor))
            e1_checks["pair1_reversed"] = pair1
            if pair1 is None or pair1["order"] != "BA" or pair1["status"] != "ok":
                e1_checks["failures"].append("pair 1 legitimate BA control failed")
            else:
                if not (pair1["candidate_max_ns"] < pair1["baseline_min_ns"]):
                    e1_checks["failures"].append("pair 1 candidate did not run first")
                if pair1["baseline_min_ns"] - pair1["candidate_max_ns"] != gap:
                    e1_checks["failures"].append("pair 1 reversed gap mismatch")

            # Receipt binding and ledger checks.
            ctrl, att, dir_digest, ev_digest = M.attempt_identity(e1_attempt)
            re_ev_digest = M.sha((e1_attempt / "evidence.json").read_bytes())
            re_dir_digest = M.G.attempt_digest(e1_attempt).hex()
            if ev_digest != re_ev_digest or dir_digest != re_dir_digest:
                e1_checks["failures"].append("attempt_identity digest mismatch")
            raw_ledger = (RUN / "observer.jsonl").read_bytes()
            records, digests, ledger_errors = M.A.parse_ledger_bytes(raw_ledger)
            if ledger_errors:
                e1_checks["failures"].append("ledger invalid: %s" % ledger_errors)
            close_matches = [(i, r) for i, r in enumerate(records)
                             if r.get("kind") == "close" and r.get("attempt_id") == att]
            if len(close_matches) != 1:
                e1_checks["failures"].append("expected one close for E1 attempt, got %d"
                                             % len(close_matches))
            if c1.entry:
                if c1.entry.get("md4_attempt_dir_digest") != dir_digest:
                    e1_checks["failures"].append("entry attempt dir digest mismatch")
                if c1.entry.get("md4_evidence_digest") != ev_digest:
                    e1_checks["failures"].append("entry md4 evidence digest mismatch")
                if close_matches:
                    ci, cr = close_matches[0]
                    if c1.entry.get("observer_close_digest") != digests[ci]:
                        e1_checks["failures"].append("entry close digest mismatch")
                    receipt_dir_digest = M.A.digest_dir(e1_receipt).hex()
                    receipt_ev_digest = M.sha(
                        (e1_receipt / "evidence.json").read_bytes())
                    if c1.entry.get("observer_receipt_artifact_digest") != receipt_dir_digest:
                        e1_checks["failures"].append("entry receipt artifact digest mismatch")
                    if cr.get("artifact_digest") != receipt_dir_digest:
                        e1_checks["failures"].append("ledger close artifact digest mismatch")
                    if cr.get("evidence_digest") != receipt_ev_digest:
                        e1_checks["failures"].append("ledger close evidence digest mismatch")
            line_lens = [len(x) for x in raw_ledger.splitlines(keepends=True)]
            e1_checks["ledger_records"] = len(records)
            e1_checks["ledger_max_record_bytes"] = max(line_lens, default=0)
            e1_checks["observer_record_limit_bytes"] = M.A.MAX_RECORD_BYTES
            if e1_checks["ledger_max_record_bytes"] > M.A.MAX_RECORD_BYTES:
                e1_checks["failures"].append("ledger record over D239 bound")
            # Sealed md4 attempt chain: full 10-pair evidence plus 3-rank receipts.
            attempt_raw = (e1_attempt / "attempt.jsonl").read_bytes()
            attempt_lines = attempt_raw.splitlines(keepends=True)
            attempt_recs = [json.loads(x) for x in attempt_lines]
            labels = [r[0] for r in attempt_recs]
            rank_receipts = {
                "stage": [r[2] for r in attempt_recs if r[0] == "stage"],
                "ready": [r[2] for r in attempt_recs if r[0] == "ready"],
                "restored": [r[3] for r in attempt_recs if r[0] == "restored"],
                "readback": [r[3] for r in attempt_recs if r[0] == "readback"],
            }
            e1_checks["attempt_chain"] = {
                "records": len(attempt_recs),
                "labels": sorted(set(labels)),
                "rank_receipts": rank_receipts,
                "max_record_bytes": max((len(x) for x in attempt_lines), default=0),
                "record_limit_bytes": M.G.MAX_RECORD_BYTES,
                "evidence_bytes": len((e1_attempt / "evidence.json").read_bytes()),
            }
            if len(attempt_recs) != 23 or "close" not in labels or \
                    "attempt_interrupted" in labels:
                e1_checks["failures"].append("E1 sealed attempt chain shape mismatch")
            for k, v in rank_receipts.items():
                if v != [0, 1, 2]:
                    e1_checks["failures"].append("E1 rank receipts %s=%r" % (k, v))
            if e1_checks["attempt_chain"]["max_record_bytes"] > M.G.MAX_RECORD_BYTES:
                e1_checks["failures"].append("E1 attempt record over md4 bound")
            e1_checks["stream_counts"] = ev.get("stream_counts")
            e1_checks["paired"] = ev.get("paired")
            e1_checks["path_a_outcome"] = a_dec.get("outcome")
            e1_checks["path_b_outcome"] = b_dec.get("outcome")
            e1_checks["decision_identifiers"] = {
                "results_digest": ev.get("results_digest"),
                "arm_digests_count": len(ev.get("arm_digests", {})),
            }
        except Exception as exc:  # preserve any verification error as failure
            e1_checks["failures"].append("E1 independent check raised %r" % (exc,))
    E1_CHECKS.update(e1_checks)
    if e1_checks["failures"]:
        EXPECTATION_FAILURES.extend("E1 check: " + x for x in e1_checks["failures"][:12])

    # ---- E2/E3 interrupted + E4 recovery -------------------------------------
    c2 = M.Case("D271_E2_stop_mid_emission", "denied", "stop_after=candidate")
    e2 = run_interrupted_case(ctx, c2, RUN / "cases" / "e2", ledger,
                              stage="candidate", prefix_count=8,
                              run_id="d271-e2")
    cases.append(c2)
    c3 = M.Case("D271_E3_stop_after_sealing", "denied", "stop_after=sealed")
    run_interrupted_case(ctx, c3, RUN / "cases" / "e3", ledger,
                         stage="sealed", prefix_count=22, run_id="d271-e3")
    cases.append(c3)
    c4 = M.Case("D271_E4_recovery_new_epoch_fresh_histories", "eligible",
                "epoch 2 recovers E2 interruption; cohort scenario/repeat fresh")
    if e2 is None:
        c4.deny("recovery", "no interrupted predecessor was produced")
        check_case(c4)
    else:
        cut = bytes.fromhex(e2["previous_cut"])
        proof = M.G.proof_expected(ctx.a114, 1, cut, 2)
        run_eligible_case(ctx, c4, RUN / "cases" / "e4", ledger,
                          epoch=2, profile=dict(M.FAST), previous_cut=cut,
                          proof=proof, interrupted_dir=Path(e2["attempt_dir"]),
                          prerequisites=[e2["observer_interrupt_digest"]],
                          observer_cut=e2["observer_cut"], cohort_scenario=warm,
                          cohort_repeat=1, run_id="d271-e4")
    cases.append(c4)
    if e2 is not None:
        e4_ledger_max = 0
        try:
            lines = (RUN / "observer.jsonl").read_bytes().splitlines(keepends=True)
            e4_ledger_max = max((len(x) for x in lines), default=0)
        except Exception:
            pass
        EXTRA_RESULTS["e4_ledger"] = {
            "max_record_bytes": e4_ledger_max,
            "limit_bytes": M.A.MAX_RECORD_BYTES,
            "margin_bytes": M.A.MAX_RECORD_BYTES - e4_ledger_max,
        }
        if e4_ledger_max > M.A.MAX_RECORD_BYTES:
            EXPECTATION_FAILURES.append("E4 ledger record over D239 bound")
        try:
            e4_attempt = RUN / "cases" / "e4" / "attempt"
            e4_lines = (e4_attempt / "attempt.jsonl").read_bytes().splitlines(keepends=True)
            e4_recs = [json.loads(x) for x in e4_lines]
            e4_ranks = {
                "stage": [r[2] for r in e4_recs if r[0] == "stage"],
                "ready": [r[2] for r in e4_recs if r[0] == "ready"],
                "restored": [r[3] for r in e4_recs if r[0] == "restored"],
                "readback": [r[3] for r in e4_recs if r[0] == "readback"],
            }
            EXTRA_RESULTS["e4_attempt_chain"] = {
                "records": len(e4_recs),
                "recovery_proof_records": sum(
                    1 for r in e4_recs if r[0] in ("recover", "verify_base")),
                "rank_receipts": e4_ranks,
                "max_record_bytes": max((len(x) for x in e4_lines), default=0),
            }
            if e4_ranks["stage"] != [0, 1, 2] or e4_ranks["ready"] != [0, 1, 2] or \
                    e4_ranks["restored"] != [0, 1, 2] or \
                    e4_ranks["readback"] != [0, 1, 2]:
                EXPECTATION_FAILURES.append("E4 attempt rank receipts mismatch: %r" % e4_ranks)
        except Exception as exc:
            EXPECTATION_FAILURES.append("E4 attempt chain check raised %r" % (exc,))

    # ---- all MD7 mutations ---------------------------------------------------
    def mutation(name, note, **kw):
        case = M.Case("D271_" + name, "denied", note)
        run_eligible_case(ctx, case, RUN / "cases" / name.lower(), ledger,
                          run_id="d271-" + name.split("_")[0].lower(), **kw)
        cases.append(case)
        return case

    mutation("M1_rank_order", "cohort rank ids swapped at one ordinal",
             profile=dict(M.FAST), cohort_scenario=cold,
             cohort_mutator=M.mut_rank_order)
    mutation("M2_missing_receipt", "observer open without a terminal close",
             profile=dict(M.FAST), cohort_scenario=cold, request_close=False)
    mutation("M3_relabelled_histories", "shared history across arms",
             profile=dict(M.FAST, violation="shared_history"),
             cohort_scenario=cold)
    mutation("M4_cache_restore", "restore failed on the warm attach",
             profile=dict(M.FAST, violation="restore_failed"),
             cohort_scenario=cold)
    mutation("M5_first_visible", "first visible answer dropped on one stream",
             profile=dict(M.FAST), cohort_scenario=cold,
             mutations={0: [{"op": "drop_kind", "arm": "candidate", "stream": 0,
                             "kind": "first_visible_answer"}]})
    mutation("M6_missing_cold_completion", "no completion event",
             profile=dict(M.FAST, violation="no_completion"),
             cohort_scenario=cold)
    mutation("M7_censored_stall", "censored delivery observation",
             profile=dict(M.FAST, violation="censored"), cohort_scenario=cold)
    mutation("M7b_stall_no_masking", "one stream stalls while arm is faster",
             profile=dict(M.FAST, violation="stall"), cohort_scenario=cold)
    if c1.entry is not None:
        mutation("M8_replayed_receipt",
                 "fresh attempt replays E1 observer identity",
                 profile=dict(M.FAST), cohort_scenario=cold,
                 identity_override=M.attempt_identity(e1_attempt)[:2])
        mutation("M9_stale_readiness", "ready receipt rewritten to stale key",
                 profile=dict(M.FAST), cohort_scenario=cold,
                 journal_mutator=M.mut_stale_readiness)
        mutation("F1_flip_profile_vs_recipe",
                 "sealed candidate_profile edited away from recipe (a146 flip)",
                 profile=dict(M.FAST), cohort_scenario=cold,
                 sealed_mutator=M.mut_flip)
    else:
        for name in ("M8_replayed_receipt", "M9_stale_readiness",
                     "F1_flip_profile_vs_recipe"):
            case = M.Case("D271_" + name, "denied",
                          "not run: clean case produced no entry")
            case.deny("prerequisite", "clean case produced no entry to mutate")
            cases.append(case)
            check_case(case)

    # ---- Extra D271 controls -------------------------------------------------
    # P1: legitimate reversed (BA) pair + reversed cohort-arm order.
    with METER.span("verification/reversed_pair", "p1_reversed_pair"):
        base_arm = M.FX.build_arm("baseline", cold, repeat=0)
        cand_arm = M.FX.build_arm("candidate", cold, repeat=0)
        fwd = M.C6.compare(base_arm, cand_arm, mode="greedy")
        rev = M.C6.compare(cand_arm, base_arm, mode="greedy")
        div = M.FX.apply_divergence(M.FX.clone_arm(cand_arm), 165)
        rev_div = M.C6.compare(div, base_arm, mode="greedy")
        p1 = {
            "e1_pair1": e1_checks.get("pair1_reversed"),
            "cohort_forward_status": fwd["status"],
            "cohort_reversed_status": rev["status"],
            "cohort_reversed_divergence": {
                "status": rev_div["status"], "ordinal": rev_div["ordinal"],
                "rank": rev_div["rank"],
                "field": rev_div["first_observed_differing_field"],
            },
        }
        if not (fwd["status"] == "NO_DIVERGENCE" and
                rev["status"] == "NO_DIVERGENCE" and
                rev_div["status"] == "FIRST_DIVERGENCE" and
                rev_div["ordinal"] == 165):
            EXPECTATION_FAILURES.append("P1 reversed pair control failed: %r" % (p1,))
        EXTRA_RESULTS["P1_legitimately_reversed_pair"] = p1

    # M10: one rank replay across two arms.
    global_note = "rank record from baseline replayed into candidate"
    with METER.span("scoring/m10_rank_replay", "m10_rank_replay"):
        mb = M.FX.build_arm("baseline", cold, repeat=0)
        mc_arm = M.FX.build_arm("candidate", cold, repeat=0)
        cand_mut = M.FX.clone_arm(mc_arm)
        src = next(r for r in mb["records"] if r["ordinal"] == 50 and r["rank"] == 1)
        for idx, rec in enumerate(cand_mut["records"]):
            if rec["ordinal"] == 50 and rec["rank"] == 1:
                cand_mut["records"][idx] = M.FX.clone_record(src)
                break
        ctrl_m10 = M.C6.compare(mb, M.FX.clone_arm(mc_arm), mode="greedy")
        verdict_m10 = M.C6.compare(mb, cand_mut, mode="greedy")
        (RUN / "cases" / "m10_mutated_candidate.json").write_text(
            json.dumps(cand_mut, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8")
        m10 = {
            "control_status": ctrl_m10["status"],
            "status": verdict_m10["status"],
            "rejection": verdict_m10["rejection"],
            "problems": verdict_m10["problems"][:4],
            "mutated_artifact": "out/run/cases/m10_mutated_candidate.json",
            "note": global_note,
        }
        if verdict_m10["status"] != "REJECTED" or verdict_m10["rejection"] != "MIXED_ARMS":
            EXPECTATION_FAILURES.append("M10 rank replay across arms not rejected MIXED_ARMS: %r"
                                        % (m10,))
        EXTRA_RESULTS["M10_rank_replay_across_arms"] = m10

    # M11: one attempt replay across two arms (md4 arm check + MD7 receipt arm).
    with METER.span("verification/m11_attempt_replay", "m11_attempt_replay"):
        m11 = {}
        try:
            M.G.replay(ctx, e1_attempt, expect_epoch=1, expect_arm="c13")
            m11["md4_replay_other_arm"] = {"rejected": False}
            EXPECTATION_FAILURES.append("M11 md4 replay accepted y12 attempt as c13")
        except M.G.Invalid as exc:
            m11["md4_replay_other_arm"] = {
                "rejected": True, "gates": list(exc.gates),
                "detail": "; ".join("%s: %s" % x for x in exc.failures[:3]),
            }
            if "recipe_binding" not in exc.gates:
                EXPECTATION_FAILURES.append("M11 md4 arm replay rejected without recipe_binding")
        ctrl, att, _, _ = M.attempt_identity(e1_attempt)
        swap_ledger = M.F.ObserverLedger(RUN / "cases" / "m11_arm_swap_ledger.jsonl")
        meta_swap = M.F.make_metadata(ctrl, att, arm="c13", epoch=1)
        dummy_case = M.Case("D271_M11_receipt_arm_swap", "denied",
                            "same md4 attempt identity, receipt arm y12 -> c13")
        receipt_swap = RUN / "cases" / "m11_receipt_c13"
        try:
            M.receipt_and_close(swap_ledger, dummy_case, meta_swap, receipt_swap)
            res_swap = M.evaluate_receipt(dummy_case, receipt_swap, swap_ledger, meta_swap)
        except Exception as exc:
            res_swap = {"eligible": False, "reasons": ["raised %r" % (exc,)]}
        ev_arm = json.loads((e1_attempt / "evidence.json").read_bytes()).get("arm")
        m11["sealed_md4_arm"] = ev_arm
        m11["receipt_arm"] = "c13"
        m11["receipt_swap_result"] = {
            "eligible": bool(res_swap.get("eligible")),
            "reasons": res_swap.get("reasons", []),
            "close_digest": res_swap.get("close_digest"),
        }
        m11["receipt_swap_artifact"] = "out/run/cases/m11_receipt_c13"
        if res_swap.get("eligible"):
            # Preserve as an unhandled disagreement: receipt arm is not bound to md4 arm.
            m11["disposition"] = "UNHANDLED_RECEIPT_ARM_DISAGREEMENT"
            EXPECTATION_FAILURES.append(
                "M11 receipt arm swap accepted: receipt arm c13 for sealed md4 arm %r" % ev_arm)
        else:
            m11["disposition"] = "REJECTED"
        EXTRA_RESULTS["M11_attempt_replay_across_arms"] = m11

    # P2: partial replays of the sealed attempt (truncated evidence, missing close line).
    with METER.span("verification/p2_partial_replay", "p2_partial_replay"):
        p2 = {}
        original_digest = M.G.attempt_digest(e1_attempt).hex()
        for label, mutate in (
            ("p2a_truncated_evidence", lambda d: (
                (d / "evidence.json").write_bytes(
                    (d / "evidence.json").read_bytes()[:128]))),
            ("p2b_missing_close_record", lambda d: (
                lambda lines: (d / "attempt.jsonl").write_bytes(
                    b"".join(lines[:-1])))((d / "attempt.jsonl").read_bytes().splitlines(
                        keepends=True))),
        ):
            dest = RUN / "cases" / label
            shutil.rmtree(dest, ignore_errors=True)
            shutil.copytree(e1_attempt, dest)
            mutate(dest)
            try:
                M.G.replay(ctx, dest, expect_epoch=1, expect_arm=M.ARM)
                p2[label] = {"rejected": False, "artifact": "out/run/cases/" + label}
                EXPECTATION_FAILURES.append("P2 partial replay accepted: " + label)
            except M.G.Invalid as exc:
                p2[label] = {
                    "rejected": True,
                    "gates": list(exc.gates),
                    "detail": "; ".join("%s: %s" % x for x in exc.failures[:3]),
                    "artifact": "out/run/cases/" + label,
                }
        p2["original_e1_attempt_digest_unchanged"] = (
            M.G.attempt_digest(e1_attempt).hex() == original_digest)
        if not p2["original_e1_attempt_digest_unchanged"]:
            EXPECTATION_FAILURES.append("P2 mutated the sealed E1 attempt")
        EXTRA_RESULTS["P2_partial_replay"] = p2

    # ---- Limit probes: 8 streams / sustained lengths -------------------------
    def profile_probe(name, profile, note):
        global CURRENT_CASE
        CURRENT_CASE = name
        before = snapshot()
        probs = M.G.profile_problems(profile)
        try:
            M.fx._check_profile(profile)
            fx_ok, fx_err = True, None
        except Exception as exc:
            fx_ok, fx_err = False, repr(exc)
        case = M.Case("D271_" + name, "denied", note)
        M.run_eligible(ctx, case, RUN / "limits" / name, profile=profile,
                       cohort_scenario=cold, ledger=ledger,
                       run_id="d271-" + name.lower())
        after = snapshot()
        CASE_METRICS[case.name] = summarize(before, after)
        check_case(case)
        denial = case.first_missing() or {}
        detail = denial.get("detail", "")
        result = {
            "profile": profile,
            "profile_problems": probs,
            "fx_profile_accepts": fx_ok, "fx_error": fx_err,
            "denied": not case.eligible,
            "first_gate": denial.get("gate"),
            "detail": detail,
            "expected_gate_present": "matched_work" in detail,
        }
        if probs:
            EXPECTATION_FAILURES.append("%s profile was rejected by schema: %r"
                                        % (name, probs))
        if case.eligible or "matched_work" not in detail:
            EXPECTATION_FAILURES.append("%s did not fail at matched_work: %r"
                                        % (name, denial))
        cases.append(case)
        return result

    limits = {}
    limits["8_streams"] = profile_probe(
        "L1_profile_8_streams", dict(M.FAST, streams=8),
        "full 8-stream profile (schema-bounded) through MD7/MD4")
    limits["steps_4096"] = profile_probe(
        "L2_profile_steps_4096", dict(M.FAST, steps=4096),
        "sustained MAX_STEPS=4096 profile through MD7/MD4")
    limits["steps_608"] = profile_probe(
        "L3_profile_steps_608", dict(M.FAST, steps=608),
        "smallest >600 steps multiple of default cycle (608) through MD7/MD4")
    limits["streams_3"] = profile_probe(
        "L4_profile_streams_3", dict(M.FAST, streams=3),
        "smallest non-default stream count (3) through MD7/MD4")

    # Static check of retained history dimension.
    hist_profile = dict(M.FAST, history_tokens=409600)
    hist_probs = M.G.profile_problems(hist_profile)
    hist_work_ok = (M.G.declared_work(M.G.merged_profile(hist_profile))
                    == M.G.declared_work(M.G.merged_profile({})))
    limits["history_409600_static"] = {
        "profile": hist_profile,
        "profile_problems": hist_probs,
        "declared_work_unchanged": hist_work_ok,
        "matched_work": M.G.matched_work(hist_profile),
        "primary_history_tokens_required": M.mc.PRIMARY_HISTORY_TOKENS,
    }

    # Bounded generator probe and exact capacity arithmetic.
    gen_profile = {"base_period_ns": 18_000_000, "streams": 8, "steps": 8}
    gen_arm = M.fx.make_arm("probe", "0" * 64, 0, "baseline", 1, 12345, gen_profile)
    gen_events = len(gen_arm["events"])
    gen_tokens = sum(e["tokens"] for e in gen_arm["events"]
                     if e["kind"] == "client_receipt")
    cyc = tuple(M.fx.DEFAULT_CYCLE)
    max_tokens_per_stream = (M.fx.MAX_STEPS // len(cyc)) * sum(cyc)
    needed_steps_primary = ((M.mc.PRIMARY_HISTORY_TOKENS + sum(cyc) - 1) // sum(cyc)) * len(cyc)
    per_step_events = 7 * M.fx.MAX_STEPS + (M.fx.MAX_STEPS // len(cyc)) * sum(cyc)
    max_events_8streams = 8 * 10 + 8 * per_step_events
    limits["bounded_generator"] = {
        "probe_profile": gen_profile,
        "probe_events": gen_events,
        "probe_expected_events": 8 * 10 + 8 * (8 * 7 + 18),
        "probe_client_tokens": gen_tokens,
        "all_time_ns_int": all(type(e["time_ns"]) is int for e in gen_arm["events"]),
        "max_streams": M.fx.MAX_STREAMS,
        "max_steps": M.fx.MAX_STEPS,
        "max_events": M.fx.MAX_EVENTS,
        "max_tokens_per_stream_at_max_steps": max_tokens_per_stream,
        "primary_history_required": M.mc.PRIMARY_HISTORY_TOKENS,
        "needed_steps_for_primary": needed_steps_primary,
        "max_events_8streams_at_max_steps": max_events_8streams,
        "full_8stream_materialized": False,
        "reason": "MD4 declared_work rejects streams=8 and steps!=600 before build",
    }
    if gen_events != limits["bounded_generator"]["probe_expected_events"]:
        EXPECTATION_FAILURES.append("bounded generator event count mismatch")

    # Path-A one-pair response to the same 8-stream profile (status comparison).
    with METER.span("scoring/path_a_8stream_pair", "md1_evaluate_pair_8stream"):
        pair8 = M.mc.evaluate_pair(ctx.manifest, ctx.rules, M.ARM, 0,
                                   dict(M.FAST, streams=8),
                                   M.mc.DEFAULT_INTERRUPTION_NS, negative=False)
        limits["path_a_8stream_pair"] = {
            "status": pair8["status"],
            "gates": pair8["gates"],
            "observed_interruption_ns": pair8["observed_interruption_ns"],
            "note": "path A accepts schema/profile and returns a pair verdict; "
                    "path B raises matched_work before build",
        }

    # Integer-ns arithmetic at >2**53 ns and D235 exact floor cross-check.
    with METER.span("scoring/integer_time_large_ns", "large_ns_probe"):
        big_profile = {"base_period_ns": 10 ** 12}
        big_probs = M.G.profile_problems(big_profile)
        built = M.mc.build_pair(ctx.manifest, ctx.rules, M.ARM, 9, big_profile,
                                M.mc.DEFAULT_INTERRUPTION_NS, negative=False)
        base_big = M.mc.analyse_arm(built["base"],
                                    ctx.manifest["original"]["tree_sha256"], ctx.rules)
        cand_big = M.mc.analyse_arm(built["cand"],
                                    ctx.manifest["arms"][M.ARM]["candidate_tree_sha256"],
                                    ctx.rules)
        res_big = M.mc.pair_result(9, built["order"], base_big, cand_big,
                                   M.mc.DEFAULT_INTERRUPTION_NS)
        span_big = max(M.mc._arm_upper_bound({}), M.mc._arm_upper_bound(big_profile))
        expected_start_big = 2 * 9 * (span_big + M.mc.DEFAULT_INTERRUPTION_NS)
        first_big, second_big = built["first"], built["second"]
        first_min = min(e["time_ns"] for e in first_big["events"])
        second_min = min(e["time_ns"] for e in second_big["events"])
        first_max = max(e["time_ns"] for e in first_big["events"])
        # D235 exact floor on the huge-period candidate stream 0.
        ticks_big = []
        for e in built["cand"]["events"]:
            if e["stream"] == 0 and e["kind"] == "client_receipt":
                ticks_big.extend([e["time_ns"]] * int(e["tokens"]))
        ft = min(e["time_ns"] for e in built["cand"]["events"]
                 if e["stream"] == 0 and e["kind"] == "first_engine_token")
        ct = [e["time_ns"] for e in built["cand"]["events"]
              if e["stream"] == 0 and e["kind"] == "completion"][0]
        oracle_floor_big, oracle_start_big = D235.exact_window_floor(ticks_big, ft, ct)
        ctrl_floor_big = cand_big["streams"][0]["rolling"].get("worst_10s_tokens")
        largest_event_ns = max(max(e["time_ns"] for e in built["base"]["events"]),
                               max(e["time_ns"] for e in built["cand"]["events"]))
        t1 = {
            "profile": big_profile, "profile_problems": big_probs,
            "pair_order": built["order"],
            "expected_start_ns": expected_start_big,
            "first_min_ns": first_min,
            "second_min_ns": second_min,
            "first_max_ns": first_max,
            "expected_second_min_ns": first_big["declared"]["duration_ns"]
                                      + M.mc.DEFAULT_INTERRUPTION_NS,
            "observed_interruption_ns": res_big["observed_interruption_ns"],
            "largest_event_ns": largest_event_ns,
            "exceeds_2p53": largest_event_ns > 2 ** 53,
            "all_times_int": (all(type(e["time_ns"]) is int for e in built["base"]["events"])
                              and all(type(e["time_ns"]) is int
                                      for e in built["cand"]["events"])),
            "cand_status": cand_big["status"],
            "cand_floor_frozen": ctrl_floor_big,
            "cand_floor_d235": oracle_floor_big,
            "cand_floor_match": ctrl_floor_big == oracle_floor_big,
            "cand_span_ns": ct - ft,
        }
        if not (t1["profile_problems"] == [] and t1["all_times_int"]
                and t1["first_min_ns"] == expected_start_big
                and t1["second_min_ns"] == t1["expected_second_min_ns"]
                and t1["observed_interruption_ns"] == M.mc.DEFAULT_INTERRUPTION_NS
                and t1["largest_event_ns"] > 2 ** 53
                and t1["cand_floor_match"]):
            EXPECTATION_FAILURES.append("T1 integer-time arithmetic probe failed: %r" % (t1,))
        EXTRA_RESULTS["T1_integer_time_large_ns"] = t1

    # ---- Observer-only peak memory, measured in its own standalone process ----
    obs_metrics_path = OUT / "observer_only" / "metrics.json"
    if not obs_metrics_path.is_file():
        obs_dir = RUN / "observer_only"
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["TMPDIR"] = str(TMP)
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                        "--observer-only", str(obs_dir)], check=True, env=env)
        obs_metrics_path = obs_dir / "metrics.json"
    obs_metrics = json.loads(obs_metrics_path.read_bytes())
    if not obs_metrics.get("eligible"):
        EXPECTATION_FAILURES.append("observer-only benchmark receipt not eligible")

    # ---- Aggregate metrics ---------------------------------------------------
    final_snap = snapshot()
    total_metrics = summarize({"exclusive_ns": {}, "bytes_read": {}, "calls": {}},
                              final_snap)
    total_metrics["setup"] = SETUP_METRICS
    total_metrics["cases"] = CASE_METRICS
    total_metrics["floor_checks"] = FLOOR_CHECKS
    total_metrics["peak_rss"] = {
        "rss_start_kib": RUN_RSS_START,
        "rss_after_import_kib": rss_after_import,
        "rss_after_setup_kib": rss_after_setup,
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "observer_only": obs_metrics,
        "ram_budget_mib_assumed": 450,
    }
    total_metrics["budget_checks"] = {
        "process_peak_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "under_450_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss <= 450 * 1024,
    }
    if not total_metrics["budget_checks"]["under_450_mib"]:
        EXPECTATION_FAILURES.append("process peak RSS above 450 MiB")
    # persistent scratch size under work/d271/out
    scratch_bytes = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    total_metrics["scratch_bytes"] = scratch_bytes
    total_metrics["scratch_under_256_mib"] = scratch_bytes <= 256 * 1024 * 1024
    if not total_metrics["scratch_under_256_mib"]:
        EXPECTATION_FAILURES.append("scratch exceeds 256 MiB")

    records = [c.record() for c in cases]
    summary_obj = {
        "assignment": "D271",
        "inputs_verified": True,
        "pin_check": PIN_CHECK,
        "expectation_failures": EXPECTATION_FAILURES,
        "extra_results": EXTRA_RESULTS,
        "limits": limits,
        "e1_checks": E1_CHECKS,
        "cases": records,
    }
    (OUT / "cases.json").write_text(
        json.dumps(summary_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (OUT / "metrics.json").write_text(
        json.dumps(total_metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = []
    lines.append("D271 comparison-limit exercise")
    lines.append("cases=%d expectation_failures=%s"
                 % (len(records), EXPECTATION_FAILURES or "none"))
    lines.append("total_scoring_s=%.6f total_observation_s=%.6f total_bytes_read_scoring=%d "
                 "total_bytes_read_observation=%d"
                 % (total_metrics["scoring_s"], total_metrics["observation_s"],
                    total_metrics["scoring_bytes_read"],
                    total_metrics["observation_bytes_read"]))
    lines.append("peak_rss_kib=%d observer_only_peak_rss_kib=%d scratch_bytes=%d"
                 % (total_metrics["peak_rss"]["process_peak_rss_kib"],
                    obs_metrics.get("peak_rss_kib", -1), scratch_bytes))
    for c in records:
        fm = c["first_missing_event"]
        lines.append("%-50s expect=%-8s eligible=%-5s first=%s"
                     % (c["case"], c["expect"], c["eligible"],
                        ("%s: %s" % (fm["gate"], fm["detail"][:90])) if fm else "-"))
    lines.append("limit_8_streams=%s" % json.dumps(limits["8_streams"], sort_keys=True))
    lines.append("limit_steps_4096=%s" % json.dumps(limits["steps_4096"], sort_keys=True))
    lines.append("limit_generator=%s" % json.dumps(limits["bounded_generator"], sort_keys=True))
    lines.append("M11_receipt_arm_swap=%s"
                 % json.dumps(EXTRA_RESULTS["M11_attempt_replay_across_arms"],
                              sort_keys=True))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 1 if EXPECTATION_FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
