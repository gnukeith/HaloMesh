"""Mutation and sensitivity checks: every guard must turn red when it is removed.

A control suite that cannot fail proves nothing. Each row below disables one guard,
re-runs the case it protects, and requires the protected verdict to disappear.
"""
from __future__ import annotations

import copy

import f1_compare
import f1_intake

INTAKE_CODES = ("MISSING_DATA", "MISSING_STATE_CONTROL", "ORDINAL_GAP", "DUPLICATE_COMMIT",
                "COUNT_MISMATCH", "RECORDER_INCONSISTENT")


def _case(name):
    import f1_replay
    for c in f1_replay.cases():
        if c["name"] == name:
            return c
    raise KeyError(name)


def _verdict(name):
    c = _case(name)
    return f1_compare.compare(c["a"], c["b"], mode=c["a"]["mode"])


def _row(name, guard, observed, ok):
    return {"name": name, "expected": {"guard_removed": True, "guard": guard},
            "actual": {"observed": observed}, "pass": bool(ok)}


def _run(name):
    try:
        v = _verdict(name)
    except Exception as exc:  # a removed guard may leave an unhandled path
        return "EXCEPTION:" + type(exc).__name__
    return v["rejection"] or v["status"]


def mutant_shift_detection_off():
    original = f1_compare._shift_candidates
    f1_compare._shift_candidates = lambda *a, **k: []
    try:
        observed = _run("off_by_one_base")
    finally:
        f1_compare._shift_candidates = original
    return _row("mutant_shift_detection_off", "OFF_BY_ONE", observed,
                observed != "OFF_BY_ONE")


def mutant_state_control_off():
    original = f1_compare._state_mismatch
    f1_compare._state_mismatch = lambda a, b: None
    try:
        observed = _run("state_control_mismatch_cold_vs_cached")
    finally:
        f1_compare._state_mismatch = original
    return _row("mutant_state_control_off", "STATE_CONTROL_MISMATCH", observed,
                observed != "STATE_CONTROL_MISMATCH")


def mutant_intake_checks_off():
    original = f1_compare.check_arm

    def patched(arm):
        problems, view = original(arm)
        return [p for p in problems if p["code"] not in INTAKE_CODES], view

    rows = []
    f1_compare.check_arm = patched
    try:
        for name, guard in (("missing_state_control", "MISSING_STATE_CONTROL"),
                            ("missing_target_token", "MISSING_DATA"),
                            ("ordinal_gap", "ORDINAL_GAP"),
                            ("duplicate_commit", "DUPLICATE_COMMIT"),
                            ("recorder_inconsistent", "RECORDER_INCONSISTENT")):
            observed = _run(name)
            rows.append(_row("mutant_intake_off:" + name, guard, observed,
                             observed != guard))
    finally:
        f1_compare.check_arm = original
    return rows


def guard_causal_vocabulary():
    try:
        f1_compare.assert_no_causal_claim("the difference was caused by a shifted label")
    except AssertionError:
        return _row("guard_causal_vocabulary", "AssertionError", "AssertionError", True)
    return _row("guard_causal_vocabulary", "AssertionError", "accepted", False)


def sensitivity_prior_field():
    """Repair only the prior digests of a different-prefix pair.

    The prior-identity guard must stop firing and the independent state control must
    fire instead, which shows the two guards read different fields.
    """
    c = _case("different_prefix")
    a, b = c["a"], copy.deepcopy(c["b"])
    b["prompt_digest"] = a["prompt_digest"]
    targets = {r["ordinal"]: r for r in b["events"] if r["kind"] == "target_commit"}
    digest = a["prompt_digest"]
    for o in sorted(targets):
        targets[o]["prior_digest"] = digest
        digest = f1_intake.chain_step(digest, targets[o]["token_id"])
    for r in b["events"]:
        if r["kind"] in ("callback", "client_receipt"):
            r["prior_digest"] = targets[r["ordinal"]]["prior_digest"]
    v = f1_compare.compare(a, b, mode=a["mode"])
    observed = v["rejection"] or v["status"]
    return _row("sensitivity_prior_field", "STATE_CONTROL_MISMATCH", observed,
                observed == "STATE_CONTROL_MISMATCH")


def run_all():
    rows = [mutant_shift_detection_off(), mutant_state_control_off(),
            guard_causal_vocabulary(), sensitivity_prior_field()]
    rows.extend(mutant_intake_checks_off())
    return rows
