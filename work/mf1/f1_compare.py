"""Exact paired comparison interface for the F1 first-divergence question.

Development-only. The verdict vocabulary is closed and contains no cause field: this
interface reports what was compared and what was observed, and nothing about why.

Rejection codes: SCHEMA_INVALID, MISSING_DATA, MISSING_STATE_CONTROL, ORDINAL_GAP,
DUPLICATE_COMMIT, COUNT_MISMATCH, RECORDER_INCONSISTENT, IDENTITY_MISMATCH,
PROVENANCE_MISMATCH, MODE_CONTROL_MISMATCH, STATE_CONTROL_MISMATCH, OFF_BY_ONE,
DIFFERENT_PREFIX.
"""
from __future__ import annotations

import json

from f1_intake import (SCHEMA_VERSION, STATE_EQUAL_FIELDS, check_arm, chain_step)

REJECT_PRIORITY = ("SCHEMA_INVALID", "MISSING_STATE_CONTROL", "MISSING_DATA", "ORDINAL_GAP",
                   "DUPLICATE_COMMIT", "COUNT_MISMATCH", "RECORDER_INCONSISTENT",
                   "IDENTITY_MISMATCH", "PROVENANCE_MISMATCH", "MODE_CONTROL_MISMATCH",
                   "STATE_CONTROL_MISMATCH", "OFF_BY_ONE", "DIFFERENT_PREFIX")

DELIVERY_COMPARE_FIELDS = ("token_id", "flags", "count")
CALLBACK_COMPARE_FIELDS = ("token_id", "flags", "count")

BANNED_CAUSAL = ("caused by", "because", "due to", "root cause", "explains", "explanation",
                 "reason for", "blame", "fault", "responsible for", "originates",
                 "stems from", "leads to", "result of", "attributable to")


def assert_no_causal_claim(text):
    low = text.lower()
    for phrase in BANNED_CAUSAL:
        if phrase in low:
            raise AssertionError("causal vocabulary in emitted text: " + phrase)


def pair_span_ns(rec_a, rec_b):
    """Elapsed time between two records, or None when their clock domains differ.

    Clocks are never subtracted across domains; a cross-arm pair always returns None.
    """
    if rec_a["domain"] != rec_b["domain"]:
        return None
    return rec_b["time_ns"] - rec_a["time_ns"]


def _first_code(problems):
    codes = {p["code"] for p in problems}
    for c in REJECT_PRIORITY:
        if c in codes:
            return c
    return "SCHEMA_INVALID"


def _problem_summary(problems):
    """Distinct (code, kind, field) triples across every problem, so a truncated
    problem list can never hide a distinct missing field."""
    seen, out = set(), []
    for p in problems:
        key = (p.get("code"), p.get("kind"), p.get("field"))
        if key in seen:
            continue
        seen.add(key)
        out.append({"code": p.get("code"), "kind": p.get("kind"), "field": p.get("field")})
    return out


def _verdict(status, *, arms, mode, rejection=None, problems=(), ordinal=None, stage=None,
             stages_differing=(), compared=None, prior_identity=None, unknowns=(),
             notes=(), compared_ordinals=0, provenance=None, extra=None):
    v = {
        "schema": SCHEMA_VERSION,
        "status": status,
        "rejection": rejection,
        "mode": mode,
        "arms": list(arms),
        "provenance": provenance,
        "compared_ordinals": compared_ordinals,
        "ordinal": ordinal,
        "stage": stage,
        "stages_differing": list(stages_differing),
        "compared": compared,
        "prior_identity": prior_identity,
        "problem_count": len(problems),
        "problem_classes": _problem_summary(problems),
        "problems": list(problems)[:20],
        "unknowns": list(unknowns),
        "notes": list(notes),
        "establishes_cause": False,
    }
    if extra:
        v.update(extra)
    assert_no_causal_claim(json.dumps(v, sort_keys=True))
    return v


def _reject(code, problems, *, arms, mode, provenance=None, notes=(), extra=None,
            compared_ordinals=0):
    return _verdict("REJECTED", arms=arms, mode=mode, rejection=code, problems=problems,
                    provenance=provenance, notes=notes, extra=extra,
                    compared_ordinals=compared_ordinals)


def _shift_candidates(va, vb, k, window, confirm):
    """Offsets s where arm B at ordinal j carries arm A's prior identity at j+s."""
    da, db = va["target"], vb["target"]
    cands = []
    for s in range(-window, window + 1):
        if s == 0:
            continue
        hits = total = 0
        for j in range(k, k + confirm):
            a, b = da.get(j + s), db.get(j)
            if a is None or b is None:
                continue
            total += 1
            if a["prior_digest"] != b["prior_digest"]:
                hits = -1
                break
            hits += 1
        if hits >= 2 and hits == total:
            cands.append(s)
    return cands


def _state_mismatch(ra, rb):
    for f in STATE_EQUAL_FIELDS:
        if ra["state_in"][f] != rb["state_in"][f]:
            return f
    return None


def _decision_view(recs):
    out = {}
    for kind, r in sorted(recs.items()):
        out[kind] = dict(r.get("counts", {}))
    return out


def compare(arm_a, arm_b, *, mode="greedy", upto=None, shift_window=8, confirm=3):
    """Compare two arms on an identical prior prefix and classify the first difference.

    Returns a verdict dict. The verdict never names a cause; it names the stage at
    which the first difference is observed, or the control that failed.
    """
    arms = [arm_a.get("arm") if isinstance(arm_a, dict) else None,
            arm_b.get("arm") if isinstance(arm_b, dict) else None]
    prov = arm_a.get("provenance") if isinstance(arm_a, dict) else None
    pa, va = check_arm(arm_a)
    pb, vb = check_arm(arm_b)
    problems = pa + pb
    if problems:
        return _reject(_first_code(problems), problems, arms=arms, mode=mode, provenance=prov)
    if upto is not None and (type(upto) is not int or upto < 0):
        return _reject("SCHEMA_INVALID", [{"code": "SCHEMA_INVALID", "field": "upto",
                                          "detail": "expected non-negative int"}],
                       arms=arms, mode=mode, provenance=prov)
    if arm_a["arm"] == arm_b["arm"]:
        return _reject("IDENTITY_MISMATCH", [{"code": "IDENTITY_MISMATCH", "field": "arm",
                                              "detail": "both arms carry the same name"}],
                       arms=arms, mode=mode, provenance=prov)
    for f in ("repeat", "request", "stream"):
        if arm_a[f] != arm_b[f]:
            return _reject("IDENTITY_MISMATCH", [{"code": "IDENTITY_MISMATCH", "field": f,
                                                  "detail": "link field differs between arms"}],
                           arms=arms, mode=mode, provenance=prov)
    if arm_a["provenance"] != arm_b["provenance"]:
        return _reject("PROVENANCE_MISMATCH", [{"code": "PROVENANCE_MISMATCH",
                                                "field": "provenance",
                                                "detail": "arms do not share one provenance"}],
                       arms=arms, mode=mode, provenance=prov)
    for arm in (arm_a, arm_b):
        if arm["mode"] != mode:
            return _reject("MODE_CONTROL_MISMATCH",
                           [{"code": "MODE_CONTROL_MISMATCH", "arm": arm["arm"], "field": "mode",
                             "detail": "arm mode differs from the requested mode"}],
                           arms=arms, mode=mode, provenance=prov)

    ords_a, ords_b = sorted(va["target"]), sorted(vb["target"])
    only_a = sorted(set(ords_a) - set(ords_b))
    only_b = sorted(set(ords_b) - set(ords_a))
    common = sorted(set(ords_a) & set(ords_b))
    if only_a or only_b:
        cands = _shift_candidates(va, vb, min(ords_a + ords_b), shift_window, confirm)
        if cands:
            return _reject("OFF_BY_ONE",
                           [{"code": "OFF_BY_ONE", "kind": "target_commit", "field": "ordinal",
                             "detail": "ordinal coverage aligns at offset %s" % cands}],
                           arms=arms, mode=mode, provenance=prov,
                           extra={"shift_candidates": cands})
        return _reject("MISSING_DATA",
                       [{"code": "MISSING_DATA", "kind": "target_commit", "field": "ordinal",
                         "detail": "ordinal coverage differs between arms"}],
                       arms=arms, mode=mode, provenance=prov,
                       extra={"ordinals_only_in_a": only_a[:8],
                              "ordinals_only_in_b": only_b[:8],
                              "ordinals_only_in_a_count": len(only_a),
                              "ordinals_only_in_b_count": len(only_b)})
    if upto is not None:
        common = [k for k in common if k <= upto]
    if not common:
        return _reject("MISSING_DATA",
                       [{"code": "MISSING_DATA", "kind": "target_commit", "field": "ordinal",
                         "detail": "no ordinal is present in both arms"}],
                       arms=arms, mode=mode, provenance=prov)

    for k in common:
        ta, tb = va["target"][k], vb["target"][k]
        done = common.index(k)

        if ta["prior_digest"] != tb["prior_digest"]:
            cands = _shift_candidates(va, vb, k, shift_window, confirm)
            if cands:
                return _reject("OFF_BY_ONE",
                               [{"code": "OFF_BY_ONE", "kind": "target_commit", "ordinal": k,
                                 "field": "ordinal",
                                 "detail": "prior identity aligns at offset %s" % cands}],
                               arms=arms, mode=mode, provenance=prov, compared_ordinals=done,
                               extra={"shift_candidates": cands})
            return _reject("DIFFERENT_PREFIX",
                           [{"code": "DIFFERENT_PREFIX", "kind": "target_commit", "ordinal": k,
                             "field": "prior_digest",
                             "detail": "prior identity differs and no offset aligns it"}],
                           arms=arms, mode=mode, provenance=prov, compared_ordinals=done,
                           extra={"first_prior_identity_difference": k})

        if ta["rank"] != tb["rank"]:
            return _reject("IDENTITY_MISMATCH",
                           [{"code": "IDENTITY_MISMATCH", "kind": "target_commit",
                             "ordinal": k, "field": "rank",
                             "detail": "link rank differs between arms"}],
                           arms=arms, mode=mode, provenance=prov, compared_ordinals=done)

        if ta["abs_pos"] != tb["abs_pos"]:
            return _reject("RECORDER_INCONSISTENT",
                           [{"code": "RECORDER_INCONSISTENT", "kind": "target_commit",
                             "ordinal": k, "field": "abs_pos",
                             "detail": "prior identity agrees but absolute position differs"}],
                           arms=arms, mode=mode, provenance=prov, compared_ordinals=done)

        for rec_a, rec_b, kind in ((ta, tb, "target_commit"),
                                   (va["callback"].get(k), vb["callback"].get(k), "callback"),
                                   (va["delivery"].get(k), vb["delivery"].get(k),
                                    "client_receipt")):
            if rec_a is None or rec_b is None:
                continue
            f = _state_mismatch(rec_a, rec_b)
            if f is not None:
                return _reject("STATE_CONTROL_MISMATCH",
                               [{"code": "STATE_CONTROL_MISMATCH", "kind": kind, "ordinal": k,
                                 "field": "state_in." + f,
                                 "detail": "state control differs between arms"}],
                               arms=arms, mode=mode, provenance=prov, compared_ordinals=done)

        if not (ta["logits_present"] and tb["logits_present"]):
            return _reject("MISSING_DATA",
                           [{"code": "MISSING_DATA", "kind": "target_commit", "ordinal": k,
                             "field": "logits_present",
                             "detail": "a target token was recorded without observed logits"}],
                           arms=arms, mode=mode, provenance=prov, compared_ordinals=done)

        if mode == "greedy":
            for rec in (ta, tb):
                if rec["sampling"]["temperature"] != 0:
                    return _reject("MODE_CONTROL_MISMATCH",
                                   [{"code": "MODE_CONTROL_MISMATCH", "kind": "target_commit",
                                     "ordinal": k, "field": "sampling.temperature",
                                     "detail": "greedy mode requires temperature 0"}],
                                   arms=arms, mode=mode, provenance=prov, compared_ordinals=done)
        elif mode == "sampled_seeded_replay":
            for rec in (ta, tb):
                if "rng" not in rec or any(f not in rec["rng"] for f in
                                           ("seed", "step_id", "seq_id", "emit_index")):
                    return _reject("MISSING_STATE_CONTROL",
                                   [{"code": "MISSING_STATE_CONTROL", "kind": "target_commit",
                                     "ordinal": k, "field": "rng",
                                     "detail": "seeded replay needs rng identity"}],
                                   arms=arms, mode=mode, provenance=prov, compared_ordinals=done)
            if ta["rng"] != tb["rng"]:
                return _reject("MODE_CONTROL_MISMATCH",
                               [{"code": "MODE_CONTROL_MISMATCH", "kind": "target_commit",
                                 "ordinal": k, "field": "rng",
                                 "detail": "rng identity differs between arms"}],
                               arms=arms, mode=mode, provenance=prov, compared_ordinals=done)
        else:
            for rec in (ta, tb):
                if "distribution" not in rec:
                    return _reject("MISSING_DATA",
                                   [{"code": "MISSING_DATA", "kind": "target_commit",
                                     "ordinal": k, "field": "distribution",
                                     "detail": "sampled-law comparison needs distribution evidence"}],
                                   arms=arms, mode=mode, provenance=prov, compared_ordinals=done)

        offer_a = bool(va["by_kind"].get("proposal_offer")) and any(
            r.get("ordinal") == k for r in va["by_kind"].get("proposal_offer", []))
        offer_b = bool(vb["by_kind"].get("proposal_offer")) and any(
            r.get("ordinal") == k for r in vb["by_kind"].get("proposal_offer", []))
        if offer_a != offer_b:
            return _reject("STATE_CONTROL_MISMATCH",
                           [{"code": "STATE_CONTROL_MISMATCH", "kind": "proposal_offer",
                             "ordinal": k, "field": "proposal_offer",
                             "detail": "proposal presence differs between arms"}],
                           arms=arms, mode=mode, provenance=prov, compared_ordinals=done)

        differing = []
        if ta["token_id"] != tb["token_id"]:
            differing.append("target")

        decision_applicable = offer_a and offer_b
        if decision_applicable:
            da, db = va["decision"].get(k, {}), vb["decision"].get(k, {})
            if "verification" not in da or "verification" not in db:
                return _reject("MISSING_DATA",
                               [{"code": "MISSING_DATA", "kind": "verification", "ordinal": k,
                                 "field": "counts",
                                 "detail": "a proposal was offered without a verification record"}],
                               arms=arms, mode=mode, provenance=prov, compared_ordinals=done)
            if _decision_view(da) != _decision_view(db):
                differing.append("decision")

        ca, cb = va["delivery"].get(k), vb["delivery"].get(k)
        cba, cbb = va["callback"].get(k), vb["callback"].get(k)
        if ca is None or cb is None or cba is None or cbb is None:
            return _reject("MISSING_DATA",
                           [{"code": "MISSING_DATA", "kind": "client_receipt", "ordinal": k,
                             "field": "token_id",
                             "detail": "delivery or callback record absent in one arm"}],
                           arms=arms, mode=mode, provenance=prov, compared_ordinals=done)
        if (any(ca[f] != cb[f] for f in DELIVERY_COMPARE_FIELDS)
                or any(cba[f] != cbb[f] for f in CALLBACK_COMPARE_FIELDS)):
            differing.append("delivery")

        if differing:
            compared = {
                "target": {"a": {f: ta[f] for f in ("token_id", "abs_pos", "prior_digest")},
                           "b": {f: tb[f] for f in ("token_id", "abs_pos", "prior_digest")}},
                "decision": {"applicable": decision_applicable,
                             "a": _decision_view(va["decision"].get(k, {})),
                             "b": _decision_view(vb["decision"].get(k, {}))},
                "delivery": {"a": {f: ca[f] for f in DELIVERY_COMPARE_FIELDS},
                             "b": {f: cb[f] for f in DELIVERY_COMPARE_FIELDS}},
            }
            unknowns = []
            if not decision_applicable:
                unknowns.append("decision stage not applicable at this ordinal: no proposal offered")
            return _verdict("FIRST_MISMATCH", arms=arms, mode=mode, provenance=prov,
                            ordinal=k, stage=differing[0], stages_differing=differing,
                            compared=compared, compared_ordinals=done + 1,
                            prior_identity={"identical_through": k,
                                            "prompt_length_a": ta["abs_pos"] - k,
                                            "prompt_length_b": tb["abs_pos"] - k},
                            unknowns=unknowns,
                            notes=["first observed difference at ordinal %d, stage %s"
                                   % (k, differing[0])])

    return _verdict("NO_DIVERGENCE", arms=arms, mode=mode, provenance=prov,
                    compared_ordinals=len(common),
                    prior_identity={"identical_through": common[-1]},
                    notes=["no difference observed over %d compared ordinals" % len(common)])


def aggregate_intake(claim, *, mode="greedy"):
    """Verdict for a claim that carries aggregate facts and no per-ordinal evidence."""
    from f1_intake import missing_evidence
    gaps = missing_evidence(claim)
    problems = [{"code": "MISSING_DATA", "field": g["class"], "detail": g["required"]}
                for g in gaps]
    return _reject("MISSING_DATA", problems, arms=[], mode=mode, provenance=None,
                   notes=["aggregate facts cannot be compared at any stage"],
                   extra={"missing_evidence": gaps})
