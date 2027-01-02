#!/usr/bin/env python3
"""md7: one integrated offline comparison entry (development only, L2).

A success entry exists only when, together:
  A  the frozen md1 controller entry (md1_controller.run_comparison) ran,
  B  the frozen md4 integrated gate entry (md4_gate.run_attempt) sealed an attempt and an
     independent md4_gate.replay reproduced it,
  C  both paths observed the same canonical plan, pairs, md1 decision and paired decision,
  D  exactly one external observer close receipt (d239) is bound to the md4 attempt bytes,
  E  a verified three-rank decision cohort (md6) covers every pair.
Anything else is a denial naming the first missing event. No speed, latency or parity
claim is made and no synthesized metadata is treated as a real run.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

CYCLE = Path(os.environ.get("HM_MD7_CYCLE",
                            "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"))
Q = CYCLE / "compare-v1"
PIN = CYCLE / "pinned" / "md5d" / "candidate" / "scratch"
SRC = PIN / "md1" / "src"
VENDOR = PIN / "vendor"
MANIFEST = PIN / "md1" / "manifest" / "comparison_manifest.json"
RULES = PIN / "md1" / "manifest" / "decision_rules.json"
EVENTS = Q / "events.md"
Y12 = CYCLE / "pinned" / "y12" / "manifest.sha256"
D239 = Q / "d239"
MD6 = Q / "md6"
OUT = Path(os.environ.get("HM_MD7_OUT",
                          Path(__file__).resolve().parent / "out"))

# externally expected digests of the two frozen files, taken from the pinned md5d
# manifest.sha256 that was verified before work; the producer cannot choose them.
EXPECT_MANIFEST = "2f07c1410d6db603d6e3354d0fad0a1a25e02b93c3fbf2229ae8e9cebd29689f"
EXPECT_RULES = "5c4093aebbce40a34b8f163a3ce103a574804092d14f91d15b44ed430fa316c8"

for _d in (SRC, D239, MD6):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import md1_controller as mc            # noqa: E402
import md1_fixture as fx               # noqa: E402
import md4_gate as G                   # noqa: E402
import md4_rehearse as RH              # noqa: E402
import d239_adapter as A               # noqa: E402
import d239_observer_fixture as F      # noqa: E402
import md6_compare as C6               # noqa: E402
import md6_fixture as FX               # noqa: E402

FAST = {"base_period_ns": 18_000_000}
ARM = "y12"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fresh(path):
    p = Path(path)
    shutil.rmtree(p, ignore_errors=True)
    p.mkdir(parents=True)
    return p


class Case:
    def __init__(self, name, expect, note=""):
        self.name = name
        self.expect = expect          # "eligible" | "denied"
        self.note = note
        self.denials = []
        self.entry = None
        self.observations = []
        self.observer_s = 0.0
        self.score_s = 0.0

    def deny(self, gate, detail):
        self.denials.append({"gate": gate, "detail": str(detail)[:400]})

    def observe(self, text):
        self.observations.append(str(text)[:400])

    @property
    def eligible(self):
        return self.entry is not None and not self.denials

    def first_missing(self):
        return self.denials[0] if self.denials else None

    def record(self):
        return {
            "case": self.name,
            "expect": self.expect,
            "eligible": self.eligible,
            "first_missing_event": self.first_missing(),
            "denials": self.denials,
            "entry": self.entry,
            "observations": self.observations,
            "observer_seconds": round(self.observer_s, 6),
            "score_seconds": round(self.score_s, 6),
            "note": self.note,
        }


def build_ctx():
    return G.load_frozen(MANIFEST, RULES, VENDOR, EVENTS, Y12,
                         sources=(Path(G.__file__), Path(mc.__file__)),
                         expect_manifest_sha256=EXPECT_MANIFEST,
                         expect_rules_sha256=EXPECT_RULES)


def pins_agree(ctx):
    """The observer pins must be the pins the frozen scorer actually loaded."""
    got = {ctx.manifest_file_sha256, ctx.rules_file_sha256,
           sha(EVENTS.read_bytes()), sha(Y12.read_bytes()),
           ctx.a114.MANIFEST, ctx.a114.EVENTS}
    want = set(A.ORIGINAL_PINS.values())
    return got <= want, sorted(got - want)


IDENTITY_HEX = 32  # d239 bounds one ledger record at 1024 bytes; an epoch-2 close
                   # record carries pins, prerequisite, previous cut and two digests, so
                   # 40 hex identity tokens overflow it (1034 B) and 32 hex fit (1018 B).


def attempt_identity(attempt_dir):
    """Content-bound observer identity for one md4 attempt directory."""
    attempt_dir = Path(attempt_dir)
    dir_digest = G.attempt_digest(attempt_dir).hex()
    ev = attempt_dir / "evidence.json"
    ev_digest = sha(ev.read_bytes()) if ev.is_file() else "-"
    attempt = "md7a-" + sha((ev_digest + "|" + dir_digest).encode())[:IDENTITY_HEX]
    controller = "md7c-" + dir_digest[:IDENTITY_HEX]
    return controller, attempt, dir_digest, ev_digest


def canonical_sha(obj):
    return sha(G.canonical(obj))


def pair_schedule(recipe):
    """Frozen schedule order: pair 0 AB, pair 1 BA, alternating."""
    return [{"pair": rec.get("pair"),
             "order": ("AB" if type(rec.get("pair")) is int and rec["pair"] % 2 == 0
                       else "BA")}
            for rec in recipe if type(rec) is dict]


def sealed_identity(attempt_dir):
    """Authoritative md4 attempt identity read from sealed bytes only.

    Never takes a caller metadata copy: arm/epoch/pair order/profile/digests all come
    from evidence.json + the attempt directory bytes, exactly as md4 sealed them.
    """
    attempt_dir = Path(attempt_dir)
    ev_path = attempt_dir / "evidence.json"
    try:
        if not ev_path.is_file():
            raise FileNotFoundError("evidence.json is missing")
        raw = ev_path.read_bytes()
        ev = G.strict_loads(raw, "replay")
        if type(ev) is not dict:
            raise ValueError("evidence is not an object")
        controller, att_id, dir_digest, ev_digest = attempt_identity(attempt_dir)
    except Exception as exc:
        return {"ok": False, "problems": [["sealed_evidence", str(exc)[:200]]],
                "attempt_dir": str(attempt_dir)}
    problems = []
    recipe = ev.get("recipe")
    pairs = ev.get("pairs")
    profile = ev.get("candidate_profile")
    if type(recipe) is not list or len(recipe) != pairs:
        problems.append(["pair_order",
                         "sealed recipe does not hold one entry per planned pair"])
        recipe = []
    else:
        for idx, rec in enumerate(recipe):
            if type(rec) is not dict or rec.get("pair") != idx:
                problems.append(["pair_order",
                                 "recipe entry %d is not pair %d" % (idx, idx)])
                continue
            if not G.strict_equal(rec.get("candidate_profile"), profile):
                problems.append(["profile",
                                 "pair %d candidate_profile differs from sealed profile"
                                 % idx])
            if rec.get("interruption_ns") != ev.get("interruption_ns"):
                problems.append(["pair_order",
                                 "pair %d interruption differs from sealed" % idx])
            if rec.get("negative") is not False:
                problems.append(["pair_order", "pair %d is not a candidate pair" % idx])
    pair_order = pair_schedule(recipe)
    balance = {"AB": sum(1 for r in pair_order if r["order"] == "AB"),
               "BA": sum(1 for r in pair_order if r["order"] == "BA")}
    want_controller = "md7c-" + dir_digest[:IDENTITY_HEX]
    want_attempt = "md7a-" + sha((ev_digest + "|" + dir_digest).encode())[:IDENTITY_HEX]
    if controller != want_controller or att_id != want_attempt:
        problems.append(["identity", "derived identity is not the sealed digest token"])
    out = {
        "ok": not problems,
        "problems": problems,
        "attempt_dir": str(attempt_dir),
        "arm": ev.get("arm"),
        "epoch": ev.get("epoch"),
        "pairs": pairs,
        "pair_order": pair_order,
        "order_balance": balance,
        "pair_order_digest": canonical_sha(pair_order),
        "profile": profile,
        "profile_digest": canonical_sha(profile),
        "recipe_digest": canonical_sha(recipe),
        "interruption_ns": ev.get("interruption_ns"),
        "work_target": ev.get("work_target"),
        "results_digest": ev.get("results_digest"),
        "run_id": ev.get("run_id"),
        "controller_id": controller,
        "attempt_id": att_id,
        "attempt_dir_digest": dir_digest,
        "evidence_digest": ev_digest,
        "pins_core": {
            "manifest": ev.get("manifest_file_sha256"),
            "rules": ev.get("rules_file_sha256"),
            "events": ev.get("a114_events_pin"),
            "y12": ev.get("a114_manifest_pin"),
        },
        "previous_cut_md4": ev.get("previous_cut"),
        "external_expect": ev.get("external_expect"),
    }
    out["sealed_identity_digest"] = canonical_sha({
        k: out[k] for k in ("arm", "epoch", "pairs", "controller_id", "attempt_id",
                            "attempt_dir_digest", "evidence_digest",
                            "pair_order_digest", "profile_digest", "recipe_digest",
                            "results_digest", "work_target", "interruption_ns")})
    return out


def joined_identity(sealed, receipt_dir, ledger):
    """Compare sealed md4 identity with the independently read receipt ledger.

    ``ledger`` is a Path or an object with ``.path``. No metadata argument is trusted:
    the receipt evidence, journal and ledger open/close records are read back and
    compared field-by-field to ``sealed``. D239 evaluate_attempt is then called with
    expectations taken from sealed evidence, not from the receipt claim.
    """
    lpath = Path(getattr(ledger, "path", ledger))
    receipt_dir = Path(receipt_dir)
    out = {
        "schema": "d286-joined-identity/1",
        "ok": False,
        "first_mismatch": None,
        "mismatch_fields": [],
        "mismatches": [],
        "sealed": {k: sealed.get(k) for k in (
            "arm", "epoch", "controller_id", "attempt_id", "attempt_dir_digest",
            "evidence_digest", "pairs", "order_balance", "pair_order_digest",
            "profile_digest", "recipe_digest", "results_digest", "work_target",
            "interruption_ns", "sealed_identity_digest")},
        "receipt": {},
        "compared": {},
    }

    def bad(field, detail, **extra):
        item = {"field": field, "detail": str(detail)[:300], **extra}
        out["mismatches"].append(item)
        if field not in out["mismatch_fields"]:
            out["mismatch_fields"].append(field)
        if out["first_mismatch"] is None:
            out["first_mismatch"] = item

    if not sealed.get("ok"):
        for field, detail in (sealed.get("problems") or
                              [["sealed_evidence", "sealed identity is invalid"]]):
            bad(field, detail)
        return out

    evidence, ev_bytes, local_errors = A.read_local_evidence(receipt_dir)
    if local_errors:
        for msg in local_errors[:4]:
            bad("receipt_evidence", msg)
        return out
    meta = {key: evidence.get(key) for key in A.METADATA_KEYS}
    out["receipt"] = dict(meta)

    # sealed vs receipt claim: exact same controller, attempt, arm and epoch
    for field in ("controller_id", "attempt_id", "arm", "epoch"):
        if not A.strict_equal(meta.get(field), sealed.get(field)):
            bad(field, "receipt %s %r != sealed %r"
                % (field, meta.get(field), sealed.get(field)),
                receipt_value=meta.get(field), sealed_value=sealed.get(field))

    pins = meta.get("pins")
    if not A.strict_equal(pins, A.ORIGINAL_PINS):
        bad("pins", "receipt pins are not the exact original pins")
    else:
        for key in ("manifest", "rules", "events", "y12"):
            want = sealed["pins_core"].get(key)
            if want is not None and not A.strict_equal(pins.get(key), want):
                bad("pins." + key, "receipt pin %s != sealed %s" % (key, want))

    if lpath.is_symlink() or not lpath.is_file():
        bad("ledger", "observer ledger is missing or not a regular file")
        return out
    raw = lpath.read_bytes()
    ledger_pins = pins if type(pins) is dict else A.ORIGINAL_PINS
    records, digests, ledger_errors = A.parse_ledger_bytes(raw, A.OBSERVER_ID,
                                                           ledger_pins)
    if ledger_errors:
        for msg in ledger_errors[:4]:
            bad("ledger", msg)
        return out

    matching = [r for r in records
                if r["controller_id"] == meta.get("controller_id")
                and r["attempt_id"] == meta.get("attempt_id")]
    opens = [r for r in matching if r["kind"] == "open"]
    closes = [r for r in matching if r["kind"] == "close"]
    terminals = [r for r in matching if r["kind"] in ("interrupt", "close")]
    if len(opens) != 1:
        bad("ledger.open", "expected 1 open record, got %d" % len(opens))
    if len(closes) != 1 or len(terminals) != 1:
        bad("ledger.close",
            "expected 1 terminal close, got %d close/%d terminal"
            % (len(closes), len(terminals)))
    for label, recs in (("open", opens), ("close", closes)):
        if not recs:
            continue
        rec = recs[0]
        for field in ("controller_id", "attempt_id", "arm", "epoch", "pins",
                      "prerequisites", "previous_cut"):
            if not A.strict_equal(rec.get(field), meta.get(field)):
                bad("ledger.%s.%s" % (label, field),
                    "ledger %s %s differs from receipt evidence" % (label, field))

    for msg in A.local_attempt_problems(receipt_dir, meta, ledger_pins)[:4]:
        bad("receipt_journal", msg)
    artifact_digest = A.digest_dir(receipt_dir).hex()
    evidence_digest = A.sha256_bytes(ev_bytes)
    if closes:
        if closes[0].get("artifact_digest") != artifact_digest:
            bad("receipt.artifact_digest",
                "close artifact_digest %r != recomputed receipt dir digest %r"
                % (closes[0].get("artifact_digest"), artifact_digest))
        if closes[0].get("evidence_digest") != evidence_digest:
            bad("receipt.evidence_digest",
                "close evidence_digest %r != recomputed receipt evidence digest %r"
                % (closes[0].get("evidence_digest"), evidence_digest))

    d239 = A.evaluate_attempt(receipt_dir, lpath,
                              expect_arm=sealed.get("arm"),
                              expect_epoch=sealed.get("epoch"),
                              expect_controller_id=sealed.get("controller_id"),
                              expect_attempt_id=sealed.get("attempt_id"))
    if not d239.get("eligible"):
        for msg in d239.get("reasons", [])[:4]:
            bad("d239", msg)

    ids_bound = not any(f in ("controller_id", "attempt_id")
                        for f in out["mismatch_fields"]) and sealed.get("ok")
    out["compared"] = {
        "controller_id": {"sealed": sealed.get("controller_id"),
                          "receipt": meta.get("controller_id")},
        "attempt_id": {"sealed": sealed.get("attempt_id"),
                       "receipt": meta.get("attempt_id")},
        "arm": {"sealed": sealed.get("arm"), "receipt": meta.get("arm")},
        "epoch": {"sealed": sealed.get("epoch"), "receipt": meta.get("epoch")},
        "pins": {"matched": A.strict_equal(pins, A.ORIGINAL_PINS),
                 "sealed_core": sealed.get("pins_core"),
                 "missing_sealed_pin_field": "vendor"},
        "pair_order": {
            "sealed_pair_order": sealed.get("pair_order"),
            "sealed_order_balance": sealed.get("order_balance"),
            "pair_order_digest": sealed.get("pair_order_digest"),
            "bound_by_identity": bool(ids_bound),
            "receipt_field_present": False,
            "missing_receipt_field": "pair_order/pair_order_digest",
            "note": "observer schema carries only the 32-hex evidence-bound IDs; "
                    "pair order is hashed inside evidence_digest + attempt_dir_digest"},
        "profile": {
            "sealed_profile": sealed.get("profile"),
            "profile_digest": sealed.get("profile_digest"),
            "recipe_digest": sealed.get("recipe_digest"),
            "bound_by_identity": bool(ids_bound),
            "receipt_field_present": False,
            "missing_receipt_field": "profile/profile_digest",
            "note": "profile is hashed inside evidence_digest + attempt_dir_digest",
        },
        "receipt": {
            "artifact_digest": artifact_digest,
            "evidence_digest": evidence_digest,
            "observer_close_digest": d239.get("close_digest"),
            "ledger_open_seq": opens[0]["seq"] if opens else None,
            "ledger_close_seq": closes[0]["seq"] if closes else None,
        },
        "d239": {
            "eligible": bool(d239.get("eligible")),
            "reasons": list(d239.get("reasons", [])),
            "close_digest": d239.get("close_digest"),
            "artifact_digest": d239.get("artifact_digest"),
        },
    }
    out["ok"] = not out["mismatches"]
    out["d239"] = d239
    return out


def cohort_pair(scenario, repeat, mutator=None):
    base = FX.build_arm("baseline", scenario, repeat=repeat)
    cand = FX.build_arm("candidate", scenario, repeat=repeat)
    if mutator is not None:
        mutator(base, cand)
    return C6.compare(base, cand, mode="greedy")


def pick_scenarios():
    cold = [k for k, v in FX.SCENARIOS.items() if v.get("restore_status") == "none"]
    warm = [k for k, v in FX.SCENARIOS.items() if v.get("restore_status") == "ok"]
    return (cold[0] if cold else sorted(FX.SCENARIOS)[0],
            warm[0] if warm else sorted(FX.SCENARIOS)[-1])


def per_stream_floors(rows, width=mc.WINDOW_NS, min_tokens=mc.MIN_ROLLING_TOKENS,
                      min_rate=40):
    """Explicit exact per-stream delivery eligibility over complete windows.

    Short/censored active spans (no complete window), non-integer/unsorted/out-of-active
    client ticks (including the open right edge), floors below min_tokens, and an exact
    integer committed rate below min_rate all fail closed. Never certifies a vacuous
    window.
    """
    out = []
    for row in rows:
        ticks = row.get("client_ticks")
        start = row.get("active_begin")
        end = row.get("active_end")
        span = end - start if type(start) is int and type(end) is int else None
        if (type(start) is not int or type(end) is not int or end <= start
                or type(ticks) is not list
                or any(type(t) is not int for t in ticks)
                or any(a > b for a, b in zip(ticks, ticks[1:]))
                or any(t < start or t >= end for t in ticks)):
            res = {"eligible_10s": False, "passed_400": None, "censored": False,
                   "rate_ok": False, "reason": "invalid active interval or client ticks "
                   "outside [start, end)"}
        elif span < width:
            res = {"eligible_10s": False, "passed_400": None, "censored": True,
                   "rate_ok": False, "duration_s": round(span / 1e9, 3),
                   "reason": "censored: active span %d ns < %d ns (no complete window)"
                   % (span, width)}
        else:
            res = dict(mc.rolling_10s(ticks, start, end, width))
            worst = res.get("worst_10s_tokens")
            floor_ok = type(worst) is int and worst >= min_tokens
            rate_ok = len(ticks) * mc.SECOND_NS >= min_rate * span
            res.update({"censored": False, "passed_400": floor_ok, "rate_ok": rate_ok,
                        "min_tokens": min_tokens, "min_rate_tok_s": min_rate,
                        "tokens": len(ticks), "span_ns": span})
            if not res.get("eligible_10s") or not floor_ok:
                res["eligible_10s"] = False
                res["reason"] = ("worst complete rolling window holds %r tokens, "
                                 "below %d" % (worst, min_tokens))
            elif not rate_ok:
                res["eligible_10s"] = False
                res["reason"] = ("exact committed rate below %d tok/s: %d tokens / %d ns"
                                 % (min_rate, len(ticks), span))
        out.append((row["pair"], row["arm"], row["stream"], res))
    return out


def delivery_gate(derived, ev, rules):
    """Return (worst, floors, denial) for the exact MD7 measurement eligibility gate."""
    rows = derived.get("rows")
    if type(rows) is not list:
        return None, [], "stream rows are not a list"
    floor_rules = rules.get("floor", {}) if type(rules) is dict else {}
    width = floor_rules.get("rolling_window_ns")
    min_tokens = floor_rules.get("min_tokens_per_rolling_10s")
    min_rate = floor_rules.get("min_committed_tok_s_per_stream")
    if not (type(width) is int and width > 0
            and type(min_tokens) is int and min_tokens >= 0
            and (type(min_rate) is int
                 or (type(min_rate) is float and min_rate.is_integer()))):
        return None, [], "frozen delivery rules are not exact integers"
    floors = per_stream_floors(rows, width, min_tokens, int(min_rate))
    expected = 2 * ev.get("pairs", 0) * len(ev.get("stream_counts", []))
    if not floors or len(floors) != expected:
        return None, floors, ("no complete stream coverage: got %d rows, expected %d"
                              % (len(floors), expected))
    worst = None
    for pair, arm_label, stream, res in floors:
        if (res.get("eligible_10s") is not True
                or res.get("censored") is not False
                or res.get("passed_400") is not True
                or res.get("rate_ok") is not True
                or type(res.get("worst_10s_tokens")) is not int
                or res["worst_10s_tokens"] < min_tokens):
            return None, floors, ("pair %s %s stream %s floor=%s: %s"
                                  % (pair, arm_label, stream,
                                     res.get("worst_10s_tokens"),
                                     res.get("reason", "not qualified")))
        if worst is None or res["worst_10s_tokens"] < worst:
            worst = res["worst_10s_tokens"]
    if worst is None:
        return None, floors, "no complete rolling 10 s window certified service"
    return worst, floors, None


def receipt_and_close(ledger, case, metadata, receipt_dir, *, close=True,
                      interrupted_prefix=None):
    """Write the d239 receipt, then ask the distinct observer to record it."""
    t0 = time.perf_counter()
    if interrupted_prefix is None:
        F.write_local_attempt(receipt_dir, metadata)
    else:
        F.write_local_attempt(receipt_dir, metadata, prefix_count=interrupted_prefix,
                              interrupted=True)
    ledger.append_open(metadata)
    digest = None
    if interrupted_prefix is not None:
        digest = ledger.append_interrupt(metadata, receipt_dir)
    elif close:
        digest = ledger.append_close(metadata, receipt_dir)
    case.observer_s += time.perf_counter() - t0
    return digest


def evaluate_receipt(case, receipt_dir, ledger, metadata, sealed=None):
    t0 = time.perf_counter()
    if sealed is not None:
        joined = joined_identity(sealed, receipt_dir, ledger)
        if joined["ok"]:
            res = dict(joined["d239"])
            res["joined_identity"] = joined
        else:
            fm = joined.get("first_mismatch") or {"field": "joined_identity",
                                                  "detail": "sealed identity missing"}
            fields = set(joined.get("mismatch_fields", []))
            d239_reasons = list((joined.get("d239") or {}).get("reasons", []))
            if fields <= {"d239", "ledger.close"} and d239_reasons:
                # preserve the exact legacy D239 denial text when only the close is absent
                res = {"eligible": False, "reasons": d239_reasons[:4],
                       "joined_identity": joined, "first_mismatch": fm.get("field")}
            else:
                reasons = ["joined_identity: %s: %s"
                           % (fm.get("field"), fm.get("detail"))]
                for item in joined.get("mismatches", [])[1:3]:
                    reasons.append("joined_identity: %s: %s"
                                   % (item.get("field"), item.get("detail")))
                res = {"eligible": False, "reasons": reasons,
                       "joined_identity": joined, "first_mismatch": fm.get("field")}
    else:
        res = A.evaluate_attempt(receipt_dir, ledger.path,
                                 expect_arm=metadata["arm"], expect_epoch=metadata["epoch"],
                                 expect_controller_id=metadata["controller_id"],
                                 expect_attempt_id=metadata["attempt_id"])
    case.observer_s += time.perf_counter() - t0
    return res


def run_eligible(ctx, case, root, *, epoch=1, profile=None, mutations=None,
                 previous_cut=None, proof=(), interrupted_dir=None,
                 prerequisites=(), observer_cut=None, cohort_scenario="cold",
                 cohort_repeat=0, cohort_mutator=None, ledger=None, run_id="md7",
                 attempt_id=None, request_close=True, identity_override=None,
                 journal_mutator=None, sealed_mutator=None):
    """The only path that can produce an entry."""
    root = fresh(root)
    attempt_dir = root / "attempt"
    profile = dict(profile or {})
    t0 = time.perf_counter()
    try:
        out = G.run_attempt(ctx, ARM, attempt_dir, epoch, previous_cut=previous_cut,
                            proof=proof, interrupted_dir=interrupted_dir,
                            candidate_profile=profile, pairs=None, run_id=run_id,
                            attempt_id=attempt_id, mutations=mutations)
    except G.Invalid as exc:
        case.score_s += time.perf_counter() - t0
        case.deny("path_b_run_attempt",
                  "; ".join("%s: %s" % (g, r) for g, r in exc.failures[:4]))
        return None
    case.score_s += time.perf_counter() - t0
    case.observe("path_b status=%s verdict=%s" % (out.get("status"), out.get("verdict")))

    if journal_mutator is not None or sealed_mutator is not None:
        if sealed_mutator is not None:
            RH.edit_sealed(ctx, attempt_dir, sealed_mutator)
        if journal_mutator is not None:
            lines = RH.read_lines(attempt_dir)
            lines = journal_mutator(lines)
            RH.write_lines(attempt_dir, lines)

    t0 = time.perf_counter()
    try:
        rep = G.replay(ctx, attempt_dir, interrupted_dir, epoch, ARM)
    except G.Invalid as exc:
        case.score_s += time.perf_counter() - t0
        case.deny("path_b_replay",
                  "; ".join("%s: %s" % (g, r) for g, r in exc.failures[:4]))
        return None
    case.score_s += time.perf_counter() - t0
    case.observe("path_b replay verdict=%s" % rep.get("verdict"))
    if rep.get("verdict") != out.get("verdict"):
        case.deny("path_b_replay", "replay verdict %r != sealed %r"
                  % (rep.get("verdict"), out.get("verdict")))
        return None

    ev = json.loads((attempt_dir / "evidence.json").read_bytes())

    # ---- path A: the md1 controller entry, driven directly -------------------
    t0 = time.perf_counter()
    aroot = root / "path_a"
    neg = mc.run_comparison(ctx.manifest, ctx.rules, ARM, aroot / "negative", None,
                            mc.DEFAULT_INTERRUPTION_NS, negative=True,
                            pairs=ctx.rules["plan"]["pairs"], run_id=run_id + "-A-neg")
    cand = mc.run_comparison(ctx.manifest, ctx.rules, ARM, aroot / "candidate",
                             profile, mc.DEFAULT_INTERRUPTION_NS, negative=False,
                             pairs=ctx.rules["plan"]["pairs"], run_id=run_id + "-A",
                             noise_band=neg.get("noise_band_log_ratio"))
    case.score_s += time.perf_counter() - t0
    if neg.get("outcome") != "no_change":
        case.deny("path_a_negative_control", "negative control reported %r (%s)"
                  % (neg.get("outcome"), neg.get("reason")))
        return None
    if "pairs" not in cand:
        case.deny("path_a_md1", "md1 entry recorded no pair results (%s)"
                  % cand.get("reason"))
        return None
    case.observe("path_a outcome=%s direction=%s" % (cand.get("outcome"),
                                                    cand.get("direction")))

    # ---- C: equal observations on one canonical plan ------------------------
    if cand.get("outcome") != ev["md1"]["outcome"] or \
            cand.get("direction") != ev["md1"]["direction"]:
        case.deny("equal_observations",
                  "path A %s/%s != path B %s/%s"
                  % (cand.get("outcome"), cand.get("direction"),
                     ev["md1"]["outcome"], ev["md1"]["direction"]))
        return None
    digest_a = G.sha256_bytes(G.canonical(G.results_projection(cand["pairs"])))
    if digest_a != ev["results_digest"]:
        case.deny("equal_observations",
                  "path A pair projection digest %s != sealed %s"
                  % (digest_a[:16], ev["results_digest"][:16]))
        return None
    if ev["pairs"] != ctx.rules["plan"]["pairs"]:
        case.deny("canonical_plan", "sealed pair count %r is not the frozen plan"
                  % ev["pairs"])
        return None
    for rec in ev["recipe"]:
        if not G.strict_equal(rec["candidate_profile"], ev["candidate_profile"]):
            case.deny("canonical_plan",
                      "pair %s candidate_profile differs from the sealed profile"
                      % rec.get("pair"))
            return None
        if rec["interruption_ns"] != ev["interruption_ns"]:
            case.deny("canonical_plan", "pair %s interruption differs" % rec.get("pair"))
            return None
    t0 = time.perf_counter()
    work = G.matched_work()
    derived = G.derive(ctx, ARM, ev["recipe"], work)
    case.score_s += time.perf_counter() - t0
    if derived["failures"]:
        case.deny("derive", "; ".join("%s: %s" % (g, r) for g, r in derived["failures"][:3]))
        return None
    try:
        _, bal = G.paired_gate(ctx, derived["rows"])
    except G.Invalid as exc:
        case.deny("paired_gate", "; ".join("%s: %s" % (g, r) for g, r in exc.failures[:3]))
        return None
    sealed_paired = ev.get("paired") or {}
    if sealed_paired.get("verdict") != bal.get("verdict"):
        case.deny("paired_decision", "recomputed paired %r != sealed %r"
                  % (bal.get("verdict"), sealed_paired.get("verdict")))
        return None
    for key in ("ratio", "n_pairs"):
        if key in sealed_paired and sealed_paired[key] != bal.get(key):
            case.deny("paired_decision", "recomputed paired %s %r != sealed %r"
                      % (key, bal.get(key), sealed_paired[key]))
            return None
    verdict, _why = G.combine(ev["md1"]["outcome"], ev["md1"]["direction"],
                              bal["verdict"])
    if verdict != ev["verdict"]:
        case.deny("paired_decision", "combined verdict %r != sealed %r"
                  % (verdict, ev["verdict"]))
        return None
    if verdict not in ("improvement", "regression", "no_change"):
        case.deny("paired_decision", "verdict %r is not a decidable outcome" % verdict)
        return None

    # ---- no masking by a faster stream --------------------------------------
    worst, floors, delivery_denial = delivery_gate(derived, ev, ctx.rules)
    if delivery_denial is not None:
        case.deny("per_stream_delivery", delivery_denial)
        return None
    case.observe("per_stream_floor_min=%s over %d stream rows" % (worst, len(floors)))

    # ---- E: verified three-rank cohort for every pair -----------------------
    cohort = []
    for p in range(ev["pairs"]):
        v = cohort_pair(cohort_scenario, cohort_repeat * 100 + p, cohort_mutator)
        if v["status"] != "NO_DIVERGENCE":
            case.deny("rank_cohort", "pair %d %s %s"
                      % (p, v["status"], v.get("rejection")))
            return None
        cohort.append({"pair": p, "status": v["status"],
                       "compared_ordinals": v.get("compared_ordinals")})
    case.observe("rank_cohort pairs=%d ranks=0,1,2 status=NO_DIVERGENCE"
                 % len(cohort))

    # ---- D: exactly one external observer close receipt ---------------------
    sealed = sealed_identity(attempt_dir)
    controller_id, att_id = sealed["controller_id"], sealed["attempt_id"]
    if identity_override is not None:
        controller_id, att_id = identity_override
    metadata = F.make_metadata(controller_id, att_id,
                               arm=sealed.get("arm", ARM),
                               epoch=sealed.get("epoch", epoch),
                               prerequisites=list(prerequisites),
                               previous_cut=observer_cut)
    receipt_dir = root / "receipt"
    try:
        close_digest = receipt_and_close(ledger, case, metadata, receipt_dir,
                                        close=request_close)
    except (F.ObserverRefused, ValueError) as exc:
        case.deny("observer_receipt", "observer refused: %s" % exc)
        return None
    res = evaluate_receipt(case, receipt_dir, ledger, metadata, sealed=sealed)
    if not res.get("eligible"):
        case.deny("observer_receipt", "; ".join(res.get("reasons", [])[:3]))
        return None
    raw = ledger.path.read_bytes()
    closes = sum(1 for line in raw.splitlines()
                 if json.loads(line).get("kind") == "close"
                 and json.loads(line).get("attempt_id") == att_id)
    if closes != 1:
        case.deny("observer_receipt", "attempt holds %d close records" % closes)
        return None

    case.entry = {
        "schema": "md7-integrated-entry/1",
        "case": case.name,
        "arm": ARM,
        "epoch": epoch,
        "verdict": verdict,
        "md1_outcome": ev["md1"]["outcome"],
        "md1_direction": ev["md1"]["direction"],
        "paired_verdict": bal.get("verdict"),
        "paired_ratio": bal.get("ratio"),
        "pairs": ev["pairs"],
        "order_balance": {"AB": sum(1 for r in ev["recipe"] if r["pair"] % 2 == 0),
                          "BA": sum(1 for r in ev["recipe"] if r["pair"] % 2 == 1)},
        "work_target": ev["work_target"],
        "per_stream_floor_min": worst,
        "cohort": {"scenario": cohort_scenario, "repeat_base": cohort_repeat,
                   "pairs_verified": len(cohort), "ranks": [0, 1, 2]},
        "md4_attempt_dir_digest": sealed["attempt_dir_digest"],
        "md4_evidence_digest": sealed["evidence_digest"],
        "observer_close_digest": res.get("close_digest"),
        "observer_receipt_artifact_digest": res.get("artifact_digest"),
        "claims": {"status": "synthetic_only", "authorized": False,
                   "hardware_speed": None, "primary": False, "evidence_level": "L2",
                   "reason": "fixture-only integration; synthesized metadata does not "
                             "prove a real run"},
    }
    return case.entry


def run_interrupted(ctx, case, root, *, stage, prefix_count, epoch=1,
                    previous_cut=None, proof=(), interrupted_dir=None,
                    prerequisites=(), observer_cut=None, ledger=None, run_id="md7"):
    """Stop one arm before real completion; no entry may exist."""
    root = fresh(root)
    attempt_dir = root / "attempt"
    t0 = time.perf_counter()
    try:
        out = G.run_attempt(ctx, ARM, attempt_dir, epoch, previous_cut=previous_cut,
                            proof=proof, interrupted_dir=interrupted_dir,
                            candidate_profile=dict(FAST), pairs=None, run_id=run_id,
                            stop_after=stage)
    except G.Invalid as exc:
        case.score_s += time.perf_counter() - t0
        case.deny("path_b_run_attempt",
                  "; ".join("%s: %s" % (g, r) for g, r in exc.failures[:4]))
        return None
    case.score_s += time.perf_counter() - t0
    if out.get("status") != "interrupted":
        case.deny("interruption", "expected an interrupted attempt, got %r"
                  % out.get("status"))
        return None
    case.observe("interrupted at stage=%s authorized=%s" % (stage, out.get("authorized")))
    labels = [G._label(x) for x in RH.read_lines(attempt_dir)]
    if "close" in labels:
        case.deny("interruption", "an interrupted attempt holds a terminal close")
        return None
    if labels[-1] != "attempt_interrupted":
        case.deny("interruption", "last record is %r" % labels[-1])
        return None

    # an independent replay of the interrupted attempt must refuse
    t0 = time.perf_counter()
    try:
        G.replay(ctx, attempt_dir, interrupted_dir, epoch, ARM)
        case.score_s += time.perf_counter() - t0
        case.deny("path_b_replay", "an interrupted attempt replayed as complete")
        return None
    except G.Invalid as exc:
        case.score_s += time.perf_counter() - t0
        case.observe("replay of the interrupted attempt refused: %s"
                     % "; ".join("%s: %s" % (g, r) for g, r in exc.failures[:2]))

    controller_id, att_id, dir_digest, ev_digest = attempt_identity(attempt_dir)
    metadata = F.make_metadata(controller_id, att_id, arm=ARM, epoch=epoch,
                               prerequisites=list(prerequisites),
                               previous_cut=observer_cut)
    receipt_dir = root / "receipt"
    try:
        interrupt_digest = receipt_and_close(ledger, case, metadata, receipt_dir,
                                             interrupted_prefix=prefix_count)
    except (F.ObserverRefused, ValueError) as exc:
        case.deny("observer_receipt", "observer refused the interruption: %s" % exc)
        return None
    res = evaluate_receipt(case, receipt_dir, ledger, metadata)
    if res.get("eligible"):
        case.deny("observer_receipt", "an interrupted attempt is observer-eligible")
        return None
    case.observe("observer recorded an interruption; eligibility refused: %s"
                 % "; ".join(res.get("reasons", [])[:2]))

    # control: a close request on the seal-only receipt must be refused
    try:
        ledger.append_close(metadata, receipt_dir)
        case.deny("seal_only_close", "the observer closed a seal-only attempt")
        return None
    except (F.ObserverRefused, ValueError) as exc:
        case.observe("close on the seal-only receipt refused: %s"
                     % str(exc)[:160])

    case.deny("interruption",
              "attempt stopped at stage %r before real completion; no entry exists"
              % stage)
    return {"previous_cut": out.get("previous_cut"),
            "observer_interrupt_digest": interrupt_digest,
            "observer_cut": A.digest_dir(receipt_dir).hex(),
            "attempt_dir": str(attempt_dir)}


def mut_rank_order(base, cand):
    recs = [r for r in cand["records"] if r["ordinal"] == 100]
    recs[0]["rank"], recs[1]["rank"] = recs[1]["rank"], recs[0]["rank"]


def mut_relabel(base, cand):
    for r in cand["records"][:9]:
        r["arm"] = base["arm"]


def mut_stale_readiness(lines):
    out = list(lines)
    for i, line in enumerate(out):
        rec = json.loads(line)
        if rec[0] == "ready":
            rec[1] = list(G.key(1, "c13"))
            out[i] = (json.dumps(rec, separators=(",", ":")) + "\n").encode()
            break
    return out


def mut_flip(ev):
    ev["candidate_profile"] = dict(ev["candidate_profile"])
    ev["candidate_profile"]["prefill_ns"] = 2_000_000_000


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    OUT.mkdir(parents=True, exist_ok=True)
    root = fresh(OUT / "work")
    ledger = F.ObserverLedger(root / "observer.jsonl")
    cold, warm = pick_scenarios()
    cases = []
    ctx = build_ctx()
    ok_pins, missing = pins_agree(ctx)
    if not ok_pins:
        raise SystemExit("observer pins do not cover the frozen pins: %s" % missing)

    # ---- E1 clean 10-pair AB/BA, three ranks --------------------------------
    c1 = Case("E1_clean_10pair_ABBA_three_rank", "eligible",
              "synthetic clean case; no real run")
    run_eligible(ctx, c1, root / "e1", profile=FAST, cohort_scenario=cold,
                 cohort_repeat=0, ledger=ledger, run_id="md7-e1")
    cases.append(c1)

    # ---- E2 stop mid-emission ----------------------------------------------
    c2 = Case("E2_stop_mid_emission", "denied", "stop_after=candidate")
    e2 = run_interrupted(ctx, c2, root / "e2", stage="candidate", prefix_count=8,
                         ledger=ledger, run_id="md7-e2")
    cases.append(c2)

    # ---- E3 stop after sealing, before real completion ----------------------
    c3 = Case("E3_stop_after_sealing", "denied", "stop_after=sealed")
    run_interrupted(ctx, c3, root / "e3", stage="sealed", prefix_count=22,
                    ledger=ledger, run_id="md7-e3")
    cases.append(c3)

    # ---- E4 recovery on a new epoch with fresh histories --------------------
    c4 = Case("E4_recovery_new_epoch_fresh_histories", "eligible",
              "epoch 2 recovers the E2 interruption; cohort scenario and repeat differ")
    if e2 is None:
        c4.deny("recovery", "no interrupted predecessor was produced")
    else:
        cut = bytes.fromhex(e2["previous_cut"])
        proof = G.proof_expected(ctx.a114, 1, cut, 2)
        run_eligible(ctx, c4, root / "e4", epoch=2, profile=FAST,
                     previous_cut=cut, proof=proof,
                     interrupted_dir=Path(e2["attempt_dir"]),
                     prerequisites=[e2["observer_interrupt_digest"]],
                     observer_cut=e2["observer_cut"], cohort_scenario=warm,
                     cohort_repeat=1, ledger=ledger, run_id="md7-e4")
    cases.append(c4)

    # ---- mutations ----------------------------------------------------------
    def mutation(name, note, **kw):
        case = Case(name, "denied", note)
        run_eligible(ctx, case, root / name.split("_")[0].lower(), ledger=ledger,
                     run_id="md7-" + name.split("_")[0].lower(), **kw)
        cases.append(case)
        return case

    mutation("M1_rank_order", "cohort rank ids swapped at one ordinal",
             profile=FAST, cohort_scenario=cold, cohort_mutator=mut_rank_order)
    mutation("M2_missing_receipt", "observer open without a terminal close",
             profile=FAST, cohort_scenario=cold, request_close=False)
    mutation("M3_relabelled_histories", "shared history across arms",
             profile=dict(FAST, violation="shared_history"), cohort_scenario=cold)
    mutation("M4_cache_restore", "restore failed on the warm attach",
             profile=dict(FAST, violation="restore_failed"), cohort_scenario=cold)
    mutation("M5_first_visible", "first visible answer dropped on one stream",
             profile=FAST, cohort_scenario=cold,
             mutations={0: [{"op": "drop_kind", "arm": "candidate", "stream": 0,
                             "kind": "first_visible_answer"}]})
    mutation("M6_missing_cold_completion", "no completion event",
             profile=dict(FAST, violation="no_completion"), cohort_scenario=cold)
    mutation("M7_censored_stall", "censored delivery observation",
             profile=dict(FAST, violation="censored"), cohort_scenario=cold)
    mutation("M7b_stall_no_masking", "one stream stalls while the arm is faster",
             profile=dict(FAST, violation="stall"), cohort_scenario=cold)
    if c1.entry is not None:
        mutation("M8_replayed_receipt", "a fresh attempt replays the E1 observer identity",
                 profile=FAST, cohort_scenario=cold,
                 identity_override=(attempt_identity(root / "e1" / "attempt")[:2]))
        mutation("M9_stale_readiness", "a ready receipt is rewritten to a stale key",
                 profile=FAST, cohort_scenario=cold,
                 journal_mutator=mut_stale_readiness)
        mutation("F1_flip_profile_vs_recipe",
                 "sealed candidate_profile edited away from the recipe (a146 flip)",
                 profile=FAST, cohort_scenario=cold, sealed_mutator=mut_flip)
    else:
        for name in ("M8_replayed_receipt", "M9_stale_readiness",
                     "F1_flip_profile_vs_recipe"):
            case = Case(name, "denied", "not run: the clean case produced no entry")
            case.deny("prerequisite", "the clean case produced no entry to mutate")
            cases.append(case)

    records = [c.record() for c in cases]
    (OUT / "cases.json").write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
    lines = []
    for c in cases:
        fm = c.first_missing()
        lines.append("%-38s expect=%-8s eligible=%-5s first=%s"
                     % (c.name, c.expect, c.eligible,
                        ("%s: %s" % (fm["gate"], fm["detail"][:90])) if fm else "-"))
    observer_total = sum(c.observer_s for c in cases)
    score_total = sum(c.score_s for c in cases)
    lines.append("observer_seconds_total=%.6f score_seconds_total=%.6f"
                 % (observer_total, score_total))
    failures = [c.name for c in cases
                if (c.expect == "eligible") != c.eligible]
    lines.append("expectation_failures=%s" % (failures or "none"))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
