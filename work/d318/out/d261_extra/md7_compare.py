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


TRIAL_SCHEMA = "d318-trial-identity/1"
PATH_A_PROOF_SCHEMA = "d318-path-a-proof/1"
PATH_B_PROOF_SCHEMA = "d318-path-b-proof/1"


class TrialInvalid(ValueError):
    """One trial identity refusal, carrying the field that failed."""

    def __init__(self, field, detail):
        self.field = field
        self.detail = str(detail)[:300]
        super().__init__("%s: %s" % (field, self.detail))


def _tneed(ok, field, detail):
    if not ok:
        raise TrialInvalid(field, detail)


def _strongest_arm(arm):
    return "c13" if arm != "c13" else "y12"


def trial_pins(ctx, arm, strongest_arm=None):
    """Exact reference/strongest/candidate pins plus the frozen scorer pins."""
    strongest_arm = _strongest_arm(arm) if strongest_arm is None else strongest_arm
    arms = ctx.manifest.get("arms", {})
    _tneed(arm in arms, "pins.candidate",
           "unknown candidate arm %r is not in the frozen manifest" % (arm,))
    _tneed(strongest_arm in arms and strongest_arm != arm, "pins.strongest",
           "strongest arm %r is not a distinct frozen arm" % (strongest_arm,))
    original = ctx.manifest.get("original", {}).get("tree_sha256")
    _tneed(G.is_hex64(original), "pins.reference", "manifest has no reference tree pin")
    pins = {
        "reference": original,
        "strongest": arms[strongest_arm]["candidate_tree_sha256"],
        "candidate": arms[arm]["candidate_tree_sha256"],
        "strongest_arm": strongest_arm,
        "candidate_arm": arm,
        "candidate_role": arms[arm].get("role"),
        "manifest_file": ctx.manifest_file_sha256,
        "manifest_self": ctx.manifest.get("self_sha256"),
        "rules_file": ctx.rules_file_sha256,
        "decision_rules": ctx.manifest.get("decision_rules", {}).get("sha256"),
        "events": A.ORIGINAL_PINS["events"],
        "vendor": A.ORIGINAL_PINS["vendor"],
        "y12": A.ORIGINAL_PINS["y12"],
        "a114_manifest": ctx.a114.MANIFEST,
        "a114_events": ctx.a114.EVENTS,
        "external_expect": ctx.external_expect,
    }
    for key in ("strongest", "candidate"):
        _tneed(G.is_hex64(pins[key]), "pins." + key,
               "manifest %s tree pin is not 64 lowercase hex" % key)
    _tneed(pins["manifest_file"] == A.ORIGINAL_PINS["manifest"],
           "pins.manifest_file", "loaded manifest file digest is not the observer pin")
    _tneed(pins["rules_file"] == A.ORIGINAL_PINS["rules"]
           and pins["decision_rules"] == A.ORIGINAL_PINS["rules"],
           "pins.rules_file", "loaded rules digest is not the observer pin")
    _tneed(pins["events"] == sha(EVENTS.read_bytes()) == ctx.a114.EVENTS,
           "pins.events", "events digest does not match the loaded pins")
    _tneed(pins["y12"] == sha(Y12.read_bytes()) == ctx.a114.MANIFEST,
           "pins.y12", "y12 manifest digest does not match the loaded pins")
    _tneed(pins["manifest_self"] == ctx.manifest.get("self_sha256"),
           "pins.manifest_self", "manifest self digest is inconsistent")
    return pins


def trial_topology(trial, epoch, arm):
    """Validate the declared run group and ordered attempt sequence before scoring."""
    problems = []
    _tneed(type(trial) is dict, "trial", "trial must be an object")
    prior = trial.get("prior", [])
    _tneed(type(prior) is list, "attempt_sequence", "prior attempts must be a list")
    attempt_seq = trial.get("attempt_seq", epoch)
    last_seq = trial.get("last_attempt_seq", len(prior) + 1)
    if type(attempt_seq) is not int or attempt_seq < 1:
        problems.append(["attempt_seq", "attempt sequence is not a positive integer"])
    if type(last_seq) is not int or last_seq < 1:
        problems.append(["last_attempt_seq", "last attempt sequence is not a positive integer"])
    if type(epoch) is not int or epoch != attempt_seq:
        problems.append(["epoch", "arm epoch %r does not equal attempt sequence %r"
                         % (epoch, attempt_seq)])
    if "arm" in trial and trial["arm"] != arm:
        problems.append(["arm", "trial arm %r does not equal scorer arm %r"
                         % (trial["arm"], arm)])
    if "epoch" in trial and trial["epoch"] != epoch:
        problems.append(["epoch", "trial epoch %r does not equal requested epoch %r"
                         % (trial["epoch"], epoch)])
    seqs = []
    for i, item in enumerate(prior):
        if type(item) is not dict:
            problems.append(["attempt_sequence", "prior entry %d is not an object" % i])
            continue
        seq = item.get("seq", i + 1)
        if type(seq) is not int:
            problems.append(["attempt_sequence", "prior entry %d has non-integer seq" % i])
        seqs.append(seq)
    if len(seqs) != len(set(seqs)):
        problems.append(["attempt_sequence", "duplicate attempt sequence number"])
    elif seqs != list(range(1, len(prior) + 1)):
        problems.append(["attempt_sequence",
                         "attempt sequence has a missing or reordered number: %r" % (seqs,)])
    if len(prior) < attempt_seq - 1:
        problems.append(["attempt_sequence", "missing prior attempt: got %d, expected %d"
                         % (len(prior), attempt_seq - 1)])
    elif len(prior) > attempt_seq - 1:
        problems.append(["attempt_sequence", "late/extra prior attempt: got %d, expected %d"
                         % (len(prior), attempt_seq - 1)])
    if last_seq != attempt_seq:
        if last_seq > attempt_seq:
            problems.append(["last_attempt_seq",
                             "declared last attempt %d is missing (current %d)"
                             % (last_seq, attempt_seq)])
        else:
            problems.append(["last_attempt_seq",
                             "late attempt %d follows declared last attempt %d"
                             % (attempt_seq, last_seq)])
    if any(isinstance(s, int) and s >= last_seq for s in seqs) and last_seq > 0:
        problems.append(["last_attempt_seq", "late prior attempt at or past the declared last"])
    return {"ok": not problems, "problems": problems, "prior": prior,
            "attempt_seq": attempt_seq, "last_attempt_seq": last_seq}


def _read_lines(path):
    return G.bounded_lines(Path(path), "trial_identity")


def _label_line(raw):
    lab = G._label(raw)
    _tneed(lab is not None, "attempt_sequence", "attempt journal holds an unlabelled record")
    return lab


def _verify_prior_sequence(ctx, prior, arm, run_group, ledger_path, pins):
    """Read every prior interrupted attempt and its observer record from disk."""
    _tneed(ledger_path is not None, "attempt_sequence", "trial requires an observer ledger")
    records, digests, ledger_errors = A.read_ledger(ledger_path, A.OBSERVER_ID,
                                                    A.ORIGINAL_PINS)
    _tneed(not ledger_errors, "ledger", "; ".join(ledger_errors[:2]))
    out = []
    prev_interrupt = None
    prev_receipt = None
    for i, item in enumerate(prior):
        seq = item.get("seq", i + 1)
        adir = item.get("attempt_dir")
        rdir = item.get("receipt_dir")
        _tneed(adir is not None and rdir is not None, "attempt_sequence",
               "prior attempt %d lacks artifact paths" % seq)
        adir, rdir = Path(adir), Path(rdir)
        lines = _read_lines(adir / "attempt.jsonl")
        labels = [_label_line(x) for x in lines]
        _tneed("close" not in labels, "attempt_sequence",
               "prior attempt %d is already terminal; a late attempt is not allowed" % seq)
        _tneed(labels and labels[-1] == "attempt_interrupted", "attempt_sequence",
               "prior attempt %d does not end on an interruption marker" % seq)
        marker = G.strict_loads(lines[-1], "trial_identity")
        _tneed(type(marker) is list and len(marker) == 5
               and marker[0] == "attempt_interrupted" and type(marker[1]) is list
               and len(marker[1]) == 4 and marker[1][1] == G.KEY_PHASE
               and marker[1][0] == seq and marker[1][3] == arm,
               "attempt_sequence",
               "prior attempt %d marker is not bound to sequence/arm" % seq)
        _tneed(marker[2] in G.STOP_STAGES and marker[3] == len(lines) - 1
               and G.valid_identity(marker[4]), "attempt_sequence",
               "prior attempt %d interruption marker is malformed" % seq)
        ev_path = adir / "evidence.json"
        if ev_path.is_file():
            ev = G.strict_loads(ev_path.read_bytes(), "trial_identity")
            G.validate_evidence(ctx, ev)
            _tneed(ev["epoch"] == seq and ev["arm"] == arm and ev["run_id"] == run_group,
                   "attempt_sequence",
                   "prior attempt %d sealed evidence is not this run group" % seq)
            _tneed(ev.get("attempt_id") == marker[4], "attempt_sequence",
                   "prior attempt %d evidence attempt id differs from its marker" % seq)
        controller, att_id, dir_digest, ev_digest = attempt_identity(adir)
        _tneed(G.valid_identity(marker[4]), "attempt_sequence",
               "prior attempt %d has no bounded md4 attempt id" % seq)
        meta = F.make_metadata(
            controller, att_id, arm=arm, epoch=seq,
            prerequisites=([] if i == 0 else [prev_interrupt]),
            previous_cut=(None if i == 0 else prev_receipt))
        probs, _stage, _prefix = A.interrupted_attempt_problems(
            rdir, meta, None, A.ORIGINAL_PINS)
        _tneed(not probs, "attempt_sequence",
               "prior attempt %d observer receipt: %s" % (seq, "; ".join(probs[:2])))
        matching = [(j, r) for j, r in enumerate(records)
                    if r["controller_id"] == controller and r["attempt_id"] == att_id]
        opens = [(j, r) for j, r in matching if r["kind"] == "open"]
        interrupts = [(j, r) for j, r in matching if r["kind"] == "interrupt"]
        closes = [(j, r) for j, r in matching if r["kind"] == "close"]
        _tneed(len(opens) == 1 and len(interrupts) == 1 and not closes,
               "attempt_sequence",
               "prior attempt %d does not hold exactly one observer interrupt" % seq)
        _tneed(opens[0][0] < interrupts[0][0], "attempt_sequence",
               "prior attempt %d interrupt precedes its open" % seq)
        for label, rec in (("open", opens[0][1]), ("interrupt", interrupts[0][1])):
            for field in ("controller_id", "attempt_id", "arm", "epoch", "pins",
                          "prerequisites", "previous_cut"):
                _tneed(G.strict_equal(rec[field], meta[field]), "attempt_sequence",
                       "prior attempt %d observer %s %s differs" % (seq, label, field))
        receipt_digest = A.digest_dir(rdir).hex()
        _tneed(interrupts[0][1].get("artifact_digest") == receipt_digest,
               "attempt_sequence",
               "prior attempt %d observer interrupt does not bind its receipt bytes" % seq)
        interrupt_digest = digests[interrupts[0][0]]
        if i > 0:
            _tneed(meta["prerequisites"] == [prev_interrupt]
                   and meta["previous_cut"] == prev_receipt, "attempt_sequence",
                   "prior attempt %d does not chain to attempt %d" % (seq, seq - 1))
        out.append({
            "seq": seq, "epoch": seq, "arm": arm, "status": "interrupted",
            "attempt_id": att_id, "md4_attempt_id": marker[4],
            "controller_id": controller,
            "attempt_digest": G.attempt_digest(adir).hex(),
            "evidence_digest": ev_digest if ev_digest != "-" else None,
            "observer_receipt_digest": receipt_digest,
            "observer_interrupt_digest": interrupt_digest,
            "stage": marker[2],
        })
        prev_interrupt, prev_receipt = interrupt_digest, receipt_digest
    return out


def trial_precheck(ctx, trial, *, epoch, arm, run_group, ledger, previous_cut, proof,
                   interrupted_dir, prerequisites, observer_cut):
    """Fail closed before any scorer call on a malformed or incomplete trial."""
    out = {"ok": False, "problems": [], "first_mismatch": None}
    try:
        _tneed(G.valid_identity(run_group), "run_group",
               "run group is not a bounded identity token")
        _tneed(ledger is not None, "ledger", "trial requires an observer ledger")
        _tneed(type(trial) is dict, "trial", "trial must be an object")
        _tneed(trial.get("run_group") == run_group, "run_group",
               "trial run group %r != requested %r" % (trial.get("run_group"), run_group))
        topo = trial_topology(trial, epoch, arm)
        if not topo["ok"]:
            out["problems"] = topo["problems"]
            out["first_mismatch"] = topo["problems"][0]
            return out
        pins = trial_pins(ctx, arm, trial.get("strongest_arm"))
        for key in ("reference_pin", "strongest_pin", "candidate_pin"):
            if key in trial:
                want = {"reference_pin": "reference",
                        "strongest_pin": "strongest",
                        "candidate_pin": "candidate"}[key]
                _tneed(G.strict_equal(trial[key], pins[want]), "pins." + want,
                       "expected %s pin %r != frozen %r"
                       % (want, trial[key], pins[want]))
        prior = _verify_prior_sequence(ctx, topo["prior"], arm, run_group, ledger,
                                       pins) if topo["prior"] else []
        if epoch == 1:
            _tneed(previous_cut is None and not proof and interrupted_dir is None
                   and not prerequisites and observer_cut is None, "rollback",
                   "epoch 1 cannot carry a recovery proof, cut or prerequisite")
            cut = None
            recovery_proof = ()
            int_dir = None
            prereq = []
            obs_cut = None
        else:
            _tneed(prior, "rollback", "epoch > 1 requires an interrupted predecessor")
            last = prior[-1]
            cut = bytes.fromhex(last["attempt_digest"])
            recovery_proof = G.proof_expected(ctx.a114, epoch - 1, cut, epoch)
            int_dir = Path(topo["prior"][-1]["attempt_dir"])
            prereq = [last["observer_interrupt_digest"]]
            obs_cut = last["observer_receipt_digest"]
            if previous_cut is not None:
                _tneed(previous_cut == cut, "rollback",
                       "supplied previous cut is not the predecessor attempt digest")
            if proof and tuple(proof) != tuple(recovery_proof):
                _tneed(False, "rollback", "supplied recovery proof does not bind the cut")
            if interrupted_dir is not None:
                _tneed(Path(interrupted_dir) == int_dir, "rollback",
                       "supplied interrupted directory is not the predecessor")
            if prerequisites and list(prerequisites) != prereq:
                _tneed(False, "rollback", "supplied observer prerequisite differs")
            if observer_cut is not None and observer_cut != obs_cut:
                _tneed(False, "rollback", "supplied observer cut differs")
        out.update({
            "ok": True, "problems": [], "pins": pins, "prior_records": prior,
            "attempt_seq": topo["attempt_seq"],
            "last_attempt_seq": topo["last_attempt_seq"],
            "previous_cut": cut, "proof": tuple(recovery_proof),
            "interrupted_dir": int_dir, "prerequisites": list(prereq),
            "observer_cut": obs_cut,
        })
        return out
    except TrialInvalid as exc:
        out["problems"] = [[exc.field, exc.detail]]
        out["first_mismatch"] = [exc.field, exc.detail]
        return out
    except Exception as exc:
        out["problems"] = [["trial", str(exc)[:240]]]
        out["first_mismatch"] = ["trial", str(exc)[:240]]
        return out


def _ownership_from_decision(dec):
    """Extract and verify disjoint per-pair arm history/seed/cache ownership."""
    pairs = dec.get("pairs")
    _tneed(type(pairs) is list and pairs, "ownership", "decision has no pair results")
    rows, all_h, all_s, all_k = [], [], [], []
    for idx, res in enumerate(pairs):
        _tneed(type(res) is dict and res.get("pair") == idx, "ownership",
               "pair %d is out of order" % idx)
        base, cand = res.get("baseline"), res.get("candidate")
        _tneed(type(base) is dict and type(cand) is dict, "ownership",
               "pair %d lacks an arm" % idx)
        arm_rows = {}
        for side, an in (("baseline", base), ("candidate", cand)):
            _tneed(an.get("status") == "ok", "ownership",
                   "pair %d %s status is %r" % (idx, side, an.get("status")))
            n = an.get("declared_streams")
            _tneed(type(n) is int and n > 0, "ownership",
                   "pair %d %s stream count is invalid" % (idx, side))
            hids, seeds, keys = an.get("history_ids"), an.get("seeds"), an.get("cache_keys")
            _tneed(type(hids) is list and len(hids) == n and len(set(hids)) == n
                   and all(type(x) is str and x for x in hids),
                   "ownership", "pair %d %s history ids are not unique" % (idx, side))
            _tneed(type(seeds) is list and len(seeds) == n and len(set(seeds)) == n
                   and all(type(x) is int for x in seeds),
                   "ownership", "pair %d %s seeds are not unique" % (idx, side))
            _tneed(type(keys) is list and len(keys) == n and len(set(keys)) == n
                   and all(type(x) is str and x for x in keys),
                   "ownership", "pair %d %s cache keys are not unique" % (idx, side))
            _tneed(type(an.get("cache_epoch")) is int, "ownership",
                   "pair %d %s cache epoch is not an integer" % (idx, side))
            row = {"pair": idx, "side": side, "arm": an.get("arm"),
                   "tree_sha256": an.get("tree_sha256"),
                   "expected_tree_sha256": an.get("expected_tree_sha256"),
                   "streams": n, "history_ids": list(hids), "seeds": list(seeds),
                   "cache_keys": list(keys), "cache_epoch": an["cache_epoch"]}
            rows.append(row)
            arm_rows[side] = (set(hids), set(seeds), set(keys), an["cache_epoch"])
            all_h.extend(hids)
            all_s.extend(seeds)
            all_k.extend(keys)
        _tneed(arm_rows["baseline"][0].isdisjoint(arm_rows["candidate"][0])
               and arm_rows["baseline"][1].isdisjoint(arm_rows["candidate"][1])
               and arm_rows["baseline"][2].isdisjoint(arm_rows["candidate"][2])
               and arm_rows["baseline"][3] != arm_rows["candidate"][3],
               "ownership", "pair %d shares history, seed, cache key or cache epoch" % idx)
    _tneed(len(all_h) == len(set(all_h)) and len(all_s) == len(set(all_s))
           and len(all_k) == len(set(all_k)), "ownership",
           "ownership identity is reused across pairs or arms")
    obj = {"schema": "d318-ownership/1", "rows": rows}
    return obj, canonical_sha(obj)


def _timing_from_decision(dec, workload):
    """Extract and verify the local monotonic integer-ns pair timing axis."""
    pairs = dec.get("pairs")
    interrupt = workload["interruption_ns"]
    rows = []
    prev_end = None
    for idx, res in enumerate(pairs):
        _tneed(type(res) is dict and res.get("pair") == idx, "timing",
               "pair %d timing is out of order" % idx)
        order = res.get("order")
        want = "AB" if idx % 2 == 0 else "BA"
        _tneed(order == want, "timing", "pair %d order %r != %r" % (idx, order, want))
        obs = res.get("observed_interruption_ns")
        _tneed(type(obs) is int and obs >= interrupt, "timing",
               "pair %d observed interruption %r is below %d" % (idx, obs, interrupt))
        arms = {}
        for side in ("baseline", "candidate"):
            an = res.get(side)
            _tneed(type(an) is dict and an.get("gates", {}).get("single_domain") is True,
                   "timing", "pair %d %s is not on one clock domain" % (idx, side))
            vals = {}
            for key in ("min_event_ns", "max_event_ns", "declared_duration_ns",
                        "total_step_time_ns"):
                _tneed(type(an.get(key)) is int, "timing",
                       "pair %d %s %s is not an integer" % (idx, side, key))
                vals[key] = an[key]
            _tneed(vals["min_event_ns"] <= vals["max_event_ns"]
                   <= vals["declared_duration_ns"], "timing",
                   "pair %d %s event span is outside its declared duration" % (idx, side))
            streams = an.get("streams")
            _tneed(type(streams) is list and len(streams) == workload["streams"],
                   "timing", "pair %d %s stream timeline is incomplete" % (idx, side))
            srows = []
            for s in streams:
                _tneed(type(s) is dict and type(s.get("stream")) is int
                       and type(s.get("active_start_ns")) is int
                       and type(s.get("active_end_ns")) is int
                       and vals["min_event_ns"] <= s["active_start_ns"]
                       < s["active_end_ns"] <= vals["max_event_ns"],
                       "timing", "pair %d %s stream interval is invalid" % (idx, side))
                srows.append({"stream": s["stream"],
                              "active_start_ns": s["active_start_ns"],
                              "active_end_ns": s["active_end_ns"]})
            arms[side] = {"min_event_ns": vals["min_event_ns"],
                          "max_event_ns": vals["max_event_ns"],
                          "declared_duration_ns": vals["declared_duration_ns"],
                          "total_step_time_ns": vals["total_step_time_ns"],
                          "streams": srows}
        b, c = arms["baseline"], arms["candidate"]
        if order == "AB":
            gap = c["min_event_ns"] - b["max_event_ns"]
        else:
            gap = b["min_event_ns"] - c["max_event_ns"]
        _tneed(gap == obs and gap >= interrupt, "timing",
               "pair %d arm gap %d does not equal the declared interruption" % (idx, gap))
        p_start = min(b["min_event_ns"], c["min_event_ns"])
        p_end = max(b["max_event_ns"], c["max_event_ns"])
        if prev_end is not None:
            _tneed(p_start - prev_end >= interrupt, "timing",
                   "pair %d starts only %d ns after pair %d"
                   % (idx, p_start - prev_end, idx - 1))
        prev_end = p_end
        rows.append({"pair": idx, "order": order,
                     "observed_interruption_ns": obs,
                     "baseline": b, "candidate": c})
    obj = {"schema": "d318-timing/1",
           "clock_axis": "local_monotonic_integer_ns",
           "interruption_ns": interrupt, "pairs": rows}
    return obj, canonical_sha(obj)


def _workload_from_sealed(ctx, ev):
    profile = ev.get("candidate_profile")
    merged = G.merged_profile(profile)
    work = ev.get("work_target")
    _tneed(type(work) is int and work == G.matched_work(profile), "workload",
           "sealed work target does not match the declared profile")
    _tneed(ev.get("pairs") == ctx.rules["plan"]["pairs"], "workload",
           "sealed pair count is not the frozen plan")
    recipe = ev.get("recipe")
    order = pair_schedule(recipe)
    balance = {"AB": sum(1 for x in order if x["order"] == "AB"),
               "BA": sum(1 for x in order if x["order"] == "BA")}
    _tneed(balance == ctx.rules["plan"]["required_order_balance"], "workload",
           "sealed pair order balance is not the frozen plan balance")
    counts = ev.get("stream_counts")
    _tneed(type(counts) is list and len(counts) == merged["streams"]
           and [c[0] for c in counts] == list(range(merged["streams"]))
           and all(type(c) is list and len(c) == 4
                   and all(type(x) is int and x >= 0 for x in c) for c in counts),
           "workload", "sealed stream counts do not cover the declared streams")
    _tneed(ev.get("n_records") == 2 * ev["pairs"] * len(counts), "workload",
           "sealed record count does not equal matched arm-stream rows")
    wl = {
        "schema": "d318-workload/1",
        "pairs": ev["pairs"],
        "candidate_profile": dict(profile or {}),
        "merged_profile": {k: (list(v) if isinstance(v, tuple) else v)
                           for k, v in merged.items()},
        "profile_digest": canonical_sha(merged),
        "recipe_digest": canonical_sha(recipe),
        "pair_order": order,
        "pair_order_digest": canonical_sha(order),
        "order_balance": balance,
        "interruption_ns": ev.get("interruption_ns"),
        "work_target": work,
        "streams": merged["streams"],
        "steps": merged["steps"],
        "commits_cycle": list(merged["commits_cycle"]),
        "history_tokens": merged["history_tokens"],
        "stream_counts": counts,
        "n_records": ev["n_records"],
        "results_digest": ev.get("results_digest"),
    }
    return wl


def _validate_decision_workload(dec, wl, *, negative=False):
    check_results = not negative
    _tneed(dec.get("negative_control") is negative, "workload",
           "decision negative_control flag is wrong")
    plan = dec.get("plan") or {}
    _tneed(plan.get("pairs") == wl["pairs"]
           and plan.get("interruption_ns") == wl["interruption_ns"]
           and G.strict_equal(plan.get("order_balance"), wl["order_balance"]),
           "workload", "decision plan differs from the sealed trial workload")
    pairs = dec.get("pairs")
    _tneed(type(pairs) is list and len(pairs) == wl["pairs"], "workload",
           "decision pair list has the wrong length")
    for idx, res in enumerate(pairs):
        _tneed(type(res) is dict and res.get("pair") == idx, "workload",
               "decision pair %d is out of order" % idx)
        for side in ("baseline", "candidate"):
            an = res.get(side)
            _tneed(type(an) is dict and an.get("status") == "ok"
                   and an.get("steps") == wl["steps"]
                   and an.get("declared_streams") == wl["streams"]
                   and an.get("declared_history_tokens")
                   == [wl["history_tokens"]] * wl["streams"]
                   and an.get("total_commits") == wl["work_target"] * wl["streams"],
                   "workload", "pair %d %s does not match matched work/profile" % (idx, side))
            streams = an.get("streams")
            _tneed(type(streams) is list and len(streams) == wl["streams"], "workload",
                   "pair %d %s stream table is incomplete" % (idx, side))
            for s in streams:
                _tneed(type(s) is dict
                       and s.get("delivered_tokens") == wl["work_target"]
                       and s.get("committed_tokens") == wl["work_target"],
                       "workload", "pair %d %s stream delivered wrong work" % (idx, side))
    if check_results:
        proj = sha(G.canonical(G.results_projection(pairs)))
        _tneed(proj == wl["results_digest"], "workload",
               "decision pair projection digest differs from the sealed result")


def _extract_path_a_artifacts(ctx, arm, run_group, root, neg, cand, core):
    """Validate both genuine md1 decisions/journals and emit one path-A proof."""
    neg_dir, cand_dir = Path(root) / "negative", Path(root) / "candidate"
    wl = core["workload"]
    pins = core["pins"]
    _tneed(neg.get("outcome") == "no_change", "path_a_negative_control",
           "path A negative control reported %r" % (neg.get("outcome"),))
    _tneed(neg.get("run_id") == run_group + "-A-neg", "run_group",
           "path A negative run id %r is not derived from run group" % neg.get("run_id"))
    _tneed(cand.get("run_id") == run_group + "-A", "run_group",
           "path A candidate run id %r is not derived from run group" % cand.get("run_id"))
    _tneed(cand.get("candidate_arm") == arm and neg.get("candidate_arm") == arm, "arm",
           "path A decisions are not for arm %r" % arm)
    for label, dec in (("negative", neg), ("candidate", cand)):
        _tneed(dec.get("manifest_self_sha256") == pins["manifest_self"]
               and dec.get("decision_rules_sha256") == pins["decision_rules"],
               "pins", "path A %s decision pins differ from the trial pins" % label)
    _validate_decision_workload(cand, wl)
    _validate_decision_workload(neg, wl, negative=True)
    neg_ai, cand_ai = neg.get("arm_identity") or {}, cand.get("arm_identity") or {}
    _tneed(neg_ai.get("original_tree_sha256") == pins["reference"]
           and neg_ai.get("candidate_tree_sha256") == pins["reference"]
           and neg_ai.get("candidate_role") == "negative_control",
           "pins.reference", "path A negative control is not against the reference pin")
    _tneed(cand_ai.get("original_tree_sha256") == pins["reference"],
           "pins.reference", "path A candidate tree is not compared against the reference pin")
    _tneed(cand_ai.get("candidate_tree_sha256") == pins["candidate"]
           and cand_ai.get("candidate_role") == pins["candidate_role"],
           "pins.candidate", "path A candidate decision pin/role differs from the manifest")
    for idx, res in enumerate(cand["pairs"]):
        b, c = res["baseline"], res["candidate"]
        _tneed(b.get("tree_sha256") == b.get("expected_tree_sha256") == pins["reference"],
               "pins.reference", "path A pair %d baseline tree pin differs" % idx)
        _tneed(c.get("tree_sha256") == c.get("expected_tree_sha256") == pins["candidate"],
               "pins.candidate", "path A pair %d candidate tree pin differs" % idx)
        _tneed(neg["pairs"][idx]["baseline"].get("tree_sha256") == pins["reference"]
               and neg["pairs"][idx]["candidate"].get("tree_sha256") == pins["reference"],
               "pins.reference", "path A negative pair %d tree pins differ" % idx)
    own, own_digest = _ownership_from_decision(cand)
    timing, timing_digest = _timing_from_decision(cand, wl)
    _tneed(own_digest == core["ownership_digest"], "ownership",
           "path A ownership digest differs from sealed path B")
    _tneed(timing_digest == core["timing_digest"], "timing",
           "path A timing digest differs from sealed path B")
    # path A journals must be strictly closed and carry no aborted marker
    art = {}
    rollback = dict(core["rollback"])
    for label, out_dir in (("candidate", cand_dir), ("negative", neg_dir)):
        jpath, dpath = out_dir / "journal.jsonl", out_dir / "decision.json"
        closed, jproblems, _count = mc.journal_state(jpath)
        _tneed(closed and not jproblems, "rollback",
               "path A %s journal is not strictly closed: %s"
               % (label, "; ".join(jproblems[:2])))
        raw_j = jpath.read_bytes()
        labels = []
        for line in raw_j.splitlines():
            obj = G.strict_loads(line, "trial_identity")
            _tneed(type(obj) is dict and type(obj.get("type")) is str, "rollback",
                   "path A %s journal has a non-object record" % label)
            labels.append(obj["type"])
        _tneed("attempt_interrupted" not in labels, "rollback",
               "path A %s journal carries an aborted-attempt marker" % label)
        _tneed("run_open" in labels and "run_close" in labels, "rollback",
               "path A %s journal is incomplete" % label)
        _tneed(dpath.is_file(), "path_a_artifacts",
                "path A %s decision file is missing" % label)
        art[label + "_decision"] = sha(dpath.read_bytes())
        art[label + "_journal"] = sha(raw_j)
    p = {
        "schema": PATH_A_PROOF_SCHEMA,
        "entry": "md1_controller.run_comparison",
        "status": "complete",
        "run_group": run_group,
        "arm": arm,
        "epoch": core["epoch"],
        "attempt_seq": core["attempt_seq"],
        "core_digest": core["core_digest"],
        "pins": dict(core["pins"]),
        "workload_digest": core["workload_digest"],
        "ownership_digest": own_digest,
        "timing_digest": timing_digest,
        "rollback_digest": canonical_sha(rollback),
        "attempt_sequence_digest": core["attempt_sequence_digest"],
        "run_ids": {"candidate": cand["run_id"], "negative": neg["run_id"]},
        "path_a_candidate_closed": True,
        "path_a_negative_closed": True,
        "path_a_aborted_markers": 0,
        "artifact_digest": canonical_sha(art),
        "artifacts": art,
    }
    return {"ok": True, "proof": p, "ownership": own, "timing": timing}


def _rollback_from_sealed(attempt_dir, ev, meta, prior_records, attempt_seq):
    lines = _read_lines(Path(attempt_dir) / "attempt.jsonl")
    labelled = [(_label_line(raw), raw) for raw in lines]
    labels = [x[0] for x in labelled]
    _tneed("attempt_interrupted" not in labels, "rollback",
           "final attempt journal carries an interruption marker")
    _tneed(labels.count("rollback") == 1 and labels.count("restored") == 3
           and labels.count("readback") == 3 and labels.count("sealed") == 1
           and labels.count("close") == 1, "rollback",
           "final attempt rollback/restored/readback/sealed chain is incomplete")
    restored, readback = [], []
    for lab, raw in labelled:
        rec = G.strict_loads(raw, "trial_identity")
        if lab == "rollback":
            _tneed(len(rec) == 4 and rec[3] == "base", "rollback",
                   "rollback intent is not bound to base")
        elif lab in ("restored", "readback"):
            _tneed(len(rec) == 5 and type(rec[3]) is int and rec[4] == "base",
                   "rollback", "rollback restore/readback record is malformed")
            (restored if lab == "restored" else readback).append(rec[3])
    _tneed(sorted(restored) == [0, 1, 2] and sorted(readback) == [0, 1, 2], "rollback",
           "rollback did not restore and read back all three ranks")
    chain_digest = sha(b"".join(raw for lab, raw in labelled
                                if lab in ("rollback", "restored", "readback",
                                           "sealed", "close")))
    rec_lines = []
    if attempt_seq > 1:
        _tneed(len(lines) >= 6, "rollback", "epoch > 1 has no recovery proof prefix")
        for raw in lines[:6]:
            rec = G.strict_loads(raw, "trial_identity")
            _tneed(type(rec) is list and len(rec) == 6
                   and rec[0] in G.RECOVERY_STAGES and rec[5] == "base"
                   and rec[1] == attempt_seq - 1 and rec[3] == attempt_seq,
                   "rollback", "recovery proof prefix is malformed")
        rec_lines = list(lines[:6])
    prev_md4 = ev.get("previous_cut")
    prereq = list(meta.get("prerequisites", []))
    obs_cut = meta.get("previous_cut")
    if attempt_seq == 1:
        _tneed(prev_md4 is None and not prereq and obs_cut is None, "rollback",
               "epoch 1 carries a stale rollback cut or prerequisite")
    else:
        _tneed(prior_records, "rollback", "recovery attempt lacks prior sequence")
        last = prior_records[-1]
        _tneed(prev_md4 == last["attempt_digest"], "rollback",
               "sealed previous_cut is not the prior attempt digest")
        _tneed(prereq == [last["observer_interrupt_digest"]], "rollback",
               "observer prerequisite is not the prior interrupt receipt")
        _tneed(obs_cut == last["observer_receipt_digest"], "rollback",
               "observer previous_cut is not the prior receipt artifact digest")
    rb = {
        "schema": "d318-rollback/1",
        "state": "complete",
        "attempt_seq": attempt_seq,
        "rollback_label": "base",
        "restored_ranks": sorted(restored),
        "readback_ranks": sorted(readback),
        "rollback_chain_digest": chain_digest,
        "recovery_lines_digest": sha(b"".join(rec_lines)) if rec_lines else None,
        "previous_cut_md4": prev_md4,
        "observer_prerequisite": prereq[0] if prereq else None,
        "observer_previous_cut": obs_cut,
        "path_a_candidate_closed": True,
        "path_a_negative_closed": True,
        "path_a_aborted_markers": 0,
    }
    return rb


def _build_trial_core(ctx, *, run_group, arm, strongest_arm, epoch, attempt_seq,
                      last_attempt_seq, prior_records, attempt_dir, sealed, ev,
                      expected_meta):
    pins = trial_pins(ctx, arm, strongest_arm)
    _tneed(sealed.get("ok") is True, "sealed_evidence",
           "sealed md4 identity is invalid: %s" % (sealed.get("problems"),))
    _tneed(sealed.get("arm") == arm and sealed.get("epoch") == epoch
           and sealed.get("run_id") == run_group, "sealed_evidence",
           "sealed md4 arm/epoch/run group differs from the trial")
    _tneed(ev.get("schema") == G.SCHEMA and ev.get("run_id") == run_group
           and ev.get("arm") == arm and ev.get("epoch") == epoch, "sealed_evidence",
           "sealed evidence is not this trial attempt")
    for key, want in (("manifest_file_sha256", pins["manifest_file"]),
                      ("rules_file_sha256", pins["rules_file"]),
                      ("manifest_self_sha256", pins["manifest_self"]),
                      ("decision_rules_sha256", pins["decision_rules"]),
                      ("a114_manifest_pin", pins["a114_manifest"]),
                      ("a114_events_pin", pins["a114_events"])):
        _tneed(ev.get(key) == want, "pins." + key,
               "sealed %s %r != frozen %r" % (key, ev.get(key), want))
    wl = _workload_from_sealed(ctx, ev)
    cand_path = Path(attempt_dir) / "candidate" / "decision.json"
    _tneed(cand_path.is_file(), "sealed_evidence", "sealed candidate decision is missing")
    cand_dec = G.strict_loads(cand_path.read_bytes(), "trial_identity")
    _tneed(cand_dec.get("run_id") == run_group
           and cand_dec.get("candidate_arm") == arm
           and cand_dec.get("negative_control") is False
           and cand_dec.get("manifest_self_sha256") == pins["manifest_self"]
           and cand_dec.get("decision_rules_sha256") == pins["decision_rules"],
           "sealed_evidence", "sealed candidate decision pins/run/arm differ")
    ai = cand_dec.get("arm_identity") or {}
    _tneed(ai.get("original_tree_sha256") == pins["reference"]
           and ai.get("candidate_tree_sha256") == pins["candidate"]
           and ai.get("candidate_role") == pins["candidate_role"], "pins.candidate",
           "sealed decision reference/candidate pin differs")
    _validate_decision_workload(cand_dec, wl)
    own, own_digest = _ownership_from_decision(cand_dec)
    timing, timing_digest = _timing_from_decision(cand_dec, wl)
    for idx, res in enumerate(cand_dec["pairs"]):
        _tneed(res["baseline"].get("tree_sha256") == pins["reference"],
               "pins.reference", "sealed pair %d baseline tree pin differs" % idx)
        _tneed(res["candidate"].get("tree_sha256") == pins["candidate"],
               "pins.candidate", "sealed pair %d candidate tree pin differs" % idx)
    rb = _rollback_from_sealed(attempt_dir, ev, expected_meta, prior_records, attempt_seq)
    seq_desc = list(prior_records) + [{
        "seq": attempt_seq, "epoch": epoch, "arm": arm, "status": "sealed",
        "attempt_id": sealed["attempt_id"], "md4_attempt_id": ev.get("attempt_id"),
        "controller_id": sealed["controller_id"],
        "attempt_digest": sealed["attempt_dir_digest"],
        "evidence_digest": sealed["evidence_digest"],
    }]
    core = {
        "schema": TRIAL_SCHEMA,
        "run_group": run_group,
        "arm": arm,
        "strongest_arm": pins["strongest_arm"],
        "epoch": epoch,
        "attempt_seq": attempt_seq,
        "last_attempt_seq": last_attempt_seq,
        "pins": pins,
        "pins_digest": canonical_sha(pins),
        "attempt_sequence": seq_desc,
        "attempt_sequence_digest": canonical_sha(seq_desc),
        "workload": wl,
        "workload_digest": canonical_sha(wl),
        "ownership": own,
        "ownership_digest": own_digest,
        "timing_axis": timing,
        "timing_digest": timing_digest,
        "rollback": rb,
        "rollback_digest": canonical_sha(rb),
    }
    core["core_digest"] = canonical_sha({k: v for k, v in core.items()
                                         if k != "core_digest"})
    return core


def _path_a_proof(ctx, *, arm, run_group, root, neg, cand, core):
    try:
        res = _extract_path_a_artifacts(ctx, arm, run_group, root, neg, cand, core)
        return res
    except TrialInvalid as exc:
        return {"ok": False, "problems": [[exc.field, exc.detail]],
                "first_mismatch": [exc.field, exc.detail]}
    except Exception as exc:
        return {"ok": False, "problems": [["path_a", str(exc)[:240]]],
                "first_mismatch": ["path_a", str(exc)[:240]]}


def _path_b_proof(sealed, joined_res, ctx, core, attempt_seq):
    """Build the path-B proof after D286 joined identity has accepted the close."""
    _tneed(joined_res.get("eligible") is True, "d239",
           "observer close is not eligible")
    joined = joined_res.get("joined_identity")
    _tneed(type(joined) is dict and joined.get("ok") is True, "d239",
           "D286 joined identity did not accept the observer close")
    meta = joined.get("receipt") or {}
    _tneed(meta.get("arm") == core["arm"] and meta.get("epoch") == core["epoch"]
           and meta.get("controller_id") == sealed["controller_id"]
           and meta.get("attempt_id") == sealed["attempt_id"], "d239",
           "observer receipt metadata differs from the sealed attempt")
    rb = core["rollback"]
    _tneed(list(meta.get("prerequisites", []))
           == ([rb["observer_prerequisite"]] if rb["observer_prerequisite"] else [])
           and meta.get("previous_cut") == rb["observer_previous_cut"], "rollback",
           "observer receipt prerequisite/previous cut differs from the trial chain")
    close_digest = joined_res.get("close_digest") or (joined.get("compared", {})
                                                      .get("receipt", {})
                                                      .get("observer_close_digest"))
    art = {
        "sealed_identity_digest": sealed.get("sealed_identity_digest"),
        "attempt_dir_digest": sealed.get("attempt_dir_digest"),
        "evidence_digest": sealed.get("evidence_digest"),
        "controller_id": sealed.get("controller_id"),
        "attempt_id": sealed.get("attempt_id"),
        "receipt_artifact_digest": joined_res.get("artifact_digest")
        or joined.get("compared", {}).get("receipt", {}).get("artifact_digest"),
        "receipt_evidence_digest": joined.get("compared", {}).get("receipt", {})
        .get("evidence_digest"),
        "observer_close_digest": close_digest,
    }
    p = {
        "schema": PATH_B_PROOF_SCHEMA,
        "entry": "md4_gate.run_attempt+replay+d239",
        "status": "complete",
        "run_group": core["run_group"],
        "arm": core["arm"],
        "epoch": core["epoch"],
        "attempt_seq": attempt_seq,
        "core_digest": core["core_digest"],
        "pins": dict(core["pins"]),
        "workload_digest": core["workload_digest"],
        "ownership_digest": core["ownership_digest"],
        "timing_digest": core["timing_digest"],
        "rollback_digest": core["rollback_digest"],
        "attempt_sequence_digest": core["attempt_sequence_digest"],
        "sealed_identity_digest": sealed.get("sealed_identity_digest"),
        "controller_id": sealed.get("controller_id"),
        "attempt_id": sealed.get("attempt_id"),
        "attempt_dir_digest": sealed.get("attempt_dir_digest"),
        "evidence_digest": sealed.get("evidence_digest"),
        "observer": {
            "eligible": True,
            "close_digest": close_digest,
            "artifact_digest": joined_res.get("artifact_digest"),
            "joined_ok": True,
        },
        "artifact_digest": canonical_sha(art),
        "artifacts": art,
    }
    return p


def check_trial_proofs(core, path_a, path_b):
    """Require both genuine entry proofs to carry the exact same trial identity."""
    out = {"ok": False, "problems": [], "first_mismatch": None,
           "trial_identity_digest": None}

    def bad(field, detail):
        out["problems"].append([field, str(detail)[:300]])
        if out["first_mismatch"] is None:
            out["first_mismatch"] = [field, str(detail)[:300]]

    try:
        _tneed(type(core) is dict and core.get("schema") == TRIAL_SCHEMA,
               "trial_identity", "core trial identity is missing or wrong schema")
        _tneed(type(path_a) is dict and path_a.get("schema") == PATH_A_PROOF_SCHEMA
               and path_a.get("entry") == "md1_controller.run_comparison"
               and path_a.get("status") == "complete", "path_a",
               "path A proof is missing or not complete")
        _tneed(type(path_b) is dict and path_b.get("schema") == PATH_B_PROOF_SCHEMA
               and path_b.get("entry") == "md4_gate.run_attempt+replay+d239"
               and path_b.get("status") == "complete", "path_b",
               "path B proof is missing or not complete")
        core_digest = canonical_sha({k: v for k, v in core.items()
                                     if k not in ("core_digest",)})
        _tneed(core_digest == core.get("core_digest"), "core_digest",
               "core digest does not match the canonical trial identity")
        for label, p in (("path_a", path_a), ("path_b", path_b)):
            _tneed(p.get("core_digest") == core_digest, label + ".core_digest",
                   "%s proof carries a stale core digest" % label)
            for key in ("pins", "pins_digest", "workload_digest", "ownership_digest",
                        "timing_digest", "rollback_digest", "attempt_sequence_digest"):
                if key in p:
                    _tneed(G.strict_equal(p[key], core[key]), label + "." + key,
                           "%s proof %s differs from the trial identity" % (label, key))
            for key in ("run_group", "arm", "epoch", "attempt_seq"):
                _tneed(p.get(key) == core.get(key), label + "." + key,
                       "%s proof %s differs from the trial identity" % (label, key))
            _tneed(G.is_hex64(p.get("artifact_digest")), label + ".artifact_digest",
                   "%s proof artifact digest is missing" % label)
        ra, rb = path_a.get("rollback_digest"), path_b.get("rollback_digest")
        _tneed(ra == rb == core["rollback_digest"], "rollback",
               "both paths do not carry the same rollback identity")
        expected = canonical_sha({
            "core_digest": core_digest,
            "path_a_artifact_digest": path_a.get("artifact_digest"),
            "path_b_artifact_digest": path_b.get("artifact_digest"),
        })
        out["trial_identity_digest"] = expected
        _tneed(path_a.get("trial_identity_digest") == expected, "path_a",
               "path A receipt is stale: trial identity digest differs")
        _tneed(path_b.get("trial_identity_digest") == expected, "path_b",
               "path B receipt is stale: trial identity digest differs")
        _tneed(path_a.get("trial_identity_digest")
               == path_b.get("trial_identity_digest"), "trial_identity",
               "the two eligibility paths do not carry the same trial identity")
        out["ok"] = True
        return out
    except TrialInvalid as exc:
        bad(exc.field, exc.detail)
        return out


def _finalize_trial_proofs(core, path_a, path_b):
    core_digest = core.get("core_digest")
    digest = canonical_sha({
        "core_digest": core_digest,
        "path_a_artifact_digest": path_a.get("artifact_digest"),
        "path_b_artifact_digest": path_b.get("artifact_digest"),
    })
    path_a["trial_identity_digest"] = digest
    path_b["trial_identity_digest"] = digest
    chk = check_trial_proofs(core, path_a, path_b)
    return digest, chk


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
                 journal_mutator=None, sealed_mutator=None, trial=None):
    """The only path that can produce an entry."""
    profile = dict(profile or {})
    arm = (trial.get("arm", ARM) if type(trial) is dict else ARM)
    trial_ctx = None
    trial_state = None
    if trial is not None:
        lpath = (Path(getattr(ledger, "path", ledger)) if ledger is not None else None)
        trial_ctx = trial_precheck(ctx, trial, epoch=epoch, arm=arm,
                                   run_group=run_id, ledger=lpath,
                                   previous_cut=previous_cut, proof=proof,
                                   interrupted_dir=interrupted_dir,
                                   prerequisites=prerequisites,
                                   observer_cut=observer_cut)
        if request_close is not True:
            trial_ctx = {"ok": False, "problems": [["incomplete",
                                                   "final attempt close is not requested"]],
                         "first_mismatch": ["incomplete",
                                            "final attempt close is not requested"]}
        if not trial_ctx.get("ok"):
            fm = trial_ctx.get("first_mismatch") or ["trial", "trial identity is invalid"]
            case.deny("trial_identity", "%s: %s" % (fm[0], fm[1]))
            case.trial_state = {"ok": False, "problems": trial_ctx.get("problems", []),
                                "first_mismatch": fm}
            return None
        previous_cut = trial_ctx["previous_cut"]
        proof = trial_ctx["proof"]
        interrupted_dir = trial_ctx["interrupted_dir"]
        prerequisites = trial_ctx["prerequisites"]
        observer_cut = trial_ctx["observer_cut"]
    root = fresh(root)
    attempt_dir = root / "attempt"
    t0 = time.perf_counter()
    try:
        out = G.run_attempt(ctx, arm, attempt_dir, epoch, previous_cut=previous_cut,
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
        rep = G.replay(ctx, attempt_dir, interrupted_dir, epoch, arm)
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
    sealed_pre = None
    core = None
    path_a_res = None
    if trial_ctx is not None:
        try:
            sealed_pre = sealed_identity(attempt_dir)
            expected_meta = F.make_metadata(
                sealed_pre.get("controller_id", ""), sealed_pre.get("attempt_id", ""),
                arm=arm, epoch=epoch, prerequisites=list(prerequisites),
                previous_cut=observer_cut)
            core = _build_trial_core(
                ctx, run_group=run_id, arm=arm,
                strongest_arm=trial_ctx["pins"]["strongest_arm"], epoch=epoch,
                attempt_seq=trial_ctx["attempt_seq"],
                last_attempt_seq=trial_ctx["last_attempt_seq"],
                prior_records=trial_ctx["prior_records"], attempt_dir=attempt_dir,
                sealed=sealed_pre, ev=ev, expected_meta=expected_meta)
        except TrialInvalid as exc:
            case.deny("trial_identity", "%s: %s" % (exc.field, exc.detail))
            case.trial_state = {"ok": False,
                                "problems": [[exc.field, exc.detail]],
                                "first_mismatch": [exc.field, exc.detail]}
            return None

    # ---- path A: the md1 controller entry, driven directly -------------------
    t0 = time.perf_counter()
    aroot = root / "path_a"
    neg = mc.run_comparison(ctx.manifest, ctx.rules, arm, aroot / "negative", None,
                            mc.DEFAULT_INTERRUPTION_NS, negative=True,
                            pairs=ctx.rules["plan"]["pairs"], run_id=run_id + "-A-neg")
    cand = mc.run_comparison(ctx.manifest, ctx.rules, arm, aroot / "candidate",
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
    if core is not None:
        path_a_res = _path_a_proof(ctx, arm=arm, run_group=run_id, root=aroot,
                                   neg=neg, cand=cand, core=core)
        if not path_a_res.get("ok"):
            fm = path_a_res.get("first_mismatch") or ["path_a", "path A proof failed"]
            case.deny("trial_identity", "%s: %s" % (fm[0], fm[1]))
            case.trial_state = {"ok": False,
                                "problems": path_a_res.get("problems", []),
                                "first_mismatch": fm}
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
    derived = G.derive(ctx, arm, ev["recipe"], work)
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
    sealed = sealed_pre if sealed_pre is not None else sealed_identity(attempt_dir)
    controller_id, att_id = sealed["controller_id"], sealed["attempt_id"]
    if identity_override is not None:
        controller_id, att_id = identity_override
    metadata = F.make_metadata(controller_id, att_id,
                               arm=sealed.get("arm", arm),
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
    path_b_proof = None
    if trial_ctx is not None:
        try:
            path_b_proof = _path_b_proof(sealed, res, ctx, core,
                                         trial_ctx["attempt_seq"])
        except TrialInvalid as exc:
            case.deny("trial_identity", "%s: %s" % (exc.field, exc.detail))
            case.trial_state = {"ok": False,
                                "problems": [[exc.field, exc.detail]],
                                "first_mismatch": [exc.field, exc.detail]}
            return None
        digest, chk = _finalize_trial_proofs(core, path_a_res["proof"],
                                             path_b_proof)
        if not chk.get("ok"):
            fm = chk.get("first_mismatch") or ["trial_identity",
                                               "two paths do not share one identity"]
            case.deny("trial_identity", "%s: %s" % (fm[0], fm[1]))
            case.trial_state = {"ok": False, "problems": chk.get("problems", []),
                                "first_mismatch": fm, "core": core,
                                "path_a": path_a_res["proof"],
                                "path_b": path_b_proof}
            return None
        trial_state = {
            "ok": True,
            "trial_identity_digest": digest,
            "core_digest": core["core_digest"],
            "core": core,
            "path_a": path_a_res["proof"],
            "path_b": path_b_proof,
            "check": chk,
        }
        case.trial_state = trial_state

    case.entry = {
        "schema": "md7-integrated-entry/1",
        "case": case.name,
        "arm": arm,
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
    if trial_state is not None:
        core = trial_state["core"]
        case.entry["trial_identity_digest"] = trial_state["trial_identity_digest"]
        case.entry["trial_identity"] = {
            "core_digest": core["core_digest"],
            "run_group": core["run_group"],
            "arm": core["arm"],
            "strongest_arm": core["strongest_arm"],
            "epoch": core["epoch"],
            "attempt_seq": core["attempt_seq"],
            "pins_digest": core["pins_digest"],
            "workload_digest": core["workload_digest"],
            "ownership_digest": core["ownership_digest"],
            "timing_digest": core["timing_digest"],
            "rollback_digest": core["rollback_digest"],
            "attempt_sequence_digest": core["attempt_sequence_digest"],
            "path_a_artifact_digest": trial_state["path_a"]["artifact_digest"],
            "path_b_artifact_digest": trial_state["path_b"]["artifact_digest"],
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
