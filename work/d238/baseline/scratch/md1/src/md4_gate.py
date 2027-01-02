#!/usr/bin/env python3
"""md4 integrated gate: frozen md1 manifest and interruption controller, a114
irreversible-failure rules, and d133 repeat-level paired evidence.

Fixture-only. It opens no socket, spawns no process, touches no device, service or
target, and reads no workload. Every number it produces is a property of a synthetic
fixture. It never emits a hardware speed or primary claim.

An attempt is one epoch of the comparison. An interrupted attempt is irreversible: it
can never be resumed, and its prefix can never be used as a decision. A later epoch
needs the six a114 recovery receipts bound to the digest of the interrupted prefix, the
old epoch and the new epoch, the interrupted attempt directory itself, and then a full
fresh campaign. The decision metric is d133's repeat-level paired log ratio over
complete matched work; pooled-token, engine and rollback-credit rivals are reported for
contrast only and never decide.

Every persisted byte is re-proved on replay. The evidence is parsed under a closed typed
schema that refuses duplicate keys and nonfinite numbers; one canonical plan is rebuilt
from the frozen inputs and both estimators consume it; the re-derived arm observations
must equal the ones md1 recorded, including step time, spans and per-stream delivery;
the sealed md1 arm journals and their terminal dispositions are bound to the attempt;
and the whole evidence object is compared field by field against an independently
regenerated one. Replay writes only to disposable output, so a sealed attempt directory
is never mutated by its own verification.

Gate attribution. No gate name is added, because the rehearsal harness asserts that
every declared gate was observed firing. New checks are attributed as follows:

* pair predicates, prefill input identity, declared matched work, terminal status and
  per-step work conservation -> ``matched_work``;
* canonical plan, placement schedule, estimator identity, attempt identity -> ``recipe_binding``;
* closed typed schema, exact inventory, sealed journal binding, whole-evidence
  regeneration -> ``replay``;
* predecessor identity, prefix, epoch adjacency and presence -> ``recovery_proof``;
* externally expected manifest and rules digests -> ``manifest`` and ``rules``.

Known limit (F6). An attempt interrupted after its seal plus one deterministic close is
byte-identical to a completed attempt. No local rehash of identical bytes can separate
those two histories, so a replay result is structural consistency only and never an
advance; the returned record says so explicitly.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import md1_controller as mc
import md1_fixture as fx

SCHEMA = "md4-integrated-attempt/2"
KEY_PHASE = "attempt"
RANKS = (0, 1, 2)
RECOVERY_STAGES = ("recover", "verify_base")
STOP_STAGES = ("open", "start", "negative", "candidate", "evidence", "sealed")
MUTATIONS = ("reverse_stream", "drop_kind", "dup_kind", "set_domain", "set_observation")

MAX_RECORDS = 4096
MAX_RECORD_BYTES = 512
MAX_JOURNAL_BYTES = 2 * 1024 * 1024
MAX_EVIDENCE_BYTES = 4 * 1024 * 1024
MAX_MUTATIONS = 8
MAX_CYCLE = 64
MAX_PERIOD_NS = 10 ** 12
MAX_TEXT = 256
IDENTITY_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
# Mirrors the violation vocabulary md1_fixture accepts; the fixture stays the authority.
VIOLATIONS = ("shared_history", "cross_arm_cache", "overrun", "short_headroom",
              "restore_failed", "censored", "missing_field", "stall",
              "identity_mismatch", "domain_mix", "no_completion")
LIFECYCLE = ("arrival", "queue", "prefix_lookup", "prefill_begin", "prefill_end",
             "first_engine_token", "completion")
STEP_SINGLETONS = ("proposal_offer", "realized_draft", "verification", "accepted_prefix",
                   "callback", "client_receipt")
MUTATION_FIELDS = ("op", "arm", "stream", "kind", "index", "domain", "observation")
SEALED_FILES = frozenset({"attempt.jsonl", "evidence.json",
                          "negative/journal.jsonl", "negative/decision.json",
                          "candidate/journal.jsonl", "candidate/decision.json"})
PREDECESSOR_FILES = frozenset({"attempt.jsonl", "evidence.json",
                               "negative/journal.jsonl", "negative/decision.json",
                               "candidate/journal.jsonl", "candidate/decision.json"})

VENDOR_PINS = {
    "a114/adjudicate.py": "d9040522f414003a8136554dc92f056d950e7c1213b44761c5f95b5c1b2d3ba8",
    "a114/rehearse.py": "2c92608ff4f0f9bbc797e14feb411a4e851f82148bb6e9c34345096551547272",
    "d133/oracle.py": "71c76063e7af980473ed726c414b10e4d9f82dfb4f028b9b8ab50b64bf74c7a5",
    "d133/test_oracle.py": "8d8100d82db7eac31de0d1155315cd86def4c45216fa5b2b3d6a45324b92d7a9",
}

CLAIMS = {
    "status": "synthetic_only",
    "authorized": False,
    "hardware_speed": None,
    "primary": False,
    "evidence_level": "L2",
    "reason": "fixture-only integrated gate; no checkpoint, target, per-token client tape "
              "or strongest qualified reference exists",
}

# Every gate this module can refuse on. The rehearsal asserts that each one fires.
GATES = (
    "manifest", "rules", "vendor_pins", "source_audit",
    "epoch", "recovery_proof", "no_resume",
    "chain", "terminal_close",
    "negative_control", "md1_outcome", "recipe_binding",
    "matched_work", "cross_arm_domain", "cross_arm_path",
    "event_order", "event_ordinals",
    "paired_adequate", "estimator_agreement",
    "replay", "no_speed_claim",
)


class Invalid(ValueError):
    """Incomplete, inconsistent or mismatched evidence. Discard the attempt."""

    def __init__(self, failures):
        self.failures = tuple(failures)
        self.gates = tuple(sorted({g for g, _ in self.failures}))
        super().__init__("; ".join("%s: %s" % (g, r) for g, r in self.failures))


def need(gate, ok, reason):
    if not ok:
        raise Invalid([(gate, reason)])


def check(gate, ok, reason, failures):
    if not ok:
        failures.append((gate, reason))


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def is_int(x):
    return type(x) is int


def is_num(x):
    return type(x) in (int, float) and math.isfinite(x)


def is_hex64(x):
    return type(x) is str and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def valid_identity(x):
    return (type(x) is str and 1 <= len(x) <= 64
            and all(c in IDENTITY_CHARS for c in x))


def strict_loads(raw, gate):
    """JSON with no duplicate keys and no nonfinite numbers."""
    def pairs_hook(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("duplicate key")
            out[k] = v
        return out

    def constant(name):
        raise ValueError("nonfinite number %s" % (name,))

    try:
        return json.loads(raw, object_pairs_hook=pairs_hook, parse_constant=constant)
    except (ValueError, RecursionError):
        raise Invalid([(gate, "the bytes are not strict JSON: duplicate keys and nonfinite "
                              "numbers are refused")]) from None


def strict_equal(a, b):
    """Deep equality that never conflates 1, 1.0 and True."""
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return set(a) == set(b) and all(strict_equal(a[k], b[k]) for k in a)
    if type(a) in (list, tuple):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    if type(a) is float:
        return math.isfinite(a) and a == b
    return a == b


@contextlib.contextmanager
def disposable():
    """Replay output lives outside the attempt directory and is removed afterwards."""
    with tempfile.TemporaryDirectory(prefix="md4-replay-") as td:
        yield Path(td)


# --------------------------------------------------------------------------
# frozen inputs and pinned vendor modules
# --------------------------------------------------------------------------

class Ctx:
    __slots__ = ("manifest", "rules", "a114", "d133", "manifest_file_sha256",
                 "rules_file_sha256", "external_expect")

    def __init__(self, manifest, rules, a114, d133, manifest_file_sha256="",
                 rules_file_sha256="", external_expect=None):
        self.manifest = manifest
        self.rules = rules
        self.a114 = a114
        self.d133 = d133
        self.manifest_file_sha256 = manifest_file_sha256
        self.rules_file_sha256 = rules_file_sha256
        self.external_expect = external_expect


def load_vendor(vendor_dir):
    """Verify the pinned vendor hashes, then import a114 and d133 from the private copy."""
    vendor_dir = Path(vendor_dir)
    failures = []
    for rel, want in sorted(VENDOR_PINS.items()):
        p = vendor_dir / rel
        if not p.is_file():
            failures.append(("vendor_pins", "missing vendor module %s" % rel))
        elif sha256_bytes(p.read_bytes()) != want:
            failures.append(("vendor_pins", "vendor module %s does not match its pin" % rel))
    if failures:
        raise Invalid(failures)
    for sub in ("a114", "d133"):
        d = str(vendor_dir / sub)
        if d not in sys.path:
            sys.path.insert(0, d)
    import adjudicate
    import oracle
    return adjudicate, oracle


def load_frozen(manifest_path, rules_path, vendor_dir, events_path=None, pin_path=None,
                sources=(), expect_manifest_sha256=None, expect_rules_sha256=None):
    """Bind the frozen md1 manifest, the decision rules, the vendor pins and our own source.

    ``expect_manifest_sha256`` and ``expect_rules_sha256`` are the externally supplied
    expected digests of the two frozen files. When they are given the frozen inputs are
    bound to a value the producer cannot choose; when they are not, the seal records
    that fact and a later replay may not silently drop the binding.
    """
    manifest_path, rules_path = Path(manifest_path), Path(rules_path)
    manifest, rules, problems = mc.load_and_verify(manifest_path, rules_path)
    if problems:
        raise Invalid([("rules" if "decision rules" in p else "manifest", p)
                       for p in problems])
    manifest_file_sha256 = sha256_bytes(manifest_path.read_bytes())
    rules_file_sha256 = sha256_bytes(rules_path.read_bytes())
    if expect_manifest_sha256 is not None:
        need("manifest", is_hex64(expect_manifest_sha256)
             and manifest_file_sha256 == expect_manifest_sha256,
             "the frozen manifest does not match the externally expected digest")
    if expect_rules_sha256 is not None:
        need("rules", is_hex64(expect_rules_sha256)
             and rules_file_sha256 == expect_rules_sha256,
             "the decision rules do not match the externally expected digest")
    a114, d133 = load_vendor(vendor_dir)
    if events_path is not None:
        need("vendor_pins", sha256_bytes(Path(events_path).read_bytes()) == a114.EVENTS,
             "events.md does not match the contract hash pinned by a114")
    if pin_path is not None:
        need("vendor_pins", sha256_bytes(Path(pin_path).read_bytes()) == a114.MANIFEST,
             "the pinned y12 manifest does not match the manifest hash pinned by a114")
    audited = [Path(mc.__file__), Path(fx.__file__)] + [Path(s) for s in sources]
    bad = mc.audit_source(audited)
    need("source_audit", not bad, "; ".join(bad))
    external = None
    if expect_manifest_sha256 is not None and expect_rules_sha256 is not None:
        external = {"manifest": expect_manifest_sha256, "rules": expect_rules_sha256}
    return Ctx(manifest, rules, a114, d133, manifest_file_sha256, rules_file_sha256,
               external)


# --------------------------------------------------------------------------
# declared profile, canonical plan and typed evidence schema
# --------------------------------------------------------------------------

def profile_problems(profile):
    """Closed, typed and bounded check of a candidate profile override."""
    out = []
    if type(profile) is not dict:
        return ["the candidate profile is not an object"]
    unknown = sorted(set(profile) - set(fx.DEFAULT_PROFILE))
    if unknown:
        out.append("unknown profile field(s) %s" % (unknown,))
    for k, v in sorted(profile.items()):
        if k not in fx.DEFAULT_PROFILE:
            continue
        if k == "violation":
            if v is not None and not (type(v) is str and v in VIOLATIONS):
                out.append("unknown violation value")
        elif k == "prefix_hit":
            if type(v) is not bool:
                out.append("prefix_hit is not a boolean")
        elif k == "commits_cycle":
            if not (type(v) is list and 1 <= len(v) <= MAX_CYCLE
                    and all(is_int(c) for c in v)):
                out.append("commits_cycle is not a bounded list of integers")
        elif not is_int(v):
            out.append("%s is not an integer" % (k,))
    if out:
        return out
    p = merged_profile(profile)
    if not 1 <= p["streams"] <= fx.MAX_STREAMS:
        out.append("streams out of bounds")
    if not 1 <= p["steps"] <= fx.MAX_STEPS:
        out.append("steps out of bounds")
    if not 0 < p["base_period_ns"] <= MAX_PERIOD_NS:
        out.append("base_period_ns out of bounds")
    if not 0 <= p["period_jitter_bp"] <= 5000:
        out.append("period_jitter_bp out of bounds")
    if not 1 <= p["draft_offered"] <= MAX_CYCLE:
        out.append("draft_offered out of bounds")
    if not all(1 <= c <= p["draft_offered"] + 1 for c in p["commits_cycle"]):
        out.append("commits_cycle entries are outside 1..draft_offered+1")
    for k in ("history_tokens", "reserve_tokens", "speculative_tokens"):
        if not 0 <= p[k] <= mc.LIMIT_POSITIONS:
            out.append("%s out of bounds" % (k,))
    if not 0 <= p["prefill_ns"] <= MAX_PERIOD_NS:
        out.append("prefill_ns out of bounds")
    return out


def merged_profile(profile):
    p = dict(fx.DEFAULT_PROFILE)
    p.update(profile or {})
    return p


def declared_work(p):
    """The fields that fix the pre-registered matched work; a candidate may not move them."""
    return (p["streams"], p["steps"], tuple(p["commits_cycle"]))


def mutation_problems(mutations):
    out = []
    if type(mutations) is not list or len(mutations) > MAX_MUTATIONS:
        return ["mutations are not a bounded list"]
    for m in mutations:
        if type(m) is not dict or set(m) - set(MUTATION_FIELDS):
            out.append("a mutation holds an unknown field")
            continue
        op = m.get("op")
        if op not in MUTATIONS:
            out.append("unknown evidence mutation")
            continue
        if "arm" in m and m["arm"] not in ("base", "candidate"):
            out.append("unknown mutation arm")
        for k in ("stream", "index"):
            if k in m and not is_int(m[k]):
                out.append("mutation %s is not an integer" % (k,))
        for k in ("kind", "domain", "observation"):
            if k in m and not (type(m[k]) is str and 0 < len(m[k]) <= MAX_TEXT):
                out.append("mutation %s is not bounded text" % (k,))
    return out


def canonical_plan(pairs, profile, interruption_ns, mutations=None):
    """The one plan both estimators consume, rebuilt from the declared inputs."""
    return [{"pair": p, "candidate_profile": dict(profile or {}),
             "interruption_ns": interruption_ns, "negative": False,
             "mutations": list((mutations or {}).get(p, []))}
            for p in range(pairs)]


def validate_evidence(ctx, ev):
    """Closed, typed schema for the persisted evidence. Values stay the gates' business."""
    need("replay", type(ev) is dict, "the sealed evidence is not an object")
    need("replay", ev.get("schema") == SCHEMA, "evidence schema is not %s" % SCHEMA)
    epoch = ev.get("epoch")
    need("epoch", is_int(epoch) and 0 < epoch < 2 ** 63,
         "the sealed epoch is not a positive integer")
    base = {"schema", "epoch", "arm", "run_id", "attempt_id", "manifest_self_sha256",
            "decision_rules_sha256", "manifest_file_sha256", "rules_file_sha256",
            "external_expect", "a114_manifest_pin", "a114_events_pin", "interruption_ns",
            "pairs", "candidate_profile", "work_target", "recipe", "negative", "md1",
            "paired", "arm_digests", "stream_counts", "n_records", "results_digest",
            "verdict", "verdict_reason", "claims"}
    want = base | ({"previous_cut"} if epoch > 1 else set())
    if set(ev) != want:
        need("replay", False,
             "the sealed evidence key set is not the closed schema for epoch %d" % epoch)
    for k in ("manifest_self_sha256", "decision_rules_sha256", "manifest_file_sha256",
              "rules_file_sha256", "a114_manifest_pin", "a114_events_pin", "results_digest"):
        need("replay", is_hex64(ev[k]), "%s is not a 64-digit lowercase hex digest" % k)
    if epoch > 1:
        need("recovery_proof", is_hex64(ev["previous_cut"]),
             "previous_cut is not a 64-digit lowercase hex digest")
    need("recipe_binding", ev["arm"] in ctx.manifest["arms"], "unknown sealed arm")
    for k in ("run_id", "attempt_id"):
        need("recipe_binding", valid_identity(ev[k]), "%s is not a bounded identity token" % k)
    ext = ev["external_expect"]
    if ext is not None:
        need("manifest", type(ext) is dict and set(ext) == {"manifest", "rules"}
             and is_hex64(ext["manifest"]) and is_hex64(ext["rules"]),
             "external_expect is not a pair of expected digests")
    need("recipe_binding", is_int(ev["interruption_ns"]) and ev["interruption_ns"] > 0,
         "interruption_ns is not a positive integer")
    need("recipe_binding", is_int(ev["pairs"]) and ev["pairs"] == ctx.rules["plan"]["pairs"],
         "the sealed pair count is not the frozen plan value")
    need("matched_work", is_int(ev["work_target"]) and ev["work_target"] > 0,
         "work_target is not a positive integer")
    for p in profile_problems(ev["candidate_profile"]):
        need("recipe_binding", False, "sealed candidate profile: %s" % p)
    recipe = ev["recipe"]
    need("recipe_binding", type(recipe) is list and len(recipe) == ev["pairs"],
         "the sealed recipe does not hold exactly one entry per planned pair")
    for i, rec in enumerate(recipe):
        need("recipe_binding", type(rec) is dict
             and set(rec) == {"pair", "candidate_profile", "interruption_ns", "negative",
                              "mutations"},
             "recipe entry %d does not hold the closed entry schema" % i)
        need("recipe_binding", rec["pair"] == i, "recipe entry %d is not pair %d" % (i, i))
        need("recipe_binding", rec["negative"] is False,
             "recipe entry %d is not a candidate pair" % i)
        need("recipe_binding", rec["interruption_ns"] == ev["interruption_ns"],
             "recipe entry %d declares a different interruption" % i)
        need("recipe_binding", strict_equal(rec["candidate_profile"], ev["candidate_profile"]),
             "recipe entry %d declares a different candidate profile" % i)
        for p in mutation_problems(rec["mutations"]):
            need("recipe_binding", False, "recipe entry %d: %s" % (i, p))
    neg, md1, paired = ev["negative"], ev["md1"], ev["paired"]
    need("negative_control", type(neg) is dict
         and set(neg) == {"outcome", "noise_band_log_ratio", "usable_pairs"}
         and type(neg["outcome"]) is str and is_int(neg["usable_pairs"])
         and (neg["noise_band_log_ratio"] is None or is_num(neg["noise_band_log_ratio"])),
         "the sealed negative control summary is not the closed typed shape")
    need("md1_outcome", type(md1) is dict
         and set(md1) == {"outcome", "direction", "reason", "usable_pairs",
                          "noise_band_log_ratio", "threshold_log_ratio", "pairs_up",
                          "pairs_down"}
         and type(md1["outcome"]) is str and type(md1["reason"]) is str
         and (md1["direction"] is None or type(md1["direction"]) is str)
         and all(is_int(md1[k]) for k in ("usable_pairs", "pairs_up", "pairs_down"))
         and all(md1[k] is None or is_num(md1[k])
                 for k in ("noise_band_log_ratio", "threshold_log_ratio")),
         "the sealed md1 summary is not the closed typed shape")
    need("paired_adequate", type(paired) is dict
         and set(paired) == {"verdict", "ratio", "ci", "n_pairs", "mean_log", "sd_log",
                             "small", "delivery_ok"}
         and type(paired["verdict"]) is str and is_int(paired["n_pairs"])
         and type(paired["delivery_ok"]) is bool
         and (paired["small"] is None or type(paired["small"]) is bool)
         and all(paired[k] is None or is_num(paired[k])
                 for k in ("ratio", "mean_log", "sd_log"))
         and (paired["ci"] is None
              or (type(paired["ci"]) is list and len(paired["ci"]) == 2
                  and all(is_num(x) for x in paired["ci"]))),
         "the sealed paired summary is not the closed typed shape")
    digests = ev["arm_digests"]
    want_keys = {"%d/%s" % (p, side) for p in range(ev["pairs"])
                 for side in ("base", "candidate")}
    need("recipe_binding", type(digests) is dict and set(digests) == want_keys
         and all(is_hex64(v) for v in digests.values()),
         "the sealed arm digests are not exactly one digest per pair and arm")
    counts = ev["stream_counts"]
    need("recipe_binding", type(counts) is list and counts
         and all(type(c) is list and len(c) == 4 and all(is_int(x) and x >= 0 for x in c)
                 for c in counts)
         and [c[0] for c in counts] == list(range(len(counts))),
         "the sealed stream counts are not a bounded per-stream table")
    need("recipe_binding", is_int(ev["n_records"]) and 0 < ev["n_records"]
         <= 2 * ev["pairs"] * len(counts),
         "the sealed record count is outside one row per pair, arm and stream")
    need("replay", type(ev["verdict"]) is str
         and ev["verdict"] in ("improvement", "regression", "no_change", "inconclusive"),
         "the sealed verdict is not one of the four gate verdicts")
    need("replay", type(ev["verdict_reason"]) is str and len(ev["verdict_reason"]) <= MAX_TEXT,
         "the sealed verdict reason is not bounded text")
    claims = ev["claims"]
    need("no_speed_claim", type(claims) is dict and set(claims) == set(CLAIMS)
         and type(claims["status"]) is str and type(claims["authorized"]) is bool
         and type(claims["primary"]) is bool and type(claims["evidence_level"]) is str
         and type(claims["reason"]) is str
         and (claims["hardware_speed"] is None or is_num(claims["hardware_speed"])),
         "the sealed claims are not the closed typed shape")


def compose_evidence(ctx, epoch, arm, run_id, attempt_id, previous_cut, plan, work,
                     neg, cand, derived, bal, verdict, why):
    """The one object both the producer and the replay regeneration build."""
    evidence = {
        "schema": SCHEMA, "epoch": epoch, "arm": arm, "run_id": run_id,
        "attempt_id": attempt_id,
        "manifest_self_sha256": ctx.manifest["self_sha256"],
        "decision_rules_sha256": ctx.manifest["decision_rules"]["sha256"],
        "manifest_file_sha256": ctx.manifest_file_sha256,
        "rules_file_sha256": ctx.rules_file_sha256,
        "external_expect": (dict(ctx.external_expect) if ctx.external_expect else None),
        "a114_manifest_pin": ctx.a114.MANIFEST, "a114_events_pin": ctx.a114.EVENTS,
        "interruption_ns": plan["interruption_ns"], "pairs": plan["pairs"],
        "candidate_profile": dict(plan["candidate_profile"]),
        "work_target": work, "recipe": plan["recipe"],
        "negative": {"outcome": neg["outcome"],
                     "noise_band_log_ratio": neg["noise_band_log_ratio"],
                     "usable_pairs": neg["usable_pairs"]},
        "md1": {"outcome": cand["outcome"], "direction": cand.get("direction"),
                "reason": cand["reason"], "usable_pairs": cand["usable_pairs"],
                "noise_band_log_ratio": cand["noise_band_log_ratio"],
                "threshold_log_ratio": cand["threshold_log_ratio"],
                "pairs_up": cand["pairs_up"], "pairs_down": cand["pairs_down"]},
        "paired": {"verdict": bal["verdict"], "ratio": bal.get("ratio"),
                   "ci": bal.get("ci"), "n_pairs": bal["n_pairs"],
                   "mean_log": bal.get("mean_log"), "sd_log": bal.get("sd_log"),
                   "small": bal.get("small"), "delivery_ok": bal["delivery_ok"]},
        "arm_digests": derived["arm_digests"],
        "stream_counts": derived["stream_counts"],
        "n_records": derived["n_records"],
        "results_digest": derived["results_digest"],
        "verdict": verdict, "verdict_reason": why,
        "claims": dict(CLAIMS),
    }
    if epoch > 1:
        evidence["previous_cut"] = (previous_cut.hex()
                                    if isinstance(previous_cut, bytes) else previous_cut)
    return evidence


# --------------------------------------------------------------------------
# matched task and evidence-contract gates
# --------------------------------------------------------------------------

def matched_work(profile=None):
    """Pre-registered matched generation target per stream, from the declared plan only."""
    p = merged_profile(profile)
    cyc = tuple(p["commits_cycle"])
    steps = p["steps"]
    need("matched_work", cyc and steps % len(cyc) == 0,
         "declared steps %d are not a whole multiple of the commit cycle %d" % (steps, len(cyc)))
    return steps // len(cyc) * sum(cyc)


def event_contract(run):
    """Per-stream time monotonicity and the per-stream ordinal/count contract."""
    order, ordinal = [], []
    by_stream = {}
    for e in run["events"]:
        if e["stream"] is not None:
            by_stream.setdefault(e["stream"], []).append(e)
    for s in sorted(by_stream):
        rows = by_stream[s]
        times = [e["time_ns"] for e in rows]
        if any(a > b for a, b in zip(times, times[1:])):
            order.append("stream %d events are not in non-decreasing time order" % s)
        ords = [e["ordinal"] for e in rows]
        if sorted(ords) != list(range(len(rows))):
            ordinal.append("stream %d ordinals are not exactly 0..%d" % (s, len(rows) - 1))
        elif any(e["count"] != e["ordinal"] + 1 for e in rows):
            ordinal.append("stream %d has an ordinal whose count is not ordinal+1" % s)
    return order, ordinal


def arm_domain(run):
    return frozenset(e["domain"] for e in run["events"])


def stream_path(run, stream):
    hits = [e.get("hit") for e in run["events"]
            if e["stream"] == stream and e["kind"] == "prefix_lookup"]
    if len(hits) != 1:
        return "unknown"
    return "warm" if hits[0] else "cold"


def apply_mutations(built, mutations):
    """Apply a sealed, deterministic corruption to a derived pair. Returns per-arm overrides."""
    overrides = {"base": {}, "candidate": {}}
    for m in mutations or ():
        op = m.get("op")
        need("recipe_binding", op in MUTATIONS, "unknown evidence mutation %r" % (op,))
        label = "base" if m.get("arm") == "base" else "candidate"
        run = built["base" if label == "base" else "cand"]
        if op == "reverse_stream":
            idx = [i for i, e in enumerate(run["events"]) if e["stream"] == m["stream"]]
            sub = [run["events"][i] for i in idx][::-1]
            for i, e in zip(idx, sub):
                run["events"][i] = e
        elif op in ("drop_kind", "dup_kind"):
            hits = [i for i, e in enumerate(run["events"]) if e["kind"] == m["kind"]]
            need("recipe_binding", hits, "mutation targets no %s event" % (m["kind"],))
            i = hits[m.get("index", len(hits) // 2)]
            if op == "drop_kind":
                del run["events"][i]
            else:
                run["events"].insert(i + 1, dict(run["events"][i]))
        elif op == "set_domain":
            for e in run["events"]:
                e["domain"] = m["domain"]
        elif op == "set_observation":
            overrides[label]["observation"] = m["observation"]
    return overrides


def arm_rows(run, analysis, arm_label, work_target, override=None):
    """One d133 row per stream for an arm md1 accepted. Nothing is invented."""
    override = override or {}
    rows = []
    sel_by_stream = {}
    for e in run["events"]:
        if e["stream"] is not None:
            sel_by_stream.setdefault(e["stream"], []).append(e)
    for i in range(run["declared"]["streams"]):
        sel = sel_by_stream.get(i, [])

        def times(kind):
            return [e["time_ns"] for e in sel if e["kind"] == kind]

        arrival, queue = times("arrival"), times("queue")
        pbegin, pend = times("prefill_begin"), times("prefill_end")
        first, comp = times("first_engine_token"), times("completion")
        need("matched_work", arrival and queue and pbegin and pend and first and comp,
             "stream %d is missing a lifecycle event" % i)
        client = []
        for e in sel:
            if e["kind"] == "client_receipt":
                client.extend([e["time_ns"]] * int(e["tokens"]))
        rows.append({
            "pair": run["pair"], "arm": arm_label, "stream": i,
            "path": stream_path(run, i),
            "work_target": work_target, "status": "stop",
            "arrival": arrival[0], "admit": queue[0],
            "prefill_begin": pbegin[0], "prefill_end": pend[0],
            "active_begin": min(first), "active_end": comp[0], "complete_time": comp[0],
            "engine_ticks": times("target_commit"),
            "callback_ticks": times("callback"),
            "client_ticks": client,
            "steps": analysis["steps"], "rollback": [],
            "observation": override.get("observation", "client"),
        })
    return rows


def arm_contract(run, label, pair, failures):
    """Evidence-contract checks md1 does not perform. Returns the prefill identity per stream."""
    events = run["events"]
    seen, dups = set(), 0
    for e in events:
        ident = (e["stream"], e["step"], e["kind"], e["time_ns"], e["ordinal"], e["count"])
        if ident in seen:
            dups += 1
        seen.add(ident)
    check("event_ordinals", not dups,
          "pair %d %s holds %d duplicated event(s)" % (pair, label, dups), failures)
    keys = [(e["time_ns"], e["stream"] if e["stream"] is not None else -1, e["kind"])
            for e in events]
    check("event_order", all(a <= b for a, b in zip(keys, keys[1:])),
          "pair %d %s is not recorded in the canonical (time, stream, kind) order"
          % (pair, label), failures)

    by_step = {}
    for e in events:
        if e["step"] is not None:
            by_step.setdefault((e["stream"], e["step"]), []).append(e)
    for (stream, step), evs in sorted(by_step.items()):
        kinds = {}
        for e in evs:
            kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
        shape = (all(kinds.get(k, 0) == 1 for k in STEP_SINGLETONS)
                 and kinds.get("target_commit", 0) >= 1
                 and kinds.get("bonus", 0) + kinds.get("correction", 0) == 1)
        if not shape:
            check("matched_work", False,
                  "pair %d %s stream %s step %s does not hold exactly one of each step event"
                  % (pair, label, stream, step), failures)
            continue
        pick = {e["kind"]: e for e in evs}
        offer, draft, ver, acc = (pick["proposal_offer"], pick["realized_draft"],
                                  pick["verification"], pick["accepted_prefix"])
        commits = [e.get("tokens") for e in evs if e["kind"] == "target_commit"]
        delivered = pick["client_receipt"].get("tokens")
        fields = (offer.get("offered"), draft.get("realized"), ver.get("eligible"),
                  ver.get("executed"), ver.get("rejected"), ver.get("discarded"),
                  ver.get("unused"), ver.get("replay"), acc.get("accepted"),
                  delivered)
        if not all(is_int(x) for x in fields) or not all(is_int(x) for x in commits):
            check("matched_work", False,
                  "pair %d %s stream %s step %s holds a non-integer work count"
                  % (pair, label, stream, step), failures)
            continue
        (offered, realized, eligible, executed, rejected, discarded, unused, replayed,
         accepted, delivered) = fields
        total = sum(commits)
        ok = (realized == eligible and executed + discarded == eligible
              and rejected == eligible - accepted and unused == offered - eligible
              and total == accepted + 1 and delivered == total and replayed >= 0
              and 0 <= accepted <= eligible <= offered)
        check("matched_work", ok,
              "pair %d %s stream %s step %s does not conserve offered, eligible, executed, "
              "rejected, discarded, unused, accepted, committed and delivered work"
              % (pair, label, stream, step), failures)

    prefill = {}
    for i in range(run["declared"]["streams"]):
        sel = [e for e in events if e["stream"] == i]
        idx, counts = {}, {}
        for j, e in enumerate(sel):
            idx.setdefault(e["kind"], j)
            counts[e["kind"]] = counts.get(e["kind"], 0) + 1
        if any(counts.get(k, 0) != 1 for k in LIFECYCLE):
            check("event_order", False,
                  "pair %d %s stream %d does not hold exactly one of each lifecycle event"
                  % (pair, label, i), failures)
            prefill[i] = None
            continue
        pos = [idx[k] for k in LIFECYCLE]
        step_pos = [j for j, e in enumerate(sel) if e["step"] is not None]
        check("event_order", all(a < b for a, b in zip(pos, pos[1:]))
              and all(idx["first_engine_token"] < j < idx["completion"] for j in step_pos),
              "pair %d %s stream %d lifecycle or step events are out of causal order"
              % (pair, label, i), failures)
        comp = sel[idx["completion"]]
        check("matched_work", comp.get("status") == "ok",
              "pair %d %s stream %d terminal status is %r, not a successful completion"
              % (pair, label, i, comp.get("status")), failures)
        begin = sel[idx["prefill_begin"]]
        end = sel[idx["prefill_end"]]
        ident = (begin.get("input_count"), end.get("input_count"), end.get("reused"),
                 end.get("executed"))
        ok = (all(is_int(x) for x in ident) and ident[0] == ident[1]
              and ident[2] >= 0 and ident[3] >= 0 and ident[2] + ident[3] == ident[0]
              and begin["time_ns"] < end["time_ns"]
              and ident[0] == run["declared"]["history_tokens"][i])
        check("matched_work", ok,
              "pair %d %s stream %d prefill input, reused and executed counts are not "
              "conserved against the declared history" % (pair, label, i), failures)
        prefill[i] = ident if ok else None
    return prefill


# --------------------------------------------------------------------------
# derivation: recipe -> evidence, with every gate re-run
# --------------------------------------------------------------------------

def derive_pair(ctx, arm, rec):
    orig = ctx.manifest["original"]["tree_sha256"]
    cand_tree = orig if rec["negative"] else ctx.manifest["arms"][arm]["candidate_tree_sha256"]
    try:
        built = mc.build_pair(ctx.manifest, ctx.rules, arm, rec["pair"],
                              rec["candidate_profile"], rec["interruption_ns"], rec["negative"])
        overrides = apply_mutations(built, rec.get("mutations"))
        base = mc.analyse_arm(built["base"], orig, ctx.rules)
        cand = mc.analyse_arm(built["cand"], cand_tree, ctx.rules)
        res = mc.pair_result(rec["pair"], built["order"], base, cand, rec["interruption_ns"])
    except Invalid:
        raise
    except ValueError as exc:
        raise Invalid([("recipe_binding", "pair %d could not be derived: %s"
                        % (rec["pair"], exc))]) from None
    return built, base, cand, res, overrides


def results_projection(results):
    return [{"pair": r["pair"], "order": r["order"], "status": r["status"],
             "gates": r["gates"], "ratio": r["ratio"], "log_ratio": r["log_ratio"],
             "b": r["b_commits_per_step"], "c": r["c_commits_per_step"],
             "r": r["r_step_time_ratio"], "problems": r["problems"],
             "base_status": r["baseline"]["status"], "cand_status": r["candidate"]["status"]}
            for r in results]


def arm_identity(an):
    """Everything md1 measured for one arm, including step time, spans and delivery."""
    return {
        "arm": an["arm"], "slot": an["slot"], "tree_sha256": an["tree_sha256"],
        "expected_tree_sha256": an["expected_tree_sha256"], "status": an["status"],
        "gates": an["gates"], "steps": an["steps"], "total_commits": an["total_commits"],
        "commits_per_step": an["commits_per_step"],
        "total_step_time_ns": an["total_step_time_ns"],
        "history_ids": list(an["history_ids"]), "seeds": list(an["seeds"]),
        "cache_keys": list(an["cache_keys"]), "cache_epoch": an["cache_epoch"],
        "declared_duration_ns": an["declared_duration_ns"],
        "min_event_ns": an["min_event_ns"], "max_event_ns": an["max_event_ns"],
        "primary_history": an["primary_history"], "fixture": an["fixture"],
        "problems": list(an["problems"]),
        "streams": [dict(s) for s in an["streams"]],
    }


def pair_identity(res):
    return {"pair": res["pair"], "order": res["order"], "status": res["status"],
            "gates": res["gates"], "ratio": res["ratio"], "log_ratio": res["log_ratio"],
            "b": res["b_commits_per_step"], "c": res["c_commits_per_step"],
            "r": res["r_step_time_ratio"],
            "observed_interruption_ns": res["observed_interruption_ns"],
            "problems": list(res["problems"]),
            "baseline": arm_identity(res["baseline"]),
            "candidate": arm_identity(res["candidate"])}


def derive(ctx, arm, recipe, work_target):
    """Rebuild every pair from its recipe and run every md4 gate. Nothing is skipped."""
    failures, rows, results, digests, orders = [], [], [], {}, []
    for rec in recipe:
        pair = rec.get("pair")
        for p in profile_problems(rec.get("candidate_profile")):
            check("recipe_binding", False, "pair %s profile: %s" % (pair, p), failures)
        for p in mutation_problems(rec.get("mutations")):
            check("recipe_binding", False, "pair %s mutation: %s" % (pair, p), failures)
        check("matched_work",
              declared_work(merged_profile(rec.get("candidate_profile")))
              == declared_work(fx.DEFAULT_PROFILE),
              "pair %s moves the declared matched work (streams, steps or commit cycle)"
              % (pair,), failures)
        built, base, cand, res, ov = derive_pair(ctx, arm, rec)
        results.append(res)
        orders.append(res["order"])
        bad = sorted(k for k, v in res["gates"].items() if not v)
        check("matched_work", not bad,
              "pair %d fails its own pair predicates: %s" % (pair, bad), failures)
        want_order = "AB" if pair % 2 == 0 else "BA"
        first, second = built["first"], built["second"]
        check("recipe_binding", res["order"] == want_order
              and first["slot"] == ("baseline" if want_order == "AB" else "candidate"),
              "pair %d was not placed in the frozen schedule order %s" % (pair, want_order),
              failures)
        # D188 places both arms on the campaign clock. Each pair reserves
        # two worst-case arm spans and two full interruptions, starting at zero.
        span = max(mc._arm_upper_bound({}), mc._arm_upper_bound(rec["candidate_profile"]))
        expected_start = 2 * pair * (span + rec["interruption_ns"])
        check("recipe_binding", first["placed_offset_ns"] == expected_start
              and second["placed_offset_ns"]
              == first["declared"]["duration_ns"] + rec["interruption_ns"],
              "pair %d arm placement does not follow the declared interruption" % (pair,),
              failures)
        b_dom, c_dom = arm_domain(built["base"]), arm_domain(built["cand"])
        check("cross_arm_domain", b_dom == c_dom and len(b_dom) == 1,
              "pair %d arms were observed on %s and %s"
              % (pair, sorted(b_dom), sorted(c_dom)), failures)
        identities = {}
        for side, run in (("base", built["base"]), ("candidate", built["cand"])):
            order, ordinal = event_contract(run)
            check("event_order", not order,
                  "pair %d %s: %s" % (pair, side, "; ".join(order)), failures)
            check("event_ordinals", not ordinal,
                  "pair %d %s: %s" % (pair, side, "; ".join(ordinal)), failures)
            identities[side] = arm_contract(run, side, pair, failures)
        for i in range(built["base"]["declared"]["streams"]):
            bp, cp = stream_path(built["base"], i), stream_path(built["cand"], i)
            check("cross_arm_path", bp == cp and bp in ("warm", "cold"),
                  "pair %d stream %d path base=%s candidate=%s" % (pair, i, bp, cp),
                  failures)
            check("matched_work", identities["base"].get(i) is not None
                  and identities["base"].get(i) == identities["candidate"].get(i),
                  "pair %d stream %d arms do not match on prefill input, reused and "
                  "executed counts" % (pair, i), failures)
        check("matched_work", base["status"] == "ok" and cand["status"] == "ok",
              "pair %d arm status base=%s candidate=%s"
              % (pair, base["status"], cand["status"]), failures)
        if base["status"] != "ok" or cand["status"] != "ok":
            continue
        for side, run, an, lab in (("base", built["base"], base, "base"),
                                   ("candidate", built["cand"], cand, "candidate")):
            side_rows = arm_rows(run, an, lab, work_target, ov.get(side))
            for r in side_rows:
                check("matched_work", len(r["client_ticks"]) == work_target,
                      "pair %d %s stream %d delivered %d, matched target is %d"
                      % (pair, lab, r["stream"], len(r["client_ticks"]), work_target),
                      failures)
            rows.extend(side_rows)
            digests["%d/%s" % (pair, lab)] = sha256_bytes(canonical(run["events"]))
    balance = {o: orders.count(o) for o in ("AB", "BA")}
    check("recipe_binding", balance == ctx.rules["plan"]["required_order_balance"],
          "the pair order balance %s is not the frozen plan balance" % (balance,), failures)
    counts = {}
    for r in rows:
        c = counts.setdefault(r["stream"], [0, 0, 0])
        c[0] += len(r["engine_ticks"])
        c[1] += len(r["client_ticks"])
        c[2] += len(r["callback_ticks"])
    return {
        "failures": failures, "rows": rows, "results": results,
        "arm_digests": digests, "n_records": len(rows),
        "stream_counts": [[s] + list(counts[s]) for s in sorted(counts)],
        "results_digest": sha256_bytes(canonical(results_projection(results))),
    }


def counts_from(evidence):
    return {row[0]: tuple(row[1:]) for row in evidence["stream_counts"]}


def combine(md1_outcome, md1_direction, paired_verdict):
    """A direction only when md1 and the paired estimator agree. Never a speed claim."""
    if md1_outcome == "change" and md1_direction == "improvement" and paired_verdict == "faster":
        return "improvement", "md1 and the repeat-level paired estimator agree"
    if md1_outcome == "change" and md1_direction == "regression" and paired_verdict == "slower":
        return "regression", "md1 and the repeat-level paired estimator agree"
    if md1_outcome == "no_change" and paired_verdict == "inconclusive":
        return "no_change", "md1 reports no change and the paired interval spans 1"
    return ("inconclusive",
            "estimator disagreement: md1=%s/%s paired=%s"
            % (md1_outcome, md1_direction, paired_verdict))


def paired_gate(ctx, rows):
    """d133 repeat-level paired verdict. Pooled and rollback rivals never decide."""
    campaign = {"name": "md4", "runs": rows}
    try:
        res = ctx.d133.compare_campaign(campaign)
    except ValueError as exc:
        raise Invalid([("paired_adequate",
                        "the paired estimator rejected the evidence: %s" % (exc,))]) from None
    bal = res["balanced"]
    need("paired_adequate", bal.get("verdict") != "rejected",
         "the paired estimator rejected the evidence: %s"
         % (bal.get("reasons") or bal.get("issues"),))
    need("paired_adequate", bal.get("delivery_ok"),
         "the delivery gate failed: %s" % (bal.get("delivery_issues"),))
    need("paired_adequate", bal["n_pairs"] >= ctx.d133.MIN_PAIRS,
         "only %d usable pairs, the paired estimator needs %d"
         % (bal["n_pairs"], ctx.d133.MIN_PAIRS))
    return res, bal


# --------------------------------------------------------------------------
# the a114-shaped attempt receipt chain
# --------------------------------------------------------------------------

def key(epoch, arm):
    return (epoch, KEY_PHASE, 0, arm)


def proof_expected(a114, old_epoch, cut, new_epoch):
    return tuple(a114.wire(stage, old_epoch, cut.hex(), new_epoch, rank, "base")
                 for stage in RECOVERY_STAGES for rank in RANKS)


def attempt_head(ctx, k):
    wire = ctx.a114.wire
    recs = [wire("open", k, ctx.a114.MANIFEST, ctx.a114.EVENTS, "synthetic")]
    for rank in RANKS:
        recs.append(wire("stage", k, rank, k[-1]))
    for rank in RANKS:
        recs.append(wire("ready", k, rank, k[-1]))
    recs.append(wire("start", k, "native", "armor", "isolated"))
    return recs


def attempt_tail(ctx, k, head, ev_bytes, counts, n_records):
    wire = ctx.a114.wire
    root = sha256_bytes(b"".join(head) + ev_bytes)
    recs = [wire("evidence", k, sha256_bytes(ev_bytes), len(ev_bytes)),
            wire("drain", k, root, True, len(counts), n_records, len(ev_bytes))]
    for s in sorted(counts):
        recs.append(wire("detail", k, root, s, *counts[s]))
    recs.append(wire("end", k, root, len(counts), 0, 0, 0, 0))
    recs.append(wire("completed", k, root, len(counts)))
    recs.append(wire("rollback", k, root, "base"))
    for rank in RANKS:
        recs.append(wire("restored", k, root, rank, "base"))
    for rank in RANKS:
        recs.append(wire("readback", k, root, rank, "base"))
    recs.append(wire("sealed", k, root))
    return recs, root


def close_record(ctx, epoch, proof_lines, sealed):
    return ctx.a114.wire("close", epoch,
                         sha256_bytes(b"".join(proof_lines) + sealed),
                         "synthetic_only")


def expected_lines(ctx, evidence, ev_bytes, proof_lines):
    k = key(evidence["epoch"], evidence["arm"])
    head = attempt_head(ctx, k)
    tail, _ = attempt_tail(ctx, k, head, ev_bytes, counts_from(evidence),
                           evidence["n_records"])
    return list(proof_lines) + head + tail + [close_record(ctx, evidence["epoch"],
                                                            proof_lines, tail[-1])]


def _label(raw):
    try:
        rec = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return rec[0] if type(rec) is list and rec and type(rec[0]) is str else None


def bounded_lines(path, gate):
    path = Path(path)
    need(gate, path.is_file(), "%s is missing" % path.name)
    size = path.stat().st_size
    need(gate, 0 < size <= MAX_JOURNAL_BYTES, "%s size is out of bounds" % path.name)
    lines = path.read_bytes().splitlines(keepends=True)
    need(gate, 0 < len(lines) <= MAX_RECORDS,
         "%s record count is out of bounds" % path.name)
    for i, raw in enumerate(lines):
        need(gate, type(raw) is bytes and 0 < len(raw) <= MAX_RECORD_BYTES,
             "record %d size" % i)
    return lines


def read_journal(path, gate):
    """Bounded, strictly parsed md1 arm journal."""
    out = []
    for i, raw in enumerate(bounded_lines(path, gate)):
        rec = strict_loads(raw, gate)
        need(gate, type(rec) is dict and type(rec.get("type")) is str,
             "arm journal record %d is not a typed journal record" % i)
        out.append(rec)
    return out


def read_json(path, gate, limit):
    path = Path(path)
    need(gate, path.is_file(), "%s is missing" % path.name)
    size = path.stat().st_size
    need(gate, 0 < size <= limit, "%s size is out of bounds" % path.name)
    return strict_loads(path.read_bytes(), gate)


def maybe(fn, path, *rest):
    """Read an artifact without deciding the attempt, so one defect cannot mask another."""
    try:
        return fn(path, *rest), None
    except Invalid as exc:
        return None, exc.failures[0][1]


def verify_attempt(ctx, lines, ev_bytes):
    """Strict structural check: the journal must be exactly the chain the evidence implies."""
    need("chain", bool(lines), "the attempt journal is empty")
    need("chain", len(lines) <= MAX_RECORDS, "the attempt journal record count is out of bounds")
    labels = []
    for i, raw in enumerate(lines):
        need("chain", type(raw) is bytes and 0 < len(raw) <= MAX_RECORD_BYTES,
             "record %d size" % i)
        need("chain", _label(raw) is not None, "record %d is not a labelled wire record" % i)
        labels.append(_label(raw))
    need("chain", "attempt_interrupted" not in labels,
         "a closed attempt holds an interruption marker")
    evidence = strict_loads(ev_bytes, "chain")
    need("chain", type(evidence) is dict and evidence.get("schema") == SCHEMA,
         "evidence schema is not %s" % SCHEMA)
    epoch = evidence["epoch"]
    n = 0
    while n < len(lines) and labels[n] in RECOVERY_STAGES:
        n += 1
    proof_lines = list(lines[:n])
    if epoch == 1:
        need("recovery_proof", not proof_lines, "epoch 1 must not carry a recovery proof")
    else:
        want = proof_expected(ctx.a114, epoch - 1,
                              bytes.fromhex(evidence["previous_cut"]), epoch)
        need("recovery_proof", tuple(proof_lines) == want,
             "the recovery proof is not the six receipts bound to the cut, old and new epoch")
    want = expected_lines(ctx, evidence, ev_bytes, proof_lines)
    if len(lines) > len(want):
        raise Invalid([("terminal_close",
                        "%d record(s) follow the terminal close" % (len(lines) - len(want)))])
    if len(lines) < len(want):
        raise Invalid([("chain", "the attempt is short by %d record(s); it is not closed"
                        % (len(want) - len(lines)))])
    for i, (got, exp) in enumerate(zip(lines, want)):
        if got != exp:
            raise Invalid([("chain", "record %d carries label %r where %r is expected"
                            % (i, _label(got), _label(exp)))])
    return {"epoch": epoch, "proof_lines": proof_lines, "records": len(lines)}


def attempt_digest(attempt_dir):
    """Digest of every byte the interrupted attempt produced."""
    h = hashlib.sha256()
    base = Path(attempt_dir)
    for p in sorted(base.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(base)).encode("utf-8") + b"\0")
            h.update(p.read_bytes() + b"\0")
    return h.digest()


def predecessor_identity(ctx, interrupted_dir, epoch, arm, attempt_id):
    """A predecessor must be a real interrupted attempt of this campaign, one epoch back."""
    d = Path(interrupted_dir)
    lines = bounded_lines(d / "attempt.jsonl", "recovery_proof")
    labels = [_label(x) for x in lines]
    need("recovery_proof", all(l is not None for l in labels),
         "the predecessor journal holds an unlabelled record")
    need("recovery_proof", labels[-1] == "attempt_interrupted",
         "the predecessor does not end on the interruption marker")
    need("recovery_proof", "close" not in labels, "the predecessor holds a terminal close")
    marker = strict_loads(lines[-1], "recovery_proof")
    need("recovery_proof", type(marker) is list and len(marker) == 5
         and marker[0] == "attempt_interrupted",
         "the predecessor marker is not the bound interruption record")
    mkey = marker[1]
    need("recovery_proof", type(mkey) is list and len(mkey) == 4
         and mkey[1] == KEY_PHASE and mkey[3] == arm,
         "the predecessor marker is not bound to this campaign arm")
    pred_epoch = mkey[0]
    need("recovery_proof", is_int(pred_epoch) and pred_epoch == epoch - 1,
         "the predecessor epoch %r is not the epoch immediately before %d"
         % (pred_epoch, epoch))
    need("recovery_proof", marker[2] in STOP_STAGES,
         "the predecessor marker names an unknown stop stage")
    need("recovery_proof", is_int(marker[3]) and marker[3] == len(lines) - 1,
         "the predecessor marker does not count the records it follows")
    need("recovery_proof", valid_identity(marker[4]),
         "the predecessor carries no bounded attempt identity")
    need("recovery_proof", marker[4] != attempt_id,
         "an attempt may not recover from an attempt with its own identity")
    body = lines[:-1]
    n = 0
    while n < len(body) and labels[n] in RECOVERY_STAGES:
        n += 1
    need("recovery_proof", n == (0 if pred_epoch == 1 else 6),
         "the predecessor recovery proof is not the six receipts of its own epoch")
    if pred_epoch > 1:
        for i, (stage, rank) in enumerate([(s, r) for s in RECOVERY_STAGES for r in RANKS]):
            rec = strict_loads(body[i], "recovery_proof")
            need("recovery_proof", type(rec) is list and len(rec) == 6
                 and rec[0] == stage and rec[1] == pred_epoch - 1 and is_hex64(rec[2])
                 and rec[3] == pred_epoch and rec[4] == rank and rec[5] == "base",
                 "predecessor recovery receipt %d is not bound to its own epoch, cut and rank"
                 % i)
    rest = body[n:]
    head = attempt_head(ctx, key(pred_epoch, arm))
    need("recovery_proof", len(rest) >= 1 and rest[0] == head[0],
         "the predecessor does not open with the campaign open receipt")
    files = {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()}
    need("recovery_proof", files <= PREDECESSOR_FILES,
         "the predecessor directory holds files outside the attempt inventory")
    ev_path = d / "evidence.json"
    if ev_path.is_file():
        need("recovery_proof", marker[2] in ("evidence", "sealed"),
             "the predecessor holds sealed evidence but was not interrupted after it")
        raw = read_json(ev_path, "recovery_proof", MAX_EVIDENCE_BYTES)
        need("recovery_proof", type(raw) is dict and raw.get("schema") == SCHEMA
             and raw.get("epoch") == pred_epoch and raw.get("arm") == arm,
             "the predecessor evidence is not bound to its own epoch and arm")
        validate_evidence(ctx, raw)
        try:
            tail, _ = attempt_tail(ctx, key(pred_epoch, arm), head, ev_path.read_bytes(),
                                   counts_from(raw), raw["n_records"])
        except (KeyError, TypeError, ValueError):
            raise Invalid([("recovery_proof", "the predecessor evidence does not rebuild its "
                                              "own chain prefix")]) from None
        need("recovery_proof", len(rest) >= len(head) and rest[:len(head)] == head
             and rest[len(head):] == tail[:len(rest) - len(head)],
             "the predecessor journal is not an exact prefix of its own chain")
    else:
        need("recovery_proof", marker[2] in ("open", "start", "negative", "candidate"),
             "the predecessor was interrupted after its evidence but holds none")
        need("recovery_proof", 1 <= len(rest) <= len(head) and rest == head[:len(rest)],
             "the predecessor journal is not an exact prefix of the campaign head")
    return marker[4]


# --------------------------------------------------------------------------
# replay: re-prove the verdict from the sealed evidence alone
# --------------------------------------------------------------------------

def inventory_ok(attempt_dir):
    got = {str(p.relative_to(attempt_dir)) for p in Path(attempt_dir).rglob("*")
           if p.is_file()}
    return got == SEALED_FILES


def replay_content(ctx, attempt_dir, interrupted_dir=None, expect_epoch=None,
                   expect_arm=None):
    """Re-run every check from the sealed recipe. No live object is reused."""
    attempt_dir = Path(attempt_dir)
    ev_path = attempt_dir / "evidence.json"
    need("replay", ev_path.is_file(), "there is no sealed evidence")
    size = ev_path.stat().st_size
    need("replay", 0 < size <= MAX_EVIDENCE_BYTES, "the sealed evidence size is out of bounds")
    ev_bytes = ev_path.read_bytes()
    evidence = strict_loads(ev_bytes, "replay")
    validate_evidence(ctx, evidence)
    epoch, arm = evidence["epoch"], evidence["arm"]
    if expect_epoch is not None:
        need("epoch", epoch == expect_epoch,
             "the sealed epoch %d is not the requested epoch %d" % (epoch, expect_epoch))
    if expect_arm is not None:
        need("recipe_binding", arm == expect_arm,
             "the sealed arm %r is not the requested arm %r" % (arm, expect_arm))
    if epoch > 1:
        need("recovery_proof", interrupted_dir is not None,
             "epoch %d replay must name the interrupted attempt it recovers from" % epoch)
        predecessor_identity(ctx, interrupted_dir, epoch, arm, evidence["attempt_id"])
        need("recovery_proof",
             attempt_digest(interrupted_dir) == bytes.fromhex(evidence["previous_cut"]),
             "the sealed cut is not the digest of the interrupted attempt")
    else:
        need("recovery_proof", interrupted_dir is None,
             "an epoch 1 attempt has no predecessor to name")

    failures = []
    check("replay", inventory_ok(attempt_dir),
          "the attempt directory inventory is not exactly the sealed file set", failures)
    check("manifest", evidence["manifest_self_sha256"] == ctx.manifest["self_sha256"]
          and evidence["manifest_file_sha256"] == ctx.manifest_file_sha256,
          "the sealed manifest pins are not the frozen manifest this replay loaded", failures)
    check("rules", evidence["decision_rules_sha256"]
          == ctx.manifest["decision_rules"]["sha256"]
          and evidence["rules_file_sha256"] == ctx.rules_file_sha256,
          "the sealed rules pins are not the decision rules this replay loaded", failures)
    check("vendor_pins", evidence["a114_manifest_pin"] == ctx.a114.MANIFEST
          and evidence["a114_events_pin"] == ctx.a114.EVENTS,
          "the sealed a114 pins are not the pinned contract", failures)
    if evidence["external_expect"] is not None:
        check("manifest", ctx.external_expect is not None
              and ctx.external_expect["manifest"] == evidence["external_expect"]["manifest"],
              "this replay does not supply the external manifest digest the attempt was "
              "sealed with", failures)
        check("rules", ctx.external_expect is not None
              and ctx.external_expect["rules"] == evidence["external_expect"]["rules"],
              "this replay does not supply the external rules digest the attempt was "
              "sealed with", failures)

    work = matched_work()
    check("matched_work", evidence["work_target"] == work,
          "the sealed work target is not the pre-registered target of the declared plan",
          failures)
    mutations = {rec["pair"]: rec["mutations"] for rec in evidence["recipe"]}
    plan = {"pairs": evidence["pairs"], "candidate_profile": evidence["candidate_profile"],
            "interruption_ns": evidence["interruption_ns"],
            "recipe": canonical_plan(evidence["pairs"], evidence["candidate_profile"],
                                     evidence["interruption_ns"], mutations)}
    check("recipe_binding", strict_equal(evidence["recipe"], plan["recipe"]),
          "the sealed recipe is not the canonical plan rebuilt from its declared inputs",
          failures)

    run_id = evidence["run_id"]
    with disposable() as scratch:
        neg = mc.run_comparison(ctx.manifest, ctx.rules, arm, scratch / "negative", None,
                                plan["interruption_ns"], negative=True,
                                pairs=plan["pairs"], run_id=run_id + "-negative")
        cand = mc.run_comparison(ctx.manifest, ctx.rules, arm, scratch / "candidate",
                                 plan["candidate_profile"], plan["interruption_ns"],
                                 negative=False, pairs=plan["pairs"], run_id=run_id,
                                 noise_band=neg.get("noise_band_log_ratio"))
        check("negative_control", neg.get("outcome") == "no_change"
              and neg.get("outcome") == evidence["negative"]["outcome"]
              and neg.get("noise_band_log_ratio")
              == evidence["negative"]["noise_band_log_ratio"],
              "the replayed negative control does not reproduce the sealed one", failures)
        check("md1_outcome", cand.get("outcome") in ("change", "no_change")
              and cand.get("outcome") == evidence["md1"]["outcome"]
              and cand.get("direction") == evidence["md1"]["direction"],
              "the replayed md1 decision does not reproduce the sealed one", failures)
        for phase, gate in (("negative", "negative_control"), ("candidate", "md1_outcome")):
            sealed_j, why = maybe(read_journal, attempt_dir / phase / "journal.jsonl", gate)
            check(gate, sealed_j is not None,
                  "the sealed %s arm journal is unusable: %s" % (phase, why), failures)
            fresh_j, why = maybe(read_journal, scratch / phase / "journal.jsonl", gate)
            check(gate, fresh_j is not None,
                  "the regenerated %s arm journal is unusable: %s" % (phase, why), failures)
            if sealed_j is not None and fresh_j is not None:
                closed, problems, _ = mc.journal_state(attempt_dir / phase / "journal.jsonl")
                check(gate, closed,
                      "the sealed %s arm journal is not strictly closed: %s"
                      % (phase, "; ".join(problems[:4])), failures)
                check(gate, strict_equal(sealed_j, fresh_j),
                      "the sealed %s arm journal is not the journal this replay regenerated"
                      % phase, failures)
            sealed_d, why = maybe(read_json, attempt_dir / phase / "decision.json", gate,
                                  MAX_EVIDENCE_BYTES)
            check(gate, sealed_d is not None,
                  "the sealed %s decision is unusable: %s" % (phase, why), failures)
            fresh_d, why = maybe(read_json, scratch / phase / "decision.json", gate,
                                 MAX_EVIDENCE_BYTES)
            check(gate, fresh_d is not None,
                  "the regenerated %s decision is unusable: %s" % (phase, why), failures)
            if sealed_d is not None and fresh_d is not None:
                check(gate, strict_equal(sealed_d, fresh_d),
                      "the sealed %s decision is not the decision this replay regenerated"
                      % phase, failures)

    derived = derive(ctx, arm, plan["recipe"], work)
    failures.extend(derived["failures"])
    if "pairs" in cand:
        check("recipe_binding",
              results_projection(derived["results"]) == results_projection(cand["pairs"])
              and [pair_identity(r) for r in derived["results"]]
              == [pair_identity(r) for r in cand["pairs"]],
              "the re-derived pairs do not match the pairs md1 recorded, including step "
              "time, spans and per-stream delivery", failures)
    else:
        check("md1_outcome", False, "the replayed md1 campaign recorded no pair results",
              failures)
    check("recipe_binding", derived["arm_digests"] == evidence["arm_digests"],
          "the sealed recipe does not reproduce the sealed arm evidence", failures)
    check("recipe_binding", derived["stream_counts"] == evidence["stream_counts"],
          "the sealed recipe does not reproduce the sealed stream counts", failures)
    check("recipe_binding", derived["n_records"] == evidence["n_records"],
          "the sealed recipe does not reproduce the sealed record count", failures)
    check("recipe_binding", derived["results_digest"] == evidence["results_digest"],
          "the sealed recipe does not reproduce the sealed pair results", failures)

    bal = None
    try:
        _, bal = paired_gate(ctx, derived["rows"])
    except Invalid as exc:
        failures.extend(exc.failures)
    verdict = why = None
    if bal is not None:
        verdict, why = combine(evidence["md1"]["outcome"], evidence["md1"]["direction"],
                               bal["verdict"])
        check("replay", verdict == evidence["verdict"],
              "replay verdict %r does not match the sealed verdict %r"
              % (verdict, evidence["verdict"]), failures)
    check("no_speed_claim", evidence["claims"] == CLAIMS,
          "the sealed claims are not the fixture-only claims", failures)
    if bal is not None and not derived["failures"] and neg.get("outcome") == "no_change" \
            and "pairs" in cand:
        expected = compose_evidence(ctx, epoch, arm, run_id, evidence["attempt_id"],
                                    evidence.get("previous_cut"), plan, work, neg, cand,
                                    derived, bal, verdict, why)
        check("replay", strict_equal(evidence, expected),
              "the sealed evidence is not the independently regenerated evidence", failures)
    if failures:
        raise Invalid(failures)
    return {"verdict": verdict, "reason": why, "paired": bal, "epoch": epoch,
            "arm": arm, "authorized": False, "advances": False,
            "claims": dict(CLAIMS),
            "limit": "structural consistency only; a resealed interrupted history is "
                     "indistinguishable from a completed one without an external "
                     "append-only terminal state"}


def replay(ctx, attempt_dir, interrupted_dir=None, expect_epoch=None, expect_arm=None):
    """Full replay: structure, then content. This is what a reviewer runs."""
    attempt_dir = Path(attempt_dir)
    journal = attempt_dir / "attempt.jsonl"
    need("replay", journal.is_file(), "there is no attempt journal")
    need("replay", (attempt_dir / "evidence.json").is_file(), "there is no sealed evidence")
    lines = bounded_lines(journal, "replay")
    ev_bytes = (attempt_dir / "evidence.json").read_bytes()
    size = len(ev_bytes)
    need("replay", 0 < size <= MAX_EVIDENCE_BYTES, "the sealed evidence size is out of bounds")
    validate_evidence(ctx, strict_loads(ev_bytes, "replay"))
    structure = verify_attempt(ctx, lines, ev_bytes)
    content = replay_content(ctx, attempt_dir, interrupted_dir, expect_epoch, expect_arm)
    content["structure"] = structure
    return content


# --------------------------------------------------------------------------
# one attempt
# --------------------------------------------------------------------------

def run_attempt(ctx, arm, attempt_dir, epoch, previous_cut=None, proof=(),
                interrupted_dir=None, candidate_profile=None,
                interruption_ns=mc.DEFAULT_INTERRUPTION_NS,
                pairs=None, run_id="md4", stop_after=None, mutations=None,
                attempt_id=None):
    """Run one attempt at one epoch. Raises Invalid on any refusal."""
    attempt_dir = Path(attempt_dir)
    journal = attempt_dir / "attempt.jsonl"
    need("no_resume", not journal.exists(),
         "the attempt directory already holds an attempt; an attempt is never resumed")
    for name in ("evidence.json", "negative", "candidate", "replay"):
        need("no_resume", not (attempt_dir / name).exists(),
             "the attempt directory already holds %s; every attempt uses fresh output"
             % name)
    need("epoch", type(epoch) is int and 0 < epoch < 2 ** 63,
         "the epoch must be a positive integer supplied by the trusted caller")
    need("epoch", stop_after is None or stop_after in STOP_STAGES,
         "unknown stop stage %r" % (stop_after,))
    need("recipe_binding", valid_identity(run_id), "the run identity is not a bounded token")
    attempt_id = run_id if attempt_id is None else attempt_id
    need("recipe_binding", valid_identity(attempt_id),
         "the attempt identity is not a bounded token")
    need("recipe_binding", arm in ctx.manifest["arms"], "unknown arm %r" % (arm,))
    n_pairs = ctx.rules["plan"]["pairs"] if pairs is None else pairs
    need("recipe_binding", is_int(n_pairs) and n_pairs == ctx.rules["plan"]["pairs"],
         "the pair count must be the frozen plan value %d" % ctx.rules["plan"]["pairs"])
    need("recipe_binding", is_int(interruption_ns) and interruption_ns > 0,
         "the interruption must be a positive integer nanosecond count")
    profile = dict(candidate_profile or {})
    for p in profile_problems(profile):
        need("recipe_binding", False, "candidate profile: %s" % p)
    check_work = declared_work(merged_profile(profile))
    need("matched_work", check_work == declared_work(fx.DEFAULT_PROFILE),
         "a candidate may not move the declared matched work (streams, steps or commit cycle)")
    for p in mutation_problems([m for ms in (mutations or {}).values() for m in ms]):
        need("recipe_binding", False, "mutation: %s" % p)
    work = matched_work()
    recipe = canonical_plan(n_pairs, profile, interruption_ns, mutations)
    plan = {"pairs": n_pairs, "candidate_profile": profile,
            "interruption_ns": interruption_ns, "recipe": recipe}

    if epoch == 1:
        need("recovery_proof", previous_cut is None and not proof,
             "epoch 1 must not carry a recovery proof")
        need("recovery_proof", interrupted_dir is None,
             "epoch 1 has no predecessor to recover from")
        proof_lines = []
    else:
        need("recovery_proof", type(previous_cut) is bytes and len(previous_cut) == 32,
             "epoch %d needs the 32-byte digest of the interrupted prefix" % epoch)
        want = proof_expected(ctx.a114, epoch - 1, previous_cut, epoch)
        need("recovery_proof", tuple(proof) == want,
             "the recovery proof is not the six receipts bound to the cut, old and new epoch")
        need("recovery_proof", interrupted_dir is not None,
             "epoch %d must name the interrupted attempt it recovers from" % epoch)
        predecessor_identity(ctx, interrupted_dir, epoch, arm, attempt_id)
        need("recovery_proof", attempt_digest(interrupted_dir) == previous_cut,
             "the supplied cut is not the digest of the interrupted attempt")
        proof_lines = list(want)

    attempt_dir.mkdir(parents=True, exist_ok=True)
    k = key(epoch, arm)
    head = attempt_head(ctx, k)
    written = list(proof_lines)

    def flush(extra=()):
        journal.write_bytes(b"".join(written + list(extra)))

    def interrupt(stage):
        flush([ctx.a114.wire("attempt_interrupted", k, stage, len(written), attempt_id)])
        cut = attempt_digest(attempt_dir)
        return {"status": "interrupted", "stage": stage, "epoch": epoch, "arm": arm,
                "run_id": run_id, "attempt_id": attempt_id, "previous_cut": cut.hex(),
                "authorized": False,
                "reason": "fail-stop; this attempt can never be resumed and its prefix "
                          "can never be used as a decision",
                "claims": dict(CLAIMS)}

    if stop_after == "open":
        written.append(head[0])
        flush()
        return interrupt("open")
    written.extend(head)
    flush()
    if stop_after == "start":
        return interrupt("start")

    neg = mc.run_comparison(ctx.manifest, ctx.rules, arm, attempt_dir / "negative", None,
                            interruption_ns, negative=True, pairs=n_pairs,
                            run_id=run_id + "-negative")
    if stop_after == "negative":
        return interrupt("negative")
    need("negative_control", neg.get("outcome") == "no_change",
         "the negative control reported %r (%s)" % (neg.get("outcome"), neg.get("reason")))
    cand = mc.run_comparison(ctx.manifest, ctx.rules, arm, attempt_dir / "candidate",
                             profile, interruption_ns, negative=False,
                             pairs=n_pairs, run_id=run_id,
                             noise_band=neg["noise_band_log_ratio"])
    if stop_after == "candidate":
        return interrupt("candidate")
    need("md1_outcome", cand.get("outcome") in ("change", "no_change"),
         "md1 reported %r (%s)" % (cand.get("outcome"), cand.get("reason")))

    derived = derive(ctx, arm, recipe, work)
    if derived["failures"]:
        raise Invalid(derived["failures"])
    need("recipe_binding",
         results_projection(derived["results"]) == results_projection(cand["pairs"])
         and [pair_identity(r) for r in derived["results"]]
         == [pair_identity(r) for r in cand["pairs"]],
         "the re-derived pairs do not match the pairs md1 recorded, including step time, "
         "spans and per-stream delivery")
    _, bal = paired_gate(ctx, derived["rows"])
    verdict, why = combine(cand["outcome"], cand.get("direction"), bal["verdict"])

    evidence = compose_evidence(ctx, epoch, arm, run_id, attempt_id, previous_cut, plan,
                                work, neg, cand, derived, bal, verdict, why)
    ev_bytes = (json.dumps(evidence, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (attempt_dir / "evidence.json").write_bytes(ev_bytes)
    tail, root = attempt_tail(ctx, k, head, ev_bytes, counts_from(evidence),
                              evidence["n_records"])
    n_streams = len(evidence["stream_counts"])
    if stop_after == "evidence":
        written.extend(tail[:2 + n_streams])
        flush()
        return interrupt("evidence")
    written.extend(tail)
    flush()
    if stop_after == "sealed":
        return interrupt("sealed")

    replayed = replay_content(ctx, attempt_dir, interrupted_dir, epoch, arm)
    need("replay", replayed["verdict"] == verdict,
         "the post-rollback replay does not reproduce the sealed verdict")
    written.append(close_record(ctx, epoch, proof_lines, tail[-1]))
    flush()
    verify_attempt(ctx, bounded_lines(journal, "chain"), ev_bytes)
    return {
        "status": "synthetic_only", "authorized": False, "epoch": epoch, "arm": arm,
        "run_id": run_id, "attempt_id": attempt_id, "verdict": verdict,
        "verdict_reason": why, "paired": evidence["paired"], "md1": evidence["md1"],
        "negative": evidence["negative"], "root": root,
        "previous_cut": evidence.get("previous_cut"),
        "claims": dict(CLAIMS),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="md4 integrated fixture-only gate")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--vendor", required=True)
    ap.add_argument("--events")
    ap.add_argument("--pin")
    ap.add_argument("--expect-manifest-sha256", required=True,
                    help="externally expected sha256 of the frozen manifest file")
    ap.add_argument("--expect-rules-sha256", required=True,
                    help="externally expected sha256 of the decision rules file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="y12", choices=("y12", "c13"))
    ap.add_argument("--epoch", type=int, default=1)
    ap.add_argument("--previous-cut")
    ap.add_argument("--interrupted-dir")
    ap.add_argument("--profile", default="{}")
    ap.add_argument("--pairs", type=int)
    ap.add_argument("--run-id", default="md4")
    ap.add_argument("--attempt-id")
    ap.add_argument("--stop-after", choices=STOP_STAGES)
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args(argv)

    try:
        ctx = load_frozen(args.manifest, args.rules, args.vendor, args.events, args.pin,
                          sources=(Path(__file__),),
                          expect_manifest_sha256=args.expect_manifest_sha256,
                          expect_rules_sha256=args.expect_rules_sha256)
        if args.replay:
            out = replay(ctx, args.out, args.interrupted_dir, args.epoch, args.arm)
            print("replay verdict: %s (%s)" % (out["verdict"], out["reason"]))
            return 0
        proof = ()
        cut = bytes.fromhex(args.previous_cut) if args.previous_cut else None
        if args.epoch > 1:
            proof = proof_expected(ctx.a114, args.epoch - 1, cut, args.epoch)
        out = run_attempt(ctx, args.arm, args.out, args.epoch, previous_cut=cut, proof=proof,
                          interrupted_dir=args.interrupted_dir,
                          candidate_profile=json.loads(args.profile), pairs=args.pairs,
                          run_id=args.run_id, stop_after=args.stop_after,
                          attempt_id=args.attempt_id)
        print("%s verdict: %s (%s)" % (out["status"], out.get("verdict"), out.get("reason")))
        return 3 if out["status"] == "interrupted" else 0
    except Invalid as exc:
        for gate, reason in exc.failures:
            print("REFUSED %s: %s" % (gate, reason), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())