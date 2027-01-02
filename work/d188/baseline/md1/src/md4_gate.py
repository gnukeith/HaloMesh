#!/usr/bin/env python3
"""md4 integrated gate: frozen md1 manifest and interruption controller, a114
irreversible-failure rules, and d133 repeat-level paired evidence.

Fixture-only. It opens no socket, spawns no process, touches no device, service or
target, and reads no workload. Every number it produces is a property of a synthetic
fixture. It never emits a hardware speed or primary claim.

An attempt is one epoch of the comparison. An interrupted attempt is irreversible: it
can never be resumed, and its prefix can never be used as a decision. A later epoch
needs the six a114 recovery receipts bound to the digest of the interrupted prefix, the
old epoch and the new epoch, and then a full fresh campaign. The decision metric is
d133's repeat-level paired log ratio over complete matched work; pooled-token, engine
and rollback-credit rivals are reported for contrast only and never decide.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import md1_controller as mc
import md1_fixture as fx

SCHEMA = "md4-integrated-attempt/1"
KEY_PHASE = "attempt"
RANKS = (0, 1, 2)
RECOVERY_STAGES = ("recover", "verify_base")
STOP_STAGES = ("open", "start", "negative", "candidate", "evidence", "sealed")
MUTATIONS = ("reverse_stream", "drop_kind", "dup_kind", "set_domain", "set_observation")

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


# --------------------------------------------------------------------------
# frozen inputs and pinned vendor modules
# --------------------------------------------------------------------------

class Ctx:
    __slots__ = ("manifest", "rules", "a114", "d133")

    def __init__(self, manifest, rules, a114, d133):
        self.manifest = manifest
        self.rules = rules
        self.a114 = a114
        self.d133 = d133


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
                sources=()):
    """Bind the frozen md1 manifest, the decision rules, the vendor pins and our own source."""
    manifest, rules, problems = mc.load_and_verify(Path(manifest_path), Path(rules_path))
    if problems:
        raise Invalid([("rules" if "decision rules" in p else "manifest", p)
                       for p in problems])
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
    return Ctx(manifest, rules, a114, d133)


# --------------------------------------------------------------------------
# matched task and evidence-contract gates
# --------------------------------------------------------------------------

def matched_work(profile=None):
    """Pre-registered matched generation target per stream, from the declared plan only."""
    p = dict(fx.DEFAULT_PROFILE)
    p.update(profile or {})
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


def derive(ctx, arm, recipe, work_target):
    """Rebuild every pair from its recipe and run every md4 gate. Nothing is skipped."""
    failures, rows, results, digests = [], [], [], {}
    for rec in recipe:
        built, base, cand, res, ov = derive_pair(ctx, arm, rec)
        results.append(res)
        b_dom, c_dom = arm_domain(built["base"]), arm_domain(built["cand"])
        check("cross_arm_domain", b_dom == c_dom and len(b_dom) == 1,
              "pair %d arms were observed on %s and %s"
              % (rec["pair"], sorted(b_dom), sorted(c_dom)), failures)
        for side, run in (("base", built["base"]), ("candidate", built["cand"])):
            order, ordinal = event_contract(run)
            check("event_order", not order,
                  "pair %d %s: %s" % (rec["pair"], side, "; ".join(order)), failures)
            check("event_ordinals", not ordinal,
                  "pair %d %s: %s" % (rec["pair"], side, "; ".join(ordinal)), failures)
        check("matched_work", base["status"] == "ok" and cand["status"] == "ok",
              "pair %d arm status base=%s candidate=%s"
              % (rec["pair"], base["status"], cand["status"]), failures)
        if base["status"] != "ok" or cand["status"] != "ok":
            continue
        for i in range(built["base"]["declared"]["streams"]):
            bp, cp = stream_path(built["base"], i), stream_path(built["cand"], i)
            check("cross_arm_path", bp == cp and bp in ("warm", "cold"),
                  "pair %d stream %d path base=%s candidate=%s"
                  % (rec["pair"], i, bp, cp), failures)
        for side, run, an, lab in (("base", built["base"], base, "base"),
                                   ("candidate", built["cand"], cand, "candidate")):
            side_rows = arm_rows(run, an, lab, work_target, ov.get(side))
            for r in side_rows:
                check("matched_work", len(r["client_ticks"]) == work_target,
                      "pair %d %s stream %d delivered %d, matched target is %d"
                      % (rec["pair"], lab, r["stream"], len(r["client_ticks"]), work_target),
                      failures)
            rows.extend(side_rows)
            digests["%d/%s" % (rec["pair"], lab)] = sha256_bytes(canonical(run["events"]))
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


def verify_attempt(ctx, lines, ev_bytes):
    """Strict structural check: the journal must be exactly the chain the evidence implies."""
    need("chain", bool(lines), "the attempt journal is empty")
    for i, raw in enumerate(lines):
        need("chain", type(raw) is bytes and 0 < len(raw) <= 512, "record %d size" % i)
        need("chain", _label(raw) is not None, "record %d is not a labelled wire record" % i)
    evidence = json.loads(ev_bytes)
    need("chain", type(evidence) is dict and evidence.get("schema") == SCHEMA,
         "evidence schema is not %s" % SCHEMA)
    epoch = evidence["epoch"]
    n = 0
    while n < len(lines) and _label(lines[n]) in RECOVERY_STAGES:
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
            raise Invalid([("chain", "record %d is %r, expected %r"
                            % (i, got[:72], exp[:72]))])
    return {"epoch": epoch, "proof_lines": proof_lines, "records": len(lines)}


# --------------------------------------------------------------------------
# replay: re-prove the verdict from the sealed evidence alone
# --------------------------------------------------------------------------

def replay_content(ctx, attempt_dir, interrupted_dir=None):
    """Re-run every check from the sealed recipe. No live object is reused."""
    attempt_dir = Path(attempt_dir)
    ev_bytes = (attempt_dir / "evidence.json").read_bytes()
    evidence = json.loads(ev_bytes)
    if evidence["epoch"] > 1 and interrupted_dir is not None:
        need("recovery_proof", interrupted_ok(interrupted_dir),
             "%s does not hold an interrupted attempt" % (interrupted_dir,))
        need("recovery_proof",
             attempt_digest(interrupted_dir) == bytes.fromhex(evidence["previous_cut"]),
             "the sealed cut is not the digest of the interrupted attempt")
    arm = evidence["arm"]
    work = evidence["work_target"]
    scratch = attempt_dir / "replay"
    neg = mc.run_comparison(ctx.manifest, ctx.rules, arm, scratch / "negative", None,
                            evidence["interruption_ns"], negative=True,
                            pairs=evidence["pairs"], run_id=evidence["run_id"] + "-replay-neg")
    need("negative_control", neg.get("outcome") == evidence["negative"]["outcome"]
         and neg.get("noise_band_log_ratio") == evidence["negative"]["noise_band_log_ratio"],
         "the replayed negative control does not reproduce the sealed one")
    cand = mc.run_comparison(ctx.manifest, ctx.rules, arm, scratch / "candidate",
                             evidence["candidate_profile"], evidence["interruption_ns"],
                             negative=False, pairs=evidence["pairs"],
                             run_id=evidence["run_id"] + "-replay",
                             noise_band=evidence["negative"]["noise_band_log_ratio"])
    need("md1_outcome", cand.get("outcome") == evidence["md1"]["outcome"]
         and cand.get("direction") == evidence["md1"]["direction"],
         "the replayed md1 decision does not reproduce the sealed one")
    derived = derive(ctx, arm, evidence["recipe"], work)
    if derived["failures"]:
        raise Invalid(derived["failures"])
    need("recipe_binding", derived["arm_digests"] == evidence["arm_digests"],
         "the sealed recipe does not reproduce the sealed arm evidence")
    need("recipe_binding", derived["stream_counts"] == evidence["stream_counts"],
         "the sealed recipe does not reproduce the sealed stream counts")
    need("recipe_binding", derived["n_records"] == evidence["n_records"],
         "the sealed recipe does not reproduce the sealed record count")
    need("recipe_binding", derived["results_digest"] == evidence["results_digest"],
         "the sealed recipe does not reproduce the sealed pair results")
    need("recipe_binding",
         results_projection(derived["results"]) == results_projection(cand["pairs"]),
         "the re-derived pairs do not match the pairs md1 recorded")
    _, bal = paired_gate(ctx, derived["rows"])
    verdict, why = combine(evidence["md1"]["outcome"], evidence["md1"]["direction"],
                           bal["verdict"])
    need("replay", verdict == evidence["verdict"],
         "replay verdict %r does not match the sealed verdict %r" % (verdict, evidence["verdict"]))
    need("no_speed_claim", evidence["claims"] == CLAIMS,
         "the sealed claims are not the fixture-only claims")
    return {"verdict": verdict, "reason": why, "paired": bal, "epoch": evidence["epoch"]}


def replay(ctx, attempt_dir, interrupted_dir=None):
    """Full replay: structure, then content. This is what a reviewer runs."""
    attempt_dir = Path(attempt_dir)
    journal = attempt_dir / "attempt.jsonl"
    need("replay", journal.is_file(), "there is no attempt journal")
    need("replay", (attempt_dir / "evidence.json").is_file(), "there is no sealed evidence")
    lines = journal.read_bytes().splitlines(keepends=True)
    ev_bytes = (attempt_dir / "evidence.json").read_bytes()
    structure = verify_attempt(ctx, lines, ev_bytes)
    content = replay_content(ctx, attempt_dir, interrupted_dir)
    content["structure"] = structure
    return content


# --------------------------------------------------------------------------
# one attempt
# --------------------------------------------------------------------------

def attempt_digest(attempt_dir):
    """Digest of every byte the interrupted attempt produced."""
    h = hashlib.sha256()
    base = Path(attempt_dir)
    for p in sorted(base.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(base)).encode("utf-8") + b"\0")
            h.update(p.read_bytes() + b"\0")
    return h.digest()


def interrupted_ok(attempt_dir):
    """True when the directory really holds an interrupted attempt, not a sealed one."""
    journal = Path(attempt_dir) / "attempt.jsonl"
    if not journal.is_file():
        return False
    labels = [_label(x) for x in journal.read_bytes().splitlines(keepends=True)]
    return bool(labels) and labels[-1] == "attempt_interrupted" and "close" not in labels


def make_recipe(n_pairs, candidate_profile, interruption_ns, mutations=None):
    return [{"pair": p, "candidate_profile": candidate_profile or {},
             "interruption_ns": interruption_ns, "negative": False,
             "mutations": list((mutations or {}).get(p, []))}
            for p in range(n_pairs)]


def run_attempt(ctx, arm, attempt_dir, epoch, previous_cut=None, proof=(),
                interrupted_dir=None, candidate_profile=None,
                interruption_ns=mc.DEFAULT_INTERRUPTION_NS,
                pairs=None, run_id="md4", stop_after=None, mutations=None):
    """Run one attempt at one epoch. Raises Invalid on any refusal."""
    attempt_dir = Path(attempt_dir)
    journal = attempt_dir / "attempt.jsonl"
    need("no_resume", not journal.exists(),
         "the attempt directory already holds an attempt; an attempt is never resumed")
    need("epoch", type(epoch) is int and 0 < epoch < 2 ** 63,
         "the epoch must be a positive integer supplied by the trusted caller")
    need("epoch", stop_after is None or stop_after in STOP_STAGES,
         "unknown stop stage %r" % (stop_after,))
    if epoch == 1:
        need("recovery_proof", previous_cut is None and not proof,
             "epoch 1 must not carry a recovery proof")
        proof_lines = []
    else:
        need("recovery_proof", type(previous_cut) is bytes and len(previous_cut) == 32,
             "epoch %d needs the 32-byte digest of the interrupted prefix" % epoch)
        want = proof_expected(ctx.a114, epoch - 1, previous_cut, epoch)
        need("recovery_proof", tuple(proof) == want,
             "the recovery proof is not the six receipts bound to the cut, old and new epoch")
        need("recovery_proof", interrupted_dir is not None,
             "epoch %d must name the interrupted attempt it recovers from" % epoch)
        need("recovery_proof", interrupted_ok(interrupted_dir),
             "%s does not hold an interrupted attempt" % (interrupted_dir,))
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
        flush([ctx.a114.wire("attempt_interrupted", k, stage, len(written))])
        cut = attempt_digest(attempt_dir)
        return {"status": "interrupted", "stage": stage, "epoch": epoch, "arm": arm,
                "run_id": run_id, "previous_cut": cut.hex(), "authorized": False,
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

    n_pairs = ctx.rules["plan"]["pairs"] if pairs is None else pairs
    neg = mc.run_comparison(ctx.manifest, ctx.rules, arm, attempt_dir / "negative", None,
                            interruption_ns, negative=True, pairs=n_pairs,
                            run_id=run_id + "-negative")
    if stop_after == "negative":
        return interrupt("negative")
    need("negative_control", neg.get("outcome") == "no_change",
         "the negative control reported %r (%s)" % (neg.get("outcome"), neg.get("reason")))
    cand = mc.run_comparison(ctx.manifest, ctx.rules, arm, attempt_dir / "candidate",
                             candidate_profile, interruption_ns, negative=False,
                             pairs=n_pairs, run_id=run_id,
                             noise_band=neg["noise_band_log_ratio"])
    if stop_after == "candidate":
        return interrupt("candidate")
    need("md1_outcome", cand.get("outcome") in ("change", "no_change"),
         "md1 reported %r (%s)" % (cand.get("outcome"), cand.get("reason")))

    work = matched_work()
    recipe = make_recipe(n_pairs, candidate_profile, interruption_ns, mutations)
    derived = derive(ctx, arm, recipe, work)
    if derived["failures"]:
        raise Invalid(derived["failures"])
    need("recipe_binding",
         results_projection(derived["results"]) == results_projection(cand["pairs"]),
         "the re-derived pairs do not match the pairs md1 recorded")
    _, bal = paired_gate(ctx, derived["rows"])
    verdict, why = combine(cand["outcome"], cand.get("direction"), bal["verdict"])

    evidence = {
        "schema": SCHEMA, "epoch": epoch, "arm": arm, "run_id": run_id,
        "manifest_self_sha256": ctx.manifest["self_sha256"],
        "decision_rules_sha256": ctx.manifest["decision_rules"]["sha256"],
        "a114_manifest_pin": ctx.a114.MANIFEST, "a114_events_pin": ctx.a114.EVENTS,
        "interruption_ns": interruption_ns, "pairs": n_pairs,
        "candidate_profile": candidate_profile or {},
        "work_target": work, "recipe": recipe,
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
        evidence["previous_cut"] = previous_cut.hex()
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

    replayed = replay_content(ctx, attempt_dir)
    need("replay", replayed["verdict"] == verdict,
         "the post-rollback replay does not reproduce the sealed verdict")
    written.append(close_record(ctx, epoch, proof_lines, tail[-1]))
    flush()
    verify_attempt(ctx, journal.read_bytes().splitlines(keepends=True), ev_bytes)
    return {
        "status": "synthetic_only", "authorized": False, "epoch": epoch, "arm": arm,
        "run_id": run_id, "verdict": verdict, "verdict_reason": why,
        "paired": evidence["paired"], "md1": evidence["md1"],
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
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="y12", choices=("y12", "c13"))
    ap.add_argument("--epoch", type=int, default=1)
    ap.add_argument("--previous-cut")
    ap.add_argument("--interrupted-dir")
    ap.add_argument("--profile", default="{}")
    ap.add_argument("--pairs", type=int)
    ap.add_argument("--run-id", default="md4")
    ap.add_argument("--stop-after", choices=STOP_STAGES)
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args(argv)

    try:
        ctx = load_frozen(args.manifest, args.rules, args.vendor, args.events, args.pin,
                          sources=(Path(__file__),))
        if args.replay:
            out = replay(ctx, args.out, args.interrupted_dir)
            print("replay verdict: %s (%s)" % (out["verdict"], out["reason"]))
            return 0
        proof = ()
        cut = bytes.fromhex(args.previous_cut) if args.previous_cut else None
        if args.epoch > 1:
            proof = proof_expected(ctx.a114, args.epoch - 1, cut, args.epoch)
        out = run_attempt(ctx, args.arm, args.out, args.epoch, previous_cut=cut, proof=proof,
                          interrupted_dir=args.interrupted_dir,
                          candidate_profile=json.loads(args.profile), pairs=args.pairs,
                          run_id=args.run_id, stop_after=args.stop_after)
        print("%s verdict: %s (%s)" % (out["status"], out.get("verdict"), out.get("reason")))
        return 0
    except Invalid as exc:
        for gate, reason in exc.failures:
            print("REFUSED %s: %s" % (gate, reason), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
