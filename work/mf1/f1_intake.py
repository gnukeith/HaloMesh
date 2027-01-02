"""Strict paired-event intake for the F1 first-divergence comparison.

Development-only. Synthetic and aggregate data only: no logs, weights, hardware,
services, network access or execution of upstream code.

Design rules enforced here:
  * every record carries the full link vocabulary (arm, repeat, request, stream, step,
    slot, rank, domain, time_ns, kind, ordinal, count);
  * a missing value stays unknown and is never coerced to zero;
  * counts stay separated per kind and are never merged;
  * a record that lacks a field required for its kind is reported as missing evidence,
    naming the field, the kind and the ordinal.
"""
from __future__ import annotations

import hashlib
import struct

SCHEMA_VERSION = "hm-f1-intake-v1"
GENESIS = hashlib.sha256(b"hm-f1-prior-v1").hexdigest()

LINK_FIELDS = ("arm", "repeat", "request", "stream", "step", "slot", "rank",
               "domain", "time_ns", "kind", "ordinal", "count")

KINDS = frozenset((
    "arrival", "queue", "prefix_lookup", "restore", "prefill_begin", "prefill_end",
    "proposal_offer", "realized_draft", "verification", "accepted_prefix", "correction",
    "bonus", "target_commit", "callback", "client_receipt", "first_engine_token",
    "reasoning_event", "first_visible_answer", "tool_request", "guard_decision",
    "execution", "result_receipt", "ingestion", "resumed_engine_generation",
    "resumed_visible_answer", "completion", "failure",
))

TARGET_KINDS = ("target_commit",)
DECISION_KINDS = ("verification", "accepted_prefix", "correction", "bonus")
DELIVERY_KINDS = ("callback", "client_receipt")
CACHE_KINDS = ("prefix_lookup", "restore", "prefill_begin", "prefill_end")
PROPOSAL_KINDS = ("proposal_offer", "realized_draft")

STAGES = ("target", "decision", "delivery")
STAGE_KINDS = {"target": TARGET_KINDS, "decision": DECISION_KINDS,
               "delivery": DELIVERY_KINDS}

# state identity carried on every stage record: cache state must survive through
# target, decision and delivery, not only through prefill.
STATE_EQUAL_FIELDS = ("cache_key_digest", "input_count", "reused", "executed",
                      "prefix_start", "prefix_end", "history_end", "rank")
STATE_PRESENT_FIELDS = ("cache_id", "step", "slot")

SAMPLING_FIELDS = ("temperature", "top_k", "top_p")
RNG_FIELDS = ("seed", "step_id", "seq_id", "emit_index")

REQUIRED_PAYLOAD = {
    "target_commit": ("token_id", "abs_pos", "prior_digest", "state_in", "sampling",
                      "logits_present"),
    "verification": ("state_in", "counts"),
    "accepted_prefix": ("state_in", "counts"),
    "correction": ("state_in", "counts"),
    "bonus": ("state_in", "counts"),
    "callback": ("token_id", "abs_pos", "prior_digest", "state_in", "flags"),
    "client_receipt": ("token_id", "abs_pos", "prior_digest", "state_in", "flags"),
    "prefix_lookup": ("state_in",),
    "restore": ("state_in",),
    "prefill_begin": ("state_in", "counts"),
    "prefill_end": ("state_in", "counts"),
    "proposal_offer": ("state_in",),
    "realized_draft": ("state_in",),
}

REQUIRED_COUNT_KEYS = {
    "prefill_begin": ("input_count", "reused", "executed"),
    "prefill_end": ("input_count", "reused", "executed"),
    "verification": ("offered", "eligible", "executed", "rejected", "discarded",
                     "unused", "replay"),
    "accepted_prefix": ("accepted",),
    "correction": ("corrected",),
    "bonus": ("bonus",),
}

MODES = ("greedy", "sampled_seeded_replay", "sampled_law")

EVIDENCE_CLASSES = (
    ("per_ordinal_target_tokens",
     "target_commit per ordinal with token_id, abs_pos, prior_digest, state_in, "
     "sampling and logits_present"),
    ("per_ordinal_decision_counts",
     "verification, accepted_prefix, correction and bonus per ordinal with state_in "
     "and per-kind counts"),
    ("per_ordinal_delivery",
     "callback and client_receipt per ordinal with token_id, abs_pos, prior_digest, "
     "state_in and flags"),
    ("per_request_cache_state",
     "prefix_lookup, restore, prefill_begin and prefill_end with state_in and "
     "input_count, reused, executed"),
    ("engine_prior_identity",
     "per-ordinal prior_digest chained from the arm prompt digest"),
    ("state_identity_per_stage",
     "state_in on every stage record with " + ", ".join(STATE_EQUAL_FIELDS)),
    ("mode_control",
     "sampling.temperature on every target record; greedy requires exactly 0"),
    ("rng_identity",
     "rng seed, step_id, seq_id and emit_index for sampled seeded replay"),
    ("distribution_evidence",
     "per-ordinal distribution or logit digest for sampled-law comparison"),
)


def problem(code, *, arm=None, kind=None, ordinal=None, field=None, detail=""):
    return {"code": code, "arm": arm, "kind": kind, "ordinal": ordinal,
            "field": field, "detail": detail}


def _is_int(v):
    return type(v) is int


def _is_num(v):
    return type(v) in (int, float)


def _is_hex64(v):
    return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def chain_step(prev_hex, token_id):
    """Chained prior-identity digest: one step per recorded token id."""
    return hashlib.sha256(bytes.fromhex(prev_hex) + struct.pack("<I", token_id)).hexdigest()


def chain_over(ids, start=GENESIS):
    d = start
    for t in ids:
        d = chain_step(d, t)
    return d


def _check_state_in(st, where, out, arm, kind, ordinal):
    if type(st) is not dict:
        out.append(problem("SCHEMA_INVALID", arm=arm, kind=kind, ordinal=ordinal,
                           field=where + ".state_in", detail="expected object"))
        return
    for f in STATE_EQUAL_FIELDS + STATE_PRESENT_FIELDS:
        if f not in st:
            out.append(problem("MISSING_STATE_CONTROL", arm=arm, kind=kind,
                               ordinal=ordinal, field="state_in." + f,
                               detail="state control absent"))
            continue
        v = st[f]
        if f == "cache_key_digest":
            if not _is_hex64(v):
                out.append(problem("SCHEMA_INVALID", arm=arm, kind=kind, ordinal=ordinal,
                                   field="state_in." + f, detail="expected 64 hex chars"))
        elif f in ("slot", "cache_id"):
            if v is not None and not _is_int(v):
                out.append(problem("SCHEMA_INVALID", arm=arm, kind=kind, ordinal=ordinal,
                                   field="state_in." + f, detail="expected int or null"))
        elif not _is_int(v) or v < 0:
            out.append(problem("SCHEMA_INVALID", arm=arm, kind=kind, ordinal=ordinal,
                               field="state_in." + f,
                               detail="expected non-negative int"))


def _check_counts(rec, out, arm, kind, ordinal):
    counts = rec.get("counts")
    if type(counts) is not dict:
        out.append(problem("SCHEMA_INVALID", arm=arm, kind=kind, ordinal=ordinal,
                           field="counts", detail="expected object"))
        return
    want = REQUIRED_COUNT_KEYS.get(kind, ())
    if set(counts) != set(want):
        missing = sorted(set(want) - set(counts))
        extra = sorted(set(counts) - set(want))
        if missing:
            for f in missing:
                out.append(problem("MISSING_DATA", arm=arm, kind=kind, ordinal=ordinal,
                                   field="counts." + f, detail="count absent"))
        if extra:
            out.append(problem("SCHEMA_INVALID", arm=arm, kind=kind, ordinal=ordinal,
                               field="counts", detail="unexpected count keys " + ",".join(extra)))
    for f in want:
        if f in counts and (not _is_int(counts[f]) or counts[f] < 0):
            out.append(problem("SCHEMA_INVALID", arm=arm, kind=kind, ordinal=ordinal,
                               field="counts." + f, detail="expected non-negative int"))


def check_record(rec, arm_name, index):
    out = []
    if type(rec) is not dict:
        return [problem("SCHEMA_INVALID", arm=arm_name, field="events[%d]" % index,
                        detail="expected object")]
    kind = rec.get("kind")
    ordinal = rec.get("ordinal")
    for f in LINK_FIELDS:
        if f not in rec:
            out.append(problem("MISSING_DATA", arm=arm_name, kind=kind, ordinal=ordinal,
                               field=f, detail="link field absent"))
    if kind not in KINDS:
        out.append(problem("SCHEMA_INVALID", arm=arm_name, kind=kind, ordinal=ordinal,
                           field="kind", detail="kind outside the closed vocabulary"))
        return out
    for f, ok, why in (
        ("arm", lambda v: type(v) is str, "expected string"),
        ("repeat", lambda v: _is_int(v) and v >= 0, "expected non-negative int"),
        ("request", lambda v: type(v) is str, "expected string"),
        ("stream", _is_int, "expected int"),
        ("step", _is_int, "expected int"),
        ("slot", lambda v: v is None or _is_int(v), "expected int or null"),
        ("rank", _is_int, "expected int"),
        ("domain", lambda v: type(v) is str, "expected string"),
        ("time_ns", lambda v: _is_int(v) and v >= 0, "expected non-negative int"),
        ("ordinal", lambda v: _is_int(v) and v >= 0, "expected non-negative int"),
        ("count", lambda v: _is_int(v) and v >= 1, "expected positive int"),
    ):
        if f in rec and not ok(rec[f]):
            out.append(problem("SCHEMA_INVALID", arm=arm_name, kind=kind, ordinal=ordinal,
                               field=f, detail=why))
    if "arm" in rec and rec["arm"] != arm_name:
        out.append(problem("SCHEMA_INVALID", arm=arm_name, kind=kind, ordinal=ordinal,
                           field="arm", detail="record arm differs from arm name"))
    for f in REQUIRED_PAYLOAD.get(kind, ()):
        if f not in rec:
            code = "MISSING_STATE_CONTROL" if f == "state_in" else "MISSING_DATA"
            out.append(problem(code, arm=arm_name, kind=kind, ordinal=ordinal, field=f,
                               detail="required field absent"))
    if "state_in" in rec:
        _check_state_in(rec["state_in"], "record", out, arm_name, kind, ordinal)
    if "counts" in rec:
        _check_counts(rec, out, arm_name, kind, ordinal)
    if "token_id" in rec and (not _is_int(rec["token_id"]) or rec["token_id"] < 0):
        out.append(problem("SCHEMA_INVALID", arm=arm_name, kind=kind, ordinal=ordinal,
                           field="token_id", detail="expected non-negative int"))
    if "abs_pos" in rec and (not _is_int(rec["abs_pos"]) or rec["abs_pos"] < 0):
        out.append(problem("SCHEMA_INVALID", arm=arm_name, kind=kind, ordinal=ordinal,
                           field="abs_pos", detail="expected non-negative int"))
    if "prior_digest" in rec and not _is_hex64(rec["prior_digest"]):
        out.append(problem("SCHEMA_INVALID", arm=arm_name, kind=kind, ordinal=ordinal,
                           field="prior_digest", detail="expected 64 hex chars"))
    if "flags" in rec and not _is_int(rec["flags"]):
        out.append(problem("SCHEMA_INVALID", arm=arm_name, kind=kind, ordinal=ordinal,
                           field="flags", detail="expected int"))
    if "logits_present" in rec and type(rec["logits_present"]) is not bool:
        out.append(problem("SCHEMA_INVALID", arm=arm_name, kind=kind, ordinal=ordinal,
                           field="logits_present", detail="expected boolean"))
    if "sampling" in rec:
        sp = rec["sampling"]
        if type(sp) is not dict:
            out.append(problem("SCHEMA_INVALID", arm=arm_name, kind=kind, ordinal=ordinal,
                               field="sampling", detail="expected object"))
        else:
            for f in SAMPLING_FIELDS:
                if f not in sp:
                    out.append(problem("MISSING_STATE_CONTROL", arm=arm_name, kind=kind,
                                       ordinal=ordinal, field="sampling." + f,
                                       detail="mode control absent"))
                elif f == "top_k" and not _is_int(sp[f]):
                    out.append(problem("SCHEMA_INVALID", arm=arm_name, kind=kind,
                                       ordinal=ordinal, field="sampling." + f,
                                       detail="expected int"))
                elif f != "top_k" and not _is_num(sp[f]):
                    out.append(problem("SCHEMA_INVALID", arm=arm_name, kind=kind,
                                       ordinal=ordinal, field="sampling." + f,
                                       detail="expected number"))
    if "rng" in rec and type(rec["rng"]) is not dict:
        out.append(problem("SCHEMA_INVALID", arm=arm_name, kind=kind, ordinal=ordinal,
                           field="rng", detail="expected object"))
    return out


def check_arm(arm):
    """Validate one arm. Returns (problems, view) where view indexes records by kind."""
    out = []
    if type(arm) is not dict:
        return [problem("SCHEMA_INVALID", detail="arm must be an object")], None
    name = arm.get("arm")
    for f in ("arm", "repeat", "request", "stream", "mode", "provenance", "prompt_digest",
              "first_ordinal", "events"):
        if f not in arm:
            out.append(problem("MISSING_DATA", arm=name, field=f, detail="arm field absent"))
    if out:
        return out, None
    base = arm["first_ordinal"]
    if not _is_int(base) or base < 0:
        out.append(problem("SCHEMA_INVALID", arm=name, field="first_ordinal",
                           detail="expected non-negative int"))
        base = 0
    if arm["mode"] not in MODES:
        out.append(problem("SCHEMA_INVALID", arm=name, field="mode",
                           detail="mode outside the closed vocabulary"))
    if not _is_hex64(arm["prompt_digest"]):
        out.append(problem("SCHEMA_INVALID", arm=name, field="prompt_digest",
                           detail="expected 64 hex chars"))
    events = arm["events"]
    if type(events) is not list:
        return out + [problem("SCHEMA_INVALID", arm=name, field="events",
                              detail="expected array")], None
    by_kind = {}
    for i, rec in enumerate(events):
        out.extend(check_record(rec, name, i))
        if type(rec) is dict and rec.get("kind") in KINDS:
            by_kind.setdefault(rec["kind"], []).append(rec)
    if not events:
        out.append(problem("MISSING_DATA", arm=name, field="events",
                           detail="arm carries no records"))
        return out, None

    # per-kind running count must be contiguous: a dropped record leaves a hole.
    for kind, recs in sorted(by_kind.items()):
        counts = [r.get("count") for r in recs]
        if any(not _is_int(c) for c in counts):
            continue
        for i, c in enumerate(counts):
            if c != i + 1:
                out.append(problem("COUNT_MISMATCH", arm=name, kind=kind,
                                   ordinal=recs[i].get("ordinal"), field="count",
                                   detail="expected %d, recorded %d" % (i + 1, c)))
                break

    # stage ordinals must be contiguous from the declared base ordinal.
    for kind in TARGET_KINDS + DELIVERY_KINDS:
        ords = sorted({r.get("ordinal") for r in by_kind.get(kind, [])
                       if _is_int(r.get("ordinal"))})
        for i, o in enumerate(ords):
            if o != base + i:
                out.append(problem("ORDINAL_GAP", arm=name, kind=kind, ordinal=o,
                                   field="ordinal",
                                   detail="expected %d, recorded %d" % (base + i, o)))
                break

    # one committed target token per ordinal.
    seen = {}
    for r in by_kind.get("target_commit", []):
        o = r.get("ordinal")
        if o in seen:
            out.append(problem("DUPLICATE_COMMIT", arm=name, kind="target_commit",
                               ordinal=o, field="token_id",
                               detail="more than one committed target token at this ordinal"))
        seen[o] = r

    # engine-side prior identity must chain through this arm's own committed tokens.
    if not by_kind.get("prefix_lookup"):
        out.append(problem("MISSING_STATE_CONTROL", arm=name, kind="prefix_lookup",
                           field="events", detail="no cache-state record for the request"))
    targets = {r.get("ordinal"): r for r in by_kind.get("target_commit", [])}
    if targets:
        ords = sorted(o for o in targets if _is_int(o))
        first = targets[ords[0]]
        if first.get("prior_digest") != arm["prompt_digest"]:
            out.append(problem("RECORDER_INCONSISTENT", arm=name, kind="target_commit",
                               ordinal=ords[0], field="prior_digest",
                               detail="first ordinal digest differs from the arm prompt digest"))
        for a, b in zip(ords, ords[1:]):
            if b != a + 1:
                continue
            ra, rb = targets[a], targets[b]
            if not (_is_int(ra.get("token_id")) and _is_hex64(ra.get("prior_digest"))
                    and _is_hex64(rb.get("prior_digest"))):
                continue
            if chain_step(ra["prior_digest"], ra["token_id"]) != rb["prior_digest"]:
                out.append(problem("RECORDER_INCONSISTENT", arm=name, kind="target_commit",
                                   ordinal=b, field="prior_digest",
                                   detail="digest does not extend the previous ordinal"))
    view = {"by_kind": by_kind,
            "target": {r.get("ordinal"): r for r in by_kind.get("target_commit", [])},
            "delivery": {r.get("ordinal"): r for r in by_kind.get("client_receipt", [])},
            "callback": {r.get("ordinal"): r for r in by_kind.get("callback", [])},
            "decision": {}}
    for kind in DECISION_KINDS:
        for r in by_kind.get(kind, []):
            view["decision"].setdefault(r.get("ordinal"), {})[kind] = r
    return out, view


def missing_evidence(claim):
    """Evidence classes the comparison interface requires that `claim` does not supply."""
    supplied = set()
    if type(claim) is dict:
        for key in ("events", "tape", "records"):
            if claim.get(key):
                supplied.add("per_ordinal_target_tokens")
                supplied.add("per_ordinal_decision_counts")
                supplied.add("per_ordinal_delivery")
                supplied.add("engine_prior_identity")
                supplied.add("state_identity_per_stage")
        if claim.get("cache_state"):
            supplied.add("per_request_cache_state")
        if claim.get("sampling"):
            supplied.add("mode_control")
        if claim.get("rng"):
            supplied.add("rng_identity")
        if claim.get("distribution"):
            supplied.add("distribution_evidence")
    return [{"class": name, "required": desc}
            for name, desc in EVIDENCE_CLASSES if name not in supplied]
