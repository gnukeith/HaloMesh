"""Synthetic paired-arm replay and negative controls for the F1 intake.

Every identifier here is synthetic and every stream is generated, not measured.
The cases below exercise the intake and the comparison interface; they are not
evidence about any historical run.
"""
from __future__ import annotations

import copy
import hashlib

from f1_intake import chain_over, chain_step

MAX_ORDINALS = 4096
VOCAB = 32000
MASK = (1 << 64) - 1


def _splitmix(x):
    x = (x + 0x9E3779B97F4A7C15) & MASK
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return x, (z ^ (z >> 31)) & MASK


def synth_ids(seed, n, *, vocab=VOCAB):
    if type(n) is not int or n < 0 or n > MAX_ORDINALS:
        raise ValueError("generator bound exceeded")
    out, x = [], seed & MASK
    for _ in range(n):
        x, z = _splitmix(x)
        out.append(z % vocab)
    return out


def build_arm(name, *, seed, n, prompt_len=24, prompt_seed=None, diverge_from=None, salt=0,
              cached=False, mode="greedy", temperature=0.0, with_proposal=False,
              decision="accepted_prefix", first_ordinal=0, provenance="synthetic-replay",
              request="syn-req-0001", stream=0, rank=0, repeat=0):
    if type(n) is not int or n <= 0 or n > MAX_ORDINALS:
        raise ValueError("ordinal bound exceeded")
    if type(prompt_len) is not int or prompt_len <= 0 or prompt_len > MAX_ORDINALS:
        raise ValueError("prompt bound exceeded")
    if first_ordinal < 0:
        raise ValueError("negative base ordinal")
    prompt = synth_ids(seed ^ 0xA5A5 if prompt_seed is None else prompt_seed, prompt_len)
    prompt_digest = chain_over(prompt)
    shared = synth_ids(seed, n)
    own = synth_ids(seed ^ (salt | 1), n)
    tokens = [shared[k] if (diverge_from is None or k < diverge_from) else own[k]
              for k in range(n)]
    cache_key = hashlib.sha256(("cache:" + prompt_digest).encode()).hexdigest()
    prefix_len = prompt_len // 2 if cached else 0
    reused = prefix_len
    executed = prompt_len - prefix_len
    cache_id = 7 if cached else None
    events, counters = [], {}

    def step_for(k):
        return 1000 + k

    def state(k):
        return {"cache_key_digest": cache_key, "input_count": prompt_len, "reused": reused,
                "executed": executed, "prefix_start": 0, "prefix_end": prefix_len,
                "history_end": prompt_len + k, "rank": rank, "cache_id": cache_id,
                "step": step_for(k), "slot": 0}

    def add(kind, ordinal, payload):
        counters[kind] = counters.get(kind, 0) + 1
        rec = {"arm": name, "repeat": repeat, "request": request, "stream": stream,
               "step": step_for(ordinal), "slot": 0, "rank": rank,
               "domain": "mono-" + name, "time_ns": 1_000_000 + ordinal * 1000,
               "kind": kind, "ordinal": ordinal, "count": counters[kind]}
        rec.update(payload)
        events.append(rec)

    prefill_counts = {"input_count": prompt_len, "reused": reused, "executed": executed}
    add("prefix_lookup", first_ordinal, {"state_in": state(first_ordinal)})
    if cached:
        add("restore", first_ordinal, {"state_in": state(first_ordinal)})
    add("prefill_begin", first_ordinal, {"state_in": state(first_ordinal),
                                         "counts": dict(prefill_counts)})
    add("prefill_end", first_ordinal, {"state_in": state(first_ordinal),
                                       "counts": dict(prefill_counts)})

    digest = prompt_digest
    for k in range(n):
        o = first_ordinal + k
        token = tokens[k]
        flags = 1 if k == 0 else 0
        sampling = {"temperature": temperature, "top_k": 0, "top_p": 0.0}
        rng = {"seed": seed, "step_id": step_for(o), "seq_id": stream, "emit_index": o}
        add("target_commit", o, {"token_id": token, "abs_pos": prompt_len + k,
                                 "prior_digest": digest, "state_in": state(k),
                                 "sampling": sampling, "logits_present": True, "rng": rng})
        if with_proposal:
            add("proposal_offer", o, {"state_in": state(k)})
            add("verification", o, {"state_in": state(k),
                                    "counts": {"offered": 1, "eligible": 1, "executed": 1,
                                               "rejected": 0, "discarded": 0, "unused": 0,
                                               "replay": 0}})
            counts = {"accepted": 1} if decision == "accepted_prefix" else (
                {"corrected": 1} if decision == "correction" else {"bonus": 1})
            add(decision, o, {"state_in": state(k), "counts": counts})
        add("callback", o, {"token_id": token, "abs_pos": prompt_len + k,
                            "prior_digest": digest, "state_in": state(k), "flags": flags})
        add("client_receipt", o, {"token_id": token, "abs_pos": prompt_len + k,
                                  "prior_digest": digest, "state_in": state(k), "flags": flags})
        digest = chain_step(digest, token)

    return {"arm": name, "repeat": repeat, "request": request, "stream": stream,
            "mode": mode, "provenance": provenance, "prompt_digest": prompt_digest,
            "first_ordinal": first_ordinal, "events": events}


def _find(arm, kind, ordinal):
    for r in arm["events"]:
        if r["kind"] == kind and r["ordinal"] == ordinal:
            return r
    return None


def with_base(arm, base):
    """Relabel every ordinal so the stream starts at `base`; content is untouched."""
    new = copy.deepcopy(arm)
    delta = base - new["first_ordinal"]
    new["first_ordinal"] = base
    for r in new["events"]:
        r["ordinal"] += delta
    return new


def drop_field(arm, kind, ordinal, field):
    new = copy.deepcopy(arm)
    rec = _find(new, kind, ordinal)
    if rec is None or field not in rec:
        raise ValueError("control target absent")
    del rec[field]
    return new


def drop_record(arm, kind, ordinal):
    new = copy.deepcopy(arm)
    before = len(new["events"])
    new["events"] = [r for r in new["events"]
                     if not (r["kind"] == kind and r["ordinal"] == ordinal)]
    if len(new["events"]) == before:
        raise ValueError("control target absent")
    return new


def corrupt_prior_digest(arm, ordinal):
    new = copy.deepcopy(arm)
    rec = _find(new, "target_commit", ordinal)
    rec["prior_digest"] = "0" * 64
    return new


def set_field(arm, kind, ordinal, field, value):
    new = copy.deepcopy(arm)
    rec = _find(new, kind, ordinal)
    if rec is None:
        raise ValueError("control target absent")
    rec[field] = value
    return new


def set_rng_seed(arm, value):
    new = copy.deepcopy(arm)
    for r in new["events"]:
        if r["kind"] == "target_commit":
            r["rng"]["seed"] = value
    return new


def set_temperature(arm, value):
    new = copy.deepcopy(arm)
    for r in new["events"]:
        if r["kind"] == "target_commit":
            r["sampling"]["temperature"] = value
    return new


def set_state_field(arm, field, value):
    new = copy.deepcopy(arm)
    for r in new["events"]:
        if "state_in" in r:
            r["state_in"][field] = value
    return new


def set_decision_counts(arm, ordinal, kind, counts):
    new = copy.deepcopy(arm)
    rec = _find(new, kind, ordinal)
    rec["counts"] = dict(counts)
    return new


def set_delivery_field(arm, ordinal, field, value):
    new = copy.deepcopy(arm)
    rec = _find(new, "client_receipt", ordinal)
    rec[field] = value
    return new


def duplicate_commit(arm, ordinal):
    new = copy.deepcopy(arm)
    total = sum(1 for r in new["events"] if r["kind"] == "target_commit")
    rec = copy.deepcopy(_find(new, "target_commit", ordinal))
    rec["count"] = total + 1
    new["events"].append(rec)
    return new


def cases():
    """Named paired cases with the verdict each one must produce."""
    out = []
    stock_cold = build_arm("stock", seed=11, n=172, diverge_from=165, salt=1)
    cand_cold = build_arm("cand", seed=11, n=172, diverge_from=165, salt=2)
    out.append({"name": "cold_165_target", "a": stock_cold, "b": cand_cold,
                "expect": {"status": "FIRST_MISMATCH", "ordinal": 165, "stage": "target"}})

    stock_cached = build_arm("stock", seed=12, n=127, diverge_from=120, salt=1, cached=True)
    cand_cached = build_arm("cand", seed=12, n=127, diverge_from=120, salt=2, cached=True)
    out.append({"name": "cached_120_target", "a": stock_cached, "b": cand_cached,
                "expect": {"status": "FIRST_MISMATCH", "ordinal": 120, "stage": "target"}})

    v4b = build_arm("v4b", seed=13, n=864)
    v6 = build_arm("v6", seed=13, n=864)
    out.append({"name": "equal_864_positions", "a": v4b, "b": v6,
                "expect": {"status": "NO_DIVERGENCE"}})

    da = build_arm("arm-a", seed=14, n=64, with_proposal=True)
    db = build_arm("arm-b", seed=14, n=64, with_proposal=True)
    db = set_decision_counts(db, 40, "accepted_prefix", {"accepted": 0})
    db = _append_decision(db, 40, "correction", {"corrected": 1})
    out.append({"name": "decision_stage_first", "a": da, "b": db,
                "expect": {"status": "FIRST_MISMATCH", "ordinal": 40, "stage": "decision"}})

    ea = build_arm("arm-a", seed=15, n=80)
    eb = set_delivery_field(build_arm("arm-b", seed=15, n=80), 60, "token_id", 12345)
    out.append({"name": "delivery_stage_first", "a": ea, "b": eb,
                "expect": {"status": "FIRST_MISMATCH", "ordinal": 60, "stage": "delivery"}})

    out.append({"name": "off_by_one_base", "a": build_arm("stock", seed=16, n=40),
                "b": with_base(build_arm("cand", seed=16, n=40), 1),
                "expect": {"status": "REJECTED", "rejection": "OFF_BY_ONE"}})

    out.append({"name": "different_prefix", "a": build_arm("stock", seed=17, n=40),
                "b": build_arm("cand", seed=17, n=40, prompt_seed=999),
                "expect": {"status": "REJECTED", "rejection": "DIFFERENT_PREFIX"}})

    base_a = build_arm("stock", seed=18, n=40, diverge_from=20, salt=1)
    base_b = build_arm("cand", seed=18, n=40, diverge_from=20, salt=2)
    out.append({"name": "missing_state_control",
                "a": base_a, "b": drop_field(base_b, "target_commit", 20, "state_in"),
                "expect": {"status": "REJECTED", "rejection": "MISSING_STATE_CONTROL"}})

    out.append({"name": "missing_target_token",
                "a": base_a, "b": drop_field(base_b, "target_commit", 20, "token_id"),
                "expect": {"status": "REJECTED", "rejection": "MISSING_DATA"}})

    out.append({"name": "state_control_mismatch_cold_vs_cached",
                "a": build_arm("stock", seed=19, n=40),
                "b": build_arm("cand", seed=19, n=40, cached=True),
                "expect": {"status": "REJECTED", "rejection": "STATE_CONTROL_MISMATCH"}})

    out.append({"name": "mode_control_mismatch",
                "a": build_arm("stock", seed=20, n=40),
                "b": set_temperature(build_arm("cand", seed=20, n=40), 0.7),
                "expect": {"status": "REJECTED", "rejection": "MODE_CONTROL_MISMATCH"}})

    out.append({"name": "recorder_inconsistent",
                "a": build_arm("stock", seed=21, n=40),
                "b": corrupt_prior_digest(build_arm("cand", seed=21, n=40), 10),
                "expect": {"status": "REJECTED", "rejection": "RECORDER_INCONSISTENT"}})

    out.append({"name": "ordinal_gap",
                "a": build_arm("stock", seed=22, n=40),
                "b": drop_record(build_arm("cand", seed=22, n=40), "target_commit", 20),
                "expect": {"status": "REJECTED", "rejection": "ORDINAL_GAP"}})

    out.append({"name": "duplicate_commit",
                "a": build_arm("stock", seed=23, n=40),
                "b": duplicate_commit(build_arm("cand", seed=23, n=40), 5),
                "expect": {"status": "REJECTED", "rejection": "DUPLICATE_COMMIT"}})

    out.append({"name": "target_token_without_logits",
                "a": build_arm("stock", seed=24, n=40),
                "b": set_field(build_arm("cand", seed=24, n=40), "target_commit", 12,
                               "logits_present", False),
                "expect": {"status": "REJECTED", "rejection": "MISSING_DATA"}})

    out.append({"name": "sampled_law_without_distribution",
                "a": build_arm("stock", seed=25, n=24, mode="sampled_law"),
                "b": build_arm("cand", seed=25, n=24, mode="sampled_law"),
                "expect": {"status": "REJECTED", "rejection": "MISSING_DATA"}})

    out.append({"name": "sampled_seeded_replay_equal",
                "a": build_arm("stock", seed=26, n=24, mode="sampled_seeded_replay"),
                "b": build_arm("cand", seed=26, n=24, mode="sampled_seeded_replay"),
                "expect": {"status": "NO_DIVERGENCE"}})

    out.append({"name": "sampled_seeded_rng_mismatch",
                "a": build_arm("stock", seed=27, n=24, mode="sampled_seeded_replay"),
                "b": set_rng_seed(build_arm("cand", seed=27, n=24,
                                            mode="sampled_seeded_replay"), 99),
                "expect": {"status": "REJECTED", "rejection": "MODE_CONTROL_MISMATCH"}})
    return out


def _append_decision(arm, ordinal, kind, counts, template_kind="verification"):
    total = sum(1 for r in arm["events"] if r["kind"] == kind)
    template = next(r for r in arm["events"] if r["kind"] == template_kind)
    rec = copy.deepcopy(template)
    rec["kind"] = kind
    rec["ordinal"] = ordinal
    rec["count"] = total + 1
    rec["counts"] = dict(counts)
    arm["events"].append(rec)
    return arm
