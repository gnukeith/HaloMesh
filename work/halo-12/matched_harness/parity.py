"""First-divergent-token isolation, divergence classification and parity checks.

Greedy parity is exact raw-token-ID equality with matching termination.
Positive-temperature parity is a separate pre-registered distribution test.
Similar-looking answers are never parity, and visible text is never used to
infer token IDs.
"""

from __future__ import annotations

import random
from collections import Counter

from . import schema
from .schema import (
    CLEAN_STOP_REASONS,
    FAILED_STOP_REASONS,
    SCHEMA_VERSION,
    sha256_json,
    sha256_token_ids,
    validate_record,
)

DEFAULT_ALPHA = 0.01
DEFAULT_TV_MARGIN = 0.15
DEFAULT_PERMUTATIONS = 1000
DEFAULT_BOOTSTRAP = 1000


def _flags(side_a: dict, side_b: dict, missing: list) -> dict:
    flags = {
        "truncated_A": bool(side_a.get("truncated") or side_a.get("stop_reason") == "max_tokens"),
        "truncated_B": bool(side_b.get("truncated") or side_b.get("stop_reason") == "max_tokens"),
        "reasoning_only_A": bool(side_a.get("reasoning_only")),
        "reasoning_only_B": bool(side_b.get("reasoning_only")),
    }
    if flags["truncated_A"] or flags["truncated_B"]:
        if "truncated_output" not in missing:
            missing.append("truncated_output")
    if flags["reasoning_only_A"] or flags["reasoning_only_B"]:
        if "reasoning_only" not in missing:
            missing.append("reasoning_only")
    return flags


def _tokens(side: dict):
    if side.get("raw_token_ids_retained") is True and isinstance(side.get("tokens"), list):
        return side["tokens"]
    return None


def _error_causes(side_a: dict, side_b: dict):
    causes = []
    for label, side in (("A", side_a), ("B", side_b)):
        stop = side.get("stop_reason")
        if stop in FAILED_STOP_REASONS:
            causes.append(f"stop_reason_{label}_{stop}")
    return causes


def _add_missing(missing: list, *items):
    for item in items:
        if item and item not in missing:
            missing.append(item)


def _step_maps(side: dict):
    """Map committed-prefix boundaries and token indices to steps."""
    steps = side.get("steps")
    if not isinstance(steps, list):
        return {"by_prefix": {}, "by_token": {}, "boundary_hash": {}}
    by_prefix = {}
    by_token = {}
    boundary_hash = {}
    prefix = 0
    for position, step in enumerate(steps):
        by_prefix[prefix] = (position, step)
        if step.get("state_hash_before"):
            boundary_hash[prefix] = step["state_hash_before"]
        committed = step.get("committed_token_ids", [])
        for offset in range(len(committed)):
            by_token[prefix + offset] = (position, step, prefix)
        prefix += len(committed)
        if step.get("state_hash_after"):
            boundary_hash[prefix] = step["state_hash_after"]
    return {"by_prefix": by_prefix, "by_token": by_token, "boundary_hash": boundary_hash}


def _instrumentation(instr: dict | None) -> dict:
    return instr if isinstance(instr, dict) else {}


def _as_layers(value):
    if not isinstance(value, dict):
        return None
    layers = {}
    for layer, experts in value.items():
        if not isinstance(experts, list):
            return None
        layers[str(layer)] = list(experts)
    return layers


def classify_divergence(
    side_a: dict,
    side_b: dict,
    index: int,
    prompt_token_ids,
    instrumentation_a=None,
    instrumentation_b=None,
    missing=None,
) -> dict:
    """Classify one token divergence from recorded positive evidence.

    Precedence: state_restoration > routing (aligned) > arithmetic > scheduling
    (aligned) > suspected routing/scheduling > undetermined.
    """
    missing = [] if missing is None else missing
    tokens_a = _tokens(side_a)
    tokens_b = _tokens(side_b)
    token_a = tokens_a[index] if tokens_a is not None and index < len(tokens_a) else None
    token_b = tokens_b[index] if tokens_b is not None and index < len(tokens_b) else None
    target_position = len(prompt_token_ids) + index
    instr_a = _instrumentation(instrumentation_a)
    instr_b = _instrumentation(instrumentation_b)
    maps_a = _step_maps(side_a)
    maps_b = _step_maps(side_b)
    evidence = {}

    instrumented = bool(side_a.get("steps_instrumented") and side_b.get("steps_instrumented"))
    if not instrumented:
        _add_missing(missing, "step_metadata")
    evidence["instrumentation"] = {
        "steps_A": bool(side_a.get("steps_instrumented")),
        "steps_B": bool(side_b.get("steps_instrumented")),
    }

    token_step_a = maps_a["by_token"].get(index)
    token_step_b = maps_b["by_token"].get(index)
    step_a = token_step_a[1] if token_step_a else None
    step_b = token_step_b[1] if token_step_b else None
    row_count_diff = None
    kernel_path_diff = None
    rollback_accounting = None
    if step_a or step_b:
        evidence["rollback"] = {
            "A": bool(step_a.get("rollback")) if step_a else None,
            "B": bool(step_b.get("rollback")) if step_b else None,
        }
        evidence["graph"] = {
            "A": step_a.get("graph_id") if step_a else None,
            "B": step_b.get("graph_id") if step_b else None,
        }
        evidence["replay_path"] = {
            "A": step_a.get("replay_path") if step_a else None,
            "B": step_b.get("replay_path") if step_b else None,
        }
        rc_a = step_a.get("verify_row_count") if step_a else None
        rc_b = step_b.get("verify_row_count") if step_b else None
        kp_a = step_a.get("kernel_path") if step_a else None
        kp_b = step_b.get("kernel_path") if step_b else None
        evidence["row_count"] = {
            "A": rc_a,
            "B": rc_b,
            "equal": (rc_a == rc_b) if rc_a is not None and rc_b is not None else None,
        }
        evidence["kernel_path"] = {
            "A": kp_a,
            "B": kp_b,
            "equal": (kp_a == kp_b) if kp_a is not None and kp_b is not None else None,
        }
        if rc_a is not None and rc_b is not None and rc_a != rc_b:
            row_count_diff = {"A": rc_a, "B": rc_b}
        if kp_a is not None and kp_b is not None and kp_a != kp_b:
            kernel_path_diff = {"A": kp_a, "B": kp_b}
        accounting_keys = ("verify_count", "rejected_count", "journal_restore_count", "verify_row_count")
        rollback_accounting = {
            "A": {key: (step_a.get(key) if step_a else None) for key in accounting_keys},
            "B": {key: (step_b.get(key) if step_b else None) for key in accounting_keys},
        }
        evidence["rollback_accounting"] = rollback_accounting
        evidence["draft_source"] = {
            "A": step_a.get("draft_source") if step_a else None,
            "B": step_b.get("draft_source") if step_b else None,
        }
        evidence["suffix_store_hits"] = {
            "A": step_a.get("suffix_store_hits") if step_a else None,
            "B": step_b.get("suffix_store_hits") if step_b else None,
        }

    state_by_prefix_a = instr_a.get("state_hash_by_prefix")
    state_by_prefix_b = instr_b.get("state_hash_by_prefix")
    state_a = state_by_prefix_a.get(str(index)) if isinstance(state_by_prefix_a, dict) else None
    state_b = state_by_prefix_b.get(str(index)) if isinstance(state_by_prefix_b, dict) else None
    if state_a is None:
        state_a = maps_a["boundary_hash"].get(index)
    if state_b is None:
        state_b = maps_b["boundary_hash"].get(index)
    state_equal = None
    if state_a is not None and state_b is not None:
        state_equal = state_a == state_b
        evidence["state_hash"] = {"prefix_len": index, "A": state_a, "B": state_b, "equal": state_equal}
    else:
        _add_missing(missing, "state_hash")
        evidence["state_hash"] = {"prefix_len": index, "A": state_a, "B": state_b, "equal": None}

    routing_a = None
    routing_b = None
    routes_a = instr_a.get("routing_by_position")
    routes_b = instr_b.get("routing_by_position")
    if isinstance(routes_a, dict):
        routing_a = routes_a.get(str(target_position))
    if isinstance(routes_b, dict):
        routing_b = routes_b.get(str(target_position))
    routing_aligned = False
    routing_diff = None
    routing_equal = None
    if routing_a is not None and routing_b is not None:
        layers_a = _as_layers(routing_a.get("layers"))
        layers_b = _as_layers(routing_b.get("layers"))
        rows_a = routing_a.get("row_set")
        rows_b = routing_b.get("row_set")
        aligned_rows = (
            isinstance(rows_a, list)
            and isinstance(rows_b, list)
            and bool(rows_a)
            and rows_a == rows_b
        )
        if layers_a is not None and layers_b is not None and aligned_rows and set(layers_a) == set(layers_b):
            routing_aligned = True
            diffs = {}
            for layer in sorted(layers_a, key=lambda item: (len(item), item)):
                if layers_a[layer] != layers_b[layer]:
                    diffs[layer] = {"A": layers_a[layer], "B": layers_b[layer]}
            if diffs:
                routing_diff = {
                    "target_position": target_position,
                    "prefix_len": index,
                    "row_set": rows_a,
                    "layers": diffs,
                }
                evidence["routing_diff"] = routing_diff
                routing_equal = False
            else:
                routing_equal = True
                evidence["routing"] = {
                    "target_position": target_position,
                    "prefix_len": index,
                    "row_set": rows_a,
                    "equal": True,
                }
        else:
            _add_missing(missing, "routing_alignment")
            evidence["routing"] = {
                "target_position": target_position,
                "row_sets_equal": bool(rows_a is not None and rows_a == rows_b),
                "note": "routing selections require identical row sets and layers at the same target position",
            }
    else:
        _add_missing(missing, "routing_alignment")
        if step_a and step_b:
            fp_a = step_a.get("routing_fingerprint")
            fp_b = step_b.get("routing_fingerprint")
            if fp_a and fp_b:
                evidence["routing_fingerprint"] = {
                    "A": fp_a,
                    "B": fp_b,
                    "equal": fp_a == fp_b,
                    "note": "whole-step fingerprint across unaligned row sets cannot prove routing",
                }

    graph_equal = None
    if step_a and step_b:
        graph_equal = step_a.get("graph_id") == step_b.get("graph_id") and bool(step_a.get("graph_id"))
    logits_a = None
    logits_b = None
    logits_map_a = instr_a.get("logits_top1_by_position")
    logits_map_b = instr_b.get("logits_top1_by_position")
    if isinstance(logits_map_a, dict):
        logits_a = logits_map_a.get(str(target_position))
    if isinstance(logits_map_b, dict):
        logits_b = logits_map_b.get(str(target_position))
    if logits_a is not None and logits_b is not None:
        evidence["logits"] = {
            "target_position": target_position,
            "prefix_len": index,
            "A": logits_a,
            "B": logits_b,
            "top1_equal": logits_a.get("top1") == logits_b.get("top1"),
        }
    else:
        _add_missing(missing, "logits")

    batch_a = None
    batch_b = None
    batches_a = instr_a.get("batch_by_position")
    batches_b = instr_b.get("batch_by_position")
    if isinstance(batches_a, dict):
        batch_a = batches_a.get(str(target_position))
    if isinstance(batches_b, dict):
        batch_b = batches_b.get(str(target_position))
    schedule_diff = None
    if batch_a is not None and batch_b is not None:
        if batch_a != batch_b:
            schedule_diff = {
                "target_position": target_position,
                "prefix_len": index,
                "A": batch_a,
                "B": batch_b,
            }
            evidence["schedule"] = schedule_diff
        else:
            evidence["schedule"] = {"equal": True, "target_position": target_position, "prefix_len": index}
    else:
        _add_missing(missing, "batch_composition")
        conc_a = instr_a.get("concurrency")
        conc_b = instr_b.get("concurrency")
        if conc_a is not None and conc_b is not None and conc_a != conc_b:
            schedule_diff = {"concurrency": {"A": conc_a, "B": conc_b}}
            evidence["schedule"] = schedule_diff

    if state_equal is False:
        return {
            "index": index,
            "token_A": token_a,
            "token_B": token_b,
            "class": "state_restoration",
            "confidence": "proven",
            "evidence": evidence,
        }
    if routing_diff is not None:
        return {
            "index": index,
            "token_A": token_a,
            "token_B": token_b,
            "class": "routing",
            "confidence": "proven",
            "evidence": evidence,
        }
    kernel_selection = bool(kernel_path_diff or row_count_diff)
    logits_present = logits_a is not None and logits_b is not None
    logits_differ = logits_present and logits_a.get("top1") != logits_b.get("top1")
    arithmetic_proven = (
        routing_equal is True
        and state_equal is True
        and logits_differ
        and (graph_equal is True or kernel_selection)
    )
    if arithmetic_proven:
        evidence["arithmetic"] = {
            "routing_equal": True,
            "state_equal": True,
            "graph_equal": graph_equal,
            "logits_top1_differ": True,
            "kernel_selection": kernel_selection,
            "row_count_diff": row_count_diff,
            "kernel_path_diff": kernel_path_diff,
        }
        return {
            "index": index,
            "token_A": token_a,
            "token_B": token_b,
            "class": "arithmetic",
            "confidence": "proven",
            "evidence": evidence,
        }
    if routing_equal is True and state_equal is True and kernel_selection and not logits_present:
        evidence["arithmetic_suspected"] = {
            "routing_equal": True,
            "state_equal": True,
            "kernel_selection": True,
            "row_count_diff": row_count_diff,
            "kernel_path_diff": kernel_path_diff,
            "logits_present": False,
        }
        return {
            "index": index,
            "token_A": token_a,
            "token_B": token_b,
            "class": "arithmetic",
            "confidence": "suspected",
            "evidence": evidence,
        }
    schedule_aligned = batch_a is not None and batch_b is not None and batch_a != batch_b
    if schedule_aligned:
        return {
            "index": index,
            "token_A": token_a,
            "token_B": token_b,
            "class": "scheduling",
            "confidence": "proven",
            "evidence": evidence,
        }
    if schedule_diff is not None and schedule_diff.get("concurrency") is not None:
        return {
            "index": index,
            "token_A": token_a,
            "token_B": token_b,
            "class": "scheduling",
            "confidence": "suspected",
            "evidence": evidence,
        }
    if step_a and step_b and step_a.get("routing_fingerprint") and step_b.get("routing_fingerprint"):
        if step_a["routing_fingerprint"] != step_b["routing_fingerprint"]:
            evidence["routing_fingerprint_only"] = {
                "note": "whole-step fingerprint differs without aligned per-position/layer routing; cannot prove routing",
            }
    return {
        "index": index,
        "token_A": token_a,
        "token_B": token_b,
        "class": "undetermined",
        "confidence": "unverified",
        "evidence": evidence,
    }


def compare_greedy(
    side_a: dict,
    side_b: dict,
    prompt_token_ids,
    instrumentation_a=None,
    instrumentation_b=None,
) -> dict:
    """Compare two greedy streams; never infer token IDs from visible text."""
    missing = []
    flags = _flags(side_a, side_b, missing)
    tokens_a = _tokens(side_a)
    tokens_b = _tokens(side_b)
    stop_a = side_a.get("stop_reason")
    stop_b = side_b.get("stop_reason")
    committed_a = side_a.get("tokens_committed")
    committed_b = side_b.get("tokens_committed")
    termination_differs = (stop_a != stop_b) or (committed_a != committed_b)
    causes = _error_causes(side_a, side_b)
    committed_mismatch = False
    for side, tokens in ((side_a, tokens_a), (side_b, tokens_b)):
        if side.get("raw_token_ids_retained") is True and isinstance(tokens, list):
            reported = side.get("tokens_committed")
            if type(reported) is not int or reported != len(tokens):
                committed_mismatch = True
    if committed_mismatch:
        _add_missing(missing, "tokens_committed_mismatch")
    truncated_flags = {"A": flags["truncated_A"], "B": flags["truncated_B"]}
    input_truncated = bool(side_a.get("truncated_input") or side_b.get("truncated_input"))
    if input_truncated:
        _add_missing(missing, "input_truncated")

    def _undetermined(index=None, token_a=None, token_b=None, evidence=None):
        return {
            "index": index,
            "token_A": token_a,
            "token_B": token_b,
            "class": "undetermined",
            "confidence": "unverified",
            "evidence": evidence or {},
        }

    if tokens_a is None or tokens_b is None:
        _add_missing(missing, "raw_token_ids")
        _add_missing(missing, *causes)
        return {
            "greedy_exact_match": None,
            "first_divergent_index": None,
            "first_divergent_ordinal": None,
            "result": None,
            "termination_mismatch": bool(termination_differs),
            "divergence": _undetermined(evidence={"missing_raw_token_ids": True}),
            "parity_verdict": "incomplete",
            "missing_evidence": missing,
            "truncated_flags": truncated_flags,
            "fixed_history_token_ids": list(prompt_token_ids),
        }

    common = min(len(tokens_a), len(tokens_b))
    first = None
    for index in range(common):
        if tokens_a[index] != tokens_b[index]:
            first = index
            break

    if first is not None:
        divergence = classify_divergence(
            side_a, side_b, first, prompt_token_ids, instrumentation_a, instrumentation_b, missing
        )
        _add_missing(missing, *causes)
        verdict = "incomplete" if (causes or input_truncated or committed_mismatch) else "failed"
        return {
            "greedy_exact_match": False,
            "first_divergent_index": first,
            "first_divergent_ordinal": first + 1,
            "result": "token_divergence",
            "termination_mismatch": False,
            "divergence": divergence,
            "parity_verdict": verdict,
            "missing_evidence": missing,
            "truncated_flags": truncated_flags,
            "fixed_history_token_ids": list(prompt_token_ids) + list(tokens_a[:first]),
        }

    if len(tokens_a) != len(tokens_b):
        index = common
        if len(tokens_a) < len(tokens_b):
            truncated_flags["A"] = True
        else:
            truncated_flags["B"] = True
        _add_missing(missing, *causes)
        _add_missing(missing, "truncated_output")
        verdict = "incomplete" if (causes or input_truncated or committed_mismatch) else "failed"
        evidence = {
            "length_divergence": {
                "index": index,
                "A_len": len(tokens_a),
                "B_len": len(tokens_b),
                "shorter": "A" if len(tokens_a) < len(tokens_b) else "B",
            }
        }
        return {
            "greedy_exact_match": False,
            "first_divergent_index": index,
            "first_divergent_ordinal": None,
            "result": "length_divergence",
            "termination_mismatch": False,
            "divergence": {
                "index": index,
                "token_A": tokens_a[index] if index < len(tokens_a) else None,
                "token_B": tokens_b[index] if index < len(tokens_b) else None,
                "class": "undetermined",
                "confidence": "unverified",
                "evidence": evidence,
            },
            "parity_verdict": verdict,
            "missing_evidence": missing,
            "truncated_flags": truncated_flags,
            "fixed_history_token_ids": list(prompt_token_ids) + list(tokens_a[:index]),
        }

    if termination_differs:
        _add_missing(missing, *causes)
        if causes or input_truncated or committed_mismatch:
            verdict = "incomplete"
        else:
            verdict = "failed"
        evidence = {
            "termination": {
                "stop_reason_A": stop_a,
                "stop_reason_B": stop_b,
                "tokens_committed_A": committed_a,
                "tokens_committed_B": committed_b,
                "clean_stops_A": stop_a in CLEAN_STOP_REASONS,
                "clean_stops_B": stop_b in CLEAN_STOP_REASONS,
            }
        }
        return {
            "greedy_exact_match": False,
            "first_divergent_index": None,
            "first_divergent_ordinal": None,
            "result": "finish_divergence",
            "termination_mismatch": True,
            "divergence": _undetermined(evidence=evidence),
            "parity_verdict": verdict,
            "missing_evidence": missing,
            "truncated_flags": truncated_flags,
            "fixed_history_token_ids": list(prompt_token_ids) + list(tokens_a),
        }

    _add_missing(missing, *causes)
    return {
        "greedy_exact_match": True,
        "first_divergent_index": None,
        "first_divergent_ordinal": None,
        "result": "identical",
        "termination_mismatch": False,
        "divergence": _undetermined(evidence={"match": True, "input_truncated": input_truncated}),
        "parity_verdict": "incomplete" if (input_truncated or causes or committed_mismatch) else "established",
        "missing_evidence": missing,
        "truncated_flags": truncated_flags,
        "fixed_history_token_ids": list(prompt_token_ids) + list(tokens_a),
    }


def pre_register_positive_temp(
    test_id: str,
    n_samples: int,
    seed: int,
    *,
    alpha: float = DEFAULT_ALPHA,
    equivalence_margin: float = DEFAULT_TV_MARGIN,
    permutations: int = DEFAULT_PERMUTATIONS,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    temperature: float = 0.7,
    top_p: float = 0.95,
    sampler: str = "pre-registered-sampler",
) -> dict:
    if not isinstance(test_id, str) or not test_id:
        raise ValueError("test_id required")
    if type(n_samples) is not int or n_samples < 2:
        raise ValueError("n_samples must be at least 2")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")
    if not (0 < equivalence_margin <= 1):
        raise ValueError("equivalence_margin must be in (0, 1]")
    return {
        "test_id": test_id,
        "n_samples": n_samples,
        "seed": seed,
        "alpha": alpha,
        "equivalence_margin": equivalence_margin,
        "permutations": permutations,
        "bootstrap": bootstrap,
        "temperature": temperature,
        "top_p": top_p,
        "sampler": sampler,
        "statistic": "two_sample_tv_distance_observed_support",
        "threshold": f"alpha={alpha};tv_margin={equivalence_margin}",
    }


def _tv_distance(counts_a: Counter, counts_b: Counter, n_a: int, n_b: int) -> float:
    if n_a == 0 or n_b == 0:
        return float("nan")
    categories = set(counts_a) | set(counts_b)
    return 0.5 * sum(abs(counts_a.get(token, 0) / n_a - counts_b.get(token, 0) / n_b) for token in categories)


def _permutation_test(samples_a, samples_b, observed: float, seed: int, permutations: int) -> float:
    combined = list(samples_a) + list(samples_b)
    n_a = len(samples_a)
    n_total = len(combined)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(permutations):
        shuffled = list(combined)
        rng.shuffle(shuffled)
        left = Counter(shuffled[:n_a])
        right = Counter(shuffled[n_a:])
        statistic = _tv_distance(left, right, n_a, n_total - n_a)
        if statistic >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (permutations + 1)


def _bootstrap_tv(samples_a, samples_b, seed: int, resamples: int, alpha: float) -> dict:
    n_a = len(samples_a)
    n_b = len(samples_b)
    rng = random.Random(seed + 1)
    values = []
    for _ in range(resamples):
        left = Counter(samples_a[rng.randrange(n_a)] for _ in range(n_a))
        right = Counter(samples_b[rng.randrange(n_b)] for _ in range(n_b))
        values.append(_tv_distance(left, right, n_a, n_b))
    values.sort()

    def quantile(q):
        position = (len(values) - 1) * q
        low = int(position)
        high = min(low + 1, len(values) - 1)
        fraction = position - low
        return values[low] * (1 - fraction) + values[high] * fraction

    return {"low": quantile(alpha / 2), "high": quantile(1 - alpha / 2), "resamples": resamples, "seed": seed + 1}


def evaluate_positive_temp(samples_a, samples_b, spec: dict) -> dict:
    """Pre-registered distribution test; separates statistical evidence from equivalence."""
    missing = []
    block = {
        "test_id": spec["test_id"],
        "n_samples": spec["n_samples"],
        "seed": spec["seed"],
        "statistic": spec["statistic"],
        "threshold": spec["threshold"],
        "verdict": "not_run",
    }
    details = {
        "alpha": spec["alpha"],
        "equivalence_margin": spec["equivalence_margin"],
        "permutations": spec["permutations"],
        "equivalence_established": False,
        "statistical_evidence_only": False,
        "support_note": "TV is computed on observed token support; unobserved vocabulary mass is not bounded.",
    }
    if not isinstance(samples_a, list) or not isinstance(samples_b, list):
        missing.append("positive_temp_samples")
        details["reason"] = "samples missing"
        return {"block": block, "details": details, "parity_verdict": "incomplete", "missing_evidence": missing}
    if len(samples_a) != spec["n_samples"] or len(samples_b) != spec["n_samples"]:
        missing.append("positive_temp_samples")
        details["reason"] = "sample count does not match pre-registered n_samples"
        return {"block": block, "details": details, "parity_verdict": "incomplete", "missing_evidence": missing}
    for sample in list(samples_a) + list(samples_b):
        if type(sample) is not int or sample < 0:
            missing.append("positive_temp_samples")
            details["reason"] = "samples must be raw token IDs"
            return {"block": block, "details": details, "parity_verdict": "incomplete", "missing_evidence": missing}
    counts_a = Counter(samples_a)
    counts_b = Counter(samples_b)
    n_a = len(samples_a)
    n_b = len(samples_b)
    observed = _tv_distance(counts_a, counts_b, n_a, n_b)
    p_value = _permutation_test(samples_a, samples_b, observed, spec["seed"], spec["permutations"])
    verdict = "fail" if p_value < spec["alpha"] else "pass"
    ci = _bootstrap_tv(samples_a, samples_b, spec["seed"], spec["bootstrap"], spec["alpha"])
    equivalence_test_passed = bool(verdict == "pass" and ci["high"] < spec["equivalence_margin"])
    block["verdict"] = verdict
    details.update(
        {
            "n_a": n_a,
            "n_b": n_b,
            "observed_tv": observed,
            "p_value": p_value,
            "ci95": [ci["low"], ci["high"]],
            "bootstrap": {"resamples": ci["resamples"], "seed": ci["seed"]},
            "equivalence_test_passed": equivalence_test_passed,
            "equivalence_established": False,
            "statistical_evidence_only": bool(verdict == "pass"),
            "categories_observed": len(set(counts_a) | set(counts_b)),
        }
    )
    if verdict == "fail":
        parity_verdict = "failed"
        missing.append("sampled_parity_not_cleared")
    else:
        parity_verdict = "incomplete"
        missing.append("sampled_parity_not_cleared")
        if not equivalence_test_passed:
            missing.append("equivalence_not_established")
    return {"block": block, "details": details, "parity_verdict": parity_verdict, "missing_evidence": missing}


def build_record(
    *,
    pair_id: str,
    workload,
    controls: dict,
    side_a: dict,
    side_b: dict,
    side_extras_a: dict,
    side_extras_b: dict,
    arms: dict,
    pairing: str,
    sampling_mode: str,
    target: str = "spellbreak",
    track: str = "F",
    author_thread: str = "HALO-12",
    record_type: str | None = None,
    identity: dict | None = None,
    instrumentation_a=None,
    instrumentation_b=None,
    positive_temp_spec=None,
    positive_temp_samples=None,
    synthetic: bool = False,
    extra_fields=None,
    binding_missing=None,
) -> dict:
    """Build and validate one divergence-record/1 object."""
    if sampling_mode not in schema.SAMPLING_MODES:
        raise ValueError("sampling_mode must be greedy or positive_temp")
    if record_type is None:
        if synthetic:
            record_type = "host_fixture"
        elif sampling_mode == "positive_temp":
            record_type = "positive_temp_probe"
        else:
            record_type = "matched_pair"
    if record_type not in schema.RECORD_TYPES:
        raise ValueError("record_type is not supported")
    if record_type == "positive_temp_probe" and sampling_mode != "positive_temp":
        raise ValueError("positive_temp_probe requires positive_temp sampling")
    if record_type == "matched_pair" and sampling_mode != "greedy":
        raise ValueError("matched_pair requires greedy sampling")
    prompt_token_ids = list(workload.token_ids())
    side_a = dict(side_a)
    side_b = dict(side_b)
    side_extras_a = dict(side_extras_a)
    side_extras_b = dict(side_extras_b)
    extras = {
        "pairing": pairing,
        "sampling_mode": sampling_mode,
        "arms": dict(arms),
        "synthetic": bool(synthetic),
        "identity": dict(identity) if isinstance(identity, dict) else {},
        "workload": workload.extras(),
        "sides": {"A": side_extras_a, "B": side_extras_b},
    }
    if extra_fields:
        extras.update(extra_fields)
    binding_missing = [item for item in (binding_missing or []) if isinstance(item, str) and item]
    if binding_missing:
        extras["binding_missing"] = list(binding_missing)

    if record_type == "host_fixture":
        if sampling_mode == "greedy":
            core = compare_greedy(side_a, side_b, prompt_token_ids, instrumentation_a, instrumentation_b)
            side_a["truncated"] = bool(side_a.get("truncated") or core["truncated_flags"]["A"])
            side_b["truncated"] = bool(side_b.get("truncated") or core["truncated_flags"]["B"])
            fixture_missing = list(core["missing_evidence"])
            extras["fixture_synthetic_equality"] = bool(core["greedy_exact_match"]) if core["greedy_exact_match"] is not None else None
            extras["fixture_synthetic_comparison"] = {
                "greedy_exact_match": core["greedy_exact_match"],
                "first_divergent_index": core["first_divergent_index"],
                "first_divergent_ordinal": core["first_divergent_ordinal"],
                "result": core["result"],
                "termination_mismatch": core["termination_mismatch"],
                "divergence": core["divergence"],
                "parity_verdict": core["parity_verdict"],
            }
            fixed_history = core["fixed_history_token_ids"]
        else:
            if positive_temp_spec is None:
                positive_temp_spec = pre_register_positive_temp("unregistered", 2, 0)
            samples_a = positive_temp_samples.get("A") if isinstance(positive_temp_samples, dict) else None
            samples_b = positive_temp_samples.get("B") if isinstance(positive_temp_samples, dict) else None
            result = evaluate_positive_temp(samples_a, samples_b, positive_temp_spec)
            if binding_missing:
                result["block"]["verdict"] = "not_run"
                result["details"]["reason"] = "independence_or_controls_unverified"
                result["details"]["statistical_evidence_only"] = False
                result["details"]["equivalence_established"] = False
                result["parity_verdict"] = "incomplete"
                for item in binding_missing:
                    if item not in result["missing_evidence"]:
                        result["missing_evidence"].append(item)
            fixture_missing = list(result["missing_evidence"])
            extras["fixture_synthetic_probe"] = {
                "verdict": result["block"]["verdict"],
                "details": result["details"],
                "preregistration": {
                    "test_id": positive_temp_spec["test_id"],
                    "n_samples": positive_temp_spec["n_samples"],
                    "seed": positive_temp_spec["seed"],
                    "alpha": positive_temp_spec["alpha"],
                    "equivalence_margin": positive_temp_spec["equivalence_margin"],
                    "temperature": positive_temp_spec["temperature"],
                    "top_p": positive_temp_spec["top_p"],
                    "sampler": positive_temp_spec["sampler"],
                },
            }
            fixed_history = prompt_token_ids
        for item in fixture_missing:
            if item not in extras.get("fixture_missing_evidence", []):
                extras.setdefault("fixture_missing_evidence", []).append(item)
        comparison = {
            "greedy_exact_match": None,
            "first_divergent_index": None,
            "first_divergent_ordinal": None,
            "result": None,
            "termination_mismatch": False,
            "divergence": {
                "index": None,
                "token_A": None,
                "token_B": None,
                "class": "undetermined",
                "confidence": "unverified",
                "evidence": {"host_fixture": True},
            },
            "positive_temp": None,
            "parity_verdict": "not_run",
            "missing_evidence": ["host_fixture_unmeasured"],
        }
        extras["fixture_model"] = True
        extras["reached_runtime_branches"] = False
        extras["timing_measured"] = False
        anchors = extra_fields.get("fixture_anchors") if isinstance(extra_fields, dict) else None
        extras["fixture_anchors"] = dict(anchors) if isinstance(anchors, dict) else {"kind": "synthetic-dev-fixture"}
        extras["positive_temp_details"] = {
            "equivalence_established": False,
            "statistical_evidence_only": False,
            "diagnostic_only": True,
            "note": "host_fixture record: parity fields are null and parity_verdict is not_run; synthetic equality/probe results live only in extras",
        }
        extras["fixed_history_sha256"] = sha256_token_ids(fixed_history)
        if len(fixed_history) <= 4096:
            extras["fixed_history_token_ids"] = fixed_history
        else:
            extras["fixed_history_token_ids"] = None
            extras["fixed_history_token_count"] = len(fixed_history)
    elif sampling_mode == "greedy":
        comparison_core = compare_greedy(side_a, side_b, prompt_token_ids, instrumentation_a, instrumentation_b)
        side_a["truncated"] = bool(side_a.get("truncated") or comparison_core["truncated_flags"]["A"])
        side_b["truncated"] = bool(side_b.get("truncated") or comparison_core["truncated_flags"]["B"])
        extras["positive_temp_details"] = {
            "equivalence_established": False,
            "statistical_evidence_only": False,
            "note": "matched_pair record: positive-temperature probes are separate diagnostic records; comparison.positive_temp is null",
        }
        comparison = {
            "greedy_exact_match": comparison_core["greedy_exact_match"],
            "first_divergent_index": comparison_core["first_divergent_index"],
            "first_divergent_ordinal": comparison_core["first_divergent_ordinal"],
            "result": comparison_core["result"],
            "termination_mismatch": comparison_core["termination_mismatch"],
            "divergence": comparison_core["divergence"],
            "positive_temp": None,
            "parity_verdict": comparison_core["parity_verdict"],
            "missing_evidence": comparison_core["missing_evidence"],
        }
        fixed_history = comparison_core["fixed_history_token_ids"]
        extras["fixed_history_sha256"] = sha256_token_ids(fixed_history)
        if len(fixed_history) <= 4096:
            extras["fixed_history_token_ids"] = fixed_history
        else:
            extras["fixed_history_token_ids"] = None
            extras["fixed_history_token_count"] = len(fixed_history)
    else:
        if positive_temp_spec is None:
            positive_temp_spec = pre_register_positive_temp("unregistered", 2, 0)
        samples_a = None
        samples_b = None
        if isinstance(positive_temp_samples, dict):
            samples_a = positive_temp_samples.get("A")
            samples_b = positive_temp_samples.get("B")
        result = evaluate_positive_temp(samples_a, samples_b, positive_temp_spec)
        missing = list(result["missing_evidence"])
        flags = _flags(side_a, side_b, missing)
        side_a["truncated"] = bool(side_a.get("truncated") or flags["truncated_A"])
        side_b["truncated"] = bool(side_b.get("truncated") or flags["truncated_B"])
        raw_missing = side_a.get("raw_token_ids_retained") is False or side_b.get("raw_token_ids_retained") is False
        if raw_missing:
            _add_missing(missing, "raw_token_ids")
        input_truncated = bool(side_a.get("truncated_input") or side_b.get("truncated_input"))
        if input_truncated:
            _add_missing(missing, "input_truncated")
        reasoning_only = bool(side_a.get("reasoning_only") or side_b.get("reasoning_only"))
        if reasoning_only:
            _add_missing(missing, "reasoning_only_answers")
        _add_missing(missing, "positive_temp_probe_diagnostic_only")
        incomplete = bool(
            raw_missing
            or input_truncated
            or reasoning_only
            or result["block"]["verdict"] == "not_run"
            or "positive_temp_samples" in result["missing_evidence"]
        )
        parity_verdict = "incomplete" if incomplete else "not_run"
        details = dict(result["details"])
        equivalence_test_passed = bool(details.get("equivalence_test_passed", details.get("equivalence_established")))
        details["equivalence_test_passed"] = equivalence_test_passed
        details["equivalence_established"] = False
        details["diagnostic_only"] = True
        details["statistical_evidence_only"] = bool(result["block"]["verdict"] == "pass")
        details["parity_claim"] = (
            "none: positive-temp probes are diagnostic only and are not a source of parity or "
            "distributional-equivalence claims until a later phase clears sampled parity"
        )
        comparison = {
            "greedy_exact_match": None,
            "first_divergent_index": None,
            "first_divergent_ordinal": None,
            "result": None,
            "termination_mismatch": False,
            "divergence": {
                "index": None,
                "token_A": None,
                "token_B": None,
                "class": "undetermined",
                "confidence": "unverified",
                "evidence": {"positive_temp_test": positive_temp_spec["test_id"], "diagnostic_only": True},
            },
            "positive_temp": result["block"],
            "parity_verdict": parity_verdict,
            "missing_evidence": missing,
        }
        extras["positive_temp_details"] = details
        extras["positive_temp_preregistration"] = {
            "test_id": positive_temp_spec["test_id"],
            "n_samples": positive_temp_spec["n_samples"],
            "seed": positive_temp_spec["seed"],
            "alpha": positive_temp_spec["alpha"],
            "equivalence_margin": positive_temp_spec["equivalence_margin"],
            "temperature": positive_temp_spec["temperature"],
            "top_p": positive_temp_spec["top_p"],
            "sampler": positive_temp_spec["sampler"],
        }
        extras["fixed_history_sha256"] = sha256_token_ids(prompt_token_ids)
        if len(prompt_token_ids) <= 4096:
            extras["fixed_history_token_ids"] = prompt_token_ids
        else:
            extras["fixed_history_token_ids"] = None
            extras["fixed_history_token_count"] = len(prompt_token_ids)

    for side_extras in (side_extras_a, side_extras_b):
        if isinstance(side_extras, dict):
            for item in side_extras.get("missing_evidence", []) or []:
                if isinstance(item, str) and item and item not in comparison["missing_evidence"]:
                    comparison["missing_evidence"].append(item)
    if record_type != "host_fixture" and controls["revision"].get("runtime_tree_sha256") is None:
        if "runtime_tree_sha256" not in comparison["missing_evidence"]:
            comparison["missing_evidence"].append("runtime_tree_sha256")
    if binding_missing:
        for item in binding_missing:
            if item not in comparison["missing_evidence"]:
                comparison["missing_evidence"].append(item)
        if record_type == "matched_pair":
            comparison["parity_verdict"] = "incomplete"
        elif record_type == "positive_temp_probe":
            comparison["positive_temp"]["verdict"] = "not_run"
            comparison["parity_verdict"] = "incomplete"
            details = extras.get("positive_temp_details")
            if isinstance(details, dict):
                details["reason"] = "independence_or_controls_unverified"
                details["statistical_evidence_only"] = False
                details["equivalence_established"] = False
                details["equivalence_test_passed"] = False
                details["parity_claim"] = "none: positive-temp probe controls/independence unverified"
    record = {
        "schema_version": SCHEMA_VERSION,
        "pair_id": pair_id,
        "track": track,
        "target": target,
        "author_thread": author_thread,
        "record_type": record_type,
        "workload": workload.record_workload(),
        "controls": controls,
        "sides": {"A": side_a, "B": side_b},
        "comparison": comparison,
        "extras": extras,
    }
    validate_record(record)
    return record


def record_digest(record: dict) -> str:
    return sha256_json(record)
