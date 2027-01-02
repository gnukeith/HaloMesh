"""Pair archival solo cases by source digest. Never emit text or token IDs."""
import hashlib
import json
import math
from pathlib import Path
import sys

from delivery_bounds import (compare_prefixes, event_limits, file_digest, join_key,
                             load_traces, normalized_cases, require, unique_fields)

CASES = {"short_solo_prose_greedy": "prose", "short_solo_edit_greedy": "repeat_edit",
         "400k_cold_solo_greedy": "cold", "400k_warm_repeat_sampled": "warm_sample",
         "400k_cached_tool_return_greedy": "cached_followup"}


def pinned(root, pattern, digest):
    matches = [p for p in root.glob(pattern) if file_digest(p) == digest]
    require(len(matches) == 1, "missing or duplicated evidence")
    return matches[0]


def read_suite(root, source):
    path = pinned(root, "cluster-ab-*/*.json", source["client_sha256"])
    log = pinned(path.parent, "*-logs/*-trace.jsonl", source["trace_sha256"])
    doc = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
    records = load_traces(log)
    require(file_digest(path) == source["client_sha256"] and
            file_digest(log) == source["trace_sha256"], "recording changed")
    cases = {}
    for name, row in normalized_cases(doc["cases"]):
        if "stream_results" in row:
            continue
        require(name in CASES, "unknown solo case")
        label = CASES[name]
        event_limits(row)
        key = join_key(row, doc["model"], row["text_sha256"])
        require(len(records[key]) == 1, "ambiguous or missing solo record")
        prompt, ids, cfg, visible, reasoning, tool = records.pop(key)[0]
        require(visible or reasoning, "no text event")
        sampled = label == "warm_sample"
        require(type(cfg["temperature"]) in (int, float) and
                math.isfinite(cfg["temperature"]) and
                (cfg["temperature"] > 0 if sampled else cfg["temperature"] == 0)
                and type(cfg["top_k"]) is int and cfg["top_k"] == 0
                and type(cfg["top_p"]) in (int, float) and cfg["top_p"] == 1
                and (type(cfg["seed"]) is int if sampled else cfg["seed"] is None),
                "unexpected recorded sampling")
        hit = row["cached_tokens"] > 0
        require(hit == (label in ("warm_sample", "cached_followup")), "cache state mismatch")
        first = row["ttft_ms"]
        require(first > 0 and row["finish_reason"] in ("length", "stop"), "incomplete evidence")
        metrics = dict(input_tokens=len(prompt), cached=row["cached_tokens"],
                       output_tokens=len(ids), chunks=row["sse_chunks"], first_ms=first,
                       decode_tok_s=row["decode_tok_s"], limited=row["finish_reason"] == "length",
                       input_per_first_s=None if hit else round(len(prompt)*1000/first, 2),
                       visible=visible, reasoning=reasoning, tool_call=tool)
        cases[label] = (prompt, cfg, ids, row["text_sha256"], metrics)
    require(cases, "no solo evidence")
    return cases


def compare(left, right):
    """One paired trajectory cannot certify a distribution or a model."""
    require(left and left.keys() <= right.keys(), "missing solo case")
    result = {}
    for name, (p, cfg, ids, digest, metrics) in left.items():
        q, policy, other, text_digest, paired = right[name]
        require(p == q and cfg == policy and metrics["cached"] == paired["cached"],
                "unaligned solo records")
        result[name] = dict(first_difference=compare_prefixes(ids, other),
                            same_tokens=ids == other, same_text=digest == text_digest,
                            client=[metrics, paired])
    return result


def inspect_pairs(root, inventory, digest, pairs):
    raw = inventory.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, "inventory mismatch")
    sources = json.loads(raw, object_pairs_hook=unique_fields)["sources"]
    require([s["file"] for s in sources] == list(range(1, len(sources)+1)), "invalid order")
    suites, results = {}, []
    for a, b in pairs:
        require(a != b and min(a, b) > 0 and max(a, b) <= len(sources), "invalid source pair")
        for n in (a, b):
            if n not in suites:
                suites[n] = read_suite(root, sources[n-1])
        results.append(dict(files=[a, b], cases=compare(suites[a], suites[b])))
    require(results, "no pairs")
    return dict(inventory_sha256=digest, build_attested=False, distribution_verified=False,
                scope="Paired client observations only. First event includes reasoning. "
                      "Cold rate includes overhead. A cached follow-up does not prove tool use.",
                comparisons=results)


if __name__ == "__main__":
    try:
        _, directory, index, pin, *arguments = sys.argv
        inputs = [tuple(map(int, arg.split(","))) for arg in arguments]
        print(json.dumps(inspect_pairs(Path(directory), Path(index), pin, inputs), allow_nan=False))
    except (KeyError, OSError, ValueError, TypeError, OverflowError) as exc:
        sys.exit(f"Invalid comparison inputs ({type(exc).__name__})")
