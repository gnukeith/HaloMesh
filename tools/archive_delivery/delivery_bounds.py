"""Count-only audit of archived streaming benchmark recordings. No HTTP or inference."""
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys

SECOND = 10**9
WINDOW = 10 * SECOND
STEADY = ("prose_steady", "edit_steady")
WORKLOADS = ("concurrent", "cold_arrival", *STEADY)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def natural(value):
    return type(value) is int and value >= 0


def unique_fields(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def time_ns(value, scale):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            "invalid time")
    return round(value * scale)


def event_limits(row):
    """Validate rounded client timing and bound the first event in ns."""
    start, end = row["t_start_ns"], row["t_end_ns"]
    require(natural(start) and natural(end) and start < end, "invalid request time")
    require(row["status"] == 200 and natural(row["sse_chunks"]) and row["sse_chunks"]
            and natural(row["completion_tokens"]) and row["completion_tokens"],
            "no successful content event")
    first = start + time_ns(row["ttft_ms"], 10**6)
    # The clients round TTFT and elapsed time to 0.01 ms and decode to 0.0001 s.
    require(abs(end - start - time_ns(row["total_ms"], 10**6)) <= 5000,
            "elapsed time mismatch")
    from_decode = end - time_ns(row["decode_s"], SECOND)
    first_lo = max(start, first - 5000, from_decode - 50000)
    first_hi = min(end, first + 5000, from_decode + 50000)
    require(first_lo <= first_hi, "first event time mismatch")
    rate = row["decode_tok_s"]
    require(type(rate) in (int, float) and math.isfinite(rate) and rate >= 0,
            "invalid client rate")
    # The harness computes throughput before rounding decode_s for storage.
    tokens = row["completion_tokens"] - 1
    if not tokens:
        require(rate == 0, "one-token rate")
    else:
        require(rate > 0 and first_lo < end, "multi-token span or rate missing")
        # The endpoints are integer nanoseconds. The rounded first event
        # can coincide with end even when the measured interval was positive.
        require(round(tokens / ((end - first_lo) / SECOND), 2) <= rate
                <= round(tokens / (max(1, end - first_hi) / SECOND), 2),
                "client rate mismatch")
    if "first_sse_rel_ms" in row:
        require(row["first_sse_rel_ms"] == row["ttft_ms"], "first event mismatch")
    return first_lo, first_hi, end


def overlap(case):
    """Bound content-event overlap. Terminal tails cannot extend the lower bound."""
    rows, rolls = case["stream_results"], case["rolling_10s"]
    size = case["streams"]
    require(natural(size) and 1 < size == len(rows) == len(rolls), "invalid roster")
    starts_lo, starts_hi, ends_lo, ends_hi = [], [], [], []
    for i, (row, roll) in enumerate(zip(rows, rolls)):
        first_lo, first_hi, end = event_limits(row)
        # Only an eligible result is known to end at an observed event. Its last
        # event may be earlier than the actual last event if the helper truncated.
        span = 0
        if roll is None:
            require(i == 1 and case.get("cold_arriver_unscored") is True, "missing span")
        else:
            require(type(roll["eligible_10s"]) is bool, "invalid eligibility")
            duration = time_ns(roll["duration_s"], SECOND)
            require(duration <= end - first_lo + 5_000_000, "invalid span")
        if roll is not None and roll["eligible_10s"]:
            require(row["sse_chunks"] >= 2 and row["completion_tokens"] >= 2
                    and duration >= WINDOW, "impossible rolling duration")
            span = max(WINDOW, duration - 5_000_000)
        require(first_lo + span <= end, "content later than response")
        starts_lo.append(first_lo)
        starts_hi.append(first_hi)
        ends_lo.append(first_lo + span)
        ends_hi.append(first_hi if row["sse_chunks"] == 1 else end)
    lower = max(0, min(ends_lo) - max(starts_hi))
    upper = min(ends_hi) - max(starts_lo)
    windows = lower // WINDOW
    # Each stream must supply 400 tokens in each disjoint complete window.
    # Meeting this necessary count condition cannot certify a rolling floor.
    bounds = [r["completion_tokens"] // windows if windows else None for r in rows]
    fails = [b is not None and b < 400 for b in bounds]
    return dict(common_min_ns=lower, common_max_ns=max(0, upper),
                disjoint=upper < 0, separation_min_ns=max(0, -upper),
                windows=windows, worst_count_upper=bounds,
                any_below_floor=any(fails), all_below_floor=all(fails))


def compare_prefixes(a, b):
    """Zero-based ID position. A shorter budget alone is not a changed ID."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def join_key(row, model, digest):
    counts = row["prompt_tokens"], row["completion_tokens"], row["cached_tokens"]
    require(all(map(natural, counts)) and counts[2] <= counts[0], "invalid usage")
    return model, *counts, row["finish_reason"], digest


def canonical_digest(row):
    data = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).digest()


def load_traces(path, *, used_ids=None, used_rows=None):
    """Index one gateway log. No private sequences or identifiers leave the process."""
    records = defaultdict(list)
    seen = set() if used_ids is None else used_ids
    current_rows = set()
    with path.open() as src:
        for line in src:
            row = json.loads(line, object_pairs_hook=unique_fields)
            rid = row.pop("request_id")
            require(isinstance(rid, str) and rid.strip() and rid not in seen
                    and row["stream"] is True, "invalid trace identity")
            seen.add(rid)
            if used_rows is not None:
                digest = canonical_digest(row)
                require(digest not in used_rows, "duplicate trace record in separate logs")
                current_rows.add(digest)
            for kind in ("prompt", "completion"):
                ids = row[kind + "_token_ids"]
                require(type(ids) is list and 0 < len(ids) == row[kind + "_tokens"]
                        and all(natural(i) and i < 2**32 for i in ids), "token accounting mismatch")
            require(isinstance(row["reasoning_content"], str) and isinstance(row["content"], str)
                    and isinstance(row["tool_calls"], list), "invalid trace channels")
            raw = row["reasoning_content"] + "\n---\n" + row["content"]
            key = join_key(row, row["model"], hashlib.sha256(raw.encode()).hexdigest())
            # Retain only fields needed for the in-memory prefix comparison.
            records[key].append((tuple(row["prompt_token_ids"]), row["completion_token_ids"],
                                 row["sampling"], bool(row["content"].strip()),
                                 bool(row["reasoning_content"].strip()), bool(row["tool_calls"])))
    if used_rows is not None:
        used_rows.update(current_rows)
    return records


def paired_differences(left, right):
    """Compare only common histories. A common prefix says nothing about termination."""
    require(left.keys() <= right.keys(), "different prompt history")
    pairs = [(row, right[p]) for p, row in left.items()]
    require(all(a[1] == b[1] for a, b in pairs), "sampling mismatch")
    return dict(first_differences=[compare_prefixes(a[0], b[0]) for a, b in pairs],
                changed_length=[len(a[0]) != len(b[0]) for a, b in pairs],
                changed_cache=[a[2] != b[2] for a, b in pairs],
                changed_finish=[a[3] != b[3] for a, b in pairs],
                changed_incomplete=[a[4] != b[4] for a, b in pairs],
                changed_channels=[a[5] != b[5] for a, b in pairs],
                changed_text=[a[6] != b[6] for a, b in pairs],
                shared_histories=len(pairs), unpaired_smaller=len(left) - len(pairs),
                unpaired_larger=len(right) - len(pairs))


def compare_groups(groups, file_number):
    comparisons = []
    for workload, sizes in groups.items():
        for small, large in combinations(sorted(sizes), 2):
            comparisons.append(dict(file=file_number, workload=workload, sizes=[small, large],
                                    **paired_differences(sizes[small], sizes[large])))
    return comparisons


def normalized_cases(cases):
    for name, case in cases.items():
        if name == "400k_2stream_cold_arrival":
            # This harness saves a rolling span for the active stream only.
            yield "cold_arrival_s2", dict(
                streams=2, stream_results=[case["active_stream"], case["cold_arriver"]],
                rolling_10s=[case["active_rolling_10s"], None], cold_arriver_unscored=True,
            )
        else:
            yield name, case


def launch_modes(directory):
    """The HTTP model label can be identical for two distinct checkpoints."""
    master = directory / "master.log"
    modes = defaultdict(set)
    if master.exists():
        pattern = re.compile(r"\[arm:([\w.-]+)\] Staging binaries (?:[^()\n]* )?"
                             r"\(mode=([\w.-]+)(?: hip_graphs=([01]))?\)(?:\.\.\.)?")
        with master.open() as src:
            for line in src:
                if "Staging binaries" in line:
                    match = pattern.fullmatch(line.rstrip("\r\n"))
                    require(match is not None, "invalid launch mode")
                    modes[match[1]].add((match[2], match[3]))
                    require(len(modes[match[1]]) == 1, "conflicting launch modes")
    return {arm: next(iter(values)) for arm, values in modes.items()}


def same_size_comparisons(cohorts, sources, excluded):
    """Exploratory comparisons only. Neither weights nor measured execution shapes are known."""
    for (workload, size), arms in cohorts.items():
        for (a, left), (b, right) in combinations(arms, 2):
            x, y = sources[a-1], sources[b-1]
            if x["trace_sha256"] == y["trace_sha256"]:
                excluded["shared_trace"] += 1
            elif not (x["mode_known"] and y["mode_known"]):
                excluded["unknown_mode"] += 1
            elif (x["mode_label_sha256"] != y["mode_label_sha256"]
                  or x["model_label_sha256"] != y["model_label_sha256"]):
                excluded["different_model_or_mode"] += 1
            elif left.keys() != right.keys():
                excluded["different_roster"] += 1
            else:
                yield dict(files=[a, b], workload=workload, streams=size,
                           graph_flag_changed=x["hip_graphs"] != y["hip_graphs"],
                           **paired_differences(left, right))


def file_digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def inspect_archive(root):
    summary = Counter(files=0, traces=0, traced_requests=0, matched=0, unmatched=0,
                      stream_rows=0, ambiguous_slots=0, reasoning_only_length=0,
                      length=0, chunk_mismatches=0)
    cases, comparisons, sources = [], [], []
    cohorts = defaultdict(list)
    seen_traces, used_ids, used_rows, seen_clients = set(), set(), set(), set()
    for directory in sorted(root.glob("cluster-ab-*")):
        files = sorted(directory.glob("*.json"))
        traces = sorted(directory.glob("*-logs/*-trace.jsonl"))
        modes = launch_modes(directory)
        master = directory / "master.log"
        master_hash = file_digest(master) if master.is_file() else None
        hashes = [file_digest(f) for f in traces]
        for digest in hashes:
            require(digest not in seen_traces, "duplicate trace evidence")
            seen_traces.add(digest)
        logs = [load_traces(f, used_ids=used_ids, used_rows=used_rows) for f in traces]
        counts = [Counter({k: len(v) for k, v in log.items()}) for log in logs]
        left = [c.copy() for c in counts]
        summary["traces"] += len(logs)
        summary["traced_requests"] += sum(c.total() for c in counts)
        for path in files:
            doc = json.loads(path.read_text(), object_pairs_hook=unique_fields)
            fingerprint = canonical_digest(doc)
            require(fingerprint not in seen_clients, "duplicate client evidence")
            seen_clients.add(fingerprint)
            summary["files"] += 1
            number = summary["files"]

            def key(row):
                return join_key(row, doc["model"], row["text_sha256"])

            suite = list(normalized_cases(doc["cases"]))
            needed = Counter(key(r) for _, case in suite
                             for r in case.get("stream_results", [case]))
            matches = [i for i, c in enumerate(counts) if needed <= c]
            require(needed and len(matches) == 1, "missing or ambiguous trace file")
            idx = matches[0]
            mode, graphs = modes.get(traces[idx].parent.name.removesuffix("-logs"), (None, None))
            require(needed <= left[idx], "trace reuse")
            left[idx].subtract(needed)
            summary["matched"] += needed.total()
            groups = defaultdict(dict)
            for name, case in suite:
                if "stream_results" not in case:
                    require(not name.startswith(WORKLOADS), "missing roster")
                    continue
                workload, _, count = name.rpartition("_s")
                require(workload in WORKLOADS and str(case["streams"]) == count,
                        "unsupported concurrent case")
                bounds = overlap(case)
                roster = {}
                clients = []
                for row in case["stream_results"]:
                    options = logs[idx][key(row)]
                    # Duplicate output text does not establish which request ran first.
                    # Allow only shared count/termination facts for ambiguous mixed cases.
                    require(workload not in STEADY or all(o == options[0] for o in options),
                            "ambiguous steady request")
                    require(all(o[2] == dict(temperature=0, top_p=1, top_k=0, seed=None)
                                and type(o[2]["temperature"]) in (int, float)
                                and type(o[2]["top_p"]) in (int, float)
                                and type(o[2]["top_k"]) is int for o in options), "expected recorded greedy sampling")
                    endings = {o[3:] for o in options}
                    require(len(endings) == 1, "ambiguous channel evidence")
                    visible, reasoning, tool = endings.pop()
                    require(visible or reasoning, "no trace text for timed events")
                    limited = row["finish_reason"] == "length"
                    incomplete = limited and reasoning and not visible and not tool
                    summary["stream_rows"] += 1
                    summary["ambiguous_slots"] += len(options) > 1
                    summary["reasoning_only_length"] += incomplete
                    summary["length"] += limited
                    summary["chunk_mismatches"] += row["sse_chunks"] != row["completion_tokens"]
                    if workload in STEADY:
                        prompt, ids, sampling = options[0][:3]
                        require(prompt not in roster, "duplicate history in cohort")
                        roster[prompt] = (ids, sampling, row["cached_tokens"], row["finish_reason"],
                                          incomplete, (visible, reasoning, tool), row["text_sha256"])
                    fields = ("prompt_tokens", "cached_tokens", "completion_tokens", "sse_chunks",
                              "ttft_ms", "decode_tok_s", "itl_p50_ms", "itl_p95_ms",
                              "itl_p99_ms", "max_gap_ms")
                    require(all(type(row[k]) in (int, float) and math.isfinite(row[k])
                                and row[k] >= 0 for k in fields), "invalid client metric")
                    metrics = {k: row[k] for k in fields}
                    clients.append(dict(**metrics, reasoning_only_length=incomplete,
                                        length=limited, visible=visible, ambiguous=len(options)>1))
                if roster:
                    groups[workload][len(clients)] = roster
                cases.append(dict(file=number, workload=workload, streams=len(clients),
                                  clients=clients, **bounds))
            comparisons.extend(compare_groups(groups, number))
            sources.append(dict(file=number, client_sha256=file_digest(path),
                                trace_sha256=hashes[idx], master_sha256=master_hash,
                                mode_known=mode is not None,
                                hip_graphs=int(graphs) if graphs is not None else None,
                                mode_label_sha256=hashlib.sha256(mode.encode()).hexdigest() if mode else None,
                                model_label_sha256=hashlib.sha256(doc["model"].encode()).hexdigest(),
                                steady_stream_counts_complete=(
                                    all(set(groups.get(w, {})) == {2, 4, 8} for w in STEADY)
                                    if groups else None)))
            for workload, sizes in groups.items():
                for size, roster in sizes.items():
                    cohorts[workload, size].append((number, roster))
        summary["unmatched"] += sum(c.total() for c in left)
        summary["unmatched_eight_tokens"] += sum(
            n for c in left for k, n in c.items() if k[2] == 8)
    require(cases and summary["traced_requests"] == summary["matched"] + summary["unmatched"],
            "empty archive or inconsistent totals")
    excluded = Counter()
    return dict(summary, exploratory=True, build_attested=False, producer_timestamps_available=False,
                scope="Client text/reasoning event overlap and total completion-token budget only. "
                      "Chunk gaps are not token timings. Model, mode and graph settings are labels. "
                      "Weights, build, execution shape and actual sampling path are unverified.",
                cases=cases, comparisons=comparisons, sources=sources,
                same_size_comparisons=list(same_size_comparisons(cohorts, sources, excluded)),
                pair_exclusions=excluded)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: delivery_bounds.py <archive-root>")
    try:
        result = inspect_archive(Path(sys.argv[1]))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        sys.exit("Archive evidence incomplete, invalid or ambiguous. No verdict.")
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
