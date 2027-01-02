"""F07 independent blind review of cycle/r4/delivery_bounds.py.

Synthetic cases constructed here only. No archive, no private data, no network,
no CLI entry point, no symlink. Every fixture lives under work/f07/tmp.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from delivery_bounds import SECOND, WINDOW, canonical_digest, inspect_archive, overlap  # noqa: E402

TMP = HERE / "tmp"
RESULTS = []


def note(name, detail):
    RESULTS.append((name, detail))
    print(f"[F07] {name}: {detail}")


def raw_text(reasoning, content=""):
    return reasoning + "\n---\n" + content


def client_row(*, start, first_event, end, duration_s, tokens=550, chunks=4,
               ttft_ms=None, decode_s=None, rate=None, text="t", **extra):
    """first_event is the TRUE first content event in ns; span is end-first_event
    unless the caller overrides duration_s (the value the client reported)."""
    if ttft_ms is None:
        ttft_ms = (first_event - start) / 10**6
    if decode_s is None:
        decode_s = (end - first_event) / SECOND
    if rate is None:
        rate = round((tokens - 1) / ((end - first_event) / SECOND), 2)
    row = dict(status=200, t_start_ns=start, t_end_ns=end, ttft_ms=ttft_ms,
               total_ms=(end - start) / 10**6, decode_s=decode_s,
               prompt_tokens=2, completion_tokens=tokens, cached_tokens=0,
               sse_chunks=chunks, finish_reason="length", decode_tok_s=rate,
               text_sha256=hashlib.sha256(raw_text(text).encode()).hexdigest(),
               text_preview=text, itl_p50_ms=1, itl_p95_ms=2, itl_p99_ms=3, max_gap_ms=1)
    row.update(extra)
    return row


def case(rows, durations, eligibles=None):
    eligibles = eligibles or [True] * len(rows)
    return dict(streams=len(rows), stream_results=list(rows),
                rolling_10s=[dict(eligible_10s=e, duration_s=d)
                             for e, d in zip(eligibles, durations)])


def true_windows(intervals):
    """intervals: list of (true_first_content_ns, true_span_ns)."""
    lo = max(i[0] for i in intervals)
    hi = min(i[0] + i[1] for i in intervals)
    return max(0, hi - lo) // WINDOW


# ---------------------------------------------------------------- counterexample 1
def ce1_header_first_sse():
    """The client's TTFT is the first SSE event. That event is not a content token.
    Stream B emits a header at t=0 and its first content token 5 s later."""
    a = client_row(start=0, first_event=0, end=20_020_000_000, duration_s=20.01, text="a")
    b = client_row(start=0, first_event=5_000_000_000, end=35_020_000_000, duration_s=30.0,
                   text="b", ttft_ms=0.0, decode_s=35.02, rate=round(549 / 35.02, 2))
    res = overlap(case([a, b], [20.01, 30.0]))
    truth = true_windows([(0, 20_010_000_000), (5_000_000_000, 30_000_000_000)])
    assert res["windows"] == 2, res
    assert res["all_below_floor"] is True, res
    assert res["worst_count_upper"] == [275, 275], res
    assert truth == 1, truth
    note("CE1 header-before-first-token",
         f"reported windows={res['windows']} true windows={truth}; "
         f"reported worst_count_upper={res['worst_count_upper']} all_below_floor="
         f"{res['all_below_floor']}; 550 tokens over one 15.01 s common interval can "
         f"meet a 400-token floor, so the refutation is false")


# ---------------------------------------------------------------- counterexample 2
def ce2_duration_rounding():
    """duration_s is reported to 0.1 s, not the 0.01 s the +/-5 ms tolerance assumes."""
    a = client_row(start=0, first_event=0, end=20_120_000_000, duration_s=20.1, text="a")
    b = client_row(start=0, first_event=70_000_000, end=30_120_000_000, duration_s=30.0, text="b")
    res = overlap(case([a, b], [20.1, 30.0]))
    truth = true_windows([(0, 20_060_000_000), (70_000_000, 30_000_000_000)])
    assert res["windows"] == 2, res
    assert res["all_below_floor"] is True, res
    assert truth == 1, truth
    note("CE2 duration_s rounded to 0.1 s",
         f"reported windows={res['windows']} true windows={truth}; "
         f"ends_lo overstates stream A's span end by 35 ms")


# ---------------------------------------------------------------- counterexample 3
def ce3_coarse_ttft_and_decode():
    """TTFT stored to whole ms and decode_s to 0.001 s. Both coarser than the comment
    claims, both undershooting the true first content event in the same direction."""
    a = client_row(start=0, first_event=0, end=25_010_000_000, duration_s=25.0, text="a")
    b = client_row(start=0, first_event=4_995_400_000, end=34_995_950_000, duration_s=30.0,
                   text="b", ttft_ms=4995.0, decode_s=30.001,
                   rate=round(549 / 30.00055, 2))
    res = overlap(case([a, b], [25.0, 30.0]))
    truth = true_windows([(0, 24_995_100_000), (4_995_400_000, 30_000_550_000)])
    assert res["windows"] == 2, res
    assert res["common_min_ns"] == 20_000_000_000, res
    assert res["all_below_floor"] is True, res
    assert truth == 1, truth
    note("CE3 coarse ttft+decode rounding",
         f"reported common_min_ns={res['common_min_ns']} (exactly 2 windows) vs true "
         f"common interval 19.9997 s (1 window); error only 300 us; the rate check "
         f"accepted the row because 2-decimal rate rounding hides a 400 us event shift")


# ---------------------------------------------------------------- guard vacuity
def guard_vacuity():
    """The rate cross-check cannot validate the +/-5000 ns / +/-50000 ns tolerances."""
    true_first = 400_000
    row = client_row(start=0, first_event=true_first, end=25_001_000_000, duration_s=25.0,
                     ttft_ms=0.0, decode_s=25.001, rate=round(549 / 25.0006, 2))
    res = overlap(case([row, row], [25.0, 25.0]))
    first = 0 + round(row["ttft_ms"] * 10**6)
    from_decode = row["t_end_ns"] - round(row["decode_s"] * SECOND)
    first_lo = max(row["t_start_ns"], first - 5000, from_decode - 50000)
    first_hi = min(row["t_end_ns"], first + 5000, from_decode + 50000)
    assert first_lo <= first_hi
    assert not (first_lo <= true_first <= first_hi), (first_lo, first_hi, true_first)
    # reported lower stays conservative here only because both streams share the shift
    assert res["common_min_ns"] < 25_000_600_000, res
    note("rate guard resolution",
         f"audit interval [{first_lo},{first_hi}] excludes the true first event "
         f"{true_first} by {true_first - first_hi} ns yet the row passes; the rate "
         f"bounds are identical to 2 decimals ({row['decode_tok_s']}), so the guard "
         f"resolves ~5.7 ms on a 25 s stream, not 55 us")


# ---------------------------------------------------------------- cold arrival limit
def cold_arrival_never_scores():
    active = client_row(start=0, first_event=0, end=100_000_000_000, duration_s=100.0, text="a")
    cold = client_row(start=0, first_event=0, end=100_000_000_000, duration_s=100.0, text="b")
    normalized = dict(streams=2, stream_results=[active, cold],
                      rolling_10s=[dict(eligible_10s=True, duration_s=100.0), None],
                      cold_arriver_unscored=True)
    res = overlap(normalized)
    assert res["windows"] == 0, res
    assert res["any_below_floor"] is False, res
    note("cold_arrival structural limit",
         "two fully overlapping 100 s streams report windows=0 and no floor finding; "
         "the unscored row forces min(ends_lo) to its own first event, so this "
         "workload can never produce a count bound in either direction")


# ---------------------------------------------------------------- archive fixtures
def trace_row(rid, prompt, tokens, text, ids=None, finish="length", sampling=None, **extra):
    row = dict(request_id=rid, model="test", stream=True, prompt_tokens=len(prompt),
               cached_tokens=0, prompt_token_ids=list(prompt),
               completion_token_ids=list(ids if ids is not None else [42] * tokens),
               completion_tokens=tokens, reasoning_tokens=tokens, finish_reason=finish,
               sampling=sampling or dict(temperature=0, top_p=1, top_k=0, seed=None),
               reasoning_content=text, content="", tool_calls=[])
    row.update(extra)
    return row


def write_arm(root, name, rows, cases, master=None, model="test"):
    d = root / f"cluster-ab-{name}"
    log = d / f"{name}-logs"
    log.mkdir(parents=True)
    (log / f"{name}-trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / f"{name}.json").write_text(json.dumps(dict(model=model, arm=name, cases=cases)))
    if master is not None:
        (d / "master.log").write_text(master)
    return d


def steady_case(texts, start=0, tokens=550):
    rows = [client_row(start=start, first_event=start, end=start + 25 * SECOND,
                       duration_s=25.0, tokens=tokens, text=t) for t in texts]
    return case(rows, [25.0] * len(rows))


def fresh(name):
    d = TMP / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def graph_flag_unknown():
    root = fresh("graph")
    write_arm(root, "one",
              [trace_row("a0", (1, 0), 550, "p0"), trace_row("a1", (1, 1), 550, "p1")],
              {"prose_steady_s2": steady_case(["p0", "p1"])},
              master="[arm:one] Staging binaries (mode=first)\n")
    write_arm(root, "two",
              [trace_row("b0", (1, 0), 550, "q0", ids=[43] * 550),
               trace_row("b1", (1, 1), 550, "q1", ids=[43] * 550)],
              {"prose_steady_s2": steady_case(["q0", "q1"])},
              master="[arm:two] Staging binaries (mode=first)\n")
    out = inspect_archive(root)
    src = {s["file"]: s for s in out["sources"]}
    pair = out["same_size_comparisons"][0]
    assert all(s["hip_graphs"] is None for s in out["sources"]), out["sources"]
    assert pair["graph_flag_changed"] is False, pair
    assert pair["first_differences"] == [0, 0], pair
    note("graph_flag_changed from absent evidence",
         f"both arms report hip_graphs={src[1]['hip_graphs']} (no hip_graphs token in "
         f"master.log) yet the pair asserts graph_flag_changed={pair['graph_flag_changed']}")


def copied_arm_escapes_dedup():
    root = fresh("copy")
    rows = [trace_row("a0", (1, 0), 550, "p0"), trace_row("a1", (1, 1), 550, "p1")]
    write_arm(root, "one", rows, {"prose_steady_s2": steady_case(["p0", "p1"])},
              master="[arm:one] Staging binaries (mode=first hip_graphs=1)\n")
    copied = []
    for i, r in enumerate(rows):
        c = dict(r)
        c["request_id"] = f"copy-{i}"
        c["ts_ms"] = 1
        copied.append(c)
    write_arm(root, "two", copied,
              {"prose_steady_s2": steady_case(["p0", "p1"], start=SECOND)},
              master="[arm:two] Staging binaries (mode=first hip_graphs=1)\n")
    digests = {canonical_digest({k: v for k, v in r.items() if k != "request_id"}) for r in rows}
    copy_digests = {canonical_digest({k: v for k, v in r.items() if k != "request_id"})
                    for r in copied}
    assert digests != copy_digests
    out = inspect_archive(root)
    pair = out["same_size_comparisons"][0]
    assert pair["first_differences"] == [None, None], pair
    assert out["pair_exclusions"] == {}, out["pair_exclusions"]
    note("re-serialised copy accepted as an independent arm",
         "one added ts_ms field per trace record plus shifted client times defeats "
         "seen_traces, used_rows, used_ids and seen_clients; the copy is compared "
         f"against its original as an independent arm reporting first_differences="
         f"{pair['first_differences']} and no exclusions")


def duplicate_request_id_aborts_archive():
    root = fresh("rid")
    rows = [trace_row("r0", (1, 0), 550, "p0"), trace_row("r1", (1, 1), 550, "p1")]
    write_arm(root, "one", rows, {"prose_steady_s2": steady_case(["p0", "p1"])})
    write_arm(root, "two",
              [trace_row("r0", (1, 0), 550, "q0"), trace_row("r1", (1, 1), 550, "q1")],
              {"prose_steady_s2": steady_case(["q0", "q1"])})
    try:
        inspect_archive(root)
    except ValueError as exc:
        note("global request_id uniqueness", f"whole archive aborted with {exc!r}")
    else:
        raise AssertionError("expected abort")


def sampling_dict_must_match_exactly():
    root = fresh("sampling")
    rows = [trace_row("r0", (1, 0), 550, "p0",
                      sampling=dict(temperature=0, top_p=1, top_k=0, seed=None,
                                    max_tokens=550)),
            trace_row("r1", (1, 1), 550, "p1")]
    write_arm(root, "one", rows, {"prose_steady_s2": steady_case(["p0", "p1"])})
    try:
        inspect_archive(root)
    except ValueError as exc:
        note("sampling dict must equal a fixed 4-key dict",
             f"one extra logged sampling field aborts the archive with {exc!r}")
    else:
        raise AssertionError("expected abort")


def per_pair_lists_have_no_key():
    root = fresh("order")
    rows = []
    cases = {}
    for count, texts in ((2, ["s2-0", "s2-1"]), (4, ["s4-0", "s4-1", "s4-2", "s4-3"])):
        clients = []
        order = reversed(range(count)) if count == 2 else range(count)
        for idx in order:
            text = texts[idx]
            ids = [42] * 550
            if count == 4 and idx == 0:
                ids[549] = 7
            if count == 4 and idx == 1:
                ids[0] = 9
            rows.append(trace_row(f"{count}-{idx}", (1, idx), 550, text, ids=ids))
            clients.append(client_row(start=0, first_event=0, end=25 * SECOND,
                                      duration_s=25.0, text=text))
        cases[f"prose_steady_s{count}"] = case(clients, [25.0] * count)
    write_arm(root, "one", rows, cases)
    out = inspect_archive(root)
    pair = out["comparisons"][0]
    assert pair["first_differences"] == [0, 549], pair
    note("per-pair lists carry no session key",
         f"first_differences={pair['first_differences']} follows the smaller case's "
         "stream_results order (prompt (1,1) then (1,0)), not prompt order; no prompt "
         "id or index is emitted, so an entry cannot be mapped to a session")


def one_bad_cohort_pair_aborts_everything():
    root = fresh("cohort")
    rows, cases = [], {}
    for count, prompts in ((2, [(1, 0), (1, 1)]), (4, [(2, 0), (2, 1), (2, 2), (2, 3)])):
        clients = []
        for i, p in enumerate(prompts):
            text = f"c{count}-{i}"
            rows.append(trace_row(f"{count}-{i}", p, 550, text))
            clients.append(client_row(start=0, first_event=0, end=25 * SECOND,
                                      duration_s=25.0, text=text))
        cases[f"prose_steady_s{count}"] = case(clients, [25.0] * count)
    write_arm(root, "one", rows, cases)
    write_arm(root, "two",
              [trace_row("z0", (1, 0), 550, "z0"), trace_row("z1", (1, 1), 550, "z1")],
              {"prose_steady_s2": steady_case(["z0", "z1"])})
    try:
        inspect_archive(root)
    except ValueError as exc:
        note("cohort pairing is all-or-nothing",
             f"one non-nested steady cohort pair aborts the whole archive with {exc!r}, "
             "including the unrelated second arm that is itself well formed")
    else:
        raise AssertionError("expected abort")


def main():
    ce1_header_first_sse()
    ce2_duration_rounding()
    ce3_coarse_ttft_and_decode()
    guard_vacuity()
    cold_arrival_never_scores()
    graph_flag_unknown()
    copied_arm_escapes_dedup()
    duplicate_request_id_aborts_archive()
    sampling_dict_must_match_exactly()
    per_pair_lists_have_no_key()
    one_bad_cohort_pair_aborts_everything()
    print(f"\n[F07] {len(RESULTS)} findings, all synthetic, no archive touched")


if __name__ == "__main__":
    main()
