#!/usr/bin/env python3
"""D261: exact-boundary audit of joined MD7 measurement eligibility.

Frozen inputs read-only (pinned md5d candidate, Q/md7, Q/d235 oracle comparison).
An independent integer oracle is compared against frozen md1/d133/md7 functions and
the minimal patched MD7 copy in this directory. No input file is modified.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from bisect import bisect_left
from pathlib import Path

CYCLE = Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
Q = CYCLE / "compare-v1"
PIN = CYCLE / "pinned" / "md5d" / "candidate" / "scratch"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(PIN / "md1" / "src"))
sys.path.insert(0, str(PIN / "vendor"))

import md1_controller as mc          # noqa: E402
import md4_gate as G                 # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M7_ORIG = load_module("md7_orig", Q / "md7" / "md7_compare.py")
M7_PATCH = load_module("md7_patch", HERE / "md7_compare.py")
CTX = M7_PATCH.build_ctx()
RULES = CTX.rules
D133 = CTX.d133
TREE = "a" * 64
W = 10_000_000_000
SEC = 1_000_000_000


def brute_floor(ticks, start, end, width):
    if end - start < width:
        return None
    return min(sum(1 for t in ticks if s <= t < s + width)
               for s in range(start, end - width + 1))


def exact_min(ticks, start, end, width):
    if end - start < width:
        return None
    edges = {start, end - width}
    edges |= {t + 1 for t in ticks if start <= t < end - width}
    return min(bisect_left(ticks, s + width) - bisect_left(ticks, s) for s in edges)


def exact_oracle(ticks, start, end, *, completion_status="ok", visible=True,
                 domain_ok=True, accounting_ok=True, width=W, min_tokens=400,
                 min_rate=40):
    """Independent integer oracle for events.md active-decode delivery."""
    errors = []
    if type(start) is not int or type(end) is not int:
        errors.append("non-integer active interval")
        return {"qualified": False, "errors": errors}
    if end <= start:
        errors.append("non-positive active span")
    if type(ticks) is not list or any(type(t) is not int for t in ticks):
        errors.append("non-integer ticks")
        ticks = []
    elif any(a > b for a, b in zip(ticks, ticks[1:])):
        errors.append("unsorted ticks")
    end_edge = sum(1 for t in ticks if t == end)
    before = sum(1 for t in ticks if t < start)
    after = sum(1 for t in ticks if t > end)
    if before:
        errors.append("ticks before active_start")
    if after:
        errors.append("ticks after active_end")
    if end_edge:
        errors.append("ticks at open right edge active_end")
    span = end - start
    inside = sorted(t for t in ticks if start <= t < end)
    if span < width:
        censored = True
        floor = None
        eligible_10s = False
    else:
        censored = False
        eligible_10s = True
        floor = exact_min(inside, start, end, width)
    floor_ok = None if floor is None else floor >= min_tokens
    rate_ok = len(inside) * SEC >= min_rate * span
    qualified = (completion_status == "ok" and visible and domain_ok
                 and accounting_ok and not errors and not censored
                 and floor_ok is True and rate_ok)
    return {
        "span_ns": span, "ticks": len(inside), "end_edge_tokens": end_edge,
        "censored": censored, "eligible_10s": eligible_10s, "floor": floor,
        "floor_ok": floor_ok, "rate_ok": rate_ok, "rate_num": len(inside) * SEC,
        "rate_den": min_rate * span, "errors": errors, "qualified": qualified,
    }


def make_run(*, span_ns=W, steps=None, completion_status="ok", visible=True,
             client_domain="arm", first_engine=5, active_end=None,
             first_visible_time=None):
    """Build a minimal 1-stream run accepted by md1/md4 event contracts.

    steps: list of dicts {'tokens': C, 'receipt_time': t}, one per step.
    """
    if steps is None:
        steps = [{"tokens": 400, "receipt_time": first_engine + 1}]
    if active_end is None:
        active_end = first_engine + span_ns
    if first_visible_time is None:
        first_visible_time = max(first_engine + 1, active_end - 1)
    events = []

    def ev(kind, t, step=None, domain="arm", **extra):
        e = {"arm": "y12", "repeat": 0, "slot": "candidate",
             "request": "req-0-0", "stream": 0, "step": step,
             "engine_slot": 0, "rank": 0, "domain": domain,
             "time_ns": int(t), "kind": kind}
        e.update(extra)
        events.append(e)

    ev("arrival", 0)
    ev("queue", 1)
    ev("prefix_lookup", 2, key="k0", hit=False, epoch=1)
    ev("prefill_begin", 3, input_count=4096)
    ev("prefill_end", 4, input_count=4096, reused=0, executed=4096)
    ev("first_engine_token", first_engine)
    # spread step event times inside (first_engine, active_end), one group per step
    for idx, spec in enumerate(steps):
        c = spec["tokens"]
        rt = spec["receipt_time"]
        base = min(max(first_engine + 1, rt - 4), max(first_engine + 1, active_end - 5))
        # keep ordering deterministic; all step events are between first_engine and completion
        base = min(base + idx, max(first_engine + 1, active_end - 1))
        times = [min(base + j, active_end - 1) if active_end - 1 > first_engine
                 else first_engine for j in range(6)]
        # proposal_offer, realized_draft, verification, accepted_prefix, correction,
        # target_commit, callback (7 events); use active_end-1 cap but completion at active_end
        times = times + [times[-1]]
        accepted = c - 1
        ev("proposal_offer", times[0], idx, offered=c)
        ev("realized_draft", times[1], idx, realized=c)
        ev("verification", times[2], idx, eligible=c, executed=c,
           rejected=1, discarded=0, unused=0, replay=0)
        ev("accepted_prefix", times[3], idx, accepted=accepted)
        ev("correction", times[4], idx, tokens=1)
        ev("target_commit", times[5], idx, tokens=c, token="tok-%d" % idx)
        ev("callback", times[6], idx)
        ev("client_receipt", rt, idx, tokens=c, domain=client_domain)
    if visible:
        ev("first_visible_answer", first_visible_time)
    if completion_status is not None:
        ev("completion", active_end, status=completion_status)
    events.sort(key=lambda e: (e["time_ns"], e["stream"] if e["stream"] is not None else -1,
                               e["kind"]))
    for i, e in enumerate(events):
        if e["stream"] is not None:
            e["ordinal"] = i
            e["count"] = i + 1
    max_t = max(e["time_ns"] for e in events)
    return {
        "arm": "y12", "tree_sha256": TREE, "pair": 0, "slot": "candidate",
        "cache_epoch": 1,
        "declared": {"streams": 1, "steps": len(steps), "history_tokens": [4096],
                     "reserve_tokens": 16384, "speculative_tokens": 256,
                     "duration_ns": max(max_t, active_end) + 1000,
                     "primary": False, "fixture": True},
        "history_ids": ["hist-0"], "seeds": [1], "cache_keys": ["k0"],
        "events": events,
    }


def orig_gate(floors):
    """The exact original MD7 run_eligible floor loop (for negative control)."""
    worst = None
    for pair, arm_label, stream, res in floors:
        if not res.get("eligible_10s") or not res.get("passed_400"):
            return False, None
        if worst is None or res["worst_10s_tokens"] < worst:
            worst = res["worst_10s_tokens"]
    return True, worst


def assess_row(name, run, oracle_kw=None):
    an = mc.analyse_arm(run, TREE, RULES)
    failures = []
    try:
        G.arm_contract(run, "candidate", 0, failures)
        contract_ok = not failures
    except Exception as exc:
        contract_ok = False
        failures = [("EXC", str(exc))]
    row = None
    row_err = None
    try:
        row = G.arm_rows(run, an, "candidate", 400)[0]
    except Exception as exc:
        row_err = str(exc)
    orig_ps = None
    patch_ps = None
    dres = None
    oracle = None
    joined_orig = False
    patched_accept = False
    if row is not None:
        orig_ps = M7_ORIG.per_stream_floors([row])[0][3]
        patch_ps = M7_PATCH.per_stream_floors([row])[0][3]
        orig_ok, _ = orig_gate([(0, "candidate", 0, orig_ps)])
        try:
            dres = D133.delivery(row["client_ticks"], row["active_begin"], row["active_end"])
        except Exception as exc:
            dres = {"error": str(exc)}
        kw = dict(oracle_kw or {})
        oracle = exact_oracle(row["client_ticks"], row["active_begin"], row["active_end"], **kw)
        d133_ok = ("error" not in dres and dres.get("floor") is not None
                   and dres.get("floor_ok") is True and dres.get("rate_ok") is True)
        # Joining the frozen gates: md1 status ok + arm_contract + d133 delivery criterion
        # + original MD7 per-stream check. (Pair gates are exercised in full_derive below.)
        joined_orig = bool(an["status"] == "ok" and contract_ok and d133_ok and orig_ok)
        _p_worst, _p_floors, p_deny = M7_PATCH.delivery_gate(
            {"rows": [row, row]},
            {"pairs": 1, "stream_counts": [[0, 0, 0, 0]]}, RULES)
        patched_accept = p_deny is None
    return {
        "name": name, "md1_status": an["status"],
        "md1_gates": {k: an["gates"].get(k) for k in (
            "floor", "evidence_complete", "single_domain", "token_accounting",
            "visible_answer", "task_completion")},
        "md1_problems": an["problems"][:4],
        "arm_contract_ok": contract_ok, "arm_contract_failures": failures[:3],
        "row_err": row_err,
        "orig_per_stream": orig_ps, "orig_gate_accept": bool(orig_gate(
            [(0, "candidate", 0, orig_ps)])[0]) if orig_ps else False,
        "patched_per_stream": patch_ps, "patched_accept": patched_accept,
        "patched_denial": p_deny if row is not None else "no row",
        "d133_delivery": dres, "oracle": oracle,
        "joined_orig_accept": joined_orig,
        "note": "",
    }


def exhaustive_small():
    bad_w = bad_d = cases = 0
    import itertools
    for width in range(1, 6):
        for start in (0, 1):
            for span in range(width, width + 7):
                end = start + span
                for n in range(0, 5):
                    for ticks in itertools.combinations_with_replacement(
                            range(start, end), n):
                        cases += 1
                        exp = brute_floor(ticks, start, end, width)
                        gw = mc.worst_window(list(ticks), start, end, width)[0]
                        if gw != exp:
                            bad_w += 1
                        try:
                            gd = D133.delivery(list(ticks), start, end,
                                               width=width)["floor"]
                        except Exception:
                            gd = "ERR"
                        if gd != exp:
                            bad_d += 1
    return {"cases": cases, "worst_window_mismatches": bad_w,
            "d133_mismatches": bad_d}


def main():
    results = {"oracle_exhaustive": exhaustive_small(), "vectors": {}, "full_derive": {}}
    vectors = [
        ("normal_ends_below_10s", make_run(span_ns=9 * SEC), {"visible": True}),
        ("normal_ends_at_10s_400", make_run(span_ns=W), {}),
        ("cancelled_terminal", make_run(span_ns=W, completion_status="cancel"),
         {"completion_status": "cancel"}),
        ("censored_at_9_999s", make_run(span_ns=W - 1), {}),
        ("slow_gaps_after_fast_start", make_run(
            span_ns=20 * SEC, steps=[{"tokens": 400, "receipt_time": 6}]), {}),
        ("missing_first_visible", make_run(span_ns=W, visible=False),
         {"visible": False}),
        ("inactive_clock_split", make_run(span_ns=W, client_domain="client"),
         {"domain_ok": False}),
        ("half_open_right_edge_399_vs_400", make_run(
            span_ns=W + 1, steps=[{"tokens": 399, "receipt_time": 6},
                                  {"tokens": 1, "receipt_time": 5 + W}]), {}),
        ("half_open_Wplus1_400_rate_short", make_run(span_ns=W + 1), {}),
        ("half_open_Wplus1_401_valid", make_run(
            span_ns=W + 1, steps=[{"tokens": 401, "receipt_time": 6}]), {}),
        ("accepted_but_uncommitted", make_run(
            span_ns=W, steps=[{"tokens": 400, "receipt_time": 6}]),
         {"accounting_ok": False}),
        ("end_edge_receipt_at_active_end", make_run(
            span_ns=W, steps=[{"tokens": 400, "receipt_time": 6},
                              {"tokens": 1, "receipt_time": 5 + W}]), {}),
    ]
    # accepted_but_uncommitted needs accepted=400 while commits=400; patch event
    abu = make_run(span_ns=W, steps=[{"tokens": 400, "receipt_time": 6}])
    for e in abu["events"]:
        if e["kind"] == "accepted_prefix":
            e["accepted"] = 400
    vectors = [(n, abu if n == "accepted_but_uncommitted" else r, kw)
               for n, r, kw in vectors]
    for name, run, kw in vectors:
        results["vectors"][name] = assess_row(name, run, kw)

    # vacuous / empty-row check
    orig_empty = M7_ORIG.per_stream_floors([])
    orig_empty_accept, orig_empty_worst = orig_gate(orig_empty)
    patch_empty = M7_PATCH.delivery_gate(
        {"rows": []}, {"pairs": 10, "stream_counts": [[0, 0, 0, 0], [1, 0, 0, 0]]},
        RULES)
    results["vacuous"] = {
        "orig_empty_rows": len(orig_empty),
        "orig_gate_accepts_empty": orig_empty_accept,
        "orig_worst": orig_empty_worst,
        "patched_empty_denial": patch_empty[2],
        "patched_accepts_empty": patch_empty[2] is None,
    }

    # Full frozen MD4 derive controls (profile/mutation paths)
    work = G.matched_work()
    controls = [
        ("default", {}, None),
        ("fast", {"base_period_ns": 18_000_000}, None),
        ("short_period_10ms", {"base_period_ns": 10_000_000}, None),
        ("violation_censored", {"violation": "censored"}, None),
        ("violation_stall", {"violation": "stall"}, None),
        ("violation_domain_mix", {"violation": "domain_mix"}, None),
        ("violation_no_completion", {"violation": "no_completion"}, None),
        ("drop_first_visible_recipe", {}, {0: [{"op": "drop_kind", "arm": "candidate",
                                               "stream": 0, "kind": "first_visible_answer"}]}),
    ]
    default_derived = None
    for name, profile, muts in controls:
        recipe = G.canonical_plan(10, profile, 2_000_000_000, muts)
        d = G.derive(CTX, "y12", recipe, work)
        if name == "default":
            default_derived = d
        results["full_derive"][name] = {
            "failures": len(d["failures"]),
            "first_failures": [list(x) for x in d["failures"][:3]],
            "rows": len(d["rows"]),
        }
    # Patched gate against real derived default rows (positive control)
    ev_like = {"pairs": 10, "stream_counts": default_derived["stream_counts"]}
    w_p, floors_p, deny_p = M7_PATCH.delivery_gate(default_derived, ev_like, RULES)
    orig_floors = M7_ORIG.per_stream_floors(default_derived["rows"])
    o_ok, o_worst = orig_gate(orig_floors)
    results["derived_gate"] = {
        "rows": len(default_derived["rows"]),
        "orig_gate_accept": o_ok, "orig_worst": o_worst,
        "patched_denial": deny_p, "patched_worst": w_p,
        "patched_accepted": deny_p is None,
    }

    # Original vs minimal-patched full MD7 suite decisions (when both runs exist)
    if (HERE / "out_orig" / "cases.json").is_file() and \
            (HERE / "out_patch" / "cases.json").is_file():
        def scrub(case):
            out = dict(case)
            out.pop("observer_seconds", None)
            out.pop("score_seconds", None)
            return out
        orig_cases = json.loads((HERE / "out_orig" / "cases.json").read_text())
        patch_cases = json.loads((HERE / "out_patch" / "cases.json").read_text())
        cens = [c for c in patch_cases if "censored" in c["case"].lower()
                or "stall" in c["case"].lower()]
        results["suite_compare"] = {
            "orig_cases": len(orig_cases), "patch_cases": len(patch_cases),
            "decisions_equal": ([scrub(c) for c in orig_cases]
                                == [scrub(c) for c in patch_cases]),
            "orig_entries": [(c["case"], c["entry"]["per_stream_floor_min"])
                             for c in orig_cases if c["entry"]],
            "patch_entries": [(c["case"], c["entry"]["per_stream_floor_min"])
                              for c in patch_cases if c["entry"]],
            "censored_cases": [(c["case"], c["expect"], c["eligible"],
                                (c["first_missing_event"] or {}).get("gate"))
                               for c in cens],
        }

    (HERE / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # readable summary
    lines = []
    ex = results["oracle_exhaustive"]
    lines.append("oracle_exhaustive cases=%d worst_window_mismatches=%d d133_mismatches=%d"
                 % (ex["cases"], ex["worst_window_mismatches"],
                    ex["d133_mismatches"]))
    for name, v in results["vectors"].items():
        orc = v["oracle"] or {}
        lines.append(
            "%-34s md1=%-10s contract=%-5s origPS=%-5s patchPS=%-5s "
            "origJoin=%-5s d133=%s oracleQ=%s floor=%s rate_ok=%s"
            % (name, v["md1_status"], v["arm_contract_ok"],
               v["orig_gate_accept"], v["patched_accept"],
               v["joined_orig_accept"],
               ("ERR" if isinstance(v["d133_delivery"], dict)
                and "error" in v["d133_delivery"] else
                ("floor=%s/rate=%s" % (v["d133_delivery"].get("floor"),
                                       v["d133_delivery"].get("rate_ok"))
                 if isinstance(v["d133_delivery"], dict) else "none")),
               orc.get("qualified"), orc.get("floor"), orc.get("rate_ok")))
    vac = results["vacuous"]
    lines.append("vacuous orig_accepts_empty=%s patched_denial=%r"
                 % (vac["orig_gate_accepts_empty"], vac["patched_empty_denial"]))
    for name, v in results["full_derive"].items():
        lines.append("derive %-28s failures=%d rows=%d first=%s"
                     % (name, v["failures"], v["rows"], v["first_failures"][:1]))
    dg = results["derived_gate"]
    lines.append("derived_gate rows=%d orig=(%s,%s) patched=(%s,%s,%r)"
                 % (dg["rows"], dg["orig_gate_accept"], dg["orig_worst"],
                    dg["patched_accepted"], dg["patched_worst"], dg["patched_denial"]))
    if "suite_compare" in results:
        sc = results["suite_compare"]
        lines.append("suite_compare orig_cases=%d patch_cases=%d decisions_equal=%s "
                     "orig_entries=%s patch_entries=%s censored=%s"
                     % (sc["orig_cases"], sc["patch_cases"], sc["decisions_equal"],
                        sc["orig_entries"], sc["patch_entries"], sc["censored_cases"]))
    (HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
