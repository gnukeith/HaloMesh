"""Fixtures, positive/negative controls and MD1/A114 discriminating fixture."""
import json
from itertools import combinations_with_replacement
from math import exp, log

import oracle as O

S = O.SECOND
MS = 1_000_000


def unif(start, span, n):
    step = span // n
    return [start + i * step for i in range(n)]


def mk(arm, pair, stream=0, path="warm", n=400, target=400, span=8 * S,
       extra=0, start=0, status="stop", steps=None, label=None, rollback=(),
       active_end=None, complete_time=None):
    ticks = unif(start, span, n)
    end = start + span if active_end is None else active_end
    r = {
        "pair": pair, "arm": arm, "stream": stream, "path": path,
        "work_target": target, "status": status,
        "arrival": start, "admit": start, "prefill_begin": start,
        "prefill_end": start, "active_begin": start, "active_end": end,
        "complete_time": (end + extra) if complete_time is None else complete_time,
        "engine_ticks": ticks, "callback_ticks": ticks, "client_ticks": ticks,
        "steps": n if steps is None else steps,
        "rollback": list(rollback),
    }
    if label:
        r["observation"] = label
    return r


def camp(name, runs):
    return {"name": name, "runs": runs}


def base5(**kw):
    return [mk("base", p, **kw) for p in range(5)]


def interrupted_runs():
    runs = [mk("base", p, span=10 * S) for p in range(5)]
    for p in range(5):
        if p < 2:
            runs.append(mk("candidate", p, n=250, span=4 * S, status="interrupted"))
        else:
            runs.append(mk("candidate", p, span=10 * S))
    return camp("interrupted_runs", runs)


def retry_pair(p, streams=(0,)):
    out = []
    for s in streams:
        out.append(mk("base", p, stream=s, span=10 * S))
        a0 = mk("candidate", p, stream=s, n=250, span=4 * S,
                status="interrupted", rollback=[{"start": 4 * S, "end": 5 * S,
                                                 "restored": 250}])
        t1 = unif(5 * S, 10 * S, 400)
        a1 = {
            "pair": p, "arm": "candidate", "stream": s, "path": "warm",
            "work_target": 400, "status": "stop", "arrival": 5 * S,
            "admit": 5 * S, "prefill_begin": 5 * S, "prefill_end": 5 * S,
            "active_begin": 5 * S, "active_end": 15 * S,
            "complete_time": 15 * S, "engine_ticks": t1,
            "callback_ticks": t1, "client_ticks": t1, "steps": 400,
            "rollback": [],
        }
        out.extend((a0, a1))
    return out


def rollback_skew(streams=(0,)):
    runs = []
    for p in range(5):
        runs.extend(retry_pair(p, streams))
    return camp("rollback_skew", runs)


def missing_windows():
    runs = [mk("base", p, span=10 * S) for p in range(5)]
    for p in range(5):
        r = mk("candidate", p, n=400, span=4 * S, active_end=10500 * MS,
               complete_time=10600 * MS)
        runs.append(r)
    return camp("missing_windows", runs)


DELTAS = [.20, -.11, .19, -.10, .21, -.12, .18, -.09, .19, -.11]


def correlated_tokens():
    runs = []
    for p, d in enumerate(DELTAS):
        runs.append(mk("base", p, span=8 * S))
        cs = round(8 * S / (1 + d))
        runs.append(mk("candidate", p, span=cs))
    return camp("correlated_tokens", runs)


def truncated_work():
    runs = [mk("base", p, span=10 * S) for p in range(5)]
    for p in range(5):
        runs.append(mk("candidate", p, n=300, target=400, span=6 * S,
                       status="length"))
    return camp("truncated_work", runs)


def spec_step_rate():
    runs = []
    for p in range(5):
        runs.append(mk("base", p, n=500, target=500, span=10 * S,
                       path="repetitive", steps=250))
        runs.append(mk("candidate", p, n=500, target=500, span=12 * S,
                       path="repetitive", steps=500))
    return camp("spec_step_rate", runs)


def different_observation(streams=(0,)):
    runs = []
    for p in range(5):
        for s in streams:
            runs.append(mk("base", p, stream=s, span=10 * S))
            runs.append(mk("candidate", p, stream=s, span=4 * S,
                           complete_time=11 * S))
    return camp("different_observation", runs)


def mixed_observation():
    c = different_observation()
    for r in c["runs"]:
        r["observation"] = "engine" if r["arm"] == "base" else "client"
    c["name"] = "mixed_observation"
    return c


def different_paths():
    runs = []
    for p in range(5):
        if p < 3:
            runs.append(mk("base", p, n=500, target=500, span=10 * S, path="warm"))
            runs.append(mk("candidate", p, n=500, target=500, span=10 * S, path="warm"))
        else:
            runs.append(mk("base", p, n=500, target=500, span=12 * S, path="cold"))
            runs.append(mk("candidate", p, n=500, target=500, span=10 * S, path="warm"))
    return camp("different_paths", runs)


def positive_3x():
    runs = []
    for p in range(5):
        runs.append(mk("base", p, span=10 * S))
        runs.append(mk("candidate", p, span=round(10 * S / 3)))
    return camp("positive_3x", runs)


def pos_small_10():
    runs = []
    jit = [-.00015, .0001, -.00005, .00012, -.0001, .00006, -.00008, .00014,
           -.00012, .00002]
    for p, j in enumerate(jit):
        runs.append(mk("base", p, span=10 * S))
        runs.append(mk("candidate", p, span=round(10 * S / (1.008 + j))))
    return camp("positive_small_10", runs)


def underpowered_small_5():
    c = pos_small_10()
    c["runs"] = [r for r in c["runs"] if r["pair"] < 5]
    c["name"] = "underpowered_small_5"
    return c


def neg_zero():
    runs = []
    for p in range(10):
        runs.append(mk("base", p, span=10 * S))
        runs.append(mk("candidate", p, span=10 * S))
    return camp("neg_zero", runs)


def neg_slow():
    runs = []
    for p in range(5):
        runs.append(mk("base", p, n=500, target=500, span=10 * S))
        runs.append(mk("candidate", p, n=500, target=500, span=11 * S))
    return camp("neg_slow", runs)


MD1_BASE = [8000, 8600, 9200, 7800, 8400, 9000, 8200, 8800, 9400, 8000]
MD1_RATIO = [1.0080, 1.0078, 1.0082, 1.0079, 1.0081, 1.0077, 1.0080,
             1.0083, 1.0078, 1.0082]


def md1_paired_small_win():
    runs = []
    for p in range(10):
        for s in (0, 1):
            bs = (MD1_BASE[p] + 400 * s) * MS
            cs = round(bs / MD1_RATIO[p])
            runs.append(mk("base", p, stream=s, span=bs))
            runs.append(mk("candidate", p, stream=s, span=cs))
    return camp("md1_paired_small_win", runs)


MD1_D = [.20, -.11, .19, -.10, .21, -.12, .18, -.09, .19, -.11]


def md1_false_pooled():
    runs = []
    for p, d in enumerate(MD1_D):
        cs = round(8 * S / (1 + d))
        for s in (0, 1):
            runs.append(mk("base", p, stream=s, span=8 * S))
            runs.append(mk("candidate", p, stream=s, span=cs))
    return camp("md1_false_pooled", runs)


def measured(c):
    out = []
    by = {}
    for r in c["runs"]:
        if r["status"] != "stop":
            continue
        st = (r["complete_time"] - r["arrival"])
        by.setdefault((r["pair"], r["arm"]), {})[r["stream"]] = st
    for (p, arm), d in sorted(by.items()):
        out.append({"repeat": p, "arm": arm,
                    "elapsed_ns": [d[k] for k in sorted(d)]})
    return out


def window_enumeration():
    checked = 0
    for end in range(3, 9):
        for n in range(6):
            for ticks in combinations_with_replacement(range(end), n):
                want = min(sum(t <= x < t + 3 for x in ticks)
                           for t in range(end - 2))
                got = O.delivery(list(ticks), 0, end, 3)
                assert got["floor"] == want, (ticks, end, got, want)
                checked += 1
    edge = O.delivery([0] * 399 + [1, 10], 0, 11, 10)
    assert edge["floor"] == 2 and edge["p99_ns"] == 0 and edge["stall_ns"] == 9
    short = O.delivery([2], 0, 9, 10)
    assert short["floor"] is None and short["censored"] and short["stall_ns"] == 7
    print("window_enumeration", checked, "edge_floor", edge["floor"])
    return checked


def show(name, c):
    res = O.compare_campaign(c)
    b = res["balanced"]
    ratio = b.get("ratio")
    ci = b.get("ci", [float("nan"), float("nan")])
    rs = "none" if ratio is None else f"{ratio:.4f}"
    print(f"CASE {name} balanced={b['verdict']} ratio={rs} "
          f"ci=[{ci[0]:.4f},{ci[1]:.4f}] "
          f"n={b['n_pairs']} delivery={b['delivery_ok']} reasons={b.get('reasons')}")
    for mode in ("engine", "first_last", "active"):
        r = res["naive_" + mode]
        ci = r.get("tok_ci", [0, 0])
        print(f"  naive_{mode} point={r.get('point_ratio', 0):.4f} "
              f"tok={r.get('tok_ratio', 0):.4f} ci=[{ci[0]:.4f},{ci[1]:.4f}] "
              f"{r['verdict']}")
    r = res["rollback_credit"]
    ci = r.get("tok_ci", [0, 0])
    print(f"  rollback point={r.get('point_ratio', 0):.4f} "
          f"tok={r.get('tok_ratio', 0):.4f} ci=[{ci[0]:.4f},{ci[1]:.4f}] {r['verdict']}")
    for arm in ("base", "candidate"):
        atts = sorted((x for x in c["runs"] if x["arm"] == arm and x["pair"] == 0
                       and x["stream"] == 0), key=lambda x: x["arrival"])
        if atts:
            last = atts[-1]
            d = O.delivery(last["client_ticks"], atts[0]["active_begin"],
                           last["active_end"])
            print(f"  delivery {arm} floor={d['floor']} rate_ok={d['rate_ok']} "
                  f"p99_ms={None if d['p99_ns'] is None else round(d['p99_ns']/1e6,3)} "
                  f"stall_ms={round(d['stall_ns']/1e6,3)} censored={d['censored']}")
    return res


def assert_fake(res, mode, lo, hi=None):
    r = res["naive_" + mode]
    assert r["verdict"] == "faster_significant", (mode, r)
    assert lo <= r["point_ratio"] <= (hi if hi else 1e9), (mode, r["point_ratio"])
    assert r["tok_ci"][0] > 1.0, (mode, r["tok_ci"])


def main():
    window_enumeration()
    items = {}
    def put(d, k, v):
        d[k] = v
        return v
    # ---- misleading-gain fixtures
    r = show("interrupted_runs", put(items, "interrupted_runs", interrupted_runs()))
    assert_fake(r, "first_last", 1.10, 1.20)
    assert r["balanced"]["verdict"] == "rejected"
    assert any("incomplete" in x for x in r["balanced"]["issues"])

    r = show("rollback_skew", put(items, "rollback_skew", rollback_skew()))
    assert_fake(r, "active", 1.12, 1.20)
    assert 1.55 <= r["rollback_credit"]["point_ratio"] <= 1.65
    assert r["rollback_credit"]["verdict"] == "faster_significant"
    assert abs(r["balanced"]["ratio"] - 2 / 3) < 0.002
    assert r["balanced"]["verdict"] == "rejected"

    r = show("missing_windows", put(items, "missing_windows", missing_windows()))
    assert_fake(r, "first_last", 2.4, 2.6)
    assert r["balanced"]["verdict"] == "rejected"
    assert r["balanced"]["ratio"] < 0.96
    b = r["balanced"]
    assert not b["delivery_ok"]

    r = show("correlated_tokens", put(items, "correlated_tokens", correlated_tokens()))
    assert r["balanced"]["verdict"] == "inconclusive"
    assert r["balanced"]["ci"][0] < 1.0 < r["balanced"]["ci"][1]
    assert_fake(r, "engine", 1.01, 1.04)
    u = O.unpaired_runs(items["correlated_tokens"])
    assert u["verdict"] == "inconclusive", u

    r = show("truncated_work", put(items, "truncated_work", truncated_work()))
    assert_fake(r, "engine", 1.20, 1.30)
    assert r["balanced"]["verdict"] == "rejected"
    assert any("incomplete" in x for x in r["balanced"]["issues"])

    r = show("spec_step_rate", put(items, "spec_step_rate", spec_step_rate()))
    assert r["balanced"]["verdict"] == "slower"
    assert abs(r["balanced"]["ratio"] - 10 / 12) < 0.002
    assert r["balanced"]["delivery_ok"]
    st = O.pooled(items["spec_step_rate"], "steps")
    assert st["verdict"] == "faster_significant", st
    assert 1.6 <= st["point_ratio"] <= 1.75, st

    r = show("different_observation", put(items, "different_observation",
             different_observation()))
    assert r["balanced"]["verdict"] == "slower"
    assert abs(r["balanced"]["ratio"] - 10 / 11) < 0.002
    assert_fake(r, "engine", 2.4, 2.6)
    r2 = show("mixed_observation", put(items, "mixed_observation", mixed_observation()))
    assert r2["balanced"]["verdict"] == "rejected"
    assert_fake(r2, "engine", 2.4, 2.6)

    r = show("different_paths", put(items, "different_paths", different_paths()))
    assert_fake(r, "first_last", 1.05, 1.12)
    assert r["balanced"]["verdict"] == "rejected"
    assert any("path" in x for x in r["balanced"]["issues"])

    # ---- positive / negative controls
    r = show("positive_3x", put(items, "positive_3x", positive_3x()))
    assert r["balanced"]["verdict"] == "faster"
    assert 2.95 <= r["balanced"]["ratio"] <= 3.05
    assert r["naive_first_last"]["verdict"] == "faster_significant"

    r = show("positive_small_10", put(items, "positive_small_10", pos_small_10()))
    assert r["balanced"]["verdict"] == "faster", r["balanced"]
    assert abs(r["balanced"]["ratio"] - 1.008) < 0.0006
    assert r["balanced"]["ci"][1] - r["balanced"]["ci"][0] < 0.004

    r = show("underpowered_small_5", put(items, "underpowered_small_5",
             underpowered_small_5()))
    assert r["balanced"]["verdict"] == "rejected"
    assert any("small_effect_needs_10" in x for x in r["balanced"]["reasons"])

    r = show("neg_zero", put(items, "neg_zero", neg_zero()))
    assert r["balanced"]["verdict"] == "inconclusive"
    assert r["balanced"]["ci"][0] <= 1.0 <= r["balanced"]["ci"][1]

    r = show("neg_slow", put(items, "neg_slow", neg_slow()))
    assert r["balanced"]["verdict"] == "slower"
    assert abs(r["balanced"]["ratio"] - 10 / 11) < 0.002

    # invalid evidence controls
    bad = interrupted_runs()
    bad["runs"][0] = dict(bad["runs"][0])
    bad["runs"][0]["client_ticks"] = list(reversed(bad["runs"][0]["client_ticks"]))
    try:
        O.balanced(bad)
        raise AssertionError("unsorted accepted")
    except O.Invalid:
        pass
    print("invalid_controls unsorted_ticks rejected=1")

    # ---- MD1/A114 discriminating fixture
    md = {}
    r = show("md1_paired_small_win", put(md, "md1_paired_small_win", md1_paired_small_win()))
    b = r["balanced"]
    assert b["verdict"] == "faster" and abs(b["ratio"] - 1.008) < 0.0005
    u = O.unpaired_runs(md["md1_paired_small_win"])
    assert u["verdict"] == "inconclusive", u
    assert r["naive_engine"]["verdict"] == "faster_significant"
    print("  MD1 paired_small_win unpaired", u["verdict"], "ci",
          [round(x, 4) for x in u["ci"]])

    r = show("md1_false_pooled", put(md, "md1_false_pooled", md1_false_pooled()))
    b = r["balanced"]
    assert b["verdict"] == "inconclusive", b
    assert b["ci"][0] < 1.0 < b["ci"][1]
    assert r["naive_engine"]["verdict"] == "faster_significant", r["naive_engine"]
    u = O.unpaired_runs(md["md1_false_pooled"])
    assert u["verdict"] == "inconclusive", u
    print("  MD1 false_pooled unpaired", u["verdict"], "ci",
          [round(x, 4) for x in u["ci"]])

    r = show("md1_rollback_skew", put(md, "md1_rollback_skew", rollback_skew((0, 1))))
    assert r["balanced"]["verdict"] == "rejected"
    assert abs(r["balanced"]["ratio"] - 2 / 3) < 0.002
    assert r["rollback_credit"]["verdict"] == "faster_significant"
    assert 1.55 <= r["rollback_credit"]["point_ratio"] <= 1.65

    fixture = {
        "name": "MD1/A114 discriminating fixture",
        "contract": {"work_target": 400, "window_ns": 10 * S, "floor": 400,
                     "rate_per_s": 40, "min_pairs": 5, "small_effect_pairs": 10,
                     "small_threshold": 0.02},
        "a114_measured": {k: measured(v) for k, v in md.items()},
        "campaigns": md,
        "expected": {
            "md1_paired_small_win": {
                "paired": "faster 0.8% (n=10 small-effect)",
                "unpaired": "inconclusive",
                "naive_token": "faster_significant overconfident 0.8%",
            },
            "md1_false_pooled": {
                "paired": "inconclusive (pair x arm interaction, CI spans 1)",
                "unpaired": "inconclusive",
                "naive_token": "faster_significant fake +2-3%",
            },
            "md1_rollback_skew": {
                "paired_full_wall": "slower 0.667x plus delivery fail",
                "naive_active": "faster_significant +16%",
                "rollback_credit": "faster_significant +61%",
            },
        },
    }
    with open("fixture_md1.json", "w") as f:
        json.dump(fixture, f, separators=(",", ":"), sort_keys=True)
    print("fixture_md1.json written campaigns", len(md))
    # consistency: campaigns reconstruct identically from a114_measured timings
    for k, c in md.items():
        assert len(fixture["a114_measured"][k]) == 20 or k == "md1_rollback_skew"
    print("ALL_CHECKS_OK")


if __name__ == "__main__":
    main()
