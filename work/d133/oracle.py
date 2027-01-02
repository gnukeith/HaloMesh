"""Independent paired-trial oracle (L1/L2 host). All times are local integer ns.

Canonical metric: matched completed tokens / complete elapsed (arrival of first
attempt -> complete of final stop attempt), plus events.md delivery gate.
Naive pooled-token and rollback-credit rivals are computed for contrast.
"""
from math import exp, log, sqrt, inf
from statistics import mean

SECOND = 1_000_000_000
WIDTH = 10 * SECOND
FLOOR = 400
RATE_PER_SEC = 40
SMALL = 0.02
MIN_PAIRS = 5
SMALL_PAIRS = 10

T95 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
       6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
       11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
       16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
       21: 2.0796, 22: 2.0739, 23: 2.0687, 24: 2.0639, 25: 2.0595,
       26: 2.0555, 27: 2.0518, 28: 2.0484, 29: 2.0452, 30: 2.0423}


class Invalid(ValueError):
    """Incomplete, inconsistent or mismatched trial evidence."""


def need(ok, why):
    if not ok:
        raise Invalid(why)


def is_int(x):
    return type(x) is int


def tcrit(df):
    return T95.get(df, 1.96 if df > 30 else 12.7062)


def t_ci(mean_v, sd_v, n):
    if n < 2:
        return -inf, inf
    se = sd_v / sqrt(n)
    return mean_v - tcrit(n - 1) * se, mean_v + tcrit(n - 1) * se


def delivery(ticks, start, end, width=WIDTH, floor=FLOOR, rate=RATE_PER_SEC):
    """events.md window audit: half-open [s,s+width), right edge at t+1 ns."""
    need(all(is_int(x) for x in (start, end, width)) and 0 <= start < end
         and width > 0, "interval")
    need(all(is_int(t) and start <= t < end for t in ticks)
         and all(a <= b for a, b in zip(ticks, ticks[1:])), "ticks")
    from bisect import bisect_left
    last = end - width
    if start <= last:
        edges = {start, last} | {t + 1 for t in ticks if t < last}
        lo = min(bisect_left(ticks, e + width) - bisect_left(ticks, e)
                 for e in edges)
    else:
        lo = None
    gaps = sorted(b - a for a, b in zip(ticks, ticks[1:]))
    p99 = gaps[(99 * len(gaps) - 1) // 100] if gaps else None
    stall = max(b - a for a, b in zip((start, *ticks), (*ticks, end)))
    rate_ok = len(ticks) * SECOND >= rate * (end - start)
    return {
        "floor": lo, "censored": lo is None,
        "floor_ok": None if lo is None else lo >= floor,
        "rate_ok": rate_ok, "p99_ns": p99, "stall_ns": stall,
        "tokens": len(ticks), "span_ns": end - start,
        "rate_ok_num": len(ticks) * SECOND,
    }


def validate_run(r):
    for k in ("pair", "arm", "stream", "work_target", "status", "path",
              "arrival", "admit", "prefill_begin", "prefill_end",
              "active_begin", "active_end", "complete_time"):
        need(k in r, f"missing {k}")
    need(is_int(r["pair"]) and r["pair"] >= 0, "pair")
    need(r["arm"] in ("base", "candidate"), "arm")
    need(r["status"] in ("stop", "interrupted", "length", "cancel"), "status")
    need(isinstance(r["path"], str) and r["path"], "path")
    times = (r["arrival"], r["admit"], r["prefill_begin"], r["prefill_end"],
             r["active_begin"], r["active_end"], r["complete_time"])
    need(all(is_int(x) and x >= 0 for x in times), "times")
    need(r["arrival"] <= r["admit"] <= r["prefill_begin"] <= r["prefill_end"]
         <= r["active_begin"] <= r["active_end"] <= r["complete_time"], "order")
    for k in ("engine_ticks", "client_ticks"):
        need(isinstance(r.get(k), (list, tuple)), k)
        ts = r[k]
        need(all(is_int(t) and r["active_begin"] <= t <= r["active_end"]
                 for t in ts), k + " bounds")
        need(all(a <= b for a, b in zip(ts, ts[1:])), k + " order")
    need("callback_ticks" in r and isinstance(r["callback_ticks"], (list, tuple)),
         "callback_ticks")
    need(all(is_int(t) and r["active_begin"] <= t <= r["active_end"]
             for t in r["callback_ticks"]), "callback bounds")
    rb = r.get("rollback", ())
    need(isinstance(rb, (list, tuple)), "rollback")
    for x in rb:
        need(isinstance(x, dict) and all(is_int(x.get(k)) for k in
             ("start", "end", "restored")), "rollback row")
        need(r["active_end"] <= x["start"] <= x["end"] and x["restored"] >= 0,
             "rollback span")
    if "steps" in r:
        need(is_int(r["steps"]) and r["steps"] > 0, "steps")
    if "observation" in r:
        need(r["observation"] in ("client", "engine", "visible"), "observation")


def validate_campaign(c):
    need(isinstance(c, dict) and isinstance(c.get("runs"), list)
         and c["runs"], "campaign")
    for r in c["runs"]:
        validate_run(r)
    return c


def first_last_span(r):
    ts = r["client_ticks"]
    need(len(ts) >= 2 and ts[-1] > ts[0], "first_last span")
    return ts[-1] - ts[0]


def engine_speed(r):
    ts = r["engine_ticks"]
    need(len(ts) >= 2 and ts[-1] > ts[0], "engine span")
    return (len(ts) - 1) * SECOND / (ts[-1] - ts[0])


def stream_state(attempts, metric):
    """One stream's paired-arm summary across attempts (ordered by arrival)."""
    need(attempts, "empty arm")
    later = sorted(attempts, key=lambda r: (r["arrival"], r["active_begin"]))
    for a, b in zip(later, later[1:]):
        need(b["arrival"] >= a["complete_time"] or b["arrival"] >= a["active_end"],
             "overlapping attempts")
        need(a["status"] != "stop", "attempt after complete")
    last = later[-1]
    work = last["work_target"]
    need(all(r["work_target"] == work for r in later), "work target drift")
    complete = (last["status"] == "stop"
                and len(last["client_ticks"]) == work
                and all(r["status"] == "interrupted" for r in later[:-1]))
    if metric == "client":
        elapsed = last["complete_time"] - later[0]["arrival"]
        need(elapsed > 0, "elapsed")
        speed = work * SECOND / elapsed
    elif metric == "engine":
        speed = engine_speed(last)
        elapsed = None
    elif metric == "visible":
        need(len(last["client_ticks"]) == work, "visible work")
        elapsed = last["client_ticks"][0] - later[0]["arrival"]
        need(elapsed > 0, "visible elapsed")
        speed = work * SECOND / elapsed
    else:
        raise Invalid("metric")
    # delivery uses final delivery ticks, but full wall from first active_begin
    start = later[0]["active_begin"]
    end = last["active_end"]
    ticks = last["client_ticks"]
    need(all(start <= t <= end for t in ticks), "delivery ticks")
    d = delivery(ticks, start, end)
    d["complete"] = complete
    d["attempts"] = len(later)
    d["interrupted"] = len(later) - 1
    return {"work": work, "elapsed_ns": elapsed, "speed": speed,
            "path": last["path"], "steps": last.get("steps"),
            "delivery": d, "complete": complete, "last": last,
            "raw_ticks": sum(len(r["client_ticks"]) for r in later),
            "active_ns": sum(r["active_end"] - r["active_begin"] for r in later),
            "restored": sum(x["restored"] for r in later for x in r.get("rollback", ())),
            "obs": {r.get("observation") for r in later}}


def repeat_rows(campaign):
    """Group attempts into (pair, arm, stream) -> attempts."""
    rows = {}
    for r in campaign["runs"]:
        key = (r.get("epoch", 1), r["pair"], r["arm"], r["stream"])
        rows.setdefault(key, []).append(r)
    return rows


def balanced(campaign, metric="client", min_pairs=MIN_PAIRS,
             small_pairs=SMALL_PAIRS, small=SMALL):
    validate_campaign(campaign)
    rows = repeat_rows(campaign)
    arms = {}
    for (ep, pair, arm, stream), atts in rows.items():
        arms.setdefault((ep, pair), {}).setdefault(arm, {})[stream] = atts
    ds, issues, delivery_issues, valid = [], [], [], []
    delivery_ok = True
    per_pair = []
    for (ep, pair), by_arm in sorted(arms.items()):
        if set(by_arm) != {"base", "candidate"}:
            issues.append(f"pair {pair}: missing arm {sorted(set(by_arm))}")
            continue
        bs = by_arm["base"]
        cs = by_arm["candidate"]
        if set(bs) != set(cs):
            issues.append(f"pair {pair}: stream set mismatch {sorted(bs)} vs {sorted(cs)}")
            continue
        pds = []
        ok = True
        for s in sorted(bs):
            try:
                b = stream_state(bs[s], metric)
                c = stream_state(cs[s], metric)
            except Invalid as e:
                issues.append(f"pair {pair} stream {s}: {e}")
                ok = False
                continue
            if b["path"] != c["path"]:
                issues.append(f"pair {pair} stream {s}: path {b['path']}!={c['path']}")
                ok = False
            if b["obs"] != c["obs"]:
                issues.append(f"pair {pair} stream {s}: observation {b['obs']}!={c['obs']}")
                ok = False
            if not (b["obs"] <= {None, metric} and c["obs"] <= {None, metric}):
                issues.append(f"pair {pair} stream {s}: label {b['obs']}/{c['obs']} "
                              f"!= {metric}")
                ok = False
            if b["work"] != c["work"]:
                issues.append(f"pair {pair} stream {s}: work {b['work']}!={c['work']}")
                ok = False
            if not (b["complete"] and c["complete"]):
                issues.append(f"pair {pair} stream {s}: incomplete "
                              f"(base={b['complete']},cand={c['complete']})")
                ok = False
            for side, st in (("base", b), ("cand", c)):
                dd = st["delivery"]
                if not dd["rate_ok"] or (dd["floor"] is not None and dd["floor"] < FLOOR):
                    delivery_ok = False
                    delivery_issues.append(f"pair {pair} stream {s} {side}: delivery "
                                           f"floor={dd['floor']} rate_ok={dd['rate_ok']}")
            if not ok:
                continue
            pds.append(log(c["speed"] / b["speed"]))
            valid.append((pair, s, b, c))
        if ok and pds:
            d = mean(pds)
            ds.append(d)
            per_pair.append({"pair": pair, "d_log": d,
                             "ratio": exp(d), "streams": len(pds)})
    out = {"n_pairs": len(ds), "issues": issues,
           "delivery_issues": delivery_issues, "delivery_ok": delivery_ok,
           "valid_pairs": len(per_pair)}
    if ds:
        m = mean(ds)
        sd = sqrt(sum((x - m) ** 2 for x in ds) / (len(ds) - 1)) if len(ds) > 1 else 0.0
        lo, hi = t_ci(m, sd, len(ds))
        ratio = exp(m)
        out.update({"ratio": ratio, "ci": [exp(lo), exp(hi)],
                    "mean_log": m, "sd_log": sd, "small": abs(ratio - 1) < small,
                    "per_pair": per_pair})
    stats_ok = len(ds) >= min_pairs and not issues and delivery_ok
    out["adequate"] = stats_ok
    reason = []
    if len(ds) < min_pairs:
        reason.append(f"n_pairs={len(ds)}<{min_pairs}")
    if issues:
        reason.append("evidence_mismatch")
    if not delivery_ok:
        reason.append("delivery_gate")
    if ds and abs(out["ratio"] - 1) < small and len(ds) < small_pairs:
        reason.append(f"small_effect_needs_{small_pairs}_pairs")
    if reason:
        out["verdict"] = "rejected"
        out["reasons"] = reason
        return out
    if out["ci"][0] > 1.0:
        out["verdict"] = "faster"
    elif out["ci"][1] < 1.0:
        out["verdict"] = "slower"
    else:
        out["verdict"] = "inconclusive"
    out["qualified"] = out["verdict"] in ("faster", "slower")
    return out


def _pooled(samples, points=None):
    """samples: arm -> (tokens, span_ns, [(n, speed)]) -> pooled + iid CI."""
    res = {}
    for arm, (tok, span, levels) in samples.items():
        n = sum(c for c, _ in levels)
        varmean = None
        if n > 0:
            ml = sum(c * log(v) for c, v in levels) / n
            if n > 1:
                ss = sum(c * (log(v) - ml) ** 2 for c, v in levels)
                varmean = ss / (n - 1)
            else:
                varmean = 0.0
        res[arm] = {"tokens": tok, "span_ns": span,
                    "point": tok * SECOND / span if span > 0 else None,
                    "n": n, "mean_log": ml if n else None,
                    "var": varmean}
    r = {}
    if res["base"]["point"] and res["candidate"]["point"]:
        r["point_ratio"] = res["candidate"]["point"] / res["base"]["point"]
        nb, nc = res["base"]["n"], res["candidate"]["n"]
        if nb and nc and nb > 1 and nc > 1:
            d = res["candidate"]["mean_log"] - res["base"]["mean_log"]
            se2 = res["base"]["var"] / nb + res["candidate"]["var"] / nc
            se = sqrt(max(se2, 0.0))
            if se == 0.0:
                lo = hi = d
            else:
                lo, hi = d - 1.96 * se, d + 1.96 * se
            r.update({"tok_ratio": exp(d), "tok_ci": [exp(lo), exp(hi)],
                      "z": (d / se) if se > 0 else (inf if d > 0 else (-inf if d < 0 else 0.0)),
                      "n": [nb, nc]})
            if exp(lo) > 1:
                r["verdict"] = "faster_significant"
            elif exp(hi) < 1:
                r["verdict"] = "slower_significant"
            else:
                r["verdict"] = "inconclusive"
        else:
            r["verdict"] = "insufficient"
    else:
        r["verdict"] = "insufficient"
    r["arms"] = res
    return r


def pooled(campaign, mode="first_last", rollback_credit=False):
    """Naive attempt-level pool. mode in engine/first_last/active/steps."""
    validate_campaign(campaign)
    samples = {a: [0, 0, []] for a in ("base", "candidate")}
    for r in campaign["runs"]:
        arm = r["arm"]
        restored = sum(x["restored"] for x in r.get("rollback", ())) if rollback_credit else 0
        if mode == "engine":
            ts = r["engine_ticks"]
            if len(ts) < 2:
                continue
            span = ts[-1] - ts[0]
            n = len(ts) - 1
        else:
            ts = r["client_ticks"]
            n = len(ts)
            if n < 2:
                continue
            if mode == "first_last":
                span = ts[-1] - ts[0]
            elif mode == "active":
                span = r["active_end"] - r["active_begin"]
            elif mode == "steps":
                need("steps" in r, "steps missing")
                n = r["steps"]
                span = ts[-1] - ts[0]
            else:
                raise Invalid("mode")
            need(span > 0, "span")
        tokens = n + restored
        if tokens <= 0:
            continue
        speed = tokens * SECOND / span
        s = samples[arm]
        s[0] += tokens
        s[1] += span
        s[2].append((tokens, speed))
    return _pooled({k: tuple(v) for k, v in samples.items()})


def arm_token_report(bal):
    """Independent unpaired two-sample test over repeat-level arm speeds."""
    if "per_pair" not in bal:
        return None
    return bal["per_pair"]


def compare_campaign(campaign, metric="client"):
    b = balanced(campaign, metric=metric)
    return {
        "metric": metric,
        "balanced": b,
        "naive_engine": pooled(campaign, "engine"),
        "naive_first_last": pooled(campaign, "first_last"),
        "naive_active": pooled(campaign, "active"),
        "rollback_credit": pooled(campaign, "active", rollback_credit=True),
        "rollback_first_last": pooled(campaign, "first_last", rollback_credit=True),
    }


def unpaired_runs(campaign, metric="client"):
    """Treat each run's speed as independent (ignores pair common mode)."""
    validate_campaign(campaign)
    rows = repeat_rows(campaign)
    vals = {"base": [], "candidate": []}
    for (ep, pair, arm, stream), atts in rows.items():
        st = stream_state(atts, metric)
        if st["complete"]:
            vals[arm].append(log(st["speed"]))
    if len(vals["base"]) < 2 or len(vals["candidate"]) < 2:
        return {"verdict": "insufficient", "n": [len(vals["base"]), len(vals["candidate"])]}
    mb, mc = mean(vals["base"]), mean(vals["candidate"])
    vb = sum((x - mb) ** 2 for x in vals["base"]) / (len(vals["base"]) - 1)
    vc = sum((x - mc) ** 2 for x in vals["candidate"]) / (len(vals["candidate"]) - 1)
    se = sqrt(vb / len(vals["base"]) + vc / len(vals["candidate"]))
    d = mc - mb
    lo, hi = (d, d) if se == 0 else (d - 1.96 * se, d + 1.96 * se)
    v = ("faster_significant" if exp(lo) > 1 else
         "slower_significant" if exp(hi) < 1 else "inconclusive")
    return {"ratio": exp(d), "ci": [exp(lo), exp(hi)], "z": d / se if se else None,
            "n": [len(vals["base"]), len(vals["candidate"])], "verdict": v}
