#!/usr/bin/env python3
"""Validate q06 shared weight staging across ragged real chain metadata.

Runs the fixed source-bound control-flow simulator from q06_counter.py on the
actual restored q06, q05, stock and deliberately faulty variants. Covers:
  * every real launch shape (First/Second, Shared/routed, Rows 16/32/64,
    padded/compact_bk128/compact_bk64) where applicable,
  * all ragged chain lengths from grouped.hpp host metadata (1 and 2),
  * phased panels (kept per-entry) vs non-phased panels (shared once),
  * CTA logical LDS/global byte accounting cross-checked against simulator
    event counts,
  * both prior negative controls (missing K-step retire barrier and omitted
    if constexpr (C == 0) staging guard) plus the chain-entry retire barrier.
Exit 0 only if every check passes.
"""
import argparse
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q06_counter as C  # noqa: E402

EPS = 1e-9


def near(a, b):
    return abs(a - b) < EPS


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def k_barriers(events, length):
    return sum(1 for e in events if e["kind"] == "barrier" and e["region"] == "k") / float(length)


def byte_model(env, length, kind):
    """CTA logical bytes and representative-thread event expectations.

    Each stage_plane call writes 68 * bn * depth LDS bytes across the CTA
    (BfTile data 64 B/row/slot + 4 B scale, verified in stage_weight).
    Each stage_activations call writes 68 * Rows * depth LDS bytes.
    Each fetch_weight call loads one 16-byte uint4 from global memory.
    """
    bn = int(env["bn"])
    workers = int(env["workers"])
    loaders = int(env["loaders"])
    loads = int(env["loads"])
    depth = int(env["depth"])
    projections = int(env["projections"])
    blocks = int(env["blocks"])
    Rows = int(env["Rows"])
    phased = bool(env["phased_weights"])
    steps = -(-blocks // depth)
    active = min(workers, bn * loaders)
    if active * loads != bn * loaders:
        raise C.Unknown("active*loads %d != bn*loaders %d" % (active * loads, bn * loaders))
    length_eff = 1 if kind == "stock" else length
    if kind == "stock":
        weight_calls = steps * projections
        act_calls = steps
    elif kind == "q05":
        weight_calls = steps * length_eff * projections
        act_calls = steps * length_eff
    elif kind == "q06":
        weight_calls = steps * (length_eff if phased else 1) * projections
        act_calls = steps * length_eff
    else:
        raise C.Unknown("byte kind %s" % kind)
    fetch_panel_calls = steps
    weight_calls_tile = weight_calls / float(length_eff)
    act_calls_tile = act_calls / float(length_eff)
    fetch_panels_tile = fetch_panel_calls / float(length_eff)
    return {
        "steps": steps,
        "bn": bn,
        "depth": depth,
        "Rows": Rows,
        "projections": projections,
        "loads": loads,
        "active_threads": active,
        "phased": phased,
        "weight_stage_plane_calls_per_tile": weight_calls_tile,
        "act_stage_calls_per_tile": act_calls_tile,
        "fetch_panel_calls_per_tile": fetch_panels_tile,
        "weight_stage_weight_calls_per_tile": weight_calls_tile * active * loads,
        "fetch_weight_calls_per_tile": fetch_panels_tile * projections * active * loads,
        "weight_lds_bytes_per_tile": weight_calls_tile * 68 * bn * depth,
        "act_lds_bytes_per_tile": act_calls_tile * 68 * Rows * depth,
        "lds_stage_bytes_per_tile": (weight_calls_tile * 68 * bn * depth +
                                     act_calls_tile * 68 * Rows * depth),
        "global_fetch_bytes_per_tile": fetch_panels_tile * projections * active * loads * 16,
        "expected_stage_events": weight_calls_tile * loads,
        "expected_fetch_events": fetch_panels_tile * projections * loads,
        "expected_act_events": steps * depth,
    }


def faulty_variants(q06_text, scratch):
    markers = {
        "q06-faulty-barrier": (
            "                if (z) sync_lds(); // retire the previous K step's panel reads\n",
            "", "remove K-step retire barrier"),
        "q06-faulty-entry-barrier": (
            "            if (C) sync_lds(); // retire the previous entry's activation reads\n",
            "", "remove chain-entry retire barrier"),
        "q06-faulty-stage": (
            "            if constexpr (C == 0) {\n",
            "            {\n", "omit stage-sharing guard"),
    }
    out = {}
    os.makedirs(scratch, exist_ok=True)
    for name, (old, new, why) in markers.items():
        if q06_text.count(old) != 1:
            raise C.Unknown("%s anchor count %d" % (name, q06_text.count(old)))
        path = os.path.join(scratch, name + ".hip")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(q06_text.replace(old, new, 1))
        out[name] = (path, why)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", required=True)
    ap.add_argument("--q06", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--k", type=int, default=5120)
    ap.add_argument("--hidden", type=int, default=4096)
    args = ap.parse_args()

    pin = os.path.abspath(args.pin)
    q06_path = os.path.abspath(args.q06)
    panel = C.panel_values(pin)
    rule = C.panel_depth_rule(pin)

    meta_path = os.path.abspath(args.meta)
    meta = [json.loads(line) for line in open(meta_path, encoding="utf-8") if line.strip()]
    by_key = {(r["name"], r["kind"], r["chain"]): r for r in meta}
    scenarios = {}
    for r in meta:
        if r["kind"] == "routed":
            scenarios[r["name"]] = (r["m"], r["experts"], r["rows"])

    failures = []

    def check(cond, msg):
        if not cond:
            failures.append(msg)

    # Expected ragged metadata values, computed from grouped.hpp's rules.
    expected_meta = {
        ("r16_ragged", "routed", 2): (16, 22, 16, 10, 6, 3),
        ("r32_ragged", "routed", 2): (32, 22, 16, 10, 6, 3),
        ("r64_ragged", "routed", 2): (64, 18, 12, 6, 6, 1),
        ("r32_ragged", "shared", 2): (None, 2, 1, 0, 1, 1),
        ("r64_ragged", "shared", 2): (None, 3, 2, 1, 1, 0),
        ("r16_ragged", "shared", 2): (None, 1, 1, 1, 0, 0),
    }
    for key, (rows, tiles, heads, len1, len2, ragged_len2) in expected_meta.items():
        r = by_key.get(key)
        check(r is not None, "missing host metadata %s" % (key,))
        if r is None:
            continue
        if rows is not None:
            check(r["rows"] == rows, "host metadata rows %s != %s" % (key, rows))
        check(r["tiles"] == tiles, "host metadata tiles %s != %s" % (key, tiles))
        check(r["heads"] == heads, "host metadata heads %s != %s" % (key, heads))
        check(r["len1"] == len1 and r["len2"] == len2,
              "host metadata chain lengths %s != %s/%s" % (key, len1, len2))
        check(r["ragged_len2"] == ragged_len2,
              "host metadata ragged length-2 heads %s != %s" % (key, ragged_len2))
    for r in meta:
        if r["chain"] == 1:
            check(r["heads"] == r["tiles"] and r["len1"] == r["tiles"] and r["len2"] == 0,
                  "chain=1 metadata not all length-1 %s" % (r,))

    q06_text = open(q06_path, encoding="utf-8").read()
    variants = {
        "stock": (os.path.join(pin, "base/hip/linear.hip"), "pinned stock"),
        "q05": (os.path.join(pin, "candidate/hip/linear.hip"), "pinned q05"),
        "q06": (q06_path, "restored q06"),
    }
    for name, (path, why) in faulty_variants(q06_text, os.path.abspath(args.scratch)).items():
        variants[name] = (path, why)

    variants_obj = {}
    for name, (path, why) in variants.items():
        v = C.Variant(name, path)
        v.panel_depth_rule = rule
        variants_obj[name] = v

    # Source assumption: panel fetch/stage lambdas contain no chain-entry symbols.
    forbidden = re.compile(r"\b(?:chain|src|length|C)\b")
    for lam in ("stage_plane", "fetch_plane", "fetch_panel"):
        body = variants_obj["q06"].lambdas[lam][0]
        check(not forbidden.search(body),
              "q06 %s body mentions chain-entry symbol: %r" % (lam, forbidden.findall(body)))
    check("auto w = expert<Shared>(p, chain[0].id);" in q06_text,
          "w expert selection is not chain[0]-only")
    sched_q05 = variants_obj["q05"].schedule.strip()
    sched_q06 = variants_obj["q06"].schedule.strip()
    check(sched_q05 == sched_q06, "grouped_schedule changed between q05 and q06")

    # Cache simulations by source/config/chain/length.
    cache = {}

    def simulate(vname, cfg, chain, length):
        key = (vname, cfg["First"], cfg["Shared"], cfg["Rows"], cfg["Layout"], chain, length)
        if key in cache:
            return cache[key]
        v = variants_obj[vname]
        chain_instantiated = C.chain_for(v, cfg, panel) if vname != "stock" else 1
        check(chain_instantiated == chain,
              "%s chain instantiation %s != %s for %s" %
              (vname, chain_instantiated, chain, cfg))
        sim = C.Sim(v, cfg, chain, length, panel)
        events = sim.run()
        total, per_tile = C.summarize(events, length)
        out = {
            "per_tile": per_tile,
            "total": total,
            "hazards": [list(h) for h in C.hazards(events)],
            "k_barriers_per_tile": k_barriers(events, length),
            "env": {k: sim.env[k] for k in (
                "blocks", "depth", "projections", "loads", "bn", "workers",
                "loaders", "Rows", "phased_weights", "Chain")},
        }
        cache[key] = out
        return out

    results = {"shape": {"k": args.k, "hidden": args.hidden}, "configs": [], "failures": failures}
    results["host_metadata"] = {
        "path": os.path.relpath(meta_path),
        "sha256": sha256_file(meta_path),
        "records": len(meta),
    }
    results["source"] = {
        "q05_linear_sha256": sha256_file(variants["q05"][0]),
        "q06_linear_sha256": sha256_file(q06_path),
        "q06_counter_sha256": sha256_file(C.__file__),
        "q06_validate_sha256": sha256_file(__file__),
        "grouped_meta_sha256": sha256_file(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "grouped_meta.cpp")),
    }

    summary_rows = []
    for name, (m, experts, routed_rows) in scenarios.items():
        for First in (True, False):
            for Shared in (True, False):
                Rows = 64 if Shared else routed_rows
                layouts = ("padded", "compact_bk128") if Shared else (
                    "padded", "compact_bk128", "compact_bk64")
                kind = "shared" if Shared else "routed"
                for Layout in layouts:
                    chain = 2 if Layout == "padded" else 1
                    host = by_key.get((name, kind, chain))
                    if host is None:
                        check(False, "missing host record for %s %s chain %d" % (name, kind, chain))
                        continue
                    lengths = sorted(set(host["lengths"]))
                    check(bool(lengths), "no chain lengths for %s %s" % (name, kind))
                    for L in lengths:
                        cfg = dict(First=First, Shared=Shared, Rows=Rows, Layout=Layout,
                                   k=args.k, hidden=args.hidden)
                        tag = "%s/%s/%s/%s/rows%d/L%d" % (
                            name, "First" if First else "Second",
                            "Shared" if Shared else "Routed", Layout, Rows, L)
                        res = {}
                        for vname in ("stock", "q05", "q06", "q06-faulty-barrier",
                                      "q06-faulty-entry-barrier", "q06-faulty-stage"):
                            c_arg = 1 if vname == "stock" else chain
                            l_arg = 1 if vname == "stock" else L
                            res[vname] = simulate(vname, cfg, c_arg, l_arg)
                        s, q5, q6 = res["stock"], res["q05"], res["q06"]
                        fb = res["q06-faulty-barrier"]
                        fe = res["q06-faulty-entry-barrier"]
                        fs = res["q06-faulty-stage"]
                        env = q6["env"]
                        steps = -(-int(env["blocks"]) // int(env["depth"]))
                        phased = bool(env["phased_weights"])
                        check(phased == (First and not Shared and Layout == "padded" and Rows == 64),
                              "%s phased flag mismatch" % tag)

                        bm = {k: byte_model(env, L, k) for k in ("stock", "q05", "q06")}
                        for vname, simres in (("stock", s), ("q05", q5), ("q06", q6)):
                            pt = simres["per_tile"]
                            b = bm[vname]
                            check(near(pt["stage"], b["expected_stage_events"]),
                                  "%s %s stage events %s != byte model %s" %
                                  (tag, vname, pt["stage"], b["expected_stage_events"]))
                            check(near(pt["fetch"], b["expected_fetch_events"]),
                                  "%s %s fetch events %s != byte model %s" %
                                  (tag, vname, pt["fetch"], b["expected_fetch_events"]))
                            check(near(pt["act"], b["expected_act_events"]),
                                  "%s %s act events %s != byte model %s" %
                                  (tag, vname, pt["act"], b["expected_act_events"]))

                        # Baseline safety and exact work relations.
                        check(not s["hazards"], "%s stock LDS hazards %s" % (tag, s["hazards"][:3]))
                        check(not q5["hazards"], "%s q05 LDS hazards %s" % (tag, q5["hazards"][:3]))
                        check(not q6["hazards"], "%s q06 LDS hazards %s" % (tag, q6["hazards"][:3]))
                        check(near(q6["per_tile"]["fetch"], q5["per_tile"]["fetch"]),
                              "%s q06 fetch changed from q05" % tag)
                        check(near(q6["per_tile"]["act"], q5["per_tile"]["act"]) and
                              near(q6["per_tile"]["act"], s["per_tile"]["act"]),
                              "%s activation loads changed" % tag)
                        check(near(q6["per_tile"]["barrier"], q5["per_tile"]["barrier"]),
                              "%s q06 barrier count changed from q05" % tag)
                        check(near(q6["k_barriers_per_tile"], q5["k_barriers_per_tile"]),
                              "%s q06 K-loop barrier count changed from q05" % tag)
                        check(near(q6["per_tile"]["jobs"], s["per_tile"]["jobs"]),
                              "%s q06 jobs %s != stock %s" %
                              (tag, q6["per_tile"]["jobs"], s["per_tile"]["jobs"]))
                        if First and not Shared:
                            check(q5["per_tile"]["jobs"] > s["per_tile"]["jobs"],
                                  "%s q05 jobs regression not observed" % tag)
                        else:
                            check(near(q5["per_tile"]["jobs"], s["per_tile"]["jobs"]),
                                  "%s q05 jobs unexpectedly changed outside First/Routed" % tag)

                        # Stage count sharing semantics.
                        if phased or chain == 1 or L == 1:
                            check(near(q6["per_tile"]["stage"], q5["per_tile"]["stage"]) and
                                  near(q6["per_tile"]["stage"], s["per_tile"]["stage"]),
                                  "%s stage should be unchanged (phased=%s chain=%d L=%d): "
                                  "q6=%s q5=%s stock=%s" %
                                  (tag, phased, chain, L, q6["per_tile"]["stage"],
                                   q5["per_tile"]["stage"], s["per_tile"]["stage"]))
                        else:
                            check(near(q6["per_tile"]["stage"] * 2, q5["per_tile"]["stage"]),
                                  "%s q06 stage %s is not half of q05 %s" %
                                  (tag, q6["per_tile"]["stage"], q5["per_tile"]["stage"]))
                            check(near(q5["per_tile"]["stage"], s["per_tile"]["stage"]),
                                  "%s q05 stage %s != stock %s" %
                                  (tag, q5["per_tile"]["stage"], s["per_tile"]["stage"]))
                        if chain == 2 and L == 2:
                            check(near(q5["per_tile"]["fetch"] * 2, s["per_tile"]["fetch"]),
                                  "%s q05 fetch %s is not half of stock %s" %
                                  (tag, q5["per_tile"]["fetch"], s["per_tile"]["fetch"]))
                        else:
                            check(near(q5["per_tile"]["fetch"], s["per_tile"]["fetch"]),
                                  "%s q05 fetch %s != stock %s" %
                                  (tag, q5["per_tile"]["fetch"], s["per_tile"]["fetch"]))

                        # Byte relations.
                        b5, b6, bs = bm["q05"], bm["q06"], bm["stock"]
                        check(near(b6["global_fetch_bytes_per_tile"],
                                   b5["global_fetch_bytes_per_tile"]),
                              "%s q06 global fetch bytes changed from q05" % tag)
                        check(near(b6["act_lds_bytes_per_tile"], b5["act_lds_bytes_per_tile"]),
                              "%s q06 activation LDS bytes changed from q05" % tag)
                        if phased or chain == 1 or L == 1:
                            check(near(b6["weight_lds_bytes_per_tile"],
                                       b5["weight_lds_bytes_per_tile"]),
                                  "%s q06 weight LDS bytes should be unchanged" % tag)
                            check(near(b6["lds_stage_bytes_per_tile"],
                                       b5["lds_stage_bytes_per_tile"]),
                                  "%s q06 total LDS bytes should be unchanged" % tag)
                        else:
                            check(near(b6["weight_lds_bytes_per_tile"] * 2,
                                       b5["weight_lds_bytes_per_tile"]),
                                  "%s q06 weight LDS bytes not half of q05" % tag)
                        if chain == 2 and L == 2:
                            check(near(b5["global_fetch_bytes_per_tile"] * 2,
                                       bs["global_fetch_bytes_per_tile"]),
                                  "%s q05 fetch bytes not half of stock" % tag)

                        # Negative controls, scoped where the mutated code runs.
                        z_applicable = not phased and steps > 1
                        if z_applicable:
                            check(fb["hazards"] and any(
                                h[0] == "WAR" and h[2] in ("weights", "a") for h in fb["hazards"]),
                                "%s missing K-step barrier not detected" % tag)
                            check(fb["per_tile"]["barrier"] < q6["per_tile"]["barrier"],
                                  "%s missing K-step barrier did not remove a barrier" % tag)
                        else:
                            check(fb["per_tile"] == q6["per_tile"] and
                                  fb["hazards"] == q6["hazards"],
                                  "%s unreachable control changed counts" % tag)

                        chain_applicable = (not phased and chain == 2 and L == 2)
                        if chain_applicable:
                            check(fe["hazards"] and any(
                                h[0] == "WAR" and h[2] == "a" for h in fe["hazards"]),
                                "%s missing chain-entry barrier not detected" % tag)
                            check(fe["per_tile"]["barrier"] < q6["per_tile"]["barrier"],
                                  "%s missing chain-entry barrier did not remove a barrier" % tag)
                            check(near(fs["per_tile"]["stage"], q5["per_tile"]["stage"]) and
                                  not near(fs["per_tile"]["stage"], q6["per_tile"]["stage"]),
                                  "%s omitted stage guard not detected as staging regression "
                                  "(fs=%s q5=%s q6=%s)" %
                                  (tag, fs["per_tile"]["stage"], q5["per_tile"]["stage"],
                                   q6["per_tile"]["stage"]))
                        else:
                            check(fe["per_tile"] == q6["per_tile"] and
                                  fe["hazards"] == q6["hazards"],
                                  "%s unreachable entry-barrier control changed counts" % tag)
                            check(fs["per_tile"] == q6["per_tile"] and
                                  fs["hazards"] == q6["hazards"],
                                  "%s unreachable stage-guard control changed counts" % tag)

                        row = {
                            "tag": tag, "scenario": name,
                            "cfg": {k: v for k, v in cfg.items() if k not in ("k", "hidden")},
                            "chain": chain, "length": L, "steps": steps, "phased": phased,
                            "per_tile": {v: res[v]["per_tile"] for v in res},
                            "k_barriers_per_tile": {v: res[v]["k_barriers_per_tile"]
                                                    for v in res},
                            "hazards": {v: res[v]["hazards"] for v in res},
                            "bytes": bm,
                        }
                        results["configs"].append(row)
                        summary_rows.append(row)

    # Concise per-shape output: representative non-phased, phased and compact.
    print("%-62s %-6s | %8s %8s %8s | %8s %8s | %10s %10s" %
          ("shape (scenario/First/Second/Shared/Rows/Layout/L)", "var",
           "stage", "fetch", "jobs", "bar_tot", "bar_k", "wt_LDS_B", "fetch_B"))
    key_prefixes = (
        "r32_ragged/First/Routed/padded/rows32/L2",
        "r32_ragged/Second/Routed/padded/rows32/L2",
        "r32_ragged/First/Shared/padded/rows64/L2",
        "r32_ragged/Second/Shared/padded/rows64/L2",
        "r64_ragged/First/Routed/padded/rows64/L2",
        "r64_ragged/First/Routed/compact_bk128/rows64/L1",
        "r16_ragged/First/Routed/compact_bk64/rows16/L1",
        "r64_ragged/First/Shared/padded/rows64/L1",
        "r16_ragged/First/Routed/padded/rows16/L1",
    )
    for row in summary_rows:
        if row["tag"] not in key_prefixes:
            continue
        for vname in ("stock", "q05", "q06"):
            out = results["configs"][results["configs"].index(row)]["per_tile"][vname]
            b = row["bytes"]["q06" if vname == "q06" else vname]
            print("%-62s %-6s | %8.1f %8.1f %8.1f | %8.1f %8.1f | %10.0f %10.0f" %
                  (row["tag"], vname, out["stage"], out["fetch"], out["jobs"],
                   out["barrier"], row["k_barriers_per_tile"][vname],
                   b["weight_lds_bytes_per_tile"], b["global_fetch_bytes_per_tile"]))
    print("\nconfig-length cases: %d" % len(results["configs"]))
    for row in results["configs"]:
        if not row["phased"] and row["chain"] == 2 and row["length"] == 2:
            b5, b6 = row["bytes"]["q05"], row["bytes"]["q06"]
            save = b5["lds_stage_bytes_per_tile"] - b6["lds_stage_bytes_per_tile"]
            pct = 100.0 * save / b5["lds_stage_bytes_per_tile"] if b5["lds_stage_bytes_per_tile"] else 0.0
            print("bytes %-58s LDS %d -> %d (-%d, -%.2f%%) fetch %d -> %d" %
                  (row["tag"], b5["lds_stage_bytes_per_tile"],
                   b6["lds_stage_bytes_per_tile"], save, pct,
                   b5["global_fetch_bytes_per_tile"], b6["global_fetch_bytes_per_tile"]))
            break
    print("negative controls: barrier_z hazards detected=%d; entry_barrier detected=%d; "
          "stage_guard regressions=%d" % (
              sum(1 for r in results["configs"]
                  if not r["phased"] and r["steps"] > 1 and r["hazards"]["q06-faulty-barrier"]),
              sum(1 for r in results["configs"]
                  if not r["phased"] and r["chain"] == 2 and r["length"] == 2
                  and r["hazards"]["q06-faulty-entry-barrier"]),
              sum(1 for r in results["configs"]
                  if not r["phased"] and r["chain"] == 2 and r["length"] == 2
                  and near(r["per_tile"]["q06-faulty-stage"]["stage"],
                           r["per_tile"]["q05"]["stage"]))))

    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1, default=str)
    if failures:
        print("\nFAIL (%d)" % len(failures))
        for f in failures[:40]:
            print("  - " + f)
        if len(failures) > 40:
            print("  ... %d more" % (len(failures) - 40))
        return 1
    print("\nPASS: %d shape/length cases; ragged metadata, phased/compact preservation, "
          "byte/barrier checks and all negative controls passed." % len(results["configs"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
