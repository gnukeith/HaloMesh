#!/usr/bin/env python3
"""mf7: dynamic proof that the repaired reader depends on no invented producer field.

field_inventory.py lists the field names the reader reads that appear in no real
producer output (its residue). Static classification cannot tell whether such a
name is only the reader's own report key or a field it expects from the producer,
so this control decides it by experiment, one injection site at a time:

  for every dict in a real capture and its final snapshot (frames, records,
  nested maps), and for two real captures (d140's normal and throw modes), the
  name is added to that one dict and the repaired reader is run on the result,
  written through d140's own coherent dumper so the record/byte ledger stays
  consistent. The report is compared with the reader's report on the untouched
  bytes.

A probe name that appears nowhere in the reader's source is injected at the same
sites first. Where the probe changes the report, the reader is validating that
object generically (an unknown key of that value type is refused there), so a
change at such a site says nothing about the name under test. A residue name that
changes the report at a site and value type where the probe does not is a field
the reader reads from producer data: that is the invented-field failure this
control exists to catch.

usage: no_invented_fields.py CYCLE_DIR   (needs the paired repro's captures)
"""
import copy
import importlib.util
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
V4 = ROOT / "consumer" / "validate_frames_v4.py"
MODES = ("normal", "throw")
VALUES = (987654, "ZZZ")
PROBE = "zzz_probe_field_absent_from_reader"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sites_of(obj, path=()):
    """Every dict reachable from obj, with the path that reaches it."""
    out = []
    if isinstance(obj, dict):
        out.append(path)
        for k, v in obj.items():
            out.extend(sites_of(v, path + (k,)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(sites_of(v, path + (i,)))
    return out


def navigate(root, path):
    cur = root
    for step in path:
        cur = cur[step]
    return cur


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def run(capture, final, out_json):
    p = subprocess.run([sys.executable, str(V4), str(capture), "--final-snapshot",
                        str(final), "--json", str(out_json)],
                       capture_output=True, text=True, timeout=120)
    return p.returncode, json.loads(pathlib.Path(out_json).read_text())


def main():
    if len(sys.argv) != 2:
        print("usage: no_invented_fields.py CYCLE_DIR", file=sys.stderr)
        return 2
    cycle = pathlib.Path(sys.argv[1]).resolve()
    account = load("account_nif", HERE / "account.py")
    inv = load("field_inventory", HERE / "field_inventory.py")

    reader_src = (ROOT / "consumer" / "validate_frames_v4.py").read_text()
    if PROBE in reader_src:
        print("probe name collides with the reader source", file=sys.stderr)
        return 2
    reads, _writes = inv.read_names(reader_src)

    sources = []
    for pat in ("out/build/runs/*/capture", "out/build/runs/*/final",
                "out/build/mutations/*/capture", "out/build/mutations/*/final",
                "out/compact/*/capture", "out/compact/*/final",
                "mf3suite/frames/*.jsonl", "mf3suite/frames/*.final.json",
                "mf3suite/frames/neg/*.jsonl", "mf3suite/frames/neg/*.final.json",
                "mf3suite_patched/frames/*.jsonl",
                "mf3suite_patched/frames/*.final.json",
                "mf3suite_patched/frames/neg/*.jsonl",
                "mf3suite_patched/frames/neg/*.final.json"):
        sources.extend(sorted(ROOT.glob(pat)))
    observed = inv.observed_names(sources)
    residue = sorted(reads - observed)
    print(f"reader read names: {len(reads)}   residue to test: {len(residue)}")

    runs_dir = ROOT / "out" / "build" / "runs"
    if not runs_dir.is_dir():
        print("missing out/build/runs: run tests/pair_repro.py first", file=sys.stderr)
        return 2
    out = ROOT / "out" / "no_invented_fields"
    out.mkdir(parents=True, exist_ok=True)

    failures = []
    summary = []
    for mode in MODES:
        d = runs_dir / mode
        frames, _sizes, _n = account.load_capture(d / "capture")
        snapshot = json.loads((d / "final").read_text())
        base_dir = account.dump_coherent(frames, snapshot, out, f"base_{mode}", [])
        base_rc, base_rep = run(base_dir / "capture", base_dir / "final",
                                base_dir / "v4.json")
        base_flat = flatten(base_rep)

        frame_sites = sites_of(frames)
        snap_sites = sites_of(snapshot)
        print(f"-- {mode}: {len(frame_sites)} frame sites, {len(snap_sites)} "
              f"snapshot sites, baseline verdict={base_rep['verdict']} exit={base_rc}")

        def trial(field, value, fpath, spath, tag):
            fr = copy.deepcopy(frames)
            ss = copy.deepcopy(snapshot)
            if fpath is not None:
                cell = navigate(fr, fpath)
                if field in cell:
                    return None
                cell[field] = value
            if spath is not None:
                cell = navigate(ss, spath)
                if field in cell:
                    return None
                cell[field] = value
            dd = account.dump_coherent(fr, ss, out, tag, [])
            rc, rep = run(dd / "capture", dd / "final", dd / "v4.json")
            flat = flatten(rep)
            diffs = sorted(p for p in set(flat) | set(base_flat)
                           if flat.get(p) != base_flat.get(p)
                           and "byte" not in p.lower())
            if not diffs and rc == base_rc:
                return None
            first = next((f for f in rep["findings"]), None)
            return {"paths": diffs[:4], "exit": rc,
                    "finding": (first["code"] + " :: " + first["message"])[:160]
                    if first else None}

        # which (site, value type) pairs refuse an unknown key generically?
        strict = {}
        for value in VALUES:
            vname = type(value).__name__
            for i, fpath in enumerate(frame_sites):
                r = trial(PROBE, value, fpath, None, f"probe_{mode}_f{i}_{vname}")
                if r:
                    strict[("frame", fpath, vname)] = r
            for i, spath in enumerate(snap_sites):
                r = trial(PROBE, value, None, spath, f"probe_{mode}_s{i}_{vname}")
                if r:
                    strict[("snap", spath, vname)] = r
        print(f"   (site, value type) pairs that refuse an unknown key generically: "
              f"{len(strict)}")
        for (kind, path, vname), r in sorted(strict.items(), key=lambda x: str(x[0]))[:12]:
            print(f"     {kind} {path} {vname}: {r['finding']}")
            print(f"        changed: {r['paths']}")

        # now the residue names, skipping only the (site, value type) pairs the
        # probe already disturbed
        trials = 0
        for field in residue:
            hits = []
            for value in VALUES:
                vname = type(value).__name__
                for i, fpath in enumerate(frame_sites):
                    if ("frame", fpath, vname) in strict:
                        continue
                    trials += 1
                    r = trial(field, value, fpath, None,
                              f"{mode}_{field}_f{i}_{vname}")
                    if r:
                        hits.append({"site": ["frame", fpath], "value": repr(value), **r})
                for i, spath in enumerate(snap_sites):
                    if ("snap", spath, vname) in strict:
                        continue
                    trials += 1
                    r = trial(field, value, None, spath,
                              f"{mode}_{field}_s{i}_{vname}")
                    if r:
                        hits.append({"site": ["snap", spath], "value": repr(value), **r})
            summary.append({"mode": mode, "field": field, "hits": hits})
            if hits:
                failures.append(f"{mode}/{field}: report changed at "
                                f"{len(hits)} site(s) where an unknown key is accepted")
                print(f"   DEPENDENCE {field}: {len(hits)} hit(s)")
                for h in hits[:4]:
                    print(f"      {h['site']} value={h['value']} -> {h['finding']}")
        print(f"   residue trials in {mode}: {trials}")

    print(f"failures: {len(failures)}")
    for f in failures:
        print("  FAIL:", f)
    (ROOT / "out" / "no_invented_fields.json").write_text(json.dumps(
        {"residue": residue, "probe": PROBE, "modes": list(MODES),
         "summary": summary, "failures": failures}, indent=1))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
