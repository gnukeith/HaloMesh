#!/usr/bin/env python3
"""mf7: is the reader's refusal of an unknown key new, or inherited from mf3 v2?

no_invented_fields.py finds the (site, value type) pairs where the repaired
reader refuses a key it does not know. This control asks, for each of those
pairs, whether the BASE reader (mf3 validate_frames_v2.py) refuses it too, by
running both readers on the untouched bytes and on the injected bytes and
comparing each reader against its own baseline.

A pair the base reader also refuses is inherited behaviour. A pair only the
repaired reader refuses is a behaviour change, and is reported as one.

usage: unknown_key_control.py CYCLE_DIR   (needs the paired repro's captures)
"""
import copy
import importlib.util
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
CYCLE = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
BASE = CYCLE / "compare-v1/mf3/consumer/validate_frames_v2.py"
V4 = ROOT / "consumer" / "validate_frames_v4.py"
PROBE = "zzz_probe_field_absent_from_reader"
CASES = (
    # mode, site, value, what the pair is
    ("normal", "snapshot", "ZZZ", "unknown snapshot key, string"),
    ("throw", "census", "ZZZ", "unknown unverified-census key, string"),
    ("throw", "snapshot", "ZZZ", "unknown snapshot key, string"),
    ("normal", "snapshot", 987654, "unknown snapshot key, uint"),
)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def run(reader, d, tag):
    p = subprocess.run([sys.executable, str(reader), str(d / "capture"),
                        "--final-snapshot", str(d / "final"),
                        "--json", str(d / f"{tag}.json")],
                       capture_output=True, text=True, timeout=120)
    return p.returncode, json.loads((d / f"{tag}.json").read_text())


def changed(base_flat, base_rc, rc, rep):
    flat = flatten(rep)
    diffs = [p for p in set(flat) | set(base_flat)
             if flat.get(p) != base_flat.get(p) and "byte" not in p.lower()]
    return bool(diffs) or rc != base_rc, sorted(diffs)[:4]


def main():
    if len(sys.argv) != 2:
        print("usage: unknown_key_control.py CYCLE_DIR", file=sys.stderr)
        return 2
    account = load("account_ukc", HERE / "account.py")
    runs = ROOT / "out" / "build" / "runs"
    if not runs.is_dir():
        print("missing out/build/runs: run tests/pair_repro.py first", file=sys.stderr)
        return 2
    out = ROOT / "out" / "unknown_key_control"
    out.mkdir(parents=True, exist_ok=True)

    baselines = {}
    for mode in ("normal", "throw"):
        d0 = runs / mode
        frames, _s, _n = account.load_capture(d0 / "capture")
        snap = json.loads((d0 / "final").read_text())
        d = account.dump_coherent(frames, snap, out, f"base_{mode}", [])
        entry = {"frames": frames, "snapshot": snap}
        for label, reader in (("base", BASE), ("v4", V4)):
            rc, rep = run(reader, d, label)
            entry[label] = {"rc": rc, "flat": flatten(rep),
                            "verdict": rep["verdict"],
                            "codes": sorted({f["code"] for f in rep["findings"]})}
        baselines[mode] = entry

    rows, failures = [], []
    print(f"{'mode':<7} {'site':<9} {'value':<8} {'base':<10} {'v4':<10} {'origin':<10} what")
    for mode, site, value, what in CASES:
        b = baselines[mode]
        fr, ss = copy.deepcopy(b["frames"]), copy.deepcopy(b["snapshot"])
        if site == "snapshot":
            ss[PROBE] = value
        else:
            for obj in fr:
                if isinstance(obj.get("unverified"), dict):
                    obj["unverified"][PROBE] = value
        tag = f"{mode}_{site}_{type(value).__name__}"
        d = account.dump_coherent(fr, ss, out, tag, [])
        row = {"mode": mode, "site": site, "value": repr(value), "what": what}
        for label, reader in (("base", BASE), ("v4", V4)):
            rc, rep = run(reader, d, label)
            hit, paths = changed(b[label]["flat"], b[label]["rc"], rc, rep)
            row[label] = {"changed": hit, "verdict": rep["verdict"],
                          "codes": sorted({f["code"] for f in rep["findings"]}),
                          "paths": paths}
        origin = ("inherited" if row["base"]["changed"] and row["v4"]["changed"]
                  else "new in v4" if row["v4"]["changed"]
                  else "neither")
        row["origin"] = origin
        rows.append(row)
        print(f"{mode:<7} {site:<9} {value!r:<8} "
              f"{('changed' if row['base']['changed'] else 'unchanged'):<10} "
              f"{('changed' if row['v4']['changed'] else 'unchanged'):<10} "
              f"{origin:<10} {what}")
        print(f"        base codes={row['base']['codes']}")
        print(f"        v4   codes={row['v4']['codes']}")

    # the three string cases must be refused by the repaired reader; the uint case
    # must change nothing, which is what makes the strictness type-specific
    for row in rows:
        if row["value"] == "'ZZZ'" and not row["v4"]["changed"]:
            failures.append(f"{row['mode']}/{row['site']}: repaired reader accepted an "
                            f"unknown key of a type it must refuse")
        if row["value"] == "987654" and (row["v4"]["changed"] or row["base"]["changed"]):
            failures.append(f"{row['mode']}/{row['site']}: an unknown uint key changed a "
                            f"report, so the strictness is not type-specific")
    origins = {r["origin"] for r in rows if r["value"] == "'ZZZ'"}
    if "new in v4" not in origins:
        failures.append("no behaviour change was found, so this control proves nothing")

    print(f"failures: {len(failures)}")
    for f in failures:
        print("  FAIL:", f)
    (ROOT / "out" / "unknown_key_control.json").write_text(json.dumps(
        {"probe": PROBE, "rows": rows, "failures": failures}, indent=1))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
