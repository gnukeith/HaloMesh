#!/usr/bin/env python3
"""mf7: prove the repaired reader reads no producer field that does not exist.

The requirement is "no invented producer fields". This check makes it testable:

  1. every field name the reader READS is collected from its own AST
     (.get("k"), obj["k"], and the module-level field inventories)
  2. every name that appears in real producer output -- keys and string
     values -- is collected from the captures and snapshots actually produced in
     this run (d140's 8 modes, its 65 controls, the compact split-summary
     control, and both mf3 suite runs)
  3. each read name that appears in NO real output is reported as residue, with
     two facts: whether the reader itself writes that name (its own report key)
     and whether the producer source mentions it

A residue entry that is neither reader-internal nor producer-sourced would be an
invented field. usage: field_inventory.py CYCLE_DIR
"""
import ast
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
CYCLE = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
# field-name inventories only: EVENTS/SUMMARIES/COMPLETED/HEALTH_FRAMES hold
# event and outcome vocabulary, not field names, so they are not field reads
INVENTORIES = ("TOTALS", "LEDGER", "DELIVERY", "RECORD_DELIVERY",
               "RECORD_NULLABLE_KEYS")
IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def read_names(src):
    tree = ast.parse(src)
    reads, writes = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "get" and node.args \
                and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str):
            reads.add(node.args[0].value)
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) \
                and isinstance(node.slice.value, str):
            reads.add(node.slice.value)
        elif isinstance(node, ast.Dict):
            for k in node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    writes.add(k.value)
        elif isinstance(node, ast.Assign) and isinstance(node.value, (ast.Tuple, ast.List)):
            for t in node.targets:
                name = t.id if isinstance(t, ast.Name) else None
                if name in INVENTORIES:
                    for e in node.value.elts:
                        if isinstance(e, ast.Constant) and isinstance(e.value, str):
                            reads.add(e.value)
    return {r for r in reads if IDENT.match(r)}, {w for w in writes if IDENT.match(w)}


def walk(obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(k)
            walk(v, out)
    elif isinstance(obj, list):
        for v in obj:
            walk(v, out)
    elif isinstance(obj, str):
        out.add(obj)      # event and outcome vocabulary counts as observed


def observed_names(paths):
    out = set()
    for p in paths:
        try:
            text = p.read_text()
        except OSError:
            continue
        if p.suffix == ".jsonl":
            for line in text.splitlines():
                line = line.strip()
                if line:
                    try:
                        walk(json.loads(line), out)
                    except ValueError:
                        pass
        else:
            try:
                walk(json.loads(text), out)
            except ValueError:
                pass
    return out


def main():
    if len(sys.argv) != 2:
        print("usage: field_inventory.py CYCLE_DIR", file=sys.stderr)
        return 2
    cycle = pathlib.Path(sys.argv[1]).resolve()
    reader = ROOT / "consumer" / "validate_frames_v4.py"
    reads, writes = read_names(reader.read_text())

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
    observed = observed_names(sources)

    producer_src = ""
    for p in (ROOT / "out/build/runtime/src/spec_telemetry.hpp",
              cycle / "pinned/f15/candidate/runtime/src/spec_telemetry.hpp",
              cycle / "compare-v1/mf3/gen/gen_frames.cpp"):
        try:
            producer_src += p.read_text()
        except OSError:
            pass

    residue = sorted(reads - observed)
    rows = []
    failures = []
    for name in residue:
        internal = name in writes
        sourced = bool(re.search(r'"' + re.escape(name) + r'"', producer_src))
        rows.append({"field": name, "reader_internal": internal, "producer_sourced": sourced})
        if not internal and not sourced:
            failures.append(f"invented field: reader reads {name!r}, which no real "
                            f"output contains and no producer source writes")

    print(f"reader read names:      {len(reads)}")
    print(f"observed in real output:{len(observed)}")
    print(f"read names not observed:{len(residue)}")
    for r in rows:
        print(f"  {r['field']:<28} reader_internal={str(r['reader_internal']):<5} "
              f"producer_sourced={r['producer_sourced']}")
    print(f"failures: {len(failures)}")
    for f in failures:
        print("  FAIL:", f)
    (ROOT / "out" / "field_inventory.json").write_text(json.dumps(
        {"read_names": sorted(reads), "observed_names": sorted(observed),
         "residue": rows, "failures": failures}, indent=1))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
