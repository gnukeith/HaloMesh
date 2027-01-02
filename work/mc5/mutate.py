#!/usr/bin/env python3
"""Inject one defect at a time into a scratch copy of the candidate, rebuild,
and require the CPU test to fail. A mutation that still passes is a hole."""
import pathlib, shutil, subprocess, sys, tempfile

root = pathlib.Path(__file__).resolve().parent
cand = root / "candidate"
MUTATIONS = [
    ("drop-two-base-select", "hip/pages.hpp",
     "    return k < int(split) ? cache + size_t(k) * 512 : hi + size_t(k - int(split)) * 512;",
     "    return cache + size_t(k) * 512;"),
    ("drop-available-guard", "runtime/src/runtime_internal.hpp",
     "    if (group >= available) return -1;\n", ""),
    ("ignore-overflow-map", "runtime/src/runtime_internal.hpp",
     "    return group < dense ? unpacked[win_span + group] : overflow_map[group - dense];",
     "    return unpacked[win_span + group];"),
    ("wrong-tail-map-offset", "runtime/src/runtime_ops.hip",
     "                  idx_hi + o, win_span + dense + o, err, true);",
     "                  idx_hi + row, win_span + dense + o, err, true);"),
    ("skip-tail-on-reuse", "runtime/src/runtime_ops.hip",
     "    uint32_t o = j - dense_rows;\n    if (o >= overflow) return;",
     "    uint32_t o = j - dense_rows;\n    if (reuse || o >= overflow) return;"),
]

def run(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)

results = []
for name, rel, old, new in MUTATIONS:
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tree = pathlib.Path(tmp) / "candidate"
        shutil.copytree(cand, tree)
        path = tree / rel
        text = path.read_text()
        if old not in text:
            results.append((name, "MUTATION_NOT_APPLIED"))
            continue
        path.write_text(text.replace(old, new, 1))
        out = pathlib.Path(tmp) / "build"
        out.mkdir()
        r = run([sys.executable, str(root / "extract.py"), str(tree), str(out / "extracted.inc")],
                cwd=root)
        if r.returncode:
            results.append((name, "EXTRACT_FAILED " + r.stdout + r.stderr))
            continue
        r = run(["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Wextra",
                 "-Wno-unused-function", "-I", str(out), str(root / "split_bank_test.cpp"),
                 "-o", str(out / "t")], cwd=root)
        if r.returncode:
            results.append((name, "BUILD_FAILED " + r.stderr[:400]))
            continue
        r = run([str(out / "t"), "mut"], cwd=root)
        results.append((name, "TEST_FAILED_AS_REQUIRED" if r.returncode else "TEST_STILL_PASSES"))

for name, verdict in results:
    print("%-24s %s" % (name, verdict))
bad = [n for n, v in results if v != "TEST_FAILED_AS_REQUIRED"]
print("mutations=%d holes=%d" % (len(results), len(bad)))
sys.exit(1 if bad else 0)
