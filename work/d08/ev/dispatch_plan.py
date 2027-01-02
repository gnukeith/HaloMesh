#!/usr/bin/env python3
"""Dispatch planner driver.

Substitutes the verbatim ProjectionSlice from the patched runtime header into
ev/dispatch_plan.tmpl.cpp, compiles it against the shipped hip/formats.hpp,
hip/engram_operand.hpp and runtime/src/engram_allgather.hpp, and runs it on one
assigned core.
"""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
INTERNAL = ROOT / "b" / "runtime" / "src" / "runtime_internal.hpp"
TEMPLATE = ROOT / "ev" / "dispatch_plan.tmpl.cpp"
GEN = ROOT / "ev" / "gen"
GEN.mkdir(parents=True, exist_ok=True)

text = INTERNAL.read_text()
start = text.index("struct ProjectionSlice {")
end = text.index("\n};", start) + len("\n};")
slice_src = text[start:end]
for needle in ("launch", "tile", "original", "offset"):
    if needle not in slice_src:
        raise SystemExit("ProjectionSlice extraction failed: missing " + needle)
print(f"INFO  extracted ProjectionSlice, {len(slice_src.splitlines())} lines")

template = TEMPLATE.read_text()
if "/*@PROJECTION_SLICE@*/" not in template:
    raise SystemExit("template placeholder missing")
(GEN / "dispatch_plan.cpp").write_text(template.replace("/*@PROJECTION_SLICE@*/", slice_src))

build = subprocess.run(
    ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-fno-fast-math",
     "-ffp-contract=off", "-o", str(GEN / "dispatch_plan"), str(GEN / "dispatch_plan.cpp")],
    capture_output=True, text=True)
if build.returncode != 0:
    sys.stderr.write(build.stdout + build.stderr)
    raise SystemExit("dispatch planner failed to compile")
print("INFO  compiled dispatch planner")

run = subprocess.run(["taskset", "-c", "1", str(GEN / "dispatch_plan")],
                     capture_output=True, text=True)
sys.stdout.write(run.stdout)
sys.stderr.write(run.stderr)
if run.returncode != 0:
    raise SystemExit("dispatch planner reported failures")
print("all dispatch planner checks passed")
