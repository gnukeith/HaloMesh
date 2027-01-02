#!/bin/bash
# Host-target check that a compile-time chain index promotes the accumulator
# array to registers while a runtime index leaves it in memory.
# Proxy for the AMDGPU SROA behaviour, not gfx1151 evidence.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -f 16384
clang++ -std=c++20 -O2 -S -emit-llvm -o sroa_probe.ll sroa_probe.cpp
python3 -B - <<'PY'
import re
from pathlib import Path
text = Path("sroa_probe.ll").read_text()
bodies = re.split(r"(?m)^define ", text)[1:]
print("function,accumulator_alloca,variable_index_gep")
for body in bodies:
    name = body.split("(", 1)[0].split()[-1]
    allocas = re.findall(r"alloca \[2 x \[2 x \[2 x <8 x float>\]\]\]", body)
    vargep = re.findall(r"getelementptr inbounds \(nuw \)?\[2 x \[2 x \[2 x <8 x float>\]\]\], ptr %\w+, i64 0, i64 %", body)
    print(f"{name},{len(allocas)},{len(vargep)}")
PY
