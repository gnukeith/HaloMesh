#!/usr/bin/env python3
"""Fail-closed static check that the wide-dedup path never uses cooperative launch.

The HALO-28 wide kernel is a regular hipLaunchKernel path; cooperative grid sync
is only used by the pinned m=1 reference `persistent<false>` in linear.hip. This
check asserts the wide object imports no cooperative launch API and the frozen
dedup_wide.hip source contains no cooperative/grid-sync reference.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

LLVM_BIN = "/usr/lib64/rocm/llvm/bin"
COOP_RX = re.compile(r"hipLaunchCooperativeKernel|hipLaunchCooperativeKernelMultiDevice|"
                     r"__cg_grid_sync|grid_group|this_grid")
SOURCE_RX = re.compile(r"cooperative|this_grid|grid\.sync|s_grid|__ockl_grid", re.I)


def tool(name):
    p = Path(LLVM_BIN) / name
    return str(p) if p.exists() else name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", required=True, help="wide dedup_wide.o path")
    ap.add_argument("--source", required=True, help="pinned dedup_wide.hip path")
    args = ap.parse_args()
    errors = []
    obj = Path(args.object)
    src = Path(args.source)
    if not obj.is_file():
        errors.append(f"missing object {obj}")
    else:
        r = subprocess.run([tool("llvm-nm"), "-u", str(obj)], capture_output=True, text=True)
        if r.returncode != 0:
            errors.append(f"llvm-nm failed on {obj}: {r.stderr.strip()}")
        for line in r.stdout.splitlines():
            if COOP_RX.search(line):
                errors.append(f"wide object imports cooperative symbol: {line.strip()}")
        r2 = subprocess.run([tool("llvm-nm"), "--defined-only", str(obj)], capture_output=True,
                            text=True)
        for line in r2.stdout.splitlines():
            if COOP_RX.search(line):
                errors.append(f"wide object defines cooperative symbol: {line.strip()}")
    if not src.is_file():
        errors.append(f"missing source {src}")
    else:
        text = src.read_text(errors="replace")
        for i, line in enumerate(text.splitlines(), 1):
            if SOURCE_RX.search(line):
                errors.append(f"{src}:{i}: cooperative/grid-sync reference: {line.strip()[:120]}")
    if errors:
        print(f"NO-COOPERATIVE CHECK FAIL ({len(errors)} errors)")
        for e in errors:
            print("  -", e)
        return 1
    print("NO-COOPERATIVE CHECK PASS (wide object has no cooperative launch/grid-sync symbols; "
          "pinned dedup_wide.hip has no cooperative reference)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
