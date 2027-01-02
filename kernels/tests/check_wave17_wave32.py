#!/usr/bin/env python3
"""Wave32 ISA constraint audit for a gfx1151 candidate binary.

Extends kernels/tests/audit_isa.py with the binding constraints for the
HMZ3-v2 / sampling Wave32 candidates:
  * wavefront_size 32; zero spills, scratch/private segment, dynamic stack
  * no FP64 instructions or symbols
  * no quarter-rate 32-bit integer multiply (v_mul_lo_u32 / v_mad_u64_u32)
  * VGPR <= 144 (10 waves/SIMD), LDS <= 26112 B (10 waves/SIMD)
Run: python3 check_wave17_wave32.py gfx1151 <binary>
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOOL_DIR = "/usr/lib64/rocm/llvm/bin"


def tool(name):
    found = shutil.which(name)
    if found:
        return found
    candidate = Path(TOOL_DIR) / name
    if candidate.exists():
        return str(candidate)
    raise SystemExit(f"missing tool {name}")


def run(*args):
    return subprocess.check_output(args, text=True)


def inspect(path, arch):
    notes = run(tool("llvm-readelf"), "-n", path)
    asm = run(tool("llvm-objdump"), "-d", "--mcpu=" + arch, path)
    if "elf64-amdgpu" not in asm or "<unknown>" in asm:
        raise SystemExit(f"could not disassemble {path.name}")
    bad = re.search(r"(?m)^\s*(\w*_f64\w*|scratch_\w+)\s", asm)
    if bad:
        raise SystemExit(f"{path.name} contains forbidden {bad[1]}")
    counts = {name: len(re.findall(r"\b" + name + r"\b", asm))
              for name in ("v_mul_lo_u32", "v_mad_u64_u32", "v_mul_hi_u32",
                           "v_mul_u32_u24_e32", "v_lshrrev_b64")}
    bodies = dict(re.findall(r"(?ms)^\w+ <([^>]+)>:\n(.*?)(?=^\w+ <|\Z)", asm))
    kernels = notes.split("  - .args:")[1:]
    if not kernels or len(kernels) != notes.count(".wavefront_size:"):
        raise SystemExit(f"incomplete kernel metadata in {path.name}")
    rows = []
    for entry in kernels:
        fields = dict(re.findall(r"(?m)^    \.(\w+):\s*(\S+)", entry))
        name = fields.get("name", "")
        if name not in bodies or "s_endpgm" not in bodies[name]:
            raise SystemExit(f"missing kernel body for {name}")
        expected = {
            "wavefront_size": "32",
            "uses_dynamic_stack": "false",
            "vgpr_spill_count": "0",
            "sgpr_spill_count": "0",
            "private_segment_fixed_size": "0",
        }
        for key, value in expected.items():
            if fields.get(key) != value:
                raise SystemExit(f"{name} {key}={fields.get(key)} (want {value})")
        vgpr = int(fields.get("vgpr_count", "0"))
        lds = int(fields.get("group_segment_fixed_size", "0"))
        if vgpr > 144:
            raise SystemExit(f"{name} vgpr_count={vgpr} > 144 (10 waves/SIMD bound)")
        if lds > 26112:
            raise SystemExit(f"{name} LDS={lds} > 26112 (10 waves/SIMD bound)")
        rows.append(
            {
                "name": run(tool("llvm-cxxfilt"), name).strip(),
                "vgpr": vgpr,
                "sgpr": int(fields.get("sgpr_count", "0")),
                "lds": lds,
                "ceil24_vgpr": ((vgpr + 23) // 24) * 24,
            }
        )
    return rows, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arch")
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "image"
        shutil.copyfile(args.binary, copy)
        run(tool("llvm-objdump"), "--offloading", str(copy))
        bundles = sorted(copy.parent.glob("image.*.hip*-amdgcn-*"))
        if not bundles or any(not p.name.endswith("--" + args.arch) for p in bundles):
            raise SystemExit(f"missing or mismatched {args.arch} images")
        rows = []
        counts = {}
        for bundle in bundles:
            part, c = inspect(bundle, args.arch)
            rows.extend(part)
            for k, v in c.items():
                counts[k] = counts.get(k, 0) + v
    if not rows:
        raise SystemExit("no kernels audited")
    print(args.binary, args.arch, "wave32, zero spills, scratch and FP64")
    for row in rows:
        print("  " + str(row))
    print("  instruction counts:", counts)
    bad_hits = {k: v for k, v in counts.items() if v}
    if bad_hits:
        print("quarter-rate/64-bit arithmetic inside candidate loop:", bad_hits)
        print('{"correct": false}')
        return 1
    print('{"correct": true}')
    return 0


if __name__ == "__main__":
    sys.exit(main())
