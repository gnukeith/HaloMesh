"""Audit linked HIP images with ROCm LLVM on PATH. No device is required.

python3 tests/audit_isa.py gfx1151 build_v16/{libhalomesh_kernels.so,halomesh_kernel_bench}
"""

import argparse
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path


def run(*args):
    return subprocess.check_output(args, text=True)


def inspect_image(path, arch, verbose):
    notes = run("llvm-readelf", "-n", path)
    asm = run("llvm-objdump", "-d", "--mcpu=" + arch, path)
    if "elf64-amdgpu" not in asm or "<unknown>" in asm:
        raise SystemExit(f"Could not disassemble {path.name}")
    # Also cover instructions in any out-of-line device functions.
    bad = re.search(r"(?m)^\s*(\w*_f64\w*|scratch_\w+)\s", asm)
    if bad:
        raise SystemExit(f"{path.name} contains {bad[1]}")
    bodies = dict(re.findall(r"(?ms)^\w+ <([^>]+)>:\n(.*?)(?=^\w+ <|\Z)", asm))
    kernels = notes.split("  - .args:")[1:]
    if not kernels or len(kernels) != notes.count(".wavefront_size:"):
        raise SystemExit(f"Incomplete kernel metadata in {path.name}")
    for entry in kernels:
        fields = dict(re.findall(r"(?m)^    \.(\w+):\s*(\S+)", entry))
        name = fields["name"]
        if name not in bodies or "s_endpgm" not in bodies[name]:
            raise SystemExit(f"Missing kernel body for {name}")
        for key, expected in (
            ("wavefront_size", "32"),
            ("uses_dynamic_stack", "false"),
            ("vgpr_spill_count", "0"),
            ("sgpr_spill_count", "0"),
            ("private_segment_fixed_size", "0"),
        ):
            if fields[key] != expected:
                raise SystemExit(f"{name} {key}={fields[key]}")
        if verbose:
            body = bodies[name]
            print(
                fields["vgpr_count"],
                fields["sgpr_count"],
                fields["group_segment_fixed_size"],
                body.count("v_wmma_"),
                body.count("ds_bpermute_b32"),
                body.count("v_bfi_b32"),
                run("llvm-cxxfilt", name).strip(),
            )
    return Counter(
        kernels=len(kernels),
        images=1,
        wmma=asm.count("v_wmma_"),
        bpermute=asm.count("ds_bpermute_b32"),
        bfi=asm.count("v_bfi_b32"),
    )


def audit(binary, arch, verbose):
    # ROCm's objdump extracts bundles beside its input. Isolate those files
    # so even a failed audit leaves the build and the control untouched.
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "image"
        shutil.copyfile(binary, copy)
        run("llvm-objdump", "--offloading", copy)
        bundles = sorted(copy.parent.glob("image.*.hip*-amdgcn-*"))
        if not bundles or any(not p.name.endswith("--" + arch) for p in bundles):
            raise SystemExit(f"Missing or mismatched {arch} images in {binary}")
        totals = Counter()
        if verbose:
            print("VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL")
        for path in bundles:
            totals.update(inspect_image(path, arch, verbose))
        print(binary, arch, "wave32, zero spills, scratch and FP64", dict(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch")
    parser.add_argument("binaries", nargs="+", type=Path)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    for binary in args.binaries:
        audit(binary, args.arch, args.verbose)
