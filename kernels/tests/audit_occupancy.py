#!/usr/bin/env python3
"""Wave32 / ceil24 occupancy and ISA audit for linked gfx11 HIP images.

CPU-only and device-free. Extends kernels/tests/audit_isa.py with the
gfx1151 VGPR granule-24 occupancy model and the ROCm #18829 cooperative
deadlock bands (97..104, 121..128, 145..152 VGPRs for 256-thread blocks).

    python3 -B kernels/tests/audit_occupancy.py --self-test
    python3 -B kernels/tests/audit_occupancy.py gfx1151 build/ops.o build/runtime_ops.o
    python3 -B kernels/tests/audit_occupancy.py --forbid-bands \
        --cooperative '.*MoE.*' gfx1151 build/super_kernels.o

A kernel fails when it is not wave32, spills, uses dynamic stack/scratch,
contains FP64 instructions, exceeds 64 KiB LDS per workgroup, or (with
--cooperative/--forbid-bands) sits in a #18829 band where a cooperative
launch would permanently deadlock.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

# Verified gfx1151 RDNA 3.5 constants (A2 gfx1151 blueprint section 3.1).
VGPR_PER_SIMD = 1536
VGPR_GRANULE = 24
MAX_WAVES_PER_SIMD = 16
WGP_COUNT = 20
LDS_PER_WGP = 128 * 1024
LDS_PER_WG_MAX = 64 * 1024
LDS_BLOCKS_CAP = 32


def ceil_granule(v, g=VGPR_GRANULE):
    return ((v + g - 1) // g) * g if v > 0 else 0


def occupancy(vgpr, lds_bytes, threads=256):
    """Exact ceil24 occupancy. Returns true and buggy-granule-8 results."""
    if threads <= 0 or threads % 32:
        raise ValueError("threads must be a positive multiple of 32")
    waves_per_wg = threads // 32
    alloc24 = ceil_granule(vgpr, VGPR_GRANULE)
    w_simd_vgpr = MAX_WAVES_PER_SIMD if alloc24 == 0 else min(
        MAX_WAVES_PER_SIMD, VGPR_PER_SIMD // alloc24)
    wgs_vgpr = (4 * w_simd_vgpr) // waves_per_wg
    if lds_bytes == 0:
        wgs_lds = LDS_BLOCKS_CAP
    elif 0 < lds_bytes <= LDS_PER_WG_MAX:
        wgs_lds = LDS_PER_WGP // lds_bytes
    else:
        wgs_lds = 0
    wgs_wgp = min(wgs_vgpr, wgs_lds, LDS_BLOCKS_CAP)
    eff_w_simd = (wgs_wgp * waves_per_wg) / 4.0

    # ROCm #18829: hipOccupancyMaxActiveBlocksPerMultiprocessor uses granule 8
    # instead of 24; it over-predicts concurrent WGs/WGP in three exact bands.
    alloc8 = ceil_granule(vgpr, 8)
    w_simd_bug8 = MAX_WAVES_PER_SIMD if alloc8 == 0 else min(
        MAX_WAVES_PER_SIMD, VGPR_PER_SIMD // alloc8)
    wgs_bug8 = min((4 * w_simd_bug8) // waves_per_wg, wgs_lds, LDS_BLOCKS_CAP)
    # Naive granule-1 calculation is also over-optimistic.
    w_simd_naive = MAX_WAVES_PER_SIMD if vgpr == 0 else min(
        MAX_WAVES_PER_SIMD, VGPR_PER_SIMD // vgpr)
    wgs_naive = min((4 * w_simd_naive) // waves_per_wg, wgs_lds, LDS_BLOCKS_CAP)
    return {
        "vgpr": vgpr,
        "alloc24": alloc24,
        "lds": lds_bytes,
        "threads": threads,
        "waves_per_wg": waves_per_wg,
        "w_simd_vgpr": w_simd_vgpr,
        "wgs_vgpr": wgs_vgpr,
        "wgs_lds": wgs_lds,
        "wgs_wgp": wgs_wgp,
        "eff_w_simd": eff_w_simd,
        "max_coop_blocks": WGP_COUNT * wgs_wgp,
        "bug8_wgs_wgp": wgs_bug8,
        "naive_wgs_wgp": wgs_naive,
        "deadlock_18829": wgs_bug8 > wgs_wgp,
    }


def max_coop_grid(vgpr, lds_bytes, threads=256):
    """Blueprint clamp: manual grid bound from post-link metadata."""
    o = occupancy(vgpr, lds_bytes, threads)
    return o["max_coop_blocks"]


def deadlock_bands(threads=256, limit=256):
    return sorted(v for v in range(1, limit + 1)
                  if occupancy(v, 0, threads)["deadlock_18829"])


def self_test():
    assert ceil_granule(0) == 0
    assert ceil_granule(1) == 24 and ceil_granule(24) == 24
    assert ceil_granule(25) == 48 and ceil_granule(152) == 168
    # Documented boundaries from the 4-wall roofline table.
    assert occupancy(152, 26112)["alloc24"] == 168
    assert occupancy(152, 26112)["eff_w_simd"] == 8.0
    assert occupancy(152, 26112)["deadlock_18829"] is True
    assert occupancy(144, 26112)["eff_w_simd"] == 10.0
    assert occupancy(144, 26112)["deadlock_18829"] is False
    assert occupancy(143, 26112)["alloc24"] == 144
    assert occupancy(128, 26112)["eff_w_simd"] == 10.0
    assert occupancy(128, 0)["deadlock_18829"] is True
    # A 26,112 B LDS panel caps both estimates at 5 WGs/WGP, masking the
    # granule-8 over-prediction that is visible at lds=0.
    assert occupancy(128, 26112)["deadlock_18829"] is False
    assert occupancy(120, 21845)["eff_w_simd"] == 12.0
    assert occupancy(120, 21845)["deadlock_18829"] is False
    assert occupancy(96, 0)["eff_w_simd"] == 16.0
    assert occupancy(94, 32)["alloc24"] == 96  # ops.hip hc_post_norm
    assert occupancy(168, 32768)["eff_w_simd"] == 8.0
    assert occupancy(104, 0)["eff_w_simd"] == 12.0
    assert occupancy(105, 0)["eff_w_simd"] == 12.0
    assert occupancy(104, 0)["deadlock_18829"] is True
    assert occupancy(105, 0)["deadlock_18829"] is False
    # LDS caps: 26,112 B allows 5 WGs/WGP; 32 KiB allows 4; 64 KiB allows 2;
    # above 64 KiB per WG is impossible.
    assert occupancy(144, 26112)["wgs_wgp"] == 5
    assert occupancy(144, 26113)["wgs_lds"] == 5
    assert occupancy(144, 32768)["wgs_wgp"] == 4
    assert occupancy(144, 65536)["wgs_wgp"] == 2
    assert occupancy(144, 65537)["wgs_wgp"] == 0
    # #18829 bands for 256-thread blocks (granule-8 over-prediction). The
    # three bands named in the blueprint plus the same math's 241..256 band
    # at high VGPR counts (ceil24 264 -> 5 waves/SIMD vs granule-8 6).
    expected = (list(range(97, 105)) + list(range(121, 129)) +
                list(range(145, 153)) + list(range(241, 257)))
    assert deadlock_bands(256, 256) == expected, (deadlock_bands(256, 256), expected)
    # The blueprint grid clamp uses ceil24 and never exceeds true capacity,
    # while the buggy granule-8 clamp would.
    assert max_coop_grid(152, 26112, 256) == 4 * 20
    assert occupancy(152, 26112)["bug8_wgs_wgp"] * WGP_COUNT == 100
    for v in range(1, 257):
        o = occupancy(v, 0, 256)
        assert o["max_coop_blocks"] <= WGP_COUNT * 32
        assert o["max_coop_blocks"] >= 0
        assert (o["bug8_wgs_wgp"] > o["wgs_wgp"]) == (v in expected)
    print("audit_occupancy self-test: PASS (ceil24, LDS caps, #18829 bands)")


def find_llvm_tool(name, llvm_bin):
    candidates = []
    if llvm_bin:
        candidates.append(Path(llvm_bin) / name)
    found = shutil.which(name)
    if found:
        return found
    candidates += [Path("/usr/lib64/rocm/llvm/bin") / name, Path("/opt/rocm/llvm/bin") / name]
    for path in candidates:
        if path.exists():
            return str(path)
    raise SystemExit(f"missing LLVM tool {name}; pass --llvm-bin")


def run_tool(args):
    return subprocess.check_output(args, text=True, errors="replace")


def inspect_bundle(bundle, arch, llvm_bin, args, findings):
    readelf = find_llvm_tool("llvm-readelf", llvm_bin)
    objdump = find_llvm_tool("llvm-objdump", llvm_bin)
    notes = run_tool([readelf, "-n", str(bundle)])
    asm = run_tool([objdump, "-d", "--mcpu=" + arch, str(bundle)])
    if "elf64-amdgpu" not in asm or "<unknown>" in asm:
        findings.append(f"{bundle.name}: could not disassemble gfx1151 image")
        return Counter()
    # FP64 and private scratch appear in instructions or scratch symbols.
    bad = re.search(r"(?m)^\s*(\w*_f64\w*|scratch_\w+)\s", asm)
    if bad:
        findings.append(f"{bundle.name}: contains {bad[1]}")
    if re.search(r"\b\w*_f64\w*\b", asm):
        findings.append(f"{bundle.name}: FP64 instruction mnemonic present")
    bodies = dict(re.findall(r"(?ms)^\w+ <([^>]+)>:\n(.*?)(?=^\w+ <|\Z)", asm))
    entries = notes.split("  - .args:")[1:]
    if not entries or len(entries) != notes.count(".wavefront_size:"):
        findings.append(f"{bundle.name}: incomplete kernel metadata")
        return Counter()
    totals = Counter()
    for entry in entries:
        fields = dict(re.findall(r"(?m)^    \.(\w+):\s*(\S+)", entry))
        name = fields.get("name")
        if not name or name not in bodies or "s_endpgm" not in bodies[name]:
            findings.append(f"{bundle.name}: missing kernel body for {name}")
            continue
        for key, expected in (
            ("wavefront_size", "32"),
            ("uses_dynamic_stack", "false"),
            ("vgpr_spill_count", "0"),
            ("sgpr_spill_count", "0"),
            ("private_segment_fixed_size", "0"),
        ):
            got = fields.get(key)
            if got != expected:
                findings.append(f"{bundle.name}: {name} {key}={got} (want {expected})")
        try:
            vgpr = int(fields.get("vgpr_count", "-1"))
            sgpr = int(fields.get("sgpr_count", "-1"))
            lds = int(fields.get("group_segment_fixed_size", "-1"))
            max_flat = int(fields.get("max_flat_workgroup_size", "1024"))
        except ValueError:
            findings.append(f"{bundle.name}: {name} bad numeric metadata")
            continue
        if lds < 0 or lds > LDS_PER_WG_MAX:
            findings.append(f"{bundle.name}: {name} group_segment_fixed_size={lds} > 65536")
        threads = args.threads
        if max_flat < threads:
            threads = max_flat  # cannot launch more threads than launch_bounds allows
        o = occupancy(max(0, vgpr), max(0, lds), threads)
        band = o["deadlock_18829"]
        coop = bool(args.cooperative and re.search(args.cooperative, name)) or args.cooperative_all
        if band and coop:
            findings.append(
                f"{bundle.name}: {name} VGPR={vgpr} granule24={o['alloc24']} is in a "
                f"#18829 band and marked cooperative (use atomic work-stealing/clamp)")
        if band and args.forbid_bands:
            findings.append(
                f"{bundle.name}: {name} VGPR={vgpr} granule24={o['alloc24']} sits in a "
                f"#18829 deadlock band (97-104/121-128/145-152 for 256 threads)")
        if args.verbose or band:
            print(
                f"{vgpr:4d} {sgpr:4d} {lds:6d} {o['alloc24']:4d} {threads:4d} "
                f"{o['eff_w_simd']:4.1f} {o['wgs_wgp']:2d} {o['max_coop_blocks']:4d} "
                f"{'BAND' if band else '   '} {bundle.name}:{name}")
        totals.update(kernels=1, wave32=1, spilling=0, fp64=0, bands=int(band))
    return totals


def audit(binary, arch, llvm_bin, args, findings):
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "image"
        shutil.copyfile(binary, copy)
        objdump = find_llvm_tool("llvm-objdump", llvm_bin)
        run_tool([objdump, "--offloading", str(copy)])
        bundles = sorted(copy.parent.glob("image.*.hip*-amdgcn-*"))
        bundles = [b for b in bundles if b.name.endswith("--" + arch)]
        if not bundles:
            # Also accept conventional .hipv4-amdgcn-amd-amdhsa--<arch> names
            # produced by newer offload bundlers.
            bundles = sorted(b for b in copy.parent.glob("image.*amdgcn*")
                             if b.name.endswith("--" + arch))
        if not bundles:
            findings.append(f"{binary}: missing {arch} offload image")
            return Counter()
        totals = Counter(images=1)
        for bundle in bundles:
            totals.update(inspect_bundle(bundle, arch, llvm_bin, args, findings))
        if args.verbose:
            print(f"{binary}: {arch} kernels={totals['kernels']} "
                  f"bands={totals['bands']}")
        return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arch", nargs="?", default="gfx1151")
    parser.add_argument("binaries", nargs="*", type=Path)
    parser.add_argument("--llvm-bin", default=None)
    parser.add_argument("--threads", type=int, default=256,
                        help="assumed launch workgroup size (default 256)")
    parser.add_argument("--cooperative", default=None,
                        help="regex of kernels launched cooperatively")
    parser.add_argument("--cooperative-all", action="store_true",
                        help="treat every kernel as cooperatively launched")
    parser.add_argument("--forbid-bands", action="store_true",
                        help="fail any kernel whose VGPR lands in a #18829 band")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        if not args.binaries:
            return 0
    if not args.binaries:
        parser.print_usage()
        return 2
    if not args.arch.startswith("gfx11"):
        raise SystemExit(f"unsupported arch {args.arch}; this audit targets gfx11")
    findings = []
    totals = Counter()
    for binary in args.binaries:
        totals.update(audit(binary, args.arch, args.llvm_bin, args, findings))
    print(f"audit_occupancy {args.arch}: kernels={totals['kernels']} "
          f"bands={totals['bands']} findings={len(findings)}")
    for f in findings:
        print("FAIL:", f, file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
