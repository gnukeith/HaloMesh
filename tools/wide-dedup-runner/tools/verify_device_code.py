#!/usr/bin/env python3
"""Fail-closed comparison of gfx1151 device instruction encodings between two HIP objects.

Hardening (HALO-46 / Zero Two):
- --ours and --ref are distinct files; the reference must be hash-pinned with
  --ref-sha256 (and --ours-sha256 is verified when supplied). Mismatch exits 1
  before any disassembly.
- Each input is copied into its own fresh private extraction directory
  (mkdtemp under TMPDIR); no shared extraction directory is reused.
- Extraction fails closed on missing/empty images, wrong arch bundles, empty
  disassembly, or zero common kernels.
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

LLVM_BIN = "/usr/lib64/rocm/llvm/bin"


def tool(name):
    p = Path(LLVM_BIN) / name
    return str(p) if p.exists() else name


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_bundle(path, arch, tmp):
    work = Path(tmp) / "extract"
    work.mkdir(parents=True, exist_ok=False)
    copy = work / "image"
    shutil.copyfile(path, copy)
    r = subprocess.run([tool("llvm-objdump"), "--offloading", str(copy)],
                       cwd=work, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"objdump --offloading failed for {path}: {r.stderr.strip()}")
    bundles = sorted(work.glob("image.*.hip*-amdgcn-*"))
    if not bundles:
        raise SystemExit(f"{path}: no device bundles extracted")
    match = [b for b in bundles if b.name.endswith("--" + arch)]
    if len(match) != 1:
        raise SystemExit(f"{path}: expected exactly one {arch} bundle, got {[b.name for b in bundles]}")
    if match[0].stat().st_size == 0:
        raise SystemExit(f"{path}: extracted {arch} bundle is empty")
    return match[0]


def parse_disasm(text):
    funcs = {}
    cur = None
    for raw in text.splitlines():
        m = re.match(r"^([0-9a-f]+) <(.+)>:$", raw.strip())
        if m:
            cur = m.group(2)
            funcs.setdefault(cur, [])
            continue
        if cur is None:
            continue
        m = re.search(r"//\s*([0-9A-Fa-f]+):\s*([0-9A-Fa-f ]+)", raw)
        if not m:
            continue
        enc = " ".join(m.group(2).split())
        if enc:
            funcs[cur].append(enc)
    return {k: v for k, v in funcs.items() if v}


def profile(path, arch):
    tmpdir = os.environ.get("TMPDIR")
    if not tmpdir or not Path(tmpdir).is_dir():
        raise SystemExit("FAIL: TMPDIR must point to an existing private directory")
    tmp = tempfile.mkdtemp(prefix="halo46_devcode_", dir=tmpdir)
    try:
        bundle = extract_bundle(path, arch, tmp)
        r = subprocess.run([tool("llvm-objdump"), "-d", "--mcpu=" + arch, str(bundle)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"disassemble failed for {bundle}: {r.stderr.strip()}")
        funcs = parse_disasm(r.stdout)
        if not funcs:
            raise SystemExit(f"{path}: disassembly produced no kernel functions")
        return funcs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="gfx1151")
    ap.add_argument("--ours", required=True)
    ap.add_argument("--ours-sha256", default=None)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-sha256", required=True)
    ap.add_argument("--label", default="device-code")
    args = ap.parse_args()

    ours_p = Path(args.ours)
    ref_p = Path(args.ref)
    if not ours_p.is_file() or not ref_p.is_file():
        raise SystemExit(f"missing input: {args.ours} or {args.ref}")
    if ours_p.resolve() == ref_p.resolve():
        raise SystemExit("FAIL: --ours and --ref resolve to the same file; reference must be distinct")
    if not re.fullmatch(r"[0-9a-f]{64}", args.ref_sha256):
        raise SystemExit("FAIL: --ref-sha256 must be a lowercase 64-hex SHA-256")
    if args.ours_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", args.ours_sha256):
        raise SystemExit("FAIL: --ours-sha256 must be a lowercase 64-hex SHA-256")
    ours_sha = sha256_file(ours_p)
    ref_sha = sha256_file(ref_p)
    if ref_sha != args.ref_sha256:
        raise SystemExit(f"FAIL: reference SHA-256 mismatch: expected {args.ref_sha256}, got {ref_sha}")
    if args.ours_sha256 is not None and ours_sha != args.ours_sha256:
        raise SystemExit(f"FAIL: ours SHA-256 mismatch: expected {args.ours_sha256}, got {ours_sha}")

    a = profile(ours_p, args.arch)
    b = profile(ref_p, args.arch)
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    mismatches = []
    total_insns = 0
    common = sorted(set(a) & set(b))
    for name in common:
        if a[name] != b[name]:
            mismatches.append(name)
        total_insns += len(a[name])
    print(f"[{args.label}] ours={args.ours} sha256={ours_sha}")
    print(f"[{args.label}] ref={args.ref} sha256={ref_sha}")
    print(f"  kernels ours={len(a)} ref={len(b)} common={len(common)} "
          f"matching_encodings={len(common) - len(mismatches)}/{len(common)}")
    print(f"  instruction_encodings_compared={total_insns}")
    if only_a:
        print(f"  only_in_ours ({len(only_a)}): {only_a[:5]}")
    if only_b:
        print(f"  only_in_ref ({len(only_b)}): {only_b[:5]}")
    if mismatches:
        print(f"  MISMATCHED_KERNELS ({len(mismatches)}): {mismatches[:10]}")
    if not common or only_a or only_b or mismatches:
        print("  RESULT: FAIL")
        raise SystemExit(1)
    print("  RESULT: PASS (device instruction encodings identical)")


if __name__ == "__main__":
    sys.exit(main())
