# SPDX-License-Identifier: Apache-2.0
"""Verify the assigned source-only input packet against its manifest pin."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

PIN = "d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", required=True, type=Path)
    args = ap.parse_args()
    src = args.source_dir.resolve()
    manifest_path = src / "manifest.sha256"
    manifest_hash = sha256_file(manifest_path)
    print(f"manifest_sha256={manifest_hash}")
    if manifest_hash != PIN:
        print("FAIL manifest pin mismatch")
        return 1
    verified = 0
    excluded = 0
    failures = []
    for line in manifest_path.read_text().splitlines():
        if not line.strip():
            continue
        expected, rel = line.split(None, 1)
        rel = rel.strip()
        if rel.startswith("./runs/") or rel.startswith("./prior/"):
            excluded += 1
            continue
        path = src / rel[2:] if rel.startswith("./") else src / rel
        if not path.is_file():
            failures.append(f"missing {rel}")
            continue
        got = sha256_file(path)
        if got != expected:
            failures.append(f"mismatch {rel} got={got} expected={expected}")
            continue
        verified += 1
    print(f"source_only_verified={verified} excluded_runs_prior={excluded} failures={len(failures)}")
    for f in failures[:10]:
        print("FAIL", f)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
