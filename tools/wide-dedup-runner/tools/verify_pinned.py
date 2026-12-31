#!/usr/bin/env python3
"""Fail-closed verifier for HALO-46 pinned HALO-28 dedup_wide + guard-04 sources."""
import argparse
import hashlib
import sys
from pathlib import Path

# Runner pins (must match src/wide_host.cpp pinned_sources()).
PINNED = [
    ("halo28/dedup_wide.hip",
     "edb3ec953c3e9ef9e1271f258f5457bcc4b7522f49d96c196e12abfd625d369d"),
    ("halo28/dedup_wide.h",
     "dafa6ecc3ce04ac11c1eb733f14d0bf2f3dd8a965dd4dd9f070c7bdda2c32db0"),
    ("halo28/wide_dedup_helpers.hpp",
     "f38ad1072ebbc63a96f955ec5fc7f50052e63ee71703e3a053d1fe22cd0ef4a4"),
    ("kernels/linear.hip",
     "40bf078d575bcafaef0e01aaaa7f9c74f0195303ffc278c953fd59b156325366"),
    ("kernels/common.hpp",
     "6478b37af0fb6afca798a9aadf8d2902fa9e4f4ca89706742bf74d35b80b6081"),
    ("kernels/formats.hpp",
     "345477d29bb5c3efbe6d4840e652ce84704443dda711e418a645ca72efadb666"),
    ("kernels/wave.hpp",
     "82ba307856708625f38ce023dd2c35e48156122de76a09a1134fdc5dc58d7c0e"),
    ("kernels/packed.hpp",
     "87a7ef8e6b0a2f7d018640f0a7defa7b67eedbd72b5683e9d1ea271267d010b2"),
    ("kernels/grouped.hpp",
     "61d81dac553af09c2d5c27ab3f94a4638face87310514d7942997d65a4901c25"),
    ("kernels/selection.hpp",
     "f6a44f62730e1546659fef958144c93ff25949179695b39da191c8e7cbbf4044"),
    ("kernels/variants.hpp",
     "13da32cb966f1ed9d3cd25f1216d0d68bb4a71acd3f0f1d73a85671c1ecd5c82"),
    ("kernels/router.hpp",
     "0956bbbc7d4275985bcdb284d29f50eabea4591c907a34b5ccad78ef4e35afe5"),
    ("kernels/hc.hpp",
     "21cf58c2ea05e80cf3d95a122f8b9e5c7c827669698722ab6e477afe1da70f88"),
    ("kernels/ops.hip",
     "3a47a5833bc16bfa8176fb6685eea48caa3bd892f81d8f3994befb6f9a3d47c9"),
    ("kernels/include/halomesh_kernels.h",
     "b301adf819986ef8b029a0c105652cadf5c5b6b53a67005cf32e30ff18d24ac4"),
]

# Host oracle + HALO-28 reference device-code pin (used by qualification logs).
ORACLE = [
    ("halo28/wide_dedup_oracle.cpp",
     "7067df3240d116db8d4d3575b5c93657eca890f1dd27c260d76fea4c9390ad90"),
]

REFERENCE_OBJECTS = [
    ("HALO-28 libhalo28_wide.so (dedup_wide device-code reference)",
     "14e67aa54d417c39b9ccc755bd3f3a4aae5d63c6232d6507029899cc753009e6"),
    ("HALO-26 linear.o (guard-04 linear device-code reference)",
     "beaf48ac51386d91647fd5b3663cd9e1251e8330d38b439235c9ae4e26a5acb0"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pinned-dir", default="pinned")
    ap.add_argument("--halo28-ref", default=None,
                    help="optional path to HALO-28 libhalo28_wide.so to hash-check")
    ap.add_argument("--halo26-ref", default=None,
                    help="optional path to HALO-26 linear.o to hash-check")
    args = ap.parse_args()
    pinned = Path(args.pinned_dir)
    errors = []
    checked = 0
    for rel, exp in PINNED + ORACLE:
        p = pinned / rel
        checked += 1
        if not p.is_file():
            errors.append(f"pinned[{rel}]: missing {p}")
            continue
        actual = sha256(p)
        if actual != exp:
            errors.append(f"pinned[{rel}]: SHA-256 mismatch: expected {exp}, got {actual}")
    for opt, (label, exp) in ((args.halo28_ref, REFERENCE_OBJECTS[0]),
                              (args.halo26_ref, REFERENCE_OBJECTS[1])):
        if opt is None:
            continue
        p = Path(opt)
        checked += 1
        if not p.is_file():
            errors.append(f"{label}: missing {p}")
            continue
        actual = sha256(p)
        if actual != exp:
            errors.append(f"{label}: SHA-256 mismatch: expected {exp}, got {actual}")
    if errors:
        print(f"PINNED CHECK FAIL ({len(errors)} errors, {checked} checks)")
        for e in errors:
            print("  -", e)
        return 1
    print(f"PINNED CHECK PASS ({checked} checks; {len(PINNED)} runner pins, "
          f"{len(ORACLE)} oracle pin)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
