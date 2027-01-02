#!/usr/bin/env python3
"""Write a sorted SHA-256 MANIFEST.sha256 for a handoff directory."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    root = Path(args.directory).resolve()
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 2
    output = Path(args.output).resolve() if args.output else root / "MANIFEST.sha256"
    entries = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if "__pycache__" in rel.parts or rel.name == "MANIFEST.sha256" or path == output:
            continue
        if "private" in rel.parts:
            continue
        entries.append((rel.as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()))
    lines = [f"{digest}  {rel}" for rel, digest in entries]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(entries)} entries to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
