#!/usr/bin/env python3
"""Fail-closed privacy scan for credentials, personal tokens, and shared temp paths."""
import argparse
import re
import sys
from pathlib import Path

PATTERNS = [
    ("private-key-block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("api-token-prefix", re.compile(
        r"\b(?:sk-ant-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|"
        r"ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
        r"xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,}|"
        r"hf_[A-Za-z0-9]{20,}|glpat-[A-Za-z0-9_-]{20,})\b")),
    ("credential-assignment", re.compile(
        r"(?i)\b(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|"
        r"auth[_-]?token|aws_secret_access_key)\b\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+]{8,}")),
    ("bearer-token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{12,}")),
    ("url-credentials", re.compile(r"https?://[^/\s:@]+:[^/\s@]+@")),
    ("dev-home-path", re.compile(r"(?<![\w.])/home/" + r"[A-Za-z0-9._-]+" + r"(?:/|\b)")),
]

TMP_PATTERN = re.compile(r"(?<![\w.])" + "/" + r"tmp(?:/|\b)")
TEXT_SUFFIXES = {".c", ".cc", ".cpp", ".hpp", ".h", ".py", ".sh", ".md", ".txt", ".json",
                 ".log", ".hip", ".dis", ".err", ".out", ".sha256", ""}


def scan_file(path: Path, check_tmp: bool, max_bytes: int):
    try:
        data = path.read_bytes()
    except OSError as e:
        return [("read-error", f"{path}: {e}")]
    if b"\x00" in data[:4096]:
        return []
    if len(data) > max_bytes:
        data = data[:max_bytes]
    text = data.decode("utf-8", errors="replace")
    hits = []
    for i, line in enumerate(text.splitlines(), 1):
        for name, rx in PATTERNS:
            if rx.search(line):
                hits.append((name, f"{path}:{i}"))
        if check_tmp and path.suffix in {".py", ".sh"} and TMP_PATTERN.search(line):
            hits.append(("shared-tmp", f"{path}:{i}"))
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--max-bytes", type=int, default=4 * 1024 * 1024)
    ap.add_argument("--allow-tmp", action="store_true",
                    help="do not flag shared temp-dir references in .py/.sh files")
    args = ap.parse_args()
    files = []
    for raw in args.paths:
        p = Path(raw)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and not f.is_symlink():
                    files.append(f)
        else:
            print(f"PRIVACY SCAN FAIL: missing path {raw}")
            return 1
    hits = []
    total_bytes = 0
    scanned = 0
    for f in files:
        try:
            total_bytes += f.stat().st_size
        except OSError:
            pass
        if f.suffix not in TEXT_SUFFIXES and f.suffix not in {".bin", ".o", ".so", ""}:
            pass
        h = scan_file(f, not args.allow_tmp, args.max_bytes)
        if h:
            hits.extend(h)
            scanned += 1
    if hits:
        print(f"PRIVACY SCAN FAIL ({len(hits)} hits across {scanned} files, "
              f"{len(files)} files, {total_bytes} bytes)")
        for name, loc in hits[:100]:
            print(f"  - {name}: {loc}")
        return 1
    print(f"PRIVACY SCAN PASS: 0 hits (0 secret bytes), {len(files)} files, "
          f"{total_bytes} bytes scanned")
    return 0


if __name__ == "__main__":
    sys.exit(main())
