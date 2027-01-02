#!/usr/bin/env python3
"""Prevent PII, secrets, private network info, and personal local configs from reaching GitHub.

Supports six execution modes:
  --staged             Check staged changes (used by .git/hooks/pre-commit)
  --pre-push           Check all commits/tags being pushed on stdin (used by .git/hooks/pre-push)
  --commit-range SPEC  Check every commit in a git revision range (e.g. origin/main..HEAD)
  --tag TAGREF         Check an annotated tag object's tagger header and message
  --all                Check all git-tracked files (used by GitHub Actions CI)
  --files PATH ...     Check specific files on disk

If <git-common-dir>/info/privacy-local-patterns.txt exists locally (never tracked in git),
each non-empty, non-comment line is compiled as a case-insensitive regex and enforced too.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ZERO_SHA = "0" * 40

FORBIDDEN_PATH_PATTERNS = [
    ("local-agent-config", re.compile(r"(?:^|/)AGENTS\.local\.md$", re.I)),
    ("agent-drafts", re.compile(r"(?:^|/)\.agent-drafts/")),
    ("env-file", re.compile(r"(?:^|/)(?:\.env(?:\.(?!example$)[^/]+)?|[^/]+\.env)$", re.I)),
    ("key-database", re.compile(r"(?:^|/)keys\.db(?:-wal|-shm)?$", re.I)),
    (
        "ssh-or-auth-file",
        re.compile(
            r"(?:^|/)(?:id_rsa|id_ed25519|id_ecdsa|id_dsa|authorized_keys|known_hosts|\.netrc)(?:\.pub)?$",
            re.I,
        ),
    ),
    ("cert-or-key-file", re.compile(r"\.(?:pem|key|p12|pfx|kdbx)$", re.I)),
    ("local-logs", re.compile(r"(?:^|/)(?:logs|metrics)/")),
]

SECRET_PATTERNS = [
    ("private-key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----")),
    ("ssh-public-key", re.compile(r"\b(?:ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(?:256|384|521)|sk-ssh-[a-z0-9@.-]+)\s+AAAA[A-Za-z0-9+/]{20,}")),
    ("halomesh-api-key", re.compile(r"\bhm1_[A-Za-z0-9_-]{28,}\b")),
    ("openai-key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("github-token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("aws-access-key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("tailscale-auth-key", re.compile(r"\btskey-[A-Za-z0-9_-]{16,}\b")),
    ("huggingface-token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("jwt-token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("bearer-token", re.compile(r"\bAuthorization\s*:\s*Bearer\s+[A-Za-z0-9._~+/=-]{20,}\b", re.I)),
]

# Private/LAN/Tailscale/link-local IPv4 addresses (capturing optional /prefix so only canonical CIDRs pass)
PRIVATE_IPV4_RE = re.compile(
    r"(?<![0-9.])("
    r"10\.(?:\d{1,3}\.){2}\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}|"
    r"169\.254\.\d{1,3}\.\d{1,3}"
    r")(/\d{1,2}\b)?(?!(?:\.[0-9]|[0-9]))"
)
CANONICAL_DOC_CIDRS = {
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "100.64.0.0/10",
    "169.254.0.0/16",
}

# Private IPv6 (Tailscale/ULA/link-local/IPv4-mapped) and Tailscale MagicDNS
PRIVATE_IPV6_RE = re.compile(
    r"(?:"
    r"(?<![0-9a-fA-F:])(?:fd7a:115c:a1e0:[0-9a-fA-F:]+|f[cd][0-9a-fA-F]{2}:[0-9a-fA-F]*:[0-9a-fA-F:]+|fe80:[0-9a-fA-F:]*:[0-9a-fA-F:]*)|"
    r"::ffff:(?:10\.|172\.(?:1[6-9]|2\d|3[01])\.|192\.168\.|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.|169\.254\.)\d{1,3}(?:\.\d{1,3}){1,2}"
    r")(?:/\d{1,3}\b)?",
    re.I,
)
CANONICAL_IPV6_CIDRS = {"fc00::/7", "fd00::/8", "fe80::/10", "fd7a:115c:a1e0::/48"}
TAILSCALE_DNS_RE = re.compile(r"\b[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.[a-z0-9-]+\.ts\.net\b", re.I)

# Home directory paths exposing a real local username
HOME_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])/(?:home|Users)/([A-Za-z0-9._-]+)(?=/|\b)|"
    r"[A-Za-z]:\\Users\\([A-Za-z0-9._-]+)(?=\\|\b))"
)
SAFE_PLACEHOLDER_USERS = {
    "user",
    "ubuntu",
    "runner",
    "ci",
    "builder",
    "halomesh",
    "example",
    "nobody",
    "root",
}

# Personal email domains that should never appear in source, docs, or commit metadata
PERSONAL_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@(?:"
    r"gmail\.com|googlemail\.com|yahoo\.[a-z.]+|outlook\.[a-z.]+|hotmail\.[a-z.]+|"
    r"live\.[a-z.]+|icloud\.com|me\.com|proton\.me|protonmail\.com|pm\.me|"
    r"fastmail\.[a-z.]+|hey\.com|aol\.com|gmx\.[a-z.]+|zoho\.com"
    r")\b",
    re.I,
)

# Personal local agent-harness paths (keep personal workflows out of tracked repos)
PERSONAL_HARNESS_PATH_RE = re.compile(
    r"(?:~/|\$HOME/|\$\{HOME\}/)(?:\.(?:agents|codex|omp|gemini|t3|claude)/|\.config/opencode/)"
)

# Narrow allowlist for synthetic RFC1918/metadata unit-test fixtures under */tests/*
TEST_FILE_RE = re.compile(r"(?:^|/)tests?/|(^|/)test_[^/]+\.(?:c|cc|cpp|h|hpp|rs|py|ts)$")
SYNTHETIC_TEST_IPS = re.compile(
    r"^(?:10\.0\.0\.(?:1|2|10)|10\.10\.(?:12|13)\.\d{1,3}|169\.254\.169\.254)$"
)
SYNTHETIC_TEST_HM_KEY = re.compile(r"^hm1_.*(?:test|wrong|mock|dummy|fake|example)", re.I)
HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def run_git(repo: Path, args: list[str], *, check: bool = True) -> bytes:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
    )
    if check and proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed ({proc.returncode}): {err}")
    return proc.stdout


def load_local_patterns(repo: Path, explicit_file: Path | None) -> list[tuple[str, re.Pattern[str]]]:
    """Load optional untracked local patterns from <git-common-dir>/info/privacy-local-patterns.txt."""
    patterns: list[tuple[str, re.Pattern[str]]] = []
    if explicit_file is not None:
        pat_file = explicit_file
        if not pat_file.is_file():
            raise RuntimeError(f"Explicit --local-patterns file not found: {pat_file}")
    else:
        try:
            common = run_git(repo, ["rev-parse", "--git-common-dir"]).decode("utf-8").strip()
            common_path = Path(common)
            if not common_path.is_absolute():
                common_path = (repo / common_path).resolve()
            pat_file = common_path / "info" / "privacy-local-patterns.txt"
        except RuntimeError:
            return patterns
        if not pat_file.is_file():
            return patterns

    for idx, raw in enumerate(pat_file.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            patterns.append((f"local-pattern:{idx}", re.compile(line, re.I)))
        except re.error as exc:
            raise RuntimeError(f"Invalid regex in {pat_file}:{idx}: {exc}") from exc
    return patterns


def check_forbidden_path(rel_path: str) -> list[str]:
    hits: list[str] = []
    norm = rel_path.replace("\\", "/")
    for label, rx in FORBIDDEN_PATH_PATTERNS:
        if rx.search(norm):
            hits.append(f"{norm}: forbidden path ({label})")
    return hits


def decode_blob(data: bytes) -> str | None:
    """Decode UTF-8 or UTF-16 text blobs; return None for true binary blobs."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            return None
    sample = data[:8192]
    if b"\x00" in sample:
        # Check BOM-less UTF-16LE/BE heuristics (alternating ASCII + NUL)
        if len(sample) >= 4 and len(sample) % 2 == 0:
            even_nul = sum(1 for b in sample[0::2] if b == 0)
            odd_nul = sum(1 for b in sample[1::2] if b == 0)
            half = len(sample) // 2
            if odd_nul > half * 0.7 and even_nul < half * 0.1:
                try:
                    return data.decode("utf-16-le")
                except UnicodeDecodeError:
                    return None
            if even_nul > half * 0.7 and odd_nul < half * 0.1:
                try:
                    return data.decode("utf-16-be")
                except UnicodeDecodeError:
                    return None
        return None
    return data.decode("utf-8", errors="replace")


def scan_text(
    location: str,
    text: str,
    local_patterns: list[tuple[str, re.Pattern[str]]],
    *,
    rel_path: str = "",
    check_harness_paths: bool = True,
) -> list[str]:
    """Scan decoded text for PII, secrets, private IPs, and local custom patterns.

    Redacts raw matched values from stderr output so leaked PII is never echoed into public logs.
    """
    hits: list[str] = []
    is_test_file = bool(rel_path and TEST_FILE_RE.search(rel_path))

    for lineno, raw_line in enumerate(text.split("\n"), 1):
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        loc = f"{location}:{lineno}"
        for label, rx in SECRET_PATTERNS:
            for sm in rx.finditer(line):
                if (
                    label == "halomesh-api-key"
                    and is_test_file
                    and SYNTHETIC_TEST_HM_KEY.match(sm.group(0))
                ):
                    continue
                hits.append(f"{loc}: possible secret ({label})")
                break

        for ip_m in PRIVATE_IPV4_RE.finditer(line):
            ip = ip_m.group(1)
            prefix = ip_m.group(2) or ""
            full = ip + prefix
            if full in CANONICAL_DOC_CIDRS:
                continue
            if is_test_file and not prefix and SYNTHETIC_TEST_IPS.match(ip):
                continue
            hits.append(f"{loc}: private/LAN/Tailscale IPv4 address")

        for ip6_m in PRIVATE_IPV6_RE.finditer(line):
            matched_ip6 = ip6_m.group(0).lower()
            if matched_ip6 in CANONICAL_IPV6_CIDRS:
                continue
            if (
                is_test_file
                and matched_ip6.startswith("::ffff:")
                and SYNTHETIC_TEST_IPS.match(matched_ip6[7:])
            ):
                continue
            hits.append(f"{loc}: private/ULA/Tailscale IPv6 address")

        if TAILSCALE_DNS_RE.search(line):
            hits.append(f"{loc}: Tailscale MagicDNS hostname")

        for hm in HOME_PATH_RE.finditer(line):
            uname = (hm.group(1) or hm.group(2) or "").lower()
            if uname and uname not in SAFE_PLACEHOLDER_USERS:
                hits.append(f"{loc}: local user home path")

        if PERSONAL_EMAIL_RE.search(line):
            hits.append(f"{loc}: personal email address")

        if check_harness_paths and PERSONAL_HARNESS_PATH_RE.search(line):
            hits.append(f"{loc}: personal agent-harness config path")

        for label, rx in local_patterns:
            if rx.search(line):
                hits.append(f"{loc}: matched local blocked pattern ({label})")

    return hits


def unquote_git_path(raw: str) -> str:
    """Decode a git C-quoted path if wrapped in double quotes."""
    if not (len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"'):
        return raw
    inner = raw[1:-1]
    out = bytearray()
    i = 0
    while i < len(inner):
        if inner[i] == "\\" and i + 1 < len(inner):
            nxt = inner[i + 1]
            if nxt in "01234567" and i + 3 < len(inner):
                out.append(int(inner[i + 1 : i + 4], 8))
                i += 4
                continue
            esc_map = {"n": 10, "r": 13, "t": 9, "\\": 92, '"': 34}
            if nxt in esc_map:
                out.append(esc_map[nxt])
                i += 2
                continue
        out.extend(inner[i].encode("utf-8"))
        i += 1
    return out.decode("utf-8", errors="replace")


def check_staged(repo: Path, local_patterns: list[tuple[str, re.Pattern[str]]]) -> list[str]:
    hits: list[str] = []
    out = run_git(repo, ["diff", "--cached", "--raw", "--diff-filter=ACMRT", "-z"])
    parts = out.split(b"\x00")
    i = 0
    while i < len(parts):
        entry = parts[i]
        if not entry:
            i += 1
            continue
        meta_str = entry.decode("utf-8", errors="replace")
        # Format: ":old_mode new_mode old_sha new_sha status"
        fields = meta_str.lstrip(":").split()
        if len(fields) < 5:
            i += 1
            continue
        new_mode = fields[1]
        status = fields[4]
        if status.startswith(("R", "C")):
            if i + 2 >= len(parts):
                break
            rel = parts[i + 2].decode("utf-8", errors="replace")
            i += 3
        else:
            if i + 1 >= len(parts):
                break
            rel = parts[i + 1].decode("utf-8", errors="replace")
            i += 2

        hits.extend(check_forbidden_path(rel))
        if new_mode == "160000":
            continue
        blob = run_git(repo, ["show", f":{rel}"])
        if new_mode == "120000":
            target = blob.decode("utf-8", errors="replace")
            hits.extend(scan_text(f"{rel} (symlink)", target, local_patterns, rel_path=rel))
            continue
        text = decode_blob(blob)
        if text is None:
            continue
        hits.extend(scan_text(rel, text, local_patterns, rel_path=rel))
    return hits


def check_all_tracked(repo: Path, local_patterns: list[tuple[str, re.Pattern[str]]]) -> list[str]:
    hits: list[str] = []
    out = run_git(repo, ["ls-files", "-s", "-z"])
    for rec in out.split(b"\x00"):
        if not rec:
            continue
        tab_idx = rec.find(b"\t")
        if tab_idx == -1:
            continue
        meta = rec[:tab_idx].decode("utf-8", errors="replace").split()
        rel = rec[tab_idx + 1 :].decode("utf-8", errors="replace")
        mode = meta[0] if meta else ""

        hits.extend(check_forbidden_path(rel))
        if mode == "160000":
            continue
        fp = repo / rel
        if mode == "120000" or fp.is_symlink():
            target = os.readlink(fp) if fp.is_symlink() else run_git(repo, ["show", f":{rel}"]).decode("utf-8", errors="replace")
            hits.extend(scan_text(f"{rel} (symlink)", target, local_patterns, rel_path=rel))
            continue
        if not fp.is_file():
            continue
        text = decode_blob(fp.read_bytes())
        if text is None:
            continue
        hits.extend(scan_text(rel, text, local_patterns, rel_path=rel))
    return hits


def check_files(
    repo: Path, file_paths: list[str], local_patterns: list[tuple[str, re.Pattern[str]]]
) -> list[str]:
    hits: list[str] = []
    for raw_p in file_paths:
        p = Path(raw_p)
        abs_p = p if p.is_absolute() else (repo / p)
        try:
            rel = str(abs_p.parent.resolve().joinpath(abs_p.name).relative_to(repo.resolve()))
        except ValueError:
            rel = str(p)
        hits.extend(check_forbidden_path(rel))
        if abs_p.is_symlink():
            target = os.readlink(abs_p)
            hits.extend(scan_text(f"{rel} (symlink)", target, local_patterns, rel_path=rel))
            continue
        if not abs_p.is_file():
            continue
        text = decode_blob(abs_p.read_bytes())
        if text is None:
            continue
        hits.extend(scan_text(rel, text, local_patterns, rel_path=rel))
    return hits


def scan_patch_added_lines(
    short_sha: str,
    patch_text: str,
    local_patterns: list[tuple[str, re.Pattern[str]]],
) -> list[str]:
    """Parse unified diff with hunk-count tracking so '++' lines and '++ b/...' cannot spoof headers."""
    hits: list[str] = []
    cur_file = ""
    cur_line = 0
    old_rem = 0
    new_rem = 0

    for raw in patch_text.split("\n"):
        raw_line = raw[:-1] if raw.endswith("\r") else raw
        if old_rem > 0 or new_rem > 0:
            if raw_line.startswith("+"):
                added_text = raw_line[1:]
                line_hits = scan_text(
                    f"commit {short_sha} {cur_file}",
                    added_text,
                    local_patterns,
                    rel_path=cur_file,
                )
                prefix = f"commit {short_sha} {cur_file}:1:"
                for lh in line_hits:
                    if lh.startswith(prefix) and cur_line > 0:
                        lh = f"commit {short_sha} {cur_file}:{cur_line}:" + lh[len(prefix) :]
                    hits.append(lh)
                cur_line += 1
                new_rem -= 1
            elif raw_line.startswith("-"):
                old_rem -= 1
            elif raw_line.startswith(" "):
                cur_line += 1
                old_rem -= 1
                new_rem -= 1
            elif raw_line.startswith("\\"):
                # "\ No newline at end of file"
                pass
            else:
                # Defensive reset if a diff ends unexpectedly
                old_rem = 0
                new_rem = 0
            continue

        if raw_line.startswith("+++ "):
            spec = raw_line[4:]
            if spec == "/dev/null":
                cur_file = ""
            else:
                decoded = unquote_git_path(spec)
                cur_file = decoded[2:] if decoded.startswith("b/") else decoded
            cur_line = 0
        elif raw_line.startswith("@@ "):
            hm = HUNK_HEADER_RE.match(raw_line)
            if hm:
                old_rem = int(hm.group(1)) if hm.group(1) is not None else 1
                cur_line = int(hm.group(2))
                new_rem = int(hm.group(3)) if hm.group(3) is not None else 1
    return hits


def check_commits(
    repo: Path, commits: list[str], local_patterns: list[tuple[str, re.Pattern[str]]]
) -> list[str]:
    """Scan every commit's metadata, changed paths, UTF-16/symlink blobs, and added diff lines."""
    hits: list[str] = []
    seen_hits: set[str] = set()

    def add_hit(h: str) -> None:
        if h not in seen_hits:
            seen_hits.add(h)
            hits.append(h)

    for sha in commits:
        short = sha[:8]
        meta_raw = run_git(
            repo,
            ["show", "-s", "--format=%an%x00%ae%x00%cn%x00%ce%x00%B", sha],
        ).decode("utf-8", errors="replace")
        meta_parts = meta_raw.split("\x00", 4)
        if len(meta_parts) >= 4:
            for field_name, val in (
                ("author-name", meta_parts[0]),
                ("author-email", meta_parts[1]),
                ("committer-name", meta_parts[2]),
                ("committer-email", meta_parts[3]),
            ):
                for mh in scan_text(
                    f"commit {short} ({field_name})",
                    val,
                    local_patterns,
                    rel_path="",
                    check_harness_paths=True,
                ):
                    add_hit(mh)
        msg_body = meta_parts[4] if len(meta_parts) > 4 else ""
        for mh in scan_text(
            f"commit {short} message",
            msg_body,
            local_patterns,
            rel_path="",
            check_harness_paths=True,
        ):
            add_hit(mh)

        # Include -m so merge commits ("evil merges") are scanned, and T for typechanges
        raw_out = run_git(
            repo,
            [
                "-c",
                "core.quotepath=false",
                "diff-tree",
                "-m",
                "--root",
                "--no-commit-id",
                "--raw",
                "-r",
                "--diff-filter=ACMRT",
                "-z",
                sha,
            ],
        )
        parts = raw_out.split(b"\x00")
        checked_blobs: set[tuple[str, str]] = set()
        i = 0
        while i < len(parts):
            entry = parts[i]
            if not entry:
                i += 1
                continue
            meta_str = entry.decode("utf-8", errors="replace")
            fields = meta_str.lstrip(":").split()
            if len(fields) < 5:
                i += 1
                continue
            new_mode = fields[1]
            new_sha = fields[3]
            status = fields[4]
            if status.startswith(("R", "C")):
                if i + 2 >= len(parts):
                    break
                rel = parts[i + 2].decode("utf-8", errors="replace")
                i += 3
            else:
                if i + 1 >= len(parts):
                    break
                rel = parts[i + 1].decode("utf-8", errors="replace")
                i += 2

            for fh in check_forbidden_path(rel):
                add_hit(f"commit {short} {fh}")
            if new_mode == "160000" or new_sha == ZERO_SHA:
                continue
            key = (rel, new_sha)
            if key in checked_blobs:
                continue
            checked_blobs.add(key)

            # Explicitly scan symlink targets and UTF-16 text files (which git diff treats as binary)
            if new_mode == "120000":
                blob = run_git(repo, ["cat-file", "blob", new_sha])
                target = blob.decode("utf-8", errors="replace")
                for sh in scan_text(
                    f"commit {short} {rel} (symlink)", target, local_patterns, rel_path=rel
                ):
                    add_hit(sh)
            else:
                blob = run_git(repo, ["cat-file", "blob", new_sha])
                if b"\x00" in blob[:8192]:
                    decoded = decode_blob(blob)
                    if decoded is not None:
                        for bh in scan_text(
                            f"commit {short} {rel}", decoded, local_patterns, rel_path=rel
                        ):
                            add_hit(bh)

        patch = run_git(
            repo,
            [
                "-c",
                "core.quotepath=false",
                "diff-tree",
                "-m",
                "--root",
                "--no-commit-id",
                "-p",
                "--unified=0",
                "--no-color",
                sha,
            ],
        ).decode("utf-8", errors="replace")
        for ph in scan_patch_added_lines(short, patch, local_patterns):
            add_hit(ph)

    return hits


def check_commit_range(
    repo: Path, revspec: str, local_patterns: list[tuple[str, re.Pattern[str]]]
) -> list[str]:
    out = run_git(repo, ["rev-list", revspec]).decode("utf-8").strip()
    commits = [c for c in out.splitlines() if c]
    return check_commits(repo, commits, local_patterns)


def commit_exists(repo: Path, sha: str) -> bool:
    proc = subprocess.run(
        ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
        cwd=str(repo),
        capture_output=True,
    )
    return proc.returncode == 0


def check_tag(
    repo: Path, tag_ref: str, local_patterns: list[tuple[str, re.Pattern[str]]]
) -> list[str]:
    """Scan an annotated tag object's metadata and message (no-op for lightweight tags)."""
    sha = run_git(repo, ["rev-parse", "--verify", tag_ref]).decode("utf-8").strip()
    obj_type = run_git(repo, ["cat-file", "-t", sha]).decode("utf-8").strip()
    if obj_type != "tag":
        return []
    tag_body = run_git(repo, ["cat-file", "tag", sha]).decode("utf-8", errors="replace")
    return scan_text(
        f"tag {sha[:8]}",
        tag_body,
        local_patterns,
        rel_path="",
        check_harness_paths=True,
    )


def check_pre_push_stdin(
    repo: Path,
    stdin_text: str,
    local_patterns: list[tuple[str, re.Pattern[str]]],
    *,
    remote_name: str = "",
) -> list[str]:
    hits: list[str] = []
    commits_seen: list[str] = []
    seen_set: set[str] = set()

    configured_remotes = set(
        run_git(repo, ["remote"]).decode("utf-8", errors="replace").splitlines()
    )
    remote_exclude = [f"--remotes={remote_name}"] if remote_name in configured_remotes else []

    for line in stdin_text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        _local_ref, local_sha, _remote_ref, remote_sha = parts[:4]
        if local_sha == ZERO_SHA:
            continue

        obj_type = run_git(repo, ["cat-file", "-t", local_sha]).decode("utf-8").strip()
        if obj_type == "tag":
            tag_body = run_git(repo, ["cat-file", "tag", local_sha]).decode(
                "utf-8", errors="replace"
            )
            hits.extend(
                scan_text(
                    f"tag {local_sha[:8]}",
                    tag_body,
                    local_patterns,
                    rel_path="",
                    check_harness_paths=True,
                )
            )
            target_commit = f"{local_sha}^{{commit}}"
        else:
            target_commit = local_sha

        if remote_sha != ZERO_SHA and commit_exists(repo, remote_sha):
            rev_args = ["rev-list", f"{remote_sha}..{target_commit}"]
        elif remote_exclude:
            rev_args = ["rev-list", target_commit, "--not", *remote_exclude]
        else:
            # Unknown remote or raw URL: fail closed and scan all commits reachable from target
            rev_args = ["rev-list", target_commit]

        out = run_git(repo, rev_args).decode("utf-8").strip()
        for sha in out.splitlines():
            if sha and sha not in seen_set:
                seen_set.add(sha)
                commits_seen.append(sha)

    hits.extend(check_commits(repo, commits_seen, local_patterns))
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Block PII, secrets, private IPs, and personal local configs from git/GitHub."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true", help="Scan git staged files (pre-commit)")
    mode.add_argument(
        "--pre-push",
        action="store_true",
        help="Scan all commits/tags listed on git pre-push stdin",
    )
    mode.add_argument(
        "--commit-range",
        metavar="REVSPEC",
        help="Scan all commits in a git rev-list range (e.g. origin/main..HEAD)",
    )
    mode.add_argument(
        "--tag",
        metavar="TAGREF",
        help="Scan an annotated tag object's tagger header and message",
    )
    mode.add_argument("--all", action="store_true", help="Scan all git-tracked files (CI)")
    mode.add_argument("--files", nargs="+", help="Scan explicit file paths")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Repository root path")
    parser.add_argument(
        "--remote",
        default="",
        help="Git remote name passed by pre-push hook ($1) to scope new-branch exclusions",
    )
    parser.add_argument(
        "--local-patterns",
        type=Path,
        default=None,
        help="Optional path to untracked local regex blocklist",
    )
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    try:
        local_patterns = load_local_patterns(repo, args.local_patterns)
        if args.staged:
            hits = check_staged(repo, local_patterns)
        elif args.pre_push:
            hits = check_pre_push_stdin(
                repo, sys.stdin.read(), local_patterns, remote_name=args.remote
            )
        elif args.commit_range:
            hits = check_commit_range(repo, args.commit_range, local_patterns)
        elif args.tag:
            hits = check_tag(repo, args.tag, local_patterns)
        elif args.all:
            hits = check_all_tracked(repo, local_patterns)
        else:
            hits = check_files(repo, args.files, local_patterns)
    except RuntimeError as exc:
        print(f"PRIVACY GUARD ERROR: {exc}", file=sys.stderr)
        return 2

    if hits:
        print(
            f"PRIVACY GUARD BLOCKED: found {len(hits)} PII/secret/private-infra issue(s):",
            file=sys.stderr,
        )
        for h in hits[:100]:
            print(f"  - {h}", file=sys.stderr)
        if len(hits) > 100:
            print(f"  ... and {len(hits) - 100} more.", file=sys.stderr)
        print(
            "Fix or scrub the offending content (or squash/clean unpushed history) before committing/pushing.",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
