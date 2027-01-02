#!/usr/bin/env python3
"""Privacy and credential scan for HALO-12 deliverables.

Modes:
  package (default): scan the harness package, tests and scripts for embedded
    credentials, personal paths, hardcoded tmp paths and remote-shell commands.
  handoff: scan a handoff/report tree for credentials, personal paths and
    private divergence data (token IDs, prompts, responses, request hashes,
    keyed digests) in JSON, Markdown and shipped .log/.txt logs. Exit code 0
    only when clean. The
    verbatim prior-findings files under prior-findings/ are exempt from
    marker checks so exact decision-record/ledger wording is preserved, and
    PRIOR_OBJECTIONS.md is additionally exempt from the evidence-path check
    because its historical rows quote evidence directory paths verbatim;
    credential checks still apply to every file.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_FAKE = {"secret-test-key-value"}
CREDENTIAL_PATTERNS = (
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private key material"),
    (re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"), "GitHub token pattern"),
    (re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"), "API secret key pattern"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "AWS access key pattern"),
    (re.compile(r"Authorization:\s*Bearer\s+[A-Za-z0-9._-]{8,}"), "literal bearer credential"),
)
PATH_PATTERNS = (
    (re.compile("/" + r"home/[A-Za-z0-9_.-]+"), "personal home path"),
    (re.compile("/" + r"Users/[A-Za-z0-9_.-]+"), "personal Users path"),
    (re.compile("/" + r"tmp/"), "hardcoded tmp path"),
)
REMOTE_PATTERNS = (
    (re.compile(r"\b(?:ssh|scp|rsync)\s+[A-Za-z0-9_.-]+@"), "remote shell command"),
)
HANDOFF_DENY_KEYS = {
    "request_sha",
    "request_sha256",
    "request_hash",
    "request_hashes",
    "keyed_digest",
    "keyed_digests",
    "token_chains",
    "token_chains_sha256",
    "raw_prompt",
    "raw_response",
    "prompt_text",
    "response_text",
    "visible_sha256",
}
HANDOFF_DENY_WHEN_CONTENT = {"tokens", "prompt", "response", "text"}
HANDOFF_PRIVATE_TOKEN_ID_KEYS = {"prompt_token_ids", "completion_token_ids"}
HANDOFF_TEXT_FORBIDDEN = ("request_sha", "keyed_digest", "token_chains", "prompt_token_ids", "completion_token_ids")
ALLOWED_EVIDENCE_KEYS = {
    "raw_token_ids_retained",
    "prompt_tokens_consumed",
    "prompt_token_count",
    "prompt_sha256",
    "source_sha256",
    "artifact_sha256",
    "record_sha256",
    "sha256",
}


def _iter_files(paths):
    for path in paths:
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and "__pycache__" not in child.parts and child.suffix in (".py", ".md", ".json", ".txt", ".jsonl", ".log", ".sha256"):
                    yield child
        elif path.is_file():
            yield path


def _text_errors(path: Path, text: str, *, package_mode: bool, allow_evidence_paths: bool = False, allow_verbatim_markers: bool = False):
    errors = []
    for pattern, label in CREDENTIAL_PATTERNS:
        for match in pattern.finditer(text):
            if match.group(0) in ALLOWED_FAKE:
                continue
            errors.append(f"{path}: {label}")
    if not allow_evidence_paths:
        for pattern, label in PATH_PATTERNS:
            for match in pattern.finditer(text):
                errors.append(f"{path}: {label}: {match.group(0)[:30]}")
    for pattern, label in REMOTE_PATTERNS:
        for match in pattern.finditer(text):
            errors.append(f"{path}: {label}")
    if not package_mode and path.suffix in (".md", ".txt", ".log") and not allow_verbatim_markers:
        for token in HANDOFF_TEXT_FORBIDDEN:
            if token in text:
                errors.append(f"{path}: forbidden private-data marker: {token}")
    return errors


def _json_errors(path: Path, value, trail="$"):
    errors = []
    if isinstance(value, dict):
        for key, child in value.items():
            lowered = str(key).lower()
            if lowered in HANDOFF_DENY_KEYS and lowered not in ALLOWED_EVIDENCE_KEYS:
                errors.append(f"{path}:{trail}.{key}: forbidden private-data key")
            if lowered in HANDOFF_PRIVATE_TOKEN_ID_KEYS and (
                (isinstance(child, list) and child) or (isinstance(child, str) and child)
            ):
                errors.append(f"{path}:{trail}.{key}: forbidden token-ID value")
            if lowered in HANDOFF_DENY_WHEN_CONTENT:
                if isinstance(child, list) and child:
                    errors.append(f"{path}:{trail}.{key}: forbidden non-empty list")
                elif isinstance(child, str) and child:
                    errors.append(f"{path}:{trail}.{key}: forbidden non-empty string")
            if lowered in ("api_key", "apikey", "authorization", "password", "secret", "receipt_key"):
                errors.append(f"{path}:{trail}.{key}: credential-like key")
            errors.extend(_json_errors(path, child, f"{trail}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            errors.extend(_json_errors(path, child, f"{trail}[{index}]"))
    return errors


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["package", "handoff"], default="package")
    parser.add_argument("--paths", nargs="*", default=None)
    args = parser.parse_args(argv)
    if args.paths:
        paths = [Path(item) for item in args.paths]
    elif args.mode == "package":
        paths = [ROOT / name for name in ("matched_harness", "tests", "scripts")]
    else:
        paths = [ROOT]
    errors = []
    scanned = []
    for path in _iter_files(paths):
        scanned.append(str(path))
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            errors.append(f"{path}: unreadable")
            continue
        allow_evidence_paths = (
            args.mode == "handoff"
            and path.name == "PRIOR_OBJECTIONS.md"
            and path.parent.name == "prior-findings"
        )
        allow_verbatim_markers = (
            args.mode == "handoff"
            and path.parent.name == "prior-findings"
            and path.name in ("PRIOR_OBJECTIONS.md", "PKT-02-OBJECTIONS.md", "PKT-08-OBJECTIONS.md")
        )
        errors.extend(
            _text_errors(
                path,
                text,
                package_mode=args.mode == "package",
                allow_evidence_paths=allow_evidence_paths,
                allow_verbatim_markers=allow_verbatim_markers,
            )
        )
        if args.mode == "handoff" and path.suffix == ".json":
            try:
                parsed = json.loads(text)
            except ValueError:
                errors.append(f"{path}: invalid JSON")
                continue
            errors.extend(_json_errors(path, parsed))
    result = {"ok": not errors, "mode": args.mode, "files_scanned": len(scanned), "errors": errors}
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
