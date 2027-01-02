#!/usr/bin/env python3
"""Static integrity checks for the HALO-12 matched harness deliverable.

Checks: AST parse of every Python file; stdlib-only import allowlist; no
shell/network/cluster calls outside the documented answer-key sandbox and
NemoChonk urllib adapter; no hardcoded personal paths or /tmp; no embedded
credentials; JSON-schema export mirrors the frozen contract constants.
Exit code 0 only when every check passes.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("matched_harness", "tests", "scripts")
ALLOWED_STDLIB = {
    "__future__", "argparse", "ast", "collections", "contextlib", "copy", "dataclasses",
    "datetime", "hashlib", "io", "json", "math", "os", "pathlib", "random", "re", "resource",
    "shutil", "signal", "subprocess", "sys", "tempfile", "time", "typing", "unittest", "urllib",
}
LOCAL_MODULES = {"matched_harness", "test_helpers", "test_nemochonk"}
SUBPROCESS_ALLOWED = {"answer_keys.py", "qualify.py"}
URLLIB_ALLOWED = {"nemochonk.py"}
FORBIDDEN_CALL_ATTRS = {"system", "popen", "spawnl", "spawnlp", "spawnv", "spawnvp", "fork", "execv", "execvp"}
FORBIDDEN_NAMES = {"eval", "exec", "compile", "__import__", "breakpoint"}
FORBIDDEN_TEXT_PATTERNS = (
    (re.compile("/" + r"home/[A-Za-z0-9_.-]+"), "personal home path"),
    (re.compile("/" + r"Users/[A-Za-z0-9_.-]+"), "personal Users path"),
    (re.compile("/" + r"tmp/"), "hardcoded tmp path"),
    (re.compile(r"\b(?:ssh|scp|rsync)\s+[A-Za-z0-9_.-]+@"), "remote shell command"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private key material"),
    (re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"), "GitHub token pattern"),
    (re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"), "API secret key pattern"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "AWS access key pattern"),
)
# The NemoChonk adapter deliberately accepts an API key argument/env variable,
# and tests assert it is never recorded; the literal fixture below is fake.
ALLOWED_FAKE_KEYS = {"secret-test-key-value"}


def _iter_py_files():
    files = []
    for directory in SCAN_DIRS:
        base = ROOT / directory
        if base.exists():
            files.extend(sorted(base.rglob("*.py")))
    return files


def _check_ast(path: Path, rel: str, errors: list) -> dict:
    try:
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=rel)
    except (SyntaxError, UnicodeDecodeError) as exc:
        errors.append(f"{rel}: parse failure: {type(exc).__name__}")
        return {"imports": [], "calls": []}
    imports = []
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name.split(".")[0])
                if alias.name.startswith("urllib") and path.name != "nemochonk.py":
                    errors.append(f"{rel}: urllib import outside NemoChonk adapter: {alias.name}")
                if alias.name.split(".")[0] == "subprocess" and path.name not in SUBPROCESS_ALLOWED:
                    errors.append(f"{rel}: subprocess import outside allowed files")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                top = node.module.split(".")[0]
                imports.append(top)
                if top == "urllib" and path.name != "nemochonk.py":
                    errors.append(f"{rel}: urllib import outside NemoChonk adapter: {node.module}")
                if top == "subprocess" and path.name not in SUBPROCESS_ALLOWED:
                    errors.append(f"{rel}: subprocess import outside allowed files")
                if top not in ALLOWED_STDLIB and top not in LOCAL_MODULES:
                    errors.append(f"{rel}: non-allowlisted import: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                calls.append(node.func.id)
                if node.func.id in FORBIDDEN_NAMES:
                    errors.append(f"{rel}: forbidden call: {node.func.id}")
                if node.func.id in ("__import__",):
                    errors.append(f"{rel}: forbidden dynamic import")
            elif isinstance(node.func, ast.Attribute):
                calls.append(node.func.attr)
                if node.func.attr in FORBIDDEN_CALL_ATTRS:
                    errors.append(f"{rel}: forbidden process call: {node.func.attr}")
                if node.func.attr == "Popen":
                    for keyword in node.keywords:
                        if keyword.arg == "shell" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True:
                            errors.append(f"{rel}: subprocess shell=True forbidden")
            for keyword in node.keywords:
                if keyword.arg == "shell" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True:
                    errors.append(f"{rel}: shell=True forbidden")
    for top in imports:
        if top not in ALLOWED_STDLIB and top not in LOCAL_MODULES:
            errors.append(f"{rel}: non-allowlisted import: {top}")
    if "urllib.request" in imports and path.name not in URLLIB_ALLOWED:
        errors.append(f"{rel}: urllib.request outside NemoChonk adapter")
    if "subprocess" in imports and path.name not in SUBPROCESS_ALLOWED:
        errors.append(f"{rel}: subprocess outside allowed files")
    for pattern, label in FORBIDDEN_TEXT_PATTERNS:
        for match in pattern.finditer(text):
            value = match.group(0)
            if label == "API secret key pattern" and value in ALLOWED_FAKE_KEYS:
                continue
            errors.append(f"{rel}: {label}: {value[:40]}")
    return {"imports": sorted(set(imports)), "calls": sorted(set(calls))}


def _check_schema(errors: list) -> dict:
    sys.path.insert(0, str(ROOT))
    from matched_harness import schema  # noqa: PLC0415

    exported = schema.export_json_schema()
    json.dumps(exported)
    if exported.get("$id") != "urn:halomesh:divergence-record:1":
        errors.append("schema: wrong $id")
    if schema.SCHEMA_DOC_REVISION != "2026-12-31T05:45Z":
        errors.append("schema: SCHEMA_DOC_REVISION not at rev 05:45Z")
    if "unknown" not in schema.DRAFT_SOURCES:
        errors.append("schema: draft_source enum missing unknown")
    step_enum = exported["properties"]["sides"]["properties"]["A"]["properties"]["steps"]["oneOf"][0]["items"]["properties"]["draft_source"]["enum"]
    if "unknown" not in step_enum:
        errors.append("schema: exported draft_source enum missing unknown")
    required = set(exported.get("required", []))
    for field in ("record_type", "workload", "controls", "sides", "comparison", "extras"):
        if field not in required:
            errors.append(f"schema: top-level required missing {field}")
    controls_required = set(exported["properties"]["controls"]["required"])
    for field in ("arm_left", "arm_right", "kind", "width", "budget", "temperature", "controller", "reset_evidence"):
        if field not in controls_required:
            errors.append(f"schema: controls required missing {field}")
    comparison_required = set(exported["properties"]["comparison"]["required"])
    for field in ("first_divergent_ordinal", "result", "positive_temp"):
        if field not in comparison_required:
            errors.append(f"schema: comparison required missing {field}")
    if exported["properties"]["record_type"]["enum"] != ["matched_pair", "positive_temp_probe", "host_fixture"]:
        errors.append("schema: record_type enum mismatch")
    revision_required = set(exported["properties"]["controls"]["properties"]["revision"]["required"])
    for field in ("manifest_sha256", "runtime_git_tree_id", "runtime_commit", "base_pin", "base_pin_type", "diff_sha256", "runtime_tree_sha256", "overlay"):
        if field not in revision_required:
            errors.append(f"schema: revision required missing {field}")
    return {"schema_version": schema.SCHEMA_VERSION, "schema_doc_revision": schema.SCHEMA_DOC_REVISION, "json_schema_keys": len(exported["properties"])}


def main() -> int:
    errors = []
    files = _iter_py_files()
    if not files:
        errors.append("no Python files found")
    scanned = {}
    for path in files:
        rel = str(path.relative_to(ROOT))
        scanned[rel] = _check_ast(path, rel, errors)
    schema_info = _check_schema(errors)
    result = {
        "ok": not errors,
        "files_scanned": len(files),
        "schema": schema_info,
        "errors": errors,
        "imports_by_file": {rel: info["imports"] for rel, info in scanned.items()},
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
