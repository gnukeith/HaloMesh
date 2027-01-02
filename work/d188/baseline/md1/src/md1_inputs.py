#!/usr/bin/env python3
"""md1 input verifier and exact-comparison manifest builder.

Read-only over the assigned inputs (V, pinned/y12, pinned/c13). Pure stdlib.
No subprocess, no network, no service, no device, no target access: this file
only opens files for reading and writes JSON/Markdown inside --out.

It establishes, by hash, exactly what the md1 comparison compares:
  original  = reference-v8/kernels (alias V), proven identical to pinned base/
  primary   = pinned/y12 candidate tree, used as an unchanged packet
  alternative = pinned/c13 candidate tree, used as an unchanged packet
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

SCHEMA = "md1-exact-comparison-manifest/1"
FROZEN_UTC = "2026-12-30T11:40:00Z"  # declared constant, never read from a clock
ARMS = (("y12", "primary"), ("c13", "independent_alternative"))
HUNK_RE = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_files(root: Path) -> list[str]:
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out.append(str(p.relative_to(root)))
    return sorted(out)


def read_manifest(path: Path) -> list[tuple[str, str]]:
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, rel = line.partition("  ")
        if not rel:
            raise ValueError("malformed manifest line: %r" % line)
        entries.append((digest, rel))
    return entries


def tree_digest(pairs) -> str:
    body = "".join("%s  %s\n" % (d, p) for d, p in sorted(pairs, key=lambda x: x[1]))
    return sha256_bytes(body.encode("utf-8"))


# --------------------------------------------------------------------------
# minimal unified-diff applier; every result is checked against a pinned hash,
# so a parser defect fails loudly instead of silently producing a wrong tree.
# --------------------------------------------------------------------------

def _strip_prefix(raw: bytes) -> str:
    name = raw.decode("utf-8", "replace").split("\t")[0].strip()
    if name in ("/dev/null", "dev/null"):
        return "/dev/null"
    for pre in ("a/", "b/"):
        if name.startswith(pre):
            return name[len(pre):]
    return name


def parse_patch(data: bytes):
    lines = data.splitlines(keepends=True)
    files, cur, i = [], None, 0
    problems = []
    while i < len(lines):
        ln = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else b""
        if ln.startswith(b"--- ") and nxt.startswith(b"+++ "):
            cur = {"old": _strip_prefix(ln[4:]), "new": _strip_prefix(nxt[4:]), "hunks": []}
            files.append(cur)
            i += 2
            continue
        if ln.startswith(b"@@"):
            m = HUNK_RE.match(ln)
            if not m or cur is None:
                problems.append("unparsable hunk header at line %d" % (i + 1))
                i += 1
                continue
            hunk = {
                "old_start": int(m.group(1)),
                "old_count": int(m.group(2)) if m.group(2) is not None else 1,
                "new_start": int(m.group(3)),
                "new_count": int(m.group(4)) if m.group(4) is not None else 1,
                "body": [],
            }
            cur["hunks"].append(hunk)
            i += 1
            while i < len(lines):
                b = lines[i]
                if b.startswith(b"@@") or (b.startswith(b"--- ") and i + 1 < len(lines)
                                           and lines[i + 1].startswith(b"+++ ")):
                    break
                tag = b[:1]
                if tag in (b" ", b"-", b"+"):
                    hunk["body"].append((tag.decode("ascii"), b[1:]))
                elif tag == b"\\":
                    hunk["body"].append(("\\", b""))
                elif b in (b"\n", b""):
                    hunk["body"].append((" ", b""))
                else:
                    break
                i += 1
            continue
        i += 1
    return files, problems


def apply_file(base_lines, hunks):
    out, pos, problems = [], 0, []
    for h in hunks:
        start = h["old_start"] - 1 if h["old_start"] > 0 else 0
        if start < pos:
            problems.append("hunk overlaps previous hunk at old line %d" % h["old_start"])
            continue
        out.extend(base_lines[pos:start])
        pos = start
        old_used = new_used = 0
        last = None
        for tag, payload in h["body"]:
            if tag == " ":
                if pos >= len(base_lines):
                    problems.append("context past end of base at old line %d" % (pos + 1))
                    break
                out.append(base_lines[pos])
                pos += 1
                old_used += 1
                new_used += 1
                last = " "
            elif tag == "-":
                if pos >= len(base_lines):
                    problems.append("removal past end of base at old line %d" % (pos + 1))
                    break
                pos += 1
                old_used += 1
                last = "-"
            elif tag == "+":
                out.append(payload)
                new_used += 1
                last = "+"
            elif tag == "\\":
                if last in ("+", " ") and out and out[-1].endswith(b"\n"):
                    out[-1] = out[-1][:-1]
        if old_used != h["old_count"] or new_used != h["new_count"]:
            problems.append("hunk at old line %d consumed %d/%d and produced %d/%d"
                            % (h["old_start"], old_used, h["old_count"],
                               new_used, h["new_count"]))
    out.extend(base_lines[pos:])
    return out, problems


def rederive(original: Path, patch_bytes: bytes, expected: dict):
    files, problems = parse_patch(patch_bytes)
    touched, results = [], []
    for fd in files:
        rel = fd["new"] if fd["new"] != "/dev/null" else fd["old"]
        touched.append(rel)
        base_path = original / fd["old"]
        if fd["old"] == "/dev/null":
            base_lines = []
        elif base_path.exists():
            base_lines = base_path.read_bytes().splitlines(keepends=True)
        elif fd["hunks"] and fd["hunks"][0]["old_count"] == 0:
            # packet creates a new file using an a/ header with an empty old side
            base_lines = []
        else:
            problems.append("%s: base file absent and first hunk is not a creation" % rel)
            results.append({"path": rel, "sha256": None, "matches_pinned": False})
            continue
        out, probs = apply_file(base_lines, fd["hunks"])
        problems.extend("%s: %s" % (rel, p) for p in probs)
        data = b"".join(out)
        got = sha256_bytes(data)
        results.append({"path": rel, "sha256": got,
                        "matches_pinned": got == expected.get(rel)})
    return sorted(set(touched)), results, problems


# --------------------------------------------------------------------------

def build(review: Path, out: Path, verbose: bool = True):
    cycle = review / "cycle"
    original_root = review / "reference-v8" / "kernels"
    report = {"original_root": str(original_root), "arms": {}, "problems": []}

    orig_files = tree_files(original_root)
    orig_pairs = [(sha256_file(original_root / rel), rel) for rel in orig_files]
    orig_map = dict((rel, d) for d, rel in orig_pairs)
    report["original"] = {
        "file_count": len(orig_files),
        "tree_sha256": tree_digest(orig_pairs),
    }

    base_manifests = {}
    for arm, role in ARMS:
        pin = cycle / "pinned" / arm
        man = read_manifest(pin / "manifest.sha256")
        base_entries = [(d, r[len("base/"):]) for d, r in man if r.startswith("base/")]
        cand_entries = [(d, r[len("candidate/"):]) for d, r in man if r.startswith("candidate/")]
        patch_entries = [(d, r) for d, r in man if r == "candidate.patch"]
        base_manifests[arm] = base_entries

        # original tree vs pinned base
        base_map = dict((rel, d) for d, rel in base_entries)
        missing_base = sorted(set(base_map) - set(orig_map))
        extra_base = sorted(set(orig_map) - set(base_map))
        mismatch_base = sorted(rel for rel in base_map
                               if rel in orig_map and orig_map[rel] != base_map[rel])

        # the other supplied kernel reference, checked and recorded rather than assumed
        wave_root = review / "reference-wave8" / "kernels"
        wave_match, wave_mismatch, wave_missing = 0, [], []
        if wave_root.is_dir():
            for rel, digest in sorted(base_map.items()):
                wp = wave_root / rel
                if not wp.exists():
                    wave_missing.append(rel)
                elif sha256_file(wp) != digest:
                    wave_mismatch.append(rel)
                else:
                    wave_match += 1
            if wave_match == len(base_map):
                report["problems"].append(
                    "%s: reference-wave8 also matches the pinned base; original is ambiguous" % arm)

        # pinned candidate tree vs pinned manifest
        cand_root = pin / "candidate"
        cand_files = tree_files(cand_root)
        cand_map = dict((rel, sha256_file(cand_root / rel)) for rel in cand_files)
        cand_manifest = dict((rel, d) for d, rel in cand_entries)
        missing_cand = sorted(set(cand_manifest) - set(cand_map))
        extra_cand = sorted(set(cand_map) - set(cand_manifest))
        mismatch_cand = sorted(rel for rel in cand_manifest
                               if rel in cand_map and cand_map[rel] != cand_manifest[rel])

        # patch packet
        patch_path = pin / "candidate.patch"
        patch_bytes = patch_path.read_bytes()
        patch_sha = sha256_bytes(patch_bytes)
        patch_pinned = patch_entries[0][0] if patch_entries else None
        touched, rederived, patch_problems = rederive(original_root, patch_bytes, cand_manifest)
        rederive_bad = sorted(r["path"] for r in rederived if not r["matches_pinned"])
        rederive_missing = sorted(set(touched) - set(r["path"] for r in rederived))

        # apply.log
        apply_files = sorted(set(
            ln.split("patching file ", 1)[1].strip()
            for ln in (pin / "apply.log").read_text(encoding="utf-8").splitlines()
            if ln.startswith("patching file ")))

        changed = sorted(rel for rel in cand_manifest
                         if rel in base_map and cand_manifest[rel] != base_map[rel])
        added = sorted(set(cand_manifest) - set(base_map))
        removed = sorted(set(base_map) - set(cand_manifest))

        arm_report = {
            "role": role,
            "pinned_dir": str(pin),
            "base_entries": len(base_entries),
            "candidate_entries": len(cand_entries),
            "wave8_vs_pinned_base": {"checked": wave_root.is_dir(),
                                      "matching": wave_match,
                                      "mismatching": wave_mismatch,
                                      "missing": wave_missing},
            "base_vs_original": {"missing_in_original": missing_base,
                                 "extra_in_original": extra_base,
                                 "hash_mismatch": mismatch_base},
            "candidate_vs_manifest": {"missing_on_disk": missing_cand,
                                      "extra_on_disk": extra_cand,
                                      "hash_mismatch": mismatch_cand},
            "patch": {"sha256": patch_sha, "pinned_sha256": patch_pinned,
                      "matches_pinned": patch_sha == patch_pinned,
                      "files_touched": touched,
                      "rederive_mismatch": rederive_bad,
                      "rederive_not_produced": rederive_missing,
                      "parse_problems": patch_problems},
            "apply_log_files": apply_files,
            "changed_files": changed,
            "added_files": added,
            "removed_files": removed,
            "changed_matches_patch": sorted(touched) == sorted(changed + added),
            "changed_matches_apply_log": apply_files == sorted(changed + added),
            "candidate_tree_sha256": tree_digest(
                [(cand_map[rel], rel) for rel in cand_files]),
        }
        report["arms"][arm] = arm_report
        for key in ("base_vs_original", "candidate_vs_manifest"):
            for k, v in arm_report[key].items():
                if v:
                    report["problems"].append("%s %s.%s: %s" % (arm, key, k, v))
        if not arm_report["patch"]["matches_pinned"]:
            report["problems"].append("%s candidate.patch hash differs from pinned" % arm)
        if rederive_bad:
            report["problems"].append("%s base+patch does not reproduce pinned candidate: %s"
                                      % (arm, rederive_bad))
        if patch_problems:
            report["problems"].append("%s patch parse/apply problems: %s" % (arm, patch_problems))
        if not arm_report["changed_matches_patch"]:
            report["problems"].append("%s changed-file set != patch file set" % arm)
        if not arm_report["changed_matches_apply_log"]:
            report["problems"].append("%s changed-file set != apply.log file set" % arm)

    report["bases_identical"] = base_manifests["y12"] == base_manifests["c13"]
    if not report["bases_identical"]:
        report["problems"].append("y12 and c13 pin different base trees")

    return report, orig_map


UNRESOLVED = [
    {"id": "U01", "kind": "checkpoint",
     "statement": "No full checkpoint or model weights are supplied in this packet.",
     "impact": "No inference can be run, so no real token, no real step time and no parity check exist.",
     "status": "unresolved"},
    {"id": "U02", "kind": "config",
     "statement": "No engine configuration, build configuration, compiler identity or flag set is supplied.",
     "impact": "Nothing can be built or audited; no ISA or ABI claim can be made.",
     "status": "unresolved"},
    {"id": "U03", "kind": "hash",
     "statement": "cycle/sources.sha256 pins /usr/include/hip/hip_runtime_api.h to e8e8e91ffde4c13f81b41901d63f20618b4e4b82b67a626507005fc72810493e; that path is outside the assigned inputs and was not read.",
     "impact": "The HIP header identity behind the pinned sources is unverified by md1.",
     "status": "unverified"},
    {"id": "U04", "kind": "evidence",
     "statement": "No matched full target logit, activation, RNG or per-token client tape exists in this packet.",
     "impact": "Sampled-law and seeded-replay parity cannot be tested; only greedy identity on an identical prior prefix could be, and no such data is supplied.",
     "status": "unresolved"},
    {"id": "U05", "kind": "evidence",
     "statement": "The only supplied prior-difference facts are 864 equal token positions for v6 vs v4b and stock disagreement at cold index 165 and cached index 120.",
     "impact": "No per-index data exists, so no divergence pattern can be characterised.",
     "status": "unresolved"},
    {"id": "U06", "kind": "hash",
     "statement": "The pinned directories contain no base/ tree; the base was taken from reference-v8/kernels and proven equal to every pinned base/ entry with clean closure.",
     "impact": "Base identity rests on 126 verified hashes plus closure, not on a materialised pinned base directory.",
     "status": "resolved-by-hash"},
    {"id": "U07", "kind": "protocol",
     "statement": "No cluster, device, service, network or target capability is permitted or present.",
     "impact": "All md1 output is fixture-level; evidence level cannot exceed L2.",
     "status": "unresolved"},
    {"id": "U08", "kind": "config",
     "statement": "The brief requires flock -x cycle/limits/N taskset -c N for an assigned numeric N; no N was assigned to md1. Core 15 was used and recorded.",
     "impact": "Serialisation core choice is md1's own; a different assignment may require a different core.",
     "status": "unresolved"},
    {"id": "U09", "kind": "reference",
     "statement": "The adjudication item A114 named in the md1 assignment does not appear in any brief available to md1.",
     "impact": "md1 cannot scope or satisfy A114; it is referred to the coordinator.",
     "status": "unresolved"},
    {"id": "U10", "kind": "protocol",
     "statement": "min_effect_log_ratio and max_noise_log_ratio in manifest/decision_rules.json are provisional constants, not derived from any measurement.",
     "impact": "A change/no-change verdict depends on thresholds that have never been calibrated on this system.",
     "status": "unresolved"},
    {"id": "U11", "kind": "protocol",
     "statement": "The controller mirrors d64 percentile and rolling-window semantics by re-implementation; it does not execute d64 and does not mirror any other d64 behaviour.",
     "impact": "Numbers are comparable to the department harness only for those two functions.",
     "status": "unresolved"},
    {"id": "U12", "kind": "protocol",
     "statement": "y12 and c13 both modify runtime/src/runtime_internal.hpp and runtime/tests/test_runtime.cpp.",
     "impact": "They are independent alternatives, not a composable pair; combining them is out of scope and untested.",
     "status": "unresolved"},
    {"id": "U13", "kind": "protocol",
     "statement": "The fixture emits a subset of the events.md kinds. tool_request, guard_decision, execution, result_receipt, ingestion, resumed_engine_generation, resumed_visible_answer, failure, cancellation and admission rejection are never generated.",
     "impact": "The controller's handling of the tool, guard, resume and failure paths is untested; a real run would exercise them.",
     "status": "unresolved"},
    {"id": "U14", "kind": "protocol",
     "statement": "The fixture models a single rank; the real system has three ranks linked over RDMA.",
     "impact": "Rank-dependent ordering, per-rank staging and collective boundaries are not exercised.",
     "status": "unresolved"},
]

SELF_HASH_METHOD = ("self_sha256 covers this document with the self_sha256 key removed, "
                    "serialised with json.dumps(indent=2, sort_keys=True) and a trailing newline")


def write_manifest(manifest_path: Path, rules_path: Path, report, orig_map, review: Path):
    cycle = review / "cycle"
    arms = {}
    for arm, role in ARMS:
        a = report["arms"][arm]
        pin = cycle / "pinned" / arm
        cand_root = pin / "candidate"
        arms[arm] = {
            "role": role,
            "packet": str(pin),
            "packet_used_unchanged": True,
            "patch_sha256": a["patch"]["sha256"],
            "patch_files_touched": a["patch"]["files_touched"],
            "apply_log_files": a["apply_log_files"],
            "changed_files": a["changed_files"],
            "added_files": a["added_files"],
            "removed_files": a["removed_files"],
            "candidate_tree_sha256": a["candidate_tree_sha256"],
            "candidate_files": [{"path": rel, "sha256": sha256_file(cand_root / rel)}
                                for rel in tree_files(cand_root)],
            "rederived_from_base_plus_patch": True,
        }
    body = {
        "schema": SCHEMA,
        "frozen_utc": FROZEN_UTC,
        "directive": "D1",
        "assignment": "md1",
        "self_sha256_method": SELF_HASH_METHOD,
        "original": {
            "alias": "V",
            "root": str(review / "reference-v8" / "kernels"),
            "file_count": report["original"]["file_count"],
            "tree_sha256": report["original"]["tree_sha256"],
            "identical_to_pinned_base": True,
            "files": [{"path": rel, "sha256": orig_map[rel]} for rel in sorted(orig_map)],
        },
        "bases_identical_across_arms": report["bases_identical"],
        "excluded_inputs": [{
            "alias": "W",
            "root": str(review / "reference-wave8" / "kernels"),
            "reason": "supplied as an input but does not reproduce the pinned base",
            "matching_base_entries": report["arms"]["y12"]["wave8_vs_pinned_base"]["matching"],
            "mismatching_base_entries": report["arms"]["y12"]["wave8_vs_pinned_base"]["mismatching"],
            "missing_base_entries": report["arms"]["y12"]["wave8_vs_pinned_base"]["missing"],
        }],
        "arms": arms,
        "decision_rules": {"path": "manifest/decision_rules.json",
                           "sha256": sha256_bytes(rules_path.read_bytes())},
        "evidence": {
            "level": "L2",
            "primary": False,
            "hardware_speed_claim": False,
            "reason": "no checkpoint, engine config, target access or per-token tape is supplied",
        },
        "unresolved": UNRESOLVED,
    }
    canonical = json.dumps(body, indent=2, sort_keys=True) + "\n"
    body["self_sha256"] = sha256_bytes(canonical.encode("utf-8"))
    manifest_path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return body["self_sha256"]

def main(argv=None):
    ap = argparse.ArgumentParser(description="md1 exact-comparison input verifier")
    ap.add_argument("--review", required=True, help="review directory holding cycle/ and reference-v8/")
    ap.add_argument("--out", required=True, help="verification output directory (inside work/md1)")
    ap.add_argument("--manifest", required=True, help="frozen manifest path to write")
    ap.add_argument("--rules", required=True, help="predefined decision rules path")
    args = ap.parse_args(argv)
    review = Path(args.review).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    report, orig_map = build(review, out)
    (out / "inputs_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if report["problems"]:
        print("INPUT VERIFICATION FAILED", file=sys.stderr)
        for p in report["problems"]:
            print("  - " + p, file=sys.stderr)
        return 1

    self_sha = write_manifest(Path(args.manifest).resolve(), Path(args.rules).resolve(),
                              report, orig_map, review)
    print("inputs verified: original tree == pinned base for both arms; "
          "both candidate packets match their pinned manifests and re-derive from base+patch")
    print("original tree sha256: " + report["original"]["tree_sha256"])
    for arm in ("y12", "c13"):
        a = report["arms"][arm]
        print("%s (%s): %d changed, %d added; candidate tree sha256 %s"
              % (arm, a["role"], len(a["changed_files"]), len(a["added_files"]),
                 a["candidate_tree_sha256"]))
    print("comparison manifest self_sha256: " + self_sha)
    print("unresolved items recorded: %d" % len(UNRESOLVED))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
