"""Bind the F1 tap plan to the assigned host trees and check the assigned patch.

Read-only: this module opens source files and the patch, and never executes upstream code.
Tree roots and the patch path come from the environment so no private path is baked in.
"""
from __future__ import annotations

import json
import os
import re

HUNK_RE = re.compile(r"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@")


def _read_lines(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read().split("\n")


def _anchors(plan):
    out = []
    for stage in plan["stages"]:
        for a in stage["anchors"]:
            out.append(dict(a, stage=stage["stage"]))
    for a in plan["support"]:
        out.append(dict(a, stage="support"))
    return out


def bind_tree(root, plan):
    rows = []
    for a in _anchors(plan):
        path = os.path.join(root, a["file"])
        row = {"stage": a["stage"], "file": a["file"], "needle": a["needle"],
               "role": a["role"], "status": "ABSENT", "lines": []}
        try:
            lines = _read_lines(path)
        except OSError:
            row["status"] = "FILE_ABSENT"
            rows.append(row)
            continue
        hits = [i + 1 for i, line in enumerate(lines) if a["needle"] in line]
        if hits:
            row["status"] = "FOUND"
            row["match_count"] = len(hits)
            row["lines"] = hits[:8]
        rows.append(row)
    return rows


def parse_patch(path):
    hunks, cur = [], None
    for line in _read_lines(path):
        if line.startswith("@@"):
            if cur:
                hunks.append(cur)
            m = HUNK_RE.match(line)
            cur = {"header": line, "old_start": int(m.group(1)) if m else None,
                   "pre": [], "post": []}
        elif cur is not None:
            if line.startswith("-"):
                cur["pre"].append(line[1:])
            elif line.startswith("+"):
                cur["post"].append(line[1:])
            elif line.startswith(" "):
                cur["pre"].append(line[1:])
                cur["post"].append(line[1:])
    if cur:
        hunks.append(cur)
    return hunks


def match_block(lines, block):
    n = len(block)
    for i in range(0, len(lines) - n + 1):
        if lines[i:i + n] == block:
            return i + 1
    return None


def nearest_block(lines, block):
    best_len, best_line = 0, None
    for i in range(len(lines)):
        j = 0
        while j < len(block) and i + j < len(lines) and lines[i + j] == block[j]:
            j += 1
        if j > best_len:
            best_len, best_line = j, i + 1
    return best_len, best_line


def check_patch(patch_path, target_path):
    hunks = parse_patch(patch_path)
    try:
        lines = _read_lines(target_path)
    except OSError:
        return {"target": target_path, "status": "FILE_ABSENT", "hunks": []}
    rows = []
    for h in hunks:
        exact = match_block(lines, h["pre"])
        near_len, near_line = nearest_block(lines, h["pre"])
        row = {"header": h["header"], "declared_old_start": h["old_start"],
               "pre_lines": len(h["pre"]), "exact_match_line": exact,
               "offset": None if exact is None or h["old_start"] is None
               else exact - h["old_start"],
               "nearest_prefix_lines": near_len, "nearest_line": near_line}
        rows.append(row)
    return {"target": target_path, "status": "OK", "hunks": rows,
            "applies_cleanly": all(r["exact_match_line"] is not None for r in rows)}


def main():
    v_root = os.environ.get("HM_F1_REF_V")
    w_root = os.environ.get("HM_F1_REF_W")
    patch = os.environ.get("HM_F1_PATCH")
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "tap_plan.json"), encoding="utf-8") as fh:
        plan = json.load(fh)
    if not (v_root and w_root and patch):
        raise SystemExit("HM_F1_REF_V, HM_F1_REF_W and HM_F1_PATCH must be set")
    out = {"plan": plan["plan"], "trees": {}}
    missing = []
    for label, root in (("V", v_root), ("W", w_root)):
        rows = bind_tree(root, plan)
        out["trees"][label] = rows
        for r in rows:
            if r["status"] != "FOUND":
                missing.append("%s %s %s" % (label, r["file"], r["needle"]))
    out["missing_anchors"] = missing
    out["patch"] = {
        "path": os.path.basename(patch),
        "V": check_patch(patch, os.path.join(v_root, "runtime/src/forward.cpp")),
        "W": check_patch(patch, os.path.join(w_root, "runtime/src/forward.cpp")),
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
