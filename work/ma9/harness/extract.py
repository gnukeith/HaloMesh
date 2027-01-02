#!/usr/bin/env python3
"""Extract verbatim host functions from a chosen kernel tree into real_code.inc.

Usage: python3 extract.py <tree_root> <out_inc> <out_manifest>
The harness compiles the emitted text unchanged, so the tests exercise the shipped source
of the functions that matter (barrier policy, gather wrapper, decision, agreement) rather
than a re-typed copy.  <tree_root> is either the repaired tree or the pinned candidate.
"""
import hashlib
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2])
MAN = pathlib.Path(sys.argv[3])

WANTED = [
    ("runtime/src/collectives.cpp", "static hm_engine_status_t map_t_at("),
    ("runtime/src/collectives.cpp", "static hm_engine_status_t retire_next_slot(Engine &e) {"),
    ("runtime/src/collectives.cpp", "hm_engine_status_t dspine2_greedy_gather_bytes("),
    ("runtime/src/collectives.cpp", "bool sync_producer_stream("),
    ("runtime/src/collectives.cpp", "hm_engine_status_t F32HostReduction::begin("),
    ("runtime/src/collectives.cpp", "hm_engine_status_t F32HostReduction::finish("),
    ("runtime/src/dspine2.cpp", "inline uint64_t dspine2_mix64("),
    ("runtime/src/dspine2.cpp", "hm_engine_status_t dspine2_select_token("),
    ("runtime/src/dspine2.cpp", "hm_engine_status_t dspine2_agree_error_and_payload("),
    ("runtime/src/dspine2.cpp", "void dspine2_update_greedy_active("),
    ("runtime/src/runtime_ops.hip", "void set_ctx("),
    ("runtime/src/runtime_ops.hip", "void *current_stream("),
]


def grab(text, sig):
    i = text.find(sig)
    if i < 0:
        return None
    j = text.index("{", i)
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[i:k + 1]
    raise SystemExit("unbalanced braces after " + sig)


hmrt_chunks, ops_chunks, manifest, missing = [], [], [], []
for rel, sig in WANTED:
    text = (ROOT / rel).read_text()
    body = grab(text, sig)
    if body is None:
        missing.append(sig)
        continue
    chunk = "// ---- %s :: %s\n%s" % (rel, sig, body)
    (ops_chunks if rel.endswith("runtime_ops.hip") else hmrt_chunks).append(chunk)
    manifest.append("%s  %s  %s" % (hashlib.sha256(body.encode()).hexdigest(), rel, sig))

if missing:
    (OUT.parent / "missing.txt").write_text("\n".join(missing) + "\n")
OUT.write_text("\n\n".join(hmrt_chunks) + "\n")
OUT.with_name("real_ops.inc").write_text("\n\n".join(ops_chunks) + "\n")
MAN.write_text("\n".join(manifest) + "\n")
print("extracted %d/%d functions; hmrt=%d bytes ops=%d bytes"
      % (len(hmrt_chunks) + len(ops_chunks), len(WANTED), OUT.stat().st_size,
         OUT.with_name("real_ops.inc").stat().st_size))
