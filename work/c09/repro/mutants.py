#!/usr/bin/env python3
"""Mutation controls for the c09 combined patch.

Each mutant is a single deliberate defect in the COMBINED production text. The
harness must detect every one of them; a surviving mutant means the harness does
not discriminate and the c09 result is not trustworthy.
"""
import os, shutil, subprocess, sys

ROOT, GEN, BLD, CXX, CAP = sys.argv[1:6]
LOGS = os.path.join(ROOT, "repro", "logs")
os.makedirs(LOGS, exist_ok=True)

M = {
 "stride_candidates": [
   ("const size_t sb = dist_idx::stride_bytes(wire_blocks);",
    "const size_t sb = dist_idx::stride_bytes(candidates);"),
   ("               (!wire_blocks ||", "               (candidates ||"),
 ],
 "no_round0_fence": [
   ("""    if (hipStreamSynchronize(stream) != hipSuccess) {
        root.fabric_fatal.store(true, std::memory_order_release);
        return HM_ENGINE_E_HIP;
    }
    bool fatal_gpu_err = false;""",
    "    bool fatal_gpu_err = false;"),
 ],
 "no_publication_fence": [
   ("""            // Publication fence. It also retires the previous round's peer uploads
            // before this round's validation rewrites the peer slots.
            if (hipStreamSynchronize(stream) != hipSuccess) {
                root.fabric_fatal.store(true, std::memory_order_release);
                return HM_ENGINE_E_HIP;
            }
""", ""),
 ],
 "no_stage_sync": [
   ("""                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {""",
    """                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {"""),
 ],
 "dead_into_local": [
   ("                        dead_status |= dist_idx::kStatusProtocol;",
    "                        local_status |= dist_idx::kStatusProtocol;"),
 ],
 "skip_dead_validation": [
   ("        if (candidates && !wire_blocks && !local_status && my_rows) {",
    "        if (false) {"),
 ],
 "stamp_candidates": [
   ("            : dist_idx::stamp_frame_status(wire_blocks, my_rows, local_frame, frame_words);",
    "            : dist_idx::stamp_frame_status(candidates, my_rows, local_frame, frame_words);"),
 ],
 "pack_candidates": [
   ("            ? dist_idx::pack_frame(wire_blocks, frame_status, my_rows, nullptr, nullptr,",
    "            ? dist_idx::pack_frame(candidates, frame_status, my_rows, nullptr, nullptr,"),
 ],
 "validate_candidates": [
   ("            wire_blocks, me, lengths.data(), cp, e.gather_buf, kGatherBytes, peers);",
    "            candidates, me, lengths.data(), cp, e.gather_buf, kGatherBytes, peers);"),
 ],
 "upload_candidates": [
   ("                (wire_blocks &&", "                (candidates &&"),
 ],
 "plan_candidates": [
   ("const uint32_t n_chunks = dist_idx::chunk_count(count, wire_blocks, kGatherBytes);",
    "const uint32_t n_chunks = dist_idx::chunk_count(count, candidates, kGatherBytes);"),
   ("    if (n_chunks && !dist_idx::build_chunk_plan(count, wire_blocks, 0, kGatherBytes, cp))",
    "    if (n_chunks && !dist_idx::build_chunk_plan(count, candidates, 0, kGatherBytes, cp))"),
   ("            if (!dist_idx::build_chunk_plan(count, wire_blocks, c, kGatherBytes, cp))",
    "            if (!dist_idx::build_chunk_plan(count, candidates, c, kGatherBytes, cp))"),
 ],
}

def parse(path):
    out, spec = {}, None
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("SPEC "):
            spec = line.split()[1]
            out[spec] = {}
        elif line.startswith("V "):
            out[spec] = dict(kv.split("=", 1) for kv in line.split()[2:] if "=" in kv)
    return out

cand = open(os.path.join(GEN, "combined.cpp")).read()
ref = parse(os.path.join(LOGS, "combined.log"))
KEYS = ("ret", "fatal", "wire", "wn", "topk", "cand", "err", "haz", "eq", "nohaz", "dig")

survived = []
for name, subs in M.items():
    src = cand
    for old, new in subs:
        n = src.count(old)
        if n != 1:
            sys.exit(f"mutant {name}: pattern occurs {n} times:\n{old}")
        src = src.replace(old, new, 1)
    d = os.path.join(GEN, "mut_" + name)
    os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(GEN, "combined", "dist_index.hpp"),
                os.path.join(d, "dist_index.hpp"))
    open(os.path.join(d, "mut_%s.cpp" % name), "w").write(src)
    exe = os.path.join(BLD, "h_mut_" + name)
    subprocess.run(CXX.split() + ["-c", "-I", os.path.join(ROOT, "repro"), "-I", d,
                                  os.path.join(d, "mut_%s.cpp" % name),
                                  "-o", os.path.join(BLD, "mut_%s.o" % name)], check=True)
    subprocess.run(CXX.split() + [os.path.join(BLD, "mut_%s.o" % name),
                                  os.path.join(BLD, "sim.o"), "-o", exe], check=True)
    log = os.path.join(LOGS, "mut_%s.log" % name)
    with open(log, "w") as fh:
        subprocess.run(["taskset", "-c", "9", exe, CAP, "mut_" + name], stdout=fh, check=False)
    got = parse(log)
    diffs = []
    for sp in ref:
        if sp not in got:
            diffs.append(sp + ":missing")
            continue
        for k in KEYS:
            if ref[sp].get(k) != got[sp].get(k):
                diffs.append("%s:%s" % (sp, k))
                break
    if diffs:
        print("DETECTED  mut_%-22s first=%s (%d specs differ)" % (name, diffs[0], len(diffs)))
    else:
        survived.append(name)
        print("SURVIVED  mut_%s" % name)

print("SURVIVORS=%d" % len(survived))
sys.exit(1 if survived else 0)
