#!/usr/bin/env python3
"""Rebuild the ma9 repaired tree from the pinned y15 candidate and emit repair.patch.

Usage: python3 make_repair.py <pinned_y15_dir> <out_dir>
Copies <pinned_y15_dir>/candidate to <out_dir>/repaired, applies the five edits below with
exact-context asserts, and writes <out_dir>/repair.patch (candidate -> repaired, -p1).
Inputs are never modified.
"""
import pathlib
import shutil
import subprocess
import sys

PIN = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2])
SRC = PIN / "candidate"
DST = OUT / "repaired"


def edit(rel, pairs):
    p = DST / rel
    s = p.read_text()
    for old, new in pairs:
        if s.count(old) != 1:
            raise SystemExit(f"{rel}: expected exactly one match for:\n{old!r}\ngot {s.count(old)}")
        s = s.replace(old, new, 1)
    p.write_text(s)


shutil.rmtree(DST, ignore_errors=True)
shutil.copytree(SRC, DST)

# E1 - compile failure 1: the tail header opens namespace hmrt itself, so including it from
# inside namespace hmrt put every type in hmrt::hmrt and broke the Engine member.  Include it
# at global scope instead; both inclusion sites then agree on one type.
edit("runtime/src/runtime_internal.hpp", [(
    'struct AttentionBatch;\n#include "dspine2_greedy_tail.hpp"\nstruct Engine {\n',
    'struct AttentionBatch;\n'
    '}  // namespace hmrt\n'
    '/* The greedy tail header opens hmrt itself, so it must be included at global scope;\n'
    ' * both inclusion sites then declare the same type. */\n'
    '#include "dspine2_greedy_tail.hpp"\n'
    'namespace hmrt {\n'
    'struct Engine {\n',
)])

# E1b - declarations used by the producer barrier.
edit("runtime/src/runtime_internal.hpp", [(
    "bool sync_producer(Engine &e, unsigned count);\n",
    "bool sync_producer(Engine &e, unsigned count);\n"
    "bool sync_producer_stream(Engine &e, void *stream, unsigned count);\n",
), (
    "void set_ctx(void *stream, uint32_t *device_error);\n",
    "void set_ctx(void *stream, uint32_t *device_error);\n"
    "void *current_stream();\n",
)])

# E2 - compile failure 2: ran_mask was passed to the gather before it was declared.  Snapshot
# active_mask at the top of the step; nothing between the two points writes active_mask.
edit("runtime/src/dspine2.cpp", [(
    "        // 4. Score locally owned Top-1024 candidates and select y_j on host.  Greedy gathers\n",
    "        const uint32_t ran_mask = active_mask;\n"
    "        // 4. Score locally owned Top-1024 candidates and select y_j on host.  Greedy gathers\n",
), (
    "        const uint32_t ran_mask = active_mask;\n        local_agree = {};\n",
    "        local_agree = {};\n",
)])

# E3 - producer barrier mechanism.
edit("runtime/src/collectives.cpp", [(
    "bool sync_producer(Engine &e, unsigned count) {\n"
    "    return sync_producer_impl(e, count, nullptr);\n"
    "}\n",
    "bool sync_producer(Engine &e, unsigned count) {\n"
    "    return sync_producer_impl(e, count, nullptr);\n"
    "}\n"
    "\n"
    "// Wait for the producer that actually ran on 'stream'.  Same-stream producers keep the\n"
    "// stock path (gpu-spin flag, slot retirement).  A producer on any other stream cannot use\n"
    "// that flag - it is queued on e.stream and would fire before the producer finishes - so\n"
    "// the host waits on the producer stream itself.  Either way the caller gets the stock\n"
    "// status and no consumer reads the producer's buffer.\n"
    "bool sync_producer_stream(Engine &e, void *stream, unsigned count) {\n"
    "    if (!stream) return false;\n"
    "    if (stream == e.stream) return sync_producer(e, count);\n"
    "    return hipStreamSynchronize(static_cast<hipStream_t>(stream)) == hipSuccess;\n"
    "}\n",
)])

# E4 - expose the stream the device glue is bound to.
edit("runtime/src/runtime_ops.hip", [(
    "void set_ctx(void *stream, uint32_t *device_error) {\n"
    "    g_stream = static_cast<hipStream_t>(stream);\n"
    "    g_err = device_error;\n"
    "}\n",
    "void set_ctx(void *stream, uint32_t *device_error) {\n"
    "    g_stream = static_cast<hipStream_t>(stream);\n"
    "    g_err = device_error;\n"
    "}\n"
    "\n"
    "void *current_stream() { return g_stream; }\n",
)])

# E5 - the repair itself: explicit producer barrier before any producer-memory access, plus
# scratch that is sized (never null, never written past size()) so no stale byte is readable.
edit("runtime/src/dspine2_greedy_tail_engine.hpp", [(
    "    if (!dspine2_greedy_gather_fits(plan, uint64_t(kRdmaMaxPayload))) return HM_ENGINE_E_CAPACITY;\n"
    "\n"
    "    // Scratch is reused across steps and sized once; no allocation inside the tail loop.\n"
    "    static thread_local std::vector<float> full;\n"
    "    const size_t need = plan.total_bytes / sizeof(float);\n"
    "    if (full.capacity() < need) full.reserve(std::max<size_t>(need, kDspine2MaxScores));\n"
    "\n"
    "    const uint32_t me = e.cfg.rank;\n",
    "    if (!dspine2_greedy_gather_fits(plan, uint64_t(kRdmaMaxPayload))) return HM_ENGINE_E_CAPACITY;\n"
    "\n"
    "    // Producer barrier.  The sharded score kernel writes local_dense asynchronously on the\n"
    "    // stream ops::set_ctx() bound, and the host is about to read it (pack) and, on the\n"
    "    // owner, overwrite out_scores.  Wait on that producer stream itself: the gpu-spin flag\n"
    "    // inside sync_producer is queued on e.stream and fires early whenever the two differ.\n"
    "    // Nothing above this line touches producer memory, so the planning scan overlaps the\n"
    "    // kernel.  A failed wait keeps the stock status and consumes nothing.\n"
    "    if (!sync_producer_stream(e, ops::current_stream(), bs * k_cand)) return HM_ENGINE_E_HIP;\n"
    "\n"
    "    // Scratch is sized once per thread and never empty: the transport rejects a null\n"
    "    // destination before its zero-total shortcut, and reconstruct must never read bytes a\n"
    "    // previous step left behind.\n"
    "    static thread_local std::vector<float> full;\n"
    "    if (full.size() < kDspine2MaxScores) full.resize(kDspine2MaxScores);\n"
    "\n"
    "    const uint32_t me = e.cfg.rank;\n",
)])

OUT.mkdir(parents=True, exist_ok=True)
CHANGED = [
    "runtime/src/collectives.cpp",
    "runtime/src/dspine2.cpp",
    "runtime/src/dspine2_greedy_tail_engine.hpp",
    "runtime/src/runtime_internal.hpp",
    "runtime/src/runtime_ops.hip",
]
chunks = []
for rel in CHANGED:
    d = subprocess.run(["diff", "-u", "--label", f"a/{rel}", "--label", f"b/{rel}",
                        str(SRC / rel), str(DST / rel)], capture_output=True, text=True)
    if d.returncode not in (0, 1):
        raise SystemExit(d.stderr)
    if d.stdout:
        chunks.append(d.stdout)
(OUT / "repair.patch").write_text("".join(chunks))
print("edits applied to", len(CHANGED), "files; repair.patch bytes:",
      (OUT / "repair.patch").stat().st_size)
