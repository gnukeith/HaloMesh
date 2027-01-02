#!/usr/bin/env python3
"""Read-only source-fact verifier for x05.

Reads ONLY the two allowed inputs
  /tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
  /tmp/hm-delivery-study.CoKUaGGX/review/cycle/d93
plus this directory's own artefacts. It never writes to the inputs, never
executes input code, and never reads a sibling directory. (The D93 verifier
reads cycle/d01, cycle/d03 and cycle/upstream; those are outside this
assignment's allowed inputs, so it is deliberately not run here.)
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path("/tmp/hm-delivery-study.CoKUaGGX/review")
V8 = ROOT / "reference-v8" / "kernels"
D93 = ROOT / "cycle" / "d93"
HERE = Path(__file__).resolve().parent

failures: list[str] = []
checked: list[tuple[Path, str]] = []


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(rel: str, substrings: list[str], base: Path | None = None,
          line_checks: list[tuple[int, str]] | None = None) -> str:
    path = (base or V8) / rel
    if not path.is_file():
        failures.append(f"missing {path}")
        return ""
    checked.append((path, sha256(path)))
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    for s in substrings:
        if s not in text:
            failures.append(f"{path}: missing substring {s!r}")
    for lineno, s in line_checks or []:
        if lineno < 1 or lineno > len(lines) or s not in lines[lineno - 1]:
            failures.append(f"{path}:{lineno}: expected {s!r}")
    return text


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_fn(text: str, signature: str) -> str:
    """Return the source text of a brace-balanced function starting at signature."""
    i = text.find(signature)
    if i < 0:
        return ""
    j = text.find("{", i)
    if j < 0:
        return ""
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[i:k + 1]
    return ""


def verbatim(src_text: str, shim_text: str, signature: str, label: str) -> None:
    a = norm(extract_fn(src_text, signature))
    b = norm(extract_fn(shim_text, signature))
    if not a:
        failures.append(f"{label}: signature {signature!r} not found in source")
        return
    if not b:
        failures.append(f"{label}: signature {signature!r} not found in x05_shim.hpp")
        return
    if a != b:
        failures.append(f"{label}: extracted body differs from source")
    else:
        print(f"verbatim OK  {label}  ({len(a)} normalized chars)")


# ---------------------------------------------------------------- geometry
ri = "runtime/src/runtime_internal.hpp"
t_ri = check(ri, [
    "constexpr int kHidden = 5120;",
    "constexpr int kLayers = 40;",
    "constexpr int kEngramLayers[2] = {1, 14};",
    "inline constexpr unsigned kCpOps = 1+2*kLayers+2*std::size(kEngramLayers);",
    "inline uint32_t bf16_mode(uint32_t n, bool fp32) {",
    "struct CpBuffers {",
    "uint64_t *acquired = nullptr, *ready = nullptr, *done = nullptr;",
    "bool wait_node(void *stream, unsigned index, bool acquire);",
    "cp_graph = false",
], line_checks=[
    (36, "kHidden = 5120"),
    (40, "kLayers = 40"),
    (63, "kEngramLayers[2] = {1, 14}"),
    (144, "bf16_mode"),
    (1240, "kCpOps = 1+2*kLayers+2*std::size(kEngramLayers)"),
])

cg = "runtime/src/cp_graph.cpp"
t_cg = check(cg, [
    "CpProgram::CpProgram()",
    "calls[i++] = {kHidden,false};",
    "calls[i++] = {0,false,layer == 1 ? 0 : 1};",
    "calls[i++] = {5*kHidden,true};",
    "bool CpProgram::wait_node(void *stream, unsigned index, bool acquire) {",
    "unsigned off = acquire ? 0 : calls[index].cols ? 1 : 2;",
    "off == 1 ? 2u : 1u",
    "if (!wait_node(e.stream,i,true) ||",
    "!wait_node(e.stream,i,false) ||",
    "if (!wait_ready(c.ready,1,&aborted) || !valid_signal(__atomic_load_n(c.ready,__ATOMIC_ACQUIRE),1))",
    "hm_rdma_allreduce_signal(e.fabric.rdma,&wire,c.done,1)",
    "if (c.acquired) __atomic_store_n(c.acquired,HM_RDMA_SIGNAL_ERROR,__ATOMIC_RELEASE);",
    "__atomic_store_n(c.acquired,1,__ATOMIC_RELEASE);",
    "e.fabric_slots < 2",
], line_checks=[
    (12, "CpProgram::CpProgram()"),
    (117, "CpProgram::progress"),
])

check("runtime/src/pipeline.hpp", [
    "inline bool valid_signal(uint64_t value, uint64_t expected) {",
    "return expected && expected != HM_RDMA_SIGNAL_ERROR && value == expected;",
], line_checks=[(107, "valid_signal")])

check("runtime/src/collectives.cpp", [
    "bool wait_ready(const uint64_t *signal, uint64_t ticket, const std::atomic<bool> *abort,",
    "auto deadline = Clock::now()+std::chrono::seconds(30);",
    "if (seen >= ticket) return seen != HM_RDMA_SIGNAL_ERROR;",
], line_checks=[(66, "wait_ready")])

check("runtime/src/workspace.cpp", [
    "size.signals = (3*kCpOps-2*std::size(kEngramLayers))*sizeof(uint64_t);",
])

check("runtime/src/forward.cpp", [
    "if (shape >= 0 && !long_graph && e.cp_graph) {",
    "auto status = e.cp_capture() ? e.cp->reduce(e,e.tmp_f32,e.eng_kv_bf16,cnt*25600,true)",
], line_checks=[(2161, "e.cp_graph")])

check("runtime/src/engine.cpp", [
    "if (e.cp_graph) {",
    "if (c.acquired) __atomic_store_n(c.acquired, HM_RDMA_SIGNAL_ERROR, __ATOMIC_RELEASE);",
])

check("runtime/src/runtime_ops.hip", [
    "bool cp_transfer(const CpBuffers *slot, const uint64_t *guard, const void *src, void *dst,",
    "if (!bytes || bytes%sizeof(uint4) || bool(src) == bool(dst)) return false;",
    "if (!valid_signal(seen,1)) {",
    "__threadfence_system();",
])

check("runtime/PERF_LEDGER.md", ["Hardware CP adds 2,008 bytes in 251 signal allocations"])

# ------------------------------------------------------------- transport
rf = "transport/src/rdma_fabric.cpp"
t_rf = check(rf, [
    "if (engine->in_flight || payload_bytes == 0 ||",
    "if (!engine->in_flight) {",
    "engine->in_flight = false;",
    "engine->next_seq = seq + 1;",
    "float hm_rdma_bf16_to_f32(uint16_t bits) {",
    "uint16_t hm_rdma_f32_to_bf16_rne(float value) {",
    "int hm_rdma_credit_ok(uint64_t seq, int64_t peer_consumed_seq, uint32_t slots) {",
    "int hm_rdma_ring_slot_reusable(uint64_t seq, uint32_t slots, int64_t peer_last_rx_seq) {",
    "hm_transport_status_t hm_rdma_shard_bounds(uint64_t payload_bytes, uint64_t bounds[4]) {",
    "const void *hm_rdma_collective_result_storage(",
    "uint32_t divisor = mode == HM_RDMA_MODE_PREFILL_RS_BF16_AG ? 2 : 1;",
    "reduce_span(own_start, own_len, out + local_send_off);",
    "reduce_span(0, wire_bytes, out);",
    "if (slots < 2) {",
], line_checks=[
    (3623, "engine->in_flight || payload_bytes == 0"),
    (3797, "!engine->in_flight"),
    (1767, "hm_rdma_ring_slot_reusable"),
])

r3 = "transport/src/reduce3.hpp"
t_r3 = check(r3, [
    "inline float rank_add(float a, float b) {",
    "return a != a ? a + a : a + b;",
    "void scalar_reduce(const In *a, const In *b, const In *c, Out *out, size_t n) {",
    "float s = rank_add(rank_add(widen(a[i]), widen(b[i])), widen(c[i]));",
    "if constexpr (std::is_same_v<Out, float>) out[i] = s;",
    "else out[i] = hm_rdma_f32_to_bf16_rne(s);",
], line_checks=[(27, "rank_add"), (32, "scalar_reduce")])

ht = "transport/include/halomesh_transport.h"
check(ht, [
    "Engine handle is single-threaded; caller serializes acquire/allreduce and",
    "consume collective->result before the next acquire.",
    "#define HM_RDMA_WORLD_SIZE 3u",
    "#define HM_RDMA_RING_DEPTH 8u",
    "#define HM_RDMA_SIGNAL_ERROR UINT64_MAX",
    "HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 = 5",
    "HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16 = 6",
    "HM_RDMA_MODE_PREFILL_RS_BF16_AG = 3",
    "HM_RDMA_MODE_PREFILL_BF16_RS_AG = 7",
    "typedef struct hm_rdma_engine hm_rdma_engine_t;",
    "void *result_storage;",
], line_checks=[(226, "typedef struct hm_rdma_engine hm_rdma_engine_t;")])

# --------------------------------------------------- verbatim shim extracts
shim = (HERE / "x05_shim.hpp").read_text(encoding="utf-8")
print("== verbatim extracts vs reference-v8 ==")
verbatim(t_r3, shim, "inline float rank_add(float a, float b) {", "reduce3.hpp rank_add")
verbatim(t_r3, shim, "void scalar_reduce(const In *a", "reduce3.hpp scalar_reduce")
verbatim(t_rf, shim, "uint16_t hm_rdma_f32_to_bf16_rne(float value) {", "rdma_fabric f32_to_bf16_rne")
verbatim(t_rf, shim, "float hm_rdma_bf16_to_f32(uint16_t bits) {", "rdma_fabric bf16_to_f32")
verbatim(t_rf, shim, "int hm_rdma_ring_slot_reusable(uint64_t seq", "rdma_fabric ring_slot_reusable")
verbatim(t_rf, shim, "int hm_rdma_credit_ok(uint64_t seq", "rdma_fabric credit_ok")
verbatim(t_rf, shim, "hm_transport_status_t hm_rdma_shard_bounds(uint64_t payload_bytes",
         "rdma_fabric shard_bounds")

# ------------------------------------------------------------- D93 facts
t_d93 = check("d93_schedule.cpp", [
    "st.baseline_cp_gpu_nodes = 4 * prog.reduce_calls + prog.wait_calls;",
    "st.signal_words = 3 * prog.reduce_calls + prog.wait_calls;",
    "st.removed_projection_waits = prog.reduce_calls;",
    "st.removed_prefetch_waits = prog.wait_calls;",
    "st.residual_ready_observations",
], base=D93)

# ---------------------------------------------------------- derived counts
kCpOps = 1 + 2 * 40 + 2 * 2
reduces = kCpOps - 2
derived = {
    "calls": kCpOps,
    "reductions": reduces,
    "wait_only": 2,
    "baseline_cp_nodes": 4 * reduces + 2,
    "baseline_signal_words": 3 * reduces + 2,
    "baseline_signal_bytes": (3 * reduces + 2) * 8,
    "split_cp_nodes": 5 * reduces + 2,
    "repoint_cp_nodes": 4 + 3 * (reduces - 1) + 2,
    "repoint_signal_words": 1 + reduces + kCpOps,
}
for k, v in derived.items():
    print(f"derived {k}={v}")
if derived["calls"] != 85 or derived["reductions"] != 83:
    failures.append(f"derived program shape wrong: {derived}")
if derived["baseline_cp_nodes"] != 334 or derived["baseline_signal_words"] != 251:
    failures.append(f"derived baseline counts wrong: {derived}")
if derived["baseline_signal_bytes"] != 2008:
    failures.append("baseline signal bytes != 2008 (ledger)")
if derived["split_cp_nodes"] != 417:
    failures.append("split node count != 417 (D93 candidate)")

# --------------------------------------------------- local artefact checks
for name in ["PLAN.md", "REPORT.md", "x05_shim.hpp", "x05_model.hpp", "x05_tests.cpp",
             "x05_split_batch_node.patch", "verify_x05_facts.py"]:
    p = HERE / name
    if not p.is_file():
        failures.append(f"missing local artefact {p}")
    else:
        checked.append((p, sha256(p)))

patch_text = (HERE / "x05_split_batch_node.patch").read_text(encoding="utf-8")
for needle in ["bool CpProgram::wait_node(void *stream, unsigned index, unsigned op) {",
               "!wait_node(e.stream,i,1) ||",
               "!wait_node(e.stream,i,2) ||",
               "bool wait_node(void *stream, unsigned index, unsigned op);"]:
    if needle not in patch_text:
        failures.append(f"patch missing {needle!r}")
if "off == 1 ? 2u : 1u" in patch_text.split("+++")[-1]:
    failures.append("patch still contains the two-op batch node")

print("== checksums ==")
for path, h in sorted(set(checked)):
    print(f"{h}  {path}")
print("== summary ==")
print(f"checked_files={len(set(checked))} failures={len(failures)}")
for f in failures:
    print(f"FAIL {f}")
raise SystemExit(1 if failures else 0)
