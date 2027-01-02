#!/usr/bin/env python3
"""Read-only source-fact verifier for D93.

Reads the supplied read-only inputs under the cycle root and prints checksums
plus line/substring checks backing PLAN.md and REPORT.md. Never writes to the
inputs and never executes input code.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/tmp/hm-delivery-study.CoKUaGGX/review")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    cycle = root / "cycle"
    v8 = root / "reference-v8" / "kernels"
    failures: list[str] = []
    checked_files: list[tuple[Path, str]] = []

    def check(rel: str, substrings: list[str], base: Path | None = None,
              line_checks: list[tuple[int, str]] | None = None) -> None:
        path = (base or root) / rel if not Path(rel).is_absolute() else Path(rel)
        if not path.is_file():
            failures.append(f"missing {path}")
            return
        checked_files.append((path, sha256(path)))
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        for s in substrings:
            if s not in text:
                failures.append(f"{path}: missing substring {s!r}")
        for lineno, s in line_checks or []:
            if lineno < 1 or lineno > len(lines) or s not in lines[lineno - 1]:
                failures.append(f"{path}:{lineno}: expected {s!r}")

    # ---- reference-v8 source facts -------------------------------------
    ri = "reference-v8/kernels/runtime/src/runtime_internal.hpp"
    check(ri, [
        "constexpr int kHidden = 5120;",
        "constexpr int kLayers = 40;",
        "constexpr int kEngramLayers[2] = {1, 14};",
        "inline constexpr unsigned kCpOps = 1+2*kLayers+2*std::size(kEngramLayers);",
        "inline uint32_t bf16_mode(uint32_t n, bool fp32) {",
        "bool hip_graphs = true, adaptive = true, gpu_spin_sync = true;",
    ], line_checks=[
        (36, "kHidden = 5120"),
        (40, "kLayers = 40"),
        (63, "kEngramLayers[2] = {1, 14}"),
        (1240, "kCpOps = 1+2*kLayers+2*std::size(kEngramLayers)"),
        (1530, "hip_graphs = true"),
    ])
    cg = "reference-v8/kernels/runtime/src/cp_graph.cpp"
    check("reference-v8/kernels/runtime/src/cp_graph.cpp", [
        "CpProgram::CpProgram()",
        "calls[i++] = {kHidden,false};",
        "calls[i++] = {0,false,layer == 1 ? 0 : 1};",
        "calls[i++] = {5*kHidden,true};",
        "hm_engine_status_t CpProgram::progress(Engine &e)",
        "if (!wait_ready(c.ready,1,&aborted)",
        "hm_rdma_allreduce_signal(e.fabric.rdma,&wire,c.done,1)",
        "__atomic_store_n(c.acquired,HM_RDMA_SIGNAL_ERROR,__ATOMIC_RELEASE);",
        "wait(ops[0],c.acquired);",
        "ops[1].operation = hipStreamMemOpWriteValue64;",
        "wait(ops[2],c.done);",
    ], line_checks=[
        (12, "CpProgram::CpProgram()"),
        (57, "allocate(&c.done)"),
        (102, "hm_engine_status_t CpProgram::reduce"),
        (117, "hm_engine_status_t CpProgram::progress"),
        (149, "wait_ready(c.ready"),
    ])
    col = "reference-v8/kernels/runtime/src/collectives.cpp"
    check(col, [
        "static bool sync_producer_impl(Engine &e, unsigned count, bool *mirrored)",
        "if (__atomic_load_n(e.gpu_sync_flag,__ATOMIC_ACQUIRE) == seq)",
        "if (hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) != hipSuccess) return false;",
        "hm_engine_status_t OutputReduction::finish",
        "if (!sync_producer(e,slot.payload_bytes/4)) return HM_ENGINE_E_HIP;",
        "static hm_engine_status_t reduce(Engine &e, const Input *src, Output *dst, uint32_t count)",
        "hm_engine_status_t record_consumed(Engine &e, uint32_t slot)",
    ], line_checks=[
        (122, "sync_producer_impl"),
        (147, "hipStreamSynchronize"),
        (152, "bool sync_producer(Engine &e, unsigned count)"),
        (432, "OutputReduction::finish"),
        (458, "sync_producer(e,slot.payload_bytes/4)"),
        (472, "static hm_engine_status_t reduce"),
    ])
    fwd = "reference-v8/kernels/runtime/src/forward.cpp"
    check(fwd, [
        "hm_engine_status_t apply_engram",
        "allreduce_f32_to_bf16(e,e.tmp_f32,e.eng_kv_bf16,cnt*25600)",
        "hm_engine_status_t readback_args",
        "!sync_producer(e,rows) || e.arg_host_buf[0] == kPickError",
        "static hm_engine_status_t target_stage",
        "static hm_engine_status_t embed_rows",
        "st = reduction.finish(e,src,ffn ? e.ffn_out_x : e.attn_out_x,direct);",
        "st = reduction.finish(e, local, e.x_norm, &result);",
    ], line_checks=[
        (368, "apply_engram"),
        (472, "allreduce_f32_to_bf16"),
        (508, "readback_args"),
        (514, "sync_producer(e,rows)"),
        (1839, "target_stage"),
        (1982, "reduction.finish"),
        (2062, "embed_rows"),
        (2076, "reduction.finish"),
    ])
    ops = "reference-v8/kernels/runtime/src/runtime_ops.hip"
    check(ops, [
        "__threadfence_system();",
        "__hip_atomic_store(flag,seq,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);",
        "if (!valid_signal(seen,1))",
        "bool cp_transfer(const CpBuffers *slot, const uint64_t *guard",
    ], line_checks=[
        (925, "k_signal_seq"),
        (932, "__threadfence_system"),
        (941, "k_cp_transfer"),
    ])
    rf = "reference-v8/kernels/transport/src/rdma_fabric.cpp"
    check(rf, [
        "uint16_t hm_rdma_f32_to_bf16_rne(float value)",
        "hm_transport_status_t hm_rdma_shard_bounds",
        "int hm_rdma_ring_slot_reusable(uint64_t seq, uint32_t slots, int64_t peer_last_rx_seq)",
        "if (slots < 2) {",
        "hm_transport_status_t hm_rdma_allreduce_signal",
        "__atomic_store_n(done_signal_ptr, published, __ATOMIC_RELEASE);",
    ], line_checks=[
        (1767, "hm_rdma_ring_slot_reusable"),
        (1768, "if (slots < 2)"),
        (1839, "hm_rdma_f32_to_bf16_rne"),
        (3683, "hm_rdma_ring_slot_reusable"),
        (4595, "hm_rdma_allreduce_signal"),
        (4628, "done_signal_ptr, published"),
    ])
    r3 = "reference-v8/kernels/transport/src/reduce3.hpp"
    check(r3, [
        "inline float rank_add(float a, float b) {",
        "return a != a ? a + a : a + b;",
        "void scalar_reduce(const In *a, const In *b, const In *c, Out *out, size_t n)",
        "float s = rank_add(rank_add(widen(a[i]), widen(b[i])), widen(c[i]));",
    ], line_checks=[(27, "rank_add"), (32, "scalar_reduce")])
    ht = "reference-v8/kernels/transport/include/halomesh_transport.h"
    check(ht, [
        "HM_RDMA_WORLD_SIZE 3u",
        "HM_RDMA_RING_DEPTH 8u",
        "HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 = 5",
        "HM_RDMA_MODE_PREFILL_BF16_RS_AG = 7",
        "#define HM_RDMA_SIGNAL_ERROR UINT64_MAX",
        "hm_rdma_allreduce_signal(",
    ], line_checks=[
        (55, "HM_RDMA_WORLD_SIZE 3u"),
        (66, "HM_RDMA_RING_DEPTH 8u"),
        (486, "HM_RDMA_SIGNAL_ERROR UINT64_MAX"),
    ])
    ledger = "reference-v8/kernels/runtime/PERF_LEDGER.md"
    check(ledger, [
        "replay 80 device segments",
        "The hardware CP graph is off",
        "Hardware CP adds 2,008 bytes in 251 signal allocations",
    ], line_checks=[
        (12, "80 device segments"),
        (88, "hardware CP graph is off"),
        (97, "251 signal allocations"),
    ])

    # ---- D01 / D03 supplied artifacts ----------------------------------
    d01 = "d01/d01_drop_consumer_fence.patch"
    check(d01, [
        "hm_engine_status_t record_consumed(Engine &, uint32_t) { return HM_ENGINE_OK; }",
        "The GPU read of a mapped collective result is ordered before the transport write",
        "Every caller posts only after a producer fence on",
        "static hm_engine_status_t fence_stream(Engine &e)",
    ], base=cycle)
    check("d03/d03_sim.cpp", ["Reference output for op oi", "hm_rdma_ring_slot_reusable"],
          base=cycle)
    check("d03/extract.sh", ['emit "rx_begin" 2133 2375', "v8_extract.hpp"], base=cycle)

    # ---- upstream execution designs (read-only) ------------------------
    up = "upstream"
    check(f"{up}/FreeToken/REVISION", ["36ef113b9733b5b7464d7fdcf4b01a43e7b22fd6"], base=cycle)
    check(f"{up}/FreeToken/python/freetoken/kernel/csrc/cpu_moe/gpu_sync_hip.cpp", [
        "HIP stream memory operations for the CPU MoE flag handshake.",
        "The ops of one batch node run in parallel, so each write gets its own node",
        "hipEventRecordWithFlags(publication, s, hipEventRecordExternal)",
        "hipEventReleaseToSystem",
        "write_value(s, impl_->done, 0, ops)",
        "write_value(s, impl_->ready, task, ops ? ops + 1 : nullptr)",
        "void GpuSync::cpu_done() { flag_store_release",
        "uint64_t GpuSync::cpu_poll()",
    ], base=cycle, line_checks=[
        (142, "ops of one batch node run in parallel"),
        (253, "hipEventReleaseToSystem"),
        (256, "hipEventRecordExternal"),
    ])
    check(f"{up}/FreeToken/python/freetoken/kernel/csrc/cpu_moe/gpu_sync.h", [
        "One task is in flight at a time",
        "gpu_submit(stream, task), cpu_poll() returns task once",
        "gpu_wait(stream) holds later work of the stream until cpu_done()",
    ], base=cycle)
    check(f"{up}/FreeToken/python/freetoken/engine/graph.py", [
        "Otherwise the first replay pushes every node behind the graph's own stream WAIT",
        "and a large graph then blocks cudaGraphLaunch until the WAIT is released",
        "cuGraphUpload",
    ], base=cycle, line_checks=[(105, "first replay pushes every node")])
    check(f"{up}/FreeToken/python/freetoken/kernel/csrc/cpu_moe/cpu_moe_ext.cpp", [
        "This removes the ~2x30-50us host-func dispatch round trips per MoE layer per decode step",
        "void coordinator_loop()",
        "gpu_sync->cpu_done();",
    ], base=cycle)
    check(f"{up}/exllamav3/REVISION", ["a7c9ade2940f58281d77a556699ccb3c1bfe8454"], base=cycle)
    check(f"{up}/exllamav3/exllamav3/exllamav3_ext/cpu/moe_handoff.h", [
        "flag consumed[]",
        "Slot reuse waits on this, not done",
        "CUDA's 32-bit wait compares cyclically",
        "HIP's compares as plain unsigned >=",
        "64-bit flags that never wrap",
    ], base=cycle, line_checks=[
        (28, "Slot reuse waits on this"),
        (43, "CUDA's 32-bit wait compares cyclically"),
    ])
    check(f"{up}/exllamav3/exllamav3/exllamav3_ext/cpu/moe_handoff.cu", [
        "note the memop wait has no timeout",
        "slot's next tenant",
        "flag_write_on(stream, consumed_flag, seq);",
        "flag_write_on(stream, data_ready_flag, seq);",
    ], base=cycle, line_checks=[(69, "no timeout")])
    check(f"{up}/gufo/REVISION", ["cc8a9bf5b535a0092a792d7c1238849bcbdcc888"], base=cycle)
    check(f"{up}/gufo/src/runtime/hip/transfer_pool.cpp", [
        "hipEventDisableTiming | (state->shared ? hipEventReleaseToSystem : 0)",
        "Every lease drained its fence before releasing its slot.",
    ], base=cycle, line_checks=[(364, "hipEventReleaseToSystem")])
    check(f"{up}/Strata/REVISION", ["464a7bde8c67caf98a65a971fa8bc9856720941c"], base=cycle)
    check(f"{up}/Strata/engine/src/split/src/prefill.cu", [
        "cuStreamWriteValue32",
        "cuStreamWaitValue32",
        "every card idle first: a card's stream writes its numbers into the next cards' flags",
        "the attention partials to their heads' cards",
    ], base=cycle)
    check(f"{up}/DeepInfer/REVISION", ["cdd32f0ce5827ccdb817745d961d27c5353ec61e"], base=cycle)
    check(f"{up}/DeepInfer/deepinfer/worker/cuda_graph_runner.py", [
        "self.graph_stream = torch.cuda.Stream()",
        "with torch.cuda.graph(graph, pool=self.graph_memory_pool",
        "torch.cuda.current_stream().wait_stream(self.graph_stream)",
        "cuda_graph_data.graph.replay()",
    ], base=cycle, line_checks=[(127, "torch.cuda.graph")])
    check(f"{up}/DeepInfer/csrc/graph_timer/graph_timer_cuda.cpp", [
        "cudaEventRecordExternal",
        "cudaEventRecordWithFlags",
    ], base=cycle)

    # ---- derived counts ------------------------------------------------
    derived = {
        "calls": 1 + 2 * 40 + 2 * 2,
        "reduce_calls": 1 + 2 * 40 + 2,
        "wait_calls": 2,
        "signal_words": 3 * 83 + 2,
        "normal_layer_waits_removed": 38 * 2,
        "engram_layer_waits_removed": 2 * 3,
        "embed_waits_removed": 1,
        "total_projection_waits_removed": 38 * 2 + 2 * 3 + 1,
    }
    if derived["calls"] != 85 or derived["reduce_calls"] != 83 or derived["signal_words"] != 251:
        failures.append(f"derived count mismatch: {derived}")

    print("== source checksums ==")
    for path, h in sorted(set(checked_files)):
        print(f"{h}  {path}")
    print("== derived counts ==")
    for k, v in derived.items():
        print(f"{k}={v}")
    print("== summary ==")
    print(f"checked_files={len(set(checked_files))} failures={len(failures)}")
    for f in failures:
        print(f"FAIL {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
