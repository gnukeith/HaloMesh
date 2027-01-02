# Compute & Network Plane (C++/GPU Kernels, RDMA & Inference Math)

## Scope
Owns GPU inference kernels (`kernels/hip/`), high-speed RDMA (`libibverbs`) transport (`kernels/transport/`), runtime orchestration (`kernels/runtime/`), Tensor Parallelism, `primary LLM` + `speculative drafter` inference math, and Engram async NVMe reads + in-RAM hot-row caching. Do not put HTTP, API key, user-facing, or `audio/` logic here.

## Always / Never Rules
- **Cross-Compile Target:** Always build on the dev/build machine targeting the cluster's configured GPU architecture (see `AGENTS.local.md` or build config), never the dev machine's local GPU.
- **Native Published Weights Only:** Run the `primary LLM` in its exact native published weights with zero modification or re-quantization. Accumulate sensitive reductions (softmax, RMSNorm, AllReduce) in **FP32** to avoid precision drift or NaNs.
- **Parallelism & Speculative Decoding:** Prioritize **Tensor Parallelism** across cluster nodes over RDMA for fast decode, prefill, and TTFT on both single-user and parallel multi-user / multi-sub-agent / parallel tool-call workloads. Integrate the `speculative drafter` so the `primary LLM` verifies multiple draft tokens in a single memory pass without bloating TTFT.
- **Engram Async I/O & Hot-Row Cache:** Read Engram tables asynchronously (e.g., via `io_uring`) from the dedicated Engram NVMe drive, backed by an in-RAM hot-row cache (prioritizing Layer 1) sized from spare RAM headroom.
- **Unified Memory & RDMA Hygiene:** On unified-memory nodes, avoid unnecessary host/device copies. Pin and pre-register RDMA buffers (`ibv_reg_mr`) once at startup, never on the hot per-token decode path, to avoid extra copies and latency spikes.
- **No TCP Fallback:** If RDMA fails or drops, return an error cleanly to the Control Plane. Never silently fall back to TCP.
- **Thin C ABI:** Expose a plain `extern "C"` header returning explicit error codes. Never throw C++ exceptions across FFI into Rust.
- **Reference Tests & Plain-English Math:** Before writing complex tensor shapes, attention kernels, or AllReduce math, explain what the math is doing in plain English. Check new kernel math against a simple CPU FP32 reference test.

## Lossless Kernel, Drafter & Prefill Research Rules
- **Profile Full Step Breakdown First:** Measure time and bytes across active weights, KV/indexer traffic, drafter passes, kernel launch overhead, RDMA wait, NVMe wait, and host syncs before picking a target. Never stop at a naive single-token bandwidth estimate.
- **Mine Specialized Prior Art Deeply:** Before concluding any kernel, collective, or drafter bottleneck is unavoidable, run deep primary-source research and inspect how specialized inference engines solve the exact same barrier (ISA tiling, wave occupancy, LDS layout, direct command/AQL queues, lossless wire codecs, block-parallel drafting, dynamic vocab shortlists).
- **Protect TTFT on Speculative Paths:** Keep drafter predecessor saves, KV staging, and post-prefill drafting off the Token-0 critical path. Benchmark every drafter or prefill change with drafter ON and OFF across cold TTFT, warm-prefix TTFT, queued TTFT, solo/multi-user decode tok/s, and prefill tok/s.
- **Shape-Invariant Parity & Deadlock Safety:** Test every kernel dispatch threshold (batch-width cliffs, chunk boundaries, YOCO cones, multi-rank reduction orders) against an FP32 reference on both greedy and `temp > 0` sampled paths. Never introduce cooperative grid launches (`hipLaunchCooperativeKernel` or equivalent) without concurrent-stream deadlock stress proof; prefer non-cooperative single-pass/tiled kernels.
- **Zero Dead Paths:** Delete superseded kernel variants, unused env knobs, and fallback paths in the same change before submitting for pre-deploy review.

## Exact Commands (Run on Dev/Build Machine Only)
- Core GPU kernels: `cmake -B kernels/build -S kernels -DTARGET_GPU_ARCH="<arch>" && cmake --build kernels/build -j && ctest --test-dir kernels/build --output-on-failure`
- RDMA transport: `cmake -B kernels/transport/build -S kernels/transport && cmake --build kernels/transport/build -j && ctest --test-dir kernels/transport/build --output-on-failure`
- Runtime: `cmake -B kernels/runtime/build -S kernels/runtime -DTARGET_GPU_ARCH="<arch>" && cmake --build kernels/runtime/build -j && ctest --test-dir kernels/runtime/build --output-on-failure`
- Mandatory ISA audit (target wave size, 0 register spills, 0 scratch, 0 FP64): `python3 kernels/tests/audit_isa.py <arch> <built_lib.so>`

## When Stuck
Never guess GPU intrinsics, `libibverbs` struct fields, or `io_uring` flags. Research primary vendor ISA/driver docs first; if a kernel, RDMA, or async I/O call is still unclear, stop and ask in plain English before writing unsafe C++.
