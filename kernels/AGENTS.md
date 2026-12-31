# Compute & Network Plane (C++/GPU Kernels, RDMA & Inference Math)

## Scope
Owns GPU inference kernels, high-speed RDMA (`libibverbs`) communication, Tensor Parallelism, `primary LLM` + `speculative drafter` inference math, and Engram async NVMe reads + in-RAM hot-row caching. Do not put HTTP, API key, user-facing, or `audio/` logic here.

## Always / Never Rules
- **Cross-Compile Target:** Always build on the dev/build machine targeting the cluster's configured GPU architecture (see `AGENTS.local.md` or build config), never the dev machine's local GPU.
- **Native Published Weights Only:** Run the `primary LLM` in its exact native published weights with zero modification or re-quantization. Accumulate sensitive reductions (softmax, RMSNorm, AllReduce) in **FP32** to avoid precision drift or NaNs.
- **Parallelism & Speculative Decoding:** Prioritize **Tensor Parallelism** across cluster nodes over RDMA for the fastest decode speed on both single-user and parallel multi-user / multi-sub-agent / parallel tool-call workloads. Integrate the `speculative drafter` so the `primary LLM` verifies multiple draft tokens in a single memory pass.
- **Engram Async I/O & Hot-Row Cache:** Read Engram tables asynchronously (e.g., via `io_uring`) from the dedicated Engram NVMe drive, backed by an in-RAM hot-row cache (prioritizing Layer 1) sized from spare RAM headroom.
- **Unified Memory & RDMA Hygiene:** On unified-memory nodes, avoid unnecessary host/device copies. Pin and pre-register RDMA buffers (`ibv_reg_mr`) once at startup—never on the hot per-token decode path—to avoid extra copies and latency spikes.
- **No TCP Fallback:** If RDMA fails or drops, return an error cleanly to the Control Plane. Never silently fall back to TCP.
- **Thin C ABI:** Expose a plain `extern "C"` header returning explicit error codes. Never throw C++ exceptions across FFI into Rust.
- **Reference Tests & Plain-English Math:** Before writing complex tensor shapes, attention kernels, or AllReduce math, explain what the math is doing in plain English. Check new kernel math against a simple CPU FP32 reference test.

## Exact Commands (Run on Dev/Build Machine Only)
- Configure CMake for the cluster GPU target (pass your target arch from `AGENTS.local.md` / `CMakeLists.txt`): `cmake -B build -DTARGET_GPU_ARCH="<arch>"`
- Compile kernels: `cmake --build build -j`
- Run CPU/math unit tests: `ctest --test-dir build --output-on-failure`

## When Stuck
Never guess GPU intrinsics, `libibverbs` struct fields, or `io_uring` flags. If a kernel, RDMA, or async I/O call is unclear, stop and ask in plain English before writing unsafe C++.
