# HaloMesh: Root Agent Instructions

## Scope
Master rules for HaloMesh, an open-source, ultra-fast, verifiable, low-LOC distributed inference engine for clustered unified-memory compute nodes.

- Subfolder `AGENTS.md` files extend these rules for their area (they never loosen root safety or hardware-isolation rules).
- If a gitignored `AGENTS.local.md` exists in the repo root, read it too for the owner's specific hardware targets, model choices, storage layout, RDMA NICs, and local network setup.

## Repository Map
- `control-plane/` — Single public-facing Rust API gateway, API keys, continuous batching, Prefix/KV caching, memory budgets, and live metrics
- `verification/` — Lean 4 specifications and Anneal proofs for the Rust Control Plane
- `kernels/` — GPU inference kernels, high-speed RDMA (`libibverbs`) transport, Tensor Parallelism, inference math, and Engram async I/O + hot-row cache
- `armor/` — CPU `decision-model` tool-call guardrail (OpenRouter Armor style)
- `ops/` — Cross-compile deploy loop, headless Linux tuning, dedicated Engram NVMe setup, and RDMA/network configs
- `audio/` *(future)* — Dedicated folder for NPU / auxiliary-accelerator `audio models` (STT, with TTS planned in the architecture for later), kept completely separate from `kernels/`

## Always / Never Rules
- **Target Cluster Architecture:** Clustered headless Linux compute nodes (`multi-user.target`, ZRAM off) with unified-memory GPUs/APUs linked over a high-speed RDMA fabric (`libibverbs`). Keep public code configurable by target GPU arch, node count, and RAM budget—never hardcode one owner's specific hardware or model names.
- **Strict Hardware Split (Zero Bandwidth Contention):**
  - **GPU:** `primary LLM` + `speculative drafter` using Tensor Parallelism across cluster nodes over RDMA.
  - **CPU:** Single Rust Control Plane + `decision-model` Tool Armor.
  - **NPU / Dedicated Accelerator:** `audio models` (in future `audio/`), completely isolated from GPU compute and bandwidth.
- **Never Modify or Re-Quantize Weights:** Always run the `primary LLM` and `audio models` in their exact native published weights and precision with zero modification or re-quantization.
- **Storage & Caching Architecture:** Keep Engram tables on a dedicated NVMe drive (separate from the OS/backbone drive) read asynchronously (e.g., `io_uring`) with zero OS/log contention. Use both Prefix/KV caching (in `control-plane/`) and an in-RAM Engram hot-row cache (prioritizing Layer 1) using spare RAM headroom.
- **Zero Compiling on Compute Nodes:** NEVER run builds, compilers, or Lean/Anneal checks on cluster nodes. Always build and verify on a separate dev/build machine cross-targeting the cluster's GPU architecture.
- **No Silent Fallbacks:** NEVER silently fall back from RDMA to TCP, from GPU to CPU, or skip Tool Armor silently. Fail fast and surface the error.
- **No TEEs, LUKS, or Bloat:** NEVER suggest hardware TEEs/enclaves, full-disk encryption (LUKS) on headless compute nodes, or heavy external frameworks. Protect sensitive files (API key store, logs) directly and keep LOC low and readable.
- **Plain English:** Explain technical choices, math, and trade-offs simply without unnecessary jargon.
- **No Secrets:** Never hardcode API keys, passwords, or private IPs in code or docs.
- **Clean Git Commits:** Make small, focused commits (one logical change per commit) with clear, descriptive messages (e.g., `docs(kernels): ...`, `feat(control-plane): ...`)—never lump unrelated changes into one giant commit. Never add AI agents as commit authors or `Co-Authored-By` trailers.

## Exact Commands
- Check subfolder `AGENTS.md` files for build, test, and verification commands.

## When Stuck
If you are unsure about an API, hardware flag, math formula, or proof tactic, STOP and ask the user in plain English. Never guess or silently change the architecture.
