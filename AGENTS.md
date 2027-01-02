# HaloMesh: Root Agent Instructions

## Scope
Master rules for HaloMesh, an open-source, ultra-fast, verifiable, low-LOC distributed inference engine for clustered unified-memory compute nodes.

- Subfolder `AGENTS.md` files extend these rules for their area (they never loosen root safety, lossless, review, privacy, or hardware-isolation rules).
- Keep personal hardware setups, private network details, and preferred agent/model workflows strictly in gitignored `AGENTS.local.md` so tracked repository files stay clean and contributor-friendly.

## Repository Map
- `control-plane/` : Single public-facing Rust API gateway, API keys, continuous batching, Prefix/KV caching, memory budgets, and live metrics
- `verification/` : Lean 4 specifications and Anneal proofs for the Rust Control Plane
- `kernels/` : GPU inference kernels (`kernels/hip/`), high-speed RDMA (`libibverbs`) transport (`kernels/transport/`), runtime (`kernels/runtime/`), Tensor Parallelism, speculative decoding, and Engram async I/O + hot-row cache
- `armor/` : CPU `decision-model` tool-call guardrail (OpenRouter Armor style)
- `audio/` : Dedicated NPU / auxiliary-accelerator `audio models` (STT, with TTS planned in the architecture), kept isolated from GPU compute and bandwidth
- `ocr/` : Auxiliary document/OCR pipeline
- `ops/` : Cross-compile deploy loop, headless Linux tuning, dedicated Engram NVMe setup, and RDMA/network configs
- `tools/` : Dev-machine offline tooling, trace capture, and analysis harnesses

## Always / Never Rules
- **Target Cluster Architecture:** Clustered headless Linux compute nodes (`multi-user.target`, ZRAM off) with unified-memory GPUs/APUs linked over a high-speed RDMA fabric (`libibverbs`). Keep all public code and docs configurable by target GPU arch, node count, and RAM budget; never hardcode one owner's hardware, hostnames, private IPs, or model names in tracked files.
- **Strict Hardware Split (Zero Bandwidth Contention):**
  - **GPU:** `primary LLM` + `speculative drafter` using Tensor Parallelism across cluster nodes over RDMA.
  - **CPU:** Single Rust Control Plane + `decision-model` Tool Armor.
  - **NPU / Dedicated Accelerator:** `audio models` in `audio/`, completely isolated from GPU compute and bandwidth.
- **Never Modify or Re-Quantize Weights:** Always run the `primary LLM` and `audio models` in their exact native published weights and precision with zero modification or re-quantization.
- **Storage & Caching Architecture:** Keep Engram tables on a dedicated NVMe drive (separate from the OS/backbone drive) read asynchronously (e.g., `io_uring`) with zero OS/log contention. Use both Prefix/KV caching (in `control-plane/`) and an in-RAM Engram hot-row cache (prioritizing Layer 1) using spare RAM headroom.
- **Zero Compiling on Compute Nodes:** NEVER run builds, compilers, or Lean/Anneal checks on cluster nodes. Always build and verify on a separate dev/build machine cross-targeting the cluster's GPU architecture.
- **No Silent Fallbacks:** NEVER silently fall back from RDMA to TCP, from GPU to CPU, or skip Tool Armor silently. Fail fast and surface the error.
- **No TEEs, LUKS, or Bloat:** NEVER suggest hardware TEEs/enclaves, full-disk encryption (LUKS) on headless compute nodes, or heavy external frameworks. Protect sensitive files (API key store, logs) directly and keep LOC low and readable.
- **Ruthless Codebase Minimalism:** Delete dead code, superseded experimental paths, unused env knobs, and leftover helper scripts in the same change so the repository stays small, sharp, and maintainable.
- **Plain English:** Explain technical choices, math, and trade-offs simply without unnecessary jargon.
- **Zero PII, Secrets, or Private Infrastructure on GitHub:** Never commit PII (real names, personal emails, addresses, phone numbers, local `/home/<user>/` paths), API keys, passwords, SSH keys, private LAN/VPN IPs, personal hostnames, or personal agent workflow configs into tracked code, docs, ledgers, or git history. Keep owner-specific configs strictly in gitignored files (`AGENTS.local.md`, `.env`, etc.).
- **Clean Git Commits:** Make small, focused commits (one logical change per commit) with clear, descriptive messages (e.g., `docs(kernels): ...`, `feat(control-plane): ...`). Never lump unrelated changes into one commit, and never add AI agents as commit authors or `Co-Authored-By` trailers.

## Research & Lossless Breakthrough Protocol
- **Assume the Hardware Is Severely Underestimated:** Never look at a first-pass memory bandwidth number and declare "nothing left to do." Push aggressively for major **lossless** gains in decode, prefill, latency, and TTFT without ever compromising security, exactness, or native published weights.
- **Real Deep Research, Zero Fabrication:** Ban shallow searches and guesses. Study primary sources (arXiv papers, hardware ISA manuals, upstream kernel source, and specialized inference engines) before declaring any physical limit or choosing a design.
- **Prove Real Ceilings, Kill Fake Roofline Excuses:** Any claimed physical wall requires a reproducible dev-machine script grounded in *measured* hardware ceilings (DRAM BW, matrix TFLOPS, verified link BW/latency, NVMe IOPS). Always explore lossless structural levers first: cutting Token-0 critical-path work, raising accepted tokens per weight-read, lossless byte/wire compression, exact causal-cone/YOCO pruning, overlap of compute/RDMA/NVMe, and ISA-saturated kernels.
- **Three-Bucket Discipline:**
  1. `[Same-Contract 100% Lossless]`: Untouched native weights, exact greedy + sampled distribution integrity, zero security loosening. Pursue aggressively.
  2. `[Hardware / OS / Runtime Unlocks]`: Driver, cooling/TDP, PCIe/NIC, or kernel parameter changes. Quantify payoff and get owner approval before touching any cluster node.
  3. `[Contract-Breaking Frontier (Quarantined)]`: Anything that alters weights, precision, or output distribution. Research notes only; never implement or silently enable.
- **Four-Dimensional Performance Contract:** Every inference change must track and report all four together: (1) **TTFT** (cold, warm-prefix, and queued under decode load), (2) **decode tok/s** (solo, concurrent aggregate, slowest-stream floor, ITL p99), (3) **cold prefill tok/s** (short through long context), and (4) **exact lossless parity** (greedy and `temp > 0` sampled). Never trade away TTFT silently for a decode win or vice versa.

## Mandatory Pre-Deploy Review Gate
- **Extensive Review Before Any Cluster Push:** Nothing (binaries, `.so` libraries, scripts, systemd units, or runtime config/env changes) may be deployed onto cluster nodes, even for testing, until it passes every stage of the **Mandatory Pre-Deploy Review Gate** in `ops/AGENTS.md` (clean dev build, tests, ISA audit, static/dead-code scan, independent review with zero self-approval, and verified rollback plan).

## Exact Commands
- Check subfolder `AGENTS.md` files for build, test, ISA audit, and verification commands.

## When Stuck
Safe dev-machine exploration (deep literature/engine research, reproducible CPU roofline scripts, local unit/math tests) can proceed autonomously. Stop and ask the user in plain English before any irreversible networking/storage/boot change, contract-breaking trade-off, or unclear unsafe C++/ABI/proof detail.
