# Ops, Deployment & Networking

## Scope
Owns deployment scripts from the dev/build machine to headless compute nodes, Linux system tuning, dedicated Engram NVMe configuration, high-speed RDMA host setup, and private LAN / proxy / VPN ingress.

## Mandatory Pre-Deploy Review Gate (Non-Negotiable)
**No binary, `.so` library, kernel, helper script, systemd unit, or runtime config/env change may be pushed onto any cluster node, even for testing, until all five stages pass in order.**

### Stage 1: Dev-Machine Build, Test, ISA & Static Scan Gate
- Clean Release cross-build targeting the cluster GPU arch (`-O3 -DNDEBUG`; never push debug/sanitizer builds).
- Full relevant test suites pass (`ctest` for `kernels`, `kernels/transport`, `kernels/runtime`, `armor`, `audio`, `ocr`; `cargo test --manifest-path control-plane/Cargo.toml`, `cargo test --manifest-path control-plane/core/Cargo.toml`, `cargo fmt --manifest-path control-plane/Cargo.toml --check`, `cargo clippy --manifest-path control-plane/Cargo.toml --all-targets -- -D warnings`; and `cargo anneal verify --manifest-path control-plane/core/Cargo.toml --proof-dir verification --receipt-out verification/receipts/core-v3.json` + receipt inspection whenever proven Rust changed).
- Mandatory ISA audit passes on both `kernels/build/libhalomesh_kernels.so` and `kernels/runtime/build/libhalomesh_runtime.so`: `python3 kernels/tests/audit_isa.py <arch> <lib.so>` (checks target wave size, 0 spills, 0 scratch, 0 FP64); inspect VGPR occupancy with `-v` and audit touched code separately for zero unverified cooperative grid launches (`hipLaunchCooperativeKernel`).
- Run static hot-path slowdown scans, dead-code / litter scans, and the privacy guard (`python3 ops/check_privacy.py --all`) after the final edit; explicitly disposition every hit (`Fixed`, `Justified`, or `False positive`). Install local `pre-commit` / `pre-push` privacy hooks once via `ops/install-git-hooks.sh`.

### Stage 2: Independent Code Review (Minimum 2 Independent Reviewers)
- Run at least **two independent reviews** (from distinct model families when using AI agents; follow any extra reviewer rules in local `AGENTS.local.md`). Hand each reviewer ONLY the full `git diff`, requirements, and touched files, never the author's self-justifying narrative. Never self-approve.
- **Reviewer A (Correctness, Concurrency & Lossless Integrity):** audits math, numerical stability, greedy + `temp > 0` sampled parity, kernel dispatch cliffs, deadlock/race hazards, rollback invariants, and multi-rank ABI/wire compatibility.
- **Reviewer B (Security, Privacy, Perf Regression & Minimalism):** audits tenant isolation, FFI error signedness/fail-closed behavior, zero PII/secret/private-IP/hostname leaks, TTFT/decode/prefill/RAM/RDMA regression risks, and removal of dead code or zombie flags.
- Every finding cites `file:line` and must end as `FIXED` (with re-verification) or `DISPROVED` (with concrete evidence). **Zero unresolved Critical or High findings.**

### Stage 3: Five-Pillar Sign-Off Checklist
1. **Correctness & Stability:** C/Rust error-code signedness verified; bounded waits and teardown; zero cooperative-kernel concurrent-stream deadlock risk; protocol version bumped on wire changes; exact rollback on reject/cancel.
2. **Security, Isolation & Privacy:** Scoped prefix/KV/vision/suffix isolation intact; revocation purge propagates across all ranks and rejects HTTP `200 OK` on failure; GPU buffers scrubbed on purge; Armor fail-closed and truncation-safe; zero PII, secrets, private IPs, personal hostnames, or `/home/<user>/` paths in tracked code or logs.
3. **Lossless Integrity:** Zero weight modification or re-quantization; FP32 sensitive reductions preserved; dispatch boundaries parity-verified on greedy and sampled paths; zero loosened tolerances or silent fallbacks.
4. **Performance & Memory Safety:** Zero added hot-path host syncs, blocking copies, allocations, locks, or logging; audited for LDS bank conflicts, RDMA size cliffs, launch spikes, TTFT regressions (cold, warm, queued), and per-rank RAM headroom (`>= 3 GiB` free margin).
5. **Minimalism & Rollback:** Zero debug prints, leftover experimental toggles, duplicate fallback paths, or out-of-scope edits; live binary rollback snapshot preserved on every target node.

### Stage 4: Fix-Invalidates-Review Rule
- Any code or config edit made to resolve a Stage 2 or Stage 3 finding invalidates the prior approval; re-run Stage 1 checks and get an independent sign-off on the fix diff before deploying.

### Stage 5: Controlled Push & Post-Deploy Verification
- Record git commit SHA, built artifact SHA-256 checksums, authors, reviewers, and verdicts before pushing.
- Snapshot live binaries and `.so` libraries on each target node into a `.prev`/versioned backup directory before atomic swap so live artifacts can be rolled back in seconds. (Note: `ops/rollback-node.sh` only reverts OS/kernel tuning applied by `ops/setup-node.sh`, not application binaries.)
- Immediately verify `/ready`, live smoke + Tool Armor check, greedy/sampled parity, and a matched-power/thermal A/B benchmark gate covering TTFT + decode + prefill. Roll back live binaries immediately on any parity, memory-floor, or unapproved latency failure.

## Always / Never Rules
- **Zero Compiling on Cluster:** Only push finished, reviewed, compiled binaries and configs to compute nodes, load models to test, and pull logs/metrics back to the dev machine. Never install compilers or dev toolchains on cluster nodes.
- **Headless Linux & Unified Memory:** Keep nodes booted to `multi-user.target` with ZRAM disabled, a strict OS RAM reserve (leaving maximum RAM for models), and explicit GPU/unified-memory kernel parameters so the GPU can address the full configured model RAM pool.
- **Dedicated Engram NVMe Isolation:** Keep the OS and backbone model weights on Drive 1, and mount a separate, dedicated NVMe drive (Drive 2) strictly for Engram tables. Never put OS files, logs, metrics, or swap on the Engram drive so async `io_uring` reads have zero I/O contention.
- **RDMA Host Setup:** Configure `rdma-core` and systemd `LimitMEMLOCK=infinity` so `libibverbs` can pin RDMA memory regions cleanly. Keep the RDMA data fabric completely isolated from management/user traffic.
- **Hardware Truth & Controlled Benchmarks:** Verify actual PCIe link speed/width (`lspci -vv`), NIC driver/mode, memory residency, and thermal/power profiles directly on nodes before citing them in ceilings or A/B gates. Remove all temporary test artifacts from cluster nodes after testing.
- **No Full-Disk Encryption:** Never enable LUKS full-disk encryption on headless compute nodes (it breaks SSH on reboot). Instead, lock down sensitive files (`keys.db`, logs) with strict permissions (`chmod 600`) and a dedicated non-root service user.
- **Private Network Path:** Keep the cluster on a private local LAN behind a router/reverse-proxy/VPN. Never expose cluster nodes directly to the public internet.

## Exact Commands (Read-Only Checks on a Cluster Node)
- Verify headless mode: `systemctl get-default` (must return `multi-user.target`)
- Verify ZRAM is off: `zramctl` (must return empty output)
- Verify RDMA NIC & PCIe link: `rdma link show && ibv_devinfo`

## When Stuck
Before running any command that changes networking, firewall rules, RDMA settings, storage mounts, or boot parameters on a cluster node or router/proxy, stop and show the exact command in plain English so the user never gets locked out of SSH.
