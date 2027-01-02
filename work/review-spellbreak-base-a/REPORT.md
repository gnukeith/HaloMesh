# Stage 4 Pre-Deploy Review Report (Reviewer A, an independent reviewer)

- **Target:** Untouched Spellbreak baseline `fb57e40b4e04c64790212a190717879d1accedd8` (`docs(perf): record V18.5 non-cooperative selection and auto-recovery gate`) cross-built for Track 2 apples-to-apples 3-node A/B benchmarking against approved `spellbreak-a30`.
[Local workflow details omitted.]
- **Verdict:** **APPROVE**

## Summary
All four pinned artifacts match their expected SHA-256 checksums and `0555` read-only permissions at both the start and end of this review. The staged cross-build source tree matches `git archive fb57e40b4e04c64790212a190717879d1accedd8` byte-for-byte across all 452 tracked files (with only the expected copied `kernels/build/libhalomesh_kernels.a` static archive added). All three GPU binaries pass the `gfx1151` ISA audit cleanly with wave32, zero register spills, zero scratch usage, and zero FP64 instructions. ELF and `ldd` hygiene, PII/secret scans, kernel/runtime ctests, and the Release Rust build log all pass with zero blocking findings.

## 1. Pinned Artifact Integrity (Start == End SHA-256 & Mode `0555`)

All 4 artifacts are regular files (not symlinks), mode `0555`, with identical start and end SHA-256 digests and mtimes:

| Artifact | Size (B) | Mode | Start == End SHA-256 | Match |
|---|---:|---|---|---|
| `libhalomesh_runtime.so` | 12,456,176 | `0555` | `b4d2832081a6076117fe001703d4e1cd867758d2687b95327354ca97918a2f60` | PASS |
| `libhalomesh_kernels.so` | 10,701,048 | `0555` | `101812a98a5d012834e4e1d12e88299784681993094f21e7bdfa4dc82edc81f6` | PASS |
| `halomesh_kernel_bench` | 11,358,264 | `0555` | `eeb4b5b410dbaf859111e4efd4a43e7152fd9ebe37afb757723921f123bf4490` | PASS |
| `halomesh-control-plane-spellbreak-base` | 9,736,912 | `0555` | `2994b0b1972f24fd770b72831bcb6ece7b9fa497f794b55f5d522779a406ae2e` | PASS |

## 2. Source Tree Provenance (`spellbreak-base-cross/src/` vs `fb57e40b`)

Compared `git --no-optional-locks -C /workspace/HaloMesh-dfly2-fast archive --format=tar fb57e40b4e04c64790212a190717879d1accedd8` byte-for-byte in memory against `spellbreak-base-cross/src/`:
- **Expected regular files:** 452; **Actual regular files:** 453
- **Missing files:** 0
- **Content diffs:** 0
- **Exec-bit mode diffs:** 0
- **Symlink diffs:** 0 (0 expected, 0 actual)
- **Extra files:** 1 (`kernels/build/libhalomesh_kernels.a`, inside the 1 extra dir `kernels/build`)
- **Static archive cross-check:** `src/kernels/build/libhalomesh_kernels.a` has SHA-256 `cfb1e71dd6d1c12620f913b0c697f2d76460910006c5e60f57b5afcb8d3b8581`, matching `build-kernels/libhalomesh_kernels.a` identically (staged so `kernels/runtime/CMakeLists.txt` resolves `HALOMESH_KERNEL_ARCHIVE`).

## 3. Re-Run ISA Audit (`gfx1151`, `-v`)

Command executed pinned to CPU 1 (`taskset -c 1`):
`PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 <binary>`

Inspected `audit_isa.py` directly: it disassembles every offloaded `elf64-amdgpu` bundle for `gfx1151` and hard-fails on any `_f64` or `scratch_` instruction, missing kernel body, `wavefront_size != 32`, `uses_dynamic_stack != false`, `vgpr_spill_count != 0`, `sgpr_spill_count != 0`, or `private_segment_fixed_size != 0`.

| Binary | Exit | Images | Kernels | WMMA | BPERMUTE | BFI | Max VGPR / SGPR / LDS | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `libhalomesh_runtime.so` | 0 | 7 | 912 | 2104 | 4371 | 2069 | 216 / 99 / 58,448 B | PASS |
| `libhalomesh_kernels.so` | 0 | 6 | 790 | 2020 | 4030 | 1997 | 216 / 99 / 58,448 B | PASS |
| `halomesh_kernel_bench` | 0 | 7 | 801 | 2052 | 4064 | 1997 | 216 / 99 / 58,448 B | PASS |

All three binaries match the exact kernel/image/instruction counts logged in `spellbreak-base-cross.log` and confirm wave32, 0 spills, 0 scratch, and 0 FP64.

**Cooperative kernel audit note:** `hipLaunchCooperativeKernel@hip_4.2` appears as an undefined PLT reference in `libhalomesh_kernels.so` and `libhalomesh_runtime.so` because untouched `fb57e40b` retains the legacy `hm_moe_persistent` symbol (`kernels/hip/linear.hip:1409`, `launch_moe<false>`). Verified in `kernels/runtime/src/forward.cpp:1289-1297` that the runtime exclusively calls `hm_moe_persistent_fast*` (`launch_moe<true>`), which dispatches only non-cooperative standard launches. `bench_v3.hpp:375` is confined to `halomesh_kernel_bench`.

## 4. ELF, `ldd`, Hardening & Privacy Hygiene (All 4 Binaries)

- **Dynamic dependencies (`readelf -d` + `ldd`):**
  - `libhalomesh_runtime.so`: `libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, `ld-linux-x86-64.so.2`. Exports exactly 20 `hm_engine_*` C ABI symbols via `runtime.map` version script. No `RPATH`/`RUNPATH`.
  - `libhalomesh_kernels.so` and `halomesh_kernel_bench`: `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`. No `RPATH`/`RUNPATH`.
  - `halomesh-control-plane-spellbreak-base`: `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2`. PIE executable with `BIND_NOW` (`FLAGS_1: NOW PIE`). No `RPATH`/`RUNPATH`.
- **Hardening & optimization:**
  - All 4 binaries have non-executable stacks (`GNU_STACK RW`), `GNU_RELRO`, and 0 sanitizer symbols (`__asan_`, `__ubsan_`, `__tsan_`, `__msan_`).
  - `CMakeCache.txt` in both `build-kernels` and `build-runtime` confirms `CMAKE_BUILD_TYPE=Release`, `CMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG`, `TARGET_GPU_ARCH=gfx1151`, and `HALOMESH_TIER1_EAGER_FUSIONS=OFF`.
  - The minimal `.debug_str` section (16 lines) in the C++ binaries contains only system Red Hat GCC CRT producer metadata (`__cxa_atexit`, `__dso_handle`) with 0 HaloMesh source paths.
- **PII / secrets / private infrastructure scan (`strings` across all 4 binaries):**
  - `/home/<user>/` paths: **0 hits** across all 4 binaries (Rust crate paths remapped under `/build/.cargo/...`).
  - Private RFC1918 / CGNAT IPv4 addresses: **0 hits**.
  - Secret tokens / private keys: **0 hits**.
  - Personal emails / `.ts.net` / local hostnames: **0 hits**.

## 5. Build & Test Logs (`spellbreak-base-cross.log` and `spellbreak-base.build.log`)

- **`spellbreak-base-cross.log` (2,759 lines):**
  - Kernels (`build-kernels`): configured with `/usr/bin/hipcc`, target `gfx1151`, Release flags (`-O3 -DNDEBUG`). **14/14 ctests passed** (0 failed, 0 skipped, 22.05s).
  - Runtime (`build-runtime`): configured with OpenSSL 4.0.4, `libibverbs`, target `gfx1151`, Release flags (`-O3 -DNDEBUG -Wall -Wextra -Werror`). **10/10 ctests passed** (0 failed, 0 skipped, 13.68s), including `runtime_tests`, `vision_pod13_integration`, and `vision_exact`.
  - Log terminates with matching SHA-256 digests and `SPELLBREAK_BASE_CROSS=PASS`. Zero compiler errors or warnings (only benign unused-var CMake notice for `HALOMESH_GPU_ARCH` since the project uses `TARGET_GPU_ARCH=gfx1151`).
- **`spellbreak-base.build.log` (151 lines):**
  - Clean `cargo build --release` (`Finished 'release' profile [optimized] target(s) in 1m 23s`) with zero warnings or errors.
  - All 147 compiled crate versions match `fb57e40b`'s `control-plane/Cargo.lock` with 0 mismatches.
  - `Cargo.toml` pins `[profile.release]` to `opt-level = 3`, `panic = "unwind"`, `overflow-checks = false`, `debug-assertions = false` (matching Anneal receipt config).
  - **Binary-to-commit provenance cross-check:** Although the temporary build directory `/tmp/cp-rel-spellbreak-base-kz99YP` is ephemeral and no longer on disk, comparing `spellbreak-base` vs `spellbreak-a30` source shows `spellbreak-a30` differs in `control-plane/src/{ffi,scheduler}.rs` (specifically removing `session_state_hash` in favor of `ParkedSeq::verified_prefix`). `nm -C` confirms `halomesh_control_plane::session::session_state_hash` is present in `halomesh-control-plane-spellbreak-base` (1,268 `halomesh` symbols) and absent in `halomesh-control-plane-spellbreak-a30` (1,267 symbols), confirming the binary corresponds to untouched `fb57e40b`.

## 6. Findings & Coverage

- **Blocking findings:** None.
- **Should-fix / Nits:** None (untouched baseline artifact review).
- **Containment & hygiene:** Read-only inspection only on study paths; CPU work pinned to CPU 1 (`taskset -c 1`); zero tracked edits; zero GPU/SSH/compiler execution.
- **Scope note:** `cargo test` / `cargo anneal verify` on `control-plane` were not re-executed in this review because the commit `fb57e40b` is an already-verified untouched baseline and `spellbreak-base.build.log` records the Release build only; artifact integrity and baseline match were verified directly.

## Verdict
**APPROVE** for Track 2 apples-to-apples 3-node A/B benchmarking against `spellbreak-a30`.
