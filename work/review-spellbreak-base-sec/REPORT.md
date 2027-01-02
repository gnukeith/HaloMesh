# Stage 4 Pre-Deploy Review (Reviewer B): Untouched Spellbreak Baseline Cross-Build

**Verdict: APPROVE**

- Target: clean `fb57e40b4e04c64790212a190717879d1accedd8` (`docs(perf): record V18.5 non-cooperative selection and auto-recovery gate`) cross-built for Track 2 3-node A/B against approved `spellbreak-a30`.
[Local workflow details omitted.]
- No blocking findings; only non-blocking parity/annotation notes at the end.

## 1. Pinned artifact digests and mode (start == end)

All 4 are regular files, mode `0555`, unchanged mtime, identical SHA-256 at start and end, matching expected:

| Artifact | Size | Mode | SHA-256 (start == end == expected) |
|---|---:|---|---|
| `build-runtime/libhalomesh_runtime.so` | 12,456,176 | `0555` | `b4d2832081a6076117fe001703d4e1cd867758d2687b95327354ca97918a2f60` |
| `build-kernels/libhalomesh_kernels.so` | 10,701,048 | `0555` | `101812a98a5d012834e4e1d12e88299784681993094f21e7bdfa4dc82edc81f6` |
| `build-kernels/halomesh_kernel_bench` | 11,358,264 | `0555` | `eeb4b5b410dbaf859111e4efd4a43e7152fd9ebe37afb757723921f123bf4490` |
| `cp-release-bins/halomesh-control-plane-spellbreak-base` | 9,736,912 | `0555` | `2994b0b1972f24fd770b72831bcb6ece7b9fa497f794b55f5d522779a406ae2e` |

Sidecar `artifacts.sha256` matches all four of its entries, including `libhalomesh_kernels.a` (`cfb1e71d...`, 10,949,234 B).

## 2. Source provenance (`spellbreak-base-cross/src` vs clean `fb57e40b`)

- Extracted `git -C HaloMesh-dfly2-fast archive fb57e40b4e04c64790212a190717879d1accedd8` (commit resolves cleanly; dirty checkout ignored) to a scratch dir and compared against `spellbreak-base-cross/src`:
  - 452 tracked files, 0 missing, 0 content diffs (`diff -rq`), 0 symlinks, 0 mode/exec-bit diffs.
  - Sole extra: `src/kernels/build/libhalomesh_kernels.a` (expected staging for `kernels/runtime/CMakeLists.txt`); its SHA-256 `cfb1e71dd6d1c12620f913b0c697f2d76460910006c5e60f57b5afcb8d3b8581` equals `build-kernels/libhalomesh_kernels.a` and the sidecar. Mode `0644` (normal archive).
- Build flags: both CMake caches `CMAKE_BUILD_TYPE=Release`, `TARGET_GPU_ARCH=gfx1151`, CXX `-O3 -DNDEBUG`; device compile command `hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -DHM_TARGET_ARCH=\"gfx1151\" -DHM_TARGET_WGPS=20 -DHM_TIER1_EAGER_FUSIONS=0`; runtime adds `-Werror -fno-fast-math -ffp-contract=off`. `HALOMESH_GPU_ARCH` unused warning is same harmless CMake warning as a30 (real knob is `TARGET_GPU_ARCH`).

## 3. Re-run ISA audit (`audit_isa.py -v gfx1151`, CPU 4)

Exit 0 on all three; counts identical to `spellbreak-base-cross.log`:

| Binary | Kernels | Images | WMMA | BPERMUTE | BFI |
|---|---:|---:|---:|---:|---:|
| `libhalomesh_runtime.so` | 912 | 7 | 2104 | 4371 | 2069 |
| `libhalomesh_kernels.so` | 790 | 6 | 2020 | 4030 | 1997 |
| `halomesh_kernel_bench` | 801 | 7 | 2052 | 4064 | 1997 |

- Script hard-checks per kernel: `wavefront_size=32`, `uses_dynamic_stack=false`, `vgpr_spill_count=0`, `sgpr_spill_count=0`, `private_segment_fixed_size=0`, no `_f64`/`scratch_` symbols, plus all offload bundles must be `gfx1151`.
- Extra independent check: extracted all offload bundles; all images are `gfx1151` only (7/6/7), zero FP64 instruction mnemonics (`[a-z0-9_]*f64*`) in disassembly, zero `v_mfma_*`.

## 4. ELF / `ldd` hygiene and PII/secret scan

- `libhalomesh_runtime.so`: NEEDED `libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, `ld-linux-x86-64.so.2`; SONAME `libhalomesh_runtime.so`; exports exactly the 20 `hm_engine_*` ABI symbols (dynsym list identical to approved a30 runtime); no RPATH/RUNPATH; GNU_STACK `RW`; partial RELRO (same as a30).
- `libhalomesh_kernels.so`: NEEDED `libamdhip64.so.7` + stdc++/m/gcc_s/c/ld-linux; SONAME `libhalomesh_kernels.so`; 58 dynsyms = 20 ABI + 32 `__hip_cuid_*` data + etc., ABI symbols identical to a30 (only `__hip_cuid_*` hashes differ); no RPATH; GNU_STACK `RW`; partial RELRO (same as a30).
- `halomesh_kernel_bench`: NEEDED `libamdhip64.so.7` + stdc++/m/gcc_s/c/ld-linux; no RPATH; GNU_STACK `RW`; partial RELRO (same as a30).
- `halomesh-control-plane-spellbreak-base`: NEEDED `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2`; PIE `DYN` with `BIND_NOW` (`NOW PIE`); no RPATH; GNU_STACK `RW`.
- Raw-byte + `strings` scans on all 4 binaries: **0** hits for `user`, `/home/`, `/tmp/cp-rel`, `HaloMesh-DSpine`, private IPs (`10/172.16-31/192.168`), emails, JWTs/SSH/PEM/`sk-`/`AKIA`. Rust deps are remapped to `/build/.cargo/registry/...`; local Rust paths are relative (`src/ffi.rs` etc.). Only IP-regex matches are Unicode version-table strings (`02.13.03.13`, etc.) in the CP tokenizer blob, not addresses. No hardcoded secrets; env knobs only (`HALOMESH_PEPPER`, `HALOMESH_ADMIN_KEY`, `HALOMESH_TRACE_SINK_TOKEN`, etc.).

## 5. Build/test logs and CP provenance

- **`spellbreak-base-cross.log`:** kernel ctest **14/14 passed, 0 failed** (reference_math, swiglu, v3, v6, v9, v10, v14, v15, v16, u2, pages, index, mismatch, abi); runtime ctest **10/10 passed, 0 failed** (7 vision tests, vision_pod13_integration, runtime_tests, vision_exact); `Testing/Temporary/LastTest.log` agrees; no DISABLED/WILL_FAIL/SKIP in CTest files; verbose ISA summaries for all 3 binaries match my rerun; ends with artifact SHA-256 list and `SPELLBREAK_BASE_CROSS=PASS`.
- **`spellbreak-base.build.log`:** clean Rust release compile from `/tmp/cp-rel-spellbreak-base-kz99YP/control-plane` (halomesh_core + halomesh-control-plane), 147 crate compile lines (same count/versions as a30), zero warnings/errors, `Finished release profile [optimized] target(s) in 1m 23s`; output binary mtime is 9 ms after log mtime.
- **Independent reproducible-build proof of untouched `fb57e40b` CP:** copied only `control-plane/` from the verified-identical `spellbreak-base-cross/src` into a fresh `/tmp/halomesh` dir and ran `RUSTFLAGS="--remap-path-prefix=$HOME=/build" CARGO_TARGET_DIR=... taskset -c 4 nice -n 19 cargo build --release --offline --locked` (rustc 1.100.0). Result: `2994b0b1972f24fd770b72831bcb6ece7b9fa497f794b55f5d522779a406ae2e` (9,736,912 B), **byte-identical** (`cmp`) to the pinned CP binary. So the CP binary is deterministically reproduced from clean `fb57e40b` sources.

## 6. Non-blocking notes

- C++ artifacts are `BIND_NOW=no` / partial RELRO and not stripped, matching approved a30 build conventions; no change vs A/B parity.
- `src/kernels/build/libhalomesh_kernels.a` is `0644` while ELF pins are `0555`; irrelevant to runtime.
- Scratch dirs/temp logs used for this review were removed; no tracked repo edits (only untracked `work/review-spellbreak-base-sec/REPORT.md`).
