# Stage 4 Provenance & ISA Re-Check (Micro11e, Reviewer A: an independent reviewer)

## Verdict

**APPROVE**

The clean rebuild of `flash_combined_layer_v4_bench` closes the sole blocker from `LN-REV-MICRO11D` / `LDU-REV-MICRO11D` (prior in-place `llvm-objcopy` mutation). All 5 pinned artifacts match their expected SHA-256 digests at start and end with zero drift, the deliverable directory and binary are locked `0555`, the fresh `audit_isa.py -v gfx1151` run matches `audit.log` byte-for-byte (50 kernels, 1 `gfx1151` image, wave32, 0 spills, 0 scratch, 0 FP64), dynamic linkage is clean, and `strings`/ELF scans show zero PII, home paths, private IPs, or secrets.

## Scope & Containment

- Read-only target: `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/flash_combined_layer_v4/`
- CPU affinity: all inspection commands pinned to CPU 0 (`taskset -c 0`).
- Zero `ssh`, `scp`, `hipcc`, GPU execution, model weights, tracked repo edits, global config edits, or writes to study paths.
- Temporary extraction copies lived strictly under `/tmp/micro11e_neon.*` and were removed via `trap` on command exit.

## Checklist Results

### 1. Start Provenance & Permissions

- Directory `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/flash_combined_layer_v4`: mode `0555` (`378` B).
- Binary `flash_combined_layer_v4_bench`: mode `0555`, size `715,952` B.
- Remaining files in directory (`audit.log`, `SHA256SUMS`, `REPORT.md`, and 4 source files): all mode `0444`.
- `sha256sum -c SHA256SUMS`: `5/5 OK`.

| File | Mode | Size (B) | Pinned & Start SHA-256 | End SHA-256 | Drift |
|---|---:|---:|---|---|---|
| `flash_combined_layer_v4_bench` | `0555` | `715952` | `7c2c184397a616bdce259920d5bf1c343354e02b396cf5187580070709f26675` | `7c2c184397a616bdce259920d5bf1c343354e02b396cf5187580070709f26675` | None |
| `flash_combined_layer_v4_spec.hpp` | `0444` | `48161` | `83dc7343c7005c5bd6c8035757858071eac6d48fb7a6e75e768b83ce469222c1` | `83dc7343c7005c5bd6c8035757858071eac6d48fb7a6e75e768b83ce469222c1` | None |
| `flash_combined_layer_v4_gfx1151.hip` | `0444` | `40948` | `2738857bd7ed2f09ebb19fb70ea247ce259997a5950c263dd33f9ce991fdd66d` | `2738857bd7ed2f09ebb19fb70ea247ce259997a5950c263dd33f9ce991fdd66d` | None |
| `flash_combined_layer_v4_bench.hip` | `0444` | `77435` | `ac40151bbd2f0b42548639a1c472c070b5714128cedad4908c98cfda2f6493e9` | `ac40151bbd2f0b42548639a1c472c070b5714128cedad4908c98cfda2f6493e9` | None |
| `test_flash_combined_layer_v4.cpp` | `0444` | `41138` | `170c798c3dc4179c2763e6aab6f86aab061937a5e7fabd9a213faf033b8e9fef` | `170c798c3dc4179c2763e6aab6f86aab061937a5e7fabd9a213faf033b8e9fef` | None |

### 2. ISA Audit, Dynamic Linkage, ELF Metadata & PII/Path Scan

- **ISA audit command**:
  ```bash
  taskset -c 0 env PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" \
    python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py \
    -v gfx1151 /workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/flash_combined_layer_v4/flash_combined_layer_v4_bench
  ```
- **ISA audit result**: exit `0`, 52 output lines, **exact byte-for-byte match** (`diff -u` empty) against pinned `audit.log`:
  `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 50, 'images': 1, 'wmma': 0, 'bpermute': 415, 'bfi': 48}`.
- **Audit script safety**: verified `audit_isa.py` copies the binary into `tempfile.TemporaryDirectory()` before running `llvm-objdump --offloading`, leaving the source directory untouched.
- **ELF / toolchain metadata**:
  - `ELF 64-bit LSB pie executable, x86-64`, `BuildID[sha1]=1cd24cf48e7dde05043381f93fbebfbd59368e1f`.
  - `.comment`: `clang version 22.0.0.rocm`, `Linker: LLD 22.0.0` (plus host CRT GCC 16.2.1 notes).
  - `.hip_fatbin` size `0x62c08`; extracted offload bundle is a single `hipv4-amdgcn-amd-amdhsa--gfx1151` code object (`400,392` B) with `.comment` `clang version 22.0.0.rocm` / `Linker: LLD 22.0.0`.
- **`ldd` / `DT_NEEDED`**:
  - Direct `NEEDED`: `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`.
  - Transitive runtime libraries resolve cleanly (`libhsa-runtime64.so.1`, `libdrm_amdgpu.so.1`, `libelf.so.1`, `libdrm.so.2`, `libnuma.so.1`, `libz.so.1`, `libzstd.so.1`).
  - No `RPATH` or `RUNPATH` entries.
- **`strings` / debug section PII & path scan**:
  - Scanned all 10,698 strings in `flash_combined_layer_v4_bench`, the extracted `gfx1151` bundle, `.debug_str`, and `.debug_line_str` for `/home/`, `/root/`, `/Users/`, username, project/study directory names, RFC1918/Tailscale IPs, hostnames, emails, and key/token patterns: **0 hits**.
  - Only absolute paths in the binary are standard system paths: `/lib64/ld-linux-x86-64.so.2` and glibc's `atexit.c` CRT debug path `/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib`.

### 3. End Provenance & Zero-Drift Verification

- Re-ran `sha256sum` on all 5 pinned files and `sha256sum -c SHA256SUMS` after all inspection commands completed: `5/5 OK`, exact start == end hash equality on all 5 artifacts.
- Re-checked `stat` on directory and binary: both remain `0555`, binary remains `715,952` B.

## Findings

- **Blocking**: None.
- **Should fix**: None.
- **Nits**: None.
