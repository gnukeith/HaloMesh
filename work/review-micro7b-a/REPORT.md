# Stage 4 Pre-Deploy Re-Verification Report (`LN-REV-MICRO7B`, Reviewer A, an independent reviewer)

- Artifact: `bf16_relu2_w2_v2_bench` (cleanly rebuilt, read-only mode `0555`, `185,984` bytes, GNU Build ID `17b69d8a0fb624d17ec20faf794cbd625be343ef`)
- Scope: Independent Stage 4 provenance and binary re-verification closing the single in-place `objcopy` provenance-drift block from `LN-REV-MICRO7` (confirming parity with `LDU-REV-MICRO7` approval)
- Verdict: **APPROVE**

## Executive Verdict

**APPROVE**

The cleanly rebuilt, read-only (`0555`) `bf16_relu2_w2_v2_bench` binary passes every provenance, ISA, fatbin/ELF, security/hygiene, memory, parity, and benchmark-honesty check with zero defects. Both start-of-review and end-of-review SHA-256 digests match the pinned expected hash `798611605b023e18ad7f98c867d4c099e35f24ec1f5dd27ae9f00dd058e49254` with zero drift, closing the sole blocking issue from `LN-REV-MICRO7`.

## 1. Start and End SHA-256 Provenance (Immutability Confirmed)

All target files were inspected strictly read-only; no files in the build directory were touched or modified, and temporary extraction copies in `/tmp/` were removed and verified absent.

| File | Mode | Size (B) | Expected SHA-256 | Start SHA-256 | End SHA-256 | Status |
|---|---:|---:|---|---|---|---|
| `bf16_relu2_w2_v2_bench` | `0555` | 185,984 | `798611605b023e18ad7f98c867d4c099e35f24ec1f5dd27ae9f00dd058e49254` | `798611605b023e18ad7f98c867d4c099e35f24ec1f5dd27ae9f00dd058e49254` | `798611605b023e18ad7f98c867d4c099e35f24ec1f5dd27ae9f00dd058e49254` | PASS |
| `bf16_relu2_w2_v2_spec.hpp` | `0644` | 21,236 | `f9a757623fcc6dc893652f47b8b61fcf9723afcd8ec49cebcdc097784d57f820` | `f9a757623fcc6dc893652f47b8b61fcf9723afcd8ec49cebcdc097784d57f820` | `f9a757623fcc6dc893652f47b8b61fcf9723afcd8ec49cebcdc097784d57f820` | PASS |
| `bf16_relu2_w2_v2_gfx1151.hip` | `0644` | 21,596 | `049bcf10ae78f97b0dc28f939d25fd6943c2bc9c827d0771d720972c879aa79b` | `049bcf10ae78f97b0dc28f939d25fd6943c2bc9c827d0771d720972c879aa79b` | `049bcf10ae78f97b0dc28f939d25fd6943c2bc9c827d0771d720972c879aa79b` | PASS |
| `bf16_relu2_w2_v2_bench.hip` | `0644` | 29,138 | `195b1b7d6695740dbf2453a8a027eb2b8b7763016ef8b007e9881dac85bbbeb4` | `195b1b7d6695740dbf2453a8a027eb2b8b7763016ef8b007e9881dac85bbbeb4` | `195b1b7d6695740dbf2453a8a027eb2b8b7763016ef8b007e9881dac85bbbeb4` | PASS |

## 2. Independent ISA, Fatbin, and Embedded ELF Verification

- **`audit_isa.py gfx1151 ./bf16_relu2_w2_v2_bench -v`:** **PASS**
  - Summary: `bf16_relu2_w2_v2_bench gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 17, 'images': 1, 'wmma': 0, 'bpermute': 0, 'bfi': 0}`
  - All 17 kernels confirmed: `wavefront_size=32`, `uses_dynamic_stack=false`, `vgpr_spill_count=0`, `sgpr_spill_count=0`, `private_segment_fixed_size=0`, `LDS=0`, `WMMA=0`, `BPERMUTE=0`, `BFI=0`.
  - Register counts match `audit.log` identically: `flush_kernel` (9V/11S), `build_active<1..4>` (17/23/30/39V, 20S), `dense<1..4, 16>` (27/35/43/51V, 20/25/30/31S), `gated<1..4, 16>` (24/32/40/48V, 29/31/36/40S), `reduce<1..4, 16>` (31V/17S).
- **`.hip_fatbin` vs `.hipfb` (extracted via isolated `/tmp/` copy with two-arg `objcopy`):** **EXACT BYTE-FOR-BYTE MATCH**
  - Size: `94,024` bytes; SHA-256: `2ac642253e99739229e78cd4de791a6bdbc8d8efabdecd912670511d115d5822` (matches `bf16_relu2_w2_v2_bench.hip-hip-amdgcn-amd-amdhsa.hipfb`).
- **Unbundled AMDGCN ELF vs `.out` (extracted via `llvm-objdump --offloading` on `/tmp/` copy):** **EXACT BYTE-FOR-BYTE MATCH**
  - Single bundle (`EM_AMDGPU`, `Flags: 0x4a, gfx1151`), `89,928` bytes; SHA-256: `26609555f8a29a608463464235a2fb1889885572e39ca81d375e1a045ec8fefe` (matches `bf16_relu2_w2_v2_bench-hip-amdgcn-amd-amdhsa-gfx1151.out`).
  - Kernel descriptor binary decode: 17/17 unique kernels (34/34 symbol entries across `.dynsym` + `.symtab`) verified `lds=0`, `priv=0`, `FLOAT_ROUND_MODE_32=0` (RNE), `FLOAT_DENORM_MODE_32=3` (no FTZ), `ENABLE_IEEE_MODE=1`, `ENABLE_WAVEFRONT_SIZE32=1`.
  - Disassembly spot-check: `0` FP64, `0` scratch, `0` `ds_*`, `0` `flat_*`, `0` `s_trap`, `0` non-fused `v_mad_f32`; `28` `global_load_b128 ... slc dlc`, `40` `global_store_b128`, `80` `v_cmp_class_f32 ..., 35` (signed-zero/NaN replay guard), `493` `v_dual_fmac_f32`, `67` `v_fmac_f32`.

## 3. Binary Hygiene, Dynamic Links, and Symbols

- **`strings -a` (host binary and unbundled device ELF):** **PASS**
  - Zero user home paths, zero usernames, zero private IPs, zero URLs, zero credentials/secrets. Only system loader `/lib64/ld-linux-x86-64.so.2` and static glibc CRT debug entry `/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib`.
- **`ldd`:** **PASS**
  - 14 standard system/ROCm libraries only (`libamdhip64.so.7`, `libhsa-runtime64.so.1`, `libdrm_amdgpu.so.1`, `libdrm.so.2`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, `libelf.so.1`, `libnuma.so.1`, `libz.so.1`, `libzstd.so.1`, `linux-vdso.so.1`, `/lib64/ld-linux-x86-64.so.2`).
- **`nm -uC`:** **PASS**
  - Standard HIP memory/launch/event APIs and C/C++ runtime calls only (including `fmaf`). Zero `hipDeviceReset`, zero `hipLaunchCooperativeKernel`, zero socket/network calls, zero file-write APIs (`open`/`fopen`/`creat`/`unlink`/`rename`), zero process/exec/dynamic-load calls (`system`/`popen`/`exec*`/`fork`/`dlopen`).

## 4. Technical Spot-Verification (`LN-REV-MICRO7` Cross-Check)

Direct inspection of `bf16_relu2_w2_v2_bench.hip`, `bf16_relu2_w2_v2_gfx1151.hip`, `bf16_relu2_w2_v2_spec.hpp`, and `LN-REV-MICRO7`'s report confirms all technical findings remain valid against the unchanged source hashes:

- **Peak memory (`--flush-mb 64`):** Verified by independent Python calculation against `device_alloc_bytes` and `host_peak_bytes` (`bf16_relu2_w2_v2_bench.hip:88-117`). Shards execute sequentially (`K=7552` destroys RAII `DeviceBuffers` and `Events` before `K=2432` allocates).
  - `K=7552`: `146.8168 MiB` GPU + `1.6996 MiB` host conservative (`148.1918 MiB` actual simultaneous / `148.5165 MiB` conservative sum, strictly `<= 150 MiB`).
  - `K=2432`: `91.7186 MiB` GPU + `1.6014 MiB` host conservative (`93.0936 MiB` actual simultaneous / `93.3199 MiB` conservative sum).
- **Cold-cache `flush_kernel` + AB/BA alternation:** `timed_cold` (`bf16_relu2_w2_v2_bench.hip:269-287`) invokes `cold_flush_raw` (`flush_kernel` sweeping 64 MiB read+write = 128 MiB cached traffic, 4x 32 MiB MALL, followed by `hipDeviceSynchronize()`) immediately before every timed launch (`dense`, `dense_reduce`, `build_active`, `gated`, `gated_reduce`). Timing loops alternate AB/BA (`dense_first = ((r & 1u) == 0u)`, line 500) across all `opt.reps` repetitions after `opt.warmup` warmups and reject non-positive or non-finite event durations.
- **GPU parity gate (`bf16_relu2_w2_v2_bench.hip:351-455`):** Checks GPU `build_active_kernel` `count` and `list` byte-for-byte (`memcmp`) against `build_active_list_host`, checks GPU `y_dense` vs GPU `y_gated` bit-for-bit (`f32_to_bits`, zero tolerance) across all `T * 5632` elements, checks both against the host Split-K canonical `fmaf` oracle on 32 boundary rows (`0..15` and `5616..5631`), and enforces `build_err == 0`, `err_host == 0`, and `err_timed == 0` (`d_err`) with fail-fast exit code `1`.
- **Red-flag scan (`perf_redflag_scan.py`):** 92 hits across the 3 source files (18 HIGH, 74 CHECK); all confirmed False positive (comments, `-mno-wavefrontsize64`, host FP64 stats) or Justified (benchmark syncs/copies/allocations/logging outside the timed event window, cold error-path `atomicOr`, outer-loop `#pragma unroll 1` keeping VGPRs `<= 51` with zero spills).

## 5. Exact Safe CLI Invocation

```bash
timeout 60 ./bf16_relu2_w2_v2_bench --reps 10 --warmup 2 --flush-mb 64
```
