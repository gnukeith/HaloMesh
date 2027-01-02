# Stage 4 Pre-Deploy Review Report (Reviewer A, an independent reviewer)

- Artifact: `bf16_relu2_w2_v2_bench` (standalone `gfx1151` BF16 squared-ReLU fixed-trunk `w2` v2 microbenchmark, `LD-DEC5`)
- Scope: Independent Stage 2/3/4 audit of compiled binary, embedded AMDGCN ELF, and source files (`bf16_relu2_w2_v2_spec.hpp`, `bf16_relu2_w2_v2_gfx1151.hip`, `bf16_relu2_w2_v2_bench.hip`)
- Verdict: **BLOCK** (provenance / SHA-256 immutability failure caused by a reviewer audit command rewriting the binary in place; all technical code, ISA, memory, security, math, parity, and benchmark-honesty checks **PASSED** with zero source defects)

---

## Executive Verdict

**VERDICT: BLOCK**

All technical checks on the three unchanged source files, the embedded `gfx1151` AMDGCN ELF (`26609555f8a29a608463464235a2fb1889885572e39ca81d375e1a045ec8fefe`), the `.hip_fatbin` payload (`2ac642253e99739229e78cd4de791a6bdbc8d8efabdecd912670511d115d5822`), the host disassembly, memory bounds, security/PII hygiene, math/signed-zero/NaN replay proof, parity gate, and cold-cache AB/BA benchmark protocol **PASSED with zero code defects**.

However, during this review, an audit command invoked GNU `objcopy --dump-section .hip_fatbin=<tmp> bf16_relu2_w2_v2_bench` with a single filename argument instead of copying the binary to a temp directory first. GNU `objcopy` with one filename argument rewrites its input file in place. That in-place rewrite reordered sections 43 and 44 (`.strtab` and `.shstrtab`) and deduplicated string-table entries (`-88` bytes: `185,984` bytes to `185,896` bytes), changing the on-disk binary SHA-256 from the expected `798611605b023e18ad7f98c867d4c099e35f24ec1f5dd27ae9f00dd058e49254` to `d2c64e5e1841040ba259bd7366a7cc57f92810a742c0f9733efc4f2d3a6bafaa`.

Because the end-of-review binary SHA-256 no longer matches the pinned expected SHA-256 (`798611605b023e18ad7f98c867d4c099e35f24ec1f5dd27ae9f00dd058e49254`) and this reviewer is prohibited from running `hipcc` or modifying artifacts further, this review returns **BLOCK**. No source code edits are needed. To unblock deployment:

1. Re-link `bf16_relu2_w2_v2_bench` cleanly on the dev machine from the unchanged sources (or restore the original `798611605b...` binary if archived).
2. Re-verify start and end SHA-256 plus `audit_isa.py gfx1151 ./bf16_relu2_w2_v2_bench -v` on the restored/rebuilt binary across Reviewers A and B (read-only, never running single-arg `objcopy` directly on the target file) before Stage 5 deploy.

---

## Blocking Findings

### 1. Provenance / End SHA-256 Mismatch on `bf16_relu2_w2_v2_bench` (Reviewer-Induced Incident)
- **Evidence:**
  - Start SHA-256 (`bf16_relu2_w2_v2_bench`, `185,984` bytes): `798611605b023e18ad7f98c867d4c099e35f24ec1f5dd27ae9f00dd058e49254` (exact match to expected digest).
  - End SHA-256 (`bf16_relu2_w2_v2_bench`, `185,896` bytes): `d2c64e5e1841040ba259bd7366a7cc57f92810a742c0f9733efc4f2d3a6bafaa` (MISMATCH).
  - Exact delta verified via `readelf -S --wide`: sections `[0..42]` (`.interp`, `.note.gnu.build-id`, `.rodata`, `.hip_fatbin`, `.text`, `.init`, `.fini`, `.plt`, `.data`, `.bss`, `.debug_*`, `.symtab`) retain identical virtual addresses, file offsets, and byte sizes; GNU BuildID remains `17b69d8a0fb624d17ec20faf794cbd625be343ef`; extracted AMDGCN ELF remains byte-identical to saved `.out` (`26609555f8a29a608463464235a2fb1889885572e39ca81d375e1a045ec8fefe`). Only `.strtab` and `.shstrtab` (sections 43 and 44) were reordered and compacted by 88 bytes when GNU `objcopy --dump-section` rewrote the file in place.
- **Impact:** Breaks start/end SHA-256 immutability and mismatches the pinned digest expected by Reviewer B and Stage 5 deployment.
- **Fix:** Re-link `bf16_relu2_w2_v2_bench` cleanly from the untouched sources (zero source edits required) and confirm the new/restored binary SHA-256 across both independent reviewers before pushing to the target node.

---

## Check 1: SHA-256, Provenance & ISA Audit

### SHA-256 Table (Start vs End)
| File | Expected SHA-256 | Start SHA-256 | End SHA-256 | Status |
|---|---|---|---|---|
| `bf16_relu2_w2_v2_bench` | `798611605b023e18ad7f98c867d4c099e35f24ec1f5dd27ae9f00dd058e49254` | `798611605b023e18ad7f98c867d4c099e35f24ec1f5dd27ae9f00dd058e49254` | `d2c64e5e1841040ba259bd7366a7cc57f92810a742c0f9733efc4f2d3a6bafaa` | **FAIL (Blocking #1)** |
| `bf16_relu2_w2_v2_spec.hpp` | `f9a757623fcc6dc893652f47b8b61fcf9723afcd8ec49cebcdc097784d57f820` | `f9a757623fcc6dc893652f47b8b61fcf9723afcd8ec49cebcdc097784d57f820` | `f9a757623fcc6dc893652f47b8b61fcf9723afcd8ec49cebcdc097784d57f820` | PASS |
| `bf16_relu2_w2_v2_gfx1151.hip` | `049bcf10ae78f97b0dc28f939d25fd6943c2bc9c827d0771d720972c879aa79b` | `049bcf10ae78f97b0dc28f939d25fd6943c2bc9c827d0771d720972c879aa79b` | `049bcf10ae78f97b0dc28f939d25fd6943c2bc9c827d0771d720972c879aa79b` | PASS |
| `bf16_relu2_w2_v2_bench.hip` | `195b1b7d6695740dbf2453a8a027eb2b8b7763016ef8b007e9881dac85bbbeb4` | `195b1b7d6695740dbf2453a8a027eb2b8b7763016ef8b007e9881dac85bbbeb4` | `195b1b7d6695740dbf2453a8a027eb2b8b7763016ef8b007e9881dac85bbbeb4` | PASS |
| Embedded AMDGCN ELF vs `.out` | `26609555f8a29a608463464235a2fb1889885572e39ca81d375e1a045ec8fefe` | Byte-for-byte match (`89,928` B) | Byte-for-byte match (`89,928` B) | PASS |
| `.hip_fatbin` vs `.hipfb` | `2ac642253e99739229e78cd4de791a6bdbc8d8efabdecd912670511d115d5822` | Byte-for-byte match (`94,024` B) | Byte-for-byte match (`94,024` B) | PASS |

### Independent `audit_isa.py` Result
Command run (pinned to CPU 6): `python3 audit_isa.py gfx1151 bf16_relu2_w2_v2_bench -v`
- Result: **PASS** (`{'kernels': 17, 'images': 1, 'wmma': 0, 'bpermute': 0, 'bfi': 0}`, wave32, 0 spills, 0 scratch, 0 LDS, 0 FP64).
- Per-kernel resource summary (all 17 kernels):
  - `flush_kernel`: 9 VGPR, 11 SGPR, 0 LDS, 0 scratch
  - `bf16_relu2_w2_v2_build_active_kernel<1..4>`: 17 / 23 / 30 / 39 VGPR, 20 SGPR, 0 LDS, 0 scratch
  - `bf16_relu2_w2_v2_dense_kernel<1..4, 16>`: 27 / 35 / 43 / 51 VGPR, 20 / 25 / 30 / 31 SGPR, 0 LDS, 0 scratch
  - `bf16_relu2_w2_v2_gated_kernel<1..4, 16>`: 24 / 32 / 40 / 48 VGPR, 29 / 31 / 36 / 40 SGPR, 0 LDS, 0 scratch
  - `bf16_relu2_w2_v2_reduce_kernel<1..4, 16>`: 31 VGPR, 17 SGPR, 0 LDS, 0 scratch

### Direct Hardware Kernel Descriptor & Disassembly Audit
- Decoded all 17 `kernel_descriptor_t` structs directly from `.rodata` of the extracted `gfx1151` ELF (`EM_AMDGPU`, flags `0x4a, gfx1151`, COV6):
  - **17/17 kernels** have `lds=0`, `priv=0`, `FLOAT_ROUND_MODE_32=0` (RNE), `FLOAT_DENORM_MODE_32=3` (no input/output FTZ), `ENABLE_IEEE_MODE=1`, `ENABLE_WAVEFRONT_SIZE32=1`.
- Checked LLVM bitcode (`.bc`) for both device and host: **zero** fast-math IR flags (`fast`, `nnan`, `ninf`, `nsz`, `arcp`, `contract`, `reassoc`, `afn`). Device target features explicitly include `+wavefrontsize32` and `target-cpu=gfx1151`; host target is portable `x86-64` (`+sse,+sse2`).
- Disassembled all 17 kernels with `llvm-objdump -d --mcpu=gfx1151`:
  - **0 forbidden instructions** across all 17 kernels (zero `_f64`, zero `scratch_*`, zero `ds_*`, zero `flat_*`, zero `s_trap`, zero non-fused `v_mad_f32`/`v_mac_f32`, zero `v_rcp_*`/`v_rsq_*`).
  - **Verified 16B vectorized loads (`global_load_b128`):**
    - `dense_kernel<1..4, 16>`: 3 `global_load_b128 ... off slc dlc` instructions per kernel (2 in the paired prefetch `s_clause 0x1` main loop + 1 in the odd-k tail), plus `2*T` `global_store_b128` instructions.
    - `gated_kernel<1..4, 16>`: 4 `global_load_b128 ... off slc dlc` instructions per kernel (2 in the paired prefetch main loop + 1 in the odd-i tail + 1 in the dense replay loop), plus `2*T` `global_store_b128` instructions.
    - `slc dlc` nontemporal streaming hints match `__builtin_nontemporal_load` so weight reads do not displace `x` / `list` working sets.
  - **Verified strict single-rounding IEEE FMA:** `dense_kernel` and `gated_kernel` use strictly `v_dual_fmac_f32` and `v_fmac_f32_e32` with `s_load_b32` scalar `x` in `src0` and lane-local widened BF16 weights in `src1` across both dense and gated paths.
  - **Verified hardware signed-zero/NaN replay check:** All 4 `gated_kernel<1..4, 16>` instantiations emit `8*T` `v_cmp_class_f32_e64 ..., 35` instructions (class mask `35 = 1 + 2 + 32 = sNaN | qNaN | -0.0`) feeding `s_and_saveexec_b32` into the dense replay loop over `[k0, k1)`.
  - **Verified balanced binary tree reduction in ISA:** All 4 `reduce_kernel<1..4, 16>` instantiations emit 16 `global_load_b32` loads and exactly 15 FP32 adds (`5 v_dual_add_f32 + 5 v_add_f32_e32`) in exact balanced tree order `(((p0+p1)+(p2+p3)) + ((p4+p5)+(p6+p7))) + (((p8+p9)+(p10+p11)) + ((p12+p13)+(p14+p15)))`.

---

## Check 2: Memory, Safety & Side-Effect Audit

### Dynamic Links, Symbols & Strings
- **`ldd`:** 14 standard system/ROCm shared libraries only (`libamdhip64.so.7`, `libhsa-runtime64.so.1`, `libdrm_amdgpu.so.1`, `libdrm.so.2`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, `libelf.so.1`, `libnuma.so.1`, `libz.so.1`, `libzstd.so.1`, `linux-vdso.so.1`, `ld-linux-x86-64.so.2`).
- **`nm -uC` and full symbol audit:** Only HIP runtime launch/memory/event APIs (`hipGetDeviceCount`, `hipGetDevicePropertiesR0600`, `hipSetDevice`, `hipMalloc`, `hipFree`, `hipMemcpy`, `hipMemset`, `hipLaunchKernel`, `hipGetLastError`, `hipDeviceSynchronize`, `hipEventCreate`, `hipEventDestroy`, `hipEventRecord`, `hipEventSynchronize`, `hipEventElapsedTime`), standard C/C++ memory/printf/strtol/fmaf/exception helpers.
  - **Zero** sockets/network calls (`socket`, `connect`, `bind`, `listen`, `curl`).
  - **Zero** filesystem writes or exec calls (`open`, `fopen`, `creat`, `unlink`, `rename`, `system`, `popen`, `exec*`, `fork`, `dlopen`).
  - **Zero** `hipDeviceReset` and **zero** `hipLaunchCooperativeKernel`.
  - **Zero** `crtfastmath` / fast-math startup constructors in `.init_array` or `.init`.
- **`strings -a` & debug-string audit (host binary and device ELF):** Zero home paths, zero usernames, zero personal hostnames, zero private LAN/Tailscale IPs, zero URLs/keys/tokens/secrets. (The minimal `.debug_info` section originates solely from glibc's static `atexit.c` CRT stub referencing `/usr/src/debug/glibc-.../stdlib`.)

### Exact Peak Memory Calculation (`--flush-mb 64`)
Shards `K=7552` and `K=2432` execute sequentially (`main` line 732-733); `DeviceBuffers<7552u>` and `Events` destroy and `hipFree`/`hipEventDestroy` every handle before `bench_shard<2432u>` begins.

| Allocation | `K = 7552` Bytes | `K = 7552` MiB | `K = 2432` Bytes | `K = 2432` MiB |
|---|---:|---:|---:|---:|
| GPU `w_col` (`5632 * K * 2`) | 85,065,728 | 81.1250 | 27,394,048 | 26.1250 |
| GPU `force` (`force_word_count(K) * 4`) | 944 | 0.0009 | 304 | 0.0003 |
| GPU `x` (`4 * K * 4`) | 120,832 | 0.1152 | 38,912 | 0.0371 |
| GPU `list` (`K * 4`) | 30,208 | 0.0288 | 9,728 | 0.0093 |
| GPU `count` | 4 | 0.0000 | 4 | 0.0000 |
| GPU `partial` (`16 * 4 * 5632 * 4`) | 1,441,792 | 1.3750 | 1,441,792 | 1.3750 |
| GPU `y_dense` (`4 * 5632 * 4`) | 90,112 | 0.0859 | 90,112 | 0.0859 |
| GPU `y_gated` (`4 * 5632 * 4`) | 90,112 | 0.0859 | 90,112 | 0.0859 |
| GPU `d_err` | 4 | 0.0000 | 4 | 0.0000 |
| GPU `flush` (`64 MiB`) | 67,108,864 | 64.0000 | 67,108,864 | 64.0000 |
| **Total explicit GPU `hipMalloc` (`--flush-mb 64`)** | **153,948,600** | **146.8168** | **96,173,880** | **91.7186** |
| Host simultaneous peak (`upload_weights` slab) | 1,441,792 | 1.3750 | 1,441,792 | 1.3750 |
| Host simultaneous peak (`trial_point`, `reps=10`) | 340,680 | 0.3249 | 237,640 | 0.2266 |
| Host conservative non-overlapping sum (`host_peak_bytes`) | 1,782,192 | 1.6996 | 1,679,152 | 1.6014 |
| **Peak explicit GPU + host (actual simultaneous)** | **155,390,392** | **148.1918** | **97,615,672** | **93.0936** |
| **Peak explicit GPU + host (conservative sum)** | **155,730,792** | **148.5165** | **97,853,032** | **93.3199** |

- Peak `148.517 MiB` (`148.192 MiB` actual) is strictly `<= 300 MiB` (and even at the CLI max `--flush-mb 128`, conservative peak is `212.517 MiB < 300 MiB`), leaving far above the `>= 4.0 GiB` free RAM margin.

### Bounds, Loop Termination & Resource Cleanup
- **Loop bounds & OOB safety:**
  - `valid_shape(N, K)` enforces `1 <= N <= 5632`, `N % 256 == 0`, `1 <= K <= 7552`, `K % 128 == 0`; `valid_splits(K, 16)` enforces `K % 16 == 0` (`len >= 8`).
  - `dense_kernel` and `gated_kernel` check `tile >= row_tiles` (for `N=5632`, `row_tiles=22`, grid X=6, so waves 2 and 3 in block 5 exit cleanly before touching memory).
  - `lower_bound_k_dev` is strictly capped at `16` iterations (`2^16 = 65536 > 7552`), never dereferences `list` when `count == 0`, and keeps `lo <= mid < hi <= count`.
  - `gated_kernel` validates `*count_ptr <= K` before binary search, flagging `kErrList` and returning cleanly on violation.
  - `build_active_kernel` iterates `k0 = 0; k0 < K; k0 += 128`, `j in 0..3`, `lane in 0..31`; since `K % 128 == 0`, every read of `x` and `force_bits` and every write to `list[offset + below]` is strictly in bounds `[0, K - 1]`. `(1u << lane) - 1u` is defined for all `lane in 0..31` (verified lowered to `~((-1u) << lane)`).
  - `reduce_kernel` checks `row >= N` before loading `partial` or storing `y`.
  - Every kernel validates launch geometry, pointer non-null/alignment (`w_col` and `partial` 16B aligned, others 4B aligned), and runtime wave32 (`__builtin_amdgcn_wavefrontsize() == 32`), reporting via `flag_error_dev` only from block `(0,0,0)` thread 0 when `d_err` itself is non-null and 4B aligned.
- **Teardown safety:** `DeviceBuffers<K>::alloc()` calls `release()` on partial allocation failure; `~DeviceBuffers()` and `~Events()` unconditionally release all 10 GPU allocations and both HIP events on every normal or early-return exit path. Verified in host disassembly (`DeviceBuffers<7552u>::release()` and `DeviceBuffers<2432u>::release()` both call `hipFree@plt` and are invoked on normal and unwind paths).

---

## Check 3: Math, Signed-Zero/NaN & Benchmark Honesty Audit

### Lossless Transpose & Fixed-Trunk Model Byte Math
- `transpose_bf16` / `pack_w_col` (`bf16_relu2_w2_v2_spec.hpp:208-237`) copy raw `uint16_t` BF16 bits verbatim from `W[r, k]` to `W_col[k, r]` with zero format conversion or re-quantization.
- Model fixed-trunk W2 byte totals verified by independent Python calculation:
  - Dense shards (4 layers x 3 ranks: `K = {7552, 7552, 7424}`): `1,015,021,568 B`
  - Shared-expert shards (36 layers x 3 ranks: `K = {2432, 2432, 2304}`): `2,906,652,672 B`
  - Total fixed-trunk W2: `3,921,674,240 B` (`3.921674 GB` / `3.652344 GiB`).

### Split-K Reduction Order & Signed-Zero / NaN Replay Proof
- Both `dense_kernel` and `gated_kernel` accumulate split `s in [0, 16)` in ascending `k` order over `[s*K/16, (s+1)*K/16)` from `+0.0f` using strict single-rounding IEEE FMA (`__fmaf_rn`), and both feed the identical `bf16_relu2_w2_v2_reduce_kernel` balanced tree reduction.
- **Inductive proof of exact bit-equality under dense replay:**
  - A neuron `k` is omitted from `list` only if `force_bits[k] == 0` (every BF16 weight in column `k` is finite) AND `f32_to_bits(x[t*K + k]) == 0x00000000u` (`+0.0f`) for all `t in [0, T)`. Negative zero `-0.0f` (`0x80000000u`) is treated as active.
  - On a skipped neuron, `w` is finite and `x = +0.0f`, so the exact product is `+0.0` (if `sign(w) == 0`) or `-0.0` (if `sign(w) == 1`). Under IEEE RNE (`rm32=0`, `dm32=3`):
    - If `acc` is finite non-zero or infinite, `fma(w, +0.0f, acc)` preserves `acc` bit-for-bit.
    - If `acc` is `+0.0`, `fma(w, +0.0f, +0.0)` is `+0.0` regardless of `sign(w)`.
    - If `acc` is `-0.0`, `fma(w, +0.0f, -0.0)` becomes `+0.0` for positive-sign `w` and stays `-0.0` for negative-sign `w`.
    - If `acc` is `NaN`, `fma(w, +0.0f, acc)` stays `NaN` (possibly altering payload).
  - For any subsequent active term `(w, x)` applied to a pair `(acc_g = -0.0, acc_d = +0.0)`:
    - Non-zero exact product `p = w * x` (including subnormal/underflowing `p != 0`), `+0.0` product, or `+-Inf` product produces identical IEEE bits on both `-0.0` and `+0.0` (re-converging).
    - `-0.0` product keeps `(acc_g = -0.0, acc_d = +0.0)`.
    - `NaN` product moves both to `NaN`, and `NaN` is absorbing for all remaining steps.
    - Exact cancellation `a + (-a)` in RNE always yields `+0.0`, never `-0.0`.
  - Therefore, at the end of split `s`, if `acc_g` is neither `-0.0` nor `NaN`, then `bits(acc_g) == bits(acc_d)` holds unconditionally. If ANY of a lane's `8*T` accumulators is `-0.0` or `NaN` (checked in hardware via `v_cmp_class_f32_e64 ..., 35`), the lane zeroes `acc` and replays `[k0, k1)` densely in ascending `k` order with the exact same FMA sequence as `dense_kernel`.
- **Parity Gate Honesty (`bf16_relu2_w2_v2_bench.hip`):**
  - Verifies GPU `build_active_kernel` `count` and `list` byte-for-byte (`memcmp`) against `build_active_list_host`.
  - Verifies GPU `y_dense` vs GPU `y_gated` bit-for-bit (`f32_to_bits`, zero tolerance) across all `T * 5632` outputs at every sweep point.
  - Verifies both GPU `y_dense` and GPU `y_gated` bit-for-bit against the CPU Split-K canonical oracle (`oracle_subset_diffs`, verified calling strict IEEE `fmaf@plt` in host disassembly) on 32 boundary rows (`0..15` and `5616..5631`, spanning tile 0 and partial-block tile 21).
  - Reads back and enforces `build_err == 0`, `err_host == 0`, and `err_timed == 0` (`d_err`), failing fast with exit code `1` on any mismatch or device error.

### Cold-Cache Flush, AB/BA Alternation & Wall-Time Estimate
- **Cache flush & stream order:** `timed_cold` runs `cold_flush_raw` (64 MiB read+write `flush_kernel` = 128 MiB cached traffic, 4x the 32 MiB MALL + `hipDeviceSynchronize()`) immediately before EVERY timed kernel launch (`dense`, `dense_reduce`, `build_active`, `gated`, `gated_reduce`), then records `hipEventRecord(start, nullptr)` -> kernel on default stream -> `hipEventRecord(stop, nullptr)` -> `hipEventSynchronize(stop)` -> `hipEventElapsedTime`, rejecting non-positive or non-finite timings. Flushing between `build_active`/`gated`/`reduce` is conservative (penalizes gated with 3 cold launches vs dense's 2) and all component medians plus total medians/means are printed transparently.
- **AB/BA alternation:** `dense_first = ((r & 1u) == 0u)` alternates AB/BA across all `opt.reps` repetitions (5 AB + 5 BA at default `--reps 10`) after `opt.warmup` (default 2) full warmups per point.
- **Wall-time estimate (default `--reps 10 --warmup 2 --flush-mb 64`):**
  - 48 points (`2 K * 2 T * 4 s * 3 rho`) x 65 flushes/point (`5 parity + 10 warmup + 50 timed`) = `3,120` 64 MiB flushes.
  - At 150 to 220 GB/s effective DRAM bandwidth: flushes `1.90 to 2.79 s` + worst-case dense-equivalent kernel reads `0.32 to 0.47 s` + host oracle/upload/HIP init `~1.5 s` = **`~3.7 to 5.0 s`** total wall time (well under `< 60 s`).

---

## Red-Flag Scan Dispositions

- **`performance/scripts/perf_redflag_scan.py`** on all 3 source files: `92` hits (`18 HIGH`, `74 CHECK`), all dispositioned:
  - `2 HIGH DEBUG_BUILD` (`bench.hip:12`, `gfx1151.hip:21`): **False positive** (matched build flags inside `//` comments; compiled binary verified `-O3 -DNDEBUG`).
  - `3 HIGH HOST_SYNC` (`bench.hip:254, 265, 278`): **Justified** (standalone cold-cache microbenchmark requires post-flush and post-event synchronization outside the timed kernel window).
  - `13 HIGH BLOCKING_COPY` (`bench.hip:232..575`): **Justified** (one-time upload, parity readback, and post-timing `d_err` readback; zero copies inside the timed event window).
  - `3 CHECK WAVE64` (`bench.hip:14`, `gfx1151.hip:23, 37`): **False positive** (matched `-mno-wavefrontsize64`, which enforces wave32; verified 17/17 wave32 in ELF).
  - `1 CHECK ATOMIC_OR_VOLATILE` (`gfx1151.hip:51`): **Justified** (cold error-only path executed solely by block `(0,0,0)` thread 0 on invalid launch/args).
  - `4 CHECK UNROLL_OFF` (`gfx1151.hip:173, 259, 285, 325`): **Justified** (outer loops intentionally keep VGPRs `<= 51` with zero spills while inner loops and 2x `uint4` prefetching are unrolled).
  - `20 CHECK ALLOC_IN_PATH` (`bench.hip:145..189`): **Justified** (once-per-shard RAII `hipMalloc`/`hipFree` outside timing loops).
  - `30 CHECK FP64_IN_KERNEL` (`bench.hip:68..648`): **False positive** (host-side C++ statistics/RNG only; device ELF verified 0 `_f64` instructions).
  - `16 CHECK LOGGING_IN_PATH` (`bench.hip:47..737`): **Justified** (host CLI/summary output outside timing loops; zero device printing).
- **`integrity/scripts/ml_redflag_scan.py`** on all 3 source files: `2` hits (`0 HIGH`, `2 CHECK`):
  - `CHECK SEED` (`bench.hip:71`): **Justified** (deterministic fixture seed `187u` matching `LA-DEC5` for reproducible dense vs gated comparison).
  - `CHECK NAN_MASK` (`bench.hip:282`): **False positive** (fail-fast guard rejecting NaN/non-positive timer values rather than masking them).

---

## Non-Blocking Notes (Future Integration)

1. **GPU-side adversarial signed-zero/NaN/force-mask test:** The benchmark sweep uses finite normal weights (`force=0`) and non-negative finite activations. While the compiled `gfx1151` ISA implements `v_cmp_class_f32(..., 35)` dense replay and `test_bf16_relu2_w2_v2.cpp` verifies those edge cases on the host spec, add a dedicated GPU-side adversarial parity test (`-0.0`, `NaN`, `Inf` weights with `force_bits`) before integrating these kernels into `libhalomesh_kernels.so`.
2. **`flush_kernel` sink write:** `if (acc == 0xDEADBEEFu) buf[0] = acc;` is strictly in bounds (`flush_u32 >= 1` whenever launched) and touches only an unused flush buffer, though an atomic or thread-indexed sink would avoid even a theoretical benign race.
3. **CLI `--reps` cap:** The parser allows up to `--reps 4096`, which would run `~10 min` of 64 MiB flushes. Always pass explicit `--reps 10 --warmup 2 --flush-mb 64`.

---

## Exact Safe CLI Invocation (Once Binary Is Re-Linked & Re-Verified)

Do NOT execute the current drifted binary (`d2c64e5e...`). After cleanly re-linking `bf16_relu2_w2_v2_bench` from the unchanged sources and confirming start/end SHA-256 parity across Reviewers A and B, run on the target `gfx1151` compute node:

```bash
timeout 60 ./bf16_relu2_w2_v2_bench --reps 10 --warmup 2 --flush-mb 64
```

Expected runtime: ~4 to 6 s (`< 60 s` hard timeout). Expected peak memory: `148.5 MiB` GPU + host (`<= 300 MiB`). Expected exit code: `0` with `SWEEP_END parity=PASS`.
