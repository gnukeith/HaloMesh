# LN-REV-MICRO21: Independent Pre-Deploy Review (Reviewer A)

**Target:** Track 4 Stage-2 `track4_obl_gguf_mxfp4` (`obl_gguf_mxfp4_bench` + fail-closed `obl_gguf_manifest.hpp`)
**Locked directory:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/track4_obl_gguf_mxfp4/`
**Verdict:** `APPROVE`
**Approved CLI command:** `./obl_gguf_mxfp4_bench --reps 10 --warmup 2 --flush-mb 64`

## What this change does

This Stage-2 package adds two independent components for untouched OBLITERATUS NemoChonk-Flash-422B-A24B GGUF weights: a zero-dependency fail-closed GGUF v3 header and manifest validator (`obl_gguf_manifest.hpp`), and a standalone `gfx1151` wave32 WMMA prefill FFN kernel pair and microbenchmark (`obl_gguf_mxfp4_spec.hpp`, `obl_gguf_mxfp4_gfx1151.hip`, `obl_gguf_mxfp4_bench.hip`, `test_obl_gguf_mxfp4.cpp`, prebuilt `obl_gguf_mxfp4_bench`). The fused Arm B path reads untouched 17-byte GGUF split-half `(j, j+16)` MXFP4 blocks directly without offline repacking or an intermediate BF16 weight buffer, produces a packed `tile_nz` zero-tile mask during W1, and skips provably zero K32 blocks in W2 only when all W2 scales are strictly finite (`e < 253`).

## Changes and why

| File | What it does | Why |
|---|---|---|
| `obl_gguf_manifest.hpp` | Parses GGUF v3 headers with checked arithmetic, hard input caps, span overlap/bounds checks, and strict `--no-mtp` filtering | Fails closed on untrusted/malformed shards and enforces the exact 1,348-tensor text + 277-tensor mmproj contract |
| `obl_gguf_mxfp4_spec.hpp` | Defines the 17-byte `GgufMxfp4Block` layout, split-half `(j, j+16)` decode, strict FP32 `tanh`/`relu2`, CPU WMMA oracle, launch validators, and `< 240 MiB` budget constants | Keeps CPU oracle, host tests, and GPU kernels locked to the exact same math and memory bounds |
| `obl_gguf_mxfp4_gfx1151.hip` | Implements Arm A baseline (dequant + BF16 WMMA + relu2) and Arm B fused direct GGUF W1 + zero-tile-skipping W2 on wave32 `gfx1151` | Eliminates intermediate BF16 weight traffic and skips all-zero W2 blocks losslessly |
| `obl_gguf_mxfp4_bench.hip` | Standalone benchmark and bit-exact parity gate (`EXACT`, `SPECIAL_H`, `SPECIAL_Y`, 4 shapes x 7 sparsity modes, 64 MiB cache flush) | Measures cold-prefill speedup and verifies silicon parity (including HW BF16 WMMA FTZ and `sc=0, nib=0x99`) |
| `test_obl_gguf_mxfp4.cpp` | Self-contained CPU test suite covering synthetic valid/hostile GGUF headers, real header verification, exhaustive 256x256 MXFP4 decode, and negative controls | Proves parser, decode math, and skip guards fail closed on known bad inputs |

## Verdict

**APPROVE** for Stage-4 deployment of `obl_gguf_mxfp4_bench` using `./obl_gguf_mxfp4_bench --reps 10 --warmup 2 --flush-mb 64`. Zero blocking correctness, memory-safety, ISA, or security issues were found across the binary, disassembled `gfx1151` code object, disassembled `x86-64` host driver, and fail-closed GGUF parser. One non-blocking Stage-3 performance finding (`load_qs8_aligned_row` lowering to `flat_load` + `s_waitcnt vmcnt(0)` stalls) and three minor Stage-3 manifest hardening nits are documented below for follow-up after baseline silicon timing.

## Blocking

None.

## Should fix (non-blocking, Stage 3 follow-up)

1. **`obl_gguf_mxfp4_gfx1151.hip:135-148`: `load_qs8_aligned_row` casts through `uintptr_t`, causing `flat_load` and synchronous `vmcnt(0)` stalls inside the K-loop prefetch**
   - **Evidence (Level 4, observed in `gfx1151` disassembly):** Casting `const uint8_t*` through `uintptr_t` to `const uint32_t*` drops AMDGPU `addrspace(1)` provenance. In both W1 (`0x89c8..0x8a0c`) and W2 (`0x11700..0x11744`), LLVM emits `flat_load_b64` + `flat_load_b32` (2 of each per kernel) preceded by `s_waitcnt vmcnt(0)` (`0x89d0`, `0x11708`) and followed inside the `off != 0` branch (3 of 4 iterations, `b % 4 != 3`) by `s_waitcnt vmcnt(1) lgkmcnt(1)` and `s_waitcnt vmcnt(0) lgkmcnt(0)`. That drains the `b+1` A/B prefetches before the current iteration's 8 WMMA ops run.
   - **Safety check:** 100% memory-safe and bit-exact (canonical global addresses work identically through flat loads on `gfx1151`, and `v_cmpx_ne_u32_e32 0, v34` masks off `flat_load_b32 offset:8` when `off == 0`). Does not block Stage-2 silicon benchmarking.
   - **Suggested Stage-3 fix:** Keep address calculation in pointer arithmetic (`p - off` via `const uint8_t*` with `addrspace(1)` preserved, or direct unaligned `global_load_b64` as LLVM already generates for `load_qs8_bytes`) and compare measured TFLOPS against this Stage-2 baseline.

## Nits (non-blocking, Stage 3 hardening)

1. **`obl_gguf_manifest.hpp:1040-1053`: Require `split.no`, `split.count`, and `split.tensors.count` on all 6 text shards when `require_shard0_metadata` is enabled.** All 6 real text headers (`heads/0..5`) populate these keys (`split.no=0..5`, `split.count=6`, `split.tensors.count=1348`). Today `validate_obl_text_manifest` checks them only when present (`if (s.has_split_no)`), so stripped split metadata would pass.
2. **`obl_gguf_manifest.hpp:1068-1071, 1122`: Checked `uint32_t` accumulation for `ShardSummary` tensor counts.** Safe for every parser-produced `ShardSummary` (`<= 8,192` tensors per shard), but adding checked bounds prevents wraparound if a caller constructs synthetic `ShardSummary` structs directly in C++.
3. **`obl_gguf_manifest.hpp:905-908`: `require_tensor_alignment = 256` checks data-section-relative `rel_offset % 256 == 0`, not file-absolute `(data_offset + rel_offset) % 256 == 0`.** This matches 256-byte-aligned GPU buffer copies starting at `data_offset` (as documented in `REPORT.md`), but any future direct `mmap` reader expecting 256-byte file alignment would also need `data_offset % 256 == 0`.

---

## Verification Evidence

All shell commands ran strictly pinned to CPU 4 (`taskset -c 4`). No tracked repo files, global configs/skills, or files under `/workspace/HaloMesh-DSpine-study-20261228/` were modified. No `hipcc`, `ssh`, `scp`, `cargo`, GPU execution, or `hw-runs/` access occurred. All `llvm-objdump`, `audit_isa.py`, and test builds ran strictly inside `/tmp/rev-micro21-a`, which was deleted and confirmed absent (`TMP_ABSENT_OK`) before completion.

### 1. Integrity & Permissions (START == END == PINNED)

- Target directory mode: `0555` (`dr-xr-xr-x`).
- `sha256sum -c SHA256SUMS`: `6/6 OK` at START and `6/6 OK` at END, exact match to pinned digests:
  - `obl_gguf_mxfp4_bench` (`0555`, 166,688 B): `b4ae3647bc5aa46b20bf8265b4c3b13bc46f4b3a197ba39517228d1715d98fe0`
  - `obl_gguf_manifest.hpp` (`0444`, 44,450 B): `9855dd96f9c9c14ee71de24d9b8b29092b1f812eef9d70350decbe7bb36866d2`
  - `obl_gguf_mxfp4_spec.hpp` (`0444`, 55,889 B): `cdba18373615c95e21dbcd33e67d85d434d68726f40308f34d171491f87ee7d4`
  - `obl_gguf_mxfp4_gfx1151.hip` (`0444`, 28,716 B): `6f725f5be2eca2305eed97cdf6fc908c89023636ed18303e5b482735b5fa2323`
  - `obl_gguf_mxfp4_bench.hip` (`0444`, 43,044 B): `909ff4ec4325825c190afcfd7e603eca6189b6cc21c1af3f990dc1a32b997eb2`
  - `test_obl_gguf_mxfp4.cpp` (`0444`, 47,409 B): `1fd8c0566546cb709ccf8d0180a917d2543700a574dc8446a72e25403a0828ff`

### 2. Independent `gfx1151` ISA, `.kd` Metadata, and `x86-64` Host Disassembly

- **`audit_isa.py -v gfx1151 /tmp/rev-micro21-a/obl_gguf_mxfp4_bench`:** Exact match to `audit.log`:
  - `6` kernels, `1` image, `wave32`, `24` `v_wmma_f32_16x16x16_bf16`, `0` spills (`vgpr_spill_count=0`, `sgpr_spill_count=0`), `0` scratch (`private_segment_fixed_size=0`, `uses_dynamic_stack=false`), `0` FP64, `0` `ds_bpermute_b32`, `0` `v_bfi_b32`.
  - `dequant_gguf_mxfp4_to_bf16_kernel`: `32 VGPR / 14 SGPR / 0 LDS / 0 WMMA`
  - `bf16_wmma_gemm_kernel`: `90 VGPR / 16 SGPR / 8192 LDS / 8 WMMA` (`16` `v_permlanex16_b32`)
  - `relu2_bf16_act_kernel`: `17 VGPR / 9 SGPR / 0 LDS / 0 WMMA`
  - `gguf_mxfp4_w1_relu2_bf16_tilemask_kernel`: `121 VGPR / 25 SGPR / 9216 LDS / 8 WMMA` (`8` `v_permlanex16_b32`, `1` `s_barrier`, `1` `global_atomic_or_b32`)
  - `gguf_mxfp4_w2_wmma_skip_kernel`: `120 VGPR / 27 SGPR / 9216 LDS / 8 WMMA` (`8` `v_permlanex16_b32`, `1` `s_barrier`)
  - `bench_flush_kernel`: `7 VGPR / 14 SGPR / 1024 LDS / 0 WMMA`
- **AMDHSA `.kd` metadata (all 6 kernels decoded from code object ELF `.rodata`):**
  - Every kernel has `float_mode=0xf0` (`round32=0`, `round16_64=0`, `denorm32=3`, `denorm16_64=3`), `ieee=1`, `dx10=1`, `wgp=1`, `mem_ord=1`, `fwd=1`, `scratch_en=0`, `private=0`, `wave32=1`.
- **Split-half `(j, j+16)` mapping verified in disassembly vs Arm A and `lab/a12-mistral-stock-vs-obl-gguf/REPORT.md`:**
  - `dequant_gguf_mxfp4_to_bf16_kernel` writes low nibbles (`k=0..15`) at `offset:0, 16` (`0x5874..0x587c`) and high nibbles (`k=16..31`) at `offset:32, 48` (`0x5884..0x588c`).
  - W1 (`0x907c..0x9100`, `0x98ac..0x9928`) and W2 (`0x11dbc..0x11e58`, `0x125f8..0x12674`) extract low nibble pairs for `k=0..15` (`half=0` -> `qs[0..7]`, `half=1` -> `qs[8..15]`) and high nibble pairs for `k=16..31`, scaling via `v_pk_add_u16` with `0xc080 + (sc << 7)` and zero-preserving `v_cndmask_b16`. Each `K=16` sub-tile uses 4 `v_permlanex16_b32` exchanges (`8` per `K=32` block, half of `bf16_wmma_gemm_kernel`'s `16`) and duplicates `[k=0..15]` then `[k=16..31]` across lanes `0..15` and `16..31`.
- **17-byte block load bounds & alignment safety verified:**
  - On `G % 4 == 0` (`s19 == 0` in W1, `s13 == 0` in W2), `load_qs8_aligned_row` computes 4-byte-aligned `base = qp & ~3`, `off = qp & 3`, loads `flat_load_b64 base[0..1]`, then executes `v_cmpx_ne_u32_e32 0, off` + `s_cbranch_execz` (`0x86e0..0x86e4`, `0x89dc..0x89e0`, `0x11408..0x1140c`, `0x11714..0x11718`) BEFORE `flat_load_b32 offset:8`. On the last block `b = G - 1`, `qp` sits at `row_end - 16` (`half=0`) or `row_end - 8` (`half=1`), so `off == 0` for all 32 lanes and `base[2]` is never loaded. Exhaustive ASan-guarded CPU simulation (`ADV_LOAD_QS8_ALIGNED_ROW=PASS`) across `G in {4, 8, 12, 48, 224}`, `N=64`, all `(n, b, half)` confirmed zero OOB reads and bit-exact parity.
  - On `G % 4 != 0`, LLVM combines `load_qs8_bytes` into exact 8-byte `global_load_b64 offset:1` (hardware-supported unaligned global load on GFX11, strictly within `[qp, qp+8)`).
- **W2 skip loop `s_barrier` uniformity, `w2_finite=0` NaN guard, and LDS race freedom verified:**
  - `mask_row` pointer `s[17:18] = tile_nz + blockIdx.x * G` and `w2_finite` flag (`s20`) are CTA-uniform SGPRs (`0x11158..0x11194`).
  - When `w2_finite == 0`, both the initial scan (`0x11194`) and per-iteration scan (`0x115f0`) bypass `mask_row` completely so every K32 block executes (preserving Inf/NaN propagation).
  - When `w2_finite != 0`, all 128 threads load the same `mask_row[b]` byte and converge on identical `b`/`have`. If all blocks are zero, all 128 threads bypass the loop (`0x114cc`) cleanly with zero barrier deadlock.
  - Inside the loop, `s_waitcnt lgkmcnt(0)` immediately precedes `s_barrier` (`0x115e8..0x115ec`), and all `ds_load_b128` reads complete (`s_waitcnt lgkmcnt(0)`) before the loop back-edge (`0x12884..0x128a4`).
  - Math proof for skip losslessness: `gguf_scales_all_finite` checks `e < 253` (exact tight bound: `6.0 * 2^(252-127) = 1.5 * 2^127` is max normal finite BF16 `0x7F40`, while `e=253, nib=7` overflows to `+Inf`). Since `H_bf16` from `relu2` has only `+0.0`, positive finite, or `0x7FC0` NaN (never `-0.0`) and `acc` starts at `+0.0f` under RN (`round32=0`), `acc` can never be `-0.0f`, so skipping `(+0.0) * finite_W2` is exact bitwise identity.
- **`x86-64` host `main()` disassembly verified:**
  - `< 240 MiB` (`0xf000000`) cap initialized at `0x1a4d4`; `DevBuf::alloc` (`0x210d1..0x21103`) checks `bytes >= limit || cur > limit - bytes` BEFORE `hipMalloc@plt`. Actual peak allocation is `107.410 MiB` GPU + `11.855 MiB` host = `119.266 MiB` (`119.391 MiB` static-asserted bound).
  - `DevBuffers::~DevBuffers()` (`0x1fcf7`) and `HostBuffers::~HostBuffers()` (`0x1fd04`) run BEFORE `mem.cur == 0` (`leak_ok`) check (`0x1fd09..0x1fd16`).
  - `sticky_err` (`0xf(%rsp)`) is set on every HIP failure including `time_arm()` (`0x22607..0x22698`) and gates final `pass` (`0x1fd84`).
  - `fill_special_gguf_w1_h` emits `sc=0, nib=0x99` (`0x23c67`, `0x23e05`), and `SPECIAL_H` / `SPECIAL_Y` enforce `hp[7] != 0x0000` (`0x1c4e2`) and `sub_ftz_rows_ok(M, rows)` (`0x1c4fc..0x1c50b`, `0x1e74a..0x1e762`).

### 3. Fail-Closed GGUF v3 Manifest Security Audit (`obl_gguf_manifest.hpp`)

- **Audit depth:** Standard/deep code & input-boundary audit on all 3 public API entry points (`parse_and_validate_shard`, `validate_obl_text_manifest`, `validate_obl_mmproj_shard`) and 12 internal helpers (`15/15` reviewed). No network/auth/SQL/shell/file-I/O code exists in the header (pure memory parser; those checklist sections do not apply).
- **Verified controls:**
  - Checked 64-bit arithmetic (`checked_add_u64`, `checked_mul_u64`, `checked_align_up_u64`) throughout dimension multiplication, byte sums, alignment, and span endpoints.
  - Hard hostile-input caps (`kMaxMetadataKvs=16384`, `kMaxTensorsPerShard=8192`, `kMaxKeyBytes=512`, `kMaxTensorNameBytes=256`, `kMaxStringBytes=16 MiB`, `kMaxArrayElems=2M`, `kMaxArrayDepth=4`, `kMaxAlignment=1 MiB`) with `reserve()` bounded by `min(count, remaining_bytes / min_record_size)` (zero untrusted pre-allocation).
  - Nested array DoS resistance: every recursive `skip_gguf_value` call consumes >= 1 byte (>= 8 B for strings, >= 12 B for arrays), bounding total runtime to `O(header_len)` and stack depth to 4. Verified with an adversarial depth-4 `kMaxArrayElems` bomb under Clang ASan+UBSan+LSan (immediate `Error::Truncated`).
  - Identifier hygiene: `is_safe_ident` rejects empty names and bytes `< 0x20` or `0x7F` (NUL/control chars) in keys and tensor names.
  - Duplicate keys, intra-shard duplicate tensors, cross-shard duplicate tensors, out-of-bounds spans, misaligned offsets, and pairwise overlapping spans (proven necessary and sufficient via sorted adjacent sweep since every `t.byte_size >= 2`) all fail closed.
  - Strict `--no-mtp`: rejects `mtp*`, `mtp_`, `.mtp`, `_mtp`, `-mtp`, `nextn`, and `blk.<idx>` for any `idx >= 52` (including leading zeros like `blk.052` and integer-overflow indices) case-insensitively across both keys and tensor names, plus `nemochonk.block_count != 52`.
- **Real read-only headers verified (`heads/0..6`):**
  - `REAL_HEADERS_PASS text_tensors=1348 bf16=506 f32=770 mxfp4=72 file_bytes=248580531456 mmproj_tensors=277 mmproj_bytes=3430539264`.
  - All 6 text headers have `align=32`, `split.no=0..5`, `split.count=6`, `split.tensors.count=1348`, `non_ascii=0`; `heads/0` has `block_count=52`, `context_length=1048576`; `heads/6` (mmproj) has 277 tensors, `align=32`, `non_ascii=0`.

### 4. Host Tests, Sanitizers, Binary Hygiene, and Red-Flag Scans (CPU 4)

- **Host test matrix (`test_obl_gguf_mxfp4.cpp` + `--verify-headers .../obl/heads`):**
  - GCC 16.2.1 `-O2 -std=c++20 -Wall -Wextra -Werror` (default FP, no `-ffp-contract=off`): exit 0, 0 warnings, `HOST_TESTS_PASS failures=0`, `REAL_HEADERS_PASS`.
  - GCC 16.2.1 `-O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`: exit 0, 0 warnings, `HOST_TESTS_PASS failures=0`, `REAL_HEADERS_PASS`.
  - Clang 23.1.8 `-O1 -g` ASan+UBSan+LSan (`detect_leaks=1:halt_on_error=1`, default FP, no `-ffp-contract=off`): exit 0, 0 warnings, 0 sanitizer errors, `HOST_TESTS_PASS failures=0`, `REAL_HEADERS_PASS`.
  - Clang 23.1.8 `-O2 -g` ASan+UBSan+LSan (`detect_leaks=1:halt_on_error=1`, default FP, no `-ffp-contract=off`): exit 0, 0 warnings, 0 sanitizer errors, `HOST_TESTS_PASS failures=0`, `REAL_HEADERS_PASS`.
  - Clang 23.1.8 `-O2 -g` ASan+UBSan+LSan (`-ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee`): exit 0, 0 warnings, 0 sanitizer errors, `HOST_TESTS_PASS failures=0`, `REAL_HEADERS_PASS`.
  - Stdout byte-identical across all 5 builds (`GCC_DEF == GCC_STRICT == CLANG_O1_DEF == CLANG_O2_DEF == CLANG_O2_STRICT`).
  - Independent adversarial probe (`adv_probe.cpp`, Clang `-O2` ASan+UBSan+LSan): `ADV_LOAD_QS8_ALIGNED_ROW=PASS`, `ADV_PROBE_ALL_PASS`.
- **Binary hygiene (`obl_gguf_mxfp4_bench`):**
  - `strings -a` PII/private-path scan: `0` hits on both host binary and extracted `gfx1151` code object (no username, `/home/`, `/tmp/`, private IPs, or personal hostnames; only standard system `/lib64/ld-linux-x86-64.so.2` and glibc CRT debug path).
  - `readelf -d`: `0` `RPATH`/`RUNPATH` entries; `NEEDED`: `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`.
  - `ldd`: all libraries resolve cleanly under `/lib64/`.
- **Red-flag scans:**
  - `perf_redflag_scan.py --files ...`: `97` hits (`16 HIGH`, `81 CHECK`) across 4 files, all verified as **Justified / False positive**:
    - `obl_gguf_mxfp4_bench.hip` (`16 HIGH`, `55 CHECK`): offline poison/upload/readback/teardown `hipMemcpy`/`hipMemset`/`hipDeviceSynchronize`/`hipEventSynchronize` outside timed kernel launches, build-flag comment (`-fno-gpu-flush-denormals-to-zero`, `-mno-wavefrontsize64`), host `double` timing/roofline math, pre-loop `vector::reserve`, CLI stdout/stderr, and `MemTracker::limit`.
    - `obl_gguf_mxfp4_gfx1151.hip` (`0 HIGH`, `4 CHECK`): comment `Zero FP64` (line 22), `#error` forbidding wave64 (line 33), `asm volatile("" : "+v"(out[p]) : : "memory")` preventing slow-decode hoisting (line 219), and once-per-CTA-tile `atomicOr` for `tile_nz` (line 430).
    - `obl_gguf_mxfp4_spec.hpp` (`0 HIGH`, `1 CHECK`): `dequant_weight_bf16_slow` declaration (invoked only on wave-uniform `sc <= 1 || sc >= 253` slow branch and CPU oracle).
    - `test_obl_gguf_mxfp4.cpp` (`0 HIGH`, `22 CHECK`): host test `printf`/`fprintf` and CPU reference oracle/negative controls.
  - `ml_redflag_scan.py --files ...`: `1 CHECK`, `0 HIGH` (`obl_gguf_mxfp4_bench.hip:129`, `size_t limit = 0u;` in `MemTracker`, **False positive**).

## Not Verified (Out of Containment Scope)

- Real `gfx1151` GPU execution, silicon timing (`a_median_ms`, `b_median_ms`, TFLOPS, roofline %), and runtime `hw_wmma_bf16_ftz` observation were forbidden by review containment and remain to be captured by the owner-approved Stage-4 silicon run.

## Cleanup

Deleted `/tmp/rev-micro21-a` completely (`TMP_ABSENT_OK`). Verified `git status --short` has zero modified tracked files and END `sha256sum -c SHA256SUMS` is `6/6 OK` (`START == END == PINNED`).
