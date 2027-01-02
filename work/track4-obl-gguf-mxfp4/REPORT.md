# Track 4 OBLITERATUS GGUF Stage-2 (`LH-DEC32`) Report

Built the two host-verified Stage-2 pieces for untouched `OBLITERATUS/NemoChonk-Flash-422B-A24B-OBLITERATED-GGUF` weights (`G`): a zero-dependency fail-closed GGUF v3 header/manifest validator (`obl_gguf_manifest.hpp`), and a native direct split-half `(j, j+16)` 17-byte GGUF MXFP4 WMMA `gfx1151` kernel + microbenchmark (`obl_gguf_mxfp4_spec.hpp`, `obl_gguf_mxfp4_gfx1151.hip`, `obl_gguf_mxfp4_bench.hip`).

No weights were modified, repacked, or re-quantized. No `hipcc`, `ssh`, `scp`, `cargo`, GPU run, or `hw-runs/` access occurred. Every shell command ran pinned to CPU 8 (`taskset -c 8`).

## Deliverables

1. `obl_gguf_manifest.hpp`: Pure C++20 fail-closed GGUF v3 header parser and admission contract validator (zero external deps, zero exceptions, overflow-safe `Cursor` and checked arithmetic, unaligned-safe LE reads via `memcpy`, hard hostile-input caps with zero pre-allocation from untrusted counts).
   - Wire constants verified directly from `llama.cpp` `gguf-py/gguf/constants.py`: `GGUF_MAGIC=0x46554747`, `GGUF_VERSION=3`, default alignment `32`, `F32=0` `(1,4)`, `BF16=30` `(1,2)`, `MXFP4=39` `(32,17)`.
   - Enforces the exact OBLITERATUS GGUF inventory from `lab/a12`: 6 text shards totaling 1,348 tensors (506 BF16 = 32,500,875,264 B, 770 F32 = 439,603,532 B, 72 MXFP4 = 215,620,780,032 B: 36 W1 `[1536, 7168, 512]` + 36 W2 `[7168, 1536, 512]` = 2,994,733,056 B each; payload 248,561,258,828 B; optional pinned file total 248,580,531,456 B) and mmproj totaling 277 tensors (212 BF16 = 3,358,064,640 B, 65 F32 = 72,456,192 B, 0 MXFP4; payload 3,430,520,832 B; optional pinned file total 3,430,539,264 B).
   - Fails closed on any `mtp_*`, `.mtp`, `_mtp`, `-mtp`, leading `mtp`, `nextn`, or `blk.<>=52>` metadata key or tensor name (case-insensitive), `nemochonk.block_count != 52`, duplicate keys or tensors (intra- and cross-shard), overlapping or out-of-bounds spans, unsupported `ggml_type`, bad `general.alignment`, invalid `BOOL` values (`>1`), control/NUL bytes in names, and optional strict 256-byte TP=3 tensor offset alignment (`ParseOptions::require_tensor_alignment = 256`).
2. `obl_gguf_mxfp4_spec.hpp`: Untouched 17-byte `GgufMxfp4Block { uint8_t e; uint8_t qs[16]; }` spec, split-half `(j, j+16)` helpers, canonical fast/slow E2M1+UE8M0 decode, deterministic strict-FP32 `tanh`/`relu2` to BF16 RNE, CPU WMMA oracle, `gguf_has_nan_scale` (`e == 255`) and `gguf_scales_all_finite` (`e < 253`) guards, `sub_ftz_rows_ok(M, rows)`, word-rounded `tile_nz_word_bytes`, `parse_u32_strict`, and static-asserted `< 240 MiB` memory budget (`107.410 MiB` GPU + `11.980 MiB` host = `119.391 MiB` bound).
3. `obl_gguf_mxfp4_gfx1151.hip`: Wave32-only `gfx1151` kernels (9,216 B LDS/CTA, zero FP64, zero scratch/spills by design pending `hipcc` ISA audit).
   - Arm A baseline: `dequant_gguf_mxfp4_to_bf16_kernel` -> `bf16_wmma_gemm_kernel` -> `relu2_bf16_act_kernel` -> `dequant_gguf_mxfp4_to_bf16_kernel` -> `bf16_wmma_gemm_kernel`.
   - Arm B fused direct GGUF: `gguf_mxfp4_w1_relu2_bf16_tilemask_kernel` + `gguf_mxfp4_w2_wmma_skip_kernel` (zero intermediate BF16 weight buffer, zero offline repacking, `w2_finite=0` disables zero-tile skip to preserve Inf/NaN parity).
   - Split-half `(j, j+16)` advantage on WMMA: `half=0` loads `qs[0..7]` (`lo = k=0..7`, `hi = k=16..23`) and `half=1` loads `qs[8..15]` (`lo = k=8..15`, `hi = k=24..31`). Each `K=16` sub-tile uses 4 `v_permlanex16` exchanges (8 total per `K=32` block, half of Safetensors interleaved's 16) with zero even/odd de-interleaving.
   - Because 17-byte blocks have arbitrary byte alignment, `load_qs8_aligned_row` uses aligned 32-bit funnel-shift loads when `G % 4 == 0` (true for routed W1 `G=48` and W2 `G=224`: proven strictly in-bounds within `[row_start, row_end)`), and falls back to `load_qs8_bytes` for non-multiple-of-4 `G`.
4. `obl_gguf_mxfp4_bench.hip`: Standalone cold-prefill routed expert benchmark (`Kin=1536, Nmid=7168, Nout=1536`, `M=64, 128, 160, 256`, 7 sparsity modes, `--reps`/`--warmup`/`--flush-mb` strict CLI parser, pre-alloc `MemTracker`, inner `{ ... }` scope with `leak_ok`, `sticky_err`, poison checks, median+mean+min+max reporting).
5. `test_obl_gguf_mxfp4.cpp`: Self-contained host test suite covering synthetic valid + hostile/malformed/overflow/MTP-injected GGUF v3 buffers, all 13 GGUF value types, exhaustive `256 x 256` MXFP4 decode, asymmetric split-half `(j, j+16)` vs naive Safetensors `(2j, 2j+1)` negative control, `EXACT` (including `G%4!=0` at `M=17, K=32`), `SPECIAL_H` (`sc=0, nib=0x99` slow `0x8020 -> 0x0000` vs fast `0x7F807F80 -> 0x4380`), `sub_ftz_rows_ok`, `SPECIAL_Y` NaN/Inf guard + ignore-guard negative control, `Struct75` skip parity + corrupted mask negative control, fragment duplication check, launch validators (incl. 4-byte rounded mask at `Nmid=7232`), `parse_u32_strict`, and budget bounds. Optional `--verify-headers <dir>` validates the 7 real read-only GGUF headers.

## Key Real-Header Note

Read-only inspection of the 7 real OBLITERATUS GGUF headers (`heads/0..6`) confirmed:
- Raw tensor offsets in the GGUF header are data-section-relative (starting at 0), and `general.alignment` is absent (default 32).
- Shards 0..3 and mmproj have 256-byte-aligned tensor offsets, while shards 4 and 5 are 32-byte aligned (361 and 725 tensors not 256-byte aligned in the raw file). That matches `lab/a41`'s note that TP=3 GPU shard copies require separate 256-byte alignment padding.
- All 7 headers pass `obl_gguf_manifest.hpp` with exact pinned file totals (`248,580,531,456 B` text + `3,430,539,264 B` mmproj) and zero `mtp`/`blk.52`/`nextn` keys or tensor names.

## Verification (CPU 8 Only)

- **GCC 16 `-O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`:**
  - Default synthetic suite: exit 0, 0 warnings, `HOST_TESTS_PASS failures=0`.
  - Real read-only headers (`--verify-headers`): exit 0, `REAL_HEADERS_PASS text_tensors=1348 bf16=506 f32=770 mxfp4=72 file_bytes=248580531456 mmproj_tensors=277 mmproj_bytes=3430539264`.
- **Clang 23 `-O1 -g` and `-O2` ASan+UBSan+LSan (`-fsanitize=address,undefined -fno-sanitize-recover=all -fdenormal-fp-math=ieee`):**
  - Both exit 0, 0 warnings, 0 sanitizer errors, stdout byte-identical to GCC (`STDOUT_MATCH_GCC_CLANG_O1=OK`, `STDOUT_MATCH_GCC_CLANG_O2=OK`).
  - Real headers under Clang `-O2` ASan+UBSan+LSan: exit 0, `REAL_HEADERS_PASS`.
  - Key printed checks:
    - `CAL_SPECIAL_NEG sc99_slow_w=0x8020 fast_w=0x7f807f80 slow_h=0x0000 fast_h=0x4380 fast_bad_rows=64/64 neg_sc0_bad=0`
    - `SIZE_BUDGET gpu_bound_mib=107.410 host_bound_mib=11.980 total_bound_mib=119.391 cap_mib=240.000`
- **Host-stub syntax check (`clang++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math` with fake `<hip/hip_runtime.h>`):**
  - `obl_gguf_mxfp4_gfx1151.hip` (via wrapper): exit 0, 0 warnings.
  - `obl_gguf_mxfp4_bench.hip`: exit 0, 0 warnings.
  - Mock-HIP bench execution: `--reps 0` exits 2; `--reps 1 --warmup 0 --flush-mb 64` exits 1 (expected because no-op kernels leave poison buffers intact), 44 output lines, `tracked_peak_mib=119.266 tracked_cur_b=0 cap_mib=240.000 leak_ok=1 sticky_err=0`.
  - Device-body typecheck (temp copy with `__HIP_DEVICE_COMPILE__=1`, `-Wno-psabi`, mocked WMMA/`permlanex16`/barrier intrinsics, `"+v" -> "+r"` constraint swap): `DEVICE_BODY_TYPECHECK=OK` (0 errors, 0 warnings).
  - Note: GCC rejects `#pragma unroll` inside `dequant_gguf_mxfp4_to_bf16_kernel` under `-Werror=unknown-pragmas`; Clang/HIP accepts it cleanly.
- **Mutation checks (6/6 killed in temp copies):**
  - `A_safetensors_interleave`: killed (`rc=1`, `split-half LUT idx fast == slow`).
  - `B_disable_mtp_filter`: killed (`rc=1`, `blk.520 rejected because block index >= 52`).
  - `C_sub_ftz_always_true`: killed (`rc=1`, `sub_ftz_rows_ok rejects partial mixed rows`).
  - `D_unrounded_mask_bytes`: killed (`rc=139`, unrounded word size underflowed test buffer).
  - `E_w1_fast_only_sc99`: killed (`rc=1`, `SPECIAL_H sc=0 nib=0x99 slow == 0x0000`).
  - `F_disable_overlap_check`: killed (`rc=1`, `EXPECT overlapping_tensor got ok () for overlapping spans`).

## Scanner Triage

- **`perf_redflag_scan.py --files ...` (97 hits: 16 HIGH, 81 CHECK across 4 files):**
  - `obl_gguf_mxfp4_bench.hip` (16 HIGH: 11 `BLOCKING_COPY` [`hipMemcpy`/`hipMemset`], 4 `HOST_SYNC` [`hipDeviceSynchronize`/`hipEventSynchronize`], 1 `DEBUG_BUILD` [comment `-fno-gpu-flush-denormals-to-zero`]; CHECK: 2 `ALLOC_IN_PATH`, 2 `BARRIER_ADDED`, 33 `FP64_IN_KERNEL`, 16 `LOGGING_IN_PATH`, 1 `SUBSET`, 1 `WAVE64`): **Justified / False positive**. Syncs and copies sit in offline test/poison/teardown/event-timing harness code outside timed kernel launches; `DEBUG_BUILD` and `WAVE64` match comments documenting build flags; `FP64_IN_KERNEL` matches host-side `double` timing/roofline calculations; `ALLOC_IN_PATH` is pre-loop `reserve(args.reps)` in the bench driver; `LOGGING_IN_PATH` is bench CLI stdout/stderr; `SUBSET` is `MemTracker::limit`.
  - `obl_gguf_mxfp4_gfx1151.hip` (4 CHECK, 0 HIGH): `FP64_IN_KERNEL` line 22 is a comment (`Zero FP64`); `WAVE64` line 33 is the `#error` guard forbidding wave64; `ATOMIC_OR_VOLATILE` line 219 is `asm volatile("" : "+v"(out[p]) : : "memory")` preventing slow-decode hoisting in `decode_gguf_half_slow`; line 430 is the once-per-64x64-tile `atomicOr` writing the `tile_nz` nibble. All **Justified / False positive**.
  - `obl_gguf_mxfp4_spec.hpp` (1 CHECK): `SLOW_IMPL_SELECTED` matches `dequant_weight_bf16_slow` declaration (used only on `sc <= 1 || sc >= 253` wave branch and CPU oracle). **Justified**.
  - `test_obl_gguf_mxfp4.cpp` (22 CHECK): 16 `LOGGING_IN_PATH` (test output) and 6 `SLOW_IMPL_SELECTED` (host oracle and negative control). **False positive / Justified**.
- **`ml_redflag_scan.py --files ...` (1 CHECK, 0 HIGH):** `size_t limit = 0u;` in `MemTracker` (`obl_gguf_mxfp4_bench.hip:129`). **False positive** (memory cap field, not data subsetting).
- **`find_litter.py` (1 candidate):** `obl_gguf_mxfp4_spec.hpp:1034-1041` (`commented-out-code`). **False positive** (documentation comment listing `SPECIAL_H` forced rows `n=0..9`).

## Not Verified / Next Steps

- No `hipcc` / ROCm Clang `gfx1151` codegen compile, ISA audit (VGPR/SGPR/LDS/WMMA/spill/scratch/FP64), or real GPU timing/parity run was performed in this task (forbidden by containment).
- Full `M=64..256` routed expert silicon benchmark (`obl_gguf_mxfp4_bench`), actual `hw_wmma_bf16_ftz` observation, and measured speedup vs Arm A / roofline remain pending the dev `hipcc` + ISA audit gate and owner-approved `framework-3` run.
- Before deploying any loader built on `obl_gguf_manifest.hpp` against real GGUF shards on disk, verify full-file SHA-256 digests and pad TP=3 GPU shard copies to 256-byte alignment (shards 4 and 5 are 32-byte aligned on disk).
