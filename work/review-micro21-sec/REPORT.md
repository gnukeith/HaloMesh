# LDU-REV-MICRO21: Track 4 Stage-2 `track4_obl_gguf_mxfp4` Reviewer B

## Verdict: APPROVE

`APPROVE` for the reviewed CLI command:

```bash
./obl_gguf_mxfp4_bench --reps 10 --warmup 2 --flush-mb 64
```

No blocking defect in the kernel, launch validators, budget/leak harness, CLI parser, or host parity suite. Two fail-closed **should-fix** gaps exist in `obl_gguf_manifest.hpp` (MTP `blk.<>=52>` trailing-delimiter bypass and split/shard-0 metadata placement not actually enforced). Both are trivial fixes and neither touches the bench binary (it does not include `obl_gguf_manifest.hpp`).

Containment: every shell command ran under `taskset -c 10`; no `hipcc`/`ssh`/`scp`/`cargo`/GPU run; `/tmp/rev-micro21-sec` copy used for all builds/ISA work and deleted at the end (`TMP_ABSENT_OK`).

## 1. Hash, mode, inventory

START hashes and END hashes both match `SHA256SUMS` (6/6 OK):

| file | mode | sha256 |
|---|---|---|
| `obl_gguf_mxfp4_bench` | 0555 | `b4ae3647...d98fe0` OK |
| `obl_gguf_manifest.hpp` | 0444 | `9855dd96...866d2` OK |
| `obl_gguf_mxfp4_spec.hpp` | 0444 | `cdba1837...7ee7d4` OK |
| `obl_gguf_mxfp4_gfx1151.hip` | 0444 | `6f725f5b...5fa2323` OK |
| `obl_gguf_mxfp4_bench.hip` | 0444 | `909ff4ec...7eb2` OK |
| `test_obl_gguf_mxfp4.cpp` | 0444 | `1fd8c056...a0828ff` OK |

START == END == pinned; target directory still read-only.

## 2. ISA audit (ROCm 23.1.8 LLVM, `/tmp` copy)

`PATH=/usr/lib64/rocm/llvm/bin:$PATH python3 audit_isa.py -v gfx1151 obl_gguf_mxfp4_bench` exit 0; output is byte-identical to `audit.log` except the binary path prefix:

```
VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL
32 14 0 0 0 0 dequant_gguf_mxfp4_to_bf16_kernel
90 16 8192 8 0 0 bf16_wmma_gemm_kernel
17 9 0 0 0 0 relu2_bf16_act_kernel
121 25 9216 8 0 0 gguf_mxfp4_w1_relu2_bf16_tilemask_kernel
120 27 9216 8 0 0 gguf_mxfp4_w2_wmma_skip_kernel
7 14 1024 0 0 0 bench_flush_kernel
obl_gguf_mxfp4_bench gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 6, 'images': 1, 'wmma': 24, 'bpermute': 0, 'bfi': 0}
```

`.kd` extraction (`llvm-objdump --offloading`) gives one `hipv4-amdgcn-amd-amdhsa--gfx1151` bundle. `llvm-readelf -n`: all 6 `.wavefront_size: 32`, `vgpr/sgpr_spill_count: 0`, `private_segment_fixed_size: 0`, `uses_dynamic_stack: false`. `llvm-objdump -d --mcpu=gfx1151`: 24 `v_wmma_f32_16x16x16_bf16` = 8 per WMMA kernel; 0 `*_f64`, 0 `scratch_*`, 0 `ds_bpermute`, 0 `v_bfi`. 32 `v_permlanex16_b32` total: 8 in fused W1 (4 per K16), 8 in fused W2, 16 in bf16 GEMM. 1 static `s_barrier` each in bf16/W1/W2 (`0x5D0C`, `0x896C`, `0x115EC`).

**Split-half `(j, j+16)`:** `decode_gguf_half_fast/slow` gives `khalf0 = lo nibbles k=0..15`, `khalf1 = hi nibbles k=16..31`; `exchange_gguf_b_frag` puts own half in words 0..3 and `lane^16` half in words 4..7 for `half=0`, reversed for `half=1`. That matches `assemble_gguf_b_frag` and `wmma_wave_step_ref` (A/B duplicated across lane halves). W1 LUT uses `e2m1_pair_bf16_bits` with `(b0_lo | b1_lo<<4)` / `(b0_hi | b1_hi<<4)`; exhaustive 256x256 host check and per-kernel parity disagree only on `sc={0,1,253..255}` fast path as intended. `s_lut` is initialized before the first barrier and read after it; W2 has the same init-then-barrier order.

**17-byte aligned funnel shift, OOB proof:** for `G%4==0`, `p = row_base + b*17 + 1 + half*8`, load offset `off = p & 3 = (b+1) & 3`; row base is 4-aligned (`blocks` is 16-aligned per `dequant/w1/w2` validators, and `G*17` is divisible by 4). Disasm uses `v_add p,1; and -4; flat_load_b64 base; [off!=0] flat_load_b32 base+8; v_alignbit`, which is exactly `(w0>>sh)|(w1<<rsh)` / `(w1>>sh)|(w2<<rsh)`. Overread past `qs8` is `4-off` bytes, max 3, and only when `off!=0`. For `G%4==0`, `b=G-1` has `off=(G-1+1)&3=0`, so the last block loads exactly the 8 `qs` bytes with no `base+8` load. Max overread 3 happens at `b=G-4` (or `b=0`, etc.), always with a following 17B block. Non-4-multiple `G` takes the compiled `global_load_b64 [p], offset:1` fallback (byte path), in-bounds by construction.

**Barriers:** bf16/W1 loops run uniform `G` iterations. W2 `while (have)` uses `mask_row[blockIdx.x]`, `w2_finite`, `G`, and `b` only from block-uniform values/addresses; scan disasm shows uniform scalar/vector identical-address `global_load_u8` and branch; all waves take identical iteration count, so the single in-loop `s_barrier` is uniform. Double buffer slot flip (`slot ^= 1`) has one barrier per iteration, so slot reuse happens two iterations apart after a barrier.

**W2 NaN/Inf guard:** host sets `w2_finite = gguf_scales_all_finite(blocks, N*G)` (`e<253` for all W2 blocks). Kernel skips only when `w2_finite!=0`; `phase_special_y` uses `N=(64|1536)` with W2 scales 253/254/255 in `b_last` and `H` last 32 columns forced zero (`n=Nmid-32..Nmid-1` nibbles `0xFF`, all-negative dot). `guard_block_zero` requires `tile_nz[bx*G+G-1]==0`, `guard_nan_bad==0` requires Y columns 16..63 NaN (`0*Inf/NaN`), and `w2_finite=0` keeps every block executed. Negative-control path in host test proves `ignore_guard` drops those NaNs.

## 3. Host harness and disassembly

- `objdump -d` `main` (0x1a230): `movq $0xf000000` (240 MiB) stored to tracker limit before any `HostBuf/DevBuf::alloc` calls (`0x1a58f` onward). Budget static: GPU `107.410`, host `11.980`, total `119.391 MiB`; tracked peak was `119.266 MiB` in author mock run.
- Destructors `DevBuffers::~DevBuffers` (`0x1fcf7`) and `HostBuffers::~HostBuffers` (`0x1fd04`) run **before** `mov 0x120(%rsp),%rbx; test %rbx; sete %dl` (`0x1fd09..0x1fd16`), which is `leak_ok = (mem.cur==0)` feeding `SIZE_BUDGET` (`0x1fd75`) and pass verdict. So inner scope is closed before the tracker-current check.
- Sticky error: every HIP/launch path goes through `check_hip` or `launch_*` return -> `check_hip`; `0xf(%rsp)` sticky byte is set on each error block; warmup loop and rep loop return false on first failure; final sync/last-error rechecked.
- Poison sentinels distinct: `w_bf16` 0xFF, `arm_b_y` 0x33, `tile_nz` 0xFF (cleared by `hipMemsetAsync` inside W1 launch), `h_bf16` 0xAA (phase A) / 0x66 (phase B), `y_a` 0x55; timing parity compares A vs B so missing writes cannot alias.
- CLI parser (`parse_u32_strict`): digits only, range-checked via `(hi-d)/10`; live binary tests: `--help` rc0, `--reps 0` / missing value / `--reps=10` / `--flush-mb 65` / `--warmup 1001` / `--bogus` / `--reps -1` / 20-digit value all rc2 `BENCH_ARG_ERROR`; `--reps 10 --warmup 2 --help` rc0.
- `sc=0, nib=0x99`: slow `0x8020` negative -> relu2 `+0.0` (`0x0000`); fast wraps `0x7F807F80` -> `relu2 0x4380`; host test asserts both and `sub_ftz_rows_ok(64,0/64)=true`, `(64,1/63)=false`; bench `SPECIAL_H` checks `neg_sc0_bad`, `sub_bad`, `hw_wmma_bf16_ftz`; `SPECIAL_Y` checks `sc01_y_pair_ok` 2x ratio and `sub_ftz_rows_ok(M, rows)`. Real-header `--verify-headers` passes GCC and Clang O2 ASan runs.

## 4. Manifest security audit

- GCC 16 `-O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`: rc0, 0 stderr; Clang 23 `-O1 -g` and `-O2 -g` ASan+UBSan+LSan (`detect_leaks=1`, `-fno-sanitize-recover=all`): rc0, 0 stderr, stdout byte-identical across all three (`STDOUT_MATCH_GCC_CLANG_O1/O2=OK`). Lines: `CAL_SPECIAL_NEG sc99_slow_w=0x8020 fast_w=0x7f807f80 slow_h=0x0000 fast_h=0x4380 fast_bad_rows=64/64 neg_sc0_bad=0`; `SIZE_BUDGET ... 119.391 ... 240.000`; `HOST_TESTS_PASS failures=0`.
- Real headers `--verify-headers ~/Projects/.../research128/obl/heads` (7 headers, read-only): both GCC and Clang O2 pass: `REAL_HEADERS_PASS text_tensors=1348 bf16=506 f32=770 mxfp4=72 file_bytes=248580531456 mmproj_tensors=277 mmproj_bytes=3430539264`. Independent summary: shard0 kv=64 (19,183,840B header), split.no 0..5, split.count 6, tensors.count 1348 all 6 shards, block_count=52/context=1048576 only shard0, align 32, unaligned-to-256 tensors 0/0/0/0/361/725, mmproj 277.
- Extra hostile probe + 50k mutated-header ASan fuzz (`fuzz ok=4409 err=45591`, no crash/leak): nested arrays depth 4 accepted / depth 5 rejected; bool scalar/array >1 rejected; `UINT64_MAX` string len rejected by cap; `array n=2M+1` rejected before alloc; overflow dims/offsets rejected; duplicate key/tensor, overlap, out-of-bounds by 1 byte, bad alignment, bad MXFP4 dims, MTP names all rejected; leading-zero `blk.052` rejected; `blk.999...` overflow rejected.
- `relu2_to_bf16_bits` vs libm `16*tanh(y/16)` squared + RNE over 300k points `[-200,500]`: 0 BF16 mismatches. `relu2(inf)=0x4380`, `relu2(nan)=0x7fc0`, `relu2(-inf)=-0 ->0x0000`.

### Finding S1 (Should fix, manifest name gate)
`obl_gguf_manifest.hpp:360`: `blk.<idx>=52+` is only rejected when the digit run ends at EOF or `.`/`_`/`-`. Probe: `blk.52/attn.weight`, `blk.52x`, `blk.52 weight`, `blk.52[0].w`, `blk.52:foo`, `blk.052/foo` all return `false`; only `blk.52`, `blk.52.foo` reject. Fix: drop the trailing-delimiter condition and return `true` whenever `idx >= kExpectedBlockCount`; add `/`, `x`, space cases to test.

### Finding S2 (Should fix, admission placement)
`obl_gguf_manifest.hpp:1003-1074`: `require_shard0_metadata` only checks global `saw_block_count`/`saw_context_len`, not shard 0; `split.no/count/tensors.count` are optional. Probe: metadata moved to shard 1, all `split.*` omitted, reversed shard order, and `split.no` permuted vs vector index all return `ok ()`. Real headers do put block_count/context on shard 0 and split.no=index on every shard, so tightening is backward compatible. Fix: inside loop require `s.has_split_no && s.split_no==si` (and count/tensors count), and check shard0 flags specifically when `require_shard0_metadata`.

### Nits
- `abs_end` in parse loop (line 940) is computed and never used; `checked_add` + capacity check already cover it.
- `validate_obl_text_manifest` variable name `saw_block_count` reads like shard0-only but is global; S2 fix renames/clarifies.
- `HostBuf::alloc` has no `n * sizeof(T)` overflow guard; all current call sites are bounded constants, so not reachable.
- `w2_skip_launch_error` checks `tile_nz_required_bytes` (correct for reads) while W1 checks word-rounded; intentional asymmetry, worth a comment.

## 5. Binary hygiene and scanners

- `strings -a | grep -c user` = 0; `/home`, `/tmp/`, `build-`, `.git` = 0 (only `.note.gnu.build-id` match). `readelf -d`: NEEDED `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`; PIE (`FLAGS_1 PIE`), GNU_RELRO, no RPATH/RUNPATH. `ldd` resolves all (libhsa-runtime/drm/elf/numa/zstd). Not stripped, has debug_info (fine for bench, no PII).
- `perf_redflag_scan.py --files` 5 files: 97 hits, 16 HIGH / 81 CHECK (matches report). HIGH triage: 11 `BLOCKING_COPY` + 4 `HOST_SYNC` + 1 `DEBUG_BUILD` are harness poison/upload/readback/event/final-sync and build-flag comment, not timed inner loops -> Justified/FP; CHECK: 2 ALLOC (pre-loop `vector::reserve`? actually `DevBuf/HostBuf` alloc bodies), 2 BARRIER (flush kernel reduction), 34 FP64 (host double timing/roofline), 32 LOGGING (CLI/test stdout), 7 SLOW_IMPL (oracle/negative control), 2 WAVE64 (build-flag comment + `#error` guard), 2 ATOMIC_OR_VOLATILE (empty asm volatile + tile atomicOr) -> Justified/FP.
- `ml_redflag_scan.py --files`: 1 CHECK `size_t limit = 0` `MemTracker` -> FP (budget field).
- `find_litter.py` 5 files: 1 candidate `spec.hpp:1034-1041` forced-row doc table -> FP; no debug prints/TODO/skips.

## 6. Approved run and watch items

Run `./obl_gguf_mxfp4_bench --reps 10 --warmup 2 --flush-mb 64` on `gfx1151`; expect 4 shapes x 7 modes, `EXACT/SPECIAL_H/SPECIAL_Y` PASS, `parity=PASS speed=PASS leak=PASS verdict=PASS`, `tracked_peak_mib≈119.27`, `tracked_cur_b=0`, `leak_ok=1`, `sticky_err=0`. Watch `hw_wmma_bf16_ftz` (either 0 or 1 is accepted by `sub_ftz_rows_ok`); watch `SPECIAL_H hw_wmma_bf16_ftz` and `SPECIAL_Y` subnormal rows for uniform behavior. If dense Arm B ever fails `speed_ok` on one shape, that is the speed gate doing its job, not a parity bug.

Cleanup: `/tmp/rev-micro21-sec` removed (`TMP_ABSENT_OK`); repo tracked files untouched; only this untracked report added.
