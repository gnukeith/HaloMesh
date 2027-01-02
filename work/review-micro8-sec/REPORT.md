# Stage 4 Security and Pre-Deploy Review: index_513_bench (Reviewer B)

Verdict: **APPROVE** (no blocking findings; 3 low-severity notes below).

Artifact: `round-aa-cross/index_513/` (standalone `gfx1151` binary, LD-DEC7 A09 exact 513-block shortlist top-512 selection). All checks pinned to CPU 2 with `nice -n 19 ionice -c 3 taskset -c 2`. Read-only against the artifact directory; GPU code paths verified statically by source + ISA + host reference/wave-sim tests, not executed on device in this session.

## 1. Artifact identity, ISA, linkage, strings: PASS

Hashes (exact):

| File | SHA-256 | Status |
|---|---|---|
| `index_513_bench` | `567239181aa9b929b437544ce218a25e02004fe03fc12ef515ea6c7b9b14b61e` | matches expected |
| `index_513_spec.hpp` | `466826f3b13f71b40b399625924c6d6e71df752bba6d6803df152498f89e1041` | matches `466826f3` |
| `index_513_gfx1151.hip` | `fcf64b01d0fb00cbd386f31281975351fbd3927e0322365f56ac7169d46a1251` | matches `fcf64b01` |
| `index_513_bench.hip` | `edae2be367c42d6f8e2a189f5e525c430df9795001ae0ae7c859266cb8cdedf6` | matches `edae2be3` |

Binary is ELF64 PIE x86-64, 263,168 B, built with `clang version 22.0.0.rocm` (hipcc), mtimes ordered source -> binary (00:25:19/22). `strings` has no personal paths or PII (only basename `index_513_bench.hip` and system glibc debug comp_dir).

ISA audit reproduced with ROCm LLVM on PATH:
`PATH=/usr/lib64/rocm/llvm/bin:$PATH python3 .../kernels/tests/audit_isa.py gfx1151 ./index_513_bench -v`

Result: `{'kernels': 17, 'images': 1, 'wmma': 0, 'bpermute': 12, 'bfi': 0}`; every kernel `wavefront_size=32`, `vgpr_spill_count=0`, `sgpr_spill_count=0`, `uses_dynamic_stack=false`, `private_segment_fixed_size=0`, no `_f64`/`scratch_` symbols; 17 names match all 7 baseline template instantiations + 8 core kernels + 2 bench kernels.

| Kernel | VGPR | SGPR | LDS B |
|---|---:|---:|---:|
| `index_513_shortlist_kernel` | 25 | 43 | 44,120 |
| `baseline_select_local_kernel<256,16,*,*>` | 56-57 | 45-50 | 8,232 |
| `baseline_select_local_kernel<512,32,*,*>` | 88-89 | 77-82 | 16,456 |
| `baseline_select_local_kernel<512,0,false,true>` | 30 | 46 | 16,456 |
| `emit_peaks_kernel` | 9 | 16 | 0 |
| `baseline_tile_offsets_kernel` | 22 | 18 | 0 (12 bpermute) |
| histogram/cutoff/count/scatter/maxima | 6-15 | 12-38 | 0-1024 |
| `bench_fill_scores_kernel` / `bench_flush_kernel` | 8 / 7 | 19 / 14 | 0 / 1024 |

Note (non-blocking): Stage 3 report's "target <=64 VGPRs pending audit" is not met by the 512-thread baseline instantiations (88-89 VGPRs, still zero spills; occupancy only, not correctness).

`ldd` / `readelf -d`: direct NEEDED `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`; transitive ROCm `libhsa-runtime64`, libdrm*, libelf, libnuma, libz, libzstd. No TLS/curl/openssl/net libs.

`nm -uC`: HIP calls are only event/stream/memcpy/memset/malloc/free/launch/registration/error string; no `hipDeviceReset`, no `hipLaunchCooperativeKernel`, no `hipHostMalloc`/`hipMallocManaged`. Libc/C++ imports are `printf/fprintf/fwrite/strlen/strtoul/exit/memcpy/memmove/memset/bcmp`, exceptions/new/delete. Zero `socket/connect/open/fopen/read/write/send/exec/system/popen/fork/dlopen`. `strings` scan for `/home/`, `/Users/`, `/root/`, private IPs, `user`, project names, and banned symbols: zero hits. Only writer is stdout/stderr; `exit(0)` only from `--help`.

## 2. Memory, containment, bounds, CLI, RAII: PASS

Default sweep peak (N=524288, M=72, flush=64 MiB; `blocks=65536`, `row_words=131074`, scratch 37,749,312 B):

| Buffer | Bytes |
|---|---:|
| flush 64 MiB + sink | 67,108,868 |
| scores [72,524288] f32 | 150,994,944 |
| peaks [72,65536] u32 | 18,874,368 |
| baseline scratch [72,131074] u32 | 37,749,312 |
| dev pos b/s [72,512] i32 | 294,912 |
| dev block b/s [72,2048] u32 | 1,179,648 |
| dev lengths + err b/s | 296 |
| **GPU hipMalloc total** | **276,202,348 (263.407 MiB)** |
| host pos b/s, block b/s, lengths, err | 1,474,856 (1.407 MiB) |
| **Tracked GPU+host total** | **277,677,204 (264.814 MiB)** |
| Limit 300 MiB / headroom | 314,572,800 / 35.186 MiB |

Edge-suite peak at N=524288 is ~3.19 MB tracked + ~4.7 MB untracked host `x`/host_peaks/reference scratch = <8 MB, scoped before sweep. Sweep untracked host is only two 10-float vectors (<100 B). Guard `MemTracker::add` rejects any allocation crossing 300 MiB before `hipMalloc` (and restores tracker on failure); `HostBuf` measures `capacity()*sizeof(T)`. Failed over-budget CLI combos (e.g. `--flush-mb 256` with default M=72) fail cleanly with message and exit 1. Runtime/ROCm driver overhead is outside the explicit-buffer metric as expected.

Loops/barriers/LDS:
- All loops bounded by width/items (`items = ceil(width/256) <= 4096` at max N=2^20) or fixed 256 bins / 8 waves / 32 shuffle steps; max grid x 1024 streaming, 512 peak, 65535 y,m matching launch validation.
- All `sync_lds()`/`__syncthreads()` uniform: shortlist paths gated on shared `sh.bad`, `eff`, `short_count`, `short_blocks[last]` read after barriers; baseline cutoff/histogram early-outs depend on uniform global `state[1]`, barriers are after them; tile_offset/scatter full 32-lane ballots.
- `ShortlistShared` = 11,030 u32 = 44,120 B static LDS (`static_assert <=64 KiB`); indices safe: `bins[8][256]`, `own[256]`, `totals[8]`, `sel_key/id[2048]`, `short_blocks[513]`, `cand_key[4104]` (`cand_count = full_blocks*8 + last_span <= 512*8+8 = 4104`, `last_span = eff-pin*8 in [1,8]`).
- OOB guards: all token reads guard `i<width`/`i<eff`; candidate `token_id = short_blocks[slot]*8+j <= eff-1 < n`; block reads `i<blocks`; all output slots `< limit` with padding from selected/picked count; baseline `token()`/`peak()`/`key()` guard width/len; scratch fits `2+max(tiles*256, blocks+btiles*256)`. Pin invariant holds (forced `UINT32_MAX`, largest selected ID when valid; else `bad` forces full scan).
- CLI: `--n` 1..2^20 list, `--m` 1..65535 list, `--reps` 1..10000, `--warmup` 0..10000, `--flush-mb` 0..1e6 capped 256, strict full-token parse, rejects zero/trailing comma/unknown/missing. Black-box tested: `--help` rc0, `--m 0`/`65536`/`--n 1048577`/`--reps 0`/`--bogus` rc2, `--flush-mb 999` caps, all before any HIP call.
- RAII: `DevBuf`/`HostBuf` destructors (`hipFree` + tracker subtract, vector release), `EventGuard`/`StreamGuard` destroy; early returns destroy locals; main exits through destructors on 0/1; no `hipDeviceReset`.

## 3. Parity, flush, A/B timing, CLI: PASS

Parity gate before timing:
- 18 GPU edge cases (`edge_parity_case` + 2 multirow): 409603 mixed/zero-signs/neg-inf/ties/high-distinct/block-ties/pos-inf/pin-quiet-NaN/signaling-NaN/neg-signaling-NaN/nan-beyond-len/len-gt-n; 409600 pos-inf; 524288 signaling-NaN-pin/zero-signs/high-distinct; multirow 131072x9 (separate local) and 65537x16 (combined path). Each compares GPU `emit_peaks` memcmp vs host plus baseline and shortlist error flag + 512 tokens + 2048 blocks vs `production_reference_dense`, and `verify_format` on shortlist.
- 18 sweep shapes each compare baseline vs shortlist for all 512 tokens + 2048 blocks, require err_b=err_s=0, and `verify_format` both; `correct=1`/`"correct":true` printed only after gate passes.
- Host suite independently compiled and run with GCC and Clang (CPU 2): both `SUMMARY cases=478 diffs=0 error_cases=42 max_valid_reads=4104 last_reads=717`; includes wave-layout simulator vs radix (168 cases), small boundaries (1..16385, len=0/partial), 409600/524288 shapes, 409603 tail/trailing-3/special-NaN patterns (`kAllOnesNaN` etc), 128 random rows, parity-checker mutation self-check.
- Correctness logic matches spec on tricky paths: zero/all -inf tie ordering with forced pin, block ties, nonfinite fallback to full reachable scan, unreachable NaN beyond `len`, `len>n` -> kInvalidArgument with len=n output, `eff=0` path.

Flush and timing honesty:
- `kDefaultFlushMb=64`, flush kernel reads all 64 MiB words (`acc ^= buf[i]+i`, atomicXor sink) on same stream immediately before start event; stream order excludes flush from elapsed. Warmups also flush each side. `--flush-mb` capped 256.
- AB/BA alternation: rep even base->short, odd short->base; separate per-rep arrays; median speedup plus min/max printed; `BENCH {...}` JSON line. Events wrap `launch_baseline`/`launch_shortlist` with flush before start and `hipEventRecord(stop)+Synchronize+ElapsedTime`; baseline 12-22 launches / shortlist 1; host launch gaps inside event span are real dispatch cost (conservative for baseline, honest end-to-end).

Safe CLI invocation (GPU runner, default full sweep):
`timeout -k 5 600 nice -n 19 ionice -c 3 taskset -c 2 ./index_513_bench --n 131072,409600,524288 --m 1,8,9,16,64,72 --reps 10 --warmup 2 --flush-mb 64`
Production 64-row-capped variant:
`timeout -k 5 600 nice -n 19 ionice -c 3 taskset -c 2 ./index_513_bench --n 131072,409600,524288 --m 1,8,9,16,64 --reps 10 --warmup 2 --flush-mb 64`
Expected: 18 `PARITY ... ok` lines, 36 sweep parity gates, `correct=1`/`"correct":true`, `PEAK_TRACKED_MIB=264.814 LIMIT_MIB=300.000 PASS`, exit 0.

## Low-severity notes (non-blocking)

1. Baseline error CAS race: local kernel line 213 and histogram line 340 set `kInvalidArgument` from thread 0 without a barrier before other threads can `reject(kNonfinite)`; a `len>n` row that also has reachable +inf/NaN could nondeterministically report 3 instead of 1 in baseline. Shortlist is deterministic (invalid set before first `sync_lds`, `atomicCAS(0,code)` keeps 1). GPU edge `409603_len_gt_n` uses data with no nonfinite, so not exposed; add barrier or pre-set err for baseline if hardening later.
2. GPU edge suite does not include `len>n`+nonfinite combined, `len=0`, small N<65537, or `kAllOnesNaN`; those are covered by host 478-case suite/code paths. Required ties/NaN/±Inf/±0/N=409603 cases are all present.
3. `audit_isa.py` needs ROCm LLVM on PATH (`/usr/lib64/rocm/llvm/bin`); default PATH lacks `llvm-objdump` and fails FileNotFoundError. Report/kernel audit note already points to ISA audit; document PATH for reruns.

## Verdict

**APPROVE** for Stage 4 pre-deploy: hash-pinned standalone binary, 17 gfx1151 wave32 kernels, zero spills/scratch/FP64, 44,120 B LDS, explicit peak 264.814 MiB < 300 MiB, parity/flush/AB-BA/RAII/CLI all verified; safe command above with `timeout -k 5 600`.
