# LDU-REV-MICRO18: Independent Stage 4 Pre-Deploy Review (Reviewer B, independent review max)

Track: `track4_obl_gpu_bench` (`LH-DEC29`), pinned source dir:
`/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/track4_obl_gpu_bench`

All work was done on a `/tmp/rev-micro18-sec/` copy, CPU pinned to `taskset -c 2`. No `hipcc`,
`ssh`, `scp`, `cargo`, GPU launch, or `hw-runs/` access. Scratch copy deleted; nothing tracked edited.

## Verdict

**APPROVE** (safe to cross-compile and run on the lead's `gfx1151` host; all findings below are low/nit
and do not block the microbench or change parity semantics).

## 1. Integrity and permissions (START == END == PINNED)

`stat -c '%a %n'`: dir `/.../track4_obl_gpu_bench` `0555`; binary `0555`; all five `.hpp/.hip` and
`test_track4_obl_gpu.cpp` `0444` (start and end identical).

`sha256sum -c SHA256SUMS` (start and end): 7/7 `OK`, exact pinned values:

| file | sha256 |
|---|---|
| `track4_obl_gpu_bench` | `add33573e6abac23c1fd5e188f7087794d21832fa1c944cd5862780dee7e2398` |
| `obl_tp2_page_router.hpp` | `6570d56b5559a2ddc7acc6edca7f860b7669c84a8aa873f7a040e769accd0720` |
| `obl_tp2_verifier.hpp` | `33ba440bc6e1559f11f2b775d5c62bdb4644c75bc5df493324d31be4f554f96d` |
| `track4_obl_gpu_spec.hpp` | `715eb8091f80e15ee870408c68b4277e3756d791b734d0109ff80d90294c7ae0` |
| `track4_obl_gpu_gfx1151.hip` | `0e63de6260129ecde733c2b02e5072bdeb78b40bca79008e6d99aca8c484101c` |
| `track4_obl_gpu_bench.hip` | `729214dc588a959b2fdfbe134254bc080ffb01886447307607fb8a5e9cf0cd1b` |
| `test_track4_obl_gpu.cpp` | `24e84918a676c87e78b1dacd60678187ffbfae6de67972873d95126a412fa719` |

`audit.log` diff vs fresh audit run: only line 9 path differs (`/home/...` vs `/tmp/...`), byte-identical
kernel table and summary.

## 2. Independent gfx1151 ISA and .kd audit

Command: `PATH="/usr/lib64/rocm/llvm/bin:$PATH" taskset -c 2 python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 /tmp/rev-micro18-sec/track4_obl_gpu_bench`
=> exit 0; 7 kernels, 1 image, `wmma=0, bpermute=20, bfi=12`; `wave32, zero spills, scratch and FP64`.

Extracted bundle (`llvm-objdump --offloading`, single `hipv4-amdgcn-amd-amdhsa--gfx1151`) metadata and
kernel descriptor words (offset 44/48/52/56 = rsrc3/rsrc1/rsrc2/kprops), decoded with the repo's
`lab/descriptor-154` GFX11 masks:

| kernel | VGPR | SGPR | LDS B | rsrc1 | ieee | rnd32/16_64 | den32/16_64 | dx10 | fp16ovfl | wgp | memord | fwd | privseg |
|---|---:|---:|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `g_contig_block_max` | 7 | 15 | 0 | `0xe0af0000` | 1 | 0/0 | 3/3 | 1 | 0 | 1 | 1 | 1 | 0 |
| `g_paged_block_max` | 5 | 21 | 0 | `0xe0af0000` | 1 | 0/0 | 3/3 | 1 | 0 | 1 | 1 | 1 | 0 |
| `sharded_softmax_fp32` | 26 | 23 | 72 | `0xe0af0003` | 1 | 0/0 | 3/3 | 1 | 0 | 1 | 1 | 1 | 0 |
| `sharded_softmax_bf16` | 26 | 23 | 72 | `0xe0af0003` | 1 | 0/0 | 3/3 | 1 | 0 | 1 | 1 | 1 | 0 |
| `sharded_softmax_reduce3` | 29 | 49 | 896 | `0xe0af0003` | 1 | 0/0 | 3/3 | 1 | 0 | 1 | 1 | 1 | 0 |
| `verify_soa_proposal_f64bits` | 19 | 18 | 0 | `0xe0af0002` | 1 | 0/0 | 3/3 | 1 | 0 | 1 | 1 | 1 | 0 |
| `bench_flush` | 7 | 14 | 1024 | `0xe0af0000` | 1 | 0/0 | 3/3 | 1 | 0 | 1 | 1 | 1 | 0 |

All 7: `.wavefront_size=32`, `.vgpr_spill_count=0`, `.sgpr_spill_count=0`,
`.private_segment_fixed_size=0`, `.uses_dynamic_stack=false`, `workgroup_processor_mode=1`.

Disassembly census (`llvm-objdump -d --mcpu=gfx1151`, comments stripped):

| kernel | insns | `*f64*` | scratch | `s_barrier` | waitcnt-before-barrier | DS ops |
|---|---:|---:|---:|---:|---|---:|
| `g_contig` | 224 | 0 | 0 | 0 | n/a | 1 (swizzle) |
| `g_paged` | 344 | 0 | 0 | 0 | n/a | 1 |
| `softmax_fp32` | 652 | 0 | 0 | 3 | all 3 preceded by `s_waitcnt lgkmcnt(0)` | 23 |
| `softmax_bf16` | 652 | 0 | 0 | 3 | all 3 preceded by `s_waitcnt lgkmcnt(0)` | 23 |
| `reduce3` | 1185 | 0 | 0 | 0 | n/a (1 wave, per-lane LDS slots) | 22 |
| `verify_f64bits` | 408 | 0 | 0 | 0 | n/a | 0 |
| `bench_flush` | 251 | 0 | 0 | 9 | all 9 preceded by `s_waitcnt lgkmcnt(0)` | 18 |

`verify_soa_proposal_f64bits_kernel` mnemonics: 100% integer (`v_mad_u64_u32` x4, 64-bit add/cmp/shift,
clz, bfi, atomicCAS only in `reject_err`); **zero** `v_*_f32` / `v_*_f64` instructions.

Notes vs author table: `softmax` LDS is 72 B (`sh_val[8]+sh_bad[8]+sh_max+sh_row_bad`; arrays 64 B +
8 B scalars), and `reduce3` actually uses 896 B LDS (compiler promotes the per-lane 28 B
`StreamAcceptSummary sum` to 32*28 B LDS; 1-wave kernel, lane-private slots, no barrier needed).
Neither affects occupancy or safety; fix the REPORT table text only.

## 3. Hostile security / correctness / memory-safety audit

### 3.1 v2 -> hardened header diff + 4 hardening fixes (red/green proven)

Diff vs `lab/track4-obl-tp2-proto-v2`: router 57 changed lines, verifier 169. All 4 items present and
scoped. Independent `/tmp` probe compiled twice (v2 vs hardened), run under `ulimit -v 4194304`:

- v2: `REDGREEN 1a=2 1b=2 2=2 3=2 4a=2` (all red: `bad_alloc`/vuln)
- hardened: `REDGREEN 1a=1 1b=1 2=1 3=1 4a=1` (all green)

Details:
- **#1a** `reference_replicated_g_shortlist`: `block_tokens==0` rejected before division; `reserve_cap`
  uses `peaks.size() > scores.size()/block_tokens ? scores.size() : peaks*block_tokens` (no product
  overflow, cap <= actual entries); loops use `uint64_t start/end`, `clean[size_t(i)]`, index `i < n <=
  UINT32_MAX`. `peaks.reserve(n_blocks)` <= `scores.size()`.
- **#1b** `merge_g_index_frames`: two passes. Pass 1 validates status, unique rank_id, header fields,
  exact vector sizes, flags, empty/pin consistency, sentinel tail (`id==kEmptySentinelId` and
  `bit_cast<u32>(score)==0`), pin-owner uniqueness, and sums `total_valid_count`; `reserve` only after
  all checks. `total_valid_count <= 3*expected_k`; on 32-bit size_t each frame vector of `expected_k`
  floats already bounds `expected_k < 2^30`, so no wrap. Precedence now Invalid > NonFinite as desired.
- **#2** `acquire_reader`: `m.logical_page >= st->pages.size() || st->pages[m.logical_page] != h` =>
  `AuthMismatch` (token stays 0). Works for forks (same lp+handle) and after CoW (`fresh` keeps lp);
  unrelated same-tenant session fails; generation/tenant/model/live checks unchanged.
- **#3** `RejectionRequest`: offset 12 `reserved` -> `rejected_draft_id`, same wire size
  `24 + 8*V`; encode/decode reject `>= vocab_size`; `handle_rejection` checks
  `step_j < dense_q.size() && step_j < draft_ids.size() && rejected_draft_id < vocab_size &&
  rejected_draft_id == draft_ids[step_j] && p_row.size()==vocab_size`; verify_round queues the actual
  `frame.payload.ids[slot]`. Flip 0->1 now Protocol with zero committed tokens on all 3 ranks.
- **#4a** `fork_session` clears `out_binding={}` at entry; all failure paths leave zeros.
- **#4b** `FixedTokenBuffer` replaces `vector<vector<u32>>` in Rank0/Rank1/Rank2;
  `validate_commit` checks `remaining() >= accepted_count + has_emitted` -> `Capacity`; `verify_round`
  Phase 1 returns `v0/v1/v2` individually and `abort_all(v)`; Phase 2 `commit_validated` only appends
  via `append_noexcept` + `tentative.clear()`, all `noexcept`. Default cap 4096/stream is overridable
  via `init(v, streams, max_committed_per_stream)`; overflow is explicit `Capacity`, never silent.

No regressions found in callers: `Resolve`/Stage-2 style code in tests passes (v2 suite + hardening).

### 3.2 IEEE-754 binary64 zero-FP64 math

Independent probes on hardened header (2M random signed f32 including subnormals, 400k random/swap/b=1
mul + boundary sweeps near 2^-1074/2^-1075, 2M random accept + 21^3 special cross-product, compared
bit-for-bit to C++ `double` and host `accept_token`): **0 mismatches** (`PROBES_ALL_OK`).

- `t4_f32_to_f64_bits`: normals exp+896, frac<<29; subnormals `sh=clz(frac)-8`, `exp=1023-126-sh`;
  -0 folds to +0; NaN canonical qNaN; signed values exact.
- `t4_f64_mul_rne_bits`: 64x64->128 limb mul; lead bit 105/104; subnormal `total_shift>127 -> 0`;
  tie-to-even via `t4_shr128_rne`; normal carry `sig==1<<53` increments exponent; underflow rounding
  can produce min-normal `0x0010000000000000` correctly; b=1.0 and a=0 handled.
- `t4_accept_token_f64bits`: `-0` p/u mapped +0; unsigned `>one` rejects >1, all negatives, -0 q,
  NaN/Inf; `q==0` + `u>=1` rejected; `p>=q` short-circuit restores subnormal `p==q==2^-1074` accept;
  `mul_rne(u,q) < p` matches hardware RNE.

### 3.3 Paged G kernel / oracles / tail / poisoning

- `g_paged_block_max_kernel`: grid `(num_pages<=2048, S<=16)`; checks `owner>=3` (all ranks),
  owned-page `handle<pool_pages` and `out_slot<out_pages_cap`; `idx=size_t(s)*num_pages+lp`,
  `gb=lp*32+b<total_blocks`, `out_peaks[size_t(out_slot)*32+b]`; `out_pages_cap<=1<<22` prevents
  32-bit offset overflow. Non-owned pages return before touching memory.
- Tail `L=409647` (page 1600, 47 valid): `tok<seq_len` gates load; masked lanes key=0 (-inf), so block
  51205 takes max over 7 tokens + bottom; blocks gb>=51206 untouched (poison checked exact by bench).
  `+inf` tail poison for 409647 and qNaN tail for 409600 both pass; in-bounds NaN/sNaN/-sNaN/+inf on
  rank 2 outside top-2048 all return NonFinite(10).
- Error precedence `err_rank`: Invalid=3 > Protocol=2 > NonFinite=1, atomicCAS loop converges
  race-free; GStatus::NonFinite=10 matches spec/verifier. `d_err` reset via memset before each launch,
  checked after; outputs poisoned 0xA5 (bench checks untouched tail slots exact).
- `oracle_paged_block_max`: same bounds/tail/keys; **nit**: on a combined Invalid+NonFinite input it
  overwrites `err=Invalid` with `NonFinite` (unconditional assignment at spec line 650), unlike kernel
  precedence; no test/bench path combines both (parity oracle is only invoked when `want_err==Ok`).

### 3.4 Softmax / reduce3 / verifier kernels

- `softmax_partial_impl`: scale-before-sub `x*inv_t`; lane bad skip + `wave32_any`; deterministic
  shfl_xor 16..1 + 8-wave tree in exact oracle order (m0..m3 -> m02/m13 -> cta); 3 barriers all
  predicated by `s_waitcnt lgkmcnt(0)`; row bad writes `SoftmaxPartial{-inf,0,0,0,1}` identical to
  oracle early return; v_local==0 handled identically. Disasm shows LLVM fused pass2 `x*inv_t - cta_max`
  into `v_fma_f32` (one rounding) while oracle rounds twice; inside pre-decided 1e-5 abs tolerance and
  bench compares exact accept summaries; row-level max_ulp is printed for lead.
- `reduce3`: single 32-lane wave, `row=s*k_draft+j`, chunk=row/24 <=2 validated (need<=nchunks<=3);
  `owned_sum==1`, `sum_exp<=0` reject Invalid; `draft_id==target_ids[row]` Invalid; `q==0` Protocol;
  `accepted_ids[count++]` guarded by `!stream_stopped`, count<=k_draft<=4; FP32 `expf`/correctly rounded
  `v_div_scale/fmas/fixup` with IEEE=1/denorm=3.
- `verify_soa_proposal_f64bits_kernel`: 32 threads, valid_count<=24, bounds on i; integer-only.

### 3.5 Bench harness / MemTracker / CLI / binary hygiene

- Memory: static `Phase1=189.74 MiB`, `Phase2=160.01 MiB` (`static_assert <240 MiB`). `DevBuf::alloc`
  and `HostBuf::alloc` call `MemTracker::add` **before** `hipMalloc` / `vector::assign`; `sub` on
  failure; `flush` allocated only after both parity suites; timing S=16 G peak ~177 MiB @64 MiB flush;
  `--flush-mb 128` would need ~241.0 MiB and is refused mid-timing by `MemTracker` (fails nonzero, no
  OOB). Minor: `PagedPoolHost` vectors are built then `mem.add(host_paged_bytes)` (small ~26 MiB
  window; still under cap).
- CLI probes on pinned binary: `--help` rc 0 usage; `--reps 0/abc/-1`, `--warmup 10001`,
  `--bogus 1`, missing value all rc 2 with clear errors; `--flush-mb 1000` prints cap-to-128 warning and
  proceeds; `--flush-mb 0` skips flush (`words==0` guarded). Cosmetic: bare `--bogus` reports "missing
  value" (value check precedes unknown-option check).
- Parity comparisons: G exact bits + exact poison; softmax checks status Ok, `|g-c|<=1e-5`, optional
  double oracle `<=1e-5`, exact `accepted_count/rejected_step/accepted_ids` memcmp; no uint32-wrap diff.
  `ulp_diff_f32` maps negatives monotonically and returns `0xFFFFFFFF` for NaN (no wrap), but is
  report-only, not gated. `ad>tol` with NaN would be false, but `status==Ok` already excludes nonfinite
  on both sides. Note: absolute-only 1e-5 on flat uniform p=7.63e-6 is loose; suggest optionally gate
  `max_ulp<=8` (already computed) or a relative check for future runs.
- Timing honesty: warmup 2 + reps default 10, interleaved AB/BA, 64 MiB flush before each kernel,
  median + min/max printed, Arm B reports r0/r1/r2 and per-rep max; `correct=1` only printed after
  parity suites pass and `runtime_err==Ok`; prints `parity_cases/failures/max_ulp/max_abs_f64/peak`.
- Binary hygiene: `ldd` only system libs (`libamdhip64.so.7`, `libstdc++`, `libm`, `libgcc_s`,
  `libc`, `libhsa-runtime64`, `libdrm*`, `libelf`, `libnuma`, `libz*`); `readelf -d` NEEDED only, zero
  RPATH/RUNPATH; strings scan: **0** `/home/`, `user`, `HaloMesh`, `/tmp`, `/work/`, secrets; only
  generic `track4_obl_gpu_bench.hip`; `.comment` `clang version 22.0.0.rocm / LLD 22.0.0`.

## 4. Host build and test execution (CPU 2)

Scratch copy, `ulimit -v 4194304` on builds/runs except ASan VA note:

| build/run | command flags | result |
|---|---|---|
| GCC `16.2.1` | `g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` | build rc 0; run rc 0, `7,142,279 checks` PASSED |
| Clang UBSan `23.1.8` | `clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=undefined -fno-sanitize-recover=all` + `UBSAN_OPTIONS=halt_on_error=1` | build rc 0; run rc 0, `7,142,279` PASSED |
| Clang ASan+UBSan | same + `-fsanitize=address,undefined`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1` | build rc 0; run rc 0, `7,142,279` PASSED, 0 leaks (see caveat) |

ASan + `ulimit -v 4194304` caveat (environment, not code): ASan under 4 GiB RLIMIT_AS dies before
`main` reserving `0xdfff0001000` shadow (`ReserveShadowMemoryRange failed`). Ran ASan binary without
`ulimit -v` (all 7,142,279 checks pass, leak check clean); GCC/UBSan binaries ran under the 4 GiB cap.
Also found: any HIP runtime `hipStreamCreate` segfaults in `/lib64/libhsa-runtime64.so.1`
`GpuAgent::ReleaseQueueMainScratch` under `ulimit -v 4GiB` (reproduced with a 7-line no-bench
`hipinit` binary: fails under cap, rc 0 without). So run the GPU bench **without** `ulimit -v`; the 4 GiB
cap is for the host unit-test suite. `./track4_obl_gpu_bench --help` rc 0 confirmed.

## 5. Findings (none blocking)

1. **Low**: `FixedTokenBuffer` moved-from state (`obl_tp2_verifier.hpp:74-75`): defaulted move leaves
   `cap_/len_` copied and `storage_=nullptr` (`PROBE moved-from: size=2 cap=2 empty=0 remaining=0`).
   Copy-constructing from it silently yields zero tokens (`other.storage_` null skips memcpy), `end()`
   /`operator[]`/`operator==` touch null. Current call sites only move during vector growth (sources
   destroyed) and `init()` resets, so not reachable today. Fix: custom move ctor/assign copying
   `cap_/len_` then zeroing `other.cap_/len_` (4 lines), or store length in a way move resets.
2. **Low**: `fork_session(src, id, src)` aliasing (`obl_tp2_page_router.hpp:384-387`): clearing
   `out_binding` before reading `src` makes alias return `AuthMismatch` and zero the binding
   (fail-closed, same convention as `create_session`). Document `src != out_binding` or copy `src`
   before clearing.
3. **Low**: `validate_softmax_launch` (`track4_obl_gpu_spec.hpp:382-390`) has no upper cap on
   `v_local/v_total`; kernel loop `for (i=t; i<v_local; i+=256)` wraps if `v_local > UINT32_MAX-255`.
   Callers use 131072/43691; cap `v_local/v_total <= 1<<26` or use saturating increment.
4. **Low**: `oracle_paged_block_max` overwrites Invalid with NonFinite on combined faults
   (`track4_obl_gpu_spec.hpp:628-650`), unlike kernel precedence; host-oracle only, never combined in
   tests.
5. **Doc/nit**: REPORT/kernel LDS notes say softmax 64 B (actual 72 B) and reduce3 0 B (actual 896 B
   compiler per-lane LDS); `check_softmax_parity_case` gates absolute 1e-5 only, `max_ulp` is printed
   but not asserted; `parse_options` bare `--bogus` says "missing value"; ASan needs `ulimit -v
   unlimited`.

## 6. Safe CLI command (approved)

Cross-compile on dev host:

```bash
hipcc --offload-arch=gfx1151 -std=c++20 -O3 -Wall -Wextra -Werror -DNDEBUG \
  track4_obl_gpu_bench.hip -lamdhip64 -o track4_obl_gpu_bench
```

Run on the `gfx1151` host **without `ulimit -v`**:

```bash
./track4_obl_gpu_bench --reps 10 --warmup 2 --flush-mb 64
```

`--flush-mb 128` at S=16 is expected to fail MemTracker (~241 MiB > 240); leave default 64.

## 7. Cleanup verification

- `/tmp/rev-micro18-sec/` and `/tmp/rev-micro18-sec-audit.txt` removed: `TMP_ABSENT_OK`.
- `git status --short` in worktree: clean before report write; only the requested untracked
  `work/review-micro18-sec/REPORT.md` after write (no tracked edits, no other files).
- END SHA-256 == START SHA-256 == PINNED (all 7 files, `sha256sum -c SHA256SUMS` 7/7 OK), modes
  `0555`/`0444` unchanged.
