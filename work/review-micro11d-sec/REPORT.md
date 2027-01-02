# Stage 4 Pre-Deploy Review — `LD-DEC17` (`flash_combined_layer_v4_bench`)

Reviewer B (independent review), independent Stage 4 review.
Scope: `research128/flash/round-aa-cross/flash_combined_layer_v4` (read-only study
paths), CPU 6 only, no hipcc/GPU/ssh/scp/weights, no tracked edits.

## Verdict: BLOCK

Single blocking issue: **artifact #1 changed on disk mid-review** (pin/SHA256SUMS stale).
Every code, ISA, memory, fairness and host-test gate otherwise passes with zero
blocking code findings.

---

## 1. Start vs end SHA-256 / mode (BLOCKING)

| # | File | Start (== brief) | End | Mode |
|---|---|---|---|---|
| 1 | `flash_combined_layer_v4_bench` | `7c2c184397a616bdce259920d5bf1c343354e02b396cf5187580070709f26675` | **`8c4ba0447cd10941857ceff9fa7785dd029a8978fa3ed72e6d497645f98a21bd`** | 0555 |
| 2 | `flash_combined_layer_v4_spec.hpp` | `83dc7343...` | `83dc7343...` (same) | 0644 |
| 3 | `flash_combined_layer_v4_gfx1151.hip` | `2738857b...` | `2738857b...` (same) | 0644 |
| 4 | `flash_combined_layer_v4_bench.hip` | `ac40151b...` | `ac40151b...` (same) | 0644 |
| 5 | `test_flash_combined_layer_v4.cpp` | `170c798c...` | `170c798c...` (same) | 0644 |

- At review start all five matched the brief and `SHA256SUMS`.
- At `2026-12-30 02:34:42Z` (while I was compiling the host tests) the binary was
  replaced: size `715952 -> 715864` B, new inode/mtime, hash `7c2c... -> 8c4ba0...`.
  Sources were untouched (mtimes still `02:32:10`, hashes unchanged).
- `SHA256SUMS` and `REPORT.md` still list `7c2c...`; the deliverable dir is now
  internally inconsistent. Someone/something rebuilt in place during review (not
  this reviewer; I only copied to `/tmp` for audit and compiled tests in `/tmp`).
- Current `8c4b...` binary was re-audited and is code-equivalent by every check I
  can run: **same GNU Build ID `1cd24cf48e7dde05043381f93fbebfbd59368e1f`**, identical
  ISA table/audit summary (below), same mode 0555 (only 88 B host debug/symtab delta;
  alloc sections identical per build-id).
- Remediation: restore the pinned `7c2c...` binary, or re-run the clean build,
  update `SHA256SUMS` + `REPORT.md`, and re-verify start==end digest.

## 2. ISA audit / ELF / strings

- Ran `audit_isa.py -v gfx1151 <bench>` (ROCm LLVM, CPU 6) on both the old `7c2c...`
  (02:33Z) and new `8c4b...` (02:35Z): exit 0, output **exact `diff` match** with
  `audit.log` in both cases:
  `wave32, zero spills, scratch and FP64 {'kernels': 50, 'images': 1, 'wmma': 0, 'bpermute': 415, 'bfi': 48}`.
- New rows present as expected:
  - `dsa_m1_splitk_attn_kernel<F16>`: VGPR 59, SGPR 29, LDS 16388, 0 bpermute/bfi.
  - `dsa_m1_splitk_merge_kernel`: 12/24/4; `dsa_m1_cp3_merge_kernel`: 13/19/0.
  - `w1fused_v2::w1_relu2_fused_v2_kernel`: 42/96/0, **0 ds_bpermute**, 10 bfi.
  - `dsa_m4_splitk_attn_kernel`: 58/26/16420; legacy M1/M4 unchanged.
- `ldd`/`readelf -d`: only `libamdhip64.so.7`, `libstdc++`, `libm`, `libgcc_s`, `libc`
  (+ HSA/drm/elf/numa/z/zstd indirect); no RPATH/RUNPATH.
- PII/path strings scan over binary + 4 sources: zero `/home`, `/Users`, `user`,
  `DSpine`, `research128`, `round-aa`, emails/keys/tokens/IPs. Debug comp_dir only
  glibc `/usr/src/debug/...`.

## 3. New M=1 Split-K kernels + integration

`dsa_m1_splitk_attn_kernel` (grid `(H/16, S) = (2,20) = 40` CTAs, 256 thr = 8 waves):
- Wave32 row mapping: 8 waves x 2 16-lane rows = 16 heads/CTA x 2 CTAs x 20 splits
  = full H=32 heads; trap checks warp32, dims, grid.
- Startup validation per split: `S>=1, 0<=n<=K, rows>=1, 0<=p0<rows, 0<=lo<=hi<=n,
  split0 lo==0, splitS-1 hi==n`; every `plan[k]` validated `pos in [0,rows)`,
  `mask==1u`, strictly ascending (including `plan[lo-1]` cross-split check), `pos<=p0`.
  Matches M4 validation with `m==1, low=0` (A32 M1 uses token-local query `past+t`).
- Tile loader identical F16/FP8-row/FP8-block decode/block index as M4; 16-lane DPP
  tree (`ror8,xor1,xor2,ror4`) + `splitk_step`/`splitk_combine` order identical to M4
  and to `splitk_dot`/emu. LDS store/read barriers both inside `for base` (uniform
  `cnt`), unconditional end-of-iter barrier.
- Epilogue writes state `[split*H+head]`, count `[split]` once (block x=0 tid 0) —
  valid because every row mask==1 so count==hi-lo==emu count. Empty split writes
  `{max=-inf,sum=0}`, zero acc, count 0, so `0xFF` poison is fully overwritten and
  merge `continue`s on it (`sum==0 && max==-inf`); all-empty -> `empty` error.
- Merge: 128 thr/head, 4 waves x 2 dims = 256 dims, same left-fold
  `splitk_join`/`combine` as M4; CHECK_COUNTS checks `c in [0,K]` and total `<=K`
  (alignment [split]); CP3 merges 3 rank states with counts skipped.
- Emu matches: `dsa_m1_plan_valid` + `dsa_m1_splitk_attn_emu` + merge_emu mirror
  kernel layout/checks; `dsa_m1_splitk_emu` returns attn invalid early, else merges.
- A32: `m1_splitk_plan` filters union plan per token inside exact M4 split buckets
  (`ucuts==b-b[0]` asserted) preserving order/cuts; `m1_splitk` = per-rank M1 Split-K
  emu + 3-rank CP3. Host test U=128 fixed-bounds: out/split/merged/count diffs **0**
  vs M4; A32 dense=0/1: `M1_M4_diffs=0`, `M1SplitK_M4_diffs=0`; U=2048 accuracy vs
  legacy <=2e-5; A32 GPU probe runs both M4 and M1 paths (with 9-row `past=5/M=4`
  fixture, rank1/rank2 dense exercise empty splits) into poisoned buffers and
  compares bit-exact vs host M4.
- Host/GPU launch wiring: M=1 Arm B uses plan/bounds from `build_dsa_ref_m1`
  (2048 rows, bounds `{0,103,...,1024,...,2048}`), `rows=2048, p0=2047`; Arm A
  legacy M1 same plan/rows. No fallback; errors surface via `d.errs` and
  `BENCH_TIMED_ERR`.
- Minor notes (non-blocking): merge count check has no upper bound on `S` (host always
  20/3); comment about State.out 8-byte alignment is slightly worded (State is 1032 B,
  always 8B-aligned, only 16B misaligned on odd indices — split float2 stores safe, same
  as M4).

## 4. Arm B W1 v2

- `spec.hpp` static_asserts v1/v2 `CompactRouteEntry/{Table}` size/align and all field
  offsets (0/2/3/7) identical; route builders are token-for-token identical (tests
  `memcmp` v1 vs v2 route 320 B, M=4 + M=1).
- `launch_layer_body` Arm B calls `w1fused_v2::w1_launch_fused` with identical
  arg order/types and cast of shared 320 B route buffer; Arm A keeps v1 unfused,
  zero bitmask-build launches anywhere in bench. Audit shows v2 fused 42 VGPR,
  0 bpermute.
- Host parity: M=4 & M=1 oracle `mid_diffs=0 active_diffs=0 force_diffs=0`;
  4096 `(scale,nibble)` decode/weight/fast mismatches 0 (incl. 0/253/254/255, nibble
  8->+0); activation tanh/squared-ReLU 16 specials + 4096 grid, 0 mismatches.

## 5. `sat_add_u32` / bridge / poison / budget / fairness

- `sat_add_u32` correct & sticky sentinel (`-1+x=-1`, carry saturate). Every diff sum
  uses it: `capture_arm` prep (3 terms incl. q), M4 mixer legacy/split (out+states+
  counts), M1 mixer legacy/split (out+split+merged+counts), GDP state+hist, W1
  active+force, bridge `(m+c)+gl`; count-size mismatch sets sentinel directly; local
  `c_diff` counted then saturated. `ab_direct_diff` all 7+1 mixer+2 GDP vectors
  saturated. `df.ok()` requires all zero + `dsa_max32<=2e-5`. Grep confirms no raw
  `+`/`+=` combines diff/sentinel values. Test cases cover 0+0, small, max-1,
  max, overflow, both sentinels, wrap-to-0, high overflow; combined bridge
  count+1/count-1/poison all `4294967295`.
- `poison_parity_outputs`: proj/latent/shared_in/q/mid/active/force/bridge masks+
  counts+glists/slot_out/shared_partial/shared_out/layer_out/shared_list/count/
  split/counts/merged/out/ranks/gdp_state+hist/gdp_out. Called before both parity
  arms and before both A32 GPU probes (lines 1263,1268,1346,1391).
- Bridge glist compare validates count==ref && <=G, prefix-only, sentinel on bad.
- Budget: `246,062,552 B` total = `234.66 MiB` (<240 and <256 static_asserts + runtime
  `limit_ok=1`); M1 reuses DSA allocations provably (`S*H<=S*N`, `S<=S*M`,
  `H<=N`, `H*D<=N*D`); `alloc_all` guard `allocated <= kGpuBytes`; host bound 32 MiB.
- Fairness: same 9 marks/8 stages both arms, same Q/KV/plan/rows; per-rep
  `setup_arm` + 64 MiB MALL flush + sync outside event window; alternating AB/BA in
  both warmup (`j^(w&1)`) and reps (`a_first=r&1`), median + min/max reported;
  M=1 Arm B attn+merge both timed, Arm A legacy timed; DSA mixer not AB-compared
  (numeric 1-ulp exp/DPP) but each arm bit-checked vs own canonical ref, Arm B
  `dsa_max<=2e-5` vs legacy, final residual checked vs arm-matched mixer ref.

## 6. Host tests (CPU 6)

Built exact REPORT flags (`-O3 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off
-fno-fast-math`, Clang + `-fdenormal-fp-math=ieee`, UBSan `-O1 -g
-fsanitize=undefined -fno-sanitize-recover=all`); all 3 builds 0 warnings/stderr, exit 0,
**stdout byte-identical** (`cmp` clean, sha256 `b2e5b3efda8f8323e36850d8ecc7ca8bee7fb33639599cb0819567df62800054`),
matches REPORT block line-for-line ending `HOST_TESTS_PASS`:
`M1_SPLITK ... out_diffs=0 split_diffs=0 merged_diffs=0 count_diffs=0 U2048_legacy_ok=1`,
`A32 dense=0/1 M1_M4_diffs=0 M1SplitK_M4_diffs=0`, `W1_V2_* 0`, bridge/sat sentinels
`4294967295`.

## Findings

- Blocking: **B-1** binary digest drift mid-review (`7c2c...` -> `8c4b...`); pinned
  hash/SHA256SUMS/REPORT stale for the on-disk binary. Everything audited passes, but
  the exact artifact identity in the brief no longer holds at end.
- Should-fix: none (code/ISA/host).
- Notes: if the on-disk `8c4b...` build is the intended one, simply re-pin
  `SHA256SUMS`/`REPORT` (and confirm same build-id); otherwise restore `7c2c...`.
  Containment: only this untracked report written; `/tmp` scratch removed.
