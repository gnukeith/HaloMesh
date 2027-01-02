# d154 blind C review — split prefill latent rows (mc6)

## Disposition (exact pinned revision)
**PASS on ABI, ownership/lifetime, slot mapping, masks/errors, bounds, lossless
identity and validation order. No source-blocking correctness defect found.**
**Conditional follow-up:** patch adds **zero tests**; add a targeted split-plan/
index/sentinel/row test (like d154 harness) before deploy. **No speed claim and no
deployment approval** (CPU/L2 evidence only; HIP build/parity/timing unrun here).

## Input integrity
- `candidate.patch` `6e2817f79c140947410aae2fc3e92980b188061210267bb2586253bc882825a1`
- `manifest.sha256` `8654ac417e2734673d99449ddd86a4fb74b50e62c8f70e6202d4d01b3c983295`
- `sha256sum -c manifest.sha256`: **254/254 OK** (`manifest_check.log`).
- Forward replay from base with `patch -p1`: 9 files, `diff -ruN` vs pinned
  candidate **0 bytes**; reverse from candidate `patch -p1 -R`: 9 files, diff vs
  base **0 bytes** (`verify_inputs.log`, replay diffs).
- Host flags `-std=c++20 -O3 -DNDEBUG -D__HIP_PLATFORM_AMD__ -Wall -Wextra
  -Werror -fno-fast-math -ffp-contract=off`: `runtime_internal.hpp` probe and
  full `forward.cpp -fsyntax-only` clean (0.96 s, 291 MiB RSS). No HIP/kernel
  build run (rule).

## What changed / formal trace
- Existing C ABI `hm_attention`/`hm_sparse_mla` untouched: `halomesh_kernels.h`
  unchanged; `sizeof(hm_attention)=128`, `gather_bytes@120`. New C++-only
  `halomesh_kernels_internal.h` adds `{const hm_bf16 *kv_hi; uint32_t split;}`
  + `hm_sparse_mla_split` (`visibility default`; runtime.map still localizes
  everything except `hm_engine_*`). Kernel wrappers `attention<Split>,
  attention_heads<16/32,Split>, attention_prefill<Split>` all updated; grep found
  no stale call sites. Split=false `attention_row` folds to `cache + k*512`.
- Validation order in `hm_sparse_mla`: `valid_attention` is exact conjunction of
  old predicates, including tree short-circuit `tree_start<=n && n-tree_start<=16
  && m<=16`; split entry adds `kv!=null`, no pages/gather, `kv_hi!=null`,
  2-aligned, `kv_split<=p.n`. `p.n<=INT32_MAX` makes `int(kv_split)` and
  `k-split` nonnegative/safe. No new fallback: all gated cases use old path.
- Plan/lifetime (`forward.cpp` only in else-if `cnt>1` after shared path fails):
  - `split.use` => `overflow>0` => `n_run > kSoloKvWidth-win_span` =>
    `win_span+n_run > kSoloKvWidth` => `defer_window_shared` is **false** even
    with tier1=true; `window_tmp[0..win_span)` always built, prefix copies happen
    before split, ring update independent. Proved in all 1,214 use shapes.
  - `kv_hi = tmp_bf16[0..overflow*512)`; `idx_hi` starts at
    `overflow*512*2 = overflow*1024` (4-aligned), end `overflow*1028 <= 64 MiB`;
    max overflow **65280** (65280*1028=67107840, leaves 1024 B; +1 fails).
  - Dense bank/map `win_span+dense=split<=164000`; overflow map `<=65280`.
    `slots=win+dense+overflow=win+n_run`, all indices `<slots`; `pa.n=slots`,
    `pa.width=batch.stride<=640`. No stale read: every window/dense/overflow
    row + map entry rewritten per layer; per-chunk `attn_idx_batch` reuse is
    stream-ordered; `e.tmp_bf16` overwrites (`idx_wproj` before, `apply_wo_a`
    after) are same-stream ordered; dual lane has private tmp copy; serial
    `second` bank half is distinct. `tag.update` unchanged; `selected&&reuse`
    per-batch fallback unchanged. `e.owner` (distributed lane) excluded;
    `second` lane allowed (own half).
  - Build/index/page mapping: global window slot `lo-w_start+col`; dense map
    `win+j` for group `j`; overflow `split+o` for group `dense+o`; groups/page
    table/source offset identical to `gather_latent`/per-batch. Window index
    order per row is strictly ascending absolute position; pick order = topk
    order, so attention column order/arithmetic is identical; slot numeric value
    is not used in math. `group>=available` mask agrees with shared path and
    only differs from per-batch on non-causal picker (measured below).
- Kernel check: `k_attn_kv_split_build` 1 block/row, `idx_hi[o]=split+o`,
  `unpack_window_row`/deferred `gather_latent` exact; `k_split_kv_indices`
  rejects only selected `-2`, maps missing `-1` to skip; `attention_row<true>`
  selects bank at `k<split` and `hi[k-split]`, used by scalar/heads/prefill;
  `same_attention_keys` stays false for adjacent prefill rows (window indices
  shift by 1 in both routes). Error returns map !=OK to `HM_ENGINE_E_HIP` like
  old path.

## CPU evidence (`review_test.cpp`, actual candidate headers)
Compile `-O2 -Wall -Wextra -Werror`, one core/taskset 2/flock, limits:
- **Plan scan**: 8,040 requests, 1,214 uses, 2,242 usable-but-gated; every use
  satisfies exact field formulas, `batch_rows=513*cnt+127*chunks`,
  `2*split_rows<=batch_rows`, tail<=64 MiB, selected==false, total_width>solo
  (window_tmp forced). Exact 2x point `p0=327416,cnt=640` uses `<=`; strict `<`
  mutant caught. Flag rejects (graph/multi/distributed/selected/!prefill/!align/
  cr!=2), count/p0/max boundaries, win=0/>solo/wrap, maxfit 65280/+1 all pass.
- **Differential** (modeled baseline `k_attn_kv_build_batch` + split build/index):
  29 active shapes × 5 topk modes (identity, reverse, dense-boundary mix,
  duplicate/random, invalid `/0x80000000`) = **145 runs, 0 mismatches over
  218,316,800 columns** (window/dense/overflow/absent-page/malformed `-2`/
  duplicates); `picks=null` identity equals topk identity; early direct
  window/shared-index comparison **90,240 cols 0 diff**; exact future pick
  diverges only as intended (split -1 vs baseline group).
- **Row boundary**: split=0/3/7, cache/hi row contents exact; `k<=split` mutant
  caught at k=3 (1).
- **Controls**: plan gain3=515, kv-only mem=20, selected=1843, prefill=1843,
  align=1843; index window+1=16384, tbase dense+1=10880, map+1=21888,
  no-avail mask=65536, t>=513=128; all nonzero. `RESULT checks=473,581,637
  fails=0 PASS`.

## Cost / reachability (defaults: stable=1, tier1=0, selected cnt<=256)
- Per-layer launches: baseline `2*chunks` (build+attn per 64-row batch) →
  split `1 + 2*chunks` = **+1 launch/layer** (cnt640 20→21, 1024 32→33,
  4096 128→129); materialized rows 9–12x lower for big chunks, 2.55x at
  p0=409600,cnt1024. Host plan loop ≤64 LongKvBatch/layer; attention work same
  plus per-key select/two address streams (unknown wall cost; L2 only).
- Target 409600 chunk `p0=405504,cnt=4096`: `win=4223,dense=159777,ovf=45023,
  slots=209023`, rows 2,109,376→209,023 **10.09x**, tail 44.14 MiB, +1 launch.
  `p0=409600,cnt=1024`: **2.55x**, tail41.63MiB. `p0=409600,cnt=4096`: 9.99x.
- Default short continuation: cnt≤256 selected path unchanged (no split);
  p0=409600 min split count **801**; p0=327168 min **640**; 257..640 falls back
  after gate (no extra device launch). `stable=0` (KV_UNPACK_REUSE=0) same
  gain-gated; ≤512 no split at 409600.
- Coverage: count4096 chunk grid (every4096) split p0 **319488..442368**
  (31/256); 409600 prompt (100 chunks) = last **22 chunks (~90k tokens)**;
  p0≥~450k / 520192+ **falls back layout-mem** (overflow>65280). 1M context
  upper half unsplit; 409600 target covered.

## Findings
1. **Tests (must add, non-code-blocker):** patch adds none; existing suite has no
   split plan/layout/index/row/sentinel/tail-cap assertion. Add d154-style unit:
   exact2x/65280, boundary row, malformed only-if-selected, future mask.
2. **Coverage ceiling (design limit):** tmp tail fits only ovf<=65280 ⇒
   ~p0≤447k for cnt4096; >450k falls back to 2.1M rows/layer. If 512k/1M
   prefill matters, next lever is chunk-streamed tail / reuse window request
   rather than fixed 64MiB all-tail. No regression vs base.
3. **Dead/minor:** `SplitKvPlan.batch_rows/split_rows` diagnostic-only outside
   plan; `graph/multi` fields always false at sole call (intentional testable
   predicate); `o>=overflow` guard unreachable for grid; `scratch_aligned` only
   4B (workspace is 256B). Harmless; no delete required.
4. **Unmeasured:** no HIP timing/parity; extra select may cost on gfx1151,
   Split=true doubles attention kernel instantiations (code size/I-cache). Run
   L4/L5 chunk parity (greedy+samples) and matched TTFT/prefill before deploy.

## Reproduce
```
cd work/d154
./verify_inputs.sh                # manifest+forward/reverse (writes logs/diffs)
./run.sh                          # flock core2 compile+run harness -> run.log
# separate host syntax check:
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/mc6/candidate
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 taskset -c 2 \
 g++ -std=c++20 -O0 -fsyntax-only -DNDEBUG -D__HIP_PLATFORM_AMD__ -Wall -Wextra \
 -Werror -fno-fast-math -ffp-contract=off -I$C/runtime/include -I$C/runtime/src \
 -I$C/include -I$C/transport/include -I$C/hip $C/runtime/src/forward.cpp
```
Artifacts: `review_test.cpp`, `run.sh`, `run.log`, `verify_inputs.sh`,
`verify_inputs.log`, `manifest_check.log`, `replay/`, `PLAN.md`, `REPORT.md`.
