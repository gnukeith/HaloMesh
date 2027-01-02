# D278 REPORT — sampled outcome vs diagnostic argmax in synthetic decisions

Owner `work/d278`, lock/core 2, one job. Coordinator F integration owner/consumer.
Repro: `bash work/d278/run.sh` → **rc=0, 43.6 s wall, 341,056 KiB peak RSS**
(includes baseline D263 rerun + all prior consumers). All inputs accessible and
manifest-clean at start; no missing input. `/etc`-free, no network/HIP/delegation/commits.

| input | evidence |
|---|---|
| `Q/d241`, `d242`, `d263`, `d253`, `d272` | each `sha256sum -c --quiet manifest.sha256` rc=0 |
| `d263/supplement.sha256` | rc=0 (`b3292029…`), 9 files |
| `d253/supplement.sha256` | rc=0 (`9c90f74c…`) |
| `d272/supplement.sha256` | empty file (`sha256 e3b0c442…b855`), noted not an error |
| `cycle/pinned/f20` | manifest `5f8cee64…e235a`, tree check rc=0 |
| `patch/d263_decision_framing.patch` | applies fuzz=0 to f20 candidate |
| `patch/d278_sampling_origin.patch` | **414 lines, 2 files**; dry-run + apply to F20+D263 exact hash match |

## Baseline reproduction (actual F20+D263 source slices)

Ran pinned D263 harness/verify unchanged in a scratch copy (`out/baseline`,
`logs/d263_baseline_verify.out`): **10192 checks/0 fail, blockers=6**, including all
three sampled blockers:

* `sampled_placeholder`: `prs=0, tok=[MAX,MAX,MAX], win=MAX, out=123` (all-sampled
  `HeadProjection::prepare` early-returns before filling `dec_picks`).
* `mixed_sampling`: row0 greedy `win=77/out=77`; row1 sampled `win=88/out=99`
  (argmax pick for every row because `head.greedy=true`, no outcome provenance).
* `sampled_rows` comparator: no origin/path, no sampled vs pick relation, no
  correction path; a greedy mismatch and sample mismatch look identical.

Actual source-driven harness also exercises `spec_greedy`, `spec_verify_mode`,
`verify_one_hot`, `Rng::next/uniform01`, `sample_distribution`, `filtered_rng`,
`inline_pick_batch`, real `build_decision`/`prepare`/`greedy_verify_picks`/emit
loops/`TokenSink::emit`/telemetry.

## Delta (`patch/d278_sampling_origin.patch`, on F20+D263)

Only `runtime/src/decision_capture.hpp` + `runtime/src/forward.cpp`.
`PickTrace` layout, sampler (`math.cpp`/kernel), collectives/wire are untouched.
`DecisionRecord` 336 → 360 B (`SampleTrace` 24 B), JSON legacy max 1060 → new max
**1137 B** ≤ `kMaxDecisionJsonBytes=1280` (raised from 1088 only to cover smp;
records with no `smp` evidence omit the group, so old D263 max stays exactly
1060 / 61 rows @ 64 KiB).

`smp` = `[origin, path, chosen_row, result, draw_id, draws, relation,
accepted_before, flags]`:

* origin `0 unknown / 1 greedy / 2 sample` (explicit call-site flag bit0).
* path `unknown|greedy_pick|greedy_accept|greedy_correct|greedy_bonus|
  sample_direct|sample_gumbel|sample_accept|sample_correct|sample_residual|
  sample_bonus|sample_sharded`.
* chosen row (`== in.row`), sampled result (`== out`), `draws` 0/1/2,
  `accepted_before`, flags bit1 prefill, bit3 rejected draft.
* `draw_id` = first **draw** tag (never seed/state; greedy/sharded/unknown=0):
  filtered → `Rng(filtered_rng(seed,step,seq,emit)).next()`;
  gumbel → `splitmix(seed ^ counter*gamma ^ rank<<48 ^ result)` (exact kernel h);
  lossless/onehot spec → `verify_one_row` vrng first `next()` (residual keeps
  first accept draw, `draws=2`).
* `relation`: recompute complete merged pick (`prs=7`, 3 tokens, finite scores,
  winner+rank match); complete → equal/unequal vs `result`; no pick → `no_pick`;
  missing rank/inconsistent/placeholder-winner-spoof → `partial`, **never
  equal/unequal**. Placeholder pick fields stay untouched (no invented ranks).
* `build_decision` fallback row≥`dec_picks` now explicit absence (no fake merged pick).
* All trace work gated by `dec_capture_on`; ordinary path bytes identical.

## Observed tuples (delta, actual emitted frames; org,path,draws,rel,acc)

| case | observed | note |
|---|---|---|
| `plain_decode` | `(1,1,0,1,0)` draw=0 | greedy equal |
| `greedy_unequal` (picks forced 88 vs pick 77) | `(1,1,0,2,0)` | greedy unequal, no fake sample |
| `mixed_sampling` row0/row1 | `(1,1,0,1,0)` / `(2,6,1,2,0)` | 77=77; 88≠99 separated, draw `3616…` |
| `mixed_sampling_equal` row1 | `(2,6,1,1,0)` | sample equals argmax, draw differs by result |
| `sampled_placeholder` | `(2,6,1,3,0)` draw `7221…` | prs0/winMAX kept; rel=no_pick |
| `sampled_filtered` | `(2,5,1,3,0)` draw `00ce…` | top_k=5; tag == actual `filtered_rng().next()` |
| `sampled_onehot_correct` | `(2,7,1,3,0)` / `(2,8,1,3,1)` flags row1=9 | accept then onehot correction + rejected |
| `sampled_onehot_bonus` | `(2,7,1,3,0)`,`(2,7,1,3,1)`,`(2,10,1,3,2)` | accept, accept, bonus |
| `sampled_lossless_correction` | `(2,9,2,3,0)` flags=9 draw `3594…` | reject + residual second draw; tag == vrng first next |
| `sampled_lossless_accept_bonus` | `(2,7,1,3,0)` / `(2,10,1,3,1)` | accept draft + bonus; distinct emit tags |
| `sampled_sharded` | `(2,11,0,3,0)` draw=0 | kernel path honest unknown draw |
| `cancel_reject` | `(2,6,1,3,0)` draw `9b37…` | cancels=1, interrupted refused=1, decision seq7 kept, none seq9 |
| `unknown_origin` | `(0,0,0,1,0)` draw=0 flags=0 | explicit unknown, complete pick equal |
| `partial_pick` (prs=5, win77==out77) | `(1,1,0,4,0)` | partial not equal |
| `spec_bonus` row3 | `(1,4,0,1,3)` | greedy bonus acc=3 |
| `spec_correction` row1 | `(1,3,0,1,1)` flags=9 | greedy correct + rejected |

## Verification and preserved checks

* Delta harness: **5655 C++ checks/0 fail**; verifier **14671 checks/0 fail**
  including 22 tuple cases, 11 recomputed draw-tag cases, independent pick
  completeness/relation on every row, 165/120 cold/cached, 37 diag nontop,
  cross-owner/stale/missing-rank negative controls. Remaining blockers = 3
  pre-existing out-of-scope: nontop shard_chk (D241), zero-peer (D272), tail chain.
* D263 controls on D278 headers: **139/0**; D263 fixture JSON **26/0** (legacy
  max 1060, boundary 61 rows exact 65536, refused 65537 v1) — original bytes kept.
* D278 smp framing controls: **551/0** + JSON **11/0**; new max 1137≤1280;
  exact 65536 (57 max-smp rows, schema v2), widen 1 digit → 65537 refused marker
  `{count:57,need_bytes:65537,limit_bytes:65536}` v1; atomic render cap need→0
  untouched/need+1→need; disabled hostile smp note == pure ordinary bytes.
* Ordinary S=1/8/16 + prefill + cancel + stop baseline==delta byte-identical
  `9fe34897…f8d22` (16,781 B).
* Prior consumers pinned: D242 host_control delta **7772/0**; upstream
  telemetry **108440/0**, f10 **173/0**, step_profile **28/0**; D236 v5
  fixture `verdict=clean capture_validity=valid`; D272 adapter+verify on D278
  header **286/0**, mutation **20/0**.

## Fixture for coordinator F (`out/fixture/`)

`rows.jsonl` 27 normalized rows (origin/path/chosen_row/result/draw_id/draws/
relation/accepted_before/flags + pick.complete/winner/prs/out/seq/step) with no
seed/full token vector; `frames.jsonl` 17 raw v2 frames; `README.md`;
`manifest.sha256`. `out/delta/adapter_trace.jsonl` records explicit adapter
origins (forced flag included). Consumer rule: treat `prs!=7` as no pick; accept
placeholder only when `origin=sample && relation=no_pick`; use `draw_id/draws/
accepted_before/flags` for accept-vs-residual correction.

## Cost / uncertainty / gaps

L2 extracted-source + L3 host; no HIP build/real weights/target. Per emitted row
conditional 24 B trace + 9-number JSON group (~61-77 B); zero engine heap;
ordinary path adds only `dec_capture_on` branch. Gumbel tag matches kernel
`splitmix` algebra; hardware kernel execution not run. Sharded residual/accept
sub-path + GPU draw tag not host-visible → path `sample_sharded`, draw 0 (honest);
D272 peer completion still owns partial relation; tail/nontop remain others’ scope.

## Named next test for F

Apply D263 then D278 patch to F20 candidate; merge, compile/run upstream tests as
above; update D241 verifier mapping to parse `smp` array and replace sampled
blocker acceptance with `origin/path/relation/draw` tuple checks from
`out/fixture/rows.jsonl`; reject rows where `prs!=7` yet `relation=equal/unequal`.
Then re-run cold/cached 165/120 and D253 event tape with `sample row` join key
`(run,emitted,emitted_in_run,chosen_row)`.
