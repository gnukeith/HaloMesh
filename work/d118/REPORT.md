# Independent blind review: Y10 dead Pass-1 trim (pinned y10)

## Verdict
**KEEP / no correctness or protocol blocker found.** Source disposition: **accept Y10 as-is** for this
mechanism; minor non-blocking test/doc suggestions below. Not deployed/merged (review lane only).

## Inputs verified
- `pinned/y10/manifest.sha256`: sha256 `f17fe1c0506c20d61db0576af0c5767034011b764e0912ee3e51a11c0540a394`
- `manifest.sha256 -c`: **253/253 files OK**
- `candidate.patch`: sha256 `50affcf7d034bac69f3f7b73a5ebc7c10c11db42ce6a23211d7507779e73697b`
- Patch applied to a scratch copy of base == candidate byte-for-byte for the 3 touched files
  (`runtime/src/{dspine2.cpp,engine.cpp,runtime_internal.hpp}`); +58/+5/+3 inserted lines.
- Evidence: `work/d118/checks.log`, `checks.sh`.

## Source audit (candidate line refs)
1. **Staging / layout** (`dspine2.cpp:1771-1799,1826-1829`): `live_trim` iff `0<max_count<8`.
  2D copy `dpitch=trim_row_bytes(max_count)`, `spitch=full_row_bytes(8)`, `width=trim_row_bytes`,
   `height=bs` packs `[b*max_count+j]`; vals at `live_n*4` matches packet layout. `max_count==8`
   falls back to the old linear path; `max_count==0` impossible (batch.add/count>=1) and guarded.
   HIP arg order checked against `/usr/include/hip/hip_runtime_api.h:5530` (width<=dpitch/spitch;
   pitches/live_n offsets are page multiples). Sync keeps old `p1_n` count (no stall regression;
   comment accurate; threshold spin behavior unchanged).
2. **Merge spread** (`dspine2.cpp:626-820`): `out_row=(r + (r/period)*gap)*k_out`;
   `r=b*max_count+j`, `period=max_count`, `gap=8-max_count` -> `b*8+j` exactly; period==0 guarded,
   no div0, last row `(bs-1)*8+max_count-1 <= bs*8-1`, in bounds of `kDspine2MaxP1`. Applies to
   fast/nth/radix/ordered/unordered and high-id fallback paths; exact candidate order preserved
   (nth_element sees identical key sequence per logical row).
3. **Consumers exhaustive** (all `dspine2_merged_*` reads): slot0 `b*8+0` (`:1888`), sampled
   `prefix_lengths` `j<count[b]` (`:384-425/1845`), tail `pack_tail` `j<eff_max_count` for all b
   (`:1971-1991/1976`). `eff_max_count=max target_k <= max count[b] <= max_count` (greedy counts;
   sampled agreed target_k validated `<= count[b]` at `:1853`). Spine hop (`:241-254`) is before
   Pass-1 with default period/gap=0. No other readers (grep logged in checks.log). Stale j>=max_count
   rows are never consumed; stale test confirms 8->2->4->6->2 pin reuse exact.
4. **Rank symmetry**: wire length/layout depends on (bs, max_count). Under lockstep plan:
   `resolve_drafts` quotas come from broadcast `plan.slots[].token_count` (`spec.cpp:1260-1318`);
   non-deferred `propose_batch` recomputes same deterministic `plan_drafts` (same plan/sp/history/
   ema/backoff; external-seed slots emit no offer on every rank); verification `emitted/valid_rows`
   are agreed (cyclic exchange or identical gathered logits/host ops), so 3 ranks derive same max_count.
   No explicit runtime max_count handshake — deliberate (same as bs), but future quota skew desyncs;
   negative control `rank_skew` (max 3/4) hits strict wire len check -> E_PROTOCOL (`wire_mismatch=1`).
   Equal-length different-period skew (bs=1 max=8 peer vs bs=2 max=4) passes transport and changes
   slot mapping (tested map exact) — existing protocol already requires bs/batch symmetry.
5. **Preflight vs deployed protocol**: `fabric_preflight_mode` sets `1u<<5` (candidate only; base 0);
   `engine_connect_fabric` exchanges `{kCmdReady,mode_bits}` and **exact-compares** (`engine.cpp:1385`),
   returning E_PROTOCOL *before* `dspine2_init_caches`/fill_gate/any drafter collective. Readiness
   signature intentionally unchanged (preflight already gates both sides; no bit collision: bits0-3
   features, bit4 reserved, bit5 new, 7<<16 rev). Over-broad only in that non-dspine2 mixed builds
   also reject; harmless fail-fast with this policy.
6. **Errors/capacity/defaults/security**: capacity checked before copy (`p1_n>maxP1`) and again in
   allgather; 2D/linear/sync failure returns E_HIP via short circuit (same as base); `dspine2_allgather_topk`
   already_synced path skips re-copy. Header+def defaults match (0,0), existing tests/callers compile
   unchanged; spine hop identity. No untrusted input/arithmetic/overflow surface; `static_assert`
   float/u32 size; `live_n<=p1_n`.
7. **Performance (pass1 only, no hardware claim)**: bs=8 per-rank payload 512KiB:
   max 1/2/3/4/5/6/7/8 -> 64/128/192/256/320/384/448/512 KiB (8x..1x), merge rows 8->max*bs.
   Test scenarios aggregate old/new 4,718,592/3,555,328 B =1.33x (biased mix). **Zero win when any
   slot in the greedy/sampled subgroup requests 8** (max_count=8 -> linear old path, trim=1x); biggest
   win with `adaptive multi_k=2`, capped last-token offers, or short-count batches. Tail GEMM
   `snd_rows=bs*7` and `max_count>1` guard unchanged — next lever if desired.
8. **Maintainability**: small LOC, clear comment; only naming nit (`out_row_period/gap`). Patch adds
   **no unit test** for period/gap/2D stage; recommended add the 3rd-vs-4th-row spread case and
   max=7/8 boundary to `test_runtime`. Optional: use `live_n` for `sync_producer` spin threshold to let
   bs>8 trimmed batches use GPU spin (not required; current semantics safe).

## Executable test (`work/d118/y10_host.cpp`, `run.sh`, `extract.py`)
Production-bound CPU harness extracts exact candidate/base `dspine2_allgather_topk`,
`dspine2_merge_topk`, `dspine2_select_token`, `dspine2_pass1_prefix_lengths`,
`dspine2_update_greedy_active`, exact staging block, exact tail-pack block; shims HIP 2D pitch copy,
3-rank allgather strict equal-length, sync count/fail, poison pins. Host scalar build_distribution
(temp/topk/topp) + exact Rng/sample_distribution.
Run (`taskset -c4`, 800MiB vmem, 1 job): `./run.sh` -> **checks=1031 fails=0**.
Coverage: 13 scenarios bs1..16, mixed counts 1..8, kinds random/sentinel+NaN/ties+signed0/peaky;
3-rank equality; touched rows byte/order exact vs base for j<max; untouched rows stay poison;
5 configs x20 seeds consumer parity (1972 selects/460 tail steps, 8 distinct target_k values);
high-id fallback and bs1..8 x max1..8 spread sweep; stale 8->2->4->6->2 pins; copy/sync/capacity
errors; equal-len mixed-period map; single boundary loser `tk {1,1}->{2,1}` and draw changed
(`SINGLE_LOSER`), both base/cand identical.
Negative controls all caught (`run.log`): gap8(8192 diff), nospread(8192/4 sampler), linear_trim,
srcpitch=trim, valoff=p1_n, drop_last, drop_last_1x1, reverse_rows(78 sampler diffs),
prefix_to_8(st=-2), tail_extra(stale poison), prefix_maxcount({2,2} vs {2,1}), rank_skew(E_PROTOCOL).

## Limits / unresolved
- Host shim only (no HIP compile/HIP graph/launch timing; no GPU/transport hardware); timing not
  claimed. `hipMemcpy2DAsync` semantics validated from installed header not device.
- Real RDMA len-mismatch path could timeout/fatal rather than E_PROTOCOL; silent wrong only under
  equal-len period skew (needs bs/layout divergence; already unguarded elsewhere).
- build_distribution host equivalent, not production hot-set; merge order/select/prefix functions
  are exact source text so ULP/draw equality argument carries.
- Existing full `test_runtime` suite not run per role bounds; patch adds no runtime test.
- Residual risk: future quota asymmetry changes max_count -> packet len desync (no runtime assert).

## Digest
Artifacts hashes in `work/d118/digest.txt`; report sha256 printed separately. Key source/inputs:
patch `50affc...69b7`; y10 manifest `f17fe1...0a394`; test log `run.log` fail=0.
