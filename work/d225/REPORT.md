# D225 · integrated decode caller replay — one forced rejection, three ranks

**Deliverable to A.** `caller.hpp` is a transplantable 3-rank host caller:
`Replay::init(cfg)` / `Replay::step(StepInput, StepStats, wall_ns)` runs
H batch -> production `propose_batch`/`plan_drafts`/`draft_cap` -> owner
`StepPlan` + `plan_build_words` -> peer `plan_parse_words` -> entry `Gate`
(canonical descriptor before draft/device) -> `resolve_drafts` -> y20
`dspine2_merge_topk(unordered)` -> `dspine2_pass1_prefix_lengths`/
`dspine2_update_greedy_active` + `dspine2_select_token` + slot0/tail
`dspine2_agree_error_and_payload`-shaped exchange -> `spec_verify_mode` +
`greedy_commit_count`/`verify_one_hot`/sparse-Q residual loop ->
`spec_valid_rows`, V journal/window restore, comp snapshot+replay,
`SpecPages` rollback, `eng_hist` rollback, predecessor/commit ->
H `batch_token_callback`/`apply_track`/`commit_slot_emitted` track. Controls
are ordinary sequential (fresh target stream + state oracle) and stock
full-packet (gate off, same 131072/524288 B wire per step). `d225.cpp` drives
the matrix/negatives; `extract.py` binds y20 manifest `8d4acbe2...`/patch
`f8d39674...`, base v8 merge, V and H slices with `#line`.

Run: `bash run.sh > results.txt` (lock 3/core 3, builds in `mktemp`, removes it,
checks `inputs.sha256` before/after; g++ + clang++ release, normalized diff).
`results.txt` ends `digest=3b333d6f3bd2a74d checks=6542 failures=0`; clang++
line identical. clang `-O1 -fsanitize=address,undefined -fno-sanitize-recover=all`
run also ended `checks=6542 failures=0` same digest with empty stderr.

## 1. What is simulated, and where the board is

* **Mock device projection only**: per rank shard `[0,43104) / [43104,86208) /
  [86208,129280)`, top-1024 ids/values; rank 2 shard owns the true-stream peak
  (score 30 vs -200) so a single rank's row is the decisive candidate and a
  swapped request order changes the merged row. Target logits are 129280 floats
  with peak 30, rest -200 (0.0/1.0 double mass); greedy argmax, filtered
  `sample_logits(top_p=.95)` and unfiltered `build_distribution` all exercise
  the real pixels. Target true stream `T(seq,m)` is independent of drafts:
  drafts are `T(emitted+j)` except `wrong_token` at the forced miss; bonus/EOS
  follow the same `T`. Ordinary sequential replay emits exactly `T(0..M-1)`.
* **State model** (per slot): 40x128x528 ring, real `[layer][576]` journal rows,
  `[3][2][2][512]` comp parity slices, 8192 page table + 128-token logical page
  markers, `eng_hist[3]`, predecessor, history, emitted/processed, H track.
  Page hash covers only committed positions (< processed) because V keeps
  rejected-suffix in-page records as stale dead bytes (the exact behavior that
  made raw page hashes fail first; fixed by filtering, not deleting writes).
* **Gate** (`Gate::decide`): 3-way canonical descriptor words
  (`step,greedy,active,batch shape,budget,suffix/cum bits,per-slot
  seq/slot/pos/anchor/count/prev/picks/slot_max_drafts/sp`) + terminal status;
  exact words/terminal/status equality needed; sorted-error precedence
  (smallest nonzero); timed rendezvous (25 ms) for missing participant; one
  record per rank (`4*W+8` B). Rejects before `entries++`, projection, merge or
  packet. Inner `dspine2_agree_error_and_payload` equivalent is a separate
  timed ring (owner payload wins, payload equality audited) so stock
  owner-policy can exhibit partial entry without hanging.
* **Counts charged**: draft offer/target_k, rows, full packet
  `rows*1024*8` per rank, hypothetical trim `bs*max_k*1024*8`, plan words
  `4*words*2`, gate desc, inner exchanges `3*(4+payload)`, journal save
  `40*528/row`, restore `min(rej,128)*40*528`, comp `24576+replay`, pages,
  rollback slots/rows, callbacks/events/terminal/task state, full step wall and
  per-stage thread times. Unknown stages printed as unknown, never zero.

## 2. Preserved original failing case (agreement wide, literal history)

`orig_wide` = S=2, K=2 (`dspine2_k=8,multi_k=2,max_active=3,min_cum=.30`,
suffix 128), full `409600+` history, 15 commit steps `/222231122321212/`,
then one probe admission. All 8 rounding assignments (bit0/1/2=rank0/1/2 U else N):

```
bits modes stock(offers ent status)              gate(offers ent status)   gate bytes
0 NNN 1/1/1 1/1/1 0/0/0 (pass)                    1/1/1 1/1/1 0/0/0         612
1 UNN 2/1/1 1/0/0 0/9/9 (reject)                   2/1/1 0/0/0 9/9/9         220
2 NUN 1/2/1 1/1/1 0/0/0 (pass)                    1/2/1 1/1/1 0/0/0         612
3 UUN 2/2/1 1/1/0 0/0/9 (ORIGINAL FAIL)           2/2/1 0/0/0 9/9/9         416
4 NNU 1/1/2 1/1/1 0/0/0 (pass)                    1/1/2 1/1/1 0/0/0         612
5 UNU 2/1/2 1/0/1 0/9/0 (reject)                  2/1/2 0/0/0 9/9/9         416
6 NUU 1/2/2 1/1/1 0/0/0 (pass, shorter owner plan)1/2/2 1/1/1 0/0/0         612
7 UUU 2/2/2 1/1/1 0/0/0 (pass)                    2/2/2 1/1/1 0/0/0         612
```

Stock UUN matches the pinned `agreement/base-g++.log` wide-owner row exactly:
`offers=2/2/1 entered=1/1/0 status=0/0/9`. Gate turns it into `0/0/0,9/9/9`
in 58 µs; stock's partial wait is 100 ms per absent round ×2 = 200 ms. NUU
(owner narrower, peers wider) still passes gate with plan depth 1 — descriptor
compares granted batch shape not local offer, matching agreement narrow.

`out-of-order` (S=2,K=2,greedy,suffix=0, rank2 swaps req0/req1):
stock `ent=1/1/1 status=0/0/0 emitted=2` (clean all-accept emits 6; swapped
drafts turn both slots into row-0 corrections, silently) vs gate
`ent=0/0/0 status=9/9/9 emitted=0 gate_bytes=612`. `inner_rounds=2` stock,
`0` gate; inner payload equal across ranks (all share merged row), failure is
per-seq assignment -> target miss, caught by stream/oracle checks.

## 3. Matrix (351 positive steps, ordinary sequential + stock controls)

* `am`: every S∈{1,2,8} × K∈{2,3} × {greedy,1hot,sparse} runs all-accept,
  miss at 0..K-1, accept; every slot stream == sequential `T`, every callback
  event/index/flags identical across ranks, every per-step & final state hash
  == fresh sequential oracle; stock streams/packet equal candidate, gate=0.
  Example S8K3: `tokens=176 bonus=32 corr=24 rb=24/48 cb=176 pkt=11010048`.
* `rag`: ema {3,1.6,2} pattern gives `draft_cap` 3/1/2 -> plan counts
  `2..4` (K3) / `2..3` (K2) every step, misses at per-slot ragged positions;
  S8K3 `tok=57 bon=16 cor=8 rb=8/15`, all exact vs sequential.
* `clip`: max_tokens=K+2; step1 spec K+1 rows all accept, step2 owner plan
  becomes plain 1-row decode (no spec drafts, `plan.spec_verify=0`), 1 token,
  task `length`; S8K3 `tok=40 ent=0/0/0(last) plan=1..1 terms len`.
* `eos`: fresh per p=0..K (draft rows + bonus row), S1/2/8 ×K2/3×3 modes:
  `tokens=S*(p+1)`, `eos_stops=S`, last callback flag has FINAL bit, term
  `stop`, rollback `S*(K-p)` except p=K zero. E.g. S8K3 sparse p0
  `tok=8 rb=8/24`; p3 `tok=32 rb=0/0`.
* Totals: `tokens=3474 bonus=714 corr=390 eos=231 rb_rows=990 callbacks=3474`
  (plus stock and EOS/clip counted in 351; digest covers all).
* Mode selector unit: Greedy/OneHot/Lossless(sparse,dense)/Missing, plan
  words roundtrip + bad total/magic reject, `spec_verify_plan` clip/context,
  `greedy_commit_count` miss/eos/limit, `verify_one_hot` bonus/eos.
* Callback/task: sink close at slot0 index1 -> step OK, slot0 `err-sink`,
  slot1 active, 3 tokens still streamed, events=6, `sink_rej=1`; bad index at
  slot0 idx0 -> all ranks status9, all terms err, 3 events, rank states equal
  (rank-local state advanced). Missing rank2 -> present `9/9` entries0,
  timeout=1, 25.1 ms wall (<300 ms bound), no hang.
* Merge: 7 shapes (rows 0/2/8/64, k=40/1024, out=40/65/500/1024; NaN/±inf/
  ±0/subnormal/sentinel/high-id rows) `cells=80616 mismatches=0` y20 fast vs
  base v8 generic unordered. Same-shape host median (61 reps, rows64 k1024
  out1024): y20 `314.2us` vs base `1457.2us` (`4.64x`), separate from caller.

## 4. Measured host cost (g++ 16.2.1, `results.txt`; not device time)

Per-rank-per-step thread-time over 351 steps (3 ranks overlap; wall separate):
propose 32.3us, plan 0.84, plan_wire 0.85, gate 57.4, mock proj 18.9, packet
400, merge 269, select 64.2, inner agree 2054 (condvar/rendezvous dominates,
includes zero-copy 3-thread synthetic; only 4 ms→100 ms timeout affects
partial only), target logits 67.7, verify 7900 (129280-entry dense/one-hot
scans ×3), rollback 2.9, commit/cb 7.3. Whole-step wall avg `12.11 ms`
over the 351 positive steps (4.25 s wall inside the step loop; process wall ~59 s includes
2 compiler builds, orig/control runs and merge timing).
Bytes totals/351 steps: full packet 710.8 KB/step (3 ranks, rows=bs*8 always),
hypothetical trim 227.9 KB, plan wire 1.78 KB, gate desc 625 B, inner 564 B,
journal 268.6 KB, ring restore 59.6 KB, comp restore 38.8 KB. Stock/candidate
packet & plan bytes identical (gate only adds 612 B when pass, 220-416 B on
reject at S2). Full `run.sh` g+++clang++ ~59 s on core 3, no warmup/exclusion.
These are host rig numbers; no model speed inferred.

## 5. Gaps / uncertainty and next handoff to A

* Unknowns: target GEMM/attention/MoE/head + logit allgather/readback, real
  dspine2 tail GEMM/spine/SWA, FP32 comp_state arithmetic, Engram NVMe/cache,
  HIP launch/sync, transport latency, tokenizer/text callback (token-id mode),
  sampled-law frequency, in-flight cancel/resume races, long ctx > window and
  true 409600-step endurance. Projection peaks are synthetic; merge byte/timing
  is host only. Unfiltered `sample_row` Gumbel one-hot path is not in the matrix
  (lossless unfiltered uses build_distribution/residual; one-hot uses filtered
  sample_logits).
* **A integration**: copy `caller.hpp`'s `Gate::decide` descriptor +
  `dspine2_draft_batch` wrapper + `verify_commit_slot` rollback/H track; wire
  actual `dspine2_draft_batch` in place of `dspine2_mock` and actual
  `verify_one_row`/`window_restore_span`/`SpecPages`; keep gate submission on
  local pre-error so terminals meet peers. **D220** should marry this call table
  with its reachable `k_per_rank,k_out,rows` transition table; next named test
  after D220: 1 real-shape `plan_build_words`→`resolve_drafts` step with actual
  merge and `verify_one_row` on pinned y20, then native single-step A/B.
