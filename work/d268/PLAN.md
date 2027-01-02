# D268 PLAN — Y21 reachable caller with the actual verification loop

Owner `work/d268`, lock/core `0`. Inputs are read-only: `Q/d225`, `Q/d247`, `Q/p8`,
`Q/d230`, `Q/a154` (Q = `.../cycle/compare-v1`), `V=../reference-v8/kernels`,
`H=../reference-v8/control-plane`, and pinned `cycle/pinned/{y21,y20}` (y21 manifest
`a52b7fdd24c1ecadf0aaec499d22e0f3a5d6f1506e8d46633e5fa1af31651a17`, patch
`1e60300649ac8ec1f445ba2e8c7e57db80c01cb083722910a0bcaf0cb61f0167`; y20 manifest
`8d4acbe2ecc0dee8768435ad846d61fd8ce0e0d446a82f07952c72d67cbca1e1`). No devices,
HIP/Rust builds, network, weights, other workspaces, delegation, or pinned edits.

## Current path / cost to attack

D225 supplies a 3-rank host replay of one decode step with a source-bound plan/selector
slice, but its verification loop is a transcription of `forward.cpp:3123-3201` that
misuses forward's `mix64` (x += gamma) instead of `spec.cpp:12-19`'s `mix64`, omits the
dense-Q branch, and pins y20 merge (`dspine2_merge_topk` without `max_depth`). Y21 adds
D230's bounded-depth skip (`max_depth=max_count`). D247 exposes the reachable H-planner
cases (ordinary: no spec; runtime defaults: active<=3 only, depth 2; explicit K3+active8:
depth 3 at bs=2..8; S=1 adaptive bypass reaches dspine2_k=8). The host stages are all
L3 CPU-only; device target GEMM/attention/MoE/head, logit readback/gather, RDMA latency,
real DSpine2 tail, FP32 compression arithmetic, Engram/NVMe, HIP launch/sync, tokenizer
and client receipt remain unknown and are labelled unknown, never zero.

## Work to remove / replace

- Replace D225's verification transcription with the verbatim `verify_one_row` lambda
  extracted from `V/runtime/src/forward.cpp:3133-3201`, invoked through a source-bound
  wrapper for every lossless verification row (sparse and dense Q, bonus row, EOS/miss).
- Extract and actually call `plan_build_words -> plan_parse_words -> resolve_drafts` and
  the real `run_drafts`/`run_drafts_budgeted` path on the pinned y21 candidate; no mock
  copy of run_drafts_budgeted.
- Move `dspine2_mock` to y21 `dspine2_merge_topk(..., false, max_count)`, preserving
  poison in dead rows; retain extracted Y20 (`..._y20`) and original v8
  (`..._v8`) merge controls in the same binary.
- Reuse D225's mock device projection only (synthetic rank-shard top-1024 rows), never
  invent a device, hardware speed, or stronger proposal. Zero timing claims for device.

## Assumptions / invariants

- Source extraction is pinned by sha256 manifest checks and exact first/last-line
  anchors; only type-boundary renames `Engine& -> Fixture&`, `DraftRunner& ->
  FixtureRunner&`, and symbol suffix renames for controls are applied.
- Mock target rows are peak 30 at `T(seq,m)`, rest -200; greedy, filtered and sparse-Q
  paths remain exact to source arithmetic. `T` is deterministic and independent of
  drafts; ordinary serial emits `T(0..M-1)`.
- Synthetic 409600-token histories are pairwise distinct per sequence (hash-checked),
  wrap `TokenHistory` capacity 65536 through the real append/index path, and are cached
  once per sequence then copied, never silently shortened.
- Forced cases: all accept, every-first miss (draft 0 all slots), one slot cancel,
  EOS at first token and bonus, and explicit no-effective-proposal (no offer / cap 0).
- Comparisons vs incremental serial: exact committed state hash (ring, comp, pages,
  eng hist, pred, processed/emitted/finished, history end/tail, callback track, term),
  per-token committed KV row/history entries, callback order/index/flags, rollback
  accounting and rejected-suffix restoration. Adaptive EMA/backoff is proposal state,
  reported separately, not part of committed serial output state.
- Draw order recorded by exact seed/branch/word count and reconstructed Rng words;
  physical per-rank order compared across ranks and canonical row order. Serial
  consecutive-ordinary draw coordinates (A154: S+i, e+i) are also compared; a mismatch
  is reported as a failing obstruction, not hidden.
- Host cost instrumentation covers every host stage, mock wire bytes (plan, gate,
  inner, packet, plan words), copies (projection, packet, merge output, target logits,
  journal, ring/comp restore, plan/parse, gate/inner) and time from step start to first
  delivered callback event and per completed token. Unknown costs stay unknown.

## Hypothesis / rival / falsifier

Hypothesis: with Y21's `max_depth=max_count` selector and source-exact `verify_one_row`,
all D225 6542 checks still pass, the new 409600-history workload arms (ordinary,
speculation defaults, explicit K3 active8; S=1,2,3,4,8; greedy/filtered/sparse) match
incremental serial on tokens, per-token state, callbacks and rollback for accept, first
miss, cancel, EOS and no-proposal cases, and Y21/Y20/v8 controls agree on live rows.
Rival: the existing V verification draw coordinate (`plan.step_id`, `emitted+r`) cannot
match consecutive serial ordinary draws for multi-token/bonus rows (A154), so a strict
serial draw-order comparison fails even when token/KV state matches.

Minimal disproof: any mismatch in live merge outputs across Y21/Y20/v8, any state/
callback/rollback difference vs serial in a non-error forced case, any wrong expected
plan depth (ordinary/1, defaults S1=9,S2=3,S3=3,S4=1,S8=1, K3active8 S1=9,S2..8=4),
or a serial-consecutive draw key mismatch where the contract requires equality
(report exact witness and counts).

## Exactness / independent validation

- g++ and clang++ release `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
  -ffp-contract=off`, one core/lock `0`, `ulimit -c 0 -f 16384`, output folder as TMPDIR.
- Legacy D225 suite retained first (check counter recorded at section end); new matrix
  and failure checks follow. All expected counts derived from source, not fixture.
- Negative controls: wrong-order six-to-two witness, missing rank, sink close, bad
  callback index, malformed plan words, invalid merge depth/limit behavior, and
  source-bound failing draw-order witness if present.
- Save `results.txt`, `manifest.sha256`, hashes of inputs; build dir removed.

## Conditional end-to-end opportunity / counterargument

Only if the reachable H planner config is chosen does Y21's `max_depth` skip reduce
host merge work; saving is on host merge only, requires exact live parity, and does not
change device cost. Counterargument: default H has spec off, defaults cap active<=3,
suffix hits remove work; no model speed or end-to-end gain is claimed here.

## Future isolated hardware protocol (not run)

After independent paired review and separate authorization, build pinned V vs Y20 vs
Y21 on a dev machine, run the same 409600-history synthetic/real prompt arms with
native weights on target GPU, comparing greedy/sampled parity, TTFT, prefill, decode
tok/s, slowest stream, host merge/wire bytes and peak memory under the real planner
configs and forced miss/cancel/EOS/no-proposal paths. No target/HIP/device access here.

## Retention / fallback

Retain only `PLAN.md`, `REPORT.md`, `extract.py`, `caller.hpp`, `d268.cpp`, `run.sh`,
`results.txt`, `inputs.sha256`, `manifest.sha256` in `work/d268`; generated build dir
removed by run.sh. Fallback is original v8/host behavior; blocked extraction fails
closed and reports the missing/changed input rather than weakening checks.
