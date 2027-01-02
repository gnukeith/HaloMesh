# D278 PLAN — separate sampled outcomes from diagnostic argmax

Owner `work/d278`, lock/core 2, one job. Coordinator F integration owner/consumer.
Inputs verify first: Q/d241, d242, d263+g263 supplement, d253+supplement, d272
(+empty supplement = sha256 empty), cycle/pinned/f20 manifest `5f8cee64…e235a`;
apply D263 patch to a scratch copy of f20 to form the base tree. No input edits,
[Local workflow details omitted.]

## Decision / hypothesis

D263 clears framing/provenance/prefill; the remaining sampled blocker is that
`DecisionRecord.pick` is an *unlabelled diagnostic argmax*: all-sampled rows
leave it placeholder (`prs=0,tok=MAX,win=MAX`) and mixed rows show
`win=88,out=99` with no way to tell sample from greedy, no sampled result tag,
no first-draw identity, and no accept/residual/bonus path. Fix with a compact
`SampleTrace` inside `decision_capture.hpp` + evidence population in the 3
actual emission sites in `forward.cpp` (plain loop, spec emit loop) while
keeping `PickTrace` and sampler/wire byte-identical. `SampleTrace` records:
origin (0 unknown/1 greedy/2 sample), path (greedy pick/accept/correct/bonus,
sample direct/gumbel/accept/onehot-correct/residual/bonus/sharded), chosen row,
sampled result, non-seed 64-bit first-draw tag (exact Rng::next / gumbel hash
from the actual formulas), draws count, accepted-before, flags (explicit,
prefill, forced, rejected), and pick relation (unknown/equal/unequal/no_pick/
partial). Relation requires a complete merged pick (prs=7, all 3 tokens,
winner/rank recomputed) -> missing/partial pick never claims equality.

Rival: wire/sampler must change to learn draws; or adding fields breaks D263
64 KiB framing/D242 ordinary bytes/D272 pick width. Disproof: extracted-f20
baseline reproduces all 3 sampled blockers; D278 delta on F20+D263 emits exact
expected `smp` for all requested cases; D263 all checks + exact 64 KiB boundary
still pass with new max width; D272 adapter still compiles/passes on delta.

## Tests (all source-extracted actual f20+D263+D278 forward/spec/collectives)

- Baseline vs delta on sampled_placeholder, mixed_sampling, plus new:
  greedy-equal, greedy-unequal (adapter forces mismatch), sample-equal-pick,
  all-sampled no-pick, mixed greedy+sampled; spec greedy accept/correct/bonus;
  sampled OneHot accept/onehot-correct; sampled lossless accept/residual-correct
  (actual Rng/sample_distribution, first-draw tag matches observed first next);
  sampled bonus; sharded/unknown path; cancellation step + callback refusal;
  partial/missing pick controls (no invented per-rank/equality).
- Keep D263 all 12 scenarios field checks + 64 KiB exact/refused, 576 clamp,
  multi-step cancel/stop, disabled/write-fail, determinism, ordinary bytes.
- Re-run pinned D263 controls/harness/verify/d242/upstream tests on delta if
  source-compatible; D272 adapter compile+verification on delta header.
- Fixture: `out/fixture_rows.jsonl` (normalized origin,row,result,draw,path,rel)
  + `out/fixture_frames.jsonl` (actual v2 frames for integration consumer).

## Expected / falsifier

Baseline: `sampled_placeholder` prs=0/win=MAX/out=123; `mixed_sampling` row1
win=88/out=99. Delta: row origin/path/draw/rel exact; greedy row equal 77;
sampled row unequal 88/99 with distinct sample path/draw; all-sampled no_pick
with pick untouched; OneHot/lossless residual n=2; partial pick rel=partial,
no_pick rel=no_pick even if result==winner sentinel; wire bytes/collectives and
sampler files untouched. Any lost D263 check, ordinary byte change, or invented
equal breaks the claim. Deliver patch against F20+D263 + REPORT + receipt fixture.
