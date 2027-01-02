# D292 PLAN — D270 held-out outcomes through the source-bound D268 three-rank step

Owner `work/d292`, lock/core `0`. Read-only inputs: `Q/d268` (+ `d268/supplement.sha256`,
`d268/inputs.sha256`), `Q/d270`, `Q/d225`, `Q/d260`, `Q/p8`, `Q/d247`,
`V=review/reference-v8/kernels/runtime/src` (`Q = .../cycle/compare-v1`). All listed
manifests verified at outset with `sha256sum -c --quiet`; none missing. No network,
agents, approvals, tracked edits, commits, HIP/Rust builds, devices, weights, or other
workspaces.

## Current path / cost to attack

D270 froze four synthetic families (including edit, unfamiliar code, reasoning) and
compared proposals at `W=1024` **scheduled rows**/family. That model is not matched
completed work: e.g. `Q/d270/results.txt` shows code `ord` 8 tasks/1024 tokens vs
`k3` 3 tasks/471 tokens (+87 partial), and reason `ord` 8/1024 vs `k3` 6/881; partial
tasks are excluded from completion. D268 supplies the actual 3-thread, 3-rank caller
with source-extracted y21 `propose_batch` / `plan_build_words` / `plan_parse_words` /
`resolve_drafts` / verbatim `verify_one_row`, journal/comp/page rollback, callbacks,
gate, and serial oracle, but its target law is hard-wired near-one-hot `true_token` and
its proposal law is the fixed `dspine2_mock` projection. D270's `TaskCtx`/`RowLaw`/
`ChainProp`/`propose()` cannot enter that step without an adapter or a disclosed API gap.

## Work to remove / replace

- Replace D270's equal-scheduled-row model with small **equal-completed-task** fixtures:
  one frozen D270 held-out eval task per family (`edit 500000`, `code 510000`,
  `reason 520000`, first eval seeds from `d270/frozen.txt`), each run to the identical
  stop position `L=128` tokens, with identical initial history per slot across arms.
  Replicate each family task across `S=3` slots so the actual 3-rank replay exercises
  per-slot rollback/callback checks, and run 3 ranks with gate on.
- Use D268 `Replay::step` unchanged for the actual 3-rank step (production proposal
  shape, real `pending_q_sparse`/draft consumption, real `verify_one_row`, rollback,
  callbacks). Replay D270 held-out acceptance-depth schedules onto those steps by
  freezing each per-step `(rows, visited, miss_depth)` and passing per-slot `miss_rel`;
  suffix miss steps replay as `no_propose` ordinary rows. Replayed misses are explicitly
  **not** a real proposer and do not reproduce D270's target/q law.
- Exercise a real D268 suffix proposal control on a causal periodic history (no future
  target oracle) to show actual `ngram_draft` shape and first rejection.
- Explicitly reject unavailable modes: best2 tree (V chain-only/`pa.tree=nullptr`,
  `valid_spec_batch`/attention gates) and real U2 two-choice proposer (D268 production
  proposal path hard-codes top-1 mock projection and has no proposal/q injection API).
  Record the exact first missing API with an executable witness.
- Retain D268 ordinary (no-spec) unchanged control and natural D268 all-accept K2/K3
  controls; compare against replayed D270 schedules at equal completed tasks. Use source-
  legal nondefault configs: spec-on nonadaptive with `DSPINE2_K=2/3` (D247 reachable
  `BATCH_SPEC_ADAPTIVE=0`/`DSPINE2_K=3`), plus a spec-defaults adaptive control.

## Assumptions / invariants

- Frozen inputs verified by manifest; D270 schedules are generated once before eval
  from held-out eval seeds using D270 `adapter.hpp` laws, hash-pinned, then only read.
- D268 target `T(seq,m)` is deterministic and independent of drafts; near-one-hot target
  makes all ordered schedules emit the same token stream per slot, so histories and stop
  positions are identical across arms and ranks. Mode 1 filtered sparse lossless with
  `top_p=1`/`temp=1` keeps target p one-hot on T while exercising the lossless q path.
- For nonadaptive `dspine2_k=2/3` and `suffix_limit=0`, production offers are fixed
  depth 2/3 until `max_tokens=128` clips the last step; plan counts match D270 arm rows.
- Every arm completes exactly 128 tokens in all 3 slots (equal completed tasks); serial
  state per slot equals an incrementally advanced serial model (`state_hash` + full
  stream/history/callback track) after every step; rank 0/1/2 states and events match.
- Early (`miss_depth=0`) and late (`miss_depth=last draft`) rejection forced by frozen
  schedules must both occur; each step's observed emitted count equals frozen `visited`,
  rollback rows `rows-visited`, unused rows `rows-committed`, and callback count.
- Host-only L3 measurement: complete run wall, step wall, propose phase duration, first
  callback delivery relative to proposal phase end, per-config/arm host totals. Unknown:
  device/target kernels, RDMA, real model proposal quality/rates, client receipt. No
  model tok/s or native parity claim.

## Hypothesis / rival / falsifier

Hypothesis: D268's actual source-bound 3-rank step can drive frozen D270 held-out
acceptance schedules at equal completed tasks for code/edit/reason, preserving exact
serial/token/callback/rollback state for ordinary, replayed suffix/K2/K3/TC2/TC3
schedules, real proposal shape and consumed index (`r`), with mandatory early/late
rejections; real U2/tree are rejected with an executable missing-API witness.

Rival: adaptive EMA/backoff or hard-wired target/proposal in D268 blocks faithful replay
or makes the first missing API different (e.g. no plan/proposal entry point; no q-row
injection; adaptive shrink changes plan counts). Falsifier: any observed step whose
emitted count/state/callback/rollback differs from the frozen schedule or serial model;
absence of an early or late rejection witness; failure to execute the API witness or
tree refusal; any claim of real U2/suffix-miss proposer or model speed not backed by the
run output.

## Exactness / independent validation

- Compile and run with `flock -x cycle/limits/0 taskset -c 0`, `ulimit -c 0 -f 16384`,
  output folder `TMPDIR`, `std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
  -ffp-contract=off`; g++ and clang++ if time, normalized output compared; inputs
  verified before/after; build removed.
- Negative controls: corrupted/missing frozen schedule fails closed; bad rank/order
  (existing D268 gate controls via production? plus wrong schedule depth asserts fail);
  tree shape refused; API witness shows absent injection fields; no-future-oracle history
  uses only causal repeated prompt/motif tokens.
- Statuses, hashes, expected vs observed tables, host cost/uncertainty, gaps, integration
  and named next test for coordinator A in `REPORT.md`.

## Conditional end-to-end opportunity / counterargument

Only after a real proposal API (external plan/q/draft injection or a compatible U2
proposer) is added can D270 proposal quality be evaluated on native model states. Here
the positive result is integration fidelity of the existing D268 step under matched
completed tasks, real rollback/verify consumption, and exact disclosure of missing APIs;
counterargument: the mock near-one-hot target and replayed depths inflate acceptance and
cannot qualify any proposal speed or model rate.

## Future isolated hardware protocol (not run)

After paired review/authorization, wire real D270/MA18 proposals into the production
propose path, run the same frozen tasks with native weights on target GPU, compare
greedy/sampled parity, TTFT/prefill/decode/floor, rollback, and client delivery under
actual workloads; none of that is claimed here.

## Retention / fallback

Retain only `PLAN.md`, `REPORT.md`, `d292.cpp`, `run.sh`, `frozen.txt`,
`frozen.sha256`, `inputs.sha256`, `results.txt`, `manifest.sha256` in `work/d292`;
generated build/extracted includes removed on exit. Fallback is D268 unchanged caller /
D270 model, with blocked schedule or source extraction failing closed and preserved.
