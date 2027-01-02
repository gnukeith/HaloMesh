# REPORT — mb8 · cohort finish reserve · isolated H patch + real-loop fixture

Development research only. Nothing here is approved, merged, deployed or measured. **This lane
compiled and ran no Rust**; every Rust claim is source-level (L1) plus a text-level patch check, and
the behavioural evidence is an independent integer model (L2) that mirrors H's decisions. No engine,
[Local workflow details omitted.]

Inputs (read-only): H = `reference-v8/control-plane`, V = `reference-v8/kernels`,
`compare-v1/{mb7, mb7-replay, cold-v2, a141, d155}`.

## 1. Decision and answer

**Question.** Can reserving the last rows for a jointly feasible dispatch prevent the last-arrival
deadline refusal without moving queue waits or changing the reference head arithmetic?

**Answer, in two parts.**

1. **A single joint dispatch: no.** The first reason for rejection is the staging ring — eight
   reference tails are 8 x 4096 = 32,768 staged tokens against one 8192-token ring
   (V `engine.cpp:1746-1756`). The second and decisive reason is the emitting head: `HeadRows`
   gathers every emitting row of a plan and `head_chunk` projects them together
   (V `runtime_internal.hpp:870-908`), so a joint finish changes the head from 1 row to M rows and
   switches the projection from the M=1 GEMV entry to the GEMM entry (V `forward.cpp:60-75`).
   `sample_row` also seeds with `step_id` (V `forward.cpp:550-556`). Neither is provably
   equivalent, so no joint step is proposed.
2. **A jointly feasible *finish* built only from reference-shaped dispatches: yes, and it removes
   every deadline refusal in the cold-cohort shape.** Reserve each cold sequence's final chunk, hold
   the completed sequences out of the decoder set until the admitted cohort has no prompt rows left,
   then release them together. Every engine call stays a solo pure-prefill step with one emitting
   row, so the head arithmetic is untouched; no deadline, cap, gate, lease, reservation or refusal
   is modified.

**Cost, stated plainly.** The first token of the cohort moves from engine step 100 to step 793
(7.93x later), and a late non-cold arrival abandons the reserve and costs 1,232,896 rows of work that
the reference never spends. This is a service trade, not a free win.

## 2. What the shipped loop does, and why the refusal is a transition defect

`EngineWorker::run` (H `ffi.rs:4513-4730`) admits jobs and then dispatches exactly one of three
shapes: pure prefill (`run_prefill_batch`, one prefill slot, **no deadline check**), mixed
(`run_mixed_batch`, one prefill slot plus n decode slots, gated by `MixedBudget::grant`), or
decode. The instant any sequence sets `prefill_done` it becomes a decoder, `has_decode &&
has_prefill` routes every remaining cold prefill into the mixed path, and the gate refuses it:
`limit = step.min(MIXED_GAP - age)` with `age` equal to the whole solo phase, plus the floor
precheck `minimum * 400 + 2 * extra > 10 s` with the un-warmed 70.4 ms decode estimate
(H `scheduler.rs:737-790`). The model reproduces cold-v2 exactly: 100 pure grants, one 8,192-token
stream, seven terminal refusals. mb7's interleave only moves the first grants (107 grants,
0 fewer refusals, 7 x 4096 rows of lost work) because the transition is untouched.

## 3. The patch

`work/mb8/mb8-cohort-finish.patch` — +156/-33 lines against H `src/ffi.rs`, six hunks, no other
file. `work/mb8/mb8-cohort-finish-test.patch` appends the fixture inside `#[cfg(test)] mod tests`.

| # | Change | Effect |
|---|---|---|
| 1 | new `prefill_key`; `choose_prefill` now calls it | byte-identical order; one shared key |
| 2 | new `planned_chunk`, extracted verbatim from `run_prefill_batch` | the reserve predicts exactly the shipped chunk; no duplicated chunk math |
| 3 | new `cohort_finish_reserved(active)` | reserve only in the pure regime, all-cold, un-mixed, non-YOCO, at least two unfinished |
| 4 | new `release_finished_cohort(active)` | releases fully consumed sequences when the cohort is drained or the reserve is off |
| 5 | new `choose_prefill_reserved(...)` | while the reserve holds, a candidate whose next chunk would finish it is not eligible; when all remaining would finish, the shipped order picks the next one |
| 6 | `run_prefill_batch`: release at entry, reserve-aware selection, `planned_chunk` in place of the inline chunk expression, and `prefill_done = !cohort_finish_reserved(active)` on a completing grant | the three decisions that define the strategy |

Fail-closed by construction: with `reserve == false` the selection delegates to the shipped
`choose_prefill`; `prefill_done` is only ever deferred, never forged; the deferral is unreachable
from the four early-return paths (step-id exhaustion, ABI range, staging failure, engine-step
failure); a decoder, a non-cold, mixed or YOCO sequence, or a lone unfinished sequence all disable
the reserve.

## 4. Exact cases (model, `results.txt`)

| case | reference | mb8 |
|---|---|---|
| **all-success** — 8 simultaneous 409,600 | 100 pure grants, 8,191 decode steps, 1 stream of 8,192, **7 deadline refusals**, first token at step 100, 0 rows lost | 800 pure grants, 8,191 decode steps, **8 streams of 8,192, 0 refusals**, first tokens at steps 793..800, 0 rows lost |
| **all-loss** — 8 cold + one 1,024-token admission | 1 pure grant, 8 deadline refusals, 1 short completion | **identical**; the reserve never engaged |
| **censored** — observation stops at 900 engine steps | — | 800 grants already spent, 101 tokens per sequence, **0 refusals**, no completion claimed |
| **exposure** — 1,024-token arrival at step 400 | 7 refusals, 0 rows lost | same 7 refusals, **1,232,896 rows (301 grants) already consumed by the refused sequences** |

Every sequence in the all-success case still receives the shipped grant sequence — 100 grants of
4,096 rows at 4,096-row offsets, `FIRST_PREFILL` on the first and `LAST_CHUNK|EMIT` on the
hundredth. The reserve only reorders; it never reshapes a dispatch.

## 5. Disproof of the joint single-step finish, with the executable condition

`model.py` evaluates the head predicate directly:

* reference final chunk: `head_rows=1`, `head_chunk=(0, 1)`, projection entry `gemv`
* joint finish of 8 tails: `head_rows=8`, `head_chunk=(0, 8)`, projection entry `gemm`
* ring: 8 x 4096 = 32,768 > 8,192, so the reference tail cannot be staged jointly at all
* of the 7,681 integer chunk caps 512..8192, 3,054 produce a tail that fits a joint finish
  (maximum tail 1,024 rows; fewest grants 51 at cap 8,172 with a 1,000-row tail) — and every one of
  them changes the pure chunk size, so none is head-neutral either

That sweep independently reproduces `a141`'s numbers (3,054 fit, `(51, 8172, 1000)`).

**Precise missing kernel interface** (what would have to exist before a joint finish could be
proposed at all):

1. `HeadRows`/`head_chunk` must project each emitting row with the solo (M=1) specialization, or
   the joint step must be proven bit-identical to M solo steps. Today `head_chunk` groups all
   emitting rows of a plan into chunks of up to `kHeadChunkRows` and only the `rows == 1` case
   reaches the GEMV entry.
2. `sample_row` must seed independently of `step_id` (a per-sequence counter), otherwise any
   reordering — including this patch's serial finish — changes the sampled realisation.
3. The staging ring must accept more than `HM_STEP_PREFILL_RING_TOKENS` staged tokens per
   descriptor, or the tail must be <= 1,024 rows, which requires a different pure chunk cap.

## 6. What the patch does not do, and what it costs

* **No deadline, cap or gate change.** `MIXED_GAP`, `MixedBudget`, `DecodeWindow`, the 400/10 s
  floor, `begin_step`, the refusal and its message are untouched. The fixture re-checks the shipped
  warm-age grid `[51, 51, 50, 16, None, None]` and the shipped refusal.
* **The pure path still enforces no 250 ms progress rule.** The patch widens a pre-existing hole
  from 100 to 800 pure steps for a homogeneous cohort. It does not add a check, and it does not
  consult or bypass the mixed gate: the gate is only reachable when a decoder exists, and the
  strategy keeps the cohort in the pure regime by construction.
* **Deferred completion is a new H-side scheduling state.** A fully consumed sequence that has
  already emitted its first token stays out of the decoder set until the cohort drains. That is the
  whole mechanism; if the coordinator judges it out of contract, the answer becomes "no" and the
  fallback in section 8 applies. The stall it creates is bounded by the burst length (7 pure steps
  between token 0 and token 1 for the first sequence in the eight-cohort case).
* **Sampled parity.** `sample_row` seeds with `step_id`, so the final chunk and the decode steps
  move to different step ids and a temperature > 0 realisation changes. The greedy path is an argmax
  over logits computed by the same M=1 kernel from the same KV, so greedy tokens are unchanged.
  This is a cost of any reordering, including mb7's.
* **TTFT.** First token 100 -> 793 engine steps. Under a141's synthetic 24,576 us pure call that is
  2.46 s -> 19.5 s. No measured timing exists.
* **Exposure.** A non-cold arrival mid-cohort abandons the reserve and the refused sequences have
  already consumed rows (control 4). The patch has no guard against this: admission is
  unpredictable, and the loss is bounded only by the rotation depth.

## 7. Verification actually performed here

* Pinned input: the scratch copy of H `src/ffi.rs` hashes to
  `f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334`, identical to
  `compare-v1/cold-v2/inputs.sha256`.
* `git apply --check` of both patches in order on a private copy, then apply; the result is
  byte-identical to the intended file (`968d084f…f1902`).
* Brace/paren/bracket balance identical to the original; 50 `#[test]` functions in the patched file.
* `model.py` runs green under `flock -x limits/11 taskset -c 11`, including the negative controls.

**Not performed:** compilation, `cargo test`, `cargo fmt --check`, `cargo clippy`, any run of the
loop, any engine or hardware execution. Formatting is best-effort rustfmt-shaped; run `cargo fmt`
before `fmt --check`.

## 8. Reproduce

Model (this lane):

```
cd work/mb8 && bash run.sh            # == results.txt
```

Coordinator, on a dev/build machine, private copy of H:

```
cp -r reference-v8/control-plane /tmp/mb8-cp && cd /tmp/mb8-cp
git apply work/mb8/mb8-cohort-finish.patch
git apply work/mb8/mb8-cohort-finish-test.patch
cargo fmt
cargo build --release
cargo test mb8_ -- --nocapture
cargo test
cargo clippy --all-targets -- -D warnings
```

Fallback is one hunk: delete the `release_finished_cohort` entry call, the `reserve` selection and
the deferred `prefill_done`, then delete the four helpers, which become dead code.

## 9. Fixture cases the coordinator will run

| test | covers | discriminating assertion |
|---|---|---|
| `mb8_cohort_finish_serves_every_cold_sequence` | all-success | 8 x (`budget`, 8192); 800 prefill grants; 8,991 + 1 engine calls; every sequence's 100 x 4096 grant sequence with the shipped flags |
| `mb8_reserve_is_off_when_a_non_cold_sequence_is_admitted` | all-loss | 8 x `deadline` plus one short completion; exactly one prefill grant |
| `mb8_truncated_observation_never_reports_a_deadline_refusal` | censored | 800 grants, 101 tokens each, no deadline refusal, no completion |
| `mb8_cancellation_and_reentry_keep_the_cohort_servable` | cancellation, re-entry | a touched cancel goes through the engine, the returning request carries a new lease anchor, the other eight still complete |
| `mb8_mixed_gate_and_stale_age_are_unchanged` | gate | the shipped warm-age grid and the shipped refusal |
| `mb8_reserve_predicates_fail_closed` | predicates | lone sequence, decoder, non-cold, mixed and YOCO each disable the reserve; release only when drained or off |

## 10. Evidence level and next named consumer

**L1** for the source rules and the head/ring conditions; **L2** for the cohort behaviour (an
independent integer model, not H). **L0** for the Rust fixture (written, not compiled). Not L3, not
L4, not L5. Next consumer: **coordinator B** — compile both patches, run the fixture, and decide
whether a deferred completion is inside the service contract. If it is not, the honest answer to the
question is "no", and the fallback is the revert in section 8.

## 11. Checksums

See `manifest.sha256` in this directory. Pinned input `src/ffi.rs` =
`f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334`; patched result
`968d084fb8daa7ddfa3c2f4acd48c59a05b58b6b72eac44176a4e2008e8f1902`.
