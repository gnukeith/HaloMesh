# A81 / x06 report: the greedy reject lane in v8

## Result in one line

In v8 the **entire** greedy reject lane is already computed and already exchanged for every
production drafter width, so A81 costs nothing to gather; but **no row in that lane is the
target's prediction after the committed prefix**, so the lane cannot supply the next token
and A81 is a wrong-context guess. Shipped as a compile-time-gated shadow that changes no
draft, no width and no token. **Negative finding: A81 is dominated by the existing suffix
proposer and cannot reach 3x; promoting it measured a 3.9x to 8.5x decode regression.**

## 1. Exactly which greedy reject-lane predictions already exist

Read from `../reference-v8/kernels`, no assumptions.

**Target rows.** One decode slot has `V = K+1` rows (`spec_verify_plan`, spec.cpp:202-216),
all produced by one target forward. At a correction with `accepted = a`, `1 <= a < V`:
committed = `target[0..a-1]`; discarded rows are `r = a..V-1`; the input of row `r` is
`drafts[r-1]` and its prediction is `target[r]`. Free edges = `V - a`, at most `K`.

**Head.** `HeadProjection::prepare` (forward.cpp:2287-2337). When `head.greedy` it computes
the local argmax for **all** `head.size` rows: fused `head_gemv_local_argmax` over the whole
block when `tier1_fusions && all_greedy && head.size <= 16` and the head is BF16 and aligned,
otherwise chunked `logits_local_argmax` over `head_chunk` tiles. Then one
`readback_args(e, head.size)` brings back `head.size * 8` bytes (index + score per row).
**No new head is required** for A81: the lane's local argmax already exists on the host.

**Exchange.** `inline_pick_batch` (collectives.cpp:859-904) reduces the local argmax to a
global argmax, 6 bytes per row (`kPickBytes = sizeof(float)+sizeof(uint16_t)`), in RDMA
inline rounds of `kInlinePicks = HM_RDMA_INLINE_MAX_BYTES/kPickBytes = 96/6 = 16` rows.

| mode | what is exchanged | lane availability |
|---|---|---|
| multi-slot (`plan.spec_verify && plan.slots.size() > 1`) | `prepare(picks, exchange=true)` exchanges **every** head row (forward.cpp:2327-2333) before acceptance is known | all `V` rows |
| single-slot | `prepare(picks, exchange=false)`; `greedy_verify_picks` (forward.cpp:527-547) exchanges 16 rows at a time and returns at the first stop | rows in chunks up to and including the stop chunk |

For every production drafter width the block fits one chunk: dfly `kDflyRows = 6` (V=6),
dspine2 `kDspine2Rows = 8` (V<=8), dspark `kMtpBlock = 5` (V=6). So **for V <= 16 the whole
greedy reject lane is already computed and already exchanged in both modes**, with zero new
head, zero new exchange round and zero new bytes on the wire.

One defect blocks the single-slot case: `greedy_verify_picks` truncates with
`out.resize(r+1)`, destroying the exchanged rows past the stop. The patch keeps them in a
side buffer (additive, compile-time gated). Multi-slot needs no change to any existing
function.

**Not available, declared unsupported:** the sampled path. `verify_sharded_unfiltered_batch`
and `cyclic_verify_exchange` exchange per-row decisions and stop at rejection, so there is no
free global argmax for discarded rows. `gather` returns `UnsupportedMode` and counts it; it
never degrades to a guess.

## 2. The structural limit

At a mismatch correction the next step's anchor is `target[a-1]`, and `target[a-1] !=
drafts[a-1]` by the definition of the mismatch. The next step needs the edge
`(target[a-1] -> ?)`. **That edge is not in the lane.** The lane can only be entered if
`target[a-1]` happens to equal some discarded input `drafts[j]`, a key collision in a
129280-token vocabulary. Every lane row is conditioned on the token the target rejected.

This is why A81's `chain` policy abstains. Measured: **0 offers in 2048 steps on all four
structured streams.** On the unstructured stream it fires 0.94 / 1.73 / 3.12 percent of steps
at the simulated V=64, which rescales by key space to 4.7e-6 / 8.6e-6 / 1.5e-5 per step at
V=129280. That rescale is a key-space argument, not a measurement of live acceptance.

## 3. What was built

`reject_lane.hpp` is header-only, host-compilable, no HIP, no engine types. Every constant
and `greedy_commit_count` are transcribed from v8 with source lines, so the host check
exercises the production arithmetic. `reject_lane_v8.patch` (419 lines) wires it into v8 at
the real call sites. **A stock build compiles to zero added instructions** (`HM_A81_SHADOW`
defaults to 0).

Call sites, all inside the existing `for (const auto &run : runs)` verify loop:

- score the frozen offer against this step's rows (which the target actually evaluated);
- gather this step's reject lane from `picks` / `e.a81_picks` and `plan.spec_drafts`;
- freeze a `Chain` offer keyed by `(seq_id, slot, processed, anchor, step_id)`, before the
  next step's rows exist.

Resets: `hm_a81::clear` at the per-slot plan setup (rewind, cancel, slot reuse), in
`wipe_seq_state` / `seq_reset`, and the offer is re-frozen or cleared every step. The key
check makes stale use impossible even if a reset site is missed. Page, prefix and KV
ownership are untouched: the patch reads no page table, no prefix, no snapshot and writes no
`pages`, `prefix`, `eng_hist` or plan field.

Cost when compiled in: 2056 bytes of `Engine` state, 64 bytes per `SeqState`, ~92 bytes of
stack. **Zero added kernel launches, zero added `hipMemcpy`, zero added RDMA rounds, zero
added syncs, zero added speculation, zero arithmetic in any token decision.** FP behaviour
is unchanged: the shadow reads integer argmax results the existing path already produced.

## 4. Host check and negative controls

```
cd work/x06 && ./run.sh
```
CPU only, one job on core 12, `ulimit -f 16384`, `ulimit -v 460800`. No HIP, no v8 tree, no
model, no network. `run.sh` also proves the patch applies cleanly to pristine v8 sources and
that the inserted block type-checks against the real header, shadow on and off.

| control | what it pins | baseline | guard removed |
|---|---|---|---|
| `s1_commit_count_exact` | `greedy_commit_count` transcription, 1,038,848 cases incl. rows above one chunk | PASS | - |
| `s2_exchanged_rows_rule` | the multi / single chunk availability rule | PASS | - |
| `s3_zero_opportunity` | all-accepted, V=1, `remaining` truncation, sampled, non-speculative | PASS | - |
| `s4_occluded_outputs` | an unexchanged row is never offered | PASS | FAIL (mutant 2) |
| `s5_stale_and_recycling` | position, request, slot and anchor moves; row recycling; lane aliasing | PASS | FAIL (mutants 1, 4) |
| `s6_prefix_sensitivity` | twins with identical lanes and different futures get identical offers | PASS | - |
| `s7_parity_and_no_promotion` | shadowed stream is bit-identical to baseline, 5 streams x 5 widths x 2 modes | PASS | - |
| `s8_no_shadow_token_is_committed` | no committed token comes from the shadow | PASS | - |

`DISCRIMINATION: PASS` - baseline passes and every guard removal fails its own control.
Proposal freezing is causal: the offer is built from the lane before the next step's rows
are generated, and no test reads a future target token or an unobserved distribution.

## 5. Opportunity, measured on synthetic integer models (L2, not speed)

`Aligned` is the target's own continuation along the rejected branch. Per scored step:

| stream | K | scored | edges/step | base tok/step | would tok/step | would/base |
|---|---|---|---|---|---|---|
| unstructured | 3 / 5 / 8 | 2018 | 2.98 / 4.98 / 7.97 | 1.01 | 1.01 | 0.998 |
| orbit_repetitive | 3 / 5 / 8 | 16 | 0.09 / 0.22 / 0.52 | 1.25 / 1.38 / 1.56 | 1.00 | 0.800 / 0.727 / 0.640 |
| hidden_prefix_mode | 3 / 5 / 8 | 204 / 214 / 375 | 0.71 / 1.55 / 3.54 | 3.54 / 5.01 / 5.46 | 1.00 | 0.282 / 0.200 / 0.183 |
| structured_fields | 3 / 5 / 8 | 9 | 0.05 / 0.12 / 0.30 | 1.56 / 1.78 / 2.11 | 1.00 | 0.643 / 0.562 / 0.474 |
| alternating_poison | 3 / 5 / 8 | 3 | 0.02 / 0.04 / 0.10 | 2.00 / 2.67 / 3.67 | 1.00 | 0.500 / 0.375 / 0.273 |

**The lane would commit exactly 1 token per step on every structured stream** - the no-draft
baseline - while the drafter commits up to 5.46. Zero opportunity on repetitive text too:
when the drafter is good, all drafts are accepted, so there is no reject lane at all
(0.09 edges/step at K=3 on orbit_repetitive).

**Maximum fraction committed.** Row 0 is branch-independent, so at most 2 tokens are exactly
determinable unless the shadow also equals the real proposal. Measured maximum `would/V`:
0.500 / 0.333 / 0.222 at K=3/5/8 on unstructured, 0.250 / 0.167 / 0.111 on orbit_repetitive.
`Score::exact` marks where `would_commit` is exact rather than a lower bound.

**When it saves a full drafter traversal.** Only when the frozen offer covers the whole next
block (`width >= V-1 = K`); a partial offer still pays the drafter. Measured `Chain` coverage:
**0 of 2048 steps** on every structured stream.

**Counterloss if promoted** (shadow replaces the drafter only when it covers the block):

| stream | base tok/step (K=3/5/8) | promoted tok/step | D/T to break even | D/T for 3x |
|---|---|---|---|---|
| unstructured | 1.014 | 1.036 / 1.059 / 1.078 | -0.021 / -0.042 / -0.059 | 1.94 / 1.87 / 1.82 |
| orbit_repetitive | 3.908 / 5.769 / 8.463 | 1.000 | 2.91 / 4.77 / 7.46 | 10.7 / 16.3 / 24.4 |
| hidden_prefix_mode | 3.293 / 4.443 / 5.447 | 1.000 | 2.29 / 3.44 / 4.45 | 8.88 / 12.3 / 15.3 |
| structured_fields | 3.946 / 5.868 / 8.678 | 3.931 / 5.818 / 8.569 | 0.004 / 0.009 / 0.013 | 2.01 / 2.03 / 2.04 |
| alternating_poison | 3.977 / 5.953 / 8.866 | 1.000 | 2.98 / 4.95 / 7.87 | 10.9 / 16.9 / 25.6 |

That is a **3.9x to 8.5x decode regression** on repetitive text, and a 3.3x to 5.4x
regression on prefix-dependent prose. The unstructured row gains only because the drafter is
useless there (1.014 tok/step); it is not a win over not drafting.

**First hard failure: promotion is self-reinforcing.** Once the lane is promoted, acceptance
drops to 1 token, which guarantees a full-width reject lane next step, which guarantees
another full-width offer, so the drafter never runs again. Measured: `avoided = 2046` of 2048
steps on orbit_repetitive, with the stream pinned at 1.000 tok/step. The shadow design has no
recovery path. This alone is a blocker for promotion.

## 6. Falsifiable conditions for 3x, and why this is incremental

`speedup = (a_lane / a_draft) * (1 + D/T)`, with `D` one drafter traversal and `T` one target
verify. 3x needs `a_lane/a_draft >= 3T/(T+D)`, i.e. `D/T >= 3*a_draft/a_lane - 1`. Measured
requirement on structured streams: **D/T between 8.9 and 25.6**. Falsified if a hardware
measurement shows `D/T < 8.9` on any of these families. `D/T` is **not measured here**.

The mechanism is incremental because its ceiling is `(1 + D/T) * (a_lane/a_draft) <= 1 + D/T`:
it can only ever return the drafter's share of the step. If the drafter is cheap relative to
the target verify - the expected case, since the target reads the full model and the drafter
is 3 layers - the entire lane is worth a single-digit percentage. Two further assumptions
would have to hold and neither does: that a wrong-context continuation beats a trained
drafter, and that a 129280-key collision supplies the first token.

A81 is also dominated in its own best case. The v8 suffix proposer (`ngram_draft`,
`suffix_hit`, spec.cpp:976-1202) already covers repetitive text, matches the **committed**
history with correct context, and needs no drafter traversal. The reject lane matches a
**rejected** branch.

## 7. Separation of regimes

- **Greediest success:** `Chain` abstains everywhere structured (0 offers); `Aligned` commits
  1.00 token/step. No greedy win.
- **Random outcomes:** unstructured only; `would/base` 0.998 because the drafter is equally
  useless. `Chain` fires ~1e-5 per step at production vocabulary.
- **Ordinary generation:** hidden_prefix_mode, `would/base` 0.18-0.28.
- **Repetitive editing:** orbit_repetitive, `would/base` 0.64-0.80 but `would` = 1.00 token
  per step, and the existing suffix proposer already owns this regime.
- **Task completion:** not measurable. No tool workload is in scope, and the archived
  grounding states the cached 432.63 ms was a user follow-up with no tool.

[Local workflow details omitted.]

Applies to any engine with (i) a target forward over V rows, (ii) one batched argmax plus
exchange over all V rows, and (iii) greedy verification that stops at the first mismatch:
vLLM / SGLang batched or tree verify, llama.cpp batched speculative verify, TensorRT-LLM. It
does **not** apply where the head is evaluated only at the committed row, or where the
exchange is per-row-decision with early exit - which is v8's own sampled path.

## 9. Smallest next implementation

Measure `D/T`. Instrument one step: wall time of `run_drafts` / `resolve_drafts` against wall
time of `target_layers` + `HeadProjection::prepare` + `inline_pick_batch`, per slot, on real
streams at K=3/5/8. That single ratio decides whether any reject-lane proposal source can
matter at all, and it is the only quantity in this report that is not already bounded.
Only if `D/T` is large does the shadow's `a_lane` become worth reading, and the shadow is
already built to read it with no behaviour change.

## 10. Limitations and blockers

- L2 simulation on synthetic integer models at V=64. No live acceptance, no hardware, no
  speed claim. Nothing here qualifies.
- `D/T` unmeasured, so every speed statement is conditional.
- The v8 patch is **not built** (no HIP builds authorised). It applies cleanly to pristine v8
  sources and the inserted block type-checks against the real header, shadow on and off, but
  no v8 compile or run was performed.
- `would_commit` is a lower bound where the shadow diverges from the real proposal before a
  mismatch; `Score::exact` marks which.
- No independent review was performed. Mandatory independent review including independent reviewer is still
  required before any use.
- **Blocker for promotion:** the self-reinforcing collapse has no recovery path, and the
  mechanism is dominated by the existing suffix proposer.
- Fallback: the shadow cannot affect the token path. Deleting `reject_lane.hpp` and the patch
  restores v8 exactly. The worktree source is unchanged (`git status` shows only `work/`).

## 11. Artifacts (relative to `work/x06/`)

| file | sha256 |
|---|---|
| `PLAN.md` | `c43c2e908fbedc71663775d4611e6d2f1fa37cf9c23ca9a6111be9e70cf4c861` |
| `reject_lane.hpp` | `9fd35bd1fe1831b6b11f6fc77d5650646cb730f50c0bfb6b7ffd6721dbb9da1a` |
| `host_check.cpp` | `eb3e5b38085df9b80114d0e5deb32a57986f050a8712a9bf619c7a407e1c2f97` |
| `run.sh` | `d3ea93abc053aa1d1e686a955fbcb5576cb14f4a01889c97b44087fca58b64a6` |
| `reject_lane_v8.patch` | `4e52913bb18c5212ed7f60d746651f329cf0ff79a4ef2f221785c27f2fb76b3b` |
| `patch_syntax_check.cpp` | `aa504eca3ef03e8689e61fd40b9fe63717fe29a9541cc8543e082b6ccdee99ef` |
| `gen_patch_syntax_check.py` | `0b172c1c5e28e56c1b851819af312d4f80bf6e4bcc37bffd751ac9b04c201a20` |
| `patch_syntax_check.tmpl` | `7f4a14a1c8d2b64ed31b6ae6d9be657b742f21ae5689be30725edf80d6954e3c` |

`v8patch/a` and `v8patch/b` are the pristine and patched copies the patch and the syntax
check are generated from and verified against; they are needed to rerun `run.sh`.