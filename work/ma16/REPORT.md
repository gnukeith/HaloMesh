# MA16 → coordinator A · spend one useful target pass at eight sessions

**Decision.** Reject the timing-only premise. Do **not** lift `spec_max_active`: at eight
sessions the lifted-cap learned arm is worse than the unlifted production arm on committed
tokens at equal rows, on resident state and on the slowest rolling ten seconds, at every
drafter accuracy I swept. The exact way to spend the pass is already legal and already
shipped: the **stateless suffix source**, which `draft_cap` does **not** gate by
`spec_max_active`. But it is switched off by default in H, and used naively it halves the
slowest-stream floor. The deliverable is therefore a **rotating stateless proposal
scheduler** that keeps all eight sessions active and protects the floor.

Evidence level: L1 source reading, L2 simulation, L3 host dispatch. No model, no device,
no network, no measured speed. Synthetic sessions are not qualified.

## 1. The premise is wrong in three ways

**C1 — H switches speculation off by default, so the cap is not the binding constraint.**
`control-plane/src/main.rs:292`: `let spec_enabled = parse_bool_env("HALOMESH_SPEC_ENABLED")?.unwrap_or(false);`
`src/ffi.rs:2820`: `flags: u32::from(self.spec_enabled)`. That is bit 0 of `sp.flags`, and
`spec.cpp:1152` does `if (s->finished || !(s->sp.flags & 1u) || ...) continue;` — before
any cap, before the suffix branch, before the learned branch. In the shipped default
configuration **no proposal of any kind is eligible at any session count**. Reproduced:
arm `ordinary` records eligibility none=3200, learned=0, suffix=0.
The premise "the default `spec_max_active=3` excludes learned drafts at S8" is true but
**not the first thing that excludes them**.

**C2 — the cap is batch-level, so a per-slot subset cannot lower it.** `active` is
`std::count_if(batch.slots, ..., [](auto &slot){ return !slot.kind; })` (`engine.cpp:1693`)
and `plan_drafts`/`propose_batch` take the same batch-level `active`
(`spec.cpp:1134,1203,1216`). `draft_cap(active, adaptive, max_active, multi_k)`
(`runtime_internal.hpp:657-678`) receives it unchanged. There is no per-slot override.

**C3 — the stateless source is not gated by the cap at all.**
`runtime_internal.hpp:661-664`: when `suffix_hit` is set, `draft_cap` returns
`active <= max_active ? kSpecMaxDrafts : 16u` — **16 drafts at eight sessions**, not zero.
Reproduced: with the cap untouched at 3 and `active`=8, arm `s8_default` records
learned=**0** and suffix=**107** eligible session-steps. The premise's own example, "rotate
a legal subset", is unnecessary for legality: the legal source is legal for all eight at once.

## 2. Exact eligibility by source, and the first impossible operation

| Source | Gate in source | Eligible at S8, default H | Eligible at S8, spec enabled |
|---|---|---|---|
| Learned (DSpark/DFly/DSpine2) | `if (active > max_active) return 0u;` `runtime_internal.hpp:665` | no | **no** (active 8 > 3) |
| Stateless suffix (own history) | `ngram_draft` `spec.cpp:976`, then `spec.cpp:1167`, cap 16 at `runtime_internal.hpp:663` | no | **yes**, cap 16 |
| External seed (H-supplied) | `apply_external_seed` `spec.cpp:1078` bypasses `draft_cap` entirely | no | yes, not cap-gated |

**First impossible operation.** "Give a subset of the eight sessions a *learned* proposal
while all eight remain active" cannot be expressed. `draft_cap` is called with the whole
batch's `active` (`spec.cpp:1169,1179`, `engine.cpp:1714`); lowering it requires either
removing sessions from the batch (withholding — forbidden) or editing V. The operation
becomes possible one line later for the stateless source, which is why the rival uses it.

**Cost asymmetry that decides the comparison.** `pack_drafts` skips suffix slots
(`spec.cpp:1124`: `if (!k || s->suffix_hit) continue;`), so a stateless proposal costs
**no draft-model compute and no dense Q**. A learned proposal reserves
`k * kVocab` doubles (`spec.cpp:1126`, `pending_q_probs`) — 3 × 129280 × 8 B = 3.10 MB per
slot at K=3, measured 26.7 MB resident for the arm against 6.0 MB for every stateless arm.

## 3. Arms at equal work (3200 target rows, greedy, rho=0.02, drafter accuracy g=0)

| arm | steps | rows | draft rows | commits | commits/step | time_s | slowest 10 s | p99 gap | max stall | resident | rows/step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ordinary (default H) | 400 | 3200 | 0 | **3200** | 8.00 | 46.296 | **86** | 0.1157 | 0.1157 | 6.0 MB | 8.00 |
| s8_default (cap 3, spec on) | 193 | 3202 | 0 | 2378 | **12.32** | **25.646** | 40 | 0.2115 | 0.2115 | 6.0 MB | 16.59 |
| s8_multi3 (cap lifted to 8) | 77 | 3202 | 270 | 918 | 11.92 | 14.792 | 54 | 0.7923 | 0.7923 | 26.7 MB | 41.58 |
| best2 (cap lifted, top-two Q) | 77 | 3202 | 270 | 918 | 11.92 | 14.792 | 54 | 0.7923 | 0.7923 | 26.7 MB | 41.58 |
| **rotate_m3 (rival, cap 3)** | 350 | 3200 | 0 | 2966 | 8.47 | 41.307 | **83** | 0.1477 | 0.1796 | 6.0 MB | 9.14 |
| norepeat_m3 (negative control) | 348 | 3200 | 0 | 2955 | 8.49 | 41.108 | 83 | 0.1477 | 0.1796 | 6.0 MB | 9.20 |

Aggregate commits per second under the stated cost model: ordinary 69.1, s8_default **92.7**,
s8_multi3 62.1, best2 62.1, rotate_m3 71.8, norepeat_m3 71.9.

Proposal accounting (`offered / realized / accepted / rejected / discarded`):
s8_default 1704/1704/**880**/90/824 — 51.6 % of realized rows accepted;
s8_multi3 2586/2586/**302**/203/**2284** — 88 % of realized rows discarded.
That single row is the whole argument: at equal rows the lifted-cap arm spends most of its
target pass on drafts it then throws away.

**No withholding.** Every arm keeps all eight sessions in every step; `min_committed` is
400/204/77/77/364/362 and never 0. No cold jobs, no hidden warmups: the reported time is the
complete simulated timeline including proposal preparation, verification, correction,
discard and delivery.

## 4. Cost frontier

**Drafter accuracy sweep** (g = assumed generalization of the learned drafter on content the
n-gram cannot match; g is an *assumption*, swept, never measured). Commits at equal rows:

| g | ordinary | s8_default | s8_multi3 | best2 | rotate_m3 |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 3200 | **2378** | 918 | 918 | 2966 |
| 0.20 | 3200 | **2378** | 902 | 954 | 2966 |
| 0.40 | 3200 | **2378** | 923 | 903 | 2966 |
| 0.60 | 3200 | **2378** | 894 | 930 | 2966 |

The lifted-cap arm never crosses the unlifted stateless arm at equal rows, even at g=0.60.
Its *per-step* rate does rise (11.92 → 15.68 commits/step) but it buys that with rows
(41.6 → 56.2 rows/step) and resident state (26.7 MB). **No crossover exists in this model;
a decisive rejection of the cap lift, conditional on the dense-Q cost being real.**

**Row-cost sweep** (rho = per-row cost ÷ per-step fixed cost). Slowest rolling 10 s:

| rho | ordinary | s8_default | s8_multi3 | rotate_m3 |
|---:|---:|---:|---:|---:|
| 0.005 | 86 | 41 | 73 | **85** |
| 0.020 | 86 | 40 | 54 | **83** |
| 0.100 | 86 | 33 | 23 | **77** |

The floor degrades with rho for every proposing arm; the rotation degrades least.

## 5. Losslessness and controls

- **Greedy exactness: 0 committed tokens differ from the target's own token, in all six arms,
  at all four g values and both rho values.** Every committed token comes from a target draw;
  proposals only decide whether another row is visited.
- **Negative control.** `norepeat_m3` forbids re-proposing a source offset. It stays within
  0.4 % of `rotate_m3` (2955 vs 2966 commits) because the synthetic streams genuinely repeat;
  on the code-novel sessions the suffix source finds nothing and the arm collapses to ordinary,
  which is the intended failure.
- **Mutation control.** The learned path's eligibility is decided by one comparison
  (`active > max_active`, `runtime_internal.hpp:665`). Changing `max_active` from 3 to 8
  moves learned eligibility from 0 to 174 session-steps and commits from 2378 to 918 — the
  predicate is load-bearing and the artifact discriminates on it.
- **Original unchanged control** is `ordinary`; **strongest competitor** is `best2` under a
  lifted cap. At g=0 they are identical because my frozen drafter table knows exactly what the
  n-gram knows; they separate only at g≥0.2 (954 vs 902 commits). That equality is a property
  of my synthetic drafter, not evidence that best2 is worthless.

## 6. Gaps, and one thing my own check does not establish

- **Sampled mode is not stream-identical across arms, by construction of V.**
  `forward.cpp:554` keys the sampling RNG on `step_id`:
  `mix64(sp.seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(seq_id) << 32) ^ emit_index)`.
  Any schedule that changes how many target passes produce a given number of emitted tokens
  changes `step_id` at that position and therefore the realized sampled token. So at
  temperature > 0 the arms produce different realized streams even though every token is an
  exact draw from the target distribution. My `COMMITTED_TOKENS_DIFFERING_FROM_TARGET=2003`
  in the sampled run is **not** a losslessness measure — the target itself draws a
  non-modal token 15 % of the time by construction. Greedy exactness (0 differences) is
  established; sampled-law equality across schedules is **not**.
- The cost model is calibrated so that ordinary at 8 rows reproduces the archived,
  unqualified 8.64 tok/s slowest stream. That is an anchoring choice, not a measurement.
  No number here is a hardware speed.
- `kVocab`=129280, `HM_CONTEXT_MAX` and `HM_STEP_MAX_SLOTS`=256 are taken from the
  packet; context headroom is not binding in this model.
- Per-session delivery is modelled as end-of-step, so p99 gap and max stall are step
  quantised and understate intra-step jitter.
- `norepeat` is my reading of "no repeats"; if the coordinator meant a no-repeat *workload*,
  the code-novel sessions already provide it and the arm is redundant.

## 7. Exact next native integration surface

1. **`control-plane/src/main.rs:292`** — `HALOMESH_SPEC_ENABLED` default `false`. This one
   flag is the difference between zero proposals and a legal stateless source at S8. Nothing
   else in H or V needs to change to make the stateless path reachable.
2. **`kernels/runtime/src/spec.cpp:1124`** — `pack_drafts` skipping suffix slots is what makes
   the stateless source free of draft compute. Any integration must preserve that skip.
3. **Fairness, not legality, is the open work.** `s8_default` halves the slowest rolling ten
   seconds (86 → 40) because a session with matching history takes 16 draft rows while a
   novel session takes 1. The rotating subset in `rotate_m3` is the instrument that fixes
   it (83 vs 86) at the cost of aggregate rate (71.8 vs 92.7 commits/s). The scheduler to
   build is a **per-step subset chooser over the stateless source only**, keyed on each
   session's committed-token deficit, with the cap left at 3.
4. **If sampled parity across schedules is ever required**, the surface is the RNG key at
   `forward.cpp:554` (and `forward.cpp:505`, `forward.cpp:3139`): make it position-keyed
   rather than step-keyed. That is a V contract change and must not be made silently.

## 8. Named next test for coordinator A

On an authorized native run with `HALOMESH_SPEC_ENABLED=1` and `spec_max_active` **left at
3**, at eight sessions: compare (a) ordinary, (b) stateless suffix on all eight, (c) stateless
suffix on a deficit-keyed rotating subset of 3. Gate on greedy token identity against (a),
on the slowest complete rolling ten seconds per session, and on total target rows. Reject (b)
if it does not beat (a) on the floor. D225 covers the single forced rejection; D231 covers the
single-fork mathematics and should not be asked to price this, because the rival uses no fork.

## 9. Reproduce

`cd work/ma16 && ./run.sh` — builds under `flock -x .../limits/4 taskset -c 4`, runs the
g sweep, the rho sweep and the sampled run, writes `results.txt` and `manifest.sha256`.
Inputs bound in `inputs.sha256`; all six referenced input manifests verified OK before work.
