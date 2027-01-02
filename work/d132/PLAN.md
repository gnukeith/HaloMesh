# d132 PLAN — one-leaf alternative through production state dependencies

## Decision

Can x08's one extra leaf (same absolute position as the primary leaf) run through
every production state dependency — attention mask, shared window ring,
compressor/pages, recurrent/history state, speculative state — and still deliver
next-turn parity?

Verdict target: **YES only if an executable witness passes every dependency and a
sibling-swap control leaves the alternative branch invariant**. Otherwise hand the
exact blocker to A and the coordinator.

## Inputs (read-only)

- `V` = `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels` (equal to
  pinned x08 `base/` on inspected runtime files).
- `cycle/pinned/x08` = base, candidate, 37.1 KB candidate patch.
- No other checkout, agent output, payload, device, network, or service is read.

## Current full path / cost (source-derived, not measured)

1. Production greedy verify uses `V = min(K+1, ...)` contiguous rows
   (`spec_verify_plan`); row `r` has `abs_pos = start_pos + r`. A mismatch at the
   fork row emits `V-1` tokens and, unless stopped by EOS/max-tokens, needs one
   more target traversal to obtain the next token.
2. x08 adds one row at `abs_pos = alt_pos = start_pos + V - 1` and sets
   `slot.token_count = V + 1`. One extra row is computed in the same target pass.
   It can eliminate **at most one** later target traversal, only when the fork-row
   target token equals the alternative and generation continues. Primary choice
   and third-token mismatch eliminate **0** traversals while still paying the
   extra row and any fork-state hook cost.
3. Speed formula from the directive is conditional and unmeasured here:
   `1/(1-f+f/s+h)` where `f` is the exposed fork-mismatch fraction, `s` is the
   same-pass speedup, `h` is added cost. No hardware, no native weights, no
   parity run: evidence is L1/L2 host only, never a speed claim.

## Single hypothesis vs rival

- **H (x08):** one frozen alt row at the sibling's absolute position can use the
  existing production mechanisms (tail bank, tree mask, keep-set commit) to match
  a serial forward of the alternative token and leave complete next-turn state.
- **Rival (blocked):** production linear row-position and row-history invariants
  are not optional hooks. At least one omitted dependency (indexer page table,
  Engram history stream) observes the sibling's state, so same-pass and next-turn
  parity fail even if the enumerated DeviceGaps are implemented.

## Work to remove / not do

- No engine edits, no candidate enablement, no cluster/device work.
- Do not rely on x08's host `walk_two_leaf` or `fork_key_index` as proof they run.
- Count traversals, not rows saved; never infer tok/s from this witness.

## Minimal disproof / executable artifact

`witness.cpp` (plain host C++17, no upstream execution) checks exact source
predicates and outputs PASS/FAIL per dependency plus controls:

1. **Activation/front path:** `DeviceGaps::complete()` false; `pending_alt_valid`
   never written by candidate; production `forward_execute` run loop rejects
   `row.abs_pos != run.p0 + k - i` for an alt row.
2. **Engram history (recurrent, omitted from x08):** production consumes plan rows
   in order and mutates one `SeqState::eng_hist`; alt row sees sibling token as
   previous token. Exact production hash (constants/formula from V `math.cpp` and
   `engram_io.cpp`) changes when sibling is swapped; reference serial alt hash is
   invariant to sibling swap.
3. **Indexer top-k page collision (attention, omitted from x08):** layer 20,
   cr=1, `alt_pos=512`, 513 groups > `kIndexTopK=512`. Reference alt row indexes
   its own latent/key at group 512; fork's indexer reads production page group
   512 containing primary sibling. Construct tie-free integer score order where
   top-512 sets differ (`{0..511}` vs `{1..512}`). Controls: swap sibling mirrors
   mismatch; replace shared page group 512 with alt data restores equality.
4. **Shared ring / compressor mapping:** production run count `V+1` maps alt row
   to `alt_pos+1`; cr=2 closes pair `(alt_pos, alt_pos+1)` mixing primary and alt
   and stores primary in even comp_state slot; cr=1 packs primary at page group
   `alt_pos` and alt at `alt_pos+1`. Reference alt commit needs alt at `alt_pos`.
5. **Attention tree-mask limit:** `hm_sparse_mla` rejects `p.tree` when total
   `p.m > 16`; x08 bounds `kMaxForkRows` per slot only. A multi-slot batch of six
   V=2 forked slots has `rows=18` -> invalid. Single-slot control `rows<=16` passes.
6. **Speculative state:** `observe(V+1, V)` differs from production `observe(V,V)`
   for V=2 (EMA/backoff state) if the fork row count is passed unchanged.
7. **Traversal accounting:** exhaustive outcome table for `V=2`: only continuing
   alt choice eliminates one target traversal; every fork pays one extra row.

## Exactness / assumptions

- Hash and rank-order checks use exact uint64/int arithmetic; chosen scores are
  strict with gap 1 so ordering is unambiguous in any rounding mode. No model
  weights, floating-point tie, or hardware measurement is used.
- Indexer score ordering is a synthetic positive instance of the production
  indexer path; it tests the structural fact that page group `alt_pos` is shared
  by sibling and alt, not a claim about trained model weights.

## Independent validation / controls

- Negative control `swap_sibling`: swap primary and alternative candidate tokens
  while keeping the committed prefix and alt-branch target token fixed where
  applicable; the production-contaminated alt calculation must change, proving
  sibling dependence; reference calculation must not.
- Positive control `remove_sibling` (indexer): substitute alt latent/key at page
  group 512; fork selection must equal reference selection.
- Source trace cites exact V lines for every modeled rule (in REPORT.md).

## Future isolated hardware protocol (not run)

Only after all DeviceGaps and omitted dependencies exist in a reviewable patch:
build on dev machine, run host parity gate on greedy/sampled cases, then isolated
cluster A/B with native weights and guard enabled, counting only realized
traversal eliminations and tail latency. Rollback = keep x08 gate off / reject
fork plans (current fail-closed).
