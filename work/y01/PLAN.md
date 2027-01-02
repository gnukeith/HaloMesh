# Y01 PLAN — native-MTP bridge after a corrected token (CPU, isolated)

Lane: Y01, speculative breakthroughs. Writable: `work/y01/` only. CPU core 5, one job.
Inputs read (read-only): `cycle/{a01,a06,public/drafters,upstream}`, `../reference-v8/kernels`.
[Local workflow details omitted.]

## 1. Current full path and cost (from source, not measured)

Per decode round, one slot (reference-v8/kernels/runtime/src):

1. `plan_drafts` (spec.cpp:1134) sets `k = min(remaining, draft_cap(...), drafter cap)`;
   `pack_drafts` (spec.cpp:1119) builds a slot `{base, k, anchor, slot, pos = s->processed}`.
2. Proposal: exactly one of three mutually exclusive proposers
   (`run_drafts` spec.cpp:1474 / `run_drafts_budgeted` spec.cpp:1431):
   DSpark native MTP (`dspark_draft_batch` spec.cpp:354), DFly2 (`dfly_draft_batch` spec.cpp:846),
   DSpine2 (`dspine2_draft_batch` dspine2.cpp:1514).
3. Target verify: V = k+1 rows in one forward (forward.cpp:3052 `verify_sharded_unfiltered_batch`),
   then per row `verify_one_row` (forward.cpp:3113): greedy compare, one-hot, or exact
   rejection sampling against the recorded q.
4. Rejection: `valid_rows = spec_valid_rows(count, emitted)` (runtime_internal.hpp:1671),
   transactional rollback of window ring, compressor state, pages, engram history
   (forward.cpp:3240-3289); `s->processed += valid_rows`; `observe(count, valid_rows)`.
5. Next round anchors on `emitted_tokens.back()` (forward.cpp:3305) and re-enters step 1-2.

Cost structure in row-layer units (counts from source, per-layer cost NOT measured):
target verify = 40 layers x V rows; DSpark = 3 MTP stage layers x m rows (+ m sequential
Markov head passes, 43104x256 each); DSpine2 = 3 stages x 8 rows + spine/qsp/tail;
DFly2 = 40 layers x 6 rows.

## 2. Work this lane removes

The re-entry in step 5. After a rejection the engine re-enters the configured block drafter
(or, when `backed_off()`, drafts nothing and probes with one draft every `kDraftProbeSteps`
steps via the same expensive drafter). The proposal here: for a slot that just rejected,
produce the next candidate(s) from the target's own native MTP (DSpark) instead, at ~3m
row-layers instead of a full drafter round. Draft law unchanged: same trunk, same Markov
head, same q recording; only the scheduler chooses a different proposer for that slot/round.

## 3. Assumptions and the counterargument

A1. Both weight sets can be resident. **Refuted by source**: with a draft section configured
    the loader erases every MTP-section tensor (loader.cpp:2056-2060) and sizes
    `w.layers` to `kLayers` (loader.cpp:1743); duplicate tensor names are a hard load
    failure (loader.cpp:2242); `mtp_seed` no-ops and `dspark_draft_batch` returns
    `E_INVALID` (spec.cpp:252, 355). So today the bridge is structurally excluded, not
    merely unimplemented.
A2. Hidden-state readiness. `mtp_seed` reads `main_hidden` at stride
    `kMtpLayers*kHidden`, but DSpine2 mode writes the same layers 37/38/39 at stride
    `kDspine2AuxLayers*kHidden` (forward.cpp:1890-1898) — a layout mismatch, not a data gap.
A3. Position readiness. `DraftGroup::Slot::key` (runtime_internal.hpp:727) reads ring
    positions [pos-n, pos-1] and takes the anchor row from the block's own values, so a
    draft anchored on the corrected token needs no ring entry at the corrected position.
    This is the load-bearing claim of the lane and is tested, not assumed.
Counterargument: acceptance of a native-MTP candidate after a rejection may be far below a
trained block drafter's, and the engine already has a cheap model-free proposer (suffix/ngram,
spec.cpp:1160-1180) plus a backoff that costs zero when idle. The bridge must beat both.

## 4. Minimal disproof

A CPU fixture where (a) the ring is seeded with rejected rows (as if seeding preceded
verification) and the proposal changes, proving position readiness is load-bearing; and
(b) the bridge proposal is not bit-identical to the DSpark-only proposal for the same state,
which would mean an altered draft law.

## 5. Exactness

Greedy: emitted sequence must equal the no-spec target sequence token for token.
Sampled: acceptance `u*q_d < p_d`, correction from `max(p-q,0)` normalized, bonus row from
pure `p`, with the engine's RNG derivations. No test may let a proposal see the target's
continuation.

## 6. Independent validation

Every claim gets a discriminating negative control that must fail on the broken behaviour
and pass on the fixed one. No self-approval; no reviewer spawned from this lane.

## 7. Future isolated hardware protocol (not run here)

Load a target shard that keeps its MTP section plus one draft section under renamed keys;
measure solo and 8-stream decode with bridge off/on, greedy parity against no-spec, and
sampled distribution parity. Requires owner approval and the pre-deploy review gate.

## 8. Retention and fallback

If the bridge loses on measured acceptance, keep the source-level findings (blockers A1/A2,
readiness rule A3) and delete the scheduler. Fallback experiment: bridge only in the
`backed_off()` probe slot, where the alternative is one expensive-drafter round every 4 steps.
