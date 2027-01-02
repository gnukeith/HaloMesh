# PLAN d248 — Eliminate decision work that cannot affect the next token

Destination: `work/d248` only in this isolated checkout. Lock/core:
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6 taskset -c 6`.
[Local workflow details omitted.]
no approvals. Coordinator A is integration owner and consumer. D230 owns merge-only
optimization.

## 0. Input accessibility (checked at outset)

All referenced inputs are present and accessible; no missing input.

- `cycle/compare-v1/p7`: manifest verifies (`sha256sum -c --quiet manifest.sha256` rc=0).
- `cycle/compare-v1/d220`: manifest verifies rc=0.
- `cycle/compare-v1/d179`: manifest verifies rc=0; its `inputs.sha256` is now present and
  verifies rc=0 (d220's earlier missing-file note is stale).
- `cycle/compare-v1/a154`: manifest verifies rc=0.
- `cycle/compare-v1/agreement`: manifest verifies rc=0.
- `V = reference-v8/kernels`; `V/runtime/src/forward.cpp` sha256
  `49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718`.
- `cycle/pinned/y20`: manifest sha256
  `8d4acbe2ecc0dee8768435ad846d61fd8ce0e0d446a82f07952c72d67cbca1e1`, verifies rc=0;
  base vs candidate differs only `runtime/src/dspine2.cpp` and
  `runtime/tests/test_runtime.cpp`; `forward.cpp` is identical to V.

No other workspaces, model payloads, logs, or private data are read.

## 1. Decision and source path

Map every production verification branch and side effect in `V/runtime/src/forward.cpp`
after target rows/row merge are fixed, then test one alternative: once the first
impossible continuation is known, skip the remaining pure host distribution
construction, packing, selection or synchronization for rows that cannot affect the
next token, without changing row merge, wire packets, or rank votes.

Branches to map before pruning:

1. Plan validation, slot resolve/restore, KV snapshot, rollback, `observe`, callbacks,
   cancellation (`kind == 3`), partial-offer resize (`resolve_drafts`).
2. `HeadRows::build` + `HeadProjection::prepare` (greedy argmax readback and
   `inline_pick_batch` rank vote; `kInlinePicks` chunks).
3. Prefill single-row sample (`prefill ? 1 : count`).
4. Greedy multi `greedy_commit_count`.
5. Greedy single `greedy_verify_picks` (stops at chunk-level first mismatch).
6. One-hot `verify_one_hot` (already stops at first mismatch/EOS).
7. Sharded unfiltered `verify_sharded_unfiltered_batch`: all-row `row_stats` stats
   kernel/D2H/`exchange_softmax_stats`, then per-run acceptance break, residual and
   bonus tasks, owner selection and exchanges.
8. General lossless: `pending_q_probs` prebuild from sharded rows (all drafts),
   chunked target gather (`g = min(want-r0, avail, kMaxBatchLogitsRows)`), sequential
   `verify_one_row` with `stop`, and `cyclic_verify_exchange` (owned rows computed
   before exchange, replay stops at first rejection/EOS/remaining).

The strongest already-short-circuited baseline is V itself: greedy/one-hot/sequential
lossless already break at first rejection, and sharded acceptance breaks per run.
Candidate only adds skips where baseline still does pure host work after a first
rejection is known.

## 2. Candidate, invariants and falsifiers

Candidate (strict packet/rank-vote preserving where required):

- Cyclic general lossless: during pre-exchange owned-row computation, after a rank's
  earlier owned row in the same exchange chunk rejects, hits EOS, or is budget-
  unreachable, skip later owned `verify_one_row` calls (host distribution build, RNG
  draw, residual construction, selection) and fill the same-size exchange slot with a
  valid non-accepted placeholder. Keep gather, row merge, exchange call count/length
  and replay unchanged. No rank may return before peers enter exchange.
- General lossless fallback q prebuild (when reached): keep every q gather packet
  unchanged, defer `build_distribution` until the row is actually verified, and skip
  q distribution construction after first rejection.
- Sharded unfiltered, greedy multi/single, one-hot, prefill: map and measure; do not
  change exchange packets/rank votes. Report no-reduction/reject where baseline is
  already short-circuited or packets would change.
- Rival/negative control: incremental sharded row-stats pruning (changes exchange
  rounds/geometry) measured only as a falsifier for "logical rows alone" claims.

Invariants that reject the candidate immediately:

- Any state disagreement vs baseline: committed token order, emitted/processed,
  finished/EOS, rollback rows, draft state, pending offers, cancellation reset,
  per-rank status, reachable-row RNG values and next-step RNG keys.
- Any early peer return / barrier mismatch / exchange length mismatch across ranks.
- Any change to row merge, wire packet geometry, or reachable rank votes.
- No paired complete-host-boundary reduction against the strongest already-short-
  circuited baseline (including full accept and first/middle/last rejection cells).

Falsifier (must make the artifact fail): candidate produces a different token/state,
deadlocks/returns early on an adversarial rank path, changes a reachable rank vote or
packet geometry, or paired critical-path timing shows no reduction / regression versus
the strongest baseline on the tested legal cells.

## 3. Legal shapes and experiments

- Legal shapes: `bs = 1, 2, 3` (default `spec_max_active=3`, learned drafts reachable
  per d220) and `bs = 8` only when forced (`adaptive=0` / `spec_max_active=8`).
- Draft depth `d = 1..8` (DSpine2 `kDspine2Block=8`, rows `count = d+1`, up to 9 rows);
  partial offers with unequal per-slot depths included in correctness tests.
- Rejection patterns: full accept, first draft reject, middle draft reject, last draft
  reject; plus EOS at first/middle/last, remaining-budget clip, cancellation mixed in
  batch, and adversarial cross-rank error/link permutations.
- Timing: paired baseline vs candidate complete host boundaries per rank (including
  dispatch of host operations, distribution construction, packing, selection,
  simulated exchange copy/barrier, state update) on `bs=1/2/3/8`; report critical-path
  max over 3 ranks and aggregate, medians/spread, slower pairs, and operation counts.
  No conclusion from logical row counts alone; no GPU/RDMA latency claimed.

## 4. Exactness, cost and evidence level

- Source extraction: C++ witness reads pinned V and y20 source, asserts exact anchors
  and extracts all constants/predicates; aborts on any missing/changed line or literal.
- Independent of upstream execution; reimplements only host decision/distribution
  semantics needed for the witness, with source-bound constants.
- Bounded synthetic fixtures only; no real weights, model, device, or payloads.
- Evidence level: L1 source math + L2 deterministic simulation + L3 host timing of the
  witness boundary. No engine speed, tok/s, TTFT, or parity claim.

## 5. Disposition rule and next named consumer

Disposition is REJECT if any state disagreement, early peer return, packet/row-merge/
rank-vote change, or no paired critical-path reduction against V's strongest
already-short-circuited baseline on required legal cells. Otherwise PASS with measured
scope, cost, uncertainty and gaps for coordinator A. Named next test for coordinator A:
if a reduced cyclic partial-offer path is still interesting, run a gated host-only A/B
of the actual `forward.cpp` verification boundary on matched synthetic fixtures with
real three-rank exchange stubs before any target timing.
