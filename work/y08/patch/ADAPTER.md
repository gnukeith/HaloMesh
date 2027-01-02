# dspine2_greedy_cert_step — adapter contract

**Status: not implemented.** This lane has no HIP toolchain and cannot compile against
`kernels/runtime/`. The patch in this directory is a seam: it adds the tested certificate
header, the tested allgather helper, the `host_visible()` accessor, and a comment marking
the insertion point. This file is the contract for the one piece left out.

The reference implementation of the ladder is `run_cert()` in
`../src/y08_block.inc`, which drives the same `y08::` primitives over a 3-rank simulated
fabric and is exercised by 191 checks.

## Where it goes

`dspine2.cpp`, inside the tail loop, **after** the scoring kernel and **before**
`score_red.finish(...)` — exactly where the `y08 SEAM` comment sits. At that point this
rank's own score slice exists and no collective has run.

## Guard

Only when `greedy && min_cum_prob > 0.0 && dspine2_cert_enabled(e)`. That is precisely the
condition under which the baseline passes `&pj` to `dspine2_select_token`
(`dspine2.cpp:2038`). Sampled mode and the drafting draws must never enter here; the
harness proves the verbatim sampled path still runs, and proves nothing about a certificate
on that path because there must not be one.

## Preconditions (check at engine start; fail closed)

1. `y08::exp_zero_is_one()`.
2. `y08::exp_parity_digest()` identical on all three ranks. Exchange the three 8-byte
   digests with `dspine2_inline_allgather` and disable the certificate on mismatch.
   **This is the one new precondition the baseline does not have**, and CE-K shows it is
   load-bearing: a 1-ULP per-rank `std::exp` divergence flips a decision.
3. Payload fits: `4 + 92`, `4 + 72`, `4 + 92` all `<= sizeof(ex.local)`.
4. `k_cand <= 1024`, `bs <= 16`.

## The local slice

* Zero-copy path (`score_red.slot.tx` non-null): call `score_red.host_visible(e)`, then
  read `slot.tx` in place. **No D2H, no memcpy.** This is strictly better than the
  baseline, which still pays `bs*k_cand*4` B of host `memcpy` out of `slot.result`
  (`collectives.cpp:531`).
* Otherwise: D2H this rank's own slice. Better still, prefer the `compact_cand` layout —
  see the open questions below.

## Tiers

| Tier | Wire | Decides |
|---|---|---|
| 0 | 92 B allgather (existing compact winner payload, byte for byte) | exact token, exact `best_v`, `e_max`, rigorous **lower** bound on `denom` — can certify *Deactivate* only |
| 1 | 72 B allgather of per-rank float32 partial sums taken at the **exact global** `best_v` | outward-rounded box on `denom`/`step_prob`/`cum_prob` |
| 2 | 92 B allgather of raw doubles for the ambiguous set (<= 11 sequences) | removes the float32 transport width; the accumulation-order width remains |
| 3 | — | **return `cert_done = false`** |

## Tier 3: fall back, do not repair

The recommended tier 3 is to set `cert_done = false` and let the caller run the verbatim
baseline body for that depth. It preserves semantics by construction, needs no journal and
no extra host RAM, and its worst case is exactly the baseline's own cost for that depth.

The harness implements and tests the alternative — a per-depth row journal — and reports
its cost (`repair_B = 4096`, `repair_rounds = 1`, `journal_B = 8192` at bs=1, K=3). It is
only cheaper when `|A| * j < bs`, where `|A|` is the ambiguous set size and `j` the depth.
At S=16, K=8 the journal costs 458,752 B of host RAM per rank. Ship the fallback first.

## Write-back when `cert_done`

Mirror the baseline's post-agree block: for every processed sequence validate
`local_agree.toks[b] < kVocab`, write `prev_toks.tok[b]` and `seq.pending_drafts[j]`,
set `active_mask = local_agree.active_mask`, then `continue`.

No agree exchange is needed: every rank computes the mask from the same allgathered bytes,
and the combine uses only `std::exp` at arguments every rank holds plus IEEE arithmetic.
The harness verifies all three ranks produce identical verdicts **and identical boxes** at
tiers 0, 1 and 2 (`ranks_agree`, 0 disagreements over 48 blocks).

## What it must never do

* Never guess. If it cannot certify, `cert_done = false`.
* Never skip the exchange on a down fabric — `dspine2_inline_allgather` returns
  `HM_ENGINE_E_RDMA` there, unlike `dspine2_agree_error_and_payload`, which returns
  `local_st` and would let the certificate run on one rank's data alone.
* Never touch `cum_prob` when `min_cum_prob <= 0`; the baseline does not either, and the
  harness has a regression check for exactly this.
* Never drop the multiply on a depth where it deactivates the sequence — the baseline
  multiplies `cum_prob` first, then compares. Another regression check.

## Open questions for the dev machine

1. **`compact_cand` layout.** When `compact_cand` is true the scoring kernel writes a
   slice compacted to this rank's head range (`step_compact_cnt[j-1]` entries), so
   `build_p1` / `local_partial_sum` must iterate that layout with the matching id list
   rather than the dense `bs*k_cand` row. The harness models only the dense layout.
2. **`host_visible()` must be compiled against the real `collectives.cpp`** — it calls the
   file-static `sync_producer`.
3. **Governor.** Decide per block whether to use the certificate, from the previous block's
   ambiguous rate, so a pathological stream cannot cost more than the baseline.
