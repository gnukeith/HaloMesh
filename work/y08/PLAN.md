# y08 PLAN - DSpine2 greedy-default decision certificate

Assigned lane: a new DSpine2 **greedy default** decision architecture. Read-only inputs:
[Local workflow details omitted.]
`review/reference-v8` (actual source). Sole writable destination: `work/y08/`.
[Local workflow details omitted.]

## 1. Current full path and cost (from reference-v8, not assumed)

Greedy decode with the default early stop (`dspine2_min_cum_prob = 0.30f`,
`runtime_internal.hpp:1518`) walks tail depths `j = 1 .. eff_max_count-1`
(`dspine2.cpp:1990-2075`). Per depth, per rank:

1. `F32HostReduction score_red; begin(bs*k_cand)` then `finish(...)`
   (`dspine2.cpp:1997,2032`; `collectives.cpp:504-533`). Payload `pad*4 = bs*1024*4`
   bytes; mode is `TWO_ROUND_FP32` when `n*4 >= kPrefillModeBytes` (65536,
   `collectives.cpp:16,510`), i.e. **only at bs=16**. Zero-copy: one
   `sync_producer`, one RDMA collective, one host `memcpy` of `bs*1024*4` bytes.
2. `dspine2_select_token` (`dspine2.cpp:323-382`) per active sequence: one 1024-wide
   argmax scan **and** `denom += std::exp(double(score) - double(best_v))` over all
   valid candidates in merged order, then `prob = 1/denom` guarded by
   `denom >= 1.0 && isfinite`. That is `bs_active * 1024` host `std::exp` calls.
3. `dspine2_update_greedy_active` (`dspine2.cpp:426-439`) multiplies `cum_prob` and
   drops the sequence when `cum_prob < min_cum_prob`.
4. `dspine2_agree_error_and_payload` (`dspine2.cpp:592-622`): one inline exchange,
   `4 + 68 = 72` bytes, owner rank 0 in greedy mode.

So the score traffic the compact winner exchange would remove is
`bs*1024*4` bytes of RDMA payload per depth per rank (65536 B at bs=16, two rounds).
For scale: the same depth also ships `bs*kHidden*4 = bs*5120*4` bytes of FP32 input for
the tail `down_proj` reduction (`dspine2.cpp:2008-2018`), so the score allreduce is
exactly **1024/5120 = 20%** of the per-depth FP32 RDMA input payload, and the Pass-1
allgather is another `bs*8*1024*8` bytes once per block. The certificate therefore
targets a bounded slice of the critical path; it is not a claim about total step time.

## 2. Work to remove

The per-depth **score allreduce** (`bs*1024*4` B, 1-2 RDMA rounds) and **2/3 of the host
`std::exp` work**, while keeping the greedy stop decision bit-identical to the baseline.
Tokens, drafting, Pass-1, the hidden reduction and sampled mode are untouched.

## 3. Certificate architecture (the thing being built)

Per depth, per active sequence, greedy, `min_cum_prob > 0`:

* **Tier 0** - reuse the existing 92-byte compact winner payload unchanged. It yields the
  exact token and the exact `best_v`, hence three exact `std::exp` terms (one per rank
  local best) that every rank computes identically. That gives a rigorous **lower** bound
  on the baseline's `denom`, which can only certify *deactivation*.
* **Tier 1** - one more inline exchange carrying each rank's own partial sum of the same
  `std::exp` terms, computed with the now-known exact `best_v`, as **float32 with an
  outward-rounded enclosure**. Combines into a rigorous interval for `denom`, hence an
  interval for `step_prob`, hence an interval for `cum_prob`. Decide if both endpoints
  agree with `cum < min_cum_prob`.
* **Tier 2** - only for sequences Tier 1 left ambiguous: one inline exchange carrying the
  same partial sums as **doubles** (up to 11 sequences per 92-byte payload).
* **Tier 3** - only if Tier 2 is still ambiguous: exact repair, i.e. fetch the full score
  rows for those sequences/depths and recompute the baseline's sequential sum exactly.

Intervals are carried across depths. `cum_prob` after depth 0 is **exact** (Pass-1 scores
are already replicated), so the carried interval starts as a point.

## 4. Assumptions, and what is *not* assumed

* **Not assumed:** that `std::exp` is correctly rounded, monotone, or accurate to any
  bound. Every `std::exp` value used by the certificate is *computed by the owner rank
  with the identical expression the baseline uses*, so only **determinism** is used.
* **Required precondition (new, and checkable):** the three ranks' `std::exp` must be
  bit-identical, because the baseline's semantics are "rank 0's `denom`" (the agree
  exchange adopts the owner's decision) while the certificate sums three per-rank
  partial sums. Verified by a one-time probe-digest handshake; on mismatch the certificate
  path is disabled and the baseline path runs. This narrows the deployment envelope and is
  reported as such.
* **Structural result to prove and test:** any *one-round* certificate whose receiving rank
  must bound `std::exp` at arguments it does not hold needs a property of `std::exp`
  beyond determinism (monotonicity at minimum). That is why Tier 1 is a second round.
* IEEE-754 double `+ * /` and comparison are correctly rounded and monotone; all
  enclosure arithmetic uses explicit `nextafter` outward rounding; `-ffp-contract=off`,
  no fast-math. Ties follow the baseline rule exactly (score desc, id asc) and the merged
  score is reproduced as `(p0+p1)+p2` so `-0.0f` normalises to `+0.0f` as in the
  baseline. Non-finite and out-of-vocab entries are filtered exactly as the baseline does.

## 5. Conditional end-to-end opportunity, and the counterargument

Opportunity: per depth, `bs*1024*4` B of RDMA payload and 1-2 RDMA rounds disappear,
replaced by 2 inline rounds of <=92 B; host `std::exp` calls drop from `bs*1024` to
`bs*1024/3` per rank. Counterargument: the certificate still has to put each rank's own
scores on the host to evaluate `std::exp` there, so a `bs*1024*4`-byte device-to-host
copy replaces the baseline's host `memcpy` of the same size, and one inline round is
added. Whether that is a net win is a latency question that cannot be settled on CPU.

## 6. Minimal disproof

A differential that runs the **actual reference-v8 source functions** (extracted verbatim,
compiled against a CPU shim) against the certificate path on identical synthetic rows and
requires bit-identical tokens, per-depth `active_mask`, statuses and exact `cum_prob`
wherever the certificate claims exactness. Any mismatch, or any certificate decision that
is not reproduced by the baseline, falsifies the design. Shapes: K in {3,8}, S in {1,8,16}.

## 7. Exactness and independent validation

Exactness is claimed only for the decision, never for a recomputed `denom`. Independent
validation is the paired blind review required by `review policy`; this lane
produces no approval and spawns nothing.

## 8. Future isolated hardware protocol (not run here)

On a dev machine, with the patch applied to a private copy: A/B the same captured batch at
S in {1,8,16}, K in {3,8}, measuring per-depth wall time, RDMA payload bytes, host `exp`
count and producer-sync count; require identical emitted token streams. No cluster work.

## 9. Retention and fallback experiment

Retention: keep per-depth local score rows for the block (worst case
`7 * bs * 1024 * 4` = 458,752 B at S=16) so Tier 3 is one exchange instead of a device
re-run. Fallback experiment: force ambiguity (a threshold placed inside the enclosure) and
show the repair reproduces the baseline decision; then delete the journal and show the path
fails closed with an explicit error rather than deciding.

## 10. Reporting

`REPORT.md` with counts (readback bytes, wire bytes, synchronisation rounds, ambiguous
groups, tier usage), the falsifiable conditions for >=3x, the counterexamples, and the
first failure. No timing claims from CPU counts.## 11. Revisions after implementation

Recorded here so the plan and the delivered artefact can be read together.

* **Threshold model corrected.** The real call site (`dspine2.cpp:1803`) passes a `float`
  `dspine2_min_cum_prob`, so θ is `double(0.30f)`, not the double literal `0.30`. The
  harness now mirrors the call site; θ(S=1) = `0.30000001192092896`.
* **Tier 3 re-scoped.** The journal repair is implemented and tested, but the recommended
  tier 3 is now `cert_done = false` → run the verbatim baseline body for that depth: no
  journal, no extra host RAM, worst case = the baseline's own cost for that depth. The
  journal is only cheaper when `|A| * j < bs`.
* **Readback corrected.** The baseline pays `bs*k_cand*4` B of host `memcpy` out of
  `slot.result` (`collectives.cpp:531`); on the zero-copy path the certificate's readback
  is **0 B** because `slot.tx` is already host-visible after `sync_producer`. The dense
  D2H figure in the counters is the conservative model.
* **Knife-edge construction added.** Random probing cannot reach the threshold, so a
  vernier cascade places rows exactly on it. This is what exercises tiers 2 and 3.
* **Case-construction defect found and fixed.** `dspine2_merge_topk` returns a row blocked
  by rank; the knife-edge builder originally assigned scores in slot order, giving rank 0
  the whole denominator (rank 1's terms summed to 3.2e-50). Caught by CE-K, which found no
  flip until the pattern was permuted — it now flips at 1 ULP.
* **Transport glue tested, not asserted.** `dspine2_agree_error_and_payload` only returns
  the owner's payload, so the certificate needs an allgather over the same
  `exchange_inline`; that helper is compiled and tested in the harness and shipped in the
  patch.
* **Sampled mode.** The verbatim sampled path is now exercised once, to show it still runs.
  The certificate is guarded on `greedy && min_cum_prob > 0.0` and must never touch it.
