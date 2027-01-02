# A3 PLAN — causal proposal policy from verified past only

[Local workflow details omitted.]
CPU core 4 only (`flock -x .../limits/4 taskset -c 4`), one job, host-only g++,
no HIP/Cargo, no network, no model, no hardware, no services, no commits.
Inputs read-only: V=`../reference-v8/kernels`, P=`cycle/public`,
`cycle/dspine-source`, `cycle/a09`, `cycle/y03`, `cycle/upstream/exllamav3`
(source text only, never executed). Token ids only; no tokenizer here — the
coordinator maps text to ids separately.

## 1. Current full path / cost

Proposal decision path in V, in execution order:

1. `forward.cpp` `TokenSink::emit` appends each **committed** target token to
   `SeqState::history` (`forward.cpp:2752`), then `requests[pending++] =
   {s, emitted_tokens.back()}` (`forward.cpp:3301`). So history is verified past.
2. `spec.cpp plan_drafts` (`spec.cpp:1128`) arbitrates the source:
   external seed → `ngram_draft` suffix if `n>=6 || (n>=4 && ema_accept<n)` →
   otherwise the trained drafter with `k=min(remaining, draft_cap, source_max)`.
3. `allocate_drafts` (`spec.cpp:1096`) shares `kSpecBatchRows-max(active,reqs)`
   draft rows by `weight/(1+granted)`; `pack_drafts` (`spec.cpp:1119`) then
   **skips every `suffix_hit` slot**.
4. `run_drafts_budgeted` → `dspine2_draft_batch` / `dspark_draft_batch` /
   `dfly_draft_batch`; `dspine2_hybrid_suffix_extend` (`dspine2.cpp:470`)
   appends history tokens after a DSpine2 block.
5. `engine.cpp step_plan_build` / `batch_draft_counts` (`engine.cpp:1690`)
   size the verify rows; `forward_execute` verifies, `observe(count, valid_rows)`
   (`forward.cpp:3293`) updates `ema_accept`, then `emit` extends history.

Cost actually charged today: drafter rows (trained only), verify rows, host
probes (unbounded in the ledger — there is no probe ledger at all).

## 2. Work to remove / defects to fix

D1 external seeds are charged **0** draft rows while proposing up to
   `min(suffix_limit, remaining, seed.size())` tokens (`spec.cpp:1078`,
   `plan_drafts` `continue`).
D2 suffix slots reserve `granted` draft rows that `pack_drafts` never uses,
   and the granted value can be below the length actually proposed.
D3 `DraftQuota` weight for a suffix hit is the whole proposed length
   (`runtime_internal.hpp:720`), so a long copy dominates the allocator and
   starves trained drafters in the same batch.
D4 one scalar `ema_accept` is shared by every source, so a history hit
   inflates the statistic that gates the trained drafter and vice versa.
D5 `ngram_draft` selects on **context match length** only. A long context
   match whose continuation is contradicted by other past occurrences is still
   proposed at full length — V's own `test_suffix_backoff_a19` reproduces this
   as a "false-suffix storm" (49 charged drafts, 0 accepted).
D6 `observe` special-cases exactly one censored shape (`rows==2 && emitted==rows`,
   `runtime_internal.hpp:651`). Truncated plans, EOS stops and mid-proposal
   mismatches all leave drafts executed-but-unverified with no representation.

## 3. Assumptions

- Speculative verification is lossless: committed tokens are the target's own,
  so a policy that charges fewer proposals for the same commits cannot change
  output. This is the only licence for "fewer proposals".
- Token ids are opaque; only `< vocab` and equality matter.
- A supplied trained trace is causal only if its producer is; the policy cannot
  verify that, so it records provenance and an offline audit checks it.

## 4. Conditional end-to-end opportunity

With the brief's rule `c/(b*r)` (commits per step `b` baseline, `c` candidate,
whole-step time ratio `r`), and `r` bounded by the row charges, the candidate
wins iff `c/b > r`. Removing a fraction `f` of charged proposal rows at speed
`s` with added cost `h` gives `1/(1-f+f/s+h)`; this study removes rows without
adding work (`h` = the witness probe, charged separately). No timing is
measured here, so no speed is claimed.

## 5. Counterargument

A corroboration rule can suppress a legitimate single-occurrence copy, and a
policy that offers fewer proposals can commit fewer tokens per step. Both are
measured, not assumed away; the genuine-edit fixture exists to catch
over-suppression.

## 6. Minimal disproof

Transcribe V's shipped policy exactly and reproduce V's own A19 oracle numbers
(`want_n`, `want_back`, `want_offer`, `total==49`, `post_backoff==1`). If the
transcription cannot reproduce them, the baseline is wrong and no comparison
stands.

## 7. Exactness

Integer-only decision arithmetic in the candidate (no float ties), fixed-point
free, state canonical and byte-serialisable. Baseline keeps V's float EMA
because it is a transcription.

## 8. Independent validation

None available in this lane. Every claim is produced by a run, and each control
must fail on the property it targets.

## 9. Future isolated hardware protocol (not run here)

Feed real MTP/DSpine2 traces through the frozen interface on a dev GPU, run the
same eight-session ragged batch, and compare charged rows and commits per step.

## 10. Retention and fallback

If the candidate loses on a fixture, keep it reported as a negative result and
keep V's policy. The frozen interface and ledger stand on their own.
