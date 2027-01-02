# A3 REPORT — causal proposal policy from verified past only

Lane A3. Sole writable destination `work/ma3`. Core 4 only, one job, host g++,
no HIP/Cargo, no network, no model, no hardware, no services, nothing committed.
Worktree source unchanged (`git status` shows only untracked `work/`).

## 1. Decision

A proposal policy that reads **only verified past** is built, is provably causal
on a frozen interface, and charges every proposal exactly. Whether it beats V's
shipped policy is **fixture-dependent and decided by a cost ratio this study
cannot measure**. It wins where V's history proposals are long and mostly
wasted; it loses where proposals are already short and mostly accepted. That is
the finding, not a hedge: see §6 and §7.

## 2. What was built

| file | role |
|---|---|
| `src/a3_iface.hpp` | frozen test interface: verified past, declared traces, previous outcome, ledger, conservation laws |
| `src/a3_history.hpp` | `TokenHistory` transcription, V's `ngram_draft`, candidate enumeration, corroboration, seed provenance |
| `src/a3_baseline.hpp` | exact transcription of V's shipped policy (plan_drafts, allocate_drafts, pack_drafts, observe, draft_cap, spec_verify_plan, batch_draft_counts) |
| `src/a3_candidate.hpp` | the A3 causal policy |
| `src/a3_harness.hpp` | step loop with the causal boundary; the target stream never reaches a policy |
| `src/a3_fixtures.hpp` | deterministic id-only fixtures, labelled synthetic |
| `src/a3_main.cpp` | 68 checks with paired discriminating controls, plus the A/B |

Tokens are opaque `uint32` ids. No tokenizer is used here; the coordinator maps
text to ids separately.

## 3. The causal boundary

A policy receives, per step and per sequence: the verified past, per-source
traces (`Absent` when no model trace exists), an optional external seed, and
the step budgets. It receives the target continuation **never**; that stream
lives only in the harness. Results re-enter a policy only as the `Outcome` of a
step already verified. `forward.cpp:2752` appends each committed token to
history before the next `DraftRequest` is built (`forward.cpp:3301`), so
"verified past" is exactly V's own `TokenHistory`.

## 4. Defects found in V (source-verified, L1)

- **D1** An external seed is charged **zero** drafter rows while proposing up to
  `min(suffix_limit, remaining, seed.size())` tokens (`spec.cpp:1078`;
  `plan_drafts` `continue` at `spec.cpp:1157` leaves the quota at zero).
- **D2** A suffix hit reserves `granted` drafter rows that `pack_drafts`
  then skips (`spec.cpp:1123`), and `granted` can be below the length
  actually proposed. Reserved ≠ consumed.
- **D3** `DraftQuota` weight for a suffix hit is the whole proposed length
  (`runtime_internal.hpp:720`), so a long copy dominates the allocator and
  starves trained drafters in the same batch.
- **D4** One scalar `ema_accept` is shared by every source
  (`runtime_internal.hpp:636`), so a history hit moves the statistic that
  gates the trained drafter.
- **D5** `ngram_draft` selects on **context match length** only
  (`spec.cpp:976`). A long context match whose continuation other past
  occurrences contradict is still proposed at full length. V's own
  `test_suffix_backoff_a19` reproduces this as a false-suffix storm: 49
  charged drafts, 0 accepted.
- **D6** `observe` special-cases exactly one censored shape
  (`runtime_internal.hpp:651`). Truncated plans, EOS stops and mid-proposal
  mismatches leave executed-but-unverified drafts with no representation.
- **D7 (new)** V's tie-breaking depends on request order.
  `allocate_drafts` compares `weight*(1+granted)` with a strict `>` over
  plan order (`spec.cpp:1096`), so equal weights fill the earliest request
  first. Control S3 shows V's decisions change when the request order is
  reversed; the candidate's do not.

## 5. The candidate rule

Propose the longest continuation the past's own occurrences of the same context
**agree** on: at each depth, at least one independent occurrence must still
agree and the agreeing occurrences must outnumber those that break exactly
there. A witness that runs out of verified tokens stops voting; absence of
evidence is not contradiction. With no other occurrence, a context match at V's
own 12-token cap is admitted and a shorter one is not. Corroboration compares at
most 32 tokens deep; a continuation corroborated that deep is treated as
corroborated to the full cap, which keeps host work finite.

Provenance: a history proposal is a verbatim copy of this sequence's own
verified past. An external seed is admitted only when **every** id is proven to
be such a copy **and** it passes the same corroboration; otherwise it is refused
and the refusal is counted.

Eligibility is bound to the real configs: history `suffix_limit=128`,
`suffix_min=4`; native MTP `dspark_block_size=5`; DSpine2
`block_size=8` with 8 padded drafter rows per slot; DSpine2 takes precedence
over MTP exactly as in `run_drafts`. **DFly is present in V and deliberately
unbound here**, so it is never eligible even with its weights loaded.

A source without enough evidence may only be offered at depth one, at most once
per probe period, and the probe is charged. Selection is expected accepted depth
per charged row in exact integer arithmetic; ties resolve by charge, then source
index, then sequence id.

## 6. Results (L2 simulation on synthetic fixtures — not a model claim)

Identical committed tokens in every row: speculative verification is lossless,
so a policy that charges fewer rows for the same commits cannot change output.

| fixture | V offered / accepted | A3 offered / accepted | c/b | rows/step b → c | wins iff |
|---|---|---|---|---|---|
| A19 pattern break | 128 / 0 | 0 / 0 | 1.000 | 3.00 → 1.00 | any r < 1 |
| A19 drift | 756 / 47 | 52 / 41 | 0.739 | 45.47 → 3.26 | F/ρ < 116.3 |
| genuine burst | 504 / 85 | 217 / 81 | 0.964 | 5.71 → 2.95 | F/ρ < 70.8 |
| code | 354 / 208 | 295 / 179 | 0.913 | 2.16 → 1.89 | F/ρ < 1.03 |
| debugging | 138 / 113 | 121 / 90 | 0.946 | 1.35 → 1.29 | **cannot win** |
| edits | 978 / 350 | 423 / 317 | 0.831 | 7.04 → 3.17 | F/ρ < 15.8 |
| reasoning | 0 / 0 | 0 / 0 | 1.000 | 1.00 → 1.00 | any r < 1 |

With step time modelled as `F + ρ·rows`, the brief's `c/(b·r)` becomes
`F < ρ·(q·R_b − R_c)/(1−q)`, `q = c/b`. **F and ρ are unmeasured**, so the
last column is a condition to test on hardware, not a speed claim.

## 7. Negative results, preserved

- **The candidate is not a uniform improvement.** On `code` and `debugging`
  it commits fewer tokens per step and its charged rows do not fall fast enough
  to compensate: `debugging` cannot win under any F/ρ, and `code` needs
  F/ρ < 1.03, which is not plausible for a step with a fixed cost.
- **The candidate's host cost is 2–8× V's** (probes/step: code 4 vs 2,
  debugging 2 vs 1, edits 10 vs 4, burst 32 vs 4, A19 drift 62 vs 41). The
  F/ρ bound counts device rows only, so it is an upper bound on the candidate's
  advantage until the host cost is measured.
- **A short context match with a unique occurrence is suppressed.** That is a
  deliberate cost: it is the same shape as the false-friend hazard.
- **Template and pool seeds are refused.** `HM_DRAFT_SOURCE_TEMPLATE` and
  `HM_DRAFT_SOURCE_POOL` carry another sequence's tokens, so a
  verified-past-only policy cannot establish their provenance. V supports them;
  this policy does not. Binding them requires a provenance rule this study does
  not define.
- **No claim about MTP or DSpine2 quality is possible here.** There is no
  matched target logit, activation, RNG or per-token client tape in this packet,
  so trained traces are `Absent` in every reported run and the A/B compares
  history policy against history policy. The synthetic labelled traces exist
  only in controls whose purpose is eligibility and accounting.
- **The hybrid suffix extension is not implemented.**
  `dspine2_hybrid_suffix_extend` extends a trained block with history tokens;
  the candidate's own history path covers the history case and adding the hybrid
  would need the engine's DSpine2 budget plumbing.
- **The corroboration cap of 32 is an approximation**, chosen to bound host
  work. A deeper cap is more precise and more expensive; neither is measured.

## 8. Controls (each paired with a variant that must fail)

- **S1 baseline fidelity.** The transcription reproduces V's own A19 oracle
  exactly: `want_n {128×6,118,91,64,37}`, `want_back`, `want_offer
  {16,16,16,0,0,0,1,0,0,0}`, `total 49`, `post_backoff 1`, plus the
  learned/burst/sampled invariants. Without this, no comparison stands.
- **S2 charging.** Every ledger entry conserves
  (`offered = executed + discarded`, `executed = accepted + rejected + unused`,
  `committed = accepted + 1`, `verify_rows = executed + 1`); no executed
  proposal has a zero total charge; no proposal with unverified provenance is
  offered; both row classes stay inside the step budgets; host probes stay
  inside the declared budget.
- **S3 exact ties.** Candidate decisions are identical under a reversed request
  order. **Control:** V's are not.
- **S4 exact state.** Two runs give the same state hash, the same committed
  tokens and the same decisions; a different fixture moves the hash; the
  serialisation is 21 140 bytes per sequence in a fixed little-endian layout.
  A second process produces a byte-identical log.
- **S5 future leak.** With a seed equal to the true continuation — V's real
  `hm_engine_seed_drafts` channel — the candidate's step-1 decision is
  invariant to the future, it refuses the seed, and it never admits a declared
  trace. **Control:** V's step-1 decision changes with the future and it accepts
  the leaking seed (226 accepts, not legitimately available).
- **S6 censored choice.** An unoffered step never enters the evidence count or
  the survival denominator; the survival denominator counts exactly the
  determined positions. **Controls:** a naive variant that books unoffered steps
  and censored positions as rejections changes the offered depths, the state and
  the denominator, while committing identical tokens.
- **S7 repetition vs genuine unseen.** On the A19 pattern break the candidate
  offers 0 where V offers 128, for identical output; on a genuine verbatim burst
  it keeps at least 70 % of V's accepted drafts, so it does not over-suppress.
- **S8 seed provenance.** A seed proven to be a copy of the verified past is
  admitted; one that is not is refused and counted. **Control:** V admits the
  same seed with no provenance test.
- **S9 eligibility binding.** No trained source without weights and a trace;
  MTP respects k ≤ 5, `draft_rows == k`, `verify_rows == k+1`; DSpine2
  respects k ≤ 8 and the padded 8 drafter rows; DSpine2 takes precedence over
  MTP; DFly is never eligible.

## 9. Evidence level

- **L1 (math / structural):** D1–D7, the causality guarantee, the conservation
  laws, tie and state exactness, the eligibility bindings.
- **L2 (simulation):** every number in §6, on synthetic id-only fixtures. Tiny
  synthetic cases validate software only.
- **L3 and above: none.** No host prototype, no hardware component, no model.
  No speed is claimed anywhere in this report.

## 10. Overhead

No device rows are added. Host work rises: 2–8× V's probes per step, bounded by
`history_probe_budget=64` chain hops and `history_corroborate_cap=32`
compares per witness, and asserted inside `host_probe_budget=4096` per step.
Policy state is 21 140 bytes per sequence. Peak RSS of the whole suite is
13 860 kB; scratch is 312 kB.

## 11. Reproduction

```
cd work/ma3 && ./run.sh
```

which is
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4 taskset -c 4`
around a `g++ -O2 -std=c++20` build and two runs, with `ulimit -c 0`,
`ulimit -f 16384`, `PYTHONDONTWRITEBYTECODE=1` and `TMPDIR=work/ma3/tmp`.
Checksums are in `out/SHA256SUMS`; the log is `out/a3.log`.

## 12. Next named consumer

The **coordinator**, using the permitted local tokenizer separately to produce
token-id streams. Three asks, in order:

1. Measure **F** (fixed cost per verify step) and **ρ** (cost per charged row)
   on a dev GPU for a verify batch. Every row of §6 turns on that ratio.
2. Supply real MTP and DSpine2 traces through `ProposalTrace` and re-run this
   harness unchanged. The interface is frozen; only the fixtures change.
3. Decide whether template and pool seeds should be bound. They cannot be under
   a verified-past-only rule, and that is a scope decision, not a defect.
