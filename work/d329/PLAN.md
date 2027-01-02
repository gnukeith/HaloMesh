# D329 PLAN — finite deferral lease with safe solo escape or explicit refusal

## Question
D301 holds a short non-cold newcomer active+deferred until `has_unfinished_cold`
is false.  D311 showed replenishment keeps that true forever (cap 8/64; G=2/
8192/409600).  Give the waiting reservation a **finite wall-clock lease**
(`DEFER_LEASE = 500 ms` from admission) that ends in:
1. **safe eligible progress**: if the active set is in the pure-prefill cohort
   regime (no non-waiting decoder, no YOCO), mark `escaped`: one solo pure
   prefill chunk per escaped request (oldest seq_id first, full ring chunk) then
   alternate pure escaped decode with cold pure prefill until escaped work is
   gone.  Cold reserve predicates skip escaped rows just like deferred rows, so
   held cold tails stay held and no cold enters the mixed deadline gate.
2. **explicit reported refusal**: if a decoder or YOCO already makes mixed
   dispatch unavoidable (`has_unfinished_cold` true but not pure), set terminal
   `Err(BackendError::Rejected("deferred short request lease expired behind
   active decode"))`; normal drain emits pending CANCEL if touched/resumed and
   releases the lease/slot.  No silent deadline, no orphan/stranded cancel.

Preserve D301 normal release when cold rows drain before the lease, parked TTL,
`progress_at` submission anchor, all constants/windows/tests, and B21/D258 idle
orphan flush order.

## Minimal source delta (against H + MB8 + D301, only `src/ffi.rs`)
- `DEFER_LEASE: Duration = 500 ms`; `ActiveSeq { deferred, defer_deadline:
  Option<Instant>, escaped: bool }`.
- At admission set deadline when `should_defer_newcomer`; test helper defaults.
- `expire_deferred(active)` at loop top after cancel flags / before
  `drain_terminals`: min-seq_id order; expired waiting rows become escaped in
  pure regime (`total < COLD_PREFILL`), else explicit terminal reject.
- Cohort/reserve/release/has_unfinished_cold/oldest_cold skip `escaped` too;
  choose-prefill puts escaped first; pure prefill finishes escaped in one full
  chunk (`prefill_done = escaped || !cohort_finish_reserved`); worker loop
  alternates run_decode_batch with run_prefill_batch while any escaped active
  (no mixed); `run_decode_batch` skips deferred still (escaped is non-deferred).
- Cancellation flag loop precedes expiry so cancel wins a same-tick tie.
- No Scheduler/MixedBudget/constants/TTL/idle-wait edit.

## Discriminating experiment
Python integer/wall-us event model (`d329_model.py`) built from D311 exact
D301 controls + new `defer_mode="lease"`; calibration asserts D288/H rows
(809/881/None/815/deadline) and D301 rows preserved.  Arms: `none` (H+MB8),
`active` (D301), `lease` (D329).  Scenarios: D301 11 controls; default64/cap8
G=2/8192/409600 with replenishment cutoff 14000/14002+G + stop/refuse; K
finite replacement; simultaneous R+N expiry; HOL FIFO; valid/mismatch/nonprefix
prefix isolation; cancel before/at expiry/after escape; transition to decode
(no replen, decode+arrival unsafe refusal); TTL 500us idle/parked expiry; idle
clocks; memory peaks; honest failure rates.

Falsifier: any arm leaks lease/KV, anchors progress_at wrong, D301 controls
shift, lease never ends under sustained replenish, safe escape kills/refuses a
cold or enters mixed, explicit refusal is indistinguishable from generic
deadline or leaves a cancel/lease, escaped decode starves cold or flips to
mixed, simultaneous expiry is non-FIFO, prefix/cancel touches another owner, or
Rust delta does not fuzz-0 apply to H+MB8+D301 and expected rows disagree with
model.

## Deliverables
`PLAN.md`, `d329_model.py`, `run_d329.py`, `run.sh`, `results.txt`,
`d329-finite-lease.patch` (additive H+MB8+D301 delta), `d329_finite_lease.rs`
(additive Rust tests, rustfmt check only, no Cargo), `inputs.sha256`,
`manifest.sha256`, `REPORT.md`.  Owner `work/d329`, lock 3, one CPU.
