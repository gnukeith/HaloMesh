# D301 PLAN — defer a non-fitting newcomer without losing an existing user

[Local workflow details omitted.]
network, targets, hardware, Cargo/Rust build, or edits to pinned/tracked files.
Inputs read-only: `Q/d288` (+ supplement), `Q/d288-control`, `Q/d287`,
`Q/d275-ready`, `Q/d251b-ready`, `Q/d258-ready`, `Q/b-worker`, `Q/d264`,
`Q/d279`, and `H = ../../reference-v8/control-plane` `src/{ffi,scheduler,session,prefix}.rs`.
All manifests/supplements verified at outset; H hashes match the pinned
`f4f33493…a334` (ffi), `6cd7099d…ce41` (scheduler), `4883b5e0…ffc1` (session),
`f8a27cb0…ac75` (prefix). No missing input.

## Decision
D288 proves the real H+MB8 default64 short-join failure: at batch 803 seven
cold cohort streams are held by MB8's finish reserve and cold8 still has prompt
rows; a returning stream `R` is admitted because `active.len()=8 < 64`, its
`total=164 < COLD_PREFILL` makes `cohort_finish_reserved` false, MB8 releases
the seven held cold rows as decoders, and `run_mixed_batch` deadline-denies
cold8. A queue-only deferral (`max_batch_seqs=8` analogue) exposes the parked
T1 session to TTL expiry while waiting. D301 owns the smallest real admission
reservation/deferral delta that keeps existing cold streams and preserves both
valid resume and mismatched history without changing admission deadlines
(`MIXED_GAP`, `WINDOW`, `FLOOR`, `MIXED_FIXED_US`), lease lifetimes (TTL,
AdmissionLease release), or the rolling floor.

## Hypothesis / rival
- H1 (active admission reservation): admit the newcomer normally (consume the
  parked entry, adopt/release leases, preserve orphan/mismatch handling), but
  mark it `deferred` while MB8's cohort finish reserve is active and the
  newcomer is non-fitting (`total < COLD_PREFILL`). A deferred active sequence
  consumes one active admission slot and its lease, but is excluded from
  prefill/decode selection, MB8 reserve accounting, and `release_finished_cohort`
  until no non-deferred cold prefill remains. This is a reservation, not a
  queue delay: no parked entry is left to expire while waiting; no existing
  stream is deadline-refused; all cold streams finish prefill pure, then release
  and decode (cold=None mixed with newcomer if still prefilling).
- R1 (queue-only deferral): keep the job queued while `cohort_finish_reserved`
  is true. Simpler, but T1 remains parked in `self.parked`; a long wait or a
  blocked step past TTL expires T1 before admission, losing resume identity and
  adding an orphan cancel. Model this as the strongest rejected alternative.
- R2 (no delta / threshold change): keep H+MB8 refusal, or change
  `max_batch_seqs`/`max_seqs`. Refusal loses cold8; max_seqs=9 is client-side
  refusal; max_batch_seqs=8 exposes TTL on 8192-token waits.

## Falsifier
D301 candidate is falsified if any of:
1. An existing cold stream gets a deadline refusal, disappears, loses its
   required length outcome, or a rolling-floor bound regresses in default64,
   mismatched-history, valid-resume, 8192-token, cancellation, or TTL cases.
2. Deferral changes admission deadlines/constants/rolling-floor code or lease
   lifetimes; a lease/parked entry leaks, double-releases, or a parked TTL is
   extended; a cancel/failure leaves a stuck deferred sequence or retries.
3. The candidate is indistinguishable from H+MB8 on the D288 default64 trace,
   or it alters the D288 capacity8/mismatch control beyond the intended
   deferral, or valid-resume and mismatched-history no longer diverge as
   source-required (parked match vs orphan flush).
4. Any model number disagrees with the compiled D275/D288 control or with the
   additive Rust test's source-derived expectations.
5. A smaller real alternative (queue predicate) satisfies all TTL/cancel/
   failure/8192 constraints without loss.

## Work
1. `model.py` + `run.sh`: independent exact integer model of H+MB8+D301 worker
   loop order (controls, orphan flush, expire_parked, broken, cancel flags,
   drain_terminals, admit_pending, dispatch, idle wait) calibrated to D288's
   actual D275 log numbers (809/881/None) and D288 trace. Includes:
   D288 control (H+MB8), D275 negative (mismatched fixture), valid resume
   (fixed prefix), mismatched history, default64 + newcomer, 8192 tokens,
   TTL during wait (pre-admission blocked step and capacity8 long wait), one
   injected failure (fatal and nonfatal), both cancellation orders (cancel R
   while deferred; cancel cohort while R deferred), and capacity8 controls.
   Rejected queue-deferral alternative modeled for TTL comparison.
2. `d301-runtime-defer.patch`: minimal source delta against H+MB8 (also checked
   additively against H+MB8+D258) adding `deferred` reservation state to
   `ActiveSeq`, predicate/filters, and `release_deferred`.
3. `d301_short_join_defer.rs`: compile-ready additive integration test for
   coordinator (real Scheduler + FfiBackend + EngineWorker mock, no model/
   network/GPU) with the same case matrix and exact assertions. Static
   `rustfmt --check` only; no Cargo here.
4. `REPORT.md`, `manifest.sha256`, `inputs.sha256`, logs.

## Command
`bash work/d301/run.sh` — locks `limits/4`, `taskset -c 4`,
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=$PWD`.

## Next named consumer
Coordinator B: verify manifests/hashes, apply MB8 then D301 delta (optionally
D258 repair) to a private H copy, add the test, compile/run D275 (unchanged
negative) + D288 trace (unchanged control) + D301 test; compare expected vs
observed and decide integration. No production threshold change is proposed
unless the model/test shows a forced refusal; exact residual (capacity8 TTL
during 8192-token queue wait) is reported with required resource.
