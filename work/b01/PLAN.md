# B01 — concurrency lead: PLAN

[Local workflow details omitted.]
Worktree: `workspace`, all edits under `work/b01/`. CPU 2 only, one job.
Inputs read (read-only, designated): `review/reference-wave8/control-plane` (`ffi.rs`
SHA256 `f1dc4ff072cbd9303dfd8a8c9d7fe11e43bd46aa3d268cb1cec582355290985b`,
`scheduler.rs` SHA256 `7f115609e94dd11e87c0b2a1aec3838d22efe4dac5cfae27856ee18e78baf0e9`)
and `review/cycle/d57` (fixtures / corrected occupancy). No other input read.

## 1. Current full path and cost (as read, not measured)

Eight independent cold 409,600-token contexts, wave-8 knobs
(`adaptive_mixed_all=1`, mixed chunk 128..512, step budget 250 ms, solo 8,192, min 16):

1. `Scheduler::submit_async_with_prefix_hints` admits all eight. It reserves only
   `ACTIVE_SEQ_STATE_BYTES` per sequence in the *logical* budget; no physical pages,
   no Engram. Admission is not the problem (d57 §1.1).
2. Worker: no decoder yet, so `run_prefill_batch` with `full_chunk` (8,192 rows/step,
   YOCO eligible) finishes context 1 solo.
3. Context 1 becomes a decoder, so `has_decode && has_prefill` -> `run_mixed_batch`.
   `adaptive_chunk` -> `MixedBudget::grant` -> `DecodeWindow::slack`.
4. Fresh default EMA (`decode_step_us=70,400`, `prefill_us_per_tok=1,390`,
   `decode_tok_per_step_x100=100`) makes `minimum = 70,400+2,000+1,390*(1+16) = 96,030 us`
   and `minimum * 400 = 38.412 s > 10 s`, so `grant` returns `None` **and**
   `can_fit_minimum` is false. The pure-decode yield is therefore never taken.
5. Fallback: `chunk = remaining.min(cap).clamp(1, 16)` — the **16-row fallback** — every
   step, for ~25,600 steps per context, until the single decoder drains.
6. `prefill_mixed` is a one-way latch, so after the decoder drains the context still
   cannot return to 8,192-row solo chunks; it finishes at the 250 ms budget chunk
   (~129 rows).

Cost of that path: one decoder at a time, 16 rows/step, ~2.5 h for eight contexts
(d57 §1.2 measured the same shape: peak decoders 1, 57,337 mixed steps).

## 2. Work to remove

* **W1** The 16-row cold clamp in the fallback path (`ffi.rs:4225-4230`) is applied even
  when a far larger chunk fits the step budget, and it is applied *unconditionally* —
  including when the running decoder's 400-token/10 s floor is already unachievable.
* **W2** When the floor cannot be met, the reference chooses to violate it silently
  (16-row mixed step every step) instead of yielding a pure-decode step.
* **W3** `prefill_mixed` latches a context out of 8,192-row solo chunks forever, even
  after every decoder has drained.
* **W4** Decode-window accounting gaps: `begin_step` is only called inside the
  `Some(cold)` branch, and mixed-step decode tokens are only recorded when
  `cold.is_some()` (`ffi.rs:4180-4182, 4394-4397`), so pure-decode-after-mixed and
  mixed-without-cold both under-count (d57 §5 found the first; the second is new here).
* **W5** One `prefill_us_per_tok` EMA is fed by both solo-prefill samples
  (`elapsed/tokens`, 8,192 rows, YOCO) and mixed marginal samples, so the number used to
  protect running streams drifts toward the solo cost.

## 3. Assumptions (all unmeasured; labelled L0/L1/L2 in REPORT.md)

* A1 The reference's own linear mixed cost model `M = decode + 2 ms + row*(n + chunk)`.
  Whether a decode slot really costs one prefill row is **unverified**; the prototype
  parameterises it separately (`rd`) and sweeps it.
* A2 `decode_step_us` as a function of decoder count `n` and context length is
  **unmeasured**. Archived client numbers (slowest 2/4/8 prose 22.16/13.89/8.64 tok/s,
  solo short 39.37 tok/s) are used only as an explicitly-labelled interpolation band.
* A3 The marginal mixed row cost `r` is the single number that decides feasibility.
  Reference default 1,390 us; the reference's own warm fixtures use 250 us; the archived
  solo cold prefill implies 693..941 us/token. Swept, never fixed.

## 4. Conditional end-to-end opportunity

Cold rows/second is bounded by `(1 - FLOOR*D/(WINDOW*T)) / r`. Under a floor that binds,
the *largest* feasible chunk always maximises cold throughput for a fixed decode rate
(proof in REPORT.md §3.2). So W1/W2/W3 together move the eight-cold accumulation from
"one decoder, 16 rows/step" toward "n decoders, largest-chunk duty cycle". Magnitude is
conditional on `r` and `D`; the sweep reports the phase boundary, not a single number.

## 5. Counterargument to my own thesis

The 40 tok/s-per-stream floor may simply be unreachable at 409,600-token contexts on
this hardware, in which case no scheduler change helps and the honest deliverable is the
infeasibility proof plus a policy that *reports* the violation instead of hiding it.
Section 3 of REPORT.md tests exactly that: if `40*D/T > 1`, scheduling is not the
binding constraint and I say so.

## 6. Minimal disproof

Port `DecodeWindow`, `MixedBudget`, `adaptive_chunk`, `select_adaptive_primary`,
`choose_prefill` and the `run_mixed_batch` decision exactly (integer us/ns), then
reproduce every numeric assertion the reference already makes in
`scheduler.rs::tests` and `ffi.rs::tests` for these functions. If the port does not
reproduce them, the port is wrong and no candidate result counts.

## 7. Exactness

No weight, precision, sampler or kernel change. The prototype only changes *which* step
is taken and *how many prefill rows* it carries. Decode slot order stays
`(cohort, index)` so sampled RNG counters and step boundaries are unchanged; the
candidate never reorders decode slots.

## 8. Independent validation

Blind re-derivation of the feasibility inequality and of the "largest chunk dominates"
claim by an independent reviewer, against the committed simulation and its fixtures.
Not self-approved. Reviewer must also re-run `run.sh` and check the checksums.

## 9. Future isolated hardware protocol (not executed here)

On a dev machine with the real engine: measure `M(C,n)` for a grid of
`C in {16,32,64,128,256,512}` x `n in {1,2,4,7}` at a fixed context, and `D(n)` at
409,600 context. Fit `r`, `rd`, `F`. That single grid decides whether the eight-cold
goal is a 40-minute or a 4-hour problem. No target access in this cycle.

## 10. Retention and fallback experiment

Keep the reference policy in the simulation as the control arm and run every scenario
against both arms with identical fixtures, identical cost model and identical arrival
traces. If the candidate does not beat the control on cold finish *and* on worst rolling
window, the candidate delta is not emitted.

## 11. Scratch and hygiene

Simulation is pure Python (no build, no network, no install). `run.sh` pins
`taskset -c 2`, one job. No writes outside `work/b01/`. Generated outputs are listed in
REPORT.md with checksums and can be deleted without loss.
