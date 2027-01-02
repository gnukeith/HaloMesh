# B06 | D67 decode history: abandoned preparation plus intervening successful step

Lane: Department B implementation, CPU 2. Preliminary only. No approval, no deployment,
[Local workflow details omitted.]

## Current full path and cost

`DecodeWindow` (`control-plane/src/scheduler.rs:658-746`) is the per-active-sequence
ring of accepted decode callback timestamps used by the adaptive mixed-batch grant
(`MixedBudget::grant` -> `DecodeWindow::slack`). It is consulted once per mixed-batch
preparation in `run_mixed_batch` (`ffi.rs:4095-4131`) and written once per successful
decode slot.

Cost today: one `VecDeque<Instant>` of at most `FLOOR` = 400 entries per active
sequence, i.e. 6400 payload bytes per decoder at `size_of::<Instant>() == 16`, plus one
`u64`. The ring is walked by `slack` at grant time only, not per token. So the
bookkeeping cost is negligible; what matters is that the ring contents are *correct*,
because `slack` converts them into a row budget.

## Work to remove

The reset rule keys off the *prepared* step id (`scheduler.rs:664-672`):

    if self.step.checked_add(1) != Some(step) { self.times.clear(); }
    self.step = step;

A preparation that is later abandoned (nonfatal `hm_engine_stage_prefill_tokens` failure
at `ffi.rs:4321-4341`, or the position check at `ffi.rs:4271-4283`) still stores the id.
Only successful engine calls consume ids (`ffi.rs:2708-2743`), so a standalone cancel
(`ffi.rs:3804-3835`) or a purge cancel (`ffi.rs:3277-3347`) can then consume that same
id without the decoder participating. At the next preparation the stored id is exactly
one behind, the gap test passes, and the pre-gap history survives although the decoder
missed a successful step. D67 makes this reachable for ordinary mixed batches as well as
adaptive ones and keeps it across repeated preparations.

## Assumptions

1. A step id is consumed only by a successful `call_engine_step`.
2. A decoder participates in a step exactly when it holds a decode slot in that step and
   records nonterminal (`ffi.rs:3973-3977`, `ffi.rs:4400-4404`).
3. Any successful step in which a surviving decoder did not record must invalidate that
   decoder's history before the next grant (A76's requested contract).
4. `record` is only ever called for the id most recently passed to `begin_step`.

## Conditional end-to-end opportunity

No speed claim. The correction changes which row budget the adaptive grant returns in the
abandoned-preparation window: in the fixed fixture the phantom history turns a 51-row
grant into `None`, which in turn can force a pure-decode yield (`ffi.rs:4190-4208`)
instead of mixed progress. Restoring the true history restores the mixed grant and with
it the prefill/decode overlap that the adaptive path exists for. The size of the live
effect is unknown and is not measured here.

Counterargument: if product intent were "continuous lifetime history regardless of
standalone cancels", the phantom would be harmless. That reading is not available,
because normal standalone cancels already erase history through the id gap; the only
difference in the failing case is that a preparation happened to store the id first.
Identical treatment with and without a failed preparation is therefore required either way.

## Minimal disproof

A Rust reproducer that drives the real `DecodeWindow` through: successful participation,
abandoned mixed preparation (adaptive and ordinary), an intervening successful
non-participating step, then a grant. It must report a cleared history and
`Some((0, 51))`; the unfixed code reports a retained history and `None`. If the fixed
code cannot be distinguished from D67 on that trace, the fix is unnecessary.

## Exactness

No weights, precision, sampling, batching, slot order, timeout, safety or public ABI
change. `DecodeWindow` is `pub(crate)`. `ffi.rs` hunks are byte-identical to D67.
The only new state is one `u64` per active sequence.

## Independent validation

Serial `rustc --test`, no Cargo, no network, on the assigned core. Three builds from
the same harness: unmodified Wave 8 (red), D67 only (red), D67+B06 (green). The
harness reuses the real `DecodeWindow`, `MixedBudget`, `adaptive_chunk`,
`apply_track`, `batch_token_callback`, `BatchSinkCtx` and `EmaState` excerpts and
the five original `scheduler.rs` tests. An exhaustive 8^5 trace enumeration compares
the real window against an independent ledger written from the contract, not from the
implementation.

## Future isolated hardware protocol

Not applicable to this lane. Any later qualification is a separate L4/L5 protocol:
replay a captured mixed-batch trace with an injected nonfatal staging failure and a
standalone cancel, compare grant rows and prefill/decode overlap against the corrected
build, and record TTFT, decode tok/s, slowest stream and p99 together.

## Retention and fallback experiment

Retain if the reproducer and the exhaustion are green and the five original scheduler
tests are unchanged. Fallback: revert to D67 exactly; the correction is three lines in
`scheduler.rs` and adds no behaviour outside the id-gap rule.
