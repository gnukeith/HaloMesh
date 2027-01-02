# D192 PLAN — exact finite-bin speculative sampler (F, core 9, work/d192)

Scope: construct and test an exact finite-bin CPU speculative sampler from read-only
V (`reference-v8/kernels`) boundary semantics and Q/a150. No engine/source edits, no HIP/Cargo,
[Local workflow details omitted.]
`ulimit -c 0 -f 16384`, RSS cap 650 MiB, scratch <=64 MiB, `TMPDIR=work/d192`.
Deliver `d192.cpp`, `oracle.py`, `run.sh`, `results.txt`, `inputs.sha256`,
`manifest.sha256`, `REPORT.md`; hand evidence to F; MF9 separately owns current-law
characterization.

## Current path / cost (read from V)

- Uniform grid: `Rng::uniform01()` = `(next()>>11)*2^-53`, M=2^53 grid points
  (`math.cpp:191-199`).
- Inverse-CDF boundaries are left-closed/right-open: dense `sample_distribution`
  tests strict `u < acc` (`math.cpp:674-687`); sharded local scan tests strict
  `inc > local_target` (`runtime_ops.hip:1800-1872,1893-1970`); owner select tests
  strict `rem < w[r]` (`collectives.cpp:956-977`); all fall back to last positive.
- Acceptance is strict `u*q_d < p_d` (`forward.cpp:2493-2540,3139-3200`); equality
  rejects. Residual is `max(p-q,0)`, with zero total returning
  `HM_ENGINE_E_PROTOCOL` (`forward.cpp:2640-2660`).
- At kVocab=129280 (`runtime_internal.hpp:37`), one double distribution/vector is
  1,034,240 B; engine has `p_probs_buf` and `residual_buf` (`:1388-1392`),
  pending Q double rows, and sharded Q slab `64*43104*4 = 11,034,624 B/rank`
  (`:133-135`).

## Work to remove

None in engine (forbidden). Prototype is self-contained in `work/d192`; temporary
compiled binaries and scratch are removed by `run.sh` trap; keep only source,
results, checksums, report.

## Assumptions

Exact finite-bin model uses integer masses `p_t,q_t >= 0` summing to M and
left-closed/right-open intervals. Float/double V law characterization (rounding,
non-normalized tuples) belongs to MF9; this work only source-binds boundary
semantics and the Q/a150 witnesses.

## Conditional end-to-end opportunity / counterargument

Opportunity: an exact integer-mass coupling can preserve target exactly on the
finite grid with fixed draws and reject zero-residual states deterministically.
Counterargument: it needs proposal within-bin offset r and u128/integer arithmetic
not carried by V's draft wire (`dq.q_d` only) and cannot be byte-identical to
current quantized boundary decisions; work/storage for full residual is 3x target-only
masses plus scans, while target-only acceptance `sum p*q` is <= `sum min(p,q)`.

## Minimal disproof

Show engine strict `<` acceptance accepts `ceil(p_t*M/q_t)` U2 grid points, so for
`p_t<q_t` and `p_t*M mod q_t != 0` accepted mass exceeds target mass and no
nonnegative correction exists; also zero-residual rejection is uncorrectable and
cannot preserve an unnormalized target. Exhaustive small grids and negative controls
must confirm.

## Exactness / independent validation

- Exact coupling: accept iff `U2*q_X + r < min(p_X,q_X)*M` (strict; equality rejects),
  count exactly `min(p_t,q_t)*M` pairs; rejection rank `j` in `[0,D*M)` and
  `W = (j+U3) mod D` uniform on `[0,D)`; residual intervals of sizes
  `(p_t-q_t)_+` preserve target exactly.
- Exhaustive enumeration over all compositions for `(M,N)` in
  `{(4,3),(5,3),(6,4),(7,3),(8,3),(8,4)}` and all `M^3` draws against integer
  target counts; independent `oracle.py` cross-check on `(4,3),(5,3),(8,3)`.
- Separate seeded source-bound RNG replay for Q/a150 witnesses (seeds 51669520,
  5104757, 8) and exact sampler replay determinism.
- Boundary ties: CDF endpoints, zero masses, trailing fallback, rank/owner split,
  acceptance equality, exact divisibility; negative controls must fail named checks.

## Compare / impossible requirements

Report work/draws/storage for full residual vs target-only; identify: quantized
strict acceptance overshoot, zero-residual rejection, single fresh M-grid residual
denominator when `D` does not divide `M`, missing proposal offset state in V wire,
and non-normalized target preservation impossibility.

## Future isolated hardware protocol

None now (CPU dev only, no HIP/targets). Before any adoption: independent paired
review, then isolated matched native full-path trials on fixed synthetic runner
with same seeds/rows, exact target enumeration, and guarded task parity; no speed
or hardware claim from this artifact.

## Retention / fallback experiment

Retain this model and negative controls as reference oracle; fallback is current
pinned V unchanged. Next named consumer: coordinator F for comparison/decision;
MF9 for current law; no messages sent.
