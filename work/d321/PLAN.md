# D321 PLAN — reproduce D269 dev-build failure and shrink the rank agreement record

Owner `work/d321`, lock/core 3, dev CPU only, no network/hardware/commits/delegation.
Read-only inputs verified at start: `Q/d269` manifest
`a7094c8e05293e797df5158689b97206e709accf90d96e4cb5237ae8e543ab1a`, `Q/d305`, `Q/p10`,
`cycle/pinned/{y21,y23,mb4}`, `V/runtime/src` (= `reference-v8/kernels/runtime/src`).
Q = `.../review/cycle/compare-v1`. No missing input.

## Current path / cost
D269 one-phase gate publishes one fixed 296-word/1184 B allgather record per publish
(group admit + scope terminal close): 24-word header + 16 fixed 17-word slot lanes.
Host mock made `Fixture::w.dspine2` a plain `bool`, hiding the production type
`std::unique_ptr<Dspine2W>` at `group_gate.hpp:84`; actual dev build fails converting
`unique_ptr` to `uint32_t`. D269 also records derived/unused words (`w[19]`, `w[20]`,
`w[22]`, `w[23]`, `w[8]` max_count duplicate) and full 32-bit words for bounded fields.

## Work
1. Corrected header copy: line 84 -> `uint32_t(bool(e.w.dspine2))`; compile-fail witness
   with explicit-bool and `std::unique_ptr` mock fields, compile-pass with correction.
2. Minimal compact exact packing in `dspine2_group_gate.hpp`: canonical bit-packed fixed
   880 B record (same one allgather per publish, no hash) covering every live reference
   field; in-range records are bit-exact equivalent to the corrected 1184 B record.
   Out-of-range/exceptional fields set a `wide` bit and trigger one extra exact full-domain
   fallback allgather (1252 B) so no field aliases and every mismatch still fails closed.
   Terminal/error/absent slots/budget remain canonical zero lanes; `bs` up to 16 (n>3).
3. Tests: D269 full replay driver on baseline-corrected and compact arms (same normalized
   deterministic outputs, all original checks, stock 0/0/9 control, direct terminal
   precedence/kind mismatch/timeout, missing rank, late error); new packing/mutation test
   mutating every live field (compact bytes differ, gate rejects 9/9/9 before group work),
   exceptional/absent/boundary values, bs=4/8/16 ordinary path, decoder round-trip.
4. Matched-completion cost: replay positive matrix with equal committed outputs per stream
   and compare gate rounds/budget bytes/host gate time baseline-corrected vs compact.
5. Try lockstep fail-closed late vote in a small 3-rank transport model: measure round
   reduction; check whether descriptor mismatch still fails cleanly with zero work/no commit
   and whether late local error is visible before commit. Report falsifier/disposition.

## Minimal falsifier
Any normalized D269 status/entry/emitted/terms/checksum difference between baseline-corrected
and compact other than gate byte counts/timing; any live-field mutation accepted; any
exceptional value aliasing another semantic record; any mismatched rank entering group work
or committing under compact; any late-vote failure allowing commit or violating prior
0/0/9/no-work controls.

## Exactness / integration / fallback
No hashing; compare exact bytes. Production patch touches only `runtime/src/dspine2_group_gate.hpp`
against the corrected header. Fallback is D269 corrected header; next named consumer is
coordinator A for cross-build and real 3-rank fault matrix; L1/L2/L3 host only.
