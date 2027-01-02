[Local workflow details omitted.]

## Decision
Restore the immutable partial q06 patch in a private copy of `cycle/pinned/q05`
and decide whether `grouped_tile` may decode+stage the weight panel once per
multi-tile chain (non-phased) while keeping exact work, barriers, and phased
panels unchanged. Output only under `work/d128`; no approval, deployment, or
speed claim.

## Inputs and ownership
- Read-only: `cycle/pinned/q05` (`base/` stock, `candidate/` q05) and
  `cycle/compare-v1/q06/{PLAN.md,q06.patch,q06_counter.py}`.
[Local workflow details omitted.]
  builds, commits, or tracked edits. CPU host tests only, one job, bounded
  outputs; `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR` under
  `work/d128/tmp`.

## Current full path and cost (from source, not traffic)
`grouped_schedule` (one 512-thread CTA: validate CSR, prefix tile counts,
stamp chain heads) -> `grouped_quant` -> `grouped_project` -> `grouped_tile`.
Per K step per chain entry stock/q05 executes packed panel fetch (q05 already
issues one fetch per K step per chain), decode+stage of each projection panel
(`stage_weight` writes 68 bytes/row/slot to LDS), activation staging (68
bytes/row/depth to LDS), and `sync_lds()` publish barriers. q05 also re-reads
`p.jobs[src] / 6` inside the K loop for routed-first (`First && !Shared`).

## Work to remove and hypothesis vs rival
- Hypothesis: for a non-phased panel, staged bytes depend only on
  (expert, projection, K step, column block), never chain entry. The chain
  head stages once; later entries read the same panel. `p.jobs`/activation row
  source is hoisted to once per chain entry. Expected: q06 halves weight
  `stage_weight` work on length-2 chains, restores stock job lookups, keeps
  fetch/activation/barrier counts unchanged.
- Rival: phased routed BM64 (`First && !Shared && padded && Rows==64`) aliases
  one panel for W1 then W3. Sharing across entries would trade 2 panel + 4
  activation stagings for 4 + 2 plus extra barriers/VGPRs; leave it per-entry.
  Any layout with `Chain==1` has no sharing to do.

## Assumptions
- Every tile belongs to exactly one chain; chains never cross experts or
  overrun; every tile of a chain reads the same expert weights.
- `stage_plane`/`fetch_plane`/`fetch_panel` stay free of chain-entry symbols.
- `src` fits 32 bits: `row < Rows<=64`, tile begin <= `6*m`, shared second
  offset `6*m`, so `src < 7*m + Rows <= 458809` with `m <= 65535`.
- LDS barriers are uniform across the CTA; an early return inside the
  accumulation lambda cannot skip a barrier.

## Conditional opportunity, counterargument, and formula
At chain length 2 and non-phased:
- removes 2 of 4 weight panel stages per K step when `projections=2` (1 of 2
  when `projections=1`), saving `steps * 68 * bn * depth * projections` LDS
  bytes per chain;
- activation staging and global packed fetch are unchanged vs q05;
- total LDS staging bytes drop by the weight-panel share only; measured static
  cases range 25% to 44.44%. It cannot reach 3x by itself and does not change
  launch count or tier structure.
No exposed phase fraction `f`, speedup `s`, or added cost `h` was measured;
using `1/(1-f+f/s+h)` would require elapsed matched hardware work, exact
parity, native weights, and guard active. No such claim is made here.

## Minimal disproof and controls
1. Compile/run the real `grouped.hpp` metadata functions on ragged CSR spans
   for Rows 16/32/64 and shared tiles; fail on any cross-expert, overrun, or
   uncovered/duplicate tile.
2. Source-bound control-flow simulator (fixed from prior partial counter)
   driven by those real chain lengths across every real launch shape/layout.
   Fail if q06 has any LDS WAR/RAW hazard, changes fetch/activation/barrier
   counts vs q05, regresses jobs vs stock, does not halve stage events on
   non-phased length-2 chains, or changes phased/compact/chain-1 staging.
3. Negative controls, scoped to where each mutation runs:
   - remove `if (z) sync_lds()` (missing K-step retire barrier) -> WAR;
   - remove `if (C) sync_lds()` (missing chain-entry retire barrier) -> WAR;
   - replace `if constexpr (C == 0)` with unconditional block -> stage count
     regresses to q05 on length-2 non-phased.
   Phased and unreachable cases must stay identical to q06.
4. Cross-check simulator event counts against a CTA logical byte model
   (68 bytes/row/slot weight panel, 68 bytes/row/depth activation tile, 16
   bytes/fetch_weight `uint4`).

## Exactness, retention, fallback
No change to weights, formats, scales, K order, K32 rounding, accumulation
order, or rejects. The only change is doing identical staging once. `Chain`
remains a template parameter; compact layouts stay `Chain=1`. Fallback is the
single `if constexpr (C == 0)` guard in the non-phased branch (delete it to
return to per-entry staging while keeping the job-lookup hoist). Phased branch
is untouched.

## Independent validation and next step
Host metadata binary `bin/grouped_meta` and simulator CLI `tests/validate_q06.py`
run on host CPU under the core-4 lock. Coordinator requests independent paired
review; future isolated hardware A/B protocol is same shapes as archived client
runs, three ranks, K3, fixed power, stock vs q05 vs q06 interleaved, >=5 runs,
gate prefill/TTFT/decode with `correct: true`, reporting phased Rows64 routed
first separately. No cluster/hardware run here.
