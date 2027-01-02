# d194 PLAN — MF7 consumer repair: exit statuses and clean-vs-eligibility

Lane F consumer, critical. Lock 1, core 1, sole writable dest `work/d194` in the
isolated worktree. Inputs read-only: `compare-v1/{mf7,mf3,d140,mf8,mf6c,mf2,d165}`,
`cycle/pinned/f15`, `cycle/d90`. No tracked edits, no commits, no network, no
[Local workflow details omitted.]

## Defects to reproduce

1. `mf7/tests/run_all.sh` exits 0 while both 37-case mf3 suites exit 1
   (`cancelled_failed`, `combined`: v3 verdict `unknown`, mf3 expects `clean`).
   The wrapper stores `base_rc`/`patched_rc` but never folds them into `rc`.
2. MF7 v3 redefined `verdict=clean` to mean "valid AND every count measured".
   That conflates clean telemetry with accounting completeness, task success,
   and performance eligibility, and breaks two of mf3's original expectations.

## Hypothesis vs rival

- H1 (repairable): telemetry validity (`verdict`/capture validity) is separable
  from unknown operational counts and performance eligibility. A failed or
  cancelled record makes its own commits/delivery unknown (`null`, never 0) and
  blocks `performance_eligible`, but does not make the telemetry contradictory.
  A reader delta can restore mf3's `cancelled_failed`/`combined` clean+exit 0
  while preserving every D140 mutation rejection, unknown-as-null, unknown-key,
  no-invented-field, compact-delivery and patch checks.
- Rival: mf3 expects `clean` on histories whose commits are unknown while
  MF7/D140 require `unknown` verdict on the same class (`throw`); if the tests
  demand verdict-level `unknown` for `throw` and `clean` for `cancelled_failed`
  with no distinguishing frame fact, the contract is irreconcilable and must be
  reported, not papered over.

## Experiments

1. Copy the mf7 package under `work/d194/mf7_orig`, change only resource pins
   (lock/core 3 -> 1), run `tests/run_all.sh`, capture its exit code and the
   mf3 suite exit codes. This reproduces the masked success.
2. Dump real mf3 frames for `cancelled_failed`, `combined`, healthy cases and
   the D140 `throw`/`prefill` captures; compare record fields, totals and
   verdict/accounting/eligibility between mf3 base, mf7 v3, and MF8 schema.
3. Inspect the MF8 producer patch schema delta (`accepted_uncommitted`,
   `observed`, `interrupted`/`prefill` v2 censuses, schema rule) to confirm what
   facts a v1 frame cannot supply and keep the reader fail-closed on v2.
4. Apply the minimal reader delta + wrapper exit-status fix in
   `work/d194/candidate`; add strict regression tests including invalid-success
   controls (wrapper nonzero on failing child; reader never clean/exit 0 on
   invalid histories; unknown stays null; clean telemetry is not eligibility or
   task success).
5. Run every original check and exit status: mf3 37 cases x pinned f15 and
   MF2-patched producer (must exit 0), D140 65-control paired matrix, compact
   alias control, no-invented-fields (static + injection), unknown-key origin,
   patch verification, validation overhead, and a negative control proving the
   wrapper propagates a genuine suite failure.

## Disproof

Disproved if any original mf3 expectation changes, any negative/mutation is
accepted clean, any unknown becomes a number or is eligible, any invented field
is read, the wrapper masks a failing suite, or the patch is not byte-identical.
