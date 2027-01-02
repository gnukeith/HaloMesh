# D286 PLAN — bind the independent observer to the same arm and attempt

Assignment D286, critical D engineering, owner `work/d286` only, lock/core 0
[Local workflow details omitted.]
commits, network, service, target, hardware or input edits. Evidence level L1/L2
synthetic CPU.

## 0. Inputs verified at outset

Verified read-only with `sha256sum -c --quiet`: `Q/d271`, `Q/md7`, `Q/d239`, `Q/d261`,
`Q/md6`, `Q/d280`, `cycle/pinned/md5d` — all OK, none missing, no other workspace
opened. Key hashes: d271 script `74c01998…f19cc5`, d261 patched md7 `79ab94b5…c0b277`,
d239 adapter `fc696db6…58fb3a`, md7 original `5aa93669…100107`, md5d manifest
`d28fd202…ba021`.

## 1. Decision and current state

D271 M11 sealed a `y12` md4 attempt and checked independent md4 replay with
`expect_arm=c13` -> rejected `recipe_binding`. A separate D239 receipt ledger reusing
the same `controller_id`/`attempt_id` but caller-chosen `arm=c13` returned
`eligible=True` (`UNHANDLED_RECEIPT_ARM_DISAGREEMENT`). Root cause: MD7 builds the
receipt metadata from call-site `ARM`/`epoch` and calls
`A.evaluate_attempt(expect_arm=metadata["arm"], ...)`; the receipt's own claim is
used as the expectation. `attempt_identity` hashes `evidence.json` bytes + dir
digest, so arm/epoch/pair order/profile are inside the IDs, but the receipt's
`arm`/`epoch` fields are never compared against the sealed evidence, and no
independent ledger read-back is compared field by field.

## 2. Minimal zero-offset delta

Base: D261's `md7_compare.py` (`79ab94b5…`; keeps exact delivery gate).
`md7_compare.py` + `md7_joined_identity_delta.patch` add:

- `sealed_identity(attempt_dir)`: strict-reads sealed `evidence.json`, recomputes
  `controller_id`/`attempt_id`/attempt-dir/evidence digests, derives exact pair
  order (pair parity AB/BA + balance), profile digest, recipe digest, results digest,
  pins core; validates recipe entries agree with the summary profile/interruption.
- `joined_identity(sealed, receipt_dir, ledger)`: independent read of the ledger
  chain + local receipt evidence + recomputed receipt dir/evidence digests; compare
  sealed vs receipt vs ledger open/close for controller, attempt, arm, epoch, pins,
  previous_cut/prerequisites; run D239 `evaluate_attempt` with expectations taken
  from sealed evidence (never metadata); report `first_mismatch` field and all
  mismatches, plus explicit pair-order/profile binding status (bound through the
  32-hex IDs over full evidence bytes; observer schema has no direct pair_order or
  profile field — named gap).
- `evaluate_receipt(..., sealed=None)`: when `sealed` is supplied it uses
  `joined_identity` and refuses with `joined_identity: <field>: ...`; legacy
  no-sealed call stays byte-for-byte compatible for D280's compatible predicate.
  `run_eligible` builds metadata from `sealed_identity`, passes `sealed=`, adds no
  observation/entry field (zero-offset E1/E4 entries and all D261 decisions).

## 3. Hypothesis vs rival / falsifier

H1: a joined gate that reads sealed evidence and the independent ledger directly
rejects arm swap (`arm`), different attempt same arm (`controller_id`/`attempt_id`),
both role-swap directions (`arm`), duplicate/replayed close (`ledger`/`receipt`),
stale epoch/profile/pair-order/pins (`epoch`/ID+profile digest/pair_order/ledger),
while accepting valid E1 (pair 1 BA), valid c13 attempt, E4 fresh epoch-2 recovery,
and refusing E2/E3 interrupted receipts. Rival R1: arm/epoch mismatch is only a
cosmetic entry field, or a swap of pair order/profile still binds (false).

Falsifier F1: any positive control (E1 BA, c13 valid, E4 recovery) denied by the
joined gate; F2: any adverse control above accepted or denied for the wrong field;
F3: M11 swap not refused with first mismatch `arm`; F4: D261 delivery checks or
MD7 15-case decisions drift (including E1/E4 entry equality); F5: patch does not
apply cleanly with `fuzz=0` or exceeds record bound.

## 4. Test matrix (additive harness)

Baseline E1 y12 FAST attempt + observer close (valid; BA pair 1), M11 arm swap
(`arm`), same arm different attempt both rooms (`controller_id`,`attempt_id`),
swapped roles c13 sealed vs y12 receipt + valid c13 receipt, replayed close
(duplicate ledger line; old close over reformatted receipt bytes; M8 identity reuse),
stale metadata (epoch 1 for sealed epoch 2, stale FAST profile vs default-profile
sealed, swapped pair order in sealed evidence, non-original pins), valid BA pair,
E2 `candidate` and E3 `sealed` interrupted (joined refuses), E4 epoch-2 fresh
recovery accepted, E4 stale-epoch refused. Also unchanged D271 red run, D261 check
+ patched/original MD7 full suite compare, D280 test unchanged.

## 5. Cost and retention

Pure Python, one core lock 0, ulimit/private TMPDIR, bounded fixtures in `work/d286`;
expected wall under 8 min total. Retain `PLAN.md`, `REPORT.md`, `md7_compare.py`,
`md7_joined_identity_delta.patch`, `d286_harness.py`, `run.sh`, `inputs.sha256`,
`out/` (D271 red, suite, D261, D280, harness cases/digests). No service.
