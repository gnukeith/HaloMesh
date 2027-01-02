# REPORT.md — D286: bind the independent observer to the same arm and attempt

[Local workflow details omitted.]
approvals/commits/network/service/real payload. L1/L2 synthetic CPU; coordinator D is
integration consumer. All inputs accessed and verified OK (`out/input_check.txt`).

## 1. Result

Ran D271 unchanged -> reproduced its only red:
`M11 receipt arm swap accepted: receipt arm c13 for sealed md4 arm 'y12'`
(19 cases, E1/E4 eligible, md4 replay `recipe_binding` rejects c13).

Built the minimal joined gate on top of D261's `md7_compare.py`
(`sealed_identity` + `joined_identity` + `evaluate_receipt(..., sealed=)`), reading
sealed `evidence.json` and the independent ledger/receipt bytes directly and comparing:
controller_id, attempt_id, arm, epoch, pins, receipt digests/close, pair order +
balance, profile + recipe, results digest. D239 `evaluate_attempt` is called with
expectations **from sealed evidence**, never the receipt's own claim.

Observed M11 with the joined gate:
`eligible=False`, `first_mismatch='arm'`,
`detail="receipt arm 'c13' != sealed 'y12'"`,
reasons `["joined_identity: arm: receipt arm 'c13' != sealed 'y12'", "joined_identity: d239: local: arm is not the expected arm"]`.
Legacy no-`sealed` call still reproduces `eligible=True` (backward compatible for D280
single-receipt predicate), so the additive harness holds the exact D271 M11 lines and
adds `sealed=sealed_identity(attempt)`.

All checks green: 42/42 harness, MD7 15-case original==patched decisions/entries,
D261 results byte-identical to pinned `results.json` (`d718dae8…`), D280 51/51
(summary byte-identical `490b5550…`), patch applies `fuzz=0` to D261 base with exact
hash.

## 2. Command

```
cd <worktree>; bash work/d286/run.sh
```

One core/lock 0 (`flock -x .../limits/0 taskset -c 0`), `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d286/tmp`. Observed full wall 15:23:50 ->
15:31:02 UTC = **432 s** (D271 scoring 116.53 s + obs 0.015 s, MD7 orig 144.57 s,
patched 98.73 s, harness 54.56 s, D261 ~9 s, D280 0.1 s; D271 peak RSS 81,892 KiB,
scratch 5.51 MiB, work/d286 17 MiB). Exit 0.

## 3. Delta (zero-offset)

Base sha `79ab94b5e7e4cafdc8f0e1552c2e285cfaad1a0aa61b3aab12cd07292fc0b277` (D261).
Patched `work/d286/md7_compare.py` sha `bfa57ac55ea15c6b484f47e73405e0d14462093681208d73fc3801fdd6fff81c`;
patch `md7_joined_identity_delta.patch` sha `7e6fc10d60753c1864afb471384067513568c1c8e6bb1644506fb42c5b4b5a09`.
Apply: `cp Q/d261/md7_compare.py md7_compare.py && patch -p1 --batch --fuzz=0 < md7_joined_identity_delta.patch`.

- `sealed_identity(attempt_dir)`: strict loads sealed evidence, recomputes `md7c-`
  dir digest + `md7a-` evidence|dir digest, validates recipe↔profile/interruption,
  derives exact schedule order (`pair` parity AB/BA, balance) and digests
  (`pair_order_digest=31d84108…`, `profile_digest=23439f5c…`, `recipe_digest=0fdc4c9f…`,
  results digest); records core pins.
- `joined_identity(sealed, receipt_dir, ledger)`: independent read of ledger chain +
  local receipt evidence/journal; compares sealed↔receipt↔ledger open/close for
  controller/attempt/arm/epoch/pins/prereq/prev_cut; recomputes receipt dir/evidence
  digests against close; calls D239 with sealed expectations; returns `first_mismatch`,
  `mismatch_fields`, and `bound_by_identity` for pair order/profile.
- `evaluate_receipt(..., sealed=None)`: joined path when sealed supplied; legacy path
  byte-compatible (M2 denial text preserved for D261 suite equality).
- `run_eligible`: metadata arm/epoch/IDs from `sealed_identity(attempt_dir)` (override
  kept for M8), passes `sealed=`; entry/observations unchanged (E1/E4 floor 1122,
  entries identical).

## 4. Expected vs observed (harness 42/42, `out/cases.json`)

| control | expected | observed |
|---|---|---|
| E1 y12 FAST sealed + close; pair 1 BA | eligible; order AB/BA×5; bound profile/pair order; digests recomputed | exact (`31d84108…` / `23439f5c…`) |
| M11 y12 sealed / c13 receipt same IDs | legacy red accepted; joined refuses `arm` c13!=y12; md4 replay `recipe_binding` | exact |
| same arm y12, different attempt both ways | arm/epoch/profile/pair-order equal, controller+attempt differ; both refuse `controller_id`,`attempt_id` | exact |
| swapped roles c13 sealed / y12 receipt | valid c13 close eligible; swapped refuses `arm` y12!=c13; md4 replay recipe_binding | exact |
| replayed close: duplicate ledger line | ledger chain refuses (record 2 seq) | exact |
| replayed identity open (M8) | observer refuses reuse controller/attempt | exact |
| old close over reformatted receipt bytes | `receipt.artifact_digest` + `receipt.evidence_digest` mismatch | exact |
| stale profile (FAST receipt vs sealed default {}) | seals ok; refuses `controller_id`,`attempt_id`; bound=False; profile digests differ | exact (default valid eligible) |
| stale pair order in sealed evidence | sealed flags `pair_order`; md4 canonical recipe predicate false | exact |
| stale pins (non-original manifest pin) | refuses `pins` | exact |
| E2 stop_after=candidate | no evidence -> `sealed_evidence`; denied | exact |
| E3 stop_after=sealed | `ledger.close` / interrupted receipt; replay `chain` rejects marker | exact |
| E4 epoch-2 fresh recovery from E2 | eligible; epoch 2; md4 prev cut=e2; observer prereq/prev cut accepted; BA pair preserved | exact |
| stale epoch (E4 same IDs, epoch 1) | refuses `epoch` 1 != 2 | exact |
| stale previous_cut in receipt | `ledger.open.previous_cut` mismatch | exact |

Source checks: MD7 15-case suite orig vs patched scrub-equal (`decisions_equal=True`,
entries `[E1 1122, E4 1122]`); D261 `results.json` exact equal (22,484 oracle cases,
0 mismatches; derived gate `(True, 1122, None)`; vectors/suite equal); D280 51/51.

## 5. Specific missing fields (unprovable directly from closed receipt schema)

1. D239 open/close record has no direct `pair_order`/`pair_order_digest`,
   `profile`/`profile_digest`, `recipe_digest` or full 64-hex `md4_evidence_digest` /
   `md4_attempt_dir_digest`. Bound only through 32-hex (128-bit) `attempt_id`=
   sha(ev|dir), `controller_id`=dir[:32], while attempt-dir includes evidence bytes.
   Adding direct fields needs raising `MAX_RECORD_BYTES=1024` (epoch-2 close already
   1018 B, margin 6 B) or shortening pins; names in `compared.*.missing_receipt_field`.
2. Sealed md4 evidence has no `vendor_pin_digest` field; receipt `pins.vendor` is
   checked against D239 constant + md4 replay `vendor_pins`, not sealed bytes
   (`compared.pins.missing_sealed_pin_field="vendor"`).
3. Legacy `evaluate_receipt` without `sealed=` cannot prove md4 binding (D271 M11
   unchanged stays red by design); all md4-aware callers must pass `sealed=` (patched
   `run_eligible` does). D280 single-client path has no md4 attempt and keeps full
   entry refusal.

## 6. Integration / named next test

Apply `md7_joined_identity_delta.patch` after D261; keep D261 gate untouched. Then
raise D239 bound + add `md4_evidence_digest`/`pair_order_digest`/`profile_digest` to
observer close, re-run `run.sh` and confirm M11 still `arm`, E1/E4 still eligible.
Named next: run this joined comparison on one real sealed md4 attempt + real observer
ledger close; no real weights/service here.

## 7. Checksums

Top artifacts (`out/` and remaining files bound in `manifest.sha256`):

```
PLAN.md, REPORT.md, md7_compare.py, md7_joined_identity_delta.patch,
d286_harness.py, check_results.py, run.sh, inputs.sha256 (all bound)
bfa57ac55ea15c6b484f47e73405e0d14462093681208d73fc3801fdd6fff81c  md7_compare.py
7e6fc10d60753c1864afb471384067513568c1c8e6bb1644506fb42c5b4b5a09  md7_joined_identity_delta.patch
5c3f63c58277deb5e000a67539865e51142d84eddf028aae70a177bd087b28f0  out/cases.json
7d9027441b09c1a10d24c211de98cc8b51d2e020dd2920b624378fab658b5a25  out/run_summary.json
d718dae840e87a5574b712b81cb66c7ea311f9b049c35ba3f17e65704e1fb5d7  out/d261_check/results.json
490b5550ed1abc792311a54d05e29613be577849ff2a8da182d0094309a37143  out/d280/summary.txt
cd5f08debe171262ff15e7bbafe466e8aa963f83f29efae55447cfedbec12c68  out/d271_repro/out/cases.json
```
