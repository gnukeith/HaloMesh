# D239 REPORT: independent terminal observer for F6

Assignment D239, department D, core 8. Sole writable destination is `work/d239` in
the isolated worktree. No tracked file, pinned input, other scorer, global setting,
service, network, device, key, build or deployment was touched. Nothing is approved.

## 1. Decision

Under the explicit trust model below, an interrupted, seal-only, spliced, foreign,
replayed or repeated-request attempt cannot become eligible, and a valid observed
attempt can. The tiny offline fixture and read-only adapter are ready for
coordinator D to integrate. F6 is closed for the interrupted case because a crashed
controller cannot obtain the distinct observer's terminal close, and the observer
refuses to close a seal-only local attempt.

## 2. Inputs checked before work

All supplied manifests returned OK with `sha256sum -c --quiet`:

| Input | Manifest check |
|---|---|
| `Q/md5` | OK |
| `Q/md1` | OK |
| `Q/a146` | OK |
| `cycle/pinned/md5b` | OK |

The fixture uses the exact original pins from those verified inputs:

| Pin | SHA256 |
|---|---|
| manifest | `2f07c1410d6db603d6e3354d0fad0a1a25e02b93c3fbf2229ae8e9cebd29689f` |
| rules | `5c4093aebbce40a34b8f163a3ce103a574804092d14f91d15b44ed430fa316c8` |
| events | `98144eaef0ad50ebc344cadb815d2447e078c10e89709aa81e5d62c6a692f03d` |
| vendor pin digest | `b8699c87ed3aea79f044ce4094c243a1e82eb14bded3631d5b9f594c696f6586` |
| y12 manifest | `50422c5448f029e3f25bc9b2fed4052a5daf6935cd968c91401e0501092a824e` |

## 3. What was built

| File | Role |
|---|---|
| `PLAN.md` | Falsifier, trust model, cost and next consumer |
| `d239_adapter.py` | Read-only ledger parser, local attempt verifier and eligibility adapter |
| `d239_observer_fixture.py` | Untrusted local attempt builder and distinct observer writer |
| `test_d239.py` | Discriminating test matrix, 283 cases and 68 checks |
| `run.sh` | Exclusive core-8 lock, `taskset -c 8`, bounded ulimit, private TMPDIR |
| `artifacts/test.log` | Final passing run |
| `artifacts/mutation-digest.log` | First two-edit failure check |
| `artifacts/mutation-prereq.log` | Second two-edit failure check |

The adapter binds every eligibility decision to:

- a valid closed observer JSONL hash chain with fixed observer identity;
- a fresh controller identity and fresh attempt identity, never reused;
- the allowed arm and the exact original pins;
- a positive epoch and, above epoch 1, exactly one prerequisite record digest
  plus the predecessor cut digest;
- a matching observer `open` and terminal `close` record, never `interrupt`;
- exact local attempt structure, evidence digest and directory digest;
- a predecessor that is an observed interruption of epoch minus one for the same
  arm and pins, consumed at most once;
- an exact prerequisite proof prefix in the local journal.

## 4. Explicit trust model

- The controller and local attempt directory are untrusted. They can crash at any
  append boundary, leave torn bytes, fabricate local `sealed` and `close` records,
  replay directories, splice records or repeat requests.
- The observer is a distinct trusted append-only ledger outside the attempt
  directory. Only the observer writes it. It validates the complete candidate chain
  before writing and never rewrites prior records.
- No keys, signatures, network or cryptographic protocol are invented. SHA-256 is
  used only as a content binding. The trust boundary is the separate observer
  writer, not a secret.
- A live controller that fabricates a complete local attempt and then asks the
  observer to close is indistinguishable from completion under this model. F6's
  interrupted case is closed because a crashed controller cannot request the close,
  and a seal-only local attempt is refused by the observer even if close is
  requested. Protecting against a live malicious controller that can also request
  observer closes needs a stronger external execution attestation and is outside
  this assignment.

## 5. Verification

Command:

```
cd work/d239 && bash run.sh
```

Observed result, exit 0:

```
GROUP valid ok
GROUP local_append_boundaries ok
GROUP observer_append_boundaries ok
GROUP restore ok
GROUP repeated_requests ok
GROUP foreign_attempts ok
GROUP replayed_predecessor ok
GROUP spliced_arm ok
GROUP source_audit ok
SUMMARY cases=283 checks=68 elapsed_s=0.0978 peak_kib=23908
```

The elapsed time and peak RSS cover the whole test run including setup, all
generated attempts, checks, mutation of the ledger and cleanup of the generated
tree. The generated run tree is removed on success. A second run produced identical
group lines.

Coverage by required condition:

| Condition | Evidence |
|---|---|
| Crashes at every local append boundary | Every epoch-1 prefix of 23 records, every torn prefix, every interrupted boundary, and every epoch-2 prefix of 29 records plus torn variants. Only the complete observed attempt is eligible. |
| Crashes at every observer append boundary | Every prefix and torn line of a 2-record fresh ledger and a 4-record recovery ledger. Only the complete terminal close is eligible. |
| Restore | Pre-close ledger snapshot restore, torn-tail repair, missing rollback/restored/readback records, epoch 2 without an observed interruption, and a completed predecessor used as prerequisite. |
| Repeated requests | Duplicate open, duplicate close, duplicate interrupt, close after interrupt, reused controller identity, reused attempt identity, stable repeated evaluation. Refused requests leave ledger bytes unchanged. |
| Foreign attempts | Wrong pins, arm, epoch, missing or wrong prerequisite, foreign observer identity, expected arm/epoch/controller/attempt mismatch, mutated local evidence. |
| Seal-only and fabricated close | Seal-only local attempt plus fabricated close is byte-identical to the completed twin and still ineligible without observer close. Observer close on seal-only is refused. Interrupted plus fabricated close is ineligible. |
| Replayed predecessor | Reusing a consumed prerequisite is refused; reusing an epoch-1 predecessor for epoch 3 is refused; changed previous cut is ineligible. |
| Spliced arm | Spliced local journal, cross-arm local and ledger, chain-valid close with foreign artifact digest, reordered/dropped/duplicated/cross-spliced/duplicate-key ledger records. |
| Valid observation | Fresh y12, fresh c13, epoch-2 recovery from an observed interruption, and a three-epoch prerequisite chain are eligible. |

## 6. Two-edit failure checks

Both mutations ran in a temporary copy under `artifacts/two-edit` with the core-8
lock; the copy was deleted after the runs.

1. Disabling the close artifact digest check made `test_spliced_arm` fail:
   `chain-valid close with foreign artifact digest` was not refused as expected.
   Exit 1.
2. Removing the consumed-prerequisite check made `test_replayed_predecessor` fail:
   `replayed predecessor for second epoch 2` was accepted by the observer. Exit 1.

Logs are retained in `artifacts/mutation-digest.log` and
`artifacts/mutation-prereq.log`. The temporary failure trees named in those logs
were removed.

## 7. Cost and uncertainty

- Test run cost: 0.0978 s wall, 23,908 KiB peak RSS, 283 cases, 68 checks, about
  0.3 MiB of generated tiny files at peak, cleaned after success.
- This is L2 simulation only. It does not run the pinned md4 gate, does not touch
  real weights, hardware, services or inference timing, and makes no speed claim.
- The local attempt shape is a tiny deterministic fixture of the same binding
  structure, not a replacement for md4's evidence schema or replay scorer.
- The trust model assumes the observer ledger is outside the controller's write
  scope and that a crashed controller cannot issue a close request. Without that
  separation no local-only scheme can distinguish the F6 histories.

## 8. Integration notes for coordinator D

- Keep `d239_adapter.py` read-only and outside existing scorers. D owns wiring it
  into the pinned md4 flow and independent terminal store.
- Map md4's sealed attempt identity fields (controller/attempt identity, arm,
  epoch, manifest/rules/events/vendor pins, previous cut, recovery prerequisite)
  into the observer record metadata. Bind the observer close to md4's exact
  attempt digest and evidence digest.
- The observer writer must live outside the attempt directory and must refuse to
  close any attempt whose local journal or evidence fails the scorer's own check.
- Do not treat a local `close` record as terminal. Only the observer `close` makes
  a result eligible. Keep `interrupted` terminal records non-eligible.

## 9. Named next test

D's integration replay of the a146 F6 `replace-marker` and seal-only probes against
the observer requirement, plus a fresh valid run and epoch-2 recovery through the
[Local workflow details omitted.]
`review policy`; this assignment requests no review and claims no approval.

## 10. Checksums

| File | SHA256 |
|---|---|
| `PLAN.md` | `4a544f06263c64e6752cda50403d9d8fd876dd0d180af11b269259717471c92c` |
| `d239_adapter.py` | `fc696db6d77e13f6240bbb71b9edbd3995394f15a71cc2b62e8614e8a958fb3a` |
| `d239_observer_fixture.py` | `849523b6f65feaaff886d864077d2d12fb134686fe55c10e311f31708694659c` |
| `test_d239.py` | `27de1b7bc99c80c3fb57c933c7dd3aecdad9a53a619f32be62eb0e64d151ec97` |
| `run.sh` | `6666fe74c4515653baa81397f5d5c245e9c269b8c0b6f9108478e821e30f4da8` |
| `artifacts/test.log` | `4d7e3b116b4f5c5c026f075aca60cdb806909eb3caa49ed7a7c2f723e11ba182` |
| `artifacts/mutation-digest.log` | `7968f1264d992043d912a98cbf0d5d8eaeff0792c6e85925866a1bfeb65f2c19` |
| `artifacts/mutation-prereq.log` | `21972e98de331e3857033323e43065d664e1536c787ffd4c32115b37189df0ac` |

`manifest.sha256` binds these files plus this report. `REPORT.md` is written after
the runs and is therefore not listed inside itself.
