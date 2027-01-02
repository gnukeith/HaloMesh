# md1 REPORT — exact-comparison manifest and local fixture-only controller (D1)

Assignment md1, directive D1, priority critical. Sole writable destination `work/md1`.
Nothing was committed, built, deployed, or run against a target, device, service or network.

## 1. What was produced

| Artifact | Purpose |
|---|---|
| `manifest/comparison_manifest.json` | Frozen, self-hashing statement of exactly what is compared |
| `manifest/decision_rules.json` | Change/noise decision rules, frozen before any data existed |
| `src/md1_inputs.py` | Read-only input verifier and manifest builder |
| `src/md1_fixture.py` | Bounded deterministic synthetic event generator |
| `src/md1_controller.py` | The comparison controller (protocol, gates, metrics, journal, decision) |
| `src/md1_selftest.py` | 41-test discriminating suite |
| `run.sh` | Reproducible driver |
| `artifacts/` | Four arm runs, negative controls, journals, self-test log, checksums |

## 2. Core result: what is actually being compared

Proven by hash, not asserted:

- **Original = `reference-v8/kernels` (alias V).** All 126 pinned `base/` entries match V
  byte for byte, with no missing entry and no extra file. Tree digest
  `da858b0a465e3a0c16c6a22f68e390bfe52c92d8d3dd1b6ab16edbc80f9ba370`.
- **W was supplied and is excluded.** `reference-wave8/kernels` matches only 116 of the 126
  pinned base entries, mismatches 9 (`hip/index.hip`, `hip/linear.hip`,
  `runtime/src/collectives.cpp`, `runtime/src/engine.cpp`, `runtime/src/forward.cpp`,
  `runtime/src/prefix.cpp`, `runtime/src/runtime_internal.hpp`, `runtime/src/runtime_ops.hip`,
  `runtime/src/workspace.cpp`) and is missing `runtime/src/engram_allgather.hpp`. It is not the
  original for these packets. Recorded under `excluded_inputs`.
- **Y12 (primary), used as an unchanged packet.** Candidate tree
  `976b30b7a9dc5c4a1fad8c5e84bce36d627dc3e0a3297e83150c68d8bb87874e`. Three files differ from
  the original: `runtime/src/dspine2.cpp`, `runtime/src/runtime_internal.hpp`,
  `runtime/tests/test_runtime.cpp`. Patch `cd9c99fe…deaa68`.
- **C13 (independent alternative), used as an unchanged packet.** Candidate tree
  `6f975a2013525127749a144bb917f6a025a51cb94cb54971423214a7dd77e9cc`. Seven files differ and two
  are added (`runtime/src/fabric_preflight.hpp`, `runtime/tests/test_fabric_preflight.cpp`).
  Patch `7d09e466…3f83fe2`.
- **Both packets are re-derivable.** Applying each `candidate.patch` to V with a local
  unified-diff applier reproduces every pinned candidate hash exactly; no parse or apply
  problem was reported. The changed-file set equals the patch file set and equals `apply.log`
  in both cases. Both pinned `base/` manifests are identical, so the two arms share one original.

## 3. Core result: the controller

`src/md1_controller.py` runs the mandated protocol and enforces every listed requirement:

- **Ten balanced pairs**, alternating AB/BA, 5 each, checked against the frozen plan.
- **Independent histories** — history ids and seeds must be disjoint between arms.
- **Headroom** — `history + reserve + speculative <= 1,048,576`, generated tokens must fit the
  reserve, and a run whose history is below 409,600 can never be called primary.
- **Predefined change/noise decisions** — `manifest/decision_rules.json` is frozen, its sha256 is
  recorded inside the manifest, and the controller refuses to run if either hash moved.
- **Cache separation and interruption between arms** — cache keys and epochs must differ, and the
  *observed* gap between the two arms' event extents must be at least the declared interruption
  (2,000,000,000 ns in every pair of every run).
- **Failed restoration** — a failed `restore` marks the arm `failed`, invalidates the pair and
  preserves the failure text; nothing continues as if restored.
- **Incomplete evidence** — missing fields, mixed monotonic domains, censored streams and short
  active spans stay unknown, never zero, and drive `inconclusive`, never `no_change`.
- **Strict closed state after restart** — the append-only journal is replayed; an open arm, an
  open cache lease, a missing `run_close`, a trailing record after `run_close` or an unknown
  record type all refuse the run with outcome `void`. Every journal written by a completed run
  verifies closed.
- **Negative control** — original vs original, run first; if it reports anything but `no_change`
  the whole run is void.
- **No operational capability** — an AST audit of the controller and fixture source rejects
  socket, subprocess, http, urllib, pty, paramiko, requests, ftplib, telnetlib, smtplib, asyncio,
  multiprocessing and ctypes imports and `system`/`popen`/`exec*`/`spawn*`/`fork*` attributes. The
  audit runs on every invocation.

The decision metric is `c / (b * r)` with `b` and `c` measured commits per step and `r` the whole
step time ratio, including misses. `b` is never assumed: in every pair the baseline measures
`b = 4.5` commits per step, and the self-test asserts it is neither 1.0 nor hard-coded.

## 4. Runs and outcomes

| Run | Arm identity | Outcome | Usable pairs | Notes |
|---|---|---|---|---|
| negative control (inside each run) | original vs original | `no_change` | 10/10 | noise band 5.664e-4 log-ratio (0.057%) |
| `run-y12-neutral` | Y12 primary | `no_change` | 10/10 | threshold ln 1.05 |
| `run-c13-neutral` | C13 alternative | `no_change` | 10/10 | threshold ln 1.05 |
| `run-y12-synthetic-control` | Y12 primary | `change`, improvement | 10/10 | own band 0.1056 ≈ ln 1.111 |
| `run-c13-synthetic-control` | C13 alternative | `change`, improvement | 10/10 | own band 0.1056 ≈ ln 1.111 |

**These outcomes say nothing about whether Y12 or C13 is faster.** The fixture models no
behaviour of either packet, so a neutral candidate fixture is by construction the same
distribution as the original fixture; the two neutral runs are therefore a second negative
control under a different arm identity, not a measurement. The two synthetic-control runs use a
fixture whose step period is 10% shorter; that is a property of the fixture, not of either packet.
Every decision carries `claims.hardware_speed = null`, `claims.primary = false`,
`claims.evidence_level = "L2"`.

## 5. Discrimination evidence

`src/md1_selftest.py`: **41 tests, all passing.** It contains a negative control, a positive
control, a regression control, one deliberately violating fixture per gate, accounting mutations
(zero-commit step, duplicate token, accept/commit mismatch, delivery/commit mismatch), journal
states (open arm, open lease, closed, absent), manifest and rules tampering, wrong-packet tree
binding, and boundary tests for the closed-left/open-right window scan.

Two-edit checks were run against the real code and reverted:

| Break | Effect | Result |
|---|---|---|
| ratio forced to 1.0 | detector cannot fire | `test_positive_control_reports_change` and `test_regression_is_reported_as_change` FAIL; negative control still passes |
| `cache_separation` forced true | gate disabled | `test_cross_arm_cache_is_caught` FAIL |
| `no_overlap` forced true | gate disabled | `test_overrun_into_the_next_arm_is_caught_as_overlap` FAIL |
| `interruption` record type unhandled in `journal_state` | closed-state check false negative | `test_completed_run_journal_round_trips_as_closed` FAIL |

After each revert the suite returned to 41/41 with no marker left in the source.

**Negative finding, preserved.** The fourth break was not a synthetic break: md1's own
post-run verification found that `journal_state` rejected the `interruption` record type that
`run_comparison` writes, so every completed run reported as not strictly closed. The controller
would have refused a legitimate restart of its own output directory. Fixed, and covered by the
new round-trip test. All eight journals produced by the final runs now verify closed with 72
records each.

## 6. Fixture numbers (software only, not performance)

2 streams, 600 batched steps, 20 ms base step period with ±1% seeded jitter, commits cycle
[1,3,2,4,1,2,3,2] with a seeded phase per stream. Baseline stream 0: 1350 delivered and 1350
committed tokens, active 11.997 s, worst complete rolling 10 s window 1124 tokens, p99 token gap
20.184 ms, maximum stall 20.1968 ms. Commits per step is identical across arms by construction
because the step count is a whole multiple of the cycle; that is a fixture property chosen to keep
the negative control's sampling noise small, and it is not a property of the engine.

## 7. Unresolved items, recorded in the manifest and forwarded into every decision

14 items, `U01`–`U14`. In short: no checkpoint or weights; no engine or build configuration; the
`cycle/sources.sha256` HIP header hash not verified because that path is outside the assigned
inputs; no matched target logit, activation, RNG or per-token client tape, so sampled-law and
seeded-replay parity cannot be tested; only the 864-equal-positions and index 165/120 facts exist
about prior differences; the base tree is not materialised in `pinned/` and rests on 126 verified
hashes plus closure; no cluster, device, service, network or target capability; no core number was
assigned to md1 (15 was used); **A114 does not appear in any brief available to md1, so its scope
is unknown here**; the effect and noise thresholds are provisional constants, never calibrated;
only d64's percentile and rolling-window semantics are mirrored; Y12 and C13 overlap on two files
and are not composable; the fixture omits the tool, guard, resume, failure, cancellation and
admission-rejection event kinds; the fixture models one rank where the system has three.

## 8. Evidence level

L2 at most. This is a measuring instrument plus a hash-exact statement of the comparison. No
speed, latency, throughput or parity claim is made or can be made from this packet. L6 requires an
independently reproduced sustained lossless improvement on hardware, which is out of scope here.

## 9. Reproduce

```
bash work/md1/run.sh /tmp/hm-delivery-study.CoKUaGGX/review 15
```

One core, one job, `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR` set to
`work/md1/artifacts`, serialised with `flock -x <review>/cycle/limits/15 taskset -c 15`.

## 10. Checksums

- `artifacts/CHECKSUMS.sha256` — 30 files (PLAN.md, run.sh, `manifest/*`, `src/*`, `artifacts/*`)
  sha256 `48ca605a70702e08f4da2f87a151dd281dbe71ce07de55c9b412adb56225ba73`
- `manifest/comparison_manifest.json` file sha256
  `2f07c1410d6db603d6e3354d0fad0a1a25e02b93c3fbf2229ae8e9cebd29689f`, embedded `self_sha256`
  `c24808c2a71fe413092304d1acfce26c7265f1922c27c74fb9a8ee7f403d7e85`
- `manifest/decision_rules.json` sha256 `5c4093aebbce40a34b8f163a3ce103a574804092d14f91d15b44ed430fa316c8`
- Original tree `da858b0a…9ba370`; Y12 tree `976b30b7…87874e`; C13 tree `6f975a20…7e9cc`

`REPORT.md` is written after the checksum pass and is therefore not covered by
`artifacts/CHECKSUMS.sha256`.

## 11. Handoff

To the coordinator, for independent review and A114 adjudication:

1. **Independent review is not performed here.** Per `review policy` the coordinator alone
[Local workflow details omitted.]
   other, reviewing the same pinned revision blind. Nothing in this assignment is self-approved.
2. **A114 scope is unknown to md1** (U09). What md1 can offer the adjudicator: the comparison is
   hash-exact and unambiguous; both packets are unchanged and re-derivable; the controller
   discriminates and refuses to launder a fixture into a speed claim; and the packet cannot
   support any performance or parity verdict at all.
3. **Open decisions for the coordinator:** whether the provisional thresholds in
   `manifest/decision_rules.json` are acceptable (U10); whether md1's choice of core 15 stands
   (U08); whether the omitted event kinds (U13) and single-rank model (U14) must be covered before
   the controller is used on real runs.
4. **Not done, deliberately:** no builds, no HIP, no Cargo, no Lean, no network, no listeners, no
[Local workflow details omitted.]
