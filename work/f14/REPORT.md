# F14 report — durable split framing for spec telemetry

## Outcome

The reported defect is fixed and every designated suite passes on the corrected
tree. The split summary is now rendered in three value-complete forms, each
bound-checked against the existing 4096-byte framing constant; when even the
last form cannot fit, nothing is emitted and the failure is explicit. The
correction is 173 delta lines in one header.

`long_mixed` on the corrected tree:

```
steps=32   summary_bytes=3974 too_long=0
steps=128  summary_bytes=4073 too_long=0
steps=512  summary_bytes=4052 too_long=0
steps=2048 summary_bytes=1967 too_long=0     (was 4150, too_long=1)
steps=8192 summary_bytes=1982 too_long=0     (was 4210, too_long=1)
```

## What changed

Only `runtime/src/spec_telemetry.hpp` differs from F13.

1. `fits_split_frame()` — one gate: `!overflow && size <= kMaxSplitSummaryBytes`.
2. `write_aggregate_summary()` now renders up to three forms and returns whether
   one fit. Form 3 defers the five bucket groups to detail frames; the summary
   reports `"buckets":{}` and `detail_chunks` already counts them.
3. `write_bucket_detail()` — the same bucket object the inline summary carried,
   emitted as an ordered, indexed, counted `aggregate_detail` frame.
4. The detail loop and the terminator use the same gate, so no split piece can
   be emitted oversized.
5. The bucket key table is shared instead of duplicated.

Unchanged: tests, thresholds (`kMaxSplitSummaryBytes` 4096, record cap 65536,
inline cap 12288), field semantics, callback timing scope, the terminal loss
ledgers, quotas and timeouts. Nothing outside the split-aggregate writer moved.

## Evidence

All commands are in `out/verify_all.log`; the trees are `f13/` (rebuilt) and
`f14/` (corrected).

| suite | F13 | F14 |
|---|---|---|
| `test_spec_telemetry` (pinned tree) | 108440 checks, 0 fail | 108440 checks, 0 fail |
| `test_spec_telemetry_f10` (pinned tree) | 173, 0 fail | 173, 0 fail |
| `review_regression` (D90) | 0 fail | 0 fail |
| `validate_frames.py` on its frames | 0 errors | 0 errors |
| `f13_adverse_framing` | 16082, 0 fail | 16082, 0 fail |
| `f13_sink_mixed_overflow` | 2914, 0 fail | 2914, 0 fail |
| `long_run` | exit 0 | exit 0 |
| `long_mixed` | **exit 1** | **exit 0** |
| new `f14_split_bound` | **45 failures** | 301926 checks, 0 fail |

Ordinary formats are byte-identical to F13: F13 test frames (553 lines), F13
sink frames (264), `test_spec_telemetry --dump-json` (1170), and D90 frames
(1155 lines, identical in 3 of 3 paired runs). The D90 suite has a
timing-dependent concurrent-socket capture, so its frame count varies between
runs of the same binary; paired runs of the two trees are identical.

Build flags are pinned to the F12/F13 set
(`-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread`);
every build log is empty, and each suite's `-MM` dependency closure
(`out/<tag>/*.deps`) pins the expected project headers only.

### Negative controls

Seven mutants of the corrected header, each injecting one defect:

| mutant | result |
|---|---|
| `m7_no_second_bound_check` (the F13 defect) | killed, 45 failures |
| `m1_unchecked_third_form` | killed, 12 |
| `m2_unaccounted_deferral` | killed, 31 |
| `m3_silent_success_on_unrepresentable` | killed, 124 |
| `m4_deferred_buckets_omitted` | killed, 33 |
| `m5_detail_gate_removed` | **survived** |
| `m6_end_gate_removed` | **survived** |

`m5` and `m6` survive because those two gates are unreachable today: with every
counter saturated the largest detail frame is 1131 bytes and the terminator is
1620, against a 4096 bound. The new test turns that claim into an executable
guard (both must keep at least 2x headroom), so a future field that doubles a
detail frame fails the test instead of silently outgrowing the contract.

### Measured reach of each correction

Counter-scale sweep, every counter at 10^d - 1, widest derived ratios:

| digits | compact only | smallest exact in-summary buckets | deferred buckets (shipped) |
|---|---|---|---|
| 1 | 4091 fits | 2621 fits | 2117 fits |
| 7 | 5387 | 3917 fits | 2873 fits |
| 8 | 5628 | 4158 | 3004 fits |
| 16 | 7588 | 6118 | 4059 fits |
| 17 | 7829 | 6359 | 4190 — explicit failure |

The shipped form carries the summary to 16-digit counters; beyond that the
failure is explicit (no summary frame, `summary_missing`, `summary_written:false`,
drain returns false). At 19-20 digits nothing fits, which is the intended
backstop.

## Compatibility finding (must be read before merging)

The deferred frames use a new detail kind, `"bucket"`. The D90 validator
whitelists `by_S`, `slot`, `generation`, so it rejects a tier-3 aggregate with
exactly five errors (`bad detail kind 'bucket'`); every other validator check —
JSON, ordering, strictly increasing indices, `detail_total == detail_chunks`,
`sent + dropped == chunks`, `summary_written` — passes on those frames
(`out/tests/f14/tier3_frames.jsonl`, 295 frames). Tier 3 does not occur in any
designated suite, so the designated runs still validate cleanly.

If the coordinator prefers no new kind, the alternative is the smaller exact
in-summary bucket encoding: it needs no new frame kind and no accounting
change, but it only carries counters to 7 digits, and it changes the bucket
value shape for old readers. The measurement above is the trade-off.

## Not verified

- No cluster, device, HIP, Cargo, network or service was touched; this is a
  host-side header change verified on CPU only.
- No reviewer has looked at this. Nothing is merged, approved or deployed.
- `out/<tag>/*.deps` contain absolute build paths emitted by the compiler; they
  are scratch evidence, not tracked files.

## Reproduce

```
cd work/f14
./verify_all.sh          # both trees, all suites, new test, mutants, probe, delta
./run.sh f13 f13         # baseline: long_mixed exits 1
./run.sh f14 f14         # corrected: everything exits 0
./run_tests.sh f14/runtime/src f14
```

## Artifacts

| path | sha256 |
|---|---|
| `f13/runtime/src/spec_telemetry.hpp` (rebuilt F13) | `9811986442eedd9149bd19cc1860c12e3d73e1a8d95887ef60b51b1c9b61b317` |
| `f14/runtime/src/spec_telemetry.hpp` | `8bdc1e2f2c60235f58dbb7f83335941213385bd81b8cd9d2fcc09667038d93e5` |
| `delta_f14_vs_f13.patch` (173 lines, applies `--fuzz=0`) | `70e0a052efe558730b5ef9b6f3446369c807f7a8ffc39daf73649d346b472f4b` |
| `tests/f14_split_bound.cpp` | `f07993cf5eac9aa3113c20e6c361745feb111d3178ca949af9c0de48692b2250` |
| `probe/f14_probe.cpp` | `92f645b46fa8376766e66f3d2563e11f4a50f604b7ca59734c40bb3a2b7df277` |
| `out/tests/f14/tier3_frames.jsonl` | `417ff1fd54e1bd02c213f1b23107c232bd3e2887560f03a785e6db69a87d7323` |
| `out/verify_all.log` | full run log |

Supplied inputs are unmodified; their checksums are in `out/verify_all.log`'s
run and in `base_inputs.sha256`. Total scratch 15 MiB.