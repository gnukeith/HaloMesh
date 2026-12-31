# PKT-10 prior objections (carried byte-for-byte verbatim)

Source: `docs/reviews/pkt-10/decision-record.md` (project Drive; PKT-10 closed, NOT CLEARED).
The nine objection bullets below are copied byte-for-byte verbatim from the decision record. Each
objection refers to the earlier HALO-26 graph-replay runner; the HALO-46 runner is a standalone,
non-graph parity and benchmark driver for the frozen HALO-28 wide-dedup MoE kernel (`dedup_wide.hip`,
commit `f15c6ee9`), and the section after the verbatim block records how this runner and its
qualification pipeline address each lesson.

## Verbatim objections from PKT-10

- **PKT10-OBJ-1 (no-op and partial-row HIP graph replay silently pass all X0 and X1 verification checks, measured_success exit 0):** dev.d_y[p] is shared between eager and graph modes (src/halo26_runner.cpp:331-334). In verify_m, run_eager runs immediately before run_graph on X0 (1199-1203) and X1 (1383-1386), and neither clears or poisons dev.d_y[p] before launch (only d_err is zeroed). Verified by compiling the unmodified runner against a mock HIP runtime: (a) hipGraphLaunch returning hipSuccess as a complete no-op -> run_graph reads back run_eager's X0/X1 output, exit 0 measured_success, passes checker 1.1.0, reports fabricated 1461.5x-2616.3x graph speedups; (b) Path A graph replay skipping rows 1..M-1 inherits rows from run_eager, exit 0 measured_success, passes checker; (c) only active overwrite with stale X0 output is caught. **Resolution:** poison dev.d_y[path] with a non-zero sentinel pattern or use disjoint eager/graph buffers before every verification launch in run_eager and run_graph (strictly outside the timed op region); add negative-control tests proving complete no-op and partial-row graph replay fail with overall_status=parity_fail (exit 4); rebuild on fedora, re-run full qualification, re-freeze under a new Packet ID.
- **PKT10-OBJ-2 (verification status precedence inversion and omitted any_graph_parity_fail):** src/halo26_runner.cpp:1476-1478 checks incomplete before parity_fail (inverts dataset-level 2235-2238 and overall-level 2299-2316 precedence); line 2302 checks any_parity_fail || any_ca_fail || any_changed_fail and omits any_graph_parity_fail. Verified: corrupting Path B graph output on fp32_pinned X0 gives graph_vs_eager_X0=fail but status=incomplete, exit 3, checker accepts; corrupting Path C vs Path A reaches overall parity_fail (exit 4) via any_ca_fail but mislabels verification.fp32_pinned.status, M_2..9.status, witnesses.fp32_pinned.status as incomplete. **Resolution:** enforce hip_error > parity_fail > incomplete > pass at 1476-1478, include any_graph_parity_fail in 2302, reject overall_status=incomplete when any parity/changed-input check is fail in the checker, add regression tests.
- **PKT10-OBJ-3 (checker 1.1.0 still accepts non-compliant/self-contradictory measured_success receipts):** rounds=1 (<5) and warmup=0 pass; output SHA-256 digests and full row-0 witness uniformity unchecked (graph_X1==graph_X0, C!=A, graph_X0!=eager_X0, non-uniform row0 all pass); sidecar integrity unchecked (0-byte corrupt sidecar passes; --evidence-dir containment unverified); provenance actual!=expected with match=true passes; omitting expect_a_b_diff skips A-vs-B cross-check (tests omit it too); bool accepted as int; empty schedule entries and min_us>max_us pass. **Resolution:** harden checker (bump version): rounds>=5 and warmup>=1; output SHA equalities/inequalities; full witness row-0 uniformity; sidecar containment/SHA/H26C v1 header+size; actual==expected on pinned_sources and halo16_companion_pins; require expect_a_b_diff; reject bool-as-int; schedule/order/monotonic-stats validation; positive+negative tests.
- **PKT10-OBJ-4 (missing push-gate static/dead-code & build provenance evidence, unsafe/stale single-node cluster execution procedure):** no static/dead-code scan logs or disposition table (perf_redflag_scan, ml_redflag_scan, find_litter); omits logs/build.log (written by build.sh:12,58) and compiler/ROCm versions; independent scan finds 76 perf hits (19 HIGH, 57 CHECK), 24 ML hits (4 HIGH, 20 CHECK), 4 litter, plus unused vars kBootstrapSeedLo (halo26_host.cpp:15) and per_byte_code_counts (:1366). Missing U2 memory-footprint disclosure (~52.7 MiB GPU unified memory + ~200+ MiB host), PKT-07 stop/admission gating (rank-0 MemAvailable only ~24.85 MiB above floor while Spellbreak runs), pre/post MemAvailable>=3 GiB+64 MiB checks, disposable run-owned staging/cleanup/rollback. Stale runbook pointer to handoffs/HALO-26/README.md (old broken validator), stale pass=12 fail=0 vs pass=32 fail=0, README:94 omits --require-pinned-sources from the Akame invocation. **Resolution:** remove dead vars, run scanners on fedora + include logs + disposition table; include build.log + hipcc/g++ versions; update README/report with memory footprint, explicit PKT-07 Spellbreak-stop prerequisite and MemAvailable pre/post gate, disposable single-node staging/cleanup/rollback, --require-pinned-sources, corrected handoff path/test counts.
- **PKT10-R2-01 (graph replay proof):** X0 and X1 both run eager immediately before graph into the same d_y[path]; run_graph clears only the error flag (src/halo26_runner.cpp:413-425,481-483,517-545,1197-1203,1378-1412). A graph launch that reports success but writes nothing reads back the fresh eager result in both phases; a CPU dataflow control passed parity and changed-input checks with zero graph writes for both witnesses. Invalidates the required replay proof and can admit invalid graph timings. **Resolution:** independent or sentinel-reset verification outputs outside timed intervals, plus a no-write replay control that fails.
- **PKT10-R2-02 (receipt integrity):** checker 1.1.0 accepted a 4-byte magic-only sidecar in place of the 460,816-byte H26C file with a mismatching stored SHA, and accepted absent sidecars when --evidence-dir was omitted; also accepted graph X1 digest equal to X0 but unequal to eager X1, a nonuniform witness last column, trailing-newline hex, and 12 empty round records (tools/check_receipt_schema.py:41-44,217-230,507-617,716-767). **Resolution:** require and validate both H26C files for every passing verification, bind their bytes to the receipt, cross-check run digests, full witness summaries, exact field types/hex, and schedule against sample positions; add rejecting controls.
- **PKT10-R2-03 (U2 hardware admission):** the frozen Akame command specifies no fresh memory admission, live abort threshold, or bounded stop. The runner holds three X0 datasets plus one X1 and allocates HIP buffers, about 253 MiB of explicit payloads before runtime/graph/receipt overhead (src/halo26_runner.cpp:43-46,315-338,1790-1795,2075-2078). The prior rank-0 margin was only 24.85 MiB above its then-applicable watch floor. **Resolution:** freeze a single-node operator procedure with a conservative peak budget, fresh admission before starting the process, live abort on low/stale/lost samples, and a bounded stop and post-run idle/identity check. PKT-07 clearance alone supplies none of that for this invocation.
- **PKT10-R2-04 (build evidence):** build.sh:9-10,106-112 does not enforce the expected reference-object hashes; tools/verify_device_code.py:24-38,79-101 reuses the same extraction directory for equal basenames. With fixture LLVM reporting success but emitting no reference bundle, the frozen verifier compared the leftover candidate image to itself and printed PASS. **Resolution:** enforce distinct, hash-pinned references and fresh extraction directories; reject missing/empty images in regression tests.
- **PKT10-R2-05 (exit/status contract):** a successful --dry-run emits not_run but returns 0 (src/halo26_runner.cpp:1672-1676,1972-1980), contrary to the specified exit 2; an isolated B graph parity failure accompanied by a witness mismatch can also become incomplete/3 because M-level classification prefers incomplete and the overall parity branch omits any_graph_parity_fail (:1475-1479,2280,2297-2307). **Resolution:** align classification, exit codes and build callers; test both branches.

## How the HALO-46 runner addresses each objection

### PKT10-OBJ-1 and PKT10-R2-01 (no-op / partial-row replay silently passing)

- This runner executes no HIP graphs at all: each launch is a direct kernel enqueue on the runner
  stream, and the qualification pipeline rejects cooperative-launch or grid-sync symbols in the wide
  object (`tools/check_no_cooperative.py`).
- Every verification and timed launch writes into a run-owned output buffer that is poisoned with a
  non-zero sentinel (`0xa5`) before the launch, and readback is compared against an independent
  oracle buffer and against the per-path host reference; a no-write or partial-row launch therefore
  reads back the poison and fails parity.
- Negative controls in `tests/test_receipt_schema.py` and `tests/test_wide_host.cpp` cover no-op
  output, partial-row output, wrong-output-hash, and truncated-sidecar cases; the schema validator
  rejects receipts whose recorded digests or row-uniformity checks disagree with the sidecar bytes.
- Output digests are computed from the readback bytes at verification time and bound into the
  receipt; timing samples are taken only around the kernel enqueue between HIP events, strictly
  outside the verification buffers.

### PKT10-OBJ-2 and PKT10-R2-05 (status precedence and exit/status contract)

- Status precedence is `hip_error > parity_fail > incomplete > pass`, enforced in the runner's
  overall-status computation and re-checked independently by `tools/check_receipt_schema.py` (it
  rejects `overall_status=incomplete` or `pass` when any parity check failed, and rejects
  `measured_success` when a required check is missing).
- A `--dry-run` run emits `not_run` checks and exits 2; the build script asserts exit code 2 and
  validates the dry-run receipt with the hardened validator (`build/dry_run_receipt.json`).
- The wrong-arch (`gfx1201`) negative control exits 2 with an `arch_mismatch` failure and no
  measured claim; the tampered-pin negative control exits 2 without writing a receipt.
- Regression tests cover the precedence table, dry-run exit code, wrong-arch receipt, and status
  contradictions.

### PKT10-OBJ-3 and PKT10-R2-02 (receipt integrity and validator strictness)

- The validator `tools/check_receipt_schema.py` is versioned `halo46-checker-1.0.0` and is
  fail-closed: strict JSON (no NaN/Infinity, no duplicate keys, exact int/float types with bool
  rejected as int), schema-version and required-field checks, `warmup >= 5` and `rounds >= 10`
  (multiple of 6, exact counterbalanced schedule matched against recorded sample order),
  schedule-vs-sample alignment and balance, sidecar existence/SHA-256/byte-length/schema checks,
  raw-vs-u2 digest equality/inequality for every `M >= 2` pair, uniform-vs-hot router/output
  divergence (routing must be exercised), grouped-boundary witness validation, timing completeness
  and monotonic stats, and exact memory-budget recomputation (`admission_required_available_bytes`).
- The validator requires the per-M evidence sidecars and `--evidence-dir` containment for every
  `measured_success` fixture; a missing sidecar, missing `--evidence-dir`, or omitted cross-check
  field is itself a validation failure, and `u2_differs_from_raw` must agree with the recorded
  digest comparison.
- The 38 tests in `tests/test_receipt_schema.py` include roughly thirty-five negative controls that
  mutate one receipt field or sidecar byte at a time and assert rejection; positive controls assert
  the genuine synthetic fixture and real receipts pass. The build script runs both the dry-run and
  wrong-arch receipts through the validator.

### PKT10-OBJ-4 (static/dead-code scans, build provenance, memory and execution procedure)

- Static scans run in `build.sh` over the authored runner delta: `perf_redflag_scan.py`,
  `ml_redflag_scan.py`, and `find_litter.py` logs are under `logs/static_scans/`, and
  `logs/static_scans/disposition.tsv` carries one row per hit with a disposition
  (`Justified` / `False positive` / `Fixed`) and a one-line reason. The build script's inline
  disposition check enforces an exact 1:1 match between logged hits and disposition rows and fails
  the build on any missing or extra row.
- Toolchain identity and exact versioned commands are recorded in `provenance.md` and
  `logs/toolchain_provenance.log`, `logs/hipcc_version.log`, `logs/gxx_version.log`,
  `logs/python_version.log`, `logs/rocm_version.log`, and `logs/build.log` (compiler flags,
  target arch `gfx1151`, zero warnings).
- Memory footprint is disclosed and gated: `g-small` total peak 1,146,751,896 B (1.068 GiB) and
  `g-real` total peak 6,243,261,672 B (5.814 GiB) with admission requirements 4,971,957,144 B and
  10,068,466,920 B; any future gfx1151 run is launched under `tools/memwatch.py` (README section 6)
  with `--admission-required-bytes` from the receipt, which enforces fresh admission before launch,
  live abort below the floor (3 GiB + 64 MiB), bounded stop, and a post-run idle check. The dev
  host (`fedora`, GPU `gfx1201`) cannot run the `gfx1151` kernel; no silicon or speedup claim is
  made until Akame runs it on a `gfx1151` node.
- All staging, temporary reference copies, and tamper controls are run-owned under the workspace
  `tmp/` and removed or confined to `TMPDIR`; the README documents the disposable single-node
  staging/cleanup/rollback procedure and the corrected handoff path and test counts.

### PKT10-R2-03 (hardware admission, live abort, bounded stop)

- `tools/memwatch.py` implements the single-node operator procedure: conservative peak budget from
  the measured memory-budget table, fresh `MemAvailable` admission check (3 consecutive samples)
  before the runner starts, live abort on a low or stale sample, a bounded stop (SIGTERM, grace,
  SIGKILL) for the child, and a post-run idle check confirming the child is gone and `MemAvailable`
  recovered above the floor. Its behavior is covered by `TestRunnerIntegration.test_memwatch`.
- The runner reports the measured memory budget and `admission_required_available_bytes` in every
  receipt (recomputed exactly by the validator); the README states the pre/post
  `MemAvailable >= 3 GiB + 64 MiB` gate and the Spellbreak-stop prerequisite for any future
  gfx1151 run.

### PKT10-R2-04 (build evidence and device-code verification)

- `tools/verify_pinned.py` enforces SHA-256 pins for the 15 runner inputs and the oracle reference
  before any compile, and `build.sh` fails closed on a tampered pin (negative control: exit 2, no
  receipt).
- `tools/verify_device_code.py` copies distinct, hash-pinned reference objects into a fresh
  `mkdtemp` extraction directory per invocation, rejects missing or empty images, and compares the
  full per-kernel instruction encodings of `dedup_wide.o` against the HALO-28 `libhalo28_wide.so`
  (9/9 kernels, 53,816 encodings identical) and `linear.o` against the HALO-26 `linear.o`
  (398/398 kernels, 850,910 encodings identical).
- Negative-control tests cover missing/empty reference bundles and mismatched kernel sets, so the
  verifier can no longer compare a candidate image against itself.
