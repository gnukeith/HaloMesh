# HALO-46 — standalone gfx1151 wide-dedup MoE parity & benchmark runner

Status: **dev-qualified on `fedora`; no gfx1151 silicon run yet.** Every device
parity result, router bit comparison, grouped-boundary witness, and timing from
this runner is **UNVERIFIED** until Akame (`HALO-6`) executes the runbook in
§7 on a gfx1151 node under exclusive custody. No shared runtime, engine, or
kernel file was edited; the frozen HALO-28 `dedup_wide.hip` is linked unmodified
from a hash-pinned copy.

## 1. Scope and frozen inputs

The runner is a standalone device test driver for HALO-28's wide-dedup MoE
prototype (`tools/wide-dedup/dedup_wide.hip`, commit `f15c6ee9`), implementing
the HALO-28 `akame-silicon-parity-spec.md` as one binary plus a strict receipt
validator. It links:

- pinned `halo28/dedup_wide.hip` + `dedup_wide.h` + `wide_dedup_helpers.hpp`
  (`hm_moe_decode_dedup_wide[_u2]`, scratch query);
- pinned guard-04 `kernels/linear.hip` (m=1 reference `hm_moe_persistent_fast[_u2]`,
  installed `hm_moe_decode_dedup[_u2]`, grouped `hm_moe_grouped_prefill[_u2]`);
- pinned guard-04 `kernels/ops.hip` (`hm_moe_route_topk6_fp32`, rms/hc/etc.);
- pinned `kernels/include/halomesh_kernels.h`.

Pinned SHA-256 values (verified fail-closed before any device call; a missing
or mismatched pin exits 2 with no receipt):

| Pinned path | SHA-256 |
|---|---|
| `halo28/dedup_wide.hip` | `edb3ec953c3e9ef9e1271f258f5457bcc4b7522f49d96c196e12abfd625d369d` |
| `halo28/dedup_wide.h` | `dafa6ecc3ce04ac11c1eb733f14d0bf2f3dd8a965dd4dd9f070c7bdda2c32db0` |
| `halo28/wide_dedup_helpers.hpp` | `f38ad1072ebbc63a96f955ec5fc7f50052e63ee71703e3a053d1fe22cd0ef4a4` |
| `halo28/wide_dedup_oracle.cpp` (oracle pin) | `7067df3240d116db8d4d3575b5c93657eca890f1dd27c260d76fea4c9390ad90` |
| `kernels/linear.hip` | `40bf078d575bcafaef0e01aaaa7f9c74f0195303ffc278c953fd59b156325366` |
| `kernels/common.hpp` | `6478b37af0fb6afca798a9aadf8d2902fa9e4f4ca89706742bf74d35b80b6081` |
| `kernels/formats.hpp` | `345477d29bb5c3efbe6d4840e652ce84704443dda711e418a645ca72efadb666` |
| `kernels/wave.hpp` | `82ba307856708625f38ce023dd2c35e48156122de76a09a1134fdc5dc58d7c0e` |
| `kernels/packed.hpp` | `87a7ef8e6b0a2f7d018640f0a7defa7b67eedbd72b5683e9d1ea271267d010b2` |
| `kernels/grouped.hpp` | `61d81dac553af09c2d5c27ab3f94a4638face87310514d7942997d65a4901c25` |
| `kernels/selection.hpp` | `f6a44f62730e1546659fef958144c93ff25949179695b39da191c8e7cbbf4044` |
| `kernels/variants.hpp` | `13da32cb966f1ed9d3cd25f1216d0d68bb4a71acd3f0f1d73a85671c1ecd5c82` |
| `kernels/router.hpp` | `0956bbbc7d4275985bcdb284d29f50eabea4591c907a34b5ccad78ef4e35afe5` |
| `kernels/hc.hpp` | `21cf58c2ea05e80cf3d95a122f8b9e5c7c827669698722ab6e477afe1da70f88` |
| `kernels/ops.hip` | `3a47a5833bc16bfa8176fb6685eea48caa3bd892f81d8f3994befb6f9a3d47c9` |
| `kernels/include/halomesh_kernels.h` | `b301adf819986ef8b029a0c105652cadf5c5b6b53a67005cf32e30ff18d24ac4` |

Device-code reference objects used by `logs/verify_device_*.log`:

- HALO-28 `libhalo28_wide.so` `14e67aa54d417c39b9ccc755bd3f3a4aae5d63c6232d6507029899cc753009e6`
- HALO-26 `linear.o` `beaf48ac51386d91647fd5b3663cd9e1251e8330d38b439235c9ae4e26a5acb0`

## 2. Files

| File | Purpose |
|---|---|
| `src/wide_host.hpp`, `src/wide_host.cpp` | Pure C++20 host core: SHA-256, strict JSON, router model, deterministic fixtures (router/input/weights/U2), CSR, schedule parse+validation, bitwise comparators (output/mid/input/partial/composition), statistics/bootstrap, counterbalanced schedule, bandwidth model, scratch formulas, memory budget, status/exit contract. |
| `src/wide_runner.cpp` | The gfx1151 runner binary: CLI, fail-closed pin check, wrong-arch guard, weight upload, per-M verification (M=1 rejection + m1/dedup parity; M≥2 wide vs m1-serial vs installed-dedup; M≥65 grouped boundary), rejections suite, interleaved benchmark, receipt + sidecar + first-mismatch emission. |
| `tests/test_wide_host.cpp` | 148 host unit tests (pins, SHA/JSON, router/weights/U2, schedule corruption, bit compares, partial-row poisoned-output negative controls, stats, schedule balance, scratch/memory budget, status priority). |
| `tests/test_receipt_schema.py` | 38 tests: synthetic self-consistent `measured_success` fixture (test-only, never silicon evidence), ~35 negative controls, status/exit contract, real runner dry-run/wrong-arch/tampered-pin checks, `verify_device_code.py` negatives, `memwatch.py` behavior, privacy scan. |
| `tools/check_receipt_schema.py` | Strict receipt + sidecar validator (`halo46-checker-1.0.0`). |
| `tools/verify_pinned.py` | 15 runner pins + oracle pin (+ optional reference-object hash checks). |
| `tools/verify_device_code.py` | Hardened device-encoding comparator: distinct `--ours`/`--ref`, required `--ref-sha256` (optional `--ours-sha256`), fresh per-file extraction dirs under `TMPDIR`, fail-closed on empty/missing/wrong-arch bundles. |
| `tools/audit_isa.py` | ROCm LLVM ISA audit: wave32, zero spills/scratch/FP64, kernel metadata. |
| `tools/check_target_kernels.py` | Asserts the expected ISA rows (417-kernel runner section, 9 dedup_wide rows, m1/dedup/route rows). |
| `tools/check_no_cooperative.py` | Asserts the wide object imports no cooperative launch/grid-sync symbols and the frozen source has no cooperative reference (cooperative launch is only the pinned m=1 reference `persistent<false>`). |
| `tools/privacy_scan.py` | Fail-closed credential + dev-home-path + shared-`/tmp` scan. |
| `tools/memwatch.py` | Memory admission, live MemAvailable watch with stale/low abort, bounded stop (SIGTERM → grace → SIGKILL), post-run idle/identity check. |
| `build.sh` | Dev build + full qualification on `fedora` (no GPU required): pins, toolchain capture, compile, fixtures, oracle, validator tests, ISA audits, device-code compare, dry-run/wrong-arch/tamper negative controls, static red-flag scans with 1:1 disposition check, privacy scan. |
| `provenance.md` | Compiler/toolchain identity, exact versioned build/verification commands with target arch and flags, artifact and tool SHA-256s, dev-host limitation. |
| `PRIOR_OBJECTIONS.md` | PKT-10 R1 prior runner objections carried verbatim, with how this runner and its qualification pipeline address each. |
| `pinned/` | Hash-pinned copies of the frozen HALO-28 and guard-04 sources. |
| `README.md` | This document + Akame runbook. |

Qualification logs live in `logs/` (not committed to git; included in the
mirror): `qualification.log`, `build.log`, `pinned_check.log`,
`host_fixtures.log`, `oracle.log`, `checker_hashes.log`, `schema_tools_tests.log`,
`isa_audit.log`, `isa_audit_ops.log`, `target_kernels.log`,
`target_kernels_ops.log`, `check_no_cooperative.log`, `verify_device_dedup_wide.log`,
`verify_device_linear.log`, `dry_run.log`, `schema_check_dry_run.log`,
`wrong_arch.log`, `schema_check_wrong_arch.log`, `tamper_pin.log`,
`tamper_verify_pinned.log`, `artifact_hashes.log`, `privacy_scan.log`,
`hipcc_version.log`, `gxx_version.log`, `python_version.log`,
`rocm_version.log`, `toolchain_provenance.log`, and `static_scans/`
(`perf_redflag_scan.log`, `ml_redflag_scan.log`, `find_litter.log`,
`disposition.tsv` with one row per hit, `disposition_check.log`,
`scan_rcs.log`, `dead_vars_check.log`).

## 3. Dev qualification (fedora, gfx1201 dev GPU)

Run `./build.sh` from the work directory (`TMPDIR=$PWD/tmp`, never `/tmp`).
Expected results (all recorded in `logs/`):

- Pinned check: 18 checks PASS (15 runner pins + 1 oracle pin + 2 reference
  objects when present).
- Toolchain capture: `hipcc --version`, `g++ --version`, `python3 --version`,
  `hipconfig --version` recorded in `logs/toolchain_provenance.log` and
  `provenance.md` (HIP 7.2.53211-9999, clang 22.0.0.rocm, g++ 16.2.1, Python 3.15.2).
- Clean build: `g++ -Werror` host core, `hipcc --offload-arch=gfx1151 -Wall -Wextra`
  runner and objects, 0 warnings.
- Host fixtures: `pass=148 fail=0`.
- HALO-28 host oracle: `pass=28 fail=0`.
- Validator/tools tests: `Ran 38 tests ... OK`.
- ISA audit: `417 kernels, 3 images`, wave32, zero spills/scratch/FP64; target
  rows match (9 `halo28::dedup_wide_*` rows + m1/dedup/route rows).
- Device-code: `dedup_wide.o` vs HALO-28 `.so` 9/9 kernels, 53,816 encodings
  identical; `linear.o` vs HALO-26 `linear.o` 398/398 kernels, 850,910 encodings
  identical.
- Dry-run: exit 2, schema PASS (`not_run`, 15/15 pins match, scratch contract
  exact G-real values 209168 / 6036176 / 6130160 / 54155984).
- Wrong-arch guard on the dev gfx1201 GPU: exit 2, `overall_reason` starts
  `wrong_arch:gfx1201`, schema PASS.
- Tampered-pin negative control: exit 2, no receipt written, `verify_pinned.py`
  exit 1.
- Static red-flag scans over the authored runner delta (`src`, `tests`, `tools`,
  `build.sh`, `README.md`, `provenance.md`, `PRIOR_OBJECTIONS.md`):
  `perf_redflag_scan.py`, `ml_redflag_scan.py`, and `find_litter.py` logs in
  `logs/static_scans/`; every logged hit is covered 1:1 by
  `logs/static_scans/disposition.tsv` (`Justified` / `False positive` / `Fixed`
  with a one-line reason; `DISPOSITION CHECK PASS` in `disposition_check.log`).
- Privacy scan: PASS (0 hits, 0 secret bytes).

Exact artifact hashes are in `logs/artifact_hashes.log`; compiled binaries are
omitted from the shared Drive mirror and pinned by `OMITTED_FILES.sha256`.

## 4. Verification protocol

### 4.1 Geometries and M set

| Geometry | k | hidden | experts | topk | Use |
|---|---:|---:|---:|---:|---|
| `g-small` (default) | 1024 | 256 | 16 | 6 | Full required M set; ~6 MB procedural weights. |
| `g-real` | 5120 | 768 | 384 | 6 | Production shape; deterministic procedural weights (2.49 GB host + 2.49 GB device; no model downloads, no weight reads). |

Required M set (11): `{1, 8, 16, 40, 64, 65, 72, 136, 264, 513, 576}`. The
runner marks a run `incomplete` (exit 3) if `--m-list` is a subset; the G-real
spot set `{1,8,65,72,136,264,513,576}` is therefore accepted as `incomplete`
with the skipped M recorded as not-exercised (never as PASS). `--m-list` may
still be used for quick debugging.

### 4.2 Fixtures

All fixtures are deterministic and synthetic:

- **Router**: logits `unit(hash4(0x554e4946, row, expert, 1)) * 1.5`, bias
  `unit(hash4(0x554e4249, expert, 0, 2)) * 0.75`; `uniform` uses them as-is,
  `hot` sets `bias[0]=8.0`, `bias[1]=7.0` so experts 0 and 1 are in every row's
  top-6 (`c_0 = c_1 = M` → slab splits `ceil(M/64)`: 2 at M=65/72, 3 at 136,
  5 at 264, 9 at 513/576). Host model mirrors `router.hpp route_row<false>` and
  the grouped route-weight formula.
- **Input**: BF16 rows `unit(hash4(0x58414354, row, col, 7)) * 2.0`.
- **Weights**: procedural E4M3/MXFP4 (routed) and FP8 (shared) data/scales from
  fixed `hash4` seeds; U2 routed scale structures (`codes`, LUT `0x86827D78`,
  pages, exceptions, values) generated per expert/matrix as in the HALO-28
  oracle. U2 decodes to different values than the raw fixture, so U2 outputs
  must differ from raw bits on at least one fixture (checked).
- **CSR**: host-built ascending flat-job-index CSR from the router fixture; the
  device `hm_moe_route_topk6_fp32` CSR output is checked for ids/routes bits,
  counts, offsets, and per-expert job sets (order may differ due to atomics).

### 4.3 Per-M checks

**M = 1** (both routings, both formats):

- wide rejects M=1 fail-closed: scratch query 0 and both
  `hm_moe_decode_dedup_wide[_u2]` return `HM_INVALID_ARGUMENT` with device error
  counter unchanged.
- `hm_moe_persistent_fast[_u2]` (m=1 per row, 64 cooperative blocks,
  poll_limit 1e7) vs installed `hm_moe_decode_dedup[_u2]` (1 chunk): output
  FP32 bits, mid groups, input groups, and partial composition bitwise equal.

**M ≥ 2** (for each routing × format):

1. **Router**: device `hm_moe_route_topk6_fp32` ids/routes must match host bits
   (`ids_match`, `routes_match`, SHA-256 equal) plus CSR checks.
2. **Wide run**: poison output `0xa5`, reset device error, call
   `hm_moe_decode_dedup_wide[_u2]` with exact queried scratch bytes; dump
   schedule + partial/mid/input from scratch and output.
3. **Schedule invariants** (host-validated from the device-dumped schedule):
   `jobs_total == 6M`; per-expert `counts` equal live-id histogram; every expert
   `ceil(c_e/64)` slabs with `1 <= count <= 64`; slab union covers all `6M`
   live jobs exactly once; jobs ascending flat index per expert; no dummy rows;
   `slab_count <= 438`; per-row `expert_order` bits equal host model; scratch
   bytes equal the formula `21200 + 7Mk*2 + ((7M*hidden + Mk)/32)*68`.
4. **m=1 serial reference**: `M` independent `hm_moe_persistent_fast[_u2]` calls,
   one row each, per-row group buffers.
5. **Installed dedup reference**: `hm_moe_decode_dedup[_u2]` in chunks of ≤64
   rows, reassembling `y`, partial (7M rows: M shared + 6M routed), mid
   (7M × hblocks × 68 B), input (M × kblocks × 68 B).
6. **Bitwise comparisons (zero tolerance, `memcmp`-equivalent)**:
   - wide vs m=1: output FP32 bits, mid groups vs m=1 per-row groups, input
     groups, partial vs installed-dedup partial, wide partial composition
     (ascending expert order, shared last) vs m=1 y.
   - installed dedup vs m=1: output, mid, input, partial composition.
   - wide vs installed dedup: output, mid, input, partial.
   - All must be zero mismatches; output SHA-256 of wide, m=1, dedup must be
     equal (bitwise parity ⇒ equal hashes).
7. **U2 vs raw**: for the U2 format, `u2_differs_from_raw` records whether the
   U2 output differs from raw; at least one fixture must differ.
8. **Grouped boundary (M ≥ 65 only)**: run `hm_moe_grouped_prefill[_u2]` (the
   prefill path) and compare its output to m=1 and wide. This divergence is an
   intentional structural difference (grouped uses WMMA/rintf arithmetic) and is
   **not a parity failure**; it is recorded as `grouped_boundary` with
   `status: diverged|identical`, `wide_avoids_grouped: true`,
   `is_parity_failure: false`, mismatch totals, rows differing, first diff
   hexes and hashes. The M=65 hot raw case is also lifted to top-level
   `grouped_boundary_witness` and must be `diverged` for `measured_success`.

### 4.4 Rejections suite

Host-side scratch contract: exact G-real values (M=2 `209168`, M=64 `6036176`,
M=65 `6130160`, M=576 `54155984`) and zero for invalid m/topk/experts/k/hidden;
formula match for every geometry M.

Launch rejections (`HM_INVALID_ARGUMENT`, device error counter unchanged):
M=1, M=577, topk=5, experts=385, native BF16 shared matrices, unaligned
scratch, unaligned x, unaligned U2 routed descriptor.

Device-side validation rejections (schedule kernel runs, rejects, schedule
count and jobs_total stay 0, output buffer stays fully `0xa5`): duplicate ids,
out-of-range ids (`HM_INVALID_ARGUMENT`), non-finite routes (`HM_NONFINITE`).

### 4.5 First mismatch

On the first bitwise/router/schedule failure the runner records
`first_mismatch` (M, routing, format, buffer, row, col, index, xor, bit,
detail), writes `first_mismatch.json` and a 64-byte window
`first_mismatch.bin` into the evidence directory, stops further M values and
skips benchmarking, and exits 4 (`parity_fail`).

### 4.6 Status and exit-code contract

| `overall_status` | Exit | Meaning |
|---|---:|---|
| `measured_success` | 0 | Full M set, all parity/router/schedule/rejection/witness checks pass, counterbalanced timings complete and output hashes match verification. |
| `not_run` | 2 | Dry-run (`--dry-run`, reason `dry_run`) or wrong-arch / device unavailable guard. |
| `incomplete` | 3 | `--verify-only`, M-list subset, missing/non-divergent witness, or incomplete timing (no parity failure). |
| `parity_fail` | 4 | Any bitwise/router/schedule/scratch/rejection failure, or timed output hash mismatch (no-op/partial-row). Always beats `incomplete`. |
| `hip_error` | 5 | HIP/device error during verification or timing (highest priority after not_run). |

`--dry-run` always exits 2 and writes a `not_run` receipt without any device
call (pins and scratch contract are still evaluated host-side).

### 4.7 Receipt and evidence sidecars

Receipt schema `halo46-wide-dedup-parity-bench-v1` (validator
`halo46-checker-1.0.0`). Top-level: `schema`, `runner`, `provenance`
(15 pin entries with expected/actual SHA, reference `.so` SHA, device status/
arch/name/ROCm+driver versions/total memory/WGP count, runner exe SHA),
`memory_budget`, `verification` (`scratch_contract`, `rejections`, `M_<m>`),
`grouped_boundary_witness`, `benchmarks` (`M_<m>`), `checks`, `overall_status`,
`overall_reason`, and on failure `first_mismatch`.

Per-M evidence sidecars `M_<m>.json` (written to `--evidence-dir`, default
`<output>.evidence`) contain schema `halo46-evidence-sidecar-v1`, M, geometry,
and per routing/format the output hashes (+ grouped boundary when M≥65). Each
format entry in the receipt carries `evidence_sidecar: {file, bytes, sha256}`;
the validator requires the sidecar file to exist with exact byte size, SHA-256,
schema, and outputs identical to the receipt.

## 5. Timing methodology

- **Paths per M**: M=1 `["m1_serial"]`; 2≤M<65 `["wide","m1_serial"]`;
  M≥65 `["wide","m1_serial","grouped"]`.
- **Counterbalanced interleaved schedule**: canonical round-robin over all
  permutations (2 paths alternate; 3 paths cycle the 6 permutations). `--rounds`
  ≥ 10 and a multiple of 6 (default 12) so each path appears equally in every
  position and each ordered pair appears equally often
  (`max_position_imbalance = 0`, `max_pair_imbalance = 0`).
- **Warmup**: ≥ 5 iterations per path (default 5), untimed.
- **Timed window**: before each sample (outside timing) the runner resets the
  device error counter and poisons the output buffer with `0xa5`; it records a
  HIP start event, enqueues the op, records a stop event, synchronizes, and
  reads `kernel_ms` from the two events (op-only; allocation, fixture upload,
  poisoning, error reset/readback, event sync, output hash check, and JSON
  emission are outside timing). `wall_ms` is host steady-clock from enqueue to
  event completion. A sample is invalid if API status ≠ `HM_OK`, device error
  ≠ 0, or `kernel_ms`/`wall_ms` is non-finite or ≤ 0.
- **Output check**: after timing, each path's output is poisoned, re-run once,
  hashed, and compared to the verification hash for the same M/routing/format
  (uniform raw) — a no-op or partial-row timed path fails parity.
- **Statistics**: per path and metric `n`, median, min, max, mean, sample
  stdev, MAD, 95% bootstrap CI of the median (SplitMix64, 10,000 resamples,
  deterministic seed).
- **Bandwidth model**: bytes = weights touched by the path's schedule (wide:
  `ceil(c_e/64)` routed slabs + `ceil(M/64)` shared slabs; grouped:
  `ceil(c_e/rows)` routed tiles + `ceil(M/64)` shared tiles, `rows =
  expert_rows_for_grouped(M, experts)`; m1_serial: `M * (6 routed + shared)`)
  + `M*k*2` input + `M*k*4` output; `median_gbps = bytes / (median_ms * 1e6)`.
- **Ratios**: paired per-round ratios and reciprocal speedups with their own
  stats, plus ratio/speedup of medians: `wide_vs_m1_serial` (M≥2),
  `wide_vs_grouped` and `grouped_vs_m1_serial` (M≥65).
- These timings are a correctness-gated characterization, not a speedup claim;
  compare only within the same node and custody session.

## 6. Memory budget and admission

Conservative peak memory model (`memory_budget` in every receipt; exact integer
replication in the validator):

```
host_weights + device_weights + wide_scratch(max_m) + dedup_scratch(min(max_m,64))
+ m1_groups(max_m) + grouped_scratch(max_m) + outputs(max_m) + misc(16 MiB)
+ hip_overhead(1 GiB) = total_peak_bytes
admission_required_available_bytes = total_peak_bytes + 3 GiB + 64 MiB + 512 MiB
```

| Component | g-small (M=576) | g-real (M=576) |
|---|---:|---:|
| host weights (procedural) | 7,670,064 | 2,489,622,912 |
| device weights | 7,670,064 | 2,489,622,912 |
| wide scratch | 11,725,520 | 54,155,984 |
| installed dedup scratch | 1,435,920 | 6,150,416 |
| m1 per-row groups | 3,538,944 | 12,976,128 |
| grouped scratch | 9,288,916 | 41,992,708 |
| outputs + buffers | 14,903,428 | 58,221,572 |
| misc | 16,777,216 | 16,777,216 |
| HIP/runtime overhead | 1,073,741,824 | 1,073,741,824 |
| **total_peak_bytes** | **1,146,751,896** (1.068 GiB) | **6,243,261,672** (5.814 GiB) |
| OS reserve floor (3 GiB + 64 MiB) | 3,288,334,336 | 3,288,334,336 |
| admission margin | 536,870,912 | 536,870,912 |
| **admission_required_available_bytes** | **4,971,957,144** (4.630 GiB) | **10,068,466,920** (9.377 GiB) |

The numbers are emitted in `memory_budget`; verify them against the dry-run
receipt before admission (the validator recomputes them exactly). **Admission
gate**: `MemAvailable` must be ≥ `admission_required_available_bytes` on 3
consecutive samples before the runner starts; `memwatch.py` refuses (exit 10)
otherwise. **Live abort gate**: while the runner runs, `memwatch.py` samples
`/proc/meminfo MemAvailable` every second and stops the child (bounded:
SIGTERM, 5 s grace, SIGKILL) if two consecutive samples fall below
`3,288,334,336` (3 GiB + 64 MiB) — exit 12 — or if no valid sample is seen for
> 3 s (stale/lost samples) — exit 11. **Post-run idle/identity check**: after
the child exits, `memwatch.py` confirms the child pid is gone and three
one-second samples are ≥ 3,288,334,336 (exit 13 otherwise); `--expect-hostname`
mismatch exits 14. `timeout -k 10 <seconds>` wraps the whole run as an outer
hang bound (the runner creates no threads, so hang protection is external).

## 7. Akame runbook (gfx1151 silicon, exclusive custody)

Only Akame (`HALO-6`) and her ops specialist operate the Strix Halo desktops,
under exclusive custody preflight through restoration; single operator, no
parallel cluster probes, no network/OS/storage/boot changes, no weight
modification or downloads. Stage only the approved frozen artifacts
(`halo_wide_dedup_runner`, `pinned/`, `tools/`, `README.md`) under custody and
verify hashes before running.

### 7.1 Stage and verify

```bash
export STAGE=$HOME/halo46-run            # staged approved artifacts
export OUT=$STAGE/out                    # receipts, evidence, logs (bounded)
export TMPDIR=$STAGE/tmp
mkdir -p "$TMPDIR" "$OUT"
cd "$STAGE"

# Verify staged files against the frozen manifest and the omitted binary pin.
sha256sum -c MANIFEST.sha256             # all non-binary mirror files
sha256sum build/halo_wide_dedup_runner   # compare with OMITTED_FILES.sha256
python3 -I tools/verify_pinned.py --pinned-dir pinned
```

### 7.2 Dry-run (no GPU calls; expect exit 2)

```bash
./build/halo_wide_dedup_runner --dry-run --pinned-dir pinned \
  --output "$OUT/dry_run_receipt.json"
echo "dry_run_rc=$?"                      # must be 2
python3 -I tools/check_receipt_schema.py --receipt "$OUT/dry_run_receipt.json" \
  --exit-code 2 --expect-status not_run
```

Check `memory_budget.admission_required_available_bytes` in the dry-run receipt
(`4,971,957,144` for g-small; `10,068,466,920` for g-real).

### 7.3 g-small verify-only pass (expect exit 3)

```bash
timeout -k 10 1800 python3 -I tools/memwatch.py \
  --admission-required-bytes 4971957144 --admission-samples 3 \
  --min-available-bytes 3288334336 --interval 1 --max-stale 3 --stop-grace 5 \
  --post-idle-samples 3 --post-idle-min-bytes 3288334336 \
  --expect-hostname "$(hostname)" \
  --log "$OUT/memwatch_g_small_verify.jsonl" -- \
  ./build/halo_wide_dedup_runner --pinned-dir pinned --verify-only \
    --geometry g-small --warmup 5 --rounds 12 --bootstrap 10000 \
    --evidence-dir "$OUT/evidence_g_small_verify" \
    --output "$OUT/receipt_g_small_verify.json"
rc=$?; echo "g_small_verify_rc=$rc"      # expect 3 (incomplete: verify_only)
python3 -I tools/check_receipt_schema.py --receipt "$OUT/receipt_g_small_verify.json" \
  --exit-code "$rc" --expect-status incomplete
```

### 7.4 g-small full benchmark pass (expect exit 0, `measured_success`)

```bash
timeout -k 10 3600 python3 -I tools/memwatch.py \
  --admission-required-bytes 4971957144 --admission-samples 3 \
  --min-available-bytes 3288334336 --interval 1 --max-stale 3 --stop-grace 5 \
  --post-idle-samples 3 --post-idle-min-bytes 3288334336 \
  --expect-hostname "$(hostname)" \
  --log "$OUT/memwatch_g_small.jsonl" -- \
  ./build/halo_wide_dedup_runner --pinned-dir pinned --geometry g-small \
    --warmup 5 --rounds 12 --bootstrap 10000 \
    --evidence-dir "$OUT/evidence_g_small" \
    --output "$OUT/receipt_g_small.json"
rc=$?; echo "g_small_rc=$rc"             # expect 0
python3 -I tools/check_receipt_schema.py --receipt "$OUT/receipt_g_small.json" \
  --evidence-dir "$OUT/evidence_g_small" --exit-code "$rc" \
  --expect-status measured_success
```

### 7.5 g-real (production shape)

Admission requires `10,068,466,920` bytes available (peak ≈ 5.81 GiB: 2.49 GB
host + 2.49 GB device weights plus scratch/outputs; deterministic procedural
weights — no model files read). Run the full M set for `measured_success`:

```bash
timeout -k 10 5400 python3 -I tools/memwatch.py \
  --admission-required-bytes 10068466920 --admission-samples 3 \
  --min-available-bytes 3288334336 --interval 1 --max-stale 3 --stop-grace 5 \
  --post-idle-samples 3 --post-idle-min-bytes 3288334336 \
  --expect-hostname "$(hostname)" \
  --log "$OUT/memwatch_g_real.jsonl" -- \
  ./build/halo_wide_dedup_runner --pinned-dir pinned --geometry g-real \
    --warmup 5 --rounds 12 --bootstrap 10000 \
    --evidence-dir "$OUT/evidence_g_real" \
    --output "$OUT/receipt_g_real.json"
rc=$?; echo "g_real_rc=$rc"
python3 -I tools/check_receipt_schema.py --receipt "$OUT/receipt_g_real.json" \
  --evidence-dir "$OUT/evidence_g_real" --exit-code "$rc" \
  --expect-status measured_success
```

If the custody window cannot fit the full G-real set, run the minimum spot set
`--m-list 1,8,65,72,136,264,513,576`; it exits 3 (`incomplete`) and the
validator must be run with `--exit-code 3 --expect-status incomplete`; record
M ∈ {16, 40, 64} as **not-exercised** (not PASS). Do not report a spot run as
`measured_success`.

### 7.6 Gates

- **PASS** requires validator `RECEIPT SCHEMA CHECK PASS` with the matching
  exit code and expected status for each run, `memwatch` post-run idle OK, and
  the node restored. `measured_success` requires the full M set, both routings,
  both formats, all bitwise comparisons zero, router bits equal, schedule
  invariants, rejections, `u2_differs_from_raw` on at least one fixture, the
  M=65 grouped divergence witness, and complete counterbalanced timings whose
  output hashes match verification.
- **Stop immediately** (preserve `$OUT`, do not retry blindly, restore node,
  report to Rias `HALO-7` and Zero Two `HALO-5`) on: runner exit 4
  (`parity_fail`; keep `first_mismatch.json`/`.bin`), exit 5 (`hip_error`), any
  wrong kernel path, launch/device error, hang (`timeout` exit 124), or
  `memwatch` exit 10 (admission refused), 11 (stale/lost samples), 12 (live
  memory floor breached), 13 (post-run floor not restored), 14 (hostname
  mismatch). On exit 3 for a full run, inspect `overall_reason`
  (incomplete: e.g., missing witness or timing) and report as incomplete.
- **Restore**: no background processes left (`pgrep -f halo_wide_dedup_runner`
  empty), no config/network/storage changes, `memwatch` post-run idle samples
  above floor; write a `restore-confirmation` note in the custody log.

### 7.7 Evidence to return

`receipt_g_small.json` (+ `evidence_g_small/`), `receipt_g_real.json` (+
`evidence_g_real/`), `receipt_*_verify.json`, `memwatch_*.jsonl`, dry-run
receipt, validator outputs, and a `manifest.txt` with UTC start/end, hostname,
GPU arch/ROCm/driver versions (also in `provenance.device`), operator, custody
preflight/restoration references, and the runner binary SHA-256. No prompts,
user data, or model tensors are read or written by this runner.

## 8. Limits and unverified items

- **No silicon run yet**: all gfx1151 parity, router-bit, witness, and timing
  outputs are UNVERIFIED until §7 runs.
- **Device router transcendentals**: the host router model uses host libm
  `expf`/`log2f` for softplus; if the device's transcendentals differ in the
  last bit, the router check fails closed (`parity_fail`, exit 4). Only the
  silicon run decides this.
- **Grouped boundary divergence** is expected at M=65 (structural WMMA/rintf
  arithmetic) and recorded as a witness, never as a parity failure; it does not
  gate `wide_vs_m1` parity.
- **Kernel-level only**: engine-level dispatch parity (spec §5B) and greedy
  token parity (spec §5C, beyond device router bits) are out of scope for
  HALO-46.
- **G-real fixtures** are deterministic procedural weights (2.49 GB), not the
  node's model weights; no downloads or weight modification.
- **Timing scope**: one node, one custody session; not a speedup claim and not
  comparable across nodes or with the HALO-19 traffic run.
- **Memory model** is conservative (1 GiB HIP overhead, 16 MiB misc, 512 MiB
  admission margin); actual peak is reported only indirectly via admission and
  memwatch samples.
