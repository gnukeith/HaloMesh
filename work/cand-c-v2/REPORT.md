# Combined DeepSeek Candidate C v2 Report

Stacks `A23` (Rust adaptive 400K prefill chunking) cleanly onto Combined DeepSeek Candidate C v1 (`cand-b-v2` + `A16` + `A19` + `LH-A15`) on base commit `db0143abed1c91c5c69f984f0cd69f7df934949d` (`b8`). All five DeepSeek optimizations compose with zero conflicts, zero compiler/clippy warnings, and 105/105 Rust library tests passing on CPU 8.

No `ssh`, `scp`, `hipcc`, GPU devices, model weights, cluster nodes, or `hw-runs/` paths were accessed. No tracked repository files or global configs were modified. All temporary `/tmp/` extracts were removed before exit.

## Deliverables and SHA-256 Digests

| Artifact | Lines | Bytes | SHA-256 |
|---|---:|---:|---|
| `cand_c_v2_delta_vs_cand_c_v1.patch` | 1,277 | 49,528 | `7e3dbbc3ecb8ecffdf64aa5a2f1e5d541b88cc5b0348f52f1bbc60128ed9aec4` |
| `cand_c_v2_overlay_vs_b8.patch` | 19,419 | 814,865 | `e68477a0188c2a2ed937e4e542ca5d9fdf2ee5dc33d36d3a23859a5e096ce019` |

Pinned read-only inputs verified in-session:

| Input | Commit / SHA-256 |
|---|---|
| Base commit (`b8`) | `db0143abed1c91c5c69f984f0cd69f7df934949d` |
| `cand_c_v1_overlay_vs_b8.patch` | `310321bef1b7cee58005ea3235e7125022eabbaedbe4e6f94321dd746b19dd9c` |
| `a23_adaptive_chunking_delta_vs_cand_a_v2.patch` | `a7ff0b98269f156d5fdcba789e2cef26333e5cdc77a096ca13506967e2ded65c` |

## Diff Stats

Delta vs Candidate C v1 (`cand_c_v2_delta_vs_cand_c_v1.patch`):

```text
 control-plane/src/ffi.rs       | 872 +++++++++++++++++++++++++++++++++++++++--
 control-plane/src/scheduler.rs | 248 ++++++++++++
 2 files changed, 1092 insertions(+), 28 deletions(-)
```

Full overlay vs `b8` (`cand_c_v2_overlay_vs_b8.patch`):

```text
 control-plane/src/ffi.rs                         | 6796 +++++++++++++++++++++-
 control-plane/src/http.rs                        | 2615 ++++++++-
 control-plane/src/keys.rs                        |   12 +-
 control-plane/src/main.rs                        |  230 +-
 control-plane/src/prefix.rs                      |  739 ++-
 control-plane/src/scheduler.rs                   |  299 +-
 control-plane/tests/common/mod.rs                |    8 +-
 control-plane/tests/revocation_purge_contract.rs |  954 +++
 kernels/hip/index.hip                            |   10 +-
 kernels/hip/linear.hip                           |   53 +-
 kernels/hip/router.hpp                           |    9 +-
 kernels/include/halomesh_kernels.h               |    6 +
 kernels/runtime/CMakeLists.txt                   |    3 +-
 kernels/runtime/include/halomesh_runtime.h       |   47 +
 kernels/runtime/runtime.map                      |    2 +
 kernels/runtime/src/collectives.cpp              |   79 +-
 kernels/runtime/src/dspine2.cpp                  |  342 +-
 kernels/runtime/src/engine.cpp                   |  877 ++-
 kernels/runtime/src/forward.cpp                  |  236 +-
 kernels/runtime/src/prefix.cpp                   |  625 +-
 kernels/runtime/src/runtime_internal.hpp         |  325 +-
 kernels/runtime/src/runtime_ops.hip              |  144 +-
 kernels/runtime/src/schedule.cpp                 |    2 +-
 kernels/runtime/src/snapshot.cpp                 |  658 ++-
 kernels/runtime/src/snapshot.hpp                 |    2 +
 kernels/runtime/src/spec.cpp                     |  200 +-
 kernels/runtime/src/vision.cpp                   |   34 +-
 kernels/runtime/src/worker_config.hpp            |   23 +-
 kernels/runtime/tests/fabric_parity.cpp          |    2 +-
 kernels/runtime/tests/test_runtime.cpp           |  444 +-
 kernels/transport/include/halomesh_transport.h   |   29 +-
 kernels/transport/src/rdma_fabric.cpp            |  244 +-
 kernels/transport/src/rdma_runtime.hpp           |    4 +
 33 files changed, 15066 insertions(+), 987 deletions(-)
```

## Composition and Conflict Resolution

Applied `a23_adaptive_chunking_delta_vs_cand_a_v2.patch` onto `b8 + cand_c_v1_overlay_vs_b8.patch`:

1. **`control-plane/src/scheduler.rs` (0 conflicts):**
   - Applied directly with `git apply -C3 --whitespace=error --include=control-plane/src/scheduler.rs` (hunk 3 landed with a +4 line offset due to Candidate C v1's `discard_parked_session`).
   - Added `MIXED_FIXED_US`, `FLOOR`, `WINDOW`, `MIXED_GAP`, `DecodeWindow`, `MixedBudget`, `AdmissionLease::admitted_at`, and the 4 `scheduler::tests::adaptive_*` tests.

2. **`control-plane/src/ffi.rs` (1 import context conflict resolved, plus field alignment with `LH-A15`):**
   - Kept Candidate C v1's `use crate::prefix::IMAGE_TOKEN_ID;` and kept unused production `session_state_hash` omitted; extended `use crate::scheduler::{...}` with `DecodeWindow, MIXED_FIXED_US, MIXED_GAP, MixedBudget`.
   - Added `COLD_PREFILL = 409_600`, `SHORT_PREFILL = 1_024`, and `ActiveSeq::{progress_at, window, tool_reserved}` while keeping `ActiveSeq::expanded_extra`.
   - Updated `StepTiming::MixedPrefill { tokens, adaptive }`, added `EmaState::observe_mixed`, and wired `call_engine_step` to subtract `MIXED_FIXED_US` once on adaptive steps.
   - Kept `admit_pending`'s `A16` rolling `verified_hasher` reuse and `LH-A15` `expanded_extra` / `last_pos` / `gen_start` math, initializing `progress_at`, `window`, and `tool_reserved`.
   - Rebased `choose_prefill`, `oldest_cold`, and `adaptive_chunk` onto Candidate C v1. Because `oldest_cold` and `choose_prefill` inspect uncached fresh rows (`seq.total`), a resumed multimodal parked-session tool return with 33 fresh rows (409,294 logical prefix + 273 expanded extra + 33 suffix) is never misclassified as a giant cold prefill and preempts cold work ahead of longer prefills once the cold job completes its first chunk.
   - In `run_mixed_batch`, kept `LH-A15`'s `prefix_tokens.checked_add(active[chosen].expanded_extra).and_then(|base| base.checked_add(offset))` position calculation, `HM_STEP_FLAG_FIRST_PREFILL` / `total_prompt_tokens` guards for resumed and multimodal slots, and `wide = false` in `seed_drafts_for(&active[seq_index], n_decode, false)`.
   - In `run_prefill_batch`, passed `None` as the 4th argument to `Self::choose_prefill` and kept all `LH-A15` expanded-position accounting unchanged.
   - Added `expanded_extra: 0` to `A23`'s `adaptive_seq` test helper, included all 4 `ffi::tests::adaptive_*` tests, and added `ffi::tests::multimodal_parked_return_preempts_409600_cold_in_mixed_batch`.

3. **Unchanged files and preserved invariants:**
   - Only `control-plane/src/ffi.rs` and `control-plane/src/scheduler.rs` differ vs Candidate C v1; all 31 other overlay files (including all C++/HIP/RDMA files and `A19` backoff changes) are byte-identical to Candidate C v1.
   - Verified byte-identical vs Candidate C v1: `run_decode_batch`, `capture_parked_multimodal`, `parked_matches`, and `pop_matching`.
   - Verified present in Candidate C v2: `QueueControl::DiscardSession { key }`, `verified_hasher.unwrap_or_else(|| SessionHasher::new(request.scope_hash));`, `.checked_add(active[chosen].expanded_extra)` in both `run_mixed_batch` and `run_prefill_batch`, and `wide = false` on mixed steps.

## Combined Test Added

`ffi::tests::multimodal_parked_return_preempts_409600_cold_in_mixed_batch` exercises the real `EngineWorker::admit_pending` and `EngineWorker::run_mixed_batch` seams with:
- A 409,600-token cold text request (`seq_id = 1`, `prefill_chunk = 512`),
- A 2,000-token mid-sized text request (`seq_id = 2`) so plain round-robin cursor order would pick `mid` over the resumed session if `A23` short-prefill priority broke,
- A resumed multimodal parked-session tool return (`seq_id = 77`, 409,294 logical prefix + 1 image with `expanded_extra = 273` -> `history_end = 409_567` + 33 text-only suffix tokens `8000..8033`, `gen_start = 409_600`),
- Two greedy active decoders (`seq_id = 200, 201`) sharing an 8-token suffix anchor with 32 continuation tokens in `SuffixSpeculator`.

Verified across 3 mixed steps:
- `admit_pending` resumes `seq_id = 77` with `prefix_tokens = 409_294`, `expanded_extra = 273`, `total = 33`, `gen_start = 409_600`, no orphan cancels, and rolling `SessionHasher` matching `session_state_hash(mm_scope, &t2)`.
- Step 1 grants the cold job its initial chunk (`pos = 0`, `token_count = 50`, `flags = HM_STEP_FLAG_FIRST_PREFILL`, `total_prompt_tokens = 409_600`), and `seed_drafts` emits `(200, 8, HM_DRAFT_SOURCE_SUFFIX)` and `(201, 8, HM_DRAFT_SOURCE_SUFFIX)` (proving `wide = false`).
- Step 2 preempts both the 409,600 cold and 2,000 mid requests with `seq_id = 77` at `pos = 409_567`, `token_count = 33`, `flags = HM_STEP_FLAG_LAST_CHUNK | HM_STEP_FLAG_EMIT` (no `FIRST_PREFILL`), `total_prompt_tokens = 0`, exact suffix tokens `8000..8033`, updating `last_pos = 409_600`, extending `session_hasher.len()` to `t2.len() + 1`, and clearing `active[0].tool_reserved` while keeping cold live.
- Step 3 resumes cold at `pos = 50` with `token_count` in `16..=49` (reflecting the 3rd decoder joining the cohort after `seq_id = 77` finished prefill) and `flags = 0`.

Mutation checks on the combined test (temporarily mutated in the temp repo and restored byte-identically before final verification):
- Dropping `expanded_extra` in `run_mixed_batch`: **CAUGHT** (`pos: 409294` vs expected `409567`).
- Setting `prioritize_short = false` in `choose_prefill`: **CAUGHT** (failed `active[2].prefill_done` assertion on Step 2).
- Flipping `wide` from `false` to `true` in `run_mixed_batch`: **CAUGHT** (`[(200, 31, 1), (201, 31, 1)]` vs expected `[(200, 8, 1), (201, 8, 1)]`).

## Host Verification Results (Pinned to CPU 8)

Toolchain: `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)`.
Every command ran under `nice -n 19 ionice -c 3 taskset -c 8` inside a temp extract (deleted before exit).

- `cargo fmt --check`: exit 0.
- `cargo clippy --offline --all-targets -- -D warnings`: exit 0, 0 warnings (`Finished dev profile in 1.29s`).
- `cargo test --offline --lib`: exit 0, `test result: ok. 105 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 11.32s`.
  - Target tests verified passing:
    - `ffi::tests::adaptive_bypasses_pure_batches_and_preserves_yoco_and_cursor ... ok`
    - `ffi::tests::adaptive_full_cold_trace_protects_every_expiry ... ok`
    - `ffi::tests::adaptive_mixed_arrivals_keep_cold_live ... ok`
    - `ffi::tests::adaptive_short_return_preempts_cold_but_cancellation_removes_it ... ok`
    - `ffi::tests::concurrent_suffix_widths ... ok`
    - `ffi::tests::multimodal_parked_return_preempts_409600_cold_in_mixed_batch ... ok`
    - `ffi::tests::multimodal_parked_session_reuse_409600_and_invariants ... ok`
    - `ffi::tests::parked_resume_fallbacks_hash_fresh_without_state_leak ... ok`
    - `ffi::tests::parked_resume_reuses_rolling_session_hash_across_boundaries ... ok`
    - `scheduler::tests::adaptive_deadlines_include_ties_and_future_replacements ... ok`
    - `scheduler::tests::adaptive_detects_late_replacement_even_after_a_burst ... ok`
    - `scheduler::tests::adaptive_grant_obeys_slowest_stream_and_cold_deadline ... ok`
    - `scheduler::tests::adaptive_history_resets_after_a_pure_step_and_rejects_overflow ... ok`

### Zero-Fuzz Patch Roundtrips and Byte-Identical Trees

- `git diff --check cand-c-v1..cand-c-v2` and `git diff --check b8..cand-c-v2`: exit 0.
- Fresh `b8 + cand-c-v1` with `cand_c_v2_delta_vs_cand_c_v1.patch` (`git apply --check -C3 --whitespace=error` forward, apply, and `--check -R -C3 --whitespace=error`): `DELTA_FWD_REV_C3=OK`.
- Fresh `b8` with `cand_c_v2_overlay_vs_b8.patch` (`git apply --check -C3 --whitespace=error` forward, apply, and `--check -R -C3 --whitespace=error`): `OVERLAY_FWD_REV_C3=OK`.
- `diff -ruN --exclude=.git` between `(b8 + cand-c-v1 + delta)`, `(b8 + overlay)`, and the tested temp commit: `PATCH_TREES_BYTE_IDENTICAL=OK`.

## Red-Flag, Litter, and Privacy Scans

- `perf_redflag_scan.py --files work/cand-c-v2/cand_c_v2_delta_vs_cand_c_v1.patch`: 0 HIGH, 2 CHECK:
  - `LOCK` (`patch:745`, `let speculator = Arc::new(Mutex::new(spec));`): **Justified** (unit-test fixture setup only, never on a production hot path).
  - `LOCK` (`patch:1163`, `kv_bytes: Mutex::new(None),`): **False positive** (pre-existing context line inside `AdmissionLease::new`).
- `ml_redflag_scan.py --files work/cand-c-v2/cand_c_v2_delta_vs_cand_c_v1.patch`: 0 HIGH, 4 CHECK:
  - `SEED` (`patch:331,829,857,893`, `seed: None,`): **Justified** (unit-test request fixtures only; no inference or sampling ran).
- `find_litter.py --base cand-c-v1` (inside temp repo): `Total candidates: 0.`
- Regex scan across added lines of both patches (and this report) for local home paths, em-dashes, en-dashes, private IPs, cluster hostnames, owner handles, and secret prefixes: `0 hits`.

## Observations and Pending Gates

- **Follow-up edge case (kept identical to `A23`):** On a resumed turn, `admit_pending` replaces `job.lease` with `parked.lease.clone()`, so `ActiveSeq::progress_at` reads Turn 1's `admitted_at` if a resumed turn ever appends `>= 409,600` fresh uncached tokens (`seq.total >= COLD_PREFILL`). Normal parked tool returns (`total = 33 < COLD_PREFILL`) never trigger `oldest_cold`, so this does not affect `LH-A15` `409,600 -> 33` resumes. Consider resetting `progress_at` to `Instant::now()` when `resumed` in a future revision if multi-turn 400K-fresh appends are expected.
- **Pending qualification and `qualify-kernels.sh`:** No file matching `*qualify*` exists in `b8` (`db0143abed1c91c5c69f984f0cd69f7df934949d`). `hipcc` is prohibited here, so cross-building the runtime/kernels, running `ctest` (including `test_runtime`), and running ISA audits (wave32, 0 spills, 0 dynamic stack, 0 FP64) remain pending on a dev/build machine.
- **Pending `revocation_purge_contract` integration test:** Not executed offline.
- **Pending review:** Independent review by independent reviews must approve Candidate C v2 before any cluster push or A/B deployment.
- **Pending live 4D silicon A/B gate:** TTFT (cold, warm-prefix, queued), decode tok/s (solo, concurrent aggregate, slowest-stream floor, ITL p99), cold prefill tok/s, and exact greedy plus `temp > 0` sampled parity remain unmeasured here. This patch stack has no deployment approval yet.
