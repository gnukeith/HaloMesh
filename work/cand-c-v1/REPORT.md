# Combined DeepSeek V4.1 Candidate C v1 Report

Assembles `cand-b-v2` (Candidate A v2 + `LH-DEC8` DSpine2 hybrid fusion + `LH-A06` hardening), `LH-DEC9` (`A16` rolling session hash reuse + `A19` suffix backoff), and `LH-A15` (multimodal parked-session tool-return reuse `409,600 -> 33` rows) into one conflict-free, host-verified patch stack on base commit `db0143abed1c91c5c69f984f0cd69f7df934949d` (`b8`).

No `ssh`, `scp`, `hipcc`, GPU devices, model weights, cluster nodes, or `hw-runs/` paths were accessed. No tracked repository files or global configs were modified.

## Deliverables and SHA-256 Digests

| Artifact | Lines | SHA-256 |
|---|---:|---|
| `cand_c_v1_delta_vs_cand_b_v2.patch` | 3,905 | `14c05c079a0bd187fd01b9b6e2adb9a561a7ef39551f2732aa4c7d7157a4b308` |
| `cand_c_v1_overlay_vs_b8.patch` | 18,218 | `310321bef1b7cee58005ea3235e7125022eabbaedbe4e6f94321dd746b19dd9c` |

Pinned read-only inputs verified in-session:

| Input | Commit / SHA-256 |
|---|---|
| Base commit (`b8`) | `db0143abed1c91c5c69f984f0cd69f7df934949d` |
| `cand_a_v2_overlay_vs_b8.patch` | `3fd287f12ba95630f7809ae304c1d7761888a71e80c0b2bbe0285eef551508ac` |
| `cand_b_v2_delta_vs_cand_a_v2.patch` | `215da6ffde33d94ae3089cd7b033f1c9c0b8e464fbc98ad02707b09c17218f9a` |
| `cand_b_v2_overlay_vs_b8.patch` | `77af797a0a10d1e296024532beb7757848a056bee5fe087bc592a7f59bfc9295` |
| `a16_a19_delta_vs_cand_a_v2.patch` | `aae0d056b65597db48fc6c82d19df91df1e1673b6e9e4cfe93173e1c95e81436` |
| `a15_reuse_delta_vs_cand_a_v2.patch` | `7c28f429c45d65b681835861d32db6236c4ffcc495743cb376474d6cd2633f35` |

## Diff Stats

Delta vs `cand-b-v2` (`cand_c_v1_delta_vs_cand_b_v2.patch`):

```text
 control-plane/src/ffi.rs                   | 2821 ++++++++++++++++++++++++++++
 control-plane/src/http.rs                  |   61 -
 control-plane/src/scheduler.rs             |    4 
 kernels/runtime/include/halomesh_runtime.h |   35 
 kernels/runtime/runtime.map                |    1 
 kernels/runtime/src/dspine2.cpp            |    6 
 kernels/runtime/src/engine.cpp             |   72 +
 kernels/runtime/src/runtime_internal.hpp   |   19 
 kernels/runtime/src/spec.cpp               |    9 
 kernels/runtime/src/vision.cpp             |   34 
 kernels/runtime/tests/test_runtime.cpp     |  200 ++
 11 files changed, 3199 insertions(+), 63 deletions(-)
```

Full overlay vs `b8` (`cand_c_v1_overlay_vs_b8.patch`):

```text
 33 files changed, 13999 insertions(+), 984 deletions(-)
```

## Composition and Conflict Resolution Log

Applied on `b8 + cand_b_v2_overlay_vs_b8.patch` following `LH-DEC10` composition order and semantics (omitting `A23`/`A04` and `A09`/`LD-DEC7`, which have no patches in this Candidate C v1 assembly).

1. **`A16` + `LH-A15` in `control-plane/src/ffi.rs`:**
   - Removed the unused production `session_state_hash` import at line 25 (kept in `session.rs` and tests).
   - Changed `EngineWorker::parked_matches` from returning `bool` to returning `Option<SessionHasher>` so both text-only and multimodal parked-session resumes hash the logical prefix (for example `409,472` tokens) once via `SessionHasher`, verify `hasher.hash() == parked.state_hash`, and pass `Some(hasher)` back to `admit_pending` only when every safety invariant succeeds.
   - Simplified two `let...else { return None; }` checks in `parked_matches` to `?` to satisfy `clippy::question_mark` under `-D warnings`.
   - Kept every `LH-A15` fail-closed invariant intact: non-zero matching `scope_hash`, `owner_key_id`, `armor_enabled`, strict logical extension (`0 < prefix_len < input_tokens.len()`), text-only suffix (zero `IMAGE_TOKEN_ID` past `prefix_len`), ordered placeholder positions, `byte_len`, BLAKE3 + SHA-256 + `meta_digest` checks, `sum_expanded_extra == parked.expanded_extra`, `prefix_len + sum_extra == parked.history_end`, `HM_CONTEXT_MAX` / `u32` bounds, live `hm_engine_get_parked_state` verification (`processed + 1 == history_end`, `emitted`, `last_token_id`, `next_image == image_count`, no prefix/YOCO flags, exact per-image `scope_hash`/`image_index`/`n_llm_h`/`n_llm_w`/`policy`/`vision_key`), `QueueControl::DiscardSession` + `pop_matching` guard, and `write_volatile` scrubbing on `Drop`.
   - Scoped `let mut verified_hasher: Option<SessionHasher> = None;` inside the per-job loop in `admit_pending`, cloning `parked.lease` before `drop(parked)` and extending only `&request.input_tokens[hasher.len() as usize..]`.
   - Integrated both `A16` Rust unit tests (`parked_resume_reuses_rolling_session_hash_across_boundaries` and `parked_resume_fallbacks_hash_fresh_without_state_leak`) adapted to `A15`'s `ParkedSeq` and `WorkerConfig`: updated `prefix_len == 0` to verify `LH-A15`'s fail-closed rejection and cold fallback, and added a `409,472` logical prefix + `128` suffix multimodal `admit_pending` sub-test (`16x16` image, `E = 273`, `history_end = 409,745`) confirming `session_hasher.len() == 409_600` (logical length) and byte-identical BLAKE3 output.

2. **`A19` + `cand-b-v2` across `runtime_internal.hpp`, `spec.cpp`, `dspine2.cpp`, and `test_runtime.cpp`:**
   - The C++ hunks of `a16_a19_delta_vs_cand_a_v2.patch` applied cleanly onto `cand-b-v2 + a15` with zero textual conflict, covering pure `ngram_draft` via `SeqState::draft_cap` (`probe_due ? 1u : 0u` when `suffix_hit && backed_off()`) and clearing `pending_q_deterministic`/`suffix_hit` when `pending_draft_count == 0` in `plan_drafts`.
   - Semantic gap closed in `kernels/runtime/src/dspine2.cpp` (`dspine2_hybrid_suffix_extend`): gated `max_ext` with `(e.adaptive && seq.backed_off()) ? 0u : ...` so `ngram_draft_extended` cannot pile up to 14 wrong suffix tokens onto a backed-off recovery probe (while preserving non-backed-off editing bursts up to `kDspine2HybridMaxDrafts = 15` and keeping `seq.backed_off()` deterministic across all 3 ranks).
   - Defense-in-depth added in `kernels/runtime/src/spec.cpp` (`resolve_drafts`): changed `max_allowed` to `(e.w.dspine2 && !(e.adaptive && s.backed_off())) ? (slot_max_tokens > 1u ? slot_max_tokens - 1u : 0u) : quotas[i].granted` so any over-extended proposal on a backed-off slot fails closed with `HM_ENGINE_E_PROTOCOL`.
   - Extended `test_suffix_backoff_a19()` in `kernels/runtime/tests/test_runtime.cpp` with Item 7 verifying: (7a) non-backed-off `dspine2_hybrid_suffix_extend` grows `k_ds = 4` to `15` drafts; (7b) backed-off probe step (`k_ds = 1`, history containing a matching 4-token anchor `6..10`) stays at `1` draft; (7c) `resolve_drafts` rejects over-extension on a backed-off slot with `HM_ENGINE_E_PROTOCOL` and accepts the 1-draft probe; (7d) accepting the probe clears backoff and restores both `resolve_drafts` growth to `16` rows and `dspine2_hybrid_suffix_extend` growth to `15` drafts.

3. **Zero textual conflicts on remaining files:**
   - `a15_reuse_delta_vs_cand_a_v2.patch` applied cleanly onto `cand-b-v2` across `control-plane/src/{http.rs,scheduler.rs}`, `kernels/runtime/include/halomesh_runtime.h`, `kernels/runtime/runtime.map`, `kernels/runtime/src/{engine.cpp,runtime_internal.hpp,vision.cpp}`.

## Preserved `cand-b-v2` + `cand-a-v2` + `LH-A15` Invariants

Verified directly against the assembled tree:

- `eng_hist_rollback` reads `plan.rows[run.row0 + r]` into stack arrays (`forward.cpp:2810`).
- `k_signal_seq` unconditionally mirrors `err` (including `0`) to `device_error_mirror` (`runtime_ops.hip:891-896`).
- `wipe_seq_state` scrubs `s.suffix_stats` (`engine.cpp:148`), and `s->suffix_stats.observe` stays guarded by `!emitted_tokens.empty()` (`forward.cpp:2827`).
- `kDecodeMetaOff = 8192u` with compile-time `static_assert`s (`runtime_internal.hpp:115-120`, reused at `forward.cpp:2445,2452`).
- Balanced `index_queries` chunking via `index_chunk_step` (`runtime_internal.hpp:282`, `forward.cpp:608`).
- Single `3,080,192`-byte page-aligned coherent DSpine2 staging slab (`kDspine2HostStageBytes`, `dspine2.cpp:917-937`).
- Additive optional ABI `hm_engine_get_parked_state` exported in `halomesh_runtime.h:163`, `runtime.map:10`, `engine.cpp:2584`, loaded optionally in `ffi.rs:5011`.
- Both `test_cand_a_v2_regressions()` and `test_suffix_backoff_a19()` invoked in `test_runtime.cpp::main()`.

## Host Verification Results (Pinned to CPU 7)

All builds and tests ran under `nice -n 19 ionice -c 3 taskset -c 7` in a clean temp extract (removed before exit). Non-ASan C++ binaries ran under `ulimit -v 1048576`.

### Rust (`cargo 1.100.0`, `rustc 1.100.0`)
- `cargo fmt --check`: exit 0 (`FMT_OK`).
- `cargo clippy --offline --all-targets -- -D warnings`: exit 0, 0 warnings (`CLIPPY_OK`).
- `cargo test --offline --lib`: exit 0, `test result: ok. 96 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.45s`.
  - Confirmed target tests passed:
    - `ffi::tests::concurrent_suffix_widths ... ok`
    - `ffi::tests::multimodal_parked_session_reuse_409600_and_invariants ... ok`
    - `ffi::tests::parked_resume_fallbacks_hash_fresh_without_state_leak ... ok`
    - `ffi::tests::parked_resume_reuses_rolling_session_hash_across_boundaries ... ok`

### C / C++ (`gcc 16.2.1`, `g++ 16.2.1`, `clang++ 23.1.8`)
- `gcc -std=c11 -Wall -Wextra -Werror -fsyntax-only` and `g++ -std=c++20 -Wall -Wextra -Werror -fsyntax-only` on `kernels/runtime/include/halomesh_runtime.h`: `HEADER_OK`.
- `-std=c++20 -O2 -DNDEBUG -D__HIP_PLATFORM_AMD__ -DHM_TIER1_EAGER_FUSIONS=1 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsyntax-only` with a temporary `<hip/hip_runtime.h>` host shim on all 7 runtime `.cpp` files (`engine.cpp`, `forward.cpp`, `spec.cpp`, `dspine2.cpp`, `vision.cpp`, `prefix.cpp`, `math.cpp`):
  - `g++ 16.2.1`: 7/7 `GCC_OK` (0 warnings).
  - `clang++ 23.1.8`: 7/7 `CLANG_OK` (0 warnings).
- Standalone `test_cand_b_v2_host.cpp` (`g++ 16.2.1`): `SLAB_BYTES=3080192`, `CHUNK_SAVINGS 524K_L20_64=23->2 524K_L20_72=23->2 524K_L20_128=24->3 524K_cr2_128=69->6`, `ARG_HOST_BYTES=65536 META_OFF=8192 ATTN_END=65536 MAX_END=122880`, `TEST_SIGNAL_MIRROR PASS`, `SUMMARY checks=28872 fails=0`.
- Standalone `test_a19_backoff_host.cpp` (`g++ 16.2.1`): `a19_total_drafts=49 post_backoff_drafts=1`, `test_a19_backoff_host: all checks passed`.
- Verbatim live driver extracted from the assembled `runtime_internal.hpp`, `dspine2.cpp`, `spec.cpp`, `math.cpp`, `index.hip`, `selection.hpp`, and `test_runtime.cpp` (`test_cand_a_v2_regressions()` + `test_suffix_backoff_a19()` including Item 7a-7d):
  - `g++ 16.2.1` (`-O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`): `LIVE_VERBATIM_TESTS_OK`.
  - `clang++ 23.1.8` (`-O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`): `LIVE_VERBATIM_TESTS_OK`.
  - `clang++ 23.1.8` ASan/UBSan (`-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`, `detect_leaks=1`): `LIVE_VERBATIM_TESTS_OK`.
- Mutation checks on Item 7:
  - Removing `!(e.adaptive && seq.backed_off())` in `dspine2_hybrid_suffix_extend`: failed `hs.pending_draft_count == 1u` (`MUT_HYBRID_CAUGHT=OK`).
  - Removing `!(e.adaptive && s.backed_off())` in `resolve_drafts`: failed `resolve_drafts(he, bad_plan, *bad_extend) == HM_ENGINE_E_PROTOCOL` (`MUT_RESOLVE_CAUGHT=OK`).

### Zero-Fuzz Patch Roundtrip and Tree Equality
- Fresh `b8 + cand-b-v2` with `cand_c_v1_delta_vs_cand_b_v2.patch` (`git apply --check -C3 --whitespace=error` forward + reverse `-R`): `DELTA_FWD_REV_C3=OK`.
- Fresh `b8` with `cand_c_v1_overlay_vs_b8.patch` (`git apply --check -C3 --whitespace=error` forward + reverse `-R`): `OVERLAY_FWD_REV_C3=OK`.
- `diff -ruN --exclude=.git` between `(b8 + cand-b-v2 + delta)` and `(b8 + overlay)`: `PATCH_TREES_BYTE_IDENTICAL=OK`.

## Red-Flag, Litter, and Privacy Scans

- `perf_redflag_scan.py --files work/cand-c-v1/cand_c_v1_delta_vs_cand_b_v2.patch`: 9 hits (2 HIGH, 7 CHECK):
  - `SLEEP_OR_SPIN` (`patch:1830`, `std::thread::sleep(Duration::from_millis(40))`): **Justified** (TTL-expiry unit test waiting past a 20 ms `Instant::now()` TTL in `ffi::tests`).
  - `CACHED_RESULT` (`patch:3225`, `let cached_tokens = if live_prefix_cache {`): **False positive** (pre-existing context line in `control-plane/src/http.rs`).
  - `LOCK` (`patch:139`, `let mut state = self.lock();`): **False positive** (pre-existing context line in `JobQueue::pop_matching`).
  - `LOCK` (`patch:2225,2256,2336,2355`): **Justified** (test-only `Condvar` handshake in `MixedMock` for deterministic mixed-batch verification).
  - `LOCK` (`patch:3477`, `std::lock_guard<std::mutex> lk(eng->step_mu);`): **Justified** (inside `hm_engine_get_parked_state`, called only at multimodal park/resume boundaries, never in the decode hot path).
  - `LOGGING_IN_PATH` (`patch:3903`, `std::printf("runtime_tests: all checks passed\n");`): **False positive** (pre-existing context line in `test_runtime.cpp::main`).
- `ml_redflag_scan.py --files work/cand-c-v1/cand_c_v1_delta_vs_cand_b_v2.patch`: 6 CHECK hits (`seed: None` at lines `1375,2313,2465,2546,2723,2846`): **Justified** (test request fixtures only).
- `find_litter.py --base cand-b-v2` (inside temp workspace): `Total candidates: 0.`
- Regex scan across added lines of both patches and this report for `/home/<user>/` paths, em-dashes, en-dashes, private IPs, cluster hostnames, owner handles, and secret prefixes: `0 hits`.

## Not Verified Here / Pending Gates

1. **Cross-build and kernel qualification (`gfx1151`):** `hipcc` is prohibited in this task. Note that `LH-DEC10` verified no file literally named `qualify-kernels.sh` exists in the base checkout (the closest scripts present are `probes/qualify.sh`, `validation/qualify-rust.sh`, `hardware-29/qualify-host.sh`, `research128/release/qualify.py`, and `kernels/tests/audit_isa.py`). A dev/build machine must run the `gfx1151` cross-build, full `ctest` (including `test_runtime` with `test_cand_a_v2_regressions()` and `test_suffix_backoff_a19()`), and `audit_isa.py` (wave32, 0 spills, 0 dynamic stack, 0 FP64).
2. **`revocation_purge_contract` integration test:** not executed offline (requires `HALOMESH_TOKENIZER_PATH`, intentionally untouched).
3. **Independent Stage 4 review:** independent reviews must review `cand_c_v1_delta_vs_cand_b_v2.patch` (plus underlying `cand-b-v2` / `cand-a-v2` hunks in `cand_c_v1_overlay_vs_b8.patch` if not already signed off) before any cluster push.
4. **Live 4D silicon A/B gate:** TTFT (cold, warm-prefix, queued), decode tok/s (solo, concurrent aggregate, slowest-stream floor, ITL p99), cold prefill tok/s, and exact greedy + `temp > 0` sampled parity remain pending after steps 1 and 3.
