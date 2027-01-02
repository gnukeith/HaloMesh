# Stage 4 Pre-Deploy Review Report: `spellbreak-c-v1` (Reviewer A, an independent reviewer)

- **Task ID:** `LN-REV-SPELLBREAK-C1`
- **Role:** Independent Stage 4 Pre-Deploy Reviewer (Reviewer A, an independent reviewer)
- **Target Build:** Track 2 `spellbreak-c-v1` (`LH-DEC24`: `spellbreak-a30b` + `index_513` + `A31` `HALOMESH_DIST_INDEX` + `A22` `HALOMESH_MULTIRUN_FFN_GRAPHS` + `A23`/`LH-A15`/`cand-c-v3c` + opt-in `A36` `HALOMESH_GROUPED_BM128` kept OFF)
- **Base Commit:** `HaloMesh-dfly2-fast` @ `fb57e40b4e04c64790212a190717879d1accedd8`
- **Review Independence:** Reviewed exclusively from the clean base commit, patch diffs, reconstructed source tree, and locked cross-built binaries. Did not read the author's `lab/spellbreak-c-v1/REPORT.md`.

---

## 1. Verdicts

| Gate | Verdict | Scope & Mandatory Conditions |
|---|---|---|
| **(a) Isolated `--v16b-check` on `framework-3`** | **APPROVE** | Run with **`HALOMESH_GROUPED_BM128=0`** (default OFF). Exercises `halomesh_kernel_bench` / `libhalomesh_kernels.so` / `libhalomesh_runtime.so` (all zero `/home/` strings, zero spills/scratch/FP64, exact `index_513` verified). |
| **(b) Drained 3-node Spellbreak A/B benchmarking** | **APPROVE** | Run ONLY on the private drained 3-node cluster with **`HALOMESH_GROUPED_BM128=0`** (default OFF), sweeping `HALOMESH_DIST_INDEX={0,1}` and `HALOMESH_MULTIRUN_FFN_GRAPHS={0,1}` homogeneously across all 3 ranks. Preserve live `.prev` binary snapshots before swapping. Before any public binary release or permanent merge, resolve Findings **F1** (Cargo registry `/home/` strings in the unstripped Rust binary) and **F2** (delete regressed `A36` `bm128` kernels). |

**Bottom line:** Under `HALOMESH_GROUPED_BM128=0`, there are **zero Critical or High correctness, lossless-parity, concurrency, or security blockers**. Every pinned artifact hash matched start-to-end, both patch reconstruction paths produced byte-identical trees matching `sources.sha256`, the independent `gfx1151` ISA audit passed cleanly with zero spills/scratch/FP64, all required offline Rust tests (`159/159`, plus `12/12` extra contract tests with a synthetic tokenizer fixture) and C++ host tests (`g++ -O2` and `clang++` UBSan) passed on CPU 1, and all `dfly2` / `spellbreak-a30b` / `LN-REV-CANDC3B` invariants are intact.

---

## 2. Plain-Language Summary of What Changed

Relative to `fb57e40b` (37 files, +18,125 / -1,210 lines) and relative to approved `spellbreak-a30b` (35 files, +17,694 / -1,163 lines), `spellbreak-c-v1` bundles five components onto the clean `dfly2` Spellbreak base:

1. **`index_513` shortlist kernel (`kernels/hip/index.hip`):** Adds a 2-pass radix-shortlist selection kernel (`index_513_shortlist_kernel`) for `HM_TOP_TOKENS = 512` that narrows large long-context index scans (`n > 131,072` or `n > 40,960` with `m >= 2`) to the 513 blocks guaranteed to hold the exact top 512 tokens, falling back to full dense scan on nonfinite inputs.
2. **`A31` Distributed Index (`kernels/runtime/src/dist_index.hpp`, `forward.cpp`, `collectives.cpp`):** Opt-in (`HALOMESH_DIST_INDEX=0` default) 3-way row split for dense index layers (2, 8, 14, 20) at `n_groups >= 32,768`, with all-rank page validation, sticky `device_error` checking, RDMA allgather framing, and full frame validation.
3. **`A22` Multi-Run FFN Graphs (`kernels/runtime/src/multirun_ffn_graph.hpp`, `forward.cpp`, `engine.cpp`):** Opt-in (`HALOMESH_MULTIRUN_FFN_GRAPHS=0` default) HIP graph caching for pure multi-run decode FFN stages (`runs in {2, 4, 8}`, `rows < 65`), gated by strict batch/layer checks, a post-fence warm state, TX pointer matching, and immediate disable/invalidation on `purge_rank`.
4. **`A23` / `LH-A15` / `cand-c-v3c` Control Plane & Runtime Security/Scheduler Hardening:** Adds versioned two-phase strict-revoke RDMA scrubbing (`kCmdRevoke`, `hm_engine_revoke_scope`), multimodal parked-session verification (`hm_engine_get_parked_state`), bounded teardown without GPU wedges, `SessionDiscardGuard`, `DecodeWindow`, and `can_fit_minimum` adaptive mixed-prefill scheduling.
5. **`A36` `HALOMESH_GROUPED_BM128` (`kernels/hip/grouped.hpp`, `kernels/hip/linear.hip`):** Opt-in (`HALOMESH_GROUPED_BM128=0` default) BM128 grouped GEMM path that already regressed occupancy on Wave 4 silicon and must remain OFF during testing and be deleted in cleanup.

---

## 3. Artifact Integrity, Permissions & Patch Reconstruction

### Start == End == Pinned SHA-256 & Permissions

Every pinned artifact was hashed before and after all review checks (all binary inspection ran on temporary `/tmp/rev-sbc1/` copies that were deleted afterward). All 7 hashes matched verbatim and all locked directories/binaries remained mode `0555`:

| Artifact | Mode | Start == End == Pinned SHA-256 | Match |
|---|---|---|---|
| `spellbreak_a30b_overlay_vs_fb57e40b.patch` | read-only | `c01e67ad25c4949e754dba20942b20fa47b80afbfbfc3f9e108ce229ec330a6a` | PASS |
| `spellbreak_c_v1_delta_vs_a30b.patch` | read-only | `ff97e251793874f113fe4bd1738cefb29d9f4f7993ce88a206a8797fde5e925a` | PASS |
| `spellbreak_c_v1_overlay_vs_fb57e40b.patch` | read-only | `2f7ccf4d32db6bdcd77ec1469e969a55a1fc0f0cb7951b43707a81ac20d16655` | PASS |
| `libhalomesh_runtime.so` (`build-runtime/` `0555`) | `0555` | `e1291e19b940674cd91c01c53d5ebf45161ef0d4b767aecc613c0e9433c4711c` | PASS |
| `libhalomesh_kernels.so` (`build-kernels/` `0555`) | `0555` | `4a2c4be003e0d2d405a5dbc13d4308cf32ec6fa878c3734354257b0981c29098` | PASS |
| `halomesh_kernel_bench` | `0555` | `828d4c67105e1b3393d03e5320615334d3086ac77217ad372c4d7f197c754372` | PASS |
| `halomesh-control-plane-spellbreak-c-v1` | `0555` | `cded23763fa629e1c3a98d0caca4baccdc0d24feca85a95c79b4faffc4b3c333` | PASS |

- `artifacts.sha256` (`sha256sum -c`) passed `OK` for all 5 entries (including `libhalomesh_kernels.a`: `511a69db1f278ec9923612eddcc831056b0f6cffdbddf98fb54fbc598d84372e`).
- `HaloMesh-dfly2-fast` HEAD remained `fb57e40b4e04c64790212a190717879d1accedd8` start-to-end.

### Clean Patch Reconstruction & `sources.sha256`

From `git archive fb57e40b4e04c64790212a190717879d1accedd8`:
- **Forward & reverse `git apply --check -C3 --whitespace=error`:** Passed cleanly on `spellbreak_c_v1_overlay_vs_fb57e40b.patch`, `spellbreak_a30b_overlay_vs_fb57e40b.patch`, and `spellbreak_c_v1_delta_vs_a30b.patch`.
- **Two-path equivalence (`diff -ruN`):** Zero byte diff between `(fb57e40b + overlay)` and `(fb57e40b + a30b + delta)`.
- **Cross-build source tree parity:** `diff -rq` against `spellbreak-c-v1-cross/src` showed only the expected `control-plane/target` build output directory; `sources.sha256` (all 456 files) passed `sha256sum -c` against both the freshly reconstructed tree and `spellbreak-c-v1-cross/src`.

---

## 4. Independent `gfx1151` ISA Audit & Build Flags

Executed independently on CPU 1 against `/tmp/rev-sbc1/bins/*` copies with ROCm `/usr/lib64/rocm/llvm/bin` on `PATH` (`python3 kernels/tests/audit_isa.py -v gfx1151 ...`):

| Binary | Wave32 Kernels | Code Objects | WMMA | `bpermute` | `bfi` | Spills | Scratch | FP64 | Exit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `libhalomesh_kernels.so` | **799** | 6 | 2,308 | 4,030 | 1,997 | **0** | **0** | **0** | 0 |
| `halomesh_kernel_bench` | **810** | 7 | 2,340 | 4,064 | 1,997 | **0** | **0** | **0** | 0 |
| `libhalomesh_runtime.so` | **921** | 7 | 2,392 | 4,371 | 2,069 | **0** | **0** | **0** | 0 |

- **`index_513_shortlist_kernel` (verified identical in all 3 binaries):** `27` VGPR, `51` SGPR, `44,120 B` LDS, `0` spills, `0` scratch, `0` FP64.
- **Release build flags verified (`build-kernels/CMakeCache.txt`, `build-runtime/CMakeCache.txt`, `rust-release.log`):**
  - `CMAKE_BUILD_TYPE=Release`, `CMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG`, `TARGET_GPU_ARCH=gfx1151`, `HALOMESH_TIER1_EAGER_FUSIONS=OFF`.
  - Rust binary built with `release` profile `[optimized]` (`opt-level = 3`, `panic = "unwind"`, `overflow-checks = false`, `debug-assertions = false`, matching Anneal receipt profile; `control-plane/core/` is untouched so receipts remain valid).

---

## 5. Deep Code, Math, Concurrency & ABI Audit

### Spellbreak (`dfly2`) & `spellbreak-a30b` Invariants
- **`kDflyRows = 6` and `shortlist = 4096` default:** Confirmed at `kernels/runtime/src/runtime_internal.hpp:69` and `runtime_internal.hpp:1295`.
- **`sharded_softmax_prob` exact float32 scaling:** Confirmed at `kernels/runtime/src/runtime_internal.hpp:1494-1501` (`const float scaled = logit * inv_t;`), matching `-ffp-contract=off` device kernels `k_logits_softmax_stats` / `k_logits_verify_stats` with nonfinite guards.
- **Zero `SuffixStats` / `suffix_stats` / `verify_drafts`:** Confirmed 0 occurrences across the entire reconstructed tree.
- **Zero `dspine2`-only runtime leakage:** Only 2 test-name/comment occurrences (`control-plane/src/scheduler.rs:1552`, `control-plane/src/ffi.rs:6651`), zero runtime logic references.
- **Default-OFF env knobs:**
  - `HALOMESH_GROUPED_BM128=0` (`kernels/hip/linear.hip:33-39`, returns `false` unless explicitly `"1"`).
  - `HALOMESH_DIST_INDEX=0` (`kernels/runtime/src/engine.cpp:995, 1006, 1031`, strict `0..1` parser).
  - `HALOMESH_MULTIRUN_FFN_GRAPHS=0` (`kernels/runtime/src/engine.cpp:995, 1010, 1033`, strict `0..1` parser).

### `index_513_shortlist_kernel` Mathematical & Exactness Audit (`kernels/hip/index.hip:614-876`)
- **Pigeonhole exactness for `HM_TOP_TOKENS = 512`:** For any row with `len > 512` and `blocks = ceil(len / 8)`, every token in the exact top 512 has score `>=` the 512th token score, so its block's maximum is `>=` the 512th largest block maximum. Hence all top-512 tokens must belong to either the pinned newest block `pin = (len - 1) / 8` or the top 512 remaining blocks (`<= 513` total blocks). Selecting the top 512 other blocks by exact 32-bit sortable IEEE-754 key (`radix_key`) with tie-breaking in ascending block index order, appending `pin`, sorting block IDs ascending, and running the exact candidate-block token scan produces bit-identical output to dense selection.
- **Nonfinite fail-closed path:** Any NaN/`+Inf` block maximum in `i != pin` sets `sh.bad = 1` in pass 1 (`index.hip:751`); any NaN/`+Inf` inside `pin` is detected in the candidate scan (`index.hip:777`). On `sh.bad != 0`, the kernel writes `bad_out[row] = 1` and the host launcher falls back to dense selection (`hm_select_tiled_with_maxima`), which rejects with `HM_NONFINITE`.
- **16-bit packing bound:** `wave_winners` packs `(wave << 11) | local_idx` with at most 8 waves (`blockDim.x = 256`, wave32) and `local_idx < 2048` (`8 * 2048 = 16,384 < 65,536`), so `uint16_t` cannot overflow.
- **WGP threshold preservation:** `spellbreak-a30b`'s streaming WGP threshold block is preserved at `index.hip:860-863` (see Nit **N2**).

### `A31` Distributed Index (`dist_index.hpp`, `forward.cpp:630-805`, `collectives.cpp:544-611`)
- `dist_idx::kMinGroups = 32768u` (`dist_index.hpp:26`), `kDecodeMinRows = 3u`, `kPrefillMinRows = 4u`, `per_rank_cap(false) = 1703`, `per_rank_cap(true) = 341`, matching `kGatherBytes = 10 MiB` (`static_assert`ed in `collectives.cpp:533-542`).
- Every rank validates local page tables for **all** rows (including non-owned rows) via `dist_idx::pages_valid_for_row` before compute.
- Sticky `device_error` is synced and mapped into wire status bits; `validate_chunk_frames` checks all 3 ranks' status words, strict ascending IDs, `UINT32_MAX` padding, and Layer-20 newest-block pin before copying peer rows.
- **`dual_prefill` concurrency check (`HALOMESH_PREFILL_PINGPONG=1` + `HALOMESH_DIST_INDEX=1`):** Verified safe. `workspace.cpp:153` initializes `kv_page_slot_count` on both `e` and `e.lane_b`; `init_lanes` (`engine.cpp:620-632`) gives `lane_b` its own `gather_buf`, `dist_idx_buf`, and `dist_index` flag; `topk_pos`/`cand_ids` row ranges are disjoint (`[0, parts.cut)` vs `[parts.cut, rows)`); `PipeTurns::submit` enforces deterministic alternating lockstep across all 3 ranks, and `post_host_gather` calls `drain_pipe(e)` before posting `RawGather`. Even an asymmetric `HM_NONFINITE` race aborts via `pipe.turns.cancel`, marks `fabric_fatal` on step error, and releases `wait_flag` without wedging the GPU.

### `A22` Multi-Run FFN Graphs (`multirun_ffn_graph.hpp`, `forward.cpp:1570-1895, 2030-2120`, `engine.cpp:1100, 2005-2035`)
- Strict admission (`check_mr_ffn_batch` + `check_mr_ffn_layer`) admits only pure multi-run decode (`runs in {2, 4, 8}`, `rows < 65`, `!cp`, `!pipe`, `!yoco`, `!dual`, `!ordered`, `!image`, `!spec_replay`, `replicated`, no prefix capture/attachment).
- Bounded table indexed by `(fabric_slot, layer)`. Cold execution records pending keys and transitions `Empty -> Warm` only after `drain_reduction` + `hipStreamSynchronize` + `check_device_error`. Capture/replay validates `slot.tx == res.exec->tx` (`HM_ENGINE_E_PROTOCOL` on mismatch).
- `purge_rank` disables admission immediately (`engine.cpp:1892`), fences streams, and calls `invalidate_after_fence` with incremented `mr_ffn_epoch`, keeping admission disabled on any error (`engine.cpp:2027`).

### Fabric Preflight, Readiness Signature, C ABI & `LN-REV-CANDC3B` Fixes
- **`fabric_preflight_mode` (`engine.cpp:1040-1044`) & `fabric_readiness_signature` (`engine.cpp:1046-1069`):** `engine_connect_fabric` exchanges `fabric_preflight_mode` (including `(7u << 16)` Stage-3 rev 7 `kCmdRevoke`, `bool(e.w.dfly)`, vision presence) before collectives and `fabric_readiness_signature` (including `kPlanMagic`, `kCmdPurge`, `kCmdRevoke`, `kRevokeVersion=3`, `e.dist_index`, `e.multirun_ffn_graphs`, `e.shortlist`, `e.grouped_min`, `e.hip_graphs`) at the startup barrier. Heterogeneous ranks fail closed with `HM_ENGINE_E_PROTOCOL`.
- **C ABI exports (`libhalomesh_runtime.so` <-> `runtime.map` <-> `control-plane/src/ffi.rs`):** `nm -D --defined-only` confirmed the exact 22 exported `hm_engine_*` symbols, including `hm_engine_revoke_scope` (required in `ffi.rs`) and `hm_engine_get_parked_state` (optional in `ffi.rs`). Struct layouts (`HmRuntimeParkedState` = 40 B, `HmRuntimeParkedImage` = 64 B) and `status_is_fatal` signedness (positive C codes `2, 4, 10` and negative mock codes `<= -4`) match verbatim.
- **`LN-REV-CANDC3B` Rust fixes verified intact:**
  1. `SessionDiscardGuard` (`http.rs:1260, 1530-1559`): disarmed only after `armor_gate` passes on non-stream path; sets `cancel` and calls `discard_parked_session` on drop. Streaming `SseState::fail` / `Drop` similarly cancels and discards unfinalized sessions.
  2. `DecodeWindow` (`scheduler.rs:658-750`, wired in `ffi.rs:3947, 4065, 4278`): 400-token rolling window and 250 ms gap, scaled by `decode_tok_per_step_x100`, refreshes `progress_at` on first mixed entry, resets after pure-decode gap via `begin_step`, records `step_tokens` on mixed steps.
  3. `can_fit_minimum` (`scheduler.rs:782-792`, checked at `ffi.rs:4089` and consistent with `window_tool_cap` in `grant` at `scheduler.rs:808-810`).

### `A36` `HALOMESH_GROUPED_BM128` Safety Under `=0`
- With `HALOMESH_GROUPED_BM128=0` (or unset), `grouped_bm128_enabled()` (`kernels/hip/linear.hip:33-39`) returns `false` and the baseline `grouped_schedule` / `grouped_project` path executes untouched. No `bm128` kernel is dispatched. (See Finding **F2** regarding cleanup and readiness-signature coverage if ever re-enabled.)

---

## 6. Security Audit & Coverage

**Audit Depth:** Standard pre-deploy audit covering all touched boundaries (HTTP front door, auth/revocation, FFI, multi-rank RDMA scrub, prefix/vision/session isolation, binary hygiene).

### Entry Point Enumeration & Coverage (9 of 9 HTTP Routes + FFI/RDMA Boundaries)

Enumerated by command (`grep -rnE "\.route\(" control-plane/src/http.rs`):

| Entry Point | Auth / Authz | Reviewed | Key Security Check |
|---|---|---:|---|
| `GET /health` | Unauthenticated liveness | Yes | Returns static `{"status":"ok"}`; zero state leakage. |
| `GET /ready` | Unauthenticated readiness | Yes | Reports boolean availability (`backend`, `armor`, `audio`); fails closed `503` if backend unavailable. |
| `GET /v1/models` | `authenticate` (Bearer key) | Yes | Rejects missing/revoked keys (`401`); returns configured `served_model`. |
| `POST /v1/chat/completions` | `authenticate` + `dispatch_gate` | Yes | Auth before body read; scoped `SessionKey` bound to authenticated `auth.user_id`; `SessionDiscardGuard` + streaming `SseState` discard sessions on cancel/error/Armor fail; Armor fail-closed on both JSON and SSE paths; multimodal parked state verified against runtime `scope_hash` + `vision_key` + BLAKE3/SHA-256 digests. |
| `POST /v1/audio/transcriptions` | `authenticate` before body/multipart parse | Yes | Strict multipart boundary/field/header bounds; fails closed `503` when audio worker unavailable. |
| `GET /admin/keys` | `require_admin` (`403` for non-admin) | Yes | Returns key metadata only (never raw keys). |
| `POST /admin/keys` | `require_admin` + commit-point `dispatch_gate` | Yes | Revalidates admin key at mutation commit; rejects `u32::MAX` user ID. |
| `DELETE /admin/keys/{id}` | `require_admin` + per-user `admin_user_lock` + `dispatch_gate` | Yes | Tombstones key first, holds `LocalPurgeHold`, runs canonical-scope `engine_user_purge` (`hm_engine_revoke_scope` two-phase RDMA scrub), fails `503` (keeping tombstone retryable) on any local/engine/worker failure; deletes row only after verified purge. |
| `POST /admin/keys/{id}/revoke` | `require_admin` + per-user `admin_user_lock` + `dispatch_gate` | Yes | Same fail-closed two-phase purge and fence invariant; never returns `200 OK` if local cache/coalescer or any rank scrub fails. |
| `GET /metrics` | `require_admin` | Yes | Admin-only Prometheus metrics. |
| C ABI / RDMA Control & Data | Mutual preflight + readiness signature + two-phase scrub | Yes | `hm_rdma_engine_scrub_begin` -> Round 1 -> `hm_rdma_engine_scrub_finish` -> Round 2 (`kCmdTimeoutNs = 5 s`) clears RDMA pools/scratch/inline parity; `purge_rank` fences GPU streams and wipes vision, prefix, host staging, snapshots, and `mr_ffn_graphs`. |

- **Tools run:** `ops/check_privacy.py --files` (all 37 touched files), `perf_redflag_scan.py`, `ml_redflag_scan.py`, `cargo clippy --offline --all-targets -- -D warnings`, `clang++ -fsanitize=undefined`, `ldd`, `nm -D`, `strings`, `audit_isa.py`.
- **Tools not run (and why):** `cargo audit` / `semgrep` / `gitleaks` (offline environment, no network / not installed in sandbox; manual + `ops/check_privacy.py` and full diff audit performed instead).
- **Checklist sections skipped:** Browser XSS/CSRF/CSP and SQL/ORM injection (not applicable; JSON/SSE API with file-backed `KeyStore` and no browser DOM or SQL database).

---

## 7. Offline Rust & C++ Test Results (Pinned to CPU 1)

All commands executed with `taskset -c 1` against the freshly reconstructed tree (`CARGO_TARGET_DIR=/tmp/rev-sbc1/cargo-target`, deleted after verification):

| Suite / Check | Command / Mode | Result |
|---|---|---|
| `cargo fmt --check` | `control-plane/Cargo.toml` | **PASS** |
| `cargo clippy --offline --all-targets -- -D warnings` | `control-plane/Cargo.toml` | **PASS** (0 warnings) |
| `cargo test --offline` (`control-plane/core`) | 4 unit tests | **PASS** (4/4) |
| `cargo test --offline --lib` | 114 unit tests | **PASS** (114/114) |
| `cargo test --offline --test cache_and_budget` | 12 integration tests | **PASS** (12/12) |
| `cargo test --offline --test security_and_keys` | 8 integration tests | **PASS** (8/8) |
| `cargo test --offline --test speculation_and_scheduler` | 17 integration tests | **PASS** (17/17) |
| `cargo test --offline --test verified_decisions` | 4 integration tests | **PASS** (4/4) |
| `revocation_purge_contract` *(extra, synthetic WordLevel `tok.json`)* | 11 integration tests | **PASS** (11/11) |
| `timeout_lease` *(extra, synthetic WordLevel `tok.json`)* | 1 integration test | **PASS** (1/1) |
| `test_spellbreak_c_v1_host.cpp` | `g++ -std=c++20 -O2 -Wall -Wextra -Werror` | **PASS** (`ALL spellbreak-c-v1 host checks PASSED`) |
| `test_spellbreak_c_v1_host.cpp` | `clang++ -std=c++20 -O1 -g -fsanitize=undefined -fno-sanitize-recover=all` | **PASS** (`ALL spellbreak-c-v1 host checks PASSED`) |
| `test_index_513.cpp` | `g++ -std=c++20 -O2 -Wall -Wextra -Werror` | **PASS** (`30 combos, 770 rows, 2310 mode checks, 60 nonfinite, 30 invalid`) |
| `test_index_513.cpp` | `clang++ -std=c++20 -O1 -g -fsanitize=undefined -fno-sanitize-recover=all` | **PASS** (`30 combos, 770 rows, 2310 mode checks, 60 nonfinite, 30 invalid`) |

*Note on remaining integration suites:* `http_gateway`, `template_and_parser`, `wire_contract`, `tokenizer_parity`, and `live_components` require `HALOMESH_TOKENIZER_PATH` pointing to the published model `tokenizer.json` (not present on this dev host), which matches why the Stage 4 offline checklist specifies the 6 tokenizer-independent suites above (all 159/159 passed).

---

## 8. Static Scans & Binary Hygiene

- **`ops/check_privacy.py --files` (all 37 overlay-touched source files):** **PASS (EXIT=0, 0 hits)**. Zero PII, secrets, private IPs, personal hostnames, or `/home/` paths in either `.patch` file or any of the 37 touched files.
- **`perf_redflag_scan.py` (overlay-added lines):** All 27 non-test `HIGH` hits inspected and dispositioned:
  - **Justified (24):** `collectives.cpp:218` (async RDMA worker overlap), `collectives.cpp:968,980,983` (`check_device_error` non-hot fallback; spin-sync uses `device_error_mirror`), `engine.cpp:236,339,446,449,486,1902,2017` and `prefix.cpp:585` (admin revoke/teardown fences), `forward.cpp:697,729,772` (`HALOMESH_DIST_INDEX=1` cross-rank index sync, default OFF), `forward.cpp:2106` (one-time cold warmup fence for `mr_ffn_graphs`), `snapshot.cpp:325,452,502,519,564,810` (async snapshot writer thread & purge drain).
  - **False positive (3):** `forward.cpp:1573` & `multirun_ffn_graph.hpp:100` (`bool verify = false;` field name), `runtime_internal.hpp:1494` (`-ffp-contract=off` comment).
- **`ml_redflag_scan.py` (overlay-added lines):** All 14 `HIGH` hits are test-only mocks (`StubState` in `ffi.rs:7987+`, `StubArmor` in `http.rs:3787+`); `NAN_MASK` hits in `linear.hip` and `runtime_internal.hpp` are fail-closed nonfinite rejections, not NaN swallowing.
- **`ldd` & `nm -D`:**
  - `libhalomesh_kernels.so`, `halomesh_kernel_bench`, `libhalomesh_runtime.so`: clean standard ROCm/RDMA/OpenSSL/glibc shared libraries; `libhalomesh_runtime.so` exports exactly the 22 `hm_engine_*` symbols in `runtime.map`.
  - `halomesh-control-plane-spellbreak-c-v1`: links only `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`.
- **`strings` hygiene scan:**
  - `libhalomesh_kernels.so`, `halomesh_kernel_bench`, `libhalomesh_runtime.so`: **0** `/home/` hits, **0** private IPs, **0** secrets/hostnames.
  - `halomesh-control-plane-spellbreak-c-v1`: **0** project `/home/` paths, **0** private IPs, **0** secrets/hostnames, but **345** `/home/<user>/.cargo/registry/src/index.crates.io-...` crate panic-location strings (see Finding **F1**).

---

## 9. Prioritized Findings

**Critical / High Findings (under `HALOMESH_GROUPED_BM128=0`):** None (0).

### Should Fix (Non-Blocking for Private Drained 3-Node A/B; Fix Before Production / Release)

1. **[F1 - Medium, Binary Hygiene] Unstripped Rust binary embeds 345 local Cargo-registry `/home/` panic paths (`control-plane/Cargo.toml:32-36`, binary `halomesh-control-plane-spellbreak-c-v1`)**
   - **Plain language:** Plain `cargo build --release` without `--remap-path-prefix` or symbol stripping bakes the build user's local `~/.cargo/registry/src/` path into panic metadata inside the compiled ELF binary. There are zero project paths, zero secrets, and zero IPs, and this matches the base `fb57e40b` `Cargo.toml` profile, so it does not affect private internal 3-node A/B benchmarking. However, it should not ship in any shared/public release binary.
   - **Evidence:** `strings` on `halomesh-control-plane-spellbreak-c-v1` found `345` `/home/` matches, all `345/345` under `/.cargo/registry/src/index.crates.io-*/...` (`0` non-Cargo `/home/` hits). All 3 C++/HIP binaries had `0` `/home/` hits.
   - **Fix:** Build release binaries with `RUSTFLAGS="--remap-path-prefix=$HOME=/build"` (and optionally `strip = "symbols"` in `[profile.release]` if Anneal receipts allow).

2. **[F2 - Medium, Minimalism & Multi-Rank Guard] `A36` `HALOMESH_GROUPED_BM128` path is dead silicon regression and lacks readiness-signature + strict env validation (`kernels/hip/linear.hip:33-39`, `kernels/hip/grouped.hpp`, `kernels/runtime/src/engine.cpp:1046-1069`)**
   - **Plain language:** Because Wave 4 silicon measured `+99.7 s` regression with `HALOMESH_GROUPED_BM128=1`, the feature will stay OFF (`=0`). Keeping it in the binary is safe under `=0`, but note two defects if anyone ever sets it: (a) `HALOMESH_GROUPED_BM128` is NOT hashed in `fabric_readiness_signature()`, so mismatched ranks would not fail closed at connect time, and (b) `grouped_bm128_enabled()` silently treats malformed values (like `=true` or `=2`) as `0` instead of rejecting invalid config.
   - **Fix:** Under Ruthless Codebase Minimalism, delete the `bm128` kernels, `grouped_bm128_enabled()`, and `kernels/hip/grouped.hpp` helpers in the follow-up cleanup patch after A/B benchmarking.

### Nits / Low-Priority Observations

3. **[N1 - Low, Performance Observation] `dist_idx_buf` uses pageable `std::vector<uint32_t>` (`kernels/runtime/src/runtime_internal.hpp:1374`, `forward.cpp:714-775`)**
   - Under `HALOMESH_DIST_INDEX=1`, `hipMemcpyAsync` D2H/H2D transfers between GPU and `e.dist_idx_buf` use pageable host memory. This is completely safe (stream-ordered, synced between chunks and before next layer/teardown), but if A/B profiling shows D2H/H2D copy latency on large prefill batches, allocating `dist_idx_buf` as pinned host memory (`hipHostMalloc`) would avoid bounce staging.

4. **[N2 - Nit, Dead Fallback Clauses] WGP-ratio clauses in `kernels/hip/index.hip:860-863` are unreachable on `gfx1151`**
   - Because `shortlist_selection(m, n)` (`index.hip:858`) intercepts all `n > 131,072 || (n > 40,960 && m >= 2)` before the `a30b` WGP-threshold `if` block, the three `HM_TARGET_WGPS` clauses (`HM_TARGET_WGPS = 20`) are never reached on `gfx1151`. Harmless (preserves fallback on smaller hypothetical WGP targets).

5. **[N3 - Nit, Cleanup] Duplicate include in `kernels/runtime/src/runtime_internal.hpp:9-10`**
   - `#include "multirun_ffn_graph.hpp"` is included twice back-to-back.

6. **[N4 - Nit, Cleanup] Stale `dspine2` identifier in two unit tests (`control-plane/src/scheduler.rs:1552`, `control-plane/src/ffi.rs:6651`)**
   - Test-only naming (`dspine2` in test function/comment); zero runtime impact.

---

## 10. Containment & Cleanup Proof

- Read-only containment upheld on all `HaloMesh-dfly2-fast`, `lab/spellbreak-*`, `research128/spellbreak-c-v1-cross`, and `cp-release-bins` paths (verified by Start == End SHA-256 and `0555` permissions).
- Zero `ssh`, `scp`, `hipcc`, GPU, or `hw-runs/` operations performed.
- All CPU verification pinned to CPU 1 (`taskset -c 1`).
- Temporary workspace `/tmp/rev-sbc1/` (binary copies, reconstructed trees, C++ test binaries, Cargo target dir) deleted and verified absent (`test ! -e /tmp/rev-sbc1`).
- Worktree `git status --porcelain=v2` verified clean of any tracked modifications (only this untracked report `work/review-spellbreak-c1-a/REPORT.md` written).
