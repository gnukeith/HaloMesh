# Stage 4 Independent Pre-Deploy Review (Reviewer A, an independent reviewer): Candidate C v3d (`LH-DEC23`)

## Verdict

**APPROVE** for Stage 5 controlled A/B benchmarking (paired with the approved `cand-c-v4-cross` C++/HIP `.so` libraries and with `HALOMESH_ADAPTIVE_MIXED_ALL` defaulting cleanly to `0`/off until explicitly opted in).

The Rust-only delta (`2 files changed, 814 insertions(+), 15 deletions(-)` across `control-plane/src/ffi.rs` and `control-plane/src/main.rs`: `+111/-13` production lines and `+703/-2` unit tests) cleanly extends the adaptive mixed-batching path to all `>= 1,024`-token arrivals behind opt-in `HALOMESH_ADAPTIVE_MIXED_ALL=1`. Zero drift exists in `http.rs`, `scheduler.rs`, `control-plane/core/`, or `kernels/`. All three `LN-REV-CANDC3B` security/scheduler fixes remain intact, start and end SHA-256 digests match across all three pinned artifacts, offline Rust checks pass on CPU 0 (`fmt`, `clippy --all-targets -- -D warnings`, `123/123` lib tests, `4/4` core tests, `12/12` `cache_and_budget` tests), and `halomesh-control-plane-cand-c-v3d` (mode `0555`) is clean of paths, PII, and secrets with compiled symbols matching the `v3d` delta.

---

## What this change does

Candidate C v3d fixes live mixed-prefill starvation for arrivals with `>= 1,024` tokens when operators opt in via `HALOMESH_ADAPTIVE_MIXED_ALL=1`. In `cand-c-v3c`, only `>= 409,600`-token cold prompts entered the adaptive mixed scheduler, so concurrent `1,024..409,599`-token edits used legacy round-robin `min_chunk=128` batching that stalled decoders past `250 ms` and convoyed edit TTFTs. With `HALOMESH_ADAPTIVE_MIXED_ALL=1`, all `>= 1,024`-token prefills enter adaptive SRPT scheduling with a `10 s` anti-starvation heartbeat, while `< 1,024`-token tool returns preempt in shortest-remaining order under an EMA-bounded `adaptive_fallback_cap`. With the flag unset or `0` (default), runtime behavior is identical to `cand-c-v3c`.

## Changes and why

| Area / file | What changed | Why |
|---|---|---|
| `control-plane/src/main.rs` (`+2/-0`) | Parses `HALOMESH_ADAPTIVE_MIXED_ALL` with `parse_bool_env(...)?.unwrap_or(false)` and passes `adaptive_mixed_all` into `LiveRuntimeConfig`. | Exposes opt-in toggle that fails fast on invalid values and keeps default behavior equal to `cand-c-v3c`. |
| `control-plane/src/ffi.rs` (`+812/-15`: `+109/-13` prod, `+703/-2` tests) | Threads `adaptive_mixed_all: bool` (default `false`) through `LiveRuntimeConfig`, `FfiBackend`, `WorkerConfig`, and `EngineWorker`; adds `ADAPTIVE_STARVATION_GAP` (`10 s`), `select_adaptive_primary`, and `adaptive_fallback_cap`; updates `choose_prefill` and `run_mixed_batch` (preserving wait age when `starved == true`, using `saturating_duration_since`, and bounding `< 1,024` preempting fallback chunks); adds 7 targeted unit/trace tests. | Eliminates `>= 1,024`-token mixed-prefill decoder starvation and edit convoys while bounding waiter starvation to 10 s and preserving short tool-return preemption. |

Notable side effects: none under default configuration (`HALOMESH_ADAPTIVE_MIXED_ALL=0` or unset). When opted in (`=1`), `>= 1,024`-token prefills during active decode switch from round-robin legacy chunking to adaptive SRPT with `10 s` anti-starvation heartbeats. Zero ABI, wire format, dependency, `control-plane/core/`, `http.rs`, `scheduler.rs`, or `kernels/` changes.

---

## 1. Provenance, Scope, and Patch Integrity (PASS)

All three pinned artifacts were checked with `stat` and `sha256sum` at review start and again at review end after deleting `/tmp` scratch. Start and end digests and binary permissions matched identically:

| Artifact | Mode | Size (B) | Start SHA-256 == End SHA-256 | Result |
|---|---:|---:|---|---|
| Base commit (`b8` / `HaloMesh-dspine2`) | commit | N/A | `db0143abed1c91c5c69f984f0cd69f7df934949d` | PASS |
| `cand_c_v3c_overlay_vs_b8.patch` (reference base) | `0644` | 955,031 | `0807323b012bc85416059808fb52f243e428fa8bbaa1fc2f2e8d5e117d5969c8` | PASS |
| `cand_c_v3d_delta_vs_cand_c_v3c.patch` | `0644` | 43,735 | `9ab18293177d8aac017ef2018897a0a0622a4911fb5377ff8ae8e5efc70b3ea4` | PASS |
| `cand_c_v3d_overlay_vs_b8.patch` | `0644` | 992,468 | `22cf8b55b8e0180cc4a5825eb85d80c48703c6b2e73a62608df6b5c6509e1389` | PASS |
| `halomesh-control-plane-cand-c-v3d` | `0555` | 9,867,464 | `c0a892f0d4649e1934b9c0c4062d06aef613f8a1441b281787c564aaff0dc706` | PASS |

Verified patch properties:
- **Rust-only 2-file scope**: `git status --short` and `git diff --numstat` on `v3c -> v3d` confirm ONLY `control-plane/src/ffi.rs` (`+812/-15`) and `control-plane/src/main.rs` (`+2/-0`) changed.
- **Zero drift**: `git diff --name-only HEAD -- control-plane/src/http.rs control-plane/src/scheduler.rs control-plane/core kernels` returned empty (`DRIFT=[]`).
- **Byte-for-byte tree equivalence**: `diff -ruN --exclude=.git` between `(b8 + cand_c_v3c_overlay_vs_b8 + cand_c_v3d_delta_vs_cand_c_v3c)` and `(b8 + cand_c_v3d_overlay_vs_b8)` returned empty (exit 0).
- **Forward & reverse apply**: `git apply --check -C3 --whitespace=error` and `git apply --check -R -C3 --whitespace=error` passed cleanly on `v3c_overlay`, `v3d_delta`, and `v3d_overlay`.

---

## 2. Adversarial Code, Concurrency, and Security Audit (PASS)

### 2.1 `HALOMESH_ADAPTIVE_MIXED_ALL` Parsing and Default Parity (`main.rs:95-105, 296, 328`; `ffi.rs:1892, 1976, 2068, 2150, 2258, 2623, 2661, 5241, 5435`)
- **Fail-fast parsing**: `parse_bool_env("HALOMESH_ADAPTIVE_MIXED_ALL")` returns `Ok(None)` only when unset (defaulting to `false`), `Ok(Some(true))` for `"1" | "true"`, `Ok(Some(false))` for `"0" | "false"`, and `Err(...)` for invalid UTF-8 or any other string (including `""`, `"yes"`, `"2"`), aborting startup cleanly before binding the listener.
- **Default (`false`) equivalence to `cand-c-v3c`**:
  - `select_adaptive_primary(active, now, false)` delegates directly to `oldest_cold(active).map(|i| (i, false))`, so `starved` is always `false`.
  - `choose_prefill(..., false)` uses `(prioritize_short && seq.total > SHORT_PREFILL, 0, 0)` during mixed batches and `(seq.prefill_offset == 0, 0, remaining)` during pure prefill, matching `v3c`'s ordering identically.
  - `run_mixed_batch` preserves the `v3c` `!active[cold].prefill_mixed` reset (since `!starved` is always `true`), uses strictly safer `saturating_duration_since`, and takes the exact `v3c` fallback `budget_chunk` branch.

### 2.2 `select_adaptive_primary`, `choose_prefill`, and `run_mixed_batch` Invariants (`ffi.rs:3988-4399`)
- **SRPT + `10 s` anti-starvation ordering (`ffi.rs:4046-4077`)**: Filters `seq.total >= SHORT_PREFILL (1_024) && !seq.prefill_done && seq.terminal.is_none()`. Sorts by `(!starved, starved.then_some(seq.progress_at), remaining, seq.prefill_offset == 0, seq.progress_at, seq.seq_id, index)`. Any waiter with `now - progress_at >= 10 s` beats all non-starved entries in oldest-waiter-first order; non-starved entries use deterministic SRPT with already-started preference and `(progress_at, seq_id, index)` tie-breaking, preventing oscillation and convoys.
- **Starved waiter age preservation (`ffi.rs:4176-4179`)**: Guarding the first-entry `progress_at` reset with `if !active[cold].prefill_mixed && !starved` ensures an unmixed waiter that crosses `10 s` keeps its `age >= 10 s >= MIXED_GAP (250 ms)`. Both `adaptive_chunk` (returning `None` because `MIXED_GAP.saturating_sub(age) == 0`) and the fallback branch (`target = cold`, `chunk = remaining.min(cap).clamp(1, 16)`) guarantee an immediate 16-token heartbeat even under a continuous stream of shorter edits or `< 1,024` tool returns.
- **Zero livelock / zero HTTP 500 ring/slice aborts**:
  - `admit_pending` enforces `total >= 1` (`ffi.rs:2207-2212`). Every active non-done prefill has `remaining >= 1`.
  - In all three chunking paths (`adaptive_chunk`, `Some(cold)` fallback, and `None` legacy), `1 <= chunk <= min(remaining, ring_cap, request.prefill_chunk, u16::MAX)`, where `ring_cap = HM_STEP_PREFILL_RING_TOKENS (8192) - n_decode`. Thus `offset + chunk <= total`, `mixed_tokens.len() <= 8192`, and every prefill step advances `prefill_offset` monotonically by at least 1 token (normally `>= min(remaining, 16)`).
  - Inside `if let Some(cold) = cold` with `adaptive_mixed_all == true`, `choose_prefill` strictly prefers `cold` over every other non-YOCO `>= 1,024` sequence (`usize::from(Some(index) != cold)` is `0` vs `1`), while YOCO sequences clear `cold` to `None` at line 4171. Therefore `target != cold` in the `Some(cold)` fallback branch can only be a `< 1,024`-token tool return.
- **Zero `DecodeWindow` desync (`ffi.rs:3973-3977, 4180-4207, 4391-4393`)**: `begin_step(self.next_step_id)` stamps active decode windows before `adaptive_chunk`. On pure-decode yield, `run_decode_batch` uses the same `step_id` and records via `record_if_active(step_id, Instant::now(), step_tokens)`. On normal mixed completion, `window.record(Instant::now(), step_tokens)` runs while `next_step_id` advances by `1`. On early error returns (`peek_step_id`, `slot_pos` overflow, `stage != 0`), `next_step_id` does not increment, so the next `begin_step` cleanly resets stale history via `self.step.checked_add(1) != Some(step)`. Verified by `adaptive_mixed_all_pure_decode_yield_recovers_window` (`pure_decode_steps == 1`, `total_tokens > 1_000`).
- **All 3 `LN-REV-CANDC3B` fixes preserved**:
  1. Unvetted Turn-1 disconnect guard (`http.rs:1260, 1532-1560`, `ffi.rs:3251` `!seq.cancel.load(Ordering::Acquire)`): unchanged, verified by `non_stream_disconnect_during_generation_discards_without_parking` and `drain_terminals_does_not_park_cancelled_terminal_seq`.
  2. Pure-decode yield `DecodeWindow` recovery (`scheduler.rs:687-691`, `ffi.rs:3976`): unchanged, verified by `adaptive_pure_decode_yield_recovers_window` and `adaptive_mixed_all_pure_decode_yield_recovers_window`.
  3. `MixedBudget::grant` `window_tool_cap` alignment (`scheduler.rs:808-815`): unchanged, verified by `adaptive_can_fit_minimum_matches_grant_window_cap`.

### 2.3 `adaptive_fallback_cap` Arithmetic (`ffi.rs:4079-4092, 4213-4226`)
- Uses `saturating_add`, `saturating_mul`, `saturating_sub`, and `.max(1)` divisor so zero `prefill_us_per_tok` or over-budget `decode_step_us` never panics or wraps.
- Clamps to `floor = HM_MIXED_PREFILL_CHUNK_MIN.min(max_chunk)` and `max_chunk`, then bounds at the call site by `.min(remaining.min(ring_cap)).min(request.prefill_chunk.max(1))`.
- Under startup EMA (`70.4 ms` decode, `1,390 us/tok`, `n_decode = 4`, `250 ms` step budget), computes `(250_000 - (70_400 + 2_000 + 5_560)) / 1_390 = 123` rows (`248.93 ms <= 250 ms`), avoiding legacy `min_chunk=128` budget overshoot on preempting `< 1,024` tool returns.

### Non-Blocking Notes
1. **No `< 1,024`-only `adaptive_fallback_cap` when `cold == None` (`ffi.rs:4231-4240`)**: When `HALOMESH_ADAPTIVE_MIXED_ALL=1` and only `< 1,024`-token tool returns are active alongside decoders (no `>= 1,024` prompt in `active`), `cold` is `None`, so chunk sizing falls into the legacy `budget_chunk` branch (e.g., `129` rows / `~257 ms` at startup EMA instead of `123` rows / `249 ms`). Since `< 1,024` prompts finish in a few steps and do not cause sustained starvation, this is non-blocking; worth considering if strict `<= 250 ms` enforcement on short-only bursts is desired later.
2. **Pre-existing `main.rs` env parsing has no `#[cfg(test)]` unit tests**: `parse_bool_env` is trivial (10 lines, directly audited and disassembly-verified in `build_backend`), so this is non-blocking.

---

## 3. Offline Rust Verification and Automated Scans on CPU 0 (PASS)

All commands ran pinned to CPU 0 (`nice -n 19 ionice -c 3 taskset -c 0`, `CARGO_BUILD_JOBS=1`) against a clean `/tmp` reconstruction of `db0143ab + cand_c_v3d_overlay_vs_b8.patch`, and `/tmp` scratch was removed and verified absent afterward.

| Check | Command / Scope | Result |
|---|---|---|
| Format | `cargo fmt --manifest-path control-plane/Cargo.toml --check` | **PASS** |
| Lint | `cargo clippy --manifest-path control-plane/Cargo.toml --offline --all-targets -- -D warnings` | **PASS** (`0` warnings) |
| Unit tests (`--lib`) | `cargo test --manifest-path control-plane/Cargo.toml --offline --lib -- --test-threads=1` | **PASS** (`123 passed; 0 failed`, including all 7 new `adaptive_mixed_all_*` tests and all 3 `LN-REV-CANDC3B` tests) |
| Core tests | `cargo test --manifest-path control-plane/core/Cargo.toml --offline -- --test-threads=1` | **PASS** (`4 passed; 0 failed`) |
| Cache/budget tests | `cargo test --manifest-path control-plane/Cargo.toml --offline --test cache_and_budget -- --test-threads=1` | **PASS** (`12 passed; 0 failed`) |
| Litter scan | `find_litter.py --base HEAD` on `v3c -> v3d` delta | **PASS** (`0` candidates) |
| Slowdown red-flag scan | `perf_redflag_scan.py --base HEAD` on `v3c -> v3d` delta | **PASS** (`0` red flags) |
| Privacy/secret regex scan | Added lines of `cand_c_v3d_delta_vs_cand_c_v3c.patch` | **PASS** (`0` hits) |
| Tokenizer integration tests | `--test http_gateway`, `--test revocation_purge_contract` | **NOT RUN (env)**: requires `HALOMESH_TOKENIZER_PATH` (unset offline) |

---

## 4. Release Binary Hygiene & Build Provenance (`halomesh-control-plane-cand-c-v3d`) (PASS)

Inspected on a temporary `/tmp` copy (original binary untouched at mode `0555`):
- **ELF & `ldd`**: `ELF 64-bit LSB pie executable, x86-64`, BuildID `c49cc860b8a3c8f37ddb58aa859cb7f762d48b99`, mode `0555`, size `9,867,464` bytes. Dynamic dependencies are strictly standard system libraries (`libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2`), zero `RPATH`/`RUNPATH`, zero `.debug_*` sections.
- **Strings hygiene (`84,800` strings)**: `home_hits=0`, `users_hits=0`, `tmp_hits=0`, `owner_handle_hits=0`, `private_ip_hits=0`, `secret_hits=0`, `personal_email_hits=0`.
- **Build log & symbol match**: Matches `cand-c-v3d.build.log` (`Compiling halomesh-control-plane v0.1.0 (/tmp/cp-rel-cand-c-v3d/control-plane)` / `Finished 'release' profile [optimized] target(s) in 5.94s`, 0 warnings). Binary contains the literal `HALOMESH_ADAPTIVE_MIXED_ALL` (`1` hit), `build_backend` grew from `0x1b41` (`v3c`) to `0x1bc0` (`v3d`) with 4 `parse_bool_env` calls, `choose_prefill` grew from `0x180` to `0x1f6` with the 3-element priority tuple, `select_adaptive_primary` fold symbol (`0x3ff` bytes) is present with the exact 7-tuple key, and `run_decode_batch` (`0xd67`) plus `SessionDiscardGuard` `drop_glue` (`0xb3`) match `v3c` sizes.

---

## 5. Security Audit Coverage & Stage 3 Five-Pillar Sign-Off

### Security Coverage (Quick Review)
- **Touched boundary**: 1 of 1 new env input (`HALOMESH_ADAPTIVE_MIXED_ALL` via `parse_bool_env`, fail-closed at startup). Zero HTTP routes, auth paths, tenant isolation keys, or FFI C signatures modified.
- **Tools not run**: `cargo audit` / `gitleaks` (offline 2-file Rust delta; zero `Cargo.toml`/`Cargo.lock` changes).

### Stage 3 Five-Pillar Sign-Off

| Pillar | Status | Notes |
|---|---|---|
| 1. Correctness & Stability | **PASS** | SRPT + `10 s` anti-starvation + `adaptive_fallback_cap` proven free of livelock, ring/slice aborts, and `DecodeWindow` desync; `123/123` lib, `4/4` core, `12/12` `cache_and_budget` pass. |
| 2. Security, Isolation & Privacy | **PASS** | Fail-fast env parsing, all 3 `LN-REV-CANDC3B` fixes preserved, 0 PII/secret/path hits in patch and release binary. |
| 3. Lossless Integrity | **PASS** | Zero weight, precision, sampling, or kernel changes (`kernels/` 100% unchanged). |
| 4. Performance & Memory Safety | **PASS** | 0 slowdown red flags; zero hot-path locks, syncs, allocations, or logging added; bounded fallback cap prevents `>250 ms` tool-return overshoot. |
| 5. Minimalism & Rollback | **PASS** | Minimal 2-file Rust delta (`+111/-13` prod), 0 litter hits, opt-in default `0`, clean forward/reverse apply, instant rollback to `cand-c-v3c`. |

---

## Cleanup Verification

Removed `/tmp/review-candc3d-pA6Hly` (reconstructed `tree_a`, `tree_b`, `target`, and copied binaries) and confirmed `test ! -e /tmp/review-candc3d-pA6Hly` passed. Zero tracked repo edits, zero global config changes, and all three pinned artifacts verified read-only with matching start/end SHA-256 digests and `0555` binary mode.
