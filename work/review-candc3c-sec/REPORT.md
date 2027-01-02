# Stage 4 Independent Pre-Deploy Re-Review (Reviewer B, independent review): Candidate C v3c (`cand-c-v3c`)

## Verdict

**APPROVE** for 3-node Flagship Candidate C v3c A/B benchmarking (paired with the already approved `cand-c-v3-cross` C++/HIP `.so` libraries).

All three HIGH blockers from `LN-REV-CANDC3B` are fixed in production code (~12 lines across `control-plane/src/{ffi.rs,http.rs,scheduler.rs}`), each with a targeted regression test. Provenance, tree equivalence, forward/reverse apply, offline fmt/clippy/unit tests, and release-binary hygiene all pass. Zero blocking findings.

---

## 1. Artifact Provenance (Start == End SHA-256)

Verified at review start and again after deleting all `/tmp/` scratch:

| Artifact | Mode | Size (B) | SHA-256 (start == end) |
|---|---:|---:|---|
| `lab/cand-c-v3b/cand_c_v3b_overlay_vs_b8.patch` | `0644` | 938,439 | `a4530182850fc5931f73941b109cbdf5abba3ce12558cb1fc3e63893e987fbc6` |
| `lab/cand-c-v3c/cand_c_v3c_delta_vs_cand_c_v3b.patch` | `0644` | 18,345 | `0d024c65d7eb9919a75635bcabedb00151b4ea9a6b7a10932718371b2a0ddc93` |
| `lab/cand-c-v3c/cand_c_v3c_overlay_vs_b8.patch` | `0644` | 955,031 | `0807323b012bc85416059808fb52f243e428fa8bbaa1fc2f2e8d5e117d5969c8` |
| `research128/cp-release-bins/halomesh-control-plane-cand-c-v3c` | `0555` | 9,846,856 | `b865cba1f771e562e358f7123c559f2fd12612987eb9466f29844540d6ad4bcf` |
| Base `HaloMesh-dspine2` HEAD | — | — | `db0143abed1c91c5c69f984f0cd69f7df934949d` (clean working tree) |

Base repo working tree was clean (`git status --porcelain` empty).

---

## 2. Patch Scope, Equivalence, Apply Checks

- **Delta scope**: `cand_c_v3c_delta_vs_cand_c_v3b.patch` touches exactly 3 files:
  - `control-plane/src/ffi.rs` (+2 prod lines, +~105 test lines)
  - `control-plane/src/http.rs` (+15 prod lines, +~142 test lines)
  - `control-plane/src/scheduler.rs` (+9 prod lines, +~77 test lines)
- **No C++/HIP or core changes**: `diff -rq` on reconstructed trees confirms `kernels/` and `control-plane/core/` are 100% byte-identical between `b8+v3b` and `b8+v3c`; the 36-file file list of `cand_c_v3c_overlay_vs_b8.patch` is identical to `cand_c_v3b_overlay_vs_b8.patch`.
- **Tree equivalence**: `diff -ruN` between `(b8 + v3b_overlay + v3c_delta)` and `(b8 + v3c_overlay)` is **empty (exit 0)** — byte-for-byte identical.
- **Apply checks** (`git apply --check -C3 --whitespace=error`):
  - Forward: `v3b_overlay` on `b8` PASS; `v3c_overlay` on `b8` PASS; `v3c_delta` on `b8+v3b` PASS.
  - Reverse: `v3b_overlay` on `b8+v3b` PASS; `v3c_overlay` on `b8+v3c` PASS; `v3c_delta` on `b8+v3b+v3c_delta` PASS.
- **Privacy quick scan**: zero hits for `/home/`, owner name, private IPs, or key/token prefixes in the delta.

---

## 3. Security + Correctness Audit of the 3 Fixes

| Fix | Location | Verdict | Analysis |
|---|---|---|---|
| **#1 Session disconnect cancel/discard ordering** | `http.rs:1259-1260,1532-1559` (`SessionDiscardGuard` gains `cancel: Arc<AtomicBool>`); `ffi.rs:3234-3240` (`drain_terminals` adds `&& !seq.cancel.load(Acquire)`) | **PASS** | Guard `Drop` now does `cancel.store(true, Release)` **then** `discard_parked_session(key)` (queue mutex lock/unlock); `disarm()` clears `key` so the vetted path never sets cancel. Non-stream timeout `map_err` also stores Release before guard drop. `SseState::drop`/`fail` already store Release before `discard_session()` (`http.rs:1600-1605,1740-1742`) and `fail` sets `finalized=true` after discard. `ActiveSeq.cancel` is a clone of `request.cancel` (`ffi.rs:3497,3747`), and worker loop checks `cancel` before `drain_terminals` (`ffi.rs:4662-4668`). Memory ordering: store(Release) → queue mutex unlock → worker `pop_control` mutex lock (Acquire) → `seq.cancel.load(Acquire)` ⇒ `should_park=false` on both Sub-path 1a and 1b even when `terminal` is already `Some(Ok)`. If worker races ahead and parks before `DiscardSession` is popped, `discard_parked_key` removes it; if the break happens between `terminal=Some(Ok)` and `drain_terminals`, the new check drops to `PendingCancel` (HM_STEP_KIND_CANCEL) instead of parking. Also `pop_matching` refuses to admit when controls are queued, preventing immediate reuse before discard. Regression tests: `http::tests::non_stream_disconnect_during_generation_discards_without_parking` (real `chat_completions`+`FfiBackend`, asserts cancels `[1,2]`) and `ffi::tests::drain_terminals_does_not_park_cancelled_terminal_seq` (cancelled terminal `Ok` → 0 parked + cancel; uncancelled → 1 parked). |
| **#2 Pure-decode yield `DecodeWindow` recovery** | `ffi.rs:3960-3965` (`run_decode_batch` calls `active[seq_index].window.record_if_active(step_id, Instant::now(), step_tokens)` when `terminal.is_none()`); `scheduler.rs:687-691` (`record_if_active` checks `self.step == step`) | **PASS** | `begin_step` is only called in `run_mixed_batch` (`ffi.rs:4094-4096`) immediately before the yield branch, stamping `window.step == next_step_id`. `run_decode_batch` peeks the same `step_id` and now records actual emitted `step_tokens` for each still-live seq; pure-decode calls (unstamped steps) are no-ops so the reset-on-pure-step invariant is preserved, and the yield returns immediately so no double-record. After a transient expiry spike the stamped step evicts the old timestamp in one step and restores slack instead of latching to 16-token/250 ms chunks. Regression test: `ffi::tests::adaptive_pure_decode_yield_recovers_window` (pre-seeded 400-entry window with `times[0]` at -9995 ms, 10 iterations → asserts exactly 1 pure-decode yield + >1000 cold tokens; fails on v3b). |
| **#3 `can_fit_minimum` vs `grant` dead-zone** | `scheduler.rs:802-824` (`min_steps` computed first; `window_tool_cap = minimum + (WINDOW - minimum*min_steps)/2`; `tool` capped by `.min(window_tool_cap)`) | **PASS** | Proof: if `can_fit_minimum` is true, `minimum*min_steps <= WINDOW`, `2*minimum <= MIXED_GAP`, `minimum <= step`. With reserve, `tool <= window_tool_cap`, so `extra = tool-minimum <= (WINDOW - minimum*min_steps)/2` ⇒ `minimum*min_steps + 2*extra <= WINDOW` (saturating math; overflow/`None` case yields `window_tool_cap=minimum`, `extra=0`, then the `> WINDOW` check rejects). Also `tool <= MIXED_GAP-minimum` (or clamped to minimum when `2*min > MIXED_GAP`, rejected by `min+tool > MIXED_GAP`). Dead-zone is mathematically eliminated; remaining `None` only from live `age`/slack rows (correct). Regression test: `scheduler::tests::adaptive_can_fit_minimum_matches_grant_window_cap` covers the three dead-zone tuples (`18ms/250us/250ms`, `16ms/350us/250ms`, `18.1ms/250us/120ms`) + DSpine 4 tok/step (`91ms/350us/250ms` → `None`) + two infeasible cases. |

No unvetted-session leak path remains in the non-stream path: `SessionDiscardGuard::disarm()` only runs after `OutputParser`, `validate_parsed_calls`, and `armor_gate` all succeed (`http.rs:1290-1323`); early error returns drop the armed guard → cancel+discard.

---

## 4. Offline Rust Checks (reconstructed `b8 + v3c_overlay`, CPU 3 only)

Executed with `nice -n 19 ionice -c 3 taskset -c 3`, `CARGO_BUILD_JOBS=1`, `CARGO_TARGET_DIR=/tmp/rev-candc3c/target` (scratch, deleted afterward):

| Check | Command | Result |
|---|---|---|
| Format | `cargo fmt --check` | **PASS** |
| Clippy | `cargo clippy --offline --all-targets -- -D warnings` | **PASS** (0 warnings; finished in 27.14 s) |
| Lib tests | `cargo test --offline --lib -- --test-threads=1` | **PASS** `116 passed; 0 failed; 0 ignored` (112 prior + 4 new) |
| New tests explicit | `cargo test --offline --lib -- --exact` (4 names) | **PASS** all 4 (`adaptive_pure_decode_yield_recovers_window`, `drain_terminals_does_not_park_cancelled_terminal_seq`, `non_stream_disconnect_during_generation_discards_without_parking`, `adaptive_can_fit_minimum_matches_grant_window_cap`) |
| Core tests | `cargo test --manifest-path core/Cargo.toml --offline -- --test-threads=1` | **PASS** `4 passed; 0 failed` |
| Cache/budget integration | `cargo test --offline --test cache_and_budget -- --test-threads=1` | **PASS** `12 passed; 0 failed` |

Note: `HALOMESH_TOKENIZER_PATH` is unset in this env, so `http_gateway` / `revocation_purge_contract` integration tests were not run (identical environment constraint as `LN-REV-CANDC3B`; no tokenizer/revocation code changed in v3c).

---

## 5. Release Binary Hygiene (`halomesh-control-plane-cand-c-v3c`)

| Check | Result |
|---|---|
| Mode / size / SHA-256 | `0555` / `9,846,856` B / `b865cba1...d6ad4bcf` (matches pinned; start == end) |
| ELF | `ELF 64-bit LSB pie executable, x86-64, ... BuildID 7bee66c722786d43e27430037737d0171d3c148d, not stripped` |
| `ldd` | only `linux-vdso`, `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `/lib64/ld-linux-x86-64.so.2` (no GPU/RDMA/private libs) |
| `strings` paths | **0 hits** for `/home/`, `/Users/`, owner name, `Projects/HaloMesh`, `study-`; embedded source paths are relative (`src/wire.rs`, etc.) or std/cargo build-root `/build/...` & `/rustc/...` |
| PII/secrets | regex scan for keys/passwords/emails/BEGIN PRIVATE: only ordinary dependency/tokenizer/model-format strings, no credentials/PII |
| Matches build log | `cand-c-v3c.build.log` release profile, crate set (`halomesh_core`, `halomesh-control-plane` at `/tmp/cp-rel-cand-c-v3c/control-plane`), `Finished release profile ... in 23.38s`; log mtime `01:44:06.970`, binary mtime `01:44:06.982` (12 ms later); v3b→v3c size delta +1,304 B consistent with prod delta (tests cfg-gated) |
| Symbols | `can_fit_minimum`, monomorphized `MixedBudget::grant`, `DecodeWindow::{begin_step,record}`, `SessionDiscardGuard` drop_glue present; `record_if_active` inlined into `run_decode_batch` |

---

## 6. Non-Blocking Notes

1. `SessionDiscardGuard` / `drain_terminals` cancel fix matches independent reviewer's recommended ordering; the only theoretical race is worker loading `cancel=false` in the same instant Drop starts (before `store`), then parking; queued `DiscardSession` is then popped at next loop top and `pop_matching` refuses to admit while controls are queued. Acceptable; no change requested.
2. `DecodeWindow::record_if_active` calls `record` with `count == 0` if a step emits 0 tokens while live; harmless (no ring growth, only `on_time` computed and ignored).
3. Test helper variable `expected_exact: Option<u64>` uses `None` as "only assert `Some`" for cases 2–3; cosmetic naming only.

---

## 7. Five-Pillar Sign-Off

| Pillar | Status |
|---|---|
| 1. Correctness & Stability | **PASS** (all 3 blockers fixed + regression-tested; 116/116 lib, 4/4 core, 12/12 cache_and_budget) |
| 2. Security, Isolation & Privacy | **PASS** (unvetted park closed on non-stream disconnect + terminal race; cancel-before-discard Release/Acquire ordering; disarm after vetting only) |
| 3. Lossless Integrity | **PASS** (Rust-only delta; `kernels/` and `control-plane/core/` byte-identical to v3b) |
| 4. Performance & Memory Safety | **PASS** (`record_if_active` restores window on yield; `window_tool_cap` eliminates dead-zone; zero new hot-path locks/allocs/sleeps) |
| 5. Minimalism & Rollback | **PASS** (3 files, forward/reverse apply clean, tree equivalence exact, `/tmp` scratch deleted) |
