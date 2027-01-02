# Stage 4 Independent Pre-Deploy Review (Reviewer B, independent review): Candidate C v3d (`cand-c-v3d`)

## Verdict

**APPROVE** for opt-in (`HALOMESH_ADAPTIVE_MIXED_ALL=1`, default `0`) 3-node Candidate C v3d A/B benchmarking, stacked on approved `cand-c-v3c` with unchanged shared `kernels/` + `cand-c-v3-cross` shared objects.

Provenance, scope, equivalence, forward/reverse apply, offline CPU 3 checks, scheduling/fallback audit, and release-binary hygiene all pass. Zero blocking findings.

---

## 1. Artifact Provenance (Start == End SHA-256)

Verified at review start and again after `/tmp` scratch cleanup:

| Artifact | Mode | Size (B) | SHA-256 (start == end) |
|---|---:|---:|---|
| `lab/cand-c-v3d/cand_c_v3d_delta_vs_cand_c_v3c.patch` | `0644` | 43,735 | `9ab18293177d8aac017ef2018897a0a0622a4911fb5377ff8ae8e5efc70b3ea4` |
| `lab/cand-c-v3d/cand_c_v3d_overlay_vs_b8.patch` | `0644` | 992,468 | `22cf8b55b8e0180cc4a5825eb85d80c48703c6b2e73a62608df6b5c6509e1389` |
| `research128/cp-release-bins/halomesh-control-plane-cand-c-v3d` | `0555` | 9,867,464 | `c0a892f0d4649e1934b9c0c4062d06aef613f8a1441b281787c564aaff0dc706` |
| Base `b8` commit | — | — | `db0143abed1c91c5c69f984f0cd69f7df934949d` (base tree `e9d427789c4c149b3310e01754f024f99bed0211`) |

Note: patch files are `0644` (same as producer REPORT table and prior `cand-c-v3c` lab convention); binary is `0555`. All three SHA-256 values are byte-exact start==end. Working tree had zero tracked edits before report creation.

---

## 2. Patch Scope, Equivalence, Apply Checks

- **Delta scope**: `cand_c_v3d_delta_vs_cand_c_v3c.patch` diff headers touch ONLY `control-plane/src/ffi.rs` and `control-plane/src/main.rs` (`2 files, 814 insertions(+), 15 deletions(-)`: production `+111/-13`, tests `+703/-2`).
- **Zero shared drift vs v3c**: reconstructed `C = b8+v3c_overlay` tree `9269e56201e33f1c19559b81893be6f2883cc07e`; diff `C` -> `A = b8+v3c_overlay+v3d_delta` reports ONLY `ffi.rs` + `main.rs`. Explicit `diff -qr` ZERO_DRIFT_OK for `control-plane/src/http.rs`, `control-plane/src/scheduler.rs`, `control-plane/core/`, and `kernels/`.
- **Tree equivalence**: `A = b8+v3c_overlay+v3d_delta` and `B = b8+v3d_overlay` both write git tree `eb386d12e19a2ad2136259af2bcad513bd703dac`; `diff -ruN --exclude=.git A B` is EMPTY (exit 0), 455 files each.
- **Apply checks** (`git apply --check -C3 --whitespace=error`, CPU 3):
  - `v3d_overlay` forward on `b8` PASS; reverse on `b8+v3d_overlay` PASS.
  - `v3c_overlay` forward on `b8` PASS; reverse on `b8+v3c_overlay` PASS.
  - `v3d_delta` forward on `b8+v3c_overlay` PASS; reverse on `b8+v3c_overlay+v3d_delta` PASS.
- **Privacy scan**: zero `/home/`, owner, private-IP, or secret hits in delta production/test lines.

---

## 3. Code Audit

| Area | Evidence | Verdict |
|---|---|---|
| **Env gate** | `main.rs:99-111` `parse_bool_env` accepts trimmed `1/true/0/false`, errors fail-fast on malformed/non-UTF-8; `main.rs:296` `HALOMESH_ADAPTIVE_MIXED_ALL` `.unwrap_or(false)`; `main.rs:328` -> `LiveRuntimeConfig`; `ffi.rs:1892,1976,2068,2150,2258,2661,5241,5435` default `false` + builder wiring. | **PASS** |
| **Eligibility + SRPT** | `ffi.rs:4046-4079` filter `total >= SHORT_PREFILL (1,024)` unfinished non-terminal. Key `(!starved, starved.then_some(progress_at), remaining, offset==0, progress_at, seq_id, index)`: starved (`!starved=false`) sorts first, oldest `progress_at` wins; else shortest remaining, started-first, deterministic ties. | **PASS** |
| **10 s starvation guard** | `ADAPTIVE_STARVATION_GAP=10s` (`ffi.rs:2282`); `saturating_duration_since` in selector/chunk/mixed (`4061,4103,4195`) avoids panic on skewed timestamps. `run_mixed_batch` reuses one `now`; only skips `progress_at=now` clock reset on first mixed entry when `starved` so waiter keeps age, then refreshes after successful step. Boundary test 9,999ms vs 10,000ms and 45s continuous-edit heartbeat test cover this. | **PASS** |
| **Short-priority + default-off parity** | `ffi.rs:3990-4035`: off path keeps legacy priority with extra `remaining=0` tie only (`choose_prefill` call sites pass `false` in `run_prefill_batch` and legacy cold); on path `<1,024` preempts started primary, `>=1,024` prefers `cold`; YOCO remains absolute `!seq.prefill_yoco`. Boundary 1,024 is non-short as specified. | **PASS** |
| **Graceful fallback cap** | `ffi.rs:4080-4095`: `fixed_us = decode + MIXED_FIXED_US + row*n_decode`, `fit = (step - fixed)/row.max(1)`, clamped `[min(16,max_chunk), max_chunk]` (saturating, no /0). Caller clamps to `remaining/ring_cap/request`; non-cold `.max(1)`, cold `.clamp(1,16)` — preserves no-abort bounded floor and 123-row example math (77.96ms fixed -> 123 rows = 248.93ms <= 250ms). | **PASS** |
| **Isolation / abort / livelock** | No changes to keys/scopes/prefix/memory accounting/http/scheduler/kernels; `run_mixed_batch` retries decode yield via untouched `record_if_active`; fallback always emits >=1 row; cancellation filters terminal sequences in both selectors; 10s guard unblocks any long waiter under infinite shorter `>=1024` edits. Non-blocking edge: `<1,024` shorts are SRPT among themselves with no age boost (theoretical only under endless sub-short stream; outside stated `>=1,024` scope). | **PASS** |

---

## 4. Offline Rust Checks (CPU 3, `CARGO_BUILD_JOBS=1`, reconstructed `b8+v3d_overlay`, scratch deleted)

| Check | Result |
|---|---|
| `taskset -c 3 cargo fmt --manifest-path control-plane/Cargo.toml --check` | **PASS** (`FMT_OK`) |
| `taskset -c 3 cargo clippy --offline --manifest-path control-plane/Cargo.toml --all-targets -- -D warnings` | **PASS** (`CLIPPY_OK`, 0 warnings, finished 26.72s) |
| `taskset -c 3 cargo test --offline --manifest-path control-plane/Cargo.toml --lib -- --test-threads=1` | **PASS** `123 passed; 0 failed; 0 ignored` (13.40s) |
| `taskset -c 3 cargo test --offline --manifest-path control-plane/core/Cargo.toml -- --test-threads=1` | **PASS** `4 passed; 0 failed` (0.00s) |
| `taskset -c 3 cargo test --offline --manifest-path control-plane/Cargo.toml --test cache_and_budget -- --test-threads=1` | **PASS** `12 passed; 0 failed` (0.07s) |

All 7 new `adaptive_mixed_all_*` tests passed inside the 123-lib suite:
`eligibility_and_short_priority`, `srpt_and_bounded_starvation`, `live_s248_trace_improves_floor_gap_and_first_edit`, `run_mixed_batch_default_off_and_opt_in`, `409600_gets_bounded_heartbeat_under_edit_stream`, `pure_decode_yield_recovers_window`, `starved_unmixed_keeps_age_until_progress`.

---

## 5. Release Binary Hygiene (`halomesh-control-plane-cand-c-v3d`)

| Check | Result |
|---|---|
| Mode / size / SHA-256 | `0555` / 9,867,464 B / `c0a892f0...c706` (start == end) |
| ELF | `ELF 64-bit LSB pie executable, x86-64, BuildID c49cc860b8a3c8f37ddb58aa859cb7f762d48b99, not stripped`, rustc 1.100.0; `ldd` only vdso/libgcc_s/libm/libc/ld-linux |
| Paths/PII/secrets | 0 hits for `/home/`, `user`, `/Users/`, `Projects/`, `/tmp/`, private RFC1918 IPs, keys/private-key blocks; source paths relative `src/ffi.rs`, `src/main.rs`, `src/http.rs`, `src/scheduler.rs` |
| Build match | `HALOMESH_ADAPTIVE_MIXED_ALL` present (v3c binary: 0 hits); `nm -C` shows `EngineWorker::select_adaptive_primary` closure with exact 7-tuple key `(bool, Option<Instant>, usize, bool, Instant, u32, usize)`; `cand-c-v3d.build.log` records release `halomesh-control-plane v0.1.0` in `/tmp/cp-rel-cand-c-v3d/control-plane` (5.94s), log mtime 03:00:44.472, binary mtime 03:00:44.484 (+12ms) |
| Cleanup | `/tmp/rev3d` removed and verified absent; only untracked report added |

---

## 6. Non-Blocking Notes

1. Patch artifacts are `0644` rather than `0555`; contents are SHA-pinned and match prior v3c convention. Binary is `0555`.
2. Short `<1,024` prompts share SRPT with no 10s guard; under an artificial infinite sub-short arrival stream a longer short prompt can wait, but all `>=1,024` arrivals are age-bounded and YOCO/decoders are protected. Acceptable for the stated `>=1,024` target; if promoted later, a tiny age check can include shorts.
3. `choose_prefill` can nominate a short over an unstarted `>=1024` cold, but `adaptive_chunk` redirects to `grant(cold)` when `cold.prefill_offset == 0`; verified by `adaptive_mixed_all_run_mixed_batch_default_off_and_opt_in` (no double/wrong seq schedule).
