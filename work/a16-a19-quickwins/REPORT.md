# Tier-0 Control-Plane & Runtime Quick-Wins Report (A16 + A19)

Stacked on Candidate A v2 (`db0143abed1c91c5c69f984f0cd69f7df934949d` + `cand_a_v2_overlay_vs_b8.patch`).

## Artifact SHA-256s

| File | SHA-256 |
|---|---|
| `cand_a_v2_overlay_vs_b8.patch` (base overlay) | `3fd287f12ba95630f7809ae304c1d7761888a71e80c0b2bbe0285eef551508ac` |
| `a16_a19_delta_vs_cand_a_v2.patch` | `aae0d056b65597db48fc6c82d19df91df1e1673b6e9e4cfe93173e1c95e81436` |
| `test_a19_backoff_host.cpp` | `f675a31e3618ed08dfd796d979174e9ac9c7ce15be3e8538dc149c994e01b04b` |

## Diffstat (`a16_a19_delta_vs_cand_a_v2.patch`)

```text
 control-plane/src/ffi.rs                 | 625 ++++++++++++++++++++++++++++++-
 kernels/runtime/src/runtime_internal.hpp |   8 +-
 kernels/runtime/src/spec.cpp             |   4 +
 kernels/runtime/tests/test_runtime.cpp   |  98 +++++
 4 files changed, 727 insertions(+), 8 deletions(-)
```

Production code changes are 20 insertions and 8 deletions across three files (`ffi.rs`, `runtime_internal.hpp`, `spec.cpp`). The remaining lines are deterministic regression tests.

## Summary of Changes

### 1. A16 Rolling `SessionHasher` Reuse (`control-plane/src/ffi.rs`)

- Removed the unused `session_state_hash` production import at `control-plane/src/ffi.rs:24` (kept `pub fn session_state_hash` in `session.rs`, where it is still tested and exported).
- In `EngineWorker::admit_pending` (`ffi.rs:3004-3029`), declared `let mut verified_hasher: Option<SessionHasher> = None;` inside the per-job loop. On parked-session lookup, it builds one `SessionHasher`, extends `&request.input_tokens[..prefix_len]`, checks `hasher.hash() == parked.state_hash`, and stores `Some(hasher)` only on an exact match.
- At `ffi.rs:3196-3203`, reuses `verified_hasher` when present and extends only `&request.input_tokens[hasher.len() as usize..]` (avoiding the second pass over 409,472 prior tokens). On any miss (prefix mismatch, scope mismatch, equal-length prompt, non-empty images, missing parked entry), it constructs a fresh `SessionHasher::new(request.scope_hash)` and hashes the full input.
- Because `blake3::Hasher::finalize(&self)` borrows immutably without altering internal state, the rolling hash is byte-identical to hashing the full prompt from scratch.
- A16 measured this change at -1.406 / -1.398 ms process CPU per matching resumed request (-11.2 ms modeled across 8 serialized admissions) in its isolated host study. No live runtime benchmark was run in this task.
- Added two Rust unit tests exercising `EngineWorker::admit_pending` directly:
  - `parked_resume_reuses_rolling_session_hash_across_boundaries`: checks byte-identical final hash and length across `(prefix_len, ext_len)` pairs `(0, 16)`, `(1023, 128)`, `(1024, 1)`, `(1024, 128)`, `(1025, 128)`, `(409_472, 128)`, and `(409_600, 128)`.
  - `parked_resume_fallbacks_hash_fresh_without_state_leak`: checks token-1023 prefix mismatch, scope mismatch, equal-length prompt, non-empty images (with mock `set_seq_images_scoped`), revoked API key (fails with `BackendError::KeyRevoked` before removing the parked session), and four back-to-back admissions in a single `admit_pending` call.

### 2. A19 Suffix Backoff Enforcement (`kernels/runtime/src/runtime_internal.hpp`, `kernels/runtime/src/spec.cpp`)

- Root cause: `SeqState::draft_cap` returned `active <= max_active ? kSpecMaxDrafts : 16u` for `suffix_hit` before checking `backed_off()`. Even after three zero-accept rounds triggered backoff, suffix proposals stayed pinned at 16 drafts per round for all remaining rounds.
- Fix in `runtime_internal.hpp:645-663`: compute `probe_due = backoff_steps % kDraftProbeSteps == kDraftProbeSteps - 1` and, inside `if (suffix_hit)`, return `probe_due ? 1u : 0u` when `backed_off()` is true. Non-suffix (`!suffix_hit`) learned-draft rules stay identical, including returning `0u` whenever `active > max_active` even on a probe step.
- Fix in `spec.cpp:1090-1097`: when `plan_drafts` sets `pending_draft_count` to `0` on a suffix hit (backed off outside a probe step), clear `s->pending_q_deterministic = s->suffix_hit = false` and `continue` so `SeqState` carries no stale suffix flags with zero drafts.
- Recovery and burst preservation: genuine file-editing bursts (`emitted > 1`) keep `reject_streak == 0` and full `16u` drafts at `active = 8` (or `kSpecMaxDrafts` at `active <= max_active`). When backed off, the stream waits 3 cooldown steps (`0` drafts) and issues one `1`-draft recovery probe every `kDraftProbeSteps` (4) steps; a single accepted probe (`observe(2, 2)`) clears `reject_streak` and immediately restores `16u` drafts on the next step. If the stream came from deep backoff (`ema_accept` decayed near `1.0`), a single subsequent miss drops `ema_accept` below `kDraftBackoffEma` (`1.25f`) and re-enters backoff immediately.
- Sampled RNG and lossless parity check (`temperature > 0`): verified against `forward.cpp:484-510, 2604, 2629-2633, 2675` and `runtime_internal.hpp:671-677`. Suffix verification uses `SpecVerifyMode::OneHot` (when `count > 1`) or plain single-token sampling (when `count == 1`). Both seed RNG from `(sp.seed, plan.step_id, s->seq_id, s->emitted + r)`, completely independent of proposed draft count. `verify_drafts` continues to skip `suffix_stats.trim` when `sp.temperature > 0.f`, while `draft_cap` still throttles repeated wrong suffix offers. No RNG step boundaries or sampling distributions change.
- Added `test_suffix_backoff_a19()` in `kernels/runtime/tests/test_runtime.cpp` (invoked from `main()`), and standalone host test `test_a19_backoff_host.cpp` (embedding `SuffixStats`, `backed_off`, `observe`, `draft_cap`, and `verify_drafts` verbatim from patched `runtime_internal.hpp`).

## Verification Logs (Pinned to CPU 10)

### Unpatched A19 Red Reproduction (`g++ 16.2.1`, `-std=c++20 -O2 -Wall -Wextra -Werror`)

```text
round=0 n=128 backed_off=0 cap=16 offer=16 first=900
round=1 n=128 backed_off=0 cap=16 offer=16 first=901
round=2 n=128 backed_off=0 cap=16 offer=16 first=902
round=3 n=128 backed_off=1 cap=16 offer=16 first=903
round=4 n=128 backed_off=1 cap=16 offer=16 first=904
round=5 n=128 backed_off=1 cap=16 offer=16 first=905
round=6 n=118 backed_off=1 cap=16 offer=16 first=906
round=7 n=91 backed_off=1 cap=16 offer=16 first=907
round=8 n=64 backed_off=1 cap=16 offer=16 first=908
round=9 n=37 backed_off=1 cap=16 offer=16 first=909
unpatched_total_drafts=160
```

### Patched `test_a19_backoff_host.cpp` (`g++ 16.2.1` and `clang++ 23.1.8`, `-std=c++20 -O2 -Wall -Wextra -Werror`)

Both compilers exited 0 with zero warnings and identical output:

```text
round=0 n=128 backed_off=0 offer=16 suffix_hit=1
round=1 n=128 backed_off=0 offer=16 suffix_hit=1
round=2 n=128 backed_off=0 offer=16 suffix_hit=1
round=3 n=128 backed_off=1 offer=0 suffix_hit=0
round=4 n=128 backed_off=1 offer=0 suffix_hit=0
round=5 n=128 backed_off=1 offer=0 suffix_hit=0
round=6 n=118 backed_off=1 offer=1 suffix_hit=1
round=7 n=91 backed_off=1 offer=0 suffix_hit=0
round=8 n=64 backed_off=1 offer=0 suffix_hit=0
round=9 n=37 backed_off=1 offer=0 suffix_hit=0
a19_total_drafts=49 post_backoff_drafts=1
test_a19_backoff_host: all checks passed
```

Draft reduction on the 10-round false-suffix storm: `160 -> 49` total drafts (-111, -69.4%), and `112 -> 1` drafts after backoff triggered (-111, -99.1%).

### Rust Checks (`rustc 1.100.0`, `cargo 1.100.0`)

Commands run in the temp extract under `nice -n 19 ionice -c 3 taskset -c 10`:

- `cargo fmt --check`: exit 0
- `cargo clippy --offline --all-targets -- -D warnings`: exit 0, `Finished dev profile [unoptimized + debuginfo] target(s) in 2.27s`
- `cargo test --offline --lib`: exit 0, 0 warnings

```text
running 95 tests
test ffi::tests::parked_resume_fallbacks_hash_fresh_without_state_leak ... ok
test ffi::tests::parked_resume_reuses_rolling_session_hash_across_boundaries ... ok
test result: ok. 95 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.40s
```

Hoisting `let mut verified_hasher: Option<SessionHasher> = None;` outside the `while` loop in `admit_pending` was also tested and rejected by Rust itself (`error[E0382]: use of moved value: verified_hasher`), providing a compile-time guarantee against cross-job state leaks in addition to the runtime test.

### Verbatim Host-Test Sync Check

Checked `test_a19_backoff_host.cpp` against the patched temp extract:
- `SuffixStats`: verbatim match (`True`)
- `backed_off` / `observe` / `draft_cap`: verbatim match (`True`)
- `verify_drafts`: verbatim match (`True`)
- `ngram_draft`: identical logic (one inline comment omitted in the standalone harness)

### Zero-Fuzz Patch Roundtrip (Fresh `db0143ab` + `cand_a_v2_overlay_vs_b8.patch`)

- `git apply --check` forward: exit 0
- `git apply` forward: exit 0
- `git apply --check -R` reverse: exit 0
- `git apply -R` reverse: exit 0, clean working tree
- `patch -p1 --fuzz=0 --forward --dry-run` and apply: exit 0
- `patch -p1 --fuzz=0 --reverse --dry-run` and apply: exit 0, clean working tree

## Red-Flag & Litter Scans

- `perf_redflag_scan.py` (uncommitted diff vs `cand-a-v2`): `No red flags found.`
- `perf_redflag_scan.py --files a16_a19_delta_vs_cand_a_v2.patch`: 1 CHECK hit (`LOGGING_IN_PATH`) at line 816 on `std::printf("runtime_tests: all checks passed\n");`. Verdict: **False positive** (pre-existing context line in `kernels/runtime/tests/test_runtime.cpp`, not added by this patch).
- `find_litter.py` (uncommitted diff vs `cand-a-v2`): `Total candidates: 0.`
- PII / local path / IP / hostname / dash scan across `a16_a19_delta_vs_cand_a_v2.patch`, `test_a19_backoff_host.cpp`, and `REPORT.md`: clean.

## Four-Dimensional Performance Contract Status

- **TTFT (cold / warm / queued):** A16 targets warm parked-session admission CPU (-1.40 ms/request isolated host saving in A16; up to -11.2 ms modeled for 8 serialized admissions). Not yet measured end-to-end.
- **Decode tok/s & ITL p99:** A19 eliminates up to 111 wasted wrong suffix verification rows across a 10-round false-suffix storm after backoff triggers. Not yet measured on live GPU/RDMA hardware.
- **Cold prefill tok/s:** Unchanged structurally; not benchmarked.
- **Exact lossless parity (greedy & `temp > 0`):** BLAKE3 rolling hash equivalence verified across boundaries `0, 1023, 1024, 1025, 409472, 409600`; RNG seed formula and `verify_drafts` sampled behavior verified by source inspection and host test. Live greedy + sampled end-to-end parity remains pending.

## Pending Before Merge or Any Target Push

1. **`hipcc` build and `test_runtime` execution:** prohibited in this environment. Needs a full dev/build-machine build targeting the cluster GPU arch and execution of `test_runtime` (including the new `test_suffix_backoff_a19()`).
2. **Independent review:** required before merging or pushing anything to cluster nodes.
3. **End-to-end hardware qualification:** A/B benchmark gate and live greedy/sampled parity check covering the four-dimensional contract.
