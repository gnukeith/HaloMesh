[Local workflow details omitted.]

**Verdict: `APPROVE` for Track 4 Stage-1 tracked integration readiness.**

Every Blocking and Should-Fix finding from both independent v1 reviews (`LN-REV-TRACK4-PROTO` by an independent reviewer and `LDU-REV-TRACK4-PROTO` by independent review) is closed and verified at Level 4 under Clang ASan+UBSan on CPU 1. The v2 suite passes `6,784,540` checks with zero leaks and zero warnings across GCC `-O2 -Werror`, Clang UBSan, Clang ASan+UBSan, and strict warning flags (`-Wpedantic -Wshadow -Wsign-conversion -Wcast-qual -Wundef -Werror`) on both GCC and Clang. An independent adversarial probe suite (`97,031` assertions under Clang ASan+UBSan) confirmed 3-rank commit atomicity, wire `ids` flip rejection with zero rank divergence, `uint64_t` overflow safety, `GStatus::NonFinite == 10 == HM_ENGINE_E_NONFINITE`, fail-closed `g_index` flag/status validation, lease-token auth on `release_reader`, `m.live = false` on `pending_reclaim`, `O(1)` 128-bit hierarchical Bresenham parity against a `__uint128_t` oracle, and full `112/112 B` zeroization of `Sha256` on destruction.

There are **zero Blocking findings**. Four small non-blocking hardening items are listed in Section 5 to fold directly into the Stage-1 tracked PR (most notably clamping an oversized `std::vector::reserve` inside the test-only `reference_replicated_g_shortlist` helper and validating `frames` before reserving inside `merge_g_index_frames`).

---

## 1. What Changed in v2 and Why

[Local workflow details omitted.]

| File | What Changed in v2 | Why | Lines | Pinned SHA-256 (Start == End == Pinned) |
|---|---|---|---:|---|
| `obl_tp2_page_router.hpp` | Aligned `GStatus::NonFinite = 10`; added `is_known_g_status`/`normalize_g_status`; replaced `O(period)` SWRR with `O(1)` 128-bit hierarchical Bresenham (`mul_div_ceil` + `owner_for_offset`); widened page/block math to `uint64_t` with pre-alloc overflow and `lp < pages.size()` guards; added monotonic lease-token auth on `acquire_reader`/`release_reader`; set `m.live = false` on `pending_reclaim`; switched `g_index` codec to explicit little-endian; tightened `merge_g_index_frames` flag/count rules; cleared outputs on error; scoped `session_owner_counts` to `SessionBinding` | Closes ABI collision (`NonFinite`), `uint32_t` wraparound OOB crash, contradictory `g_index` fail-open, unauthorized reader release, dead `pending_reclaim` invariant check, host-endian codec, and partial output leaks | 1,262 | `fb5429488bdfdbbb7e2ea81d8d85ebdea327ded1c8b66b667eb56c3827b3203a` |
| `obl_tp2_verifier.hpp` | Added `accepted_ids[kMaxDraftDepth]` to `CommitStreamPlan`; split 3-rank commit into pure read-only `validate_commit(...)` and infallible `commit_validated(...)` + `abort_tentative()`; aligned `Rank2ProposerPeer` active stream tracking (`init(v, streams)` + `has_staged`) with Rank 1; added `normalize_engine_status`, duplicate `stream_id`, OOV `emitted_token`, and sentinel checks; guarded `anchor_pos + i` overflow; removed unused `p_kv_pairs`/`boundary_hidden_tags`; cleared `out_probs` on error | Closes split-brain non-atomic 3-rank commits, silent rank divergence on wire `ids` flip, active-stream count mismatch, and `kv_pos` wraparound | 975 | `1d9c703511b2ef79d3a035c06ae4f3184526227fc13b172d562cfc0b90828b11` |
| `obl_tp2_parking_mac.hpp` | Zeroized `Sha256::state_` and `buf_` in `~Sha256()` and `final()` (with `reset()` for clean reuse); zeroized `hk` in `hmac_sha256`; returned `bool` from `Sha256::update` and rejected null non-empty buffers; guarded `secure_zero(nullptr, 0)`; fixed `-Wsign-conversion`; clarified exact-length `ParkedHeader` comment | Closes key-material lifetime gap, silent null-skip hazard, compiler warning, and doc/code mismatch | 372 | `f5875fbb6b499f3b0ad83eeac273bcf01f1c7280799e92f516cf3610aa9ba05d` |
| `test_obl_tp2_proto.cpp` | Added `test_review_regressions_v2()` plus exhaustive all-byte parking tamper tests (including `pending_token`, `rng_state`, and `0 B` payload), `Sha256::final()` reuse checks, O(1) Bresenham edge tests, and unauthorized `release_reader` tests (`6,784,540` total checks) | Regression-locks every Blocking and Should-Fix closure from both v1 reviews | 1,489 | `220c5ed5f3288b350423c7464a3298a6905622386c83122e257c11fa9d40ef6d` |

---

## 2. Integrity, Permissions, and Build Matrix (CPU 1)

- **Target directory:** `/workspace/HaloMesh-DSpine-study-20261228/lab/track4-obl-tp2-proto-v2/` (read-only throughout).
- **Permissions:** Verified directory `0555` and all 6 files `0444` at both start and end of review.
- **SHA-256 verification:** `4/4` pinned source digests matched `START == END == PINNED`, and `sha256sum -c SHA256SUMS` returned `OK` on all 5 entries at end of review.
- **Toolchain (pinned via `taskset -c 1`):** GCC `16.2.1 20261029`, Clang `23.1.8`. All scratch binaries were compiled inside `/tmp/rev-t4v2-a/` and removed before finalizing.

| Check | Compiler & Flags | Exit | Result |
|---|---|---:|---|
| GCC Release (strict FP) | `g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` | 0 | `6,784,540` checks passed (`0.55s` user, `648,308 KB` max RSS) |
| Clang UBSan | `clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=undefined -fno-sanitize-recover=all` | 0 | `6,784,540` checks passed |
| Clang ASan+UBSan | `clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all` (`detect_leaks=1:halt_on_error=1`) | 0 | `6,784,540` checks passed, `0` leaks |
| GCC strict warnings | `g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wsign-conversion -Wcast-qual -Wundef -Werror -fsyntax-only` | 0 | `0` warnings |
| Clang strict warnings | `clang++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wsign-conversion -Wcast-qual -Wundef -Werror -fsyntax-only` | 0 | `0` warnings |
| Independent adversarial probe (ASan+UBSan) | `clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all` | 0 | `97,031` independent assertions passed, `0` leaks |

---

## 3. Verification of Prior Blocking & Should-Fix Closures (`LN-REV-TRACK4-PROTO` & `LDU-REV-TRACK4-PROTO`)

All prior findings were re-tested with fresh adversarial probes compiled against the locked v2 headers under Clang ASan+UBSan:

| Prior Finding | Status | Level-4 Verification Evidence |
|---|---|---|
| **independent reviewer Blocking #1 / separate review B2**: Non-atomic 3-rank commit, validate-while-mutating `apply_commit`, Rank-1/Rank-2 `active_streams` mismatch, duplicate `stream_id`, OOV `emitted_token` | **CLOSED** | Confirmed pure `const noexcept` `validate_commit(...)` on Ranks 0/1/2 (`obl_tp2_verifier.hpp:592-629, 689-737, 777-817`) runs before `commit_validated(...)` (`:961-970`). Adversarial probes verified: `2/4` active streams commit atomically; Rank-2 missing stream, extra staged stream, depth mismatch (`1` vs `2`), and draft-token mismatch on stream 1 all abort with `EngineStatus::Protocol` leaving `r0`, `r1`, `r2` committed histories identical and tentative state empty; direct malformed `apply_commit` (partial overflow, dup `stream_id`, OOV `emitted_token`, `has_emitted=2`, dirty tail sentinel, raw status `999`) leaves committed state untouched; empty `valid_count=0` frame fails closed with `Protocol`; `NonFinite` wire status propagates while clearing tentative state. |
| **separate review B1**: Valid-range wire `ids` flip silently diverges commits across ranks | **CLOSED** | `CommitStreamPlan::accepted_ids` (`obl_tp2_verifier.hpp:459-460`) binds every accepted token ID across all 3 ranks. Adversarial probes flipping wire `ids` at depth 0 (`0 -> 1`) and depth 1 (`2 -> 0`) on accepted steps return `EngineStatus::Protocol` with zero committed mutation on any rank. (See Should-Fix #3 below for an optional zero-byte hardening on rejected-step flips.) |
| **independent reviewer Blocking #2 / separate review S1**: `uint32_t` wraparound in `pages_for_tokens`, `n_blocks`, `anchor_pos + i`; pre-alloc overflow in `create`; missing `lp < pages.size()` bounds | **CLOSED** | Verified `uint64_t` math in `pages_for_tokens` (`:757-760`), `tokens_in_page` (`:762-766`), `page_start` (`:1004`), and `n_blocks_u64` (`:1199-1201`); pre-allocation `size_t` overflow guards in `SingleOwnerPageRouter::create` (`:181-202`); `needed_pages_u64 > total_free` checked before allocating owner schedule (`:255-259`); `st.pages.size() == pages_for_tokens(st.seq_len)` enforced in `verify_inverse_bijection()` (`:533`); `lp < st->pages.size()` and handle bounds guarded across read/write/append/gather/index methods; `next_tokens.size() > UINT32_MAX - anchor_pos` guarded in `build_p_catchup_pairs` (`obl_tp2_verifier.hpp:483`). All v1 wraparound repros now return `Capacity` or `Invalid` cleanly with zero crashes. |
| **independent reviewer Blocking #3**: `merge_g_index_frames` accepts `OwnsPinnedBlock \| EmptyOwner` with `valid_count=0`, leaks raw status `999`, `GStatus::NonFinite = 3` collides with `HM_ENGINE_E_ABI = 3` | **CLOSED** | Verified against tracked `kernels/include/halomesh_engine.h:40` and `control-plane/src/ffi.rs:97`: `HM_ENGINE_E_NONFINITE = 10 == static_cast<uint32_t>(GStatus::NonFinite)`. Confirmed `is_known_g_status`/`normalize_g_status` normalize raw `999` to `GStatus::Invalid` in encode, decode, and merge; `merge_g_index_frames` (`:1100-1104`) rejects `OwnsPinnedBlock \| EmptyOwner`, `OwnsPinnedBlock` with `0`, `flags == 0` with `0`, `EmptyOwner` with `> 0`, unknown flag bit `1<<2`, duplicate `rank_id`, duplicate `global_id`, and `-0.0f` in sentinel slots; out-of-order rank frames `(2, 0, 1)` and `seq_len == 0` all-empty frames work; 200-trial randomized parity oracle matched bit-for-bit. |
| **separate review S2**: Unauthenticated `release_reader` and unscoped `session_owner_counts` | **CLOSED** | `acquire_reader` (`:422-439`) issues a monotonic `uint64_t` token mapped to `{handle, binding}` in `active_readers_`; `release_reader` (`:441-463`) enforces exact handle, tenant, model, session, generation, and token match, working across `release_session` while `pending_reclaim == true`. Adversarial multi-reader test verified swapped tokens between forked sessions fail with `AuthMismatch`, out-of-order valid release reclaims only when `in_flight_readers` hits `0`, and 500-op randomized lifecycle fuzz maintained `verify_inverse_bijection() == true` at every step with 100% slot recovery. `session_owner_counts` now requires `SessionBinding`. |
| **independent reviewer Should-Fix #1**: `release_page_ref` left `m.live = true` on `pending_reclaim` | **CLOSED** | `release_page_ref` (`:786-787`) sets `m.live = false; m.pending_reclaim = true;`. `verify_inverse_bijection()` (`:573-582`) rejects `m.pending_reclaim` inside `if (m.live)` so the `else if (m.pending_reclaim)` branch actively enforces `refcount == 0 && in_flight_readers > 0`. |
| **independent reviewer Should-Fix #2 / separate review S3**: Incomplete `Sha256`/`hmac_sha256` zeroization, `-Wsign-conversion`, `update(nullptr, len)`, `final()` reuse, missing `pending_token`/`rng_state` tamper tests | **CLOSED** | Placement-new raw-buffer test confirmed `~Sha256()` zeroes all `112/112` bytes of `Sha256` (`state_` + `buf_` + counters); `final()` zeroes `state_`/`buf_` and calls `reset()`; `hmac_sha256` zeroes `hk` for `> 64 B` keys and rejects null non-empty segments; `secure_zero(nullptr, ...)` is safe; NIST 1,000,000 `'a'` SHA-256 and RFC 4231 TC7 match exact digests; `test_obl_tp2_proto.cpp` flips every byte of `144 B` and `136 B` (`0 B` payload) images including `pending_token` (`80..83`) and `rng_state` (`88..95`); `0` warnings under `-Wsign-conversion -Werror`. |
| **independent reviewer Should-Fix #3 / separate review S4**: `O(period)` SWRR lookup, host-endian `g_index` codec, unused `Rank1ProposerHost` fields, `Invalid` on OOB `global_pos`, partial output clears | **CLOSED** | `FixedInterleaver` uses `O(1)` 64x64->128-bit `mul_div_ceil` + `owner_for_offset`, verified against an independent `__uint128_t` oracle over 200 random ratios (exact period sums `(w0, w1, w2)`), 5,000 random indices at `total = INT64_MAX/2`, and `UINT64_MAX` extremes while preserving ~42.8% Rank-0 `S=1` balance. `gindex_codec` uses explicit little-endian helpers with zero struct `memcpy`. `p_kv_pairs` and `boundary_hidden_tags` have `0` remaining hits. `gather_kv_rows_ordered`, `decode_g_index_frame`, `read_kv_row`, `create_session`, `compute_softmax_row`, and `verify_parked_session` clear outputs on error. `write_token`/`read_score`/`read_kv_row` return `GStatus::Invalid` for `global_pos >= seq_len`. |

---

## 4. Blocking Findings

None. All Stage-1 prototype gates pass.

---

## 5. Should-Fix / Stage-1 Tracked Integration Hardening (Non-Blocking)

Fold these four small cleanups directly into the Stage-1 tracked integration PR:

1. **`obl_tp2_page_router.hpp:1229` (`reference_replicated_g_shortlist`) & `:1084` (`merge_g_index_frames`): Unbounded `reserve()` before clamping/validation (Level 4, reproduced `std::bad_alloc` under `ulimit -v 4 GiB`)**
   - Failure scenario:
     - In `reference_replicated_g_shortlist` (`:1229`), `entries.reserve(peaks.size() * block_tokens)` does not clamp against `scores.size()`. The new regression test `test_obl_tp2_proto.cpp:1398` passes `block_tokens = UINT32_MAX` for a 2-float vector, causing `entries.reserve(4294967295)` (a `34.36 GiB` virtual reservation). It only passes on hosts with large virtual overcommit; running the exact call under `ulimit -v 4194304` (4 GiB) throws `std::bad_alloc` (`probe_reserve exited 2`). Also, lines `:1212` and `:1232` compute `std::min(start + block_tokens, n)` in 32-bit unsigned arithmetic, which can wrap if `n` approaches `UINT32_MAX`.
     - In `merge_g_index_frames` (`:1084`), `merged.reserve(size_t(kWorldSize) * expected_k)` executes before checking `f.scores.size() == expected_k` (`:1096`). Passing a bogus `expected_k = 1u << 30` with empty frames throws `std::bad_alloc` (`probe_merge_k exited 2`) instead of returning `GStatus::Invalid`.
   - Suggested fix: In `reference_replicated_g_shortlist`, clamp the reserve to `scores.size()` (checking overflow on `peaks.size() * size_t(block_tokens)`) and widen `start + block_tokens` to `uint64_t`. In `merge_g_index_frames`, validate frame headers/sizes first (or pass once to sum `valid_count`), then `merged.reserve(total_valid_count)`.

2. **`obl_tp2_page_router.hpp:422-439` (`acquire_reader`): Same-tenant unrelated-session handle lease (Level 4, reproduced)**
   - Failure scenario: Cross-tenant and cross-model isolation is fully enforced (`m.tenant_id != binding.tenant_id || m.model_digest != binding.model_digest`), but within the same tenant + model, an unrelated session B (`session_id = 201`) can pass session A's (`session_id = 200`) `PageHandle` to `acquire_reader(b, ha, tok)` and get `GStatus::Ok`, pinning A's page after A ends.
   - Suggested fix: Add an `O(1)` session-page membership check inside `acquire_reader`: `if (m.logical_page >= st->pages.size() || st->pages[m.logical_page] != h) return GStatus::AuthMismatch;`. Because `fork_session` preserves logical page indices (`verify_inverse_bijection()` checks `m.logical_page == lp`), this permits forked sessions while blocking unrelated same-tenant sessions.

3. **`obl_tp2_verifier.hpp:369-428, 579-590, 893-957` (Rejected-step wire `ids` flip defense-in-depth, Level 4, reproduced)**
   - Behavior observed: `accepted_ids` in `CommitStreamPlan` strictly prevents silent rank divergence. When a wire `ids` flip (`0 -> 1`) occurs at step `j = 0` and causes step `0` to **reject** (`accepted_count = 0`), Ranks 0, 1, and 2 still commit the exact same correction token (`status=0, r0=r1=r2=[2]`, zero divergence), because `RejectionRequest` does not echo the rejected `draft_id` to Rank 1. As v2's `REPORT.md` notes, RDMA ICRC32/transport framing protects wire integrity on the fabric.
   - Suggested fix: Reuse the existing 4-byte `reserved` slot in `RejectionRequest` (`obl_tp2_verifier.hpp:401`) to carry `rejected_draft_id` and check `req.rejected_draft_id == d.draft_ids[req.step_j]` inside `Rank1ProposerHost::handle_rejection` (`:579-590`). Zero extra wire bytes, and application-layer validation now catches wire `ids` flips on rejected steps too.

4. **Minor Stage-1 integration nits:**
   - `commit_validated(...) noexcept` (`obl_tp2_verifier.hpp:631, 739, 819`) calls `std::vector::push_back`, which can allocate and trigger `std::terminate` on OOM; in Stage-1 tracked code, back `committed_tokens` with pre-allocated fixed-capacity buffers so Phase 2 is strictly allocation-free on the hot path.
   - `fork_session` (`obl_tp2_page_router.hpp:302`) leaves `out_binding` untouched on failure (unlike `create_session:247`, which clears `out_binding = {}` on entry). Clear `out_binding = {}` at the top of `fork_session`.
   - Keep the existing Stage-1 integration items already listed in v2 `REPORT.md`: enforce `rank_id == 0 => p_page_count == 0`, enforce a `>= 32 B` session key minimum on production parking, strip `O_DIRECT` 4 KiB padding before calling `verify_parked_session`, and key sessions by `(tenant_id, session_id)` in control-plane.

---

## 6. Security Coverage & Red-Flag Scan Accounting

### Security Audit Coverage
- **Depth:** Full code and protocol re-audit across 100% of v2 headers (`2,609` header LOC) and tests (`1,489` test LOC), plus line-by-line v1-to-v2 diff inspection.
- **Entry points enumerated and reviewed (56/56):**
  - `obl_tp2_page_router.hpp` (25/25): `is_known_g_status`, `normalize_g_status`, `FixedInterleaver::{owner_for_index, owner_for_offset, schedule}`, `SingleOwnerPageRouter::{create, create_session, write_token, fork_session, reserve_cow_tail, append_token, acquire_reader, release_reader, release_session, read_score, read_kv_row, session_owner_counts, verify_inverse_bijection, build_rank_g_index_frame, gather_kv_rows_ordered}`, `encode_g_index_frame`, `decode_g_index_frame`, `merge_g_index_frames`, `reference_replicated_g_shortlist`, `build_sorted_union_ids`.
  - `obl_tp2_verifier.hpp` (22/22): `normalize_engine_status`, `encode_proposal_frame24`, `decode_proposal_frame24`, `sharded_softmax_prob`, `compute_softmax_row`, `compute_greedy_argmax`, `validate_prob_row`, `accept_token`, `sample_unnormalized_cdf`, `compute_correction_token`, `encode_rejection_request`, `decode_rejection_request`, `encode_correction_reply`, `decode_correction_reply`, `build_p_catchup_pairs`, `Rank1ProposerHost::{stage_and_encode, handle_rejection, validate_commit, apply_commit}`, `Rank2ProposerPeer::{stage_draft_ids, validate_commit, apply_commit}`, `Rank0Verifier::{validate_commit, verify_round}`.
  - `obl_tp2_parking_mac.hpp` (9/9): `secure_zero`, `constant_time_equal`, `Sha256::{update, final, hash}`, `hmac_sha256`, `hmac_sha256_simple`, `seal_parked_session`, `verify_parked_session`.
- **Skipped checklists:** Web/XSS/CSRF/SQL/SSRF/cloud/IaC sections do not apply (zero-dependency C++20 host library, no sockets, shells, or filesystem I/O).

### Red-Flag & Hygiene Scans (All Hits Accounted For)
- **`find_litter.py --all` (4 source files):** `0` candidates.
- **Unused symbol check (`p_kv_pairs`, `boundary_hidden_tags`, `NonFinite = 3`):** `0` hits.
- **Privacy / PII / secrets / em-dash / non-ASCII / TODO scan (4 source files + `SHA256SUMS`):** `0` hits.
- **`ml_redflag_scan.py --files <4 files>`:** `24` hits (`0 HIGH`, `24 CHECK` `NAN_MASK` across `obl_tp2_page_router.hpp:853` and `obl_tp2_verifier.hpp:133, 187, 206, 207, 211, 224, 230, 232, 240, 243, 249, 256, 271, 287, 290, 300, 318, 319, 324, 350, 368, 396, 423`):
  - **All 24 CHECK hits Justified:** Every hit is an explicit fail-closed `!std::isfinite(...)` guard returning `false`, `GStatus::NonFinite`, `EngineStatus::NonFinite`, or `EngineStatus::Protocol` (or `0.0` inside `sharded_softmax_prob`, checked by `compute_softmax_row`). Zero NaNs are masked, replaced, or swallowed.
- **`perf_redflag_scan.py --files <4 files>`:** `13` hits (`1 HIGH`, `12 CHECK`):
  - `obl_tp2_page_router.hpp:1184` (`HIGH DEBUG_BUILD`): **False positive** (regex matched comment `// Reference replicated-G dense top-K ...`, no build flag).
  - `obl_tp2_parking_mac.hpp:31, 37` (`CHECK ATOMIC_OR_VOLATILE`): **Justified** (`volatile` in `secure_zero` and `constant_time_equal` on cold disk-parking paths prevents dead-store elimination and constant-time optimization shortcuts).
  - `test_obl_tp2_proto.cpp:27, 187, 328, 532, 610, 716, 1053, 1227, 1473, 1487` (`CHECK LOGGING_IN_PATH`): **Justified** (unit-test runner stdout/stderr reporting only, not in any header or hot path).

---

## 7. What Was Not Verified (Out of Scope for Host Prototype v2)

- No `hipcc`, GPU kernel, RDMA (`libibverbs`), NVMe `io_uring`, or cluster-node execution was performed.
- Four-dimensional performance gates (TTFT, decode tok/s + ITL p99, cold prefill tok/s, real-weight greedy and `T > 0` parity) and real device allocator high-water marks remain unverified until Stage-1 tracked integration and hardware benchmarking.

---

## 8. Cleanup Verification

- Deleted `/tmp/rev-t4v2-a/` and verified absence (`CLEANUP_OK: /tmp/rev-t4v2-a deleted`).
- Re-verified target directory remains read-only (`0555`/`0444`) with identical SHA-256 digests (`4/4` `START == END == PINNED`, `sha256sum -c SHA256SUMS` returned `OK` on `5/5` entries).
- Zero tracked files modified; `work/review-track4-proto-v2-a/REPORT.md` is the only file written.
