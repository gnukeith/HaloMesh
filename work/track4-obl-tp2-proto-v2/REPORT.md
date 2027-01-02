# Track 4 OBLITERATUS GGUF Host Prototype v2 (`track4-obl-tp2-proto-v2`)

Task: `LH-DEC28`  
Fixes every Blocking and Should-Fix finding from both independent v1 reviews (`LN-REV-TRACK4-PROTO` by an independent reviewer and `LDU-REV-TRACK4-PROTO` by independent review).

## Deliverables and SHA-256 Digests

| File | Lines | SHA-256 |
|---|---:|---|
| `obl_tp2_page_router.hpp` | 1,262 | `fb5429488bdfdbbb7e2ea81d8d85ebdea327ded1c8b66b667eb56c3827b3203a` |
| `obl_tp2_verifier.hpp` | 975 | `1d9c703511b2ef79d3a035c06ae4f3184526227fc13b172d562cfc0b90828b11` |
| `obl_tp2_parking_mac.hpp` | 372 | `f5875fbb6b499f3b0ad83eeac273bcf01f1c7280799e92f516cf3610aa9ba05d` |
| `test_obl_tp2_proto.cpp` | 1,489 | `220c5ed5f3288b350423c7464a3298a6905622386c83122e257c11fa9d40ef6d` |

Read-only v1 sources remain untouched (`0555` directory, `0444` files, `sha256sum -c SHA256SUMS` returned `OK` on all 5 entries).

## Finding-to-Fix-to-Test Mapping

### independent reviewer Blocking Findings (`LN-REV-TRACK4-PROTO`)

| Finding | Fix | Regression Test |
|---|---|---|
| **Blocking #1**: Non-atomic 3-rank commit, validate-while-mutating `apply_commit`, Rank-1/Rank-2 `active_streams` mismatch, missing duplicate `stream_id` and `emitted_token` checks | Added `accepted_ids[kMaxDraftDepth]` (with `kInvalidTokenId` tail sentinels) to `CommitStreamPlan`. Added `normalize_engine_status`. Split commit into pure read-only `validate_commit(...)` on Ranks 0, 1, and 2 plus infallible `noexcept` `commit_validated(...)` and `abort_tentative()`. `verify_round` validates all 3 ranks before mutating any rank. Added `has_staged` tracking on Rank 2 (`init(vocab_size, streams)`), enforced `active_streams <= committed_tokens.size()` across all 3 ranks, rejected duplicate `stream_id`, out-of-vocab `emitted_token`, `has_emitted > 1`, wrong `rollback_len`, and dirty sentinels. Direct `apply_commit` wraps `validate_commit` + `commit_validated`. | `test_review_regressions_v2` sections 2 and 3 (3a-3d): missing stream on Rank 2, valid `active_streams < max_streams` (2 of 4), extra staged stream on Rank 2 (3 vs 2), direct malformed `apply_commit` (`acc=[1,2]`, duplicate `stream_id`, OOV `emitted_token`, dirty sentinel, `has_emitted=2`, status `999`). |
| **Blocking #2**: `uint32_t` wraparound in `pages_for_tokens()`, `n_blocks`, and `build_p_catchup_pairs()`, plus missing `lp < pages.size()` bounds checks | Widened `pages_for_tokens`, `tokens_in_page`, `page_start`, and `n_blocks` to `uint64_t`. Added pre-allocation `size_t` overflow checks for `PageMeta`, `scores_`, and `kv_storage_` in `SingleOwnerPageRouter::create`. Checked `needed_pages_u64 > UINT32_MAX` (`Invalid`) and `needed_pages_u64 > total_free` (`Capacity`) before allocating the owner schedule vector in `create_session`. Enforced `st.pages.size() == pages_for_tokens(st.seq_len)` in `verify_inverse_bijection()`. Added `lp < st->pages.size()`, `!st->pages.empty()`, and handle bounds checks on `write_token`, `append_token`, `read_score`, `read_kv_row`, `gather_kv_rows_ordered`, and `build_rank_g_index_frame`, plus `sorted_ids.size() * kv_row_bytes` overflow check. Added `next_tokens.size() > UINT32_MAX - anchor_pos` guard in `build_p_catchup_pairs`. | `test_fixed_ratios_and_no_dynamic_waterfill` (invalid config overflow + `max_context_tokens == 0`), `test_page_lifecycle_cow_inflight_poison` (`seq_len == 0` create/append), `test_review_regressions_v2` section 4 (`UINT32_MAX` with `page_tokens=128` and `page_tokens=1`, `anchor_pos=UINT32_MAX`, `UINT32_MAX-1`, and `block_tokens=UINT32_MAX`). |
| **Blocking #3**: `merge_g_index_frames` accepted `OwnsPinnedBlock | EmptyOwner` with `valid_count = 0`, leaked raw unknown status `999`, and `GStatus::NonFinite = 3` collided with `HM_ENGINE_E_ABI = 3` | Aligned `GStatus::NonFinite = 10` with `HM_ENGINE_E_NONFINITE = 10` in `kernels/include/halomesh_engine.h`. Added `is_known_g_status` and `normalize_g_status` and applied them in `encode_g_index_frame`, `decode_g_index_frame`, and `merge_g_index_frames`. In `merge_g_index_frames`, rejected `claims_pin && claims_empty`, `claims_empty != (valid_count == 0)`, and `claims_pin && valid_count == 0`. | `test_review_regressions_v2` section 1 (`static_assert` `GStatus::NonFinite == 10`) and section 5 (`OwnsPinnedBlock | EmptyOwner`, `OwnsPinnedBlock` with 0, `flags=0` with 0, `EmptyOwner` with 1, raw status `999` in both `merge_g_index_frames` and `decode_g_index_frame`). |

### independent reviewer Should-Fix Findings (`LN-REV-TRACK4-PROTO`)

| Finding | Fix | Regression Test |
|---|---|---|
| **Should-Fix #1**: `release_page_ref` left `m.live = true` while `m.pending_reclaim = true` | Set `m.live = false; m.pending_reclaim = true;` in `release_page_ref`. Tightened `verify_inverse_bijection()` so the `m.live` branch rejects `m.pending_reclaim`, `m.poisoned`, or `m.refcount == 0`, making the `else if (m.pending_reclaim)` branch active. Also rejected `m.pending_reclaim` in read/write/gather/index methods. | `test_page_lifecycle_cow_inflight_poison`: asserts `m0->pending_reclaim && !m0->live && !m0->poisoned && m0->in_flight_readers == 1` and `verify_inverse_bijection()`. |
| **Should-Fix #2**: Incomplete `Sha256`/`hmac_sha256` zeroization, `-Wsign-conversion` warning on `buf_[56 + i]`, and test blind spot on `pending_token` / `rng_state` / `0 B` payload | Guarded `if (!ptr || len == 0) return;` in `secure_zero`. Zeroized `state_` and `buf_` in `~Sha256()` and `final()` (calling `reset()` in `final()` for clean reuse). Zeroized `hk` in `hmac_sha256` for `key_len > 64`. Changed loop index to `size_t i` in `Sha256::final()`. Updated `ParkedHeader` comment to match strict exact-length `verify_parked_session`. | `test_parking_hmac_and_vectors`: flips every single byte `0..image.size()-1` on both `144 B` (including `pending_token` bytes `80..83` and `rng_state` bytes `88..95`) and `136 B` (`0 B` payload) images, checks `Sha256::final()` reuse, and passes `-Wpedantic -Wshadow -Wsign-conversion -Wcast-qual -Wundef -Werror` on GCC and Clang. |
| **Should-Fix #3**: `O(period)` SWRR lookup, host-endian `g_index` codec, unused `Rank1ProposerHost` members, `AuthMismatch` on `global_pos >= seq_len` | Replaced `O(period)` SWRR scan in `FixedInterleaver` with `O(1)` portable 64x64->128-bit hierarchical Bresenham (`mul_div_ceil`), preserving exact per-period rank counts and ~42.8% Rank-0 balance at `S=1`; added overflow-safe `owner_for_offset`. Added `gindex_codec::{put_u32_le, get_u32_le, put_f32_le, get_f32_le}` with zero raw struct `memcpy` and clear-on-error in `decode_g_index_frame` (and `build_rank_g_index_frame`). Deleted unused `Rank1ProposerHost::{p_kv_pairs, boundary_hidden_tags}`. Returned `GStatus::Invalid` for `global_pos >= st->seq_len` in `write_token`, `read_score`, and `read_kv_row` (while keeping `AuthMismatch` for bad bindings). Cleared `out_probs` on error in `compute_softmax_row`. | `test_fixed_ratios_and_no_dynamic_waterfill` (prefix balance, exact S8/S16 totals, `10^15` weights, `2^60` upper-limb check, zero-weight ratios, `owner_for_offset`), `test_review_regressions_v2` section 5 (LE wire byte check and decode error clear), `test_page_lifecycle_cow_inflight_poison` (`Invalid` on OOB `global_pos`). |

### independent review Findings (`LDU-REV-TRACK4-PROTO`)

| Finding | Fix | Regression Test |
|---|---|---|
| **B1**: Valid-range proposal `ids` wire flip silently diverged commits across ranks | Bound verified `accepted_ids` (plus `kInvalidTokenId` sentinels) inside `CommitStreamPlan`; Ranks 1 and 2 verify exact match against local staged draft IDs during `validate_commit` before any rank commits. | `test_review_regressions_v2` section 2 (V=2, k=1, wire byte id flip `0 -> 1` with valid `q=0.5` returns `Protocol` and leaves all 3 ranks empty). |
| **B2**: Non-atomic Rank-1 to Rank-2 commit and mutate-before-validate in `apply_commit` | Same two-phase `validate_commit` / `commit_validated` / `abort_tentative` fix as independent reviewer Blocking #1. | `test_review_regressions_v2` section 3 (3a-3d). |
| **S1**: Router `u32` overflow and missing `lp` bounds checks | Same fix as independent reviewer Blocking #2. | `test_review_regressions_v2` section 4. |
| **S2**: Unauthenticated `release_reader` (and `session_owner_counts` nit) | `acquire_reader(binding, h, out_reader_token)` issues a monotonic `uint64_t` lease token stored with `{handle, binding}` in `active_readers_`. `release_reader(binding, h, reader_token)` verifies exact match of handle, tenant, model, session, generation, and token (preserving legitimate leases across `release_session` while `pending_reclaim == true`). `verify_inverse_bijection()` checks `active_readers_` count equals `m.in_flight_readers` on every slot. Scoped `session_owner_counts` to `const SessionBinding &`. | `test_page_lifecycle_cow_inflight_poison`: tests wrong tenant, wrong model, cross-session (same tenant), stale generation, wrong token, zero token, and replayed token after release; verifies `in_flight_readers == 1` stays untouched until the authorized lease releases. |
| **S3**: `hk` / `state_` zeroization, `Sha256::update(nullptr, len)` silent skip, `final()` reuse | Zeroized `hk` and `state_`, called `reset()` in `final()`, changed `Sha256::update` to return `bool` (`false` if `!data && len > 0`), and rejected null non-empty message segments in `hmac_sha256`. | `test_parking_hmac_and_vectors`. |
| **S4**: `gather_kv_rows_ordered` left partial bytes on error | Cleared `out_packed_rows` on entry and before every error return (also cleared `out_row` in `read_kv_row` and `out_binding` in `create_session`). | `test_review_regressions_v2` section 6 (out-of-range gid, duplicate gid, unauthorized binding). |

## Verification (Pinned to CPU 7 via `taskset -c 7`)

### Red Phase (Before Fixes, on Unmodified v1 Copies)

Reproduced 10/10 target bugs directly against v1 headers (`EXIT=1`):
- `GStatus::NonFinite=3` (expected `10`)
- Valid-range wire `ids` flip returned `Ok` with `r0[0]=1, r1[0]=0, r2[0]=0`
- Rank-2 desync split-brain returned `Protocol` with `r0=0, r1=2, r2=2`
- `create_session(UINT32_MAX)` returned `Ok` with `pages=0`
- `build_p_catchup_pairs(UINT32_MAX, ...)` wrapped `kv_pos1=0`
- `OwnsPinnedBlock | EmptyOwner` returned `Ok` with `out_size=0`
- Unknown `g_index` status leaked raw `999`
- `pending_reclaim` left `m.live=true`
- `gather_kv_rows_ordered` error left `1056` bytes in output vector
- `read_score` OOB returned `AuthMismatch` instead of `Invalid`

### Green Phase (All 5 Builds Clean, Exit 0)

| Check | Command Flags | Result |
|---|---|---|
| GCC Release (strict FP) | `g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` | Exit 0, `6,784,540` checks passed |
| Clang UBSan | `clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=undefined -fno-sanitize-recover=all` | Exit 0, `6,784,540` checks passed |
| Clang ASan+UBSan | `clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all` (`detect_leaks=1:halt_on_error=1`) | Exit 0, `6,784,540` checks passed, 0 leaks |
| GCC extra warnings | `-Wpedantic -Wshadow -Wsign-conversion -Wcast-qual -Wundef -Werror -fsyntax-only` | Exit 0, 0 warnings |
| Clang extra warnings | `-Wpedantic -Wshadow -Wsign-conversion -Wcast-qual -Wundef -Werror -fsyntax-only` | Exit 0, 0 warnings |

### Mutation Spot-Checks (Temporary Copy, Deleted After Run)

- Skipping `accepted_ids` verification on Ranks 1 and 2: killed at `verify_round(...) == EngineStatus::Protocol`.
- Skipping `session_id` check in `release_reader`: killed at `release_reader(cross_sess, ...) == GStatus::AuthMismatch`.
- Dropping `out_packed_rows.clear()` on OOB gid in `gather_kv_rows_ordered`: killed at `packed.empty()`.
- Zeroing `pending_token` during `serialize_parked_header_prefix`: killed at parked round-trip assertion (`got_hdr.pending_token == 12345`).

### Hygiene Scans

- `find_litter.py --all` on all 4 C++ source files: 0 candidates.
- Regex scan for em-dash, en-dash, non-ASCII, home paths, emails, private IPs, secrets, `TODO/FIXME/HACK/XXX`, `p_kv_pairs`, `boundary_hidden_tags`, and `NonFinite = 3`: 0 hits.

## Stage-1 Integration Notes (Out of Scope for Host Prototype v2)

- Enforce `rank_id == 0 => p_page_count == 0`, a 32-byte minimum session key length in `seal_parked_session` / `verify_parked_session`, and O_DIRECT 4 KiB unpadding before calling `verify_parked_session` in tracked production parking.
- Same `session_id` across two tenants returns `GStatus::Invalid` (namespace check, not cross-tenant hijack); tracked control-plane should keep session IDs globally unique or namespace keys by `(tenant_id, session_id)`.
- Transport-layer MAC/ICRC32 in `libibverbs` protects `q` values within `(0, 1]` on the wire; `accepted_ids` binding guarantees zero silent rank divergence on `ids` mismatches.
- Not verified here: GPU/`hipcc`, RDMA (`libibverbs`), NVMe `io_uring`, cluster execution, and 4D performance gates. Those remain out of scope for this CPU host prototype.
