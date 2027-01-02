# Reviewer B (independent review): Track 4 Proto v2 Re-Review (`LH-DEC28`)

## Verdict: **APPROVE**

Every v1 blocking/should-fix repro now fails closed cleanly, all 3 sanitizer/release builds pass 6,784,540 checks, and the two-phase commit is genuinely validate-then-mutate on all 3 ranks. No blocking or should-fix findings. 3 low nits below.

## What v2 changed (verified in source, not just REPORT.md)
- `CommitStreamPlan.accepted_ids[3]` + tail sentinels; Rank0/1/2 `validate_commit` pure, then `noexcept commit_validated` + `abort_tentative`; `verify_round` phase 1 validates all 3 ranks before any commit.
- `uint64_t` page math + `size_t` allocation overflow guards; `lp < pages.size()` checks; `UINT32_MAX` catch-up guard; exact `pages.size() == pages_for_tokens(seq_len)` bijection check.
- `GStatus::NonFinite = 10` (matches `HM_ENGINE_E_NONFINITE = 10` in `kernels/include/halomesh_engine.h`), `is_known/normalize_g_status` in encode/decode/merge, contradictory flag rejection, LE gindex codec with clear-on-error.
- Token-authenticated `release_reader(binding, h, token)` with lease table + bijection reader-count check; `m.live=false` on `pending_reclaim`; clear-on-error on gather/read/create; `hk`/`state_`/`buf_` zeroization + `final()` reset + bool `update()`.

## Checklist 1: pins, perms, builds, runs (CPU 2, scratch `/tmp/rev-t4v2-sec`, deleted)
- Start and end SHA-256s match prompt and `SHA256SUMS`; `sha256sum -c SHA256SUMS` = 5/5 OK; dir `555`, files `444`. Target untouched.
- GCC 16.2.1 `-O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`: exit 0, `6784540 checks`, 8 PASS lines.
- Clang 23.1.8 `-O1 -fsanitize=undefined -fno-sanitize-recover=all`: exit 0, `6784540 checks`.
- Clang `-fsanitize=address,undefined` (`detect_leaks=1:halt_on_error=1`): exit 0, `6784540 checks`, 0 leaks.
- Both compilers `-Wpedantic -Wshadow -Wsign-conversion -Wcast-qual -Wundef -Werror -fsyntax-only`: 0 warnings.

## Checklist 2: prior adversarial repros (standalone `repro_v2.cpp`, GCC -O2 + Clang ASan/UBSan, **1391 checks**, all exit 0)
1. **Wire `ids` flip**: V=2/k=1 id 0->1 q=0.5 -> `Protocol`, cb.status=9/empty, prior tokens `{7}` preserved on all 3, tentative+has_staged cleared. Also 2-stream k=2 depth-1 flip, q=0 flip, R1-only mismatch, R2-only mismatch -> all `Protocol`, zero mutation.
2. **Rank-2 short/extra stage**: 2 active streams, R2 stages only s0 -> `Protocol`, zero partial commit; 3 staged vs 2 -> `Protocol`; valid 2-of-4 commits atomically (`{0,2}`, `{1,2}`). `validate_commit` is pure (state unchanged), then `commit_validated` commits. 12 direct malformed/status `apply_commit` cases (partial overflow, dup stream_id, OOV emitted, dirty sentinel, `has_emitted=2`, bad rollback, 999->Protocol, NonFinite/Capacity/Invalid/Protocol propagate) all leave committed untouched and abort tentative.
3. **`UINT32_MAX` wrap**: `create_session(UINT32_MAX)` with `page_tokens=128` and `1` -> `Capacity`, binding zeroed, 12 pages free; exact 12 fits / 13 `Capacity` zero partial alloc; `create` overflow rejected; catch-up `UINT32_MAX` / `UINT32_MAX-1` / `UINT32_MAX-2` guard exact; huge `block_tokens` shortlist no `n_blocks` wrap; interleaver `owner_for_offset/index/schedule` agree at `UINT64_MAX` bases.
4. **Unauth `release_reader`**: wrong tenant/model/stale gen/live-fork child/wrong handle/wrong gen/out-of-rank handle/token+1/0/`UINT64_MAX` (12 cases) all reject, `in_flight=1`, `verify_inverse_bijection()` true; child release leaves shared page live, parent release -> `pending_reclaim`, fresh session acquire rejected, authorized release poisons + gen++ + frees; replay and zero-token after reclaim -> `Invalid`.
5. **`OwnsPinnedBlock|EmptyOwner` / flags / 999**: 5 bad flag combos, `valid_count` mismatch, dup/rank-3 rank ids, seq/k/valid_count mismatch, dirty `-0.0` sentinel -> `Invalid` and output cleared; status 999 on any rank -> `Invalid`; NonFinite propagates on merge and from NaN score build; LE wire bytes exact; encode/decode 999 fail closed & clear; seq_len=0 frames Ok empty-owner.
6. **`hk`/`Sha256::state_`**: `final()` leaves `state_==IV`, `buf_` zero, lengths 0; reuse `final()` empty digest; compressed-block state non-IV before final, reset after; explicit destructor zeroes `state_`+`buf_`; `update(nullptr,1)` false; RFC4231 TC6 >64B key exact; null msg segment/empty key return false and zero tag.
7. **Gather clear-on-error**: 8 gather errors (OOB, descending, dup, wrong tenant/model/gen/session, no-KV) clear prefilled output; `read_kv_row` clears stale bytes on 5 errors; `read_score` zeroes on error; `create_session` clears binding on Invalid/Capacity; `compute_softmax_row`/`decode_rejection_request` clear on error.

## Findings
None blocking / should-fix.

### Low / nits (non-blocking, oracle/edge only)
- `obl_tp2_page_router.hpp:1215-1216,1234` (`reference_replicated_g_shortlist`): `std::min(start + block_tokens, n)` still wraps `uint32_t` when `n` is near `2^31..2^32` and `b>=1` (e.g. `n=bt+1, bt=2^31`); v2 test uses `bt=UINT32_MAX` so only block `start=0`. Oracle-only, never production path at 400k/524k context; fix with `uint64_t` end.
- `obl_tp2_parking_mac.hpp:48-53`: `bit_len_ = 0; buf_len_ = 0;` in `~Sha256` are plain stores and GCC `-O2` dead-store-eliminates them (observed stale bytes at raw[32..39]/[104..109]); secret `state_`/`buf_` use volatile `secure_zero` and are zero. Lengths are non-secret; qualify with volatile only if pedantic all-zero object matters.
- `obl_tp2_page_router.hpp:506-521`: `acquire_reader` authorizes the caller's session + page metadata but not that `h` is in that session's page list (fork sharing makes `m.session_id` insufficient). Same tenant+model can pin another session's page in `pending_reclaim` (capacity DoS) by guessing `(owner,slot,gen)`; no read access gained. Optional: check `h` present in `st->pages` (or accept shared-page handle set).

## Coverage / cleanup
- Read all 4 files in full; claims match code; no fail-open fallbacks found in new paths.
- Temp scratch `/tmp/rev-t4v2-sec` removed; only this report written; pinned target re-hashed identical.
