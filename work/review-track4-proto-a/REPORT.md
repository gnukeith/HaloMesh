[Local workflow details omitted.]

**Verdict: `BLOCK` for Track 4 Stage-1 tracked integration readiness.**

The prototype gets the core math, layout, and crypto right: fixed-ratio interleaving stays at 42.79% on Rank 0 at `S=1`, the distributed `G` shortlist matches an independent brute-force global top-K oracle bit for bit across 420 adversarial cases, `Rank0Verifier` holds zero bytes of `P` weights, `P` KV, or dense `q`, the `288 B` SoA proposal codec and Spellbreak A30b softmax math hold up, multi-step speculative marginals stay below `1e-15` TV (independent worst TV `3.718e-16` across 200 random `(p, q)` pairs and exact `0` in rational arithmetic), and the FIPS 180-4 SHA-256 and RFC 2104/4231 HMAC-SHA256 implementation matches Python `hashlib`/`hmac` across every NIST and RFC 4231 vector tested.

However, independent adversarial testing reproduced three concrete correctness and fail-closed bugs at Level 4 under Clang ASan+UBSan that directly violate the Stage-1 integration contract: (1) `Rank0Verifier::verify_round` and `apply_commit` are **not atomic** across ranks and leave split-brain committed token histories on abort, (2) `SingleOwnerPageRouter::pages_for_tokens` has a `uint32_t` wraparound that lets `create_session` succeed with `seq_len = UINT32_MAX` and `0` pages and then crash with UBSan null-pointer OOB access, and (3) `merge_g_index_frames` accepts contradictory `OwnsPinnedBlock | EmptyOwner` flags with `valid_count = 0` on non-empty contexts (silently returning 0 tokens instead of failing closed), leaks arbitrary invalid raw status integers, and uses `GStatus::NonFinite = 3`, which collides with `HM_ENGINE_E_ABI = 3` in `kernels/include/halomesh_engine.h`. All three are small surgical fixes (under ~50 LOC) that should land and be re-verified before Stage-1 tracked integration.

---

## 1. What This Prototype Does

This standalone C++20 host prototype models the three Track 4 Stage-1 building blocks for clustered unified-memory `G + P` inference across 3 ranks:

| File | Role | Lines | Pinned SHA-256 (Start == End == Pinned) |
|---|---|---:|---|
| `obl_tp2_page_router.hpp` | Single-owner `G` page allocator, fixed SWRR interleaving, refcount/CoW/deferred-reclaim/poison lifecycle, and ordered `g_index` shortlist + KV gather protocol | 1,030 | `5db2779dcfad1c379680ccbe0c248473f263c39832f5428cd8fda2ca604a69d5` |
| `obl_tp2_verifier.hpp` | Packed `288 B` SoA proposal codec, Spellbreak A30b float32-scaled softmax, non-circular Rank-0 to Rank-1 rejection/correction handshake, `P` KV catch-up `(h_t, token_{t+1})` builder, and 3-rank commit coordinator | 819 | `8bc3ca6babddf720492e1af6f31003618264774ccad58e0768beab7424f4fd10` |
| `obl_tp2_parking_mac.hpp` | Zero-dependency FIPS 180-4 SHA-256, RFC 2104 HMAC-SHA256, constant-time equality, key zeroization, and canonical `136 B` little-endian parked-session seal/verify | 359 | `7fecf920d57210937e666299805fadf2278cee911d38c91f005c1c865b2d8a10` |
| `test_obl_tp2_proto.cpp` | Host verification suite (`6,783,512` checks) | 1,114 | `7d8001b1c4ebbdf35929f8122f37a72d6af3a46344ccaf0516abdc485418ec0a` |

---

## 2. Integrity, Permissions, and Build Matrix (CPU 0)

- **Directory and file permissions:** Target directory verified `0555`, all files verified `0444` at both start and end of review.
- **SHA-256 pin verification:** `4/4` files matched `START == END == PINNED`.
- **Toolchain (pinned to CPU 0 via `taskset -c 0`):** GCC `16.2.1`, Clang `23.1.8`, Python `3.15.2`. All temporary binaries were built inside `/tmp/rev-t4-a/` and deleted before writing this report.

| Build | Compiler & Flags | Exit | Result |
|---|---|---:|---|
| GCC Release (strict FP) | `g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` | 0 | `6,783,512` checks passed |
| GCC Release (plain `-O2`) | `g++ -std=c++20 -O2 -Wall -Wextra -Werror` | 0 | `6,783,512` checks passed |
| Clang UBSan | `clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=undefined -fno-sanitize-recover=all` | 0 | `6,783,512` checks passed |
| Clang ASan+UBSan | `clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all` (`detect_leaks=1:halt_on_error=1`) | 0 | `6,783,512` checks passed |
| GCC extra warnings | `-Wpedantic -Wshadow -Wsign-conversion -Wcast-qual -Wundef` | 0 | 1 minor warning: `obl_tp2_parking_mac.hpp:81` (`-Wsign-conversion` on `buf_[56 + i]`, `int i`) |

---

## 3. Blocking Findings (Must Fix Before Stage-1 Tracked Integration)

### Blocking #1 (HIGH, Correctness / Protocol Atomicity): Non-atomic 3-rank commit leaves split-brain token histories on abort

- **Location:** `obl_tp2_verifier.hpp:582-611` (`Rank1ProposerHost::apply_commit`), `obl_tp2_verifier.hpp:627-652` (`Rank2ProposerPeer::apply_commit`), `obl_tp2_verifier.hpp:801-805` (`Rank0Verifier::verify_round`)
- **Plain-language impact:** If a speculative round aborts during commit broadcast (for example, because active streams are fewer than max streams or Rank 2 has a draft desync on one stream), Rank 0 returns `EngineStatus::Protocol` as if the round rolled back cleanly, while Rank 1 and parts of Rank 2 have already permanently appended tokens. The 3 ranks then continue with mismatched sequence lengths and corrupt KV alignment.
- **Technical failure scenario (Level 4, reproduced under Clang ASan+UBSan):**
  1. `Rank1ProposerHost::apply_commit` (`:592-608`) and `Rank2ProposerPeer::apply_commit` (`:636-650`) validate each `CommitStreamPlan` and call `committed_tokens[plan.stream_id].push_back(...)` inside the same loop. If stream 0 is valid and stream 1 fails validation (`plan.accepted_count > draft_ids.size()`, or out-of-range `stream_id`), stream 0 is already mutated before returning `EngineStatus::Protocol`.
  2. `Rank0Verifier::verify_round` (`:801-805`) calls `rank1.apply_commit(out_commit)` first, mutating `rank1.committed_tokens` and clearing `rank1.tentative`, then calls `rank2.apply_commit(out_commit)`. When `rank2.apply_commit` fails, `abort_all(EngineStatus::Protocol)` (`:681-686`) calls `apply_commit` with an abort status, which only clears the already-empty `tentative` vectors and does **not** roll back `rank1.committed_tokens` or earlier streams already appended on Rank 2.
  3. Worse, `Rank1ProposerHost::apply_commit` (`:588`) checks `commit.streams.size() != tentative.size()`, whereas `Rank2ProposerPeer::apply_commit` (`:632`) checks `commit.streams.size() != committed_tokens.size()`. Initializing `r1.init(4, 4)` and `r2.init(4)` for a 2-stream active batch (`r0.init(4, 2)`) triggers split-brain even on completely valid drafts.
  4. Neither `apply_commit` rejects duplicate `plan.stream_id` entries or out-of-vocab `plan.emitted_token >= vocab_size` (on Rank 1).
- **Reproduced probe output (CPU 0, Clang ASan+UBSan):**
  ```text
  REPRO3A_SPLIT_BRAIN: stage=0 verify=9 commit_status=9 r0_s0=0 r1_s0=2 r2_s0=0
  REPRO3B_PARTIAL_R1: apply_commit=9 s0_committed=2 s1_committed=0
  REPRO3C_DESYNC_SPLIT_BRAIN: verify=9 r0=(0,0) r1=(3,3) r2=(3,0)
  ```
- **Variant analysis:** 2 of 2 `apply_commit` implementations (`Rank1ProposerHost` and `Rank2ProposerPeer`) share the validate-while-mutating bug; 1 of 1 commit broadcast site (`Rank0Verifier::verify_round`) lacks two-phase validation or rollback.
- **Suggested fix:** Split validation from mutation via a `const` `can_apply_commit(const CommitBroadcast &)` helper on both Rank 1 and Rank 2 that checks stream count against staged streams, unique `stream_id` coverage, `accepted_count <= staged.size()`, and `emitted_token < vocab_size` (when `has_emitted != 0`). In `verify_round`, require both `rank1.can_apply_commit(out_commit)` and `rank2.can_apply_commit(out_commit)` to pass before mutating any rank's `committed_tokens` (and align Rank 2's active stream tracking with Rank 1). Add regression tests covering partial-batch failure, Rank-2 desync, duplicate `stream_id`, and `active_streams < max_streams`.

### Blocking #2 (HIGH, Memory Safety / Integer Overflow): `uint32_t` wraparound in `pages_for_tokens()` produces 0-page session and UBSan crash

- **Location:** `obl_tp2_page_router.hpp:580-583` (`pages_for_tokens`), `obl_tp2_page_router.hpp:463, 477, 570, 380`, `obl_tp2_page_router.hpp:972`, and variant at `obl_tp2_verifier.hpp:474`
- **Plain-language impact:** If `max_context_tokens` is configured near `UINT32_MAX` (or if an untrusted/corrupted token count reaches `pages_for_tokens`), the page count calculation wraps around 32-bit unsigned arithmetic to `0`. Session creation succeeds with `seq_len = UINT32_MAX` and zero allocated pages, and the first score/KV read dereferences an empty vector (`pages[0]`), crashing immediately under UBSan/ASan.
- **Technical failure scenario (Level 4, reproduced under Clang ASan+UBSan):**
  - `pages_for_tokens(tokens)` computes `(tokens + cfg_.page_tokens - 1u) / cfg_.page_tokens` (`:582`). For `page_tokens = 128` and `tokens = 4294967295` (`UINT32_MAX`), `tokens + 127u` wraps to `126u`, returning `needed_pages = 0`.
  - `create_session` returns `GStatus::Ok` with `st.seq_len = 4294967295` and `st.pages.size() = 0`. Even `verify_inverse_bijection()` returns `true` because it never checks `st.pages.size() == pages_for_tokens(st.seq_len)`.
  - `read_score` (`:463`), `read_kv_row` (`:477`), and `gather_kv_rows_ordered` (`:570`) index `st->pages[lp]` without checking `lp < st->pages.size()` (unlike `write_token` at `:285`), and `append_token` (`:380`) calls `st->pages.back()`.
  - Variant 1: `obl_tp2_page_router.hpp:972` uses `(n + block_tokens - 1u) / block_tokens`.
  - Variant 2: `obl_tp2_verifier.hpp:474` (`build_p_catchup_pairs`) computes `anchor_pos + static_cast<uint32_t>(i)` without overflow check (`anchor_pos = UINT32_MAX` wraps `kv_pos` to `0`).
- **Reproduced probe output (CPU 0, Clang ASan+UBSan):**
  ```text
  REPRO1_WRAP: create=0 create_session(UINT32_MAX)=0 seq_len=4294967295 pages=0 bijection=1
  stl_vector.h:1273:9: runtime error: reference binding to null pointer of type 'const value_type' (aka 'const halomesh::track4::PageHandle')
  repro_wrap_crash exit_code=1
  REPRO6_CATCHUP_WRAP: status=0 kv_pos0=4294967295 kv_pos1=0
  ```
- **Suggested fix:**
  1. Replace `(tokens + cfg_.page_tokens - 1u) / cfg_.page_tokens` with `(tokens - 1u) / cfg_.page_tokens + 1u` (and same for `n_blocks` at `:972`).
  2. Guard `lp < st->pages.size()` in `read_score`, `read_kv_row`, `gather_kv_rows_ordered`, and `!st->pages.empty()` before `st->pages.back()` in `append_token`.
  3. Enforce `st.pages.size() == pages_for_tokens(st.seq_len)` inside `verify_inverse_bijection()`.
  4. Reject `next_tokens.size() > std::numeric_limits<uint32_t>::max() - anchor_pos` in `build_p_catchup_pairs`.

### Blocking #3 (MEDIUM-HIGH, Fail-Closed Protocol & Stage-1 ABI Mismatch): `merge_g_index_frames` accepts contradictory `OwnsPinnedBlock | EmptyOwner` (silently dropping context), leaks raw unknown status values, and `GStatus::NonFinite = 3` collides with `HM_ENGINE_E_ABI = 3`

- **Location:** `obl_tp2_page_router.hpp:18-24` (`GStatus`), `obl_tp2_page_router.hpp:888-919` (`merge_g_index_frames`)
- **Plain-language impact:** A corrupted or misbehaving pin-owner frame can mark itself both `OwnsPinnedBlock` and `EmptyOwner` with `valid_count = 0` on a non-empty sequence; `merge_g_index_frames` returns `GStatus::Ok` with an empty token list instead of failing closed, silently wiping the attention shortlist. Separately, a corrupted `header.status` integer like `999` is returned verbatim as an out-of-range `GStatus`, and `GStatus::NonFinite = 3` collides numerically with `HM_ENGINE_E_ABI = 3` in `kernels/include/halomesh_engine.h:33` (`HM_ENGINE_E_NONFINITE = 10`).
- **Technical failure scenario (Level 4, reproduced under Clang ASan+UBSan):**
  - When `expected_seq_len = 10`, Rank 0 is `expected_pin_owner`. If Rank 0 sends `flags = kGIndexFlagOwnsPinnedBlock | kGIndexFlagEmptyOwner`, `valid_count = 0` (all sentinels), and Ranks 1 and 2 send `EmptyOwner`, line `911-913` increments `pin_claim_count` to `1`, line `917` passes because `valid_count == 0`, and `merge_g_index_frames` returns `GStatus::Ok` with `out_ascending_ids.size() == 0`.
  - On line `889-890`, `const GStatus st = static_cast<GStatus>(frames[r].header.status); if (st != GStatus::Ok) return st;` passes any garbage `uint32_t` through without checking valid `GStatus` enum members (unlike `decode_proposal_frame24` at `obl_tp2_verifier.hpp:145-157`, which maps unknown values to `EngineStatus::Protocol`).
  - Verified against tracked `kernels/include/halomesh_engine.h:30-40` and `kernels/include/halomesh_kernels.h:12-16`: `GStatus` mixes `HM_NONFINITE = 3` (kernel enum) with `HM_ENGINE_E_CAPACITY = 7` and `HM_ENGINE_E_PROTOCOL = 9` (engine enum, where `3` is `HM_ENGINE_E_ABI` and `10` is `HM_ENGINE_E_NONFINITE`).
- **Reproduced probe output (CPU 0, Clang ASan+UBSan):**
  ```text
  REPRO4_GINDEX: contradictory_pin_empty_status=0 out_ids=0 unknown_raw_status=999
  ```
- **Suggested fix:**
  1. In `merge_g_index_frames`, reject `(h.flags & kGIndexFlagOwnsPinnedBlock) && (h.flags & kGIndexFlagEmptyOwner)`, require `h.valid_count > 0` whenever `claims_pin` is true, and require `((h.flags & kGIndexFlagEmptyOwner) != 0) == (h.valid_count == 0)`.
  2. Switch on known `GStatus` values in both `decode_g_index_frame` and `merge_g_index_frames`, normalizing any unknown non-zero status word to `GStatus::Invalid`.
  3. Unify `GStatus` with `EngineStatus` (`NonFinite = 10`, matching `HM_ENGINE_E_NONFINITE`) or provide an explicit mapping function before integrating into tracked `kernels/`.

---

## 4. Should-Fix Findings (Recommended Before or During Stage-1 Integration)

### Should-Fix #1 (MEDIUM, Lifecycle Invariant Masking): `release_page_ref` leaves `m.live = true` while `m.pending_reclaim = true`

- **Location:** `obl_tp2_page_router.hpp:615-616` (`release_page_ref`), `obl_tp2_page_router.hpp:530-540` (`verify_inverse_bijection`)
- **Failure scenario (Level 4, reproduced):** When a page's `refcount` reaches `0` while `in_flight_readers > 0`, `release_page_ref` sets `m.pending_reclaim = true` without clearing `m.live`. Output from probe: `REPRO2_PENDING_LIVE: live=1 pending_reclaim=1 refcount=0 readers=1 bijection=1`. Inside `verify_inverse_bijection()`, `if (m.live)` matches first (`ref_counts == 0 == m.refcount`), so the `else if (m.pending_reclaim)` check at line `538-539` (`m.in_flight_readers == 0`) is dead code. A leaked `pending_reclaim` slot with `0` readers would pass `verify_inverse_bijection()`.
- **Suggested fix:** Set `m.live = false; m.pending_reclaim = true;` in `release_page_ref`, and tighten `if (m.live)` in `verify_inverse_bijection()` to also reject `m.refcount == 0 || m.pending_reclaim`.

### Should-Fix #2 (MEDIUM, Crypto Zeroization & Test Blind Spot): Incomplete stack/state zeroization in `Sha256`/`hmac_sha256` and untested HMAC coverage of `pending_token` / `rng_state`

- **Location:** `obl_tp2_parking_mac.hpp:47, 92, 178`; `test_obl_tp2_proto.cpp:1043-1046`
- **Failure scenario:**
  1. `Sha256::~Sha256()` (`:47`) and `Sha256::final()` (`:92`) zeroize `buf_` and `w`, but leave `state_` (which holds HMAC inner chaining state or hashed long-key state) unzeroed, and `hmac_sha256` (`:178`) leaves the stack array `const auto hk` (for keys `> 64 B`) unzeroed. Also `final()` does not `reset()`, leaving `buf_len_ == 56` if accidentally called twice.
  2. In `test_obl_tp2_proto.cpp:1044`, the header-tamper test flips byte `16` (`tenant_id`), which `verify_parked_session` rejects on line `333` *before* calling `hmac_sha256`. No test flips `pending_token` (bytes `80..83`) or `rng_state` (bytes `88..95`), the only header fields authenticated exclusively by HMAC. (Our independent probe confirmed the current implementation DOES reject all 200/200 single-byte flips including bytes `80..83` and `88..95`, so the code is right, but the test fails the two-edit check if `prefix` were omitted from HMAC.)
- **Suggested fix:** Zeroize `state_` in `~Sha256()` and `final()` (then `reset()`), zeroize `hk` in `hmac_sha256`, guard `if (!ptr || len == 0) return;` in `secure_zero`, fix `-Wsign-conversion` at `:81` (`size_t i`), and add tests flipping `pending_token` and `rng_state` (and empty `0 B` payload) in `test_obl_tp2_proto.cpp`. For Stage-1 production parking, also enforce `rank_id == 0 => p_page_count == 0`, enforce a `>= 32 B` session key minimum (keeping raw `hmac_sha256` open for RFC 4231 vectors), and either strip O_DIRECT 4 KiB padding before `verify_parked_session` or verify HMAC before comparing metadata bindings.

### Should-Fix #3 (LOW-MEDIUM, Performance & Minimalism): `O(period)` SWRR lookup in `append_token`, host-endian `g_index` codec, and unused members

- **Location:** `obl_tp2_page_router.hpp:85-96, 359, 729-755`; `obl_tp2_verifier.hpp:506-507`
- **Details:**
  - `FixedInterleaver::owner_for_index` loops `index % total` times (`up to 52,239` iterations per new page for `balance_tp2_s16_cap122`, and unbounded up to `INT64_MAX/2` if a custom ratio passes `valid()`). Precompute a compact period table or advance a stored SWRR cursor per session and cap `total_weight()` before Stage-1 integration.
  - `encode_g_index_frame` / `decode_g_index_frame` use host-endian `std::memcpy` instead of explicit LE helpers (`put_u32_le`/`get_u32_le`), and `decode_g_index_frame` does not clear `out` on error.
  - `Rank1ProposerHost::p_kv_pairs` and `boundary_hidden_tags` (`obl_tp2_verifier.hpp:506-507`) are initialized in `init()` and never read or written anywhere. Delete or wire them before tracked integration.
  - `write_token` (`:282`), `read_score` (`:460`), and `read_kv_row` (`:474`) return `GStatus::AuthMismatch` instead of `GStatus::Invalid` when `global_pos >= st->seq_len`.

---

## 5. Checklist Verification Matrix (Verified vs Failed)

Every requirement in the `LN-AUD-A41`, `A41`, and `A37` checklist was checked against the actual code and tested independently on CPU 0:

| Area & Requirement | Status | Evidence |
|---|---|---|
| **Start == End == Pinned SHA-256 + `0555`/`0444` perms** | PASS | Verified 4/4 exact SHA-256 matches at start and end; dir `555`, all files `444`. |
| **GCC `-O2 -Werror`, Clang UBSan, Clang ASan+UBSan (`6,783,512` checks)** | PASS | All 4 builds exited `0` with `6,783,512` checks passed. |
| **Fixed-ratio interleaving (`S=1` stays `42.7%` Rank 0, not dynamic water-filling)** | PASS | Verified SWRR math periodicity (`|cur[r]| < total => cur = 0` at `total`). `balance_tp2_s8_cap110` at `S=1` gives Rank 0: `40.00%` (10 pages), `44.00%` (50), `43.00%` (100), `42.80%` (500), `42.80%` (1000), `42.79%` (`1397/3265`). |
| **Tenant / model / generation isolation** | PASS | Cross-tenant, wrong model digest, and stale page generation fail closed with `GStatus::AuthMismatch`. |
| **Refcount / deferred reclaim / CoW tail reserve / poison-on-reclaim** | PARTIAL | Core lifecycle, `0xDE` KV poison, `NaN` score poison, and generation bump work. Two bugs found: `pages_for_tokens` uint32 wraparound (**Blocking #2**) and `m.live` left true on `pending_reclaim` (**Should-Fix #1**). |
| **`g_index` `24 B` frame status, empty-owner/short-context sentinels, owner-only `block(n-1)` pin, `-0.0 -> +0.0`, fail-closed `NaN`, ascending ID sort** | PARTIAL | `sizeof(GIndexHeader) == 24`, independent brute-force global top-K oracle matched 420/420 cases (including `L=1..500`, `K=1..64`, `-0.0`, all-equal ties, low pin block), `NaN` outside top-K fails closed across all 3 ranks, ascending ID sort preserved. Bug found: `OwnsPinnedBlock \| EmptyOwner` with `valid_count=0` fails open and raw unknown `status` leaks (**Blocking #3**). |
| **`288 B` packed SoA proposal codec (`static_assert`, LE, bounds, corruption)** | PASS | `sizeof(SoaProposal24) == 288`, `offsetof(qs) == 96`, `sizeof(ProposalFrame24) == 304`, explicit LE codec, corrupt lengths/counts/NaN/q=0/-0.0 sentinels/unknown status fail closed. |
| **`Rank0Verifier` holds `0 B` of `P`** | PASS | `sizeof(Rank0Verifier) == 32` (only `vocab_size` + `committed_tokens`); `kPWeightsBytes == kPKvBytes == kDenseQBytes == 0`; zero reads of Rank-1 dense `q`. |
| **Exact float32 `sharded_softmax_prob` (Spellbreak A30b)** | PASS | Multiplies `float scaled = logit * inv_t` before `double` promotion; `T=0.6f, logit=20.0f/25.0f/40.0f` yield exact `1.0` without overshoot; NaN/Inf/overflow fail closed. |
| **`p_x >= q_x \|\| u_accept * q_x < p_x` subnormal short-circuit** | PASS | Accepts `p == q == 2^-1074` at `u = nextafter(1.0, 0.0)`; rejects `q == 0`, negative, `>1`, NaN, `u >= 1`. |
| **Non-circular Rank-0 to Rank-1 handshake before commit broadcast** | PASS | Rejection requests `(stream_id, step_j, u_corr, p[V])` round-trip via LE wire codec to Rank 1, returning `16 B` `(status, stream_id, step_j, correction_id)` before commit broadcast. |
| **`last_positive_idx` 1-ULP guard (never token `0`)** | PASS | Verified on inflated total, tiny weights, and `u = 0.0` with leading zero weights. |
| **Atomic 3-rank rollback** | **FAIL** | Non-atomic `apply_commit` and `verify_round` produce split-brain across Ranks 0/1/2 on Rank-2 failure or mid-batch stream error (**Blocking #1**). |
| **Exact `(h_t, token_{t+1})` `P` catch-up pairing** | PASS (minor wrap) | Exact multi-round pairing and boundary hidden retention verified; add `anchor_pos` overflow guard (noted in **Blocking #2**). |
| **`< 1e-15` TV marginal invariance** | PASS | Independent exact Python `Fraction` check gives TV `= 0`; independent C++ check over 200 randomized `(p, q)` softmax pairs (`V=2..64`) gives worst TV `= 3.718e-16 < 1e-15`. |
| **FIPS 180-4 SHA-256 & RFC 2104/4231 HMAC-SHA256 + `136 B` canonical LE header + constant-time compare + zeroization** | PASS (minor zeroize/test gap) | Independent Python cross-check passed: all 8 IVs and 64 `kK` constants verified from prime roots, all NIST FIPS 180-4 vectors (including 1,000,000 `'a'`), all 7 RFC 4231 vectors, lengths `0..200` + chunked streaming, 9x9 key/msg matrix, canonical `136 B` LE wire layout, and 100% single-byte flip rejection (`136/136` for 0 B payload and `200/200` for 64 B payload). Zeroization/test gaps noted in **Should-Fix #2**. |
| **Privacy / PII / secrets / em-dashes / litter scan** | PASS | `0` local home-directory paths, `0` secrets, `0` private IPs, `0` emails, `0` em-dashes, `0` non-ASCII chars, `0` `TODO/FIXME` in all 4 C++ source files; `find_litter.py` reported `0` candidates. |

---

## 6. Security Coverage & Red-Flag Scan Accounting

### Security Audit Coverage
- **Depth:** Standard-to-Deep code and protocol audit on all 4 files in the standalone host prototype (100% of public APIs and wire codecs reviewed).
- **Entry points enumerated and reviewed (49/49):**
  - `obl_tp2_page_router.hpp` (21/21): `FixedInterleaver::{owner_for_index, schedule}` (2), `SingleOwnerPageRouter::{create, create_session, write_token, fork_session, reserve_cow_tail, append_token, acquire_reader, release_reader, release_session, read_score, read_kv_row, verify_inverse_bijection, build_rank_g_index_frame, gather_kv_rows_ordered}` (14), `encode_g_index_frame`, `decode_g_index_frame`, `merge_g_index_frames`, `reference_replicated_g_shortlist`, `build_sorted_union_ids` (5).
  - `obl_tp2_verifier.hpp` (19/19): `encode_proposal_frame24`, `decode_proposal_frame24`, `sharded_softmax_prob`, `compute_softmax_row`, `compute_greedy_argmax`, `validate_prob_row`, `accept_token`, `sample_unnormalized_cdf`, `compute_correction_token`, `encode_rejection_request`, `decode_rejection_request`, `encode_correction_reply`, `decode_correction_reply`, `build_p_catchup_pairs` (14), `Rank1ProposerHost::{stage_and_encode, handle_rejection, apply_commit}` (3), `Rank2ProposerPeer::apply_commit` (1), `Rank0Verifier::verify_round` (1).
  - `obl_tp2_parking_mac.hpp` (9/9): `secure_zero`, `constant_time_equal`, `Sha256::{update, final, hash}` (3), `hmac_sha256`, `hmac_sha256_simple`, `seal_parked_session`, `verify_parked_session` (4).
- **Skipped checklists:** Web/XSS/CSRF/SQL/SSRF/cloud/IaC sections do not apply (zero-dependency C++20 host library, no network sockets, no shell invocations, no filesystem I/O).

### Red-Flag Scans (All Hits Accounted For)
- **`find_litter.py` (4 source files):** `0` candidates.
- **Privacy / PII / secret / em-dash / non-ASCII scan (4 source files + `SHA256SUMS`):** `0` hits across all 4 source files and `SHA256SUMS` (`REPORT.md:51` mentions the literal word `TODO` describing its own scan).
- **`ml_redflag_scan.py --files <4 files>`:** `24` hits (`0 HIGH`, `24 CHECK` `NAN_MASK` across `obl_tp2_page_router.hpp` and `obl_tp2_verifier.hpp`):
  - **All 24 CHECK hits Justified:** Every hit is an explicit fail-closed `!std::isfinite(...)` guard that returns `false`, `GStatus::NonFinite`, `EngineStatus::NonFinite`, or `EngineStatus::Protocol` (or `0.0` inside `sharded_softmax_prob`, checked by `compute_softmax_row`). Zero NaNs are masked, replaced, or swallowed.
- **`perf_redflag_scan.py --files <4 files>`:** `12` hits (`1 HIGH`, `11 CHECK`):
  - `obl_tp2_page_router.hpp:956` (`HIGH DEBUG_BUILD`): **False positive** (regex matched comment text, no build flag).
  - `obl_tp2_parking_mac.hpp:30, 36` (`CHECK ATOMIC_OR_VOLATILE`): **Justified** (`volatile` in `secure_zero` and `constant_time_equal` on cold disk-parking paths prevents dead-store elimination and timing shortcuts).
  - `test_obl_tp2_proto.cpp:27, 131, 238, 442, 520, 626, 963, 1099, 1112` (`CHECK LOGGING_IN_PATH`): **Justified** (unit-test runner stdout/stderr reporting only, not in any header or hot path).

---

## 7. What Was Not Verified (Out of Scope for Host Prototype)

- No `hipcc`, GPU kernel, RDMA (`libibverbs`), NVMe `io_uring`, or cluster-node execution was performed.
- Four-dimensional performance gates (TTFT, decode tok/s + ITL p99, cold prefill tok/s, real-weight greedy and `T > 0` parity) and real device allocator high-water marks remain unverified until Stage-1 integration and hardware benchmarking.

---

## 8. Cleanup Verification

- Deleted `/tmp/rev-t4-a/` and verified absence (`CLEANUP_OK: /tmp/rev-t4-a deleted`).
- Re-verified target directory remains read-only (`0555`/`0444`) with identical SHA-256 digests (`4/4 start == end == pinned`).
- Zero tracked files modified (`work/review-track4-proto-a/REPORT.md` is the only file written).
