# Reviewer B (independent review): Track 4 OBLITERATUS GGUF Host Prototype (`LH-DEC26`)

## Verdict: **BLOCK** (small fixes, core crypto/SoA/softmax/router math is sound)

Two real fail-closed gaps in the TP2 verifier/commit path, plus one bounds overflow in the G router and one unauth reader-release hole. Everything else on the checklist checks out clean.

## What this is
Standalone C++20 host proto for Track 4: 3-rank `G` page owner/gather protocol, TP2 `P` proposer/verifier with non-circular correction handshake, and 136 B HMAC-SHA256 parked-session header. 4 pinned files, 2,208 header LOC + 1,114 test LOC.

## Checklist evidence (CPU 3, scratch `/tmp/rev-t4-sec`, now deleted)

### 1. Pins, perms, builds, runs
- Start SHA-256s match prompt and `SHA256SUMS` exactly:
  - router `5db2779d...a69d5`, verifier `8bc3ca6b...4f4fd10`, parking `7fecf920...b2d8a10`, test `7d8001b1...18ec0a`; end hashes identical.
- Perms: dir `555`, all files `444`.
- Compiles: zero warnings on GCC 16.2.1 + Clang 23.1.8 with `-std=c++20 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.
- Runs (`taskset -c 3`), all exit 0, identical 7 PASS lines + `6783512 checks`:
  - GCC `-O2`: 0.67 s, 648 MB RSS.
  - Clang UBSan (`-O1 -fsanitize=undefined -fno-sanitize-recover=all`): 0.77 s.
  - Clang ASan+UBSan (`detect_leaks=1:halt_on_error=1`): 1.05 s, no leaks.
- Spot-checked report mutants: `drop p>=q` dies at test:559, `drop ascending sort` at test:340, `double(logit)*double(inv_t)` at test:528. Report claims hold.

### 2. Crypto / 136 B parked header (PASS)
- FIPS vectors empty/`abc`/56-byte msg/448-bit msg and RFC 4231 TC1/2/3/4/6 match Python `hashlib`/`hmac` bit-for-bit. Parked 144 B image for key `1..32` matches independent Python recompute byte-for-byte (header offsets 0..135 exact).
- Edge probes all correct: `payload_len > 8 GiB` / null payload -> `Invalid`; `payload_bytes=UINT64_MAX` header, 135 B trunc, 137 B ext, magic/version/reserved/rank>=3 -> `Protocol`; zero payload verifies 136 B; 65 B key round-trips. Cross-tenant/model/rank/generation/page-count all fail closed; constant-time compare disabled on last and first byte (`eq=1, difflast=0, difffirst=0`).
- `seal`/`verify` lengths and `image_len - 136` checked before compare; `static_cast<size_t>` safe on 64-bit host (also safe 32-bit since equality against `image_len`).
- Key zeroization gap: `obl_tp2_parking_mac.hpp:177-180` hashes >64 B keys into stack `hk` and never `secure_zero`s it; `Sha256` destructor (:47) zeroes `buf_` only, not `state_` (inner digest state), `final()` (:92) same. k_block/ipad/opad/outer buf are zeroed. Low.

### 3. 288 B SoA codec (PASS)
- `static_assert` 288/304/entry 16; wire offsets 16+4i / 112+8i match struct; 24 slots max + tail sentinel exact (`id=0xFFFFFFFF`, `q bits=0`, catches `-0.0`).
- `q=1.0` accepted, `nextafter(1,2)` rejected, denorm `2^-1074` accepted (and later `accept_token` short-circuit); `vocab=UINT32_MAX`, id `0xFFFFFFFE` ok, `0xFFFFFFFF` rejected; status 999 -> `Protocol`; counts checked after `>8/>3` short-circuit so no u32 mul overflow.
- RejectionRequest: exact `24+8V` len, `reserved==0`, `u_corr in [0,1)`, cap `2^22` enforced (`2^22+1` -> `Protocol`); reply exact 16 B; `stage_and_encode` rejects bad stream_id/empty/oversized, `handle_rejection` OOB stream/step returns `Protocol` reply.

### 4. Softmax / acceptance / CDF (PASS with 1 nit)
- `sharded_softmax_prob(20, inv_t(0.6), max_v, 1.0)==1.0`; float32 scale before double confirmed (promoted mutant killed at test:528).
- Subnormal: `p>=q` first means `(2^-1074, 2^-1074, nextafter(1,0))` accepts; without short-circuit `u*q` rounds to `q` (test:561). `q=0/-/1.1/NaN`, `u=1.0` fail closed.
- CDF fallback returns last positive index for inflated total and all-denorm weights (`{0, 0.3,0.3,0.4,0}` -> 3; `{0,denorm,0}` -> 1); all-zero -> `Protocol`.
- Residual `<=0` -> `Protocol` (also reproduced `p=[0,1], q=[denorm,1]`: q sum > p, residual 0 -> `Protocol`; matches Caveat #2).
- Nit: helper itself returns `e=2.71828` if caller passes `max_v-1`; `compute_softmax_row:243-245` catches `p>1`. `spec_inv_temp(-5)` clamps to `1e5`, NaN propagates and is rejected downstream.

### 5. Handshake / catch-up
- Non-circular flow order is right: Rank1 dense q only, Rank0 zero P/q; Rank0 queues `(stream,step,u_corr,p[V])`, wire-roundtrips request/reply, checks status/stream/step/id<vocab before applying; any failure `abort_all`. EOS/limit/rollback plans right (eos at depth0 with k=3: `acc=1, roll=2, has_em=0`, all 3 agree 1 token). `P` catch-up `(h_t, token_{t+1})` boundary retention parity passes.

## Blocking findings

### B1. Proposal `ids` wire corruption silently diverges commits across ranks (`verify_round` returns Ok)
- Anchor: `obl_tp2_verifier.hpp:554-556` encodes `qs=dense_q[j][draft_id]`; `:181-187` decode only checks `id<vocab`, `0<q<=1`; `:806-814` Rank0 commits `frame.payload.ids[s*k+j]`; Rank1 `:602-604` commits local `tentative[].draft_ids[j]`; Rank2 `:643-645` commits local `tentative_ids[j]`. `CommitStreamPlan` (:441-447) carries `accepted_count` only, no accepted ids/digest.
- Repro: V=2, k=1, draft `{0}`, q `[0.5,0.5]`, p `[0.5,0.5]`, `u_accept=0`. Flip wire byte id slot0 `0->1` (q=0.5 still valid): `decode=Ok`, `accept_token(p[1]=0.5,q=0.5,u=0)=accept`, `verify_round=Ok`, commit emitted=0. Result `r0 committed=[1,0]`, `r1=[0,0]`, `r2=[0,0]`, all Ok, zero error. Precondition: any fabric/framer flip or Rank1/Rank0 proposal mismatch in valid range (also covers id/q mismatch).
- Fix: add 8 B digest/trailer over header+payload (or bind Rank0-rebroadcast accepted token ids in commit and have R1/R2 verify against tentative), fail `Protocol` on mismatch.

### B2. Commit broadcast is not atomic on the Rank1->Rank2 apply path; `apply_commit` mutates earlier streams before validating later ones
- Anchor: `obl_tp2_verifier.hpp:801-805` applies `rank1.apply_commit` then `rank2.apply_commit`; on r2 error `abort_all` `:681-686` calls error-commit which clears tentative only, cannot undo committed tokens. `Rank2ProposerPeer::apply_commit:636-650` pushes per stream then checks `accepted_count <= tentative_ids[stream].size()`; `Rank1ProposerHost::apply_commit:592-608` same shape.
- Repro (2 streams, k=1, all accept + bonus, R2 stage only stream0): `verify_round -> Protocol`, `cb.status=9`, `r0 streams=0 tokens`, `r1=2 streams/4 tokens`, `r2=2 tokens only stream0`, tentative empty. Direct malformed commit on R1 (`acc=[1,5]`): returns `Protocol` with `committed[0]=2` tokens kept.
- Fix: two-pass `apply_commit` (validate all plans + duplicate stream_id before any push), and snapshot/rollback or validate both ranks before either mutates in `verify_round`.

## Should fix (non-blocking)

- **S1 Router u32 overflow + missing page bound -> OOB/SEGV** (`obl_tp2_page_router.hpp:580-583`, `:461-466`, `:475-479`, `:568-571`). `pages_for_tokens` does `(tokens + page_tokens - 1u)/page_tokens`; with `max_context_tokens=UINT32_MAX`, `initial_tokens=UINT32_MAX` -> `create_session=Ok`, `pages.size()=0`, `seq_len=4294967295`; `read_score(b, UINT32_MAX-128)` hits `st->pages[lp]` on empty vector: Clang ASan `SEGV 0x1fffffe0`, UBSan `non-zero offset 536870880 to null pointer`. `read_kv_row`/`gather` same pattern; `write_token:285` already guards. Fix: 64-bit ceil-div + validate `max_context <= rank_caps*page_tokens`, add `lp < st->pages.size()` checks.
- **S2 `release_reader` has no binding/auth** (`:428-437`). Any tenant/caller with guessed `(owner,slot,generation)` (gen starts 1, monotonic) decrements another session's `in_flight_readers`; after session release (`pending_reclaim`, inflight=1) unauthorized `release_reader` -> Ok and `poison_and_reclaim` fires early; real reader's later release gets `Invalid`. Fix: take `SessionBinding` + per-handle reader token or session-owned reader table. Related nit: `session_owner_counts` (:235-243) no tenant check.
- **S3 Zeroization**: zeroize `hk` (`parking_mac.hpp:177-180`) and `Sha256::state_` on finalize/destroy; `Sha256::update(nullptr,len)` silently skips bytes; `final()` is not reusable (no reset).
- **S4 `gather_kv_rows_ordered`** (:563-575) leaves filled partial `out_packed_rows` (1056 B observed) when returning `Invalid`; `.clear()` on error.
- Nits: parked comment says writers may zero-pad 4 KiB (`:216`) but verify strictly rejects any extra byte (`:330`); `build_p_catchup_pairs:474` wraps `anchor_pos+i`; `apply_commit` accepts duplicate stream_ids; commit/proposal/reply/g_index frames have no integrity tag (B1 is the concrete consequence); Rank0 trusts Rank1 correction id has residual weight (`:791-797`, by design since q dense stays R1); `t1/t2` same session_id across tenants returns `Invalid` for second (namespace DoS, not hijack); `place_ratio` owner_for_index O(total) custom huge total slow.

## Test gaps to add with fixes
- Wire id-flip fixture asserting all 3 commit equal or `Protocol`.
- R2 missing/short stage fixture asserting zero mutation on all 3.
- `max_context_tokens=UINT32_MAX` create/read/gather bounds test.
- Cross-session `release_reader` rejection + seq_len=0 create/append (seq0 already behaves: valid=1, bijection true).
- `release_session` stale generation good (`AuthMismatch`).

## Coverage / hygiene
- Read all 3 headers and test in full; entry points covered: 6 wire codecs, parked seal/verify, 16 router methods, 4 rank-host methods, softmax/accept/CDF/correction/catchup helpers; negative bounds/fuzz-ish edges above.
- Not run: GPU/hipcc/RDMA/cluster (out of scope), semgrep/CodeQL/gitleaks (no build system; manual PII/secret/IP/em-dash/TODO grep = 0 hits on all 4 sources).
- Cleanup: `/tmp/rev-t4-sec` removed; pinned dir untouched (end SHA-256 rechecked); only this report written.
