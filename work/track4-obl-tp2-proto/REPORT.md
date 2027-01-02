# Track 4 OBLITERATUS GGUF (`G + P`) C++20 Host Prototype Report

## Summary

This directory contains a standalone, zero-dependency C++20 host prototype for Track 4 following the approved specs and caveats in `LN-AUD-A41`, `A41`, and `A37`:

- `obl_tp2_page_router.hpp` (1,030 lines): Single-owner `G` page allocator and router supporting equal-stripe (`1/3, 1/3, 1/3`) and fixed target-tier interleaved balanced ratios (`balance-tp2 S=8 cap=110` at exact period `1397/934/934` and `balance-tp2 S=16 cap=122` at exact period `19963/15996/16281`, never dynamic per-`S` water-filling). Tracks tenant ID, 32-byte model digest, session generation, refcounts, free lists, in-flight readers (deferred reclaim), pre-reserved copy-on-write (CoW) tail slots, poison-on-reclaim (`0xDE` KV bytes + `NaN` scores + generation bump), and physical-slot refcount/inverse invariants. Implements the ordered `G` shortlist and KV gather wire protocol (`g_index` with 24 B header, explicit `status` word, empty-owner and short-context sentinels, `block(n-1)` pinned solely on its owner rank, `-0.0f -> +0.0f`, fail-closed `NaN`/`Inf` propagation even outside top-`K`, canonical `(-score, +id)` merge, deduplicated sorted union `U_s`, and ascending global token ID replay order before KV gather).
- `obl_tp2_verifier.hpp` (819 lines): `TP=2` Ranks-1&2-only private proposer wire codec and exact target verifier. Uses a packed Structure-of-Arrays `288 B` payload (`uint32_t ids[24]` + `double qs[24]`, zero padding; `static_assert` contrasted against 384 B naive AoS) inside a `304 B` frame with explicit `status` header. Implements `sharded_softmax_prob` matching Spellbreak A30b (`float scaled = logit * inv_t` before `double` promotion, max-subtract and sum in `double`, fail closed on nonfinite/overflow/empty). Enforces the non-circular rejection/correction handshake: Rank 1 keeps dense `q[0..k-1][V]` (Rank 0 has strictly `0 B` of `P` weights, `P` KV, and dense `q`), Rank 0 runs acceptance with `if (p[x] >= q[x] || u * q[x] < p[x])` (fixing subnormal `2^-1074` at `u = nextafter(1.0, 0.0)`), sends `(stream_id, step_j, u_corr, p[V])` to Rank 1 before commit broadcast (keeping 100% of authoritative RNG on Rank 0), Rank 1 returns `(status, stream_id, step_j, correction_id)` using `r[i] = max(p[i] - q[i], 0.0)` and `u_corr * residual_mass` with `last_positive_idx` guard (failing closed on `residual_mass <= 0.0` or nonfinite), and Rank 0 broadcasts commit or `HM_ENGINE_E_PROTOCOL` abort atomically to all 3 ranks. Includes exact `P` KV catch-up pair builder `(h_t, token_{t+1})` retaining the boundary hidden row across rounds.
- `obl_tp2_parking_mac.hpp` (359 lines): Zero-dependency FIPS 180-4 SHA-256 and RFC 2104 HMAC-SHA256 with key-block zeroization and constant-time equality checks. Defines a deterministic `136 B` little-endian parked-session header binding magic, version, rank ID, tenant ID, session ID, generation, 32-byte model hash, `G` and `P` page counts, pending token, RNG state, payload length, and domain-separated HMAC-SHA256 tag over header and payload. Rejects empty keys, wrong keys, truncated/extended buffers, tampering, cross-tenant, wrong model/rank/page counts, and stale generations fail-closed.
- `test_obl_tp2_proto.cpp` (1,114 lines): Host integration test suite covering fixed ratios vs dynamic water-filling, lifecycle/CoW/in-flight/poison invariants, `G` gather bit-for-bit parity vs replicated reference across `S in {1, 4, 8}` and `L in {1, 7, 2048, 409600, 409647, 524288}` (random, ties/`-0.0f`, `NaN` outside top-`K`, skewed hot keys, empty-owner, wrong pin owner, dirty sentinel), `288 B` SoA codec round-trip and corruption rejection, all `LN-AUD-A41` and `A37` numerical edge cases (`T=0.6f, logit=20.0f`, subnormal `2^-1074`, `p=[0.999999,0], q=[1,0]`, 1-ULP CDF tail, ordinary non-unit softmax sums, `q(x)==0`), exact multi-step `k=3` conditional marginal invariance (`< 1e-15` TV distance across depths `0, 1, 2` and bonus), 3-rank non-circular handshake and atomic abort rollback, `P` catch-up `(h_t, token_{t+1})` parity across rounds, and FIPS 180-4 / RFC 4231 / parked-session HMAC-SHA256 verification.

## Verification Results (CPU 7, Host Only)

Toolchain: GCC `16.2.1`, Clang `23.1.8`, pinned with `taskset -c 7`, compiled with `-std=c++20 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.

| Mode | Command Flags | Exit | Checks |
|---|---|---:|---:|
| GCC Release | `taskset -c 7 g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` | 0 | 6,783,512 passed |
| Clang UBSan | `taskset -c 7 clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=undefined -fno-sanitize-recover=all` | 0 | 6,783,512 passed |
| Clang ASan+UBSan | `taskset -c 7 clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all` (`detect_leaks=1:halt_on_error=1`) | 0 | 6,783,512 passed |

Observed output (identical across all 3 runs):

```text
[PASS] fixed ratios & interleaving (equal-stripe, balance-tp2 S8/S16, no dynamic waterfill)
[PASS] page lifecycle (tenant/model auth, CoW tail reserve, in-flight reader, poison-on-reclaim)
[PASS] G single-owner gather parity (S=1,4,8 x L=1,7,2048,409600,409647,524288, ties/-0.0, NaN, skew, empty-owner)
[PASS] 288 B SoA proposal codec (static_asserts, round-trip, corruption rejection)
[PASS] numerical edge cases & negative controls (T=0.6 sharp peak, 2^-1074, zero residual, 1-ULP tail, q==0)
[PASS] TP2 handshake, <1e-15 marginals (k=3 depths 0,1,2 + bonus), rollback & P catch-up parity
[PASS] parking HMAC-SHA256 (FIPS 180-4, RFC 4231, tamper/tenant/rank/model/gen fail-closed)
ALL track4-obl-tp2-proto tests PASSED (6783512 checks)
```

### Mutation Negative Controls (CPU 7, temporary copy deleted afterward)

| Mutant | Result |
|---|---|
| `drop-ascending-sort` (remove ascending sort in `merge_g_index_frames`) | KILLED |
| `drop-p-ge-q-short-circuit` (remove `p_x >= q_x ||` in `accept_token`) | KILLED |
| `bypass-hmac-compare` (force HMAC tag check false) | KILLED |
| `double-promote-softmax` (`double(logit) * double(inv_t)` in `sharded_softmax_prob`) | KILLED |
| `cdf-tail-fallback-zero` (return `0u` instead of `last_positive_idx`) | KILLED |
| `drop-nonfinite-status-propagation` (skip first-pass `status != Ok` check in `merge_g_index_frames`) | KILLED |

Note on test-harness precision: in the `k=3` conditional chain probe (`test_obl_tp2_proto.cpp`), the binary64 acceptance boundary probe steps 2 ULPs below/above `p[x] / q[x]` because `nextafter(p/q, 0) * q` can round by 0.5 ULP to `p` on binary64 pairs such as `(0.15, 0.32)`. The verifier rule itself (`p_x >= q_x || u_accept * q_x < p_x`) and the `< 1e-15` TV tolerance are unchanged.

## Security, Privacy, and Red-Flag Scans

- `find_litter.py`: 0 candidates.
- PII / secrets / private IP / em-dash / TODO scan across all 4 source files: 0 hits.
- `git status -s`: only `?? work/` (zero tracked files modified).
- `perf_redflag_scan.py` (12 hits across 4 files, all offline host prototype):
  - `obl_tp2_page_router.hpp:956` (`HIGH DEBUG_BUILD`): **False positive** (regex hit on the comment line `// Reference replicated-G dense top-K (no sharding, exact A37 spec order then ascending replay).`, no build flag present).
  - `obl_tp2_parking_mac.hpp:30,36` (`CHECK ATOMIC_OR_VOLATILE`): **Justified** (`volatile` prevents dead-store elimination in `secure_zero` and timing-dependent optimization in `constant_time_equal` on cold parking paths).
  - `test_obl_tp2_proto.cpp:27,131,238,442,520,626,963,1099,1112` (`CHECK LOGGING_IN_PATH`): **Justified** (test runner pass/fail reporting, not in any inference loop or header).

## SHA-256 Digests

| File | SHA-256 |
|---|---|
| `obl_tp2_page_router.hpp` | `5db2779dcfad1c379680ccbe0c248473f263c39832f5428cd8fda2ca604a69d5` |
| `obl_tp2_verifier.hpp` | `8bc3ca6babddf720492e1af6f31003618264774ccad58e0768beab7424f4fd10` |
| `obl_tp2_parking_mac.hpp` | `7fecf920d57210937e666299805fadf2278cee911d38c91f005c1c865b2d8a10` |
| `test_obl_tp2_proto.cpp` | `7d8001b1c4ebbdf35929f8122f37a72d6af3a46344ccaf0516abdc485418ec0a` |

## Not Verified / Remaining Gates

- Host-only C++20 prototype: no `hipcc`, GPU kernel, RDMA (`libibverbs`), or cluster-node execution occurred.
- Production admission and `122 GiB` full-batch `S=16` remain blocked pending real device/allocator high-water measurements (including GDP conv fusion, HIP graphs, fragmentation, and Pixtral lifetimes) and all 4 performance/parity dimensions (TTFT, decode tok/s + ITL p99, cold prefill tok/s, exact greedy and `T > 0` sampled parity).
- Independent review is required before integrating into tracked `kernels/` or cross-building for hardware.
- One-off `/tmp` scratch directories (`/tmp/track4-proto-bin`, `/tmp/track4-mut`) were deleted and verified absent.
