# D272 REPORT — independent synthetic rank completeness

Assignment D272, critical F engineering, owner `work/d272`, lock/core 4. Coordinator F
[Local workflow details omitted.]
network, target access, token traces, real inputs, or production edits.

## Inputs verified at outset (all accessible; none missing)

| input | check |
|---|---|
| `Q/d241`, `Q/d242`, `Q/md6`, `Q/d222` manifests | `sha256sum -c --quiet` rc=0 each |
| `V/runtime/src`, `V/transport/src|include` | readable; hashes bound in `out/inputs.sha256` |
| `cycle/pinned/f20/manifest.sha256` | sha256 `5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a`; manifest `sha256sum -c` rc=0 |

No missing input. No other workspace was opened.

## Decision

**Missing bytes cannot be positively distinguished from a legitimate payload by payload
content.** A legitimate 6-byte pick with score `+0.0` (`0x00000000`) and local id `0`
is six zero bytes; score `-0.0` (`0x80000000`) is equally legitimate. Only affirmative
transport metadata distinguishes delivery from absence.

**Under the actual transport, `HM_TRANSPORT_OK` is affirmative evidence of exact
per-link delivery.** `V/transport/src/rdma_fabric.cpp` `exchange_inline` (4262-4352)
posts an inline write to each peer, then returns `HM_TRANSPORT_OK` only after every
link reports `hm_rdma_inline_ready(state, seq, exchange->length)` (4322-4335); the
receiver CQ completion records `wc.byte_len` (921-930), `hm_rdma_inline_accept`
(1986-2027) rejects wrong op/slot/chunk/len and non-consecutive/duplicate sequence, and
`hm_rdma_inline_ready` (2029-2040) requires the exact current `seq` and exact
`exchange->length`. Missing, truncated, extra, stale-seq, duplicate-seq or
wrong-length writes therefore fail (timeout/protocol) before `HM_TRANSPORT_OK`.
Duplicate peer identities are rejected at config (`2976-2980`), bootstrap (`3349`),
and connect (`3415-3421`). A zero payload with a valid completion is a present rank.

**In the pinned f20 candidate, `inline_pick_batch` nevertheless labels presence from
decoded payload bytes, not from evidence.** `collectives.cpp:873-943` sets
`ranks_present` from `local < sizes[rank] && isfinite(score)` after only the aggregate
`exchange_inline` status. Executing the real extracted function with fake transports
that return success without an overwrite/stale/duplicate/truncated write reproduces
D241: `ranks_present=7`, peer tokens `43104` and `86208` from zero bytes, and success
(`HM_ENGINE_OK`) for a transport that supplied no per-rank evidence. The fix is to
require explicit affirmative per-exchange evidence and fail closed when it is absent;
the synthetic-only adapter `rank_evidence_adapter.hpp` does that and changes no wire
format, protocol, service, or production file.

## Command and artifacts

    bash work/d272/run.sh

Runs manifest checks, `extract_sources.py`, compiles the harness with
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`,
runs it under `flock -x .../cycle/limits/4 taskset -c 4` with `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d272/out`, then runs `verify.py` and
`mutation_check.py` under the same lock/core.

Artifacts: `PLAN.md`, `REPORT.md`, `extract_sources.py`, `rank_evidence_adapter.hpp`,
`harness.cpp`, `verify.py`, `mutation_check.py`, `run.sh`, `out/` evidence.
Verbatim extracted slices (sha256/line range in `out/extracted_binding.json`):
`out/extracted_pick.inc` (f20 `collectives.cpp:870-943`),
`out/extracted_math.inc` (`math.cpp:19-22`),
`out/extracted_transport_{masks,tag,inline}.inc`
(V `rdma_fabric.cpp:48-50,1694-1715,1974-2055`).
Pinned headers read-only: `f20/runtime/src/decision_capture.hpp`,
`f20/include/halomesh_engine.h`, `f20/transport/include/halomesh_transport.h`.

## Observed results (L3 host execution of real extracted code; L2 synthetic)

`verify.py`: **286 checks, 0 failures**. `mutation_check.py`: **20 checks, 0 failures**.
Raw results: `out/results.jsonl` (63 JSON lines), `out/verify.json`,
`out/mutation.json`, `out/time.txt`.

### Real `inline_pick_batch` with fake transports

| case | inline status | pre `ranks_present` | pre peer tokens | adapter status | post `ranks_present` |
|---|---:|---:|---|---:|---:|
| conforming rank0 / rank1 reverse / rank2 | 0 | 7 | valid offsets | 0 | 7 |
| conforming multi-chunk count=17 | 0 | 7 (all rows) | row16 43220/86424 | 0 | 7 |
| legitimate zero score | 0 | 7 | 43109, 86208 (bits 0) | 0 | 7 |
| legitimate zero id | 0 | 7 | 43104, 86208 | 0 | 7 |
| legitimate score -0 | 0 | 7 | 43104, 86208 (bits `0x80000000`), winner 43104 rank1 | 0 | 7 |
| missing overwrite (fresh zero peer) | 0 | **7** | **43104, 86208** (bits 0) | **9** | **0** |
| missing overwrite one link | 0 | **7** | zero/valid mix | **9** | **0** |
| stale exchange (count=17, chunk 2) | 0 | **7** | row16 reads stale row0 **43204, 86408** | **9** | **0** |
| duplicated ranks (rank1 payload on both links) | 0 | **7** | **43109, 86213** | **9** | **0** |
| duplicated peer link config | 9 | 90 (untouched) | n/a | 9 | 0 |
| truncated bytes (5 of 6) | 0 | **7** | 43109, 86213 | **9** | **0** |
| incorrect count partial rows (6 of 12) | 0 | **7** | row1 **43104, 86208** | **9** | **0** |
| incorrect count extra bytes (12 of 6) | 0 | **7** | 43109, 86213 | **9** | **0** |
| one invalid peer payload (rank2 local 60000) | 9 | 3 (partial) | rank1 set, rank2 rejected | 9 | 0 (cleared) |
| one transport error | 4 | 90 (untouched) | n/a | 4 | 0 (cleared) |
| count 0 | 0 | n/a | no exchange | 0 | n/a |

Current-code failure is demonstrated on all five fake-success classes: missing
overwrite, stale exchange, duplicated ranks, truncated bytes, incorrect count. The
legitimate zero score/id/`-0` controls are accepted by both current code and adapter,
showing why a payload sentinel cannot be used.

### Source-derived transport model (extracted real inline-state helpers)

| case | status | peer bytes / seq |
|---|---:|---|
| full 6 B both links | 0 `OK` | 0x5a / 0xa5, seq 1 |
| zero payload both links | 0 `OK` | 0 / 0, seq 1 (legitimate delivered zero) |
| missing link 1 | 13 `TIMEOUT` | not ready (ready0=1, ready1=0), seq 0 |
| truncated link 0 (5 of 6) | 13 `TIMEOUT` | ready0=0, ready1=1, seq 0 |
| extra link 0 (12 of 6) | 13 `TIMEOUT` | ready0=0, ready1=1, seq 0 |
| stale seq (after prime) | 15 `PROTOCOL` | seq stays 1 |
| duplicate seq (same mailbox) | 15 `PROTOCOL` | seq stays 0 |
| two consecutive full exchanges | 0 `OK` | 0x5a / 0xa5, seq 2 |

Peer identity validation: distinct `{1,2}` for rank0 valid=1; duplicate `{1,1}`
valid=0; self `{0,2}` valid=0 (mirrors `rdma_fabric.cpp:2976-2980,3349,3415-3421`).

### Two-edit negative controls

Three mutated adapters were compiled against the same real harness (`out/mutation.json`):

- `no_gate` (evidence gate removed): all five fake-success negative controls flip to
  `adapter_status=0`, `ranks_present=7`; legitimate zero cases stay 0/7.
- `no_seq` (sequence-continuity check removed): `stale_exchange` row16 flips to 0/7;
  `missing_overwrite_fresh` still fails closed 9/0.
- `no_bytes` (exact written-byte check removed): `truncated_bytes`,
  `incorrect_count_partial_rows`, and `missing_overwrite_one_link` flip to 0/7;
  `stale_exchange` still fails closed 9/0.

## Smallest synthetic-only adapter

`rank_evidence_adapter.hpp` (132 lines, header-only, no production include path):
`ExchangeEvidence` (24 B: seq, expected bytes, per-link written bytes/peer rank,
fresh flag), `RankEvidenceLog` (64 entries = 1,544 B stack; 36 entries max needed for
576 rows at 16 picks/exchange), and `finalize_pick_batch(...)`. It requires every
exchange to be fresh, exact expected bytes on both links, mapped distinct non-local
peer ranks, consecutive sequence, and exact `ranks_present` per row; on any failure or
inline error it zeroes trace presence/winner/tokens and returns the inline error or
`HM_ENGINE_E_PROTOCOL`. No wire bytes added, no allocation, no protocol or service
change. Cost: O(count) host checks per call; 24 B per exchange evidence in synthetic
storage; zero bytes on the wire.

## Byte and control costs

- Existing wire cost unchanged: `kPickBytes=6`, `kInlinePicks=16` (96 B max per
  exchange, `HM_RDMA_INLINE_MAX_BYTES=96`), 2 peer links -> 12 B/pick transmitted per
  rank (36 B/pick across 3 ranks). Adapter adds **0 B** wire.
- `PickTrace` 44 B, `hm_rdma_inline_exchange_t` 292 B unchanged.
- Synthetic adapter log: 1,544 B stack (64 x 24 B + header); actual max needed 36
  entries = 864 B. No heap allocation.
- Harness run (`out/time.txt`): user 0.00 s, sys 0.00 s, elapsed 0.00 s, peak RSS
  4,220 KiB; work folder ~0.5 MiB; bounded fixtures (max 17 rows x 3 ranks), output
  24 KiB `results.jsonl`.
- Control cost: 2 verification passes + 3 mutated-adapter builds, all under lock 4.

## Gaps and uncertainty

- L3 host execution covers the extracted real `inline_pick_batch`, `split32_extents`,
  and real transport inline-state helpers; it does not run an RDMA NIC or HIP build.
- The transport model follows `exchange_inline` control flow and the extracted state
  helpers; it does not execute ibverbs CQ/retry hardware paths. RDMA write atomicity
  for <=96 B inline messages is assumed from IB semantics, not measured here.
- The adapter is synthetic-only: real transport does not expose per-link evidence to
  `inline_pick_batch`; in the real stack, `HM_TRANSPORT_OK` from
  `hm_rdma_engine_exchange_inline` is the affirmative evidence, while `ranks_present`
  should not be treated as delivery evidence if the transport contract is bypassed or
  changed. No production integration was attempted.
- No speed, model, or real-trace claim is made. D263 owns framing; D266 owns history.

## Named next test for coordinator F

Integrate no production change for now: require synthetic/adapter evidence whenever a
fake or alternative transport is used, and treat `HM_ENGINE_OK` as delivery evidence
only under the verified `exchange_inline` contract. If a production witness is wanted,
the smallest next test is a source-audited per-link completion bitmask (2 bits) filled
inside `hm_rdma_engine_exchange_inline` only after each link's `hm_rdma_inline_ready`
passes and consumed by `inline_pick_batch`; coordinator F owns that decision and
review pair. Re-run `bash work/d272/run.sh` after any change to the extracted f20 or V
sources; all 286 verifier checks and 20 mutation checks must pass with zero failures.
