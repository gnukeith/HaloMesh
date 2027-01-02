# C10 — layer-20 wire-contract identity in the fabric preflight

**Result.** Pinned `base` and pinned C09 `candidate` publish the same preflight word
(`0x00070000`) and the same readiness signature, yet their layer-20 dist-index frames
differ in stride, per-rank cap, byte offsets and round count (4096 rows: **5 rounds** vs
**1 round**). The delta adds a feature-scoped, contract-derived identity to the existing
8-byte preflight word. Every mixed-rank permutation now fails closed with
`HM_ENGINE_E_PROTOCOL` at the preflight barrier, before any incompatible payload and
before readiness is granted. Uniform base and uniform C10 clusters are unaffected.

116 checks, 0 failures. Nothing outside `work/c10` was written; the pinned manifest
still verifies with 0 mismatches.

## 1. Root cause, from the actual source

`diff -rq base candidate` reports exactly four changed files: `dist_index.hpp`,
`runtime_internal.hpp`, `schedule.cpp`, `forward.cpp`. `runtime/src/engine.cpp` is
**byte-identical** (test [C] asserts this by reading both files). Therefore
`fabric_preflight_mode` (`engine.cpp:1222-1227`) and `fabric_readiness_signature`
(`engine.cpp:1229-1249`) produce identical words on both revisions.

Neither function contains a term that C09 changes:

- `fabric_preflight_mode` = `dfly | dspine2<<1 | vision<<2 | engram_allgather<<3 | (7u<<16)`.
  `(7u<<16)` is the Stage-3 `kCmdRevoke` version. Bits 4..15 and 24..31 are free.
- `fabric_readiness_signature` hashes ~40 option words including `e.dist_index`, but no
  layer-20 geometry term.

C09's behavioural change is `forward.cpp:756-758`:

    const bool wire_blocks = candidates &&
                             !(yoco && !batch && yoco->late_dead(base + row, count));

Every downstream decision follows `wire_blocks`, not `candidates`:
`chunk_count`, `build_chunk_plan`, `stride_bytes`, `validate_chunk_frames`,
`peers[p].blocks` and the peer upload.

## 2. Measured divergence (real headers, 4096 rows, layer 20)

| | stride/row | per-rank cap | rounds | chunk-0 rows/rank | 3-rank bytes |
|---|---|---|---|---|---|
| full frame (base / `candidates`) | 2561 words = 10244 B | 341 | **5** | 341 / 341 / 341 | 10,479,612 |
| dead-wire frame (C09) | 513 words = 2052 B | 1703 | **1** | 1366 / 1365 / 1365 | 8,404,992 |

A base rank and a C09 rank therefore issue a **different number of collective rounds** and
post different `rank_offsets` / `rank_bytes` tables for the same logical exchange.

## 3. All identities and affected reachability

Negotiation points, in execution order:

| # | Point | Source | Carries layer-20 contract? |
|---|---|---|---|
| 1 | RDMA bootstrap / `handshake_one_link` | `transport/src/rdma_fabric.cpp` | No. `transport/` is identical in base and C09, so it cannot deadlock first. |
| 2 | **Preflight barrier** | `engine.cpp:1364-1384` | **No — this is the defect, and where the fix lands.** |
| 3 | `fill_gate_biases`, `dspine2_init_caches`, `vision_gather_weights`, `setup_engram`, `setup_engram_wkv_peers` | `engine.cpp` | No; unaffected by C09. |
| 4 | dspine2 `PreflightMsg` digest | `dspine2.cpp:963-994` | No (cache IDs). |
| 5 | Readiness barrier | `engine.cpp:1418-1447` | No. Signature identical on both revisions. |
| 6 | `allgather_index_chunk` table check | `collectives.cpp:640-651` | **No — purely local self-consistency.** |
| 7 | `validate_chunk_frames` | `dist_index.hpp` | Derives every expectation from the *receiver's own* plan. |

The preflight barrier is the earliest point at which this contract can be negotiated, and
it precedes every payload and the readiness barrier. Point 6 is the reason a runtime check
cannot substitute: `allgather_index_chunk` validates only bounds, word alignment and
overlap of *each rank's own* table. Test [J] runs that verbatim validation on both tables —
both pass — while the tables and round counts differ.

**Reachability of the dead-wire shape** (test [K], executed with the verbatim
`YocoPlan::begin` and `YocoPlan::late_dead`): a solo text prefill with
`total_prompt_tokens = 409,600`, step start `p0 = 100,000`, 4096 rows, no emitting row and
no cut in the slice gives `begin(24, 409600) = 407,552`, `lo = 100,000`,
`hi = 104,096`, so `hi > begin` is false and `late_dead` returns **true** →
`wire_blocks = false`. `dist_idx::eligible` also passes for that step
(`n_groups = 104,096 >= 32,768`, rows 4096 in [4, 8192], layer 20 not compact, not in
graph). Adding the emitting row's endpoint (104,096) makes the same slice live again, which
is the intended behaviour.

## 4. The correction

`work/c10/delta.patch` — 2 files, 83 diff lines.

**`runtime/src/dist_index.hpp`** gains `wire_caps()`, `wire_digest()` and
`wire_identity()`. `wire_digest` is a little-endian byte FNV-1a over the domain tag
`"HML2"`, the capability bits, world size, `kTopTokens`, `kTopBlocks`, both strides,
both per-rank caps and `kStatusMask`. `wire_identity` maps it into `1..4095` and is
`static_assert`ed non-zero and different from the no-dead-block contract.

**`runtime/src/engine.cpp`** publishes `(dist_idx::wire_identity() << 4)` in
`fabric_preflight_mode` (bits 4..15, previously zero) and adds a
`static_assert(sizeof(pre) == 8u && ...)` guard on the record.

Why the record stays 8 bytes — `transport/src/rdma_fabric.cpp:2029-2040`:

    return state->mailbox_ready[mailbox] != 0 &&
           state->mailbox_seq[mailbox] == seq &&
           state->mailbox_len[mailbox] == byte_len ? 1 : 0;

`hm_rdma_inline_ready` requires an **exact** length match. Growing the record to 12 bytes
would turn a deterministic `HM_ENGINE_E_PROTOCOL` into a 30 s `wait_links` timeout on
both sides. Test [F] proves this with the real `hm_rdma_inline_accept` /
`hm_rdma_inline_ready`: an 8-byte peer record is ready for an 8-byte expectation and
never ready for 12.

Why not just bump `(7u<<16)` to 8: that is one shared counter. Two independent features
that both claim "version 8" collide. Test [H] demonstrates the collision
(`0x00080000 == 0x00080000`, barrier accepts, frames differ) and shows the digest field
keeping three different contracts distinct (2100 / 3428 / 563).

## 5. Confirmations requested

| Item | Verdict | Evidence |
|---|---|---|
| Same-version compatibility | Uniform base accepts; uniform C10 accepts | [D] masks 0 and 7, rejected=0/3 |
| Mixed-rank permutations | All 6 mixed masks reject on **all 3 ranks** with `HM_ENGINE_E_PROTOCOL` | [D] |
| Partial restart | Any subset skew rejects on every rank | [D] |
| Reverse rollback | Symmetric: a C10 rank rejects a base peer and vice versa | [D] |
| Schema size | Record 8 B, cap 96 B, unchanged; guard `static_assert`ed and compiled | [F] |
| Endianness | Digest is a `constexpr` over explicit little-endian byte shifts; a memcpy-based scheme would publish `0x969fe494` instead of `0x2cb15222` | [G] |
| Option disagreement | All four preflight bits still discriminate identically in both revisions; `dist_index` still negotiated only at readiness; readiness signature byte-identical to pinned | [E] |
| 4096 rows: 5 vs 1 | 5 rounds at 2561 words/row vs 1 round at 513 words/row | [B] |
| Pre-fix silent acceptance | Preflight word `0x00070000` identical, barrier accepts, frames differ | [C] |
| Future version collision | Naive v8 collides; digest field separates three contracts | [H] |
| Reachability | `late_dead` true for a real prefill slice | [K] |
| Exchange path cannot catch it | Both tables pass `allgather_index_chunk`'s local validation | [J] |

**Cross-build frame sweep** ([I], real `pack_frame` + `validate_chunk_frames`): a C09
dead-wire frame read by a base full-stride receiver was rejected at every sampled row count
(4, 8, 64, 341, 342, 1024, 1366, 1367, 2048, 4096, 8192 — 11 rejected, 0 accepted). That is
data-dependent, not structural: the round-count mismatch is invisible to
`validate_chunk_frames`, which is why the fix is at the preflight and not in the validator.

## 6. Preserved

No default changed. No test changed. No inference semantics changed: the delta touches only
a startup barrier word and adds pure `constexpr` functions to a header. It is computed once
at connect; there is no hot-path cost, no added sync, copy, allocation, lock or log. It only
adds a check, never relaxes one.

## 7. Command

    bash work/c10/tests/run.sh

One job, `taskset -c 14`, `ulimit -v 786432` (750 MiB), `ulimit -f 16384`. Rebuilds the
generated sources, compiles `g++ -std=c++20 -O2`, runs `out/test_preflight`. Log in
`work/c10/out/test.log`.

## 8. Artifacts (relative to `work/c10`)

| Path | sha256 |
|---|---|
| `delta.patch` | `f42dbe95e577af0069ac399da2db2d317babc7261901199c0959ef7f69df343d` |
| `src/dist_index.hpp` | `025e722e8d834880bb14587280bd5af763c8cf27f70851aa450040f9e2954d49` |
| `src/engine.cpp` | `531f3d5a47bfc518c2bc3370448ff62360d7a9a0e958a7c16b5132188d4d4e8f` |
| `tests/test_preflight.cpp` | `569a5281c1adfcd0fa5c83ed6435cff94872c0412060680e59ddbb1eef0e9481` |
| `tests/extract_sources.py` | `1478caa9f6c57d6d734f00abd99c901922e9f9238d0f9b9bbe2c07c9965228ae` |
| `tests/generated/sources.hpp` | `7c2bd39844b74dc0dc0c9585ee62719ae923b97008c9d57cad68eb0fd870ea05` |
| `tests/run.sh` | `1489a7b9970ddbfa48f867e48bc9c4743b5d9851c19bb51da6176b9d82164a49` |

Total scratch 376 KiB. Pinned inputs re-verified against `manifest.sha256`: 0 mismatches.

## 9. How the tests use the actual code

44 blocks are extracted verbatim from the pinned files (and from the C10 delta) into
`tests/generated/sources.hpp` with origin path, first line and line count. Test [A]
re-reads each origin file at run time and compares the slice with the compiled-in text, so
the tests can only exercise byte-identical pinned code. The three frame variants are three
separate translation units, each including its own `dist_index.hpp` inside a distinct
namespace, and each shim only forwards to the real `chunk_count` / `build_chunk_plan` /
`pack_frame` / `validate_chunk_frames`.

The only stand-in is `tests/engine_stub.hpp`, which supplies the `Engine` members the two
identity functions read, with the names and types from `runtime_internal.hpp`. It is never
used to compute an identity.

## 10. Limitations and what was not verified

- The patched `engine.cpp` as a whole was **not compiled** (it needs HIP). The two patched
  regions were compiled verbatim, including the new `static_assert`s and the barrier record.
- The transport's behaviour under mismatched `hm_rdma_allgather_bytes` tables was not
  executed (no RDMA, no cluster). Only the runtime-level validation in
  `allgather_index_chunk` was exercised.
- The dead-chunk *local* block validation added by C09 lives in `index_queries_dist`
  (`forward.cpp`, HIP) and was not executed; the shared `validate_block_list` it calls is
  exercised directly and through `validate_chunk_frames`.
- The identity field is 12 bits, so two *arbitrary* different future contracts collide with
  probability 1/4095. The base-vs-C09 case is deterministic, not probabilistic: the field is
  `static_assert`ed non-zero while a pre-field build publishes 0 in the same bits. Any
  future wire change must extend this field.
- Same-version rank agreement on `wire_blocks` rests on C09's own claim that the mode is
  derived from the broadcast `StepPlan` (`forward.cpp:3009`). Version skew is the case in
  scope; same-version disagreement would not be caught by a build identity.
- No speed claim is made and none is measurable here: the change is a connect-time barrier
  word. Nothing was benchmarked, and no measurement was taken on hardware.

## 11. Smallest next implementation

Extend `wire_caps()` with a bit per future frame shape, and add a
`static_assert` that `wire_identity()` changes whenever any digest input changes, so the
field cannot silently stop tracking the contract.
