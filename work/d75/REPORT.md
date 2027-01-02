# D75 / F04 report: minimal first-divergence capture/replay

[Local workflow details omitted.]

## Artifacts (relative paths)

- `work/d75/PLAN.md` — pre-work plan and protocol record.
- `work/d75/d75_first_divergence.cpp` — self-contained C++20 host prototype: synthetic focal-row capture writer/parser, replay comparator/classifier, selftest, small CLI.
- `work/d75/REPORT.md` — this report.

All generated binaries, captures, and `.check` scratch outputs were removed. Source/plan checksums (SHA-256):

```text
1cd076b241c4c650f6221c8958f248cb477c609833a5c5b4c1676ea47c108598  d75_first_divergence.cpp
ab16b511c1a713233d0da07fb73f8e809f81770add4e9b0a8abb4274cdfb4552  PLAN.md
```

## Inputs inspected

- Designated inputs: `cycle/brief.md`, `cycle/a64/{README.md,repro.cpp}`.
- Read-only `../reference-wave8` (v3d control plane + v7b kernels). No `../reference-v8` behavior is used; a directory listing diff only confirmed it is a distinct snapshot not conflated with wave8.
- Prior F04 reading was completed: `kernels/hip/selection.hpp` (indexer selection helpers, not part of layer-0 focal path), `kernels/hip/variants.hpp` (benchmark per-launch Load/Panel choices, not runtime K3 dispatch), and the K3 verification source path:
  - draft seeding/rows: `control-plane/src/ffi.rs:3404-3450,3907-3934`; `kernels/runtime/src/engine.cpp:1592-1630,1773-1800`; `spec.cpp:202-215,1358-1428`; `runtime_internal.hpp:653-674`.
  - run grouping and row validation: `forward.cpp:2749-2769,2976-3038`; `runtime_internal.hpp:867-891`.
  - graph/FFN graph gates: `forward.cpp:1581-1591`; `runtime_internal.hpp:1197-1203`; `multirun_ffn_graph.hpp:179-223`.
  - layer-0 arithmetic boundaries: `runtime_ops.hip:75-87,155-219,479-592,4928-4960`; `linear.hip:203-253,351-409,591-678,2533-2743`; `forward.cpp:173-187,930-993,1413-1426,1835-1856`.
  - head projection, greedy argmax/tie/merge: `forward.cpp:2200-2277`; `runtime_ops.hip:1585-1630`; `collectives.cpp:808-858`.
  - stored/restored projected hidden row and prefix capture: `prefix.cpp:693-698,713-738,763-808`; `snapshot.hpp`; `snapshot.cpp`.
  - archived host helpers: `kernels/hip/formats.hpp` (`hm::bf16`, `hm::expand`, `hm::fp8`, `hm::scale`, `hm::dense_accumulate`).
- No public web research was assigned or performed; no URLs are cited.

## What the prototype does

For one synthetic focal row (slot 0, row 0, synthetic position 192, token 1001, synthetic history/weights tags; no prompt/ID/weights read or emitted), it builds paired non-spec vs K3 captures for fixed sessions N in {1,2,4,8}. K3 uses an explicitly fixed 3-draft grant (so M=N for non-spec, M=4N for K3; the source default adaptive cap is noted at `runtime_internal.hpp:653-674` and deliberately not used as a pairing assumption).

Each capture records:

1. **Schedule**: slots, rows, `spec_verify`, run counts/order tag, focal slot/row/position/token, draft grant.
2. **Graph**: HIP graph option/eligibility/shape/mode and multirun-FFN eligibility/deny/key (from source guard shape).
3. **Cache**: mode, prefix-capture flag, hit-token count, stored/restore presence, and live-vs-stored-vs-restored projection integrity.
4. **Row shape**: row count, launch original/offset/projection launch, padded flag, per-projection launch and reduction-order identifiers for HC, FP8 Q_A/KV, FP8 Q_B, FP8 WO_A, and head.
5. **Ordered numeric states** (little-endian hex bytes, FNV-1a digest per state, direct byte comparison in replay):
   - `embed_expand_bf16` (16 BF16 operand slice),
   - `hc_mix_fp32` (HC column-0 raw mix),
   - `fp8_q_a_kv_stored_bf16`,
   - `fp8_q_b_stored_bf16`,
   - `fp8_wo_a_stored_bf16`,
   - `x_norm_live_fp32` (8-port synthetic focal hidden projection before BF16 store),
   - `x_norm_live_bf16`,
   - `x_norm_stored_bf16` (checkpoint stored projection),
   - `x_norm_restored_bf16` (restored projection),
   - `head_logits_fp32` (8 synthetic candidate logits computed by exact sparse `dense_rows` order).
6. **Winner record**: winner token, top-1 bits, top-2 token/bits, tie count; replay recomputes `k_logits_argmax` from `head_logits_fp32` and the fixed synthetic candidate tokens {11,23,37,41,53,67,79,97} and rejects inconsistent records.
7. **Integrity trailer**: `END` plus FNV-1a checksum over the payload; missing/partial input is `TRUNCATED`, checksum/digest/winner inconsistency is `CORRUPT`.

### Pairing and comparability rules

Replay refuses (`INCOMPARABLE`, no comparison or winner conclusion) when session count, focal slot/row/position/token, synthetic history/weights tags, dtype/fixture/tier-1 option, or head-token schema differ, or when the boundary layout is incomplete/reordered. Non-spec vs K3 is only accepted with matching session count and fixed draft grants; same-mode pairs are accepted as controls. `TRUNCATED` and `CORRUPT` captures never produce a first-difference or winner claim.

### Classification / localization rules

- Metadata fields are compared separately: `SCHEDULE_DIFF`, `GRAPH_DIFF`, `CACHE_DIFF`, `ROW_SHAPE_DIFF`. Cache fields differ or a live/stored/restored projection integrity check fails for `CACHE_DIFF`; a projection differing only because its upstream live value differed is *not* classified as a cache fault.
- `first_unequal_state` is the earliest ordered numeric state with unequal bytes; scalar index, byte index, lowest differing bit within the scalar (LSB=0), and both scalar words are reported. File state hex is little-endian byte order; displayed scalar words are numeric hexadecimal (`33000000` means FP32 bits `0x33000000`).
- `first_unequal_stored_projection` is the earliest unequal stored BF16 projection state (`fp8_q_a_kv_stored_bf16`, `fp8_q_b_stored_bf16`, `fp8_wo_a_stored_bf16`, `x_norm_stored_bf16`). `persisted_to_stored_projection`, `persisted_to_restored`, `checkpoint_live_eq_stored` and `checkpoint_stored_eq_restored` report whether a difference survived storage/restore.
- Dispatch attribution for the earliest difference requires: equal prior states/inputs, a changed arithmetic-order identifier (not merely a changed launch/row count), and unequal bytes at that boundary. Otherwise the verdict is `FIRST_DIFFERENCE_UNEXPLAINED`; if the operand boundary itself differs, `FIRST_DIFFERENCE_INPUT`.
- An FP32 difference whose downstream BF16 states, head logits, and winner all match is `FIRST_DIFFERENCE_TRANSIENT` (rounded away at storage), not a persisted difference.
- Stored-only or restore-only checkpoint differences while live/stored agree upstream are `FIRST_DIFFERENCE_CACHE_STORAGE` / `FIRST_DIFFERENCE_CACHE_RESTORE`.
- Winning token change is reported only when the recomputed selected token ID differs under the source greedy rule (greater value; exact equality picks lower token ID; `runtime_ops.hip:1591-1626`, merge rule `collectives.cpp:836-852`). Logit differences with the same winner do not count as a winning-token change. Digest equality is only screening; every comparison confirms it with direct byte equality (`digest_agreement`).

## Core results (synthetic, CPU host only)

All numbers below are synthetic fixture outputs, not device runs and not historical evidence. All-4 fixed paired cases, all-FP8 attention dtype config, tier-1 off, synthetic focal row at position 192, fixed K=3 grant:

| Sessions | Non-spec M | K3 M | Metadata diffs | First unequal state | First unequal stored projection | Winner non-spec -> K3 | Verdict |
|---:|---:|---:|---|---|---|---|---|
| 1 | 1 | 4 | schedule, graph (shape 0 vs 3), row shape | `hc_mix_fp32` scalar 0 bit 24 byte 3: `33000000` vs `00000000` (dispatch order `block_sum_seq8/split_r1` vs `tree8_wave32/split_r4`) | `fp8_q_a_kv_stored_bf16` (`0000` vs `3300`) | 23 -> 41 (ties 1 vs 2) | `FIRST_DIFFERENCE_DISPATCH_ATTRIBUTABLE` |
| 2 | 2 | 8 | schedule, graph (MR-FFN key), row shape (launch/rows) | none | none | 41 -> 41 unchanged | `NO_NUMERIC_DIFFERENCE` |
| 4 | 4 | 16 | schedule, graph (MR-FFN key), row shape | none | none | 41 -> 41 unchanged | `NO_NUMERIC_DIFFERENCE` |
| 8 | 8 | 32 | schedule, graph (MR-FFN key), row shape | `fp8_wo_a_stored_bf16` scalar 0 bit 8 byte 1: `0000` vs `3300` (dispatch order `grouped_tree_tiles32/grouped_rows_m8` vs `grouped_tile_w8_partial/grouped_tile_w8_bands2`) | `fp8_wo_a_stored_bf16` | 41 -> 37 (ties 2 vs 3) | `FIRST_DIFFERENCE_DISPATCH_ATTRIBUTABLE` |

Interpretation, limited to this synthetic fixture:

- N=1 crosses the M=1 specializations: HC `k_hc_proj_split<1>` block-sum/sequential total differs from M=4 tree (`hc_mix_fp32`), and FP8 Q_A/KV and Q_B GEMV trees differ from the M=4 small-GEMM wave partial sums; WO_A and head stay same-order. Winner changes 23 -> 41 under the lower-ID tie rule; multiple states differ, so this is not a single-cause token attribution.
- N=2/N=4 have different schedule, graph keys, launch shapes and even row counts/bands, yet all arithmetic-order identifiers match and every numeric state is bitwise equal: metadata/row-shape change alone does not imply a numerical difference (`NO_NUMERIC_DIFFERENCE`). This is the same-input placebo control.
- N=8 crosses the M=16/17 WO_A threshold while HC and FP8 Q_A/Q_B stay same-order (Q_A/Q_B band count changes but per-row wave sum order does not). First unequal state is WO_A stored BF16, followed through live/stored/restored projection, head logits and winner 41 -> 37.
- `graph_diff` in N=1 is the single-run graph shape key (0 vs 3), not a graph-vs-eager change; in N>=2 the decode graph is ineligible because runs.size()>1 and the differing graph field is the multirun-FFN key. Neither metadata difference alone produced a numeric difference; the numeric differences follow the changed arithmetic-order boundaries.

## Controlled divergences and controls (all selftest PASS)

17 selftest groups pass in identical output under GCC and Clang:

| Control | Setup | Key observed result |
|---|---|---|
| Same-input self replay | N=2 non-spec captured twice | `IDENTICAL`; no state/winner diff; winner 41 |
| Placebo N=2 / N=4 | non-spec vs K3, same operands | `NO_NUMERIC_DIFFERENCE`; schedule/graph/row-shape diffs only; winner 41 unchanged |
| Natural N=1 / N=8 | fixed non-spec vs K3 pairs | dispatch-attributable first unequal state; stored/restored persistence; winner changed (23->41, 41->37) |
| Transient FP32 low bit | N=2, flip bit 0 of `hc_mix_fp32` | first `hc_mix_fp32` bit 0 `00000000` vs `00000001`; no stored/restored/head/winner change; `FIRST_DIFFERENCE_TRANSIENT` |
| Visible HC divergence, same arithmetic order | N=2 non-spec vs K3 + forced tiny HC on K3 | launch differs (`split_r2` vs `split_r8`) but order is both `tree8_wave32`; `FIRST_DIFFERENCE_UNEXPLAINED`; persists to winner 41 -> 23 (attribution rejected because order did not change) |
| Stored projection bit | N=2, mutate only `x_norm_stored_bf16[0]` to `3300` | live equal, stored differs, restored copies it; `FIRST_DIFFERENCE_CACHE_STORAGE`; `cache_integrity_broken=yes`; winner 41 -> 23 |
| Restore-only bit | N=2, mutate only `x_norm_restored_bf16[0]` | stored equal, restored differs; `FIRST_DIFFERENCE_CACHE_RESTORE`; winner 41 -> 23 |
| Logit low-only | N=2, set token 97 logit to smallest FP32 subnormal | first `head_logits_fp32` scalar 7 `00000000` vs `00000001`; winner 41 -> 41 unchanged; `FIRST_DIFFERENCE_UNEXPLAINED` (no greedy causality) |
| Tie join | N=2, set token 23 logit to `33000000` | first `head_logits_fp32` scalar 1; top-1 bits unchanged `33000000`; ties 2 -> 3; winner 41 -> 23; merge rule test picks lower token 23 on equal score |
| Embed operand bit | N=2, flip bit 0 of operand slice `803f` -> `813f` (display `3f80` vs `3f81`) | `FIRST_DIFFERENCE_INPUT`; no dispatch attribution; winner unchanged |
| Graph-only | N=1 non-spec, `hip_graphs` off | `GRAPH_DIFF` only; graph eligible 1->0, shape 0->-1, mode graph->eager; `NO_NUMERIC_DIFFERENCE`; winner unchanged |
| Cache metadata only | N=2, `cache.hit_tokens` 0->128 | `CACHE_DIFF` only; `NO_NUMERIC_DIFFERENCE`; winner unchanged |
| Active capture flag | N=2, `cache.active_capture` 0->1 | `GRAPH_DIFF` + `CACHE_DIFF`; MR-FFN deny `ok` -> `active_capture`; `NO_NUMERIC_DIFFERENCE`; winner unchanged |
| Truncated histories | stop after `fp8_q_b_stored_bf16`; metadata only; all states+winner without trailer; cut bytes mid-line | all `TRUNCATED`; `comparable: no`; no first-difference or winner conclusion |
| Incomparable histories | different history tag, weights tag, sessions, focal pos, or dropped required state | all `INCOMPARABLE`; no comparison; dropped-state reason contains `layout:` |
| Corruption | flipped state hex (checksum mismatch); winner record changed with recomputed file checksum | `CORRUPT`; checksum mismatch caught; winner/logit inconsistency caught |
| Mutation check | scratch copy changing tie rule `t < bt` to `t > bt` | selftest failed at `self winner 41` (exit 1); source was not modified |

## Exactness and verification

Commands run (from `work/d75`; `$REF` is the supplied read-only `reference-wave8` path; assigned core 13; one job):

```sh
taskset -c 13 c++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -I"$REF/kernels/hip" d75_first_divergence.cpp -o d75_first_divergence
taskset -c 13 ./d75_first_divergence selftest
mkdir -p .check
taskset -c 13 clang++ -std=c++20 -O3 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -I"$REF/kernels/hip" d75_first_divergence.cpp -o .check/d75_clang
taskset -c 13 .check/d75_clang selftest

# CLI audit examples (scratch captures under .check; all deleted after verification):
taskset -c 13 ./d75_first_divergence capture --mode non_spec --sessions 1 --out .check/n1_a.cap
taskset -c 13 ./d75_first_divergence capture --mode k3 --sessions 1 --out .check/n1_b.cap
taskset -c 13 ./d75_first_divergence replay .check/n1_a.cap .check/n1_b.cap
```

(The `.check` scratch directory and compiled binaries were deleted after verification.)

Observed: GCC `EXIT 0`, Clang `EXIT 0`, both `SELFTEST PASS 17 groups`, identical selftest output; CLI replay N=1 printed `FIRST_DIFFERENCE_DISPATCH_ATTRIBUTABLE`, `first_unequal_state: hc_mix_fp32 scalar=0 bit=24 byte=3 a=33000000 b=00000000`, `first_unequal_stored_projection: fp8_q_a_kv_stored_bf16`, `winner: token_a=23 token_b=41 changed=yes`; N=8 printed `fp8_wo_a_stored_bf16 ... a=0000 b=3300`, `winner: token_a=41 token_b=37 changed=yes`; N=2/N=4 printed `NO_NUMERIC_DIFFERENCE`; truncated pair printed `TRUNCATED` with `note: no comparison or winner conclusion`.

Exactness notes:

- Compiler flags disable fast-math and FP contraction; assertions are required and enabled.
- Host reductions implement source order: HC block_sum+sequential vs 32-lane `sum_wave`+tree; FP8 GEMV lane tree vs small-GEMM ascending wave partials; grouped WO_A tree vs 8-wave tile; head `dense_rows` four-chain/wave order. Expected fixture bits were hand-derived/compared with `cycle/a64/repro.cpp` results: HC M=1 `0x33000000`, M>=2 `0`; FP8 Q_A/Q_B M=1 `0x0000`, M>=2 `0x3300`; WO_A M<=16 `0x0000`, M>16 `0x3300`.
- Fixture assumptions: all-one expanded HC input makes sum of squares exactly 20480 and reciprocal RMS exactly 1.0; sparse WMMA fragments are treated as exact (same assumption/limits as the a64 host witness); no device rsqrt/Sinkhorn approximation is emulated. Bit patterns in capture state lines are little-endian bytes; diff output scalar words are numeric hex and bit index is lowest differing bit in that scalar (LSB=0).
- Direct byte comparison confirms digest screening in every test; a mismatch between digest equality and byte equality is rejected as `CORRUPT`.
- The mutation check demonstrated a selftest failure when the tie rule was broken; it was run on a scratch copy only.

## Instrumentation versus performance (kept separate)

- This prototype is an **instrumentation/correctness** artifact. It makes no speed, throughput, latency, overhead, or hardware claim. No timers, benchmark loops, or device measurements were added; no engine hot path was edited. Its synthetic captures are bounded to a few KiB and are not a proposal to run per-step captures in production.
- Instrumentation cost is explicitly unmeasured. If a device diagnostic is later authorized, capture gating, readback bytes, synchronization, and effect on latency/TTFT/decode/prefill must be measured separately from any optimization claim and never folded into a performance result. No optimization is implemented or implied here.

## Required hardware work (future authorized protocol, not performed)

1. Matching build of the supplied `reference-wave8`/v7b kernels for the authorized development device; record manifest/ABI/build flags and exact actual dtype/ZIP/replication per rank (loader allows mixed dtypes; this host prototype fixes all-FP8 attention).
2. Add a default-off, compile-time/environment-gated focal-row capture with bounded readbacks (no prompt/ID/weight content, no hot-path allocation/logging). Verify dispatch/symbol/ISA order actually changed at the suspected boundary (`k_hc_proj_split<1>` vs `k_hc_proj_split<R>`/`k_hc_proj_rows`+finish, GEMV vs `small_gemm`, `grouped_fp8_rows` vs `grouped_fp8_tile`, head GEMM/chunk paths).
3. Repeat identical synthetic trials with equal incoming state, fixed focal slot/row/position/token/history/weights/flags and actual resolved plan (rows, runs, original/launch sizes, offsets, layer, rank, graph/fusion flags). Confirm trial determinism before attributing any difference.
4. Capture local equality bits and first unequal scalar/bit at embed/expansion, HC raw/mix, normalized input, Q_A pre-norm, KV, packed KV, visible key order, MLA packed, WO_A, post-attention residual, stored/restored prefix projection, head logits/top-two/winner. Verify inputs equal at the first unequal state and the dispatch condition actually differs.
5. One-variable control that removes the difference: change only launch shape across the threshold (M=1/2 and 16/17) with operands/peer content fixed; separately test fixed-M peer content changes, warm prefix-hit trimming (`ProjectionSlice` original/offset/padded launch), graph on/off, active capture, and cache restore. Confirm output matches the declared source order in a host reference.
6. Trace persistence through window ring/pages, compressor pairs, prefix `x_norm` capture/restore, snapshots, rollback journal (including four-row verify rollback at wrap start 126 and away from wrap), then head top-two/winner; require a changed selected ID under the exact greedy tie rule. Multi-rank: verify `inline_pick_batch`/`agree_token` tie merge and equal logits/tokens across ranks.
7. Test `temp>0` sampled paths separately (proposal/one-hot/lossless verification); this CPU prototype covers greedy temperature 0 only.
[Local workflow details omitted.]

## Limitations and negative findings

- No device run, no real weights, no model launch, no real prompts, no historical replay: the archived 864-equal-position / stock 165 cold / 120 cached observations are **not** explained, reproduced, or refuted here. The synthetic fixture only shows what the classifier/localizer can prove under declared conditions.
- Fixed all-FP8 attention config and fixed K=3 grant; default adaptive drafting (`runtime_internal.hpp:653-674`) can cap ordinary multi-session drafts at 2 or drop to 0, so historical actual M may differ from 4N.
- The synthetic `x_norm`/checkpoint/head projection chain is a port-binding test harness, not a 40-layer forward emulation. Stored projection is an 8-port synthetic slice mirroring where `capture_prefix` stores the final normalized hidden row and `restore_prefix` copies it; full window/ring/compressor/page/snapshot payloads and physical page mapping are not modeled.
- Warm-prefix `ProjectionSlice` trimming/padding (original/offset/padded launch) is representable in the capture schema but is not exercised in the fixed pure-decode paired cases (`original=rows`, `padded=0`); hardware protocol must include it.
- Graph/multirun-FFN eligibility is a host model of the source guards, not a GPU graph capture; MR-FFN table behavior (e.g., warm/cold capture, tx checks) is not exercised.
- FP8 host arithmetic relies on the same sparse-fragment exactness assumption as `cycle/a64/repro.cpp`; it is a projection-level counterexample, not general device matrix emulation. Device rsqrt/Sinkhorn rounding is not emulated (the HC fixture keeps reciprocal RMS at exactly 1.0).
- No multi-rank collectives, sampled decoding, rollback, prefix wrap, or performance/instrumentation-overhead measurement is included.
- Winner changes on the natural N=1 fixture involve multiple unequal states (HC and FP8 Q_A/Q_B); the report does not claim the first unequal state alone changed the winner without a one-variable control.
- The selftest uses `/tmp/d75-selftest-XXXXXX` transiently and removes it; `--dir` is available for a reviewer to retain their own audit captures at their own path.

## Sign-off

None. This is an unreviewed preliminary artifact; independent review and, if pursued, authorized hardware validation are still required.
