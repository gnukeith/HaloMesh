# D75 / F04 plan: minimal first-divergence capture and replay

[Local workflow details omitted.]

## Current full path / cost

- A real target step resolves a `StepPlan` (`engine.cpp:1592-1630,1773-1800`, `spec.cpp:202-215`), groups contiguous slot rows into runs (`forward.cpp:2749-2769`), runs 40 layers plus RDMA collectives, then projects emitting rows to logits (`forward.cpp:2200-2277`) and picks greedy tokens (`runtime_ops.hip:1585-1630`, `collectives.cpp:808-858`). The runtime also keeps transaction snapshots/journal state for verify (`forward.cpp:2770-2786,3175-3214`) and prefix capture/restore paths (`prefix.cpp:763-808`).
- The observed historical client facts in `brief.md` do not localize the stock/v4b/v6 equal-token counts or the reported 165 cold / 120 cached stock positions. The full-path cost breakdown is unknown; this task adds no performance measurement.
- The minimal path needed for localization is one synthetic focal row at layer 0:
  - HC projection dispatch changes arithmetic order at M=1 vs M>=2 (`runtime_ops.hip:75-87,172-219,479-521,584-592,4928-4960`).
  - All-FP8 Q_A/KV has a GEMV-vs-small-GEMM change at M=1 vs M>=2; WO_A changes from the grouped row tree to the 8-wave tile at M=16 vs M=17 (`linear.hip:203-253,351-409,591-678,2533-2743`, `forward.cpp:173-187`).
  - Non-spec vs K3 (K=3 fixed drafts) gives M=N vs M=4N: N=1 crosses the M=1 specializations; N=2/4 stay same-order; N=8 crosses 16/17 (`runtime_ops.hip:172-219,4928-4960`, `linear.hip:2664-2743`). Graph/run/path descriptors change with mode and row count (`forward.cpp:1581-1591`, `multirun_ffn_graph.hpp:179-223`).
- Instrumentation cost (CPU host prototype) is zero device work and bounded local bytes. No timings here are performance claims; capture/readback would need a separate bounded-budget hardware protocol.

## What to remove / keep out

- No in-place engine edits. No patch to `reference-wave8` or `reference-v8`.
- No new dependency, no dashboard, no server/listener, no network, no real prompts, tokens, IDs, weights, logs, or host paths inside captures.
- Capture format is minimal line-oriented synthetic data (< 4 KiB per capture): one header, schedule/graph/cache/row-shape descriptors, ten ordered state records, one winner record, FNV-1a integrity trailer. Delete generated captures and binaries after verification; keep only source, PLAN.md and REPORT.md.

## Assumptions (fixed, declared per capture)

- Synthetic focal identity: synthetic history tag, synthetic weights tag, synthetic token IDs, focal absolute position 192 (< kIndexTopK=512 for single-run graph shape), no prompt text, no real IDs.
- Fixed paired cases: same sessions N in {1,2,4,8}, same focal row (slot 0, row 0, position 192, token 1001), same synthetic weights, same all-FP8 attention dtype configuration, same fixed tier-1=off option, same `prefix_roundtrip` cache operation, fixed drafts K=3 on K3 side (grant explicitly fixed; default adaptive caps at 2/drops above 3, see `runtime_internal.hpp:653-674`). Non-spec side has K=0 and M=N; K3 side has M=4N. This is a synthetic pairing contract, not a claim about a historical run.
- Synthetic fixture is sparse and exact: all-one expanded embedding (sum of squares exactly 20480, so reciprocal RMS is exactly 1.0 under the source formula); HC weights at chunk starts 0/320/640 = 1, -1, 2^-25; FP8 fixture one nonzero unit activation per first three 32-channel groups with E4M3 +1/-1/+1 and UE8M0 127/127/102 (same fixture family as `cycle/a64/repro.cpp`). No device rsqrt or Sinkhorn approximation is emulated.
- Greedy tie rule: `k_logits_argmax` selects greater value, and on exact equality the lower token ID (`runtime_ops.hip:1591-1626`); `inline_pick_batch` preserves that merge rule (`collectives.cpp:836-852`). Temperature 0 fixed.
- Stored projection: a synthetic focal hidden projection slice (`x_norm` row ports [0..7]) is captured/restored in the same way `capture_prefix` stores the final normalized hidden row and `restore_prefix` copies it (`prefix.cpp:763-808`, `runtime_ops.hip`/`forward.cpp` store boundaries); the harness uses this to test persistence and cache/restore localization, not to emulate a 40-layer model.
- Graph eligibility model mirrors the source guards: single-run single-slot graph (`forward.cpp:1581-1591`, `runtime_internal.hpp:1197-1203`), multirun FFN deny/allow checks (`multirun_ffn_graph.hpp:179-223`). Fixed options: HIP graphs on, multirun FFN graphs on (legacy 2/4/8), replicated decode on, CP/pipe/YOCO/dual/ordered/image off.
- Any digest screening is confirmed by direct byte comparison; `first unequal` means unequal storage bytes at the same schema layout. Truncated or incomparable captures produce no conclusion.

## Conditional end-to-end opportunity and counterargument

- Opportunity: if an authorized development-device capture ever shows identical inputs/row/position/weights/flags, a changed dispatch order, and a reproducible first unequal state, the same replay format can trace that bit difference through the stored projection and greedy winner. That would distinguish an arithmetic-order cause from schedule/graph/cache/row-shape confounders and suggest a targeted exact-path experiment (for example aligning M=1 HC/FP8 specializations or M=16/17 WO_A reduction order) before any claim about tokens or speed.
- Counterargument: a CPU sparse fixture is not device evidence. The 864 equal positions in the archived record may simply mean the historical inputs never hit a sufficient cancellation, or the divergence was rounded away, or it came from cache/schedule/inputs. Even a real first unequal bit may never reach the stored projection or change a winning ID. Aligning arithmetic could cost performance or change accepted drafts; the brief forbids claiming any historical token mismatch from this work.

## Minimal disproof

The prototype is falsified if any of these occur:
1. Same exact synthetic inputs on two captures with equal arithmetic order but different bytes (unexplained numerical difference without dispatch condition).
2. A dispatch-order difference with equal inputs whose outputs are bitwise equal on the natural fixture (then that boundary is not a numerical difference; placebo N=2/N=4 tests this).
3. A winning-token change without any unequal logit state under the source tie rule, or a changed winner record not reproduced by recomputing argmax from captured logits (caught as corrupt).
4. A stored/restored projection mismatch treated as arithmetic without a cache/restore distinction.
5. A truncated or incomparable history producing a localized first difference or winner conclusion.
6. A low-bit FP32 difference that rounds to the same BF16 stored projection being reported as persisted.

## Exactness

- C++20 host code compiled with `-O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` (assertions on; GCC and Clang checked). Bit patterns are emitted as explicit hexadecimal little-endian bytes; BF16 rounding uses the archived `formats.hpp` helper (`hm::bf16`), and sparse host reductions implement the exact source order:
  - HC: `k_hc_proj_split<1>` block_sum + sequential 8-part total vs `sum_wave` 32-lane + tree over eight splits (`runtime_ops.hip:75-87,172-219,479-521,584-592`).
  - FP8: GEMV 32-lane tree vs small-GEMM ascending wave sums (`linear.hip:203-253,351-409,2533-2660,2664-2743`).
  - Winner: `k_logits_argmax` tie rule with direct recomputation at replay.
- All expected fixture bits/winner IDs are computed independently by hand in the selftest assertions, not read from the capture under test.
- Digest per state is FNV-1a 64 for screening only; direct byte comparison decides equality. File checksum trailer catches truncation/corruption.

## Independent validation

[Local workflow details omitted.]
- A read-only reviewer should run the provided build/selftest command on CPU 13, then write a blind test from the brief: malformed capture, mismatched history, truncation, injected bit, same-input replay, and verify the verdict strings and first-difference coordinates without looking at implementation expectations. Preserve negative findings.

## Future isolated hardware protocol (required work, not performed here)

1. Authorized development device only (no target cluster/RDMA/network): matching reference-wave8/v7b build, pinned manifest/ABI/flags, verified kernel symbols/ISA/instruction order for the affected paths (HC split/rows, FP8 GEMV/small-GEMM/grouped rows/tile, head argmax).
2. Add default-off compile-time/environment-gated focal-row capture with bounded readbacks; synthetic inputs only; no prompt/log/ID material; no hot-path allocation; verify instrumentation-overhead budget separately from any performance measurement.
3. Repeat identical synthetic trials with equal incoming state; freeze actual plan after resolution (rows, runs, positions, slot mapping, original/launch sizes, layer, rank, dtype/ZIP/replication, graph/fusion flags). Confirm trial-to-trial determinism.
4. Capture local equality bits and first unequal scalar/index for only the focal row at embedding/expansion, HC raw/mix, normalized input, Q_A pre-norm, KV, packed KV, visible key order, MLA packed, WO_A, post-attention residual, prefix stored/restored projection, head logits/top-two/winner. Confirm dispatch actually changed and inputs were equal at the first unequal state.
5. One-variable control that removes the difference: change only the launch shape across the threshold (e.g., M 1/2, 16/17) with peer content/operands fixed; separately change peer content at fixed M, cache hit, graph on/off, capture active, and rank shard order. Verify output matches the declared source order in a host reference.
6. Trace persistence through window ring/pages, compressor pairs, prefix `x_norm` capture/restore, snapshot pages, rollback journal, then head logits/top2/winner under greedy tie rule. A token change requires a changed selected ID under that rule. Sampled modes (`temp>0`) need a separate lossless/proposal verification protocol.
7. Multi-rank validation of `inline_pick_batch` / `agree_token` tie merge and equal logits across ranks; rollback/wrap tests (four-row verify start 126, valid rows 1..4, away-from-wrap repeat).

## Retention and fallback experiment

- Retain only `work/d75/{PLAN.md,REPORT.md,d75_first_divergence.cpp}` (plus checksums in REPORT). Delete the compiled binary and all temporary captures after verification.
- If hardware capture is unavailable or unauthorized, retain the CPU prototype and its negative/placeholder findings; no engine change.
- If a reviewed hardware run reproduces a first varying bit with equal inputs and a threshold-only control that reproduces/removes it, keep the capture/replay schema and add the hardware boundary trace behind a default-off diagnostic delta; re-verify exactness and measure instrumentation cost separately before any performance claim. If trials vary without a threshold change, escalate to state/ordering investigation before attributing to dispatch.
