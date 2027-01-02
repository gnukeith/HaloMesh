# D289 PLAN — compare complete synthetic pre-sampling logits with bounded memory

Owner `work/d289` only. Lock/core `3`. One writer, one job. Coordinator F is integration owner
[Local workflow details omitted.]
production edits. Decision checkpoint 15:36 UTC.

## Inputs (verified accessible at outset; read-only; sha256 bound in `out/inputs.sha256`)

- `Q/d241` (manifest verified)
- `Q/d263` + `supplement.sha256` (manifest + supplement verified)
- `Q/d266` (manifest verified)
- `Q/d272` (manifest verified)
- `Q/md6` (manifest verified)
- `V/runtime/src/forward.cpp`, `V/runtime/src/spec.cpp`,
  `V/runtime/src/collectives.cpp` (V = `../reference-v8/kernels` relative to cycle)
- Supporting V source consulted only to verify constants/formula used by the named files:
  `V/runtime/src/runtime_internal.hpp` (kVocab, kSpecQMaxHeadRows, head_chunk, HeadRows),
  `V/runtime/src/math.cpp` (`split32_extents`, `bf16_to_f32`), `V/runtime/src/loader.cpp`
  (`head.weight` row32 split, `head_rows = head.rows`). No other workspace was accessed.

All referenced input manifests were checked present and valid (`sha256sum -c --quiet` rc=0
for d241/d263/d266/d272/md6; d263 `supplement.sha256` rc=0). No missing input.

## Problem and decision

D241 showed that its emitted decision frame at ordinal 37 could not see a changed non-top
score (`decision_capture.hpp` lacks complete shard words; actual emitted `pk[r][2]` was 0
and `nontop_base`/`nontop_actual` frames were identical). A top-1/winner/summary digest cannot
establish equality of pre-sampling logits. D289 decides whether a stand-alone, two-arm,
synthetic CPU comparator at the exact point before any argmax or draw can bitwise establish
equality of all three complete shard rows with bounded memory, deterministic stage/coordinate
diagnostics, and no output content leakage.

## Falsifier

Hypothesis H1: a streaming two-arm comparator that binds ordered rows, active mask, epoch,
history, sampling mode and affirmative rank evidence, then compares every 32-bit word of all
three local shard rows in fixed chunks, with no digest/sentinel/float equality shortcut, can
return `EQUAL` only when every required word is present and bitwise identical, and otherwise
return the earliest `MISMATCH` (stage, ordinal, rank, local coordinate) or `UNKNOWN` when
incomplete.

Falsified if any of:
1. a one-bit change in the last shard (rank 2) or a non-winning logit is reported `EQUAL`
   (including the D241 ordinal-37 non-top change);
2. a changed greedy vs sampled mode, ordered input, active mask, epoch, history, rank
   evidence, or wrong shard split is reported `EQUAL`;
3. a missing non-winning logit, missing last valid rank-2 word, missing peer, or tail-only
   history is reported `EQUAL` instead of `UNKNOWN` with the earliest incomplete coordinate;
4. legitimate zero (+0/-0), BF16-edge derived words, NaN payloads, empty rows, or rank-2
   32-word stride padding are mishandled (zero as sentinel, NaN canonicalized/FP-compared,
   padding compared as logits, empty rows rejected, or +0 vs -0 not distinguished bitwise);
5. any digest (history chain or logits hash) establishes equality without word comparison;
6. result output contains a token ID, score, seed, or vector word/content;
7. additional comparator workspace grows with `kVocab` or row count beyond fixed chunk buffers
   plus bounded observation metadata.

Rival: D241-style top-1/winner-only frame or a cryptographic digest over shards; both fail
non-winning/logit completeness and digest-is-not-equality.

## Source contract checked (read-only)

- V/runtime/src/runtime_internal.hpp:37 `kVocab = 129280`; math.cpp:19-22
  `split32_extents(dim,out)`: blocks=dim/32, base/rem split over 3 ranks. For 129280 this
  gives **43104 / 43104 / 43072** (blocks 4040 = 1346*3 + 2; 1347*32,1347*32,1346*32).
- collectives.cpp:806,866-867,918: offsets `{0, sizes[0], sizes[0]+sizes[1]}` used
  by `inline_pick_batch` and `gather_full_logits_batch_owned`; no kVocab-wide equal split.
- runtime_internal.hpp:133-135,1471: `kSpecQMaxHeadRows = 43104`; `spec_q_logits` row stride
  is 43104 for all ranks, so rank 2 (43072 valid words) has 32 trailing padding words per row.
  gather calls pass `head_rows` (local valid width), never padding.
- forward.cpp:2910: `valid[r] = plan.rows[r].kind == 0 ? 1 : 0` is what is uploaded to
  `row_mask_dev` at 2917 (active mask contract).
- Pre-argmax/pre-draw point:
  - unfused greedy: `HeadProjection::prepare` forward.cpp:2296-2332: `load()` fills
    `index_logits` (linear_bf16_to_f32 at 2281), then `ops::logits_local_argmax` at 2318.
    Fused `head_gemv_local_argmax` at 2302-2315 has no materialized FP32 row (informative gap).
  - sampled: `HeadProjection::sample` forward.cpp:2337-2343 -> `sample_row` forward.cpp:550-577:
    pre-draw local logits before `logits_local_argmax` (557), `logits_local_gumbel` (565), or
    `gather_full_logits`/`sample_logits` (571/574).
  - source greedy classification: forward.cpp:556 `!(sp.temperature > 0.f)` and
    runtime_internal.hpp:889 `HeadRows::build` `row_greedy = !(sp.temperature > 0.f)`.
  - empty emitting rows: HeadRows::build `size=0`; `HeadProjection::prepare` returns OK when
    `!head.size`; `inline_pick_batch` returns OK when `!count` (no exchange).
- History: D266 adds `chain_state` (0 off/1 exact [0,end)/2 unknown origin), `chain_owner`,
  and requires full ordered [0,end) identity; tail-only restore is not full identity. D289
  matches ordered history words + header directly; it never uses chain digest as equality.
- Rank evidence: D272 shows missing peer cannot be inferred from payload bytes (legitimate
  zero score/id exists) and requires affirmative per-rank exchange evidence. D289 models a
  3-bit affirmative evidence mask and fails closed to `UNKNOWN` if any rank bit is absent.
- BF16 edge: math.cpp:61-67 `f32_to_bf16` / `bf16_to_f32` (BF16->F32 is `b << 16`, no NaN
  canonicalization on widen). Comparator compares FP32 bit patterns directly; fixture derives
  edge words by the exact widen rule.

## Comparator model

Stages checked in fixed order; first definite mismatch or first incompleteness wins:
1. `ordered_inputs`: ordered `RowPlan`-equivalent fields (seq_id, abs_pos, token_id, kind,
   flags, slot_index, image_embed_row) per row, field index 0..6.
2. `active_mask`: uploaded mask byte (`kind == 0 ? 1 : 0`) per row.
3. `epoch`: step_id, kv_generation, prefix scope/start/end/token_end, 7 prefix cuts
   (field index 0..12).
4. `history`: header state/begin/end/owner_lo/owner_hi then ordered token words; full
   `[0,end)` required; flat local coordinate = 0..4 header, 5+i token i.
5. `sampling_mode`: per-row greedy (`!(temp>0)`) vs sampled mode byte; mismatch at row.
6. `rank_evidence`: if rows>0, require shard widths == {43104,43104,43072}, stride >= width,
   and affirmative 3-rank evidence mask == 0b111 on both arms; otherwise `UNKNOWN` at first
   offending/missing rank. Empty rows skip rank evidence and logits (source contract).
7. `logits`: for each ordinal 0..rows-1, each rank 0..2, each local coordinate chunk of
   fixed `kChunkWords = 1024` words: fetch both arms; any short return is `UNKNOWN` at the
   earliest missing local coordinate; then compare `uint32_t` words one by one and return
   `MISMATCH` at earliest differing `(ordinal, rank, local)`. Padding coordinates
   `[width, stride)` are never fetched or compared. No digest is computed or compared.

Result surface is only `{verdict, stage, ordinal, rank, local}` (plus case label and
separate aggregate counts in benchmark). No token IDs, logit scores/bits, seeds, or vector
contents are emitted.

## Tests / controls (deterministic bounded synthetic)

Positive/edge `EQUAL`: same arm, mixed greedy/sampled rows, empty row set, empty active-mask
row, all-zero logits row, legitimate ±0, BF16-edge words (subnormal/max-finite/±inf/NaN
payloads), NaN equal bits, rank-2 padding mutation ignored, longest valid last word equal.

Mismatch (`MISMATCH` + exact tuple): mutation only in last shard rank 2 at last valid word
(ordinal 1, rank 2, local 43071); D241 ordinal-37 non-top change (40 rows, rank 0, local 17);
chunk boundary rank 1 local 1024; +0 vs -0 bit difference; NaN payload difference; ordered
input abs_pos/order changes; active-mask flip; epoch step/kv_generation/prefix change;
history header/token change; sampling mode greedy↔sampled change; stage priority with earlier
input mismatch plus later logit mismatch.

Incomplete (`UNKNOWN` + earliest tuple): missing non-winning logit (short fetch at ordinal 0,
rank 1, local 7), missing last valid rank-2 word (local 43071), missing peer rank 2 evidence,
wrong shard split, missing row, tail-only history, one-arm non-empty vs empty.

## Measurement and bounds

Benchmark rows `{1, 2, 8, 128}`: report words compared, bytes read (2 arms), fixed comparator
workspace bytes (2 x 1024-word buffers + state), bounded per-row observation metadata bytes,
median/min/max CPU time (`CLOCK_PROCESS_CPUTIME_ID`, 5 runs, no excluded warmups) for full
validation and fetch-only, per-row/per-word cost, and process peak RSS from `/usr/bin/time -v`.
No external streams/services; no ordinary capture; no production bytes or CPU claimed (stand-
alone synthetic validator only). Work product is confined to `work/d289`.

## Command

`bash work/d289/run.sh` (inside worktree; runs under
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/3 taskset -c 3`, with
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d289/out`).
Compile flags: `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.

## Gaps / next named consumer

No engine/HIP build or real logits were executed; this is L1/L2 synthetic + L3 host
execution of a standalone comparator, not instrumentation readiness or native parity.
Fused head argmax path does not materialize complete logits (forward.cpp:2302-2315), so a
production capture point would need a pre-argmax materialization mode or explicit logging of
that gap. Coordinator F owns any integration; named next test: F wires this comparator only
standalone against synthetic arms, then (if wanted) adds an opt-in pre-argmax/pre-draw
producer witness and reruns all D289 controls plus D241/D266/D272 regressions.
