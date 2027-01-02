# D289 REPORT — compare complete synthetic pre-sampling logits with bounded memory

Owner `work/d289` only, lock/core `3`, one writer, one job. Coordinator F is integration owner
[Local workflow details omitted.]
production edits. Decision: **Go as a stand-alone synthetic validator only** (L1 math + L2
synthetic simulation + L3 host execution); not instrumentation readiness, not a production
capture hook, and not a speed/parity claim.

## 1. Inputs verified at outset (all accessible; none missing)

Read-only inputs verified before work (`sha256sum -c --quiet` rc=0; detailed hashes in
`out/inputs.sha256`, anchors in `out/binding.json`):

| input | status |
|---|---|
| `Q/d241` | manifest verified (8 files) |
| `Q/d263` + `supplement.sha256` | manifest + supplement verified (including `src/`, patch) |
| `Q/d266` | manifest verified |
| `Q/d272` | manifest verified |
| `Q/md6` | manifest verified |
| `V/runtime/src/{forward.cpp,spec.cpp,collectives.cpp}` | present; pinned hashes match |

V = `../reference-v8/kernels` relative to the cycle directory; Q = parent of dispatch
(`compare-v1`). Supporting V runtime files were read only to verify the exact split formula,
row stride, and head-row split used by the named files: `V/runtime/src/runtime_internal.hpp`
(`aeea9068…`), `math.cpp` (`ce7a3619…`), `loader.cpp` (`96d8b334…`); these are included in
`out/inputs.sha256`/`out/binding.json` as supporting sources. No other workspace was opened.
No input file was modified.

## 2. Problem, decision, hypothesis and rival

D241's emitted decision frame could not see a changed non-top score: its actual rows carry
only local top-1/winner evidence, so at ordinal 37 the changed non-top score produced
identical frames. A digest or winner-only record cannot establish equality of complete
pre-sampling logits. D289 decides whether an isolated two-arm synthetic CPU comparator at the
exact point before any argmax or draw can establish bitwise equality of all three complete
shard rows with bounded memory and value-free diagnostics.

- **Hypothesis H1:** streaming binding of ordered inputs, active mask, epoch, history,
  sampling mode and affirmative rank evidence, followed by word-by-word `uint32_t` compare of
  all three shard rows in fixed chunks (no digest, no sentinel, no floating compare), returns
  `EQUAL` only when every required word is present and bitwise identical; otherwise it returns
  the earliest `MISMATCH` or `UNKNOWN` at `(stage, ordinal, rank, local)`.
- **Rival:** D241-style top-1/winner decision frame or a digest over shard rows. Both drop
  non-winning logit differences or substitute a hash for exact word equality; neither can
  prove complete pre-sampling equality.
- **Disproof:** any `EQUAL` on a one-bit last-shard/non-top change, changed input/mask/epoch/
  history/mode/evidence/split, missing logit/peer/history/row, or any content leak in output.
  All falsifiers below failed to produce a wrong `EQUAL`; H1 holds on the tested controls.

## 3. Source contract checked (read-only)

- `runtime_internal.hpp:37` `kVocab = 129280`; `math.cpp:19-22` `split32_extents`:
  `blocks=4040`, base 1346, rem 2 -> **43104 / 43104 / 43072** words for ranks 0/1/2.
- `collectives.cpp:806,866-867,918` use `split32_extents(kVocab,…)` and offsets
  `{0, sizes[0], sizes[0]+sizes[1]}` (`0, 43104, 86208`); no equal split.
- `loader.cpp:491,1741`: `head.weight` uses `row32(kVocab,kHidden)` and
  `head_rows = head.rows`, so rank 2 has 43072 valid words. `runtime_internal.hpp:133,1471`
  `kSpecQMaxHeadRows = 43104` and `spec_q_logits` slab stride is 43104 for every rank ->
  rank 2 carries 32 trailing padding words per row `[43072,43104)` which are never logits.
- `forward.cpp:2910/2917`: active mask `valid[r] = plan.rows[r].kind == 0 ? 1 : 0`,
  uploaded to `row_mask_dev` at 2917.
- Exact pre-argmax/pre-draw point:
  - unfused greedy: `HeadProjection::prepare` (`forward.cpp:2296-2332`) after `load()` fills
    `index_logits`, before `ops::logits_local_argmax` at 2318; fused
    `head_gemv_local_argmax` at 2309 does not materialize an FP32 row (recorded gap).
  - sampled: `sample_row` (`forward.cpp:550-577`) with local logits before
    `logits_local_argmax` (557), `logits_local_gumbel` (565),
    `gather_full_logits` (571), or `sample_logits` (574).
  - mode: `forward.cpp:556` and `runtime_internal.hpp:889` classify greedy as
    `!(temperature > 0.f)`; mode is matched per row.
  - empty emitting rows: `HeadRows::build` size 0; `HeadProjection::prepare` and
    `inline_pick_batch` return OK without exchange, so zero rows short-circuit rank
    evidence/logits.
- History (D266): `chain_state` 0/1/2, owner, begin/end and full ordered `[0,end)` words are
  compared directly; `chain_lo/hi` digests are deliberately not used to establish equality.
- Rank evidence (D272): payload bytes (legitimate zero included) cannot prove presence; a
  3-bit affirmative evidence mask must be 0b111 for non-empty rows; missing bits yield
  `UNKNOWN`, never `EQUAL`.
- BF16 edge: `math.cpp:63-67` widens BF16 to FP32 as `b << 16`; fixture edge words use that
  exact widen rule and compare FP32 bits directly (no FP compare, no NaN canonicalization in
  the comparator).

## 4. Comparator artifact and semantics

Minimal executable artifact: `src/logit_compare.hpp` (standalone, no dependencies except
`<algorithm>/<cstdint>`, no allocation, no digest), driver/tests/benchmark `src/main.cpp`,
independent verifier `src/verify.py`, input binder `src/bind_inputs.py`. Fixed chunk size
`kChunkWords = 1024` (4 KiB per buffer; 8 KiB both arms); bounded observation metadata.

Fixed stage order; first definite mismatch or first incomplete evidence wins:

1. `ordered_inputs`: row count/order and 7 RowPlan fields (seq_id, abs_pos, token_id, kind,
   flags, slot_index, image_embed_row); field index `0..6`.
2. `active_mask`: uploaded mask bytes per row.
3. `epoch`: step_id, kv_generation, prefix_scope, prefix_start, prefix_end, token_end,
   7 prefix cuts; field index `0..12`.
4. `history`: header state/begin/end/owner_lo/owner_hi then ordered token words; full
   `[0,end)` required; flat local coordinate `0..4` header, `5+i` token `i`.
5. `sampling_mode`: per-row greedy/sampled byte; changed greedy vs sampled is a mismatch.
6. `rank_evidence`: rows>0 requires exact source split, `stride_words >= width` (rank-2
   padding permitted and untouched), and 3-bit affirmative evidence on both arms; missing
   rank/split/stride yields `UNKNOWN`.
7. `logits`: every ordinal, rank 0/1/2, fixed local chunks; short fetch -> `UNKNOWN` at
   earliest missing local coordinate; otherwise `uint32_t` word compare -> `MISMATCH` at
   earliest differing `(ordinal, rank, local)`. Padding `[width,stride)` is never fetched or
   compared. `EQUAL` requires complete traversal (`words_compared = rows * 129280`).

Result surface is only `verdict` and `(stage, ordinal, rank, local)` (plus the synthetic case
label and aggregate counts/timing in benchmark). `EQUAL` has null stage/coordinates. Output
contains no token IDs, scores, seeds, or vector contents; verifier scans all result files.

## 5. Command and artifacts

    bash work/d289/run.sh

Runs under `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/3 taskset -c 3`
with `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d289/out`, compile
flags `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.
Exit code 0; total wall/user 0.41 s; peak RSS 4492 KiB (<450 MiB); work folder ~200 KiB;
no external streams/services, no ordinary capture, no production edits.

Artifacts: `PLAN.md`, `REPORT.md`, `run.sh`, `src/{logit_compare.hpp,main.cpp,bind_inputs.py,
verify.py}`, `out/{d289_compare,results.jsonl,summary.txt,benchmark.json,verify.json,time.txt,
inputs.sha256,binding.json,checksums.txt}`, `logs/`. `out/d289_compare` is the built
standalone binary. `out/checksums.txt` lists hashes of sources and outputs (and `REPORT.md`
once regenerated after delivery).

Final key hashes (SHA-256): `src/logit_compare.hpp`
`735603233fede60de6096c896185e14da66a601c69d667bcc0b13777d8bcd480`; `src/main.cpp`
`84432aa8c2d9f7dcff8640dcb6bb82b129205f46f9effb6642ef1a2387af1955`; `src/verify.py`
`6003b55f0c1f56a69382527187d6952ec2958b76e270bd82cf4578f181ea0e32`;
`src/bind_inputs.py` `2cb1d6814121784ccc0d71e6d90d5344416846c1505a56bd85aa61af0e1a137f`;
`run.sh` `26fca0337748c0b2f3a2dea2582e1ea1133b6f2e54753e55ea1056498c525e62`;
`PLAN.md` `a97d045c31275dd72a8d7add0d1d4540417474f63ae8db922157de2c1fdbc87c`;
`out/inputs.sha256` `02307c6891bb61620841d9e85c742a049ad34bbdac52013407ae359884b9a831`;
`out/results.jsonl` `42f40f10124abb9db273c21dbeccf3dfedee3d1c6cfe189e60c181fd2d5afd0e`;
`out/summary.txt` `293f01fbdc40078329d9b94192abc246c8db6d94255da82bec9c876b3049fe70`;
`out/benchmark.json` `7d418a560e78a224445c44a40ae8a026438092dd8fc4a6f9fcebdb11ac1495f7`;
`out/time.txt` `7248f273e551318fa192841b41f94451c2c03d7596ed911da20d2033ed9d4743`;
`out/verify.json` `8dcbe6d9fcb095ac2e6fba01741767ce3632778a91a00f4b53a5bcf0c414a17f`.
(`out/binding.json` file hash in `out/checksums.txt`; `out/inputs.sha256` binds 56 input files,
21 source anchors, 6 manifests verified, V pins true.)

## 6. Expected vs observed — all statuses

`out/summary.txt` / `out/results.jsonl` (32 controls + 4 benchmark rows; internal
`checks=148 failures=0`; independent `verify.py` checks=345 failures=0):

| case | expected | observed |
|---|---|---|
| same_arm_one_row | EQUAL | EQUAL |
| same_arm_mixed_mode_four_rows | EQUAL | EQUAL |
| empty_rows_both | EQUAL | EQUAL |
| empty_active_mask_row | EQUAL | EQUAL |
| all_zero_row_equal | EQUAL | EQUAL |
| legit_signed_zero_equal | EQUAL | EQUAL |
| bf16_edge_nan_equal | EQUAL | EQUAL |
| padding_rank2_mutated_ignored | EQUAL | EQUAL |
| mutation_only_last_shard | MISMATCH logits 1/2/43071 | same |
| d241_ordinal37_non_top_change | MISMATCH logits 37/0/17 | same |
| mutation_chunk_boundary | MISMATCH logits 0/1/1024 | same |
| signed_zero_bit_mismatch | MISMATCH logits 0/0/3 | same |
| nan_bit_mismatch | MISMATCH logits 0/0/5 | same |
| ordered_input_abs_pos_diff | MISMATCH ordered_inputs 0/–/1 | same |
| ordered_input_order_swap | MISMATCH ordered_inputs 0/–/0 | same |
| active_mask_diff | MISMATCH active_mask 1/–/0 | same |
| epoch_step_diff | MISMATCH epoch 0/–/0 | same |
| epoch_kv_generation_diff | MISMATCH epoch 0/–/1 | same |
| epoch_prefix_end_diff | MISMATCH epoch 0/–/4 | same |
| history_state_diff | MISMATCH history 0/–/0 | same |
| history_word_diff | MISMATCH history 0/–/8 | same |
| sampling_mode_changed | MISMATCH sampling_mode 1/–/0 | same |
| stage_priority_inputs_before_logits | MISMATCH ordered_inputs 0/–/1 | same |
| missing_nonwinning_logit | UNKNOWN logits 0/1/7 | same |
| missing_last_valid_rank2_word | UNKNOWN logits 0/2/43071 | same |
| missing_peer_rank2 | UNKNOWN rank_evidence 0/2/0 | same |
| missing_peer_arm_a_rank1 | UNKNOWN rank_evidence 0/1/0 | same |
| wrong_shard_split | UNKNOWN rank_evidence 0/1/0 | same |
| missing_row | UNKNOWN ordered_inputs 1/–/– | same |
| tail_only_history_incomplete | UNKNOWN history 0/–/13 | same |
| empty_vs_nonempty_rows | UNKNOWN ordered_inputs 0/–/– | same |
| empty_rows_epoch_diff | MISMATCH epoch 0/–/0 | same |
| bench_1_rows / 2 / 8 / 128 | EQUAL complete | EQUAL complete |

Additional internal checks passed: exact source split, split sum, rank-2 stride padding 32,
no out-of-range/padding fetch on every control, fetch only at logits stage (zero fetch on
pre-logits/empty decisions), EQUAL words = `rows * 129280`, benchmark completeness; verifier
also verified unique case set, exact output keys, no forbidden token/seed/score/vector term
in result files, bounded RSS, exact input hashes, anchors, and benchmark invariants.

### Negative / edge controls covered

- **Last-shard-only mutation:** one-bit change only at rank 2 local 43071 (last valid word of
  last shard) caught at `logits/1/2/43071`; chunk boundary rank 1 local 1024 caught.
- **D241 ordinal-37 non-top change:** 40-row arm changes only a non-winning word at ordinal
  37, rank 0, local 17 (max placed at local 0); caught at `logits/37/0/17`.
- **Missing non-winning logit / last valid word / peer / row / history:** short fetch at
  rank 1 local 7 and rank 2 local 43071 -> `UNKNOWN` at exact missing coordinate; rank-2 and
  rank-1 evidence missing, wrong split, missing row, tail-only history -> `UNKNOWN` earliest
  stage/coordinate; never `EQUAL`.
- **Legitimate zero / signed zero / NaN / BF16 edge:** all-zero row and signed-zero-equal
  accepted; `+0` vs `-0` bit difference caught at exact word; identical NaN/BF16-edge widened
  words accepted; differing NaN payload caught; comparator never uses FP equality.
- **Padding:** rank-2 32-word stride padding mutated only outside `[43072,43104)` remains
  `EQUAL`, with zero out-of-range fetches and missing last valid word still caught.
- **Empty rows:** zero-row both arms `EQUAL` with zero fetches even with zero rank evidence;
  empty mask row preserved/compared; empty-vs-nonempty `UNKNOWN`; empty-row epoch mismatch
  still caught.
- **Changed greedy vs sampled:** mixed matching modes `EQUAL`; row 1 mode flip caught at
  `sampling_mode/1/–/0`.
- **Stage priority:** ordered-input mismatch plus later last-shard logit mutation returns the
  earlier `ordered_inputs` mismatch and performs no logits fetch.

## 7. Cost measurement (1, 2, 8, 128 rows)

`out/benchmark.json`, 5 CPU-time repeats per row count (`CLOCK_PROCESS_CPUTIME_ID`), no
excluded warmup runs. Timed scope includes fixture construction/wiring, result check and
cleanup; synthetic logits are produced on demand inside `fetch`, so values include synthetic
word production (fetch-only baseline) and the bitwise compare loop. Fixed comparator
workspace = 8192 B chunk buffers + 24 B result = **8216 B invariant** across row counts;
observation metadata grows only with rows. Peak RSS 4492 KiB; total run 0.41 s.

| rows | words compared | bytes read (2 arms) | fixed B | observation meta B | validate median ns (min–max) | fetch-only median ns | compare delta median ns | ns/row | ns/word |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 129,280 | 1,034,240 | 8,216 | 508 | 361,728 (327,194–418,725) | 286,898 | 74,830 | 361,728 | 2.798 |
| 2 | 258,560 | 2,068,480 | 8,216 | 568 | 615,805 (590,498–628,518) | 563,618 | 52,187 | 307,903 | 2.382 |
| 8 | 1,034,240 | 8,273,920 | 8,216 | 928 | 2,468,871 (2,364,916–2,581,712) | 2,235,242 | 233,629 | 308,609 | 2.387 |
| 128 | 16,547,840 | 132,382,720 | 8,216 | 8,128 | 38,218,762 (37,577,478–41,474,839) | 34,043,049 | 4,175,713 | 298,584 | 2.310 |

Uncertainty: small-row deltas are noisy (1–2 rows 52–75 µs; 8/128 rows settle ~29–33 µs per
row / ~0.23–0.25 ns per word compare); timings are host CPU observations on core 3, not a
production cost model. No additional production bytes or CPU are claimed because the artifact
is stand-alone and not linked into the engine (ordinary capture untouched).

## 8. Gaps, negative results, integration and named next test for F

- No HIP/engine build, no real weights, no real logits, no target; standalone synthetic CPU
  comparator only (L1/L2/L3). Synthetic sessions are not qualified; no speed, latency, parity
  or model claim is made.
- Fused `head_gemv_local_argmax` (`forward.cpp:2309`) and fused markov paths do not
  materialize complete FP32 logits; the synthetic point targets the unfused/sampled pre-argmax/
  pre-draw location. A production capture point would need an opt-in pre-argmax/pre-draw
  logits materialization or explicit exclusion of fused rows; D289 does not add capture.
- BF16 edge is tested at FP32 logit width using the exact widen rule, not projection
  arithmetic; rank-2 padding is modelled as 32 words per 43104-word stride; history requires
  full ordered `[0,end)` evidence (tail-only is `UNKNOWN`); rank evidence is a synthetic 3-bit
  mask, not a transport measurement (D272 owns the transport witness).
- D241 blockers outside complete-logits comparison (sampled decision capture, missing-rank
  transport evidence, stale restored fields, framing/refusal) remain owned by D241/D263/D266/
  D272 and are not fixed here.
- **Integration:** coordinator F consumes this only as a stand-alone synthetic validator; do
  not treat boundary success as instrumentation readiness. Named next test for F: accept or
  reject the comparator schema/bounds; if real capture integration is wanted, add an opt-in
  pre-argmax/pre-draw complete-logits producer on unfused/sampled paths (decide fused path
  handling), feed paired arms into `compare_arms`, and rerun all D289 controls plus
  D241/D266/D272 regression suites. No comparison table for D241/md6 was run head-to-head
  here; D241's actual frame lacks complete shard words and cannot pass controls such as
  ordinal-37 non-top or last-shard word mutations by construction.
