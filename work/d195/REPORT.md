# d195 REPORT — layer-20 source prefix × C18 SplitKv (cr 1|2) composition

Assignment: compare-v1 wave-b D195, C core 2, `work/d195` only.
Inputs read-only: Q/d164 (`layer20_decouple.patch`), V, `pinned/c18` (base==V+candidate),
`pinned/c18/runtime/src/runtime_internal.hpp`, `forward.cpp`, `schedule.cpp`,
`runtime_ops.hip`, `hip/pages.hpp`, `dist_index.hpp`. Nothing committed; no HIP build,
network, device, global or tracked edits. Consumer: coordinator C.

## 1. Decision (lawful; small 350-line delta against C18 candidate)

`layer20_decouple` applies to the C18 candidate with only line-offset shifts (3 files,
zero conflict) and composes because the two changes meet at `do_attention_layer` only:

1. d164 writes packed/P20 pages+keys + compressor once per chunk, then runs only
   `layer20()` full spans with `query_only=true`, `packed_rows = e.packed_qkv +
   (part.first - batch.start)`; kv_only spans advance the ring tail. Layer 20 is
   `compress_ratio==1, source==HM_SOURCE_20`.
2. C18 `SplitKvRun` is already ratio/source-generic: build/remap pass `source`/`cr`,
   `gather_latent`/`k_attn_kv_build_batch` use `source==HM_SOURCE_20 -> ratio 1`,
   `split_kv_index`/`LongKvBatch` take `cr`. Only `split_kv_plan` hardcoded `cr==2`
   and `n_run=(w_end+1)/2`. Delta: accept `cr==1|2`, `n_run=(w_end+1)/q.cr`
   (2 lines + comment). No new buffers/ops.

Patch: `patch/layer20_decouple_c18.patch` (350 lines; exact d164 changes + 2-line gate).
Applied clean with `patch -p1` to a fresh copy of `pinned/c18/candidate` (no fuzz).

Exact cr1 live outcome for the aligned 167936 prompt last chunk (`p0=165377,cnt=2559`):
`win=2686 dense=161314 tail=6622 split=164000 slots=170622`, batch rows `1,317,847`
(40 LongKvBatch chunks) -> split rows `170,622`, 7.72x fewer materialized KV rows;
`use=true`, one build + 40 remaps + 40 attentions. At 409600 (`p0=407041,cnt=2559`)
`tail=248,286 > 65,280` -> plan unusable -> exact per-batch fallback. Page-aligned
live spans use cr1 split for prompt ends ~161.4k..226.6k (overflow cap upper bound,
gain lower bound; measured band 161408..226560).

## 2. Original / strongest references

- Original: pinned/c18 baseline (`split_kv_plan_base` rejects cr1; layer20 full chunk
  per-batch for all rows; ratio2 layers 2..19 split).
- Strongest qualifying candidate: C18 + `layer20_decouple_c18.patch` (cr1 live spans
  split when overflow fits; ratio2 unchanged).
- Exact-source differential: `extract.py` emits `extracted/generated.hpp` (24 blocks,
  SHA-256 in `extracted/provenance.txt`): both planners (`YP_base`, `YP_comp`,
  `layer20/spans` verbatim renamed), `prompt_shape/ProjectionSlice`, `LongKvBatch`,
  `shared_kv_index`, comp `SplitKv*`/`SplitKvRun/run` verbatim, C18 base plan,
  `split_kv_index` mutants, `attention_row<Split>`, `attention_index`,
  `dist_idx::eligible`, and `choose()` built from exact forward branches
  (stable/shared/defer/request/split_plan) with comp/base plan function. `runtime_ops`
  build formulas noted in provenance.

## 3. Hypothesis vs rival + measured scope

- H1: d164 full-chunk source + live span split with cr1 produces exact same resolved KV
  row tag per query column, attention/FFN/hidden, ring, pages/keys, captures, layer21
  boundary/out as C18 full-chunk per-batch; ratio2 split unchanged.
- R1 offset/seam/ring (`packed + rel`, prefix ring): S2/S3/S7 and mutants packed0/
  ring_skip catch first col/row.
- R2 split map/build/remap/attention (dense/tail/window): 3.03M cr2 + 4.6M cr1 query
  columns compared; map mutants hit row0 col128/132.
- R3 gates: fallback matrix + plan rejects + faults.

Harness `d195_harness.cpp` runs lockstep base/cand chunk rows in row-major order; first
mismatch is reported with chunk,row,stage,col,hex exp/got (state packed,latent,key,
groups; query xn/q/idx_q/idx_w/len/picks[512]/kvseq tag per col/attn/wo/ffn/h20;
layer21 kv_only/full pk/h20; captures; ring20/21; page table). Runner:
`./run.sh` (TMPDIR, ulimit 650MiB, flock limits/2 taskset -c 2, g++ -O2); writes
`results.txt`, `results_c18tests.txt`.

## 4. Scenario results (all PASS, checks=1823 fails=0)

| case | scope | key result |
|---|---|---|
| S1 live_aligned E=167936 p0=165377 cnt2559 | split cr1, 1,637,760 cols vs baseline | PASS; slots170622 tail6622 path SPLIT (1 build+40+40) |
| S2 seam_late_prefix cut165248, chunks 2300+1636 | cut capture + 129 late-prefix kv_only + seam inside live; 3 split runs | PASS; spans 1248/923 + 1636, capt 165248/E, row1377 window from prefix ring |
| S3 aligned_last_chunk p0=163840 cnt4096 | 1537 trailing kv_only prefix + live split | PASS; 1,637,760 split cols |
| S4 400k p0=405504 cnt4096 | tail overflow 248286 -> per-batch fallback | PASS; split_runs=0, 2,621,440 cols |
| S5 E=3000 tier1 | shared + `defer_window_shared` direct packed offset | PASS; tier1=1, split=0 |
| S6 E=4100 last4 | prompt_shape original=4<=16 fallback | PASS; no split |
| S7 tile batch.start=800 count3136 | nonzero batch.start + rel577 packed offset | PASS; split2559 |
| S8 selected_small cnt123 | selected=true rejects split | PASS; path PER_BATCH sel=1, 0 split |
| S9 unaligned scratch | scratch_aligned=false -> per-batch | PASS; 0 split |
| S10 distributed index | dist eligible triggers PER_BATCH + split rejected | PASS; dist=1 0 split |
| S11 concurrent 2 slots | Yoco inactive, l20_source=false, multi path | PASS; 0 split |
| ratio2 327416/640 & 405504/4096 | C18 cr2 split vs perbatch per-col | PASS; 409,600 + 2,621,440 cols; layout golden 164795/209023 |
| faults | build fail 1/status HIP+INVALID; remap fail 1/mid/last; attend fail 1/last; sentinel on picked dense | PASS; event sequence build..remaps..attends, post=0; sentinel dev_err=1 col132 masked |
| prepass error | pack fails row166840 | PASS same stage/row base/cand |
| gate matrix | late_flags0/yoco_off/owner/pipe/shape/cp_capture/slot0/image/spec | PASS; l20_split=0 all |
| plan rejects | distributed/selected/prefill/scratch/cr0,3,4/cnt0,1,4097/p0 wrap/overflow0/tail cap | PASS clean layout/counters; cr1 scan use1468/gain-reject287/exact2x1 |

C18 own host tests on composed tree: `test_split_kv` columns=20,971,520 passed;
`test_split_kv_faults RESULT checks=1,325,542 fails=0 PASS` (`results_c18tests.txt`).

## 5. Mutants prove earliest violation (not counts)

Actual-source mutants (`extract.py` renamed text) or exact branch flags:

| mutant | first violation |
|---|---|
| `no127` (`live=full` in layer20) | chunk0 row1537 stage=missing_live_query |
| `packed0` (ignore rel on live ptr) | S2 chunk0 row1377 stage=kvseq_tag col=127 |
| `split_tail` (`overflow_map[g-dense+1]`) | S1 row0 stage=kvseq_tag col=128 |
| `split_dense` (`group<=dense`) | S1 row0 stage=kvseq_tag col=132 |
| `cr2` misuse on layer20 live | row0 stage=length exp=165378 got=82689 |
| `ring_skip` (skip kv_only ring update) | S2 row1377 stage=kvseq_tag col=0 (late prefix) |
| `drop_page` (omit late row page) | S1 row623 stage=latent |

Negative controls from plan/faults: build/remap/attend failures stop later calls;
invalid scale reaches remap and masks only selected col.

## 6. Cost / conditions for total improvement

Delta cost: zero new allocations/copies; cr1 split replaces `batch_rows` KV materialization
with `win+n_run` rows (+1 build/remap launch per live span when plan.use). Exposed phase
formula `1/(1-f+f/s+h)` applies; f/s/h not timed here. Falsifiable 3x condition: whole-step
>=3x iff `f(1-1/s)-h >= 2/3`; if layer20 query+FFN+residual is <2/3 of exposed step even
s->inf cannot reach 3x from this lever alone (must stack with decode/TP/other layers).
Logical row saving at S1 7.72x; at 400k fallback source-prefix skip still removes 37.5%
per-batch rows (2,109,376 -> 1,317,847) and all prefix Q/FFN; cr1 split helps only the
161.4k..226.6k band, ratio2 separately 10.09x at 400k (unchanged from C18). Measured pipeline peak RSS `328,360 KiB` (`time.log`; g+++harness, under the 650MiB ulimit and 450MiB parent brief); `results.txt` final `checks=1823 fails=0 PASS`; harness byte output deterministic. Evidence: **L1 source/arithmetic + L2 exact-tag
CPU differential**; no L3 device/hardware timing. Smallest next implementation = apply
[Local workflow details omitted.]
`source`-ratio only, so any ratio1/2 source with 64MiB tail scratch composes identically.

## 7. Disproof, next consumer, files

Disproof attempted: any row/col resolved tag, hidden/FFN, ring/page/capture/layer21 diff,
or fault/gate sequencing slip. None found; cr1 split dead at 400k due 65,280-row tail cap
(fallback exact). Next decision: accept the 350-line rebase+2-line cr gate, build on dev
machine, run `test_runtime/test_index_shared/test_dist_index_caller/fabric_preflight` +
matched E=167936 (split) and E=409600 (fallback) greedy/sampled parity; ratio2 golden
unchanged. If any device parity diff appears, revert only the cr1 gate (keep d164 rebase:
still lawful fallback). Files: `patch/layer20_decouple_c18.patch`, `extract.py`,
`d195_harness.cpp`, `run.sh`, `results.txt`, `results_c18tests.txt`, `time.log`, `extracted/generated.hpp`,
`extracted/dist_index.inc`, `extracted/provenance.txt`, `manifest.sha256`,
`inputs.sha256`. Repro (`run.sh` regenerates scratch/patched/extracted + tests):
`cd work/d195 && ./run.sh`; `sha256sum -c manifest.sha256`; exact input SHAs in
`inputs.sha256` + per-block provenance in `extracted/provenance.txt`. Nothing committed.
