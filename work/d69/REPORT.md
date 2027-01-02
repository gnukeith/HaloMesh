# D69 independent review of a63 peak replay

**Verdict: no approval. Conditional isolated CPU/dev prototype only.** The selection rule and the source-derived aggregate arithmetic in `a63` reproduce under an independent oracle/count model. The proposal is not safe to treat as a launch, traffic, or exactness win as written: multiple admissible calls pay more launches or more logical replay bytes than they save, the new capacity bound omits two live-resource bounds unless new LDS-only/row-0 kernels exist, and endpoint/chunk choices materially change liveness and counts. No hardware, model, RDMA, or production gate was run.

## Scope and inputs

[Local workflow details omitted.]

Verified the 20 source checksums in `a63/sources.sha256` with `sha256sum -c`: all OK. Ran `a63/study.py`, `a63/counts.py`, and my own `review_check.py` under `taskset -c 10` (Python `-B`, no bytecode writes). Compiled and ran `frame_check.cpp` against the actual supplied `dist_index.hpp` under `taskset -c 10`.

## 1. Eligibility and chunk family

Source eligibility is wider than the proposal threshold: `dist_idx::eligible` requires enabled, world size 3, non-compact, not in graph, `n_groups >= 32768`, and row count `4..8192` for prefill (`runtime/src/dist_index.hpp:85-92`). For half-rate layers 2/8/14 `n_groups = floor((p0+count)/2) >= 32768` means token endpoints >= 65536; for full-rate layer 20 it means endpoints >= 32768. The proposal's `n_groups >= 65536` is a stricter subset, not the actual eligibility boundary (`a63/REPORT.md:9`, `a63/counts.py:77,98`).

The 16-row v2 kernel is selected for dense launches with query rows `m >= 9` (`hip/index.hip:430-443,756-813`). Both old and replacement chunks must satisfy `m >= 9`; in my scan of valid `n/count` combinations, the replacement cap never produced `<9` chunks where old chunks were all `>=9` (minimum 9 at `n=65536`, 27 rows, 9/9/9 chunks). That part of the claim held.

The proposed path assumes: solo single-sequence prefill; no CP capture/graph; `HALOMESH_YOCO_SKIP` and late flags active when using dead-slice logic; `HALOMESH_DIST_INDEX` enabled for the main table. (`engine.cpp:1148,1209` defaults distributed indexing off; `runtime_internal.hpp:1735-1936` controls split/ordered execution; `schedule.cpp:34-52` controls YOCO activation.) Any prototype must guard these explicitly; `n >= 65536` alone is insufficient for the single-slot table row-0 rule.

## 2. Exactness: scoring, blocks, and pins

### Source v2 arithmetic and oracle result

I independently transcribed the v2 expression order from `hip/index.hip:235-315,328-405`: two head groups of 16 (`group*16`), parity half, eight heads per thread (`group*16 + half + 2*i`), four ordered K groups of two IU8 WMMA instructions, per-head scale `scale(q[64+g]) * 0.25f`, ReLU times weight summed in eight-head order, `exchange<16>` for the two halves, then `group1 + group0` at the output. My oracle matches that order and a63's non-fused `study.py:62-79` association. A synthetic head-weight reduction `[2^24, 1, -2^24]` gives 1 in source order, not 0.

**Exactness evidence gap:** device objects compile with `-O3` and no `-ffp-contract=off` (`CMakeLists.txt:31-35`); host test executables do have `-ffp-contract=off` (`CMakeLists.txt:64`). `study.py` models separate FP32 multiply then add for ReLU*weight accumulation. If `hipcc` contracts `total += fmaxf(sum,0)*weight`, the result can differ by 1 ULP. Concrete BF16-weight-domain example: `sum=2.2115087509155273`, `weight=0.01470947265625` (0.94140625/64), `total=1.5866965055465698`; non-fused result `1.6192266941070557` (`0x3fcf42d2`) versus fused `1.6192265748977661` (`0x3fcf42d1`). My sampled inner-product FMA test found no difference in 300 extreme-span cases (power-of-two scales make products exact in that range), but head-weight contraction and generated ISA remain unverified. A replay kernel must preserve the exact contraction or both paths must be compiled with `-ffp-contract=off`.

### Block shortlist and pin requirement

- Unpinned top-512 blocks by actual eight-key maximum, tie earlier block, is exact for top-512 tokens under the source total order. My oracle checked 87,381 exhaustive small signed/tie cases (four values including `-0`, `0`, ±1) plus 23 production widths through 409647, partial blocks, and rows with `length < n`. `score_key` canonicalizes both zero signs to `0x80000000` and rejects `NaN/+inf` (`hip/selection.hpp:45-51`).
- The existing pinned selector (newest block peak forced to `UINT32_MAX`, top 2048 blocks, top 513 blocks, token rank) also matched true dense top-512 in all tests, including the 4097-key counterexample: pinned 513 and unpinned 512 pass, forced pinned 512 fails (`a63/study.py:17-32,147-175`).
- **Pin requirement remains for live layer 20 full frames.** `validate_chunk_frames` verifies the newest reachable block is the last selected block when `candidates=true` (`dist_index.hpp:249-255`). A strictly ascending in-range block list shifted down by one passes order/range but fails the pin check; my host test reproduces this. Short token-only frames do not check pins or blocks. Therefore live layer-20 calls must retain the old 2048/pinned path; only dead layer-20 slices may omit block IDs. This matches `a63/REPORT.md:16,33`.

### Oracle/test gaps I found in a63

1. `study.py::replay` has no per-row `length` parameter; it tests only rows where `length == n` (`study.py:35-51,156-162`). Actual rows in a call have `length <= n` (the last row reaches `n`). A partial newest block for an earlier row must be masked by that row's `length`, otherwise future packed positions can be selected or trigger errors. My oracle tests `length < n` and reproduces a concrete future-token falsifier: `n=520, length=513`, position 513 scored 100 versus valid position 512 scored 5; masked replay excludes 513, an unmasked rank returns 513.
2. `study.py::replay` feeds selected blocks in rank order (`short` from `nlargest`) and breaks ties by absolute index (`study.py:48-51`). It therefore does not test the proposal's "ascending block IDs" storage/tie requirement. I built a 513-block/512-token falsifier where storing selected blocks in rank order and using compact slot index for ties returns the later block's `-1` token instead of the earlier block's tied token. Storing ascending block IDs makes compact slot order match position order. The implementation must not tie by rank-order slot.
3. `study.py::arithmetic` samples small integer dots (`-32..32`) and arbitrary float scales, not the real UE8M0 scale-byte domain (including byte 0 = `2^-127` and 255 = NaN) or WMMA subtotal range `[-4608,4608]`. My oracle sampled those ranges and still matched, but the generated device arithmetic/contraction remains the missing proof.

## 3. Table and page access behavior

Source layout: half-rate sources have 64 group slots per 128-token page, full-rate source 20 has 128 slots; key address uses source offset `64*source + group % rows` in a 320-row key area (`hip/pages.hpp:73-90`). My access oracle confirms:

- Dense 64-key v2 tiles never cross a physical page; an 8-key candidate block never crosses a physical page for both ratios.
- A replay 64-key tile groups 8 independently selected blocks. Those blocks can map to different physical pages (my example selected blocks mapped to pages `[1,4,5,7,8,10]`, logical pages `[0,1,2,3,4,6]`). The current v2 single `base[r]` pointer for a contiguous 64-key tile cannot be reused for replay; replay needs 8 checked `locate` calls per 64-key tile. `a63/REPORT.md:13` states this requirement, but `counts.py` charges no page-table or address-computation traffic.
- Using the persistent slot page table directly at row index zero is address-equivalent to filling copied rows (`forward.cpp:596-608,663-683`; `ensure_pages` writes the slot table; `locate` uses `r*table_stride+logical`). My host test verifies a single-row table with `table_stride = index_stride` passes `pages_valid_for_row`, but **only row 0 is safe**. The private kernel must force table row 0 or pass the table base with row 0; passing a copied-table offset is different.
- `a63/REPORT.md:11` correctly says never use a zero table stride and keep page checks. A row-0 persistent table omits the repeat-fill launch but still requires checked logical bounds (`locate` checks `logical >= table_stride`, `page < page_count`; `pages_valid_for_row` checks host mirror for max length). Distributed validation already checks all rows, including non-owner rows, before scoring (`forward.cpp:729-755`).
- Partial last block masking: existing v2 loads 64 keys from the page even when only a prefix is reachable, masks output/error with `col < lengths[r]`, and leaves inactive `out=-INFINITY` (`hip/index.hip:250-268,369,383-390`). Replay must reproduce this per-row mask; an inactive key with scale byte 255 can otherwise set an error or a future position can outrank valid tokens. My oracle's partial-length test covers this.

## 4. Rank framing and exchange

I derived the frame layout directly from `dist_index.hpp` and reproduced the main numbers with both Python and the actual header:

- Caps: `per_rank_cap(false)=1703` rows/chunk (stride 513 words = 2052 B/row), `per_rank_cap(true)=341` rows/chunk (stride 2561 words = 10244 B/row), wire cap 10 MiB (`dist_index.hpp:39-77`). Empty owner frames are 4-byte status words.
- Main scenario: 724 old rounds, 6,046,270,192 packed bytes, 4,344 explicit synchronizations; short-frame alternative 356 rounds, 2,959,262,448 bytes, 2,136 synchronizations. A 4096-row full exchange is 5 rounds and 41,959,424 bytes; short is 1 round and 8,404,992 bytes. All match `a63/REPORT.md:47-51,75` exactly.
- Synchronization formula: on the success path aggregate across 3 ranks is `3*rounds + sum(nonempty rank frames per round)` = pre-status syncs (3 total) + D2H syncs per nonempty rank per chunk + 3 post-H2D syncs per nonfinal round. My count matches `counts.py:24-39`. If local status is already bad, D2H syncs are skipped; counts assume success, so do not treat this as an error-path timing bound. (Note a63's comment at `counts.py:29-31` labels the `3*rounds` term as pre-exchange sticky-status syncs; the source only has one pre-status sync per rank total plus the nonfinal post-sync term — the numeric total still matches.)
- My C++ host test against `dist_index.hpp` passes all rank perspectives for rows `4..8192`, both modes, including empty owners in full 1024/2048 and short 5110 frames, zero/small-length padding, malformed IDs, status words, mode mismatch, and newest-pin-only failure. This closes coverage gaps in `a63/wire.cpp` (its tested rows stop at 4096, and its large-length fixture does not exercise frame-level token/block padding; only helper `validate_id_list` does).
- **Exchange safety prerequisite:** For dead layer-20 short frames, `eligible`, chunk planning, and frame sizes must be computed from the same agreed mode/version on every rank **before** `allgather_index_chunk` (`forward.cpp:782-827`; `collectives.cpp:632-673`). If any rank picks full and another short, byte offsets and frame sizes differ; post-exchange validation cannot prevent a mismatched collective. `a63/REPORT.md:33` states this but excludes negotiation cost and implementation.
- `spec.cpp:863,883` overwrites `cand_ids` for draft shortlists; live layer-20 candidate IDs must be consumed by compact layers before that and dead rows must have no other reader. I found no additional production reader of dead layer-20 `cand_ids` in the supplied source, consistent with the proposal's dead-slice rule, but omission leaves stale data in `cand_ids` and requires the reader set to stay fixed.

## 5. Source row and launch counts, and where they fail

The main 8192-step/one-endpoint aggregate reproduces exactly:

- 404 dense calls, 352 distributed calls, 21,462 reference dense launches, 218,839,807,308 dense score slots, 27,354,975,937 peak words.
- Half-rate replay: 11,232 -> 2,676 launches (4.20x), 114,634,042,539 -> 3,473,461,248 score slots.
- Combined half + dead layer-20: 18,888 -> 4,348 eligible launches; all dense calls 21,462 -> 6,922 launches; 763,140,993,708 score-store bytes saved in eligible calls. These are not net traffic and are not endpoint-independent (see section 7).

**Per-call regressions hidden by the aggregate:**

- 294 eligible calls in the main scenario. **124/294 fail the proposal's own per-call 4x launch ratio** (`old_launches < 4*new_launches`); **3 calls actually increase launches** (`old=9`, `new=12`, ratio 0.75). These are the three half-rate layers 2/8/14 on the final 47-row slice `(409600,47)`, where owner chunks are `16/16/15`: old cap 163 gives one chunk per rank and 3 launches/chunk = 9 aggregate; new cap 1310 also gives one chunk per rank but 4 launches/chunk = 12 aggregate. The eligible row count of those regress calls is 141.
- `a63/counts.py:98-105` gates on `n >= 65536` and `min(old) >= 9`, then aggregates `3*len(old)` vs `4*len(new)`; it never rejects a call whose own `new_launches > old_launches`. A prototype needs a per-call gate (e.g. `4*sum(new) < 3*sum(old)`), or exclude small-row slices, or it increases launches on tails.
- The 4-launch assumption itself removes the old per-chunk `table_fill_rows` launch. If a prototype retains table fill, every new chunk is 5 launches: main half-rate becomes `11,232 -> 3,345` (3.36x, failing 4x), combined `18,888 -> 5,435` (3.47x), all dense launches `21,462 -> 8,009` instead of 6,922. The report must make "row-0 table without per-chunk table fill" a hard implementation precondition.
- New capacity `min(4096, floor(128 MiB/(4*max(ceil(n/8),4096))))` (`a63/REPORT.md:53`) omits two old bounds (`runtime_internal.hpp:279-290`):
  - If existing `hm_select_scratch_bytes`/selector scratch were reused, at `n=65536, cap=4096` it needs `4096 * 16,386 * 4 = 268,468,224 B` (~256 MiB) versus the 36 MiB `kIndexScratchBytes`; at `n=1,048,576, cap=256` it also needs ~256 MiB. The new block/token rank kernels must be LDS-only like the existing 44,120-byte shortlist kernel, not reuse `select_scores`.
  - If existing `table_fill_rows` staging were reused, at `n=65536` (cr=2 stride 1024) `4096*1024*4 = 16,777,216 B` exceeds the 2 MiB `seq_page_table_tmp` by 8x; layer 20 cr=1 is 8 MiB versus 2 MiB. Direct row-0 persistent table access or a single-row fill is required.
  - The 512-ID list itself is 8 MiB at 4096 rows and fits the 36 MiB scratch; that claim holds.

**Realistic chunk lengths:** I modeled the source physical partitions (`prompt_block`/`prompt_partition`, 4096-row grid, ping-pong min 256, YOCO spans) rather than assuming fixed 4096 lanes. Combined dense launches (`old -> new`) and outcomes:

| Config (N=409647 unless noted) | Dense old -> combined new | 4x gate / notes |
|---|---:|---|
| 8192 chunks, ping-pong (main) | 21,462 -> 6,922 | passes aggregate; 3 regress calls, 124/294 per-call fail |
| 4096 chunks, ping-pong | 23,133 -> 10,106 | fails; half 12,033 -> 4,968 (2.42x), combined eligible 20,103 -> 7,076 (2.84x) |
| 4096 chunks, ping-pong off | 21,462 -> 6,922 | same as main (4096 rows not split) |
| 2048 chunks | 26,301 -> 17,952 | fails gate; 195 half + 32 ext per-call regress |
| 1024 chunks | 33,708 -> 35,766 | **more launches than reference**; 1,536 half + 256 ext calls regress |
| 512 chunks | 58,086 -> 71,403 | **more launches**; all 3,270 half calls regress |
| 256 chunks | 114,984 -> 142,605 | **more launches**; all 6,534 half calls regress |
| 300 chunks | 98,344 -> 121,768 | **more launches** |
| 1000 chunks | 34,731 -> 36,546 | **more launches** |
| final 27-token chunk after 49x8192+20 | 21,498 -> 6,958 | aggregate passes; 3 new 9-chunk calls regress 9 -> 12 (same row-count effect) |
| N=131072, 8192 chunks, prefix target | 3,183 -> 2,694 | fails 4x in this context; eligible half 81 -> 36, ext 636 -> 192 |

The 4x launch result is thus specific to large aligned rows and long context where old caps are small; the proposal's statement "Do not assume launch reduction transfers to smaller slices" is right, but its eligibility rule still admits sizes where it is false.

## 6. Replay traffic

The aggregate formula reproduces `a63/REPORT.md:55`: 1,192,077 eligible rows, 4,882,747,392 replay score slots, 332,026,822,656 key bytes (68/key), 175,778,906,112 query+weight bytes (64 tiles * 32 heads * 72 B), total 507,805,728,768 logical operand bytes. Score stores saved in eligible calls are 763,140,993,708 bytes; replay bytes are 66.5% of that aggregate, before first-pass traffic and before ID/page-table reads.

**Per-call at the eligibility threshold, replay bytes exceed the store bytes saved:**

| Groups `n` | Saved FP32 score stores/row | Replay key bytes/row | Replay key+query+weight/row | Key / saved | Total / saved |
|---:|---:|---:|---:|---:|---:|
| 65,536 | 262,144 | 278,528 | 425,984 | 1.063x | 1.625x |
| 69,632 | 278,528 | 278,528 | 425,984 | 1.000x | 1.529x |
| 131,072 | 524,288 | 278,528 | 425,984 | 0.531x | 0.813x |
| 204,800 | 819,200 | 278,528 | 425,984 | 0.340x | 0.520x |
| 262,144 | 1,048,576 | 278,528 | 425,984 | 0.266x | 0.406x |

In the main scenario, **70/294 eligible calls (286,720 rows) have total replay operand bytes greater than saved score-store bytes** (`n < 106,496`), and **7 calls (28,672 rows) have key reads alone greater than saved stores** (`n < 69,632`). This is a logical-byte counter, not measured DRAM; query/weights may hit caches, but keys are scattered page lookups.

**Dense-key amortization is missing from the comparison:** the v2 16-row CTA loads a 64-key tile into shared LDS once and skips reload when `base[r]` and `cached_len` match across rows (`hip/index.hip:291-315,404-417`). With the row-0 single table, all rows in a solo tile share the same base, so dense first-pass key reads are amortized across up to 16 rows. Replay selected blocks differ per query row, so replay key loads cannot generally share that cache. Under ideal 16-row amortization at `n=65536`, dense key reads per row are `68*65536/16 = 278,528 B`, equal to replay key reads; the ideal dense/replay key-volume ratio is `65536/n` (small tails and chunk remainders increase dense reads slightly). Thus replay can add substantial key traffic at the low end of the admitted range. `a63` correctly says "not net memory traffic", but any prototype retain/reject decision needs this per-call traffic check, not only total launch ratio.

## 7. YOCO endpoint sensitivity

My source-faithful full-span intersection matches `a63/counts.py:14-17` and `schedule.cpp:34-86, runtime_internal.hpp:1755-1759`. Main one-endpoint totals reproduce exactly: 376,832 of 380,975 distributed layer-20 rows dead; 344,064 rows eligible for combined replay; 84 extension calls; short frames 356 rounds / 2,959,262,448 bytes.

Alternate endpoint sets change this materially:

- Extra endpoints `(131072,262144,393216,409600,N)`: dead rows fall to 364,544, short rounds rise to 368 (matches `a63/REPORT.md:51`), extension calls 81, all-dense launches 7,156, short-frame bytes 3,059,925,744.
- **Emitting on every 8192-token prefill chunk** (so each chunk end is a `YocoPlan` endpoint, `schedule.cpp:42-48`): dead rows fall to 188,416, extension calls 42, short rounds rise to 540, short bytes rise to 4,502,766,320, all-dense launches 9,903 (vs 6,922 with one endpoint). This is a realistic client behavior and invalidates treating the main table's one endpoint as general.
- **Prefix target at an endpoint multiple of 128**, e.g. N=131072, prefix target 130944 (`runtime_internal.hpp:579`): with 512-token chunks, dead rows drop 96,512 -> 96,256, extension calls 249 -> 248, short bytes rise 624,037,888 -> 626,135,040. For N=409647 the prefix target 409600 shares the same 128-page as N, so it does not change the main table; for prompts on 128 boundaries it does.
- No active pruning (`HALOMESH_YOCO_SKIP=0` or missing late flag): all layer-20 slices live; extension calls 0 and short rounds equal reference 724. `a63` notes this; a prototype must fail closed to full frames when YOCO is inactive.

Layer-20 liveness is whole-call conservative: if any compact full span intersects a 4096-row slice, the whole slice keeps old 2048 pinned frames. That is safe and explains why the last lane/tail remain live in the main scenario; it also forgoes dead rows inside partly live slices (2,095 live rows; the last 4096 lane includes ~2,048 dead rows), which is acceptable for a first prototype but should not be described as row-precise.

## 8. Alternate head sizes / kernel geometry

Reference-v8 hardcodes 32 index heads and 128 index dimensions: `kIndexHeads=32`, `kIndexDim=128` (`runtime_internal.hpp:57-58`), q stride `32*68` and weights `kIndexHeads` (`forward.cpp:675-677`), workspace slices `index_q_packed` 32*68 and `index_weights` 32*4 (`workspace.cpp:80-81`), and v2's 2x16 head groups/8 elements per half (`hip/index.hip:242,328-368`). My scalar selection oracle passed synthetic aggregation with H=16/32/64 only to show the block/token selection rule is scalar-independent; the actual kernel/ABI cannot run alternate head counts without a new kernel. Any prototype must be tied to 32 heads/128 dims; do not claim head-size portability.

## 9. What is needed before an isolated dev prototype is safe (not approval)

1. Private v2-compatible score+peak kernel using the slot table at row 0 with checked `table_stride`, omitting dense logits/mask, preserving all reachable head/total nonfinite checks (including losers), and matching device contraction.
2. Private LDS-only peak/block rank and replay/token rank kernels (no old 36 MiB selection scratch); 512-ID scratch ≤8 MiB; replay gathers 8 checked pages per 64-key tile and masks each row's partial block/positions `<len`.
3. Fixed/controlled table row-0 usage: no per-chunk `table_fill_rows`; otherwise cap/launch counts are invalid (page-table staging overflow and 5 launches/chunk).
4. Live layer-20 path remains the existing 2048 pinned IDs/full frame; only dead layer-20 slices may use token-only frames and omit local generation, with `cand_ids` reader audit and shared version/mode agreement before posting any collective.
5. Per-call admission gate: reject `4*sum(new_chunks) >= 3*sum(old_chunks)`, and apply a per-call traffic threshold (e.g., exclude `n` where replay operand bytes exceed saved store bytes until measured cache behavior justifies otherwise). Do not gate only on the aggregate table.
6. Endpoint-complete liveness from shared plan including prompt/prefix/cuts/emission endpoints and active-pruning flag; fail closed to full frames on mismatch/inactivity.
7. Exactness gate on device: compare ordered IDs/errors with dense baseline for per-row `length < n`, signed zero/ties, partial blocks, bad pages/nonfinite losers, and check generated ISA/contraction; then run future isolated hardware protocol. None of that device/model gate is run or claimed here.

## Core falsifiers and checks

- Exhaustive small signed/tie selection (87,381 cases) + 23 widths through 409647: unpinned 512 exact; existing pinned 513 exact; forced pinned 512 fails (`review_check.py`, output `ORACLE`).
- Partial-row `n=520,length=513`: future token 513 (score100) excluded by mask; unmasked rank would return it; nonfinite future masked.
- Rank-order compact array / slot tie: fails against position-order tie; ascending block IDs required.
- 1-ULP contraction example above; device contraction still unverified.
- Frame host test: all supplied header functions pass rows 4,47,256,1023,1024,2048,4096,5110,8192 both layouts/all ranks, empty owners, padding, pins, malformed IDs, errors, mismatched mode. Exact totals 4096 rows: 41,959,424 (full) / 8,404,992 (short).
- Main counts exact match to a63: 21,462 old launches, 6,922 combined all-dense, 724->356 rounds, 6,046,270,192->2,959,262,448 bytes, 4,344->2,136 synchronizations, 376,832 dead rows, 507,805,728,768 replay bytes.
- Per-call counters: 124/294 fail 4x; 3/294 regress (9->12); 70/294 traffic-negative; smaller-chunk launch totals increase for 1024/512/256/300/1000 and fail 4x for 2048/4096.

## Commands and artifacts

Run from own worktree `work/d69` with core 10:

```bash
R=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
(cd "$R" && taskset -c 10 sha256sum -c /tmp/hm-delivery-study.CoKUaGGX/review/cycle/a63/sources.sha256)
(cd /tmp/hm-delivery-study.CoKUaGGX/review/cycle/a63 && \
  PYTHONDONTWRITEBYTECODE=1 taskset -c 10 python3 -B study.py)
(cd /tmp/hm-delivery-study.CoKUaGGX/review/cycle/a63 && \
  PYTHONDONTWRITEBYTECODE=1 taskset -c 10 python3 -B counts.py)
taskset -c 10 python3 -B work/d69/review_check.py
taskset -c 10 c++ -std=c++20 -O2 -Wall -Wextra -Werror \
  -I"$R/runtime/src" work/d69/frame_check.cpp -o work/d69/frame-check
taskset -c 10 work/d69/frame-check
```

Results: source checksums all OK; a63 study PASS; a63 counts main numbers reproduced; own `review_check.py` exit 0 (`ORACLE`, `ACCESS`, `MAIN`, `RESOURCES`, `CAP_EDGE`, `TRAFFIC_*`); `frame_check` ALL PASS. `work/d69/frame-check` is a generated binary and was removed after verification; no input files changed.

**Artifacts (relative to own worktree):** `work/d69/PLAN.md`, `work/d69/REPORT.md`, `work/d69/review_check.py` (`sha256 0b4063807e0ccbd45a462406b94c04a7aef9a65e6f8fc7da9b6b875a28670cf2`), `work/d69/frame_check.cpp` (`sha256 3b8cf04b596843f5fdde22c8e9691f03579a3b7fa7ef6bfe9a3c176618fded32`).

**Limits:** No GPU, HIP device execution, RDMA, actual request trace, projection/packer/WMMA parity, LLM outputs, or hardware timing. Counts are logical source-derived work, not DRAM/network measurements. `a63`'s no-approval status is preserved; this review grants no approval.
