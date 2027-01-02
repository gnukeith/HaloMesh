# D309 REPORT — exact streaming original-history witness at ordered_inputs/history_state

Owner `work/d309` only; lock/core 1; one job. Coordinator F is integration owner/consumer.
Synthetic CPU L2/L3 on extracted f20+D263+D278+D266 source; no HIP/Cargo/network/target/
commits/input edits; artifacts are aggregate JSONL/summary/checksums (no raw tokens/frames).

## Decision
Build one witness per decision, streamed at `ordered_inputs/history_state`:
`Witness{present,fresh,cancelled,row_ordinal,emitted,seq_id, request{scope,target,id,cuts[7]},
reuse{reused_tokens,reused_pages,prefix_start,prefix_end,page_ids[]}, append{begin,count,tokens},
ring{base snapshot at base_end,base_ring storage,row append prefix,begin,end,state,owner},
OriginalSource fetch, len}`. Order: observer/staleness/ordinal/state/source/ring/append
structure (`UNKNOWN`) -> request 11 fields -> reuse 4 scalars + page ids in chunks ->
append begin/count -> 5-word header -> stream original `[0,len)` in fixed 1024-word chunks
(coordinate `5+abs_pos`) + append tape vs source + ring snapshot visible-window check.
Short/overshoot fetch -> `UNKNOWN history`; stale/cancelled/missing observer -> `UNKNOWN observer`.
No digest/suffix equality; no full vector materialization; both arms share fixed `2*1024*4=8192 B`.

## Reproduced unchanged (legacy D307/D294)
- flip@100 on 409600 (same final ring): legacy `compare_integrated` -> **EQUAL** (false); new -> **MISMATCH history local 105** (5-word header + 100).
- flip@400000: legacy -> **MISMATCH local 6789** (`5 + 400000%65536`); new -> **MISMATCH local 400005** (absolute).
- `out/d307_results.jsonl` vs pinned `out/d307_pinned_results.jsonl`: **29/29 fields agree**
  excluding only time keys (same allowed set as D307 `compare.py`); INTEGRATED 23/5950/0 and
  D307 29/13350/0 preserved; D307 `d307_tests.hpp` hash `0cded5ab...` identical to input.

## Command / artifacts / result
`bash work/d309/run.sh` (internal `flock -x .../limits/1 taskset -c 1` per step, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=out`, flags `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror
-fno-fast-math -ffp-contract=off`, `-DD263_DELTA`):
**rv=0; D309 cases=99 checks=13470 failed=0; verify 319/0; d307_agree=29/29; elapsed 0.712 s CPU;
peak RSS 334,544 KiB (326.7 MiB <450 MiB)**. Inputs verified at outset: all 9 manifests +
supplements + f20 manifest hash `5f8cee64...` rc=0; composed pins exact (`decision_capture
c0b843fa...`, `spec_telemetry 648483df...`, `forward 86f194b3...`). Artifacts: `src/history_stream_adapter.hpp`
(new 184 B witness + 56 B RingView), `patch/d309_history_adapter.patch` (70-line delta:
`compare_integrated_stream` + dummy history in d289 re-check; old `compare_integrated` unchanged),
`src/d309_tests.hpp`, `out/{d309_results.jsonl,d309_summary.txt,verify.json,inputs.sha256,
pins.sha256,checksums.txt}`, `out/extracted_binding.json`.

## Expected vs observed (key rows; full 99 in `out/d309_results.jsonl`)
| case | expected | observed |
|---|---|---|
| len 0/65535/65536/65537/409600 equal | EQUAL words=L, calls 0/128/128/130/800 | same (`n2=2*L`, ring checks min(L,65536)) |
| len L flip first / last | MISMATCH history 5 / 5+L-1 | same; partial chunks 65535 (last chunk 1023) local 65539, 65537 (1) local 65541 |
| 409600 flip 0/100/400000/last | 5/105/400005/409604 | same (chunk boundary 1024 -> 1029) |
| same ring flip@100 (cold/restored 33024) | MISMATCH history 105 | same; ring bytes equal, source differs |
| unknown: missing/fresh/cancel/ordinal/emitted/chain 0,2/source/len/empty ring | UNKNOWN observer 0/2/2/0/1/4/4/5/5/6 | same |
| short fetch at 2003 / overshoot | UNKNOWN history 2008 / 5 | same |
| request scope lo/hi,target,id,cut2,cut6 | MISMATCH request 0/1/2/3/6/10 | same |
| reuse tokens/pages/start/end/pages[2559]/missing pages | MISMATCH reuse 0/1/2/3 / reuse_pages 2559 / UNKNOWN reuse 4 | same (page_words 2048 stop) |
| append split / stale tape / inconsistent / header begin,owner | append 0 / append 2 / append 2 / history 1,4 | same |
| stale ring snapshot / missing slot | ring 400005 / UNKNOWN ring 344069 | same |
| fork append first/last / dropped append / cancel | history 261/268 / append 1 / observer 2 | same |
| real reserve+pin+restore 33024: equal/pos100/pos256 | EQUAL 33024 words 258 pages 66 calls / history 105 / history 261 | same; ring identical on pos100 |
| real restore fork output / cancel / request/reuse/page/owner | history 33029 / observer 2 / field mismatch | same |
| 72/8 burst equal | EQUAL hwords 29,491,488, logits 9,308,160 | same; stage history before logits; ordered_inputs before history |
| burst flips | ord/local 18/5, 0/105, 36/400005, 63/409604, last row71 appended 71/409612 | same |

## 72 decisions / 8 unique streams cost
Unique originals (tags 100..107), reuse lengths {0,32768,33024,65536,131072,262144,409600,98304}
with exact page-id arrays; 9 rows/stream (j=0..8, end=409600+j, j appended outputs, row ordinal 0..71).
- **Old materialization**: 72 rows x (409,600..409,608) = **117,965,952 B/arm** (112.5 MiB; 2 arms ~225 MiB).
- **New storage/arm**: **2,151,144 B** = 8 ring snapshots 2,097,152 + page ids 32,264 + outputs 288 +
  72 witnesses 72x184=13,248 + fixed 8,192 chunk buffers (+56 B RingView; TapeCtx 64x72 outside witness):
  **54.8x less per arm**.
- **Copies/fetch**: 28,864 calls/arm (400 chunks for j=0, 401 for j>0), **58,982,976 fetched words =
  235,931,904 B both arms**; reuse pages 72,594 words; ring-visible checks 4,423,716 words.
- **CPU time**: history loop **108.3 ms** (range 108-198 ms across 4 runs); integrated stream
  **128.3 ms** (adds 9,308,160 logit words); process peak 334,544 KiB dominated by untouched
  D307 legacy suite; d309 elapsed 0.712 s.

## Gaps / uncertainty
L2/L3 synthetic + real extracted D266 restore only; no HIP/real weights/target. Original pre-tail
tape is supplied by the source provider (checkpoint tail + original log/tape); `chain_state!=1`
fails closed `UNKNOWN observer 4`. Fork/cancel modeled concretely (shared real checkpoint + divergent
append; cancelled/stale observer; dropped append descriptor). Ring snapshot is per unique stream
(256 KiB), row append prefix referenced — live post-capture overwrite requires snapshot copy as done.
No production capture hook yet (adapter interfaces given). D308 fields untouched.

## Integration + named next test for F
Apply `patch/d309_history_adapter.patch` to D307/D294 `integrated.hpp`, ship `history_stream_adapter.hpp`,
populate `std::vector<d309::Witness>` beside `IntArm` rows at `build_decision`/emit edge
(scope/target/id/cuts from `slot.prefix`, reuse from `slot.pos`/`cp.pages`/`s.pages`/`prefix_start/end`,
append from emitted tokens, ring snapshot per stream, source = original tape), call
`compare_integrated_stream(a,b,wa,wb)`. Named next test: wire this producer on the f20+D266 host
path and rerun `run.sh` + D307 pinned diff; then hand D308 fields separately.
