# y12 blind review — dspine2 Pass-1 merge depth skip

**Verdict: PASS (no blocking findings).** Same-contract, wire-identical, kept rows byte-identical to full merge, signed-zero/order exact, sampled law preserved, no slowdown at depth 8 (host merge median ratio 1.000–1.003). Nits below.

## Pinned integrity
- `manifest.sha256` = `50422c54…092a824e`; 253/253 entries verify (`sha256sum -c --quiet`).
- `candidate.patch` = `cd9c99fe…e63deaa68`; only 3 files: `dspine2.cpp` (+155/-142 incl. reindent), `runtime_internal.hpp` (+1/-1), `test_runtime.cpp` (+211).
- Forward apply to `base` and reverse apply to `candidate` dry-run OK (`verify.log`); regenerated diff has identical hunks (only `a/b` headers vs `--label`).

## Change
- `dspine2_allgather_topk(..., max_depth=8)` validates `1..8` **before** copy/sync/allgather (line 42) and forwards it to merge (line 66).
- `dspine2_merge_topk(..., max_depth=8)` loops `r0 += 8`, `r = r0 .. r0+min(max_depth, rows-r0)` (lines 662–666); row body unchanged, skipped rows never touched.
- Pass-1 caller passes `max_count = max_b slots[b].count` (lines 1760, 1802–1804). Layout is `[b][depth]` proven from `k_dspine2_prepare` (`r=b*8+slot`, runtime_ops.hip:3789), `entry_finish`, `tail_hoist_norm` (`b*8+s+1`), `topk_local` (row-indexed), `spine_hop` (`b*7` compacted rows, default full depth).
- Test added `test_dspine2_pass1_merge_depth_skip` (6983–7200), registered in main (8825).

## Dispositions (evidence)
| Area | Disposition | Evidence |
|---|---|---|
| Full source / call graph | PASS | Only host merge callers: Pass-1 (explicit `max_count`) and spine Top-16 (default 8, rows=bs*7; full parity checked bs=1..16). No other `merged_*_pin` readers (`grep`: 1858–2050 only). |
| Protocol / agreement | PASS | Sampled `target_k` from `pass1_prefix_lengths` (rows `< count ≤ max_count`), rank-0 agreement keeps `≤ count`; `eff_max_count ≤ max_count`; harness passes 0.0/0.05/0.3/0.6/0.999 + mixed shapes. |
| Row validity | PASS | Every kept row == full merge bytes (base) and == independent oracle (`score desc numeric, id asc, +0 before -0`), incl all-invalid/single-valid rows, 63/64/65-valid boundary, histogram/radix/`std::sort`/high-ID fallback paths. |
| Compact + full tails | PASS | Packing loop copies `j=1..eff-1` fresh; compact only `j<target_k[b]`; full H2D `(eff-1)*bs*k`; per-step selection `j<target_k`/active; consumer sim reads only fresh rows, 0 stale. |
| Signed zeros / exact order | PASS | Handcrafted expected `{id5(-0), id7(+0,+0,-0), id9(+0,-0)}`; unordered preserves input sign bits; ±0 key low-bit keeps `+0` first only after score+id tie; bytes match oracle over 6 grid/seed rows × k=1024. |
| Sampled law / seeded replay | PASS | Fresh row bytes identical ⇒ distribution inputs identical; harness dist+dropped-Q check analytic rejection identity `<1e-12`, 32 seeds × 3 rows × (top_k 0/20/1024 × top_p 1/.95/.5) draws bit-equal. Q per-rank ULP handled by owner mapping (below). |
| Isolation / scrubbing | PASS | Transition test `8,1,5,3,2,8,4,7,1` on reused buffer: fresh rows rewritten byte-exact, skipped stay previous-step bytes; full slab zeroed at revoke/teardown (`scrub_host_staging`, engine.cpp:299–329, prefix.cpp:660). No cross-seq carry (thread_local cleared per row). |
| Wire geometry / raw casts | PASS | `per_rank = rows*k*8` unchanged; wrapper test 16×8×1024 = `kDspine2PktBytes` == 1,048,576 B; max_depth 1..8 delivers identical rank packets, 1 gather, exact deinterleave; slab offsets all 4096-aligned, byte staging via `memcpy`; `-fstrict-aliasing` + ASan/UBSan clean. |
| Speculative depth cap | PASS | batch slot count 1..8 (`Dspine2Batch::add` runtime_internal.hpp:811), `HALOMESH_DSPINE2_K≤8`, wrapper rejects 0/>8 before collective, `eff_max_count>8` protocol guard (1931), hybrid suffix caps drafts 15/rows 16 (531–532, static_assert 497) and appends one-hot Q without rereading merged rows. Direct merge clamps >8→8 (tested 999). |
| Error paths | PASS | Wrapper: capacity checks (missing pin/out ptr, n>MaxP1) before guard; invalid depth returns E_INVALID no gather; non-synced path copies then gathers; all ranks same `max_count` from broadcast plan; P1 error sorted-broadcast via agreement. |
| Perf integrity | PASS | Same per-row path; no alloc/sync/extra copy; depth=8 adds only outer block loop: bs16_all8 3.0127→3.0127 ms (ratio 1.000), all8_ord 3.4911→3.4911 (1.000), mixmax8 3.0407→3.0322 (1.003). |
| Negative controls | PASS | Mutants all caught: transpose `[depth][b]`, depth+1, keep-deepest, ignore max_depth, caller pack read `j==eff`, wrapper accepts >8, caller omits max_depth (skipped rows overwritten). |
| Rollback | PASS | Reverse dry-run clean; revert-only-merge restores behavior (default 8 = old loop full rows). |
| Minimalism | PASS | Production logic ~10 real lines + reindent; test 211 LOC covers shapes/transitions/consumers. Nits below. |

## Earlier concerns verified separately
- **Wire geometry**: not changed; allgather still full `rows*k` ids+vals, merge skips only compute; 1 MiB/rank at max shape; test proves packets identical across depths.
- **Casting across raw storage**: no new cast; `uint8_t` slab + `memcpy`, offsets aligned 4 KiB; pinned `Engine` test staging matches; clang ASan+UBSan no alignment/aliasing/UB.
- **Preexisting cross-rank disagreement**: Q/P `std::exp` is libm-ULP rank-dependent, but cyclic verify row owner `r%3` matches draft producer `step_owner = j%3` (slot0 default owner 0 == row 0 owner); only owner's `pending_q_sparse[r]` is consumed, tokens/masks agreed in 96 B exchange (`cyclic_verify_exchange`, runtime_internal.hpp:2585–2647; dspine2.cpp:2048–2075). For any chunk start r0, `first_j=(me+3-r0%3)%3` makes row `r=r0+j` owned by `r%3` (chunk g≤18), matching draft depth `r`; slot0 depth 0 owner 0 == row 0 owner 0. Non-cyclic path only when links invalid/unconnected (local). Stock cold 165/cached 120 parity facts have no logits/RNG tape in packet; y12 cannot change them (kept row bytes unchanged) and does not claim to.

## Executable evidence (work/d125, core 0, lock 0)
```
# build + tests (g++ 16.2.1, -O3 strict aliasing)
g++ -O3 -fstrict-aliasing -std=c++20 -o y12_review y12_review.cpp && ./y12_review
ALL_OK checks=209161
# clang 23 sanitizers
clang++ -O1 -std=c++20 -fsanitize=address,undefined -fno-sanitize-recover=all -o y12_review_san y12_review.cpp
ASAN_OPTIONS=detect_leaks=0 ./y12_review_san   -> ALL_OK checks=209161
# timing (interleaved base/cand, 3 warmups, 31 reps median; RSS 12.9 MiB)
./y12_review --bench 31   -> bench31.jsonl
```
Key bench rows (base=depth8, cand=max_count, ordered=false Pass1):
| shape | kept/skipped | base ms | cand ms | ratio |
|---|---|---|---|---|
| bs16 all1 | 16/112 | 2.996 | 0.375 | 7.99× |
| bs16 all2 | 32/96 | 2.995 | 0.761 | 3.93× |
| bs16 all4 | 64/64 | 2.988 | 1.519 | 1.97× |
| bs16 all8 | 128/0 | 3.013 | 3.013 | 1.000 |
| bs8 mix max8 | 64/0 | 1.476 | 1.473 | 1.002 |
| bs16 mix max8 | 128/0 | 3.041 | 3.032 | 1.003 |
| bs16 mix max2 | 32/96 | 3.045 | 0.766 | 3.97× |
| bs16 all8 ordered | 128/0 | 3.491 | 3.491 | 1.000 |
Per-row cost flat ~23.5 µs/kept row at bs16 (L2 miss regime); savings ≈ `1 - max_count/8` of merge. Default adaptive multi_k=2 → multi-stream typically max_count≤2 (3.9× host merge); solo offered k=8 → no skip (early target_k<8 still merges depth 8, unavoidable for prefix decision). Host merge 3 ms bs16 is overlapped with 35.4 MB tail GU GEMM — no model speed claim here.

## Nits / next smallest implementation
1. `static_assert(kDspine2Rows == kDspine2Block)` (runtime_internal.hpp:71–72) — merge block-periodic skip silently assumes it; spine already has 7 rows/seq relying on default full depth.
2. Direct `dspine2_merge_topk(..., max_depth=0)` skips all rows and returns void (wrapper rejects 0). Internal-only; clamp/assert or document.
3. Skipped tail bytes stay stale until revoke/teardown scrub (by design; tests assert it). If future consumer reads `j<eff` on full path, keep the `eff≤max_count` invariant or zero tail.
4. Optional per-depth skip only helps when all slots in group ≤max_count; mixed group with one k=8 gains 0 (mitigated by greedy/sampled+step grouping). Next lever if needed: skip per-row `depth≥count[b]` in Pass-1 merge+copy (still same wire) or compact step_ids upload to only target_k rows.

## Remaining evidence (L4/L5)
- Need real 3-rank gfx1151 full-step A/B with default adaptive at S=1,2,4,8: report four dims TTFT/decode agg+floor/p99/cold prefill, greedy token parity + sampled seeded replay; confirm host merge saving is unoverlapped (profile tail GEMM vs CPU merge).
- Cannot build/test HIP tree here: compile `test_runtime.cpp` on dev build machine under review gate.
- Stock vs v4b/v6 disagreement at cold 165/cached 120 remains unexplained by packet (needs matched logits/RNG tape); separate from y12, which is byte-identical on all consumed rows.

## Artifacts / checksums
`y12_review.cpp`, `wrapper_verbatim.inc`, `merge_verbatim.inc` (exact extracted lines 33–69, 626–823), `test.log`, `san.log`, `bench31.jsonl`, `verify.log`, `checksums.txt`.
