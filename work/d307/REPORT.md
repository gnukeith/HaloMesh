# D307 REPORT — worst-case joined synthetic diagnostic completeness and cost

Owner `work/d307` only; lock/core 10; one job; coordinator F is integration owner/consumer.
Synthetic CPU only; no instrumentation, service, HIP/Cargo, target, network, commits, or
input edits. No raw IDs, scores, prompt, seeds or frame data in artifacts; synthetic data
stayed in memory. All D294 guards kept (INTEGRATED cases=23 checks=5950 failed=0).

## Inputs verified at outset (all accessible, none missing)
`Q/d294` (+`src/`, `patch/`), `d289`, `d278`, `d263`, `d266`, `d272`, `d241`, `md6`
manifests and nonempty supplements all `sha256sum -c --quiet` rc=0; empty supplements noted
as empty. `V/runtime/src` present (27 files). `pinned/f20` manifest hash
`5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a` verified; D263+D278+D266
patches applied fuzz=0 to a private copy of f20 candidate; source extraction bound in
`out/extracted_binding.json`, `out/inputs.sha256`. No other workspace opened.

## Command / artifacts / cost
`bash work/d307/run.sh` (manifests, build, run under
`flock -x .../limits/10 taskset -c 10`, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=out`, flags
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`):
**rv=0, 1.250 s CPU, peak RSS 334,464 KiB (326.6 MiB < 450 MiB)**, out/ 560 KiB,
logs/ 12 KiB (aggregate JSONL/summary/checksums only; no raw frame/expected/adapter files). Checks: existing D294 integrated 23/5950/0 preserved;
D307 cases=29 checks=13350 failed=0. Artifacts: `PLAN.md`, `REPORT.md`, `run.sh`,
`src/d307_tests.hpp` + copied D294 source-extracted harness, `out/d307_results.jsonl`,
`out/d307_summary.txt`, `out/integrated.jsonl`, `out/integrated_summary.txt`,
`out/extracted_binding.json`, `out/inputs.sha256`, `out/checksums.txt`, `logs/`.

## Measured memory and copies (exact)
- `sizeof(IntRow)=272 B`, `sizeof(LogitGen)=104 B`, `sizeof(DecisionRecord)=360 B`
  (D278 336+24); wrapper per row = 376 B.
- Legal 8-stream x (8 drafts + bonus) full 72-row burst, 409600-token histories:
  history materialization = **117,965,952 B/arm** (72 rows x ~409600 uint32; exact sum incl
  within-step appended tokens); two arms ~235.9 MB; peak process RSS 334,456 KiB with
  scoped release (no 4-arm overlap).
- Equal compare: 9,308,160 words = 72 x 129280; fixed chunk buffers 8,192 B; fetch calls
  **9,288/arm** = 72 rows x 129 chunks (43+43+43), out-of-range calls 0; fetched bytes both
  arms **74,465,280 B** (9,308,160 x 8); compare 33.5 ms; both builds 69.7 ms; frame JSON
  72 decisions, 51,785 B, max decision 652 B (<=65536 and <=1280).
- Mixed 67-decision burst: frame 48,933 B, max decision 661 B; sharded 60 decisions /
  44,298 B; absent-peer 67 / 48,925 B; both 60 / 44,290 B.

## Expected vs observed (all statuses; coordinates are comparator surface)
| case | expected | observed |
|---|---|---|
| `burst_full72_equal` | EQUAL complete | EQUAL words=9,308,160 |
| `burst_last_row_rank2_43071` | MISMATCH logits 71/2/43071 | same |
| `burst_mid_row_rank1_1024` | MISMATCH logits 10/1/1024 | same |
| `burst_mixed_no_unknown_equal` | EQUAL complete | EQUAL words=8,661,760 |
| `burst_sharded_missing_gpu_word` | UNKNOWN selection_draw first sharded row | UNKNOWN selection_draw 22/-1/5 |
| `burst_absent_peer` | UNKNOWN rank_evidence first absent row | UNKNOWN rank_evidence 9/0/0 |
| `burst_absent_and_sharded_priority` | rank_evidence before selection_draw | UNKNOWN rank_evidence 9/0/0 |
| `burst_reject_vs_accept` | MISMATCH commit_cancel refused | MISMATCH commit_cancel -1/-1/2 |
| `burst_eos_equal` | EQUAL | EQUAL words=8,273,920 (64 decisions, finished=1) |
| `burst_eos_vs_no_eos` | rows differ | UNKNOWN ordered_inputs 64/-1/-1 (64 vs 67 rows) |
| `burst_shared_vs_independent_callback` | census/frame differ | **EQUAL (false-equal; see below)** |
| `burst_history_409600_early_flip` | D266 chain differs | **EQUAL (false-equal; see below)** |
| `burst_history_409600_ring_flip_coord` | MISMATCH at original 400000 | MISMATCH history 0/-1/**6789** (true 400005) |
| `burst_history_tokens_len_truncated` | UNKNOWN history | UNKNOWN history 0/-1/65541 (5+65536) |
| `burst_eos_param_diff` | eos_id differs | **EQUAL (false-equal; see below)** |
| `frame_boundary_65536` | accept N, refuse N+1 | accept 54 (frame 65,057 B), refuse 55 (need 66,169 B, limit 65,536, marker frame 5,185 B) |
| `refused_frame_false_equal` | refused frames differ | **EQUAL (false-equal; see below)** |
| `window_cold_165` | first diff at window step 165 | MISMATCH logits comparator row0 rank2/43071, window step 165 (n3), 166 steps, 46.1 ms |
| `window_cached_120` | first diff at window step 120 | MISMATCH logits comparator row0 rank0/17, window step 120 (n3), 121 steps, 34.5 ms |

## First false-equal / false-difference (ordered by discovery)
1. **Callback delivery census unbound (first false-equal, T4):** shared engine sink vs
   independent per-stream callbacks with late rejection at stream6 row7 both return EQUAL
   (8,661,760 words) although frames differ and delivery census differs: shared
   accepted/refused/suppressed = 56/1/10, independent = 65/1/1 (suppressed diff 9).
   `IntArm`/`compare_integrated` binds only aggregate committed/cancelled/refused/finished/
   status plus per-row ev/out, not per-stream delivered_accepted/refused/suppressed/
   unattempted. Rejection-vs-accept itself is detected (MISMATCH commit_cancel field2).
2. **409600 original-history false-equal (T6):** two arms whose stream-0 original history
   differs at position 100 but shares the last 65536 tokens return EQUAL (9,308,160 words)
   even though D266 `chain_lo/hi` differ and frames differ (`prior_lo/hi`). `TokenHistory`
   capacity 65536 overwrites positions [0,344064); D294 rebuilds `hist_tokens` from
   `history.at(i)` (ring aliases), so the difference is invisible. If evidence is represented
   as `tokens_len < end` (65536 vs 409600), D289/D294 returns UNKNOWN history at local
   65541; the actual first lost original token is local 5. First unknown field under the
   409600 legal burst is therefore `history_state/history`, currently masked as false EQUAL.
3. **Refused 65536 frame false-equal (T7):** a 55-record mixed-outcome frame is correctly
   refused (marker count=55, need_bytes=66,169, limit=65,536, no decisions, frame 5,185 B)
   and 54 records fit (65,057 B, order row0..53 preserved), but `parse_decisions` returns
   empty for refused frames. Two refused frames with different underlying decisions both
   parse to zero rows and `compare_integrated` returns EQUAL — refused/truncated decisions
   are indistinguishable from a legitimate zero-row equal arm.
4. **EOS parameter false-equal (T5):** two same-row/same-finished arms differing only in
   `eos_id` (frame differs) return EQUAL (8,661,760 words); termination parameters
   (`eos_id`, `max_tokens`, `eos_hit`) are not bound by `IntRow`/`ParsedDec` comparison.
   EOS early termination itself is caught (row-count UNKNOWN ordered_inputs 64).
5. **Ring-flip coordinate mislocation (T6):** a real flip at original position 400000 is
   reported at history local **6789** (alias slot 6784 + 5) instead of true 400005; a true
   difference at the wrong coordinate (not a false-equal).

No false-difference (UNKNOWN/MISMATCH on equal arms) was observed: equal full/mixed/EOS
bursts returned EQUAL with exact word counts; rank/row order preserved (last row 71 and
mid row 10 coordinates exact); stage priority state<rank_evidence<logits<selection_draw<
commit_cancel preserved.

## 165/120 diagnostic in a simulated bounded window
**Yes, synthetically, within a bounded 166/121-decision window** (not the archived run):
cold 166 steps first diverged at window step 165 (comparator row0 rank2/43071) in 46.1 ms
CPU; cached 121 steps first diverged at window step 120 (row0 rank0/17) in 34.5 ms; max
history 664/484 B (<=65536 ring exact), fixed logit buffers 8,192 B, O(steps) metadata.
Limits: events.md supplies no matched full logits/activation/RNG/client tape, so this cannot
diagnose the historical stock difference or cause; and a window requiring original 409600
history beyond the 65536 ring cannot be reconstructed by host state (false-equal above).

## Negative/edge controls, gaps, next for F
Kept every guard; negative controls: absent peer, missing GPU word, both-priority, late
rejection, EOS termination, wrong-shard/last-word/ordinal mutations, exact 65536 boundary
and refusal marker, order preservation, disabled/ordinary checks via preserved D294 suite.
Gaps: synthetic extracted-source L2/L3 only; no HIP/real weights/target; sharded rank
evidence in D294 is a synthetic flag (real transport evidence is D272); `IntRow` layout
measured 272+104 B in this build. Named next test for F: add per-stream callback delivery
census + `decisions_refused`/frame-completeness status + D266 chain identity (or explicit
UNKNOWN for ring-wrapped history) + termination params (`eos_id/max_tokens/eos_hit`) to the
integrated arm binding, then rerun this suite and D294 controls; do not treat synthetic
bursts as instrumentation readiness.
