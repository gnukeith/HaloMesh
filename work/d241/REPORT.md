# D241 REPORT — exercise the capture header through the actual decision builder

Assignment: D241, critical F engineering, owner `work/d241`, lock 10, core 10.
Coordinator F is the integration owner and consumer. No production recorder edit,
[Local workflow details omitted.]
Inputs verified accessible and bound: `compare-v1/d222` (manifest + extra),
`md6`, `mf1`, `V = ../reference-v8/kernels`, `pinned/f19` manifest
`555b701914b87bfbe56cd230ab68b5df6d8361975831781afefdc7e0b1736c67`.
F17 to F19 are compilation-only repairs; the pinned f19 candidate compiles its
capture header and hooks but ships no test that calls `build_decision`.

## Decision

The f19 capture header is **wired correctly for the tested greedy paths** when
driven through the actual source-extracted functions: emitted v2 decision rows
carry the real pre-decision history chain/len, row token/abs_pos/kind/flags,
the same mask byte that `forward.cpp` uploads to `row_mask_dev`
(`kind == 0 ? 1 : 0`), restored prefix tuple/cuts/digest, folded cache pages,
and actual per-rank local top-1 plus merged winner from `inline_pick_batch`.
The known controls are preserved on actual emitted rows: cold first token
mismatch at ordinal 165, cached at ordinal 120, earlier non-top change at 37
when a diagnostic Tier-B checksum is present, and missing-rank rejection when a
record actually lacks a rank.

The instrumentation is **not ready for acceptance** (synthetic fixture success
is not instrumentation readiness). Seven concrete blockers are listed below.

## Falsifier and result

Hypothesis H1 was that the actual f19 code emits true pre-decision state for
every emitted row. Rival: the rows are placeholder/synthetic only. Test:
`extract_sources.py` pulls exact slices from the pinned f19 candidate
(`runtime_internal.hpp`, `forward.cpp`, `collectives.cpp`, `spec.cpp`,
`prefix.cpp`, `math.cpp`) and `harness.cpp` compiles those slices verbatim with
the actual pinned `decision_capture.hpp`, `spec_telemetry.hpp`, and
`include/halomesh_engine.h`. Only GPU argmax kernels, RDMA transport,
tokenizer text, step-profile scopes and `step_plan_build` are host shims; the
host exchange simulates the real 6-byte per-rank packet, threaded 3-rank
exchange, zeroed peer and RDMA error.

Result: 5,483 C++ checks passed, 0 failed. 10,173 verifier checks passed,
0 failed. All emitted rows in the exercised scenarios matched independent
pre-state snapshots field by field. H1 holds for greedy rows; it is falsified
for sampled rows, pure-prefill emission, non-top logits, missing-rank visibility,
long restored-prefix history identity, and oversized JSON frames (blockers).

## Command and artifacts

    bash work/d241/run.sh

The script verifies the four input manifests, extracts the source slices,
compiles with
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`,
runs the harness and verifier under
`flock -x .../cycle/limits/10 taskset -c 10` with
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d241/out`,
and writes `out/checksums.txt`. No pinned input was modified.

Artifacts: `PLAN.md`, `REPORT.md`, `extract_sources.py`, `host_types.hpp`,
`harness.cpp`, `verify.py`, `run.sh`, `out/extracted_*.inc`,
`out/extracted_binding.json` (exact source lines and hashes for every slice),
`out/inputs.sha256`, `out/frames.jsonl` (actual `SpecTelemetry` frames),
`out/expected.jsonl` (pre-state expectations), `out/diagnostics.txt`,
`out/verify.json`, `out/checksums.txt`, `logs/`.

## What was exercised (actual extracted code)

* `build_decision` (actual text) through the actual `note_decision` lambda,
  actual `TokenSink::emit`, actual `SpecTelemetry::note_decision` and
  `finalize_step`/`render_json`, and the actual extracted emission loops:
  plain decode, plain mixed prefill+decode, spec greedy bonus (all drafts +
  bonus), spec greedy correction, spec prefill+decode mixed, pure prefill,
  sampled plain, mixed greedy+sampled, cached restore prefill+decode and the
  following decode step.
* `dec_picks` lifecycle: actual `dec_picks` init snippet, actual
  `HeadProjection::prepare` both greedy argmax branches (unfused and fused),
  actual `greedy_verify_picks`, actual `inline_pick_batch` (3-rank threaded
  exchange, tie-break, range/non-finite rejection, zeroed peer, RDMA error).
* History lifecycle: actual `TokenHistory::grow/append/scrub`, actual
  `share_prefix`/`restore_prefix`; cold vs restored chain, >32768-token restored
  prefix tail, 65540-token ring wrap.
* Controls on actual emitted rows: cold 167 steps (change at 165), cached 122
  steps with `emitted_base=40` (change at 120), 40-step non-top control.

## Evidence tables (observed)

| scenario | expected rows | actual rows | result |
|---|---:|---:|---|
| plain_decode | 1 | 1 | all fields match |
| plain_mixed | 2 | 2 | both owners match; 2 events |
| spec_bonus | 4 | 4 | bonus row matches |
| spec_correction | 2 | 2 | accepted + correction rows match |
| spec_prefill_mixed | 5 | 5 | prefill + decode rows match |
| pure_prefill | 1 | 0 | **dropped frame blocker** |
| sampled_placeholder | 1 | 1 | placeholder pick blocker |
| mixed_sampling | 2 | 2 | sampled argmax != sampled token blocker |
| cached_prefill_mixed | 2 | 2 | restored boundary/pages match |
| cached_decode_stale | 1 | 1 | stale prefix fields blocker |
| cold_base / cold_cand | 167 / 167 | 167 / 167 | first mismatch ordinal **165** (`pick_tok0`; out_token also differs) |
| cached_base / cached_cand | 122 / 122 | 122 / 122 | first mismatch ordinal **120** (`pick_tok0`; out_token also differs) |
| nontop_base / nontop_actual | 40 / 40 | 40 / 40 | actual **NO_DIVERGENCE**; diagnostic `pick_chk2` at **37** |

Direct checks:
* 3-rank threaded `inline_pick_batch` chose 257, winner_rank 0,
  ranks_present 7; tie chose 43104 rank 1; out-of-shard and NaN rejected.
* `prepare` non-fuse and fuse both produced picks/winners 200/201 and 210/211.
* `restore_prefix` full: start=33024, end=0, scope=2748, pages 0,1,257;
  partial target: start=33024, end=33152; unpinned restore rejected.
* `build_decision` non-text row: kind=2, mask=0, spec_cell=17, pick winner 250.
* `render_json` max-value record: sizeof POD 336, 640-byte buffer returns 640,
  last byte 0, **truncated**.

## Precise blockers (evidence in `out/verify.json`, `out/diagnostics.txt`)

1. **Pure-prefill / cached-restore decision frame is dropped.**
   `SpecTelemetry::build_step` (spec_telemetry.hpp:2707) early-returns when
   `scratch.record_count == 0 && status == 0 && !scratch.draft_work`, ignoring
   `dec_n`. A prefill-only step has no decode `add_stream` record, so
   `note_decision` is lost. Evidence: `pure_prefill` expected 1, actual 0;
   `pure_prefill frame_dropped=YES`. Mixed prefill+decode works because the
   decode stream record keeps the step.
2. **Sampled rows emit placeholder or wrong decision.**
   All-sampled: `HeadProjection::prepare` returns at `if (!head.greedy)` before
   filling `dec_picks`, so the emitted row has `ranks_present=0`, all
   `tok=UINT32_MAX`, `winner=UINT32_MAX` while `out_token=123`.
   Mixed greedy+sampled: `prepare` fills `dec_picks` with local argmax for every
   row; the emitted sampled row has `pick.winner=88` while `out_token=99`.
   No sampled distribution or actual sampled decision is captured.
3. **Non-top logit change is invisible.**
   `decision_capture.hpp` declares `shard_chk`, but `inline_pick_batch`
   never fills it; every actual emitted `pk[r][2]` is 0. Actual
   `nontop_base` vs `nontop_actual` frames are identical (`NO_DIVERGENCE`).
   A diagnostic Tier-B `pick_chk2` change at ordinal 37 is detected by the
   comparator, proving the control is preserved only when the field exists.
4. **Missing rank is invisible inside `inline_pick_batch`.**
   `inline_pick_batch` loops every rank and sets `ranks_present |= 1<<rank`
   unconditionally; a zeroed peer packet (score 0.0, local 0) is accepted as
   rank present with `tok=offset[rank]` (`tok1=43104, tok2=86208`,
   `ranks_present=7`). Only an RDMA exchange error propagates; a missing peer
   whose packet reads as zero is not rejected. Comparator `MISSING_RANK`
   fires on a synthetic record with `prs=5`, but actual capture cannot
   represent that case.
5. **Restored-prefix prior chain is tail-only.**
   `share_prefix` (prefix.cpp:754) resets `history = {}` and appends only
   `cp.tail` (<=32768 tokens). For `token_end=33024`, `begin=256`, the restored
   chain is `f0f0a5ac42263ef2:c91f1eca5a6efb11`; a cold full history over the
   same tokens is `7c1b6127abe890f8:6454d46223504b5a`. Two different full
   histories with the same tail produce identical `prior_lo/hi`
   (`same_tail_collision=YES`). 128-bit chain across >32768 restored prefix is
   not bound.
6. **Stale restored-boundary fields on later decode rows.**
   After cached prefill, `s.prefix.scope/digest/prefix_start` persist while
   `SlotMeta::prefix` is default (`prefix_id=kNoPrefix=128`, `prefix_target=0`,
   `prefix_end=0`, cuts zero). Actual `cached_decode_stale` row emits
   `prefix_scope=43981`, `prefix_start=256`, nonzero digest with
   `prefix_id=128`. Also full restore emits `prefix_start=256, prefix_target=256,
   prefix_end=0`, while partial restore emits `prefix_end=target`.
7. **`render_json` 640-byte truncation and JSON omissions.**
   `spec_telemetry.hpp` uses `char buf[640]`; a max-value `DecisionRecord`
   makes `render_json` return 640 with last byte 0, so the appended frame is
   invalid JSON. `render_json` also omits POD fields `run` and `emitted_in_run`.
   No-prefix rows emit `prefix_id=128` (`kNoPrefix`), not `UINT32_MAX`.

Additional note: `mask` is re-derived as `rp.kind == 0 ? 1 : 0`, not read from
`row_mask_dev`. It matched `forward.cpp`'s actual `valid[]` upload formula for
both text (kind=0, mask=1) and non-text (kind=2, mask=0) rows, so it is a real
pre-decision value today, but it is not an independent mask capture and would
drift if `forward.cpp` ever changes `valid[]`.

## Evidence level, cost, uncertainty

L2 simulation + L3 host for the source-extracted C++ harness and emitted
frames; no HIP build, no target run, no real weights, no real logs. Measured
cost from `/usr/bin/time -v` (`logs/harness.err`): user 0.01 s, system 0.00 s,
elapsed 0.02 s, peak RSS 28,444 KiB (well under 450 MiB; prefix buffers
~6.3 MiB per engine). Generated output is ~2.2 MiB (`frames.jsonl` 663 KB,
`expected.jsonl` 634 KB, other artifacts small). No speed or model claim is
made. Synthetic fixture success does not establish instrumentation readiness.

## Handoff to coordinator F

Named next consumer: coordinator F (integration owner). Minimal next test:
fix blockers 1, 2, 3, 4, 5, 6, 7 in the pinned candidate before accepting v2
decision frames, then rerun `bash work/d241/run.sh` and require zero blockers.
The exact missing observations and source anchors are in
`out/extracted_binding.json` and `out/diagnostics.txt`.
