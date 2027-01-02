# D241 PLAN — exercise the capture header through the actual decision builder

[Local workflow details omitted.]
Cargo, network, target access, or production edits. Inputs (read-only, sha256
bound by extract_sources.py and out/inputs.sha256):
- Q/d222 including extra.sha256 (Q = /tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1)
- Q/md6, Q/mf1, V = ../reference-v8/kernels
- cycle/pinned/f19 manifest 555b701914b87bfbe56cd230ab68b5df6d8361975831781afefdc7e0b1736c67

## Falsifier

Hypothesis H1: the f19 candidate's actual `build_decision`, `dec_picks` lifecycle,
`TokenHistory` lifecycle, and both emission loops produce emitted v2 decision rows
whose fields are the real pre-decision state: history chain/len before commit,
row input token/abs_pos/kind/flags, the same mask `forward.cpp` uploads to
`row_mask_dev`, restored prefix boundary/cuts/digest and cache-page fold, and
actual per-rank local top-1 plus merged winner from `inline_pick_batch`.

H1 is falsified if any emitted row:
1. has a `mask` that is not the actual uploaded `valid` value (or is only a
   re-derived placeholder rather than the pre-decision mask),
2. has a `prior` chain/len that is not the pre-decision history, or that fails to
   bind the full history after a cached/restored prefix or non-canonical history,
3. has placeholder/absent `pick` (all `UINT32_MAX`, `ranks_present=0`, or argmax
   winner disagreeing with a sampled `out_token`) instead of the real local and
   merged decision,
4. emits stale restored-boundary fields (`prefix_scope/digest/start`) on later
   decode rows where `prefix_id == kNoPrefix`, or drops prefill-only decisions
   because no decode stream record exists in the step,
5. loses the known controls: cold 165 / cached 120 first token mismatch,
   earlier non-top-logit change, or missing rank.

The harness is CPU-only and source-extracted: exact function bodies and the two
emission loops are extracted verbatim from the pinned f19 candidate by
`extract_sources.py` (anchors + line ranges + hashes recorded), compiled with
the actual pinned `decision_capture.hpp`, `spec_telemetry.hpp`, and
`include/halomesh_engine.h`. Only GPU kernels, RDMA transport, tokenizer text,
step-profile scopes and step_plan_build are host shims/fixtures; the host
exchange simulates the 6-byte per-rank inline packet and a zeroed/missing peer.
Diagnostic synthetic only; no production recorder edits.

## Tests

1. Binding: verify f19 manifest hash and manifest; hash all inputs and extracted
   source slices.
2. History lifecycle: actual `TokenHistory::grow/append/scrub`; cold vs cached
   `restore_prefix`/`share_prefix`; >32768 prefix tail collision; >65536 wrap
   chain continuity.
3. `inline_pick_batch`: 3-rank threaded exchange using actual code; local range
   and non-finite rejection; tie-break smaller token; zeroed/missing peer;
   preloaded peers for `prepare`.
4. `dec_picks`/`prepare`/`greedy_verify_picks`: greedy both argmax branches;
   all-sampled placeholder; mixed greedy+sampled argmax-vs-sample mismatch.
5. Emission loops (actual extracted spec if/else block and plain for-loop) with
   actual `note_decision`, `build_decision`, `TokenSink::emit`, `SpecTelemetry`:
   plain decode, mixed prefill+decode, spec verify bonus, spec correction,
   cached restore prefill/decode, pure prefill step.
6. Controls: actual emitted rows for cold 167 steps (change at 165) and cached
   122 steps (change at 120); non-top logit change at ordinal 37; missing rank;
   cross-owner record; stale restored boundary; render_json max-field bounds.
7. Distinguish synthetic fixture success (our comparator catching injected
   differences) from instrumentation readiness (what the actual f19 rows carry).

## Commands

All compile/compute under `flock -x .../cycle/limits/10 taskset -c 10`, with
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d241/out`.
Run `bash work/d241/run.sh`; it verifies inputs, extracts, compiles with
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`,
runs the harness and verifier, writes `out/` evidence and checksums, and exits
nonzero on any failed check.
