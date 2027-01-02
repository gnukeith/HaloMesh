# F15 blind integrated preflight review (d124)

Inputs pinned/f15 only + cycle/d90/validate_frames.py + d90 existing consumer. Worktree source untouched; all artifacts under `work/d124`.

## Inputs / replay

- `manifest.sha256` sha256 = `dad832918a92023ce143713435f61b73c71b19cf9445786635349b0c5aa6c6ef`; all 258 listed files verified `OK`, 0 unlisted.
- `candidate.patch` sha256 = `9a7034740d62b44aa5402cc05691b73daf8d48e8cea3f1e08c4fd1874d972042`.
- Patch replay into `replay/` (copy of base, `patch -p1`) is byte-identical to candidate: `patch_replay_diff.txt` = 0 lines; 11 files touched vs v8 (CMake, collectives, dspine2, engine, forward, runtime_internal, +2 headers +3 test files).
- No token-path divergence vs v8 found in the non-telemetry branches: callback latch was already `status==OK` in base; `do_ffn`/`target_stage`/index refactors preserve order/calls; `prefetch.post` move is last statement of same block. Added profiling sync is opt-in only.

## Verdict

**Conditional: source replay/build/tests green; must fix delivery/prefill+plain blind spot and long-run summary loss before calling F15 telemetry integral.** Engine/token semantics are intact; telemetry has 2 blocker findings + 3 should-fix counters/thread issues, and maintained suite has no engine-integration test.

## Findings (severity, source disposition)

### B1. Prefill + plain delivery/callback timing are lost (mixed/failure honesty) — BLOCKER
Source: `forward.cpp:2983` (`sm.kind != 0` skips prefill add), `forward.cpp:3545` (`if (!prefill && spec_telem_on)` skips prefill completion), `forward.cpp:3646` (`!meta.kind` skips prefill), `forward.cpp:3610` (only spec branch transfers `sink.callback_ns`), `forward.cpp:2854-2860` (TokenSink times all callbacks when enabled).
- Prefill emitting token: callback accepted/refused/suppressed is counted in TokenSink but never copied to any stream record; prefill-only step refused has `delivery.{accepted,refused,suppressed,unattempted,streams}=0, ok:true` while `ok:false/status:17`. Mixed prefill refusal latches sink, later decode suppression is recorded, **prefill refusal and prefill stream denominator vanish**.
- Plain decode branch (`plan.spec_verify==0`): callback wall time goes into `sink.callback_ns` (forward.cpp:2860) and is never excluded/published; `callback_ms` is always `0.000000` for plain steps even when delivery is recorded. Spec branch publishes it (`verify 5ms - callback2ms -> verify_ms 3, callback_ms 2` control passes).
Control: `B22` prefill fail + `B23` mixed row in `f15_controls.cpp`; step line `streams:1 refused:0 suppressed:1` vs actual refused prefill stream; plain `callback_ms:0`.
Fix: add prefill completion (or completion for every emitting run) with per-run callback diff, and always accumulate step callback_ns (separate from verify subtract; only subtract in spec path).

### B2. 4096 split-summary overflow remains in reachable long run; summary is dropped, consumer accepts — BLOCKER (prior question partial)
Source: `spec_telemetry.hpp:2242-2275` (only compact delivery aliases + trailing-zero trim; full buckets/positions/timings remain), `:2367-2379` drop `summary_missing++`, `:2398-2432` details+end still sent, drain `full_ok=false`; `engine.cpp:2182` ignores periodic return; `engine.cpp:1572` ignores drain return.
Controls:
- `longrun_sweep`: 5 buckets × 8 pos nonzero: full=4055@~1e3, trim=3926@1e4, **NONE@1e5** (full 4399/compact4296/trim4098 >4096).
- API `LONGRUN_API`: 12,000,069 verify rows / 215,055 steps with S={1,2,4,8,16}, K=8: drain summary fits only as compact (`len=4037`, `"cb"` alias). Max state full=8397/compact8294/trim8136.
- `form_roundtrip` max state with 64 gens: `emit=0`, frames=64 details + end, **no drain summary**, end reports `split {aggregates:1, summary_missing:1, end_written:0}`; d90 validator **passes** (`frames=65 validation_errors=0`). Softening: summary is never >4096; drain fails closed and next record carries split census.
Fix: reduce summary payload (always compact buckets / drop redundant health/positions/aliases; or detailize buckets) so max uint64 fit <=4096 without drop; or bump split-summary bound; add long-run digit fixture + validator requirement.

### B3. Per-slot/gen delivery has no stream denominator; generation_overflow inflates per lookup — SHOULD FIX
Source: `spec_telemetry.hpp:1822-1827` serializes 4 token counters but not `streams`/`incomplete_streams` (maintained in both `DeliveryCensus`s); `:2738-2747` increments `slot_gen_overflow` on every table miss.
Evidence: `DENOM gen-row` has `delivered_accepted:3,refused:1,suppressed:1,unattempted:0` and no `delivered_streams`/`incomplete_streams`; run-wide has `streams:3,incomplete:1`. `gen_overflow`: fill 256 gens -> overflow0; one new gen (999) over 5 steps -> overflow **5** (want 1 unique); another gen with 2 streams -> **7** (want 2). Fix: emit stream denominator fields in slot/gen rows; track overflow transitions (or document lookup-miss semantics + dedup by `(slot,gen)`).

### B4. Terminal split end loss is only out-of-band — SHOULD FIX / gap
`end_written/end_missing` accounting now truthful (F10 sweep + `TERMINAL_END_DROP`: 260 attempted, 259 delivered, split.end_missing=1, drain_ok=false). But terminal drain has no next record: delivered frames are `drain(summary) + 258 details`, no `aggregate_end`, and d90 validator passes (`frames=259 validation_errors=0`). Only `DiagnosticSnapshot.split_end_missing` tells. Fix: emit a tiny split-loss trailer on terminal failure if possible, and teach validator/maintained tests that overflow summary requires end (or diag is mandatory).

### B5. CaptureSuppressGuard fields are plain shared state across concurrent lanes — SHOULD FIX (actual runtime capture is single-lane decode/cp/mr-ffn; API/dual-lane future risk)
Source: `step_profile.hpp:755-767,1188-1225` (`suppress_depth_`, `capture_*`, bases non-atomic). Control two simultaneous guards: `ra=5 sa=6 rb=3 sb=1` vs want `2/5,3/1`; non-capturing lane StageScopes both marked `suppressed=2`. Fix: lane-local suppress depth/counters merged with capture props, or atomic per-guard slots.

### B6. Minor / boundary
- `note_unbuilt_drop()` adds record drop with bytes untouched; built >4096 summary/detail bytes are absent from `bytes_attempted/dropped` (ledger equality holds, byte coverage doesn't).
- `emit_drain_sink` sets `drain_ok=full_ok` ignoring `complete` arg; live-worker teardown (`complete=false`) can yield `drain_ok=true` with `final_complete=false` (fields separate, easy to misread).
- `slot_gen_for`/cancellation: runtime uses `note_cancel` only (never `note_cancel_planned`), so every cancellation is `cancelled_unknown=1/planned null`; F10 planned API only tests.
- Profile `Sampling` scope wraps tokenizer_text+callback; `sampling_ms` includes client callback (telemetry excludes it from verify, profile doesn't).
- Compact v1 aliases (`delivery.{a,r,s,u,n,i,ok}`, `cb`, `phase_scope=batch_nonadd;no_cb`) pass d90; external full-name consumers break only on compact fallback (documented in header; end full).
- Rank>0 telemetry=1+FD accepted/ignored (not validated/CLOEXEC), unlike rank0 fail-fast.

## Host controls / commands (core1, ulimit -f 16384, RSS<=8MiB)

All binaries from `replay/runtime/src`:
- Maintained: `test_spec_telemetry` `checks=108440 failures=0` 0.19s; `test_spec_telemetry_f10` `173/0`; `test_step_profile` `28 run 0 failed`; UBSan unavailable (libubsan missing — gap).
- `--dump-json` -> d90: `frames=1170 groups=12 events={step:34,periodic:7,drain:5,detail:1121,end:3} validation_errors=0`.
- `f15_controls` (RC0, 2,667,825 checks): `--wrap=send` EINTR1 -> attempted1/written1/2 syscalls; EINTR2 -> dropped1; EAGAIN -> dropped1 no latch next write; partial -> written7/dropped1/partial1/latched; EIO -> failure1; callback plain0/spec2ms + verify subtract; prefill/mixed delivery loss; per-slot no denominator; terminal end drop; longrun compact; concurrent capture mismatch.
- `longrun_sweep`, `form_roundtrip` (full/compact/trim JSON parse-equal exact values incl floats), `gen_overflow`.
- Validator runs on missing_end, longrun_summary, form_{full,compact,trim}, max_nosummary: all `validation_errors=0`.

## Checklist dispositions
- **Off overhead:** pointer checks only in runtime; no alloc/clock/sync; still per-token TokenSink 4 counters + StageScope stack objects; prof on adds one hipEventSynchronize/step + 8192 events. Tests cover no clock/no alloc/destroy symmetric.
- **Timing/async:** HostPhase wall exact, callback excl only spec (B1); GPU events union/overlap/gap/denom & deferred cleanup/sync failure covered; profile stages fit 4096/8192 caps with explicit incomplete; supported 8×128 ordered prefill loses sample by design (documented test).
- **Ordering/completion:** summary<details<end; `finish_publication` only after snapshot/image cleanup; fail path marks pending failed + unverified census (controls/F10/tests).
- **Drop vs delivered:** ledger exact for EINTR/EAGAIN/partial/EIO/unbuilt; end accounting truthful; terminal in-band gap B4.
- **Thread safety:** diag seqlock safe; lanes atomics; capture race B5.
- **Privacy:** run id splitmix( mono+boot/ptr), no seq/token/text; `check_line_basics` on dumped frames; stderr profile buckets only.
- **Protocol/v1 bytes:** schema/rank/run/order/index/total exact; max record cap; bounded details 1133B, end1641B; compact/trim numeric parse equal.
- **Failures/rollback:** callback refusal latches sink, step status false; env strict; telemetry flag off rejects stray FD; patch additive/internal; rollback = revert 11 files (no persisted state/ABI change).

## Gaps separate
1. No maintained runtime integration test: `run_step`/`forward_execute` telemetry add/complete/prefill/plain/callback exclusion/periodic/drain, env init/failure, profile emission are only header unit tests (test_runtime unchanged).
2. d90 validator accepts split summary without end and split aggregate without summary (passes both controls); doesn't check delivery/compact aliases.
3. No long-run digit fixture (>12M / saturated counters) in maintained suite; max position/bucket digits untested.
4. UBSan/TSan libs absent; no sanitizer run (static + control evidence only).
5. Actual multi-rank profile emission/replay parity and real HIP event timing unrun (no HIP/service allowed).
