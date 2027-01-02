# D50 revised D38 per-step speculative telemetry

Status: host helper tests, JSON validation, mutation checks, patch algebra and
GCC/Clang syntax checks pass. Dev-only; no GPU, target, network, global edit,
commit, or deploy.

Inputs checked: J55 review `6d97681ad915e1413a27a1abd68be7e2650ef2ebf3b44958859a5bc407c11857`,
V8 overlay `ef64204ebe3bf0d6d8b973dbbb2b15f665b152f182824eb7f21fa6e29b48d748`,
old D38 delta `16c4d02fa9db77cd79d3f78ccd3b31346a1484374553222e9529d13186c24588`.

## Deliverables (all untracked under `work/d50-telemetry/`)

| File | SHA-256 |
|---|---|
| `delta_vs_v8.patch` | `1063edb567962f8c9b18edd713c6996cbe65e50e24adb143a1689e54b3578c7a` |
| `spec_telemetry.hpp` | `5af14c08b31d1e7422de889211aecb3d16c4fc2ec9e2cbf995502d74fb214109` |
| `test_spec_telemetry.cpp` | `e6140c3d2b2695b9bc03ad99bda40ae80d2bdadb5623816d70cbeef29a8157f1` |
| `validate_telemetry_json.py` | `0a01d3797c91cdf5fb46fe540fd292eac9952e506fed1c0637048c67f0464dc7` |

Delta still touches only:
- `kernels/runtime/src/spec_telemetry.hpp` (new; byte-identical to delivered copy)
- `kernels/runtime/src/runtime_internal.hpp`
- `kernels/runtime/src/engine.cpp`
- `kernels/runtime/src/forward.cpp`

## Five fixes

1. **Draft proposal cost (prefill drop + generation attribution).**
   `propose_batch` is timed as `Phase::Proposal`; `resolve_drafts` remains
   consuming-side `Phase::Draft`. Every step line/aggregate now carries
   `draft_gen_ms` (proposal-generation work executed in that step) alongside
   existing `draft_ms` (resolve + generation). A successful prefill that
   generated an eager draft now emits a normal `step` line with `S:0`,
   empty `slots`, `decode_steps:0`, and nonzero `draft_gen_ms`/`wall_ms`;
   pure prefill without draft work still emits nothing. Proposal cost is never
   silently discarded and is explicitly labeled generation-step cost.
2. **Sampled rejection with same-token correction.**
   Added `VerifierDecision {valid,rejected,accepted}` and host metadata:
   `ShardedVerifyResult` records the verifier's rejection flag and accepted
   draft count during the sharded loop (including double-precision rejection
   before device float residual sampling); dense sampled, cyclic RDMA sampled,
   greedy, and one-hot paths also supply explicit equality/flag decisions (or
   token-equality inference for equality verifiers). `observe_verify_decision`
   uses that verdict, so a correction equal to the rejected draft reports
   `rejected` at the true depth instead of acceptance+truncation. No changed
   sampling math, RNG draw, readback, or sync.
3. **Anonymous allocation generation.**
   `SeqState::alloc_gen` is assigned from `Engine::next_alloc_gen` (run-local
   monotonic counter, reset in `runtime_options`) on physical allocation,
   captured before `seq_reset` cancellation, and passed to stream
   open/complete/cancel. Step slot records carry `alloc_gen`; completion
   matches `(slot, alloc_gen)`. Aggregate keeps physical `slots` totals and
   adds bounded `generations` rows `{slot,alloc_gen,...}` (256-entry table with
   explicit `generation_overflow` count when saturated).
4. **Bounded, serialized output path with explicit drops.**
   Formatting uses a bounded 256 KiB `LineBuffer` (overflow = counted drop).
   A lock-free SPSC ring (4 slots / 3 usable records) feeds one dedicated writer
   thread; producer never waits on stderr/fabric. Writer emits each complete
   line under one `flockfile(stderr) ... fwrite ... fflush ... funlockfile`.
   `finalize_step_queued`/`maybe_emit_periodic_queued`/`emit_drain_queued` run
   after `fabric_mu` release with wall `end_ns` captured before formatting;
   `engine_release_fabric` drains/joins at teardown. Every record carries
   cumulative `dropped_records`; queue-full and oversize drops both increment
   it. Queue/work buffers are allocated once at enable/start, not per step.
5. **Non-emitting plain decode.**
   Stream registration now checks `row_emitting(flags)` over the run rows; a
   plain decode with emit bit clear is not registered and does not emit a
   failed step. Mixed plans register only emitting rows. `failed_streams=0`,
   `failed_steps=0`; pure non-emitting work preserves non-emission (no line).

Schema additions: `draft_gen_ms`, `dropped_records` (all records/rates),
`alloc_gen` (step slots and aggregate generation rows), `generations`,
`generation_overflow` (aggregates). Existing fields/semantics retained;
`device_elapsed_ms:null`, `expert_traffic:"unavailable"` unchanged.

## Verification (all pinned to one CPU with `taskset -c 14`, `ulimit -c 0`)

| Check | Result |
|---|---|
| GCC 16.2.1 O2 `-Wall -Wextra -Werror -pthread` strengthened tests | 2823 checks, 0 failures; validator OK lines=33 steps=26 periodic=4 drain=3 |
| Clang 23.1.8 O2 same flags | 2823 checks, 0 failures; validator passed |
| Clang ASan+UBSan+leak (`O1 -g`) | 2823 checks, 0 failures; validator passed |
| Clang TSan (`O1 -g`) | 2823 checks, 0 failures; validator passed |
| Prior D38 test set against new header (GCC O2) | 904 checks, 0 failures; new & old validators OK lines=24 steps=19 periodic=3 drain=2 |
| GCC/Clang `-fsyntax-only` `engine.cpp`, `forward.cpp` | all 4 passed (`-D__HIP_PLATFORM_AMD__`) |
| Patch algebra | delta applies cleanly to v8 → work; reverse applies work → v8; rejects b8 |
| Mutants (can test fail) | ignore decision 12 fail; drop prefill cost 13 fail; ignore gen 1 fail; all rows emit 1 fail; ring overwrite 3 fail |

New tests cover: prefill proposal step (`S:0`, `draft_gen_ms` kept, next stream
separate), same-token rejection at depths 0/2 plus legacy-classifier counterexample,
slot 0 gen1 decode/cancel + gen2 decode separation and generation mismatch,
generation table overflow, locked-sink full-queue drops + drain count + oversize
drop, concurrent external `fprintf` 150 noise lines vs 100 queued JSON lines
(100 intact JSON, 150 intact noise, 0 drops), mixed/plain non-emission.

Validator checks schema/types, rate/overflow/outcome/position/hist invariants,
privacy blacklist, new fields, and when `generation_overflow==0` per-generation
sums equal physical-slot totals.

## Limitations

- No hipcc/gfx1151 build, no GPU/cluster/live JSON sample, no overhead or
  throughput claim. Device timing stays `null`; expert bytes stay `unavailable`.
- `draft_gen_ms` is explicit generation-step cost as requested; if the next
  batch has different streams/S, that cost stays on the generation step and
  `by_S` bins it by the generation step's current S, not the consumer's S.
  Deferred resolve cost is `draft_ms - draft_gen_ms` on the consuming step.
- Proposal-generating prefill counts as a step (decode_steps=0, S=0) and its
  full wall enters cumulative wall; pure prefill without proposals stays silent.
- Generation rows cap at 256; `generation_overflow` counts per-generation
  updates omitted once full (physical slot totals still complete/valid).
- Serialization uses stdio FILE locking; raw `write(2)` writers outside stdio
  are not coordinated. Current-record drops are reported by the next record
  and by drained `drain` line (drain flushes the ring first).
- Sharded verdict metadata is host-only on existing `ShardedVerifyResult`;
  no HIP/device computation change. `runtime_ops.hip` was not hipcc compiled.
