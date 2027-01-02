# F05 — independent review of the composed cycle patch

Reviewer lane: F05, host CPU 7, read-only. No network, no sockets opened, no
[Local workflow details omitted.]

**Input under review**
`/tmp/hm-delivery-study.CoKUaGGX/review/cycle/combined_delta_vs_v8.patch`
sha256 `4702d5449d4f8950ce1be18bd3aeae80ee96f7306e4518b279c836d799720a9c`
(9068 lines; verified by `sha256sum`).

**Baseline** a fresh copy of `../reference-v8`. The patch applies cleanly with
`patch -p1` (`git apply` reports "Skipped patch" for all ten files because the
scratch copy sits inside an unrelated git worktree; `patch -p1 --dry-run`
reports all ten files checking clean, and the applied tree differs from `v8` in
exactly the ten expected paths).

**Scope** interaction of the new per-step profiler
(`kernels/runtime/src/step_profile.hpp`, `HALOMESH_STEP_PROFILE`) with the new
speculative counters (`kernels/runtime/src/spec_telemetry.hpp`,
`HALOMESH_SPEC_TELEMETRY`) inside the composed
`engine.cpp` / `forward.cpp` / `collectives.cpp` / `dspine2.cpp` /
`runtime_internal.hpp` / `CMakeLists.txt` changes. 55 `StageScope` sites
(collectives 15, dspine2 1, forward 39) and 4 `HostPhase` sites were read.
The standalone telemetry implementation is owned by another reviewer; it is
read here only as far as the composition requires.

**Verdict: do not ship as composed.** One high-severity defect (F1) lets a
diagnostics fault fail a live decode/prefill step and permanently poison the
rank's fabric. One high-severity operational risk (F2) lets either diagnostics
flag block engine start. Three medium findings concern wall attribution,
survivorship bias in the profiler census, and an unbounded frame budget on
exactly the long-prefill workload the program targets.

---

## 1. Method and evidence

`work/f05/tests/f05_interaction_test.cpp` (772 lines) is a blind host harness
that includes the **real** `step_profile.hpp` and `spec_telemetry.hpp` from the
patched tree and drives them with a scripted clock and fake event ops. It
replicates the scope nesting the patch installs (`StepScope` →
`StageScope` chains → `CaptureSuppressGuard` → `LaneScope` → `seal` →
`finish_publication`) rather than executing `forward.cpp`, which cannot be
compiled without HIP.

Command (single job, assigned core):

```
bash work/f05/tests/run.sh          # g++ -std=c++20 -O2 -Wall -Wextra -Werror
                                    # -fno-fast-math -ffp-contract=off
                                    # taskset -c 7
```

Result: **127 checks, 0 failures, exit 0.**

Negative control (proves the F1 check discriminates): a mutant copy of
`step_profile.hpp` with the end-event sync branch changed from `return false;`
to `return true;` was built against the same harness. It fails **exactly one**
check — `test 5(a) "sync fault did NOT map to the caller failure status
(got 0)"` — and nothing else. Mutant binary sha256
`8467cbd54f5e716816365d9e67181bb163a4918ef70c84927b9c5388f06af360`.

Cross-check: the patch's own `tests/test_step_profile.cpp` (28 checks) and
`tests/test_spec_telemetry.cpp` (107451 checks) both build and pass host-side
against the patched headers. That confirms my reading of the API.

**Not available on this host:** `libtsan.so.2.0.0` and `libasan.so.8.0.0` are
missing, so no sanitizer run was possible. The concurrency claim in F7 rests on
source reading plus harness test 9, not on a race detector.

Artifacts (all under `work/f05/`, absolute paths in the delivery section):

| file | sha256 |
|---|---|
| `tests/f05_interaction_test.cpp` | `32a300b3f9d6b7c9dd3f52506864b8d77be37573cb65e67f14752b7406c3f21a` |
| `tests/run.sh` | `cc11639761269864b016f0de78c2104521a52465c15821d24ecc4ab20622233a` |
| `PLAN.md` | `03d70403414f0f5501a9b0de0f34fe3c724ae6a1d45ebf63f58ce806f599eaa9` |
| `build/f05_interaction_test` | `62cf2a045be55f65b45f61ed62ccea1ab29022f32d2084f165c1dccde5eb55fb` |

---

## 2. Findings

### F1 — HIGH: a profiling fault becomes a serving fault and poisons the rank

`forward.cpp` `finish()`:

```cpp
if (prof) {
    const auto pst = step_profile::seal_step(
        step_scope, step_phase(), rows, uint32_t(plan.slots.size()), HM_ENGINE_OK,
        HM_ENGINE_E_HIP);
    if (pst != HM_ENGINE_OK) return pst;
}
```

`StepProfiler::finish_step` returns `false` on two paths:

* `!ev_.sync(ev_.ctx, events_[end_event_])` — the end-of-step
  `hipEventSynchronize` failed (device error, queue reset, event never
  recorded);
* `open_frames_ != 0 || suppress_depth_ > 0` — a stage frame or a capture
  guard was still open at seal time.

Either turns into `HM_ENGINE_E_HIP` out of `forward_execute`. In `engine.cpp`
that reaches

```cpp
st = execute_and_clear_images(e, plan, cb, ctx);
...
if (st != HM_ENGINE_OK) { e.fabric_fatal = true; ... }
```

so a diagnostics fault sets `fabric_fatal` and the rank stops serving
permanently. This is not a rare path: the whole point of `finish_step`'s sync is
to block the host on the step's GPU work, and `hipEventSynchronize` is exactly
the call that reports a wedged or reset queue.

The design is also internally inconsistent. Capacity exhaustion
(`step_overflow_`) deliberately returns `true` — the step succeeds and is
counted in `incomplete_steps`. Only the sync and open-frame paths fail the
step. There is no principled reason for a profiler to fail a step on one class
of its own malfunction and not another.

*Evidence:* harness test 5(a) and 5(b) both observe
`seal_step(...) == HM_ENGINE_E_HIP`; the mutant negative control flips exactly
5(a).* Severity is judged from `engine.cpp`'s `fabric_fatal` assignment, read
at source.*

**Fix (one line, no other edit):** return `HM_ENGINE_OK` from `finish()` and
publish a `profile_failed` counter instead; keep
`step_profile::finish_publication(step_prof(e), false)` on the engine side so
the sample is still discarded. A reviewer should require this before the patch
is enabled on any rank.

### F2 — HIGH (operational): either diagnostics flag can block engine start

Two independent startup-failure paths are introduced by optional measurement
flags:

* `HALOMESH_STEP_PROFILE=1` → `workspace_init` calls
  `e.prof->init(ops, ...)`, which pre-creates **`kMaxGpuEvents = 8192`
  `hipEvent_t` objects** before enabling. Any creation failure returns
  `HM_ENGINE_E_HIP` from `workspace_init` and the engine does not start. 8192
  events is a large, unmeasured driver resource commitment; the patch does not
  state it or bound it.
* `HALOMESH_SPEC_TELEMETRY=1` on rank 0 without `HALOMESH_SPEC_TELEMETRY_FD`
  → `spec_telem::parse_output_config` returns `false`
  (`if (enabled && rank0 && !present) return false;`) → `engine_load_config`
  returns `false`.

Both are fail-fast and consistent with the house "no silent fallback" rule, so
this is a risk to weigh rather than a rule violation. But the consequence is
that a measurement flag can take a rank out of service, and the 8192-event
pre-allocation is the kind of resource claim that should be measured on the
target before anyone sets the flag. *Source only; not executable here.*

### F3 — MEDIUM: `sampling_ms` and `verify_ms` both contain detokenization and the control-plane callback

`forward.cpp` wraps the token-emission loop in
`step_profile::StageScope emit_prof(..., Stage::Sampling, e.stream)` while it
is still inside `spec_telem::HostPhase verify_phase(..., Phase::Verify)`:

```cpp
step_profile::StageScope emit_prof(step_prof(e), step_profile::Stage::Sampling, e.stream);
...
for (uint32_t tok_id : emitted_tokens) { sink.emit(*s, run.slot_index, tok_id); ... }
```

`TokenSink::emit` (forward.cpp:2835) does, per token on rank 0:

```cpp
std::string text;
if (!eos && !engine.omit_text) tokenizer_text(engine,s,token,&text);
...
if (callback(context,&event)) status = HM_ENGINE_E_PROTOCOL;
```

That is a `std::string` construction plus a synchronous FFI callback into the
Rust control plane. So:

* `sampling_ms` = device sampling **+ detokenization + control-plane callback**;
* `verify_ms` = target layers + head + verify + rollback **+ detokenization +
  control-plane callback**.

Any cost model built from these numbers will attribute client-callback time to
sampling and to verification. The emitted telemetry line even labels the scope
`"timing_scope":"host_wall_no_added_sync"`, which invites exactly that reading.

There is a second, sharper version of the same problem on the GPU clock.
`Stage::Sampling`'s event pair brackets no enqueued work of its own, so its
`clock=gpu` interval is the **drain of the preceding verify kernels**, not
sampling cost. The profiler has no way to distinguish "this stage enqueued
work" from "this stage waited for prior work", and the `clock=gpu` and
`clock=host` lines are emitted with equal prominence.

**Recommendation:** either move the emit loop out of both scopes, or add an
explicit `Stage::Emit` / `Phase::Emit` and a `host_only=1` marker on stages
that enqueue nothing. Until then, do not use these fields for a stage cost
model.

### F4 — MEDIUM: the profiler publishes nothing for any step that does not reach `finish()`

Every `return st;` inside `forward_execute` leaves `StepScope` to its
destructor, which calls `abort_step()` → `invalidate_step()`. The sample is
dropped with no bucket increment. Spec telemetry, on the same early return,
does the opposite: `finalize_step_queued(e.step_counter, int(status), end_ns)`
increments `failed_steps`, and `build_step` marks every still-`pending` stream
`StreamOutcome::Failed` and increments `failed_streams`.

So the two systems disagree about what a failed step leaves behind, and the
profiler is the one that loses the record. The profiler's census is
survivorship-biased: the steps that would explain a stall, a rollback storm or
a failure leave no profile record at all, and only the monotonic
`unfinished_scopes` / `incomplete_steps` counters move.

*Evidence:* harness test 7 — `telemetry.failed_steps == 1`,
`telemetry.failed_streams == 1`, `profiler.bucket(...).host_steps == 0`,
`unfinished_scopes == 0`, `incomplete_steps == 0`.*

### F5 — MEDIUM: the frame/event budget is not statically bounded for the largest legal step

`kMaxFrames = 4096`, `kMaxGpuEvents = 8192`, `kMaxRows =
HM_STEP_PREFILL_RING_TOKENS = 8192`. A decode step is 61 layers × {attn, ffn} =
122 `target_stage` calls; a maximal two-part prefill is 244. At the 7–10 frames
per call the patch installs, that is ~1700–2440 frames (42–60 % of
`kMaxFrames`) and ~3400–4900 events (41–60 % of `kMaxGpuEvents`). Harness test
10 measures the replica at 1716 frames / 3434 events with no overflow.

But the count is not bounded by that. Per-row-group scopes inside
`do_attention_layer` (`for (uint32_t r0 = 0, cnt; r0 < rows; r0 += cnt)` with
`cnt` from `source.tile(r0, chunk)`, forward.cpp:397) and inside `do_ffn`
(`kDedupChunkRows = 64`, forward.cpp:1601) scale with `rows / chunk`, and the
patch does not bound `chunk`. I did not fully trace the attention chunk size,
so I am **not** claiming an overflow on the target workload — I am claiming the
patch does not establish that it cannot happen.

Exhaustion degrades safely, which is the important part and is verified:
`finish_step`'s `reject(false)` returns `true`, so the step still succeeds, the
sample is rejected rather than partially published, and `incomplete_steps` is
incremented. Harness test 10's second case pushes `kMaxFrames + 512` frames and
observes `seal_step(...) == HM_ENGINE_OK`, `incomplete_steps == 1`, and
`bucket(...).host_steps == 0`.

The risk is therefore silent coverage loss on exactly the 409,600-token prefill
case the program targets, not a correctness bug. The patch should either bound
the per-step scope count or emit a loud `budget_exhausted` signal that a
consumer must check.

### F6 — LOW/MEDIUM: accumulation and emission resolve the profiler differently

All accumulation goes through `step_prof(e)`:

```cpp
inline step_profile::StepProfiler *step_prof(Engine &e) noexcept {
    Engine &root = e.owner ? *e.owner : e;
    return root.prof && root.prof->enabled() ? root.prof.get() : nullptr;
}
```

but `maybe_emit_step_profile(e)` and `emit_step_profile_lines(e, ...)` in
`engine.cpp` read `e.prof` directly, with no owner resolution. Today only the
root engine calls them (`forward_step` and the worker loop), so this is latent,
not live. If a lane engine ever calls them, frames accumulate into the root
profiler and are never emitted. One-line fix: use `step_prof(e)` in both.

### F7 — LOW: the shared profiler has non-atomic members; no live writer today

`engine.cpp:703` sets `b.owner = &e`, so `step_prof(lane)` resolves both prefill
lanes to the **same** root `StepProfiler`. Its plain (non-atomic) members
include `suppress_depth_`, `capture_route_api_dispatch_`,
`capture_shared_api_dispatch_`, `active_`, `start_ns_`, `end_ns_`,
`start_event_`, `end_event_`, `root_stream_`, `pending_valid_`,
`pending_delta_`, `pending_key_`, `pending_gen_`.

I traced whether a concurrent writer exists and it does not, in the current call
graph. `dual_prefill` (forward.cpp:2088) calls
`target_stage(lane, batches[index], yoco, prefetch, -1, layer, ffn)` with
`shape = -1`, `long_graph = false` and `mr_ffn = nullptr`. In `target_stage`
that makes `stage_shape = -1`, `stage_mr_ffn = false`, and takes the
`if (stage_shape < 0 && !stage_mr_ffn) st = launch(nullptr);` branch — so
neither lane reaches any of the three capture sites
(`forward.cpp:1831`, `:2038`, `:2250`). `CaptureSuppressGuard` is never
constructed concurrently, so `suppress_depth_` and the two capture counters
have no concurrent writer. Every concurrent access in that path is to an
atomic or to a per-thread frame slot.

*Evidence:* harness test 9 — two threads, one shared profiler, `LaneScope`
each, 400 frames and 800 event records per lane, `frame_overflows == 0`,
`gpu_pool_overflows == 0`, `stack_overflows == 0`, no lost step. No sanitizer
run was possible (see §1).*

This is a hazard, not a defect: if a capture site is ever added to the lane
path, a lost `++suppress_depth_` would let a `StageScope` issue
`hipEventRecord` on a capturing stream. The event-record would be captured into
the graph and re-recorded on every replay, corrupting the event pool and the
GPU attribution. A comment on `suppress_depth_` saying "single-threaded by
construction; do not add a capture site to a lane path" would cost one line.

### F8 — LOW: teardown ordering on the `!drained` path

`hm_engine_destroy`:

```cpp
const bool drained = workspace_free(e);
e.spec_telemetry.emit_drain_queued(e.step_counter, drained);
e.spec_telemetry.stop_output();
if (!drained) { ... return false; }
```

A still-running prefill worker keeps calling `finalize_step_queued` /
`maybe_emit_periodic_queued` after `stop_output()`. I checked the consequences
and they are bounded: `OutputSink::stop()` sets `active = false` and
`fd = -1`, and `submit()` checks `active` before touching the descriptor, so
there is no closed-fd send and no descriptor-reuse hazard;
`publish_diag` computes `s.final = final_flag || final_published`, so the final
flag is not lost. The residual effects are (a) `frames_dropped` in the final
snapshot can grow after the drain record was already emitted, so the drain
record and the final snapshot can disagree, and (b) on that same fatal path
`e.prof` is never reset, because the reset lives after the early returns in
`workspace_free`, so its 8192 `hipEvent_t` objects leak.

### F9 — LOW, for the telemetry owner: EOS-terminated all-accepted streams classify as `Truncated`

In `verify_sharded_unfiltered_batch` an accepted draft that is EOS does
`++out.accepted_drafts` and then `break`, without setting `rejected`. The
result can be `sr.count == k` rather than `k + 1`, so
`observe_verify_decision` falls through to `StreamOutcome::Truncated` with
`stop = Eos` instead of `AllAccepted`. The composition is safe — it never
claims `AllAccepted` for a truncated emission (harness test 11, last case) —
but the classification is arguably wrong. Flagged for the standalone telemetry
reviewer.

---

## 3. Checked and found correct

These are the claims I set out to break and could not. They are stated so a
later reviewer does not re-derive them.

**Both step shapes seal.** `return finish();` appears at `forward.cpp:3577`
(speculative branch) and `:3673` (plain branch). No step shape is silently
dropped for lack of a seal.

**`StepScope` is created after the cheap guards.** It is constructed after
`rows > kMaxRows`, `valid_spec_batch`, and the draft-consistency loop, so those
early returns never create an unbalanced step.

**No begin/finalize imbalance.** The `if (e.fabric_fatal) return
HM_ENGINE_E_RDMA;` at the top of `forward_step` runs *before*
`e.spec_telemetry.begin_step()`, so no step is opened that cannot be closed.

**Streams balance.** `add_stream` skips `sm.kind != 0` and `complete_stream` is
gated on `!prefill` (`prefill = plan.slots[run.slot_index].kind == 1`), so the
same predicate gates both ends. `note_cancel` is called before `seq_reset`, and
`complete_stream` matches on `(slot, alloc_gen)` so a recycled slot cannot
complete a stale stream.

**Publication is correct on every path.** `finish_publication(step_prof(e), …)`
is called on both the success and the failure branch of `forward_step` and in
the worker loop; `seal` leaves the sample pending, `publish_pending` checks the
generation, and `begin_step` / `shutdown` / `discard_pending` clear it. Harness
test 4 confirms: sealed-then-published lands in the bucket, sealed-then-
discarded does not, and an aborted step publishes nothing.

**No GPU event can be recorded on a capturing stream.** All three capture sites
are wrapped by `CaptureSuppressGuard`, and `StageScope` skips event recording
while `suppress_depth_ > 0` (it still records the host frame and counts
`pending_suppressed_`). Harness test 3 counts exactly 4 event records for one
unsuppressed frame, two suppressed frames, and the step pair, and confirms the
suppressed dispatch counters land in `GraphProperties` and are re-credited on
replay. An unobservable graph is counted as `fusion_unobservable` and credited
no dispatches.

**Disabled path touches nothing.** Harness test 1: with a null profiler, 0
clock reads, 0 event creates/records/syncs/elapseds; with a constructed but
uninitialised profiler, the same; with telemetry configured `false`, 0 reads of
its clock across `HostPhase`, `begin_step`, `begin_plan`, `finalize_step_queued`,
`maybe_emit_periodic_queued`, `emit_drain_queued` and `stop_output`.

**Disabled path cost.** Measured: 1712 scope constructions (the replica of a
maximal 244-call step) cost ~3.1 µs, i.e. **~1.8 ns per scope site**, on core 7
of this host with `g++ 16.2.1 -O2`. That is a pointer check plus a few loads
and no allocation, consistent with the header's claim. This is a
scope-construction microbenchmark, not an end-to-end step, and the loop-only
baseline in the harness was optimised away, so I quote only the absolute
figure. It is not the kind of number that changes a tok/s result, but it is
also not zero, and it is paid on every layer of every step.

**Deterministic math.** Harness test 2 checks the exclusive/union/gap/overlap
decomposition against hand-computed values on a scripted clock: a root frame
`[0,100]` with children `[10,60]` and `[60,100]` plus a sibling `[100,150]`
yields `draft=10`, `moe_route=50`, `moe_routed=40`, `sampling=50`, `wall=150`,
`overlap=0`, `gap=0`. A deliberately overlapping root pair yields `overlap>0`,
so the term is live and not silently zero. The reverse-index loop in
`finish_step` processes children before parents, which is the correct order for
accumulating `host_child`.

**Verifier math.** Harness test 11: for all four synthetic cases
(all-accepted, rejected, truncated, truncated-at-k) the explicit-`decision` path
and the token-comparison path agree on `outcome`, `accepted` and `reached`.
A truncated emission is never classified `AllAccepted`.

**One-enabled cases.** Harness test 8: profile-only keeps the step and reads
the telemetry clock zero times; telemetry-only keeps the plain stream and
records zero step-profile events and zero step-profile clock reads.

**Capacity exhaustion never fails a step.** Harness test 5(c) and 10(b).

---

## 4. What I did not verify

* No GPU, no HIP: every GPU-clock claim (F3's drain attribution, F1's sync
  failure mode, F2's 8192-event cost) is source reasoning plus a fake-event
  harness. Level L1/L2, not L4.
* `forward.cpp` / `engine.cpp` were not compiled. The scope nesting is
  replicated from the diff, not executed.
* The exact attention row-group `chunk` was not fully traced, so F5's overflow
  question is open.
* No sanitizer run (libtsan / libasan absent).
* `spec_telemetry.hpp`'s internal field semantics (`draft_ms` already includes
  `draft_gen_ms`; `phase_ns(Draft)` is derived by subtraction) belong to the
  standalone telemetry reviewer. I note only that a reader summing
  `draft_ms + draft_gen_ms` double-counts.
* No hardware protocol was run. A future isolated test on a spare rank: enable
  `HALOMESH_STEP_PROFILE=1` with a deliberately failing event op and observe
  whether the step status degrades and whether `fabric_fatal` is set.

## 5. Limitations of this review

Read-only, one reviewer, no self-approval. The negative control covers F1 only;
F2–F9 rest on source reading plus the harness checks cited inline. I did not
read any archive, sibling worktree, private log, credential, dot-config, trace,
model weight, chat data, real prompt or user file, and no outside process,
socket, GPU, target, approval or agent was used.