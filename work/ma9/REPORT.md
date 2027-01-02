# ma9 — minimal repair of the y15 greedy DSpine2 tail gather

**Outcome: the two host compile failures are fixed and the producer→consumer dependency is
restored as an explicit, stream-honest barrier with the original `HM_ENGINE_E_HIP` status.
561 host checks pass on the repaired tree; the same harness fails on the unrepaired candidate
(21 ordering violations, 812 wrong score bits, 42 wrong drafts). Nothing was committed, no HIP
or accelerated run happened, no input was modified. Evidence level L3 (host prototype) for
behaviour; no speed claim of any kind.**

Inputs: `cycle/pinned/y15` (base, candidate, patch, manifest), `compare-v1/a123`,
`compare-v1/d134`, V = `../reference-v8/kernels`. `diff -rq` shows `pinned/y15/base` is
byte-identical to V, so the "original" used for the status and ordering comparison below is the
v8 kernels themselves. Sole output: `work/ma9`.

## 1. Decision

Both blind reviews block y15. The defect I repair is the one that makes a draft wrong rather
than merely unbuildable: the greedy tail redirected the sharded score kernel's output into the
coherent pinned slab and then read that slab on the host with **no producer wait at all**
(`dspine2.cpp:2017-2049` in the candidate; stock waited inside
`F32HostReduction::finish` → `sync_producer`, `collectives.cpp:540`). The candidate therefore
packed, gathered and decided from whatever the slab happened to hold — zeros after the compact
memset, or the previous step's reconstructed vector on the non-compact path. Rank 0 then wrote
its reconstruction back over that same slab, so a late kernel write could also corrupt the
decision.

Repair = one explicit producer barrier per tail step, on every rank, immediately before the
first read or overwrite of producer memory, waiting on **the stream the kernel actually ran on**.
It is the only semantic change; everything else in the patch is the two compile unblockers plus
two declarations.

## 2. The patch

`work/ma9/repair.patch` (candidate → repaired, `-p1`, 5001 bytes,
sha256 `a054c2694e1f135214a7674dfdff77cbd16130ee2477cb7d2d40b023a575bc3e`), five files:

| file | change |
|---|---|
| `runtime/src/runtime_internal.hpp` | include the tail header at **global** scope (close/reopen `hmrt`), plus declarations for `sync_producer_stream` and `ops::current_stream` |
| `runtime/src/dspine2.cpp` | move `const uint32_t ran_mask = active_mask;` above the scoring block |
| `runtime/src/collectives.cpp` | new `sync_producer_stream(Engine&, void *stream, unsigned count)` |
| `runtime/src/runtime_ops.hip` | new `void *current_stream() { return g_stream; }` |
| `runtime/src/dspine2_greedy_tail_engine.hpp` | the barrier itself, and a sized (never empty) scratch |

Compile failure 1 was a scope bug, not a missing include: `runtime_internal.hpp:1276` included
`dspine2_greedy_tail.hpp` from inside `namespace hmrt` while that header opens `hmrt` itself, so
every type landed in `hmrt::hmrt` and `Engine::dspine2_greedy_head` (line 1408) did not name a
type. Including it at global scope keeps both inclusion sites (here and
`dspine2_greedy_tail_engine.hpp`) on the same scope, so the type is declared exactly once and
in one namespace. Compile failure 2 is `ran_mask` used at `dspine2.cpp:2044` before its
declaration at 2053; the snapshot moves to the top of the step, which is semantics-preserving
because nothing between the two points writes `active_mask`.

The barrier is deliberately placed **after** the count/offset/capacity planning and **before**
the pack, so the host-side planning scan (pure replicated state: ids, `target_k`, agreed shard
bounds) overlaps the in-flight kernel, and a rejected call neither waits nor reads.

## 3. Why the barrier is on the producer stream and not on `e.stream`

`sync_producer`'s fast path queues `signal_seq` on `e.stream` and spins on the flag
(`collectives.cpp:138-166`). That is only a valid producer edge when the producer ran on
`e.stream`. `ops::set_ctx` binds the device glue's stream from a thread-local
(`runtime_ops.hip:4583,4598`), and `forward.cpp:2034` binds a **lane** stream, so
"producer stream == `e.stream`" is a convention, not a type-level guarantee — today
`dspine2_draft_batch` re-binds `e.stream` at entry (`dspine2.cpp:1524`), which is exactly why
the bug was invisible. The repair reads `ops::current_stream()` and branches:

* producer on `e.stream` → the stock `sync_producer` (gpu-spin flag, slot retirement, unchanged
  price);
* producer on any other stream → `hipStreamSynchronize` on **that** stream;
* no bound stream → `false`, i.e. `HM_ENGINE_E_HIP`, never a silent read.

A failed wait returns `HM_ENGINE_E_HIP` — the status stock returns from the same failure
(`collectives.cpp:540`) — and nothing is packed, gathered or decided.

## 4. Evidence

```
cd work/ma9 && bash run.sh          # takes flock -x .../limits/8 and taskset -c 8 itself
```

Stages, all inside one exclusive lock, one core, one job, `ulimit -c 0 -f 16384`,
`ulimit -v 665600` for the test binary:

1. **Pins.** `manifest.sha256` `36720ebf…` and `candidate.patch` `72cb1990…` verify; all 255
   entries OK; file inventory matches.
2. **Patch replay.** `repair.patch` applied to a fresh copy of the candidate reproduces the
   repaired tree byte for byte.
3. **Host syntax gate** (declaration-only accelerator stand-ins; not a HIP build):
   base `dspine2.cpp` and `collectives.cpp` OK; candidate fails with
   `runtime_internal.hpp:1408: 'Dspine2GreedyHeadView' does not name a type`; candidate with
   compile fix 1 only fails with `dspine2.cpp:2044: 'ran_mask' was not declared in this scope`;
   repaired `dspine2.cpp` and `collectives.cpp` OK under `-Wall -Wextra -Werror`.
4. **Real-caller host tests, repaired tree:** `checks=561 failures=0`.
5. **Negative control, same harness against the pinned candidate:**
   `violations=21 bad_bits=812 bad_tokens=42`, exit 1 — required, and it is why the harness is
   worth anything.
6. **Per-control candidate checks:** the same harness built against the candidate also fails
   `zero`, `status`, `cancel` and `streams` (all four exit non-zero), so each repaired-path
   control discriminates, not just the ordering fault.
7. **Sampled differential:** the candidate binary produces the same sampled draft as the
   repaired one (`98784`), so the repair does not move the sampled path.

What "real caller" means here, stated plainly: the repaired `dspine2_greedy_tail.hpp` and
`dspine2_greedy_tail_engine.hpp` are compiled from the repaired tree, and
`sync_producer_stream`, `dspine2_greedy_gather_bytes`, `map_t_at`, `retire_next_slot`,
`F32HostReduction::begin/finish`, `dspine2_select_token`, `dspine2_agree_error_and_payload`,
`dspine2_update_greedy_active`, `dspine2_mix64`, `ops::set_ctx` and `ops::current_stream` are
extracted verbatim (brace-matched, hashed into `out/gen/extract.sha256`) and compiled unchanged.
The surrounding engine, device and fabric are mocks, and the per-step driver mirrors
`dspine2.cpp:2006-2116`. The real translation unit is gated for compilation only — it is not
executed, because that needs HIP.

## 5. Controls

| control | what it pins | repaired | candidate (same harness) |
|---|---|---|---|
| ordering fault | a deferred producer must never reach the transport or the decision | violations 0, bad bits 0, bad drafts 0 | violations 21, bad bits 812, bad drafts 42 |
| every depth | depths j = 1..7, three ranks, real decision + real agreement | 0 mismatches | 42 wrong drafts |
| streams differ | producer bound to a non-engine stream | 3 `hipStreamSynchronize`, 0 engine-stream barriers, bits equal | 0 waits, violations, 116 bad bits |
| stream honesty | waiting on the wrong stream must leave the producer in flight | asserted (mock property, holds on both builds) | same |
| status propagation | injected producer-wait failure | stock `finish` = 2, repaired = 2, both `HM_ENGINE_E_HIP`; 0 gathers issued | returns 4 (`E_RDMA`) and issues a gather |
| cancellation | abort flag, then transport refusal | `E_HIP` then `E_RDMA`, no draft committed, no gather on abort | abort returns `E_RDMA` and issues a gather |
| rejected calls | invalid shape, ineligible view | no wait, no producer-memory read, device still idle | same — both reject before touching memory |
| zero-total gather | every id in a shard gap | all ranks OK, owner reconstructs, 0 bad bits | fails: empty scratch is a null destination, owner = 0 |
| single stream | disconnected rank | stock dense path, 0 gathers, 1 barrier, bits equal | same |
| sampled | greedy = false | no gather, wire 76 bytes; draft identical to the candidate build | identical draft |
| shape sweep | bs 1/2/7/16 × k 16/64/1024 × depth 1..7 | 84 cases, 110 400 active positions, 0 mismatching bits | not run — the patch does not touch those helpers |

The ordering-fault detector is not a token comparison: the mock transport counts a violation
whenever it is handed a slice while a producer write is still queued on that rank. That is the
exact invariant the repair establishes, and it fires on 21 of 21 rank-steps in the candidate.

## 6. Synchronization price

Per tail step, per rank: **one** host-blocking producer wait. Stock's greedy tail already paid
exactly one (`F32HostReduction::finish` → `sync_producer`), so relative to the stock baseline
the repair adds **zero** waits; relative to the broken candidate it adds the one wait that makes
the step correct. The wait is the same primitive and the same argument (`bs * k_cand`) as stock,
so on the same-stream path the gpu-spin fast path and slot retirement are unchanged.

The only new work is one thread-local read (`ops::current_stream()`) and one pointer compare.
The planning scan now runs before the barrier, so it overlaps the kernel instead of following
it; that is the whole of the "price mitigation" and it is worth a few tens of microseconds per
step at bs = 16, not a claim about device time.

Conditional form only, no measurement: for exposed fraction f, phase speed s and added
normalised overhead h at fixed overlap, total ratio is `1/(1-f+f/s+h)`. This repair does not
change f or s; it sets h to the stock value. No elapsed time, no tok/s, no TTFT, no prefill
number is claimed or derivable from anything here.

## 7. Graph and capture risk

`sync_producer_stream` is a host-blocking wait, which is illegal during stream capture. That is
not new in this region: the stock path in the same place already blocks
(`F32HostReduction::finish` → `sync_producer`), and capture in this tree covers `embed_rows` plus
`target_stage` (`forward.cpp:2168-2178`), while the draft tail is reached from
`run_drafts_budgeted` (`spec.cpp:1431`) outside it. So the tail is not capture-safe today and
this repair does not make it less safe. If a future change captures the tail, the failure is
loud rather than silent: the gpu-spin branch spins for its 20 ms deadline, then falls through to
`hipStreamSynchronize`, which fails under capture and returns `HM_ENGINE_E_HIP`. A capture guard
that fails fast would be the honest addition if that day comes; adding one now would be dead
code.

## 8. Exposed work that remains removable

* **The pack pass.** The kernel could write its owned scores already packed (the plan is a pure
  function of replicated state, so every rank can compute its own offset), which would delete
  the host pack scan and the sender-side scratch entirely.
* **The peer receive.** Peers receive the full vector and never read it. A gather-to-root
  primitive would cut their wire to what the owner needs (a123 measured 4·(A − rank-0 count)
  bytes versus 8A + 16Z for the allgather shape).
* **The head vote.** 20 bytes once per engine could ride in an existing per-engine exchange;
  `Dspine2GreedyVote::status` is always OK and is dead weight.
* **The reconstruct pass** could be fused with the owner's selection by walking the plan once.
* **The scratch.** It is still thread-local; engine-owned storage would let it be scrubbed with
  the host stage instead of surviving teardown.

## 9. Remaining blockers — deliberately not in this patch

Each needs a decision the coordinator owns, or a device to verify.

1. **Protocol has no version discriminator.** `StepAgree` grows 68 → 72 bytes (payload 72 → 76)
   and the new head vote adds 20 bytes; `engine.cpp:1223-1248,1422-1438` has no new
   discriminator, so mixed binaries can agree at startup and then wait for incompatible lengths
   at `rdma_fabric.cpp:2029-2040,4297-4335`. Needs a version bump before admission plus a
   homogeneous rollback to base.
2. **Scratch is not scrubbed.** The repair sizes it (16 384 floats per participating thread) so
   it is never null and never read past `size()`, but it is still thread-local and still evades
   `engine.cpp:299-329,597-608` at teardown. Engine-owned, scrubbed storage is the fix.
3. **Capability cache compares the wrong thing.** `dspine2_greedy_tail_engine.hpp:55-57,98-100`
   compares the cached aggregate against the local vote, so stable votes [1,1,0] make the next
   call return [E_PROTOCOL, E_PROTOCOL, OK]. Cache local and aggregate separately, or reject a
   mixed configuration uniformly.
4. **The digest omits ordered ids and active positions** (`dspine2_greedy_tail.hpp:192-206`).
   Reversing [43104,43105] with scores [9,1] yields an identical digest and flips the winner.
5. **`dspine2_step_scores_pin` is `hipHostMallocCoherent` without `Mapped`** (`dspine2.cpp:930`)
   and the kernel now writes it; existing RDMA slots use `Coherent|Mapped`
   (`engine.cpp:838,1254`, `forward.cpp:234`). Cannot be checked without a device.
6. **`pending_draft_count` advances before the agreement validates** (`dspine2.cpp:2080-2115`).
   Pre-existing in base and unchanged here; an aborted step can leave the count advanced.
7. **A transport that returns OK without delivering is undetectable** by the tail; there is no
   wire checksum. The count/leftover checks catch shape drift, not a silent non-delivery.
8. **Post-launch rejections leave the producer in flight.** Because the barrier sits after the
   capacity check, an `E_CAPACITY`/`E_PROTOCOL` return can leave a kernel writing the slab. No
   consumer reads it before the next barrier, and stock has the same exposure on its own
   post-launch error paths; noted so the ordering choice is explicit rather than accidental.

## 10. Evidence level and limits

* **L3** (host prototype) for: the barrier exists, is on the producer stream, fires before any
  producer-memory access, propagates `HM_ENGINE_E_HIP`, and leaves every other observable
  unchanged (561 checks, 0 failures; negative control fails as required).
* **L1/L2 only** for anything about cost. No device, no fabric, no model, no weights, no HIP
  build, no elapsed-time claim, no tok/s, no TTFT, no prefill, no parity against a real target
  model. The mock device models "writes land when the right stream is waited on"; it is a
  deterministic model of the hazard, not a reproduced GPU race.
* Three rank threads run on one core; the mock rendezvous is bounded at 2 s, so an early return
  surfaces as `E_RDMA` instead of a hang.
* The depth sweep runs j = 1..7 as a forward sequence with the active mask carried across
  depths, but each depth gets fresh engines and a freshly poisoned score slab, so it does not
  exercise one engine across a whole eight-deep step.
* The greedy path's correctness was already established by a123 and d134 for the packed math;
  this work does not re-derive it beyond the shape sweep above.

## 11. Handback

[Local workflow details omitted.]
review under `review policy` (two independent reviewers, same pinned revision, no
self-approval). The repaired pin is y15 + `work/ma9/repair.patch`; items 1-5 above must be
disposed of before any admission decision, and item 5 needs a device. Fallback remains a
homogeneous revert to pinned y15 base, which is the stock dense path and already bit-exact.
Nothing here is approved, merged or deployable.

## 12. Artifacts

* `work/ma9/repair.patch` — the incremental patch (sha256 `a054c269…bc3e`)
* `work/ma9/make_repair.py` — regenerates the repaired tree and the patch from the pin
* `work/ma9/harness/{extract.py,env.hpp,engine.hpp,tests.cpp}` — the real-caller harness
* `work/ma9/run.sh` — the reproducible command (pins, replay, syntax gate, tests, negative
  control, checksums, cleanup)
* `work/ma9/out/` — evidence: `tests_repaired.out`, `tests_candidate*.out`,
  `gen/` and `gen_cand/` (the verbatim extracted sources, hashed in `extract.sha256`),
  `SHA256SUMS`, `source.sha256`
* `work/ma9/PLAN.md` — the plan written before implementation