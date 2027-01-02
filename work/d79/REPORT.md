# D79 blind review: d01_drop_consumer_fence.patch vs reference-v8

Verdict: **sound for the default S=8 equal-lane eager/graph/CP/overlap paths, but not sufficient as stated.**
Patch is a net simplicity win; it closes a real dist-index H2D scratch race, but it (a) regresses the
2-slot spec hold case that old per-slot events caught, (b) leaves the dual-exit -> single `shrink_clear`
host race (S=2, or S=8 unequal lane turn counts; old code also has it), (c) drains the explicit dspine2
Pass-1 overlap, and (d) breaks `test_runtime.cpp` compile (`e.consumed` removed) and leaves
`last_acquired_slot` dead. Timing is kept separate below.

Patch sha256 `bc191b17...fc593d`; source checksums in *Checksums*. Oracle: `oracle.py`, transcript
`oracle_results.txt` (29 lines, all cases bounded <= 1710 states).

## What the patch changes (line refs in `patched/`)
- `collectives.cpp:54-58` no retire in `gather_bytes`; `111-117` `fence_stream` (full `hipStreamSynchronize`);
  `162-165` no retire in `acquire`; `192` `record_consumed` no-op; `602,630,673,689` fences at
  index/engram_wkv/allgather_equal/broadcast_words; `673` is `allgather_equal_bytes`, `689` broadcast;
  `broadcast_bf16` kept its stream sync.
- `forward.cpp:2022-2028` dual entry now syncs A and B host-side instead of `retire_all_consumed`.
- `engine.cpp:552-557/724-727/1278-1280` drops consumed/slot events; `runtime_internal.hpp:1292`
  leaves `last_acquired_slot` written at `collectives.cpp:153,176` and never read.

Invariant the patch relies on: *each post's producer fence on the posting stream drains the previous
consumer; and `acquire_ex` shrink_clear is harmless*. Both halves have holes below.

## Findings (ordered)

### 1. Regression — spec multi-slot hold with S=2 reuses slot before any post-ctx fence
`dspine2.cpp:1590-1653`: entry reduction (slot0, out 8 cells) `finish` fsyncs; `silu` reads out0;
ctx reduction (slot1) `finish` fsyncs; `entry_finish` reads out0+out1 enqueued **after** ctx fsync;
`record_consumed(entry_slot)` follows `entry_finish`; next stage `linear_bf16_to_f16`/reduction acquires
slot0 (S=2) **before** any new producer fence. Patch `acquire` does host `shrink_clear` out tail
`[4,8)` (acquire_ex lines 3736-3741) while `entry_finish` is still queued; GPU later reads
`(17,18,19,20,0,0,0,0)` instead of `17..24`. Old code's `slot_consumed[0]` event (gen > retired)
was waited by `retire_next_slot` before acquire; oracle: `spec-hold S2 patch FAIL / ref PASS`,
S8 both PASS. Engine default is 8 (`HM_RDMA_RING_DEPTH`, transport header 66) and test_runtime
uses `fabric_slots=2` (`tests/test_runtime.cpp:4678,4729`), CP requires >=2 (`cp_graph.cpp:161`).
Fix: keep a consumer event for in-flight mapped direct results, or require S>=3 in that path
(and document 8 default); do not drop `record_consumed(entry_slot/ctx_slot)`.

### 2. Dual exit -> first single `shrink_clear` host race (remaining, also in ref)
`forward.cpp:2050-2061`: end dual records `done` on B, A waits it, `record_consumed` is now no-op;
next single stage `acquire` -> `acquire_ex` shrink_clear on host runs **before** the single stream's
producer fence, and A's GPU wait on B has not executed yet. If the previous user of next seq slot is a
lane whose last post copy_out is still queued (S=2 `dual-exit S2 patch FAIL`, got `(321..324,0..)`;
or S=8 unequal turns where B stops posting early, post n-S = last B post: `dual-unequal S8 patch FAIL`
got `(561..564,0..)`), host zeros out tail while GPU copy_out pending. Equal alternating S8 passes
because lane of n-S also has later post n-2 whose prod precedes final worker done (oracle
`dual-exit S8 PASS 1634 states`; `dual-unequal S8 ref FAIL` too, so shared preexisting hole).
Patch comment `collectives.cpp:162-164` "no GPU read ... in flight when transport writes" misses
acquire-time memset before fence. Fix: after dual `hipStreamWaitEvent(a,done)` also host
`hipStreamSynchronize(a)` (or b) before returning, or keep pipe `reads` consumed signals alive for
the last S slots; or gate `shrink_clear` behind fence (move clear into run/posting).

### 3. Positive: index-chunk host scratch race fixed by `fence_stream`
`forward.cpp:786-845`: each chunk validates peers into host `dist_idx_buf`, enqueues H2D from
`peers[p].tokens`; next chunk validate rewrites scratch. Old retire only waited slot event (often
retired) -> `index-chunks S8 ref FAIL` (h2d0 read gen6 `97..100` for gen1); patch `fence_stream`
at `collectives.cpp:602` drains H2D -> `PASS 42 states`. Keep this fence (or fence only the
dist_idx H2D).

### 4. Timing (separate from correctness): Pass-1 overlap regression
`dspine2.cpp:1765-1791`: after `sync_producer` (D2H done) it enqueues `tail_hoist` GEMMs (35.4 MB
comment) then calls `dspine2_allgather_topk(..., already_synced=true)` -> `allgather_equal_bytes`
-> new `fence_stream` `collectives.cpp:673` full stream sync drains those GEMMs before CPU RDMA/merge,
destroying the stated overlap. Old `retire_next_slot` saw gen retired by sync_producer, no wait.
Also 2 spine hops/step + 1 broadcast_words/step get empty/extra `hipStreamSynchronize` API calls;
dual entry 2 syncs/step (usually already drained by prior readback). Saved: 23 `record_consumed`
sites (~80 events/step for 40L+2 stages; system-scope fence per event, AMD doc below). Net unknown
without telemetry; draft Pass-1 likely negative, eager prefill positive. Fix: `fence_stream` only if
a slot/H2D actually needs it, or pass `already_synced` into equal/index helper; do not sync in
`allgather_equal_bytes` for the overlap call.

### 5. Build/test break + dead field
`runtime_internal.hpp:1291` removes `Engine::consumed`; `tests/test_runtime.cpp:4535` sets
`e.consumed=consumed` (`ReductionOracle`), destructor destroys it. `g++ -std=c++20 -fsyntax-only`
with patched files: `error: 'struct hmrt::Engine' has no member named 'consumed'` at 4535 (same
flags with ref headers: 0 errors mentioning consumed). Fix test or keep field; also `last_acquired_slot`
now write-only (`collectives.cpp:153,176`, engine init) -> delete under minimalism.

### 6. Minor error-state: fence failures skip `fabric_fatal`
`collectives.cpp:602-606` old `gather_bytes` failure set `root.fabric_fatal=true`; new `fence_stream`
early return at 603 does not (same 630/673/689). A device/stream error thus returns but leaves
`fabric_fatal` false until next check; set fatal on sync failure (consistent with other failure paths).

## Oracle coverage (portable stdlib Python, `taskset -c 13 python3 oracle.py all 150000`)
Model: host + worker + two FIFO GPU streams; cells label=gen*16+i+1; per-pool dirty lengths;
acquire shrink zeros tails; sig/wait flags; pipe prod/done/cons; ref mode adds slot ev + retired gen.
Bounded DFS over all executable component steps with visited dedup; budget 150k (max used 1710).

| scenario | patch | ref | note |
|---|---|---|---|
| eager 18 stages S8/S2 shrink alternating | PASS 215 | PASS 445 | shuffle_clear safe: prior finish drains |
| spec entry+ctx hold S8 | PASS 148 | PASS 308 | fence #2 drains before slot0 reuse |
| spec entry+ctx hold S2 | **FAIL 18** | PASS 299 | finding 1 tail zero in entry_finish |
| dual exit equal S8 | PASS 1634 | PASS 1710 | parity protects n-2 lane post |
| dual exit S2 / unequal S8 | **FAIL 221/542** | FAIL 270/596 | finding 2 shared |
| HIP graph replay S8/S2 | PASS 239 | — | finish fence per stage |
| CP graph ready/acquire/done S8/S2 | PASS 377 | — | ready(i+1) after copy_out(i); >=2 safe; fault test_runtime cp_progress |
| posted overlap 2 producers S8/S2 | PASS 240 | — | GEMM enq before drain; ev after tx copy; result copy after job done |
| raw gather columns S8/S2 | PASS 80 | PASS 159 | stream order protects gbuf |
| index chunks H2D S8 | PASS 42 | **FAIL 31** | finding 3 patch fixes |
| dual error fail job3 + both fence + assert fatal/dev_err | PASS 721 | — | done=SIGNAL_ERROR poisons wait_flag, drain_pipe Idle, no hang |

Command: `cd work/d79 && taskset -c 13 python3 oracle.py all 150000` (transcript oracle_results.txt).
Oracle assumptions: memop ordered with kernels on same stream; host `shrink_clear` atomic; equal
payload model 8/4 cells. It over-approximates GPU lag; it does not model transport credit reuse
(analyzed in rdma_fabric acquire round + `ring_slot_reusable`; same ring order). CP fault loop covered
by reference `tests/test_runtime.cpp:4610-4690` (85 ops, fault each).

## Public primary source
ROCm HIP event management (
`https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/event_management.html`,
fetched 2026-12-30): `hipEventRecord` doc + `hipEventDisableSystemFence` text: timing-disabled events
still take acquire/release system fence unless DisableSystemFence — matches patch comment at
`collectives.cpp:187-191`; cost is system fence per recorded collective, while `fence_stream` trades
that for full stream drain. Limitations: docs describe API, not gfx1151 marker cost; need L4 timing.

## Exactness / validation
No arithmetic changed; only slot lifetime. `record_consumed` no-op keeps semantics only where every
reuse is preceded by a fence after consumer (verified cases above). Exactness unaffected when safe.
Future isolated hardware: 3-rank gfx1151, run test_pipe_transfers/test_cp_progress + add S=2 spec
entry/ctx/entry_finish probe + equal/unequal dual exit probe with delayed B spin kernel reading out
tail sentinel; measure Pass-1 dspine2 draft step wall (overlap on/off) + prefill TTFT; keep four-dim.

## Retention / fallback
Keep: dist-index fence_stream; entry syncs; remove events on eager/CP paths. Restore one event for
mapped direct consumers held across another reduction (spec S2); fix dual exit host sync before next
single acquire (or shrink clear at post); avoid sync in allgather_equal's already_synced path;
keep `consumed`/fix test or patch tests; drop `last_acquired_slot`. Fallback: retain old events only
for dspine2 hold + pipe-exit, save 90% rest.

## Checksums / artifacts (relative to work/d79)
- patch bc191b175778effb6f7ea7da7d9ec8fd614b796390a66ad066c5ed0767fc593d
- ref collectives db5700ca38c1e8fe116a91acafdd25becccc9a254ee1882e1dfca899abeda356
- ref runtime_internal aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c
- ref engine eb9c89ef5e40ffde99cbb50b4823812b1f2629c07af6baf882927bf2a618c5b8
- ref forward 49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718
- patched collectives 879a249f0123b94671da1514f4ad25372b4485709547081c640556ba722bf84a
- patched runtime_internal edb3790725c69e05864930adbb30dee5f919c8380eddc6d43aafca997f4b5fbc
- patched engine c2aef4532d2fc7741db9f53ce22187e8585b50d4749c39d7cf4312b8a292d4e5
- patched forward a38adab63894d93fb2bdd38bd45a0612bf53c54457616b4bd9a1572fd22ff56f
- PLAN.md, oracle.py, oracle_results.txt, compilecheck.log, patched/{collectives.cpp,runtime_internal.hpp,engine.cpp,forward.cpp}
- no hardware/inference/RDMA/network/deploy; compile was `-fsyntax-only`; scratch only work/d79.
