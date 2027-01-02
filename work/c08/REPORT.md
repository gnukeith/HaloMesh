# C08 | Direct distributed index frame production (A78 route B), preliminary

**Decision.** A safe applicable subset exists. `c08-direct-frame.patch` (+61 / -29 lines,
two files) makes the copy engine scatter each rank's own token and block IDs straight
into the mapped wire frame, removes the per-round host staging and the CPU repack, and
removes exactly one explicit stream synchronisation per non-empty owner readback round.
Every published wire byte, validator status, peer slice, error code and fatal flag is
identical to baseline v8 across 256 shape x status calls, 25 malformed-ID controls and
4 back-to-back call-lifetime checks. Six deliberate mutations are all caught, so the
harness is not vacuous. This is L3 host prototype only: no device, no HIP build, no
measured speed, no parity run, no deployment, no sign-off. Independent review including
independent reviewer is still required.

## What the delta does

Baseline is reference-v8 only. Nothing from `../reference-wave8` was read.

`runtime/src/dist_index.hpp` gains `stamp_frame_status`: writes only the per-row status
word of a frame whose ID payload the device already scattered. Byte-identical to
`pack_frame(..., status = 0, ...)` and to its empty-slice branch, without reading any ID.

`runtime/src/forward.cpp:768-870` in `index_queries_dist` changes from
"device -> host staging -> CPU repack -> mapped wire buffer" to "device -> mapped wire
buffer":

* A `produce` lambda enqueues two `hipMemcpy2DAsync(..., hipMemcpyDeviceToDevice, stream)`
  that scatter `e.topk_pos` (and `e.cand_ids` at layer 20) into
  `e.gather_buf + cp.byte_offsets[me]` at `stride_bytes` pitch, width 2,048 / 8,192 bytes,
  height `my_rows`. `hipMemcpy2DAsync` signature confirmed at
  `/usr/include/hip/hip_runtime_api.h:5530` (HIP 7.2.53211); the header requires
  `width <= dpitch` and `width <= spitch`, which holds.
* Round 0's frame is produced *before* the existing sticky-error fence, so that fence
  publishes it. Rounds >= 1 get their own fence immediately before
  `allgather_index_chunk`.
* The between-round fence at the old `forward.cpp:849-853` is deleted. The per-round
  publication fence already retires the previous round's peer uploads before this
  round's validator rewrites the peer slots.
* `e.dist_idx_buf` is now used only for the two peer slots, so the local-frame staging
  and the peer slots no longer alias.

Per rank, per call, with `n` rounds and `R` rounds in which this rank actually read
back IDs: baseline `1 + R + (n - 1)`, direct `1 + (n - 1)`. Saving `R`.

## Why the pre-publication fence cannot be removed

`post_host_gather` (`collectives.cpp:600-630`) publishes `f.produced` with a **host**
`__atomic_store_n`, not `ops::signal_seq`. The worker (`collectives.cpp:84-103`) waits on
that flag and then calls `gather_bytes` on `g.buffer`, i.e. on `e.gather_buf`. So with
`e.pipe` set, `allgather_index_chunk` gives **no device ordering at all** before the NIC
reads the buffer. That is sound today only because the frame is host-written. A direct
device-written frame therefore needs its own fence.

`post_host_gather` has exactly one caller (`allgather_index_chunk`, `collectives.cpp:665`).
`ops::signal_seq` does `__threadfence_system()` then a `__HIP_MEMORY_SCOPE_SYSTEM` release
store (`runtime_ops.hip:925-934`), which *would* order prior device writes to
`gather_buf`. Switching `post_host_gather` to it is therefore a contained next step that
would let route B reach zero explicit stream syncs per round, at the cost of serialising
the RDMA behind the GPU stream for the index exchange. Not implemented here.

## What the harness proves

`frame_harness.cpp` compiles the real patched `dist_index.hpp` and runs both paths
against one shared ID space. The HIP stream is modelled as a **deferred queue**: device
operations land only at `sync()`. Any host access overlapping a pending device access is
recorded as a hazard, and any out-of-range device copy is reported instead of executed.
The allgather is a barrier that asserts every queue is empty.

```
aligned 4096-row lane layers 2/8/14 (tokens): rounds 1, syncs 6 -> 3, host staging 699392 -> 0 words, device bytes 8388608 -> 8388608
aligned 4096-row lane layer 20 (blocks): rounds 5, syncs 30 -> 15, host staging 872960 -> 0 words, device bytes 41943040 -> 41943040
shapes x status cases: 256 calls, 328 rounds, 25 malformed controls
device-error cases where round 0 was produced before the fence: 116
empty-owner slices exercised: 9, short tail slices: 84
back-to-back two-call lifetime checks: 4
stream syncs   baseline 1151 -> direct 795 (30.9% removed)
host staging   baseline peak 872960 words -> 0 words
device bytes   baseline 395765760 -> direct 521746432 (delta +125980672, device-error rounds only)
ALL PASS
```

Coverage: 16 row counts (1, 2, 3, 4, 5, 7, 8, 47, 341, 342, 1023, 1024, 1365, 1366, 2048,
4096) x {tokens, blocks} x 8 status scenarios (clean; bad page on one rank; nonfinite
device error; invalid-argument device error; mixed page and device; fatal unknown code;
all ranks failed; every status bit). Plus 5 malformed-ID kinds (duplicate token,
out-of-range token, unordered blocks, padding hole, lost newest-block pin) on 5 shapes,
empty-owner and short-tail slices, and two consecutive calls so the first call's peer
uploads are still in flight when the second call starts.

Checked every round, every rank: the whole 10 MiB wire buffer byte for byte, the
validator status vector, the local status, the fatal flag, absence of hazards, and the
device token and block arrays after peer upload.

The 30.9% aggregate is diluted by the many tiny and error shapes in the matrix. On the
aligned 4096-row lane the reduction is exactly 50% in both modes, and host staging drops
from 699,392 / 872,960 words to zero.

## Mutation controls

| mutation | rc | fails | hazards | first finding |
|---|---:|---:|---:|---|
| none | 0 | 0 | 0 | ALL PASS |
| `no_fence` | 1 | 2135 | 1082 | allgather publishes only after every fence |
| `bad_pitch` | 1 | 816 | 0 | wire bytes differ |
| `no_stamp` | 1 | 1161 | 0 | wire bytes differ |
| `stamp_early` | 1 | 976 | 642 | wire bytes differ + host/device overlap |
| `width_words` | 1 | 870 | 434 | wire bytes differ + out of bounds |
| `blocks_always` | 1 | 32 | 239 | out of bounds on a token-only frame |

`no_fence` is the important one: it shows the pre-publication fence is load-bearing and
that removing it is detected. `stamp_early` is the ordering choice: stamping the status
word before the fence puts a host store in the same cache line as a pending device
write, and the harness reports it.

## Preserved, item by item

* **Wire data.** Whole-buffer byte comparison every round, every rank.
* **Exact native math.** No scoring, selection, packing or attention code is touched.
  The delta only changes which agent writes which bytes of the frame.
* **Pre-existing device checks.** The sticky `device_error` read, its fence and
  `map_device_error` are unchanged. Host page validation is unchanged.
  `validate_chunk_frames` is unchanged.
* **Host-page status.** A nonzero page status still skips scoring, skips the device
  scatter and pads the frame through `pack_frame(candidates, status, rows, nullptr,
  nullptr, ...)`, which is byte-identical to the baseline call.
* **Mixed failure ordering.** `local_status` still starts from the page status and then
  ORs the device error, in that order; `fatal_gpu_err` is computed at the same point;
  the validator's OR order and the `fatal_gpu_err || (gstat & kStatusProtocol)`
  propagation are untouched. v8 returns on the first nonzero validator status, and the
  harness models that, so an error round stops both paths identically.
* **Memory budget.** No allocation is added. `dist_idx_buf` usage shrinks to the two
  peer slots. `gather_buf` usage is unchanged. Every round still satisfies
  `cp.total_bytes <= kGatherBytes` and `row_count <= per_rank_cap`.
* **Pending buffer lifetime.** The per-round fence retires the previous round's peer
  uploads before this round's validator rewrites the peer slots; the back-to-back test
  covers the cross-call case. `allgather_index_chunk` blocks until the RDMA completes,
  so no device write to `gather_buf` outlives a reader.
* **Capture semantics.** The delta adds no capturable state. The path is already
  excluded by `dist_idx::eligible(..., in_graph || root.cp_capture(), ...)`.

## Costs, and what is not proven

* **Extra device copy on the device-error path.** Because round 0 is produced before the
  sticky word is known, a device error discovered at that fence costs one round of
  scatter that the baseline never performs. Measured in the matrix: +125,980,672 bytes
  across 116 such cases, bounded by one round's frame (at most 3,493,204 bytes per rank
  at layer 20). The published frame is still padded, so this is wasted work on a path
  that returns `HM_ENGINE_E_HIP` anyway. The clean path is byte-for-byte and
  volume-for-volume identical.
* **Unmeasured performance.** `hipMemcpy2DAsync` at a 2,052 / 10,244-byte pitch is a
  strided device copy, probably a generated copy kernel with poor coalescing. It can be
  slower than a contiguous D2H plus a CPU repack. Nothing here measures it, and no
  device roofline follows.
* **Unproven hardware visibility.** The harness proves ordering and byte identity in a
  model. It does not prove that device writes to `gather_buf` are visible to the NIC
  after `hipStreamSynchronize`. The argument is precedent, not proof: v8 already does
  exactly this in `collectives.cpp:552-560` (`gather_columns`) and
  `collectives.cpp:704-717` (`allgather_engram_embed`), and `engine.cpp:2016` already
  writes `gather_buf` with `hipMemsetAsync`. `gather_buf` is
  `hipHostMallocCoherent | hipHostMallocMapped` (`engine.cpp:1251-1260`).
* **Unverified stream ordering.** That `hipMemcpy2DAsync` is stream-ordered with respect
  to kernels on this ROCm build is standard but was not verified here.
* **Typecheck only.** `index_queries_dist` was extracted verbatim and compiled on the
  host against stub declarations (`typecheck_stub.hpp`), GCC 16.2.1 and Clang,
  `-Wall -Wextra -Werror`. That is a host typecheck, not a HIP build; no device code was
  compiled and no ROCm runtime was linked.
* **Sync saving is zero for a rank that owns no rows in a round.** The saving is `R`,
  not `n`.

## C05 interaction (analysed, not integrated)

C05 makes dead chunks token-only while still copying block IDs host-side in
`kBlockStageRows`-row slices for `validate_block_list` (`c05/c05_wire.cpp`, `run_call`).
That validator consumes the host staging this delta removes. The two are therefore
**mutually exclusive on dead chunks**: on a dead chunk keep the v8 staging path. C05 is
unreviewed, so this delta is written against baseline v8, where `candidates` is exactly
"blocks are on the wire" and is already the correct guard. If C05 lands, its dead-chunk
branch must bypass `produce` and keep the readback.

## A78 route A interaction

Independent. Route A suppresses score writes inside the scorer; route B changes only who
writes the wire frame. Neither changes the chunk plan, the wire bytes or the validator.

## Reproduce from this directory

```bash
set -eu
export TMPDIR="$PWD"
C=../../review/cycle
W="$PWD"
(cd "$C" && taskset -c 6 sha256sum --check --quiet "$W/sources.sha256")
python3 -IB extract_fn.py v8patch/forward.cpp tc_patched.cpp
taskset -c 6 c++ -std=c++20 -O1 -Wall -Wextra -Werror -Iv8patch -I. -c tc_patched.cpp -o /dev/null
taskset -c 6 c++ -std=c++20 -O2 -Wall -Wextra -Werror -Iv8patch frame_harness.cpp -o frame_harness
taskset -c 6 ./frame_harness
for m in no_fence bad_pitch no_stamp stamp_early width_words blocks_always; do
  taskset -c 6 ./frame_harness "$m" || echo "$m caught"
done
taskset -c 6 clang++ -std=c++20 -O1 -Wall -Wextra -Werror -fsanitize=address,undefined \
  -Iv8patch frame_harness.cpp -o frame_harness_asan
taskset -c 6 ./frame_harness_asan
```

Patch applicability, checked against a fresh copy of the read-only v8 sources:
`git apply --check` passes, the applied tree is byte-identical to `v8patch/`, and
`git apply -R` restores the original.

Peak resident set: 205,524 kB release, 490,524 kB under ASan (budget 512 MiB).
Run time 4.4 s release, 13.9 s under ASan, one job on `taskset -c 6`.

## Artifact checksums

```
ecc3394e15872973aac6adc09575d0f499058d351e96c30106d18a9d1cc75789  PLAN.md
72463a8acf5421404ca17badaa2d6600ebdfe0f8ace63cbf6ad2b18aba83ce3e  c08-direct-frame.patch
544aca5f4bbc58285e0acd4190e938669fdf477b3fe6221a44669d78deeefcac  frame_harness.cpp
79ae8f7e1903b3e1a76b3b78d361d0067b9e3dbea675e5e95f7ea5d31549db6f  typecheck_stub.hpp
4b866b05846dee44df637c15ea53a4834850d64efb9c52c4e72eace4bd6b4cd9  extract_fn.py
a7216ba77c2259ef954028db66edd073df707f56ecf1272fa333434a81b62fd0  v8patch/dist_index.hpp
3eb5f4f4f48bb8a6d5c58de666c9d451d469a198f1d6d093cb6718f75de89459  v8patch/forward.cpp
```

`sources.sha256` covers the 15 read-only inputs actually read, relative to the cycle
directory, plus `/usr/include/hip/hip_runtime_api.h`; `sha256sum --check` passes.

## Qualification still required

Independent review including independent reviewer, then explicit authorisation, then interleaved release
trials on the target: unchanged control, B only, A only, both, at least five runs per arm
after warmup. Compare published frame bytes, sticky status, every reachable score bit in
a diagnostic build, ordered tokens and blocks, page state, error codes, rollback,
stale-buffer poison, empty slices, cancellation and lane races. Measure
`hipMemcpy2DAsync` mapped-write throughput, exposed per-rank waits, and whether any
overlap is lost. Report producer, arrival, visible and completion times separately for
cold, warm-prefix and queued TTFT, cold short-through-409,600 prefill, solo decode,
aggregate and slowest of eight independent 409,600 streams, every rolling ten-second
floor, p99 inter-token gaps, starvation and verified real tool completion. All of those
are unknown today. Keep the original path as the control arm and ship nothing if a trial
loses.

No target, network, HIP toolchain, device, service, global state, source worktree or
deployment was touched. Only files under `work/c08/` were written.