# C08 | Direct distributed index frame production (A78 route B), preliminary

Scope: Department C, own `work/c08` only. Baseline is **reference-v8 kernels only**.
Read-only inputs: `../review/cycle/a78` (route B), `../review/cycle/c05`,
`../review/reference-v8/kernels`. Host only, one job, `taskset -c 6`, no HIP build,
no device, no network, no children, no commits.

## 1. Current full path and cost (v8, verified by reading the source)

`runtime/src/forward.cpp:712-862` `index_queries_dist` is the only distributed
index path. `dist_idx::eligible` (`runtime/src/dist_index.hpp:79-92`) already
excludes compact layers, graph/capture, `n_groups < 32768` and `rows < 4`.

Per call, per rank, in order:

1. Host page validation for **all** rows (`forward.cpp:739-757`) -> `local_status`.
2. `index_queries_chunk` for the rank's own rows only (`forward.cpp:760-767`).
3. `hipMemcpyAsync` of the sticky `device_error` word + **sync S0**
   (`forward.cpp:768-781`). Comment: "before reading sticky device_error ... and
   before reusing gather_buf".
4. For each round `c` of `chunk_count`: D2H of the rank's own token IDs (and block
   IDs at layer 20) into `e.dist_idx_buf` + **sync S1** (`forward.cpp:790-812`);
   CPU `dist_idx::pack_frame` memcpy into `e.gather_buf` (`forward.cpp:813-816`);
   `allgather_index_chunk`; CPU `validate_chunk_frames` into the two peer slots of
   `e.dist_idx_buf`; H2D of the peer slices; and **sync S2** between rounds
   (`forward.cpp:849-853`).

So the local frame is produced as: device -> **host staging** -> **CPU repack** ->
mapped wire buffer. Sync count per call for a non-empty owner is
`1 + n + (n-1) = 2n`. `e.dist_idx_buf` (`kHostScratchWords` = 1,746,602 words =
6,986,408 B) is shared by the local-frame staging *and* the two peer slots, which is
what S2 fences.

Facts that make a direct path plausible, all read from the supplied v8 sources:

* `e.gather_buf` is `coherent_alloc` = `hipHostMallocCoherent | hipHostMallocMapped`
  (`engine.cpp:1251-1260`, `engine.cpp:688`).
* v8 **already** writes that buffer from the device and then publishes it over
  RDMA: `collectives.cpp:552-560` (`gather_columns`), `collectives.cpp:704-717`
  (`allgather_engram_embed`), `engine.cpp:2016` (`hipMemsetAsync(e.gather_buf,...)`).
* `post_host_gather` (`collectives.cpp:598-630`) publishes `f.produced` with a
  **host** `__atomic_store_n`, not `ops::signal_seq`. The worker
  (`collectives.cpp:84-103`) therefore starts `gather_bytes` with **no device
  ordering at all**. That is sound today only because the frame is host-written.

## 2. Work to remove

* The per-round D2H readback of the local IDs into `e.dist_idx_buf`.
* The CPU `pack_frame` memcpy of the same volume into `e.gather_buf`.
* The per-round sync S1 and the between-round sync S2, replaced by one
  pre-publication fence per round.

Keep unchanged: the chunk plan, the wire bytes, the sticky device-error read, the
host page validation, `validate_chunk_frames`, the peer slots, the peer H2D copies,
the error/fatal ordering, all budgets, and the capture exclusion.

## 3. Proposed delta (route B, independent of A78 route A)

`dist_index.hpp`: add `stamp_frame_status` - writes only the per-row status word of
a frame whose ID payload the device already scattered.

`forward.cpp`: enqueue two `hipMemcpy2DAsync(..., hipMemcpyDeviceToDevice, stream)`
that scatter the rank's own `topk_pos` / `cand_ids` rows straight into the mapped
frame at `stride_bytes` pitch; fold round 0's publication fence into the existing
sticky sync S0; drop S1 and S2; stamp the status words **after** the fence; publish.

Sync count becomes `n` per call. `2n -> n`.

## 4. Assumptions

* `hipMemcpy2DAsync` is stream-ordered and asynchronous on this ROCm build
  (signature confirmed at `/usr/include/hip/hip_runtime_api.h:5530`, HIP 7.2;
  "width cannot exceed dpitch or spitch" satisfied).
* Device writes to `gather_buf` become visible to the NIC after
  `hipStreamSynchronize`. v8 already depends on this for `gather_columns` and
  `allgather_engram_embed`.
* Status words stamped after the fence: no host/device concurrency on the frame,
  so no cache-line or write-combining hazard.
* No device write is ordered by `post_host_gather`; therefore the pre-publication
  fence is mandatory and is **not** removable by reusing the pipe signal.

## 5. Conditional end-to-end opportunity, and the counterargument

Opportunity: removes 6.04 GB of D2H ID readback and the same volume of CPU memcpy
per 409,600-token solo prefill (A78's accounting), and halves the explicit stream
synchronizations in `index_queries_dist`.

Counterargument: `hipMemcpy2DAsync` with a 2052 / 10244-byte pitch is a strided
device copy, not a contiguous one; on ROCm it is typically a generated copy kernel
with poor coalescing, and 2,048-byte rows at a 2,052-byte pitch touch every cache
line twice. It can be slower than a contiguous D2H plus a CPU repack. Nothing here
measures that. The sync saving is zero for `n_chunks == 1`, which is the case for
layers 2/8/14 at a 4096-row lane.

## 6. Minimal disproof

A host harness that compiles the **real** patched `dist_index.hpp`, models the
stream as a deferred queue (device ops land only at `sync()`), and diffs the whole
published wire buffer, the validator status and the peer slices against the
unpatched v8 path for identical inputs. If any case differs, or any host access
races a pending device op, the delta is unsafe as written.

## 7. Exactness

No arithmetic is touched. The delta only changes who writes which bytes of the wire
frame. Byte identity of the published frame is the correctness criterion, checked
exhaustively over shapes and fault injections.

## 8. Independent validation

[Local workflow details omitted.]
comparing published frame bytes, sticky status, peer IDs and error codes against the
unpatched control.

## 9. Future isolated hardware protocol

Interleaved release trials, control / B only / A only / both, >= 5 runs per arm after
warmup; measure producer, arrival, visible and completion times separately for cold,
warm-prefix and queued TTFT; measure exposed per-rank waits and mapped-copy
throughput; check cancellation, lane-B aliasing and stale-buffer poison.

## 10. Retention and fallback

The patch is a single file pair and reverts cleanly with `git apply -R`. Keep the
original path as the control arm. If a trial loses, ship nothing.

## 11. C05 interaction (analysed, not integrated)

C05 makes dead chunks token-only (`wire_blocks = !dead`) while still copying block
IDs host-side in `kBlockStageRows`-row slices for `validate_block_list`
(`c05/c05_wire.cpp`, `run_call`). That validator consumes the host staging this
delta removes. So the two are **mutually exclusive on dead chunks**: on a dead chunk
keep the v8 staging path. C05 is unreviewed; this delta is written against baseline
v8, where `candidates` is exactly "blocks are on the wire", so the condition is
already the right guard.
