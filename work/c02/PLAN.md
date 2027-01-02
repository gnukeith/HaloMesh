# C02 PLAN — Engram prefill storage schedule (CPU core 8, no device, no network)

## 1. Current full path and cost (traced in reference-v8, read-only)

Prefill step = up to kMaxRows = HM_STEP_PREFILL_RING_TOKENS = 8192 rows
(kernels/include/halomesh_engine.h:20, runtime/src/runtime_internal.hpp:107).
409,600 tokens therefore arrive as 50 sequential steps of 8192 rows.

Per step, on the main thread, before any GPU work
(kernels/runtime/src/forward.cpp:2920-2948):
1. `e.prefetch.next()` — blocks until the worker's *previous* gather has fully
   drained (forward.cpp:334-341 waits on `request`), then flips the 2-job ring.
2. For every row r and both Engram layers (layer_idx 0 = transformer layer 1,
   layer_idx 1 = transformer layer 14; runtime_internal.hpp:352): 24 hashes via
   `engram_hash_row` (math.cpp:170-189) and 8 rank-local row IDs per layer,
   written to `job.ids[li][r*8+j]` = `start[j] + (hr[col] - bucket_offset)`.
   65,536 IDs per layer per step. This is on the critical path.
3. `e.prefetch.post(rows)` starts the worker.

Worker thread (forward.cpp:287-330) runs **layer 0 fully, then layer 1 fully**,
each one a `hm_engram_gather_8col_progressive_flat` call
(kernels/transport/src/engram_io.cpp:1637-2034):
- setup: tier0 peek + tier1 S3-FIFO lookup for all 65,536 requests, *then*
  sort by (row, index), then group into 4096-byte blocks of 15 rows, then sort
  blocks by (earliest consumer chunk, block);
- reads: IORING_OP_READ_FIXED, one 4096-byte block per slot,
  QD = min(queue_depth=64, staging, sq_entries);
- publication: `ready_rows` advances only when every block of chunk c (256 rows)
  has completed, in chunk order, monotonic;
- tier1 inserts for every distinct cold row *after the whole gather*.
Nothing is submitted for layer 1 (transformer layer 14) until layer 0's gather
has fully drained. Nothing is submitted for step N+1 until the main thread has
generated step N+1's IDs, which cannot happen before step N's gather drained.

Consumer (forward.cpp:368-475): `prefetch.wait(layer, base+r0+cnt)` blocks the
host at each 256-row chunk of each Engram layer.

## 2. Work to remove

- W1: the storage stream is idle for most of every step (it needs a fraction of
  the step time) yet cannot start the next step's blocks, because IDs for step
  N+1 are only produced after step N's gather drains.
- W2: the full drain + tier1-insert tail of layer 0 delays layer 1's first SQE.
- W3: the per-step ID generation sits on the GPU critical path.
- W4 (candidate, expected null): coalescing adjacent 4096-byte block misses.

## 3. Assumptions

- A1: storage service model is parameterized, never measured: a read occupies a
  slot for `lat + bytes/(BW/QD)`; sweeps over BW, latency, QD.
- A2: GPU timeline is parameterized, never measured: step time T_step, Engram
  layer 1 consumed at T_step/40, layer 14 at 14*T_step/40, per-chunk Engram cost
  tau. kLayers = 40 (runtime_internal.hpp:40).
- A3: tier1 capacity is deployment-defined (engine.cpp:1018); swept.
- A4: synthetic token streams only. No real prompts, no weights, no device.

## 4. Conditional end-to-end opportunity and counterargument

Conditional: if the rest of the program reaches the 3x prefill target
(T_step 5.6764 s -> 1.8921 s), the layer-1 Engram read stream becomes a
measurable fraction of the step. C2 (cross-step read-ahead) removes it
entirely at ~1 MiB extra memory, because the 2-job landing buffer
(kEngramLandingBytes = 2 jobs x 2 layers, runtime_internal.hpp:241-242) is
already double-buffered.
Counterargument: at the *measured* v6 step time the storage has seconds of slack
per step, so C2 may buy ~0 there. If so, that is the finding: the storage
schedule is not the current bottleneck, and it becomes one only below a
computable T_step.

## 5. Minimal disproof

If the simulator shows baseline stall == 0 at every swept (BW, T_step) in the
region that contains the measured configuration, the scheduling lane is empty
and must be reported as such.

## 6. Exactness

IDs are the real v8 hash on the real token map (SHA-256 pinned to the golden
constant). Payload bytes are a pure function of the row ID, so a schedule bug
shows up as a byte mismatch. Candidate schedules must deliver a byte-identical
payload stream and never publish a chunk before all its blocks completed.

## 7. Independent validation

- ID generation checked against kernels/transport/tests/engram_golden_vectors.h
  (8 raw tokens, 6 golden positions, 2 layers x 24 columns) and the pinned
  token-map SHA-256.
- Baseline schedule transcribed from engram_io.cpp and re-derived, not
  paraphrased; the transcription is checked against the source's own ordering
  rules (sort keys, dedup, earliest-chunk, monotonic publication).

## 8. Future isolated hardware protocol (not authorized now)

On one node, offline: replay a captured ID stream against the real shard file
with the real reader; measure per-step read time, stall, and tier1 hit rate for
baseline vs C2 at the same QD. Requires a device and owner approval.

## 9. Retention and fallback

Keep work/c02 only. No engine edits. If C2 does not beat baseline in the
simulator, the negative result is retained and no code is proposed.
