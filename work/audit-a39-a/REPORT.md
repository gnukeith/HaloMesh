# Independent Audit of A39: RDMA Wire-Reduction & Soft-RoCE Overlap (`LN-AUD-A39`)

**Verdict: APPROVE WITH CAVEATS**

A39's traffic accounting, SHA-256 source pinning, and 11 CPU unit tests are exact and reproducible against the pinned `cand-c-v4b` kernel tree (`1,164,078,705,852 B`, `8,450` calls, `1,633` stream waits, `50` event waits). Keep the ledger and script as ground truth for byte and message counts.

Do not act on A39's Bucket 1 ranking or Bucket 2 speedup range as written. Two major engineering flaws distort the payoff estimates:

1. **Item #1 (`5.921 s` DualPipe overlap rewrite) targets a blocking-submit bug that does not exist.** DualPipe already enqueues 100% of each lane's producer GPU kernels before `pipe.turns.submit()`, and there is no third independent lane tile to precompute during `drain_pipe()`. Implementing Item #1 as described yields ~0 s.
2. **Bucket 2's `31.2–80.4 s` Rank-0 `irdma` range violates PCIe x4 bandwidth physics.** Every AllReduce transmits simultaneously on both outgoing ports through a single PCIe x4 slot. A39's `proxy` (`3.20125 GB/s` per edge = `6.40 GB/s` node TX) underestimates live `ar_bench PP4096_RS_BF16AG` (`27.52 ms` measured vs `13.12 ms` predicted) by `2.10x`, and `HF/HS` (`11 GB/s` per edge = `22 GB/s` = `176 Gb/s` unidirectional per node) exceeds a PCIe Gen4 x4 slot ceiling by `~3.4x` and the actual PCIe Gen3 x4 ceiling negotiated by `node-1`/`node-2` by `~6.9x`.

Across all five Bucket 1 software candidates combined, the realistic source-verified lossless saving on cold TTFT is under `1–2 s` out of `290.38 s` (`< 0.7%`), and under `0.1 ms/step` on decode. None of them justifies major `cand-c-v5` engineering effort ahead of hardware timeline profiling and Rank-0 NIC / PCIe Gen4 x4 fixes.

---

## 1. Independent Verification of A39 Scripts and Tests

All checks ran read-only on CPU 2 (`taskset -c 2`, `PYTHONDONTWRITEBYTECODE=1`, `python3 -B`) without writing into the A39 lab directory:

- `unittest` (`test_rdma_traffic_audit.py`): **11/11 PASS** in `0.306 s`.
- All 15 SHA-256 source pins in [rdma_traffic_audit.py:11-28](/workspace/HaloMesh-DSpine-study-20261228/lab/a39-rdma-wire-overlap-audit/rdma_traffic_audit.py:11-28) matched the pinned files under [cand-c-v4b-cross/src/kernels](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels).
- Lab directory verified unmodified (no `__pycache__` created).
- Independent from-scratch recomputation in Python reproduced A39's cold totals, decode grid deltas, and patch deltas to the exact byte and exact wait count:

| Metric (Cold, `N = 409,647` to first greedy pick) | A39 Report | Independent Verification | Status |
|---|---:|---:|---|
| Collective calls | 8,450 | `7,623 AR + 724 idx + 102 ctrl + 1 pick = 8,450` | Exact |
| Phases | 16,073 | `2*7,623 + 724 + 102 + 1 = 16,073` | Exact |
| Directed messages | 96,438 | `6 * 16,073 = 96,438` | Exact |
| WR2 / WR4 | 190,938 / 379,938 | `190,938 / 379,938` (matches `rdma_fabric.cpp` stripe gates) | Exact |
| Cluster payload bytes | 1,164,078,705,852 B (`1.164 TB`) | `1,164,078,705,852 B` | Exact |
| Stream waits / rank | 1,633 | `101 embed + 82 tail AR + 1,448 idx + 2 pre-tail save = 1,633` | Exact |
| Event waits / rank | 50 | `50` (`retire_all_consumed` entering `dual_prefill`, steps 1–50) | Exact |
| Spin checks / rank | 102 | `51 check + 50 finish + 1 pick = 102` | Exact |

Subtle details also verified directly against C++ source:
- **Zero event waits on step 51 and decode (`event = 0`):** Verified against [collectives.cpp:120-200](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/collectives.cpp:120-200). With 8 ring slots, `sync_producer_impl` captures `gen_before = e.consume_gen` and calls `mark_retired_through(e, gen_before)`, so `retire_next_slot` never finds an unretired generation on the slot 7 steps behind.
- **Step-50 pre-tail save vs step-51 post-pick save:** Verified against [forward.cpp:2892-2901](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:2892-2901) and [forward.cpp:3247-3256](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:3247-3256). When `e.w.dspine2` is loaded and `!plan.spec_verify`, `dspine2_save_predecessor` runs after `sink.emit`. Step 50 has no emitting row and runs a 128-row save before step 51; step 51 emits token 0 before its 47-row save.
- **YOCO `kv_only` prologues:** Verified against [schedule.cpp:74-86](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/schedule.cpp:74-86), [forward.cpp:893-907](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:893-907), and [forward.cpp:1784](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:1784). With replicated `wkv`, `kv_only` spans post zero collectives.

---

## 2. Source-Verified Audit of Bucket 1 Software Candidates

### Item #1: DualPipe producer-before-submit overlap (A39 claim: `5.921 s` at 10% more overlap)

**Verdict: MISDIAGNOSED. Do not implement as written (~0 s expected gain).**

A39 points at [forward.cpp:1940-1989](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:1940-1989) and [collectives.cpp:316-373](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/collectives.cpp:316-373) and proposes splitting producer preparation from the blocking `pipe.turns.submit()` so the lane can precompute the next ready independent tile into lane-private storage while `drain_pipe()` waits.

Reading the actual execution path refutes this:

1. **Producer GPU work is already enqueued before `submit()` on all 7,438 piped reductions.**
   - Attention ([forward.cpp:1413-1431](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:1413-1431)): `hc_proj`, `sinkhorn`, `rmsnorm`, `wq_a`, `wq_b`, `wkv`, `pack_window`, `sparse_mla`, `unpack_fp8`, `wo_a`, and `wo_b` are all enqueued asynchronously on `lane.stream` before `allreduce_bf16_inplace` calls `post_transfer`.
   - FFN ([forward.cpp:1563-1578](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:1563-1578)): `gate`, `moe_route`, and `hm_moe_grouped_prefill` (~38–42 ms on `gfx1151`) are all enqueued before `allreduce_f32_to_bf16` calls `post_transfer`.
   - Engram ([forward.cpp:393-405](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:393-405)): `dequant_engram_rows` and the 256-row FP8 GEMM are enqueued before `allreduce_f32_to_bf16` calls `post_transfer`.
2. **`post_transfer` does not stall the GPU.**
   - Two host threads (`ComputeLane` in [pipeline.hpp:23-61](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/pipeline.hpp:23-61)) feed two non-blocking HIP streams (`stream_a`, `stream_b`), while a third host thread (`e.worker.thread` in [collectives.cpp:259-302](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/collectives.cpp:259-302)) runs RDMA asynchronously.
   - Inside [collectives.cpp:316-373](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/collectives.cpp:316-373), `drain_pipe(e)` waits on the CPU only for the *previous* RDMA transfer while the calling lane's GPU kernels are already running on its stream. Once drained, `post_transfer` enqueues `hipMemcpyAsync(tx, src)`, `k_signal_seq(&f.produced)`, wakes `worker`, enqueues `k_wait_flag(&f.done)`, `hipMemcpyAsync(dst, result)`, and `k_signal_seq(&f.consumed)`, then immediately returns without waiting for the new RDMA job.
   - The live GPU/RDMA schedule already overlaps all four steady-state pairs: `A_attn GPU || B_ffn(L-1) RDMA`, `B_attn GPU || A_attn RDMA`, `A_ffn GPU || B_attn RDMA`, and `B_ffn GPU || A_ffn RDMA`.
3. **There is no third independent lane tile to precompute.**
   - For Attention and FFN, `A_ffn` has a true data dependency on `A_attn`'s AllReduce output, and `B_ffn` has a true data dependency on `B_attn`'s AllReduce output.
   - For Engram (`3,200` of the `7,438` piped calls, `13.154 s` of proxy service), `A_eng[k+1]` is data-independent of `A_eng[k]`, **but** Engram is already wire-bound: each 256-row chunk is `26.84 GFLOP` (`~1.5 ms` GPU FP8 GEMM) vs `~4.1 ms` proxy RDMA (`~8.2 ms` at measured `PP4096` rate). `B_eng[k]` and `A_eng[k+1]` already finish on GPU well before the prior chunk leaves the wire, so precomputing `A_eng[k+1]` earlier saves 0 ms while burning extra FP32 staging RAM.
4. **Where a real CPU barrier bubble does exist in `dual_prefill`:**
   - On `dist_index` layers (`2, 8, 14, 20`), Lane B blocks synchronously on the host inside [forward.cpp:711-784](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:711-784) and [collectives.cpp:659](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/collectives.cpp:659) before reaching `submit(1)` and `pipe.turns.boundary(1)`. While Lane B runs those host-synchronous index chunks, Thread 0 sits blocked at `pipe.turns.boundary(0)` ([forward.cpp:1977](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:1977)) and cannot launch `A_ffn` even after `A_attn` RDMA finishes. Likewise, Lane B waits on `cache_evt[layer]` ([forward.cpp:1050](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:1050)) while Lane A runs synchronous `dist_index`.
   - That stall belongs to **Item #3** (`0.636 s` total dual-lane index RDMA service + host pack/validate time), not the `59.21 s` of piped ARs.
   - Outside `dist_index`, the only structurally exposed piped ARs are the 50 step-end `B_ffn` drains at [forward.cpp:1985](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:1985) (`~0.66 s` proxy / `~1.38 s` at measured `PP4096` rate), which would require cross-step pipelining across `step_plan_broadcast` and `embed_rows`, not Item #1.

**Bottom line on Item #1:** Keep the *measurement* part of A39's "First experiment" (timestamping `produced`/`done`/`consumed` to learn how much RDMA is actually exposed on hardware). Reject the Item #1 code design: the `5.921 s` figure is just an arbitrary `10%` multiplier on `59.209 s` with no viable software overlap mechanism behind it.

---

### Item #2: Owned embedding column gather (A39 claim: `8.39 GB` cold / `40.96 KB*M` decode, `432 ms` cold proxy)

**Verdict: MECHANICALLY SOUND AND BIT-EXACT WITH 2-OP CANONICALIZATION, BUT LOW REAL PAYOFF (~0.35–0.85 s cold, ~2 µs M=1 decode).**

Source verification:
- **Disjoint column sharding is verified:** [loader.cpp:485-489](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/loader.cpp:485-489) and [math.cpp:19-26](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/math.cpp:19-26) partition `kHidden = 5120` into exact disjoint 32-element slices: Rank 0 `[0, 1728)` (`3,456 B/row`), Rank 1 `[1728, 3424)` (`3,392 B/row`), Rank 2 `[3424, 5120)` (`3,392 B/row`).
- **Disjoint writes are verified:** `k_embed` ([runtime_ops.hip:117-137](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/runtime_ops.hip:117-137), [4888-4893](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/runtime_ops.hip:4888-4893)) writes only `[col_off, col_off + cols)` after [forward.cpp:2002](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:2002) zero-fills the full `[n, 5120]` buffer.
- **Byte and call savings verified exact:**
  - Cold: `16,779,141,120 B -> 8,389,570,560 B` (exact `50%` cut = `8,389,570,560 B` saved), `606` messages saved, `1,206` WR2 / `2,406` WR4 saved, `50` event waits saved (`retire_all_consumed` at [forward.cpp:1953](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:1953) becomes a no-op because `embed_rows` no longer leaves an unretired mapped RDMA slot).
  - Decode: saves `40,960 * M` bytes for `M = 1..6` (`61,440M -> 20,480M`, `0` messages saved) and `20,480 * M` bytes + `6` messages for `M >= 7`. Proxy saving is `0.002119 ms` (`2.1 µs`) at `M=1` and `0.083880 ms` (`83.9 µs`) at `M=72`.
  - Crucially, `embed_rows` runs **serially before `dual_prefill`** ([forward.cpp:2106-2127](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:2106-2127)), so its wire time is **100% exposed** on cold prefill.

**Exact BF16 bit-proof (exhaustive over all 65,536 `uint16_t` bit patterns):**
- Against `hm_rdma_reduce3_bf16_to_bf16` ([reduce3.hpp:23-69](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/transport/src/reduce3.hpp:23-69), [rdma_fabric.cpp:1833-1850](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/transport/src/rdma_fabric.cpp:1833-1850)), a **raw byte copy disagrees on exactly `127 / 65,536` patterns** (independent of which rank owns `x`):
  - `1` pattern: `-0.0` (`0x8000`) becomes `+0.0` (`0x0000`) under IEEE-754 RNE `(-0.0) + (+0.0) = +0.0`.
  - `126` patterns: all signaling NaNs (`0x7f81..0x7fbf` and `0xff81..0xffbf`) are quieted via `x | 0x0040` by both `vaddps` and `pack_rne`.
  - All normals, `+0.0`, `±Inf`, qNaNs, and subnormals (under default Linux MXCSR `FTZ=0, DAZ=0`) are bit-identical.
- **Better than A39's proposed workaround:** A39 suggested reconstructing three zero-padded arrays and re-running `reduce3` unless a bit proof is supplied. You do not need that 3x memory/CPU waste. A 2-op canonicalization on the owned values inside `k_embed` (or when scattering columns on GPU) achieves **`0 / 65,536` mismatches**:
  ```cpp
  if (v == 0x8000u) v = 0x0000u;
  else if ((v & 0x7fffu) > 0x7f80u) v |= 0x0040u;
  ```

**Three implementation catches A39 underweighted:**
1. **Hidden host `memcpy` inside `hm_rdma_allgather_bytes`:** [rdma_fabric.cpp:4800](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/transport/src/rdma_fabric.cpp:4800) and [4908](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/transport/src/rdma_fabric.cpp:4908) copy `13.5 MiB` into `tx_pool` and `27 MiB` out of `rx_pool` on CPU (`40 MiB` per 4,096-row tile = `4.1 GB` across cold, ~40 ms CPU copy) plus a `k_copy_cols_b` transpose pass on GPU (`80 MiB` GPU read+write) unless column assembly is fused into `k_expand_hc` (and ideally paired with a zero-copy mapped gather). Net cold saving stays positive (~350–400 ms on proxy, ~750–850 ms at actual measured `PP4096` rate), since it also removes `4.1 GB` of `ops::fill_zero` and AVX-512 `reduce3`.
2. **`cp_graph` guard:** [forward.cpp:2097](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:2097) captures `embed_rows` inside the CP graph via `OutputReduction`. Any gather path must fall back to the existing `OutputReduction` when `e.cp_capture()` is true.
3. **Tenant scrubbing:** Any new 40 MiB coherent staging buffer carries prompt token embeddings and must be wiped in `scrub_vision` / `purge_prefixes` (`kCmdRevoke`) / `workspace_free`, not only on teardown.

---

### Item #5: 42 MB layer-20 `dist_index` staging + merged sticky-error fence (A39 claim: `1,096` stream waits, `3.002 ms + waits`)

**Verdict: SAFE WITHIN MEMORY HEADROOM AND RACE-FREE IF 3 GUARDS ARE ENFORCED, BUT TINY WALL-CLOCK PAYOFF (~15–50 ms cold, ~60 µs/step decode).**

#### 5A. Memory headroom check (128 GiB RAM / 110 GiB GTT)
- Exact 1-chunk layer-20 wire capacity for 4,096 rows (`1,366 / 1,365 / 1,365` owners, `10,244 B/row`):
  - `3 * 1,366 * 10,244 = 41,979,912 B` = **`40.035 MiB`** (`41.98 MB` decimal; `40.039 MiB` 4 KiB-aligned). Populated bytes = `4096 * 10,244 = 41,959,424 B`.
- **Additional buffer A39 omitted from its size quote (`dist_idx_buf`):**
  - [dist_index.hpp:64-70](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/dist_index.hpp:64-70) sizes `dist_idx_buf` per lane to `2 * per_rank_cap(true) * 2,560` words (`13.32 MiB` across 2 lanes at cap `341`). Raising `per_rank_cap(true)` to `1,366` grows `dist_idx_buf` to **`26.68 MiB` per lane (`53.36 MiB` for 2 lanes, `+40.04 MiB` host RAM)**, and [forward.cpp:758](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:758) must pass the new wire cap to `per_rank_cap(true, wire_cap)` instead of the default `kDefaultWireCapBytes`.
- **Total memory delta (dedicated buffer, keeping `kGatherBytes = 10 MiB` untouched):**
  - 2-lane dedicated wire buffer (`80.08 MiB` coherent GTT) + 2-lane `dist_idx_buf` growth (`+40.04 MiB` host RAM) = **`+120.12 MiB`** (`+80.08 MiB` if sharing one `40.04 MiB` wire buffer across lanes, which is valid while `cache_boundary` serializes A and B's `index_queries_dist`, though `dist_idx_buf` must remain per-lane because final-chunk H2D copies from `dist_idx_buf` remain async after `index_queries_dist` returns).
  - Even `+120.12 MiB` (`0.117 GiB`) is **`< 0.11%`** of 110 GiB GTT (live 1M context runs still left ~9 GiB free per [PERF_LEDGER.md:55](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/PERF_LEDGER.md:55)). Completely safe.
- **Do NOT widen global `kGatherBytes`:** [runtime_internal.hpp:139-141](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/runtime_internal.hpp:139-141) derives `kMaxBatchLogitsRows` from `kGatherBytes`, and `broadcast_bf16`, `scrub_vision` ([engine.cpp:241-242](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/engine.cpp:241-242)), `execute_and_clear_images` ([engine.cpp:1895](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/engine.cpp:1895)), and `test_vision_lifecycle.cpp:59` all depend on it. Use a dedicated `dist_idx_wire_buf` and register it in `scrub_host_staging` / `purge_prefixes` (`kCmdRevoke` at [prefix.cpp:595-620](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/prefix.cpp:595-620)) and `workspace_free` so tenant token/block IDs are scrubbed on both revocation and teardown.

#### 5B. Merged sticky-error fence race & fail-closed analysis ([forward.cpp:703-749](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:703-749))
Merging the `e.device_error` D2H fence (line 711) with chunk 0's `topk_pos`/`cand_ids` D2H fence (line 743) is **100% race-free and fail-closed if and only if all three guards below are kept**:

1. **Unconditional `c == 0` stream sync (protects `gather_buf` and fatal error observation):** Even if `local_status != 0` (`kStatusBadPage` set on CPU before launching `index_queries_chunk`) or `my_rows == 0`, you must skip only the `topk_pos`/`cand_ids` D2H copies and **still execute** the `raw_err` D2H + `hipStreamSynchronize(stream)` before `pack_frame`. Otherwise a prior async GPU read/memset of `gather_buf` (from `broadcast_bf16`, `gather_columns`, or `execute_and_clear_images`) could race with CPU `pack_frame`, or a fatal sticky `device_error` would go unobserved.
2. **Eliminate the stack-DMA use-after-return bug trap on `&raw_err`:** In the current code (lines 705–711), `hipMemcpyAsync(&raw_err, ...)` is immediately followed by `hipStreamSynchronize(stream)`. If you enqueue `&raw_err` first and `tok_src`/`blk_src` second, an error return from `hipMemcpyAsync(tok_src, ...)` would unwind the stack frame while DMA into stack `&raw_err` is still in flight. Fix by storing the scratch error word in `Engine` (not on the stack) or enqueuing `tok_src`/`blk_src` strictly *before* `&raw_err`.
3. **Fail-closed frame packing after sync:** Reading `raw_err` only after the single `hipStreamSynchronize(stream)` completes, merging `local_status |= dist_idx::map_device_error(raw_err, fatal_gpu_err)`, and passing `nullptr` for `tok_src`/`blk_src` when `local_status != 0` ensures `pack_frame` ([dist_index.hpp:175-179](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/dist_index.hpp:175-179)) writes only `status` + `kPad`, never leaking invalid/stale GPU IDs onto the wire.

**Real payoff:** Eliminates `372` fragmented layer-20 gathers (including the 2/1/1-row 5th tail chunk) and `1,096` stream waits cold (`4` per eligible decode step). Because the GPU compute wait for `index_queries_chunk` is still paid inside the remaining fence, removing `1,096` secondary syncs + `372` RTTs saves only **`~15–50 ms` out of `290.38 s` (`< 0.02%`)** on cold prefill (`3.002 ms` proxy / `29.76 ms` MS wire + ~10–20 ms KFD sync overhead) and **`~60 µs/step`** on decode.

---

### Item #4: Batch 3x 256-row Engram transfers (A39 claim: `2,000` calls / `24,000` msgs, `32.340 ms` proxy)

**Verdict: SKIP. Tiny gain (`32.3 ms`), high GPU memory cost (`+150 MiB`), and negative overlap risk.**

Source verification ([forward.cpp:365-429](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/forward.cpp:365-429), [runtime_internal.hpp:208-219](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/runtime_internal.hpp:208-219), [workspace.cpp:99,113-114](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/runtime/src/workspace.cpp:99)):
- Arithmetic checks out exactly: 5 triples (`768` rows = `78,643,200 B <= 83,886,080 B` `kRdmaMaxPayload`) + 1 singleton (`256` rows) replaces 16 calls across 200 lane-layer pairs, saving `2,000` calls, `4,000` phases, `24,000` msgs, `48,000` WR2 / `96,000` WR4, and `32.340 ms` proxy (`32.280 ms` latency + `0.060 ms` from eliminating `192,000 B` of 64-byte block remainder skew on Rank 0).
- **Why it is a bad trade:**
  - `e.tmp_f32` is only `32 MiB` per lane and `e.eng_kv_bf16` is `12.5 MiB` per lane. Staging 3 chunks before `pipe.turns.submit` (because `c.tx` is only acquired inside `submit` after `drain_pipe`) requires `75 MiB` FP32 staging + `37.5 MiB` BF16 output per lane = **`+150 MiB` extra GPU workspace** across 2 lanes (or `+100 MiB` if enlarging `tmp_f32`).
  - You must still launch the original 256-row GEMM and `gate` shapes to preserve exact WMMA accumulation order, so kernel launch count does not drop.
  - Delaying `gate(0..767)` until the whole 768-row RDMA returns pushes extra tail gate work onto the critical path before `A_attn`/`B_attn` across 100 Engram layer entries; losing even `0.33 ms` of overlap per layer entry wipes out the entire `32.34 ms` proxy saving.

---

### Item #3: Overlap `dist_index` with independent lane work (A39 claim: `317.8 ms` at 50% new overlap)

**Verdict: SKIP FOR `cand-c-v5`. Real idle bubble exists, but total ceiling is too small for the concurrency risk.**

- As traced under Item #1, `index_queries_dist` is the **one** place in `dual_prefill` where a synchronous host wait actually idles the GPU (`cache_boundary` at `forward.cpp:1050` blocks Lane B during Lane A's index exchange; `pipe.turns.boundary(0)` at `forward.cpp:1977` blocks Thread 0 from launching `A_ffn` during Lane B's index exchange).
- Even so, total dual-lane `dist_index` RDMA service across the whole 409K cold run is only **`0.6356 s`** proxy (`~1.27 s` at measured `PP4096` rate), plus host pack/validate time. Refactoring `PipeTurns` and `cache_boundary` to run `dist_index` asynchronously across lanes carries high race/deadlock/fail-closed risk for a `< 0.5%` ceiling.

---

## 3. Audit of Bucket 2 (`irdma` Rank-0 Replacement, `31–80 s` Modeled Range)

### Arithmetic check
A39's Bucket 2 table ([REPORT.md:128-136](/workspace/HaloMesh-DSpine-study-20261228/lab/a39-rdma-wire-overlap-audit/REPORT.md:128-136)) matches its stated formula `ms = P * u / 1000 + X / (b * 1e6)` (`P = 16,073`, `X = 194,022,225,290 B`) to all six decimal places across all 5 cases (`S1M1`, `S1M9`, `S8M8`, `S8M72`, `cold`).

### Physical & hardware modeling flaw (CRITICAL)
The model fails a basic sanity check against measured cluster data in the exact same pinned tree ([PERF_LEDGER.md:7, 38, 44, 142](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/PERF_LEDGER.md:7)):

1. **A39's `proxy` double-counts single-slot PCIe x4 bandwidth across both ports (`2.10x` error vs live `ar_bench`):**
   - `X = 194.022 GB` is the sum of **single-directed-edge** maximum payloads. Because every AllReduce phase and AllGather sends simultaneously on **both** outgoing edges of a node, Rank 0 actually transmits **`388.044 GB`** (`2x` of `X`).
   - On `PP4096_RS_BF16AG` (`41.943 MB` single-edge `peak`, `83.886 MB` total node TX across both ports):
     - A39's `proxy` (`3.20125 GB/s` per directed edge = `6.4025 GB/s` node TX) predicts **`13.12 ms`**.
     - Live 3-node `ar_bench` measured **`27.52 ms`** ([PERF_LEDGER.md:44](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/PERF_LEDGER.md:44)), which equals **`3.048 GB/s` total node TX (`1.524 GB/s` per edge)**!
   - Why: Each node's dual-port NIC sits in a **single PCIe x4 slot** ([PERF_LEDGER.md:7, 142](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/PERF_LEDGER.md:142): *"Both nonleader E810 links negotiated PCIe Gen3 x4"*, *"53.10 Gb/s hardware Gen3 x4 ceiling"* duplex = `26.55 Gb/s` = `3.32 GB/s` total unidirectional PCIe bandwidth shared by both ports). Dividing `83.886 MB` by `3.20125 GB/s` total node TX gives **`26.22 ms`** (+ ~1.3 ms CPU reduce/`rxe` = **`27.52 ms`**).
   - At the measured `PP4096` rate (`3.048 GB/s` node TX / `1.524 GB/s` per edge), total serial cold network service is **`~127.3 s`**, not `60.7 s`.

2. **`HF/HS = 11 GB/s` per directed edge (`17.8 s` cold service -> `31.2–80.4 s` savings) is physically impossible on PCIe x4:**
   - `11 GB/s` per directed edge with both ports active requires **`22 GB/s` (`176 Gb/s`) unidirectional TX per node** (`352 Gb/s` duplex!).
   - Compare against actual Strix Halo PCIe x4 hardware ceilings:

| Hardware Regime (Dual-Port NIC in 1x PCIe x4 Slot) | Max Node TX (Both Ports) | Effective Per-Edge Rate | Modeled Cold Service (`388.04 GB` Node TX) | Feasible on Strix Halo? |
|---|---:|---:|---:|---|
| A39 `HF` / `HS` (inherited A10/A26/A31 sensitivity) | `22.0 GB/s` (`176 Gb/s`) | `11.0 GB/s` | `17.77–17.88 s` | **NO** (exceeds PCIe Gen4 x4 by `3.4x`) |
| Realistic PCIe **Gen4 x4** ceiling (all 3 nodes Gen4) | `~6.5 GB/s` (`~52 Gb/s`) | `~3.25 GB/s` | `~59.8 s` | **Only if ALL 3 nodes negotiate Gen4 x4** |
| Realistic PCIe **Gen3 x4** ceiling (current `node-1`/`node-2`) | `~3.20 GB/s` (`~25.6 Gb/s`) | `~1.60 GB/s` | `~121.4 s` | **YES** (current non-leader E810 limit) |
| Measured `ar_bench PP4096` (`rxe0/1` + `irdma` Gen3 x4) | `3.05 GB/s` (`24.4 Gb/s`) | `1.524 GB/s` | `~127.3 s` | **Measured baseline** |

3. **What Rank-0 `irdma` replacement actually buys (and what requires Gen4 x4):**
   - If `node-1` and `node-2` stay at PCIe Gen3 x4, replacing Rank 0's `rxe` with hardware `irdma` **cannot** break the `~3.20 GB/s` node TX ceiling (`~121 s` raw wire service), so pure link-serialization savings on cold prefill are small (`~6 s` before overlap).
   - Its **real** wins are: (a) eliminating Rank-0 Soft-RoCE CPU + LPDDR5X unified-memory bus contention during DualPipe GPU overlap (unmeasured, likely much larger than pure wire serialization and directly tied to the `+38.87 ms` ITL p99 regression), (b) cutting small-message decode wire latency ([PERF_LEDGER.md:116](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/PERF_LEDGER.md:116)), and (c) unlocking `~60 s` cold wire service **only if** all three nodes negotiate PCIe Gen4 x4.

---

## 4. Concrete Ranked Recommendation for `cand-c-v5`

Do not treat any of A39's five Bucket 1 items as a headline `cand-c-v5` speedup. Combined realizable cold TTFT gain across all five is `< 1–2 s` (`< 0.7%` of `290.38 s`).

| Priority | Action | Source-Verified Payoff | Recommendation |
|---:|---|---|---|
| **1** | **Non-prod DualPipe + `dist_index` timeline trace** (diagnostic part of A39 "First experiment") | Directly measures actual exposed RDMA, `rxe` DRAM contention, and `dist_index` GPU idle gaps | **DO FIRST** before writing any overlap code |
| **2** | **Bucket 2 hardware unlock (Rank-0 E810 `irdma` + investigate PCIe Gen3 -> Gen4 x4 on `node-1`/`node-2`)** | Removes `rxe` CPU/DRAM contention, cuts decode latency/ITL p99, and halves raw wire floor (`~127 s -> ~60 s`) if all 3 nodes hit Gen4 x4 | **PRIORITIZE IN OPS/HW** (owner approval required) |
| **3** | **Item #2: Owned embedding column gather** (with 2-op BF16 canonicalization + fused `expand_hc` / zero-copy gather) | Cuts `8.39 GB` (`50%` embed bytes), 100% exposed: **`~0.35–0.85 s` cold**, `~2 µs` M=1 decode, `-50` event waits | **OPTIONAL POLISH ONLY** (~1–2 h clean PR; skip if prioritizing multi-second compute/HW wins) |
| **4** | **Item #5: Dedicated `40.04 MiB` layer-20 `dist_index` staging + merged sticky-error fence** | Removes `372` fragmented gathers + `1,096` stream syncs: **`~15–50 ms` cold**, `~60 µs/step` decode, `+80–120 MiB` RAM | **OPTIONAL CLEANUP ONLY** (do only if already editing `dist_index`; enforce all 3 safety guards + `kCmdRevoke` scrub) |
| **5** | **Item #3: Async `dist_index` / relaxed `forward.cpp:1977` boundary** | `< 0.64–1.27 s` RDMA + host pack/validate ceiling for high concurrency risk | **SKIP** unless timeline trace proves multi-second `dist_index` GPU stalls |
| **6** | **Item #4: Batch 3x 256-row Engram transfers** | `32.3 ms` proxy for `+150 MiB` GPU arena and tail-overlap regression risk | **SKIP** |
| **7** | **Item #1: DualPipe producer-before-submit rewrite** | **~0 s** (mechanism already exists in `cand-c-v4b`; no 3rd lane tile exists) | **SKIP (DO NOT IMPLEMENT)** |

---

## Verification & Containment Summary

- **Verified:** `unittest` 11/11 PASS (`taskset -c 2`), `rdma_traffic_audit.py` default / `--complete` / `--eager` / `--detail layer` / all 6 `--patch` modes, independent Python recomputation of cold totals and patch deltas, exhaustive `65,536`-value BF16 bit-exact check (`127` raw mismatches -> `0` with 2-op canonicalization), line-by-line inspection of `forward.cpp`, `collectives.cpp`, `pipeline.hpp`, `engine.cpp`, `workspace.cpp`, `prefix.cpp`, `dist_index.hpp`, `loader.cpp`, `math.cpp`, `schedule.cpp`, `runtime_ops.hip`, `dspine2.cpp`, `rdma_fabric.cpp`, `reduce3.hpp`, `ar_bench.cpp`, and `PERF_LEDGER.md`.
- **Not verified:** Live hardware timeline traces, parity hashes in `hw-runs/` (intentionally untouched per strict containment), and actual `rxe` DRAM-bus slowdown under DualPipe load.
- **Containment:** Zero tracked files modified, zero writes outside `work/audit-a39-a/REPORT.md`, zero `ssh`/`scp`/`hipcc`/`hw-runs/` access.
