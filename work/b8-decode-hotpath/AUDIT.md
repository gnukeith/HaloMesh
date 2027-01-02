# HaloMesh `b8` Decode Hot-Path Line-by-Line Audit (`db0143ab`)

Target repo audited (read-only): `/workspace/HaloMesh-dspine2` (`feat/dspine2-b8`, HEAD `db0143ab`).
Model: DeepSeek-V4.1-Flash-1214 (40 text layers, 384 MXFP4 experts/layer top-6, 1 FP8 shared expert, 2 Engram layers at 1 & 14, 4 KV source layers at 2/8/14/20, 8 index source layers at 2/8/14/20/24/28/32/36) + `DSpine2-b8` drafter (3 stages, 128 MXFP4 experts/stage top-3, 2-hop spine, Pass-1 top-1024 + 7-step single-vocab E tail).
Hardware baseline (`THEORY.md`, `PERF_LEDGER.md`): 3x `gfx1151` (`243.60 GB/s` DRAM/rank measured, 32 MiB MALL, 20 WGPs / 40 CUs, `50.54 TFLOPS` BF16 WMMA), RoCE v2 triangle (`node-0` `rxe0/rxe1` + `node-1/2` `irdma0/irdma1`, `51.22 Gb/s` duplex, `7.41 us` min / `8.07 us` typ 64 B RTT, `22.2 us` M=1 BF16 AR, `46.49 us` M=6 BF16 1R AR, `95.8 us` M=6 FP32 2R AR).

All arithmetic below is reproduced by [hotpath_model.py](/workspace/HaloMesh/work/b8-decode-hotpath/hotpath_model.py) and tested by [test_hotpath.py](/workspace/HaloMesh/work/b8-decode-hotpath/test_hotpath.py) (11/11 `unittest` OK).

## Honest Ceiling Reality Check (Can Tier 0 Alone Hit 2x-5x?)

No. On `M=8, ctx=131,072` with correlated intra-sequence routing (`U = 25` distinct experts/layer vs `45.46` independent), one step moves `~10.6 GB/rank` (`3.75 GB` fixed trunk + `5.99 GB` routed experts + `0.04 GB` KV/indexer + `0.85-1.03 GB` DSpine2 drafter). Even at 100% of `243.60 GB/s` with zero RDMA, zero launches, and zero syncs, that raw DRAM floor is **`43.5 ms/step`** (`14.5 ms/tok` at `tau=3.0`).

- **Pure Tier 0 wins (#2-#5 below)** realistically shave **`~7.0-9.2 ms/step`** (`-11%` to `-15%` raw step time on `M=8` solo; **`~15-22%` on `M=1`**, where launch/sync/RDMA are a bigger share).
- **2x-5x lossless decode** requires combining those Tier 0 fixes with **Tier 1 speculative `tau` multiplication** (`tau 3.0 -> 5.0-7.5` tok/step via `DSpine2-b8` tuning and suffix/template hybrids). Together: `~62.6 ms / 3.0 = 20.87 ms/tok (47.9 tok/s)` drops to `~53.4 ms / 5.0 = 10.68 ms/tok (93.6 tok/s)`, and `~131 tok/s` at `tau=7.0` on structured code/edits.

## 1. Exact Itemized `b8` Decode Execution Inventory (`ctx = 131,072`)

### 1.1 Per-Step GPU Kernel Launches (Exact Code Trace)

Note on build flags: existing dev build dirs (`kernels/build/`, `kernels/runtime/build/`) compile with `-DHM_TIER1_EAGER_FUSIONS=0` (CMake default in `kernels/CMakeLists.txt:6` and `kernels/runtime/CMakeLists.txt:5`). Live V17.8+/V18.x production (`PERF_LEDGER.md`) runs with `HALOMESH_TIER1_FUSIONS=1` (requiring `-DHALOMESH_TIER1_EAGER_FUSIONS=1`). Both are shown below.

| Phase | Per-Layer (`tier1=1` / `tier1=0`) | Exact Code Sites | `M=1` (`t1=1 / t1=0`) | `M=4` (`t1=1 / t1=0`) | `M=8` (`t1=1 / t1=0`) | `M=16` (`t1=1 / t1=0`) |
|---|---|---|---:|---:|---:|---:|
| Embed + expand HC | - | `forward.cpp:1577-1595` | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |
| Engram (L1, L14) | 3 (dequant, fp8 wkv, gate) | `forward.cpp:355-369` | 6 / 6 | 6 / 6 | 6 / 6 | 6 / 6 |
| HC proj + Sinkhorn (+ pre-norm) | 2 / 4 (`M<=8`), 2 / 6 (`M>8`) + L0/L1/L14 norm | `forward.cpp:1426-1449`, `runtime_ops.hip:4832-4908` | 83 / 240 | 83 / 240 | 83 / 240 | 83 / 320 |
| Attn proj (`wq_a+wkv`, q/kv norm, rope, quant, `wq_b`) | 3 / 6 (`pair_qkv=1, M<=16`) | `forward.cpp:722-775`, `runtime_ops.hip:4924-4946` | 120 / 240 | 120 / 240 | 120 / 240 | 120 / 240 |
| Compressor (L2,8,14 `cr=2`; L20 `cr=1`) | 10-11 (`cr=2`), 8-9 (`cr=1`) | `forward.cpp:604-649,886-965` | 42 / 42 | 38 / 38 | 38 / 38 | 38 / 38 |
| Indexer Q/K + score + top-k (8 layers) | 8 + `11` (`M<10`, L2/8/14/20) or `1` (`M>=10`, L24-36) + `1` blocks on L20 | `forward.cpp:549-600`, `index.hip:496-639` | 113 / 113 | 113 / 113 | 113 / 113 | 72 / 72 |
| KV prep + `hm_sparse_mla` | `M=1`: 2 / 4; `M>1`: 2-3 / 3-5 (reuse skips 30/40 layers) | `forward.cpp:990-1180`, `runtime_ops.hip:5158-5245` | 80 / 160 | 88 / 120 | 88 / 120 | 88 / 120 |
| O proj (`unpack_fp8`, `wo_a`, `wo_b`) | 3 | `forward.cpp:1192-1208` | 120 / 120 | 120 / 120 | 120 / 120 | 120 / 120 |
| FFN (`gate_w` + MoE) | `M=1`: 4 / 5; `M=2..16` dedup: 7 / 9 | `forward.cpp:1220-1370`, `linear.hip:1351-1406,2385-2462` | 160 / 200 | 280 / 360 | 280 / 360 | 280 / 360 |
| HC post (+ fused next RMSNorm) | 2 / 2 | `forward.cpp:1485-1505`, `ops.hip:238-259` | 80 / 80 | 80 / 80 | 80 / 80 | 80 / 80 |
| Head (`head_gemv_argmax` vs GEMV+argmax) | - | `forward.cpp:1750-1775` | 1 / 2 | 1 / 2 | 1 / 2 | 1 / 2 |
| `k_signal_seq<<<1,1>>>` spin flags | 2/layer + embed + 2 Engram + head | `runtime_ops.hip:4478`, `collectives.cpp:118` | 84 / 84 | 84 / 84 | 84 / 84 | 84 / 84 |
| **Target total GPU kernels** | | | **891 / 1,289** | **1,015 / 1,405** | **1,015 / 1,405** | **974 / 1,444** |
| **DSpine2-b8 draft (`save_pred` + 3 stages + 2 hops + Pass1 + 7 tail)** | | `dspine2.cpp:945-1546`, `runtime_ops.hip:4616-4790` | **209 / 231** | **209 / 231** | **209 / 231** | **209 / 231** |
| **Combined Step GPU kernels** | | | **1,100 / 1,520** | **1,224 / 1,636** | **1,224 / 1,636** | **1,183 / 1,675** |

Key launch findings verified directly in code:
- **Zero HIP graph or CP graph coverage at `ctx = 131,072`:** `decode_shape()` (`runtime_internal.hpp:973-978`) enforces `pos + rows <= kIndexTopK (512)` and `rows in {1, 6, 8, 12, 16}`. `graph_shape()` (`forward.cpp:1380-1387`) also rejects `slots.size() > 1` and `spec_verify != (rows > 1)`. So `M=4` is never graph-captured even at `ctx = 256`, and all `M` at `ctx > 512` run 100% eager.
- **Even at `ctx = 256`, `HALOMESH_HIP_GRAPHS=1` only covers 80 middle segments** (leaving 93+ launches outside graphs, `host_dispatches = 173` at `M=1` vs `891` eager) and pads short KV to 512 keys (`PERF_LEDGER.md:201` measured `-1.8%` slowdown vs `=0`).
- **`HALOMESH_CP_GRAPH=1` is incompatible with `HALOMESH_TIER1_FUSIONS=1`** (`engine.cpp:768`) and inserts `83 * 2 = 166` extra `k_cp_transfer` D2D copy kernels (`cp_graph.cpp:102-112`) while still blocking the GPU on CPU `CpProgram::progress` (`cp_graph.cpp:118-156`) for every single layer's RDMA collective.
- **41 wasted `select_pass` launches at `M < 10` (`ctx = 131,072`):** `select_scores()` (`index.hip:626`) gates the single-launch non-cooperative streaming `select_local<512, 0, false, true>` on `p.n <= 40960 || 2*p.m >= HM_TARGET_WGPS (20)`, i.e. `M >= 10`. So `M = 1, 4, 8` fall into the 11-launch radix `select_pass` (`index.hip:496-528`) on L2, L8, L14, and L20 (+1 block pass on L20 = `+41` launches vs `M=16`).
- **84 standalone `k_signal_seq<<<1,1>>>` launches on target** (plus ~33 on DSpine2 draft) exist solely to write a 64-bit spin sequence flag into coherent memory after the producer finishes (`collectives.cpp:118`, `runtime_ops.hip:4478`).
- **`dspine2_moe_top3`** (`dspine2.cpp:79-97`) calls `hm_moe_decode_dedup_u2` without the fused `route_schedule_and_quant` kernel, paying 2 extra launches per stage (6 total) compared to target Tier-1 `M=2..16`.
- **`attention_heads<32>` under-occupancy at small `M`:** `attention.hip:395-406` and `pages.hpp:14-17` dispatch `grid = (ceil(local_heads/16), M)`, which is only `1-2` CTAs on 20 WGPs at `M=1` (zero Split-KV/FlashDecoding).

### 1.2 RDMA Collectives, Wire Sizes, and Overlap Status

Because `replicated_decode(e.w)` (`runtime_internal.hpp:1326`) holds on the target checkpoint, `hc_proj`, `wq_a`, `wkv`, `comp_wkv`, `comp_wgate`, and `gate_w` perform **0** allgathers. The active cutoff in `bf16_mode()` (`runtime_internal.hpp:112-115`) switches from 1-round to 2-round at **`in_bytes >= 65,536`**.

| Target Collective | Count | `M=1` (in / mode / est.) | `M=4` (in / mode / est.) | `M=8` (in / mode / est.) | `M=16` (in / mode / est.) |
|---|---:|---|---|---|---|
| `embed` (BF16->BF16) | 1 | 10 KiB / 1R / 22.2 us | 40 KiB / 1R / 36.7 us | 80 KiB / 2R / 67.0 us | 160 KiB / 2R / 87.8 us |
| `engram_wkv` (FP32->BF16) | 2 | 100 KiB / **2R** / 91.5 us | 400 KiB / 2R / 161.6 us | 800 KiB / 2R / 255.0 us | 1.6 MiB / 2R / 441.9 us |
| `attn_wo_b` (BF16->BF16) | 40 | 10 KiB / 1R / 22.2 us | 40 KiB / 1R / 36.7 us | 80 KiB / **2R** / 67.0 us | 160 KiB / 2R / 87.8 us |
| `moe_ffn` (FP32->BF16) | 40 | 20 KiB / 1R / 27.0 us | 80 KiB / **2R** / 86.8 us | 160 KiB / 2R / 105.5 us | 320 KiB / 2R / 142.9 us |
| `head_inline_pick` (greedy) | 1 | 6 B / inline / 12.1 us | 24 B / inline / 12.1 us | 48 B / inline / 12.1 us | 96 B / inline / 12.1 us |
| **Target total** | **84** | **1.34 MB/link, 2.19 ms** | **3.73 MB/link, 5.31 ms** | **6.34 MB/link, 7.49 ms** | **12.67 MB/link, 10.21 ms** |

Note on `M=6` transition cliffs: `moe_ffn` crosses to 2-round at **`M >= 4`**, `attn_wo_b` crosses to 2-round at **`M >= 7`**, and `engram_wkv` (`25,600` FP32 elems/row = `102,400 B`) is **already 2-round at `M=1`**.

**Compute + RDMA overlap is 0% active during decode:**
- `forward.cpp:1417` passes non-null `direct = &result` to `OutputReduction::finish()` (`collectives.cpp:395-434`). When `direct != nullptr` and `e.pipe == nullptr` (`split_prefill` requires `kind == 1` prefill, `runtime_internal.hpp:1411`), `finish()` executes `sync_producer()` -> synchronous blocking `hm_rdma_engine_allreduce()` on the calling thread before the next GPU kernel is even queued.
- Even `k_hc_post_collapse_rmsnorm_bf16` waits for RDMA to complete.
- The **only** real CPU/RDMA + GPU overlap on the decode hot path is in `dspine2_draft_batch()` (`dspine2.cpp:1327-1340`), which runs `tail_hoist_norm + paired GU_h` (`35.4 MB` weights) on GPU while CPU executes Pass-1 `allgather_equal_bytes` + radix merge.

**`DSpine2-b8` draft step collectives (`bs=1`, full `K=7` tail = 41 collectives, `1.89 ms` RDMA):**
- `save_predecessor` (`dspine2.cpp:945-1068`): 2 FP32->BF16 AR (`aux_up`, batched 3x `swa_wkv`).
- Entry (`dspine2.cpp:1138-1185`): 2 FP32->BF16 AR (`eh_proj+ctx_down`, batched 7x `ctx_up`; `embed_from_core` skips 1 AR when all tokens hit Core-8192).
- 3 backbone stages (`dspine2.cpp:1220-1289`): 3 attn AR + 3 MoE AR = 6 AR.
- 2 spine hops (`dspine2.cpp:151-285`): 2 `read_up` AR + 2 `core_head` `allgather_equal_bytes` (with D2H + CPU radix merge + H2D!) + 2 `spine_pfx_qkv` AR + 2 `write_projs` AR = 8 collectives.
- Pass-1 head (`dspine2.cpp:1306-1435`): 1 `allgather_equal_bytes` (`64 KiB` local / `192 KiB` gathered) + 1 inline agree (+1 extra if sampled & `min_cum_prob > 0`).
- **Tail loop `j=1..7` (`dspine2.cpp:1451-1546`): 7 x (1 `tail_down` FP32->BF16 AR + 1 `cand_score_shard` `F32HostReduction` AR + 1 `exchange_inline` agree) = 21 sequential host-GPU-RDMA round-trips.**

### 1.3 Host-Device Syncs & CPU Stalls Inside One Decode + Draft Step

- **117 `sync_producer()` spin-syncs** (`collectives.cpp:112-135`): 84 on target (`1` embed + `2` Engram + `40` attn + `40` MoE + `1` head `readback_args`) + 33 on `DSpine2-b8` (`2` save_pred + `2` entry + `6` stages + `8` spine + `1` Pass-1 + `14` tail). Each launches `k_signal_seq<<<1,1>>>` and CPU spin-polls coherent memory (20 ms timeout fallback to `hipStreamSynchronize`).
- **2 unconditional `hipStreamSynchronize()` calls** per step inside `check_device_error()` (`collectives.cpp:964-975`, called at `forward.cpp:2420` after target and `forward.cpp:2466` after draft).
- **5 pageable stack `hipMemcpyAsync` H2D calls** per step (`forward.cpp:2353-2369`: `pos`, `tok`, `kind`, `erow`, `valid` from `std::array` on the stack, risking synchronous driver staging!).
- **2 extra D2D `hipMemcpyAsync` pairs** inside `apply_engram()` (`forward.cpp:369` uses `allreduce_f32_to_bf16` instead of direct `OutputReduction`, copying `tmp_f32 -> c.tx` and `c.result -> eng_kv_bf16`; `1.6 MiB` each way at `M=16`).
- **CPU radix merges & host D2H/H2D round-trips** inside `dspine2_allgather_topk` (`dspine2.cpp:29-62`, called 3 times per draft step) plus bulk H2D upload of `dspine2_step_ids` (`dspine2.cpp:1443`).
- **Sampled unfiltered verification** (`forward.cpp:1810-2040`) avoids 517 KB/row logit gathers via sharded GPU kernels, but adds up to 3 extra `sync_producer()` + `exchange_inline()` rounds per step. Filtered sampling (`top_k`/`top_p`) falls back to `gather_full_logits_batch_owned` (`M * 517 KB`) + parallel CPU `ExpPool` `build_distribution` + `cyclic_verify_exchange`.

### 1.4 Active DRAM Bytes Read per Rank (`ctx = 131,072`) & Byte-Anchor Reconciliation

Exact byte math from `ops/shard_model.py:1010-1415,3492-3560` and `loader.cpp:230-390,1150-1260,1676-1715`:
- **Routed expert (3-rank sum):** `17,694,720 B` (MXFP4 `I8`) + `1,105,920 B` (`E8M0` scales) = **`18,800,640 B`** (exact 0-byte match to prompt anchor; `6,266,880 B/rank` raw, **`~5.99 MB/rank`** with `HMU2` 2-bit scales!).
- **Fixed trunk (3-rank sum):** `sharded_1x (11,110,041,600 B) + 3 * replicated_1x (1,132,214,720 B)` = **`14,506,685,760 B`** (`-1,596,416 B` = **0.011%** vs prompt anchor `14,505,089,344 B`; cause of 1.60 MB gap not confirmed without reading the live `.hmidx` manifest).
- **DSpine2-b8 precomputed VRAM caches (`dspine2.cpp:745-755`):** `tail_gu_e_cache` (`129,280 x 2 x 1,728 x 2` = **`893.58 MB` on rank 0**, `split32(5120) = (1728, 1696, 1696)` verified in `math.cpp:19-22`), `core_embed_rep` (`83.89 MB/rank`), `tail_gu_h` (`35.4 MB/rank`), `core_head_bal` (`~28 MB/rank`). Only 1 row (`6,912 B`) of `tail_gu_e_cache` is read per tail step, so VRAM impact is huge (~2.68 GB cluster) while per-step DRAM impact is tiny.
- **131K KV pool & indexer:** Total compressed KV for one 131K seq = `116.65 MB`. Indexer keys read cold per step across 8 replicated source layers (`3 x 65,536 + 131,072 + 4 x 16,384` x `68 B`) = **`26.74 MB/rank`**. Unpacked attention KV (`640 x 512 x 2 B`) = `655 KB/layer`; `UnpackedRows::update` (`workspace.cpp:9-13`) rebuilds on 10 layers (`0,1,2,8,14,20,24,28,32,36`) and reuses on 30 layers.
- **Engram async NVMe (`layers 1 & 14`):** `8 cols/rank x M rows x 264 B` (`4 KiB` `O_DIRECT` page on Layer 1/14 hot-cache miss). Measured Drive 2 median latency is `227-229 us` (`PERF_LEDGER.md:65`), largely hidden behind Layer 0 and Layers 2..13!

### 1.5 Already Compressed vs Uncompressed Weight Traffic in `b8`

| Category | 3-Rank Raw Bytes | Current `b8` Format | Status |
|---|---:|---|---|
| BF16 attention (`wq_a, wkv, wq_b, wo_b`), `comp_wkv/wgate`, `idx_wk`, `gate_w`, `head`, DSpine2 BF16 dense (`aux, swa, entry, spine, tail_h/down, core_head`) | `10.82 GB` trunk + `~1.92 GB` DSpine2 | **`HMZ3` (`zipserv3b_bf16`)** (`shard_model.py:3492-3560`, `loader.cpp:1676`) | **Already compressed** (~70% typ.) |
| Routed expert `E8M0` scales (40 target + 3 MTP layers) | `1.106 MB/expert` | **`HMU2` (`ue8m0_2bit`)** (`loader.cpp:1157-1205`) | **Already compressed** (~25.5%) |
| Routed expert `MXFP4` (`I8`) nibbles | `17.695 MB/expert` | Raw 4-bit `I8` | Uncompressed (no entropy coding) |
| **`wo_a` + `shared_experts` (40L) + `engram.wkv` (2L) + `idx_wq_b` (8L)** | **`3.201 GB`** | **Raw `F8_E4M3` + `E8M0`** | **Untapped!** (`PERF_LEDGER.md:274` notes an assumed `15.5% HMF8` that is NOT in `loader.cpp`/`shard_model.py`!) |
| **DSpine2 `mtp.0..2.attn.*` + `shared_experts`** | **`486.5 MB`** | **Raw `F8_E4M3` + `E8M0`** (`loader.cpp:304-316`) | **Untapped!** |
| **`hc_attn_fn` + `hc_ffn_fn` (replicated 3x, 80+6 tensors)** | **`472.3 MB`** trunk + **`11.8 MB`** DSpine2 | **Raw `FP32`** | **Untapped!** (4-byte floats, exponent entropy low) |
| `idx_wproj` (8L, `32x5120`), `embed.weight` (1 row/tok read), norms | `11.3 MB` (+ `1.32 GB` embed cold) | Raw `BF16` (`_zip3_eligible` skips `rows<64` and `embed`) | Tiny decode impact |

## 2. Executable Step-Time Decomposition (`ctx = 131,072`, `Tier1 = ON`, V14-Calibrated RDMA)

From [hotpath_model.py](/workspace/HaloMesh/work/b8-decode-hotpath/hotpath_model.py) (`dram_eff = 0.88` of `243.60 GB/s`, `zip3_ratio = 0.70`, `hmu2_scale_ratio = 0.255`, `launch_us = 2.5 us`, `sync_us = 4.5 us`, `stream_sync_us = 18.0 us` sensitivity defaults; `M=8 corr=0.55` reflects intra-sequence speculative draft routing correlation):

| Scenario | (a) Shared DRAM | (b) Routed MoE DRAM | (c) 131K KV+Idx DRAM | (d) Target RDMA | (e) Launch+Sync Target | (f) Drafter (`DRAM / RDMA / ovh`) | **Total Step** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M=1` indep (`U=6.0`) | 17.51 ms | 6.71 ms | 0.13 ms | 2.19 ms | 2.62 ms | 7.39 ms (`4.81 / 1.89 / 0.69`) | **36.55 ms** |
| `M=4` indep (`U=23.4`) | 17.51 ms | 26.21 ms | 0.15 ms | 5.31 ms | 2.93 ms | 7.39 ms (`4.81 / 1.89 / 0.69`) | **59.51 ms** |
| `M=8` indep (`U=45.5`) | 17.51 ms | 50.83 ms | 0.17 ms | 7.49 ms | 2.93 ms | 7.39 ms (`4.81 / 1.89 / 0.69`) | **86.32 ms** |
| `M=16` indep (`U=85.5`) | 17.51 ms | 95.63 ms | 0.38 ms | 10.21 ms | 2.83 ms | 7.39 ms (`4.81 / 1.89 / 0.69`) | **133.95 ms** |
| **`M=8` spec (`corr=0.55, U=25.0`)** | **17.51 ms** | **27.95 ms** | **0.17 ms** | **7.49 ms** | **2.93 ms** | **6.56 ms (`3.98 / 1.89 / 0.69`)** | **62.61 ms** |

Sanity calibration against `PERF_LEDGER.md`:
- `f_drafter_total` predicts `6.56-7.39 ms` vs measured DSpark `7.50 ms` (`PERF_LEDGER.md:270`).
- `M=1` BF16 attn AR predicts `22.19 us` (`0.888 ms` / 40L) vs measured `21.38-23.06 us` (`0.92 ms`).
- `M=6` FP32 MoE AR is bracketed cleanly (`M=4`: `86.8 us`, `M=8`: `105.5 us`) around measured `95.8 us`.
- `M=1` target-only prediction (`29.16 ms`) sits below live V15.1 `M=1` non-spec (`44.9 ms`, `PERF_LEDGER.md:221`), showing `M=1` hits far lower than 88% DRAM efficiency (~51% of raw weight floor in V15.1) due to unbatched GEMV/low-CU attention/rxe CPU contention.

## 3. Specialized Engine Cross-Check (Verified Primary Sources)

| Engine / Paper | Relevant Mechanism | Tier | Transferability to `3x gfx1151` `b8` | Counter-Evidence / Failure Mode |
|---|---|---|---|---|
| **DeepInfer** (`github.com/deepseek-ai/DeepInfer`) | **DSpark** confidence-scheduled variable-length MTP verification (`DEEPINFER_ENABLE_MTP_VARLEN=1`) | Tier 1 | Direct match: `b8` added `min_cum_prob` early-stop (`dspine2.cpp:1360-1415`), and can extend variable-length verification to reject-free dynamic `K` per slot. | Uncalibrated confidence thresholds stop too early and cut `tau`, hurting net tok/s. |
| **FlashMLA** (`github.com/deepseek-ai/FlashMLA`) | Token-level sparse decode via `indices` + Split-KV scheduling (`get_mla_metadata`, `B_TOPK` chunking + online LSE reduction) | Tier 0 | Directly addresses `attention_heads<32>` launching only `1-2` CTAs on 20 WGPs at `M=1..4`. | At `131K`, `b8` attention already reads only 640 keys (`0.17 ms` DRAM), so Split-KV helps `M=1` latency slightly but won't move `M=8` heavily. |
| **SGLang** (`LiteTopK` arXiv, `FlashTopK`) | Fused sample-filter-select top-k avoiding full score matrix HBM materialization (up to `1.49x` prefill at 1M ctx) | Tier 0 | Eliminates `select_pass` 6-pass HBM/MALL churn and 41 extra launches on `L2/8/14/20` at `M < 10`. | LiteTopK uses score sampling/filtering; must keep exact deterministic fallback or verify 100% lossless parity with `b8`'s exact top-512! |
| **ZipServ / DFloat11** (ASPLOS / NeurIPS, `HPMLL/ZipServ_ASPLOS26`, `LeanModels/DFloat11`) | Branch-free triple-bitmap lossless exponent compression (`~70%` size, bit-exact BF16 decode, `1.22x` end-to-end) | Tier 0 | `b8` already uses `HMZ3` on BF16! The exact same exponent-entropy principle applies untouched to **`3.69 GB` raw FP8 + `484 MB` raw FP32 `hc_fn`** (currently uncompressed). | Must keep branch-free fixed-width metadata to avoid wave32 divergence or VGPR > 96 spills on `gfx1151` (`PERF_LEDGER.md:315` saw `+2-12%` regressions when over-hoisting). |
| **ROCm / AITER** (`github.com/ROCm/aiter`) | 2-stage fused MXFP4/W4A4 MoE (`FlyDSL`) + warning that `AITER_MXFP4_MXFP4` triggers corruption inside HIP graph capture | Tier 0 | Validates keeping `b8`'s custom wave32 `dedup_moe_u2` instead of importing AITER CDNA assembly (`gfx942/950`), and flags validating graph-captured MXFP4 scratch buffer lifetimes closely. | Upstream `gfx1151` is marked Experimental; CDNA MFMA/FP8 kernels don't port to RDNA 3.5 WMMA. |
| **llama.cpp** (`github.com/ggml-org/llama.cpp`) | Native MTP (`--spec-type draft-mtp`) and explicit unroll/tiling for `gfx1151` HIP + noting greedy spec divergence traps | Tier 1 | Reinforces `b8`'s strict bit-exact verification discipline (never relax parity tolerances for draft speed). | General-purpose GGML lacks halo-mesh 0-hop RoCE collectives and 3-rank sharded sampling. |

## 4. `PERF_LEDGER.md` Status: Already Done vs Truly Untapped

**Already done (do NOT retry):**
- `HMZ3` on eligible BF16 dense + `HMU2` 2-bit scales on routed experts (V16/V17).
- K-stagger anti-camping on BF16/HMZ3/FP8 decode projections (`3f859350`, up to `1.82x` kernel speedup).
- `Tier-1` eager fusions (`F1a`..`F6`, `M=9..16` HC+Sinkhorn & dedup, `dcbce18d` R=8 HC prefill, `357a5d69`).
- Sharded GPU unfiltered speculative sampling (`5be6f625`, replaced 517 KB/row gathers with `<=96 B` inline exchanges) + `ExpPool` parallel filtered CPU distribution (`03654346`).
- Non-cooperative `select_local<512, 0>` replacing deadlocking cooperative launch (`06babc62`).
- Deferred DSpark / suffix priority (`540a3e7b`) + 100% lossless suffix matching (`big_edit128` 143 tok/s, solo edit 193.5 tok/s).
- Rejected dead ends: 80-segment fixed-512-padded `HALOMESH_HIP_GRAPHS=1` (`-1.8%`), `grouped_moe` 128-thread/LDS-LUT/slc-bypass, `W2 BN=128` at `Rows=64`, `Pair128` in `dense.hip`, `persistent_prefill<128>` for `hm_zip3` BF16 out, RDMA Phase-1 chunk staggering on `rxe`.

**Truly untapped in `b8` (`db0143ab`):**
1. Raising `DSpine2-b8` acceptance `tau` on chat/code (live ledger still benchmarks DSpark `2.4-3.1`; `DSpine2-b8` itself is brand new and untuned on real user traces).
2. Lifting `decode_shape()`'s 512-token cap + removing 84 `k_signal_seq<<<1,1>>>` launches, 2 `hipStreamSynchronize()`, pageable stack H2Ds, and serialized RDMA `OutputReduction::finish()`.
3. Extending `select_local<512, 0, false, true>` from `M >= 10` down to `M >= 1` at `131K` (cuts 41 kernel launches/step!) + fusing `dedup_project` / `dedup_shared_long` + `dspine2_moe_top3` fused `route_schedule_and_quant`.
4. Collapsing `DSpine2-b8`'s 21-round-trip sequential tail loop (`j=1..7`) + fixing `k_dspine2_cand_score_shard` wasting 2/3 of launched waves + eliminating `894 MB/rank` `tail_gu_e_cache` if unneeded under tight KV caps.
5. Implementing actual lossless `HMF8` on `3.69 GB` raw FP8 (`wo_a`, `shared_experts`, `idx_wq_b`, MTP attn) + lossless exponent pack on `484 MB` raw FP32 `hc_fn`.

*(Separate Tier-B Hardware Unlock, requires owner approval: replacing `node-0`'s temporary `rxe` bridge + Gen3x4 links with hardware E810 Gen4x4 NICs to cut the `95.8 us` FP32 2R collective latency and eliminate CPU/DRAM contention.)*

## 5. Ranked Top 5 Concrete Lossless Breakthroughs (Wall-ms Saved per Committed Token)

Ranked on the `M=8, ctx=131,072, corr=0.55, tau=3.0` baseline (`62.61 ms/step`, **`20.87 ms/tok`** = `47.9 tok/s`):

| Rank | Tier | ms/tok Saved | % of Baseline | Step Saved | Change & Exact `file:line` Targets | Smallest Diagnostic Proof Test |
|---:|---|---:|---:|---:|---|---|
| **#1** | **Tier 1** | **8.35 ms/tok** | **40.00%** | 0.00 ms *(amortizes whole step)* | **Raise lossless acceptance `tau` 3.0 -> 5.0** via real-trace-tuned `DSpine2-b8` weights + calibrated `HALOMESH_DSPINE2_MIN_CUM_PROB` + hybrid suffix/template cascade. Targets: [spec.cpp:1049-1110](/workspace/HaloMesh-dspine2/kernels/runtime/src/spec.cpp:1049), [dspine2.cpp:1346-1445](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:1346). | `eval9` matched A/B (greedy + `temp=0.6`, 3-rank parity = exact), logging emitted `tok/step` histogram and `wall_ms/committed_tok` across chat, code, and agentic edits. |
| **#2** | **Tier 0** | **1.23 ms/tok** | **5.87%** | **3.68 ms** | **Lift 512-token HIP graph cap + cut 84 `k_signal_seq` launches & pageable H2Ds + overlap RDMA post/reduce.** Parameterize graph KV width (`>512` via dynamic indirection pointer), fuse spin-flag write into producer epilogue (or AQL signal), pin `pos/tok/kind/erow/valid`, replace `check_device_error` `hipStreamSynchronize` with coherent read, and pipeline `hc_post`/norm overlap with RDMA. Targets: [runtime_internal.hpp:973-978](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_internal.hpp:973), [forward.cpp:1460-1495](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:1460), [forward.cpp:2353-2371](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:2353), [collectives.cpp:112-135,395-434,964-975](/workspace/HaloMesh-dspine2/kernels/runtime/src/collectives.cpp:395), [cp_graph.cpp:99-179](/workspace/HaloMesh-dspine2/kernels/runtime/src/cp_graph.cpp:99). | `ar_bench --payload-bytes 122880 --mode prefill_rs_bf16_ag --iters 200` (measure post-vs-overlap delta) + `eval9` solo `M=1` & `M=8` at `ctx=131K` (exact greedy SHA-256 parity). |
| **#3** | **Tier 0** | **1.07 ms/tok** | **5.12%** | **3.20 ms** | **Fuse MoE `dedup_project` + `shared_long` & lift `select_local<512,0>` gate from `M>=10` to `M>=1` at 131K + tune MoE DRAM BW 88%->94%.** Cuts 41 `select_pass` launches at `M < 10`, cuts 80 MoE launches/step, and attacks the largest single bucket (`27.95 ms` corr / `50.83 ms` indep at `M=8`). Targets: [index.hip:626-639](/workspace/HaloMesh-dspine2/kernels/hip/index.hip:626), [linear.hip:2418-2462](/workspace/HaloMesh-dspine2/kernels/hip/linear.hip:2418), [attention.hip:395-406](/workspace/HaloMesh-dspine2/kernels/hip/attention.hip:395). | `halomesh_kernel_bench --v16 --u2 --cold --gate` on `dedup_moe_u2 M=1,6,8,16` and `select_scores M=1,8 N=65536,131072` (exact `max_abs = 0` parity, ABBA `n=10`). |
| **#4** | **Tier 0** | **0.44 ms/tok** | **2.08%** | **1.30 ms** *(up to ~2.5 ms if tail evicts MALL)* | **Collapse `DSpine2-b8` 21-round-trip tail loop + early-stop + device-side pick.** Fuse `tail_step_act` + `tail_down_proj` + `rms_align` + `cand_score_shard`, compact local candidate IDs before launch (stopping 2/3 dead waves in `k_dspine2_cand_score_shard`), switch `dspine2_moe_top3` to fused `route_schedule_and_quant`, and tune `min_cum_prob` to average `<= 3.5` tail steps instead of 7. Targets: [dspine2.cpp:79-97,1451-1546](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:1451), [runtime_ops.hip:4447-4475](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_ops.hip:4447). | `halomesh_kernel_bench` micro-test on `dspine2_cand_score_shard` + `eval9` draft-only timing (`dspine2_tail_steps` histogram vs `tau` & `wall_ms/tok`, exact parity on greedy + sampled). |
| **#5** | **Tier 0** | **0.35 ms/tok** | **1.67%** | **1.05 ms** | **Implement lossless `HMF8` on raw `FP8` (`3.69 GB`: `wo_a`, `shared_experts`, `idx_wq_b`, MTP attn) + lossless exponent-packed `FP32` `hc_fn` (`484 MB`).** Directly lowers the immovable DRAM floor on every single step (`M=1..16`). Targets: [shard_model.py:3492-3560](/workspace/HaloMesh-dspine2/ops/shard_model.py:3492), [loader.cpp:1676-1715](/workspace/HaloMesh-dspine2/kernels/runtime/src/loader.cpp:1676), [linear.hip:2640-2726](/workspace/HaloMesh-dspine2/kernels/hip/linear.hip:2640). | Offline round-trip SHA-256 check on the real `b8` checkpoint shards (measure true entropy ratio first!) + `halomesh_kernel_bench --cold --gate` proving faster decode than raw FP8 (`max_abs = 0`). |

*Note on non-additivity:* #2 and #4 partially overlap on draft-phase syncs; #2's async RDMA overlap also relieves part of #3's contention. Combined Tier 0 step reduction is conservatively **`~7.0-9.2 ms/step`** (`62.6 -> ~53.4-55.6 ms`). Also note under *independent* multi-user `M=8` (`U=45.5`, `b_moe = 50.83 ms`), #3 moves ahead of #2.

## Verification & Reproducibility

- Executed: `python3 -m unittest -v test_hotpath.py` -> **11/11 PASS** (`0.001 s`).
- Executed mutation checks (RDMA cutoff `65536 -> 131072`, routed expert bytes `-1 B`) -> both caught cleanly by `test_hotpath.py`.
- Generated: [model_output.json](/workspace/HaloMesh/work/b8-decode-hotpath/model_output.json).
- Zero GPU/HIP/Cargo builds executed; zero edits to `/workspace/HaloMesh-dspine2` or tracked files in this worktree.

## Unverified Items (Require Cluster / Real `.hmidx` Access)

1. Exact cause of the `-1,596,416 B` (`0.011%`) difference between our calculated 3-rank trunk sum (`14,506,685,760 B`) and the brief's `14,505,089,344 B` anchor (needs live `.hmidx` tensor listing).
2. True measured `HMZ3` compression ratio per tensor and true `FP8`/`FP32 hc_fn` entropy compressibility on the actual `b8` shards on the cluster.
3. True `DSpine2-b8` `tau` and `U` (distinct target experts/layer) on live 3-node chat/code prompts (`PERF_LEDGER.md` only logs DSpark/DFly2 to date).
4. Actual `tail_down_proj` 32 MiB MALL hit rate during the 7-step tail loop and real `launch_us` / `sync_us` micro-overhead on `gfx1151`.
