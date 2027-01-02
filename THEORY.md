# HaloMesh Hardware Ceilings & Architecture Theory (`THEORY.md`)

Last updated: 2026-12-23
Target cluster: 3x unified-memory `gfx1151` (AMD Strix Halo, Radeon 8060S, 40 CUs / 20 WGPs, 2.9 GHz, 32 MiB MALL, 122 GiB GTT/node) linked in a 0-hop 3-node triangle over dual-port 100GbE Intel E810-CAM2 RoCE v2 (`libibverbs`, PCIe 4.0 x4 slot).
Primary reference workload: DeepSeek-V4.1-Flash-1214 native weights (40 text layers + 3 built-in DSpark layers, 384 MXFP4 routed experts top-6 + 1 FP8 shared expert, BF16 attention/embeddings/LM head, Engram layers 1 & 14 on dedicated Drive 2).

## 1. Live Measured Hardware Ceilings (Single Node, `node-0`)

Measured on Fedora 45 Server (`7.3.10-300.fc45.x86_64`), ROCm 7.2, `multi-user.target`, ZRAM off, `ttm.pages_limit=31981568 ttm.page_pool_size=31981568`, BIOS UMA carve-out `0.50 GiB`, idle OS RAM `1.6 GiB`. Cross-compiled on dev PC with `hipcc --offload-arch=gfx1151 -O3 -DNDEBUG -lamdhip64` (median of 10 runs after warmup):

| Measurement | Measured Value | Notes |
|---|---:|---|
| Usable unified GTT memory | **122.00 GiB / node** (366 GiB cluster) | Verified via `mem_info_gtt_total`, `rocminfo`, and live `112 GiB` `hipMalloc` test |
| GPU streaming read (`hipMalloc`, 1 GiB) | **243.60 GB/s** (242.40–243.75) | 95.2% of 256 GB/s LPDDR5X-8000 peak; **730.8 GB/s** across 3 nodes |
| GPU streaming read (`hipHostMallocCoherent`, 1 GiB) | **243.03 GB/s** (242.67–243.44) | Virtually zero coherence penalty -> fast zero-copy CPU/GPU/RDMA buffers |
| GPU streaming read (`hipMallocManaged`, 1 GiB) | **243.22 GB/s** (242.84–243.66) | No XNACK on `gfx1151`; must pre-fault |
| GPU BF16 WMMA 16x16x16 peak (wave32) | **50.54 TFLOPS / node** (151.6 TFLOPS cluster) | Measured register-bound peak (`50.13–50.75`) |
| Zen 5 CPU streaming read (12 / 16 threads, 1 GiB) | **106.59 / 118.07 GB/s** | `avx512_bf16` + `avx512_vnni` present |
| Dedicated Drive 2 NVMe (`nvme0n1p1`, XFS `noatime`) | `512 B` logical & physical, `scheduler=none` | WD_BLACK SN7100 2 TB (`1.8 TB` free); `fio` IOPS/latency pending |
| 100GbE E810-CAM2 RoCE v2 (PCIe 4.0 x4) | **Pending hardware bring-up** | Slot ceiling ~63 Gbit/s (~7.88 GB/s) per direction; planning bar `>= 50 Gbit/s`, `<= 5 us` |

## 2. Verified Model Weight & Memory Budget (Per Node, 122 GiB Cap)

Audited directly from all 52 checkpoint safetensors headers (95,925 target + 2,392 DFly2 tensors):

- **Resident target backbone (`00001..00046` + `wkv`/`q_weight`/`k_weight` from `00047..00048`):** `311.25 GB` (`289.87 GiB`) total -> **`97.36 GiB` max rank** under 3-way TP (`94.57 GiB` text-only, `96.46 GiB` text + built-in DSpark without vision).
- **Engram tables (dedicated Drive 2 NVMe ONLY, never fully in RAM):** `188.83 GiB` raw across both layers (`94.42 GiB` each for layers 1 and 14; 264 B/row = 256 B E4M3 + 8 B E8M0). With balanced 3-way column sharding (8 columns/node), each node stores only **`~65.1 GiB`** in 4 KiB / 15-row aligned blocks on Drive 2.
- **DFly2 drafter (`AngelSlim/DS-V4.1-Flash-DFly2-B6`):** `8.85 GB` (`2.82 GiB` per rank). **Zero `F8_E4M3` tensors**; actual storage is BF16 dense projections + MXFP4 (`I8` + `F8_E8M0`) routed experts.
- **Packed KV + Indexer cache (exact from `dsv41_model.py:500,760-763`):**
  - Only 4 physical KV & index-K source layers (`2, 8, 14` at 2:1 compression; `20` at 1:1 compression shared through layer 39).
  - Compressed KV = `288 B/pos` (`FP4 + E4M3`), Index K = `68 B/pos` (`FP4 + E8M0`) -> **`890 B/token`** average (`113,920 B` per 128-token page; `113.85 MiB` for a 128K sequence, `~893 MiB` for a 1M sequence).
  - Sliding-window ring = `528 B/tok/layer` (`FP8 + E8M0`) x 40 layers x 128 slots = **`2.58 MiB`** per active sequence (+ `24 KiB` compressor state).
  - A **`4.0 GiB`** KV pool holds **~4.7M cached tokens** (~36 full 128K sequences).
- **In-RAM Engram Hot-Row Cache (prioritizing Layer 1):**
  - After backbone (`97.36 GiB`), optional DFly2 (`2.82 GiB`), KV pool (`4.0 GiB`), RDMA/HIP/`io_uring` workspaces (`1.5 GiB`), and API-node Tool Armor (`1.7–3.2 GiB` on Node 1 only):
    - Node 1 (API node): **~13–16 GiB** hot-row cache
    - Nodes 2 & 3: **~16–19 GiB** hot-row cache each
    - Combined across 3 balanced column-sharded nodes: **~45–54 GiB** effective Layer 1 hot cache (~43–50% of the entire Layer 1 table resident in RAM!).

## 3. Parallelism Strategy & Theoretical Performance Ceilings

### Chosen Parallelism: Full TP=3 + Balanced 3-Way Engram Sharding
1. **Routed & shared MoE experts (`inter_dim = 2304 -> 768/rank`):** Exact 3-way TP eliminates EP=3 straggler variance (`E[max]=3.22` experts on one rank at `b=1` -> +4.3 ms slowdown), shards `shared_experts` 3x into the exact same single FP32 AllReduce, and works cleanly on DSpark/DFly2's 128 experts (`128 % 3 != 0`).
2. **Attention (`o_groups = 8`, `64` heads):** Keep every 8-head output group intact; assign `(2, 3, 3)` groups per layer rotating `layer_id % 3` (or giving the API node the 2-group slice where desired) and replicate `wq_a`, `wkv`, compressor, indexer, router, and mHC so all 3 nodes stay synchronized with zero index-score AllReduce.
3. **Engram (`24` hash columns = 3 n-gram sizes x 8 heads):** Balanced 3-way column sharding `(head + ngram_idx) % 3` (8 columns = `2048` `wkv` input channels per node). Every node gets an equal mix of hot 2-grams, 3-grams, and cold 4-grams (no cold-4-gram straggler node), cuts per-node NVMe reads by **3x** on prefill bursts, and triples effective Layer 1 hot-row cache coverage.
4. **0-Hop Direct-Triangle RoCE v2 Collectives:**
   - Below crossover `P < 1.5 * B_eff * (L + C_reduce)` (~42 KiB at 50 Gbit/s, 3 us): 1-round direct write to both peers (`IBV_WR_RDMA_WRITE_WITH_IMM`, netdev MTU 9000 -> verbs `IBV_MTU_4096`, ToS `96` for DSCP 24 / PFC prio 3, pinned coherent zero-copy MRs).
   - Above crossover: 2-round ReduceScatter + AllGather (or chunked 1-round overlapped with output GEMM during prefill).
   - Distributed greedy / deterministic counter-based Gumbel-max sampling replaces the `172 KiB` logits AllGather with **12 bytes**.

### Updated Theoretical Ceilings (Using Measured `243.60 GB/s` & `50.54 TFLOPS` per Node)

Critical-rank active weight traffic at `b=1, ctx=4K` = **`6,674,338,752 B`** (`6.674 GB` / rank; `16.754 GB` unreplicated global unique weights, including the 160 BF16 attention tensors from the 1214 merge and `1.324 GB` untied LM head):

| Workload | Critical Weight + KV Read | Local Time (243.6 GB/s / 50.54 TFLOPS) | Est. RDMA (50–64 Gbps, 3–5 us) | Theoretical Ceiling (Base, No Spec) | Notes |
|---|---:|---:|---:|---:|---|
| Decode `b=1`, `ctx=4K` | `6.68 GB` | `27.44 ms` | `~0.88 ms` | **~35.3 tok/s** | +14.5% above 212 GB/s model |
| Decode `b=4`, `ctx=4K` (independent routes) | `~11.0 GB` | `~45.2 ms` | `~2.06 ms` | **~84.6 tok/s** agg (~21.2/stream) | Up to ~135 tok/s with shared routes |
| Decode `b=16`, `ctx=4K` (agentic burst) | `~26.6 GB` | `~109.2 ms` | `~5.76 ms` | **~139.2 tok/s** agg | Up to ~475 tok/s with shared routes |
| Prefill `pp512` | `~101.4 GB` / `6.16 TFLOP` | `416 ms` mem / `122 ms` compute | `~159 ms` unoverlapped | **~890–1,230 tok/s** | Overlap hides RDMA; prefix hit skips prefill |
| Prefill `pp4096` | `~101.5 GB` / `51.85 TFLOP` | `417 ms` mem / `1,026 ms` compute | `~1,263 ms` unoverlapped | **~1,790–3,990 tok/s** | Chunked RDMA overlap critical here |

### Speculative Decoding: Benchmark Built-In DSpark First, Then DFly2-B6
- **Built-in DSpark (`mtp.0..2`):** `~3.04 GB` global draft traffic (`~1.01 GB/rank` -> **`~4.1 ms`** at `243.6 GB/s`), runs full LM head **once** across 5 draft slots + tiny rank-256 Markov adjustments, trained natively for 1214.
- **DFly2-B6 (`AngelSlim/DS-V4.1-Flash-DFly2-B6`):** `~11.35 GB` global draft traffic without vocab shortlisting (runs `hidden_correction` + full LM head 5x sequentially); draft-only 32K shortlist cuts the 5 LM-head passes from `6.62 GB` to `1.68 GB`.
- Both use the same causal target verifier with transactional KV/window/compressor rollback. A learned DFly2 proposal uses one anchor and up to five drafts. Suffix matches have their own length limit.

#### DFly2 draft settings

Use the same build and settings on every rank. Point `HALOMESH_DFLY_INDEX` and `HALOMESH_DFLY_SHARD` at that rank's draft index and data. To use the faster routed expert kernel, repack an existing draft directory on the build machine and verify against the original checkpoint.

```sh
python3 ops/shard_model.py --repack-hmu2 --in-dir "$DRAFT" --out-dir "$PACKED"
python3 ops/shard_model.py --dfly2 --model-dir "$CHECKPOINT" --output-dir "$PACKED" --verify
python3 ops/dfly_vocab.py "$TRAIN" "$PACKED/fr32768.bin"
```

The vocabulary tool reads JSONL records with `split` set to `train` and integer `completion_token_ids`. For older records, pass `--tokenizer` with the matching tokenizer JSON and put the training project's `data.verify_tokenizer_parity` module on `PYTHONPATH`. Copy the resulting sorted little-endian uint32 IDs to every rank. Use the matching tokenizer and regenerate the list when the corpus changes.

- `HALOMESH_DFLY_VOCAB` selects that file for every corrected proposal, including sampled proposals. It replaces the dynamic shortlist. Leave it unset with `HALOMESH_DFLY_FULL_HEAD=1` for the full-head reference. The target always sees the full vocabulary. Include at least one ID from each original shard.
- Ranks check the list digest at startup and divide the sorted rows evenly. A 32,768-token list needs about 106.67 MiB per rank for a separate native BF16 copy. Greedy proposals compare scores in global token order. Sampling exchanges 131,072 bytes of FP32 logits per active sequence per depth across the three ranks to restore the original reduction order before filtering.
- Leave `HALOMESH_DFLY_MIN_CONFIDENCE` unset or zero. Fabric startup rejects positive thresholds because a variable verification width changed greedy output. Only the parity tests exercise early stopping.
- Filtered DFly2 sampling exchanges up to 128 candidates per shard with the shard's softmax mass. If that cannot establish the nucleus boundary, or top-k exceeds 128, the ordinary full distribution is used. RDMA errors still fail the step.

Changing shortlist membership can change the proposals and seeded samples. Rebalancing the same list preserves membership. Use `runtime_tests --dfly-head-parity` on every rank with the same list, `HALOMESH_TEST_GPU=1` and `HALOMESH_PREFILL_PINGPONG=1` to check FP32 score bytes and greedy picks against the original indexed projections. See the [runtime performance ledger](kernels/runtime/PERF_LEDGER.md) for the three-rank measurements.

## 4. Known Physics Constraints Requiring Explicit Policy Decisions
1. **CPU Tool Armor (`d1-2B`):** Measured Zen 5 CPU bandwidth (`106.6–118.1 GB/s`) + bidirectional non-causal `set` attention (`use_cache=False`) + `293 GFLOP` for a 100-token prompt make `<12 ms` physically impossible for `d1-2B` on CPU (realistic `~60–250 ms` depending on prompt length and Q8/BF16).
2. **XDNA 2 NPU Audio (`cohere-transcribe-2.0-nano`):** AIE2p hardware uses native BFP16 (8x8x8) rather than native BF16 MACs. FastFlowLM v1.0.16+ runs untouched BF16 weights on disk at 24–78x real-time in BFP16 (+0.05 pp EN WER).
