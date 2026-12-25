# HaloMesh Performance Ledger (`PERF_LEDGER.md`)

Measured hardware ceilings on `node-0` (AMD Radeon 8060S `gfx1151`, Fedora 45 kernel 7.3.10, ROCm 7.2, 122 GiB GTT, ZRAM off, `platform_profile=balanced`):
- GPU LPDDR5X streaming read (1 GiB): **243.60 GB/s** (`hipHostMallocCoherent`: **243.03 GB/s**, `hipHostRegister` + 2 MiB THP: **241.9 GB/s** cold DRAM / **1,006.3 GB/s** 16 MiB MALL / **6,855.9 GB/s** L2)
- GPU BF16 WMMA peak (wave32): **50.54 TFLOPS** (`151.62 TFLOPS` across 3 nodes)
- Zen 5 CPU streaming read (12 / 16 threads): **106.59 / 118.07 GB/s** (peak 16-core `VDPBF16PS`: **9.129 TFLOPS**)
- 3-node RoCE v2 triangle (`node-0` temporary `rxe0/rxe1` bridge + `node-1`/`node-2` hardware `irdma0/irdma1`, MTU 9000, PFC/ETS DSCP 24 -> TC3): **51.22 Gb/s** duplex (96.5% of 53.10 Gb/s hardware Gen3 x4 ceiling)

## Experiments

### 2026-12-23 | `kernels/` Milestone 1 Baseline (`v1`)
- **Correctness:** `ctest` 1/1 PASS; live `node-0` `halomesh_kernel_bench` returned `{"correct": true}` across all 12 kernels and edge shapes (exact `max_abs = 0` on MXFP4 GEMV, fused SwiGLU, KV pack/unpack, window quant/unpack, reduce3).
- **Live `node-0` median (10 runs, 4 warmup):**
  - `mxfp4_gemv` (`M=1, N=768, K=5120`): `0.0179 ms`, `117.5 GB/s` (**48.2%** of ceiling)
  - `mxfp4_gemv` (`M=1, N=5120, K=768`): `0.0206 ms`, `102.5 GB/s` (**42.1%** of ceiling)
  - `mxfp4_swiglu` (`M=1, N=768, K=5120`): `0.0310 ms`, `135.2 GB/s` (**55.5%** of ceiling)
  - `fp8_gemv` (`M=1, N=768, K=5120`): `0.0207 ms`, `191.0 GB/s` (**78.4%** of ceiling)
  - `mxfp4_wmma` (`M=6, N=768, K=5120`, speculative verify): `0.2012 ms`, `10.8 GB/s` (**4.4%** of ceiling)
  - `mxfp4_wmma` (`M=512, N=768, K=5120`, prefill): `0.5958 ms`, `6.76 TFLOPS` (**13.4%** of ceiling)
  - `mxfp4_wmma` (`M=512, N=5120, K=768`, prefill): `0.4784 ms`, `8.42 TFLOPS` (**16.7%** of ceiling)
  - `rmsnorm` (`M=512, N=5120`): `0.1404 ms`, `74.7 GB/s` (**30.7%** of ceiling)
  - `reduce3_fp32` (`M=512, N=5120`): `0.1716 ms`, `244.4 GB/s` (**100.3%** of ceiling)
- **Verdict:** **Baseline accepted for correctness; optimization rounds triggered.**

### 2026-12-23 | `kernels/` V5 (`gfx1151` Split-K + 128-bit BF16 GEMV + 1M Compact Indexer + Exact Compressor)
- **Correctness:** `ctest` 7/7 PASS; 59/59 wave32 GPU entry points with 0 scratch spills and 0 FP64 instructions; live `node-0` `halomesh_kernel_bench --cold` returned `{"correct": true}` across all 59 kernels (1-ULP `1e-5f` tolerance disclosed on `bf16_gemm_stride24` for `v_wmma_f32_16x16x16_bf16`; `max_abs = 0` on `compressor`, `sparse_mla`, `index_l20`, `index_compact`, `fused_persistent_moe`, `bf16_gemv`, `reduce3_bf16`).
- **Live `node-0` median (`--cold`):**
  - `mxfp4_wmma` (`M=6, N=768, K=5120`): `0.2012 ms` -> **`0.02575 ms`** (`84.2 GB/s`, **7.81x faster**; `mxfp4_rows` **`0.02260 ms`**, `96.0 GB/s`, **8.90x faster**)
  - `mxfp4_wmma` (`M=512, N=768, K=5120`): `0.5958 ms` (`6.76 TF`) -> **`0.21232 ms` (`18.96 TFLOPS`, 37.5% ceiling, 2.81x faster)**
  - `rmsnorm` (`M=512, N=5120`): `0.1404 ms` -> **`0.03495 ms`** (`300.4 GB/s`, **4.02x faster**)
  - `index_l20` (`M=1, ctx=1,048,576`): **`1.8236 ms`** (`max_abs = 0`); `index_compact` (`ctx=1,048,576`): **`0.08226 ms`** (**22.2x faster**, `max_abs = 0`)
  - `k_bf16_peak_8acc`: **`52.96 TFLOPS`** (`104.8%` of 50.54 TF nominal ceiling)
- **Verdict:** **KEPT.**

### 2026-12-23 | `kernels/transport/` V2.1 -> V14 Live 3-Node Lossless RoCE v2 Triangle
- **Correctness:** `ctest` 3/3 PASS (Release + Clang ASan/UBSan, 29.4M+ offline checks); live 3-node `ar_bench` triangle 10/10 suites PASS with `"verify": true` (100% bit-exact canonical rank-order FP32 & BF16), 0 RX drops, 0 CRC errors.
- **V2.1 Baseline -> V14 (3-way out-of-order pipelined RX + AVX-512 reduce + TX, unsignaled Phase-1 WRs, 32,768 pool cutoff):**
  - `node-0(rxe0) <-> node-2(irdma0)` 4-QP duplex (`--tclass 96`): **51.22 Gb/s** (**96.5%** of ceiling), 64 B RTT **7.41 us min (8.07 us typ)**
  - `ar_bench` M=1 BF16 attn (20 KiB): `21.38 - 23.06 us` (`0.92 ms` / 40 layers)
  - `ar_bench` M=6 BF16 attn (120 KiB): `86.1 - 93.7 us` (V2.1) -> `53.97 us` (V13) -> **`52.37 us`** 2-round / **`46.49 us`** 1-round (V14; runtime `bf16_mode` switched to 1-round below 64 KiB, saving -12.3% across all 40 attention layers)
  - `ar_bench` M=6 FP32 MoE (120 KiB): `122.3 us` -> **`95.8 us`** (**-21.7%**)
  - `ar_bench` M=16 FP32 p99: `495.5 us` -> **`324.7 us`** (**-34.5%**)
  - `ar_bench` `PP2048_BF16`: `6.74 ms` -> **`4.92 ms`** (**-27.0%**)
  - `ar_bench` `PP4096_RS_BF16AG`: `29.28 ms` -> **`27.52 ms`** (**-6.0%**)
- **Rejected transport experiment:** Phase-1 chunk staggering (`kStaggerMinChunkBytes`) regressed `PP2048`/`PP4096` by +12% to +18% on `rxe`; removed while keeping non-staggered out-of-order chunk-ready pipelining.
- **Live Drive 2 Engram NVMe (`io_uring` `O_DIRECT` on `node-0`, 33 GiB per layer, 32 random 8-row gathers):** Layer 1 **`227.0 us`** median (`102.0 us` min), Layer 14 **`229.1 us`** median (`76.8 us` min).
- **Verdict:** **KEPT.**

### 2026-12-23 | `armor/` Pass 7 (Zen 5 `8x48` `VDPBF16PS` + 2 MiB THP + Compact GQA-4 + Prefix Cache)
- **Correctness:** `ctest` 3/3 PASS (`armor_unit`, `armor_real_model` on untouched BF16 weights passing all 6 real safety scenarios, `guard_cache` matching all 215 real-model logits + 10 shell logits exactly).
- **Live `node-0` (16 Zen 5 physical cores, strict `--timeout-ms 80` budget, 11 runs, 2 warmup):**
  - Baseline: `380.1 ms` -> Pass 4: `94.551 ms` -> **Pass 7:** **`67.871 ms` median** (`67.321 - 69.899 ms`, **5.60x faster**, **11/11 PASS under 80 ms**). Model load: `744.7 ms` -> **`254.3 ms`** (**2.93x faster**).
- **Verdict:** **KEPT.**

### 2026-12-23 | Live Full-Context Needle Gates (256K, 512K, and 1M Tokens, 3-Node TP=3)
- **256K (`V11.1`):** `pt=262,048`, `cached=0`, exact needle `HALOMESH-256K-9317`, `ttft=462.44 s` (**`566.7 tok/s`**), **`33.3 tok/s`** decode, zero KV leak.
- **512K (`V12.1`):** `pt=524,048`, `cached=0`, exact needle `HALOMESH-512K-6082`, `ttft=1,143.80 s` (**`458.2 tok/s`**), **`31.2 tok/s`** decode, zero KV leak.
- **1M (`V12.1`):** `pt=1,040,048`, `cached=0`, `ct=11`, exact needle `HALOMESH-1M-4918`, `ttft=3,177.89 s` (**`327.3 tok/s`** prefill, **`27.8 tok/s`** decode at 1M context), zero KV leak (`9.0 / 8.9 / 9.0 GiB` avail after), immediate post-1M sanity passed (`0.72 s`).
- **Verdict:** **ALL 3 GATES PASSED.**

### 2026-12-23 | `kernels/hip/` V13b -> V14b -> V15b Silicon-Gated Progression (ABBA on `node-0`, `--cold`)
- **Correctness:** 12/12 Release CTests + 12/12 Clang UBSan CTests, 273/273 wave32 GPU kernels, 0 spills, 0 private scratch, 0 FP64 instructions, 40/40 C ABI exports, `10/10` matched-harness live `--cold --gate` runs `"correct": true` (`TEMP=49C -> 44C`).
- **Kept silicon wins:**
  - `direct_bf16` M=5..8 (`V13b`): **-32.4% to -59.3%**; `zip3_gemm_bf16` M=6 (`6x5120x5120`): **-19.9% to -26.2%** (`0.2194 ms`)
  - 16x64 tiled 1M indexer (`index.hip`, `V14b`): `16x65536`: `0.977 -> 0.512 ms` (**1.91x**), `16x262144`: `4.018 -> 2.063 ms` (**1.95x**), `64x65536`: `4.037 -> 1.999 ms` (**2.02x**)
  - Long-K `K=5120` BF16/ZIP3 prefill (`dense.hip`, `V14b`, gated `K >= 2048 && N >= 2048`): `512x5120x5120`: `1.742 -> 1.014 ms` (**-41.8%**), `2048x5120x5120`: `4.841 -> 3.857 ms` (**-20.3%**, `27.60 TF` = 54.6% peak), `2048x12288x5120`: `11.589 -> 9.301 ms` (**-19.7%**, `28.17 TF` = 55.7% peak), `zip3_gemm_bf16 2048x5120x5120`: `9.230 -> 5.682 ms` (**-38.4%**)
  - Single-pass LDS radix `select_tiled` (`V15b`, `width <= 16,384`): `64x4096`: `0.1177 -> 0.0659 ms` (**-44.0%**), `64x16384`: `0.2386 -> 0.1783 ms` (**-25.3%**)
  - Compact tiled indexer (`V15b`, gated `width >= 512`): `64x16384`: `0.9574 -> 0.5330 ms` (**-44.3%**), `1x16403`: `0.0835 -> 0.0526 ms` (**-37.0%**), `1x1048576`: `0.0865 -> 0.0715 ms` (**-17.4%**)
  - Multi-user `dedup_moe` (`V15b`, `M=10..32`, `M=6` protected at `0.6588 ms` / +0.0%): `M=10`: **-13.5%**, `M=16`: `2.928 -> 2.549 ms` (**-12.9%**), `M=24`: `4.485 -> 3.864 ms` (**-13.8%**), `M=32`: `5.652 -> 4.805 ms` (**-15.0%**)
  - Multi-user `grouped_fp8_gemm` (`V15b`, `wo_a` `3072x4096`): `M=17`: **-20.7%**, `M=24`: **-15.4%**, `M=32`: **-14.0%**, `M=36`: `0.419 -> 0.284 ms` (**-32.3%**)
  - Low-M `dense_tile<16>` (`V15b`, gated `28 <= M <= 48 && N <= 2048 && K >= 4096`): `32x384x5120`: **-35.9%**, `32x1280x5120`: **-16.4%**, with zero regression on `12288x1280` (`-0.5%`) and `5120x3072` (`+0.0%`).
- **Rejected kernel experiments (reverted via silicon ABBA gate):**
  - V13/V14 128-thread `grouped_moe` + LDS FP4 LUT + 217-VGPR wide tiles: regressed +16% to +56% on live `gfx1151` silicon; reverted to V12/V13b (`23.28 ms` at `M=2048`, `38.92 ms` at `M=4096`, 14.5-17.3 TF = 28.8%-34.2% peak).
  - V13 32-query `attention_prefill`: failed silicon parity (`got=101 want=100`); reverted to V12.
  - V14 `packed_grouped_fp8` wiring in runtime: `unpack_grouped_fp8` beat `packed_grouped_fp8` at every production shape (`M=1..2048`); kept `unpack_grouped_fp8` on hot path.
  - V15 `dense_tile<16>` on `N >= 4096` and `M <= 16`: regressed `12288x1280` (+43%..+357%) and broke 1-wave dot2 accumulation order required by `zip3_raw_control`; gated strictly to `28 <= M <= 48 && N <= 2048 && K >= 4096`.
- **Verdict:** **KEPT (V15b).**

### 2026-12-23 | Controlled Live Runtime A/B Decisions (`node-0`/`node-1`/`node-2`)
- **Drafter (`DSpark` vs `DFly2-B6`):** Fixed `DFly2-B6` GPU attention precision, BF16 window retention, and shortlist bounds (verified by `HALOMESH_TEST_GPU=1` passing the PyTorch golden oracle on `node-0`). Live cluster A/B with both `SHORTLIST_K=4096` and `HALOMESH_DFLY_FULL_HEAD=1` proved `DFly2` still achieved lower acceptance (`tau=2.01` vs `DSpark` `2.42` on chat, `2.63` vs `3.12` on code, `5.67` vs `5.90` on counting) and slower steps (`96.2` vs `82.7 ms`) because the installed uncensored fine-tune modified 160 upstream attention tensors (7.44 GB) whereas `DFly2` targets the unmodified base model. **Kept `DSpark` + `HALOMESH_SUFFIX_MAX_K=128` as default** (DFly2 support remains clean and oracle-verified for base checkpoints).
- **80-Segment HIP Graphs (`HALOMESH_HIP_GRAPHS=0` vs `1`):** Live A/B (`n=5`) showed `=0` beat `=1` across all 5 decode prompts by ~1.8% (`chat_rdma`: `29.32 vs 28.76`, `code_spsc`: `39.54 vs 38.85`, `code_edit`: `76.81 vs 76.61 tok/s`) because fixed-bound graph capture pads short attention widths to 512 keys across 40 layers. **Defaulted to `HALOMESH_HIP_GRAPHS=0`.**
- **Prefill Ping-Pong Threshold (`1024` vs `4096`):** Live A/B proved `PINGPONG_MIN=1024` beat `4096` by +29.2% on `pp4096` (`835.1 vs 646.5 tok/s`) and +31.9% on `pp8192` (`831.3 vs 630.2 tok/s`) because `4096` disabled RDMA overlap on `<=4096`-token chunks. **Fixed strict `>` to `>=` and defaulted `pingpong_min = 1024`.**
- **`k_hc_proj_rows<8>` for `n_rows > 64`:** Live 15-stage `hipEvent` profile caught `k_hc_proj_rows<8>` regressing `hc_pre` from `258.2 ms` to `1,081.4 ms` (+823 ms) on `pp4096` (3x redundant cold-DRAM reads of 84 MiB `x`), while V15's `cidx` fixes cut `attn` by **-609.5 ms** (`2,115.5 -> 1,506.0 ms`) and pipelined Engram cut `eng` by **-38.1 ms**. **Restored `k_hc_proj_prefill` for `n_rows > 64` while keeping V15 `W=2` for `9 <= n_rows <= 64`.**
- **Coherent GPU Spin-Sync (`HALOMESH_GPU_SPIN_SYNC=1`):** Verified identical outputs against `=0` and cut short-prompt TTFT by `-10%` to `-12%` (`warmup`: `123.0 -> 108.7 ms`, `chat_rdma`: `191.1 -> 173.1 ms`).

### 2026-12-23 | V15.1 Final Live 3-Node Cluster Scorecard (100% Lossless Native Weights)
- **Verification:** `kernels/build/` 12/12 CTests PASS; `kernels/transport/build/` 3/3 CTests PASS; `kernels/runtime/build/` 1/1 real-fixture CTest PASS + live `HALOMESH_TEST_GPU=1` ALL PASS on `node-0`; `control-plane/` 82/82 Release tests + Clippy + `rustfmt` PASS; `armor/` 3/3 CTests PASS; `audio/` 1/1 CTest PASS; `ops/` 14/14 non-skipped unit tests PASS; `cargo anneal verify` on `halomesh_core` `[OK] CRATE VERIFIED` (20/20 bodies, `linux_bwrap`, 0 taint, 0 sorry).
- **Live 3-Node Measurements (`platform_profile=balanced`, `v151_live_bench.jsonl`):**

| Workload | V13 Baseline | V14 | **V15.1 Live** | Spread (`min - max`) | % of Ceiling / Notes |
|---|---:|---:|---:|---|---|
| **Cold Prefill `pp512`** (`n=5`, `pt=474`) | `440.9 tok/s` | `437.9` | **`448.5 tok/s`** | `446.9 - 450.8` | `1,056.9 ms` TTFT |
| **Cold Prefill `pp2048`** (`n=5`, `pt=1,975`) | `690.7 tok/s` | `680.9` | **`693.4 tok/s`** | `684.5 - 696.6` | `2,848.2 ms` TTFT |
| **Cold Prefill `pp4096`** (`n=5`, `pt=3,975`) | `852.0 tok/s` | `835.1` | **`854.4 tok/s`** | `852.4 - 856.5` | `4,652.3 ms` TTFT (~29% of 50.54 TF MoE-bound ceiling; `attn` -609.5 ms) |
| **Cold Prefill `pp8192`** (`n=3`, `pt=7,925`) | `840.1 tok/s` | `831.3` | **`850.8 tok/s`** | `849.8 - 852.0` | `9,314.4 ms` TTFT |
| **Cold Long-Context `64K`** (`pt=69,650`) | - | `552.3` | **`741.1 tok/s`** | `93.98 s` TTFT | **+34.2%** vs V14; `35.64 tok/s` decode; exact needle PASS |
| **Live GPU Prefix Cache** (`pt=5,782`, `cached=5,760`) | `19.3x` | `47.8x` | **`41.9x` faster** | `7,190 -> 171.6 ms` | Exact GPU-truth `cached_tokens`; exact `parity=True` |
| **Decode `M=1` Non-Spec Floor** | `22.22 tok/s` | `22.26` | `22.26 tok/s` | `44.9 ms/tok` | **50.6%** of `22.7 ms` DRAM weight floor (`5.54 GB / 243.6 GB/s`) |
| **Decode `chat_rdma`** (`n=5`, `ct=160`) | `29.32 tok/s` | `29.32` | `27.73 tok/s` | `27.66 - 27.74` | `173.1 ms` TTFT (-9.4%); 1-ULP WMMA order diff disclosed below |
| **Decode `chat_t06`** (`temp=0.6`, `n=5`) | - | `26.52` | **`27.93 tok/s`** | `27.32 - 31.91` | **+5.3%** vs V14 |
| **Decode `reason_sqrt2`** (`effort=high`, `n=5`) | `32.17 tok/s` | `32.14` | **`37.25 tok/s`** | `36.97 - 37.30` | **+15.9%**; `285.3 ms` TTFT |
| **Decode `code_spsc`** (`n=5`, `ct=192`) | `39.13 tok/s` | `39.54` | `35.88 tok/s` | `35.81 - 35.90` | `194.4 ms` TTFT (-11.7%) |
| **Decode `nums_60`** (`n=5`, `ct=120`) | `74.69 tok/s` | `74.31` | **`73.91 tok/s`** | `73.56 - 73.98` | `163.2 ms` TTFT (-9.8%); bit-exact V10.2 parity `True` |
| **Decode `code_edit`** (`n=5`, `ct=512`) | `75.46 tok/s` | `76.81` | **`78.53 tok/s`** | `78.30 - 78.73` | **+4.1%** vs V13; bit-exact V10.2 parity `True` |
| **Decode `big_edit128`** (`n=5`, `ct=1,100`) | `143.05 tok/s` | `135.30` | **`142.75 tok/s`** | `142.60 - 143.01` | Suffix K=128 lossless burst |
| **Parallel `indep_b4`** (4 users, 512 tok) | `41.16 tok/s` | `51.05` | **`53.53 tok/s`** | `14.20 tok/s`/user | **+30.1%** vs V13 |
| **Parallel `indep_b8`** (8 users, 1,024 tok) | `49.32 tok/s` | `62.34` | **`73.86 tok/s`** | `10.24 tok/s`/user | **+49.8%** vs V13 (64% of 62.1 ms DRAM floor) |
| **Parallel `indep_b16`** (16 users, 2,048 tok) | - | `73.36` | **`88.39 tok/s`** | `6.19 tok/s`/user | **+20.5%** vs V14 |
| **Parallel `indep_b32`** (32 users, 4,096 tok) | - | `90.63` | **`108.77 tok/s`** | `4.01 tok/s`/user | **+20.0%** vs V14; new 32-slot default (up to 64) |
| **Parallel `shared_b8 / b16 / b32`** (`min_cached=3,712`) | `73.07` (b8) | `57.0 / 65.8` | **`63.2 / 73.4 / 86.7 tok/s`** | `8.56 / 5.01 / 3.12` /user | Zero cold re-prefill across all 32 concurrent agents |
| **Mixed `4 decoders + 4K cold prefill`** | - | `p99 1,187 ms` | **`p99 685.7 ms`** | `p50 70.4, max 1,357 ms` | **-42.2% tail latency** (`HALOMESH_MIXED_PREFILL_CHUNK=256`) |
| **Live Vision JPEG + Tool Armor** | `37.31 tok/s` | `37.18` | **`36.01 tok/s`** | safe PASS, block PASS | Safe `run_shell` emitted; malicious `rm -rf`/SSH key read blocked |

- **Disclosed accuracy note:** `V15b` kernel suite passed `10/10` live silicon runs (`correct: true`) and `V15` live GPU runtime tests passed 100%; `nums_60`, `code_edit`, prefix cache, and `64K` needle matched bit-for-bit, while 3 prompts (`pt=21..27`) exhibited coherent 1-ULP tie-break shifts due to V15's new `M=17..48` `grouped_fp8_gemm` / `k_hc_proj_rows<2>` reduction order.
- **Honest remaining hardware bottlenecks & next levers:**
  1. **Hardware E810 RDMA NIC on `node-0` (pending replacement hardware):** Eliminates `rxe` CPU/DRAM bus contention during overlapped prefill and cuts decode wire latency (`~5.7 ms -> ~2.0 ms`).
  2. **Prefill `grouped_moe` (2,155 ms = 44% of `pp4096` at 14.5-17.3 TF vs 50.54 TF peak):** Breaking past `1,200-1,600+ tok/s` prefill requires a 2x faster MXFP4 grouped WMMA kernel (hitting 30-35 TF without spilling VGPRs or losing occupancy) plus an 8,192-token ping-pong ring (`2x4096` single-read MoE).
  3. **General-chat decode (`28-37 tok/s` vs 120+ target):** At `M=6`, 40-layer heaviest-rank weight reads alone have a `40-44 ms` physical DRAM floor (`243.6 GB/s`), so reaching 100+ tok/s on general chat losslessly requires a checkpoint-matched drafter with `tau >= 5` or `M=11/16` tree speculation once a fine-tune-matched drafter is available.
  4. **Power profile (`balanced` 100 W vs `performance` 120 W):** Kept at `balanced` because `node-1` reached 99C during sustained 1M prefill; improving `node-1` cooling/fan curve would unlock ~15% higher sustained GPU clocks.
- **Verdict:** **KEPT (V15.1 LIVE).**

## 2026-12-24 · V16 phase 0 and 1 · Archived evidence at `86b83ac`

**Hold.** We left the running service untouched. No new inference requests, deployment, training or performance claim. The evidence below comes from separate runs. None identifies a matched V16b comparison.

### Historical workloads

`v151_live_bench.jsonl` has five runs each of chat (median 27.73 tok/s), short code generation (35.88) and a repeated edit (78.53, median 384 cached prompt tokens). These workloads leave multi-file edits and tool-call loops unmeasured. The mixed test reports a 685.7 ms p99 gap between stream chunks. Token timestamps are needed for p99 inter-token latency.

| Cold workload | Actual tokens | Runs | Median TTFT [min, max] in ms | Tokens/s | TTFT budget at 3,000 tokens/s | Speedup needed |
|---|---:|---:|---:|---:|---:|---:|
| pp4096 | 3,975 | 5 | 4,652 [4,641, 4,664] | 854.4 | 1,325 ms | 3.51× |
| pp8192 | 7,925 | 3 | 9,314 [9,302, 9,326] | 850.8 | 2,642 ms | 3.53× |
| 64K | 69,650 | 1 | 93,977 | 741.1 | 23,217 ms | 4.05× |

Rates divide actual prompt tokens by time to first output. The short prefill harness set `correct=true` without comparing tokens. Even a 3× improvement on the single long prompt would still take 31.33 s.

### What the timings support

- The Dec 23 gateway journal has 2,033 timing records across several formats. Six consecutive single-slot, six-row steps took 83.50 ms median [81.86, 85.05]. Median MoE was 30.60 ms and drafting 7.50 ms. Those six records lack model IDs and emitted token counts. A 3,972-row split step reported 5,163.55 ms in `gpu` against 4,851.35 ms in `TOT`. These timers cannot be added to determine exposed RDMA time.
- Offline `perf_gate.py` screening of `v15_ctrl.jsonl` vs `v16_cand.jsonl` failed 49 of 553 metrics at 1% tolerance. All six grouped MoE shapes slowed 14–30%. At 4,096 rows the median rose from 42.19 to 48.20 ms (16.03 to 14.03 useful TF/s). Synthetic six-row dedup with 18 distinct experts improved 1.67% (188.3 to 191.5 logical weight GB/s). Physical DRAM counters and build hashes are absent. Ten event samples per side cannot establish independent runs. Separate `v16_ab` and `v16_ba` files contain only `correct=false`.
- DFly2-Spellbreak-V1 offline greedy replay with the full vocabulary on 20 validation trajectories raised mean emitted tokens per step from 2.584 to 3.150. Tool use rose 92.2%, chat 1.0% (two trajectories) and coding 0.9% (three). The single agentic edit was unchanged. The run reports `test_scored=false`. Only 5 of 98 chat starts with at least six tokens left accepted all five drafts. Keeping those starts and first five proposals fixed, even 11 perfect extra proposals give at most `(247 + 11 × 5) / 98 = 3.082`. A fresh rollout changes the starting prefixes.

### Conditional decode budget

For `M = K + 1` linear verification rows, let `U` be the mean number of distinct target experts per layer across all 40 layers. Independent uniform routing already has collisions, with `U_ind = 384 × (1 − (63/64)^M)`. Define `α = 1 − U/U_ind`. The logs contain no target expert IDs. A fixed 10.9 GB at 243.6 GB/s gives 134.1 tok/s for six emitted tokens with zero other cost. That byte count remains unverified.

At 4K context, a model using the largest payload per layer, one read per weight, HMZ3, direct HMU2, mean packed expert sizes and assumed 15.5% HMF8 savings on `wo_a` and shared projections gives `W ≈ 4.10059 + 0.239634 U + 0.00000768 M` decimal GB. At 85% of 243.6 GB/s and a fixed 1.5 ms for all drafting per step, a rate `r` needs at least `r × (W/207.06 + 0.0015)` emitted tokens per step. This omits KV traffic and exposed communication and launch costs.

| Verification rows | 6 | 8 | 10 | 12 | 16 | 24 |
|---|---:|---:|---:|---:|---:|---:|
| Independent mean experts | 34.62 | 45.46 | 55.95 | 66.12 | 85.53 | 120.86 |
| Largest U at 150 tok/s with full acceptance | 16.15 | 27.68 | 39.20 | 50.72 | 73.76 | 119.84 |
| Largest U at 240 tok/s with full acceptance | <6, impossible | 10.39 | 17.59 | 24.80 | 39.20 | 68.00 |

**Open checks.** The dev-host gfx1151 Release runtime build fails at `runtime_internal.hpp:186,992`. The V3 descriptor limit expands snapshot storage to 10,579,968 bytes against 6,291,456 and the HIP argument budget to 12,560 against 4,096. Preserve both guards. Before timing changes, trace target routing separately for committed windows and verifier rows including rejected drafts. Measure actual emissions, rank-aligned waits and cold TTFT. Require exact greedy and sampled verification plus at least five independent matched runs per side in ABBA order.

## 2026-12-24 · Seven-user offline assessment at 87d70e1

**Service hold active. No candidate qualified.** The checkout changed during review. Source readings and historical kernel files have separate fingerprints. No live request, runtime change, build, training, service action or deployment by this assessment. No measured slowest-user rate or physical ceiling.

- A fixed 60 s interval needs at least 7,200 or 10,080 confirmed outputs for **each** of seven owners at 120 or 168 tok/s. Totals must reach 50,400 or 70,560 in that same interval. Allowing six outputs per step gives 50.00 or 35.71 ms. Six historical seven-slot entries in the numeric journal (2019–2021 and 2023–2025) contain 218 rows in 1.64884 summed step seconds, median 275.875 ms [267.71, 280.61]. Even crediting every row would give only 132.21/s total on those steps. Owner, acceptance and delivery records are absent.
- In the older 4K ledger model, 42 verifier rows at 120/s allow 24.79 distinct target experts per layer versus 185.81 under independent uniform routing. Neither target routing nor physical bytes were measured. The separate optimistic rank model and ordered scheduling examples in limits.md allow skipped turns. Never extend a short-window exclusion across boundaries without accounting for shared reads and opening inventory.
- Saved 553-metric screens at 1% tolerance failed. Regressed / inconclusive counts were 111 / 104 for the V16b pool, 16 / 28 for V16c with ten groups and 12 / 28 for V16d with six groups. V16d2 had only two groups, below the gate minimum, and failed the event-level screen with 47 / 110. Groups of ten event samples do not establish independent trials. No full-build identities, exact parity or matched seven-owner results. Reject promotion.
- The planned mixed group uses two chats, four unrelated coding tasks and one fresh image, rotating owners, roles and contexts from 2K through 131K. Grade cold images separately and measure peer stalls at 512/513 and 631/632 expanded positions. Require owner-scoped image reuse, unchanged numerical order and exact next-turn state. Compare CPU guard decisions to paired allowed and denied cases under concurrent load, counting timeout, false refusal, unsafe permit and lost legitimate work separately.
- **Next after explicit release.** One experiment owner verifies access, binary and model identity, rollback, restoration and a trusted exact control before isolation. Compare seven matched 4K starts target-only versus five proposals with suffix and seeds off. Trace every target routing path, actual paid rows, per-rank traffic, link completion, first consumer and client delivery. Keep traces out of timed builds. Require three full matched ABBA cycles per claim, all workloads, exactness, thermal soak and restoration.

Private evidence under `logs/v16-phase0-86b83ac/offline-2412/` includes `ASSESSMENT.md`, `scorecard.json`, `matrix.md`, `kernel-evidence.md`, `reviews/timing/gates.txt.gz`, `panels-gate.txt.gz`, `screens-d-gate.txt.gz`, `verification.md` and the source and data manifests. From the original checkout, `bash logs/v16-phase0-86b83ac/offline-2412/replay.sh` checks archived inputs and reproduces the arithmetic. No benchmark or production executable is invoked.

## 2026-12-25 · V17.1 qualification on three gfx1151 ranks

**No promotion.** Source base `87d70e1` plus the preserved local overlay, SHA-256 `098be56c48ff8e458de865ddd24ee58dc916abba1d14c468e867e6c5b21311b3`. Hardware and weight files stayed unchanged. Both nonleader E810 links negotiated PCIe Gen3 ×4. Measurements below used stock power and the existing RoCE triangle. Earlier controller interruption left service down from 22:52:40 on Dec 24 until 00:45:05 UTC on Dec 25. Subsequent trials used a separate restoration process and verified all three original services after each drain.

### Serving baseline and decode

- Target-only V17.1 cold prompts of 4,096, 8,192, 65,536 and 69,650 tokens took 3,794.506, 6,761.727, 46,437.854 and 51,859.784 ms to first token at the client. Engine rates were 1,079.510, 1,211.569, 1,411.269 and 1,343.050 tokens/s. These are single observations. The four-token cap yielded incomplete answers on longer prompts. A raw 8,192-row schedule changed the 69,650-token answer. Rejected.
- V2e with suffix 512 matched 0/7 solo chat output digests, down from 20.15 to 19.03 tokens/s within turns. Rejected. The scalar series stopped after arm 05, which matched 7,648 token IDs but passed only 1/7 strict cases. The 2,193-update draft checkpoint reloaded successfully. The 83-trajectory validation measured full-block τ of 1.548883 and first-position acceptance of 0.3268. No test split or live throughput credit.
- The eager control, transport and parity fixes, and BF16 collective threshold candidate each passed 36/36 resumed-prompt traces per rank with greedy, filtered and full sampling. The separate seven-owner measurement used independent scopes, 128-token cold inputs and 12 simultaneous decode steps. All three ranks matched tokens, FP32 head logits, prefix state and rings. The BF16 mode changed on 492 calls and all 480 FP32 reductions stayed unchanged per arm.

| Test | Control | Candidate | Result |
|---|---:|---:|---|
| Seven-owner step, 65,536 vs 73,728 bytes | 82.885 ms | 82.691 ms | +0.23% improvement, 95% CI −0.39% to +1.05% |
| Seven-owner rate per user | 12.06487 tok/s | 12.09323 tok/s | +0.24%, 95% CI −0.40% to +1.06% |

Three interleaved ABBA blocks, six observations per arm, zero regression tolerance. Both metrics passed without significant change. Keep 65,536. Timing excludes prompt processing and the gateway.

### Grouped MoE and prefill

All grouped comparisons used eight observations per arm, four ABBA blocks, native U2 and a zero-regression gate. The isolated GPU probe excludes model loading and other layers.

- V3 initially failed a one-row exact check. Correcting the K32 lane exchange produced 85/85 parity and 547/547 checks in the timing run. V3 still regressed on 28/36 cases. Uniform cold 4,096 rows took 49.614 ms versus 39.026 ms. Reject V3.
- The original kernel processed 4,096 rows in one pass faster than two 2,048-row passes on all six cache and routing profiles. Throughput rose 10.7–30.5%. Uniform cold fell from 47.490 to 38.687 ms. Repeating the comparison in a separate binary again passed 6/6. This gain applies only to the isolated operation.
- The 64-row stream variant passed 85/85 parity and 547/547 timing checks. It reduced gate/up register allocation from 191 to 144 VGPRs and local memory from 52,608 to 26,112 bytes. All 18 large cases regressed. Uniform cold 4,096 rose from 38.724 to 55.407 ms, 43.08% slower (95% CI 41.53–44.25%). Reject.
- The first absolute-slice run stopped during loading and was recovered. The next finished all seven internal lengths through 69,650. Against the independent reference, each rank matched 36/36 prefix checkpoints and all 12 greedy token traces but differed on 22/24 sampled traces and all 36 logit and ring digests. The original result parser also rejected a control label. Independent replay verified the differences. Reject without timing. The first divergent dispatch used cached rows when choosing the projection for a resumed tail.

### Auxiliary models

- The first dedicated Armor port failed a simulated byte gather. With the reviewed prefill transport, Release and ASan/UBSan passed 3/3 transport and 11/11 CPU Armor tests. The unchanged native d1-2B checkpoint passed three Release suites. Three simulated ranks matched single-rank C2 on 184- and 182-token cases and a two-owner burst, including logits, scores, decisions and reasons at 0 ULP. Physical RoCE, deadline and serving gates remain open.
- OCR layout is published F32 with I64 metadata. Recognition is BF16. A development diagnostic matched 235,715,790 F32 values, 59 quadrilaterals and 49 crops on three synthetic scans but required 60,182,782 bytes of CPU-specific correction data. Exclude it from production. The NPU resident plugin passed 13/13 host tests with synthetic weights and scripted device replies. No physical STT speed or WER claim.

Local evidence under `logs/v16-phase0-86b83ac/live-2412/` includes `results/notes.md`, `draft15/early/early_short02.log`, `wave17/b7-gate/receipts.sha256`, `wave17/moe-results.sha256`, `wave17/rejected-p7r.sha256`, and `wave17/armor-host.sha256`.
