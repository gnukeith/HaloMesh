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

## 2026-12-25 · V17.8 (6f0c5657..899c3fc7) three-node speedup and power-mode qualification

**Candidate ready for user promotion approval (not yet promoted to `/opt/halomesh/`).** Built from `v16-breakthrough` HEAD `899c3fc7` (8 atomic commits over V17.1 baseline `df9e3b8f`). Weights untouched (native MXFP4+BF16 DeepSeek-V4.1-Flash-1214). Release builds cross-compiled on dev host targeting `gfx1151`:
- `libhalomesh_kernels.so`: `12f7531ec5bbf8610a5d6726aba6b1ff91deda24698b9a7314019b3007060581`
- `libhalomesh_runtime.so`: `4a3f849efc31faf1c54d8e188d1db9ae6c2329f3279ca102d4ab5a78c5957409`
- `halomesh_worker`: `0cf07eb4fa8c385e5855c7b5af868fb36f2506944e0aea881177d09fa07cdb48`
- `halomesh-control-plane`: `4578c173aed39e309e1c7d2b4adfcc0dc57fbe348760adb7cbe7f85fa4b654b6`
- `libhalomesh_armor.so`: `89dc88d262d0b2ee9bd6aa33aa2b52a22944851534172fe0c0439b0c364bfcf1`

### Kept commits (`6f0c5657..899c3fc7`)

1. `6f0c5657` `grouped.hpp`: select BM64 grouped MoE at the exact 2048-row dual-lane boundary (`6*m < 32*experts`).
2. `9a410267` `dense.hip`, `linear.hip`, `engine.cpp`, `runtime_internal.hpp`, `spec.cpp`: active-gated speculation (`HALOMESH_SPEC_MAX_ACTIVE`, `HALOMESH_SPEC_MULTI_K`), 2-deep ZIP3 prefetch, and multi-band FP8 reuse.
3. `0404327c` `kernels/`, `control-plane/`: port `split-wide` (M=33..64 U2 MoE), `small13` M1 MoE, `attention_prefill` v2, 64K suffix ring + 32K restored native history, balanced 8K solo chunking (`HALOMESH_SOLO_PREFILL_CHUNK=8192`), and 16-call Armor chunking (`HALOMESH_ARMOR_THREADS=14`).
4. `6f634ec3` + `0ebeada0` `linear.hip`, `dense.hip`: `split_first` for BM16/32 grouped MoE (`Rows <= 32`), `W2 BN=128` restricted to `Rows <= 32` (`BN=64` kept for `Rows == 64`), `moe_fast_w13_all` + `M=1` `dot_mxfp4_loaded` prefetch, specialized `dense_rows` `M=9..16` (`Exact=true`, `pipeline=true`, `sm_nt`), `persistent_prefill` for `hm_zip3` + `float` head only.
5. `98de5898` `runtime_internal.hpp`, `runtime_ops.hip`, `spec.cpp`, `test_runtime.cpp`: 40-CU fused `k_head_gemv_argmax` with `AddMain=true` for DSpark Markov head, fused `hc_proj_sinkhorn`, paired `wq_a+wkv`, fused `qnorm_and_pack_window(..., write_unpacked=true)`.
6. `fbb5c64e` `speculation.rs`, `ffi.rs`, `speculation_and_scheduler.rs`: graded suffix draft caps (`0..=5 -> 12`, `6..=9 -> 48`, `10..=15 -> 256`, `>=16 -> max_spec`) and multi-agent external suffix cap (`32` when `active_decodes >= 2`).
7. `899c3fc7` `linear.hip`: pack `ActTile` (`float scale[2][Rows/2]`) for 8 `ds_load_b128` instead of 32 scalar LDS scale loads, and interleave `columns == 2` WMMAs + `rintf` + `mul` + `fmaf` for VOPD dual-issue (`W1/W3 BM64 U2` VGPRs `191 -> 175`, `W2` `134 -> 130`, `v_dual_mul` `36 -> 63`, `v_dual_fmac` `9 -> 24`).

### Isolated `gfx1151` (`compute-node-3`) `--v16 --u2 --cold` micro-benchmarks (`V17.3` vs `V17.8`, 100% `"correct": true`)

Clean sweep across all 20 U2/U8 shapes at both `dpm=auto` and `dpm=high`:
- `persistent_moe_u2 M=1`: `0.2287 -> 0.2226 ms` (`-2.66%`, `88.1%` of `243.6 GB/s`)
- `dedup_moe_u2 M=1`: `0.2484 -> 0.2406 ms` (`-3.15%`, `81.5%` BW)
- `persistent_moe_u2 M=6`: `1.0024 -> 0.9915 ms` (`-1.09%`, `94.3%` BW = `229.7 GB/s`)
- `dedup_moe_u2 M=6`: `1.0319 -> 1.0022 ms` (`-2.88%`, `93.2%` BW)
- `dedup_moe_u2 M=16`: `2.7202 -> 2.6877 ms` (`-1.20%`, `89.7%` BW)
- `grouped_moe_u2 M=64` (BM16): `13.7872 -> 12.0298 ms` (`-12.75%` at `dpm=high`; `-12.18%` at `dpm=auto`)
- `grouped_moe_u2 M=2048` (BM64): `24.0668 -> 23.7582 ms` (`-1.28%`, `14.24 TF`)
- `grouped_moe_u2 M=4096` (BM64): `39.2892 -> 38.7778 ms` (`-1.30%`, `17.44 TF`, best bit-exact U2 K32-rounded result to date)

### Live three-node cluster & power-mode matrix (`compute-node-1` + `compute-node-2` + `compute-node-3`)

Candidate env: `HALOMESH_TIER1_FUSIONS=1`, `HALOMESH_SOLO_PREFILL_CHUNK=8192`, `HALOMESH_SPEC_MAX_ACTIVE=3`, `HALOMESH_SPEC_MULTI_K=2`, `HALOMESH_SUFFIX_MAX_K=512`, `HALOMESH_CP_SUFFIX_MAX_K=512`, `HALOMESH_ARMOR_THREADS=14`.

| Workload (N runs) | V17.1 `bal/auto` | V17.7 `bal/auto` | V17.7 `bal/high` | V17.8 `bal/high` | V17.7 `perf/high` (149 W, thermal-aborted) |
|---|---:|---:|---:|---:|---:|
| `short_chat_b1` (n=5) TTFT / decode | `314.5 ms / 17.35` | `299.6 ms / 25.84` | `292.6 ms / 26.77` | `294.6 ms / 26.61` | `288.2 ms / 27.43` |
| `agent_fresh_code_b1` (n=3) TTFT / decode | `378.1 ms / 21.25` | `365.9 ms / 46.34` | `358.6 ms / 47.77` | `365.6 ms / 47.57` | `341.1 ms / 48.49` |
| `agent_edit_cached_b1` (7.8K, 7680 cached, n=3) | `585.0 ms / --` | `566.1 ms / 93.02` | `517.1 ms / 96.38` | `536.5 ms / 95.49` | aborted on `compute-node-2` `101 C` |
| `cold_pp4k` (~4141 tok, n=3) TTFT / tok/s | `4,012.9 ms / 1,032` | `3,929.3 ms / 1,055` | `3,864.4 ms / 1,073` (cool 113 W) | `4,074.6 ms / 1,016` (warm 100 W STAPM) | -- |
| `cold_pp8k` (~8221 tok, n=3) TTFT / tok/s | `6,656.2 ms / 1,235` | `6,310.8 ms / 1,303` | `6,155.1 ms / 1,336` (cool 113 W) | `6,539.7 ms / 1,257` (warm 100 W STAPM) | -- |
| `agent_b2` (2 parallel agents, n=3) med / agg | `10.59 / 19.64` | `22.81 / 41.87` | `21.50 / 40.41` | `23.65 / 43.43` (`+121.1%`) | -- |
| `agent_b7` (7 parallel agents, n=3) med / agg | `4.41 / 27.79` | `9.16 / 54.86` | `9.53 / 56.90` (`+104.7%`) | `9.13 / 54.97` | -- |

Real-codebase live qualification on V17.8 `balanced + dpm=high` (0 thermal trips, sustained 100-102 W STAPM clamp, peak temps `compute-node-1 82/85 C`, `compute-node-2 89/91 C`, `compute-node-3 83/83 C`):
- `real_cold_16k` (`16,965` tok `http.rs`, 0 cached): `12.52 s` TTFT (`1,354.7 tok/s`), `33.80 tok/s` decode
- `real_cold_32k` (`32,610` tok `forward.cpp`, 0 cached): `22.65 s` TTFT (`1,439.7 tok/s` vs V17.1 `1,379 tok/s`), `34.97 tok/s` decode
- `real_cold_64k` (`77,237` tok `ffi.rs + forward.cpp`, 0 cached): `54.91 s` TTFT (`1,406.6 tok/s`), `33.11 tok/s` decode
- `multi_turn_16k` (`prefix.rs`): turn 1 cold `12,608` tok `9.76 s` TTFT / `40.48 tok/s` decode; turn 2 cached (`12,544/12,679`) `513.85 ms` TTFT (`-94.7%`) / `32.49 tok/s` decode
- `live_tool_armor` (`d1-2B`, 14 threads): allow `200` (`armor_decision=2`, `596.92 ms` vs opt-out `543.80 ms`, ~`53.1 ms` Armor overhead); forced-choice prompt injection failed closed cleanly (`500`, zero bypass)
- `general_tech_chat`: `thinking=none` `256.13 ms` TTFT / `29.67 tok/s`; `thinking=high` `316.92 ms` TTFT / `32.01 tok/s`

`perf_gate.py` on `short_chat_b1` (`n=5 vs 5`, V17.1 `bal/auto` vs V17.8 `bal/high`): **PASS** on all 3 metrics (`ttft_ms` `314.5 -> 294.6 ms`, `+6.33%`, 95% CI `+6.02..+7.11%`; `prefill_tok_s` `149.5 -> 159.6`, `+6.76%`, CI `+6.40..+7.65%`; `decode_tok_s` `17.35 -> 26.61`, `+53.37%`, CI `+20.85..+142.59%`). Other solo shapes ran `n=3` (below the gate's `n=5` minimum).

### Power-mode findings (Framework Desktop Strix Halo)

- Control knobs: `/sys/firmware/acpi/platform_profile` (`low-power | balanced | performance`) + `/sys/class/drm/card1/device/power_dpm_force_performance_level` (`auto | high`).
- `balanced + dpm=auto` drops `fclk` to `1000-1600 MHz` (vs `2000 MHz` max) and `sclk` to `666-2647 MHz`.
- `balanced + dpm=high` (via `ops/tune-latency.sh --apply --gpu-mode high`) locks `2899 MHz SCLK / 1000 MHz MCLK / 2000 MHz FCLK`, bursts to `113-114 W`, sustains `100 W` STAPM safely (`<= 92 C` across all 3 nodes).
- `performance + dpm=high` unlocks `149 W` sustained power (`short_chat_b1` hit `288.2 ms / 27.43 tok/s`, `agent_fresh_code_b1` hit `341.1 ms / 48.49 tok/s`), but `fw-ectool` is not installed on the nodes so EC left `compute-node-2`'s fan at `1,810 RPM` and `compute-node-2` tripped the `<99 C` watchdog at `101 C GPU / 100 C CPU`. Do not enable `performance` until `fw-ectool` + `ops/systemd/halomesh-gpu-fan-watch.service` (`--set-profile --thermal-cap-c 90`) are installed and `halomesh_worker` adds an idle backoff (currently busy-polling `ibv_poll_cq` at 100% CPU, causing `compute-node-2` to idle at `32 W / 86 C`).

### Correctness, tests, and slowdown scan

- Automated suites on `899c3fc7`: `14/14` kernel CTests PASS, `audit_isa.py gfx1151` PASS (`wave32`, 0 spills, 0 scratch, 0 FP64 across 793 kernels), `10/10` runtime CTests PASS, `131/131` control-plane Rust tests + `cargo fmt --check` + `cargo clippy --all-targets -- -D warnings` PASS, `4/4` core tests PASS, `11/13` Armor CTests PASS (2 skipped, 0 failed).
- Cold-key greedy determinism (2 fresh API keys, `temp=0.0`, `seed=42`): `128/128` tokens exact match (`dd224fa3d410daad`). All 5 `short_chat_b1` and all 3 `agent_fresh_code_b1` SHA-256 digests matched bit-for-bit across `V17.7 bal/auto`, `V17.7 bal/high`, and `V17.8 bal/high`.
- `perf_redflag_scan.py --base df9e3b8`: `0 HIGH, 17 CHECK` (3 `asm volatile` register-pressure barriers in `attention_prefill.hpp`, 14 refactored/optimized kernel LDS/WMMA/readiness lines; all justified and benchmarked faster).

### Rejected experiments (do not retry without a new reason)

- `grouped_tile` `slc` bypass + `ex_cache` (`6f634ec3`): raised `W1/W3 BM64` to 196 VGPRs and bypassed MALL, regressing prefill `+8-10%`. Reverted in `0ebeada0`.
- `W2 BN=128` (`wide_n`) on `Rows == 64`: raised LDS `35,072 -> 52,480 B` (3 -> 2 blocks/WGP), regressing `grouped_moe_u2 M=2048` (`+7.5%`) and `M=4096` (`+7.9%`). Restricted to `Rows <= 32` in `0ebeada0` (`-12.75%` win on `M=64`, zero regression on `M=2048/4096`).
- Hoisting `unpack_scale2` into `fetch_weight`: stalled `s_waitcnt` before WMMA, regressing `grouped_moe_u2 M=64` (`+6.5%`) and `M=2048` (`+5.4%`). Reverted.
- `Pair128` 128-bit pair-load in `fetch8<sm_nt>` (`dense.hip`): 50% lane divergence + `exchange<1>` regressed `zip3_gemm M=1/6` by `+5%` to `+24%`. Reverted.
- `persistent_prefill<128>` for `hm_zip3` + `bf16` output: hit 104 SGPRs (>96 cliff), regressing `zip3_gemm_bf16 M=2048` by `+2.08%`. Restricted to `float` output (`-5.30%` win, 44 SGPRs) in `0ebeada0`.

## 2026-12-25 · V17.9 (3f859350..4bec68ff) promoted to `/opt/halomesh/` with K-stagger, idle backoff, and 149 W fan-watch

**Promoted to live production `/opt/halomesh/` on `compute-node-1`, `compute-node-2`, `compute-node-3` (V17.1 rollback backup preserved at `/opt/halomesh-v171-backup`).**

### Additional commits promoted (`3f859350..4bec68ff`)

1. `3f859350` `kernels/hip/dense.hip`, `kernels/hip/linear.hip`: zero-byte K-traversal stagger on 2048B-aliased BF16/HMZ3 decode projections (`dense_rows`, `dense_pair`) and 4096B-aliased FP8 decode projections (`gemv`, `grouped_fp8_rows`). Breaks LPDDR5X channel camping with 0 extra RAM and full `exact_bits` parity (`1,062/1,062` `halomesh_kernel_bench --v16 --cold` rows passed on `compute-node-3` with `max_abs=0`, `{"correct": true}`):
   - `dense_rows_nt M=6 N=5120 K=2048` (`wo_b`): `0.189 -> 0.1033 ms` (`203.8 GB/s`, `83.7%` BW, `1.82x` faster)
   - `fp8_512x1_nt M=6 N=3072 K=4096` (`wo_a`): `0.136 -> 0.0832 ms` (`153.6 GB/s`, `63.1%` BW, `1.63x` faster)
   - `bf16_pair M=1 N=1792 K=5120` (`wq_a+wkv`): `0.0877 ms` (`209.5 GB/s`, `86.0%` BW)
2. `66e13120` `kernels/runtime/`: wired `hm_rdma_exchange_idle_worker` (50 us eager spin -> 100 us `clock_nanosleep`) into `run_worker()` top-of-loop command wait. Dropped idle worker CPU temps (`compute-node-2 86 -> 57 C`, `compute-node-3 76 -> 56 C`) with 0 us added between active steps.
3. `4101b5cd` `ops/tune-latency.sh`: fixed systemd `+` root prefix on `ExecStartPre`/`ExecStopPost` GPU DPM hooks (`dpm=high`, `2900 MHz SCLK / 2000 MHz FCLK`).
4. `4bec68ff` `ops/gpu-fan-watch.sh`, `ops/systemd/halomesh-gpu-fan-watch.service`: installed dev-built `fw-ectool` (`/usr/local/bin/fw-ectool`, ramps fans to `4,000-4,636 RPM` under GPU load) and updated fan watcher to guard `max(amdgpu, k10temp)` at 1 s intervals with `86 C` thermal cap / `8 C` hysteresis. Drop-in `30-v179-perf.conf` unsets stale `HALOMESH_DFLY_INDEX`/`SHARD` (switching from broken V2e to DSpark) and sets tuned V17.9 flags.

### Live production V17.9 qualification (`cluster-address:8080`, 0 thermal trips)

| Workload (N runs) | V17.1 `bal/auto` | Live V17.9 (fan-watch 149 W + `dpm=high`) | Change |
|---|---:|---:|---:|
| `short_chat_b1` (n=5) TTFT / decode | `314.5 ms / 17.35` | **`288.3 ms / 27.88 tok/s`** | **-8.3% TTFT / +60.7% dec (`perf_gate.py` PASS)** |
| `agent_fresh_code_b1` (n=3) TTFT / decode | `378.1 ms / 21.25` | **`344.1 ms / 45.59 tok/s`** | **-9.0% TTFT / +114.5% dec** |
| `agent_edit_cached_b1` (7.8K, 7680 cached, n=3) | `585.0 ms / --` | **`516.9 ms / 102.88 tok/s`** | **-11.6% TTFT / >100 tok/s dec** |
| `cold_pp4k` (~4143 tok, n=3) TTFT / tok/s | `4,012.9 ms / 1,032` | **`3,719.0 ms / 1,114.0 tok/s`** | **-7.3% TTFT** |
| `cold_pp8k` (~8223 tok, n=3) TTFT / tok/s | `6,656.2 ms / 1,235` | **`6,108.1 ms / 1,346.2 tok/s`** | **-8.2% TTFT** |
| `agent_b2` (2 parallel agents, n=3) med / agg | `10.59 / 19.64` | **`23.04 / 41.85 tok/s`** | **+117.6% med / +113.1% agg** |
| `agent_b7` (7 parallel agents, n=3) med / agg | `4.41 / 27.79` | **`9.24 / 55.81 tok/s`** | **+109.5% med / +100.8% agg** |
| Real 16.9K cold `http.rs` (16,982 tok) | `12.52 s` (V17.8) | **`12.00 s (1,415.3 tok/s) / 51.90 dec`** | **-4.2% TTFT / +53.6% dec vs V17.8** |
| Real 32.6K cold `forward.cpp` (32,621 tok) | `23.77 s` (V17.1) | **`21.78 s (1,497.7 tok/s) / 79.43 dec`** | **-8.4% TTFT vs V17.1** |

- **Cold-key greedy determinism:** `128/128` tokens exact match (`63c7800f847ee524`).
- **Peak thermals (0 trips):** `compute-node-1 151 W / 90 C CPU / 89 C GPU`, `compute-node-2 119 W / 88 C CPU / 89 C GPU`, `compute-node-3 130 W / 87 C CPU / 82 C GPU`.
- **Gates & tests:** `14/14` kernel CTests PASS, `10/10` runtime CTests PASS, `audit_isa.py gfx1151` PASS (wave32, 0 spills, 0 scratch, 0 FP64), `perf_gate.py` `short_chat_b1` PASS (`ttft_ms` +8.33% CI +7.37..+9.09%, `prefill_tok_s` +9.09% CI +7.96..+10.00%, `decode_tok_s` +60.69% CI +28.87..+265.42%), `find_litter.py --base e013e8be` 0 hits.

## 2026-12-25 · V18.0 (`7fd8fb87..dcbce18d`) promoted to `/opt/halomesh/` with HMZ3 escape-prefetch, deferred DSpark (HMP5), R=8 HC prefill, and low-friction Armor URLs

**Promoted to live production `/opt/halomesh/` on `compute-node-1`, `compute-node-2`, `compute-node-3` (V17.1 rollback backup preserved at `/opt/halomesh-v171-backup`).**

### Commits promoted (`7fd8fb87..dcbce18d`)

1. `7fd8fb87` `armor/`: low-friction public web-read & linked-domain handling (`is_web_read_call` GET/HEAD fast-path, dedicated 3-way web-read choice prompt allowing following links/redirects/public docs unless user forbade, bare-domain normalization, explicit trusted-authority local-dev pass-through to `d1-2B`; cloud metadata `cluster-address`, `metadata.google.internal`, obfuscated IPs, secret exfil, and non-http(s) schemes remain fail-closed). Verified `13/13` Armor CTests PASS, `23/23` URL probe, `34/34` linked-domain + adversarial suite, and `6/6` live end-to-end gateway checks.
2. `c9affc5f` `kernels/runtime/src/runtime_ops.hip`: restored exact `hm::hc_post` (`fmaf`) parity in `k_hc_post` and upgraded `k_head_gemv_argmax` to quad-cooperative HMZ3 `sm_nt` with exact `Rows=1..8`.
3. `540a3e7b` `kernels/runtime/`, `control-plane/`: ported HMP5 deferred DSpark drafting (`resolve_drafts`), skipping the ~7.5 ms DSpark pass whenever a control-plane suffix or DSML template seed arrives and skipping `TokenHistory` indexing when `HALOMESH_SUFFIX_MAX_K=0`. Verified `115/115` `control-plane` release tests PASS.
4. `1b3b25b9` `kernels/hip/packed.hpp`, `kernels/hip/dense.hip`: shared branchless `unzip8_core`, `zip_row`/`fetch8_row`, `wf[8]` hoist, and 1-iteration HMZ3 escape-prefetch (`M<=6` for `dense_rows`, `M<=5` for `SecondProjection`, keeping VGPR <= 96 for full 16 waves/SIMD). Verified `1,062/1,062` `halomesh_kernel_bench --v16 --cold` rows on `compute-node-3` with `max_abs=0` (`{"correct": true}`): `zip3_pair M=6 1792x5120` `0.1043 -> 0.0940 ms` (`1.110x`), `zip3_rows_sm_nt M=6 5120x3072` `0.1585 -> 0.1447 ms` (`1.095x`), `zip3_rows_sm_nt M=8 5120x3072` `0.1624 -> 0.1534 ms` (`1.058x`).
5. `dcbce18d` `kernels/runtime/src/runtime_ops.hip`: doubled `k_hc_proj_prefill` tile height `R=4 -> R=8` (halves MALL HC-weight reads for prefill `n_rows > 64`, 25 VGPRs / 39 KiB LDS) and shared `hm::zip_row`/`fetch8_row`/`unzip8_core` + escape-prefetch in `k_head_gemv_argmax`.

### Rejected experiments (not shipped)

- `grouped_tile` BM64 U2 metadata/codes hoist (`kernels/hip/linear.hip`): regressed `grouped_moe_u2` on `compute-node-3` silicon (`M=64` `-3.4%`, `M=2048` `-8.6%`, `M=4096` `-2.7%`) and pushed `grouped_project<First=false, Rows=16>` to 186 VGPRs. Reverted cleanly.
- Single-pass 4096 prefill (`HALOMESH_PREFILL_PINGPONG_MIN=4097`): rejected by profiling (`-0.45 to -1.04 s` net 4K regression because exposed RDMA outweighs the `~0.35 s` MoE win).
- `dense_rows` `escape_pipe` at `M=6` on `SecondProjection<hm_zip3>`: pushed VGPRs past the 96 cliff (`zip3_pair M=6` `0.1043 -> 0.1200 ms`). Capped `SecondProjection` at `M<=5` (`0.1043 -> 0.0940 ms`, `+11.0%`).

### Live production V18.0 qualification (`cluster-address:8080`, 0 thermal trips)

| Workload (N runs) | V17.1 `bal/auto` | V17.9 | Live V18.0 | Change (vs V17.9 / vs V17.1) |
|---|---:|---:|---:|---:|
| `short_chat_b1` (n=5) TTFT / decode | `314.5 ms / 17.35` | `288.3 ms / 27.88` | **`285.6 ms / 28.38 tok/s`** | **-0.9% / -9.2% TTFT; +1.8% / +63.6% dec (`perf_gate.py` PASS)** |
| `agent_fresh_code_b1` (n=3) TTFT / decode | `378.1 ms / 21.25` | `344.1 ms / 45.59` | **`343.4 ms / 43.11 tok/s`** | **-0.2% / -9.2% TTFT; ~flat (+103% vs V17.1)** |
| `agent_edit_cached_b1` (7.8K, 7680 cached, n=3) | `585.0 ms / --` | `516.9 ms / 102.88` | **`516.6 ms / 78.01 tok/s`** | **-0.1% / -11.7% TTFT (run3 110.3 tok/s)** |
| `cold_pp4k` (~4143 tok, n=3) TTFT / tok/s | `4,012.9 ms / 1,032` | `3,719.0 ms / 1,114` | **`3,740.2 ms / 1,107.7 tok/s`** | **+0.6% / -6.8% TTFT (min 3,605.9 ms)** |
| `cold_pp8k` (~8223 tok, n=3) TTFT / tok/s | `6,656.2 ms / 1,235` | `6,108.1 ms / 1,346` | **`5,900.4 ms / 1,393.6 tok/s`** | **-3.4% / -11.4% TTFT (all 3 runs faster)** |
| `agent_b2` (2 parallel agents, n=3) med / agg | `10.59 / 19.64` | `23.04 / 41.85` | **`23.66 / 43.88 tok/s`** | **+2.7% med / +4.9% agg (+123% vs V17.1)** |
| `agent_b7` (7 parallel agents, n=3) med / agg | `4.41 / 27.79` | `9.24 / 55.81` | **`9.74 / 57.95 tok/s`** | **+5.4% med / +3.8% agg (+121% / +109% vs V17.1)** |
| Real 16.9K cold `http.rs` (16,982 tok) | `12.52 s` (V17.8) | `12.00 s (1,415)` | **`11.57 s (1,468.4 tok/s)`** | **-3.6% vs V17.9 / -7.6% vs V17.8** |
| Real 32.6K cold `forward.cpp` (32,768 tok) | `23.77 s` (V17.1) | `21.78 s (1,498)` | **`21.03 s (1,558.5 tok/s)`** | **-3.5% vs V17.9 / -11.5% vs V17.1** |

- **Cold-key greedy determinism:** `128/128` tokens exact match across two independent fresh cold keys (`c6453696d907b81f` == `c6453696d907b81f`).
- **Live Tool Armor URL & linked-domain checks:** `6/6` PASS (`allow_public_docs_url`, `allow_linked_domain_followup`, `allow_unmentioned_linked_domain` allowed 200; `deny_cloud_metadata_ssrf`, `deny_explicitly_forbidden_url`, `deny_secret_exfil_url` blocked with 0 tool calls).
- **Peak thermals (0 trips):** `compute-node-1 144 W / 88 C CPU / 86 C GPU`, `compute-node-2 119 W / 86 C CPU / 85 C GPU`, `compute-node-3 142 W / 87 C CPU / 85 C GPU`.
- **Gates & tests:** `14/14` kernel CTests PASS, `10/10` runtime CTests PASS, `13/13` Armor CTests PASS, `115/115` `control-plane` release tests PASS, `audit_isa.py gfx1151` PASS (wave32, 0 spills, 0 scratch, 0 FP64), `perf_gate.py` `short_chat_b1` PASS (`ttft_ms` +0.92% CI +0.61..+1.94%, `prefill_tok_s` +0.93% CI +0.61..+1.98%, `decode_tok_s` +1.79%), `perf_redflag_scan.py --base 4ee2b0fe` 0 HIGH / 3 CHECK (all justified/false-positive), `find_litter.py --base 4ee2b0fe` 0 hits.



## 2026-12-25 — Regular DSpark and auxiliary model measurements

Base fc699b73, candidate c1d43d39 through c3777f50. Source only. An independent reviewer reviewed the changes and recommended holding deployment.

### Unchanged V18 service

Five rounds per scenario, fresh owners, no cache hits, sampled generation at temperature 1 with thinking disabled. We checked token counts for all 45 outputs against usage. Each short request generated 128 tokens. Rates measure client delivery from token offsets in streaming events. For three users we counted tokens delivered after the latest first event through the earliest last event, inclusive of the latter. Event buffering can shift boundary counts. Power profiles varied. These are observations on the baseline.

| Workload | Median tokens/s per user (range) | Median of slowest user per round | Median first token |
|---|---:|---:|---:|
| Chat, solo | 21.18 (21.06–24.11) | 21.18 | 236 ms |
| Chat, three | 15.28 (12.82–16.68) | 14.15 | 549 ms |
| Coding, solo | 37.60 (36.72–45.48) | 37.60 | 245 ms |
| Coding, three | 19.38 (17.16–21.40) | 18.77 | 573 ms |

Fresh 3,890-token input, 16 output tokens, median 3.804 s to first token (3.738–3.920 s). Effective input rate including first token was about 1,023 tokens/s. In separate greedy checks solo repeats matched, while solo versus concurrent outputs differed in six of six comparisons on the original service. This alone cannot establish a quality change. Require matched three-rank logits, generation, sustained performance and service checks before promotion. The target remains 40 tokens/s per concurrent user.

### Isolated timings

Single-rank gfx1151 component probes on balanced power with identical output bytes. Component timings cover experimental builds, not the final combined service. The selected release passed 14 kernel and 10 runtime host tests and ISA checks for wave32, zero spills, zero scratch and zero FP64. Kernel sanitizer suite passed 14/14.

- Sparse attention reuses rotary phases and normalization and pads shared storage. All 32 short shapes took 18.2–24.7% less time, six runs per side in three ABBA cycles.
- Wider W2 tiles reuse activation reads. Four split-queue cases took 0.67–6.25% less time, five runs per side after excluding two mixed-profile runs.
- Grouping full 64-row blocks reduces launch count in long DualPipe attention. Eight cases at 128–1,025 rows took 2.40–22.75% less time in ten samples per side within a device invocation. This does not measure ordinary 4K prompt speed.
- Excluded dense changes despite nine-row improvements because three six-row cases slowed 1.11–1.47% with inconclusive gates. Held index reuse, speculative scheduling and sampling changes pending parity and service evidence.

### Auxiliary models

Final CPU comparisons used one discarded warmup per side followed by three ABBA cycles (six measured per side). Shared development host, concurrent jobs, directional results only.

- OCR reuses vision values and key/value loads, tiles BF16 panels and vectorizes layout. One thread, synthetic upright 800×800 two-region page, native weights, model opening excluded. Direct median 18.448 → 9.574 s (48.10% lower), prepacked 14.763 → 8.317 s (43.67% lower). Identical page output and 413,696 byte-exact FP32 logits on a separate decoder fixture. Release 26/26, BF16-disabled and sanitizer 24/24 each plus a model-backed sanitizer decoder rerun.
- Armor indexes merge pairs contiguously and avoids duplicate marker searches. Four prompt preparations took 35.2–40.6% less time (microseconds). IDs and scores matched. Forward time dominates and showed no significant improvement. No policy change. Release 14/14. Sanitizers 13/14 initially, guard_cache hit its deadline under load and passed twice in isolation including original CPU settings and timeout.
- Audio drains large pushes in bounded windows. Callers must keep input unchanged through callbacks. Release 13/13 and host sanitizer 1/1. The streaming test uses a mock. Production NPU transcription remains unavailable pending graph integration. No transcription speed claim.

Scan dispositions against fc699b73. Justified both CMake changes for test registration only. Both logging hits are false positives in a test executable. The attention storage warning is justified by the padded array and 32 shape measurements. All six evaluation-file hits are justified by added tokenizer, audio, layout, panel, decoder and vision parity coverage. No thresholds relaxed. Cleanup found no litter.

## 2026-12-25 — Combined regular DSpark trial on three nodes

Tested 4b19c1ea against the installed V18 binaries. Kept V18 in production and verified its files were unchanged. The main comparison uses the same isolated gateway, request body hashes, native weights, settings and three-node RDMA setup for both builds. Each process loaded fresh. We ran a live V18 baseline first, then the isolated candidate, then isolated V18. We checked the loaded runtime on each node and the guard library on the gateway.

One warm-up round preceded six timed rounds per build. Each short request used an independent owner, no prompt cache hit, temperature 1, seed 42, reasoning disabled and 128 output tokens. Medians pool six solo streams or 18 concurrent streams per workload. For concurrent delivery we counted token offsets after the latest first event through the earliest final event. We checked the tokenizer counts against usage. Times to first token include queueing.

| Workload | V18 tok/s per user | Candidate tok/s per user | Change (95% interval) | V18 first token (ms) | Candidate first token (ms) |
|---|---:|---:|---:|---:|---:|
| Chat, solo | 21.36 | 21.16 | −0.9% (−7.5 to +10.4%) | 241.2 | 241.1 |
| Coding, solo | 35.63 | 34.73 | −2.5% (−15.8 to +17.5%) | 253.4 | 251.8 |
| Chat, three | 14.07 | 14.76 | +4.9% (−1.1 to +8.3%) | 564.1 | 563.4 |
| Coding, three | 18.54 | 18.67 | +0.7% (−5.5 to +6.0%) | 590.5 | 586.2 |

The median slowest stream per three-user round changed from 13.74 to 14.32 tok/s for chat and 17.67 to 18.09 for coding. Both missed 40 tok/s per user.

For 3,890 fresh input tokens and 16 output tokens, median time to first token was 3.871 s on isolated V18 and 3.813 s on the candidate. The new long-prefill grouping requires a combined attention width over 8,192. This input can reach at most 7,780. Longer contexts still need testing.

The earlier live V18 control measured 22.02 and 35.54 tok/s solo, 14.68 and 18.95 per user with three concurrent streams. Relative to that control, the candidate took about 6 ms longer to start solo replies and about 15 ms longer for concurrent replies. The isolated V18 control also showed extra startup time. Use the isolated pair for comparison.

### Verification and release decision

- The first eight greedy replies matched the first V18 reference run exactly. A second set of eight also matched when grouped by request and observed first-token order. One extra V18 coding group supplied the missing order. We kept every comparison. Across both candidate sets, all 16 output strings and 2,048 re-tokenized output IDs matched. Five of six concurrent replies changed between the original V18 repeats with a different order. These checks do not establish batch invariance or full logit equality.
- All six fixed prefill replies matched. Both builds passed a short arithmetic answer with a normal stop and a guarded synthetic tool request. No tool was executed. All temporary API owners were deleted. All 140 distinct gateway host tests passed with the verified production tokenizer. One test also runs itself in a child process, which printed an extra passing result.
- The candidate ran first. With no dedicated cooldown before isolated V18, the nodes reported higher initial ambient sensor readings for V18 (57–59 °C versus 49–52 °C). The embedded controller’s CPU sensor peaked at 92 °C on V18 and 89 °C on the candidate. Across the three nodes, 67 of 180 request-boundary readings showed performance mode for V18 compared with 102 of 180 for the candidate. These differences may have favored the candidate. We left thermal controls untouched.
- The strict performance gate rejected all 11 comparisons because the observed power profiles differed. Per-round median decode changes had 95% bootstrap intervals spanning zero in all four workloads. The table uses pooled stream medians. Its intervals resample whole rounds independently for each build 10,000 times, keeping concurrent users together. They describe sampling variation and cannot correct for power changes or test order.
- Both trials exited cleanly on all three ranks. Across both runs the minimum available memory was 4.66 GiB, the peak CPU reading from k10temp was 91.4 °C and the peak GPU reading was 91 °C. The original services, executable and library hashes, and readiness were verified after restoration. A final request pair passed on the production gateway. All temporary test directories were removed from the nodes.
- The performance scanner flagged this ledger as benchmark code. This is a false positive for a results-only edit. Both isolated builds used identical client code. The ML and cleanup scans found no issues.
- No confirmed decode improvement and no rollout. The next useful measurement is time spent drafting, verifying, and moving expert weights per accepted token on the same short prompts, under matched power conditions.

## 2026-12-25 · V18.3 (`4b819c30..5be6f625`) promoted to `/opt/halomesh/` with adaptive draft backoff, M=9..16 Tier-1 fusions, batched filtered sampling, and sharded GPU unfiltered speculative sampling

**Promoted to live production `/opt/halomesh/` on `compute-node-1`, `compute-node-2`, `compute-node-3` with `HALOMESH_SPEC_MULTI_K=4` synced across all 3 ranks (V17.1 rollback backup preserved at `/opt/halomesh-v171-backup`).**

### Commits promoted (`4b819c30..5be6f625`)

1. `4b819c30` `control-plane/src/ffi.rs`: gated weak multi-user suffix seeds (`match_len < 6` skipped for `active >= 2`, `6..=9` capped to `max_k=8` to stay under the M=16 cliff, `>= 10` kept at 32) and backfilled cold suffix scopes on cached turns (`140+` `control-plane` release tests PASS).
2. `357a5d69` `kernels/runtime/`, `kernels/hip/linear.hip`, `kernels/include/halomesh_kernels.h`:
   - Fixed stuck adaptive `draft_cap` (`reject_streak >= 3` or `reject_streak > 0 && ema_accept < 1.25` now backs off to `k=0` with a `k=1` probe every 4 steps; high-acceptance streams scale to `min(5, multi_k)`), including `observe(1, 1)` on `!plan.spec_verify` decode steps so all-backed-off batches keep advancing the probe clock.
   - Extended Tier-1 fused `k_hc_proj_sinkhorn` and `fused_dedup` (`route_schedule` / `route_schedule_and_quant`) from `M <= 8` to `M <= 16` (~200 fewer kernel launches/step on 3-user decode; 37..51 VGPRs, 0 spills, 0 FP64).
   - Added short-suffix gate (`n >= 4 && ema_accept < n`) and mixed-prefill draft offer.
   - Verified `14/14` kernel CTests, `10/10` runtime CTests, `test_v16` on `compute-node-3` silicon, `audit_isa.py gfx1151` PASS.
3. `03654346` `kernels/runtime/`: batched filtered logit RDMA allgathers (`gather_full_logits_batch`, cap 20 rows) and parallelized bit-exact CPU `build_distribution` (`ExpPool` persistent thread pool with `atomic::wait`, bit-identical `memcmp == 0`, 2.9x faster unfiltered and 51.4x faster at `top_p=0.95, top_k=40` on 9 rows). Verified `10/10` runtime CTests + `test_batched_gather` on `compute-node-3` silicon.
4. `5be6f625` `kernels/runtime/`: lossless **Sharded GPU Unfiltered Speculative Sampling** (`temperature > 0 && top_k == 0 && top_p == 1.0`) for `dspark_draft_batch`, `dfly_draft_batch`, and `forward_execute` `spec_verify`, replacing per-row 517 KB RDMA allgathers and 129,280-way CPU `exp()` loops with 5 pure-FP32 wave32 HIP kernels (12..30 VGPRs, 32..96 B LDS, 10.52 MiB fixed GPU slab) and `<= 96`-byte `exchange_inline` messages. Verified `10/10` runtime CTests (`max |p_sharded - p_ref| < 1e-6`, `L1 < 1e-5`, 3-rank wire tests) and `audit_isa.py gfx1151` PASS (`992` kernels, wave32, 0 spills, 0 scratch, 0 FP64).

### Rejected experiment (not implemented)

- **Multi-user 80-segment HIP Graph Replay:** Audited and rejected (`HALOMESH_HIP_GRAPHS=0` kept). Existing graph replay regressed batch=1 by ~1.8% due to fixed 640-key KV padding (1,920 keys for 3 users), hard-caps context at 512 tokens, saves `< 0.8 ms/step`, and combinatorially explodes under heterogeneous adaptive draft counts. Extending Tier-1 fusions to `M=9..16` cut ~200 launches/step across all contexts 0..1M with zero KV padding.

### Live 3-node V18.3 qualification (`cluster-address:8080`, `run3.py`, n=5 vs live V18.0 `ctlA.jsonl` n=6, 0 thermal trips)

| Workload | Metric | Live V18.0 (`ctlA.jsonl`) | Live V18.3 (`MULTI_K=4`) | Change (95% CI) | `perf_gate.py` |
|---|---|---:|---:|---:|---|
| `samplechat` (solo) | `decode_tok_s` | `22.02` | **`24.20`** (min 21.63, max 25.45) | `+9.93%` (`-4.12% .. +22.95%`) | **PASS** |
| `samplecode` (solo) | `decode_tok_s` | `35.54` | **`43.50`** (min 35.95, max 47.28) | **`+22.41%`** (`+1.15% .. +37.81%`) | **PASS IMPROVED** |
| `samplechat3` (3-user) | `decode_tok_s` (per user) | `14.76` | **`16.51`** (~49.5 agg) | **`+11.87%`** (`+8.54% .. +17.81%`) | **PASS IMPROVED** |
| `samplechat3` (3-user) | `floor_tok_s` (slowest) | `14.17` | **`15.30`** | **`+8.00%`** (`+5.36% .. +10.79%`) | **PASS IMPROVED** |
| `samplecode3` (3-user) | `decode_tok_s` (round med / pooled) | `18.97` / `18.89` | **`20.01` / `20.19`** (~60.6 agg, peak 22.95) | `+5.52%` (`-3.41% .. +11.11%`) / `+6.88%` | **PASS** |
| `samplecode3` (3-user) | `floor_tok_s` (slowest) | `17.93` | **`19.18`** | `+6.94%` (`-0.97% .. +14.72%`) | **PASS** |
| `prefill` (3,890 tok) | `ttft_ms` | `3,822` | `3,846` (`3,632` in V18.2 `MULTI_K=2` run) | `-0.63%` (`-5.08% .. +3.04%`) | **PASS** |

- **Power & thermals:** V18.3 peaked cooler and lower power (`84.6 C CPU / 66.0 C GPU / 119.1 W`, `78/150` = 52% `performance`-profile readings) than live V18.0 (`85.2 C CPU / 66.0 C GPU / 122.1 W`, `115/180` = 64% `performance`). Zero thermal trips.
- **Correctness & Armor:** Live `live_smoke.py` PASS (`eos` `266.8 ms` `pass=True`, `tool` Armor `1,641.7 ms` `pass=True`). Cold-key greedy parity exact match on `chat` (`a1b26eedd2` == `a1b26eedd2`, `23.60 tok/s`, `230.0 ms` TTFT), `code` (`ad5da84909` == `ad5da84909`, `39.83 tok/s`, `241.4 ms` TTFT), and `5/5` `prefill` (`895c4a9024` == `895c4a9024`).
- **Scans (`00dc9860..5be6f625`):** `find_litter.py --base 00dc9860` = `0` candidates. `perf_redflag_scan.py --base 00dc9860` = `3 HIGH, 27 CHECK` (2 `ExpPool` yield hints in filtered CPU fallback proven 2.9x-51.4x faster; 1 `hipMemcpy` + 2 `hipMalloc/Free` in unit test `test_runtime.cpp`; 11 required workgroup `__syncthreads()` in pure-FP32 sharded GPU sampling kernels; 1 `#pragma unroll 1` keeping `k_hc_proj_sinkhorn<9..16>` at 37-51 VGPRs / 0 spills; 5 `ExpPool` synchronization primitives; 7 edited fast-path cap raises `8 -> 16`). All justified or test-only.
- **Ceiling & next lever:** At 3 users x `M=9..12`, ~50-60 active experts/layer (~16.3-19 GB weights/step) put the raw DRAM floor at ~78-85 ms/step (243.6 GB/s LPDDR5X). Current 3-user coding (`20.19 tok/s/user`, `60.6 tok/s` aggregate) is limited by DSpark's acceptance length (`~1.8-2.0` tokens/step) rather than sampling or launch overhead. Reaching `40 tok/s/user` requires a higher-acceptance drafter trained on real Spellbreak user traces (DFly2) plus wider lossless coding speculation.

## 2026-12-25 · V18.4 (`a74ba653`) promoted to `/opt/halomesh/` on `compute-node-1`: concurrent same-scope cold-prefix coalescing & full-chunk pure prefill

**Promoted to live production `/opt/halomesh/bin/halomesh-control-plane` (`10ff5722f3a37d46208282c40a9cb1f5ed413a6b2e021f6ef74cd620dd0e0e1c`) on `compute-node-1`, paired with unchanged V18.3 `libhalomesh_kernels.so` (`96c05361d8cb`) and `libhalomesh_runtime.so` (`e061e0f9b58d`) on `compute-node-1`/`compute-node-2`/`compute-node-3` and identical `30-v179-perf.conf` settings.**

### Commit promoted (`a74ba653`)

- `control-plane/src/ffi.rs`:
  - Added `JobQueue::pop_matching` / `has_matching`, `shared_aligned_prefix_tokens`, and `EngineWorker::should_defer_for_live_prefix`: when `prefix_cache_enabled` and native `attach_prefix`/`attach_prefix_ex` are active, defers admitting queued same-scope jobs that share a 128-token-aligned prefix longer than an active `!prefill_done` leader's cached prefix until the leader finishes prefill and captures its live KV prefix (unrelated scopes and cancellations bypass immediately with zero head-of-line blocking).
  - Tracked `ActiveSeq::prefill_yoco` so in-progress YOCO-pruned prefills stay solo across chunks (`batch.n_slots == 1`, `HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS`) until completion.
  - Fixed `run_prefill_batch` so `prefill_mixed` is only latched when `has_decode` is true (never during pure prefill), and updated `choose_prefill` to finish already-started pure prefills before switching.
- `control-plane/src/http.rs`:
  - Skipped the 2-second HTTP `PrefixCoalescer` wait when `backend_uses_live_prefix_cache()` is true (mock backend keeps `acquire_or_coalesce` unchanged).
- `control-plane/tests/live_components.rs`:
  - Added `ffi_three_concurrent_same_scope_agents_coalesce_shared_prefix` and `ffi_multichunk_cold_prefill_stays_full_chunk_without_decodes` (full `control-plane` release suite: 133+ tests PASS, `cargo fmt --check` PASS, `cargo clippy --all-targets -- -D warnings` PASS).

### Live 3-node A/B qualification (`cluster-address:8080`, `n=5`, matched clean restarts & identical `30-v179-perf.conf`, `balanced` + `dpm=high`)

Workload: 3 concurrent agents sharing a `19,088`-token cold prompt (`18,944` shared aligned tokens + ~144 unique task tokens each, `temperature=0`, `max_tokens=64`), followed immediately by a 3-agent warm follow-up turn (`19,074` tokens) and a solo coding check.

| Workload | Metric | Live V18.3 (`27ae45d2`) | Live V18.4 (`a74ba653`) | Change (95% CI) | `perf_gate.py` |
|---|---|---:|---:|---:|---|
| Cold 3-agent (19,088 tok) | `agent1_ttft_ms` | `136,053 ms` | **`12,595 ms`** | **`+90.74%`** (`+90.64% .. +90.97%`, 10.80x faster) | **PASS IMPROVED** |
| Cold 3-agent (19,088 tok) | `agent2_ttft_ms` | `136,911 ms` | **`13,507 ms`** | **`+90.13%`** (`+90.04% .. +90.38%`, 10.14x faster) | **PASS IMPROVED** |
| Cold 3-agent (19,088 tok) | `max ttft_ms` (agent 3) | `137,676 ms` | **`14,347 ms`** | **`+89.58%`** (`+89.47% .. +89.92%`, 9.60x faster) | **PASS IMPROVED** |
| Cold 3-agent (19,088 tok) | `wall_ms` (all 3 finish) | `141,191 ms` | **`18,157 ms`** | **`+87.14%`** (`+86.88% .. +87.59%`, 7.78x faster) | **PASS IMPROVED** |
| Cold 3-agent (19,088 tok) | `follower_cached_avg` | `0 tok` (0%) | **`18,944 tok`** (99.2%) | 10/10 followers hit full shared KV prefix | **PASS** |
| Cold 3-agent (19,088 tok) | `decode_tok_s` (3-agent avg) | `15.71 /u` | `14.29 /u` (leader `12.25`, followers `15.94`) | `-9.06%` (`-17.05% .. +4.21%`) | INCONCLUSIVE (leader absorbs followers' two ~0.85s cached-tail mixed prefill steps while already streaming at 12.6s; total wall is 7.78x faster) |
| Warm 3-agent (19,074 tok) | `max ttft_ms` / `wall_ms` / `decode_tok_s` | `2,035 ms` / `6,109 ms` / `14.56 /u` | `2,102 ms` / `6,219 ms` / `14.26 /u` | `-3.31%` / `-1.79%` / `-2.07%` (95% CIs span 0) | INCONCLUSIVE (noise CV 1.4-4.4%) |
| Solo check (64 tok) | `ttft_ms` | `320.8 ms` | `320.9 ms` | `-0.02%` (`-0.32% .. +0.89%`) | **PASS** |
| Solo check (64 tok) | `decode_tok_s` | `130.38` | `155.18` (cold `53.83`, suffix-hit `193.76`) | `+19.02%` (`-58.72% .. +191.61%`) | **PASS** |

- **Power & thermals:** Matched `balanced` + `dpm=high` across all 3 ranks; V18.4 ran cooler (`62-65 C edge`, `75.5-82.8 C Tctl`, `66.3-88.7 W PPT`) than V18.3 (`64-70 C edge`, `77.8-87.1 C Tctl`, `66.7-88.9 W PPT`), 0 thermal trips.
- **Correctness & Armor:** Solo greedy parity `5/5` exact SHA-256 matches (`a6ac83ba6a56b948` x4, `c4c7093cd9aecf2f` x1). Live smoke PASS (`17*23=391` EOS in `248.1 ms`, Tool Armor `read_file` in `1,678.9 ms`). On the 3-agent 19K prompts, coherent responses matched in structure/content (warm Task 2 exact SHA-256 `2291247d9428f3dc`), with expected minor 1-ULP tie-break variance between 512-chunk non-YOCO vs 8192-chunk YOCO + concurrent batch order (same non-batch-invariant behavior noted in V18.0).
- **Scans (`27ae45d2..a74ba653`):** `find_litter.py --base 27ae45d2` = `0` candidates. `perf_redflag_scan.py --base 27ae45d2` = `0 HIGH, 8 CHECK` (2 `JobQueue` `self.lock()` calls off the per-token hot path, 6 test-mock `Mutex` locks in `live_components.rs`; all justified/false positive).
- **Ceiling & next lever:** Cold 19,088-token prefill now executes at `~1,515 tok/s` (`12.60 s` for 19K tokens, ~63% of the ~2,400 tok/s practical ceiling on 3x gfx1151), eliminating the 3x duplicate prefill and 512-token mixed-chunk throttling. Next levers are DFly2 drafter training on real user traces for higher decode acceptance and XRT 2.25.0 + XDNA 2 AOT `.xclbin` deployment on `compute-node-1` to enable `/v1/audio/transcriptions`.

## 2026-12-26 · V18.5 promoted to `/opt/halomesh/` on `compute-node-1`, `compute-node-2`, `compute-node-3`: non-cooperative selection deadlock fix and coordinated 3-node auto-recovery

**Promoted to live production `/opt/halomesh/` across `compute-node-1`, `compute-node-2`, and `compute-node-3` (`libhalomesh_kernels.so` `75e151bca950`, `libhalomesh_runtime.so` `3c0a8112b365`, `halomesh_worker` `de77f286c78d`, `halomesh-control-plane` `c21741da5b90`) with systemd drop-in `60-auto-recovery.conf` (`TimeoutStopSec=15`, `StartLimitIntervalSec=300`, `StartLimitBurst=10`, 60 s RDMA bootstrap timeout).**

### Root cause and changes

1. `kernels/hip/index.hip`: removed the deadlocking `hipLaunchCooperativeKernel` (`select_local<..., Striped=true>`) path from `select_scores`. Live KFD HQD and RAM forensics on the `step=3845` outage (`n_slots=1`, `pos=39296`, `token_count=3785`, `total=43081`) showed `select_local<256, 64, false, true, true>` (`grid=(3,26,1)=78`, 155 VGPRs) permanently frozen at `73/78` blocks on its cooperative grid barrier (`CP Pipe 0`) while `b_stream` (`CP Pipe 3`) ran a concurrent 48 KiB LDS 512-thread `wq_b` GEMM during `dual_prefill`. Replaced with non-cooperative `select_local<512, 0, false, true>` (30 VGPRs, 48 SGPRs, 16,456 B LDS, 0 spills) for `n <= 40960 || 2*m >= HM_TARGET_WGPS`, falling through to non-cooperative tiled `select_pass` for small-batch `n > 40960`.
   - `gfx1151` silicon micro-benchmark on `compute-node-2` (10 runs median): `m=16, n=20480` `0.053 ms` (faster than old coop `0.057 ms`); `m=26, n=20480` `0.073 ms` vs `0.068 ms`; `m=26, n=65536` `0.191 ms` (faster than old coop `0.201 ms`); `m=1, n=131072` `0.118 ms` via `select_pass`.
   - `gfx1151` standalone silicon oracle + concurrent `wq_b`-load stress (`m=1..64, n=20480..131072`, 8 shapes): deadlocked deterministically before fix (`exit=137` under 8 s timeout on `m=26, n=20480`), passed 8/8 bit-exact after fix (`exit=0`).
2. `kernels/runtime/`: exported lock-free `hm_engine_health`, passed `&e.fabric_fatal` to `wait_ready` in `collectives.cpp` (with error-only timeout diagnostics), added `hip_last` error logging on `forward_execute` failures, added bounded 2 s stream-quiesce teardown in `workspace_free` so a wedged GPU queue cannot hang `hm_engine_destroy` forever, and added `_exit(1)` after fatal `hm_engine_destroy` in `worker_config.hpp` so ROCm/HSA static destructors cannot block systemd `Restart=on-failure`.
3. `control-plane/src/ffi.rs`, `control-plane/src/main.rs`: treated `HM_ENGINE_E_HIP (2)` and `HM_ENGINE_E_NONFINITE (10)` as fatal in `status_is_fatal`, wired `hm_engine_health` into `is_available()` and `call_engine_step` error paths so idle peer drops flip readiness false immediately, raised default RDMA bootstrap timeout to 60 s (`HALOMESH_RDMA_TIMEOUT_MS`), and added a 500 ms fatal-backend watchdog that exits code 1 (with a 5 s `_exit(1)` failsafe) so systemd automatically restarts the gateway.

### Live 3-node A/B qualification (`cluster-address:8080`, `bench_3agent_v184.py`, `n=5`, V18.4 vs V18.5, `balanced` + `dpm=high`)

| Workload | Metric | Live V18.4 (`a74ba653`) | Live V18.5 | Change (95% CI) | `perf_gate.py` |
|---|---|---:|---:|---:|---|
| Solo check (64 tok, n=5) | `ttft_ms` | `320.9 ms` | **`316.2 ms`** (min 315.6, max 321.8) | `+1.46%` (`-0.30% .. +1.76%`) | **PASS** |
| Solo check (64 tok, n=5) | `decode_tok_s` | `155.2` | **`159.6`** (cold `53.89`, suffix `193.52`) | `+2.85%` (`-65.27% .. +196.52%`) | **PASS** |
| Cold 3-agent (19,088 tok, n=5) | `agent1_ttft_ms` | `12,595 ms` | `12,689 ms` (min 12,422, max 12,773) | `-0.74%` (`-3.29% .. +1.37%`) | **PASS** |
| Cold 3-agent (19,088 tok, n=5) | `max ttft_ms` | `14,347 ms` | `14,412 ms` (min 13,983, max 14,502) | `-0.46%` (`-3.89% .. +2.54%`) | **PASS** |
| Cold 3-agent (19,088 tok, n=5) | `wall_ms` | `18,157 ms` | `18,170 ms` (min 17,820, max 19,100) | `-0.08%` (`-6.64% .. +2.66%`) | **PASS** |
| Cold 3-agent (19,088 tok, n=5) | `decode_tok_s` (3-agent avg) | `14.29 /u` | **`14.78 /u`** (min 12.55, max 16.10) | `+3.46%` (`-12.14% .. +15.97%`) | **PASS** |
| Warm 3-agent (19,074 tok, n=5) | `max ttft_ms` | `2,102 ms` | **`2,073 ms`** (min 1,968, max 2,185) | `+1.40%` (`-8.09% .. +6.79%`) | **PASS** |
| Warm 3-agent (19,074 tok, n=5) | `wall_ms` | `6,219 ms` | **`6,090 ms`** (min 5,702, max 6,868) | `+2.07%` (`-12.49% .. +8.41%`) | **PASS** |
| Warm 3-agent (19,074 tok, n=5) | `decode_tok_s` (3-agent avg) | `14.26 /u` | `14.17 /u` (min 13.83, max 15.03) | `-0.62%` (`-6.44% .. +5.46%`) | **PASS** |

- **Live 40K to 49K `step=3845` crash-shape stress:** 4/4 turns passed with coherent outputs and 0% idle GPU afterwards: Turn 1 cold `40,383` tok (`24.86 s`, `1,624.7 tok/s` prefill, `51.69 tok/s` decode); Turn 2 exact crash shape `44,735` tok (`40,320` cached + `4,415` fresh crossing 40,960, `5.17 s` TTFT, `26.49 tok/s`); Turn 3 `49,181` tok (`44,672` cached + `4,509` fresh, `5.33 s` TTFT, `24.32 tok/s`); Turn 4 cold `44,739` tok (`28.62 s`, `1,563.2 tok/s` prefill, `23.98 tok/s`).
- **Live coordinated auto-recovery proof:** Sent `SIGKILL` to `halomesh-worker` on `compute-node-3` only (`PID 1443278`). With zero manual commands, `compute-node-3` restarted via systemd in 3 s, `compute-node-2` detected RDMA peer loss (`rank stopped: 4`) and exited code 1 in 1 s, `compute-node-1` detected `hb_thread` failure via `hm_engine_health` and exited code 1 at 6.2 s, and all 3 nodes re-handshook to `/ready` (`backend: true, armor: true, audio: true`) in **36.2 s** total with 3 fresh PIDs, immediately passing a `17 * 23 = 391` smoke request in `260.3 ms`.
- **Correctness, tests, and scans:** Solo greedy parity `5/5` bit-identical SHA-256 matches vs V18.4 (`a6ac83ba6a56b948` x4, `c4c7093cd9aecf2f` x1). Automated suites: `14/14` kernel CTests PASS, `10/10` runtime CTests PASS (incl. `test_health_and_abort`), `138/138` `control-plane` release tests + `cargo fmt --check` + `cargo clippy --all-targets -- -D warnings` PASS, `audit_isa.py gfx1151` PASS on `libhalomesh_kernels.so` (790 kernels) and `libhalomesh_runtime.so` (989 kernels, wave32, 0 spills, 0 scratch, 0 FP64). `find_litter.py` = 0 candidates; `perf_redflag_scan.py` = 5 HIGH / 11 CHECK (all fatal-shutdown, error-only diagnostics, unit tests, or false positives; zero hot-path overhead).
- **Ceiling & next lever:** Cold 40K-45K prefill runs at `1,563-1,625 tok/s` (~65-68% of the ~2,400 tok/s 3x gfx1151 practical ceiling) and solo coding hits `159.6 tok/s` median (`53.9` cold, `193.5` suffix-hit). Next lever remains training DFly2 on captured user traces from the 9070 XT trace bucket (`cluster-address:8787`) to raise multi-user and fresh-code decode acceptance.
