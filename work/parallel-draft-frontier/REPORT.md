# Parallel Drafting & Lossless MoE Compression Frontier

Date: 2026-12-29
Scope: Dev-only CPU research and first-principles math modeling (`taskset -c 5`, `ulimit -v 524288`, zero GPU/desktop access, zero tracked edits).
Artifacts: [frontier_model.py](/workspace/HaloMesh/work/parallel-draft-frontier/frontier_model.py), [test_frontier.py](/workspace/HaloMesh/work/parallel-draft-frontier/test_frontier.py).

## Bottom Line

On unfamiliar prose/code at `636 GB/s` (`3 x 212 GB/s`), the real lossless wall is **unique MXFP4 expert reads per step**, not BF16 dense weights or E8M0 scale entropy.

- **Mistral 5 Flash 422B (100+ tok/s unfamiliar prose):** `LDU-AA2` `DF11` (`42.50 ms` at `M=4`) alone cannot reach `100 tok/s` inside `M=4` (`tau >= 4.25` required, impossible since `tau <= 4`). The single largest Tier-0 lossless unlock is **exact zero-neuron skipping on `down_proj`**. Mistral 5 Flash's published `params.json` uses `"ffn_type": "squared_relu"` (2 matrices per expert, no gate matrix), so every intermediate neuron with `x <= 0` produces an exact `0.0` (`ReLU(x)^2 == 0`). With offline bit-exact neuron-major transposition of `down_proj` (`816 B/row`, exact integer `48` MXFP4 blocks/row) and `s = 0.85..0.92` zero rate (matching Nemotron-H's published `~92%` squared-ReLU sparsity in [BitSparse](https://arxiv.org/abs/2610.22256)), `M=4` routed bytes fall from `16.36 GB` to `9.60..10.13 GB`. Under the `LDU-AA2` `DF11` anchor, `M=4` drops from `42.50 ms` to **`31.88..32.71 ms` (`88.1..90.3 tok/s` even at unmodified MTP-3 `tau=2.88`)**. Pairing that with a `M=4` (`B=3`) `DSpine2`-style shared-KV / Token-Spine draft head lifting `tau` from `2.88` to **`3.28..3.42`** (just `+14..19%`, smaller than DSpine2's measured gains on RAG/Chat and Prose) crosses **`100.3..105.9 tok/s` losslessly**. Note a critical calibration warning in Section 4: `params.json` + the shard index imply more non-routed BF16 bytes than `LDU-AA2`'s `42.5 ms` anchor at `636 GB/s`, so verify actual shard dtypes/bytes before locking the millisecond target.
- **DeepSeek V4.1 Flash 1214 (3x / 5x / 10x lossless decode):** Base `M=1` AR is `29.91 ms` (`33.43 tok/s`; `3x = 100.3`, `5x = 167.2`, `10x = 334.3`). DeepSeek uses SwiGLU (`silu`), so exact-zero neuron skipping is **not** lossless here (thresholding like TEAL/CATS is Tier-2 lossy and quarantined). Under independent uniform routing (`alpha = 0`) at `636 GB/s`, **`3x` on unfamiliar prose is mathematically impossible at `M=6`** (`100%` accept ceiling = `94.84 tok/s = 2.84x`), and at `M=9` (`DSpine2-b8`) requires `tau >= 8.26 / 9` (`91.8%` full-block acceptance), whereas `DSpine2-b8` publishes `tau = 4.13` (RAG&Chat) / `4.42` (Weighted) -> **`50.1..53.7 tok/s` (`1.50x..1.61x`)**. In fact **`DSpine2 B=5 (M=6)` (`58.26 tok/s`, `1.74x`) beats `B=8 (M=9)`** on `636 GB/s` because 3 extra rows load `+12.12 GB` (`+19.06 ms`) of extra experts for only `+0.44` accepted tokens. **`5x` (`167.2 tok/s`) at `alpha = 0` is mathematically impossible below `M >= 40` even at 100% acceptance**, and **`10x` is impossible below `M >= 145`**. Reaching `3x..5x` losslessly on DeepSeek requires either **suffix hits** (`M = 48..512`, already live at `142.8..193.5 tok/s` on code edits) or **measured routing correlation `alpha >= 0.25..0.50`** combined with `DF11` and a much stronger drafter.
- **E8M0 / MXFP4 entropy compression is mostly exhausted:** `HaloMesh-dspine2` already ships `HMU2` (2-bit E8M0 palette + exception table), cutting rank-0 DSpark E8M0 scales from `5.80 GB` to `1.47 GB` (`74.6%` of the `1/17 = 5.88%` scale plane = **`4.39%` of total MXFP4 bytes**). Primary sources confirm 4-bit E2M1 nibbles sit near uniform entropy. Remaining lossless E8M0 headroom is at most `~1.5%` of routed bytes (`~0.4..0.6 ms/step`).

## 1. Existing `HaloMesh-dspine2` Baseline (Do Not Rediscover)

Inspected directly in `/workspace/HaloMesh-dspine2/` (branch `feat/dspine2-b8`, commit `db0143ab`):

- **`DSpine2-b8` is already implemented** in [dspine2.cpp](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp) (`1,549` lines, constants in [runtime_internal.hpp:65-81](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_internal.hpp#L65-L81)): `kDspine2Block=8`, `kDspine2CoreK=8192`, `kDspine2Pass1TopK=1024`, `kDspine2TopM=16`, `kDspine2Slots=16`, `kDspine2SpineDim=512`, `kDspine2TailInter=5120`, 4-layer aux fusion `[L21, L37, L38, L39]`, 2-hop Pre-MoE Token Spine, overlapped `tail_gu_h` paired GEMM behind Pass-1 RDMA allgather, zero-RAM local Core-8192 embed gather, rank-agreed stopping, and sparse-Q cyclic verification.
- **`DSpark`, `DFly2`, `Suffix`, deferred drafting, and sharded GPU sampling are already implemented** in [spec.cpp](/workspace/HaloMesh-dspine2/kernels/runtime/src/spec.cpp) (`1,313` lines): `DSpark` (`kMtpLayers=3`, `kMtpExperts=128`, `kMtpTopK=3`, `kMtpBlock=5`), `DFly2` (`kDflyRows=6`, `kDflySlots=16`, paired target KV/index sharing), `TokenHistory` 4-gram suffix drafter (`kSpecMaxDrafts=512`, graded caps `24/48/512`), HMP5 deferred drafting (`resolve_drafts`), and sharded unfiltered GPU speculative sampling (`kSpecQSlabRows=64`, `<= 96 B` inline exchanges).
- **Tree attention ABI already exists in kernels, unused in runtime:** [halomesh_kernels.h:306-315](/workspace/HaloMesh/kernels/include/halomesh_kernels.h#L306-L315) exposes `const uint16_t *tree` and `uint32_t tree_start` (up to 16 draft rows), while [forward.cpp:1055](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp#L1055), [forward.cpp:1102](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp#L1102), [forward.cpp:1144](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp#L1144), and [spec.cpp:451](/workspace/HaloMesh-dspine2/kernels/runtime/src/spec.cpp#L451) currently pass `pa.tree = nullptr; pa.tree_start = 0;`.
- **Lossless codecs already live:** `HMZ3` (`hm_zip3`, 3-plane BF16 exponent coding) in [packed.hpp](/workspace/HaloMesh/kernels/hip/packed.hpp) and `HMU2` (`hm_scales2`, 2-bit E8M0 palette + exception table, `5,803,868,160 -> 1,472,088,828 B` on rank-0 DSpark scales per [kernels/runtime/PERF_LEDGER.md:109](/workspace/HaloMesh-dspine2/kernels/runtime/PERF_LEDGER.md#L109)).
- **Live cluster anchors ([PERF_LEDGER.md](/workspace/HaloMesh-dspine2/PERF_LEDGER.md)):** measured GPU streaming read `243.60 GB/s/node` (`730.8 GB/s` cluster, vs conservative `636 GB/s = 3 x 212` used below); `V18.5` solo coding `159.6 tok/s` (`53.9` cold, `193.5` suffix-hit); `V18.3` solo chat `24.20 tok/s`; `V18.0` `DSpark` draft step `~7.5 ms` measured (`~4.1 ms` DRAM floor). Note that `PERF_LEDGER.md` explicitly records **no live target expert-ID / `alpha` trace yet**.
- **Existing negative result (do not retry blindly):** `DFly2-B6` lost live A/B on the installed fine-tuned checkpoint (`tau=2.01` vs DSpark `2.42` chat) because 160 attention tensors (7.44 GB) diverged from the base checkpoint DFly2 was trained on.

## 2. Primary-Source Survey: Tier-1 Proposal Boosters (Novel Prose vs Code)

All 24 primary URLs returned HTTP 200 in this session. Numbers below come verbatim from the opened arXiv HTML/abs pages and repo files.

| Method | Paper / Date | Lossless Tier | Draft Size / Cost | Novel Prose / Chat `tau` | Code `tau` | MoE Risk / Transferability |
|---|---|---|---|---|---|---|
| **DSpine2** | [arXiv:2612.42290](https://arxiv.org/abs/2612.42290) (2026-12-25) | Tier 1 | `B=7` (`1.30 ms` Qwen4-35B, `0.00 GiB` extra KV); `B=5` or `8` on DS-V4.1 | **Qwen4 Prose:** `4.018` (`T=0`) vs `Native MTP-6` `2.623` (`+53.2%`). **DS-V4.1 RAG&Chat (`T=0.6`):** `3.686` (`B=5`), `4.125` (`B=8`) vs DSpark `3.218` | **Qwen4 Code:** `4.557` (`T=0`). **DS-V4.1 Code&SWE (`T=0.6`):** `3.847` (`B=5`), `4.374` (`B=8`) vs DSpark `3.636` | Best published prose drafter. **Key trap on 636 GB/s MoE:** `B=8` costs `+19.1 ms` extra experts vs `B=5` on DS-V4.1. Using Token Spine at **`B=3..5`** fits Flash/DS best. |
| **DSpine** | [arXiv:2609.36173](https://arxiv.org/abs/2609.36173) (2026-09-28) | Tier 1 | 5L block, `K=16`, fused kernels | Qwen3-8B MT-Bench `4.11`/`3.79` (`T=0/1`), Arena-Hard `4.12`/`3.62` | HumanEval `4.94`/`4.63`, MBPP `4.98`/`4.61`, LCB `4.46`/`3.91` | Superseded by DSpine2 for hybrid/sparse KV sharing. |
| **DFly2** | [arXiv:2611.34776](https://arxiv.org/abs/2611.34776) (2026-11) | Tier 1 | 3L shared KV + index (`0` extra KV); 5x full LM head (`2.64-5.31 ms` in DSpine2 T5) | DS-V4.1 MT-Bench `3.03`/`2.91` (`T=0/1`) vs DSpark `2.82`/`2.67` | DS-V4.1 HumanEval `4.70`/`4.56`, MBPP `4.28`/`4.17`, LCB `3.76`/`3.38` | Without Top-1024 Pass-1 shortlist, 5-7 sequential LM-head calls hurt latency 2.0-2.6x (per DSpine2 Sec A.2). |
| **DFlash** | [arXiv:2602.06036](https://arxiv.org/abs/2602.06036) (2026-02-05) | Tier 1 | 5L block-16, 1 forward pass | Qwen3-8B MT-Bench `4.24`/`3.80` (`T=0/1`) | HumanEval `6.50`/`5.52`, MBPP `5.95`/`5.21`, LCB `7.27`/`6.69` | Full draft KV grows `4.45x` from `c=1` to `c=32` at 32K (DSpine2 T5). On Qwen3-Coder-30B-A3B, Alpaca drops to `2.22`. |
| **DDTree** | [arXiv:2604.12989](https://arxiv.org/abs/2604.12989) (2026-04-14) | Tier 1 | Best-first heap tree over DFlash marginals, `B in {16..1024}` | Qwen3-Coder-30B-A3B: Alpaca `2.22 -> 3.55`, MT-Bench `3.52 -> 5.36` (best of `B<=1024`) | HumanEval `8.02 -> 10.72`, SWE-bench Lite `3.61 -> 5.71` (`B<=1024`) | **Fatal MoE caveat:** peak speedups on H200 use `B=256..512` (Sec 5.3). On 636 GB/s MoE, even `M=16` activates `138.6/512` Flash experts (`108.5 ms` DF11, `41.1 tok/s`) and `85.5/384` DS experts (`119.0 ms`, `48.4 tok/s`). |
| **DSV4 Tree** | [arXiv:2609.24698](https://arxiv.org/abs/2609.24698) (2026-09-21) | Tier 1 | Matched-budget `k=2` tree (`D=5..8`) | ShareGPT: `D=5` `2.389 -> 2.681 (+12.2%)`, `D=8` `2.393 -> 2.839 (+18.6%)` | MBPP: `D=5` `2.663 -> 2.943 (+10.5%)`, `D=8` `2.678 -> 3.163 (+18.1%)` | Honest apples-to-apples MoE tree gain is **`+12..19%` `tau`**, up to **`+18.5%` throughput** on H-series datacenter GPUs where extra rows amortize better than `636 GB/s`. |
| **EAGLE-3** | [arXiv:2503.01840](https://arxiv.org/abs/2503.01840) (2025-03-03) | Tier 1 | Sequential AR draft steps (7 steps, tree 16/60) | L31-8B MT-Bench `6.13` (`T=0`), L33-70B `5.63` (`T=0`) | L31-8B HumanEval `6.74` (`T=0`), L33-70B `6.52` | Sequential drafts multiply Flash's `2.95 GB` LM head (or Core-8192) latency `6-7x`, and tree-60 explodes MoE experts. |
| **HASS** | [arXiv:2408.15766](https://arxiv.org/abs/2408.15766) (2024-08-28) | Tier 1 | Same draft cost as EAGLE-2 | L2-7B MT-Bench `4.99`/`4.84` (`T=0/1`) | HumanEval `5.29`/`4.91` | Same sequential-draft + tree-width constraints as EAGLE-2/3. |
| **Medusa-2** | [arXiv:2401.10774](https://arxiv.org/abs/2401.10774) (2024-01-19) | Tier 1 (`T=0` only; typical accept relaxes `T>0`) | Extra heads (`>800 MB` on 7B) | Vicuna-7B/13B accel rate `3.47`/`3.51` (`2.83x` speedup, `1.22-1.23` overhead) | N/A | **Disqualified for `T>0` lossless parity** (relaxed acceptance) and requires backbone fine-tuning. |
| **Lookahead** | [arXiv:2402.02057](https://arxiv.org/abs/2402.02057) (2024-02-03) | Tier 1 | Zero extra weights, Jacobi n-gram buffer | CNN/DM `S=1.72x` (`T=0`), XSum `1.77x`; Token Recycling bench `MAT=1.42` (7B) | `1.12` MBPP in TR bench; up to `4x` on parallel code | High extra-row cost (`N*W`) explodes MoE unique experts. |
| **Token Recycling** | [arXiv:2408.08696](https://arxiv.org/abs/2408.08696) (2024-08-16) | Tier 1 | `<2 MB` adjacency matrix + BFS tree | SpecBench MT `1.94` (`1.21` Lade, `2.36` PLD), Trans `1.95`, Sum `2.40` | MBPP `1.90` (`7B`, `T=0`, vs AR `1.00`) | Uses tree attention (explodes MoE experts at large trees); modest `tau` on novel text. |
| **REST** | [arXiv:2311.08252](https://arxiv.org/abs/2311.08252) (2023-11-14) | Tier 1 | `0.9-27 GB` datastore, `0.2-0.7 ms` CPU lookup | SpecBench MT `1.12` (7B), `1.31` (13B) | HumanEval `M=1.96-2.65` (`1.83-2.36x`) | Great for boilerplate Python, weak (`1.12-1.31`) on unfamiliar prose. |
| **SuffixDecoding** | [arXiv:2411.04975](https://arxiv.org/abs/2411.04975) (2024-11-07) | Tier 1 | Suffix tree (CPU, negligible latency) | Weak on novel non-repetitive prose | Up to `5.3x` on SWE-Bench / Text-to-SQL | Already integrated in `HaloMesh-dspine2` (`TokenHistory`, `K<=512`). Essential for `5x+` on repeated code edits, ineffective on novel prose. |

**Key takeaway from the native MTP-3 recursive rollout check:**
Mistral 5 Flash's `mtp_layers.0` contains **1 MoE+DSA layer** (`2,068` tensors, `512` MXFP4 experts top-10 = `117.0 MB` at `M=1`) plus an untied `262,144 x 5,632` BF16 `lm_head` (`2.953 GB`). Running 1 extra sequential MTP rollout step costs:
- Full BF16 LM head: **`5.13 ms/depth`** (`4.64 ms` LM head alone!)
- Full DF11 LM head: **`3.62 ms/depth`**
- **Core-8192 Tier-1 shortlist (`92.3 MB`): `0.68 ms/depth` (`0.61 ms/depth` with ReLU² `s=0.90`)**

So **shortlisting Flash's `262K` LM head cuts extra draft latency by `5.3x..7.5x`**, making `sub-millisecond` drafting real. However, even at `0.61 ms/depth`, adding extra draft rows `M=4 -> 5` (`tau=2.88 -> 3.26`) or `M=4 -> 6` (`tau=2.88 -> 3.55`) still slightly **loses** net `tok/s` (`89.55 -> 89.55` / `86.80 tok/s`) because each extra verify row adds `~3.66 ms` of routed experts (`U: 38.8 -> 48.1 -> 57.2`). **Improving `tau` inside fixed `M=4` beats growing `M` on `636 GB/s`.**

## 3. Primary-Source Survey: Tier-0 Lossless MoE Compression & Zero-Activation Skipping

| Technique | Primary Source | Lossless Tier | What It Saves | Actual `636 GB/s` Round Impact |
|---|---|---|---|---|
| **BF16 exponent coding (`DFloat11` / `BF12+CSR` / `HMZ3`)** | [DFloat11](https://arxiv.org/abs/2504.11651), [ZipNN](https://arxiv.org/abs/2411.05239), [Shannon-ANS](https://arxiv.org/abs/2606.15789) | Tier 0 | `25-31%` of **BF16 dense** weights (`~11-12 bpw`). Note Shannon-ANS T2 trades single-batch TPOT (`71->81 ms` Qwen-14B, `110->170 ms` Mixtral-176B) for batch size, so use LUT/byte-plane codecs (`DF11`/`BF12+CSR`) on `b=1` decode. | Flash `M=4`: `58.0 -> 46.3` (`BF12+CSR`) / `42.5 ms` (`DF11`). DeepSeek `M=9` (`70%` BF16 shared): `-4.99 ms` (`82.82 -> 77.83 ms`). |
| **MXFP4 E8M0 scale entropy coding** | [LosslessComp](https://arxiv.org/abs/2508.19263) (`2025-08-20`), `HMU2` in `HaloMesh-dspine2` | Tier 0 | `E8M0` is only `1/17 = 5.88%` of MXFP4 bytes. `HMU2` **already** compresses `74.6%` of E8M0 (`4.39%` total routed bytes). [LosslessComp Sec 4.4](https://arxiv.org/abs/2508.19263) finds FP4 4-bit nibbles are statistically uniform (no useful compression). | Remaining gap is `<= 1.49%` of routed bytes: **`<= 0.57 ms`** on DeepSeek `M=9` and **`<= 0.38 ms`** on Flash `M=4`. Not worth new kernel complexity. |
| **`squared_relu` exact-zero `down_proj` skipping (Mistral 5 Flash ONLY)** | [NemoChonk params.json](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/main/params.json), [ReLU² Wins](https://arxiv.org/abs/2402.03804), [BitSparse](https://arxiv.org/abs/2610.22256) | **Tier 0 (100% bit-exact, zero threshold)** | Flash uses `"ffn_type": "squared_relu"`, 2 matrices (`up_proj`, `down_proj`), `expert_hidden_dim=7168`, `expert_latent_dim=1536`. `down_proj` is `50%` of each `11.70 MB` expert (`816 B/neuron` = exact `48` MXFP4 blocks). [BitSparse](https://arxiv.org/abs/2610.22256) measures **`~92%`** exact zeros in pretrained Nemotron-H squared-ReLU FFNs. | At `M=4`, `s = 0.85..0.92`, `90%` cache-line efficiency, `+896 B` active bitmask: routed drops **`16.36 -> 9.60..10.13 GB` (`-9.8..-10.6 ms`!)**. **`DF11 M=4`: `42.50 -> 31.88..32.71 ms`.** |
| **DeepSeek SwiGLU activation thresholding (`TEAL`, `CATS`, `MoE-Spec`)** | [MoE-Spec](https://arxiv.org/abs/2602.16052), [Cascade](https://arxiv.org/abs/2506.20675) | **Tier 2 (Lossy, Quarantined)** | Drops tail experts or near-zero SwiGLU neurons. | **Banned** under HaloMesh's exact-weight lossless contract. Only Cascade's **utility-driven dynamic `K` gating** (`arXiv:2506.20675`) is Tier 0/1 lossless. |

## 4. Quantitative Feasibility Model Results (`frontier_model.py`, CPU 5)

Verified via `ulimit -v 524288 && taskset -c 5 python3 -m unittest -v test_frontier.py`: **13/13 tests PASS**.

### A. Mistral 5 Flash 422B: Calibration Check & Minimal Lossless Recipe (`100+ tok/s` Unfamiliar Prose)

**Important `candor` calibration gap:** From [NemoChonk `params.json`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/main/params.json) and `consolidated.safetensors.index.json` (`total_size = 258.26 GB`, `36` MoE layers x `512` experts x `11.698 MB` = `215.62 GB` main routed, `5.99 GB` MTP routed, `2.95 GB` embed, `2.95 GB` lm_head), our lower-bound quick layer sum gives `20.37 GB` non-routed BF16 and the checkpoint residual gives `31.20 GB`. Compare against `LDU-AA2` at `M=4`:

| Codec | `LDU-AA2` Anchor (`636 GB/s`) | `20.37 GB` BF16 (`636 / 730.8 GB/s`) | `31.20 GB` BF16 (`636 / 730.8 GB/s`) |
|---|---:|---:|---:|
| Uncompressed (`16 bpw`) | `58.00 ms` | `57.75 / 50.26 ms` | `74.78 / 65.08 ms` |
| `BF12+CSR` (`12 bpw`) | `46.30 ms` | `49.74 / 43.29 ms` | `62.51 / 54.40 ms` |
| `DF11` (`11 bpw`) | `42.50 ms` | `47.74 / 41.55 ms` | `59.45 / 51.74 ms` |

Notice `20.37 GB` BF16 at **`730.8 GB/s`** (live `THEORY.md` measured BW) gives **`41.55 ms`**, matching `LDU-AA2`'s `42.50 ms` within `0.95 ms`, whereas at `636 GB/s` with `31.20 GB` BF16 `DF11 M=4` is `59.45 ms` (`49.06 ms` with `s=0.90` zero-skip, `81.5 tok/s` at `tau=4.0`). **Verify exact shard dtypes/bytes on disk before finalizing latency budgets.**

Under the task's `LDU-AA2` `DF11` anchor (`42.50 ms` at `M=4`, `636 GB/s`):

| Scenario (`Mistral 5 Flash`, Unfamiliar Prose) | `M` | `tau` | `t_verify` (ms) | `t_draft` (ms) | `tok/s` | Hits `>=100`? |
|---|---:|---:|---:|---:|---:|:---:|
| A. Native MTP-3 (`DF11`, no zero-skip) | 4 | 2.88 | 42.50 | 0.00 | 67.76 | No |
| B. Native MTP-3 (`BF12+CSR`, no zero-skip) | 4 | 2.88 | 46.30 | 0.00 | 62.20 | No |
| C. `DF11` + ReLU² skip `s=0.85` (unmodified MTP-3) | 4 | 2.88 | 32.71 | 0.00 | 88.05 | No |
| D. `DF11` + ReLU² skip `s=0.90` (unmodified MTP-3) | 4 | 2.88 | 32.12 | 0.00 | 89.67 | No |
| E. `DF11` (no skip) + 1x Core-8192 MTP tree (`+15%`) | 6 | 3.31 | 54.62 | 0.68 | 59.89 | No |
| H. `DF11` + ReLU² `s=0.85` + 1x Core-8192 MTP roll | 5 | 3.26 | 36.52 | 0.61 | 87.76 | No |
| I. `DF11` + ReLU² `s=0.90` + 1x Core-8192 MTP roll | 5 | 3.26 | 35.78 | 0.61 | 89.55 | No |
| K. `DF11` + ReLU² `s=0.88` + 2x Core-8192 MTP roll | 6 | 3.55 | 39.73 | 1.22 | 86.80 | No |
| N. `DF11` + ReLU² `s=0.90` + DSpine2 `B=7` (`2.5 ms`) | 8 | 4.02 | 46.37 | 2.50 | 82.22 | No |
| P. `DF11` (no skip) + DDTree `M=16` (`tau=4.5`) | 16 | 4.50 | 108.53 | 1.00 | 41.08 | No |
| **Minimal Winning Recipe: `DF11` + ReLU² `s=0.85..0.90` + `M=4` (`B=3`) Token-Spine head (`tau=3.45`, `td=1.5 ms`)** | **4** | **3.45** | **32.12..32.71** | **1.50** | **100.85..102.63** | **YES** |
| Same with zero-extra-overhead in-step `M=4` `tau>=3.27` (`s=0.85`) / `3.21` (`s=0.90`) | 4 | 3.21..3.27 | 32.12..32.71 | 0.00 | **>=100.0** | **YES** |

**Exact minimal lossless recipe (Mistral 5 Flash `100+ tok/s` unfamiliar prose):**
1. **`DF11`** lossless BF16 compression (already modeled in `LDU-AA2`), **plus**
2. **Offline transposed neuron-major `down_proj` (`816 B/row`) + exact-zero `squared_relu` skipping** (`s >= 0.70` makes `tau <= 3.60` feasible at `M=4`; at Nemotron-H's `s = 0.90..0.92`, `M=4` needs only `tau >= 3.19..3.21` at `td=0` or `3.34..3.36` at `td=1.5 ms`), **plus**
3. **Core-8192 shortlist + `M=4` (`B=3`) DSpine2-style Token-Spine draft head** (keep `M=4` fixed so `U` stays at `38.8/512`; target `tau >= 3.42` vs MTP-3's `2.88`, only a `+18.8%` lift compared to DSpine2's `+53.2%` Prose margin over Native MTP-6 in [arXiv:2612.42290 Table 7](https://arxiv.org/abs/2612.42290)).

### B. DeepSeek V4.1 Flash 1214: `3x` / `5x` / `10x` Lossless Feasibility (`636 GB/s`, `14.51 GB` Shared + `18.80 MB`/Expert)

Base AR (`M=1`, uncomp): `19.02 GB` -> `29.91 ms` -> **`33.43 tok/s`** (`3x = 100.3`, `5x = 167.2`, `10x = 334.3`).

| Scenario (`DeepSeek V4.1 Flash 1214`, `636 GB/s`) | `M` | `tau` | `t_verify` (ms) | `t_draft` (ms) | `tok/s` | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| A. AR baseline (uncompressed) | 1 | 1.00 | 29.91 | 0.0 | 33.43 | `1.00x` |
| B. `DSpark B=5` (uncomp, RAG&Chat `3.22`, `4.1 ms`) | 6 | 3.22 | 63.75 | 4.1 | 47.43 | `1.42x` |
| C. `DSpark B=5` (`DF11` 70% BF16, `3.22`, `4.1 ms`) | 6 | 3.22 | 58.76 | 4.1 | 51.19 | `1.53x` |
| **D. `DSpine2 B=5` (`DF11` 70% BF16, RAG&Chat `3.69`, `4.5 ms`)** | **6** | **3.69** | **58.76** | **4.5** | **58.26** | **`1.74x` (best published prose!)** |
| E. `DSpine2 B=8` (uncomp, `4.13`, `4.5 ms`) | 9 | 4.13 | 82.82 | 4.5 | 47.24 | `1.41x` |
| F. `DSpine2 B=8` (`DF11` 70% BF16, `4.13`, `4.5 ms`) | 9 | 4.13 | 77.83 | 4.5 | 50.11 | `1.50x` |
| G. `DSpine2 B=8` (`DF11` 70% BF16, Wtd `4.42`, `4.5 ms`) | 9 | 4.42 | 77.83 | 4.5 | 53.66 | `1.61x` |
| J. `DSpine2 B=8` (`DF11` + extra `50%` E8M0) | 9 | 4.13 | 76.06 | 4.5 | 51.20 | `1.53x` |
| N. Tree `M=16` (`DF11`, `tau=6.0`, `5.0 ms`) | 16 | 6.00 | 118.96 | 5.0 | 48.40 | `1.45x` |
| K. Hypothetical `M=9` full-accept (`DF11`, `alpha=0`) | 9 | 9.00 | 77.83 | 4.5 | 109.32 | `3.27x` |
| L. Hypothetical `M=9` `alpha=0.50` (`DF11`, `tau=5.5`) | 9 | 5.50 | 47.83 | 4.5 | 105.11 | `3.14x` |

**Hard 100%-acceptance physical ceiling sweep (`DF11` 70% BF16, `t_draft = 4.5 ms`, `636 GB/s`):**

| `alpha` | `3x` (`100.3 tok/s`) min `M` (at 100% accept) | `5x` (`167.2 tok/s`) min `M` (at 100% accept) | `10x` (`334.3 tok/s`) min `M` (at 100% accept) |
|---:|---|---|---|
| `0.00` (independent) | `M=8` (`105.2 tok/s`; `M=6` caps at `94.8`) | `M>=40` (`M=32` caps at `158.4`, `M=48` hits `182.4`) | `M>=145` (`M=128` caps at `307.8`) |
| `0.25` | `M=6` (`113.2 tok/s`) | `M=24` (`185.3 tok/s`) | `M=96` (`333.6 tok/s`) |
| `0.50` | `M=4` (`110.6 tok/s`) | `M=9` (`172.0 tok/s`) | `M=48` (`336.3 tok/s`) |

**Exact minimal lossless recipe (DeepSeek V4.1 Flash 1214):**
- **Best achievable today on unfamiliar prose (`~1.74x..1.85x` at `636 GB/s`, `~2.0x` at `730.8 GB/s`):** `DF11` on BF16 dense weights + `HMU2` (already live) + **`DSpine2` truncated to `B=5` (`M=6`)** (with Cascade-style dynamic `B` switching to `Suffix K=128..512` on repetitive spans). Do **not** run `B=8` (`M=9`) on `alpha=0` prose: it is ~8% **slower** than `B=5` (`53.66` vs `58.26 tok/s`).
- **Path to `3x` (`100.3 tok/s`) and `5x` (`167.2 tok/s`) on unfamiliar prose:** mathematically requires **(a) measuring real `alpha` first** (`alpha >= 0.30` for `3x` at `M=9`, `alpha >= 0.50` for `5x` at `M=9..12`; impossible at `alpha=0` for `M <= 32` even with a 0-ms oracle!), **plus (b) `DF11` + `730.8 GB/s` raw BW**, **plus (c) raising `tau` past `6.45` (`3x` at `M=9`, `alpha=0.30`)** or hitting **long suffix matches (`M=48..128`)** for `5x+` on repeated code/agent trajectories.

## 5. Counter-Evidence & Failure Modes

1. **Expert union explosion kills wide trees:** `DDTree` (`B=256..512`) wins on dense models and high-BW H200s, but on `636 GB/s` MoEs every extra node pays `~3.7..6.4 ms` (Flash) or `~6.4..7.1 ms` (DeepSeek) of routed weights when `alpha=0`. Even `M=16` regresses Flash to `41.08 tok/s` (`61.69` even with `s=0.90`) and DeepSeek to `48.40 tok/s`.
2. **Drafter-checkpoint mismatch:** `HaloMesh-dspine2` already saw `DFly2-B6` lose to `DSpark` (`tau=2.01` vs `2.42`) when the target checkpoint modified 160 attention tensors. Any `DSpine2` head for Flash or fine-tuned DeepSeek must match the exact target weights.
3. **Unknown empirical `squared_relu` sparsity on Mistral 5 Flash:** `~92%` is verified on **Nemotron-H** ([BitSparse](https://arxiv.org/abs/2610.22256)), not yet measured on `NemoChonk-Flash-422B`. If Flash's real zero rate were `< 0.50`, `M=4 DF11` would stay `>= 36.8 ms` (`<= 94 tok/s` even at `tau=3.45`).
4. **BF16 decomp ALU / VGPR pressure on `gfx1151`:** Any fused `DF11` or bitmask-indexed `down_proj` kernel must keep `wave32`, `0` VGPR spills, `0` private scratch, and `>= 85%` of `243.6 GB/s` effective DRAM read BW (see [Shannon-ANS Table II](https://arxiv.org/abs/2606.15789) showing heavy ANS decoders hurting `b=1` TPOT).
5. **Unverified routing correlation `alpha`:** `PERF_LEDGER.md` has zero live target expert-ID traces. If real prose already has `alpha = 0.25..0.40`, DeepSeek `B=8` and small `M=6..9` trees look substantially better than under `alpha = 0`.

## 6. #1 Highest-ROI Next Experiment (C++/HIP)

**Prototype Tier-0 `squared_relu` Exact-Zero `down_proj` Skipping + Real `U(M), alpha, zero_rate` Telemetry (in parallel with `DF11`):**

1. **Zero-risk telemetry first (1 hour):** Log per-layer `U(M)` (`alpha`) and (for Mistral 5 Flash) exact `up_proj(x) <= 0` fraction `s(M)` across 200 unfamiliar prose + 200 fresh code tokens. This immediately falsifies or confirms both `alpha >= 0.25` (DeepSeek) and `s >= 0.80` (Flash) **and** resolves the `20.37 GB` vs `31.20 GB` Flash BF16 discrepancy using real shard headers.
2. **If `s >= 0.70` on Flash (expected ~`0.85..0.92`):** Build a single `gfx1151` wave32 micro-benchmark (`kernels/hip/`) for transposed neuron-major MXFP4 `down_proj` (`7168 x 816 B`, bitmask-gated `128-bit` loads, `0` spills, `0` scratch) vs dense `down_proj` at `M = 1, 4, 6, 8`, gated on `max_abs == 0` bit-exact parity. Measured `-9.8..-10.6 ms` on `M=4` is a **10x bigger payoff** than any E8M0 tweak or wide tree, and turns `100+ tok/s` on unfamiliar Flash prose from mathematically impossible (`tau >= 4.25`) into a realistic `tau >= 3.28..3.42` target.
3. **Second experiment (DeepSeek `1214`):** Sweep `DSpine2` draft cap `B ∈ {3, 4, 5, 6, 8}` using the already-wired `dspine2.cpp` path with live `alpha` telemetry; `B=5` (or `B=4` if `alpha=0`) is predicted to beat `B=8` by `+8..10%` on unfamiliar prose.

## Verified Primary Sources (24/24 HTTP 200)

1. `DSpine2` Technical Report (2026-12-25): https://arxiv.org/abs/2612.42290
2. `Tencent/DSpine` repo: https://github.com/Tencent/DSpine
[Local workflow details omitted.]
4. `DFly2` (2026-11): https://arxiv.org/abs/2611.34776
5. `DSpine` (2026-09-28): https://arxiv.org/abs/2609.36173
6. `DFlash` (2026-02-05): https://arxiv.org/abs/2602.06036
7. `DDTree` (2026-04-14): https://arxiv.org/abs/2604.12989
8. `Adapting Tree-Structured Speculative Decoding to DeepSeek-V4` (2026-09-21): https://arxiv.org/abs/2609.24698
9. `EAGLE-3` (2025-03-03): https://arxiv.org/abs/2503.01840
10. `HASS` (2024-08-28): https://arxiv.org/abs/2408.15766
11. `Medusa` (2024-01-19): https://arxiv.org/abs/2401.10774
12. `Lookahead Decoding` (2024-02-03): https://arxiv.org/abs/2402.02057
13. `Token Recycling` (2024-08-16): https://arxiv.org/abs/2408.08696
14. `REST` (2023-11-14): https://arxiv.org/abs/2311.08252
15. `SuffixDecoding` (2024-11-07): https://arxiv.org/abs/2411.04975
16. `Cascade` (2025-06-17): https://arxiv.org/abs/2506.20675
17. `MoE-Spec` (2026-02-17, Tier-2 lossy reference only): https://arxiv.org/abs/2602.16052
18. `DFloat11` (2025-04-15): https://arxiv.org/abs/2504.11651
19. `ZipNN` (2024-11-07): https://arxiv.org/abs/2411.05239
20. `Lossless Compression of Neural Network Components` (2025-08-20): https://arxiv.org/abs/2508.19263
21. `Approaching Shannon Bound with Lossless LLM Weight Compression` (2026): https://arxiv.org/abs/2606.15789
22. `ReLU^2 Wins` (2024-02): https://arxiv.org/abs/2402.03804
23. `BitSparse` (2026-10-15): https://arxiv.org/abs/2610.22256
24. `Mistral 5 Flash Preview (NemoChonk)` `params.json`: https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/main/params.json
