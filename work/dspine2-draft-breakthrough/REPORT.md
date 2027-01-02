# Track 1 Study: Breaking the `DSpine2-b8` Decode Ceiling at 131K (`3x -> 5x`)

Target repo inspected read-only: `/workspace/HaloMesh-dspine2` (`feat/dspine2-b8`), plus Candidate A patch [cand_a_delta_vs_eval11.patch](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-131k-tier0/cand_a_delta_vs_eval11.patch) and prior `LH-DEC1` audit [AUDIT.md](/workspace/HaloMesh/work/b8-decode-hotpath/AUDIT.md).
Reproducible model and test suite: [dspine2_model.py](/workspace/HaloMesh/work/dspine2-draft-breakthrough/dspine2_model.py), [test_dspine2_model.py](/workspace/HaloMesh/work/dspine2-draft-breakthrough/test_dspine2_model.py), and generated output [model_output.json](/workspace/HaloMesh/work/dspine2-draft-breakthrough/model_output.json).

## Bottom Line (Honest Ceiling Check)

[Local workflow details omitted.]

1. **Physical DRAM floor kills the premise:** On `3x gfx1151` (`243.60 GB/s` measured DRAM/rank), one `M=9` target pass (`U=25.02` at `alpha=0.5882`, or `U=27.63` at `alpha=0.5303` matching `LH-DEC1` `U(8)=25.00`) has a raw 100%-bandwidth DRAM floor of **`40.23..42.79 ms`** (`54.52..57.43 ms` realistic wall time with `88%` DRAM eff + RDMA + launch/sync), and `DSpine2-b8` itself reads **`955..962 MB/rank`** (`3.92..3.95 ms` raw DRAM floor, `4.46..4.49 ms` at `88%` eff). Reaching `188 tok/s` (`3x` stock code) at `53 ms/step` requires **`tau >= 10.0`**, which is mathematically impossible for a `B=8` drafter (hard cap `9.0` including bonus).
2. **Vs `M=1` non-spec (`22.3 tok/s` live V15.1 / `33.9 tok/s` model ideal), `3x -> 5x` IS reachable on code and edits:**
   - Unfamiliar code greedy: `62.59 tok/s` (`stock_b8`) -> `64.90` (`cand_a`) -> `65.69` (`cand_b1`) -> **`73.40 tok/s` (`cand_b2`, `2.16x` model `M=1`, `3.29x` live V15.1 `M=1`)**.
   - Editing greedy: `139.03` (`stock_b8`) -> **`148.49 tok/s` (`cand_b2`, `4.38x` model `M=1`, `6.66x` live V15.1 `M=1`)**.
   - Unfamiliar prose greedy: `42.17` (`stock_b8`) -> **`45.32 tok/s` (`cand_b2`, `+7.5%` vs `stock_b8`, `2.03x` live V15.1 `M=1`)**.
3. **Key architectural surprise on a 384-expert MoE:** Both **2-hop chained `DSpine2` drafting (`B=8 -> 12..16`)** and **wide branching trees (`M=8..16`)** lose badly to a lean linear chain on unfamiliar code (`-26%` to `-38%`!). Every extra verification row `M -> M+1` reads `~2.6` brand new experts/layer (`~0.62 GB/rank`, `~2.8 ms` target DRAM). Branching only breaks even if `p2 >= 0.18` or intra-sequence MoE persistence reaches `alpha >= 0.70` (`U(8) <= 18.2`).
4. **SINGLE highest-ROI Candidate B patch:** **`DSpine2 + Suffix/Edit Hybrid Fusion`** (seamlessly extending `DSpine2`'s draft from any mid-draft suffix match at `j in {1..7}` up to `M=16`, or `M=24` on strong matches `len >= 10`, with exact `pending_q_sparse` one-hot verification for `temp > 0`). It delivers **`+7.71 tok/s` (`+11.7%`)** over `cand_b1` on unfamiliar code greedy, **`+7.64 tok/s` (`+11.8%`)** on sampled code, **`+4.42 tok/s/stream` (`+9.8%`)** on `c2`, and **`+6.58 tok/s` (`+4.6%`)** on editing in far less code than graphing `DSpine2`.

*Premise check on `kCandidateLayer`:* `kCandidateLayer = 20` ([runtime_internal.hpp:54](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_internal.hpp:54)) is the **indexer candidate-block layer**, not the drafter tap. `DSpine2` requires target hidden states from **L21, L37, L38, L39, and L40** ([forward.cpp:1425-1429](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:1425), [dspine2.cpp:955-963](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:955)), target window rings **37..39** ([dspine2.cpp:1004-1005](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:1004)), and **L32/L36** top-k picks ([dspine2.cpp:1060-1062](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:1060)). It **cannot** start drafting at Layer 20.

---

## Part A: Exact Line-by-Line `dspine2.cpp` Draft-Pass Cost & Stall Breakdown

All counts below are traced from [dspine2.cpp](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp), [runtime_ops.hip](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_ops.hip), [loader.cpp](/workspace/HaloMesh-dspine2/kernels/runtime/src/loader.cpp), and [linear.hip:2385-2450](/workspace/HaloMesh-dspine2/kernels/hip/linear.hip:2385), with `tier1_fusions=1`, `all_core=1`, `bs=1`, full `tail_steps=7` (`B=8`).

Note a subtle correction vs `LH-DEC1` `AUDIT.md`: with `tier1_fusions=1`, `stock_b8`'s `dspine2_moe_top3` (`rows=8`) already runs `dedup_schedule_and_quant` ([linear.hip:2398](/workspace/HaloMesh-dspine2/kernels/hip/linear.hip:2398)), so it launches **8 kernels/stage** (not 9), and `cand_a`'s fused `hm_topk3_dedup_schedule_u2` drops `moe_route` to reach **7 kernels/stage** (`-3` launches total vs `tier1=1`, or `-6` vs `tier1=0`).

### A.1 Phase-by-Phase Inventory (`bs=1`, `B=8`, `tail=7`, Greedy)

| Phase | Exact `file:line` Sites | GPU Kernels (`stock / cand_a`) | D2D / H2D / D2H Copies | `sync_producer` | RDMA Collectives & Wire Mode |
|---|---|---:|---|---:|---|
| **`save_predecessor`** (aux L21/37/38/39/40 + 3x SWA + union L32/36) | [dspine2.cpp:955-1065](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:955) | 20 / 20 | 1 D2D (`:1014`) | 2 | `aux_up` (FP32->BF16 AR), `swa_wkv3` (FP32->BF16 AR) |
| **Entry + Slot Init** (`all_core=1`: prepare, embed_core, norm_cat, eh+ctx_down, 7x ctx_up, finish) | [dspine2.cpp:1086-1201](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:1086) | 16 / 16 | 0 D2D (`bs=1`); **14*bs D2D** (`bs>1`, `:1176,:1187`) | 2 | `eh_proj+ctx_down` (AR), `ctx_up7` (AR) |
| **3 Backbone Stages** (HC + FP8 attn + top-3 MoE + HC post) | [dspine2.cpp:75-156,1214-1290](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:1214) | 72 / 69 | 0 | 6 | 3x `attn_wo_b` (AR), 3x `moe_top3` (AR) |
| **2 Spine Hops** (Stage 1 & 2: collapse, SwiGLU trans, Core-8192 top-16, soft_emb, ALiBi QKV, write lift) | [dspine2.cpp:173-307](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:173) | 36 / 36 | 0 D2D (`bs=1`); **2*bs D2D** (`bs>1`, `:180`); **4 pageable D2H** (`:42-44`), **4 pageable H2D** (`:240-242`) | 8 | 2x `read_up` (AR), 2x `core_ag` (`896 B/r` AG + CPU merge), 2x `spine_pfx_qkv` (AR), 2x `write_proj` (AR) |
| **Pass-1 Head + Hoist Overlap** (`head`, `topk_local`, `tail_hoist_norm`, paired `GU_h`) | [dspine2.cpp:1306-1342](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:1306) | 5 / 5 | **2 pageable D2H** (`:1314-1316`) | 1 | 1x `pass1_ag` (`64 KiB/r` AG + CPU radix merge), 1x `slot0` inline agree (`68 B`) |
| **Tail Loop (`j=1..7`)** (`step_act`, `tail_down_proj`, `rms_align`, `cand_score_shard`) | [dspine2.cpp:1448-1545](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:1448) | 28 / 28 | **1 pageable H2D** bulk IDs (`:1448` / `cand_a` compact) | 14 | 7x `tail_down_ar` (20 KiB 1R AR), 7x `tail_cand_score_ar` (4 KiB FP32 AR!), 7x `tail_agree_inline` (`68 B`!) |
| **`k_signal_seq<<<1,1>>>` spin flags** | [collectives.cpp:126](/workspace/HaloMesh-dspine2/kernels/runtime/src/collectives.cpp:126) | 33 / 33 | 0 | (above) | 0 |
| **Total (`bs=1`, `B=8`, `tail=7`)** | | **210 / 207** | **1 D2D, 5 pageable H2D, 6 pageable D2H** | **33** (+1 blocking `stream_sync` in `stock`, 0 in `cand_a`) | **41 collectives (8 inline)**, **`1.887 ms`** RDMA |

At `bs=4` (`stock_b8`): D2D copies explode from `1` to **`65`** (`1` save + `56` in `entry_ctx_up7` + `8` in `spine_hop`), driving `host_dispatches` to **`286`** and total draft time to **`11.719 ms`**.

### A.2 Exact Rank-0 Worst-Case Weight & DRAM Bytes (`split32`: `head=43,104`, `core=2,752`, `tail=1,728`)

From `dspine2_model.py` (`exact_dspine2_rank0_bytes`, `zip3_ratio=0.70`, `hmu2_scale_ratio=0.255`, `dram_eff=0.88` -> `214.37 GB/s`):

| Component | Format in VRAM | Rank-0 Bytes / Pass (`tail=7`, `bs=1`) | % of Drafter DRAM | Notes |
|---|---|---:|---:|---|
| **`pass1_head`** (`43,104 x 5,120`) | BF16 `HMZ3` | **308.97 MB** | **32.1%** | Single largest draft bottleneck (`1.441 ms`!). Runs over all 8 rows even for Top-1024 candidate selection. |
| **3x Stage Routed MoE** (top-3 of 128) | MXFP4 + `HMU2` | **221.48 MB** | **23.0%** | `U_mtp` across 8 rows (`alpha=0.5303`). |
| **3x Stage Dense FP8** (attn + shared exp) | Raw `F8_E4M3` + `E8M0` | **195.23 MB** | **20.3%** | Untapped `HMF8` candidate (`loader.cpp:304-316`). |
| **2x `core_head_bal`** (`2,752 x 5,120`) | **Raw unzipped BF16** | **56.36 MB** | **5.9%** | Unzipped at startup ([dspine2.cpp:745,834](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:745)); could stay `HMZ3`! |
| **Entry** (`eh_proj`, `ctx_down`, 7x `ctx_up`) | BF16 `HMZ3` | **51.75 MB** | **5.4%** | Fixed cost independent of `bs=1`. |
| **`tail_gu_h`** (`2 * 1,728 x 5,120`) | **Raw unzipped BF16** | **35.39 MB** | **3.7%** | Overlaps Pass-1 AG (`~0.050 ms` hidden), **evicts 32 MiB MALL** right before `j=1`! |
| **`tail_down_proj`** (`5,120 x 1,728`, `j=1..7`) | BF16 `HMZ3` (cached) | **22.91 MB** (`16.10` w/ `Load::nt`) | **2.4%** | `j=1` misses cold after `tail_gu_h`; `Load::normal` on `cand_score_shard` evicts it again near `j=6..7`. |
| **2x Spine (`read/qkv/write/soft_emb`)** | BF16 `HMZ3` + raw | **19.36 MB** | **2.0%** | Includes partial MALL hits on `core_embed_rep` (`83.9 MB`). |
| **`aux_hidden_fusion` + 3x `swa_wkv`** | BF16 `HMZ3` | **18.85 MB** | **2.0%** | Runs in `save_predecessor`. |
| **`tail_cand_score` + `tail_gu_e` row** | BF16 `HMZ3` + cache | **17.18 MB** | **1.8%** | `~341` rows/step from `head` (`2.44 MB/step`); `tail_gu_e_cache` sits at **`893.58 MB` resident** on Rank 0! |
| **3x Stage `hc_fn` + `gate`** | Raw FP32 + BF16 `HMZ3` | **14.55 MB** | **1.5%** | Replicated 3x. |
| **Total Rank-0 DRAM (`tail=7`)** | | **962.02 MB** (`955.21` w/ `Load::nt`) | **100%** | **`4.488 ms`** (`4.456 ms` w/ `Load::nt`). |

### A.3 Concrete Bugs & Redundant Stalls Caught in `dspine2.cpp`

1. **All D2H/H2D transfers use pageable `std::vector` heap memory** ([runtime_internal.hpp:1171-1173](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_internal.hpp:1171), [dspine2.cpp:42-45,240-243,1314-1317,1448](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:42)). Unified-memory driver staging adds unnecessary copies/syncs on all 6 D2H + 5 H2D calls per draft step.
2. **Tail loop uses a full FP32 `AllReduce` + a separate `exchange_inline` RTT for every token `j=1..7`** ([dspine2.cpp:1484-1540](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:1484)). Because `e.w.head` is **row-sharded** across the 3 ranks, every candidate ID belongs to **exactly one rank** (the other 2 contribute `0.0f`!). In greedy mode, doing a GPU local argmax over the ~341 owned entries and sending `{score, id}` via **one 6-byte `inline_pick_batch`** kills all 7 FP32 `AllReduce`s and merges the `agree_inline` round-trip (`tail_rdma`: `0.409 -> 0.274 ms`, `-33%`).
3. **Pass-1 calls `dspine2_merge_topk(..., ordered = !greedy)`** ([dspine2.cpp:1342](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:1342)), running a 5-pass LSD radix sort over all `8 x 1,024` keys in sampled mode even though `dspine2_pass1_prefix_lengths` (`:382-415`) and `tail` candidate upload (`:1443`) are order-independent (`ordered=false` saves the radix sort on all 8 rows).
4. **32 MiB MALL eviction cliff in the tail loop:** `tail_gu_h` (`35.39 MB`) flushes the 32 MiB MALL right before `j=1`, and `dspine2_cand_dot` ([runtime_ops.hip:4398,4413](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_ops.hip:4398)) uses `hm::bench::Load::normal`, accumulating `7 x 2.44 MB = 17.1 MB` on top of `tail_down_proj` (`12.4 MB` HMZ3 / `17.7 MB` raw) = `~29.5-34.8 MB` and risking partial eviction of `tail_down_proj` by `j=6..7`.
5. **By-value `Dspine2Batch` and `Dspine2PrevToks` kernel args block direct graphing** ([runtime_ops.hip:3721,3731,3766,3794,4235,4275](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_ops.hip:3721)). Capturing them verbatim would freeze `pos`, `anchor`, `slot`, `previous`, `picks`, and `prev_tok` at capture time.
6. **`bs > 1` copy storms:** `entry_ctx_up7` (`:1176,1187`) issues `14 * bs` separate D2D `hipMemcpyAsync` calls and `spine_hop` (`:180`) issues `2 * bs` separate D2D copies (`64` extra D2Ds at `bs=4`).

### A.4 Draft-Round Summary (`B=8` vs `B=12..16` 2-Hop)

| Variant (`bs=1`, `tail=7`, Greedy) | GPU Kernels | Host Dispatches | Graph Segs | D2D / H2D(P) / D2H(P) | RDMA Colls | `dram_ms` | `rdma_ms` | `launch+copy+sync+merge` | Overlap | **Total Draft** |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`stock_b8`** (`t1=1`, `HIP_GRAPHS=0`) | 210 | 222 | 0 | 1 / 5 / 6 | 41 | 4.488 (+0.098 cwp) | 1.887 | 0.780 | -0.050 | **7.203 ms** |
| **`cand_a`** (`topk3` fused + compact + no ssync) | 207 | 219 | 0 | 1 / 5 / 6 | 41 | 4.488 | 1.887 | 0.754 | -0.050 | **7.080 ms** |
| **`cand_b1`** (graphed + zero-copy + inline tail + `nt` + overlap) | 207 | **26** | **26** | **1 / 0 / 0** | **34** | **4.456** | **1.752** | **0.212** | **-0.179** | **6.240 ms** |
| `cand_b1` (sampled `temp>0`, `tail=7`) | 207 | 26 | 26 | 1 / 0 / 0 | 41 (14 inline stats/pick) | 4.456 | 1.836 | 0.212 | -0.179 | **6.325 ms** |
| `B=12` 2-hop (hypothetical `cand_b2`) | ~382 | ~48 | ~48 | 1 / 0 / 0 | ~62 | ~8.15 | ~3.20 | ~0.38 | -0.25 | **~11.5 ms** |
| `B=16` 2-hop (hypothetical `cand_b2`) | ~410 | ~52 | ~52 | 1 / 0 / 0 | ~70 | ~8.35 | ~3.45 | ~0.41 | -0.25 | **~12.0 ms** |

*(For `B=12..16` 2-hop, `dspine2_model.py` prices the 2nd pass at `0.88x` of a full pass because it skips `save_predecessor`.)*

---

## Part B: Tier-0 Draft Latency Elimination (Candidate B1)

1. **Graphing `DSpine2` (26 fixed-pointer segments):**
   - Add a single 128-byte fixed-address `Dspine2State` device struct (mirroring `DecodeState` at [runtime_internal.hpp:1203](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_internal.hpp:1203)): `{slot, pos, anchor, anchor_core_idx, has_prev, previous_ptr, picks_ptr, prev_toks[16], tail_slot_idx}`. Update it with one pinned `hipMemcpyAsync` before Segment 0 (and one 64-byte update per tail step for `prev_toks` + `tail_slot_idx`).
   - Convert the 6 by-value kernels (`k_dspine2_prepare`, `entry_norm_cat`, `entry_finish`, `context`, `embed_from_core`, `tail_step_act`) to read `const Dspine2State *`.
   - Because `rows = bs * 8` and `kDspine2ContextWidth = 904` are **independent of `ctx` and `target_k`**, the entire `Entry -> 3 stages -> 2 spine hops -> Pass-1 + tail_gu_h` body captures into **16 segments** split strictly at RDMA calls, keyed by `rdma_slot` (`slot.tx` pointer invariance, matching `forward.cpp:1543-1556`). `save_predecessor` captures into **3 segments** keyed by `win_n in {1..9}` (or `1..16`), and each tail step is **1 segment** (`step_act` + `tail_down_proj` | `rms_align` + `cand_score_shard_compact`).
   - Cuts host dispatches `219 -> 26` (`launch_ms`: `0.547 -> 0.052 ms`). Note: GPU-side `k_signal_seq` sync flags stay at `33` (`0.148 ms`) because the CPU still waits for `{best_score, best_id}` in coherent memory before posting inline RDMA.
2. **Eliminate all pageable copies & overlap collectives:**
   - Replace `e.dspine2_pkt_local`, `e.dspine2_merged_ids/vals`, and `e.dspine2_step_ids` with pre-allocated `hipHostMalloc(..., hipHostMallocCoherent | hipHostMallocMapped)` pages (fixed device pointers). `dspine2_topk_local` writes directly into the RDMA-registered source buffer; `dspine2_spine_soft_embed` reads directly from the CPU-merged coherent buffer. Eliminates **all 5 pageable H2D and 6 pageable D2H copies**.
   - Replace `bs`-looped D2D copies in `entry_ctx_up7` and `spine_hop` with 2 fused pack/unpack kernels (cuts `64` D2Ds at `bs=4`).
   - Pass `ordered = false` to `dspine2_merge_topk` in Pass-1 (`:1342`).
   - **Greedy tail:** append a wave32 local argmax epilogue inside `k_dspine2_cand_score_shard_compact` writing `{best_val, best_gid}` directly to coherent host memory, then call `inline_pick_batch` (`6 B/seq`). Eliminates 7 FP32 `AllReduce`s + 7 separate `agree_inline` calls (`tail_rdma`: `0.409 -> 0.274 ms`).
   - **Sampled tail:** compute local `{max, sum_exp}` over each rank's ~341 owned entries, exchange `12 B/seq` inline softmax stats, let owner sample locally, and exchange `6 B/seq` token inline (same pattern as `spec.cpp`'s `draft_sample_sharded_depth`, eliminating the 4 KiB FP32 AR!).
   - **Overlap `save_predecessor` vs `lm_head`:** `aux_hidden_fusion` + `swa_wkv3` depend only on L21/37/38/39/40 and L32/36 (not `lm_head`). Queueing them before `inline_pick_batch` hides `~0.14 ms` of `lm_head` turnaround (commit scatter still waits for `valid_rows`).
   - **Bonus Tier-0/1 lever (`Core-8192` Pass-1 shortlist, recall-gated):** `pass1_head` is `308.97 MB` (`1.441 ms`, **32.1%** of drafter!). Running `Pass-1` on `core_head_bal` (`28.18 MB` raw, or `19.73 MB` HMZ3) instead of `e.w.head` saves **`1.310..1.349 ms/draft`** (`1.244 ms` amortized at 95% recall with 5% full-head fallback) while staying 100% lossless because target verifies full `129,280` vocab. *Not* folded into `cand_b1` yet until real code/prose Core-8192 recall is measured on cluster traces.
3. **Optimal Dinkelbach adaptive stopping vs fixed `min_cum_prob = 0.30`:**
   - The marginal condition to add draft `j` is `S_j * T_step > tau * dT_step`, i.e., stop when `S_j < theta* = tau * dT_row / T_step`.
   - At `bs=1` (`unfamiliar_code_greedy`, `T_step ~ 52 ms`, `tau ~ 3.4`, `dT_row ~ 2.9 ms` dominated by target MoE `delta_U ~ 2.6` experts/layer): `theta* ≈ 0.19` (actually close to `k*=4`, `M=5.80` avg!).
   - At **`bs=2` and `bs=4`**, `dT_row` multiplies by `streams` (`delta_U` jumps across all active streams), so fixed `min_cum_prob=0.30` **over-drafts** (`c4`: `M=23.20` -> `121.8 ms/step`!). Dinkelbach trims `c2` (`M=11.60 -> 9.76`, `+3.6%` tok/s) and `c4` (`M=23.20 -> 15.84`, **`+7.2%` tok/s**)!

**Honest takeaway on `cand_b1`:** Even cutting draft overhead by `-0.84 ms` (`7.08 -> 6.24 ms`) moves solo `unfamiliar_code_greedy` only **`64.90 -> 65.69 tok/s` (`+1.2%`)** because `4.46 ms` of `DSpine2-b8` is raw weight DRAM reads and `45+ ms` is the target pass. `cand_b1` is a solid engineering hygiene + concurrency win, not the `3x -> 5x` breakthrough by itself.

---

## Part C: Tier-0/Tier-1 Lossless `tau` Breakthrough (Candidate B2, Existing Weights)

### C.1 Exact Correlated Routed-Expert Union Model `U(M)`

We use the closed-form Markov persistence model `U(1)=6`, `U(t+1) = U(t) + 6*(1-alpha)*(1 - U(t)/384)`:
- `alpha = 0` (independent): `U(8) = 45.46` (matches `LH-DEC1` `AUDIT.md` exact).
- **`alpha = 0.5303` (default conservative anchor):** `U(8) = 25.00`, `U(9) = 27.63`, `U(12) = 35.42`, `U(16) = 45.54`, `U(24) = 64.91`, `U(32) = 83.17`.
- `alpha = 0.5882` (sensitivity where `U(9) = 25.02`): `U(16) = 40.88`.
- Concurrent independent streams `S`: `U_batch(S, m) = 384 * (1 - (1 - U_seq(m)/384)^S)`. At `S=4, m=4`: `U = 53.95`!

### C.2 Head-to-Head Comparison on `unfamiliar_code_greedy` (`131K`, `p1=0.68, p2=0.14, p3=0.05, p_suf_mid=0.22`)

| Lever | Avg `M` | Expected `tau` | Step Time | Target Raw Floor | **tok/s** | Delta vs `cand_b1` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`cand_b1` linear (`k*=4`)** | 5.80 | 3.393 | 51.65 ms | 32.25 ms | **65.69** | baseline | Keep |
| **`2-hop B=8 -> 12`** (`0.72x` off-dist pen.) | 12.24 | 3.700 | 78.50 ms | 50.48 ms | **47.14** | **-28.2%** | **KILL** |
| **`2-hop B=8 -> 16`** (`0.72x` off-dist pen.) | 15.92 | 3.703 | 90.49 ms | 60.55 ms | **40.93** | **-37.7%** | **KILL** |
| **`tree M=6`** (1 root branch, `0.88x` att.) | 6.72 | 3.521 | 54.72 ms | 34.90 ms | **64.35** | **-2.0%** | Conditional only (`alpha>=0.70`) |
| **`tree M=7`** | 7.64 | 3.642 | 58.43 ms | 37.54 ms | **62.33** | **-5.1%** | **KILL** at `alpha=0.53` |
| **`tree M=8`** | 8.56 | 3.729 | 61.49 ms | 40.16 ms | **60.65** | **-7.7%** | **KILL** at `alpha=0.53` |
| **`tree M=9`** | 9.48 | 3.807 | 64.62 ms | 42.79 ms | **58.92** | **-10.3%** | **KILL** at `alpha=0.53` |
| **`tree M=12`** | 12.24 | 3.992 | 73.65 ms | 50.48 ms | **54.20** | **-17.5%** | **KILL** |
| **`tree M=16`** | 15.92 | 4.171 | 85.51 ms | 60.55 ms | **48.78** | **-25.7%** | **KILL** |
| **`DSpine2 + Suffix Hybrid`** | **6.49** | **3.962** | **53.98 ms** | **34.90 ms** | **73.40** | **+11.7%** | **SHIP (#1 WINNER)** |

*(With `alpha=0.5882` where `U(9)=25.02`, `b2_hybrid` hits **`76.26 tok/s`** vs `68.04` `cand_b1` and `64.70` `stock_b8`.)*

### C.3 Detailed Verdicts on All Three Part-C Mechanisms

1. **2-Hop Chained `DSpine2` (`B=8 -> B=12..16`): KILLED.**
   - `dspine2_draft_batch` expects target-fused `[L21,37,38,39,40]` hidden states in `batch.slots[b].previous` and target L37..39 window rings ([dspine2.cpp:955,1004,1131](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:955)); feeding `DSpine2`'s own stage-2 `h_base[7]` is off-distribution. Even ignoring accuracy loss, `p^8 = 0.046` on code (`0.0028` on prose) buys only **`+0.31` tau** for **`+5.5 ms` extra draft pass + `+21 ms` extra target MoE** (`-28%` to `-38%`!).
2. **Branching Tree Verification (`M=6..16`): CONDITIONAL, OFF BY DEFAULT AT `alpha=0.53`.**
   - **Code check:** `hm_sparse_mla` **already implements `p.tree` bitmasking** ([pages.hpp:59-60](/workspace/HaloMesh-dspine2/kernels/hip/pages.hpp:59), [attention.hip:385-386](/workspace/HaloMesh-dspine2/kernels/hip/attention.hip:385)), and `StepPlan` already carries `tree_lo`/`tree_hi` ([runtime_internal.hpp:744](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_internal.hpp:744)), **but the runtime always passes `pa.tree = nullptr`** ([forward.cpp:1055,1102,1144](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:1055)).
   - **Why `p.tree` cannot be turned on trivially at `131K`:** `attention.hip:386` rejects `p.n - p.tree_start > 16`, which fails on `long_attn` because `p.n = 128 + cnt - 1 + cnt * 512` puts top-k keys *after* the window span. Putting `-1` directly in `attn_idx_batch` bypasses that limit for any `M`. In addition, tree support requires: (a) per-node `abs_pos = p0 + depth` (lifting [forward.cpp:2251](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:2251)), (b) flat scratch KV instead of in-place `window_ring`/`comp_state` so siblings don't overwrite the same `(p0+d)%128` slot, (c) parent-chain `eng_hist` walking ([forward.cpp:2376](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:2376)), and (d) exact SpecInfer without-replacement sequential residual sampling for `temp > 0` (proven TV distance `< 1e-12` in `test_dspine2_model.py`).
   - **Why `tree` loses here:** `tree` wins on *dense* models where extra rows are nearly free. On a 384-expert MoE, `alpha=0.53` charges `~2.8 ms/row`. `tree_alpha_sensitivity` (`p1=0.68, p2=0.18, p3=0.05`, no suffix) shows the exact crossover:
     - `alpha=0.5303` (`U(8)=25.00`): `lin(M=5) = 53.49`, `tree6 = 53.51` (tie!), `tree9 = 50.13`.
     - `alpha=0.7000` (`U(8)=18.23`): `lin(M=5) = 58.71`, **`tree6 = 59.69` (+1.7%)**, `tree9 = 57.97`.
     - `alpha=0.8500` (`U(8)=12.16`): `lin(M=6) = 65.33`, `tree6 = 66.56`, **`tree9 = 67.47` (+3.3%)**.
     - `alpha=0.9200` (`U(8)=9.30`): `lin(M=6) = 69.06`, `tree6 = 70.37`, **`tree9 = 73.13` (+5.9%)**.
   - **Gate rule:** Do NOT implement tree verification until live cluster telemetry proves `alpha >= 0.70` (`U(8) <= 18`). Even then, only `M=6..9` root-branch trees pay off.
3. **`DSpine2 + Suffix/Edit Hybrid Fusion`: #1 WINNER (`+11.7%` solo code, `+10%` `c2/c4`, `+4.6%` edits).**
   - Right now, `DSpine2` and `Suffix` are **mutually exclusive**: [spec.cpp:1084-1097](/workspace/HaloMesh-dspine2/kernels/runtime/src/spec.cpp:1084) skips `DSpine2` if `suffix_hit` fires at position 0, and discards any suffix match that starts at `j in {1..7}` inside `DSpine2`'s draft! Same in [control-plane/src/ffi.rs:2523-2557](/workspace/HaloMesh-dspine2/control-plane/src/ffi.rs:2523).
   - **Lossless composition:** Right after `dspine2_draft_batch` produces `d_0..d_{k-1}` (with zero GPU overhead, purely on CPU inside `dspine2_draft_batch`!), append `[anchor, d_0..d_{k-1}]` to a scratch copy of `TokenHistory` (or probe `ngram_draft` on the extended tail) looking for a `>= 4`-gram (greedy) or `>= 6`-gram match ending at `d_j` (`j = k-1` down to `1`). When found, truncate `d` at `j` and append the suffix continuation `s_0..s_{L-1}` up to `M=16` (or `M=24` when `match_len >= 10` solo!).
   - **Exact `temp > 0` parity:** Set `sq.count = 1; sq.ids[0] = s_t; sq.probs[0] = 1.0;` in `seq.pending_q_sparse[r]` for each appended suffix row! [forward.cpp:2601-2625](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:2601) ALREADY handles `pending_q_sparse` rejection sampling: `u * 1.0 < p(s_t)` accepts with exact prob `p(s_t)`, and on rejection `residual[s_t] = max(0, p(s_t) - 1.0) = 0.0` samples exactly from `p` with `s_t` removed! (Proven TV distance `< 1e-12` in `test_dspine2_model.py`!)
   - **Why it beats trees 3-to-1:** A mid-draft suffix continuation delivers `~0.82` marginal survival per row vs `0.14` for a `p2` tree branch, paying **~3x fewer MoE expert reads per committed token**.
4. **Target-Draft Overlap (`kCandidateLayer`):** **KILLED for Layer 20.** Only `save_predecessor` (`aux` + `swa_wkv3`) can overlap ahead of `lm_head` inline RTT (`~0.14 ms`), which is already included in `cand_b1`.

---

## Part D: Ranked Implementation Blueprint (`Candidate B`)

### D.1 Implementation Priority Order (Code Next First)

| Priority | Patch Slice | Exact `file:line` Targets | Est. LOC | Risk | Counterexample / Failure Mode |
|---:|---|---|---:|---|---|
| **1 (CODE NEXT)** | **`DSpine2 + Suffix Hybrid Fusion`** (greedy + sampled via `pending_q_sparse` one-hot, `M<=16` / `24` strong) | [dspine2.cpp:1540-1546](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:1540), [spec.cpp:1049-1110,1199](/workspace/HaloMesh-dspine2/kernels/runtime/src/spec.cpp:1049), [forward.cpp:2595-2625](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:2595), [runtime_internal.hpp:595](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_internal.hpp:595) | ~90-130 | **Low** | Rank divergence on `ngram_draft` if `history` differs? Safe: `TokenHistory` is identical across all 3 ranks (`forward.cpp:2195`), and add 1 `agree` check on `ext_len`. Also check `kMaxDraftBlock=8` cap in `verify_sharded_unfiltered_batch` (`forward.cpp:1843`) and `pending_drafts` bounds (`kSpecCompMaxRows`). |
| **2** | **Cheap Tail + Stopping Cuts** (`Load::nt` in `dspine2_cand_dot`, `ordered=false` Pass-1, greedy GPU local argmax + 6B `inline_pick_batch`, dynamic Dinkelbach `min_cum_prob` scaled by `streams`) | [runtime_ops.hip:4398,4413,4520](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_ops.hip:4398), [dspine2.cpp:1342,1484-1545](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:1484), [engine.cpp:759-767](/workspace/HaloMesh-dspine2/kernels/runtime/src/engine.cpp:759) | ~140-180 | **Low-Med** | Verify `Load::nt` doesn't regress when tail candidate IDs repeat across `j=1..7` (A/B gate on `gfx1151`). Verify `dspine2_merge_topk(..., ordered=false)` tie order in filtered `top_k`/`top_p`. |
| **3** | **Coherent Zero-Copy Landing + `bs>1` Fused D2D Pack + `save_pred` Pre-`lm_head` Queue** | [runtime_internal.hpp:1171-1173](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_internal.hpp:1171), [dspine2.cpp:42-45,180,240,1176,1314,1448](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:42), [forward.cpp:2407,2703](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:2407) | ~160-220 | **Med** | `save_pred` queued before `lm_head` must run on a staging buffer and only scatter `valid_rows` into `dfly_window` after rollback so rejected drafts never corrupt SWA rings! |
| **4** | **`Dspine2State` + 26-Segment `DSpine2` HIP Graphs** | [runtime_internal.hpp:700](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_internal.hpp:700), [runtime_ops.hip:3721-3794,4235-4275](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_ops.hip:3721), [dspine2.cpp:936-1545](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:936) | ~300-400 | **Med** | Largest LOC change for smallest solo gain (`~0.49 ms` launch saving -> `<1%` solo tok/s). Do *after* #1-#3. Key graph instances by `rdma_slot` (`slot.tx` invariant!). |
| **5 (Experiment)** | **`Core-8192` Pass-1 Shortlist** (recall-gated, 95% hit -> `-1.24 ms/draft`) | [dspine2.cpp:1306-1312](/workspace/HaloMesh-dspine2/kernels/runtime/src/dspine2.cpp:1306) | ~40-60 | **Low** | Must measure real code/prose `Core-8192` token coverage first; rare-identifier misses hurt `tau`. |
| **Deferred** | **Root-Branch Tree `M=6..9`** (only if cluster measures `alpha >= 0.70`, `U(8) <= 18`) | [forward.cpp:1055,2251,2376](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:1055), [runtime_ops.hip:1424](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_ops.hip:1424) | ~450+ | **High** | Net negative (`-2%` to `-26%`) at `alpha=0.53`. |

*(Also required outside `dspine2.cpp` to eventually close the true `3x -> 5x` gap vs `stock_b8`: lossless `HMF8` + `FP32 hc_fn` pack (note `HMF8` alone only moves `unfamiliar_code_greedy` `73.40 -> 74.65 tok/s`, `+1.7%`), hardware `rxe -> E810` Gen4x4 NICs, and a retrained longer-horizon `B=16..32` drafter such as `DSpine3-b16` / `DFlash-32` with a pruned draft head.)*

### D.2 Four-Dimensional Performance Table (`ctx = 131,072`, Modelled from `model_output.json`)

| Workload (`131K`) | `stock_b8` | `cand_a` | `cand_b1` | **`cand_b2` (Hybrid)** | Ceiling / Notes |
|---|---:|---:|---:|---:|---|
| **Cold / Warm TTFT** | baseline | unchanged (small prefill H2D pin win) | unchanged (draft stays off Token-0 path) | **unchanged** | `dspine2_save_predecessor` stays deferred after prefill Token 0 ([forward.cpp:2774](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:2774)) |
| **Unfamiliar Prose (greedy)** | `42.17 tok/s` (`tau=1.85`, `43.96 ms`) | `44.09` | `44.73` | **`45.32 tok/s`** (`+7.5%`, `tau=1.89`, `41.59 ms`) | `2.03x` live V15.1 `M=1` (`22.3 tok/s`); **NOT `3x` vs `stock_b8`** |
| **Unfamiliar Prose (sampled)** | `41.29 tok/s` | `43.16` | `43.78` | **`44.31 tok/s`** (`+7.3%`) | Exact lossless TV=0 |
| **Unfamiliar Code (greedy)** | `62.59 tok/s` (`tau=3.39`, `54.21 ms`) | `64.90` | `65.69` | **`73.40 tok/s`** (`+17.3%`, `tau=3.96`, `53.98 ms`) | Raw target floor `34.90 ms`; `3.29x` live V15.1 `M=1` / `2.16x` model `M=1` |
| **Unfamiliar Code (sampled)** | `61.66 tok/s` | `64.08` | `64.84` | **`72.48 tok/s`** (`+17.5%`, `tau=3.67`, `50.62 ms`) | Exact lossless via `pending_q_sparse` one-hot |
| **Editing (greedy)** | `139.03 tok/s` | `141.16` | `141.91` | **`148.49 tok/s`** (`+6.8%`, `tau=11.80`, `79.48 ms`) | `4.38x` model `M=1` / `6.66x` live V15.1 `M=1` |
| **Concurrent `c2` (code, floor >=40)** | `43.30`/s (`86.61` agg) | `43.36`/s (`86.72`) | `44.91`/s (`89.81`) | **`49.33`/s (`98.65` agg, `+13.9%`)** | **PASSES `>=40 tok/s` floor** |
| **Concurrent `c4` (code, floor >=40)** | `27.84`/s (`111.38` agg) | `27.87`/s (`111.47`) | `29.88`/s (`119.50`) | **`32.69`/s (`130.77` agg, `+17.4%`)** | **MISSES `40 tok/s` floor** (`U_batch(4,4)=53.95` drives `105 ms` step!) |
| **Cold Prefill** | unchanged | unchanged | unchanged | **unchanged** | Untouched native weights & prefill path |
| **Lossless Parity (greedy & `temp>0`)** | exact | exact | exact | **exact (TV = 0)** | Native weights untouched; no lossy quant or tolerance relaxation |

### D.3 What Needs Live `gfx1151` Cluster Measurement Next

1. Actual per-layer `U(M)` routed-expert count for `M in {1, 4, 5, 6, 8, 9, 12, 16}` on real unfamiliar prose/code (decides whether `tree` is dead or alive at `alpha >= 0.70`!).
2. Actual `DSpine2-b8` `p1`, `p2`, `p_suffix_mid`, and `Core-8192` token recall on unfamiliar prose/code traces (decides Priority #5 `Core-8192` Pass-1 shortlist).
3. Micro-bench of `dspine2_cand_dot` `Load::nt` vs `Load::normal` across `j=1..7` and true `tail_down_proj` MALL residency on `gfx1151`.
4. Verification of whether `cand_a` + Priority #1 Hybrid raises `M=1` / `bs=1` efficiency past the current `88%` DRAM model assumption (note: live V15.1 `M=1` non-spec was `44.9 ms` vs model `29.5 ms`, so `M=1` and small `M` currently suffer unmodeled launch/rxe/occupancy tax).
