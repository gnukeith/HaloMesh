# LD-DEC34: Specialized Engine and Speculative Architecture Study

Scope: 100% lossless levers for T1 DSpine2, T2 DFly2, T3 Mistral 5 Flash MTP3, and T4 OBLITERATUS `G + P` on 3x gfx1151 (`243.60 GB/s/rank`, `50.54 TF/rank`, 3-way TP, 2-hop 51.22 Gb/s RoCE). Target: move T1/T2 from ~40 solo / ~8.8 S=8 floor to 100+ solo / 40+ per stream.

Evidence tags used below: `[L0]` means primary source (paper, upstream source, docs, or local source file) opened in this session. `[L1]` means I ran the executable model or reproduced the arithmetic in this session. `[L1-M]` is archived measured HaloMesh data recomputed here. `[UNVERIFIED-EXTERNAL]` flags claims I could only read in abstract/PR/vendor summary, not full source or independent run.

## Bottom line

Build the **TreeCache stack** first: DSpine2/DFly2 already compute top-16 per slot; add DFlash2's pair selector/conv, then Sequoia DP tree width and SpecExec-style cached traversal. On the G6N floor at p1=.82, 15 drafts/stream gives tau 6.05 (chain 5.32), 23 gives 6.47. Stacked with multi-tap TTT, O(1) SAM/AST suffix, survival-ranked all-stream budget and head shortlist the model lands at **115 solo unfamiliar (89-150)**, **190 edit/tool**, **31 S8 unfamiliar (26-41)** and **45 S8 agentic (35-57)**. The single biggest S8 gap is not tree shape: at S8 unfamiliar, 40/s needs suffix hit rate h ~0.55 at 16 rows/stream or deeper TTT p1 ~0.88 (model frontier section 11). On agentic edits h ~0.58 is already normal, so 40+ is realistic there; for pure fresh prose S8, treat 40 as a 0.9-p1 / deep-chain target, not a B8 chain target. `[L1]`

Top 5 ranked by wall-time leverage per implementation risk:

| Rank | Breakthrough | Solo unfamiliar | S8 unfamiliar | S8 agentic | Where it lands |
|---|---|---:|---:|---:|---|
| 1 | **R1 TreeCache block verify**: DFlash2 selector/conv + Sequoia DP + SpecExec resume over per-slot top16 | 57.7 | 17.6 | 17.6 | T1/T2 readout; T4 P; T3 block-draft |
| 2 | **R2 TTT multi-tap + selector retrain**: EAGLE3 3-tap fusion + DFlash2 conv/pair head + DSpine2 Token Spine, random-anchor unroll | 74.7 | 17.3 | 17.3 | T1/T2/DSpark, T4 P; T3 MTP tap |
| 3 | **R3 SAM + grammar/AST jump + suffix hybrid**: O(1) longest suffix, grammar out-degree-1 spans, diff/AST templates | 67.3 | 19.9 | 35.8 | All 4 tracks, biggest edit/tool win |
| 4 | **R4 Global survival budget + DStream/TBO**: vLLM adaptive verify + DSpark conf + all-stream fairness + overlap | 56.7 | 21.3 | 30.6 | S8 floor scheduler; 1.2-1.6x |
| 5 | **R5 Head shortlist + native MTP3/P**: 2K-cluster head, draft early-exit, peer-only P, BF16 draft KV rollback | 50.3 | 18.0 | 18.0 | experiment/T4 1.4-2x; T1/T2 5-15% |
| - | **Stack R1-R5** | **115.5** | **31.1** | **45.3** | Modeled, not measured |

Exact script: `taskset -c 10 python3 -B work/ld-dec34-specialized-engines-study/transfer_cost_model.py` (`[L1]`, self-check passes).

## 1. Method and baseline

G6N's `step_ms(M)` is the anchor: `U=384*(1-(63/64)^(1+(M-1)*0.55))`, DRAM `(5.170 + 0.2507*U + KV)/243.6`, FLOPs `M*12.031/50.54`, RDMA `0.88 + M*40*2*5120*2*(2/3)/6.25/1e3`. Values: M=1 28.4, M=9 55.2, M=16 77.3, M=24 101.0, M=40 143.8, M=64 198.3, M=128 300.7, M=192 362.2, M=256 400.3 ms. Add DSpine draft `3.5+0.16k+n_neural*(0.83+0.03k)` ms (calibrated A43: solo K8 5.7, S8 K4 11.8) and save `0.35+0.075*M_total` ms. Baseline calibration: solo M=9, p=.60 chain -> tau 2.47, 62.1 ms, 39.9 tok/s (anchor 40.0); edit/suffix M=12 -> 6.38, 88.5 (anchor 91.7); S8 fixed 5 rows/stream, 3 learned + 5 suffix -> tau 1.40, 154.1 ms, 9.1 (anchor 8.8, A43 prose slowest 8.36-9.05, agg 68.6-75.9). `[L1]` local `team/reviews/G6N.md:80-86`, `lab/a43-.../REPORT.md`, `cand-c-v7b-cross/src/PERF_LEDGER.md:449,485`.

Why 40 and 8.8 now. Current DSpine2 B8 sets `kDspine2Block=8`, kDspine2Rows=8, `kDspine2TopM=16`, `kDspine2CoreK=8192`, `kDspine2Pass1TopK=1024` (`runtime_internal.hpp:66-83`); solo gets K=8. At S=8 `draft_cap` returns 0 above `max_active=3` unless suffix hit, and suffix quickly gets a 16 draft cap (`runtime_internal.hpp:653-675`, `spec.cpp:1159-1182`, `ffi.rs:2262-2268`). `dspine2_pass1_prefix_lengths` stops when product of max probs falls below `.30`, tightened to `.48` at 8 active (`dspine2.cpp:382-466`). So S8 has 3 learned chains stopping near 2 accepted + 5 suffix/1-token streams; floor is ~1 token/step. That is a scheduler bug as much as a drafter gap.

## 2. Primary-source findings, speculative side

### 2.1 EAGLE-3: the free win is the input, not the tree

EAGLE-3 drops feature regression, predicts tokens directly, fuses low/mid/high target layers into draft input, and trains with training-time test (self-generated tokens under a tree mask, replaying multi-step shifts). Draft is still one decoder layer. Chain length 3, batch 64: +38-40% throughput; train data 8x EAGLE; up to 6.5x solo HumanEval, AL up to 7.5; tree depth grows 6->8 at same node budget. SGLang bs64 1.38x. `[L0]` P1 lines 64,184-193,1090,1141-1174,1543-1545.
Transfer: DSpine2/DFly2 only tap last hidden + L32/L36 index picks today (`dspine2.cpp:1219-1250`, `forward.cpp:1828-1829`). Add 4 taps (e.g. 8/21/37/39 or 6/20/32/39) projected+concatenated to 5120 before draft entry; add 5% draft traffic in the entry projection, but DSpine2 already calls `dspine2_aux_norm_cat` for 4 aux layers (`dspine2.cpp:1126,1348`) so taps are already staged. Training-time test is the critical recipe: unroll 4-6 draft steps on the block mask with target features frozen, random anchor per row. Counter: EAGLE-3's 1-layer cap and P1's own note that chain AL saturates unless data scales; DFlash2 block 5L+conv beats it on Qwen in vendor table (P3).

### 2.2 DFlash / DFlash2: parallel block + selector + two-tap conv

DFlash: 5-layer block diffusion, 16 masked slots, target features from 5 layers fused and KV-injected every draft layer, anchor + masks in one pass, shared embed/head frozen, random anchors during training, loss weight exp(-(k-1)/gamma) early positions, block-sparse FlexAttention. 4.9-6x Qwen, >2.5x EAGLE3. `[L0]` P2 lines 101-112,314-315,462-466,495-506,531-548,1065-1067. AngelSpec trains the family: MTP on diverse chat, block-diffusion/DFly on code+math, and treats verification depth as a shared batch resource (DFly +30% AL Hy3-A21B, 1.98-2.40x AR, +10.5-11.8% vs DFlash). `[L0-abs]` P21.
DFlash2 (vendor blog, no paper): keep top16 candidates per position, score adjacent pairs with compact 256-d bilinear low-rank gate (+2.0M params, +0.6% cycle latency); two-tap dynamic depthwise conv before/after attn+MLP (+16.5M, 3% params, +0.7%); together +1.3% cycle latency, +1.05 AL (21%) mean, 16-25% throughput, 2.7-3.4x AR Qwen3.8-27B bs1. Chain GSM8K: DFlash 4.27 -> selector 4.61 T0 / 4.25 T1, oracle top16 6.79; recall@1 85.4%, recall@16 99.5% first pos decaying 87.8% last. DSpark correction +77.8M/+9.6% latency for 4.49 vs selector +2.0M/+0.6% for 4.61 and ~16x lower latency. `[L0-vendor]` P3 lines 275-308,472-518,525-613,1097.
Transfer is almost too clean: DSpine2 already has `kDspine2TopM=16` per slot (`dspine2.cpp:233-245`, `runtime_internal.hpp:90`); DFly2 shortlists k=(head_rows+2)/3 per rank (`spec.cpp:846-863`). Add pair-selector + conv to DSpine2/DFly2 draft weights (retrain), then feed top16 into Sequoia DP. Cost: 2M/16.5M params small; selector scores 15x15 pairs x16 positions in one wave32 kernel; keep full draft p/q for sample exactness only for chosen path, not all 240 pairs.

### 2.3 DSpine2 and DFly2: zero draft KV and target sparsity

DSpine2: Dual-Path Memory = shared target attention KV in place + closed-form parallel advance of target GDN state across 7 slots; Token Spine = sparse shifted token expectation in native embedding space before upper 2 FFN layers (not post-FFN low-rank bottleneck); Fused Readout one-hop. 5-layer trunk, B=8; DS-V4.1-Flash results: +13% B5 and +28.5% B8 vs DSpark; conditional slot survival 77.0-82.3% across all 8 slots vs DSpark 79.2->70.9 (21.5% 5-slot survival); up to 3.65x e2e SGLang; no draft KV for PD. `[L0]` P5 209-235,547-576,1013-1024,1203-1285,5570-5680.
DFly2: 3 draft layers each paired to a target DSA layer; reads target KV + first-step target top-k selection (512 in paper DS-V4.1 F, local union L32/L36 is 1024 ints `dspine2.cpp:1220,1249`); starts draft attention from paired target layer weights; last hidden gated; intra-block correction rereads context. One selection made one step early covers ~9/10 later token picks; removes 75% KV add on DS-V4.1, 1.73x concurrency at 32K; +62%/+81% throughput 64K; general AL margin 3.9-10.5%, long/agentic 10-31.5%. `[L0]` P4 100-111,646-722,943-964,991-1132, local kDflyRows=6 (`runtime_internal.hpp:73`), BF16 window retained (local runtime PERF).
Counter: local installed fine-tune modified 160 attention tensors so DFly2 AL 2.63 vs DSpark 3.12 on code and +13.5ms step; retrain or use matching base. `[L1-M]` PERF line 80. DFly2 in vLLM is gfx950 only today (`vllm_spec_dfly.md`); HaloMesh already has its own HIP path, don't wait for vLLM.

### 2.4 DSpark, Mistral MTP, LongSpark, hierarchical head

DSpark: parallel block + rank-256 Markov chain + confidence head; schedules verify length from survival product + engine cost; 60-85% per-user over MTP1 at matched throughput. Local: 3 layers, 128 experts top3, block 5 (`runtime_internal.hpp:66-70`), `dspark_k=5`, `.30` threshold. `[L0]` P6 abstract, local lines, vLLM adaptive doc.

Mistral 5 Flash MTP: one physical DSA+MoE draft layer rolled depth 3; SGLang resolves `steps 3, topk 1, draft 4`, BF16 draft KV; Flash TP4 MTP3 c=1 412.9 tok/s (524 BF16 KV), 8K 484.3 AL 3.60, c16 TP8 655.6; SGLang PR says accept 2.97 TP4 greedy, smoke 3.5/4=83.3%. vLLM recipe `num_speculative_tokens=3`. Local A12: MTP private 6.52GB, one pass 3.602GB (`532MB + 10*11.7MB + head 2.953GB`), 3 passes 10.8GB global. `[L0]` P22 SGLang Mistral doc lines 33,131,163,308; P23 vLLM recipe; A12 lines 68,131,168.

LongSpark: block drafter from fixed-size multiscale target-verify views, zero growing persistent state; abstract only `[L0-abs]` P20. Good experiment/T4 MTP/DFly long-context pattern: no draft KV beyond last 256/512 window.

vLLM hierarchical LM head: trained centroids + token permutation, score topK clusters then their rows; original weights untouched; approximate shortlist only affects drafts; target full verify. `[L0]` P23 hierarchical doc. For Mistral V=262144, 4096 centroids x64 rows, top32 =2048 rows = 23.1MB head versus 2.953GB (1/128). Saves 12.1ms per 3-step T3 draft or 18.1ms T4 TP2 draft; exact fallback when draft cluster misses.

### 2.5 Medusa, Sequoia, SpecExec, MagicDec

Medusa: K heads on same final hidden, shared LM head init; Cartesian top-s + tree attention; 5 heads, 64-node pruned tree beats random 256; 2.2x Medusa1, 2.3-3.6x Medusa2; typical acceptance is lossy, use greedy/rejection. `[L0]` P7. On HaloMesh, Medusa2's parallel heads become top-k candidate generator on DFly/DSpine last hidden; tree verify is R1.

Sequoia: exact DP `T(n,b)`, positional acceptance vector, sampling without replacement + uniform fallback, hardware optimizer from measured latency table; +33% tokens vs 16 independent chains at tree 512; up to 4.04x A100 / 9.5x L40 offload; 64-128 nodes on-device, 768 offload. `[L0]` P8 297-378,563-807,1968-2000,2351-2464. Our DP check: p=.60 N=8 chain 2.47 -> tree 3.29 (+33%), N=15 3.72 (+50%); p=.82 N=15 5.32->6.05 (+14%). Tree root split is mostly one chain + rank2 side branch; don't expect magic when p1 is already .88 (+9%). `[L1]`.

SpecExec: modified Dijkstra SSSP over cumulative draft probability, K-node tree; target pass computes p at every node and stores a cache; sequential sample walks cache until miss; exact same seed output, distribution per prefix; up to 20 tokens/pass; target tree size optimum below max-AL because bigger tree costs linear; draft tree top-k is deterministic (can use target top16 pair scores). `[L0]` P12 369-493,710-822,1327,1552. HaloMesh use: store top16 probs + full selected node p? For greedy store argmax/top16 q; for sampled store normalized p per node or residual CDF only; 64 nodes x129280 x4=33MB/stream, 264MB at 8 (fits 4GiB KV pool separately; keep in POOL_ORACLE, not KV).

MagicDec: long ctx KV is bottleneck; sparse draft KV (StreamingLLM sink+window budget 256/512) + full-KV exact target; speedup grows with batch; 2x LLaMA2-7B-32K, 1.84x LLaMA3.1-8B-128K at B32-256; draft KV can be 38-140% of target weights. `[L0]` P9 118-132,172-252,1214-1218. HaloMesh: DFly/DSpine share target KV; Mistral MTP BF16 draft KV at 528B/token? local A12 524MB/layer/400K; cap MTP draft to 512 sink+recent, catch up recent via A41 134MB chunk; counter distant retrieval AL drop.

### 2.6 Retrieval / suffix / AST / streaming / Jacobi

PLD: match last 1-3 tokens in prompt, copy 10; 2-4x input-grounded, no train. REST: suffix array up to 16 tokens, Trie top64 tree attention, 27GB Python datastore, <1ms retrieval; 2.36x HumanEval 1.62x MT. SAM: static+dynamic suffix automaton, amortized O(1) state transfer worst O(L), exact longest suffix, top-k static Prim tree, dynamic preferred unless static longer by bias; +18% over retrieval, +3.28-11.13% over EAGLE2. Local HaloMesh current: FNV 4/8-gram anchor postings, 128 scan cap, graded caps 12/48/256 (`speculation.rs:131-180`), exact byte match; not longest suffix and not automaton. Swapping to SAM gives exact longest suffix without scanning 128 postings; top-k successor tree from static codebase corpus (tenant-scoped/purge) gives multi-branch candidate. `[L0]` P13/P14/P15, local lines.

Grammar-as-a-Drafter: merge grammar out-degree-1 spans with model/lookup draft row width K; agreeing promoted to GRAMMAR, disagreeing truncated; verify accepts grammar tokens without logits (use tokenizer-canonical expansion); JSON AL 1.30-2.06 ->3.64-5.43, 2.66-2.81x B1, 1.14-1.70x B64, preserves schema accuracy; warns tokenization drift for forced text. `[L0]` P17 abs v3. AST/Verilog: FRAG at AST boundaries + syntax-enriched Medusa heads 5.05x, pass@10 +17.19%; HaloMesh practical: parse edit hunks/indent/bracket stack, copy AST-to-template spans (function signature, closing braces, `else`/`try` blocks) as point mass. `[L0]` P18.

Speculative Streaming: g extra MSA streams predict y_{t+j} in same forward; tree top-k, early-exit layer (rank8) prunes; 1.8-3.1x; 2025 lossless mode 2-3.5x, ~1000x fewer params than Medusa. `[L0]` P16 abs/HTML. Transfer: add 2-3 extra MSA prediction heads to DFly/DSpine draft hidden (not target); cheap cross-token. Lookahead: Jacobi lookahead branch W=5,N=3 plus ngram pool G=2; 1.8x MT, 4x code 8GPU; needs spare compute; at S8 our target is memory-bound and extra rows cost expert union (3.3ms/row at M40 A43), use only on under-filled batch or as ngram pool without lookahead rows. CLLMs: fine-tune target on Jacobi trajectories, 2.4x MT/3.4x Spider, no extra state; HaloMesh published weights must stay untouched, so use consistency loss to train drafter TTT (pseudo-target fixed point), not target.

## 3. Engines: exact mechanics worth copying

**SGLang.** RadixAttention: token-granular compressed radix tree, split mid-node once on match, LRU heap over leaves, `lock_ref` pins active, `extra_key` tenant namespace (`radix_cache.py:351-495,655-680`). HaloMesh already has 128-token prefix pages with YOCO/DSpine2 state capture, so don't add a tree; add `lock_ref` per active + tenant extra key to engine page pool and 128-token anchors during decode (G6N). Zero-overhead scheduler: `event_loop_overlap` launches batch N, `result_queue.append(batch.copy(), result)` and processes N-1 while GPU runs; FutureMap holds placeholder token IDs resolved on forward stream; CUDA graph two streams (`scheduler.py:2594-2670`, Lua blog v0.4). HaloMesh control-plane worker already async steps (step_batch + FFI); missing piece is two-step in-flight queue for decode (`async_scheduling_depth=2`) and overlapping sampler/pick/planning with next target launch. TBO `two_batch_overlap.py:81-137,404-469,506-568`: split sequences/rows balanced into two microbatches; child A attn/FFN overlaps child B DeepEP dispatch/combine; same CUDA graph captures tbo split; no TBO at tiny batch (comment line 80) because fixed barriers cost more. HaloMesh: split S=8 into two cohorts of 4 decode rows; run target cohort A MoE while drafting/B collectives of cohort B; our allreduce phases are ~52us M6, 96us M6 MoE, 325us M16 p99 (V14) so TBO can hide 50-300us/layer*40=2-12ms S8; exact same as A43 "hide existing communication" 5.6ms half-target wire. DeepEP: `EPBuffer` normal vs low_latency unified; expanded grouped-GEMM layout; deferred epilogue + `previous_event` explicit overlap; `do_cpu_sync=False` GPU receive counts for decode; EngramBuffer multi-layer fetch returns one completion hook per layer (matches HaloMesh Layer1/14). No zero-SM RDMA; ROCm via MORI low-latency only (README 45,296-300,396-400,516). Transfer: don't import EP; borrow Engram per-layer hooks + deferred epilogue for Engram L14 overlap (A02).

**vLLM V1.** Unified scheduler is a token-gap ledger `{req_id: num_tokens_with_spec}`; running first, then waiting; chunked prefill default true; `long_prefill_token_threshold` caps long prompt chunks; async scheduling depth default 2 overlaps host with GPU step; preemption is recompute not swap; config `async_scheduling_depth=2` specifically says deeper queue helps low-batch decode across nodes with speculative decoding (`config/scheduler.py:105,172,311-318`). Adaptive verification (`adaptive_verification.md`): score every (req,pos) by product survival, admit globally top slots until cost-model budget; startup profiles step size vs 2 contexts to fit bytes+KV cost; draft early exit stops AR drafter on GPU; confidence=head / logistic online / suffix stats; limitations: full CUDA graphs, no LoRA/PP, device query length backend. Dynamic SD: `[bs_start, bs_end, K]` e.g. 1-16 K5, 17-32 K4, 65-128 K1, >128 K0; disabled with MoE DP. Suffix decoding GPU `ngram_gpu`: own prompt+output + 1M-token corpus ring, match 2/4 anchors, frequency top next; adaptive stats per source/match/pos; warning corpus shared across salt unless `suffix_decoding_corpus_tokens=0`; seeded sampling not reproducible with corpus/adaptive. DFly vLLM only gfx950 today. Copy: survival-ranked global budget + startup cost profile exactly into `eco_spec_select`/scheduler; fix suffix per-tenant.

**TensorRT-LLM.** Overlap scheduler default: launch step n forward+sample async, process n-1 CPU during GPU; exception retires context-only first token before next prefill; `enable_client_io_during_gpu_wait` off. Spec doc: EAGLE3 linear or dynamic tree (`dynamic_tree_max_topK=10`, budget); MTP-Eagle dynamic tree greedy only; `draft_len_schedule`/max_concurrency linear only; SA out-degree-1 suffix automaton composable with MTP/EAGLE3/PARD; DFlash block diffusion; PARD mask-token parallel; MTP vanilla vs MTP-Eagle reuse one layer. MoE guide: `EXTERNAL_COMM` host dispatch/combine with multi-stream chunk overlap vs `FUSED_COMM` MegaMoE single persistent kernel dispatch+FC1+GEMM+combine; fusion fixed 3 NVLink barriers + bucket metadata threshold 512 tokens/rank, don't fuse low-M decode; DWDP prefill only weight prefetch; EPLB dynamic redundant experts; fuse shared expert optional. Copy: 8-16 row decode chunking already; threshold-gate fusion; dynamic tree EAGLE3 greedy (sampled tree needs exact rejection); SA as pre-draft filter.

**llama.cpp / ik_llama.cpp / Strix forks.** llama.cpp has 12+ spec types: draft-eagle3 one-layer hidden, draft-dflash/2/dspark/lilicorr with `--spec-draft-p-min` and probabilistic sampling, `draft-mtp` native, ngram-simple/map-k/k4v/mod shared pool; logs accepted/generated; graph capture. ik_llama adds MLA/CPU, fused GDN, tensor parallel, MTP/DFlash/DSpark, dynamic expert cache; only CPU/CUDA good, ROCm not maintained; borrow dynamic expert cache + self-spec/suffix. Strix-Halo forks (`strix-llama.cpp`, `paoai-strix-engine`): `--spec-draft-adaptive` acceptance EMA, gfx1151 HIP `GGML_HIP_LAUNCH_BLOCKING`/odd batch correctness bug, DFlash2 n=7 2.7-3.4x on Qwen3.8-27B; community issue 27117 shows DFlash/MTP acceptance collapses at -np16 on gfx1151 (median top1 .25 broken vs .92 healthy) while np4 healthy; workaround cap K=1 at high concurrency. Counter: do not trust single-slot numbers at S8; measure top1 confidence bimodality per stream.

**FlashInfer / AITER.** FlashInfer: JIT templates, paged/ragged decode+prefill, cascade shared-prefix hierarchical attention, block-sparse, POD fused mixed prefill+decode, MLA, FP4/FP8 GEMM+MoE; paper claims 29-69% ITL, 28-30% long-ctx, 13-17% GEMM (abstract only `[UNVERIFIED-EXTERNAL]` exact). HaloMesh already has fused persistent/grouped; borrow POD idea for mixed prefill+decode target (vLLM/DSpine mixed already single descriptor) and block-sparse tree mask. AITER: RDNA 3.5 gfx1151 experimental, Triton/FlyDSL/HIP norm/RoPE/quant/GEMM/attn/MoE work, most CK/ASM CDNA only; known gap non-stage1 deepgemm FP8 paged MQA rejects gfx1151 and patched Triton `fp8e4nv tl.dot` fails, use Triton fallback; claims MLA 17x/MHA prefill 14x/block-MoE 3x are CDNA vendor numbers `[UNVERIFIED-EXTERNAL]` on gfx1151. Copy: Triton/FlyDSL MoE/GEMM tuning and per-arch launch configs; test AITER grouped GEMM 512-top10 against our 33.66->40TF Flash kernel.

## 4. Master transfer matrix: speculative techniques

Cos on 3x gfx1151 means per-step/per-token effect with `step_ms(M)` and bytes; `M` = total target verify rows.

| Technique | Mechanism + source (L0) | Tier | T1 DSpine2 | T2 DFly2 | T3 Flash+MTP | T4 G+P | Cost on 3x gfx1151 / failure mode |
|---|---|---|---|---|---|---|---|
| EAGLE-3 | direct token, 3-tap fusion, TTT tree-mask unroll, 1L; P1 | 1 | add 4 taps (already aux 4) + random-anchor unroll; p1 .60->.80 | same on 3L; share target layer taps 21/32/36 | MTP1 is 1L; add 3 taps from target + TTT; draft 1L | P 1L MTP3 gets 3 taps + TTT; kill feature drift | +1 entry proj ~5-10% draft (0.3-0.8ms solo, 1-2ms S8); tree rows M+1-3; failure: 1L capacity saturates on prose, needs data scale |
| DFlash | 5L block16, KV inject target 5 taps, anchor masks, exp pos loss; P2 | 1 | DSpine block 8->16, inject 5 taps in all layers | DFly 3L block16; KV-inject last hidden + paired selection | MTP3 already 1L; block16 MTP draft as alternative | P block16 would cut 3 serial passes to 1 pass; retrain | 16 slots x 5L ~ 40-60MB/rank, 6-10ms solo; target M16 77ms; fail: no KV inject loses ~25% AL (P2 ablation) |
| DFlash2 | top16 + low-rank pair selector + 2-tap conv; P3 vendor | 1 | selector + conv on DSpine; top16 already local `kDspine2TopM=16` | selector on DFly head; conv in 3 layers | selector after MTP block logits; conv in MTP layer | P conv/selector; P is 1L MoE so conv cheap | +1.3% cycle latency, +2/16.5M params; pair score 15x15x16 ~3.8K dot-256 = <0.05ms; fail: vendor number, tokenizer/train mismatch |
| DFly2 | 3L paired target DSA layers, target KV+selection, zero cache; P4 | 1 | DSpine already shared-KV linear path; borrow paired selection | native; keep BF16 window + L32/L36 union | use as long-ctx MTP alternative: 3 paired DSA layers, no BF16 400K cache | G target has 12 DSA; P 1L MTP only | 0 draft KV; 7-13ms draft; +62-81% throughput 64K; local fine-tune mismatch 2.63 vs 3.12 AL, +13.5ms step |
| DSpine2 | dual path shared KV + GDN advance, Token Spine 16 shifts, 5L B8; P5 | 1 | baseline; add B16? paper B8; tree top16 | use Spine/Readout ideas in 3L DFly | 5L block shared-KV no cache; but Murmur2 400K state | P multi-layer not MTP; use Token Spine at 5L | 5L+tail corrections, 6ms solo; top16 free; fail: B8 max 8 tokens, no long suffix |
| DSpark | parallel block + Markov rank256 + confidence schedule; P6 | 1 | current default; keep confidence head for adaptive | DFly lacks Markov conf; add head | confidence head on MTP3 | P MTP has no conf; train head | 7.5ms solo, 3L 128e top3 (`runtime_internal.hpp:66-70`); conf tiny; fail: fixed B5 |
| Medusa | K heads same hidden, tree-attn, top-s Cartesian; P7 | 1 | top-k side heads for block positions 1..7; no extra backbone | reuse DFly 3L last hidden -> 5 heads | MTP layer output + 2 side heads | P 1L hidden + 2 heads | 5 heads = 5x24MB? DS head shard 441MB *5 too big; use 1-2 small low-rank heads (rank256) ~6MB; fail: Medusa2 joint FT touches target |
| Sequoia DP | T(n,b) over acceptance vector, no-replacement, hw optimizer; P8 | 1 | DP over top16; 64-128 node sweet spot | same, child ranks from shortlist | MTP topk1 chain; top-k tree on block | P topk tree; 512 expert top10 flat q | DP 15-31 nodes <<0.1ms CPU; +33-50% AL at p=.60, +9-14% p=.82; fail: IID positional assumption, poor when p>0.9 |
| SpecExec | SSSP top-K tree + target p cache traversal; P12 | 1 | cache per-node top16/full p for resume; 33MB/64 nodes/sample | same, query target KV; 3L cache | MTP3 cache branch; block16 MTP | P cache 16-32 nodes; full p 262k *8B =16MB/node -> cap 8 | target pass M16-32; cache 8-64MB/stream; fail: high-entropy cache miss, logits memory, stale RNG |
| MagicDec | sparse draft KV (sink+window 256/512), full-KV verify; P9 | 1 | DFly/DSpine already no cache; DSpark SWA128 | target KV sharing = better | cap MTP BF16 KV 512 window; 524MB->0.5MB/400K | cap P BF16+index 1.15KB/tok -> few MB | saves 512MB/stream at 400K T3/4; fail: distant retrieval AL falls; catch-up still needs recent KV |
| Lookahead/Jacobi | W=5 N=3 branch + ngram pool G=2; P10 | 1 | run only unfilled decode slot; pool ngram multi-token | low batch only | low batch prefill tail | low S only | extra W=5 rows -> M40->45 costs +~17ms union (3.3ms/row); fail: S8 compute/union; use pool alone |
| CLLMs | consistency loss on Jacobi trajectories; P11 | 2 target FT | train drafter TTT fixed-point instead | same | 1L MTP TTT | P 1L TTT | 0 extra inference; fail: target FT violates untouchable weights; adapter only |
| PLD/ngram | last 1-3 prompt match copy 10; P15 | 0/1 | replaces suffix hash with suffix array/DC3 | same | same + code template | first choice, zero GPU | <0.1ms CPU, 0 RDMA; fail: 4-gram hit rate low, longest suffix needs SAM |
| REST | suffix array 16->1, trie top64, BFS tree mask; P14 | 1 | static code corpus tree; 64 nodes | same | same for tool JSON | no extra weights | ~27GB Python corpus -> tenant-scoped compact token trie 256MB; fail: corpus privacy/purge, BFS tree rows |
| SAM | static+dynamic SAM, O(1) avg O(L) worst, top-k Prim tree; P13 | 1 | replace FNV postings; dynamic first | dynamic first | dynamic first | dynamic first | 2*L ints = 8B/tok -> 520KB/65k; <0.05ms; fail: static corpus stale, dynamic ring eviction |
| AST/Grammar | GaaD forced-1 spans + Verilog FRAG AST stops; P17/P18 | 1 | JSON tool/schema spans, function signature/indent | same | Mistral tool JSON/control tokens | P tool calls | out-degree-1 spans free; +3-8 AL JSON; fail: tokenizer drift/canonical token choice; need parser state |
| Spec Streaming | g extra MSA heads predict future, tree prune early exit; P16 | 1 | 3 side heads on DSpine last hidden; prune rank8 | 3 side heads on DFly | 2 heads on MTP hidden | 2 heads on P | +3 heads ~3x low-rank 512->V? shard 441MB/head too big -> rank256->5120->head once; +0.5ms; fail: MSA mask/training |
| Native MTP | sequential shared embed/head; V3 D=1 85-90% accept 1.8x; P19; Flash D3 | 1 | DSpark MTP5 native | block draft is better | M4 verify, MTP3 2.97-3.5 AL, BF16 KV | P MTP3 full head | T3 draft 14.8ms (3x4.04 head + layer); T4 22ms TP2 -> shortlist 4.1; fail: head x3 is 73% draft bytes |
| LongSpark | fixed multiscale target views, no growing draft state; P20 abs | 1 | DSpine shared target KV already; cap aux | cap window | MTP draft window 512 | P window 512 | 0 persistent draft state; fail: abstract only, no code/replication |
| Hierarchical head | centroids top32 x64 rows = 1/128 V; P23 | 1 | DSpine tail shortlist 1024->512; head once | DFly shortlist 4096->1024 | 2.953GB ->23MB per pass | 1.476GB/rank ->11.5MB per pass | saves 12.1ms T3 / 18.1ms T4 per 3 steps; fail: AL drops on out-of-cluster tokens; full target verify fixes quality |

## 5. Master transfer matrix: engines and kernels

| Engine feature | Exact mechanism + source (L0) | Tier | T1 / T2 | T3 / T4 | Cost / counter |
|---|---|---|---|---|---|
| SGLang Radix | radix tree, node split, LRU leaves, lock_ref, extra_key; `radix_cache.py` | 0 | HaloMesh prefix.cpp 128-tok pages; add lock_ref/extra_key + decode anchors | G/P page tree shared? G target cache only, P peers own draft pages | saves warm TTFT 3.1x (G6N), no extra hot-path; fail: 128-aligned cliff fixed by target-128 capture |
| SGLang zero-overhead | event_loop_overlap + FutureMap + 2 streams; scheduler.py:2594 | 0 | overlap next plan/pick/sample with target GPU; 1-step lag | overlap MTP draft_extend with Token0 emit (SGLang Mistral doc) | hides 1-5ms host/step; fail: overlap+grammar/GDP rollback needs seq fencing |
| SGLang TBO | 2 microbatch split `compute_split_seq_index`; ops overlap comm/GEMM; two_batch_overlap.py | 0 | 2 cohorts S8: hide 0.5-3ms/layer wire+MoE? hide 2-12ms/step; requires 2 graphs/slot | T3/4: overlap G verify cohort A with P/B draft B | +1 graph/copy, fixed barriers; small M loses; fail: M>64 graph shape explosion |
| SGLang spec/Mistral | EAGLE/MTP/DFlash/DFlash2; Token0 before draft_extend; BCG; FP8 DSA KV+BF16 MTP KV | 1 | mirror BCG + Token0 early for prefill tail | native config steps3 topk1 draft4; 3.16ms step@128K | T3 c1 412.9 tok/s GB300; gfx1151 29-35 base model; fail: KV precision split, BF16 draft 400K page cost |
| DeepEP | EPBuffer normal/low_latency, deferred epilogue previous_event, Engram ret per layer, no zero-SM RDMA; README | 0 | borrow per-layer Engram hook L1/L14 + deferred epilogue; skip EP/TP3 | S8 dynamic expert? no, our TP3 128/512 expert top3/10 balanced | saves exposed L14 wait; fail: ROCm only MORI low-lat, no zero-SM; GPT NVLink assumptions |
| vLLM V1 scheduler | gap ledger running-first, chunked default, async depth2, prefill threshold, recompute preempt | 0 | mixed_batch budget already; add async depth2 queue + long_prefill_threshold | same | +1 step in flight, hides 5-15ms host; fail: state rollback/RNG; Overlap SGLang note deeper queue when host>GPU |
| vLLM adaptive verify | survival-ranked global budget + startup cost fit bytes+KV; draft early exit; conf/online/suffix stats | 1 | replaces DSpine2 `.30*theta` per-stream stop with global top-slot budget | T3 MTP3 stop depth 2/3; T4 D3 stop; suffix stats | cuts M 12-20% at same AL -> 8-15% step; fail: variable query lengths, graph planning, KV cost linear only |
| vLLM dynamic K/suffix | bs->K table; GPU suffix matches 2/4 anchor 1M corpus; suffix stats | 1 | replace 3-active cap with per-stream K from EMA + survival; tenant corpus | experiment/T4 D3 + suffix chain M12-48 | S8: all8 K5 M40 -> tau avg 1.5 vs 1.4? actual gain 2x if no cap waste; fail: all streams wide spikes union; use trim |
| TRT overlap scheduler | launch n+1 before process n; retire first-token prefill early | 0 | same as vLLM depth2; prefill emit early | T3 Token0 early | 1-5%+; fail: one extra step latency on EOS |
| TRT MegaMoE | persistent dispatch+FC1+SwiGLU+FC2+combine, threshold 512 act tok/rank, 3 barriers; MoE guide | 0/1 | gfx1151 fused persistent FP8? existing FLASH W1/W3 40.55TF; use only >512 rows prefill | T3 W4A8 512e top10 at M>=64/128; T4 same | saves dispatch/combine per layer ~50-100us*36=2-4ms; fail: 3 barriers at low M, shared expert separate, CUDA/SM100 cubins not portable |
| TRT EAGLE3/SA | dynamic tree topK10/budget; SA suffix automaton composes; DFlash/PARD; draft_len_schedule | 1 | SA filter before tree; dynamic tree greedy only | T3 MTP3 + SA; T4 D3 + SA | SA beam + tree rows; fail: non-greedy dynamic tree unsupported |
| llama.cpp / ik / strix | p-min cutoff, probabilistic, ngram-mod, draft-mtp, adaptive EMA, DFlash2; issue 27117 np16 collapse | 1 | `dspine2_min_cum_prob` already p-min; add DFlash2 selector; adaptive EMA backoff exists | MTP p-min/early exit; T4 suffix first | p-min drops low-conf rows 10-20%; fail: S8 top1 conf collapse needs mask/row-map fix, cap K at high S |
| FlashInfer | JIT paged/ragged, cascade prefix, block-sparse, POD fused prefill+decode, FP4 MoE | 0 | borrow POD pass for mixed; block-sparse tree mask; cascade merge | T3 Flash MLA/DSA pattern; T4 same | POD reduces split batches; fail: ROCm FlashInfer only gfx942/950, not gfx1151; write HIP |
| AITER | Triton/FlyDSL/CK/ASM kernels, fused MoE/GEMM, gfx1151 experimental; deepgemm paged MQA gap | 0/1 | test Triton/FlyDSL grouped GEMM vs current 14-17TF prefill; RDNA wave32 | T3 W1/W2 MXFP4 top10; T4 same | no-cache HaloMesh 17.44TF grouped -> 30TF potential saves 20-25s/400K; fail: CK/ASM CDNA, paged MQA rejects gfx1151, vLLM RDNA supports int4 only |
| ik dynamic expert cache | hot/cold LRU expert cache + on-demand reload; README | 0 | extend hot-row idea to MoE? 512 experts small; use for T3/4 512 top10 | T3/4 512 experts hot set 256 (A35) | A35 assumes 256 support; saves union 512->256 on prefill/decode 1.5-2x routed; fail: real routes skewed, cache hit miss cost |

## 6. Ranked Top 5 with 10-point accountability contracts

Each contract is executable: build the smallest slice, measure 4D (cold/warm/queued TTFT, solo/aggregate/slowest/p99, prefill, greedy+sampled parity), keep only if gate passes.

### R1 TreeCache: Sequoia DP + DFlash2 selector + SpecExec resume (unfamiliar code/reasoning core)

Why: DSpine2 top16 exists; chain is capped by first-position errors. DP turns p1 .60 top-4 ranks into tau 3.29 at 8 rows vs 2.47 chain, 3.72 at 15; with TTT p .82 5.20/6.05. Cache resume makes the target verify of 15 nodes pay for the full sampled path, not one bonus, matching SpecExec's 20 tokens/pass and exact-seed property.

1. **Bar**: solo unfamiliar tau/step >=2.5x baseline (>=100 tok/s stack), S8 >=2.2x floor, AL@same M +20% at p<=.72, +10% at p>=.82.
2. **Exact math**: DP over measured top16 rank acceptance `[a1,a2,a3,a4]` from replay (`P5`/`P3` ranks); no replacement children; sampled path uses q-tree then target min(1,p/q), residual `(p-q)+`; cache node stores `(p top16 ids/probs, mass_rest, argmax, q_rank, prefix_hash, parent)`.
3. **Local seam**: `spec.cpp:846-928` DFly shortlist/top; `dspine2.cpp:225-265,1058-1110` local top16+merge; `dspine2.cpp:1347-1433` pass1/tail; `eco_spec_select` `speculation.rs:407-469` already survival-cost tree->replace greedy pick with DP; `forward.cpp` pick groups of 16.
4. **Wire/state**: tree rows in `plan.rows` with parent row index + `tree_lo/hi` mask; rollback drops unaccepted rows exactly as `forward.cpp:2576-2603`; cache invalidated on prefix/step/reject; no cross-tenant reuse (scope in `SuffixSpeculator`).
5. **Cost**: M=16 solo step 77ms + 1.3% selector/conv + 6-8ms draft -> tau 5-6, 65-80 tok/s; M=16/stream S8=128 target 301ms +12ms -> tau 6 per stream ~19/s (after S8 cap fix ~triple baseline); 64-node cache 33MB greedy/stream, 264MB S8.
6. **Falsifier**: high entropy (temp 1, top_p 1) where a2-a4 tiny; then tree adds rows with no tau -> DP must choose chain (assert root split `(n-1,)`); if DP picks chain, selector overhead only 0.6%.
7. **Telemetry**: per node `issued`, `reach`, `accept`, `rank`, `leaf`, `cache_hit`, `cache_exit`, `dp_pred_tau`, `actual_tau`, `cost_us`, `U_experts`, `M`.
8. **Gate**: 5 balanced ABBA reps, greedy ID exact vs chain, sampled KS/chi2 N>=5000 fresh seed replay, TTFT delta <=5ms, ITL p99 <= baseline+5%.
9. **Kill**: any greedy ID mismatch, sampled TV>0.005, DP uses >0.3ms CPU at S8, or S8 floor regression >2%.
10. **Slice**: DP+branch encode/decode + cache lookup + tree mask in 2 days; flag `HALOMESH_TREE_DP=1`, shadow mode logs dp_tau vs chain.

### R2 TTT multi-tap + DFlash2 conv/pair-selector retrain (acceptance engine)

Why: Once tree is in place, p1 is the whole curve: p1 .60 -> .82 changes solo tau at M8 from 3.29 to 5.20 (+58%). EAGLE3 shows multi-layer fusion + training-time test; DFlash2 shows 2-tap conv closes suffix decay and top16 pair selector adds +0.34/+0.47 AL for +1.3% cycle.

1. **Bar**: p1 +0.15 absolute on held-out unfamiliar code/reasoning; tau@M16 +30%; draft wall +<=15%; S8 AL floor +20%.
2. **Exact math**: fuse taps `[layer 8/20/32/39]` normalized BF16 -> 4x5120 concat -> linear 20480->5120 (or low-rank 4x5120->1024->5120); pair selector `score(q_prev, k_cur)=gate(h)^T (A q)(B k)/sqrt(256)` 256-d; 2-tap conv `h_t + g(h_t)*h_{t-1}` before/after attn/MLP; loss CE with exp decay + random anchor + TTT 3-5 unrolled steps.
3. **Local seam**: taps already `main_hidden` 4 aux layers `runtime_internal.hpp:73`, `forward.cpp:1828`, `dspine2.cpp:1126,1348`; DFly 3-layer window `dfly_global_kv_store/context`; loader tensors add pair head/conv weights; keep shared embed/head.
4. **Training**: replay 3-5K HaloMesh traces (code/edit/tool) + public replay; 5 epochs; freeze target; 4 random anchors; eval by conditional survival slots 1..8 + exact target verify.
5. **Cost**: EAGLE3 taps read 4 BF16 rows 40KB/slot -> project 4*20M FLOPs; on 3 rank add 0.4-0.8ms solo; selector 3.8K dot-256=0.97M FLOPs <0.05ms; conv +3% params.
6. **Falsifier**: hold out non-repo fresh code (HumanEval/LCB style); if p1 gain <0.08 there, don't ship T1 default; check per-slot survival decay (DFlash2 MATH 86% to last vs baselines -6-9pp).
7. **Telemetry**: per-slot survival depth1..15; p1, p4, p8; conv/selector on/off; anchor-layer tap entropy; draft ms; AL by domain.
8. **Gate**: greedy+sampled parity (target unchanged so acceptance exact); matched 5-run ABBA on T1/T2 and T4 P; no tokenizer/template change.
9. **Kill**: draft >+20% step, S8 AL down, or device memory +>0.5GB/rank; keep TTT recipe as warm start even if selector not shipped.
10. **Slice**: first tap-fusion on existing DSpine2 5L; selector/conv second; ship flags per component with rollback to DSpark.

### R3 SAM + grammar/AST jump-forward + suffix hybrid (edit/tool/S8 floor)

Why: exact copy gives tau 12-16 at M12-20 for near-zero draft; grammar out-degree-1 covers JSON/tool wrappers; SAM O(1) beats FNV 128 scan and finds longest suffix; this is the only lever that reaches S8 40/s at M16-24 with h>=.55 (model frontier). Current edit already 91.7; stack 190.

1. **Bar**: solo edit/tool >=150, S8 agent >=40 at M<=24/stream, unfamiliar no regression (>1.0), lookup <0.1ms CPU + 0 RDMA.
2. **Exact math**: dynamic SAM over `(user,model,tok,scope)` committed ring; static SAM tenant-local code/template corpus top-k successors Prim tree; choose dynamic if `Ldyn >= Lstatic-bias`; grammar FSM out-degree1 span -> deterministic token list; suffix point mass q=1, sampled uses target `p` with residual at first mismatch only.
3. **Local seam**: replace `SuffixSpeculator.find_continuation` `speculation.rs:131-180`; `ngram_draft` `spec.cpp:1159-1172`; grammar hook in `wire.rs`/tool parser? add schema state machine before `plan_drafts`; `dspine2_hybrid_suffix_extend` already extends suffix (line 1517) reuse.
4. **State/rollback**: `SpecScope` + `purge_epoch`; SAM clones vs incremental restore on reject; ring 65k -> nodes ~2L ~1.1MB; corpus counts per tenant; seed sampling reproducible when corpus=off.
5. **Cost**: SAM update <0.02ms/tok; grammar span parse 0.01-0.05ms; M=1+span: 12-token copy M12 target 68ms -> 150-170/s solo; S8 M16/stream 113 rows step~250ms tau 11 ->44/s; h sensitivity model: M16 needs h .55, M24 .80 if L14.
6. **Falsifier**: fresh random code/no repeats (h=0) must fall back to learned chain with <=1ms tax; adversarial tokenization (`a` vs `a `) check canonical token choices; long AST nested edits.
7. **Telemetry**: SAM match len, static/dynamic win, span source (copy/template/grammar), h by domain, q=1 vs neural split, rows saved, draft skipped.
8. **Gate**: greedy exact full compare with `cargo test` + runtime parity; sampled distribution test point mass vs envelope; tenant purge/eviction; 400 commits/10s windows.
9. **Kill**: lookup >0.1ms p99, stale corpus leak, S8 unfamiliar floor drop, grammar drift token mismatch.
10. **Slice**: SAM swap first (half day), grammar JSON/tool spans next, AST template third; flags `SUFFIX_ENGINE=sam`, `GRAMMAR_JUMP=1`.

### R4 Global survival budget + all-stream fairness + DStream/TBO overlap (S8 scheduler)

Why: current cap3 + per-stream theta stop wastes 5/8 streams; vLLM adaptive verification shows the right policy is global sort by survival*value - cost, with startup measured bytes+KV cost. SGLang TBO/DStream hides draft+wire; A29 S8 DS M48/M64 rolled/hybrid 50-89/s with p .98.

1. **Bar**: every stream >=1 draft every step (no cap3 blackout); M<=0.88*current at same AL; S8 floor +25% standalone, +30% stacked; ITL p99 no worse.
2. **Exact math**: each slot `i,pos j` survival `s=prod a_k` (DSpark conf or logistic online), value `s`, cost `(c_row + c_expert*new_experts)`; admit greedy DP top slots to budget Mmax from startup profile `t(M)=a+bM+c*ctx`; suffix stats separate; draft early exit on GPU (stop once next s*value < marginal row).
3. **Local seam**: `scheduler.rs:499-565` verify_allocated round-robin -> priority heap; `runtime_internal.hpp:653-675` draft_cap -> per-stream K from global; `dspine2_stream_min_cum_prob` `.30*theta` -> online threshold; `ffi.rs:4038-4100` mixed chunk stays; TBO split slot cohorts in `engine.cpp` step batch.
4. **Overlap**: double-buffer plan/pick; 2-stream schedule (launch N+1 plan before waiting pick N); cohort A target layer L overlaps cohort B draft layer L (private pre-state); no same stream overlap (needs committed bonus).
5. **Cost**: M192 target 362ms, trim 12% ->~330ms, draft 12ms hidden 65% ->4ms, save 2; tau per stream ~10-15/hybrid -> 30-45/s; solo saves 70% of 6.5ms=4.5ms ->+8%; S8 wire 3ms hidden.
6. **Falsifier**: S8 all unique temp=1, no suffix; guaranteed slots chosen by DP vs fixed K4; if floor not >1.15x, drop global sort keep cap raise; TBO with M<64 must be disabled (barrier cost).
7. **Telemetry**: per stream issued/admitted rows, survival, accepted, wait, exposed wire, overlap ms, draft hid ms, worst 10s count, p99 ITL.
8. **Gate**: exact greedy/sample with variable query lengths (vLLM backend requirement), cancellation/stop before pick, 16-stream stress, all 8 windows >=400/10s.
9. **Kill**: max gap>250ms, stream starvation, TBO parity drift, graph slots>8 shapes thrash.
10. **Slice**: global priority budget first in Rust/C++ (1 day), 2-stream plan/forward overlap second, TBO cohort split third.

### R5 Shortlist/hierarchical head + native MTP3/P peer-only (Track3/4)

Why: Mistral MTP draft full head is 2.953GB x3 (12.1ms T3, 18.1ms T4 TP2) = 73% of draft; 2K cluster shortlist cuts to 23MB; plus DSpark p-min/conf early exit and T4 peer-only P keeps rank0 for G. Track4 D3 shortlist M4 34.3 vs 28.4, M12 48.9; S1/S4; T3 MTP3 34.9 vs 30.6, hybrid M48 84-100 (p .999).

1. **Bar**: T3 MTP3 +18% over full-head at AL unchanged (`E[Y]` loss <2%); T4 P peer-only fits 8x409K M12 (A41 margin 0.7-3GiB); head pass <=0.2ms/rank.
2. **Exact math**: cluster router centroids4096 x64 token permutation, top32 ->2048 rows gather+BF16 matvec; full target verify unchanged; q from shortlist is normalized with missing mass cold path? For proposal q only needs sampled ids (top1/beam); fallback full head if no candidate.
3. **Local seam**: T4 P `obl_tp2_verifier` 288B q -> carry id + q(x); shortlist in P head projection; T3 MTP in Track3 runtime; add `dspark_p_min` / `dflash_selector_p_min` style cutoff (`llama_spec_doc:100,131`).
4. **Rollback**: GDP conv len6 + 40 layers state snapshot: T3 ~50MiB/stream (local portable doc `gdp_rollback`), T4 A35 65.9MB committed+tentative; keep 2 snapshots + journal 9.4MB/M rows; reject len -> replay kept prefix.
5. **Cost**: T3 head 4.04ms/pass TP3 ->0.032ms; T4 6.06ms/pass TP2 ->0.032; total draft T3 14.8->2.8, T4 22.2->4.1ms; shortlist projection itself 2048x5632 BF16=23MB read 0.1ms.
6. **Falsifier**: out-of-cluster proper nouns/code identifiers; AL drop from shortlist >5% -> widen top64 (4096 rows) or keep full first step; confidence early exit threshold `.3` no AL loss.
7. **Telemetry**: cluster hit/AL delta, per-depth survival, p_min stop depth, q mass missing, replay ms, snapshots bytes.
8. **Gate**: exact greedy target IDs; sampled q(x) retained full or shortlist normalized + residual; GDP rollback at every keep 0..M; T4 P off rank0 bytes.
9. **Kill**: AL loss >5% at B1, shortlist memory >32MB, rollback mismatch, T4 rank0 >0 P bytes.
10. **Slice**: T3 MTP head shortlist + early exit; T4 P TP2 integration A41; reuse head code for DSpine tail top1024 ->512.

## 7. Stack path and S8 40 frontier

Script stack (base): solo unfamiliar M11 (rows 11) tau 7.41, step 64.2 = 115.5 [89.5,150.0]; edit M11 tau12.14 189.6; S8 unfamiliar M6.1/stream total49 tau5.31 step170.6 =31.1 [26.1,40.9]; S8 agentic M19.4/stream total155 tau15.38 step339 =45.3 [35.3,56.5]. `[L1]`

S8 unfamiliar 40/s frontier at stack p1=.82, L14, trim .88 (`[L1]`):

| rows/str | total rows | step ms | tau needed | no-hit tree tau | hit tau | hit h needed |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 56 | 186.3 | 7.5 | 5.0 | 8.0 | 0.82 |
| 16 | 113 | 288.5 | 11.5 | 6.0 | 16.0 | **0.55** |
| 24 | 169 | 353.1 | 14.1 | 6.5 | 16.1 | 0.80 |
| 32 | 225 | 395.9 | 15.8 | 6.8 | 16.1 | 0.97 |
| 40 | 282 | 425.7 | 17.0 | 7.0 | 16.1 | impossible |

Read this as the S8 experiment plan: tune around **M=16/stream (128 rows) + h>=.55**, or raise p1 via R2+block16 to .88: at p=.88, tree N15 tau 7.91, N23 8.69; with 24 rows/stream step 353ms, tau 9.3 with h .28 ->26/s; still needs suffix or a second cache round. The 40/s everyday path is **hybrid**: 2-3 neural tree tokens + 13-18 AST/suffix spans; the 40/s unfamiliar path is **deep block 24-32 + hit h>=.55** or **two target passes per 10s?** no, average holds.

Solo 100: R2+R1 M7 (7 rows) 74.7, stack M11 115.5. The cheap path is M9-11: target 55-62ms, draft 5-6ms, tau 7-8. Keep block 16 but trim after cumulative survival; do not M24 (101ms) unless tau>=10.

## 8. Track 3 / Track 4 concrete results

Track3 full head vs 2K cluster, TP3 1 stream (`[L1]` model): G-only M1 16.7; native MTP3 M4 30.6 (E[Y]2.95, target81.8, draft14.8); +2K head 34.9 (draft2.8); MTP2+suffix M12 57.1; tree/hybrid M24 69.6; M36 78.5; M48 83.6. For 100 Flash solo: M48 + p_suffix .999 gives E[Y]~31.9 over step~304ms (~105/s), or M36 + p.995 + overlap + G causal-cone skip. Actual SGLang 4xGB300 MTP3 c1 412.9 (8K 3.60 AL) and 1M NIAH 113s on 4xGB300; our gfx1151 target floor 60ms is 17/s, so 100 needs wide hybrid, not MTP3 alone. `[L0]` P22.

Track4: full-head D3 M4 28.4 -> shortlist 34.3 (draft 22.2->4.1); D3+suffix M12 48.9; S8 M12 shortlist 15.4/TBO 15.6; M36 hybrid 23.2 (base p.985); with p.999 suffix at M48+ h high ~40+ possible; A35 D3 M12 S8 edit 13.2 mean /5.7 worst (base α.85), suffix M48 31.5 mean/22 worst; A41 shows peer-only P + one-owner G pages fits S8 M12 at 122 GiB with 0.7-3.0 GiB margins. So Track4 S8 40 is a **M36-48 hybrid + TBO + head shortlist** target, not M12. `[L1]`, A35/A41.

## 9. What to run first (2-week order)

Week 1: (a) R3 SAM swap + DFlash2 p-min on current candidate (low risk, immediate edit/S8 floor); (b) R1 DP shadow (`HALOMESH_TREE_DP=1`) over existing top16, no new weights: measure tree predicted vs chain on 12 workloads; (c) R4 global survival budget in scheduler on same trace replay, M cap 128/192; (d) T3 head shortlist isolated kernel.
Week 2: (a) R2 DSpine2 5L multi-tap TTT fine-tune on trace + public replay; (b) T4 P TP2 + head shortlist integration; (c) TBO 2-cohort overlap; (d) combine and 4D gate.

## 10. Strong counterarguments and unknowns

- **Current hardware already fast decode path:** G6N is target-only and corr=.45; A43/A29 full accounting at wide M is 1.4-1.7x slower on some shapes (M40 158ms measured vs 144 G6N) and faster on union-saturated M64+ if real routes collide. Script is relative model, not a guarantee. `[L1]`
- **Acceptance transfer risk:** DSpine2 4.37/4.42 AL is on Qwen4/GLM/DS base; local uncensored 1214 fine-tune measured DFly 2.63 vs DSpark 3.12. R2 must train/eval on local traces; R1 tree gains are much smaller if p>0.88 (+9-14% vs +33-50% p=.60).
- **S8 40 needs h or p:** script says no-hit tree at M16-24 only 6-6.8 tau, 17-18/s solo floor-class. Don't promise 40 unfamiliar from B8 chain; promise hybrid edits/tools + M16 h.55 experiment, and TTT p.88 deep block as second bet.
- **SpecExec cache:** storing full p for 64 nodes x 8 streams=264MB; q `dspine2` tail already misses top1024 candidate support (P5/N70) so sampled residual outside shortlist needs full p or exact sparse residual; cap cache nodes/shape.
- **Grammar/tokenizer drift:** GaaD paper explicitly warns tokenization differences; enforce canonical target tokenizer expansion and compare greedy IDs.
- **TBO/DStream:** wires already partially overlapped by DualPipe post; measured exposed wait needed (LH-DEC37). SGLang TBO off at small M; barrier cost.
- **Vendor claims:** DFlash2 blog, Mistral SGLang PR numbers, FlashInfer abstract, AITER CDNA speedups are not gfx1151 measurements; tag `[L0-vendor]` / `[UNVERIFIED-EXTERNAL]`.
- **Unfetched / abstract-only:** DSpark full method, AngelSpec, LongSpark, FlashInfer full paper; DSpark mechanics verified in vLLM/llama docs + local source; AngelSpec/LongSpark abstract only.

## 11. Coverage table and sources

| Sub-question | Status | Key sources | Confidence |
|---|---|---|---|
| EAGLE3/DFlash2/DFly2/DSpine2/DSpark exact mechanisms + numbers | answered | P1-P6, local dspine2/spec | high (DFlash2 vendor medium) |
| Tree DP/cache (Sequoia/SpecExec/CAST) | answered + L1 DP | P8, P12, P3, P23 adaptive | high |
| Long ctx MagicDec + LLM engines overlap/TBO/Radix/DeepEP | answered | P9, SGLang source, DeepEP, vLLM, TRT | high |
| llama.cpp/ik/FlashInfer/AITER transfer | answered | P25-P28, docs | medium on gfx1151 |
| Track 3/4 byte/head/rollback model | answered + L1 | P22/P23, A12/A35/A41 | medium, no device |
| S8 40 frontier + solo 100 | answered + L1 | model/script | model-confidence medium |
| Measured on gfx1151 after changes | open | need 4D run | unknown |

Sources (all opened 2026-12-30 UTC):

1. EAGLE-3, arXiv:2503.01840v3, HTML sections 1-4, 1141-1545. https://arxiv.org/html/2503.01840v3
2. DFlash, arXiv:2602.06036v2, HTML sections 3-4, tables. https://arxiv.org/html/2602.06036v2
3. DFlash2 vendor blog, Inco AI, 2026-08-18. https://inco.ai/blog/dflash2/ (vendor, no paper)
4. DFly2, arXiv:2611.34776v1, sections 2-4, 646-1132. https://arxiv.org/html/2611.34776v1
5. DSpine2, arXiv:2612.42290v1, sections 2-4, 5570-5680. https://arxiv.org/html/2612.42290v1
6. DSpark, arXiv:2607.05147 abstract + vLLM/llama docs. https://arxiv.org/abs/2607.05147
7. Medusa, arXiv:2401.10774v3. https://arxiv.org/html/2401.10774v3
8. Sequoia, arXiv:2402.12374v3, sections 3-4, Alg 1. https://arxiv.org/html/2402.12374v3
9. MagicDec, arXiv:2408.11049v3. https://arxiv.org/html/2408.11049v3
10. Lookahead, arXiv:2402.02057v1. https://arxiv.org/html/2402.02057v1
11. CLLMs, arXiv:2403.00835v1. https://arxiv.org/html/2403.00835v1
12. SpecExec, arXiv:2406.02532v3. https://arxiv.org/html/2406.02532v3
13. SAM, arXiv:2411.10666v3/ACL 2025. https://arxiv.org/html/2411.10666v3
14. REST, arXiv:2311.08252v2. https://arxiv.org/html/2311.08252v2
15. PLD repo + PLD+ 2412.01447. https://github.com/apoorvumang/prompt-lookup-decoding ; https://arxiv.org/html/2412.01447v1
16. Speculative Streaming 2402.11131 + EMNLP 2025. https://arxiv.org/html/2402.11131v2 ; https://aclanthology.org/2025.emnlp-main.986.pdf
17. Grammar-as-a-Drafter 2611.28349v3. https://arxiv.org/abs/2611.28349v3
18. Verilog AST 2503.14153. https://arxiv.org/abs/2503.14153
19. DeepSeek-V3 2412.19437v2, sections 2.2, 4.5.2. https://arxiv.org/html/2412.19437v2
20. LongSpark 2609.37029 abstract. https://arxiv.org/abs/2609.37029
21. AngelSpec 2607.25852 abstract. https://arxiv.org/abs/2607.25852
22. SGLang Mistral-5 cookbook, current main. https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/Mistral/Mistral-5.mdx
23. vLLM scheduler config, spec README/adaptive/dynamic/dfly/suffix/ngram/hierarchical/MTP, Mistral recipe. https://github.com/vllm-project/vllm/tree/main/docs/features/speculative_decoding ; https://github.com/vllm-project/vllm/blob/main/recipes/models/mistralai/NemoChonk-Flash-422B-A24B-Preview.yaml
24. TensorRT-LLM spec doc, overlap scheduler, MoE perf guide, MoE scheduler source. https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/speculative-decoding.md ; .../overlap-scheduler.md ; .../developer-guide/moe-perf-guide.md
25. llama.cpp speculative doc + issue 27117; ik_llama README; strix-halo forks. https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md ; https://github.com/ikawrakow/ik_llama.cpp
26. FlashInfer README/paper 2501.01005; AITER README; DeepEP README. https://github.com/flashinfer-ai/flashinfer ; https://arxiv.org/abs/2501.01005 ; https://github.com/ROCm/aiter ; https://github.com/deepseek-ai/DeepEP
27. SGLang source: scheduler.py event_loop_overlap 2594, radix_cache.py match/split/evict/lock_ref, two_batch_overlap.py compute_split_seq_index, v0.4 blog. https://github.com/sgl-project/sglang ; https://lmsys.org/blog/2024-12-04-sglang-v0-4/
28. SGLang arXiv 2312.07104 (RadixAttention/FSM abstract + mechanism). https://arxiv.org/abs/2312.07104
29. Local HaloMesh: `research128/cand-c-v7b-cross/src/{kernels/runtime/src/dspine2.cpp,spec.cpp,runtime_internal.hpp;control-plane/src/speculation.rs,scheduler.rs,ffi.rs}`, `PERF_LEDGER.md`, `THEORY.md`; `team/reviews/G6N.md`; `lab/a35-obl-gguf-proposer-residency/REPORT.md`; `lab/a41-obl-gguf-gtt110-tp2-proposer/REPORT.md`; `lab/a43-.../REPORT.md`; `lab/a29-.../REPORT.md`; `lab/a12-.../REPORT.md`; `research128/obl/TEAM.md`.

Repro:
```sh
taskset -c 10 python3 -B work/ld-dec34-specialized-engines-study/transfer_cost_model.py
```
