# LD-DEC37 | Complete Decode-Step X-Ray (`DSpine2`, `cand-c-v7b` = `cand-c-v7` + A22b)

Scope: one warm decode cycle = deferred DSpine2 draft (`resolve_drafts`) + 40-layer target verify + head + rollback + predecessor save + two `check_device_error` fences + plan broadcast. Settings match `run_3node_arm.sh`: `TIER1=1`, `PAIR_QKV=1`, `KV_UNPACK_REUSE=1`, `GPU_SPIN_SYNC=1`, `RDMA_ZEROCOPY=1`, `SUFFIX_MAX_K=512`, `MULTIRUN_FFN_GRAPHS=2`, `DSPINE2_K=8` (solo), `SPEC_MULTI_K=4`, `DSPINE2_BATCH_SAVE=1` unless noted.

One correction before the numbers: the deployed config `text_config.num_hidden_layers = 40` (`public/ds-stock-config.json`, `runtime_internal.hpp:40`) and **all 40** FFN stages run 384-expert MoE; there is no 3-dense + 58-MoE split in this checkpoint. The script reports the actual `0..2` front (Engram L1, first KV source L2, no compress L0/L1) vs `3..39`, plus a 61-layer linear projection (3 front + 58 MoE) so the requested 61-layer ledger is covered. `explode` kernel count totals below are real 40-layer counts.

Repro: `taskset -c 7 python3 -B work/ld-dec37-decode-step-xray/decode_step_census.py` (parses 32 source anchors/branches; prints the same tables).

---

## 1. What the step actually executes (source-verified)

Per layer (`target_stage`, `forward.cpp:1774-1930`):
- `hc_attn` + `hc_ffn`: 1 fused `k_hc_proj_sinkhorn` at M<=16; 3 (`k_hc_proj_rows` + `k_hc_proj_finish` + `sinkhorn`) at M>16 (`forward.cpp:1840-1850`, `runtime_ops.hip:4936-4990`).
- Attention front (`do_attention_layer`): paired `zip3_gemm_pair` + `qnorm_and_pack_window` + `wq_b` = 3 at M<=16 (`forward.cpp:950-961`); unpaired `wq_a` + q-rms + `wq_b` + `wkv` + `pack_window_fused` = 5 at M>16 (`forward.cpp:969-990`). `need_idx_q` adds 6 kernels on index sources once `(p0+rows)/cr > 512` (`forward.cpp:995-1013`). KV source compressor adds 2 (`cr=2`) or 1 (`cr=1`) (`forward.cpp:826-835`), then 7 bookkeeping kernels (`compress_step`/`decode_groups`/`idx_wk`/rms/2 rope/tables/`kv_pack_pages`).
- Attention body: solo graph = `k_attn_kv_build<true>` + `k_decode_update` (`runtime_ops.hip:5350-5366`) + 1 `hm_sparse_mla` + `unpack_fp8_rows` + `grouped_fp8` WoA + WoB = 6; M>16 multi = fused `k_multi_kv_window_m1` + `attention_prefill` + unpack + WoA + WoB = 5 (`runtime_ops.hip:5251-5260`, `attention.hip:397`).
- FFN: gate GEMM 1 + MoE body 3 (M=1 `launch_moe` route+quant/w13/w2, `linear.hip:1340-1412`) or 5 (M<=16 tier1 fused dedup: route+sched+quant, projF, shared_long, projS, reduce, `linear.hip:2389-2448`) or 6 (M>16: separate `k_moe_route` + 5 dedup kernels `forward.cpp:1505-1535`).
- Post: 1 `hm_hc_post_collapse_rmsnorm_bf16` (`forward.cpp:1921-1925`, `ops.hip:239-257`) or `hc_post` + `hc_pre_rmsnorm`.

Global: embed = `k_embed` + `k_expand_hc` + 1 AR; 2 Engram layers = dequant + 25600x2048 FP8 GEMM + AR + `engram_gate` (`forward.cpp:376-417`); head = 1 `k_head_gemv_argmax` over **all M verify rows** (`HeadRows` flags every verify row `1|2`, `runtime_ops.hip:5039`; no gather); rollback per rejecting run = `window_restore_span` + 3 `compression_step` + D2D comp-state (`forward.cpp:3125-3160`); save = batch aux fusion + 3-stage SWA (`dspine2.cpp:1342-1510`); draft = `dspine2_draft_batch` at `forward.cpp:2707` (deferred offer resolution) with `K-1` tail depths each 4 kernels + 2 AR + 2 fences + 1 agree (`dspine2.cpp:1968-2068`).

### Census table (script output)

| case | S/K/M | GPU kerns | direct (incl. replay) | graph replays | signal k | spin/sync | streamSync | eventRec | AR | phases | gathers/bcast | inline | memcpy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M1 | 1/0/1 | 842 | 308 (+72) | 72 | 86 | 89 | 0 | 83 | 85 | 89 | 1 | 3 | 13 |
| M9K8 | 1/8/9 | 1088 | 460 (+72) | 72 | 100 | 105 | 8 | 109 | 113 | 210 | 5 | 12 | 26 |
| M32K3 | 8/3/32 | 1299 | 935 (+40) | 40 | 4 | 8 | 96 | 105 | 103 | 206 | 5 | 8 | 167 |
| M40K4 | 8/4/40 | 1303 | 939 (+40) | 40 | 4 | 8 | 98 | 107 | 105 | 210 | 5 | 10 | 168 |

Notes:
- `spin/sync` counts CPU spin `sync_producer` (signal kernel + `_mm_pause` poll), `check_device_error` (2/step), readback, and worker `wait_worker_command` spin/sleep. At M>=13 (`rows*5120 > 65536`) every target stage drops from GPU spin-signal to **`hipStreamSynchronize`**: 80 target syncs + 2 Engram + 14 draft + 2 save = 98 at M40.
- `eventRec` ~83-109 `hipEventRecord(slot_consumed)` in `target_stage` post (`record_consumed`, `forward.cpp:1934`) + `acquire`/`retire_next_slot` `hipEventSynchronize` every ring wrap.
- `memcpy` 168 at M40: 112 D2D in DSpine2 `ctx_up` slot-interleave (`dspine2.cpp:1617-1636`), 56 in `hipMemcpyAsync` row meta/prefix/save/score, plus head readback.

### Kernel split by phase / layer block

| case | attn_front | attn_body | compress+index | ffn+moe | hc+norm | post | engram | embed+head | rollback | save | draft | sync_signal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M1 | 120 | 240 | 84 | 160 | 81 | 40 | 6 | 5 | 0 | 20 | 0 | 86 |
| M9K8 | 120 | 240 | 84 | 240 | 81 | 40 | 6 | 5 | 0 | 20 | 152 | 100 |
| M32K3 | 200 | 202 | 84 | 280 | 241 | 40 | 6 | 5 | 24 | 62 | 151 | 4 |
| M40K4 | 200 | 202 | 84 | 280 | 241 | 40 | 6 | 5 | 24 | 62 | 155 | 4 |

| case | L0..2 kern | L3..39 kern | L0..2 AR | L3..39 AR | 61L proj kern | 61L proj AR |
|---|---:|---:|---:|---:|---:|---:|
| M1 | 69 | 744 | 7 | 75 | 1235.3 | 124 |
| M9K8 | 74 | 817 | 7 | 75 | 1354.7 | 124 |
| M32K3 | 86 | 967 | 7 | 75 | 1601.8 | 124 |
| M40K4 | 86 | 967 | 7 | 75 | 1601.8 | 124 |

(L0..2 counts include Engram L1 and all kernels of layers 0,1,2; AR = 2/layer + 1 Engram. 61L = 3 front + 58 x per-MoE-layer profile; formula in script.)

### RDMA census: exact counts, sync mode, phases

| case | target AR | draft AR | save bs1 | save bs0 | total bs1 | total bs0 | 2-round phases tgt+draft | gathers | inline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M1 | 83 | 0 | 2 | 2 | 85 | 85 | 85 + 0 | 1 | 3 |
| M9K8 | 83 | 28 | 2 | 2 | 113 | 113 | 166 + 40 | 5 | 12 |
| M32K3 | 83 | 18 | 2 | 16 | 103 | 117 | 166 + 36 | 5 | 8 |
| M40K4 | 83 | 20 | 2 | 16 | 105 | 119 | 166 + 40 | 5 | 10 |

- Target 83 = 1 embed + 40 attn + 40 FFN + 2 Engram (`forward.cpp:2007,1429,1563,407`).
- Draft AR = 14 fixed (Core-8192 hit skips embed; 15 on anchor miss) + 2*(K-1) tail (`dspine2.cpp:1968`). K8: 28 (29 miss); K4: 20 (21); K3: 18 (19).
- Save bs1 = 2 AR per chunk (aux_up + SWA) vs bs0 2*S = 16 at S8. With bs0 + anchor miss + K4: 83+21+16 = **120 AR**, 3 gathers + 1 broadcast + 10 inline = **134 collective hops/step**.
- Two-round switch is `payload_bytes > 43008B` (`halomesh_transport.h:61`). Every M>=3 payload is 2-phase: M9 target 166 phases, plus 40 draft phases. M1 is 85 one-round.
- Inline = head picks `ceil(M/16)` + draft `K` slot/depth agrees + 1 hybrid agree + 2 control (`exchange_cmd` + broadcast).

---

## 2. Missing-ms attribution (real ZIP3-U2 floor vs Wave 3/4/6/7 p95)

Floor = fixed ZIP3 trunk 16.4 ms + routed `U(M)*5.99085 MB*40 / 243.6 GB/s` + draft GPU (5.0/10.2/11.1/11.3) + A39 proxy wire( target+draft+save ). Observed = p95 inter-token step; Wave 7 bs1 M40 p95 is 321.6 ms, Wave 3 D8 p95 ~350 ms (used).

| case | floor | tgt GPU | draft | wire | obs | missing | MoE util | nonMoE/small | draft | launch | sync | save/rb | wire/skew | host | resid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M1 | 23.4 | 22.3 | 0.0 | 1.1 | 29.5* | 6.1 | 1.3 | 1.8 | 0 | 1.7 | 0.6 | 0.1 | 0.1 | 0.7 | -0.3 |
| M9K8 | 80.9 | 66.3 | 10.2 | 4.4 | 105.4 | 24.4 | 8.1 | 5.0 | 4.5 | 2.4 | 0.9 | 0.3 | 1.5 | 1.0 | 0.6 |
| M32K3 | 189.4 | 165.9 | 11.1 | 12.4 | 329.2 | 139.8 | 47.2 | 20.0 | 5.0 | 4.8 | 2.1 | 0.7 | 5.0 | 1.8 | 53.2 |
| M40K4 | 218.7 | 192.9 | 11.3 | 14.4 | 350.0 | 131.3 | 62.0 | 26.0 | 6.0 | 4.8 | 2.1 | 0.7 | 6.0 | 2.0 | 21.7 |

`*M1` inferred (band 25.3-30); `M32` residual is p95-vs-median arrival/queue tail plus bs0; `M40` with Wave 7 bs1 p95 321.6 gives missing 102.9 and residual -6.4. Real takeaway: **MoE utilization + non-MoE small/eager kernel pressure eats 55-88 ms at M40**, launch/sync/host only ~10 ms, exposed wire/skew ~6 ms. That is why single-kernel micro-wins look small end-to-end.

### Every hidden tax, ranked by exposure

1. **MoE `dedup_u2` stalls at 74-86% of byte wall** (`forward.cpp:1505-1535`, `linear.hip:2389-2456`). P ledger microbench 0.2406/1.0022/2.6877/4.805 ms at M1/6/16/32 vs ideal 0.196/0.899/2.151/3.787 incl shared = 78-82% (P ledger says 81.5/93.2/89.7% on its own byte basis). At M40 IID U=179.47 -> ideal 176.5 ms, realistic 5.6-6.0 ms/layer = 224-240 ms (+48-64 ms). Root causes: 5-7 launches/layer with a separate gate + `k_moe_route` for M>16 (`forward.cpp:1507-1520`), quant + schedule + shared_long + two separate `dedup_project` grids + `dedup_reduce`, and 240-job grid with inactive blocks (`linear.hip:2421`, U~179).
2. **Non-MoE eager/small-kernel pressure (20-26 ms M32/40)**: 200 attn-front + 202 attn-body + 84 index/compress + 241 HC/norm + 40 post + 6 Engram + 62 save + 24 rollback = ~860 small kernels/layer set; attention at M>16 is all eager (`forward.cpp:1869-1870`), MLA is a single prefill kernel (`attention.hip:397`), HC is 3 kernels/layer, `save` is 62 kernels (`dspine2.cpp:1342-1510`), 112 D2D copies in draft `ctx_up` (`dspine2.cpp:1617-1636`), and 24 rollback kernels at ~6 rejecting runs.
3. **Serialized stage barriers**: every target stage is `reduction.begin -> kernels -> finish(direct)` = `sync_producer` + blocking `run(e,slot)` (`collectives.cpp:457-466`). GPU queue is **drained** before each of 83 ARs (104 with draft): at M>=13 that is 98 `hipStreamSynchronize` + 107 `hipEventRecord` + acquire/retire; at M<=9 it is 89-105 spin flags + 86-100 `k_signal_seq` kernels. `check_device_error` adds 2 more spin barriers (`forward.cpp:2922,2973`).
4. **A22/A22b graph blind spot**: `graph_eligible` requires `runs.size()==1` (`forward.cpp:1581-1586`), so S=8 captures **only 40 FFN replays** (`stage_mr_ffn`, `forward.cpp:1866`); attention/index/compress/Engram/head/save/draft stay 900+ direct launches. Solo `long_graph` captures 40 FFN + 32 non-index attn; the 8 index-source layers and `stage_shape=-1` on index sources (`forward.cpp:1864-1865`), Engram before spans (`forward.cpp:1780`), head (`forward.cpp:2977`), save, draft (`forward.cpp:2707`) are outside graphs. `MrFfnKey` includes `slot_` + `tx_` (`multirun_ffn_graph.hpp:210-230`), so warm hit rate depends on ring-slot rotation; Wave 8 mode1 telemetry showed `hits=0` because eligibility failed before replay, not because graphs did nothing.
5. **Rank-0 rxe vs rank-1/2 irdma**: rank0 `rxe0/rxe1` Soft-RoCE (CPU CQ/softirq) + gateway HTTP/SSE/suffix; rank1/2 `irdma0/1`. Workers block in `wait_worker_command` (`rdma_fabric.cpp:992`): spin 50 us then `clock_nanosleep` 100 us steps, so every step-boundary wake can add 0-100 us skew; two-round AR has 2 RTT + rank0 CPU reduce + peer waits (`rdma_fabric.cpp:3854-4235`). M40 HW8 vs RXE delta is ~9.1 ms wire + rank0 CPU contention (~2-4 ms).
6. **Host inter-step**: `run_decode_batch` (`ffi.rs:3858-3950`) does per-slot `seed_drafts_for` (suffix mutex + history probe, `ffi.rs:3384`) + `batch.reset` 13.5 KB + C ABI + `step_plan_build` + `step_plan_broadcast` (inline cmd + broadcast) + C++ `TokenSink::emit` callback per emitted token + Rust `apply_track`/`commit_slot_emitted` (suffix mutex + `sink.flush` wake). Tool Armor is **not** per step: it runs once at `finalize()` when tool calls exist (`http.rs:1896-1910`, ~68 ms CPU for a guard decision). SSE/detok runs on tokio task and coalesces wakes (`TokenRing::wake_step`, `ffi.rs:786-800`), so the steady worker path is ~1-2 ms/step, plus wake jitter on p95.
7. **Draft tail loop**: each depth j=1..K-1 is serial: `tail_step_act` -> `tail_down` + blocking AR -> `rms_align` -> score + F32 AR+runtime host select -> agree inline (`dspine2.cpp:1968-2068`); K8 = 7 depths = 28 kernels + 14 AR + 14 fences + 8 agrees. `tail_gu_h` is already overlapped with Pass-1 CPU merge (`dspine2.cpp:1765-1785`), good; host radix merge + select is cheap (~0.1 ms/depth) but the 2 AR per depth keep GPU idle.
8. **Save/rollback**: bs1 collapsed 16 AR -> 2 AR (~0.8 ms saved vs Wave 6) but still 62 kernels at S8 because noncontiguous slices loop per run for aux_norm/rms/add/scatter (`dspine2.cpp:1363-1374,1450-1475`). Rollback ~24 kernels + 6 D2D at typical rejection.

---

## 3. Where overlap actually exists (not wishful)

- **Micro-batch A/B on two streams**: split runs 0-3 / 4-7 (S8) or rows (solo) into two slots; stage l: launch A on stream0, post A AR on worker (nonblocking `hm_rdma_engine_allreduce_signal`), launch B on stream1 while NIC moves A, wait A before A l+1, post B AR while A l+1 computes. GPU compute is serialized by SM contention but RDMA is hidden behind the other half's compute. Existing `Engine::lane_b`, `SplitStart/Done` events and `PipeState` (`forward.cpp:1960-1990`, `collectives.cpp:260-375`) prove two-stream plumbing already exists for prefill; extend to decode with `OutputReduction` nonblocking finish + `k_wait_flag` before consumer. Parity: per-row weights/outputs unchanged; only row-group GEMM shape changes, so gate on greedy+sampled fixed-M parity.
- **Overlap independent per-layer work inside stage**: QKV pair + compressor (`cr=2` wkv/wgate) + idx_wq_b are independent reads of x_norm (different weights) -> issue on 2nd stream, join at qnorm/attention; Shared expert W13 can start right after gate/route and overlap routed W13 (same stream launch order currently serializes `dedup_shared_long` after projF; for `split` path shared is already in same grid via `dedup_shared_long`, for M>16 `native` path shared overlaps by grid y).
- **DSpine2 tail**: hoist GEMM already overlaps pass1 merge; next tail `tail_step_act + tail_down` depends on previous agree; can overlap `candidate gather_head_rows`/compact upload for depth j+1 with current AR? IDs depend on current selection, no. Only cross-stream A/B helps.
- **Persistent megakernel mini-chains**: (a) HC-proj+sinkhorn + pre-norm + QKV pair + qnorm_pack + wq_b (22 WGP grid barrier); (b) gate GEMM + route + schedule + quant; (c) shared W2 + dedup_reduce + HC post + next rmsnorm; (d) DSpine2 3 stages + 2 spine hops; (e) Engram dequant+gate with next attention prep. Concrete gfx1151: 20 WGP / 40 CU, wave32, 256 VGPR max; max per-phase live regs ~94 VGPR (MLA scores) / 51 VGPR (MoE), LDS 32-48 KB -> 1-2 CTA/WGP, 20-40 CTA cooperative grid; 80 global barriers ~0.15-0.3 ms total; saves per-layer 5-10 launch slots + 0.5-1 MB L2/MALL round trips.

---

## 4. Top 5 End-to-End Step-Latency Cut Blueprint

Savings are ms/step vs census baseline, overlap-guarded (do not naively sum if #1+#3 share launch slots). Labels: `L1` pure software same-contract; `L2` runtime/OS/hardware unlock needing owner approval.

### #1 L1 | MoE U2 fast-path unification + fused route/sched/quant/reduce (biggest M>=9)
Targets: `forward.cpp:1505-1535`, `forward.cpp:1465-1500`, `linear.hip:2371-2457`, `linear.hip:1950-2230`, `linear.hip:2389-2448`.
Change: for M>16 call `hm_topk6_dedup_schedule_u2(..., force_fused=true)` (kills separate `k_moe_route` + route-to-sched round trip); fold `dedup_reduce` into `dedup_project<First=false,Shared=true>` epilogue (write FP32 partial straight to `slot.tx` for FFN AR, no `dedup_reduce` launch/read); make W13 grid exact `U` cap? Keep `min(m*topk,experts)` but split shared into same grid y; load x once into LDS group cache; prefetch next K-group (already for M=1 branch); widen `DecodeSchedule<64>` to `<96>` for M65-72 and route M=1 through dedup `<1>` (M1 persistent 3 launches stays) with 2-row x LDS.
Parity gate: same FMA order in `dedup_rows/shared_dot`, `round_bf16` unchanged, exact route tie by lower id; test M=1,6,9,16,24,32,40,64,65,72.
Save est: **M1 1.2 | M9 9.5 | M32 44.0 | M40 58.0**.
10-point accountability: [1] greedy 512 tok x20 prompts token-identical; [2] sampled temp .6 top_p .95 seed42 TVD<=1e-4 & exact rejection policy; [3] per-kernel cold M table matches holdout refs; [4] 5+ ABBA runs per M in {1,9,32,40}, median+95% CI; [5] telemetry per-layer U, list hist, kernel ms, bytes; [6] no shape fallback silent: log MissClass; [7] rollback to `hm_moe_decode_dedup_u2` on error; [8] 3 ranks identical U/M; [9] free memory + executable count unchanged; [10] kill if M40 <30 ms or any shape >1% slower gate fail.

### #2 L1 | Nonblocking doorbell AR + 2-lane micro-batch A/B pipeline (kills 80-100 GPU-idle AR stalls)
Targets: `collectives.cpp:448-467` (direct finish), `collectives.cpp:260-375` (`post_transfer`/PipeSignals), `forward.cpp:1871-1917`, `forward.cpp:1960-1990` (`dual_prefill` pattern), `dspine2.cpp:1968-2068`.
Change: add `OutputReduction::finish_async` path for stage direct: GPU queues `k_signal_seq(produced)` (no CPU spin), worker thread posts `hm_rdma_allreduce_signal` writing `slot.result` and sets `done`; consumer waits via `k_wait_flag(done)` in next graph/kernel (no `hipStreamSynchronize`, no host spin). Then split S=8 runs / solo rows into A/B slots (16 rows each) on lane A/B: while A's AR runs on NIC, B layer l computes; alternate. DSpine2 tail loop K-1 depths: post down AR and immediately enqueue next-slot? no dependency chain, so overlap tail depth with itself impossible; instead issue depth j down AR while computing depth j candidate score after `tail_rms_align` requires down result, so only `tail_step_act`/`hoist` overlap. Wire hidden ~half target wire + rank0 jitter; removes 80 streamSync / 100 spin signal kernels.
Parity: per-slot result buffer keyed into graph (same `tx`/`result` as MrFfnKey), row split keeps per-row MMA K reduction order identical; verify M32/40 output bit-equal per stream to unsplit reference at fixed positions.
Save est: **M1 1.1 | M9 4.5 | M32 11.5 | M40 15.5**.
10-point: [1] fixed-plan greedy parity both split A/B and single; [2] sampled residual exact min(1,p/q) with per-row RNG unchanged; [3] ring-slot result safety: no overwrite before `consumed` event; [4] ABBA 10 runs latency+ITL p99; [5] counters spin_sync=0, wait_flag cycles, AR overlap %; [6] fatal on stale flag (kPickError path) fail-closed; [7] feature flag `DECODE_LANE_AB=0/1`; [8] all 3 ranks same partition; [9] +1 extra fabric slot pinned/proof ring depth; [10] kill if wire overlap <30% or p99 regresses >1%.

### #3 L1 | Persistent layer megakernel for HC->QKV->attn-prep and gate->route->shared->reduce->post->norm
Targets: `runtime_ops.hip:4936-4995` (HC), `forward.cpp:1836-1858` (front), `forward.cpp:108-114` + `ops.hip:239-257` (post norm), `runtime_ops.hip:5379` (route), `linear.hip:2389-2448` (dedup), `runtime_ops.hip:5257` (multi KV).
Change: one `k_layer_attn` cooperative kernel (grid 20-40 CTA, 256 thr, global atomic barrier in mapped GTT) phases: HC+sinkhorn -> pre-norm -> paired/unpaired QKV -> qnorm_pack -> wq_b -> rope_heads/index/compress? keep index out or separate phase; and one `k_layer_ffn` phases gate->route->sched+quant->W13->W2 shared/routed->reduce->HC post+rmsnorm(next). Keep `dedup` device helpers in same TU with `__noinline__` to cap regs; scratch stays LDS/workspace; graph replay becomes **40 tiny launches** or one 40-layer loop. DSpine2: fuse prepare+entry+3 stages+2 spine hops into one cooperative loop (keep tail patches external). Eliminate ~860 small launches and per-layer x_norm/logit/partial DRAM round trips.
Parity: preserve phase barrier + sum order from existing kernels verbatim; cooperative grid uses `hm::sync_lds` within phase and device global barrier between phases with `__threadfence`; exact same inputs.
Save est: **M1 1.5 | M9 4.5 | M32 11.0 | M40 14.0** (launch 4.8 + small util ~6 + L2 traffic 2-3; DSpine2 ~1).
10-point: [1] per-layer logits vs 40-layer ref max|d|<=1e-5 bf16; [2] greedy 512 parity; [3] no spills/scratch, wave32, 0 FP64 audit_isa pass; [4] occupancy/reg measured, p95 step; [5] phase timing counters inside kernel (globaltimer per phase); [6] barrier deadlock timeout fail-closed; [7] fallback flag persistent=0 to current path; [8] 3 rank symmetric grid; [9] workspace/LDS cap assert <=128KB; [10] kill if kernel <10% faster or any phase regs spill.

### #4 L1 | Full-layer / full-step graph + MRU key (attention+index+Engram+head+draft skeleton)
Targets: `forward.cpp:1864-1913` (stage graph), `forward.cpp:1581-1595` (`graph_eligible`), `multirun_ffn_graph.hpp:208-240` (key), `forward.cpp:2043-2045` (long_graph), `forward.cpp:2707` draft call, `forward.cpp:2977` head.
Change: lift `runs.size()==1` gate: include full attention stage in per-(slot,layer,rowkey) graph when `multi` (capture `window_build_temp`/`kv_build_multi`/index/compress too; index n varies at 1K threshold -> include bucket in key like decode_shape; Engram is outside spans because NVMe gate runs before/after, keep eager or graph dequant+gemm+gate+AR-as-flag+wait_flag with doorbell from #2). Key graph on `(slot, layer, shape/ctx_bucket, tx, result)`; head + 3 draft backbone layers can be 1 graph with saved idx select outside. This removes ~900 direct launches at M40 -> 40-80 replays; solo short already 80.
Parity: graph captures exact same nodes; context bucket splits at 512/1024/16K; verify hash of capture key includes `normalized`,`buffer_b`,`tier1`,`u2`,`mapped`,`verify`.
Save est: **M1 0.3 | M9 1.2 | M32 4.0 | M40 5.0**.
10-point: [1] capture/replay parity vs eager; [2] warm-hit telemetry hits/captures/miss reasons per shape; [3] executable memory cap & LRU eviction; [4] cold capture step not counted in median; [5] replay failure falls back x1 and disables; [6] graph key includes ctx bucket; [7] rollback/predecessor writes outside graph safe; [8] all ranks same graph epoch; [9] no descriptor pointer mutation after capture; [10] kill if warm hit <90% or capture memory >64MB/rank.

### #5 L2 | Rank-0 irdma hardware + kill 100us worker sleep + CPU isolation (plus L1 Engram embed gather)
Targets: `run_3node_arm.sh` RDMA_DEV0/1 rxe->irdma/VF (owner approval), `rdma_fabric.cpp:989-1031` (wait_worker_command), `run_3node_arm.sh` affinity/`rdma_pin_current_thread`, `forward.cpp:376-417` Engram embed allgather (port B flag).
Change: rank0 switch to hardware irdma (or SR-IOV VF) same as rank1/2; replace 50us spin + 100us sleep with eventfd/futex doorbell or spin 2ms on decode-active; pin gateway worker+rxe/irdma CQ cores away from SSE/tokio; Engram `[8,2048]` embed gather (allgather rows) replaces 25600-wide AR: wire saves 1.19 ms M40, 0.3 ms M9.
Parity: byte-identical wire modes; Engram gather exact column split; test fail-closed if device missing.
Save est: **M1 0.3 | M9 1.8 | M32 5.0 | M40 7.5** (rxe wire/skew 4-6 + sleep .05 + engram 1.2; M1 one-round .1 + sleep .05).
10-point: [1] wire byte-for-byte vs rxe arm on fixed plan; [2] greedy+sampled parity all shapes; [3] `ar_bench` p50/p99 120KB/320KB/1.6MB same-link; [4] ABBA rank0 irdma vs rxe 10 runs; [5] rank skew telemetry (first/last completion per rank); [6] fallback rule: fail if irdma init fails, never silently TCP/rxe; [7] power/thermal/clock logged; [8] no CPU contention: worker p99 while SSE active; [9] Engram exactness 2 layers; [10] kill if M40 gain <4 ms or any p99 regression.

Expected stack at M40: 350 -> ~235-250 ms (~1.4x step, yield 3.07 kept), at M32 ~329 -> ~255, M9 ~105 -> ~82, M1 ~29.5 -> ~25.5. Still 1.5-2x above 195/65.7 pure byte floor at S8 because ~25% MoE util gap + non-MoE small kernels remain, which is why #1+#3 must land together.

---

## 5. Exact source anchors used by script

`decode_step_census.py` asserts 32 anchors incl:
`runtime_internal.hpp` kLayers/kHidden/kExperts/kTopK/kDspine2Block; `forward.cpp:933` graph flag, `:1115` window skip, `:1581-1595` graph_eligible, `:1780` engram outside spans, `:1864-1919` A22b FFN-only graph + reduction finish, `:2707` resolve draft, `:2977` head, `:3248` batch save, `:2922/2973` check_device_error; `collectives.cpp:124-146` spin vs hipStreamSynchronize, `:448-467` direct async vs blocking; `linear.hip:1340-1412` M1 persistent, `:2389-2448` fused dedup, `:2451` m>=9 branch; `attention.hip:392-405` gather/MLA kernel switch; `dspine2.cpp:1532,1765,1968,1997` entry/tail/score; `rdma_fabric.cpp:989-1031` 50/100us worker wait, `:3854-4235` one/two-round; `multirun_ffn_graph.hpp:14-25` rowkeyed table; `ffi.rs:1793,2677,3363,3384,3858` callback/step/commit/seed/decode loop; `halomesh_transport.h:61` 43,008B threshold.
