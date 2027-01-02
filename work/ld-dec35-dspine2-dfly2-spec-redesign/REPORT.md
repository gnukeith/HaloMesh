# LD-DEC35: Deep Audit and Lossless Redesign of DSpine2 (Track 1) and DFly2 (Track 2)

Pinned sources read line by line:
- `T1 = cand-c-v7b-cross/src/kernels/runtime/src`: `dspine2.cpp`, `spec.cpp`, `forward.cpp`, `engine.cpp`, `runtime_internal.hpp`, `collectives.cpp`, `runtime_ops.hip`, `dspine2_save_batch.hpp`.
- `T2 = spellbreak-c-v2-cross/src/kernels/runtime/src`: `spec.cpp`, `forward.cpp`, `engine.cpp`, `runtime_internal.hpp`, `runtime_ops.hip`, `loader.cpp`, `workspace.cpp`.

Evidence labels:
- `[L1]`: host-verified in this kit (code read + `spec_ablation_sim.py`, 20 unit tests, `taskset -c 11`). Simulator cost model is calibrated to b8 shape: solo DSpine2 9-row step ~90 ms, S=8 DFly2 prose -14.4% greedy / -14.9% sampled (measured -14.2%).
- `[L2]`: GPU/device cross-build and A/B not run here. Measured device tok/ms remains the only promotion gate.

---

## 0. Ceiling arithmetic first (what actually costs wall time)

Per rank, per draft step, the dominant serial terms:

| Term | Exact geometry from source | Floor / arithmetic | Anchor |
|---|---|---|---|
| DSpine2 pass1 LM head (full local shard) | rows `8*S`, local head `~43104`, `kHidden=5120`, BF16 | weights `43104*5120*2 = 441 MB`; at measured 243.6 GB/s = `1.81 ms`; S=8 FLOPs `64*43104*5120*2 = 28.2 GFLOP` | `T1/dspine2.cpp:1750-1754`, `T1/runtime_internal.hpp:76-77,133-135` |
| DSpine2 shortlist head over 4096 global ids (~1366/rank) | `1366*5120*2 = 14 MB` | `0.06 ms` weight read; saves `~1.75 ms/step` | `T1/runtime_ops.hip:4491-4555` compact scorer |
| DSpine2 pass1 D2H + 3-rank allgather | `rows*1024*12 B` per rank | S1 `98 KB`, S8 `786 KB/rank`, 3-rank wire `2.36 MB`; plus host topk merge `3*rows*1024` keys | `T1/dspine2.cpp:1756-1791`, `T1/runtime_internal.hpp:88-98` |
| DSpine2 2 spine hops | each: D2H top16 + host sync + allgather + host merge + H2D | 2 hard GPU stalls per draft step, `3*8*S*16` keys merge | `T1/dspine2.cpp:170-319,33-67,233-261` |
| DSpine2 tail depth | per active depth: 1 allreduce + score reduce/host + 1 inline agreement | 7 depths solo = 7 syncs + 14 RDMA in tail alone | `T1/dspine2.cpp:1968-2078`, `T1/collectives.cpp:503-530` |
| DFly2 backbone | 3 layers x `6*S` rows (anchor + 5 noise) + 1.8ms shortlist head | `S=8 -> 48 rows`; shortlist reads 441 MB once | `T2/spec.cpp:743-792`, `T2/runtime_ops.hip:3259-3267` |
| DFly2 correction depth | per depth `j=1..K`: project width `12096` + 640-key attn + head + 2 allreduces (j>=2) + sync/pick | `K=2 -> 2 serial depths`, sampled adds full head 441 MB + host dist per depth | `T2/spec.cpp:796-937`, `T2/runtime_ops.hip:3429-3588` |
| Target verify rows | `sum(1+K_i+branches)` rows through 40 layers | S=8 K=2 = 24 rows = 3x baseline 8 | `T1/engine.cpp:1762-1795`, `T2/engine.cpp:1770-1792` |

---

## 1. Track 1 DSpine2 audit: why unfamiliar code and S=8 hit a ceiling

### 1.1 Static/EMA K and the S=8 cap chain
- Solo: `draft_cap` returns `kSpecMaxDrafts=512` when `active<=1`, then `plan_drafts` clamps to `e.dspine2_k=8` (`T1/runtime_internal.hpp:653-655,1509`; `T1/spec.cpp:1179-1182`). No online K_i: always up to 8 unless pass1 threshold stops it.
- S>1 adaptive: `if active>max_active return 0` (`T1/runtime_internal.hpp:661`), default `max_active=3, multi_k=2` (`T1/runtime_internal.hpp:1512`). Setting `SPEC_MAX_ACTIVE=8` gives `limit=min(8,multi_k=2)=2`; `ema_accept` init 3.0 makes `draft_cap` return 2 (`...:622,671-673`). So S=8 prose gets K<=2, never 3..8, and 3 rejections collapse to 1 probe every 4 steps (`...:626-667`). `ema_accept` is aggregate emitted-token EMA, has no per-depth hazard, and one accepted probe pops back to 2.
- Deferred offer recomputes `count` in `batch_draft_counts` (`T1/engine.cpp:1594-1632`) and `resolve_drafts` (`T1/spec.cpp:1273-1353`); `DraftQuota` weight is `ema_accept` or suffix length only (`T1/runtime_internal.hpp:711-718`, `T1/spec.cpp:1096-1117`), so row allocation cannot separate depth-1 vs depth-6 value.

### 1.2 `HALOMESH_SPEC_MIN_CUM_PROB` is not a knob; Dinkelbach scaling shortens K at S=8
- Actual env is `HALOMESH_DSPINE2_MIN_CUM_PROB` (`T1/engine.cpp:1107-1115`), default `0.30f` (`T1/runtime_internal.hpp:1510`). `HALOMESH_SPEC_MIN_CUM_PROB` does not exist in either tree.
- `dspine2_stream_min_cum_prob` multiplies base by `max_s theta(s)/theta(1)` (`T1/dspine2.cpp:441-467`). At active=8 ratio = `1.6027`, so threshold = `0.4808` [L1 test]. Threshold is applied both sampled (`dspine2_pass1_prefix_lengths`, `T1/dspine2.cpp:382-424`, call `1800-1820`) and greedy (`dspine2_update_greedy_active`, `426-439`, `1863-1865`, `2049-2056`).
- Effect on prose: `p=[.55,.42,.33]` gives `cum .231 <.4808`, so K=2 max; low-jitter step with `p1=.4` stops at K=1 (`current_prefix_k`). It is a cumulative "all prefix correct" barrier, not marginal expected-value per row, and it ignores that S=8 already amortizes 40-layer weights over 24+ rows. Greedy's `out_prob` is `1/sum exp(score-best)` over the top-1024 candidate pool (`T1/dspine2.cpp:341-348`), then multiplied stepwise (`426-439`), so top1 estimate is candidate-pool softmax, not calibrated hazard.

### 1.3 Hybrid suffix cap silently dies at S=8
- `kDspine2HybridMaxRows=16`, drafts `15` (`T1/runtime_internal.hpp:86-87`). `dspine2_hybrid_suffix_extend` uses `local_room = 16 - cur_rows` (`T1/dspine2.cpp:482-485`), and `finish_hybrid` sets `hybrid_room = 16 - (hybrid_used+cur_rows+hybrid_reserved)` (`T1/dspine2.cpp:1884-1914`).
- At S=8 with any neural draft (`pending_draft_count>=1`), `cur_rows=8*(1+K)>=16`, so `hybrid_room=0`. Zero suffix extension for S=8 whenever DSpine2 drafts. Even at S=1 with K=8, only 7 extension drafts fit (15 total drafts). At `eff_max_count<=1` it returns early to `finish_hybrid` (`T1/dspine2.cpp:1916`), so short neural stops can extend to 15 rows only.
- `dspine2_hybrid_suffix_extend` also always does an inline RDMA exchange when `fabric.connected` even when every `k_ext=0` (`T1/dspine2.cpp:547-570`), once per greedy/sampled subgroup (`T1/spec.cpp:1435-1468`).

### 1.4 Suffix/ngram is a 4-gram 64-probe linked list, not SAM/tree
- `TokenHistory` stores rolling 4-token poly hash and bucket chain `previous[]` (`T1/runtime_internal.hpp:465-488`, `T1/spec.cpp:944-974`).
- `ngram_draft`: fixed 64 collision probes, compares max 12 tokens, min match `suffix_min=4`, caps 24/48/512 by best length (`T1/spec.cpp:976-998`). Misses every 1..3 token identifier/continuation match that dominates unfamiliar code and tool payloads.
- `ngram_draft_extended`: only probes 4-gram keys at mid-block depths, requires `n>=4` overlap, max 12 (`T1/spec.cpp:1000-1075`). `plan_drafts` only takes whole-suffix when `n>=6 || (n>=4 && ema_accept<n)` (`T1/spec.cpp:1159-1178`), so short exact 4-5 matches often lose to neural even when copy hazard is ~0.95.
- No prompt/repo token prefix tree exists; history is per-seq only, cap 65536 (`T1/runtime_internal.hpp:466`).

### 1.5 Linear chain only; tree mask is plumbed but dead
- Rows per slot are a single contiguous chain `spec_drafts` (`T1/runtime_internal.hpp:841-863`, `T1/engine.cpp:1762-1795`), `HeadRows.offset` assumes one block per slot (`T1/runtime_internal.hpp:867-891`), `valid_rows` is prefix length (`T1/runtime_internal.hpp:1566-1571`).
- `StepPlan.tree_lo/tree_hi` are serialized/broadcast (`T1/engine.cpp:1419-1420,1516-1517,1643-1644`) but never consumed: all `hm_attention.tree = nullptr; tree_start=0` (`T1/forward.cpp:1292-1299,1339-1346,1381-1388`). No branch rows, no branch rollback, no tree commit.
- `dspine2_pass1` merges top1024 with no margin/branch value; only `max_p` cum product (`T1/dspine2.cpp:397-422`).

### 1.6 Draft wall-time, host syncs, RDMA round trips, rollback
Counts per DSpine2 draft batch (bs active streams, max depth D):
- Entry: 1 allreduce for `eh_proj+ctx_down` (`T1/dspine2.cpp:1583-1598`), 1 allreduce for 7 `ctx_up` (`1604-1641`), bs>1 per-slot D2D copies in ctx_up (`1620-1636`) and spine compaction (`186-195`).
- 2 spine hops: each wake = D2H + `sync_producer` + `allgather_equal_bytes` + host top16 merge + H2D (`T1/dspine2.cpp:33-67,170-319`). 2 syncs + 2 RDMA.
- Pass1: D2H 8B*rows*1024 + sync (`1758-1763`); allgather + host merge (`1790-1791`). 1 sync + 1 RDMA. Tail hoist GU_h overlaps this (`1765-1785`), good already.
- Slot0: host select + inline agreement (`1843-1882`). Tiering agreement sampled (`1806-1819`). 1..2 RDMA.
- Each tail depth `j=1..D-1` live: down_proj allreduce + score `F32HostReduction.finish` (sync + mapped RDMA reduction, `T1/collectives.cpp:503-530`, call `1997-2025`) + host `dspine2_select_token` (`323-380`, builds up to 1024 exp distribution + sample) + inline agreement (`2060-2065`). 1 sync + 2 RDMA per depth.
- `finish_hybrid` always 1 inline RDMA (`547-570`). Total solo D=8: 2 spine +1 pass1 +7 tail +1 hybrid + slot0/tier = 10-11 RDMA, 10 sync. S=8 D=2: 2+1+1+1+~2 = 7 RDMA + 4 sync plus 2.36MB pass1 allgather and 3072 host merge keys.
- Rollback: `valid_rows<count` restores window span + comp_state memcpy + 3 `compression_step` + page table rollback + engram hist (`T1/forward.cpp:3178-3210`). Small GPU bytes, O(rejected rows).
- `dspine2_save_predecessor` (after verify, before next draft): aux L21/L37/L38/L39 fusion plus 3 SWA residual projections batched into one allreduce per window (`T1/dspine2.cpp:1121-1195,1344-1510`). Default `HALOMESH_DSPINE2_BATCH_SAVE=0` (`T1/runtime_internal.hpp:1511`, `T1/engine.cpp:1116-1117`) causes sequential per-run save (`T1/forward.cpp:3215-3224,3300-3318`), e.g. 8 sequential saves at S=8 instead of one `dspine2_save_predecessor_batch` (`T1/dspine2.cpp:1250-1512`). For spec_verify pre-save (`T1/forward.cpp:2892-2915`) skips decode runs, so decode save is still inside verify loop (`3215-3224`) on critical path.

### 1.7 S=8 structural costs beyond policy
- Backbone rows `8*S=64`: `hc_proj_sinkhorn` fused path disabled above 16 rows (`T1/dspine2.cpp:1662`), `moe_top3` fused top3 disabled above 16 rows (`T1/dspine2.cpp:76-79`), `entry ctx_up` does 7 GEMMs + 2*bs D2D copies (`1620-1636`), `spine_hop` does 8 D2D compaction copies (`186-195`), pass1 head 64 rows is 28.2 GFLOP + 441MB read.
- `run_drafts_budgeted` loops `{true,false}` and builds a separate `Dspine2Batch` per greedy/sampled subgroup (`T1/spec.cpp:1435-1468`). Mixed S=8 doubles backbone + all spine work; exact same backbone code runs in both parities (only selection differs).

---

## 2. Track 2 DFly2 audit: why prose acceptance is low and S=8 is -14.2%

### 2.1 What DFly2 actually conditions on (exact dataflow)
- Backbone inputs: 6 rows/slot, depth0=`anchor` token, depths1..5 all identical `kNoiseToken=128799` (`T2/runtime_ops.hip:3259-3267`, `T2/spec.cpp:743-792`). Attention context per draft layer: `kWindow=128` ring latent of target layer 28/32/36 + `kIndexTopK=512` saved target indexer picks + 6 local rows noncausal (`T2/runtime_ops.hip:3358-3401`, `3344`). Ring built in target `pack_window` from rotated BF16 latent at L28/32/36 (`T2/forward.cpp:929-946,1000-1005`) and scattered in `save_predecessor` (`T2/forward.cpp:2186-2225`). Topk saved L28/32/36 (`T2/forward.cpp:1286-1302`).
- Anchor fusion: `dfly_anchors` norm(anchor embed) + norm(prev target final hidden `e.x_norm` row) -> `eh_proj` -> gate residual only on row0 (`T2/runtime_ops.hip:3269-3288,3330-3335`, `T2/spec.cpp:755-774`). Prev hidden saved `T2/forward.cpp:2220`. Note `dfly_prev_x_norm` is target final normed hidden then `hnorm` renormalized (`dfly_anchors` part2), single 5120 vector per stream per step: weak conditioning on long agentic histories.
- Correction loop: `j=0` anchor KV; `j=1` uses anchor-norm embedding; `j>=2` embeds previous sampled pick then `dfly_project<1>` adds residual to cached Hidden-pass partial, attention over 640 context keys + `j+1` block keys, down/wo_b allreduce, head (`T2/spec.cpp:796-937`, `T2/runtime_ops.hip:3429-3466,3545-3588`). So depth j token identity arrives only as one embedding of the previous sampled draft, with 3-layer backbone hidden for depth j coming from identical noise tokens; prose error compounds: p(match depth2 | depth1 match) is much lower than code.

### 2.2 Planning/backoff arithmetic on S=8 prose
- Default `spec_max_active=3, spec_multi_k=2`, `ema_accept=3.0` (`T2/runtime_internal.hpp:622,1402`; `T2/engine.cpp:1090-1091`). With `SPEC_MAX_ACTIVE=3`, `draft_cap(active=8)=0` (`T2/runtime_internal.hpp:661`), so S=8 does zero neural drafting by default.
- With `SPEC_MAX_ACTIVE=8`: `limit=min(kMtpBlock=5,multi_k=2)=2`; `ema_accept=3.0>2.3` returns `min(2,max(2,6))=2` (`...:662,671-673`). Every prose stream verifies 1+2=3 rows -> 24 rows at S=8 vs 8.
- Backoff hysteresis bug: rows=3 emitted=1 -> `ema` 2.5 then 2.125; both still >1.75, line 672 returns `min(limit,2)=2`, so two all-reject steps still pay K=2. Only `reject_streak>=3` backs off to probe 1 every 4 steps (`626-667`). Probe accept (emitted=2) resets `reject_streak` and raises `ema` to 1.85 which is again `>1.75`, so next step jumps straight back to K=2 (`648-652,671-673`). Aggregate emitted EMA cannot see that depth2 is near-zero while depth1 is ~0.3.
- Suffix path on prose almost never fires (`match>=6` or 4-5 with `ema<n`); whole-suffix skips neural draft (`T2/spec.cpp:1075-1093`) but when `active>max_active` suffix cap is 16, not 0, so even "disabled" S=8 can burst 16-row suffix verifies on occasional 4-gram hits.

### 2.3 Shortlist/head bugs specific to DFly2
- Greedy shortlist: per-rank fixed `k=(shortlist+2)/3=1366` from backbone hidden (`T2/spec.cpp:846-863`, `k_shortlist` `T2/runtime_ops.hip:3591-3625`). Union of per-rank top1366 is NOT guaranteed global top4098 if token logits cluster in one vocab shard (BPE/code shards are ordered, so skew is real). Also shortlist is taken from pre-correction backbone hidden `e.ffn_out_x` (`T2/spec.cpp:854-855`), then depth j scores correction hidden (`877-886`); on prose correction shifts ranking, so draft argmax is capped by a stale candidate set.
- Sampled: `k=0` disables shortlist completely (`T2/spec.cpp:846`); each depth runs full local head (`dense_rows/linear_bf16_to_f32`, `878-880`) and then either host-sync sharded softmax (`draft_sample_sharded_depth`, `67-182`, 2 syncs + 2 exchanges/depth) or full 129280 gather + `build_distribution` per row (`909-932`). That adds 1.7-2.0 ms/depth head plus host exp/softmax; `spec_q_reserve` only for unfiltered (`46-64`).
- `HALOMESH_DFLY_FULL_HEAD=1` sets `shortlist=0` (`T2/engine.cpp:1131`), which marks greedy full head per depth too (slow, not the fix).
- DFly verify path has no sparse-Q support (`verify_one_hot`/`pending_q_probs` full vocab; `T2/spec.cpp:184-195`), so sampled shortlist needs the DSpine2 `SparseQRow` path ported (`T1/forward.cpp:3078-3105`) or exact residual over shortlist union.

### 2.4 Cost/acceptance math of the observed -14.2%
Simulator (calibrated, `sim_report.txt`): prose S=8, base rows8 = 71.5 ms. DFly2 current averages rows 12.5 (K~1.56 after probes), commits 9.46/step (1.18/stream, accepted draft/stream 0.18 < 1), draft 23.0 ms, verify 74.8, rollback 0.88 -> 98.7 ms -> 95.8 tok/s vs 111.9 base = -14.4% (sampled -14.9%). Same step at pure K=2 is 24 rows, 83.5 ms verify + ~24 ms draft, so the regression is structural: 3x verify rows + 441MB shortlist read + serial correction depths for ~0.2-0.4 accepted tokens/stream. Mixed greedy/sampled doubles backbone again (`T2/spec.cpp:1227-1248`).

---

## 3. Ablation simulation results (`sim_report.txt`, steps=200, taskset -c 11)

Greedy committed tok/s relative to same-scenario no-spec base (commits/step in `c`):

| scenario | ds2_cur | +adaptive K | +SAM hybrid | +tree/full | dfly_cur | +adaptive K | +fix | +tree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| unfamiliar_code/S1 | 2.295 (3.31c) | 2.423 | 2.683 | 2.751 | 1.769 (2.53c) | 1.943 | 2.280 | 2.280 |
| unfamiliar_code/S8 | 1.399 (20.8c) | 1.819 | 1.879 | 1.955 | 1.291 | 1.448 | 1.793 | 1.793 |
| prose_chat/S1 | 1.287 (1.74c) | 1.316 | 1.446 | 1.465 | 0.949 | 1.099 | 1.302 | 1.383 |
| prose_chat/S8 | 0.880 (11.7c) | 1.068 | 1.114 | 1.149 | 0.856 | 1.013 | 1.162 | 1.168 |
| math_reasoning/S8 | 1.161 (16.7c) | 1.362 | 1.436 | 1.476 | 1.089 | 1.265 | 1.419 | 1.392 |
| debug_agentic/S8 | 1.159 (17.4c) | 1.638 | 1.828 | 1.902 | 1.121 | 1.498 | 1.794 | 1.794 |
| repetitive_edit/S8 | 1.606 (33.9c) | 2.376 | 2.886 | 2.951 | 1.749 | 2.266 | 2.893 | 2.893 |

Sampled table is within 0.5-3%: prose/S8 ds2 0.879->1.149; unfamiliar/S8 1.398->1.955; dfly prose/S8 0.851->1.163.

S=8 component detail (greedy, unfamiliar_code/S8; rows, waste rows, draft/verify/rollback ms, syncs, RDMA roundtrips):
- base: 8.0 rows, 0 waste, 0 draft, 71.5 verify, 0 sync, 0 rdma, 111.9 tok/s
- ds2_cur: 28.6 rows, 7.75 waste, 44.9 draft, 86.9 verify, 1.22 roll, 4.0 sync, 8.4 rdma, 156.5 tok/s
- ds2_adaptive_sam: 38.0 rows, 11.0 waste, 32.8 draft, 94.0 verify, 1.68 roll, 6.0 sync, 9.9 rdma, 210.3 tok/s
- ds2_full: 38.4 rows, 10.96 waste, 29.4 draft, 94.3 verify, 1.68 roll, 4.0 sync, 5.0 rdma, 218.7 tok/s
- dfly_cur: 26.3 rows, 9.61 waste, 28.5 draft, 85.2 verify, 1.76 roll, 2.6 sync, 6.6 rdma, 144.4 tok/s
- dfly_fix: 34.2 rows, 11.1 waste, 22.4 draft, 91.2 verify, 1.92 roll, 0 sync, 9.8 rdma, 200.6 tok/s

Simulator exact repro:
```
taskset -c 11 python3 spec_ablation_sim.py --steps 200
taskset -c 11 python3 -m unittest -v test_spec_ablation_sim.py
```

---

## 4. Critical question: parallel / reduced-cost drafting

Yes, in four separable layers [L1/L2]:
1. **DSpine2 pass1 dynamic shortlist**: replace full local head over `8*S` rows (`T1/dspine2.cpp:1750-1754`) with compact scoring over dynamic ids = Core8192 cached `core_head_bal` ids (already on GPU, `T1/dspine2.cpp:1005-1017`) ∪ recent target verify top-256 ids per stream (save during target head `logits_local_argmax` or `T2/k_shortlist` kernel) ∪ SAM/prompt-tree active ids. Use existing `dspine2_cand_score_shard_compact` (`T1/runtime_ops.hip:4521-4555`) on `e.x_norm` rows; keep full head only every 8th step or when top1 estimated prob < 0.25. Cuts pass1 head 441MB->~14-30MB read and S=8 28.2 GFLOP->~1-2 GFLOP (~1.7ms BF16 BW floor, more when WMMA rows64).
2. **DSpine2 tail zero-host-sync**: keep `Dspine2PrevToks` + `active_mask` + `pending_drafts` device-side (`T1/runtime_internal.hpp:814-816`, `T1/dspine2.cpp:1974,2035-2076`); one kernel per depth computes `tail_step_act+down_proj+score+argmax/sample+stop flag` from device token ids and writes `pending_drafts[b][j]`; loop fixed `max target_k` from pass1 (already agreed). One final D2H of `pending_drafts` + counts + one agreement replaces `(D-1)` score syncs + `(D-1)` inline agreements. Sampled selection can mirror `draft_sample_sharded_depth` RNG on device or reuse host sparse CDF once per depth (keeps 1 sync if many sampled).
3. **DFly2 correction zero-sync + sequential shortlist + parallel top-2**: keep picks device-side and feed `embed_gather` from device token buffer (removes H2D prev-token copy in `correct_depth` `T2/spec.cpp:802-805` and D2H `readback_args` per depth `887-895`); reuse the exact target verify local top-256 ids + backbone shortlist for all depths; at depth j wrap correction partial+head with a 2-branch head (top1/top2) and let tree verify choose; sampled uses `SparseQRow` so shortlist q is exact residual-verified.
4. **Overlap draft with target/emit/plan**: DFly `save_predecessor` is cheap scatter (`T2/forward.cpp:2186-2225`), DSpine2 save is heavy fusion (`T1/dspine2.cpp:1114-1512`). Set `batch_save=true` default for spec batches / batch all slots in one call, and issue `dspine2_save_predecessor_batch` concurrently with callback/propose; run `propose_batch` eagerly end-of-step when `e.seeds` has no pending suffix seed for these seq ids (else current defer is worth it). Tree branches are naturally parallel rows; DSpine2 tail remains serial (token dependency), so parallel wins are pass1/shortlist + tree + depth0..1 branch, not magically serial tail.

---

## 5. Ranked implementation blueprint

### Category 1 immediate (same contract, small patches, high certainty)
- **C1-1 U1 Adaptive per-session depth-hazard `K_i`** (both engines).
  Patch `T1/T2 runtime_internal.hpp SeqState`: add `float depth_hit[8], depth_p1[8], depth_ent[8]; uint16_t depth_n[8]; uint8_t probe_clock; float ev_floor;`. `observe(rows,emitted)` (`T1/T2 runtime_internal.hpp:632-652`) updates `depth_hit[d]` with hit prefix `d<emitted-1`; `draft_cap` (`653-674`) / `plan_drafts` (`T1 spec.cpp:1134-1201`, `T2 spec.cpp:1050-1116`) calls shared host helper `choose_budget(bs, k_max, hazard, cost)` maximizing `sum EV_i / step_ms` with shared draft fixed cost and marginal verify row + tail depth + sync/rdma + expected rollback; `DraftQuota` weight = marginal EV per ms. For DSpine2 pass1, replace cumulative `min_cum_prob` stop with per-depth calibrated hazard `p_max[j]*(depth_hit_ema/depth_p1_ema)` and stop when marginal `surv*h` < marginal row cost; keep `HALOMESH_DSPINE2_MIN_CUM_PROB` as optional floor, remove Dinkelbach scaling at S>1 (`T1/dspine2.cpp:1800-1803,441-467`). For DFly, replace 2.3/1.75 EMA bands with EV policy + one probe every 4th zero step.
- **C1-2 U2 DFly2 shortlist/head sampler/unified groups**:
  Patch `T2/spec.cpp dfly_draft_batch:846-936`: (a) `k_shortlist` union with rank-balanced global top: use per-rank top `ceil(shortlist/3)+256` and merge via small inline RDMA top-k OR keep per-rank top4096 and mark local ids; default `shortlist=8192` (still 30MB dense read vs 441MB full), (b) add recent target top-256 ids to `cand_ids` (store during verify `logits_local_argmax`/`k_shortlist` into `e.dfly_prev_recent`), (c) sampled: reserve `spec_q_reserve` and dense-score shortlist then store `SparseQRow` (port `T1/forward.cpp:3078-3105` to T2 verify_one_row) instead of full head per depth, (d) run one backbone over greedy+sampled group (`T2/spec.cpp:1210-1250` merge loops, only `if (greedy)` shortlist rows via `noise_rows` mask), (e) remove forced K=2 warmup by initializing `ema_accept=1.5` or EV policy.
- **C1-3 U3 SAM + prompt/repo prefix tree + per-slot hybrid budget**:
  Patch `TokenHistory` (`T1/T2 runtime_internal.hpp:465-488`, `spec.cpp:944-974`) to embed SAM arrays (`next` small-vector/arena pool or `std::unordered_map` per state reused across append; <=2n states, 4 ints/state), `append` O(1) amortized; `sam_match(min_len=1, cap)` returns `(mlen, prev_end, cont_ptr, cont_len)` from `link/first_pos`. Replace `ngram_draft` (`976-998`) and `ngram_draft_extended` (`1000-1075`) with SAM query + prompt/repo `PrefixTree::extend_suffix` (tree built from tokenized prompt + repo symbol table at prefix attach, `T1 prefix.cpp:740-765`, `forward.cpp:2805-2814`). `plan_drafts` suffix trigger `mlen>=3 || (mlen==2 && ema<6)` whole suffix copy up to `suffix_limit`; DSpine2 hybrid: raise/replace `kDspine2HybridMaxRows=16` (`runtime_internal.hpp:86-87`) with `slot_max_drafts` per slot (15/31) + global `kSpecBatchRows` room; change `finish_hybrid`/`dspine2_hybrid_suffix_extend` to only spend rows with `copy_h > break_even` and one exchange at end; make DFly hybrid extension possible too (currently `pack_drafts` only DSpine2 `sparse_q`, but verify supports linear ext; add DFly extension after corrections with `pending_drafts` append).
- **C1-4 U4 Draft wall/host-sync collapse**:
  (a) `T1/engine.cpp:1116-1117` default `HALOMESH_DSPINE2_BATCH_SAVE=1` and pre-save spec decode frames in `T1/forward.cpp:2892-2915` (remove skip `if (plan.spec_verify && !slot.kind) continue` for batch save; call batch once after loop); (b) `T1/dspine2.cpp:2015-2076` device-side tail tokens/stop; `F32HostReduction` (`T1/collectives.cpp:503-530`) only for score gather, merge `agree` into final per-step exchange; (c) `T2/spec.cpp:881-895,802-810` device picks buffer; greedy pick exchange stays 1 RDMA/depth, drop readback sync + H2D; sampled sharded depth do softmax+sample in one kernel and one exchange; (d) pass1 shortlist `T1/dspine2.cpp:1750-1754` with Core8192+recent+tree ids.

### Category 2 structural (more code, clear payoff on S=8/unfamiliar code)
- **C2-1 U5 Greedy then sampled tree verification**:
  `StepPlan` add `tree_parent[kSpecBatchRows]`, `tree_lo/hi` already in ABI; keep linear fast path. Build DFS rows: root + top-2 children at low-margin depth 0 (or 1) + continuation chain per child while `nodes<=budget`: `eval_tree` uses DSpine2 pass1 top2 scores or DFly shortlist top2; rows=1+2*K for beam-2. `hm_sparse_mla`/`k_attn_kv_build` already accept `pa.tree`/`tree_start` (`T1/runtime_internal.hpp` hm_attention, `T1/forward.cpp:1292-1299`): pass tree parent mask; `HeadRows` map slot multiple offsets; rollback copies only path rows to committed positions, zeroes sibling rows; `greedy_commit_count` generalized to `longest_path(children map)`. Sampled tree: per-node target p vs draft q node residual along chosen path (L2, needs exact seeded RNG per node order). Prototype in `spec_ablation_sim.py` `TestSamAndTree.test_tree_accounting_forced`.
- **C2-2 U6 DFly2 conditioning + corrected-hidden shortlist**:
  Save correction depth-1 hidden top-N candidates (`T2/spec.cpp:877-886` first full/medium head pass) and use as depth>=2 shortlist; add target last-row top-256 to `cand_ids`; anchor `dfly_prev_x_norm` can additionally carry last 2 target layers' final hidden concat if `eh_proj` cols 2*kHidden only accepts enorm+hnorm, so keep as is; add top-2 correction branch for depth1/2 with shared partial (`k_dfly_project` partial buffer per branch); DFly sampled SparseQ shortlist.
- **C2-3 U7 Per-stream row/EV scheduler + remove global max_active cliff**:
  Remove `if active>max_active return0` (`T1/T2 runtime_internal.hpp:661`); replace with global `kSpecBatchRows` water-filling by `dEV/drow` using per-session hazards plus fairness floor (`min EV_i` slowest stream) for S=8/16; mixed greedy/sampled one backbone per engine; `DraftQuota` priority = marginal EV per expected ms (not `ema_accept`). Telemetry counters per depth (`depth_hit`, draft_ms, verify rows, rollback rows) behind existing `HALOMESH_DECODE_TELEMETRY` (`T1/engine.cpp:1081-1083`).
- **C2-4 U8 Save/draft overlap + seeded path**:
  End-of-step propose when no external seed; overlap `dspine2_save_predecessor_batch` with callback emission; fuse `dspine2_save_predecessor_batch` aux + SWA projections across slots (already chunked `T1/dspine2.cpp:1344-1510`); DFly `save_predecessor` ring scatter can move before emit.

### Category 3 frontier (10x multipliers, L2)
- **C3-1 U9 Multi-block lookahead tree**: build draft block 2 from guessed last token/draft hidden while target verifies block1; verify block2 rows only when block1 accepts (tree over blocks, journal per block); charge cancelled block2 rows; DFly correction can cheaply draft block2 from its own logits; DSpine2 tail kernel continues next block using virtual anchor.
- **C3-2 U10 Shared repo/prompt SAM daemon + GPU selection/stop**: one persistent SAM/prefix-tree per repo scope keyed by prefix digest (`T1 prefix.cpp`), queried on rank0 only and broadcast 1-2 inline IDs; GPU-resident dynamic shortlist topK updated in target verify epilogue (fuse `k_shortlist` into head argmax kernel), device-side tail/correction loop with fused down+GEMV+sample, one final D2H per step.

---

## 6. 10-point accountability contracts per upgrade

Format per upgrade: 1 Mechanism; 2 Exact anchors; 3 Lossless law; 4 Patch scope; 5 Accounting; 6 Expected impact [L1 sim]; 7 Falsifier; 8 Host test; 9 Risk/rollback; 10 Promotion gate.

### U1 Adaptive depth-hazard K_i [C1-1]
1. Per-depth hit EMA + draft top1 p calibration chooses per-slot `K_i` maximizing `sum EV_i / step_ms`; kills Dinkelbach S=8 stop and DFly EMA band oscillation.
2. `T1/T2 runtime_internal.hpp:622-674`; `T1/spec.cpp:1134-1201,1273-1353`; `T2/spec.cpp:1050-1116`; `T1/dspine2.cpp:382-439,1800-1823`; `T2/engine.cpp:1580-1628`; `T1/engine.cpp:1594-1632`.
3. Draft proposal law changes only; target verify untouched; sampled q still exact per row; greedy argmax untouched.
4. ~80-140 LOC shared helper + 2 struct fields; no wire change (offer count still caps).
5. Draft fixed amortized across bs; verify rows `1+K_i`; rollback expected `(1+K_i)-EV`; sync/RDMA counted in step_ms.
6. Sim: ds2 prose/S8 0.880x->1.068x; unfamiliar/S8 1.399x->1.819x; dfly prose/S8 0.856x->1.013x; all S1 within noise or +2-30% (repetitive 3.81->4.97). [L1]
7. Falsifier: on real 8K prose trace, if measured K_i>1 average but accepted/step<0.5 and tok/s drops, lower hazard prior/floor; reject if rollback or verify ms delta > predicted 15%.
8. `taskset -c 11 python3 -m unittest test_spec_ablation_sim.TestPorts test_spec_ablation_sim.TestPolicyOutcomes.test_adaptive_beats_current_and_sam_beats_adaptive`.
9. Flag `HALOMESH_SPEC_EV_POLICY=1` default on; fallback `0` restores exact old caps; telemetry `depth_hit[8]`.
10. Device A/B: S1/4/8 prose+code greedy/sampled, 5 trials, commits/step, draft/verify/tail ms, ITL p99, exact greedy hash.

### U2 DFly2 shortlist/head/sampled/unified group [C1-2]
1. Global-balanced shortlist + recent target ids; sparse-Q sampled; one backbone for both parities; no K=2 warmup.
2. `T2/spec.cpp:846-936,1210-1250,46-64,184-195`; `T2/runtime_ops.hip:3591-3625,3076-3101`; `T2/forward.cpp:1286-1302,3001-3030`; `T2/engine.cpp:1131`.
3. Target verify exact; shortlist only changes proposal argmax/q support; sparse residual `p-q` exact on target support (port `T1/forward.cpp:3078-3105`).
4. ~120 LOC; `e.dfly_recent_top` buffer `kMaxSeqSlots*256*4`.
5. Greedy head bytes: 441MB backbone + 28MB dense; sampled same + sparse q; group backbone saved when mixed (`50%` mixed -> ~10-15ms S8); readback sync removed per depth.
6. Sim: dfly prose/S8 0.856x->1.162x; debug/S8 1.121->1.794; S1 prose sampled 0.851->1.292; dfly_cur c/step at S8 9.46 while fix 13.2. [L1]
7. Falsifier: shortlist coverage top1 mismatch on held-out prose >3% -> raise shortlist 8192->16384 or add target recent top ids; sampled parity mismatch -> reject (must be exact residual).
8. `taskset -c 11 python3 -m unittest test_spec_ablation_sim.TestAccounting.test_multi_slot_mixed_k_and_zero_draft test_spec_ablation_sim.TestPolicyOutcomes.test_dfly_fix_dominates_current`.
9. Flag `HALOMESH_DFLY_SHORTLIST_K` default 8192; sampled sparse flag fallback full head; per-depth counters.
10. Device: greedy+sampled prose/code S=1/8, shortlist hit rate, accepted depth1/2, head ms per depth.

### U3 SAM + prompt/repo tree + hybrid per-slot budget [C1-3]
1. O(1) append SAM + prefix tree; min match 1..3; extend agrees with neural drafts; per-slot cap 15/31 and global 576 rows.
2. `T1/T2 runtime_internal.hpp:465-488,86-87,2035-2055`; `T1/T2 spec.cpp:944-1076,1159-1183`; `T1/dspine2.cpp:469-590,1884-1914`; `T1/prefix.cpp:740-765`; `T1/forward.cpp:2805-2814`.
3. Suffix tokens are exact copies; sampled extension sets q=one-hot `sq.ids[0],probs[0]=1` (`T1/dspine2.cpp:577-586`); target verify unchanged; no RNG change for neural path.
4. ~150 LOC SAM in TokenHistory + tree build hook; replace `ngram_draft_extended`.
5. Draft skip when suffix whole (0 tail cost); hybrid ext costs verify row + 0.2ms hybrid exchange; SAM query O(1) vs 64-probe*12.
6. Sim: ds2 unfamiliar/S1 2.423->2.683, S8 1.819->1.879; debug/S8 1.638->1.828; prose/S1 1.316->1.446; repetitive/S1 4.97->5.51. [L1]
7. Falsifier: on prose S=8, if suffix whole hit rate >8% but accepted copy <80% -> raise sam min length / copy_p gate; reject if host CPU SAM append >5us/token.
8. `taskset -c 11 python3 -m unittest test_spec_ablation_sim.TestSamAndTree` (SAM brute-force 400 random traces exact).
9. Flag `HALOMESH_SUFFIX_MAX_K`/`MIN_MATCH=1,2`; tree built lazily per prefix id; scrub on seq_reset; fallback disable SAM leaves old ngram.
10. Device: suffix hit rate by length 1/2/3/4+, accepted/step, host SAM us/token, S=8 prose/code.

### U4 Zero-sync tail + pass1 shortlist + batch save [C1-4]
1. Device tokens/stop; shortlist head; one agreement; batch_save default.
2. `T1/dspine2.cpp:1750-1754,1968-2078,1114-1512`; `T1/forward.cpp:2892-2915,3215-3224,3300-3318`; `T1/collectives.cpp:503-530`; `T1/runtime_ops.hip:4480-4555`; `T1/engine.cpp:1116-1117`.
3. Compact scorer uses same FP32 FMA chain per candidate (`dspine2_cand_dot`); greedy argmax ties by `(score,id)`; sampled device selection draws same Rng/mix64 sequence; shortlist is proposal-only.
4. ~180 LOC kernels + host; add `dspine2_shortlist_ids` buffer (S*8*dynamic K) and device `prev_toks/drafts`.
5. Pass1 head 441MB->~20MB; tail syncs (D-1)->1; agreements (D+1)->1; batch save 8 windows one chunk (T1 dspine2.cpp:1344-1510).
6. Sim: ds2_full row shows draft 32.8->29.4ms, sync 6.0->4.0, rdma 9.9->5.0; unfamiliar/S8 1.879->1.955, prose/S8 1.114->1.149; pass1 head saves ~1.7ms/draft floor. [L1 arithmetic, L2 device]
7. Falsifier: if shortlist top1 differs from full head >2% on unfamiliar code -> add recent top256; if device sample token differs from host RNG path -> reject parity fix.
8. `TestAccounting.test_linear_step_exact_buckets/test_suffix_path_zero_draft_and_accounting` + host microbench of shortlist coverage from pinned top1024 candidates (simulate Core8192+recent).
9. Flags `EV` shortlist fallback every 8th, `BATCH_SAVE` on; byte parity of `dspine2_cand_dot` verified against full head score in unit test.
10. Device: ensure real candidate coverage, tail host sync count, step ms tail share, greedy/sampled seeded parity.

### U5 Tree verify greedy [C2-1]
1. Top-2 branch at low-margin depth0, beam-2 rows `1+2K`; DFS rows + parent mask; path commit/rollback.
2. `T1/engine.cpp:1762-1795`; `T1/runtime_internal.hpp:841-891`; `T1/forward.cpp:1286-1300,1332-1348,1375-1390`; `T2/forward.cpp:1331-1344,1377-1391,1420-1433`; `T1/runtime_ops.hip` `k_attn_kv_build` tree idx.
3. Greedy exact: follows target argmax child; tree attention mask only lets node see ancestors; path order commit = exact greedy; sibling rows discarded from KV via rollback mask.
4. ~200 LOC planner/rollback + kernel mask; reuse `pa.tree/tree_start` already present.
5. Rows `1+2K` vs `1+K`; waste rows = non-path nodes; rollback copies path rows; tree overhead 0.3ms fixed in sim.
6. Sim: ds2 prose/S8 1.114->1.149 (+3.1%), prose/S1 1.446->1.465, debug/S8 1.828->1.902; dfly prose/S1 1.302->1.383, prose/S8 1.162->1.168. [L1]
7. Falsifier: if average accepted path gain < extra rows * marginal row cost on 3 profiles -> restrict tree to K=1 only; if sampled tree RNG order ambiguous -> keep tree greedy-only.
8. `TestSamAndTree.test_tree_accounting_forced` + `test_tree_helps_or_never_hurts_much`.
9. Flag `HALOMESH_TREE_VERIFY=0|1|2` (greedy/tree-sampled); linear fallback if plan invalid.
10. Device: greedy parity across 3 seeds, tree mask correctness, rows/waste/rollback, step ms delta.

### U6 DFly corrected-hidden shortlist + top2 correction branch [C2-2]
1. Depth j shortlist uses previous corrected hidden/target recent ids; top2 head branch; sparse q sampled.
2. `T2/spec.cpp:840-936`; `T2/runtime_ops.hip:3429-3588,3591-3625`; `T2/forward.cpp:1286-1302,3001-3030`.
3. Proposal-only; verify exact; branch rows parent-masked.
4. ~140 LOC + small buffer.
5. Shortlist dense depth reads 14MB vs 441MB; branch adds live rows only; syncs unchanged (greedy pick exchange still per depth).
6. Sim dfly fixed already 1.16x S8 prose; U6 lifts prose S8 toward 1.20-1.25 (tree arm +1-3% S1 prose). [L1]
7. Falsifier: held-out prose depth2 shortlist hit <95% -> widen candidate recent target top ids; if branch prepass costs > saved depth reject.
8. Extend simulator profile `prose` depth2 mismatch to check top2 gain; host kernel test `dense_rows` ids.
9. Flag per-depth shortlist off; keep full head fallback on low margin.
10. Device: depth-wise acceptance lift, head ms, parity.

### U7 Per-stream EV water-fill + fairness floor [C2-3]
1. Replace max_active cliff + global quota with marginal EV/row allocation; mixed batch single trunk; fairness floor at S=8/16.
2. `T1/T2 runtime_internal.hpp:653-674,711-718`; `T1/T2 spec.cpp:1096-1117,1435-1468/1210-1250`; `T1/T2 engine.cpp:1580-1628`.
3. Pure scheduler; plan rows ≤576; greedy/sampled seeds unchanged; order ties plan order.
4. ~100 LOC; reuse `DraftQuota` with weight `dEV/dms`.
5. Rows fixed 576; draft fixed once; no per-slot override; track slowest stream hazard.
6. Sim S8 prose adaptive already +18-22% vs cur; mixed split removal adds ~12-18ms S8 in model. [L1]
7. Falsifier: rolling 10s floor stream <400 tokens at S=8 -> raise fairness weight / cap disparity; reject if per-stream p99 worsens >5%.
8. `TestAccounting.test_multi_slot_mixed_k`; add mixed greedy/sampled scenario test.
9. Flag `HALOMESH_SPEC_MAX_ACTIVE` legacy maps to floor; telemetry per-slot K/EV.
10. Device: 1/2/4/8/16 streams, slowest-stream tok/s, rolling 10s floor, p99.

### U8 Save/draft overlap + eager propose [C2-4]
1. Batch save pre-verify / overlap, eager draft when no seed hint.
2. `T1/forward.cpp:2892-2915,3215-3224,3294-3325`; `T1/dspine2.cpp:1250-1512`; `T1/spec.cpp:1189-1223`; `T2/forward.cpp:2186-2225`.
3. Same rows/order; callback emission still after verify; no wire change.
4. ~50 LOC scheduling + default.
5. Draft/save ms moves off serial gap; model adds no extra work, saves overlapped aux+SWA ~2-5ms solo.
6. Sim counted batch save / pre-save in ds2_full; estimated 3-6% S1/S8. [L1 scheduling]
7. Falsifier: if callback p99 or TTFT first token rises >1ms -> gate overlap only when not first token.
8. Host event-order prototype (save vs emit vs next propose) with existing `dspine2_save_batch` plan tests.
9. Flag `HALOMESH_DSPINE2_BATCH_SAVE=1`, `HALOMESH_EAGER_PROPOSE=1`; immediate revert.
10. Device: token-0 latency, inter-step gap, save ms, TTFT/callback p99.

### U9 Multi-block lookahead tree [C3-1]
1. Draft block2 from block1 draft tail while target verifies block1; verify only accepted block2 path.
2. `T1/spec.cpp:1193-1200` offers; `T1/dspine2.cpp:1968-2078` tail continuation; `T2/spec.cpp:872-935`; `T1/forward.cpp:2700-2760`.
3. Exact target verify branches; cancelled block2 never committed; use journal per block.
4. ~300 LOC; scratch logits/drafts per stream.
5. Charge block2 draft always, verify only if block1 full-accept; break-even formula in sim.
6. Expected +0.5-1.2 commits/step on code/repetitive; prose +0.1-0.3. [L1 model]
7. Falsifier: if full-accept rate <55% code / <25% prose reject block2 drafting.
8. Add lookahead arm to sim (two-block commit tree) with accounting of cancelled block.
9. Flag `HALOMESH_LOOKAHEAD_BLOCKS=0|1`; keep block1 fallback.
10. Device: commits/step, cancelled rows/ms, S=8 tail fairness.

### U10 Shared SAM + fused GPU shortlist/stop [C3-2]
1. Shared prompt/repo SAM per scope; target verify epilogue emits top-256 ids for next draft; fused tail/correction kernel.
2. `T1/prefix.cpp:740-765`; `T1/forward.cpp:2805-2814`; `T1/dspine2.cpp:1750-2078`; `T2/spec.cpp:846-936`; `T2/runtime_ops.hip:3109-3255` fused head argmax kernel.
3. Exact copies; verify unchanged; target epilogue top ids lossless.
4. ~250 LOC kernels+scope table; cache small (S*16KB).
5. Removes 2 pure head syncs + shortlist kernel launches; SAM lookup O(1) shared.
6. Shortlist head floor 1.7ms; fused tail saves 0.2-0.4ms/depth; shared SAM hit +3-8% code S8. [L1 arithmetic]
7. Falsifier: top256 recall on held-out prompt <90% -> raise 512 or mix Core8192.
8. Host recall measurement over synthetic token stream + sim topK recall.
9. Flag scoped table purge on prefix revoke/seq reset; no cross-tenant leakage (scope hash key).
10. Device: head ms, launch count, hit rate, tenant isolation test.

---

## 7. Immediate top 3 code patches (exact minimal diffs)

1. **DFly2: stop forced K=2 + global-balanced shortlist + sparse sampled + one trunk** (`T2/engine.cpp:1090-1091`, `T2/runtime_internal.hpp:622-674`, `T2/spec.cpp:846-936,1210-1250`, `T2/forward.cpp:3001-3030`). Recovers prose S8 -14.2% -> +15% sim, zero verify contract change.
2. **DSpine2: EV K_i + remove Dinkelbach stop + per-slot hybrid cap** (`T1/dspine2.cpp:382-439,1800-1823,1884-1914`, `T1/runtime_internal.hpp:86-87,1509-1512`, `T1/spec.cpp:1179-1183,1273-1304`). Prose S8 0.88->1.07x, code S8 1.40->1.82x sim.
3. **SAM + tree re-use (1..3 token copy + beam-2 greedy)** (`T1/T2 runtime_internal.hpp:465-488`, `spec.cpp:944-1076`, `T1/engine.cpp:1762-1795`, `forward.cpp:1286-1300`). Adds +8-25% code/debug and +3-6% prose sim on top of 1-2; all proposal-side so fallback toggles are clean.

## 8. Open objections / limits
- Simulator ms constants are calibrated, not measured on gfx1151; promotion requires device A/B with 5 balanced trials at S=1/4/8, greedy+sampled, 128K contexts.
- DFly sparse-Q sampled path must port `verify_one_row` residual loop (`T1/forward.cpp:3078-3105`) exactly; otherwise sampled residual law diverges.
- Tree sampled exact RNG per visited node needs a canonical DFS draw order; keep tree greedy-only until proven.
- DSpine2 pass1 shortlist can miss target argmax on code with unseen identifiers; keep last target top ids + Core8192 + SAM active tokens and periodical full head.
- DSpine2 `save_predecessor_batch` memory/slice limit is `kMaxSaveWindows=320`/`kMaxChunkSlices=320` (`T1/dspine2_save_batch.hpp:10-12`); S=16 + captures may overflow -> return capacity and fallback sequential.
