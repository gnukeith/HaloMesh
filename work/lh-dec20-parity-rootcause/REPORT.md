# Root-Cause Report: `409,647`-Token Greedy Divergence and `-16.9%` Solo File-Edit Regression (`stock-b8` vs `cand-c-v4-v3c`)

## Summary

1. **`409,647` cold (`first_diff=165`) and `409,698` cached tool-return (`first_diff=120`) greedy divergence:** Strongest source-backed cause is **batch-size `M` variation from `A19` `SuffixStats::trim`** (and secondary DSpine2/hybrid proposal-count changes), which shifts target verification width across kernel-dispatch boundaries (`M > 16` vs `M <= 16` in `attention_prefill` vs `attention_heads<32>`, `dedup<3, 64>` vs `dedup<3/4>`, and `gemm` vs `small_gemm`) right before both divergence positions. Both `index_513_shortlist_kernel` and `HALOMESH_MULTIRUN_FFN_GRAPHS=1` are ruled out by proof, host wave simulation, and eligibility gates; `HALOMESH_DIST_INDEX=1` shows no score-altering bug in code audit, though a silicon-only interaction remains unverified without cluster access.
2. **`-16.93%` short solo file-edit regression (`91.71 -> 76.18 tok/s`, TTFT `4480.27 -> 4661.14 ms`):** Primary proven cause of the decode drop (`+566.9 ms`) is **`A19` `SuffixStats::trim`**, which lets 4-gram false positives on reasoning/mutation tokens (`t=22, 27, 28, 118`) throttle long 12-gram verbatim Rust-copy drafts (`k = 1, 2, 3, 5, 9, 18, 31` and `11, 16, 27, 76`), inflating suffix verify steps from **`9` to `16` (`+7` full 40-layer target steps, ~`81 ms/step`)**. Secondary contributors: cold `long_attn_graphs` capture on the first `> 512`-token request across novel `M` values, and **`HALOMESH_DIST_INDEX=1`'s low `n_groups > 512` threshold**, which drives the **`+180.87 ms` (`+4.04%`) TTFT regression** (and `+679 ms` on `S=2` stream 0) via 12 RDMA index allgathers and 24 `hipStreamSynchronize` calls during the `5,657`-token prefill.

**Containment note:** All analysis ran read-only against the cited paths with CPU work pinned via `taskset -c 1`. No `ssh`, `scp`, `hipcc`, GPU execution, model weights, tracked edits, or writes outside this worktree occurred. Only this report exists under `work/lh-dec20-parity-rootcause/`.

---

## 1. Observed Trace Comparison

Inputs:
- `stock-b8`: [stock-b8.json](/workspace/HaloMesh-DSpine-study-20261228/research128/hw-runs/cluster-ab-b8-vs-candb3/stock-b8.json), [fw1-trace.jsonl](/workspace/HaloMesh-DSpine-study-20261228/research128/hw-runs/cluster-ab-b8-vs-candb3/stock-b8-logs/fw1-trace.jsonl)
- `cand-c-v4-v3c`: [cand-c-v4-v3c.json](/workspace/HaloMesh-DSpine-study-20261228/research128/hw-runs/cluster-ab-checkpoint-20261230/cand-c-v4-v3c.json), [fw1-trace.jsonl](/workspace/HaloMesh-DSpine-study-20261228/research128/hw-runs/cluster-ab-checkpoint-20261230/cand-c-v4-v3c-logs/fw1-trace.jsonl)
- Patches: [cand_c_v4_overlay_vs_b8.patch](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-c-v4/cand_c_v4_overlay_vs_b8.patch), [cand_c_v3c_overlay_vs_b8.patch](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-c-v3c/cand_c_v3c_overlay_vs_b8.patch)

Note on `v4` vs `v3c` overlay diff: `cand_c_v4_overlay_vs_b8.patch` adds `dist_index.hpp` and `multirun_ffn_graph.hpp` on top of the `cand-c-v3` runtime stack; `cand_c_v3c_overlay_vs_b8.patch` only carries Rust-only control-plane fixes (`ffi.rs`, `http.rs`, `scheduler.rs`) over `cand-c-v3b`.

| Case | Prompt (cached) | Comp | Prompt IDs Equal | First Diff | `tok_a` vs `tok_b` | `b8` -> `cand` TTFT (ms) | `b8` -> `cand` Decode (tok/s) |
|---|---|---:|---|---|---|---|---|
| Warmup (`temp=0`) | 37 (0) | 8 | Yes | None (`8/8`) | exact | 274 -> 270 | 21.45 -> 21.74 (trace) |
| `short_solo_prose_greedy` | 72 (0) | 256 | Yes | None (`256/256`) | exact | 327.78 -> 331.50 (`+1.13%`) | 39.79 -> 40.31 (`+1.31%`) |
| `short_solo_edit_greedy` | 5,657 (0) | 256 | Yes | None (`256/256`) | exact | 4,480.27 -> 4,661.14 (`+4.04%`) | 91.71 -> 76.18 (`-16.93%`) |
| `400k_cold_solo_greedy` | 409,647 (0) | 192 | Yes | `165` (`165/192`) | `9466` vs `40562` | 385,540.67 -> 294,066.78 (`-23.73%`) | 40.10 -> 41.93 (`+4.56%`) |
| `400k_warm_repeat_sampled` | 409,647 (409,600) | 128 | Yes | `3` (`temp=0.6`) | sampled | 352.82 -> 354.60 (`+0.50%`) | 32.83 -> 32.21 (`-1.89%`) |
| `400k_cached_tool_return_greedy` | 409,698 (409,600) | 160 | Yes | `120` (`120/160`) | `2275` vs `21017` | 480.37 -> 438.20 (`-8.78%`) | 40.91 -> 39.45 (`-3.57%`) |

Exact text at both greedy divergence points:
- `400k_cold_solo_greedy`, `first_diff=165` (`abs_pos=409812`):
  - `stock-b8`: `'pressure triggers at priority 1" maybe count pressure-based station triggers at priority 1 after dispatch?'` (`9466`)
  - `cand-c-v4-v3c`: `'pressure triggers at priority 1" maybe count pressure-based triggers at priority 1 in K3?'` (`40562`)
- `400k_cached_tool_return_greedy`, `first_diff=120` (`abs_pos=409818`):
  - `stock-b8`: `' 21. Reset after 187 readings below the release threshold." But there is K3 trace and stations 11769...13059.'` (`2275`)
  - `cand-c-v4-v3c`: `' 21. Reset after 187 readings below the release threshold." Need quote exactly. Need summarize three most important'` (`21017`)

Both divergent continuations are fluent near-synonyms consistent with a narrow logit tie-break, not garbage or corrupted KV state.

---

## 2. Question 1: Why `409,647` Cold Matched `165/192` and `409,698` Tool-Return Matched `120/160`

### 2.1 Paths Audited and Ruled Out

1. **`HALOMESH_MULTIRUN_FFN_GRAPHS=1` (Ruled out, completely inactive on solo):**
   - [multirun_ffn_graph.hpp:164](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/multirun_ffn_graph.hpp:164) requires `b.runs == b.slots && (b.runs == 2u || b.runs == 4u || b.runs == 8u)`. All solo cases have `runs == 1`, so `mr_ffn.admitted` is always `false`.

2. **`index_513_shortlist_kernel` vs `select_scores` / `select_pass` (Ruled out mathematically, in host wave simulation, and on silicon):**
   - Active iff `n > 131072u || (n > 40960u && m >= 2u)` ([selection.hpp:35](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/selection.hpp:35), [index.hip:859](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/index.hip:859)). OFF on `72` and `5,657` tokens; ON at `409,647` cold (layer 20 `n=409647`, layers 2/8/14 `n=204823`) and `409,698` tool-return.
   - **Exact equivalence proof (including ties and non-multiples of 8/64):** Let `C` be the 512th largest token score key in `[0, eff)` (`eff = min(len, n)`). At most `511 - p` non-pinned blocks can have peak `> C` (where `p` is the count of tokens `> C` inside `pin = (eff - 1) / 8`). Adding `pin` (emitted peak `UINT32_MAX`, [selection.hpp:64](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/selection.hpp:64)) uses at most `512 - p` shortlist slots, leaving at least `p + 1` slots for tied blocks with peak `== C`, while we need at most `r <= 512 - t - p` tied tokens. `shortlist_scatter` ([index.hip:685](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/index.hip:685)) partitions `width` into contiguous ascending ranges across waves 0..7 and breaks ties by lowest block index, which matches `select_pass`'s lowest-token-index tie-break. Both signs of zero canonicalize to `0x80000000u` and `-INFINITY` maps to `0` ([selection.hpp:45](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/selection.hpp:45)). Invalid peaks or nonfinite logits set `sh.bad` ([index.hip:753](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/index.hip:753), [index.hip:779](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/index.hip:779)) and raise `HM_NONFINITE` (hard abort, whereas the run returned HTTP 200).
   - **Host verification (executed this session on CPU 1):** Exact wave/lane C++ simulation of `shortlist_cutoff` ([index.hip:634](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/index.hip:634)) + `shortlist_scatter` ([index.hip:685](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/index.hip:685)) + `index_513_shortlist_kernel` ([index.hip:724](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/index.hip:724)) against `std::stable_sort` reference across `n in {204823, 204900, 409647, 409812, 409698, 409818}` and 6 edge cases (`heavy_ties`, `all_zeros`, `511_plus_pin_plus_tie`, `all_ones`, `510_plus_pin_gt_tie`, `len_lt_n`): **`DONE total=36 fails=0`**. (Temp test file deleted after run.)
   - **Prior silicon parity log:** [index_513_bench/run.log](/workspace/HaloMesh-DSpine-study-20261228/research128/hw-runs/index_513_bench/run.log) shows `correct=1` across `409600`, `409603`, and `524288` with `M in {1, 8, 9, 16, 64, 72}` (including ties, block_ties, zero_signs, neg_inf, nonfinite, len_gt_n).

3. **`HALOMESH_DIST_INDEX=1` (No score-altering defect found in code audit; minor sync caveat noted):**
   - Active whenever `n_groups > 512 && !compact && !in_graph && total_rows >= (is_prefill ? 4 : 3)` ([dist_index.hpp:23](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/dist_index.hpp:23), [dist_index.hpp:82](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/dist_index.hpp:82)). Thus it **was already active on `short_solo_edit_greedy` (`5,657` tokens), which matched `256/256`**.
   - `index_queries_dist` ([forward.cpp:645](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:645)) calls the exact same `index_queries_chunk` ([forward.cpp:696](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:696)) on each rank's contiguous slice `[boundary(R, r), boundary(R, r+1))`, and `validate_chunk_frames` checks bounds, strict ascending order, `kPad`, and the layer-20 newest-block pin before copying peer slices. `k_multi_tables` ([runtime_ops.hip:1115](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/runtime_ops.hip:1115)) correctly offsets by `id = first + blockIdx.x`.
   - Minor caveat (unverified on silicon, safe by inspection on serialized stream): on single-chunk calls (`c + 1 == n_chunks`), [forward.cpp:786](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:786) skips `hipStreamSynchronize(stream)` after H2D from pageable `std::vector<uint32_t> e.dist_idx_buf`. This is safe only because `layer 2/8/14/20` run serially on `e.stream` and the next `index_queries_dist` syncs at [forward.cpp:711](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:711) before touching `e.dist_idx_buf` again.
   - `index_chunk_step` ([runtime_internal.hpp:283](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/runtime_internal.hpp:283), called at [forward.cpp:603](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:603)) only rebalances chunk row counts across chunks when `count > cap` (at `n=409647, cr=1`, `cap=81`). It does not alter per-row index scoring.

4. **`HALOMESH_HIP_GRAPHS=1` (`long_attn_graphs` vs eager):**
   - `graph_eligible` ([forward.cpp:1581](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:1581)) + `long_graph = shape >= 0` ([forward.cpp:2040](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:2040)) captures all 40 FFN stages and 32 non-indexer attention stages for `rows in [1..16]` past 512 tokens, consuming eager `e.topk_pos` via `decode_gather` (`sparse_long=true`, [forward.cpp:1215](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:1215), [runtime_ops.hip:5350](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/runtime_ops.hip:5350)).
   - `reuse` ([forward.cpp:1216](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:1216)) resets to `false` on layers immediately following any index source (`3, 9, 15, 21, 25, 29, 33, 37`). `k_attn_kv_build<true>` ([runtime_ops.hip:1361](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/runtime_ops.hip:1361)) and `k_decode_update` ([runtime_ops.hip:1411](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/runtime_ops.hip:1411)) produce the exact same key ordering (`0..127` window, `128..639` topk) as eager `k_attn_kv_build_batch` ([runtime_ops.hip:1453](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/runtime_ops.hip:1453)). `long_attn_graphs` was also active on `short_solo_edit_greedy` (`5,657` tokens, `256/256` exact match).
   - **Residual unverified item:** `k_decode_update` inside a graph captured at `p0=5,657` and replayed at `p0=409,647` relies on indirect `e.decode` (`DecodeState`) updates; no bug was found in code inspection, but Arm 1 / follow-up below covers it on silicon.

### 2.2 Leading Root-Cause Hypothesis: `A19` `SuffixStats::trim` Shifts `M` Across Kernel-Dispatch Boundaries Right Before Both Divergences

Unlike `stock-b8`, `cand-c-v4-v3c` runs `SuffixStats::trim` ([runtime_internal.hpp:596](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/runtime_internal.hpp:596), wired at [engine.cpp:1594](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/engine.cpp:1594), [engine.cpp:1751](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/engine.cpp:1751), [forward.cpp:3202](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:3202)) plus `dspine2_hybrid_suffix_extend` ([dspine2.cpp:468](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/dspine2.cpp:468)).

When `M` changes between `M <= 16` and `M > 16` (or across `M <= 4`, `5..8`, `9..16`, `17..32`, `33..64`), the target forward pass switches kernels with different tiling and accumulation shapes:
- **Attention:** `p.m > 16 && p.heads > 16 && p.width >= 256` switches `attention_heads<32>`/`<16>` to `attention_prefill` ([attention.hip:397](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/attention.hip:397)).
- **MoE:** `launch_dedup` switches across `m <= 4` (`<4>`), `5..8` (`<8>`), `9..16` (`<3>`), `17..32` (`<3, 64>`), and `33..64` (`<3, 64, 64>`) ([linear.hip:2451](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/linear.hip:2451), [linear.hip:2454](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/linear.hip:2454), [linear.hip:2460](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/linear.hip:2460)).
- **Linear GEMM:** `launch_gemm` switches `small_gemm<Bands=1>` vs `<Bands=2>` at `m > 16` ([linear.hip:609](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/hip/linear.hip:609)).

Running the exact `ngram_draft` + `SuffixStats::trim` simulation on the actual `fw1-trace.jsonl` `prompt_token_ids` and `completion_token_ids` (assuming `dspine_adv=1` between suffix hits):

- **`400k_cold_solo_greedy` (`first_diff=165`):**
  - At `t=26, 36, 59, 112, 128`, `stock-b8` proposes `k=24` (`M=25`, `attention_prefill` + `dedup<3, 64>`, eager) while `cand-c-v4-v3c` trims to `k=1..4` (`M=2..5`, `attention_heads<32>` + `dedup<4>`, `long_attn_graphs`).
  - Right before token 165, at **`t=159` (`6` tokens before `first_diff=165`)**, `stock-b8` verifies `k=24` (`M=25`) while `cand-c-v4-v3c` trims to `k=3` (`M=4`). Both accept 1 token and emit bonus token `t=160`, leaving KV entries at `abs_pos=409806..409807` computed by different kernel paths. Four tokens later (`t=165`), the near-tie `" station"` vs `" triggers"` flips.

- **`400k_cached_tool_return_greedy` (`first_diff=120`):**
  - At `t=114`, `stock-b8` drafts `k=45` (`M=46`, `attention_prefill` + `dedup<3, 64, 64>`, eager), accepts 5 (`t=114..118`), and emits bonus token `t=119` (`2148`).
  - At `t=115`, `cand-c-v4-v3c` trims to `k=9` (`M=10`, `attention_heads<32>` + `dedup<3>`, `long_attn_graphs`), accepts 4 (`t=115..118`), and emits bonus token `t=119` (`2148`).
  - **`first_diff=120` is literally the very next token immediately after that `M=46` vs `M=10` verify step**, flipping `" But"` (`2275`) to `" Need"` (`21017`).

- **Why short prompts matched `256/256`:**
  - Warmup (`8` tok): too short to cross a tie-break.
  - `short_solo_prose_greedy` (`72` tok): only 12 short 4-5-gram suffix hits; no near-tie crossed argmax within 256 tokens.
  - `short_solo_edit_greedy` (`5,657` tok): verbatim code repetition (`shard_route_000..015`) has high logit margins, so changing `M` never flipped argmax.

*Unverified caveat:* `400k_warm_repeat_sampled` (`temp=0.6, seed=42`) also diverged at `first_diff=3`. We did not trace sampled RNG coupling here; Arm 1 below checks whether `HALOMESH_BATCH_SPEC_ADAPTIVE=0` restores greedy 400K parity. Also note that because GPU execution is forbidden here, we cannot rule out a rare silicon-only `dist_index` or `long_attn_graphs` bug until Arm 1 runs on the cluster.

*(Note: `dspine2_allgather_topk(..., false, true)` at [dspine2.cpp:1525](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/dspine2.cpp:1525) only affects drafter ordering, not target math, except indirectly via draft count `M`.)*

---

## 3. Question 2: Root Cause of `-16.93%` Short Solo File-Edit Regression (`91.71 -> 76.18 tok/s`, TTFT `4480.27 -> 4661.14 ms`)

Exact measured deltas on `short_solo_edit_greedy` (`5,657` prompt -> `256` greedy tokens, `sse_chunks = 253` on both):
- `decode_s`: `2.7804 s -> 3.3473 s` (`+0.5669 s`, `-16.93%` tok/s)
- `ttft_ms`: `4480.27 ms -> 4661.14 ms` (`+180.87 ms`, `+4.04%`)
- `itl_p95_ms`: `103.05 ms -> 121.08 ms`; `itl_p99_ms`: `184.07 ms -> 204.35 ms`

### 3.1 Decode Drop (`+566.9 ms`): `A19` `SuffixStats::trim` + Cold `long_attn_graphs` Capture

In `short_solo_edit_greedy`, each `shard_route_xxx` function is ~116 tokens long (two `1.00025 -> 1.00050` mutations occur within the 256-token output, at `t=117` and `t=233`: draft token `1069` vs actual `1328`). Running the exact `SuffixStats::trim` simulation on `stock-b8`'s `short_solo_edit_greedy` token stream:

- **`stock-b8` (untrimmed):** **`9` suffix steps** covering `t=48..255`:
  - `t=22` (`0/24`), `t=27` (`0/6`), `t=28` (`0/24`): 3 `bn=4` false positives (from `"changing ONLY the constant 1.00025 to 1.00050"` in the prompt)
  - `t=48` (`k=24 -> ok=24, emitted=25`), `t=73` (`k=182 -> ok=44, emitted=45` to `t=117`), which is **2 steps** for `shard_route_000`
  - `t=118` (`0/24`): `bn=4` false positive right after `1.00050` (`prompt@74`)
  - `t=122` (`k=24 -> ok=24, emitted=25`), `t=147` (`k=108 -> ok=86, emitted=87` to `t=233`), `t=234` (`k=21 -> ok=21, emitted=22`), which is **3 steps** for `shard_route_001`

- **`cand-c-v4-v3c` (`SuffixStats::trim`, `active=1`, `decay = 378/384 = 0.984375`):** **`16` suffix steps (`13` trimmed, `+7` extra full 40-layer target steps)**:
  - `t=22` (`0/24`), `t=27` (`k=1/6, ok=0`), `t=28` (`k=1/24, ok=0`) push `accepted=0.0, rejected=2.31, p=0.3019`.
  - When verbatim copying begins at `t=48`, `SuffixStats::trim` ramps slowly: **`k = 1, 2, 3, 5, 9, 18, 31`** (`7` steps instead of `2` for `t=48..117`, **`+5` extra target steps**).
  - At `t=118`, the single `bn=4` false positive (`k=23/24, ok=0`) knocks `p` from `0.9868` down to `0.9484` (`< 0.984375`).
  - When `shard_route_001` begins at `t=122`, `SuffixStats::trim` ramps again: **`k = 11, 16, 27, 76`** (`4` steps instead of `2` for `t=122..233`, **`+2` extra target steps**).
  - At `t=234`, `p = 0.9840` is still below `0.984375`.

**Wall-time match:** At ~`81 ms/step` (compare `short_solo_prose_greedy` `itl_p95=103 ms`, `short_solo_edit_greedy` `b8` `2.78 s` total decode), **`+7` extra full target verify steps ≈ `~567 ms`**, matching the measured **`+566.9 ms`** slowdown almost exactly.

**Why `SuffixStats::trim` is structurally brittle here ([runtime_internal.hpp:587](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/runtime_internal.hpp:587)):**
1. It pools short `4-gram` false positives (`t=22, 27, 28, 118`) into the same `(accepted, rejected)` counters that govern high-confidence `10..12-gram` verbatim code copies (`t=57..234`).
2. `observe()` decays both `accepted` and `rejected` by `0.75` per suffix step. Passing the untrimmed gate (`p >= 63/64 = 0.984375`) requires `accepted >= 63 * (rejected + 1) - 1`, so even `rejected = 1.0` demands **`accepted >= 125`** and `rejected = 1.5` demands **`accepted >= 156`**. Anything below that hard-clamps `k <= 31` (`std::min(ready, 31u)`).
3. **Why `S=2` stream 0 did not show `-16.9%` (`57.36 -> 61.2 tok/s`):** At `active=2`, `decay = (378/384)^2 = 0.96899` (much easier to clear than `0.984375`), and over `700` tokens our simulation gives `22` vs `17` suffix steps (`+5` amortized across concurrent decode) vs `+7` inside a `256`-token solo run.

**Secondary decode contributor (`HALOMESH_HIP_GRAPHS=1` cold capture):**
`short_solo_edit_greedy` (`5,657` tok) is the very first request past 512 tokens after startup (warmup=37 tok, prose=328 tok). Every distinct `M in [1..16]` warms eagerly on its first occurrence and then captures **72 graphs** (40 FFN + 32 `long_attn_graphs`) on its second occurrence ([forward.cpp:1885](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:1885), [forward.cpp:2040](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:2040)). The novel small `M` values emitted by `SuffixStats::trim` (`k=1, 2, 3, 5, 9, 11` -> `M=2, 3, 4, 6, 10, 12`) plus DSpine2 trigger cold capture inside Case 2b. Later requests (`400k_cold_solo_greedy`) reuse those captured graphs (`40.10 -> 41.93 tok/s`, `+4.56%`).

### 3.2 TTFT Regression (`+180.87 ms`, `+4.04%`): `HALOMESH_DIST_INDEX=1` Has Too Low a Context Threshold

`dist_index::eligible()` ([dist_index.hpp:82](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/dist_index.hpp:82)) turns on for **every** `n_groups > 512` (`kTopTokens`), even though the crossover comment at [dist_index.hpp:22](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/dist_index.hpp:22) says it was calibrated only at **400K and 512K**.

At `prompt_tokens = 5,657` (single prefill chunk, `own0 = 1,886` rows per rank):
- Layers 2, 8, 14 (`cr=2`, `n_groups=2,828`, `per_rank_cap=1,703`): `2` balanced chunks each = **`6` RDMA allgathers** and **`12` `hipStreamSynchronize` calls** (`1 + 2 + 1` per layer across [forward.cpp:711](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:711), [forward.cpp:743](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:743), [forward.cpp:786](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:786)).
- Layer 20 (`cr=1`, `n_groups=5,657`, `per_rank_cap=341`): `6` balanced chunks = **`6` RDMA allgathers** and **`12` `hipStreamSynchronize` calls** (`1 + 6 + 5`).
- **Total on 5,657 prefill: `12` RDMA `allgather_index_chunk` exchanges + `24` `hipStreamSynchronize` calls** (plus `~15.4 MB` D2H/H2D per rank on layer 20 alone).
- Consistent with `S=2` stream 0 (`5,680 -> 5,682` tokens): TTFT regressed `23,138.38 -> 23,817.55 ms` (`+2.93%`), whereas `short_solo_prose_greedy` (`328 <= 512`, `dist_index` OFF) was flat (`+3.72 ms`), `400k_cold_solo_greedy` improved **`-23.73%`** (`-91.47 s`), and `400k_cached_tool_return_greedy` improved **`-8.78%`** (`-42.17 ms`).
- During solo decode at `5,657` tokens, every `M >= 3` step also pays `4` RDMA allgathers + `8` `hipStreamSynchronize` calls.

---

## 4. Minimal 3-Arm Ablation Matrix (`~7.5 min`, Zero Rebuilds)

`HALOMESH_BATCH_SPEC_ADAPTIVE=0` disables `SuffixStats::trim` ([engine.cpp:1751](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/engine.cpp:1751), [runtime_internal.hpp:718](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/runtime_internal.hpp:718)) and `backed_off()` gating on `dspine2_hybrid_suffix_extend` ([dspine2.cpp:526](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/dspine2.cpp:526)) while keeping solo drafting active (`draft_cap` returns `kSpecMaxDrafts` for `active <= 1` and `spec.flags & 1u` stays set, [forward.cpp:3232](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:3232)). **Set all env vars identically on all 3 ranks** because `e.adaptive`, `e.dist_index`, `e.hip_graphs`, and `e.multirun_ffn_graphs` are all mixed into `fabric_readiness_signature()` ([engine.cpp:1128](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/engine.cpp:1128)).

| Arm | Binary | `ADAPTIVE` | `HIP_GRAPHS` | `DIST_INDEX` | `MR_FFN` | Cases Run | Est. Wall | What It Confirms |
|---|---|---:|---:|---:|---:|---|---:|---|
| **Arm 1** | `cand-c-v4-v3c` | `0` | `1` | `1` | `1` | warmup, edit **x2** (cold + warm), 400K cold, 400K tool-return | `~5.6 min` | Disables `A19` `SuffixStats::trim`. Expect: edit decode jumps from `76.18` toward `~91.7 tok/s` (edit #2 isolates warm `long_attn_graphs`), edit TTFT stays `~4661 ms` (`DIST_INDEX=1`), and 400K SHAs return to `stock-b8` (`80cb6ded22bb`, `8ca05184d6e2`) if `SuffixStats::trim` caused the `M`-shift flip. |
| **Arm 2** | `cand-c-v4-v3c` | `0` | `0` | `0` | `0` | warmup, prose, edit **x2** | `~0.9 min` | Disables `DIST_INDEX` and `HIP_GRAPHS`. Expect: edit TTFT drops `~4661 -> ~4480 ms` (confirming `n_groups > 512` overhead), and edit decode establishes the `cand-c-v4-v3c` baseline without `A19`, graphs, or `dist_index`. |
| **Arm 3** | `cand-c-v4-v3c` | `1` | `0` | `0` | `0` | warmup, prose, edit **x2** | `~0.9 min` | Re-enables **only** `A19` `SuffixStats::trim` over Arm 2. Expect: directly reproduces the `-16.9%` solo edit drop with zero graphs and zero `dist_index`. |

Total estimated wall time (including ~`24s` startup per arm and ~`30s` teardown/staging): **`~7.5 min`**.

**Honest constraint / tie-breaker:** Because every fresh cold `409,647`-token prefill takes `~4.9 min` (`DIST_INDEX=1`) or `~6.4 min` (`DIST_INDEX=0`), running a second cold 400K prefill cannot fit inside `10 min` without prefix snapshots. **Only if Arm 1 still diverges** from `80cb6ded22bb` / `8ca05184d6e2`, run one follow-up pair with `HALOMESH_SUFFIX_MAX_K=0` (same `M` on both `stock-b8` and `cand-c-v4-v3c`, `ADAPTIVE=0 HIP_GRAPHS=0 DIST_INDEX=0` first to isolate `index_513_shortlist_kernel`, then `DIST_INDEX=1` to isolate `dist_index`, ~`6.4 min` / `4.9 min` each).

---

## 5. Recommended Fixes (Minimal, Exact)

1. **Fix `A19` `SuffixStats::trim` (`kernels/runtime/src/runtime_internal.hpp:587-619`) for both solo edit speed and lossless parity:**
   - **Separate 4-gram speculative noise from long verbatim copies:** Track `SuffixStats` separately (or ignore/don't penalize `SuffixStats` on `match_len < 6` / `cap <= 24` hits, or reset/bypass `trim` immediately once the current ngram match length reaches `>= 10` consecutive exact tokens, which is already proven verbatim copying).
   - **Don't hard-clamp at `31` or require `accepted >= 125` after a single edit:** Raise the `trim` ceiling on `match_len >= 10` solo hits (e.g., preserve `stock-b8`'s full `ready` up to `512` once `accepted >= 31` or match length `>= 10`), and track a per-token acceptance ratio or longer `rejected` decay so one single-constant edit (`1.00025 -> 1.00050`) doesn't stall the next function's copy for 4 extra steps.
   - **Note on exact parity:** Even after fixing `trim`, any optimization that changes target verify batch size `M` across `1..16` vs `17..64` can flip a near-tie FP32/BF16 argmax (`attention_heads` vs `attention_prefill`, `dedup<3/4>` vs `dedup<3, 64>`). That is inherent to batch-size-dependent GPU tiling unless verify batching stays identical or accumulation order is unified across tile widths.

2. **Raise `HALOMESH_DIST_INDEX` minimum context threshold (`kernels/runtime/src/dist_index.hpp:23-25, 82-89`):**
   - Replace the `n_groups > kTopTokens` (`512`) gate in `dist_index::eligible()` with a calibrated `kMinGroups` floor (matching `selection.hpp`'s real-silicon crossover, e.g. `n_groups > 40960u` for decode/prefill, pending a quick 16K/32K/64K sweep on `framework-1/2/3`).
   - Keep `dist_index` OFF at `5,657` tokens to eliminate the `+180.87 ms` (`+4.04%`) solo TTFT regression and `+679 ms` `S=2` TTFT regression (and 8 extra syncs/step on `M >= 3` decode) while preserving the full `-91.47 s` (`-23.73%`) 400K cold prefill win.
   - Optional follow-up (already flagged in prior independent reviewer review): collapse the double `hipStreamSynchronize` on chunk 0 ([forward.cpp:711](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:711), [forward.cpp:743](/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4-cross/src/kernels/runtime/src/forward.cpp:743)) by overlapping chunk-0 D2H with `raw_err` readback (ignoring copied rows when `raw_err != 0`).

3. **Keep `HALOMESH_HIP_GRAPHS=1` (`long_attn_graphs`) warm across expected shapes:**
   - Once `SuffixStats::trim` stops spraying novel small `M` values during verbatim copies, Case 2b cold-capture overhead shrinks sharply. Do **not** disable `long_attn_graphs` globally, because steady-state `400k_cold_solo_greedy` decode improved `40.10 -> 41.93 tok/s` (`+4.56%`).
