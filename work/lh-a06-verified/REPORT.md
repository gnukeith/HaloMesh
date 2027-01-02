# A06 Verified Completion: DeepSeek 409,600 & 524,288 Graph Coverage and Multi-Stream Audit

**Verdict: Candidate A v2 clears the operator's blocking Engram rollback aliasing bug and tightens the `k_signal_seq` error mirror, so that specific rollback blocker from A1 is gone.** Do not deploy A2 to cluster nodes yet: it still needs independent non-author independent reviewer review, a real `hipcc` build, and GPU correctness/parity/speed checks. On the `409,600` and `524,288` matrix, there is one concrete multi-stream chunk-tail cliff at `524,288` (L20 `cap = 63`, plus `cr=2` and `compact` `cap = 127` at `128` rows) that has a 3-line, zero-extra-VRAM fix in `index_queries`.

This report completes and independently verifies the operator's A06 audit at [/workspace/HaloMesh-DSpine-study-20261228/lab/a06-deepseek-400k-graph-coverage/REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a06-deepseek-400k-graph-coverage/REPORT.md), leaving the operator's original directory untouched.

## 1. Sources, Patch Digests, and Freshness

Read-only baseline checkout: [/workspace/HaloMesh-dspine2](/workspace/HaloMesh-dspine2) at commit `db0143abed1c91c5c69f984f0cd69f7df934949d` (`b8`, clean status).

| Artifact | Path | SHA-256 |
|---|---|---|
| `eval11` (`E`) | [/workspace/HaloMesh-DSpine-study-20261228/research128/release/clean2/eval11/overlay.patch](/workspace/HaloMesh-DSpine-study-20261228/research128/release/clean2/eval11/overlay.patch) | `adeb85dc718f163a94e3b5cdc0b06fd4404f3d141e5a69661a8fc6912a7beef8` |
| Candidate A v1 (`A1`) | [/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-131k-tier0/cand_a_delta_vs_eval11.patch](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-131k-tier0/cand_a_delta_vs_eval11.patch) | `ea67d56aba69c3e55335aee8070d646ac465358bbbab04f38b1cf89e3a6645b9` |
| Candidate A v2 (`A2`, current) | [/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch) | `9e851b3f960fc7a527a882d7072877f41e7f42559a318a3f3d6cdd9e3b4eaee3` |
| Candidate A v2 overlay vs `b8` | [/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_overlay_vs_b8.patch](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_overlay_vs_b8.patch) | `3fd287f12ba95630f7809ae304c1d7761888a71e80c0b2bbe0285eef551508ac` |

**Mid-session drift observed:** `cand_a_v2_delta_vs_eval11.patch` was refreshed on disk at `2026-12-29T23:59:23Z` from SHA-256 `1c7bb02c0637630d8bcd054263e1873490ba0a1fde558238f9a050dde4f928e9` (72,922 bytes) to `9e851b3f960fc7a527a882d7072877f41e7f42559a318a3f3d6cdd9e3b4eaee3` (72,721 bytes). Only `kernels/runtime/tests/test_runtime.cpp` changed in that refresh (blob `7b26d6ede` to `bb4a629f7`); all 12 production files matched identically across both reads.

**In-memory blob chain verified (`b8 -> E -> A1 | A2`):**
- `control-plane/src/ffi.rs`: `56c80395a -> 4360338c1 -> f6848c8df | f6848c8df`
- `control-plane/src/scheduler.rs`: `74122b9ca -> 45cbf1c5d -> a1b50718a | a1b50718a`
- `kernels/hip/index.hip`: `2f78142da -> 2f78142da -> b414c5e7b | b414c5e7b`
- `kernels/hip/linear.hip`: `e0b42d7b7 -> e0b42d7b7 -> b7ebbad19 | b7ebbad19`
- `kernels/hip/router.hpp`: `3ff34f0cc -> 3ff34f0cc -> b6e7b3c50 | b6e7b3c50`
- `kernels/include/halomesh_kernels.h`: `64d37c52b -> 64d37c52b -> 18f42c3aa | 18f42c3aa`
- `kernels/runtime/src/collectives.cpp`: `2a7e59ec9 -> 4d4cf631e -> 0d2a75996 | 554ce2ee7`
- `kernels/runtime/src/dspine2.cpp`: `10cd57eeb -> 10cd57eeb -> 91a074238 | 91a074238`
- `kernels/runtime/src/engine.cpp`: `9b79a6304 -> 4a944ddba -> 24a90b2d3 | 02f7f0491`
- `kernels/runtime/src/forward.cpp`: `73fa92a76 -> e8360b4aa -> 8885afe3f | c946bdaea`
- `kernels/runtime/src/prefix.cpp`: `9be2d7658 -> 4ad9d0fc5 -> 4ad9d0fc5 | 4ad9d0fc5`
- `kernels/runtime/src/runtime_internal.hpp`: `68fdac851 -> 050e02ce2 -> be7324487 | be7324487`
- `kernels/runtime/src/runtime_ops.hip`: `90bebcaad -> 90bebcaad -> 94b622ce7 | 60d75c651`
- `kernels/runtime/src/schedule.cpp`: `3b2f08937 -> 56ef62c59 -> 56ef62c59 | 56ef62c59`
- `kernels/runtime/tests/test_runtime.cpp`: `7f6cdc657 -> 7f6cdc657 -> b5fc93ca4 | bb4a629f7`

## 2. Audit of the operator's `REPORT.md`, `trace_400k_branches.py`, and `test_400k_branches.py`

All `b8` and `E:` claims and line numbers in the operator's report checked out against the real files on disk. Every `A:` citation in the operator's report points to physical lines of **A1** (`cand_a_delta_vs_eval11.patch`), not **A2**, because A2 shifted `engine.cpp`, `forward.cpp`, `runtime_internal.hpp`, `runtime_ops.hip`, and `test_runtime.cpp`.

| Claim area | Verdict | Evidence / delta vs A2 |
|---|---|---|
| A1 Engram rollback overlap (`e.arg_host_buf + 64`) | **SUPPORTED on A1; RESOLVED on A2** | A1 read `tok+run.row0` and `valid+run.row0` from `e.arg_host_buf + 64` after greedy head readback ([forward.cpp:1753](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:1753), [forward.cpp:386](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:386)). A2 builds stack arrays `rb_tok`/`rb_valid` from `plan.rows[run.row0 + r]` ([cand_a_v2_delta_vs_eval11.patch:821](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch:821)). |
| Solo long graphs vs multi-run eager | **SUPPORTED** | `graph_eligible()` requires `runs.size() == 1 && e.plan.slots.size() == 1` ([cand_a_v2_delta_vs_eval11.patch:658](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch:658)). No `ffn_graphs` vector exists; FFNs stay in `e.graphs` with `e.ffn_warmed[16]`. |
| 32 graphed attention + 8 eager index + 40 graphed FFN stages for solo long | **SUPPORTED** | Index layers `{2, 8, 14, 20, 24, 28, 32, 36}` force `stage_shape = -1`; remaining 32 non-index layers use `e.long_attn_graphs` (8 rebuild after indexers, 22 reuse with `kv_unpack_reuse=1`, 2 window layers 0 and 1). |
| `131K`-only streaming threshold in `index.hip` | **SUPPORTED** | `select_scores` uses `p.n <= 40960`, `p.n <= 66048 && 5*m >= 20`, `p.n <= 131584 && 10*m >= 60`, or `2*m >= 20` ([cand_a_v2_delta_vs_eval11.patch:115](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch:115)). Both `cr=2` and `cr=1` exceed `131,584` at `409,600` and `524,288`. |
| `524,288` chunk caps and `pool_fit` | **SUPPORTED** | Exact caps match `index_chunk_rows` ([runtime_internal.hpp:243](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_internal.hpp:243)) and `HM_KV_PAGE_SLOTS = 37,701` ([halomesh_engine.h:25](/workspace/HaloMesh-dspine2/kernels/include/halomesh_engine.h:25)). |
| 16-bit streaming winner count safety | **SUPPORTED** | `index.hip:270` static-asserts `waves * HM_TOP_BLOCKS < 65536` (`16 * 2048 = 32,768`), and `above < rank <= 2048` after the 4-pass radix cutoff ([selection.hpp:66](/workspace/HaloMesh-dspine2/kernels/hip/selection.hpp:66)). |
| Missing live physical page silently zeroed in `gather_latent` | **SUPPORTED** | `gather_latent` calls `zero_kv_row` without rejecting `err` when `page >= page_count` ([runtime_ops.hip:1008](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_ops.hip:1008)), unlike `index.hip:120` which rejects `HM_INVALID_ARGUMENT`. |
| `control-plane` suffix limits & DRR cap | **SUPPORTED** | `concurrent_suffix_limit`: `0` (`<6`), `31` wide / `8` narrow (`6..9`), `32` (`>=10`), wide only for 2 to 3 all-decode greedy slots; DRR reservation stays `8` ([cand_a_v2_delta_vs_eval11.patch:1](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch:1)). |
| Citation precision | **Minor note** | All verified `b8` and `E:` refs landed cleanly. the operator's `A:` refs match A1 physical lines, not A2. Also note four details the operator did not call out explicitly (below). |

**Four verified details the operator left unstated:**
1. **Allowed `HALOMESH_MAX_CONTEXT_TOKENS` values:** [main.rs:241](/workspace/HaloMesh-dspine2/control-plane/src/main.rs:241) accepts only `262144`, `524288`, or `1048576` (default `1048576`), so `409,600` runs under a `524288` or `1048576` cap.
2. **Extra MoE `fused_dedup` cliff at `16` vs `17` rows:** [forward.cpp:1251](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:1251) gates fused `hm_topk6_dedup_schedule` on `rows >= 2 && slice.original <= 16`. So rows `17..64` (such as `R=2 M=9`, `R=4 M=9`, `R=8 M=8`) fall back to separate `ops::moe_route` + `hm_moe_decode_dedup`, while rows `>= 65` (`R=8 M=9`, `R=8 M=16`) take `hm_moe_grouped_prefill`.
3. **Per-rank `local_heads` split is layer-rotating:** [math.cpp:34](/workspace/HaloMesh-dspine2/kernels/runtime/src/math.cpp:34) and [loader.cpp:128](/workspace/HaloMesh-dspine2/kernels/runtime/src/loader.cpp:128) give rank `layer % 3` exactly `2` groups (`16` heads) and the other two ranks `3` groups (`24` heads). In `hm_sparse_mla` ([attention.hip:388](/workspace/HaloMesh-dspine2/kernels/hip/attention.hip:388)), `p.m > 16 && p.heads > 16 && p.width >= 256` routes the two 24-head ranks to `launch_attention_prefill` while the 16-head rank stays on `attention_heads<16>`.
4. **A2 `wipe_seq_state` fix:** A2 adds `explicit_bzero(&s.suffix_stats, sizeof(s.suffix_stats))` in `wipe_seq_state` ([cand_a_v2_delta_vs_eval11.patch:524](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch:524)), clearing trim history on sequence scrub (`eval11` introduced `wipe_seq_state` without `suffix_stats`).

## 3. Candidate A v2 Fix Verification

1. **Engram rollback aliasing bug (`forward.cpp`):** **FIXED.**
   - A2 ([cand_a_v2_delta_vs_eval11.patch:821](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch:821)) guards `if (valid_rows > kMaxRows) return HM_ENGINE_E_PROTOCOL;` and copies `plan.rows[run.row0 + r].token_id` and `kind == 0 ? 1 : 0` into stack arrays `rb_tok`/`rb_valid` before calling `eng_hist_rollback`.
   - Regex scan of the patched A2 `forward.cpp` after `target_layers(...)` confirms zero remaining reads of `pos`, `tok`, `erow`, `kind`, or `valid` from `e.arg_host_buf`.
   - **Residual hardening gap (not a live bug):** `kDecodeMetaOff` is still `64` (`(sizeof(DecodeState) + 15u) & ~size_t(15u)`). Greedy head readback still overwrites `e.arg_host_buf + 64` for `H >= 17`, and `verify_sharded_unfiltered_batch` uses `e.arg_host_buf + kMaxRows` (byte `32,768`), which overlaps `64 + 14 * rows` for `rows >= 2337` (`64 + 2337 * 14 = 32,782`). Both happen only after `target_layers` and `check_device_error(e)` have synchronized the stream, so there is no live corruption today, though future reads after `HeadProjection::prepare` would hit the same trap.
   - **Test gap in A2:** `test_cand_a_v2_regressions()` ([cand_a_v2_delta_vs_eval11.patch:1280](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch:1280)) creates unused local `poisoned_tok`/`poisoned_valid` vectors and replays `plan.rows` directly into `eng_hist_rollback` instead of running `forward_execute` end-to-end with a forced rejection.
2. **`k_signal_seq` mirror store (`collectives.cpp`, `runtime_ops.hip`, `engine.cpp`):** **CLEAN.**
   - A2 drops A1's conditional `if (err)` and unconditionally writes `err` (including `0`) to `device_error_mirror` with `__ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM` before `__threadfence_system()` and `__hip_atomic_store(flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)` ([cand_a_v2_delta_vs_eval11.patch:1050](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch:1050)).
   - `sync_producer_impl` passes `device_error` and `device_error_mirror` only when `mirrored != nullptr` (from `check_device_error`), and falls back to `hipStreamSynchronize` + `hipMemcpy` on a 20 ms spin timeout ([cand_a_v2_delta_vs_eval11.patch:316](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch:316)).
   - `device_error_mirror` sits at `reinterpret_cast<uint8_t *>(e.gpu_sync_flag) + 64` (separate 64-byte cache line in the 4096-byte coherent page) and is nulled in `workspace_free` ([cand_a_v2_delta_vs_eval11.patch:545](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch:545)).
   - `hm::reject` uses `atomicCAS(err, 0u, uint32_t(code))` ([common.hpp:41](/workspace/HaloMesh-dspine2/kernels/hip/common.hpp:41)). Stream ordering guarantees prior kernels complete before `k_signal_seq` runs its agent-scope acquire load. Note A2's unit test does not exercise `k_signal_seq`.
3. **Other A2 delta:** `forward.cpp` guards `s->suffix_stats.observe` with `!emitted_tokens.empty()` ([cand_a_v2_delta_vs_eval11.patch:842](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch:842)), and `wipe_seq_state` clears `s.suffix_stats`.

## 4. Verified `409,600` & `524,288` Matrix (`runs in {1, 2, 4, 8}`, `M in {1, 4, 8, 9, 16}`, plus `12`)

### 4.1 Graph eligibility (answers `long_attn_graphs` and `ffn_graphs`)

- **There is no `ffn_graphs` vector.** Both short and long solo FFN stages live in `e.graphs` (`std::size(kDecodeRows) * 2 * kLayers * rc.slots`), gated by `e.ffn_warmed[shape] || e.warmed[shape]`. Non-indexer long attention stages live in `e.long_attn_graphs` (`std::size(kDecodeRows) * kLayers * rc.slots`), gated by `e.long_attn_warmed[shape]`.
- **`runs == 1` (`M = 1..16`, CP off, legal text-only plan, replicated weights):** **32** attention stages use `e.long_attn_graphs`, **40** FFN stages use `e.graphs`, and **8** index stages (`2, 8, 14, 20, 24, 28, 32, 36`) stay eager. Note: for `R=1, M=12/16`, full DSpine2 only supplies 8 drafts + 1 anchor (`M=9`), so wider rows require suffix/other drafts.
- **`runs in {2, 4, 8}` (all multi-stream concurrent decode, even when `T = R * M <= 16`):** **0** `long_attn_graphs` and **0** `e.graphs` FFN stages fire. All 40 attention + 40 FFN stages run eager (joint `k_multi_kv` + `k_multi_window` + `hm_sparse_mla` still batches attention when `AttentionBatch::append` fits, and all requested cases fit: worst `8 x 16` uses `66,680 <= 328,000` KV slots and `327,680 <= 10,485,760` index bytes).

### 4.2 Exact binding budget for `524,288` L20 `63`-row cap (`M=9`, `n = 524,297`, `cr=1`, dense)

| Budget | Formula | Per-row cost | Budget | Row cap |
|---|---|---:|---:|---:|
| `kAttnBatchRows` | fixed | `1` | `4,096` | `4,096` |
| `kSeqPageTableTmpBytes` | `4 * ceil(n * cr / 128)` | `16,388` B | `2,097,152` B (`2 MiB`) | `127` |
| `kIndexLogitsBytes` (**binding**) | `4 * n` | `2,097,188` B | `134,217,728` B (`128 MiB`) | **`63`** |
| `kIndexScratchBytes` | `4 * (2 + words)` | `525,320` B | `37,748,736` B (`36 MiB`) | `71` |

- At `n = 524,288` exactly, `64 * 4 * 524,288 = 134,217,728` bytes (`64` rows fit).
- At `n = 524,297` (`P=524,288, M=9`), `64 * 4 * 524,297 = 134,220,032` bytes (2,304 bytes over `128 MiB`), dropping `cap` from `64` to **`63`**.
- `maxima` workspace check (`forward.cpp:576`): `5 * 63 * ceil(524,297 / 8) = 20,644,470 <= 33,554,432` bytes (`32 MiB`).
- At `524,288`, `M=9` (`cr=1`, `compact=true`, L24/28/32/36): `score_width = 16,384`, so `kSeqPageTableTmpBytes` binds at `cap = 127` (`127 * 16,388 = 2,081,276 <= 2,097,152`).
- At `524,288`, `M=16` (`cr=2`, `n = 262,152`): `kIndexLogitsBytes` binds at `cap = 127` (`127 * 4 * 262,152 = 133,173,216 <= 134,217,728`).
- At `409,600`: L20 `cap = 81`, `cr=2` `cap = 163`, `compact` `cap = 163`.

### 4.3 Multi-stream and solo dispatch summary at `409,600` and `524,288`

| Pos | R | M | Rows (`T`) | Pages (`<=37,701`) | Pool bytes/rank | Graph (`L_attn`/`FFN`) | MoE | `cr=2` index (L2,8,14) | L20 dense (`cr=1`) | Compact (L24,28,32,36) |
|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| 409,600 | 1 | 1 | 1 | 3,201 | 364,657,920 | long (32/40) | persistent | `1:q4:tile+tile` | `1:q4:tile+tile` | `1:q1:reg512` |
| 409,600 | 1 | 4 | 4 | 3,201 | 364,657,920 | long (32/40) | dedup_fused* | `4:q4:tile+tile` | `4:q4:tile+tile` | `4:q4:reg512` |
| 409,600 | 1 | 8 | 8 | 3,201 | 364,657,920 | long (32/40) | dedup_fused* | `8:q8:tile+tile` | `8:q8:tile+tile` | `8:q8:reg512` |
| 409,600 | 1 | 9 | 9 | 3,201 | 364,657,920 | long (32/40) | dedup_fused* | `9:q16:tile+tile` | `9:q16:tile+tile` | `9:q8:reg512` |
| 409,600 | 1 | 16 | 16 | 3,201 | 364,657,920 | long (32/40) | dedup_fused* | `16:q16:stream` | `16:q16:stream` | `16:q8:reg512` |
| 409,600 | 2 | 9 | 18 | 6,402 | 729,315,840 | eager (0/0) | dedup_unfused | `18:q16:stream` | `18:q16:stream` | `18:q16:reg512` |
| 409,600 | 4 | 9 | 36 | 12,804 | 1,458,631,680 | eager (0/0) | dedup_unfused | `36:q16:stream` | `36:q16:stream` | `36:q16:reg512` |
| 409,600 | 8 | 8 | 64 | 25,608 | 2,917,263,360 | eager (0/0) | dedup_unfused | `64:q16:stream` | `64:q16:stream` | `64:q16:reg512` |
| 409,600 | 8 | 9 | 72 | 25,608 | 2,917,263,360 | eager (0/0) | grouped | `72:q16:stream` | `72:q16:stream` | `72:q16:reg512` |
| 409,600 | 8 | 12 | 96 | 25,608 | 2,917,263,360 | eager (0/0) | grouped | `96:q16:stream` | `81:q16:stream,15:q16:stream` | `96:q16:reg512` |
| 409,600 | 8 | 16 | 128 | 25,608 | 2,917,263,360 | eager (0/0) | grouped | `128:q16:stream` | `81:q16:stream,47:q16:stream` | `128:q16:reg512` |
| 524,288 | 1 | 9 | 9 | 4,097 | 466,730,240 | long (32/40) | dedup_fused* | `9:q16:tile+tile` | `9:q16:tile+tile` | `9:q8:reg512` |
| 524,288 | 1 | 16 | 16 | 4,097 | 466,730,240 | long (32/40) | dedup_fused* | `16:q16:stream` | `16:q16:stream` | `16:q8:reg512` |
| 524,288 | 4 | 16 | 64 | 16,388 | 1,866,920,960 | eager (0/0) | dedup_unfused | `64:q16:stream` | **`63:q16:stream,1:q4:tile+tile`** | `64:q16:reg512` |
| 524,288 | 8 | 8 | 64 | 32,776 | 3,733,841,920 | eager (0/0) | dedup_unfused | `64:q16:stream` | **`63:q16:stream,1:q4:tile+tile`** | `64:q16:reg512` |
| 524,288 | 8 | 9 | 72 | 32,776 | 3,733,841,920 | eager (0/0) | grouped | `72:q16:stream` | **`63:q16:stream,9:q16:tile+tile`** | `72:q16:reg512` |
| 524,288 | 8 | 12 | 96 | 32,776 | 3,733,841,920 | eager (0/0) | grouped | `96:q16:stream` | `63:q16:stream,33:q16:stream` | `96:q16:reg512` |
| 524,288 | 8 | 16 | 128 | 32,776 | 3,733,841,920 | eager (0/0) | grouped | **`127:q16:stream,1:q4:tile+tile`** | **`2x63:q16:stream,2:q4:tile+tile`** | **`127:q16:reg512,1:q1:reg512`** |

\*`dedup_fused` requires `e.tier1_fusions || !L.experts_u2_dev`. All other `(R, M)` pairs in `R in {2, 4, 8}`, `M in {1, 4, 8, 9, 16}` at `524,288` fit in 1 chunk and match the `409,600` dispatch rules (`T <= 9` uses `tile+tile`, `10 <= T <= 63` uses `stream`).

### 4.4 Are there any `131K`-only cliffs at `409,600` or `524,288`?

Yes, exactly one: Candidate A's extra `select_scores` streaming cases in [cand_a_v2_delta_vs_eval11.patch:115](/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch:115) (`p.n <= 66,048` for `m >= 4`, `p.n <= 131,584` for `m >= 6`). At both `409,600` and `524,288`, `cr=2` (`n = 204,800..262,152`) and `cr=1` (`n = 409,600..524,304`) are past `131,584`. So any chunk with `m <= 9` (including solo `M in {1, 4, 8, 9}` and the `524,288` greedy tail chunks of size `1`, `2`, or `9`) falls back to two separate tiled `select_pass` calls (`22` launches: `4*(histogram + cutoff) + count_tiles + tile_offsets + scatter_tiles` per pass, no `block_maxima` since `maxima` is supplied) instead of one combined `select_local<512, 0, false, true>` launch. No other `131K` threshold exists in `kernels/hip/`, `kernels/runtime/src/`, or `control-plane/src/`.

## 5. Minimal Fix Spec

1. **Fix 1 (Multi-stream `524,288` chunk-tail cliff, 0 extra VRAM, highest payoff-per-LOC):**
   Balance chunks in `index_queries` ([forward.cpp:549](/workspace/HaloMesh-dspine2/kernels/runtime/src/forward.cpp:549)), matching `head_chunk` ([runtime_internal.hpp:788](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_internal.hpp:788)):
   ```cpp
   const unsigned n_chunks = (count + cap - 1u) / cap;
   const unsigned step = (count + n_chunks - 1u) / n_chunks;
   for (unsigned off = 0; off < count; off += step) {
       const unsigned m = std::min(step, count - off), first = row + off;
       ...
   }
   ```
   Effect at `524,288` (same chunk count, zero extra VRAM, deterministic across all 3 ranks, query rows are independent):
   - L20 `R=8, M=9` (`72`): `[63, 9] -> [36, 36]`, `23 -> 2` selection launches (**-21 launches**).
   - L20 `R=8, M=8` and `R=4, M=16` (`64`): `[63, 1] -> [32, 32]`, `23 -> 2` selection launches (**-21 launches**), avoids `q4` tail.
   - L20 `R=8, M=16` (`128`): `[63, 63, 2] -> [43, 43, 42]`, `24 -> 3` selection launches (**-21 launches**), avoids `q4` tail.
   - `cr=2` `R=8, M=16` (`128`, L2/L8/L14): `[127, 1] -> [64, 64]`, `23 -> 2` selection launches per layer (**-63 launches** across L2/8/14), avoids `q4` tail.
   - `compact` `R=8, M=16` (`128`, L24/28/32/36): `[127, 1] -> [64, 64]`, avoids `q1` tail.
   - Only consider bumping `kIndexLogitsBytes` (`128 MiB -> 144 MiB` to fit 72 rows in 1 chunk) if hardware profiling later proves `1x72` beats `2x36`.

2. **Fix 2 (Hardening, low risk, optional before A2 merge):**
   Move `kDecodeMetaOff` to `8192` (or scope the `pos/tok/erow/kind/valid` pointers to end before `target_layers`), so future code cannot re-introduce aliasing with `arg_host_buf` greedy readback or `arg_host_buf + kMaxRows`. Upgrade `test_cand_a_v2_regressions` to call `forward_execute` end-to-end with forced rejection, and add a host/GPU check covering `k_signal_seq` mirror store and `check_device_error`.

3. **Fix 3 (Latent page-integrity bug, separate from speed):**
   In `gather_latent` ([runtime_ops.hip:1008](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_ops.hip:1008)) and `k_attn_kv_build_batch` ([runtime_ops.hip:1443](/workspace/HaloMesh-dspine2/kernels/runtime/src/runtime_ops.hip:1443)), reject missing live physical pages (`page >= page_count`) for valid non-padded selected picks while keeping padding (`-1`) and unused deferred dense rows masked.

4. **Do NOT do without further design/measurement:**
   - Do **not** remove `runs.size() == 1 && e.plan.slots.size() == 1` from `graph_eligible()`: `DecodeState` only holds one ring, one page table, and one picks pointer. Multi-stream graph capture needs a multi-run device descriptor or an isolated FFN-only graph cache keyed by total rows, layer, fabric slot, and captured layout inputs.
   - Do **not** raise the `131,584` threshold in `index.hip` to `524,288` for `m <= 9` without an A/B GPU benchmark on Strix Halo, because streaming reads logits repeatedly and uses only `2 * m` workgroups.

## 6. Verification Performed and Gaps

**Verified (CPU 7 pinned: `ulimit -v 524288 && nice -n 19 ionice -c 3 taskset -c 7`):**
- the operator suite: `python3 -B -m unittest -v test_400k_branches.py` in [/workspace/HaloMesh-DSpine-study-20261228/lab/a06-deepseek-400k-graph-coverage](/workspace/HaloMesh-DSpine-study-20261228/lab/a06-deepseek-400k-graph-coverage): **Ran 8 tests in 0.005s, OK**.
- New independent suite: `python3 -B -m unittest -v work/lh-a06-verified/test_verified_400k.py`: **Ran 7 tests in 0.008s, OK** (covers patch digests + git blob IDs, A1 vs A2 rollback/mirror deltas, absence of `ffn_graphs` and multi-stream bypass, `131K` cliff, `524,288` `63`-row binding budget and greedy-vs-balanced splits, balanced chunk stream preservation across the full matrix, KV pool bytes, MoE `16/17` and `65` cliffs, `local_heads` 16/24 split, `HALOMESH_MAX_CONTEXT_TOKENS` allowlist, and 16-bit tie-count bound).
- Direct source verification of `b8`, `E`, `A1`, and `A2` blob chains in memory with zero writes to `HaloMesh-dspine2`, `cand-a*`, or the operator's directory.

**Not verified (prohibited on this CPU-only audit):**
- No `hipcc` compilation, no `runtime_tests` binary rebuild/run, no GPU graph capture/replay, no `ssh`/`scp`/cluster deploy, no numerical parity or tok/s/TTFT measurements.

## Action Queue (In Exact Order)

1. **Apply Fix 1 (`index_queries` balanced chunking) and optional Fix 2 (`kDecodeMetaOff` hardening + real end-to-end rollback/mirror tests) on top of Candidate A v2** (`9e851b3f...`). Wait until done before running the single combined build/test pass so we avoid double review.
[Local workflow details omitted.]
3. **Cross-compile `hipcc` build + run `runtime_tests` + paired A/B GPU bench at `409,600` (with `HALOMESH_MAX_CONTEXT_TOKENS=524288` or `1048576`) and `524,288` for `R in {1, 2, 4, 8}`, `M in {1, 4, 8, 9, 16}`** on dev/test hardware, measuring TTFT, decode tok/s (solo/aggregate/slowest/ITL p99), cold prefill tok/s, and exact greedy+sampled parity. Separately benchmark whether extending `select_scores` `combined` past `131,584` helps solo `M=1..9` at `409K`/`524K`. Blocked on step 2.
