# `do_ffn` dispatch proposal for wide-dedup MoE (HALO-28)

Status: **proposal only — zero shared runtime/kernel edits made by HALO-28.** This document is self-reviewed against the installed source anchors cited below and the Rias (HALO-7) correction of 2026-12-31T04:27:59Z; it has not yet been reviewed or approved by Lucy (HALO-8), Zero Two (HALO-5), or Rias. All line numbers refer to the installed release snapshot `1f4fec33` (release `e8c43d42`) in worktree branch `halo28/wide-dedup` (base `898fd0d2`).

The companion prototype (`dedup_wide.hip`) is validated on dev: clean gfx1151 build, `audit_isa.py` PASS (0 spills/scratch/FP64/cooperative), ISA dataflow PASS, host oracle 28/28 PASS. This proposal describes the smallest dispatch/workspace change that would connect it.

## 1. Decision summary

| Case | Current | Proposed |
|---|---|---|
| Prefill, image rows (`n_image_rows > 0`), or any slice with `rows > kSpecBatchRows (576)` | Grouped WMMA at `slice.original >= grouped_min (65)`, otherwise dedup/m1 | **Unchanged** (grouped / legacy dedup). `grouped_min=65` stays for prefill and image rows. |
| Text decode/verify `rows == 1` | `hm_moe_persistent_fast[_route][_u2]` | **Unchanged** (m=1 reference). |
| Text decode/verify `2 <= rows <= 16` | Fused dedup (`hm_topk6_dedup_schedule[_u2]`) when eligible, else `hm_moe_decode_dedup[_u2]` | **Unchanged** (already row-invariant dedup arithmetic; no grouped boundary). |
| Text decode/verify `17 <= rows <= 576`, supported geometry/shared format | Grouped for `slice.original >= 65`; 64-row dedup chunks for `17..64` | **One `hm_moe_decode_dedup_wide[_u2]` launch for the whole step** (`m=rows`, no 64-row chunking), after existing `ops::moe_route`. |
| Text decode/verify `17..576` with native BF16 shared expert, unsupported geometry/topk, or invalid scratch | Existing path | **Fallback** to existing grouped/dedup path; wide is never called silently with unsupported inputs. |

Key points:

- Keep `kDedupChunkRows = 64` for legacy dedup and draft MoE chunking; add `kDedupChunkJobs = 64` as the wide slab job cap.
- Keep existing `hm_moe_decode_dedup[_u2]` symbols and M≤64 behavior unchanged for compatibility.
- Keep router math, `expert_order`, route bits, expert format, and reduce order untouched. Wide consumes the same `gate_ids`/`gate_routes` bits.
- Do **not** route prefill or image rows through wide; do not change grouped arithmetic.
- Verify-width path correction (Rias): verify width is produced by the engine `draft_cap`/`spec_verify_plan` path, not by `MAX_VERIFY_TOKENS_PER_SLOT=8` (see §2.3). Wide dispatch must therefore handle M up to `kSpecBatchRows=576`; do not rely on lifting the scheduler constant.

## 2. Source facts and anchors

### 2.1 Current `do_ffn` dispatch

`kernels/runtime/src/forward.cpp:1198-1375` (`do_ffn`):

- `forward.cpp:1228`: `if (slice.original >= e.grouped_min)` → grouped WMMA path (loops `r0` in `kMoeGroupedMaxRows=4096` chunks, passes `cnt` rows per launch). `grouped_min` defaults to `65` (`runtime_internal.hpp:1284`; env `HALOMESH_MOE_GROUPED_MIN_M` clamped 17..4096 at `engine.cpp:738`).
- `forward.cpp:1268-1271`:
  - `fused_dedup = (e.tier1_fusions || !L.experts_u2_dev) && !e.plan.n_image_rows && rows >= 2 && slice.original <= 16;`
  - `fused_m1 = e.tier1_fusions && !e.plan.n_image_rows && rows == 1 && slice.original == 1;`
- `forward.cpp:1272-1274`: if neither fused flag is set, call `ops::moe_route(logits, L.gate_bias_all, L.gate_bias_vl_all, e.row_kind_dev+base, rows, experts, topk, e.gate_ids, e.gate_routes)` once for the slice. For `rows >= 17` or image rows, routes are already precomputed here before the tile loop.
- `forward.cpp:1276-1293`: chunk loop `auto tile = slice.tile(r0, kDedupChunkRows)` with `kDedupChunkRows = 64` (`runtime_internal.hpp:205`); `cnt = min(tile.original - tile.offset, rows - r0)`. If `tile.original > 1`, calls fused dedup or `hm_moe_decode_dedup[_u2]` with `md.m = cnt`; otherwise calls m=1 `hm_moe_persistent_fast[_route][_u2]` (`forward.cpp:1296-1322`).
- `ProjectionSlice` (`runtime_internal.hpp:1602-1613`): `tile(begin,width)` returns `{min(width, original - pos/width*width), pos%width}`. For decode/verify slots (`slot.kind != 1`), `prompt_shape` (`runtime_internal.hpp:1645-1655`) falls back to `{batch.count, base-batch.start}`, so `slice.original` is the decode/verify batch row count and `slice.offset` is the span offset. This is why a 65-row decode/verify batch currently enters grouped via `slice.original >= 65` even though its rows are live decode/verify rows.
- `runtime_internal.hpp:90-92`: `kSpecBatchRows = 576`, `kSpecMaxDrafts = 512`, `kSpecMaxRows = 513`; `runtime_internal.hpp:204-205`: `kMoeGroupedMaxRows = kAttnBatchRows (4096)`, `kDedupChunkRows = 64`.

### 2.2 Workspace scratch today

`kernels/runtime/src/workspace.cpp:40-45,74,169-170`:

- `grouped = hm_moe_grouped_scratch_bytes(kMoeGroupedMaxRows=4096, kHidden=5120, kMoeInter/3=768, kExperts=384)` = **298,579,460 B** per lane (`linear.hip:1447-1453`; `tile_capacity(4096,384)=1152`, `sizeof(ExpertTile)=12`). Region is padded to 256 B (`298,579,712 B`) and duplicated for dual ping-pong lanes (`workspace.cpp:74`).
- `target`/`draft` dedup scratch = `hm_moe_decode_dedup_scratch_bytes(kDedupChunkRows=64, ...)`; `scratch(&Engine::moe_dedup_scratch, max(target,draft))` allocates one padded copy per lane (`workspace.cpp:34-38,169-170`), and binding sets `lane->moe_dedup_bytes = max(target,draft)` (`workspace.cpp:176-183`).
- Wide scratch at M=576: `54,155,984 B` per lane (formula in `README.md`), 18.1% of grouped's 298,579,460 B.

### 2.3 Verify-width path — Rias correction

Rias (HALO-7) correction, 2026-12-31T04:27:59Z: **`MAX_VERIFY_TOKENS_PER_SLOT=8` only governs the DrrPlanner; it is not the engine verify width.** The actual path:

- `control-plane/src/ffi.rs:3147-3148` and `3318-3319`: gateway submits active decode slots with `token_count = 1`, `kind = HM_STEP_KIND_DECODE`, `flags = HM_STEP_FLAG_EMIT`.
- `kernels/runtime/src/engine.cpp:1220-1258` (`batch_draft_counts`): for eligible decode slots (`kind == 0`, `token_count == 1`, `flags & 1`), computes `count = min(s->available_drafts(), s->draft_cap(active, e.adaptive, e.spec_max_active, e.spec_multi_k))`, calls `spec_verify_plan(count, pending_drafts, processed, emitted, sp.max_tokens)`, records `DraftQuota`, sets `counts[i] = 1`, then `allocate_drafts(..., kSpecBatchRows - prefill - decodes)` and `counts[i] += granted`. So total verify rows are bounded by `kSpecBatchRows=576` and per-slot/step by pending drafts and `draft_cap`.
- `kernels/runtime/src/runtime_internal.hpp:553-570` (`draft_cap`): returns `kSpecMaxDrafts = 512` when `!adaptive || active <= 1` (solo) or `suffix_hit && active <= max_active`; otherwise suffix-hit active > max_active gives 16, active > max_active gives 0, learned drafts use `min(kMaxDraftBlock, multi_k)` with backoff/EMA rules.
- `control-plane/src/scheduler.rs:34-36,502`: `MAX_VERIFY_TOKENS_PER_SLOT=8`, `MAX_SPEC_K=8`, and `verify_cap = spec_max_k.min(MAX_VERIFY_TOKENS_PER_SLOT)` are DrrPlanner admission hints/lead-fairness caps only.
- ABI: `kernels/include/halomesh_engine.h:48` allows `token_count <= 512` for verify slots (`uint16_t token_count; /* decode: 1; prefill: <= 8192; verify: <= 512 */`).
- Consequence: solo verify can reach `512 drafts + 1 anchor = 513` rows (`kSpecMaxRows=513`), and multi-slot batches can fill up to `kSpecBatchRows=576` rows. M=576 is reachable in a multi-slot batch (e.g., 64 active decodes + 512 granted drafts) or by a kernel-level harness; M=513 is reachable solo with 512 pending drafts. Do not rely on lifting `MAX_VERIFY_TOKENS_PER_SLOT` to unlock verify width, and do not couple wide dispatch to that constant.

### 2.4 Draft MoE is not part of phase 1

- `kernels/runtime/src/spec.cpp:325-355` (`mtp_moe_top3`): routes with `ops::moe_route` then calls `hm_moe_decode_dedup` in `kDedupChunkRows=64` chunks.
- `kernels/runtime/src/spec.cpp:725-755` (`draft_moe`): passes native BF16 shared expert `bf(l.sh_w1), bf(l.sh_w3), bf(l.sh_w2)` to `hm_moe_decode_dedup`. The wide prototype rejects native BF16 shared matrices (`HM_INVALID_ARGUMENT`) and only covers raw FP8 shared.
- `kernels/runtime/src/dspine2.cpp:70-105`: DSpine2 draft MoE also chunks dedup at 64 rows (S8 = 64 rows = one chunk; >8 slots up to 128 rows = two chunks).
- Recommendation: keep draft MoE on the existing dedup chunk path in phase 1. A follow-up may switch draft MoE to wide after native BF16 shared support is added and tested; do not make the target/verify dispatch depend on it.

## 3. Proposed API (eventual shared-header edits; not made here)

In `kernels/runtime/src/runtime_internal.hpp` next to `kDedupChunkRows = 64` (`:205`):

```cpp
constexpr uint32_t kDedupChunkJobs = 64; // wide-dedup slab job cap (HALO-28)
```

In `kernels/include/halomesh_kernels.h` after the existing dedup declarations (`:173-175`), add the wide declarations mirroring the validated prototype `tools/wide-dedup/dedup_wide.h`:

```cpp
size_t hm_moe_decode_dedup_wide_scratch_bytes(uint32_t m, uint32_t k, uint32_t hidden,
                                              uint32_t experts, uint32_t topk);
hm_status_t hm_moe_decode_dedup_wide(hm_context, hm_moe_dedup);
hm_status_t hm_moe_decode_dedup_wide_u2(hm_context, hm_moe_dedup_u2);
```

Semantics and limits (enforced by the prototype):

- `2 <= m <= kSpecBatchRows (576)`, `topk == 6`, `6 <= experts <= 384` (production `kExperts`), `k`/`hidden` multiples of 32 up to 65536; otherwise scratch query returns 0 and launch returns `HM_INVALID_ARGUMENT`.
- Reuses the existing `hm_moe_dedup` / `hm_moe_dedup_u2` structs; no new struct ABI needed. `scratch_bytes` must be at least the wide scratch query; scratch and input/weights/ids/routes/y must be 16-byte/4-byte aligned as in the existing dedup launch.
- Rejects native BF16 shared matrices (`shared_w1_bf16 || shared_w3_bf16 || shared_w2_bf16`), duplicate/out-of-range expert IDs, non-finite routes, and invalid expert descriptors.
- `m=1` is rejected by wide (existing `hm_moe_persistent_fast` remains the m=1 reference); `m>576` returns 0 from scratch query.
- Existing `hm_moe_decode_dedup[_u2]` symbols, behavior, and M≤64 scratch sizing stay unchanged for compatibility and fallback.

## 4. Proposed `do_ffn` dispatch (diff sketch)

Recommendation: pass an explicit decode/verify signal into `do_ffn` rather than inferring from `slice.original >= grouped_min` (which is also used by prefill). A minimal explicit predicate is:

```cpp
// Caller-side (target_stage / do_ffn call at forward.cpp:1456):
// true when this batch is a text decode or speculative verify step:
//   - no image rows (e.plan.n_image_rows == 0)
//   - every live plan slot is decode kind (slot.kind == 0)
//   - batch is not a prefill block (slice.original from prompt_shape is the
//     decode/verify batch count fallback, not a prompt slice)
// If a single boolean cannot be threaded through, compute the same predicate
// in do_ffn from e.plan and slice; do not use `rows >= 2` alone because
// prefill can also have small slices.
```

Inside `do_ffn` after routing setup and before the grouped branch (`forward.cpp:1228`), the sketch is:

```cpp
const bool decode_verify = /* explicit flag from caller, or predicate above */;
const bool wide_shape = experts == kExperts && topk == kTopK;
const size_t wide_bytes = wide_shape
    ? hm_moe_decode_dedup_wide_scratch_bytes(rows, kHidden, kMoeInter/3, experts, topk)
    : 0;
const bool wide_native_shared = L.shared_w1_bf16 || L.shared_w3_bf16 || L.shared_w2_bf16;
// Phase 1: wide handles 17..576; <=16 stays on the already-invariant fused/dedup path.
const bool wide_step = decode_verify && !e.plan.n_image_rows &&
                       rows == slice.original && rows >= 17 &&
                       rows <= kSpecBatchRows && wide_shape && !wide_native_shared &&
                       wide_bytes != 0 && e.moe_wide_dedup_enabled;
```

Routing: `ops::moe_route` must have populated `e.gate_ids`/`e.gate_routes` for `wide_step`. In the existing preamble (`forward.cpp:1268-1274`), exclude wide rows from `fused_dedup` so the `!fused_dedup && !fused_m1` branch calls `ops::moe_route`:

```cpp
const bool fused_dedup = !wide_step && (e.tier1_fusions || !L.experts_u2_dev) &&
                         !e.plan.n_image_rows && rows >= 2 && slice.original <= 16;
// fused_m1 unchanged; for wide_step (rows >= 17) both fused flags are false,
// so ops::moe_route runs once before dispatch, exactly as today for rows >= 17.
```

Dispatch order:

```cpp
if (wide_step) {
    hm_moe_dedup md{x_norm, L.experts_dev, nullptr, nullptr, nullptr,
                    e.gate_ids, e.gate_routes,
                    e.moe_dedup_wide_scratch, e.moe_dedup_wide_bytes,
                    partial, rows, kHidden, kMoeInter/3, experts, topk};
    auto rc = L.experts_u2_dev
        ? hm_moe_decode_dedup_wide_u2(ctx, {md, L.experts_u2_dev})
        : hm_moe_decode_dedup_wide(ctx, md);
    if (rc != HM_OK) return HM_ENGINE_E_HIP;
} else if (slice.original >= e.grouped_min) {
    /* existing grouped path, unchanged, including image/prefill fallback */
} else {
    /* existing chunk loop (kDedupChunkRows=64) and m=1 persistent_fast, unchanged */
}
```

Important details:

- **No 64-row chunking for wide**: `wide_step` launches once with `m = rows`; the wide kernel itself splits experts into `ceil(c_e/64)` slabs. `kDedupChunkRows=64` remains only in the legacy/fused/draft paths.
- **`rows == slice.original` guard**: if `do_ffn` is called for a span with fewer live rows than the batch slice (`yoco.spans`), fall back to the existing path rather than silently changing row-count behavior. For ordinary decode/verify `slice.original == batch.count` and `rows == batch.count`.
- **M=2..16**: stay on existing fused dedup/dedup; that path already matches the m=1 reference per row (HALO-19 oracle) and has no grouped boundary. If desired later, a fused-route wide variant could cover 2..16 too; not required for phase 1.
- **M=1**: unchanged `hm_moe_persistent_fast[_route][_u2]` reference; wide rejects `m<2`.
- **Kill switch / A/B**: add a boolean engine flag (e.g., `moe_wide_dedup_enabled`, env-gated `HALOMESH_MOE_WIDE_DEDUP`, default off until Akame parity passes, then default on). When off, existing behavior at `slice.original >= grouped_min` (grouped) is preserved. Also keep `HALOMESH_MOE_GROUPED_MIN_M` behavior for prefill/image rows.
- **Native BF16 shared expert**: `wide_step` is false → existing path (grouped at M≥65, dedup at M≤64). This covers `draft_moe` and any MTP/shared-BF16 configuration without altering arithmetic.
- **Unsupported geometry**: if `experts != kExperts` or `topk != kTopK` or `wide_bytes == 0` or alignment fails, `wide_step` is false → existing path. (Prototype enforces topk=6, experts≤384; production is `kExperts=384`, `kTopK=6`.)
- **Image rows**: `wide_step` is false → existing grouped path (`bias_vl` routing via `ops::moe_route` remains untouched).
- **Prefill**: `decode_verify` is false → existing grouped branch and `grouped_min=65` semantics unchanged.
- **Route bits**: for wide, `ops::moe_route` is called with the same arguments as the existing non-fused path (`forward.cpp:1272-1274`), including `e.row_kind_dev + base`, `rows`, `experts`, `topk`; wide consumes `e.gate_ids`/`e.gate_routes` without re-routing or rounding. For M=2..16 fused dedup keeps its existing fused route path.

## 5. Workspace / scratch changes

In `kernels/runtime/src/workspace.cpp` (and `Engine` fields near `runtime_internal.hpp:1146-1149`):

Option A — **dedicated wide scratch (recommended for first integration)**:

```cpp
const size_t wide = hm_moe_decode_dedup_wide_scratch_bytes(
    kSpecBatchRows, kHidden, kMoeInter/3, kExperts, kTopK); // 54,155,984 B
if (!grouped || !target || !draft || !wide) return {};
// after existing moe_dedup_scratch:
scratch(&Engine::moe_dedup_wide_scratch, wide); // 2 padded copies when dual
// binding loop:
lane->moe_dedup_wide_bytes = wide;
```

- Adds `54,155,984 B` (~51.7 MiB) per lane, `~103.4 MiB` for two ping-pong lanes; trivial against the existing grouped region and unified memory, and keeps lifetimes independent.
- Do not change `e.moe_dedup_bytes` semantics (legacy 64-row dedup + draft MoE); set the wide `md.scratch_bytes` from `e.moe_dedup_wide_bytes`.
- Validate `wide` at workspace layout time; fail closed if 0.

Option B — **alias the per-lane grouped region for decode/verify**:

- Wide bytes (54,155,984 B) fit inside grouped bytes (298,579,460 B) per lane, and grouped and wide are not used in the same lane at the same time (grouped is only prefill/image/M>576; wide is decode/verify). However, the existing grouped region uses a custom dual-lane offset (`size.grouped`), so aliasing requires binding `moe_dedup_wide_scratch` to each lane's grouped base (`e.moe_grouped_scratch` / `lane_b->moe_grouped_scratch`) and proving no overlap in the engine schedule (including dual-lane pipelining and capture paths).
- Zero added peak bytes, but higher coupling/risk. Recommend Option A first; revisit Option B only if memory budget demands it.

## 6. Tests and rollout

Dev tests to add with the eventual integration (no shared edits now):

1. **Dispatch table tests** (host or mockable `do_ffn` selection): M=1 → persistent_fast; M=2..16 → existing fused/dedup; M=17..64 → wide (one launch, no chunk loop); M=65..576 → wide, never grouped; M>576/prefill/image/native BF16 shared/unsupported geometry → existing fallback.
2. **Scratch tests**: `hm_moe_decode_dedup_wide_scratch_bytes` returns 0 for m=0,1,577, topk≠6, experts>384, bad k/hidden; exact values M=2/64/65/576; workspace layout fits and preserves dual-lane offsets; `moe_dedup_bytes` legacy value unchanged.
3. **Kernel/ISA**: rerun `audit_isa.py -v gfx1151` on the integrated library (0 spills/scratch/FP64/cooperative) and `verify_wide_dataflow.py` on the full disassembly; verify wide kernel has 0 WMMA/BPERMUTE/BFI.
4. **Host oracle**: existing 28/28 suite plus dispatch-selection checks; per-row bit equality across M=1..576 and slab/job permutations.
5. **Silicon parity**: Akame test per `akame-silicon-parity-spec.md` before enabling wide by default. Gate: all M rows bit-identical to m=1 reference, router bits equal, greedy tokens identical, M=65 no longer hits grouped; fallback cases still use existing paths.
6. **Rollout**: env/flag default off for first build; Akame parity PASS; enable by default for text decode/verify M=17..576; keep fallback and kill switch for A/B and rollback. Draft MoE stays legacy in phase 1.

## 7. Risks and open decisions

- **Register pressure**: `dedup_wide_project<First,routed,64>` is 133 VGPR/107 SGPR (raw) and 140/107 (U2) with zero spills; `Limit=128` spilled 72 SGPR and is rejected. Do not add per-job state without re-running the ISA audit.
- **Scratch lifetime/dual lanes**: dedicated wide region is safest; alias requires explicit proof for both ping-pong lanes and graph capture.
- **Fused routing vs `ops::moe_route`**: wide uses `ops::moe_route` (same `route_row<false>` math) for rows ≥17; verify bitwise router output matches fused routing in host oracle/silicon tests. Do not reimplement routing inside the wide kernel.
- **Span/slice guard**: `rows == slice.original` prevents mis-dispatch on partitioned spans; if a future schedule needs wide for spans with `rows < slice.original`, the wide scratch row count and output offsets must be rebased explicitly.
- **M=576 reachability**: `kSpecMaxRows=513` solo; M=576 requires a multi-slot batch or kernel-level harness. Dispatch supports up to `kSpecBatchRows=576` regardless.
- **Open decisions for Lucy/Zero Two**: explicit flag vs in-function predicate; dedicated wide scratch vs grouped alias; flag/env name and default; whether phase 2 routes M=2..16 through wide; whether draft MoE wide + native BF16 shared support is pursued.

## 8. Review status

Self-review against installed sources completed:

- `forward.cpp:1198-1375` (`do_ffn`, grouped branch `:1228`, fused flags `:1268-1271`, route call `:1272-1274`, tile loop `:1276-1293`, m=1 `:1296-1322`)
- `runtime_internal.hpp:90-92,204-205,553-570,1284,1602-1613,1645-1655`
- `workspace.cpp:22-45,74,169-183`
- `engine.cpp:738,1220-1258` (`grouped_min` env, `batch_draft_counts`)
- `spec.cpp:325-355,725-755`; `dspine2.cpp:70-105`
- `control-plane/src/scheduler.rs:34-36,502`; `control-plane/src/ffi.rs:3147-3148,3318-3319`
- `kernels/include/halomesh_kernels.h:152-175`; `kernels/include/halomesh_engine.h:48`; `linear.hip:1447-1453`
- Rias correction of 2026-12-31T04:27:59Z incorporated in §2.3 and §7.

Pending review/approval: Lucy (HALO-8) runtime ownership, Zero Two (HALO-5), Rias (HALO-7). No shared file was edited by HALO-28.
