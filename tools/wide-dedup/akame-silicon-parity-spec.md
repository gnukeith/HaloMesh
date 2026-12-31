# Akame silicon parity spec — HALO-28 wide-dedup MoE (gfx1151)

Status: **specification only.** HALO-28 ran no GPU or cluster job. Only Akame (HALO-6) and her ops specialist may touch the three Strix Halo desktops, under exclusive custody preflight through restoration. This parity test is a **correctness gate**, separate from the HALO-19 traffic/performance run; it makes no speedup claim.

Frozen prototype: worktree branch `halo28/wide-dedup`, commit and `SHA256SUMS` in `~/.local/share/halomesh/artifacts/HALO-28/`; sources `tools/wide-dedup/{dedup_wide.hip,dedup_wide.h,wide_dedup_helpers.hpp,wide_dedup_oracle.cpp,verify_wide_dataflow.py}`. Dev evidence: clean gfx1151 build, `audit_isa.py -v gfx1151` PASS (0 spills/scratch/FP64/cooperative), `verify_wide_dataflow.py` PASS, host oracle 28/28 PASS.

## 1. Goal and pass criteria

Prove on gfx1151 silicon that the wide-dedup kernel (and its eventual `do_ffn` dispatch) is **bit-identical per row** to the m=1 `persistent_fast` reference for every M in the required set, while preserving router bits, greedy tokens, and the strict live-row schedule.

**PASS** requires all of:

1. Kernel-level (standalone or integrated) for every required M and fixture: wide routed/shared partials and outputs are byte-for-byte identical (`memcmp`, zero tolerance) to the m=1 reference for every row; U2 wide is byte-identical to the U2 m=1 reference; installed dedup at M≤64 (where run) matches wide and m=1 reference.
2. Router `ids` and `routes` bits are identical between wide and the reference, and match the host router model (`route_row<false>`); non-finite/duplicate/out-of-range inputs are rejected.
3. Schedule invariants hold for every M: `jobs_total == 6*M`, every expert has `ceil(c_e/64)` slabs with `1 <= count <= 64`, slab union covers all `6*M` live jobs exactly once, no dummy/padding jobs, slab count ≤438.
4. M=65 (and all M=65..576 text decode/verify) executes wide, **not grouped**; M=1 executes `persistent_fast`; fallback cases (native BF16 shared, image rows, prefill, unsupported geometry, M>576) stay on the existing path.
5. Engine-level: fixed greedy decode/verify runs across the M set emit identical token IDs to the anchor-only m=1 run, with bit-identical per-layer FFN/router boundaries where captured.
6. Safety/evidence bundle complete and node restored.

**FAIL** on any bit mismatch, wrong kernel path, missing/malformed schedule invariant, launch error/hang, or fallback not taken. Stop at the first failure and preserve first-mismatch evidence.

## 2. Verify-width path — Rias correction

Rias (HALO-7) correction of 2026-12-31T04:27:59Z: **`MAX_VERIFY_TOKENS_PER_SLOT=8` only governs the DrrPlanner (`control-plane/src/scheduler.rs:34-36,502`). It is not the engine verify width and must not be lifted as a prerequisite for this test.**

Actual path:

- `control-plane/src/ffi.rs:3147-3148,3318-3319`: gateway submits active decode slots with `token_count=1`, `kind=HM_STEP_KIND_DECODE`, `flags=EMIT`.
- `kernels/runtime/src/engine.cpp:1220-1258` (`batch_draft_counts`): expands each eligible slot with `draft_cap(active, adaptive, spec_max_active, spec_multi_k)` (`runtime_internal.hpp:553-570`) and `spec_verify_plan(...)`, then allocates drafts within `kSpecBatchRows=576`; `counts[i] = 1 + granted`.
- Solo (`active <= 1`) or `!adaptive`: `draft_cap` returns `kSpecMaxDrafts=512`; `kSpecMaxRows=513` = 512 drafts + 1 anchor. Multi-slot batches can fill up to `kSpecBatchRows=576` rows (e.g., 64 active decode slots + 512 granted drafts).
- ABI `kernels/include/halomesh_engine.h:48`: verify `token_count <= 512`; prefill `<= 8192`.

Test consequences:

- **Kernel-level harness** can and must test every M in the required set directly through `hm_moe_decode_dedup_wide[_u2]` (M=2..576) and the m=1 reference; it does not depend on gateway caps.
- **Engine-level harness** should exercise reachable M values through the `draft_cap`/`spec_verify_plan` path (fixed pending drafts / multiple active slots), not by editing `MAX_VERIFY_TOKENS_PER_SLOT`. M=513 is reachable solo with 512 pending drafts; M=576 requires a multi-slot fixture (or can be covered by kernel-level only if custody configuration cannot construct 576 live rows — record which M were engine-exercised).
- Do not change scheduler constants or production defaults for this test.

## 3. Required M set and geometries

Required M set (11 values): **{1, 8, 16, 40, 64, 65, 72, 136, 264, 513, 576}**.

- M=1: verify existing `persistent_fast[_route][_u2]` path unchanged and bitwise equal to the reference; verify wide rejects M=1 (`HM_INVALID_ARGUMENT` / scratch query 0).
- M=2..576: wide kernel-level comparisons. M=8/16/40/64 exercise the installed dedup band and the phase-1 wide band (17..64); M=65/72/136/264/513/576 exercise slab splitting and the removed 64/65 boundary.
- Note: under the phase-1 dispatch proposal, engine-level M=2..16 may remain on the existing fused dedup path; kernel-level wide tests still cover M=8/16/40/64 directly. If integration routes 2..16 through wide, update the expected path trace accordingly; parity requirements do not change.

Geometries:

| Geometry | k | hidden | experts | topk | Use |
|---|---:|---:|---:|---:|---|
| G-small | 1024 | 256 | 16 | 6 | Lane-complete (`k/32=32`, `hidden/32=8`), small procedural weights (~6 MB), full M set including 576. |
| G-real | 5120 | 768 | 384 | 6 | Production shape (`k/32=160`, `hidden/32=24`, experts=384); required spot/full M set using existing node model weights read-only or deterministic device-generated procedural weights (no downloads, no weight modification). |

If G-real full M set is too slow for one custody window, run at minimum M={1,8,65,72,136,264,513,576} on G-real and the full M set on G-small; record any skipped combinations explicitly as not-exercised (not PASS).

## 4. Fixtures

All fixtures are deterministic, synthetic, and documented; no prompts, user data, or copied model weights leave the node.

1. **Formats**: (a) raw FP8 routed + raw FP8 shared (`expert[experts]`); (b) U2 routed (`hm_moe_dedup_u2`) + raw FP8 shared. Native BF16 shared matrices are a separate rejection/fallback test (wide must return `HM_INVALID_ARGUMENT`; engine must fall back to existing path without changing bits).
2. **Weights**: G-small procedural weights generated from fixed seed `0x48414c4f3238` (document the generator in the harness; reproduce the oracle's procedural E4M3/MXFP4/U2 encodings and scales, including scale edge values and finite/NaN decode rejection cases). G-real uses the node's installed model weights read-only (preferred) or the same deterministic generator; record which.
3. **Activations / logits / routes**:
   - Router fixture: fixed gate logits and bias (finite, deterministic) producing 6 distinct in-range experts per row; dump `ids`/`routes` bits. Include non-finite/duplicate/out-of-range negative fixtures that must be rejected by the schedule builder (no output).
   - Forced-hot fixture: designated expert appears in every row's top-6 so `c_e = M` for M in the set; exercises `ceil(M/64)` slabs (2 at M=65, 2 at 72, 3 at 136, 5 at 264, 9 at 513 and 576).
   - Boundary fixture: expert counts crossing slab boundaries: `c_e ∈ {63, 64, 65, 66, 128, 129}` using valid distinct top-6 rows (e.g., M=65/66/128/129), verifying `ceil(c_e/64)` and no dummy jobs.
   - Uniform/spread fixture: routes spread across experts, mixed shared/routed load.
4. **M=1 reference**: run installed `hm_moe_persistent_fast[_route][_u2]` per row independently to produce the per-row reference output for M>1 comparisons (do not use wide at M=1; it rejects M<2). If a reference kernel is unavailable for a format, record as blocked rather than substituting an unverified reference.

Record SHA-256 of every fixture buffer (or generator seed + parameters + buffer hashes) in the evidence bundle.

## 5. Test levels and comparisons

### A. Kernel-level parity harness (required; all M in §3)

Calls the frozen wide library/entry points:

- `hm_moe_decode_dedup_wide_scratch_bytes(m, k, hidden, experts, topk)` — assert exact values M=2 `209,168`, M=64 `6,036,176`, M=65 `6,130,160`, M=576 `54,155,984` for G-real; assert 0 for m=0/1/577, topk≠6, experts>384, bad k/hidden.
- `hm_moe_decode_dedup_wide(hm_context, hm_moe_dedup)` / `hm_moe_decode_dedup_wide_u2(hm_context, hm_moe_dedup_u2)` — allocate aligned scratch (`>=` queried bytes), run schedule+quant/project/reduce; dump raw `y`, and `partial`/`mid`/schedule buffers when exposed by the harness.
- Reference: `hm_moe_persistent_fast[_u2]` m=1 per row; installed `hm_moe_decode_dedup[_u2]` for M≤64 where available.

Checks per (M, geometry, fixture, format):

| Check | Method | Pass rule |
|---|---|---|
| Schedule invariants | Dump `WideSchedule`: `count`, `jobs_total`, `order[0..M)`, `counts[0..experts]`, `jobs[0..6M)`, `slabs[0..count)`; validate against live ids. | `jobs_total=6M`; `order` bits equal `expert_order`; per-expert slabs `ceil(c_e/64)`; `1<=count<=64`; slab union covers all jobs exactly once; no dummy jobs; `count<=438`. |
| Router bits | Compare wide-consumed `ids`/`routes` to reference and host oracle; dump bytes. | `uint32` ids identical; `float` routes byte-identical; weights satisfy `raw/(total+1e-20)*1.5` bits; rejects negative cases. |
| Per-row arithmetic | Compare wide `partial`, `mid`, `y` bytes against m=1 reference per row; per-row SHA-256 + full-buffer memcmp. | Zero differing bytes for every row, every buffer compared. |
| U2 path | Same as above with `_u2`; sanity check U2 bits differ from raw on same fixture. | Bit-exact vs U2 m=1 reference; U2≠raw bits on at least one fixture. |
| Slab/job order independence | Optional on silicon (host oracle covers): permute fixture row/job order or repeat with different M prefix and compare per-row output bits. | Same per-row bits for live rows. |
| Rejections | m<2, m>576, topk≠6, experts>384, bad k/hidden, native BF16 shared, non-finite/duplicate/out-of-range ids, unaligned scratch. | Returns `HM_INVALID_ARGUMENT` (or scratch query 0); no device error/hang; no partial write assumed valid. |
| Path check | Trace/instrument dispatch (for integrated build) or call-site log (harness). | M=65+ uses wide; M=1 uses persistent_fast; grouped not called for text decode/verify M=65..576. |

### B. Engine-level dispatch parity (required after Lucy integration; before enabling wide by default)

Use the existing engine on the node under custody with fixed model weights, fixed prompt/history, greedy sampling (temperature 0), single request, suffix store pinned/cleared consistently between runs:

- Run anchor-only m=1 (verify disabled / no pending drafts) to produce the per-step greedy token sequence and per-layer boundary dump (FFN output and router ids/routes at each layer for the captured rows).
- Run verify/decode steps at M in the required set using the engine `draft_cap`/`spec_verify_plan` path (fixed pending drafts or multiple slots as needed). Do not change scheduler caps to force M.
- Compare: emitted token IDs identical to anchor sequence; per-row per-layer FFN outputs byte-identical to the corresponding m=1 rows; router ids/routes byte-identical; path trace shows wide for M=65..576 (and for M=17..64 under phase-1 dispatch), persistent_fast for M=1, existing fused dedup for M=2..16 if phase 1 is used; grouped only for prefill/image/M>576.
- Fallback check: with native BF16 shared weights (draft/MTP configuration or fixture), verify wide is not selected and the existing path runs; with `n_image_rows > 0` and prefill, verify grouped is still selected and unchanged.
- M=576 engine-level: construct a multi-slot batch with 64 active decode slots + 512 granted drafts (or document the exact slot/draft fixture); if not constructible under custody policy, record kernel-level M=576 PASS and engine-level M=576 `not-exercised` (not a substitute for the other M values).

### C. Greedy / router parity on device

- Device router output bits vs host oracle for fixed logits/bias fixtures (accounts for device `expf`/`log2f`; the host oracle uses host libm for transcendentals, so device transcendental bit parity is established here, not on host).
- Greedy tokens across M and vs anchor-only; include at least one multi-token verify step at M≥65 to prove the committed tokens do not depend on M or on whether the 64/65 boundary is crossed.

## 6. Evidence to collect

Save in a bounded evidence directory (no credentials, prompts, weights, or raw model tensors):

- `manifest.txt`: frozen revision/commit, SHA-256 of harness binary, wide library, model/fixture hashes, node id/hostname, GPU arch (`gfx1151`), ROCm/HIP/driver versions, UTC start/end, operator (Akame/ops), custody preflight/restoration references.
- `dev-verification.log`: gfx1151 compile, `audit_isa.py -v gfx1151`, `verify_wide_dataflow.py`, oracle 28/28 logs from the frozen revision.
- Per-M/fixture JSON or text: pass/fail, schedule summary (`jobs_total`, `slab_count`, max slab count, expert count histogram), router bits hash, per-buffer `memcmp` result, per-row hashes, kernel path trace.
- `first-mismatch.bin` only on failure: M, geometry, fixture, format, buffer name, row, byte offset, expected/actual hex or 64-byte window, path trace; stop immediately after capture.
- Engine-level: greedy token sequences (anchor vs M), boundary dump hashes, path trace, suffix-store state, `verify_row_count` metadata showing the `draft_cap` path (not scheduler `MAX_VERIFY_TOKENS_PER_SLOT`).
- `restore-confirmation.txt`: node restored to pre-test state, no background processes left, no config/network/storage changes.

## 7. Safety, stop, and restoration

- Only Akame HALO-6 / ops specialist operate the three Strix Halo desktops; exclusive custody preflight to restoration; single operator; zero parallel cluster probes.
- No network, OS, storage, or boot setting changes; no weight modification; no downloads; keep ≥3 GiB OS reserve per rank; bounded runs (one parity fixture set at a time).
- Do not mix this correctness test with the HALO-19 traffic/benchmark run or report parity timings as speedups.
- Stop immediately on: first bit mismatch, wrong kernel path, launch/device error, hang/watchdog, missing fallback, or unexpected device state. Preserve evidence, do not retry blindly, restore node, report to Rias/Zero Two.
- Do not push scripts, libraries, or config to compute nodes without clean dev build/tests/ISA audit, privacy scan, rollback evidence, and the required approvals on the identical frozen revision; Akame stages approved frozen artifacts under custody.

## 8. Harness/build notes

- Build and verify on `fedora` first (commands in `README.md`); ensure `audit_isa.py -v gfx1151` and `verify_wide_dataflow.py` pass on the exact binary staged for the node; record hashes in `manifest.txt`.
- The standalone parity harness is not shipped by HALO-28; it is a thin device test driver calling the frozen wide symbols and the m=1 reference symbols with the fixtures above. Lucy/Akame should author it from this spec; keep it under a separate `tools/` path (no shared runtime edits until the dispatch integration is approved).
- Prototype library note: `libhalo28_wide.so` has hidden visibility for internals and exports only `hm_moe_decode_dedup_wide_scratch_bytes`, `hm_moe_decode_dedup_wide`, `hm_moe_decode_dedup_wide_u2` (and optional `_l128` only if built with `HM_WIDE_ENABLE_LIMIT128`, which is rejected by ISA audit — do not stage the Limit=128 build). It has no `DT_NEEDED` for the HIP runtime; load `/usr/lib64/libamdhip64.so` with `RTLD_GLOBAL` (or link the host harness against HIP runtime) so the entry points resolve.
- Host oracle scope: oracle uses host libm for `expf`/`log2f` in both wide and reference; it proves schedule/arithmetic/order invariants, not device transcendental bit parity. The silicon router/greedy checks in §5 close that gap.
