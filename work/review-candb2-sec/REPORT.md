# Stage 4 Security and Pre-Deploy Review: Candidate B v2 (Reviewer B)

Verdict: **APPROVE**

[Local workflow details omitted.]

## 1. Artifact Pins and Hash Verification

Independently recomputed SHA-256 for all six pinned artifacts; every value matches the review brief:

| Artifact | Lines | SHA-256 | Match |
|---|---:|---|---|
| `cand_a_v2_overlay_vs_b8.patch` | - | `3fd287f12ba95630f7809ae304c1d7761888a71e80c0b2bbe0285eef551508ac` | yes |
| `cand_b_v2_delta_vs_cand_a_v2.patch` | 1,081 | `215da6ffde33d94ae3089cd7b033f1c9c0b8e464fbc98ad02707b09c17218f9a` | yes |
| `cand_b_v2_overlay_vs_b8.patch` | 14,520 | `77af797a0a10d1e296024532beb7757848a056bee5fe087bc592a7f59bfc9295` | yes |
| `runtime/libhalomesh_runtime.so` | - | `a924e7ec2da7fc1e3dba1b73a5594b212b15ad8ee4eba599b77e8aed36451bd6` | yes |
| `kernel/libhalomesh_kernels.a` | - | `48b0f6c74944016ce906d4dc6119cdf94a0897aebc8f06604242d7a9cc115144` | yes |
| `kernel/libhalomesh_kernels.so` | - | `f4d02222c8d3995789fb46a0b0a6a2da8c26f66a7ca50ab8ae377b1a22d258ab` | yes |

`artifacts.sha256` and `overlay.sha256` match the same digests. Base repo HEAD equals `db0143abed1c91c5c69f984f0cd69f7df934949d` and is clean.

### Patch Algebra (Byte-for-Byte)

Extracted base commit via `git archive`, applied patches with `git apply --whitespace=error`:

- Tree A: base + `cand_a_v2_overlay_vs_b8.patch` + delta. Both applies clean.
- Tree B: base + `cand_b_v2_overlay_vs_b8.patch`. Applies clean.
- `diff -r -q A B`: zero differences; zero errors. `PATCH_ALGEBRA_OK`.
- Delta touches exactly 7 files (`dspine2.cpp`, `engine.cpp`, `forward.cpp`, `prefix.cpp`, `runtime_internal.hpp`, `spec.cpp`, `tests/test_runtime.cpp`). Zero delta edits to `control-plane/`, `kernels/hip/index.hip`, `runtime_ops.hip`, CMake, or RDMA transport.

### Sources Snapshot (433/433)

- `sha256sum -c --quiet sources.sha256` against `cand-b-v2-cross/src`: 433/433 OK.
- Every one of the 433 listed files independently compared to the assembled B tree: 433/433 byte-identical, 0 missing, 0 diffs.
- The 21 unlisted tree files are non-build docs/tools (`AGENTS.md`, `README.md`, `LICENSE`, `tools/dfly-bucket/*`, etc).

### Independent ISA Audit (`audit_isa.py gfx1151`, ROCm LLVM on PATH)

```
runtime/libhalomesh_runtime.so gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 1064, 'images': 7, 'wmma': 2104, 'bpermute': 5028, 'bfi': 2375}
kernel/libhalomesh_kernels.so gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 828, 'images': 6, 'wmma': 2020, 'bpermute': 4530, 'bfi': 1997}
```

Runtime `.so` and kernel `.so` both pass wave32, `uses_dynamic_stack=false`, `vgpr_spill_count=0`, `sgpr_spill_count=0`, `private_segment_fixed_size=0`, no `_f64`/`scratch_` symbols. Build flags inspected in `build.ninja`: `-O3 -DNDEBUG -fno-fast-math -ffp-contract=off`, `--offload-arch=gfx1151`; no fast-math and no FP64 drift. Runtime `.so` exposes `ngram_draft_extended`, `dspine2_stream_min_cum_prob`, and `dspine2_hybrid_suffix_extend` symbols, confirming v2 source is in the audited binary.

### Offline Rust Checks (CPU 2, `CARGO_TARGET_DIR` in temp)

From assembled `control-plane/` with fresh temp target:

- `cargo test --offline --locked --lib`: **93 passed, 0 failed**.
- `cargo check --offline --locked --all-targets`: clean (all tests/bins type-check).
- Full `cargo test --offline` also builds integration target `http_gateway`; those 5 tests need `HALOMESH_TOKENIZER_PATH` and fail in `tests/common/mod.rs:33` before exercising code. This is fixture-only and matches the implementer log scope (`--lib`), not a code regression. Control plane is untouched by the B v2 delta.

### Independent Host Test Suite (`test_cand_b_v2_host.cpp`)

Compiled GCC 16 `-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`:

```
TV_CHECK dspine2_prefix cond_tv=6.70e-01 total_tv=2.60e-17 chi2=8.4234 max_bin_err=0.00148
TV_CHECK suffix_boundary_onehot cond_tv=8.15e-17 total_tv=8.15e-17 chi2=10.2784 max_bin_err=0.00114
TV_CHECK suffix_rare_onehot cond_tv=1.39e-16 total_tv=1.39e-16 chi2=3.0754 max_bin_err=0.00085
DINKELBACH s=1 0.300000 k=4 M=5; s=2 0.397672 k=3 M=8; s=4 0.463908 k=2 M=12; s=8 0.480802 k=2 M=24
SLAB_BYTES=3080192
CHUNK_SAVINGS 524K_L20_64=23->2 524K_L20_72=23->2 524K_L20_128=24->3 524K_cr2_128=69->6
ARG_HOST_BYTES=65536 META_OFF=8192 ATTN_END=65536 MAX_END=122880
SUMMARY checks=28872 fails=0
```

All sections PASS: TV, rollback, hybrid suffix/isolation, resolve resize, Dinkelbach, merge_topk permutation determinism, agree+slab, index chunks, meta-off, signal mirror.

### Cross-Build Test Logs Reviewed

No build warnings/errors (`-Werror`). Kernel CTest 14/14, runtime CTest 10/10 (runtime_tests all checks passed), transport CTest 3/3. Logs show only fixture skips (`HALOMESH_TEST_MODEL_DIR`/`IMAGE_PATH` unset), consistent with no-weight host tests.

### PII / String Scan

- Delta patch (all lines), overlay added lines, `test_cand_b_v2_host.cpp`: 0 home-dir prefix strings, 0 owner-name strings, 0 em/en-dash hits.
- `strings` on runtime `.so`, kernel `.so`, kernel `.a`: 0 home-dir prefix strings, 0 owner-name strings, 0 em-dash. Compile commands use `-ffile-prefix-map`.
- Report verdict below contains no paths or PII. Note build logs/build.ninja under cross output legitimately contain build-machine paths, but shipped binaries and sources are clean.

## 2. Checklist Audit

### 2.1 Coherent 3.08 MB Draft Slab (`hipHostMallocCoherent`)

Constants: `kDspine2Block=8`, `kDspine2MaxP1=131,072`, `kDspine2MaxTail=114,688`, `kDspine2MaxScores=16,384`, `kDspine2PktBytes=1,048,576`, `Ids=524,288`, `Vals=524,288`, `TailIds=458,752` x2, `Scores=65,536`. Sum `3,080,192 = 752 * 4096`, `static_assert` page multiple.

| Region | Byte range | Max writer |
|---|---|---|
| `pkt_local_pin` | `0..1,048,576` | `p1_n*8 <= 131,072*8`; spine `snd_rows*16*8 <= 112*16*8` |
| `merged_ids_pin` | `1,048,576..1,572,864` | `rows*k_cand`; spine `top16_n=1792` |
| `merged_vals_pin` | `1,572,864..2,097,152` | `rows*k_cand`; spine `1792` |
| `step_ids_pin` | `2,097,152..2,555,904` | `tail_id_count <= (8-1)*16*1024 = 114,688` |
| `compact_ids_pin` | `2,555,904..3,014,656` | `compact_total <= tail_id_count` |
| `step_scores_pin` | `3,014,656..3,080,192` | `bs*k_cand <= 16*1024` |

- Alignment: base from `hipHostMalloc` (page aligned); every sub-offset is a multiple of 8/4, safe for `uint32_t*`/`float*`. All subregions end exactly on slab end.
- Guards: `dspine2_allgather_topk` rejects `n > kDspine2MaxP1` or null pins; `dspine2_draft_batch` rejects `p1_n > kDspine2MaxP1`, `tail_id_count > kDspine2MaxTail`, `bs*k_cand > kDspine2MaxScores`; `dspine2_spine_hop` `snd_rows <= bs*7 <= 112`, `top16_n <= 1792`; `p1_n` bound uses `rows=bs*8 <= 128` times `k_cand=1024`.
- Init: allocated once in `dspine2_init_caches` after device caches; pointer/bytes and all six subpointers set only after successful `hipHostMalloc`, then full `explicit_bzero`. Failure sets `local_st=E_HIP`, folded into the 3-rank preflight sorted-status exchange; no rank hangs.
- Cleanup: Engine owns slab. Any failure after allocation (reserve `bad_alloc`, preflight peer error, later core-chunk collective error) propagates out of `connect_fabric`; worker calls `hm_engine_destroy`, which reaches `workspace_free`: `explicit_bzero`, `hipHostFree`, nulls stage + all six pointers. Re-entry sees `dspine2_host_stage != null` and reuses intact pointers. No half-wired state.
- Scrub: `scrub_host_staging(e, dma_safe)` zeroes slab only under `dma_safe` (after `hipStreamSynchronize`/fence in revoke/purge and normal teardown); `workspace_free` additionally bzeroes immediately before `hipHostFree`; `purge_prefixes` includes slab in needs-sync and bzeroes after stream fence; initial alloc zeroes; sequence teardown scrubs `pending_drafts` (`explicit_bzero`) and `pending_q_sparse` (`scrub_host_vec` scrubs full capacity). Fatal/non-dma-safe paths retain allocation and skip wipe, same established policy as other DMA staging.
- Minor non-blocker: if a buggy `hipHostMalloc` returned error with non-null pointer, `stage` would not be freed; standard HIP contract leaves it null. Partial-init free happens in `workspace_free` rather than inside `dspine2_init_caches`; verified all worker failure paths call `hm_engine_destroy`.

### 2.2 DSpine2 + Suffix/Edit Hybrid Fusion, Dinkelbach, Merge

**`ngram_draft_extended` bounds and overflow**

- Guards: `max_ext`, `k_ds in [1,8]`, non-null pointers, `previous/latest` non-empty, history length >=5, `min_probe=max(4,minimum)`. `ext[9]` holds at most 1 anchor + 8 drafts; `ext_len <= 9`.
- `d_pos = h.end + (has_anchor ? j+1 : j+2)`, `j in [0,k_ds-1]`; max `d_pos = h.end + ext_len = v_end`, min `d_pos = h.end+1`, so `overlap = v_end - d_pos >= 0`. `v_at(pos)` only called for `pos <= v_end-1`, mapping either `h.at(pos)` or `ext[0..ext_len-1]`. `d_pos-first >= h.end+1-first >= 6 >0` (unsigned safe). Key positions `d_pos-4..d_pos-1` stay in window.
- History match: `p = latest[mix64(key)%capacity]`, bounded 64-probe chain `previous[(p-1)%capacity]`; `p < first+4` break before any `p-1` underflow (`first>=0`); `p < h.end` checked before `h.end-p`; `h.end-p > overlap` guarantees forward agreement `p+m < h.end`; backward n capped 12 and guarded by `p-first>n`, `d_pos-first>n`. `eff_n=n+overlap <= 12+7`, `cont=p+overlap < h.end`, `avail>=1`; output `count=min(max_ext, cap, avail)`, copies `h.at(cont+m)`, rejects token >=vocab returning partial m. No OOB, no underflow, no division by zero (`capacity=65536`, vectors nonempty).
- TokenHistory invariants: `tokens/previous` grow to cover every written slot; `latest` size=capacity and zero-initialized; `share_prefix` does `s.history={}` before appending tail, so stale hash chains from a previous tenant cannot alias; `scrub()` wipes all vectors/hash. `wipe_seq_state` scrubs `history`, `suffix_stats`, `pending_drafts`, `pending_q_sparse`, `pending_q_sharded_rows`, `pending_q_probs`.

**Hybrid extend (`dspine2_hybrid_suffix_extend`)**

- `k_ds <= batch.slots[b].count <= 8`; `cur_rows=sum(1+k_ds)`; `shared_room=max(0,16-cur_rows)` => `k_ds+k_ext <= 15` across all batch slots, so `ext_toks[b][k_ds..]` stays within `[0,14]` and total verification rows <=16. `max_ext` min of `suffix_limit`, `seq_room`, `shared_room`, `15-k_ds`; `seq_room` derives from `HM_CONTEXT_MAX-processed-1` and `max_tokens-emitted-1` with underflow guards and matches `resolve_drafts` `ctx_rem`/`out_rem`/`max_allowed` bound. `k_ext > max_ext` defensive protocol check.
- Cross-rank: `HybridAgree` is 32 bytes (status u32, ext_lens[16], digest u64) <= inline max; zero-initialized; wire carries only lengths + FNV64 digest, never token bytes; tokens compare via digest. All codes sorted, any non-OK propagates lowest error; digest/lens mismatch -> `HM_ENGINE_E_PROTOCOL`. `WipeGuard` `explicit_bzero`s `ext_toks` on every return path, including inline failures. No token leak across slots/tenants: each b reads only its own `seq.history`, `seq.pending_drafts`, and writes its own `seq`.
- Tenant isolation: all state per `SeqState`; no global/shared index into history from another slot; stack `ext[9]`/`HybridAgree` are transient (FNV collision would require 2^-64; non-blocker note to optionally fold `k_ds`/greedy into digest and/or compare full lens+hash, already lens included).
- Sampled sparse Q: `pending_q_sparse` cleared/resized to `target_k` at draft start and row 0 filled by slot-0 select; hybrid `resize(k_ds+k_ext)` preserves `[0,k_ds)`, appends `{count=1, ids[0]=tok, probs[0]=1.0}` for ext rows. `resolve_drafts` asserts size == `pending_draft_count`; `spec_verify_mode` sees sparse count >= rows-1 -> Lossless sparse verify path. Verifier `qd=1.0`, accept `u < p[d]`; reject residual `p - 1_{d}` clamped >=0, normalized sampling -> exact target distribution (TV <=1.4e-16 in host tests, standalone prefix/boundary/rare checks <=1.39e-16). Bonus row pure target sample. Greedy path skips sparse Q and takes exact argmax agreement.

**Dinkelbach stream scaling**

- `base<=0` or non-finite ->0; clamp <=1; `active_streams<=1` returns base. `lim=min(streams,16)`; `u_seq/u_batch/theta` positive finite for fixed constants (`kStepP ~0.00734`); `best` monotonically nondecreasing in streams; `base*(best/t1)` clamped `<=1`. Host test confirms monotone `s=1..16` and expected k `{4,3,2,2}`. ULP differences cannot diverge control flow: sampled `target_k` adopted via `dspine2_agree_error_and_payload` from rank 0; greedy `active_mask` adopted per step from rank 0.

**`ordered=false` Pass-1 merge**

- Key = `(desc_score, id asc, neg_zero bit)`. Bucket path `thresh_cmp=bnd[need-1]&~1`, keeps all strictly smaller + exact needed equal-cmp keys (same score+id, only +/-0 variance); exact winner set, boundary ties retain `(val desc, id asc)`. Small-n uses `nth_element`. Unordered output is fine for select/pass1 (select_token rescans full k_cand; pass1 max/product order-independent except ULP, absorbed by rank-0 agreement); host permutation test passes. Span/row stride `rows=bs*8`; all offsets < maxP1.

**`resolve_drafts` growth path**

- In-place updates first `min(actual, old_count)` rows/drafts; non-grow replay copies compacted rows; grow path builds `std::array<RowPlan, kSpecBatchRows>` (576) + `new_drafts[576]` on stack with `WipeGuard` zeroing both; `new_total <= 576` assertion per slot prevents overflow; single-slot cap 513; new rows `{seq_id, slot.pos+j, tok, 0u, i, UINT32_MAX, 3u}` match deferred placeholder rows and `valid_spec_batch` flags=3 emit invariant; tokens vocab-checked; `slot.token_count` updated; `copy_n(new_drafts,576,...)` zero-pads tail. Non-grow branch bzeroes `new_drafts` after copy. No dropped/duplicated rows; `rows` recomputed after resolve in `forward_execute`.

**Lossless greedy + sampled invariants**: exact greedy prefix then bonus; sampled one-hot/sparse residual targets same target distribution including last bonus row; rollback reads `plan.rows` (`rb_tok/rb_valid`) across all grown/shrunk rows; `k_signal_seq` mirror unconditionally stores `err` (including 0). Candidate A v2 invariants 1-4 verified in source (`forward.cpp:2801`, `runtime_ops.hip:890`, `engine.cpp:141`, `forward.cpp:2824`) and regression test retained/expanded; cross `runtime_tests` passed.

### 2.3 `index_queries` Balanced Chunking

- `index_chunk_step(count,cap)`: `if(!count||!cap) return 0`; `n_chunks=1+(count-1)/cap=ceil(count/cap)`; `step=1+(count-1)/n_chunks=ceil(count/n_chunks)`. Proof: `step >= count/n_chunks` and `step <= cap`; loop `off=0; off<count; off+=step`, `m=min(step,count-off)` yields contiguous chunks covering `[row,row+count)` exactly, last chunk >=1, no chunk `>cap`, no chunk count worse than greedy `ceil(count/cap)`, so zero extra VRAM/launches vs greedy count and balanced tails.
- `index_queries`: now guards `if(!count) return OK` (after small-n branch whose `fill_identity_topk` itself guards rows=0), `cap==0 -> E_CAPACITY`, then `step`. `first=row+off` applied consistently to `ip.q` (`first*32*68`), `ip.weights` (`first*kIndexHeads`), `ip.lengths+first`, `ip.logits`, `multi_tables(batch,first,m)` or `table_fill_rows(...m)`, `sel.positions+first*kIndexTopK`, compact `cand_ids+(base+first)*kCandidateBlocks`, `sel.m=m`. Scratch/logits/select bounds sized for `m<=cap`. Context max ~1M, so `off+=step` no overflow.
- Host tests verify `{64,72,96,127,128,129,1,63}` and live caps at `409609/524297/262152/compact`; savings table matches report (`524K_L20_128: 24->3`, `cr2 69->6`).

### 2.4 `kDecodeMetaOff = 8192` and 65,536 B `arg_host_buf`

- `arg_host_buf` = `kMaxRows*2*4 = 8192*2*4 = 65,536` B. Layout: `[0,128)` DecodeState staging (`sizeof<=128<=8192`); `[0, 8*576=4,608)` greedy spec head readback tokens+score; `[8192, 8192+14*4096=65,536)` metadata rows (`pos u32*rows`, `tok u32*rows`, `erow u32*rows`, `kind u8*rows`, `valid u8*rows` =14 B/row); exact fit at 4096 rows. Static asserts enforce `8192>=576*8`, `8192+4096*14<=65536`, `8192+576*14=16256<=32768`.
- `h_in` = `arg_host_buf+kMaxRows` byte `32768`, `h_out` byte `49152`; used by `verify_sharded_unfiltered_batch` (only spec verify, rows <=576 => metadata end <=16256 <32768) and DSpark/draft sharded staging (after forward target sync, DSpark rows <=64 params <<16 KiB). `HeadProjection::prepare` copies `head.size` u32 at offset 0 (<=2304 B spec) and reads back `head.size*8 <=4608` B; disjoint from metadata. Non-spec prep larger readback overwrites metadata host copy only after `check_device_error` sync at `forward.cpp:2525` (`device_error` is always allocated in `workspace_init`, so mapped path does `hipStreamSynchronize`, spin path waits producer signal, fallback syncs), well after metadata H2D completed on the same stream. `resolve_drafts` runs before metadata staging; rollback uses `plan.rows`.
- Host live buffer test poisons `[0,rows*8)` and `[32768,65536)` and confirms metadata survives for rows<=576; runtime regression tests cover rollback at rows `{17,18,64,2409}`.

## 3. Residual Non-Blocking Notes

1. Integration `http_gateway` tests need external `HALOMESH_TOKENIZER_PATH`; offline lib tests and `--all-targets` check pass. No control-plane changes in delta.
2. `HybridAgree` digest is FNV-1a 64 over `(b,k_ext,tokens)` plus exact `ext_lens[16]` memcmp; digest collision across ranks is ~2^-64 and would surface as plan divergence, not leak. Optional hardening: include `k_ds`/`greedy` and compare ext token bytes directly (payload still <= inline 96 B).
3. If a caller shrinks `max_tokens` between offer creation and resolve, `resolve_drafts` `max_allowed` can reject the offer with `HM_ENGINE_E_PROTOCOL` (fail-fast); normal constant/max_tokens flow and sampler temperature changes are handled.
4. `ngram_draft_extended` stack `ext[9]` and `HybridAgree local` are transient and not explicit_bzeroed; token-bearing `ext_toks[16][15]` is wiped by WipeGuard, and sequence-scoped arrays are scrubbed by `wipe_seq_state`.
5. Slab free on late init failure happens via `workspace_free` on destroy; verified worker failure paths destroy the engine. No leak in normal worker lifecycle.

## 4. Final Verdict

**APPROVE** for Candidate B v2 (`cand_b_v2_delta_vs_cand_a_v2.patch` on top of approved `cand-a-v2`, plus `cand_b_v2_overlay_vs_b8.patch` and the audited `gfx1151` cross artifacts). Patch algebra, 433/433 source hashes, ISA audit (0 spills/scratch/FP64), offline Rust lib tests/check, host suite 28,872 checks, slab/fusion/chunk/meta bounds, scrub/teardown, tenant isolation, and lossless greedy/sampled invariants all check out.
