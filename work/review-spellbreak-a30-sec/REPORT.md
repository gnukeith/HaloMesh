# Stage 4 Pre-Deploy Review (Reviewer B): Spellbreak Tier-0 Port (A30)

**Verdict: APPROVE** (offline/static review; device parity, graph replay, sparse picks, mirror ordering, and benchmark parity remain runtime gates).

- Base: `fb57e40b4e04c64790212a190717879d1accedd8` via `git archive` from `/workspace/HaloMesh-dfly2-fast` (dirty checkout ignored).
- Patch: `/workspace/HaloMesh-DSpine-study-20261228/lab/a30-spellbreak-tier0-port/spellbreak_tier0_vs_fb57e40b.patch`
- Cross artifacts: `/workspace/HaloMesh-DSpine-study-20261228/research128/spellbreak-a30-cross/`
- All local CPU work pinned with `nice -n 19 ionice -c 3 taskset -c 4`. Target repo stayed read-only; its pre-existing 16 modified + 2 untracked files were unchanged before/after.

## 1. Pinned digests, patch round trip, source match

| Artifact | Expected SHA-256 | Start | End |
|---|---|---|---|
| patch | `8f95bae692f2c3499d635a01c5c0dd15c1a37bb23e1014e3d9005339d8275b75` | match | match |
| `build-kernels/libhalomesh_kernels.so` | `c007e58042856d3df97349c59cfd16d836d82644d2afa1440c0afbf8c5ad3da5` | match | match |
| `build-kernels/libhalomesh_kernels.a` | `73e240d47e7464560d633f0bf7ea5c15bda3304700cb00b9808392e8d2b08907` | match | match |
| `build-kernels/halomesh_kernel_bench` | `0a7f48c721bcc6632b9dc9fefa505c1b76165cf8090acca6d04d724d8a925ba5` | match | match |
| `build-runtime/libhalomesh_runtime.so` | `aa6a2ce517245f2959eef264c83a171eeb93394e16ad61ccb2dc654061ac8bfc` | match | match |

- `git apply --verbose --check -C3 --whitespace=error` on clean archive: exit 0, all 11 files, zero offsets/fuzz.
- Apply forward, then `--reverse --check`, then reverse apply: exit 0; all 11 file SHA-256s restored exactly (`FORWARD_REVERSE_ROUNDTRIP_OK`).
- `$CROSS/src` vs reconstructed patched archive: 452 non-target files, 0 mismatches, 0 extras/missing. Only extra under `$CROSS/src` is `control-plane/target/CACHEDIR.TAG` plus Rust target cache from the build-time checks.
- Per-file patched hashes match between reconstructed tree and `$CROSS/src` (e.g. `ffi.rs a7c06366...`, `forward.cpp 0b39b459...`, `runtime_ops.hip 33ff52ce...`).
- Permissions: `.so`, bench, runtime are `0555`; `.a` is `0644` (normal archive; brief said all 0555, non-blocking).
- Build config: `Release`, `TARGET_WGPS=20`, `CMAKE_HOME_DIRECTORY=$CROSS/src/kernels[/runtime]`, `-ffile-prefix-map=/home/user=/build`; no `/home/` strings in binaries.

## 2. ISA, imports, strings

`python3 kernels/tests/audit_isa.py -v gfx1151` exit 0:
- kernels `.so`: 790 kernels, 6 images, 2020 WMMA, 4030 bpermute, 1997 bfi
- bench: 801 kernels, 7 images, 2052 WMMA, 4064 bpermute, 1997 bfi
- runtime `.so`: 912 kernels, 7 images, 2104 WMMA, 4371 bpermute, 2069 bfi
- All gfx1151, wave32, zero spills, no scratch/dynamic stack, no FP64. New/changed kernels present: `k_signal_seq` (3 VGPR), `k_decode_groups` (5/16), `k_attn_kv_build<true>` (10/24), `k_decode_update` (12/28), `k_compress_step` (13/21), index tile/iu8 and select kernels.

`ldd`/`readelf -d`: kernels `.so` -> `libamdhip64.so.7` only; bench -> `libamdhip64.so.7`; runtime -> `libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4` (expected fabric/crypto), no RPATH/RUNPATH. No unexpected imports (no socket/curl/dlopen extras).

`strings` + regex scan on patch and all 4 binaries: 0 `/home/` paths, 0 email addresses, 0 private IPs, 0 `user`/`HaloMesh`/`spellbreak` build path leaks.

## 3. Rust checks (fresh `/tmp` extract)

- `cargo fmt --check`: exit 0.
- `cargo clippy --offline --all-targets -- -D warnings`: exit 0.
- `cargo test --offline --lib`: 30 passed, 0 failed, 0 ignored (includes new `parked_hash_requires_a_matching_text_prefix_and_extends_once`, `concurrent_suffix_widths`; existing tenant/session/wire tests pass).

## 4. Source audit (all 11 files)

### `control-plane/src/ffi.rs` (A16 + wide suffix)
- `ParkedSeq::verified_prefix`: rejects `scope_hash` mismatch, `has_images`, and non-strict prefix `total_len >= tokens.len()`; rebuilds BLAKE3 from scope + `tokens[..total_len]` and compares full 32-byte digest. Same chain as `SessionHasher`/`session_state_hash`; `len` is exact u64 token count. No cross-scope/image/short/equal acceptance path.
- Resumed path reuses verified hasher then extends only `input_tokens[matched_prefix..]`; misses use fresh hasher over full tokens. `matched_prefix` used consistently for cancel `pos`, `prefix_tokens/total`, and session hasher; error/cancelled branches release leases and orphan old parked seqs correctly. Images route to new seq only.
- `wide` is true only for pure decode 2..3 and all `temperature == 0.0`; template branch stays `min(32)`, mixed batch explicitly passes `false`, sampled peer keeps old 8/32 boundaries. `concurrent_suffix_limit`: 0..5 -> 0, 6..9 narrow 8 / wide 31, >=10 -> 32; `max_k=0` truncates to empty and returns without calling seed (equivalent to old early return). Good.

### `control-plane/src/scheduler.rs`
Comments only; reservation constant unchanged.

### `kernels/hip/index.hip`
Thresholds extend combined streaming dispatch to `n <= 65536+512` at `2m >= 40% WGPS (m>=4)`, `n <= 131072+512` at `2m >= 60% (m>=6)`, and any n at `2m >= 100% (m>=10)`. Arithmetic with `HM_TARGET_WGPS=20` matches comment (`5m>=20`/`10m>=3*20`/`2m>=20`). Streaming `select_local<512,0,true>` handles arbitrary n via `items=ceil(width/512)`; tie packing is safe: per-wave ties clamped to rank, `16*512=8192` and `16*2048=32768 < 65536`. Combined block pass sets `s.width=(n+7)/8` before items; token/block ranks independent and both outputs written/padded. Correctness identical to tiled path; only dispatch choice changes.

### `kernels/runtime/src/runtime_internal.hpp`
- `kDecodeMetaOff=8192` layouts fit: 576 rows -> 16256 B (below sharded h_in at 32768), 4096 rows -> 65536 B exactly; alignment 4; `DecodeState` <=128 B. Head readback/source <=576*8=4608 B and <=2304 B, disjoint from metadata. Sharded verify only runs with spec rows <=576 so metadata never overlaps h_in/h_out. Stale H2D/staging ordering safe (metadata at start, DecodeState at offset 0, head readback after stream sync).
- `index_chunk_step` yields `step<=cap` and preserves chunk count `ceil(count/step)==ceil(count/cap)`; zero count/cap safe; loop terminates.
- `SuffixStats` decayed counters, Dinkelbach trim keeps >=1 probe when ready>0, fast path only when accepted>=31 and survival>=decay; caps loop to 31; all finite.
- `verify_drafts` guards `adaptive && suffix_hit && sp.temperature == 0.f && !offer.count`, so sampled (-1, NaN included), non-adaptive, and offered rows stay untrimmed.
- `draft_cap` adds backoff to suffix_hit (probe every 4); learned path unchanged; probe clock via `observe(rows<=1)` safe.
- `kDecodeRows=1..16`, `decode_row_shape`, `decode_shape` (<=512 pos gate), sparse width `128+512`, static asserts verified (8335 <= kSoloKvWidth ~148k; 16*640*4 <= batch idx bytes; 16*4=64 group threads).
- DFly 6-row/4096 shortlist untouched (`kDflyRows=6`, `shortlist=4096`).

### `kernels/runtime/src/collectives.cpp` + `runtime_ops.hip` signal
- Mirror at `gpu_sync_flag+64` lies in separate cache line of the 4 KiB coherent page; no other user of that page. Device: acquire-agent load `device_error` (31 kernel writes via atomicCAS) -> relaxed-system store mirror -> `threadfence_system` -> release-system store flag. Host: acquire load flag == seq then acquire load mirror. Ordering sound; error 0 and nonzero both mirrored; ordinary signal callers pass null/null and pay only branch.
- `check_device_error`: mapped path now syncs stream then acquire-loads host word (stricter than base); spin path uses mirror when seq observed, otherwise timeout+sync or hipMemcpy fallback; no stale mirror read after clear (clear zeros mirror before device memset; host never reads before new seq). Failure path returns E_HIP.
- `clear_device_error` clears mirror + device/host word; `k_signal_seq` errors still fail closed.

### `kernels/runtime/src/engine.cpp`
- `wipe_seq_state` scrubs suffix_stats/hit/ema/reject_streak/backoff_steps before both delete sites; callers pass live refs (`seq_reset` before `delete &s`; workspace_free moves raw pointers, clears map, wipes, deletes). No null/UAF/double-delete. `explicit_bzero` not optimizable.
- `init_gpu_sync` mirror offset 64 within 4096 page; workspace_free resets long graphs/warmed arrays and mirrors pointer after freeing page.
- `engine_connect_fabric` resizes `graphs` to 16 shapes and `long_attn_graphs` to 16*40*slots only when hip_graphs and !cp_graph; workspace_free clears. `graph_shape` bounds slot/shape/layer; checked.
- `batch_draft_counts` trim only for pure decode 2..3 all temp==0, passes active; per-slot min with draft_cap; `step_plan_build` single-slot uses `verify_drafts(true)` (solo trim) and preserves count0 -> plain anchor row; deferred/suffix metadata logic consistent.

### `kernels/runtime/src/forward.cpp`
- Long graph split: index-source layers (2,8,14,20,24,28,32,36) stay eager; other attn stages use `long_attn_graphs[slot,shape,layer]`, FFN shares short graph slots gated by `long_attn_warmed||warmed`; warm flags set only on success. Long graph invariant `!(idx_src||kv_src)` enforced fail-closed in do_attention_layer.
- Sparse long path: `sparse_long=long_attn&&cr>0`; width 128+512, `n=128+cnt-1+cnt*512` (max 8335 = win_span143 + 16*512); reuse disabled after eager index source; topk_pos row0..cnt-1 filled by preceding eager index source (identity when n<=512, tiled when >512, balanced chunks). Short graph unchanged. `cr==0` layers 0/1 use non-sparse width128.
- `decode_gather` grid matches kernel: sparse non-reuse = span(127+rows)+rows*512, reuse = span; short = old; topk null for cr0/short. Index source fill offsets base+row0=0 for single-run graphs; verified.
- Metadata staging layout exact; erow 0 for no image (existing semantics); pinned path rows<=4096, stack otherwise.
- `suffix_stats.observe(count,valid_rows)` only non-prefill, greedy vmode, temp==0, count>1, nonzero draft_source, emitted nonempty, last!=EOS; valid_rows=min(count,max(1,emitted)) in base..count, no underflow. Stats not updated for EOS/max-token? EOS guarded; max_tokens truncation can count as rejection (minor statistical bias only, greedy only).
- `eng_hist_rollback` span matches old tok/valid arrays: metadata valid = (row.kind==0); RowPlan.kind==0 identical for real rows; subspan bounds run.row0+valid_rows<=rows.

### `kernels/runtime/src/runtime_ops.hip`
- `k_compress_step`: incomplete pair zeroing generalized to every decode block with `end>=rows`; parity math matches `pairs=(rows+(start&1))/2`; state commit unchanged; only block0 touches state. Graph group count/live parity checked for even/odd start rows 1..16: `live=(rows+(p0&1))/2`, at most one empty group, `pair_end` parity matches updated test formula.
- `k_decode_groups`: live groups get `d->table[t%4]`, dead block gets scratch table + last=1/start=0; thread count 64 cover 16*4; existing base modulo mapping preserved for live; scratch=kv_page_slot_count valid graph scratch page.
- `k_attn_kv_build<true>` sparse topk: `topk_n=rows*512`; `qrow=j/512`, `col=j%512`, `avail=(p0+qrow+1)/cr` matches index lengths; `col>=avail||pos==-1` -> zero; `pos<-1||pos>=avail` -> reject + zero; valid gather via full `desc->table`. Non-topk path unchanged.
- `k_decode_update` sparse: window rows `lo-d->start+i` (long p0>=497 ensures non-negative), topk reads `attn_idx[span+r*512+c]` written by gather (or reused same layout from prior layer; reuse forced off after eager source), `c<avail && picks<avail` bounds check, -1 masking. Reuse across same KV/index group safe; short path unchanged.
- Signal kernel audited above; `decode_gather` width/grid/topk pointers match sparse/short/cr0.

### `kernels/runtime/src/spec.cpp` + `src/math.cpp`
- `plan_drafts` on suffix cap==0 clears `pending_q_deterministic/suffix_hit` and `continue` (skips learned for that slot); probe-due cap=1 preserves suffix flags; on subsequent step re-evaluates suffix and can recover. Sampled backoff only changes draft count k, still verifies via OneHot/Lossless exact target draw; no distribution skew; seeded replay does change because step_id/emitted RNG grouping shifts (documented replay risk, not parity bug).
- `math.cpp`: row-span rollback takes RowPlan const span; token/kind mapping identical to old tok/valid arrays.

### `kernels/runtime/tests/test_runtime.cpp`
- New balanced chunk loop checks step<=cap and chunk-count invariance for representative caps/counts (mathematical property tested only samples but proof holds for all cap).
- Graph tests parity formula matches `pair_end`/`live`; all 4 page-table entries checked. Rollback oracle covers valid_rows 0..513. Suffix backoff test reproduces 16,16,16,0,0,0,1,0,0,0=49 offers, sampled untrimmed/backoff, probe recovery, and plan_drafts flag clearing. Good coverage; host-only, no device execution here.

## 5. Non-blocking notes / residual runtime gates
1. `.a` mode `0644` vs brief `0555`; harmless for archive, flag if packaging expects 0555.
2. A19 sampled suffix backoff changes step boundaries/RNG counters (sampler mixes step_id and emitted+r); distribution exact, but seeded replay streams with sampled suffix backoff must be re-baselined/compared.
3. `suffix_stats` observes any nonzero `draft_source` (suffix, template, external pool), so trimming adapts template/pool runs too; coherent behavior, just naming.
4. `max_tokens` truncation on a greedy suffix step (no EOS) can count one extra "rejected" sample in `SuffixStats` (minor bias, self-corrects).
5. Hardware gates still required: graph capture/replay for shapes 2..16 + long sparse (all 4 cr/group transitions), real system-scope mirror ordering/delayed peers/timeouts, DFly 6-row/4096 shortlist picks, and exact greedy/sampled + seeded replay parity before deploy.
6. Fresh `/tmp` extract and scratch removed after checks; target repo status unchanged; report-only `work/` untracked in reviewer worktree.
