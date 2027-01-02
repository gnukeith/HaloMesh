# Candidate A (`cand_a_delta_vs_eval11.patch`) — Stage 2/3 Security / Isolation / Fail-Closed / Regression Review (Reviewer B)

**Verdict: `BLOCK`** — one concrete candidate-introduced host-buffer alias corrupts speculative-verify Engram rollback (and can OOB-read `engram_token_map`) for any verify batch with >16 emitting rows; plus unmeasured HIP graph memory multiplier against the 3.25 GiB Rank-0 OS headroom and missing GPU parity coverage for the new long-graph/sparse/compact paths.

Review is read-only; no tracked files, study files, hipcc, SSH, or GPU touched. Local Cargo check pinned to CPU 12 (`nice -n 19 ionice -c 3 taskset -c 12`). Temp extracts removed after report.

---

## 1. Patch integrity, build, Rust checks, privacy

| Check | Result |
|---|---|
| `eval11/overlay.patch` SHA-256 | `adeb85dc…a7beef8` **MATCH** |
| `cand_a_delta_vs_eval11.patch` SHA-256 | `ea67d56a…a6645b9` **MATCH** |
| `cand_a_overlay_vs_b8.patch` SHA-256 | `31add351…606c4687d` **MATCH** |
| Zero-fuzz apply `db0143ab` + eval11 + delta | clean (`--whitespace=error-all`, `expected.sha256` all OK) |
| Reverse apply | clean: `-R delta` then `-R eval11` = clean (`SEQ_REVERSE_OK`) |
| `eval11 + delta` vs `b8 + full_overlay` | `diff -qr` **BYTE_IDENTICAL_OK** |
| `cand-a-cross/overlay.patch` vs lab full overlay | same SHA-256; `sources.sha256` / `artifacts.sha256` verify OK |
| Delta stat | 13 files, **+492/-119** (brief said +500/-119; hash is authoritative; `git apply --numstat`/grep confirm 492 added lines) |
| Privacy scan changed lines | **0 hits** for `/home/`, `/Users/`, IPs, private hosts, keys, passwords, `user`, `TODO/DEBUG` |
| `cargo fmt --all -- --check` | **PASS** |
| `cargo clippy --offline --locked --all-targets -- -D warnings` | **PASS** (39.5 s, no warnings) |
| `cargo test --offline --locked --lib` | **PASS 93 passed / 0 failed** (includes new `ffi::tests::concurrent_suffix_widths`) |
| Cross `kernel` / `runtime` / `transport` CTest logs | 14/14, 10/10, 3/3 pass; kernel build `-Wall -Wextra -Werror` no warnings |

Notes:
- `cand-a-rust/rust.log` owner run also had fmt/clippy/tests clean (93+4); its trailing `python3 src/ops/check_privacy.py` is missing-file noise, not a privacy pass; my direct scan above is clean.
- Cross `runtime-tests.log` does **not** include a `runtime_tests --fabric-parity` run on 3 ranks; `compare_graphs()` only covers pos 256/257 (`rows` shapes, `decode_shape` short path). It never executes long-graph (>512), sparse topk, compact score, or graph rollback-vs-eager parity.
- ISA logs (`eval11/pin-a` vs `cand-a-cross`): kernel `816→828` (+12), bench `827→839`, runtime `1050→1064` (+14); summary lines remain `wave32, zero spills, scratch and FP64`; new kernels check out: `k_signal_seq` 3 VGPR/12 SGPR, `k_decode_update` 12/28, `k_attn_kv_build<true>` 10/26, `k_compress_step` 13/21, `route_schedule<…,3u>` 50/56 LDS16780, `cand_score_shard_compact<true>` 51/22 (no spill/LDS/FP64; `<false>` 30/14). `audit_isa.py` does **not** check `hipLaunchCooperativeKernel`; source still has the pre-existing `linear.hip:1409` (+ bench probe) call, deltas add none.

---

## 2. Findings (prioritized, exact `file:line`)

### P0 — BLOCK: pinned meta in `arg_host_buf` is clobbered by `readback_args` → corrupted `tok[]` → Engram rollback OOB/wrong state
**Files/lines:**
- `kernels/runtime/src/forward.cpp:2442-2458` — meta laid out at `meta_base = arg_host_buf + kDecodeMetaOff`; `kDecodeMetaOff = align16(sizeof(DecodeState)) = 64`; layout for `rows=r`: `pos` [64,64+4r), `tok` [64+4r,64+8r), `erow` [64+8r,64+12r), `kind` [64+12r,64+13r), `valid` [64+13r,64+14r).
- `kernels/runtime/src/forward.cpp:441-448` — `readback_args(rows)` D2H copies `rows * 8` bytes to `arg_host_buf[0..8r)` (token u32s + score f32s).
- `kernels/runtime/src/forward.cpp:1875` — `HeadProjection::prepare` always calls `readback_args(e, head.size)` on greedy paths (even `exchange=false`).
- `kernels/runtime/src/forward.cpp:2802-2803` — rollback reads host `tok + run.row0` and `valid + run.row0`.
- `kernels/runtime/src/math.cpp:689-703` — `eng_hist_rollback` does `engram_token_map[tokens[r]]` with **no bounds check**; `tokens[r]` is now a float score bit-pattern (e.g. `0x40xxxxxx`).

**Exact overlap math:** for spec-verify pure decode, every row has `flags=3` (`engine.cpp:1717`), so `head.size == r`. Readback writes `8r` bytes; `tok` starts at `64+4r`. Overlap iff `8r > 64+4r` ⇔ **`r > 16`**; first `r-16` tokens are overwritten by score bytes (valid starts at `64+13r`, never hit; `pos` is hit already at `r >= 9` but `pos` is not read after head prep).
**Triggers (common):**
- single-slot suffix verify `rows >= 17` (default `HALMOSH_SUFFIX_MAX_K=128`; plan drafts can exceed 16);
- any 2–3 concurrent suffix verify: narrow 8 drafts → `9*2=18` rows already; wide 31/32 drafts → `33*2=66` rows; template 32 drafts ×2=66;
- mixed prefill+decode spec verify depending on chunk/decode counts.
**Impact:** On any rejection (`valid_rows < count`) for a run whose accepted range intersects `tok[0..r-17]`, `eng_hist_rollback` reads a float bit pattern; likely **host OOB read/segfault** in `engram_token_map[token]`, or silent wrong 3-token Engram history (lossless/greedy drift). Eval11 used stack arrays, so this is a **candidate-introduced regression**; `cand-a-cross` unit tests don't reach it.
**Fix (one line):** start meta past max readback, e.g. `constexpr size_t kDecodeMetaOff = (8u * kSpecBatchRows + 15u) & ~size_t(15u);` = 4608; `4608 + 4096*14 = 61952 <= 65536` (update static_assert to also assert `8u*kSpecBatchRows` bound; note `kSpecBatchRows=576` covers all spec verify head sizes). Or copy `tok/valid` to stack before `prepare`.

### P1 — HIP graph memory multiplier: 72 execs per (shape,slot), 5.2k–14.3k total; lazy per-slot; exact vector cost tiny, exec cost unmeasured
- Resize `engine.cpp:1146-1147`: `graphs=16*2*40*8=10,240`, `long_attn_graphs=16*40*8=5,120` `DecodeGraph` (16 B each) = **245,760 B (~240 KiB)** total vectors (old `graphs` 50 KiB; `long_attn` 80 KiB new; `+190 KiB` host structs). Flags arrays +32 B.
- Capture is **lazy** (`forward.cpp:1550-1564`): requires shape warm flag true and `graph.exec==null`; 2nd use captures. Ring slot = `seq % 8` (`rdma_fabric.cpp:3676-3677,3727`), so **one graph per (slot 0..7, shape, layer, stage)**; DSpine2 tail adds 14 acquires/step (`dspine2.cpp:1511-1512`, `1528-1555`, 14 mod 8 = 6) so slots rotate and all 8 are captured; even 80/step plain path can rotate after any mixed/prefill/propose shift.
- Execs per `(shape,slot)`: long-only steady = **32 long-attn + 40 FFN = 72** (`long_attn` lacks the 8 indexer layers: `forward.cpp:1692-1698,1528-1529`); if the same shape was also seen short (pos+rows<=512), +40 short-attn; short-only=80. Per shape across 8 slots: 576 long-only / 640/896 total.
- Realistic DSpine2 long session shapes `1..9` (rows 1 + target_k 2..8 early-stop): `9*576 = 5,184` execs (plus short shapes seen in first 512). Max 16 shapes: `16*72*8 = 9,216` long-only; with all short shapes `16*112*8 = 14,336` (the question's `16*32=512` undercounts: long-attn alone is 4,096; FFN adds 5,120 in shared `e.graphs`).
- Cost per exec is not in-source; stage captures ~6–15 HIP kernels. At ~20–100 KiB/exec ROCm host+VRAM overhead: 5k ≈ **0.1–0.5 GiB**, 14k ≈ **0.3–1.4 GiB** host+device vs 3.25 GiB free OS RAM. Not automatically fatal, but **not negligible**; must gate on Rank 0 with `hipMemGetInfo` + `/proc/<pid>/status` after warming all used shapes × 8 slots (and measure capture spike: 72 `hipGraphInstantiate` in one token step per new shape/slot; shutdown destroys up to thousands). If tight, cap shapes/slot capture or share FFN graphs (already shared) / skip capture for rarely used M.

### P1 — Missing GPU coverage for all new semantics
- `test_device_graphs` (`test_runtime.cpp:3715-3848`) only pos≤512-m, `decode_gather(... sparse=false)`; no `long_attn_graphs`, no `k_decode_update` topk/sparse, no rollback after graph spec verify (would catch P0).
- `fabric_parity.cpp:186-205` `compare_graphs` only `pos in {257,258}`; add `pos > kIndexTopK+rows`, rows 1..16, rejection mix, compact-score parity vs old kernel; run 3-rank parity before deploy (not present in `cand-a-cross` logs).

### P2 — hygiene / minor
- `runtime_internal.hpp:544-576` `SuffixStats` is not zeroed in `wipe_seq_state` (`engine.cpp:135-152`); new seq is default-init so no reuse bug, only incomplete explicit scrub (two floats). Add `s.suffix_stats = {};`.
- `forward.cpp:2440-2458` comment says "disjoint ... tail"; for rows >~2330 meta overlaps `h_in/h_out` (`arg_host_buf + kMaxRows`, `spec.cpp:89-90`, `forward.cpp:1967-1968`) and `head.source` copy. Currently safe because tok/valid aren't read after `finish`/draft; `readback_args` P0 is the live alias.
- `scheduler.rs:33-36`: only comment changed (`MAX_VERIFY_TOKENS_PER_SLOT=8` still DRR cap); actual runtime suffix rows up to 33/slot (`ffi.rs:2188-2195`,31/32 drafts) → worst 3×33=99 rows vs 27 before; `allocate_drafts` budget 576 OK; fairness `verify_cap=8` slightly under-reserves; no starvation (all peers equal/adaptive trim), but p99 step work can ~3.7×.
- `index.hip:620-639` thresholds use `HM_TARGET_WGPS`=20 (gfx1151): M>=4≤66048, M>=6≤131584, M>=10 any → matches comment; unsigned math no overflow; no OOB found.

---

## 3. Security / fail-closed audit details

### Memory/OOB
- `k_attn_kv_build<true>` (`runtime_ops.hip:1366-1410`): `win_count=span=128+r-1`; grid `=span+r*512` matches `topk_n=rows*512`; `j=row-win_count`, `qrow=j/512<rows`, `col=j%512`; `avail=(p0+qrow+1)/cr`; `-1`/`UINT32_MAX` masked, `<-1` or `>=avail` rejects `HM_INVALID_ARGUMENT` + zero row; `gather_latent` bounds page table `<8192`, `page<page_count`. `kv` row ≤8334 vs capacity 328,000 rows; `idx` safe. `k_decode_update` (`1427-1452`) width 640, `out` max 16*640=10240 vs 4096*640; `row_idx=index+span+r*512` equals builder's self row; `row_picks<avail` masks stale/negative safely.
- `decode_gather` (`5352-5366`): `pa.n=kWindow+r-1+r*512` matches grid and `attention_index` bound; `attn_idx_batch` static_assert exact 40960B = 16*640*4; `attn_kv/idx` far under capacity.
- `k_compress_step` (`runtime_ops.hip:780-801`): unified decode zeroing covers every `end>=rows` block (fixes odd rows); state commit loop unchanged; pairs grid `(rows+1)/2` ≤8; `comp_kv_pairs` slice capacity 8192 floats/row >> 8*1024; `k_decode_groups` live formula matches `gcount=ceil` for cr2 and `count` for cr1; empty `last=1,start=0,tables=scratch=kv_page_slot_count` and pack page_count `+hip_graphs`; test parity updated.
- `k_dspine2_cand_score_shard_compact` (`runtime_ops.hip:4522-4546`): pack `col:16|c:10|b:4`; host guards `head_rows<=65536`, `head_off+head_rows<=kVocab`, `c<1024`, b<16; kernel revalidates `col<head_rows,c<k_cand` reject; `entry_count<=tail_id_count<=114688` < `dspine2_cand_ids` capacity 131072; host `dspine2_rank_ids` reserved 393,216 slots; `tx` zero=old out-of-shard semantics, invalid=-inf, owned dot; nonfinite rejects.
- `route_schedule<…,3>` (`linear.hip:1980-1995`, `router.hpp`): `TopK` template correct in ids/weights stride; `build_schedule` uses `p.topk` everywhere, `job_mask` 48 bits fits u64, `collect_jobs` max dup per expert ≤rows≤16, `route_schedule_and_quant` quant grid covers `m*k/32`; legacy `small_schedule`/`dedup_schedule` topk6 untouched. `route_row` math matches `k_moe_route` for topk3 (same softplus/sqrt, total order, tie min-ID, weight formula); only adds NaN reject.
- `dspine2_moe_top3` (`dspine2.cpp:70-112`): `gate_bias_all` null now E_LOAD; fused top3 only rows≤16 & (tier1_fusions or non-u2); u2 fused requires macro+e.tier1 consistent (`runtime_options` rejects tier1 if macro0); fallback old path preserves U2.

### Device error mirror / spin sync
- `k_signal_seq` (`runtime_ops.hip:890-901`): device load `device_error` ACQUIRE/AGENT after all stream work; if err store mirror RELAXED/SYSTEM → `__threadfence_system()` → flag RELEASE/SYSTEM. CPU (`collectives.cpp:132-133`, `1016`) arm-acquire flag then acquire mirror; release/acquire + system fence is sound on coherent host page; mirror at `flag+64` separate cache line.
- Timeout path (`collectives.cpp:142-146`): increments timeouts, **does `hipStreamSynchronize`**, returns `mirrored=false`; `check_device_error:1019` then D2H reads `device_error` after sync → cannot miss error; signal-launch/sync failures return false→E_HIP.
- Clear (`992-1000`) clears mirror host + mapped host or queues `hipMemsetAsync(device_error)`; every step entry clears (`engine.cpp:1589,2215` vision `2432`), fresh mirror per step/tenant; no stale read across requests. `workspace_free` still `explicit_bzero(gpu_sync_flag,4096)` before free (`engine.cpp:540-545`) and nulls mirror. Mapped device_error path unchanged (sync+D2H).
- Residual: `sync_producer` normal call still ignores device error until explicit `check_device_error` calls (same contract as eval11); no new missed path.

### Tenant isolation / purge / revocation
- Graph kernels take per-step `DecodeState` (`d.table/ring/state/picks/engram`, `forward.cpp:1704-1715`) via fixed `e.decode`; long-attn uses fixed `e.topk_pos`; no seq/token/prefix pointers baked; `graph_eligible` requires `captures.size==0`, `slots==1`, `spec_verify==(rows>1)`. `reuse` exclusion `!(long_attn && is_index_source(layer-1))` (`forward.cpp:1043-1044`) forces topk rebuild at 3/9/15/21/25/29/33/37 after indexer refresh; layers0/1 cr0 no topk. Purge/revoke pages+pages table handled per seq; `long_attn_warmed/ffn_warmed/warmed` + graphs cleared in `workspace_free:496-503`.
- DSpine2 `rank_ids` compact prefix is uploaded by size; stale tail never read; scrub on reset `engine.cpp:283`; only stale host token-ids per current step same class as `step_ids`.
- `arg_host_buf` P0 aside, DecodeState offset 0..64 doesn't overlap meta start64; head readback P0 only tok; valid uncorrupted.

### `ffi.rs` / `scheduler.rs` / 4D
- `wide` (`ffi.rs:3354-3363`) all-greedy temp==0 exact; runtime `spec_greedy=!(temp>0)` mismatch only for negative/NaN temp (narrower only, safe). `seed_drafts_for` still scoped `guard.query(seq.scope,..)`, template branch cap32, suffix6..9 31, ≥10 32, single-slot config max; mixed batch seeds false; no scope/prefix/armor change.
- `verify_drafts` (`runtime_internal.hpp:671-676`) skips trim for sampled/offer; `SuffixStats::trim` safe for ready0 (returns0), ready≥1 returns≥1, p∈(0,1], no NaN/overflow; observe count/valid_rows means `rejected += emitted<count` correctly (full run censored, max_tokens truncation biases conservative).
- `step_plan_build` single-slot uses trimmed count with active1; `batch_draft_counts` active2/3 all greedy uses trim+active decay; counts consistent; `allocate_drafts` ≤576 rows.

---

## 4. Verdict

**`BLOCK`** — fix the P0 `arg_host_buf` readback/meta overlap (`forward.cpp:2442-2458` + offset ≥ `8*kSpecBatchRows` or stack-save tok/valid) and add long-graph/sparse/compact/fabric parity + warm-slot RSS/VRAM measurement. P0 is a real lossless/crash regression reached by normal concurrent suffix / long-suffix verify (>16 rows). P1 RAM measurement is required before calling 3.25 GiB safe; all other audited fail-closed/memory/ISA/hash checks are clean.
