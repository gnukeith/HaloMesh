# Stage 4 Security & Pre-Deploy Review: Candidate A v2 (Reviewer B)

Date: 2026-12-30
Base pin: Halomesh-dspine2 `db0143abed1c91c5c69f984f0cd69f7df934949d`
Containment: no ssh/scp/hipcc/hw-runs, no GPU, no model weights; source pins read-only; all local checks pinned via `nice -n 19 ionice -c 3 taskset -c 2`.

## 1. Artifact Digest Gate

All seven expected SHA-256 digests matched exactly.

| Artifact | Result |
|---|---|
| eval11 `overlay.patch` | MATCH `adeb85dc...a7beef8` |
| `cand_a_v2_delta_vs_eval11.patch` | MATCH `9e851b3f...b4eaee3` |
| `cand_a_v2_overlay_vs_b8.patch` | MATCH `3fd287f1...551508ac` |
| `cand-a-v2-cross/overlay.patch` | MATCH `3fd287f1...` and byte-identical to lab overlay |
| `runtime/libhalomesh_runtime.so` | MATCH `244722a0...3c1d52` |
| `kernel/libhalomesh_kernels.a` | MATCH `eeb6c92c...6455f4` |
| `kernel/libhalomesh_kernels.so` | MATCH `c603704e...2a63a` |
| `kernel/halomesh_kernel_bench` | MATCH `a0c460ba...cfe1b` |
| `cand-a-v2-cross/overlay.sha256` | MATCH overlay digest |

## 2. Patch Algebra & Source Provenance

- Extract `db0143ab` and apply eval11 overlay with `patch -F 0`: zero fuzz, zero rejects, zero stderr.
- Apply `delta_vs_eval11` on top with `patch -F 0`: zero fuzz, zero rejects, zero stderr.
- Extract `db0143ab` and apply `cand_a_v2_overlay_vs_b8` with `patch -F 0`: zero fuzz, zero rejects.
- `eval11 + delta` tree vs `overlay_vs_b8` tree: byte-identical (`diff -qr` clean).
- Reverse apply `overlay_vs_b8` on combined tree: clean; reverse `delta` then reverse eval11 returns byte-identical base tree.
- `git apply --check` forward and `-R` reverse both pass for overlay and delta.
- `cand-a-v2-cross/sources.sha256`: 433/433 files verify in both the cross `src/` tree and the reconstructed overlay tree.
- Cross build logs compile directly from `cand-a-v2-cross/src/`; source manifest timestamp precedes kernel/runtime binaries; no warnings or errors in kernel/runtime/transport build logs (runtime uses `-Werror`).

## 3. Checklist 1: `arg_host_buf` Alias Fix (P0)

Constants verified: `kMaxRows=8192`, `kAttnBatchRows=4096`, `DecodeState` host size 64 bytes, `kDecodeMetaOff = align16(sizeof(DecodeState)) = 64`, buffer size `8192*2*4 = 65536` bytes.
Static assert: `64 + 4096*14 = 57408 <= 65536` holds.

Pointer layout (pinned path `rows <= 4096`):
- `pos = base+64` `[rows*4]`
- `tok = pos+rows` `[rows*4]`
- `erow = tok+rows` `[rows*4]`
- `kind = (uint8_t*)(erow+rows)` `[rows]`
- `valid = kind+rows` `[rows]`
- Total end `64 + 14*rows <= 57408`. For `rows=2409`: end 33790.

All writers overlapping this tail and all consumers audited:
- `target_layers` DecodeState memcpy writes `[0,64)` with `sizeof(DecodeState)=64`, exactly disjoint from metadata at 64. Good.
- `HeadProjection::prepare` copies `head.source` to `[0,4*head.size)`. Overlaps metadata when `head.size > 16` (multi-spec/mixed), but this runs after the only CPU reads of `tok/valid/pos` (Engram hash loop before `target_layers`). `greedy_verify_picks` scores `arg_host_buf + rows + off` match `readback_args(e, head.size)` D2H layout with `head.size == rows` enforced for solo verify; multi greedy uses `picks` from prepare exchange. No stale metadata read.
- `readback_args` D2H writes `rows*8` bytes at 0. Max `rows=head.size<=8192` => 65536 fits exact. Stream ordered after metadata H2D; CPU metadata no longer read after prepare.
- `capture_prefix` / sharded verify `h_in/h_out` at words 8192..16384 (bytes 32768..65536) overlap metadata tail for `rows > 2336`, but run after metadata consumption; `scrub_host_staging` clears full buffer on purge/revoke.
- `spec.cpp` route/pick staging at `[0..]` and h_in/h_out only run in `propose_batch`/draft stages after target/head, before next step; no metadata consumer afterwards.
- Rollback: replaced `tok/valid` tail reads with stack `rb_tok/rb_valid` rebuilt from `plan.rows[run.row0+r]`. Bound check `valid_rows > kMaxRows` present; `valid_rows <= run.count`, `run.row0 + valid_rows <= rows <= kMaxRows`. `save_predecessor`/`mtp_seed` unaffected. No `tok.data/valid.data/pos.data` left after prepare.
- Integer overflow checks: `kAttnBatchRows*14` size_t, `meta_base+...` max 57408, `rows*4/8` <= 65536, `run.row0+r` <= 8192. All safe.
- H2D async race: metadata H2D enqueued first, then Engram hash CPU reads happen immediately before any `arg_host_buf` writer. Later writers are after `target_layers`; for graphs rows<=16 `head.source` copy <=64 bytes stays disjoint; eager prefill reductions sync via signal/event before head. Theoretical only; see hardening item H1.

Verdict checklist 1: PASS. P0 alias is closed for `rows in {17,18,64,2409}` and general `1..8192`.

## 4. Checklist 2: `k_signal_seq` & `device_error_mirror`

- Init: allocated only when `rdma_zero_copy && gpu_spin_sync`; base is 4096-byte coherent page via `coherent_alloc(4096)`; `mirror = flag_bytes + 64` (aligned 4, end offset 68 < 4096). Flag and mirror initialized/zeroed on init and on free (`workspace_free` zeros 4096, frees flag, nulls mirror).
- Null guards: mirror non-null implies flag non-null; `check_device_error` early returns if `!device_error`, enters mirror path only if flag and mirror non-null; `signal_seq` called with both pointers or both nullptr from `sync_producer_impl`.
- Ordering: kernel loads `device_error` with ACQUIRE AGENT (all writers use `atomicCAS`/reject in same device agent, stream-ordered before signal kernel), stores mirror RELAXED SYSTEM, then `__threadfence_system()`, then stores flag RELEASE SYSTEM. Host polls flag ACQUIRE, then reads mirror ACQUIRE. Ordering is valid.
- Fallback: on 20 ms spin timeout `sync_producer_impl` moves to `hipStreamSynchronize`, leaves `mirrored=false`; `check_device_error` then does blocking `hipMemcpy` of `device_error` and still detects error. No timeout drops an error.
- Clear path: `clear_device_error` zeroes mirror (host release) and device_error (mapped host or async memset on stream) at step/vision start under locks; every normal exit path reaches `check_device_error` (target layers at 2525, `finish()` at 2576, sampled rows 2874, dspine2 save 942, vision 570/892, fabric init 1234). Any returned EHIP sets `fabric_fatal` in run_step/worker/vision, so no error is silently cleared by next step.
- Kernel error from lane B streams is covered by existing event ordering in dual_prefill/pipe; mirror reads the same shared `device_error` as prior code.

Verdict checklist 2: PASS.

## 5. Checklist 3: Isolation, Suffix Limits, eval11 Invariants

- `wipe_seq_state`: adds only `explicit_bzero(&s.suffix_stats)`. `seq_reset`, `drop_sequences`, `workspace_free` all delete SeqState after wipe; new SeqState via `make_unique` value-initializes `SuffixStats accepted=0,rejected=0`. Purge/revoke device slot scrub path (`prefix.cpp`) clears `arg_host_buf` only after stream+lane B sync.
- `concurrent_suffix_limit`: `<=5 -> 0`, `6..9 -> 8` narrow / `31` wide, `>=10 -> 32`. Unit test covers boundaries `(5,6,9,10)`. `wide` only for `n_decodes in 2..=3` and ALL `temperature == 0.0`; mixed prefill path passes `false`; any sampled/nonzero NaN peer forces narrow, preserving step boundaries and RNG counters.
- Runtime `verify_drafts`: returns ready unless adaptive && suffix_hit && temp<=0 && no pending offer; `trim` only for greedy suffix-hit, per-seq stats; loop bounded `min(ready,31)`, `accepted>=31 && p>=decay` early return preserves long copies; no division by zero (denominator >=1), no NaN source (emitted>=1, finite decay in (0,1), loop returns >=1 when ready>0).
- `trim` gating matches Rust wide gating on the same batch facts; `SuffixStats::observe` skips prefill, EOS-terminal and empty emissions, and observes `(count, valid_rows)` on all ranks deterministically.
- eval11 invariants: delta touches 13 files; control-plane `http.rs/keys.rs/main.rs/prefix.rs` and tests untouched; runtime `prefix.cpp/snapshot.cpp/cp_graph.cpp` untouched; `hm_engine_revoke_scope`, `hm_engine_purge_scope`, session teardown, secret scrubbing, token ring `finished`, DispatchGate/revocation checks all remain. Delta removed 120 lines, only 5 trivial brace/return/else context lines overlap eval11 added lines.

Verdict checklist 3: PASS.

## 6. Checklist 4: ISA, Strings/PII, Rust Gate, Tests

- Independent `audit_isa.py gfx1151 -v` with ROCm LLVM tools on the three shipped binaries:
  - `kernel/libhalomesh_kernels.so`: 828 kernels, 6 images, 2020 wmma, 4530 bpermute, 1997 bfi.
  - `kernel/halomesh_kernel_bench`: 839 kernels, 7 images, 2052 wmma, 4564 bpermute, 1997 bfi.
  - `runtime/libhalomesh_runtime.so`: 1064 kernels, 7 images, 2104 wmma, 5028 bpermute, 2375 bfi.
  - Independent verbose line sets equal shipped `kernel-isa.log` / `runtime-isa.log` line-for-line after path normalization.
- Raw bundle readelf/objdump: all 20 `gfx1151` bundles wavefront 32, `vgpr_spill_count=0`, `sgpr_spill_count=0`, `private_segment_fixed_size=0`, `uses_dynamic_stack=false`, 0 FP64/scratch instructions.
- New kernels present in ISA: `k_signal_seq(..., device_error, mirror)` 3/12 VGPR/SGPR, `k_attn_kv_build<true>` 10/26, `k_decode_update` 12/28, `k_dspine2_cand_score_shard_compact` 30-51 VGPR, `route_schedule*<...,3u>` 50 VGPR, max LDS 58448 < 64 KiB.
- PII/path scan: `strings` on runtime.so, kernels.so, kernels.a, bench: 0 hits for `/home/`, `/Users/`, owner user/email, RFC1918 IPs, study/cand paths. Patch added lines: no home paths, no emails/IPs, no em-dashes.
- Rust on reconstructed overlay (CPU 2): `cargo fmt --check` RC 0; `cargo clippy --offline --all-targets -- -D warnings` RC 0; `cargo test --offline --lib` 93 passed, 0 failed, includes `ffi::tests::concurrent_suffix_widths`.
- Shipped host test logs: kernel 14/14, runtime 10/10 (includes `test_cand_a_v2_regressions`), transport 3/3.

Verdict checklist 4: PASS.

## 7. Other Delta Spot Checks (non-blocking but verified)

- `k_dspine2_cand_score_shard_compact`: 16-bit col bounded by `head_rows<=65536`; 10-bit cand bounded by static_assert `kDspine2Pass1TopK<=1024`; 4-bit batch bounded `kDspine2Slots<=16`; entry buffer `tail_id_count >= bs*k_cand`; tx memset covers `bs*k_cand`; out-of-shard 0 contribution matches old kernel; invalid vocab -INF preserved. No OOB.
- Sparse long graphs: `pa.width=kWindow+kIndexTopK=1536`, max out index `wcount+topk-1<=1535`; `row_idx=index+span+r*topk` matches `k_attn_kv_build` layout; `picks<avail` guards; `pa.n` upper bound covers `span+rows*topk-1`; reuse path only after same-source index compile (guard `is_index_source(layer-1)`).
- Decode graph shapes 1..16, `k_decode_groups` blockDim 64 > 16*2 tables; `k_compress_step` decode zeroes inactive pair; long/short graph caches sized `16*kLayers*slots` with bounds check.
- topk3 MoE route: `route_weight(mine,total,rounded)` matches old `mine/(total+1e-20)*1.5`; tie-break and raw sqrt-softplus match; `TopK==3` propagated to shared arrays, `build_schedule` reads `p.topk` validated 3; u2 gated on `HM_TIER1_EAGER_FUSIONS`.

## 8. Non-Blocking Hardening Suggestions

- H1: `arg_host_buf` tail metadata still overlaps `head.source` copy / readback D2H above word 16. Today safe because plan.rows replaces tail reads, but worth a comment + debug assert that no tail consumer runs after `projection.prepare`, or give metadata its own dedicated pinned staging region to make alias-proof by construction.
- H2: mirror at +64 assumes 64B line; touching +128 (same 4KB page) would avoid false sharing on 128B-line parts and still fit. Purely cosmetic.
- H3: regression test for rows=2409 reproduces rollback copy but not a full `forward_execute`; a debug-only check that `pos/tok/kind/valid` equal `plan.rows` post-readback would catch future regressions.
- H4: `hm_topk3_dedup_schedule*` accept `m=1` (unlike topk6 m>=2) and only check `aligned(logits/bias,4)`; aligned(nullptr) is true, same pre-existing pattern as topk6, but explicit non-null checks would be cleaner.
- H5: SuffixStats magic constants (18800640.0, 14505089344.0) are model/hardware tuned; add units comment so future tuning does not break parity. Also note `spec_greedy` treats temp<=0/NaN as greedy while Rust wide check is `==0.0`; mismatch is conservative and deterministic, but clamping temp at ingress would make the two predicates identical.
- H6: optional readiness tag bump if mixed old/new binaries on one cluster should fail preflight quickly; functional wire plan is unchanged, so not required.

## 9. Verdict

All blocking checks (P0 alias, mirror ordering/null/bounds, clear/latch paths, per-seq scrub, eval11 preservation, zero-fuzz algebra, manifest parity, ISA wave32/spills/scratch/FP64, PII strings, fmt/clippy/lib tests) pass with independent evidence. No blocking defect found.

APPROVE
