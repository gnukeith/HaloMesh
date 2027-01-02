# Stage 2/3/4 Pre-Deploy Security & Correctness Review — `flash_combined_layer_bench` (LD-DEC11)

[Local workflow details omitted.]
Target dir: `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/flash_combined_layer/`  
Run mode checked: default `--reps 10 --warmup 2 --flush-mb 64` (also bounded CLI sweep)  
Verdict: **APPROVE** — 0 CRITICAL / 0 HIGH; 4 non-blocking LOW/INFO notes.

Containment: only read from the pinned dir + `round-aa-cross`/`HaloMesh-dspine2`; no ssh/scp/hipcc/GPU run/hw-runs; all CPU work pinned `nice -n 19 ionice -c 3 taskset -c 4`; report is the only repo file written.

---

## 1. Artifact integrity (start == end)

| File | Start SHA-256 | End SHA-256 | Match | Mode/Size |
|---|---|---|---|---|
| `flash_combined_layer_bench` | `19a006a1066663a9794df6d5acde0f7659c8223a56118fe6dc590fb81b763106` | same | YES | `0555` / 595,328 B |
| `flash_combined_layer_spec.hpp` | `4eef1d0f9335c0399542485ee6c9d93a457b4478ae202a60314f11bac230bbbe` | same | YES | `0644` / 36,436 B |
| `flash_combined_layer_gfx1151.hip` | `015d791859206675f81cba33341cc23acaf3015c77f42e75f0be225bf47fe8a0` | same | YES | `0644` / 25,629 B |
| `flash_combined_layer_bench.hip` | `b06c35f410e8fd270752ee992df9de18634148dbf7907737ca9e299fbf28baef` | same | YES | `0644` / 65,412 B |

No writes occurred in either pinned directory; all 4 hashes identical at start/end.

---

## 2. ISA audit (reproduced start and end)

Command (CPU 4):
```sh
PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" \
  nice -n 19 ionice -c 3 taskset -c 4 \
  python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 \
  .../flash_combined_layer/flash_combined_layer_bench
```
Result (exit 0, start log == end log == shipped `audit.log` byte-identical):
```
flash_combined_layer_bench gfx1151 wave32, zero spills, scratch and FP64
{'kernels': 44, 'images': 1, 'wmma': 0, 'bpermute': 415, 'bfi': 28}
```
- 44 kernels, 1 `gfx1151` image, wave32, `vgpr_spill_count=0`, `sgpr_spill_count=0`, `private_segment_fixed_size=0`, `uses_dynamic_stack=false`, zero `*_f64*` / scratch symbols.
- New kernels: `qo_raw_fill` 8/12 VGPR/SGPR, `qo_packed_sm_fill` 7/16, `qo_packed_nib_fill` 11/18, `shared_w2_fill` 7/12, `prep_kernel` 7/21 (0 LDS), `v3_bridge_kernel` 22/42/1028 B LDS (3 bpermute, 0 BFI), `residual_add_kernel` 12/23 (0 LDS), `flush_mall_kernel` 9/11.
- `dsa_legacy::dsa_m1_kernel` 45/38/39,240 B LDS/1 BFI; `dsa_legacy::dsa_m4_fused_kernel` 61/40/29,748 B LDS/1 BFI — both < 64 KiB LDS, 0 spills.
- `dsa::dsa_m4_splitk_attn_kernel` 58/26/16,420; `dsa_cp3_merge` 13/19; `gdp_m4_fused<final_state>` 60/30/1,024; `bf12_csr_gemv` variants ≤35/48/8,208; `relu2_w2_v3_dense/gated` 90-93/52-53/8,192; `w2v2` ≤51/40; all 0 spills/scratch/FP64.

### v3_bridge_kernel disassembly spot-check (extracted to /tmp, now removed)
3× `s_barrier` after LDS init (write mask), after wave loop before `s_unsafe` read, after `s_masks |= unsafe` write; `ds_bpermute_b32` ×3 (xor 4/2/1); `ds_or_b32 ... offset:1024` for shared `s_unsafe`; per-wave `v_readlane` broadcast; 2× `global_atomic_or_b32` only on error-flag paths. Matches source barrier/shuffle layout exactly.

---

## 3. Binary security / hygiene

- **ELF/NEEDED:** x86-64 PIE, not stripped, debug paths only `/usr/src/debug/glibc-.../stdlib` (no `/home/...`). Direct `NEEDED`: `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` (`ldd` adds only HIP/HSA/DRM/numa/z transitive libs; no curl/ssl/socket).
- **`nm -uC`:** only HIP buffer/event/launch/sync API (`hipMalloc/Free/Memcpy/Memset[MemsetAsync]/MemcpyAsync`, `hipEvent*`, `hipLaunchKernel`, `hipDeviceSynchronize`, `hipGetDevice*`, `hipGetLastError`, `__hip*Register*`) + stdio/strtol/strcmp/mem*/math + C++ runtime. Zero `open/fopen/read/write/socket/connect/system/popen/exec/fork/dlopen/getenv/hipStreamCreate/hipLaunchCooperative*/hipDeviceReset/hipModule*`.
- **`strings -a`:** zero `/home/`, usernames, hostnames (`framework-3`, `halomesh`, `dspine`, `.t3`, `worktree`), emails, IPs, URLs, or secret/token strings; only benign `BENCH_*`/`PARITY_*`/`A32_*`/usage/format + glibc debug paths.
- **CLI parser:** strict pair loop, `strtol` rejects non-numeric/trailing/overflow/negative, `--reps 1..1000`, `--warmup 0..1000`, `--flush-mb 1..64` (flush allocation fixed 64 MiB), unknown/missing exit 2, `--help/-h` exit 0. Replica harness on CPU 4: 16/16 cases PASS (defaults, min/max, help, reps 0/1001/-1, warmup 1001, flush 0/65, unknown, missing, nonnum, trailing, overflow, empty warmup→0). Empty `""` val for `--warmup` parses 0 (bounded; harmless INFO).
- No env knobs, no file I/O, no host memory-mapped weights, no fallbacks: every HIP call goes through `HIP()`→exit 1; launch contract errors `require`→exit 1; timed reps re-check all 16 error words each launch; parity failure exits 1.

---

## 4. New-kernel safety (bounded loops, barriers, OOB)

- **`qo_raw_fill_kernel` / `qo_packed_sm_fill_kernel` / `qo_packed_nib_fill_kernel` / `shared_w2_fill_kernel`:** grid-stride `idx < N*K` (or `N*k_pad`, `N*k_pad/2`); totals 31,719,424 / 31,719,424 / 15,859,712 / 13,697,024 fit u32; `n=idx/K`, `k=idx%K`; no barriers. Layout constants audited: `row_ptr=128`, `csr=22,672`, `sm=45,312`, `nib=31,764,736`, packed total `47,624,448` == `layout_for(5632,5632,5632).total_bytes` == `kQoPackedBytes` ≤ `kQoSlotBytes=63,438,848`; sm write ends exactly at `nib`; nib ends exactly at packed total. `inv[256]` indexed by `(bf16>>7)&0xFF`; `shared_w2_fill` col-major `w_col[k*N+n]` matches host `shared_bf16_bits(k,n)`.
- **`prep_kernel`:** launch `gx=ceil(limit/256)` (`limit=max(n_q=T*8192, n_shared=T*2432)=T*8192`); loops bounded `idx<limit`; `q_out` guarded `nullptr` (GDP) & `idx<n_q`; `w1_x`/`shared_x` bound checks; `t=idx/dim`, `k=idx%dim`; `keep_bits[t*76+(k>>5)]` ≤ 4×76 words; `proj[t*5632+(k%5632)]` in bounds; no shared/barriers. (Note: `n_latent=T*1536` is not in `max(...)`, but is strictly covered because `8192 > 2432 > 1536` for fixed geometry — see LOW-1.)
- **`v3_bridge_kernel`:** grid `(U=10)`, block 256; `bad_launch` checks dims/pointers/alignment (`mid` 16 B, `route` 8 B, etc.) + `compact_dim_error(M,top_k,num_experts)` + `route_entry_error(entry)` + `wave32_ok_dev()`; uniform early returns before any barrier; noExpert branch loops stride 256 over `G`, `32`, `32*G`; `G=K>>5=75 ≤ kMaxBlocks=256` (`K<=8192` checked) so `tid<G` init + `s_masks[G]` safe; `base` loop stride `8*4=32` covers g 0..95, all guarded `g<G`; per-8-lane `xor 4/2/1` combines 8 chunks of 4 bits → full 32-bit word; chunk==0 lanes atomicOr `s_unsafe`; 3 uniform `__syncthreads()`; escalation `s_masks[tid]|=unsafe` all g then barrier before masks/glists write. `safe_e = safe + eid*G*32`, `eid<num_experts=10`; float4 load `mid[row*K + (g*32+4*chunk)]`, `K%32==0`, offset %16==0, max col `K-4`; rows `o0..o3 < M*top_k ≤ 40`; glists `(z*32+j)*G + cnt`, `cnt ≤ G ≤ 256` stored u16, `g ≤ 255` stored u8. Device logic re-derived vs `bridge_entry_host` and upstream builder: seeds `w1_active|w1_force|w2_force`, scans only chunks with any seed bit (W1 active has every nonzero-mid bit, so no missed nonzero/unsafe), ORs unsafe bits across all groups exactly like host; matches on all 6 configs (`bridge_builder_mismatch=0`, `force=0`).
- **`residual_add_kernel`:** `total=T*5632` (4→22,528, 1→5,632), grid 88/22, top_k=10 fixed loop; DSA `mixer_stride=8192`, max idx M4 `3*8192+5631=30,207 < N*D=32,768`, M1 `5631 < 8192` written by M1 kernel; GDP `stride=896`, max `3*896+895=3,583 < 4*896=3,584`; routed max `(3*10+9)*1536+1535` inside `slot_out[40*1536]`. `fc_add` = strict `v_add_f32` device / volatile add host, same order as `residual_add_reference`.
- **`dsa_legacy` (`dsa_m1_kernel`, `dsa_m4_fused_kernel`):** `shape()` traps on wave!=32/grid!=1/block!=L (`L=512` M1, `1024` M4); rows/p0/n checks before barriers; `failed`/`counts`/`stats` init + barrier; per-tile mask load `id<B` zeroes out-of-range rows so `plan[base+r]` never dereferenced when mask==0; validation of pos/mask/sort/bound; `factors/score` written+read under same mask condition; final `counts[i/H]>K`, empty/nonfinite error flags; LDS ≤39,240 B. `splitk_attn` traps grid/block; validates `S, n, rows, p0, lo, hi` (split0 lo=0, last hi=n, lo≥0, hi≤n), re-validates sorted plan/pos/mask per split; `split_states[split*N+tok*H+head]` and `split_counts[tok*S+split]` only within 20*N / 20*M allocations; barriers around shared `s_kv` ring. `merge_body`/`cp3` handle `out=nullptr` (A32 rank pass), validate split counts `0..K`/total≤K, state emptiness/nonfinite, bounds `r*N+i`, `i*D+col0`; trap grid=N block=128.
- **`flush_mall_kernel`:** `words=flush_mb*262144 ≤ 16,777,216` (64 MiB buffer exact), `gx=min(ceil(words/256),1024)`, u32 loop no overflow.
- **Inherited verified kernels:** `bf12_csr` params validated (`K=5632 %128==0`, `Kp=k_pad`, aligned ptrs, `nnz`), `relu2_w2_v3` gated/dense `w2_v3_dim_error` + bad-launch, `w1_fused/unfused/bitmask`, `w2v2` build/dense/gated/reduce (`K=2432%16==0`, list sorted/≤K, replay path), `gdp_m1/m4` shape trap (`grid.x<=40`, block 512); GDP baseline 4×M1 `cache/raw/out` offsets `t*heads`, `t*heads*C`, `t*heads*V` match host; M4 final-state `advance(count=4)` = 4×`count=1`; state/hist pointers (`hist=state+heads*V*K`) match capture reads.

---

## 5. Memory budget + benchmark honesty

Verified with host `sizes.cpp` and `stage_check.cpp` on CPU 4:

- Actual `DeviceBuffers::alloc_all()` sum = **212,504,020 B** vs `kGpuBytes=212,508,120 B` (4,100 B slack = 4096 stage slack + 4 DSA extra); runtime `allocated > kGpuBytes` check passes. `sizeof(w1/relu2 CompactRouteTable)=320` each; `dsa::State=1032`, `gdp::Row=3088`, `F16=1024` match budget terms.
- Major explicit GPU: Q/O slot 63,438,848 (raw max; packed 47,624,448), W1 19,584,000, W2 19,584,000, shared W2 27,394,048, flush 67,108,864 (always full 64 MiB), DSA 11,900,352, GDP 925,568, stage 2,572,436 → **202.663 MiB GPU**.
- Host bound 32 MiB: measured all-6-stage-oracle + DSA M4 U2048/8192 + M1 harness peak RSS **19.7 MiB** (`maxrss=20,188 KB`, wall 2.79 s); adding parity `ArmData` pair (~2.6 MiB) + split/merged readbacks (~3.9 MiB) ≈ 26–27 MiB < 32 MiB.
- **Total = 246,062,552 B = 234.66 MiB < 256 MiB** (and < 240 MiB static_assert). Target `MemAvailable ~4.6 GiB` → ample.
- **Timing includes B work:** `launch_layer_body` B branch: packed Q/O → prep → split-K attn+merge → fused W1 → **`launch_v3_bridge`** (mark4→mark5) → gated W2 → **`launch_build_active_t` + gated shared + reduce** (mark6→mark7) → residual (mark7→mark8). `timed_arm` records start event after `setup_arm` + `flush_and_sync` (64 MiB write kernel + `hipDeviceSynchronize`), stop after residual; no sync inside window. Every rep re-runs `setup_arm` (Q/O fixture regenerated outside timer; A raw 60.5 MiB / B packed 47.6 MiB) then 64 MiB flush+sync → cold HBM read. AB/BA alternates per rep, median per arm; stage breakdown is a separate cold pass.
- **Parity gate before timing:** `run_config` does `run_parity_config` (A and B separately vs canonical host refs: proj/prep/mixer/w1 mid+masks/bridge/w2/shared/shared_list/gdp+state/final all bit-exact; DSA enc split/merged/counts/out bit-exact and `≤2e-5` vs fp32; A/B direct diffs 0; all 16 err words 0) then `bench_fail` exits 1 on any mismatch. `A32` probe exits 1 on fail. All 6 `StageRef`s built host-side PASS: `bridge_builder_mismatch=0`, `force_nonzero=0`, W1/W2 err 0, `active_slots_nonzero` matches list for M=1; DSA host `maxabs = 2.012e-7` (U2048) / `2.459e-7` (U8192), M1 ok.
- **Output honesty:** 15 configs (`dsa M4 U2048/8192 ×3 s`, `dsa M1 U2048 ×3`, `gdp M4/M1 ×3`); `SKIP` line documents M1 U8192 limit K=2048; `ROUND_PROJECTION` explicitly labeled `"[40-layer single-rank layer sum; excludes RDMA collectives & LM head]" = 12*DSA + 28*GDP`; 9 projection lines (M4 twice for U2048/U8192 + M1). `BENCH_VERDICT PASS` only if A32 ok; timed/breakdown errors exit immediately.

---

## 6. Host test build/run (CPU 4)

```sh
flags=(-std=c++20 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -D_GLIBCXX_ASSERTIONS -march=native)
# g++ 16.x, clang++ 23.x, clang++ -O1 -g -fsanitize=undefined -fno-sanitize-recover=all
# ulimit -v 1048576; all runs nice -n 19 ionice -c 3 taskset -c 4
```
- All 3 binaries exit 0; stdout byte-identical (gcc==clang==ubsan), **576 bytes, SHA-256 `7fdf1c5b96ef79ab84366c115e24c1c1948eefda28548db4b86b8d186c0ebfdb`** — matches shipped `REPORT.md`.
- Key lines: `BUDGET ... total_bytes=246062552 total_mib=234.66`; `QO lut_head=122 inv130=15 layout_bytes=47624448 csr=1 small_raw_pk_diffs=0`; `W1W2 U=10 zeros=86400 active_pop=2400 w2_hash=d72f2fc591e4269d bridge_mismatch=0 underflow_groups=4`; `SHARED_W2 active=365 zeros=2067 hash=5528ce742625c028 sample_rows=4 parity=0`; `RESIDUAL hash=17a2dc6deaac2b45 negative_control=1`; `A32 dense=0/1 M1_M4_diffs=0`; `GDP h=4 M1_M4_diffs=0`; `HOST_TESTS_PASS`.

---

## 7. Findings (none blocking)

- **LOW-1 (fragility):** `prep_kernel` / `launch_prep` compute `limit = max(n_q, n_shared)` and omit `n_latent`. Safe for fixed geometry (`8192 > 2432 > 1536`, T>0) and T∈{1,4}, so all `w1_x` written; would silently truncate if `H*D` or `kSharedK` dropped below `kFlashW1Latent`. Consider including `n_latent` in future edits.
- **INFO-1 (contract assumption):** Bridge seeds mask with `w1_active|w1_force|w2_force`; if W1 ever emitted `-0.0`, bridge would keep that bit while upstream `build_entry_masks_lists_host` ignores `-0` and would clear it. `w1_relu2_f32` contract says output is never `-0` (`y=±0 -> +0`, finite y<=0 -> +0), NaN/Inf escalate to all groups identically; verified `bridge_builder_mismatch=0` on all 6 configs. Fine as-is; comment already notes defensive `-0` force bit.
- **INFO-2 (`residual_add_kernel` validation):** no bad-launch/mixer_mod>0 guard inside kernel/wrapper; internal callers pass fixed safe strides (8192 DSA / 896 GDP) and aligned hipMalloc buffers; OOB-safe here. Add guard only if reused generically.
- **INFO-3 (parser nit):** `--warmup ""` and `--warmup +5` parse via `strtol` (0 / 5); all accepted values still clamped 0..1000, unknown flags rejected exit 2; harmless.

---

## 8. Exact safe CLI invocation on `framework-3`

From the pinned dir (verify hashes first relative to dir, no `sha256sum -c SHA256SUMS` absolute-path coupling):

```sh
cd /workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/flash_combined_layer
sha256sum flash_combined_layer_bench flash_combined_layer_spec.hpp \
  flash_combined_layer_gfx1151.hip flash_combined_layer_bench.hip
# expect:
# 19a006a1...  flash_combined_layer_bench
# 4eef1d0f...  flash_combined_layer_spec.hpp
# 015d7918...  flash_combined_layer_gfx1151.hip
# b06c35f4...  flash_combined_layer_bench.hip

nice -n 19 ionice -c 3 taskset -c 4 ./flash_combined_layer_bench \
  --reps 10 --warmup 2 --flush-mb 64
```

Expected on success: exit 0; `BENCH_DEVICE arch=gfx1151 wave=32 reps=10 warmup=2 flush_mb=64 ... budget_total_mib=234.66`; `A32 dense=0/1 ... verdict=PASS`; **15** `PARITY ... verdict=PASS`, **15** `PARITY_AB ... diffs=0`, **15** `RESULT ...`, **30** `STAGES ...`, **1** `SKIP ... M=1 U=8192`, **9** `ROUND_PROJECTION ...`, `BENCH_VERDICT PASS budget_total_mib=234.66`. Any `BENCH_FAIL`, `PARITY ... FAIL`, `BENCH_TIMED_ERR`, `BENCH_BREAKDOWN_ERR`, or `BENCH_HIP_ERROR` exits 1 before/at timing. Peak explicit GPU 202.66 MiB / GPU+host bound 234.66 MiB < 256 MiB; 64 MiB flush allocated and used.
