# Stage 4 Security & Pre-Deploy Review: `relu2_w2_v3_bench` (LD-DEC6)

[Local workflow details omitted.]
Scope: `research128/flash/round-aa-cross/relu2_w2_v3/` binary + 3 sources + ISA + memory/safety/parity/timing honesty.
Verdict: **APPROVE**, zero blockers, 7 low/info notes below.

## 1. Pins and provenance

SHA-256 (all exact matches to brief):

| Artifact | SHA-256 |
|---|---|
| `relu2_w2_v3_bench` | `60823cbe9fec836fa5aaf456a9f9292d090891929ba230bb543299ddbe221e4f` |
| `relu2_w2_v3_spec.hpp` | `67ac544cf4dfd2c37a7b2543f82e056c77a1e23453fbb64e049935b1e859b1b7` |
| `relu2_w2_v3_gfx1151.hip` | `32104e1155fd40885c4af357edc9bccb27bb97396a5c84c439771007e5c898c6` |
| `relu2_w2_v3_bench.hip` | `c85371f7ff1eef08b7c67792e3ace1bb770cd603695e5781057c2e28c86ee805` |

Fatbin provenance: `llvm-objdump --offloading` extracts one x86 host blob + one `hipv4-amdgcn-amd-amdhsa--gfx1151` image (62,560 B). Extracted image is byte-identical (`cmp` rc=0) to `relu2_w2_v3_bench-hip-amdgcn-amd-amdhsa-gfx1151.out`; `.s` has 4 `s_endpgm` bodies and the same 4 signatures. Host suite `test_relu2_w2_v3.cpp` (Clang 23, `-O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror`) prints `TESTS_PASS`.

## 2. ISA audit (`audit_isa.py gfx1151 ./relu2_w2_v3_bench -v`, rc=0)

`PATH=/usr/lib64/rocm/llvm/bin:$PATH nice -n 19 ionice -c 3 taskset -c 2 python3 .../audit_isa.py gfx1151 ./relu2_w2_v3_bench -v`

```
VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL
90 53 8192 0 128 0 relu2w2::relu2_w2_v3_dense_kernel(...)
93 52 8192 0 128 0 relu2w2::relu2_w2_v3_gated_kernel(...)
23 40 1028 0 6 0 relu2w2::relu2_bitmask_build_v3_kernel(...)
6 9 0 0 0 0 (anonymous namespace)::relu2_flush_kernel(...)
relu2_w2_v3_bench gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 4, 'images': 1, 'wmma': 0, 'bpermute': 262, 'bfi': 0}
```

Metadata (`llvm-readelf -n`, all 4 kernels):
- `.wavefront_size: 32`, `.workgroup_processor_mode: 1`, `.uses_dynamic_stack: false`, `vgpr_spill_count: 0`, `sgpr_spill_count: 0`, `private_segment_fixed_size: 0`.
- `.group_segment_fixed_size`: dense/gated 8192 (2 tiles x 32 rows x 32 lanes), builder 1028 (256 masks + unsafe flag), flush 0. Matches source exactly.
- `.max_flat_workgroup_size`: 128/128/256/1024. `.uniform_work_group_size: 1`. `amdhsa.target: gfx1151`, metadata version 1.2.
- Static counts: dense 2 `s_barrier` (pass exchange + C>1 reuse), gated 2, builder 3, flush 0. No f64 instructions or `*_f64*`/`scratch_*` symbols. Atomics only `global_atomic_or_b32` (error/unsafe flags) plus libc `cmpswap` host-side.
- Loads: 9 `global_load_b128` total = dense/gated each one cached `off` + one `off slc dlc` (`__builtin_nontemporal_load`) nibble path + two scale `b128` (second `offset:16`); builder one `float4` `b128`. Confirms 16 B aligned load path and both C==1 streaming / C>1 cached branches. `v_fma_f32`/`v_fmac_f32_e32`/`v_dual_fmac_f32` present, no WMMA.
- Note: VGPR 90 (dense) and 93 (gated) exceed the old 72-VGPR design target from `REPORT.md`; see N2.

## 3. Binary hygiene (`ldd`, `nm -uC`, `strings`, `readelf`)

- `file`: ELF64 PIE x86-64, dynamic, with debug_info, not stripped, 144,904 B, BuildID `048778bc53f0e4cac7acc8f8b9fdbe7fb35c877a`.
- `ldd`: `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` plus HIP/HSA/DRM transitive libs. No RPATH/RUNPATH.
- `nm -uC` is only HIP runtime (`hipMalloc/Free/Memcpy/Memset/LaunchKernel/Event*/Device*/GetDevice*/SetDevice/GetLastError`, `__hipPush/PopCallConfiguration`, fatbin registration) + libc/libstdc++ (`fmaf`, `strtol`, `printf/puts/fprintf/fwrite/fflush`, `memcpy/memmove/memset`, new/delete, exception runtime). No `socket/connect/open/exec/system/popen/dlopen/getenv`, no `hipDeviceReset`, no `hipLaunchCooperativeKernel`.
- `strings -a` (1543 lines): no `/home`, `/Users`, username, `.local`, URLs, env knobs, weight paths. Only relative `relu2_w2_v3_bench.hip` + kernel mangled names + BENCH/VERIFY/RESULT format labels. Unique `DW_AT_comp_dir` is only glibc debug dir; no build-user path.
- Embedded labels cover all gates: `BENCH_ALLOC`, `BENCH_DEVICE`, `BENCH_MEM_BUDGET`, `VERIFY_BEGIN/RESULT`, `SWEEP_BEGIN/END`, 14-point `RESULT` format incl. `parity_diffs`/`err`/`build_err`/`verdict`, and all `BENCH_HIP_ERROR` tags.

## 4. Memory budget (exact, `size_t`)

Fixed GPU (`fixed_gpu_bytes()` = 71,586,004 B = 68.27 MiB), confirmed by binary `BENCH_MEM_BUDGET fixed_gpu=71586004`:

| Buffer | Bytes |
|---|---:|
| nibbles 36 x 1,843,200 | 66,355,200 |
| scales 36 x 115,200 | 4,147,200 |
| force 36 x 75 x 4 | 10,800 |
| safe 36 x 75 x 32 | 86,400 |
| mid 40 x 2400 x 4 | 384,000 |
| route table | 320 |
| masks 40 x 75 x 4 | 12,000 |
| counts 40 x 32 x 2 | 2,560 |
| glists 40 x 32 x 75 | 96,000 |
| out_dense 40 x 1536 x 4 | 245,760 |
| out_gated 40 x 1536 x 4 | 245,760 |
| err | 4 |
| **fixed total** | **71,586,004** |

- Default `--flush-mb 64`: GPU = 71,586,004 + 67,108,864 = 138,694,868 B (132.27 MiB). Host peak `upload_weights` vectors = 3,919,500 B (3.74 MiB); later sweep host vectors = 890,080 B (0.85 MiB); verify vectors < ~0.2 MiB. Actual peak ~136.0 MiB.
- Guard adds fixed 8 MiB host reserve: planned = 147,083,476 B = 140.27 MiB < 200 MiB (209,715,200 B).
- Max accepted flush = 123 MiB: planned 208,949,460 B = 199.27 MiB; actual GPU 200,560,852 B (191.27 MiB) + 3.74 MiB host = ~195.0 MiB.
- 124 MiB rejected before any HIP call (ran binary): `BENCH_MEM_BUDGET fixed_gpu=71586004 flush=130023424 host_reserve=8388608 limit=209715200`, rc=1, planned 200.27 MiB. `--flush-mb 999` -> `BENCH_ARG_BAD ... cap=256`, rc=1. Parser cap 256, budget check runs before `hipGetDeviceCount`.
- Loop bounds: make_mid gcd loop converges quickly for K=2400; reps/warmup <=4096; verify fixed; sweep 14 points; builder base loop `G<=256`; kernel passes `C<=4`, groups `G<=256`; flush grid <=1024 blocks x 256, `n <= 32,243,712` uint32; no user-sized host/device allocation beyond flush cap.

## 5. Safety / correctness audit by inspection

- Uniform barriers: dense/gated early returns (bad launch, dim, wave32, row0>=N, route error, kNoExpert) are all block-uniform; `pass<C` uniform from `route->entries[z]`; only `__syncthreads()` is after chunk-1 LDS write + conditional reuse barrier `pass+1<C`. `tile_valid` is wave-uniform and only guards compute/write, never the barrier. Builder early returns block-uniform (`z>=U` etc.); 3 barriers at fixed points; no barrier inside group loop.
- OOB: tile_valid + row0 guard covers N%64!=0 odd tile count; row_base = tile*64 + half*32 + r stays <N when tile<num_tiles; `mid` k=(g<<5)+j <K; route validated (`reserved==0`, mask subset M, slot<top_k, eid<num_experts); out_idx = m*top_k+slot <40; nibble offset max == (N/2)*K exactly, scale half max ends == N*G; LDS index max (1*32+31)*32+31 = 2047 (8192 B); builder float4 aligned 16 (col multiple of 4, K multiple of 32, mid aligned 16), `g*32+j0+3` < K; s_masks[g] with G<=256; `tid<G` <=255; glist/cnt compacted to <=G; counts read `z*32+j`, masks `z*G+g` with U<=40.
- Codegen matches mapping: `v3_nibble_offset` 16B uint4 rows 0..31 low/high nibbles, scales s0.x..s1.w rows 0..31, LDS chunk1->chunk0 same lane (p/half) combines j and j+16 then shfl_xor 8,4,2,1 with `p<8/4/2/1` matches `tree_reduce32_host` 16,8,4,2,1 exact operand order.
- Exactness helpers: verified over all 4096 (scale,nibble): `weight_from_panel == v3_weight_bits` 0 diffs, `v3_weight_fast_bits == v3_weight_bits` 0 diffs for scales 1..252, 0 error flags on fast path, all 256 scale-255 -> `0x7FC00000`. `v3_scale_word_bad`: 0 mismatches over 200k random words + single-byte sweep with valid neighbors. `safe_min_exp` floor-log formula: 0 violations (every nonzero finite product with E>=safe_field has floor log2 >= -100). Signed-zero proof holds since exact product matrix weights have <=2-3 sig bits and FMA zero-skip adds only +-0 to +0; CPU fixture + host guard test confirm.
- Cleanup: `DeviceBuffers`/`EventPair` RAII destructors run on every post-declaration return (verify fail, arg/alloc fail, timed fail); all 13 `hipFree` + event destroys, null-safe partial alloc; loop failure paths return 1. No reset/coop calls.
- Parser: `strtol` full-string `v<0||v>4096`, `--flush-mb` extra `>256`; malformed/missing/unknown tested rc=1; `--help` rc=0. `reps==0` coerced to 1; `warmup 0`/`flush 0` legal (flush buffer skipped). Empty string numeric arg accepted as 0 (N6).

## 6. Parity, timing, honesty evidence

Host simulation of exact `run_verification` fixture (Clang strict, CPU 2):
- `VERIFY_HOST u=2 rt=0 rterr=0 cpu_err=0xe gated_err=0xe canonical_vs_gated_diffs=0 out_elems=2048 negzeros=0 qnans=686 infs=651`.
- Error mask `0xe = kErrScaleNaN|kErrNonFiniteInput|kErrNonFiniteCompute`, so GPU `err_cpu==err_dense==err_gated` compare is non-trivial. Fixture exercises C=4 (both entries 4 passes), scale 0/253/254/255/1/2/120/127/252, +Inf, canonical qNaN, -0.0, subnormals, sparse rows 6/7, forced +1.0 neurons. GPU gate checks `cpu_dense_diffs`, `cpu_gated_diffs`, `dense_gated_diffs`, `build_diffs` (masks/counts/glists vs host builder), `build_err==0`, `err_match`, all `f32_to_bits`.
- Sweep geometry verified via host builder: M=4/U=36 has 32 C=1 + 4 C=2 entries; M=1/U=10 has 10 C=1. Numbers match artifact REPORT: s=0.85 act_neurons=14188 act_groups=2580 gated=14,875,756 traffic=16,924,780 red=78.90%; s=0.90 9505/2547/11,223,841; s=0.95 4786/2345/7,284,658. Byte formulas match kernel loads (768 B/active pair nibbles, 1536 B/active group scales, 64 B U counts/glists + 1 B/active pair).
- GPU gate per sweep point: zero output memsets, dense+gated parity launches, sync, full `out_elems=61,440` `f32_to_bits` compare, `err` and `build_err` readbacks, `verdict=PASS`; any fail sets `SWEEP_END parity=FAIL` and rc=1.
- Timing: AB/BA via `dense_first=(r&1)==0`, arm 0/1 swapped; `launch_flush` (64 MiB default) before every timed arm AND every timed builder rep; event start/stop per launch; dense/gated median + mean reported, build mean reported; dense logical (70,502,400) and full C-replay traffic (78,336,000) both reported; gated logical vs C-replay traffic both reported; `dense_gbps/gated_gbps` vs `*_traffic_gbps` transparent. `RESULT` fflush + final exit code.
- Expected run output: `BENCH_ALLOC ... total_mib=140.27 limit_mib=200.00`, `BENCH_DEVICE arch=gfx1151 N=1536 K=2400 G=75 arena=36 flush_mb=64 reps=10 warmup=2`, `VERIFY_RESULT ... parity=PASS`, 14 `RESULT` lines all `verdict=PASS`, `SWEEP_END parity_points=14 parity=PASS`.

## 7. Findings

Blockers: none.

- N1 (low, honesty label): `gated_traffic_bytes` multiplies only nibble bytes by `C` (`pass_nibble_bytes`), not scales/counts/glists for the 4 C=2 entries; undercount ~0.46 MB (~2.7% at s=0.85). `gated_bytes` logical and dense traffic are exact; both rates printed, so not misleading.
- N2 (low, perf): dense/gated VGPR 90/93 vs 72 design target in old REPORT; occupancy/perf watch item, not correctness (2 `s_barrier`, no spills).
- N3 (low, test coverage): sweep parity is GPU dense vs GPU gated + `err==0`; per-point CPU canonical only on special fixture. Same templated kernel arithmetic; host fixture canonical-vs-gated is 0/2048 diffs, so adequate.
- N4 (info): artifact `REPORT.md` header still says "not hipcc-compiled" while binary/audit.log are built+audited; stale doc line only.
- N5 (info): `safe_min_exp_field` value 255 sentinel unreachable for FP32 finite weights (max 176); harmless.
- N6 (info): empty-string numeric CLI value parses as 0 (`strtol` end==val, `*end==0`); harmless.
- N7 (info): gated kernel trusts builder `counts[j]<=G` and `list[i]<G`; builder guarantees and `bad_launch` validates pointers/alignment/dims; fine for standalone bench, note if reused as library.

## 8. Safe CLI invocation (artifact dir as cwd; default-equivalent args)

```
nice -n 19 ionice -c 3 taskset -c 2 timeout -k 5s 180s ./relu2_w2_v3_bench --reps 10 --warmup 2 --flush-mb 64
```

Local static checks pinned to CPU 2 used `nice -n 19 ionice -c 3 taskset -c 2 ...`; no ssh/scp/hipcc/hw-runs/GPU/framework/weights touched; artifact dir read-only; only untracked `work/review-micro9-sec/REPORT.md` written.

## Verdict

APPROVE
