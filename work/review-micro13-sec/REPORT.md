# Stage 2/3/4 Pre-Deploy Security & Correctness Review — `relu2_w2_v4_bench` (`LD-DEC10`)

**Reviewer:** Reviewer B (independent read-only audit)
**Verdict: APPROVE** (0 CRITICAL, 0 HIGH, 0 MEDIUM; notes/LOW below)
**Scope:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/relu2_w2_v4/`, read-only; all local checks pinned to CPU 6 with `nice -n 19 ionice -c 3 taskset -c 6`.

---

## 1. Pinned SHA-256 & mode (start = end)

| Artifact | Pinned | Start | End | Match |
|---|---|---|---|---|
| `relu2_w2_v4_bench` | `fd941778f10e5032915c8bc39b7c513ea79ce809b4cdc77cb385fc2e41fa2e2f` | same | same | ✅ |
| `relu2_w2_v4_spec.hpp` | `9e8cad7a2463b7e9bdbcb7fa8152490fdbb7f89086845c3d83047f51f485cead` | same | same | ✅ |
| `relu2_w2_v4_gfx1151.hip` | `6518a28c94c995b298a526f94b8cd5c5f716076bad522d059909bfd43ff20865` | same | same | ✅ |
| `relu2_w2_v4_bench.hip` | `86b54c73602174ec3bdba639fbde50f4e2ee86a186800846f4b3baeb0e81c6a8` | same | same | ✅ |

`stat`: `relu2_w2_v4_bench` mode `0555`. `SHA256SUMS` in the dir matches all four. Artifact dir mtimes unchanged (no writes).

### Source ⇄ binary reproducibility (stronger than SHA pin)
Rebuilt `relu2_w2_v4_bench.hip` with the pinned ROCm Clang (`clang version 22.0.0.rocm`) and exact flags (`-x hip -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 --rocm-path=/usr --offload-arch=gfx1151 -I.`), warning-free:

- `.text` SHA-256 rebuilt == shipped bundle: `b9b96e4822ac5e8a6f94488d7f43da007c8f9e2bacfccf409e398e3094424f64`
- `.rodata` (all 4 kernel descriptors) == shipped: `a2a89f1a379de4d9d56e01a8b9cf61d9506f96abaf24649cd22449cd8d12563d`
- Device disassembly line-identical except the objdump filename header.
- `audit_isa.py` on rebuilt object identical to shipped (`4/1/wave32`, VGPR `53/59/24/6`, LDS `16384/16384/1028/0`, `0` spills/scratch/FP64, `bpermute=37`).

---

## 2. ISA / `.kd` audit (reproduced)

Command (CPU 6):
`nice -n 19 ionice -c 3 taskset -c 6 env PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" python3 .../audit_isa.py -v gfx1151 relu2_w2_v4_bench`

```
VGPR SGPR LDS   WMMA BPERMUTE BFI KERNEL
53   63   16384 0    0        0   relu2_w2_v4_dense_kernel
59   54   16384 0    0        0   relu2_w2_v4_gated_kernel
24   43   1028  0    37       0   relu2_bitmask_build_v4_kernel
6    9    0     0    0        0   relu2_flush_kernel
... gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 4, 'images': 1, 'wmma': 0, 'bpermute': 37, 'bfi': 0}
```

- Matches expected **4 kernels, 1 image, wave32, VGPR 53/59/24/6, LDS 16384/16384/1028/0, 0 spills/scratch/FP64**.
- `private_segment_fixed_size=0`, `uses_dynamic_stack=false`, `wavefront_size=32`, `vgpr_spill_count=0`, `sgpr_spill_count=0` for all 4 (metadata); `max_flat_workgroup_size` 256 dense/gated/builder, 1024 flush.
- **Kernel descriptor / fp mode:** all four descriptors in `.rodata` carry `compute_pgm_rsrc1` high bytes `0xE0AF00xx` (`xx = 06/07/02/00` = gratulated VGPR−1): bits 16:17 = **denorm_f32 = 3**, bits 18:19 = denorm_16_64 = 3, bit 23 = **ieee_mode = 1**, round_mode_32 = 0, dx10_clamp = 1, fp16_overflow = 0; WGP mode / mem_ordered / forward_progress = 1. Recompiled `.s` confirms directives `.amdhsa_float_denorm_mode_32 3`, `.amdhsa_float_denorm_mode_16_64 3`, `.amdhsa_ieee_mode 1`, `.amdhsa_float_round_mode_32 0`. Strict-FP compile flags (`-ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero -Xclang -fdenormal-fp-math-f32=ieee`) are in the binary, not just the build script.
- FP instruction mix: `v_fmac_f32_e32` 121 + `v_dual_fmac_f32` 32 + `v_dual_add_f32` 60 + `v_mul_f32_e32` 84 + `v_dual_mul_f32` 50 + `v_add_f32_e32` 32; no FP64, no WMMA, no `v_mad_f32` contraction of mul+add. Explicit `__fmul_rn/__fadd_rn/__fmaf_rn` survive as strict ops.
- Barriers: 13 `s_barrier` = 5 dense (checked pass+reuse, fast C=2, fast C=1, fast C>2 pass+reuse) + 5 gated + 3 builder; all at block scope, none predicated/divergent. `ds_or_b32` = builder `s_unsafe` LDS atomicOr; `global_atomic_or_b32` = builder `err_flag`; dense/gated `err_flag` path is warp-aggregated (ballot/readlane OR over active lanes) then a 4-byte `global_atomic_cmpswap_b32` retry loop at the err_flag base only (no OOB, null/aligned-guarded).

---

## 3. Binary security & hygiene

- `ldd`: only `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` (+ vdso/loader). `readelf -d` NEEDED identical. No curl/openssl/ssh/network libs.
- `nm -uC`: only `fprintf/printf/puts/fwrite/fflush/strcmp/strtol`, `fmaf`, `memcpy/memmove/memset`, `new/delete/__throw_length_error/terminate`, and HIP runtime symbols:
  `hipGetDeviceCount, hipGetDevicePropertiesR0600, hipSetDevice, hipMalloc, hipFree, hipMemcpy, hipMemset, hipLaunchKernel, __hipPush/PopCallConfiguration, __hipRegisterFatBinary/Function, __hipUnregisterFatBinary, hipGetLastError, hipDeviceSynchronize, hipEventCreate/Destroy/Record/Synchronize/ElapsedTime`.
- **Absent:** `open/openat/read/write/socket/connect/bind/listen/fork/execve/popen/system/dlopen/getenv/mmap/munmap`, `hipDeviceReset`, `hipStreamCreate`, `hipModule*`, `hipLaunchCooperativeKernel`, HSA exec directly. (The `fwrite` import is `std::fprintf`/`FILE*` machinery; no file path strings exist.)
- `strings -a` (incl. `.debug_str/.debug_line_str`): **zero `/home`, `/root`, `/tmp`, user/project names, URLs, emails, private IPs**. Only distro glibc debug strings (`/usr/src/debug/glibc-.../stdlib`, `../sysdeps/...`) from linked CRT, plus own status/help strings.
- CLI bounds (verified on actual binary; exits before HIP init for bad/budget paths):
  - `--help` → 0.
  - `--reps -1|4097|abc|1x`, `--warmup 5000`, `--flush-mb 257|-5`, `--bogus 1`, missing value → exit 1 with `BENCH_ARG_BAD/UNKNOWN/MISSING`.
  - `--reps 0` coerced to 1; `reps/warmup` cap 4096; `flush-mb` int cap 256; `strtol` requires full consumption `*end=='\0'`, rejects negative/overflow (ERANGE > 4096). Harmless quirk: empty string / leading spaces parse via `strtol` (`--reps ""` → 0→1); no memory/safety impact.
  - Memory guard runs **before** any HIP call: `--flush-mb 128|129|256` → exit 1 `BENCH_MEM_BUDGET fixed_gpu=71586744 flush=... host_reserve=8388608 limit=209715200`. Max accepted flush 123 MiB = 199.27 MiB; default 64 MiB = 140.27 MiB.
- Kernel loop/bounds review (`relu2_w2_v4_gfx1151.hip`):
  - Entry guards: `w4_dim_error` (M 1..4, N%128=0, N≤65536, K%32=0, K≤8192, topk≤10, num_experts≤0xFFFE, M*topk≤40), dense/gated/build launch validators (block=256, grid_x≥ceil(N/128), grid_y=1, grid_z∈[1,40], alignment nibbles/scales 16, mid 16 for builder / 4 for scalar readers, counts 2, err 4/null-safe, glists/order nonnull). Invalid blocks set flag once from block(0,0,0) tid0 and return; uniform.
  - Extra blocks `tile >= N/128` return uniformly before any barrier; `z >= U` builder returns uniformly; `kNoExpert` entries return/zero before hazards.
  - G 1..256: dense C=1 `while(g+3<=G)` + tail (verified G=1,2,3,5), C=2 `g+2`, gated depth 3 (C=1) / 2 (C>1) + tail; list `cnt ≤ G`; `goff = g*N` and `goff<<4 = g*N*16 ≤ 2^28` fits uint32 (static asserts cap N*K offsets).
  - 32-bit fast-path offsets: `nib_off` max `(G*N*16)` = 268,435,456 <2^32; `sc_off` max `G*N` = 16.7M; `xoff` ≤ K.
  - LDS `s_a[2*16*128]` = 16,384 B; index `(t*16+pair)*128 + lane*4`, `t<CT≤2`, `pair<16`, `lane<32` → ≤4095; reduction loads all 16 pairs for row `tid<128`; float4 stores 16B aligned.
  - Bitonic `w4_bitonic_sort32`: lanes 0..31 full wave, `k≤32, j≥1`; keys desc / ids asc tie; sentinels lanes 16..31 key=0 id=16..31 sort after real pairs on key tie; slot formula `tid<8?2t:31-2t` = permutation 0..15; matches host builder slot-for-slot.
  - Uniform LDS barriers: all 13 `__syncthreads()` are unconditional block scope; pass loop barriers are `if (p+1<C)` with block-uniform C; builder barriers after uniform early-return checks; `tid==0` init `s_unsafe` before first barrier; builder mask loop has no barrier inside `if (g>=G) continue`.
  - Error path: per-thread `local_err` (ScaleNaN, NonFiniteInput, NonFiniteCompute) OR'ed into `err_flag` only if nonnull & 4-aligned; final output finite checked for every written row.
  - Route/output bounds: active slots validated `< top_k`, `o = m*top_k+slot ≤ M*top_k−1 ≤ 39`; outputs `out_idx*N + row`, row=tile*128+tid < N; mid `out_idx*K + k < 40*K`.

---

## 4. Lossless math & parity audit

**Weight decode (all 4096 = 256×16 combos):**
- Canonical `weight_from_panel` = nibble 0/8 → canonical `+0.0`; E2M1 m=0..7 → `{0,0.5,1,1.5,2,3,4,6}`; `sc=0` = `(e·2^-64)·2^-63` (two-step avoids FTZ), `sc=255` → `0x7FC00000`; else `e·2^(sc−127)`.
- Fast path (expert flag bit 0 = every scale ∈ [1,252]): LUT `kE2M1Bits` × `2^(sc−127)` with strict `__fmul_rn`; exact incl. subnormals (`sc=1,nib=1` → `0x00400000`), finite max (`sc=252,nib=7` → `0x7F400000`), nibble 8 → `+0` by LUT. Exhaustive host check 4096 combos, fast vs canonical `bits` equal for sc 1..252 (252 scales) — no mismatch.
- Checked path `w4_weight_bits`: m<2 magnitude formula, sign forced 0 when m=0 (nibble 8 = +0), sc=0 special, sc=255 overrides to qNaN; error bits exactly `(sc==0xFF ? ScaleNaN : 0) | (sc!=0xFF && nonfinite(wb) ? NonFiniteCompute : 0)`. Bit-identical to table across all 4096.
- Packer `all_scales_normal` clears on any `sc==0 || sc>=253`; header fast/checked selection uses only this flag (no per-word runtime scale check needed; correct because flag is per-expert).
- `w4_scale_word_bad` SWAR check (tested 21,034 vectors) present but unused by v4 kernel (kept in spec helper; harmless, host-tested).

**Safe-skip / signed-zero proof (crucial for gated==dense):**
- Builder masks: per `(g,j)` active if any active token `x` nonzero, OR force bit (any nonfinite weight at that `(g,j)`); unsafe if any nonzero x is subnormal (exp 0), exp 255, or `E < safe_min_exp[g][j]`; an unsafe neuron j sets bit j in **all** group masks → its list is `0..G-1` ascending. Kernel builder implements identical logic with 8-lane group OR-shuffles + `s_unsafe` atomicOr + force OR, and glists compacted ascending; host compare in verify/mutation tests.
- Why signed-zero matches: when no unsafe, nonzero products ≤ magnitude floor ≥ `2^-147` (integer multiple of `2^-147` given product ≥ `2^-100` and 48-bit significand) so accumulator can never become `-0`; skipped terms have `x=±0` and finite `w` (force guards nonfinite), producing `±0`, and `fma(w,±0,acc)` is exact identity for nonzero acc and `+0` for `+0` (RN: `+0 + −0 = +0`, `fma(neg,−0,+0)=+0`). Mutation 6 proves naive skip yields `0x80000000` vs canonical `0` while safe-guarded gated matches `+0`.
- Order exactness: per neuron FMA chain `g` ascending; paired neurons j/j+16 add (`step 16`, lower first) into LDS `s_a`; post-barrier steps `8,4,2,1` lower first = `tree_reduce32` exact. Host simulator runs same order; bitonic host test 2000 cases.
- Bench fixtures: SPECIAL (N=256,K=96,G=3,M=4,topk=2,U=4,C=4/2/1/1; scales `{0,253,254,255,1,2,120,127,252}`, g<2=127; g2 nibbles masked `0x77` → nonnegative E2M1 so any overflow is +Inf only (no Inf−Inf / NaN-sign ambiguity); inputs include `+Inf` at row0 k0 with forced weight `+1.0`, canonical qNaN at rows2/3 k33 with forced weight `+1.0`, `-0.0`, subnormal 1 ULP, sparse rows6/7; expect err=14 = ScaleNaN|NonFiniteInput|NonFiniteCompute). FAST (same shape, scales in 1..252, all nibbles incl 8/0, zeros/-0/subnormals/tiny normals; expect err=0). Sweep weights scales 120..125, positive x + zeros. All NaN paths are canonical `0x7FC00000` only; no ambiguous payload NaN.
- Independent reviewer fuzz (`/tmp` probe, 64 valid random routes/shapes N 128..384, K 32..160, M 2..4, topk 1..3, mixed special/fast weights, ±0/subnormal/tiny normal/+Inf/qNaN): canonical-dense vs sim-dense vs sim-gated vs host-gated: **0 exact-bit diffs on finite-input runs (64 cases)**, **0 non-NaN/presence diffs on NaN/Inf runs (64 cases)**; error bits always equal. (NaN payload/sign selection between distinct payload NaNs is host operand-order dependent — irrelevant to bench fixtures which only emit canonical qNaN/+Inf.)
- Sweep parity: dense-vs-gated bit compare over all `40*1536` floats (zero-padded unused rows for M=1), `err==0`, `build_err==0`, every one of 14 points (2 configs × 7 sparsities); any diff fails exit code. Byte accounting matches v3 formulas.

---

## 5. Timing protocol & memory budget

- **Flush/AB-BA:** per rep `r` (`dense_first = (r&1)==0`), each arm: `launch_flush` (64 MiB read-modify-write kernel, grid ≤1024×256) → `hipEventRecord(start)` → timed dense/gated → `hipEventRecord(stop)` → `hipEventSynchronize(stop)` → `ElapsedTime`. Same default stream so start event stamps after flush completes; every timed launch is preceded by flush; previous arm synced. Warmup 2 launches then 10 timed reps/arm (`--reps/--warmup` configurable 1..4096, defaults match pinned command). Build timing loop: flush → start → build → stop → sync, per rep; median/mean over reps. Events destroyed + buffers freed on all exits (RAII).
- **Memory (explicit):** `fixed_gpu_bytes()=71,586,744` B (36 experts: 66,355,200 nib + 4,147,200 sc + force 10,800 + safe 86,400 + flags 36 + LUT 64 + mid 384,000 + route 320 + masks 12,000 + counts 2,560 + glists 96,000 + order 640 + 2·out 491,520 + err 4) + 64 MiB flush `67,108,864` + 8 MiB host reserve `8,388,608` = **147,084,216 B = 140.27 MiB < 200 MiB**; runtime guard rejects any plan ≥200 MiB before HIP init. No host leak on verify/timing (std::vector reuse, DeviceBuffers/EventPair dtors).

---

## 6. Host test compile & run (CPU 6)

Built from untracked study dir read-only, binaries in `/tmp`, pinned `nice -n 19 ionice -c 3 taskset -c 6`:
- GCC: `g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wpedantic -Wshadow -Werror` — clean, exit 0.
- Clang: `clang++ ...` — clean, exit 0.
- Clang UBSan: `-O1 -g -fsanitize=undefined -fno-sanitize-recover=all` — clean, exit 0.
- Clang ASan+UBSan: `-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all` with `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1` — clean, exit 0.

All four: stderr 0 bytes, stdout byte-identical (`sha256 e28ecb6d...`), matches `REPORT.md`:
```
TEST weight_combos=4096 fast_scales=252
TEST scale_words=21034
TEST pack_shapes=8 full_geometry_bytes=1958400
TEST route_builder_order entries=4 G=3
TEST tree_vectors=4096 bitonic_cases=2000
TEST parity_special diffs=0 err_cpu=14 err_dense=14 err_gated=14
TEST parity_fast diffs=0 err_cpu=0 err_dense=0 err_gated=0
TEST sweep cases=24 outputs=25600 diffs=0
TEST signed_zero_guard naive_bits=0x80000000 canon_bits=0x00000000
TEST mutation_coverage mutations=8 caught=8 mask=0xff
TEST negative_controls validators=ok err_bits=ok
TESTS_PASS
```
Coverage spot-check: mutations are real (sequential vs tree reduction, LDS pair alias, wrong E2M1 nibble3, cleared force mask, swapped row scales, naive gated skip, forced fast flag on sc255, token overwrite) and each checks canonical-vs-mutated `bits`. Packer coverage/alignment checks full N=1536,K=2400 (1,958,400 B).

---

## 7. Findings / notes (non-blocking)

| Sev | Item | Detail / disposition |
|---|---|---|
| INFO | SGPR doc mismatch | `REPORT.md` table lists 61/52/41/7 = `.amdhsa_next_free_sgpr`; `llvm-readelf` metadata (`sgpr_count`) and `audit.log` are 63/54/43/9. VGPR/LDS/spills in REPORT match. No code impact. |
| INFO | Builder trailing `glists` bytes | HW builder writes only `list[0..cnt-1]` for real entries (host builder zero-fills full `32*G`). `verify_pass` memsets `glists` to 0 first so build_diffs=0; sweep/consumer reads bounded by `counts`. Safe as-is; note if reused without memset in another harness. |
| INFO | Payload-NaN host nuance | Mixing multiple non-canonical payload NaNs (or Inf+Inf overflow across groups) can pick different NaN sign host-side due to operand commutation. Bench SPECIAL uses canonical qNaN only + nonnegative g2 nibbles (`0x77`), so parity gate is unambiguous; SPECIAL/FAST/SWEEP all safe. |
| INFO | C=3/4 silicon parity | Bench SPECIAL covers C=4/2/1/1 on GPU verify; sweep dense C=2 fast vs gated C=2 fast; gated C>2 loops tokens (disclosed). No benchmark point has C=3/4 — acceptable for LD-DEC10. |
| INFO | Debug sections | Host ELF has tiny DWARF with distro glibc paths only (no `/home`/project paths). Optional strip on deploy; harmless. |
| INFO | `--reps ""` | strtol empty-string → 0 → coerced 1; harmless. |

---

## 8. Exact safe CLI invocation on framework-3

Run from the artifact dir (or wherever copied; keep binary mode 0555; never compile on node):

```bash
cd /workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/relu2_w2_v4
./relu2_w2_v4_bench --reps 10 --warmup 2 --flush-mb 64
# equivalently plain ./relu2_w2_v4_bench (defaults identical: 10/2/64)
```

Expected: prints `BENCH_ALLOC ... total_mib=140.27 limit_mib=200.00` (peak explicit 140.27 MiB), `VERIFY_RESULT_SPECIAL ... parity=PASS` (err=14), `VERIFY_RESULT_FAST ... parity=PASS` (err=0), 14 `RESULT ... verdict=PASS` lines (M=4/U=36 and M=1/U=10 × s=0.00/0.50/0.70/0.85/0.90/0.95/1.00), `SWEEP_END parity_points=14 parity=PASS`, exit 0. Safe options if a core pin is desired: `nice -n 19 ionice -c 3 taskset -c 6 ./relu2_w2_v4_bench --reps 10 --warmup 2 --flush-mb 64`. Do not pass `--flush-mb >123` (rejected by guard).

**Verdict: APPROVE** — ship/run this exact pinned binary + CLI.
