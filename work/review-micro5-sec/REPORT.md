# Stage 2/3 Independent Pre-Deploy Review — `relu2_w2_v2_bench` (LD-DEC4)

**Reviewer:** Reviewer B (independent, read-only, dev machine, CPU2-pinned)
**Date:** 2026-12-30
**Artifact dir:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/relu2_w2_v2/`
**Verdict: APPROVE**

---

## 1. Binary Integrity / Portability / ISA

| Check | Result |
|---|---|
| SHA-256 | `312da1536e7d3f3a0df20edd8119ac3fe159ebd9461ea3e4220ee64a34dba647` — **exact match** |
| `ldd` | `libamdhip64.so.7` (+ transitively `libhsa-runtime64.so.1`, `libdrm_amdgpu/drm/elf/numa/z/zstd`), `libstdc++`, `libm`, `libgcc_s`, `libc`, vdso/ld-linux. No exotic deps. |
| Undefined dynamic symbols | Only HIP runtime API (`hipMalloc/Free/Memcpy/Memset/Event*/DeviceSynchronize/GetDevice*/hipLaunchKernel/__hipRegister*`) + libc/libstdc++ (`printf/fprintf/fflush/memcpy/strcmp/strtol/new/delete`). **No** `socket/connect/open/fopen/popen/exec/fork/system/mprotect`; `fwrite` only via `stdout/stderr` buffered stdio. **No** `hipDeviceReset`, **no** `hipLaunchCooperativeKernel` (neither imported nor in source). |
| PII / path strings | Zero `/home/`, `/Users/`, usernames, hostnames in binary or all 3 source files. Only compile-time path is `/usr/src/debug/glibc-...` (distro debug info). |
| `audit_isa.py gfx1151` | Matches shipped `audit.log` verbatim: `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 4, 'images': 1, 'wmma': 0, 'bpermute': 20, 'bfi': 0}`. Per-kernel: dense 128 VGPR/76 SGPR/8192 LDS; gated 120/88/8192; build 27/31/4096 (20 BPERMUTE); flush 6/9/0. |
| Build flags (per header comment, consistent with ISA) | `-O3 -ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 --offload-arch=gfx1151`. Kernel has runtime `__builtin_amdgcn_wavefrontsize()==32` guard + launch-contract validators. |

## 2. Exact Memory Footprint (`--reps 10 --warmup 2 --flush-mb 64`)

Geometry: `N=1536, K=2400, G=75, U=36/10, kMaxRows=40, kMaxU=40, arena=36`.

### GPU (all `hipMalloc`, single allocation pass in `DeviceBuffers::alloc`)

| Buffer | Bytes | MiB |
|---|---:|---:|
| `v2_nibbles` (36 × 1,843,200) | 66,355,200 | 63.281 |
| `v2_scales` (36 × 115,200) | 4,147,200 | 3.955 |
| `force` (36 × 75 × 4) | 10,800 | 0.010 |
| `mid` (40 × 2400 × 4) | 384,000 | 0.366 |
| `route` (`CompactRouteTable`, 320 B) | 320 | 0.000 |
| `masks` (40 × 75 × 4) | 12,000 | 0.011 |
| `counts` (40 × 32 × 2) | 2,560 | 0.002 |
| `glists` (40 × 32 × 75) | 96,000 | 0.092 |
| `out_dense` (40 × 1536 × 4) | 245,760 | 0.234 |
| `out_gated` (40 × 1536 × 4) | 245,760 | 0.234 |
| `err` | 4 | 0.000 |
| **Subtotal (kernels + parity)** | **71,499,604** | **68.187** |
| `flush` (64 MiB) | 67,108,864 | 64.000 |
| **GPU total explicit** | **138,608,468** | **132.187 MiB** |

- Peak device explicit = **132.19 MiB** (constant across all 14 sweep points; no realloc per point, only `hipMemcpy`/`hipMemset`).
- Add HIP/ROCm context + code-object + scratch overhead (typically ~0.3–0.8 GiB RSS/GTT on gfx1151; audit confirms 0 scratch/0 spills, 8 KiB LDS static). **Estimated peak RSS contribution ≈ 0.5–0.9 GiB**, well under the 4.6 GiB MemAvailable / 3.0 GiB hard floor. Safe for live worker.

### Host heap

| Phase | Bytes | MiB |
|---|---:|---:|
| `upload_weights` temp vectors (`scales` 115,200 + `nibbles` 1,843,200 + `v2_nibbles` 1,843,200 + `v2_scales` 115,200 + `force` 300) | 3,917,100 | 3.736 |
| Sweep (`mid_host` 384,000 + 2×245,760 + masks 12,000 + counts 2,560 + 2×10 floats) | 890,240 | 0.849 |

**Host heap peak = 3.74 MiB** (upload phase precedes sweep arrays; vectors freed at scope exit).

## 3. Loops / Runtime / Cleanup

- Sweep: 2 configs × 7 sparsity points = 14 points. Per point: 1 build + parity (dense+gated) + 2 warmup×(dense+gated) + 20 timed launches + 20 flushes + 10 timed build + 10 flushes. Total ≈ 14 × ~62 launches ≈ **870 short launches + 420 × 64 MiB flushes**; each kernel is ~0.2–2 ms class → total wall time **~5–15 s** (expected). Flush grid ≤ 1024×256 grid-stride loops over 16,777,216 u32 (~64 iters/thread), deterministic.
- All device loops bounded: `G=75`, `count ≤ 75` (builder writes ≤ 1 byte per g<G), `i+=2` in gated replay loop, `g+=2` in dense. No data-dependent spins. `gcd_u32` loop strictly increments `mult += 2` and terminates by φ(K) structure (K=2400); bounded < 2400 iters, host-only precompute.
- `__syncthreads()` safety: both kernel paths either early-return on **block-uniform** predicates (`bad_launch`, `dim_err`, `row0>=N`, route entry error / `kNoExpert`) before any barrier, or reach the barrier unconditionally. No divergent-barrier hang risk.
- Bounds verified: nibble/scale LDS→global offsets within `v2_nibble_bytes=1,843,199` / `v2_scale_bytes=115,199` max index; `s_cj` [4][4][128] index ≤ 15; `glists` ≤ 40×32×75; `masks`/`counts` ≤ U×G / U×32.
- Cleanup: `hipEventDestroy` (both) + `DeviceBuffers::release()` frees **all 12** allocations on every success and error path (`alloc` fail, `upload_weights` fail, sweep fail). No `hipDeviceReset`, no cooperative launch, no host leak beyond process exit.

## 4. Benchmark Methodology Honesty

- **Parity gate** runs *before* any timing at each of the 14 points: zero `out_dense`/`out_gated`, clear `err`, launch dense v2 + gated v2, sync, read `err` and all 40×1536 floats for both, `bit_diffs_host` exact `f32_to_bits` compare; `parity_ok = (pdiff==0 && err_host==0 && build_err_host==0)`. Fails set `SWEEP_END parity=FAIL` and process exit code 1.
- **`build_err_host` read BEFORE clear**: `hipMemcpy(&build_err_host, db.err, 4, D2H)` at line 424, `hipMemset(db.err, 0, 4)` at line 434. Correct.
- **Cold-cache flush before EVERY timed launch** (dense, gated, AND build) + before parity/warmup? Timed loops: flush kernel launched on default stream immediately before `hipEventRecord(ev_start)`, then timed kernel, then `ev_stop` + `hipEventSynchronize`. Stream ordering guarantees flush fully completes before ev_start timestamp, so flush is excluded from elapsed and cache is cold for the timed kernel. (No explicit `hipDeviceSynchronize()` between, but event ordering on the same stream is exact and equivalent — only caveat is no CPU sync, which GPU-event timing doesn't need.)
- **AB/BA alternation**: `dense_first = ((r & 1) == 0)` per rep; both arms get fresh flush; dense writes `out_dense`, gated writes `out_gated` (no aliasing).
- **Dense baseline is genuine v2**: same packed layout, same 8-leaf tree, same coalesced loads, loops all G=75; gated only skips masked-off groups + replay fallback on signed-zero/NaN, bit-exactness enforced by parity gate.
- Byte accounting uses measured masks/counts from device for gated vs `U * N*G*17` dense (1,958,400 B/expert × U); median timing over 10 reps.

## 5. Safe CLI Invocation (single node, idle desktop, live worker untouched)

```bash
cd /workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/relu2_w2_v2
nice -n 19 ionice -c 3 ./relu2_w2_v2_bench --reps 10 --warmup 2 --flush-mb 64 2>&1 | tee relu2_w2_v2_run.log
```

- Defaults already equal `--reps 10 --warmup 2 --flush-mb 64`; explicit flags recommended.
- Expect first line `BENCH_DEVICE arch=gfx1151...`, 14× `RESULT ... verdict=PASS`, final `SWEEP_END parity_points=14 parity=PASS`, exit 0.
- Any `BENCH_HIP_ERROR`, `verdict=FAIL`, or `parity=FAIL` → non-zero exit; do not trust timings.
- Peak expected device explicit **132.19 MiB** (+ runtime overhead); host heap peak **3.74 MiB**; total runtime ~5–15 s. Optional hard cap if desired: prefix with `systemd-run --scope -p MemoryMax=1500M` (comfortably above ~0.5–0.9 GiB total, far below 3.0 GiB floor).

**APPROVE**
