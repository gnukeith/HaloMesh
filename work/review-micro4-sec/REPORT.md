# Pre-Deploy Review — `bf16_relu2_w2_bench` (`LA-DEC5`, gfx1151)

**Reviewer:** Reviewer B (independent, Stage 2/3)
**Verdict:** **APPROVE**

Artifact dir: `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/bf16_relu2_w2/`

---

## 1. Binary integrity, deps, PII, syscalls, ISA

| Check | Result |
|---|---|
| SHA-256 | `579c45309ae4937dfdb9a4503ea90bd7e4410739d276dd503c0d6cd608372d41` — **exact match** |
| ELF | PIE x86-64, BuildID `225aa62074cd6ef8b7c5fa541775a1650d825585`, with debug_info, not stripped |
| DT_NEEDED | `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` only (ldd adds only libamdhip64's standard transitives: hsa-runtime64, drm_amdgpu, elf, drm, numa, z, zstd) |
| PII / `/home/` strings | **none**. Only path-like strings: relative `bf16_relu2_w2_bench.hip`, `/lib64/ld-linux-x86-64.so.2`, `/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib` |
| Syscalls | 0 `syscall` instructions in disassembly; imports only `printf/fprintf/putchar/exit`, `mem*`, `fmaf`, C++ exception/runtime, `hip*`. No open/write/read/socket/connect/exec/fork/mmap/mprotect/ioctl/etc. |
| Forbidden APIs | no `hipDeviceReset`, no `hipLaunchCooperativeKernel` (undefined syms are only `hipLaunchKernel`, `__hipPush/PopCallConfiguration`, etc.) |
| ISA audit | Independent `audit_isa.py gfx1151 <bin>` exit 0; output byte-identical to `audit.log`: `17 kernels, 1 image, wmma 0, bpermute 0, bfi 0`, wave32, zero spills/scratch/FP64. 17 = flush + 4×{build,dense,sparse,bf12}. |
| Arch | single embedded gfx1151 image (`amdgcn-amd-amdhsa--gfx1151`); runtime gate requires `gfx1151[:...]` + `warpSize==32`, fails fast otherwise |

## 2. Memory & safety

Exact struct arithmetic verified with host `g++` + `static_assert` (peak<7552>=221,984,856 B, peak<2432>=117,188,056 B):

| Quantity | K=7552 | K=2432 |
|---|---|---|
| `Device<K>` (GPU) | 154,544,584 B = **147.385 MiB** | 49,829,704 B = 47.521 MiB |
| `flush` (GPU) | 67,108,864 B = **64.000 MiB** | 64.000 MiB |
| **GPU `hipMalloc` total** | **221,653,448 B = 211.385 MiB** | 116,938,568 B = 111.521 MiB |
| `Results` + input x (host persistent) | 210,576 + 120,832 B = 0.316 MiB | 210,576 + 38,912 B = 0.238 MiB |
| Declared `peak<K>` (GPU+host static) | **211.701 MiB** | 111.759 MiB |
| Host transient during `populate` (row 1.375 + Packed 1.119 + transpose temp 1.375 MiB) | **3.869 MiB** (4.185 MiB incl. Results/x) | same |
| **Binary-owned peak (GPU + host transient)** | **≈ 215.3 MiB** | ≈ 115.4 MiB |

Driver/runtime overhead (HSA queue, code object, preloaded HIP libs) ~tens of MiB RSS; total process footprint far under the 3.0 GiB floor on a 4.6 GiB-Available desktop.

**Hang/spin risk: none.**
- `build_active_neurons_kernel`: `<<<1,32>>>` single warp, `k += 32` bounded by K (K%128==0), no atomics/sync; `*count = base` written by lane 0 after equal trip count.
- `project`: `<<<44,128>>>`, one thread/row, `j < end`, `end = *a.count ≤ K`; `gap()` loop only on `-0.0f` and bounded `[first,end)`; `decode()` binary search bounded by `ptr[k+1]-ptr[k]` (3 in fixture). Zero `__syncthreads` loops, zero atomics, zero dynamic LDS, zero cooperative launch.
- Bounded work: 21 trials/K × 2 K = 42 trials; per trial 16 reps × 3 arms (48 slots) plus CPU parity reprojection (~3.3 G fma total) → tens of seconds bounded, no input-driven loops.
- Teardown: `hipEventDestroy(start/stop)`, `hipFree(flush)`, `hipFree(d)` in `bench<K>()`; `Results` via `unique_ptr`; no `hipDeviceReset`.

## 3. Benchmark timing honesty

- **Cold flush**: `flush_cache<<<131072,128>>>` touches exactly 16,777,216 u32 = 64 MiB; `hipGetLastError` + `hipDeviceSynchronize()` **before** `hipEventRecord(start)`, so flush is outside the interval and fully complete before start timestamp.
- **Arms**: `arm = (rep&1) ? 2-slot : slot` → ABC on even reps, CBA on odd. warm=4 (2×ABC + 2×CBA), timed reps 4..15 = 6×ABC + 6×CBA; median = mean of 6th/7th sorted.
- **What is timed**: dense = project kernel only; sparse/bf12 = `build_active_neurons` interval + project interval, each preceded by its own 64 MiB flush+sync (build kernel is cold-timed too). `y` and `count` `hipMemset`s happen before flush/record → untimed. Event-based (`hipEventRecord(stop)`+`hipEventSynchronize`+`hipEventElapsedTime`, finite>0 check), so host gaps excluded; sparse arms conservatively pay build cost.
- **Parity gate**: CPU reference `std::fma` over dense BF16 `sample(k,r)`; every rep/arm does DtoH `y` memcpy and `memcmp` bit-exact over full `T*N*4` bytes; active `count` + list `memcmp` checked for sparse/bf12. `require()` aborts before `out.ms[arm][...]` is stored, so timing is only recorded after bit-exact parity on real GPU output. `x` sampled with deterministic `mix()` seed, `q` histograms validated (`encode`+`validate` on every 128-col slab, LUT/CSR-offset equality enforced).

Minor notes (non-blocking): median of even 12 = average of two middle values (fine); reported sparse/bf12 ms includes active-list build (~µs-scale kernel) so comparison is end-to-end compressed vs dense; no `hipDeviceSynchronize` between final DtoH and next `hipMemset` is needed since DtoH syncs.

## 4. Safe CLI

```bash
cd /workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/bf16_relu2_w2
nice -n 19 ionice -c 3 taskset -c 13 ./bf16_relu2_w2_bench
```

(Optional guard: prefix with `timeout 600`. No env vars required; stdout-only; needs device 0 gfx1151 wave32; fails fast on arch mismatch.)

**Decision: APPROVE** — exact hash, clean deps/strings/syscalls/ISA, 211.385 MiB GPU + ~4.2 MiB host transient peak (215.3 MiB binary-owned), bounded kernels/loops, clean frees, honest flush+sync cold timing with balanced ABC/CBA and bit-exact parity gating.
