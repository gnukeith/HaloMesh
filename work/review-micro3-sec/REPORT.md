# Stage 4 Pre-Deploy Security, Memory & Parity Re-Review — `df11_bench` + `bf12_csr_bench` (Reviewer B)

**Artifacts:**
- `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/df11/df11_bench`
- `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/bf12_csr/bf12_csr_bench`

**Method:** read-only; all local checks pinned to CPU 2 (`nice -n 19 ionice -c 3 taskset -c 2`), zero `hipcc`, zero SSH, zero target-node run. Checks: SHA-256, `ldd`/`readelf -d`, UND syms + host `syscall` count, `strings`/`grep -aob` PII scan, independent `audit_isa.py -v gfx1151`, freshly re-extracted embedded gfx1151 ELF vs `*.out` (SHA + metadata), full source + host/device asm read, CPU replicas of pack/encode (`g++ -O2` one-thread) for exact sizes/timings, `hipMalloc(0)` semantics + minimal HIP-context RSS baseline on dev GPU `gfx1201` (context init 41.5 MiB RSS vs 6.3 MiB bare ELF; first 64 MiB hipMalloc+memset adds ~85 MiB → runtime overhead ~35–60 MiB; prior conservative 150 MiB bound also kept).

## Verdict Table

| Binary | SHA-256 (expected) | ISA | Prior blockers | Peak explicit host+GPU | +ROCm (56–150 MiB) | Verdict |
|---|---|---|---|---|---:|---|
| `df11_bench` | **MATCH** `c61402d0…2f44` | PASS (3 kernels) | mem/UAF closed; **new/remaining blocker: LUT uploaded with `used=0`** | **778.24 MiB** (raw-upload overlap) | **834–928 MiB (0.82–0.91 GiB)** | **BLOCK** |
| `bf12_csr_bench` | **MATCH** `392ce089…f77c7` | PASS (6 kernels) | all 4 **closed** | **729.75 MiB** (`d_w` upload overlap) | **786–880 MiB (0.77–0.86 GiB)** | **APPROVE** |

Common integrity: both single embedded `gfx1151` image (COv6), byte-identical to shipped `*-gfx1151.out`
(`df11` image sha `2520033f…52eab7`; `bf12` image sha `3861fe3f…661a5f`); `DT_NEEDED` exactly
`libamdhip64.so.7, libstdc++.so.6, libm.so.6, libgcc_s.so.1, libc.so.6`; 0 `syscall` instructions; no
`open/read/write/socket/connect/exec/fork/mmap/ioctl` imports; no `hipDeviceReset`/cooperative launch; no
`s_trap`; `.amdhsa_float_denorm_mode_32 3`, `ieee_mode 1`, `dx10_clamp 1`, `wavefront_size32 1` on every kernel.
PII/paths: **zero** user/project strings (only `/lib64/ld-linux-x86-64.so.2` and distro glibc debug
`/usr/src/debug/glibc-…/stdlib`); sources have zero `/home/`, emails, URLs or IPs.

ISA audit rerun (byte-identical to `audit.log`; verbose table):
```
df11  evict             4V/6S/0B    gemv4<true> 34V/17S/4096B/20bperm   gemv4<false> 28V/16S/2048B/20bperm
bf12  bf12<1,T> 29V/31S/5124B  bf12<4,T> 32V/34S/8208B  bf12<4,F> 35V/48S/8208B
      raw<1,T>  25V/23S/5124B  raw<4,T>  30V/24S/8208B  raw<4,F>  38V/34S/8208B
```

---

## 1. `bf12_csr_bench` — **APPROVE**

### Prior 4 blockers (all closed)
1. **`gridDim.x` guard — CLOSED (verified in freshly extracted embedded ISA).**
   Source now checks `gridDim.x < ceil_div_u32(N, kWavesPerCta)` (`bf12_csr_gfx1151.hip:229,313`). In embedded
   `bf12_csr_gemv_kernel<4,true>`: kernarg hidden base `s10 = kernarg+0x60` (metadata: `hidden_block_count_x@96`);
   `s_load_b32 s8, s[10:11], null`; `s_add_i32 s3, s4, -1` (`s4=N`); `s_lshr_b32 s9, s3, 3`;
   `s_cmp_le_u32 s8, s9` → `s_cselect -1,0` → `s_cmp_gt_u32` → `s_cbranch_scc0` to bad path; raw kernel same at
   `s[12:13]=kernarg+0x30, offset 0`, `N@0x20`. Bad path: `v_mov v6,2` (`kErrLaunchContract`), `v0==0` (tid 0),
   `d_err!=NULL (s[12:13]@0x40)`, `global_atomic_cmpswap_b32` → `s_endpgm`. Host launches `gx=ceil(N/8)`; all four
   shapes have `N%8==0` (704/896/1024/2816 waves).
2. **Host `d_err` deref — CLOSED.** No `*p.d_err`/`*d_err` anywhere in host code; launchers return `uint32_t`
   (`kErrLaunchContract`/`kErrNone`), caller `hck(launch()==kErrNone ? hipSuccess : hipErrorUnknown, …)`. Host `d_err`
   only appears as `hipMalloc(1)`, `hipMemsetAsync(err,0,4)`, `hipMemcpy(&err, d_err, 4, D2H)` and kernel arg.
3. **Sync before host free — CLOSED.** Every upload is `hipMemcpyAsync` → `hipStreamSynchronize(stream)` → `.swap()`
   free. Host asm order confirms: `hipMalloc,hipMemcpyAsync,hipStreamSynchronize,_ZdlPvm` for `w` (`bench-host.s:694-734`),
   `cont` (`743-787`), `hx` (`796-835`). `y_raw/y_pk` freed after synced parity D2H and before timing.
4. **Peak < 1.0 GiB — CLOSED.** Exact encoder-replica sizes for `22528×5632` (nnz 19,392 = 0.0153%):
   host `w` 242.00 + `cont` 181.66 (190,484,480 B, bpw 12.011) + `hx` 0.086 = **423.75 MiB**; GPU `flush` 64.00;
   `d_w` 242.00 allocated while host `w+cont+hx` still live → **423.75+64+242 = 729.75 MiB explicit peak**;
   next peak during `d_c` upload 181.75+488.1 = 669.4; GPU max after all buffers 488.4. `+ROCm 56–150 MiB` →
   **786–880 MiB** (<1.0 GiB; even 400 MiB slack would still fit). Host RSS replica peak 438,316 kB = 428.0 MiB.
   Other shapes: 230.5 / 275.9 / 306.1 MiB explicit.

### Flush / parity / timing / bounds
- **Flush:** 64 MiB `hipMemsetAsync(d_flush, pat, flush_bytes)` before parity raw/packed and before every warmup/timed
  arm; timed path does `do_flush(); hipStreamSynchronize(); t0; ev0; launch; ev1; evEventSync; t1` (`bench:71-125`)
  → flush complete before event/t0, event spans gemv only.
- **Parity:** cold raw vs packed; full `T*N` bit-diff (`diff_f32_bits==0`), FNV64 equal, `err_raw==0 && err_pk==0`;
  sticky `err_end==0` re-read after timing; `all_ok` drives `BENCH_VERDICT PASS/FAIL` + exit 0/1. Shapes all
  `N%8==0`, so kernels write every `y[t*N+row]`; unpoisoned `d_yr/d_yp` is safe.
- **Bounded wall:** host prep replica 5.20 s total (g++ -O2; RNG+encode+validate; clang binary similar) + GPU ~168
  launches/flushes (~0.1–0.3 s) + HSA init → **~6–10 s**; `timeout 180s` ample. All loops statically bounded
  (kt step 256, N fixed, CSR cursor monotone/clamped).
- Cleanup: 6 `hipFree` + 2 `hipEventDestroy` at end of `bench_shape`; `d_flush` freed after loop.

### Non-blocking notes
- Parity fail sets `all_ok=false` but continues timing loop (still prints `BENCH_VERDICT FAIL`, exit 1).
- No runtime `gfx1151/warp32` check in `main` (single gfx1151 image; wrong arch fails load/launch via `hck` exit 4).
- CLI unbounded (`--reps/--warmup/--flush-mb`): always pass explicit flags; parity is raw-vs-packed only (no CPU
  golden in-bench; `reference_matmul_view` exists in spec).

### Exact safe CLI
```bash
cd /workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/bf12_csr && \
timeout 180s ./bf12_csr_bench --reps 15 --warmup 5 --flush-mb 64
```

---

## 2. `df11_bench` — **BLOCK**

### Required blocker: LUT never uploaded (`lut_used` self-initialized → 0 in compiled binary)
`df11_bench.hip:103`:
```cpp
const uint16_t lut_used = lut_used;   // self-init; no df11::lut_used exists
```
Clang 22.0.0.rocm folds this to 0. Binary/host-asm proof:
- `Buffer<uint16_t> lut` ctor call: `leaq 432(%rsp),%rdi; xorl %esi,%esi; leaq 1012(%rsp),%rdx; call Buffer<unsigned short>::Buffer`
  (`df11_bench-host.s:918-925`) → `count=0` → `hipMalloc(0)`.
- Coded launch arg `used`: `movq 232(%rsp),%rax … movl $0,188(%rsp)` (`df11_bench-host.s:1345-1352`), kernarg
  pointer `leaq 188(%rsp)` at slot 2 → kernel receives `used=0`.
- Summary printf: `leaq .L.str.12,%rdi; movl %r15d,%esi; movl $5632,%edx; xorl %ecx,%ecx` → `"lut_bytes":0`.
- Dev-host check: `hipMalloc(0)` returns `hipSuccess p=null`, `hipMemcpy(null,src,0,H2D)` returns success.
- Consequence: `gemv4<true>` skips the LUT copy loop (`i<used` false), reads uninitialized `__shared__ lut[1024]`
  for every coded decode; first coded launch (first rep of n=5632) fails the `memcmp+hash`/finite gate
  (`DF11 benchmark failed: GPU/CPU bit mismatch` or `nonfinite GPU results or inputs`, exit 1) before any timing or
  summary. Even if it passed, `"lut_bytes":0` misreports and `used=0` would still be wrong.

**One-line fix:** `const uint16_t lut_used = view.lut.used;` — replica `validate()` gives **512** entries
(**1,024 B**, matches `clang.out` gauss03 LUT 1024 B); kernel copies 512 into shared `lut[1024]`; canonical builder
guarantees lookup stays `< used`. Rebuild on dev host, re-run `audit_isa.py gfx1151`, re-hash, re-review (Stage 4).
Expected summary then prints `"lut_bytes":1024`.

### Memory / UAF / other fixes (all closed once rebuilt)
- **Memory closed:** n=22528 peak explicit **778.24 MiB** = host at raw upload `w` 242.00 + `blob` *capacity*
  293.47 (size 161.48, cap 76,932,430 words = 1.8×; measured) + x/y/expected 0.77 + GPU `raw` 242.00; then `w`
  freed → packed upload `294.24 + 403.5 = 697.7`; then `blob` freed → flush 64 MiB → GPU 468.3. Fresh-process
  host RSS during pack 552,768 kB = 539.8 MiB. `+ROCm 56–150 MiB` → **834–928 MiB (0.82–0.91 GiB) < 1.0 GiB**
  (only >1 GiB if runtime overhead >246 MiB; measured dev baseline ~56 MiB). Run alone.
- **Zero UAF of `blob`/`view`:** `raw` copies `w.data()` synchronously then `swap(w)`; `view` is used only for
  shape check and `view.lut.entries` copy while `blob` alive; `Buffer<uint32_t> packed` does synchronous
  `hipMemcpy` from `blob.data()` *before* `swap(blob)` (host asm: packed `hipMalloc`→`hipMemcpy`→`_ZdlPvm(blob)`→
  flush `hipMalloc`). `View::data` dangles after free but is never read again (trivial dtor; no code touches it).
- **Flush/parity/timing clean:** 64 MiB `evict` RMW (`65,536×256`, words 16,777,216) + `hipDeviceSynchronize`
  before event/t0 every rep; `dy` poisoned `0xff`, `errors` zeroed; per-rep D2H `err` + `y`, `require(!err)`,
  FNV64+`memcmp` vs independent CPU `reference()` (FMA/32-lane tree); `ms>0 && isfinite`; AB/BA balanced over
  4 warmups + 12 reps, median of 12; events span gemv only; wall includes record→sync.
- **Bounded wall:** host prep replica 4.76 s (RNG+ref+pack+validate; ~4.8 s also measured with pack only) + GPU
  <1 s + init → ~6–10 s; fixed loops (`base<k` step 128), tail row clamped, uniform barriers, Reader guard word +
  validate exact end.

### Exact safe CLI (after fix/rebuild/re-hash)
```bash
cd /workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/df11 && \
timeout 180s ./df11_bench
```
(No flags; current binary deterministically fails first shape with exit 1 — do not deploy current hash.)

---

## Bottom line
- **`bf12_csr_bench` `392ce089…f77c7`: APPROVE** — all 4 prior blockers verified closed in binary+ISA; peak
  **729.75 MiB explicit** (~786–880 MiB incl ROCm); 64 MiB flush+sync, raw-vs-packed bit-exact+err, ~6–10 s.
- **`df11_bench` `c61402d0…2f44`: BLOCK** — `lut_used` self-init folded to 0 (`used=0`, 0-byte LUT upload,
  `"lut_bytes":0`); guaranteed first-rep parity failure. Everything else (memory 778.24 MiB explicit /
  834–928 MiB incl ROCm, zero blob/view UAF, flush+per-rep parity) is clean; fix `= view.lut.used` (512) and
  rebuild.
