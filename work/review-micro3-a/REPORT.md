# Stage 4 Independent Pre-Deploy Re-Review (Reviewer A: Correctness, Memory Bounds, ISA & Parity)

Review ID: `review-micro3-a`
Scope: Read-only dev-machine re-verification of two standalone `gfx1151` GPU microbenchmark binaries after `LN-REV-MICRO1` fixes:
1. `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/df11/df11_bench`
2. `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/bf12_csr/bf12_csr_bench`

## Per-Binary Verdicts

| Binary | SHA-256 Verified | `audit_isa.py -v gfx1151` | Peak Live Buffers (Host+GPU, `22528x5632`) | Verdict | Safe CLI Invocation |
|---|---|---|---|---|---|
| `df11_bench` | PASS (`c61402d01efd5a2f06bc927df50b634793763deea2df181180deab3f9ec22f44`) | PASS (3 kernels, wave32, 0 spill/scratch/FP64) | `~778.3 MiB` (at `raw` alloc, due to unreserved `pack()` vector capacity `~293.5 MiB`) | **BLOCK** | **DO NOT RUN.** Fix `lut_used` UB and `pack()` reserve, rebuild, re-audit, re-review; then `./df11_bench`. |
| `bf12_csr_bench` | PASS (`392ce0899900a5ec650829faa1ef97d927a0e865eeef0694e1d5513f488f77c7`) | PASS (6 kernels, wave32, 0 spill/scratch/FP64) | `729.75 MiB` (`--flush-mb 64`) / `713.75 MiB` (`--flush-mb 48`) | **APPROVE** | `./bf12_csr_bench --reps 15 --warmup 5 --flush-mb 48` (or `--flush-mb 64` if ROCm context RSS < 270 MiB) |

---

## Binary 1: `df11_bench` -> **BLOCK**

### Summary
Do not push or run `df11_bench`. The fix for `LN-REV-MICRO1` introduced a fatal self-initialization bug on `df11_bench.hip:97` (`const uint16_t lut_used = lut_used;`) that Clang folded to constant `0` in the compiled binary. The binary allocates a 0-byte GPU LUT, copies 0 bytes, passes `used = 0` to `df11::gemv4<true>`, and leaves `__shared__ uint16_t lut[1024]` completely uninitialized on the GPU. On top of that, `df11::pack()` grows `std::vector<uint32_t> out` without `.reserve()`, so libstdc++ `_M_default_append` retains `~293.5 MiB` capacity for a `~161.5 MiB` blob on `22528x5632`, pushing peak host+GPU buffers to `~778.3 MiB` at `raw` allocation (`~928-1028 MiB` with ROCm context, right at or over `1.0 GiB`).

### Blocking Findings

1. **`df11_bench.hip:97`: Uninitialized self-initialization (`const uint16_t lut_used = lut_used;`) compiled to constant `0` (Verified at Level 4 in ELF disassembly)**
   - Source (`df11_bench.hip:97-98`):
     ```cpp
     const uint16_t lut_used = lut_used;
     const Buffer<uint16_t> lut(lut_used, view.lut.entries);
     ```
   - Binary evidence (`objdump -d -C df11_bench`):
     - `0x961a`: `xor %esi, %esi` followed by `call Buffer<unsigned short>::Buffer(unsigned long, unsigned short const*)` (`0xc8d0`). Calls `hipMalloc(&p, 0)` and `hipMemcpy(p, view.lut.entries, 0, H2D)`. Zero LUT entries reach the GPU.
     - `0x9c57`: `movl $0x0, 0xbc(%rsp)` passed as the 3rd argument (`unsigned used`) to `df11::gemv4<true>` (`0x10400`).
     - `0xbed0`: `xor %ecx, %ecx` passed as `2*lut_used` (`"lut_bytes":0`) to summary `printf`.
   - Device ISA impact (`df11_bench-hip-amdgcn-amd-amdhsa-gfx1151.out`, `df11::gemv4<true>` at `0x231c..0x2324`):
     - `v_cmpx_gt_u32_e64 s3, v0` with `s3 = used = 0` sets `exec_lo = 0` and takes `s_cbranch_execz +0x618`, skipping the entire LUT load loop (`df11_gfx1151.hip:30`).
     - Failure scenario: every coded lane reads uninitialized LDS `lut[1024]` inside `reader.read(lut)` -> `lookup(lut, top)`. Any uninitialized LDS word with bit 15 (`0x8000`) set computes `(e & 2047) + ((top & 255) >> (8 - width))` up to index `2302` (out of bounds of `lut[1024]`, reading into `xs` or past LDS), and garbage `e >> 8` code lengths advance `Reader::word` past the end of the `packed` GPU buffer (GPU VM page fault hazard on `gfx1151` with no XNACK, or immediate `GPU/CPU bit mismatch` failure on warmup rep `-4`).
   - Fix: replace `df11_bench.hip:97` with `const unsigned lut_used = view.lut.used;` (matching `Table::used` and `gemv4`'s `unsigned used` parameter; `canonical()` enforces `view.lut.used <= 1024`).

2. **`df11_gfx1151_spec.hpp:175` & `df11_bench.hip:91-92`: Unreserved `pack()` vector doubling drives peak host+GPU buffers to `~778.3 MiB` (`22528x5632`), risking `> 1.0 GiB` total with ROCm context (Verified at Level 3/4 via host `.s` `_M_default_append` + exact math)**
   - In `df11_bench-host-x86_64-redhat-linux-gnu.s` (lines 5665, 5706, 5873), `df11::pack()` resizes `Words out(index_start + n)` (`22,608` initial words) through libstdc++ `std::vector<uint32_t>::_M_default_append`, whose `_M_check_len` grows capacity as `sz + max(sz, n_append)`.
   - Using the measured `gauss03` rate from `df11/gcc.out` (`10.676928` bits/w, matching our analytical `N(0, 0.03)` estimate of `10.6751` bits/w):
     - Final `blob.size()` for `22528x5632`: `~42,334,000` words = **`161.49 MiB`**.
     - The penultimate capacity hits `~146.75 MiB` just short of `161.49 MiB`, triggering a late reallocation to **`blob.capacity() ≈ 293.49 MiB`**.
   - Exact live buffer timeline for `N=22528, K=5632`:
     - During `pack()` final realloc (`df11_bench.hip:91`): host `w` (`242.00 MiB`) + `x, y, expected` (`0.77 MiB`) + old `out` (`146.75 MiB`) + new `out` (`293.49 MiB`) = **`683.02 MiB`** (host only).
     - **Peak** at `df11_bench.hip:92` (`Buffer<uint16_t> raw`, before `swap(w)` on line 93): host `w` (`242.00 MiB`) + host `blob` retained capacity (`293.49 MiB`) + host `x, y, expected` (`0.77 MiB`) + GPU `raw` (`242.00 MiB`) = **`778.26 MiB`**.
     - At `df11_bench.hip:99` (`Buffer<uint32_t> packed`, after `swap(w)`, before `swap(blob)`): host `blob` capacity (`293.49 MiB`) + GPU `raw` (`242.00 MiB`) + GPU `packed` (`161.49 MiB`) + host `x, y, expected` + GPU `lut` (`0.77 MiB`) = **`697.75 MiB`**.
     - Steady state (`df11_bench.hip:101-155`, after `swap(blob)` and `flush` alloc): GPU `raw` (`242.00`) + GPU `packed` (`161.49`) + GPU `flush` (`64.00`) + `dx, dy, lut, errors, x, y, expected` (`1.20`) = **`468.69 MiB`**.
   - With `~150-250 MiB` ROCm/HIP runtime context on unified memory, `778.3 MiB + 250 MiB = ~1028 MiB` crosses the `1.0 GiB` (`1024 MiB`) ceiling.
   - Fix: in `df11::pack()`, reserve a tight upper bound right after `huffman(w)` before the row loop (from the exact symbol histogram and `len[s]`, plus per-row header `16 + k/4` and max 32 rounding/padding words per row, about `164 MiB`). That eliminates the `pack()` realloc spike (`407 MiB` vs `683 MiB`) and drops the line-92 peak from `~778.3 MiB` to `~649 MiB` (and line-99 peak to `~568 MiB`).

### Verified Safe Parts of `df11_bench`
- **SHA-256:** `c61402d01efd5a2f06bc927df50b634793763deea2df181180deab3f9ec22f44` (exact match). Embedded `.hipfb` (`20304 B`) and `.out` (`16208 B`) match the ELF binary byte-for-byte.
- **Pointer/lifetime safety (`df11_bench.hip:90-100`):** `w_count` and `blob_words` are copied to locals before `swap(w)` / `swap(blob)`. `Buffer` performs synchronous `hipMemcpy` before returning, so neither `w` nor `blob` is freed while DMA is in flight. `view.data` is never dereferenced after `validate(blob)`; `view.lut` is an inline `Table` value inside `view`, not a pointer into `blob`. No dangling pointers into freed `w` or `blob`.
- **ISA audit (`audit_isa.py -v gfx1151`):** Passed (3 kernels, 1 image, wave32, 0 VGPR/SGPR spills, 0 scratch, 0 FP64, 0 cooperative launches).
  - `evict`: 4 VGPR, 6 SGPR, 0 B LDS
  - `df11::gemv4<true>`: 34 VGPR, 17 SGPR, 4096 B LDS, 20 `ds_bpermute_b32`, 16 `v_fma_f32`
  - `df11::gemv4<false>`: 28 VGPR, 16 SGPR, 2048 B LDS, 20 `ds_bpermute_b32`, 16 `v_fma_f32`

---

## Binary 2: `bf12_csr_bench` -> **APPROVE**

### Summary
All four blockers from `LN-REV-MICRO1` are verified fixed in both source and compiled host/device machine code. The `gridDim.x` contract check is confirmed in the embedded `gfx1151` ELF across all 6 kernels, zero host dereferences of `d_err` remain, `hipStreamSynchronize` precedes every host buffer free, and peak live buffers drop from `~911 MiB` to `729.75 MiB` at `--flush-mb 64` (`713.75 MiB` at `--flush-mb 48`), staying under `1.0 GiB` total including typical ROCm context. No blocking defects remain; three non-blocking benchmark/hardening notes are listed below.

### Verification of All 4 Prior Blockers (Level 4 Binary Evidence)

1. **`gridDim.x < ceil_div_u32(...)` contract check (FIXED across all 6 kernels)**
   - Embedded `.hipfb` (`55768 B`) and `.out` (`51672 B`) were confirmed byte-identical to the ELF payload inside `bf12_csr_bench`.
   - Disassembled with `/usr/lib64/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx1151` and cross-referenced against `llvm-readelf -n` kernarg metadata:
     - `bf12_csr_gemv_kernel<4u, true>` (`0x5360..0x5384`): `s_load_b32 s8, s[10:11], null` reads `hidden_block_count_x` (`gridDim.x`) from `kernarg + 0x60` (`s[10:11] = s[0:1] + 0x60`), computes `s9 = (N - 1) >> 3`, checks `s_cmp_gt_u32 s8, s9`, and only branches to `kErrLaunchContract` (`+0xf50`) if `gridDim.x <= (N - 1) / 8`. `s2` (`blockIdx.x`) is never tested in `bad_launch` and is first used at `0x5520` (`v_lshl_or_b32 v5, s2, 3, v8` = `row = blockIdx.x * 8 + wave`).
     - `raw_bf16_gemv_kernel<4u, true>` (`0x8d2c..0x8d50`): `s_load_b32 s3, s[12:13], null` reads `hidden_block_count_x` (`gridDim.x`) from `kernarg + 0x30`, checks `s_cmp_gt_u32 s3, (N - 1) >> 3`, and falls straight through into the main GEMV loop.
     - Identical `gridDim.x` checks confirmed in `<1u, true>` (`0x4460`, `0x812c`) and `<4u, false>` (`0x6764`, `0x9e2c`).
   - Verified main loop execution path of `bf12_csr_gemv_kernel<4u, true>` (`0x54ec..0x654c`): all 7 pointer non-null/alignment checks pass (`hipMalloc` >= 256B aligned; container section offsets are 128B/16B/128B/128B aligned), `load_x_tile<4u>` uses the aligned `global_load_b128` -> `ds_store_b128` path, weights stream with `global_load_b32 slc dlc` (`nib`) and `global_load_b64 slc dlc` (`sm`), `decode8` runs `v_perm_b32` + `v_bfi_b32` -> `ds_store_b128`, CSR outliers patch via `ds_store_b16_d16_hi`, `s_barrier` synchronizes, 8 unrolled `ds_load_u16` + 4x `v_fma_f32` steps accumulate, and `reduce_store_row<4u, true>` runs `v_permlanex16_b32` + `ds_swizzle_b32` (8, 4) + `v_add_f32_dpp` (2, 1) and writes `y[0..3][row]` via `global_store_b32`.
   - Verified `raw_bf16_gemv_kernel<4u, true>` (`0x8e1c..0x9c54`): loads via `global_load_b128 ... slc dlc` -> `ds_store_b128`, then runs the identical `weight_steps` and wave32 reduction.

2. **Host dereferences `*p.d_err |= ...` removed (FIXED)**
   - Verified in source (`bf12_csr_gfx1151.hip:404-489`) and x86-64 disassembly of `launch_raw_bf16_gemv` (`0x186c0..0x18a39`) and `launch_bf12_csr_gemv` (`0x18cb0..0x19398`): neither function dereferences `p.d_err` on the host. `p.d_err` is only null/4B-alignment checked and passed to `hipLaunchKernel`.

3. **`hipStreamSynchronize(stream)` before host vector swap/free (FIXED)**
   - Verified in x86-64 disassembly of `bf12_csr_bench`:
     - `d_w`: `hipMalloc` (`0x130e7`) -> `hipMemcpyAsync` (`0x1310f`) -> `hipStreamSynchronize` (`0x13121`) -> `operator delete(w)` (`0x13146`).
     - `d_c`: `hipMalloc` (`0x1316a`) -> `hipMemcpyAsync` (`0x131a9`) -> `hipStreamSynchronize` (`0x131bb`) -> `operator delete(cont)` (`0x131f9`).
     - `d_x`: `hipMalloc` (`0x13213`) -> `hipMemcpyAsync` (`0x13240`) -> `hipStreamSynchronize` (`0x13252`) -> `operator delete(hx)` (`0x1326f`).

4. **Sequentialized upload+free memory bounds (FIXED; exact peak `729.75 MiB` at `--flush-mb 64`, `713.75 MiB` at `--flush-mb 48`)**
   - For `N(0, 0.02)` BF16 weights on `22528x5632`, top-15 exponents cover `99.9848%` (`est_nnz ≈ 19,233`, CSR `0.07 MiB`), giving exact container size `181.66 MiB` (`encode()` allocates `buf` at exact `L.total_bytes`, zero vector doubling).
   - Per-shape live buffer peak (host + GPU, including persistent `d_flush` allocated in `main()`):

     | Shape | `w` (MiB) | `cont` (MiB) | Peak @ `d_w` (`--flush-mb 64`) | Peak @ `d_w` (`--flush-mb 48`) | Peak @ `d_c` (`--flush-mb 64`) | Steady (`--flush-mb 64`) |
     |---|---:|---:|---:|---:|---:|---:|
     | `5632x5632` | 60.50 | 45.42 | 230.50 MiB | 214.50 MiB | 215.42 MiB | 170.17 MiB |
     | `7168x5632` | 77.00 | 57.80 | 275.89 MiB | 259.89 MiB | 256.69 MiB | 199.11 MiB |
     | `8192x5632` | 88.00 | 66.06 | 306.14 MiB | 290.14 MiB | 284.20 MiB | 218.39 MiB |
     | `22528x5632` | 242.00 | 181.66 | **729.75 MiB** | **713.75 MiB** | 669.41 MiB | 488.43 MiB |

   - Peak breakdown on `22528x5632` at `bf12_csr_bench.hip:191-193` (before `swap(w)`): `d_flush` (`64.00` or `48.00 MiB`) + host `w` (`242.00 MiB`) + host `cont` (`181.66 MiB`) + host `hx` (`0.09 MiB`) + GPU `d_w` (`242.00 MiB`) = **`729.75 MiB`** (`713.75 MiB` at `--flush-mb 48`).
   - All `>= 45 MiB` host buffers exceed glibc's mmap threshold, so `swap()` calls `munmap()` immediately. All per-shape GPU buffers are freed via `hipFree` at the end of `bench_shape()` (`0x1477a..0x147b2`).
   - Headroom to `1.0 GiB` (`1024 MiB`) for ROCm/HIP context: **`~294 MiB`** at `--flush-mb 64` and **`~310 MiB`** at `--flush-mb 48` (still `1.5x` the `32 MiB` MALL + `2 MiB` L2 = `34 MiB` cache hierarchy).

### `d_err`, Parity, SHA-256 & ISA Verification (`bf12_csr_bench`)
- **`d_err == 0` checks:** Confirmed in source and binary at three points per shape:
  1. `hipMemsetAsync(d_err, 0, 4)` -> raw parity launch -> sync -> `hipMemcpy(&err_raw, d_err, 4, D2H)` (`0x1362a`).
  2. `hipMemsetAsync(d_err, 0, 4)` -> packed parity launch -> sync -> `hipMemcpy(&err_pk, d_err, 4, D2H)` (`0x137a1`). Both `err_raw == 0 && err_pk == 0` are required for `parity_ok`.
  3. Sticky post-timing check after all warmup + timed reps: `hipMemcpy(&err_end, d_err, 4, D2H)` (`0x14293`); `err_end != 0` prints `sticky d_err=0x...`, sets `all_ok = false`, and returns exit code `1`.
- **Codec bit-exactness:** Verified `decode8` (`perm32`, `emap16_4`, `merge_sm_exp`) exhaustively in Python over all `16 x 256 = 4096` `(code, sm)` combinations: `0` mismatches.
- **SHA-256:** `392ce0899900a5ec650829faa1ef97d927a0e865eeef0694e1d5513f488f77c7` (exact match).
- **ISA audit (`audit_isa.py -v gfx1151`):** Passed (6 kernels, 1 image, wave32, 0 spills, 0 scratch, 0 FP64, 0 cooperative launches):
  - `bf12_csr_gemv_kernel<1u, true>`: 29 VGPR, 31 SGPR, 5124 B LDS, 2 `v_bfi_b32`
  - `bf12_csr_gemv_kernel<4u, true>`: 32 VGPR, 34 SGPR, 8208 B LDS, 2 `v_bfi_b32`
  - `bf12_csr_gemv_kernel<4u, false>`: 35 VGPR, 48 SGPR, 8208 B LDS, 2 `v_bfi_b32`
  - `raw_bf16_gemv_kernel<1u, true>`: 25 VGPR, 23 SGPR, 5124 B LDS
  - `raw_bf16_gemv_kernel<4u, true>`: 30 VGPR, 24 SGPR, 8208 B LDS
  - `raw_bf16_gemv_kernel<4u, false>`: 38 VGPR, 34 SGPR, 8208 B LDS

### Non-Blocking Caveats & Hardening Notes (`bf12_csr_bench`)
1. **GPU-vs-GPU parity without output pre-poisoning or CPU oracle (`bf12_csr_bench.hip:273-306`):** `d_yr` and `d_yp` are not poisoned before launch and `reference_matmul_raw` is not called. Because we verified from the `gfx1151` disassembly that both kernels execute the full GEMV loop and write all `4*N` outputs, this is not a blocker for this run. When reviewing live output, confirm `err=0/0`, `diffs=0`, and that `hash_raw`/`hash_pk` do **not** equal the all-zero FNV64 sentinels (`5632x5632`: `a3801a93124da325`, `7168x5632`: `045b5aaabee52325`, `8192x5632`: `c74b47c8c74a2325`, `22528x5632`: `cec5881a3cd02325`). For future revisions, `hipMemset` `d_yr`/`d_yp` to distinct non-zero patterns (`0xFF` / `0xAA`) before parity.
2. **Cache flush method (`bf12_csr_bench.hip:254`):** `do_flush()` uses `hipMemsetAsync` rather than a cached read-modify-write kernel. Confirm on the live run that `rawW_GB/s` stays near the measured LPDDR5X ceiling (`~200-215 GB/s`); numbers well above `230 GB/s` would indicate incomplete MALL eviction.
3. **Intra-wave LDS WAW ordering (`bf12_csr_gfx1151.hip:265-278`):** `ds_store_b128` (lane `col/8`) is followed by CSR `ds_store_b16_d16_hi` (lane `col & 31`) without a wave barrier. On GFX11 hardware, LDS instructions from the same wavefront execute in program order, and we verified in this compiled ELF that `ds_store_b128` (`0x5A64`) strictly precedes `global_load_b32` (`0x5AE0`) + `s_waitcnt vmcnt(0)` (`0x5AE8`) + `ds_store_b16_d16_hi` (`0x5B34`) + `s_waitcnt lgkmcnt(0)` (`0x5B58`) + `s_barrier` (`0x5B60`) across all 3 `bf12_csr_gemv_kernel` variants. For future source edits, add `__builtin_amdgcn_wave_barrier()` before the CSR loop to forbid compiler reordering across future LLVM versions.
4. **Uncaught div-by-zero on failed timing launch (`bf12_csr_bench.hip:372-383`):** `time_one()` discards the return value of `launch_raw()`/`launch_pk()` via `(void)` (the lambda still sets `all_ok = false`), and summary ratios do not guard `pk_ev_ms == 0.0`. Safe when launches succeed; any failure already marks `BENCH_VERDICT FAIL` and returns exit code `1`.

---

## Safe CLI Invocations

- **`bf12_csr_bench` (APPROVED):**
  - Recommended conservative margin (`713.75 MiB` peak buffers, `~310 MiB` headroom to `1.0 GiB`, `1.4x` L2+MALL flush):
    ```sh
    ./bf12_csr_bench --reps 15 --warmup 5 --flush-mb 48
    ```
  - Default `2x` MALL flush (`729.75 MiB` peak buffers, `~294 MiB` headroom to `1.0 GiB`; safe provided node ROCm context RSS is below `~270 MiB`):
    ```sh
    ./bf12_csr_bench --reps 15 --warmup 5 --flush-mb 64
    ```
- **`df11_bench` (BLOCKED):** Do not invoke on any node until `df11_bench.hip:97` (`const unsigned lut_used = view.lut.used;`) and `df11::pack()` tight `.reserve()` are fixed, rebuilt, ISA-audited, and independently re-reviewed.

## Scope & Verification Boundaries
- **Verified in this session (CPU 6 pinned, read-only):** SHA-256 checksums, byte-exact embedded `.hipfb`/`.out` match inside both ELFs, `audit_isa.py -v gfx1151`, full x86-64 `objdump` disassembly of host setup/launchers/printf, full AMDGPU `llvm-objdump -d --mcpu=gfx1151` + `llvm-readelf -n` disassembly of all 9 kernels across both binaries, exhaustive 4096-entry Python verification of `BF12` `decode8`, and exact host+GPU memory timelines.
- **Not verified (out of scope for dev-machine read-only audit):** Live GPU execution, live ROCm/HIP context RSS on the compute node, and live cold-MALL throughput numbers.
