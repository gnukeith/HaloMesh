[Local workflow details omitted.]

[Local workflow details omitted.]
- **Date:** 2026-12-29
- **Artifact under review:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/df11/df11_bench`
- **Sources audited:**
  - `df11_bench.hip` (SHA-256 `d24dc9f91dcc5c9ab0a557b250b19ae8b06789f0a779c8bd8f92741858103b77`)
  - `df11_gfx1151.hip` (SHA-256 `959ee29e5b4280ad5f0ac922c9e303a09e29ff0ee953bcba7304d3652c346798`)
  - `df11_gfx1151_spec.hpp` (SHA-256 `56cca3c771cafa1086b0a584d6f1a30c117b0b8df49e117f5327bcb40cc0dd85`)
  - `audit.log` (SHA-256 `2601aea68066af189fefa8f013990e6eac2947379c4c1b2a8461bdeb7fc8ab1b`)
- **All local checks pinned with:** `nice -n 19 ionice -c 3 taskset -c 6`
- **Verdict:** **APPROVE**

## What this change does

This re-review audits the rebuilt `df11_bench` gfx1151 benchmark binary after two targeted fixes: loading `lut_used` from `view.lut.used` (instead of zero) and calling `blob.shrink_to_fit()` before allocating GPU buffers, compiled with `-Wall -Wextra -Werror`. All four verification gates pass against the exact binary bytes on disk, with zero Critical, High, or Medium findings.

---

## Verification Gate Results

### 1. Exact SHA-256 & Binary Provenance: PASS

- **Expected SHA-256:** `271d193f1addddcfd41c0b1eb90e6bffc9a7a0929274651201a574acfc6fbff3`
- **Observed SHA-256 (start and end of review):** `271d193f1addddcfd41c0b1eb90e6bffc9a7a0929274651201a574acfc6fbff3`
- **ELF metadata:** 64-bit x86-64 PIE (`70,440` bytes), `clang version 22.0.0.rocm` + `LLD 22.0.0`. Only glibc's CRT `atexit.c` carries DWARF info; `df11_bench.hip` has zero debug compile units, zero sanitizer symbols (`asan`/`ubsan`/`tsan`/`msan`), zero `__assert_fail` imports, zero cooperative kernel imports (`hipLaunchCooperativeKernel` absent), and zero PII, `/home/<user>/` paths, or private IP strings in the binary.
- **Embedded fatbin check:** `.hip_fatbin` (`off 0x2000`, `size 0x4f50`, SHA-256 `414ff4d28ec570d701d60294570c514371c7ea0af37e91d8780d9e3450fe9634`) matches `df11_bench.hip-hip-amdgcn-amd-amdhsa.hipfb` byte-for-byte.

### 2. Live `audit_isa.py -v gfx1151`: PASS

Executed live with `/usr/lib64/rocm/llvm/bin` on `PATH` against `df11_bench` (`EXIT=0`), producing output byte-for-byte identical to `audit.log` (`diff -u` exit `0`):

```text
VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL
4 6 0 0 0 0 (anonymous namespace)::evict(unsigned int*)
34 17 4096 0 20 0 void df11::gemv4<true>(unsigned int const*, unsigned short const*, unsigned int, float const*, float*, unsigned int*, unsigned int, unsigned int)
28 16 2048 0 20 0 void df11::gemv4<false>(unsigned int const*, unsigned short const*, unsigned int, float const*, float*, unsigned int*, unsigned int, unsigned int)
/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/df11/df11_bench gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 3, 'images': 1, 'wmma': 0, 'bpermute': 40, 'bfi': 0}
```

Direct disassembly of the extracted `df11_bench.0.hipv4-amdgcn-amd-amdhsa--gfx1151` code object confirms:
- Target `amdgcn-amd-amdhsa--gfx1151`, `wavefront_size: 32`, `vgpr_spill_count: 0`, `sgpr_spill_count: 0`, `private_segment_fixed_size: 0`, `uses_dynamic_stack: false`, `Occupancy: 16` across all 3 kernels.
- `0` FP64 or scratch instructions (`_f64` / `scratch_` count = `0`).
- Strict IEEE FP32 accumulation preserved: `32` inline `v_fma_f32` and `40` inline `v_add_f32` instructions (`ieee_mode=1`, `float_round_mode_32=0`, `float_denorm_mode_32=3`).
- `gemv4<true>` loads `used` from kernarg offset `0x10` (`0x2304: s_load_b32 s3, s[0:1], 0x10`), guards the LDS LUT copy with `v_cmpx_gt_u32_e64 s3, v0`, and publishes `lut` (`offset:2048`) via `__syncthreads()` (`s_waitcnt lgkmcnt(0); s_barrier`) before any `Reader::read(lut)` lookup.

### 3. x86 Disassembly Proof for `lut_used`: PASS

`struct View` (placed on stack at `0x3f0(%rsp)` inside inlined `bench()` in `main`) has exact System V x86-64 offsets:
- `view.data` at `+0x000` (`0x3f0(%rsp)`)
- `view.rows` at `+0x008` (`0x3f8(%rsp)`)
- `view.cols` at `+0x00c` (`0x3fc(%rsp)`)
- `view.raw` at `+0x010` (`0x400(%rsp)`)
- `view.lut.entries[1024]` at `+0x014` (`0x404(%rsp)`, `2048` bytes)
- `view.lut.used` at `+0x814` (`0xc04(%rsp)`, `4` bytes)

Verified end-to-end in `objdump -d -C df11_bench`:
1. **`df11::validate` populates `view.lut.used` (`0xd7d7..0xd7e7`):** calls `df11::canonical` and copies all `0x804` bytes (`Table`: `entries[1024]` + `used`) into `0x14(%rdi)`, writing `view.lut.used` at `0x814(%rdi)` (`0xc04(%rsp)` in caller; exact runtime value = `512` for all 4 benchmark shapes).
2. **`main` loads `lut_used` from `view.lut.used`, NOT zero (`0x96f2`):**
   ```asm
   96f2: movzwl 0xc04(%rsp),%ebp     ; lut_used = uint16_t(view.lut.used)
   96fa: lea    -0x1(%rbp),%eax
   96fd: cmp    $0x400,%eax          ; require(lut_used > 0 && lut_used <= 1024)
   9702: jae    c387                 ; throws std::invalid_argument("invalid lut_used")
   ```
3. **GPU LUT upload uses `lut_used` (`0x9718..0x972b`, `0xcaa0..0xcae2`):** calls `Buffer<uint16_t>::Buffer(&lut, %rbp, &0x404(%rsp))`, allocating and copying `lut_used * 2` bytes (`1024` bytes) from `view.lut.entries` to device memory.
4. **`lut_used` is spilled before the rep loop (`0x98d8`):** `mov %rbp, 0xe0(%rsp)`.
5. **`gemv4<true>` launch passes `lut_used` as arg 2 (`0x9d67..0x9e68`):**
   ```asm
   9d67: mov    0xe0(%rsp),%rax      ; reload lut_used
   9d6f: mov    %eax,0xcc(%rsp)      ; kernarg slot for `unsigned used`
   ...
   9dbe: lea    0xcc(%rsp),%rax
   9dc6: mov    %rax,0x10(%rsp)      ; kernel args[2] = &used
   ...
   9e50: lea    0x6779(%rip),%rdi    ; df11::gemv4<true>
   9e68: call   hipLaunchKernel@plt
   ```
   (`gemv4<false>` at `0x9bf1` intentionally sets `0xcc(%rsp)` to `0u` and `table` to `nullptr`.)
6. **Summary JSONL `"lut_bytes"` uses `2 * lut_used` (`0xa1db`, `0xc00b`):** `mov 0xe0(%rsp), %rbp` -> `lea 0x0(%rbp,%rbp,1), %ecx`.

### 4. Exact Peak Host+GPU Memory & Zero Dangling `blob`/`view` Use: PASS

#### Disassembly proof of `shrink_to_fit()`, `swap(w)`, `swap(blob)`, and lifetime safety

- **`blob.shrink_to_fit()` (`0x959b..0x9664`):** compares `blob.capacity()` vs `blob.size()`; when larger, allocates exact `size` bytes (`0x95ee: operator new`), copies (`0x961e: memcpy`), updates `blob` pointers (`0x110..0x120(%rsp)`), and frees the oversized capacity (`0x965f: operator delete`) BEFORE GPU `raw` is allocated (`0x9677`).
- **`swap(w)` (`0x967c..0x9687`):** immediately frees host `w` (`operator delete`) right after GPU `raw` upload completes.
- **`swap(blob)` (`0x978e..0x97bd`):** zeroes `0x110..0x120(%rsp)` and calls `operator delete` right after GPU `packed` upload completes and BEFORE GPU `flush` (64 MiB), `errors`, `dx`, and `dy` are allocated (`0x97c2..0x9882`).
- **Zero dangling uses after `0x978e`:**
  - Source (`df11_bench.hip:106-159`): neither `blob` nor `view` is referenced after `std::vector<uint32_t>().swap(blob)`. Only by-value copies (`w_count`, `blob_words`, `lut_used`) and device buffers (`lut.p`, `packed.p`) remain live.
  - Binary (`0x978e..0xcaa0`, checked across all `±0x10` `%rsp` push/sub adjustments): **0** instructions access any byte of `view` (`0x3f0..0xc07(%rsp)`), and **0** instructions between `0x97c2` and teardown (`0xc0b8`, `0xc941`) access `blob` (`0x110..0x120(%rsp)`). Both normal and EH destructors test `0x110(%rsp) != nullptr` (guaranteed null).
- **Per-shape teardown (`0xc043..0xc10e`, `0x8890`):** destroys both `hipEvent_t`s, calls `hipFree` on all 7 GPU buffers (`dy`, `dx`, `errors`, `flush`, `packed`, `lut`, `raw`), and deletes all remaining host vectors (`expected`, `y`, `x`) before moving to the next shape in `{5632, 7168, 8192, 22528}`.

#### Exact peak explicit host+GPU memory across all 4 shapes (`k = 5632`)

Measured by reproducing the exact deterministic `std::mt19937(318 + n)` + `std::normal_distribution<float>(0, 0.03f)` stream against `df11_gfx1151_spec.hpp` with exact global `operator new`/`delete` tracking (matching `_M_default_append` at `0xf160` in `df11_bench`) and verified against Linux glibc 2.44 `/proc/self/status` `VmRSS`/`VmHWM`:

| Shape (`n x k`) | `w` (MiB) | `blob` exact (MiB) | `blob` pre-shrink cap (MiB) | `lut_used` | Phase A: `pack()` peak (MiB) | Phase B: `shrink_to_fit()` peak (MiB) | Phase C: after GPU `raw`, pre-`swap(w)` (MiB) | Phase F: after GPU `packed`, pre-`swap(blob)` (MiB) | Phase H: steady loop (MiB) | **Overall Explicit Peak** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `5632 x 5632` | 60.50 | 40.37 | 58.72 | 512 | 148.85 | 159.85 | 161.63 | 141.50 | 165.30 | **165.30 MiB** |
| `7168 x 5632` | 77.00 | 51.38 | 58.71 | 512 | 165.39 | 187.40 | 205.68 | 180.06 | 192.88 | **205.68 MiB** |
| `8192 x 5632` | 88.00 | 58.72 | 88.05 | 512 | 220.42 | 235.11 | 235.06 | 205.78 | 211.27 | **235.11 MiB** |
| `22528 x 5632` | 242.00 | 161.48 | 293.47 | 512 | 683.00 | **697.73** | **646.25** | 565.74 | 468.68 | **697.73 MiB** |

Budget audit for worst-case `n = 22528, k = 5632`:
- **Explicit allocated peak (conservative virtual capacity, Phase B inside `blob.shrink_to_fit()`):** **`697.73 MiB`** (`731,620,480 B`, host-only: `242.00 w + 0.77 x/y/expected + 293.47 old_cap + 161.48 shrunk_blob`, `0 B` GPU) -> **PASS (`< 750 MiB`, `52.27 MiB` headroom)**.
  - Without `blob.shrink_to_fit()`, Phase C would have reached `778.24 MiB` (`> 750 MiB`). The fix directly resolves that overrun.
- **Explicit physical-resident peak (faulted host pages + GPU allocations, Phase C):** **`646.25 MiB`** (`677,646,152 B` = `404.25 MiB` host + `242.00 MiB` GPU) -> **PASS (`< 750 MiB`, `103.75 MiB` headroom)**.
  - Kernel `/proc/self/status` on glibc 2.44 confirms untouched tail pages in `old_cap` are never faulted (host `VmHWM` during `shrink_to_fit()` = `569.05 MiB`) and large freed buffers are immediately `munmap()`ed back to the OS (`VmRSS` drops `407.67 -> 165.66 MiB` on `swap(w)` and `165.66 -> 4.18 MiB` on `swap(blob)`).
- **Steady GPU-loop footprint (Phase H):** **`468.68 MiB`** (`0.77 MiB` host + `467.91 MiB` GPU, including the `64.00 MiB` MALL `flush` buffer).
- **Total peak including ROCm runtime overhead (~100-150 MiB):** `~796-800 MiB` physical peak (and `~848 MiB` even against conservative virtual capacity peak) -> **PASS (`< 900 MiB`)**.

---

## Additional Correctness, Security & Perf-Integrity Checks

- **Exact bit-for-bit parity:** `reference()` uses `std::fma` (`fmaf@plt` in x86 disassembly) and exact binary-tree reduction matching `gemv4`'s `strict_f32_fma` (`v_fma_f32`) + `__shfl_xor` `strict_f32_add` (`v_add_f32`). Every warmup and timed rep poisons `dy` with `0xff` (NaN), resets `errors` to `0`, and checks `!err`, FNV-1a bit-hash, and `bcmp` (`std::memcmp == 0`) against `expected`.
- **Reader bounds safety:** `pack()` appends a trailing zero guard word and `validate()` requires `!a.back()`, guaranteeing `Reader::read()` lookahead `word[1]` stays in-bounds on the final lane of the final coded row.
- **No silent fallbacks or external attack surface:** `main()` enforces `gfx1151` + `warpSize == 32`, ignores CLI args, opens no files or sockets, and returns exit code `1` on any HIP error, invalid shape/LUT, nonfinite value, or bit mismatch.
- **`performance` red-flag scan (`perf_redflag_scan.py` on all 3 sources: 22 hits = 8 HIGH, 14 CHECK):**
  - `BLOCKING_COPY` (`df11_bench.hip:27, 111, 118, 119, 140, 141`): **Justified** (benchmark setup, poisoning, and verification readback strictly outside the `[begin, end]` timed kernel window).
  - `HOST_SYNC` (`df11_bench.hip:122, 135`): **Justified** (benchmark isolation sync after `evict` before `begin` and at `end` for timing).
  - `ALLOC_IN_PATH` (`df11_bench.hip:25, 29, 36`): **Justified** (per-shape RAII `Buffer` setup/teardown outside the rep loop).
  - `FP64_IN_KERNEL` (`df11_bench.hip:78, 113, 148`): **False positive** (host-only timing/median code; `0` FP64 instructions in device ELF).
  - `LOGGING_IN_PATH` (`df11_bench.hip:149, 155, 171`): **Justified** (JSONL benchmark reporting outside timed region and fatal stderr diagnostic).
  - `UNROLL_OFF` (`df11_gfx1151.hip:43`): **Justified** (`#pragma unroll 1` on outer `k += 128` loop keeps VGPRs at 34/28 with 0 spills and 16 waves/SIMD occupancy).
  - `BARRIER_ADDED` (`df11_gfx1151.hip:52, 65`): **Justified** (required LDS barriers for `xs` and first-iteration `lut` publication).
  - `ATOMIC_OR_VOLATILE` (`df11_gfx1151.hip:79`): **Justified** (cold error-only `if (err) atomicOr`, wave-coalesced to 1 atomic per wave in ISA).
  - `ATOMIC_OR_VOLATILE` (`df11_gfx1151_spec.hpp:36`): **False positive** (host-only `#else` branch of `strict_f32_add`; device emits `v_add_f32`).

## Findings

- **Blocking:** None.
- **Should fix:** None.
- **Informational (non-blocking):** `df11_bench.hip:102` narrows `unsigned view.lut.used` to `uint16_t lut_used` before the range check on line 103. This is safe because `validate()` populates `view.lut` exclusively through `canonical()`, which enforces `256 <= tab.used <= 1024`. No rebuild needed.

---

## Verdict

**APPROVE**

`df11_bench` (`271d193f1addddcfd41c0b1eb90e6bffc9a7a0929274651201a574acfc6fbff3`) passes Stage 4 Reviewer A independent pre-deploy verification and is safe to push and run on an idle `gfx1151` (Strix Halo) target node once Stage 2/4 Reviewer B also signs off.

## Safe CLI (Target `gfx1151` Node)

```bash
# 1. Verify exact SHA-256 on target node before execution (fail closed on mismatch)
printf '%s  %s\n' \
  '271d193f1addddcfd41c0b1eb90e6bffc9a7a0929274651201a574acfc6fbff3' \
  /tmp/df11_bench | sha256sum -c - && \
chmod 0755 /tmp/df11_bench && \
# 2. Run on idle gfx1151 GPU without HSA_OVERRIDE_GFX_VERSION, bounded by timeout
env -u HSA_OVERRIDE_GFX_VERSION HIP_VISIBLE_DEVICES=0 \
  timeout --signal=TERM --kill-after=10 180 \
  stdbuf -oL /tmp/df11_bench \
  > /tmp/df11_bench.jsonl 2> /tmp/df11_bench.err

# 3. Inspect exit code / stderr, pull /tmp/df11_bench.jsonl back to dev, then remove temp artifacts
rm -f /tmp/df11_bench /tmp/df11_bench.jsonl /tmp/df11_bench.err
```
