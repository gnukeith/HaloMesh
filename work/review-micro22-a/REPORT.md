[Local workflow details omitted.]

Target: Track 1+2 Dispatch #3 `w2_bm64_v2` (`LD-DEC28`: Routed U2 W2 BM64 LDS cut `35,072 B -> 26,112 B`, `3 -> 5 CTAs/WGP` = `+66.7%` waves/SIMD).
Target directory: `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/w2_bm64_v2/`
[Local workflow details omitted.]
Containment: All shell commands pinned to CPU 1 (`taskset -c 1`). Zero tracked edits, zero global edits, zero `hipcc`/`ssh`/`scp`/`cargo`/GPU execution, zero `hw-runs/` access. All disassembly and patch/test runs executed strictly inside `/tmp/rev-micro22-a`, which is deleted and confirmed `TMP_ABSENT_OK`.

## Verdict

**BLOCK** (package verdict for `w2_bm64_v2/`).

The pinned upstream patch `w2_bm64_lds_cut_vs_cand_c_v4b.patch` (`sha256: 54dca566...`) has a **CRITICAL silent data corruption bug** at line 50 (`if (row < tile.rows) src = p.jobs[src] / 6;` inside `grouped_w2_cut`). Routed W2 reads `s.mid` and `s.mid_scale` in CSR position order (`src = tile.begin + row`), not token order (`p.jobs[src] / 6`, which is strictly for W1/W3 when `First && !Shared`). Applying this patch to Track 1 (`cand-c-v4b-cross`) or Track 2 (`spellbreak-c-v2-cross`) corrupts `6,143 / 6,144` (`99.98%`) of routed W2 rows on `M=1024` balanced routing.

Separately, the **standalone microbench binary** `w2_bm64_v2_bench` (`sha256: 2f792ef3...`) and its source `w2_bm64_v2_bench.hip` do **not** have this bug: `w2_bm64_v2_bench.hip:275` uses `const size_t src = tile.begin + row;` for both Arm A and Arm B, and every ISA, `.kd`, barrier CFG, 0-ULP math, x86-64 host harness, memory budget, sanitizer, and binary hygiene check passed cleanly. Because the bench and CPU oracle both omitted the broken `p.jobs[src] / 6` line, neither caught the divergence in `w2_bm64_lds_cut_vs_cand_c_v4b.patch`.

- **Patch status:** **BLOCKED**. Delete line 50 from `w2_bm64_lds_cut_vs_cand_c_v4b.patch`, rebuild/re-lock `SHA256SUMS`, and re-run Stage 4 sign-off before applying to Track 1 or Track 2.
- **Standalone bench command (only valid for isolated microbench timing/parity on `w2_bm64_v2_bench` sha256 `2f792ef3...`, or after the patch fix is re-verified):**
  ```bash
  ./w2_bm64_v2_bench --reps 10 --warmup 2 --flush-mb 64
  ```

---

## What this change does

`w2_bm64_v2` replaces the stock depth-4 padded LDS staging in routed W2 BM64 (`grouped_project<false, false, 64, Panel::padded>`, `a[4] + weights[4]` = `35,072 B`, 3 CTAs/WGP, 6 waves/SIMD) with a depth-3 zero-pad XOR-swizzled schedule (`a[3] + weights[3]` = `26,112 B`, 5 CTAs/WGP, 10 waves/SIMD, `+66.7%` occupancy on gfx1151). For `K=768` (`24` K32 blocks), 3 divides 24 cleanly into 8 chunks (`15` dynamic barriers/CTA vs `11` stock) while keeping the exact K32 accumulation order (`v_wmma -> v_rndne_f32 -> * sx -> fmaf(..., sw, acc)`).

## Changes and why

| File | Role | Review outcome |
|---|---|---|
| `w2_bm64_lds_cut_vs_cand_c_v4b.patch` | Upstream `kernels/hip/linear.hip` patch adding `grouped_w2_cut` | **BLOCK (Critical bug at line 50: wrong `src` row index)** |
| `w2_bm64_v2_bench` + `w2_bm64_v2_bench.hip` | Standalone gfx1151 Arm A vs Arm B microbench & 0-ULP parity harness | **PASS (no defects; matches stock `linear.hip` `src = tile.begin + row`)** |
| `w2_bm64_v2_spec.hpp` + `test_w2_bm64_v2.cpp` | Pure C++20 LDS/bank/lifetime checker, bit-exact CPU oracle, harness model | **PASS on tested specs (34,872 / 120,544 checks), but missed patch drift** |

---

## Blocking Findings

### 1. CRITICAL: `w2_bm64_lds_cut_vs_cand_c_v4b.patch:50` (patched `kernels/hip/linear.hip:1842`) silently corrupts routed W2 input row indexing

- **Evidence level:** Level 3 (traced exact upstream source in both tracks) + Level 4 (computed exact failure rate in Python).
- **Root cause:** In `w2_bm64_lds_cut_vs_cand_c_v4b.patch:48-50` inside `grouped_w2_cut`:
  ```cpp
  const hm_bf16 *input = s.mid;
  const float *scales = s.mid_scale;
  size_t src = tile.begin + row;
  if (row < tile.rows) src = p.jobs[src] / 6;
  ```
  Compare with stock `grouped_tile<First, Shared, Rows, Layout>` in both `/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src/kernels/hip/linear.hip:1579-1586` and `/workspace/HaloMesh-DSpine-study-20261228/research128/spellbreak-c-v2-cross/src/kernels/hip/linear.hip:1579-1586`:
  ```cpp
  const auto *input = First ? s.out : s.mid;
  const auto *scales = First ? reinterpret_cast<float *>(s.out + size_t(p.m) * p.k) : s.mid_scale;
  if constexpr (First && Shared) scales += size_t(p.m) * p.k / 32;
  size_t src = tile.begin + row;
  if constexpr (First && !Shared) {
      if (row < tile.rows) src = p.jobs[src] / 6;
  } else if constexpr (!First && Shared)
      src += 6 * p.m;
  ```
  W1/W3 (`First == true, Shared == false`) writes `s.mid` and `s.mid_scale` indexed by CSR position `pos = tile.begin + r` (`0 <= pos < 6 * p.m`; see `linear.hip:1728-1730` and `1756-1759`). Therefore, for routed W2 (`First == false, Shared == false`), `src` MUST remain `tile.begin + row`. Dividing `p.jobs[src]` by 6 maps CSR position to a token index in `[0, p.m)`, which is only valid for W1/W3 reading token-indexed `s.out`.
- **Concrete failure scenario:** On `M=1024` balanced routing (`6,144` CSR rows across `E=384` experts, 16 rows/expert):
  - At CSR position `pos = 1` (expert 0, token 64), `p.jobs[1] = 384`, so `p.jobs[1] / 6 = 64`.
  - Stock `grouped_tile<false, false, 64, Panel::padded>` reads `s.mid[1]` (expert 0's hidden activations for token 64).
  - Patched `grouped_w2_cut` reads `s.mid[64]` (expert 4's hidden activations for token 0).
  - Across all `6,144` routed rows, **`6,143 / 6,144` (`99.98%`) read the wrong row of `s.mid` and `s.mid_scale`**, and rows `[1024, 6144)` of `s.mid` are never read at all.
- **Why microbench and CPU tests missed it:** Both `w2_bm64_v2_bench.hip:275` (`const size_t src = tile.begin + row;`) and `w2_bm64_v2_spec.hpp:641` (`size_t src = tile.begin + row;`) omitted the erroneous `p.jobs[src] / 6` line, creating silent drift between the tested kernel and the upstream patch.
- **Required fix:** Delete line 50 (`if (row < tile.rows) src = p.jobs[src] / 6;`) from `w2_bm64_lds_cut_vs_cand_c_v4b.patch`, verify exact line-by-line parity of `grouped_w2_cut` with `w2_kernel<true>` and stock `grouped_tile<false, false, 64, Panel::padded>`, refresh `SHA256SUMS`, and re-run Stage 4 review.

---

## Should Fix / Minor / Informational Notes

1. **Should fix (test gap):** `test_w2_bm64_v2.cpp` validated `w2_bm64_v2_spec.hpp` and upstream `formats.hpp`/`packed.hpp`, but had no parity check against the patched `grouped_w2_cut` source in `w2_bm64_lds_cut_vs_cand_c_v4b.patch`. After fixing Blocking #1, add a source/regression check ensuring `grouped_w2_cut` never indexes `s.mid` via `p.jobs[...] / 6`.
2. **Informational (Arm A `.kd` `.amdhsa_next_free_vgpr`):** In the compiled HSACO (`clang version 22.0.0.rocm`), both `w2_kernel<true>` and `w2_kernel<false>` use `133` VGPRs (`max v132`, `.vgpr_count: 133`, `.num_vgpr: 0x85`), with zero spills and zero private scratch. In `.rodata` `.kd`, `w2_kernel<true>` emits `.amdhsa_next_free_vgpr 136` (`rsrc1=0xe0af0010`, `ceil24(136)=144` -> `floor(1536/144) = 10 waves/SIMD = 5 CTAs/WGP`), while `w2_kernel<false>` emits `.amdhsa_next_free_vgpr 224` (`rsrc1=0xe0af001b`, `ceil24(224)=240` -> `floor(1536/240) = 6 waves/SIMD = 3 CTAs/WGP`). Because Arm A's `35,072 B` LDS already caps occupancy at `3 CTAs/WGP` (`6 waves/SIMD`), this does not penalize Arm A below its true 3-CTA ceiling.
3. **Informational (synthetic U2 `pages = nullptr` on GPU bench):** `w2_bm64_v2_bench.hip:982` runs GPU parity/timing with `pages = nullptr`. The exception-patch path is compiled into `w2_kernel<true>` (verified in gfx1151 ISA at `0x3664..0x37a8`) and exhaustively tested against upstream `hm::unpack_scale2` in `test_w2_bm64_v2.cpp`.
4. **Nit (`w2_bm64_v2_bench.hip:547`):** `MemTracker::reserve` tests `current + bytes >= kMemLimitBytes`. No caller can overflow 64-bit `size_t` (max single request `<= 1 GiB`), though `bytes >= kMemLimitBytes || current >= kMemLimitBytes - bytes` is strictly overflow-proof in general.
5. **Nit (`test_w2_bm64_v2.cpp:139`):** Comment `// 16/6 = 2.67x` should read `// 10/6 = 1.67x` (`10 * 10 / 6 == 16`).

---

## Detailed Checklist Verification

### 1. Integrity & Permissions (`START == END == PINNED`)

All 5 pinned artifacts matched exact SHA-256 at START and END, `sha256sum -c SHA256SUMS` returned `5/5 OK` both times, directory and binary are `0555`, and all source/log/metadata files are `0444`.

| File | Mode | Pinned / START / END SHA-256 | Match |
|---|---:|---|---|
| `w2_bm64_v2/` (dir) | `0555` | - | OK |
| `w2_bm64_v2_bench` | `0555` | `2f792ef3b6251a8c07072ac6a5c199004082401d515705035058997d4adc75f2` | START == END == PINNED |
| `w2_bm64_lds_cut_vs_cand_c_v4b.patch` | `0444` | `54dca56648e6fa1c62e3ecd64f6b859200b5d715efbaab4e02b82b84519317e4` | START == END == PINNED |
| `w2_bm64_v2_spec.hpp` | `0444` | `f7174a5d48d6e5703721aadfd7c1cb8f6e0ca1df66ee069767a2b0403af81fd4` | START == END == PINNED |
| `w2_bm64_v2_bench.hip` | `0444` | `ca3b2e746645b8a8e5cc6b3bd39ba469debf0c18634bca41dfd2fc8d39281d11` | START == END == PINNED |
| `test_w2_bm64_v2.cpp` | `0444` | `b15fedaf0f02c4fbbcffda1fdae5b5b143378d16c75d2dceb9382ff42a7945c5` | START == END == PINNED |
| `audit.log`, `REPORT.md`, `SHA256SUMS` | `0444` | read-only verified | OK |

### 2. Independent `gfx1151` ISA, `.kd` Metadata, Barrier CFG, and 0-ULP Proof

Ran `audit_isa.py -v gfx1151` and `llvm-objdump` strictly on `/tmp/rev-micro22-a/w2_bm64_v2_bench`:

- **`audit_isa.py` output (exact match against `audit.log`):**
  - `w2bench::flush_kernel`: `8 VGPR / 11 SGPR / 0 B LDS / 0 WMMA / 0 bpermute / 0 bfi`
  - `w2bench::w2_kernel<true>`: `133 VGPR / 38 SGPR / 26112 B LDS / 24 WMMA / 0 bpermute / 0 bfi`
  - `w2bench::w2_kernel<false>`: `133 VGPR / 38 SGPR / 35072 B LDS / 32 WMMA / 0 bpermute / 0 bfi`
  - Summary: `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 3, 'images': 1, 'wmma': 56, 'bpermute': 0, 'bfi': 0}`.
- **`.kd` metadata (decoded directly from `.rodata` via `llvm-objdump --disassemble-all --mcpu=gfx1151 -j .rodata`):**
  - All 3 kernels: `denorm32=3`, `denorm16_64=3`, `round32=0`, `round16_64=0`, `ieee=1`, `dx10_clamp=1`, `wave32=1`, `wgp_mode=1`, `private=0`, `uses_dynamic_stack=0`.
  - `w2_kernel<true>`: `group_segment_fixed_size=26112`, `next_free_vgpr=136` (`ceil24=144`, `10 waves/SIMD = 5 CTAs/WGP`, `5 * 26,112 = 130,560 <= 131,072 B`).
  - `w2_kernel<false>`: `group_segment_fixed_size=35072`, `next_free_vgpr=224` (`ceil24=240`, `6 waves/SIMD = 3 CTAs/WGP`).
- **Barrier CFG & LDS race proof (`w2_kernel<true>`):**
  - All 5 prologue/loop exits to epilogue or `s_endpgm` are 100% CTA-uniform: `0x231c` (`count == 0`), `0x2324` (`blockIdx.y >= count`), `0x249c` (`p.hidden < 32`), `0x336c` (`p.hidden <= 127`, i.e., `blocks <= 3`), and `0x34d0` (`z + 3 >= blocks`).
  - All 3 static `s_barrier` instructions (`0x2c2c` peeled post-stage, `0x3610` loop top `if (z)`, `0x3b40` loop post-stage) execute with full restored `EXEC = 0xffffffff` (`s_or_b32 exec_lo, exec_lo, s6/s21`) and are immediately dominated by `s_waitcnt lgkmcnt(0)` with zero unwaited `ds_*` instructions along any CFG predecessor.
  - Inactive compute waves (`base >= tile.rows || col >= n`) skip the compute body via `0x2d78`/`0x3c1c`, restore full `EXEC` at `0x3360`/`0x347c`, and participate in every subsequent barrier.
  - LDS layout verified in ISA: `a[0..2]` at `0, 4352, 8704` (scales at `+4096`: `4096, 8448, 12800`), `weights[0..2]` at `13056, 17408, 21760` (`0x3300 + slot * 0x1100`), with XOR swizzles `wc ^ (2*j) ^ (2*slot)` (`v38/v37/v36/v39`) and `wc ^ (8*slot)` (`v21`). Exhaustive Python bank check across all 4 strips, 8 warps, and 4 quarters confirmed 0 bank conflicts on weight staging.
  - Dynamic barriers for `K=768` (`24` blocks = 8 chunks of 3): `1 + 7*2 = 15` (vs `11` stock). Zero RAW/WAR/WAW hazards.
- **0-ULP accumulation order in `w2_kernel<true>` ISA:**
  - Verified per stage across all 6 stages (peeled `b=0,1,2` and main loop `b=0,1,2`): every stage executes exactly `4` `v_wmma_f32_16x16x16_bf16`, `16` `v_rndne_f32_e32`, `16` `v_mul_f32`/`v_dual_mul_f32` (`p * sx`), and `16` `v_fma_f32`/`v_fmac_f32`/`v_dual_fmac_f32` (`fmaf(s, sw, acc)`) in ascending `b = 0, 1, 2` order. Total: `24` WMMA, `96` `v_rndne_f32`, `96` `mul`, `96` `fma/fmac` (exact 3/4 of stock's `32 / 128 / 128 / 128`), `34` `global_atomic_cmpswap_b32`, `16` `global_store_b16`.

### 3. Upstream Patch Verification (Scratch Copies Only)

Tested `git apply --check -C3 --whitespace=error` in `/tmp/rev-micro22-a/patch-check/`:

| Tree | Patch sequence | `git apply --check -C3 --whitespace=error` | Kernel parity vs stock `linear.hip` |
|---|---|---|---|
| Track 1 (`cand-c-v4b-cross/src`) | W2 standalone | PASS | **FAIL (Blocking #1: line 50 `src = p.jobs[src] / 6`)** |
| Track 2 (`spellbreak-c-v2-cross/src`) | W2 standalone | PASS | **FAIL (Blocking #1: line 50 `src = p.jobs[src] / 6`)** |
| Track 1 | W13 -> W2 stacked | PASS | **FAIL (Blocking #1)** |
| Track 1 | W2 -> W13 stacked | PASS | **FAIL (Blocking #1)** |
| Track 2 | W13 -> W2 stacked | PASS | **FAIL (Blocking #1)** |
| Track 2 | W2 -> W13 stacked | PASS | **FAIL (Blocking #1)** |

### 4. Host Harness x86-64 Disassembly & Binary Hygiene

Verified directly in `objdump -d -C`, `readelf -d`, `ldd`, and `strings -a` on `/tmp/rev-micro22-a/w2_bm64_v2_bench`:

- **Pre-check before device query/alloc:** `0x10ca8` calls `compute_plan` and `0x10cb5` compares `plan.peak` against `0xf000000` (`251,658,240 B = 240 MiB`) BEFORE `0x10ce3` (`hipGetDevicePropertiesR0600`), `0x10da5` (`hipSetDevice`), and `0x10f80` (`DevBuf<u8>`). Independent Python math confirmed exact `persistent = 107,101,188 B`, max single shape (`M=4096` skewed, `568` tiles) `shape_dev = 82,156,196 B`, `parity_host = 44,564,480 B`, total `plan.peak = 233,821,864 B` (`222.990 MiB`), slack `17,836,376 B` (`17.010 MiB`).
- **Destructor order before leak check & `{"correct":true}`:** In `main()`, `hipEventDestroy` runs at `0x1277c` and `0x12791`, followed by all 5 persistent `DevBuf` destructors (`hipFree` + `MemTracker::release`) at `0x127ab`, `0x127e8`, `0x12825`, `0x12862`, and `0x128a3`, BEFORE `0x128d9` (`tracker.peak > plan.peak`), `0x128e2` (`cmpq $0x0, 0x60(%rsp)` = `tracker.current != 0`), `0x12927` (`printf` stats), and `0x12933` (`puts("{\"correct\":true}")`).
- **Hoisted `d_err` reset:** `hipMemsetAsync(d_err, 0, 4, 0)` runs once per shape before parity (`0x112d6`, etc.) and once per shape before warmup (`0x11a44`). Inside `main::{lambda(bool)#1}` (`0x13110`), zero `hipMemset*` calls exist; only `flush_kernel`, `hipEventRecord`, `launch_kernel`, `hipEventRecord`, `hipEventSynchronize`, and `hipEventElapsedTime`.
- **Distinct poison bytes:** `check_parity` (`0xfed0`) fills Arm A with `0xa5` (`0xffca`) and Arm B with `0x5a` (`0x1013b`), runs `bcmp` (`0x10296`), and verifies zero surviving `0xa5a5` / `0x5a5a` words (`0x102e2`).
- **Reserve-before-allocate & allocation failure handling:** Both `DevBuf::DevBuf` (`0x14360`) and `HostBuf::HostBuf` (`0x14450`) check `< 0xf000000` before `hipMalloc` / `calloc`, release on failure, and call `fail()` with zero unchecked dereferences.
- **Binary & source hygiene:**
  - `readelf -d`: PIE enabled, zero `RPATH` / `RUNPATH`, clean `NEEDED` (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`).
  - `ldd`: all shared libraries resolved cleanly.
  - `strings -a`: 0 matches for `user`, `/home/`, `/root/`, `/Users/`, `/tmp/`, `HaloMesh`, `research128`.
  - Source/patch/log privacy grep: 0 hits for usernames, `/home/`, private IPs, or secrets.

### 5. Host Tests & Sanitizers (CPU 1)

Compilers: `g++ (GCC) 16.2.1 20261029`, `clang version 23.1.8` (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`). All Clang runs compiled **without** `-ffp-contract=off` (`test_w2_bm64_v2.cpp:17` uses `#pragma STDC FP_CONTRACT OFF`).

| Run | Mode | Result |
|---|---|---|
| GCC `-std=c++20 -O2 -Wall -Wextra -Werror` | Standalone | **34,872 checks, 0 failures** |
| Clang `-std=c++20 -O1 -g -fsanitize=address,undefined` (no `-ffp-contract=off`) | Standalone | **34,872 checks, 0 failures** |
| Clang `-std=c++20 -O2 -g -fsanitize=address,undefined` (no `-ffp-contract=off`) | Standalone | **34,872 checks, 0 failures** |
| GCC `-O2 -DW2_SPEC_USE_UPSTREAM` | Track 1 (`cand-c-v4b-cross`) | **120,544 checks, 0 failures** |
| GCC `-O2 -DW2_SPEC_USE_UPSTREAM` | Track 2 (`spellbreak-c-v2-cross`) | **120,544 checks, 0 failures** |
| Clang `-O1` ASan+UBSan `-DW2_SPEC_USE_UPSTREAM` (no `-ffp-contract=off`) | Track 1 | **120,544 checks, 0 failures** |
| Clang `-O2` ASan+UBSan `-DW2_SPEC_USE_UPSTREAM` (no `-ffp-contract=off`) | Track 1 | **120,544 checks, 0 failures** |
| Clang `-O1` ASan+UBSan `-DW2_SPEC_USE_UPSTREAM` (no `-ffp-contract=off`) | Track 2 | **120,544 checks, 0 failures** |
| Clang `-O2` ASan+UBSan `-DW2_SPEC_USE_UPSTREAM` (no `-ffp-contract=off`) | Track 2 | **120,544 checks, 0 failures** |

---

## Security Audit Coverage & Red-Flag Scan Dispositions

- **Security audit depth:** Quick pre-deploy review of all CLI entry points (`--reps`, `--warmup`, `--flush-mb`, `--arena-experts`, `--help`, 5/5 reviewed) and memory/allocation/privacy boundaries in `w2_bm64_v2_bench.hip`. Network/auth/SQL/XSS/SSRF checklists are N/A for a local standalone HIP microbenchmark with no network, shell, or filesystem I/O. No security vulnerabilities found.
- **`ml_redflag_scan.py` (7 hits: 0 HIGH, 7 CHECK):**
  - `test_w2_bm64_v2.cpp:260` (`NAN_MASK`): False positive (filters NaN/Inf only for `round_e4m3`/`activation_scale` domain sweep; separate `test_nan_inf` tests NaN/Inf rejection).
  - `test_w2_bm64_v2.cpp:619,636` (`SUBSET`): False positive (synthetic `1000 B` / `100 B` budget limits in unit tests).
  - `w2_bm64_v2_bench.hip:253`, `w2_bm64_v2_spec.hpp:546,548` (`NAN_MASK`): False positive (mandatory non-finite rejection mirroring upstream `store()`).
  - `w2_bm64_v2_bench.hip:1043` (`NAN_MASK`): False positive (hard-fail guard rejecting non-finite/non-positive HIP timing).
- **`perf_redflag_scan.py` (49 hits: 17 HIGH, 32 CHECK; 0 hits in `w2_bm64_lds_cut_vs_cand_c_v4b.patch`):**
  - `HIGH DEBUG_BUILD` (2 in `test_w2_bm64_v2.cpp`): False positive (compiler invocation comment header).
  - `HIGH BLOCKING_COPY` (12 in `w2_bm64_v2_bench.hip`): Justified (host setup, parity compare, and post-timing `d_err` readback; zero copies inside `timed_run`).
  - `HIGH HOST_SYNC` (3 in `w2_bm64_v2_bench.hip`): Justified (2 `hipStreamSynchronize` in parity phase + 1 `hipEventSynchronize` after `ev_end` in `timed_run`).
  - `CHECK ALLOC_IN_PATH` (4 in `w2_bm64_v2_bench.hip`): Justified (load/shape-setup `DevBuf`/`HostBuf` wrappers, zero allocations inside timed loop).
  - `CHECK FP64_IN_KERNEL` (3 in `w2_bm64_v2_bench.hip`): False positive (host-side `double` FLOP/MiB print math; 0 FP64 instructions in device ISA).
  - `CHECK LOGGING_IN_PATH` (14 in `w2_bm64_v2_bench.hip`, 4 in `test_w2_bm64_v2.cpp`): False positive (host JSON/stderr output outside timed loop and host test output).
  - `CHECK ATOMIC_OR_VOLATILE` (1 in `w2_bm64_v2_bench.hip`, 1 in `w2_bm64_v2_spec.hpp`): Justified (stock first-wins error `atomicCAS`, executed only on nonfinite/code-255 error path).
  - `CHECK BARRIER_ADDED` (5 in `w2_bm64_v2_spec.hpp`): False positive (CPU lifetime checker's `barrier()` method modeling the proved-necessary depth-3 schedule).

---

## Cleanup Verification

- Deleted `/tmp/rev-micro22-a` (verified `TMP_ABSENT_OK`).
- Re-verified target directory `SHA256SUMS` (`5/5 OK`, `START == END == PINNED`) and permissions (`0555`/`0444`).
- Verified git working tree has zero modifications to tracked files; only untracked `work/review-micro22-a/REPORT.md` was created.
