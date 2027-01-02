# LD-DEC22: 0-ULP Bit-Exact `index_tile<16, false, true, 1>` (`hm_index_iu8_with_maxima`)

## Scope and containment

- Deliverables only under untracked `work/index-tile16-v2/`.
[Local workflow details omitted.]
- No `hipcc`, `ssh`, `scp`, `cargo`, GPU, or `hw-runs/` access was used. All test commands ran with `taskset -c 5`.
- Reference sources (read-only):
  - `research128/cand-c-v4b-cross/src/kernels/hip/index.hip` (`md5 3fa938c64ad815220b92035e7c460372`)
  - `research128/spellbreak-c-v2-cross/src/kernels/hip/index.hip` (`md5 5e2a264885a7c9b3030eda8c9de4be5d`; identical to Track 1 through line 584)
  - `LN-AUD-A42` blueprint: `work/audit-a42-a/REPORT.md`

## What changed in `kernels/hip/index.hip`

`index_tile<Rows, Compact, Emit, MinWaves>` keeps the same template signature and the same
launch sites. The legacy body was moved unchanged into
`__device__ __forceinline__ index_tile_legacy<Rows, Compact, Emit>`, and the kernel dispatches:

```cpp
if constexpr (Rows == 16 && !Compact)
    index_tile16_v2<Emit>(p, targets, err);
else
    index_tile_legacy<Rows, Compact, Emit>(p, targets, err);
```

`Rows = 4`, `Rows = 8`, `Compact = true`, and `Rows = 16` compact paths still use the legacy
shared-key LDS body. `Rows = 16, Compact = false, Emit = true/false` use `index_tile16_v2`.

### 1. Resident key fragments and key scales in VGPRs

- Consumer thread `t` only uses column `col = (t / 64) * 16 + t % 16`.
- On the key refresh path (`src != cached || count > cached_len`, plus the prologue for the
  first active row), `index_tile16_v2` loads `key_reg[0..7] = key[0..7][col]` and
  `ks_reg[0..3] = ks[0..3][col]` from the shared staging arrays once, then keeps them in VGPRs
  across all active rows of the 16-row tile.
- In dense single-sequence prefill `src = p.keys + start * 68` and `count = min(64, n - start)`
  are identical for every active row, so the refresh executes only in the prologue. This removes
  the legacy `16 x (8 ds_load_b128 + 4 ds_load_b32)` = `128 ds_load_b128 + 64 ds_load_b32` LDS
  reloads per CTA.
- The staged `key[8][64]` and `ks[4][64]` LDS arrays are retained because the loader mapping
  (`k = t / 4, b = t % 4`) differs from the WMMA consumer mapping.
- When a later active row changes key source (paged row maps differ), the rewrite happens only
  after the row barrier, then a second `sync_lds()` protects the new `key_reg`/`ks_reg` load.
  No speculative page reads are issued.

### 2. Software-pipelined query prefetch with zero speculative OOB reads

- Before the 8 WMMAs for row `r`, each thread issues raw global loads for the next active row
  `r_next` into VGPRs: four `uint16_t` query loads (`8` packed bytes), one `uint8_t` query scale
  for `j < 4`, and one `float` weight for `j == 0`.
- The prefetch is strictly guarded by `r_next < rows`, where `r_next` is the next index with
  `base[r_next] != nullptr`. Null rows are skipped by the scan and by the active loop, so no
  query or key pointer is read for an inactive row or past `rows`/`p.m`.
- No raw prefetch load is consumed before the current row's 8 WMMAs. After the WMMAs and the
  FP32 accumulation, the raw words are expanded with `index_bytes` into `query[slot ^ 1]`, the
  folded scale goes to `qs[slot ^ 1]`, and the weight goes to `weights[slot ^ 1]`. A single
  `sync_lds()` then publishes both the next query slot and the current row's partial handoff.
- Dense flat-key rows execute exactly one `sync_lds()` per active row. Key-source changes add
  one barrier before reloading `key_reg`/`ks_reg`. Legacy emitted three serialized
  `s_waitcnt vmcnt(0)` waits per row for query data, query scales, and weights; v2 issues the
  same loads as one batch overlapped with the WMMA block and unpacks them after the WMMAs.

### 3. `partial[2][16][64]` (8,192 B) -> `partial[2][64]` (512 B), fused emission

- `partial` is now `float partial[2][64]`, double-buffered by the query `slot`.
- In each active row iteration:
  - `group == 1 && !half` lanes keep the group-1 total (after `exchange<16>`) in a VGPR across
    the barrier.
  - `group == 0 && !half` lanes store the group-0 total (after `exchange<16>`) to
    `partial[slot][col]` before the barrier.
  - After the barrier, `group == 1 && !half` computes `out = total_g1 + partial[slot][col]`.
    This preserves the legacy operand order `partial[1] + partial[0]` bit for bit, including
    NaN propagation and signed zeros.
  - The same lanes run the `isfinite(out)` reject, store the logit, compute the 8-lane block
    maximum with `exchange<4>`, `exchange<2>`, `exchange<1>`, and store
    `emitted_key(high, pos / 8, len)` with `len = min(p.lengths[first + r], p.n)`.
- The double-buffer by `slot` removes the race between row `r` reading `partial[slot]` and row
  `r + 1` writing `partial[slot ^ 1]`. The next row's barrier guarantees row `r`'s read completes
  before row `r + 2` reuses `slot`.
- Inactive rows (`base[r] == nullptr`) are emitted in a small pre-pass by the same 64 emitter
  lanes: `-INFINITY` logits for `pos < width` and `emitted_key(0, pos / 8, len)` at block starts.
  An exchange of eight zero keys is zero, so this matches the legacy epilogue exactly, including
  the pinned last block `UINT32_MAX` case on a failed `locate()`.
- `Emit = false` (`hm_index_iu8` for `m >= 16`) uses the same fused logit path with the maxima
  branch compiled out.

### 4. 0-ULP exact `0.25f` fold and uniform `qs`/`weights` layout

- Query scales are stored as `qs[slot][b][group][half][i] = scale(q[64 + b]) * 0.25f` at load
  time (prologue and prefetch unpack). The accumulation becomes
  `sum[i] += float(d[i]) * qs_i * ks` with one fewer multiply per element (32 fewer `v_mul_f32`
  per row, 512 fewer per CTA).
- `qs` layout: `float qs[2][4][2][2][8]`, indexed `[slot][b][group][half][i]`.
- `weights` layout: `float weights[2][2][2][8]`, indexed `[slot][group][half][i]`.
- Both arrays are `__align__(16)`. Each half-wave loads its eight scales/weights with two
  `load<float4>` (`ds_load_b128`) per group instead of scalar `ds_load_2addr_b32` chains. The
  `qlo`/`qhi` and `wlo`/`whi` loads are sequenced to bound live VGPRs while keeping the exact
  `i = 0..7` accumulation order.
- Index mapping verified by `index_tile16_v2_spec.hpp::verify_layout()`:
  `head = group * 16 + 2 * i + half`; loader thread `h = t % 32` maps
  `group = h / 16, half = h % 2, i = (h % 16) / 2`. WMMA accumulator coverage
  `(head, col)` is a bijection over 32 heads x 64 columns; partial writer and emitter cover all
  64 columns once; emitter lanes 0..15 of odd waves split into aligned 8-lane blocks closed under
  XOR 1, 2, 4.

## Shared memory and register budget

### LDS (exact)

| Array | Bytes |
|---|---:|
| `base[16]` | 128 |
| `lengths[16]` | 64 |
| `key[8][64]` | 8,192 |
| `query[2][8][32]` | 8,192 |
| `ks[4][64]` | 1,024 |
| `qs[2][4][2][2][8]` | 1,024 |
| `weights[2][2][2][8]` | 256 |
| `partial[2][64]` | 512 |
| **Total** | **19,392** |

Rounded to the 512 B allocation granularity: 19,456 B. This is below the 21,504 B gate and
drops the LDS-bound occupancy limit from 4 CTAs/WGP (8 waves/SIMD) to 6 CTAs/WGP (12 waves/SIMD)
when VGPRs stay <= 144, or 5 CTAs/WGP (10 waves/SIMD) up to 168 VGPRs.

### VGPR estimate (compile-time audit required on target host)

- Legacy compiled baseline: 111 VGPR / 40 SGPR / 27,072 B LDS / 8 `v_wmma_i32_16x16x16_iu8`.
- Added live state: `key_reg[8]` = 32 VGPR, `ks_reg[4]` = 4 VGPR, raw prefetch
  (`qr0..qr3`, `qs_raw`, `w_raw`) = 6 VGPR across the WMMA block, sequential `float4` scale and
  weight temporaries = 4 VGPR peak, `total` = 1 VGPR across the barrier.
- Removed per-row LDS key fragments (`key[f][col]`) temporary loads and scalar qs/weights loads.
- Expected compiled count: roughly 136 to 156 VGPR, zero spills, 0 scratch, 8 static WMMAs,
  wave32, 0 FP64. This is not measured here (containment forbids `hipcc`); the lead orchestrator
  must run `audit_isa.py` and verify `VGPR <= 144` (6 CTAs/WGP) or `<= 168` (5 CTAs/WGP),
  `vgpr_spill_count == 0`, `private_segment_fixed_size == 0`, and `fp32_denorm == 3`.

## 0-ULP parity proof

1. **Fold exactness.** `scale(s)` is `2^(-127)` for `s = 0` (subnormal), `2^(s-127)` for
   `1 <= s <= 254`, and canonical qNaN `0x7fc00000` for `s = 255`. Multiplying by `0.25f` is an
   exact exponent decrement with representable subnormal results for `s = 0, 1, 2` under
   `fp32_denorm = 3`. The WMMA accumulator `d` is an exact integer in `[-516128, 516128]`, so
   `float(d)` is exact and `float(d) * (scale * 0.25f)` has the same exact real value and single
   rounding as `(float(d) * 0.25f) * scale`. The subsequent `* ks` and `+ sum` use identical
   operands and contraction shape, so FMA or non-FMA compilation is bit-identical.
   - Exhaustive CPU check: `256` UE8M0 codes x `1,048,577` integer dots in `[-524288, 524288]`
     = `268,435,712` comparisons, zero bit mismatches in both GCC and Clang builds.
   - Forbidden fold into `ks`: `d = 2, qs = scale(254) = 2^127, ks = scale(10) = 2^-117`.
     Legacy and v2 folded-qs give `512.0f` (`0x44000000`); `(d * qs) * (ks * 0.25f)` overflows
     to `+Inf` (`0x7f800000`).
   - Forbidden pre-multiply `qs * ks`: `d = 0, qs = ks = scale(254)` gives `0.0f` in legacy;
     `qs * ks` overflows to `+Inf`, then `0 * Inf` produces NaN. Both counterexamples are
     asserted in `test_index_tile16_v2.cpp`.
2. **Key/query values and WMMA order.** Key rows, zero-fill for `k >= count`, `index_bytes`
   fragment expansion, `query`/`qs`/`weights` source offsets, 8 static
   `v_wmma_i32_16x16x16_iu8_w32` calls, `d` accumulation over `2` fragments per group, and
   `b = 0..3` sum order are unchanged. Only the precomputed exact `qs * 0.25f` factor differs.
3. **Partial handoff order.** Legacy writes `partial[0][r][col]` from group 0 and
   `partial[1][r][col]` from group 1 after `exchange<16>`, then computes
   `partial[1] + partial[0]`. v2 writes group 0 to `partial[slot][col]`, keeps group 1 in a
   register, and computes `total_g1 + partial[slot][col]` with the same operand order.
4. **Emission and ties.** `score_key`, the `max(high, exchange<4/2/1>(high))` chain, the
   `!(pos % 8)` block-start predicate, `emitted_key(high, pos / 8, min(p.lengths, p.n))`, and
   the `UINT32_MAX` pinned newest block rule are identical. Inactive rows emit `-INFINITY` and
   `emitted_key(0, ...)`, matching the legacy epilogue. Tied scores map to the same maximum key
   and therefore the same `emitted_key` value; the tie test covers identical-key rows and direct
   `score_key`/`emitted_key` checks.
5. **Errors and bounds.** `reject(err, HM_INVALID_ARGUMENT)` on `len > n` at block 0 and on
   `locate()` failure, `reject(err)` on any nonfinite per-lane sum with `col < lengths[r]`, and
   `reject(err)` on nonfinite final total with `pos < width && col < lengths[r]` are preserved.
   Bounds-checked CPU reads (`Checked` in `index_tile16_v2_spec.hpp`) verify no out-of-bounds
   query, key, weight, length, or page-table access, including the `L = 409647` partial tail
   where only `47` keys and `6` maxima blocks are loaded/written.

## Verification run on CPU 5

### GCC

Command:
```
taskset -c 5 g++ -std=c++20 -O2 -Wall -Wextra -Werror test_index_tile16_v2.cpp -o /tmp/idx16-test-gcc
taskset -c 5 /tmp/idx16-test-gcc
```
Result: `SUMMARY checks=67 failures=0 verdict=PASS` (exit 0). Key lines:
```
FOLD scale_codes=256 d_range=[-524288,524288] checked=268435712 ok=1
ADVERSARIAL d=2 legacy=0x44000000 folded=0x44000000 into_ks=0x7f800000 pre_zero=0xffc00000
LAYOUT checks=14688 ok=1
SMALL_VALID values_fused=2516 values_nonfused=2516 values_m11=1606
RAGGED values=4640 err=0
TAIL n=409647 bx=6400 valid_cols=47 err=0 ok=1
PAGES src=0..3 values=1216 ok=1; locate_fail err=1
TIES values=2368
EMIT_FALSE values=1072
```

### Clang ASan + UBSan

Command:
```
taskset -c 5 clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  test_index_tile16_v2.cpp -o /tmp/idx16-test-clang
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
taskset -c 5 /tmp/idx16-test-clang
```
Result: `SUMMARY checks=67 failures=0 verdict=PASS` (exit 0), no ASan/UBSan/leak findings. The
only expected compiler difference in printed output is the sign bit of the deliberately
forbidden NaN case (`pre_zero=0x7fc00000` under Clang vs `0xffc00000` under GCC); both are
asserted as NaN.

### Patch application check

`index_tile16_v2_vs_cand_c_v4b.patch` was generated against
`cand-c-v4b-cross/src/kernels/hip/index.hip` with two hunks in the kernel region (old-file
context spans lines 91 to 236, well inside the lines 1-584 identical in both tracks). Verified
against fresh copies in `/tmp/idx16-*`:

```
(cd /tmp/idx16-cand-c-v4b && git apply --check -C3 --whitespace=error .../index_tile16_v2_vs_cand_c_v4b.patch)
CAND_C_V4B_APPLY_CHECK_PASS
(cd /tmp/idx16-spellbreak-c-v2 && git apply --check -C3 --whitespace=error .../index_tile16_v2_vs_cand_c_v4b.patch)
SPELLBREAK_C_V2_APPLY_CHECK_PASS
```
Applying to `cand-c-v4b` reproduces the patched reference copy byte for byte. Applying to
`spellbreak-c-v2` leaves only the pre-existing `query_tile`/`hm_index_iu8` wrapper differences
in the `@@ -797,19 +797,17 @@` hunk.

### Bench and kernel syntax checks

- `index_tile16_v2_bench.hip`: embedded Arm A kernel body is byte-identical to the legacy
  `index_tile` body (except its loop variable shadowing, restored verbatim); embedded Arm B
  body matches the patched `index_tile16_v2` helper line for line. Since `hipcc` is forbidden
  here, the file was syntax/type-checked on the host with `clang++ -std=c++20 -fsyntax-only`
  against a minimal mock `hip/hip_runtime.h` (kernel launch syntax stripped only in the
  temporary check copy), instantiating both `<16, false, true, 1>` kernels and all host paths.
  Result: exit 0. Real `hipcc --offload-arch=gfx1151` compile and ISA audit remain for the
  lead orchestrator.
- Patched `index.hip` region was also instantiated under the same mock check for
  `<16,false,true,1>`, `<16,false,false,1>`, `<4,false,true,1>`, `<8,false,true,10>`, and
  `<16,true,false,1>`; exit 0.

## Standalone `gfx1151` bench design

`index_tile16_v2_bench.hip` is self-contained and compares Arm A (verbatim legacy
`index_tile<16,false,true,1>`) against Arm B (optimized `index_tile_v2<16,false,true,1>`):

- Defaults: `--m 16,32,64`, `--n 65536,131072,262144,409600,409647`, `--reps 10`,
  `--warmup 2`, `--flush-mb 64` (flush kernel streams 64 MiB before every timed launch).
- Every parity launch poisons logits and maxima with `0xA5` and zeros the error word before
  launching Arm A and again before launching Arm B; outputs are compared as raw 32-bit words in
  16-row slices, including edge cases first, then all 15 sweep shapes, before any timing.
- Edge suite: scale codes 0/1/2/127, partial tail n=67 and n=131, adversarial
  `d=2, qs=scale(254), ks=scale(10)`, `qs=ks=scale(254)` sum overflow, reachable q/key scale
  255 NaN, unreachable scale 255 beyond length, +/-Inf/NaN weights, `L=409647` partial tail,
  ragged lengths with null rows (n=1025), all-null rows, `len > n` invalid argument, paged
  `locate()` failure with pinned last block, all four page sources, identical-key ties, and
  partial row tiles `m=11` and `m=17`.
- Host validators independently recompute `emitted_key(high, block, min(len, n))` from the
  returned logits and check that positions `>= len` are `-INFINITY` and valid logits are finite.
- `MemTracker` enforces strict `< 240 MiB` on every device and host allocation and also runs a
  pre-allocation formula check per shape. Worst-case tracked peak (M=64, N=409647,
  flush=64 MiB): timing phase `213,090,952 B` = `203.22 MiB`; parity phase
  `176,525,780 B` = `168.35 MiB`. Both are below `240 MiB`.
- Output tokens: per-case `PARITY ... ok`, per-shape `PARITY shape M=.. N=.. ok`, per-shape
  `RESULT ... A_ms=.. B_ms=.. speedup=.. A_TOP_s=.. B_TOP_s=.. correct=1`, final
  `SIZE_BUDGET peak_mib=.. limit_mib=240.000 PASS`, and
  `BENCH_SUMMARY shapes=15 parity=PASS budget=PASS min_speedup=.. geomean_speedup=.. verdict=PASS/FAIL`.
  `verdict=PASS` requires zero parity failures, strict size budget, and `min_speedup >= 1.0`
  on every shape.

## Expected `gfx1151` result (not measured here)

From `LN-AUD-A42` silicon anchors and the removed stalls/LDS traffic (no GPU run was permitted
[Local workflow details omitted.]

- Baseline `16 x 262144` = `2.063 ms`, `16.66 TOP/s` (28.0% of `59.392 TOP/s` peak), `4 CTAs/WGP`.
- Expected optimized range: `32-40 TOP/s` (54% to 67% of peak), roughly `1.9x` to `2.4x`
  speedup. On 400K cold prefill, dense index scoring should drop from `34.6-35.7 s` to about
  `16-21 s` (DRAM floor `2.67 s`).
- Acceptance gates left for the lead orchestrator on the build/device host:
  1. `hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG index_tile16_v2_bench.hip -o index_tile16_v2_bench`
  2. Apply `index_tile16_v2_vs_cand_c_v4b.patch` to the target tree and build with the normal
     cross-compile command.
  3. `python3 kernels/tests/audit_isa.py gfx1151 <built lib> <built bench>` and confirm wave32,
     0 spills, 0 private scratch, 0 FP64, `fp32_denorm == 3`, LDS ~19,392 B, VGPR <= 144
     (preferred, 6 CTAs/WGP) or <= 168 (5 CTAs/WGP).
  4. Run `index_tile16_v2_bench` with defaults, confirm all `PARITY` lines, `SIZE_BUDGET PASS`,
     `BENCH_SUMMARY verdict=PASS`, and record `RESULT` medians/min/max and TOP/s.
  5. Re-run existing kernel CTests and `halomesh_kernel_bench --v16b-check` for `Rows=1,4,8`,
     compact tiles, and `hm_index_iu8_with_maxima` integration.

## File hashes (SHA-256)

- `index_tile16_v2_vs_cand_c_v4b.patch`: `0f31eb85550c0c9ae8b3eeb08ddd06aa4cfcc3430639b030af3cfbf292a23c90`
- `index_tile16_v2_spec.hpp`: `711b41d254b4f8fd5d731251e73e14134256e03fac0d240890adacb351501cb7`
- `test_index_tile16_v2.cpp`: `cc5780c93035f939c040a4247049691de3aa30231f739e990ee33a4ad59bb343`
- `index_tile16_v2_bench.hip`: `df7e58cb54ebb3c3f2d7b93d3e0ef67ef1a4e127b3470e1e71e67d7b208702cd`
