# LN-REV-MICRO22B: Stage 4 Delta Re-Review (Reviewer A, an independent reviewer)

- **Target:** `w2_bm64_v2b` (`LD-DEC31`), locked at `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/w2_bm64_v2b/`
- **Verdict:** **APPROVE**
- **Approved CLI command:** `./w2_bm64_v2_bench --reps 10 --warmup 2 --flush-mb 64`
- **Containment:** All shell commands pinned with `taskset -c 1`; zero edits to tracked repo files, global configs/skills, or `/workspace/HaloMesh-DSpine-study-20261228/`; no `hipcc`, `ssh`, `scp`, `cargo`, GPU execution, or `hw-runs/` access; `/tmp/rev-micro22b-a` removed (`TMP_ABSENT_OK`).

## What this change does

`w2_bm64_v2b` removes a single buggy line (`if (row < tile.rows) src = p.jobs[src] / 6;`) from `grouped_w2_cut` in `w2_bm64_lds_cut_vs_cand_c_v4b.patch` and adds a focused regression test (`test_routed_src_lookup_regression`) in `test_w2_bm64_v2.cpp`. Routed W2 reads intermediate activations (`s.mid`, `s.mid_scale`) that W13 already wrote in CSR tile order (`tile.begin + row`), not token order, so remapping `src` through `p.jobs[src] / 6` read the wrong activation rows on multi-expert routed workloads. Removing that line brings `grouped_w2_cut` back into exact line-for-line parity with stock routed W2 (`grouped_tile<false, false, 64, Panel::padded>` at `linear.hip:1582`) and `w2_bm64_v2_bench.hip:275`, while leaving the benchmark binary, HIP benchmark source, and spec header byte-identical to `w2_bm64_v2`.

## Changes and why

| File | Delta vs `w2_bm64_v2` | Why |
|---|---|---|
| `w2_bm64_lds_cut_vs_cand_c_v4b.patch` | Deletes `if (row < tile.rows) src = p.jobs[src] / 6;` (updates hunk line counts `+149 -> +148`, `+1943 -> +1942`) | Fixes wrong CSR-row lookup in `grouped_w2_cut`; restores direct `src = tile.begin + row` matching stock routed W2 and `w2_bm64_v2_bench.hip:275` |
| `test_w2_bm64_v2.cpp` | Adds `test_routed_src_lookup_regression` (`+8` checks) covering the M=64, E=6 counterexample (`tile 1`, `begin=64`, `rows=64`, `jobs[64*e+t] = 6*t+e`) | Locks in `0/4096` mismatches for direct `src = tile.begin + row` and proves the buggy `p.jobs[src] / 6` remap triggers `4087/4096` mismatches (`64/64` wrong source rows) |
| `w2_bm64_v2_bench` | Byte-identical (`cmp -s` PASS) | Benchmark kernel never had the bug (`src = tile.begin + row` at line 275) |
| `w2_bm64_v2_bench.hip` | Byte-identical (`cmp -s` PASS) | Unchanged |
| `w2_bm64_v2_spec.hpp` | Byte-identical (`cmp -s` PASS) | Host oracle already used `size_t src = tile.begin + row;` at line 640 |

## Verdict

**APPROVE.** The sole blocking defect from `w2_bm64_v2` is cleanly removed with zero unintended patch drift, both Raw FP4 and U2 paths remain sound, all 6 standalone and stacked patch applications pass strict `-C3 --whitespace=error` checks with order-invariant outputs, and all 9 GCC/Clang ASan+UBSan builds pass with zero failures.

- **Blocking:** None.
- **Should fix:** None.
- **Nits:** None.

## Verification Evidence

### 1. Integrity (`START == END == PINNED`) and Permissions

`sha256sum -c SHA256SUMS` passed `5/5 OK` at both start and end of review, matching all pinned digests and modes (`0555` executable binary, `0444` read-only artifacts):

| File | Mode | Bytes | SHA-256 (Pinned == Start == End) | `cmp -s` vs `w2_bm64_v2` |
|---|---:|---:|---|---|
| `w2_bm64_v2_bench` | `0555` | 96,544 | `2f792ef3b6251a8c07072ac6a5c199004082401d515705035058997d4adc75f2` | Identical |
| `w2_bm64_lds_cut_vs_cand_c_v4b.patch` | `0444` | 7,161 | `7619dfbc9f1ef3066c3a42a317d877b8f52aa0f1fc0f9bc22c707af19e900180` | 1 line deleted |
| `w2_bm64_v2_spec.hpp` | `0444` | 47,443 | `f7174a5d48d6e5703721aadfd7c1cb8f6e0ca1df66ee069767a2b0403af81fd4` | Identical |
| `w2_bm64_v2_bench.hip` | `0444` | 45,275 | `ca3b2e746645b8a8e5cc6b3bd39ba469debf0c18634bca41dfd2fc8d39281d11` | Identical |
| `test_w2_bm64_v2.cpp` | `0444` | 34,848 | `d7a2564aa7f2c55019082624b4db68d006ef482625fec59b5079baeb40cd3b64` | `+test_routed_src_lookup_regression` |

### 2. Patch Delta, Raw FP4 and U2 Audit

- `diff -u` of `w2_bm64_lds_cut_vs_cand_c_v4b.patch` between `w2_bm64_v2` and `w2_bm64_v2b` confirmed only `-+    if (row < tile.rows) src = p.jobs[src] / 6;` was removed.
- In all 6 patched trees, the extracted `grouped_w2_cut` body is identical (4,652 B, SHA-256 `35a0ebb32b3304fd731727ba1d02103c2517d54174f5dd388fbba6fffc93a5f3`), with `0` occurrences of `p.jobs[src]` or `/ 6`. The only remaining `src` lines are `size_t src = tile.begin + row;` and `size_t i = src * blocks + z + b;`, and the only `p.jobs` use is the stock output scatter `size_t row_base = size_t(p.jobs[pos]) * p.k + col + lane;`.
- Cross-checked against upstream `linear.hip:1550-1895` and `halomesh_kernels.h`:
  - **Raw FP4 (`hm_moe_grouped` -> `hm_expert`):** `w.w2` is `hm_weights` (`const uint8_t *scales`, no `.codes`). `fetch_weight<false, 4>` reads `w.w2.scales[c * blocks + b]` (or `{}` out of bounds); `if constexpr (requires { w.w2.scales.codes; })` evaluates false and skips `unpack_scale2`; `code == 255` reject, `scale(v.code)`, and `decode_weight<false, true>` match stock `stage_weight<false, true>`.
  - **U2 (`U2<hm_moe_grouped>` -> `hm_expert_u2`):** `w.w2` is `hm_weights_u2` (`hm_scales2 scales`, has `.codes`). `fetch_weight<false, 4>` reads `w.w2.scales.codes[i / 16]`; `if constexpr (requires { w.w2.scales.codes; })` evaluates true and calls `unpack_scale2(w.w2.scales, i, v.code)` under the same `start + wc < n && b < blocks` guard as stock `linear.hip:1641-1642`.
  - **Dispatch and barriers:** `grouped_project` routes `!First && !Shared && Rows == 64 && Layout == Panel::padded` with `if (blockIdx.y < count)` to `grouped_w2_cut`. Early wave exit (`if (base >= tile.rows || col >= n) continue;`) sits after `sync_lds()` and `fetch(z + depth)`, preserving convergent barrier execution across all 256 threads.
- `linear.hip` lines 1 through 1975 are byte-identical between Track 1 (`cand-c-v4b-cross/src`) and Track 2 (`spellbreak-c-v2-cross/src`).

### 3. Standalone and Stacked `git apply` Checks

Tested on scratch copies under `/tmp/rev-micro22b-a` using `git apply --check -C3 --whitespace=error` and full application with `w13_bm64_v2b/w13_bm64_lds_reuse_vs_cand_c_v4b.patch` (verified identical to `w13_bm64_v2`):

| Track | Order | `--check -C3 --whitespace=error` | Applied `linear.hip` SHA-256 |
|---|---|---|---|
| Track 1 (`cand-c-v4b-cross/src`) | W2 standalone | PASS | clean |
| Track 2 (`spellbreak-c-v2-cross/src`) | W2 standalone | PASS | clean |
| Track 1 (`cand-c-v4b-cross/src`) | W13 -> W2 | PASS | `1081be4899d07a6b3436facb92b5a9cf14a0717733a431753a22b302be57fe4f` |
| Track 1 (`cand-c-v4b-cross/src`) | W2 -> W13 | PASS | `1081be4899d07a6b3436facb92b5a9cf14a0717733a431753a22b302be57fe4f` (order-invariant) |
| Track 2 (`spellbreak-c-v2-cross/src`) | W13 -> W2 | PASS | `2f63d441ca08fdd4e4100110da439235d0ada9aca7e0b7a841d91b07ef2d43f9` |
| Track 2 (`spellbreak-c-v2-cross/src`) | W2 -> W13 | PASS | `2f63d441ca08fdd4e4100110da439235d0ada9aca7e0b7a841d91b07ef2d43f9` (order-invariant) |

### 4. Host Test Matrix (9 Builds) + Red-to-Green Proof

Compilers: `g++ (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3)`, `clang version 23.1.8 (Fedora 23.1.8-2.fc45)`.
Sanitizer env: `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`.
Flags: `-std=c++20 -Wall -Wextra -Werror` (Clang adds `-g -fsanitize=address,undefined -fno-omit-frame-pointer`).

| Build | Checks | Failures | Warnings / ASan / UBSan | `routed_src_lookup_regression` |
|---|---:|---:|---|---|
| GCC `-O2` standalone | 34,880 | 0 | 0 | PASS (`0/4096` direct, `4087/4096` buggy remap) |
| Clang `-O1` ASan+UBSan standalone | 34,880 | 0 | 0 | PASS |
| Clang `-O2` ASan+UBSan standalone | 34,880 | 0 | 0 | PASS |
| GCC `-O2` Track 1 upstream | 120,552 | 0 | 0 | PASS |
| Clang `-O1` ASan+UBSan Track 1 upstream | 120,552 | 0 | 0 | PASS |
| Clang `-O2` ASan+UBSan Track 1 upstream | 120,552 | 0 | 0 | PASS |
| GCC `-O2` Track 2 upstream | 120,552 | 0 | 0 | PASS |
| Clang `-O1` ASan+UBSan Track 2 upstream | 120,552 | 0 | 0 | PASS |
| Clang `-O2` ASan+UBSan Track 2 upstream | 120,552 | 0 | 0 | PASS |

- **Independent red-to-green check:** Re-injecting `if constexpr (Cut) { if (row < rows) src = p.jobs[src] / 6; }` into a scratch copy of `w2_bm64_v2_spec.hpp` failed GCC `-O2` immediately with exit code 1 (`89` failures out of `34,880` checks, including `routed_src_lookup_regression` at lines 513 and 531).

### 5. Slowdown Scan, Binary Audit, and Scope Note

- **Slowdown scan:** `python3 /home/user/.independent reviewer/config/skills/performance/scripts/perf_redflag_scan.py` on the applied `kernels/hip/linear.hip` diff reported `No red flags found.`
- **CLI and binary check:** `w2_bm64_v2_bench.hip:896-925` accepts `--reps 10 --warmup 2 --flush-mb 64` (default `arena_experts=20`), enforces the 240 MiB pre-check, checks `gfx1151`, static LDS (`35,072 B` stock vs `26,112 B` cut), and zero spills, then runs 0-ULP parity (`0xA5` vs `0x5A` poison) before AB/BA interleaved timing. Existing `audit.log` on the byte-identical binary reports `w2_kernel<true>`: 133 VGPRs, 38 SGPRs, 26,112 B LDS (5 CTAs/WGP, 10 waves/SIMD), 24 WMMAs, 0 spills, 0 scratch, 0 FP64.
- **Not run (per containment):** No `hipcc` compilation and no GPU hardware execution were performed in this review; live GPU speed and parity numbers come from running the approved CLI command on target `gfx1151` hardware.

### 6. Cleanup

- Deleted `/tmp/rev-micro22b-a` and verified absence (`TMP_ABSENT_OK`).
- Verified zero tracked files modified in the workspace; only untracked `work/review-micro22b-a/REPORT.md` was written.
