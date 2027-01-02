# LDU-REV-MICRO18B: Stage 4 Re-Review (Reviewer B), `track4_obl_gpu_bench_v2`

Verdict: **APPROVE**

## 1. Pinned artifacts, START == END == PINNED

Dir `.../round-aa-cross/track4_obl_gpu_bench_v2` (`0555`). At start and end:

| File | Mode | SHA-256 | Match |
|---|---|---|---|
| `track4_obl_gpu_bench` | 0555 | `e0648d9c040ac0c1536d2fe2eb4a5fc7bbf7330405a4fbbd2ec27b33b6fc8e78` | yes |
| `obl_tp2_page_router.hpp` | 0444 | `6570d56b5559a2ddc7acc6edca7f860b7669c84a8aa873f7a040e769accd0720` | yes |
| `obl_tp2_verifier.hpp` | 0444 | `1f852220fd5f8ba9d5d6c785f908dfc3d76c79f61e3b59c0708e5570d9e01fad` | yes |
| `track4_obl_gpu_spec.hpp` | 0444 | `0ece6e3b5ae4083bb426bf1379b8c81d24b5835e02cca66d3c7d3c131040b16c` | yes |
| `track4_obl_gpu_gfx1151.hip` | 0444 | `8beee336da4e320dccc0ae4f812cbc17e786c5ae8eabe8722eae285dc48c5511` | yes |
| `track4_obl_gpu_bench.hip` | 0444 | `a5c345aaa1a26f8c0dce89505e83830b1c73855e855ee486f7ccf51432caad6b` | yes |
| `test_track4_obl_gpu.cpp` | 0444 | `44cb4e76e0a1182106e1f18b8e9527e3bd49f7c6c4d4dba234727ac0c535eec9` | yes |

- `sha256sum -c SHA256SUMS`: 7/7 OK. Modes confirmed `0555`/`0444` (extracted `.0.hipv4...` / `.0.host...` are 0644 build byproducts, not in SHA256SUMS).
- `cmp -s` v1 vs v2 `obl_tp2_page_router.hpp`: byte-identical.
- Only the expected 5 sources plus binary differ from v1.

## 2. ISA / `.kd` audit (`/tmp` copy)

`audit_isa.py -v gfx1151`: exit 0, 7 kernels / 1 image, wave32, zero spills/scratch/FP64.

| Kernel | VGPR/SGPR | LDS B | wave | private | spills | dyn stack |
|---|---|---:|---:|---:|---:|---|
| `g_contig_block_max_kernel` | 7/18 | 0 | 32 | 0 | 0 | false |
| `g_paged_block_max_kernel` | 5/21 | 0 | 32 | 0 | 0 | false |
| `sharded_softmax_fp32_kernel` | 26/24 | 72 | 32 | 0 | 0 | false |
| `sharded_softmax_bf16_kernel` | 26/24 | 72 | 32 | 0 | 0 | false |
| `sharded_softmax_reduce3_kernel` | 29/48 | 896 | 32 | 0 | 0 | false |
| `verify_soa_proposal_f64bits_kernel` | 19/18 | 0 | 32 | 0 | 0 | false |
| `bench_flush_kernel` | 7/14 | 1024 | 32 | 0 | 0 | false |

Disassembly (`llvm-objdump --offloading -d`, extracted device ELF + `llvm-readelf -n`):
- Pass 2 is unfused: FP32 `v_mul_f32` 0x4A7C then `v_sub_f32` 0x4A88; BF16 `v_mul_f32` 0x56C4 then `v_sub_f32` 0x56CC (max element gives exact 0.0f). Pass 1 scaled value also plain `v_mul_f32`.
- Precise fused-op count in the two partial kernels: 0 `v_fmac_f32`; each has 1 `v_fma_f32` + 1 `v_dual_fmac_f32`, both inside the inlined `expf` range reduction (FP32 0x4AA0/0x4AB0; BF16 0x56E4/0x56F8). Neither consumes `x*inv_t - cta_max`; that pair is separated. So the contraction bug is gone; literal "zero v_fma instruction in whole kernel" is not true only because of `expf` internals.
- `reduce3` entry guard compiled at 0x5E20..0x5EB4 (checks `num_streams` in 1..16 and `k_draft` in 1..4; invalid branch calls CAS `reject_err(err, 1)`).
- `reduce3` has 13 `v_fma`/5 `v_fmac` (expf/merge math), 0 FP64; `verify_soa` integer-only (0 FP64 ops). Whole image `f64`/scratch hits: 0 (note `verify_soa` symbol name only).

## 3. v1 -> v2 source diff audit (5 files)

| Delta | Audit result |
|---|---|
| `merge_err_status` (spec + gfx + oracles + `merged_err_b`) | Shared `T4_HD` rank helper `Invalid > Protocol > NonFinite > Ok`. `reject_err` CAS loop terminates correctly on equal/higher rank, races re-check. Oracle `sum.status` and `global_err` all merged. Tested: 6 mixed 2-step orders + 2 paged orders + 10 direct merge checks pass. |
| `reduce3` bounds guard + `softmax_target_oov` | Guard before `s >= num_streams`; closes ns=0 (previously silent Ok via early thread return) and k_draft=5 overflow. Compiled check confirmed in ISA. Host-stub runtime: `(0,1),(17,1),(1,0),(1,5),(1,1,nch=0)` all `err=1`, zero ASan/UBSan. OOV test uses `tids[1]=kVocabTotal` + matching `ids[1]`, oracles and error-stream status check agree. |
| Explicit `hipStreamSynchronize` before `d_shard` free | Present in both BF16 and FP32 branches, after oracle loop, inside `d_shard` scope. Sync error increments parity failures and fails case. No new sync in timed loops (event sync preexisting). |
| Pre-alloc `MemTracker` / `MemReservation` | `build_tracked_paged_pool` reserves exact `paged_pool_host_bytes` before `build_paged_pool_from_contig`; unit test `paged_pool_host_bytes(16,409647)==actual` passes. `g_bal8_shuf`, `g_edge_len`, `g_nan_*`, `g_bad_*`, softmax `full`/sharp/OOV use `HostBuf`. `g_bad_*` mutates/restores one field (`check_g_parity_case` only reads `paged`) safe. RAII dtor order frees `paged` before tracker `sub`; no stale `host_paged_bytes`; early returns safe. |
| `RESULT softmax` min/max spread | 6 fields appended, printf args match (GCC/Clang `-Werror` format check clean); `min_f32`/`max_f32` empty-safe. |
| `FixedTokenBuffer` move ctor/assign | Moves storage and zeros other `cap_`/`len_`; self-move guarded. Moved-from tests (size/cap/remaining/copy/begin==end/self-move) pass GCC and Clang ASan+UBSan. |
| `kMaxVocab = 1<<26` cap | Checked as `v_total > kMaxVocab`; with `v_local <= v_total`, loop index `i += 256` cannot wrap 32-bit. Boundary tests `kMaxVocab` Ok, `+1`/`UINT32_MAX` Invalid pass. |

## 4. Host verification and hygiene

- GCC 16.2.1 `-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` (`ulimit -v 4194304`): build exit 0, run exit 0, `ALL track4-obl-gpu host tests PASSED (7142351 checks)`, `max |p_f32-p_f64|=4.046e-07`, phase2 160.01 MiB (limit 240).
- Clang 23.1.8 ASan+UBSan `-O1 -g ... -fsanitize=address,undefined -fno-sanitize-recover=all`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`, `UBSAN_OPTIONS=halt_on_error=1`: exit 0, same 7,142,351 checks, 0 leaks/errors. (Unbounded VA needed for ASan shadow; ASan cannot run under 4 GiB `ulimit -v`.)
- Strict syntax GCC + Clang (`-Wpedantic -Wshadow -Wsign-conversion -Wcast-qual -Wundef -Werror -fsyntax-only`): both exit 0.
- Host-stub runtime on real `sharded_softmax_reduce3_kernel` code (same guard/merge): GCC `-O2` and Clang ASan+UBSan both `STUB_FAILURES=0` (5 guard cases + 6 precedence cases).
- `ldd`: only `libamdhip64.so.7` + system/ROCm runtime libs (`libstdc++, libm, libgcc_s, libc, libhsa-runtime64, libdrm*, libelf, libnuma, libz, libzstd`). `strings | grep -c /home/user/` = 0. Source PII/TODO/FIXME/IP/non-ASCII scan: 0 across 6 source files. ELF: x86-64 PIE, dynamically linked.

## Findings

- Blocking: none.
- Should-fix: none.
- Notes (non-blocking):
  1. The precise ISA count has expf-internal `v_fma_f32` + `v_dual_fmac_f32` in each partial kernel; the `inv_t * x - max` operation itself is separate `v_mul_f32` + `v_sub_f32`. Do not describe it as literally zero fused instructions in the whole kernel.
  2. `build_tracked_paged_pool` returns early before `res.release()` on bad args; harmless with fresh `MemReservation` (RAII releases at scope end), only relevant if `res` is reused.

## Exact safe CLI command

```bash
hipcc --offload-arch=gfx1151 -std=c++20 -O3 -Wall -Wextra -Werror -ffp-contract=off -DNDEBUG \
  track4_obl_gpu_bench.hip -lamdhip64 -o track4_obl_gpu_bench
```

Run on cluster node (build host only was used here):

```bash
./track4_obl_gpu_bench --reps 10 --warmup 3 --flush-mb 0
```

## Cleanup proof

- `TMP_ABSENT_OK` (`/tmp/rev-micro18b-sec` deleted, no scratch left).
- Locked v1/v2 dirs untouched (only read); v2 listing/timestamps unchanged.
- Worktree: `git diff --stat` empty; `git status --porcelain` shows only the intended untracked `work/review-micro18b-sec/REPORT.md` (zero tracked changes).
- End SHA-256 == Start SHA-256 == pinned for all 7 artifacts.
