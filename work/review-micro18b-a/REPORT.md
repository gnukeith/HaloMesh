# Stage 4 Independent Re-Review: `track4_obl_gpu_bench_v2` (`LH-DEC30`)

- **Task ID:** `LN-REV-MICRO18B`
[Local workflow details omitted.]
- **Target Artifact Dir:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/track4_obl_gpu_bench_v2`
- **Verdict:** **`APPROVE`**

## What this change does

`track4_obl_gpu_bench_v2` is a targeted fix-up of `track4_obl_gpu_bench` (`LH-DEC29`) that resolves `LN-REV-MICRO18` Blocking #1 (the unintended `v_fma_f32` contraction in softmax Pass 2), all five `LN-REV-MICRO18` Should-Fix items, and both `LDU-REV-MICRO18` polish items across five modified source files while keeping `obl_tp2_page_router.hpp` byte-identical to v1. The rebuilt `gfx1151` binary now emits separate IEEE-754 `v_mul_f32_e32` + `v_sub_f32_e32` instructions in both `sharded_softmax_fp32_kernel` and `sharded_softmax_bf16_kernel` (and separate `v_mul_f32_e32` + `v_add_f32_e32` in `sharded_softmax_reduce3_kernel`), restoring the `sum_exp >= 1.0f` and `0.0f <= p_exact <= 1.0f` invariants on peaked logits.

## Verdict

**`APPROVE`** deployment and execution of the pinned `track4_obl_gpu_bench` binary (`e0648d9c040ac0c1536d2fe2eb4a5fc7bbf7330405a4fbbd2ec27b33b6fc8e78`) on the `gfx1151` compute host. Every blocking and should-fix finding from v1 is closed and independently verified in both compiled `gfx1151` ISA and host test/sanitizer runs, with zero regressions, zero UB/OOB/leaks, and clean ELF hygiene.

---

## Delta Verification Summary (v1 -> v2)

| Prior Item | Files & Lines Changed | Verification Evidence | Status |
|---|---|---|---|
| **LN-REV-MICRO18 Blocking #1** (`v_fma_f32` contraction in softmax Pass 2) | `track4_obl_gpu_gfx1151.hip:204-206` (`#pragma clang fp contract(off)`), `track4_obl_gpu_bench.hip:5` (`-ffp-contract=off`), `track4_obl_gpu_bench.hip:813-823,1069-1099` (sharp-peak FP32/BF16 parity cases + explicit `gsum >= 1.0f` and `0 <= p_exact <= 1` assertions), `test_track4_obl_gpu.cpp:1064-1107` | Compiled `gfx1151` disassembly confirms separate `v_mul_f32_e32` + `v_sub_f32_e32` in `sharded_softmax_fp32_kernel` (`0x4A7C`, `0x4A88`) and `sharded_softmax_bf16_kernel` (`0x56C4`, `0x56CC`), plus `v_mul_f32_e32` + `v_add_f32_e32` in `sharded_softmax_reduce3_kernel` (`0x65AC..0x65F4`). Zero user-code `v_fma_f32`/`v_fmac_f32` contraction. Independent host probe confirmed `compute_softmax_row` (`double` oracle) returns `Ok` and `prob` within `2.011e-11` of `1.0` for `peak = 30.0, 12.0, 1e7` in both FP32 and BF16. | **CLOSED** |
| **LN-REV-MICRO18 Should-Fix #1** (inconsistent error-precedence merges) | `track4_obl_gpu_spec.hpp:51-61,616,650,657,671,913-914,948-949,963-964,971-972,982-983,997-998`, `track4_obl_gpu_gfx1151.hip:28-36,372,409,425,434,446,464`, `track4_obl_gpu_bench.hip:398,876-885`, `test_track4_obl_gpu.cpp:856-872,1004-1062` | Shared `T4_HD err_rank` and `merge_err_status` enforce `Invalid(1) > Protocol(9) > NonFinite(10) > Ok(0)` across `reject_err` CAS loop (lock-free, terminates in <= 3 steps), all `reduce3` `sum.status` updates, all host oracles, and `merged_err_b`. `check_softmax_parity_case` now checks `out_streams[s].status` on error paths too. Verified in `test_track4_obl_gpu.cpp` and independent host-stub `reduce3` probe across all 6 mixed two-step orders (both GCC `-O2` and Clang ASan+UBSan). | **CLOSED** |
| **LN-REV-MICRO18 Should-Fix #2** (`reduce3` bounds guard + GPU OOV `target_id >= V` test) | `track4_obl_gpu_gfx1151.hip:344-347`, `track4_obl_gpu_bench.hip:1139-1145` | Guard checks `num_streams == 0 || num_streams > kMaxStreams || k_draft == 0 || k_draft > kMaxDraftPos` BEFORE `s >= num_streams` so even `num_streams == 0` sets `err = Invalid(1)` via lane 0 and returns before touching `sum` or memory. Independent host-stub probe exercised `(0,1), (17,1), (1,0), (1,5)` under GCC `-O2` and Clang ASan+UBSan with 0 errors. `softmax_target_oov` exercises `target_id = kVocabTotal` fail-closed `Invalid(1)` with zero OOB reads. | **CLOSED** |
| **LN-REV-MICRO18 Should-Fix #3** (explicit sync before `d_shard` free) | `track4_obl_gpu_bench.hip:726-729,757-760` | Both BF16 and FP32 branches in `check_softmax_parity_case` call `check_hip(hipStreamSynchronize(stream), ...)` after overlapping CPU oracle work and strictly before `d_shard` leaves scope. | **CLOSED** |
| **LN-REV-MICRO18 Should-Fix #4** (pre-alloc `MemTracker` reservation + `HostBuf`) | `track4_obl_gpu_spec.hpp:529-534`, `track4_obl_gpu_bench.hip:146-184,535-645,1072,1104,1169` | `paged_pool_host_bytes` computes exact `total_logical * (256*4 + 2*4 + 1)` bytes (verified bit-exact at `S=16, L=409647`). `MemReservation` declared before `PagedPoolHost` in every scope so `PagedPoolHost` destructs before `MemReservation::release()`. `build_tracked_paged_pool` validates bounds and reserves BEFORE allocating. `g_bal8_shuf`, `g_edge_len`, `g_nan_*`, `g_bad_*`, `softmax_sharp_peaks_*`, and softmax section 3 `full` route through `HostBuf`; `g_bad_*` mutates/restores single entries in place. | **CLOSED** |
| **LN-REV-MICRO18 Should-Fix #5** (softmax timing spread + accurate LDS docs) | `track4_obl_gpu_bench.hip:1404-1412`, `track4_obl_gpu_gfx1151.hip:183,335-336`, `REPORT.md:57-68` | `RESULT softmax` now prints `fp32_min`, `fp32_max`, `bf16_min`, `bf16_max`, `red3_min`, `red3_max` alongside medians. Comments and `REPORT.md` match compiled LDS (`72 B`, `896 B`, `1024 B`, `0 B`). | **CLOSED** |
| **LDU-REV-MICRO18 #1** (`FixedTokenBuffer` moved-from state) | `obl_tp2_verifier.hpp:74-88`, `test_track4_obl_gpu.cpp:652-669` | Explicit move ctor and move assignment (with `this == &other` self-move guard) zero `other.cap_ = 0; other.len_ = 0;`. Verified by unit tests (moved-from `size==0`, `capacity==0`, `empty()`, `remaining()==0`, `begin()==end()`, copy-of-moved, and self-move). | **CLOSED** |
| **LDU-REV-MICRO18 #3** (`v_total <= kMaxVocab` cap) | `track4_obl_gpu_spec.hpp:35,398-402`, `test_track4_obl_gpu.cpp:832-837` | `kMaxVocab = 1u << 26u` checked in `validate_softmax_launch` alongside `v_local <= v_total`, preventing 32-bit stride wraparound (`i += 256`) and `v_start + v_local` wrap. Tested at `kMaxVocab`, `kMaxVocab + 1`, and `0xFFFFFFFFu`. | **CLOSED** |

No regressions, UB, OOB accesses, or MemTracker accounting bugs were found in the diff or surrounding functions. `obl_tp2_page_router.hpp` is byte-identical to v1 (`cmp -s`: `ROUTER_IDENTICAL_OK`).

---

## Non-Blocking Nits (Informational Only)

1. **Stray unbundled offload files in v2 directory:** `track4_obl_gpu_bench_v2/` contains two extra mode `0644` files (`track4_obl_gpu_bench.0.hipv4-amdgcn-amd-amdhsa--gfx1151` and 0-byte `track4_obl_gpu_bench.0.host-x86_64-unknown-linux-gnu-`) left from running `llvm-objdump --offloading` inside the directory before locking it to `0555`. They are not in `SHA256SUMS`; copy only the pinned `track4_obl_gpu_bench` binary when deploying.
2. **Carried minor nits from v1 (unchanged, non-blocking):** `t4_f64_mul_rne_bits` (`track4_obl_gpu_spec.hpp:208`) assumes callers mask `-0.0` (always enforced by `t4_accept_token_f64bits`); `audit.log:9` records the local build-host directory path (keep `audit.log` out of tracked git history).

---

## Detailed Verification Ledger

### 1. Pinned Artifact Integrity & Permissions (`START == END == PINNED`)

Directory `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/track4_obl_gpu_bench_v2` verified `0555` at start and end. `sha256sum -c SHA256SUMS` returned 7/7 `OK` at both start and end. `cmp -s` confirmed `obl_tp2_page_router.hpp` is byte-identical to v1 (`ROUTER_IDENTICAL_OK`).

| Artifact | Mode | Pinned, Start, & End SHA-256 | Match |
|---|---:|---|---|
| `track4_obl_gpu_bench` | `0555` | `e0648d9c040ac0c1536d2fe2eb4a5fc7bbf7330405a4fbbd2ec27b33b6fc8e78` | OK |
| `obl_tp2_page_router.hpp` | `0444` | `6570d56b5559a2ddc7acc6edca7f860b7669c84a8aa873f7a040e769accd0720` | OK (== v1) |
| `obl_tp2_verifier.hpp` | `0444` | `1f852220fd5f8ba9d5d6c785f908dfc3d76c79f61e3b59c0708e5570d9e01fad` | OK |
| `track4_obl_gpu_spec.hpp` | `0444` | `0ece6e3b5ae4083bb426bf1379b8c81d24b5835e02cca66d3c7d3c131040b16c` | OK |
| `track4_obl_gpu_gfx1151.hip` | `0444` | `8beee336da4e320dccc0ae4f812cbc17e786c5ae8eabe8722eae285dc48c5511` | OK |
| `track4_obl_gpu_bench.hip` | `0444` | `a5c345aaa1a26f8c0dce89505e83830b1c73855e855ee486f7ccf51432caad6b` | OK |
| `test_track4_obl_gpu.cpp` | `0444` | `44cb4e76e0a1182106e1f18b8e9527e3bd49f7c6c4d4dba234727ac0c535eec9` | OK |

### 2. Independent `gfx1151` ISA & `.kd` Audit

Ran on `/tmp/rev-micro18b-a/track4_obl_gpu_bench` pinned to CPU 1:
- `PATH="/usr/lib64/rocm/llvm/bin:$PATH" taskset -c 1 python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 /tmp/rev-micro18b-a/track4_obl_gpu_bench`: exit 0; 7 kernels, 1 image, `wave32, zero spills, scratch and FP64`, `{'kernels': 7, 'images': 1, 'wmma': 0, 'bpermute': 20, 'bfi': 12}`. Diff vs `audit.log` matches on all 7 kernel rows (only binary path on line 9 differs).
- Disassembly (`llvm-objdump --offloading -d` and `llvm-objdump -d --mcpu=gfx1151`) and binary `.kd` + `llvm-readobj --notes` decode:

| Kernel | VGPR | SGPR | LDS (B) | Priv (B) | Spills | Insns | FP64 | Scratch | Barriers | `ieee` | `round32` | `denorm32` | `wave32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `g_contig_block_max_kernel` | 7 | 18 | 0 | 0 | 0 | 223 | 0 | 0 | 0 | 1 | 0 | 3 | 1 |
| `g_paged_block_max_kernel` | 5 | 21 | 0 | 0 | 0 | 404 | 0 | 0 | 0 | 1 | 0 | 3 | 1 |
| `sharded_softmax_fp32_kernel` | 26 | 24 | 72 | 0 | 0 | 650 | 0 | 0 | 3 | 1 | 0 | 3 | 1 |
| `sharded_softmax_bf16_kernel` | 26 | 24 | 72 | 0 | 0 | 714 | 0 | 0 | 3 | 1 | 0 | 3 | 1 |
| `sharded_softmax_reduce3_kernel` | 29 | 48 | 896 | 0 | 0 | 1500 | 0 | 0 | 0 | 1 | 0 | 3 | 1 |
| `verify_soa_proposal_f64bits_kernel` | 19 | 18 | 0 | 0 | 0 | 469 | 0 | 0 | 0 | 1 | 0 | 3 | 1 |
| `bench_flush_kernel` | 7 | 14 | 1024 | 0 | 0 | 251 | 0 | 0 | 9 | 1 | 0 | 3 | 1 |

- **Pass 2 non-contraction proof:**
  - `sharded_softmax_fp32_kernel`: `0x4A7C: v_mul_f32_e32 v11, s7, v11` + `0x4A88: v_sub_f32_e32 v11, v11, v1`.
  - `sharded_softmax_bf16_kernel`: `0x56BC: v_lshlrev_b32_e32 v11, 16, v11` + `0x56C4: v_mul_f32_e32 v11, s7, v11` + `0x56CC: v_sub_f32_e32 v11, v11, v1`.
  - `sharded_softmax_reduce3_kernel`: `0x65AC/0x65C0/0x65D4: v_mul_f32_e32` + `0x65E8/0x65F4: v_add_f32_e32`.
  - The only FMA/FMAC instructions anywhere in the 4,211-instruction HSACO are internal OCML `::expf` Cody-Waite `log2(e)` constants (`0x3fb8aa3b`, `0x32a5705f`) and IEEE `v_div_scale`/`v_div_fmas`/`v_div_fixup` correctly rounded division.
- **Barrier & integer-only checks:** All 15 `s_barrier` instructions across the HSACO are immediately preceded by `s_waitcnt lgkmcnt(0)`. Zero `flat_*`, zero `scratch_*`, zero `*f64*` instructions across all 7 kernels; `verify_soa_proposal_f64bits_kernel` has zero FP16/FP32/FP64 instructions. All 7 AMDHSA notes confirm `.wavefront_size: 32`, `.vgpr_spill_count: 0`, `.sgpr_spill_count: 0`, `.uses_dynamic_stack: false`, `.workgroup_processor_mode: 1`.

### 3. Host Tests, Sanitizers, & Independent Probes (CPU 1)

| Suite | Toolchain & Flags | Result |
|---|---|---|
| `test_track4_obl_gpu.cpp` | `g++ 16.2.1 -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` (`ulimit -v 4194304`) | Exit 0, `7,142,351` checks PASSED |
| `test_track4_obl_gpu.cpp` | `clang++ 23.1.8 -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=undefined -fno-sanitize-recover=all` (`ulimit -v 4194304`, `UBSAN_OPTIONS=halt_on_error=1`) | Exit 0, `7,142,351` checks PASSED |
| `test_track4_obl_gpu.cpp` | `clang++ 23.1.8 -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all` (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`, unbounded VA per ASan shadow) | Exit 0, `7,142,351` checks PASSED, 0 leaks |
| `test_track4_obl_gpu.cpp` | GCC & Clang `-Wpedantic -Wshadow -Wsign-conversion -Wcast-qual -Wundef -Werror -fsyntax-only` | Exit 0, 0 warnings |
| Independent host-stub probe (`indep_probe.cpp`) | GCC `-O2` & Clang ASan+UBSan (`detect_leaks=1:halt_on_error=1`) on `sharded_softmax_reduce3_kernel` (4 OOB cases + 6 mixed error orders) + `compute_softmax_row` (`peak = 30, 12, 1e7` FP32/BF16) | Exit 0, `INDEP_PROBE_FAILS=0`, 0 leaks |

### 4. Binary Hygiene, Red-Flag Scans, & Litter Check

- **`readelf -h` / `readelf -d` / `ldd`:** ELF64 x86-64 PIE (`DYN`), 5 `NEEDED` system libraries (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`), zero `RPATH`/`RUNPATH`.
- **`strings -a` privacy/secret scan:** `BINARY_STRINGS_CLEAN` and `SOURCE_PII_CLEAN` (zero `/home/`, `user`, `/Users/`, `/tmp/`, `/work/`, emails, private IPs, or secrets).
- **`find_litter.py --all` (6 source files):** 0 candidates.
- **`perf_redflag_scan.py` (105 hits across 6 source files):**
  - `obl_tp2_page_router.hpp` `HIGH DEBUG_BUILD` (1): **False positive** (comment `// Reference replicated-G ...`).
  - `track4_obl_gpu_bench.hip` `HIGH DEBUG_BUILD` (1): **False positive** (header build-command comment containing `-DNDEBUG`).
  - `track4_obl_gpu_bench.hip` `HIGH BLOCKING_COPY` (2), `HIGH HOST_SYNC` (9): **Justified** (host harness setup/readback, parity syncs including the two new shard syncs before `d_shard` free, and post-kernel event sync; zero syncs/copies inside timed GPU kernels).
  - `track4_obl_gpu_bench.hip` `CHECK ALLOC_IN_PATH` (3), `CHECK FP64_IN_KERNEL` (32), `CHECK LOGGING_IN_PATH` (45): **False positive / Justified** (host-only `DevBuf`/`HostBuf`/`MemReservation`, host `double` oracle and `printf` casts, parity/result output; zero FP64 in device ISA).
  - `track4_obl_gpu_gfx1151.hip` `CHECK ATOMIC_OR_VOLATILE` (2), `CHECK BARRIER_ADDED` (1): **Justified** (`atomicCAS` in cold error path `reject_err`; non-`__HIPCC__` `__syncthreads()` fallback).
  - `test_track4_obl_gpu.cpp` `CHECK LOGGING_IN_PATH` (9): **Justified** (unit-test stdout/stderr).

---

## Security Coverage Notes

- **Audit depth:** Focused Stage 4 delta re-review covering 100% of v1 -> v2 hunks across all 5 modified source files, byte-identity of untouched `obl_tp2_page_router.hpp`, all 7 compiled `gfx1151` kernels and `.kd` descriptors, host test/sanitizer execution, and ELF/strings hygiene.
- **Out of scope / Not run (containment):** Live `gfx1151` GPU execution, `hipcc`, `ssh`, `scp`, `cargo`, and `hw-runs/`.

---

## Safe CLI Command for `gfx1151` Compute Host

Copy only the pinned `track4_obl_gpu_bench` binary (`e0648d9c040ac0c1536d2fe2eb4a5fc7bbf7330405a4fbbd2ec27b33b6fc8e78`) and run without `ulimit -v` (HSA runtime requires virtual address headroom beyond 4 GiB):

```bash
./track4_obl_gpu_bench --reps 10 --warmup 2 --flush-mb 64
```

(Leave `--flush-mb 64`; `--flush-mb 128` at `S=16` is expected to hit the 240 MiB `MemTracker` cap cleanly and exit non-zero.)

---

## Cleanup Proof

- Deleted `/tmp/rev-micro18b-a/` (copied artifacts, disassembly, host-stub probe, and compiled host test binaries): verified `TMP_ABSENT_OK`.
- `git status --short --untracked-files=all`: zero tracked edits; only untracked `work/review-micro18b-a/REPORT.md` added.
- Re-verified `END SHA-256 == START SHA-256 == PINNED` for all 7 artifacts (`sha256sum -c SHA256SUMS` 7/7 OK, modes `0555`/`0444`, `obl_tp2_page_router.hpp` `ROUTER_IDENTICAL_OK`).
