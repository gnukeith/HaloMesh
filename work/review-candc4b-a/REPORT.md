# Stage 4 Independent Pre-Deploy Review (Reviewer A, an independent reviewer): `cand-c-v4b`

**Verdict: `APPROVE`**

Pairing `cand-c-v4b-cross` (`libhalomesh_runtime.so` + `libhalomesh_kernels.so`) with approved `halomesh-control-plane-cand-c-v3c` (`b865cba1f771e562e358f7123c559f2fd12612987eb9466f29844540d6ad4bcf`) is approved for Stage 5 atomic 3-rank deployment. Zero blocking findings, zero high/medium security or correctness defects, zero dangling references, and full ISA, ABI, host-test, and artifact integrity checks passed.

## What this change does

`cand-c-v4b` (`LH-DEC21`, `+23 / -70`, net `-47` LOC across 6 files in `kernels/runtime/` on top of approved `cand-c-v4`) does two focused things:

1. **Deletes `SuffixStats` and `SeqState::verify_drafts` completely**, restoring stock-`b8` untrimmed `available_drafts()` verification width on greedy suffix hits while keeping A19 suffix backoff (`observe`, `reject_streak`, `backoff_steps`, `draft_cap`) and `spec_verify_plan` bounds intact. This eliminates the short-edit trimming regression and restores stock verify-batch-size alignment at 400K.
2. **Raises `dist_idx::eligible()` floor from `n_groups > 512` (`kTopTokens`) to `n_groups >= 32768` (`kMinGroups`)**, so short prompts skip distributed RDMA index allgather and run locally with zero RDMA overhead, while long contexts (32,768+ tokens on full-rate layer 20, 65,536+ tokens on half-rate layers 2/8/14, and all 4 dense index layers at 409,647 tokens) continue using the distributed index path.

## Changes and why

| File | Delta | What changed | Why |
|---|---|---|---|
| `kernels/runtime/src/dist_index.hpp` | `+4 / -1` | Added `kMinGroups = 32768u`; changed `eligible()` check to `n_groups >= kMinGroups` | Disables RDMA index allgather on short contexts (`< 32,768` groups) while preserving distributed scoring at 32K (layer 20) / 64K (layers 2/8/14) / 400K (all 4 layers) |
| `kernels/runtime/src/runtime_internal.hpp` | `+0 / -41` | Deleted `struct SuffixStats`, `SeqState::suffix_stats`, and `SeqState::verify_drafts()` | Removes dead/regressing greedy suffix trimmer and restores stock-`b8` verify widths |
| `kernels/runtime/src/engine.cpp` | `+2 / -8` | Removed `explicit_bzero(&s.suffix_stats, ...)`, removed `trim` helper in `batch_draft_counts`, replaced `verify_drafts(...)` calls with `available_drafts()` in `batch_draft_counts` and `step_plan_build` | Routes both multi-slot and solo verification directly through `available_drafts()`, keeping `draft_cap`, `spec_verify_plan`, and `allocate_drafts` guards intact |
| `kernels/runtime/src/forward.cpp` | `+0 / -4` | Removed `s->suffix_stats.observe(count, valid_rows)` | Removes the only remaining write to `SuffixStats`; leaves `s->observe(count, valid_rows)` and transactional rollback untouched |
| `kernels/runtime/src/dspine2.cpp` | `+1 / -1` | Updated comment on `dspine2_stream_min_cum_prob` to remove reference to `SuffixStats::trim` | Keeps comments accurate with zero code change |
| `kernels/runtime/tests/test_runtime.cpp` | `+16 / -15` | Added `dist_idx::eligible` boundary tests (`512..32767` off; `32768..409647` on); deleted obsolete `SuffixStats` regression block; updated A19 test to check `available_drafts()` | Locks in the `kMinGroups` boundary and A19 sampled backoff invariants |

## Checklist Verification Evidence

### 1. Artifact Integrity, Tree Equivalence & ABI Compatibility
- **Start == End SHA-256 and file modes verified** on all 5 pinned read-only artifacts:
  - `cand_c_v4b_delta_vs_cand_c_v4.patch`: `cda57aa9c39b74349f48d1e0abc02d4b28e12d57116242208130526ce688ae84` (mode `644`, 11,120 B)
  - `cand_c_v4b_overlay_vs_b8.patch`: `67dbcdf4fce40740ac11ad202ed177bdf43bc8639bed1a8159ca10de6264cc8a` (mode `644`, 941,644 B)
  - `libhalomesh_runtime.so`: `7bf06fee77fc67700dc3f71473ed431c972ed96c6c0e5fc4857250808f385b65` (mode `555`, 14,291,328 B)
  - `libhalomesh_kernels.so`: `eda081b98a1a75d136a3a0656983d693fea617e08c13589f4f006d2058f81606` (mode `555`, 11,276,424 B; `cmp -s` confirmed byte-identical to `cand-c-v4-cross/kernel/libhalomesh_kernels.so`)
  - `test_cand_c_v4b_host.cpp`: `2ce9efc97bdddf3f29686c265e9a0e1d03dd0e2c5131968dae644f52ac1d3e70` (mode `644`, 22,033 B)
- **`b8 + overlay` byte-for-byte match**: Extracted `b8` (`db0143ab` from `/workspace/HaloMesh-dspine2`) into a temporary directory, applied `cand_c_v4b_overlay_vs_b8.patch`, and ran `diff -rq -x .git` against `cand-c-v4b-cross/src/`: **0 differences** (byte-for-byte identical).
- **Delta match & untouched subtrees vs `cand-c-v4-cross/src/`**:
  - `cand-c-v4-cross/src` vs `cand-c-v4b-cross/src` differs in only the 6 `kernels/runtime/` files, matching `cand_c_v4b_delta_vs_cand_c_v4.patch` (`+23 / -70`, net `-47`).
  - `kernels/hip/`, `kernels/include/`, `kernels/runtime/include/`, and `control-plane/` are **100% byte-identical** to `cand-c-v4-cross/src/`.
- **ABI parity for pairing with `halomesh-control-plane-cand-c-v3c` (`b865cba1f771e562e358f7123c559f2fd12612987eb9466f29844540d6ad4bcf`)**:
  - `nm -D --defined-only` exported dynamic symbol list on `libhalomesh_runtime.so` is **100% identical** to approved `cand-c-v4-cross/runtime/libhalomesh_runtime.so`.

### 2. Delta Audit: Deletion, Rollback/Speculation, and `dist_index` Multi-Rank Safety
- **Zero dangling references**: `grep -rn "SuffixStats\|suffix_stats\|verify_drafts"` across all of `cand-c-v4b-cross/src/` returned **0 hits**; `strings` on `libhalomesh_runtime.so` also returned **0 hits**.
- **Rollback, scrubbing, and speculation invariants**:
  - `forward.cpp:3152-3210`: transactional KV window restore, `comp_state` replay, page table rollback, Engram history rollback, `dspine2_save_predecessor` / `mtp_seed`, and `s->observe(count, valid_rows)` are completely intact.
  - `engine.cpp:156-175` (`wipe_seq_state`): no orphaned fields left behind after removing `suffix_stats`.
  - `engine.cpp:1563-1600` (`batch_draft_counts`) and `engine.cpp:1742-1765` (`step_plan_build`): `available_drafts()` stays clamped by `draft_cap(...)` (multi-slot), `spec_verify_plan(...)` (`kSpecMaxRows`, `ctx_rem`, `out_rem`), and `allocate_drafts(...)` (`kSpecBatchRows - prefill - decodes`).
- **`dist_index::kMinGroups = 32768u` arithmetic & 3-rank agreement**:
  - `compress_ratio(layer)` (`runtime_internal.hpp:323-326`) returns `2` for layers 2, 8, 14 and `1` for layer 20 (`kCandidateLayer = 20`); compact layers 24, 28, 32, 36 have `compact = true` and are always excluded.
  - Exact group counts `n_groups = (p0 + count) / cr`:
    - `5,657` tokens: layer 20 = `5,657` (OFF), layers 2/8/14 = `2,828` (OFF).
    - `32,768` tokens: layer 20 = `32,768` (ON), layers 2/8/14 = `16,384` (OFF).
    - `65,536` tokens: layer 20 = `65,536` (ON), layers 2/8/14 = `32,768` (ON).
    - `409,647` tokens: layer 20 = `409,647` (ON), layers 2/8/14 = `204,823` (ON).
  - Every input to `dist_idx::eligible(...)` at both call sites (`forward.cpp:1082` multi-run using `batch.max_groups`, `forward.cpp:1238` single-run using `(p0 + cnt) / cr`) is derived solely from the Rank-0-broadcast `StepPlan`, `layer`, and `fabric_readiness_signature`-verified engine options (`e.dist_index`, `e.hip_graphs`, `e.cp_graph`). All 3 ranks take identical branches with zero protocol mismatch.
  - Because `32768 > 512` (`kTopTokens`), the eligible region is a strict subset of the already-verified `cand-c-v4` eligible region; excluded contexts cleanly run local `index_queries_chunk(...)` on all 3 ranks.

### 3. Build Flags, ISA Audit, Dynamic Linking, Hygiene & `ctest`
- **Release cross-build flags (`CMakeCache.txt`)**: `CMAKE_BUILD_TYPE=Release`, `CMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG`, `TARGET_GPU_ARCH=gfx1151`, `HALOMESH_TIER1_EAGER_FUSIONS=ON`.
- **Re-ran `audit_isa.py -v gfx1151` pinned to CPU 0**:
  - `libhalomesh_runtime.so`: `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 1065, 'images': 7, 'wmma': 2104, 'bpermute': 5028, 'bfi': 2375}`
  - `libhalomesh_kernels.so`: `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 829, 'images': 6, 'wmma': 2020, 'bpermute': 4530, 'bfi': 1997}`
- **Static slowdown scan**: `perf_redflag_scan.py` on `cand_c_v4b_delta_vs_cand_c_v4.patch` reported **0 red flags**.
- **Linking & PII hygiene**:
  - `ldd` and `readelf -d` on both `.so` files show standard system/ROCm/RDMA libraries only (`libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`), zero hardcoded `RPATH`/`RUNPATH`.
  - `strings` on `libhalomesh_runtime.so` and `grep` on the delta patch and host test found **0 hits** for `/home/`, private/Tailscale IPs, personal usernames, emails, or keys.
  - Zero new `hipLaunchCooperativeKernel` calls introduced.
- **`cand-c-v4b-cross.log`**: verified clean GCC 16.2.1 build (`[71/71]`) and `100% tests passed, 0 tests failed out of 10` (`13.47 sec`), ending with `CAND_C_V4B_CROSS=PASS`.

### 4. Host Verification (`test_cand_c_v4b_host.cpp`) on CPU 0
Compiled with `-std=c++20 -O2 -Wall -Wextra -Werror` against `cand-c-v4b-cross/src/` headers and verbatim-extracted `fabric_readiness_signature()` (`engine.cpp`) and `spec_verify_plan()` (`spec.cpp`), pinned via `taskset -c 0`:
- **GCC 16 (`g++ (GCC) 16.2.1 20261029`)**: 0 warnings, exit 0:
  - `SIGS hip=1 cp=0: off=0x1b483a38 dist=0x9fbc25a1 mrffn=0xf55f78c3 both=0xc5a4e716`
  - `PASS cand_c_v4b_host: LH-DEC20 9-step untrimmed, dist_index>=32768, 16 distinct sigs, parity+coexistence OK`
- **Clang 23 (`clang version 23.1.8`)**: 0 warnings, exit 0:
  - `SIGS hip=1 cp=0: off=0x1b483a38 dist=0x9fbc25a1 mrffn=0xf55f78c3 both=0xc5a4e716`
  - `PASS cand_c_v4b_host: LH-DEC20 9-step untrimmed, dist_index>=32768, 16 distinct sigs, parity+coexistence OK`

## Findings

- **Blocking**: None.
- **Should fix**: None.
- **Operational note (non-blocking)**: `fabric_readiness_signature()` (`engine.cpp:1113-1130`) hashes `e.dist_index` (on/off) but not `dist_idx::kMinGroups`. Deploy `cand-c-v4b-cross` `.so`s atomically to all 3 cluster ranks together (standard Stage 5 SOP); never run mixed `cand-c-v4` and `cand-c-v4b` ranks with `HALOMESH_DIST_INDEX=1`, as ranks would disagree on `dist_idx::eligible()` in `512 < n_groups < 32768`.
