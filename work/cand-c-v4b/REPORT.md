# Candidate C v4b Report

Builds `cand-c-v4b` cleanly on top of approved `cand-c-v4` (`kernels/runtime/` only; zero `control-plane/`, `kernels/hip/`, `kernels/include/halomesh_engine.h`, or `kernels/runtime/include/halomesh_runtime.h` changes) to close both live 3-node cluster findings diagnosed by `LH-DEC20`:

1. **Removed `SuffixStats`, `SuffixStats::trim`, and `SeqState::verify_drafts` completely**, restoring `stock-b8` untrimmed suffix verification (`s->available_drafts()` in `batch_draft_counts` and `step_plan_build`) and deleting the dead `trim` local, `suffix_stats.observe`, `explicit_bzero(&s.suffix_stats, ...)`, and the `SuffixStats` unit test block.
2. **Raised `dist_idx::eligible()` minimum context threshold** from `n_groups > 512u` (`kTopTokens`) to `n_groups >= 32768u` (`kMinGroups`), keeping `HALOMESH_DIST_INDEX` off on `5,657`-token prompts (`+180.9 ms` TTFT penalty from 12 RDMA allgathers and 24 stream syncs) while preserving it on `32,768`-token full-rate index scoring and `409,647`-token prompts.

**Lineage note (`SuffixStats::trim` vs `cand-c-v1` `A19`):** Checking the patch chain directly showed that `SuffixStats::trim` and `verify_drafts` were NOT introduced by `cand-c-v1`'s `A19` patch; they came from `cand-a-131k-tier0` -> `cand-a-v2` -> `cand-b-v3` (and were also ported into `a30-spellbreak-tier0-port`). Neither `SuffixStats::trim` nor `cand-c-v1`'s `A19` existed in `stock-b8` (`db0143abed1c91c5c69f984f0cd69f7df934949d`). On solo runs (`active <= 1`), `SeqState::draft_cap` returns `kSpecMaxDrafts` immediately, so `cand-c-v1`'s `A19` concurrent `backed_off()` guard never executed on solo DeepSeek (`short_solo_edit_greedy` `-16.9%`, `409,647` cold `first_diff=165`, `409,698` tool-return `first_diff=120`) or solo Spellbreak (`-21.7%`). This delta removes `SuffixStats::trim` and `verify_drafts` completely (matching `stock-b8` untrimmed suffix verify) while keeping `cand-c-v1`'s `A19` concurrent `active >= 2` false-suffix storm guard (`runtime_internal.hpp`, `dspine2.cpp:526`, `spec.cpp:1171,1288`, `test_suffix_backoff_a19` minus its two removed `suffix_stats`/`verify_drafts` lines). All other features (`A16`, `LH-A15`, `cand-b-v3`, `LD-DEC9`, `HALOMESH_DIST_INDEX`, `HALOMESH_MULTIRUN_FFN_GRAPHS`) are unchanged. If the owner also wants `cand-c-v1`'s concurrent `active >= 2` `A19` backoff removed, that is a separate 3-hunk follow-up.

## Deliverables and SHA-256 Digests

| Artifact | Lines | Bytes | SHA-256 |
|---|---:|---:|---|
| `cand_c_v4b_delta_vs_cand_c_v4.patch` | 223 | 11,120 | `cda57aa9c39b74349f48d1e0abc02d4b28e12d57116242208130526ce688ae84` |
| `cand_c_v4b_overlay_vs_b8.patch` | 22,233 | 941,644 | `67dbcdf4fce40740ac11ad202ed177bdf43bc8639bed1a8159ca10de6264cc8a` |
| `test_cand_c_v4b_host.cpp` | 522 | 22,033 | `2ce9efc97bdddf3f29686c265e9a0e1d03dd0e2c5131968dae644f52ac1d3e70` |

Pinned read-only inputs verified before assembly:

| Input | Ref / SHA-256 |
|---|---|
| Base commit (`b8`) | `db0143abed1c91c5c69f984f0cd69f7df934949d` (tree `e9d427789c4c149b3310e01754f024f99bed0211`) |
| `cand_c_v4_overlay_vs_b8.patch` | `8e6e138a0f43e2d3fecba99ab512b186ea4ca05b5d2707fd827815ac3a40ca7a` |
| `cand-c-v4-cross/overlay.patch` | `8e6e138a0f43e2d3fecba99ab512b186ea4ca05b5d2707fd827815ac3a40ca7a` (byte-identical) |

Assembled git tree IDs in temporary staging repo:

- `b8` tree: `e9d427789c4c149b3310e01754f024f99bed0211`
- `b8 + cand-c-v4` tree: `7f78708c666daa23da030a8dae4d9f2d9b8636f5`
- `b8 + cand-c-v4b` tree: `3191530fc421caf03cbe723b774aa61356fd0e20`

## Verified `n_groups` Units

Checked directly in `kernels/runtime/src/forward.cpp` and `kernels/runtime/src/runtime_internal.hpp`:

- `compress_ratio(layer)` (`runtime_internal.hpp:323`): returns `2` for half-rate dense index layers `2, 8, 14` and `1` for full-rate dense index layer `20`.
- Single-run caller (`forward.cpp:1238`): calls `index_queries(e, layer, base, r0, cnt, (p0 + cnt) / cr, ...)`.
- Multi-run caller (`forward.cpp:1082`): calls `index_queries(e, layer, base, 0, rows, batch.max_groups, ...)`, where `runtime_internal.hpp:1877` sets `max_groups = std::max(max_groups, end / cr)`.
- `index_queries` (`forward.cpp:808`): passes `n` directly as `n_groups` to `dist_idx::eligible(...)`.

Therefore `n_groups` is **compressed KV groups (`floor(tokens / cr)`)**, not always raw tokens:

| Prompt Tokens | Layers 2, 8, 14 (`cr=2`) | Layer 20 (`cr=1`) | `eligible()` with `kMinGroups = 32768u` |
|---:|---:|---:|---|
| 512 | 256 | 512 | OFF on all 4 layers |
| 5,657 | 2,828 | 5,657 | OFF on all 4 layers |
| 32,767 | 16,383 | 32,767 | OFF on all 4 layers |
| 32,768 | 16,384 | 32,768 | ON on layer 20; OFF on layers 2/8/14 (turn on at 65,536 tokens) |
| 409,647 | 204,823 | 409,647 | ON on all 4 layers |

Setting `kMinGroups = 32768u` with `n_groups >= kMinGroups` keeps the `eligible()` signature unchanged and avoids distributing half-rate layers until they actually have `32,768` KV groups to score (`65,536` tokens).

## Diff Stats

Delta vs `cand-c-v4` (`cand_c_v4b_delta_vs_cand_c_v4.patch`, `kernels/runtime/**` only):

```text
 kernels/runtime/src/dist_index.hpp       |  5 +++-
 kernels/runtime/src/dspine2.cpp          |  2 +-
 kernels/runtime/src/engine.cpp           | 10 ++------
 kernels/runtime/src/forward.cpp          |  4 ----
 kernels/runtime/src/runtime_internal.hpp | 41 --------------------------------
 kernels/runtime/tests/test_runtime.cpp   | 31 ++++++++++++------------
 6 files changed, 23 insertions(+), 70 deletions(-)
```

Net change: **-47 LOC**. Zero `control-plane/`, `kernels/hip/`, `kernels/transport/`, or C ABI files touched.

Full overlay vs `b8` (`cand_c_v4b_overlay_vs_b8.patch`):

```text
 38 files changed, 17520 insertions(+), 1039 deletions(-)
```

Note: `cand_c_v4b_overlay_vs_b8.patch` equals `cand-c-v4` + `cand_c_v4b_delta_vs_cand_c_v4.patch` (byte-exact). It does not bundle `cand-c-v3c`'s Rust control-plane fixes so composition stays exact.

## Host Verification Results (CPU 3)

All compilation and tests ran pinned with `nice -n 19 ionice -c 3 taskset -c 3`. Non-ASan binaries ran under `ulimit -v 1048576`.

### Patch Roundtrip, Byte Identity, and Removal Completeness

- `grep -rnE "SuffixStats|suffix_stats|verify_drafts"` on the patched tree: `ZERO_REMAINING`.
- `git diff --check` on `cand-c-v4..cand-c-v4b` and `b8..cand-c-v4b`: exit 0.
- `cand_c_v4b_delta_vs_cand_c_v4.patch` forward and reverse `git apply --check -C3 --whitespace=error` on `b8 + cand-c-v4`: `DELTA_FWD_REV_C3=OK`.
- `cand_c_v4b_overlay_vs_b8.patch` forward and reverse `git apply --check -C3 --whitespace=error` on `b8`: `OVERLAY_FWD_REV_C3=OK`.
- `diff -ruN --exclude=.git` across `(b8 + v4_overlay + v4b_delta)`, `(b8 + v4b_overlay)`, and staging tree: `TREE_EQ_DELTA_OVERLAY=OK`, `TREE_EQ_STAGE=OK`.

### Host Executable Test (`test_cand_c_v4b_host.cpp`)

Compiled against patched headers plus verbatim-extracted `fabric_readiness_signature()` (`engine.cpp`) and `spec_verify_plan()` (`spec.cpp`). Includes C++20 `static_assert` concept checks proving `SeqState::suffix_stats` and `SeqState::verify_drafts` do not exist.

- GCC 16.2.1 (`-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`): PASS.
- Clang 23.1.8 (same flags): PASS (`GCC_CLANG_IDENTICAL=OK`).
- Clang 23.1.8 ASan/UBSan (`-std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`, `detect_leaks=1:halt_on_error=1`): PASS (`ASAN_UBSAN_IDENTICAL=OK`).
- Output:
  - `SIGS hip=1 cp=0: off=0x1b483a38 dist=0x9fbc25a1 mrffn=0xf55f78c3 both=0xc5a4e716` (16/16 distinct across all `(dist_index, multirun_ffn_graphs, hip_graphs, cp_graph)` combinations, matching `cand-c-v4`).
  - `PASS cand_c_v4b_host: LH-DEC20 9-step untrimmed, dist_index>=32768, 16 distinct sigs, parity+coexistence OK`.
- Coverage verified:
  - (a) Exact 9-step `LH-DEC20` `short_solo_edit_greedy` trace (`t=22, 27, 28, 48, 73, 118, 122, 147, 234`): `available_drafts()` and `spec_verify_plan()` stay untrimmed after the 4-gram false positives (`9` steps, `204` verbatim copy tokens emitted). Also confirmed `400K` divergence-adjacent solo widths (`ready=24 -> rows=25`, `ready=45 -> rows=46`) stay untrimmed even when `backed_off()` is true.
  - (b) `dist_idx::eligible()` returns `false` at `0, 1, 512, 513, 2828, 5657, 16384, 32767` and `true` at `32768, 32769, 65536, 204823, 409647` (decode `R >= 3`, prefill `R >= 4`; `false` when disabled, wrong world size/rank, `compact`, `in_graph`, or `R > kMaxBatchRows`).
  - (c) `fabric_readiness_signature()` produces 16 distinct 32-bit values across all 16 combinations.
  - Preserved `index_chunk_step`, `shortlist_selection`, 3-rank `pack_frame`/`validate_chunk_frames` parity, and `MrFfn` coexistence checks.
- Mutation checks:
  - `MUT_THRESHOLD_512=CAUGHT` (`kMinGroups` reverted to `512u`)
  - `MUT_STRICT_GT=CAUGHT` (`n_groups >= kMinGroups` changed to `>`)
  - `MUT_DROP_DIST_INDEX=CAUGHT` (`e.dist_index` dropped from readiness signature)
  - `MUT_DROP_MR_FFN=CAUGHT` (`e.multirun_ffn_graphs` dropped from readiness signature)

### C++20 Syntax Checks (System HIP Headers, 32/32 OK)

Checked `collectives.cpp`, `engine.cpp`, `forward.cpp`, `prefix.cpp`, `dspine2.cpp`, `spec.cpp`, `math.cpp`, and `test_runtime.cpp` (with CMake test defines `-DHM_TEST_BUILD_DIR="/tmp" -DHM_TEST_TOKEN_MAP_PATH="" -DHM_TEST_TARGET_ARCH="gfx1151"`) using `-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -D__HIP_PLATFORM_AMD__`:

- `SYNTAX_g++_T1=0_OK (8/8)`
- `SYNTAX_clang++-23_T1=0_OK (8/8)`
- `SYNTAX_g++_T1=1_OK (8/8)`
- `SYNTAX_clang++-23_T1=1_OK (8/8)`

### Slowdown, Litter, and Privacy Scans

- `perf_redflag_scan.py --files work/cand-c-v4b/cand_c_v4b_delta_vs_cand_c_v4.patch`: **No red flags found (`PERF_RC=0`).**
- `find_litter.py --base HEAD~1` (in staging repo): **Total candidates: 0 (`LITTER_RC=0`).**
- Privacy/PII/path/em-dash scan across added lines of both patches and `test_cand_c_v4b_host.cpp`: **`TOTAL_PRIVACY_HITS=0`.**

## Not Verified Here / Pending Gates

1. **Cross-build and ISA audit (`gfx1151`):** `hipcc` is prohibited here. Cross-building `kernels/runtime/` (with `HM_TIER1_EAGER_FUSIONS=0` and `=1`), running full `ctest` (including `test_runtime`'s updated `test_switches()` and `test_suffix_backoff_a19()`), and running `python3 kernels/tests/audit_isa.py gfx1151` remain pending on an authorized build host.
2. **Real `control-plane/` pairing:** Compose `cand_c_v4b_delta_vs_cand_c_v4.patch` with `cand-c-v3c`'s Rust overlay when producing the combined cluster build, and run Rust checks if combined.
3. **4D live 3-node A/B parity and performance gate:** Verify on hardware that `short_solo_edit_greedy` recovers from `76.18` toward `~91.7 tok/s` and TTFT drops from `4661.14` toward `~4480 ms`, verify `409,647` cold and `409,698` tool-return greedy parity against `stock-b8`, and sweep `16K / 32K / 64K` to refine `kMinGroups` (and decide whether half-rate layers `2/8/14` should switch at `32K` tokens instead of `64K` tokens).
4. **Independent Stage 4 review:** independent reviews must review `cand_c_v4b_delta_vs_cand_c_v4.patch` and `cand_c_v4b_overlay_vs_b8.patch` before any cluster deployment.
