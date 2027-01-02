# LDU-REV-CANDC6: Stage 4 Pre-Deploy Review (Reviewer B)

## Verdict: **APPROVE**

No blocking correctness, races, deadlocks, cleanup leaks, or ISA/build regressions found. Three non-blocking notes below (stale lab REPORT.md hashes, min_rows preflight ordering, and the expected next hw-run parity/AB gate).

## Pinned Artifact Evidence (start and end hashes match)

| Artifact | SHA-256 | Perms |
|---|---|---|
| Base repo HEAD | `db0143abed1c91c5c69f984f0cd69f7df934949d` (clean) | n/a |
| v4b overlay patch | `67dbcdf4...6264cc8a` | 644 |
| v6 delta vs v4b | `abe1d349...987c0383` | 644 |
| v6 overlay vs b8 | `f65a07d5...b2b7e3a` (== cross `overlay.patch`) | 644 |
| host test | `ce8349b8...f5c5b939093` | 644 |
| runtime `.so` | `b3f3bee1...19030fc7` | **0555** |
| kernels `.so` | `eda081b9...058f81606` (byte-identical to v4b kernels `.so`) | **0555** |

`artifacts.sha256`: 5/5 OK. `sources.sha256`: 458/458 source files match `cand-c-v6-cross/src`. No file under `cand-c-v6-cross/` or `lab/engram-allgather/` is newer than 03:27 (zero writes by this review).

### Patch algebra and drift
- Rebuilt base + `v4b` + `delta` in `/tmp`: byte-identical to base + `overlay` and to `cand-c-v6-cross/src/` (`diff -rq` clean).
- Delta touches exactly 8 files, `+446 / -1`: `collectives.cpp +51`, `engine.cpp +96/-1`, `engram_allgather.hpp +157`, `forward.cpp +65`, `prefix.cpp +4`, `runtime_internal.hpp +15`, `runtime_ops.hip +57`, `workspace.cpp +2`.
- Frozen dirs vs `cand-c-v4b`: 0 drift in `control-plane/`, `kernels/hip/`, `kernels/include/`, `kernels/transport/`.
- Full `nm -D` (type + name, including imports) identical to v4b: runtime 300 entries (22 exports), kernels 80 entries.
- Build flags from `CMakeCache.txt` / `build.make`: Release, `--offload-arch=gfx1151 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off`, same `HM_TIER1_EAGER_FUSIONS=1` config as v4b.

## Required Checks (CPU 6)

### 1. Independent `audit_isa.py -v gfx1151` on `/tmp` copies (ROCm LLVM `/usr/lib64/rocm/llvm/bin`)
Exit 0.
- `libhalomesh_runtime.so`: `{'kernels': 1069, 'images': 7, 'wmma': 2104, 'bpermute': 5028, 'bfi': 2375}`, wave32, 0 spills, 0 scratch, 0 FP64.
- `libhalomesh_kernels.so`: 829 kernels (subsumed by runtime link), 0 spills/scratch/FP64.
- New kernels (VGPR/SGPR/LDS): `k_engram_accum_f32_v4` 14/8/0, `k_engram_accum_f32` 6/8/0, `k_engram_sum_to_bf16_v4` 12/10/0, `k_engram_sum_to_bf16` 8/10/0. Matches 14/6/12/8 VGPR, 0 LDS.

### 2. Host tests
- `g++ -std=c++20 -O2 -Wall -Wextra -Werror` standalone: **PASS 624,791 checks**.
- `clang++ ... -fsanitize=undefined -fno-sanitize-recover=all` standalone: **PASS 624,791 checks**.
- Linked with real `reduce3.hpp` (AVX-512=1): **g++ PASS 1,046,087 checks**, **clang++ UBSan PASS 1,046,087 checks**, 210,648 triples bit-exact against real scalar+AVX512 reducers. Needed a 4-line `extern "C"` shim for `hm_rdma_f32_to_bf16_rne`, byte-for-byte mirror of `rdma_fabric.cpp:1839-1848`.

### 3. Delta audit (`+446/-1`)
- **Startup peer wkv replication**: `exchange_wkv_tensor` uses 3 MiB chunks, 17 weight + 1 scale per layer x 2 layers = 36 `hm_rdma_allgather_bytes` calls. `3*3 MiB = 9 MiB <= 10 MiB kGatherBytes` (static_assert). Local chunk copy + `hipStreamSynchronize` before RDMA, peer copies stream-ordered, final sync. Peer buffers are zero-initialized pointers, partial `hipMalloc` failure frees local pair, stored buffers freed in `workspace_free` (normal teardown and failed-connect teardown both reach it; wedged-teardown retains by design).
- **DualPipe (`e.pipe`)**: `workspace.cpp` `scratch(...)` allocates `eng_embed_all` (3 MiB) and `eng_partial_f32` (25 MiB) per lane with `shift=one`; pointers disjoint (A base, B base+one), `init_lanes` copies both flags. `allgather_engram_embed` reuses the same `post_transfer` turn path as `gather_columns` (1 turn per chunk, identical to baseline 1 `reduce` transfer per chunk); `wait_flag(done)` precedes D2D copy on the same stream; worker serializes via `drain_pipe`. `g_stream` is `thread_local`.
- **`previous` ping-pong transition**: entering AG with `previous != 0` calls `drain_reduction`, `gate(r0-previous, previous)`, then resets `previous=0`; AG gate/sum kernels are stream-ordered before reuse of `eng_kv_bf16`. AG chunk -> baseline overlap transition keeps `previous=0` and relies on same-stream ordering, same as baseline.
- **`slot >= 2u` fail-closed**: `peer_slot` returns `UINT32_MAX` for invalid rank/self; `apply_engram` checks `slot >= 2u -> HM_ENGINE_E_INVALID` before indexing `[layer][slot]`. `peer_rank_from_slot` invalid rank checked `r >= HM_RDMA_WORLD_SIZE` in exchange loop.
- **kCmdRevoke scrub**: arena layout puts `eng_embed_all`/`eng_partial_f32` between `gate_ids` and `gate_bias_buf`, covered by `zero_span(e.gate_ids, e.gate_bias_buf)`; non-arena fallback `scrub_lane_scratch` adds both (lines 588-591). Zero-byte regions set pointers null (`region`), and `zero_dev`/`uniq` are null-safe, so `EMBED=0` cannot over-zero.
- **Heterogeneous ranks**: `engram_allgather_embed` is bit 3 of `fabric_preflight_mode` (rejects flag mismatch before any exchange); both `embed` and `min_rows` are in `fabric_readiness_signature`. `runtime_options` strict `from_chars`, `min_rows` 1..kMaxRows.
- **Bit exactness**: `rank_add_f32` handles NaN priority (quieted first), `+Inf + -Inf` x86 indefinite `0xffc00000`, else RNE; `f32_to_bf16_rne_rdma` matches NaN sign/payload + `0x0040` and bias `0x7fff+lsb`; order is `((y0+y1)+y2)`. Validated against real `reduce3.hpp` including scalar tail.
- **Fallback/fail-closed**: `ag_ready` requires root embed flag, world==3, rank<3, lane scratch, and all 4 peer pointers; `embed && !cp_capture && !ag_ready` returns `HM_ENGINE_E_LOAD` (no silent AR fallback). `eligible` rejects `cp_capture`, invalid world/rank/rows. When flag off, zero extra RAM, zero startup exchange, only one short-circuited bool per apply_engram.
- **Padded path**: `min_rows=1, cnt=17, original=100` gives `launch=65`, same `padded_projection` shape/scratch (`moe_grouped_scratch`, per-lane) as baseline; padded rows zeroed, only `live` rows copied out.

### 4. Binary hygiene
- `ldd`: only expected HIP/ibverbs/OpenSSL/std libs; no RPATH/RUNPATH; SONAME set; `.comment` GCC 16.2.1 + clang 22 ROCm.
- `strings`: zero hits for `/home/`, `user`, `secret`, `password`, `api_key`, tokens/keys in both `.so`s; new env knobs present exactly `HALOMESH_ENGRAM_ALLGATHER_EMBED`, `HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS`.
- Producer build log (`cand-c-v6-cross.log`): 10/10 CTest pass; not rerun here (no GPU/hw-runs).

## Findings (non-blocking)

1. **Should fix (docs):** `lab/engram-allgather/REPORT.md:16-17` lists stale hashes (`delta 11a1a451...`, `overlay ce18d09a...`) and `+445/-1`; current pinned files are `abe1d349...` / `f65a07d5...` and `+446/-1` (`artifacts.sha256` and cross `overlay.patch` are correct). The built binary still matches the current source tree, so this is report drift only.
2. **Nit (startup fail-fast):** `engram_allgather_min_rows` is in `fabric_readiness_signature` but not `fabric_preflight_mode`. A rank with mismatched `min_rows` completes the 36-chunk 200 MiB peer exchange before the readiness barrier rejects it. Also `MIN_ROWS > 256` is accepted (up to `kMaxRows`) and silently disables AG while still paying the peer RAM/startup exchange. Fine for correctness, cheap to tighten.
3. **Residual validation gap (expected, not a blocker):** no gfx1151 end-to-end parity or ABBA tok/s/TTFT numbers for `EMBED=1` in this review (GPU forbidden here). Arithmetic/ISA is proven; cluster `--fabric-parity` + matched-power ABBA on the 3 nodes is still the gate before claiming the 12.5x wire cut translates to wall time. REPORT.md already labels the local GEMM/latency trade as derived estimate.

## Cleanup
Removed `/tmp/rev-candc6-sec` and `/tmp/rev-candc6-alg`; worktree contains only this report under untracked `work/review-candc6-sec/REPORT.md`.
