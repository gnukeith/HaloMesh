# Engram Embed Allgather (LH-DEC25): 12.5x Wire Cut Stacked on `cand-c-v4b`

## Summary

This opt-in patch eliminates the `25600`-wide FP32 `allreduce_f32_to_bf16` in `apply_engram` for prefill chunks (`rows >= HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS`, default `64`). Instead of transmitting `102,400 B/row` per rank across the RDMA fabric, each rank replicates the two peer `engram.wkv` shards for Layers 1 and 14 once during `engine_connect_fabric`, allgathers the `2048`-wide BF16 `eng_embed` (`8,192 B/row` TX/rank, **12.5x less wire**), runs the exact same `hm_fp8_ue8m0_gemm_wmma_bf16` kernel for ranks `0, 1, 2`, and sums `((y0 + y1) + y2)` on GPU with bit-exact matching to `rdma_fabric.cpp` and `reduce3.hpp`.

When `HALOMESH_ENGRAM_ALLGATHER_EMBED=0` (default), zero extra GPU RAM is allocated, zero startup RDMA weight exchanges occur, and `apply_engram` follows the exact existing `cand-c-v4b` path.

## Deliverables and SHA-256 Digests

Base commit: `db0143abed1c91c5c69f984f0cd69f7df934949d` (`feat/dspine2-b8`).

| Artifact | SHA-256 |
| --- | --- |
| Input `cand_c_v4b_overlay_vs_b8.patch` | `67dbcdf4fce40740ac11ad202ed177bdf43bc8639bed1a8159ca10de6264cc8a` |
| `engram_allgather_delta_vs_cand_c_v4b.patch` | `11a1a4510a74c614ecf022d35cefd2044ec85d1d913bc0e0b922da72fd511461` |
| `engram_allgather_overlay_vs_b8.patch` | `ce18d09a403aa612ba6af567a2dab1945c699f551ee8025bb4aeb6d64a1b5c68` |
| `test_engram_allgather_host.cpp` | `ce8349b88d9273d45c5050e9a819a86c6dd338b23c78518a693f5d5c5b939093` |

Delta diff stat (`cand-c-v4b` -> final, 8 files, `+445 / -1`):
- `kernels/runtime/src/engram_allgather.hpp` (new, 157 lines)
- `kernels/runtime/src/runtime_internal.hpp` (`+15`)
- `kernels/runtime/src/workspace.cpp` (`+2`)
- `kernels/runtime/src/prefix.cpp` (`+4`)
- `kernels/runtime/src/runtime_ops.hip` (`+57`)
- `kernels/runtime/src/collectives.cpp` (`+51`)
- `kernels/runtime/src/engine.cpp` (`+96 / -1`)
- `kernels/runtime/src/forward.cpp` (`+64`)

## Wire-Traffic Math and Trade-Offs

Per row, per Engram layer, per rank (TX):
- Baseline FP32-to-BF16 allreduce (`PREFILL_RS_BF16_AG` in `kernels/transport/src/rdma_fabric.cpp:3944-3954`):
  - Round 1 (RS, FP32): `2/3 * (25600 * 4) = 68,266.7 B/row`
  - Round 2 (AG, BF16): `2 * (1/3 * 25600 * 2) = 34,133.3 B/row`
  - Total: `102,400 B/row` per rank (`26,214,400 B` for a `256`-row chunk)
- New embed allgather (`HM_RDMA_MODE_ENGRAM_GATHER`):
  - Sends `2048 * 2 = 4,096 B/row` to each of 2 peers = `8,192 B/row` per rank (`2,097,152 B` for a `256`-row chunk)
  - Exact ratio: `102,400 / 8,192 = 12.50x` (`102400 * 2 == 8192 * 25`)

Cluster TX across `409,647` cold prefill tokens (`2` Engram layers, `3` ranks):
- Baseline AR: `409,647 * 2 * 102,400 * 3 = 251,687,116,800 B` (`251.69 GB` decimal)
- Allgather on all rows (`min_rows = 1`): `409,647 * 2 * 8,192 * 3 = 20,134,969,344 B` (`20.13 GB`, saving `231,552,147,456 B` = `231.55 GB`)
- Allgather with default `min_rows = 64` (tail batch of `47` rows stays on AR): `409,600 * 2 * 8,192 * 3 + 47 * 2 * 102,400 * 3 = 20,161,536,000 B` (`20.16 GB`, saving `231,525,580,800 B` = `231.53 GB`)

Local GPU trade-off per `256`-row chunk (derived estimate, not yet measured on target hardware):
- Adds 2 extra `wkv` GEMMs (`+100.4 MiB` weight reads and `+53.69 GFLOP` per chunk, roughly `~1.5-2.0 ms` on Strix Halo at `212 GB/s` / `36.9 TFLOPS` BF16 WMMA from reference docs) plus the two elementwise FP32 accumulation/BF16-pack kernels.
- Saves `24.0 MiB` of TX per rank (`~10.9 ms` at `2.2 GB/s` PCIe Gen3 x4 link estimate) and removes the associated Soft-RoCE `rxe` DRAM bounce traffic.
- One-time startup exchange copies `2 * (52,428,800 + 51,200) = 104,960,000 B` TX per rank in `3 MiB` chunks (`17` weight chunks + `1` scale chunk per layer = `36` `hm_rdma_allgather_bytes` calls). Using `3 MiB` keeps `3 * 3 MiB = 9 MiB` strictly inside the existing `10 MiB` registered `gather_buf` with zero extra host bounce allocation.

## Exact GPU RAM Cost (`HALOMESH_ENGRAM_ALLGATHER_EMBED=1`)

- Static peer weights (`root.eng_wkv_peer_w[2][2]`): `4 * 52,428,800 B = 209,715,200 B` (`200.0 MiB`)
- Static peer scales (`root.eng_wkv_peer_s[2][2]`): `4 * 51,200 B = 204,800 B` (`200.0 KiB`)
- Subtotal static peer `wkv`: `209,920,000 B` (`200.195 MiB`)
- Per-lane activation scratch inside `e.ws` (`workspace.cpp:112-113`):
  - `eng_embed_all`: `3 * 256 * 2048 * 2 = 3,145,728 B` (`3.0 MiB`)
  - `eng_partial_f32`: `256 * 25600 * 4 = 26,214,400 B` (`25.0 MiB`)
  - Subtotal per lane: `29,360,128 B` (`28.0 MiB`)
- Total extra GPU RAM:
  - `pingpong = 0`: `239,280,128 B` (`228.195 MiB`)
  - `pingpong = 1` (default, two concurrent DualPipe lanes): `268,640,256 B` (`256.195 MiB`)
- With `HALOMESH_ENGRAM_ALLGATHER_EMBED=0`: `0 B` extra.

## Verified `rdma_fabric.cpp` / `reduce3.hpp` Bit-Exactness Contract

Read directly from source in this session:
- `kernels/transport/src/rdma_fabric.cpp:1839-1848` (`hm_rdma_f32_to_bf16_rne`):
  - If `value` is NaN (`(u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0`), returns `uint16_t((u >> 16) | 0x0040u)`. It preserves the sign bit and upper payload bits and sets the quiet bit. This differs from `ops::bf16` (`runtime_ops.hip:20-24`), which collapses all NaNs to `0x7fc0`.
  - Otherwise rounds to nearest-even: `u += 0x7fffu + ((u >> 16) & 1u); return uint16_t(u >> 16);`.
- `kernels/transport/src/reduce3.hpp:26-38` (`rank_add` and `scalar_reduce`) and `51-68` (AVX-512 `vaddps` and `pack_rne`):
  - Summation order is strictly left-associative in rank order: `rank_add(rank_add(p[0][i], p[1][i]), p[2][i])`.
  - `rank_add(a, b)` on x86-64 pins operand order with inline `vaddps` (and `a != a ? a + a : a + b` in scalar code):
    - If `a` is NaN (`sNaN` or `qNaN`), returns quieted `a` (`ua | 0x00400000u`), even when `b` is also NaN.
    - Else if `b` is NaN, returns quieted `b` (`ub | 0x00400000u`).
    - Else if `(+Inf) + (-Inf)` or `(-Inf) + (+Inf)`, returns x86 indefinite quiet NaN (`0xffc00000u`).
    - Else returns IEEE-754 RNE `a + b`.
- `kernels/runtime/src/engram_allgather.hpp` implements `rank_add_f32` and `f32_to_bf16_rne_rdma` explicitly so AMDGPU `gfx1151` matches x86-64 `vaddps` even on `+Inf + (-Inf)` and dual-NaN priority cases.
- `kernels/runtime/src/runtime_ops.hip` launches wave32-clean `256`-thread blocks with `float4` loads/stores (and `uint2` 8-byte BF16 stores for `engram_sum_to_bf16`), plus aligned scalar fallbacks.

## DualPipe (`e.pipe`), `cp_capture`, Padding, and Security Proofs

- **Env knobs and fail-closed startup barriers (`engine.cpp`):**
  - `HALOMESH_ENGRAM_ALLGATHER_EMBED` (`0..1`, default `0`) and `HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS` (`1..kMaxRows`, default `64`) are parsed with the existing strict `std::from_chars` `number()` helper.
  - `engram_allgather_embed` is bit 3 of `fabric_preflight_mode(e)`, so an `EMBED=0` vs `EMBED=1` mismatch fails immediately at the preflight barrier with `HM_ENGINE_E_PROTOCOL` before weight exchange begins.
  - Both `engram_allgather_embed` and `engram_allgather_min_rows` are included in `fabric_readiness_signature(e)`, so mismatched thresholds fail closed with `HM_ENGINE_E_PROTOCOL`.
  - `init_lanes(e)` copies both options to `e.lane_b`. Peer weight/scale pointers are read from `root = e.owner ? *e.owner : e` in `apply_engram` so `lane_b` cannot hold stale pointers.
  - In `apply_engram`, if `root.engram_allgather_embed && !e.cp_capture() && !ag_ready`, it fails closed with `HM_ENGINE_E_LOAD` (no silent fallback to allreduce).
- **DualPipe safety (`e.pipe != nullptr`):**
  - Both `eng_embed_all` and `eng_partial_f32` are allocated via `scratch(...)` in `workspace.cpp`, giving Lane A and Lane B disjoint GPU buffers, matching their disjoint `e.gather_buf` halves, `eng_embed`, `tmp_f32`, `eng_kv_bf16`, and `PipeSignals`.
  - Under `e.pipe != nullptr`, `allgather_engram_embed` reuses `post_transfer(e, local_dev, nullptr, g.bytes[r], 0, 0, 0, g)` (the same async path used by `allgather_columns` in `collectives.cpp:547-565`). On each lane's stream: `hipMemcpyAsync(gather_buf + off[r], eng_embed, D2D)` -> `signal_seq(f.produced, ticket)` -> RDMA worker runs `gather_bytes` and writes `f.done = ticket` (release) -> `k_wait_flag(f.done, ticket)` (system-scope acquire) -> `hipMemcpyAsync(eng_embed_all, gather_buf, 3 * slice, D2D)`. Because the next collective on that lane cannot emit `signal_seq` until the previous `hipMemcpyAsync` from `gather_buf` completes, `gather_buf` has no read/write race.
  - All 3 ranks receive the exact same broadcast `StepPlan` and execute the same `target_stage` / `apply_engram` chunk sequence per lane, so `PipeTurns` stays locked across ranks with zero deadlock.
- **Mixed chunk transitions and `padded_projection`:**
  - If an earlier chunk in the same `apply_engram` call ran with `cnt < min_rows` and `overlap == true`, entering the AG path first calls `drain_reduction(e)`, runs `gate(r0 - previous, previous)`, and resets `previous = 0` before calling `allgather_engram_embed` or overwriting `eng_kv_bf16`.
  - When `tile.launch(cnt, true) != cnt` (for instance `min_rows = 1`, `cnt = 17`, `original = 100` -> `launch = 65`), each rank runs `padded_projection` with the exact same `launch` width as baseline.
- **`cp_capture` guard:**
  - `engram_ag::eligible` rejects `cp_capture == true`, and the `!ag_ready` fail-closed guard skips `cp_capture`, keeping graph capture strictly on the existing path.
- **`kCmdRevoke` security scrub (`prefix.cpp`):**
  - `eng_embed_all` and `eng_partial_f32` sit right after `eng_kv_bf16` in `workspace.cpp`, strictly inside the `[e.gate_ids, e.gate_bias_buf)` range zeroed by `zero_span` on `kCmdRevoke` in arena mode, and are also added to `scrub_lane_scratch` for the non-arena fallback.
  - Both are zeroed and freed in `workspace_free` (`engine.cpp:482-483`).
  - Static model weights `eng_wkv_peer_w[2][2]` and `eng_wkv_peer_s[2][2]` are freed in `workspace_free` and intentionally NOT zeroed on `kCmdRevoke`.

## Verification Results (CPU 7, zero `hipcc`)

All commands ran pinned to CPU 7 (`taskset -c 7`).

1. **Host C++ tests (`test_engram_allgather_host.cpp`):**
   - `g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`: `PASS: 624791 checks passed`
   - `clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=undefined -fno-sanitize-recover=all`: `PASS: 624791 checks passed`
   - `g++` linked against real `kernels/transport/src/reduce3.hpp` (`AVX-512=1`): `INFO: verified 210648 triples against real reduce3.hpp (AVX-512=1)` -> `PASS: 1046087 checks passed`
   - `clang++ -fsanitize=undefined` linked against real `kernels/transport/src/reduce3.hpp` (`AVX-512=1`): `INFO: verified 210648 triples against real reduce3.hpp (AVX-512=1)` -> `PASS: 1046087 checks passed`
2. **Mutation negative controls (each exited non-zero):**
   - `reverse_rank_order` -> killed (`FAIL line 177: got_b == ref_b`)
   - `wrong_inf_indef_sign` -> killed (`FAIL line 174: f32_bits(got_f) == f32_bits(ref_f)`)
   - `canon_nan_0x7fc0` -> killed (`FAIL line 118: f32_to_bf16_rne_rdma(f) == ref_rdma_f32_to_bf16_rne(f)`)
   - `truncate_last_wkv_chunk` -> killed (`FAIL line 257: n_chunks == expected_chunks`)
3. **Patch algebra (`git apply -C3 --whitespace=error` forward and reverse):**
   - `b8 + cand_c_v4b_overlay_vs_b8.patch + engram_allgather_delta_vs_cand_c_v4b.patch` matches `b8 + engram_allgather_overlay_vs_b8.patch` byte-for-byte (`diff -ruN --exclude=.git` returned empty, exit `0`).
   - Reverse delta check and re-apply check both passed with `--whitespace=error`.
4. **Slowdown scan (`perf_redflag_scan.py --base cand-c-v4b`):** 10 hits (all in `engine.cpp`, all justified):
   - `HOST_SYNC` x2 (`engine.cpp:1013`, `1025`): Justified, inside one-time startup `exchange_wkv_tensor` called only during `engine_connect_fabric` when `HALOMESH_ENGRAM_ALLGATHER_EMBED=1`.
   - `ALLOC_IN_PATH` x6 (`engine.cpp:612`, `616`, `1050-1053`): Justified, one-time startup `hipMalloc` and teardown `hipFree` of static peer `wkv` weights/scales.
   - `REMOVED_FAST_PATH` x1 (`engine.cpp:1122`): False positive, edited `fabric_readiness_signature` list to include the two new opt-in fields.
   - `LOGGING_IN_PATH` x1 (`engine.cpp:1385`): Justified, one-time startup error `fprintf` inside `engine_connect_fabric` (matching `setup_engram` directly above it).
5. **Litter and privacy scans:**
   - `find_litter.py --base cand-c-v4b`: `Total candidates: 0`.
   - Privacy grep across both patches and test file: clean (zero `/home/`, usernames, emails, private IPs, tokens, or agent trailers).

## Not Verified Here (Required Before Cluster Push)

- `hipcc --offload-arch=gfx1151` cross-compile of the patched runtime (banned in this task). Specifically note that `k_engram_accum_f32_v4` and `k_engram_sum_to_bf16_v4` use `float4` and `uint2` (both already used elsewhere in `kernels/`), and `test_runtime` / `test_vision_*` must be built and passed on the build machine.
- On-hardware `gfx1151` bit-exactness of `hm_fp8_ue8m0_gemm_wmma_bf16` + `engram_accum_f32` + `engram_sum_to_bf16` against baseline `allreduce_f32_to_bf16` (`EMBED=0` vs `EMBED=1`, both greedy and sampled parity).
- Four-dimensional A/B benchmark gate (TTFT cold/warm/queued, decode tok/s + ITL p99, cold prefill tok/s, lossless parity) and independent pre-deploy review gate.
