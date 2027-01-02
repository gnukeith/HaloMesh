# A31 / A33 Priority #1: Lossless 3-Way Rank-Distributed Index Query Ownership

Opt-in (`HALOMESH_DIST_INDEX=1`, default `0`) 3-way rank-distributed ownership for dense index scoring on DeepSeek layers `2, 8, 14` (half-rate, `2,052` B/row) and layer `20` (full-rate with candidate blocks, `10,244` B/row), stacked cleanly on Candidate A v2 (`db0143abed1c91c5c69f984f0cd69f7df934949d` + `cand_a_v2_overlay_vs_b8.patch`).

## Deliverables and SHA-256 Digests

| Artifact | SHA-256 | Notes |
|---|---|---|
| Base patch: `cand_a_v2_overlay_vs_b8.patch` | `3fd287f12ba95630f7809ae304c1d7761888a71e80c0b2bbe0285eef551508ac` | Verified input digest |
| `work/a31-dist-index-patch/a31_dist_index_delta_vs_cand_a_v2.patch` | `139cc4ef27caa6be568207b86634a6bcde32e228ba9feaad849fe72a5a39409c` | 7 files, +593 / -35 lines |
| `work/a31-dist-index-patch/a31_dist_index_overlay_vs_b8.patch` | `58fa1365898f425a47b4fd82c2ecaa636e76ba38cb217bcd9fdef2727efa6712` | Full overlay vs `db0143ab` |
| `work/a31-dist-index-patch/test_a31_dist_index_host.cpp` | `9053ab8b78d60e9b65f890a989cbdc91c832d7ee0127e0074b915e2550783bb9` | Standalone CPU host suite |

Modified/added files in delta patch:
- `kernels/runtime/src/dist_index.hpp` (new, 282 lines, pure C++20 single source of truth)
- `kernels/runtime/src/collectives.cpp` (+86 lines: `static_assert` ABI bindings, `post_host_gather`, `allgather_index_chunk`)
- `kernels/runtime/src/forward.cpp` (+206 / -35 lines: `index_queries_chunk`, `index_queries_dist`, call-site gating)
- `kernels/runtime/src/engine.cpp` (+10 / -2 lines: `HALOMESH_DIST_INDEX` parsing, `fabric_readiness_signature`, `init_lanes` preallocation, `scrub_host_staging`)
- `kernels/runtime/src/prefix.cpp` (+1 line: fence stream on revoke when `dist_idx_buf` has capacity)
- `kernels/runtime/src/runtime_internal.hpp` (+6 lines: `dist_index`, `dist_idx_buf`, `allgather_index_chunk` declaration)
- `kernels/runtime/tests/test_runtime.cpp` (+6 / -2 lines: add `HALOMESH_DIST_INDEX` to `test_switches()`, default off)

No `.hip` kernels, transport C ABI, or control-plane files were modified.

## Projected Gains (from A31 / A33, Unmeasured on Target Silicon)

- 409,600-token cold prefill (DeepSeek): up to `65.7 s` saved (A33 mixed-slow budget; A31 modeled `47.3-48.8 s` net after wire across chunk sizes `512..8192`).
- 8-stream 400K decode (`M=9 x 8 = 72`): `16.73-17.15 ms/step` saved.
- 1-stream 400K decode (`M=9`): `1.81-2.09 ms/step` saved.
- Target silicon timings, DRAM counters, and full-model logit parity remain unmeasured (CPU-only task). Mistral 5 Flash has no execution baseline in `db0143ab`, so only DeepSeek layouts are implemented here.

## Crossover Gate, Opt-In, and Readiness Signature

- Gated by `HALOMESH_DIST_INDEX=1` (strict `0` or `1`, default `0`).
- Included in `fabric_readiness_signature()` (`engine.cpp`), so any rank mismatch fails `hm_engine_connect_fabric` with `HM_ENGINE_E_PROTOCOL` before serving.
- Activation predicate (`dist_idx::eligible`): `enabled && world_size == 3 && rank < 3 && !compact && !in_graph && n_groups > 512 && total_rows >= min_rows && total_rows <= 8192`.
  - Decode (`kind != 1`): `min_rows = 3` (A31 DeepSeek crossover is `R = 3` across MF/MS/HF/HS at 400K and 512K).
  - Cold prefill (`any kind == 1`): `min_rows = 4` (A31 DeepSeek worst-case MS crossover at 400K is `R = 4`; MF/HF/HS are `R = 3`).
- Row partition matches `a31::boundary(R, i) = (R / 3) * i + min(i, R % 3)`. Rank `i` owns `[b(i), b(i+1))`, covering `[0, R)` disjointly with max imbalance 1 row and zero idle ranks for `R in [3, 32]`. Compared with 16-row tile boundaries at `R = 4096`, at most 2 tiles out of 256 split across rank boundaries.

## Layer-by-Layer Index Audit (`forward.cpp`, `runtime_ops.hip`, `kernels/hip/index.hip`)

| Layers | Compression | Type | Index outputs written | Distributed? | Downstream consumers & parity proof |
|---|---:|---|---|---|---|
| `2, 8, 14` | `cr = 2` | Dense (`half`) | `e.topk_pos` (512 `u32`, ascending, pad `UINT32_MAX`); ephemeral `sel.blocks` in `e.tmp_f32` (never read after `select`) | Yes (when eligible) | Layers `2..7`, `8..13`, `14..19` read `e.topk_pos`. Every rank receives identical validated 512 `u32` IDs for all `R` rows; own rows remain on GPU. |
| `20` | `cr = 1` | Dense (`layer20`) | `e.topk_pos` (512 `u32`) + `e.cand_ids` (2048 `u32` blocks, newest reachable block pinned, pad `UINT32_MAX`) | Yes (when eligible) | Layers `20..23` read `e.topk_pos`. Layers `24, 28, 32, 36` read `e.cand_ids`. Every rank holds identical validated tokens and candidate blocks for all `R` rows. |
| `24, 28, 32, 36` | `cr = 1` | Compact (`compact = true`) | `e.topk_pos` (512 `u32` absolute token IDs) from `min(n, 16384)` keys via layer-20 `e.cand_ids` | No (kept local) | Layers `24..39`, plus DFly/DSpine2 picks (`multi_picks`, `dfly_topk_save`, `dfly_prev_topk`, prefix capture). Reads identical layer-20 `e.cand_ids`. |
| Any with `n <= 512` | `1` or `2` | Identity | `ops::fill_identity_topk` writes exact identity `topk_pos` and (L20) `cand_ids` | No | Identical across all 3 ranks with zero scoring or RDMA. |
| Captured HIP graph | `1` or `2` | Graph (`graph == true`) | `index_queries` is never called (`long_attn && (idx_src || kv_src)` returns `HM_ENGINE_E_PROTOCOL`); `in_graph || root.cp_capture()` also blocks activation | No | Eager only. |

Kernel invariance notes (`kernels/hip/index.hip`):
- `hm_index_iu8_with_maxima` always calls `index_tile<4|8|16, false, true, MinWaves>` (never `index_iu8`, even at `m == 1`). All three specializations execute identical IU8 WMMA dot groups, per-group scale products, `fmaxf(sum, 0) * weight`, `exchange<16>`, `partial[1] + partial[0]`, and `emitted_key`.
- `hm_select_tiled_with_maxima` switches between `select_local` and `select_pass` by `(m, n)`, both implementing the exact same radix cutoff on `score_key(logit)` (canonicalizing signed zero, excluding `-INFINITY`, rejecting `NaN`/`+INFINITY`), strictly ascending tie-breaking, newest-block pin, and `UINT32_MAX` padding.
- Causal lengths `(abs_pos + 1) / cr` are preserved identically per row on all 3 ranks; no rank shares partial scores.

## RDMA Staging Byte Accounting (`kGatherBytes` = `10,485,760` B)

- `kGatherBytes = 4096 * 1280 * 2 = 10,485,760` B (10 MiB per lane, disjoint between Lane A and Lane B).
- `kRdmaMaxPayload = 4096 * 5120 * 4 = 83,886,080` B (80 MiB = `HM_RDMA_MAX_PAYLOAD_BYTES`).
- Balanced chunking caps rows per rank per sub-exchange so all 3 ranks send in parallel and total bytes never exceed `kGatherBytes`:
  - `half` (`513` words = `2,052` B/row): `max_total = 5,110`, `per_rank_cap = 1,703` (`1,703 * 3 * 2,052 = 10,483,668` B <= `10,485,760` B).
  - `layer20` (`2,561` words = `10,244` B/row): `max_total = 1,023`, `per_rank_cap = 341` (`341 * 3 * 10,244 = 10,479,612` B <= `10,485,760` B).
- Empty trailing slice (e.g., `R = 1024`, `layer20`, chunk 1: owners `1, 0, 0`) still sends one 4-byte `u32` status word so errors propagate from every rank.
- Host staging `dist_idx_buf`: `2 * 341 * 2560 = 1,745,920` `u32` (`6,983,680` B, ~6.66 MiB per lane), allocated in `init_lanes` only when `HALOMESH_DIST_INDEX=1` (0 B when default `0`), fenced in `prefix.cpp` and scrubbed via `scrub_host_vec` in `engine.cpp::scrub_host_staging`.

| Shape | `R` | Owners `(r0, r1, r2)` | Chunks | Max chunk bytes (sum of 3 ranks) |
|---|---:|---|---:|---:|
| `half` | `9` | `3, 3, 3` | `1` | `18,468` |
| `half` | `72` | `24, 24, 24` | `1` | `147,744` |
| `half` | `512` | `171, 171, 170` | `1` | `1,050,624` |
| `half` | `4096` | `1366, 1365, 1365` | `1` | `8,404,992` |
| `half` | `8192` | `2731, 2731, 2730` | `2` | `10,483,668` |
| `layer20` | `9` | `3, 3, 3` | `1` | `92,196` |
| `layer20` | `72` | `24, 24, 24` | `1` | `737,568` |
| `layer20` | `512` | `171, 171, 170` | `1` | `5,244,928` |
| `layer20` | `1024` | `342, 341, 341` | `2` | `10,479,612` (chunk 1: `10,252`) |
| `layer20` | `4096` | `1366, 1365, 1365` | `5` | `10,479,612` |
| `layer20` | `8192` | `2731, 2731, 2730` | `9` | `10,479,612` |

`hm_rdma_allgather_bytes` validates disjointness, bounds, and `max_payload_bytes`, and `hm_rdma_stripe_plan` supports arbitrary non-64-byte-aligned lengths. DualPipe (`e.pipe != nullptr`) submits host-staged `RawGather` through `pipe.turns` + `e.worker` via `post_host_gather`, preventing any race on `hm_rdma_engine_t` and reusing `lane.gather_buf` (disjoint between Lane A and Lane B).

## Error Handling and Zero Silent Fallbacks

- Every rank checks `seq.pages` for all touched slots up to `max_len[slot]` (including non-owned rows) before scoring; a missing/invalid page sets `kStatusBadPage`, skips scoring, and sends a poisoned frame so all 3 ranks abort cleanly without hanging.
- Sticky `device_error` is read without clearing: `HM_OK (0) -> 0`, `HM_NONFINITE (3) -> kStatusNonfinite (1)`, `HM_INVALID_ARGUMENT (1) -> kStatusBadPage (2)`, any other nonzero code -> `kStatusProtocol (4)` with `fatal = true` and `fabric_fatal` latched.
- `validate_chunk_frames` checks all 3 ranks' status words, byte offsets/lengths, alignment, lengths `<= HM_CONTEXT_MAX`, strict ascending order, range bounds, `UINT32_MAX` padding, and layer-20 newest-block pin before copying any peer slice. On any nonzero status, peer buffers remain untouched, zero H2D copies are issued, and `forward.cpp` aborts the step with `HM_ENGINE_E_HIP` (and latches `fabric_fatal` on fatal/protocol/transport errors).
- No TCP fallback, no silent fallback to replicated scoring on runtime failure.

## Host Verification Results (CPU 9, `nice -n 19 ionice -c 3 taskset -c 9`)

- Host test (`test_a31_dist_index_host.cpp`, directly including `kernels/runtime/src/dist_index.hpp` and A31's `dist_index_spec.hpp`):
  - `g++` 16.2.1 (`-std=c++20 -O2 -D_GLIBCXX_ASSERTIONS -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror`): `PASS a31_dist_index_host: 2 shapes x 15 batches + boundaries + faults + sig`
  - `clang++` 23.1.8 (same flags): `PASS` (byte-identical stdout)
  - `clang++` 23.1.8 (`-fsanitize=address,undefined -fno-sanitize-recover=all`): `PASS` (byte-identical stdout, zero sanitizer diagnostics)
  - Batches covered: `R in {1, 2, 3, 4, 8, 9, 16, 36, 64, 72, 128, 512, 1024, 4096, 8192}` x `{half, layer20}`, full-sort + `a31::select` oracle on `R <= 128` plus boundary lengths `{0, 1, 7, 8, 9, 511, 512, 513, 2047, 2048, 2049, 4097, 16385}` and long contexts `{409600, 524288}`. Zero bit differences on tokens, blocks, padding, ties, signed zeros, and pins.
  - Mutation checks (6/6 caught, exit 134): `drop_owner_slice`, `corrupt_winner`, `wrong_world`, `bad_sig`, `drop_status`, `wrong_pin`. (Note: `wrong_pin` uses `last_blk - 1` which stays strictly ascending and in bounds so only the pin check detects it.)
- Full syntax checks (`-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -D__HIP_PLATFORM_AMD__ -DHM_TIER1_EAGER_FUSIONS=0 -fsyntax-only`) under both `g++` and `clang++`:
  - `collectives.cpp`: PASS (GCC + Clang)
  - `engine.cpp`: PASS (GCC + Clang)
  - `forward.cpp`: PASS (GCC + Clang)
  - `prefix.cpp`: PASS (GCC + Clang)
  - `test_runtime.cpp` (with `-DHM_TEST_TARGET_ARCH="gfx1151" -DHM_TEST_BUILD_DIR="/tmp" -DHM_TEST_TOKEN_MAP_PATH="/dev/null"`): PASS (GCC + Clang)
- Patch integrity:
  - `git apply --check -C3 --whitespace=error` passed forward and reverse for both `a31_dist_index_delta_vs_cand_a_v2.patch` (on Candidate A v2) and `a31_dist_index_overlay_vs_b8.patch` (on `db0143ab`).
  - `diff -ruN` confirmed `b8 + cand_a_v2 + delta == b8 + overlay` byte-for-byte.
- Scans:
  - `perf_redflag_scan.py`: 3 `HIGH` (`HOST_SYNC`), 2 `CHECK` (`LOGGING_IN_PATH`).
    - All 3 `HOST_SYNC` hits in `forward.cpp::index_queries_dist`: **Justified** (hit 1 waits for scoring kernels + reads sticky `device_error` + ensures `gather_buf` is idle; hit 2 waits for D2H copy of owned rows before CPU `pack_frame`; hit 3 runs only when `c + 1 < n_chunks`, i.e., `layer20` with `R > 1023` or `half` with `R > 5110`, before reusing `dist_idx_buf` and `gather_buf`).
    - `LOGGING_IN_PATH` in `forward.cpp`: **Justified** (error-abort path only, never runs on healthy steps).
    - `LOGGING_IN_PATH` in `test_a31_dist_index_host.cpp`: **Justified** (standalone host test summary line).
  - `ml_redflag_scan.py`: 0 hits.
  - PII / em-dash scan: 0 hits.

## Limitations and Cross-Build / Hardware Verification Plan

Not verified in this CPU-only task:
- `hipcc` compilation and linking (`libhalomesh_runtime.so`, `runtime_tests`) were not run.
- `test_runtime.cpp::test_switches()` was syntax-checked, not linked/executed.
- `fabric_readiness_signature()` in `engine.cpp` was mirrored in the host test rather than linked directly (requires HIP/RDMA/OpenSSL/libibverbs).
- Multi-node RDMA latency, DualPipe interleaving on real hardware, full-model logits, greedy tokens, and sampled distributions remain unmeasured.

Pre-deploy gate before any cluster push (dev machine first, zero compiling on compute nodes):
1. Apply `a31_dist_index_overlay_vs_b8.patch` to a clean `db0143ab` checkout on the build machine, cross-compile `libhalomesh_runtime.so` and `runtime_tests` targeting the cluster GPU arch (`-O3 -DNDEBUG -Wall -Wextra -Werror`), and run `runtime_tests` (verifying `test_switches` and `test_batched_gather`).
2. Obtain independent non-author review plus ISA/static audit of the built artifacts.
3. On the 3-node cluster, verify connect-time rejection when one rank sets `HALOMESH_DIST_INDEX=1` and two set `0` (`HM_ENGINE_E_PROTOCOL`).
4. Run `runtime_tests --fabric-parity` with `HALOMESH_DIST_INDEX=0` vs `HALOMESH_DIST_INDEX=1` across cold prefill (`257, 4096, 8192, 65536, 409600`), warm prefix hits, solo decode (`M=9`), and 8-stream decode (`M=9x8=72`). Require bit-exact `topk_pos`, `cand_ids`, KV, FP32 logits, greedy tokens, and seeded sampled distributions.
5. Track all four dimensions with interleaved A/B runs (median and 95% CI, N >= 5): cold/warm/queued TTFT, solo/aggregate/min-stream decode tok/s and ITL p99, short-through-long cold prefill tok/s, and lossless parity. Test fault injection (`bad_page`, `nonfinite`, mid-step rank abort) to verify clean coordinated abort with zero hang.
6. Rollback: set `HALOMESH_DIST_INDEX=0` (default) and restart ranks, or redeploy approved Candidate A v2 (`3fd287f1...`).
