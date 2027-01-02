# DeepSeek V4.1 Candidate C Integration Plan and `halomesh_kernel_bench` Safe A/B Audit

Pinned read-only inputs: base commit `db0143abed1c91c5c69f984f0cd69f7df934949d` (`b8`), `eval11` delta, `b8` Tier-0 patch, Candidate A v2 patches, Candidate B v2 (`LH-DEC8`) patches, and study reports for `A04`, `A09`, `A15`, `A16`, `A19`, and `A24`. No `ssh`, `scp`, `hipcc`, GPU access, model weights, or `hw-runs/` paths were used.

## Executive Summary

1. **Part 1 (`halomesh_kernel_bench` audit):** Only **two** CLI modes stay under the 512 MiB unified-memory cap: `--grouped-check` (`1.67 MiB` GPU `hipMalloc`, `1.69 MiB` host, `~3.36 MiB` total) and `--v16b-check` (`176.31 MiB` GPU peak, `233.97 MiB` unified `dev + host` peak). Every other mode runs `grouped_bench` (`2,711` to `2,745 MiB` GPU + `2,426` to `2,540 MiB` host = **`5.14` to `5.29 GiB` direct**, not `9.4 GB`; see breakdown below) and is **`UNSAFE_LIVE_WORKER`**.
   - **Critical caveat:** Both `--grouped-check` and `--v16b-check` pass a non-null `gate` pointer (`&samples`) into `Bench` and return `{"correct": true}` without printing `samples` (`kernels/hip/halomesh_kernel_bench.hip:133-136,473-480`). They provide binary parity and process wall time today, not per-kernel `median_ms`.
   - **Coverage caveat:** `--v16b-check` directly exercises the `TopK=6` refactor (`hm_topk6_dedup_schedule`) and `select_scores`, while **missing** the new `cand-a-v2` `select_scores` heuristic flip (`m in {5, 8}` at `n = 65536`) and the new `hm_topk3_dedup_schedule*` ABI.
2. **Part 2 (Candidate C composition):** Only `cand-a-v2` and `LH-DEC8` (`cand-b-v2`) currently have patch files on disk. `LH-DEC9` (`A16`, `A19`), `LH-A15`, `A23` (`A04`; its `lab/a23-adaptive-400k-chunking/` folder is currently empty), and `A09`/`LD-DEC7` are verified specs/models awaiting patch extraction. Applying in order **A v2 -> B v2 (`LH-DEC8`) -> `A16` -> `A19` -> `LH-A15` -> `A23` (`A04`) -> `A09`/`LD-DEC7`** avoids semantic clashes while keeping each layer revertible.

---

## Part 1: Safe `< 0.5 GiB` Production Kernel A/B Modes in `halomesh_kernel_bench`

### Source Layout Verified

- Executable definition: `kernels/CMakeLists.txt:41,55-57` links `halomesh_kernel_bench.o` against `halomesh_kernels_STATIC` and `amdhip64` (built with `--offload-arch=${TARGET_GPU_ARCH}`, `-DHM_TARGET_WGPS=${TARGET_WGPS}`, default `20`, `-O3 -DNDEBUG`).
- Entrypoint: `kernels/hip/halomesh_kernel_bench.hip` (583 lines).
- Included headers (all compiled into `halomesh_kernel_bench.o`):
  - `kernels/hip/bench_v3.hpp` (391 lines)
  - `kernels/hip/bench_history.hpp` (290 lines)
  - `kernels/tests/bench_v6.hpp` (190 lines)
  - `kernels/tests/bench_v9.hpp` (226 lines)
  - `kernels/tests/bench_v10.hpp` (384 lines)
  - `kernels/tests/bench_v14.hpp` (67 lines)
  - `kernels/tests/bench_v15.hpp` (142 lines)
  - `kernels/tests/bench_hc.hpp` (124 lines)
  - `kernels/tests/bench_v16.hpp` (810 lines)
  - Support headers: `kernels/tests/bench_check.hpp`, `kernels/tests/oracle.hpp`, `kernels/tests/reference.hpp`, `kernels/tests/v6_moe.hpp`, `kernels/tests/v9_routes.hpp`, `kernels/tests/index_slots.hpp`, `kernels/include/halomesh_graph.hpp`, `kernels/include/halomesh_kernels.h`.
- Key constants (`kernels/include/halomesh_kernels.h:242-271`, `kernels/hip/linear.hip:81-85`, `kernels/hip/grouped.hpp:110-124`, `kernels/hip/index.hip:498-502`):
  - `HM_CONTEXT_MAX = 1,048,576`, `HM_KV_PAGE_BYTES = 113,920`, `HM_TOP_TOKENS = 512`, `HM_TOP_BLOCKS = 2,048`, `HM_CANDIDATE_KEYS = 16,384`, `HM_GROUP_BYTES = 68`, `HM_KV_BYTES = 356`, `HM_WINDOW_BYTES = 528`, `HM_KEY_BYTES = 68`.
  - `sweep_bytes = 96 MiB`, `sweep_threads = 256 * 768` (`ColdBuffers` = `96.75 MiB` GPU `hipMalloc`, allocated only when `--cold` is passed).
  - `sched_bytes(16) = 9,296 B`, `sched_bytes(64) = 135,440 B`.
  - `hm_select_scratch_bytes(m, n, compact) = m * row_words(n, compact) * 4`.
  - `hm_moe_grouped_scratch_bytes(m, k, h, e) = m * (2 * (6*k + 7*h) + 4 * (7*(h/32) + 7)) + 4 + tile_capacity(m, e) * 12`.
  - `hm_moe_decode_dedup_scratch_bytes(m, k, h, e, topk) = sched_bytes(m) + m*(topk+1)*k*2 + (m*(topk+1)*h + m*k)/32 * 68`.

### Complete CLI Flag Enumeration and Exact Peak Memory

Unified-memory APUs draw both GPU `hipMalloc` and host `std::vector` allocations from the same physical RAM, so the table reports GPU peak, host peak, and combined `dev + host` peak (excluding minor allocator metadata and ROCm staging fragmentation). Sequential sub-calls free local `Buffer` objects on return.

| CLI invocation | Guard / parsing (`halomesh_kernel_bench.hip`) | Sub-suites executed | Peak GPU `hipMalloc` (MiB) | Peak Host (MiB) | Peak `dev + host` (MiB) | Status (`< 512 MiB` live worker) |
|---|---|---|---:|---:|---:|---|
| `--grouped-check` | Sole arg only (`argc == 2`, line 443) | `grouped_checks(b)` | **1.67** | **1.69** | **3.36** | **`SAFE_LIVE_WORKER`** |
| `--v16b-check` | Sole arg only (`argc == 2`, line 444) | `grouped_checks(b)` + `v16b_checks(b)` | **176.31** | **116.52** | **233.97** (peak call) | **`SAFE_LIVE_WORKER`** |
| *(no flags)* | Default (`lines 486-573`) | Full legacy + `long_index_bench` + `bench_v10` + `bench_v15` + `bench_v16` + `grouped_bench(..., scales)` | **2,745.00** | **2,540.01** | **5,285.02** | **`UNSAFE_LIVE_WORKER`** |
| `--v15` | `v15_only` (`line 454, 486-565`) | Full legacy + `long_index_bench` + `bench_v10` (`grouped_bench` `{64,512,2048}`, `{48,4096}`, `{128}`) + `bench_v15` | **2,711.21** | **2,426.26** | **5,137.47** | **`UNSAFE_LIVE_WORKER`** |
| `--v16` | `v16_only` (`line 450, 566-573`) | `bench_v16` (`tiled_index_bench(1,1M)` + `grouped_bench(..., panels)`) + `grouped_bench(..., scales)` | **2,745.00** | **2,540.01** | **5,285.02** | **`UNSAFE_LIVE_WORKER`** |
| `--u2` | `u2_only` (`line 452, 566-573`) | `grouped_bench({1,6,16,64,2048,4096}, scales)` | **2,745.00** | **2,540.01** | **5,285.02** | **`UNSAFE_LIVE_WORKER`** |
| `--routes FILE` | `trace` (`line 458-460, 569-572`) | Legacy + `bench_v10` + `bench_v15` (unless `--v16`) + `bench_v16(trace)` -> `grouped_bench({trace->rows}, panels)` | **>= 2,312.71** (2,717.49 at `rows=4096`) | **>= 2,309.39** | **>= 4,622.10** | **`UNSAFE_LIVE_WORKER`** |
| `--cold` *(modifier)* | `cold = true` (`line 447`) | Adds `ColdBuffers` (`+96.75 MiB` GPU `hipMalloc`); rejected with `--grouped-check` or `--v16b-check` | **+96.75** | +0 | **+96.75** | Modifier only (incompatible with safe modes) |
| `--gate` *(modifier)* | `gate = true` (`line 449`) | Buffers 10 timings per kernel and emits one JSONL line per sample; rejected with safe modes | negligible | negligible | negligible | Modifier only (incompatible with safe modes) |
| `--reverse` *(modifier)* | `reverse = true` (`line 456`) | Reverses variant ordering inside `bench_v16` / `hc_bench` / `grouped_variants`; rejected with safe modes | +0 | +0 | +0 | Modifier only (incompatible with safe modes) |

Note on `--routes FILE`: incompatible with `--v15` and `--u2` (`line 465`). Even with `--v16 --routes small.bin`, `bench_v16` still calls `tiled_index_bench(1, HM_CONTEXT_MAX, false, true)` (`899.67 MiB` dev + `898.67 MiB` host = `1,798.34 MiB`) and `grouped_bench({rows}, panels, trace)` (always allocates all 385 experts = `2,306.26 MiB` dev + `2,306.26 MiB` host).

#### Why `grouped_bench` Measured Math Gives `5.29 GiB`, Not `9.4 GB`

From `kernels/tests/bench_v9.hpp:153-173`, `grouped_bench` creates `count = 384` routed MXFP4 experts plus `1` shared FP8 expert (`h = 768`, `k = 5120`):

- One routed MXFP4 expert: `3 * (768 * 5120 / 2 + 768 * 5120 / 32) = 3 * 2,088,960 = 6,266,880 B` (`5.977 MiB`).
- 384 routed experts: `2,406,481,920 B` (`2,295.00 MiB`).
- One shared FP8 expert: `3 * (768 * 5120 + 768 * 5120 / 1024) = 3 * 3,936,000 = 11,808,000 B` (`11.261 MiB`).
- Total one copy: `2,418,289,920 B` (`2,306.26 MiB` = `2.4183 GB`).
- Host `matrices` (`v6::Matrix`) and device `storage` (`Buffer<uint8_t>`) remain alive simultaneously: **`4,836,579,840 B` (`4,612.52 MiB` = `4.8366 GB`)**.
- At `m = 4096` (`GroupBench::scales`): add `grouped_scratch(4096, 5120, 768, 384) = 298,574,852 B` (`284.74 MiB`), `x` (`40 MiB` dev + `40 MiB` host), `y` (`80 MiB` dev + `80 MiB` host `want`), and HMU2 `codes` (`33.75 MiB` dev + `33.75 MiB` host) -> **`2,745.00 MiB` dev + `2,540.01 MiB` host = `5,285.02 MiB` (`5.16 GiB` / `5.54 GB`)**.
- The folklore `~9.4 GB` figure matches treating all 385 experts as FP8 (`2 * 385 * 11,808,000 = 9.092 GB` plus scratch), or adding generous ROCm bounce-buffer overhead. Either way it is >10x over the `512 MiB` live-worker limit.

#### Sub-Call Peak Breakdown of Safe Modes

`--grouped-check` (`grouped_checks`, `kernels/tests/bench_v16.hpp:739-745`):
- `grouped_errors(m)` for `m in {1,15,16,17,31,32,33,47,48,49,63,64,65,81}` (plus `grouped_tails(81, 512)`): max **`0.485 MiB` dev / `0.549 MiB` host**.
- `expert_u2_checks(m, k, h)` for `m in {1,3,9,17,33,64}` (`k=96,h=64`; `m=3: k=256,h=160`) and `(1,2080,64)`: max **`1.668 MiB` dev / `1.687 MiB` host** (`3.36 MiB` unified).

`--v16b-check` (`grouped_checks` + `v16b_checks`, `kernels/tests/bench_v16.hpp:758-771`):

| Sub-call | Peak GPU (MiB) | Peak Host (MiB) | Peak `dev + host` (MiB) | Key buffers |
|---|---:|---:|---:|---|
| `primitive_checks` | < 0.01 | < 0.01 | < 0.01 | error word only |
| `index_slot_checks(cap=256, n=641)` | 5.98 | 9.20 | 15.18 | 17 KV pages + 256-row fixtures |
| `index_slot_checks(long m=32, n=1M)` | **176.31** | 16.31 | 192.63 | `scores` 128.0 + `scratch` 32.0 + `peaks` 16.0 MiB |
| `selection_edges(131073)` | 0.70 | 0.70 | 1.40 | 1-row dense scores + peaks |
| `tiled_index_bench(5, 131073, var=1)` | 117.46 | **116.52** | **233.97** | `pool` 111.4 + `scores*2` 5.0 + `want`/`read()` |
| `tiled_index_bench(16, 65539, var=1)` | 65.60 | 64.58 | 130.18 | `pool` 55.7 + `scores*2` 8.0 MiB |
| `tiled_index_bench(32, 32771, var=1)` | 37.99 | 36.96 | 74.95 | `pool` 27.9 + `scores*2` 8.0 MiB |
| `attention_parity(17, 640)` | 1.48 | 1.48 | 2.96 | 24 heads, 640 width |
| `attention_parity(2048, 3072)` | 105.51 | 53.51 | 159.02 | `q` 48.0 + `out*2` 49.5 + `ids` 5.0 + `kv` 3.0 |
| `attention_parity(2048, 4096)` | 106.51 | 54.51 | 161.02 | `q` 48.0 + `out*2` 49.5 + `ids` 5.0 + `kv` 4.0 |
| `hc_bench(m in {1,32,33}, w=5120)` + `w in {2056,6144}` | <= 3.56 | <= 3.56 | <= 7.12 | 4-stream BF16 residual |
| `prefill_bench(129,131,2064)`, `(1024,1280,2048)` | <= 16.50 | <= 16.50 | <= 33.00 | BF16 GEMM |
| `zip_bench(65,67,2080)`, `(1024,1280,2048)` | <= ~25.5 | <= ~25.5 | <= ~51.0 | Raw + HMZ3 (~10% escapes assumed) |
| `strided_fp8_bench(8/24/64, 3, 1024, 4096)` | <= 14.51 | <= 14.89 | <= 29.40 | 3x FP8 1024x4096 |
| `packed_fp8_bench(64, 3, 1024, 4096)` | 16.54 | 16.54 | 33.08 | Packed attention + FP8 |
| `dedup_bench(m in {1,6,9}, uniq=6, var=1)` | <= 48.59 | <= 11.28 | <= 59.86 | `Matrix w` scoped per iteration in `upload()` |

Note on `dedup_bench` host peak: `bench_v10.hpp:40-47` destroys each `Matrix w` right after `Buffer` upload, so host peak is only one shared FP8 matrix (`11.26 MiB`) during upload plus small verify vectors.

### What Actually Changes Between `eval11` and `cand-a-v2` (Kernel Coverage Gap!)

`eval11-delta.diff` touches **zero** files under `kernels/hip/`. In `kernels/hip/` and `kernels/include/`, `cand-a-v2` changes only:
1. `kernels/hip/index.hip:627-631`: widens the non-cooperative `select_local<512, 0, false, true>` gate in `select_scores` from `n <= 40960 || 2*m >= HM_TARGET_WGPS` to add `(n <= 66048 && 5*m >= HM_TARGET_WGPS)` and `(n <= 131584 && 10*m >= 3*HM_TARGET_WGPS)`.
2. `kernels/hip/linear.hip:1979-2034,2370-2403,2499-2520` and `kernels/hip/router.hpp:8-62`: templatizes `route_row`, `route_schedule`, `route_schedule_and_quant`, and `launch_dedup` on `TopK` (default `6`) and adds `hm_topk3_dedup_schedule` / `hm_topk3_dedup_schedule_u2` (`kernels/include/halomesh_kernels.h:365-370`).

Audit of which safe modes hit those changes:

| Change (`eval11` -> `cand-a-v2`) | Hit by `--grouped-check`? | Hit by `--v16b-check`? | Exact gap |
|---|---|---|---|
| `linear.hip` / `router.hpp` `TopK=6` template refactor (`hm_topk6_dedup_schedule`) | **No** (tests `hm_moe_persistent_fast_u2`, `hm_moe_decode_dedup*`, `hm_moe_grouped_prefill*` only) | **Yes** (`dedup_bench(6, 6, true)` runs `route_dedup_fused` and `route_dedup_fused_bf16` at `bench_v16.hpp:228-272,770`) | Correctness + wall time only (timings discarded) |
| `hm_topk3_dedup_schedule` / `_u2` (new `TopK=3` ABI) | **No** | **No** | Zero callers anywhere in `halomesh_kernel_bench` (and absent in `eval11` binary) |
| `index.hip` `select_scores` existing paths | **No** | **Yes** (parity check across `m=5 n=131073`, `m=16 n=65539`, `m=32 n=32771`, `m=1 n=131073`, `m in {1,8,32} n=1M`) | **None of those shapes flip the new heuristic branch** (`10*5 = 50 < 60` at `131073`; `2*16 >= 20` at `65539`; `32771 <= 40960`; `m=8, n=1M > 131584`) |
| `index.hip` `select_scores` **new flip shapes** (`m=5,8` at `n=65536` or `m=6..9` at `n=131072`) | **No** | **No** | Only `bench_v16()` calls `tiled_index_bench(m, 65536)` for `m in {2,5,8,15}`, and `bench_v16()` is blocked by `grouped_bench` (`5.22 GiB`) |

### Exact Safe Paired A/B Commands for the Target Compute Node

Run ONLY after `LN-REV-CANDA2` and `LDU-REV-CANDA2` approve, with matching `eval11` and `cand-a-v2` release binaries (`gfx1151`), idle isolation verified, and zero modification to any live service. Substitute `<EVAL11_DIR>` and `<CANDA2_DIR>` with the staged artifact directories.

```sh
# Stage 1: ultra-light MoE/U2/CSR smoke parity (< 4 MiB unified, ~2-5 s)
for label in eval11 cand-a-v2; do
  if [ "$label" = "eval11" ]; then dir="<EVAL11_DIR>"; else dir="<CANDA2_DIR>"; fi
  LD_LIBRARY_PATH="$dir" timeout --signal=TERM 60s \
    /usr/bin/time -f "label=$label mode=grouped-check wall=%e maxrss_kb=%M rc=%x" \
    "$dir/halomesh_kernel_bench" --grouped-check
done

# Stage 2: interleaved paired A/B smoke parity + wall timing (< 234 MiB unified, 176 MiB GPU)
# Run 5 alternating pairs (eval11 then cand-a-v2, then reversed) to cancel thermal drift.
for rep in 1 2 3 4 5; do
  if [ $((rep % 2)) -eq 1 ]; then order="eval11 cand-a-v2"; else order="cand-a-v2 eval11"; fi
  for label in $order; do
    if [ "$label" = "eval11" ]; then dir="<EVAL11_DIR>"; else dir="<CANDA2_DIR>"; fi
    LD_LIBRARY_PATH="$dir" timeout --signal=TERM 180s \
      /usr/bin/time -f "rep=$rep label=$label mode=v16b-check wall=%e maxrss_kb=%M rc=%x" \
      "$dir/halomesh_kernel_bench" --v16b-check
  done
done
```

Expected peak RSS and pass criteria:
- `--grouped-check`: `maxrss_kb <= 65536` (data `< 4 MiB` + HIP runtime overhead), stdout exact `{"correct": true}`, exit `0`.
- `--v16b-check`: `maxrss_kb <= 524288` (data peak `~234 MiB` unified + HIP runtime/driver context; verify live `MemAvailable` before launching so live worker headroom stays intact!), stdout exact `{"correct": true}`, exit `0`.
- **Optional 20-line follow-up (recommended for real per-kernel `perf_gate.py` timing):** Before claiming a `select_scores` or `TopK=6` latency delta, add a standalone `--select-ab` flag to `halomesh_kernel_bench.hip` (not changing existing modes) that: (a) prints the JSONL `samples` instead of discarding them, (b) runs `tiled_index_bench(m, 65536, false, true)` for `m in {4, 6, 8}` (`<= 66 MiB` dev, `~130 MiB` unified) and `tiled_index_bench(6, 131072, false, true)` (`~134 MiB` dev, `~265 MiB` unified) plus `dedup_bench(6, 6, true)` (`~49 MiB` dev, `~60 MiB` unified), and (c) keeps `hm_topk3_dedup_schedule` parity in a `cand-a-v2`-only test binary so `eval11` vs `cand-a-v2` compare identical shapes cleanly.

---

## Part 2: Exact File-by-File Composition Order for DeepSeek V4.1 Candidate C

### Artifact Inventory and Verified Digests

| Layer | Component | On-disk artifact status | SHA-256 (verified in-session) |
|---|---|---|---|
| Base | `b8` (`db0143abed1c91c5c69f984f0cd69f7df934949d`) | Clean read-only reference tree | commit `db0143ab...` |
| Base overlay | `eval11-delta.diff` | Patch present (`5` files) | `46c419d65eacba0bcd4787528c76f27bbf0679e4104903fa18fcf0d012ab69d4` |
| Reference | `b8_tier0_131k_combined.patch` | Superseded by `cand-a-v2` overlay (`10` files) | `04e5a879a654788f6f66bfd2ab444ee73c54c620cd44ac3c905ac548989d6191` |
| 1 | `cand-a-v2` (`cand_a_v2_overlay_vs_b8.patch`) | Patch present (`31` files) | `3fd287f12ba95630f7809ae304c1d7761888a71e80c0b2bbe0285eef551508ac` |
| 1 (delta) | `cand_a_v2_delta_vs_eval11.patch` | Patch present (`13` files) | `9e851b3f960fc7a527a882d7072877f41e7f42559a318a3f3d6cdd9e3b4eaee3` |
| 2 | `LH-DEC8` (`cand_b_v2_delta_vs_cand_a_v2.patch`) | Patch present (`7` files) | `215da6ffde33d94ae3089cd7b033f1c9c0b8e464fbc98ad02707b09c17218f9a` |
| 2 (full) | `cand_b_v2_overlay_vs_b8.patch` | Patch present (`32` files) | `77af797a0a10d1e296024532beb7757848a056bee5fe087bc592a7f59bfc9295` |
| 3 | `LH-DEC9` (`A16` rolling `SessionHasher`) | Spec/probe only (`lab/a16-cpu-launch-gateway-gaps/REPORT.md`) | no `.patch` yet |
| 4 | `LH-DEC9` (`A19` suffix backoff fix) | Spec/repro only (`lab/a19-adversarial-redteam-invalidator/REPORT.md`) | no `.patch` yet |
| 5 | `LH-A15` (multimodal parked tool-return `409,600 -> 33` rows) | Spec + Lean 4 proofs (`lab/a15-tool-return-12min-repro/REPORT.md`, `lab/a24-lean4-513-a15-proofs/HaloMesh513AndA15.lean`) | no `.patch` yet |
| 6 | `A23` (`A04` Rust adaptive 400K prefill chunking) | Spec only (`lab/a04-400k-prefill-chunking/REPORT.md`; `lab/a23-adaptive-400k-chunking/` is currently **empty**) | no `.patch` yet |
| 7 | `A09`/`LD-DEC7` (513-block exact shortlist) | Spec + C++ model + Lean 4 proofs (`lab/a09-deepseek-400k-index-attn/REPORT.md`, `index_400k_spec.hpp`, `HaloMesh513AndA15.lean`) | no `.patch` yet |

Note on qualification script name: no file named `qualify-kernels.sh` exists in the inspected read-only checkout or study tree. The closest scripts present are `probes/qualify.sh`, `validation/qualify-rust.sh`, `hardware-29/qualify-host.sh`, `research128/release/qualify.py`, and `kernels/tests/audit_isa.py`.

### Exact File-by-File Overlap Matrix (Post-`cand-b-v2` Line Numbers)

All line numbers below were computed by applying `cand_b_v2_overlay_vs_b8.patch` in memory on top of `b8` (`db0143ab`). Every multi-component overlap is flagged explicitly.

| File | `cand-a-v2` (vs `eval11`) | `LH-DEC8` (`cand-b-v2` vs `A v2`) | `LH-DEC9` (`A16` / `A19`) | `LH-A15` | `A23` (`A04`) | `A09`/`LD-DEC7` | Overlap / Conflict Risk |
|---|---|---|---|---|---|---|---|
| `control-plane/src/ffi.rs` (8,077 lines) | `concurrent_suffix_limit` `L2188`; `seed_drafts_for` `L2894-2921`; `run_decode_batch` `L3352-3366`; `run_mixed_batch` `L3488`; test `L5622-5623` *(plus `eval11` `L1259, 1836-1924, 4128, 4639`)* | untouched | **`A16`**: import `L24`; `session_state_hash` `L3015-3016`; `session_hasher` `L3190-3194` | `ParkedSeq` `L2293-2302`; `park_seq` `L2676-2720`; lookup `L3004-3028`; `gen_start`/`last_pos` `L3080, 3205, 3312`; `run_mixed_batch` `L3524, 3536`; `run_prefill_batch` `L3665, 3704, 3719`; `attach_prefix` `L4468-4473` | `ActiveSeq` `L2200+`; `commit_slot_emitted` `L2873`; `run_mixed_batch` `L3496-3504` | untouched | **HIGH** (`4` layers in `ffi.rs`: `L3004-3028` shared by `A16` & `A15`; `L3488..3536` shared by `A v2`, `A23`, & `A15`) |
| `control-plane/src/scheduler.rs` | Comments only (`L30, L497`) *(plus `eval11` `L832-841`)* | untouched | untouched | untouched (unless park/slot accounting changes) | Optional if raising `MAX_VERIFY`/request cap > 512 | untouched | **LOW** (keep `A23` <= 512 cap first) |
| `control-plane/src/http.rs` (4,599 lines) | `eval11` overlay only | untouched | Optional separate `build_prompt` offload (defer!) | Only if adding continuation handle (defer from v1!) | untouched | untouched | **NONE** for v1 Candidate C |
| `kernels/runtime/src/runtime_internal.hpp` (2,616 lines) | `Captures` `L541-580`; `SeqState::suffix_stats` `L612-618, 668-679`; `Engine` `L1500-1513`; helpers `L1910, 2123, 2136, 2218` | `kDspine2HybridMaxRows=16` `L85-86`; `kDecodeMetaOff=8192` `L115-124`; `index_chunk_step` `L282-286`; `Engine` slab ptrs `L1410-1427`; `dspine2_merge_topk` `L2049-2068` | **`A19`**: `SeqState::suffix_hit` `L645` & `draft_cap()` `L676-692` (right next to `A v2`'s `suffix_stats`!) | Optional image-plan metadata fields on `SeqState` | untouched | Read-only check on `index_chunk_rows` `L253-286` (36 MiB scratch formula) | **HIGH** (`A v2` + `B v2` + `A19` all touch `SeqState` / constants!) |
| `kernels/runtime/src/spec.cpp` (1,462 lines) | untouched | `ngram_draft_extended` `L1000-1078`; `resolve_drafts` `L1215-1391` | **`A19`**: `ngram_draft` `L976` & `draft_cap` call sites `L1163-1176` (+ must also guard `ngram_draft_extended`!) | untouched | untouched | untouched | **HIGH** (semantic! `A19` backoff must cover **both** `ngram_draft` and `ngram_draft_extended`) |
| `kernels/runtime/src/forward.cpp` (2,924 lines) | `do_attention_layer` `L758, 952, 1035, 1052`; `target_stage`/`target_layers` `L1403-1776`; `forward_execute` `L2437-2475, 2798-2830` (`eng_hist_rollback` `L2810`, `suffix_stats.observe` `L2827`) | `index_queries` balanced chunking `L596-614`; `kDecodeMetaOff` reuse `L2445-2452` | Check `s->suffix_stats.observe` `L2827` interaction if `A19` adds suffix reject counter | Pending-row / restore checks around `forward_execute` | untouched | `hm_select_tiled_with_maxima` caller `L644` (unchanged ABI if `A09` stays internal) | **MEDIUM** (`B v2` `index_queries` `L602-614` + `A09` `L644`; `A v2` `L2445-2452` + `B v2` already merged) |
| `kernels/runtime/src/engine.cpp` (2,637 lines) | `wipe_seq_state` `L135-144`; `workspace_free` `L340, 543`; `init_gpu_sync` `L1102`; `engine_connect_fabric` `L1145`; `batch_draft_counts` `L1516, 1539`; `step_plan_build` `L1696` | `scrub_host_staging` `L277-307`; `workspace_free` slab free `L543-561` | **`A19`**: scrub any new suffix backoff field in `wipe_seq_state` `L135-144` | `pending_images` `L253, 853, 1641, 1964`; `parked`/`replay` `L1691-1692`; `hm_engine_attach_prefix_ex` `L2355-2362` | untouched | untouched | **MEDIUM** (`wipe_seq_state` shared by `A v2` + `A19`; `step_plan_build` vs `A15`) |
| `kernels/runtime/src/prefix.cpp` (810 lines) | overlay only | `purge_prefixes` slab wipe `L598-618` | untouched | Purge epoch / scoped multimodal park invalidation | untouched | untouched | **LOW** |
| `kernels/hip/index.hip` (657 lines) | `select_scores` WGP heuristic `L627-631` | untouched | untouched | untouched | untouched | `row_words` `L498-502`; `select_pass` `L504-534`; `hm_select_scratch_bytes` `L598-600`; `select_scores` `L602-645` (513-block witness shortlist + NaN validation before pin) | **HIGH** (`A v2` and `A09` both edit `select_scores`; `row_words` feeds `index_chunk_rows` in `B v2`!) |
| `kernels/hip/selection.hpp` (102 lines) | untouched | untouched | untouched | untouched | untouched | Possible helper updates (keep `score_key` / `emitted_key` exact) | **LOW** |
| `kernels/hip/linear.hip`, `kernels/hip/router.hpp`, `kernels/include/halomesh_kernels.h` | `TopK` template + `hm_topk3_dedup_schedule*` | untouched | untouched | untouched | untouched | untouched (only if ABI unchanged) | **NONE** |
| `kernels/runtime/src/dspine2.cpp`, `collectives.cpp`, `runtime_ops.hip` | `A v2` (`k_signal_seq` mirror, `dspine2_moe_top3`, etc.) | `B v2` (`dspine2.cpp` Dinkelbach, hybrid fusion, 3,080,192 B slab) | untouched | untouched | untouched | untouched | **NONE** (already cleanly merged in `cand_b_v2_overlay_vs_b8.patch`) |
| `kernels/runtime/tests/test_runtime.cpp` | `test_device_graphs` `L3829, 3849`; `test_dspine2_*` `L7033, 7741`; `main()` `L7945` | Expanded `test_cand_a_v2_regressions()` `L7756-7967` | **`A19`** 10-false-suffix regression test | **`A15`** multimodal 409,600 -> 33 row park/replay + mismatch tests | untouched (Rust unit tests in `ffi.rs`) | Optional runtime `index_queries` parity check (plus `kernels/tests/test_index.cpp`) | **LOW** (append isolated test functions + 1 call line each in `main()`) |

### Five Semantic Interactions to Resolve Explicitly

1. **`A19` suffix backoff vs `LH-DEC8` (`cand-b-v2`) hybrid fusion:** At `runtime_internal.hpp:679`, `draft_cap()` returns `active <= max_active ? kSpecMaxDrafts : 16u` whenever `suffix_hit` is true, completely bypassing `backed_off()`. On `cand-b-v2`, wrong suffixes can also enter through `ngram_draft_extended` (`spec.cpp:1000-1078`) and grow `plan.rows` up to `kDspine2HybridMaxRows = 16` (`spec.cpp:1285-1391`). **Fix:** track consecutive suffix rejections (separate from or feeding `SuffixStats` at `runtime_internal.hpp:575` / `forward.cpp:2827`), cap or probe-gate BOTH `ngram_draft` (`spec.cpp:1163-1173`) and `ngram_draft_extended` after repeated misses, and scrub any new field inside `wipe_seq_state` (`engine.cpp:135-144`).
2. **`A16` rolling `SessionHasher` vs `LH-A15` multimodal parked reuse:** Both edit `ffi.rs:3004-3028`. Applying `A16` first lets `LH-A15` extend the verified `SessionHasher` rather than hashing `409,472` IDs twice. **Safety invariant (proven in `HaloMesh513AndA15.lean` `history_prefix`, `parked_reuse`, `missing_digest`, `misaligned_cursor`):** never drop `request.images.is_empty()` (`ffi.rs:3013`) unconditionally. Gate multimodal parked reuse on: same `scope_hash`, current `purge_epoch`, identical logical ID prefix, identical **ordered position-by-position image identity** (MIME + policy + content digest + saved grid), all historical images consumed, and exact expanded coordinate `H = processed + 1` matching the pending token on every rank. Keep `hm_engine_attach_prefix_ex` strictly text-only.
3. **`LH-A15` expanded cursor vs `A23` (`A04`) adaptive mixed chunking:** Both edit `ffi.rs:3492-3536`. `A23` changes the chunk size selection (`L3496-3504`) and tracks per-stream delivery timestamps around `commit_slot_emitted` (`L2873`). `LH-A15` changes `slot.pos` (`L3524`, `L3704`) from `P + G + offset` to `H + offset` and `gen_start`/`last_pos` (`L3080, 3205, 3312`). Applying `A23` after `LH-A15` ensures `A23` budgets the true expanded 33-row suffix and preserves `cand-a-v2`'s `wide = false` on mixed steps (`ffi.rs:3488`). Keep `A23` read-only shadow-log first (or strictly capped at `<= 512` rows, never applying stock `.max(1)` or `128` floor after the deadline bound). Also defer `http.rs` `build_prompt` offload and continuation handles out of Candidate C v1.
4. **`A09`/`LD-DEC7` 513-block shortlist vs `LH-DEC8` `index_chunk_step`:** If `A09` needs extra witness storage in `scratch`, changing `row_words()` (`index.hip:498-502`) and `hm_select_scratch_bytes()` (`index.hip:598-600`) shifts `index_chunk_rows()` (`runtime_internal.hpp:253-286`) under the 36 MiB scratch cap, which in turn changes `index_chunk_step()` (`forward.cpp:608`). **Requirements (per `HaloMesh513AndA15.lean` `exact_shortlist` and `a09/REPORT.md`):** validate NaN/`+Inf` across **every** reachable block before the `UINT32_MAX` pin can mask it; keep all 2,048 `block_ids` intact for compact layers (`L24/28/32/36`); preserve `cand-a-v2`'s non-cooperative streaming path (`index.hip:627-631`) with zero deadlock risk against DualPipe prefill; and update `index_chunk_rows()` only if `row_words()` grows.
5. **`kDecodeMetaOff = 8192` exact fit:** `cand-b-v2` asserts `8192 + kAttnBatchRows * 14 <= kMaxRows * 2 * 4` (`8192 + 57344 = 65536`, **0 bytes spare** at `rows = 4096`). Do not add any new staged fields to `e.arg_host_buf` in Candidate C.

### Clean Conflict-Free Rebase Order

```mermaid
flowchart TD
    B8["b8 db0143ab"] --> L0["Layer 0: cand_a_v2_overlay_vs_b8.patch"]
    L0 --> L1["Layer 1 (LH-DEC8): cand_b_v2_delta_vs_cand_a_v2.patch"]
    L1 --> L2["Layer 2 (LH-DEC9a / A16): ffi.rs SessionHasher reuse"]
    L2 --> L3["Layer 3 (LH-DEC9b / A19): suffix backoff (ngram + extended)"]
    L3 --> L4["Layer 4 (LH-A15): multimodal parked reuse (409,600 -> 33)"]
    L4 --> L5["Layer 5 (A23 / A04): adaptive 400K mixed chunking (ffi.rs)"]
    L5 --> L6["Layer 6 (A09 / LD-DEC7): 513-block shortlist (index.hip)"]
    L6 --> GATE["Stage 4: hipcc gfx1151 + ctest + audit_isa + cargo test + dual review"]
```

Keep each layer as its own stacked commit/patch on a Candidate C branch so any layer (especially Layer 5 `A23` or Layer 6 `A09`) can be dropped cleanly without rebasing earlier layers.

| Layer | Patch / change | Files touched | Mandatory gate before advancing |
|---|---|---|---|
| **0 + 1** | Apply `cand_b_v2_overlay_vs_b8.patch` directly on `b8` (`db0143ab`) (already equals `A v2 + LH-DEC8` with zero fuzz) | 32 files (verified `OVERLAY_FWD_REV_C3=OK` in `cand-b-v2/REPORT.md`) | `git apply --check -C3 --whitespace=error`; `cargo test` in `control-plane/`; host compile of `dspine2/spec/engine/prefix/math/forward` + `test_cand_b_v2_host.cpp` |
| **2 (`A16`)** | Reuse verified `SessionHasher` in `ffi.rs:24, 3004-3028, 3190-3194` | `control-plane/src/ffi.rs` | `cargo test` adding hit, changed-prefix, scope-change, equal-length, and `1023/1024/1025` boundary checks |
| **3 (`A19`)** | Cap/backoff repeated false suffix hits in `draft_cap` / `ngram_draft` / `ngram_draft_extended` + scrub in `wipe_seq_state` | `runtime_internal.hpp`, `spec.cpp`, `engine.cpp`, `test_runtime.cpp` (isolated `test_a19_suffix_backoff()`) | Host replay of the 10-false-suffix fixture stops proposing 16 wrong tokens; `test_cand_a_v2_regressions()` stays green; sampled RNG counters unchanged |
| **4 (`LH-A15`)** | Dual-coordinate (`logical_len`, `expanded_H`) multimodal parked reuse + ordered image-identity binding + `engine.cpp` pending-row check | `control-plane/src/ffi.rs` (builds on `A16`'s `verified_hasher`), `engine.cpp` (`hm_engine_park_coords` or checked return), `test_runtime.cpp` (isolated `test_a15_multimodal_park()`) | Lean 4 `./check_lean.sh` matches `observed_lean.txt`; `cargo test` + C++ tests cover `409,600 -> 33`, changed/reordered/MIME-changed image miss, missing slot, revoke/purge, and `H != processed + 1` fail-closed rejection |
| **5 (`A23`/`A04`)** | Bounded 400-timestamp ring per `ActiveSeq`, `commit_slot_emitted` recording, deadline-gated `run_mixed_batch` chunking (shadow mode flag or `<= 512` cap) | `control-plane/src/ffi.rs` (read-only against `LH-A15`'s `H + offset`) | `cargo test` replays 10s rolling-window `>= 400`, `<= 250 ms` gap, infeasible explicit refusal, and verifies `16..512` bounds with no post-clamp override |
| **6 (`A09`/`LD-DEC7`)** | 513-block exact token shortlist in `select_scores` / `select_pass` (keep `cand-a-v2` non-cooperative heuristic + 2,048 `block_ids`) | `kernels/hip/index.hip`, optionally `kernels/hip/selection.hpp`, `kernels/tests/test_index.cpp`, `runtime_internal.hpp` (only if `row_words()` changes) | Host `test_index_400k.cpp` + Lean 4 `./check_lean.sh`; `ctest` (`test_index`, `test_u2`, `test_v16`, `test_abi`); verify NaN/`+Inf` caught even in pinned/excluded blocks |
| **Stage 4 (Final)** | Full Candidate C build + qualification on dev/build machine (never on compute nodes) | All touched modules | `hipcc --offload-arch=gfx1151` clean build for `kernels/` and `kernels/runtime/`; `ctest --output-on-failure` (all kernel + runtime tests); `python3 kernels/tests/audit_isa.py gfx1151 <so> <bench>` (wave32, 0 spills, 0 dynamic stack, 0 FP64); `cargo test --workspace` + `clippy`; `perf_redflag_scan.py`; PII/dash scan; independent review; paired 4D silicon A/B (`TTFT`, `decode`, `cold prefill`, exact greedy + `temp > 0` parity) |

### Explicit Non-Goals / Deferred Out of Candidate C v1

- `http.rs` async `build_prompt` offload and continuation handles (separate gateway PR after measuring real warm ingress CPU).
- `scheduler.rs` request cap > 512 (not needed unless hardware curves prove `> 512` rows fit the 250 ms / 400-tok rolling contract).
- `A09` per-64-key stripe score-bound summary table (separate PR; requires snapshot invalidation hooks and yielded 0 wins on the uniform trace).
- Generic multimodal prefix checkpoints, partial-image reuse, or multimodal YOCO.

---

## Verification Notes (This Session)

- Read `kernels/hip/halomesh_kernel_bench.hip` (583 lines), `kernels/CMakeLists.txt`, `kernels/include/halomesh_kernels.h`, `kernels/include/halomesh_graph.hpp`, `kernels/hip/{index.hip,grouped.hpp,selection.hpp,linear.hip}`, and all 9 included bench headers plus `oracle.hpp`, `reference.hpp`, `bench_check.hpp`, `v6_moe.hpp`, `v9_routes.hpp`, `index_slots.hpp`, `audit_isa.py`.
- Parsed all 6 patch files in Python on CPU 11 (`nice -n 19 ionice -c 3 taskset -c 11`), verified all 6 SHA-256 digests, and reconstructed post-`cand-b-v2` line numbers in memory.
- Read `cand-b-v2/REPORT.md` and the `a04`, `a09`, `a15`, `a16`, `a19`, `a24` reports plus `HaloMesh513AndA15.lean` (lines 1-150).
- Not verified here: live `hipcc` compilation, `halomesh_kernel_bench` runtime RSS/timings on real silicon, and patches for `A16`, `A19`, `LH-A15`, `A23`, and `A09` (not yet authored).

## Action Queue (In Exact Order)

1. **Wait for `LN-REV-CANDA2` + `LDU-REV-CANDA2` sign-off** (runs in parallel now). Nothing pushes to any compute node before both approve.
2. **Run safe paired A/B smoke on the target compute node** using the Stage 1 (`--grouped-check`) and Stage 2 (`--v16b-check`) commands in Part 1 (`< 234 MiB` unified peak, `timeout` wrapped). Blocked on step 1.
3. **Authorize a tiny follow-up `halomesh_kernel_bench` `--select-ab` patch** if per-kernel `median_ms` for `select_scores` (`m in {4,6,8}` at `65536`, `m=6` at `131072`) and `hm_topk3_dedup_schedule` parity are needed under `512 MiB`. Can be prepared on dev right now.
4. **Author stacked Candidate C patches starting from `b8 + cand_b_v2_overlay_vs_b8.patch`** in order: `A16` -> `A19` -> `LH-A15` -> `A23` (`A04`) -> `A09`/`LD-DEC7`, running each layer's host/Lean/Rust gate before starting the next. `A16` and `A19` can start in parallel on dev now (`ffi.rs` vs `spec.cpp`/`runtime_internal.hpp` are disjoint!).
5. **Run Stage 4 dev cross-build + `ctest` + `audit_isa.py` + `cargo test` + review** before any Candidate C silicon run. Blocked on step 4.
