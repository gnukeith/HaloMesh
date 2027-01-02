# Independent Audit Report: A41 (Task LN-AUD-A41)

**Verdict: APPROVE WITH CAVEATS** for building the Track 4 C++ host prototype (`G` single-owner ordered gather first, then `TP=2` Ranks-1&2-only private proposer + exact verifier). Keep **production admission and `122 GiB` full-batch `S=16` claims blocked** until real device/allocator high-water marks and full 4-dimensional parity/perf gates are measured on hardware.

A41 genuinely closes all three blocking defects from `LN-AUD-A35-A37`. Every table, example cell, sensitivity cell, parking row, and prose number in `REPORT.md` reproduces from `obl_gtt_tp2_solver.py` with **0 mismatches**, all **17/17** unit tests pass on CPU 5, and every `G`/`P` raw byte total and 256-byte shard padding figure matches the pinned A25/A12 tensor inventory to the exact byte. Seven concrete C++ prototype caveats (two IEEE-754 boundary guards, three wire/concurrency fixes, one allocator-ratio rule, and one fused-scratch requirement) must be enforced in the host prototype code.

---

## 1. Independent Verification Summary (CPU 5)

All checks ran read-only on a temporary copy `/tmp/aud-a41` (deleted and verified gone afterward), pinned to CPU 5 with `PYTHONDONTWRITEBYTECODE=1 taskset -c 5 python3 -B`. No files in `/workspace/HaloMesh-DSpine-study-20261228/lab/a41-obl-gguf-gtt110-tp2-proposer/` or tracked repo files were modified.

| Check | Scope / Command (CPU 5) | Result |
|---|---|---|
| A41 unit test suite | `PYTHONDONTWRITEBYTECODE=1 taskset -c 5 python3 -B -m unittest -v` | **PASS** (17/17 tests in 0.266 s) |
| Full `REPORT.md` table parity | Re-ran `tables`, `parking`, 11 M12 example `ledger` rows, 3 Rank-0 wire rows, 4 S16 gather rows, 4 M12 sensitivity rows, and 13 key prose figures | **PASS** (**0 mismatches**) |
| A25/A12 tensor inventory & padding | Independently replayed `a25/flash_manifest_planner.py` across all 1,625 `G` tensors (including 277 `mmproj`) and 2,074 `P` tensors | **PASS** (`G` raw/pad `81844`, `P3` raw/pad `928/942/946`, `P2` raw `6,213,622,016`/peer + pad `256` match byte-for-byte; 0 odd BF16 shapes in `P`) |
| Adversarial boundary tests | Probed `softmax()`, `valid()`, `verify_chain()`, `shortlist()` across 11 lengths (`0..16,393`), `-0.0f`, subnormals, and C `struct` layout | **2 C++ caveats reproduced** (`12/49` normal `softmax` rows fail strict `fsum==1.0`; subnormal `p==q` crashes `verify_chain`; natural C `struct{uint32_t, double}` is 16 B, not 12 B) |
| `balance-tp2` low-`S` check | Inspected `balance-tp2` page ratios across `S = 1, 2, 4, 8, 16` at `110` and `122 GiB` | **Caveat reproduced** (`S=1, cap=110` assigns 74.7% of pages to Rank 0, adding `+18.2 ms` vs `stripe-tp2`) |
| Red-flag & PII/security scans | Ran `perf_redflag_scan.py`, `ml_redflag_scan.py`, and PII/secrets regex scan on all 3 A41 files | **PASS** (0 HIGH; 6 perf CHECK + 2 ML CHECK all justified offline CLI / fail-closed checks; 0 PII/secrets/private IPs/em-dashes) |

Audited files:
- [obl_gtt_tp2_solver.py](/workspace/HaloMesh-DSpine-study-20261228/lab/a41-obl-gguf-gtt110-tp2-proposer/obl_gtt_tp2_solver.py)
- [test_obl_gtt_tp2_solver.py](/workspace/HaloMesh-DSpine-study-20261228/lab/a41-obl-gguf-gtt110-tp2-proposer/test_obl_gtt_tp2_solver.py)
- [REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a41-obl-gguf-gtt110-tp2-proposer/REPORT.md)

Primary sources cross-checked:
- [LN-AUD-A35-A37 REPORT.md](/workspace/HaloMesh/work/audit-a35-a37-a/REPORT.md)
- [observed-b.json](/workspace/HaloMesh-DSpine-study-20261228/hardware-29/observed-b.json), [parent-params.json](/workspace/HaloMesh-DSpine-study-20261228/research128/obl/public/parent-params.json)
- [a02 REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a02-400k-per-rank-residency/REPORT.md), [a10 REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a10-slowest-rank-rdma-overlap/REPORT.md), [a12 REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a12-mistral-stock-vs-obl-gguf/REPORT.md), [a14 REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a14-dsa-overlap-gdp-rollback-budget/REPORT.md), [a21 REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a21-flash-400k-silicon-budget/REPORT.md), [a25 flash_manifest_planner.py](/workspace/HaloMesh-DSpine-study-20261228/lab/a25-mistral-hybrid-manifest/flash_manifest_planner.py), [a31 REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/a31-distributed-index-scoring/REPORT.md), [spellbreak-a30b REPORT.md](/workspace/HaloMesh-DSpine-study-20261228/lab/spellbreak-a30b/REPORT.md)
- [llama-src-models-nemochonk.cpp.txt](/workspace/HaloMesh-DSpine-study-20261228/research128/obl/public/llama-src-models-nemochonk.cpp.txt), [llama-common-speculative.cpp.txt](/workspace/HaloMesh-DSpine-study-20261228/research128/obl/public/llama-common-speculative.cpp.txt), [sglang-mistral_large_5.txt](/workspace/HaloMesh-DSpine-study-20261228/research128/public/sglang-mistral_large_5.txt), [target_sampling.py](/workspace/HaloMesh-DSpine-study-20261228/sources/DeepInfer/deepinfer/model_executor/layers/target_sampling.py), [image_cache.hpp](/workspace/HaloMesh-DSpine-study-20261228/sources/gufo/src/models/inkling2/image_cache.hpp)

---

## 2. Blocker #1 Audit: 110 / 122 GiB GTT + 128 GiB RAM (3 GiB Floor) + Real Armor RSS

**Status: CLOSED (with concrete unit clarity and allocator caveats).**

### 2.1 Joint Admission & Exact Candidate Margins

A41 replaces A35's flat 128 GiB check with two simultaneous per-rank constraints in [obl_gtt_tp2_solver.py:42-43](/workspace/HaloMesh-DSpine-study-20261228/lab/a41-obl-gguf-gtt110-tp2-proposer/obl_gtt_tp2_solver.py:42-43):
1. `GPU <= cap * 2^30` (`110 GiB = 118,111,600,640 B` or `122 GiB = 130,996,502,528 B`, matching `observed-b.json`'s exact `mem_info_gtt_total`)
2. `GPU + Host <= (128 - 3) * 2^30 = 134,217,728,000 B`

It explicitly reproduces and rejects A35's `peers S=8 M=12 cap=110` false positive (`-12,772,664,832 B` or worse on Rank 0; `test_a35_false_positive` passes) and demonstrates why GTT-only checks miss physical RAM exhaustion (`G S=8 M=12 cap=122` passes 122 GiB GTT by `+112.2 MB` while failing RAM by `-2.86 GB`).

**Exact verified margins (note decimal GB vs binary GiB):** A41's `REPORT.md` prints exact bytes and never confuses units; note that the handoff summary quoted decimal GB values with `GiB` labels (`+2.27 GB` decimal is **`+2.115 GiB`** binary, `+12.19 GB` decimal is **`+11.350 GiB`**, `+1.20 GB` decimal is **`+1.114 GiB`**, and `+696.6 MB` decimal is **`+664.3 MiB`**).

| Candidate (M=12) | Rank | GPU Used (GiB) | Host Used (GiB) | GTT Remaining (Exact B / Binary) | RAM Remaining After 3 GiB Floor (Exact B / Binary) |
|---|---:|---:|---:|---:|---:|
| `balance-tp2`, `S=8`, `110 GiB` | 0 | 107.884 | 5.766 | `2,272,369,152` (**+2.116 GiB**) | `12,187,244,552` (**+11.350 GiB**) |
| `balance-tp2`, `S=8`, `110 GiB` | 1 | 107.885 | 4.155 | `2,271,161,344` (**+2.115 GiB**) | `13,915,591,112` (**+12.960 GiB**) |
| `balance-tp2`, `S=8`, `110 GiB` | 2 | 107.884 | 3.965 | `2,271,882,240` (**+2.116 GiB**) | `14,120,890,824` (**+13.151 GiB**) |
| `balance-tp2`, `S=16`, `122 GiB` | 0 | 118.541 | 5.810 | `3,713,853,184` (**+3.459 GiB**) | `696,551,080` (**+664.3 MiB**) |
| `balance-tp2`, `S=16`, `122 GiB` | 1 | 120.105 | 4.246 | `2,035,044,608` (**+1.895 GiB**) | `696,653,320` (**+664.4 MiB**) |
| `balance-tp2`, `S=16`, `122 GiB` | 2 | 120.373 | 3.978 | `1,746,843,904` (**+1.627 GiB**) | `696,917,512` (**+664.6 MiB**) |
| `tile-tp2`, `S=16`, `110 GiB` | 0 | 108.884 | 5.810 | `1,198,224,128` (**+1.116 GiB**) | `11,065,826,216` (**+10.306 GiB**) |
| `tile-tp2`, `S=16`, `110 GiB` | 1 | 108.885 | 4.246 | `1,196,868,864` (**+1.115 GiB**) | `12,743,379,464` (**+11.868 GiB**) |
| `tile-tp2`, `S=16`, `110 GiB` | 2 | 108.886 | 3.978 | `1,196,576,000` (**+1.114 GiB**) | `13,031,551,496` (**+12.137 GiB**) |

### 2.2 Buffer-by-Buffer Completeness Audit

Every buffer omitted by A35 is now explicitly modeled and 256-byte aligned in [obl_gtt_tp2_solver.py:64-151](/workspace/HaloMesh-DSpine-study-20261228/lab/a41-obl-gguf-gtt110-tp2-proposer/obl_gtt_tp2_solver.py:64-151):

- **Native weights & padding (verified against A25):** `G` raw `(86,579,575,116 / 83,146,066,252 / 83,145,345,356 B)` + `81,844 B` per-rank 256 B padding (confirmed all 277 `mmproj` tensors are exact 256 B multiples); `P2` raw `(0 / 6,213,622,016 / 6,213,622,016 B)` + `256 B` padding per peer (from `indexer.k_norm.{weight,bias}` split to 128 B each; all 25 BF16 shapes have even row counts).
- **FP8 KV / index & BF16 `P` KV:** Matches `parent-params.json`: `G` = `12 x (512 + 16 + 128 + 4) = 7,920 B/pos` (`1,013,760 B/page`) assuming block-128 FP8 K/V + FP8 index; `P` = `1,024 + 132 = 1,156 B/pos` (`147,968 B/page`) BF16 K/V + FP8 index; plus 1 spare graph page each and 4 B/page device maps.
- **Flash dual-lane workspace (`8,639,551,488 B` full / `665,671,680 B` tiled):** Covers wide 3-stream residual ping-pong, GDP projections, dense/shared FFN (`22,528`), router (`512` scores + `10` picks), `10`-expert latent input/output (`1,536`, generously reserving 20x vs 11x needed) and full un-tiled `7,168` expert hidden (`2.349 GB`), EP dispatch/descriptors, MQA+indexer projections (`2*8192 + 512 + 1024 + 128 + 8`), and prefill score/peak/pack/gather (`134.28 MB` matching A31)/merge/KV/head tiles.
- **Dedicated decode buffers (not aliased with prefill workspace):** `G logits` (`100.66 MB` at `S=8` / `201.33 MB` at `S=16`), score ping-pong (`641.93 MB` at `S=16`), block peaks/shortlist/candidates/selected IDs, and worst-case disjoint single-owner KV union (`209.19 MB` at `S=16`).
- **Pixtral `1540x1540` vision (`1,921,577,216 B` on Rank 0):** Covers 32-slot cache (`369.1 MB`), upload (`28.5 MB`), and full 12,100-patch hidden/QKV/FFN/score/merge/project scratch.
- **RDMA rings (`2,684,657,664 B`):** `4 x 8 x 80 MiB + 74 x 4,096 B` per rank, matching HaloMesh `rdma_fabric.cpp`.
- **Host Armor + Control-Plane residual (`5,962,034,372 / 4,260,601,284 / 4,139,908,548 B`):** Exact A02/observed-b.json values (automatically absorbing BIOS VRAM carveout via nominal `128 GiB - available`), plus GGUF header (`19.29 MB`), 64 MiB streaming loader tile, `P` 16 MiB header, Tekken (`33.53 MB + 128*V`), host token IDs, refcounts/free lists, FP64 `target p and residual` (`2*S*V*8` on Rank 0), FP64 `P q` (`k*S*V*8` on Rank 1), and FP64 `correction p and residual` (`2*S*V*8` on Rank 1).

### 2.3 Memory Caveats for the Host Prototype

1. **GDP `conv` + `mixed` must be fused/in-place (`workspace()` line 70):** `workspace()` allocates a single `b * 28,160 * 4` (`922.7 MB` at `b = 8,192`) GDP activation buffer. A non-fused `ssm_conv` output copy would add `922.7 MB` and immediately wipe out the `+664.3 MiB` RAM margin at `balance-tp2 S=16 M=12 cap=122` (though `S=8 cap=110` still survives).
2. **`S=16 cap=122` (`+664.3 MiB` RAM) has no room for unmeasured runtime overhead:** Linux/AMDGPU page tables for ~120 GiB GTT (`~240 MB`), Rust Control-Plane active HTTP/UTF-8 prompt buffers (`~26 MB` for 16 x 409,600-token prompts), or any excess over the `1 GiB` graph / `1 GiB` fragmentation allowances can flip it negative. Keep `S=16 cap=122` blocked for production admission until measured; target `S=8 cap=110` (`+2.115 GiB` GTT / `+11.350 GiB` RAM) for the first prototype!
3. **Zero-copy streaming loader & KV format confirmation:** Stream GGUF/safetensors through the 64 MiB tile with `O_DIRECT` or `POSIX_FADV_DONTNEED` (no persistent full-file `mmap`), and confirm `G`'s native FP8 KV cache format (`528 B/pos` vs `1,024 B/pos` BF16) before admission.

---

## 3. Blocker #2 Audit: `TP=2` Ranks-1&2-Only Private Proposer & Single-Owner `G` Gather

**Status: CLOSED FOR ARCHITECTURE & EXACTNESS; 5 CONCRETE C++ PROTOCOL/CONCURRENCY CAVEATS TO ENFORCE.**

### 3.1 Verified Losslessness & Wire Accounting

- **100% lossless for target `G`:** Zero weight splicing (`G` untouched), zero precision degradation, zero CP partial-state merge on `G`. `P` runs exclusively on Ranks 1 and 2 over their direct `irdma1` edge, reducing Rank-0 `P` traffic at `S=8 M=12` from `78,343,872 B` (`peers`) and `28,557,120 B` (`cp2`) down to **`288 B`** on acceptance plus up to **`16,777,216 B` (`16.78 MB`)** outbound `p` on worst-case 8-stream neural rejection (`33.55 MB` at `S=16`).
- **Exact `P` catch-up verified against `nemochonk.cpp` & A25:** Reading `eh_proj` (`126,877,696`) + `wk` (`2,883,584`) + `wv` (`2,883,584`) + `indexer_attn_k` (`1,441,792`) + 3 norms (`33,792`) + `indexer_k_norm.{weight,bias}` (`512`) totals exactly **`134,120,960 B`** (`134.12 MB`). Cross-checking A25 confirmed `G`'s `output_norm.weight` (`[5632]`) and `hc_head_read.weight` (`[3]`) are both `F32` replicated on all 3 ranks, so Ranks 1 and 2 already possess `G`'s exact final hidden rows `h(t)` with zero extra transfer from Rank 0.
- **`G` single-owner ordered gather verified:** Because each page holds 128 consecutive tokens (16 whole 8-key blocks), no 8-key block splits across ranks. Each rank runs A37's selector over its owned pages, exchanges top-`K` `(score, global_id)` shortlists, deterministically merges the global top-`K` in `(-score, +id)` order, forms the identical sorted deduplicated union `U_s`, and gathers owned `528 B` KV rows in ascending global ID order without a second ID roundtrip. Equal-stripe `S=16` exposed soft-link wire matches `74.274 / 114.871 / 168.987 / 223.134 ms` for `M = 1 / 4 / 8 / 12`.

### 3.2 Five Concrete Caveats for the C++ Host Prototype

1. **Proposal packet layout (`obl_gtt_tp2_solver.py:217` / `REPORT.md:92`):** A natural C struct `struct { uint32_t id; double q; }` has size **16 B** (4 B internal padding -> `384 B` at `S=8, k=3`), not `12 B` (`288 B`). Serialize as Structure-of-Arrays (`uint32_t ids[k*S]` followed by 8-byte-aligned `double qs[k*S]`) or an explicit packed codec with `static_assert`.
2. **Correction handshake circularity & authoritative RNG ownership (`REPORT.md:93`):** `REPORT.md` states Rank 0 identifies the rejected position "through the shared commit plan," but the final commit plan depends on the correction token Rank 1 has not yet sampled. Fix the wire order in C++:
   - On neural rejection, Rank 0 sends `(uint32_t stream_id, uint32_t rejected_step_j, double u_corr, double p[V])` (`+16 B/stream`) to Rank 1. Sending `u_corr` keeps **100% of authoritative target RNG state on Rank 0**, eliminating cross-rank RNG desync on cancel/abort/park.
   - Rank 1 returns `(uint32_t status, uint32_t correction_id)` per rejecting stream so any `HM_ENGINE_E_PROTOCOL` (`z <= 0`, `p[x] >= q[x]`, exhausted CDF) fails closed across all 3 ranks before commit broadcast.
3. **`g_index` per-row status word & empty-owner sentinels (`obl_gtt_tp2_solver.py:241`):** `g_index` prices `8 B` per `(score, id)` entry without A31's `4 B` per-row status word. Include `uint32_t status` + explicit valid count (or `UINT32_MAX` sentinel padding) in the C++ wire frame so (a) `HM_NONFINITE` on any owned key aborts all 3 ranks even if not in top-`K`, and (b) short prompts where a rank owns `< K` or `0` pages never leak uninitialized slots into the 3-way merge. Also pin the global trailing partial block `block(n-1)` only on the rank that owns it.
4. **Do NOT run dynamic `balance` water-filling per arrival `S`:** Running `budget("balance-tp2", s, 12, 110)` dynamically assigns **74.7% / 12.6% / 12.6%** of pages to Rank 0 at `S=1` (`2,439 / 413 / 413` pages), slowing `S=1` by `+18.2 ms` vs `stripe-tp2` and stranding early sessions on Rank 0 as `S` grows. In C++, fix the target admission tier's ratio upfront (e.g., equal `1/3` `stripe-tp2` for `S<=8 cap=110` if `+972 MiB` GTT headroom is enough, or fixed `42.8/28.6/28.6%` interleaved for `S=8 cap=110` / `38.2/30.6/31.2%` for `S=16 cap=122`) and interleave every session's pages in that fixed ratio.
5. **Timing-model sensitivities to track on hardware (non-blocking for prototype):**
   - **GDP `H40` vs `H14` mismatch (`obl_gtt_tp2_solver.py:98,236,248`):** Memory and collectives model replicated `H40` (`65.95 MB`, zero `2560` gather), while `g_compute_us` uses TP3-sharded `H14` (`35.286 us` instead of `49.051 us`), underpricing replicated compute by `+13.2 ms` (`S=8 M=12`) and `+26.4 ms` (`S=16 M=12`). Conversely, sharding GDP `14/13/13` would save `~1.37 GB/rank` at `S=16` in exchange for a 40-layer `2560`-wide gather.
   - **Routing & key-skew tails:** Uniform `E=512` routing (vs `E=256` hot-set hypothesis) adds `+122.2 ms` (`balance-tp2 S=8 M=12`), `+161.9 ms` (`S=16 M=12`), and `+252.0 ms` (`tile-tp2 S=16 M=12`). Worst-case hot-key concentration on Rank 0 raises `g_kv` from `211.3 ms` to `552.3 ms` at `S=16 M=12` (and multi-chunk `80 MiB` RDMA transfers under disjoint union).

---

## 4. Blocker #3 Audit: `A37` + `Spellbreak-A30b` Boundary Contract & Security

**Status: CLOSED FOR SPECIFICATION; 2 MANDATORY IEEE-754 C++ GUARDS + 1 PARKING AUTH CHECK.**

All five boundary rules in [REPORT.md:145-154](/workspace/HaloMesh-DSpine-study-20261228/lab/a41-obl-gguf-gtt110-tp2-proposer/REPORT.md:145-154) (score order, Spellbreak `float scaled = logit * inv_t` single probability law with `0` GPU FP64, fail-closed `q <= 0` / `mass <= 0`, multi-step conditional chain with atomic rollback, and parameterized refcounted ownership + tenant isolation) are complete and ready to guide the C++ prototype, with three implementation guards:

1. **Fix subnormal `p[x] == q[x]` false rejection (`obl_gtt_tp2_solver.py:380`):**
   - **Reproduced failure:** With `p = q = [2^-1074, 1.0]` and `u = nextafter(1.0, 0.0)`, IEEE-754 binary64 computes `u * 2^-1074 == 2^-1074 >= p[0]`, entering `correction(p, q, 0)` and crashing with `ValueError('impossible rejection')`.
   - **Required C++ rule:** Evaluate `if (p[x] >= q[x] || u * q[x] < p[x]) { /* accept */ }`. Exact `p[x] >= q[x]` has acceptance probability 1 and must never enter the rejection branch.
2. **Handle ordinary 1-ULP `double` sum rounding without failing closed or falling back to token 0 (`obl_gtt_tp2_solver.py:340,367-372`):**
   - **Reproduced behavior:** `12/49` ordinary valid `softmax()` outputs fail `valid()`'s exact `math.fsum(row) == 1.0` check (honestly noted in `REPORT.md:153`).
   - **Required C++ rule:** Validate `std::isfinite(total) && total > 0.0` and `0.0 <= p[i] <= 1.0` (rather than bitwise `sum == 1.0`). Draw terminal correction/bonus tokens against `u * total` in unnormalized `double` weight space, tracking `last_positive_idx` so a 1-ULP rounding boundary at `u = 1 - 2^-53` selects the last positive-mass token (never token `0`), while still returning `HM_ENGINE_E_PROTOCOL` whenever `total <= 0.0`, nonfinite, `q[x] <= 0.0`, `p[x] > 1.0`, or `z <= 0.0`. Confirm the normalized host `double` `G` law matches HaloMesh's approved non-speculative sampler.
3. **Ascending-ID attention replay & authenticated parking:**
   - `shortlist()` in Python returns IDs sorted by `(-score, +id)`. In C++, sort the selected `K` global IDs in ascending global token ID order (matching reference attention traversal) before attention.
   - For parked sessions (`REPORT.md:130-141`), bind the 4 KiB header and payload under authenticated integrity (AEAD or HMAC over `tenant_id || model_digest || rank || generation || page_map || payload`) so stale, corrupted, or cross-tenant images fail closed before restore.

---

## 5. Security & Red-Flag Scan Coverage

- **Audit depth:** Scoped review of the offline Python solver, unit suite, and C++ boundary contract (1 CLI entry point in `obl_gtt_tp2_solver.py`, stdlib-only, `allow_abbrev=False`, strict `choices` and integer range validation, zero filesystem writes, zero subprocesses, zero network I/O).
- **PII / secrets / private infrastructure:** Clean across all 3 A41 files (0 `/home/<user>` paths, 0 private IPs, 0 emails, 0 tokens, 0 em-dashes).
- **Red-flag scans:**
  - `perf_redflag_scan.py`: 0 HIGH, 6 CHECK (`obl_gtt_tp2_solver.py:409,416,417,428,449` CLI `print` output; `test_obl_gtt_tp2_solver.py:164` `product(range(2), repeat=2)` probability enumeration) -> all 6 **False positive / Justified**.
  - `ml_redflag_scan.py`: 0 HIGH, 2 CHECK (`obl_gtt_tp2_solver.py:333,360` fail-closed `math.isfinite` checks) -> both **Justified**.

---

## 6. Recommended Build Sequence for Track 4 Host Prototype

1. **Stage 1 (`G`-only single-owner ordered gather):** Build `G`-only single-owner pages with fixed-ratio interleaving, `u32 status` + empty-owner sentinels on `g_index`, ascending global ID replay, and bit-exact parity tests against replicated `G` at `S=1, 4, 8`.
2. **Stage 2 (`TP=2` Ranks-1&2-only private proposer + exact verifier):** Add `P` on Ranks 1 and 2 with SoA `(ids, qs)` proposal records, non-circular Rank-0 -> Rank-1 `(stream_id, step_j, u_corr, p[V])` correction packet with `(status, correction_id)` reply, `P` catch-up byte-for-byte parity vs full `P`, and both IEEE-754 boundary guards (`p[x] >= q[x]` short-circuit and `u * total` / `last_positive_idx` CDF draw).
3. **Stage 3 (Hardware qualification gate, separate approval required):** Measure real per-rank GTT/RSS high-water marks (especially GDP conv fusion, HIP graphs, fragmentation, and Pixtral lifetimes) before lifting the admission block for `S=8 cap=110` or `S=16 cap=122`, and measure all four performance dimensions (TTFT, decode tok/s + ITL p99, cold prefill tok/s, exact greedy + `T > 0` sampled parity).
