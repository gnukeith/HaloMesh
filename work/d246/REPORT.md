# D246 | sparse-cache eviction and genuine resume at 2048 and 2049

**Retain as an L3 host fixture. Native parity remains blocked.** The independent layer-5 sparse-mixer path now runs actual indexing over positions 0..2050 (2051 tokens) with the declared `dsa.topk=2048` limit, a 660-byte cache row, chronological selected-ID lists, and byte-exact row bytes. At position 2047 there are 2048 causal rows and no eviction. At positions 2048, 2049 and 2050 there are 2049, 2050 and 2051 causal rows; the selected set stays exactly 2048 and excludes `[1123]`, `[236,1224]` and `[831,839,1122]` respectively. Resume from genuine snapshots at 2048 and 2049 rows, monolithic cold append, chunked append, branch rollback, two cache identities and three distinct rank partial paths all reproduce the base bytes exactly. Twenty invalid/stale resumes are refused without mutating state.

## Replay

From this directory, on the assigned dev host:

```
sha256sum -c manifest.sha256
bash run.sh | cmp - replay.log
```

`run.sh` verifies all 32 pinned inputs in `inputs.sha256` relative to the cycle root, compiles only local `sparse.cpp` with `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`, and pins every compilation/computation to exclusive core 3 (`flock -x cycle/limits/3 taskset -c 3`). It sets `ulimit -c 0 -f 16384 -v 665600`, `PYTHONDONTWRITEBYTECODE=1`, one job, a private `mktemp` scratch directory under this folder removed on exit, and runs no upstream code, network, target, real weights, payloads, installs, cargo/HIP build, checkout edit or commit.

* GCC 16.2.1, Python 3.15.2, NumPy 2.5.5. `/usr/bin/time -v` whole runner: **17.67 s wall, 267,244 KiB peak RSS**; two earlier complete runs were byte-identical at 18.76 s and 19.88 s. Generated model 411,062 B; streams 787,584 B; `rows.bin` 1,353,660 B; `selected.bin` 4,212,742 B; `attn.bin` 1,456 B; total generated output ~5.57 MiB, under the 64 MiB scratch bound and 16 MiB per-file bound.
* `inputs.sha256` SHA256 `74bb50ae5e41fb04b6a20fbc2cdd3d7007d8be6228878f3b3efebfce6c90f43f`
* `replay.log` SHA256 `0f307b854e0aaf7aa0efc51718151e77c1b916d4848c23d808d36e79b51a72d2`
* `sparse.cpp` SHA256 `af1c3ceceb1fd5b64c2d8f175d6c14aa48183f6c76e5385be51363aa84f6a0d5`
* `check.py` SHA256 `d3f457c023bac7f530ca1385e910fcc120f539c15b1de2e44944f837ba856343`
* `run.sh` SHA256 `df3d5546e38408095633a4384fb923ede7a43b3784d38f73456c909e844f1bfd`
* `PLAN.md` SHA256 `cac6775f88af5449eca3323ab2357994381a2af412a95284c8b932634ca2aa84`
* Generated file SHA256s (printed in `replay.log`): `rows.bin` `79baf5da23e6c8c559d161e631109f0639811423c6d46f811f41927002d61818`; `selected.bin` `778053548dd77c3ed2527ff36fdc36a21450a77ba666c943fa4fe2f288c5fa52`; `attn.bin` `f73eb4c114244b132de495ef4dc085c98252348b6aac619aff6f2e1e8d05d98f`; generated model `f8dfbcf59c9f7cddc50f24f4ad927fb83e51f69e5d61e1047dfc05ff19c427c9`; streams `6205061d46dfe4dd17e092926177b3482a4010a8f368c6e24312dfd95eb58891`.
* At outset all referenced inputs were accessible and the supplied `d209`, `a157`, `a148`, `d210` manifests verified with `(cd Q/<id> && sha256sum -c --quiet manifest.sha256)`.

## Known source binding and earliest unsupported operation

P = `cycle/public`, M = `cycle/e09/kernels/runtime/src/hm_ml5`, Q = `cycle/compare-v1`.

**Pinned declarations read and asserted by `check.py prepare` / `./sparse contract`:**
1. `P/params.json` 99: pattern starts `M-M-M*EM...`; positions 5/6 are `*E`, loader group 5 / leader 5 (`layers.5.*`) per M `hm_ml5_loader.cpp` 323–350, 394–421. Layer 5 is the only mixer path executed here; no GDP, MoE/FFN, MTP or other layer runs.
2. `P/params.json` 24–34: `dsa.topk=2048`, `n_heads=8`, `head_dim=128`, `norm_eps=1e-6`, `fp8_indexer=true`, `fp8_kv_cache=true`, layer-5 sharing `full`; global `n_heads=32`, `head_dim=256`, `n_kv_heads=1`, `norm_eps=1e-5`.
3. `P/official-model.txt` 711–718, 381–390: sparse layers share an int32 `topk_indices_buffer` of shape `[max_tokens, config.index_topk]`; 81–103, 374–392 import `MistralSparseMQAAttention` and `MistralLarge5Indexer` without supplying their bodies. No code in the assigned inputs defines sparse-MQA/indexer forward, cache-writer scale rounding, top-k tie order, candidate set, eviction at >2048 rows, or current-row inclusion.
4. M `hm_ml5_loader.cpp` 394–421, 1055–1123: `wq`/`wo` head row/column split, `indexer.wq_b`/`weights_proj` index-head row split, and replicated `wk`, `wv`, `indexer.wk`, `k_norm`, `q_input_norm`; native 32 heads → 11/11/10 and 8 index heads → 3/3/2.
5. A148 `star.cpp` 129–194 and A157 `layer.cpp`/report supply the declared host proxy arithmetic and 660-byte row layout; D209/D210 reports supply the layer-5 transition and cache-transaction context.

**Earliest unsupported operation returned by `./sparse contract` (exit 2):**

```
UNSUPPORTED earliest=sparse_mqa_forward_body_absent source=public/official-model.txt:81-103,374-392
UNSUPPORTED next=cache_writer_scale_and_eviction_policy_at_2048_2049 source=public/params.json:24-34,public/official-model.txt:711-718
```

The fixture does not silently choose a contract. `compare` first prints explicit `PROXY` lines for the A148 arithmetic, E4M3 `peak/448` FP32 scale, RNE codes capped at 126, stable descending score tie by lower position, chronological selected IDs, all causal rows eligible including current, top-k exclusion at >2048 rows, 660-byte A148 row layout, and page size 64 as a **host proxy only** (not a native block-size claim).

## Miniature shape and labeled reductions

Native `D=5632, H=32, V=256, N=8, I=128, topk=2048, 3 ranks` becomes `D=64, H=4, V=256, N=4, I=128, limit=2048, 3 ranks`; `V`, `I`, `limit` and the 660-byte row (`key 132 B + K 264 B + V 264 B`) are kept. Native rank splits 32→11/11/10 and 8→3/3/2 become 4→2/1/1 and 4→2/1/1. T=2051 positions 0..2050. Attention outputs (heads and rank-partial `wo` fold) are evaluated at checkpoints `{0,1,2,63,64,1023,2046,2047,2048,2049,2050}`; selected-ID lists and raw row bytes are produced and compared for every one of the 2051 positions. All weights and streams are deterministic synthetic values seeded from the generator; no real weights or payloads.

## Expected vs observed

All expectations below were observed; no failures. The independent Python oracle (`check.py verify`) recomputed from `model.bin`/`streams.bin` every row byte (all 2051), every selected-ID list (all 2051, total 2,104,320 IDs), top-k validity/causality/current inclusion, scales/codes, and all checkpoint mixer outputs; it matched C++ byte-for-byte on the first run.

| Check | Expected | Observed |
|---|---|---|
| Base positions/rows/pages | 2051 rows, 33 pages of 64, 1,353,660 row bytes | `rows_bytes=1353660 pages=33` |
| Boundary 2047 | 2048 rows, 2048 selected, no eviction, current included | `selected=2048 current_included=1 evicted=[]` |
| Boundary 2048 | 2049 rows, 2048 selected, 1 eviction, current included | `evicted=[1123] current_included=1` |
| Boundary 2049 | 2050 rows, 2048 selected, 2 evictions | `evicted=[236,1224] current_included=1` |
| Boundary 2050 | 2051 rows, 2048 selected, 3 evictions | `evicted=[831,839,1122] current_included=1` |
| Selected total / current inclusion | 2,104,320 selected IDs; exact inclusion per token | `selected_total=2104320 current_included=2051` (all 2051 true; exact, not forced) |
| Cold monolithic append | byte-identical to chunked base | `cold_monolithic=equal tokens=2051` |
| Resume at 2048/2049 rows | byte-identical suffix; snapshots unchanged | `resume2048=equal resume2049=equal snapshots_unchanged=1` |
| Branch + rollback | same suffix equal; divergent branch first row at 2049; rollback equal; snapshot unchanged | `same_suffix=equal rollback=equal snapshot_unchanged=1 divergent_first_row=2049 divergent_first_sel=2049` |
| Cache identities | two stream identities independent and equal; 20 invalid resumes refused without mutation | `IDENTITIES refusals=20 accepted=0 two_streams_independent=1 equal=1` |
| Rank path | replicated rows equal; rank partial score/wo combine equal; partials distinct; rank mismatch refused | `RANKS split_h=2/1/1 split_idx=2/1/1 replicated_rows_equal=1 partial_combine_equal=1 rank_partials_distinct=1 rank_resume_refused=1` |
| Scale/code probes | zero block scale 1; E4M3 midpoints codes `126,56,186,0,2` | `SCALE zero_scale=1 e4m3_probe=ok` |
| Current inclusion probes (2049 scores) | tie excludes current 2048; high includes; low excludes | `CURRENT_INCLUSION tie_excluded=1 high_included=1 low_excluded=1` |
| Oracle | byte-exact rows, selected IDs, checkpoint outputs | `oracle PASS rows=2051 selected_total 2104320 current_included 2051` with matching SHA256s |

### Adverse controls

| Control | Expected | Observed |
|---|---|---|
| `limit=2047` (eviction off-by-one low) | rows unchanged; first selected diff at 2047 | `first_row=-1 first_sel=2047 row_diffs=0 sel_diffs=4 attn_diffs=4` |
| `limit=2049` (eviction off-by-one high) | rows unchanged; first selected diff at 2048 | `first_row=-1 first_sel=2048 row_diffs=0 sel_diffs=3 attn_diffs=3` |
| `pow2` (power-of-two scale rounding) | row bytes diverge at token 0; outputs diverge | `first_row=0 first_sel=-1 first_attn=0 row_diffs=2051 sel_diffs=0 attn_diffs=11` |
| `qorder` (BF16-rounded scale before code quantization) | row bytes diverge at token 0; boundary selection detected | `first_row=0 first_sel=2050 first_attn=0 row_diffs=2051 sel_diffs=1 attn_diffs=11` |
| Stale page/row/state controls | 20 refusals total including page digest/count/range/alias, mutated row, mutated state digest | `refusals=20 accepted=0`; failed attempts left rows/history/pages/digest unchanged |

The random synthetic streams happened to include the current row at every token, so actual-run current inclusion is 2051/2051 true and oracle-verified; the direct 2049-score probes prove both current inclusion and exclusion (including a tie that excludes the newest row and a high-score promotion) without assuming self is always kept.

## Cost, pressure, and uncertainty

* Logical work at T=2051: global index scoring scans `2,104,326` causal row pairs; selected neighbors total `2,104,320`; selected neighbor row bytes read over the run `1,388,851,200` B (2.1M × 660 B); `topk_indices_buffer` int32 footprint is `8192` B per token (`2048 × 4`). At the published `max_position_embeddings=1,048,576`, one 660-byte row per position per sparse layer/session is `692,060,160` B (~660 MiB), and a global causal top-k scan remains O(T) per token (~T²/2 comparisons) unless the missing native policy defines paging/eviction. This is structural pressure, not a speed claim.
* The runner cost is host test execution only: ~18–20 s wall, 267 MiB peak RSS, ~5.6 MiB generated scratch; no target, GPU, RDMA, native weight or real payload access.
* Gaps: the sparse-MQA/indexer/cache-writer bodies are absent, so the scale rule, score accumulation order, tie order, candidate set/eviction at 2048/2049 and current inclusion remain proxy assumptions; page size 64 is a labeled host proxy; miniature reductions change dimensions/ranks; attention is checked at 11 checkpoints, not every token; resume state is an in-process copy, not serialized/authenticated import; no native parity, full-model, GDP/MoE/MTP, hardware timing or distributed communication evidence exists.
* Scanner results (run on the three code files): ML red-flag scan 15 hits — 1 HIGH `DESTRUCTIVE` for the private `mktemp` cleanup trap (justified host fixture cleanup, removes only its own temp dir), 7 CHECK `NAN_MASK` (nonfinite rejection checks, false positives), 7 CHECK `SUBSET` (labeled miniature reductions and limit controls, justified/disclosed). Perf red-flag scan 49 hits — 2 HIGH: `BLOCKING_COPY` on a Python list conversion in the host oracle (false positive, no device copy) and `DEBUG_BUILD` on the mandated strict flags containing `-O3 -DNDEBUG` (false positive); 35 CHECK `LOGGING_IN_PATH` (host-only diagnostics, justified), 12 CHECK `PRECISION_UPCAST` (FP32 accumulation in the CPU fixture/oracle, false positives). No tracked files, global configs, inputs or other worktrees were modified; generated scratch and binaries were removed.

## Integration and named next test for Coordinator E

Retain `work/d246/{PLAN.md,REPORT.md,sparse.cpp,check.py,run.sh,inputs.sha256,replay.log,manifest.sha256}`. This fixture is the independent layer-5 sparse-mixer handoff through 2048/2049/2050; D245 owns the GDP next operator.

Named next test for Coordinator E: obtain the pinned `MistralSparseMQAAttention`/`MistralLarge5Indexer` and cache-writer bodies, replace the `PROXY` arithmetic in `sparse.cpp` with the native/e224 sparse block, and replay the same 2047/2048/2049/2050 boundary, resume-at-2048/2049, branch-rollback, two-identity and three-rank checks; compare raw row bytes, selected-ID order, current inclusion, scales/codes and checkpoint outputs, and resolve the earliest unsupported eviction/tie/current-inclusion rule before any full-size dense/HMNL/D5 or hardware comparison. No approvals, deployments or commits are claimed here.
