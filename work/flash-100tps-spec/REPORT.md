# Mistral 5 Flash 100+ tok/s speculative verifier and round model

Status: host-only specification and verification kit. No Flash weights, GPU kernels, or cluster nodes were touched. All timing numbers below are modeled from the verified 0-byte-residual byte ledger; the only executed code is the pure-stdlib Python model and the C++20 host verifier.

Artifacts in `work/flash-100tps-spec/`:

- `flash_round_model.py`: first-principles 3-rank round model and sensitivity tables.
- `flash_spec_verify.hpp`: exact Tier-0 greedy and sampled linear/tree verifier plus GDP + DSA rollback descriptor.
- `test_flash_spec_verify.cpp`: host test suite with exact analytical distribution proof and negative controls.
- `REPORT.md`: this document.

## Bottom line

The exact ledger changes the 100 tok/s picture. `FIXED_TRUNK + lm_head` is `29,894,834,262 B` raw BF16, and `DF11` at `10.677 b/w` leaves `19.949 GB` in the target fixed path. That alone is `31.37 ms` at `636 GB/s`. At `M=4`, `s=0.90`, `100%` DRAM efficiency and `3 ms` RDMA/launch overhead, target verification is `48.63 ms`, so the infimum `tau` needed to exceed `100.0 tok/s` is `4.86` even with a zero-cost draft. `M=4` can emit at most `4` tokens per round. Even with perfect sparsity `s=1.0`, `M=4` target verification is `46.00 ms`, which needs `tau > 4.60`. `M=4` cannot reach 100 tok/s under these assumptions.

The earlier `~32.7 ms` / `~89-91 tok/s` estimate for `DF11` + `squared_relu` W2 skip implies an effective fixed-path byte count near `10.7` to `11 GB` when traced back from its `42.5 ms` and `32.7 ms` anchors. The verified ledger puts `DF11` fixed plus head at `19.949 GB` before routed experts. Correction of that gap is the main result of this model.

What the model says about the candidate schemes:

- `M=4` native MTP-3, `M=4` tree, and `M=5` Token-Spine cannot reach 100 tok/s on unfamiliar prose at `636 GB/s` with reference acceptance values. Best `M=5` spine row (`tau=4.2`, `s=0.90`, efficiency `100%`, overhead `3 ms`, draft `4.83 ms`) is `73.50 tok/s`.
- `M=6` tree with `tau=3.80` is `63.59 tok/s` at that same point. At `s=0.90`, `M=6` can reach 100 tok/s only if real acceptance rises to `tau >= 5.59` at `100%` efficiency and `3 ms` overhead, or `tau >= 6.33` at `90%` efficiency and `4.5 ms` overhead (the latter exceeds the hard `tau <= 6` ceiling). Full acceptance of all 6 rows is required just to approach the line in the best cells.
- `M=8` suffix/edit hybrid with `tau=7.00` and `0.15 ms` draft cost reaches `110.96 tok/s` at `s=0.90`, efficiency `100%`, overhead `3 ms`, and `98.25 tok/s` at `s=0.90`, `90%` efficiency and `4.5 ms` overhead. It crosses 100 in that `90%` / `4.5 ms` cell once `s >= 0.9313` (`101.25 tok/s` at `s=0.95`). Repeated code and editing can cross 100; unfamiliar prose at `M=8` needs `tau >= 7.11` at `s=0.90`, `90%` efficiency and `4.5 ms` overhead, or `tau >= 6.25` at `100%` efficiency and `4.5 ms` overhead.
- With the reference scenario `tau` values (`2.88` native, `3.40..4.20` spine, `3.20..3.80` tree), no unfamiliar-prose scheme crosses 100 tok/s even at perfect sparsity `s=1.0`, efficiency `100%` and overhead `3 ms`. The decisive Flash measurements below must confirm whether real `tau` is much higher, or whether additional fixed-byte reduction is required.

The host verifier is complete and passes 766 checks with zero failures under GCC 16.2.1, Clang 23.1.8, and Clang ASAN+UBSAN. GCC and Clang output is byte-identical. The exact analytical distribution proof holds to `< 1e-6` across skewed, flat, disjoint-support, and identical-sibling draft distributions.

## 1. Exact byte ledger used by the model

All figures are exact bytes from the verified 0-byte-residual Mistral 5 Flash ledger. Decimal GB is `1e9` bytes. `FIXED_TRUNK`, `lm_head`, routed totals, and MTP totals are exact bytes; the five `FIXED_TRUNK` component sub-rows are proportional byte conversions of the verified 3-decimal GB split and sum exactly to `FIXED_TRUNK_BYTES`.

| Item | Exact bytes | Decimal GB |
|---|---:|---:|
| `FIXED_TRUNK` | `26,942,044,246` | `26.942044` |
| `  GDP + DSA mixers` (40 GDP, 12 DSA) | `17,360,028,510` | `17.360` |
| `  shared/latent` | `5,813,009,547` | `5.813` |
| `  dense squared_relu FFNs` (4 layers) | `3,610,005,929` | `3.610` |
| `  indexer` | `157,000,258` | `0.157` |
| `  norms/router` | `2,000,002` | `0.002` |
| `lm_head (output.weight)` | `2,952,790,016` | `2.952790` |
| `FIXED_TRUNK + lm_head` | `29,894,834,262` | `29.894834` |
| `trunk routed W1` (36 x 512 experts) | `107,810,390,016` | `107.810` |
| `trunk routed W2` (36 x 512 experts) | `107,810,390,016` | `107.810` |
| `trunk routed total` | `215,620,780,032` | `215.621` |
| `mtp_layers.0 shared/dense` | `405,284,352` | `0.405` |
| `mtp_layers.0 routed` (512 experts) | `5,989,466,112` | `5.989` |
| `GDP state` (40 layers, FP32) | `52,428,800` | `0.05243` |
| `DF11 ratio` | `10.677 / 16` | `66.731%` |
| `DF11 fixed + head` | modeled | `19.949` |

`DF11 fixed + head` is `19.949 GB`, which is `31.37 ms` at `636 GB/s` before any routed expert or overhead. The dense FFN ledger is split half W1 and half W2 (`1.805 GB` raw W2); the model credits dense W2 with the same `1 - s^M` active-neuron skip after DF11 compression. That is a generous upper-bound assumption for dense W2 skip and still leaves `M=4` impossible.

## 2. Round model and assumptions

Conventions used in all tables:

- `M` is the target verify window size: 1 known anchor/root row plus `M-1` draft rows. Maximum emitted tokens per round is `M`. `U(M)` is the expected distinct routed experts per layer for `M` rows with 512 experts, top-10, independent uniform routing. `U(4) = 38.8433`, matching the verified `38.84` anchor.
- `tau` is expected emitted tokens per round, including the bonus token. `committed tok/s = tau / (t_verify_ms + t_draft_ms) * 1000`.
- To strictly exceed `100.0 tok/s`: `tau > 0.1 * (t_verify_ms + t_draft_ms)`.
- The exact infimum at zero draft is `tau_min = 0.1 * t_verify_ms`.
- For a fixed `tau`, the maximum draft time is `t_draft_max = 10 * tau - t_verify_ms`. Negative means even a zero-cost draft cannot reach 100 tok/s.
- Target verification bytes:
  - fixed: `(FIXED_TRUNK + lm_head - dense W2) * DF11 ratio + dense W2 * DF11 ratio * (1 - s^M)`.
  - routed W1: `36 * U(M) * 5,849,088 B`.
  - routed W2: LA-DEC1 bitmask byte formula with `C ~ Binomial(M, 10/512)` per expert, exact TP3 shard geometry `(1536x2400, 1536x2400, 1536x2368)`, active neurons `1 - s^C`, active 32-neuron groups `1 - s^(32C)`, and list/mask metadata. This reproduces the verified LD-DEC1 W2 table to all printed decimals: `s=0.0..0.95` gives `8.1907, 4.3937, 2.8431, 1.6655, 1.2580, 0.7880 GB` at `M=4`.
  - GDP state: `3 * 52,428,800 B` for verify read plus positive-accept replay read/write, plus `6,758,400 B` committed conv history. Verify-only (`1` state) and all-accepted final-state (`2` states) shift target time by at most `0.16 ms` at `636 GB/s`.
  - DSA KV: 12 FP8 layers at context `131,072`: indexer scan `12 * 131,072 * 132 B` plus `M * 12 * min(context, 2048) * 528 B`. At `M=4` this is `0.260 GB` (`0.41 ms` at `636 GB/s`). At `8K` context it is about `0.065 GB`; at `1M` it is about `1.7 GB`, adding roughly `2.7 ms` at `636 GB/s`.
  - RDMA + launch overhead: explicit per-round constant `3.0`, `4.5`, or `6.0 ms`, not multiplied by DRAM efficiency.
- Draft-side model:
  - Native MTP-3: 3 sequential MTP passes per round, one draft token per pass. Each pass reads `0.405 GB` shared/dense, top-10 routed experts (`117.0 MB` raw), the selected draft head, and one MTP DSA KV pass. Modeled variants use raw BF16 dense + raw BF16 full head (`2.953 GB`), DF11 dense + DF11 full head (`1.970 GB`), or DF11 dense + Core-8192 BF16 shortlist (`92.27 MB`).
  - Tree drafts: batched MTP passes per tree depth; `M=4` uses 2 depth passes `(1, 2)`, `M=5` uses 2 passes `(1, 2)`, `M=6` uses 3 passes `(1, 2, 2)`. Each pass uses the same DF11+relu2 MTP layer and Core-8192 shortlist head. Draft per-pass launch/RDMA overhead is `0.5 ms`, so tree/spine rounds stay in the `1.5..2.5 ms` draft-overhead envelope.
  - Token-Spine `M=5`: 3 MTP passes plus 1 extra Core-8192 token-spine pass, `4` sequential passes.
  - Suffix + MTP-3 hybrid: suffix chain `0.15 ms` draft cost; unfamiliar prose falls back to MTP-3 with Core-8192. Reference `tau` values for tree, spine, and suffix are scenario inputs, not Flash measurements; real values require the decisive measurement below.

### Target verify breakdown at `M=4` (`100%` efficiency, zero overhead, context `131,072`)

| s | fixed DF11 GB | dense W2 save GB | W1 GB | W2 GB | GDP GB | DSA KV GB | total GB | DRAM ms @636 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 19.949 | 0.000 | 8.179 | 8.191 | 0.164 | 0.260 | 36.743 | 57.77 |
| 0.50 | 19.874 | 0.075 | 8.179 | 4.394 | 0.164 | 0.260 | 32.870 | 51.68 |
| 0.70 | 19.660 | 0.289 | 8.179 | 2.843 | 0.164 | 0.260 | 31.106 | 48.91 |
| 0.85 | 19.320 | 0.629 | 8.179 | 1.665 | 0.164 | 0.260 | 29.589 | 46.52 |
| 0.90 | 19.159 | 0.790 | 8.179 | 1.258 | 0.164 | 0.260 | 29.020 | 45.63 |
| 0.95 | 18.968 | 0.981 | 8.179 | 0.788 | 0.164 | 0.260 | 28.359 | 44.59 |

Even at `s=0.95`, fixed DF11 plus W1 dominates: `18.968 + 8.179 = 27.147 GB` out of `28.359 GB`.

## 3. Full 100 tok/s sensitivity tables

Each cell is `t_verify_ms / tau_min_at_zero_draft`. `t_verify_ms` includes the selected RDMA + launch overhead. `tau_min` is strict: actual `tau` must exceed it, and any nonzero draft time adds `0.1 * t_draft_ms`. The last column is `10 * M - t_verify_ms` at `overhead = 4.5 ms`; negative means impossible even with zero draft time.

### M=4 (max tau = 4)

| s | eff | ov=3 ms / tau_min | ov=4.5 ms / tau_min | ov=6 ms / tau_min | max_t_draft@tau=4 (ov=4.5) |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 100% | 60.77 / 6.08 | 62.27 / 6.23 | 63.77 / 6.38 | -22.27 |
| 0.00 | 90% | 67.19 / 6.72 | 68.69 / 6.87 | 70.19 / 7.02 | -28.69 |
| 0.00 | 80% | 75.21 / 7.52 | 76.71 / 7.67 | 78.21 / 7.82 | -36.71 |
| 0.50 | 100% | 54.68 / 5.47 | 56.18 / 5.62 | 57.68 / 5.77 | -16.18 |
| 0.50 | 90% | 60.43 / 6.04 | 61.93 / 6.19 | 63.43 / 6.34 | -21.93 |
| 0.50 | 80% | 67.60 / 6.76 | 69.10 / 6.91 | 70.60 / 7.06 | -29.10 |
| 0.70 | 100% | 51.91 / 5.19 | 53.41 / 5.34 | 54.91 / 5.49 | -13.41 |
| 0.70 | 90% | 57.34 / 5.73 | 58.84 / 5.88 | 60.34 / 6.03 | -18.84 |
| 0.70 | 80% | 64.14 / 6.41 | 65.64 / 6.56 | 67.14 / 6.71 | -25.64 |
| 0.85 | 100% | 49.52 / 4.95 | 51.02 / 5.10 | 52.52 / 5.25 | -11.02 |
| 0.85 | 90% | 54.69 / 5.47 | 56.19 / 5.62 | 57.69 / 5.77 | -16.19 |
| 0.85 | 80% | 61.15 / 6.12 | 62.65 / 6.27 | 64.15 / 6.42 | -22.65 |
| 0.90 | 100% | 48.63 / 4.86 | 50.13 / 5.01 | 51.63 / 5.16 | -10.13 |
| 0.90 | 90% | 53.70 / 5.37 | 55.20 / 5.52 | 56.70 / 5.67 | -15.20 |
| 0.90 | 80% | 60.04 / 6.00 | 61.54 / 6.15 | 63.04 / 6.30 | -21.54 |
| 0.95 | 100% | 47.59 / 4.76 | 49.09 / 4.91 | 50.59 / 5.06 | -9.09 |
| 0.95 | 90% | 52.54 / 5.25 | 54.04 / 5.40 | 55.54 / 5.55 | -14.04 |
| 0.95 | 80% | 58.74 / 5.87 | 60.24 / 6.02 | 61.74 / 6.17 | -20.24 |

Every `M=4` cell has `tau_min >= 4.76 > 4`. `M=4` is infeasible for 100 tok/s in the entire grid. With `s=1.0` (perfect sparsity), `eff=100%`, `overhead=3 ms`, `M=4` still has `t_verify = 46.00 ms` and `tau_min = 4.60`.

### M=6 (max tau = 6)

| s | eff | ov=3 ms / tau_min | ov=4.5 ms / tau_min | ov=6 ms / tau_min | max_t_draft@tau=6 (ov=4.5) |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 100% | 72.94 / 7.29 | 74.44 / 7.44 | 75.94 / 7.59 | -14.44 |
| 0.00 | 90% | 80.71 / 8.07 | 82.21 / 8.22 | 83.71 / 8.37 | -22.21 |
| 0.00 | 80% | 90.42 / 9.04 | 91.92 / 9.19 | 93.42 / 9.34 | -31.92 |
| 0.50 | 100% | 64.21 / 6.42 | 65.71 / 6.57 | 67.21 / 6.72 | -5.71 |
| 0.50 | 90% | 71.02 / 7.10 | 72.52 / 7.25 | 74.02 / 7.40 | -12.52 |
| 0.50 | 80% | 79.52 / 7.95 | 81.02 / 8.10 | 82.52 / 8.25 | -21.02 |
| 0.70 | 100% | 60.42 / 6.04 | 61.92 / 6.19 | 63.42 / 6.34 | -1.92 |
| 0.70 | 90% | 66.80 / 6.68 | 68.30 / 6.83 | 69.80 / 6.98 | -8.30 |
| 0.70 | 80% | 74.78 / 7.48 | 76.28 / 7.63 | 77.78 / 7.78 | -16.28 |
| 0.85 | 100% | 57.18 / 5.72 | 58.68 / 5.87 | 60.18 / 6.02 | 1.32 |
| 0.85 | 90% | 63.20 / 6.32 | 64.70 / 6.47 | 66.20 / 6.62 | -4.70 |
| 0.85 | 80% | 70.72 / 7.07 | 72.22 / 7.22 | 73.72 / 7.37 | -12.22 |
| 0.90 | 100% | 55.93 / 5.59 | 57.43 / 5.74 | 58.93 / 5.89 | 2.57 |
| 0.90 | 90% | 61.81 / 6.18 | 63.31 / 6.33 | 64.81 / 6.48 | -3.31 |
| 0.90 | 80% | 69.16 / 6.92 | 70.66 / 7.07 | 72.16 / 7.22 | -10.66 |
| 0.95 | 100% | 54.44 / 5.44 | 55.94 / 5.59 | 57.44 / 5.74 | 4.06 |
| 0.95 | 90% | 60.16 / 6.02 | 61.66 / 6.17 | 63.16 / 6.32 | -1.66 |
| 0.95 | 80% | 67.31 / 6.73 | 68.81 / 6.88 | 70.31 / 7.03 | -8.81 |

`M=6` reaches 100 tok/s only in the cells where `tau_min <= 6` and there is enough draft-time headroom for a draft below `max_t_draft@tau=6`, and only with near-full acceptance. Even perfect sparsity `s=1.0`, `eff=100%`, `overhead=3 ms` gives `t_verify = 52.10 ms`, `tau_min = 5.21`.

### M=8 (max tau = 8)

| s | eff | ov=3 ms / tau_min | ov=4.5 ms / tau_min | ov=6 ms / tau_min | max_t_draft@tau=8 (ov=4.5) |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 100% | 84.64 / 8.46 | 86.14 / 8.61 | 87.64 / 8.76 | -6.14 |
| 0.00 | 90% | 93.71 / 9.37 | 95.21 / 9.52 | 96.71 / 9.67 | -15.21 |
| 0.00 | 80% | 105.05 / 10.50 | 106.55 / 10.65 | 108.05 / 10.80 | -26.55 |
| 0.50 | 100% | 73.37 / 7.34 | 74.87 / 7.49 | 76.37 / 7.64 | 5.13 |
| 0.50 | 90% | 81.19 / 8.12 | 82.69 / 8.27 | 84.19 / 8.42 | -2.69 |
| 0.50 | 80% | 90.97 / 9.10 | 92.47 / 9.25 | 93.97 / 9.40 | -12.47 |
| 0.70 | 100% | 68.55 / 6.85 | 70.05 / 7.00 | 71.55 / 7.15 | 9.95 |
| 0.70 | 90% | 75.83 / 7.58 | 77.33 / 7.73 | 78.83 / 7.88 | 2.67 |
| 0.70 | 80% | 84.93 / 8.49 | 86.43 / 8.64 | 87.93 / 8.79 | -6.43 |
| 0.85 | 100% | 64.50 / 6.45 | 66.00 / 6.60 | 67.50 / 6.75 | 14.00 |
| 0.85 | 90% | 71.34 / 7.13 | 72.84 / 7.28 | 74.34 / 7.43 | 7.16 |
| 0.85 | 80% | 79.88 / 7.99 | 81.38 / 8.14 | 82.88 / 8.29 | -1.38 |
| 0.90 | 100% | 62.94 / 6.29 | 64.44 / 6.44 | 65.94 / 6.59 | 15.56 |
| 0.90 | 90% | 69.60 / 6.96 | 71.10 / 7.11 | 72.60 / 7.26 | 8.90 |
| 0.90 | 80% | 77.92 / 7.79 | 79.42 / 7.94 | 80.92 / 8.09 | 0.58 |
| 0.95 | 100% | 61.04 / 6.10 | 62.54 / 6.25 | 64.04 / 6.40 | 17.46 |
| 0.95 | 90% | 67.49 / 6.75 | 68.99 / 6.90 | 70.49 / 7.05 | 11.01 |
| 0.95 | 80% | 75.55 / 7.56 | 77.05 / 7.71 | 78.55 / 7.86 | 2.95 |

At `M=8`, `s=0.90`, `eff=90%`, `overhead=4.5 ms`, `tau_min = 7.11`, and `tau=7.00` has `max_t_draft = -1.10 ms`. That cell fails even with a zero-cost draft unless `s` rises to about `0.95` (`max_t_draft = 1.01 ms` at `tau=7.00`), which a `0.15 ms` suffix lookup clears.

## 4. 512-expert U(M) curve and tree vs chain trade-off

| M | U(M) | W1 GB | W2 GB s=0.50 | W2 GB s=0.85 | W2 GB s=0.90 | W2 GB s=0.95 | verify ms s=0.90 eff=100% ov=0 | delta ms per extra row |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10.00 | 2.106 | 1.116 | 0.421 | 0.318 | 0.199 | 34.08 | n/a |
| 2 | 19.80 | 4.170 | 2.221 | 0.839 | 0.634 | 0.397 | 38.01 | +3.93 |
| 3 | 29.42 | 6.194 | 3.313 | 1.254 | 0.947 | 0.593 | 41.86 | +3.85 |
| 4 | 38.84 | 8.179 | 4.394 | 1.665 | 1.258 | 0.788 | 45.63 | +3.77 |
| 5 | 48.08 | 10.125 | 5.462 | 2.074 | 1.566 | 0.981 | 49.32 | +3.69 |
| 6 | 57.15 | 12.033 | 6.520 | 2.479 | 1.872 | 1.172 | 52.93 | +3.61 |
| 7 | 66.03 | 13.904 | 7.566 | 2.882 | 2.175 | 1.362 | 56.47 | +3.54 |
| 8 | 74.74 | 15.738 | 8.600 | 3.281 | 2.476 | 1.550 | 59.94 | +3.47 |

`U(M)` matches `512 * (1 - (502/512)^M)`. At `s=0.90`, each extra verify row costs `+3.47` to `+3.93 ms` at `636 GB/s` and `100%` efficiency, with W1 contributing most of the cost (`~1.83..2.0 GB` per added row) and W2 bitmask adding `~0.25..0.31 GB`.

Tree vs chain consequence:

- A chain uses one path, so acceptance is limited by single-proposal agreement. A narrow tree spends extra rows to cover alternate branches at the same depth; it does not change `U(M)` for a fixed row count under independent routing. The extra row cost is real: `M=4 -> M=6` adds `+7.30 ms` target time at `s=0.90`, `eff=100%`, zero overhead (`45.63 -> 52.93 ms`), plus draft depth overhead.
- At `s=0.90`, `eff=100%`, `overhead=3 ms`, `M=4` native MTP-3 (`tau=2.88`, Core-8192 draft `3.62 ms`) is `55.12 tok/s`; `M=6` tree with `tau=3.80` (`draft 3.83 ms`) is `63.59 tok/s`. The `M=6` tree pays `+7.30 ms` verify but gains `+0.92 tau`. The break-even `tau` for `M=6` against `M=4` native MTP-3 at that point is about `3.3`; the tree is worth its extra rows only if real `tau` clears that. It still needs `tau > 5.59` to hit 100 tok/s at `M=6` best case.
- Wide trees above `M=8` are not supported by this verifier and are dominated by `U(M)` cost on a `636 GB/s` cluster. Keep `M <= 8`, and only expand `M` when measured `d_tau * (t_round / tau)` exceeds the added target byte cost.

### Draft scheme costs and tok/s at selected grid points

`tau_ref` values are scenario inputs, not Flash weight measurements. `draft_ms` column is at `s=0.90`, `eff=100%`. Grid headings give `s`, DRAM efficiency, and overhead.

| scheme | M | tau_ref | draft_ms @0.90/100% | @0.90/100%/3ms | @0.90/90%/4.5ms | @0.85/90%/4.5ms | @0.90/80%/6ms | @0.95/100%/3ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| native MTP-3 raw fullhead | 4 | 2.88 | 17.98 | 43.24 | 38.39 | 37.89 | 33.83 | 43.92 |
| MTP-3 DF11+relu2 fullhead | 4 | 2.88 | 12.48 | 47.13 | 41.80 | 41.20 | 36.80 | 47.96 |
| MTP-3 DF11+relu2 Core-8192 | 4 | 2.88 | 3.62 | 55.12 | 48.77 | 47.95 | 42.87 | 56.26 |
| tree M=4 front `(2,1)` | 4 | 3.20 | 2.52 | 62.57 | 55.28 | 54.34 | 48.53 | 63.88 |
| tree M=5 front `(2,2)` | 5 | 3.50 | 2.52 | 63.83 | 56.47 | 55.39 | 49.62 | 65.36 |
| tree M=6 front `(2,2,1)` | 6 | 3.80 | 3.83 | 63.59 | 56.38 | 55.23 | 49.63 | 65.24 |
| MTP-3 + Core-8192 spine M=5 | 5 | 3.40 | 4.83 | 59.50 | 52.76 | 51.79 | 46.46 | 60.87 |
| MTP-3 + Core-8192 spine M=5 | 5 | 4.20 | 4.83 | 73.50 | 65.18 | 63.97 | 57.39 | 75.19 |
| hybrid prose MTP-3 fallback | 4 | 2.88 | 3.82 | 54.91 | 48.60 | 47.79 | 42.74 | 56.04 |
| hybrid code suffix-4 | 5 | 4.00 | 0.15 | 76.24 | 67.29 | 65.96 | 59.00 | 78.13 |
| hybrid edit suffix-7 | 8 | 7.00 | 0.15 | 110.96 | 98.25 | 95.91 | 86.34 | 114.40 |

The full Core-8192 shortlist saves `14.36 ms` of draft time per round versus raw full-head native MTP-3 at `s=0.90`, `eff=100%` (`17.98 -> 3.62 ms`). Without a shortlisted draft head, draft cost alone consumes the entire round budget.

### Exact maximum draft time examples (`t_draft_max = 10*tau - t_verify_ms`)

| grid point | M=6 t_verify | tau=2.88 | tau=3.40 | tau=3.80 | tau=4.20 | tau=6.00 | M=8 t_verify | M=8 tau=7.00 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s=0.95, 100%, 3 ms | 54.44 | -25.64 | -20.44 | -16.44 | -12.44 | 5.56 | 61.04 | 8.96 |
| s=0.90, 100%, 3 ms | 55.93 | -27.13 | -21.93 | -17.93 | -13.93 | 4.07 | 62.94 | 7.06 |
| s=0.90, 90%, 4.5 ms | 63.31 | -34.51 | -29.31 | -25.31 | -21.31 | -3.31 | 71.10 | -1.10 |
| s=0.85, 90%, 4.5 ms | 64.70 | -35.90 | -30.70 | -26.70 | -22.70 | -4.70 | 72.84 | -2.84 |
| s=0.90, 80%, 6 ms | 72.16 | -43.36 | -38.16 | -34.16 | -30.16 | -12.16 | 80.92 | -10.92 |

Negative entries prove the scenario cannot reach 100 tok/s regardless of draft speed. `M=6` at `tau=3.80` is negative in every listed cell. Only `tau` near 6 at `M=6`, or `tau=7` at `M=8` under favorable efficiency and sparsity, leaves positive draft budget.

## 5. Verified host verifier and analytical distribution proof

### Commands run (CPU 4, bounded memory)

```sh
taskset -c 4 prlimit --as=536870912 g++ -std=c++20 -O2 -Wall -Wextra -Werror \
  work/flash-100tps-spec/test_flash_spec_verify.cpp -o /tmp/test_flash_spec_gcc
taskset -c 4 prlimit --as=536870912 /tmp/test_flash_spec_gcc

taskset -c 4 prlimit --as=536870912 clang++ -std=c++20 -O2 -Wall -Wextra -Werror \
  work/flash-100tps-spec/test_flash_spec_verify.cpp -o /tmp/test_flash_spec_clang
taskset -c 4 prlimit --as=536870912 /tmp/test_flash_spec_clang

taskset -c 4 prlimit --as=536870912 clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror \
  -fsanitize=address,undefined -fno-sanitize-recover=all \
  work/flash-100tps-spec/test_flash_spec_verify.cpp -o /tmp/test_flash_spec_san
ASAN_OPTIONS=hard_rss_limit_mb=512:detect_leaks=1 taskset -c 4 /tmp/test_flash_spec_san

taskset -c 4 prlimit --as=536870912 python3 work/flash-100tps-spec/flash_round_model.py
```

Observed results:

```text
GCC 16.2.1:    FLASH_SPEC_VERIFY checks=766 fails=0 hash=c3888e4c5dfced5f verdict=PASS
Clang 23.1.8:  FLASH_SPEC_VERIFY checks=766 fails=0 hash=c3888e4c5dfced5f verdict=PASS
ASan + UBSan:  FLASH_SPEC_VERIFY checks=766 fails=0 hash=c3888e4c5dfced5f verdict=PASS
```

GCC and Clang standard output are byte-identical (`cmp` clean). Peak RSS: about `58 MiB` for the optimized binaries and `331 MiB` for the sanitizer binary, both below `512 MiB`. Observed wall time ranges from about `0.5` to `1.1 s` optimized and `1.4` to `2.7 s` sanitized across repeat runs. The Python model runs on pure stdlib and exits 0 under the same CPU and address-space bound.

### Verifier behavior verified by the suite

- Greedy linear parity for every length `M=1..8` through `verify_greedy_chain`: full accept, mismatch at every depth, EOS accepted, EOS rejected, EOS bonus, `max_tokens` `{0, 1, 2, M}`, tie-break, and zero partial output on NaN / `+Inf` / `-Inf` logits.
- Greedy parity across 10 tree topologies: `chain-4`, `chain-5`, `binary-tree-5`, `star-4`, `skewed-6`, `front-heavy-6`, `caterpillar-6`, `two-chain-6`, `deep-tree-7`, `full-ish-8`. Each topology covers full path, root mismatch, mismatch after first node, branch selection, EOS accepted, EOS rejected, `max_tokens=1`, NaN / `+Inf` / `-Inf` rejection, and tie behavior.
- Tie-breaking uses the exact LA-AA1 `encode_greedy_key` total order: finite FP32 score, `-0.0f` canonicalized to `+0.0f`, and lower global token ID wins ties. Tested at token IDs including `87391/87392`, `174783/174784`, `0/262143`, signed-zero ties, negative score ties, and `262143`.
- General tree validation enforces `M <= 8`, depth `D <= 6`, parent index topological order, distinct sibling tokens, draft probabilities in `[0,1]` with sibling sum `<= 1 + 1e-12`, token IDs below `vocab_size`, and fail-closed error results with zero emitted tokens. Linear chains `M=7, 8` are supported only through the explicit chain entry points, as required by the `M=1..8` linear parity and `D<=6` general tree contracts.
- Sampled verification uses proposal intervals with probabilities `q_c`, acceptance `u_acc < min(1, p_u(x_c)/q_c)`, and residual `r_u(y) = max(0, p_u(y) - sum_siblings q_c * 1[y == x_c])` normalized over all `262,144` tokens. If residual selects a child token, verification continues at that child; otherwise it emits the token as bonus and stops. Tested with explicit `u_acc == p/q` boundary rejection, residual child continuation, last-token selection at token `262142`, EOS accepted/rejected/bonus, `max_tokens`, uniform validation (`[0,1)` only), target normalization validation, duplicate sibling rejection, and broken-parent rejection.
- Rollback descriptor tests verify `accepted_len`, non-contiguous `accepted_tree_path`, `commit_count = accepted_len + bonus_emitted`, and `bonus_token` on a right-chain path `{1, 3, 5}` plus bonus token `0`. The descriptor tells LA-DEC3 to replay GDP rows in path order `{1, 3, 5}` (not flattened `{0, 1, 2}`) and LA-DEC4 to keep only the accepted path rows, dropping rejected siblings `{0, 2, 4}`.

### Exact analytical distribution proof

At a visited parent with target `p`, children tokens `x_c`, and draft probabilities `q_c` with `sum q_c <= 1`:

- proposal child `c` interval has mass `q_c`; acceptance interval has length `min(1, p(x_c)/q_c)`, so accepted child mass is `min(p(x_c), q_c)`;
- residual weight is `r(y) = max(0, p(y) - sum_siblings q_c * 1[y = x_c])`;
- residual total satisfies `R = sum_y r(y) = 1 - sum_c min(p(x_c), q_c)`, which equals the exact rejection mass `(1 - sum q_c) + sum_c (q_c - min(p(x_c), q_c))`;
- continuing into child `c` has total interval mass `min(p, q) + max(0, p - q) = p(x_c)`;
- stopping with a non-child bonus token `y` has interval mass `r(y) = p(y)` because `q_c` is zero on non-child tokens.

This is exact at every visited context, so the conditional output over all root-to-leaf tree paths matches sequential target sampling. Omitting the sibling subtraction makes residual mass exceed the rejection mass and breaks the identity; negative control 1 demonstrates that failure.

Tested families and topologies:

- skewed, flat support (`16` exact dyadic tokens), flat full vocabulary (`262,144` tokens each `1/V`), disjoint support, and identical-sibling symmetric two-chain distributions;
- multi-branch topologies `star-4`, `binary-tree-5`, `front-heavy-6`, `two-chain-6`, and `full-ish-8`.

The analytical checker computes interval acceptance masses, residual balance, exact next-token marginals for every token in `262,144`, exact root-to-node path reach products, exact terminal sequence probabilities over all paths, total probability mass, and max absolute differences versus target. All configurations satisfy `max |P_tree_spec(v) - P_target(v)| < 1e-6` under `double` arithmetic.

In addition, `test_verifier_exact_interval_marginal` enumerates all terminal sequences of a small-support `binary-tree-5` at exact uniform interval midpoints, calls the real `verify_sampled` for every path, and accumulates analytical interval volumes. It checks first-token marginal probabilities against target (`12/32, 8/32, 12/32`), sequence probabilities against target, and total mass `1.0`, all within `1e-6`.

### Negative controls that fail

1. Omitting sibling residual subtraction: the mutant residual policy (`q_c = 0` for siblings after the first) fails the analytical max-error threshold on the multi-sibling star witness while the clean policy passes.
2. Wrong tie-break: a highest-ID-on-tie argmax mutant returns token `200000` instead of `10` on a tied row and fails the lowest-ID expectation and LA-AA1 key test.
3. Crediting rejected EOS as a stop: a sampled mutant that stops on a rejected EOS draft and drops the non-EOS bonus token `20` fails the expected outcome comparison; a real mutant greedy walker that stops on any root child equal to EOS is also caught by the greedy EOS rejection case.
4. Broken tree parent index: `parent[1] = 2` is rejected with `kInvalidTreeShape` by `validate_tree` and `verify_sampled`; a naive validator that only checks `size` incorrectly accepts it and is caught.

## 6. Single decisive measurement on real Flash weights

Run one read-only profiling pass on a dev/build host against the native Mistral 5 Flash checkpoint, using the target and MTP kernels on native published weights. Do not re-quantize, modify, or write weights. Record three numbers together over a fixed set of unfamiliar prose, code, and edit prompts:

1. **Exact `squared_relu` zero rate `s` per layer (`layers.0..91`)**: fraction of intermediate neurons with `up_proj(x) <= 0` (exact zero after squared ReLU) at `M = 1, 4, 5, 6, 8`, reported per layer (mean and worst layer) and split by token type. Also record the dense squared_relu FFN W2 zero rate. This decides whether `s` is `0.85..0.95` as expected or materially lower. Any drop below `0.85` pushes the already tight `M=6` cells out of reach: at `s=0.70`, `eff=90%`, `overhead=4.5 ms`, `M=6` needs `tau_min = 6.83 > 6`; at `s=0.85` it needs `6.47 > 6`; at `s=0.95` it still needs `6.17 > 6`. Only near-perfect sparsity `s >= 0.9857` brings zero-draft `M=6` under `6` in that cell, and with the modeled tree draft cost even `s=1.0` fails there. At `eff=100%`, `overhead=3 ms`, `s=0.85` gives zero-draft `tau_min = 5.72` and `s=0.90` gives `5.59`; with the `3.83 ms` tree draft, clearing `tau = 6` needs `s >= 0.891`.
2. **Native MTP-3 acceptance `tau` on unfamiliar prose**: per-position accept rates `a_1, a_2, a_3` for greedy and `temp > 0`, plus any draft tree or Token-Spine extension acceptance if prototyped. Compare against the exact `tau_min` cells above. For example at `s=0.90`, `eff=90%`, `overhead=4.5 ms`, `M=6` requires `tau_min = 6.33` (above the hard `tau <= 6` limit) and `M=8` requires `7.11`; at `s=0.95`, `eff=100%`, `overhead=3 ms`, `M=6` needs `5.44` and `M=8` needs `6.10`. If real prose acceptance stays near `2.88` or `3.4..4.2`, 100+ tok/s on unfamiliar prose is not reachable with these schemes at `636 GB/s`; the hybrid suffix recipe remains the path for code/editing where suffix matches raise `tau` toward 7.
3. **Real `DF11` bits/weight on actual `layers.0..91` and `output.weight` BF16 tensors**: serialize the actual checkpoint tensors through DF11 (or the exact planned decoder) and record full-container bpw, not the synthetic Gaussian `10.677` estimate. Every `0.677 b/w` change shifts DF11 fixed+head by `1.265 GB`, or `1.99 ms` at `636 GB/s`, which shifts `tau_min` by about `0.20` at 100 tok/s. A materially lower real bpw (for example `10.0` rather than `10.677`) reduces the fixed barrier but does not by itself make `M=4` reach 100 tok/s; it can move `M=6..8` cells into or out of feasibility.

Decision rule after that single pass:

- If measured `tau` at `M=6..8` clears the table's `tau_min` with draft cost included, ship the tree or Token-Spine recipe with `DF11` + exact-zero W2 skip + Core-8192 shortlist head, and validate greedy and sampled parity on real target weights. For the `M=8` suffix/edit recipe with `tau = 7.00` and `0.15 ms` lookup, the exact `s` threshold at `90%` efficiency and `4.5 ms` overhead is `s >= 0.9313`.
- If prose `tau` stays below `5.4..7.1` or real `s < 0.85`, 100+ tok/s on unfamiliar prose is not physically available at `636 GB/s` with this ledger and `10.677 b/w`. Keep the lossless suffix + MTP-3 hybrid for code/editing where long suffix chains can cross 100, and prioritize additional lossless fixed-byte reduction (real DF11 gains, lossless bit-plane/layout compression, or narrower draft-only structures). Do not change target weights or sampling precision to close the gap.

## 7. Limitations

- No GPU, `hipcc`, cluster node, or model weight was accessed. All timings are modeled from the exact ledger; the verifier is host-compiled only.
- The verifier uses `double` target probabilities for the host proof; the GPU sampler integration must pass normalized FP32/FP64-converted probabilities and preserve the same interval order and tie-break key.
- The model's `tau_ref` values for tree, Token-Spine, and suffix schemes are scenario inputs pending real Flash logit traces. Native MTP-3 `tau=2.88` is the prior estimate from `LH-DEC2`, not a fresh weight measurement here.
- Context length for DSA KV defaults to `131,072`; the KV term is small (`0.26 GB` at `M=4`) relative to fixed weights and W1, but it grows at `1M` context and is exposed as a parameter in `flash_round_model.py`.
- `commit_count` in `RollbackDescriptor` counts total emitted/committed tokens this round (`accepted_len + bonus_emitted`, clamped by EOS and `max_tokens`). LA-DEC3 replays `accepted_tree_path[0..accepted_len-1]` rows in order into GDP state; LA-DEC4 keeps only those accepted path rows in DSA KV and drops rejected sibling/descendant rows. The bonus token starts the next round as the known anchor row.
