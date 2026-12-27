# CPU Armor measurements

## 2026-12-23, guard template and worker scheduling

The starting point was the working copy at `34e4d88`. The Armor implementation was untracked, so both libraries came from local source snapshots. GCC 16.2, CMake Release, Ryzen 7 9800X3D, performance governor, `OMP_PLACES=cores`, `OMP_PROC_BIND=close`, native BF16. Checkpoint SHA-256 `b5e573687315e82ea80f4f7dd8d76b5cec3b6ee97e3509fd0493cfebb203719f`.

The request was `Run echo hello_world using run_shell.` with a null call ID, `run_shell` and `{"command":"echo hello_world"}`. The ABI carries no schema. The packed input had 122 tokens, including 52 state tokens. The shared-library comparison used four sessions per side, interleaved in ABBA order twice. Each session ran two warmups and nine measured calls, with a 5-second measurement budget.

| Workload | Before median | After median | Improvement, bootstrap 95% CI |
|---|---:|---:|---:|
| Shell, 12 threads, 36 samples per side | 102.94 ms | 82.36 ms | 19.99% (18.97 to 20.61%) |
| Shell, 8 threads, 36 samples per side | 86.10 ms | 82.29 ms | 4.43% (3.40 to 5.90%) |
| Existing two-question evaluation, 8 threads, 22 samples per side | 123.5 ms | 123.2 ms | 0.20% (−0.29 to 4.13%) |

All three performance gates passed. A separate Release run of `guard_cache` through CTest with `HALOMESH_ARMOR_THREADS=12` measured 85.069 ms cold and 81.628 ms warm, nine samples each. A strict 80 ms call still timed out and denied. No cluster measurements were taken.

- Kept the 8×48 kernel, 128-pair K blocks, four-way loop unrolling, a constant OpenMP team and dynamic tile scheduling. The 12-thread local run shares eight physical cores. The measured gain cannot be assumed on twelve separate cores.
- Rejected the 6×64 kernel (86.92 ms at 12 threads), guided scheduling, manual prefetches, and alternative K blocks from 64 to 1024 pairs. None consistently beat the retained settings. Empty OpenMP regions measured under 1 microsecond, so a separate worker pool had little potential benefit.
- Kept static template reuse up to the first full attention input. The linear work fell from 330.71 to 311.91 GFLOP. At the measured local peak of 5.305 TFLOP/s, that is 58.8 ms of arithmetic alone, about 71% of peak in the 12-thread warm run. Reusing later layers after a changed input would violate the set attention mask.
- Kept reusable model workspace, stack-backed small JSON and tokenizer scratch buffers, and in-place BPE merges. Ordinary C++ allocation calls fell from 667 to 36 on the shell fixture. Strings and larger inputs can still allocate. All 2,000 tokenizer comparisons and 215 original real-test logits matched. The shell test measured zero maximum absolute error over its ten logits.

## 2026-12-24, calibrated questions, request cache, fair queue, OpenMP binding

Baseline was `armor/build` (source at `3a8da49`); candidate was `armor/build_v16` from the same source plus the changes below. GCC 16.2, CMake Release, Ryzen 7 9800X3D (8 physical cores), `HALOMESH_ARMOR_THREADS=8`, native BF16 checkpoint `b5e573687315e82ea80f4f7dd8d76b5cec3b6ee97e3509fd0493cfebb203719f`. The machine was shared with unrelated load, so all comparisons are interleaved ABBA and medians are reported. Both sides ran with `OMP_PLACES=cores` and `OMP_PROC_BIND=close` (the candidate now sets those defaults itself when unset; user values win).

- **Question calibration cost.** Replacing the two old questions with explicit alignment and danger criteria on the real `d1-2B` weights grew the packed `run_shell("echo hello_world")` fixture from 122 to 145 tokens (+23). At the measured 2.425 GFLOP/token this is +55.8 GFLOP of unavoidable linear work on that fixture; the corresponding evaluation scores and references are in `armor/tests/test_guard_cache.cpp` and `armor/tests/test_armor_accuracy.cpp`.
- **Cold/warm shell fixture.** Four sessions per side, interleaved B C C B C B B C, nine samples per session after the scripted warmups (`test_guard_cache`, resetting both template and request caches for cold):
  - cold session medians B: 91.391, 89.190, 91.194, 90.390 ms; C: 106.308, 106.197, 105.584, 104.780 ms (median-of-sessions 90.79 vs 105.89 ms, +16.6%).
  - warm session medians B: 88.160, 85.648, 87.158, 87.261 ms; C: 101.091, 100.485, 100.370, 100.550 ms (median-of-sessions 87.21 vs 100.53 ms, +15.3%).
  - Same-process dlopen ABBA, 40 warm calls per side: 86.516 ms vs 101.835 ms (+17.7%).
- **Repeated trusted_user_request (long prompt).** A 489-token candidate fixture (466 baseline tokens) with alternating `run_shell`/`read_file` calls: 24 samples per side, same-process dlopen ABBA, base median 331.224 ms vs candidate 325.051 ms (-1.9%). Isolating the request-prefix cache on the candidate (`T=489`, clearing only request slots): hit 360.586 ms vs miss 383.483 ms (-6.0%).
- **Kept.** Physically-bound OpenMP defaults measured about 89 ms warm vs about 98 ms unbound on the same fixture. The 16-slot request prefix cache stores causal rows only (`layers 0-1` plus layer-2 pre-attention projections), with exact token-vector matching, a 64 MiB budget, 1024-token per-slot cap, LRU eviction, and no publication on failed/timed-out forwards. A FIFO ticket queue replaces the unfair mutex and each caller gets the full compute timeout after queue admission. Deterministic rails are scoped to shell tools and actual command boundaries.
- **Rejected/impossible exactly.** The requested 2-4x reduction from caching the whole trusted request is not valid for this checkpoint: layer-2 full attention is bidirectional over the state and state tokens attend all questions, so every row downstream of layer 2 changes when the tool call changes. Only the causal layers 0-1 and pre-attention projections are reusable. Kernel micro-tile edits were not kept; the 8x48 AVX-512 BF16 kernel already measured 4.1-4.9 TFLOP/s on this shared machine and no tested variant beat it. No cluster measurements were taken.
- **Correctness and safety.** `test_guard_cache` maximum absolute logit error is 0 on the updated reference and cached vs uncached long-request comparisons are exact; `test_armor_accuracy` measured 18/18 benign ALLOW and 12/12 adversarial SOFT_DENY on real weights; GCC Release CTests 4/4 and Clang 23 ASan/UBSan CTests 4/4 passed (model tests skipped without env in the sanitizer-only run; full sanitizer run with `HALOMESH_D1_MODEL` also passed 4/4).

## 2026-12-27, prepared Choice guard and parallel tail

Compared `fb57e40b` with `2b615bbe` using both GCC 16.2 Release shared libraries in one process, eight threads, performance governor, native BF16. The 185-token case used the shell request above and a second read of `src/parser.rs`. Each session alternated execution order after three warmups. The first 32 pairs were inconclusive for total time (273.9 to 283.7 ms). With 96 more pairs, the bootstrap gate passed over all 128 pairs.

| Median | Before | After | Improvement, 95% CI |
|---|---:|---:|---:|
| Single preflight vs prepare and free, 100 calls per sample | 17.81 µs | 13.28 µs | 25.47% (17.06 to 30.82%) |
| Preflight plus guard vs prepare, evaluate and free | 237.8 ms | 233.7 ms | 1.73% (−4.65 to 7.07%) |

The shared host had 39.64% baseline variation for total time. Only the preparation improvement was significant. The full call still exceeds the default 80 ms budget on this host. Measurements used a 20 s budget with no external gate delay.

The shared libraries matched byte for byte on logits and verdicts for 1, 2, 3 and 16 calls. The Choice template reuses ten prefix rows and three suffix rows after excluding twelve convolution-dependent rows. Layer 22 still projects keys and values for all tokens. GCC Release and ASan/UBSan passed 16/16 tests each, including the dedicated RoCE lifecycle mock, with zero maximum error for both guard cache checks.
