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
