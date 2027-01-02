# D233 · sampling keys + first delivery in the held cohort

Scope: `work/d233` only, lock/core 1, no upstream execution, no Cargo/HIP.
Inputs B (read-only): Q/mb8 (patch + model + results), Q/mb7-replay,
Q/a154 (serial.cpp/oracle.py), V=`reference-v8/kernels/runtime/src/{forward.cpp,math.cpp,runtime_ops.hip,runtime_internal.hpp}`,
H=`reference-v8/control-plane/src/ffi.rs`. Pins in `inputs.sha256`.

## Claim / falsifier

Claim: the only per-token RNG coordinates that reach V are
`step_id` (H `next_step_id`), `seq_id`, `emit_index` (`s->emitted`), plus `sp.seed`;
MB8 changes `step_id` per request (final and first decode) and batches 8 decode
rows, while greedy has no RNG input. Held finals are real emissions; refused
requests have no V call.

Falsified if any of:
1. our H-patch schedule disagrees with mb8/results (counts/refusal/first steps)
   or mb7-replay rows, or a refusal read in `ffi.rs` disagrees with the trace;
2. key/token from C++ V formula disagrees with the independent Python oracle
   on any including seed/temperature mode/EOS/cancel/late event;
3. a positive-T case shows same first coordinate but different token, or
   different key never changes token in our witness (then strengthen seed/row);
4. a refused request is assigned a key/token, or EOS/cancel changes a step_id
   contrary to pending-cancel packing in `run_prefill_batch`/`run_decode_batch`;
5. greedy differs on identical row, or any formula ignores the `step_id`
   multiplier difference (base `step*G` vs filtered `seed^step`).

## Schedules (8 x 409,600, max 8192, grant 4096)

* `serial`: one request alone; 100 pure grants; final call100 emit0; decode1 call101 emit1.
* `h_orig`: shipped H priority completes seq1 call100, 7 cold deadline refusals
  (no engine call / no key), seq1 decode101 emit1; seq2..8 no V key.
* `h_mb7`: initial rotation grants seq2..8 one 4096 chunk; seq1 calls9..107 final;
  seq1 decode108; seq2..8 refused after 4096 rows (no final key).
* `mb8`: 792 non-final grants (99 each), finals 793..800 seq1..8, release before
  decode call801 (8 rows, emit1); held seq1..7 after their final.
* `mb8_late400`: non-cold seq9 (1024, max4) admitted before call401; seq1 final
  call401, seq2..5 touched/then refused, seq6..8 untouched, seq9 final call403
  (conditional on mixed cap yielding 512; if smaller, later — explicit unknown).
* `mb8_eos1` / `mb8_eos7` / `eos0`: forced EOS token1; terminal Stop at first
  emission; cancel packed into next step, no step_id shift; eos id 0 disables.
* `mb8_cancel150`: cancel seq2 inside call150; packed cancel on call151; fresh
  seq9 admitted call152; 7x99 + 51 rotation + finals 844..851; decode852.

## Executable and checks

`d233.cpp` implements the H loop above + exact V sampler (base seed, filtered
`filtered_rng`, Gumbel rank hash 43104/43104/43072, greedy tie smaller) and
emits event TSV with call/step, slot row rank, key/counter/word and tokens for
seeds/modes. `oracle.py` independently recomputes all keys/tokens and expected
schedule constants. Compile `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror
-fno-fast-math -ffp-contract=off` under `flock -x limits/1 taskset -c 1`.
Tie row `{0:0,1:0}` rest `-1000`, T=1 unfiltered/K=2/p=1/p=0.9. EOS row `{1:100,0:0}`.

## Delay model / unknowns

Host call positions are measured by trace: `call c` (=step_id), `row r/R`,
callback order V `flags&EMIT` rows. Durations unknown: `d_1..d_c`,
callback offset `f_{c,r}` (0..d_c), client wake/SSE `w>=0`. Report exact position
and symbolic `sum_{j<c}d_j + f_{c,r} + w`; synthetic mb8 24.576ms only as labeled
conditional. Gaps: device logf bits/platform, cache/prefix state, M=1 vs M=8
head arithmetic for greedy decode (projection path differs), real wall timings,
pre-existing outputs/qualification.
