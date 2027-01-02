# D269 REPORT — one-phase canonical gate in the production path and D225 caller

Critical A engineering · owner `work/d269` · lock/core 1 · L1/L2/L3 host only.
Decision: **keep the D161 one-phase canonical gate over the MB4 two-phase gate and the
original Y21 path**. It closes every agreement/order/refusal case tested before any peer
blocks, retains the production timeout, and removes one rendezvous per group; no speed
claim is made.

## Replay

    cd work/d269 && bash run.sh

`run.sh` verifies the pinned Y21 manifest (`a52b7fdd24c1ecadf0aaec499d22e0f3a5d6f1506e8d46633e5fa1af31651a17`)
and the D161/MB4/D225/agreement manifests, extracts source-bound slices for three arms,
builds g++ 16.2.1 and clang 23.1.8 with `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror
-fno-fast-math -ffp-contract=off -pthread`, runs under `flock -x limits/1 taskset -c 1`,
and compares normalized logs. All three arms end `failures=0`:

| arm | source | digest | checks |
|---|---|---|---:|
| orig | pinned Y21 candidate (no gate) | `49d78896ea8698cb` | 6553 |
| mb4 | Y21 + `Q/mb4/candidate.patch` (two-phase gate) | `b12ed387ba73f9b4` | 6584 |
| new | Y21 + `candidate.patch` (D161 one-phase gate + exact hybrid) | `fe58eb3c3d8cb28e` | 6584 |

`results-<arm>-{g++,clang++}.txt` are byte-identical after timing normalization.

## Production delta (`candidate.patch`)

`candidate.patch` applies to the pinned Y21 candidate with `patch -p1 --dry-run --fuzz=0`
and zero offset; applying it to a copy reproduces `new/` byte for byte. It changes only:

* `runtime/src/dspine2_group_gate.hpp` (new, D161): fixed 296-word/1184 B record
  (24-word header + 16 fixed 17-word zero-padded slot lanes), one equal-byte allgather,
  exact `memcmp` of all three records, sorted error precedence, terminal on every exit.
* `runtime/src/spec.cpp`: D161 scope plumbing in `propose_batch`, `resolve_drafts`,
  `run_drafts_budgeted` (same gate hooks as MB4; no central oracle).
* `runtime/src/runtime_internal.hpp`: forward declaration + default gate parameter on
  `run_drafts_budgeted`; Y21's `dspine2_merge_topk(..., max_depth)` declaration untouched.
* `runtime/src/dspine2.cpp`: D161 exact 84 B hybrid lanes (`magic,status,ext_lens[16],
  toks[15]`, exact `memcmp`) replacing the old 32 B FNV digest. Y21's fast unordered merge
  and `max_depth` skip remain byte-identical; `engine.cpp`, `forward.cpp`, and
  `runtime/tests/test_runtime.cpp` are unchanged.

`engine.cpp:1323` still sets `rc.collective_timeout_ns = 1000000000ULL`; neither gate
overrides it (gate allgather uses the default; MB4 inline uses `exchange_inline(...,0)`).

## Caller integration (`caller.hpp`, `d269.cpp`)

The D225 central `Gate::decide` oracle and `gate_admit` were deleted. `Fixture` now drives
the extracted production `propose_batch`/`resolve_drafts`/`run_drafts_budgeted` through
the actual production gate functions; `allgather_equal_bytes`/`exchange_inline` are only
a three-rank byte transport with a configurable model timeout (25 ms) and no equality
decision. `mock_runner` was replaced by the production-shaped `run_fixture_drafts`.
Y21's merge/selectors/rollback/callback checks and the D225 positive matrix, ragged/clip,
EOS, sink/callback, merge parity (`cells=80616 mismatches=0`), and plan/mode controls are
all preserved and pass on all arms.

## Required cases (g++ results; clang identical)

* **All 8 rounding triples + narrower owner**: `orig-wide` UUN stock control keeps the
  original failure `offers=2/2/1 entries=1/1/0 status=0/0/9` (gate=0). With the gate
  (mb4/new) UNN/UUN/UNU are unanimous `9/9/9 entries=0/0/0`; NNN/NUN/NNU/NUU/UUU pass
  `0/0/0 entries=1/1/1`. NUU (narrower owner) has offers `1/2/2` and still passes.
  Orig arm gate=1 reproduces the asymmetric stock outcome (e.g. `4/4/9 entries=1/1/0`).
* **D225 silent permutation**: suffix=0 rank2 request swap keeps stock `status=0/0/0
  emitted=2` (the reported 6→2 silent loss); new/mb4 reject `9/9/9 entries=0/0/0 emitted=0`
  with zero projection/packet/merge/hybrid/inner work. Eager gate rounds: new 1, mb4 2.
* **Disjoint suffix hits** (rank0 slot0, rank1 slot1 suffix hits, anchors preserved):
  new/mb4 `9/9/9 entries=0/0/0`, all work counters 0; orig asymmetric `4/9/4 entries=1/0/1`.
* **Reversed slot mapping** (rank2 `seq.slot` swapped): eager/def new/mb4 reject
  `9/9/9 entries=0/0/0` no work; orig `0/0/9 entries=1/1/0` (eager) / `4/4/9` (deferred).
  Deferred request-order swap without slot change is harmless (`0/0/0 entries=1/1/1`,
  all streams equal), matching plan-order resolution.
* **Identical seq with unequal anchor**: eager/def new/mb4 `9/9/9 entries=0/0/0` no work;
  orig eager silently passes `0/0/0 entries=1/1/1 cb=6`, orig deferred `4/4/9 entries=1/1/0`.
* **Pre-entry refusal** (rank2 invalid dfly predecessor): new/mb4 `9/9/9 entries=0/0/0`
  no work; orig `0/0/9 entries=1/1/0 cb=2` (eager) / `4/4/9` (deferred).
* **Terminal refusal** (rank2 has no work while peers group): new/mb4 `9/9/9 entries=0/0/0`
  no work; orig `0/0/0 entries=1/1/0 cb=2` (eager) / `4/4/9` (deferred).
* **One late local error** (rank2 fails after one admitted group): new/mb4 `9/9/9
  entries=1/1/1`, one group of work (`proj=pkt=merge=hyb=3 inner=2`), callbacks=0, emitted
  empty, all terms 4; gate rounds 2 (new eager)/3 (new def), 3 (mb4 eager)/4 (mb4 def).
  Orig leaves peers committed: `0/0/9 entries=1/1/1 cb=6`.
* **One unavailable peer**: new/mb4 present ranks `4/4/99 entries=0/0/0`, gate timeout
  count 2, wall ~25.1 ms, projection/packet/merge/hybrid/inner 0. Orig present ranks enter
  the group `entries=1/1/0` with `proj=2 pkt=2 inner=1` and wall ~225 ms.
* **Direct production gate unit**: terminal error precedence `status=7/7/7` (rank1 error
  wins over record mismatch), group-vs-terminal kind mismatch `9/9/9`, absent peer timeout
  `4/4/0` in ~5.1 ms with configured 5 ms (production 1 s retained).

## Counts, bytes and measured host costs (351 run_positive steps; 243 cand + 108 stock)

Cand steps contain 225 admitted groups (hybrid exchange count); 18 steps have no group.

| arm | gate rounds | gate bytes/rank total | bytes/rank per bs2 group step | hybrid rounds | hybrid bytes/rank | hybrid B/round | gate host total3 | hybrid host total3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| orig | 0 | 0 | 0 | 225 | 7200 | 32 | 0 | ~0.88–0.91 s |
| mb4 | 936 | 138096 | 448 (3×96 inline + 2×80 body) | 225 | 7200 | 32 | ~1.02–1.11 s | ~4.3 ms |
| new | 711 | 841824 | 3552 (3×1184 allgather) | 225 | 18900 | 84 | ~1.04–1.08 s | ~4.8 ms |

Exact deltas vs MB4 over the matrix: **-225 gate rounds** (one per group step: new 3 vs
MB4 4 per deferred group; 711 = 675 group rounds + 36 no-group terminal rounds, 936 = 900
+ 36); **+703,728 B/rank total** (`841824-138096`); per bs=2 group step **+3104 B/rank**
(448→3552), per no-group step **+2176 B/rank** (192→2368); hybrid **+52 B/rank/round**
(32→84, +11,700 B/rank over 225 rounds). `gate_bytes_total` is 3× the per-rank value
(2,525,472 new vs 414,288 MB4). Host totals are the sum of the three ranks' measured
condvar/allgather/exchange wall time in this host model; scheduling noise dominates the
small hybrid difference and no device or fabric speed is inferred.

## Limits / gaps / next

Evidence is L1/L2/L3 host only: mock projection, merge, verify/rollback and token state;
no HIP/ROCm, RDMA, weights, model parity, TTFT/decode, or real hardware timing. The
transport model reproduces equal-byte rendezvous, length/sequence checks and a fatal
timeout; it is not real `libibverbs`. Coordinator owns cross-build; next named test is
the isolated three-node fault matrix with real `exchange_inline`/`allgather_equal_bytes`
at bs=2/8/16 measuring RTT, TTFT and decode tok/s with the four-dimensional contract.

Artifacts: `PLAN.md`, `REPORT.md`, `candidate.patch`, `caller.hpp`, `d269.cpp`,
`extract.py`, `run.sh`, `results-{orig,mb4,new}-{g++,clang++}.txt`, `new/`, `mb4/`,
`inputs.sha256`, `manifest.sha256`.
