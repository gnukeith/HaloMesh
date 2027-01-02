# D11 REPORT — exact reuse of active-index schedules (exact but falsified as a material win)

Lane: `work/d152`, core 10, one writer, one job, `ulimit -c 0 -f 16384`, run under
`ulimit -v 460800`; peak RSS 11,828 KiB; wall 5.26 s. No hardware, network, services,
checkout edits, commits, weights or real payloads. Synthetic inputs only. L3 host prototype;
no hardware speed is claimed.

## Decision

A per-user schedule cache can be made **bit-exact** without caching live values, including
constant masks with changed magnitudes, partial repeat groups, cold lookups, invalidation,
cancellation and all-masks-change, but it is **falsified as a material end-to-end win**.

- Exact reuse requires recomputing the effective mask (including static `force_mask` and the
  v4 global `unsafe_mask` exponent escalation) from live activations every call. Only derived
  masks/counts/glists/order are cached; live magnitudes are not.
- On the synthetic TP3-shaped workload (`N=1536,K=2400,G=75`, 10 entries/call), the full
  schedule stage is 106.33 us/call vs 24,621.07 us/call complete matched W2 work:
  `f = 0.004319` (0.432%). Even reducing the schedule stage to zero gives only
  `1/(1-f) = 1.004337` (+0.43%) under fixed overlap; 3x requires `f >= 2/3` even at zero
  schedule cost.
- Cache full hits make the schedule stage 35.93 us/call (0.338x, 2.96x faster schedule
  stage), but still pay the full live scan (36.10 us masks-only). All-masks-change is
  185.18 us/call (1.742x slower than materialized list); cold keys 124.69 us/call (1.173x
  slower); partial 8-neuron repeat 60.25 us/call (0.567x); canceled staging 68.39 us/call
  (0.643x, work discarded). Complete-work ratios fluctuate around 1.0 within host noise
  (-0.4% to +5.9%, max outliers to 40.6 ms), so no complete-work gain is claimed.
- Blocked readers also lose on complete host work: neuron-major bitmask 32/64/128-bit
  1.150/1.120/1.106x baseline; group-major bitmask 1.358/1.350/1.353x; dense-in-block weight
  reads 2.550/2.233/1.885x. Building the neuron-major bitmask is cheaper than glist build
  (43.38 vs 106.33 us), but the consumer penalty dominates.
- Materially distinct fallback: emit active and local-unsafe group masks in the fused
  W1+clamped-ReLU^2 producer, aggregate global unsafe and keep the existing per-call
  materialized glist consumer. It removes the separate live mid scan and scan/launch without
  cross-call cache state; charged overhead is below. It is incremental (<0.5% byte bound plus
  unmeasured launch), not a 3x path. A larger research frontier, static-zero lossless
  compression with exact nonzero intersection, has a charged 1.24x decode byte ceiling and
  severe sector-amplification risk.

## Inputs, references and integrity caveat

Allowed read-only inputs used:

- `neurons/brief.md`, cycle `brief.md`, `frontier.md`, `review policy`,
  `compare-v1/brief.md`, `compare-v1/events.md`, `neurons/manifest.sha256`.
- `neurons/prior/a45.txt` (SHA-256
  `a8522ff73130bcb05ef0ce0a9f6441c7d5a0f1a848c288e6ac473aac72920aef`).
- `neurons/prior/w2_skip_model.cpp`: observed SHA-256
  `d53bfeed09636bb306295e560409c317445a6b6c30e530bf4391e2daa2dfec8d`, matching
  `neurons/manifest.sha256`, **not** assignment pin
  `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`. The file was not
  executed or trusted as a hashed input; the pin mismatch is an unresolved input blocker.
- Implementation snapshots: `neurons/src/relu2_w2_v4/relu2_w2_v4_spec.hpp`,
  `relu2_w2_v4_gfx1151.hip`, `test_relu2_w2_v4.cpp` (v4 layout, force/safe metadata,
  effective-mask/glists/order contract, unsigned/signed-zero escalation and tree order);
  `neurons/src/w1_relu2_fused_v3/w1_relu2_fused_v3_spec.hpp` (fused W1 epilogue and
  wave-ballot mask emission geometry).
- Root public snapshots: `neurons/official-mlp.txt`, `neurons/official-moe.txt`,
  `neurons/official-mxfp4_routed_experts.txt`, `neurons/params.json` (non-gated clamped-ReLU^2
  W1/W2, routed MXFP4 weights, TP3 blocks 2400/2400/2368, top_k=10).

`a45.txt` facts used: zero routed W2 operands 36,378/71,680 = 50.403% (3-row union); static
W2 zeros 120,843,195/154,140,672 = 78.398% including 60,457,939 negative zeros; 0/4,816,896
empty 32-weight groups; combined zero products 294,072,192/330,301,440 = 89.031%; wholly dead
output-specific 32-product groups 238,656/10,321,920 = 2.312%; three-row union has 0/3,136
empty groups of 32 and 16/12,544 empty groups of 8. Therefore at the current 32-block
schedule granularity almost no groups are dead; the benchmark's q=0.5 mask density is more
sparse than this 2.3% dead-group figure, so measured schedule fractions are optimistic.

## Mechanism tested

Per entry `z` (expert, active rows `C`):

1. Recompute effective masks from live mid: `active_word | force_mask[g]`, plus v4 global
   `unsafe_mask` ORed into every `masks[g]` for inputs with exponent field 0/255 or
   `< safe_min_exp[g*32+j]`.
2. Baseline R0: materialize `counts[32]`, ascending `glists[32*G]`, stable snake-balanced
   `order[16]` every call.
3. D11 cache: per-user, per-`(layer, expert, G, epoch, version)` direct-mapped bounded table
   (64 buckets tested; 16-bucket footprint also reported). Each bucket stores two payload
   buffers (double buffering):
   - Full mask equality: return old payload with no writes.
   - Key match, partial mask change: copy unchanged neuron glist rows/counts; rebuild only
     changed neuron rows in the inactive buffer; recompute order; publish by flip. Partial
     repeats at group level map to xor-OR `changed_neuron_mask = OR_g(old[g]^new[g])`.
   - Key mismatch/cold: build all 32 rows in inactive buffer and publish; old active buffer is
     never mutated before commit.
   - Cancellation stages `AfterScan`, `AfterDelta`, `MidRebuild`, `BeforeCommit` return without
     publishing; inactive staging may be dirty, active key/data remain intact. Cold cancel
     leaves no valid entry.
   - Invalidation: `invalidate_all` (epoch bump + logical clear), `invalidate_layer`, explicit
     `scrub_all` zeroes both buffers. Per-user cache objects are separate; no shared cache.
4. Rivals: materialized list per call (R0); group-major blocked mask reads B=32/64/128 bits
   (R1gm); neuron-major transposed blocked mask reads B=32/64/128 bits (R1nm); weight-block
   dense reads of 32/64/128 K elements (1/2/4 groups) when any bit in block is active (R2).
   Consumers preserve per-neuron ascending-g FMA order and fixed step-16/8/4/2/1 tree.

## Verification (all run after final edit)

Command (compile under flock/core 10; g++ itself exceeds 450 MiB virtual address space, so the
run binary enforces 450 MiB virtual):

```
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/10 \
  taskset -c 10 bash -c 'cd work/d152 && ulimit -c 0 && ulimit -f 16384 &&
  export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1 &&
  g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -pedantic \
    -o d11_schedule_model d11_schedule_model.cpp &&
  ulimit -v 460800 && ./d11_schedule_model > run.log 2>&1'
```

Result: `EXIT=0`, `TESTS total=47 failures=0`, `BENCH_INVARIANTS ok=1 unsafe=0`,
`VERIFY complete_all=1`, `RESULT: PASS failures=0`; elapsed 5.26 s, max RSS 11,828 KiB.
Full raw output: `work/d152/run.log`.

Coverage:

- Canonical dense reference vs materialized list, cache cold/hit, and all seven blocked
  consumers (gm32/64/128, nm32/64/128, wb32/64/128): 50 random small cases (G=1..5, C=1..4,
  special scales 0/253/254/255, nibbles, ±0, subnormals, Inf/NaN, signed-zero escalation)
  plus one G=75 case; bitwise output and error flags match. Failed cases: 0.
- Builder fixture matches v4 masks/counts/glists/order (`m0=11,m1=11,m2=14` bit masks;
  counts 2,3,1,3; ascending lists; permutation; wave balance range <=4).
- Cache lifecycle: cold miss; exact repeat full hit returns same payload pointer; constant
  mask changed magnitude full hit returns new live outputs (differs from prior magnitude,
  matches new canonical); partial 8-neuron group toggle reports partial hit/changed=8, reuses
  other 24 rows, matches fresh schedule; all-32-neuron mask change exact; key miss and forced
  bucket-collision eviction exact; layer/all invalidation; all four cancellation stages plus
  key-miss cancel preserve old payload hash and outputs; cold cancel leaves no valid entry.
- Signed-zero magnitude witness (`G=2,N=128`: g0 nibble9/scale0 = -2^-128, g1 nibble2/scale
  127 = +1.0, `safe_min_exp=155`): safe input 2^28 canonical matches; same zero pattern at
  2^-30 escalates unsafe bit and cache rebuilds, matching canonical `+0` bit-for-bit
  (`0x00000000`). Negative control `NaiveZeroMaskCache` (keys only zero/nonzero pattern)
  returns stale `-0` (`0x80000000`) vs canonical `0x00000000`, proving why effective-mask
  comparison is mandatory. One-neuron unsafe change shows partial reuse changed=1.
- Privacy: user A cold/hit; user B same layer/expert/masks misses and gets separate buffer
  (no hit); invalidating A forces A miss while B stays hit; `scrub_all` zeros all payload
  buffers; shared-cache negative control reports cross-user hit=1, showing the per-user test
  would catch a shared cache.
- Order and staging negatives: reversed glist FMA order produces 56 bit diffs on a synthetic
  case; in-place partial update interrupted before commit corrupts the old schedule (128 diffs);
  staged cancellation leaves old schedule intact.
- Memory: double-buffered payload 2,780 B/buffer for G=75
  (`64 + 300 masks + 64 counts + 2400 glists + 16 order`); 64 buckets/user 355,840 B
  (2,846,720 B for 8 users); 16 buckets/user 88,960 B (711,680 B for 8 users); baseline
  workspace 2,780 B/user; one synthetic expert packed weights 1,958,400 B.

## Host timing (L3, 10 entries/call, `N=1536,K=2400,G=75`, q=0.5)

Interleaved forward/reverse rounds cancel drift; schedule stage 15 rounds, complete work 7
rounds; medians with min/max in `run.log`.

| Stage/case | Median us/rep | Min | Max | Relative to schedule baseline |
|---|---:|---:|---:|---:|
| schedule baseline materialized list | 106.33 | 102.95 | 134.93 | 1.000 |
| schedule masks only (live scan) | 36.10 | 31.19 | 46.97 | 0.340 |
| schedule neuron-major bitmask build | 43.38 | 39.80 | 54.94 | 0.408 |
| schedule cache full hit | 35.93 | 30.45 | 42.38 | 0.338 |
| schedule cache diff-magnitude hit | 39.06 | 29.68 | 51.67 | 0.367 |
| schedule cache partial 8 neurons | 60.25 | 50.93 | 83.54 | 0.567 |
| schedule cache all masks change | 185.18 | 184.21 | 208.49 | 1.742 |
| schedule cache cold/new keys | 124.69 | 105.87 | 150.44 | 1.173 |
| schedule cache canceled before commit | 68.39 | 48.60 | 96.76 | 0.643 |
| schedule producer-emit host proxy | 42.09 | 33.84 | 56.67 | 0.396 |
| invalidate all 64 buckets | 0.05 | 0.04 | 0.15 | per session op |
| scrub 64-bucket user cache | 2.48 | 2.08 | 6.00 | per session op |

Stats over measured rounds: hit full=150/miss=0; diff-magnitude full=150/miss=0; partial
partial=150/changed=1200/commit=150; all-change partial=150/changed=4800/commit=150; cold
miss=150/evict=136/commit=150; cancel cancelled=150/commit=0.

Complete matched W2 work (schedule + exact consumer, 10 entries, q=0.5, active pair
executions 12,021*12 tiles = 144,252; active weights 9,232,128 nibble B + 1,152,000 scale B =
10,384,128 B/call):

| Complete case | Median us | Min | Max | Ratio vs baseline |
|---|---:|---:|---:|---:|
| baseline materialized list | 24,621.07 | 23,525.71 | 26,773.87 | 1.000 |
| cache full hit | 24,867.30 | 23,664.01 | 30,482.45 | 1.010 |
| cache diff-magnitude hit | 24,532.33 | 23,445.05 | 38,894.79 | 0.996 |
| cache partial 8 neurons | 26,081.03 | 23,752.44 | 33,175.01 | 1.059 |
| cache all masks change | 25,232.72 | 24,310.22 | 40,583.22 | 1.025 |
| blocked neuron-major 32 bit | 28,305.36 | 26,713.71 | 44,891.19 | 1.150 |
| blocked neuron-major 64 bit | 27,574.35 | 26,636.14 | 42,778.80 | 1.120 |
| blocked neuron-major 128 bit | 27,232.34 | 26,327.31 | 32,303.63 | 1.106 |
| blocked group-major 32 bit | 33,428.36 | 32,635.51 | 37,991.09 | 1.358 |
| blocked group-major 64 bit | 33,242.90 | 33,069.32 | 37,711.64 | 1.350 |
| blocked group-major 128 bit | 33,320.76 | 32,810.15 | 36,523.43 | 1.353 |
| weight-block dense 32 elements | 62,790.77 | 62,173.28 | 64,541.16 | 2.550 |
| weight-block dense 64 elements | 54,968.04 | 52,729.45 | 66,790.87 | 2.233 |
| weight-block dense 128 elements | 46,411.65 | 45,598.02 | 50,414.44 | 1.885 |
| producer-emit proxy + group-major 64 | 32,645.10 | 32,544.34 | 37,228.26 | 1.326 |

Host complete deltas are not resolvable beyond noise and contradict Amdahl's bound from the
measured schedule fraction (some runs show negative deltas larger than the 0.43% upper bound),
so they are reported as noise, not speed. `WORK` counts: group-major bitmask checks 288,000 /
145,920 / 72,960 for B=32/64/128, with 288,000 bit tests at q=0.5; weight-block block checks
9,000 / 4,560 / 2,280, and 288,000 pair executions (2x sparse active pairs). At q=0.5 every
32-block contains an active bit, matching the a45 warning that dense blocks dominate.

## Cost and Amdahl conditions

- Conditional complete speedup is `1/(1-f+f/s+h)`. Measured schedule fraction
  `f=0.004319`; scan-only fraction 0.001466. Even `s=inf,h=0` gives at most 1.00434x.
  Three-x requires `f>=2/3` with `h=0`, or even larger if non-zero lookup/cache cost `h`.
  W2-only work cannot reach 3x under this schedule model; whole-model 3x needs other layers,
  prefill/concurrency or algorithmic work reduction.
- Cache hit still reads every live activation because `unsafe_mask` depends on exponents;
  caching zero positions alone is unsound (signed-zero witness). Cache hit schedule time is
  only 2.96x faster than full list materialization, and `h` is paid on cold (1.17x), all-change
  (1.74x), partial (0.57x), cancellation and invalidation/scrub.
- Persistent memory is not free: 355,840 B/user for 64 double-buffered buckets (2.85 MB for 8
  users); 16 buckets/user is 88,960 B, but bounded collisions increase misses. Session scrub
  costs 2.48 us for one 64-bucket user, invalidation 0.05 us.
- a45 bound: only 2.312% of output-specific 32-product groups are wholly dead, so even a
  perfect schedule skip removes ~2.3% of W2 group work in that sample; our q=0.5 benchmark
  overstates sparsity. Producer/blocked paths cannot change this group density.

## Negative results preserved

- Naive zero-mask-only cache returns `-0` (`0x80000000`) vs canonical `+0` (`0x00000000`) on
  the constant-pattern magnitude witness; rejected.
- In-place partial cache update destroyed by cancellation corrupts the old schedule (128
  output bit diffs); double buffering/staging is required and charged.
- Cross-user shared cache yields immediate cross-user hit; per-user partitioning is required.
- Reversing active-group order changes FMA results (56 bit diffs); ascending glist order and
  fixed tree order must be preserved.
- All-masks-change cache is 1.74x slower than baseline at the schedule stage (extra copy,
  staging, order rebuild, commit); cold-key cache is 1.17x slower.
- All blocked consumers were slower on complete host work (1.11x to 2.55x); host codegen and
  L1 effects are not GPU memory behavior, so this is a host falsification, not a hardware law.
  No hardware timing, launch latency or occupancy claim is made.
- `w2_skip_model.cpp` pin mismatch is unresolved; not executed. No real checkpoint exists in
  this lane; zero densities and block-dead rates are taken only from supplied `a45.txt`.

## Materially distinct mechanism (fallback proposal, charged)

Primary next implementation: **producer-side mask emission** in the fused
W1+clamped-ReLU^2 epilogue (`w1_relu2_fused_v3` geometry extended to v4's safe/force
contract), removing the separate W2 live-activation scan and scan kernel while keeping the
existing per-call materialized glist consumer (no cross-call cache, no live-value cache, no
privacy/invalidation/cancellation state).

Exact contract:

- Each wave owns a 32-neuron W1 output group `ng`. Before storing activation `a` (already in
  registers), each lane checks zero, non-finite, and exponent `< safe_min_exp[e][ng*32+j]`,
  reads static `force_mask[e][ng]`, and elects two 32-bit words per group/entry:
  `active_word` (`a != 0` across active tokens) and `local_unsafe_word` (v4 unsafe bits).
  Writes `active_word[z][ng]` and `local_unsafe_word[z][ng]`.
- The per-call schedule step computes `global_unsafe = OR_g local_unsafe[z][g]`, then
  `effective_mask[z][g] = active[z][g] | force_mask[e][g] | global_unsafe` and builds the
  existing ascending glists/counts/order exactly as v4. This preserves v4's quirky global
  OR of unsafe bit positions across all groups; it cannot be folded into each group's local
  wave without that cross-group OR. No live activation values are cached; every call
  classifies current `a`, so constant masks with different magnitudes and non-finite inputs
  remain exact.
- Charge per 10-entry call (`C=1,K=2400,G=75`), from `WORK`:
  - Saved: separate mid scan read 96,000 B; separate builder kernel launch (latency
    unmeasured, must be measured on hardware); classification loop moves into producer
    (same 24,000 zero/exponent tests, not free).
  - Added in producer: metadata reads 27,000 B (`safe_min_exp` 24,000 B + `force` 3,000 B);
    active + local-unsafe mask writes 6,000 B; 2 ballots per group = 1,500 ballots;
    24,000 classifications; extra W1 registers/occupancy risk unmeasured.
  - Added in W2 schedule step: read 6,000 B masks + 1,500 ORs (global OR + apply) + retained
    glist materialization 24,000 B writes and 16-item pair sort. Blocked consumers are not
    selected because they lost 1.11x-2.55x on complete host work; if a blocked consumer were
    used, glist materialization (24,000 B) would be avoided but consumer penalty remains.
  - Net W2-path traffic change: saves ~90,000 B/call before launch credit, against 10.38 MB
    active weight traffic at q=0.5 (bounded <0.9%; dense/97.7%-active bound <0.5%). Even with
    free launch and zero consumer penalty the complete gain is below 1%, not 3x; it is a small
    constant improvement with no cache/privacy lifecycle. Smallest next implementation: emit
    these two mask arrays in the fused W1 epilogue and feed them to the v4 builder; gate on
    bit-exact parity across denorm modes and a hardware AB/BA benchmark before retaining.

Larger but riskier frontier (L1 arithmetic only, not implemented): lossless static-zero
compression of native W2 with exact nonzero activation intersection. Using a45 per-expert
geometry (`N=1536,K=7168,G=224`, 11,010,048 weights, 5,849,088 native B/expert), zeros
78.398% and combined nonzero products 10.969%: store a 1-bit zero/nonzero bitmap (1,376,256 B),
preserve inverted nibble 0-vs-8 zero-sign bits (1,078,957 B) to satisfy exact byte inversion,
pack nonzero nibbles (1,189,196 B), per-32-block prefix offsets (688,128 B), and retain scales
(344,064 B, validated) = 4,676,601 B/expert (80.0% of native; only 20% storage reduction).
Runtime read per active 32-block assumes bitmap 4 B + prefix 2 B + scale 1 B + packed nonzero
nibbles 3.46 B = 10.46 B vs native 17 B (38.5% read cut, model byte ceiling only ~1.24x if W2
is half of total bytes; compute terms fall to ~10.97%). **Charge the failure risk:** variable
packed nibble offsets likely suffer 32 B sector amplification per random block unless staged
coalesced/sequential; exact inversion, scale-0/253/254/255 rejection, padding, non-finite
activation escalation and safe-zero guards must be proven; peak pack memory and offline
validation cost are not measured. It still cannot reach 3x from W2 alone.

## Evidence level, limitations, next consumer

- L1 math: Amdahl condition, 3x threshold (`f>=2/3`), byte/operation accounting, R4 arithmetic.
- L2 simulation/model: exact effective-mask semantics, signed-zero witness, blocked-read
  block-test/term counts, cache lifecycle scenarios.
- L3 host: 47-test bitwise parity suite and interleaved CPU timings; baseline host CPU
  variability ±1-5% means complete-work deltas <0.5% are not measurable here.
- Not verified: hardware GPU/RDNA denorm modes, launch latency, register/occupancy impact,
  real checkpoint dead-group rates, full-model or prefill/concurrency 3x behavior, full
  native checkpoint presence. No `a45` real payload inspection.
- Next named consumer: W1+ReLU^2 fused kernel + W2 v4 gated kernel owner; smallest hardware
  protocol is synthetic packed experts on a dev GPU host, bitwise parity over all four denorm
  modes, cold-cache AB/BA interleaved builder/consumer and producer-mask variants, with cache
  hit/miss/cancel workloads and independent review before any deployment.
- Retention: do not retain the cross-call cache mechanism. Retain the per-call materialized
  glist path as control; evaluate producer-side mask emission only if hardware measurement
  beats the materialized builder without W1 occupancy regression.

## Red-flag scans

- `ml_redflag_scan.py --files d11_schedule_model.cpp d11_tests.inc d11_bench.inc PLAN.md REPORT.md`:
  1 CHECK (`SEED`, `d11_tests.inc:668`) — **Justified**: deterministic ordered negative-control
  search over 12 synthetic seeds for a reversed-order FMA witness; first witness (56 diffs) is
  reported, no metric or cherry-picking involved.
- `perf_redflag_scan.py --files d11_schedule_model.cpp d11_tests.inc d11_bench.inc`:
  28 hits (1 HIGH, 27 CHECK). HIGH `DEBUG_BUILD` at `d11_schedule_model.cpp:3` — **False
  positive**: the matched text is the build comment; actual compile uses `-O2` with strict
  IEEE flags. `ATOMIC_OR_VOLATILE` (`g_sink`) — **Justified**: benchmark-only sink prevents
  dead-code elimination; no engine hot path. `BENCH_FEW_RUNS` (`int reps = 0`) — **False
  positive**: struct field; actual runs use 15 schedule rounds and 7 interleaved complete
  rounds. All `LOGGING_IN_PATH` hits — **Justified**: `printf` only in host benchmark/test
  reporting, never in a production kernel or token loop.

## Artifacts

- `work/d152/PLAN.md` — pre-implementation plan.
- `work/d152/d11_schedule_model.cpp` — model, cache, consumers, weights, routes.
- `work/d152/d11_tests.inc` — exactness/lifecycle/negative-control tests.
- `work/d152/d11_bench.inc` — synthetic workload, interleaved timings, accounting.
- `work/d152/run.log` — raw observed output from the final command above.
- `work/d152/SHA256SUMS` — checksums of above artifacts (generated after this report).
