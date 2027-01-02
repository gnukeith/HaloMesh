# D129 REPORT: production random-tape indexing, one reject among seven successes

**Decision.** A111's fixed-seed mismatch is **REPRODUCED** under V's production
RNG key equations: at H=10, j=2, seed 77 the recovered lane (seq 1) first differs
from K3 at output 6, and the seven other lanes match. This is **seed replay**
divergence, not a target-law failure. A111's `vkey`/`qkey` IDs and mix domains
match production for the modeled lossless general-q path; wrong IDs are not the
cause. A111's host fixture still carries explicit assumptions (q=p, dense path,
initial emitted=1, consecutive shared step ids, permissive DFly caps) that must
stay scoped. No review authority, approval, hardware, speed, or parity claim.

## Production derivation (V, read-only)

* `forward.cpp:496-501` `mix64(x)` adds `G=0x9e3779b97f4a7c15` before the
  splitmix finalizer. `spec.cpp:12-19` `mix64(x)` omits that initial add.
* `forward.cpp:3139-3141` (dense lossless verify) and `forward.cpp:2493-2495`
  (sharded lossless verify) use the identical key:
  `Rng(mix64_forward(seed ^ step_id*G ^ (seq_id<<32) ^ uint64(emitted+r) ^ 0xD1B54A32D192ED03))`.
  `r` is the row index within this slot's run, not global row/slot/position.
* `spec.cpp:930-931` (dense DFly sampled draft) and `spec.cpp:129-130`
  (sharded DFly sampled draft) use:
  `Rng(mix64_spec(seed ^ step_id*G ^ (seq_id<<32) ^ uint32(emitted*131+1000+j)))`
  with `j` the one-based draft depth (loop `j=1..count`, `spec.cpp:878-907,909-938`).
* Proposal timing: `forward.cpp:3034-3040` calls `propose_batch(...,plan.step_id)`
  from `finish()` at `forward.cpp:3322`, after `sink.emit` at `forward.cpp:3295-3298`
  increments `emitted` (`forward.cpp:2751`). Thus drafts verified at step S were
  proposed at the end of step S-1 with proposal step `S-1` and post-emit
  `emitted`; verification uses step `S` and `emitted+r` at the start of step S.
* `math.cpp:191-199`: `Rng::next` does `state += G`, splitmix; `uniform01` is
  `(next >> 11) * 0x1.0p-53`. `runtime_internal.hpp:375-381`: seed 0 maps to `G`.
  `math.cpp:674-687`: `sample_distribution` scans cumulative double mass with
  `u*total` and strict `<`.
* `forward.cpp:3133-3200`: row `r+1<count` is a draft: draw `u`; accept iff
  `u*q[d] < p[d]`; otherwise residual `(p-q)+` normalized and sampled with the
  same Rng's next draw. Last row (`r=count-1`) is the pure-target bonus draw.
* Other production domains are distinct: `forward.cpp:503-506` `filtered_rng`
  (uses `seed^step` twice mixed, no DOMAIN), `forward.cpp:554-566` gumbel path
  whose kernel keys `splitmix(seed ^ counter*G ^ rank<<48 ^ r<<32 ^ token)`
  (`runtime_ops.hip:1667-1679`), and `count==1`/OneHot verification dispatched
  at `forward.cpp:3093-3098` through `verify_one_hot`/`sample_row`
  (`runtime_internal.hpp:1636-1646`, `forward.cpp:2337-2343`). This test excludes
  those paths.
* Valid-plan bounds: `runtime_internal.hpp:110,123-124,750` give
  `kSpecBatchRows=576`, `kSpecMaxRows=513`, `kSpecSlots=8`, `kDflyRows=6` (so
  `k<=5`). `engine.cpp:1733` enforces consecutive `step_id == last_step_id+1`.
  `runtime_internal.hpp:657-678` + `engine.cpp:1174-1175` show production default
  adaptive caps (`max_active=3`, `multi_k=2`) return 0 drafts with 8 active lanes
  unless configured/permissive; A111's quota() is an experimental allocation.

## Execution (L1 math + L2 host simulation; no engine/hardware run)

`tape.py` derives the equations above independently (no a111 import) and runs
the 8-lane fixture (`a111/recovery.py:58-60` law, `pos=409599`, `emitted=1`,
lane seq 1..8, reject at lane 0 row r=1 i.e. one-based j=2) under two valid plans:

* K3 widths per pass `[[3]*8, [3]*8, [3,1,1,1,1,1,1,1]]`; rows `32,32,18`.
* recover widths `[[3]*8, [5,3,3,3,3,3,3,3], [1]*8]`; rows `32,34,16`.
* Both: 8 slots, rows <=576, k<=5, token_count<=513, consecutive step ids
  101,102,103. Seven peers accept all offered drafts; lane 0 rejects once.
* Keys verified against A111 formulas: 1776 verification tuples and 2304
  proposal tuples match exactly, including seed-0 fallback and uint32 wrapping
  in non-overflow range.

Observed (full log `results.txt`):

* Seven peers: histories and per-row tapes identical across schedules.
* Lane 0 outputs:
  K3 `[1839,664,1098,1035,1818,39,922,1174,311,1318]`
  recover `[1839,664,1098,1035,1818,38,870,483,1683,274]`
* First unequal output = **6** (A111 claim 6). Prefix outputs 1..5 identical.
* At output 6 both schedules use the same verification key
  `0xb95050f8cfe51e1c` (step 102, seq 1, emitted+r = 3+3 = 6, DOMAIN) and same
  first draw `u1=0x1f4a7f78d62012`, and the same target `pdist ((38,.75),(39,.25))`:
  - K3 row r=3 is the **bonus**: token 39 = draw(p,u1).
  - recover row r=3 is **draft 4**: proposal key `0xe51ae2fff75a11a1`
    (`step=101, seq=1, emitted=3, j=4`, spec mix64) draws token 38 with
    `u_prop=0xcf014c54c889b`; verification accepts it via `u1*qd<pd` (q=p) and
    consumes only the acceptance draw. Both tokens are exact p samples; only the
    RNG IDs/role differ.

## Target law vs seed replay vs host assumptions vs wrong IDs

* **Target law (L1 exact).** 81 dyadic `(p,q)` finite-support checks, including
  overlap and degenerate weights, verify
  `sum_d q(d) min(1,p(d)/q(d)) + (1-sum min) * residual_normalized = p` with
  exact `Fraction`. Output 6 has identical `p` in both schedules. A q=(1/2,1/2)
  probe at output 6 still has exact output law `p={38:3/4,39:1/4}` while changing
  the fixed-seed acceptance path. Finite-precision engine sampling is not proved
  by these exact rational fixtures (production p/q are doubles and uniform01 has
  53-bit granularity; boundary rounding is untested).
* **Seed replay (reproduced).** Production keys bind `step_id`, `seq_id`,
  `emitted+r`, row role, and proposal `j`; bonus and draft rows consume the same
  key differently. Fixed-seed token equality across a changed schedule therefore
  is not an invariant. A schedule-specific fixed seed is deterministic: repeated
  K3 and packing-permuted schedules give identical histories/tapes.
* **Incorrect host assumptions (bounded).** The mismatch result depends on:
  synthetic 2-token law and q=p except the disjoint fault (general q may reject
  and consume a second draw; output 6 q probe changes acceptance path);
  dense/sharded lossless general-q domain only (filtered/gumbel/OneHot/count==1
  use different keys); initial `emitted=1`; shared consecutive step ids 101..103
  and same pass count (step_id+1 or emitted+1 changes the tape); all 8 lanes
  active with permissive DFly caps, no EOS/max_tokens/context clipping, suffix,
  deferral, or intervening batch; synthetic IDs/state. Alternate seed 78 gives
  no output-token difference in these 10 outputs while lane-0 tapes still differ
  (support is only 2 tokens), so "first unequal output 6" is fixture-specific;
  key/tape identity is what actually breaks.
* **Wrong IDs (ruled out for A111's formulas).** A111's `vkey`/`qkey` equal
  production `verify_state`/`propose_state` across 1776/2304 tuples. Counterfactual
  wrong-ID probes all change keys/outputs: slot index instead of seq_id (also
  breaks packing invariance), dropping `+r`, using spec mix for verify, omitting
  DOMAIN, 0-based depth j, proposal step = verify step.

## Negative control with unchanged counters

Slot/packing permutation (reverse K3, rotate recover) keeps every lane's
`seq_id`, width, `step_id`, `emitted`, per-run `r` and depth `j` unchanged:
histories, per-row tape keys and draws are identical for both schedules
(`results.txt`: `K3 same True recover same True`), and the lane-0 first diff
remains 6. Determinism repeat is identical. The unchanged-key prefix outputs
1..5 match; divergence starts only at the first changed role/counter (output 6).
Thus the mismatch is not caused by schedule ordering or packing bytes.

## Minimal test and exact scope for coordinator

Minimal artifact: `minimal.py` (affinity core 5 required). From `work/d129`:

```
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/5 \
  taskset -c 5 python3 -I -B minimal.py
```

It prints K3/recover widths, `peers equal True; first unequal output 6`, and
output-6 tokens/keys (`39` vs `38`, verify key `0xb95050f8cfe51e1c`, proposal
key `0xe51ae2fff75a11a1`). Full reproducer: `work/d129/run.sh` (verifies
`INPUTS.sha256`, runs `tape.py` and `minimal.py` under the core-5 lock; output
is `results.txt`; `sha256sum -c manifest.sha256` checks artifacts).

Exact scope of the claimed result: lossless general-q verification with
`0xD1B54A32D192ED03` domain (dense `verify_one_row` or sharded lossless path,
identical key equation); DFly sampled proposal (dense line 930-931 or sharded
129-130, identical equation), k>=1, 8 active lanes, same seed and seq_ids,
shared consecutive global step ids, one reject at lane 0 row 1 (j=2), H=10,
synthetic dyadic law. Excluded: count==1/k=0, top-k/top-p filtered sampling,
gumbel unfiltered sample_row path, OneHot/suffix proposals, sparse-q/sharded
owner-sampling GPU numerics, real-model logits/weights, EOS/max_tokens/context
clipping, cross-step deferral, different pass counts, hardware timing/parity.

## Evidence level, overhead, next consumer

* Evidence: **L1 exact math** for rejection-sampling target-law identity;
  **L2 host simulation** of production key equations; no L3 engine/hardware run.
* Overhead: none measured; no engine change. No speed or throughput claim.
  Conditional 3x formula from the directive is not applicable here (no exposed
  phase fraction or matched elapsed work measured).
* Disproof conditions for this report: production source keys/IDs differ from
  cited lines; second independent implementation does not reproduce output 6
  and peer equality; exact law identity fails; or packing-permuted schedules
  diverge despite unchanged IDs/counters.
* Next named consumer: coordinator for B2 schedule-specific seed-replay gate
  (fail closed where original seeded tape is mandatory); distributional/
  exact-rational target-law checks, not fixed-seed token equality, for schedule
  changes. Retention: keep V's per-lane rollback and original schedule where
  seed replay is required; no follow-up hardware action authorized.

## Reproduce and checksums

From `work/d129`: `./run.sh | diff -u results.txt -` (exit 0), then
`sha256sum -c manifest.sha256`. Input hashes are in `INPUTS.sha256` (V source
slice + a111 artifacts), verified by `run.sh` before execution. No inputs or
checkout tracked files were edited; nothing committed.
