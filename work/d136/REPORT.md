# D136 | A2 recovery - exact depth-conditioned survival denominators, step accounting and conditional 3x/5x requirements

[Local workflow details omitted.]
preliminary accountancy/research work under `work/d136`, not an approval, merge,
deployment or hardware speed result. Evidence level: **L1 math + L2 synthetic
fixtures**. No upstream code was compiled or executed; no hardware, service,
network, device, model weights or real workloads were touched. No commits.

**Decision served.** Attribute speculative-yield outcomes to offer-chain loss
(offer/eligible/grant/realized/cut/suppressed/deferred growth), target rejection,
censoring, or depth-16 truncation using exact denominators rather than the pooled
aggregate; and give A and the coordinator executable step-accounting plus exact
conditional 3x/5x requirements. **Next named consumers:** A (decode lead) and the
coordinator.

## Inputs inspected read-only (SHA-256)

```
3c6015452226f34a06930da2110dcbd975be32d2e4e0b40410b6f6c37931bf3c  V/runtime/src/spec.cpp
eb9c89ef5e40ffde99cbb50b4823812b1f2629c07af6baf882927bf2a618c5b8  V/runtime/src/engine.cpp
49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718  V/runtime/src/forward.cpp
aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c  V/runtime/src/runtime_internal.hpp
855ea48352af2a16a6925240fd5e1e82fc306adab22e5c2a71615dd4e6225fb6  compare-v1/ma2/PLAN.md
9a809cb64fcf33c55ba2934dc337dcc8e470981cdffe76c0b81d8c132936a89a  compare-v1/ma2/denominators.cpp
c7e39c19b1a414b4b652e74a97c3394e7e796e321d1f8a2f4a7013007333ea78  compare-v1/ma2/run.sh
9767c5e7eebb10e5ac2e1885db0ed156e9e8d5e13f7f86e3aa9ae6d9f3039be2  compare-v1/a110/PLAN.md
9d21565f92e36dce0fb65f9eb132a9db39d339027860b006bba377d75ca6c4a7  compare-v1/a110/REPORT.md
a918db8afcf6fe0abe2ab4f9d731595c6e02deb223edb01dc24df8c718d63f1c  compare-v1/a110/counts.cpp
2ffc79389b19469789281f0ca69da3f6b615647fc778b6090df28dba8ffe7f0e  compare-v1/a110/examples.csv
b5b406c1d68bff365b0e0bfd9afc1a0e44cc3020be1092282f4f07c9975ddc9b  compare-v1/a110/run.sh
6752f330e2c37443b53ec33f9de66b3050c6a4668aa1a2927990e067380610ae  compare-v1/b08/PLAN.md
76bfebc3935347846b720f67cc9405f51cfd4c2b1ac8ac6fcdd2458798ef507b  compare-v1/b08/REPORT.md
```

Aliases: `V = /tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`; inputs
are under `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1/{ma2,a110,b08}`.
Actual source ranges read in V: `runtime_internal.hpp:102-130,657-680,1515-1530,
1635-1676`; `spec.cpp:188-217,1078-1201,1228-1429`; `engine.cpp:1568-1596,
1688-1726,1867-1894`; `forward.cpp:527-548,2732-2754,3034-3039,3086-3099,3293-3298`.
Predecessor artifacts ma2 (PLAN/denominators/run; 152 checks passed when compiled
C++20 -O2) and a110 (actual count contract; example CSV) were inspected before
copying; no input was modified.

## Predecessor findings and code trimmed

1. **No `Denominators::add` exists** in the supplied ma2 snapshot. The actual dead
   or untested items found were `Row::pos/src`, `Rec::rollback`, `Raw::committed_override`,
   `Rng::below`, always-zero serialized `inv_*`/`unmatched`/`clamps` fields, an
   unused `expand_rows` vector ledger, and broken censoring fields
   (`initial_silence_tokens` hardcoded 0, `final_partial_tokens` loop inspecting only
   the last event). These were removed/replaced; no dead `Denominators::add` remains.
2. ma2 lacked the actual a110 offer chain (`offer`, `eligible`, `grant`, `realized`,
   `cut`) and asserted `granted >= produced`, contradicting deferred growth
   (`realized > grant`, a110 CSV deferred row: offer=3 eligible=3 grant=3 realized=5
   k=5 rows=6). Fixed.
3. ma2 turned cancelled/failed streams into planned k/M rows; a110 requires a
   cancelled slot and a zero-budget capacity error to dispatch **zero rows** (no
   one-token anchor). Fixed and tested.
4. ma2 folded `del_*` delivery fields without checking conservation, refusal latching
   or unattempted workers. Fixed with a step-local rank-zero sink latch and tested.
5. ma2 per-source strata were only lightly checked (C6), lacked zero-accepted/zero-
   verified/overflow strata and a pooled-source reversal; fixed in C6/C7.
6. ma2 lacked exhaustive EOS-as-correction/bonus/accepted-draft contract tests and
   correct rolling-window censoring (initial/final silence, max stall, p99 gap,
   completion unknown, <10 s session). Fixed in A/C2/E.

## Executable result and reproducible command

From the worktree root, with core-3 exclusive lock, 650 MiB address-space cap,
16 MiB file limit, single job and scratch confined to `work/d136/out`:

```sh
bash work/d136/run.sh
```

The script compiles C++20 `-O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`
with `g++` (GCC 16.2.1), runs the normal suite and a mutant negative control, and
writes SHA-256 checksums (`out/SHA256SUMS`). Observed in this session:

```
checks run: 31177, failed: 0
negative-control mutant rejected at expected check
```

The mutant deliberately adds +1 to `committed` in a bonus-EOS case and is rejected
at the exact check `commits == accepted + correction + bonus + direct`
(plus `commits + unused == k + 1`, `unused == rows - valid_rows`, all-accepted row
use). `jq -e . work/d136/out/summary.json` succeeded. Artifacts: `denominators.cpp`,
`run.sh`, `PLAN.md`, `REPORT.md`, `out/report.txt`, `out/summary.json`,
`out/mutant.txt`, `out/d136-denominators`, `out/SHA256SUMS`. All outputs are small
(under 350 KiB total); no temporary build files remain.

## Verified count contract (a110 rules + V helper semantics)

For every completed nonterminal live stream, `k = min(realized, plan_cap)` and
`rows = k + 1` (anchor + drafts). The executable exhaustively checks all 578
prefix/stop cases over `k=0..16` and all `a=0..k`: normal rejection/all-accepted,
EOS as rejecting correction (`a<k`), EOS as bonus (`a==k`), EOS on an accepted draft
(`a>=1`), and budget-boundary censor (`a>=1`), plus 36 budget-cut cases
(`realized-k` cut rows), deferred growth, early stop, local-limit/share loss, mixed
eligibility, cancellation, planned/unplanned failure, slot-generation overflow and
mixed callback refusal latch. Independent oracle: `oracle_counts()` implements the
a110 formulas from the synthetic tape prefix, not from `derive()`; `check_expect()`
compares every field and runs all aggregate identities.

Contract equations verified:

- `accepted + rejected + discarded == k`; `rejected == correction <= 1`;
  `correction + bonus + direct <= 1`; `direct == (k == 0)`;
  `commits == accepted + correction + bonus + direct`;
  `commits + unused == k + 1` for live runs; `unused == rows - valid_rows`.
- **Bonus EOS:** all `k` drafts accepted and the proposal-free bonus token is EOS:
  `accepted=k`, `bonus=1`, `commits=k+1`, `unused=0`, counted once; `stop=Eos`.
- **Correction EOS** at depth `a<k`: first mismatch token is EOS: `accepted=a`,
  `rejected=correction=1`, `bonus=0`, `commits=a+1`, `unused=k-a`, discarded
  earlier/later drafts handled; counted once.
- **Accepted-draft EOS** at depth `a>=1`: `accepted=reached=commits=a`, no correction,
  no bonus, `discarded=k-a`, `unused=k+1-a` (including the rolled-back bonus row);
  no later draft depth is verified.
- **Budget cut:** `k = min(realized, plan_cap)`, `cut = realized-k` is pre-verification
  work; cut rows are ineligible and never enter planned/verified/accepted depth
  denominators. **Deferred growth:** `realized` may exceed `grant` (example 3->5,
  growth=2); `suppressed = max(grant-realized,0)`; `granted + growth == realized +
  suppressed` holds across the ledger.
- **Mixed eligibility:** in one step (streams=7, spec=6, plain=1, rows=53,
  commits=21, cut=4, suppressed=1, growth=4, cancels=1), plain direct streams
  (`k=0`, one row, direct=1), cancelled slots (`rows=0, commits=0`), budget cuts
  and deferred growth coexist. Zero-dispatch capacity errors (`rows=0, commits=0`,
  not an anchor) and planned-but-unverified failures (excluded from denominators,
  reported as unverified) are tested as separate steps. Per-step slots/buckets
  agree; cancelled/unknown cancellation is flagged separately.
- **Delivery (rank-zero sink):** `commits = ack + refused + suppressed +
  unattempted`; in the mixed test `ack=5, refused=1, suppressed=13, unattempted=2`
  (sum 21) with one refusal at slot 1 suppressing later callbacks across slots and
  worker/no-callback streams unattempted. Client receipt, text visibility,
  completion and task success remain **unknown**.
- **Depth-16 boundary:** K=512 reject@500 gives proposed/reached/accepted
  `512/501/500`, rows=513, committed=501, overflow `496/485/484` and
  rejection-depth overflow 1; B2 S=8 K=71 gives rows=576/proposed=568/reached=370/
  accepted=368/committed=372/wasted=204 (predecessor pinned fixture values retained).

## Denominator / counterexample evidence

- **C1 cause-blind:** early stop (`suppressed=32`), quota sharing (`share_loss=32`)
  and plan cut (`ineligible/cut=32`) emit byte-identical aggregate telemetry; only
  the ledger separates remediation. **C1b:** policy zero-offer and drafter backoff
  (64 suppressed granted rows) emit byte-identical `proposed=0` aggregates.
- **C2 rolling windows:** with exact integer-ns delivery times, steady vs bursty
  slot-3 runs have the same aggregate and 90.0 tok/s mean, yet steady minimum is
  900 tokens/window and bursty minimum 100 tokens/window (<400 floor). Boundary
  `[start,start+10s)` and right-limit tests use exact ns:
  `boundary@0=5`, `right-limit@0=7`, `boundary@10s=7`, `right-limit@10s=400`
  (min=5); initial silence inside a complete window gives min=0 and fails; final
  silence gives min=0 and fails; a 5 s session is censored (`has_complete=false`,
  `censored=true`, floor not established) even with 600 tokens; unknown completion
  is censored; empty delivery reports full initial/final silence, max stall and
  p99 gap. Steady timeline initial=0, final=100 ms, max stall=p99=100 ms.
- **C3/C4/C5:** identical headline totals hide different depth profiles (depth-1
  projections 1.75 vs 2.00; depth 3 unidentified); greedy/sampled split is absent
  from every emitted count field (flag carried per stream); drafter early-stop
  selection raises survivors-only depth-1/4 survival (0.8387/0.9000) above the
  unconditional mean (0.6450) with 293 suppressed rows.
- **C6 pooled-source counterexample:** swapping DSpine2 vs Suffix sources leaves the
  aggregate byte-identical and pooled depth-0 survival 0.5, while per-source truth
  is 1.0 vs 0.0 and remediation is opposite. **C7 exhaustive per-source strata:**
  five sources (Suffix, External, DSpark, DFly, DSpine2) are checked against
  explicit hand-computed `planned`/`verified`/`accepted` arrays and overflow counts
  (including DSpark zero-accepted, Suffix/DFly >=16 overflow, cancelled slot
  excluded, plain source absent); pooled depth-0 `8/9` hides DSpark `0/1`.
- **Negative controls:** proposed-denominator survival 1.5 vs exact 2.5; counting
  the proposal-free bonus/direct row as a draft inflates projection 5 -> 6; corrupted
  reached denominator fails identity I5; double-counted bonus EOS mutant fails the
  exact contract check and is separately rejected by `run.sh`.

## Step accounting and conditional 3x/5x requirements (to A and coordinator)

Let baseline mean commits per step be `b > 0` (never assumed 1), candidate mean
commits per step `c`, candidate/baseline whole-step time ratio `r > 0`, baseline
step time `T_b`, candidate outside-verification time `T_other`, candidate
verification time `T_v`, exposed phase fraction `0 < f <= 1`, phase speedup `s > 0`,
and added cost `h >= 0` affecting the same step. All are **parameters** unless
measured in an authorized paired run; no phase fraction or hardware ceiling is
assumed here.

1. **Commit/time condition:** speedup `= c/(b*r)`. X-fold requires
   `c >= X*b*r`; equivalently `r <= c/(X*b)`. With `K` resolved drafts, maximum
   commits per stream-step is `K+1` (accepted `K` + one correction/bonus/direct
   token), so a necessary condition is `r <= (K+1)/(X*b)`. This includes misses and
   wasted/rolled-back rows because `c` counts committed tokens only and `r` covers
   the whole elapsed step (proposal, target rows, exchange, rollback, callback,
   guard, delivery).
2. **Verification-time budget:** at fixed `c`, `T_c = T_other + T_v <= T_b * c/(X*b)`,
   so `T_v <= T_b*c/(X*b) - T_other`; a negative right side is infeasible at any
   survival. `T_v` must include extra speculative proposal rows and misses.
3. **Phase-only condition (conditional on fixed overlap):**
   `1/(1 - f + f/s + h) >= X` iff `f/s + (1 - f + h) <= 1/X`, i.e.
   `s >= f / (1/X - 1 + f - h)` when the denominator is `> 0`; otherwise no finite
   `s` reaches X. Verified examples: `f=0.7, h=0, X=3` needs `s>=21`;
   `f=0.8, h=0.02, X=3` needs `s>=7.058823529411767`; `f=0.5` or `f=0.7,h=0.05`
   can never reach 3x for any finite `s`.
4. **Minimum conditional survival (constant-depth sufficient bound):** if every
   verified draft depth `0..K-1` has survival `s_d >= s`, expected commits
   `c(s) = 1 + s + s^2 + ... + s^K`; solve `s_min(K,c_req)` by bisection
   (200 iterations) and verify inversion/residual and high-precision values:
   `K=4,c_req=3 -> 0.741270910566`; `K=8,c_req=3 -> 0.676567688589`;
   `K=8,c_req=5 -> 0.843001777701`; `K=2,c_req=2.4 -> 0.784523257867`;
   `K=4,c_req=4 -> 0.888179667585`; `K=4,c_req=2.4 -> 0.622181980950`.
   For unequal per-depth/per-source survival use the prefix-product sum
   `c = 1 + sum_{i=1..K} prod_{j=0..i-1} s_{j,source}` with each stratum's own
   reached denominator; a pooled constant cannot substitute for the stratum.
5. **Baseline `b` is per-stratum and must be measured:** config bounds from V
   `draft_cap` (`runtime_internal.hpp:657-673`) are DSpine2 S=1 K_b<=8 (b 1..9),
   DSpark S=1 K_b<=5 (b 1..6), learned S=2..3 K_b<=2 (b 1..3), learned S>=4 K_b=0
   (b=1 only under that baseline policy/config), suffix S=1..3 up to 128
   (b 1..129), suffix S>=4 K_b=16 (b 1..17), backed-off 0/1 probe (b 1..2). The
   solve table therefore reports b in {1,2,3,5,9,17}, r in {1,0.8}, K in {2,4,8}
   for X in {3,5} with feasibility and `r_max(c=K+1)`. At S=8 non-suffix source
   defaults (b=1 only conditionally), X=3 needs `c>=3` (K>=2) and X=5 needs `c>=5`
   (K>=4) at r=1; with b>1 the requirements grow proportionally.
6. **Per-session floor (events.md):** every eligible session independently needs
   >=40 committed tok/s and >=400 tokens in every complete rolling 10 s window of
   active decode, with actual delivery times and final silence accounted. At a
   0.1 s step parameter this is `c_i >= 4` per step; an aggregate-feasible mix
   `{5,5,5,5,5,5,5,1}` has mean 4.5 but minimum 1 and fails the per-session floor.
   Rolling windows are `[s,s+10s)` inside `[start,end]`, boundary and right-limit
   tested; sessions shorter than 10 s and unknown-completion sessions are censored
   and cannot establish success. Archived grounding observations require X>3 for
   S=8 prose (40/8.64=4.630x) and X>5 for S=8 repetitive edit (40/6.53=6.126x);
   these are unqualified observations, not a reproducible win or measured baseline.

**Conditions for any real speed claim (all must hold):** matched histories and
prior prefix, native published weights and precision, exact greedy IDs and sampled
distribution/seed replay parity, Tool Armor/guard active, elapsed complete matched
work (cold/warm/queued TTFT, decode, prefill, tool continuation), successful tasks,
slowest-stream floor, p99 gaps/stalls/completion, failures and overhead counted, and
no silent fallback or dropped checks. Otherwise no speed is claimed; L1/L2
accounting here is not L3 host engine execution or L6/L7 hardware qualification.

## Negative results, unknowns and limits

- No GPU/HIP, model weights, cluster node, live server, workload or real timings
  were accessed; no upstream code was executed. All timelines/counts are synthetic
  accounting fixtures and tiny bounded tests, not throughput measurements.
- The solver is conditional on fixed overlap and the stated work model; it does not
  establish any phase fraction `f`, hardware ceiling, link bandwidth, or whether
  added speculation pays off. `r` and `T_other` must come from a matched authorized
  measurement.
- Emitted telemetry cannot identify offer/eligible/grant/realized/cut/suppressed,
  per-source by-depth denominators, greedy/sampled split, depth>=16 survival,
  initial/final silence or callback/client receipt; C1/C1b/C2/C3/C4/C6/C7 are
  executable counterexamples. Pooled aggregate is insufficient for attribution.
- Cancelled/unknown evidence is not zero: known cancellation has zero rows/commits
  by contract, unknown cancellation is flagged separately, and failed planned rows
  are reported unverified rather than as commits or anchors.
- Independent paired review under review policy remains mandatory; this
  implementation does not self-approve. No commits, merges, deployments or tracked
  edits were made.

## Future isolated hardware protocol and retention/fallback

Authorized protocol (not run): paired arms on identical prefix/history with native
weights/precision and guard active; per-step rows with arm/repeat/request/stream/
step/slot/rank/event ordinal, source, greedy/sampled flag, offer/eligible/grant/
realized/k/rows/accepted/rejected/discarded/correction/bonus/direct/commits/unused,
wasted/rollback/extra-proposal counts, local-clock delivery callbacks and client
receipt boundary; per-session exact delivery times for rolling `[s,s+10s)` windows
including initial/final silence and stalls; S=1,2,4,8,16+, 409600 independent input
tokens/session plus headroom, intermediate 131072/262144; cold/warm/queued TTFT,
decode, prefill, tool continuation, p99 gaps, completion/failures, exact parity.
Retain this artifact under `work/d136`; fallback is the existing path with measured
data collection only. If any identity/oracle/mutant check fails, stop and report the
discrepancy rather than adjusting the oracle.
