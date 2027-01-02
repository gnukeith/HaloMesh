# V02 report | certified statistics, exact repair | 30 Dec 2026

**L2 study with an L3 executable simulator. No win claimed, no approval, no merge.**
An exact sampled decision for the unfiltered dense speculative reference of
reference-v8 that needs **12 synchronous exchanges at S1 K3 when every draft is
accepted and 13 with one rejection**, against A88's 24 and 32, with 1,176
aggregate payload bytes against A88's 2,976 and the dense route's 7,239,776.
Every token, accepted flag, per-row RNG entry-state trace, status and emitted
sequence is bit-equal to the extracted dense reference across 170 cycles.
Rounds and bytes are logical counts from a packet-level simulator; a round is one
synchronous exchange, never a hardware latency.

This revision fixes a batching defect the previous revision's suite could not see,
and corrects four claims the previous text got wrong. See 'Defect found and fixed'
and 'Corrections to the previous revision'.

## Core result

Measured by `run.sh normal`; baselines modelled by `cost.py` (A88's and A79's
published schedules, not implementations).

| S, K | v02 all accepted | v02 one rejection | A88 hit | A88 all miss | dense cyclic | current device |
|---|---|---|---|---|---|---|
| 1, 3 | **12** | **13** | 24 | 32 | 5 | 8 / 9 |
| 1, 8 | **27** | **28** | 54 | 72 | 10 | 18 / 19 |
| 8, 3 | **12** | **13** | 84 | 112 | 19 | 11 / 12 |
| 8, 8 | **27** | **28** | 144 | 192 | 24 | 21 / 22 |

The depth win over A88 is 2x at S1 K3 and 7x at S8 K3, because every round here
batches all streams. Against the canonical dense route the depth is **not** a win:
the dense route needs 5 exchanges at S1 K3 where this route needs 12, and at S8 K8
the dense route needs 24 against 27. What this route removes is payload and local
work: at S1 K3 it sends 1,176 aggregate bytes against the dense route's 7,239,776
(about 6,156x) and against A88's 2,976; it evaluates 7V host exps, the same count
as A88 and against the dense route's 13V; and it makes 1,810,649 element visits
(about 14V) against the dense route's modelled 72V. A88 publishes no scan count.
Whether that pays for seven extra exchanges is a measurement, stated below.

Certificates: 0 misses in all eight cost fixtures (357 draws), 0 packet misses,
0 repairs. On the adversarial rows the certificate misses naturally: the certified
S4 K1 pass needs 10 exchanges with 8 certificates, 2 natural misses and 2 repairs,
against 30 exchanges with every certificate disabled on the same rows. Both are
bit-equal. Per-family attribution at seed 0 (one stream, S1 K1): the A92
loss-of-tail and subnormal families cost 8 exchanges with one certificate miss and
one decision miss each, while the D109 boundary and A88 full-replay families
certify in 6.

A certificate miss costs 4 extra exchanges in the one clean measurement available
(mutant 5, same fixture: 13 to 17 at S1 K3 with one miss; 28 to 168 at S8 K8 with
35 misses). The adversarial 6-against-8 pair does not isolate a per-miss cost,
[Local workflow details omitted.]

## Mechanism

1. **Certified statistics.** After the max round each rank folds its own shard once
   (exact local subtotal plus a 256-block prefix index) and sends the subtotal. The
   ordered total and the grouped total are both V-1 round-to-nearest additions of
   the same nonnegative terms, so |T_ord - T_grp| <= 2*gamma_(V-1)*T. That interval
   gives an interval for s = RN(1/T), hence for probs[i] = RN(w[i]*s), for every
   ordered prefix and for the cutoff RN(u*T'). A rank certifies token i when
   P_hi(i-1) <= cut_lo and cut_hi < P_lo(i): the dense scan's own test with both
   sides bracketed, so a hit is provably the reference token.
2. **Decision fused into the token round.** The token round carries the certificate
   outcome, so no separate decision message and no exact fold on the common path:
   3 exchanges per draft row (max, sums, token).
3. **Exact repair on a miss.** The row goes exact: one packet round for the
   normalization total, one for the rescaled total, then the owner scan and token.
   The packets are A88's translated-fold codes, re-derived and re-tested here; a
   packet that does not apply costs one further scalar exchange.

Verify stage: max and sums over all K+1 rows, then either the bonus certificate (3
exchanges in total) or the residual's boxed subtotals plus the residual token (4).
Accept/reject is a certified interval test on u*qd against pd, so no fold is needed
for a decision. Rows after the first rejection are never drawn from, which the
cyclic commit already ignores; the skip is visible in the accounting (S1 K8 draws
17 times when all drafts accept and 11 with one rejection).

Fallback rows (any NaN, any +inf, or an all -inf row) take the reference's own
one-hot path: the sums round ships each shard's local argmax instead of a subtotal,
and the combination uses the per-rank local maxima from the max round. A shard that
carried a NaN or +inf logit sent a NaN sentinel in the max round, so a batch
containing such a row needs one extra 8-byte-per-row round to ship those shards'
true local maxima. That is why the nan and inf families cost 8 exchanges and the
neginf family 7.

## Host and device arithmetic are kept apart

This route computes canonical host weights: one double `exp` per element on the
globally shifted argument, the rounded reciprocal of the **ordered** sum, rounded
products, and a resum of those rounded probabilities in order before the draw
(math.cpp:428-464,674-686). Round to nearest even, no reassociation, no contraction,
`-fno-fast-math -ffp-contract=off`, assertions on. The current device route (float
products, `expf`, tree totals, a narrowed float32 cutoff, float residual products) is
**not used**: it is disqualified for dense equality by the a92 loss-of-tail and d109
boundary witnesses, and nothing here substitutes `expf` or a device FP path for a
host one.

## Defect found and fixed

The fabric keeps only the **last** round's fields in `post`, but three places read an
earlier round's data after later rounds had already run:

* `proto.hpp` `phase_sums` read the sums round after the extra true-max round.
* `proto2.hpp` `phase_draft_token` read the token round after a repair for an earlier
  row in the same batch.
* `proto3.hpp` `verify_stage` read the third round after a repair for an earlier
  stream in the same batch.

Consequence: one repair in a batch corrupted every later row in that batch. With
`stride = 16` against an `nr * 8` buffer the read also went out of bounds, which
`get_at` did not check. The earlier revision passed because no fixture had both a
repair and a later row in the same batch; the nonfinite rows that would have exposed
it were constructed but never fed to a batch.

How it surfaced: the nonfinite families were added to the suite, the seven families
were batched into one round, and `get_at` was given a bounds assertion. The batched
case aborted on that assertion. All three readers now snapshot the round they read
(`sums`, `tokr`, `third`), and the fallback path uses the communicated per-rank
maxima instead of re-scanning other ranks' shards locally.

Effect on the numbers: the mutant-5 S8 K8 depth was inflated by this defect to 196
exchanges with 42 misses; it is now 168 with 35 misses, still bit-equal. The eight
cost fixtures are unchanged, because none of them repairs. The batched nonfinite
case is kept in the suite as the regression control.

## Corrections to the previous revision

1. The nan, inf, neginf, frozen, under and flat rows were built but never fed to a
   batch, so the suite did not exercise nonfinite behaviour at all. 16 batches do now.
2. The forced-miss comparison was written as 30 exchanges against 6 for a hit. The
   measured certified counterpart on the same rows is 10, and per-family attribution
   shows which families miss.
3. '7V host exps against A88's 13V' was wrong: A88 pays 7V, the dense route pays 13V.
   The byte ratio is about 6,156x, not 6,155x.
4. 'A88's full-replay law shows a row that defeats the packet prediction' was
   unsupported: packet_miss is 0 in every normal and forced-miss run. A packet that
   does not apply is exercised only by mutant 5.

## Evidence and commands

```sh
cd work/v02
taskset -c 2 bash run.sh normal     # build the extracted reference, run every control
taskset -c 2 bash run.sh sanitize   # trap-UBSan build, same checks
taskset -c 2 bash run.sh mutant     # negative controls 1-5
taskset -c 2 python3 cost.py        # measured v02 rows against modelled baselines
```

`run.sh` extracts the dense reference from `reference-v8` (math.cpp, forward.cpp,
spec.cpp, runtime_internal.hpp, halomesh_engine.h), instruments the RNG entry states,
enforces CPU 2 and the 750 MiB / 16 MiB limits, and builds with
`-std=c++20 -Wall -Wextra -Werror -O2 -fno-fast-math -ffp-contract=off`. GCC 16.2.1.
The sanitize run's output is byte-identical to the normal run. Complete stdout of
`run.sh normal`, verbatim:

```text
packet controls hit=13646 miss=6354 PASS
certified S4 K1 rounds=10 inline=9 allgather=1 bytes_rank=496 bytes_agg=2976 copies=6205440 visits=4137245 exps=1551360 syncs=8 rows=12 draws=12 cert_hit=8 cert_miss=2 dec_hit=6 dec_miss=2 repairs=2 packet_miss=0 fallback_rows=0 terminal=0
certified row0 a92-tail S1 K1 rounds=8 inline=8 allgather=0 bytes_rank=156 bytes_agg=936 copies=1551360 visits=1292745 exps=387840 syncs=2 rows=3 draws=3 cert_hit=2 cert_miss=1 dec_hit=1 dec_miss=1 repairs=1 packet_miss=0 fallback_rows=0 terminal=0
certified row1 d109-boundary S1 K1 rounds=6 inline=6 allgather=0 bytes_rank=92 bytes_agg=552 copies=1551360 visits=775901 exps=387840 syncs=2 rows=3 draws=3 cert_hit=2 cert_miss=0 dec_hit=2 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=0 terminal=0
certified row2 a88-replay S1 K1 rounds=6 inline=6 allgather=0 bytes_rank=92 bytes_agg=552 copies=1551360 visits=775857 exps=387840 syncs=2 rows=3 draws=3 cert_hit=2 cert_miss=0 dec_hit=2 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=0 terminal=0
certified row3 subnormal S1 K1 rounds=8 inline=8 allgather=0 bytes_rank=156 bytes_agg=936 copies=1551360 visits=1292742 exps=387840 syncs=2 rows=3 draws=3 cert_hit=2 cert_miss=1 dec_hit=1 dec_miss=1 repairs=1 packet_miss=0 fallback_rows=0 terminal=0
forced-miss S4 K1 rounds=30 inline=29 allgather=1 bytes_rank=944 bytes_agg=5664 copies=6205440 visits=6894560 exps=1551360 syncs=8 rows=12 draws=12 cert_hit=0 cert_miss=8 dec_hit=8 dec_miss=0 repairs=8 packet_miss=0 fallback_rows=0 terminal=0
nonfinite onehot certified
nonfinite onehot certified S1 K1 rounds=9 inline=9 allgather=0 bytes_rank=172 bytes_agg=1032 copies=1551360 visits=1422019 exps=258560 syncs=2 rows=2 draws=3 cert_hit=2 cert_miss=1 dec_hit=1 dec_miss=1 repairs=1 packet_miss=0 fallback_rows=1 terminal=0
nonfinite nan certified
nonfinite nan certified S1 K1 rounds=8 inline=8 allgather=0 bytes_rank=116 bytes_agg=696 copies=1551360 visits=1163520 exps=0 syncs=2 rows=0 draws=3 cert_hit=2 cert_miss=0 dec_hit=2 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=3 terminal=0
nonfinite inf certified
nonfinite inf certified S1 K1 rounds=8 inline=8 allgather=0 bytes_rank=116 bytes_agg=696 copies=1551360 visits=1163520 exps=0 syncs=2 rows=0 draws=3 cert_hit=2 cert_miss=0 dec_hit=2 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=3 terminal=0
nonfinite neginf certified
nonfinite neginf certified S1 K1 rounds=7 inline=7 allgather=0 bytes_rank=108 bytes_agg=648 copies=1551360 visits=1034240 exps=0 syncs=2 rows=0 draws=3 cert_hit=2 cert_miss=0 dec_hit=2 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=3 terminal=0
nonfinite frozen-nan0 certified
nonfinite frozen-nan0 certified S1 K1 rounds=8 inline=8 allgather=0 bytes_rank=116 bytes_agg=696 copies=1551360 visits=1034243 exps=129280 syncs=2 rows=1 draws=3 cert_hit=2 cert_miss=0 dec_hit=2 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=2 terminal=0
nonfinite under certified
nonfinite under certified S1 K1 rounds=8 inline=8 allgather=0 bytes_rank=156 bytes_agg=936 copies=1551360 visits=1292916 exps=387840 syncs=2 rows=3 draws=3 cert_hit=2 cert_miss=1 dec_hit=1 dec_miss=1 repairs=1 packet_miss=0 fallback_rows=0 terminal=0
nonfinite flat certified
nonfinite flat certified S1 K1 rounds=6 inline=6 allgather=0 bytes_rank=92 bytes_agg=552 copies=1551360 visits=775887 exps=387840 syncs=2 rows=3 draws=3 cert_hit=2 cert_miss=0 dec_hit=2 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=0 terminal=0
nonfinite onehot forced-miss
nonfinite onehot forced-miss S1 K1 rounds=10 inline=10 allgather=0 bytes_rank=184 bytes_agg=1104 copies=1551360 visits=1378944 exps=258560 syncs=2 rows=2 draws=3 cert_hit=1 cert_miss=1 dec_hit=2 dec_miss=0 repairs=1 packet_miss=0 fallback_rows=1 terminal=0
nonfinite nan forced-miss
nonfinite nan forced-miss S1 K1 rounds=8 inline=8 allgather=0 bytes_rank=116 bytes_agg=696 copies=1551360 visits=1163520 exps=0 syncs=2 rows=0 draws=3 cert_hit=2 cert_miss=0 dec_hit=2 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=3 terminal=0
nonfinite inf forced-miss
nonfinite inf forced-miss S1 K1 rounds=8 inline=8 allgather=0 bytes_rank=116 bytes_agg=696 copies=1551360 visits=1163520 exps=0 syncs=2 rows=0 draws=3 cert_hit=2 cert_miss=0 dec_hit=2 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=3 terminal=0
nonfinite neginf forced-miss
nonfinite neginf forced-miss S1 K1 rounds=7 inline=7 allgather=0 bytes_rank=108 bytes_agg=648 copies=1551360 visits=1034240 exps=0 syncs=2 rows=0 draws=3 cert_hit=2 cert_miss=0 dec_hit=2 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=3 terminal=0
nonfinite frozen-nan0 forced-miss
nonfinite frozen-nan0 forced-miss S1 K1 rounds=11 inline=11 allgather=0 bytes_rank=184 bytes_agg=1104 copies=1551360 visits=1508224 exps=129280 syncs=2 rows=1 draws=3 cert_hit=1 cert_miss=1 dec_hit=2 dec_miss=0 repairs=1 packet_miss=0 fallback_rows=2 terminal=0
nonfinite under forced-miss
nonfinite under forced-miss S1 K1 rounds=12 inline=12 allgather=0 bytes_rank=236 bytes_agg=1416 copies=1551360 visits=1723648 exps=387840 syncs=2 rows=3 draws=3 cert_hit=0 cert_miss=2 dec_hit=2 dec_miss=0 repairs=2 packet_miss=0 fallback_rows=0 terminal=0
nonfinite flat forced-miss
nonfinite flat forced-miss S1 K1 rounds=12 inline=12 allgather=0 bytes_rank=236 bytes_agg=1416 copies=1551360 visits=1723648 exps=387840 syncs=2 rows=3 draws=3 cert_hit=0 cert_miss=2 dec_hit=2 dec_miss=0 repairs=2 packet_miss=0 fallback_rows=0 terminal=0
nonfinite batched certified
nonfinite batched certified S7 K1 rounds=12 inline=8 allgather=4 bytes_rank=940 bytes_agg=5640 copies=10859520 visits=8015625 exps=1163520 syncs=14 rows=9 draws=21 cert_hit=14 cert_miss=2 dec_hit=12 dec_miss=2 repairs=2 packet_miss=0 fallback_rows=12 terminal=0
nonfinite batched forced-miss
nonfinite batched forced-miss S7 K1 rounds=26 inline=22 allgather=4 bytes_rank=1244 bytes_agg=7464 copies=10859520 visits=9825024 exps=1163520 syncs=14 rows=9 draws=21 cert_hit=8 cert_miss=6 dec_hit=14 dec_miss=0 repairs=6 packet_miss=0 fallback_rows=12 terminal=0
adversarial rows=11 seeds=9 certified=3 forced_miss=3 nonfinite_batches=16 PASS
gap probe seed=71629 l1=-11.7171 l2=-26.7632 dref=-2.22045e-16 ref=0 mut=1 mut_cert=1 exact=1
gap witnesses seed=71629 collapsed dref=-2.22045e-16 ref=0 collapsed_box=1 exact dref=0 ref=1 PASS
generated rows=40 PASS
S1 K3 hit rounds=12 inline=12 allgather=0 bytes_rank=196 bytes_agg=1176 copies=3619840 visits=1810649 exps=904960 syncs=4 rows=7 draws=7 cert_hit=4 cert_miss=0 dec_hit=6 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=0 terminal=0
S1 K3 rej rounds=13 inline=13 allgather=0 bytes_rank=200 bytes_agg=1200 copies=3619840 visits=2069120 exps=904960 syncs=4 rows=7 draws=6 cert_hit=4 cert_miss=0 dec_hit=4 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=0 terminal=0
S1 K8 hit rounds=27 inline=26 allgather=1 bytes_rank=456 bytes_agg=2736 copies=8791040 visits=4397131 exps=2197760 syncs=9 rows=17 draws=17 cert_hit=9 cert_miss=0 dec_hit=16 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=0 terminal=0
S1 K8 rej rounds=28 inline=27 allgather=1 bytes_rank=460 bytes_agg=2760 copies=8791040 visits=4655652 exps=2197760 syncs=9 rows=17 draws=11 cert_hit=9 cert_miss=0 dec_hit=4 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=0 terminal=0
S8 K3 hit rounds=12 inline=9 allgather=3 bytes_rank=1568 bytes_agg=9408 copies=28958720 visits=14484606 exps=7239680 syncs=32 rows=56 draws=56 cert_hit=32 cert_miss=0 dec_hit=48 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=0 terminal=0
S8 K3 rej rounds=13 inline=10 allgather=3 bytes_rank=1600 bytes_agg=9600 copies=28958720 visits=16552625 exps=7239680 syncs=32 rows=56 draws=42 cert_hit=32 cert_miss=0 dec_hit=20 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=0 terminal=0
S8 K8 hit rounds=27 inline=24 allgather=3 bytes_rank=3648 bytes_agg=21888 copies=70328320 visits=35175147 exps=17582080 syncs=72 rows=136 draws=136 cert_hit=72 cert_miss=0 dec_hit=128 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=0 terminal=0
S8 K8 rej rounds=28 inline=25 allgather=3 bytes_rank=3680 bytes_agg=22080 copies=70328320 visits=37243055 exps=17582080 syncs=72 rows=136 draws=82 cert_hit=72 cert_miss=0 dec_hit=20 dec_miss=0 repairs=0 packet_miss=0 fallback_rows=0 terminal=0
cycles=170 accepts=219 rejects=38 bonus=132 errors=0 PASS
```

Controls in the suite: 20,000 randomized translated-fold packet cases; A92
loss-of-tail rows (all mass in shard 0 with two ~2^-54 tails) at nine seeds including
a92's own three witness seeds; the D109 equal-mass boundary shape; A88's full-replay
law; the subnormal terminal case; the -120 underflow residual; flat rows; and the
reference's own nonfinite one-hot fallback for NaN, +inf, an all -inf row and a frozen
NaN-at-index-0 scan. The last six families run one per batch with certificates on and
forced off, and again batched seven together in one round; that batched case is the
regression control for the defect above. Three forced-miss batches run the earlier
adversarial rows with every certificate disabled.

## Negative controls

`run.sh mutant` requires 1-3 to be rejected and 4-5 to survive, and prints the
evidence for the two survivors.

| mutant | change | outcome |
|---|---|---|
| 1 | every interval widening collapsed (`gam` returns 0) | rejected: `DRAFT MISMATCH gap stream=0 depth=0 got=1 want=0` |
| 2 | the grouped total treated as exact in both the interval for `s` and the interval for the rescaled total | rejected, same witness |
| 3 | relaxed exact scan (`cut <= acc`) | rejected: `DRAFT MISMATCH gap stream=1 depth=0 got=0 want=1` |
| 4 | relaxed certificate search (`cut_hi <= prefix_lo`) | survives; `run.sh` checks its output is byte-identical to the normal build |
| 5 | wrong carry-in for rank 2 (drops the middle shard's subtotal) | survives; S1 K3 rej 13 -> 17 (1 miss, 1 packet miss), S8 K8 rej 28 -> 168 (35 misses, 35 repairs, 35 packet misses), every token still bit-equal |

Mutants 1-3 need a witness, because a certificate error only shows when the drawn
target lands inside the rounding gap between the ordered and the grouped total
(~4.8e-12 relative here) or exactly on a prefix. `gap.hpp` constructs both: the row
puts every large mass at the front so the ordered total absorbs a subnormal tail that
each shard's grouped subtotal keeps, and two logit knobs walk the boundary at index 0
onto the target. The collapsed-box witness sits 2 ulps below the boundary, where the
reference still picks index 0 and a zero-width box already picks index 1; the
exact-boundary witness has `u*total - probs[0] == 0` exactly, where a strict scan
picks index 1 and a relaxed one picks index 0. Both rows then run through the full
differential check, so the mutants fail there and not in the search.

Mutant 4's survival is argued, not assumed. The relaxation only adds the case
`cut_hi == prefix_lo(i)`. With the widening, `prefix_lo(i)` sits strictly below the
reference's own prefix, so `cut_ref <= cut_hi <= prefix_lo(i) < prefix_ref(i)` still
gives the reference's token i; the reference's scan can only disagree if
`cut_ref == prefix_ref(i)`, which would need every inequality to be an equality. One
corner is **not** closed: a subnormal-scale prefix can make the multiplicative
widenings round away and leave a point box. No witness for that corner was produced.
The subnormal family does miss its certificate naturally, which is consistent with
that corner being real, but the cause of that miss is not instrumented.

Mutant 5 is a robustness finding rather than a control failure. The wrong carry makes
rank 2's prefix boxes too small, so it either cannot reach the cutoff at all (a miss)
or certifies alongside the correct rank (two certifiers). Both are caught by the
single-certifier rule and the exact repair, so the route stays correct and loses only
depth: 6x at S8 K8.

## Falsifiable conditions

Take the S1 K3 all-accepted row. Let R be the cost of one synchronous exchange, B the
cost of one aggregate payload byte, E the cost of one host `exp` and W the cost of one
vocabulary element visit. Staging is identical on both sides and cancels. This route
wins on the decision stage iff

```text
7*R < (7239776 - 1176)*B + (13*V - 7*V)*E + (72*V - 14*V)*W
```

which `cost.py` prints in that V-normalized form; in measured integers it is
`7*R < 7238600*B + 775680*E + 7497511*W`. The W term rounds the measured 1,810,649
visits (14.006V) to 14V. A 3x decision-stage win needs the same inequality with the
dense side multiplied by 2/3. Nothing here measures R, B, E or W. A 3x claim on cold
prefill, TTFT, decode tok/s or task outcomes is **not** supported by anything in this
lane: the change is confined to the sampled decision, and no bottleneck fraction was
measured.

## Limitations

* No hardware, transport, device, HIP, Cargo, network or service was used. Rounds,
  bytes, copies, scans and waits are logical counts.
* The certificate argument covers unfiltered finite FP32 rows with temperature > 0,
  RN-even, no contraction and the host libm `exp` identical to the reference build.
  Nonfinite rows are now exercised and bit-equal, but they take the reference's own
  one-hot fallback, not the certificate path.
* Filtered, masked, sparse, deterministic, one-hot and prefill laws are outside the
  argument; their dispatch is preserved, not exercised here.
* The witness search is a bounded deterministic first-witness search (seed 71629 from
  a bounded scan). It is a construction, not an incidence claim.
* Worst case is the all-miss path: 30 exchanges at S4 K1 against 10 measured with
  certificates enabled on the same rows. An adversary who can force misses pays it.
* packet_miss is 0 in every normal and forced-miss run, so the scalar exchange for a
  packet that does not apply is exercised only by mutant 5.
* The dense route's local-work model (3k+4 builds and 3k+1 draws per stream) is A88's
  count, not an independent measurement. A88 and A79 publish no scan counts, so those
  cells are blank in `cost.py`.
* Mutant 4's equivalence argument has the subnormal corner noted above.
* The route returns fewer rows than the dense route when it stops early. A real runtime
  must not assume all K+1 rows exist; `valid_rows` and rollback are not modelled here.
* The post-buffer defect was found only after batched coverage was added. The three
  readers fixed here are the ones the suite can reach; other single-buffer assumptions
  may remain in parts of the simulator these fixtures do not exercise.
* No approval, no merge, no deployment. Independent paired review is required and may
  only be requested by the coordinator.

## Artifacts

All paths are relative to `work/v02`.

```text
91e390887320b0be8908b0dcbb84c1fc5a0b1a99f9ba2dd287fabc13293b049b  PLAN.md
a4841d53d0a7aedd1cace0f39f4853f19a8449360f5578933a6a81820e8ba4e1  core.hpp
cb3415d5876a0512e108cd87ff3506eeb64ac32c9ed9c624285577ab3023f283  v02.cpp
2fca2e3861945b94739f9f6f4dd1d5fd21e3b27e70af1cff0d0e94d8a5617b93  proto.hpp
bd0950e611556dcb58556e79a2938b764917d7ac5104ce1f2ffecd7134ffa3a4  proto2.hpp
6de0cb662c17571fe86a96afc42ee52cf7fcdd3c72abf6eadb01a8ad0e8ca484  proto3.hpp
c479b68d7a72f3f51ffa89e028b50dce5f3337ac0294f6a081c9d58410ee24ad  tests.hpp
d78bf427be23299ff976c716308d26f7667d5b24443271eb991f799b5c9ac63c  gap.hpp
0fcb9d909679b8ceb9eac2d93b63f281a629385ab143ee82892e5480e4cc9ee4  main.hpp
91b78f9addc1ab910502568e81128ee47c0cd2def020d9a0b280f9547a885d2c  run.sh
e0ae18794104f1bf8e72289a8bdd0152ea86ed90a0eaa9e2bda0e83c2cdf69a8  cost.py
```
