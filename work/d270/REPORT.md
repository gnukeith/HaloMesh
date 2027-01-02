# D270 REPORT — two-choice break-even charged in the three-rank caller

**Decision for A/D268.** The compatible proposal set (ordinary, suffix, K2, K3,
two-choice U2 at K=2/3) + refused best2 tree are bound to one serial target law
and one `StepInput` adapter. With all eight charge dimensions counted at equal
scheduled rows W=1024/family, the winner changes by family and by one weight:

| family | equal-work winner | costc | tasks | commits | step/commit | break-even (exact) |
|---|---|---:|---:|---:|---:|---|
| edit | suffix | 7.969 | 7 | 920 | .513 | k3 wins iff `w_step>13.080`; ord wins iff `w_step<`? ord vs suffix needs `w_step<-2.65` (never) so suffix beats ord for all `w_step>=0` |
| code | ordinary (.0059 margin) | 13.156 | 8 | 1024 | 1.000 | tc3 beats ord iff `w_step>20.564`; k3 iff `>22.880`; k2 iff `>20.177`; suffix parallel in step (needs `w_prop<-10.36` or `w_row<-9.61`) |
| reason | K3 | 10.469 | 6 | 881 | .294 | ord beats K3 iff `w_step<4.194`; suffix iff `<4.928`; K2 vs K3 parallel in step, K2 wins iff `w_prop>8.483` or `w_row>19.335` |
| prose | K3 | 11.912 | 6 | 778 | .334 | ord iff `w_step<6.130`; suffix iff `<5.951`; K2 iff `<2.934` |

Reference weights are row-units (row=1, prop_node=.25, prop_entry=.05, suffix_probe=.05,
draw=.15, byte=1/65536, round=2, step=8) — **not timing**. Every tie is exact rational:
`w*=(Cw_other/cw - Cb_other/cb)/(Nb/cb - Nw/cw)`; positive `w*` = candidate wins above it.
At the reference step=8, edit→suffix, code→ordinary, reason/prose→K3. Equal-row R=4
winners: edit suffix (k3 needs `w_step>13.080`), code suffix (k3 `>22.740`, tc3 `>20.428`),
reason K3 (suffix needs `w_step>4.928`, tc3 never), prose K3 (suffix `>5.951`, tc2 `>81.18`
in prop but negative in step/rows). R=3: edit/reason/prose K2; code TC2 (favorable).

**Favorable / contrary two-choice.** code `tc2` 602 commits vs `k2` 596 (`+6`), `tc3`
481 vs `k3` 471 (`+10`) — Q sharp on low-mass rank while top-2 carries .452 mass, so U2
caps overconfidence; edit `tc2` 588 vs `k2` 1003 (`-415`), `tc3` 493 vs `k3` 992 (`-499`)
because `min(p,.5)` caps a peaked .94 top-1; reason/prose also lose (`-149..-261`).
Tasks exact (partial excluded): e.g. edit ord 8 / suffix 7 / k3 7 / tc3 3.

## What is bound (source-bound, no reimplementation of the target draw)
`extract.py` pins 7 V hashes and line-checks first/last lines, then emits: spec
`TokenHistory::grow/append`+`ngram_draft` (944-998), `plan_build_words`→
`valid_spec_batch`→`plan_parse_words` (engine 1502-1686), `verify_one_hot` (1635-1647),
`greedy_commit_count`/`spec_valid_rows` (1664-1676), math `Rng`/`sample_logits`/
`build_distribution`/`sample_distribution` (191-336, 428-688), forward
`mix64`/`filtered_rng` (496-506). Attention gate `m<=16`/`n-tree_start<=16`
(attention.hip:385-386) and `pa.tree=nullptr`×3 (forward 1357/1404/1446) are asserted.
Serial target: 8-support logit row, support-only fast path **bit-identical to V full-vocab
256/256 checks** (`BIND64/BIND128/BIND256`: p bytes, filtered token+state, distribution
token). Every step builds a real `StepPlan` and round-trips `plan_build_words→parse`
(37 arms×family; `mismatches=0` all arms). Suffix calls V `verify_one_hot` on V
`ngram_draft` history; K2/K3/TC2/TC3 use V lossless-q accept/residual/bonus with serial
key `(S+r,e+r)` per a154; tree best2 uses one target draw per node `(S+depth,e+depth)`.

## Workloads, frozen seeds/depth acceptance (expected vs observed)
Explicit ranges written by `--freeze` to `frozen.txt` (sha below): edit motif 6..24
g1 2.6..4.5 qtemp .85..1.15; code motif 200..256 (no short cycle) g1 .25...70
g2x .02...08 qtemp 3..6 (overconfident) qnoise 0...1; reason motif 6..16 g1 1.2..2.2;
prose 5..12 g1 .8..1.6. Calib 8 tasks/family (W=256) freeze per-arm depth-0..3
acceptance + task-cluster SD; eval 12 disjoint held-out seeds/family, L=128, W=1024.
`DEPTH_TOTAL cells=80 failures=0` (tol 3·SE_binom+2·SD_task; low-n<160 reported only).
Top masses eval: edit .942/.983, code .275/.452, reason .731/.879, prose .576/.764.
`.999` etc per family per depth are in `results.txt` `DEPTH` lines.

## Charges (all count columns in `results.txt` CSV)
rows/visited/unused, prop_nodes/entries/suffix_probes/drafts, tdraws/acc/resid/bonus/
prop draws, rej_early(d0)/rej_late(deepest draft), accepted/bonus/corr, journal
`rows*40*528`, ring restore `min(rej,128)` rows, comp snapshot 24576 every spec step,
replay valid rows, tree touched-position journal/rescatter + `R*ceil(R/8)` mask,
plan words*4*2, gate `(17+16S)*4+8`×3, learned packet `3*8*1024*8` B, sparse-q local
`entries*12`, rounds gate/plan/prop(1+k+2)/verify, steps. Early vs late vs bonus single
step probes (96 lines, all families/arms): e.g. edit k3 early commits1/rej3/resid1/
replay1 vs late commits3/rej1/replay3 vs bonus commits4/rej0; tree R=4 early 1/3 vs
late 2/2 vs bonus 2/0; full table in results. Replay/comp/journal dominate reject cost.

## Refused structures (explicit)
best2 tree best-first 2-ary expansion with shared ancestor rows, `V_REFUSE` produced by
running V's own single-slot chain check + `valid_spec_batch` + attention gate:
`tree4/8/16`: `forward.cpp:2768-2769 chain row/token/abs_pos fails at fork sibling` +
`valid_spec_batch abs_pos != slot.pos+j`; R=32 additionally `attention m<=16` (20/20
shapes refused = 5 R × 4 fam). Kept costed: edit tree16 costc 10.01 vs suffix 7.97
(needs `w_step>13.44`), code tree4 21.14 vs suffix 13.22 (`w_step>30.86`), reason/prose
tree never wins at nonnegative step (w* negative); mask bytes 1024-2047, rescatter
committed rows, touched journal 3-6 positions. Favorable refusal cell = edit tree16
(`w_step>13.44`, 5 tasks/507 commits, 517 unused rows); contrary = reason tree4
(`w_step*=-16.95`, 629 commits vs K3 881).

## Controls & exactness
* `NEGCTL_TOTAL mutated=3986 failures=0`: mutating predicted tokens *after* the miss
  changes proposal digest but **not** one committed token/task/commit count for every
  arm/family (tree mutates unvisited sibling edge). `POSCTL premiss_mutations tried=624
  changed=304` (test has power).
* `mismatches=0` for tape-exact arms (ord/suffix/tree) and `law_fails=0` for q arms;
  q arms `tape_diff>0` (95..766) is the known a154/d163 lossless-q tape vs serial draw
  difference — law parity checked per draft row `|mech-P|<=1e-12`.
* `REFUSAL tree_shapes_refused=20`; 3-rank gate/plan/packet bytes charged on every step.
* `g++16.2.1 == clang++23.1.8` byte-identical; two independent `bash run.sh` runs produce
  byte-identical `results.txt`; 5.3s wall, 320 MiB peak RSS (harness only).

## Artifacts / reproduce
`cd work/d270 && bash run.sh` (locks core 2, `ulimit -c 0 -f 16384`, temp build removed,
verifies `inputs.sha256` before/after, `cmp frozen.txt`).
* `adapter.hpp` — portable API: `make_task`, `make_q`, `build_chain`, `build_best2`,
  `d270::StepInput` (verbatim d225 fields + `arm,row_cap`), `d270::propose()` → frozen
  `ChainProp/TreeProp` digest/rows/`v_plan_ok/refuse`.
* `d270.cpp` (driver+controls), `extract.py`, `analyze.py`, `run.sh`, `frozen.txt`,
  `inputs.sha256`, `results.txt`, `PLAN.md`, `manifest.sha256`.
* Pins: V spec `3c601545…`, forward `49c99a73…`, math `ce7a3619…`, engine `eb9c89ef…`,
  runtime_internal `aeea9068…`, prefix `7aa43b57…`, attention `10993d99…`; d225 manifest
  `f14d4d…` verified; d247/d231/a154/d163/ma13/ma15/p8 manifests all verify at outset.
  `frozen.txt` sha256 `48f80e48a86400b1130a14c253778a283f0a4a42d7caeea7fd24100643338962`,
  `results.txt` sha256 `a753188b019ca054e3b7c70ec6e49652b1797ec4ec6445dd6593b20173fe0b66`.

## Gaps / uncertainty / named next test
L1 math + L2 simulation + L3 host only; no device/HIP/RDMA/timing, no model rates.
Step/prop/row unit weights are arbitrary row-units; replace with D268 measured per-step
host times & p8 merge/collective bytes to evaluate exact thresholds. Suffix probe count
is 1 (V 64-probe bound not timed); S=1 per stream (S=2/8 multi-slot validity left to
D268: plans already round-trip); filtered temp=1, EOS disabled (length cap), tree best2
uses Q-conditioned children (not d163 flat-8 fixture); unfiltered Gumbel path not in matrix.
**Next for D268/A:** wire `d270::propose()` into D268's real `verify_one_row` loop,
feed d225 `StepInput`, run S=1/2/4/8 with `frozen.txt` eval seeds, replace reference
weights with measured gate/plan/dspine2/verify host times, evaluate the four tables'
`w_step*`; keep best2 refused until tree mask + ragged plan (G1/G2/G4/G6) land.
