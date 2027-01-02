# A8 -> X08 · allocation decision for the deepest draft row

Relay through the coordinator. Source: `work/ma8/REPORT.md`, `work/ma8/evidence.txt`.
Evidence level **L1 + L2 only**. No hardware, no engine patch, no approval, no speed claim.

## The decision rule

At a fixed K the chain spends its last draft row on depth K. A single fork
(d92 `SingleForkPlan` layout, lenB = 1) spends that row instead on a one-token
branch holding the drafter's runner-up at depth j. The fork is worth taking iff

    max_j  P_{j-1} * D_j   >   P_K

where `A_d` is the probability that the row at depth d emits the drafted token
given it was reached, `P_i = prod_{l<=i} A_l`, and `D_d` is the probability
that the row at depth d emits the drafter's runner-up given it was reached. The
chain's own cost of the fork is exactly `P_K`; the fork's gross gain is exactly
`P_{j-1} * D_j`. Both sides are bounded by one commit per step.

Charge the fork an explicit fractional overhead h on the whole step, r = 1 + h.
The rule above is necessary but not sufficient: the fork must also beat the
overhead, i.e. `(b + P_{j-1} D_j - P_K) / (b * r) > 1` at the measured b.

## Per-cell verdicts (law measured on fresh single-token anchors)

Columns: value of the depth row given up (`P_K`), best gross fork gain
(`max_j P_{j-1} D_j`), net, verdict, best j. 20 fork / 25 depth over 45 cells.

```
regime               mode        K   depth P_K    alt P_{j-1}D_j net        verdict  j*
familiar-prose       greedy      2   0.750000     0.000000       -0.750000  depth    1
familiar-prose       greedy      4   0.625000     0.000000       -0.625000  depth    1
familiar-prose       greedy      8   0.500000     0.125000       -0.375000  depth    7
familiar-prose       onehot      2   0.274667     0.223333       -0.051333  depth    1
familiar-prose       onehot      4   0.069667     0.223333        0.153667  fork     1
familiar-prose       onehot      8   0.005333     0.223333        0.218000  fork     1
familiar-prose       lossless-q  2   0.545333     0.120000       -0.425333  depth    1
familiar-prose       lossless-q  4   0.314000     0.120000       -0.194000  depth    1
familiar-prose       lossless-q  8   0.102000     0.120000        0.018000  fork     1
moderate             greedy      2   0.250000     0.000000       -0.250000  depth    1
moderate             greedy      4   0.000000     0.250000        0.250000  fork     2
moderate             greedy      8   0.000000     0.250000        0.250000  fork     2
moderate             onehot      2   0.148667     0.204833        0.056167  fork     1
moderate             onehot      4   0.019500     0.204833        0.185333  fork     1
moderate             onehot      8   0.000167     0.204833        0.204667  fork     1
moderate             lossless-q  2   0.499667     0.093833       -0.405833  depth    1
moderate             lossless-q  4   0.276833     0.093833       -0.183000  depth    1
moderate             lossless-q  8   0.078667     0.093833        0.015167  fork     1
unfamiliar           greedy      2   0.000000     0.000000        0.000000  depth    1
unfamiliar           greedy      4   0.000000     0.000000        0.000000  depth    1
unfamiliar           greedy      8   0.000000     0.000000        0.000000  depth    1
unfamiliar           onehot      2   0.068000     0.098333        0.030333  fork     1
unfamiliar           onehot      4   0.004333     0.098333        0.094000  fork     1
unfamiliar           onehot      8   0.000000     0.098333        0.098333  fork     1
unfamiliar           lossless-q  2   0.586667     0.039667       -0.547000  depth    1
unfamiliar           lossless-q  4   0.328000     0.039667       -0.288333  depth    1
unfamiliar           lossless-q  8   0.115167     0.039667       -0.075500  depth    1
adversarial-all-fail greedy      2   0.000000     0.000000        0.000000  depth    1
adversarial-all-fail greedy      4   0.000000     0.000000        0.000000  depth    1
adversarial-all-fail greedy      8   0.000000     0.000000        0.000000  depth    1
adversarial-all-fail onehot      2   0.040000     0.030000       -0.010000  depth    1
adversarial-all-fail onehot      4   0.002667     0.030000        0.027333  fork     1
adversarial-all-fail onehot      8   0.000000     0.030000        0.030000  fork     1
adversarial-all-fail lossless-q  2   0.220167     0.000000       -0.220167  depth    1
adversarial-all-fail lossless-q  4   0.049667     0.000000       -0.049667  depth    1
adversarial-all-fail lossless-q  8   0.002667     0.000000       -0.002667  depth    1
runner-up-heavy      greedy      2   0.250000     0.250000        0.000000  depth    1
runner-up-heavy      greedy      4   0.000000     0.250000        0.250000  fork     1
runner-up-heavy      greedy      8   0.000000     0.250000        0.250000  fork     1
runner-up-heavy      onehot      2   0.151000     0.338500        0.187500  fork     1
runner-up-heavy      onehot      4   0.016833     0.338500        0.321667  fork     1
runner-up-heavy      onehot      8   0.000333     0.338500        0.338167  fork     1
runner-up-heavy      lossless-q  2   0.468833     0.108833       -0.360000  depth    1
runner-up-heavy      lossless-q  4   0.231167     0.108833       -0.122333  depth    1
runner-up-heavy      lossless-q  8   0.054167     0.108833        0.054667  fork     1
```

## How far this table can be trusted

The verdicts were cross-checked against two independent walks of the same
executable, both at equal target shape and equal drafter rows.

* **Paired fresh-anchor walk** (both arms driven from the same seeded,
  non-periodic single-token anchor stream, 3000 steps): agrees with the table in
  **44 of 45** cells. The one exception is familiar-prose lossless-q at K = 8,
  where the law's net is +0.0180 and the walk measures −0.0877 (679 forks, 88
  alt hits) — a cell whose law margin is smaller than the walk's noise.
* **One long trajectory** (3000 steps, no anchor reset): agrees in **32 of 45**.
  The 13 disagreements are the cost of context drift, not of the rule: once the
  two arms commit a different number of tokens on any step, every later row seed
  and every later context differs, so c − b stops being attributable to the shape.

**Consequence for X08: do not deploy this table.** The rule is the deliverable;
the numbers are a fresh-anchor illustration. Before any use, `A_d` and `D_d`
must be measured on the context distribution the deployment will actually see.

## Measurement contract X08 must satisfy

1. Measure `A_d` and `D_d` per session, causally, from **completed** steps
   only. Never read the target of the step being planned.
2. Measure them on the real decode context distribution. A fresh single-token
   anchor is not that distribution, and this study shows the two disagree.
3. Do not condition on target observations at all if the strict reading is
   required: `DrafterOnly` (O1) uses only the drafter's own numbers and is
   reported alongside the causal policy (O2) in `work/ma8/evidence.txt`.
4. Measure `h`. This study sweeps it and reports r = 1 + h; it does not
   measure it. Nothing here is a speed.
5. Keep K fixed. This study is not a row planner and does not choose K.

## Hard limits that do not depend on the measurement

* **3x is unreachable at equal target shape.** The fork changes a step's commit
  count by at most +-1, so `c/(b*r) <= (b+1)/(b*r) < 2` for every b >= 1 and
  every r >= 1. The largest ratio this study measured is 1.1975 paired and
  1.2241 on one long trajectory. Even an adversarial drafter whose runner-up is
  likelier than its top-1 reaches only 1.9608 on the swept grid.
* **Room.** The fork needs at least two draft rows per slot. Against V's 16-row
  `kDspine2HybridMaxRows` envelope and the 576-row `kSpecBatchRows` batch that
  holds at S = 1, 2, 3, 4 (8, 7, 4, 3 drafts per slot) and fails at S = 8 (1 draft
  per slot) and S = 16 (0).
* **No per-child q acceptance.** d92 `single_fork_plan.hpp:172-179` forbids
  accepting each branch child against its own q. The fork row must use the
  drafted token's existing q test plus the existing residual draw, continuing if
  the residual sample equals the runner-up (y05 `y05_leaf_fork.hpp:609-680`).
  The executable shows per-child acceptance moving the sampled law from
  [0.500000 0.200000 0.300000] to [0.500000 0.266667 0.233333].
* **Branch B has no drafted continuation** (lenB = 1). A longer branch B would
  need a second drafter round and is not claimed here.
