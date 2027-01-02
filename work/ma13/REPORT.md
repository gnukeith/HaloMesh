# ma13 · binding a frozen proposal trie + target-only draw verifier into V's real step interfaces

**Decision.** The missing link is buildable and it is exact: a frozen deterministic
proposal trie plus a target-only draw verifier binds to V's plan rows, positions, token
history, KV ring/pages/journal, pending correction and rollback with **zero** divergence
from serial native sampling over 400 steps, every traversed row checked. But once the
binding is costed at equal rows, **it loses to V's strongest native q chain in every
regime where the chain's Q ranks like the target**, and where it wins the margin is at
most 3.4%. No speed is claimed; nothing here is a time.

## 1. What was built

`work/ma13` is an isolated host prototype: `ma13_vprim.py` (V primitives transcribed line
for line), `ma13_binding.py` (the trie, the V-shaped plan, the mask, the state model, the
tree step and V's own chain step), `ma13.py` (checks, negative controls, cost). Nothing
from V is executed; the source is read only. Small real shape first: `VOCAB=64`,
`WINDOW=8`, `PAGE_TOKENS=8` (`kWindow == HM_PAGE_TOKENS`, as V static-asserts),
`CTX_MAX=4096`, `R=8` rows (root + 7 proposal nodes, depths 0..3) and `R=12` (root + 11,
depths 0..2).

The synthetic target's law is a deterministic function of **the tokens a row is allowed to
attend**, so a mask error is a token inequality rather than a tolerance. That is what makes
the mask checks discriminating.

## 2. The six gaps that are the missing link (all read from V)

| # | Gap | V site |
|---|---|---|
| G1 | row index and position offset are the same integer | `engine.cpp:1585` `row.abs_pos != slot.pos+j`; `forward.cpp:2768-2769` `rows[i].token_id != spec_drafts[i-1]`; `runtime_ops.hip:1448` `pos = d->p0+r`; `runtime_ops.hip:1236` `a.row+pos-a.pos`; `runtime_ops.hip:1244` `a.pos+r-a.row` |
| G2 | the tree mask exists in the ABI and is never read | `include/halomesh_engine.h:70-71` + `flags` bit2 "tree mask valid"; assigned `engine.cpp:1737-1738`, serialized `1513-1514`, parsed `1610-1611`, consumed nowhere |
| G3 | the journal is row-indexed and saves the value *that row* displaced | `runtime_ops.hip:1453-1456`, restored `999-1009`, clamped `runtime_internal.hpp:1697` |
| G4 | rollback is one integer, `valid_rows`, retaining rows `[row0, row0+valid_rows)` | `forward.cpp:3240-3285`, `runtime_internal.hpp:1671-1727` |
| G5 | the pending correction is prefix-shaped | `runtime_internal.hpp:768` `CorrectionRows::keep`, `790-798` "live sequences form a prefix" |
| G6 | `SpecPages` spans rows, not positions | `runtime_internal.hpp:1712` `last = (pos+rows-1)/kWindow` |

G2 is the sharpest: `tree_mask_lo/hi` is one 64-bit pair for the whole plan. The ancestor
relation for `kSpecMaxRows = 513` rows needs `R*ceil(R/8) = 33345` bytes (measured, F1), or
20480 bytes as an ancestor list. The ABI field cannot carry it, and no runtime code reads
it. The mask has to be built, not reused.

## 3. The binding, and what makes it exact

* **Positions.** `abs_pos = p0 + depth`; siblings share a position. RoPE stays correct
  because each branch is a separate continuation of the same prefix.
* **Mask.** An explicit ancestor map per row, derived from the frozen trie alone. V's
  within-step read `packed + (a.row + pos - a.pos)` becomes `packed[ancestor(j)]`, and the
  per-query causal mask admits only the query's own ancestors.
* **KV.** A **position-indexed** journal (one save per touched position, before the first
  write) plus a **re-scatter of the committed rows** after the walk. This is required
  because siblings at one depth write the same ring slot and the committed node is often
  not the last writer.
* **Rollback.** Driven by the committed path, not by a row prefix: restore every touched
  position that has no committed owner, re-scatter the committed rows, replay the
  compressor and the engram history over the committed path's input tokens, release pages
  beyond the committed position span.
* **Draws.** Exactly one target-only draw per visited node, in path order, keyed by
  `emit_index = emitted + depth`. No q, no residual, no proposal-side randomness.
* **Pending correction.** The deepest visited node's draw; internal miss is a correction,
  a leaf draw is a bonus. Next step's anchor is the last emitted token.

The anchor convention matters and is easy to get wrong: the row at position `processed`
consumes the re-fed last token, so the token journal is one entry longer than `processed`.
Getting this wrong was the only defect that broke tape parity during development; it is
now asserted on every step.

## 4. Exactness results (all pass, 39/39 checks, exit 0)

* **Prior ids and positions** on every traversed row: 0 violations over 400 steps in two
  regimes. Each committed row's input token equals the previous committed token, its depth
  equals its path index, and `abs_pos = p0 + index`.
* **State equals serial native sampling**: 0 mismatched steps. `emitted`, `processed`,
  history, the token journal, all 8 ring slots, the page table and the engram history all
  match a serial run of the same number of tokens from the same prior state.
* **Target-only serial RNG**: exactly one draw per traversed row, in path order, with the
  serial key; 0 violations. The tree's q bytes are 0.
* **Proposal frozen**: the trie digest is unchanged across every step.
* **Order invariance**: BFS and DFS row order give the identical 138-token stream and an
  identical final state.
* **Degenerate cross-check**: a chain-shaped trie reproduces V's `verify_one_hot` token for
  token (144 vs 144), which validates the walk against V's own one-hot verifier.

## 5. Negative controls (every one detected)

| control | result |
|---|---|
| chain mask instead of ancestor mask | 74/60 steps mismatch |
| V's row-indexed contiguous restore | 95/60 steps mismatch, ring slots 0-3 |
| row-index key instead of depth key | 70/60 steps mismatch |
| posthoc proposal token | frozen digest changes, detected |
| wrong root prior id | rejected by `validate_trie` |
| V's fixed-step speculative key | 262/200 steps differ from serial |

The last one is a finding, not a fix: V's actual key
`mix64(seed ^ step*C ^ seq<<32 ^ (emitted+r) ^ 0xD1B5...)` uses one `step_id` for the whole
step, so it cannot reproduce a serial run that advances `step_id` per token. V's key is used
unchanged in this study. A schedule variant keyed `(step_id+depth, emitted+depth)` is what
gives 0 mismatches; that is a different key schedule, not a change to V's RNG function.
Note also that V already runs **two** RNG domains in one speculative step: `sample_row`
(`forward.cpp:554`, no separator) and the dense q walk (`forward.cpp:3139`, with
`0xD1B54A32D192ED03`), and `forward.cpp`'s `mix64` pre-adds `0x9e37...` while `spec.cpp`'s
does not (A1, A2).

## 6. Equal-cost comparison and the retained-gain question

Both arms pay the same `R` target rows and the same `R-1` proposal tokens. `b` is V's
strongest native q chain (dense lossless-q, `forward.cpp:3123-3240`) and `c` is the bound
tree; `1hot` is V's `verify_one_hot` chain.

```
regime     shape        R |   tree c      q b     1hot |     c/b    h_max
aligned    ragged8      8 |    2.295    8.000    2.025 |   0.287   -0.713
stale      ragged8      8 |    1.055    1.020    1.025 |   1.034    0.034
skew       ragged8      8 |    2.295    8.000    2.025 |   0.287   -0.713
sharp      ragged8      8 |    2.295    2.575    2.025 |   0.891   -0.109
miscal     ragged8      8 |    1.025    1.020    1.020 |   1.005    0.005
rootmiss   ragged8      8 |    1.000    1.000    1.000 |   1.000    0.000
aligned    wide12      12 |    2.575   12.000    1.995 |   0.215   -0.785
stale      wide12      12 |    1.045    1.020    1.025 |   1.025    0.025
skew       wide12      12 |    2.575   12.000    1.995 |   0.215   -0.785
sharp      wide12      12 |    2.575    2.610    1.995 |   0.987   -0.013
miscal     wide12      12 |    1.040    1.020    1.020 |   1.020    0.020
rootmiss   wide12      12 |    1.000    1.000    1.000 |   1.000    0.000
```

**Where losing, the minimum step time for a retained gain does not exist.** The rate ratio
is `c/(b*r)` with `r = 1 + h >= 1`, so whenever `c <= b` the bound is empty: no step time,
however small, can retain a gain, because the loss is in commits per row and not in time.
Where `c > b` the maximum admissible whole-step overhead is `h < c/b - 1`, which in this
study never exceeds **0.034**. A 3.4% overhead budget cannot survive a mask build, a
position journal and a re-scatter pass, so the honest reading is that the bound tree is not
competitive at equal rows in this shape.

The reason is measured, not assumed: the target's own top-1/top-2/top-3 mass is
0.5302 / 0.7666 / 0.8841. A tree whose children are the target's top-w hits exactly that
mass per node, so at `w=2` it is capped near 0.77 per depth while a q chain that ranks like
the target accepts with probability 1 at every depth and spends all `R-1` rows on depth.
Breadth costs rows; depth is free to a q distribution.

## 7. Counted cost per step (R=8, ragged8, mean over 200 steps)

| counter | tree | q chain |
|---|---|---|
| rows | 8.00 | 8.00 |
| proposal nodes | 7.00 | 7.00 |
| drafter contexts | **4.00** | 7.00 |
| traversed / unused rows | 2.29 / 5.71 | 8.00 / 0.00 |
| draws (accept + residual) | 2.29 (0+0) | 8.00 (7+0) |
| mask bytes | 84 | 0 |
| journal bytes | **2112** | 4224 |
| packed bytes | 4224 | 4224 |
| q bytes | **0** | 4608 |
| re-scatter rows | 2.29 | 0 |
| restore positions | 1.71 | 0 |
| compressor replay rows | 2.29 | 8.00 |
| re-proposal nodes next step | 7.00 | 7.00 |

Two real tree-side savings that do **not** show up in commits: it needs fewer drafter
contexts (4 internal nodes vs 7 drafted positions) and it stores no q at all. At V's real
sizes the dense filtered q is `K*kVocab*8 = 505.0 MiB` per session (arithmetic only,
nothing allocated). The tree pays instead for the mask and a re-scatter pass, which is
exactly the trade the commit counts say it loses.

## 8. Negative results kept

* At equal rows the tree loses to a well-ranked q chain in every regime tested, by up to
  4.6x in commits. Depth beats width whenever Q ranks like P.
* V's `spec_valid_rows(R,0) = 1` floor would retain row 0 and advance `processed` by one
  with zero emitted tokens, breaking the `processed - emitted` invariant. A tree needs 0
  under an in-flight cancel (D8).
* V's `SpecPages(pages, pos, rows)` over-counts a ragged tree's page span at 2048 of 4096
  start positions and reads past the page table at 7 of them (D10). The rollback guard
  skips untouched pages, but the snapshot copy does not.
* A tree whose children are the drafter's top-w is capped by the target's top-w mass, so
  widening `w` past the point where `P(top-w)` saturates buys nothing and costs rows.

## 9. Limitations

Host only. No device, no HIP, no Rust, no model, no weights, no network. `build_distribution`
is transcribed for the greedy, full-vocabulary and top-k branches; the `top_p` branch and
the unfiltered 3-rank gumbel path are not exercised. The target is a synthetic deterministic
law, so the commit counts measure the binding and the shape trade, not any real acceptance.
The ancestor mask is modelled as an index map, not as a device attention kernel. V's actual
sync count, launch count and elapsed time are unknown and are not credited anywhere. No
number in this report is a speed.

**Evidence level: L1 math + L2 simulation + L3 host prototype.** Not L4 or above.

## 10. For coordinator A

Smallest next step, in order:

1. Do **not** wire the tree into V on this evidence. The equal-row comparison is negative
   where it matters and the positive cells have a 3.4% overhead budget.
2. If the shape question is still open, the discriminating experiment is cheap: measure the
   real target's top-1/top-2/top-3 mass over 200 real contexts. If top-2 mass is not
   materially above top-1 mass, no width-2 tree can pay for its own mask.
3. The two structural facts worth carrying forward regardless of the shape decision are
   **G2** (the ABI's `tree_mask_lo/hi` is dead and too narrow to be revived as-is) and
   **G6** (`SpecPages` must take a position span, not a row count, before any ragged shape
   is allowed).

Reproduce:

```
cd work/ma13 && ./run.sh
```

Runs on core 0 under `flock -x .../review/cycle/limits/0 taskset -c 0`, `ulimit -c 0 -f
16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=$PWD`. Verifies `inputs.sha256` before and
after, writes `results.txt` and `manifest.sha256`. Two consecutive runs are byte-identical.
Exit 0 with `CHECKS total=39 failures=0`.

## 11. Artifacts (all under `work/ma13`)

`PLAN.md`, `REPORT.md`, `ma13_vprim.py`, `ma13_binding.py`, `ma13.py`, `run.sh`,
`results.txt`, `inputs.sha256`, `manifest.sha256`.