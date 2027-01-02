# A02 — frontier tree verification: REPORT

[Local workflow details omitted.]
no web access, no package installs. Evidence level **L1 (math) + L2 (host simulation)**. Nothing
here is an L4+ hardware claim and nothing here is deployable as written.

## 1. Outcome

A tree-shaped speculative verification layout for reference-v8 **can be made exactly lossless for both
greedy and sampled decoding**, and the layout constraints that break a naive port are now pinned down
with executable counterexamples. The performance case for trees is **not** established: in my
simulation a linear chain beats every tree at equal row budget once the drafter is good, and the only
upstream number that favours trees compares 12 rows against an 8-row chain. Treat trees as an open
question with a known-correct design, not as a win.

## 2. What reference-v8 does today (read-only inspection)

Verification is **linear chains only**, one chain per sequence slot:

- `kernels/runtime/src/spec.cpp:202` — `spec_verify_plan` builds `V = min(K+1, kSpecMaxRows, ctx_rem, out_rem)`
  rows: `V-1` drafts plus one bonus row, row `k` at absolute position `start_pos + k`.
- `kernels/runtime/src/forward.cpp:2766` — a run's rows must satisfy
  `abs_pos == run.p0 + k - i`, i.e. **contiguous and increasing**. A tree breaks this by construction,
  because siblings share a position.
- `kernels/runtime/src/runtime_internal.hpp:728` — `DraftGroup::Slot::key(column)` maps columns `[0,n)` to
  the window ring and `[n, n+count)` to `kWindow + column - n`: **one contiguous private arena range**.
  The chain assumption lives in the key mapping, not in a mask.
- Rollback is a **contiguous suffix** operation: `forward.cpp:3245` `window_restore_span`, and
  `runtime_internal.hpp:1697` `journal_restore_count(rejected) = min(rejected, kWindow)`.
- Row-indexed saves: ring journal at `(layer, base+r0)` (`forward.cpp:1167`), compressor inputs at
  `(compressor, base+r0)` (`forward.cpp:1209`), top-k picks at `(stage, first)` (`forward.cpp:1316`).
- Compressed state is snapshotted before the batch (`forward.cpp:2848`) and replayed over `valid_rows`
  (`forward.cpp:3248-3262`). DSpine predecessor saves are keyed by `(first row, valid_rows)`
  (`forward.cpp:3285`, `dspine2.cpp:1250`). Pages roll back through `SpecPages::rollback`
  (`runtime_internal.hpp:1710`).
- Exactness machinery: `greedy_commit_count` (`runtime_internal.hpp:1668`), `verify_one_hot`
  (`runtime_internal.hpp:1636`), full-q accept/residual (`forward.cpp:3150-3210`), sharded q slabs
  (`spec.cpp:47`, 64 rows x 43104), sparse q (1024 ids).

**Dead hook.** `tree_mask_lo/hi` ("speculative parent/child mask",
`kernels/include/halomesh_engine.h:70-71`) is in the ABI, plumbed into `StepPlan::tree_lo/tree_hi`
(`runtime_internal.hpp:852`), serialised (`engine.cpp:1513,1610`), assigned (`engine.cpp:1737`) and zeroed
by the gateway (`control-plane/src/ffi.rs:254`) — and **never read by any kernel or forward path**. A
grep over the whole v8 tree returns only declarations, copies and the zeroing. It is also the wrong
shape: one batch-wide 64-bit pair cannot carry a per-row ancestor set for `kSpecMaxRows = 513` rows.

## 3. The layout this argues for

Spine-major, positions by depth, deferred commit:

- Row 0 is the anchor (the last committed token), exactly as in the chain. A node at depth `d` gets
  RoPE/absolute position `p0 + d`; **siblings share a position and differ only in arena row id**.
- Rows `[0, D)` are the spine; each side branch is one contiguous block. Every row's ancestor key
  columns are then **at most two contiguous ranges** (spine prefix plus its own block prefix), so the
  single-range assumption in `key(column)` becomes a two-range one instead of a per-row index list.
- The persistent ring and page table are **not written during the pass**. A commit pass scatters the
  accepted path's rows and replays the compressor and the row-indexed saves **in path order**.

The decisive structural fact: **the accepted path always occupies depths `[0, accepted]` contiguously**,
so the rollback *is* a suffix — in **depth** space. v8 indexes its journal by **row**, which is the
same thing for a chain and the wrong thing for a tree.

## 4. Prototype

`a02_tree_verify.cpp`, single file, C++17, no dependencies. It models v8's persistent structures at
1/16 scale (window ring, 3 compressors, page table with `PAGE == WINDOW`, row-indexed saves, a
drafter predecessor save) and a synthetic target whose logits depend on **all three** of ring,
compressed state and page contents, so any mask, rollback or page bug moves the output.

The oracle is a pure function of the token history with **no ring, no page table and no incremental
state anywhere in its path**. This matters: my first oracle shared `commit_row` with the subject, and
a page-handling bug was invisible because both sides had it. That blind spot is now closed.

Command: `g++ -std=c++17 -O2 -Wall -Wextra -o a02_tree_verify a02_tree_verify.cpp`
then `taskset -c 1 ./a02_tree_verify all`. Full output in `run_all.txt`.

### 4.1 Correctness (all PASS)

| Check | Result |
|---|---|
| greedy, spine-major layout, 400 tokens vs independent oracle | match |
| greedy, DFS pre-order layout, 400 tokens | match |
| sampled (temp 0.9), spine-major, 400 tokens | match |
| sampled, DFS pre-order, 400 tokens | match |
| committed state == serial state, greedy + sampled, deferred commit | match |
| committed state == serial state, greedy + sampled, eager ring + journal | match |
| EOS termination identical in tree and serial | match |
| partial page + rollback (97 steps, 8-row trees) | match |
| duplicate sibling tokens / argmax ties | match |
| unequal histories (3 vs 40 processed) in one row budget | match |
| deferred commit holds exactly the pages it needs | leaked 0, ref 23, need 23 |
| eager mode releases rejected-branch pages | leaked 0, ref 23, need 23 |
| every parent precedes its children; depth = parent + 1 (both orders) | holds |
| row index >= depth, so a path gather never overwrites a live row (both orders) | holds |
| duplicate sibling tokens give bit-identical rows | confirmed |

### 4.2 The rule, and why no q is needed

Greedy: emit the argmax at each node; follow the child carrying that token; stop when no child
matches. Sampled: draw `y ~ p(.|ancestors)`, follow the child equal to `y`, else emit `y` and stop.

In both cases **the emitted token at every depth is the target's own pick given the accepted
ancestors**, so the emitted stream has exactly the target law. The "correction on rejection" is simply
the emitted `y` — there is no residual distribution to compute, and therefore **no proposal
distribution q to carry**. Measured: TV distance of the first emitted token against the target
marginal over 200,000 trials is **0.0051** (sampling noise), while the tempting q-based variant gives
**0.5883**.

This is the whole economic argument for trees, and it is a memory argument, not a FLOP argument: a
sampled chain in v8 needs a full-vocab proposal row per draft (23 rows x ~1.03 MB as FP64 at
`kVocab = 129280`, or a sharded slab gather), and a tree needs none.

### 4.3 Real counterexamples (each produced by running the prototype)

| Unsafe variant | Detected as |
|---|---|
| chain mask: row-order prefix instead of ancestors | token divergence at index 2 (got 44, want 23) |
| commit replaying rows `[0, valid)` instead of the accepted path | divergence at index 3 (got 4, want 39) |
| commit taking the last row's saves | divergence at index 1 (got 23, want 3) |
| eager ring write with no journal restore | divergence at index 1 (got 19, want 3) |
| **ring journal indexed by row (v8's chain indexing) on a tree** | divergence at index 1 (got 18, want 3) |
| walking past EOS | divergence at index 183 (oracle ended) |
| never releasing rejected-branch pages | 102 pages leaked of 125 allocated |
| naive per-child q acceptance | TV 0.588; first-token mass on token 0 is 0.2976 against a target 0.0149 |

A positive control runs first (a branch-heavy tree whose spine takes the *second* candidate still
matches the oracle), so these failures are the unsafe behaviour and not a broken harness. Two of these
variants initially passed because the walk never left the spine; the control and `spine_rank` exist
because of that, and I would not trust a tree test that never exercises a branch.

### 4.4 Negative finding: at equal rows, depth beats breadth when the drafter is good

Mean accepted drafts per verification pass, greedy, 24-row budget, `acc` = probability the drafter
proposes the true top-1 at a node:

| layout | rows | ranges | journal | acc 0.20 | acc 0.40 | acc 0.60 | acc 0.80 | acc 0.95 |
|---|---|---|---|---|---|---|---|---|
| chain 23 | 24 | 1 | 24 | 0.262 | 0.634 | 1.731 | 4.719 | 11.200 |
| spine 12 + w2 b1 | 24 | 1 | 13 | 0.307 | 0.649 | 1.731 | 4.719 | 9.167 |
| spine 6 + w3 b2 | 21 | 2 | 9 | 0.280 | 0.679 | 1.815 | 3.816 | 4.903 |
| spine 4 + w4 b3 | 20 | 2 | 8 | 0.289 | 0.634 | 1.507 | 2.660 | 3.692 |

The crossover sits around `acc` 0.6-0.7. Below it breadth wins slightly; above it the chain wins
decisively. **This contradicts the hypothesis in my own PLAN.md** and is the most important result
here. `acc` is a parameter I chose, not a measurement, so this table locates a question rather than
answering it: what matters is the real drafter's top-1 accuracy and its top-k mass on the target, and
neither is measured for this model.

The structural columns are real and independent of `acc`: a tree needs a **smaller** ring journal
than a chain at equal rows (journal is indexed by depth, and a tree has fewer depths), and deferred
commit needs **none** at all. Both orders needed only 2 contiguous ancestor ranges on the shapes
tested, and an ancestor-copy scheme would have needed 84 copies for the same 21-row tree.

Measured host cost of compiling a layout on this machine, core 1: 916 ns for a 21-row tree
(43.6 ns/row) on the final run, 1458 ns (69.5 ns/row) on an earlier run. That spread is real noise;
this is a tiny synthetic tree on one core and covers only the layout build, not the walk or the commit.

## 5. Upstream evidence (designated local snapshots, read-only, not executed)

`cycle/upstream/atlas` at revision `2d67d6f829d963a5cfe90fe5be197fabc1358ba4` already ships an exact
tree verify. What I read and what it settles:

- `crates/spark-model/src/speculative/draft_tree.rs:116` `walk(pick)`: "from the root, step into the
  child whose token is the current row's pick while one exists... the last row's pick is the bonus."
  This is the same rule I implemented, and it is written to take `pick` from outside, so it is
  mode-agnostic (argmax or sample) exactly as I claim.
- `draft_tree.rs:136` `validate()`: root at row 0, every parent an earlier row one level up, subtrees
  contiguous in pre-order, **sibling tokens distinct**. Rows are depth-first pre-order, so a pure chain
  is rows `0..k` with parents `t-1` — the chain is a special case of the tree.
- `draft_tree.rs:227` `best_first`: nodes admitted best-first by path probability, ties to the
  shallower then the lower token, and duplicate candidate tokens **merged into one child with summed
  mass**. My prototype confirms the merge is not just tidy but exactly lossless: two siblings with the
  same token produce bit-identical rows, so the second row is pure waste.
- `crates/spark-model/src/model/trait_impl/verify_tree.rs:107` `tree_layout`: row `r` sits at
  `prefix + depth(r)` and reads **its own block table** — the sequence's blocks, then private blocks.
  Ancestor attention is done by **physically copying** each row's ancestors' K/V into that row's private
  blocks (`kv_slot_copy_bf16`), capped at `KV_MAX = 512` copies per attention layer (line 51). That
  is a different mechanism from v8's shared arena, and it is the main cost I would avoid with a
  two-range layout.
- `verify_tree.rs:383` `commit_dflash_tree_impl`: the commit copies the accepted path **from the
  deepest accepted row's private blocks** — no replay — and moves the accepted rows' drafter-context
  captures into path order. The GDN state is the deepest row's rollback slot, or replayed from H0 under
  a defer flag. That is the same "row-indexed saves must be gathered in path order" fix I identified
  for v8's `dfly_topk_save` and `spec_comp_save`, and it is the better commit: one scatter from one
  source row beats replaying the compressor.
- `verify_tree.rs:354` — "rows[i] >= i, so copying in order never reads an overwritten row." A real
  constraint on any layout that gathers rows into path order; both of my orders satisfy it, and I test it.
- `crates/spark-model/src/model/trait_impl/verify_tree_check.rs:168` — an opt-in serial check
  (`ATLAS_DFLASH_TREE_CHECK=1`) that decodes every root-to-leaf path serially before the verify, then
  compares each row's logits and final hidden byte for byte, and after the commit compares the live GDN
  state and the path's K/V. **It is argmax-only**: `tree.walk(&picks)` over argmax picks. So the
  sampled half of my result is not covered there, and my sampled oracle is the part with no upstream
  precedent in what I read.

**Where upstream contradicts me.** `draft_tree.rs`'s header claims an offline replay of 15k anchor
positions measured **+11% (code), +12% (math), +22% (prose) tokens per round** for a 12-row tree over
"the 7-draft chain". Two caveats I can check from the text: a 7-draft chain is 8 rows, so this is 12
rows against 8, **not an equal-row comparison**; and `MAX_ROWS = 16` (line 33) is a much narrower tree
than v8's `kSpecMaxRows = 513`. I did not reproduce these numbers and cannot, so I report them as the
upstream's own claim. They are the strongest existing evidence that trees help at all, and they are
consistent with my table only in the low-`acc` regime.

## 6. What I would do next, and what I would not

Worth doing on a dev machine, in this order:
1. Measure the real drafter's top-1 accuracy and top-k mass on the target for this model. That single
   measurement decides chain versus tree, and my table says the decision flips on it.
2. Measure the real cost of the q gather for a sampled chain. If it is small, the q-free tree loses its
   main advantage and the chain wins on the evidence I have.
3. Only then implement: relax the `abs_pos` check in `forward.cpp:2766` to `p0 + depth`, add a
   depth-indexed ring journal, gather the row-indexed saves in path order, and add a tree walk next to
   `greedy_commit_count` / `verify_one_hot`. The dead `tree_mask_lo/hi` field is the natural off-by-default
   enable, but it needs a per-row ancestor table, not one batch-wide pair.

Not worth doing: an eager ring write for a tree. It needs a journal, a restore, and page release, and
the deferred commit needs none of them and produced identical state in every test.

## 7. Limitations

- The prototype is a **model** of v8's structures at 1/16 scale, not the real kernels. It proves the
  layout and rollback logic, not that v8's attention kernel can take two contiguous key ranges per
  query — that is a kernel change and it is unverified.
- The synthetic target's distribution is my own construction, and `acc` is a parameter, not a
  measurement. The cost table is an L2 simulation of a made-up drafter.
- Sampled parity is checked token-for-token with an RNG keyed by `(seed, seq, emitted index)`. v8 keys
  its verify RNG with `step_id` as well (`forward.cpp:3155`), which makes token-for-token tree-versus-serial
  parity undefined there; on real hardware the check must be distributional. I ran both.
- No hardware, no target, no live inference, no cluster contact. No claim about tok/s, TTFT or memory
  on the real machine is made or implied.
- I read only my designated inputs. Other snapshots in `cycle/upstream` are not mine and were not read.

## 8. Artifacts (relative to `work/a02/`)

| Path | sha256 |
|---|---|
| `PLAN.md` | `bd944111d22694a1d41445aef880ba02f06701ab0ce6044498e9d4d689041c96` |
| `a02_tree_verify.cpp` | `781d2ab4b6ab6120a5864a57bd41ed8b53b6e26da683d53e2385576297a71e88` |
| `a02_tree_verify` (binary, g++ 16.2.1 -O2) | `4ed9efa5e1103cdfc5d7dccc0d053cc86a35837918b47b6b7d466cc305b4b2aa` |
| `run_all.txt` (full output of `taskset -c 1 ./a02_tree_verify all`) | `0164473558aa63252b9e124e7379648b7a2e43f6061553d3758e94454acbd9c1` |

Scratch footprint 168 KiB, inside the 256 MiB limit. Nothing written outside `work/a02/`.
