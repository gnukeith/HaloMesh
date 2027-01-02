# Q02 REPORT — expert-stationary weight staging for the v8 grouped MoE

Lane q02, own work only. Sources: `reference-v8/kernels` and `cycle/{b03,q01,x04}`, read-only.
One job, `taskset -c 12`, `ulimit -v 716800`, `ulimit -f 16384`, peak RSS 104 MiB, 4.2 s.
[Local workflow details omitted.]

## 1. Outcome

The best existing repeated-read strategy (B03's ESRS, "expert-stationary row staging") is now a
real, isolated, buildable patch on `reference-v8/kernels`: one staged expert weight panel serves
**two** consecutive tiles of the same expert instead of one. On the 4096-row grouped chunk the
logical weight traffic of one dispatch falls **4085.51 MiB -> 2661.33 MiB (1.536x)** per rank per
layer. Every row's output is bit-identical to the shipped nest in the CPU differential. **No speed
is claimed**: this is a logical fetch/byte count, not a measurement.

Pure S8 decode is untouched and no gain is claimed there: in a mixed step the decode cohort takes
the dedup path (`forward.cpp:1577-1600`), which already stages each distinct expert once. The
measured dedup region (m=8) is identical before and after, 274.23 MiB.

## 2. The precise missing operation

`grouped_schedule` cuts each expert's job run into tiles of `hm::expert_rows(m, experts)` rows and
`grouped_project` gives one CTA one tile, so `grouped_tile` re-fetches the whole expert panel for
every tile of the same expert. Nothing in the shipped code lets one staged panel serve a second
tile, and the tile list carries no link saying which following tiles share its expert. The patch
adds exactly that: a `head` field on `hm::ExpertTile`, `hm::chain_head`/`hm::chain_length`, a
chain walk in `grouped_project`, and a tile loop inside `grouped_tile` that keeps the fetched panel
in registers across the chain.

## 3. The patch

`artifacts/q02_expert_stationary.patch`, 114 added / 44 removed content lines in 20 hunks over two
files (346 lines with headers and context), applies with `patch -p1` to a pristine
`reference-v8/kernels` and reproduces the patched tree byte for byte.

* `hip/grouped.hpp`: `ExpertTile` gains `head`; adds `chain_head` and `chain_length`, both
  `HM_GROUPED` so a CPU test can bind to them.
* `hip/linear.hip`: `grouped_chain = 2`; `grouped_schedule<Chain>` stamps `head`;
  `grouped_tile<..., Chain = 1>` takes a `total` argument, builds the chain, and moves
  `fetch_panel`/`fetch_plane` to the **last** tile of the chain so the registers still hold this
  K step's panel for every earlier tile; `grouped_project` starts a CTA only on a chain head;
  the shared launch grid becomes `ceil(tiles/Chain)`.
* No new runtime flag, no env knob, no change to `expert_rows`, `grouped_min`, tile shape, panel
  layout, routing, or the queued compact path (`Chain = 1` there).
* `Chain = 1` is byte-for-byte the shipped loop, so the rollback is the original code.

## 4. Dispatched regions and affected shapes (measured)

Dispatch model ported from `forward.cpp:1500-1631`, `runtime_internal.hpp:1919-1950`,
`grouped.hpp:107-124`. Uniform routing, 384 experts, top-6, one mixed step (prefill + 8 decode).

| prefill rows | path | m | tile rows | tiles | heads (chain 2) | routed panels | shared panels | MiB/rank/layer |
|---|---|---|---|---|---|---|---|---|
| 4096 | grouped | 4096 | 64 | 563 | 385 | 563 -> 385 | 64 -> 32 | 4085.51 -> 2661.33 |
| 2048 | grouped | 2048 | 64 | 385 | 384 | 385 -> 384 | 32 -> 16 | 2661.33 -> 2475.18 |
| 1024 | grouped | 1024 | 16 | 561 | 385 | 561 -> 385 | 16 -> 8 | 3533.03 -> 2391.06 |
| 128 | grouped | 128 | 16 | 342 | 342 | 342 -> 342 | 2 -> 1 | 2066.51 -> 2055.25 |
| 8 decode | dedup | 8 | 64 | — | — | 44 -> 44 | 1 -> 1 | 274.23 -> 274.23 |

The 1024-row row is a *dispatch transition*: `6*1024 == 16*384` selects Rows=16, so the average
expert holds exactly 16 jobs and about half of them need a second tile; `m=1025` flips to Rows=32
and only one expert still needs a second tile (385 tiles, 384 heads). Both sides of that boundary,
and of the 2047/2048/2049 boundary, are covered by the structure tests. Two details the table
hides: the region row uses the region routing draw (561 tiles) while the real-geometry section
uses another draw (556 tiles) and reaches the same 385 heads; and the dedup cohort's distinct
expert count is draw-dependent (44 or 45 of 48, 274.23 or 280.21 MiB) and unchanged by the patch
either way.

## 5. Exactness

* Per (row, column) the accumulator still receives one `fmaf` per K32 block in ascending block
  order, with the same `rintf` K32 boundary and the same activation/weight scale order. Only *when
  the panel is fetched from global memory* moves; staging and math per tile are untouched.
* Routing, `expert_order`, the jobs permutation, `mid`/`out` addresses and the shared-expert
  reduction are untouched. Non-uniform tails keep their own `tile.rows`.
* CPU differential, shipped nest vs chained nest, bitwise on every output element:
  **all bit-equal**, at m = 65, 128, 1025, 2049 and the 4096-row chunk, uniform/zipf and a shaped
  routing that forces every tail shape (Rows+1, 2*Rows, 2*Rows+1, 3*Rows, 1, Rows, Rows-1).

## 6. Counterexamples and costs

* **Registers.** The only state the patch adds is `result[Chain][projections][columns]`:
  +32 VGPRs for routed/shared w13 Rows=64, +16 for every other instantiation. This is the primary
  risk and it is **unverified** — no HIP build was allowed, so no VGPR count exists. The pre-deploy
  ISA audit must confirm it before anything ships.
* **LDS is unchanged** (0 bytes). The rejected alternative, staging two activation tiles at once,
  would add `depth * ActTile` = 17536 B to routed Rows=64 and move it from 3 resident groups to 2
  on a 128 KiB WGP (derived from the shipped struct layouts and the "128 KiB WGP LDS" comment, not
  measured). That is why the patch re-stages activations behind barriers instead.
* **Barriers.** A chain of L tiles costs `2*(L-1)` extra barriers over L separate CTAs: one at the
  first K step of each extra tile and one before its epilogue (needed because `peaks` is reused).
  At the real geometry a 2-tile chain is 160 vs 158 barriers (+1.3%); the test prints it as
  `w13 barriers over 2 tiles: separate=158 chained=160 (+1.3%)  w2: separate=22 chained=24`.
* **Occupancy.** The routed padded launch grid does not shrink: it stays
  `dim3(cols, tile_limit(m, experts))` — 12 x 762 = 9144 CTAs for the w13 instantiation at m=4096 and
  12 x 744 = 8928 at m=1024 (`grouped.hpp:133-138`; w2 uses cols = 80 at Rows=64). Non-head CTAs now
  retire right after reading `count` and their tile's `head`, so working CTAs fall from
  `cols x tiles` to `cols x heads` (12 x 563 -> 12 x 385 at m=4096), still far above 20 WGPs. Only
  the shared expert's grid really halves, `ceil(tiles/Chain)` (64 -> 32 y-blocks at m=4096).
* **Ties and padding.** Routing ties are untouched (the patch never reads logits). The padded panel
  layout is untouched; the compact/queued path keeps `Chain = 1`. `sizeof(ExpertTile)` grows 12 -> 16,
  so the grouped scratch grows by 4 B x `tile_capacity` (4608 B at m=4096); `hm_moe_grouped_scratch_bytes`
  and the workspace allocator both use `sizeof`, so they follow automatically.
* **Load imbalance.** A paired CTA does two tiles while an unpaired one does one. B03's block-skew
  measure applies; it is not measurable here.

## 7. Mutation tests

Four mutants of the patched `grouped.hpp`, each recompiled against the source-bound test:

| mutant | result |
|---|---|
| `chain_length` ignores the expert id | killed — 171269 failing checks, "chain crosses an expert" |
| `chain_length` ignores the tile count | killed — 1 failing check, "chain runs past the tile count" |
| `chain_head` makes every tile a head | killed — 40609 failing checks, "tile claimed by a foreign chain head" |
| `chain_length` ignores the bound | killed — 129287 failing checks, then crashes out of bounds |

A fifth control mutates the *emulator*: fetching the next panel on the first tile of the chain
instead of the last. The differential catches it in every shape that has a chained w13 tile
(`m=1025`, `m=2049`, the 4096-row uniform chunk and the 4096-row zipf chunk: outputs DIFFER plus
"a chained tile staged a panel from another K step", 8 failing checks) and stays bit-equal in the
other 16 rows, where every chain has length 1 or the projection has a single K step group.

## 8. Buildability

`clang++ -std=c++20 -fsyntax-only` over the patched `linear.hip` with a CPU shim: **0 errors**
(the same check passes on the unpatched source and fails with 9 errors on a deliberately broken
patch, so it discriminates). Two mechanical transformations are applied to the source first:
`<<<...>>>` launch configuration is deleted and `asm(...);` statements are deleted. This is a
syntax/type check, **not** a device compile: no ISA, no VGPR count, no occupancy.

## 9. What is not verified, and the first failure

* No device compile, no ISA audit, no hardware run. The traffic numbers are logical fetch/byte
  counts from the shipped tile rule; they are not DRAM traffic and not speed.
* A1: the repeated fetch may already be served by L2. The grouped path loads weights with the
  ordinary cached `load<uint4>` (`linear.hip:440-453`), not `bench::Load::nt`, so the saving could
  be smaller than the count suggests.
* A2: the grouped phase may be closer to compute-bound than weight-bound at m=4096 (~1.6e2 FLOP per
  fetched byte). No phase fraction was assumed anywhere.
* First failure to expect on hardware: VGPR growth pushing an instantiation past an occupancy step,
  which would make a chained shape slower than the original.

## 10. Falsifiable conditions for 3x or greater

This mechanism cannot reach 3x. Even with an unbounded chain, the grouped MoE must read each
distinct expert at least once: 384 routed + 1 shared panel = 2306.26 MiB against 4085.51 MiB today,
a hard ceiling of **1.772x** on that phase's logical weight traffic. `Chain = 2` captures 80.0% of
that reduction. A 3x end-to-end claim would need the grouped MoE weight phase to be more than
three quarters of a step *and* purely weight-bound; both are unmeasured.

## 11. Why this is incremental

It removes one fetch per paired tile and nothing else. It does not change the tile shape, the
number of tiles, the launch count, the barrier count per K step, or the bytes of activations and
intermediates. The gain is bounded by tiles/heads and only exists where an expert's job run
exceeds one tile, which is a narrow band of m.

## 12. Cost of failure

If the ISA audit shows an occupancy step, `grouped_chain` goes back to 1 and the tree is the
shipped code. If the differential had failed, the patch would have been rejected outright: no
partial result is useful here, because a wrong accumulation order is silent.

[Local workflow details omitted.]

The mechanism is layout-agnostic: any grouped MoE that tiles rows per expert and re-reads the
expert panel per tile has the same repeat. The smallest next implementation is to raise the chain
only for the **shared** expert, whose tiles are consecutive by construction and whose repeat is
`ceil(m/64)` at every grouped size; it needs no `head` field and its accumulator cost is the same
+32 VGPRs. Beyond that, a device-side choice of `Chain` from the actual job counts would need a
device-side launch, which the current host-side grid cannot express without a sync.

## 14. Repro

```
cd work/q02
python3 tests/gen_syntax.py src/patched/linear.hip artifacts/linear_syntax.cpp
taskset -c 12 clang++ -std=c++20 -fsyntax-only -x c++ -I tests/shim -I src/patched \
  -DHM_TARGET_ARCH='"gfx1151"' -DHM_TARGET_WGPS=20 -DHM_TIER1_EAGER_FUSIONS=0 artifacts/linear_syntax.cpp
taskset -c 12 clang++ -std=c++20 -O2 -Wall -Wextra -ffp-contract=off -I src/patched \
  tests/q02_test.cpp -o artifacts/q02_test && ./artifacts/q02_test
sh tests/mutate.sh
```

Artifacts (relative to `work/q02`): `artifacts/q02_expert_stationary.patch`,
`artifacts/test.log`, `artifacts/rerun.log`, `artifacts/build.log`, `artifacts/syntax.log`,
`artifacts/control.log`, `src/patched/{grouped.hpp,linear.hip}`,
`tests/q02_test.cpp`, `tests/mutate.sh`, `tests/gen_syntax.py`, `tests/shim/`.

Checksums (sha256): patch `058f2f49...5388c24`, patched grouped.hpp `b7a102e6...d2e1e49a`,
patched linear.hip `d453b727...5c43bf45`, test source `2445b27b...c576985b`, test binary
`34c6c635...9cc4ead6`. A second run of that binary (`artifacts/rerun.log`) is byte-identical to
`artifacts/test.log`, so the differential is deterministic.

## 15. Dependencies for the coordinator

Nothing is merged, approved or deployed. Independent paired review under `review policy`
remains mandatory and I did not spawn any reviewer. The one thing that must happen before this can
go further is a dev-machine HIP build plus ISA audit; I could not do it under this task's limits.
