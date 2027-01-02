# Q02 PLAN — expert-stationary weight staging for the v8 grouped MoE

[Local workflow details omitted.]
Inputs: `reference-v8/kernels` (read-only), `cycle/{b03,q01,x04}` (read-only).
One job, CPU 12, 700 MiB RAM, `ulimit -f 16384`, no HIP build, no network, no hardware.

## 1. Current full path and where the repeat lives

Mixed prefill/decode step, per layer, per rank (`forward.cpp:1500-1631`):

1. `prompt_partition` (`runtime_internal.hpp:1919-1936`) returns `ordered` when a prefill
   slot coexists with another run; `prompt_tile_end` (`:1938-1950`) then emits one tile per
   prefill slot (cut on the absolute 4096 grid) and one tile per run of decode rows.
2. Each tile calls `do_ffn` with its own `ProjectionSlice`.
   * `slice.original >= grouped_min` (65) -> `hm_moe_grouped_prefill[_u2]`
     (`forward.cpp:1530-1566`), chunked at `kMoeGroupedMaxRows` = 4096.
   * otherwise -> `hm_moe_decode_dedup[_u2]` in chunks of `kDedupChunkRows` = 64
     (`forward.cpp:1577-1600`), or the m=1 persistent kernel.
3. So a mixed step *does not* put prefill and decode rows in one grouped dispatch: the decode
   cohort goes to the dedup path, which already stages each distinct expert once
   ("Even an expert selected by all 64 rows is read once", `linear.hip:2181`). **No gain is
   available there and none is claimed.**
4. The grouped dispatch is therefore pure prefill rows, and it is the only place with a repeat:
   * `grouped_schedule` (`linear.hip:1457-1502`) cuts each expert's job run into tiles of
     `hm::expert_rows(m, experts)` rows (`grouped.hpp:107-110`, 16/32/64).
   * `grouped_project` (`linear.hip:1838-1860`) gives one CTA one tile (`blockIdx.y`),
     padded layout, no queue.
   * `grouped_tile` (`linear.hip:1580-1836`) walks the K blocks and, **per tile**, calls
     `fetch_plane` -> global weight loads -> `stage_plane` -> LDS panel.
   * An expert with `count > Rows` jobs is therefore read `ceil(count/Rows)` times, and the
     shared expert is read `ceil(m/Rows)` times (`Rows` = 64 always, `linear.hip:1900`).

## 2. Work to remove

One global weight fetch per (tile, z-step) that is identical for every tile of the same expert.
The missing operation is precise: **nothing in the shipped code lets one staged weight panel
serve a second tile of the same expert, and the tile list carries no link that says which
following tiles share its expert.**

## 3. Change under test (small, isolated, buildable)

* `grouped.hpp`: `ExpertTile` gains a `head` field (index of the chain start that serves it);
  add `hm::chain_head` and `hm::chain_length`. Both are `HM_GROUPED`, so they are
  CPU-compilable and can be bound by a test.
* `linear.hip`: `grouped_schedule` stamps `head`; `grouped_project` starts a CTA only on a
  chain head; `grouped_tile` gains a `Chain` template parameter (default 1 = today's
  behaviour) and moves `fetch_panel` out of the tile loop, so one fetch per z-step serves every
  chained tile. Launch grid for the shared expert becomes `ceil(tiles/Chain)`.
* No new runtime flag, no env knob, no change to `expert_rows`, `grouped_min`, tile shape,
  panel layout or any existing default. The queued compact path keeps `Chain = 1`.

## 4. Assumptions

A1 The repeated fetch is real traffic, not an L2 hit. The grouped path loads weights with the
   ordinary cached `load<uint4>` (`linear.hip:440-453`), not `bench::Load::nt`, so a CTA that
   re-reads the same panel later *may* be served by L2. Unmeasured; the accounting below is
   logical fetch traffic and is labelled as such.
A2 Weight fetch, not compute, is a material part of a grouped tile's time. Falsifiable only on
   hardware.
A3 The compiler can absorb `(Chain-1) * projections * columns * 8` extra accumulator VGPRs
   without dropping occupancy. Unverified here (no HIP build); this is the primary risk.

## 5. Conditional end-to-end opportunity, and the counterargument

If A1-A3 hold, a 4096-row chunk's logical weight traffic falls by roughly the ratio
`staged panels(Chain=1) / staged panels(Chain=2)` (measured in `REPORT.md`). The end-to-end
opportunity is that ratio applied to the *weight-bound fraction* of the grouped MoE phase, times
the MoE share of a layer, times the share of steps that carry a >=65-row prefill tile. The
counterargument is that the same phase is close to compute-bound at m=4096 (about 1.6e2
FLOP per fetched byte), so a traffic-only win may convert to little wall clock. No phase
fraction is assumed anywhere in this work; no speed is claimed.

## 6. Minimal disproof

The change is wrong if any row's accumulation order over the K blocks moves, or if a tile is
served twice or skipped. A CPU emulation of the *restructured* loop nest must reproduce the
*original* nest bit for bit on every row, at every tile/dispatch transition and on non-uniform
tails. If it cannot, the patch is rejected. A second disproof: if `chain_length` ever crosses an
expert id, the patch is rejected.

## 7. Exactness

Per (row, column) the accumulator still receives one `fmaf` per z-step in ascending z, with the
same K32 `rintf` boundary and the same activation/weight scale order. Only *when the panel is
fetched from global memory* moves; staging and compute order per tile is untouched. Routing,
`expert_order`, jobs permutation, `mid`/`out` addresses and the shared-expert reduction are
untouched. Non-uniform tails keep their own `tile.rows`.

## 8. Independent validation

CPU, source-bound: the tests `#include` the patched `grouped.hpp`/`selection.hpp` and drive
the real `expert_tile`/`expert_rows`/`tile_limit`/`tile_capacity`/`valid_span`/`chain_head`/
`chain_length`. Differential: original nest vs chained nest, bitwise. Mutation: four mutants of
the patched header must each be caught. Traffic: logical staged panels for the shapes the
dispatcher can actually produce.

## 9. Future isolated hardware protocol (not run here)

Build the patched `linear.hip` on the dev machine for the configured arch, run the ISA audit
(VGPR/LDS/scratch, occupancy), then a paired A/B on a 4096-row and a 2048-row grouped dispatch
with counters, comparing `Chain=1` against `Chain=2` on identical routes. Gate: no regression
on any shape, bitwise-equal `mid`/`out`.

## 10. Retention and fallback

Retention: keep `Chain=2` only if the ISA audit shows no occupancy loss and the A/B shows a
win. Fallback: set the constant back to 1 — that is byte-for-byte the shipped loop, so the
rollback is the original code, not a new path.
