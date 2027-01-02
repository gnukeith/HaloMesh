# q05 blind review REPORT (d120)

## Verdict

**ACCEPT for q05 contract** (no correctness blocker found). Exact bit parity + full tile
coverage + LDS hazard/barrier accounting pass on 12 shapes (rows 16/32/64, odd/long/tail/zero
experts, partial K panels, column tails, phased Rows64, split_first peaks, shared first/down,
compact Chain=1 control). Host g++/clang++ -Werror smoke compiles. 14/14 code mutants killed.
Nonblocking perf notes below (Chain=2 pays accumulators even with 0 pairs; duplicate LDS
stage on C>0; hardware occupancy/speed unmeasured).

## Inputs verified

- `manifest.sha256` 903d77ad...: `sha256sum -c` 253/253 OK; candidate differs only
  `hip/grouped.hpp` + `hip/linear.hip`; patch 3842ae62... applies cleanly (`apply.log`).
- Source lines reviewed: schedule/head, grouped_project dispatch/grid, stage_chain,
  chain_visit, tile_body (phased/non-phased), load_activations, narrow/else epilogues,
  launch_grouped grids + scratch bytes (ExpertTile 12->16 B), U2/shared slice path.

## Test binding to production lines

- `extract.py` slices exact candidate text: `hm_moe_grouped_scratch_bytes`, `Tile/CompactTile/
  WeightLoad/fetch_weight/stage_weight`, `grouped_schedule`, `grouped_dot/columns2`, `chain_visit`,
  `grouped_tile`, `grouped_project` -> `prod.inc`; only transform: asm barrier no-op + write hooks.
- `shim.hpp`: real CTA 128/256 threads via pthreads + global barrier (fences count), production
  `formats.hpp/grouped.hpp/selection.hpp`; LDS shadow per strip cell flags unbarriered
  cross-thread read/write (keyed by address, epoch per barrier/block); deterministic fetch loads,
  decode, WMMA stub, max<16>; exact store counts/mid/scale write counts; prefetch count hook.
- `test.cpp`: realistic valid CSR (skew hot spans, uniform, v9 tails), `Chain=1` base vs `Chain=2`
  (same schedule template), all four projections (First routed/shared, down routed/shared) with
  production grid formulas; checks:
  - descriptors id/begin/rows/head vs independent tiling; head count = tiles - pairs; capacity;
  - every `s.mid`/`mid_scale`/down output written exactly once (catches skip/dup/cross-expert);
  - barriers = ref + pairs*cols*(1 + split_first 1); fetch strictly drops iff pairs>0;
  - hazards==0; `y` + scratch (out 6mk + mid 7mh + mid_scale 7m(h/32)) bytes exact equal;
  - compact_bk128 Chain=1 bit-equal to padded ref and counts;
  - invalid CSR -> HM_INVALID_ARGUMENT count=0 both chains; invalid scale code 255 -> HM_NONFINITE
    both chains, no hazard; scratch end pointer == scratch_bytes exact.
- Golden hash optional in test (`HM_GOLDEN_OUT`/`HM_GOLDEN`) catches ref+chain shared mutations.

Command (CPU4, ulimit -f 16384, ulimit -v 819200; 26.8 s, 63 MB RSS):
```
python3 extract.py <candidate> prod.inc
g++ -std=c++20 -O1 -ffp-contract=off -pthread -Wno-unknown-pragmas \
  -I<cand>/hip -I<cand>/include -I. test.cpp -o test_cand
ulimit -f 16384; ulimit -v 819200; taskset -c 4 ./test_cand
taskset -c 4 python3 -B mutants.py     # 77 s, compiles 14 source mutants
```
Host compile: `g++/clang++ -std=c++20 -Wall -Wextra -Werror host_smoke.cpp` both print
`host_smoke ok tiles=5 heads=4 sizeof=16`.

## Results (`run_cand.log`)

12/12 PASS bit-equal, hazards=0, exact write/barrier/fetch delta. Examples:
```
m15-E6 rows16 tiles6 heads6 pairs0 fetch 27648->27648
m33-E13 rows16 tiles18 heads14 pairs4 fetch 69120->55296 f1 barriers216->240 d1 108->116
m65-E48 rows16 tiles53 heads46 pairs7 fetch114912->96768 (hidden96/k224 tails)
m81-E16 tails rows32 tiles22 heads15 pairs7 fetch89856->58752
m128-E48 uniform rows16 tiles48 pairs0 (routed fetch equal; only shared 2->1)
m257-E25 rows64 tiles36 heads29 pairs7 fetch158976->120960 (phased)
m513-E48 rows64 tiles65 heads53 pairs12 fetch286848->217728
```
Barrier E2E note: raw barrier count rises on pairs (f1 +12/+24 etc +1 K/entry +1 split_first peak)
but saves one weight fetch panel per pair per z/col; on chain K step C=1 also re-stages identical
W panel from regs to LDS (instruction cost, no global read).

## Mutant discrimination (`mutants.log`, 14/14 killed)

| mutant | killed by |
|---|---|
| head_per_tile / head_always_first | head count mismatch |
| cross_expert_chain / chain_stop_early | mid duplicate / missing write |
| prefetch_early | y parity @0 |
| no_chain_barrier | LDS shadow hazard 58264 |
| no_peak_barrier | barrier delta 228 vs want240 |
| acc_index0 / epilogue_chain0 | y parity / mid duplicate |
| shared_src_drop / jobs_remap_drop | golden y hash |
| shared_grid_off | f2 mid duplicate (m257) |
| head_filter_inv | f1 mid missing |
| shared_stage_same | f2 mid duplicate (m65-E48) |

## Nonblocking findings / maintainability

1. `Chain=2` always instantiated on padded, even when `m<=Rows` guarantees every expert has 1
   tile (e.g. E6 rows32 m17..31; E6 rows64 m32..64) -> +32/+16 acc VGPR + code, 0 fetch saved.
   Cheap gate: host dispatch `rows` known; if `p.m <= rows` use `chain=1` (or branch runtime
   `chain` template). For m=2048/E384 pairs≈0 (spread 32/64), only shared 32->16; choose via A/B.
2. C=1 calls `stage_plane` re-writing identical weights into LDS after a barrier; could skip
   stage_plane for non-phased C>0 (weights already retired? need keep phase path). Saves LDS
   store/issue, no global fetch; not needed for correctness.
3. `head` stamped for Shared tiles (`head=index`) unused; harmless/comment okay. line 1611 ternary
   long (~120 chars) matches surrounding style.
4. Real benefit: 35% logical weight bytes on skewed/cold 4096 prefill (author q05 host.log),
   ~32% routed panels m4096/E384; ~0 routed at m2048 uniform, ~0.5% m128; hot m65 rows16 53->46
   heads; tails m81 22->15. Conditional 3x: only if padded grouped weight fetch stalls dominate
   and VGPR occupancy holds; q05 notes VGPR 144-202 zero spills, LDS unchanged 34-51 KiB/WG but
   no device timing/occupancy measured here. Fallback `grouped_chain=1` yields base path.
5. Scope: U2 uses same `expert<false>(p,id)`/stage path (audited, not run); compact ignores head,
   Chain=1 bit-equal verified; decode dedup/quant untouched; host model L3 only.

## Artifacts (work/d120)

`PLAN.md`, `REPORT.md`, `extract.py`, `shim.hpp`, `test.cpp`, `prod.inc`, `mutants.py`,
`host_smoke.cpp`, `run_cand.log`, `mutants.log`, `SHA256SUMS`, `mutants/<name>/`.
Checksums: see `SHA256SUMS` (test.cpp 3b23c7ef..., shim e767b065..., prod da7b6c43...,
run_cand f55cef7c..., mutants 6ab5f8ad...). No merge/deploy/finalization.
