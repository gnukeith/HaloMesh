# q05 blind review PLAN (d120)

Inputs: pinned q05 manifest 903d77ad... patch 3842ae62... (base vs candidate only
hip/grouped.hpp + hip/linear.hip). Aim: chain=2 shares one weight fetch panel across two
same-expert padded tiles, compile-time C indexing, exact original accumulation/rounding.

Full path to check:
- schedule (`grouped_schedule<2>`): CSR span -> tiles with head = chain_head(first,offset,2)
- launch: padded Chain=2 (shared direct blocks; routed head-filter); compact Chain=1
- `grouped_tile`: stage_chain compile-time C[0..len-1]; z loop -> tile_body<C> per K panel:
  load activations(C) -> barrier(z||C) -> stage weights/acts -> barrier -> fetch next panel
  only on C==len-1 -> compute into result[C]; optional extra phase barrier; epilogue per C
  (narrow peak barrier at C>0).
Cost/benefit: weight fetch drops from tiles to heads (up to ~2x for hot pairs), 1 extra
barrier at chain K entry (+1 peak barrier split_first), +projections*cols*8 VGPR acc.

Test artifact: extract exact source lines (schedule, dot/cols2, tile, project, scratch) into
host C++ with 256-thread/CTA barrier-emulated sync_lds, LDS shadow hazard detector, production
grouped.hpp helpers, formats.hpp rounding, deterministic fetch/wmma shim. Compare chained vs
base (schedule<1>, Chain=1) bitwise on y + scratch, exact write counts, exact barrier delta,
fetch drop, error parity. Mutants: head stamp, cross-expert chain, missed tile, early prefetch,
missing C barrier, missing narrow peak barrier, result[C]->[0], shared+6m drop, jobs/6 drop.
Assumptions/limits: host stub does not measure GPU timing/occupancy; no HIP build/device.
Conditional end-to-end 3x: only if grouped padded path weight fetch dominates and VGPR
occupancy unchanged; uniform m~2048 pairs≈0 (no win); m=4096 mean1.5 tiles ~1/3 fetch cut;
skew/hot larger. Counterargument: VGPR 144-202 from q05 notes, LDS unchanged, duplicate LDS
stage per C; hardware A/B needed. Fallback: grouped_chain=1 template isolates compact path.
