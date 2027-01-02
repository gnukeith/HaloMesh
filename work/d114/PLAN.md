# C12 independent review: one row-zero page descriptor

Scope: pinned candidate c12 (`hip/index.hip`, `include/halomesh_kernels.h`,
`runtime/src/forward.cpp`, `tests/test_v16.cpp`), host CPU only, writes only
under `work/d114`.

1. Verify pinned manifest + patch hashes; diff base vs candidate.
2. Trace runtime dispatch and lifetime:
   - every `index_queries_chunk`/`dist` caller, plan slots, kind==1, compact,
     layers 2/8/14/20 vs 24..36, candidates layer 20;
   - page table writers (`seq_lookup`, `restore_prefix`, `ensure_pages`,
     spec rollback line 3269) vs stream ordering, dual lane event handshake,
     ordered slices, graphs.
3. Build independent source-based CPU differential (include pinned host-safe
   `pages.hpp`/`selection.hpp`/`oracle.hpp`):
   - emulate `index_tile_legacy<R>` and `index_tile16_v2` row/64-slice policy,
     key caching, -INF padding, maxima emit, guard rows, selection;
   - exact sparse fixture vs independent per-position oracle; random dense
     fixture shared vs replicated bitwise;
   - negative controls: unreplicated per-row map differs; stale/poisoned row>0
     ignored; live row0 update visible; absent/out-of-range row0 rejects;
     wrong-shared distinguishes two sequences; length>n; ties; NaN scale 255;
     bounds/padding/guard; overlap extent row0 vs row1 at all m/n extremes.
4. Dispatch predicate matrix + copy/launch savings model (400K/512K etc.),
   including remaining compact/decode replication.
5. Report: hashes, line findings, disposition, limitations.
