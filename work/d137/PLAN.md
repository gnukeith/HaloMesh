# d137 review plan — pinned q06 (cumulative q05+q06) grouped staging

Scope: only `review/cycle/pinned/q06` (base stock, candidate q05+q06) + author
`compare-v1/q06` artifacts. Host native only, core 0, exclusive lock `limits/0`.

1. Pin: hash manifest (`31a811ec…`), patch (`ad5f882b…`), verify all 253 entries,
   apply patch to base == candidate, confirm q05cand+q06.patch == pinned candidate.
2. Re-run author counter (`q06_counter.py`) and per-config probe; record crashes,
   false hazards, lambda collision overcount.
3. Independent source-bound simulator (`indep_counter.py`): real grouped_tile
   control flow, bound template/runtime lambdas, chain_visit, full/tail rows,
   reachable Rows/Layout/Shared/u2 shapes, LDS WAR/RAW/WAW + next_w register
   lifetime, per-tile op/byte counts; negative controls mutate retire/publish/
   stage/fetch/jobs. Separate op-order trace parity (`order_proof.py`).
4. Host C++ proof `sched_test.cpp` includes real candidate `grouped.hpp`:
   chain_head/chain_length partition, tail rows, shared/routed, tile_limit/cap,
   GroupedScratch bounds/new 16B ExpertTile, invalid spans; negative controls.
5. Syntax proof: clang++ extracts exact candidate grouped_tile/project/schedule/
   launch region (launches stripped) with shims, all reachable instantiations.
6. Report findings, unverified (HIP ISA/scratch/device exact_bits), disposition.
