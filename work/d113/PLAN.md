# C13 independent review plan (work/d113)

Scope: review pinned base -> candidate C13 (direct layer-20 frame production + dead-chunk block elision + fabric capability bit + tests).
Inputs verified: manifest.sha256 `62aeb5...` and candidate.patch `7d09e4...`; all 255 manifest entries OK (`sha256sum -c`).

## Claims to verify
1. Preflight version/capability bit (bit 4) cannot collide with prior flags/rev; mixed old/new fails on both sides at first barrier before any drafter/vision collective; readiness barrier still ordered identically.
2. `wire_blocks` identical on all 3 ranks (plan-derived yoco; single-run only; `!batch`); chunk cap/offset/len legal for half/full stride; `build_chunk_plan` + `allgather_index_chunk` bounds.
3. Direct frame produce: D2D 2D copies land at `stride_bytes(wire_blocks)`; `stamp_frame_status` + copy == base `pack_frame(status=0)` byte-for-byte; empty slice; nonzero status replaces payload w/ pad via pack_frame.
4. Fences/order: c0 sync after produce before stamp + device_error read; c>0 produce then sync before host validates/stages; prior H2D uploads retired before peer slot rewrite; final upload async ordered; dead-stage uses second peer slot bounded by kBlockStageRows.
5. Dead validation: sliced (426 rows) == full validate over own rows; lengths index cp.row_lo+done+i; violation -> frame status protocol -> peer gstat protocol -> HIP/fatal; D2H/hip fail -> fatal/HIP (no fallback).
6. Liveness: `late_dead` == no overlap of any endpoint compact cone [begin(24,E),E); spans live==predicate for every row/range; later compact cones contained in 24's; layer-map static_asserts; emit/cuts/prefix/total endpoints; cold/prefix/multi-chunk/tiles/dual coordinates.
7. Performance attribution: 2D produce cuts host D2H+repack; sync count 2n-1 -> n; dead wire blocks bytes 2048*4/row -> 0 and chunks (4096:5->1, 8192:9->2); dead adds ceil(own/426) syncs (4096:4); trigger only whole layer20 span dead. No hardware timing claimed.
8. Tests/dead code: helper differential, block validator, sliced, yoco property/adverse, preflight matrix; gaps: no forward.cpp control test, no reserved-bit-positive case, no explicit upload-order test.

## Executable artifacts
- diff/base_dist_tu.cpp: base dist_index.hpp wrapper (renamed namespace).
- diff/c13_diff.cpp: differential fabric (new header vs literal old mode/check from base engine.cpp), dist frame (produce+stamp vs base pack + validate + chunks), dead slice vs full, Yoco late_dead vs spans vs formula across endpoint/prefix/cut/emit/range grid; compiled against candidate and each mutant.
- mutants: build copies from pinned headers with single-behavior sed mutations (F1 mode bit dropped, F2 mode word ignored, F3 first-peer only, D1 wrong stride, D2 empty status dropped, D3 pin check dropped, S1 inclusive bound, S2 candidate cone instead compact, S3 only first endpoint, S4 wrong compact layer algebra) to prove harness detects each.
- evidence: candidate run + mutant failures + pinned test_fabric_preflight compile/run.
Constraints: taskset -c 0, ulimit -f 16384, ulimit -v 819200 (800 MiB), one job, no HIP/Cargo/network.

## Acceptance
Candidate harness exits 0; each mutant exits nonzero (or fails compile static_assert); pinned fabric test passes; record exact hashes/paths/lines; list residual limitations.
