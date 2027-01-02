# d151 — physical W2 transaction audit (D10)

## Decision
For each existing W2 kernel (MXFP4 v1/v2/v3/v4, BF16 v1 dense/sparse/bf12, BF16 v2
dense/gated/split-K, BM64 U2 stock/cut) does the code physically avoid address
traffic proportional to exact-zero inputs, and where do payload / issued cache-line
requests / cold unique lines / metadata / occupancy diverge? L2 CPU lane audit;
DRAM stays explicitly unmeasured.

## Path and costs (from lane code)
- v1 dense: SwizzlePanel16 272 B/(tile16,g), 1 row/wave, lane word 16 B/row + broadcast scale;
  gated: neuron-major nibbles (16 B/wave-neuron-g) + scale 32 B, uniform list, dense replay on zero leaf.
- v2: K-major nib 64 B + scale 128 B per (leaf j,g,tile); 32 leaves -> scale line x32; leaf replay; 2-token chunks; C=3/4 2 passes.
- v3: tile64 g-major nib 512 B/wave (16 neurons x2 halves) + 64 B scale/wave, 2 chunks duplicate scale;
  divergent lane lists -> nib/scale/x/glists scatter; no replay, static safe-exp force.
- v4: tile128, 64 B nib + 128 B scale per neuron-g; scale line x32, 4 LUT loads/apply, pair-snake order,
  terminal uniform list/count; C=2 shares decode; N%128 required (rank2 K=2368 is K not N; N=1536 ok).
- BF16 v2 fixed dense: col-major 512 B/wave-k, T tokens share load, S=16 split-K partials + reduce;
  gated list compact 4 B/live, 2 lower_bounds/split, -0/NaN per-lane split replay.
- BM64 U2: 64x64 tile, 4B? 16 B/thread (64 cols x 4 blocks contiguous per col), LDS 4384/4352B/stage,
  stock depth4 35072B (3 CTA/WGP) vs cut depth3 26112B (5 CTA/WGP), barriers 2c-1=11/15, WMMA + rnd.

## Assumptions / bounds
- 128 B line, 32 B sector, base aligned 256 B, separate buffer domains; per-instruction ideal coalescing.
- Synthetic positive weights, normal E8M0=127, activation sparsity s iid/correlated, force/safe =1.
- Cold unique lines = address footprint, NOT DRAM. No L1/L2 capacity, MSHR, conflict, write-alloc model.
- Occupancy/spills: static from source (LDS, waves, declared); VGPR/spill unknown except bm64 stock=130.

## Test
`tx_audit --table/--counterex/--selftest`: lane address enumeration per actual wave/block mapping,
issued/payload/cold ledger by category (WD/WS/META/ACT/OUT/LUT/build), exact-zero cells,
replay lines, tails, S=1/2/4/8 overlap, scale reuse. Negative controls: misaligned stride,
zero-weight replay v1/v2 vs v3/v4, unsafe escalation force, v4 scale-line x32 vs v3 x2,
metadata v3 divergent vs v4 uniform, C=3 double pass, v2 tail N=2304+64, bm64 row tail.
Counterexample: +0 leaf with nonzero x: v1/v2 replay dense (issued ~Gx), v3/v4 active only.
Future counters: TCC/TCP L2 requests vs misses, 32 B DRAM sectors, L1 hit/hit-rate by buffer,
wave occupancy + LDS bank conflicts + replay branch count + s_waitcnt stalls + VGPR spills.

## Handoff
Variant choice: v4 for C=1/2 fast all-normal dense/gated (fewest wave requests, balanced gated,
no replay); v3 for C=3/4/tail-safe/unsafe-prone/divergent lists; v1/v2 scale-cheap? no v2 scale x32;
BF16 v2 for shared/dense T>=2; BM64-cut for routed prefill tiles (LDS 5 CTA/WGP).
Consumer coordinator D/E: wire explicit counters + pick kernel per C/mask-normal/unsafe flags.
