# d145 PLAN — reversible 128 B neuron-major MXFP4 W2 + scale reuse

## Decision
Ship one layout: per (expert, TP rank) header 128 B, then G block sections, each
`scale[N]` padded to 128 B + 32 neuron columns `nib[ceil(N/2)]` padded to 128 B
(production N=1536: 1536 + 32*768 = 26112 B/block, exactly native 1536*17 B/block).
Pack transposes only inside a 32-K block; lane g%8 / g%32 and dot p%4 stay fixed.
Read path per block g: one pass loads+validates all `scale[g][N]`, reuses it for every
live neuron in that block; each live neuron reads 6x128 B rows-column nibbles; dead
nibbles decode to 0 at original positions. `plan` = G u32 masks (+64 B) read once.

## Current cost / what removed
Native row-major block read for sparse neuron sets touches 1536 row strips per touched
block: at 128 B line = 1536*128 B per 8-block strip; scale precheck = N*G B. New read =
G*N scale bytes (validation+reuse fused) + A*768 B neuron columns aligned to 32/64/128.
Layout body size unchanged; metadata 4G+64 B. Fixed 3-rank expert body 5.849 MB.

## Arithmetic / parity
Native ref: mx_dot_block 16 pairs, 4 chains p%4, ordered sum, ((sum*a.scale)*w.scale);
fast8 lane=g%8, gemv32 lane=g%32 chunk160, strict ascending. Candidate reads layout,
zero-fills dead neurons, executes identical chains including add(+0) flush on dead block.
Controls: 32/64/128 B txn; rank G=75,75,74; K tail + odd N padding; scale 255 dead/live;
scale 0/254; ±0 weights/acts; 4 denorm modes; negative controls compact-lanes and
compact-nibbles must diverge.

## Pack / validation / corruption
Peak pack = native + layout (+128B header); per-expert streaming peak = all native +
one layout expert. Pack traffic = read+write body (2x). Header CRC, dimensions, strides,
zero padding, deep FNV64 option over body. Corruption tests: magic/size/N/G/rank/pad
byte/pad nibble/scale255/deep payload/truncation/append.

## Transaction + charge
Exact line-set model at L=32/64/128 for native vs layout + plan, S=1,2,4,8 independent
token masks and block-clustered, expert-overlap union. Report bytes, lines, ratios, f
conditional (never call simulated counts speed). Mark unmeasured: real neuron mask p,
H locality, cache/L2 reuse, pack time, final TP sum tree, HBM timing.

## HIP
Source-only small candidate: workgroup pulls block scales to LDS once, loops live
neurons, assembles 16B block, same fast8 dot + tree. Not compiled/run here.

## Deliverables
work/d145/{PLAN.md,w2_neuron_layout.cpp,w2_neuron_layout.hip,REPORT.md,run.sh,sha256.txt}
Coordinator E + ME10 handoff in REPORT.
