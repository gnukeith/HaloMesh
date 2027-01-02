# d145 REPORT — native reversible 128 B neuron-major MXFP4 W2 + fused scale reuse

Lane `work/d145`, CPU core 3, one job, 333 checks PASS, 0 fail (4.3 s, no hardware,
no upstream code executed). **Verdict: keep this layout; it is byte-neutral and
lossless, wins the read transaction model whenever neurons are neuron-sparse at any
line size 32/64/128, and its win is largest at the native 128 B line (up to 11.1x
read traffic at 1 neuron/block, 6.7x at 10% iid, 3.95x at 10% live blocks, 2.93x at
25% live blocks). Dense is 1.000x. Scale validation is fused into the one scale pass
per block, so reuse across live neurons is real and dead blocks still reject 0xFF.**

## Artifacts / reproduce
```
work/d145/PLAN.md
work/d145/w2_neuron_layout.cpp   (CPU pack/inverse/parity/validation/tx/peak)
work/d145/w2_neuron_layout.hip   (source-only gfx1151 fast8 candidate, NOT compiled)
work/d145/run.sh                 (g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math; flock core3; ulimit)
work/d145/run.log                (full 333-check output + tables)
work/d145/sha256.txt
```
`./run.sh` -> `RESULT: PASS checks=333 failures=0`. Inputs read only: `neurons/brief.md`,
`compare-v1/brief.md`, `neurons/{official-mxfp4_routed_experts,vllm-ocp_mx_routed_dequant,
params}.txt/json`, `prior/{REPORT.md,a11.md,a45.txt,w2_skip_model.cpp}`. Source-only pin
used as named: compact/V-gate context a11/a45, production dims N=1536, K=7168, ranks G=75/75/74.

## Layout (byte-neutral, reversible)
Per expert-rank buffer: `header[128]` + G blocks. Each block:
`scale[N]` padded to 128 B + 32 columns `nib[ceil(N/2)]` each padded to 128 B.
Prod N=1536: `1536 + 32*768 = 26112 B/block = 1536*17 B` exactly native body; header +128 B
per expert-rank (`layout 5,849,472 B/3 ranks vs native 5,849,088 B`, +384 B).
Pack: for block g, scale row-major native `scale[r*G+g]` -> `scale_g[r]`; neuron j's
nibble at row r -> byte `r>>1`, low if r even/high if r odd (`col[j][r>>1]`).
Inverse reverses exactly; all 32 j columns including K-tail are transposed, odd-N high
nibble zero-masked, stride pad zeros preserved/validated. K-tail native garbage roundtrips:
cases N=37 G=5 K=150, N=1 K=7, N=64 G=3; prod N=1536 G=75 and G=74.
Header: magic HMNL, v1, hdr128, align128, rank, N,G,K_live (K_live in last block),
strides/body_size, FNV64 body, CRC32 first120 B.

Arithmetic: exact prior contract. `dot_block`: 16 pairs, 4 chains `p%4`, two `fma_m`
per pair in pair order, `(p0+p1)+(p2+p3)`, `((sum*a.scale)*w.scale)`; fast8 lane `g%8`,
gemv32 lane `g%32`, strict ascending; denorm modes m0..m3; dead blocks execute
`add_m(chain,+0)` flush. New reader outer block g: validate all N scales, load each once,
reuse for live j; assemble 16 B at ORIGINAL j (dead nibble=0) so no order change.
323 parity cells: (prod r0 G75, prod r2 G74, odd-tail, small) x 6 masks x 4 modes x 3
trees = 288, + 3 rank partials, + 12 scale0/254/±0, + others: every output bit equal to
full native AND native skip AND layout. Rank partials match r0/r1/r2; combine order is
engine-owned (both sequential/tree would be exact because each rank matches; marked
unknown which deployed TP uses). `scale_reuse_and_col_bytes`: scale bytes = G*1536,
col bytes = A*768, scale_block_loads=G exactly.

Order-changing rejections (1152 outputs, N=96 G=24): compact blocks ascending into
lanes 0..H-1: strict 0 mismatches (sequential), gemv32 192, fast8 192. Compact live
nibbles into first A slots: strict 204, gemv32 192, fast8 192. **Fixed-position fill
is mandatory.** Scale-per-neuron copy would read 32x scale; rejected. Skipping 0xFF
check on dead blocks rejected: test `scale255_dead_block_rejected` layout + native.

## Peak pack / recurring charge
| item | bytes |
|---|---:|
| expert 3 ranks body native -> layout | 5,849,088 -> 5,849,472 (+384 hdr) |
| 1 layer (512 exp x3 ranks) native/layout | 2,994,733,056 / 2,994,929,664 |
| 36 MoE layers routed native/layout | 107,810,390,016 / 107,817,467,904 |
| **peak** whole-layer double buffer | 5,989,662,720 (5.578 GiB) |
| **peak** 36-layer double buffer | 215,627,857,920 (200.819 GiB) |
| **peak** stream native layer + one layout expert | 2,996,691,584 |
| **peak** stream native 36 layers + one layout expert | 107,812,348,544 |
| pack traffic 1 expert 3 ranks (read+write) | 11,698,560 |
| pack traffic layer / 36 layers | 5,989,662,720 / 215,627,857,920 |
| plan read per expert-rank (4G+64) | 960 B (3 ranks 2,880; layer 1,474,560; 36L 53,084,160) |
| plan build per expert union C tokens | C*896 read + 896 write + per token K*4=28,672 activation scan |
Per token-expert mask build 29,568 B + ~launch/check; per union expert +896 B; pack
needs no scratch beyond header/dst (pack reads native direct). Validation structural
O(G*pad), scale pass G*N=344,064 B/rank-expert already in read; optional deep FNV pass
adds body 1,958,400 B/rank-expert (do once at pack, not hot). Corruptions rejected: magic,
N/stride CRC-rebased, K_live, rank hdr CRC, wrong rank, scale_pad, oddN_hi_pad, col_pad,
truncate, append, reserved, deep payload flip, scale255 dead/live; shallow validation
negative control accepts payload flip and parity changes (deep catches). Failure cost:
one 0xFF anywhere in G*N aborts whole expert batch; no partial output (kernel error flag).

## Transaction model (N=1536 G=224, one rank-expert, L=32/64/128, full scale validate+plan)
`native = scale precheck ceil(NG/L) + distinct line set over (n,g touched)*16B + meta`;
`layout = G*ceil(N/L) [scale validate+reuse] + A*ceil(768/L) + meta`.
| pattern | A | H | N128 B | L128 B | x128 | x64 | x32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 7168 | 224 | 5,850,112 | 5,850,112 | 1.000 | 1.000 | 1.000 |
| 1 neuron/block | 234 | 146 | 5,850,112 | 524,800 | 11.147 | 10.961 | 10.025 |
| iid 10% | 695 | 212 | 5,850,112 | 878,848 | 6.657 | 6.657 | 6.601 |
| iid 50% | 3579 | 224 | 5,850,112 | 3,093,760 | 1.891 | 1.891 | 1.891 |
| blocks live 50% | 3648 | 114 | 5,850,112 | 3,146,752 | 1.859 | 1.797 | 1.437 |
| blocks live 25% | 1888 | 59 | 5,260,288 | 1,795,072 | 2.930 | 2.219 | 1.561 |
| blocks live 10% | 896 | 28 | 4,080,640 | 1,033,216 | 3.949 | 2.618 | 1.618 |
| all dead | 0 | 0 | 345,088 | 345,088 | 1.000 | 1.000 | 1.000 |
Lazy scales (only touched H): 1-neuron 14.445x/14.204/12.991; blocks10% 5.573/3.694/2.284;
all-dead 1,024 B (meta only). 128 B is where layout shines on clustered blocks: native
only saves an 8-block row line when all 8 dead, layout saves every dead neuron column
(and native line crossing row boundaries is counted by exact interval marking for G=75/74).

S=1,2,4,8 union (x128, full precheck; independent live p): p.1 6.470/4.233/2.620/1.668;
p.3 2.930/1.851/1.275/1.055; p.5 1.883/1.308/1.061/1.003. Block-clustered h.1:
3.851/3.063/2.505/1.653; h.25: 2.999/1.904/1.376/1.102; h.5: 1.803/1.308/1.058/1.000.
Conditional whole-step if W2 share f=.5 (prior inventory, not measured current step):
`1/(0.5+0.5/s)`: iid10% 1.739x, blocks25% 1.324x, blocks50% 1.136x, dense 1.0x.
Expert overlap: 8 tokens top10/512 -> U=75, Csum=80 (hist 1:70,2:5); layout union/sep=
0.9721 (1.029x), native 0.9375; overlap helps layout less because scale precheck 344 KB
is per expert and small C.

## Unknowns / limits
Real activation neuron p and block-locality H unknown (no weights); all ratios are L2
byte-model, not hardware speed. No measurement of launch (~grid 48*U), plan build time,
scale precheck cache reuse, coalescing, VGPR/LDS or pack time. Scale 0 table used is
HaloMesh 2^-127 (vLLM ref differs 0->0); parity honors HaloMesh. Final TP sum tree and
whether scales prevalidated once/expert vs every call must be chosen by engine owner
(once per expert call charged; caching validated experts removes 12 lines/block only on
caller side). HIP candidate source only: wave32 4 rows x 8 lanes, lane g%8, col j read
once per live j, scale loaded once per block/row, fa/fma exact, shfl 4,2,1; needs audit
for tail_m/K_live and `e2m1_f` LUT cost; do not deploy without compile+parity on gfx1151.

## Handoff
- **Coordinator E (portability/FP exactness):** layout spec above is the contract;
  128B sections, header CRC/FNV, 32/64/128 script controls. Keep dead-block +0 flush;
  run order-control tests if anyone proposes list-compaction lanes. 0/192/192 block,
  204/192/192 nibble mismatches are the rejection gate.
- **ME10 (runtime/integration):** pack once per expert-rank at load (2x body traffic;
  peak streaming +1.96 MB/rank-expert or double buffer 5.58 GiB/layer); hot read = plan
  960 B + G*1536 scales + 768*A; launch grid(48,U) grid.y experts; plan build 29,568 B
  per token-expert +896 B union; overlap only 1.03x layout at U75 so batch per expert
  not per token. Next measurement: instrument real masks to get p,H at S=1..8 and L2
  transaction counters with scale precheck fused.
