# d151 REPORT — physical W2 address-stream & transaction audit (D10)

Level **L2 CPU lane audit** + source/run-log reconciliation. No hardware, no DRAM claim, no
checkpoint payloads. Inputs pin = `neurons/manifest.sha256` sha256
`d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59` (see `inputs_used.sha256`).
Artifacts: `tx_audit.cpp`, `tx_audit`, `selftest.log` (33 checks, 0 fail), `counterex.log`,
`breakdown.log`, `table.log`, `overlap.log`, `all.log`.

## Decision / map

Native shapes: routed W2 rank0/1 N=1536 K=2400 G=75, rank2 K=2368 G=74; shared BF16 N=5632
K=2432 (rank2 2304); dense BF16 N=5632 K=7552 (rank2 7424).

* **v3 is the dense/request winner** (dense C1 s85: 3.26 MiB issued lines = 1.73× cold 1.88;
  v2 10.55, v4 24.62, v1 42.38). v3 also wins C=3/4 dense (6.53/13.05 MiB issued).
* **Gated C=1: v2/v4 tie on issued lines (~2.03/4.04) and cold ~0.37/0.58; v3 lowest payload
  (.70) but issued lines 4.27 > dense v3 3.26** (32B/64B chunks + lane-divergent meta); v1 worst
  (8.12 issued). On-silicon logs agree: M1 s85 v3 .073 ms vs v2 .132 vs v4 .130 vs v1 .312.
* **Gated C=4: v2 best** (issued 17.17 vs v3 49.16 vs v4 54.80; cold 1.02 vs 1.82/1.45);
  v2 does 2 CT2 passes, v4 4 CT1 passes, v3 4 passes with scattered lists. Logs M4 s85:
  v2 .297 < v3 .311 < v4 .417 < v1 .753 ms.
* **v4 is line-request heavy**: scale line issued 32× per group/tile, 4 LUT gathers per apply
  (+14.06 MiB LUT lines/call dense C1), 64B nibble half-lines; cold stays 1.88. Use only if
  C=2 fast decode sharing and no-replay all-normal matter; otherwise v3/v2 request less.
* **BF16 fixed trunk/shared**: v2 dense replaces v1 dense's 4× per-32-row 64B loads with
  512B/lane-tile 4-line loads (issued 33.4 vs 104.5 MiB C1; cold same 26.5). T=4 dense reuses
  weight lines (WD 26.12 both T1/T4, issued 55.1 vs 4×C1 133.5), gated T=4 union list cuts
  weight lines 26.12→12.10 and cold 27.62→13.60 (2.03×).
* **BM64 cut** trades 27% more weight line requests (1.86 vs 1.46 MiB) + 11→15 barriers for
  3→5 CTA/WGP (LDS 35072→26112 B); keep for prefill when waves/SIMD is the stall, not for line-BW.

## Lane address stream (actual code)

| variant | wave ownership / block | per-instruction addresses | scale reuse | metadata | replay/escalation | tail |
|---|---|---|---|---|---|---|
| v1 dense | row/wave, 4 waves=128 thr | panel(tile16,g)=272B: 1B scale at +r, 16B row word@+16+16r; x 32×4B per g per row | scale 1B broadcast/row-g; panel 3 lines | none | none | N%16 tiles; grid rows |
| v1 gated | 32 rows/wave (4/wave-block), 32 neuron leaves/wave | nib row-pair 16B; scale 32B; x 1×4B; list+count uniform | scale same 32B loaded 32 leaves | count 2B + list byte per leaf; build scattered byte stores | +0 leaf & nonzero x → dense leaf full G (v1: per lane) | N%32; ceil(N/128) blocks, idle waves |
| v2 | tile128, 4 waves=jj; 8 leaves/wave | nib 32×2B=64B; scale 32×4B=128B; x 1×4B/leaf-g; C1/2 1 pass, C3/4 2 passes | scale 128B line ×32 leaves/g (=32× unique) | count+list uniform per leaf | +0 leaf/nonzero x → dense leaf (per lane 4 rows) | N%32; last tile partial lanes 8/32 at N=2336 (payload ¼) |
| v3 | tile64×2, 4 waves=2 tile×2 chunk (16 neuron); lane 32 rows×half | nib 32×16B=512B contiguous 4 lines; scale 2×uint4: 16 lanes duplicate → 64B/g/wave; x 16 floats 64B | 2 chunk waves duplicate 64B; scale 2×unique dense | count 32B; left-divergent list byte stride G; x/gather per lane | no runtime replay; safe_min_exp OR bit → force that neuron in ALL G | N%64 required (2368/64=37 ok); grid ceil gives half-idle last 128-row slot |
| v4 | tile128, 8 waves, 2 pairs/wave; pair+16 chain; C2 shares decode | nib 64B (lane 2B) =1 line half used; scale 128B line per neuron-g; x 1×4B; 4 LUT gathers 64B | scale line 32×/g/tile; LUT line 4×/apply | count/list/order uniform per wave; snake pair order | no replay; fast all-normal flag else slow per-token; unsafe force all G | N%128 required (dim_error, no partial tile); K=2368 G74 handles 3/2 tails |
| BF16 v1 dense/sparse/bf12 | 128 rows/block=4 waves; 1 row/thread | dense/sparse 32×2B=64B/k (half line); x 1×4B/token; bf12 nib 16B + sm 32B + LUT gather + rare csr | none (raw) | list entry 4B uniform/wave; bf12 ptr/csr only code15 | gap scans negative bits only when acc == -0 | N%128 exact |
| BF16 v2 | tile256, 4 waves/CTA, S=16 split-K grid y, N/128 reduce blocks | weight 32×16B=512B contiguous 4 lines/k; x 4B broadcast; partial store 32B/lane | weight once for T tokens; dense/gated same 512B | build compact 4B list; kernel count + 2×16-step lb + 1 entry/active k | per-lane split dense replay if partial -0/NaN (all-lane: +4096 lines in tiny K512 case) | N%256 tiles; 22 tiles→24 wave slots (2 idle, 8.3%); K%16 exact |
| BM64 stock/cut | 64x64 CTA=8 waves; stock depth4, cut depth3 | weight 16B/thread `data[16*(c*blocks+b)]`, code word `codes[i/16]`; act 16B x 64 rows ×4 strips; mid_scale 4B/row | scales 4B word per 16 blocks; LDS stages | row-tail `valid` skips loads; out 2×bf16 stores/d/j | reject code255 atomicCAS; exceptions pages if p.pages | expert tile rows<64 idle compute, loads skipped |

Occupancy/barriers/spills: v1 LDS 0/8 KiB dense/gated, audit VGPR 36/43 SGPR 40/93 zero spills
(bench asm per A11); v2 LDS 8 KiB, ≤64 VGPR target (unknown spills); v3 LDS 8 KiB, <72 target
(unknown); v4 LDS 16 KiB, 8 waves/CTA, 4 CTA/CU =16 waves/SIMD target (unknown VGPR/spill);
BF16 v1/v2 LDS 0, block128 4 waves (unknown VGPR); BM64 stock LDS 35072B→3 CTA/WGP=6 w/SIMD
VGPR130, cut 26112B→5 CTA/WGP=10 w/SIMD if VGPR≤130, barriers 11→15/CTA, XOR swizzle removes
3-way staging conflict (spec static asserts). Kernel barriers: v3 1/pass +1 between passes;
v4 1 after chains +1 per extra token pass; v1/v2 1 wave-block LDS; bf16 v2 0 in proj (reduction
separate kernel); bm64 2*chunks-1.

## Numbers — MXFP4 rank0 per expert, s=.85, C=1 (MiB; 128B lines unless *sector)

| variant | pay WD/WS/LUT | pay tot | issued L | issued S | cold L | cold S | meta L | build L/cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 dense | 1.76/.11/0 | 15.94 | 42.38 | 21.14 | 1.88 | 1.88 | 0 | – |
| v2 dense | 1.76/3.52/0 | 5.39 | 10.55 | 6.16 | 1.88 | 1.88 | 0 | – |
| v3 dense | 1.76/.22/0 | 2.20 | 3.26 | 2.46 | 1.88 | 1.88 | 0 | – |
| v4 dense | 1.76/3.52/3.05 | 8.44 | 24.62 | 9.67 | 1.88 | 1.88 | 14.06 | – |
| v1 gated | .25/.50/0 | .83 | 8.12 | 2.03 | .37 | .37 | 2.17 | .07/.01 |
| v2 gated | .25/.50/0 | .77 | 2.03 | 1.01 | .37 | .37 | .54 | .07/.01 |
| v3 gated | .25/.41/0 | .70 | 4.27 | 1.58 | **.93** | **.37** | .69 | .07/.02 |
| v4 gated | .25/.50/.43 | 1.20 | 4.04 | 1.51 | .58 | .37 | 2.55 | .07/.02 |

Exact zero products vs executed (M cells): s85 dense cells 3.686, zero 3.167; gated exec cells
.519, executed zeros 0 (C1). At C4 s85 union: exec Z 4.912 of 7.152 executed vs 12.506 dense
zeros — **gating union still executes 4.9M zero products for the other tokens / 32-block scale
re-use**. All-zero weights: every active product zero, still v1/v2 issue replay lines (below).

### C=2/4 overlap (same expert union, s=.85, per expert MiB)

| variant | C2 pay / issL / coldL | C4 pay / issL / coldL | C4 exec cells / exZ |
|---|---:|---:|---:|
| v2 dense | 5.50 / 14.07 / 1.90 | 11.01 / 28.15 / 1.93 | – |
| v3 dense | 4.41 / 6.53 / 1.90 | 8.81 / 13.05 / 1.93 | – |
| v4 dense | 8.56 / 28.14 / 1.90 | 33.77 / 98.46 / 1.93 | – |
| v2 gated | 1.57 / 5.02 / .64 | 5.38 / 17.17 / **1.02** | 7.15 / 4.91 |
| v3 gated | 2.63 / 15.39 / 1.45 | 8.57 / 49.16 / 1.82 | 7.15 / 4.91 |
| v4 gated | 2.43 / 9.01 / .99 | 16.45 / 54.80 / 1.45 | 7.15 / 4.91 |

C4 cold saving 1.9× (v2 1.02 vs v3 dense 1.93) but **v2 gated issued 17.2 vs dense 13.1**:
line-request count can rise while cold footprint halves; only DRAM/L2-miss-limited workload
wins from cold; L1/LSU-limited M4 run still showed v2 faster (.297 vs .311 ms) while M1 v3
faster, matching instruction/line balance.

### BF16 fixed trunk/shared, N=5632, S=16, s=.85

| variant | pay WD | issued L | cold L | cold S | meta L | bld L/cold |
|---|---:|---:|---:|---:|---:|---:|
| v1 dense C1 shared K2432 | 26.12 | 104.52 | 26.16 | 26.16 | 0 | – |
| v1 sparse C1 | 3.86 | 23.16 | 3.89 | 3.89 | 7.71 | – |
| v1 bf12 C1 | 2.89* | 38.59 | 2.92 | 2.92 | 15.43 | – |
| v2 dense C1 | 26.12 | 33.37 | 26.50 | 26.50 | 0 | – |
| v2 gated C1 | 3.86 | 7.28 | 4.23 | 4.23 | 1.75 | .03/.01 |
| v2 dense C4 | 26.12 | 55.09 | 27.62 | 27.62 | 0 | – |
| v2 gated C4 | 12.10 | 30.97 | 13.60 | 13.60 | 3.95 | .06/.04 |
| v2 dense K7552 C1 | 81.12 | 102.12 | 81.86 | 81.86 | 0 | – |

*bf12 WD excludes pointer table; csr reads assumed rare (no code15 in fixture). BF16 v2 ACT
scalar broadcast issued lines 6.5 MiB/k-tile (payload .20): pure L1 request inflation; cold ~.04.

### BM64 U2 stock vs cut (512 cols, hidden 768=24 blocks, rows=16 tail)

pay WD+WS .1875+.0075 MiB equal; issued L stock 1.46 vs cut 1.86 MiB (+27%; cut 48B chunks
cross lines + slot3 idle); cold .23 both; barriers 11→15; occupancy 3→5 CTA/WGP.

## Counterexamples / failure evidence (executable `--selftest`, `--counterex`)

1. **Exact +0 leaf replay:** N128 K320 G10 s.5, all nibbles zero. v1/v2 replay full 32 leaves×G:
   issued L .82/.21 MiB vs v3/v4 .10/.18; replay lines .47/.12 MiB; exact zeros 0.0221M = exec.
   v3/v4 unchanged (zero product = still mask-active exact computation). Positive weights replay 0.
2. **Unsafe escalation blasts all groups per neuron:** one subnormal x sets mask bit j → all G
   groups for j (v3/v4). K2400 G75: forcing one neuron adds ~74 groups of 32; in 32-neuron union
   it is small, but for structured (clustered) zeros can eliminate the whole skip. Force bits
   also needed for E8M0=255/254 NaN/Inf columns; masks must OR static force.
3. **Line vs sector fragmentation:** v3 gated s85 cold L .93 vs cold S .37 (2.5×: 32B neuron
   chunks share 128B line across 4 independent-active neurons); v2 gated cold L=.37 because
   the 128B line pairs two 128-row tiles of same (j,g) active mask (fully used); v4 cold L .58
   vs S .37 (line pairs adjacent neuron j, independent active).
4. **Scale reuse:** dense v4/v2 issue 32 scale-line requests per group/tile for 1 cold line
   (3.52 MiB issued vs .11 unique; selftest exact 640=32×20 lines). v3 dense 2 chunk loads ×2
   uint4 (0.88 issued, .22 payload, 4× cold? unique .11); v1 dense 1B broadcast per row-g
   (14.06 issued!).
5. **Metadata divergence:** v3 gated count 16 neurons/wave then list byte stride G (divergent
   addresses; MR .69 issued vs v4 .57? at scale; v3 2.54 vs v4 1.03 lines at C2? breakdown C2
   MR L 2.44 v3 vs1.03 v4, and coldL 1.42 vs .98 because v3 line debris); v4 wave-uniform
   neuron list/count/order coalesces but pays 32× scale + LUT.
6. **v2 tail** N=2336: last 128-row tile has 32 rows → nib 16B/scale 32B (payload ¼), still 1
   line each, 24/32 lanes idle; v1 gated returns row0>=N waves idle; v3 requires N%64; v4
   requires N%128 (dim_error, not silent drop). K=2368 G74 all loops handle tail (v2 pair tail,
   v4 kDepth3/2 while+tail). BF16 v2 tiles 22/24 wave slots (8.3% idle), N stub 128-row partial
   waves skipped per tile>=tiles (lane row<N not needed N%256).
7. **BF16 v2 split replay:** per-lane replay if partial -0/NaN; all-lane replay re-reads dense
   split (tiny K512 S16 N512: +0.62 MiB replay, WD 0.25→0.75) — 3× weight lines. Same
   mechanism in v1 gap (only reads negative bits, rare).
8. **v4 C3/C4:** only C==2 shares decode; C=3/4 runs per-token pass → WD/WS/LUT ×C (C4 WD 3.41,
   LUT 5.92, lines 54.8). v2 C4 only 2 passes. v1 dense and bf16 v2 dense share 1 weight load
   across C tokens (v1 C any, bf16 T≤4).
9. **v1 dense activation stream:** 14.06 MiB ACT lines/agent C1 (x re-read per output row =
   N×), dominates v1 42.38 issued; v2/v3/v4 load x per leaf/neuron-g (0.11/.22/.11). v1 dense
   logs 2.08ms vs v2 .895/v3 .542/v4 1.38 M4; model explains direction.

## Precision / arithmetic order (unchanged by audit)

All FP32 chains strict FMA ascending g; tree step 16,8,4,2,1 (v1/v2 leaf order j tree; v3
j+w16 then shfl8,4,2,1; v4 pair+16 then LDS8,4,2,1). BF16 v2 fixed split-K balanced tree;
v1 ascending k. `-ffp-contract=off -fno-fast-math`, denorm IEEE; E8M0 0 two-mul 2^-64*2^-63,
255 qNaN+err, 253/254 overflow checked. v1/v2 replay lane results are bit-equal dense chain;
v4 fast E2M1 LUT×2^(sc-127) only after all-normal expert flag, else slow w4_weight_bits;
v3 integer weight bits. No variant reorders per-token chain; v4 C2 decodes once but keeps two
independent token accumulators. Signed zero: v4/v3 forced bits cover underflow/NaN; v1/v2
replay covers ±0 leaf; BF16 v2 replay covers -0/NaN partial; v1 gap covers -0 with skipped
negative weight; bf16 v2 +0 skip legal only finite weights (force mask).

## S=1,2,4,8 & expert overlap

Compact route M≤4, bf16 T≤4: S=8 = two windows; repeated expert across windows re-read cold
(no cross-launch persistence except L2 residual):
S=1 U~9.91; S=2 U~19.63; S=4 U~38.51; S=8 two×38.51=77.03 (single M=8 would be 74.13;
fixed shared/dense read 1/1/1/2×). Per MoE layer C4 s85: routed v2 gated cold 38.51×1.02=
39.3 MiB vs dense v3 38.51×1.93=74.3 MiB + shared BF16 27.6 dense (or 13.6 gated C4) →
whole-MoE cold W2 ~66.9 vs102 MiB (1.52×), issued lines v2 (661+31)=692 vs v3 (502+55)=557
(gated issues more requests; win is footprint/L2 miss not request count). Routed v2 gated C1
per token cold .37×~9.91=3.7 MiB + shared C1 26.5 vs dense (v3 18.6+26.5): routed saving 5×,
shared dominates solo decode W2 bytes. These are footprints not time; actual DRAM unknown.

## Unknowns / actual DRAM

No hardware read: L1/L2/MALL hit rates, sector-vs-line fill policy (RDNA 32B sectors/128B line),
MSHR/merge across CTAs, eviction of scales/LUT/x between passes, write-allocate/writeback,
compressed L2, expert concurrency order, VGPR/spills for v2/v3/v4/bf16 (only bm64 stock=130),
bf16 bf12/csr frequency, v3/v4 safe_min_exp distribution (fixture all safe), real activation
sparsity/clustering/force bits, v4 slow-path frequency, route skew. Issued lines assume ideal
per-wave coalescing and scalar output stores as written (compiler may merge v3 p==0 32-float
loop to 16B stores: 64→16 issued lines/tile/token, hidden by weight lines). LUT line counted at
64B payload gather; LUT one 128B cold line hot in L1.

## Future discriminating counters (RDNA/gfx1151 semantics)

Per kernel/case: (1) L1/L2 read requests + misses by buffer tag (weight vs scale vs list vs x
vs LUT) → our issued vs cold columns; expect v4 LUT/scale requests high, L2 sector misses
== coldS×32 if no capacity. (2) DRAM read sectors + writeback (32B burst): compare to coldS;
difference = capacity/replay contamination; (3) L2 hit% per pass (v3 C>1 cached vs C1 NT; v4
C2 shared); (4) LSU instruction count/wave stalls (v2 tiny 2B/4B loads vs v3 16B uint4; our
line counts alone mispredict M1 order); (5) VGPR/SGPR/LDS + spills/scratch from code object
for all compiled variants (bm64 cut must stay ≤130 VGPR); (6) wave occupancy/SIMD + LDS bank
conflict + barrier wait (bm64 cut); (7) branch/predicated active count & replay path counters
(v1/v2 leaf replay, bf16 v2 split replay, v4 slow path); (8) PMC names per ROCm gfx1151:
TCP/TCC L2 request+L2 miss, TCC_EA_RDREQ_32B/64B, EAMC DRAM read/write, SQ_WAVES/SQ_WAVE_CYCLES,
SQC_INST_ISSUE, LDS bank conflict, VGPR spill traffic. Prediction to falsify model: at C1 s85
v3 gated should show ~2.5× more 128B L2 line fills per cold byte than v2 (0.93 vs .37 coldL)
but same 32B sector footprint (.37); v2 should show more LSU/instruction stalls; v4 much more
TCP requests for scale/LUT with L2 hits; v1 dense much more ACT/L1 traffic.

## Handoff (coordinator D/E)

1. Dispatch on `(variant, C, all_normal, N%tile)`:
   * dense MXFP4: v3 always (C2 fast would need v3 C2 weight-share; v3 currently C passes —
     add 2-token accumulator pass like v4 to cut C2/CD4 2×; v3 C2 currently 6.53 vs v2 14.07).
   * gated MXFP4 C1–2: v2 if LSU/instruction count of 64B/128B per-leaf is tolerated;
     v4 if C2 decode-share + no replay; v3 if tails/metadata/divergence or C≥3.
   * gated C3/4: v2 (2 CT2 passes) unless unsafe/all-normal force defeats list.
   * BF16 shared/dense: v2 dense T≤4 (reuse weights), gated union list only if shared/dense
     cold saving accepted; C4 shared gated 2× cold.
   * Routed prefill BM64: cut only when occupancy stalls >+27% line requests.
2. Measurement next: add per-buffer L2 sector miss + LSU inst + replay-path counters to v2/v3/v4
   and run S=1/4 s=85..95; check whether v2 M1 loss vs v3 is LSU stalls (predicted) despite
   fewer lines; check v3 gated 2.5× line over sector fetch on real hardware.
3. Fallback: all kernels keep dense loop; force/all_normal masks already fail closed.

## Reproduce

```
cd work/d151
ulimit -c 0 -f 16384 -v 460800; export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD
g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -o tx_audit tx_audit.cpp
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/9 taskset -c 9 ./tx_audit --selftest
flock -x .../limits/9 taskset -c 9 ./tx_audit --counterex
flock -x .../limits/9 taskset -c 9 ./tx_audit --breakdown
flock -x .../limits/9 taskset -c 9 ./tx_audit --table
flock -x .../limits/9 taskset -c 9 ./tx_audit --overlap
```
Build warnings zero. `--selftest` 33 checks RESULT fails=0; combined all.log 20 KiB; individual logs <12 KiB.
