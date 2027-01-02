[Local workflow details omitted.]

## Scope
- Source-only neurons pin: relu2_w2_v4 (spec + hip kernel logic) and w2_bm64_v2b
  (U2 BM64 stock/cut spec + hip logic); W1 v3 only for reachability of mid.
- Own artifact: one C++20 CPU harness, no HIP/Cargo, no edits outside work/d150.
- Core 8: `flock -x .../limits/8 taskset -c 8 COMMAND`; ulimit -c 0 -f 16384,
  PYTHONDONTWRITEBYTECODE=1, TMPDIR=work/d150, RSS target <256 MiB.

## Hypothesis / rival
H: the v4 gated mask handoff is bit-exact including specials iff builder keeps
safe_min escalation + W2 force bits, kernel keeps pair-index write + fixed
8/4/2/1 tree, and all G-tail loops cover [0,G). U2 cut is exact iff XOR stage
swizzle + rint + scale order preserved; stock/cut tails mean blocks not mod 4/3.
Rival: only "ordinary finite positive" inputs matter, so specials/stale/tails
can be dropped. Test kills rival by minimal executable bit diffs on each axis,
while separating reachable model operands (W1 relu2 outputs: never -0, can be
subnormal/NaN, saturated 256; W2 scales 0..255) from synthetic-only (-Inf,
negative finite mid, arbitrary NaN payload).

## Core cases (each has PASS oracle + one minimal deliberate-fault failure)
1 real arithmetic/rounding: g-ascending FMA chain + pair step16 + tree 8/4/2/1
  vs canonical; non-assoc cancellation witness; U2 rint*scale FMA order, scale
  grouping (p*sx)*sw vs p*(sx*sw).
2 invalid scale: E8M0 0/253/254/255 fast/slow/flag; 255 hidden in inactive
  group/zero nibble must still flag kErrScaleNaN; U2 scale255 in tail block.
3 signed zero: +0/-0 inactive predicate; -0 produced by underflow -> next dead
  group flips to +0 in dense; safe escalation keeps gated exact; naive guard fails.
4 nonfinite: NaN/Inf mid, scale255 NaN weight, 253/254 overflow weight, output
  overflow store reject; force bit absent hidden NaN fails; U2 mid/scale/output.
5 subnormal: scale0 subnormal weight exact bits; subnormal input escalates whole
  entry; underflow rounds to -0; RNE ties.
6 inactive groups/tails: builder masks OR over C tokens, force, global unsafe
  spread, no-expert zeroing; G=1..5 mod depth 2/3; N tile boundaries; U2
  blocks 1..5 mod 3/4, row tail 1..63, k tail/start tails, poison sentinels.
7 changed lane order: order permutation invariant when writing a[pair]; writing
  a[slot] (or old dense slot) gives minimal 1-ULP tree mismatch; U2 reversed b
  and wrong cut_scale swizzle fail minimal cases.
8 stale masks: prefill buffers/shared arrays with 0xFF/old larger-G; rebuild
  smaller G, no-expert, second entry; check every overwritten element, counts
  bound glists/order read; stale unsafe bit or stale order duplicate fails.

## Reachability table in REPORT
- Reachable v4 mid from W1v3: +0, positive normal, positive subnormal, 256,
  canonical NaN; no -0, no negative finite, no +/-Inf (inf W1 acc -> tanh=1 ->
  256). Negative finite/Inf/-0 are standalone-contract synthetic only (still in
  kernel contract). -0 signed-zero behavior reachable via weight/underflow with
  positive mid? mark exactly which cases need negative mid.
- W2 scales: native packed uint8 includes 0/253/254/255; scale255 is invalid
  checkpoint data but contract requires reject even if dead; 253/254 legal E8M0
  (finite/inf weights).
- U2 BF16 mid: E4M3 quantized nonnegative, subnormal BF16 synthetic only;
  mid_scale subnormal possible at tiny peaks; native U2 scale0 weights normal
  due integer dot*2^-127 >=2^-118; scale255 data reject.

## Exactness/controls
Reference: spec canonical dense (v4) / stock CTA oracle (U2). Compare raw FP32
bits and error words; BF16 outputs; poison untouched cells. Every deliberate
fault prints minimal case + first diff bits/err and asserts mismatch.

## Untestable here
Greedy/sampled parity: no full checkpoint/logits/RNG; W1v3 mid is unverified
against canonical host on GPU tanh/FP order (1 ULP tanh), router/top-k tie,
W2->RMSNorm output rounding and logits reduction. State gap only.

## Cost / next
CPU ms; one concrete next: add these 8 cases as device parity microcases (G=1,2,3,
5, C=1..4, N=256) with poison reuse; no speed claim. Fallback dense.
