# D201 PLAN: shared immutable W2 read plans vs per-row scan

## Scope and assigned inputs
- Assignment: Core 1, work/d201, E neuron team.
- Decision: whether exact reuse of an immutable mask-derived read plan across
  matching live masks pays at one whole-expert W2 record: N=1536, K=7168,
  G=224 (MXFP4, K=G*32), M=1,2,4,8 independent activation rows sharing the
  expert. D193 owns descriptor-list construction; this study only tests plan
  sharing benefit.
- Read-only inputs (Q=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1):
  Q/e224/w2.hip, Q/e224/d168_mapper.hpp, Q/e224/a139_rec_mask.patch,
  Q/e224/w1v3_union_mask.patch, Q/e224/manifest.sha256, Q/e224/inputs.sha256,
  Q/brief.md, Q/wave-b.md, Q/events.md, ../neurons/brief.md,
  ../neurons/params.json, and common cycle briefs. No real weights or payloads.
[Local workflow details omitted.]
  commits, one writer, assigned core 1 via
  `flock -x .../limits/1 taskset -c 1`, one job, RSS < 450 MiB, scratch < 64 MiB,
  ulimit -c 0 -f 16384, TMPDIR=work/d201. No edits outside work/d201.

## Current path / baseline cost
- w2.hip `hm_nm::stage` gives each wave g mod 8; each lane owns two output
  rows (n=64*tile+2*lane). For every slot, group g, and j=0..31 it loads the
  mask word, extracts bit j, validates act and scale, and conditionally reads
  the HMNL nibble byte `block[ss + j*cs + n/2]` before two `__fmaf_rn`s.
- For N=1536 the record geometry is ss=1536, cs=768, stride=26112,
  body=224*26112=5,849,088 B, record=5,849,216 B.
- Per activation row the kernel repeats the 32-bit mask scan for 768 output
  lane-pairs (24 tiles * 32 lanes): 768*224*32 = 5,505,024 bit decisions and
  5,505,024 act loads. Live weight-byte touches are 768*popcount(mask); weight
  scale bytes are 1536*224=344,064 per row; asc loads are 768*224=172,032 per
  row. No plan is shared today. Multiple rows sharing the expert each repeat
  all of this.
- Plan creation from a 224-word mask vector scans only 224 words/7168 bits
  once; exact equality grouping of 224-word vectors costs hash + exact compare
  (no hash-only acceptance). Per-group 32-bit word grouping is the strongest
  alternative when masks drift in one bit.

## Hypothesis vs rival
- Hypothesis: when rows share an expert and have equal 224-word live masks,
  grouping rows per step and sharing one immutable mask-derived plan saves
  enough repeated decision work / plan metadata to beat both the current
  per-row scan and per-row plan creation at M=2/4/8, without changing FP32
  bits.
- Rival: plan sharing does not pay at M<=8 because lookup/exact compare,
  metadata, invalidation, and plan iteration overhead exceed savings; direct
  per-row scan or per-group word plans win; sparse/dead/all-active/drifted
  masks expose break-even failure.
- Strongest alternatives to test: (a) per-row compact plan without sharing;
  (b) per-32-bit-word exact plan cache (handles one-bit drift and repeated
  words across groups); (c) shared whole-vector plan with grouped weight-byte
  reads across matching rows (distinct activations, asc scales and FP32 sums
  still recomputed per row).

## Exactness / safety contract
- Native weights, HMNL layout, E2M1 decode, E8M0 scale, validation, FP32
  operation order (`__fmaf_rn`, `__fadd_rn`, `__fmul_rn`), wave partials and
  finish combination are unchanged. No tolerance or reassociation.
- Per-row validation (finite act, dead nonzero act, tail mask, asc power-of-two
  nonzero finite, weight scale 255, nonfinite result) is preserved. Plan
  creation uses mask words only; activations, asc scales and sums are always
  recomputed per row even when masks match.
- `preserve_zero` (<25<<23) triggers the exact full per-group scan path for
  that row/group so signed zero/subnormal FMA order matches w2.hip.
- Plans are tagged by expert id/version and generation; generation change
  (new request) and expert/version change invalidate entries. No user data,
  activations, scales, sums, or plan contents are reused across requests.
- Negative controls: (1) equality ignoring one bit groups one-bit-drift rows;
  (2) dropping one live bit; (3) reusing a matching row's live activation or
  scale/sum. Each must produce a changed FP32 result vs exact reference.
- Validation tests include dead nonzero act error, invalid asc/weight scale
  error, preserve_zero tiny-act parity, one-bit drift, and tag invalidation.

## Experiment
- CPU C++20 prototype, include read-only Q/e224/d168_mapper.hpp and Q/e224/
  w2.hip host-replayed without HIP (no HIP headers/build). Use synthetic
  deterministic record via d168_mapper (seed 4121), no real weights.
- Seed 4121 deliberate masks: all-active, dead, repeated, one-bit drift,
  unique; then held-out masks from a separate deterministic stream (never
  tuned on) across densities and repeat/drift/unique/pairs structures.
- M in {1,2,4,8}; count lookup hash/compare words, create words/bit ops/entries,
  metadata bytes, payload touches (nibble/weight-scale/act/asc loads), all
  decision work, plan peak memory and process peak RSS. Time complete matched
  work (lookup+create+invalidation+validation+execution) with warmup and
  interleaved repeats on assigned core 1; no timed work exclusions.
- Break-even: report work/time ratio vs M, match rate, live density, and
  formulas; no GPU/target speed claim (L3 host prototype only). Exact next
  hardware protocol: isolated dev build, bitwise parity vs w2.hip replay on
  synthetic masks, then paired host/GPU component measurement; none run here.

## Disproof and decision rule
- Disproof: on held-out masks at M=2/4/8, exact shared-plan total work/time
  fails to beat per-row scan/per-row plan, or any negative control changes
  FP32 bits, or exceptional input/error parity fails, or invalidation fails.
- Disposition: GO only if exactness/negative controls pass and shared plan
  beats strongest non-sharing/alternative on repeated/drifted held-out masks
  with bounded memory; otherwise NO-GO for plan sharing as a standalone lever
  (report break-even and strongest alternative). No approval authority.
