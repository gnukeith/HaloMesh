# D176 plan: routed W2 group split bitwise equality challenge

## Decision

Determine whether a three-rank split of the 7168 -> 1536 routed MXFP4 W2
reduction (75/75/74 E8M0 groups) plus addition of the three rank outputs is
bitwise equal to a canonical single-rank unsplit reduction in finite FP32 and
BF16 arithmetic. If it is not, produce a minimal reachable counterexample,
prove the lower bound on live groups, implement an order-preserving
communication alternative, and report its true payload plus framing wire cost.

## Source facts and current path

- `neurons/params.json`: `expert_hidden_dim=7168`, `expert_latent_dim=1536`,
  `experts_fake_quant=mxfp4`, 512 experts, top-10 routed plus one shared.
- `neurons/official-mxfp4_routed_experts.txt:89-94,304-322`: packed W2 is
  `(E, 1536, 3584)` uint8 with linear E8M0 scale `(E, 1536, 224)`; one scale
  per 32 unpacked K elements; CuTe transport changes scale layout and zero-pads
  smaller shards only. Accumulation order is not in the packet.
- `neurons/vllm-ocp_mx_routed_dequant.txt:91-138`: E2M1 decode with code 8 as
  `-0.0`; scale byte 0 is `2^-127`, 1..254 are `2^(s-127)`, 255 is `+inf`.
- `e09/kernels/runtime/src/hm_ml5/hm_ml5_loader.cpp:450-466,1063-1127`:
  routed W2 weight and scale are `OWN_EXPERT_SPLIT` by expert id (3 ranks:
  171/171/170 experts). The loader refuses scale-axis column splits
  (`:861-864`, `:1219-1221`) and requires an expert's weight and scale on one
  rank. Thus the loader does not itself implement a per-expert W2 K-group
  split. Applying its balanced split rule to 224 group units would give
  75/75/74 groups (offset 0, 75, 150), the dimensions already tested by a139.
- `compare-v1/a139`: rank-local W2 kernel and dense/staged oracle; 8 wave
  lanes (groups `g mod 8`), four FMA chains per group, scale multiplies after
  the group tree, final lane tree `((v0+v2)+(v1+v3))`. Output is FP32 in the
  research kernel; native routed output is BF16 before downstream RMSNorm.
- `compare-v1/d142`: source-pinned native oracle. Explicitly marks native
  GEMM accumulation, all-reduce order, and BF16 elementwise internals unknown.

Current split-K cost for one 1536-row expert: full packed weights 5,505,024 B
plus scales 344,064 B = 5,849,088 B. Split 75/75/74 gives 1,958,400 B,
1,958,400 B, 1,932,288 B of native weight+scale bytes. One FP32 output partial
is 6,144 B; one BF16 partial is 3,072 B.

## Work to remove

- Reject the assumption that summing rank partial outputs is equivalent to an
  unsplit reduction. Remove that claim from any coordinator gate.
- Distinguish the loader's expert split from a hypothetical per-expert W2 group
  split; do not claim the loader already supports 75/75/74.
- Distinguish within-rank sparse-vs-dense skip, cross-rank reassociation,
  rank-boundary BF16 rounding, and user-visible logits.

## Assumptions and unknowns

- Canonical unsplit schedule tested two ways: `R_wave` (a139 8-lane tree over
  all 224 groups) and `R_seq` (single accumulator over groups 0..223). Native
  published ordering is unknown and is not asserted to equal either.
- Per-group term arithmetic follows a139: E2M1 decode, FMA chains, four-way
  tree, then `(v * asc) * ws`; mode assumes default RNE and denormals enabled.
- Two rank-combine models are separately tested: FP32 partial addition then
  final BF16 cast, and BF16 round-to-nearest-even at each rank boundary before
  rank addition (the source exposes a BF16 tensor to all-reduce).
- Reachable means valid E2M1 codes, valid E8M0 scale bytes 0..254, positive
  finite power-of-two activation scales, finite activations with inactive
  magnitudes zero, and valid masks/tails. No real weights or payloads.

## Hypothesis, minimal disproof, and counterargument

Hypothesis: rank partitioning alone can change W2 output bits even when each
rank is dense and exact over its own groups. Minimal disproof: an executable
3-live-group FP32-partial witness and a 2-live-group BF16-boundary witness using
real group offsets 0, 76, 82 and valid codes/scales/activations. A lower-bound
argument and exhaustive bounded check cover 0, 1, 2 live terms for FP32 partial
combine; BF16 boundary rounding is shown to break the 2-term lower bound.

Counterargument: a single FP32 bit flip may vanish after BF16 rounding or
downstream RMSNorm/up-projection/residual. The BF16-boundary witness avoids
that objection at W2 output (BF16 0x3F80 vs 0x3F81). User-visible logits still
require native weights and backend parity; no logits claim is made.

## Order-preserving alternatives and wire cost

Implement and test two concrete ordered-chain alternatives:
1. `ordered_seq_chain`: pass the running FP32 accumulator vector in rank order
   so each rank adds its group terms in ascending group order; final rank casts
   once to BF16 and broadcasts to the other ranks. Exact for `R_seq`.
2. `ordered_wave_chain`: pass all eight FP32 lane accumulators at each rank
   boundary in rank order; final rank completes the a139 tree, casts once to
   BF16, and broadcasts. Exact for `R_wave`.

Count exact payload bytes, concrete 24-byte message headers, message count,
per-rank bytes, and compare with naive FP32/BF16 all-to-all, ring all-reduce,
gather-plus-broadcast, and central collection of all 224 group term vectors.
Record the serialization dependency and critical-path hops. The expected
negative result is that preserving a139's 8-lane order needs 8 FP32 lanes per
output on each boundary (104,448 B payload for N=1536 including final broadcast)
and is not cheaper than naive all-reduce; the sequential order chain costs
18,432 B with BF16 final broadcast, cheaper than FP32 all-to-all/ring but equal
to FP32 gather-plus-BF16-broadcast. Report this honestly.

## Verification plan

- Write a self-contained C++20 CPU model and test program under `work/d176`.
  No upstream code executed, no HIP/Rust/Cargo, one job, one thread.
- Compute expected witness values independently from the source arithmetic and
  hardcode bit assertions; verify terms from raw E2M1/E8M0/activation inputs.
- Check exact equality cases, lower-bound pairs, sparse-vs-dense within rank,
  local-vs-offset wave indexing, both canonical references, both partial dtype
  models, and both ordered-chain protocols.
- Include explicit mutations: collapse rank lane state to a single rank partial;
  pre-sum rank partials instead of ordered continuation; swap rank combine
  order; alter witness scale/code; each mutant must fail for the expected reason.
- Include negative controls: all-zero input, one-live-rank input, exact integer
  input where every schedule agrees, and dense replay of sparse mask where
  within-rank equality is expected.
- Compile with both g++ and clang++ using `-O3 -DNDEBUG -ffp-contract=off
  -fno-fast-math -Wall -Wextra -Werror`; run under
  `flock -x .../limits/6 taskset -c 6` with `ulimit -c 0 -f 16384`,
  `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR` set to this directory.
- Emit `results.txt` and actionable `vector.json`, hash artifacts in
  `manifest.sha256`, clear build binaries, and write `REPORT.md` with source
  citations, exact bits, wire table, negative findings, and handoff.

## Future isolated hardware protocol and retention/fallback

No hardware or target work here. After independent review and separate
authorization, run the same witness through the actual rank-local kernel and
native backend, compare FP32 and BF16 bits, then compare full-model user-visible
logits and sampled behavior against an unsplit compatible control with native
weights. Measure true wire and step time. Retain the unsplit reference path
unless an exact-order protocol passes bit parity and measured end-to-end gain;
never silently fall back to lossy or reordered addition.
