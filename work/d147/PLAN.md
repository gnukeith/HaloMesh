# d147: Exact W2 live list inside activation, CPU replay plan

## Scope and fixed constraints
- Assigned core 5; one writer; all writes under `work/d147` only. No checkout edits, services, network, hardware, or delegation.
- Assigned inputs identified by the supplied `manifest.sha256`: root text/source files, `src/`, and the one named v3 bench log. Prior and other run logs excluded.
- Supplied pin label: `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`. It is not a local git object in this worktree; source identity is checked against `manifest.sha256` (42 assigned entries verified).
- CPU-only executable under `work/d147`, single thread, bounded synthetic data, strict IEEE FP flags, no upstream code executed.

## Decision under test
Can the activation operation itself produce an exact, ordered W2 live list for native Mistral 5 Flash routed MXFP4 experts, so W2 can skip provably inactive inputs without changing exact outputs?

Separate the two native paths:
- Routed MXFP4: E2M1 nibbles + UE8M0 per-32 scales, BF16 activation semantics, block-32 W2 scale blocks, dynamic MXFP8 activation quant in the published Flash path (kernel internals not supplied).
- Shared/dense BF16: BF16 W1/W2, BF16 activation output; no block-32 scale grouping and no supplied sparse W2 kernel.
Research kernels (v3/v4) use F32 activation outputs and permuted MXFP4 layouts; they are not published implementation.

## v3 failure reconstruction (first executable check)
From the supplied v3 bench log and source:
- All 10 parity points report zero mid/active/force/mask/v2v3/unfused diffs and special error bits `0x0e` (scale NaN | nonfinite input | nonfinite compute).
- `parity=FAIL` is a harness classification error: `point_ok = parity_ok && speed_ok`, and `all_parity_ok` is cleared on speed failure; 5/8 timing points fail `v3_med < v2_med` (one M=4 near tie; all M=1 points slower).
- Therefore the run shows a speed-gate failure and zero observed output parity mismatch, not a real parity failure. It still does not prove native W2 parity: v3 compares research kernels against a shared spec oracle, not native BF16 activation/MXFP8/MXFP4 W2.

## Current full path and cost model
- Activation epilogue (research v3): writes `mid`, emits one active mask and force mask per (entry, 32-neuron group). No compact per-neuron list.
- Separate builder (v4 bridge style): extra kernel launch; one CTA per route entry; rereads `mid` for safe-exponent/nonfinite escalation and reads masks; writes masks/counts/glists/order.
- W2 gated consumer (v4): per neuron residue j, walks ascending live-group list; exact chain over live groups, fixed 32-neuron tree reduction; force and safe-exponent escalation protect nonfinite and signed-zero/subnormal behavior. Native W2 does not supply this kernel.
- Physical read granularity: native unpermuted MXFP4 lets a block-32 group be skipped only if all 32 neurons are dead; v4 lossless permuted layout enables per-(g,j) nibble skip but scales remain shared per group/row.

## Prototype work
1. Independent CPU reference for activation classes:
   - Dense/shared BF16: F32 tanh/relu/square then BF16 cast (native `_clamped_relu2_kernel` semantics).
   - Routed BF16: F32 tanh, BF16-round clamped, BF16 relu/square (native helper semantics).
   - Research F32: strict F32 activation (comparison only).
   - Also inject exact activation bit patterns directly so list parity does not depend on unverified device tanh rounding.
2. Canonical W2 live-list reference: masks[g] over 32 residues, counts[j], ascending glists[j][0..count), balanced pair order, force bits, safe-exponent escalation, active-prefix semantics.
3. Exact candidate producers compared bit-for-bit:
   - Separate builder reading mid/masks (baseline).
   - Activation-emitted group masks + unsafe mask; W2-side ascending mask scan (no builder).
   - Activation-emitted masks + tiny separate mask-only compactor (no mid reread).
   - Entry-owned CTA fused masks + in-shared-memory transpose/compaction (single pass, barrier, no global atomics).
   - Atomic append negative control (out-of-order list) and atomic per-neuron bitmask variant.
   - Fixed-stride vs prefix-packed glist accounting.
4. Negative controls / minimal disproof:
   - Drop static force bit with nonfinite W2 weight and zero activation -> NaN lost.
   - Drop safe-exponent escalation -> signed-zero/subnormal result flips bits.
   - Out-of-order atomic append -> FMA order changes.
   - Poisoned glist tail beyond count -> active-prefix consumer unchanged; whole-tail comparison fails.
   - Mutate excluded activation to nonzero -> inactive-validation invariant and consumer parity fail.
   - Native dense BF16 vs routed BF16 vs research F32 activation boundary differences.
5. Accounting:
   - Passes/bytes over activation, masks, lists, and W2 weights; launch/barrier/atomic counts; LDS/static metadata bytes and scratch; full-rank geometry byte model; per-neuron vs per-block sparsity.
   - Performance formula: total factor `1/(1-f+f/s+h)`. Derive exact ≥3x conditions; no model-speed claim.

## Acceptance
- Executable exits nonzero if any exact parity, active-prefix, invariant, special-value, or negative-control check fails.
- All claimed numbers printed by the executable to `work/d147/results.log`; checksums recorded after final write.
- Deliver `REPORT.md` with evidence levels (L1/L2/L3), unknowns, competing explanations, failure costs, and handoff to coordinator E/ME10.

## Fallback / retention
- If single-pass fused compaction requires unacceptable occupancy/barrier cost or cannot be verified without hardware, retain exact masks + mask-only builder or dense W2 fallback. Never drop force, safe-exponent, scale/padding validation, or signed-zero checks.
