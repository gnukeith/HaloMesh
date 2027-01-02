# Q03 PLAN - statically indexed chain accumulators (delta against pinned/q02/candidate)

Lane: work/q03 only. CPU core 11, one job, 750 MiB. No HIP, no cross-compile, no
hardware, no network, no further agents. Coordinator alone cross-compiles.

## 1. Current full path and cost

Q02 makes one weight staging serve `Chain` tiles of the same expert
(`grouped_chain = 2`) so a paired expert costs one global panel fetch per K
step instead of one per (tile, K step). The pairing is real for the hot shape:
m=4096 gives `expert_rows = 64`, `Layout == Panel::padded`, so
`grouped_project<First, false, 64u, padded, 2u>` and the shared
`<true, true, 64u, padded, 2u>` both run with Chain=2.

Cost the patch introduced: `ExpertTile chain[Chain]` and
`Acc result[Chain][projections][columns]` are addressed by the runtime loop
variable `c` of `for (unsigned c = 0; c < length; ++c)`. `length` is a
runtime value (1 or 2), so no pass can constant-fold the subscript and the
allocas cannot be promoted to registers. Evidence from cycle/q02:

* base (no chain): 28 grouped_project variants, 0 scratch, 0 spills.
* paired (q02 candidate): 8 of 28 variants with 48-320 B private scratch,
  0 reported VGPR/SGPR spills, and
  `image.3...gfx1151 contains scratch_store_b128` in isa.log. That is what
  failed the linked gfx1151 audit.

Scratch arithmetic confirms the mechanism exactly for the hot routed case
`<true,false,64u,padded,2u>`: `result[2][2][2]` = 8 Acc = 64 dwords plus
`chain[2]` = 8 dwords = 72 dwords = 288 B, which is the reported figure.

## 2. Work to remove

Make every subscript of `result` and `chain` a compile-time constant, by
visiting chain entries through a template index instead of a runtime loop
variable:

* `tile_body` becomes `[&]<unsigned C>(unsigned z)`; `result[c]` ->
  `result[C]`, `chain[c]` -> `chain[C]`.
* `load_activations` takes the tile by const reference, so it stops indexing
  the metadata array at all.
* Both epilogues (the `narrow || split_first` one and the general one) become
  `[&]<unsigned C>()`, so the final stores are statically indexed too.
* A 6-line `chain_visit<At, Chain, Body>` walks the entries with
  `if constexpr` recursion and a runtime `if (At < length)` guard, so the
  guard keeps the exact original control flow while the index is a language
  level constant.

Nothing else changes: no new includes, no change to `grouped.hpp`, no change
to `grouped_chain`, `grouped_schedule`, `grouped_project` or the launch
site.

## 3. Assumptions

1. The AMDGPU backend promotes an alloca whose every GEP index is a constant.
   This is ordinary SROA; base proves it for the `q`/`j`/`b` indices that
   are already unrolled.
2. Inlining a templated device lambda at two constant indices yields two
   independent constant-index accesses. The file already relies on this for
   `phase.template operator()<0>()` / `<1>()`.
3. Capturing a `__shared__` array by reference in a `[&]` device lambda is
   accepted by hipcc. The candidate already does this for `a` and `weights`
   inside `stage_activations` / `stage_plane`.
4. `length` is CTA-uniform, so `if (At < length)` is a uniform branch and
   every barrier stays collectively reached.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity: scratch traffic is one store plus one load per accumulator per K
step per tile, i.e. per group of 8 dwords. For `<true,false,64u,padded,2u>`
that is 288 B of scratch touched per lane per K step, on top of the LDS and
global traffic. Removing it is a pure win only if the promoted state fits in
registers.

Counterargument, and it is the main risk: promoting `result` and `chain`
into VGPRs raises the architected VGPR count of exactly the 8 variants that
currently hide them in scratch. Adding the scratch dwords to the reported
counts gives roughly 147+72=219 for the hot routed variant and 153+80=233 for
the hot shared one, both under 256. `<true,false,16u,padded,2u,U2>` is
already at 247 with 48 B scratch, so ~259 and therefore a real
`vgpr_spill_count` is possible. At 256 threads a 129..256 VGPR kernel already
sits at one group per SIMD32, so up to 256 there is no occupancy cost; above
256 the audit fails in a worse way. I cannot measure this here.

## 5. Minimal disproof

A CPU emulation of the patched nest against the q02 chained nest and the
original nest, bitwise, plus a mutation that must fail. If the patch changed
arithmetic, barrier order, or fetch placement, the emulation would differ. If
the source still addressed `result`/`chain` at runtime, the source control
would fail. Either alone refutes the patch.

## 6. Exactness

No arithmetic, rounding, ordering or reduction order changes. Every `fmaf`,
`__builtin_rintf`, `round_e4m3`, `bf16`, `activation_scale`,
`maximum<16>`, `finish_hidden`, `reject` and `store` call stays textually
identical and in the same order. The only edits are the subscript token
(`c` -> `C`), the loop structure, and passing the tile by reference.

## 7. Independent validation

* Compile and run the unchanged cycle/q02/q02_test.cpp against the patched
  headers; it binds to `grouped.hpp`, which the delta does not touch, so its
  output must be byte-identical to the pre-patch run.
* A new work/q03/q03_test.cpp: differential emulation (original vs q02 chained
  vs q03 static) plus source controls on the patched linear.hip, with two
  negative controls that must fail.
* The paired-review pair under review policy is requested by the
  coordinator alone; I spawn nothing.

## 8. Future isolated hardware protocol (coordinator runs it)

Cross-compile `work/q03/q03.patch` with `patch -p1` into a copy of
pinned/q02/candidate, then run cycle/q02/resources.sh on the built object and
compare against cycle/q02/paired.csv: expect `scratch 0`,
`register_spill 0`, `max scratch bytes 0` over 28 families. Then compare
`vgprs` per symbol against paired.csv and flag any variant above 256. Only
after that is a timed A/B meaningful.

## 9. Retention and fallback experiment

Retention: keep the delta only if the audit shows 0 scratch and 0 spills on all
28 variants and no variant crosses 256 VGPRs. Fallback experiment, only if the
U2 16-row variant spills: make the pairing shape explicit rather than hidden,
e.g. `constexpr unsigned chain = Layout == Panel::padded && Rows >= 32 ?
grouped_chain : 1`, which keeps one fetch per K step for the hot 4096-row
Rows=64 shape and states the reduction in the source. That is a separate,
labelled decision for the coordinator; it is not in this delta.
