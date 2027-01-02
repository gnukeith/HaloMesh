# REPORT — Neuron ME13: intra-kernel sparse/dense choice on a native whole-expert W2 record

[Local workflow details omitted.]
Work directory `work/me13/` in the assigned worktree. Handed back to the coordinator of E.
ME12 owns the FFN and D182 owns launch validation; **this assignment owned only the
intra-kernel choice**. No device, no HIP build, no Cargo, no network, no weights, no
delegation, no checkout source edits, no commits. Evidence level **L1 math + L3 host only**;
nothing here is a speed claim.

Reproduce with `sh work/me13/run.sh` (re-execs itself under
`flock -x <cycle>/limits/6 taskset -c 6`, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/me13/tmp`).
Result: **50/50 host assertions and 19/19 sensitivity assertions pass, 0 failures.**

## 1. Answer

**Yes, mechanically — and it does not matter.**

A single uniform, device-resident branch per whole-expert record is available, needs **no host
trip** and **cannot reorder the result**: both arms read the same native HMNL v1 record through
the same FP32 expression tree, so any threshold, including a wrong one, is bit-safe. That part
is settled and measured.

But the branch has **no stable operating point and no real prize**:

- the granularity it adds is already free — `masks[slot*G+g]` is **wave-uniform by
  construction** in the shipped kernel, so the existing per-group skip already has zero
  intra-wave divergence;
- the thing it would be choosing *towards* — `dense.hip`'s advantage — is a **launch-time
  geometry** that no intra-kernel branch can select;
- the only candidate dense arm that preserves every check is **dominated in exposed bytes at
  every live fraction below 1**;
- and the crossover it would need oscillates across the three supplied bench versions by more
  than half the live range, is non-monotone in 5 of 6 measured arms, and **changes sign**.

## 2. Measured facts, native whole-expert record

Geometry from `../neurons/params.json` (`expert_latent_dim` 1536, `expert_hidden_dim` 7168)
and `Q/e224/w2.hip` indexing. `ss=1536`, `cs=768`, `stride=26112`, record **5,849,216 B**,
payload **5,849,088 B** = nibbles 5,505,024 + scales 344,064. `grid.x = ceil(N/64) = 24`.

| Quantity (per record, 24 blocks) | Value |
|---|---|
| Irreducible read floor at live fraction 0 | masks 896 + act 28,672 + scales 344,064 = **373,632 B** |
| Maximum traffic reduction at live fraction 0 | **93.61 %** |
| Decision pre-pass | 5,376 mask loads (21,504 B logical / 896 B unique), 5,376 popcounts, 6,120 reduction adds, **72 barriers** (2 extra per block) |
| Logical bytes, sparse arm (full / half-live) | 29,245,440 / 26,459,904 |
| Logical bytes, uniform arm (full / half-live) | 29,266,944 / 26,481,408 (**+0.074 %**) |
| Extra LDS per block | +896 B (2,944 B vs 2,048 B) |
| Pinned arm footprints (`Q/e224/panels.log`) | `hm_w2_nm_fast8<224>` 36 VGPR / 2,048 B LDS; `hm_w2_dense<224>` 108 VGPR / 4,096 B LDS; `hm_w2_d5_fast8<224>` 49 VGPR / 2,048 B LDS |

Payload streams (nibbles, scales) are read exactly once per record; the broadcast streams
(act, mask, asc) are read once per block, so their *logical* bytes are ~24× their unique bytes.
Both are reported separately.

## 3. Exactness: the branch cannot reorder the result

Bit-parity of the record-uniform arm against the shipped A139 sparse arm and against a
mask-retaining dense arm, on the native representation:

- 40-combination battery (8 mask families × 5 value families, N=256 K=256 G=8): **0** sparse-vs-dense
  failures, **0** uniform-vs-sparse failures. 539,136 `j` actually skipped, so the control is live.
  8,960 of 10,240 outputs nonzero, 0 non-finite, **0 equal to −0.0**.
- Threshold sweep T ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.01}: **bit-identical at every threshold**,
  including thresholds that pick the "wrong" arm.
- Tail geometry N=130, K_live=255 (last-group `used`=31, padded tile): identical.
- Native scale N=1536 K=7168 G=224, mask families full and half-iid: identical, 1,536/1,536
  outputs nonzero, 0 non-finite.
- Overflow record (153 non-finite outputs): flags **and** bits agree across all three arms.

Consequence worth stating plainly: because both arms are exact, **the decision may be wrong
without any correctness consequence**. Correctness is decoupled from decision quality, so a
sampled, stale or approximate decision is also safe. The only open question is price.

## 4. Why the branch buys nothing

**(a) The granularity is already uniform.** In `w2.hip`, `a = slot*G + g` and `g` depends only on
`wave = t/32`, so `masks[a]` is the same word for all 32 lanes of a wave. The existing skip is a
wave-uniform branch with zero intra-wave divergence. A record-uniform flag makes it *block*-uniform,
which on a SIMT machine buys no divergence reduction. What it does buy is loop-invariant hoisting:
one branch per record instead of 224, and two specialised loops. That is a real but small effect,
and it is the entire mechanism.

**(b) The dense arm's advantage is a launch geometry.** `dense.hip` is tile **128** rows, 4
rows/lane, 16-bit loads, `grid.x = ceil(N/128) = 12` — half the blocks of `w2.hip`'s 24. `gridDim`
is fixed at launch, so "choose dense" inside a `w2.hip` launch can only mean "disable the skip":
same geometry, same 8-bit loads, same 24 blocks, **more** traffic, minus one per-j predicate. To
reach `dense.hip`'s geometry you need a second launch, which is a host dispatch, which needs the
mask on the host — exactly the host trip the idea exists to avoid.

**(c) `dense.hip` is not a drop-in arm; its validation is strictly weaker.** It has no mask
argument, so it cannot check "nonzero activation on a mask-dead lane". Measured on such an input:
`w2.hip` and the mask-retaining dense arm both set `activity` (2); the `dense.hip` contract sets
**0**, and the **output bits differ at row 10**. So fusing the two either weakens a check
(forbidden) or keeps the mask load and the per-j liveness test in the dense arm — which removes
the thing the dense arm was for.

**(d) Inactive scales are not skippable in HMNL v1.** A fully dead group must still read and
validate its E8M0 scale pair and still add its signed-zero term. That is what puts the read floor
at 373,632 B and caps the reduction at **93.61 %**. `relu2_w2_v4` reaches `byte_reduction=100.00`
at `s=1.0` with 64 B/slot only because it carries a **pack-time** `all_scales_normal` +
`force_masks` + `safe_min_exp_field` (8,065 B/expert at G=224) that HMNL v1 does not have.

**(e) Mask/count accounting is not a common denominator.** The bench extra at `s=0` is exactly
**2,464 B/slot = 64 fixed + 2,400**, confirming `gated_bytes = A*(N/2) + Ag*N + 64 + A` with one
byte per K element. The native word mask is `G*4` = **896 B fixed**, because all G words must be
read to validate every group. Native is **2.68× cheaper at full activity and 14× more expensive at
zero activity**.

## 5. Disproof by threshold oscillation — confirmed

Sensitivity only, over `../neurons/runs/relu2_w2_v{2,3,4}_bench.txt`. **No cutoff is fitted to
them**; §6 gives three independent reasons why that would be invalid.

- **The break-even zero fraction moves by more than half the live range.** Linear interpolation on
  the supplied grid: 0.0486 (v2 M=4), 0.1382 (v4 M=4), 0.2198 (v2 M=1), 0.3013 (v3 M=1),
  **0.6301** (v3 M=4), and **no break-even at all** for v4 M=1 (r < 1 at every grid point).
  Grid resolution is 0.05–0.5.
- **5 of 6 arms are non-monotone**: the arm-time ratio gets *worse* as sparsity increases
  (v2 M=1 and M=4 at s 0.90→0.95; v3 M=4 at s 0.00→0.50; v4 M=1 and M=4 at s 0.85→0.90).
  A threshold on live fraction cannot even be self-consistent inside one arm.
- **The prize changes sign.** The entire budget for a record-uniform dense branch is the measured
  skip-machinery overhead at zero sparsity: **−6.00 %** (v4 M=1) to **+24.12 %** (v2 M=1); with
  `build_ms` charged, −4.17 % to **+40.97 %**.
- **Identical byte ratio, up to 6.18× different time ratio.** The byte ratio is bit-identical
  across all three versions at each shape and `s`, yet at M=1 s=0.95 the arm-time ratios are
  0.5026 / 0.2267 / 0.0813. Bytes do not predict time.
- **Three inconsistent traffic conventions.** v2 has no traffic field; v3's M=4 traffic is exactly
  10/9 × bytes while its M=1 is exactly 1.0; v4's M=4 delta (245,760) is **not divisible by U=36**.

## 6. Why a cutoff must not be fitted to those aggregates

1. **Geometry.** All three headers are `N=1536 K=2400 G=75` — one third of the *disqualified*
   K-shard scheme 75/75/74, not the native whole-expert `G=224`.
2. **Arithmetic.** `relu2_w2_v4` is per-neuron ascending-`g` FMA chains plus a 16/8/4/2/1 tree.
   HMNL v1 is 4 chains `q=(j/2)%4`, `(p0+p1)+(p2+p3)`, `(v*asc)*ws`, 8 wave partials,
   `(v0+v2)+(v1+v3)`. Different association, different bits.
3. **Weight decode.** HMNL v1 `code(8)` yields **−0.0**; v4's `kE2M1Bits[8]` canonicalises nibble 8
   to **+0.0**. The two are not even weight-bit-compatible.

## 7. A free lossless lever found (ME12's to take, not mine)

`preserve_zero` is **not load-bearing for the output bits of this tree.**

*Argument.* `sum[i]` starts at `+0` and `fadd(+0, −0) = +0` in RNE, so `sum` can never be `−0`;
every per-wave partial and `z` inherit that, so no ±0 sign can reach `y`. A chain accumulator can
become `−0` (a live tiny input: `|x| = 2^-149`, `w = +0.5` gives an exact `−2^-150`, which RNE
rounds to `−0`), but the `−0` is absorbed at `(p0+p1)` unless all four chains are `−0`, and then
again at `sum`.

*Measured.* A targeted construction that drives **all four** chains of a group to `−0.0` and then
places a dead lane whose weight is `+1.0` (reading it flips `−0 → +0`) produces **no** output
difference with or without the guard, while the guard-less arm skips 896 more `j`. Across the whole
battery **0 of 10,240** outputs and **0 of 1,536** native outputs are `−0.0`. Dropping a fully dead
group's `+0` term likewise changes no bit. Bounded to the pinned tree; no device verification.

## 8. Negative and positive controls

| Control | Expected | Result |
|---|---|---|
| PC1 wrong `finish()` association | must be detected | detected at row 1 — harness discriminates |
| NC1 skip without `preserve_zero` | pre-registered to change bits | **changes no bit** (§7) |
| NC2 `dense.hip` contract on a nonzero mask-dead lane | must lose the flag | flag 0 vs 2, and bits differ at row 10 |
| NC3 skip a fully dead group | must lose the scale error | `scale` 12 → 0, 128 groups skipped |
| NC4 drop a dead group's `+0` term | pre-registered to change bits | **changes no bit** (§7) |
| NC5 K-shard / shared-BF16 / `K_live` off by one | must be refused | refused with distinct codes 2 / 1 / 3 |

NC5 is the dispatch guard: there is **no fallback path** (both arms are exact, so there is nothing
to fall back to), but a record that is not a native routed MXFP4 whole-expert record is refused
explicitly and never enters either arm. No silent sparse→dense switch anywhere.

## 9. Deliverables and hashes

`sh work/me13/run.sh`; artifacts in `work/me13/`, hashes in `checksums.sha256`.

| File | Role |
|---|---|
| `PLAN.md` | pre-implementation plan, pre-registered disproof and controls |
| `hmnl_uniform_host.cpp` | native HMNL v1 record, the three arms, decision pre-pass, counters |
| `me13_test.cpp` | driver: parity battery, controls, native-scale accounting |
| `me13_uniform.hip` | **source-only, never compiled** record-uniform variant |
| `bench_oscillation.py` | sensitivity over the three aggregates, no fitting |
| `run.sh` | locked single-core reproducible run |
| `results/host_test.log`, `results/oscillation.log` | retained evidence |

## 10. Exact next decision

1. **Do not adopt a record-uniform sparse/dense branch on current evidence.** Its whole budget is
   the skip-machinery overhead at zero sparsity, which is −6.0 %…+24.1 % and has no stable sign.
2. If ME12 still wants an intra-kernel choice, the only variant with a real prize is **dense
   geometry (128-row tiles, 4 rows/lane, 16-bit loads) plus a record-uniform skip flag** — launch
   `dense.hip`'s geometry always and use the flag to gate the nibble load. That captures both the
   wide loads and the traffic saving with no host trip and no geometry switch. It needs a new
   launch contract, so it is ME12/D182's to specify.
3. **Cheapest real win:** add a **pack-time** per-record `all_scales_normal` flag to HMNL v1
   (8,065 B/expert at G=224, one full read of the expert at load). It is the only lever found here
   that lowers the 373,632 B read floor, and it is what would make the bench's 100 % reduction
   reachable.
4. **D182:** build `me13_uniform.hip` with the strict flags in `Q/e224/panels.sh` and read
   `.vgpr_count` / LDS against the 36 / 108 / 49 already on record. If the fused kernel lands near
   108 VGPRs the sparse arm loses the occupancy that made it worthwhile and item 2 is dead.
5. **Do not fit any cutoff to `relu2_w2_v{2,3,4}`.** Re-measure at native `G=224` first.

## 11. What was not verified

- **No device time of any kind.** Every number here is arithmetic or a host measurement.
- `me13_uniform.hip` is **uncompiled source**. Its register and LDS footprint is a prediction
  bounded below by the larger arm, not a measurement.
- The host pre-pass cost varied **313.8–627.4 ns/call** across runs on the same core; treat it as
  ~0.3–0.6 µs of host arithmetic, not as a device or engine number.
- The §7 result is a claim about the pinned expression tree only. It was not checked against
  `dense.hip`'s 4-rows-per-lane variant or against any device build.
- `neurons/prior/` and other agents' `work/` folders were not read.