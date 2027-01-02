# PLAN — Neuron ME13: intra-kernel sparse/dense choice on a native whole-expert W2 record

[Local workflow details omitted.]
(`flock -x <cycle>/limits/6 taskset -c 6`), one writer, one job. Work directory:
`work/me13/` in the assigned worktree only. No network, hardware, services, delegation,
checkout source edits, commits, HIP/Cargo builds, or upstream-code execution.

## 1. Question owned

ME12 owns the FFN and D182 owns launch validation. **This assignment owns only the
intra-kernel choice**: can a *single uniform, device-resident* branch choose sparse vs dense
*per whole-expert record*, with (a) no host trip, (b) no reordered result?

## 2. Inputs (assigned only) and what each one is allowed to prove

| Input | Use | Not allowed for |
|---|---|---|
| `Q/e224/{w2,dense,d5,reference}.hip`, `panels.log` | Pinned whole-expert HMNL v1 source, arithmetic order, and strict cross-build resource evidence (VGPR/SGPR/LDS/wave/denorm) | No hipcc here; `panels.log` is read as data, never re-derived |
| `Q/e224/d169_hip.hpp` | Existing W1→W2 wiring: stream-ordered, no host sync between W1 and W2 | Not a timing source |
| `Q/e224/d175_layout.hpp` | Layout/mapper context | — |
| `Q/d149/{PLAN,REPORT}.md`, `w2_break_even.py` | Prior host *prelaunch* rule; its falsification of universal thresholds; its gated-byte formula | Its fitted constants are **not** transferred (different question, different geometry) |
| `../neurons/runs/relu2_w2_v{2,3,4}_bench.txt` | Aggregate device measurements, used **only for sensitivity and oscillation** | **No cutoff may be fitted to them** (see §4) |
| `../neurons/params.json`, `src/relu2_w2_v4/*_spec.hpp` | Native shape (N=1536, K=7168, G=224) and the research-kernel layout/contract | — |

Excluded: `neurons/prior/`, other agents' `work/` folders, real payloads, weights, logs.

## 3. Current path and cost, from the pinned source

Whole-expert native routed W2 record, HMNL v1, one contiguous record per slot:

- `ss = ceil(N/128)*128`, `cs = ceil(N/256)*128`, `stride = ss + 32*cs`,
  record = `128 + G*stride`.
- N=1536, K=7168, G=224: `ss=1536`, `cs=768`, `stride=26112`,
  record = **5,849,216 B** (payload 5,849,088 = nibbles 5,505,024 + scales 344,064).
- `w2.hip` (A139 masked): tile 64 rows, 2 rows/lane, 8-bit nibble loads,
  `grid.x=ceil(N/64)=24`, wave w owns `g mod 8`, `mask=masks[slot*G+g]` is
  **wave-uniform by construction** (same `a` for all 32 lanes).
- `dense.hip`: tile **128** rows, 4 rows/lane, 16-bit loads,
  `grid.x=ceil(N/128)=12`, **no mask argument at all**.
- `d5.hip`: already carries a per-group `dense_threshold` branch, but on the D5-MX
  1088-byte tile layout, **not** the native HMNL representation.

## 4. Why the supplied bench aggregates cannot set a cutoff

Three independent incompatibilities, each checkable from the aggregates alone:

1. **Geometry.** All three files are `N=1536 K=2400 G=75` — one third of the *disqualified*
   K-shard scheme 75/75/74, not the native whole-expert `G=224`.
2. **Arithmetic.** The `relu2_w2_v4` contract is per-neuron ascending-`g` FMA chains plus a
   16/8/4/2/1 tree. HMNL v1 is 4 chains `q=(j/2)%4`, `(p0+p1)+(p2+p3)`,
   `(v*asc)*ws`, 8 wave partials, `(v0+v2)+(v1+v3)`. Different association ⇒ different bits.
3. **Traffic accounting.** `gated_bytes` follows `A*(N/2)+Ag*N+64+A` per slot, where the
   trailing `+A` is one byte per active `(g,j)` (v4 `safe_min_exp_field`). The native
   HMNL word mask is `G*4` B **fixed**. At `s=0` the bench charges 2400 B/slot and HMNL
   would charge 300 B (8× smaller); at `s=1` the bench charges 64 B/slot and HMNL must still
   charge 896 B (14× larger). The two exposure models are not a common denominator.

Also `dense_traffic_bytes` is absent in v2, equals `dense_bytes` at M=1 and `10/9 ×` it at
M=4 in v3, and in v4 the M=4 delta is **not divisible by U** (245,760/36). Three mutually
inconsistent conventions. Therefore: **sensitivity sweep only, no fit.**

## 5. Hypothesis and rival

- **H (ME13).** A record-uniform, device-resident branch is *mechanically* available: both arms
  read the same native record and share the identical FP32 expression tree, so the choice needs
  no host trip and cannot reorder the result; a block-wide popcount pre-pass over `G` mask
  words decides it on device. Its price is a pre-pass, one extra barrier, and the larger of the
  two arms' register footprints.
- **R (rival).** It buys nothing that the already-shipped *per-group, wave-uniform* branch does
  not buy, because (i) `mask` is already wave-uniform in `w2.hip`, so divergence cost is
  already zero; (ii) `dense.hip`'s advantage is a **launch-time geometry** (128-row tiles,
  4 rows/lane, 16-bit loads, half the blocks) that no intra-kernel branch can select;
  (iii) the dense arm may not drop the mask load, because `dense.hip`'s activity check is
  strictly weaker than `w2.hip`'s and fusing them as-is would silently weaken a check.

## 6. Work to remove, and the exact unknown

Remove: the claim that record granularity is the right decision granularity. Quantify, for the
native record, (a) the irreducible read floor, (b) the pre-pass cost, (c) the register price,
(d) the largest prize any intra-kernel dense arm could win.

Unknown and left unknown: every device time. This is L1 math + L3 host only.

## 7. Minimal disproof (pre-registered)

**Threshold oscillation.** If the break-even live fraction implied by the three supplied bench
versions moves by more than its own grid resolution *and* reverses sign between arms of the same
version, then no fixed record-level cutoff exists and the record-uniform branch has no stable
operating point. Predicted to hold. Secondary disproof: a `dense` arm that keeps the mask
validation is dominated by `sparse` in exposed bytes at every live fraction < 1, so the branch's
prize collapses to the measured skip-machinery overhead at `s=0`.

## 8. Exactness obligations to be executed on host

Bit-parity of `sparse` vs `dense` vs `uniform` on the native representation, over mask
families **full / half / empty / one-per-group / clustered / strided / single-neuron-class /
per-record skew** and value families including `±0`, subnormals, `|x| < 2^-102`,
`±1e-30`, `±1e30`, negative `asc`, scale bytes `{0,1,252,253,254,255}`.

Pre-registered negative controls that must **fail** parity or must **lose** an error flag:

- NC1 naive skip without `preserve_zero`;
- NC2 `dense.hip`-contract arm (no mask) on a nonzero mask-dead lane;
- NC3 skipping scale validation for a fully dead group;
- NC4 skipping a fully dead group's `+0` term entirely;
- NC5 a K-shard (`G=75`) or shared/dense-BF16 record reaching either arm.

## 9. Dispatch / fallback

The branch has **no fallback path**: both arms are exact, so there is nothing to fall back to.
What must exist is a *refusal*: a record that is not a native routed MXFP4 whole-expert record
(shared/dense BF16, K-sharded `G≠224`, bad `K_live`) returns an explicit code and never
enters either arm. No silent sparse→dense switch anywhere.

## 10. Outputs

`PLAN.md`, `hmnl_uniform_host.cpp` (host test), `me13_uniform.hip` (source-only, never
compiled), `bench_oscillation.py` (sensitivity over the three aggregates), `run.sh`,
`results/`, `checksums.sha256`, `REPORT.md`.

## 11. Independent validation / retention / next protocol

- Validation: the parity battery and the five negative controls are self-contained; the byte
  accounting is recomputed from the pinned `stage()` indexing, not copied.
- Retention: nothing is retained. Both arms are bit-identical to the shipped A139 kernel, so the
  default stays the shipped kernel.
- Next isolated hardware protocol (for ME12/D182, not run here): build `me13_uniform.hip` with
  the strict flags recorded in `Q/e224/panels.sh`, read its `.vgpr_count` / LDS against the
  36 / 108 / 49 already on record, then AB/BA cold-flush the three arms at native `G=224`.
- One smallest next implementation: add a **pack-time** per-record `all_scales_normal` flag to
  HMNL v1 so a fully dead group may skip its scale read without weakening a check. That is the
  only lever found here that lowers the read floor.
