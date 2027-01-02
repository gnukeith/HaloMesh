# Y09 REPORT — exact live-row tail for ragged independent S8 decode

Lane: y09. Scope: `dspine2_draft_batch` Pillar-3 serial tail only.
Read-only inputs: `reference-v8`, `cycle/{y07,y04,d102,dspine-source}`.
[Local workflow details omitted.]
No commit, no merge, no approval, no deployment.

---

## 1. Outcome

A source-applicable patch exists that removes the tail's work on rows whose planned
draft depth has already ended, and a CPU execution differential shows the patched
tail is bit-identical to the original on every observable it was compared on.

Savings, real geometry, per rank, whole tail, `bs = 8`:

| profile | row-steps kept | down AllReduce B | score AllReduce B | GEMM GFLOP | rounds |
|---|---|---|---|---|---|
| uniform K8 | 56 / 56 (100 %) | 1 720 320 | 229 376 | 0.97 | 21 |
| uniform K3 | 16 / 16 (100 %) | 491 520 | 65 536 | 0.28 | 6 |
| ragged {8,3,2,5,1,4,2,6} | 23 / 56 (41.1 %) | 706 560 | 94 208 | 0.40 | 21 |
| one live {8,1,1,1,1,1,1,1} | 7 / 56 (12.5 %) | 215 040 | 28 672 | 0.12 | 21 |

Host-side id staging also drops from 229 376 B to 94 208 B on the ragged profile.
The score *entries* are unchanged (105 in both arms), confirming the score kernel was
never the waste.

**Round count is unchanged in every profile.** This is a bytes-and-FLOPs result, not a
latency result. Uniform shapes gain nothing.

Evidence level: **L1/L2 at best.** Nothing here is a speed measurement. Only L6/L7
qualify, and this lane has no hardware.

---

## 2. What changed in the source

`y09_tail_live.patch` — 16 hunks, 4 files, against `reference-v8`:

1. `kernels/runtime/src/dspine2_tail_live.hpp` (new, 84 lines). Pure host C++: the
   per-step dense row plan `RowPlan{row, dense, count, mask}`, `full_mask`,
   `target_mask`, `make_plan`, an FNV-1a `plan_digest` over `(bs, target_k)`, and the
   compile-time A/B switch `kLiveRows`. No allocation, no I/O, no synchronisation.
2. `kernels/runtime/src/runtime_internal.hpp`. Adds `Dspine2RowMap { uint32_t row[16]; }`
   and a `Dspine2RowMap rows` parameter on the two tail op declarations.
3. `kernels/runtime/src/runtime_ops.hip`. `k_dspine2_tail_step_act` and
   `k_dspine2_tail_rms_align` take the row map by value. Inputs are read at the
   canonical row `b = rows.row[d]`; outputs are written at the dense index `d`.
   Both launchers forward it; the grid is already the row count, which the caller
   now passes as `m`.
4. `kernels/runtime/src/dspine2.cpp`. Include plus 8 `static_assert`s binding the
   header's mirrored constants to the engine. `plan_digest` added to `StepAgree`
   (76 of the 96 inline bytes including the status word, checked at both agreement
   sites). Per-step plan built
   once before the loop. `m` replaces `bs` for `tail_step_act`, the down-proj GEMM,
   both AllReduces, `rms_align`, the `-inf` fixup and the select loop. The compact
   entry's 4-bit batch field carries the dense index. Dead rows are no longer staged.

Diff stat: `dspine2.cpp` +66/−15, `runtime_ops.hip` +23/−15,
`runtime_internal.hpp` +9/−4, plus the new 84-line header.

Mechanism in one line: **read at the canonical address, write dense.** No staging copy,
no new device allocation, no reactivation cost, and dead-row content is never
overwritten.

---

## 3. Evidence produced and how to reproduce

All commands run from `work/y09`, one core, bounded memory, no network.

```bash
ulimit -f 16384
g++ -O2 -std=c++20 -Wall -Wextra -fno-fast-math -ffp-contract=off \
    y09_tail_diff.cpp -o y09_tail_diff
ulimit -v 786432
taskset -c 1 ./y09_tail_diff        # summary, failures only
taskset -c 1 ./y09_tail_diff -v     # name every check, for review

sh y09_gen_mirror.sh /path/to/reference-v8
g++ -O2 -std=c++20 -Wall -Wextra y09_callsite_check.cpp -o y09_callsite_check
taskset -c 1 ./y09_callsite_check
```

Results on this machine (g++ 16.2.1, one core):

| artifact | result | maxrss | wall |
|---|---|---|---|
| `y09_tail_diff` | **9280 checks, 0 failures** | 4936 kB | 0.02 s |
| `y09_callsite_check` | **65 checks, 0 failures** | 4184 kB | 0.00 s |

Both build with zero warnings under `-Wall -Wextra`.

Patch integrity, re-verified after the final edit:

- `a/` is byte-identical to `reference-v8` for all three modified files.
- forward-apply to a fresh copy of `a/` reproduces `b/` exactly (`PATCH_ROUNDTRIP_OK`).
- reverse-apply to `b/` reproduces `a/` exactly and removes the new header (`REVERSE_OK`).

---

## 4. What the differential actually compares

`y09_tail_diff.cpp` runs the tail twice on identical inputs — the original full-`bs`
shape and the Y09 live-row shape — at a reduced shim geometry (`H=64`, `INTER=96`,
`SHARD=32`, `KCAND=16`, `VOCAB=96`, `BLOCK=8`, `SLOTS=16`, `RANKS=3`), and requires
bit-identical status, depth, every token, every probability, every RNG draw state,
every sparse-Q row, every mask-history entry and a reduced-score digest.

**It includes the shipped `dspine2_tail_live.hpp` itself, not a copy.** An earlier
revision tested a private duplicate of the plan logic; that was a real gap, because a
divergence between the copy and the shipped header would have gone unnoticed. The
differential now binds the header's mirrored constants to the real geometry with the
same eight `static_assert`s the engine uses, and binds the shim's `SLOTS`/`BLOCK` to
the header's array sizes so the shim cannot run out of bounds.

Sections:

- **[A] structural invariants.** Per-row GEMM output is M-invariant and
  position-invariant; a positional GEMM is detected as a violation. Scalar RNE equals
  vector RNE over 200 000 values including sNaN, qNaN, inf and zero. One-round equals
  two-round per element. The rank-ordered 3-way FP32 sum is not reassociative.
- **[B] bit-exact differential.** Six shapes × greedy and sampled: uniform K8,
  uniform K3, ragged, one live, all depth 1, and ragged with `min_cum_prob = 0.30`.
- **[C] negative controls.** N1 mis-mapped entries change the result. N2 positional
  GEMM changes the result. N4 stale/NaN dead-row content changes nothing. N5 vector
  RNE selection is identical. N6 plan-digest divergence returns `E_PROTOCOL`.
  N7 a single peer error propagates to every rank. N8 zero live rows posts no
  collective.
- **[D] near tie and rejection.** Exact tie resolves to the smaller id (7, not 11).
  An injected out-of-range candidate id reaches the rejection fixup in both arms.
- **[E] membership agreement.** The digest is a pure function of `(bs, target_k)`;
  a one-row `target_k` change and a `bs` change both move it. Every step below
  `eff_max_count` has a non-empty plan. Plan rows are ascending in `b`.
- **[F] real-geometry accounting.** The table in section 1, plus AllReduce mode.

### The one thing the differential cannot see

Reassociating the **down_proj** AllReduce changes nothing observable, because the
FP32 result is rounded to BF16 and the reordering is absorbed. Reassociating the
**score** AllReduce also changes nothing, but for a structural reason: each candidate
is owned by exactly one rank, so two of the three addends are `0.0`.

So the differential has a blind spot: a reordering of the down-proj reduction would
pass it. That blind spot does not apply to this patch — it changes only the element
count passed to the reduction, never the order, and [A] establishes payload-size
invariance — but a reviewer should know the blind spot exists.

---

## 5. Assumptions and floating-point behaviour

Each assumption was read out of the source and each is falsifiable.

- **A1 — all ranks derive the same live set.** `target_k` is adopted from rank 0 in
  sampled mode and equals `batch.slots[b].count` in greedy; `active_mask` is the agreed
  `StepAgree` payload. Falsified by: any path where `target_k` can differ per rank.
- **A2 — the live set is non-empty whenever the loop body runs.** The loop breaks on
  `!active_mask`, and the post-step check `agreed.active_mask & ~allowed` with
  `allowed ⊆ {b : j + 1 < target_k[b]}` forces `active_mask ⊆ target_mask_{j+1}`,
  which is exactly the next step's plan mask. Independently,
  `j < eff_max_count = max_b target_k[b]` already implies `target_mask_j != 0`.
  The patch adds `if (!m) return HM_ENGINE_E_PROTOCOL;` as a guard that is provably
  unreachable on those arguments; it is a fail-fast, not a fallback.
- **A3 — per-row GEMM output is M-invariant and position-invariant.** In
  `dense_rows<M>` the `acc[r][4]` chains are per row, the weight group order depends
  only on the output column and lane, `dense_sum` is shared, and the final cross-lane
  tree is the XOR 16/8/4/2/1 butterfly in *both* the `M <= 8` (`sum_wave`) and `M > 8`
  (`__shfl_xor`) branches. Non-finite sums are rejected by `store(..., err)`, not
  stored. Falsified by: any cross-row reduction inside the GEMM.
- **A4 — the AllReduce is elementwise and payload-size invariant.** `reduce3` computes
  `rank_add(rank_add(a, b), c)` with rank-ordered operands in one-round, two-round and
  RS/AG; scalar `hm_rdma_f32_to_bf16_rne` and AVX-512 `pack_rne` are bit-identical
  (same NaN test, same RNE bias); chunking only changes which elements take the scalar
  tail. Falsified by: any reduction whose tree depends on the element count.

Floating-point behaviour is unchanged: no re-quantisation, no precision change, no
threshold change, no tie-break change, no RNG change, no status-code weakening.

**Mode thresholds can move, and that is arithmetic-neutral.** `bf16_mode` and
`F32HostReduction::begin` both switch at 65 536 B, so shrinking a payload can cross
the threshold. [F] measures it: on the ragged profile the down-proj AllReduce runs
above the threshold for 7 steps originally and 3 steps with the patch; on the one-live
profile, 7 and 0. The score AllReduce never crosses at `bs = 8` in either arm
(at most 8 × 1024 × 4 = 32 768 B). [A] proves the two modes are bit-identical, so the
mode change is safe — but it is a real behavioural difference and is reported, not
hidden.

---

## 6. Correctness: proven, and not proven

Proven at the shim geometry, by execution:

- identical status, depth, tokens, probabilities, RNG draw states, sparse-Q rows,
  mask history and reduced-score digest, greedy and sampled, six shapes;
- identical results under stale and NaN dead-row content;
- identical near-tie and exact-tie resolution;
- identical rejection of out-of-range candidate ids, with a non-vacuity check that the
  rejection path actually ran;
- identical results under an injected single-peer error and under plan-digest
  divergence (the latter now fails fast with `E_PROTOCOL`).

Proven by construction and by reading, not by execution:

- the patch never reorders anything. Plan rows are ascending in `b`, so the select
  loop's visit order, its first-error break and every RNG draw sequence are the
  original ones.
- the compact entry's 4-bit field carries the dense index, which is `<= b`, so it
  cannot overflow into the candidate field.
- the non-compact path is untouched: `compact_cand == false` makes the plan the
  identity over all `bs` rows and the original full-`bs` tail runs byte-for-byte.

Not proven:

- **The two `.hip` hunks have never been compiled.** No HIP toolchain exists in this
  lane. A signature mismatch between the kernel, its launcher and the header would
  surface as a build error on a dev machine, not as a silent wrong answer — but it is
  unbuilt.
- Nothing has run on a GPU, on RDMA, or at the real geometry. The differential
  validates structure, not real numerics.
- No reviewer has looked at any of this. `review policy` reserves that for the
  coordinator; I have not requested it and claim no approval.

---

## 7. Bytes, rounds, overhead, lifetime, fallback

**Bytes.** Charged per rank for the whole tail at `bs = 8`: down-proj AllReduce
1 720 320 → 706 560 B on the ragged profile (−58.9 %), score AllReduce
229 376 → 94 208 B (−58.9 %). Saved bytes are not shared with any other phase; they
are simply not transmitted.

**Rounds.** 2 AllReduces plus 1 inline agreement per step; 21 rounds for a 7-step
tail, 6 for a 2-step tail. **Identical in both arms in every profile.** The tail is a
serial dependency chain (`GU_e[prev_tok]` → down-proj → rms → score → select → agree),
so 7 steps stay 7 steps. The membership digest rides the existing 96-byte inline
payload (76 bytes used), so it costs **no extra round**.

**Overhead.**

- Host, before the loop: one `plan_digest` (68 byte-mix steps) and up to 7 `make_plan`
  calls, each 16 iterations. Off the critical path.
- Host, per step: filling a 16 × `uint32` `Dspine2RowMap`.
- Device: one extra 64-byte by-value kernel argument on two kernels. By-value kernel
  arguments live in parameter space, so `rows.row[d]` is a broadcast parameter read,
  not a global load. Expected negligible; **unmeasured**.
- Memory: `std::array<RowPlan, 8>` on the host (about 1.1 kB). No new device
  allocation, no staging copy, no extra buffer.

**Lifetime.** The plan is computed once per `dspine2_draft_batch` call, before the tail
loop, and dies with the call. No cross-call state. The row map is a per-step local
passed by value, so it has no lifetime coupling to device memory. A row cannot
reactivate: `target_k` is fixed before the loop and `active_mask ⊆ target_mask_j` is
enforced every step, so the live set is monotonically non-increasing in `j` — the
differential checks `m` never grows.

**Stale inactive content.** On the compact path a row with `j >= target_k[b]` is never
read again — selection, the `-inf` fixup and the score shard all skip it — so its
staging row may keep content from an earlier step. [C] N4 poisons dead rows with stale
and NaN content and everything stays identical.

**Rejected proposals.** Compaction is gated on `compact_cand`; the plan is static in
`target_k` rather than derived from the per-step `active_mask`; the row map is passed
by value rather than physically packing rows. Section 10 explains why each was
rejected.

**Fallback.** Three levels, all verified: `compact_cand == false` runs the original
full-`bs` tail; `kLiveRows = false` in the header restores the original exactly; and
reverse-applying the patch reproduces `reference-v8` byte-for-byte.

---

## 8. Exposure in the complete critical path

The patch touches Pillar 3 of `dspine2_draft_batch` only. Pass 1 (draft), the verify
path, the KV cache and Engram are untouched.

Within the tail, it changes the size of four things and nothing else: the two per-row
kernels, the down-proj GEMM, and the two AllReduce payloads. It does not change the
number of steps, the number of rounds, any threshold, any offset of a live row, or any
random draw.

Consequence: if the tail is latency-bound, the end-to-end effect on TTFT and ITL is
approximately zero even though the byte and FLOP counts fall. At `bs = 1` the plan is
trivially the identity and there is no win at all.

---

## 9. The 3x question: falsifiable conditions

Let `r = (sum over steps of m_j) / (steps x bs)` be the fraction of row-steps kept,
and let `f` be the fraction of tail time that is round-latency-bound rather than
work-proportional. Then

```
tail speedup = 1 / (f + (1 - f) * r)
```

and 3x requires `f <= (1/3 - r) / (1 - r)`.

| profile | r | max speedup (f = 0) | f needed for 3x |
|---|---|---|---|
| uniform K8 | 1.000 | 1.00x | impossible |
| uniform K3 | 1.000 | 1.00x | impossible |
| ragged | 0.4107 | **2.43x** | **impossible for any f >= 0** |
| one live | 0.125 | 8.00x | f <= 0.238 |

**For the ragged profile in this report, 3x on the tail is arithmetically impossible**,
even for a perfectly bandwidth-bound tail with zero latency, because 23/56 of the work
remains. 3x requires a profile with a smaller live fraction than the one I chose, or a
different `bs`.

Falsifiable tests, in order:

1. With the patch off, measure per-step tail time for uniform K8 and for a ragged
   profile at the same `bs`, interleaved, median of at least 5. If ragged is not
   measurably faster than uniform K8, the tail is latency-bound and no byte reduction
   can help.
2. With the patch on, require `t_on <= t_off / 3` on the ragged profile before claiming
   3x. On this profile that is unachievable; the honest target is at most 2.43x.
3. Require bit-exact greedy and `temp > 0` parity against the unpatched build on the
   same node, plus `correct:true` from the engine's own parity check.
4. Gate on all three shapes at once. A ragged win that regresses uniform K8 is a
   rejection.

---

## 10. Why the mechanism is incremental

1. **Round count is unchanged.** The tail is a serial chain; 7 steps stay 7 steps.
   Every step still pays 2 AllReduces and 1 inline agreement.
2. **The plan is static in `target_k`, not dynamic in `active_mask`.** A dynamic plan
   would need a per-step entry rebuild and 7 H2D uploads instead of 1, and it would
   break the mapping between the pre-loop bulk-uploaded entries and the dense row
   slots. So greedy `cum_prob < min_cum_prob` dropouts — rows that die early *within*
   their planned depth — are **not** eliminated. That residual is quantified but not
   removed. In sampled mode, and in greedy without a threshold, static equals dynamic
   exactly.
3. **Uniform shapes gain nothing.** If every sequence drafts to the same depth, no row
   is ever dead.
4. **The score entries were already statically filtered** by `j < target_k[b]`, so the
   score kernel was never the waste.
5. **It is Pillar 3 only.** Pass 1 and verify dominate a decode step and are untouched.

---

## 11. What the result separates, and what it does not

| dimension | status |
|---|---|
| **Greedy success** (deterministic argmax decode) | Bit-exact at the shim geometry: tokens, probabilities, depths, mask history, and exact-tie resolution to the smaller id. |
| **Random outcomes** (`temp > 0`) | Bit-exact at the shim geometry: every RNG draw state and every sparse-Q row identical. |
| **Ordinary generation** (typical decode at `bs = 8`, uniform depth) | No change at all. Uniform K8 and uniform K3 are identical in both arms, so there is no benefit and no risk on the common shape. |
| **Repetitive editing** (high prefix/KV reuse) | Not touched by this patch. No claim either way. |
| **Task completion** (end-to-end agentic success) | No claim. No model, no eval, no hardware. Bit-exactness implies the patch cannot change it, but that is an argument, not a measurement. |

---

[Local workflow details omitted.]

The mechanism needs four properties: (P1) per-row work whose result depends only on
that row, (P2) an elementwise, payload-size-invariant collective, (P3) a per-row depth
known to every rank before the loop, and (P4) a row-index field already carried in the
per-row work descriptor, or a kernel that can take a row map by value.

`dspine2`'s tail satisfies all four, and this is what makes the patch exact rather
than approximate. Other ragged speculative paths in the same engine — the `dspec`,
`dspark` and `dfly` families — have a similar shape and are the obvious candidates,
but I did not verify P1–P4 for any of them, so I make no claim. Any path that reduces
across rows inside a kernel, or whose collective tree depends on the element count,
fails P1 or P2 and is out of scope.

---

## 13. One smallest next implementation

Make the score kernel take the same row map the two tail kernels now take, so the
dense index no longer has to be baked into the pre-loop bulk-uploaded entries.

Concretely: add `Dspine2DenseMap { uint32_t dense[kDspine2Slots]; }` (the inverse of
`Dspine2RowMap`, which `RowPlan` already computes) and pass it by value to
`k_dspine2_cand_score_shard_compact`. The kernel reads the canonical row `b` from the
entry's existing 4-bit field and writes at `dense[b]`.

Why this is the smallest useful step: the only structural reason the plan had to be
static is that the entries are uploaded once and carry the dense index. Remove that
coupling and the plan can be rebuilt per step from `agreed.active_mask`, which every
rank already exchanges — with no new round and no per-step upload. That closes the
greedy-dropout residual in section 10.2.

Cost: one by-value argument on one kernel plus its launcher, and the same exactness
argument as the two kernels already patched. **Not implemented, not validated here.**

---

## 14. Cost of failure and rollback

| failure | consequence |
|---|---|
| Digest check wrong | Every rank returns `HM_ENGINE_E_PROTOCOL` before any tail collective is sized. Hard, loud abort. No silent wrong output. |
| Dense index wrong | An out-of-bounds write into the mapped RDMA buffer, i.e. memory corruption rather than a quiet precision change. This is the second reason the dense index must be exact, and why [C] N1 exists. |
| Patch correct but not faster | Cost is the added code: an 84-line header, +66/−15 lines in `dspine2.cpp`, +23/−15 in `runtime_ops.hip`, +9/−4 in `runtime_internal.hpp`, and 4 bytes in the agreement payload. |
| Anything unexpected on hardware | Roll back by setting `kLiveRows = false`, or by reverse-applying the patch (verified to reproduce `reference-v8` byte-for-byte). |

Nothing may be pushed to a cluster node until it passes every stage of the Mandatory
Pre-Deploy Review Gate in `ops/AGENTS.md`. None of those stages has been run.

---

## 15. Limitations and first failure

**First failure: the patch has never been compiled against the real toolchain.** No
HIP and no Cargo in this lane. The host hunks are type-checked against declarations
extracted verbatim from the read-only reference and the patched tree
(`y09_callsite_check`, 65 checks), but the two `.hip` kernels are unbuilt. The first
thing a reviewer with a HIP toolchain should do is build it.

Other limitations:

- No hardware, so no claim above L1/L2. Byte and FLOP counts are computed from the
  real geometry, not measured.
- The differential runs at a reduced shim geometry. It validates structure and
  ordering, not real numerics.
- The differential cannot detect a reassociation of the down-proj AllReduce (section 4).
- The ragged profile is a chosen example, not a measured workload distribution. Real
  raggedness is unknown, and if real depths are uniform the patch is worthless.
- The 3x condition is unmet and, for this profile, unreachable (section 9).
- No independent review. `review policy` reserves it for the coordinator.

---

## 16. Artifacts

Paths relative to `work/y09/`:

| file | bytes | sha256 |
|---|---|---|
| `y09_tail_live.patch` | 20 763 | `b1d624ebd62ea12fd59175e018f1690130aac17f1d640ef1f19361ac376d920e` |
| `y09_tail_diff.cpp` | 57 220 | `92af5616930c1d3e7fa84d06d1954a57ab38de64ef5afe88add09d8d6a65be6e` |
| `y09_callsite_check.cpp` | 7 587 | `bf583811ae18a75061d854ef454fc574262d3722b450a474b6296baef3661a1d` |
| `y09_gen_mirror.sh` | 2 321 | `d72ed716de3ac8ab3793847cc2c1da7f42e53281527eec6599e406b763d87a54` |
| `y09_mirror.hpp` (generated) | 1 429 | `ec8d7c0624c408633f225053d7a37c2f61c3fa6d6927e918abde41f73670d45a` |
| `b/kernels/runtime/src/dspine2_tail_live.hpp` | 3 110 | `bf512fb97890c35cc696fefcf5f2f638b5d221e459613975a5726d7d51cb5740` |
| `PLAN.md` | 6 204 | `09116c25991f59f21f15503ba05948ac91b2030e824655982e62b2635e08ce5a` |

`a/` holds the unmodified reference copies used to generate the diff and `b/` holds
the patched tree. Both are kept so the checks rebuild and the patch round-trip can be
re-verified.
