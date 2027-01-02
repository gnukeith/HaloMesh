# PLAN — y13: remove most P1 CPU merge cost at max depth 8, exact native order

Scope: `dspine2_merge_topk(..., ordered=false)`, `k_per_rank = k_out = 1024`, rows 1 and 8.
Evidence level target: **L3 host prototype only**. No inference-speed extrapolation.
[Local workflow details omitted.]

## 1. Current full path and cost (from pinned source, not assumed)

Pinned input: `reference-v8/kernels/runtime/src/dspine2.cpp` lines 624-813
(sha256 `6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab`),
extracted verbatim to `work/y13/extracted/merge_topk_pinned.inc`
(sha256 `52570f947634c883648fadf08f994e22dff953b72c318a5e072f0d85f5c1763f`).

Hot call site: `dspine2_allgather_topk` -> `dspine2_merge_topk(..., ordered=false)`
with `k_cand = kDspine2Pass1TopK = 1024`, one call per step, `rows` = P1 batch rows
(bounded by `kDspine2Block = 8` depth; second call site uses `kDspine2TopM` and
`ordered=true` and must not change).

Per row, n_valid = 3072 keys, keep = 1024, the pinned code executes **five full passes
over the 3072-key array** plus a 1024-element unpack:

1. build `keys` (`push_back`, per-element `std::isfinite`), no histogram
2. `memset(hist, 0, 8192 B)` then a histogram pass `++hist[k >> 53]`
3. split pass into `keep_buf` / `bnd_buf` (two `push_back`s)
4. `nth_element` on the boundary bucket
5. `!ordered` pass A: rescan **all** keys for `masked < thresh`
6. `!ordered` pass B: rescan **all** keys again for `masked == thresh`
7. unpack `keep_buf` -> `out_ids`/`out_vals`

## 2. Exact output contract (the thing that must not move)

With `ordered=false`, `n_valid > k_out`, the pinned output is exactly

    out = [ keys with (k & ~1) < T, in input order ]
       ++ [ keys with (k & ~1) == T, in input order, truncated to keep ]
    T   = (keep-th smallest full 64-bit key) & ~1ULL

and `T` is what `nth_element(bnd_buf, need_bnd-1)` yields because
`bnd_buf[need_bnd-1]` *is* the keep-th smallest key overall. Input order is
rank-major, then index. This is a **sequence**, not a set: `dspine2_pass1_prefix_lengths`
and `dspine2_select_token` consume positions, so a reordered-but-equal set changes
stopping lengths and sampled draws. Signed zero, `UINT32_MAX` sentinels, non-finite
values, the `id >= 2^31` fallback, and the `n_valid <= 64` `nth_element` branch are
all part of the contract.

## 3. Work to remove

- Fuse the histogram into the key build (pass 2 disappears).
- Replace the three selection rescans (3, 5, 6) with **one** branch-free split pass
  that emits `b < cut_b` straight into `keep_buf` and parks `b == cut_b` in `bnd_buf`,
  then resolves the boundary by scanning `bnd_buf` **only** (m elements, not 3072).
  Justification that this is exact: `masked < T` or `masked == T` implies
  `b <= cut_b`, and every `b < cut_b` key is already emitted, so the boundary scan
  over `bnd_buf` alone is sufficient and order-identical.
- Branch-free validity/compaction instead of `push_back`; no per-row `resize`
  zero-fill (buffers sized once, counted manually).
- Gate: `!ordered && k_out > 64`. Under that gate `n_valid <= 64` implies
  `keep == n_valid`, so the pinned `nth_element` branch (whose output order is
  introselect-dependent and must not be reproduced differently) is unreachable.
  Everything else — `ordered=true`, the TopM call site, high-id fallback — keeps the
  original code path byte-for-byte.

## 4. Assumptions

- `rows * k_per_rank <= kDspine2MaxP1` (callers already enforce).
- No assumption that ids are disjoint, sorted, or unique. The disjoint-range
  property is only used to justify a *bounded* equality side count; the code
  verifies counts at runtime and never relies on it for correctness.
- No CPU feature assumption: plain C++20, `-O3`, no `-march`, no intrinsics.
- Floating point: only `std::memcpy` bit patterns and integer ops; no FP arithmetic
  is added, so `-ffp-contract=off` / `-fno-fast-math` cannot change anything.

## 5. Conditional opportunity and counterargument

Opportunity: 5 key passes -> 2 key passes, `push_back` -> indexed stores,
3072-element rescans -> m-element scans. If the merge is dominated by those passes
this is roughly 2x on the function. **Counterargument**: the 8 KiB `hist` memset and
the unpredictable branch structure may dominate after the passes are removed, and
for the adversarial all-ties case `m = 3072` so the "boundary-only" scan is not
smaller. Both are measured, not assumed.

## 6. Minimal disproof

A differential harness that calls the pinned extraction and the candidate on the same
inputs and compares `out_ids`/`out_vals` **bit for bit, including order**, over
random-finite, concentrated, adversarial-ties, sorted-group and invalid/sentinel
inputs, at rows 1 and 8 and several k. If any sequence differs, the patch is dead.
Negative controls: (a) a deliberately reordered candidate must fail the same
comparison, proving the comparator can see order; (b) a deliberately wrong-threshold
candidate must fail; (c) the candidate must fail on the pinned `ordered=true` path if
that path is altered.

## 7. Exactness and independent validation

- Byte-identical output arrays (memcmp on ids and on raw float bits), no tolerance.
- Same-binary A/B: both implementations in one translation unit, same flags, same
  process, interleaved runs.
- Validation is by the coordinator's independent paired reviewers, not by me.

## 8. Future isolated hardware protocol (not run here)

On a build machine: apply the patch to a private copy, build `halomesh_runtime` with
the pinned flags, run `runtime_tests`, then a paired step-level A/B with the P1 merge
timed in isolation. Nothing is deployed by this task.

## 9. Retention and fallback

Keep only if bit-identical **and** faster at both rows 1 and 8 on at least the
random-finite and adversarial-ties distributions with no distribution regressing
beyond noise. Otherwise report the counterexample and leave the pinned machinery.
