# MC6 report • replacement minimal patch for pinned MC5

**Decision: build the replacement patch against the original pinned base.**
`include/halomesh_kernels.h` is byte-identical to the base. `hm_attention`
and `hm_sparse_mla` are unchanged. The split bank travels through a new
internal descriptor and a new internal entry. The scope-lookup defect is
fixed. The dispatch is gated so it can only fire where the split strictly
beats the route it replaces.

No speed, latency, TTFT or tok/s claim is made. No HIP compile, no device
run, no deployment, no approval.

## What a124 blocked and what MC6 does

| a124 blocking finding | MC6 |
|---|---|
| `SplitKv` / `split_kv_layout` unqualified inside `hmrt` (forward.cpp:1387) | every reference is `ops::`. The real `forward.cpp` now type-checks with `-Wall -Wextra`; MC5's still fails with the same two errors. |
| `hm_attention` grew two fields: sizeof 128→144, indices 16→32, output 48→64, pages 80→96, gather_bytes 120→136; `test_v3.cpp:120` and `test_v9.cpp:152,177,273` stopped compiling | the public header is **untouched**. Base and candidate both measure `sizeof 128 indices 16 output 48 pages 80 gather 112 gather_bytes 120`. Both original test sources compile against the candidate. MC5 fails 15 layout assertions and breaks `test_v3.cpp`. |
| dispatch swept long history for tiny runs: 204801 expansions instead of 1024 at p0=409600/count=2 | `ops::split_kv_plan` is a pure host predicate. It requires a genuine overflow, a prefill run, `!selected`, no graph, no joint multi-run, no owned lane, an aligned scratch base, and at least a 2× reduction in materialized rows. |

## Files

Nine files, one of them new. `include/halomesh_kernels.h` is not among them.

- `include/halomesh_kernels_internal.h` (new) — `hm::attention_split`,
  `hm::hm_sparse_mla_split`.
- `hip/pages.hpp` — `attention_row<Split>`.
- `hip/attention_tile.hpp` — `launch_attention_prefill_split`.
- `hip/attention.hip` — `attention<Split>`, `attention_heads<Keys,Split>`,
  `valid_attention`, `launch_attention<Split>`, `hm::hm_sparse_mla_split`.
- `hip/attention_prefill.hpp` — `attention_prefill<Split>`.
- `hip/cache.hip` — the split prefill launcher.
- `runtime/src/runtime_internal.hpp` — `SplitKv`, `split_kv_layout`,
  `split_kv_batch_rows`, `SplitKvRequest`, `SplitKvPlan`, `split_kv_plan`,
  `split_kv_index`, two op declarations.
- `runtime/src/runtime_ops.hip` — `k_attn_kv_split_build`,
  `k_split_kv_indices`, two host wrappers.
- `runtime/src/forward.cpp` — the gated dispatch.

The patch replays onto the pinned base at zero fuzz and reverses to it
exactly.

## Eligibility and the prior cost

`split_kv_plan` is total for every input and is checked against an
independent re-derivation over 9,282 shapes (17 start positions × 26 counts ×
3 ratios × 7 flag combinations). 46 shapes are accepted, 9,236 rejected, zero
disagreements.

Rows written per participating layer, ratio two, prefill, overflow present:

| p0 | count | per-batch route | split route | ratio | gate |
|---:|---:|---:|---:|---:|:--:|
| 405504 | 2 | 1,153 | 202,882 | 0.01 | off |
| 405504 | 64 | 32,959 | 202,975 | 0.16 | off |
| 405504 | 256 | 131,836 | 203,263 | 0.65 | off |
| 405504 | 797 | 410,512 | 204,074 | 2.01 | on |
| 405504 | 1024 | 527,344 | 204,415 | 2.58 | on |
| 405504 | 4096 | 2,109,376 | 209,023 | 10.09 | on |
| 409600 | 2 | 1,153 | 204,930 | 0.01 | off |
| 409600 | 64 | 32,959 | 205,023 | 0.16 | off |
| 409600 | 256 | 131,836 | 205,311 | 0.64 | off |
| 409600 | 797 | 410,512 | 206,122 | 1.99 | off |
| 409600 | 1024 | 527,344 | 206,463 | 2.55 | on |
| 409600 | 4096 | 2,109,376 | 211,071 | 9.99 | on |

The per-batch column is `sum(rows_b * max_picks_b + span_b)`, which is what
`attention_kv_build_batch` writes when `kv_batch = e.tmp_bf16`. The split
column is `win_span + n_run`, which is what `k_attn_kv_split_build` writes.
The split route adds exactly one extra kernel launch per participating layer
(one build plus B remaps plus B attention, against B builds plus B attention)
and a uniform address select. Neither added cost is measured, so
`kSplitMinGain = 2` is a structural gate and not a speed claim.

**Two-row continuation at 409600 is protected twice**: a continuation is not a
prefill run, and even a two-row *prefill* at 409600 loses by 178×. Selected
reuse is protected because the gate requires `!selected`.

## Controls

Run `./run.sh`. Every stage aborts on any tool error, and every negative
control must fail.

1. **Pinned inputs.** MC5 patch `2d459668…`, a124 manifest `3b80a2cb…`,
   253 pinned manifest entries and 5 a124 entries verified.
2. **Public header.** `cmp` against the pinned base: identical.
3. **Patch.** Replays to the candidate tree exactly; reverses to the base
   exactly.
4. **ABI.** Base and candidate both `sizeof 128 indices 16 output 48 pages 80
   gather 112 gather_bytes 120`. MC5 fails 15 static assertions.
   `hm_sparse_mla` keeps its exact signature and C linkage.
5. **Original callers.** `tests/test_v3.cpp` and `tests/test_v9.cpp`
   compile against the candidate; `test_v3.cpp` fails against MC5 at line 120.
6. **Scope lookup.** The real `forward.cpp` type-checks against the real
   `runtime_internal.hpp` with a 40-line HIP declaration shim. MC5's
   `forward.cpp` fails with `'SplitKv' does not name a type` at line 1387.
7. **Eligibility.** 9,282 shapes, zero disagreements with the independent
   derivation, zero accepted shapes violating a capacity, arithmetic or
   flag invariant.
8. **Selected index mapping.** The production `k_attn_kv_build_batch`,
   `k_attn_kv_split_build` and `k_split_kv_indices` bodies are extracted
   verbatim by `host/extract.py` and executed on the host with tag writers
   in place of payload decode. Row addresses resolve through the real
   `hm::attention_row<true>`. Five shapes, 3,319,040 columns, **zero
   mismatches** against an independent oracle of absolute windows and physical
   latent tags. A split boundary shifted by one slot is detected in every
   shape (452,394 / 107,718 / 6,668 / 197 / 451,630 wrong tags).
9. **Device row address.** Exhaustive scan of all 229,281 reachable slots:
   exact address, exactly one region, no drift at the boundary.

## Exactness, lifetime, boundary, overflow, scratch, order

- **Exact order.** Window columns first in position order, then picks in
  top-k order, then padding `-1` — column for column identical to the
  per-batch route. `m`, `heads`, `width` and the column order are
  unchanged, so the split route selects the same kernel and the same
  reduction order. Only `n` differs, and `n` is only an index bound.
- **Masking.** `split_kv_index` masks a pick beyond the row's completed
  groups, exactly as `shared_kv_index` already does. The per-batch route
  trusts the picker instead, so the two agree on every causal pick and differ
  only on a pick the selector cannot emit. The adversarial shape produces
  exactly 4,096 such columns, one per row, and zero oracle mismatches.
- **Deferred error.** A malformed latent scale is recorded as
  `kInvalidScale` and rejected only when a query selects the row, matching
  the shared route. Both routes raise the same sentinel (3) on the same
  shape.
- **Boundary and overflow.** `split_kv_layout` rejects `win_span == 0`,
  `win_span > kSoloKvWidth`, `n_run` overflow, and
  `overflow * (1024 + 4) > 64 MiB`. `win_span + dense == split <=
  kSoloKvWidth` keeps the low bank and its signed map inside the lane arena;
  the tail and its signed map stay inside `tmp_bf16`; `idx_hi` is 4-byte
  aligned because the scratch base is 256-byte padded and the offset is a
  multiple of 1024 bytes.
- **Lifetime.** Nothing is reused across layers, so no stale bank row can be
  read. The tail lives in `tmp_bf16`, which aliases the index scratch; every
  index user of the layer has already run and nothing writes it before the
  last attention launch. `ops::set_ctx` and `ctx_of` name the same stream.
- **Scratch conflicts.** `tmp_bf16`, `attn_idx_batch` and `window_tmp`
  are per-lane scratch regions, and the attention arena is partitioned at
  `kSoloKvWidth`, so concurrent lanes are disjoint. The serial second half
  uses a disjoint bank and map offset and runs on the same stream.
- **No stale-bank hazard.** The split can only run on ratio-two layers 2..19.
  `YocoPlan::spans` returns a single full span for every layer at or below
  `kCandidateLayer`, so `p0`, `count`, `stable` and `multi` are
  constant across that range and the route cannot alternate. Layer 20 is an
  index source, so `reuse` is false there and the bank is rebuilt before any
  later route can trust it.
- **Excluded regimes.** Graph launches never reach this branch. Joint
  multi-run never reaches it. `M == 1` and ratio one fail `cr == 2` or
  `count < 2`. An owned lane (`e.owner`) is excluded, which also removes
  the second DualPipe lane from the split.

## Not verified

- No HIP translation unit was compiled. `hip/attention.hip`,
  `hip/cache.hip`, `hip/attention_prefill.hpp` and
  `runtime/src/runtime_ops.hip` are checked only by source inspection plus
  the host execution of their extracted bodies. The `<<<>>>` launch syntax
  and the WMMA intrinsics are outside a host compiler.
- `attention_row<false>` is the original address under `if constexpr`, so
  the original instantiations keep their original device code apart from a
  loop-invariant hoist and two unused scalar kernel arguments. Bit-identity of
  the compiled object is unverified.
- No device execution, ISA audit, numerical parity, error propagation,
  resource contention, event timing, memory high-water mark or launch cost.
- The row counts above are L1 arithmetic on the real batch geometry. They are
  not elapsed time and not a speedup.

## Rollback

Revert the whole patch. It reverses to the pinned base exactly. Ship the
kernel archive, shared library, runtime and headers together. The split is one
`if` in front of the untouched per-batch loop, so the base route stays
reachable in the same build.

## Next named consumer

Coordinator C. Cross-build the patch, then request the two fresh blind
reviews required by `review policy` on the exact pinned revision.
Nothing here is approved, merged or deployed.

## Inputs read

Only the assigned inputs and the common briefs: `cycle/brief.md`,
`cycle/review policy`, `cycle/frontier.md`,
`cycle/compare-v1/brief.md`, `cycle/compare-v1/events.md`,
`cycle/pinned/mc5/{base,candidate,candidate.patch,manifest.sha256}`,
`cycle/compare-v1/a124` and `cycle/reference-v8/kernels` (located, not
[Local workflow details omitted.]
folder, archive, private log, model payload, checkout, network resource or
[Local workflow details omitted.]

## Reproduction

```
cd work/mc6 && ./run.sh
```

Core 4, one job, one lock at a time, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR` set to `work/mc6/host`.
