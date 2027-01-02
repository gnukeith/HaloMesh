# MC6 plan • C structural implementation • replacement for pinned MC5

## Scope and decision

Build a replacement minimal patch against the **original pinned base**
(`cycle/pinned/mc5/base`), not against MC5. MC5 is rejected by a124 for three
blocking reasons; each is addressed here.

| a124 blocking finding | MC6 answer |
|---|---|
| 1. `SplitKv` / `split_kv_layout` unqualified inside `hmrt` | every reference written `ops::`; host scope probe compiles the exact statement block against the real `runtime_internal.hpp` |
| 2. `hm_attention` grew two fields; sizeof 128→144, indices 16→32, output 48→64, pages 80→96, gather_bytes 120→136; old callers break | `include/halomesh_kernels.h` is **not touched at all**. The split travels through a new internal descriptor + internal entry (`include/halomesh_kernels_internal.h`, `hm::attention_split`, `hm::hm_sparse_mla_split`). `hm_attention` and `hm_sparse_mla` stay byte-identical. |
| 3. dispatch swept long history for tiny runs (204801 expansions instead of 1024 at p0=409600/count=2) | a pure host predicate `ops::split_kv_plan` gates on genuine overflow, prefill run kind, `!selected`, distributed/mixed/graph exclusion, and a strict row-saving gate. Two-row continuation at 409600 and selected reuse are rejected. |

## Current full path / cost

`do_attention_layer`, non-graph, `cnt > 1`, bank overfull
(`win_span + n_run > kSoloKvWidth = 164000`), so `selected` is false and the
run takes the per-batch route at `forward.cpp:1381-1429`. Per participating
layer that route writes

    sum over batches of (rows_b * max_picks_b + span_b)   BF16 rows

with `max_picks_b = min((pos_b+rows_b)/cr, 512)`, `rows_b <= 64`, and one
`attention_kv_build_batch` + one `hm_sparse_mla` launch per batch. For a
4096-row ratio-two prefill at p0=405504 that is 2,097,152 rows on every layer,
because `kv_batch = e.tmp_bf16` is overwritten each batch and nothing
survives to the next layer.

## Work to remove

The dense latent prefix `[win_span, win_span+n_run)` is identical for every
query row of the run, yet the per-batch route re-materializes it once per
batch. Materializing it once per layer costs `win_span + n_run` rows and one
extra index-remap launch per layer.

## Assumptions

1. Every eligible run has `cr == 2`, so `n_run = (p0+count)/2` and
   `available = (pos+1)/2` on every row.
2. `ops::set_ctx(e.stream, e.device_error)` and `ctx_of(e)` name the same
   stream, so index scratch, the split build, the remap and every attention
   launch are serialized. Checked in source, not assumed.
3. `p0 + count <= HM_CONTEXT_MAX` and `count <= kAttnBatchRows` already hold
   for every run that reaches this branch; the predicate re-checks both so it
   is total for the host controls.
4. The device-side address select is uniform per key, so a wave that mixes both
   bases issues both address streams but no divergence in control flow.

## Conditional end-to-end opportunity

At fixed overlap, the exposed attention-phase fraction `f` and stage speed
`s` must satisfy `f(1-1/s) >= 2/3 + h` for 3x. Here the removed work is
*row materialization* inside the KV build, which is one sub-phase of one
layer's attention. Nothing in this packet measures `f`, `s`, `h`, the
launch cost of the one extra remap launch, or the address-select cost. So the
only claim is a row-count reduction, plus the gate that keeps the reduction
from ever being negative. **No speed, latency or tok/s claim is made.**

## Counterargument

The split still materializes every group in `[0, n_run)`, including groups no
row selects. The lower bound is the distinct live set, which can be far
smaller. A distinct-set build needs a device-side dedup and a capacity
round-trip, which is a different and larger change. MC6 does not claim to be
the strongest option; it claims to be the smallest one that is not wrong.

## Minimal disproof

1. ABI: compile `tests/abi.c`-style offsets and both original test sources
   against base and candidate; MC5's header hunk must fail the same probe.
2. Scope: compile the exact new `forward.cpp` statement block inside `hmrt`
   against the real header; MC5's unqualified block must fail.
3. Mapping: simulate the full build + remap on the host with physical page
   tags and compare per (row, column) resolution against an independent
   oracle of the per-batch route.
4. Gate: enumerate a (p0, count) grid; assert eligible implies overfull,
   prefill, `!selected`, and `split_rows * 2 <= batch_rows`, and that the
   two-row 409600 continuation and selected-reuse shapes are rejected.

## Exactness

`attention_row<false>` is the original `cache + size_t(k) * 512` under
`if constexpr`, so every existing `hm_sparse_mla` instantiation compiles to
the original device code. The split route keeps `m`, `heads`, `width`,
`n` and the column order of the per-batch route, so it selects the same
kernel, the same reduction order and the same keys. Only the row *address*
changes.

## Independent validation

Host only, one core, one job, no HIP. The controls include the real
[Local workflow details omitted.]
under `review policy`; MC6 does not request or spawn reviewers.

## Future isolated hardware protocol

Not authorized here. The coordinator's gate must measure cold/warm/queued
TTFT, prefill, decode solo and concurrent, p99 gaps, rolling 10 s floors,
memory, greedy IDs on an identical prior prefix and seeded sampled replay,
with the guard on and native weights, at 409600 independent tokens plus
headroom per stream, for both the pinned base and MC6.

## Retention and fallback

The whole patch reverts cleanly to the pinned base. Archive, shared library,
runtime and headers ship together. If any stage fails, the base route is
retained: the split is an `if` in front of the untouched per-batch loop.
