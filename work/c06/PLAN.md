# C06 plan: per-call guard + exact compact peak-replay selector

Scope: score replay only (a63 item 1, half-rate layers 2/8/14). No layer-20
exchange patch, no HIP, no network, no hardware, no private data. CPU 14, one job.
Inputs: review/cycle/a63 (PLAN.md, REPORT.md, counts.py, study.py) and
review/reference-v8/kernels (read-only, SHA-256 verified). Work only in work/c06.

## Current full path and cost (read from source, not assumed)

One dense index call per (lane, half-rate layer):
`index_queries` (forward.cpp:1300) -> `index_queries_chunk` (forward.cpp:663) or
`index_queries_dist` (forward.cpp:710). Per chunk: `table_fill_rows` +
`hm_index_iu8_with_maxima` + `hm_select_tiled_with_maxima` = 3 launches.
Cap = `index_chunk_rows(n,false,cr)` (runtime_internal.hpp:279) =
min(4096, 2MiB/(4*index_stride), 128MiB/(4n), 36MiB/row_words). For cr=2 the
first two terms both equal ~33.55e6/n, so cap_old ~= 33.55e6/n and is the binding
term for every eligible n. `shortlist_selection` (selection.hpp:31) is true for
n > 40960 and m >= 2, so selection is one `index_513_shortlist_kernel` launch.
Distributed ownership is `boundary(count, r)` (dist_index.hpp:88); each rank
scores only its own rows but validates pages for all rows.

## Work to remove

Dense FP32 score stores (4n bytes/row) and the unused byte mask (n/8 bytes/row).
Everything else in the first pass stays: the peak pass must still compute every
reachable score to emit true block maxima and to preserve sticky errors.

## Assumptions (each one is a guard gate, not a hope)

1. Single slot per call, so `table_fill_rows`'s copy of the slot table prefix
   into every row is redundant and the persistent table can be read at row
   index 0 (verified: k_table_fill copies src[0..stride) into each row).
2. All new chunks have m >= 9, so `query_tile` picks the 16-row v2 kernel. v2
   folds 0.25f into the query scale; the 4/8-row legacy kernel multiplies
   `(d*0.25f)*qs*ks`. Different association, so mixed families are not comparable.
3. Every reachable position is finite-checked in the peak pass, including
   losers, and again in the replay pass. Reachable -inf head groups must reject
   even when the total is finite (index.hip:335 `invalid |= !isfinite(sum[i])`).
4. The arena used for peaks + replay scores is the dead 128 MiB logit arena and
   a private launch is used, because `launch_index` rejects a maxima pointer
   overlapping `p.logits`.

## Conditional end-to-end opportunity

Per call, with C = 8*min(512, pin+1) replay candidates per row:
OLD-NEW bytes/row = 4n + ceil(n/8) + 4*cand - 2048 - 8C - 68*C - 2304*ceil(C/64).
At C = 4096 that is 4n + n/8 + 4*last_span - 444416, i.e. a byte break-even at
n ~= 108,700. a63 admitted n >= 65536, so the admitted band 65536..108700 is a
per-call byte regression of up to 178 kB/row. a63 also compared replay operand
bytes only against saved *stores*, never against the dense operand bytes it
keeps, which is why the aggregate looked safe.

## Counterargument

Bytes are not time. The replay's 68-byte key reads are scattered over the whole
n range with no 16-row sharing, while the peak pass streams them. A scatter
weight w on those reads moves the break-even to n ~= 176,000 at w=2 and beyond
the 409,647-token scenario at w=4. Nothing here measures w. The guard therefore
exposes w and reports the whole sensitivity instead of picking one.

## Minimal disproof

Differential tests of the compact selector against (a) a full dense top-512
ranking and (b) the pinned 513-shortlist path, on ties, both zeros, partial
blocks, unreachable positions, poisoned future positions, bad pages, non-finite
losers, page permutations and the 4097-key pin counterexample. Plus a
disaggregated per-call count run showing the guard's fallback path against the
original and against a63's unguarded replay.

## Exactness

The replay must reproduce the reference's key order (`score_key`), tie rule
(earlier position wins), ascending output, `-1` padding and sticky errors. Any
one changed ID or lost rejection fails the prototype.

## Independent validation

Read-only reviewers re-run `selector.py` and `counts.py` from this directory
and compare against their own blind selector. No self-approval.

## Future isolated hardware protocol

Interleave baseline / short-frames-only / replay-only / both, five runs each
after warmup, with per-call (not aggregate) p50/p99 and the per-call byte model
falsified against measured exposed time. Out of scope here.

## Retention and fallback

Every guard rejection returns the original path unchanged. No flag is flipped,
no fallback is silent: the decision carries its reasons.
