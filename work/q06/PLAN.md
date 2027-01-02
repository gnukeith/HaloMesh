# q06 — share decoded weight staging across chain entries

Inputs (read-only): `review/cycle/pinned/q05` (manifest sha256
`903d77ad6eec8eb99d66e042151e19eba9c8bd7a15ba8882b2dda7128cea9ded`, verified).
Only `base/` (stock) and `candidate/` (q05) of that pin. No other source, no
[Local workflow details omitted.]
Writes only under `work/q06/`.

## 1. Current full path and cost (measured from source, not from traffic)

Path per grouped projection launch: `grouped_schedule` (CSR validation, tile
prefix, chain-head stamp) -> `grouped_quant` -> `grouped_project` ->
`grouped_tile` per CTA. Inside `grouped_tile` the K loop runs
`ceil(blocks/depth)` steps; `depth = WeightPanel<Shared,loaders>::depth`
(4 routed, 2 shared) and `blocks = (First ? k : hidden)/32`.

Stock (base) per tile per K step, per thread:
packed fetch `projections` x 16 B, decode+stage `projections` x `loads`
(`loads = 1` at bn 64 / 256 threads), activation load+stage `depth`,
2 LDS barriers, `p.jobs` lookup hoisted outside the K loop.

q05 (candidate) keeps one packed fetch per K step for a 2-tile chain, but:
* re-decodes and re-stages the identical panel for the second chain entry
  (`stage_plane` runs inside the per-entry body), and
* moves the `p.jobs[tile.begin + row] / 6` lookup into the K loop, so it
  repeats once per (K step, chain entry) instead of once per tile. This also
  regresses the compact path, whose chain length is 1.

Chain validity is metadata-only: `chain_head`/`chain_length` guarantee every
tile of an expert belongs to exactly one chain, no chain crosses an expert,
and a chain never runs past the tile count.

## 2. Work to remove

1. Decode + LDS staging of the panel once per K step instead of once per
   (K step, chain entry), for every instantiation where the panel is not
   phased. The staged bytes are a pure function of
   (expert, projection, K step, column block) and never of the chain entry, so
   sharing is exact, not approximate.
2. The K-loop `p.jobs` lookup, hoisted back to once per chain entry, for all
   instantiations including the phased panel and the compact path.

## 3. Assumptions

* `stage_plane`/`fetch_plane` stay free of chain-entry symbols. The counter
  asserts this against the source text; it is the load-bearing assumption.
* The barriers around the shared panel remain sufficient: one retire barrier
  before the next K step's staging, one publish barrier after each entry's
  activation staging. `sync_lds()` is a workgroup LDS barrier, so a
  single-wave conservative event model over-approximates any real hazard.
* `src` fits 32 bits (`src < 7*m + 64`, `m <= 65535` from
  `hm_moe_grouped_scratch_bytes`), so the hoisted array costs 2 VGPRs, not 4.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity is bounded by the duplicated decode/stage work, i.e. it is a
work-count reduction inside one kernel, not a tier removal: at chain length 2
it removes 2 of 4 `stage_plane` calls per K step (2 of 6 staging ops
including activations) and 1 of 2 packed fetches per tile, plus
`steps - 1` job lookups per tile. It cannot reach 3x by itself, and no
incoming traffic or hardware number is claimed here.

Counterargument, and the reason the phased panel is left alone: with one panel
aliased for W1 then W3, sharing across entries forces the activations to be
re-staged per (phase, entry). At chain length 2 that is 2 panel stagings + 4
activation stagings against q05's 4 + 2 — identical staging count, plus 4 extra
barriers and 40 extra VGPRs to keep both entries' activation registers live
(or 8 extra global loads to reload them). Count-neutral, so it is not
profitable without a measurement this task cannot make. The doubled-LDS
alternative (two activation tiles) drops 3 resident groups to 2 and is
rejected for the same reason.

## 5. Minimal disproof

A source-bound counter that parses `grouped_tile` in stock, q05, q06 and an
intentionally faulty q06, expands lambda calls, and reports per tile:
metadata records, packed fetches, decode+stage ops, K-loop job lookups and
barriers. It must fail if q06 is not strictly below q05 on staging and lookups,
if the compact path is not identical to stock, or if the faulty variant's
missing retire barrier is not reported as an LDS write-after-read hazard.

## 6. Exactness

No change to weights, formats, scales, or the per-entry accumulation order:
`accumulate<C, Plane>` keeps the stock K order, the K32 rounding and the
`sx`/`sw` product order. Rejects stay idempotent. The only arithmetic-visible
difference is that identical work is done once instead of twice.

## 7. Independent validation

Host controls under `work/q06/tests`: the source-bound counter plus a host
build of the real `grouped.hpp` chain metadata invariants (every tile in
exactly one chain, chains never cross experts or overrun). Coordinator
cross-compiles the patch; no self-approval.

## 8. Future isolated hardware protocol

Same shapes as the archived client runs, three ranks, K3, fixed power profile,
A/B interleaved stock vs q05 vs q06, >= 5 measured runs, gate on
prefill tok/s, TTFT and decode tok/s with `correct: true`; report the phased
Rows=64 routed first projection separately, since it is unchanged.

## 9. Retention and fallback

`Chain` stays a template parameter and the compact path stays at 1, so
chain length 1 reduces to the stock shape. If a hardware run shows the shared
staging is not faster, the single `if constexpr (C == 0)` guard around the
shared staging is the whole fallback: delete it and the kernel returns to
per-entry staging with the job-lookup hoist still in place.
