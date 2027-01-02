# D02 plan — a third BF16 storage point for gfx1151

[Local workflow details omitted.]
Authorized inputs read: `review/cycle/brief.md`, `review/cycle/bf16_codec_compare.py`
(pinned ledger + size formulas only; its downloader is never executed),
`review/cycle/REPORT.md`, `review/cycle/public/flash/consolidated-*-header.bin`.
Not read: `../reference-wave8`, `../reference-v8`, any sample or weight file, any
other `cycle/public/*` file. That is the isolation boundary the assignment names.

## Current full path / cost

Resident main scope 29,894,834,262 B BF16. REPORT.md projects, per tensor:

| Layout | Main bpw | Decode shape |
|---|---:|---|
| raw | 16.0000 | none |
| HMZ3 | 12.3432 | 3-bit window code + 1 escape byte, 2 popcounts per 8 weights |
| BF12+CSR | 12.3534 | 4-bit nibble + 32-bit CSR entry, sorted cursor per tile |
| DF11 | 11.0143 (549 matrices) | per-symbol Huffman, serial bit cursor, K <= 8192 only |
| best-of | 10.8911 | mixes the above |

DF11 is the only layout below 12 bpw, and it is the only one whose decode is a
serial variable-length cursor. REPORT.md already frames the question correctly:
DF11 needs 90.52% of fixed-selection bandwidth at equal extra time, i.e. it wins
only if its unhidden decode time `a` stays under about 31% of a raw sweep.
So the open question is not "which is smaller" — it is **which point in
(size, decode-cost) space is actually reachable**, and DF11 currently has no
fixed-width competitor between 12.0 and 10.7 bpw.

## Work to remove

1. The 12 bpw floor of the fixed-width family. BF12 spends 4 bits on a
   15-exponent palette and 32 bits per CSR entry. HMZ3 spends 3 bits on a
   contiguous 7-window plus 1 byte per escape plus 0.5 byte per 32 weights of
   prefix. Neither asks whether a *different* digit width per tensor, with a
   cheaper escape channel, lands lower.
2. The K <= 8192 cliff. DF11 leaves 1,141,899,264 B (four dense W2 at K=22528
   plus the MTP bridge at K=11264) outside its path, which is why "best" is a
   patchwork. A fixed-width layout has no width limit.
3. BF12's positive-zero special case (code 15 with an empty entry). Exponent 0
   is an ordinary exponent; +0, -0 and subnormals differ only in sign and
   mantissa, which live in the other plane. Removing the special case removes a
   whole class of exactness bugs.

## Assumptions

- A1. The pinned ledger's `hm` (weights outside the best contiguous 7-exponent
  window) and `csr` (BF12 CSR entries, i.e. weights outside the top-15
  exponents) are exact counts for the sampled rows, and the sampled rows are
  repeated an integral number of times to N exactly as REPORT.md does. I use
  the ledger only through these aggregates; I never re-derive it from bytes.
- A2. DF11's measured per-tensor bpw is a usable stand-in for order-0 exponent
  entropy, because a length-limited Huffman code is within a few hundredths of
  a bit of entropy on these histograms. This is a proxy, labelled as one.
- A3. Nothing here changes a reduction order. A storage layout cannot fix the
  W2 ascending-FMA parity blocker in REPORT.md, and I do not claim it does.
- A4. Candidate widths in the flash headers are all multiples of 512, so a
  512-weight block tiles every candidate matrix. Verified in `shapes.md`.

## Conditional end-to-end opportunity

If a fixed-width layout reaches about 11.25 bpw on the concentrated tensors
(74% of main bytes) at BF12-like decode cost, and about 12.8 bpw on the
heavy-tailed tensors (26%), the projected main total is roughly 21 GB with a
*uniform* codec, no width cliff and no second code path. Against "best"
(20.349 GB, DF11 + patchwork) that is a size loss of about 3-4%; against
fixed-selection (22.735 GB) it is a size win of about 7%. Whether it beats
DF11 overall depends entirely on DF11's unhidden `a`, which I cannot measure
on CPU. **I am not claiming a speedup.**

## Counterargument

Order-0 entropy coding is optimal for an i.i.d. exponent field, so DF11 cannot
be beaten on size by any order-0 scheme. A fixed-width layout must lose. The
honest version of this lane is therefore: *quantify the loss precisely, and
quantify the decode-cost credit precisely, so the break-even can be evaluated
later on hardware.* A design that claimed to beat DF11 on size would be wrong.

## Minimal disproof

Build the encoder and decoder, round-trip all 65,536 BF16 words and a set of
hostile tiles, and check that no container exceeds raw + 128 B. If any single
word fails to round-trip, or any hostile tile expands past raw, the layout is
dead. If the projected bpw on the ledger does not beat 12.0 on the concentrated
tensors, the lane has no size contribution and I report that.

## Exactness

Bit-exact for every 16-bit pattern, including +0/-0, all subnormals, both
infinities, and every NaN payload (quiet and signalling). No arithmetic is
performed on the weights. The sign+mantissa byte is stored verbatim; the
exponent byte is stored verbatim, either through the palette or through the
escape array. No re-quantisation, no precision change, no weight modification.

## Independent validation

The coordinator holds the authorized samples and will run `bxtool.py` on them
by piping bytes into stdin. The tool re-derives everything from stdin alone,
never opens a path, and prints a size table plus round-trip SHA-256. My own
checks are synthetic only: exhaustive words, hostile tiles, and ledger-derived
projections. I have no sample bytes, so my projections are proxies.

## Future isolated hardware protocol (not run here)

On a dev machine with the real kernels: build matched raw / BX / DF11 GEMV
reduction trees on identical shapes, run greedy parity first, then measure
TTFT, solo and concurrent decode, slowest stream, p99 ITL, and cold prefill.
Only a matched build plus exact parity qualifies anything. Pre-deploy review
gate in `ops/AGENTS.md` applies unchanged.

## Retention and fallback

BX is a container, not an engine edit. Fallback at any time is raw BF16: the
encoder emits raw mode per tensor whenever that is smaller, so a BX deployment
can never be larger than raw plus a 128 B header. If BX loses on hardware, keep
DF11/BF12 and delete `work/d02`; nothing in `kernels/` or `control-plane/`
depends on it.
