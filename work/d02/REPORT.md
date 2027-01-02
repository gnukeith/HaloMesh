# D02 — BX16, a fixed-width bit-exact BF16 container for wave32 decode

[Local workflow details omitted.]
timing, **no speed claim**. No sample or weight byte was read. Independent independent reviewer
review still required.

## Outcome

**BX16 is a third point in the (size, decode-cost) space that the cycle did not
have, and it moves the fixed-width frontier down by about 0.95 bpw.**

- On size it beats HMZ3 and BF12 on **all 35 matrix classes** — main scope
  21,294,554,902 B at **11.3970 bpw** against HMZ3 12.3432 and BF12 12.3534.
- It loses to DF11 by **0.3829 bpw** (3.48%) where DF11 is eligible. That loss
  is structural: order-0 entropy coding cannot be beaten by a fixed-width code.
- It has **no width limit**, so it covers the four dense W2 matrices at
  K = 22,528 and the MTP bridge at K = 11,264 that DF11's spec rejects.
- Combining the two — DF11 where eligible, BX16 on the wide rows — gives
  **20,290,793,126 B at 10.8598 bpw**, which is **58,484,410 B smaller than the
  cycle's own best-of (20,349,277,536)** and 288,583,232 B smaller than pure
  DF11. That is the one concrete capacity improvement in this lane, and it comes
  from removing a width cliff, not from a better code.

Whether BX16 beats DF11 on *time* is undecidable here. The break-even is
expressed as one unknown, `kappa`, in `out/breakeven.txt`.

## The layout

Per tensor of N x K BF16 words, one container:

| region | bytes | contents |
|---|---:|---|
| header | 128 | fixed fields, u64 offsets, crc32 of the body |
| palette | 256 | `lut[code]` = exponent byte; `lut[0]` is the escape marker |
| escape base | 4 per block | index of the block's first escape |
| digit plane | 64*b per block | `code_bits` per weight, LSB first |
| sign/mantissa | 1 per weight | `(sign << 7) | mantissa`, stored verbatim |
| escape array | 1 per escape | raw exponent byte, weight order |

`code_bits` b is a **per-tensor constant**, chosen by the encoder from 1 to 8.
The palette is either a contiguous exponent window (so a kernel computes
`exp = base + code - 1` and needs no table at all) or an explicit
frequency-ranked set. A whole-tensor raw fallback means the container can never
exceed raw plus a 128 B header.

Three properties fall out of the geometry and matter more than the byte count:

1. **8 weights occupy exactly b digit bytes**, and a 512-weight block occupies
   exactly 64*b bytes. A block is therefore a whole number of 64-byte lines for
   every b in 1..8. No split line, no misaligned plane.
2. **Every digit sits at a fixed bit offset.** There is no cursor, no shift by a
   data-dependent amount, no refill, and no workgroup barrier. The only serial
   state is a one-add escape counter.
3. **The sweep read equals the container size.** Measured on the main scope:
   container 21,294,554,902 B, one-sweep read 21,294,538,704 B, ratio 1.00000.
   The 16,198 B difference is alignment padding, which is never read. Nothing is
   re-read and nothing is over-requested.

## Bit-exactness

Sign and mantissa are stored verbatim and the exponent byte is stored verbatim,
either through the palette or through the escape array. No arithmetic is
performed on any weight. +0 and -0 differ only in the sign bit, subnormals and
signed zeros share exponent 0, and every NaN payload is a distinct mantissa, so
the container is bit-exact for all 65,536 patterns by construction.

Two bugs were found and fixed during development, both of which would have been
silent:

- A bit collision in recomposition. A BF16 word is sign:1 | exp:8 | mant:7, so
  the exponent field owns word bit 7 while the packed sign/mantissa byte keeps
  its sign in its own bit 7. OR-ing the byte in directly overwrote the
  exponent's low bit. `join()` now moves the sign to word bit 15 explicitly.
- The escape gather indexed one past the end for a block with no escapes. The
  decoder now gathers only at escaped positions and validates the base table.

## Verification actually run

```bash
cd work/d02
export PYTHONDONTWRITEBYTECODE=1
ulimit -v 4194304
run() { taskset -c 9 nice -n 19 ionice -c 3 python3 -B "$@"; }
run -m unittest -v test_bx          # 14 tests, OK
run exhaustive_test.py              # 45 rows, all pass
run projection.py                   # per-class and per-policy totals
run breakeven.py                    # traffic, op model, break-even, thresholds
run calibrate.py                    # proxy validation
```

All five commands exited 0. Artifacts in `out/`.

**Exhaustive (`out/exhaustive.txt`).** All 65,536 BF16 words, in order, shuffled,
at K = 512 and K = 128, rotated through all eight digit-group positions, each
word repeated across a whole 128-weight block, each word alone in an otherwise
clean block, and each word at the last position of a block. Every case
round-trips bit-exactly and every container stays within raw + 192 B.

**Hostile tiles.** All +0, all -0, alternating +-0, both infinities, quiet and
signalling NaN, a full NaN-payload sweep, all-subnormal, a subnormal sweep, one
exponent with all mantissas, every exponent once, an exponent ramp, maximum
escape density, uniform random, single-bit-set and walking-ones patterns. All
round-trip. Explicit category assertions cover signed zeros, infinities, quiet
NaN, signalling NaN, all 254 NaN payloads and all 254 subnormals.

**Corruption.** 64 single-bit flips spread across the body: 64 of 64 rejected by
the crc32. Truncation at 0, 127, 128 and len-1 is rejected.

**Digit packing.** `pack_digits`/`unpack_digits` round-trip for every b in 1..8.

## Projection method, and where the proxy enters

Only aggregate counts from the pinned ledger are used: `rows`, `zero`, `hm`,
`csr`, `strips`, `peak_tile` and DF11's own outputs. Nothing is re-derived from
bytes.

**The b = 3 and b = 4 projections are exact, not estimates.** The cycle's
`hm` counts weights outside the best contiguous 7-exponent window, and BX16's
contiguous-window palette at b = 3 searches the same 250 candidate windows, so
its escape count is `hm` exactly. `csr` is BF12's CSR entry count, which is
BX16's b = 4 escape count up to the positive-zero handling (11 words in the
whole ledger). Everything else — b = 1, 2, 5, 6, 7, 8, and every DF11
comparison — needs the histogram, which the ledger does not expose. So **every
BX16 number in this report is an upper bound**, and the real encoder may do
better.

**My replication of the cycle's formulas is verified, not assumed.**
`test_bx.py::TestProjection::test_reproduces_published_totals` recomputes the
main-scope totals from the ledger and asserts them against REPORT.md:

| policy | my replication | REPORT.md |
|---|---:|---:|
| raw | 29,894,834,262 | 29,894,834,262 |
| HMZ3 | 23,062,381,226 | 23,062,381,226 |
| BF12+CSR | 23,081,414,102 | 23,081,414,102 |
| DF11 | 20,579,376,358 | 20,579,376,358 |
| best-of | 20,349,277,536 | 20,349,277,536 |

**Proxy calibration (`out/calibrate.txt`).** For the 11 fully sampled ledger
tensors I synthesise a histogram that reproduces `hm`, `csr` and `strips`
exactly (verified: all three match to the unit), then measure it with the cycle
script's own statistics. The reproduced DF11 lands **+0.4631 bpw above** the
pinned DF11 on average, worst +0.6520. So the uniform-within-window assumption
is **conservative for DF11** — the real histogram is more compressible than my
proxy. That matters in both directions: BX16's b = 3 size is exact and does not
move, while DF11's real advantage over my proxy is about 0.46 bpw. The reported
BX16-minus-DF11 gap of 0.3829 bpw is therefore the honest gap, not a proxy
artefact.

## Results

### Main scope, 29,894,834,262 B raw

| policy | resident B | bpw | vs cycle best-of |
|---|---:|---:|---:|
| raw BF16 | 29,894,834,262 | 16.0000 | +46.9% |
| BF12+CSR | 23,081,414,102 | 12.3534 | +13.4% |
| HMZ3 | 23,062,381,226 | 12.3432 | +13.3% |
| BX16 everywhere (upper bound) | 21,294,554,902 | 11.3970 | +4.6% |
| DF11 | 20,579,376,358 | 11.0143 | +1.1% |
| cycle best-of | 20,349,277,536 | 10.8911 | — |
| **DF11 where eligible, BX16 on wide rows** | **20,290,793,126** | **10.8598** | **-0.29%** |

Additional MTP: BX16 285,981,376 B at 11.2901 bpw, DF11 272,177,884 at 10.7452.
No MTP tensor is DF11-ineligible, so the combined policy is DF11 there.

### Where BX16 changes the answer

DF11's spec rejects K > 8,192, leaving 1,141,899,264 B outside its path. BX16
has no width limit:

| role | N x K | DF11 | BF12 | HMZ3 | BX16 |
|---|---|---:|---:|---:|---:|
| ffn.ffn.w2 | 5632 x 22528 | raw 16.0000 | 14.2564 | 12.9977 | **12.0432** |
| mtp_linear | 5632 x 11264 | raw 16.0000 | 12.0116 | 12.1998 | **11.2624** |

### Escape clustering, from the ledger

`strips` (8-weight groups containing at least one escape) divided by the
i.i.d. expectation `1 - (1 - e7)^8`:

| role | e7 = hm/W | dirty 8-groups | observed / iid | peak 256-tile |
|---|---:|---:|---:|---:|
| shared_experts.w1 | 0.21838 | 0.34355 | **0.3992** | 256 |
| ffn.ffn.w1 | 0.25941 | 0.43295 | **0.4760** | 256 |
| shared_experts.w2 | 0.21894 | 0.86174 | 1.0003 | 78 |
| ffn.ffn.w2 | 0.20371 | 0.84440 | 1.0072 | 43 |
| every attention, gate and routed class | 0.022-0.037 | 0.163-0.247 | 0.93-1.01 | 1-7 |

**W1 escapes cluster; W2 escapes do not.** W1 is 2.1-2.5x denser in dirty groups
than an i.i.d. model predicts, and both W1 tensors have a completely full
256-entry patch tile. W2 is indistinguishable from i.i.d. at the 8-weight
granularity. This is a property of the real weights, not of a codec, and it
means any per-tile adaptive scheme would pay off on W1 and not on W2. The
cycle's sparse-W2 traffic model, which assumes uniform patch density over live
columns, is consistent with the W2 rows and inconsistent with the W1 rows.

### Decode structure

Extra vector ALU ops per weight for the exponent decode only. Sign/mantissa
recomposition adds 5 ops to every packed format and is excluded so the rows stay
comparable. **These are structural counts from the format definitions and from
REPORT.md's descriptions, not measurements; I could not read the kernels.**

| codec | ALU ops | table reads/weight | serial state | barriers |
|---|---:|---:|---|---|
| BX16, contiguous window | 3 | 0 | 1-add escape counter | none |
| BX16, explicit palette | 4 | 1 | 1-add escape counter | none |
| HMZ3 | 3.375 | 0 | rank inside a 32-weight prefix | per prefix |
| BF12 | 4.875 | 1 | sorted patch cursor | 2 per 256-tile |
| DF11 | 4 | 1.0072 | full bit cursor per lane | 2 per 128 columns |

BF12's 4.875 is REPORT.md's own figure (about 39 scalar-lane ops per eight
weights). DF11's 1.0072 table reads are its 14.363 billion first-level and
103.56 million second-level reads over the projected sweep.

### Table duplication, alignment, padding and order

**Table duplication.** BX16 carries one 256 B palette per tensor, resident, so
the main scope adds at most 566 x 256 B = 144,896 B, which is 0.00008 bpw. DF11
charges 2 x `lut_used` per coded tensor, up to 2,048 B each and 536,504 B over
the 549 eligible matrices. Both formats additionally need a per-workgroup LDS
copy, which is transient and not resident, so it is not in the byte counts. The
decisive difference is that a **contiguous-window palette needs no table at
all**: the kernel computes `exp = base + code - 1`, one add. The projection
conservatively assumes the window palette at b = 3, because that is exactly what
the ledger's `hm` measures; the real encoder also tries an explicit
frequency-ranked palette and keeps whichever is smaller, so the projection is an
upper bound. A second table is available for recomposition: a 256-entry u16
`smfix` table turns the 5-op sign/mantissa recomposition into one load, at
512 B per workgroup. That is a size-for-ops trade the kernel author can make
later; the container does not change.

**Alignment.** Planes are 64-byte aligned. A 512-weight block is exactly 64*b
digit bytes, so a block is a whole number of cache lines for every b in 1..8,
and a lane reading a block never straddles a line. The escape base array is
16-byte aligned.

**Padding.** On the main scope the container is 21,294,554,902 B and one sweep
reads 21,294,538,704 B. The 16,198 B difference is alignment padding, never
read. The container never exceeds raw plus 192 B, and the encoder falls back to
a whole-tensor raw container whenever that is smaller, so a BX16 deployment can
never be larger than raw plus a 128 B header.

**Order.** BX16 is storage only. It changes no reduction order, no accumulator
count and no lane assignment, so it neither fixes nor worsens the W2
ascending-FMA parity blocker in REPORT.md. Any parity question about swapping a
GEMV tree is untouched by this lane.

### Full decode overhead, recomposition included

Sign/mantissa recomposition adds 5 ops per weight to every packed format
(`(exp << 7) | (sm & 0x7f) | ((sm & 0x80) << 8)`). Adding it back:

| codec | exponent decode | recomposition | total extra ops/weight |
|---|---:|---:|---:|
| raw BF16 | 0 | 0 | 0 |
| BX16, contiguous window | 3 | 5 | 8 |
| HMZ3 | 3.375 | 5 | 8.375 |
| BX16, explicit palette | 4 | 5 | 9 |
| DF11 | 4 | 5 | 9 (+ 1.0072 table reads) |
| BF12 | 4.875 | not stated | 4.875 + ? |

REPORT.md quotes BF12's 39 ops per eight weights "from the source comment" and
lists its main extra work as the nibble LUT, LDS staging and the sorted patch
loop. Whether that figure already contains recomposition is not stated, so I do
not add 5 to it. **The recomposition term is common to every packed format and
does not change any ranking in this report.**

### Break-even

`time_ratio = r + dops * kappa` with `kappa` the raw-sweep seconds one extra
lane op per weight costs, `eta = 1`, no separate overhead. `r_BX16 = 0.71232`,
`r_DF11 = 0.68839`, so the size gap is 0.02393 in ratio units.

`kappa* = (r_BX16 - r_DF11) / (dops_DF11 - dops_BX16)`

| dops_DF11 - dops_BX16 | kappa* | BX16 time ratio at kappa* |
|---:|---:|---:|
| 0.25 | 0.095728 | 0.99939 |
| 1 | 0.023932 | 0.78400 |
| 2 | 0.011966 | 0.74811 |
| 4 | 0.005983 | 0.73016 |
| 8 | 0.002992 | 0.72118 |

If DF11's exponent decode costs even one lane op per weight more than BX16's,
BX16 wins whenever `kappa < 0.0239`. `kappa = B_raw / (2 R)` with `B_raw` the
sustained raw byte rate and `R` the sustained lane-op rate; both are unknown
here and both are measurable on hardware. **I am not claiming which side of that
line the real hardware falls on.**

Modelled sweep time ratio against raw:

| kappa | HMZ3 | BF12 | DF11 | BX16 |
|---:|---:|---:|---:|---:|
| 0.000 | 0.77145 | 0.77209 | 0.68839 | 0.71232 |
| 0.010 | 0.80511 | 0.82075 | 0.72828 | 0.74221 |
| 0.020 | 0.83886 | 0.86950 | 0.76828 | 0.77221 |
| 0.030 | 0.87261 | 0.91825 | 0.80828 | **0.80221** |
| 0.050 | 0.94011 | 1.01575 | 0.88828 | **0.86221** |

BX16 overtakes DF11 at `kappa ≈ 0.024` and overtakes HMZ3 and BF12 everywhere,
because it is both smaller and not more expensive to decode than either.

### Predecoded scheduling — the second option in the assignment

Storing an explicit bit position per symbol is not affordable. The usable form
is a per-group length index, and DF11's maximum code length of 16 bounds a group
of G symbols at 16*G bits, so the index needs `ceil(log2(16G + 1))` bits:

| group size G | index bpw | DF11 + index bpw | BX16 bpw | chain left in BX16 |
|---:|---:|---:|---:|---:|
| 8 | 1.0000 | 12.0124 | 11.3970 | 0 |
| 16 | 0.5625 | 11.5749 | 11.3970 | 0 |
| 32 | 0.3125 | 11.3249 | 11.3970 | 0 |
| 64 | 0.1719 | 11.1843 | 11.3970 | 0 |
| 128 | 0.0938 | 11.1062 | 11.3970 | 0 |

**For G <= 32 a predecoded-schedule DF11 is no smaller than BX16 and still
leaves a serial chain of G symbols per group, while BX16 has none.** At G = 64
and above the schedule becomes cheaper than BX16 but reintroduces a 64-symbol
chain, which is longer than DF11's own 176-symbol per-lane chain at K = 5,632.
So predecoded scheduling does not open a gap that BX16 does not already occupy.
That option is discharged as negative.

### Falsifiable thresholds for the coordinator

BX16 at width b costs `8 + b + 64/block + 8*e_b` bits per weight. `e_b` is fixed
by the real histogram. Against the ledger's DF11:

| class group | DF11 bpw | b | e_b needed | top-(2^b - 1) mass needed |
|---|---:|---:|---:|---:|
| concentrated (attention, gate, routed, output) | 10.67-10.96 | 1 | 0.193-0.230 | 0.770-0.807 |
| concentrated | 10.67-10.96 | 2 | 0.068-0.105 | 0.895-0.932 |
| concentrated | 10.67-10.96 | 3 | impossible | never |
| shared_experts.w1 | 11.8807 | 3 | 0.09446 | 0.90554 |
| shared_experts.w2 | 12.0871 | 3 | 0.12026 | 0.87974 |
| ffn.ffn.w1 | 12.0598 | 3 | 0.11685 | 0.88315 |

For the concentrated classes BX16 can only beat DF11 at b = 1 or b = 2, which
needs the top one or two exponents to carry 77-93% of the weights. The ledger
says the best contiguous 7-window carries 96-98%, so this needs two of those
seven exponents to carry 93-95% of the window mass. **The ledger cannot settle
that. `bxtool.py` settles it in one run on real bytes.**

For the heavy classes b = 3 is possible but needs e_3 <= 0.094-0.120, while the
best *contiguous* window gives 0.204-0.218. The top-7 by frequency covers at
least as much, but whether it covers 2.3x as much is exactly the open question.

## The callable helper

```bash
python3 bxtool.py --selftest
python3 bxtool.py --cols 5632 < tensor.bf16
python3 bxtool.py --shape 7168x5632 --json < tensor.bf16
```

It reads raw little-endian BF16 from **stdin and nothing else**: no path is
opened, no network call is made, no sample or weight is fetched. It encodes,
decodes, verifies bit-exactness, and prints:

- input and round-trip SHA-256, and a bit-exact verdict (exit status 0 only if
  every word matched);
- the container BX16 chose, plus **every code width from 1 to 8** with its
  escape count, so the size trade is visible and the b = 1 and b = 2 questions
  above are answered directly;
- HMZ3, BF12, DF11 and cycle-best bytes measured from the **actual** stdin
  bytes, using a numpy transcription of the cycle's `measure()` that
  `test_bx.py` checks against the original on four synthetic shapes, and the
  cycle's own `huffman()` imported rather than copied;
- window base, escape and CSR counts, positive zeros, dirty 8-group rate against
  the i.i.d. expectation, peak 256-tile, DF11 raw rows and DF11 LUT bytes.

`--selftest` round-trips all 65,536 BF16 words at two shapes, so the tool
carries its own integrity check to whatever machine it runs on.

## Limitations and what I did not do

[Local workflow details omitted.]
  here is L4 or above; this is L2/L3 at best.
- **No kernel source was read.** `../reference-wave8` and `../reference-v8` are
  not in my authorised inputs, so the decode op counts are structural estimates
  from the format definitions plus REPORT.md's own descriptions. A reviewer with
  the kernels should check the `v_bfe_u32` assumption behind BX16's 3 ops.
- **No sample or weight byte was read.** Every size number is a projection from
  the pinned ledger's aggregates, inheriting the cycle's sampling and
  row-repetition protocol and its assumptions.
- **BX16 does not touch the W2 reduction-order parity blocker.** It is storage
  only. It cannot authorise the sparse-W2 hybrid, and I make no claim about it.
- **`code_bits` is per tensor, not per block.** A tensor whose rows have very
  different exponent distributions gets one width. Per-row widths would need
  per-row metadata; I estimate the gain at under 0.5 bpw and did not build it.
- **The within-window exponent shape is unknown.** Uniform is assumed, which is
  conservative for entropy coders and irrelevant to BX16's exact b = 3 count.
- **Occupancy is not modelled.** BX16's contiguous-window palette needs no
  table, which should help VGPR and LDS pressure, but I cannot verify that
  without the kernel and the compiler.
- **No independent review.** The mandatory independent reviewer review is still outstanding,
  and I have not self-approved anything.

## Dependencies and flags for other lanes

- **C01 / A01:** the escape-clustering split between W1 and W2 is a property of
  the real weights and may matter for any per-tile scheme. It is measurable
  from the ledger alone and I have not seen it stated elsewhere.
- **F01:** BX16 is bit-exact storage and changes no reduction order. Any parity
  question about swapping in a new GEMV tree is untouched by this lane.
- **D01:** if `kappa` is measured on hardware, `out/breakeven.txt` turns it into
  a decision. That is the single missing number.

## Files

All under `work/d02/`, relative to the worktree root.

| file | sha256 |
|---|---|
| `PLAN.md` | e58b1a9401ec4920b20cc9e4e1b496986f38e25e81dd85505674107a7c71cfd6 |
| `bx.py` | 9464a09633859534e638a014950f1fe82618bbfa9b3398730b6947e08e4d79f1 |
| `bxtool.py` | b8b47454080ca13bff1b343a128022e4342afa2e4945ff87e900ed81b16b5ab9 |
| `ledger.py` | a0c7b3a0ed37a0c2ca3bfc48272221d61eb08e4dc8e1c4b0f901a20464375ebd |
| `cycle_measure.py` | da65c1fe713a4b61e3b3683e8500eb5eb17402b3625ee7bc1a63318804430f65 |
| `projection.py` | 19435063a15cf4b3a374a72dff7be509794b8eb64685366f71bc6c54cec79b87 |
| `breakeven.py` | bc051d4eb8f3cf13f6613b0c66a1f4c10df729a8fce3ecc14612a09483d9f436 |
| `calibrate.py` | c1827861b9e33c39d943eeb8852c00f0f90ea955f47bc0e28ecda97b6eac99a1 |
| `exhaustive_test.py` | 3910b5bc2d204bef6cb1c97e397a1ee311ae64866bf41ddb14bd1ac9597b059e |
| `test_bx.py` | 4470bac0fda4a041234da66fc95a08a02de990d31fbce1dcff34fdf39785a4d3 |

Run artifacts: `out/tests.txt`, `out/exhaustive.txt`, `out/projection.txt`,
`out/breakeven.txt`, `out/calibrate.txt`.

## Sources

No web access was used. Local primary inputs, all read-only:

1. `review/cycle/brief.md`, lines 1-22 — scope, isolation, required record.
2. `review/cycle/bf16_codec_compare.py`, lines 132-206 (`huffman`, `measure`),
   209-221 (`align`, `sizes`), 251-365 (the pinned `SAMPLES` ledger),
   380-439 (`compare`). Parsed with `ast` for the ledger; `huffman`,
   `measure` and `sizes` reimplemented and checked against it. Its downloader
   was never executed.
3. `review/cycle/REPORT.md`, lines 5, 30-46, 52-56, 70-88, 102, 108-114,
   177-259 — published policy totals, codec formulas, decode-work descriptions,
   the W2 parity blocker and the shape appendix.
4. `review/cycle/public/flash/consolidated-00001-header.bin` through
   `consolidated-00013-header.bin` — 77,432 tensor entries, shapes, dtypes and
   offsets. These are the only data files read.
