# D176 report: routed W2 group-split bitwise challenge

## Decision

The real 7168 -> 1536 routed MXFP4 W2 has 224 input groups of 32 elements
(`7168 / 32`). A per-expert three-rank group split is 75/75/74 groups at
offsets 0/75/150, the same G dimensions a139 tested. This split is not what the
M loader currently implements: M assigns whole experts to ranks and explicitly
refuses to split a scale tensor along its block axis.

Adding the three rank partial outputs is **not** bitwise equal to a canonical
unsplit reduction in general. Two minimal reachable counterexamples were built
and asserted:

- **FP32 partial addition (W1, 3 active groups)**: both canonical references
  give `0x3F808000`; every rank addition order gives `0x3F808001`. The final
  BF16 differs (`0x3F80` vs `0x3F81`). If rank partials are rounded to BF16
  before the rank sum, this witness is masked.
- **BF16 rank-boundary rounding (W2, 2 active groups)**: canonical FP32
  `0x3F810000` casts once to BF16 `0x3F81`; casting rank partials to BF16
  before rank addition gives `0x3F80`. This holds even if the all-reduce sums
  BF16 inputs internally in FP32 and casts once at the end.

Within-rank sparse skipping versus dense native-code execution is bitwise equal
in a139 arithmetic for all valid finite inputs. Zero-filling dead weight codes
is a different operation and fails at signed zero when `preserve_zero` is true
(native dead code 8 is `-0.0`).

No user-visible logits, greedy tokens, sampled tokens, or hardware speed were
measured. Native published GEMM accumulation order and all-reduce order are not
defined by the supplied source.

## Source derivation

- `params.json:44,48,50,53`: 512 experts, top-10 routed plus one shared,
  `expert_hidden_dim=7168`, `expert_latent_dim=1536`,
  `experts_fake_quant="mxfp4"`.
- `official-mxfp4_routed_experts.txt:89-94,151,171,306,319`: packed MXFP4 W2
  is `(E, 1536, 3584)` uint8 plus linear E8M0 scale `(E, 1536, 224)`; one scale
  per 32 unpacked elements (`weight_block_size=[1,32]`). CuTe transport changes
  scale layout and zero-pads smaller shards only. Accumulation order is absent.
- `vllm-ocp_mx_routed_dequant.txt:91-138`: E2M1 code 8 is `-0.0`; scale byte 0
  is `2^-127`, bytes 1..254 are `2^(s-127)`, byte 255 is `+inf`.
- `e09/kernels/runtime/src/hm_ml5/hm_ml5_loader.cpp:450-466,1063-1127`:
  routed W2 weight and scale have `OWN_EXPERT_SPLIT` by expert id. For three
  ranks, 512 experts split 171/171/170 by the loader's balanced rule. Every
  tensor of one expert must land on the same rank.
- `hm_ml5_loader.cpp:861-864,1238`: column splitting of `w2.weight_scale` is
  refused because E8M0 blocks cover 32 unpacked elements. No group-aligned W2
  split exists in this loader.
- Applying the loader-style balanced split `base + (r < rem)` to 224 group
  units gives `224/3 = 74 rem 2`, hence 75/75/74. This is a derivation for a
  proposed group split, not a claim that M or native vLLM implements it.
- `reference-readme.txt:191,203`: documented Flash tensor-parallel sizes are
  2/4/8, not 3. Native 3-rank W2 sharding is not specified in the packet.
- `compare-v1/a139/w2.hip:20-75,77-89`: a139 owns groups `g mod 8` per wave,
  four FMA chains per group, then `(v * asc) * ws`, then lane tree
  `((v0+v2)+(v1+v3))` where `v[i]=L[i]+L[i+4]`. a139 writes FP32 `y`.
- `compare-v1/d142/REPORT.md` and `native_oracle.py:466-506`: native GEMM
  accumulation, TP all-reduce rounding/order, and backend internals are
  unresolved. d142's sequential dequant-plus-FMA oracle is an explicit oracle
  contract, not a claimed native order.
- `official-moe.txt:421-453`: routed output goes through
  `tensor_model_parallel_all_reduce` only when not already reduced, then
  `routed_expert_norm` and `routed_expert_up_proj`, separately from shared
  experts. The BF16 tensor exposed to all-reduce makes rank-boundary BF16
  rounding a live model, not a hypothetical.

## Arithmetic model and equality condition

For one output row and group `g`, let `t_g` be the a139 group term: E2M1
weights, four FP32 FMA chains, four-way FP32 tree, `(v * asc_g) * ws_g` with
RNE and denormals enabled. All group encodings used by the witnesses are valid
E2M1 nibbles, valid E8M0 scale bytes 0..254, positive power-of-two activation
scales, and finite activations with inactive magnitudes zero.

Two canonical unsplit references were tested:

- `R_wave`: one a139 kernel over all 224 groups, lanes `g mod 8`, each lane
  accumulates its groups in ascending order from `+0`, then the a139 finish
  tree.
- `R_seq`: one FP32 accumulator over groups 0..223 in ascending order.

The a139 finish tree pairs lanes by congruence mod 4, then by parity, then
combines both halves. A uniform lane-label shift `w -> (w+k) mod 8` preserves
those congruence relations, so a rank-local kernel using local indices
`l mod 8` computes the same local expression as an offset-aware kernel using
global `g mod 8`. That lemma was checked on witnesses and random grids. The
cross-rank mismatch therefore comes from compressing each rank's terms into a
rank partial before the cross-rank add, not from a lane-label shift.

### When equality holds

For any fixed input, the rank result equals the canonical result iff the final
FP32 bit patterns (and, if applicable, final BF16 bits after the single native
cast) match. General guarantees:

1. **Zero live group terms**: all trees give `+0`; equal.
2. **One live group term**: all trees give the same term or `+0` after a zero
   add; equal, including rank-boundary BF16 cast because there is only one
   nonzero BF16 partial.
3. **FP32 partial combine, two live group terms**: every binary addition tree
   over two finite terms computes the same single addition `RN(t1+t2)`; zeros
   are neutral except signed-zero cases, and a139 lane sums start at `+0` so
   output cannot become `-0`. Thus equal.
4. **FP32 partial combine, three or more live terms**: no universal equality.
   Different binary tree shapes can differ by at least one FP32 ULP; W1 is a
   reachable 3-term witness. This lower bound is proved by the two-term tree
   collapse and exercised by 3024 bounded pair placements plus all single-term
   placements.
5. **BF16 rank-boundary model, two live terms in different ranks**: double
   rounding can differ (W2). Two terms in the same rank are equal because the
   local FP32 tree is the only addition before the BF16 cast. One live term is
   still equal. So the minimal BF16-boundary counterexample has 2 live groups.
6. **Exact arithmetic suffices**: if every intermediate addition is exact in the
   participating format (for example values on a common binary grid whose total
   span fits the significand), all trees agree. The witnesses deliberately sit
   on rounding boundaries.
7. **Only one active rank**: its local tree equals the corresponding canonical
   tree over those terms (translation-invariance lemma), and adding `+0` rank
   outputs is bitwise neutral. Equal.

If `R_wave` and `R_seq` themselves differ on an input, no single rank protocol
can equal both. W3 demonstrates this with all three ranks active.

### Within-rank sparse versus dense

In a139, sparse mode skips a dead column only while `preserve_zero` is false.
While it is false, the FMA accumulator is either nonzero or `+0`, never `-0`:
a live tiny input below `25 << 23` sets `preserve_zero` before the skip check,
and non-tiny FP32 FMA inputs cannot round a nonzero sum below the minimum
subnormal grid. A dead column has `x=±0`; dense native execution therefore
leaves a nonzero or `+0` accumulator unchanged. Once `preserve_zero` is true,
sparse executes every later dead column with native weight codes, exactly like
dense. Hence sparse skip and dense native-code execution are bitwise equal for
all valid inputs.

Zero-filling dead codes is not equivalent. With an exact minimum-subnormal live
input `-2^-149`, code 1 (`+0.5`), and all later dead codes set to native code 8
(`-0.0`), both native dense and native sparse end at `-0.0` (`0x80000000`);
zero-filling dead codes gives `+0.0` (`0x00000000`). This is the a139 signed
zero mutation, correctly distinguished from sparse skipping. Native MXFP8
activation profile reachability of the tiny input remains a separate quant-kernel
question.

## Minimal counterexample vectors

`vector.json` contains compact recipes and expected bits. The code computes
terms from raw codes, scales, and activations, not from pre-baked terms.
Only row 0 is active; rows 1..1535 are all zero. Defaults for inactive groups:
code bytes `0x00`, activation bits `0x00000000`, weight scale 127, activation
scale `0x3F800000`, mask 0.

### W1: FP32-partial 3-group witness

Active groups for row 0:

| group | rank | recipe | term bits | value |
|---:|---:|---|---|---|
| 0 | 0 | A: mask `0x15`, bytes `02 01 01 ...`, `x0=1`, `x2=x4=2^-8`, ws 127 | `0x3F808000` | `1 + 2^-8` |
| 76 | 1 | B: mask `1`, byte `01`, `x0=1`, ws 104 | `0x33800000` | `2^-24` |
| 82 | 1 | B: same as group 76 | `0x33800000` | `2^-24` |

Lanes: g0 -> lane 0 = `a`, g76 -> lane 4 = `b`, g82 -> lane 2 = `c`.

- `R_wave`: `v0=RN(a+b)=a` (a has even LSB, tie down), `v2=c`,
  `z=RN(a+c)=a` -> `0x3F808000`.
- `R_seq`: g0 `a`, then g76 `b` -> `0x3F808000`, then g82 `c` ->
  `0x3F808000`.
- Rank partials: y0=`a` (`0x3F808000`), y1=RN(b+c)=`2^-23` (`0x34000000`),
  y2=`+0`. Every rank addition order gives `RN(a+2^-23)=0x3F808001`.
- BF16: canonical `0x3F80`; FP32 rank sum `0x3F81`; BF16 partials sum
  `0x3F80` (masked by BF16 rank-boundary rounding).

### W2: BF16-boundary 2-group witness

Active groups for row 0:

| group | rank | recipe | term bits | value |
|---:|---:|---|---|---|
| 0 | 0 | A (same recipe as W1) | `0x3F808000` | `1 + 2^-8` |
| 76 | 1 | C: mask `1`, byte `01`, `x0=1`, ws 120 | `0x3B800000` | `2^-8` |

- `R_wave` and `R_seq`: `RN((1+2^-8)+2^-8)=0x3F810000`.
- Rank partials: y0=`0x3F808000`, y1=`0x3B800000`, y2=`+0`.
- FP32 rank sum: `0x3F810000`, equal to canonical FP32.
- BF16 partials: `bf16(y0)=0x3F80` (tie to even), `bf16(y1)=0x3B80`;
  BF16 rank sum = `0x3F80`; canonical cast = `0x3F81`.

### W3: all three ranks active, canonical schedule dependence

Active groups: g2 -> A (`0x3F808000`), g80 -> B (`0x33800000`), g156 -> B.

- `R_wave`: lanes L0=`b`, L4=`c`, L2=`a`; `v0=2^-23`, `z=a+2^-23`
  -> `0x3F808001`.
- `R_seq`: g2 `a`, g80 `b` -> `a`, g156 `c` -> `a` -> `0x3F808000`.
- Rank partials are the three terms. Rank order `(y0+y1)+y2` gives
  `0x3F808000`; order `(y1+y2)+y0` gives `0x3F808001`.
- BF16 canonical `R_wave` = `0x3F81`; `R_seq` = `0x3F80`; BF16 partial rank
  sum = `0x3F80` in every order. This shows why the reference schedule must be
  pinned before an equality gate.

## Order-preserving alternatives and true wire cost

Two chains were implemented and tested for full FP32 bit equality before the
single final BF16 cast. A 24-byte application header is charged per unicast
message: magic (4), version/type/src/dst (4), epoch (4), start (4), count (4),
payload_bytes (4). Transport framing, CRC/ACK, retransmit, launch, and failure
cleanup are excluded and would add cost. `N=1536`; FP32 vector = 6144 B; BF16
vector = 3072 B.

- `ordered_seq_chain`: rank 0 writes the FP32 accumulator over groups 0..74 and
  sends it to rank 1; rank 1 continues adding its groups term by term in order
  and sends the state to rank 2; rank 2 continues, casts once to BF16, and
  broadcasts the result to ranks 0 and 1. Exact for `R_seq`.
- `ordered_wave_chain`: each rank carries all eight FP32 lane accumulators
  across boundaries, adds only its owned groups into the corresponding lanes,
  and the last rank completes the a139 tree, casts once to BF16, and broadcasts.
  Exact for `R_wave`.

Exact framed byte counts from `results.txt`:

| protocol | msgs | payload B | header B | total B | preserves |
|---|---:|---:|---:|---:|---|
| `ordered_seq_chain_fp32_to_bf16` | 4 | 18,432 | 96 | 18,528 | `R_seq` |
| `ordered_wave_chain_fp32_to_bf16` | 4 | 104,448 | 96 | 104,544 | `R_wave` |
| `naive_fp32_all2all` | 6 | 36,864 | 144 | 37,008 | no (reassociates) |
| `naive_fp32_ring` | 12 | 24,576 | 288 | 24,864 | no (schedule-dependent) |
| `naive_fp32_gather_bcast_bf16` | 4 | 18,432 | 96 | 18,528 | no (gather order) |
| `naive_fp32_gather_bcast_fp32` | 4 | 24,576 | 96 | 24,672 | no (gather order) |
| `naive_bf16_all2all` | 6 | 18,432 | 144 | 18,576 | no (reassociates) |
| `naive_bf16_ring` | 12 | 12,288 | 288 | 12,576 | no (schedule-dependent) |
| `naive_bf16_gather_bcast` | 4 | 12,288 | 96 | 12,384 | no (gather order) |
| `central_terms_fp32_owner_only` | 2 | 915,456 | 48 | 915,504 | yes (owner reconstructs) |
| `central_terms_fp32_then_bf16_bcast` | 4 | 921,600 | 96 | 921,696 | yes |

Per-rank sent bytes for the exact chains: seq ranks 6,168 / 6,168 / 6,192 B;
wave ranks 49,176 / 49,176 / 6,192 B.

Findings:

- The seq chain reduces application wire bytes by 49.9% versus FP32 all-to-all
  and 25.5% versus FP32 ring, but ties FP32 gather-plus-BF16-broadcast and costs
  49.6% more than BF16 gather-plus-broadcast. It requires FP32 state on both
  boundaries to avoid the W2 double-rounding failure. It also serializes rank 1
  and rank 2 additions after state arrival unless each rank precomputes and
  buffers its group terms (rank 1: 75 * 1536 * 4 = 460,800 B; rank 2:
  74 * 1536 * 4 = 454,656 B). Critical path is two state hops plus final
  broadcast, with per-receive compute dependency.
- The wave chain is **not** reduced communication versus any naive partial
  all-reduce. Preserving a139's eight-lane order requires 8 FP32 values per
  output on each boundary: 49,152 B per state message, 104,544 B total framed,
  5.6x the naive FP32 gather-broadcast BF16 cost. It is 8.8x cheaper than
  collecting all 224 group term vectors on one owner. Peak state buffer is
  49,152 B per receiver; central terms peak is 224 * 1536 * 4 = 1,376,256 B of
  term storage including the owner's local terms.
- A 3-rank ring all-reduce has a 4-step critical path, gather-plus-broadcast has
  two phases, and the ordered chains have two state hops plus broadcast. None
  of these latency, launch, or failure costs were measured on hardware.

No weight packing or checkpoint modification is involved. All values are
synthetic and no payload files were read.

## Mutations, negative controls, and verification

Files: `PLAN.md`, `w2_split_model.cpp`, `run.sh`, `results.txt`, `vector.json`,
`manifest.sha256`, `REPORT.md`.

Commands run from `work/d176` with `CYCLE` pointing to the cycle directory:

1. Input pins verified:
   - neurons manifest: 52 source-only entries OK (12 `runs/` and `prior/`
     entries excluded, not read);
   - `compare-v1/a139`: `a139-extra.sha256` (`w2.hip`) and `manifest.sha256`
     6 entries OK;
   - `compare-v1/d142`: `manifest.sha256` 7 entries OK.
2. `bash run.sh` under `flock -x "$CYCLE/limits/6" taskset -c 6`, with
   `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR="$PWD"`, compiles
   with g++ 16.2.1 and clang++ 23.1.8 using
   `-std=c++20 -O3 -DNDEBUG -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror`.
   Both compilers produce identical output. No binaries retained.
3. Normal run: `PASS all d176 checks`. It verified W1, W2, W3 expected bits,
   `ENV binary32 RNE denormals=on`, chain exactness on witnesses and 32 random
   trials (all 1536 rows per trial), equality controls, and wire counts.
4. Equality controls: zero=1, one-group=66 placements, two-group=3,024
   placements, all bitwise tree-independent under 3 terms in the FP32-partial
   model. Random 32 trials (64 active rows): FP32 rank-sum mismatch 42/64 versus
   `R_wave`, 54/64 versus `R_seq`; BF16-partial mismatch 26/64 versus both
   references. These counts are synthetic evidence of non-equivalence, not
   workload estimates.
5. Signed-zero control: native dense `0x80000000`, native sparse `0x80000000`,
   zero-filled dead code `0x00000000`.
6. Explicit compile-time mutations, each caught:
   - M1: rank 1 pre-sums its own groups instead of continuing the ordered
     accumulator -> seq chain row0 `0x3F808001` vs canonical `0x3F808000`.
   - M2: collapse eight lane states to one rank partial at boundary -> wave chain
     row0 `0x3F808001` vs canonical `0x3F808000`.
   - M3: skip BF16 rank-boundary rounding and sum partials in FP32 -> W2 BF16
     result `0x3F81` equals canonical, violating the expected-difference gate.
7. `vector.json` validated with `jq -e .`.

## Limits and handoff

- This is an L1 math and L3 host simulation result on synthetic data, not a
  native model invocation, hardware measurement, or formal review.
- Native published CuTe/Humming MMA accumulation order, scale application order,
  all-reduce tree/order, and activation quantization kernel are unknown here.
  The conclusion is that rank partitions plus naive partial addition are not a
  universally valid substitute for a pinned canonical reduction, not a claim
  that native vLLM logits differ for a specific deployment.
- User-visible logits and greedy/sampled behavior remain unknown. A W2 BF16 bit
  difference is necessary but not sufficient to change logits; downstream
  `routed_expert_norm`, `routed_expert_up_proj`, shared output, wide residual,
  92 layers, final norm, LM head, and sampling can mask or amplify it. No full
  checkpoint or real weights were supplied or read.
- For coordinator E: add W1 and W2 from `vector.json` to the math gate. Reject
  any implementation that uses naive rank partial addition and claims canonical
  bit parity. If `R_seq` is the pinned reference, the ordered seq chain is the
  smallest exact protocol found here; if a139 `R_wave` is pinned, budget eight
  FP32 lanes per output per boundary and do not call it reduced communication
  versus partial all-reduce. A future isolated device experiment must run the
  same vectors through the actual kernel/backend, measure the real all-reduce
  dtype and order, compare full-model logits on native weights against an
  unsplit compatible control, and reject on any bit drift or unmeasured gain.
