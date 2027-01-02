# ME6 REPORT - joining ME2's normed layer-0 input to A120's Projected inputs

Assignment: work/me6 only, CPU core 7 (`flock -x limits/7 taskset -c 7`), one job.
Read-only inputs: cycle P (public), M (e09 loader), compare-v1/{a115, me2, a120}.
[Local workflow details omitted.]
committed, nothing written outside work/me6.

## 1. Outcome

**The first missing native Mistral link now exists as an executable transition,
at L3 host proof.** ME2 ended at `normed` [T,D] bf16; A120 began at a synthetic
per-head `Projected`. Between them this lane implements the fused `wqkv_gate`
row layout and its projection, the fused `w_decay_beta` layout and its
projection, the native-to-packed per-head conversion, and the fused conv1d
channel rearrangement, and then drives A120's unmodified recurrence.

On the published geometry, 4 synthetic tokens through 40 heads, the bridge
produced **160 joined `Projected` records and 160 A120 steps**, and an
independent oracle reproduced **every one of the 123,520 packed words and all
112,640 rearranged taps** from the fixture bytes alone.

Three results are load bearing and measured:

1. **A conv-channel error is invisible in the packed activations.** Reversing
   the slot order of the conv1d rearrangement changes 0 of 160 packed records
   and 40 of 40 tap blocks. Any gate that inspects only the projected
   activations would pass a broken conv wiring; the recurrence digest does catch
   it. This is the mirror image of A120's finding that output-only validation
   misses state errors.
2. **The bf16 rounding mode of the in-projection is load bearing at published
   shapes.** 4,122 of the 123,520 projection outputs - 3.3% - land exactly on a
   bf16 rounding tie. Rounding ties away instead of to even changes every one of
   the 160 records.
3. **The declared accumulator can never be -0.0**, which is what makes the
   oracle's exact skip rule valid. The proof is in section 6 and is checked
   against a true dense fold on 48 sampled rows.

## 2. Artifacts and command

| file | role |
|---|---|
| PLAN.md | written before implementation |
| me6_join.hpp | the bridge: fused layouts, both projections, packed conversion, conv rearrangement, identity binding |
| me6_main.cpp | harness CLI: loader headers in, fixture in, packed records and counts out |
| me6_oracle.py | fixture generator and independent oracle: own header reader, own index derivation, mutants, alternates, rejects |
| me6_run.sh | verify inputs, build, run, tear down scratch |
| inputs.sha256 | the 24 input files this lane read, pinned relative to the cycle |
| replay.log | the last full run, GCC 16.2.1 |
| replay-clang.log | the same run built with Clang 23.1.8 |
| manifest.sha256 | checksums of everything above |

Command: `bash me6_run.sh` (set `CYCLE` if the cycle directory is not at the
default path). It verifies the 24 input hashes, then serializes the build and
the oracle on CPU 7 behind `flock -x limits/7`, with `ulimit -c 0 -f 16384 -v
665600`, `TMPDIR` set to the lane folder and `PYTHONDONTWRITEBYTECODE=1`.
The last run exited 0 with `ME6 ORACLE: ALL CHECKS PASSED`; `/usr/bin/time`
reported 220,392 KiB peak RSS and 15.1 s wall including the build, one job
(the oracle alone measures 121,608 KiB and 12.8 s). Measured scratch at the end
of a run is 9.0 MiB - four generated fixtures at 0.91 MB each, nine packed
outputs at 0.48 MB each, plus the probe - against a 64 MiB limit, and it is
removed on exit.

GCC 16.2.1 and Clang 23.1.8 produce byte-identical results: the same three
output digests, the same steps digest, the same mutant and reject counts
(`diff` of the two replay logs over those lines is empty).

## 3. The operator, from primary source

| stage | active path on the target | source |
|---|---|---|
| published shapes | wq [5120,5632], wk [15360,5632], wv [7680,5632], wo_gate [2560,5632], w_beta [120,5632], w_decay [40,5632], q/k/v_conv1d [5120/15360/7680, 4], o_norm [2560], A_log [40], dt_bias [40], all BF16 | consolidated-00001-header.bin, parsed by the oracle itself |
| geometry | 40 qk heads, 128 qk dim, 40 v heads, 64 v dim, 3 householder slots, conv kernel 4, D=5632 | params.json gdp block |
| published row order | head-major, householder axis inside the head | sglang-mistral_large_5.txt `_householder_major` reshape(heads, householder, -1) |
| fused stacking | `wqkv_gate` = wq;wk;wv;wo_gate, `w_decay_beta` = w_decay;w_beta, `conv1d` = q;k;v | official-model.txt `_packed_weights_mapper`, packed_modules_mapping |
| per-rank slices | head units, `units // ranks` with the first `units % ranks` ranks taking one extra, contiguous | M's span emitter; head_first/head_count are read from the spans |
| mixer input | `self_attn(positions, normed, qkv_gate_input=linear_input)` | official-model.txt:526-527 |
| consumer | `gdp_fixture::candidate(params, projected, state, position)` | compare-v1/a120/gdp.hpp |

The bridge derives every index from the loader's own spans: head_first,
head_count, start[0], lshape[0] and split_axis. The only hardcoded order is the
published stacking order above.

## 4. Declared contract

Pinned by supplied source: the six rows above, plus the fact that the published
geometry is exactly what A120's fixture compiles for (qk 128, v 64, 3 slots,
704 channels, conv_k 4). The bridge refuses to run if the spans disagree with
those constants.

Declared here, each with an executed alternate or a stated reason:

| # | declared choice | status on this fixture |
|---|---|---|
| A1 | projection: fp32 accumulation over increasing columns, no FMA, one bf16 round-to-nearest-even at the output, NaN canonicalised to 0x7FC0 (ME2 D5) | the FMA alternate changes 0 words; ties-away changes all 160 records |
| A2 | `w_decay_beta` reads the same `normed` row as `wqkv_gate` | the supplied excerpts pass both `normed` and `qkv_gate_input` and do not show which linear reads which; ME2 pinned that the two are the same tensor when nothing is quantised |
| A3 | conv tap orientation: published kernel index 0 is the oldest tap | reversing it changes 40 of 40 tap blocks; the orientation is unpinned by any supplied excerpt |
| A4 | the packed per-head layout is A120's private fixture layout | the published layout is flat head-major, the sglang port is slot-major; this conversion targets A120's Q\|K0..2\|V0..2 block |
| A5 | the loader's ownership rule is a loader declaration, not a published fact | re-implemented independently in the oracle and compared against every span |

Unsupported, stated rather than invented: **no device or backend arithmetic.**
A real fused linear's reduction order is backend-specific, so bit parity with a
device is not claimable here, and no backend is assumed or created. Also
unsupported: whether a real engine rounds the linear output to bf16 before the
recurrence (declared, because A120's `Projected` is bf16), the GDP recurrence's
own arithmetic (A120's hypothesis, not re-derived here), and the runtime conv
and delta state shapes and dtype (`MistralGDPAttention.state_shape` and
`state_dtype` are referenced but the class is not in the supplied excerpts).

## 5. Results

Every expected value is derived by me6_oracle.py from the published header, the
fixture bytes and the contract. The oracle parses the safetensors header itself,
reads params.json, re-derives the published row layout, the fused orders, the
per-rank head ranges and the packed map, recomputes ME2's read+norm and every
projection word, and never reads native output to form an expectation.

| check | observed |
|---|---|
| geometry | dim 5632, 40 heads, qk 128, v 64, 3 slots, conv_k 4, 3 ranks, 704 channels; rank head ranges 0+14, 14+13, 27+13 |
| fused rows per rank | wqkv_gate 10752/9984/9984, w_decay_beta 56/52/52, conv1d 9856/9152/9152 channels |
| joined records | 160 (4 tokens x 40 heads), all words and taps exact |
| A120 steps | 160, digest `e066267b8a2f55d0` |
| bijection | 30,720 wqkv_gate rows, 160 w_decay_beta rows and 28,160 conv1d channels each consumed exactly once |
| skip rule | 48 sampled rows fold identically with every column folded |
| digests | normed `afe04af3...b0b79`, packed `5eb55b82...abe012`, last output `5663abbd...fc8b14` |

Mutants, each reproducing its predicted bytes exactly and each changing the
reference:

| mutant | records changed | params changed | steps digest |
|---|---|---|---|
| head-offby-one | 160/160 | 40/40 | a65ff26c6f00f478 |
| slot-reverse | 160/160 | 0/40 | 188d395426b17bf3 |
| conv-slot-reverse | 0/160 | 40/40 | f948739cf25cd21c |
| decay-beta-swap | 160/160 | 0/40 | 2b0d35302e088d94 |
| stale-stream | 120/160 | 0/40 | 8d03f088c0120eba |
| ties-away | 160/160 | 0/40 | df494a66edb88eb0 |

Alternates: `fma` changes 0 packed words and 0 taps; `taps-reverse` changes 0
packed words and 40 of 40 tap blocks.

Rejects, none of which produces output or partial state: identity (a record
built from the previous stream row is refused by the provenance tag), position
(A120's cursor refuses a replayed position), geometry (a fixture whose row count
disagrees with the published shape), nonfinite (an overflowing weight row), and
stream-max (ME2's bf16-max row, whose destroyed token reaches the bridge as
NaN).

## 6. Findings

1. **The projection output can never be -0.0 (L1 proof, L3 check).** The
   accumulator starts at +0.0 and every addition is round-to-nearest-even. A
   sum is -0.0 only if both operands are -0.0, and the accumulator can only
   reach -0.0 from -0.0; adding +-0.0 to a finite nonzero accumulator leaves it
   unchanged. Therefore a column whose term is +-0.0 may be skipped exactly,
   which is what lets a pure-Python oracle verify all 123,520 words. The claim
   is checked against a true dense fold on 48 sampled rows, and the fixture's
   declared `-0.0` weight row confirms the output is 0x0000, never 0x8000.
2. **3.3% of the projection outputs are exact bf16 ties (L3).** 4,122 of
   123,520. The declared exceptional rows pin the three cases that matter: an
   exact tie rounds to even (1 + 2^-8 becomes 1.0), one fp32 ulp above rounds up
   (1 + 2^-7), one ulp below rounds down (1.0). A gate that only checks
   "differs" would miss a wrong rounding mode on a fixture without ties; this
   one cannot.
3. **A conv-channel error is invisible in the packed activations (L3).** The
   conv rearrangement is an independent path: reversing its slot order leaves
   all 160 packed records byte-identical and changes all 40 tap blocks. Only the
   recurrence digest catches it. The same shape as A120's observation that
   output-only validation misses state errors, but on the input side.
4. **The packed conversion is discriminating where ME2's layer-0 read is not.**
   ME2 proved that the first wide-residual read cannot detect a stream wiring
   error because the three streams are bitwise identical there. The fused
   in-projection has no such blindness: its rows differ per head and per slot,
   so head and slot packing errors change every record.
5. **The FMA alternate is byte-identical here, and that is not a theorem
   (L1 + L3).** Every product in this fixture is bf16 x bf16, at most 16
   significant bits, hence exactly representable in fp32, except the two
   declared extreme rows where the product underflows and both forms round the
   sum to the same value. ME2's N10 counterexample shows the general claim
   fails when a product lands in the subnormal range with a nonzero
   accumulator; this fixture has no such row.
6. **Fail-fast holds through the join (L3).** A weight row at the bf16 maximum
   times 2^8 overflows to inf, and ME2's bf16-max stream row arrives as NaN.
   Both are refused before any A120 state exists, with the head and position
   named, and no output file is written.
7. **The lane reproduces ME2's published byte table independently.** The
   rank-local fused rows 10752/9984/9984 and conv channels 9856/9152/9152 imply
   121,110,528 / 112,459,776 / 112,459,776 B and 78,848 / 73,216 / 73,216 B per
   rank, which are the figures ME2 computed from params.json by a different
   route.

## 7. What this does not show

- No timing, no tok/s, no prefill, no TTFT, no concurrency, no GPU, no RDMA.
  The three ranks are three contexts in one process.
- No published payload. The fixture is synthetic: 4 tokens, a procedurally
  generated embedding-scale stream, a sparse weight function with three support
  columns per published row, and hashed conv taps. The bridge still folds all
  5,632 columns of all 30,720 rows, so the shape is the published one; the
  sparsity is what makes complete independent verification possible in pure
  Python.
- E1's `embed.hpp` is not run at published width: the published table is
  2,952,790,016 B. The streams are synthesized with E1's established property
  that the three streams are bitwise identical copies of one row. ME2's
  `fetch_glue` is likewise not exercised, because no published payload exists;
  the glue is synthesized as bf16 words and expanded exactly as `fetch_named`
  does.
- A120's recurrence arithmetic is not re-derived here. This lane verifies the
  join and counts its outputs; the recurrence remains A120's hypothesis.

## 8. Falsifiable conditions for a 3x claim

Nothing here supports a 3x decode or prefill claim, and no phase fraction is
measured anywhere in this packet. For a matched baseline with unchanged useful
work and overlap, 3x needs `f(1-1/s) >= 2/3 + h` for exposed fraction f, speed s
and added cost h; no f exists here. The structural reason a change inside this
operator cannot move a decode step: it reads 346,030,080 B of weights per layer
and writes 61,440 B per token, and the only fusion lever in this neighbourhood -
the fused read+norm+linear kernel - is gated on CUDA in the supplied excerpt.

[Local workflow details omitted.]

The descriptor half (names, dtypes, head-unit splits, replicated glue) is
specific to this published container. The conversion itself is generic to any
head-major recurrent mixer that stacks its in-projection along dim 0: the packed
map is a bijection between fused rows and per-head channel blocks, and the
conv1d rearrangement is the same map applied to the channel axis. The three
numerics findings are properties of this operator's shape, not of the family:
the -0.0 accumulator property follows from a +0.0 start under RNE, the tie
density follows from bf16 weights with few significant bits, and the invisible
conv-channel error follows from the taps being a separate path.

## 10. First next gap for coordinator E

With this lane in place the layer-0 mixer has every input it consumes except
two, and both are named:

1. **The mixer output path.** A120's per-head 64-value output still has to reach
   `wo` (`layers.0.attention.wo.weight`, [5632,2560], column split by head),
   be reduced across the three ranks, and be written into the wide residual
   streams through the mixer connection's writer. ME2 and E11 cover a write for
   the ffn connection, not the mixer's. This is the smallest next
   implementation and needs no new payload beyond what the loader already binds.
2. **The runtime state.** The conv state and the delta state are still unpinned:
   `MistralGDPAttention.state_shape` and `state_dtype` are referenced at
   official-model.txt:838-855 but the class is not in the supplied excerpts.
   A120's lower bounds (84,480 conv values and 2,560 delta values per sequence
   per layer) are arithmetic, not a contract.

## 11. Blockers

A2 (which tensor feeds `w_decay_beta`), A3 (conv tap orientation) and the state
shapes are unnamed by any supplied source; A2 and A3 do not change this
fixture's join, but A3 changes every tap block and would change every
recurrence output. None of them should be defaulted silently in a real engine.
The AMD/HIP routed and mixer kernels remain pinned by nothing in this input set.

## 12. Handoff

To E integration: `me6_join.hpp` plus `me6_main.cpp`, built against
compare-v1/me2 and compare-v1/a120 unchanged, and `bash me6_run.sh`. The
declared contract A1-A5 matches ME2's D1-D6 where they overlap, so the two lanes
can share one set of choices. To the coordinator: the parts worth acting on are
the three measured findings in section 1 - a conv-channel error invisible in the
packed activations, a 3.3% exact-tie density that makes the rounding mode load
bearing, and the -0.0 accumulator property that makes complete independent
verification possible at all. Paired independent review under
review policy remains outstanding. No hardware, deployment, merge or
approval.
