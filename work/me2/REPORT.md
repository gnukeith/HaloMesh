# E2 REPORT - layer-0 wide-residual read and RMSNorm on E1's native embedding

Assignment: work/me2 only, CPU core 7, one job. Read-only inputs: cycle/e09
loader sources (M), cycle/public (P), cycle/e11, cycle/compare-v1/a115 (E1).
[Local workflow details omitted.]
nothing written outside work/me2. M's loader source is compiled into the
harness exactly as E1 and E11 do; no public upstream code is executed and no
published payload byte is read (all 13 header captures carry zero payload).

## 1. Outcome

**The published layer-0 attention input now exists as an executable transition
from token IDs, at L3 host proof.** E1 stopped at the three identical residual
streams. This lane adds the next real operator: the first `wide_reads` call,
which has no write, mixes the three streams by the read factors and applies
RMSNorm, producing the `[T,D]` bf16 tensor that `MistralGDPAttention`
receives as `normed`. Nothing here produces tokens and nothing is timed.

Two results are negative and load bearing, and both are measured:

1. **The first read cannot detect a residual-order error at all.** All three
   streams are bitwise identical there (`hidden_states.repeat(1,
   num_residual_streams)`), so the pairing of factors to streams is provably
   invisible, and on this fixture the accumulation order is invisible too
   (0 of 96 words change either way). The first read that can catch a stream
   wiring error is any read after the first write.
2. **A uniform error in the read factors is almost invisible after RMSNorm.**
   Because the streams are equal, the whole factor vector collapses to one
   scalar multiplying the row, and RMSNorm cancels a uniform scale up to the
   epsilon and up to the bf16 rounding of the mix. Doubling every factor
   changes 1 of 96 words; doubling one factor changes 23.

## 2. Artifacts and command

| file | role |
|---|---|
| PLAN.md | written before implementation |
| me2_read.hpp | the operator, its declared contract and the test-only mutants |
| me2_main.cpp | harness CLI: ids or a stream blob in, normed bf16 out |
| me2_oracle.py | independent oracle, own safetensors reader, mutants, alternates, rejects |
| me2_shapes.py | full-shape byte accounting from params.json |
| me2_run.sh | verify inputs, build, run, tear down scratch |
| inputs.sha256 | the 37 input files this lane read, pinned relative to the cycle |
| me2.patch | the runnable patch handed to E and the coordinator |
| replay.log | the last full run |
| manifest.sha256 | checksums of everything above |

Command: `bash me2_run.sh` (set `CYCLE` if the cycle directory is not at the
default path). It validates the 37 input hashes, then serializes the build, the
oracle and the shape accounting on CPU 7 behind `flock -x limits/7`, with
`ulimit -c 0 -f 16384 -v 665600`, `TMPDIR` set to the lane folder and
`PYTHONDONTWRITEBYTECODE=1`. GCC 16.2.1, C++17 `-O2 -ffp-contract=off
-fno-fast-math`, Python 3.15.2, no external packages. The last run exited 0
with `E2 RUN: ALL CHECKS PASSED`; `/usr/bin/time` reported 189,348 KiB peak
RSS and 2.39 s wall including the build, one job. Scratch was a generated
33-tensor fixture, a 72-word stream blob and one probe binary, far below the
64 MiB limit, and is removed on exit.

`me2.patch` applies to an empty directory with `patch -p0` and was run from
there end to end (exit 0, all checks passed). It is additive: it touches no E1
file. It needs `compare-v1/a115/embed.hpp` on the include path, which is how
E1's embedding is used unchanged.

## 3. The operator, from primary source

| stage | active path on the target | source |
|---|---|---|
| streams dtype | bf16; params.json has no `residual_in_fp32` and the model reads `getattr(config, 'residual_in_fp32', False)` | official-model.txt, params.json |
| stream layout at the first read | `hidden_states.repeat(1, num_residual_streams)` - three bitwise identical copies | official-model.txt MistralLarge5Model.forward |
| read factors | `torch.sigmoid(self.read_logit.float())` then `.to(residuals.dtype)`, then a matmul against the streams | official-wide_residual.txt WideResidualReadout.read |
| norm input | `norm(self.read(hidden_states).to(norm.weight.dtype))` | official-wide_residual.txt read_normed |
| no write at layer 0 | `wide_reads(residual_streams, reads_for(self.input_reads()))` with `write=None` | official-model.txt MistralLarge5DecoderLayer.forward |
| active implementation on gfx1151 | the torch fallback; the fused kernel is taken only when `current_platform.is_cuda()` | official-wide_residual.txt wide_reads |
| consumer | `self.self_attn(positions, normed, qkv_gate_input=linear_input)` with `normed` and `linear_input` the same tensor when nothing is quantised | official-model.txt |

Both published paths round the mix to bf16 before the norm: the torch matmul
returns bf16, and the fused kernel does `mix.to(w.dtype)`. That is the one
rounding point the two paths share.

## 4. Declared contract

Pinned by supplied source: the six rows above, plus the layer-0 glue names and
geometry the loader binds (printed by `--describe` and reproduced in
replay.log). Declared here, each with an executed alternate or an insensitivity
proof:

| # | declared choice | status on this fixture |
|---|---|---|
| D1 | fp32 accumulation, left fold s=0,1,2, plain adds | fma alternate is byte-identical |
| D2 | the mix is rounded to bf16 before the norm | dropping it changes 9 words |
| D3 | RMSNorm: mean of squares in fp32, `r = fp32(1/sqrt(fp64 v + fp64 eps))`, `out = bf16(fp32(fp32(x*r)*w))` | rounding `x*r` to bf16 first changes 11 words; an fp32 sqrt+divide is byte-identical |
| D4 | sigmoid = `fp32(1/(1+exp(-x)))` with a fp64 exp | fixture chosen so the bf16 factor survives a 1e-7 relative perturbation of the sigmoid |
| D5 | NaN canonicalised to 0x7FC0 at every bf16 rounding (v8 formats.hpp convention, as E11) | exercised by E1's row 0 |
| D6 | eps = 1e-5 from params.json; E09's Spec does not carry it | used everywhere |

D1, D3 and D4 are the same declared choices E11 made, so E integration can
share one contract. D3's op order is still unpinned: vLLM's layernorm.py is not
in the supplied excerpts.

## 5. Results

Every expected value is derived by me2_oracle.py from the fixture bytes and the
contract, with its own safetensors reader and no loader offset, span or rank
arithmetic. The oracle never reads native output to form an expectation, and it
predicts each mutant's exact bytes, not merely that a mutant differs.

| check | observed |
|---|---|
| E1 regression gate, 12 ids | 576 bytes, sha256 `43405965fe69c173e10e14de39f9aff529f00f5de6a2f5e1cb77bdc291138733`, identical to E1's published value |
| layer-0 reference, 12 tokens | 192 bytes exact, sha256 `be665d2b3af84d16e13893a51101217ed7a201d38fdceae5b4d0fcd638be2ff9` |
| post-write reference, 3 tokens | 48 bytes exact, sha256 `a59b1f353979ba663b16c4dda4c0ef81e6829a132fb7725f409f70300c4d18d0` |
| exact bf16 rounding ties in the layer-0 mix | 2, at (token 0, id 10, column 0) and (token 11, id 2, column 0) |
| header census | 13 headers, 77432 tensors, 56 groups, 79916 spans, embedding rows 0+87382 87382+87381 174763+87381 |
| replicated glue agrees on all three ranks | enforced; a disagreement refuses the fixture |
| rejects | invalid ids (2), unknown mutant, unknown alternate, missing stream blob, mis-sized stream blob, zero residual streams |

Mutants, as differing output words out of 96 (layer 0) and 24 (post-write):

| mutant | layer 0 | post-write | meaning |
|---|---|---|---|
| ties-away (wrong rounding at the mix) | 7 | 1 | the bf16 rounding mode is load bearing, and the fixture really contains exact ties |
| mix-fp32 (skip the mix rounding) | 9 | 7 | rounding the mix before the norm is load bearing |
| stream-order (factor s on stream R-1-s) | 0 | 24 | pairing is provably invisible at layer 0, fully visible once streams differ |
| sum-order (accumulate in reverse) | 0 | 0 | not discriminating on either fixture; see the limitation below |
| scale-all (2*sigmoid on every stream) | 1 | 1 | RMSNorm cancels a uniform factor scale almost entirely |
| scale-first (2*sigmoid on stream 0 only) | 23 | 24 | a single-stream factor error is fully visible |
| zero-read (read logits treated as zero) | 33 | 24 | the read logits are load bearing |
| zero-norm (norm weight treated as zero) | 88 | 24 | the norm weight is load bearing |
| wrong-connection (ffn connection's read logits) | 29 | 24 | the op kind alone does not identify the tensor; name selection is required |

A data-level control also passes: writing zeros into the published
`layers.0.attention_connection.reader.read_logit` tensor produces exactly the
bytes the oracle predicts for that input, and differs from the reference.

## 6. Findings

1. **Residual-order blindness at the first read (L1 proof + L3 measurement).**
   The three streams are asserted bitwise identical before the operator runs.
   Re-pairing factors with streams therefore leaves the three terms unchanged
   and in the same order, so the result is identical by construction, not by
   luck; the measurement agrees (0 of 96). The accumulation order is also
   invisible here (0 of 96), but that is a property of these values, not a
   theorem: E11's minimal counterexample (1, 2^-24, -1) shows a three-term fp32
   fold is order sensitive in general. **Consequence for the program: a layer-0
   fixture can never catch a stream wiring error. Any E-lane regression gate
   that wants to catch one must run a read on streams that have already been
   written, which is why this lane ships a synthetic post-write set.**
2. **The read factors collapse to one scalar at layer 0 (L1).** With equal
   streams the mix is `x * (f0+f1+f2)`, so no factor error can be localised:
   only the total survives, and RMSNorm removes a uniform scale up to the
   epsilon and up to the bf16 rounding of the mix. Measured: doubling every
   factor changes 1 word of 96; doubling one factor changes 23.
3. **A row at the bf16 maximum destroys the whole token (L3).** E1's row 0
   carries the bf16 `+-` maximum. Squaring it overflows fp32 to `+inf`, so the
   token's variance is `+inf`, `rsqrt` is 0, and every finite column of that
   token's normed output collapses to zero (`-0.0` where the mix is negative)
   while the two overflowing columns produce `inf * 0` and land on the
   canonical NaN. Native and oracle agree bit for bit, so the fp32 overflow
   behaviour is pinned by this fixture. The same shape of failure as E11's
   E8M0-255 result: one extreme value costs the entire token.
4. **Of the three declared numerics choices, only one is load bearing here.**
   The RMSNorm op order changes 11 words; the rsqrt mode and the read
   accumulation mode change none. That is a fixture result, not a general one.
5. **E11's N10 needs a domain restriction (L1).** E11 records "bf16 x bf16
   products are exact in fp32, so fma equals multiply then add". That holds only
   while the product stays representable. With `f = 3*2^-75`, `x = 2^-75` and
   `acc = 2^-149` the exact product `3*2^-150` is not an fp32 denormal, so
   multiply-then-add gives `3*2^-149` and a fused multiply-add gives
   `2*2^-149`. The oracle checks this by exact rational arithmetic. The
   accumulator value is reachable from a bf16 product, so this is a real hole
   in the claim, not a curiosity. This lane declares plain adds, so it does not
   depend on the claim.

## 7. Full-shape memory

All figures are arithmetic from params.json and the E09 ownership rule (units
split as `units // ranks`, the first `units % ranks` ranks get one extra unit,
contiguous), computed by me2_shapes.py. D=5632, R=3, V=262144, 3 ranks,
T=409600, norm_eps=1e-5.

| item | per token | at T=409600 |
|---|---|---|
| streams read `[T,3,D]` bf16 | 33,792 B | 13,841,203,200 B (12.89 GiB) |
| mix `[T,D]` bf16 | 11,264 B | 4,613,734,400 B |
| normed written `[T,D]` bf16 | 11,264 B | 4,613,734,400 B |
| total stream traffic | 45,056 B | 18,454,937,600 B |
| glue, replicated per rank | - | 11,270 B (`read_logit` 6 B + norm 11,264 B) |

Layer-0 GDP weights, per rank, in bf16:

| tensor | published | rows or cols per rank | bytes per rank |
|---|---|---|---|
| wq | [5120,5632] | 1792 / 1664 / 1664 | 20,185,088 / 18,743,296 / 18,743,296 |
| wk | [15360,5632] | 5376 / 4992 / 4992 | 60,555,264 / 56,229,888 / 56,229,888 |
| wv | [7680,5632] | 2688 / 2496 / 2496 | 30,277,632 / 28,114,944 / 28,114,944 |
| wo_gate | [2560,5632] | 896 / 832 / 832 | 10,092,544 / 9,371,648 / 9,371,648 |
| **fused wqkv_gate** | 30720 x 5632 | 10752 / 9984 / 9984 | **121,110,528 / 112,459,776 / 112,459,776** (346,030,080 B total) |
| wo | [5632,2560] col split | 896 / 832 / 832 | 10,092,544 / 9,371,648 / 9,371,648 |
| w_beta | [120,5632] | 42 / 39 / 39 | 473,088 / 439,296 / 439,296 |
| w_decay | [40,5632] | 14 / 13 / 13 | 157,696 / 146,432 / 146,432 |
| o_norm | [2560] | 896 / 832 / 832 | 1,792 / 1,664 / 1,664 |
| A_log, dt_bias | [40] each | 14 / 13 / 13 | 28 / 26 / 26 each |
| fused conv1d | q;k;v | - | 78,848 / 73,216 / 73,216 |

So the fused in-projection is 121.1 MB per rank per layer at batch 1, against
45,056 B of stream traffic per token for the operator this lane implements. The
read+norm is three orders of magnitude smaller than the weights its output
feeds. That is a byte count, not a timing.

## 8. First unimplemented GDP input

The layer-0 mixer consumes, in order:

1. `normed` `[T,D]` bf16 - **implemented by this lane**, and by E1 before it
   for the streams it is built from.
2. `positions` - an index vector, trivially available.
3. **The fused in-projection row layout - the first unimplemented input.**
   Upstream stacks `wq; wk; wv; wo_gate` along dim 0 into one `wqkv_gate`
   linear (official-model.txt packed_modules_mapping and
   `_packed_weights_mapper`), while M binds the four tensors separately with
   per-head row splits. No lane implements the concatenation, and no supplied
   excerpt pins whether the fused rows stay head-major (the vLLM mapping keeps
   them as published) or become householder-slot-major (what the sglang port
   does). The per-rank slices are head-consistent across the four tensors, so
   the concatenation is well defined, but the choice is not.
4. The fused conv1d `q;k;v` and the fused `w_decay_beta` `w_decay;w_beta` -
   same problem, same fix.
5. `o_norm`, `A_log`, `dt_bias`.
6. The conv state and the recurrent delta state - the first unimplemented
   *runtime* inputs. Their shapes cannot be computed here:
   `MistralGDPAttention.state_shape` and `state_dtype` are referenced at
   official-model.txt:838-855 but the class is not in the supplied excerpts.
   Lower bounds only, from the published geometry: a conv state must hold at
   least `(conv_k-1) x (q+k+v channels) = 84,480` values per sequence per
   layer, and a delta state at least `n_v_heads x v_head_dim = 2,560`.

After that come the mixer output reduction and the gated write. E11 implements a
write for the ffn connection, not the mixer's.

## 9. What this does not show

- No timing, no tok/s, no prefill, no TTFT, no concurrency, no GPU, no RDMA.
  The three ranks are three contexts in one process.
- No real payload. The fixture is E1's miniature (D=8, V=11, R=3) generated from
  the loader's own expected table; only `layers.0.attention_connection.reader.read_logit`
  and `layers.0.attention_norm.weight` were given explicit values.
- The post-write stream set is synthetic. It represents "streams that already
  differ", not any real layer's streams, and no model output is claimed from it.
- The declared contract is this lane's. D1-D6 are what a reviewer should attack
  first; three of them are unpinned by any supplied source.
- The mutants exist only in this disposable harness. No engine flag was added.

## 10. Falsifiable conditions for a 3x claim

Nothing here supports a 3x decode or prefill claim, and no phase fraction is
measured anywhere in this packet. For a matched baseline with unchanged useful
work and overlap, 3x needs `f(1-1/s) >= 2/3 + h` for exposed fraction f, speed
s and added cost h; no f exists here. The structural reason a change inside this
operator cannot move a decode step: it moves 45,056 B/token of stream traffic
and no weight bytes, while the in-projection it feeds moves 121 MB per rank per
layer at batch 1. The one fusion lever in this lane is closed by P6 - the fused
write+read+norm kernel is CUDA-only, so on gfx1151 the write, the next read and
the norm stay three launches.

[Local workflow details omitted.]

The descriptor half (names, dtypes, head-unit splits, replicated glue) is
specific to this published container. The numerics findings are specific to this
operator's shape: the permutation blindness follows from `repeat(1, R)` and
would hold for any wide-residual model that initialises its streams by repeating
the embedding; the uniform-scale near-invariance follows from RMSNorm and would
hold for any model that reads equal streams into a norm. sglang-mistral_large_5.txt
is not a second implementation of this operator - it maps Mistral 5 weights onto
the Nemotron Shortcut tree - and its householder-major reordering is a different
family's choice, not evidence about vLLM's row order.

## 12. Smallest next implementation

Implement the fused `wqkv_gate` row layout as a descriptor operation: take the
four per-rank spans M already binds, assert that the per-rank head ranges agree
across them, and emit one rank-local `[rows, D]` block in the upstream order
`wq; wk; wv; wo_gate`. It needs no payload beyond what the loader already
fetches, it decides item 3 of section 8, and it is the last thing standing
between this lane's output and a real GDP projection.

## 13. Blockers

D3 (RMSNorm op order), D4 (sigmoid rounding) and D5 (NaN payload) are unnamed
by any supplied source; D3 changes the output. The GDP state shapes and the
fused row layout are unnamed too. None of them should be defaulted silently.
The AMD/HIP routed and mixer kernels remain pinned by nothing in this input set.

## 14. Handoff

To E integration: `me2.patch`, applied with `patch -p0` in a directory that
can see `compare-v1/a115`, then `bash me2_run.sh`. The declared contract D1-D6
matches E11's, so the two lanes can share one set of choices. To the coordinator:
the negative results in section 6 are the part worth acting on - the layer-0
read cannot validate a stream wiring, and a uniform factor scale is nearly
invisible after the norm, so any future gate that claims to check the wide
residual must run on post-write streams.
