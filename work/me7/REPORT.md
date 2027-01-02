# me7 REPORT - the transition from recurrent per-head outputs into E11's routed-sublayer interface

Assignment: work/me7 only, in this isolated worktree. CPU core 9 (flock limits/9), one job.
Read-only inputs: cycle/compare-v1/a120 (E1 recurrence), cycle/compare-v1/me2 (E2 wide read+norm),
cycle/e11 (E11 MoE epilogue), cycle/e09 loader sources (M), cycle/public (P). No network, no HIP,
[Local workflow details omitted.]
Evidence level: **L3 host** - a host fixture that reproduces bytes. No speed claim is made or
supported, and **no equivalence with the target device is assumed anywhere**.

## 1. Outcome

**The published transition between a120's per-head recurrent outputs and E11's routed-sublayer
interface now exists as an executable operator.** a120 stopped at the per-head gated-RMS output
(40 heads x 64 bf16, pre-wo). E11 started at the wide streams of a MoE block. This lane implements
exactly what the published decoder layer runs in between
(official-model.txt:526-575): head-major assembly of the per-head outputs, the rank-local
`attention.wo.weight` partials, the cross-rank reduce, the gated three-stream write, and the
routed read plus RMSNorm that produces `ffn_input`.

Three results carry the weight:

1. **E11's interface accepts the stage's output and reproduces its first stage byte for byte.**
   Feeding the post-write streams into E11's unmodified `run_epilogue` yields an `ffn_in` of 384
   words identical to this lane's own read+norm.
2. **E11's interface is used unchanged.** E11's published epilogue digest
   `d365ab312b7de260f1938eb7319cf3e335234133994353272aedde10f7e64e82` and its E10 output digest
   `956d53e04628051400482eaaae4a8fbf9a1d92f7482c15ad3323f8bbca783681` both reproduce from this
   harness on E11's own spec and inputs.
3. **One declared choice conflicts with E11's.** The write's rounding count is not established by
   any supplied source; this lane declares a single rounding (one `addcmul` store) and E11 declares
   two (op-by-op bf16). The alternate differs on this fixture, so the two lanes cannot be integrated
   until that is settled. See finding F1.

E6's input work is deliberately **not** part of this lane: nothing here computes the in-projection
(`normed` -> `wqkv_gate` -> a120's `Projected`). The stage's input boundary is a120's
`Step::output`, produced here by a120's own `candidate` on this lane's synthetic parameters.

## 2. Artifacts and command

| file | role |
|---|---|
| PLAN.md | written before implementation |
| me7_stage.hpp | the operator, its declared contract, the adversarial controls, the byte accounting |
| me7_main.cpp | harness: miniature container, a120 producer, stage, E11 handoff, E11 gate, alternates, controls, ledger |
| me7_oracle.py | independent oracle: own safetensors reader, own index and rounding arithmetic |
| me7_shapes.py | published-geometry byte accounting including temporary buffers |
| me7_probe.py | header evidence: layer census, pattern check, layer-7 descriptors |
| me7_run.sh | verify inputs, build, reject proof, native run, oracle, accounting, probe |
| inputs.sha256 | the 42 input files this lane read, pinned relative to the cycle |
| replay.log | the last full run |
| manifest.sha256 | checksums of everything above |

Command: `bash me7_run.sh` (set `CYCLE` if the cycle directory is not at the default path).
It validates the 42 input hashes, then serializes every step on CPU 9 behind
`flock -x limits/9`, with `ulimit -c 0 -f 16384 -v 665600`, `TMPDIR` set to the lane folder and
`PYTHONDONTWRITEBYTECODE=1`. GCC 16.2.1, C++17 `-O2 -ffp-contract=off -fno-fast-math`, Python
3.15.2, standard library only. The last run exited 0 with `me7 RUN: ALL CHECKS PASSED`;
`/usr/bin/time` reported 289,560 KiB peak RSS and 6.21 s wall including the build, one job. The
scratch (two generated shards, 4.7 MB each, plus the artifacts) stays far below the 64 MiB limit
and is removed on exit.

## 2b. Inputs actually read

- cycle/compare-v1/a120: PLAN.md, REPORT.md, gdp.hpp (compiled into the harness unchanged), main.cpp,
  run.sh, test.py, manifest.sha256.
- cycle/compare-v1/me2: PLAN.md, REPORT.md, me2_read.hpp, me2_run.sh, manifest.sha256.
- cycle/e11: PLAN.md, REPORT.md, replay.log, manifest.sha256, header_probe.py, e11_layer.cpp, and
  e11_core.hpp + e11_epi.hpp (compiled into the harness unchanged).
- cycle/e09/kernels/runtime/src/hm_ml5: hm_ml5_loader.h, hm_ml5_loader.cpp (compiled),
  hm_ml5_json.h (compiled through the loader).
- cycle/public: params.json, official-model.txt, official-wide_residual.txt, official-mlp.txt,
  official-moe.txt, sglang-nemotron_shortcut.txt, and the 13 header captures under public/flash.
  No payload byte was read from any public file; public/gguf was not opened.
- cycle: brief.md, frontier.md, review policy, compare-v1/brief.md, compare-v1/events.md.

Directory listings of the cycle root were used only to locate the named inputs. No sibling agent's
files, logs, archives, traces or other worktrees were opened, and no file outside work/me7 was
written. Nothing here is an approval: this is preliminary work and the mandatory paired independent
review under review policy is still outstanding.

## 3. The operator, from primary source

| stage | active path on the target | source |
|---|---|---|
| layer wiring | `mixer_output` -> `connection.write_and_read(streams, update, None, (ffn_read,), reduce_update=...)` -> `ffn_input = ffn_result[1]` | official-model.txt:526-575 |
| which layer | published layer 7 is the first GDP block with a routed sublayer | 13 header captures; 0 of 56 layer positions disagree with params.json |
| wo shape and ownership | `attention.wo.weight` [D, vv] = [5632, 2560], column split on v-head units | hm_ml5_loader.cpp:366-367; header `layers.7.attention.wo.weight` BF16 5632x2560 |
| write | `write = 2*sigmoid(write_logit.float()).to(dtype)`, `retention = 1 - max_forget*sigmoid(-retention_logit).to(dtype)`, then `addcmul(residuals*retention, update.to(dtype), write)` | official-wide_residual.txt WideResidualConnection.write |
| read | `factors = sigmoid(read_logit.float()).to(dtype)`, matmul against the streams, `.to(norm.weight.dtype)`, then RMSNorm | official-wide_residual.txt WideResidualReadout.read |
| active implementation on gfx1151 | the torch fallback; the fused kernel is taken only when `current_platform.is_cuda()` | official-wide_residual.txt wide_reads |
| streams dtype | bf16 | params.json has no residual_in_fp32; `getattr(config, 'residual_in_fp32', False)` |
| gate dtype | BF16 as published | E09 expected table |

Both published paths round the read factor to the stream dtype and round the mix to the norm
weight dtype before the norm: the torch matmul returns bf16 and the fused kernel does
`mix.to(w.dtype)`.

## 4. Declared contract, and the exact missing operator or metadata

Eleven decisions are unnamed by any supplied source. The harness refuses to run unless each is
named, and the reject path is part of the replay (exit 3, ledger printed, `native_ledger.txt`
written).

| # | declared choice | exact missing operator or metadata |
|---|---|---|
| 1 | wo reduce: fp32 left fold, one bf16 rounding | the all-reduce itself: vLLM `RowParallelLinear.reduce_results` / `tensor_model_parallel_all_reduce` (official-model.txt:379, 543) is not in the supplied excerpts; its dtype, accumulation and rank order are unnamed |
| 2 | wo dot: fp32, increasing k, no fma | the `o_proj` `apply()` kernel: no GEMM source for `attention.wo` is supplied, so accumulation order and split-k are unnamed |
| 3 | head-major assembly | `MistralGDPAttention.forward`'s reshape into the o_proj input; the class is not in the supplied excerpts. Strongest qualified reference: sglang-nemotron_shortcut.txt:332-334 (`core = core.reshape(-1, self.value_dim)`, then the gated norm, then `out_proj`), with `out_proj` a `RowParallelLinear(input_size=gdp_value_dim, output_size=hidden_size)` at :292-293 |
| 4 | update rounded to bf16 before the write | the update's dtype entering the write depends on the unnamed all-reduce dtype |
| 5 | write: one rounding (`addcmul` store) | ATen's `addcmul` opmath for bfloat16; the formula is pinned, the number of roundings is not |
| 6 | gates rounded to bf16 | pinned to `.to(residuals.dtype)`; what that rounding does to the product is not supplied |
| 7 | gate sigmoid: fp64 exp rounded once | `torch.sigmoid` and `tl.sigmoid` implementations |
| 8 | read: plain fp32 adds, s = 0,1,2 | the HIP-active torch matmul accumulation over the R streams |
| 9 | mix rounded to bf16 before the norm | inferred from the matmul output dtype, not quoted |
| 10 | RMSNorm: single rounding of (x*r)*w | vLLM `layernorm.py` is not in the supplied excerpts |
| 11 | rsqrt: fp64 sqrt+divide rounded once | the active RMSNorm's rsqrt implementation |

Two further gaps are metadata, not choices: E09's `Spec` does not carry `norm_eps` or
`wide_residual.retention.max_forget` (both are carried here as constants from params.json), and
no source in this input set pins the AMD/HIP routed or mixer kernels.

## 5. Results

### 5.1 Handoff and gates

| check | observed |
|---|---|
| E11 interface handoff | `ffn_in` 384 words IDENTICAL between this lane's read+norm and E11's `run_epilogue` |
| E11 epilogue digest | MATCH `d365ab312b7de260f1938eb7319cf3e335234133994353272aedde10f7e64e82` |
| E11 E10-output digest | MATCH `956d53e04628051400482eaaae4a8fbf9a1d92f7482c15ad3323f8bbca783681` |
| a120 per-head producer | 15,360 words, 0 non-finite |
| rank-local wo spans | r0 [64,896] heads[0,14); r1 [64,832] heads[14,27); r2 [64,832] heads[27,40) |
| reject path (no `--set`) | exit 3, ledger printed, no operator output written |

### 5.2 Independent oracle

The oracle parses the generated shard itself, rebuilds the rank-local blocks from the published
tensor and the ownership rule alone, and predicts every emitted byte. It never reads native output
to form an expectation. All 43 checks passed: the declared run and its three pieces, the E11
handoff, 15 alternates, 13 controls, both E11 digests and 8 traffic identities.

The two fma alternates are predicted as identical to the declared run **from a checked premise**,
not from the general claim E11 recorded: all 983,040 wo dot products and all 1,152 read products
are exactly representable in fp32 on this fixture, which is what makes fma equal multiply-then-add.
me2 has a counterexample to the general claim, so the premise is checked rather than assumed. The
fp32-sigmoid alternate is predicted the same way, from a checked bf16 rounding margin on every gate.

### 5.3 Declared alternates (one knob changed)

| alternate | result | alternate | result |
|---|---|---|---|
| wo_reduce bf16 element-wise | DIFFERS | gate_sigmoid fp32 | same (margin-checked) |
| wo_reduce descending | same | read fma | same (premise-checked) |
| wo_reduce tree | same | read fp32 factor | DIFFERS |
| wo_dot fma | same (premise-checked) | mix kept fp32 | DIFFERS |
| head_layout dim-major | DIFFERS | norm round x*r before w | DIFFERS |
| update fp32 carry | DIFFERS | rsqrt fp32 | same |
| write op-by-op bf16 | DIFFERS | gate_round fp32 | DIFFERS |
| write fused fp32 | DIFFERS | | |

The two reduction-order alternates are not discriminating on this fixture; the minimal
counterexample (1, 2^-24, -1) is emitted by the harness and does differ, so the order is live in
general and unpinned.

### 5.4 Adversarial controls

| family | control | result |
|---|---|---|
| stale alternate stream | read mixes stream 1's pre-write value | DIFFERS |
| stale alternate stream | token t takes token t-1's stream 1 row | DIFFERS |
| swap write/read | attention write gates and ffn read factors exchanged | DIFFERS |
| swap write/read | write gate taken from the read logits | DIFFERS |
| projection transpose | rank-local wo block indexed as [cols][rows] | DIFFERS |
| projection transpose | per-head block assembled dim-major | DIFFERS |
| projection transpose | wo published as [vv, D] | REFUSED at parse: `shape differs from expected at dim 0` (ERR_SHAPE) |
| wrong casts | update not rounded to bf16 | DIFFERS |
| wrong casts | gates not rounded to bf16 | DIFFERS |
| wrong casts | mix not rounded to bf16 | DIFFERS |
| wrong casts | read factor not rounded to bf16 | DIFFERS |
| wrong casts | rank partials rounded to bf16 before the reduce | DIFFERS |
| wrong casts | x*r rounded to bf16 before the norm weight | DIFFERS |
| non-finite input | one NaN and one +inf in stream 1 | DIFFERS, 64 of 384 `ffn_in` words non-finite |

Every required family is caught. The transposed read is the sharpest of them: it stays inside the
fetched block for every rank (largest index `rows*cols-1`), so nothing but the arithmetic can
catch it.

### 5.5 Traffic, including temporary buffers

Miniature, per call and per 6 tokens, verified by the oracle against arithmetic identities:

| item | bytes |
|---|---|
| wo weights read once per call | 327,680 |
| per-head outputs consumed (6 tokens) | 30,720 |
| streams read / written / re-read | 2,304 each |
| temporaries (assembled input, partials, reduced sum, update, mix, gates) | 39,204 |
| cross-rank payload contributed | 4,608 |
| normed routed input written | 768 |

Published geometry (D=5632, vv=2560, R=3, 3 ranks), per token, from me7_shapes.py:

| item | B/token |
|---|---|
| per-head recurrent outputs read | 5,120 |
| assembled wo input (temporary, harness-side) | 5,120 |
| pre-write streams read, post-write streams written, post-write streams re-read | 33,792 each |
| rank-local partial sums (fp32, 3 ranks) | 67,584 |
| reduced update (bf16) | 11,264 |
| read mix (fp32) | 22,528 |
| normed routed input written | 11,264 |
| gate vectors (replicated) | 36 |
| **total activation and stream traffic** | **224,292** |

`wo` weight bytes per rank per call are 10,092,544 / 9,371,648 / 9,371,648 (28,835,840 total), so
the weights dominate the activation traffic by 128.6x at batch 1. The cross-rank payload is 22,528 B
per rank per token under the declared fp32 contract and 11,264 B if the partials are bf16 on the
wire; a ring all-reduce moves 2(R-1)/R of that per rank. These are byte counts, not timings.

## 6. Findings

**F1. The write's rounding count is load bearing and the two lanes disagree (L3).** The supplied
source pins the write *formula* - a single `torch.addcmul` - but not how many roundings the
bfloat16 path performs. This lane declares one rounding (the addcmul computes in fp32 and rounds at
the store); E11's declared `write_mode=torch-bf16` rounds the product and then the sum. The
alternate differs on this fixture. Because this lane's write is what E11's read consumes, E
integration must pick one before wiring the two together. Neither is established by the supplied
excerpts; the missing metadata is ATen's `addcmul` opmath for bfloat16.

**F2. Published layer 0 has no routed sublayer (L1, header evidence).** params.json's pattern and
the 13 published header captures agree on all 56 layer positions, and they show layer 0 as a bare
GDP block, layers 1 and 3 as dense FFN, layer 5 as MQA+MoE and layer 7 as the first GDP block with
a routed sublayer. me2's layer-0 attention input therefore cannot be followed by a routed read at
layer 0; any lane that wants the GDP->routed transition has to start at layer 7.

**F3. The head-unit split is what makes the per-head outputs usable per rank (L1).** Rank r's
`wo` columns are exactly the v-heads rank r's recurrence owns - 14/13/13 heads, 896/832/832
columns - so the recurrent output enters the projection with no reordering, no gather and no extra
copy. The stage re-checks the tiling and the split rule rather than trusting the descriptor.

**F4. One non-finite stream element destroys the whole token (L3).** A single NaN and a single +inf
inside one stream make all 64 words of that token's `ffn_in` non-finite, exactly as me2 and E11
found for their own extremes.

**F5. The transposed projection is caught twice, once by shape and once by arithmetic (L3).** A
transposed *publication* is refused by the loader at parse time with `ERR_SHAPE`; a transposed
*read* of the rank-local block is silent and in bounds for every rank, and changes every output.

## 7. What this does not show

- No timing, no tok/s, no prefill, no TTFT, no concurrency, no GPU, no RDMA, no device kernel.
- No real payload. The fixture is a miniature published container generated from M's own expected
  table: names, dtypes, shapes, ownership and the head-unit split are exercised; published values
  are not.
- No assumption that the target computes any of this. Every rounding point is this lane's declared
  contract, and the eleven decisions in section 4 are unnamed by the supplied sources.
- The per-head outputs come from a120's `candidate` on this lane's synthetic parameters; a120's own
  tape hash is not reproduced here and a120's declared hypotheses are not re-litigated.
- Nothing here touches E6's in-projection work.

## 8. Falsifiable conditions for a 3x claim

Nothing in this lane supports a 3x decode or prefill claim, and no phase fraction is measured
anywhere in this packet. For a matched baseline with unchanged useful work and fixed overlap, 3x
needs `f(1 - 1/s) >= 2/3 + h` for exposed fraction f, phase speed s and added cost h; no f exists
here. The structural reason a change inside this operator cannot move a decode step: it moves
224,292 B/token of activation and stream traffic against 28.8 MB of `wo` weight bytes per call at
batch 1. The one fusion lever in this lane is closed on the target - the fused
write+read+norm kernel is CUDA-only, so on gfx1151 the write, the read and the norm stay three
launches.

[Local workflow details omitted.]

The descriptor half (names, dtypes, head-unit splits, replicated glue) is specific to this published
container. The numerics findings are specific to this operator's shape. sglang-nemotron_shortcut.txt
[Local workflow details omitted.]
(section 4, item 3) and for the o_proj being a row-parallel linear whose input is head-sharded, but
it is not evidence about vLLM's own layout or rounding.

## 10. Smallest next implementation

Pin the two decisions that no amount of host arithmetic can settle: the `wo` all-reduce's dtype
and order, and the `o_proj` `apply()` accumulation, against the real kernel source; then settle
the `addcmul` rounding count with E11. After that, the same operator can be pointed at published
layer 7 spans with real payload bytes on a build machine, still without a GPU.

## 11. Blockers

Eleven decisions are unnamed by any supplied source and the harness refuses to run without them.
Beyond that, the AMD/HIP routed and mixer kernels are pinned by nothing in this input set, so no
correctness claim about the real path is possible from these excerpts.

## 12. Handoff

To coordinator E: the stage is additive and self-contained in work/me7; it modifies no input file
and needs only the three include paths the run script sets. Run `bash me7_run.sh`. The three
things worth acting on are F1 (the write rounding conflict with E11), F2 (layer 0 has no routed
sublayer, so the GDP->routed transition starts at layer 7) and the reject ledger in section 4.
Paired independent review under review policy remains outstanding. No hardware, no
deployment, no merge, no approval.
