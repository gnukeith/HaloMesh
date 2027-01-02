# D262 REPORT — bind the 3 x 5632 wide-residual READ to the supplied upstream operations

Lane `work/d262`, core 4, one job, `flock -x <cycle>/limits/4 taskset -c 4 COMMAND`,
`ulimit -c 0 -f 16384 -v 665600`, `TMPDIR=$PWD`, `PYTHONDONTWRITEBYTECODE=1`.
Strict `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.
Dev CPU only. No HIP, Cargo, network, service, hardware, real weights, payloads, approvals,
delegation or commits. Evidence level **L1 (math/ordering) + L3 (host)**.
**Native device arithmetic parity is NOT established.** No speed/TTFT/decode/prefill/model-gain
claim is made or may be inferred.

## 1. Disposition

**PASS** — `RESULT: PASS checks=59 failures=0`, g++ 16.2.1 and clang++ 23.1.8 byte-identical
output (`results.txt` == `results_clang.txt`). One g++ run cost about `elapsed=6.5 s`,
`maxrss~73 MB` across repeated deterministic runs (`time.txt` holds the latest run's exact
`elapsed`/`maxrss`), one core, one job.

The upstream excerpt **does** define the read body that ME15 lacked. ME15's conjectural read
is replaced by the actual supplied equation:

* `factor_s = div_rn(1, 1 + exp(-read_logit[s]))` — **sigmoid, not `2*sigmoid`**
  (`WideResidualReadout.read` and `_fused_wide_read_rms_norm_kernel`).
* `factor_s` is cast to `x.dtype` (BF16) and back to f32 **before** the mix.
* `mix = +0`; for `s = 0,1,2` ascending:
  `mix = fma(factor_s_bf16_as_f32, x_bf16_as_f32, mix)` (single rounding).
* Next RMSNorm (`_rms_norm_store`): `x = mix.to(BF16).to(f32)`;
  `variance = div_rn(sum(x*x over BLOCK_SIZE=8192 lanes, H=5632 masked), 5632)`;
  `out = (x * rsqrt(variance + eps) * weight_f32).to(BF16)`; `eps = 1e-5`
  (`P/params.json norm_eps`).
* Dual reads (`READ2`): same loaded `x` drives two `read_logit`/weight/eps triples in the same
  stream loop, then two `_rms_norm_store` calls.
* Write/retention (already produced by ME14, now checked): `write = 2*sigmoid(write_logit)`
  f32 (no BF16 cast), `retention = fma(sigmoid(-retention_logit), -max_forget, 1.0)` f32,
  `x_new = fma(update, write, x_f32 * retention).to(BF16)`.

ME14's actual `streams_out[T][3][5632]` BF16 equals this upstream fused write equation
**bitwise (0 differing words)** on T=1,2,4,8. Feeding those actual bytes into the bound reader
and next RMSNorm gives 0 differing words against an independently written transcription.

**First irreducible unsupported operation in the source-explicit fused path:**
`tl.sum(x*x, axis=0)` over `BLOCK_SIZE=8192` lanes. The reduction tree/order is not specified
by the supplied source, and two source-consistent host realizations change **actual ME14 T=2
output bits**: 3 of 11,264 words differ, first word 2308 `0x3e76` (sequential) vs `0x3e75`
(balanced tree over 8192), variance word0 `0x41386a04` vs `0x41386a31`. A clean synthetic
BF16 counterexample also exists (88 differing words; variance `0x3b3a2e8c` vs `0x3b3a34d6`;
first index 43 `0x3c4b` vs `0x3c4a`). We stop there: we do not invent a Triton reduction order
or claim device parity. `tldevice.rsqrt` is the next unsupported precision point (exact
counterexample below); the eager path's `torch.matmul`/`RMSNorm` internals are likewise not
supplied and show the same reduction-order sensitivity.

## 2. Single command and inputs

```
cd work/d262 && bash run.sh
```

`run.sh` verifies `inputs.sha256` (63 files: assigned Q/me15, Q/me14, Q/d245, P/params.json,
13 P/flash header metadata files, four cycle/neurons official excerpts, M loader files, and
the transitive pinned headers required to compile the assigned ME14 bridge), verifies the
`me15`, `me14`, `d245` manifests, builds with the strict flags under lock 4, runs under the
limits, repeats with clang++, requires byte-identical output, writes `manifest.sha256`, and
removes every object/binary on exit.

Header metadata (`headers.txt`, own scan of the 13 pinned shards, 77,432 tensors) confirms:
`layers.N.{attention_connection.reader,ffn_connection.reader,shortcut_moe_reader}.read_logit`
BF16 [3], `wide_residual_readout.read_logit` BF16 [3],
`{attention_norm,ffn_norm,shortcut_moe_pre_norm}.weight` BF16 [5632],
`routed_expert_norm.weight` BF16 [1536]. `P/params.json`: dim 5632, norm_eps 1e-5,
num_residuals 3, max_forget 0.1, routed_scale 3.16. No `residual_in_fp32` key; the model
default is false, so streams are BF16.

Inputs are read-only; no upstream code was executed. The ME14 bridge's transitive headers
(`e-match`, `d199`, `d187`, `d186`) are build-only dependencies of the assigned `Q/me14`
artifact, hashed and disclosed, never used as new evidence.

## 3. Actual ME14 output -> reader -> next RMSNorm, T=1,2,4,8

Fixture: same pinned recipe as ME15 (`Q/e-match` generator + pinned W2 kernels, `d187` plan,
`d199`/`d175` combine; two distinct experts 170 and 342 per token; pinned W2 oracle checked;
write/retention logits `{0.25,-0.75,1.5}` / `{1.25,-0.5,0.125}`). Read logit main triple is
ME15's BF16 `{0xbfe8,0xbff3,0xbff3}` (expanded to f32). Next RMSNorm weight is a deterministic
synthetic BF16 [5632] weight (checkpoint shape/dtype pinned; values synthetic).

| T | words | streams fnv | bound fnv | indep diff | ME15 mix diff (first) | ME15 normed diff (first) | sep mul+add vs FMA | eager read vs fused | write fused vs ME14 | write eager vs ME14 |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5,632 | `e962e0c1b4aeef2a` | `d3413398e30e452d` | 0 | 5,632/5,632 (0) `c0db`/`c05b` | 2,008 (5) `bc6e`/`bc6c` | 0 | 0 | 0 | 5,633 (10) `40cd`/`40cc` |
| 2 | 11,264 | `589f9893d8421b9f` | `20c5c88f79ac39b3` | 0 | 11,264/11,264 (0) `c065`/`bfe5` | 4,081 (2) `3e8f`/`3e90` | 0 | 0 | 0 | 11,363 (1) `40a1`/`40a2` |
| 4 | 22,528 | `9233c9c871b6f04b` | `4e4cccd4eb8452df` | 0 | 22,528/22,528 (0) `c02e`/`bfae` | 8,228 (0) `3ef4`/`3ef3` | 0 | 0 | 0 | 22,585 (2) `c07f`/`c07e` |
| 8 | 45,056 | `d40a7f65f43cd352` | `f0635177a7715406` | 0 | 45,056/45,056 (0) `c0cf`/`c04e` | 16,662 (3) `3e61`/`3e62` | 0 | 0 | 0 | 45,081 (4) `c153`/`c152` |

Totals: 84,480 words; independent transcription diff **0**; ME15 conjectural normed diff
**30,979**; ME14 write fused diff **0** (168,896 words checked); eager write diff **84,662**;
separate mul+add vs FMA **0**; eager read vs fused **0** under the same reduction order.

Why separate mul+add equals FMA in the read mix: `factor_q` and `x` are both BF16; their
product has at most 16 significand bits and is exact in f32, so `fma(factor_q,x,mix)` and
`mix + (factor_q*x)` coincide for finite non-overflow products. This is an L1 argument
confirmed on all 84,480 actual words. ME15's error was the gate (`2*sigmoid` vs `sigmoid`),
the missing factor BF16 cast, the missing mix BF16 cast and the missing next RMSNorm — not
FMA vs separate mul+add.

## 4. Probes (expected vs observed, all executed)

| Probe | Expected | Observed |
|---|---|---|
| read_logit variance stats | unequal/equal/extreme distinguished | main `{0xbfe8,0xbff3,0xbff3}` mean -1.8698 var 0.001641, factors BF16 `3e10,3e05,3e05`; probe `{0.5,-1,2}` var 1.5, factors `3f1f,3e8a,3f61`; equal var 0; extreme `{100,-100,0}` var 6666.67, factors `3f80,0000,3f00` |
| all 65,536 BF16 logits: exp double vs expf | test whether source-unspecified `exp` is observable | read factor BF16 diff **0**; write f32 gate diff **0**; factor cast RNE vs trunc differs **3,590** logits, first `0x3c01` RNE `3f01` vs trunc `3f00` |
| BF16 midpoint factor, even tie | RNE picks even | logit f32 `0x3c00000b`, sigmoid `0x3f008000`; RNE `3f00`, RHU `3f01`, trunc `3f00`; RNE-vs-RHU output diff 1,828 (first 0 `be9c`/`be9d`) |
| BF16 midpoint factor, odd tie | RNE picks even, trunc picks odd | logit f32 `0x3cc001e2`, sigmoid `0x3f018000`; RNE `3f02`, RHU `3f02`, trunc `3f01`; RNE-vs-trunc output diff 2,483 (first 0 `be9f`/`be9d`) |
| BF16 midpoint mix | RNE vs trunc changes output | `mix_f32=0x3f818000` (1.01171875) -> RNE `3f82`, trunc `3f81`; output diff 285, first 23 `bf86`/`bf87` |
| missing mix BF16 cast | changes output | diff 154, first 96 `3fae`/`3faf` |
| epsilon pin | eps=1e-5 vs 1e-6 vs 0 changes small-variance output | 1e-5 vs 1e-6 diff 5,627 first 0 `bcda`/`bda8`; eps=0 diff 5,627 first 0 `bcda`/`beb9` |
| divisor pin | /5632 vs /8192 changes output | H=5632 var `41100000` inv `3eaaaaa5`; BLOCK=8192 var `40c60000` inv `3ecdd4e2`; diff 5,627 first 0 `bf99`/`bfb9` |
| dual reads | fused single loop == two single reads; wrong pairing differs | fused vs two singles diff **0** on all T (11,264/22,528/45,056/90,112 words); wrong pairing diff 5,621/11,239/22,478/44,960; shared stream load saves 33,792/67,584/135,168/270,336 B vs two passes |
| dual eps2 | independent second epsilon | read1 diff 0; read2 eps2 1e-5 vs 1e-6 diff 5,629 first 0 `bb5b`/`bc29` |
| stream swizzles on actual T=2 | permutation changes bits with unequal logits | identity 0; reverse 6,882 (first 0 `3f21`/`3f20`); cyclic 6,906 (first 2 `3e8f`/`3e91`); swap01 6,906 (first 2 `3e8f`/`3e91`); equal-logit reverse control **0** |
| layout pin | stream-major [S][T][H] differs from [T][S][H] | diff 11,216/11,264 first 0 `3f21`/`3ed5` |
| sign/extreme stream probe | ±0, ±1, ±max, ±min subnormal exercised | fnv `c6db60b0a94e0603`, var `7f800000` (overflow), inv `00000000`, nonfinite 0, first words `0000,0000,8000` |
| non-finite logit probe | ±inf, NaN behavior exposed | factors BF16 `3f80,0000,7fc0`; normed nonfinite 5,632, first 0, first words `7fc0,7fc0` |
| extreme finite logit probe | {100,-100,0} factors exact | factors BF16 `3f80,0000,3f00`; fnv `7aaa6a87a3021383`, var `7f800000`, inv 0, first words `8000,8000` |
| retention formula | fma vs separate differs on some logits | 167 of 65,536 BF16 logits differ; first `0x3530` fma `3f733333` vs sep `3f733334`; output probe retention_logit `0x3530`, stream `0x4c3e`: fma out `4c34` vs sep `4c35` |
| retention cast order | fused f32 vs eager BF16 changes output | stream `0x3aa3` fused `3fa0` vs eager `3f9f`; formula rl=0 retention `3f733333` BF16 `3f73` |
| write gate cast order | fused f32 vs eager BF16 changes output | write_logit `0x3b85`, write_f32 `3f804280`, gate_bf16 `3f80`, update `3ff8`: fused `3ff9` vs eager `3ff8` |
| eager path variants on actual T=2 | library reduction order matters | eager FMA vs fused 0; eager FMA vs separate 0; eager sequential vs tree variance diff **3**, first 2308 `3e76`/`3e75` |

## 5. First irreducible unsupported operation (stop point)

In dataflow order after the actual ME14 `streams_out` bytes:

1. `exp` in the read factor (`tldevice.exp`): source does not pin device precision. Exhaustive
   scan over all 65,536 BF16 logits (the checkpoint dtype) finds **0** difference between
   double-rounded `exp` and libm `expf` in the BF16 read factor, and **0** in the f32 write
   gate. It is not observable on this checkpoint domain under these two 0.5-1 ulp realizations,
   though a coarser device `exp` remains unproven.
2. Factor BF16 cast, mix FMA, mix BF16 cast: positions pinned by source; midpoint probes pin
   RNE tie-to-even vs RHU/trunc; FMA vs separate mul+add provably identical for BF16 products.
3. **`tl.sum(x*x, axis=0)` over `BLOCK_SIZE=8192`: irreducible unsupported reduction order.**
   Exact counterexample on **actual ME14 T=2 bytes**: sequential vs balanced-tree-8192 gives
   3 differing BF16 words of 11,264, first word 2308 `0x3e76` vs `0x3e75`, variance word0
   `0x41386a04` vs `0x41386a31`. Synthetic witness: `x0=0x4080` (4.0), `x_i = 0x3A00 +
   ((i*7) % 64)` for `i>=1`, H=5632: `var_seq=0x3b3a2e8c`, `var_tree8192=var_pair=
   var_warp512=0x3b3a34d6`, `inv_seq=0x4195d470`, `inv_tree=0x4195d1ea`, 88 differing words,
   first index 43 `0x3c4b` vs `0x3c4a`. We stop here and do not choose a device tree.
4. Next unsupported precision point: `tldevice.rsqrt`. Synthetic witness: `x=8.3125`
   (`0x4105`), weight `-1.078125` (`0xbf8a`), `var=0x4230e3d4`, `inv_double=0x3e19fc27` vs
   `inv_float=0x3e19fc26`, output `bfad` vs `bfac`; on actual T=2 double-vs-float rsqrt diff is
   0. This is after (3) in dataflow order.
5. Stock non-CUDA/eager path: `wide_reads` selects the eager branch unless
   `current_platform.is_cuda()` (target gfx1151 is non-CUDA), and the supplied excerpt does not
   contain the `RMSNorm` class body or torch.matmul internals. Our plausible eager model equals
   the fused path only when assigned the same reduction order; changing its RMSNorm variance
   to tree changes actual T=2 at the same word 2308 (`3e76` vs `3e75`). So the stock target
   path has the same first irreducible ambiguity plus an unsupplied RMSNorm body.

After stopping, the kernel's `QUANTIZE` MXFP8 branch (e4m3 + swizzled e8m0 scales) and the next
projection (`wq`/etc., d245 blocker #1) are intentionally not claimed or modelled.

## 6. Cost (exact logical counts; model counts, not speed)

Read + next RMSNorm on the actual ME14 bytes (single read; ME14 write already done).
`stream_load` is `T*3*5632*2` B; `logit_load` is `T*3*4` B (f32 param loads; unique checkpoint
is 6 B BF16); `weight_load` is `T*5632*2` B logical (unique weight 11,264 B); `out_store` is
`T*5632*2` B. Cache reuse is unknown and not assumed.

| T | stream_load | logit_load | weight_load | out_store | total global | fma | muls | adds | divs | exps | rsqrt | bf16 casts |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 33,792 | 12 | 11,264 | 11,264 | 56,332 | 16,896 | 16,896 | 5,636 | 4 | 3 | 1 | 11,267 |
| 2 | 67,584 | 24 | 22,528 | 22,528 | 112,664 | 33,792 | 33,792 | 11,272 | 8 | 6 | 2 | 22,534 |
| 4 | 135,168 | 48 | 45,056 | 45,056 | 225,328 | 67,584 | 67,584 | 22,544 | 16 | 12 | 4 | 45,068 |
| 8 | 270,336 | 96 | 90,112 | 90,112 | 450,656 | 135,168 | 135,168 | 45,088 | 32 | 24 | 8 | 90,136 |
| **total** | **506,880** | **180** | **168,960** | **168,960** | **844,980** | **253,440** | **253,440** | **84,540** | **60** | **45** | **15** | **169,005** |

Dual-read + 2 RMSNorms at T=8: `stream_load=270,336` (shared once), `logit_load=192`,
`weight_load=180,224`, `out_store=180,224`, `total_global=630,976`, `fma=270,336`,
`muls=270,336`, `adds=90,176`, `divs=64`, `exps=48`, `rsqrt=16`, `bf16_casts=180,272`.
The second read adds 180,224 B of weight/out/logit global traffic and 135,168 FMA while reusing
the 270,336 B stream load (saving 270,336 B vs two separate passes).

## 7. Gaps and uncertainties

* Native device parity is not established; `tl.sum` reduction order and `tldevice.rsqrt` (and
  possibly a coarser `tldevice.exp`/`tl.sigmoid` than the two host implementations tested) are
  not pinned by the supplied excerpt.
* `tl.sigmoid` used by the write/retention branch is an intrinsic; ME14's `streams_out` matches
  our explicit `1/(1+exp(-x))` transcription bitwise on all T, but the device implementation is
  not supplied.
* Eager `torch.matmul`/`RMSNorm`/`addcmul` internals are not supplied; the eager write diff
  (84,662 words) and eager read comparison depend on our plausible host model of those library
  ops, not on upstream execution.
* `P/flash` headers pin dtypes/shapes only; read_logit values in the probes are synthetic (the
  main triple is ME15's BF16 triple, not a real checkpoint payload). Next RMSNorm weights are
  synthetic BF16 [5632].
* MXFP8 `QUANTIZE` output layout and the next projection are out of scope after the stop point.
* No real weights, payloads, targets, hardware, or timing were used.

## 8. Integration and named next test for coordinator E

`work/d262` is standalone; `d262.cpp` calls `me14::join` directly and consumes
`JoinOut::streams_out` with no adapter. `run.sh` is the single reproducible command.

**Named next test (not run here):** on the target device, isolate only
`tl.sum(x*x, axis=0)` over the 8192-lane block for the T=2 counterexample row/vector and dump
the exact reduction tree/result (or compile the fused kernel for the target backend and compare
its normed word 2308 against `0x3e76` sequential vs `0x3e75` tree8192). That single scalar
witness decides the reduction order before any attempt to claim native read+RMSNorm parity;
keep the synthetic BF16 counterexample and the midpoint/eps/divisor/swizzle controls. If the
device tree is not accessible, the next blocker remains the RMSNorm variance reduction order
(and the unsupplied eager `RMSNorm` body on the non-CUDA branch), not the read gate/cast, which
is now bound to the supplied upstream equation.
