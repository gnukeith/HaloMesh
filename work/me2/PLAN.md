# E2 PLAN - layer-0 wide-residual read and RMSNorm on top of E1's native embedding

Assignment: work/me2 only. CPU core 7 (flock limits/7), one job, 650 MiB bound.
Read-only inputs: cycle/e09 loader sources (M), cycle/public (P), cycle/e11,
cycle/compare-v1/a115 (E1). No network, no HIP, no Cargo, no weights, no
[Local workflow details omitted.]

## 0. Decision

Does the published layer-0 attention input exist as an executable transition
from token IDs, and what does that transition fail to pin? E1 (a115) stops at
the three identical residual streams. The next real operator is
`wide_reads(streams, (WideRead(attention_wide_residual, input_layernorm, ...)))`
with no write: mix the three streams by the read factors, then RMSNorm. That
is exactly `normed`, the tensor `MistralGDPAttention(positions, normed, ...)`
consumes. This lane implements that one operator and nothing else.

## 1. Current full path and cost

Token IDs -> VocabParallelEmbedding row -> `repeat(1, 3)` -> [T,3,D] bf16
streams (E1, done). Then, per block, `wide_reads` with no write, then the
mixer. At published geometry D=5632, R=3 the streams carry 33,792 B/token, the
mix 11,264 B/token and the normed output 11,264 B/token; the two glue vectors
are 6 B and 11,264 B, replicated on every rank. Nothing in this operator is
weight-bandwidth bound: it is 3 reads and 1 write of stream bytes per token.

## 2. Work this increment does

One operator, end to end, on E1's unchanged fixture and loader:
ids -> streams -> layer-0 read factors -> fp32 mix -> bf16 mix -> RMSNorm ->
[T,D] bf16 normed attention input. Plus the E1 byte gate as a regression, an
independent Python oracle with its own safetensors parser, and six deliberate
mutants that must be caught.

## 3. Assumptions and status

Pinned by supplied source:
- P1 streams are bf16 (params.json has no residual_in_fp32; official-model.txt
  reads getattr(config, 'residual_in_fp32', False)).
- P2 at the first read all three streams are identical: hidden_states.repeat(1,
  num_residual_streams) (official-model.txt MistralLarge5Model.forward).
- P3 read factors = sigmoid(read_logit.float()) cast to the residual dtype, then
  a matmul against the streams (official-wide_residual.txt
  WideResidualReadout.read).
- P4 the mix is cast to norm.weight.dtype and fed to RMSNorm (read_normed).
- P5 layer 0's read has no write: wide_reads(streams, reads) with write=None.
- P6 on HIP the fused kernel is not taken; the torch fallback is active
  (wide_reads gates on current_platform.is_cuda()).
- P7 both published paths round the mix to bf16 before the norm (torch matmul
  output dtype; fused kernel `mix.to(w.dtype)`).

Declared here, each with an executed alternate or an insensitivity proof:
- D1 fp32 accumulation, left fold s=0,1,2, plain adds.
- D2 mix rounded to bf16 before the norm.
- D3 RMSNorm = mean of squares in fp32, r = fp32(1/sqrt(fp64 v + fp64 eps)),
  out = bf16(fp32(fp32(x*r)*w)), one rounding. Alternates: round x*r to bf16
  first; fp32 sqrt+divide.
- D4 sigmoid = fp32(1/(1+exp(-x))) with a fp64 exp. Fixture chosen so the bf16
  factor is unchanged by a 1e-7 relative perturbation of the sigmoid.
- D5 NaN canonicalised to 0x7fc0 at every bf16 rounding (v8 formats.hpp
  convention, as E11). Upstream's NaN payload is unpinned.
- D6 eps = 1e-5 from params.json; E09's Spec does not carry it.

## 4. Conditional opportunity and counterargument

Nothing here is a speed result and no phase fraction is measured. The
operator is 45,056 B/token of stream traffic at batch 1 and no weight bytes, so
even deleting it entirely cannot move a decode step that is dominated by weight
reads; 3x would need an exposed fraction f with f(1-1/s) >= 2/3 + h, and no f
is measured anywhere in this packet. The counterargument to any fusion claim:
the CUDA fused kernel that collapses write+read+norm into one launch is
unavailable on gfx1151, so the fusion lever in this lane is closed by P6.

## 5. Minimal disproof

- E1's published 576-byte stream gate must reproduce bit for bit.
- The oracle must be derived from the fixture bytes and the published contract
  only; it never reads native output.
- Six mutants (wrong rounding, mix kept fp32, residual order, scale, zeroed
  read logits, zeroed norm weight) must each be caught somewhere, and where
  they are provably not caught must be reported with the reason.
- Every declared alternate must be executed and reported DIFFERS or same.

## 6. Exactness

Explicit fp32 and bf16, round-to-nearest-even, `-ffp-contract=off
-fno-fast-math`. Every rounding point is named. Python's double is used as the
intermediate only where 53 >= 2*24+2 = 50 makes double rounding innocuous for
+ - * / and sqrt; that bound is stated in the oracle.

## 7. Independent validation

me2_oracle.py parses the generated safetensors itself, builds the streams from
the raw rows without any loader offset or rank math, and computes the expected
bytes from the contract. Every word is compared.

## 8. Future isolated hardware protocol (not run here)

Cross-compile the same operator for gfx1151 on a build machine, feed the same
fixture bytes, compare device read+norm against this host reference bit for bit
before any timing.

## 9. Retention and fallback

run.sh rebuilds, reruns and recompares from scratch and removes its scratch.
If a future loader revision changes the span geometry the run fails on the
descriptor census instead of computing something else.

## 10. Falsifiable conditions

Nothing in this lane supports a 3x claim. The conditions that would have to
hold first: D1-D6 fixed, the RMSNorm op order pinned by the real layernorm.py,
and the sigmoid rounding pinned by the real torch build.
