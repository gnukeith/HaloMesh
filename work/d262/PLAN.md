# D262 PLAN — bind the 3 x 5632 wide-residual READ to the supplied upstream operations

Owner `work/d262` only, lock 4 (`flock -x <cycle>/limits/4 taskset -c 4 COMMAND`), one job,
`ulimit -c 0 -f 16384 -v 665600`, `TMPDIR=$PWD`, `PYTHONDONTWRITEBYTECODE=1`.
Strict flags: `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.
Dev CPU only. No HIP/Cargo/network/services/targets/real payloads/approvals/commits/delegation.
Evidence level L1 (math/ordering) + L3 (host). Native arithmetic parity is NOT established.
No speed, TTFT, decode, prefill or model-gain claim is made or may be inferred.

## 1. Decision, inputs, and what ME15 left open

ME15 proved the read operation body was absent from its assigned sources and published a
conjectural read: `w_s = 2*sigmoid(read_logit_s)` (copied from the write gate), no BF16 cast
of the weight, separate `mul` + `add`, and no RMSNorm. D262 has the actual upstream excerpt
`cycle/neurons/official-wide_residual.txt` and must replace that conjecture with the exact
supplied equation, then stop at the first irreducible unsupported operation.

Inputs (all verified accessible at outset; hashed in `inputs.sha256`, pinned manifests checked):
`Q/me15`, `Q/me14`, `Q/d245`, `P/params.json`, 13 `P/flash/*-header.bin` metadata only,
`cycle/neurons/official-wide_residual.txt`, `official-model.txt`, `official-moe.txt`,
`official-mlp.txt`, `M` (`e09/kernels/runtime/src/hm_ml5`). The transitive pinned headers
required to compile the assigned `Q/me14` bridge (`e-match`, `d199`, `d187`, `d186`, `e224`
kernels) are build-only dependencies, hashed and disclosed, never used as new evidence.

## 2. Exact upstream equations being bound (read from the supplied excerpts)

From `official-wide_residual.txt` (`_fused_wide_read_rms_norm_kernel`, `_rms_norm_store`,
`WideResidualReadout`, `WideResidualConnection`, `wide_reads`):

* Read factor: `logit = load(read_logit[s]).to(f32)`;
  `factor = div_rn(1, 1 + exp(-logit))` — **sigmoid, NOT 2*sigmoid**.
* Cast order: `factor.to(x.dtype).to(f32)`; `x.dtype` is BF16 (`residual_in_fp32` absent from
  `P/params.json`; model default false; weights BF16).
* Mix: `mix = +0.0f`; for `s = 0,1,2` ascending:
  `mix = fma(factor_bf16_as_f32, x_as_f32, mix)` — fused multiply-add, single rounding.
* Dual reads (`READ2`): `mix2` uses `read_logit2`, same loaded `x`, same loop.
* RMSNorm (`_rms_norm_store`): `w = norm.weight` BF16; `x = mix.to(BF16).to(f32)`;
  `variance = div_rn(sum(x*x over BLOCK_SIZE=8192 lanes, H=5632 masked), 5632)`;
  `out = (x * rsqrt(variance + eps) * w_f32).to(BF16)`; `eps = config.rms_norm_eps = 1e-5`.
* Write/retention (`WRITE`): `update = update_f32 + extra_f32`; `write = sigmoid(write_logit)*2.0`
  in f32 (no BF16 cast); `retention = fma(sigmoid(-retention_logit), -max_forget, 1.0)` in f32;
  `x_new = fma(update, write, x_f32 * retention).to(BF16)`. `max_forget = 0.1`.
* Eager separate path (`wide_reads` non-CUDA branch): `factors = sigmoid(read_logit.float())`,
  `torch.matmul(factors.to(residuals.dtype), residuals)` (BF16 matmul), then `RMSNorm` class
  (body not supplied), and `connection.write` (BF16 write/retention, BF16 `residuals*retention`,
  addcmul).

## 3. Work built and falsifiers

1. A host C++ executable `d262.cpp` that:
   - builds the real ME14 join (`me14::join`) on the pinned fixture for `T=1,2,4,8` (two
     distinct experts, pinned W2 oracle checked, same recipe as ME15) and uses the actual
     `streams_out[T][3][5632]` BF16 bytes as input;
   - transcribes the upstream fused read + next RMSNorm (single and dual read) with strict IEEE
     host ops and exact casts; an independently written second implementation cross-checks it;
   - checks ME14 `streams_out` against the upstream fused write/retention equation bitwise;
   - compares against: ME15 conjectural read; plausible eager/separate `read_normed` path;
     separate `mul+add` vs FMA; different BF16 cast orders;
   - probes read_logit variance (unequal/equal/sign/extreme/BF16-midpoint), retention cast
     order, epsilon sensitivity, dual reads, stream swizzles/layout, sign/extreme/BF16 midpoint
     stream values;
   - scans all 65,536 BF16 logits to test whether the unspecified `exp` rounding is observable
     after the pinned BF16 factor cast;
   - locates the first irreducible unsupported operation in dataflow order and gives an exact
     counterexample where two source-consistent host realizations differ, then stops there;
   - counts exact bytes and arithmetic per T and for the full T=1..8 matrix.
2. `inputs.sha256`, `manifest.sha256`, `run.sh`, `results.txt` / `results_clang.txt`, `REPORT.md`.

Falsifier: if the bound path disagrees with the independent transcription on any word, if ME14
`streams_out` disagrees with the upstream fused write equation, if any negative control fails
to change bits, or if no source-consistent counterexample for an irreducible unsupported
operation can be produced, the corresponding claim is withdrawn and reported as FAIL.

## 4. Negative / edge controls

Wrong read gate (`2*sigmoid`), no factor BF16 cast, separate mul+add, wrong eps, wrong divisor
(8192 vs 5632), missing mix BF16 cast, swapped dual-read pairing, stream permutation/layout
swap, stale (pre-write) streams, signed zero, extreme BF16 values, BF16 midpoint ties,
non-finite logits/streams.

## 5. Limits and non-claims

No upstream code is executed. Host values are not device arithmetic parity. No real weights,
payloads, targets, or speed claims. Only `work/d262` is written; build objects/binaries are
removed on exit.
