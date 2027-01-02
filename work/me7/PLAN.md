# me7 PLAN - recurrent per-head outputs -> native o projection -> wide write -> routed read+norm

Assignment: work/me7 only, in this isolated worktree. CPU core 9 (flock limits/9), one job,
650 MiB bound, 64 MiB scratch, TMPDIR = this folder, PYTHONDONTWRITEBYTECODE=1,
ulimit -c 0 -f 16384. Read-only inputs: cycle/compare-v1/a120 (E1 recurrence),
cycle/compare-v1/me2 (E2 wide read+norm), cycle/e11 (E11 MoE epilogue), cycle/e09 loader
sources (M), cycle/public (P). No network, no HIP, no Cargo, no weights, no payload bytes,
[Local workflow details omitted.]

## 0. Decision

Does the published transition exist as an executable operator between a120's per-head
recurrent outputs and E11's routed-sublayer interface, and what does it fail to pin?
a120 stops at the per-head gated-RMS output (40 heads x 64 bf16, pre-wo). E11 starts at
the wide streams of a MoE block. Between them the published decoder layer
(official-model.txt:524-575) runs: `self_attn(...)` -> `update` -> `connection.write_and_read(
residual_streams, update, None, (ffn_read,), reduce_update=...)` -> `ffn_input = ffn_result[1]`,
with ffn_read = WideRead(ffn_wide_residual, post_attention_layernorm, ffn_w1, store_normed=False).
This lane implements exactly that: per-head outputs -> head-major assembly -> rank-local
`attention.wo.weight` partials -> cross-rank reduce -> gated 3-stream write ->
routed read + RMSNorm -> the tensor E11's `run_epilogue` consumes. E6's in-projection work
(normed -> wqkv_gate -> a120's Projected) is NOT part of this lane and is not implemented here.

## 1. Current full path and cost

Per token at published geometry (D=5632, vv=2560, R=3, 3 ranks, 40 v-heads x 64):
per-head outputs 5,120 B; wo rank-local weight bytes 896/832/832 columns x 5632 x 2 B =
10.09/9.37/9.37 MB per rank; partials 3 x 22,528 B fp32; reduced update 11,264 B;
write reads 33,792 B and writes 33,792 B of streams; read re-reads 33,792 B and writes
11,264 B of normed rows. Weight bytes dominate by three orders of magnitude, so this
operator cannot move a decode step by itself; no phase fraction is measured anywhere in
this packet and none is assumed.

## 2. Work this increment does

One operator, end to end, on M's unmodified loader and E11's unmodified headers:
head-major assembly -> native wo spans -> reduce -> write -> read+norm -> E11 interface.
Plus: an E11 regression gate (E11's published epilogue digest must reproduce from this
harness), a120's `candidate` as the per-head producer, an independent Python oracle with
its own safetensors reader and its own index and rounding arithmetic, twelve adversarial
controls in four families, and a byte accounting that includes temporary buffers.

## 3. Assumptions and status

Pinned by supplied source: the write formula (official-wide_residual.txt
WideResidualConnection.write: write=2*sigmoid, retention=1-max_forget*sigmoid(-r), both
`.to(residuals.dtype)`, then addcmul); the read factors `.to(residuals.dtype)` and the
mix rounded to the norm dtype before the norm (both the torch fallback and the fused
kernel); the HIP-active path is the torch fallback (`current_platform.is_cuda()` gate);
the layer wiring above; wo's [D, vv] shape and its head-unit column split
(hm_ml5_loader.cpp:366-367); bf16 streams (params.json has no residual_in_fp32);
the gate dtype BF16; published layer 7 is the first GDP block with a routed sublayer
(verified against the 13 header captures, 0 of 56 layer positions disagree with
params.json's pattern).

Declared here, each executed as an alternate: head-major assembly; fp32 partials with
increasing k and no fma; fp32 left-fold reduce with one bf16 rounding; update rounded to
bf16 before the write; torch-bf16 op-by-op write; fp64 sigmoid rounded once; read factors
rounded to bf16; mix rounded to bf16; single-rounding RMSNorm; fp64 rsqrt rounded once.
Unpinned and therefore refused unless named: the wo all-reduce's dtype and order, the wo
GEMM's accumulation, the head-major reshape, the per-op rounding of torch bf16 elementwise
ops, vLLM's layernorm.py op order, and E09's Spec gaps (norm_eps, max_forget).

## 4. Conditional opportunity and counterargument

Nothing here is a speed result. The only fusion lever in this lane - collapsing write,
read and norm into one launch - is CUDA-only, so on gfx1151 the three stay three
launches. 3x would need an exposed fraction f with f(1-1/s) >= 2/3 + h; no f is measured.

## 5. Minimal disproof

- E11's published epilogue digest must reproduce from this harness on E11's own spec.
- The oracle must predict every emitted byte from fixture bytes and the declared contract,
  and must predict each control's exact bytes, not merely that a control differs.
- Every declared alternate must be executed and reported DIFFERS or same.
- A run with an unnamed unpinned decision must exit non-zero.
- A transposed wo publication must be refused by the loader, not silently accepted.

## 6. Exactness

Explicit fp32 and bf16, round-to-nearest-even, `-ffp-contract=off -fno-fast-math`.
Every rounding point is named in the ledger. Python's double is the intermediate only
where 53 >= 2*24+2 makes double rounding innocuous for + - * / and sqrt.

## 7. Independent validation

me7_oracle.py parses the generated shard itself, re-derives the head-unit split from the
published rule (units // ranks, first ranks take the remainder), and never reads native
output to form an expectation. It also re-checks the native descriptor dump against its own
derivation.

## 8. Future isolated hardware protocol (not run here)

Cross-compile the same operator for gfx1151 on a build machine, feed the same fixture
bytes, compare device wo partials, write, read and norm against this host reference bit
for bit before any timing.

## 9. Retention and fallback

me7_run.sh rebuilds, reruns and recompares from scratch and removes its scratch. If a
future loader revision changes span geometry the run fails on the descriptor census
instead of computing something else.

## 10. Falsifiable conditions

Nothing here supports a 3x decode or prefill claim. What would have to hold first: the
declared decisions fixed by the real kernels, a measured exposed fraction for this
operator, and a matched native reference on the target.
