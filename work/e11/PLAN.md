# E11 PLAN - next real operator: shared contribution + residual combination

Assignment: work/e11 only. CPU core 2, one job, 800 MiB bound. Read-only inputs:
cycle/e10, cycle/e09 loader sources, cycle/public official excerpts (headers
only from public/flash), review/reference-v8/kernels. No network, no HIP, no
[Local workflow details omitted.]

## 1. Current full path and cost

E10 ends at the routed expert sum in *latent* space: routing, w1, activation,
w2, weighted sum, 3-rank reassembly. It never produces a hidden-size vector, so
nothing it computes can enter a residual stream. The next real operator in the
published layer (official-model.txt MistralLarge5DecoderLayer.forward) is

    routed_output = up_proj( norm( experts(down_proj(shortcut)) ) )      [T,D]
    shared_output = shared_experts( ffn_input )                          [T,D]
    update, extra_update = (routed, shared)      # non-fused (reduce_update=0)
    streams' = write(streams, update + extra_update)                     [T,R*D]

with ffn_input = norm( read(streams) ) taken from the same wide-residual
streams. Cost per token at published geometry (D=5632, latent=1536,
I=7168, R=3): read+norm touches R*D bf16 = 33,792 B; shared w1+w2 weights are
2*D*I*2 B = 161.3 MB per MoE layer (53.8 MB per rank under E09 row/col split);
up_proj is 2*D*latent = 17.3 MB (5.8 MB per rank). Streams are R*D per token,
3x a plain residual, so a 409,600-token prefill carries 13.8 GB of stream state.

## 2. Work this increment does

One miniature MoE sub-block epilogue, end to end, on real E09 descriptors:
wide read + RMSNorm -> shared w1 -> clamped_relu2 -> shared w2 -> cross-rank
reduction -> routed norm -> up_proj -> cross-rank gather -> combine -> gated
3-stream write. E10's routed path is reused unchanged so its three published
checksums are reproduced as a regression gate.

## 3. Assumptions and their status

| # | item | status | source |
|---|---|---|---|
| P1 | shared activation rounds once, fp32 tanh/clamp/relu/square | PROVEN | official-mlp.txt _clamped_relu2_kernel |
| P2 | routed activation rounds the clamp to bf16 before relu+square | PROVEN for the unquantised triton fallback only | official-moe.txt clamped_relu2, vllm-activation.txt |
| P3 | routed mxfp4 fused kernel activation rounding | UNPROVEN (kernel not supplied) | - |
| P4 | route weight placement (after w2 vs folded before w2) | UNPROVEN (no finalize source supplied) | - |
| P5 | E8M0 255 in a weight scale: official +inf, v8 NaN | CONFLICT | ocp_mx dequant vs formats.hpp:75 |
| P6 | cross-rank reduction rounding for shared w2 | UNPROVEN | - |
| P7 | RMSNorm op order | UNPROVEN (layernorm.py absent) | - |
| P8 | wide write arithmetic on the HIP-active torch fallback | UNPROVEN; only the CUDA fused kernel is pinned | official-wide_residual.txt |
| P9 | up_proj row-split + gather == replicated compute | PROVED here (independent dot per row) | E09 ownership vs ReplicatedLinear |
| P10 | shared w1/w2 E09 splits == upstream Column/RowParallel | PROVED (same axes) | official-mlp.txt |
| P11 | up_proj/down_proj E09 splits != upstream ReplicatedLinear | PROVED divergence | official-moe.txt |
| P12 | gates are bf16-published, fp32-held | PROVEN | E09 expected table + official-wide_residual |

Unproven items default to REJECT; the harness runs only with explicit
--accept flags, and prints a ledger with the status of every branch.

## 4. Conditional end-to-end opportunity and counterargument

If the epilogue is wired as above, the shared expert is a plain bf16 MLP whose
weights are already per-rank slices under E09, and the routed epilogue needs a
gather, not a reduce, so it adds no rounding. That removes one reduce from the
MoE layer relative to a naive TP layout. Counterargument: nothing here is a
speed result; no GPU ran, and the two extra collectives are a cost, not a win,
at 3 ranks.

## 5. Minimal disproof

- reproduce E10's three sha256 values on the unchanged routed path;
- independent Python oracle, own safetensors parser, no loader;
- every alternate branch executed and reported DIFFERS or same;
- a token routed to the scale-255 expert: default REJECT, and the two
  permitted policies disagree;
- strict mode with no --accept flags must exit non-zero.

## 6. Exactness

All arithmetic is explicit fp32/bf16 with round-to-nearest-even and no fast
math. Every rounding point is named in the ledger.

## 7. Independent validation

oracle.py re-derives ownership, shapes, gates and every stage from the fixture
bytes and the official excerpts, without reading any native output.

## 8. Future isolated hardware protocol (not run here)

Cross-compile the same epilogue for gfx1151 on a build machine, feed the same
fixture bytes, compare device read/norm/shared/write against these host
references bit for bit before any timing.

## 9. Retention and fallback experiment

The fixture is regenerated deterministically and run.sh rebuilds, reruns and
recompares. If a future loader revision changes span geometry the run fails on
the ownership census instead of computing something else.
