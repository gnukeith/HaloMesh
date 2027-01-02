# ME6 PLAN — join ME2's normed layer-0 input to A120's Projected inputs

Assignment: work/me6 only. CPU core 7 (`flock -x limits/7 taskset -c 7`), one job,
650 MiB RSS / 64 MiB scratch. Read-only inputs: cycle P (public), M (e09 loader),
compare-v1/{a115, me2, a120}. No network, no HIP, no Cargo, no weights or payload
[Local workflow details omitted.]
outside work/me6.

## 0. Decision

ME2 (E2) ends at `normed` [T,D] bf16. A120 starts at a synthetic per-head
`Projected`. Between them nobody implements the fused in-projection, the
native-to-packed per-head gather, or the fused conv1d channel rearrangement.
This lane implements exactly those three and joins ME2's output to A120's input
on synthetic data at the published shapes. Nothing else: no recurrence, no
output projection, no residual write, no logits.

## 1. Current full path and cost

ids -> E1 embedding -> three streams -> ME2 read + RMSNorm -> `normed` [T,D] ->
**gap** -> A120 `Projected` (704 channels, 64 z, 3 beta, 1 decay) and `Params`
(704x4 taps, A_log, dt_bias, 64 o_norm) -> A120 recurrence -> pre-wo.

L1 byte arithmetic at the published geometry (D=5632, 40 heads, qk 128, v 64,
3 householder slots, conv_k 4, 3 ranks), from params.json and the real header
captures: the fused `wqkv_gate` is 30720x5632 bf16 = 346,030,080 B per layer,
rank-local 121,110,528 / 112,459,776 / 112,459,776 B, and writes 61,440 B per
token; `w_decay_beta` is 160x5632 = 1,802,240 B; the fused conv1d is
28160x4 = 225,280 B. The conversion itself is a pure permutation: zero arithmetic,
zero extra bytes, 30,880 native rows consumed exactly once per token. The cost
that this lane removes is an *absence*, not a measured runtime: there is no
matched baseline, no phase fraction f and no timing anywhere in this packet.

## 2. Work this increment does

1. `wqkv_gate` fused rank-local row layout from the loader's own spans, in the
   published stacking order wq;wk;wv;wo_gate, plus the fp32-accumulated bf16
   projection of ME2's `normed`.
2. `w_decay_beta` fused layout w_decay;w_beta and its projection from the same row.
3. Native-to-packed per-head conversion into A120's `Projected` layout.
4. Fused conv1d channel rearrangement q;k;v into A120's per-head 704x4 taps,
   with **no** convolution applied (A120's recurrence owns the conv).
5. Identity binding: every packed record carries its position and a digest of the
   `normed` row it consumed, so a stale stream cannot be joined silently.
6. Drive A120's unmodified `gdp_fixture::candidate` and count joined records/steps.

## 3. Assumptions

Pinned by supplied source: published shapes and dtypes (real header captures);
head-major published row order with the householder axis inside the head
(sglang-mistral_large_5.txt `_householder_major` reshape(heads, householder, -1));
fused orders `wqkv_gate`=wq;wk;wv;wo_gate, `w_decay_beta`=w_decay;w_beta,
`conv1d`=q;k;v (official-model.txt `_packed_weights_mapper` / packed_modules_mapping);
per-rank head ranges (M's span split rule); `normed` is the mixer input
(official-model.txt:526-527).

Declared here, each with an executed alternate or a stated reason:
- A1 projection: fp32 accumulation, increasing column order, no FMA, one bf16
  round-to-nearest-even at the output, NaN canonicalised to 0x7FC0 (ME2 D5).
- A2 `w_decay_beta` consumes the same `normed` row as `wqkv_gate`; the supplied
  excerpts pass both `normed` and `qkv_gate_input` and do not show which one the
  decay/beta linear reads. ME2 pinned that the two are the same tensor when
  nothing is quantised.
- A3 conv tap orientation: published kernel index 0 is the oldest tap.
- A4 the packed per-head layout is A120's private fixture layout, not a published
  one; the published layout is flat head-major and the sglang port is slot-major.
- A5 the loader's ownership rule is a loader declaration, not a published fact.

Unsupported, stated not invented: any device or backend arithmetic. A real fused
linear's reduction order is backend-specific, so bit parity with a device is not
claimable here; no backend is assumed or created.

## 4. Conditional opportunity and counterargument

No speed claim. Even deleting this operator entirely cannot move a decode step:
it reads 346 MB of weights per layer and writes 61 KB per token, and no exposed
phase fraction is measured. 3x would need f(1-1/s) >= 2/3 + h with no f in this
packet. The counterargument to any fusion claim: the fused read+norm+linear
kernel is gated on CUDA in the supplied excerpt, so on gfx1151 the read, the norm
and the linear stay separate.

## 5. Minimal disproof

- Every packed word and every tap must match an oracle that derives the index map
  from the published header shapes and params.json alone, never from the loader.
- Mutants: head off-by-one packing, reversed slot packing, stale stream, swapped
  decay/beta order, reversed conv slot packing, ties-away rounding. Each must be
  caught, or the reason it cannot be must be reported.
- Rejects: geometry mismatch, non-advancing position, identity mismatch,
  non-finite projected value. None may produce partial state.

## 6. Exactness

Explicit fp32 and bf16, round-to-nearest-even, `-ffp-contract=off
-fno-fast-math`. Every rounding point is named. Python's double is used only
where 53 >= 2*24+2 = 50 makes double rounding innocuous.

## 7. Independent validation

`me6_oracle.py` parses the real safetensors header itself, reads params.json,
re-derives the published row layout, the fused orders, the per-rank head ranges
and the packed map, regenerates the fixture, recomputes `normed` and every
projection word from the fixture bytes, and never reads native output to form an
expectation.

## 8. Future isolated hardware protocol (not run here)

Cross-compile the same operator for the target arch on a build machine, feed the
same fixture bytes, and compare device output against this host reference before
any timing. Requires real weights and a device; neither is authorised.

## 9. Retention and fallback

`me6_run.sh` verifies the pinned inputs, builds, runs and removes its scratch.
If a future loader revision changes the span geometry the run fails on the
descriptor census instead of computing something else. Nothing is retained
outside work/me6.
