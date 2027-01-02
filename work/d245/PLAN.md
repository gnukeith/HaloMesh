# D245 PLAN — all 40 published GDP heads, 14/13/13 rank shards

Owner `work/d245` only, lock 2 (`flock -x cycle/limits/2 taskset -c 2`), one job, strict FP
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`, `ulimit -c 0 -f 16384 -v 665600`.
Inputs are read-only: `Q/d209`, `Q/a157`, `Q/a148`, `Q/d199`, `M`, `P/params.json`, 13
`P/flash/*-header.bin`, `P/official*.txt`. All four manifests and every file checked at outset.

## Question / falsifier

H0 (group map across full headers): the published 92-char pattern has 56 loader groups (52 mixer
blocks: 16 `M` incl. 4 followed by `-`, 12 `*E`, 24 `ME`); every `E` is consumed by its preceding mixer, so no
`layers.<E>.` tensor exists and every M/*/ME GDP layer's 13 tensors are head-split 14/13/13 over
ranks 0/1/2. Falsifier: M `parse_all/bind/verify_completeness/shard_ranks(3)/verify_spans` fails,
a header has an unexpected/extra/missing tensor, or any GDP span head count/first/shape differs.

H1 (40 heads): reproduce the reduced GH=8 3/3/2 diagnostic bit-for-bit (`48715cdf` layer5,
`882e95fe` output, `9b1d2eaf` state, 377136 B trace), then run GH=40 14/13/13 over the same
synthetic layer5→7 fixture. Serial (all 6 tokens), two-stage, all 32 chunk masks (incl. tail
chunks 1/2) and rank-local 14/13/13 execution fold must be byte-identical; resume with bad
model/mode/limit/stream/layer/group/prefix/cursor/history/rank-head refused and state untouched;
two interleaved sessions isolated. Falsifier: any byte drift, accepted mismatch, or oracle mismatch.

H2 (first disagreement): at token 0 head 0 channel 0 measure conv tap reversal, FP32-conv
no-BF16, decay/clamp inverse-vs-direct (visible at token 1 memory/out), slot write reversal,
layer7 attention/FFN write eager-vs-fused. Report exact first differing trace record/word per arm.
Falsifier: an arm fails to change its claimed first word or lands earlier than stated.

Negative/edge: wrong group increment (`layers.6/8`, E-leader), rank fold/head permutation,
cross-session state/prefix swap, tail chunk/last-token flip, no-event empty chunk/cursor gap.
Smallest next blocker: pin backend projection accumulation/cast + GDP fused conv/clamp/write
order; sparse/A148 scale writer and MoE activation remain inherited. L3 host only; no payload,
timing or native parity claim.
