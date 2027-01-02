# D245 — 40-head GDP 14/13/13 shards + full-header group audit

**Retain as L3 host fixture + group map.** Every published GDP head runs with exact 14/13/13
rank-local projection/conv/recurrence/wo partials matching full 40-head serial; reduced 3/3/2
diagnostic unchanged; all 32 chunk/tail/resume/cross-session/no-event controls pass; independent
Python oracle byte-exact. **Smallest next blocker:** pin real GDP projection accumulation/cast
(`h0.x`) and first conv channel (`0xbc64` vs `0xbc44`) at token 0 head 0 channel 0 before the
dormant inverse-clamp and post-`wo` write-order seams.

## Replay / cost

From `work/d245`:

```
sha256sum -c manifest.sha256
bash run.sh | cmp - replay.log
```

`run.sh` checks 46 cycle-relative inputs + 4 input manifests under lock 2
(`flock -x cycle/limits/2 taskset -c 2`), strict `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror
-fno-fast-math -ffp-contract=off`, `ulimit -c 0 -f 16384 -v 665600 -s 32768`, one job,
private scratch removed on exit. GCC 16.2.1 / Python 3.15.2 / NumPy 2.5.5:
**11.23 s wall, 312,948 KiB peak RSS**; scratch 34.2 MiB; generated mini40 shards 13.83/2.39/4.59 MB (each <16 MiB) + mini8 6.37 MB. No payloads, network, upstream execution, targets or edits.

Hashes: inputs.sha256 `83180b10…`; replay.log `3aefd918…`; layer.cpp `26f539b6…`;
check.py `65e7db2a…`; run.sh `76a39977…`; PLAN `ceb1a1e0…`.

## 1. Full-header group + 40-head ownership map (M loader, 3 ranks)

`./layer headers cycle` loads `P/params.json` + all **13** `P/flash/*-header.bin`:
`77432/77432` expected tensors, `258,257,436,246` published bytes, `8,594,624` header bytes;
`parse_all -> bind_all -> verify_completeness -> shard_ranks(3) -> verify_spans` all pass.

* Pattern length 92; loader **56 groups** / **52 mixers**: `M` 16 (4 followed by `-`), `*E` 12,
  `ME` 24, `-` 4. All 56 layer prefixes in headers are exactly group leaders; E positions (e.g.
  layer 6,8) have zero tensors and are never leaders (extra-E/wrong-increment refusals below).
* **40 M layers × 13 GDP tensors = 520 GDP tensors / 1560 spans**, each rank head split
  **14/13/13** (`head_first` 0/14/27), layer7/group6. GDP span bytes/rank: `5,276,582,080` /
  `4,899,683,360` / `4,899,683,360` (published BF16, full D=5632). Layer 7 full has 2078 names =
  30 glue + 512×4 routed experts (mini has 62 = 30 + 8×4).
* Mini `M-M-M*EME` loader groups `[0,1,2,3,4,5,7]`; layer5 `*E` 60 tensors, next layer7 `ME` 62;
  experts 3/3/2; GDP heads 8→3/3/2 or 40→14/13/13. `M-M-M*EE` rejects standalone E exactly.

## 2. 40-head 14/13/13 fixture + oracle

Same layer5→7 fixture as d209 (`T=6,D=64,R=3,8 experts/top3`), GH=40; synthetic payload split
across 3 safetensors (<16 MiB each) + per-rank GDP payload slices `rank{0,1,2}.shard`
(1,578,808 / 1,466,036 / 1,466,036 B; sha `7e197aa9…`/`48147f93…`/`3ccb5398…`), each fetched via
M spans and checked word-for-word against full tensors. Serial 40-head `project` and wo fold in
ascending rank order; rank-local projections checked equal to full slices; rank-local GDP
recurrence and rank wo partial; fold adds rank partials FP32 ascending then one BF16 cast.

| Check | Expected | Observed |
|---|---|---|
| Reduced GH8 3/3/2 regression | d209 exact | trace 377,136/804 rec; layer5 `48715cdf…`; output `882e95fe…`; state `9b1d2eaf…`; oracle PASS |
| GH40 14/13/13 serial vs two-stage vs 32 chunk masks | identical | trace 698,160/1764 rec; layer5 same `48715cdf…`; output `cfacf9cd…`; state `57eb1a72…`; 32/32 equal |
| Rank-local 14/13/13 vs serial | identical | 8 masks (31,0,1,2,4,8,16,24) equal; h0..h39 before/after same |
| Independent Python oracle | byte-exact | 40-head trace 698,160 B, layer5/output/state all match; GH8+GH40 PASS |
| Resume | bad restores refused, state untouched | 15 refusals (incl. heads 0 and 39 cursor tamper, history, 7 Cid fields, chunk bounds) |
| Cross-session | isolated | A/B interleaved with stream ids 1/2 equals fresh; final 40 states equal; swapped id refused & state unchanged |
| Tail | partial chunks + past tail | tail masks 1/2/3/4/5 equal; future token flip leaves 0–4; final past = x[t3..t5] h0 channels |
| No event | empty/no-update handling | empty chunk refused & state unchanged; cursor gap refused; zero-input token advances cursor, zero post/state memory |
| Wrong group increment | refused/detected | extra-E prefix/group/position refused; layer6/8 tensors=0; aligned shifted cursor equal (base=6, shifted=7) |

## 3. First disagreement at token 0 head 0 channel 0

All arms 40-head full trace; first diff record/elem (`a` base, `b` arm). Conv channel0 witness
`u_bits=0xbce6dc00`, SiLU `0xbc639b4e`, BF16 `0xbc64`; reversed taps `0xbc44`. Note first full
trace diff is after normalization/memory, not the raw letter.

| Arm | First diff (token 0, stage 7) | Base vs arm | Channel-0 / state detail |
|---|---|---|---|
| Conv taps reversed (oldest↔current) | `h0.out` elem 0 | `0x3b4c` vs `0x3a9b` | conv0 `0xbc64` vs `0xbc44` |
| Conv no BF16 narrow (FP32 conv) | `h0.out` elem 2 | `0xb904` vs `0xb903` | FP32 conv0 bits `0xbc639b4e` |
| Householder slot write reverse 2→0 | `h0.out` elem 0 | `0x3b4c` vs `0x3b3a` | token0 head0 chan0 |
| Layer7 attn write fused vs eager | `post_attn` elem 1 | `0x3fa0` vs `0x3f9f` | d199 pre-add witness `0x3fa0` vs `0x3f9f` |
| Layer7 FFN combine/write fused two | `post` elem 0 | `0xbfe7` vs `0xbfe8` | first after MoE write |
| Clamp inverse vs direct on normal fixture | none (clamp inactive) | equal trace | g never reaches −20 bound |
| A120 clamp witness (a=25, loga=.75, bias=.125) | token 0 equal; token 1 memory | mem00 `0x2b0b706a` vs `0x2b0e58e4` | g −19.979/`0xc19fd5ba` vs −20/`0xc1a00000`; decay `0x3110986f` vs `0x310da433`; token1 output equal 0 |

Rank controls: 5 non-ascending fold permutations all `trace_equal=1` (BF16 hides f32 fold-order
1-ulp here); rank block swap 1↔2 first differs `token0 h14.x elem0 0x3ece→0x3fab` (head ordering
is the real rank permutation detector).

## 4. Explicit unresolved operations (labels kept)

1. **Projection linear** `wq/wk/wv/wo_gate/w_beta/w_decay`: ordered FP32 dot + single BF16 cast is
   a host proxy. Backend GEMM split/K reduction, MXFP8 trunk quant (SGLang `gdp_fused_weights` /
   block32 scales) vs BF16 weights (M binding) and cast placement unpinned.
2. **Conv** 4-tap orientation, fused SiLU precision/BF16 narrowing, Q/K/V/conv channel row packing
   (SGLang reorders slot-major) unpinned; our hypothesis oldest→current, SiLU→BF16.
3. **Decay/clamp**: softplus formula, `A_log`/`dt_bias` BF16 inputs, inverse pre-BF16 clamp
   (`expm1(20e^-A)`) vs direct `max(-20,g)` after exp; both `0xc19fd5ba`/`0xc1a00000` shown;
   actual fused kernel choice absent.
4. **Recurrence**: Q/K RMS eps 1e-6, q scale 1/√128, sequential 3 slots vs fused, FP32 memory,
   delta-norm/past tail oldest-first, cursor semantics; swish gate + o_norm eps 1e-5.
5. **Write read/order**: eager BF16 gates/addcmul vs d175 fused FMA single-store; layer7
   attention/FFN site choice; pre-add vs add-in-FMA (`0x3fa0`/`0x3f9f`).
6. **Rank fold**: ascending `p0+p1+p2` then BF16; all 1152 post words insensitive to fold
   permutation on synthetic data; target all-reduce tree/order unknown.
7. **Inherited sparse *E5 / MoE**: A148 E4M3 scale `peak/448` rounding & 255/FTZ, missing sparse/
   indexer body; A157 ME10 MXFP8 dynamic quant, E8M0 255 reject, exact clamp/relu²; MTP/W2.
8. **State**: 40×128×64 FP32 memory (1,310,720 B), 3×704×2 BF16 tail/head (168,960 B), 160 B
   cursor; device state dtype/copy not read here.

## 5. Deliver to E — smallest next exact numerical blocker

Order the seams by actual first byte:
1. **`h0.x` projection cast/reduction** (token0 head0 all 704 channels; no CUDA/HIP source body
   supplied). Pin target block-32 MXFP8 vs BF16 and reduction; changes conv channel0 before anything.
2. **Conv 4-tap order + SiLU BF16**: executable token0/head0/channel0 witness `0xbc64` vs `0xbc44`
   (and FP32 `0xbc639b4e`); cheapest single scalar kernel call to pin.
3. **Inverse clamp** only if |g|≥20: token0 invisible, token1 memory head0 channel0
   `0x2b0b706a/0x2b0e58e4`; pin fused/nonfused clamp then.
4. **Write order** post-`wo`/post-MoE: `post_attn elem1 0x3fa0/0x3f9f`, `post elem0 0xbfe7/0xbfe8`.

Named next test: extract one GPU call on the same synthetic layer7 input (T=2): dump `h0.x`
first 128 words + conv pre-narrow word + decay for head0 token0/1 + `post_attn`/`post` first words;
compare against these exact hex values and pick the tap/inverse-clamp/write arm. Keep A148/A157
labels; no native parity/timing claim. Integration: `layer.cpp` 40-head modes (`runs8/runs40`),
`check.py` header audit+rank shard verifier+GH8/GH40 oracle, rank shard files reproducible.
No tracked/global/input edits, no commits/deploys; scratch cleaned.

## Negative / edge summary

Resume 15/15; cross-session A/B equal & swap refused; wrong group increment layer6/8 absent,
E rejected, shifted cursor equal; tail chunks 1–5 & future isolation & past3; no-event empty/gap/
zero-token; rank fold perms none (recorded negative), rank block swap differs; clamp normal none
(inactive), witness differs state; d199 preadd differs. All statuses expected==observed; oracle PASS.
