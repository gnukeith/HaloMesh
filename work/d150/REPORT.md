# D9 REPORT - adversarial W2 test derivation (Core 8, work/d150)

Full-range result: `RESULT checks=5922 failures=0 faults=17/17 caught`
(0.06 s, maxrss 4,928 KiB, one core, g++ -O2 strict FP). Evidence level L1/L2
(host math + exact kernel-order sim), no speed claim.

## Artifacts / reproduce / inputs
- `d9_w2_tests.cpp` (self-contained harness; includes read-only specs), binary
  `d9_w2_tests`, `run.log`, `time.txt`, `checksums.sha256`.
- Build/run from work/d150:
```bash
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
  -I$C/neurons/src/relu2_w2_v4 -I$C/neurons/src/w2_bm64_v2b \
  -I$C/neurons/src/w1_relu2_fused_v3 d9_w2_tests.cpp -o d9_w2_tests
TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 \
  flock -x $C/limits/8 taskset -c 8 bash -c \
  'ulimit -c 0 -f 16384 -v 460800; /usr/bin/time -f "elapsed_s=%e maxrss_kb=%M" -o time.txt ./d9_w2_tests > run.log 2>&1'
```
- Source-only pin d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59.
  Inputs read (sha256): v4 spec `9e8cad7a...84cead`, v4 hip `e8bac496...4c55c`,
  U2 spec `f7174a5d...81fd4`, U2 bench `ca3b2e74...81d11`, W1v3 spec
  `1febf7e5...bf64`, official-mlp `9f1eb1b0...dbe`, official-moe
  `4a1eeb19...c620`, official-mxfp4 `0fe6a4e0...1624`, params `3221b7d5...fc65`.

## Core cases actually run (ranges, exact witness)
| # | Case | Range / fixture | Assertion + deliberate fault caught |
|---|---|---|---|
|1|arith/round|v4 N=128/256, K=32..160 (G=1..5), C=1..4, M=1/4, topk=1/2, E=1..4; scales 0/127/128/253/254/255; U2 blocks1..7 rows1..64 k1..96|canonical packed dense == kernel dense == kernel gated raw bits+err; builder == spec builder. FMA→mul+add G=2 witness 0x34c00000? (`884998144` vs `889192448`); U2 rint drop p=0.5 raw 0 vs 0x3f000000, bf16 0 vs 0x3f00; scale grouping `2^100*2^-32*2^-127=2^-59` vs `2^100*(2^-159)=0`.|
|2|invalid scale|v4 scale255 in dead x=0 row (G=1); scale0; 253/254/255; U2 patch scale255 at tail block3 of 4, dead x=0; U2 last-block drop|good err=10 (`ScaleNaN|NonFiniteCompute`); drop force => err=0, out+0; fast-flag => err=8 only; scale0 fast=>0 vs 0x00400000; U2 dead scale255 err3, skip-dead err0; tail drop 1.0→0.|
|3|signed zero|v4 G=2 all 32 neurons: g0 scale0 nib9(-2^-128)*2^-30→-0, g1 +1*+0 flips dense +0; -0 inactive; synthetic neg finite; nib8=-0 canonical +0; U2 BF16 -0|good bits 0x00000000, drop-safe bits 0x80000000; masks0 for ±0; -1 kept, x>0 predicate drops it (1→0); nib8 +0 for scales0/127/(NaN255).|
|4|nonfinite|v4 NaN q payload/noncanonical, ±Inf x; scale255 NaN weight x=0 dead; 253/254 overflow; U2 NaN/±Inf x, NaN/±Inf mid_scale, scale254 overflow + zero control|unsafe bit spreads offending neuron to every group; nan weight dead force err10 vs drop-force 0; output NaN bits checked; U2 err3 all, scale254 zero-x control err0.|
|5|subnormal|v4 scale0 nib2 w=2^-127=0x00400000; x=2^-149=0x00000001; ties; U2 scale0 w, BF16 subnormal x, subnormal mid_scale|w slow 0x00400000 vs fast 0; subnormal x escalates bit0 in all 3 groups; -2^-150→-0, -3*2^-150→0x80000002; U2 scale0 result bf16(2^-113), subnormal x→0, mid_scale no error.|
|6|inactive groups|G=3 C=3 union+force: masks g0=bit1|bit5, g1=bit2, g2=bit3|bit6; no-expert clears; snake order perm; gated order change same bits|builder==spec; no-expert zeros masks/counts/glists/order; order balanced with work ties; dense/gated raw exact.|
|7|tails|v4 N=256 tile boundary + 16(G1..5 special/normal, C1..4) direct entry bits; U2 58 cases blocks1..7 × rows{1,3,7,16,31,63,64}, k{1,17,32,63,65,96}, starts0/64, scale255 last tail, poison sentinels/raw/lifetime|v4 0 bit diffs, U2 compare_cta raw+written bits+untouched poison+err all exact.|
|8|lane order|v4 G=3 N=128 pair0/2/8=H,-H,1, work counts 3,2,1; dense order != gated; duplicate order; U2 blocks3 H=2^25,-H,1; wrong cut_scale swizzle|correct tree good 0; write a[slot] fault 1; duplicate pair0 drops → nonzero. U2 reverse b good bf16 0x3f80 vs rev0; wrong swizzle col0 0x4780 vs 0x4700.|
|9|stale masks|poison 0xdeadbeef/0xffff/0xcc/0xff; G5→G3; all-zero B then active C; stale masks/order/flag/unsafe; partial route -1|real build overwrites masks/counts/all16 order; trailing glists stay stale 0xcc and are unread (count bounds); no-expert zeros all; stale masks 4→0; stale order 4→2; stale flag 0x00400000→0; stale unsafe same bits only reads3→96.|

## Reachable operands vs synthetic-only
| Operand | Verdict | Evidence |
|---|---|---|
|v4 mid +0/pos-normal/256/qNaN|reachable|W1v3 `w1_relu2_f32`: y=0/-0→+0; +Inf→0x43800000 (256); NaN→0x7fc00000.|
|v4 mid positive subnormal|reachable|witness y=0x1a001234 → a=0x00000001 (exp0, sign0).|
|v4 mid -0, negative finite, ±Inf|synthetic only for W1v3|W1v3 never emits -0/negative/qNaN variant/Inf (all checked, output sign bit0). Required by standalone v4 contract anyway.|
|v4 W2 scales 0/253/254/255|reachable bytes; 0/253/254 legal semantics, 255 invalid data|native uint8 checkpoint scale; packer flag0 slow; 255 contract reject even dead x=0.|
|U2 BF16 mid -0/subnormal|synthetic|E4M3 nonneg min2^-9; tested anyway.|
|U2 scale0 weights|normal result ≥2^-118|integer decode 512..6144 ×2^-127; test gives exact 2^-113.|
|U2 scale253/254 overflow, 255 reject|253/254 reachable legal scales; 255 bad byte|scale254 p nonzero→inf reject; x=0→0 accept.|

**Parity gap found (not a W2 arithmetic bug)**: W1v3 keeps clamp/square in FP32,
while official MoE `clamped_relu2` rounds `clamp` to BF16 *before* square
(official-moe.txt:195-199) and official dense rounds square to BF16
(official-mlp.txt:33-35). Witness y=1.0: W1v3 mid 0x3f7f55b6 vs BF16-rounded
official 0x3f800000; 4096/4096 sampled small y differ. This is a contract
decision before W2 exactness can imply model parity.

## Minimal deliberate-fault ledger (all preserved in run.log)
`v4_fma_to_muladd` G2; `u2_drop_k32_rint` blocks1 p=0.5; `v4_drop_force_dead_scale255`
err10→0; `v4_force_fast_flag_scale255` err10→8; `v4_fast_flag_scale0` 0x400000→0;
`u2_skip_dead_scale255` err3→0; `u2_tail_drop_last_block` 1→0; `v4_drop_safe_underflow_negzero`
+0→-0; `v4_drop_negative_activation` 1→0; `v4_drop_force_nan_weight` err10→0;
`v4_write_slot_permuted_tree` 0→1; `u2_reverse_b_order` 1→0 (2^24 is exact in
FP32; 2^25 needed); `u2_wrong_cut_swizzle` x2→x1; `v4_stale_masks_reuse` 4→0;
`v4_stale_order_noexpert` 4→2; `v4_stale_expert_flag` 0x400000→0;
`v4_stale_unsafe_perf_only` exact bits, mask reads0→96. 17/17 caught.
Negative nuance: over-activating stale unsafe is exact/perf-only; under-active
stale mask/order/flag is exactness+err fatal. Changed lane order is schedule-only
*if* kernel writes `s_a[pair]`; the fatal LANE bug is writing `s_a[slot]`.

## Where greedy and sampled parity remain untestable
- No checkpoint/logits/RNG tape: cannot show greedy token IDs or `temp>0`
  distribution law, top-k/router ties, BF16 trunk square rounding, MXFP8 dynamic
  activation quant, W1 GPU tanh 1 ULP, W2 output→RMSNorm/wide-residual, or sticky
  `err_flag` batch policy.
- Official path mismatch above: v3 FP32 mid vs MoE BF16-before-square; both W2
  arms can be internally bit-exact yet disagree with official model mid.
- GPU denorm/WMMA/compiler and RDMA/reduction batching not executed; CPU sim
  pins RDNA mode3 (no FTZ) semantics and exact FMA/tree, not silicon rounding of
  `VOPD` WMMA; sampled parity additionally needs logits law, not one path.

## Handoff
- **Coordinator E**: adopt cases 7/8 as device microcases: G=1,2,3,5; C=1..4;
  N=256 tile boundary; U2 blocks=4/7 rows=1/7/63 k=65 start0/64; poison outputs
  with 0xA5/0x5A. Preserve `order[slot]`→`s_a[pair]` and count-bounded glists.
- **Coordinator F**: pin 3 negative contracts in tests: (1) scale255 dead-x must
  err; (2) dropped safe/force bits fail on signed-zero/NaN; (3) stale expert
  flag/trailing order fails. Resolve official BF16-clamp rounding contract before
  claiming greedy/sampled parity. Next build: 8 staged microcases on GPU with
  poison reuse, same core fixture sizes; fallback dense if any differs.
