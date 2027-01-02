# D169 PLAN — bind W1 fused-v3 mask producer to A139 HMNL fast8 W2

## Current full path / cost (derived, no hardware time)

- Producer `w1_relu2_fused_v3` (pinned spec+hip) writes `mid[row][2400/2368]` F32
  plus expert-union `active[z][G]`, `force[z][G]` (`G=75/75/74`). `row =
  m*top_k + slot_index`, so every token slice is already contiguous `[G][32]`.
  `force = ballot(!finite(a) || bits(a)==-0) | force_static[eid]`;
  `active = ballot(a != 0)`; activation never emits `-0`; NaN is active+force.
- A139 fast8 wants one record per slot (`lay[slot]`), per-slot `masks[slot][G]`,
  `act[slot][G][32]`, `asc[slot][G]`, `y[slot][1536]`, one uint32 status.
  Naive bridge: copy 384 KiB mid rows + 12 KiB masks + 12 KiB asc per step
  (+launch), or duplicate records per shared token; loses zero-copy/fused mask.
- Shared occupancy C_e>1: one expert record, C token rows (rows are distinct);
  A139 single-vector slot means 1 slot per token row, `rec[row]=z`.
- Rank tail: rank2 `NG=G=74`, `K_w2=2368`, record `128+74*26112=1,932,416 B`
  vs rank0/1 `1,958,528 B`. W1 N/32=74 still legal; G_MAX=75 covers both.

## Work to remove / exact contract

1. **No activation copy/re-round**: A139 `act` pointer IS `mid` (`[S][G][32]`
   stride `G*32=N_w1`). No BF16/E4M3 cast: A139 contract is raw F32 mid,
   `asc=1.0f`. `asc` is a one-time static all-ones buffer `[40][75]` (valid for
   any G because all entries 1.0f); zero per-step fill. All dead groups valid.
2. **Mask fused, no pass**: extend W1 fused epilogue with optional
   `union[z][G] = act_word | force_word` (one lane0 store per (z,ng), +0
   launch/+0 read). A139 reads `masks[rec[slot]*G+g]`: union is shared by C
   token slots; safe because extra live bits with x=0 cannot move p from +0
   and tiny inputs set preserve_zero for the rest of the group.
3. **Small A139 bridge**: trailing `rec[slot]` (device H2D 160 B, host-built
   per ring slot), `U_rec`, `U_slots`; `rslot=rec[slot]` selects `lay` body and
   `masks`; `asc`/`act`/`y` stay indexed by slot. OOB rec -> shape status.
   Kernel checks `gridDim.y==U_slots`, `U_rec>0`. Host validates sizes,
   align, non-overlap, rec<S/R, slot rows skipped (-1) zeroed, G<=75.
4. **Errors**: clear w1_err/w2_err on-stream; launch W1 then W2 on same stream
   without host sync; drain once; accept y only if both err==0, launch/stream
   ok, not cancelled; else discard whole batch/invalidate slot, no fallback.
   W1 nonfinite y can emit NaN mid (W2 activity) or finite mid + W1 error; OR
   both error words, never ignore W1. W2 scale 255 rejected even dead; all-
   invalid asc (any dead) -> scale status. Nonfinite W2 output -> result status.
5. **Denorm**: mid may be subnormal/`<2^-102` (y^2); mask active bit set for
   any magnitude-nonzero incl subnormal; A139 preserve_zero handles tiny
   in-group signed-zero; test modes 0..3 + G=1 subset/signed-zero witness.
6. **Cache lifetime / cancellation**: ring slot owns mid/union/rec/y/err;
   rec frozen host copy+validated before launch; asc immutable; slot not
   reusable until drain; cancel before W1 -> free/no cmds; cancel after W1
   before W2 -> skip W2, still drain W1; cancel after both -> drain+discard;
   skipped rows (-1) zeroed each begin; next epoch clears status.
7. **Force**: `force_static` from HMNL record (sc255 or decoded weight
   nonfinite with A139 ws: sc253/254 high nibble); union bit survives even
   when active=0 (mask contract check; A139 arithmetic redundancy noted).

## Assumptions / competing explanation

- Contract target is A139 HMNL fast8 oracle (group-scaled partials, 4 chains,
  8-wave tree), not native CuTe accumulation or W2 v4 gated; W1 mid is research
  F32 `relu2_f32` (not native BF16 clamp/MXFP8). Separate loader owner does
  native->HMNL inverse/pad/verify; we only consume verified record + derive
  static force (once at load).
- Rival: extra live bits from union mask could change signed-zero/tiny path,
  or union store/rec indirection erase gain; tests compare exact bits over
  denorm/force/shared/rank tail, and count bytes/launches.
- Conditional total: saves ~384 KiB act copy + 12 KiB masks + 12 KiB asc fill +
  extra launch per dispatch; adds 11.1 KiB union store in W1, 160 B rec H2D,
  rec uniform load (~4B/block cached), mask shared load 1x/recmap. W2 itself
  unchanged (except 1 rec mask load + 2 extras). Unknown: GPU cycles/L2
  scale/rec broadcast; no hardware claim.

## Test / disproof

CPU replay compiles patched HIP sources under mock-hip shim (wave-lockstep W1
with real tournament order; A139 stage+barrier replay), compares W1 kernel vs
spec host oracle and W2 staged vs independent dense oracle bitwise across
modes 0..3. Cases: tiny exhaustive, rank0 production 1536x75/40 rows shared
C=1..4 + force-only columns, rank2 1536x74/2368, real subnormal W1 mid, a139
sign witness, asc all/one invalid, scale255, W1 NaN/Inf, overflow, skipped
row stale, ring/cancel. Source-sed mutants: drop force from union, ignore
rec, mask by slot, disable preserve_zero, re-round mid BF16, dead scale skip.
Precise fail if bit mismatch. Deliver patches, bridge/caller header, test,
run.sh, REPORT, checksums, handoff E/D.
