# D169 REPORT — W1 fused-v3 → A139 HMNL fast8 exact mask/act binding

**Decision: bind with zero activation copy/re-round and one fused extra union store.**
W1 `w1_relu2_fused_v3` already writes rows `mid[m*top_k+slot]` = `[G][32]` F32
and per-z `active`/`force`; A139 consumes `mid` directly as `act[slot][G][32]`,
`asc=1.0f` from a one-time static all-ones buffer, and `masks[rec[slot]]` where
`rec[s]=(eid<<16)|z`. W1 adds one lane0 store/group `union[z]=active|force`;
W2 adds one uniform `rec` load + 2 shifts + bounds compare, reads
`lay[eid]`/`masks[z]`, and still indexes `asc/act/y` by slot. 825 CPU-replay
checks + 6 source mutants + clang O2/ASan+UBSan pass. No arithmetic contract
mismatch; one **contract** trap (active vs force, union-only) and one **tail**
trap (rec packed high/low vs slot). No HIP build/hardware timing claim.

## Exact contract (all indices 0-based)

Shapes: `M∈[1,4]`, `top_k≤10`, `S=M*top_k≤40`, `U=#valid route entries≤40`,
`Rlay=#lay records≤65534` (records indexed by route `expert_id`; production 512),
`Nw1=NG*32 = Kw2`: rank0/1 `2400=75*32`, rank2 `2368=74*32`; `Kw1=1536=48*32`;
`Nw2=1536`; `G=NG=Nw1/32` (`75/74≤G_MAX=75`); `ss=128*ceil(Nw2/128)=1536`,
`cs=128*ceil(Nw2/256)=768`, `stride=26112`, `recB=128+G*stride` (`1,958,528` /
`1,932,416`). HMNL body groups `[scale:ss][col j:cs bytes, rows 2l low / 2l+1
high]`, padded rows/cols zero (loader owner verifies inverse/header/CRC/FNV).

W1 fused-v3 producer (pinned spec+gfx hip, patched lane0):
- `y=fma-chain k ascending` (E2M1 table × E8M0 sc; sc0=2^-127 two-step, sc253/254
  normal, sc255=qNaN+`kErrScaleNaN`), `A=relu2_clamp16(y)` deterministic F32,
  never `-0`; writes `mid[row*Nw1+n]` for each active token row.
- `active[z,g] = ballot(A!=0)` (includes NaN/subnormal); `force[z,g] =
  ballot(!finite(A) || bits(A)==0x80000000) | force_static[eid,g]`; NaN/inf mid
  also sets W1 `kErrNonFiniteCompute/Input`; mid may be `+0..256` or qNaN.
- **Patch** [`w1v3_union_mask.patch`](w1v3_union_mask.patch): optional
  `union[z,g]=active|force`; original `w1_launch_fused` passes `nullptr`; new
  `w1_launch_fused_bridge` validates 4B align. Cost 1 predicated store/wave.
- `force_static[eid][g]` derived once at load from HMNL record by
  `d169::force_from_hmnl_record`: bit j set iff some row n decodes nonfinite with
  A139 ws (`sc255` -> all j; `sc253/254` high E2M1 overflow); 0 per step.

Bridge / caller [`d169_bridge.hpp`](d169_bridge.hpp) + [`d169_hip.hpp`](d169_hip.hpp):
- `plan_slots`: each valid entry `z`, `entry_active_tokens_rows` gives `C,tok,rows`;
  slot `s=row[t]` (row identity) gets `rec[s]=(expert_id<<16)|z`, `slot_z/eid`,
  `C_hist[1..4]`, `skipped_mask` for `-1` rows (none in production; zero mid row
  each begin; rec=0 yields y=+0). `expert_C[z]=C`. Builder err must be 0 (dup/route).
- `act` view = `mid` pointer; stride `G*32=Nw1` exactly; **no BF16/E4M3 re-round**.
- `asc` = static `[40*75]` all `0x3f800000`, initialized once; valid power of two
  for every slot/group including dead, any G (all entries equal 1.0f). No fill/pass.
- W2 **patch** [`a139_rec_mask.patch`](a139_rec_mask.patch): stage gets
  `rz=rec[slot]&0xffff`, `rl=rec[slot]>>16`; OOB -> shape status + clamp 0;
  `body=lay+rl*recB`, `mask=masks[rz*G+g]`, `asc/act[32*(slot*G+g)]`, `y[slot]`.
  Kernel checks `gridDim.y==U_slots`, `U_mask>0,U_lay>0,rec!=nullptr`; launcher
  `hm_w2_nm_fast8_launch`. A139 arithmetic/reduction/denorm contract unchanged.
- `validate_bridge`: pointer align (x16,nibbles16,sc4,force4,route8,mid4,masks4,
  lay128,asc4,rec4,y4,err4), non-overlap all read/write ranges (mid=act, union=masks),
  rec content == plan, rec < Rlay/U, shape dims. Host sizes checked 64-bit.
- Status: `w1_err`/`w2_err` 4B each cleared on-stream before W1 (`hipMemsetAsync`;
  owner may place adjacent and use one 8B clear); rec map 4*S B H2D before W2;
  W1 then W2 same stream, one drain. Accept `y` iff both statuses 0, no launch or
  stream error, not cancelled; else discard whole batch, invalidate, free slot.
  W1 error is OR-checked separately: finite mid + W1 error (e.g. ±Inf logit ->
  256 with `kErrNonFiniteCompute`) must still discard; NaN mid also trips W2
  activity (A139 rejects any `mag>=inf` regardless of mask).
- Denorm: mask includes every `mag!=0` incl subnormal (`a!=0` true); A139
  `preserve_zero` triggers at raw `mag<25<<23`; ws sc0=`0x00400000`; modes 0..3.
- Tail: Flash ranks full 32-col groups (`K_live=G*32`); generic `K_live<32G`
  needs tail bits clear + ±0 pad (tested K_live=63 used=31 bit31/act reject,
  -0 accept). `rank2` uses `G=74,K_live=2368,recB=1,932,416`, not rank0 sizes.
- Ring (`d169::Ring`, 2 slots, per-slot epoch/state/cancel): `begin` kBusy unless
  Free; `mark_w1/w2`; `cancel` Open frees immediately no cmds; W1Q/BothQ sets
  cancelled and requires drain (W1Q skips W2, still drains W1; BothQ computes then
  discards y); `drain` requires complete both or cancel/failed, frees only after
  drain, returns launch/w1/w2/stream/cancel status and `y_ready`. Plan/rec source
  + ring buffers must live until drain; asc immutable; rec per-slot copy.

## Evidence (CPU core10 lock, `/tmp/hm.../limits/10`, one job)

Command: `D169_CYCLE=<cycle> bash run.sh` (defaults pinned `/tmp/hm-delivery-study.CoKUaGGX/review/cycle`).
Output [`results.txt`](results.txt): g++16.2.1 `PASS d169 only=all checks=825`;
mock-HIP syntax (`hip_syntax.cpp`: patched w1+w2+d169_hip) OK; 6 mutants fail
exact lines; clang23.1.8 O2 + ASan/UBSan subset PASS; `cost.py` ledger.

Compiled actual patched HIP sources under mock hip: W1 kernel replayed wave-lockstep
(lanes 31..0, lane0 last, wave-uniform `__any` precomputed from scales, ballots
16-call stencil); W2 kernel stage(then barrier) replayed a139-style per block.
Oracles: `w1_entry_reference_host` + `w1_build` semantics; independent dense W2
`Data::dense` (4 chains `(j/2)%4`, tree `(p0+p1)+(p2+p3)`, asc×ws, 8-wave tree).

Coverage (all bit-exact):
- Tiny/edge: Nw1/Kw1/Nw2 32/64, G1/2, M1/2/4, top_k1..4, R=3..8, shared C4,
  z!=eid packed rec, skip `-1` row, `validate_bridge` rec/align/null/overlap.
- rank0 prod: 2400×1536→1536×75, M4 top10 S40 R25, C4×5 + C1×20, modes {0,3};
  force-only bits injected (zero-mid neuron + record sc253/nib6 on row0) and
  random sc253/254 outliers; W2 scales 127 + rare 0/253/254; modes parity; guard.
- rank2 tail: 2368×1536→1536×74 S20 R15, recB `1,932,416`, modes {0,3}.
- W1 special scales: sc0/253/254/255/0+nib8, x≈2^-100..-96; kernel==spec incl
  `kErrScaleNaN`, qNaN mid; W2 flags activity on NaN; W1 prod scales 120..132+sc0.
- Denorm: real W1 x0=2^-64, w=1 ⇒ mid subnormal (exp0,mant≠0), active bit set,
  W2 staged==dense modes0..3. A139 witness DAZ mode2: groups l/l+8 create lane
  prefix -2^-149; group l+16 min-normal×(-.5)=subnormal then dead +1 clears to +0
  only with preserve_zero; dense==staged==`0x00000000`; MUT `preserve_zero=false`
  gives `0x80000000` fail.
- Errors/contract: all-zero asc, each invalid value on dead group, subnormal power
  asc accepted, nonfinite asc, dead scale255, all-record scale255, overflow
  `result=8`, K_live+1/block/rec OOB shape, tail bit31/act, force-only mask.
- Ring: 2-slot busy, drain order, cancel Open/W1Q/BothQ, launch fail, W1 NaN
  (upstream bit), W2 scale fault, stream fault, clean epoch after fault, skip
  dirty NaN rejected, skip zero cleans y=+0. Hazard overwrite mid before W2
  changes/errors y (negative).
- MUTANT_OK lines: force dropped (`active` only), rec ignored (slot as packed),
  mask indexed slot, preserve_zero off, BF16 re-round mid, dead-scale check gated
  by mask. All fail expected line (see results.txt).

## Negative results / boundaries

- W1 sc253/254 + normal x saturates activation to 256; paired with W2 sc254 group
  overflows `result=8` (seen while building fixture) — real valid arms must keep
  per-group sum×ws finite or accept result rejection; fixture separates W1 special
  (tiny x) from prod normal scales.
- Force-only bits do not change A139 output with finite E2M1 code + x=0 (+0 chain
  stays +0); preserving them is a **mask contract** check (and needed for future
  v4 gated/unsafe list); arithmetic covered by dense==staged with injected bit.
- A139 contract is group-tree-scaled; native CuTe/W2-v4 chain is different order
  (A139 REPORT); W1 v3 mid is research FP32, not native BF16 clamp+MXFP8. No
  native-parity claim; D142 vectors show dense/routed BF16 differ 448/65536,
  MXFP8 candidate differs W2 bits.
- Union mask per expert reused for C rows is safe (extra live x=0 terms no-op on
  +0 and tiny sets preserve_zero); verified C4; per-token copy would add pass.

## Cost (formulas + fixture ledger from cost.py)

Per dispatch: W1 union store `U*G*4` B (7.5 KiB rank0 fixture U25; 10.8 KiB U36)
extra write, 0 launch/read; rec H2D `4S` (160 B prod S40) + uniform cached read
≤`4*S*ceil(Nw2/64)` (3.84 KiB) + 2 shifts/cmp per block; asc static 12 KiB
one-time (0/step); skipped row 9.6 KiB memset only when present; 2 status memsets
(merge to 1 8B); W1+W2 launches unchanged 2 + 1 H2D copy. Zero-copy vs materialize:
saves `2*S*Nw1*4` (768 KiB) + mask expand `(2U+S)*G*4` (27 KiB) + asc 12 KiB
=807 KiB + 1 launch (rank0); rank2 378.9+14.8+5.9=399.6 KiB. W2 weight logical
bytes per slot `115200+768*A` (shared C slots still read scales C× logically;
record identical so L1/L2 may share — GPU unknown). Whole-step
`1/(1-f+f/s+h)`; bridge h≈union store+rec/memset/copy vs materialize; f,s,b,c
unmeasured, no speed claim.

## Inputs / ranges / unknowns

Inputs verified with `/tmp/.../cycle/inputs.sha256` (28 allowed files: root txt,
params, w1 v3 hip/spec, v4 spec, a139 patched+test, d147/d142/d143 reports/spec);
pinned patch parents hashed in run.sh (w1 `d6cd30c2…`, w2 `c1a786ce…` matching
a139-extra). No weights/real payloads/network/hardware/loader edits/commits.
Unknowns: gfx1151 cycles/regs/SGPR for rec mask; union store tail; shared-C scale
cache reuse; exact device FP mode flags (`-fno-gpu-flush-denormals-to-zero
-Xclang -fdenormal-fp-math-f32=ieee`); hipcc template launch syntax
(`hm_w2_nm_fast8<75>` in HIP macro) unverified by hipcc; real loader header/CRC
and native conversion owned separately; native accumulation parity; real sparsity.

## Handoff

- **E (wiring):** apply 2 patches at HIP root; include d169_bridge/hip; allocate
  per ring slot: `mid[S*Nw1]`, `active/force/union[U*G]`, `rec[S]`, `y[S*Nw2]`,
  `w1_err/w2_err`, static `asc[40*75]=1.0`; cache `force_static[E][G]` at load via
  `force_from_hmnl` (verify record once); build route (builder err 0), `plan_slots`,
  fill rec device; `ring_begin/launch_w1/launch_w2/drain`; only consume y when
  `drain.status==0 && y_ready`; cancelled/error epoch discard; keep Plan/rec host
  source alive to drain; on W2 launch fail still drain W1. Keep old path only as
  explicit non-shared fallback? No silent fallback: fail/disard on status!=0.
- **D (device/A-B):** hipcc both patched files wave32 strict FP; inspect ISA union
  lane0 store, rec load uniform SGPR, mask via rz; run device differential of the
  CPU fixtures (prod rank0/2, tiny witness mode2, subnormal, tail K=63, force
  injected, asc all-invalid, dead sc255, overflow) under 4 denorm modes; time W1
  prevs union store (null vs ptr) and W2 rec map (C4 shared vs C1) + shared scale
  L2 reuse; keep dense W2 if no net win.

Artifacts (all in `work/d169`, checksums in `manifest.sha256`): `PLAN.md`,
`REPORT.md`, `d169_bridge.hpp`, `d169_hip.hpp`, `w1v3_union_mask.patch`,
`a139_rec_mask.patch`, `mock_hip/hip/hip_runtime.h`, `test_d169.cpp`,
`hip_syntax.cpp`, `cost.py`, `run.sh`, `results.txt`, `inputs.sha256`.
