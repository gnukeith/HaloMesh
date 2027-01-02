# D205 REPORT - independent integer rounding oracle for the fused E4M3 mask

## Disposition

**Host numerical contract: PASS (not disqualified for finite BF16 inputs or
E4M3 midpoints).** `Q/d186/d169_bridge.hpp` (`quantize_bf16_group`,
`e4m3_encode`, `e4m3_decode`, `bf16_from_f32_rne`, `bf16_to_f32`, and the
BF16 relu-square path) is bit-exact against the independent integer oracle on:

- all 65,280 finite BF16 code inputs, as single-lane groups and inside a
  913,920-group / 29,245,440-lane shared-peak sweep;
- all 256 E4M3 decode codes, all 126 positive E4M3 adjacent midpoints (both
  signs) and their F32 neighbors, plus saturation/NaN boundaries and 131,072
  deterministic random F32 encodings;
- 252 end-to-end midpoint tie groups at peak 448 and 1,764 more across seven
  E8M0 scales `k in [-120,-60,-1,0,1,60,118]`;
- 65,280 finite raw F32 (BF16-valued) accumulators through `produce_bridge`,
  plus tail/skipped-slot/force/union fixture verification;
- zero hidden nonzeros, zero spurious nonfinite flags, zero clamp events, zero
  scale/code/decoded/mask mismatches across the entire sweep.

**Rival "mask before rounding": DISQUALIFIED.** Under shared peak 256
(`0x4380`), 29,952 finite BF16 codes produce a false-live pre-rounding mask
bit (29,953 if raw-bit nonzero counts `-0`); false-dead bits = 0. First by
ascending code is BF16 `0x0001` (2^-133 min subnormal, raw/scaled nonzero,
E4M3 rounds to zero). Canonical exact-tie boundary regression witness:
`peak=0x4380` (256), `lane=0x3A80` (2^-10), `used=2`:
`scale=127`, `codes=0x78,0x00`, `dec[1]=0x00000000` (+0), `active=0x1`,
`nf=0`; rival pre-round mask = `0x3`. Negative tie `0xBA80` gives
`codes=0x78,0x80` (peak 256 and -0), `dec[1]=0x80000000`, `active=0x1`.
`d205_boundary.cpp` locks these six cases.

## Evidence and commands

Reproduce (from `work/d205`):

```bash
bash run.sh
```

This uses `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/5
taskset -c 5`, `ulimit -c 0 -f 16384`, `TMPDIR=work/d205`,
`PYTHONDONTWRITEBYTECODE=1`, flags
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`
(g++ 16.2.1), plus clang++ 23.1.8 cross-check and clang++ ASan+UBSan.

Observed after the last edit (`results.txt`, identical `results_clang.txt` and
`results_san.txt`; `time.txt`):

```
CODEC decode_ok=256 grid_tested=760 mid_tested=756 tie_even=126 tie_next=126 special_ok=15 random_f32=131072
BF16 finite_codes=65280 rt_ok=65536 square_ok=65536 square_classes zero=40321 bf16_subnormal=511 normal=16256 inf=8192 f32_midpoints=65280 midpoint_neighbors=130560
BF16_CLAMP_RANGE total=33538 zero=24450 subnormal=511 normal=8577 inf=0
E8M0 finite_peaks=65280 exact_vs_formula_diff=0 formula_vs_host_diff=0 zero_code=2242 distinct=248 min=0 max=247
QUANT_SINGLE codes=65280 groups=65280 mism_scale=0 mism_code=0 mism_dec=0 mism_active=0 mism_nf=0 hidden_nz=0 live_zero=0 clamp=0 active=63038 inactive=2242 classes zero+=1121 zero-=1121 sub+=0 sub-=0 norm+=29305 norm-=29305 max+=2214 max-=2214 nan=0 distinct_scales=248 min_scale=0 max_scale=247
QUANT_SHARED groups=913920 lanes=29245440 mism_scale=0 mism_code=0 mism_dec=0 mism_active=0 mism_nf=0 hidden_nz=0 live_zero=0 clamp=0 active_lanes=16299856 inactive_lanes=12945584 classes zero+=12743906 zero-=201678 sub+=323380 sub-=5940 norm+=13550444 norm-=233340 max+=2170750 max-=16002 nan=0 rival_raw_groups=803436 rival_raw_lanes=12945556 rival_bits_lanes=12945570 rival_pre_lanes=12802072 rival_false_dead=0 min_scale=0 max_scale=247
MID_E2E groups=252 ties_even_code=126 ties_odd_next=126 signed_zero_ties=2 scaled_groups=1764 mism=0 hidden_nz=0 zero+=8 zero-=8 sub+=48 sub-=48 max+=2024 max-=8
ZERO_GROUPS distinct_signed_zero_codes=2 (+0=0x00 bits=0, -0=0x80 bits=0x80000000) active=0
USED_ZERO sticky_nf_observed=1 (bridge does not clear nonfinite_activation for used=0; callers must init false)
TAIL_USED_CASES 32 ok
THRESHOLD_BOUNDARY [0x045f scale=0 code=0x00 dec=0x00000000 act=0] [0x0460 scale=0 code=0x00 dec=0x00000000 act=0] [0x0461 scale=1 code=0x76 dec=0x43600000 act=1] [0x0462 scale=1 code=0x76 dec=0x43600000 act=1]
POW2_448 total=252 e8_zero=6 max_code_hits=246 clamp_events=0
NAN_CORNER scale=127 codes=0x7f/0x78 active=0x3 nf=1
INF_CORNER scale=254 active=0x1 nf=1 codes=0xff/0x00 dec=0x7fc00000/0x00000000
SYMMETRY pairs=32639 mismatches=0
POSITION_SWEEP cases=1536 ok
RIVAL_PEAK256 lanes=65280 raw_false_live=29952 raw_bits_false_live=29953 pre_scaled_false_live=29952 false_dead=0 groups_diff=29952 first_code=0x0001
BOUNDARY_REGRESSION peak=0x4380 lane=0x3a80 scale=127 codes=0x78,0x00 dec1=0x00000000 mask=0x1 rival=0x3 nf=0
MUTANT pre_mask rejected=1 mutant=0x3 oracle=0x1
MUTANT tie_away rejected_ties=126 truncation rejected_ties=126
MUTANT wrong_signed_zero rejected=1 oracle_code=0x80 oracle_dec=0x80000000 mutant_dec=0x00000000
MUTANT scale_offby_one rejected=1 peak=0x0461 oracle_scale=1 oracle_active=1 wrong_scale=0 wrong_active=0 peak256_oracle_scale=127 peak256_code=0x38 wrong_scale128_code=0x30
MUTANT hidden_nonzero rejected=1 oracle_mask=0x3 mutant_mask=0x1 decoded_lane1=0x3b000000
MUTANT square_truncation rejected_diffs=15688
PRODUCER_FINITE cases=65280 mismatches=0 hidden_nz=0 prod_err_nonzero=0
PRODUCER_NONFINITE inf_err=0x1 nan_err=0x1 nan_verify=0x1000
PRODUCER_TAIL G=3 used=32,32,6 slots=2 active=1 skipped=1 mismatches=0 hidden_nz=0 verify=0x0
PASS d205 checks=1618978
PASS d205_boundary cases=6 tie_lane=0x3a80 post_mask=0x1 rival_mask=0x3
```

Cost: g++ main binary elapsed 0.52 s, max RSS 4,428 kB (under 650 MiB and
64 MiB scratch limits); clang++ and sanitizer cross-checks identical outputs,
no ASan/UBSan diagnostics. No HIP/Rust/Cargo/network/weights, no commits, no
[Local workflow details omitted.]

## Counts requested: signed zeros, subnormal, saturation

All counts are from observed runs above.

| Category | Count |
|---|---:|
| Distinct signed-zero E4M3 encodings / decoded bits | 2: `+0` code `0x00` / bits `0x00000000`; `-0` code `0x80` / bits `0x80000000` |
| Signed-zero outputs in single-lane self-peak sweep | 2,242 / 65,280: `zero+=1121`, `zero-=1121` (all BF16 magnitudes `<= 0x0460`; `e8=0, inv=0`) |
| Signed-zero outputs in shared-peak sweep (29,245,440 lanes) | 12,945,584 total: `zero+=12,743,906`, `zero-=201,678` |
| Signed-zero tie at E4M3 midpoint 0 / 2^-9 (`2^-10`) | 2 groups (±), both mask-inactive; exact tie to even code 0 |
| E4M3 subnormal outputs (codes magnitude 1..7) | single-lane self-peak: 0; shared-peak: 329,320 (`sub+=323,380`, `sub-=5,940`); midpoint e2e: 96 (`sub+=48`, `sub-=48`) |
| BF16 subnormal codes exercised (input) | 254 (127 positive + 127 negative), all exact |
| BF16 square outputs in actual clamp range `|v|<=16` (33,538 codes) | zero 24,450; BF16 subnormal 511; normal 8,577; inf 0 |
| E4M3 max-finite / saturation endpoint code `0x7e`/`0xfe` (decoded ±448) | single-lane self-peak: 4,428 (`max+=2214`, `max-=2214`); shared-peak: 2,186,752 (`2,170,750 + 16,002`); `448*2^k` sweep: 246 max hits over 252 k values |
| Actual clamp events (exact scaled magnitude > 448 before clamp) | 0 in every finite sweep |
| Direct encoder `>448` policy | maps to `0x7f | sign` (NaN code), never reached after clamp for finite inputs; tested at `448+ulp`, `-448-ulp`, `1e38`, `±inf`, `±NaN` |

## Independent oracle (`d205_oracle.hpp`)

No dependency on `d169_bridge.hpp`, libm, or HIP. Exact integer core:

- exact rational compare `cmp_pow2_int` / `cmp_me` for `M * 2^E` values;
- exact IEEE binary rounding `round_pow2_to_float<MB, EB, BIAS>` for both F32
  and BF16, including subnormal, overflow and exact midpoint ties;
- exact integer F32 multiply `f32_mul_exact` (used to emulate official
  `peak * fl32(1/448)` without host FP);
- exact E4M3FN grid `G[m] = magnitude / 2^-9` (integers `0..229376`), exact
  decode bits, exact RNE encode with tie-to-even code magnitude, exact signed
  zero, clamp/NaN boundary policy;
- exact E8M0 scale by integer criterion `peak <= 7 * 2^(e-121)` (code 0 =
  `2^-127`), plus official-F32-formula emulation;
- exact group quantizer `oracle_quantize_group` for 32 lanes (`used` lanes,
  shared peak, E8M0 scale, inverse rule, clamp, E4M3 RNE, decoded bits,
  post-rounding active mask, nonfinite flag, clamp tracker);
- exact BF16 relu-square `bf16_relu_square_exact` and F32->BF16 RNE
  `bf16_rne_from_f32_bits_exact`.

## Ambiguities resolved from excerpts

- **A1 `1.0 / 448.0` scalar semantics:** exact rational scale, integer-emulated
  official FP32 formula, and `d169_bridge.hpp` agree on all 65,280 finite BF16
  peaks (`exact_vs_formula_diff=0`); integer F32 multiply also matches host
  strict float (`formula_vs_host_diff=0`). No double-rounding difference
  matters.
- **A2 subnormal-product round-up exception:** exhaustive check confirms the
  bit rule `(mantissa!=0) && ((exponent!=0)||(mantissa>0x400000))` equals exact
  E8M0 ceiling for every finite BF16 peak. Boundary: `0x045F`/`0x0460` scale 0
  -> zero; `0x0461` scale 1 -> code `0x76` (decoded `0x43600000` = 224);
  `POW2_448` confirms scale `k+127` for `k>=-126`, scale 0/zero below.
- **A3 `e8=254` inverse edge:** official/bridge inverse
  `((254-e8)<<23)` yields `+0.0f` at `e8=254`, although
  `e8m0_decode(254)=2^127`. Unreachable from finite BF16 peaks (max reachable
  `e8=247`, 248 distinct codes 0..247); reached only in the `+Inf` peak corner
  (`scale=254`, `inv=0`, `Inf*0 -> NaN`, active/nf flagged; finite lanes zero).
  Latent contract edge noted; not a finite-input disqualifier.
- **A4 NaN/Inf policy:** finite sweep exact. NaN lane: peak ignores NaN
  (bridge behavior), NaN lane encodes `0x7f|sign`, decodes canonical
  `0x7FC00000`, mask active, nf=true. `+Inf` peak: `e8=254`, `inv=0`, inf lane
  -> NaN (`0xff` on this host), finite lanes -> ±0; mask active for inf lane
  only, nf=true. Official excerpt's `tl.minimum`/`tl.maximum` NaN propagation
  is unspecified (`PropagateNan.ALL` appears only on dense relu), so NaN policy
  is an excerpt ambiguity; bridge is fail-safe (flags nonfinite) rather than
  silently producing 448. Host x86 NaN sign on `Inf*0` was `0xff`; oracle
  checks magnitude/canonical decode and allows NaN code sign in this corner.
- **A5 transcendental / clamp-square semantics:** no tanh library equality is
  assumed or tested. BF16 clamp rounding (`bf16_from_f32_rne`) is verified
  exhaustively over all 65,536 BF16 round-trips and 65,280 F32 BF16 midpoints
  ±1 ulp (exact RNE, overflow, signed zero, NaN canonical policy). Native BF16
  relu-square is verified over all 65,536 BF16 clamp codes against exact integer
  BF16 multiplication rounding (0 mismatches). Host `routed_activation_bf16`
  uses `double tanh` then F32 cast; official routed `clamped_relu2` docstring
  names its BF16 rounding point before BF16 square; `d186_producer.hip` uses
  float `tanhf`. Device `tanhf`/host double-tanh parity near BF16 clamp
  midpoints is **not verified** here; official-mlp Triton kernel differs in
  rounding point (single F32 relu-square then BF16 store) and is not the routed
  `clamped_relu2` path named by `official-moe.txt`. Coordinator must keep tanh
  parity open.
- **A6 signed zero:** verified distinct above; `-0 * +0 = -0` preserves sign
  through scale-0 inverse and peak groups; `-0` mask inactive; `bf16_relu_square`
  maps negative/`-0` to `+0`; midpoint `2^-10` tie yields signed zero.
- **A7 saturation:** clamp to `[-448,448]` means encoder receives only
  in-range finite values; max finite codes `0x7e/0xfe`; zero clamp events;
  direct `>448` returns NaN code per bridge contract (would be reached only if
  a caller bypassed the clamp).

## Negative controls / mutants (all rejected)

- Pre-rounding mask on boundary group: `0x3` vs oracle `0x1`.
- Tie-away-from-zero and truncation: each differs on 126 exact midpoint
  tests (one parity class × 2 signs).
- Wrong signed zero (`-0` -> `+0`): oracle code `0x80` / bits `0x80000000`
  differs from mutant `0x00000000`.
- Scale off-by-one: threshold `0x0461` expected scale 1/active 1 vs scale 0
  inactive; peak 256 lane 1.0 code `0x38` vs wrong scale-128 code `0x30`.
- Hidden nonzero: lane 2^-9 active code `0x01`, decoded `0x3B000000`; clearing
  mask bit 1 leaves a nonzero unmasked lane, detected.
- BF16 square truncation instead of RNE: 15,688 differing clamp codes.

## First real discrepancies and integration gaps (disclosed)

1. **Rival mask-before-rounding (numerical).** First finite code `0x0001` under
   peak 256; exact-tie boundary `0x3A80` (2^-10) with `d205_boundary.cpp`.
   Qualified post-rounding bridge does not have this bug.
2. **`quantize_bf16_group(used=0)` sticky error flag (host API edge).**
   `nonfinite_activation` is not assigned when `used==0` (or `>32`);
   observed `USED_ZERO sticky_nf_observed=1`. `produce_bridge` initializes a
   fresh `bool q_nf=false` per group so producer outputs are unaffected, but
   D202 should initialize the flag or fix `quantize_bf16_group` to set
   `nonfinite_activation = false` at entry.
3. **Static source mismatch in optional `Q/d186/d186_producer.hip` (not HIP
   built, no execution).** Device enum is `kErrShape=1<<0, kErrRec=1<<4,
   kErrNonFinite=1<<12`; host `ProdErr::kProdNonFinite=1<<0` and host test
   checks bit 0. A device nonfinite flag would be `0x1000`, not host `0x1`;
   align the error word/enums before coordinator cross-build testing.
4. **Static wiring note:** `Q/e224/d169_hip.hpp` still binds the old bridge
   fields/route API (`b.x`, `b.mid`, `b.asc`, `CompactRouteTable`), while
   `Q/d186/d169_bridge.hpp` uses the reworked `Bufs`/`RouteTable`; coordinator
   must use fresh wiring for cross-build. Not compiled or changed here.

## Evidence level, gaps, handoff to D202

- **Evidence level:** L1 exact exhaustive integer math/oracle; L2 host CPU
  simulation of `d169_bridge.hpp` (g++/clang++/ASan+UBSan). No L3 native
  device parity; no HIP build, no target, no weights, no timing/speed claim.
- **Gaps:** host `double tanh` vs official/device `tanhf` rounding near BF16
  clamp midpoints; official NaN clamp-propagation semantics ambiguous in
  excerpt; optional HIP producer `prod_err` enum; producer device kernel not
  executed; `verify_bridge_outputs` on full whole-expert geometry not re-run
  here (D186 covered it; this study targets the numerical quantizer/mask).
- **Oracle handoff to D202 integrator:** include `d205_oracle.hpp` (C++20,
  no dependencies) in D202's host tests. Primary API:
  `d205::oracle_quantize_group(bf32, used, OracleGroup&)` -> expected
  `scale`, `codes[32]`, `decoded_bits[32]`, `active`, `nonfinite`, `clamped`;
  `d205::e4m3_encode_f32_bits_exact(bits)` / `e4m3_decode_bits_exact(code)`;
  `d205::e8m0_scale_exact_from_peak(peak_bf)` and
  `e8m0_scale_official_f32_from_peak`; `d205::bf16_rne_from_f32_bits_exact`;
  `d205::bf16_relu_square_exact`. Boundary regression:
  `d205_boundary.cpp` (peak `0x4380`, lane `0x3A80` -> scale 127, codes
  `0x78,0x00`, decoded +0, mask `0x1`; rival `0x3`).
- **Named next test for coordinator E / D202:** add the boundary cases to the
  D202 producer/consumer host suite using the oracle, then run the native
  cross-build parity test that feeds identical F32 accumulators near BF16 clamp
  midpoints to device `tanhf` and host double tanh, checks BF16 clamp outputs,
  and feeds the same activation BF16 groups to `quantize_bf16_group` vs
  `d205::oracle_quantize_group`; also align `d186_producer.hip` `ProdErr` bits
  and initialize/clear `nonfinite_activation`.

## Deliverables, inputs, hashes

Files in `work/d205`: `PLAN.md`, `REPORT.md`, `d205_oracle.hpp`,
`d205_test.cpp`, `d205_boundary.cpp`, `run.sh`, `results.txt`,
`results_clang.txt`, `results_san.txt`, `results_boundary.txt`, `time.txt`,
`inputs.sha256`, `manifest.sha256`. No binaries retained. Removal deletes
`work/d205`; fallback is the unchanged Q/d186 host path (oracle is test-only).
`Q/d186` and `Q/e224` manifests verified before reading. Input hashes are in
`inputs.sha256` (absolute pinned paths; `sha256sum -c inputs.sha256` passes);
deliverable hashes are in `manifest.sha256` (`sha256sum -c manifest.sha256`
from `work/d205`).
