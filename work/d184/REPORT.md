# D184 REPORT — ME10 no-replay vs e224 signed-input/native-activation body

## Verdict

**No for ME10's general no-replay rule; yes only for the fully-dead-zero contribution rule and for the explicit safe regimes below.**

Under e224's actual `w2.hip` body, active flush modes (DAZ and/or FTZ: modes 0, 1, 2)
break ME10's rule of skipping every zero lane with no replay. A minimal native-grid
witness exists with `N=1, G=17, K=544, K_live=544`, using only the BF16-reachable
activation `x = 2^-126` (`f32 0x00800000`, BF16 `0x0080`), `asc = 1.0`, weight scale
code `127`, and E2M1 weight codes. It needs no non-native FP32 input, no invalid scale,
and no validation error:

| e224 denorm mode | e224 `guard` | e224 `dense` | matched ME10 no-replay | bad |
|---|---|---|---|---|
| 0 (DAZ+FTZ) | `0x00000000` | `0x00000000` | `0x80000000` | 0 |
| 1 (FTZ only) | `0x00000000` | `0x00000000` | `0x80000000` | 0 |
| 2 (DAZ only) | `0x00000000` | `0x00000000` | `0x80000000` | 0 |
| 3 (no flush) | `0x81c00000` | `0x81c00000` | `0x81c00000` | 0 |

In mode 3 (`DAZ=0, FTZ=0`) the two policies agree: group/wave sums start at `+0` and
cannot become `-0`, so skipped `±0` terms are unobservable. In modes 0/1/2 a tiny active
lane produces a negative subnormal or `-0` chain; a later zero lane with a positive
product sign clears it in e224 (`preserve_zero` executes that lane), while ME10 skips it.
The difference propagates through the eight-wave finish into the sign of zero.

The fully inactive group rule in ME10 section 4 is different and **remains sound**:
when all 32 activations are `±0`, e224's group term is `+0` in every valid mode (the
group sum is recomputed from `+0` chains, scaled by positive finite scales, and added to
the wave sum), so ME10's zero-contribution `+0` matches. Naive no-addition still fails
under FTZ; ME10's `zero_contrib=true` is required. The failure is specifically the
**mixed group** no-replay policy (zero lanes skipped in a group that also has a tiny
nonzero lane).

Evidence level: L1 exact integer/fraction math + L2 exhaustive/bounded host simulation +
L3 executable host oracle. No hardware, GPU, HIP, weights, network, or upstream code was
executed.

## Inputs and source evidence

Read-only Q packets `Q/{me10,d167,d142,e224}` were manifest-verified; no tracked or Q
files changed. Key source hashes (content):

```
aa08475f2051e85362b45e8f51c17c7bca97007c436bb58de46c60d133834958  Q/me10/me10_w2.hpp
e1e8fa99869dd7ee6f7768e0fc84b2cb64aff9b0fdef1ce9a92c44f5bfe12760  Q/e224/w2.hip
d7be937bdac329df4acaaf67b7aaa9ca1f0685889a3ba162c7c19301b0480081  Q/e224/dense.hip
6dd5257b59a79bd977ee79cd5d7c1e1d828ef2e782ba93296df21baa4c6fdcaf  Q/e224/test_d169.cpp
92aec88aae338ca5368e97ab4c1b67c5d437cae0119ef6400e56becdffca10cc  Q/e224/panels.sh
f931e6d8a505b70371c208c3fd95966b2b73c546e9a778b4a9c22426ffbdffc6  Q/e224/panels.log
9092aef2cc847569dd408041a93e0fde93637aac6645f0cdd39a954ceb16886d  Q/d142/native_oracle.py
47c8ed2cc3e6a85a284ffc4b24044b1f4c89661bc9ff9ece190305628ef778e4  Q/d167/guard.cpp
```

Verified behavior in effect:

- **ME10 reader** (`Q/me10/me10_w2.hpp:389-477`): selective active set is `x != 0`
  plus force bits (`:427-434`); fully dead block adds `dot_init * sa` and skips weight
  bytes (`:436-448`); partially active block accumulates only active lanes
  (`:449-458`); optional `guard_zero` replay is **off by default** (`:393`, `:460-470`);
  `contrib = dot * sa * sb`, blocks ascending (`:471-477`). Default arithmetic is
  sequential `dot + x*w` (FMA optional, `:457`), with an optional result-only FTZ
  (`:397-400`, `:458`, `:475-477`). ME10 `REPORT.md:83-111` explicitly drops the replay
  guard after adding the zero-contribution rule.
- **e224 actual body** (`Q/e224/w2.hip:35-75`): four FMA chains per row with
  `q=(j/2)%4` (`:46-63`), group reduction `(p0+p1)+(p2+p3)` and term
  `((v*asc)*ws)` (`:65-69`), eight wave partials and finish
  `(v0+v2)+(v1+v3)` (`:77-89`). `preserve_zero` sets when `0 < mag < 25<<23=2^-102`
  and then forces execution of later dead lanes (`:47-59`). The comment at `:56-57`
  states the exact reason: below `2^-102` a zero input may need the original weight sign.
  `a139_rec_mask.patch` changes only slot/record indexing; it does not change
  `preserve_zero`, FMA chains, wave sums, or validation.
- **e224 validation** (`Q/e224/w2.hip:38-45,55,86,97-108`): scale bytes `255` reject;
  `asc` must be a finite nonzero exact power of two (`:39-41`); tail mask bits reject
  (`:44-45`); NaN/Inf and nonzero `x` with `live=0` or `j>=used` reject activity
  (`:55`); result NaN/Inf sets `result` and suppresses the write (`:86-87`).
- **e224 host replay convention** (`Q/e224/test_d169.cpp:100-112`): host `g_mode` bit0
  means keep input denormals and bit1 means keep output denormals; the existing
  witness (`:808-846`) runs only `g_mode=2` and uses `asc=2^-126` plus non-native signed
  FP32 input. That host convention does not prove hardware metadata semantics.
- **e224 panel gap** (`Q/e224/panels.sh:7-10`, `Q/e224/panels.log:6,18,30`,
  `Q/e224/dense.hip:7-13`): the compiled panels report
  `amdhsa_float_denorm_mode_32 3` for `w2/dense/d5`, but `panels.sh` passes neither
  `-fno-gpu-flush-denormals-to-zero` nor `-Xclang -fdenormal-fp-math-f32=ieee`, while
  `dense.hip:7-13` states those flags are required for IEEE denorms. The packet therefore
  does **not** establish that compiled mode 3 is no-flush; effective DAZ/FTZ remains
  unpinned and must not be inferred from metadata `3` alone.
- **d142 native activation contracts** (`Q/d142/REPORT.md:22-31,45-50`,
  `Q/d142/native_oracle.py:327-351`): routed and dense/shared `clamped_relu2` produce
  nonnegative BF16 outputs (`+0` for negative-zero input); routed rounds clamp to BF16
  before square, dense/shared keeps FP32 until one BF16 store. W2 row vectors include
  signed-zero clearing and nonfinite cases (`vectors.json`). The MXFP8 dynamic quantizer
  is an unresolved candidate; both raw encoded E4M3+E8M0 and pre-scaled BF16/E4M3*E8M0
  representations can arise in the packet's contracts.
- **d167 threshold result** (`Q/d167/REPORT.md:5-25`, `Q/d167/results.txt:1-5,18-30`):
  `preserve_zero` is sufficient all modes and necessary only with flush; exact safe
  thresholds are `2^-102` general FP32, `2^-118` BF16, `2^-122` E4M3*scale, and encoded
  E4M3 code values never trigger (`|x|>=2^-9`).

## Independent bit-level oracle and validation

`work/d184/oracle.py` is a fresh stdlib-only implementation:

- FP32 add/mul/FMA built from exact integer significands, explicit ties-to-even
  rounding, preserved signed zero and signed underflow (no reuse of ME10/e224/d142
  expressions). A separate slow `fractions.Fraction` path re-derives add/mul/FMA for
  self-testing.
- Four e224 flush modes modeled per operation (`flush_in`/`flush_out`), E2M1 and E8M0
  decoders, e224's actual stage/finish arithmetic, validation flags, dense full-lane
  reference, and a matched policy switch `guard` / `noreplay` / `dense` / `liveonly`.
  `noreplay` keeps e224's arithmetic and removes only `preserve_zero` / guard replay, so
  the signed-zero policy is isolated from arithmetic-order differences.
- A separate ME10 reader model (`me10_read`, `validate_mid_me10`, force mask) matching
  `me10_w2.hpp` including strict `+0` init refusal, `zero_contrib`, optional `guard_zero`,
  `fma`, result-only `ftz`, and scale-255 policy.

Self-tests (all pass): 2500 random exact add/mul/FMA triples match the independent
Fraction path; all 9 d142 `fma_primitive` vectors match; all 16 d142 `activation`
vectors match. Witness activation reachability: BF16 input `y_bf16=0x2000` (`2^-63`)
rounds through both routed and dense/shared `clamped_relu2` to `0x0080` (FP32
`0x00800000`, `2^-126`). Native GPU `tanh`/quantizer lowering remains unresolved; the
witness value is robust to a 1-ULP tanh difference and d167 independently reports
`2^-126` reachable.

## Minimal counterexample and minimization

Full arrays are in `counterexample.json`; generator is `make_witness()` in `study.py`.

- Geometry: `N=1, G=17, K=544, K_live=544`, one slot, all full groups.
- Common: `asc=0x3f800000` (`1.0`), weight scale code `127` (`ws=1.0`), all unspecified
  weights code `0` and activations `+0`.
- For each wave `w=0..7`:
  - group `g=w`: mask `0x1`, `x[0]=0x00800000`, weight code `11` (`-1.5`) so term1 is
    `-(2^-126 + 2^-127)` (normal).
  - group `g=w+8`: mask `0x1`, `x[0]=0x00800000`, weight code `2` (`+1.0`) so term2 is
    `+2^-126` (normal). The wave sum before freezing is `-2^-127` (negative subnormal).
- Group `g=16` (wave 0 only): mask `0x55`; active lanes `j=0,2,4,6` with `x=2^-126`,
  weight code `9` (`-0.5`) each producing `-2^-127` in one of the four chains; dead
  lane `j=1` weight code `2` (`+1.0`); every other dead lane weight code `8` (`-0`) so
  it cannot clear a negative zero. One dead positive clear lane; four active lanes.
- Counts: 20 active nonzero lanes (16 cancellation + 4 mixed), 1 dead positive clear
  lane, maximum 4 active lanes in any group.

Why it works (exact):

1. `term1 + term2 = -2^-127`. Under mode 0/1 the FTZ output flushes it to `-0`; under
   mode 2 DAZ preserves the stored `-2^-127` but flushes it to `-0` on the next add input.
2. In the mixed group, when e224 `preserve_zero` sees `|x|=2^-126<2^-102`, it executes
   dead lanes. Lane `j=1` contributes `+0` and clears chain 0 from `-2^-127`/`-0` to
   `+0`; the other dead lanes have `-0` product and preserve the negative chains.
   e224's `v` is `+0`; matched no-replay skips all dead lanes, leaves all four negative
   chains, and reduces `v` to `-0`. The group term is consequently `+0` vs `-0`.
3. Wave 0 is `+0` vs `-0` after adding the term; waves 1..7 are `-0` (mode 0/1) or
   `-2^-127` (mode 2) in both paths until finish. The eight-wave finish tree yields
   `+0` for e224 (one wave cleared) and `-0` for matched no-replay (all wave inputs
   negative/zero). Mode 3 has no flush: adding `±0` to the negative chain does nothing,
   both policies retain `-2^-127` chains and agree on `0x81c00000`.

Minimization results (`study.py`, recorded in `results.json`):

- Prefix scan `G=1..17`: only `G=17` mismatches (modes 0,1,2); every `G<=16` matches.
- Removing any one of the 17 groups (turning it fully dead) eliminates the mismatch.
- Removing any one of the 20 active nonzero lanes eliminates the mismatch.
- Flipping the single dead clear lane `j=1` to negative `-0` eliminates the mismatch.
- Setting dead lane `j=1` to signed `-0` eliminates the mismatch (product sign flips).
- Structural lower bound: all 8 finish wave inputs must be negative/zero for the output
  to be `-0` under no-replay; each wave needs two normal cancellation groups to produce
  a negative subnormal/`-0` from `+0`, plus at least one mixed group to flip a wave to
  `+0` in the guarded path: `8*2+1=17` groups. A mixed group needs 4 active chains to
  reduce to `-0` (two chains leave a `+0` pair that clears it through the tree) and at
  least one positive dead lane after the first tiny active lane. This is a structural
  bound for this body, corroborated by the deletion tests; not a claim over arbitrary
  FP32 programs.

## Where the two paths fundamentally differ

1. **Zero policy (the signed-zero bug):** e224 has `preserve_zero` threshold
   `0<|x|<2^-102` (`w2.hip:56-59`) and replays later dead lanes. ME10 skips all zero
   lanes and relies on `zero_contrib` only for fully empty groups
   (`me10_w2.hpp:393,436-470`). Under active flush modes the replay is load-bearing
   because a zero lane's product sign can clear `-0`/negative subnormal. Under no flush
   it is inert; under encoded E4M3 `x>=2^-9` it is statically false.
2. **Arithmetic path, even without zero skipping:** e224 uses four FMA chains per row,
   per-group tree reduction, eight wave sums, and a finish tree; ME10's reader uses a
   sequential lane accumulator (optional FMA) and sequential block total. A mode-3,
   all-nonzero-live control (`trial 115`) gives e224 `0x46fc0202` vs ME10 full reader
   `0x46fc0200`; trial 246 `0xc7327fff` vs `0xc7328000`; trial 274 `0x46fc0401` vs
   `0x46fc0400`. Zero-policy safety alone therefore does not establish bit parity
   between ME10's reader and e224's body; the arithmetic path must also be pinned.
3. **Validation/interface:** e224 rejects NaN/Inf activation as activity (`bad` includes
   result if poisoned), rejects nonzero `x` with a dead mask bit or tail beyond `K_live`,
   rejects weight scale `255`, rejects non-power-of-two/invalid FP32 `asc`, and flags
   result overflow without writing. ME10 `validate_mid` rejects only scale code `255`
   and infinite `a` (NaN passes), computes activity from `x!=0`, uses a load-time force
   mask for weight scale `255` (turning the block active and producing `NaN`), has no
   `K_live` tail concept, has no result flag, and accepts signed negative inputs if fed
   to it. Its strict selective reader refuses `dot_init != +0` bits (`-0` and negative
   values), while e224 fixes `+0`.
4. **Representation:** e224 takes FP32 `act` plus FP32 `asc` and scales after the dot;
   ME10's routed `Mid` stores decoded E4M3 code values plus uint8 E8M0 scale codes.
   Passing pre-scaled BF16/E4M3*E8M0 values with `asc=1` exercises tiny inputs and
   triggers the bug; passing raw encoded E4M3 codes (`x>=2^-9`) does not. Calling those
   two representations interchangeable is invalid (also shown by d167 `results.txt`
   `REPR` rows).
5. **e224 metadata ambiguity:** as noted above, `panels.sh` omits the IEEE-denorm flags
   that `dense.hip` documents as required, yet emits metadata `3`. The host test's
   `g_mode=3` keep-both convention is only the test harness's inversion of its own bits;
   it does not settle the hardware field. Dispatch cannot assume no-flush from this
   packet.

## Search and negative-control results

Recorded in `results.json` (replayable via `bash run.sh`, one core, one job):

| Search | Cases | Guard vs dense | Guard vs matched no-replay |
|---|---:|---|---|
| Encoded E4M3 code + E8M0 asc split | 160 × 4 modes | 0 mismatches | 0 mismatches all 4 modes |
| Structured native BF16 mixed groups, G=17..24 | 160 × 4 modes | 0 mismatches | 160/160 mismatches in modes 0,1,2; 0 in mode 3 |
| Structured signed input (`x=-2^-126`, e224 accepted) | 160 × 4 modes | 0 mismatches | 160/160 mismatches in modes 0,1,2; 0 in mode 3 |
| BF16 `|x|>=2^-118` above threshold | 140 × 4 modes | 0 | 0 |
| E4M3*scale `|x|>=2^-122` above threshold | 140 × 4 modes | 0 | 0 |
| Arbitrary finite FP32 `|x|>=2^-102` above threshold | 140 × 4 modes | 0 | 0 |
| Unstructured random BF16 mixed/tiny groups | 400 × 4 modes | 0 | 0 (did not hit aligned sign-zero state; not evidence of safety) |
| Unstructured random signed FP32 | 180 × 4 modes | 0 | mode 3: 0; flush random also 0 due random not aligning wave sums |

Fully-dead controls:

- Actual e224 body with a fully dead group (all `x=+0` or all `x=-0`): `guard == dense ==
  matched noreplay` in all four modes (`0x00000000` in modes 0-2, `0x81800000` in mode 3
  for the 17-group arrangement).
- ME10 sequential fully-dead control (`G=3`): with FTZ, `zero_contrib=true` gives
  `0x00000000`, while `zero_contrib=false` gives `0x80000000`; without FTZ both equal
  `0x80400000`. This reproduces and preserves ME10 section 4 for fully inactive groups,
  while showing the mixed-group failure above.

Validation outcome matrix (`validation_matrix` in `results.json`): key differences are
NaN activation (e224 `activity`+`result`, no write; ME10 `validate_mid` accepts and
returns `0x7fc00000`), Inf activation (both reject, different interface), nonzero `x`
with mask bit `0` (e224 `activity`; ME10 reads it), tail bit/nonzero beyond `K_live`
(e224 rejects; ME10 has no tail), tail `-0` (e224 accepts), weight scale `255` in a dead
group (e224 `scale`+`result`, no write; ME10 without force `0x81800000`, with load-time
force mask `0xffffffff` and output `0x7fc00000` without error), invalid FP32 `asc`
(0, -1, 1.5, NaN, Inf rejected by e224; subnormal power `2^-127` accepted; ME10's E8M0
uint8 mapping differs), result overflow (e224 `result`, no write; ME10 returns
`0x7f800000`), and ME10 strict non-`+0` init refusal.

Adversarial no-flush tie control: `x=-2^-149`, weight `+0.5`, dead `+1` lane gives FMA
`-2^-150` tie to `-0` inside p, but all three policies agree at output in all modes
because the group/wave `+0` canonicalizes `-0` when no flush is active. This matches the
mode-3 proof and the structured-search result (`mode 3` mismatch count 0).

## Explicit safe dispatch condition

Let `x` be the raw FP32 activation operand to the dot (before `asc` scaling), `force`
ME10's load-time force bits, `live` e224's mask bits, and `mode` the actual effective
FP32 denormal mode.

```
Preconditions (all must hold regardless of zero policy):
  P1  Validate to the chosen contract: finite activation (or explicit NaN/Inf
      reject), scale-255 policy, asc validity/power-of-two rule, mask/tail
      consistency (nonzero x => live, no tail bits, j<K_live), and finite result
      check with non-write on error.
  P2  Pin one arithmetic path: ME10 sequential/FMA/block order vs e224
      four-chain/tree/wave body. Do not claim bit parity across P2 mismatch.
  P3  Accumulator init is bitwise +0. ME10 strict rejects -0/negative init;
      e224 has fixed +0.
  P4  Pin one activation representation: raw encoded E4M3 code + E8M0 asc
      (x>=2^-9), pre-scaled BF16, pre-scaled E4M3*E8M0, or arbitrary signed FP32.

ME10 no-replay is admissible against e224's body ONLY IF P1-P4 hold AND one of:
  A. Effective mode is IEEE no-flush (DAZ=0 and FTZ=0). Then all finite valid
     inputs match at the output: group/wave sums start +0 and cannot become -0.
  B. Representation is raw encoded E4M3 code + E8M0 asc. Then every nonzero
     dot operand has |x|>=2^-9, so no subnormal/-0 can arise in p; e224's
     preserve_zero is statically false and zero-lane skipping is exact in all
     4 modes.
  C. For every group g, let T be the native threshold:
         T = 2^-118  for pre-scaled BF16 / mixed BF16+E4M3 contract
         T = 2^-122  for pre-scaled E4M3*2^(s-127) contract
         T = 2^-102  for arbitrary finite signed FP32 (e224 signed contract).
     There is no lane j after the first lane with 0<|x_j|<T that either:
         - ME10 skips (x==0 and force==0) but e224 executes (live==1 or
           preserve_zero==1 after that tiny lane), or
         - ME10 executes via force but e224 skips.
     Conservative sufficient form: if a group has any nonzero |x|<T, require
     every later lane in that group to be nonzero and executed by both paths
     (no zero/dead lane after the first tiny lane); otherwise route that group
     to full read or e224's guarded body. Fully inactive groups are safe via
     zero-contribution +0.

If A/B/C do not hold:
  use e224's actual guarded body with preserve_zero (mag!=0 && mag<25<<23)
  or a full read for the unsafe groups. Keep validation/result flags aligned.
```

Equivalently, with **e224's guarded body**, the guard threshold `2^-102` is sufficient
for all valid finite FP32 under all four modes; on native grids the tighter thresholds
`2^-118`/`2^-122` cover BF16/E4M3-scaled, and encoded E4M3 needs no guard at all. With
**ME10 no-replay**, only A/B/C above are safe; no-replay cannot be used as a universal
replacement for `preserve_zero`.

## Cost, scope, limitations, next decision

- Host study cost: ~5.7 s elapsed on one assigned core, peak RSS **334,120 KiB** (Python
  process; under the 650 MiB bound, 64 MiB scratch respected), artifacts ~148 KiB.
  `run.sh` takes `flock -x .../limits/2 taskset -c 2`, sets `ulimit -c 0 -f 16384`,
  `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d184`, verifies all four Q manifests, and
  runs `study.py`; no network, hardware, HIP, Cargo, weights, or tracked edits.
- No performance claim: this is correctness/counterexample work. If no-replay is used in
  a safe regime, it removes the per-lane `preserve_zero` compare/or and dead-lane suffix
  reads; if unsafe, those guard costs are mandatory. Real activation fraction in
  `0<|x|<T` is unmeasured and needs a synthetic-to-real protocol; no weights/payloads
  were read.
- Unresolved in the packet: hardware semantics of `amdhsa_float_denorm_mode_32 3`, GPU
  tanh/quantizer lowering, real MMA accumulation/scale order, and whether the actual
  bridge chooses raw encoded E4M3+E8M0 or pre-scaled inputs. No hardware parity claim.
- **Next named consumer/decision:** coordinator E / ME10 bridge integrator. Do not
  dispatch ME10 no-replay universally. First pin the effective denormal mode and
  representation; if the bridge uses raw encoded E4M3+E8M0, ME10 no-replay is admissible
  (with P1-P4) and e224's guard can be omitted; otherwise retain e224 `preserve_zero`
  (or gate ME10 no-replay per group A/B/C and route unsafe groups to guard/full read).
  Next isolated hardware check (not run) should cross-build `w2.hip` with the explicit
  IEEE-denorm flags and compare guarded/no-replay/full outputs on the synthetic witness
  across modes, then measure the real-group tiny fraction and guard read cost.

## Reproduction and artifacts

```
cd work/d184
bash run.sh      # manifest check + locked core-2 run; writes observed.txt, results.json, counterexample.json
```

Artifacts: `PLAN.md`, `oracle.py`, `study.py`, `run.sh`, `observed.txt`, `results.json`,
`counterexample.json`, `REPORT.md`, `checksums.sha256`. No source/tracked file changed;
no commit.
