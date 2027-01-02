# D260 → coordinator A · exact task-length stopping (all 8 streams), shared tapes, async completion

**Decision.** Replace row-budget pruning with **exact N-per-stream stopping + deferred offer at step
end + clip via `spec_verify_plan(..., N)`**; all five arms now finish every stream at exactly 400 and
1024 (greedy + pos-keyed sampled), with async completion and clean post-term state. Base L2 verdict:
at g=0..0.4 the only arm that beats default ordinary on elapsed/rate is **rotation** (default cap,
suffix subset 3): N400 g0 **45.173 s vs 46.296 s (−2.4 %, 70.84 vs 69.12 agg tok/s)**, N1024 g0
**113.625 vs 118.518 s (−4.1 %, 72.10 tok/s)**, tail **1.5/3.1 s vs 0** and slowest 10 s **83/80 vs
86** (slightly worse floor). It beats `suffix_default` on time/rate/floor/tail and beats
`learned_k3`/`best2` on everything at g≤0.4; at g=0.6 rotation is 0.09 s slower than ordinary at
N400 but still fastest at N1024. Learned K3/best2 do **not** beat ordinary/rotation under base or p8
costs; best2 separates from learned_k3 at g≥0.2 (N400 g0.6 47.443 vs 51.568 s). All arms are
**~5–10× below the 400-tokens/10 s floor** under the illustrative ma16 cost (best 86 tokens/10 s).

Evidence: L1 transcribed predicates + L2 deterministic host sim + L3 host dispatch report. **No
measured speed claim; synthetic sessions are not qualified.** All numbers below from
`work/d260/results.txt` (sha256 `a87f4548…fbba67f`), two runs byte-identical.

## 1. Inputs / pins checked (all accessible, none missing)
At outset and in `run.sh` before+after (`sha256sum -c --quiet`, rc=0):
`Q/ma16`, `Q/d247`, `Q/p8`, `Q/d220`, `Q/ma13`, `Q/a154` manifests; `inputs.sha256` (33 files:
V `spec.cpp/runtime_internal.hpp/forward.cpp/engine.cpp`, H `main.rs/ffi.rs`, Q briefs/reports/results/
manifests, p8 summary). No other workspace accessed. `p8` only read; `p8_merge.inc` bound by
`bind_p8.py` from `p8/summary.csv` uniform pattern0 wall y20full medians (bs 5..7 interpolated).
`d220/REPORT` + `d247/REPORT` used for reachable shapes (8*bs rows, k=1024, cap semantics); V source
lines read for `draft_cap` (runtime_internal 657), `plan_drafts` order (spec 1134), `spec_verify_plan`
(202), p8 host-merge table.

## 2. MA16 audit (direct checks against pinned ma16 results/code)

| Claim | Observed ma16 | Root cause / status |
|---|---|---|
| 3200 row budget → 3202 & 3243 | g0 s8_default 3202, s8_multi3 3202; g.2 s8_multi3 **3243**, best2 3391; g.4 3211; g.6 3205/3353 | `while (m.rows < budget)` accepts whole step; no exact stop. **CONFIRMED** |
| 464 commits under 400 | g0/g.2/g.4 `s8_default min=204 max=464`; s8_multi3 max=229 | `spec_verify_plan(..., max_tokens=0)` (line in run) never clips + row budget, not task length. **CONFIRMED** |
| rolling min g0 40 vs 54 contradicts conclusion | table: s8_default **40**, s8_multi3 **54**; report §3/§4 says multi3 worse on slowest 10 s | grid `start+=1.0` over `T=14.792` (5 starts); s8_multi3 also only 918 commits vs 2378 → comparison mixes row budget with unequal per-stream tokens (min 77 max 229). **CONFIRMED contradiction** |
| 2003 differing target tokens | `COMMITTED_TOKENS_DIFFERING_FROM_TARGET=2003 sampled=1` | `total_mismatch += m.gt_mismatch` sums **6 arms** (19200 tokens) vs the **greedy gt tape**; ordinary sampled itself differs ~15 %; V `step_id`-keyed RNG (forward.cpp:554) makes sampled tapes schedule-dependent. **CONFIRMED artifact, not losslessness** |
| extra | g.6 s8_multi3 894 commits / 13.448 s vs s8_default 2378 / 25.646 s at row budget | equal-row metric hides 2.7× fewer delivered tokens; exact stop fixes denominator to 8N. |

## 3. What changed in d260 (independent executable)
- **Exact stop:** per-stream `may_tokens=N`, plan `remaining_drafts=N-emitted-1`, verify
  `spec_verify_plan(K,emitted,N)` → rows=min(K+1,R); finished stream removed from active/requests;
  no plan after last finish; pending cleared; stream frozen. N400 prefix == N1024 prefix.
- **Deferred offer / async:** plan offered at end of step t from post-commit history, resolved+verified
  step t+1 (cold step 1 no offer); active = unfinished decode count, so `draft_cap` sees 8→1 as
  streams finish (learned unlocks only when active≤3 under default cap; verified
  `learned_at_active>3=0` for suffix_default/K3_only).
- **Same tapes / no oracle:** each g builds one fixed p0 tape per session sequentially (base + motif
  4-gram drafter table + independent position coin g; policy Q reads only committed tail4). All arms,
  N400/1024 share `tapes`; sampled pos-keyed target draw = `mix64(seed ^ (pos+1)C ^ seq<<32 ^ pos)`;
  suffix/one-hot compares d==target draw; learned uses P/Q ratio + residual (`u*qd<pd`, independent
  key) with **truthful Q** (best2 = top-2 Q renormalized .875/.125; full = .7/.1/.1/.1).
  V step-keyed mode swaps `step_id*C` to measure drift.
- **Accounting:** offered = realized + clippedUnused; realized = accepted + rejected + unused;
  rows = committed + wasted; draftD+qbytes charged on **offered learned** drafts (q = K*kVocab*8 B).

## 4. Primary exact results (base F=.099776 R=.00199552 D=.00069843 Qb=1.903e-9; rho=.02)

### g=0 greedy, N=400 (commits exactly 3200)
| arm | steps | rows | rows/commit | draftOff | elap_s | ms/commit | agg tok/s | strm min | w10 act | w10@s | w10 glob | p99 gap | max stall | tail_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ordinary | 400 | 3200 | 1.0000 | 0 | 46.296 | 14.4675 | 69.12 | 8.64 | 86 | 0.00 | 86 | .1157 | .1157 | 0 |
| suffix_default | 378 | 4254 | 1.3294 | 48 | 46.332 | 14.4788 | 69.07 | 8.63 | 68 | 3.08 | 0 | .1796 | .2115 | 34.33 |
| learned_k3 | 386 | 11051 | 3.4534 | 798 | 62.694 | 19.5919 | 51.04 | 6.38 | 24 | 13.44 | 0 | .6333 | .7923 | 42.25 |
| best2 | 386 | 11051 | 3.4534 | 798 | 62.694 | 19.5919 | 51.04 | 6.38 | 24 | 13.44 | 0 | .6333 | .7923 | 42.25 |
| rotation | 384 | 3437 | 1.0741 | 0 | **45.173** | 14.1164 | **70.84** | 8.85 | 83 | 0.38 | 74 | .1477 | .1796 | 1.52 |

g0 N=1024: ordinary 1024/8192/118.518 s/69.12/86; suffix 953/11091/118.163/69.33/64/tail88.1;
learned_k3 969/29874/161.513/50.72/23; best2 same; rotation 958/9040/**113.625**/**72.10**/80/tail3.1.
All exact commits (8192); no step overshoot; N400 streams are exact prefix of N1024 (`mismatch=0`).

### g sweep greedy (elapsed s / w10 act / rows, exact N)
| g | N | ordinary | suffix_default | learned_k3 | best2 | rotation |
|---:|---:|---|---|---|---|---|
| .2 | 400 | 46.296/86/3200 | 47.064/69/4158 | 61.998/25/10929 | 61.599/25/10925 | **45.538**/83/3420 |
| .2 | 1024 | 118.518/86/8192 | 120.096/64/10906 | 159.361/22/28979 | 158.395/22/29170 | **115.780**/80/9020 |
| .4 | 400 | 46.296/86/3200 | 46.502/73/3813 | 55.611/29/8544 | 54.286/28/8732 | **45.819**/84/3361 |
| .4 | 1024 | 118.518/86/8192 | 118.938/70/10398 | 146.121/24/24148 | 140.572/22/23985 | **116.323**/83/8742 |
| .6 | 400 | **46.296**/86/3200 | 46.835/79/3446 | 51.568/55/7189 | 47.443/55/7214 | 46.388/**85**/3246 |
| .6 | 1024 | 118.518/86/8192 | 118.811/75/9122 | 133.197/41/19458 | 122.884/36/19496 | **118.368**/85/8367 |

Learned K3/best2 never reach ordinary elapsed at any g/N here (g only 0.2–0.6; g=0 drafter never
accepted a learned draft because suffix consumed motif hits → K3 pure waste 3.45 rows/comm); best2
top-2 renormalized is consistently ~1–2 s faster than full-Q at g≥.2.

## 5. Elapsed sensitivity (per commit, worst10) — cost table illustrative only
Decomposition per commit at g=.2 N1024 base (ms): ordinary 14.4675 = fixed 12.4720 + row 1.9955;
suffix 14.6601 = 11.8508+2.6566+draft .0400+q .1127; learned_k3 19.4533 =
11.5950+7.0591+.2093+.5898; best2 19.3353 = 11.3758+7.1056+.2236+.6302; rotation 14.1333 =
11.9361+2.1972. So rate is dominated by **steps×F** (~80–86 %), then rows; draft/q/p8 small.
- rho .005: N400 g0 rotation 44.647/85, suffix 44.470/80, learned 49.700/62, ordinary 46.296/86;
  N1024 rotation 111.645/84, suffix 112.493/79. rho .10: N400 ordinary 46.296/86 beats rotation
  46.791/75; suffix 52.071/39; learned 102.735/5. **Rotation step-saves beat extra rows only for
  rho < ~0.055–0.068** (g0: 16 steps saved vs 237 rows; g.2: 12 vs 220).
- draftR=0→1 moves learned ~±1–2 % (62.137↔63.729 s N400 g0); q=0→2× moves learned ~±2 %
  (61.123↔64.265); **p8 merge add-on** (host y20full medians; calls: suffix_default 106,
  learned_k3 828, best2 853 at g.2 N1024) adds **0.0064 s / 0.077 s / 0.083 s** (≤0.05 %), flips
  nothing. No p8 add-on for rotation/ordinary (suffix-only or none).
- Worst10 floor is nearly invariant to rho for ordinary (86) and falls sharply for learned
  (rho .10: 5 tokens/10 s) because hash-reject adds rows without tokens; rotation loses least.

## 6. Sampled exact draws, seeded drift, refusal, rate/tail
- **Pos-keyed exact tape draws (g=.2):** drift vs ordinary tape N400/N1024 — ordinary 0/0,
  rotation **0/0**, suffix_default 9/11 (learned tail active≤3), learned_k3 206/528, best2 202/511
  (general-Q residual/schedule); modal share 84.5–85.6 % vs 85 % law. Suffix/one-hot prove exact tape.
- **V step-keyed RNG drift vs pos-keyed tape:** ordinary **0 / 0** (step==pos+1 serial key);
  suffix_default 803/2170 (25.1/26.5 %), learned_k3 786/2154, best2 766/2121, rotation 770/2099
  (24.1/25.6 %). This is the a154/ma13 surface: sampled stream parity needs serial coordinate key.
- **Refusal/eval (g0 N400):** suffix_default 987 acc/142 rej → 12.58 % refusal, 912 unused of 2041
  realized; learned_k3/best2 890/691 → 43.71 %, 7160 unused (87 % of 8741 realized never reached);
  rotation 185/24 → 11.48 %, 213 unused. g.6 N400 learned 16.75 %/best2 15.05 %. Runtime refused
  invalid: K3_only active8 learned=0, no-clip mutant detected, pending-clear mutant detected.
- **Tail/rate:** exact-stop exposes **straggler tail** ma16 hid: suffix_default first/last finish
  steps 85..378 (tail 34.3 s) and 213..953 (88.1 s); learned 88..386 / 209..969 (42/114 s);
  rotation 370..384 / 929..958 (1.5/3.1 s) with worst global 10 s 74/59 vs 0 for others.
  Ordinary min stream 8.64 tok/s; rotation min 8.85; suffix 8.63; learned 6.38.

## 7. Controls / falsifier status (all PASS, `CONTROL_FAILURES=0`)
- Rolling event sweep tests (inclusive start/exclusive end, right-limit, initial silence, final
  window excluding last token, steady 800/20 s=400): 6/6 pass (`ROLLING_TESTS_FAIL=0`).
- `CLIP`: remaining 2/1/0 → rows 2/1/0 drafts 1/0/0. `NO_ORACLE`: same prefix + two future tapes
  (g0 vs g.6) produce byte-identical offers for all arms. `POSTTERM`: 1024-run snapshot/digest vs
  400 final clean; clear-pending mutant digest diff=1 detected; finished `plan_one(rem=0)` empty;
  `PREFIX400_IN_1024_MISMATCH=0`. `NOCLIP_MUTANT` g.2 N400: 4 streams 401, rows10949 vs clipped
  10929/commits 400..400. `K3_ONLY_CAP3`: learned at active>3 = 0; suffix_default high-active
  learned=0. Every run: identity **OK**, exact 8N commits, two runs byte-identical.
- Negative/edge: initial/final silence included (w10glob 0 for early finishers), tail 0 for
  ordinary; N400 vs N1024 deterministic; sampled pos vs step separated; rotation learned=0.

## 8. Strongest-control verdict (base rho .02, g0 g.2)
At N400/N1024 g0/g.2: **rotation** beats `suffix_default` (same cap, spec-on) by ~2–4 % elapsed,
+1–2 tok/s agg, +15/16 w10 floor, 25–35× shorter tail; beats both learned arms by 20–28 % elapsed
and +58–66 w10; vs `ordinary` (strongest default control) wins elapsed/ms/comm/agg rate at g0–.4
and N1024 g.6, loses only **3 tokens/10 s floor** (83/80 vs 86) and has +237/+220 rows; loses
elapsed to ordinary at rho≥~0.06 and at g.6 N400 by 0.09 s. So: reachable default-cap path
(rotation) **beats strongest spec-on compatible control** everywhere and beats ordinary on
time/rate for rho≤~.055; **not** an all-metric domination of ordinary (floor −3.5 %). Reject
learned K3/best2 as benchmark winner under this cost table; keep best2 selection only as g≥.2
improvement over full-Q.

## 9. Gaps / uncertainty / integration + next test
- Synthetic 8-session mix/tapes; g is an assumed drafter generalization (frozen tape coin, no future
  oracle). Cost table is ma16-anchored illustrative; p8 is host merge only, not full step; target
  `step`/`rows` inner jitter still end-of-step quantized; no real weights/HIP/Rust/network.
- Per-session active-span worst10 used for floor; global-trailing window reported separately (0 for
  early finishers). Requirement 400/10 s never reached; exact-stop shows it is a **fixed-cost/tail**
  problem, not row budget: keeping 8 near-synchronous (rotation) saves time and protects floor.
- **Integration for A:** in H/V, plan at end step with `remaining=N-emitted-1`, pass real
  `max_tokens=N` to `spec_verify_plan`, drop finished from requests/active; scheduler = deficit
  rotating subset 3 of suffix (stateless) with learned left to default cap; keep suffix cap 16.
  Sampled cross-arm parity needs serial-coordinate RNG key (a154) — V step key gives 25 % drift.
- **Named next test:** native paired A/B of ordinary vs rotation (subset 3) at S8 exact 400/1024
  with real tapes and serial-coord sampling; gate on elapsed complete matched work, per-stream
  rolling 10 s ≥400, tail, refusal, and zero greedy/pos-keyed sampled mismatches; then re-price
  rotation subset 2/3/4 and rho from measured step/row cost.

## 10. Reproduce / artifacts (work/d260)
```sh
cd work/d260 && bash run.sh     # lock 2 core 2, 2 byte-identical runs, ~5.7 s incl compile
```
Artifacts: `PLAN.md`, `REPORT.md`, `d260.cpp` (`753f4a23…db3afe`), `bind_p8.py`, `p8_merge.inc`
(`e273dd5f…9e9a002`), `run.sh`, `inputs.sha256` (33 pins), `results.txt`
(`a87f4548…fbba67f`), `manifest.sha256`. No commits, no tracked edits, no litter (build dir trap).
