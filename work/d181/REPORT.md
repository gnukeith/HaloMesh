# d181 blind review — f16 host exponent float-product repair

## Verdict

**Narrow fix: ACCEPT (no refutation of range/identity on the shipped flags).**
**End-to-end eligibility: PASS WITH 3 NAMED GAPS** (FMA-off invariant, regression tests,
~1e-6 host-vs-kernel law tolerance documented) — none is a math blocker in these two lines.
Approve f16 as the minimal repair; all 3 ranks must run the same binary.

Inputs: `pinned/f16/manifest.sha256` sha256
`9888746ae04d9b44c56be8a8544e933c2981927dfc8b8a2479bd6c21559385ef`, `candidate.patch`
`94b6b58cd6e114ef263ad0231a43c2a1a822ec339b2a96747f827b638ae9f1d8` (both match). Manifest 253
lines = 126 base + 126 candidate + patch line: 0 bad/missing/extra; base==cand file set;
only `runtime/src/{spec.cpp,forward.cpp}` differ. Replay `patch -p1` on base copies reproduces
candidate hashes `9ba4d749…` (spec) and `913989d6…` (forward); reverse returns base
`3c601545…` / `49c99a73…`. See `verify.sh`, `verify.log`, `VERIFY_OK`.

## The two lines

- `candidate/runtime/src/spec.cpp:170-183` `qd = exp(double(float(out_logits[k]*inv_t[k])) -
  double(globals[k].max_v))/globals[k].sum_v`; guard `:176` `qd>0 && qd<=1`.
- `candidate/runtime/src/forward.cpp:2504-2510` same for `p_d` via `ps.draft_logit*qr.inv_t_p`;
  acceptance `u*dq.q_d < p_d`, residual tasks `:2515-2527`.
- GPU side: max uses float `v=row[c]*inv_t` (`runtime_ops.hip:1733,1769`), sum uses
  `expf(row[c]*inv_t - m)` (`:1749,1786`), local block sums float (`block_sum :76-88`);
  combine `collectives.cpp:928-954` (double `sum_v = Σ ls_r*exp(lm_r-gm)`, `lm`/`ls` float);
  owner/CDF `:956-977`, `runtime_ops.hip:1800-1872`. Host+hipcc both
  `-fno-fast-math -ffp-contract=off` (`runtime/CMakeLists.txt:63-66,88-89,102-103,111-112`).

## Reachability / native paths (narrow vs end-to-end)

- Sharded path is the DSpark (`spec.cpp:540-625`) and Dfly (`spec.cpp:866-933`) non-greedy
  draft+verify path when `spec_unfiltered` (`runtime_internal.hpp:1621-1623`: temp>0,
  top_k==0, top_p==1 or ≤0), `spec_q_reserve` succeeds (`spec.cpp:47-66`: count≤8,
  head_rows≤43104, rank<3, slab free; kVocab=129280→split32 `43104/43104/43072` fits exactly),
  and verify rows ≤ kMaxDraftBlock+1 with `pending_q_sharded_count` (`forward.cpp:2378-2390`).
  Mixed batches fall back per-run at `forward.cpp:3103-3122`; greedy/one-hot/sparse/filtered
  and CPU residual fallback (`:2639-2677`, double `build_distribution` `math.cpp:428-465`) are
  untouched.
- Base failure is hard `HM_ENGINE_E_PROTOCOL` at `spec.cpp:176` (not silent fallback) whenever
  the sampled draft token is the max and `P_double=logit*inv_t` rounds past float max:
  t=.6,L=20: `inv=0x3fd55555 (1.66666663f)`, `v_f32=33.3333321`, `P_dbl-v=+4.77e-7`
  (=2^-21), `sum_v=1`, `q_old=exp(+4.77e-7)=1.00000047684` FAIL, `q_new=1` ok;
  t=.01,L=.1: `inv=100`, `v_f32=10`, `P-v=+1.49e-7`, `q_old=1.00000014901` FAIL, `q_new=1`.
  Same values for verify `p_d` on the target argmax. **Competing explanation ruled out**:
  `sum_v=1` exactly (not <1); argmax term exponent is 0 under RN mul and noncontract sub, block
  sum with one 1 + nonnegative tails ≥1; `combine` factor for max rank `exp(m-m)=1`, so
  `sum_v≥1` always (ties rank0+rank2 sum_v=2 → q=.5; A4). Sign: negative dominant gives
  δ=P-m=-4.77e-7, old q=.99999952 (old only fails on round-toward-zero/δ>0); new q=1 both.
  Scan (`B`): 11,340 configs/13,362 reachable tokens, old `q>1` in **3,206**, all fixed;
  new range failures **0**, max_new=1, min_new=6.1e-53 (unreachable tails give 0 by design).
- Multi-rank: dominant rank1 with low-tail ranks0/2 gives `w=[1.4e-87,1,2.1e-51]`, q_old>1,
  q_new=1; tie max gives q=.5 exactly. All ranks hold identical `globals`/`inv_t`, so host q/p
  bits identical; RNG/picks/wire unchanged (8/12 B stats, inline exchange). Temperature change
  between draft/verify is consistent: q residual uses `pending_q_temp` + dq.max/sum while p uses
  current `s->sp.temperature` (`forward.cpp:2520-2526`), q_d/p_d each use their own stats.
- Invalid/tiny (A6): NaN/+inf logit → kernel bad→NaN max→`exchange_softmax_stats` rejects
  (`collectives.cpp:989-997,1025-1032`); finite raw 1e35 at t=1e-5 overflows product to +inf → kernel bad
  rejects before host; `-inf` logit at argmax path is weight 0 (guard p=0); raw -inf draft logit
  guard p=0; temp=inf→inv=0 uniform q=.5; temp 1e-9 clamps to inv=1e5; denorm_min works.

## Range proof for candidate (noncontract build)

`v=RN_f32(x*inv_t)` same on host and kernel. Let `m=max v`; host arg `double(v_d)-double(m)≤0`
→ `exp≤1`. Max shard has term `v=m → 0 → expf(0)=1`; float block_sum + nonnegative terms
(overflow→inf rejected) ⇒ `ls≥1`, combine factor 1 ⇒ `sum_v≥1` ⇒ `q,p≤1`; strict `>0` bound:
53-bit u01 selects owner fraction ≥2^-54 ⇒ `exp(local_max-m)≥2^-54/43104` ⇒ diff≥-48.1;
sampled local `w=expf(v-local_max)>0` ⇒ diff>-103.97; global diff>-152 > -745 double min
normal ⇒ `exp>0` (scan min 6.1e-53). Tie/negative/signed-zero all covered.

## What can still refute (found, bounded)

1. **FMA/contraction assumption**: with `-ffp-contract=fast`, sum loop `fmaf(x,inv,-m)` makes
   argmax exponent `P-RN(P)≠0`; when it rounds *up* (P<m), `expf(-δ)<1` and local sum <1:
   t=.05 L=-19.6: `sum=0.999992371`, `q_new=1.00000762945` (>1) again (C lists 4). Current
   CMake disables contraction, so shipped is safe; a regression flag change reopens it. Keep
   `-ffp-contract=off` tested (or compute sum arg as `float v - m` explicitly).
2. **Host double exp vs kernel expf/inv_z**: per-token maxrel ~1.01e-6 (E); residual kernel
   `pc=expf(v-max)*float(1/sum)` vs host `exp(v-max)/sum`. `build_distribution` fallback uses
   double `inv_t` (`math.cpp:440`) vs sharded float `inv_t`, adding ~1e-7 TV. Measured
   (single-draft first-token law, exact accept + kernel residual): ordinary t=1.2 TV=1.45e-7,
   tq1.2/tp.8 TV=5.6e-8, peaky_t.6 TV=3.01e-7, tiny_t.01 TV=1.5e-8; base TV ~2-4e-7 where it
   runs and E_PROTOCOL on peaky/tiny. Rejection mass check `R=1-Σq_act·min(1,p_h/q_h)` vs
   kernel `Z=Σmax(pc-qc,0)`: |R-Z| ≤3.1e-7 (ordinary/tiny/peaky), i.e. residual is consistently
   normalized to ~1e-7; not bit-exact, acceptable lossless budget, document.
3. **Seed identity**: RNG draw sequence unchanged (same draft token), but old≠new threshold by
   `exp(δp-δq)`; wedge real. Executable flip: t=1e-4, q logit d=13 `Lq=19.9997883`,
   target logits d `Lp=20.0002117`, e=14 `Le=20.0002766`: `q_old=.992248 q_new=1`;
   `p_old=.344251 p_new=.3415825128`; thresholds old 0.346940 vs new 0.3415825;
   seed=3 (step=1,seq=1,emitted=0) → u=0.343271701; draft=13 both; base accepts→13,
   candidate rejects→residual e=14 (`rsum=0.658417523`). Candidate matches kernel p(d)
   (`expf(v-m)*inv_z`=.3415825) and nominal q=1; base over-accepted. So seeded determinism
   per-revision holds/ranks agree; seed→stream vs base intentionally changes on ~1e-3..1e-7
   boundary wedge (correction, not regression).
4. `p_d` has no explicit `≤1` guard in verify; range proof keeps it ≤1; if guard wanted for
   defense, reuse check (not required).

## Correctness / tests / privacy / perf / dead code / rollback

- Correctness: `float(x*inv)` forces RN at exact kernel product, kills δ; arithmetic only, no
  control-flow/guard loosening, strict range kept (`spec.cpp:176`, `forward.cpp:2501`).
- Tests: candidate adds none (both trees test hash identical). Existing
  `test_runtime.cpp:6505-6985` simulates stats/sampling/residual well but its host p at `:6720`
  is still old double formula and logits ~10/t .7/1.2 keep sum_v>1 so it never hits δ>0/sum=1;
  no assert `q_d≤1` or verify `p_d`. Add: (a) exact A1/A2 t=.6/20 and t=.01/.1 low-tail assert
  candidate=1 (and base control >1), (b) verify `p_d` mirror, (c) seed=3 flip expected token,
  (d) CMake flag check or test that compiled stats sum uses argmax exponent 0.
- Privacy: no logs/fields/bytes; host-only floats; wire 8/12 B same.
- Perf: 1 extra float mul/cast per host draft/verify token (~ns), zero kernel/launch/RDMA
  delta; no speed claim. Memory unchanged.
- Dead code: none added; both casts load-bearing (without cast compiler runs double product).
- Rollback: `patch -R` verified exact hashes; no state/schema/wire change; revert all 3 ranks
  together (mixed ranks diverge q_d guard→E_PROTOCOL); rollback restores old δ>0 failure.

## Reproduce

`cd work/d181 && ./run.sh` (serialized core 8 via `flock limits/8 taskset -c 8`, TMPDIR local,
ulimit -c 0 -f 16384). GCC16.2.1 and Clang23.1.8 outputs byte-identical (`clang_diff.txt` 0 B;
results sha256 `cf742c9d…`). Artifacts: `probe.cpp` `6deec4ce…`, `probe` `3445effa…`,
`results.txt` `cf742c9d…`, `verify.log` `96784239…`, `verify.sh`, `run.sh`, `PLAN.md`.
