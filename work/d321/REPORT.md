# D321 REPORT — reproduce/fix dev-build failure; compact exact rank agreement record

Critical A engineering · owner `work/d321` · lock/core 3 · L1/L2/L3 host only.
**Decision: fix the `unique_ptr` cast (`uint32_t(bool(e.w.dspine2))`) and replace the
1184 B D269 gate record with a canonical bit-packed 876 B record (26.0% fewer bytes,
same one-read/one-write allgather round count), with an exact 1252 B full-domain fallback
only when a value overflows compact widths. Reject lockstep late-vote-only as a
replacement; document pre-admit + late inline vote as an optional follow-up.**

## Inputs / hashes
All referenced inputs verified at start and after (`sha256sum -c --quiet`):
`Q/d269` manifest `a7094c8e05293e797df5158689b97206e709accf90d96e4cb5237ae8e543ab1a`,
`Q/d305`, `Q/p10`, `cycle/pinned/{y21,y23,mb4}`, `V/runtime/src`. No missing input.
Q = `.../review/cycle/compare-v1`; V = `reference-v8/kernels/runtime/src`.
`ulimit -f 16384` returned EPERM in this environment; runs use `ulimit -c 0` only.

| artifact | sha256 |
|---|---|
| `candidate.patch` (baseline corrected -> compact) | `9a66ca0875999f5524b5671924f5dd50054da073d07d81706765ebcebea7f76a` |
| `baseline/runtime/src/dspine2_group_gate.hpp` (corrected 1184 B) | `e24b8ec5b4368c92960383e63195d654551eea1a77f5aa3c766c977793c89119` |
| `compact/runtime/src/dspine2_group_gate.hpp` (876/1252 B) | `3abcf2b817823a20f5ddeeea9224792e6a5952e2eb4a84c46202d99caad7b9ed` |
| `pack_test.cpp` / `latevote.cpp` | `652e8273...` / `4d3c3b38...` |
| `results-baseline-g++.txt` / `results-compact-g++.txt` / `results-compact-clang++.txt` | `0da5daa8...` / `9a57ca67...` / `5bdcf03f...` |

## 1. Dev-build failure repro and fix
`d269/new/runtime/src/dspine2_group_gate.hpp:84` has `(uint32_t(e.w.dspine2) << 5)`.
Production `ModelWeights::dspine2` is `std::unique_ptr<Dspine2W>` (`runtime_internal.hpp:1042`)
with explicit `operator bool`; D269 host mock declared `Fixture::w.dspine2` a plain `bool`,
hiding the error. `mock/runtime_internal.hpp` now uses an explicit-bool `ExplicitBool`
(also `std::unique_ptr`-equivalent) field. `bash run.sh` shows:
`inc_original/...:84:52: error: invalid cast from type 'const hmrt::ExplicitBool' to type 'uint32_t'`;
corrected baseline and compact headers compile clean with `-Wall -Wextra -Werror`.
Same fix applied to isolated copy: `(uint32_t(bool(e.w.dspine2)) << 5)`.

## 2. Compact exact packing (no hashing)
Normal record: 219 words = **876 B** (header 263 bits + 16 lanes × 421 bits = 6999 bits;
zero padding). Wide fallback: 313 words = **1252 B** (header 659 bits + 16 × 583 bits = 9987
bits) triggered only when any live field exceeds compact width; word 1 bit 0 marks wide.
Fields/lane: seq_id32, slot8, count4, prev1, picks1, slot_max_drafts4, pos20, anchor17,
temperature bits32, top_p bits32, top_k32, seed64, max_tokens32, eos32, sp.flags32,
pending10, processed21, emitted21, bitflags5, dfly_prev_pos21. Header: status32, ordinal16,
step64, phase1, custom1, world8, kind2, bs5, rows16, greedy1, max_count4, active9, budget
10+10+10+1, suffix_limit10, suffix_min4, min_cum_prob32, flags6+4+4+9, head3. `bs` up to 16
(ordinary n>3: bs=4/8/16 tested). Derived/redundant words `w[19,20,22,23]` and bs×17 dropped.
Terminal/error/absent slot/absent budget follow D269 canonical zero rules.
Publish keeps **one allgather** normal; only a compact-identical wide record adds one exact
full-domain allgather before decision, so no overflow aliases and status precedence unchanged.

### Executable evidence (`bash run.sh`, 3.1 s)
- `pack_test`: **checks=2809 failures=0**. Bit decoder round-trip equals every source field for
  bs=1,2,4,8,16; bs=4/8/16 admit 1 round 876 B/rank ordinal+1.
- Mutation of every live field on rank2 (24 header/config/budget/head + 27 slot fields
  including lane 6 >3): every mutation gives unanimous **9/9/9**, one round, ordinal not
  incremented, compact and reference bytes differ.
- Terminal precedence rank1 E_CAPACITY -> **7/7/7**; kind mismatch group vs terminal ->
  **9/9/9**; null seq group -> **9/9/9** fail-closed in 1 round.
- Exceptional overflow: equal `processed=2^21+5` all ranks -> wide bit, 2 rounds,
  876+1252=2128 B/rank, OK; differ only in high overflow bit -> wide capture rejects 9/9/9 in
  round 2; overflow on one rank only -> reject 9/9/9 in 1 round 876 B.
- Terminal/absent status 0/4/7/9/10: compact header zero-tail and field equality verified.

## 3. Full D269 replay on both arms (matched completions)
Command: `bash run_one.sh baseline` and `bash run_one.sh compact` (lock/core 3; g++16.2.1,
clang++23.1.8). Both arms pass all **6584 checks, failures=0**; compact digest
`c83af7b8599c56b0` identical g++/clang; all deterministic non-gate-byte fields identical to
baseline-corrected (only timing and gate byte counts differ). Preserved controls include stock
`orig-wide UUN gate=0 ... status=0/0/9`; gated 8 rounding triples 9/9/9 with entries 0/0/0;
out-of-order/permutation 9/9/9 no work; missing rank `4/4/99 entries=0/0/0`; late error
`9/9/9 entries=1/1/1 cb=0`; direct terminal precedence/kind/timeout.

| arm | steps | gate rounds | gate bytes/rank | gate bytes total3 | hybrid bytes/rank | host gate total3 (g++) |
|---|---:|---:|---:|---:|---:|---:|
| baseline corrected 1184 B | 351 | 711 | 841,824 | 2,525,472 | 18,900 | 1.184 s (noise) |
| compact 876 B | 351 | 711 | 622,836 | 1,868,508 | 18,900 | 1.067 s (noise) |
| delta | 0 | 0 | **-219, -26.0%** | **-656,964** | 0 | not claimed |

Exact per-publish cost: 1184 -> 876 B (-308 B, -26.0%): matched completions have identical
steps (351), tokens/callbacks/rollback/terms and plan flow; gate rounds unchanged 711.
Host timing is mock scheduling noise, not fabric or speed evidence. Clang compact matches g++
except main wall timing line.

## 4. Lockstep fail-closed late vote (`latevote.cpp`, L2 protocol model, 27 checks, 0 fail)
Baseline A = pre-admit allgather + terminal close allgather. B = no pre-admit, lockstep work
then one late vote before commit. C = pre-admit (with end/total group bit) + 32 B late inline
vote replacing terminal close.

| case | A (compact record) | B late-vote-only | C pre-admit + late inline |
|---|---|---|---|
| matched | 2 rounds, 1752 B, commit 1/1/1 | 1 round, 876 B, commit 1/1/1 | 2 rounds, 908 B, commit 1/1/1 |
| desc mismatch same shape | 9/9/9, work 0/0/0, 0 commit | work 1/1/1 then 9/9/9, 0 commit | 9/9/9, work 0/0/0, 0 commit |
| desc shape mismatch (bs) | 9/9/9, work 0/0/0 | **no vote, 4/4/4 timeout**, work 1/1/0 | 9/9/9, work 0/0/0 |
| late local error | 2 rounds, 9/9/9, 0 commit | 1 round, 9/9/9, 0 commit | 2 rounds, 9/9/9, 0 commit |
| absent rank2 | 4/4/99 timeout | 4/4/99 timeout (no round) | 4/4/99 timeout |

**Disposition:** B keeps no mismatched rank at a commit (fail-closed) and halves matched-scope
rounds/bytes, but destroys pre-admit zero-work and clean 9/9/9 on same-shape mismatch and turns
shape mismatch into fatal timeout: reject as replacement for pre-admit. C keeps all prior
no-work/clean statuses and catches late local error before commit, saving 48% bytes at equal
rounds for one-group scope (908 vs 1752 B), but needs `last/total` encoding and per-group
rounds 2g vs g+1 for g>1 plus spec.cpp plumbing; not in minimal patch. Named follow-up only.

## 5. Communication floor / irreducible proof
Conditional on exact, hash-free, fixed-size comparison of all currently-live fields over up
to 16 slots: per-slot live domain widths are 288 bits full-range (seq_id32, temp32, top_p32,
top_k32, seed64, max_tokens32, eos32, flags32) + 133 bits range-bounded (slot8, count4,
prev1, picks1, slot_max4, pos20, anchor17, pending10, processed21, emitted21, bitflags5,
dflypos21) = 421 bits; header live fields 263 bits; total 6999 bits = 874.875 B -> minimum
875 B, our 876 B is 1 B from the bit floor (32-bit word alignment). Reducing bytes further
requires fewer semantic fields or a variable-length protocol after an extra header round.
Rounds: pre-admit exact comparison before group work requires all ranks to communicate their
descriptor once (>=1 allgather round); a post-scope vote is required to catch a rank-local
failure after the last group exchange because current dspine2 paths have no universally
present post-validation exchange (e.g. eff_max_count<=1 and suffix_limit=0 has no hybrid
exchange, and budget validation can fail after hybrid). Thus g group admits + 1 terminal = g+1
rounds is irreducible without folding status into an existing guaranteed exchange/protocol
change. Compact keeps exactly 711 rounds; bytes reduced 26%.

## Limits / integration / next test
L1/L2/L3 host mock only; no HIP build, RDMA, weights, or target timing. Real dev-build
compilation was not possible here (no HIP build); the failure is reproduced with an
explicit-bool field mock matching `std::unique_ptr`. Wide overflow costs +1252 B and +1 round;
this path was not exercised by D269's 351 steps (all in-range). Patch touches only
`runtime/src/dspine2_group_gate.hpp` against the corrected baseline header. Coordinator A:
apply `candidate.patch` to corrected header, run actual dev build and isolated 3-rank fault
matrix at bs=2/8/16 (including wide-boundary cases); if C variant desired, add `last/total`
field + 32 B late inline vote in spec.cpp with separate review.
