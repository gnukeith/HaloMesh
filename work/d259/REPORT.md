# D259 REPORT: D217 up-front layout validation on the D216 one-read reader

Assignment C D259, owner `work/d259`, lock 1, core 1. Private development study.
Inputs: Q=`review/cycle/compare-v1`, Q/d216, Q/d216-ready, Q/d217, Q/mc13,
V=`review/reference-v8/kernels`. All input manifests verified at start and end.
No network, agents, approvals, real I/O, hardware, tracked edits or commits.
Only synthetic in-memory io_uring boundary. Evidence is L1 source/counters,
L2 synthetic syscall model, L3 dev-CPU timing. No target hardware claim.

## 1. Decision

Combined source = D216 source (`engram_io.cpp` hash `069ac200...`) plus the D217
up-front bounds pass inserted at the same pre-read point before any sink write,
cache lookup, callback, submit or reader-state reset:

```cpp
if (r != nullptr) {
    for (uint32_t idx = 0; idx < total; ++idx) {
        if (local_rows[idx] >= r->row_limit()) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }
    }
}
```

Result: **PASS for the stated rejection criteria.** On the combined source:

- All 69 D216 cases pass at qd 1/64/128 against original V and against D216
  (0 defects each); both D216 stale-retention negative controls are caught.
- All 12 invalid-late-layout matrix cases return status 22 with `subs=0`,
  `pub_n=0`, `cb_rows=0`, `scattered=0`, `pending=0`, `reader_failed=0`,
  unchanged sink, and the next valid call succeeds (status 0) with original's
  ready/callback sequence.
- D217 rejection scan over 194 adversarial call records finds 0 issues:
  no callback difference, no partial-publication difference, no next-valid
  request failure, no extra submit versus original V.
- `dup8192` read set is restored to original V on success and on every tested
  fault/retry position: 547 submissions, 547 distinct blocks, identical
  `offhash` and `offfirst` (upfront-only had 2,531 reads).
- Failure on first and last submit call with retry matches original V on
  first-call status, submissions, queued work, failed flag and next-call status
  (FATAL 26 after a poisoned reader in both; invalid-layout retry is OK in both).
- Costs and residuals are measured and reported below: small up-front scan cost
  before first submit, D216 retention's chunk-0 publish cost versus upfront-only,
  bounded owned buffers, and leftover rereads only on cold/bound/evict families.

## 2. Exactness: D216 69-case suite and negative controls

Harness: copy of `Q/d216-ready/harness/harness.cpp` with only a real-time
`chunk0_wall_ns`/`lastpub_wall_ns` field added; suite output was verified
byte-identical to the pinned harness for orig, d216 and combined at qd 64
(`logs/suite_pinned_*_qd64.txt`). Strict flags:
`clang++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
-ffp-contract=off`, core 1 under lock 1.

| Comparison | qd=1 | qd=64 | qd=128 |
|---|---:|---:|---:|
| combined vs orig | cases=69 defects=0 | cases=69 defects=0 | cases=69 defects=0 |
| combined vs upfront-only | cases=69 defects=0 | cases=69 defects=0 | cases=69 defects=0 |
| combined vs d216 | cases=69 defects=0 | cases=69 defects=0 | cases=69 defects=0 |

Negative controls regenerated from the combined source (`make_mutants.py`):

| Mutant | qd | Defects vs combined |
|---|---:|---:|
| `mut_stale_stage` | 64 | 9/69 |
| `mut_stale_stage` | 1 | 18/69 |
| `mut_evict_stale` | 64 | 3/69 |
| `mut_evict_stale` | 128 | 3/69 |

Logs: `logs/suite_*_qd*.txt`, `logs/combined_vs_*_qd*.txt`,
`logs/suite_mut_*`, `logs/mut_*_vs_combined.txt`.

## 3. D217 adversarial matrix, minimal cases, reentry, submit failure

Extended D217 harness copy adds HM_HAS_RETAIN buffer accounting, 20 `dup8192`
fault/retry cases (short/error/badpad/badslot at read seq 0/35/36/69/546, plus
retry), two extra invalid-layout cases (dup8192 last row; tier1-seeded), and a
`submitlast` mode that probes each arm's actual last submit call before
injecting partial/EINTR/EIO failure at call 1 and call N.

Matrix: 201 call records per arm. Strict-field comparison:

- combined vs orig: 7 strict differences, all `slot_active` on next-call records
  after a failed reader (orig leaves 57/64 active, combined clears to 0; next
  status is FATAL 26 in both). All other strict fields match, including all
  badlayout, topupfault, dup8192fault, malformed, cancel, timeout, poison and
  submit records.
- combined vs d216: 8 strict differences, all invalid-late-layout records where
  combined now returns zero-submit/zero-callback/zero-publication and a working
  next call (d216 alone submitted 1..1,984 reads and/or published chunks).
- combined vs upfront-only: 16 strict differences, all top-up-fault records
  (`topupfault/tiny_same/*`, `topupfault/dup512/*`) where combined succeeds like
  original V because D216 removes the extra top-up reads; upfront-only fails.

Minimal set (`logs/minimal_combined.txt` vs `logs/minimal_orig.txt`):
0 strict diffs. `min/badlayout_*` return 22 with zero submit/pub/callback and
next call OK; `min/topupfault_tiny` succeeds like orig (1 read, not 2).

Reentry (`logs/reentry_*.txt`): all four arms give outer FATAL 26, inner E_IO 20,
outer_ready 1, reader_failed 1. Reentrancy remains a documented contract boundary.

Invalid-late-layout zero-damage check (`check_reject.py`):
12 first-call invalid cases checked for status 22, zero subs/pub/cb/scatter/
pending/failed/oracle, unchanged sink, and next-call parity. One nuance:
with a seeded Tier-1 cache, original V increments cache miss counters for rows
before the bad row, while combined returns before any cache lookup and leaves
the cache untouched; cache content is unchanged in both. That is no downstream
damage, not a rejection.

Rejection scan result (`logs/reject_check.txt`):
`invalid_late_layout_cases=12 adversarial_cases_checked=194 reject_issues=0 VERDICT PASS`.

### First/last submit failure and retry (`logs/submitlast_*.txt`)

Probed submit-call counts: cold512 = 64 for all arms; dup8192 = 9 for orig,
d216 and combined, 40 for upfront-only. Combined matches original V at call 1
and the last call (64 on cold512, 9 on dup8192) for partial/EINTR/EIO:
same first-call status 20, submissions (0/7/4032/4039 etc.), queued count,
reader_failed=1, and same next-call status 26 (FATAL). The only strict diff is
combined's `slot_active=0` on the next FATAL call versus original retaining
stale slot ids (status remains FATAL). On `dup8192`, combined also matches
original's 547-read/9-submit-call shape rather than upfront-only's 2,531-read/
40-call shape.

## 4. `dup8192` read set including faults

40 `dup8192fault` calls (4 fault kinds x 5 read positions x first/next) plus
`late/dup8192/ok`: for every call, combined matches original V on `subs`,
`bytes`, `distinct`, `offhash`, `offfirst`, status, ready, published sequence,
callbacks, oracle, reader_failed, pending, queued and cqback. Success path is
547 reads / 2,240,512 B / 547 distinct (upfront-only: 2,531 reads / 10,366,976 B).
Fault positions 0, 35, 36, 69 and 546 all match original status and next-call
behavior; no extra top-up submit occurs. Partial landing-buffer contents on a
non-OK fault path differ from original because chunk order scatters different
rows before failure (sink is not consumed after non-OK by the caller contract;
oracle is 0 on every nonzero slot). On invalid late layout the sink is unchanged
and scattered=0.

## 5. Measured cost and buffers (synthetic io_uring only)

Method: 7 interleaved rounds x 2 reps per arm/fixture/latency (cold rep 0 kept),
arm order alternated each round, core 1 under exclusive lock 1. All 14 reps
printed in `meas/`; medians and paired bootstrap CIs in `logs/aggregate.txt`.
"ch0" is real elapsed time to first chunk publish (`chunk0_wall_ns`).
`L=0` host timings (medians, µs for 512 / ms for 8192):

| Case | Arm | first_submit | ch0 publish | host | wall | subs | bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| cold512 | orig | 351.1 µs | 552.7 µs | 436.1 µs | 749.5 µs | 4095 | 16,773,120 |
| cold512 | upfront | 108.9 | 418.8 | 293.2 | 616.3 | 4095 | 16,773,120 |
| cold512 | d216 | 111.0 | 407.2 | 294.6 | 594.3 | 4095 | 16,773,120 |
| cold512 | combined | 111.3 | 417.2 | 302.8 | 611.3 | 4095 | 16,773,120 |
| cold8192 | orig | 7.177 ms | 7.388 ms | 9.514 ms | 14.378 ms | 65,266 | 267,329,536 |
| cold8192 | upfront | 0.233 | 4.013 | 6.338 | 11.307 | 65,272 | 267,354,112 |
| cold8192 | d216 | 0.207 | 4.138 | 6.049 | 10.859 | 65,272 | 267,354,112 |
| cold8192 | combined | 0.221 | 4.206 | 6.223 | 11.026 | 65,272 | 267,354,112 |
| bound512 | orig | 259.0 µs | 421.2 µs | 320.1 µs | 511.1 µs | 2,596 | 10,633,216 |
| bound512 | upfront | 94.9 | 362.2 | 257.4 | 457.5 | 2,622 | 10,739,712 |
| bound512 | d216 | 90.9 | 351.3 | 249.9 | 440.8 | 2,622 | 10,739,712 |
| bound512 | combined | 95.5 | 357.3 | 257.0 | 455.3 | 2,622 | 10,739,712 |
| bound8192 | orig | 3.965 ms | 4.635 ms | 5.378 ms | 5.688 ms | 4,096 | 16,777,216 |
| bound8192 | upfront | 0.131 | 2.569 | 4.424 | 4.870 | 5,982 | 24,502,272 |
| bound8192 | d216 | 0.128 | 2.962 | 4.686 | 5.022 | 4,357 | 17,846,272 |
| bound8192 | combined | 0.133 | 2.985 | 4.976 | 5.308 | 4,357 | 17,846,272 |
| dup512 | orig | 181.1 µs | 209.9 µs | 207.0 µs | 210.3 µs | 35 | 143,360 |
| dup512 | upfront | 78.0 | 93.8 | 171.8 | 177.9 | 70 | 286,720 |
| dup512 | d216 | 78.6 | 100.2 | 178.5 | 182.7 | 35 | 143,360 |
| dup512 | combined | 77.5 | 97.4 | 176.8 | 180.4 | 35 | 143,360 |
| dup8192 | orig | 4.267 ms | 5.453 ms | 5.439 ms | 5.484 ms | 547 | 2,240,512 |
| dup8192 | upfront | 0.118 | 0.954 | 3.588 | 3.779 | 2,531 | 10,366,976 |
| dup8192 | d216 | 0.115 | 1.157 | 3.664 | 3.711 | 547 | 2,240,512 |
| dup8192 | combined | 0.118 | 1.185 | 3.757 | 3.800 | 547 | 2,240,512 |

`L=100000` medians are in `logs/aggregate.txt`; the same directions hold.

Key paired results (combined vs comparator, 14 aligned pairs):

- Up-front scan cost on top of D216 (`combined/d216` first submit, L=0):
  cold512 +3.6 µs (ratio 1.029, CI 1.002..1.048), dup8192 +8.5 µs (1.083,
  CI 1.020..1.144), cold8192 +9.7 µs (CI includes 1), bound8192 +6.4 µs
  (CI includes 1), bound512 +0.7 µs, dup512 -1.0 µs. At L=100000 all six
  first-submit CIs include 1.
- Early publication cost: `combined/d216` chunk0_wall ratios are 0.99..1.03
  at L=0 and 0.86..1.02 at L=100000, with CIs including 1 except dup512 at
  L=100000 (0.858, CI 0.745..0.990, faster); no consistent chunk0 regression
  from the up-front scan beyond noise. Versus upfront-only, D216 retention's
  pre-chunk0 copies cost +25.4% chunk0 publish on dup8192 at L=0 (1.185 vs
  0.954 ms) and +28.8% at L=100000 (1.226 vs 0.975 ms), +16.4%/+19.2% on
  bound8192, +6.1% on dup512 at L=0; other fixtures are near parity.
- Versus original V, combined is earlier on every fixture: first submit
  0.027..0.42x (L=0), chunk0 publish 0.22..0.83x (L=0) and 0.21..0.85x
  (L=100000), host 0.64..0.95x, wall 0.64..0.95x.
- Host overhead versus d216: medians mostly within paired noise (cold512
  +1.7%, cold8192 +4.2%, bound8192 +1.6%, dup8192 +2.6%, dup512 +0.1%, and
  all six L=0 host CIs include 1; at L=100000 dup512 -12.8% CI excludes 1 and
  bound512 +2.3% CI includes 1). Combined vs upfront-only host: bound8192
  +6.5% at L=100000 (CI 1.032..1.204) and dup512 +1.9% at L=0 (CI
  1.004..1.050); other cases are neutral within CI.

Owned buffers (max across all measured fixtures, medians):

| Arm | max vec bytes | max retained used/cap | max row reps | max peak RSS |
|---|---:|---:|---:|---:|
| orig | 3,408,296 | 0 / 0 | 0 | 31,820 KB |
| upfront | 5,050,916 | 0 / 0 | 0 | 33,320 KB |
| d216 | 6,895,204 | 2,240,512 / 4,194,304 B | 3,699 | 33,424 KB |
| combined | 6,895,204 | 2,240,512 / 4,194,304 B | 3,699 | 33,344 KB |

Retained page pool cap is `min(1024 pages, qd*(num_chunks-1))`, max 4 MiB
virtual reserve (only touched pages resident). Row table is lazy 16,384 slots
(262,144 B) and used only when density/length gates pass. Peak RSS 33.3 MB is
far below the 450/650 MiB caps. All work scratch is 5.0 MiB.

### Leftover rereads across all fixture types (success cases, suite sums)

`reread = subs - distinct`, summed over the three row/flat/tier1 cases per
fixture family (69-case suite):

| Family | qd=1 combined | qd=64 combined | qd=128 combined | upfront qd=64 |
|---|---:|---:|---:|---:|
| cold8192 | 0 | 18 (6/case) | 39 | 18 |
| bound512 | 0 | 78 (26/case) | 168 | 78 |
| bound8192 | 12 | 783 (261/case) | 1,602 | 5,658 |
| evict8192 | 0 | 1,728 (576/case) | 8,064 | 5,184 |
| tier1/evict | 0 | 6 | 13 | 6 |
| all other families (cold512, dup512, dup8192, dupx8192, allsame512, collide512, collide8192, onechunk256, odd300, tiny1, allcached, chunk0cached) | 0 | 0 | 0 | varied (up to 7,936 on dup8192) |
| **total** | **12** | **2,613** | **9,886** | **20,728** |

Combined leftover counts are identical to D216 at every qd; dup/collide/
allsame/dupx/cold512/odd/onechunk/tiny have zero leftover rereads. Residuals
are sparse-chunk top-ups that D216's density/size gates intentionally do not
retain.

## 6. Uncertainty, deviations, gaps

- Dev-CPU timing has wide run-to-run spread; paired CIs are the primary
  evidence. Absolute µs/ms values are not target hardware speed claims.
  `chunk0_vnow_ns` at L=100000 is an L2 device-model clock, not a measurement
  of a real NVMe.
- D216 design gates remain unchanged: page retention only on dense chunks;
  row representatives only for `num_chunks > 1`, total >= 16384 and reuse
  density >= 1.1. The up-front validation pass is the only new code.
- No real io_uring/NVMe, kernel timeout/cancel, Rust runtime caller, HIP build,
  target hardware or full model was exercised. Caller consumption contract is
  as traced by D217; this study re-ran the D217 synthetic matrix, not the Rust
  runtime.
- Inherited non-rejecting differences from D216/MC13: combined clears
  `prog_slot_block` before returning FATAL on failed-reader follow-up where
  original leaves stale slot ids (next status FATAL in both); combined clears
  prog state at entry after the up-front pass, so an invalid layout returns
  before touching prior reader scratch (next call resets it).
- Reentrant callback on the same reader remains unsafe in all arms; contract
  must require single-threaded non-reentrant use.
- Up-front validation covers row bounds only; a corrupted cache returning
  non-OK from `cache_lookup` still has the inherited post-submit error shape
  (not triggered by these fixtures).

## 7. Integration and next named test for coordinator C

1. Apply `combined_vs_V.patch` to V at zero offset (`patch -p1` verified
   against a copy of `reference-v8/kernels/transport`: dry-run clean, resulting
   files byte-identical to `combined/src`), or apply the 11-line
   `combined_vs_d216.patch` to the D216 tree. Rebuild with strict flags and run
   `bash build.sh`, suite loops, `python3 check_reject.py`, `bash measure.sh 7 2`,
   `python3 aggregate.py`.
2. Decide whether the measured trade is acceptable: combined matches original
   V on all 69 D216 cases and all D217 rejection criteria, removes top-up fault
   failures and restores dup8192 reads, at the cost of +3.6..+9.7 µs first
   submit from the up-front scan and D216's existing chunk0 publish cost versus
   upfront-only (dup8192 +25..29%, bound8192 +16..19%). If chunk0 publish is
   the hard ceiling, fallback remains disabling D216 page retention, not
   dropping up-front validation.
3. Next named test (not authorized here): on an authorized target node with
   the dedicated Engram NVMe at QD64, run one 512-row and one 8192-row step with
   real io_uring, measuring actual first-read, chunk0-ready, full-step latency
   and exact greedy parity for orig/d216/upfront/combined, plus one invalid-late
   layout request to confirm zero SQEs and clean next request on the real path.

## 8. Artifacts and hashes

- `combined/src/{engram_io.cpp,engram_reader.hpp,halomesh_transport.h}`:
  candidate source. `engram_io.cpp` sha256 `942a41d458ab0a7b827e5292c8890b2a68d5bdd8d006193c2e680c5f97eee5ab`;
  `engram_reader.hpp` `bbc4bb076a6acaeb11fa3b7a64d8e0186e27d1883a26b8e8c7ea9648e5a5ceab`;
  `halomesh_transport.h` `0acd887dbe9355de75745cbb933aab2ddabecb997f3c592e05082b5568f32ce2`.
- `combined_vs_V.patch`: zero-offset unified diff against V (3 files, +560/-104
  non-header lines); verified applying to a copy of V.
- `combined_vs_d216.patch`: 11-line up-front addition against D216.
- `harness/d216_harness.cpp` (copy + real chunk0 wall timestamp),
  `harness/d217_harness.cpp` (copy + retained accounting, dup8192 fault cases,
  invalid-layout cases, submitlast mode), `harness/compare_*.py`.
- `build.sh`, `measure.sh`, `make_mutants.py`, `aggregate.py`,
  `check_reject.py`, `mutants/`, `build/` binaries, `logs/`, `meas/`.
- `inputs.sha256`, `manifest.sha256`: input and delivered artifact hashes.
- `PLAN.md` (written before implementation, unedited).
