# D274 REPORT — retain first publication while evicting repeated Engram reads

Assignment C D274, owner `work/d274`, lock/core 6. Private development study.
Inputs verified before work: `Q/mc13`, `Q/d216`, `Q/d216-ready`, `Q/d217`
manifests all passed `sha256sum -c --quiet`; Q = `review/cycle/compare-v1`,
V = `review/reference-v8/kernels` (`transport/src/engram_io.cpp`,
`transport/src/engram_reader.hpp`, `runtime/src/forward.cpp:300-324,407`).
Local input copies are in `orig/`, `mc13/`, `upfront/`, `d216/` (`inputs.sha256`).
No network, agents, target, hardware, real I/O, tracked edits or commits.

## 1. Decision

Implemented a structurally independent **bounded retirement index** on top of
the D217 up-front-validation streaming baseline (`d274/`, delta `d274.patch`
against `upfront/`, 387 lines; `halomesh_transport.h` untouched):

- **Block retirement index** keyed by block id, bounded to `qd * num_chunks`
  entries / `next_pow2(2*cap)` open-addressed slots (1984 used, cap 2048 at
  qd64/8192 tokens; 128 cap at 512 tokens). Each retired block owns one 15-slot
  row table (`retire_rows`: first sink index per local row). Duplicate row
  occurrences are copied from the sink payload of the representative and are
  **not expanded** into extra entries (`no duplicate occurrence expansion`).
- **Staging retirement / promotion**: a completed read is zero-copy retired in
  its existing staging slot (`stage_slot`, `stage_owner`), served from that
  slot while resident, and only a demand-promoted top-up page is copied into a
  bounded owned page ring (`min(1024, qd*(num_chunks-1))` pages, FIFO recycle,
  `page_owner`). Ordinary first reads are never page-copied before first
  publication. On re-use of a retired/staged/promoted page, the trailing 16-byte
  page suffix is revalidated before any scatter.
- **Ahead-of-use validation / zero callbacks on malformed suffix**: D217's
  contiguous full `local_rows` bounds pass runs before any sink write, cache
  lookup, submit or callback; malformed suffix returns `BAD_LAYOUT` with zero
  reads, zero callbacks and a clean reusable reader. No block/group pre-scan is
  performed before chunk 0; the only full-row pass is this explicit validation
  (charged in `first_submit_ns`).
- All ordering, per-chunk prepare/sort/group, late-ref, Tier-1 merge/publish,
  error/cancel/timeout/drain paths remain MC13/D217's; retired state is cleared
  at every gather entry and owner maps are cleared on slot reuse.

Comparison controls: `orig` (unchanged V), `upfront` (D217 MC13+upfront),
`d216` (d216-ready), `mc13` (streaming baseline).

## 2. Exactness, ordering, cleanup, failure and retry

Suite `harness/harness.cpp` (extended d216 69-case harness; +ordered early
callbacks, malformed suffix, first/last submit failure/retry, capcross fixture;
**92 cases** including follow-up next calls) at qd=1,64,128, strict C++20 flags
with no suppressions, `flock -x .../limits/6 taskset -c 6`:

- **d274 vs orig: 92 cases, 0 defects at qd=1, 64, 128.**
- **d274 vs upfront: 92 cases, 0 defects at qd=1, 64, 128.**
- Strict fields: status, ready_rows, callback sequence/order (`order_bad=0`),
  callback-time payload oracle (`cb_bad=0`), cancel flag, oracle rows, full and
  per-chunk sink digests, Tier-1 state digest, distinct block set and
  first-occurrence submit order (`offfirst`), plus new submit/retry cases.
- Malformed suffix (`layout/bad_suffix_mid` cold8192 pos32768,
  `layout/bad_suffix_last` pos65535, `layout/bad_suffix_fine` tiny8 1-row chunks
  pos63): orig/upfront/d274 status 22, subs=0, bytes=0, pub_n=0, ready=0, next
  call OK; D216 exposes late failure (`bad_suffix_fine` qd64: ready=56,
  pub_n=7, subs=56; qd128 also mid/last ready=2048/3968) and is caught by
  strict compare (1 defect qd64, 3 qd128 vs orig). This is D274's safety gain.
- Ordered early publications `early/cold512_c64/{rowsink,flat}` (8 chunks):
  callbacks 64..512 strictly ordered; each callback verifies every newly
  published row against the absolute `row_content` oracle at callback time.
- Duplicates across capacity boundaries: `capcross8192` (1024 blocks, new rows
  per chunk; d274 1792 reads, retire entries 1024, promoted page slots 768 of
  cap 1024) and `evict8192` (4096 blocks; d274 5696 reads, retire entries 1984
  of cap 2048; D216 4672 with full 1024-page pool, 4 MiB retained).
- First and last submit failure (EIO/EINTR/PARTIAL) on cold512 and retry on
  same reader: orig/upfront/d216/d274 all status 20 first call, status 26 FATAL
  on next; first-call ready/pub_seq/scatter/queued identical across arms
  (`submit/eio_last` publishes ready=256 then fails; last partial fails after
  4039 reads; next no reads).
- Failure matrix `harness/faults_harness.cpp` (d217 matrix + last-submit cases,
  **163 call records** per arm): d274 vs orig strict fields (status, ready,
  pub sequence, cancel, cb_bad/cb_rows/depth, oracle, reader_failed, pending,
  queued, cqback, fault, malformed) differ only in `slot_active` on 10
  next-call-after-failed-reader records (`submit/*/next` 9,
  `timeout/held/next_reuse/next` 1): streaming/upfront/D216 already clear
  `prog_slot_block` before returning FATAL while orig leaves stale active slots;
  status remains FATAL in all. d274 vs upfront differs only in 16 top-up-fault
  records (d274 removes those top-up reads so injected faults at those sequence
  numbers are unreachable; e.g. `topupfault/dup512/*/35,36,69` and
  `tiny_same`: d274 OK with 35/1 reads vs upfront E_IO/E_BAD_LAYOUT with 70/2),
  plus d274 fixes D216's 7 late-bad-layout/reuse differences.
- Negative controls (`make_mutants.py`, `build_mutants.sh`): `mut_stage` (does
  not clear retired staging owner on slot reuse) -> **21/92 defects**, oracle
  bad 48,343 on dup8192, 13 others; `mut_row` (copies wrong sink representative)
  -> **14/92 defects**, oracle bad 3,771/7,035. Both caught by absolute oracle
  and callback/chunk checks.

## 3. Reads and schedule distance (exact qd64 rowsink; full table in
`logs/reuse_analysis.txt`, per-qd logs in `logs/suite_*_qd*_final.txt`)

| fixture | orig | mc13/upfront | D216 | d274 |
|---|---:|---:|---:|---:|
| cold512 | 4095 | 4095 | 4095 | 4095 |
| cold8192 | 65266 | 65272 | 65272 | **65271 (+5)** |
| bound512 | 2596 | 2622 | 2622 | **2596 (exact)** |
| bound8192 | 4096 | 5982 | 4357 | **4309 (+213)** |
| dup512 | 35 | 70 | 35 | **35 (exact)** |
| dup8192 | 547 | 2531 | 547 | **1067 (+520)** |
| dupx8192 / allsame512 / collide8192 | 2/1/16 | 64/2/512 | 2/1/16 | **2/1/16** |
| evict8192 | 4096 | 5824 | 4672 | 5696 |
| capcross8192 | 1024 | 3008 | 1024 | 1792 |

All submitted bytes are `4096 * subs` (verified in logs); distinct block sets
and `offfirst`/submit order match orig on every success case. qd1/qd128:
d274 dup8192 558/1092, bound8192 4100/4510, evict8192 4126/7808; D216 547/547,
4100/4630, 4096/6784. Every read is accounted: `subs = distinct + extra reads`;
`logs/reuse_analysis.txt` lists exact fixture repeats, chunk delta and
first-read distance distributions (e.g. dup8192 16,538 repeat block groups,
chunk delta 1..31 median16, first-read distance 0..546 median273; cold8192 261
repeat groups over first-read distance up to 65,213; bound8192 47,420 repeat
groups distance up to 4,095; capcross8192 31,744 repeat groups).

**Read verdict**: D274 beats D216 on cold (-1), bound512 (-26), bound8192 (-48)
and matches D216 on small duplicate fixtures/dupx/allsame/collide; it **loses
on dense duplicate page reuse** (dup8192 +520, evict +1600, capcross +768)
because it intentionally does not copy full 4 KiB pages before first
publication; those pages are only demand-promoted after a miss.

## 4. Measured costs (dev CPU L3; synthetic io_uring only; no real I/O)

Method: `measure.sh 9 2`: 9 interleaved rounds x2 reps (rep0 cold first call,
rep1 warm; nothing discarded) x 5 arms x 2 latency models (L=0, L=100000 ns);
one core6 under exclusive lock6; strict `clang++ -std=c++20 -O3 -DNDEBUG
-Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`. Raw 90 files in
`meas/`, medians `logs/measurement_final.txt`, paired ratios
`logs/paired_final.txt`. `setup` = gather entry -> first submit (validation +
table reset + chunk0 prepare); `first_consumed` = real wall at first callback;
`host` = wall - synthetic device call time. L=0 medians of all 18 reps:

| case | arm | setup/first_submit ns | first_consumed ns | ch0_vnow ns | host ns | wall ns | subs | bytes | vec_bytes | page_used/cap | retire |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cold512 | orig | 357280 | 562899 | 410005 | 463925 | 763950 | 4095 | 16773120 | 213266 | 0 | 0 |
| cold512 | upfront | 116590 | 453802 | 284258 | 337308 | 659141 | 4095 | 16773120 | 315686 | 0 | 0 |
| cold512 | d216 | 114416 | 438148 | 275957 | 319932 | 640836 | 4095 | 16773120 | 315690 | 0 | 0 |
| cold512 | d274 | 114255 | 440603 | 280269 | 335300 | 651031 | 4095 | 16773120 | 327718 | 0 | 64/128 |
| cold8192 | orig | 7168646 | 7397103 | 7229666 | 9670979 | 14412074 | 65266 | 267329536 | 3408296 | 0 | 0 |
| cold8192 | upfront | 237669 | 4192307 | 4032531 | 6320138 | 11235156 | 65272 | 267354112 | 5050916 | 0 | 0 |
| cold8192 | d216 | 207497 | 4214915 | 4060008 | 6121393 | 10998208 | 65272 | 267354112 | 5050980 | 0 | 0 |
| cold8192 | d274 | 239022 | 3979651 | 3788880 | 6106285 | 11015135 | 65271 | 267350016 | 5239588 | 0 | 1984/2048 |
| bound8192 | orig | 3997369 | 4646190 | 4523213 | 5292751 | 5595436 | 4096 | 16777216 | 1442464 | 0 | 0 |
| bound8192 | upfront | 134073 | 2698588 | 2570869 | 5003831 | 5466557 | 5982 | 24502272 | 3973668 | 0 | 0 |
| bound8192 | d216 | 127631 | 2917391 | 2786244 | 4612380 | 4956984 | 4357 | 17846272 | 4235876 | 0 | 0 |
| bound8192 | d274 | 133086 | 2983296 | 2851623 | 5053483 | 5387102 | 4309 | 17649664 | 4162340 | 0 | 1984/2048 |
| dup8192 | orig | 4384225 | 5555680 | 5507415 | 5540207 | 5588412 | 547 | 2240512 | 1213856 | 0 | 0 |
| dup8192 | upfront | 125036 | 927498 | 883244 | 3453910 | 3652562 | 2531 | 10366976 | 3035684 | 0 | 0 |
| dup8192 | d216 | 116369 | 1400122 | 1356434 | 3820488 | 3863030 | 547 | 2240512 | 6895204 | 2240512/4194304* | 0 |
| dup8192 | d274 | 123949 | 1082993 | 1034464 | 4186409 | 4278110 | 1067 | 4370432 | 7215908 | 2129920/4194304 | 547/2048 |
| evict8192 | orig | 2184330 | 2416504 | 2339700 | 2806279 | 3106590 | 4096 | 16777216 | 1311200 | 0 | 0 |
| evict8192 | upfront | 116465 | 1070078 | 990783 | 2553017 | 3002001 | 5824 | 23855104 | 3449380 | 0 | 0 |
| evict8192 | d216 | 110860 | 1549996 | 1468837 | 3372791 | 3723827 | 4672 | 19136512 | 7656036 | 4194304/4194304* | 0 |
| evict8192 | d274 | 127586 | 1147039 | 1064240 | 3027874 | 3489248 | 5696 | 23330816 | 3638052 | 0 | 1984/2048 |
| capcross8192 | orig | 2504216 | 3798323 | 3716571 | 3718090 | 3799716 | 1024 | 4194304 | 1213088 | 0 | 0 |
| capcross8192 | upfront | 116881 | 965405 | 880280 | 2157877 | 2398605 | 3008 | 12320768 | 3297828 | 0 | 0 |
| capcross8192 | d216 | 111666 | 1381802 | 1296232 | 2126988 | 2217398 | 1024 | 4194304 | 6993508 | 4194304/4194304* | 0 |
| capcross8192 | d274 | 133047 | 1139585 | 1051759 | 2745502 | 2888001 | 1792 | 7340032 | 7609124 | 3145728/4194304 | 1024/2048 |

`*` D216 `retained_used/cap` columns from `logs/measurement_final.txt`; its
eager page pool copies full pages at completion (used 2,240,512 B dup8192 and
4,194,304 B evict/capcross before/around publication). D274 peak RSS max
35,732 KB (capcross) vs 650 MiB cap; retire rows 122,880 B reserve; page ring
reserved 4,194,304 B max but touched 0 B cold/bound/evict, 2,129,920 B dup,
3,145,728 B capcross. Total work/scratch well under 64 MiB.

Paired warm (rep1) median ratios, 9 pairs, L=0 (full min/max in
`logs/paired_final.txt`; L=100000 trends in same file):
- **d274/D216**: cold8192 first_consumed 0.980, host 0.999, ch0 0.982, subs
  65272->65271; bound8192 0.972/1.048/0.972, subs 4357->4309; dup8192
  **0.916**/1.105/**0.912**, subs 547->1067; evict **0.836**/**0.891**/**0.829**,
  subs 4672->5696; capcross **0.811**/1.149/**0.793**, subs 1024->1792;
  cold512 0.990/0.979/1.002; bound512 0.999/0.994/0.999; dup512
  1.049/1.034/1.054.
- **d274/upfront**: cold8192 0.974/0.950/0.975; bound8192
  1.128/1.115/1.133; dup8192 1.155/1.183/1.163; evict
  1.079/1.064/1.077; capcross 1.161/1.214/1.177 (retirement recording cost;
  reads 5982->4309, 2531->1067, 3008->1792).
- **d274/orig (unchanged)**: first_submit 0.02-0.43x, first_consumed
  0.19-0.83x, host 0.56-0.89x, ch0 0.18-0.75x across all fixtures.
- L=100000 medians confirm the same direction: dup8192 d274 first_consumed
  1,087,697 ns vs upfront 926,222 / D216 1,288,226; capcross 1,002,245 vs
  upfront 917,014 / D216 1,258,961; bound8192 2,721,717 vs 2,525,220 /
  2,788,438.

## 5. Verdict, limits, gaps

- Meets exactness, ordering, cleanup, malformed-suffix and failure/retry gates
  (0 defects vs orig/upfront across 92 cases x3 qd; negative controls caught).
- First publication / first consumed chunk is retained relative to unchanged
  and improves on D216 for dense duplicate/evict/capcross (0.81-0.98x) and
  first-publication cost; sparse bound improves 48 reads with lower footprint.
- **Known trade-off / gap**: dense duplicate reads are **higher than D216**
  (dup8192 1067 vs 547, evict 5696 vs 4672, capcross 1792 vs 1024) because D216
  buys exact duplicate-block reuse with eager full-page copies before
  publication; D274 defers page bytes to demand promotion. If coordinator C
  requires D216's exact dup read count, D274 should not replace D216 there;
  D216's cost is real (4 MiB pool, page copies, late-layout unsafe without
  upfront). Candidate is not claiming a target hardware speed; all timing is
  L3 dev CPU/L2 device model, synthetic only.
- Residual cold +5 reads vs orig (65271 vs 65266) and bound +213 (4309 vs 4096)
  are accounted top-up reads on promoted/staging misses; no hidden pre-scan or
  cost exclusion. Future isolated node protocol: measure real 4 KiB random
  read latency and chunk-0 consumption on the dedicated Engram NVMe with this
  retirement index vs D216, plus exact greedy parity; next named test for C:
  decide whether D216's eager duplicate-page tier should remain for dense
  duplicate workloads while D274's retirement/upfront policy is used for
  sparse/first-publication paths (D259 integration).

## 6. Exact reproduction

```bash
cd work/d274   # from this worktree
ulimit -c 0; ulimit -Sf 16384; export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
bash build.sh && bash build_faults.sh
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6
for qd in 1 64 128; do
  for a in orig mc13 upfront d216 d274; do
    flock -x $LOCK taskset -c 6 ./build/h_$a suite --qd $qd > logs/suite_${a}_qd${qd}_final.txt
  done
  for b in orig upfront mc13 d216; do
    python3 harness/compare.py logs/suite_${b}_qd${qd}_final.txt \
      logs/suite_d274_qd${qd}_final.txt $b d274 > logs/cmp_${b}_vs_d274_qd${qd}_final.txt || true
  done
done
for a in orig mc13 upfront d216 d274; do
  flock -x $LOCK taskset -c 6 ./build/f_$a matrix > logs/faults_matrix_${a}.txt
done
python3 compare_d217.py logs/faults_matrix_orig.txt logs/faults_matrix_d274.txt orig d274
bash measure.sh 9 2 && python3 aggregate_measure.py > logs/measurement_final.txt && python3 paired.py > logs/paired_final.txt
bash build_mutants.sh   # negative controls: mut_stage 21/92, mut_row 14/92 defects
python3 reuse_analysis.py > logs/reuse_analysis.txt
```

Input hashes: `inputs.sha256`; delivered artifact hashes: `manifest.sha256`
(run `sha256sum -c --quiet manifest.sha256` in this directory). Patch
`d274.patch` applies with `patch -p1` onto a copy of `upfront/transport/src`
and yields byte-identical `d274/engram_io.cpp` and `d274/engram_reader.hpp`.
