# D302 REPORT — combined (D259) vs d274 on one cold calendar

Owner work/d302, lock/core 5. Inputs verified (`d259`, `d274`, `d217`, `d216-ready`,
V=`review/reference-v8/kernels`). Arms bound, no semantic edits:
- combined = V + `d259/combined_vs_V.patch`, sha256 `942a41d4...eee5ab`.
- d274 = `d217/upfront` + `d274/d274.patch`, sha256 `acda11b1...ff753`.
- controls orig/upfront. Strict `clang++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra
  -Werror -fno-fast-math -ffp-contract=off`, one core under `flock limits/5`.
Fake io_uring: known per-read latency, qd concurrency, identical fixtures/ring/
sink/tier1/device. `first_consumed_ns`=real wall to first callback; `chunk0_vnow`
=virtual device clock at first callback; `vnow`=whole virtual; `host/wall`=whole.
Pre-scan is charged in every first_submit/first_consumed (timed alone in §4).

## 1. Parity (F1/F4): 92-case suite x qd 1/64/128 + 163-call fault matrix
combined vs d274: **92 cases 0 defects at qd 1/64/128**; orig/upfront vs both
also 0 defects. 163 fault/adverse/retry calls: **0 strict diffs** (status, ready,
pub_seq/cb order, cancel, cb_bad/rows/depth, oracle, reader_failed, pending,
queued, cqback, slot_active, fault, malformed). Both clear slot_active on the
same 10 failed-reader next calls vs orig (status FATAL identical; inherited).
Bad-layout late/fine/mid/last: status 22, 0 subs/cb/pub, next OK in both.
Submit first/last EIO/EINTR/partial retry: identical first status 20 / next 26.

## 2. First-chunk vs whole, reads, copy, memory (qd64 medians, 5x2 reps)
L=0 (µs except bytes; first_consumed/ch0v/whole host; `ecopy`=bytes copied to
owned pool before first callback; `final`=owned page bytes at end):

| case | arm | fc | ch0v | host | vnow_ms | subs | ecopy | final | vecB | allocN/B | rssKB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| cold512 | comb | 419 | 262 | 303 | 0.303 | 4095 | 0 | 0 | 316K | 30/266K | 11 |
| cold512 | d274 | 420 | 265 | 303 | 0.304 | 4095 | 0 | 0 | 328K | 32/272K | 11 |
| cold8192 | comb | 4164 | 3999 | 6200 | 6.202 | 65272 | 0 | 0 | 5.05M | 42/4.26M | 37 |
| cold8192 | d274 | 4384 | 4218 | 6666 | 6.669 | 65271 | 0 | 0 | 5.24M | 44/4.36M | 37 |
| bound8192 | comb | 3071 | 2943 | 4943 | 4.944 | 4357 | 0 | 0 | 4.24M | 43/3.32M | 37 |
| bound8192 | d274 | 3113 | 2982 | 4939 | 4.939 | 4309 | 0 | 0 | 4.16M | 44/3.28M | 37 |
| dup8192 | comb | 1536 | 1494 | 4159 | 4.159 | 547 | 2.18M | 2.24M | 6.90M | 41/4.01M | 37 |
| dup8192 | d274 | 1205 | 1156 | 4652 | 4.652 | 1067 | 0 | 2.13M | 7.22M | 45/4.24M | 37 |
| evict8192 | comb | 1541 | 1459 | 3383 | 3.383 | 4672 | 4.19M | 4.19M | 7.66M | 48/4.77M | 39 |
| evict8192 | d274 | 1193 | 1111 | 3067 | 3.067 | 5696 | 0 | 0 | 3.64M | 43/2.76M | 37 |
| capcross | comb | 1434 | 1352 | 2310 | 2.310 | 1024 | 4.19M | 4.19M | 6.99M | 42/4.11M | 39 |
| capcross | d274 | 1118 | 1038 | 2623 | 2.623 | 1792 | 0 | 3.15M | 7.61M | 46/4.63M | 38 |
| faralias | comb | 2504 | 2345 | 3561 | 3.561 | 6080 | 0 | 0 | 3.97M | 42/3.19M | 39 |
| faralias | d274 | 2907 | 2740 | 3778 | 3.778 | 4464 | 0 | 0 | 4.16M | 44/3.28M | 38 |
| hitmix | comb | 3806 | 3647 | 13639 | 13.641 | 64470 | 0 | 0 | 5.05M | 73/6.82M | 40 |
| hitmix | d274 | 3851 | 3691 | 12889 | 12.891 | 64469 | 0 | 0 | 5.24M | 75/6.91M | 40 |
| early512_c64 | comb | 221 | 182 | 245 | 0.245 | 4095 | 0 | 0 | 316K | 30/266K | 39 |
| early512_c64 | d274 | 233 | 191 | 254 | 0.254 | 4095 | 0 | 0 | 363K | 32/290K | 38 |

L=100000 known latency, same reps (paired d274/combined medians from 5 rounds):
- **cold no-hit**: cold512 fc 1.05 (447 vs 435µs), ch0 1.01, host 1.13,
  vnow 1.007; cold8192 fc 0.99 (4.26 vs 4.27ms), ch0 0.995, host 1.003,
  vnow 1.000, subs 65271/65272. Cold is parity; d274 pays +189KB vec/retire rows.
- **dense alias**: dup8192 fc **0.745** (d274 1.11ms vs comb 1.48ms), ch0 0.837,
  but whole vnow **1.327** (6.65ms vs 5.02ms), host 1.051, subs 1067/547,
  early bytes 2.36MB/2.24MB, early page-copy 0/2.18MB, alloc bytes +5.7%.
  evict fc 0.766/ch0 0.881, whole vnow 1.132, host 0.930, subs 5696/4672.
  capcross fc 0.800/ch0 0.905, whole vnow 1.376, host 1.135, subs 1792/1024.
- **sparse/far alias/hit pattern**: bound8192 fc 1.083, vnow 1.009, subs 4309/4357;
  faralias fc 1.145 but whole vnow **0.841** (10.63 vs 12.89ms), host 1.137,
  subs 4464/6080; hitmix (odd chunks tier1-seeded) fc 1.050, whole vnow 1.013,
  host 1.130; subs 64469/64470 (hits pattern identical 821/64715 accounted).
Memory: max peak RSS 40MB; vec 3.64–7.61MB; owned pages combined cap 4MiB
(2.24MiB dup, 4MiB evict/capcross); d274 reserve 4MiB, used 0 cold/bound/evict/
falar, 2.13MiB dup, 3.15MiB capcross; retire table 7.7–123KB. Allocations per
cold call: +1–4 allocs / +6–190KB for d274 vs combined at L=0 rep0 (both reuse
across warm reps, so rep0 is the allocation truth). D274 allocates retire table
(qd*chunks entries) eagerly every call; combined allocates row/retain tables
lazily only when dense/reuse gates fire, and its dense dup/capcross allocates
~1.0–2.0MB more early pages.

## 3. Depth 1/64/128 (L=20000ns, 3 rounds, medians)
| case | qd | fc real comb/d274 (µs) | ch0 virtual comb/d274 (ms) | wall comb/d274 (µs) | subs comb/d274 |
|---|---:|---|---|---|---|
| cold512 | 1 | 785/810 | 41.3/41.3 | 1333/1379 | 4095/4095 |
| cold512 | 64 | 468/453 | 0.9/0.9 | 677/651 | 4095/4095 |
| cold512 | 128 | 485/465 | 0.6/0.6 | 712/674 | 4095/4095 |
| cold8192 | 1 | 4725/4872 | 45.3/45.4 | 24534/25099 | 65266/65266 |
| cold8192 | 64 | 4467/4526 | 4.9/5.0 | 11630/11966 | 65272/65271 |
| cold8192 | 128 | 2677/2955 | 2.8/3.1 | 12675/12499 | 65279/65277 |
| dup8192 | 1 | 4178/4421 | 14.7/15.0 | 4224/4529 | 547/558 |
| dup8192 | 64 | 1412/1204 | 1.5/1.3 | 4139/4645 | 547/1067 |
| dup8192 | 128 | 974/738 | 1.0/0.8 | 4219/4529 | 547/1092 |
| capcross8192 | 1 | 3088/3578 | 23.4/23.8 | 3089/3598 | 1024/1036 |
| capcross8192 | 64 | 1332/1152 | 1.6/1.4 | 2215/2804 | 1024/1792 |
| capcross8192 | 128 | 827/629 | 0.9/0.7 | 2240/2803 | 1024/2048 |
| hitmix8192 | 1 | 4609/4429 | 45.0/44.9 | 31742/30462 | 64463/64463 |
| hitmix8192 | 64 | 4104/3958 | 4.6/4.4 | 16885/17952 | 64470/64469 |
| hitmix8192 | 128 | 1908/1930 | 2.1/2.1 | 19729/18665 | 64479/64478 |
*At qd1 the page/retire caps collapse (0/1 page slots), so dense topups are
fewer: dup8192 558 vs 547, capcross 1036 vs 1024; qd64/128 d274 pays the full
stage-recycle topups (1067/1092 dup, 1792/2048 capcross).

## 4. Pre-scan scale (included, not excluded)
scan `bad_last - bad_first` medians (5 reps): combined 0.38µs@512, 12.75µs@8192;
d274 0.45µs@512, 13.46µs@8192. `first_submit` medians at L=0: comb 113µs/222µs
(512/8192), d274 114/237µs. No split: all fc/host include this pass at each scale.

## 5. Negative control (F5)
`src/mut_off_{combined,d274}` = submit offset `(block+1)*4096`: both arms caught
**70/92 defects** at qd64, oracle bad 4096–65536/case, cb_bad+chunk+sink+submit
order; clean arms oracle=0. (Hybrid deferred-copy experiment also failed 8/92:
slot recycle before flush -> stale pages; preserved in logs/suite_hybrid*.)

## 6. Verdict + data-independent online first-chunk choice (F6)
Neither current arm dominates. Combined wins dense dup/capcross whole at 100µs
(2x fewer reads) but pays 2.18–4.19MB early copy -> 24–32% later first chunk;
d274 wins first chunk and sparse/faralias whole/reads at lower vec/page memory
but pays 2x reads on dense dup and +50–75% more on evict/capcross.

Defensible online rule (no new knob, uses only rows already scanned):
during the existing full-row validation pass build a tiny per-block
`last_chunk`/`next_use` predicate (hash bounded to qd*chunks, reusing the
retire table); at each completion copy page to owned pool **iff that block
appears in a later chunk** (exact future-use, not whole-chunk density); stage
zero-copy otherwise. First chunk copies only actually-reused blocks (dup ~same
2.1MB, cold/bound/faralias/hitmix ~0), keeps d274's zero-copy rc/stage path and
combined's zero rereads; if first-chunk metric is hard, publish chunk0 before
copying only those bounded reused pages (slot-safe flush per CQ batch), never
copying singleton/cold pages. Measure first; no threshold knob.

## 7. Hash/repro
Inputs: `inputs.sha256`; artifacts: `manifest.sha256` (`sha256sum -c --quiet`).
Repro: `bash build.sh`; suite loops `h_* suite --qd {1,64,128}` + `harness/compare.py`;
`for a in orig upfront combined d274; f_$a matrix` + `compare_d217.py`;
measure battery in `run_measure.sh`; analyze `harness/analyze.py meas/main/*.txt`.
Next named test for C: adopt exact future-use predicate in the integrated reader
and re-run this calendar at qd64 real NVMe latency + exact greedy parity.
