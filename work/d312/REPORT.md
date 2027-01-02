# D312 REPORT — exact future-use predicate + selective copy at completion

Owner `work/d312`, lock/core 4. Q=`review/cycle/compare-v1`.
Inputs verified (`sha256sum -c --quiet`): Q/d302, Q/d259, Q/d274, Q/d217,
Q/d216-ready, Q/d302/inputs.sha256, V=`review/reference-v8/kernels`.
No real device, storage, io_uring, network, agents, approvals, tracked edits or
commits. Evidence: L1 source/counters, L2 synthetic syscall/virtual device
clock, L3 dev-CPU timing. No target hardware or full-model claim.

## 1. Decision

**REJECT for adoption** (correctness-clean, read-optimal at qd 64/128, but fails
the critical-path/total-cost gate versus both actual D302 sources `combined`
(d259) and `d274`). Candidate `futuse` is delivered as tested artifact plus
minimal diff against `d274`.

What was built on the `d274` base (no runtime knob):
- In the existing full-row validation scan, one open-addressing hash keyed by
  block id (capacity `qd*num_chunks`, same bound as the retire index, plus a
  fixed 65536-bit Bloom prefilter with no false negatives) records the exact
  last chunk each block appears in; a block beyond the bound is untracked and
  keeps the existing top-up path.
- At CQE completion, before publish and before any slot recycle, `future_used`
  is `last_chunk > max(read_chunk, late_ref chunks)`. A future-used block is
  retired and its page copied into the bounded owned pool immediately; a tracked
  block with no later use skips retirement; an untracked block keeps d274's old
  retirement/top-up-page behavior. No staging slot is read after recycle.
- `prog_page_put` no longer reserves the full 4 MiB page pool on first copy.

## 2. Exact fixtures (identical to D302 harness, in `harness/harness.cpp`)

Block space `kBlocks=8533480`, `HM_ENGRAM_ROWS_PER_BLOCK=15`,
`HM_ENGRAM_BLOCK_BYTES=4096`, `chunk_rows=256` unless noted, `token_count*8`
rows per fixture; `rnd64` splitmix64 seeded per fixture.
- cold512 `uniform(512, 0xC01D512)`; cold8192 `uniform(8192, 0xC01D8192)`.
- bound512/bound8192: `block=rnd64()%4096`, row `block*15 + (i&1?14:0)`,
  seeds `0xB0D512/0xB0D8192`.
- dup512 `window(512,1000000,512,0xD0B512)`; dup8192
  `window(8192,2000000,8192,0xD0B8192)`; dupx8192 `window(8192,3000000,16,0xD0B16)`.
- collide512/8192: 16 fixed blocks `{17,23,...,101}`, `(i*5+i/64)%16`,
  slot `(i*7+i/128)%15`.
- evict8192: `c=i/2048`, `pos=i%2048`, `b=(c*512+pos%1024)%4096`,
  slot `(pos%15+pos/1024+c)%15`.
- capcross8192: `b=pos%1024`, slot `(c+(pos>=1024))%15`.
- faralias8192: 32 chunks, 4096-block window, repeat every 8 chunks.
- allsame512 row 12345; onechunk256 `0x0C256`; odd300 `0x0D300`; tiny1 `0x0001`;
  tiny8 chunk_rows=1 `0x708`; early512_c64 chunk_rows=64 `0xC01D512`;
  hitmix8192 `0x4178192` with odd 256-token chunks pre-seeded in tier1 cap 8192.
- faults harness fixtures/adversarial matrix unchanged from D302/D217.

## 3. Correctness / edge controls (all pass)

Strict `clang++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
-ffp-contract=off`, no suppressions, one core under `flock limits/4`.

| Check | qd=1 | qd=64 | qd=128 |
|---|---:|---:|---:|
| suite futuse vs orig | 92 cases 0 defects | 92/0 | 92/0 |
| suite futuse vs upfront | 92/0 | 92/0 | 92/0 |
| suite futuse vs combined (d259) | 92/0 | 92/0 | 92/0 |
| suite futuse vs d274 | 92/0 | 92/0 | 92/0 |
| fault matrix futuse vs combined | 163 calls 0 strict diff | 163/0 | 163/0 |
| fault matrix futuse vs d274 | 163 calls 0 strict diff | 163/0 | 163/0 |
| fault matrix futuse vs orig | 10 inherited `slot_active` strict diffs (same as combined/d274 vs orig; statuses FATAL 26 identical), rest match | 10 | 10 |

Preserved: cold no-hit, duplicate, aliases, capcross, sparse/far, eviction,
faults (short/err/badpad/timeout/cancel), retry, malformed suffix
(`bad_suffix_mid/last/fine` zero submit/callback/publish, next call OK),
corrupt offset negative control, bad slot/malformed CQE, late retire/next reuse.
Negative controls: `mut_off_futuse` (submit offset `(block+1)*4096`) caught
**70/92** defects at qd64; `mut_stale_futuse` (no stage-owner clear on slot
reuse -> post-recycle stale page) caught **21/92** defects at qd64.

## 4. Read counts (rowsink suite; exact fixtures)

| fixture | orig | combined (d259) | d274 | futuse |
|---|---:|---:|---:|---:|
| cold512 | 4095 | 4095 | 4095 | 4095 |
| cold8192 | 65266 | 65272 | 65271 | **65266** |
| bound512 | 2596 | 2622 | 2596 | **2596** |
| bound8192 | 4096 | 4357 | 4309 | **4100** |
| dup512 | 35 | 35 | 35 | 35 |
| dup8192 | 547 | 547 | 1067 | **547** |
| dupx8192 | 2 | 2 | 2 | 2 |
| collide8192 | 16 | 16 | 16 | 16 |
| evict8192 | 4096 | 4672 | 5696 | **4608** |
| capcross8192 | 1024 | 1024 | 1792 | **1024** |

qd128: cold8192 65266 (combined 65279, d274 65277), bound8192 4168 (4630/4510),
dup8192 547 (547/1092), evict8192 6528 (6784/7808), capcross8192 1024
(1024/2048). qd1 capacity bound (`qd*num_chunks=32`) leaves dup8192 558 like
d274 (combined 547), evict8192 4096 (combined 4096, d274 4126), capcross1024.
Every submitted byte is 4096*subs; all success sink/tier1/offfirst/oracle match.

## 5. Cost: before first callback vs whole call, queue/virtual vs host (L=0, qd64, 3 interleaved rounds x2 reps, rep0 cold retained)

Medians (`logs/analyze_main.txt` has full paired ratios and all columns):
| case | arm | first_submit µs | first_consumed µs | chunk0_vnow µs | host µs | vnow ms | subs | early_copy B | alloc N/B | vec B | RSS KB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| cold512 | combined | 142 | 566 | 337 | 407 | 0.407 | 4095 | 0 | 30/266362 | 315690 | 11862 |
| cold512 | d274 | 144 | 591 | 361 | 442 | 0.442 | 4095 | 0 | 32/272376 | 327718 | 11986 |
| cold512 | futuse | 151 | 575 | 355 | 419 | 0.419 | 4095 | 0 | 34/310772 | 371750 | 11886 |
| cold8192 | combined | 275 | 4950 | 4724 | 8311 | 8.311 | 65272 | 0 | 42/4264207 | 5050980 | 37024 |
| cold8192 | d274 | 345 | 5686 | 5431 | 9203 | 9.207 | 65271 | 0 | 44/4358511 | 5239588 | 37304 |
| cold8192 | futuse | 474 | 5654 | 5429 | 9250 | 9.248 | 65266 | 24576 | 50/4942217 | 5854020 | 37786 |
| bound8192 | combined | 165 | 4017 | 3848 | 7501 | 7.502 | 4357 | 0 | 43/3318031 | 4235876 | 37024 |
| bound8192 | d274 | 188 | 4537 | 4348 | 8405 | 8.405 | 4309 | 0 | 44/3281263 | 4162340 | 37300 |
| bound8192 | futuse | 888 | 6430 | 6249 | 10241 | 10.241 | 4100 | 4194304 | 56/7571817 | 8483620 | 39356 |
| dup8192 | combined | 160 | 1951 | 1888 | 5585 | 5.585 | 547 | 2179072 | 41/4009229 | 6895204 | 37176 |
| dup8192 | d274 | 165 | 1575 | 1505 | 6250 | 6.250 | 1067 | 0 | 45/4237677 | 7215908 | 37392 |
| dup8192 | futuse | 528 | 2510 | 2450 | 6287 | 6.287 | 547 | 2179072 | 49/6233449 | 7145252 | 39356 |
| evict8192 | combined | 157 | 2026 | 1906 | 4947 | 4.947 | 4672 | 4194304 | 48/4770061 | 7656036 | 39080 |
| evict8192 | d274 | 167 | 1654 | 1540 | 4693 | 4.693 | 5696 | 0 | 43/2756975 | 3638052 | 37392 |
| evict8192 | futuse | 420 | 2483 | 2364 | 6369 | 6.369 | 4608 | 4194304 | 56/7047529 | 7959332 | 39356 |
| capcross8192 | combined | 170 | 2254 | 2137 | 3522 | 3.522 | 1024 | 4194304 | 42/4107533 | 6993508 | 39080 |
| capcross8192 | d274 | 167 | 1835 | 1714 | 4144 | 4.144 | 1792 | 0 | 46/4630893 | 7609124 | 38384 |
| capcross8192 | futuse | 406 | 2959 | 2843 | 4465 | 4.465 | 1024 | 4194304 | 50/6331753 | 7243556 | 39356 |
| faralias8192 | combined | 174 | 3558 | 3331 | 5341 | 5.341 | 6080 | 0 | 42/3186959 | 3973732 | 39080 |
| faralias8192 | d274 | 173 | 4044 | 3804 | 5620 | 5.620 | 4464 | 0 | 44/3281263 | 4162340 | 38384 |
| faralias8192 | futuse | 412 | 5088 | 4858 | 6364 | 6.364 | 4096 | 4194304 | 55/7387497 | 8299300 | 39356 |
| hitmix8192 | combined | 203 | 4879 | 4657 | 18250 | 18.251 | 64470 | 0 | 73/6820015 | 5050980 | 40228 |
| hitmix8192 | d274 | 215 | 4833 | 4607 | 17986 | 17.987 | 64469 | 0 | 75/6914319 | 5239588 | 40556 |
| hitmix8192 | futuse | 406 | 5524 | 5294 | 20008 | 20.009 | 64463 | 28672 | 81/7498025 | 5854020 | 40844 |

Cleanup (`free_count` medians) and queue/virtual separated: futuse frees
24/39/45/38/45/39/44/70 vs combined 24/36/35/33/40/34/35/67 for
cold512/cold8192/bound8192/dup8192/evict8192/capcross8192/faralias8192/hitmix8192;
queue/virtual columns are `chunk0_vnow_ns`, `vnow_ns` above, host columns are
`first_submit_ns`/`first_consumed_ns`/`host_ns`; never subtracted across clocks.

Paired ratios (3 rounds, rep0 cold; full min/max in `logs/analyze_main.txt`):
- **futuse/combined L=0 rep0**: cold512 fc 0.985; cold8192 fc 1.067, host 1.042;
  bound8192 **fc 1.597, host 1.450**; dup8192 fc 1.167, host 1.012;
  evict8192 fc 1.261, host 1.185; capcross fc 1.483, host 1.399;
  faralias **fc 1.537, host 1.201**; hitmix fc 1.164, host 1.165.
- **futuse/d274 L=0 rep0**: cold512 fc 0.991; cold8192 fc 0.976, host 0.979;
  bound8192 fc 1.501, host 1.248; dup8192 fc 1.601, host 1.000;
  evict8192 fc 1.625, host 1.394; capcross fc 1.759, host 1.174;
  faralias fc 1.351, host 1.204; hitmix fc 1.206, host 1.090.
- **L=100000 rep0 futuse/d274**: dup8192 whole vnow **0.797** (fewer reads)
  but fc **1.487**; capcross whole vnow **0.783** but fc **1.538**;
  evict vnow 0.959 but fc 1.559; cold8192 fc 0.951/host 0.947;
  bound8192 fc 1.326. Versus combined at L=100000: cold8192 fc 1.093/host1.084,
  bound8192 fc1.441/host1.190, dup8192 fc1.227, evict fc0.892, capcross fc1.229,
  faralias fc1.212/vnow0.765.
- Depth (L=20000ns, 2 rounds): qd1 futuse/combined cold8192 fc 1.155/host1.108,
  dup8192 fc 0.849/host0.849 (subs 547->558), evict fc 0.833, capcross fc0.827;
  qd128 futuse/combined cold8192 fc1.090, bound8192 fc2.331/host1.573,
  dup8192 fc1.466, evict fc1.605, capcross fc1.967, faralias fc1.628.
- Pre-scan alone (`logs/scan_*`): futuse bad_last wall 8.1 µs@512 and 162.1 µs@8192
  vs combined 0.59/14.2 µs and d274 0.51/13.0 µs. This predicate scan is charged
  in every first_submit/first_consumed above (never excluded).

## 6. Why rejected / gaps

- F4/F1/F2/F3 pass: exact parity, malformed suffix, corrupt offset, bad slot,
  retry, stale-page negative control all pass.
- F5 fails: the exact predicate adds ~0.13–0.16 ms at 8192 tokens before first
  submit (2–4x first_submit) and selective early copy adds 4 MiB copies on
  bound/evict/capcross/faralias before first callback. Critical path regresses
  1.35–1.76x vs d274 on dense/bound/faralias and 1.17–1.60x vs combined; whole
  host also regresses vs combined on bound8192 (1.45x), evict (1.19x), capcross
  (1.40x), faralias (1.20x) and vs d274 on bound/evict. The read savings are
  real (dup8192 1067->547, capcross 1792->1024, evict 5696->4608, bound8192
  4309->4100, cold8192 exact 65266) and whole virtual time improves at L=100us
  on dense dup/capcross, but this does not satisfy "critical path without total
  regression".
- Capacity boundary: predicate hash is bounded to `qd*num_chunks` (D302 rule);
  at qd1 (cap 32) dup8192 stays 558 (not 547). No post-recycle read was found.
- Not tested: real io_uring/NVMe, Rust runtime caller, HIP/target, full model,
  or distributional/sampled parity (no model invoked). All timing is L3 dev CPU
  and L2 virtual clock; absolute µs/ms are not target speed claims.

## 7. Integration and next named test for coordinator C

Do not replace `combined` or `d274` with `futuse` as-is. Keep the tested
`futuse` source/diff only as evidence. Next named test: evaluate a row-level
future-use predicate (copy only when a later chunk needs a row not already in
the retire row table) and a slot-pinned publish-before-copy schedule on the
same fixtures/qd; reject unless first-callback and whole-call both stop
regressing versus d259 and d274. Coordinator C owns integration/review pairs.

## 8. Repro

```bash
cd work/d312
ulimit -c 0; ulimit -Sf 16384; export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
bash build.sh
for qd in 1 64 128; do
  for a in orig upfront combined d274 futuse; do
    flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4 taskset -c 4 \
      ./build/h_$a suite --qd $qd > logs/suite_${a}_qd${qd}.txt
  done
  python3 harness/compare.py logs/suite_combined_qd${qd}.txt logs/suite_futuse_qd${qd}.txt combined futuse
  python3 harness/compare.py logs/suite_d274_qd${qd}.txt logs/suite_futuse_qd${qd}.txt d274 futuse
done
for a in orig combined d274 futuse; do
  flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4 taskset -c 4 ./build/f_$a matrix > logs/faults_${a}.txt
done
python3 harness/compare_d217.py logs/faults_combined.txt logs/faults_futuse.txt combined futuse
bash run_measure.sh
python3 harness/analyze_d312.py 'meas/main/*.txt' > logs/analyze_main.txt
python3 harness/analyze_d312.py 'meas/depth/*.txt' > logs/analyze_depth.txt
# negative controls: logs/suite_mut_off_futuse_qd64.txt (70/92),
# logs/suite_mut_stale_futuse_qd64.txt (21/92)
```
Inputs: `inputs.sha256`; artifacts: `manifest.sha256` (`sha256sum -c --quiet`).
