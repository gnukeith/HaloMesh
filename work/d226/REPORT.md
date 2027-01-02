# D226 REPORT — repeated-mask W2 sharing does not generalize under partial overlap or real top-10 routing

## Disposition to E (decision)
**NO-GO for `grouped` (D201/Pi exact-mask plan/grouping) as a general shared-weight-read optimization, and NO-GO for claiming the D201 repeated-mask win carries to partial overlap or real D208 routing.** Exact-mask grouping shares a weight-nibble load only when all 224 mask words match; for unrelated and 25/50/75% partially shared masks it produced **zero shared groups**, **zero nibble savings**, and was **~1.03–1.10× slower than scanning** on host (skipping was fastest, 0.80–0.85× scan).

**Panel (D189/D208 union gate) is the only arm that shares under partial overlap, and it is bit-exact, but under the real D187/D208 top-10 route distribution its gain is small and host-neutral.** Across 75 scenarios (4,340 window-local expert runs, 4,650 route slots, 3 seeds, S=1/2/4/8/16), real routing produced **4,030 C=1 runs and only 310 C=2 runs; zero C=3/C=4 runs (`jobs4=0`, `jobs2=310`, `jobs1=4030`)**. Panel shared one weight-scale load per S=2 panel and union-gated nibble loads; logical nibble saving was only 0.5–0.7% (unrelated), 1.6–2.3% (25% shared), 3.2–4.6% (50%), 4.8–6.9% (75%), and 6.5–9.2% (identical) of total scan nibble bytes, while scale saving was 6.5–9.2% of total scan scale bytes only when duplicate experts exist. Panel host time was ~0.98–1.03× scan; skipping was ~0.80–0.85× scan. Even with zero panel runtime overhead and f=1, the measured combined nibble+scale saving is at most ~9.2% of scan weight bytes (S=4 identical; ~5.6% at S=16 p75), bounding `1/(1-f+f/s+h)` below ~1.10× under this workload—not 3×. **No hardware/GPU/target speed claim is made (L3 host only).**

**Recommended disposition:** keep the bit-exact A139/scan path and individually-skipping active-list path; do not ship D201-style grouped sharing on this evidence. Treat panel union sharing as a **conditional, workload-gated** option only for a verified high-duplicate route histogram, and require the named next test below before any device claim. D208 scheduler/route logic is source-bound and reproduced exactly; the panel union/scale sharing arithmetic is exact.

## Inputs, provenance, source-binding
- Q=`/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1`. Assigned inputs present and read: `d201`, `d208`, `d189`, `e224`, `e-match`, `d187`, `d189-hip.sha256`; all supplied manifests passed `sha256sum -c --quiet` using `run.sh` and at outset.
- `e224/manifest.sha256` sha256 = `35009d2a8b5ccdbc1f2ae9b4fb7e918a5ec42570d0e3de00ff4ddd9473de50cb` (matches wave-c pin).
- Explicit 21-file input binding is in `inputs.sha256` (d201/d208/d189/e224/e-match/d187 briefs/source/header/results and `d189-hip.sha256`).
- Independent reimplementation of D187 routing (`ordered_key`, insertion top-10, sigmoid fp64→f32, routed_scale 3.16, windows=4), D208 canonical runs/split `[4]*, [2], [1]`, D168 HMNL v1 geometry, and A139/D189 strict RN arithmetic. **No upstream source was compiled or executed.** Source-binding check: all **10/10** published D208 window-local w4 `(runs, jobs4/jobs2/jobs1)` counts for seeds 1371 and 37 and S=1/2/4/8/16 matched exactly (`D208BIND_RESULT fails=0`).
- Record: production whole-expert HMNL v1 geometry N=1536, K=7168, G=224, stride 26,112 B, record 5,849,216 B including 128 B header; 4 synthetic records (23,396,864 B pool), valid header/CRC/FNV, scale bytes 116..134, deterministic nibble payload. No real weights, payloads, checkpoint, HIP or target access.
- Evidence level: **L3 host** (CPU C++20, synthetic data). No disk I/O on real weights, no hardware assertion.

## Workloads and exact mask controls
- Real routing: D187/D208 `plan_and_route` behavior for seeds 37, 1371 (D208 calibration) and 239 (held-out), E=512, R=3 ranks, top_k=10, S∈{1,2,4,8,16}, window_tokens=4, default `kWindowLocal`; D208 `kPlanMerged` job counts also recorded in `results.txt` (merged is not timed in the primary matrix).
- Constant live count **L=512** (7.14% of K) per sequence mask. Construction with a common core and pairwise-disjoint private sets gives exact pairwise overlap 25/50/75% for all S≤16 while keeping every mask at exactly 512 live bits (`L+(S-1)(1-f)L ≤ K`; tightest f=0.25 gives 6,272≤7,168); unrelated masks are independent fixed-count 512-bit samples. Realized measured pairwise overlaps over all seeds/S: unrelated **7.38%** (6.77–8.40%), p25 **25.00%**, p50 **50.00%**, p75 **75.00%**, identical **100.00%**.
- Activations: finite E4M3 synthetic values (254-code table, signed zero allowed; no preserve-zero tiny values in main matrix); activation scales positive powers of two; masks/acts/ascales per route slot. Slots=4,650; scenarios=75; output-word comparisons=21,427,200 (3 candidate arms × 4,650 slots × 1,536 rows).
- Arms compared on the same record, arithmetic and output order:
  1. `scan`: per-token A139 full 32-bit scan with validation and live/preserve conditional nibble load.
  2. `skip`: validate once, build ctz/popcount active list, execute only needed columns per token; no cross-token sharing.
  3. `grouped`: per window expert-run exact whole-224-word mask grouping (hash + full compare; no hash-only accept), one shared weight nibble byte per (g,j,lane) applied to all exact-equal rows; activations, asc, weight scales and sums recomputed per row (D201 `shared_grouped` semantics; D201 reloads weight scales per row, charged as R×344,064 B/group).
  4. `panel`: D208 schedule (S=1 direct scan row; S=2/4 D189 union-gate panel), one shared weight-scale u16 per panel group, one shared nibble load per union-needed column; staging masks/asc/act copies, y staging copy, union OR ops, job list/launch bytes, LDS traffic and schedule build priced.
- D208 scheduler build measured ~2–10 µs per scenario (median 3 runs), negligible vs W2 compute; descriptor/launch bytes and sched ops are included in the price columns.

## Results: sharing actually happens, and how much it saves
All 75 scenarios × 4 arms passed exact parity: `MATRIX_SUMMARY scenarios=75 slots=4650 parity_mism=0 bad_mism=0` (0 differing output bits; 0 status mismatches; all normal bad flags = 0). Full per-scenario rows are in `results.txt`; aggregated tables in `analysis.txt`.

### Run/duplicate structure (sum over 3 seeds per S and mask relation)
```
S   runs  C=1  C=2  C=3  C=4  jobs4/jobs2/jobs1   pair overlap (unrelated..identical)
1     30   30    0    0    0    0 / 0  / 30       single sequence (degenerate)
2     56   52    4    0    0    0 / 4  / 52       7.7 / 25 / 50 / 75 / 100%
4    109   98   11    0    0    0 / 11 / 98       7.2 / 25 / 50 / 75 / 100%
8    224  208   16    0    0    0 / 16 / 208      7.4 / 25 / 50 / 75 / 100%
16   449  418   31    0    0    0 / 31 / 418      7.2 / 25 / 50 / 75 / 100%
Totals: 4,340 runs (4,030 C1 + 310 C2), 310 S2 panels, 0 S4 panel jobs.
```
No C=3 or C=4 run occurs under real top-10 routing (512 experts, 4-token windows), so the S=4 D189 panel is never launched and S=8/16 reuse window-local C=2 pairs only.

### Logical shared reads vs scan (sum over 3 seeds)
Panel nibble saved bytes (`scan − panel`):
| S | unrelated | identical | p25 | p50 | p75 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | 115,200 | 1,572,864 | 393,216 | 786,432 | 1,179,648 |
| 4 | 310,272 | 4,325,376 | 1,081,344 | 2,162,688 | 3,244,032 |
| 8 | 443,904 | 6,291,456 | 1,572,864 | 3,145,728 | 4,718,592 |
| 16 | 866,304 | 12,189,696 | 3,047,424 | 6,094,848 | 9,142,272 |

- **Grouped nibble saving is 0 B for unrelated and p25/p50/p75 at every S** (`shared_entries=0`; exact 224-word equality never occurs for non-identical masks). For identical masks grouped equals panel nibble saving (S=2:1,572,864; S=4:4,325,376; S=8:6,291,456; S=16:12,189,696 B) because both share the same C=2 duplicate runs (grouped shared entries: 8/22/32/62 across S=2/4/8/16).
- **Panel scale saving** is independent of overlap and equals `#S2 panels × 344,064 B`: S=2 1,376,256 B (4 panels), S=4 3,784,704 B (11), S=8 5,505,024 B (16), S=16 10,665,984 B (31), summed over 3 seeds. Panel shares scale once per panel job; grouped (`D201` semantics) saves **0** weight-scale bytes (reloads per row).
- Panel nibble saving is exactly the union rule: one S=2 panel with live L=512 and pair intersection `p` saves `p×768 B` (e.g., p50: 256×768=196,608 B/panel; p75: 294,912 B/panel; identical: 393,216 B/panel). Unrelated realizes only the accidental ~7% intersection (115 KB at S2 up to 866 KB at S16).
- Relative to total scan nibble/scale bytes, panel saving at S=16 is: nibble 0.5% (unrelated), 3.2% (p50), 4.8% (p75), 6.5% (identical); scale 6.5% if any duplicate; grouped identical nibble 6.5% but scale 0%. At S=2/4 the duplicate count is smaller, so absolute and relative savings are smaller.

### Host timing (L3 only; 2 interleaved timed reps per arm/scenario; reported `med` is upper order statistic of 2; min/max in results; warmup/correctness pass preceded timing)
Aggregate over 3 seeds per S/pattern (mean of scenario `med` ms; ratios in parentheses vs scan):
| S / pattern | scan | skip | grouped | panel |
|---|---:|---:|---:|---:|
| S=1 all | 21.3 | 17.7 (0.83) | 22.6 (1.06) | 21.4 (1.00) |
| S=4 unrelated | 85.50 | 70.66 (0.83) | 92.75 (1.08) | 85.73 (1.00) |
| S=4 identical | 84.46 | 69.86 (0.83) | 90.63 (1.07) | 83.49 (0.99) |
| S=4 p25 | 84.72 | 70.56 (0.83) | 91.96 (1.09) | 85.79 (1.01) |
| S=4 p50 | 84.79 | 70.22 (0.83) | 91.42 (1.08) | 85.30 (1.01) |
| S=4 p75 | 84.64 | 70.25 (0.83) | 91.57 (1.08) | 84.70 (1.00) |
| S=16 unrelated | 344.79 | 282.47 (0.82) | 376.70 (1.09) | 347.21 (1.01) |
| S=16 identical | 339.19 | 277.65 (0.82) | 367.81 (1.08) | 333.91 (0.98) |
| S=16 p25 | 339.32 | 280.90 (0.83) | 368.39 (1.09) | 345.02 (1.02) |
| S=16 p50 | 339.63 | 279.92 (0.82) | 367.96 (1.08) | 341.20 (1.00) |
| S=16 p75 | 310.48 | 247.27 (0.80) | 325.64 (1.05) | 312.86 (1.01) |

Full per-scenario per-seed evidence is in `results.txt`; aggregated tables are in `analysis.txt`. Host variability: mean (max) min→max spread over 2 timed reps = scan 1.41% (8.2%), skip 1.49% (10.0%), grouped 1.75% (7.9%), panel 2.03% (35.0%, one noisy cell); absolute times scale with slots; core 4 was exclusively locked, but the shared host may still show frequency/contention noise. **These are CPU host prototype times, not GPU kernel timings; no hardware speed assertion.**

### Overhead and price examples
D208-style logical pricing (per S=2 panel job): input staging `2 × G × (mask4+asc4+act128)=60,928 B`; charged `2× = 121,856 B` staging-copy bytes; y stage/copy `2×N×4=12,288 B`; list descriptor+launch `24+8*2+64=104 B` (vs 2 independent rows `192 B`, saves 88 B); sched ops `4+2*2=8`; LDS `98,304×S=196,608 B` per job; union gate `5,505,024×(S-1)` lane-ops (66,060,288 lane-ops for seed1371 S=16 p50 =12 panels). Schedule build ~2–10 µs/scenario.
Example seed 1371, S=16, p50 (160 route slots; scan vs panel):
- nibble 62,914,560 → 60,555,264 B (save 2,359,296 B; 12 C2 panels × 50%×512×768); scale 55,050,240 → 50,921,472 B (save 4,128,768 B =12×344,064); total logical weight saved 6,488,064 B.
- 32B sectors: nibble 1,966,080 → 1,892,352; scale 1,720,320 → 1,591,296; raw line requests (no cross-tile reuse assumption) 361,758,720 → 344,064,000 B; unique line footprint 117,964,800 → 111,476,736 B (saves exactly 6,488,064 B).
- Panel charged staging copy 1,462,272 B + y stage 147,456 B + list bytes 14,304 B (list delta saves 1,056 B); net byte saving after staging+list charge remains positive (~5.0 MB before the optional y copy; ~4.9 MB including it). Even so this is only ~6% of that panel's full width read traffic and did not produce a material host speedup.
- **Physical vs logical:** grouping/panel saves *logical load expressions and unique requested bytes* as shown. Whether those become real DRAM/L2 traffic savings depends on cache/line reuse across tiles/panels and on whether the record stays cached between separate token executions; here raw line counts assume no cross-block reuse, unique footprint assumes perfect reuse. No hardware cache/DRAM assertion is made. Shared loads actually occur only in: grouped when all 224 mask words match (none for partial/unrelated), panel scale for every S≥2 panel, and panel nibble for columns present in ≥2 members of that panel (overlap; none for disjoint union). C=1 rows never share loads.

## Controls / exactness (all passed, expected vs observed)
`CONTROL_SUMMARY checks=12 fails=0`; all four arms matched bits and status flags exactly in every control.
| Control | Expected bad mask | Observed (all 4 arms) | Result |
|---|---:|---:|---|
| `valid_base` (S=2 shared experts, identical masks) | 0 | 0 | PASS, 0 mismatches |
| `invalid_asc_v0` (asc=0, dead group) | 4 (scale) | 4 | PASS |
| `invalid_asc_v1` (non-power-of-two 1.5, dead group) | 4 | 4 | PASS |
| `invalid_asc_v2` (asc=+Inf, dead group) | 12 (scale+result) | 12 | PASS |
| `invalid_weight_scale_dead_last_row` (scale byte 255, dead last group,last row, even if omitted) | 12 (scale+result) | 12 | PASS |
| `tail_valid` (K_live=7160, padding zeros) | 0 | 0 | PASS |
| `stale_mask_tail_bit` (mask bit 31 beyond K_live tail) | 2 (activity) | 2 | PASS |
| `stale_mask_hidden_live_input` (bit cleared, nonzero act beyond tail) | 2 | 2 | PASS |
| `dead_nonzero_act` | 2 | 2 | PASS |
| `preserve_zero_tiny` (tiny live act + dead signed-zero columns; exact signed-zero/subnormal order) | 0 | 0 | PASS, bits exact |
| `nonfinite_act` (live +Inf) | 10 (activity+result) | 10 | PASS |
| `NEG stale_reuse` (step-1 grouped result reused for step-2 cleared-mask hidden live input) | fresh bad=2 vs stale bad=0 | 11,119 changed output words | PASS (stale reuse would be wrong) |

Status bits: activity=2, scale=4, result=8. Exact bitwise comparison included unwritten/sentinel rows on nonfinite-result controls; all arms matched.

## Gaps, uncertainty, conditions for improvement, next named test
- **Gaps:** synthetic weights/records/E4M3 activations; no real route histogram from a model payload; no real mask distribution; no GPU/HIP cross-build, wave32/denorm/occupancy/L2 cache-line behavior, or device timing; D208 `kPlanMerged` job counts are recorded (`SCEN merged_jobs`) but merged is not timed or priced in the primary matrix (deviation from PLAN's optional sensitivity); no C≥3 real-route run exists, so S=4 panels/grouped groups R≥4 were not exercised; host timing uses a warp-tile scalar prototype, not device instruction counts (union OR lane-ops/LDS/activation source-expression loads are priced separately in `results.txt`).
- **Conditions for a real total speedup:** `1/(1-f+f/s+h)` with W2 routed phase fraction f, shared-load speedup s, added staging/list/overlap overhead h. Under real top-10 routing the combined nibble+scale saving is ≤6.5% of scan weight bytes at S=16 and ≤9.2% at S=4 (largest measured); even f=1, s→∞ gives at most ~1.10× under this workload, far short of 3×. A 3× claim requires a route distribution with large C (e.g., D208 crafted all-shared S=8/16 or strong expert skew) plus real W2 phase fraction and device measurements. If hardware caches/coalesces repeated loads so physical traffic was already deduplicated, the remaining benefit is only request/instruction/cache-bandwidth savings.
- **Strongest rival:** individually skipping (`skip`) beat scan by ~17–20% host in every cell and beats grouped by ~24–30%; grouped overhead (group hash/compare, per-group active plan, per-row validation/sum, loop structure) exceeds its nibble saving under real routing. For duplicate-heavy exact masks, panel still had lower/equal host time than grouped because scale sharing and D208 staging overlap; grouped only shares nibbles.
- **Named next test for coordinator E:** (1) run the same four arms on a real/sanitized route histogram (and explicitly on the D208 crafted `shared_S`/mixed C=12/7/5/3 workloads) to measure actual C≥2 rate; (2) only if C≥2 panels occur materially, cross-build and device A/B S=2/S=4 panel vs A139 rows with exact bit/status parity, recording actual L2/DRAM sectors, staging copies, schedule/launch overhead, and occupancy; (3) retain scan/skip and reject grouped unless exact-equality groups of size ≥4 are frequent and measured faster on device.
- **Reproduce:** `bash work/d226/run.sh` (self-locks `limits/4`, `taskset -c 4`, strict flags, verifies all pinned inputs/manifests, runs `./d226 2`, writes `results.txt` and `analysis.txt`). Direct command used for final results:
  `cd work/d226 && flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4 taskset -c 4 env TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 bash -c 'ulimit -c 0 -f 16384; ./d226 2 > results.txt'`.
  Final run wall = 121 s on core 4 (RSS check not separately reported by harness; working set ~24 MB pool + <5 MB buffers, below 450 MiB cap; no files >64 MiB generated).
- **Artifacts / hashes:** `d226.cpp`, `analyze.py`, `run.sh`, `PLAN.md`, `REPORT.md`, `results.txt`, `analysis.txt`, `inputs.sha256`, `manifest.sha256`. No tracked edits, no upstream code executed, no commits, no network/target/HIP.
