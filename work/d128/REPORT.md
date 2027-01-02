# d128 — q06 recovery, ragged-chain validation, and correction report

Status: validation completed on host CPU. No approval, hardware run, or speed
[Local workflow details omitted.]

## Result
- Restored `q06.patch` cleanly onto a private copy of `cycle/pinned/q05/candidate/hip/linear.hip`.
  Restored source sha256 `ba56cb5e5fbb271b96a9f1fdb6e14e422509e0d40531bbd03ffa5a64575f5c7c`.
- No semantic code correction to q06 was needed. `q06_minimal.patch` is the
  clean q05->q06 diff; applying it to a fresh q05 copy yields the same source
  sha256 (and `q06.patch` restores the same source).
- `tests/validate_q06.py`: **PASS**, 38 shape/length cases, 0 failures.
  Covers real ragged chain metadata, every actual launch shape/layout
  (First/Second x Routed/Shared x Rows 16/32/64 x padded/compact_bk128/
  compact_bk64 as applicable), phased and non-phased panels, logical bytes,
  barriers, and all negative controls.
- The prior `q06_counter.py` could not complete as-is: exit 1 with
  `Unknown: unbalanced ()` while parsing grouped_tile's control structure.
  Its simulator also had material modeling errors (below). Fixed library is
  `tests/q06_counter.py`; prior input copy is preserved unchanged as
  `tests/q06_counter_prior.py`; changes are in `counter_fix.diff`.

## Evidence level and scope
L1 math (byte/work identities) + L2 source-bound simulation (representative
thread control-flow event counts, WAR/RAW LDS hazard model) + L3 host compile
and run of the real `grouped.hpp` metadata functions. No L4 hardware, model
run, or timing. Actual speed requires elapsed complete matched work, successful
tasks, exact target parity, native weights, and guard active; none is claimed.

## Host ragged metadata validation (L3)
`tests/grouped_meta.cpp` includes the pinned candidate `grouped.hpp`, builds
actual `ExpertTile` lists via `expert_tile`/`chain_head`, and verifies with
`chain_length` that every tile belongs to exactly one chain, no chain crosses
an expert or overruns, tile rows stay in `[1, Rows]`, and tile count fits
`tile_limit`/`tile_capacity`. Output: `meta.jsonl` (12 records).

| case | m/expert | Rows | routed tiles | heads len2/len1 | ragged len-2 tails | tile rows | shared tiles/lengths |
|---|---:|---:|---:|---:|---:|---:|---|
| r16_ragged | 34/13 | 16 | 22 | 6/10 (chain=2) | 3 | 2..16 | 1: [1] (rows 34) |
| r32_ragged | 66/13 | 32 | 22 | 6/10 (chain=2) | 3 | 2..32 | 2: [2] (rows 64,2; ragged len-2) |
| r64_ragged | 130/7 | 64 | 18 | 6/6 (chain=2) | 1 | 2..64 | 3: [2,1] (rows 64,64,2) |

For compact layouts chain=1: routed heads=tiles and all lengths 1 (22/22/18),
shared heads=tiles all length 1. Runs exercise three-tile experts (heads
`[2,1]`), ragged length-2 second tiles, and shared ragged tails. Binary:
`bin/grouped_meta` from `clang++ -std=c++20 -O0 -I <pin>/candidate/hip -I
<pin>/candidate/include tests/grouped_meta.cpp -o bin/grouped_meta`.

## Barrier and bytes evidence (L1/L2)
`tests/validate_q06.py` simulates stock, q05, q06 and faulty variants on the
real chain lengths from `meta.jsonl`. Per-tile work counts are representative
thread event counts divided by chain length; bytes are CTA logical bytes:
`stage_plane` writes `68 * bn * depth` LDS bytes (64 data + 4 scale per
row/slot), `stage_activations` writes `68 * Rows * depth` LDS bytes, and each
`fetch_weight` loads 16 global bytes (`uint4`). Event counts are
cross-checked against the byte model in every case. Representative rows
(columns: stage / fetch / jobs, barriers total / K-loop, LDS weight+act bytes,
global fetch bytes):

| case (L=2 unless noted) | variant | stage | fetch | jobs | barriers tot/K | weight LDS B | act LDS B | total LDS B | fetch B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r16 F Routed padded rows16 | stock | 80 | 80 | 9 | 80 / 79 | 1,392,640 | 174,080 | 1,566,720 | 327,680 |
| | q05 | 80 | 40 | 48 | 81 / 79.5 | 1,392,640 | 174,080 | 1,566,720 | 163,840 |
| | q06 | 40 | 40 | 9 | 81 / 79.5 | 696,320 | 174,080 | 870,400 (-44.44%) | 163,840 |
| r32 F Routed padded rows32 | stock | 80 | 80 | 9 | 80 / 79 | 1,392,640 | 348,160 | 1,740,800 | 327,680 |
| | q05 | 80 | 40 | 48 | 81 / 79.5 | 1,392,640 | 348,160 | 1,740,800 | 163,840 |
| | q06 | 40 | 40 | 9 | 81 / 79.5 | 696,320 | 348,160 | 1,044,480 (-40.00%) | 163,840 |
| r32 S Routed padded rows32 | stock | 64 | 64 | 8 | 63 / 63 | 1,114,112 | 278,528 | 1,392,640 | 262,144 |
| | q05 | 64 | 32 | 8 | 63.5 / 63.5 | 1,114,112 | 278,528 | 1,392,640 | 131,072 |
| | q06 | 32 | 32 | 8 | 63.5 / 63.5 | 557,056 | 278,528 | 835,584 (-40.00%) | 131,072 |
| r32 F Shared padded rows64 | stock | 160 | 160 | 0 | 159 / 159 | 1,392,640 | 696,320 | 2,088,960 | 655,360 |
| | q05 | 160 | 80 | 0 | 159.5 / 159.5 | 1,392,640 | 696,320 | 2,088,960 | 327,680 |
| | q06 | 80 | 80 | 0 | 159.5 / 159.5 | 696,320 | 696,320 | 1,392,640 (-33.33%) | 327,680 |
| r32 S Shared padded rows64 | q05 | 64 | 32 | 0 | 127.5 / 127.5 | 557,056 | 557,056 | 1,114,112 | 131,072 |
| | q06 | 32 | 32 | 0 | 127.5 / 127.5 | 278,528 | 557,056 | 835,584 (-25.00%) | 131,072 |
| r64 F Routed padded rows64 **phased** | q05 | 80 | 40 | 48 | 159.5 / 159.5 | 1,392,640 | 696,320 | 2,088,960 | 163,840 |
| | q06 | 80 | 40 | 9 | 159.5 / 159.5 | 1,392,640 | 696,320 | 2,088,960 (0%) | 163,840 |
| r64 F Routed compact_bk128 rows64 L1 | q05 | 80 | 80 | 48 | 79 / 79 | 1,392,640 | 696,320 | 2,088,960 | 327,680 |
| | q06 | 80 | 80 | 9 | 79 / 79 | 1,392,640 | 696,320 | 2,088,960 (0%) | 327,680 |
| r16 F Routed compact_bk64 rows16 L1 | q05 | 160 | 160 | 88 | 160 / 159 | 1,392,640 | 174,080 | 1,566,720 | 327,680 |
| | q06 | 160 | 160 | 9 | 160 / 159 | 1,392,640 | 174,080 | 1,566,720 (0%) | 327,680 |

Across all non-phased length-2 cases q06 halves weight-panel LDS staging bytes
per tile while activation LDS bytes and global fetch bytes stay equal to q05;
global fetch bytes of q05/q06 are already half stock for chain length 2 (both
phased and non-phased). Per chain the saving is
`steps * 68 * bn * depth * projections` bytes. Phased, compact (`Chain=1`) and
ragged length-1 chains show zero q06 stage/byte change. q06 barrier counts per
tile equal q05 in all 38 cases (some non-phased length-2 shapes carry +0.5 to
+1.0 barrier/tile vs stock from the q05 chain structure; q06 did not add any
barrier vs q05).

## Disproof / negative results and counter corrections
1. Prior `q06_counter.py` fails before output on restored q06 and q05 with
   `Unknown: unbalanced ()` (nested unbraced `for`/`else if` parser failure).
   Even after parser repair it contained false results:
   - ignored `return;` (stock narrow branch double-counted jobs/epilogue),
   - mishandled `else if`, nested unbraced `for`, standalone `{...}` blocks
     (faulty-stage was silently skipped),
   - counted events in dead ternary arms (`Shared ? ... : p.jobs[...]`),
   - flagged normal multiple LDS writes in one staging epoch as WAW,
   - matched `peaks` declaration/write as reads,
   - hardcoded `length = min(chain, 2)` instead of rugged chain lengths and
     omitted Rows16/compact_bk64/ragged coverage,
   - demanded faulty-control hazards in unreachable configs and q05 jobs >
     stock for configs where q05 does no K-loop job lookup,
   - had no byte/barrier cross-check.
   All are corrected in `tests/q06_counter.py` + `tests/validate_q06.py`.
2. q06 does **not** reduce packed fetches vs q05: fetch per tile is identical
   q05/q06 in all 38 cases. The 1-of-2 fetch reduction vs stock already belongs
   to q05. `PLAN.md` §4's phrase about removing a packed fetch per tile is not
   a q06-vs-q05 effect.
3. q05's `p.jobs` K-loop regression is limited to routed-first
   (`First && !Shared`), e.g. 48 vs 9 jobs/tile padded rows32 and 88 vs 9
   compact_bk64 rows16; q06 restores stock count in all 38 cases. Shared and
   Second routed configs show no q05 job regression. The prior "compact path"
   claim is true only for the First-routed compact path.
4. Phased Rows64 routed-first has zero q06 staging/byte change (same as q05),
   confirming the counterargument; it only keeps the job-lookup hoist.
5. Omitted-stage-guard negative control is detected by stage-count regression
   (stage 40 -> 80 on r32 First routed padded L2, equal q05, 2x q06), not by a
   hazard; treating hazard presence as the detector was wrong.

## Negative controls (both required controls plus one extra barrier)
- Missing K-step retire barrier (`if (z) sync_lds()` removed): detected as WAR
  in **36/36** applicable non-phased cases (2 phased cases unreachable and
  identical to q06). Example r32 First Routed padded L2: barriers 81 -> 61.5,
  390 WAR hazards (`stage`/`weights`, `stage_a`/`a`).
- Missing chain-entry retire barrier (`if (C) sync_lds()` removed): detected
  as WAR on `a` in **9/9** applicable non-phased length-2 chain cases
  (example r32 First Routed padded L2: barriers 81 -> 61, 320 hazards); other
  29 cases unreachable and identical.
- Omitted staging guard (`if constexpr (C == 0)` -> `{`): detected as stage
  regression in **9/9** applicable cases (example stage 40 -> 80, barrier
  -> 100.5); hazards remain 0; other 29 cases identical.
- stock/q05/q06 hazard count is 0 in every one of the 38 cases.

## Correctness / exactness / overhead
- No arithmetic, format, scale, weight, K order, K32 rounding, or accumulation
  order change. `src[C]` hoists only read-only metadata lookups; 32-bit bound
  verified (`< 7*65535 + 64 < 2^32`). Host metadata confirms every chain shares
  one expert; source check confirms `stage_plane`/`fetch_plane`/`fetch_panel`
  bodies contain no `chain`, `src`, `length`, or `C`, and `w` uses `chain[0].id`.
- `grouped_schedule` is unchanged between q05 and q06 (stripped equality).
- Cost: `unsigned src[Chain]` adds up to 2 live 32-bit values (estimated ~2
  VGPRs; not ISA-measured); barriers unchanged q05; no extra fetch/activation
  work; phased/Chain1 paths byte-identical to q05. `Chain` template and the
  `if constexpr (C == 0)` guard remain the fallback.

## Reproduction commands (from `work/d128`; inputs at PIN/Q06)
```
PIN=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/q05
Q06=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1/q06
ulimit -c 0 -f 16384; export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD/tmp
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4 taskset -c 4 \
  clang++ -std=c++20 -O0 -I $PIN/candidate/hip -I $PIN/candidate/include \
  tests/grouped_meta.cpp -o bin/grouped_meta
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4 taskset -c 4 \
  ./bin/grouped_meta > meta.jsonl
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4 taskset -c 4 \
  python3 tests/validate_q06.py --pin $PIN --q06 $PWD/src/hip/linear.hip \
  --meta $PWD/meta.jsonl --scratch $PWD/scratch --json $PWD/results.json
```
Restore check: applying `q06_minimal.patch` (`patch -p1`) to a fresh copy of
`$PIN/candidate/hip/linear.hip` produced sha256 `ba56cb...575f5c7c`, identical
to `src/hip/linear.hip`.

## Checksums (sha256; full manifest in `checksums.sha256`)
| artifact | sha256 |
|---|---|
| `q06_minimal.patch` | `070c86ccb71c70ffec07b548d635f0345fc6ccda844bb8d5e035a198d9ab5cf5` |
| `src/hip/linear.hip` | `ba56cb5e5fbb271b96a9f1fdb6e14e422509e0d40531bbd03ffa5a64575f5c7c` |
| `tests/q06_counter.py` | `26ee90cdd3aa5cb1fa4554c3a8e8a1126779b9910ba010e3ba8656e51f68a111` |
| `tests/q06_counter_prior.py` | `72c1cb3378185f983adae181b6642dbe775575b69c23b80e28b8b390a1bd4062` |
| `tests/validate_q06.py` | `0f25b8f8a59370f212b18de7b1fb685d4478c0ff066ca1185792726f62b03f04` |
| `tests/grouped_meta.cpp` | `cf33b46325ff863eb6624201fad7f12951ea08c6b9eca0e4e3f83ace0551ec34` |
| `meta.jsonl` | `2f28dbe3739f41f9891e6733eacc5d04b0443688dfea8f1c85ad11deb6b0fa5e` |
| `results.json` | `aa173fbb180d00e41ff20e3ee67fabcc265e7b9dd8245eddf68ee931d1188eb2` |
| `validate.log` | `8108611a9d1c6b6951c496a02596366d46f72cfe8adb1faa4301a5d27f66804f` |
| `counter_fix.diff` | `da45a4caba7640467baf822e1f589d0810c7142fb08cdb3e96fc8d267587ddb5` |
| `bin/grouped_meta` | `bb16d3132860affd553d5310c49781908faa87000b7c7c5350191f9e318baac6` |

Input manifest verification: `cycle/pinned/q05/manifest.sha256` passed
`sha256sum -c`; q06 immutable manifest hashes matched (`PLAN.md` `9e417b...`,
`q06.patch` `f9ca30...`, `q06_counter.py` `72c1cb...`). Inputs were not edited.

## Limitations and next consumer
No HIP compilation, kernel launch, timing, occupancy/register measurement, or
hardware A/B was performed; simulator counts are control-flow static work, not
speed. Metadata scenarios are synthetic valid ragged CSR spans, not a real
routing trace. Hazard model checks WAR/RAW on `a`, `weights`, `peaks` with
coarse regions; WAW is intentionally ignored because partitioned staging
writes share one region. Next named consumer: coordinator paired independent
review; only after that cross-compile on the dev machine and run the isolated
hardware A/B protocol in `PLAN.md` with phased Rows64 routed-first reported
separately. No approval requested or given.
