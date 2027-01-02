# C02 REPORT — Engram prefill storage schedule

Lane: work/c02, CPU core 8, no device, no network, synthetic storage events.
Evidence level: **L1 math + L2 simulation** only. No hardware claim is made.

## 1. Result in one paragraph

The v8 Engram storage path is **not** the current prefill bottleneck at the measured
v6 step time, but it becomes one below a computable storage service rate, and the
defect that makes it one is structural, not parametric: the worker cannot start the
next step's blocks because the next step's IDs are only produced after the current
step's gather has fully drained (`forward.cpp:334-341` + `forward.cpp:2922-2948`).
A cross-step read-ahead that lets the worker issue step *s+1*'s blocks during step
*s*'s idle storage time removes 97-99% of the modelled stall at every swept point,
costs about 5.3 MB of extra plan memory and **zero** extra landing memory (the
2-job x 2-layer landing buffer already exists), and delivers a byte-identical payload
stream. Coalescing block misses does **not** work here: only 0.66% of cold blocks have
an adjacent requested neighbour, and a 64 MiB zone scheme would read 156x more bytes
than the per-block scheme. The single most important caveat is that the storage
service rate is a *parameter* in this study, not a measurement; on real hardware the
first thing to measure is the achieved 4 KiB QD64 rate.

## 2. What was traced (read-only reference-v8)

| Stage | Location | Fact used |
|---|---|---|
| step size | `kernels/include/halomesh_engine.h:20`, `runtime_internal.hpp:107` | kMaxRows = 8192, so 409,600 tokens = 50 steps |
| ID generation | `runtime/src/forward.cpp:2920-2948` | 24 hashes/row, 8 rank-local rows/layer, 65,536 IDs per layer-step, on the critical path |
| hash | `runtime/src/math.cpp:170-189` | rolling XOR hash, `row = offset[col] + rolling % prime[col]` |
| layout | `transport/src/engram_io.cpp:1086-1190` | owner = (head + ngram + 2) % 3; rank 0 owns cols 1 4 7 8 11 14 18 21 |
| job ring | `runtime/src/forward.cpp:334-341` | `next()` blocks until the previous gather drained |
| worker | `runtime/src/forward.cpp:287-330` | layer 0 gather completes, then layer 1 gather |
| gather | `transport/src/engram_io.cpp:1637-2034` | tier0/tier1 lookup for all requests, sort, block group, earliest-chunk order, QD reads, prefix publication, tier1 insert after the gather |
| tier0 pin | `runtime/src/engine.cpp:997-1021` | Layer 1 only, one contiguous family, preference 3-gram > 4-gram > 2-gram |
| consumer | `runtime/src/forward.cpp:368-475` | `prefetch.wait(layer, base+r0+cnt)` per 256-row chunk |

Engram layers are transformer layers 1 and 14 of 40 (`runtime_internal.hpp:40,352`).
The distributed embed-allgather (`forward.cpp:400-449`,
`collectives.cpp` via `allgather_engram_embed`) consumes the gathered rows per
256-row chunk, so it inherits the storage schedule and was not modified.

## 3. Prototype

`work/c02/c02_engram_sched.cpp` (single file, C++17, no dependencies).
It contains an exact transcription of the v8 ID path, the S3-FIFO cache, the
progressive gather's ordering rules and publication rule, and four schedules:

- **baseline** — v8 as written.
- **merged** — one deadline-ordered stream over both layers instead of two passes.
- **readahead** — the worker issues step s+1's blocks during step s's idle time.
- **coalesced** — adjacent block misses merged into one multi-block read.

Storage is a synthetic event model: a read occupies one of QD slots for
`lat + bytes/(BW/QD)` with lat 80 us and QD 64. GPU time is a parameter:
`T_step`, Engram layer 1 at `T_step/40`, layer 14 at `14*T_step/40`, per-chunk
Engram cost `tau` (1.6 ms unless stated).

### Correctness of the transcription

`golden` mode reproduces `transport/tests/engram_golden_vectors.h` for all 8 raw
tokens, positions 0 and 1, both layers, all 24 columns, and the pinned token-map
SHA-256 `c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481`
(recomputed in-process). `golden_failures 0`.

## 4. Core results

### 4.1 Contact count and redundancy (409,600 tokens, cold, rank 0)

| profile | distinct 2/3/4-grams | cold blocks | bytes | tier0 hits | tier1 hits |
|---|---|---|---|---|---|
| high (repetitive) | 1,938 / 6,796 / 9,305 | 69,228 | 0.26 GiB | 1,228,800 | 5,151,712 |
| low (near-unique) | 251,615 / 377,555 / 406,736 | 4,455,477 | 17.00 GiB | 1,228,800 | 833,132 |

The 1,228,800 tier0 hits are exactly 50 steps x 8192 rows x 3 columns: the pinned
3-gram family of Layer 1 for rank 0. Layer 14 has no tier0 pin.

### 4.2 Stall over 409,600 tokens, low-redundancy profile, cold

Nominal GPU time is 283.82 s / 141.91 s / 94.61 s for T_step = 5.6764 / 2.8382 /
1.8921 s. Stall is GPU idle caused by `prefetch.wait`, from `c02_results.log`.

| T_step | BW | baseline | readahead | merged | coalesced |
|---|---|---|---|---|---|
| 5.6764 s | 0.25 GB/s | 19.554 s | **0.468 s** | 19.301 s | 22.000 s |
| 5.6764 s | 0.50 | 6.152 | **0.165** | 5.886 | 8.594 |
| 5.6764 s | 1.00 | 0.013 | 0.013 | 0.007 | 1.892 |
| 5.6764 s | 2.00 | 0.000 | 0.000 | 0.000 | 0.000 |
| 2.8382 s | 0.25 | 27.349 | **0.707** | 26.449 | 29.768 |
| 2.8382 s | 0.50 | 9.691 | **0.236** | 9.434 | 12.137 |
| 2.8382 s | 1.00 | 2.993 | **0.084** | 2.727 | 5.446 |
| 2.8382 s | 2.00 | 0.009 | 0.008 | 0.002 | 2.115 |
| 1.8921 s | 0.25 | 43.936 | **1.039** | 43.005 | 46.350 |
| 1.8921 s | 0.50 | 10.911 | **0.259** | 10.617 | 13.346 |
| 1.8921 s | 1.00 | 4.203 | **0.109** | 3.909 | 6.631 |
| 1.8921 s | 2.00 | 0.814 | **0.032** | 0.556 | 3.279 |

High-redundancy profile: stall 0.000 s at every swept point. The storage path is
irrelevant for repetitive workloads at these rates.

Per-chunk Engram cost sensitivity at T_step 1.8921 s, 1.00 GB/s, cold:

| tau | baseline | readahead |
|---|---|---|
| 0.5 ms | 5.862 s | 0.141 s |
| 1.6 ms | 4.203 s | 0.109 s |
| 3.0 ms | 2.013 s | 0.065 s |

### 4.3 Break-even at 409,600 tokens

- The baseline stops stalling above roughly **1.0 GB/s** at the measured v6 step
  time, and above roughly **2.2 GB/s** at the 3x-prefill step time. Below those
  rates the storage schedule is on the critical path.
- Read-ahead pays for itself the moment baseline stall is non-zero: it removes
  97.6% of the stall at 0.25 GB/s / measured step time and 97.6% at 0.25 GB/s /
  3x step time, with no extra landing memory.
- The residual read-ahead stall (0.03-1.04 s over 50 steps) is the cold first step,
  which must read its own blocks.
- **Cost side:** about 5.3 MB extra plan memory (one extra step of block lists,
  chunk lists, request scratch and per-row digests, sized from the measured counts
  and struct sizes) plus 1.0 MiB of next-step IDs. The landing buffer needs nothing:
  `kEngramLandingBytes` is already 2 jobs x 2 layers x 17,825,792 B = 71,303,168 B
  (`runtime_internal.hpp:241-242`).

### 4.4 Warm, reported separately

Warm = same 409,600-token stream replayed with tier1 retained from the cold pass
(simulated cap 1,000,000 rows/layer; the deployment policy allows up to 10,000,000).

| T_step | profile | warm contacts | baseline stall | readahead stall |
|---|---|---|---|---|
| 5.6764 s | high | 0 | 0.000 | 0.000 |
| 5.6764 s | low | 4,209,846 | 0.000 | 0.000 |
| 2.8382 s | high | 0 | 0.000 | 0.000 |
| 2.8382 s | low | 4,209,846 | 2.373 | **0.047** |
| 1.8921 s | high | 0 | 0.000 | 0.000 |
| 1.8921 s | low | 4,209,846 | 3.551 | **0.071** |

The low-redundancy warm pass still makes 4.2 M contacts because its working set
(4.46 M inserts) far exceeds the 1 M-row simulated cap; a 12-step run still makes
1,043,878 warm contacts, so even 98,304 tokens do not fit that cap. That is a
**capacity** result, not a schedule result, and the policy formula would allow
10 M rows/layer, which this simulation did not run (256 MiB scratch cap).
Warm output is byte-identical to cold (`warm stream_hash_equal_cold 1`).

### 4.5 Invariants proved (all checked in-process, all passing)

| Property | Check | Result |
|---|---|---|
| identical native bytes | 64-bit digest of every delivered row at every output index, all 4 schedules | equal |
| identical contact set | hash of the issued block list per layer-step, all 4 schedules | equal |
| expanded order | read-ahead vs baseline, 50 steps, 0.5 GB/s | 0 later steps fail to start earlier; 0-2 of 100 (step, layer) pairs finish later, worst 3.127 ms |
| first-layer priority | layer-0 first submit < layer-1 first submit, every step, both schedules | 0 violations |
| collision handling | one block serves many chunks | 29,198 of 4,455,477 blocks serve >1 chunk; max 29 chunks per block; each read once |
| publication | published prefix is a prefix max, never before a chunk's blocks complete | 0 violations |
| late completion | 10 ms latency, every read after its deadline | 32/32 chunks late, bytes unchanged |
| dropped completion | one read fails | published prefix stops at the first affected chunk, error surfaced, partial digest differs from full |
| isolation | two sequences in one step | prefix reproduces its own IDs (0 mismatches); the appended sequence is history-sensitive in exactly 30 of 65,536 IDs, matching the analytic count 2*(8+5+2) for rank 0 |
| job ring | landing spans | job0 [0,35651584) job1 [35651584,71303168), disjoint |

Honest nuance on expanded order: it is not a strict per-step domination. Moving the
next-step ID cost onto the storage clock gives 0 later pairs; removing it gives 1-2
pairs finishing up to 3.127 ms later, a slot-tie artifact, while total stall is
unchanged or lower. The design should compute next-step IDs on the main thread
during its existing wait, not on the storage thread.

### 4.6 Coalesced misses: measured negative

- Adjacent-block merging turns 4,455,477 block reads into 4,425,855 ops: **0.66%
  fewer ops**, and it is slower in this model because one 16 KiB read occupies one
  slot where four 4 KiB reads occupied four.
- The reason is structural: row IDs are uniform over ~16 M rows per column, so two
  requested rows almost never share a 4096-byte block or land in adjacent blocks.
- A 64 MiB zone scheme (the shape used by project-maya's `submit_zones`) touches
  424 zones per layer-step out of ~521 in the whole rank-local table and would read
  2,650 GiB against 17.00 GiB: **155.9x more bytes** for the same 409,600 tokens.

## 5. Public-source reading (local read-only snapshots; no network)

URLs could not be verified offline; snapshots carry their own revisions.

| Source | Revision | Lines read | Mechanism | Relevance | Limitation |
|---|---|---|---|---|---|
| project-maya `src/ds4/ds4_engram_io.hpp` | ccad28156d673d34e767ceaacef4e43f4d0fe7c8 | 1-8, 141-143, 152-244, 265-303, 393-395, 476-538 | "rows depend only on the token ids, so they are asked for as soon as the window's tokens are known"; FIFO, first Engram layer's rows first; `submit(b, low=true)` = read-ahead of the next prompt part that "waits behind every other one"; `submit_zones` coalesces into 512 B-aligned zones up to 64 MiB; `pin_range` = mmap + parallel pread warm-up + mlock; `require_ram()` forbids disk fallback | Independent public implementation of the same idea as read-ahead, and of the no-silent-fallback rule | Different model (100 B rows, 40 rows/page); zone scheme is gated off for batches under 4096 reads and in RAM mode |
| project-maya `tests/ds4_engram_ram.cpp` | same | 1-50 | recreates the file after pinning and asserts the read still fails: "missing RAM range silently fell back" | Direct precedent for failing loudly instead of falling back | CPU-only test, no timing |
| Strata `tools/squant/pack_engram_vision.py` | 464a7bde8c67caf98a65a971fa8bc9856720941c | 1-70 | 100 B rows, 40 rows per 4 KiB page, per-row f32 scale + F8_E4M3 | Confirms the page/row geometry is model-specific, so contact counts do not transfer | Different quantisation, not comparable byte-for-byte |
| Strata `tools/test_prefetch_gate.py` | same | 1-157 | prefetch admission controller: 0.55/0.65 hysteresis watermarks, minimum usefulness 0.10, benefit closure with a retry after 256 windows, low-volume exemption, reason retention across capacity dips | The gate read-ahead needs: it must be switched off when it stops being useful, or it steals bandwidth from needed reads | Extracts one method into a scaffold; tests controller transitions, not throughput |
| FreeToken `scripts/make_token_map.py`, `benchmarks/bench_offload_cache_copy.py` | 36ef113b9733b5b7464d7fdcf4b01a43e7b22fd6 | file headers only | token-map construction and offload-cache copy benchmark | Adjacent to the token-map input used here; no mechanism adopted | Not read in depth; no Engram row reader found |

Concrete experiment these sources imply, for a future authorised hardware run:
measure the achieved 4 KiB QD64 rate on the Engram drive, then compare baseline vs
read-ahead with a usefulness gate (bytes prefetched that were consumed / bytes
prefetched) that closes read-ahead below a 0.10 usefulness floor.

## 6. Commands, artifacts, checksums

```
taskset -c 8 g++ -O2 -std=c++17 -o c02_engram_sched c02_engram_sched.cpp
taskset -c 8 ./c02_engram_sched golden
taskset -c 8 ./c02_engram_sched fault
taskset -c 8 ./c02_engram_sched isolation
taskset -c 8 ./c02_engram_sched order --steps 50 --bw 0.5
taskset -c 8 ./c02_engram_sched all --steps 50 --bw 1.0 --step-ns 5676400000
./run.sh          # regenerates c02_results.log end to end
```

Artifacts, all relative to `work/c02/`: `PLAN.md`, `c02_engram_sched.cpp`,
`c02_engram_sched`, `run.sh`, `c02_results.log`, `REPORT.md`.
Peak RSS 161,560 KB, one job, core 8, 9.5 s for a 50-step four-schedule run.

| artifact | sha256 |
|---|---|
| `c02_engram_sched.cpp` | 06700f4b8c76316dfdff813bf1fb397081d83ee491c7b90c23f830621e7c8430 |
| `c02_engram_sched` | 2a3abddf555f05346f29eca6b50047fa8533e442391d639d5caa17c0673ea483 |
| `run.sh` | 6349049cbc8bdfa918ff729f12834038192f10c5c5e1a322505efcdda79bd97e |
| `c02_results.log` | 4444bcc7fac3a9772eb42c8b1a1f26d59603e17807ea69168e8bc40c338f94a5 |
| `PLAN.md` | 2fdde30aec720702e4c20274c58ba08d5dac089bb0534c6a6ccdafd526026a20 |

## 7. Limitations

1. Storage service rate, latency and QD are **parameters**, never measured. Every
   stall number is conditional on them.
2. GPU time is a parameter. `tau` was swept at 0.5, 1.6 and 3.0 ms.
3. The tier1 cache was simulated at 1,000,000 rows/layer, below the policy maximum
   of 10,000,000, because of the 256 MiB scratch cap. Warm numbers for the
   low-redundancy profile are therefore capacity-limited.
4. Both token streams are synthetic. They bracket the space (4-gram redundancy 2.3%
   and 99.3% of positions) but no real corpus was used, by design.
5. Only rank 0 was simulated. Ranks 1 and 2 own different column mixes.
6. Host CPU costs inside the simulated timeline (ID, setup, tier1 insert) are
   measured live, so repeated runs differ by a few milliseconds; the stall table is
   the shipped log, not a best-of.
7. No engine code was changed and nothing was deployed. The read-ahead needs the
   next step's IDs before the main thread reaches `prefetch.next()`, which is a
   control-plane change in `forward.cpp`, not only a transport change, and it is
   not prototyped against the real engine here.
