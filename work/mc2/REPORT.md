# REPORT.md — C2: four source-bound dist-index arms (original / skips / mapped / both)

Assignment C2, cycle compare-v1. Work dir `work/mc2`, core 6, lock
`/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6`. Inputs read-only:
`pinned/c13` (base, candidate, `candidate.patch`), V, W. Nothing committed, nothing
[Local workflow details omitted.]

**Nothing in this report is a speed measurement.** The "device" is `memcpy` on one CPU core
and the fabric is an emulated 3-rank exchange. Every number below is a count of bytes, calls,
rounds or syncs on real source text, plus exact-content parity against an independent oracle.
Elapsed time here is not evidence of anything.

## 1. Decision

The two changes in `candidate.patch` compose: the candidate's own function (`both`) runs and
is content-exact on all 22 scenarios, and its work removal is now exactly accounted. That is
the whole of what C2 can decide. It cannot decide whether the candidate is faster, and it
cannot decide a rollout.

Three findings change what the next comparison should measure:

1. **The skip is the wire win and it is a big one.** On dead chunks it publishes the half-rate
   stride, which is 2,052 instead of 10,244 bytes per row: wire bytes ÷4.992, peer upload
   bytes ÷5.0, and the allgather round count falls from `ceil(R/1023)` to `ceil(R/5109)`
   (6→2 rounds at 6000 rows). This is the change that removes work from the slowest resource in
   the path, the fabric.
2. **The skip removes nothing from D2H, and inside the candidate it adds a large D2H.** For
   6000 dead rows the candidate still moves 49,152,012 bytes of block ids from device to host
   to validate them locally, because blocks that never reach the wire cannot be checked by
   `validate_chunk_frames`. It also costs 5 extra stream syncs per rank at that size, which
   more than cancels the 4 round fences the skip removes (8 syncs/rank vs 7 for `mapped`).
3. **The mapped change's payoff is unmeasured and could be negative.** It replaces a host
   repack of the frame (10,489,864 bytes at 1024 rows) with a device scatter into
   `gather_buf`, which is `hipHostMallocCoherent | hipHostMallocMapped` memory, plus 4 bytes
   per row of host status stamping. Coherent and uncached types can bypass the GPU caches, so
   a device write into that buffer is not known to be cheaper than the cached host repack it
   replaces. It also inherits a fence-ordering exposure that the skip alone does not have.

Recommendation for the next comparison: measure (1) GPU write bandwidth into that buffer
versus the host repack, (2) the D2H cost of the dead-chunk block validation and whether it can
move onto the device, (3) round count and elapsed complete matched work on the real transport.
Keep `skips` alone as the fallback if (1) comes out negative, because `skips` is the change
whose removed work is on the wire and whose exposure is the smallest.

## 2. References

* **Original reference** — `original`: the pinned base `index_queries_dist`
  (`base/runtime/src/forward.cpp:710-858`), verbatim, sha256 `1f580f8cc06845c6…`.
* **Strongest qualified reference** — `both`: the pinned candidate `index_queries_dist`
  (`candidate/runtime/src/forward.cpp:710-916`), verbatim, sha256 `3bcfa2862dc9a7c5…`. This
  is the arm the candidate actually ships, so it is the one to compare against.
* **Attribution arms** — `skips` (base plus the candidate's real skip blocks,
  `577bce4d6b579386…`) and `mapped` (candidate minus the skip blocks,
  `14da0eb1c59832c1…`). They exist only to attribute the two changes separately; neither is a
  shippable shape.

## 3. Hypothesis versus rival

**Hypothesis.** The two changes are independent and compose: the skip removes block payload
from the wire for chunks no compact index source reads, the mapped change removes the host
repack of the frame, and neither changes any output.

**Rival.** They are not independent. The mapped change makes the *device* the writer of a
buffer the collective and the host both read, so it changes the fence contract; and the skip
moves block validation from the wire to a host staging copy, so it trades wire bytes for D2H
bytes and syncs rather than removing work.

**Verdict.** The rival is right on both counts, and the hypothesis survives only in the weak
form "they compose without breaking correctness". Evidence: `inj-lost-fence` corrupts
`original`, `mapped` and `both` but leaves `skips` clean; and at 6000 dead rows `both`
pays 49 MB of D2H plus 5 extra syncs per rank that `mapped` does not.

## 4. What was built

`splice.py` extracts 59 blocks from the pinned tree by anchor with brace matching and writes
`arms/provenance.txt` (source file, line range, sha256) plus a diff of every arm against both
the base and the candidate function. It fails loudly on a missing or ambiguous anchor, so the
arms cannot silently drift into retyped code. `arm_shim.inc` includes the real
`dist_index.hpp` per arm namespace and supplies the HIP surface, the engine members and the
collective; the device compute and the 3-rank fabric are stand-ins, marked `HARNESS`.

The harness runs three ranks as threads against a shared emulated fabric with a barrier, a
stream model with hazard detection, a payload oracle that recomputes every expected token and
block id independently, and fault injection. Parity compares only externally visible
quantities (taken, status, rounds, wire posted/received, oracle counters, hazards) and never
the copy accounting, because the copy accounting is exactly what the arms change.

Two byte instruments are reported per row and cross-checked. `host_frame` is exact: the arm
reaches the frame from the host only through the real `dist_idx::pack_frame` and
`dist_idx::stamp_frame_status`, and both are wrapped without touching the arm text or the
pinned header. `frame_shadow` mirrors every device and fabric write into the frame, so it can
only ever be a host write; the `instr` column fails the row if it ever exceeds `host_frame`.
It is 0 on all 88 rows.

## 5. Test and reproducible command

```bash
cd work/mc2
./build.sh
./run.sh --selftest --preflight --late-dead-property
./run.sh > results/suite.txt 2> results/suite.err
```

Result on this machine (GCC 16.2.1, Linux 7.3.8): `selftest ok`; preflight 16/16 mode
mismatches with 0 acceptances in either direction and 0 self-consistency violations;
`late_dead` property 162,738 checks, 0 violations, 17,362 dead and 11,166 live rows, all 6
configurations active; suite **88 rows, 0 failures**. `controls.md` lists what every scenario
must do, so a blind reviewer can re-run the negative controls without reading this report.

## 6. Results — exact accounting

Layer 20, candidate blocks, 3 ranks, summed over ranks. `host_frame` is the exact count of
bytes the arm's own code writes into the frame.

### 1024 dead rows (`cand-dead-1024`)

| arm | rounds | wire posted | wire received | D2H | H2D | D2D into mapped | host frame | calls D2H/H2D/D2D | syncs | declared-kind mismatches |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 2 | 10,489,864 | 20,979,728 | 10,485,772 | 20,971,520 | 0 | 10,489,864 | 11/16/0 | 13 | 0 |
| skips | 1 | 2,101,248 | 4,202,496 | 10,485,772 | 4,194,304 | 0 | 2,101,248 | 9/6/0 | 12 | 0 |
| mapped | 2 | 10,489,864 | 20,979,728 | 12 | 20,971,520 | 10,485,760 | 4,104 | 3/16/8 | 9 | 8 |
| both | 1 | 2,101,248 | 4,202,496 | 8,388,620 | 4,194,304 | 2,097,152 | 4,096 | 6/6/3 | 9 | 3 |

### 6000 dead rows (`cand-dead-6000`)

| arm | rounds | wire posted | wire received | D2H | H2D | D2D into mapped | host frame | calls D2H/H2D/D2D | syncs | declared-kind mismatches |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 6 | 61,464,000 | 122,928,000 | 61,440,012 | 122,880,000 | 0 | 61,464,000 | 39/72/0 | 39 | 0 |
| skips | 2 | 12,312,000 | 24,624,000 | 61,440,012 | 24,576,000 | 0 | 12,312,000 | 24/12/0 | 30 | 0 |
| mapped | 6 | 61,464,000 | 122,928,000 | 12 | 122,880,000 | 61,440,000 | 24,000 | 3/72/36 | 21 | 36 |
| both | 2 | 12,312,000 | 24,624,000 | 49,152,012 | 24,576,000 | 12,288,000 | 24,000 | 18/12/6 | 24 | 6 |

Every figure closes against the source constants (L1 arithmetic, checkable from
`arms/provenance.txt`): `kIndexTopK` = 512 token words, `kCandidateBlocks` = 2048 block
words, one status word, so the full stride is 2,561 words = 10,244 B and the half stride is
513 words = 2,052 B, ratio 4.9922. `per_rank_cap(true)` = 341 rows/rank (1,023 rows/round) and
`per_rank_cap(false)` = 1,703 (5,109 rows/round). Wire bytes are rows × stride:
1024 × 10,244 + 8 = 10,489,864 and 1024 × 2,052 = 2,101,248; 6000 × 10,244 = 61,464,000 and
6000 × 2,052 = 12,312,000. `host_frame` equals `wire posted` exactly for `original` and
`skips`, which is what it must be for an arm that packs its own slice on the host and posts
it — an independent confirmation of the counter. `both`'s D2H at 6000 rows is
6000 × 2048 × 4 = 49,152,000 (+12), i.e. exactly the block payload staged for the local
dead-chunk check, and its D2D-into-mapped is 6000 × 512 × 4 = 12,288,000, i.e. exactly the
token payload scattered into the frame.

The mapping is the same on live rows and with yoco off: `cand-live-1024`,
`cand-yoco-off-1024`, `batch-never-skips-1024`, `half-rate-1024`, `base-offset-1024` and
the three ragged shapes are externally identical across all four arms.

## 7. Negative results and hidden costs

1. **The skip does not reduce D2H.** `original` and `skips` both move 10,485,772 bytes at
   1024 rows and 61,440,012 at 6000. The saving is wire bytes, peer upload bytes and rounds.
2. **Inside the candidate, the skip adds a large D2H.** `both` stages 49,152,012 bytes of
   block ids at 6000 dead rows to validate them locally. The block payload is 4× the token
   payload it scatters into the frame.
3. **The skip's local validation costs syncs.** At 6000 dead rows `both` runs 8 stream syncs
   per rank (1 initial + 2 round fences + 5 validation slices of `kBlockStageRows` = 426 rows)
   against `mapped`'s 7. The 4 fences the skip removes are more than cancelled.
4. **The mapped change is fence-sensitive; the skip is not.** With two stream syncs dropped,
   `original`, `mapped` and `both` all return wrong content or fail, and the read-before-write
   detector fires for the mapped arms (rbw 6 for `mapped`, 3 for `both`). `skips` is clean.
   The mapped change makes the device the writer of a buffer the host stamps and the collective
   reads, so the publication fence is now load-bearing in a way it was not before.
5. **The mapped change declares the wrong copy kind.** Its scatter into `gather_buf` is
   `hipMemcpyDeviceToDevice` with a host-mapped destination: 8 such calls for `mapped` at 1024
   rows (36 at 6000) and 3 for `both` (6 at 6000), because the dead chunks scatter tokens only.
   Content is exact here, but the declaration is a review item — a copy engine may take a
   different path for a host destination, and profilers will mis-attribute it.
6. **The mapped change still writes to the frame from the host.** 4 bytes per row of status
   words (4,104 B at 1024 rows, 24,000 B at 6000). A value-difference measure reports 0 here
   and is wrong; that is why the exact counter exists.
7. **Mixed base and candidate ranks cannot start at all.** The candidate's
   `fabric_preflight::mode` ORs `kCapabilityDeadBlockElision` unconditionally, so all 16
   topology-flag combinations differ from the base mode word, and both directions refuse:
   the candidate's `peers_match` rejects a base record and the base's own comparison block
   returns `HM_ENGINE_E_PROTOCOL` (9) on a candidate record. A rollout is all-or-nothing, and
   even a candidate rank with the skip disabled refuses a base peer.
8. **A rank that disagrees about the published stride is refused, not silently corrupted.**
   `inj-rank-disagree` fails only `skips` and `both`. The emulated fabric is not stricter
   than the pinned transport: the real allgather path checks each received length against the
   local expectation in `validate_chunk` (`transport/src/rdma_fabric.cpp:2102`) and again at
   completion (`:4921`), latching `HM_TRANSPORT_E_RDMA_TAG_MISMATCH` through `set_fatal`.
   Offsets are a pure function of the lengths in `build_chunk_plan`, so agreeing lengths imply
   agreeing offsets.
9. **The default is off, in both senses.** `off-default` (`dist_index=false`) is not taken with
   zero bytes and zero calls on all four arms, and `cand-yoco-off-1024` shows the skip never
   engages when the YocoPlan is inactive.
10. **The batch path never skips.** `batch-never-skips-1024` is identical across all four arms.
11. **A stale frame is never read.** With the gather buffer preloaded with a valid frame of
    other rows, the expected-skip rows keep their stale marker (stale_ok 2048, stale_bad 0) and
    no unwritten frame byte is consumed.
12. **My first byte instrument was wrong and is reported as such.** The original `host_frame`
    was a clamped value difference; it undercounted (it reported 0 for the mapped arms, which
    do write status words) and could clamp to 0 when the frame already held the same values.
    It was replaced by the exact wrapped-writer count, with the shadow kept as a cross-check.

## 8. Disproof

What would have falsified the hypothesis, and what the suite found:

* A content difference on any of the 22 scenarios — **not found**; the oracle is exact on all
  88 rows, including ragged final chunks (1025, 5, 1027 rows), a non-zero base offset, and
  stale-frame poison.
* A skip that engages when it must not (yoco off, live rows, batch path) — **not found**.
* A block violation that escapes the dead-chunk path — **not found**; `inj-bad-block` fails
  all four arms, and on the dead arms it is caught by the local check (blk_bad 1).
* A disagreement between ranks that passes silently — **not found**; it is refused.
* A fence loss that the skip path cannot survive — **found for the mapped arms**, which is the
  rival's point and the reason `both` is not simply "the skip plus a free win".

## 9. Conditions for total improvement

With the phase-fraction form `1/(1-f+f/s+h)`, conditional on fixed overlap:

* `f` — the fraction of step time in the exposed phase (layer-20 dist-index traffic on dead
  chunks) is **unmeasured**. It depends on prompt shape, on how often a step's rows are
  `late_dead`, and on whether the path is taken at all.
* `s` — the relative cost of that phase after the change is **unmeasured**. This study counts
  the work removed, not the time.
* `h` — the added cost is partially counted and not timed: 49 MB of D2H and 5 extra syncs per
  rank at 6000 dead rows, plus a device write into coherent mapped memory whose bandwidth is
  unknown.

So the formula cannot be evaluated here. The conditions for the combined change to be a total
improvement are: (a) `f` large enough that the removed wire bytes and rounds outweigh the added
D2H and syncs; (b) the device write into `hipHostMallocCoherent | hipHostMallocMapped` memory
is not slower than the cached host repack it replaces; (c) no shape regresses, including live
rows where the skip engages zero times and only the mapped change is active. For a speculative
baseline use `c/(b*r)` with `b` measured; do not assume `b=1`. No additive overlap and no
model-speed claim is made here.

## 10. Overhead

The harness's own overhead (three threads, an emulated fabric, an oracle) is not part of any
claim and is not subtracted from anything. The arms' added work is counted in the tables:
extra D2H bytes, extra syncs, extra copy calls. The 22-scenario suite runs in well under a
minute on one core; the 650 MiB RSS and 64 MiB scratch limits were not approached.

## 11. Evidence level

**L2 (simulation) plus L1 (arithmetic).** L1: the stride, cap and round-count identities, which
close exactly against the measured bytes. L2: the counts, the parity, the fault injection and
the property check, all on real source text with an emulated device and fabric. There is no L3
here: no host measurement, no elapsed matched work, no real HIP stream, no real RDMA link, no
native weights, no end-to-end token parity. Actual speed requires elapsed complete matched
work, successful tasks, exact target parity, native weights and the guard active — none of
which this study has.

## 12. Open items

* **Resolved, was open:** whether the pinned transport detects a cross-rank byte-length
  disagreement in the allgather path. It does, twice — per received WR in `validate_chunk`
  (`rdma_fabric.cpp:2102`) and on the completed slot (`:4921`), both latching a fatal
  `HM_TRANSPORT_E_RDMA_TAG_MISMATCH`. The emulated fabric's refusal in `inj-rank-disagree` is
  therefore the same class of behaviour, though the real one fails as a transport fatal rather
  than an engine status.
* **Open:** GPU write bandwidth into coherent+mapped host memory versus a cached host repack.
  This is the whole payoff of the mapped change and it is unmeasured.
* **Open:** whether the dead-chunk block validation can run on the device instead of staging
  49 MB to the host in 426-row slices.
* **Open:** the arm status codes in `results/suite.txt` come from a reduced harness enum
  (0 ok, 1 capacity, 2 protocol, 3 HIP, 4 RDMA). Only "ok versus not ok" is meaningful; the
  numeric codes are not the engine's.

## 13. Next named consumer

The coordinator's next comparison: a dev-machine L3 run on the same pinned revision with a
real HIP stream, the real `coherent_alloc` buffer and the real transport, measuring the three
[Local workflow details omitted.]
deployed.

## 14. Result

The candidate's two dist-index changes compose and are content-exact on 22 scenarios across
four source-bound arms; the skip removes 80% of the wire bytes and 4 of 6 allgather rounds on
dead chunks, and the mapped change removes the host repack of the frame, but the combined arm
adds a 49 MB D2H and 5 syncs per rank at 6000 dead rows, inherits a fence exposure the skip
alone does not have, and its memory-type payoff is unmeasured. No speed claim is made.

## Speed

Not measured, so no verdict. This study produced counts, not times; there is no gate run and
no percentage of any ceiling, because no bandwidth, matmul throughput or link measurement was
taken. Any speed number for these arms must come from the L3 run in §13.

## Correctness

Exact content parity against an independent payload oracle (every token id and block id of
every row, recomputed from the scenario, compared per rank) on 88 rows across 22 scenarios,
0 failures, on the same binary that produced the counts. Ragged final chunks, non-zero base
offset, stale-frame poison and nine injected faults are included. The `late_dead` premise is
checked separately: 162,738 checks, 0 violations.

## Regressions and trade-offs

None measured, because nothing was timed. The counted trade-offs are in §7: no D2H saving from
the skip, 49 MB of added D2H and 5 added syncs per rank at 6000 dead rows, a declared copy kind
that does not match its destination, 4 bytes per row of host frame writes that remain, and a
fence-ordering exposure inherited from the mapped change.

## Slowdown scan

Not applicable: no engine source was modified. The arms are read-only extracts of the pinned
tree in an isolated work directory, nothing was committed, and `candidate.patch` was never
applied to a checkout. The scan belongs to the change that applies the candidate to the engine.

## Next levers

1. Measure the coherent-mapped write against the cached host repack; if it loses, keep `skips`
   and delete the mapped path.
2. Move the dead-chunk block validation onto the device; it is 4× the token payload and it is
   the largest remaining D2H in the candidate.
3. Turn the round-count reduction into time on the real link (`ib_write_bw` / `ib_write_lat`),
   since the fabric is the slowest resource in this path.
