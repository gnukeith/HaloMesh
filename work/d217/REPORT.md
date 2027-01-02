# d217 REPORT — failure matrix for streaming Engram gather against the real caller

Assignment D217 (coordinator C lane), core 6, lock 6. Private development research only.
Inputs: `Q/mc13` patch/harness/orig, `V = review/reference-v8/kernels`
(`transport/src/engram_io.cpp`, `engram_reader.hpp`, `transport/include/halomesh_transport.h`,
`runtime/src/forward.cpp:221-370`, `runtime/src/cp_graph.cpp:96-115`), `Q/mc13/REPORT.md`.
No real I/O, network, HIP/Rust/Cargo, devices, target access, or commits. Only `work/d217`
was written. Evidence levels: L1 source/integer counters, L2 synthetic syscall model,
L3 host-CPU timing on the analogous dev CPU. Nothing here is L4+ or a hardware claim.

## 1. Decision

**The streaming patch is not failure-safe as-is on the reader-reuse path, and its late
`BAD_LAYOUT` behavior is observably different from the original.** Two smallest linked
counterexamples are reproduced by the harness:

1. **Reader/slot reuse after late `BAD_LAYOUT` + deadline during drain.**
   `min/badlayout_tiny_timeout_reuse` (2 tokens, 1-row chunks, qd=1, bad row in chunk 1,
   pending read held past the deadline, then a valid next call on the same reader):
   - original: first `HM_TRANSPORT_E_BAD_LAYOUT` (22), `subs=0`, `pending=0`,
     `reader_failed=0`; next call **OK (0)**, `ready=4`, `pub_seq=4`, `cb_rows=32`.
   - streaming patch: first `BAD_LAYOUT` (22), `subs=1`, `pending=1`, `slot_active=1`,
     `reader_failed=0`; next call **`HM_TRANSPORT_E_IO` (20)**, `ready=0`, `pub_n=0`,
     `scattered=15`, `reader_failed=1`.
   The larger `badlayout/timeout_drain/next_reuse` case (cold512, qd=64, bad row at index
   2048) shows the same root cause at 64 reads: first call leaves `pending=64`,
   `slot_active=64`, `reader_failed=0`; the next call returns `E_IO` with
   `reader_failed=1`, `cqback=63`, after publishing a chunk (`pub_seq=4`). Root cause:
   `patched/engram_io.cpp:1841` returns `E_BAD_LAYOUT` without setting `r->failed`; the
   drain loop breaks on the deadline at `:2128-2133` with `in_flight > 0` and preserves
   `E_BAD_LAYOUT`; `:2163` returns it; the next call reassigns `prog_slot_block` at `:1944`
   and reuses slots while stale CQEs/reads are still outstanding. Original validates all
   rows before any submission (`orig/engram_io.cpp:1672-1680`) and never has a
   post-submit `BAD_LAYOUT`.

2. **Top-up read adds a failure surface.** `min/topupfault_tiny` (2 tokens, 1-row chunks,
   both chunks map to the same block; fault on read sequence 1):
   - original: one read (seq 0); fault seq 1 is never reached; first call **OK (0)**,
     `ready=2`, `pub_seq=1,2`, `cb_rows=16`; next call OK.
   - streaming patch and up-front arm: two reads (chunk 0 read + chunk 1 top-up seq 1);
     fault triggers; first call **`E_IO` (20)** (`E_BAD_LAYOUT` (22) for bad-slot fault),
     `ready=1`, `pub_seq=1`, `cb_rows=8`, `reader_failed=1`; next call `E_FATAL` (26).
   `dup512` repeats the same difference at fault seq 35/36/69 (original 35 reads, streaming
   70). D216 owns top-up optimization; this study only records the failure-surface delta.

A third observable difference is **partial publication before late `BAD_LAYOUT`**:
`min/badlayout_fine_publish` (8 tokens, 1-row chunks, bad row at index 63):
- original: `BAD_LAYOUT`, `ready=0`, `pub_n=0`, `cb_rows=0`, `subs=0`.
- streaming patch: `BAD_LAYOUT`, **`ready=7`**, **`pub_seq=1,2,3,4,5,6,7`**,
  `cb_rows=56`, `subs=56`.
`forward.cpp:300-316` allows intermediate chunks `n < total` to be exposed to the caller
while the gather is still running; therefore this is caller-observable even though the
final status is non-OK. `forward.cpp:317-324` does not consume the payload after non-OK
and sets `ready=-1`, so the final step still fails closed.

**Up-front validation option** (`upfront/engram_io.cpp:1746-1755`) removes all late
`BAD_LAYOUT` differences (zero reads, zero callbacks, zero publication, clean next call)
at a measured first-submit cost of **+16.6 µs at 8192 rows (+13.5% of the streaming
candidate's first submit; 95% CI +13.6..+18.8 µs)** and **+3.1 µs at 512 rows (+4.0%;
95% CI +2.5..+3.9 µs)**. It does **not** remove the top-up failure surface.

## 2. What was tested

Harness: `d217_harness.cpp` includes the real `engram_io.cpp` per arm, replacing only
`syscall()` with a bounded in-memory fake `io_uring_enter`. Same strict compiler flags for
all arms (`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
-ffp-contract=off`), built as primary combined translation units by `make_combined.py`
(no warning suppression). Each arm gets the same fake device with controllable:
partial/EINTR/EIO submission, partial completion (`max_complete=1`), held completions and
deadline stall, read faults (short/error/bad trailing pad/bad slot pad), malformed CQE
user_data (out-of-range slot and duplicate inactive slot), callback abort/cancel-flag at
every publish position, and a follow-up call on the same reader.

Per call the harness records: status, final `ready_rows`, full callback sequence,
callback-time consumption check (`cb_bad`, `cb_rows`, first bad chunk), oracle check of
every scattered slot (`oracle`), submissions/completions/submit calls, submitted offset
hashes, device pending reads, SQ queued entries, CQ backlog, reader `failed`, active slot
count/map hash, vector sizes, wall/device/host time, and Tier-1 digest.

Existing tests/assertions are kept: the unchanged `mc13_harness.cpp` suite built with the
same strict flags reproduces mc13's `suite_base.txt` and `suite_cand.txt` byte-for-byte
(`mc13_compare.txt`: 51 cases, 0 defects). The d217 matrix has 157 call records per arm
(first + next phases). Negative control `mutant` (scatter uses `(row+1) % 15`) produces
98 call lines with `oracle>0`; `base`, `cand`, and `upfront` produce 0 `oracle>0` and 0
`cb_bad>0` lines. Semantic determinism: two runs of `base` and `cand` are identical
ignoring timing fields (`determinism.txt`).

## 3. Failure matrix results

All rows are from `matrix_base.txt`, `matrix_cand.txt`, `matrix_upfront.txt`; exact lines
are in `minimal_*.txt` for the smallest cases.

| Scenario | Original (`base`) | Streaming (`cand`) | Up-front (`upfront`) |
|---|---|---|---|
| late bad layout chunk 1 (`cold512`, 256-row chunks, pos 2048) | status 22, subs 0, scattered 0, ready 0, pub 0, cb 0 | status 22, **subs 64, comps 64, scattered 64**, ready 0, pub 0, cb 0, failed 0, pending 0, slots 0; next call OK | status 22, subs 0, scattered 0, ready 0, pub 0, cb 0; next call OK |
| late bad layout mid (`cold8192`, pos 32768) | subs 0, scattered 0 | subs 1024, scattered 1025 | subs 0, scattered 0 |
| late bad layout last (`cold8192`, pos 65535) | subs 0, scattered 0 | subs 1984, scattered 1992 | subs 0, scattered 0 |
| late bad layout fine chunks (`tiny8`, 1-row chunks, pos 63) | status 22, ready 0, pub 0, cb_rows 0 | status 22, **ready 7, pub_seq 1..7, cb_rows 56**, subs 56 | status 22, ready 0, pub 0, cb 0 |
| bad layout + deadline during drain (`tiny2`, qd 1) | first: 22, pending 0, failed 0; **next OK** | first: 22, pending 1, slots 1, failed 0; **next E_IO (20), failed 1** | first: 22, pending 0, failed 0; next OK |
| bad layout + deadline during drain (`cold512`, qd 64) | first: 22, pending 0; next OK | first: 22, pending 64, slots 64, failed 0; **next E_IO, cqback 63, failed 1, pub_seq 4** | first: 22, pending 0; next OK |
| top-up fault (`tiny_same`, 2 tokens, same block, fault seq 1) | OK, ready 2, pub 2, subs 1, fault 0 | E_IO, ready 1, pub 1, subs 2, fault 1, failed 1; next FATAL | same as cand |
| top-up fault (`dup512`, seq 35/36/69) | OK (fault never reached) | E_IO / E_BAD_LAYOUT, failed 1 | same as cand |
| read short/error/bad trailing pad/bad slot pad (`cold8192`, seq 0/35/500/1500) | status/short/IO/BAD_LAYOUT, failed 1 when fault triggers | same status, failed 1; reads issued before error differ by chunking | same as cand |
| malformed CQE slot (out-of-range and duplicate inactive, at 1/32/64) | E_IO (20), failed 1, pending 0, slots 0, no publish; next FATAL | identical | identical |
| malformed slot pad (first read) | E_BAD_LAYOUT (22), failed 1, no publish; next FATAL | identical | identical |
| interrupted submission (partial 7, EINTR, EIO; call 1/2) | E_IO (20), failed 1, pending 0, queued 57/64, slots 57/64; next FATAL | same first-call result; next FATAL (slot map cleared to 0) | same as cand |
| held timeout (cold512, deadline stall) | E_TIMEOUT (27), failed 1, pending 64, slots 64; next FATAL | same first-call result; next FATAL (slot map cleared to 0) | same as cand |
| callback abort at every position 0..7 (`cold512`, 64-row chunks, `max_complete=1`), return-only / return+flag / cancel-flag-only | all CANCELLED, correct published chunks (`cb_bad=0`), pending 0, queued 0, slots 0, failed 0; next OK | identical on every position and mode | identical |
| cancel before I/O; abort on all-cached path | CANCELLED, no reads, correct sequence; next OK | identical | identical |
| poisoned reader: cold chunk 0; all cached; chunk 0 cached + later cold | FATAL (26) / OK / FATAL, zero publish on FATAL | same statuses, zero publish, same callbacks; fewer cache lookups (reqs 512 vs 3584) and Tier-1 stats differ on FATAL | same as cand |
| callback reentrancy probe (callback calls gather on same reader) | outer FATAL 26, inner E_IO 20, outer_ready 1, failed 1 | identical | identical |

Summary: `base` vs `cand` differs in strict fields on 30 of 157 call records:
7 late-`BAD_LAYOUT` records (3 counterexample families above), 16 top-up-fault records,
and 7 failed-reader follow-up records where the streaming arm clears `prog_slot_block`
before returning `FATAL` (base leaves the old active slots; status remains FATAL, reader
already failed). `base` vs `upfront` differs on 23 records: the same 16 top-up-fault and
7 failed-reader follow-up records; all 7 late-`BAD_LAYOUT` strict differences are gone.

## 4. Caller consumption and bounded safety

- `forward.cpp:300-316` publish callback: exposes `n < total` via `ready` and notifies;
  withholds the last chunk until `gather` returns. `forward.cpp:317-324` checks
  `gather(...) == HM_TRANSPORT_OK`, `ready_rows == rows`, and cancel, then sets
  `ready = -1` on any failure. `EngramPrefetch::Job::wait` returns false on negative
  `ready`; `apply_engram` (`forward.cpp:407,457`) returns `HM_ENGINE_E_LOAD` before
  touching `payloads`. No caller path reads the landing buffer after non-OK. So the
  late-`BAD_LAYOUT` partial scatter (64 rows) and intermediate publication are not
  consumed after the final failure, but intermediate chunks can be consumed concurrently
  while the gather is still running, and direct API callers see `*ready_rows` advance
  (`ready=7` in fine-chunks case) before `E_BAD_LAYOUT`.
- Bounded safety for non-`BAD_LAYOUT` failures: read short/error/bad-pad/bad-slot-pad
  paths set `failed=1` and drain submitted reads; malformed CQE slot paths set
  `failed=1`; callback cancel/abort paths drain and leave the reader reusable; timeout
  and interrupted-submission paths set `failed=1` (pending/queued work may remain, but
  the reader refuses reuse with `FATAL`). The only unsafe reusable-reader path found is
  `BAD_LAYOUT` from `prepare_chunk` with in-flight reads plus a deadline break, because
  `failed` is not set.
- Reentrancy: neither arm guards a callback that re-enters `gather` on the same reader;
  both poison/corrupt state (`outer_status=26`, `inner_status=20`, `reader_failed=1`).
  The contract must state the reader and its callback are single-threaded and
  non-reentrant. No implementation-nested callback was observed (`cb_depth=1`,
  `cb_reentry=0` across all 157 calls).

## 5. Up-front validation option and measured cost

Patch delta (`upfront/engram_io.cpp:1746-1755`, relative to `patched/engram_io.cpp`):

```cpp
        if (r != nullptr) {
            for (uint32_t idx = 0; idx < total; ++idx) {
                if (local_rows[idx] >= r->row_limit()) {
                    return HM_TRANSPORT_E_BAD_LAYOUT;
                }
            }
        }
```

Placement is before any sink write, cache lookup, callback, or submit. It restores
original zero-read/zero-callback `BAD_LAYOUT` behavior and prevents the stale-slot
reuse counterexample because no reads are ever submitted for an invalid layout.

Measurement: 70 reps per arm per fixture (5 rounds x 7 reps x 2 orders
`base,cand,upfront` and `upfront,cand,base`), one job on core 6 under lock 6, every rep
printed in `measure_all_raw.txt`; cold first call included, not excluded.

| Rows | Original first submit (median) | Streaming first submit (median) | Up-front first submit (median) | Up-front − streaming median (bootstrap 95% CI) | Up-front vs original |
|---|---|---|---|---|---|
| 512 | 281,352 ns | 77,392 ns | 80,833 ns | **+3,056 ns** (+2,455 .. +3,942) | 3.48x earlier |
| 8192 | 6,632,503 ns | 123,193 ns | 139,303 ns | **+16,641 ns** (+13,616 .. +18,786) | 47.6x earlier |

Uncertainty: absolute dev-CPU numbers drift between batches (an earlier 70-rep batch
measured 158.8 µs candidate / 176.1 µs up-front at 8192 rows, paired delta +19.5 µs;
another batch 144.8 / 158.3 µs, +16.5 µs). The paired delta direction is consistent;
report ±~3 µs on the 8192 delta. Total host work: at 8192 rows paired wall delta
+165 µs (CI -130 .. +295 µs) and host delta +157 µs (CI -103 .. +274 µs), i.e. no
regression detected beyond noise; at 512 rows host delta +6.7 µs (CI +4.2 .. +12.3 µs).
Evidence level L3 for timing (analogous dev CPU), not a target speed claim.

## 6. Gaps and next named tests

- No real io_uring/NVMe or target hardware; the fake boundary models SQE/CQE behavior,
  not kernel timeouts or cancellation. Real-device verification is future work after C's
  decision.
- The counterexample requires the deadline to expire while draining after a late
  `BAD_LAYOUT`. With `forward.cpp`'s `timeout_ns=0` (5 s default) this needs a stalled
  read path for 5 s; with an explicit shorter timeout it is easier. The API exposes
  `timeout_ns`, and the synthetic test uses 1 ms with a 3 ms held-wait stall.
- `cache_lookup` non-OK (`FATAL` from a corrupted cache) in `prepare_chunk` has the same
  "error without `failed`" shape; not triggered here because it requires cache
  corruption. Up-front validation does not cover it.
- D216 owns the top-up read scheme. If D216 changes top-up, re-run `./run_d217.sh` against
  the new source; the tiny `topupfault_tiny` and `dup512` cases will detect any remaining
  extra-read failure surface.
- Named next decision for coordinator C: accept `upfront/engram_io.cpp`'s bounds pass
  (+16.6 µs first-submit at 8192 rows, +3.1 µs at 512) or, if not, require the streaming
  `BAD_LAYOUT` drain/failed semantics to be fixed (drain all in-flight reads before
  returning, or set `r->failed=true` on any post-submit prepare error) and re-run this
  matrix. Do not merge the streaming patch with the current late-`BAD_LAYOUT` reader-reuse
  behavior.

## 7. Reproducing

```bash
cd <worktree>/work/d217
./run_d217.sh          # build all arms, mc13 regression suite, matrix, minimal, reentry, 70-rep measurement
```

Direct smallest counterexample (prebuilt strict binaries in `build/`):

```bash
cd <worktree>/work/d217
ulimit -c 0; ulimit -f 16384; export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
for a in base cand upfront; do
  flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6 \
    taskset -c 6 ./build/h_$a minimal > /tmp/min_$a.txt
  cat /tmp/min_$a.txt
done
```

Key artifacts (SHA-256 in `artifacts.sha256`, input hashes in `inputs.sha256`):
`PLAN.md`, `REPORT.md`, `d217_harness.cpp`, `make_combined.py`, `make_arms.py`,
`build_d217.sh`, `run_d217.sh`, `compare_d217.py`, `aggregate_all_d217.py`,
`orig/`, `patched/`, `upfront/`, `mutant/`, `matrix_{base,cand,upfront,mutant}.txt`,
`minimal_{base,cand,upfront}.txt`, `mc13_suite_{base,cand}.txt`, `mc13_compare.txt`,
`diff_base_{cand,upfront}.txt`, `reentry_{base,cand,upfront}.txt`,
`measure_all_raw.txt`, `measurement_summary_all.txt`, `determinism.txt`.
