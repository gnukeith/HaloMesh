# controls.md — executable controls for C and the coordinator

Assignment C2, cycle compare-v1. Everything here runs from
`work/mc2` in the isolated worktree, on core 6 under the exclusive lock
`/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6`. No network, no devices, no
upstream code execution, nothing committed, nothing deployed.

## 1. Rebuild from the pinned inputs

```bash
cd work/mc2
./build.sh
```

`build.sh` re-runs `splice.py` (regenerating `arms/` from `pinned/c13`) and then compiles
one native CPU binary. It must end with `build ok: <sha256>` and no warnings. It refuses to
run if an anchor is missing or ambiguous, so a silent fallback to retyped code is impossible.

## 2. Run everything

```bash
./run.sh --selftest --preflight --late-dead-property
./run.sh > results/suite.txt 2> results/suite.err
```

Expected, and the only acceptable outcome:

* `selftest ok`
* `preflight: mode mismatches=16/16 candidate-accepts-base=0/16 base-accepts-candidate=0/16
  self-consistency violations=0/16`
* `late_dead property: checked=162738 violations=0 dead_rows=17362 live_rows=11166
  inactive_configs=0 of 6`
* `# rows=88 failures=0` and exit status 0

`results/suite.err` is not empty by design: the arms print their real
`halomesh_runtime: dist_index failed ...` line on every injected-fault scenario.

## 3. Narrow runs

```bash
./run.sh --scenario cand-dead-1024              # one scenario, four arms
./run.sh --arm mapped --scenario inj-lost-fence  # one arm
./run.sh --quiet                                 # only failing rows
```

## 4. What each check mode proves

* `--selftest` — the real `validate_id_list` / `validate_block_list` accept every padded
  shape the arms can produce (lengths 1, 7, 8, 9, 511, 512, 513, 4000, 7001) and reject a
  non-ascending token list and an out-of-range block id.
* `--preflight` — a base rank and a candidate rank cannot start together. Both directions use
  the real code: the base's own peer-comparison block
  (`base/runtime/src/engine.cpp:1367-1383`) and the candidate's
  `fabric_preflight::peers_match`. All 16 topology-flag combinations must refuse, and each
  side must still accept its own record (that is the control proving the emulation is faithful).
* `--late-dead-property` — the premise behind the skip, checked independently of the arm:
  `late_dead(row, count)` must equal "no compact index source reads any row in the range",
  computed from the real `YocoPlan::spans` over every index source past
  `kCandidateLayer`, plus cone containment swept to 1,048,576. The dead/live row counts are
  printed so a reviewer can see the check is not vacuous.

## 5. Negative controls — what must happen

Every row below is enforced by `build_suite()` in `harness.cpp`; a mismatch is a failure,
not a warning. "ok" means the distributed path was taken and returned success with an exact
content match against the independent oracle.

| scenario | original | skips | mapped | both |
|---|---|---|---|---|
| `off-default` | not taken, 0 bytes, 0 calls | same | same | same |
| `cand-yoco-off-1024` | ok | identical to original | identical | identical |
| `batch-never-skips-1024` | ok | identical (no skip in the batch path) | identical | identical |
| `cand-live-1024` | ok | identical | identical | identical |
| `half-rate-1024` | ok | identical | identical externally, different copies | identical externally |
| `ragged-1025`, `ragged-5`, `ragged-1027` | ok | identical | identical | identical |
| `base-offset-1024` | ok | identical | identical | identical |
| `cand-dead-1024` | ok, 2 rounds | ok, 1 round, half stride | ok, 2 rounds | ok, 1 round |
| `cand-dead-6000` | ok, 6 rounds | ok, 2 rounds | ok, 6 rounds | ok, 2 rounds |
| `poison-dead-1024` | ok | ok, stale_ok=2048, stale_bad=0 | ok | ok, stale_ok=2048, stale_bad=0 |
| `poison-live-1024` | ok | identical | identical | identical |
| `inj-bad-token` | must fail | must fail | must fail | must fail |
| `inj-bad-block` | must fail | must fail (caught by the local dead-chunk check) | must fail | must fail |
| `inj-scatter-miss` | ok (cannot be affected) | ok | must fail | must fail |
| `inj-staging-miss` | must fail | must fail | ok (no staging to lose) | must fail |
| `inj-lost-fence` | corrupted or fails | clean | corrupted or fails, rbw>0 | corrupted or fails, rbw>0 |
| `inj-rank-disagree` | ok | must fail | ok | must fail |
| `inj-device-error` | must fail | must fail | must fail | must fail |
| `inj-bad-page` | must fail | must fail | must fail | must fail |
| `inj-unwritten-row` | must fail | must fail | must fail | must fail |

Two of these are the load-bearing ones for a next comparison:

* `inj-rank-disagree` shows the skip-capable arms refuse a rank that disagrees about the
  published stride. The emulated fabric is not stricter than the pinned transport here: the
  real allgather path checks each received length against the local expectation in
  `validate_chunk` (`transport/src/rdma_fabric.cpp:2102`) and again at completion
  (`:4921`), and latches `HM_TRANSPORT_E_RDMA_TAG_MISMATCH` through `set_fatal`.
* `inj-lost-fence` shows the mapped write, not the skip, is the fence-sensitive change.

## 6. Proving the arms are source-bound

```bash
python3 splice.py                       # regenerates arms/ and arms/provenance.txt
cat arms/provenance.txt                 # 59 blocks: source file, line range, sha256
diff arms/arm_original.vs_base.diff /dev/null        # empty: original == base function
diff arms/arm_both.vs_candidate.diff /dev/null       # empty: both == candidate function
cat arms/arm_skips.vs_base.diff        # base plus the candidate's real skip blocks
cat arms/arm_mapped.vs_candidate.diff  # candidate minus the skip blocks
```

The stable identity check is the arm sha256 in `arms/provenance.txt`, not the binary hash:

| arm | sha256 (first 16) | what it is |
|---|---|---|
| `original` | `1f580f8cc06845c6` | base `index_queries_dist` verbatim |
| `skips` | `577bce4d6b579386` | base plus the candidate's real skip blocks |
| `mapped` | `14da0eb1c59832c1` | candidate minus the skip blocks |
| `both` | `3bcfa2862dc9a7c5` | candidate `index_queries_dist` verbatim |

Exactly one line in `mapped` is synthesized and is not in either pinned file:
`const bool wire_blocks = candidates;` (plus `frame_status = local_status`). It is listed in
`arms/arm_mapped.vs_candidate.diff`.

## 7. Checking the byte accounting itself

Two independent instruments are reported per row:

* `host_frame` — exact. The arm reaches the frame from the host only through the real
  `dist_idx::pack_frame` and `dist_idx::stamp_frame_status`, and both are wrapped (the arm
  text and the pinned header are untouched) to count the bytes they write.
* `frame_shadow` — an independent cross-check. The harness mirrors every device and fabric
  write into the frame into a shadow buffer, so a frame/shadow difference can only be a host
  write.

The `instr` column must be 0 on every row: `frame_shadow` may never exceed `host_frame`.
A nonzero `instr` fails the row. Note that `frame_shadow` is a value difference and
therefore undercounts (a host write of a byte that already held the same value is invisible),
which is exactly why `host_frame` is the number to quote.

## 8. Adding a scenario

Add a block in `build_suite()` (`harness.cpp`). `exp_status` is 0 = must be ok, 1 = must
fail, 2 = must not be taken, 3 = do not care; `exp_oracle` is 1 = content must be exact,
2 = content must be wrong, 0 = do not care; `exp_hazard` is 1 = no hazard, 2 = a hazard must
fire, 0 = do not care. `parity` is a `;`-separated list of arm groups that must be
externally identical (taken, status, rounds, wire posted/received, oracle counters, hazards) —
never the copy accounting, which is what the arms exist to change.

## 9. What the next comparison must measure (not done here)

This harness counts work; it cannot time it. The next comparison is a dev-machine run on real
HIP and the real transport, and it must record, per arm:

1. GPU write bandwidth into `hipHostMallocCoherent | hipHostMallocMapped` versus a cached
   host repack of the same bytes. This is the open question in the mapped change: coherent and
   uncached types can bypass the GPU caches, so the device scatter into `gather_buf` is not
   known to be cheaper than the host repack it replaces.
2. The D2H cost of the dead-chunk block validation (the candidate stages every block id to the
   host in `kBlockStageRows` slices) and whether that validation can run on the device.
3. Allgather round count and elapsed complete matched work, with `ib_write_bw` /
   `ib_write_lat` for the link, so the wire-byte reduction can be turned into time.
4. TTFT cold, warm-prefix and queued under decode load; decode tok/s solo, concurrent
   aggregate, slowest-stream floor and ITL p99; cold prefill tok/s short through long; exact
   parity greedy and `temp > 0`.

Gate rules for that run: release build on the target GPU, fixed power profile, one job at a
time, warmup then at least 5 measured runs per side interleaved A/B/A/B, median with spread,
correctness from the same build, and every shape in the list above. A result that is only
faster on one shape is not a win.

## 10. Checksums

```bash
cd work/mc2 && sha256sum -c manifest.sha256
```

The binary hash in `manifest.sha256` is specific to this machine's g++ (GCC 16.2.1) and
kernel; a different toolchain will produce a different binary hash. The arm hashes in
`arms/provenance.txt` are the portable check.

Reproducibility, verified here: `results/suite.txt` is byte-identical across runs.
`results/suite.err` is deliberately **not** in the manifest — it is the arms' own diagnostics,
emitted by three concurrent threads, so its line order varies between runs while the set of
lines is the same. Compare it with `sort` if you need to check it.
