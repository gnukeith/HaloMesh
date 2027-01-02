# D298 REPORT — first stale cache offset read vs delayed split-prefill failure

**Verdict: PASS (147 checks, 0 fails), host CPU L1/L2/L3 only.** The independent oracle
distinguishes a **silent lost cache-build launch** from a **delayed split-prefill failure**:

- A missed rolling/batch cache-build launch leaves `status=OK`, `device_error=0`, and the
  consumer still launches and reads physical offsets whose provenance/content belongs to an
  earlier valid chunk/tile. The oracle reports the first stale read and maps it to
  `callback_wrong_continuation`. For two consecutive 4096-row tiles with the second tile's
  cache-build launches missed, all **4096 rows** of the second tile have stale reads even
  though the continuation/state checks D252 passed remain clean; first stale at row 405504
  col 0.
- A delayed split-prefill failure (build launch or later staged remap chunk fails with
  non-OK status) returns before any phase-2 attention launch: `consumer_calls=0`,
  `visible_reads=0`, no stale read, and `callback_suppressed_by_status`. Ignoring the split
  status (checked mutation) immediately produces a stale read at row 0 col 0 and
  `callback_wrong_continuation`.

No kernel or repair was authored; no source/tracked file was edited.

## Inputs and binding

All referenced inputs were accessible at outset; no missing input and no sibling workspace
read. Verified by `sha256sum -c --quiet`:

- `cycle/compare-v1/d252/manifest.sha256` OK
- `cycle/compare-v1/d244/manifest.sha256` OK
- `cycle/compare-v1/d240/manifest.sha256` OK
- `cycle/pinned/c19/manifest.sha256` OK (`e9826a8b6b086f2ebf6f71f2225dba9fe20740a755c9a25d40056f6934004d55`)
- `cycle/pinned/c20/manifest.sha256` OK (`161a18901922f8700eec65bff94d05abdef614c6a0a65786665fe8e536f1d2fa`)
- `V/runtime/src`, `V/hip` (`../reference-v8/kernels`) readable; `pinned/c19/base` and
  `pinned/c20/base` equal V for the read sources.
- `work/d298/inputs.sha256` binds 28 input files (pinned manifests/patches, pinned c19/c20
  producer/consumer sources, d252/d244/d240 manifests, V read sources). `run.sh` rechecks
  these and both pinned manifests on every run.

## Source anchors read (pinned c20/c19 candidate unless noted)

- `runtime/src/forward.cpp:1330-1510`: route predicates (`selected`, `split_kv_plan`,
  `roll=!selected`, `roll_first=off==0`), `pa.n=roll?roll_kv_slots(batch):batch.slots()`,
  `SplitKvRun` dispatch.
- `runtime/src/runtime_internal.hpp:202-240`: `kRollKvRows=191`, `LongKvBatch`,
  `long_attention_rows`, `roll_kv_slots`; `:2330-2500`: `SplitKv`, `split_kv_plan`,
  `split_kv_index`, `SplitKvRun::run()` staged-remap-before-consumer sequence.
- `runtime/src/runtime_ops.hip:1027-1080`: `unpack_window_row`, `unpack_latent_row`,
  `zero_kv_row`, `gather_latent`; `:1289-1485`: window/ring kernels and `k_attn_kv_build`;
  `:1488-1590`: `k_attn_kv_build_batch` roll/wrap/index write and split build/index kernels;
  `:5307-5319`, `:5468-5495`: launch wrappers (void batch wrapper vs status-returning split
  wrapper).
- `hip/pages.hpp:14-90`: `attention_index`, `visible`, `attention_row<Split>`, page locate;
  `hip/attention.hip:30-120,130-340,396-433`: 64-key visible scan and split base select;
  `hip/attention_prefill.hpp:60-210`: visible scan; `hip/cache.hip:1-110`: page pack;
  `hip/formats.hpp`: BF16/E8M0/E4M3/E2M1.
- `runtime/src/dist_index.hpp:79-92`: `boundary`/`eligible` (rank/world_size/groups);
  `runtime/src/forward.cpp:2777-2800`: callback only rank 0 and status OK;
  `runtime/src/collectives.cpp:1141-1175`: `check_device_error`.

## What `d298.cpp` implements

- Source-mirror arithmetic + independent reference LUT; exhaustive cross-check of all
  65,536 window code×scale pairs, all 65,536 latent byte×scale rows, signed zero, and all
  `191×128` wrap identities (`codec ... ok=1 PASS`).
- Actual producer formulas: `LongKvBatch`, roll cap 191 window writes and index wrap,
  non-roll span slots, pick slots, `unpack_window_row`/`unpack_latent_row`/zero rows, page
  pack/gather, 128-slot `window_build_temp`/`window_ring_update` continuation, prefix pages.
- Actual consumer formulas: `attention_index` bounds (`k<-1 || k>=n` -> `-2`/invalid),
  `attention_row<Split>` base select, 64-key scan order, all 512 BF16 words compared.
- Physical provenance `(epoch, kind, logical position/group)` plus words for every written
  row. Legitimate earlier prefix/halo reads are accepted when provenance/content matches the
  expected logical source; stale reads are detected on slot mismatch, provenance mismatch,
  content mismatch, extra read, or missing visible key. Corrupted state with equal byte
  counts is caught by content comparison.
- Visible-event mapping: status/device-error -> `callback_suppressed_by_status`; rank!=0 ->
  `callback_suppressed_by_rank`; status OK + rank 0 + differing visible KV row ->
  `callback_wrong_continuation` at the first affected row; clean -> `callback_ok`.
- Workspace persistence across tiles (bank/tmp_bf16/map/idx survive), so missed second
  tile/chunk reads the earlier valid continuation rather than a wiped sentinel.

## Observed results (`results.txt`; g++ == clang++ == UBSan)

| Scenario | Arms | Observed |
|---|---|---|
| Clean rolling cr=1 p0=405504 cnt=512 | original/C19/C20 | route batch/batch/roll; stale=0, dev_err=0, `callback_ok`; C20 alias=0 |
| Clean split cr=2 two consecutive 640-row tiles p0=326776,327416 | original/C19/C20 | batch/split/split; both tiles stale=0, `callback_ok` |
| Clean nonmatching tail cnt=544 (8×64 + 32) | original/C19/C20 | stale=0, `callback_ok`; no false read of leftover slots |
| Missed second chunk cr=1 cnt=512 (chunk 1, 64 rows) | original/C19 | row 405568 col 0: same slot 0/index 0 but provenance actual_logical=405377 vs expected=405441, word aw=0x0ba0 ew=0xbbb0; `callback_wrong_continuation` |
| Missed second chunk cr=1 cnt=512 | C20 | row 405568 col 0: raw/slot 75 vs expected 139 (`slot_mismatch`), phys=76800 vs exp_phys=142336, actual_logical=405377 vs expected=405441; `callback_wrong_continuation` |
| Missed second chunk cr=2 distributed cnt=512 | original/C19/C20 | same first stale at row 405568 col 0; C20 raw 75 vs exp 139; `callback_wrong_continuation` |
| Nonmatching tail missed (tail chunk 8, 32 rows) | original/C19/C20 | first stale row 406016 col 0; C20 raw 141 vs exp 14; `callback_wrong_continuation` |
| Tile1 4096 clean p0=401408 | original/C19/C20 | 2,621,440 visible reads each, stale=0, `callback_ok` |
| Tile2 4096 missed all 64 launches p0=405504 | original/C19/C20 | `stale_rows=4096` (all rows), first row 405504 col 0 actual_logical=405313 (tile1 continuation) vs expected=405377; status OK, dev_err=0, `callback_wrong_continuation` |
| Split delayed remap failure at chunk 5 after 5 staged remaps | C19/C20 | status ERR, `remap_calls=5`, `consumer_calls=0`, visible_reads=0, stale=0, `callback_suppressed_by_status` |
| Split build failure honored | C19/C20 | status ERR, `consumer_calls=0`, stale=0, `callback_suppressed_by_status` |
| Split status-ignored mutation (build failed, consumers run) | C19/C20 | status OK, consumer reads stale bank slot 0: actual_logical=326649 vs expected=327289; `callback_wrong_continuation` at row 327416 col 0 |
| Changed rank p0=327416 cnt=640 cr=2 (`idx_src=true`) | original/C19/C20 | rank 0/1/2 eligible -> distributed disables split -> C20 rolling; rank 3 ineligible -> C19/C20 split; all clean stale=0; rank0 `callback_ok`, rank1/2/3 `callback_suppressed_by_rank` |
| Rank 1 with missed second launch | C20 | stale read detected at row 405568 col 0 (raw 75 vs exp 139); event `callback_suppressed_by_rank` (rank suppression, not status) |
| One-past-end index = n (32959) | original/C19/C20 | `range=(row=405504,col=0,raw=32959)`, visible_reads=0, dev_err=1, `callback_suppressed_by_status` |
| One-past-window wrap mutation (no `%191` subtraction) | C20 | first stale row 405504 col 116: raw 191 vs expected 0, phys=195584 vs exp_phys=0, actual_logical=405504 vs expected=405493, `callback_wrong_continuation` |
| Corrupted state with equal byte counts (word 7 flip) | original/C19/C20 | write/map/page counters exactly equal to clean (e.g. original/C19 writes 1528/262144, map 327680, page_rows 512; C20 writes 639/262144); `content_mismatch` word 7 aw=0x89e1 ew=0x89e0 at row 405504 col 0; `callback_wrong_continuation` |
| Checked mutation roll cap 190 | C20 | `alias=1` within chunk, first stale row 405504 col 0 provenance actual_logical=405567 vs expected=405377; `callback_wrong_continuation` |

## Expected vs observed

Expected: clean controls zero stale; missed launches produce stale read + wrong continuation
despite status OK/dev_err 0; delayed split failures produce status error, zero consumer
reads, no stale read, suppressed callback; one-past-end produces range reject/no read;
equal-byte corruption still detected; mutations rejected. Observed: exactly the above, 147/147
checks pass, deterministic output identical under g++ 16.2.1 -O3, clang++ 23.1.8 -O3, and
clang++ UBSan (`-O1 -g -fsanitize=undefined -fno-sanitize-recover=all`).

## Cost and uncertainty

- Direct g++ release run: 19.94 s, 218,956 KiB max RSS. clang++ release: 17.10 s, 218,892
  KiB. clang++ UBSan: 37.43 s, 219,720 KiB. `run.sh` g++ run: 20.26 s, 218,816 KiB;
  `run.sh` also compiles/runs clang++ and compares outputs (whole script ~2 runs + compile).
- Host cost includes fixture setup, exhaustive LUT checks, all scenarios, state updates and
  cleanup; it is not device time and no speed/bandwidth claim is made.
- Deterministic synthetic fixtures only; peak RSS ~219 MiB, no large downloads or persistent
  scratch.

## Gaps and explicit unknowns / unresolved conditions

- **Unresolved downstream arithmetic:** the oracle detects the first stale physical KV read
  and maps it to the first affected visible continuation at the cache-consumer boundary. It
  does not execute WMMA/softmax attention, full model token/logit parity, or sampled
  distribution checks; exact model output difference is an unresolved condition (no HIP,
  native weights, or full-model logits supplied).
- **Missed-launch assumption:** a lost void cache-build launch is modeled as no writes and no
  `device_error` with the later attention launch returning OK. A sticky `hipGetLastError`
  path could instead surface HM_ENGINE_E_HIP; that launch-side repair is D276's lane, and
  this oracle is the complement to verify repaired status propagation (zero consumer reads
  on lost launch) and no-failure parity.
- No HIP/GPU/ISA/register/LDS timing, no device execution, no real payloads/weights, no
  multi-layer graph/distributed-rank communication, no full 409,600-token history (prefix
  ring/pages synthesized), no single-decode or invalid-scale/NaN fault matrix here (D252
  covers producer/consumer parity and fault flags; `d244`/`d240` read as reference records).
- Synthetic top-k is deterministic/causal and bounded; `same_attention_keys` grouping is not
  executed because it does not change cache addresses, only head/query transposition.
- Changed-rank modeling covers callback rank gating and `dist_idx::eligible` route gating,
  not actual RDMA exchange or per-rank KV ownership.

## Integration and named next test for coordinator C

Coordinator C is integration owner. Artifacts in `work/d298`: `PLAN.md`, `REPORT.md`,
`d298.cpp`, `run.sh`, `inputs.sha256`, `results.txt`, `manifest.sha256`. Reproduce with
`bash work/d298/run.sh` (locks core 7 via `flock -x <cycle>/limits/7 taskset -c 7`, verifies
inputs/manifests, compiles g++/clang++ release, compares to `results.txt`, cleans temp build).
No commit, no source edit, no deployment.

Named next test: **`next-c-d276-d298-roll-launch-fault`** — after D276 launch-side repair,
run this missed-second-chunk / missed-second-tile / nonmatching-tail / delayed-split-failure
matrix on the repaired candidate and pinned pre-repair candidate: repaired lost launches must
produce non-OK status with zero consumer reads and suppressed callback, while clean controls
and split delayed-failure behavior remain unchanged; then run a device parity translation on
synthetic packed pages (same matrix, native greedy/sampled parity and matched
TTFT/prefill/decode/traffic/timing vs original/C19/C20). Independent paired review remains
required before any merge.

## Cleanup / integrity scans

- Cleanup: removed compiled binaries (`d298.g++`, `d298.clang++`, `d298.ubsan`), temporary
  logs/build dirs; kept only the requested deliverables. `find_litter.py --system` reports
  only the required `PLAN.md` and captured `results.txt` (requested by the assignment) plus
  pre-existing other worktrees not touched. No tracked file modified, no global config/skill
  edit, no process/port/temp outside `work/d298`.
- `ml_redflag_scan.py --files d298.cpp run.sh`: 1 HIGH + 7 CHECK; HIGH `trap 'rm -rf -- "$b"'`
  is justified (removes only the `mktemp -d` build directory under `work/d298`); all CHECK
  `NAN_MASK` hits are source-mirror finite/invalid-scale rejection checks, not dropped data.
- `perf_redflag_scan.py --files d298.cpp run.sh`: 1 HIGH + 8 CHECK; HIGH `flags=(... -O3
  -DNDEBUG ...)` is a false positive (`-DNDEBUG` is the mandated release flag, no debug
  build); all `LOGGING_IN_PATH` hits are host fixture result printing, not engine hot-path
  or kernel logging.

## Artifact hashes

```
PLAN.md       9f5412481f93506dca19ea2dc5939ecb4e185f558a3cc1ffb715724f2de32f5a
d298.cpp      816268d9d800abbcd8b9dc46de5555010b510ca95cbc4d7bd7da6b7f7e7140df
run.sh        5ef380d05c2c44652d47fb97b51425c85dff797e9be0d952d747720112bbfd7d
inputs.sha256 bdbcc7a5d27c8dd56f76fd4efbc7faca8a147c054bcc72bbfc606547fac3e306
results.txt   ae4d0cb65959163f9f9b1d1b7ea7faf0726c99d2c8ea0ef7dc65ac37787d33e3
```

`manifest.sha256` binds all final files including this report; re-verify with
`cd work/d298 && sha256sum -c --quiet manifest.sha256`.
