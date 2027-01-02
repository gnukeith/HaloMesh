# C05: drop unused layer-20 distributed block-ID exchanges

**Verdict.** The change is safe as written and is delivered as a source patch
plus a host harness. It removes 4 of 5 sub-exchanges and 79% of the packed
frame bytes on dead layer-20 calls, and it keeps every validator the current
code has. **It does not reduce device-to-host traffic at all**, which the
supplied a63 study did not model. No hardware, no approval, no new flag, no
commit, no device or network use.

## What the patch does

`e.cand_ids` is written only at layer 20 and read only by compact layers
24/28/32/36 (`forward.cpp:684`, `ip.candidate_ids` when `compact`). A
`grep` of every `cand_ids` use in the tree confirms no other reader: DFly
writes it before it reads it (`spec.cpp:863,883`), `dspine2` uses its own
buffer, `prefix.cpp:509` zeroes it, `fill_identity_topk` writes it.

Compact layers index only their non-`kv_only` parts (`forward.cpp:1880-1885`),
and `YocoPlan::begin` shrinks as the layer rises, so layer 24's cone
`[begin(24,E), E)` contains the cones of 28, 32 and 36. New
`YocoPlan::late_dead(row, count)` returns true when no endpoint cone
intersects those step rows. When it does, the layer-20 call keeps generating
and validating its block IDs locally but sends a token-only frame, so the
chunk cap rises from 341 to 1703 rows per rank.

Local generation is untouched: `index_queries_chunk` still receives
`candidates`, the same `hm_select_tiled_with_maxima` runs with the same
`sel.block_ids`, same launches, same order, same arithmetic.

## The gate that had to be preserved

Dropping blocks from the wire also drops `validate_chunk_frames`' block check.
That check is not dead weight: it is the only host-side test of the
strictly-ascending, in-range, padded, newest-block-pinned invariant. The patch
keeps it by staging the local block slice in `kBlockStageRows` = 426-row slices
inside the second peer slot, validating each slice with the same
`validate_block_list` the wire validator now uses, and folding any violation
into the frame's own status word. Every rank still learns every rank's status,
so a single corrupt rank aborts all three identically, exactly as before.

`kHostScratchWords` is `2 * 341 * 2560` words. Staging 1703 rows of blocks at
once would need 3,488,768 more words. Slicing is what makes the 1703-row cap
reachable without growing any buffer. The harness asserts the bound.

## Correction to the supplied a63 study

a63's independent short-frame model (`counts.py:frames`) sized the chunk cap
from the wire stride alone and never accounted for the local block-ID
device-to-host copy. That copy is **unchanged** by this patch, because the
blocks are still copied to validate them. Measured from the real planner:

| Quantity, layer 20 only, N=409647 | Reference | Patched |
|---|---:|---:|
| Distributed layer-20 calls | 94 | 94 |
| Dead calls / dead rows | 0 / 0 | 92 / 376,832 of 380,975 |
| Sub-exchanges | 466 | 98 |
| Packed frame bytes | 3,902,707,900 | 815,700,156 |
| Peer host-to-device bytes | 7,802,368,000 | 1,628,352,512 |
| **Local device-to-host bytes** | **3,901,184,000** | **3,901,184,000** |
| Explicit stream synchronizations | 2,796 | 1,416 |
| Aggregate index ID bytes | 15,606,259,900 | 6,345,236,668 |

a63's layer-20 row split (376,832 dead of 380,975) is reproduced exactly, and
its round and wire deltas are confirmed: 466 to 98 layer-20 sub-exchanges is
the same 368 round reduction as its 724 to 356 total. What a63 omitted is that
the surviving device-to-host copy is **4.78x larger than the entire patched
wire payload**. The saving is real but it is a wire and peer-write-back
saving, not a total-traffic saving, and the local copy is now the dominant
term. N=409600 gives 93 calls, 92 dead, 465 to 97 sub-exchanges,
3,902,226,432 to 815,218,688 wire bytes.

The step schedule is modelled, not traced: aligned 8192-token steps split on
the 4096 grid by `prompt_block`, giving two 4096-row lanes per full step and a
47-row tail at 409647. No step trace or environment was supplied.

## Reachability, packet layout and rank agreement

**Rank agreement.** `step_plan_broadcast` (`engine.cpp:1972-2005`) has rank 0
build the plan words and ranks 1 and 2 parse the broadcast words
(`plan_parse_words`), so `e.plan` is byte-identical on all three ranks.
`SeqState.cuts` and `prefix_end` are set from `slot.prefix`
(`prefix.cpp:770-771`), which is inside those words (`engine.cpp:1547-1549`).
`e.yoco_skip` and `e.dist_index` are in `fabric_readiness_signature`
(`engine.cpp:1233-1247`). So the frame mode is a pure function of replicated
data. It is also already a precondition: layers above 20 run span-sized
tensor-parallel and output-reduction collectives, so a YocoPlan disagreement
already breaks the existing collectives. The patch adds no new agreement
requirement.

**Fail-closed on mismatch.** A token-only frame handed to the block validator
returns `kStatusProtocol`; the harness asserts this for every shape. A mode
mismatch therefore aborts rather than corrupting.

**Enabled and disabled YOCO.** Inactive `YocoPlan` leaves every row live, so
`late_dead` is false and full frames are kept. Verified for
`yoco_skip=0`, missing `HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS`, two slots,
`spec_verify`, image rows, decode slot kind, and an emitting tail row.

**Endpoints.** One endpoint, a shorter prompt, a prefix endpoint, cuts, and
cuts plus prefix. Multi-endpoint plans only add liveness, so they can only
disable the optimization.

**Partial and multiple lanes, microchunks.** Both 4096-row lanes of a step are
tested separately; the second lane of the step at 401408 is live while the
first is dead. Row counts 1, 2, 3, 4, 47, 341, 342, 1023, 1024, 2048, 4096 and
8192 are exercised, including empty owners that send one status word.
`late_dead` is false for a zero-row window, and multi-run batches
(`batch != nullptr`) never take the short path.

**Unsupported flags.** `dist_index` stays default-off (`engine.cpp:1159`), so
the patch is inert unless `HALOMESH_DIST_INDEX=1`. No new flag is added and no
existing default changes.

**Cancellation and errors.** Every early return is unchanged in kind and
order: capacity, protocol, HIP and the sticky `device_error` mapping. The only
difference is that a block-list violation on a dead chunk is now detected
before the exchange instead of after it; the status word, the returned
`HM_ENGINE_E_HIP` and the `fabric_fatal` store are identical.

## Host harness

`harness/c05_wire.cpp` compiles the real patched `dist_index.hpp` and links the
real patched `schedule.cpp`. No HIP, engine, RDMA, device or network.

- **T1** 48,015 cases: `validate_block_list` is differentially equal to the
  pre-patch inline predicate over well-formed and single-word-corrupted lists
  at 12 lengths, plus the missing-pin mutation.
- **T2/T3** 48 shapes x 3 rank views: chunk plans, packed frames and validated
  peer slices for both modes; ordered token and block IDs preserved bit for
  bit; staging never exceeds `kHostScratchWords`; a corrupt local block list
  reaches all three ranks as `kStatusProtocol`; and dropping the dead-chunk
  validator is observable, which proves the harness can fail.
- **T4** 1,933,356 window checks: `late_dead` against a brute-force oracle
  built from the real `YocoPlan::spans` for layers 24, 28, 32 and 36, over 16
  plan shapes and 6 step starts.
- **T5** mutations: an always-dead predicate is caught, and `begin()` is
  confirmed monotone in the layer.
- **T6** source-level counts for 409600 and 409647 from the real planner.

## Commands

Run from `work/c05` on the development machine, CPU 7, one job.

```bash
set -eu
W=$PWD
R=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
(cd "$R" && taskset -c 7 sha256sum -c /tmp/hm-delivery-study.CoKUaGGX/review/cycle/a63/sources.sha256)
INC="-I $W/scratch/runtime/src -I $R/runtime/src -I $R/include -I $R/runtime/include -I $R/transport/include"
trap 'rm -f tmp/c05-check tmp/c05-asan' EXIT
TMPDIR="$W" taskset -c 7 g++ -std=c++20 -O2 -Wall -Wextra -Werror $INC \
  harness/c05_wire.cpp scratch/runtime/src/schedule.cpp -o tmp/c05-check
taskset -c 7 ./tmp/c05-check
TMPDIR="$W" taskset -c 7 clang++ -std=c++20 -O1 -Wall -Wextra -Werror \
  -fsanitize=undefined,address -fno-sanitize-recover=all $INC \
  harness/c05_wire.cpp scratch/runtime/src/schedule.cpp -o tmp/c05-asan
taskset -c 7 ./tmp/c05-asan
(cd "$R" && patch -p1 --dry-run --forward < "$W/patch/c05-dead-block-exchange.patch")
TMPDIR="$W" taskset -c 7 hipcc -std=c++20 -fsyntax-only -D__forceinline__=inline $INC \
  "$W/scratch/runtime/src/forward.cpp"
```

Observed: both builds and both runs print `ALL PASS`; the patch dry-run checks
all four files; the `hipcc` host syntax check reports zero errors on the
patched `forward.cpp` and an identical (empty) error set to the original. The
same zero-error result holds for `engine.cpp`, `prefix.cpp`, `spec.cpp`,
`collectives.cpp`, `workspace.cpp` and `snapshot.cpp` against the patched
headers. `-D__forceinline__=inline` is a host-pass shim for `hip/formats.hpp`;
it is not a device build.

## Artifacts

| Path | SHA-256 |
|---|---|
| `patch/c05-dead-block-exchange.patch` | `68fce15802184d02662c271b5d93ab246c18acc532cd70df229cba850b55cddd` |
| `harness/c05_wire.cpp` | `44d16e5cabbca7552ce06bdb6cdf55eb76d38ee06caa44f05eaa239a434fc907` |
| `PLAN.md` | `61f1f37aa9760b5ae31950aeb0af8e9bb259c8f7d661f1b4d49a6f32c74aecd0` |
| `scratch/runtime/src/dist_index.hpp` | `b6bfd0869e3129f20cc55f099c2a3ce6ecbefe91f930abde2c30f334f73f62fa` |
| `scratch/runtime/src/schedule.cpp` | `ac633ff73c23ed14de4d153b5b6927aa937d259076fc3f6191b156ecad6106e9` |
| `scratch/runtime/src/runtime_internal.hpp` | `a6b6d5e71794a1272a9fa246e3346d318fe1953ab2cfbfa28ae67dfb43bc88fb` |
| `scratch/runtime/src/forward.cpp` | `016a8718186667f4d899ac7757bf6a59ea12e54ced9a61f88053839ceee03527` |

Patch size: 4 files, +79 / -24 lines. `orig/` holds the unmodified copies the
diff was taken against. Scratch use 692 KiB, well inside the 256 MiB limit;
generated binaries were removed.

## Limitations

- The step schedule, lane split and endpoint set are modelled from
  `prompt_block` and `YocoPlan`, not traced. No real step, flag set or
  endpoint list was supplied.
- No hardware, no RDMA, no device kernel, no timing. Every number is a logical
  count from the real planner. No speedup, bandwidth or latency claim follows.
- The harness models `allgather_index_chunk` by leaving each rank's frame at
  its own offset in the shared buffer. It does not exercise the worker
  ticket, the pipe turn or `gather_bytes`.
- The local block slice is validated in 426-row slices, which costs 4 extra
  device-to-host copies and stream synchronizations per dead 4096-row lane.
  Those are counted, not measured.
- The `hipcc` syntax check is host-only. No device compilation of the patched
  translation units was run, and no full CMake build of the runtime was
  attempted.
- No independent reviewer has read this. Mandatory independent review,
  including independent reviewer, remains outstanding.
- This is not the separate dense score replay proposal. Nothing here changes
  score arithmetic, ranking, launch count or selection.

## Retention and fallback

Every call that is not provably dead keeps the original full frame. A wrong
`late_dead` can only cost wire bytes, never correctness, because a row it
wrongly calls dead has no reader of its block IDs; a row it wrongly calls live
just pays the original cost. Reverting is a single-file revert of
`forward.cpp`, `schedule.cpp`, `runtime_internal.hpp` and `dist_index.hpp`
with no state, cache or wire-format migration, because the token-only frame is
already the format layers 2, 8 and 14 use.