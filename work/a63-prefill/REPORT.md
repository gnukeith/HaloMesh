# Dropping dense index logits during cold prefill

**Research verdict.** Keep unpinned peak replay as a conditional prototype for large slices. Reject assuming the launch reduction transfers to smaller slices. Test the independent layer-20 exchange reduction first if the deployment actually enables distributed indexing and late-layer pruning. No production change, hardware result or approval. Novelty is relative to the supplied source only.

## What changes

The existing long selector already reads only a shortlist of logits on successful rows. The expensive intermediate is **writing** every FP32 score before knowing which ones will be read. Distributed indexing already divides dense queries among three owners. There is no second threefold saving to claim.

For a solo dense prefill call with at least 65,536 groups, all original and replacement chunks in the 16-row v2 family, and no observable block output, use this internal sequence.

1. Keep scoring all reachable keys. Use the single slot's immutable page table with the same checked logical stride and a table row index of zero. Emit the actual maximum score key for each consecutive eight positions. Emit zero for empty blocks. Omit dense score writes and the unused byte mask. Preserve sticky errors on every reachable head and total, including losers. Never use a zero table stride or drop page validation.
2. Rank those maxima directly to 512 blocks, earlier block first on ties. Store ascending block IDs in lane-private scratch. No 2048 ranking, pinned newest block or second block cutoff is needed here.
3. Once the peak reader completes on the same stream, reuse its arena for at most 4096 FP32 scores per row. Gather eight selected blocks per 64-key tile through checked page mappings. Repeat the identical v2 score arithmetic, masking the last partial block by the row's actual length. A slot in the compact array maps back to 8 times its block ID plus its low three bits.
4. Rank the replay scores to 512 positions using the original rule, ties to earlier positions, emit strictly increasing absolute group IDs with original padding. Leave the public dense APIs unchanged. A private kernel variant is required. Passing candidate IDs to the current public scorer would enter a different arithmetic path.

**Why 512 suffices.** For any omitted nonempty block, 512 distinct blocks rank before it. Each contains a reachable witness with a larger score or an equal score at an earlier position than any tied loser in the omitted block. Thus no omitted token can win. This proof assumes the actual maximum and a deterministic total order on valid scores. Forcing the newest block into a 512-block list breaks it. The 4097-key counterexample in study.py has one winner per full block and a low last singleton. The original pinned 513 method and the unpinned 512 method both pass. The pinned 512 mutation fails. On live layer-20 calls preserve the complete current path, including the 2048 pinned IDs.

## Source trace

Paths below are relative to the supplied reference-v8 kernels tree. SHA-256 values for the 20 source inputs are in sources.sha256. The worktree baseline is b57436c52299ba973a1c7a84e73e5d15824e40fd. The reference snapshot is separate.

- **Execution.** runtime/src/forward.cpp:2816-2822,2951-2953 builds runs and calls target_layers. Lines 2098-2105,2153-2159,2182-2204 choose ordered, dual or serial execution. runtime/src/runtime_internal.hpp:1735-1739,1767-1778,1874-1880,1921-1936 determines the split. On the aligned 8192 scenario there are fifty full steps with two 4096 lanes plus 47 rows. On 4096 steps with ping-pong there are two 2048 lanes per full step. The 47-row owner counts are 16,16,15. These are modeled schedules. The supplied files do not establish an actual trace or environment. runtime/src/engine.cpp:1147-1159,1205-1217 defaults distributed indexing off. The main scenario enables it.
- **Causal writes.** runtime/src/runtime_internal.hpp:327-345 selects layers 2/8/14 at ratio two and 20 at one. runtime/src/forward.cpp:1059-1089 prepares position-rotated packed queries and rounded weights. Lines 1180-1231 maintain window, prefix and compressor state. runtime/src/runtime_ops.hip:812-843 consumes a saved half-pair on odd starts and commits the last two parity slots. Lines 866-899 give length floor((position+1)/ratio) and group start and end. For half rate, group j rotates at 2j and becomes visible at 2j+1. Equal lengths do not imply equal queries. A 409647-token stream leaves 204823 completed pairs and one pending token. Never round up or discard the pending state.
- **Page writes and reuse.** forward.cpp:1232-1274 projects keys before latent RoPE, normalizes and rotates at the group start, then packs at group end. hip/cache.hip:46-60 and hip/pages.hpp:73-90 require completion, resolve a physical page through the logical page table and place the key at source offset 64 times the source number plus the group within its page. Same logical group need not have the same physical page on peers. forward.cpp:924-937,2010-2059 orders lane B after A's cache event. A's pages, query buffers and scratch must stay valid through replay. Do not move this event earlier. runtime/src/workspace.cpp:35-39,60-61,80-99,163-169 separates lane scratch from persistent step outputs.
- **Dense scoring and ranking.** forward.cpp:663-706,859-880,1300-1305 fills repeated page tables, scores and selects. runtime/src/runtime_ops.hip:861-865,5227-5229 supplies one table-fill launch. hip/index.hip:430-443,756-813 selects v2 for dense m above eight. Lines 250-285,302-305,328-401 validate visibility, mask even inactive logits, accumulate four ordered groups of two signed IU8 WMMA instructions per group with query scale times 0.25 and key scale, then sum ReLU times weight through eight even or odd heads per half, exchange 16 lanes, and add group 1 to group 0. hip/formats.hpp:74-77,256-265 defines scales and doubled signed values. Preserve instruction contraction, denormals, lane assignment and operand order. A synthetic reduction of head weights [2^24,1,-2^24] gives 1 here versus 0 in a sequential head fold. tests/oracle.hpp:81-110 provides a useful ranking cross-check, but its sequential head loop is insufficient for bitwise parity.
- **Selection.** hip/selection.hpp:35-51,64-66 and hip/index.hip:896-933,936-1035,1043-1086 show the signed-zero rule, forced last peak, ascending tie scatter, token diagnostic scan and shortlist dispatch. For m at least two the selector uses one launch in these scenarios, either combined or shortlist. The first score pass already rejects reachable nonfinite totals, including negative infinity. A production design must retain sticky errors, reject bad pages on non-owner ranks too, preserve fatal propagation and never publish an error row. It must separately verify diagnostic semantics if the existing failure-path dense rescan is removed. The CPU checks test rejection, not device error timing.
- **Consumers.** forward.cpp:1306-1321 retains ordered token picks for prefix/draft captures. Lines 1323-1412 feed shared or selected banks to MLA. runtime_internal.hpp:2316-2327 uses the causal window then those picks. hip/attention.hip:380-406 and hip/attention_prefill.hpp:28-34,166-208,223-232 show why order matters for row sharing, FP32 partial sums, online softmax, BF16 probabilities and denominator updates. Preserve MLA shape, order and all window and compressed state writes. No sharing of one neighbour's scores.

## Independent conditional exchange reduction

Layer 20 writes candidate IDs for compact refreshes at 24/28/32/36. At runtime/src/schedule.cpp:34-85 and runtime_internal.hpp:1755-1759 a full interval for endpoint E and layer L starts at max(0,128 floor(E/128) - 128(40-L)) and ends just before E. Include every prompt, prefix, cut and emission endpoint, clipped to the physical slice. Inspect the actual full spans. KV-only prologues do not index (forward.cpp:967-983,1855-1886). With just E=409647, layer 24 first reads at 407552. Both the last 4096 lane and 47-row tail retain full frames. Any earlier cut can make other slices live. Without active pruning keep all frames. DFly later overwrites its own scratch before reading it (runtime/src/spec.cpp:852-864,883-885).

If and only if a whole layer-20 call has no compact reader, use the existing token-only frame on all ranks. This is independent of replay and can keep original local scoring and block generation. For combined replay omit generation only on these dead slices with the same size and arithmetic guards. **Do not** simply toggle the current candidates boolean for compact scoring. Separate local generation from exchange mode. No changes to live-frame validation, sticky status, peer checks, RDMA or slot ownership. Require a shared version and agreement on endpoints and mode before posting any exchange, or reject. Post-exchange validation cannot protect a mismatched collective. The model excludes the cost of negotiating any new protocol.

runtime/src/dist_index.hpp:11-101,113-145,152-201,211-281 defines eligibility, ownership, capacity, even empty-owner status words and validators. forward.cpp:710-855 checks all local pages, scores owned rows, synchronizes sticky status and host copies, validates gathered data and copies peer slices to their original offsets. runtime/src/collectives.cpp:56-63,632-673 waits on a worker ticket under DualPipe. The merge is placement of disjoint rows, with no cross-rank floating reduction. A 4096-row exchange uses 5 rounds of full frames versus 1 short round. Do not credit overlap without measuring the waits. A future overlap test could stage completed owner chunks while later owner scoring runs, using disjoint staging slots and a final all-rank success fence before any consumer. Preserve worker ticket order, abort propagation and lane boundaries. No overlap savings enter the counts.

## Source-derived counts, no hardware timing

Aggregate logical work over three ranks. Count a collective round once. Count packed payload once per sender before network fanout. Count only explicit stream synchronizations inside index_queries_dist. Counters exclude compact refreshes, projections, KV packing, MLA, FFN and other stages. The table is the 8192-step distributed scenario with one endpoint.

| Quantity | Reference | Half-rate replay only | Half-rate plus dead layer-20 replay and short frames |
|---|---:|---:|---:|
| Index dispatch launches across all dense calls | 21,462 | 12,906 | 6,922 |
| FP32 score slots written | 218,839,807,308 | 107,679,226,017 | 28,054,558,881 |
| Peak words written | 27,354,975,937 | unchanged | unchanged |
| Extra score slots evaluated including padding allowance | 0 | 3,473,461,248 | 4,882,747,392 |
| Packed frame bytes | 6,046,270,192 | unchanged | 2,959,262,448 |
| Index gather rounds | 724 | unchanged | 356 |
| Explicit index stream synchronizations | 4,344 | unchanged | 2,136 |

The independent short-frame alternative alone gets the last column's exchange counts with reference scoring. 376,832 of 380,975 distributed layer-20 rows have no compact reader at whole-slice granularity. With extra endpoints at 131072, 262144, 393216 and 409600, only 364,544 qualify and rounds rise to 368. Disabling late pruning leaves 724 rounds. With distribution off there are no index frames.

**Cost accounting.** runtime_internal.hpp:234-240,269-290, hip/index.hip:717-722,818-821 and runtime/tests/test_runtime.cpp:7830-7853 bound old chunks by 4096, staged page tables, a 128 MiB logit arena and 36 MiB selection scratch. Rebalance with the original ceil-div step. New cap is min(4096, floor(128 MiB / (4 max(ceil(n/8),4096)))). The separate 512-ID list fits in 8 MiB at 4096 rows. Use same-stream kernel boundaries before overwriting peaks. No public API allows passing aliased dense buffers.

Eligible half-rate calls go from 11,232 to 2,676 launches (4.20x) and eliminate 96.97% of their dense score stores. Together with the layer-20 extension, eligible launches go from 18,888 to 4,348. Across all dense calls that saves 763,140,993,708 bytes of score stores. This is **not** net memory traffic. The first pass still has 216,247,958,240 visible scores including replicas. Replay adds up to 2.26% in score slots, or 19,999,733,317,632 additional feature products. Charging 68 bytes per replay key and 32 times (68+4) query and weight bytes per 64-key tile adds 507,805,728,768 logical operand bytes before cache effects. ID traffic, random page lookups, changed reuse, partial tiles, occupancy, barriers and error handling also matter. No measured bottleneck share, hardware floor, bandwidth gap or throughput follows.

**Falsification.** On 4096-step fragmentation, eligible half-rate launches are 12,033 versus 4,968 (2.42x). Combined they are 20,103 versus 7,076 (2.84x). Both fail the original 4x gate. The experiment reports these as rejected cases and checks the failure remains reproducible. Each small owner still pays at least four launches. Independent frame omission still reduces the modeled 1,066 rounds to 698 there. The conditional end-to-end time model and priors are in PLAN.md.

## Reproduction and limits

Run from this directory on the development machine. The inputs are synthetic and the tests use only the standard library plus the supplied header.

```bash
set -eu
R=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
W=$PWD
(cd "$R" && taskset -c 11 sha256sum -c "$W/sources.sha256")
taskset -c 11 python3 -IB study.py
taskset -c 11 python3 -EBs counts.py
trap 'rm -f wire-check' EXIT
TMPDIR="$W" taskset -c 11 c++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$R/runtime/src" wire.cpp -o wire-check
taskset -c 11 ./wire-check
```

study.py passed 29,524 exhaustive small signed/tied cases and 24 production-width lengths through 409647, partial-block read counts, poisoned future positions, bad pages, nonfinite losers, pair carry, page permutation and FP32 order controls. It starts from synthetic integer dot subtotals or FP32 scores. It does not run the GPU, native projections, RoPE, WMMA, packer or softmax. wire.cpp exercised the actual header's frame planner, packer and validator at six row counts for both layouts on all rank perspectives, including unequal splits, empty owners, malformed IDs, missing pins, padding, error words and mismatched mode. The 4096-row totals were 41,959,424 and 8,404,992 bytes. No real RDMA or peer synchronization was run.

The ML scan's three NAN_MASK matches are justified by the finite checks and their import. They raise on invalid values. The performance scan's four logging hits are offline test outputs. The cleanup scan flags PLAN.md, retained as the requested pre-experiment record. No external research, target runs, real prompts or independent model review were permitted.

For future qualification first confirm real step sizes, flags and endpoint sets. Compare baseline, short frames only, replay only, then both. Require identical per-rank packed state, ordered IDs, rejection status, captures, logits, greedy tokens and seeded positive-temperature results. Inspect generated arithmetic and occupancy. Measure exposed scoring, replay, staging and collective waits with and without concurrent lanes. Interleave at least five runs per setting after warmup, with enough requests for tail statistics. Record cold, warm and queued TTFT, short through long cold prefill, solo and aggregate decode, slowest stream and p99 inter-token latency. Reject any correctness failure or regression. None of those hardware or model gates has been run.

The optional GCC sanitizer link failed because libasan.so.8.0.0 was absent. The regular GCC build above passed. The following independent Clang ASan and UBSan build and run also passed under the same CPU binding and cleanup trap.

```bash
TMPDIR="$W" taskset -c 11 clang++ -std=c++20 -O1 -Wall -Wextra -Werror -fsanitize=undefined,address -fno-sanitize-recover=all -I"$R/runtime/src" wire.cpp -o wire-check
taskset -c 11 ./wire-check
```
