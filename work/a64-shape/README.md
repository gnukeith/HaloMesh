# First difference in the v7b K3 forward path

## Experiment contract, set before inspecting kernels

Use only the supplied reference-wave8 source and synthetic arithmetic on development CPU 12.
Test four requested session counts (1, 2, 4, 8) and separate three confounders (changed peers at fixed count, cache hits and transient shapes). Start with no observed device outputs. The equality target is zero differing bits. One unequal stored scalar refutes universal equality of that operation. A greedy change requires a different winning ID under the actual tie rule.

Hold the focal row, absolute position, logical history, weights, build, precision, flags and initial state fixed. First establish the actual dispatched shapes. Compare the same operands under their source arithmetic orders with explicit rounding. Require a same-path control and a known exact case. Reject an explanation for a specific run if its dispatch condition is absent, its inputs already differ, or the outputs at that boundary match bitwise. A transient difference that is rounded away cannot explain a later change through that edge.

Hardware validation would require a separately authorized matching build, verified dispatch and instruction order, repeated synthetic trials with equal incoming state, a reproducible first differing output and a one-variable control that removes it. Trace persistence to the consumed state and winning ID before attributing a token change. No device, historical, speed or end-to-end claim follows from a CPU arithmetic example.

## Findings

**A genuine one-row execution can diverge at layer 0 HC projection, including on a warm prefill before any decode.** With three actual drafts per live sequence, the four requested cases instead have 4, 8, 16 and 32 target rows. For those cases the first reduction change I can demonstrate is between 16 and 32. Its location depends on the tensor formats. The source also changes the window writer as soon as a second eligible run joins a joint launch. I found no proof of an incorrect write or of any historical token mismatch.

All citations below refer to the supplied sanitized snapshot. Bare runtime names are under `kernels/runtime/src/`, HIP kernel names under `kernels/hip/`, and `ffi.rs` under `control-plane/src/`. High confidence in source guards and host results. Device behavior and the historical settings remain unverified.

### Establish the effective shape first

The gateway filters finished requests, sorts by cohort, seeds drafts and submits **one anchor** per decode slot (`ffi.rs:3883-3935,3404-3440`). The runtime adds pending drafts, caps by output and context room, and allocates a shared budget (`engine.cpp:1592-1631,1773-1799`, `spec.cpp:202-215`). Deferred resolution can compact or grow the plan (`spec.cpp:1362-1425`, `forward.cpp:2699-2710`). Inspect the resulting runs, which require contiguous absolute positions starting at processed (`forward.cpp:2747-2769`).

* A K3 setting alone cannot establish M = 4 × sessions. With default adaptive limits, ordinary learned multi-session drafts cap at two and drop to zero above three active decodes. Backoff, acceptance history, explicit settings and suffix hits change this. Check proposal **and** verification (`runtime_internal.hpp:653-674,1512,1520`, `engine.cpp:1065,1083-1090,1127,1617-1630`, `spec.cpp:1163-1188`). For example, eight anchor-only sessions give M=8.
* One prefill can join a verify plan. The gateway puts it first. Ordered execution isolates its prompt tile and groups contiguous decodes separately. A nonzero tile base prevents joint attention, even if projections still see multiple decode rows (`ffi.rs:4264-4317`, `engine.cpp:1474-1501`, `runtime_internal.hpp:1911-1940`, `forward.cpp:1754-1767,2117-2133,1025-1039`). Log live rows, original rows, offset, base and actual launch M separately. Sliced projections can pad BF16 to 17 or FP8 to min(original,65) (`runtime_internal.hpp:1848-1861`, `forward.cpp:23-47`).

### Earliest operations in a pure text target pass

After embedding and expansion, the schedule enters layer 0 attention before its FFN. Engram history advances per sequence ahead of the pass but the first Engram application is layer 1. Layer 0 has no compressed source or indexer (`forward.cpp:1997-2028,2088-2116,2863-2887,1774-1788`, `runtime_internal.hpp:323-348,1769-1777`). The following assumes equal incoming states, correct collectives, unpadded full K3 runs and fixed options.

| Sessions | Actual M | HC projection with Tier 1 off | BF16 Q_A / KV | FP8 Q_A / KV | Layer 0 MLA staging, joint if multi | FP8 WO_A |
|---|---:|---|---|---|---|---|
| 1 | 4 | split | row dots | 8 waves, 1 band | 32 keys | row dots |
| 2 | 8 | split | row dots | 8 waves, 1 band | 32 keys | row dots |
| 4 | 16 | rows + finish | row dots | 8 waves, 1 band | 16 keys | row dots |
| 8 | 32 | rows + finish | WMMA | 8 waves, 2 bands | 16 keys | 8-wave tile |

1. **HC is the first arithmetic to inspect.** For M=4/8 versus 16/32, each lane visits chunks `32*split + lane + 256*j`, runs the same eight ordered FMAs, then uses descending XOR and the same eight-part tree. The launch changes at 9, with no source-level reassociation there (`runtime_ops.hip:155-219,479-521,584-592,4935-4961`, `wave.hpp:50-60`). Tier 1 can fuse replicated 24-column projection and Sinkhorn through 16. The multirow tree and Sinkhorn formulas still match (`forward.cpp:1835-1856`, `runtime_ops.hip:235-274,287-350`, `ops.hip:155-178`). The initial Q/KV input uses a separate fixed selector [1,0,0,0]. An HC-only change need not change Q/KV in this layer. Follow the mix into post-attention residual and FFN normalization (`engine.cpp:836-840`, `forward.cpp:1804-1814,1919-1941`, `runtime_ops.hip:594-630`).
2. **Check actual dtype and replication on each rank** (`loader.cpp:1748-1766,1787-1794`). A BF16 Q_A is the first demonstrated full-K3 arithmetic candidate. If Q_A is FP8, check the next BF16 projection in execution order. A KV difference can enter the layer 0 window directly if it survives normalization and packing. A Q-only difference first affects attention. Pairing requires matching ZIP status, replicated BF16 Q_A and KV, the option enabled and original ≤16. Otherwise Q_A, Q norm, Q_B, KV and packing run separately (`forward.cpp:941-993,117-127,41-71`). Raw and ZIP row dots use four FP32 chains and descending lane reduction through 16. ZIP pairing may change launch at 9 while retaining that arithmetic (`dense.hip:108-155,207-219,317-369,382-409`, `packed.hpp:43-45`). At 17+ they use ordered K16 WMMA. For raw 5120-wide Q_A or KV at M=32 the narrow tile guard fires, while ZIP uses prefill (`dense.hip:418-448,531-550,566-609,683-743,754-764`, `packed.hpp:256-267`).
3. **If Q_A, Q_B and KV are FP8**, M=2..32 uses small GEMM. Q_A/KV have 160 K groups, Q_B has 40, hence eight and four waves respectively. At 17 the extra band changes row coverage, preserving each group's wave and the final ascending partial sum (`runtime_internal.hpp:36-49`, `formats.hpp:32-36`, `linear.hip:351-406,590-616,635-650,675-678`). A genuine M=1 instead runs GEMV with 32 lanes for these widths (`linear.hip:202-219,235-260,619-633,658-661`).
4. **Window writes precede MLA.** See the separate cache checks below. At layer 0 the width is at most 128. Local heads are 16 or 24 (`math.cpp:34-49`, `loader.cpp:1789-1793`). Joint M=16 changes the key staging tile from 32 to 16. Both variants still process 64-key blocks, the same ordered QK fragments, FP32 denominator and K16 value sequence. This alone does not demonstrate a changed sum (`attention.hip:158-205,228-263,284-312,397-405`, `pages.hpp:14-17,28-37`, `forward.cpp:1393-1408`).
5. **FP8 WO_A is the first demonstrated full-K3 difference for all-FP8 attention.** After unpacking MLA, each group projects 4096 channels to 1024. For M=2..16 the grouped row kernel combines 128 block contributions across 32 lanes, then a descending XOR tree. M=8 uses shuffle instructions for the same tree. At 17..32 it distributes them across eight WMMA waves and adds partials 0 through 7 in order (`forward.cpp:1413-1426,173-189`, `linear.hip:2532-2597,2613-2659,2679-2724,2739-2743`). BF16 WO_A uses the dense path (`forward.cpp:190-214`). A WO_A-only change is downstream of the current layer's KV write. Look for persistence in later layers.

### Same-size groups, warm starts and cache boundaries

* **Fixed M and changed peers.** Hold the focal physical row and sequence slot fixed, then permute them separately. Independent dot products have no peer operand. Check the run descriptor first. Joint attention takes the maximum width over runs, derives offsets, selected/dense layout and maximum compressed groups from their positions, and checks prior layout before reuse (`runtime_internal.hpp:1800-1844`, `forward.cpp:1040-1085`). At layer 2, the compressor explicitly keeps independent row dots when short runs together exceed 16 (`forward.cpp:546-595`). A peer crossing end=256 can lift width to 256 and select prefill MLA when M>16 and local heads>16. End=1026 can lift floor(end/2) from 512 to 513 and switch the joint indexer from identity to scoring. Test against 255 and 1025 respectively, holding all other runs below the threshold. Compare the focal row's logical keys with padding removed before blaming arithmetic (`forward.cpp:794-815,994-1016`, `attention.hip:397`, `cache.hip:93-97`, `attention_prefill.hpp:23-34,226`, `pages.hpp:39-53`).
* **Fixed M and changed expert membership.** Even before layer 2, layer 0 FFN top-six selection uses row-local scores and bias. Peers change the expert job lists. Below grouped_min (default 65), for the non-native top-six dedup path without split-K, M=4 uses template 4, M=8 uses the single-job short queue, and M=16/32 uses a three-job short queue. At M=8 vary focal expert occupancy 1→2, at M=16/32 vary 3→4, and at M=32 also 16→17. These change execution paths. The explicit final summation follows each row's expert order, independent of atomic queue order. Compare IDs and route bits, then the selected expert's partial and the combined row. A queue change alone proves no value change (`forward.cpp:1435-1466,1502-1529`, `runtime_internal.hpp:1513`, `router.hpp:9-62`, `linear.hip:1910-1959,2213-2254,2260-2296,2348-2356,2370-2388,2451-2496`, `grouped.hpp:56-60`).
* **Warm prefill can differ before the first full decode.** For a 129-token text prompt with a valid 128-token live hit, the gateway submits the last token and retains total length 129. The first absolute 4096-row block is trimmed to original=1. Cold original=129, even if a physical chunk retains one row. A true singleton uses eight contiguous 320-chunk splits, 256-thread block sums and sequential final addition. The retained multirow path uses strided lanes and a tree. Test a 130-token prompt with a 128 hit as a two-row control for HC, and a hit exactly on the 4096 grid as an untrimmed control. For 128+r with 2≤r≤16, also check BF16 row dots versus cold WMMA. Prefix hits need a real matching checkpoint. Parked resume has different metadata (`ffi.rs:98-99,3629-3645,3692-3703,4476-4518`, `engine.cpp:1743-1770,2485-2491`, `prefix.cpp:700-715`, `runtime_internal.hpp:575-577,1864-1903`, `runtime_ops.hip:75-86,169-219,524-592,4935-4946`). Only a single eligible prompt can use late pruning and its first layers remain full (`schedule.cpp:34-41,67-72`).
* **Writer versus arithmetic.** Compare packed 528-byte records after KV normalization, rotation and packing (`forward.cpp:875-899`, `kernels/include/halomesh_kernels.h:262`). A solo graph requires a single eligible replicated run and uses decode update. Otherwise solo eager can stage the old window, capture and update or defer with Tier 1. Joint attention needs non-graph, base zero, multiple runs, unique slots and accepted descriptors. It journals in the gather, then writes the ring by slot, layer and position modulo 128. The Tier 1 multi-row fusion requires every count to be one and no prefix capture, excluding full K3 (`forward.cpp:1581-1591,2039-2046,1025-1039,1052-1066,1098-1126,1210-1233,1267-1285`, `runtime_internal.hpp:1197-1204,2358-2364`, `runtime_ops.hip:941-974,1181-1212,1411-1424,5251-5269,5350-5364`). These are different writers with the same intended logical destination. The function called `cache_boundary` orders dual streams and returns immediately outside the pipeline (`forward.cpp:862-873`, `runtime_internal.hpp:1725-1728`).
* **First differing persistent state.** Compare live state immediately before capture, stored checkpoint, and freshly restored state at the same logical cut. Check ordered page contents, ring, compressor pairs, Engram history and applicable draft state, excluding scratch and physical page numbers (`forward.cpp:1118-1125,1150-1158,2877-2880,2956-2964`, `prefix.cpp:744-809`). For rejection, compare the initial journal, writes and post-rollback state against a reference retaining the same valid rows. Start a four-row run at 126 so it wraps, vary valid rows 1..4 and repeat away from wrap. The runtime restores rejected ring cells, restores and rebuilds compression state, rolls back page ownership and repairs history (`forward.cpp:2770-2786,3175-3214`, `runtime_internal.hpp:1661-1666`). A rejected row difference matters only if it survives into consumed state.

### Minimal discriminating capture for a future authorized development-device test

1. Freeze synthetic inputs, actual plan after resolution, run counts, positions, row mapping, original/launch sizes, layer, rank, build, dtype/ZIP/replication, graph and fusion paths. Repeat identical trials first. A variable first difference on identical trials needs a state or ordering investigation. A stable difference only across a threshold supports dispatch dependence.
2. Keep comparisons local. Record equality bits and first unequal scalar index/bit pair for only the focal row at each boundary. Use a direct byte comparison to confirm any digest-based screening. Start with incoming logical state, expanded embedding, HC mix, normalized input, Q_A before norm, Q_B, KV before norm, packed KV, visible key order, packed MLA, WO_A and post-attention residual. Then inspect FFN and next layer. Preserve both HC and Q/KV branches. A later match can erase an earlier difference.
3. At fixed M=32, compare eight runs of four with only peer content changed, then with a controlled peer length change. Independently replay the exact same synthetic projection input with both reduction orders at the same physical shape in an isolated test harness. Require the production-side value to match its order, and changing only the order to reproduce the other value. If equal packed bytes first differ in the destination, inspect writer, journal and indices. If equal saved state first differs after restore, inspect restore. If restored state matches and the next operation changes order, inspect shape. If all target states agree, move to head input, top two values and tie-broken winner. No greedy causality without a changed selected ID.

## CPU witness and checks

From this directory, set `ref` to the supplied sanitized reference-wave8 directory. These commands use the archived host helpers in `formats.hpp`. No engine launch is needed.

```sh
export TMPDIR="$PWD"
taskset -c 12 c++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -I"$ref/kernels/hip" repro.cpp -o repro
taskset -c 12 ./repro
rm repro
```

The exact fixture contributions are 1, −1 and 2⁻²⁵. FP32 round-to-nearest loses the last term when added to 1 first. Sequential cancellation leaves it intact. The same-path control compares 4, 8 and 16. Replacing only the tail with 2⁻⁸ must give BF16 0x3b80 or the exact FP32 equivalent on every path. Omitting both large-M branches failed the M=17 Q_A assertion. Using the grouped threshold for ordinary FP8 failed at M=2. GCC at O2 and Clang at O3 agreed after implementing the distinct paths.

* HC uses the raw dot before reciprocal RMS. With all-one expanded input the sum of squares is exactly 20480. Nonzero weights are at chunk starts 0, 320, 640, giving contiguous splits 0,1,2 or strided splits 0,2,4. Unused FMAs add zero. This isolates the tree without approximating device reciprocal square root or Sinkhorn.
* Dense uses unpaired raw BF16 column zero, 5120 ones and three coefficients at offsets 0,16,32. Small M places these in lanes 0,2,4. The K16 model has one nonzero per active fragment with exact partials 1,0,2⁻²⁵. It assumes exact representable WMMA results for these sparse fragments only.
* FP8 uses column zero, no stagger offset, one unit activation per active 32-channel block, E4M3 weights +1,−1,+1 and UE8M0 codes 127,127,102. The activation becomes 256 with scale 1/256. Each block product is exact under the same sparse assumption. The host reproduces the outer FP32 reductions and BF16 storage. See `formats.hpp:61-76,172-195`, `linear.hip:63-79,149-164,179-196,1075-1094`, `common.hpp:44-52`. This is a projection-level counterexample, with no general emulation of device matrix arithmetic.

Observed output, both runs exited zero. The four requested full-K3 sizes and both sides of the transient 16/17 and 1/2 boundaries are covered. No real inputs, GPU tests, end-to-end parity tests or performance measurements were used.

```text
M=4  BF16 Q_A=0000  FP8 WO_A->BF16=0000
M=8  BF16 Q_A=0000  FP8 WO_A->BF16=0000
M=16  BF16 Q_A=0000  FP8 WO_A->BF16=0000
M=17  BF16 Q_A=3300  FP8 WO_A->BF16=3300
M=32  BF16 Q_A=3300  FP8 WO_A->BF16=3300
M=1  FP8 Q_A->BF16=0000
M=2  FP8 Q_A->BF16=3300
M=4  FP8 Q_A->BF16=3300
M=8  FP8 Q_A->BF16=3300
M=16  FP8 Q_A->BF16=3300
M=17  FP8 Q_A->BF16=3300
M=32  FP8 Q_A->BF16=3300
original=1  HC dot=33000000
original=2  HC dot=00000000
original=4  HC dot=00000000
original=8  HC dot=00000000
original=16  HC dot=00000000
original=32  HC dot=00000000
original=129  HC dot=00000000
```
