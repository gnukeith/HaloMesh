# Q03 REPORT - statically indexed chain accumulators

Lane work/q03 only. CPU core 11, one job, 750 MiB cap. No HIP, no cross-compile,
no hardware, no network, no further agents, no commits.

## 1. Result

A 211-line `-p1` delta against `pinned/q02/candidate` that removes every
runtime subscript of `result` and `chain` inside `grouped_tile`. The q02
pairing is untouched: `grouped_chain` stays 2, `grouped_schedule` still
stamps chain heads, and the padded path still stages one weight panel per K
step for a pair of same-expert tiles, including the hot 4096-row Rows=64 shape.

Verified on CPU: behaviour is bitwise identical to the q02 candidate, and the
unchanged cycle/q02 test output is byte-identical.

**Not verified:** that the cross-compiled gfx1151 object reports 0 scratch.
Only the coordinator can run that. Section 6 states the falsifiable prediction
and the one variant that may fail it.

## 2. The defect and the change

Q02 indexes `Acc result[Chain][projections][columns]` and
`ExpertTile chain[Chain]` with `c` from
`for (unsigned c = 0; c < length; ++c)`. `length` is a runtime 1 or 2, so no
pass can fold the subscript and the allocas stay in memory. cycle/q02 measured
8 of 28 `grouped_project` variants with 48-320 B private scratch, 0 reported
VGPR/SGPR spills, and `scratch_store_b128` in the linked image, which failed
the audit.

The byte count matches the mechanism exactly for the hot routed case
`<true,false,64u,padded,2u>`: `result[2][2][2]` = 8 Acc = 64 dwords plus
`chain[2]` = 8 dwords = 72 dwords = 288 B, the reported figure.

The delta adds one 8-line helper and visits chain entries through a compile-time
index:

```cpp
template <unsigned At, unsigned Chain, class Body>
__device__ __forceinline__ void chain_visit(unsigned length, Body &body) {
    if constexpr (At < Chain) {
        if (At < length) body.template operator()<At>();
        chain_visit<At + 1, Chain, Body>(length, body);
    }
}
```

Four call sites use it: the chain fill (`stage_chain`), the K loop
(`tile_body<C>(z)`), the `narrow || split_first` epilogue
(`narrow_epilogue<C>()`) and the general epilogue (`epilogue<C>()`).
`load_activations` now takes `const ExpertTile &` instead of an index, so it
no longer touches the metadata array. 48 lines added, 36 removed, one file.

## 3. Evidence

### 3.1 Source control (discriminating)

`q03_test.cpp` isolates `grouped_tile` from both files and classifies every
bracket level of every `result[` / `chain[` subscript as literal, compile-time
constant, full-unroll induction variable, or runtime. An identifier counts as
static only if every loop declaring it in the function is a `#pragma unroll`
loop with a compile-time bound, which is what makes the control use-site safe.

```
  q02  literal=21  constant=6   unrolled=15  runtime=22  first=result[c] @1
  q03  literal=21  constant=26  unrolled=15  runtime=0
```

The control fails on the q02 candidate and passes on the delta, so it
discriminates. It also asserts, on the patched file: the required delta
structure is present; no runtime chain loop survives; the shared-fetch guard
`if (C + 1 == length && z + depth < blocks)` appears exactly twice, once per
weight-phase branch; `grouped_chain = 2`, `grouped_schedule<grouped_chain>`,
the `Layout == Panel::padded ? grouped_chain : 1` dispatch and the chain-head
claim `s.tiles[blockIdx.y].head == blockIdx.y` are all still there and
`grouped_chain = 1` appears nowhere; the include list is unchanged; and the
text before and after the delta region is byte-identical to the q02 candidate.

### 3.2 Behaviour-preserving token multiset

Inside `grouped_tile` the counts of `sync_lds()`, `reject(err)`, `store(`,
`finish_hidden(`, `round_e4m3(`, `activation_scale(`, `mx_group_scale(`,
`maximum<16>`, `__shared__`, `__builtin_amdgcn_sched_barrier`, `isfinite(`,
`load<Eight>`, `load<float4>`, `fetch_plane(`, `fetch_panel(`,
`stage_plane(`, `stage_activations(`, `load_activations(`, `grouped_dot<`,
`grouped_columns2<`, `fabsf(`, `fmaxf(`, `p.jobs[`, `p.routes[`,
`chain_length(`, `expert<Shared>(`, `return;` and `continue;` are identical
between q02 and q03. No token diff was printed. Arithmetic, rounding, error
paths, barrier sites, LDS declarations and every valid branch and partial-tail
guard are textually unchanged.

### 3.3 CPU differential (three arms, bitwise)

One emulated CTA per tile / chain head, three nests: the shipped pre-q02 nest,
the q02 runtime-chain nest, and the q03 nest written with the same
`chain_visit` template expansion the delta uses. Shapes: m = 65, 128, 1025,
2049 and 4096; uniform and zipf routes plus constructed tails
(`tile_rows+1`, `2*tile_rows`, `2*tile_rows+1`, `3*tile_rows`,
`tile_rows`, `tile_rows-1`, 1); chain = 1, 2, 3, 4; w13 and w2.

```
  4096-row chunk (48 exp)  w13  m=4096 chain=2 tiles=560 fetch 152/98/98  barrier 228/282/282  stage 152/152  orig==q02 yes q02==q03 yes
  4096-row zipf (48 exp)   w13  m=4096 chain=2 tiles=653 fetch 626/330/330 barrier 939/1235/1235 stage 626/626 orig==q02 yes q02==q03 yes
```

Every case: original == q02 and q02 == q03 bitwise on `mid` (w13) or `out`
(w2), and q02 and q03 agree exactly on fetch, barrier and LDS staging counts.

Negative control: moving the next-panel fetch to the first tile of a chain
instead of the last changes the output (`identical=no`, `wrong_panel=1`), so
the differential and the staging checks both discriminate.

### 3.4 Alias / lifetime

No alias or lifetime counterexample exists in the delta. The probe tags each
staging buffer with its last writer and with every reader since the last
barrier, then flags a write that lands while a foreign owner still reads, and a
read of a buffer owned by another (tile, K step). Run over the weights,
activation and `peaks` buffers for real chains:

```
  uniform chain=2  m=4096 rows=64 heads=385 paired=178
      q03 barriers               alias=0      lifetime=0
      body barrier dropped       alias=0      lifetime=1126   activations overwritten by 64000192 while 0 still reads
      epilogue barrier dropped   alias=0      lifetime=178    peaks overwritten by 64 while 0 still reads
```

Zero violations under the delta's barrier placement; both deliberately removed
barriers fire, so the probe discriminates. The `peaks` reuse across chained
tiles is safe because `if (C) sync_lds()` still separates the previous tile's
reads from the next tile's writes, and `length` is CTA-uniform so every
barrier stays collectively reached.

### 3.5 Unchanged tests

cycle/q02/q02_test.cpp was compiled and run unmodified against the patched
headers. `grouped.hpp` is byte-identical to the pinned q02 candidate, so the
test binds to exactly the same `expert_rows`, `expert_tile`, `chain_head`,
`chain_length`, `tile_limit`, `tile_capacity` and `valid_span`.

```
c5c78ae4b823c013ee6a82229e0b456be44a250d646bf7530f9892b52f362dec  base_quick.out
c5c78ae4b823c013ee6a82229e0b456be44a250d646bf7530f9892b52f362dec  q02_patched_quick.out
```

### 3.6 Host-target promotion mechanism (proxy, not gfx1151)

`sroa_probe.cpp` mirrors `Acc result[2][2][2]` inside a K loop with a runtime
trip count, once indexed by a runtime loop variable and once by a template
parameter, and `sroa_probe.sh` compiles it to LLVM IR with clang 23.1.8 -O2:

```
function,accumulator_alloca
@_Z13runtime_indexjjPKfPf,1
@_Z12static_indexjjPKfPf,0
```

The runtime-index arm keeps `alloca [2 x [2 x [2 x <8 x float>]]]` plus a
256-byte `llvm.memset`; the template-index arm has no alloca at all. This
supports the promotion mechanism on a host target only. It is not evidence
about the AMDGPU register allocator.

## 4. Cost accounting, no speed claim

The delta changes no launch, no fetch and no barrier. It cannot change the
weight traffic that q02 was after. What it removes is the scratch tax and the
audit failure. Nothing here was timed, so no speed number is claimed.

Logical counts at the hot shape (m = 4096, Rows = 64, chain = 2, from
`q03_full.out`):

| shape | panel fetches orig -> chained | barriers orig -> chained | LDS stagings |
|---|---|---|---|
| uniform, 48 experts, w13 | 152 -> 98 | 228 -> 282 | 152 |
| zipf, 48 experts, w13 | 626 -> 330 | 939 -> 1235 | 626 |
| uniform, 48 experts, w2 | 76 -> 49 | 76 -> 130 | 76 |

Chaining removes 35-47 % of the panel fetches and adds one barrier per extra
tile per K step. Stagings are unchanged by the delta: q02 re-stages the same
weight panel for the second tile of a chain, which is redundant LDS traffic and
an obvious next lever, but it is not in this delta.

## 5. Unchanged q02 observation worth flagging

Six paired variants carry 8192 B more LDS than their chain=1 counterparts
(`!Shared`, Rows 32 or 64, `Panel::padded`, chain 2). Cause not identified;
the delta does not touch any `__shared__` declaration. Resident groups at a
128 KiB WGP are unchanged in every case (3->3, 2->2, 4->4, 7->7), so it costs
no occupancy today. See `table.py` output.

## 6. Falsifiable prediction and the one real risk

Prediction: with the delta, all 28 `grouped_project` variants report
`scratch 0`, `register_spill 0`, `max scratch bytes 0`, and no
`scratch_store_b128` in the linked image. Refuted by any nonzero scratch, any
spill count, or any variant above 256 architected VGPRs.

The risk is register pressure, not correctness. Promoting `result` and
`chain` into VGPRs raises the count of exactly the 8 variants that hid them in
scratch. Naive prediction `vgprs_paired + scratch_B/4`:

| variant | scratch B | VGPR now | predicted | groups base -> paired |
|---|---|---|---|---|
| `<true,false,64u,padded,2u>` (hot routed w13) | 288 | 147 | 219 | 3 -> 3 |
| `<true,true,64u,padded,2u>` (hot shared w13) | 320 | 153 | 233 | 4 -> 4 |
| `<false,true,64u,padded,2u>` (hot shared w2) | 48 | 144 | 156 | 7 -> 7 |
| `<false,false,64u,padded,2u>` (hot routed w2) | 0 | 151 | 151 | 3 -> 3 |
| `<true,false,16u,padded,2u>` | 48 | 221 | 233 | 3 -> 3 |
| `<true,false,16u,padded,2u,U2>` | 48 | 247 | **259** | 3 -> 3 |
| `<false,false,16u,padded,2u>` | 48 | 183 | 195 | 3 -> 3 |
| `<false,false,16u,padded,2u,U2>` | 48 | 202 | 214 | 3 -> 3 |

Every hot-shape variant stays under 256, and with 256 threads a 129..256 VGPR
kernel is already one group per SIMD32, so there is no occupancy cost up to 256.
`<true,false,16u,padded,2u,U2>` predicts 259 and could therefore produce a real
`vgpr_spill_count` plus scratch, which is a worse audit failure than today's.
Counter-evidence that the limit is not hard at 252: `<true,false,32u,padded,2u,U2>`
already ships at 252 VGPRs with 0 scratch and 0 spills. The prediction is
arithmetic on q02's own CSV, not a measurement.

Cost of failure: one audit round and a relabel, no correctness exposure, because
the differential is bitwise independent of register allocation.

## 7. Fallback experiment, only if the U2 16-row variant spills

Make the reduction explicit in source rather than hidden:
`constexpr unsigned chain = Layout == Panel::padded && Rows >= 32 ? grouped_chain : 1;`
This keeps one fetch per K step for the hot 4096-row Rows=64 shape and states
the narrowing where a reader can see it. It is a separate decision for the
coordinator and is deliberately not in this delta.

## 8. Assumptions

1. SROA promotes an alloca whose every GEP index is a constant. Base already
   proves it for the unrolled `q`/`j`/`b` indices; `sroa_probe` shows it on a
   host target.
2. Inlining a templated device lambda at two constant indices gives two
   independent constant-index accesses. The file already relies on this for
   `phase.template operator()<0>()` / `<1>()`.
3. hipcc accepts a `__shared__` array captured by reference in a `[&]` device
   lambda. The q02 candidate already does this for `a` and `weights` inside
   `stage_activations` / `stage_plane`, and it cross-compiled.
4. `length` is CTA-uniform, so `if (At < length)` is a uniform branch.
5. `chain_visit` is not runtime recursion: `if constexpr` makes it a finite
   chain of distinct instantiations, 2 for Chain=1 and 3 for Chain=2.

One defect was found and fixed during this work: the first draft passed a
prvalue lambda to `chain_visit`'s `Body &`, which does not compile. The host
replica caught it before the coordinator's cross-compile. The chain fill now
uses a named `stage_chain` lambda.

## 9. Next smallest implementation

Skip the redundant weight re-staging for the second tile of a chain: the panel
for the current K step is still in LDS behind the `if (z || C) sync_lds()`
barrier, so `stage_plane` need not run again for `C > 0`. That removes LDS
writes and one barrier per paired tile per K step without touching global
traffic. It needs its own differential plus an LDS-lifetime probe run, because
it is the one change that would make the probe earn its keep.

## 10. Reproduce

```
cd work/q03 && ./run.sh          # or ./run.sh quick
```

Steps: apply `q03.patch` with `patch -p1` into a copy of
`pinned/q02/candidate`; build and run the unchanged `q02ref/q02_test.cpp`
against the patched headers; build and run `q03_test.cpp` with
`candidate/hip/linear.hip orig/hip/linear.hip`; run `sroa_probe.sh`; run
`table.py`. All on `taskset -c 11`, one job, `ulimit -f 16384`,
`ulimit -v 768000`.

Observed: `q03_full.out` `failures=0`, 153688 kB max RSS, 7.64 s;
`q02_patched_quick.out` `failures=0`, 54416 kB max RSS, 2.11 s.

Checksums:

```
d3e97dddcefeeecd098f48a0cf7410afde7f328bfd0438e5627548661b880db4  q03.patch
bc440994551542a20756a1a0609793064632f9e4b6b63fc9ea8f4108fbd06861  q03_test.cpp
60f215ca36a71eda543d9a9f1ed0442043a120bcf4229dfd62205638eec21359  sroa_probe.cpp
0bfb7ec8677809e7e77916ca3101385c52d8a69fa49b449ed1e28da0b19d1504  PLAN.md
f4eba58fcd5390b6227389bae27ed5349cab7b8d809d4f6c172ab2e7c9073b51  q03_full.out
c5c78ae4b823c013ee6a82229e0b456be44a250d646bf7530f9892b52f362dec  q02_patched_quick.out
```

## 11. Artifacts, relative to work/q03

- `q03.patch` - the delta, applies with `patch -p1` to `pinned/q02/candidate`
- `candidate/` - private scratch copy of the candidate with the delta applied
- `orig/` - pristine `hip/` and `include/` from the pinned candidate
- `q02ref/` - read-only copy of cycle/q02
- `q03_test.cpp` - differential, alias/lifetime probe, source controls
- `sroa_probe.cpp`, `sroa_probe.sh` - host-target promotion mechanism check
- `table.py` - VGPR / LDS table from the q02 audit CSVs
- `run.sh` - rebuild and rerun everything
- `PLAN.md`, `q03_full.out`, `q03_quick.out`, `q02_patched_quick.out`,
  `base_quick.out`, `*.err`

## 12. Blockers and dissent

No blocker for the coordinator's cross-compile. Two things I could not settle
here and will not claim:

- Whether the 8 variants actually reach 0 scratch on gfx1151. The source-level
  argument and the host proxy both point that way; neither is the target
  compiler.
- Whether the +8192 B LDS in six paired variants is a compiler artifact or a
  real q02 regression. It predates this delta and costs no occupancy at
  128 KiB, but it is unexplained.
