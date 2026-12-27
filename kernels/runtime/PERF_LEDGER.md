# Runtime performance ledger

## 2026-12-23 · V14 candidate on 34e4d88dd278

The runtime was untracked at the start. Comparisons use a snapshot of the incoming runtime sources. The release library SHA-256 is `35f5d4092a359a89b01357ce34eda1a05316ca373fdad8c491a03972dac1df89`.

**Verdict — awaiting target validation.** The build host has no gfx1151 device and this task excludes cluster access. There were zero target runs. Throughput, latency, percentage of the hardware ceiling, acceptance and the performance gate remain unmeasured. The reported `reason_sqrt2` divergence has no confirmed cause yet.

### Changes and costs to measure

- DFly2 now retains rotated BF16 windows for the three paired layers and commits accepted rows only. The window storage for 64 sequences, 64 prefix checkpoints and 4,096 staged rows adds 60 MiB per rank. Draft attention uses wave reductions with BF16 output and FP32 rank partials before rounding. This removes a lossy FP8 output conversion but could cost time versus packed target attention. Beyond the BF16 global page cap, DFly2 still reads packed global latents. The shortlist is approximate. Use `HALOMESH_DFLY_FULL_HEAD=1` to isolate its effect.
- A single decode slot with 1, 6, 8, 12 or 16 rows ending within 512 tokens can replay 80 device segments. The first pass warms the kernels. Subsequent passes instantiate graphs per shape and transport slot as needed. Fixed bounds can add masked attention work, and the graph path allocates one scratch KV page. Compare `HALOMESH_HIP_GRAPHS=0` and `1` after warmup.
- DSpark batches the anchor and noise rows for each sequence in one three-layer pass, up to 80 rows for 16 sequences. Each Markov decision still depends on the prior token. DFly2 corrections remain per sequence. Compare `HALOMESH_BATCH_SPEC_ADAPTIVE=0` and `1` against plain decode on both independent and shared prompts. Both new switches default to 1.
- Mixed batches share the target pass. Up to 128 rows can verify drafts, including one prefill slice. When the prefill and decode anchors already fill that budget, decode uses zero drafts and increments `mixed_plain_steps`. The persistent Engram reader reuses two sets of buffers. First-use sampling allocations and graph instantiation are outside the scope of the worker allocation check.

### Checks

The gfx1151 Release build and host ASan/UBSan suite use the real tokenizer, target manifests, DFly2 shards and golden fixture. Host checks include all 54 router IDs and BF16 route weights, rollback, mixed plans, adaptive depth, graph geometry and 1,000 worker requests. The host sanitizer build uses GCC instrumentation and the installed Clang sanitizer runtime. The public headers and all 13 C exports match the incoming snapshot. The C step structure is 3,576 bytes. All 80 runtime kernels use wave32 with zero reported register spills, private bytes or FP64 instructions.

The opt-in `HALOMESH_TEST_GPU=1` tests compile. They exercise individual device kernels and graph replay against fixed inputs. End-to-end distributed drafting, greedy token parity and live graph replay still require target execution. Compare the same prompts and weights on all ranks and require identical greedy output before measuring at least five interleaved runs per setting. Include cold graph cost separately.

### Scanner review

The seven source and test files produced 105 findings in `perf_redflag_scan.py`, 10 in `ml_redflag_scan.py` and zero in `find_litter.py`. Both red-flag scanners return a nonzero status for review items.

- **Justified, 28 high performance findings.** The 23 blocking copies cover 18 device test transfers and five startup or sequence initializations. Four waits protect teardown, vision broadcast, pick readback and image routing. The sleep belongs to the heartbeat thread.
- **Justified, 76 performance checks.** The 24 allocations cover setup, teardown, the explicit allocator API and tests. Ten locks protect API and fabric ownership. The 18 log sites report errors or test results. Nine atomic sites coordinate workers, error signaling and shortlist counters. Fourteen barriers order shared reductions and radix selection. One coherent allocation maps the RDMA pool.
- **False positive, one performance check.** The memory placement comment warns against uncached storage for the device error word.
- **Change-only review.** Of 35 performance hits, 14 blocking copies and two allocations are test-only. Two atomics publish worker jobs and completion. The existing shortlist increment now bounds its write, and one barrier protects the final count check. The 15 removed-fast-path matches are false positives from moving Engram ownership to the engine, initializing the selector once and batching metadata and KV gather.
- **ML review.** Seven seed matches are serialization, RNG plumbing or tests. One nonfinite check protects normalization. The radix threshold is a false positive. The only new match is the device comparison helper. It defaults to exact equality and uses relative L2 tolerance 0.002 for CPU versus GPU attention reductions. Existing tolerances are unchanged.

## 2026-12-23 · V15 runtime candidate on 34e4d88dd278

The runtime sources were untracked. The incoming library SHA-256 was `bf297e0116b54cd6d3d44354563456f10e2229fc08079a1099ddefc8b5854ac7`. The clean Release candidate in `build_v15/` is `ded53ad0c0bd5a9ef018a2d399303411960cd26adcd8e839188e0e98d11096a6`, linked against the existing kernel archive `14bd2b726841fe04289d312861e15b26d308ac2b3a3fa6c464d2d0b37d46d18c`.

**Pending target qualification.** This build host has no gfx1151 device. No cluster runs were authorized. There are zero candidate speed samples, so greedy parity, speed regressions, ceiling utilization and the performance gate remain open. A bandwidth estimate for HC post at 4,096 rows is 80 passes × 4,096 × 5,120 × 9 BF16 transfers, or 30.2 GB. At 243.6 GB/s this alone takes 124 ms if it all reaches DRAM. Cache reuse affects that estimate.

- HC projection shares the weights across eight rows for 9–64 inputs and 32 rows above that. It reuses FP32 scratch and preserves the eight wave sums. The second launch and extra partial writes need timing. HC post uses five 128-bit input loads and four 128-bit stores per eight channels. Compression pairs run in parallel. Page table copies stop at the last token page and eight heads share a workgroup.
- Attention shares a KV union and one MLA launch across slots when the union fits. Wider unions retain per-run attention. Compressor projections combine adjacent small runs up to 16 rows because larger GEMMs switch accumulation order. Larger individual prefill runs keep their original dispatch. Verify mixed batches, prefix capture and speculative rollback.
- Engram uses the prefill worker for multiple chunks when ping-pong is enabled. The default split threshold is inclusive at 1,024 rows. Compare `HALOMESH_PREFILL_PINGPONG=0/1` and thresholds 1,024 and 4,096. A threshold of 4,096 now includes that size.
- Compare `HALOMESH_GPU_SPIN_SYNC=0/1` with RDMA zero-copy enabled. The default is 1. The host polls a system-scope completion sequence for small reductions and argument readbacks for up to 20 ms before calling HIP stream synchronization. Check timeout counts and CPU cost under load.
- The slot limit follows the 64-slot ABI. The DSpark KV arena grows by 320 KiB. With adaptive drafting, the two- and three-slot limits are three and two drafts. Four to seven slots can use one draft above the acceptance threshold. A fully accepted one-draft step cannot measure acceptance above two, so it no longer lowers a higher average. At eight or more slots only suffix matches propose drafts. Compare adaptive on and off with and without suffix matches.

### Verification and scan review

The Release and host sanitizer commands use `HALOMESH_TEST_TOKENIZER_PATH`, `HALOMESH_TEST_MODEL_DIR`, `HALOMESH_TEST_DFLY2_DIR` and `HALOMESH_TEST_DFLY2_ORACLE`. The unrelated image fixture was unset. The host lacks the GCC sanitizer runtime. The sanitizer build uses GCC instrumentation and links the installed Clang libraries, including the C++ vptr runtime.

```sh
cmake -B build_v15 -DTARGET_GPU_ARCH=gfx1151 -DCMAKE_BUILD_TYPE=Release
cmake --build build_v15 --clean-first -j10
ctest --test-dir build_v15 --output-on-failure
cmake -B build_v15/asan -DTARGET_GPU_ARCH=gfx1151 -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS_DEBUG="-O1 -g1 -fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=vptr \
  -DCMAKE_CXX_LINK_EXECUTABLE='clang++ <FLAGS> <CMAKE_CXX_LINK_FLAGS> <LINK_FLAGS> <OBJECTS> -o <TARGET> <LINK_LIBRARIES>'
cmake --build build_v15/asan -j6 --target test_runtime
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 ctest --test-dir build_v15/asan --output-on-failure
```

The Release library has the same 13 C exports. A separate C probe measured 3,576 bytes for the step batch. ROCm LLVM inspection of the embedded gfx1151 image in `runtime_ops.o` found 86 wave32 kernels, zero SGPR or VGPR spills, zero private bytes and no FP64 instructions. The opt-in GPU tests compile. They use a local reduction in place of network peers for the attention and Engram comparisons. On target, run the prebuilt tests with `HALOMESH_TEST_GPU=1` and the four fixtures. Require exact distributed greedy output on identical prompts before timing interleaved runs on prefill, single-user draft verification and 1–64 decode slots.

The scans covered the eight changed source, test and build files. The performance scanner reported 126 matches. Four debug-build flags are false positives for strict math options and one memory match is a comment. The other matches are justified by the following uses, pending hardware measurements.

- 30 blocking copies cover 21 test transfers, five initializations and four broadcast, sampling or device-error transfers. Nine host waits cover producer timeouts or opt-out, event ownership, broadcast, sampling, error checks, teardown and image work. The sleep is the existing heartbeat.
- 25 allocations or frees are for setup, teardown, explicit allocation calls and tests. Ten locks protect step and fabric ownership. Nineteen prints report errors or test results.
- Nine atomic sites coordinate workers, errors and selection. Fifteen barriers protect reductions, shared data, selection and completion publication. Three coherent allocations cover the RDMA mapping, readback staging and its test.
- The ML scanner reported ten unchanged matches. Seven concern RNG inputs or serialization, one protects normalization, one is a radix threshold and one is the existing comparison helper. No tolerance was relaxed. The litter scanner reported zero candidates.

Final fixture runs passed 1/1 in Release (7.41 s) and 1/1 with host ASan/UBSan (43.68 s). These are test durations only.

## 2026-12-24 · V16 candidate on 87d70e1548db

**Host checks passed. Target qualification remains open.** The build machine exposes gfx1201 and gfx1036. There were zero gfx1151 or cluster runs. No speed, regression, acceptance or utilization estimate follows from these test times.

### Build and correctness

The clean gfx1151 Release build used `-O3 -DNDEBUG -Wall -Wextra -Werror` with `HALOMESH_KERNEL_ARCHIVE` and `HALOMESH_TRANSPORT_ARCHIVE` pointing at the two V16b archives. The staged library SHA-256 is `2a2d672096163bebf1fd1d1c59de71a4217c935711d897c426620e4c3b97b23b`. The test executable SHA-256 is `33e7997880cbd9d346033273e7c57cb3f139dcd9cb71947a2f18ed981cef6554`.

- Release passed 1/1 in 16.99 s. Host ASan/UBSan with leak detection passed 1/1 in 51.05 s using GCC instrumentation and Clang's sanitizer runtime. Both runs used the native manifests, ZIP3-U2 shards, ZIP3 B6 drafter, golden DFly2 fixture, tokenizer and JPEG. The two reported transport errors are injected failure cases.
- A C11 probe measured 13,560 bytes per batch and confirmed engine/runtime ABI 3 and manifest ABI 2. The 15 dynamic definitions match `runtime.map`. All three binaries resolved their symbols. The linked ISA audit found 699 wave32 kernels in seven images in each of the library and test runner, with zero VGPR/SGPR spills, private scratch and FP64 instructions.
- Host checks cover the YOCO dependency schedule, prefix resumption, 64-row seed blocks, 256-slot plans, journal rollback across four ring wraps, 2,000 one-hot sampling seeds, all 85 graph fault positions at five shapes, and 1,000 dispatches of the second compute thread. The fixture checks compare packed and unpacked expert output bitwise on the CPU. Device replay, distributed logits, token and checkpoint equality remain unverified.
- The two-lane prefill uses a reusable host thread, causal layer events and alternating collective submissions. Candidate indexing retains the compact selector because the maxima API accepts only dense keys. Dense query batches tile to fit the 128 MiB logit arena, selection scratch and page-table staging. The LM head uses balanced chunks of at most 256 rows.
- The original greedy weighting could tie a model proposal with a suffix. The allocator now ranks suffixes by match length and model drafts by observed acceptance. The mixed 256-slot test retains anchors for opted-out requests. With 256 anchors the allocator can issue up to 320 trained draft rows before verification. The 512-token deterministic path stores IDs without a dense proposal distribution.
- A full group of 16 greedy DFly2 picks previously needed two 96-byte messages per depth. One message now carries 16 exact FP32 scores and 16 shard-local indices. Tests check one-ULP differences, tied scores, both link orders on all ranks, malformed records and global token agreement. The group width participates in rank startup negotiation.

### Requested workspace bytes per rank

These are allocation requests from the same layout function used to bind the arena. HMU2, mapped RDMA, GPU spin sync and a graph scratch page are enabled. The hardware CP graph is off. Totals include a four-byte device error word. The KV allocations are 233,422,080 bytes at 2,048 pages and 4,295,011,840 bytes at a 4 GiB pool budget, including the extra page.

| Drafter | Compute lanes | Device arena | Pinned and mapped | Expert descriptors | Total at 2,048 pages | Total at 4 GiB KV |
|---|---:|---:|---:|---:|---:|---:|
| DSpark | 1 | 3,980,610,560 | 83,793,792 | 3,024,912 | 4,300,851,348 | 8,362,441,108 |
| DSpark | 2 | 4,256,218,112 | 94,283,648 | 3,024,912 | 4,586,948,756 | 8,648,538,516 |
| DFly2 | 1 | 4,031,335,424 | 83,793,792 | 2,969,472 | 4,351,520,772 | 8,413,110,532 |
| DFly2 | 2 | 4,306,942,976 | 94,283,648 | 2,969,472 | 4,637,618,180 | 8,699,207,940 |

The second lane adds 275,607,552 arena bytes and 10,489,856 mapped bytes. The 298,584,576-byte grouped MoE region is split across lanes. Hardware CP adds 2,008 bytes in 251 signal allocations and 1,360 mapped descriptor bytes before allocator overhead. DFly2 retains 2,048 global BF16 pages in the arena.

The following sizes are separate from the workspace. Tier 1 is a budget of 384 bytes per row across both readers. The example hot budgets are 10, 13 and 13 GiB, each reserving 256 MiB before cache sizing. All three manifests select the Layer 1 three-gram family.

| Rank | DSpark model | DFly2 model | Gathered vision | Tier 0 | Tier 1 budget | Tier 1 rows per layer |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 99,342,090,240 | 99,698,606,080 | 971,782,144 | 8,704,136,000 | 1,764,846,336 | 2,297,977 |
| 1 | 99,352,576,000 | 99,730,063,360 | 30,720 | 13,056,203,728 | 634,003,968 | 825,526 |
| 2 | 99,344,187,392 | 99,730,063,360 | 30,720 | 13,056,218,960 | 633,988,608 | 825,506 |

The default RDMA data pools request another 2,684,354,560 bytes per rank plus 303,104 control bytes. Driver allocations, graph instances, allocator rounding, pageable state, sampled model proposal distributions, transient image scratch and OS memory are outside the workspace table. These figures do not measure peak RSS.

The native DSpark tables bind 47,232 routed HMU2 scales per rank with zero side-arena bytes. Rank 0 has 44,549 plain and 2,683 exception-bearing matrices. Its 5,803,868,160 logical scale bytes occupy 1,472,088,828 bytes. The 195 small dense tensors expand to 1,240,064 bytes on rank 0 and 1,244,160 bytes on ranks 1 and 2. All six Engram files passed 8,192-row and 3,975-row progressive reads against independent file reads.

### Scanner review

Whole-file scans of the 19 changed and new files, including this ledger, yielded 201 performance and 26 ML matches. Both red-flag scripts return 1 for review items. The cleanup scanner found zero candidates.

- **Performance, 192 justified.** Of 33 blocking copies, 25 are tests, six initialize descriptors, biases or sequences, one reads the device error and one uploads image patches. Twelve waits cover four serial transport or error checks, two teardown waits, two vision operations, the embedding handoff before split compute and three device tests. Two timing matches cover heartbeat sleep and a test yield.
- The 39 logs report failures or test outcomes. The 44 allocations and frees belong to setup, teardown, explicit buffer calls, vision scratch and tests. Thirteen memory matches cover mapped buffers, signal storage, registered weights and device tests. Fifteen atomic matches publish worker state, failures and selection results. Eighteen lock matches protect engine state, fabric ownership and deterministic lane order. Sixteen barriers order reductions, shared-memory work, flags and selection.
- **Performance, nine false positives.** Four strict floating-point flags and three historical sanitizer commands in this ledger matched debug builds. A comment warns against coherent error storage. The parity runner's default verification length selects plain decode while keeping all comparisons enabled.
- **ML, 17 justified.** Nine seed matches are RNG inputs, wire fields and deterministic tests. Seven finite-value checks reject invalid data or assert valid results. The existing oracle comparison helper defaults to exact equality. No tolerance changed.
- **ML, nine false positives.** The external draft seed is a token list. Three target sampling calls and three row or event limits matched dataset subsetting. A loader accumulator and a radix threshold matched tolerance changes.

### Target gate

Use the prebuilt `runtime_tests` with `HALOMESH_TEST_GPU=1` and the fixtures for device comparisons. With the normal rank configuration and `HALOMESH_PREFILL_PINGPONG=1`, `runtime_tests --fabric-parity` compares cold and resumed prompts, eager and graph execution, and single versus grouped DFly2 proposals. Run on all ranks with matching switches. Repeat with `HALOMESH_FFN_GRAPH=1` to qualify context-independent FFN-only graph replay across contexts `0..1M`.

Require identical distributed greedy outputs and checkpoints before timing. Measure at least five interleaved baseline/candidate runs per shape with identical prompts, weights, clocks, power and sampling. Separate cold capture from replay and check high-batch contention, long-context tiling, Engram stalls, acceptance and CPU cost. Report median changes, bootstrap intervals and utilization against measured bandwidth and compute. The performance gate is pending.

## V17 runtime candidate, 2026-12-24

### Local verification

The clean gfx1151 Release build in `build_v17` used optimization level 3, NDEBUG, Wall, Wextra and Werror. No build warnings were reported. The kernel archive came from `../build_v16d`. With an empty transport archive option, CMake compiled the V16b RDMA and Engram sources as position-independent code.

| Artifact | SHA-256 |
|---|---|
| libhalomesh_runtime.so | `f77c427360911fd930e5da3003ddefc1dbb9bd7c33321074ef3d6df6674c84cf` |
| runtime_tests | `b861a6186bf4a29353b5686fc24666d098208aaf6d13b2a7a390aa49fa27f2be` |
| halomesh_worker | `057324392e8789eac047e9cd09d80e5d61b87fa19936a2cb1306587faaa01271` |
| libhalomesh_kernels.a | `0da9e8b502db0c7009055ead0f1db0608ac48920cd06b93787d3291d09a4c99e` |
| libhalomesh_transport_pic.a | `965c2ba6457e00638fbc34d03548972dc62e77cceabac7683c59d215eb63aeab` |

Release passed 1/1 in 10.63 s. Host ASan and UBSan with leak detection passed 1/1 in 53.27 s using GCC instrumentation and Clang's sanitizer runtime. Both used the native manifests, ZIP3-U2, ZIP3 B6, golden DFly2 oracle, tokenizer and JPEG. The transport failure messages are injected tests. The C11 probe called the extended attach, scoped image and purge APIs and confirmed ABI 3 and a 13,560-byte `hm_step_batch_t`. All 18 dynamic definitions match `runtime.map` exactly. All three binaries resolved their symbols.

The linked ISA audit of the library and test executable found 742 Wave32 kernels in seven images per binary, zero VGPR or SGPR spills, zero private scratch and zero FP64 instructions. Each binary contained 1,828 WMMA, 4,470 BPERMUTE and 1,269 BFI instructions. HIP's log1pf introduced FP64 conversion in the first build. The final sampler corrects cancellation using float arithmetic.

| Kernel | VGPR | SGPR | LDS bytes | WMMA | BPERMUTE |
|---|---:|---:|---:|---:|---:|
| k_vision_attn_tiled_strict | 80 | 23 | 16,384 | 0 | 16 |
| k_vision_attn_wmma | 118 | 23 | 16,384 | 16 | 50 |

### Per-rank allocation requests

The same V16 workspace settings and two KV sizes apply. The last column measures the increase at either KV size. The extra 64 checkpoint states account for the arena increase. The window offsets add 640 bytes of descriptor staging. The two KV banks share the existing arena and each holds 164,000 positions.

| Drafter | Lanes | Arena | Pinned and mapped | Expert descriptors | Total, 2,048 pages | Total, 4 GiB KV | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| DSpark | 1 | 4,180,364,288 | 83,794,432 | 3,024,912 | 4,500,605,716 | 8,562,195,476 | +199,754,368 |
| DSpark | 2 | 4,455,971,840 | 94,284,288 | 3,024,912 | 4,786,703,124 | 8,848,292,884 | +199,754,368 |
| DFly2 | 1 | 4,232,137,728 | 83,794,432 | 2,969,472 | 4,552,323,716 | 8,613,913,476 | +200,802,944 |
| DFly2 | 2 | 4,507,745,280 | 94,284,288 | 2,969,472 | 4,838,421,124 | 8,900,010,884 | +200,802,944 |

Additional requests outside these totals include 237,899,776 bytes of persistent rank-zero vision scratch, 12,451,840 pinned upload bytes and 335,544,320 device bytes for the default 32 embedding slots. Together these request 585,895,936 bytes. V16 allocated scratch on demand. Snapshots add 33,554,432 pinned bytes per enabled rank. Preload uses the existing KV and prefix arenas. At 128 full checkpoints the bounded token tails hold 2 MiB of IDs, saving 94 MiB versus 128 complete histories. The 32 rank-zero prompt baselines hold up to 8 MiB of digests. Pageable vectors, driver overhead, model and transport allocations are excluded. These are layout calculations. Peak RSS remains unmeasured.

### Correctness and operating limits

- The parked-sequence regression initially lost the final emitted anchor. Resume now replays it once into KV and avoids duplicate history. Filtered verification already varied by position within a step. Separate mixing fixes counter collisions across steps, including step 2 position 1 and step 3 position 3. Tests check reproducibility, tied filtered draws and nonzero scaled weights at −40 and −41. The unfiltered GPU path uses both halves of the 64-bit uniform range. Finite CPU and GPU samplers can still round differently.
- A 1008×840 image expands to 502 positions. With 10 or 11 extra tokens and six 4K decode peers, the ratio-one joint buffer now materializes 4,864 or 4,866 keys. The prior 513-row case needed 267,009 keys. The dense layout uses every query's ordered top-k positions and the signed page mapping. The separate dispatch check still counts 327,543 and 328,056 positions at 631 and 632 rows, preserving the switch to per-run execution at 632 and the original reduction geometry. Host tests cover both ratios, 968 and 1,024 rows, unchanged counters on rejection, both physical lanes, 1 through 256 slots and context endpoints through 69,650. Reuse defaults on and invalidates at each index refresh or layout change. Oversized and unstable runs retain the per-layer path.
- The latent scale test covers all 256 E4M3 codes. Only 1 through 126 are valid. A malformed scale in a dense bank gets a distinct negative marker. Selecting that row sets the device error with reuse on or off. Missing, future and unselected rows stay masked. Multi-run reuse compares each sequence slot, absolute start, length and layout against the prior descriptor within the same step. The GPU error-path test remains pending.
- The extended attach API accepts sorted positive 128-token boundaries. At most seven extra cuts share the default 8% late-layer work allowance, reserving the final aligned endpoint. Host tests compare the union of eight causal cones against a per-row reference and cover both pin words and per-scope divergence. Worker plans use HMP4. Upgrade all ranks together.
- The optional HMPS v1 store binds the caller's 64-bit authenticated scope and rank-local manifest, index, token map, drafter and configuration. The runtime checks that the directory shares the index filesystem and differs from Engram. Physical NVMe placement remains an operator check. No raw token tail is persisted. The 4 KiB header area includes a 512-byte header and checksummed Engram history and DFly precision bitmap. Exact side-cache rows follow the physical page images. Host tests cover file round trips, mixed-precision page allocation, short files, tampering, stale deletion, scope, modes and symlinks. Cold restores rebuild suffix history from subsequent tokens. All ranks must agree before publishing a slot. A background writer handles hashing and filesystem waits. Reclaim fences in-flight DMA.
- The legacy image setter and scope zero bypass the embedding cache. The v2 digest binds the little-endian scope before the manifest. Metadata checks the scope independently. The caller must supply the authenticated scope to `hm_engine_set_seq_images_scoped` and call `hm_engine_purge_scope` on rank zero at revocation. The runtime does not receive API-key events automatically. Purge invalidates metadata, pending images, prompt baselines and pending attachments, cancels future captures, and drops checkpoint references in slot order on all ranks. Active sequence references survive. A scope generation protects the single writer's final rename against concurrent purge. Host tests cover two tenants with identical images, unscoped bypass, symlink rejection, in-flight publication, both worker link orders and a failed acknowledgement. The startup signature requires every rank to support purge.
- The strict attention kernel preserves per-key scalar order. The optional WMMA kernel rounds probabilities to BF16 for the value product. Cache keys include the numeric policy. Layer slicing limits queued work inside the synchronous vision call. It cannot independently schedule a decode step. At 1080p, 2,048-row projections and the full aligner give 647 GEMM calls and **1,776 total explicit dispatches** by source count, down from 8,544 and 21,474. The 650 to 800 total-dispatch target remains unmet.

### Whole-file scan review

The 20 edited files, including this ledger, produced 216 performance matches, 34 ML matches and zero cleanup candidates. The following dispositions cover each matched category. The scanners flag review items and provide no timing evidence.

- Performance false positives comprise seven debug flags in strict math settings and historical sanitizer instructions, one coherent-memory warning in a comment and one plain-decode parameter in the parity test.
- The 34 blocking copies cover 27 test readbacks or setup operations, six engine initializations and one device error read. The 16 host waits order five collective or device checks, two teardown operations, two forward handoffs, four snapshot operations and three tests. The two timing hits are a heartbeat and a test yield. These operations preserve ownership and failure reporting.
- The 45 allocations and frees support initialization, teardown, explicit buffer management, image decoding on misses and tests. Eleven coherent or registered memory uses support mapped transport, Engram, weights and tests. The 34 logs report failures or test outcomes.
- The 27 locks protect engine, fabric, test and snapshot ownership, including publication during revocation. The 21 atomic operations and compiler fences publish synchronization, device errors and selection state, or bound WMMA register lifetimes. Sixteen barriers order shared data. One unroll limit bounds the vision tile loader's register pressure. Their throughput costs await measurement.
- ML checks comprise 15 finite-value checks, nine RNG and seed fields or deterministic test matches, and one existing exact-by-default oracle tolerance. The nine false positives are an external token seed, three sampling calls, three length limits, a loader accumulator and a radix threshold. The separate opt-in vision oracle checks strict bit equality with the original and checks both paths against FP32 with absolute error at most 0.001 plus 0.008 times the reference magnitude.

### Open target checks

No target GPU or cluster was accessed. The opt-in GPU tests and three-rank parity runner still need strict and WMMA comparisons, full versus sliced ViT, reuse on and off, checkpoint and token parity, and signed-zero broadcast checks. Exercise live distributed purge, concurrent snapshot eviction, restart and missing-rank rejection before deployment. Measure disk and DMA contention and run the interleaved V16 comparison described above. Neither a two-second TTFT nor a 20× to 50× vision speedup has been established.

## Offline weight-codec negative census, 2026-12-27

**Verdict: rejected. Keep 2-bit HMU2 for decode.** Do not retry either candidate below without a new encoding mechanism or hardware decode primitive.

An offline lossless codec census against the real checkpoint weights evaluated two candidates for reducing decode weight bytes without modifying native published weights or precision:

- **1-bit top-2 routed scale coding:** drops exception-free routed expert matrices from `44,549 / 47,232` to `0 / 47,232` per rank (every matrix spills into the exception path) and grows MTP scale storage by `+52%`. Rejected as a net storage and decode regression.
- **Two-field BF16 Huffman coding:** cuts attention weight bytes by `18.36%` and overall `M=1` active bytes by `8.18%`, but raises decode cost to `26.75` instructions per element compared to `7.5` instructions per element for the existing unpack path (`3.57x` instruction overhead for an `8.18%` byte reduction). Rejected for decode because decode compute overhead outweighs the modest bandwidth reduction.

Retain the existing 2-bit HMU2 scale packing for all decode and prefill paths.
