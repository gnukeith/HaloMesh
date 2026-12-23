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
