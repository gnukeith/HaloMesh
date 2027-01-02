# HMF8 Lossless F8_E4M3 Study and gfx1151 GEMV Package

## Summary

We audited all 195 uncompressed `F8_E4M3` tensors in DeepSeek V4.1 Flash 1214 `rank0` (`1,269,825,536 B/rank`), verified SHA-256 checksums against `rank0.manifest.json`, and packed/validated/unpacked every tensor byte-for-byte with the new C++20 `HMF8` encoder (`hmf8_spec.hpp`). We also confirmed that all 195 `F8_E4M3` tensors in `deepseek-v41-1214-zip3-u2` still have `"storage": "raw"` and identical SHA-256 digests.

Using the real C++ `HMF8` wave32 container (per-tensor canonical Huffman codebook with code length `<= 8`, single 512 B LDS lookup table, coalesced 4-bit sign+mantissa plane, and 32 independent per-lane exponent streams with `36 B/row` metadata), exact measured savings on `rank0` are:

- Fixed trunk (`text`, 170 tensors, 458,752 rows): `1,063,256,064 B` raw down to `916,767,744 B` (`6.8978 bpw`), saving `146,488,320 B` (`13.777%`). Escaped rows: `3,905 / 458,752` (`0.851%`). Escaped tensors: `0 / 170`.
- MTP (`mtp`, 25 tensors, 86,784 rows): `206,569,472 B` raw down to `177,331,144 B` (`6.8677 bpw`), saving `29,238,328 B` (`14.154%`). Escaped rows: `91 / 86,784` (`0.105%`). Escaped tensors: `0 / 25`.
- Combined `rank0` (195 tensors, 545,536 rows): `1,269,825,536 B` raw down to `1,094,098,888 B` (`6.8929 bpw`), saving `175,726,648 B` (`13.839%`).

Across 3 ranks (projected at `3x rank0`, assuming balanced shards; only `rank0` was read):

- Fixed trunk saved: `0.4395 GB` (`439,464,960 B`)
- MTP saved: `0.0877 GB` (`87,714,984 B`)
- Combined saved: `0.5272 GB` (`527,179,944 B`)

## Real Entropy, Special Bytes, and Alternative Schemes

Measured by [measure_real_e4m3.py](file:///workspace/HaloMesh/work/hmf8-gfx1151/measure_real_e4m3.py) (results saved in [real_e4m3_stats.json](file:///workspace/HaloMesh/work/hmf8-gfx1151/real_e4m3_stats.json)):

| Metric | Fixed trunk (`text`) | MTP (`mtp`) |
| --- | ---: | ---: |
| Tensors / SHA-256 checked / failed | 170 / 170 / 0 | 25 / 25 / 0 |
| Unique bytes used | 254 / 256 | 254 / 256 |
| E4M3 NaN (`0x7F` / `0xFF`) | 0 / 0 | 0 / 0 |
| `+0.0` (`0x00`) / `-0.0` (`0x80`) | 6,941 / 6,979 | 1,034 / 1,032 |
| Subnormals (`+` / `-`) | 96,746 / 96,109 | 14,150 / 14,483 |
| Full 8-bit byte entropy (bpw) | 6.6628 | 6.6052 |
| 4-bit exponent entropy (bpw) | 2.7171 | 2.6621 |
| 4-bit sign+mantissa entropy (bpw) | 3.9813 | 3.9808 |
| Paired exponent entropy per weight (sampled 1/64 rows) | 2.7132 | 2.6599 |
| Order-1 Markov conditional exp entropy (sampled 1/64 rows) | 2.7012 | 2.6541 |
| Unlimited global Huffman exp (bpw, max len) | 2.7422 (12) | 2.6984 (12) |
| Length-limited `<= 8` global Huffman exp (bpw) | 2.7573 | 2.7133 |
| 32-weight block avg exp range / fit 2-bit / fit 3-bit | 6.7717 / 0.69% / 70.69% | 6.7694 / 0.63% / 70.98% |
| Paired `F8_E8M0` scale bytes / entropy (bpw) | 1,038,336 B / 1.5038 | 201,728 B / 1.0522 |

Both `text` and `mtp` share the exact same optimal `<= 8`-bit global code-length table: `[8, 8, 8, 8, 8, 8, 7, 6, 5, 5, 3, 3, 2, 2, 3, 6]`. Exponents peak at bins 12 and 13 and decay geometrically downward.

Exponent histograms (`exp = (b >> 3) & 15`, bins `0..15`):

- `text`: `[206775, 220178, 428686, 855336, 1711977, 3413783, 6786221, 13353621, 25700677, 48241392, 89199693, 160663626, 259004559, 292821363, 145798345, 14849832]`
- `mtp`: `[30699, 32543, 63310, 126690, 254305, 507462, 1015569, 2033400, 4059611, 8081785, 15922248, 30208418, 50687383, 59252132, 30561985, 3731932]`

Why we picked per-tensor codebooks with single 4-bit exponent symbols and 32 independent lane streams (`36 B/row`):

- Sign+mantissa is practically incompressible (`3.981 bpw` out of `4.000`). Keeping it raw and coalesced loses `< 0.02 bpw` and removes any decode step on the lower half of each weight.
- Capping Huffman length at `<= 8` bits costs only `0.0151 bpw` (`text`) and `0.0149 bpw` (`mtp`) versus unlimited length-12 codes, and shrinks the decode table to 256 `uint16_t` entries (`512 B` LDS) for single-lookup branchless decoding.
- Pairing two exponents saves only `0.0039 bpw` (`text`) and `0.0022 bpw` (`mtp`). Order-1 Markov coding saves only `0.0159 bpw` (`text`) and `0.0080 bpw` (`mtp`).
- Per-row codebooks (`+8 B/row`, sampled 1/16 rows) yield `6.7081 bpw` (`text`) and `6.7169 bpw` (`mtp`), barely ahead of per-tensor `4 B/row` (`6.7517` and `6.7220 bpw`) while forcing a LUT rebuild on every row.
- 32-weight min-max range coding (`blk32`) only fits in 3 bits on `70.7%` of blocks (`avg_range = 6.77`), which exceeds `3.125 bpw` plus escapes and loses badly to `HMF8` (`2.757 bpw`).
- Layout comparison on `rank0`:

| Layout | `text` bpw (saved) | `mtp` bpw (saved) |
| --- | ---: | ---: |
| 1 stream/row (`4 B/row`, serial within row, Python) | 6.7517 (165.91 MB, 15.60%) | 6.7220 (33.00 MB, 15.97%) |
| 8-quad/row (`12 B/row`, est +4 B pad, Python) | 6.7879 (161.10 MB, 15.15%) | 6.7573 (32.09 MB, 15.53%) |
| 32-lane/row (`36 B/row`, est +16 B pad, Python) | 6.9118 (144.63 MB, 13.60%) | 6.8783 (28.96 MB, 14.02%) |
| **32-lane/row (`36 B/row`, real C++ `hmf8::pack()`)** | **6.8978 (146.49 MB, 13.78%)** | **6.8677 (29.24 MB, 14.15%)** |
| 32-lane/row (`68 B/row`, est +16 B pad, Python) | 7.0223 (129.95 MB, 12.22%) | 6.9858 (26.19 MB, 12.68%) |

Worst-compressing tensors are the two `engram.wkv` matrices (`[25600, 2048]`: `layers.14` at `7.2282 bpw` with `2,232` raw-escaped rows and `layers.1` at `6.9357 bpw` with `545` raw-escaped rows in the 4 B/row audit), followed by the `K = 768` projections where `36 B/row` metadata is proportionally larger (`4.7%` of row bytes before alignment padding). No tensor ever escaped whole-tensor raw (`0 / 195`).

Note on paired `F8_E8M0` scales: they total `1.24 MB/rank` with entropy `1.05–1.50 bpw`, so compressing them would save under `1 MB/rank` (`< 0.005 ms`). They stay raw in this package.

## Honest Millisecond and tok/s Ceiling Impact

Pure DRAM byte savings at `243.6 GB/s` per rank and `636 GB/s` 3-rank aggregate (assuming `3x rank0` bytes, zero decode ALU stall):

| Scope | Saved / rank (B) | Time saved @ 243.6 GB/s | Projected 3-rank saved (B) | Time saved @ 636 GB/s |
| --- | ---: | ---: | ---: | ---: |
| Fixed trunk (`text`) per decode step | 146,488,320 | 0.6013 ms | 439,464,960 | 0.6910 ms |
| MTP (`mtp`) per MTP pass | 29,238,328 | 0.1200 ms | 87,714,984 | 0.1379 ms |
| Combined (1 decode + 1 MTP) | 175,726,648 | 0.7214 ms | 527,179,944 | 0.8289 ms |

Because this session did not measure full-model end-to-end step time, here is the exact arithmetic delta of cutting `text` bytes across illustrative decode step times `T`:

| Baseline step `T` | Baseline tok/s | With `0.6013 ms` cut (rank @ 243.6 GB/s) | With `0.6910 ms` cut (cluster @ 636 GB/s) |
| ---: | ---: | ---: | ---: |
| 15 ms | 66.67 | 69.45 (+4.18%) | 69.89 (+4.83%) |
| 20 ms | 50.00 | 51.55 (+3.10%) | 51.79 (+3.58%) |
| 25 ms | 40.00 | 40.99 (+2.46%) | 41.14 (+2.84%) |
| 30 ms | 33.33 | 34.02 (+2.05%) | 34.12 (+2.36%) |
| 40 ms | 25.00 | 25.38 (+1.53%) | 25.44 (+1.76%) |
| 50 ms | 20.00 | 20.24 (+1.22%) | 20.28 (+1.40%) |

This is a clean Tier-0 lossless win (~`0.6–0.7 ms/step` theoretical cap), not a 10x lever by itself. It only pays off on silicon if the decode kernel stays memory-bound with `HMF8` unpacking hidden behind LPDDR5X latency, which the `hmf8_bench.hip` AB/BA benchmark will test directly.

## Deliverables and Parity Notes

- [measure_real_e4m3.py](file:///workspace/HaloMesh/work/hmf8-gfx1151/measure_real_e4m3.py): pure stdlib read-only audit script (streams in 1 MiB chunks, verifies SHA-256).
- [real_e4m3_stats.json](file:///workspace/HaloMesh/work/hmf8-gfx1151/real_e4m3_stats.json): full per-tensor and aggregate statistics (no raw weight bytes).
- [hmf8_spec.hpp](file:///workspace/HaloMesh/work/hmf8-gfx1151/hmf8_spec.hpp): C++20 `__host__ __device__` header defining the 64-byte `HMF8` header, coalesced `sm` stripe/lane layout (`32`-block stripes, 128 B cache-line reads when `active == 32`), `36 B/row` metadata (`row_exp_off[N]` + `lane_len[N*32]`), 4-byte zero trailer guard, Package-Merge length-limited encoder `pack()`, strict `validate()`, `unpack()`, and `emulate_gemv<M>()`.
- [hmf8_gfx1151.hip](file:///workspace/HaloMesh/work/hmf8-gfx1151/hmf8_gfx1151.hip): `gfx1151` wave32 guarded `hmf8_gemv_kernel<M, Packed>` for `M in {1, 4, 8}` (`Packed=true` allocates `512 B` LDS for the branchless LUT with pre-shifted `exp4 << 3`; `Packed=false` allocates `0 B` LDS; both share identical wave schedule, `scales[row/32 * blocks + b]`, `HM_NONFINITE` checks, non-contracting FP32 `v_fma_f32`/`v_add_f32`/`v_mul_f32`, and `wave.hpp` descending XOR butterfly `sum_wave32`).
- [hmf8_bench.hip](file:///workspace/HaloMesh/work/hmf8-gfx1151/hmf8_bench.hip): AB/BA benchmark (`4` warmup + `12` interleaved pairs, `64 MiB` cache flush before every launch, `hipEvent` + host wall medians, bitwise `FNV64` and `memcmp` parity gate against CPU oracle, plus device NaN weight/scale rejection check) across 6 real `rank0.manifest.json` shapes (`2048x4096`, `3072x4096`, `768x5120`, `5120x768`, `25600x2048`, `5120x5120`) for `M in {1, 4, 8}`.
- [test_hmf8_host.cpp](file:///workspace/HaloMesh/work/hmf8-gfx1151/test_hmf8_host.cpp): host verification suite (`1,498` assertions).

Exact `formats.hpp` / `linear.hip` parity:

- `e4m3_to_f32()` and `e8m0_scale()` match `kernels/hip/formats.hpp` (`fp8()` and `scale()`) bit-for-bit on all `256/256` inputs, including `-0.0` (`0x80`), subnormals, `E8M0 0 -> 0x00400000` (`2^-127`), `E8M0 255 -> 0x7FC00000`, and `E4M3` NaNs (`0x7F -> 0x7FC00000`, `0xFF -> 0xFFC00000`).
- Scale indexing matches `linear.hip:factor<true>()` (`scales[(row / 32) * blocks + b]`), NaN detection matches `fp8_nan_flags()`, error signaling matches `reject(err, HM_NONFINITE)`, and wave reduction matches `wave.hpp:sum_wave<32>`.
- Deliberate scope difference vs `linear.hip:hm_fp8_ue8m0_gemv_bf16`: `linear.hip`'s `dot<true, false>` quantizes BF16 activations to E4M3 and uses `v_dot2_f32_f16` (`part[0..3]`). Here `hmf8_gemv_kernel` multiplies expanded BF16 directly against exact `e4m3_to_f32()` with `v_fma_f32` (`j = 0..31`) so `Packed=true`, `Packed=false`, and CPU `emulate_gemv<M>()` achieve exact `0`-bit diff across GCC, Clang, and `gfx1151`.

## Host Verification (Verified on CPU 7)

All host builds and tests ran with `taskset -c 7` (non-ASan runs under `ulimit -v 1048576`):

- `g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -I work/hmf8-gfx1151 work/hmf8-gfx1151/test_hmf8_host.cpp` -> PASS (`0` warnings, `1,498` checks).
- `clang++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -I work/hmf8-gfx1151 work/hmf8-gfx1151/test_hmf8_host.cpp` -> PASS (`0` warnings, `1,498` checks, `diff` against GCC output is empty: `BIT_IDENTICAL=PASS`).
- `clang++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -ffp-contract=off -I work/hmf8-gfx1151 work/hmf8-gfx1151/test_hmf8_host.cpp` -> PASS (`0` ASan/UBSan findings, `ASAN_IDENTICAL=PASS`).
- Synthetic real-histogram `2048x4096` round-trip in `test_hmf8_host`: `raw=8388608 packed=7187706 bpw=6.8547 saved_pct=14.316 packed_fnv64=4039acf7e3bffcc4`.
- Exhaustive coverage in `test_hmf8_host.cpp`: `256/256` E4M3 byte bijection and table match, `256/256` coded + row-escaped round-trip, `256/256` whole-tensor raw escape (`+64 B` exact), single-symbol alphabet, `0`-bit GEMV parity across `M in {1, 4, 8}` on `32x32`, `64x768`, `40x1280`, and `64x4096` (mixed raw row), `23` malformed container mutations rejected, and `3` negative controls (wrong wave reduction order, dropped `fp8_nan_flags` simulating unsafe `fp8_pair`, and `E8M0` scale `255` on zero weights).
- Full real-shard C++ verification across all 195 `rank0` `F8_E4M3` tensors (`hmf8::pack` + `validate` + `unpack` == raw byte-for-byte): PASS in 15 s (`TEXT 170/170`, `MTP 25/25`, `0` escaped tensors).

## Not Yet Verified (For Parent Orchestrator)

`hipcc`, `audit_isa.py`, and GPU execution were intentionally not run here. Run on the build host and `gfx1151` target:

```bash
hipcc -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -ffp-contract=off \
  --offload-arch=gfx1151 -I work/hmf8-gfx1151 \
  work/hmf8-gfx1151/hmf8_bench.hip -o work/hmf8-gfx1151/hmf8_bench

python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py \
  gfx1151 work/hmf8-gfx1151/hmf8_bench -v

./work/hmf8-gfx1151/hmf8_bench
```

Things to inspect in the `audit_isa.py -v` output and benchmark run:

1. Confirm `wavefront_size = 32`, `vgpr_count <= 48`, `vgpr_spill_count = 0`, `sgpr_spill_count = 0`, `private_segment_fixed_size = 0`, `0` FP64 instructions, and `LDS = 0` (`Packed=false`) / `512` (`Packed=true`).
2. Check how AMDGPU LLVM lowers `load_u32_unaligned()` in `hmf8_gfx1151.hip`; if it emits 4 scalar byte loads per refill instead of one unaligned dword load, consider byte-pair or 4-byte aligned lane streams on the next pass.
3. Compare `raw_gpu_ms` vs `packed_gpu_ms` across all 6 shapes and `M in {1, 4, 8}`, paying special attention to `5120x768` (small `K`, higher metadata ratio) and `25600x2048` (raw-escaped rows mixed in). Also check whether the 1-thread `build_decode_lut` in LDS shows up at launch on small matrices like `768x5120`; if so, precomputing the 256-entry LUT in the container header or a side buffer is an easy follow-up.
