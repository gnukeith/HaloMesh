# D05 report: minimal cumulative operand-plane patch versus reference-v8

Lane D05, research cycle 1. Everything here was produced on the development CPU
under `taskset -c 9`, one job, `ulimit -f 32768`, `ulimit -v 524288`.
No HIP build, no device, no network, no service, no commits, no subtasks.
Inputs were read only: `review/cycle/d04/` and `review/reference-v8/kernels`.

**Level: host differential plus structural check.** Nothing in this report is a
hardware measurement. No decode, prefill, TTFT or tok/s number is produced or
claimed, and no axis win is claimed for 65 bytes per group against 64.

## 1. What the patch does

The Engram projection is the only caller with a fixed shape: `m = cnt <= 256`,
`n = 25600`, `k = 2048`, FP8 weights, FP32 out. The stock path derives, per
32-value activation group, `peak -> activation_scale -> round_e4m3`, and
repeats it once per output-column tile. That work depends on no output column,
weight, peer or user.

`d05.patch` keeps D04's idea — the producer rounds each group once and stores
the rounded operand beside one biased exponent byte — and changes four things:

1. **Specialise only at reachable shapes.** The operand code is reached through
   one internal entry point, `hm_engram_operand_projection`, whose `switch`
   over `hm::operand_kernel(rows)` launches exactly **five** instantiations:
   `gemv<Lanes=32>` for `m == 1`, `small_gemm<8,1>` for `m 2..16`,
   `small_gemm<8,2>` for `m 17..32`, `gemm<Cols=64>` for `m 33..64` and
   `gemm<Cols=128>` for `m 65..256`. D04 instead added a runtime `operand`
   flag to `launch_gemm`, `launch_gemv` and `linear`, so every reachable
   template combination of the three kernels gained an operand variant (the
   coordinator counted 32; my earlier static enumeration of the launcher
   branches gave 34 — both are static counts, not measurements).
2. **No extra kernel argument on stock paths.** The operand plane arrives as a
   trailing template parameter pack (`class... Operand`, `Operand... plane`),
   so a stock instantiation keeps its exact signature and kernarg layout.
   `launch_gemm`, `launch_gemv` and `linear` are byte-identical to
   reference-v8 (`host/lifetime.py` L6d).
3. **No new public API.** `hm_engram_operand_projection` is declared only in
   `runtime_internal.hpp`, fixes `n`, `k` and the FP32 output type, and
   rejects `rows > 256`. No public header is touched: the candidate tree holds
   no `include/` directory and none of the patch's 15 file headers is under one
   (`L5a`, `L5b`, `L5c`, `L5d`).
4. **No duplicated write, and no packed helpers.** On the operand path the
   producer takes no `out` parameter, so `eng_embed` is not written at all:
   producer writes go from 4096 B/row to 4160 B/row, not to 8192. All seven of
   D04's unused helpers (`operand_pack_code`, `operand_escape_word`,
   `operand_unpack_code`, `operand_unpack_x4`, `OperandGroup`,
   `operand_expand_one`, `operand_strip_peak`) are absent from the candidate
   (`L6e`).

Arithmetic, error codes, resource accounting, the guarded selection and every
generic stock path are unchanged.

## 2. Reproduction

```sh
cd work/d05
sh host/run.sh 4          # extract, compile, run the differential; exit status is the result
python3 -I -B host/lifetime.py
sh host/mkpatch.sh        # rebuild d05.patch from proto/ and reference-v8
```

`host/run.sh` writes `out/manifest.txt` (source SHA-256, resolved line range
and extracted SHA-256 for every range), compiles `host/diff.cpp` with
`clang++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra`, and
runs it under the resource caps. The harness exits non-zero on any mismatch.

`d05.patch` was verified by copying the seven touched reference-v8 files to a
scratch directory, applying it with `patch -p1`, and diffing the result against
`proto/`: identical.

### Artifacts (paths relative to `work/d05`)

| File | SHA-256 |
| --- | --- |
| `d05.patch` (477 lines, +292 / -35) | `6ab49d04d09f4839f49d3726f57015e44e20f2a8e249944acad71151e30093ed` |
| `PLAN.md` | `8fe1fa0edaba9c9400852d91827dff3b0cf650dcdcadec3409e911ad9e0f8edf` |
| `host/extract.py` | `519e31878bbd102b41cd69f753f28ed68da5181c4b79c7fbd7ea4f3b78e88f90` |
| `host/shim.hpp` | `f0e6a5840f347e53ba02025f6b49edfa1b1724385a9e5c1f482783f308507906` |
| `host/diff.cpp` | `75f8bf2af3f873c5c3a9749176ced4100a89c019174f087f946144915abd6958` |
| `host/lifetime.py` | `857226f2f74ad470e415087fa2a429a192120df67cbc00be530c3841c5f5cb95` |
| `host/run.sh` | `e2dfe137f62a91c263749e8af8f85dde869dacb39618fff53b20f53327c98155` |
| `host/mkpatch.sh` | `59c6fdf6cc2f5814f405250843f00b75030a09a2c5f2e27b7765609bda2df6d1` |
| `proto/hip/engram_operand.hpp` (new) | `1237d3e601f710e8e289f1ceca66e7c69ef83039da5814ae4e5d7ff5b4f59d33` |
| `proto/hip/linear.hip` | `0677316d1574f0a900c5c5ec682be50497e415f145ef700ee93440af5ad23f46` |
| `proto/runtime/src/runtime_internal.hpp` | `e1774c7bc86932f5a6a7dcc851f6603d198fc88f0fb6471a68ff17a9722b2507` |
| `proto/runtime/src/runtime_ops.hip` | `470cc5dc009f7311ec81b83e7af81c5ea3bddf87dc3bb208db0e3f777b213498` |
| `proto/runtime/src/forward.cpp` | `ce1324199921da74ab155d97745338d07b27e62ef2fbc8d96a25c97ed5ffe6a6` |
| `proto/runtime/src/workspace.cpp` | `5d30cbe54e21652851748a1e50ac9dfd5795bf532d65c28d04adc494417e18f9` |
| `proto/runtime/src/prefix.cpp` | `0a57d2142eb33d4c1da1509ace210032ebce489a94fdef8b6eb71d1ce3b9e9a5` |
| `proto/runtime/tests/test_runtime.cpp` | `b69c9680eed6ab808443a3aa866a0ff75e8e79800ae84cad6f56bc43f53a6a21` |

Evidence logs: `out/diff.log` (seed 4), `out/diff.seed1.log`,
`out/diff.seed7.log`, `out/diff.seed20261230.log`, `out/lifetime.log`,
`out/manifest.txt`, `out/compile.log` (empty: no warnings).
The harness binary `out/diff` was removed after the runs; `out/*.inc` are the
extracted text and are regenerated by `host/extract.py`.

## 3. What the host differential covers

`host/extract.py` copies the shipped text byte for byte between unique anchors
from `proto/` and from reference-v8, and records source and output SHA-256 so
a reviewer can re-derive every range without trusting the script. `host/diff.cpp`
compiles that text on the CPU and runs it. It does **not** model the device:
the only collectives modelled are `__shfl_xor`, `exchange<16>` and
`maximum<Width>`, and the model is exact here only because every argument
reaching `maximum<Width>` is `fmaxf(1.e-4f, expand(high))`, which is never NaN
and never negative, so a group maximum does not depend on reduction order.
Pass `p` of the harness stages collective call `p`; a chain of `n` calls needs
`n + 1` passes, which is why the stage depth is 33 (the operand producer makes
8 columns x 4 calls).

Result, seed 4, `TOTAL failures 0`. Seeds 1, 7 and 20261230 also give 0.

| Test | What it establishes | Result |
| --- | --- | --- |
| S0 | `operand_scale_byte` / `operand_scale_value` round-trip over all 65536 BF16 values; only bytes 105..247 are reachable, so no byte is reserved | 0 failures, 0 unreachable |
| S1 | the real `k_dequant_engram_operand` against the real stock `k_dequant_engram` on random and NaN-injected payloads | 12288 groups, plane 0, error 0, guard 0, block-size 0; 12284 of 12288 next-group comparisons differ, so a group shift cannot hide |
| G1 | singleton BF16 sweep, 65536 groups | shape 0, stock 0, operand 0, scale 0 |
| G3 | random + special values, 40000 groups | shape 0, stock 0, operand 0, scale 0 |
| G4 | two-element groups, 3164841 groups | shape 0, stock 0, operand 0, scale 0 |
| S3 | four plane-content negative controls | all detected; 0 mismatches on the stock path |
| S4 | `operand_kernel` against the stock `launch_gemv`/`launch_gemm` rules for every row count 1..256 | 0 mismatches; gemv 1, small1 15, small2 16, gemm64 32, gemm128 192 |
| S5 | the entry guard, verbatim, including null, unaligned and out-of-range arguments | 0 violations |
| S6 | gemm masked scale reads over a plane with a distinct byte per group, 720 cases (306 live), plus two index negative controls | 0 violations; row-stride-63 261, next-row-scale 306 |
| S9 | small_gemm lane rows, 768 cases (472 live), plus the same two index controls | 0 violations; row-stride-63 464, next-row-scale 472 |
| S7 | the `apply_engram` chunk walk, verbatim | 214 chunks, 132 operand chunks, operand `m` in 1..256, 0 violations |
| S8 | the producer's reject condition against the stock consumer's `peak<8>`, 200000 groups | 0 violations |
| S10 | the consumer scale agreement, 400000 groups, plus a deterministic witness | see section 4 |

The masked-read cases assert the exact expected byte for every
`(m, row, r, z, phase, b)` and `(m, row, b, lane, z)` combination, and assert
that a masked read returns `operand_floor_byte()` rather than the canary beyond
the plane. `operand_floor_byte()` is itself checked against the scale the
verbatim stock `small_gemm` text produces for a zero strip.

## 4. The one counterexample, and the decision

**Finding.** A single operand plane cannot reproduce every stock consumer for
one input class. Stock `gemv` and `gemm` take the bit maximum inside each
8-value strip, apply the `1e-4` floor per strip, and then take the float
maximum over the four strips. Stock `small_gemm` takes the bit maximum inside
each 16-value half first, so a NaN hides its whole half while it hides only its
own strip in the other two. The two therefore disagree exactly when a group
holds a NaN in one strip and a larger magnitude in the other strip of the same
half. The producer stores the `gemv`/`gemm` value.

**Evidence.** S10, 400000 groups: 181793 diverging, **all** on groups holding a
NaN; 0 diverging on the 282 NaN-free groups; 0 diverging without a reject on
both paths. The deterministic witness is a group of `0x3c00` with `0x7fc0` at
index 0 and `0x4000` at index 8: stock gemm scale `3c000000`, stock
small_gemm scale `38000000`, both reject. In G3 the class is reached 4921 times
in 40000 groups; the harness asserts that every one of those operand
small_gemm results equals the gemm reference, and that no other group diverges.

**Why it is not removed.** Making it exact needs a second code plane for
small_gemm: 1 MiB more scratch per lane, twice the producer stores, and an extra
kernel argument on two specialisations — to make the *discarded* output of a row
that both paths reject bit-identical. Every affected row sets
`HM_NONFINITE` on the shared device error word and fails the step in both
paths. The trade was not taken. If the coordinator wants unconditional
bit-identity instead, the cost is exactly the three items above and the
specialisation count stays at five.

**Not affected:** any group whose 32 BF16 values are all finite, and any group
whose only nonfinite values are infinities. The `gemv` and `gemm` operand
branches are bit-identical to stock for every input tested, including NaN
groups.

## 5. Integration constraint: the isolated Engine harnesses

`runtime/tests/test_runtime.cpp:test_engram_pipeline` and the other hand-built
Engine fixtures allocated only `eng_embed` and `eng_kv_bf16`, so D04 would
have handed the operand producer null planes. D05 allocates both planes
explicitly in the fixture:

```cpp
e.eng_operand = gpu.alloc<uint16_t>(kEngramOperandBytes/2);
e.eng_operand_scale = gpu.alloc<uint8_t>(kEngramOperandScaleBytes);
```

`host/lifetime.py` L4a confirms **zero** reference-v8 test lines were removed
and L4c that all 1763 `CHECK` sites survive; the only test change is four added
lines. There is no presence guard in `apply_engram`: a missing plane fails fast
through the entry point's `HM_INVALID_ARGUMENT` rather than silently falling
back to the stock path.

**Plane byte bounds** are verified twice. At compile time, two
`static_assert`s in `runtime_internal.hpp` and two in `runtime_ops.hip` tie
`kEngramOperandBytes = 256 * 2048 * 2` and
`kEngramOperandScaleBytes = 256 * 64` to the operand shape. By arithmetic in
`L3a`-`L3e`: the producer's maximum code index is 524287 of 524288 elements
and its maximum scale byte 16383 of 16384; `gemm` and `small_gemm` read at
most 16383 and 524287; `gemv` reads at most 2047 of one 2048-element row
(its outer loop steps by `gemv_capacity = 160` over 64 blocks, so `start`
stays 0). S6 and S9 check the same bounds dynamically against a plane with a
canary beyond it.

**Layout.** Two separate planes at exact sizes, allocated through
`scratch()` (dual-lane copies, 256-byte arena pad, 16-byte alignment), and
scrubbed by the purge path (`L8a`, `L8b`). That is 1,064,960 bytes of added
scratch per lane. Aliasing the operand plane onto `eng_embed` would save it,
but only if no other reader of `eng_embed` can be live in the same window;
that was not provable from the sources I was given, so it is left as a possible
follow-up rather than taken.

## 6. Lifetime proof

The producer skips the `eng_embed` write on the operand path, which is only
safe if nothing reads `eng_embed` in that window. The proof is an exhaustive
enumeration of `eng_embed` readers plus stream ordering:

- `L1`: inside `apply_engram`, after the allgather branch, `eng_embed` appears
  three times and every occurrence is the stock producer's `out` argument or
  the `padded_projection` input.
- `L1b`: every one of them sits on the `launch != cnt` side of the guard.
- `L1c`: the allgather branch keeps its own `eng_embed` reader untouched.
- `L2a`-`L2d`: `ctx_of` builds the context from `e.stream` and
  `e.device_error`; `set_ctx` points `g_stream` and `g_err` at the same two;
  the operand launcher uses `g_stream`/`g_err` and the operand projection uses
  `stream(c)`/`c.device_error`.
- `L7`: the operand producer is launched before the operand projection in the
  same function.

So on the operand path the plane is written and then read on one stream, and the
only `eng_embed` readers in that window are guarded off.

## 7. Assumptions

- The operand path is taken only when `tile.launch(cnt, true) == cnt`, so
  `m = cnt` is 1..256 and `n`, `k` are fixed. S7 sweeps the chunk walk over
  the shapes `prompt_shape` can actually return.
- `maximum<Width>` can be modelled as an exact group maximum because its
  argument is never NaN and never negative.
- The harness models `Tile<64>`'s scale slot and `put_strip` store but not
  `strip_row()`'s LDS permutation, because nothing under test reads the tile
  back. It does not exercise the WMMA accumulate or the weight path.
- `peak<8>`'s reject and the producer's `high >= 0x7f80` reject are equivalent
  at group level; S8 checks that over 200000 groups.

## 8. Limitations

1. **No HIP build.** The coordinator owns the offline cross-build. Codegen
   neutrality of the trailing parameter pack on stock instantiations is
   therefore unverified: the host harness proves the *text* is unchanged and the
   launchers are byte-identical, not that `hipcc` emits the same code for a
   stock instantiation. This is the first thing the cross-build should check.
2. **One call site replaced.** The unpadded projection at `forward.cpp` is
   replaced by the operand projection at that one site. It runs the same kernel
   family with the same arithmetic, so it matches the stock call everywhere
   except the counterexample of section 4. The stock kernel and API remain for
   the allgather branch, the padded branch and every other caller.
3. **No hardware A/B.** `test_engram_pipeline` runs the operand path on both
   of its passes, so it does not compare operand against stock on device. A
   hardware A/B needs two binaries, as planned.
4. **The NaN-split counterexample** of section 4 is real and is not removed.
5. **The four-dimensional performance contract is not exercised.** No TTFT,
   decode, prefill or parity number is produced, because no device run was
   allowed.

## 9. Retention and fallback

The stock path is untouched and still serves `launch != cnt`, the allgather
branch and every non-Engram caller. If the pre-deploy gate fails, deleting
`hm_engram_operand_projection`, `k_dequant_engram_operand`,
`dequant_engram_operand_rows`, the two `Engine` members and the two fixture
lines restores reference-v8 behaviour with no other change.
