# Flash BF16 output head v3

GCC 16.2.1 and Clang 23.1.8 each passed **369 host checks**. Both optimized builds emitted no diagnostics. A separate Clang AddressSanitizer and UndefinedBehaviorSanitizer build passed the same checks without diagnostics.

## Changes

- Restored the inline HIP launcher. A two-translation-unit link against v2 also reproduced duplicate definitions of the finalize kernel and its host stub. Making the finalizer a block-size template fixes that second conflict. Include the guarded HIP implementation where the launcher is used.
- Shared the activation load between the one-row and four-row paths. Clang uses 16-byte may-alias vectors with scalar access for unaligned activations. GCC uses aligned structs and `std::memcpy`. The aligned GFX11 weight path retains the non-temporal load.
- A device compile with a known wave width other than 32 is rejected. The launcher passes the optional fourth argument's `warpSize` to validation. Both kernels check the actual width before processing data, including when properties were omitted.
- The validator checks all six output spans pairwise and against inputs. A supplied logits buffer needs a valid stride even in greedy mode. Greedy callers can omit it. Validation failure returns an error without writing through a potentially aliased error pointer.
- Each wire pick contains an FP32 score and a 32-bit local ID. Rank and status travel separately. Use `make_rank_arrival` with the finalizer's global token, score, global flags and this row's flags. The merger reuses the greedy key with global IDs, so ties choose the lowest ID and both signed zeros yield +0. Only an explicit all-masked status with negative infinity and ID `0xFFFFFFFF` may abstain. Three abstentions return all-masked. Missing or duplicate ranks, corrupt picks, unknown status and any fatal error invalidate the result.

## Host coverage per executable

| Checks | Coverage |
| ---: | --- |
| 23 | Launch and buffer validation, including both error spans against all four other outputs, touching boundaries and wave widths 0, 32 and 64 |
| 11 | Aligned and unaligned activation loads, packed weight flags and bitwise round trip |
| 224 | 32 merge scenarios, each with 6 winner/status checks and one permutation-count check |
| 3 | Emulator masking and nonfinite weight status before merging |
| 18 | BF16 subnormals, signed zero and exact local ties |
| 90 | 65,535 / 65,536 / 65,537 / 87,392 / 87,360 rows, each with 1, 2 and 4 rows per wave, both load modes and three checks per combination |

The shard sweeps use synthetic K=1 inputs to exercise every local ID and the final partial block. The vector tests call the shared helpers directly. Separate mutations dropping the shard offset, ignoring a weight error or losing the low BF16 bit each failed the suite.

## Reproduction

Run from this directory on a host with CPU 1 available.

```sh
taskset -c 1 g++ -std=c++20 -O3 -Wall -Wextra -Werror -fstrict-aliasing test_flash_head_v3.cpp -o test_flash_head_v3 && taskset -c 1 ./test_flash_head_v3
taskset -c 1 clang++ -std=c++20 -O3 -Wall -Wextra -Werror -fstrict-aliasing test_flash_head_v3.cpp -o test_flash_head_v3 && taskset -c 1 ./test_flash_head_v3
taskset -c 1 clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all test_flash_head_v3.cpp -o test_san && taskset -c 1 ./test_san
```

Each run printed the same line.

```text
PASS 369 checks, 32 merge cases x 6 orders
```

With installed HIP headers, Clang compiled both host translation units and the relocatable link exited 0 without diagnostics.

```sh
taskset -c 1 clang++ -std=c++20 -Wall -Wextra -Werror -x hip --offload-host-only -c test_flash_head_v3.cpp -o main.o &&
taskset -c 1 clang++ -std=c++20 -Wall -Wextra -Werror -x hip --offload-host-only -DFLASH_HEAD_ODR_PEER -c test_flash_head_v3.cpp -o peer.o &&
ld -r main.o peer.o -o combined.o
```

This checks duplicate symbols and compiles the HIP-only launcher call. The relocatable object was never executed. The ordinary host executables exercise the shared runtime width validator.

Both compilers accepted the simulated wave32 configuration and rejected wave64 with exit 1 and the diagnostic `Flash BF16 output head requires wave32`.

```sh
for compiler in g++ clang++
do
    taskset -c 1 "$compiler" -std=c++20 -Wall -Wextra -Werror -D__HIP_DEVICE_COMPILE__ -D__AMDGCN_WAVEFRONT_SIZE=32 -fsyntax-only test_flash_head_v3.cpp
    taskset -c 1 "$compiler" -std=c++20 -Wall -Wextra -Werror -D__HIP_DEVICE_COMPILE__ -D__AMDGCN_WAVEFRONT_SIZE=64 -fsyntax-only test_flash_head_v3.cpp
done
```

## Scope and review

The whole-source ML scan found zero flags. The performance scan reported seven checks and zero high-severity hits. Five are justified by existing behavior, including one LDS barrier, three atomic sites for sticky errors and one volatile FP32 host sum for rounding. Two logging hits are false positives in test diagnostics.

No model weights, GPU execution, hipcc, device code generation, ISA audit or deployment were involved. GPU parity, end-to-end greedy and sampled outputs, TTFT, decode and prefill performance remain unmeasured. Independent review is pending.
