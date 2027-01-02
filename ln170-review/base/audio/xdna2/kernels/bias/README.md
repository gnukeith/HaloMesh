# Opt-in BF16 GEMM with bias

On a dev PC, set `AIE_BUILD_CPU` to one available logical CPU and run
`./build.sh /absolute/path/to/new-directory`. The script uses the pinned
offline rootless image. It stages only source copies and writes a separate
package. The original GEMM and row-operation programs are unchanged.

Authenticate the package and merge the `bias_gemm` object from
`bias_gemm.json` into the deployment manifest, preserving relative paths.
Load one selected partition in slot 8. The kernel is HM_BIAS, instance
HMBIAS, DPU 0x903. The six XRT argument positions, flags and banks match
encoder GEMM. Opcode 3 runs the selected raw instruction stream. Count
instructions in 32-bit words. Validate the exact artifact hash and shape
before dispatch. Sync the instruction BO and immutable packed B once per
binding. Sync A before each run, then C after successful completion.
Reject failed or incomplete launches and drain before reuse.

## Packing

Select `enc_1col` or `enc_2col`, then `shapes.m{M}_k{K}_n{N}`.
Use `bias::Layout{cols, M, K, N}` and require `valid()`. M is one of
16, 32, 64, 112, 208, 448. Chunk larger spatial outputs into up to 448
rows and select a fitting M for the remainder. K is the actual reduction
length. N is 15104 for 14965 CTC outputs and the true channel count for
the other projections. K and N pairs are listed in `design.py`.

Zero the three packet buffers. All offsets count BF16 elements.
Copy active row values to `a(row,k)`, original weight bits W[n,k] to
`b(k,n)`, and original bias bits to `bias(n)`. Each B packet holds a
64 by 64 tile plus a 64-value suffix. Only the last tile for each output
panel carries bias. The packed B cache key must distinguish both source
tensors, both layouts and the column count. There are 65 values for each
64 weights, including the reserved suffixes. No extra host argument or
per-row bias transfer is needed. Unpack `c(row,n)` only for active rows
and logical channels. Padded rows may contain the bias.

## Arithmetic and checks

Four workers per column share each B packet. Each worker accumulates
four rows by 64 lanes in increasing K order. The final packet processes
only the remaining logical K values. For each lane the last MAC computes
`acc + BF16(1) * bias`. One is exact, so the product equals the original
BF16 bias in FP32. Only then does the finalizer convert to BF16 with
nearest-even rounding. For example a sum of 1 + 1/256 and bias of -1
must give 1/256. Rounding the sum to BF16 first would give zero.

The build checks the linked accumulator and finalizer instructions on all
12 cores across the two partitions, exported metadata, PDI round trips,
and every DMA word. Its dev-only host oracle checks layout coverage,
sequential FP32 order and bias with exact dyadic inputs. It poisons
ignored K lanes and bias suffixes. The build does not establish hardware
behavior for exceptional operands, subnormals or overflow, checkpoint
parity, or measured performance. Device validation is required before use.
