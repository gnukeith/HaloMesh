# AIE2p row operations

This is a dev-only cross-build for one XDNA2 column. On the dev PC, set
`AIE_BUILD_CPU` to one permitted logical CPU and run
`./build.sh /absolute/path/to/new-directory`. The pinned rootless image
must already be present. The build runs the worker as a host test, compiles
it separately for the AIE, and checks the ELF, xclbin and DMA transaction.
It neither opens a device nor registers a CPU inference implementation.

Keep the generated `rowops/` directory beside the GEMM package. Merge the
top-level `rowops` member of `rowops.json` into the deployment manifest.
Authenticate the manifest and check every listed file before loading. XRT
assigns fresh xclbin metadata, so compare the embedded PDI, transaction,
header and tables across builds and deploy the hashes from one build.

## Dispatch

Use the exact six arguments in `../../include/rowops_abi.hpp` (`kAbi`).
Slot 7 loads HM_ROWOPS separately from GEMM. Hardware opcode 3 runs the
105-word raw little-endian transaction. Sync it once. Per invocation sync
the complete Input and Aux to the device, wait for successful completion,
then sync the complete Output back. The packet cost is 57,472 bytes even
for a single scalar result. Serialize calls and reload before the worker's
2,147,483,647-iteration limit.

Only consume a reply with Ok status, matching op, expected count, zero
reserved fields and an in-range token for Argmax. Discard the whole reply
on any error. On timeout abort, drain and fault the context before reuse.
The caller checks BO identity, flags, group, capacity, physical disjointness
and context. Bind offsets via real sub-buffers. A host-side slice alone
does not change the DMA address.

The optional 256 MiB staging ring is separate from these three packets.
Use the header's region helpers and validate shape as well as bounds.
Mel ping/pong hold 3501 by 128 BF16 values each. Each of four decoder
layers has separate self K and V (4096 by 512) and cross K and V (438 by
1024). The two 64 MiB activation regions alternate only after successful
completion and synchronization. Keep remaining space reserved. Never
reuse a live region, mix contexts or expose an uncommitted KV prefix.

## One contiguous row per command

Zero unused fields. Width W and valid count V are in elements. V equals W
unless stated. All payloads use little-endian BF16 except the GLU table.
The worker rejects non-finite active operands and results. The runtime
must supply authenticated, immutable table bytes, the correct embedding
page and the intended RoPE position. These identities are outside the wire
command. FP32 sums run in increasing index order with contraction disabled.
BF16 casts use nearest-even.

| Op | X | Y | Result |
|---|---|---|---|
| RmsNorm | W values | W weights | FP32 mean square, epsilon 2.44140625e-10, reciprocal root, BF16 normalized values before weight |
| Residual, Bias | W values | W addends | X + Y |
| HalfResidual | W values | W addends | X + BF16(0.5 Y) |
| Silu, SwiGlu | W gate values | For SwiGlu, W up values. Both require silu.bf16 at byte 8192 | BF16 SiLU, then optional multiply by up |
| Glu | Two W-value halves | sigmoid.f32 at byte zero | First half times sigmoid of second |
| Argmax | 14965 or 16384 logits | Unused | First maximum in reply.argmax_id, no vector |
| Embedding | Unused | Eight rows starting at token rounded down to a multiple of eight | Row token modulo eight |
| ZeroPad | V active values | Unused | Copy prefix, zero through W |
| LinearBias, Dot | W inputs then V biases for LinearBias only | V by W weights | V FP32 dots, optional FP32 bias, one BF16 cast |
| Depthwise9 | 9 by W window | W by 9 weights then W biases | Per-channel FP32 dot plus bias |
| BatchNorm | W values | Gamma, beta, mean, variance in W-value blocks | Inference with epsilon 1e-5 |
| Rope | One normalized head | One table row, W cosine then W sine | Split-half rotation with individually BF16-rounded products |
| Softmax | V active logits | Unused | FP32 stable softmax over the nonempty prefix, then zeros through W |
| Scale96, Scale128 | W rounded QK dots | Unused | Multiply by FP32 inverse square root of head dimension before BF16 cast |

The activation tables cover BF16 magnitudes 0x3b00 through 0x42ff in
ascending order, positive then negative. The worker handles values outside
that range directly. Rotary tables use theta 10000, shape [438,192] for
encoder and [4096,256] for decoder. Each row repeats each half frequency
vector twice, first cosine and then sine.

## Composition and limits

For biased projections keep the entire reduction in one command and split
only output channels (W times V at most 8192). Adding bias to the existing
BF16 GEMM result would introduce a second rounding. Use a nine-value 3 by
3 window for the first subsampling convolution, Depthwise9 for subsequent
windows and LinearBias for pointwise channels. Apply stride two and one
zero border to the spatial windows. Mask after each convolution and flatten
the final frame in channel, frequency order. Temporal Depthwise9 uses four
zeros on either side.

For attention normalize Q and K before any rotation. Cache self K after
rotation and cross K after normalization. Encoder heads use D96. Decoder
heads use D128 with four self KV heads shared in pairs, or eight cross KV
heads without rotation. Use Dot, Scale96 or Scale128, then Softmax with
the valid key count (past length plus query index plus one for causal
attention). No sentinel participates. Reduce the valid prefix against
transposed values with Dot. Zero invalid query outputs separately.

The graph owns packing, sequence and head indexing, and scheduling. This
serialized worker has no end-to-end latency or throughput qualification.
The synthetic oracles exercise the specified operations on the build CPU.
Target arithmetic, subnormal handling, reduction order and activation
rounding still require device and checkpoint parity checks before use.
