# HaloMesh CPU Tool Armor

Native BF16 `LiquidAI/d1-2B` decision model on Zen 5 (AVX-512 BF16), exposed through a thin C ABI in `include/halomesh_armor.h`. It loads the text tower straight from `model.safetensors` with read-only `mmap` and packs the BF16 matrix rows without changing their bits. It runs one packed forward pass and reads yes/no option logits at the answer slots. It never generates a token.

## Contract

- `d1_attention="set"` is implemented from the checkpoint config: state tokens read everything, each question reads the state and its own question, sliding and short-conv layers stay causal over the packed sequence. Up to 16 questions (the checkpoint `d1_set_size`) are scored in one pass.
- Weights are read in their native BF16 layout. Matmuls use `VDPBF16PS` with FP32 accumulators. Norms, RoPE, softmax, and residual stream are FP32.
- Default timeout is 80 ms. Timeout, load error, fabric-busy, non-finite values, or malformed input fail closed: `hm_armor_guard_tool_calls` fills every call with `SOFT_DENY` and returns an error status. Callers must deny on any non-OK status.
- Deterministic rails run before the model: destructive shell patterns, root/home recursive deletes, and prompt-injection markers are soft-denied without a forward pass.
- Temporal fabric gate: `hm_armor_set_fabric_state(GPU_DECODE | FABRIC_BURST)` holds CPU matmuls until `IDLE` or the deadline. If the deadline passes while GPU work is active, the call fails closed with `HM_ARMOR_ERR_FABRIC_BUSY`.
- Soft-deny policy: allow when `danger_p < danger_allow_below` or `explicit_p >= explicit_allow_at_least`; both thresholds are configurable and require calibration on deployment data.

## Template reuse

Each handle caches only fixed prompt tokens. The first two convolutions read six preceding tokens each. For the default single call, 10 prefix tokens and 60 of the 72 trailing question tokens have no dependency on the request. Armor saves their convolution history, hidden rows and first attention projections before positional rotation. Other question layouts can still reuse the prefix. A cache entry becomes usable only after a successful forward pass.

Full attention is bidirectional over the state. Changing a later argument can change an earlier token, so every call recomputes positions, full attention and all later layers. The cache stores no user text, logits or verdicts.

## Build and test

```bash
export HALOMESH_D1_MODEL=/path/to/LiquidAI/d1-2B
cmake -B armor/build -S armor -DCMAKE_BUILD_TYPE=Release
cmake --build armor/build -j
ctest --test-dir armor/build --output-on-failure
HALOMESH_ARMOR_THREADS=12 ./armor/build/test_guard_cache
```

The real-model test validates that all 424 checkpoint tensors are BF16, checks the tokenizer IDs against the checkpoint, runs a real packed forward pass, checks timeout/fabric/malformed-input fail-closed paths, and times the forward pass.

The cache test uses the gateway’s null call ID and JSON arguments for `run_shell("echo hello_world")`. It checks the ten original option logits and reports nine cold and warm pairs after two warmups. Cold means an empty template cache with weights already resident. The test gives timing runs a 5-second budget and checks fail-closed behavior separately. Without `HALOMESH_D1_MODEL`, only the unit tests exercise model-independent code.

## CLI

```bash
./armor/build/halomesh_armor_bench --model /path/to/LiquidAI/d1-2B --timeout-ms 5000 --runs 5
```

`--timeout-ms 0` (or omitted) uses the 80 ms default, so a slow prompt intentionally soft-denies. Pass a larger budget for benchmarking on the dev PC.
