# HaloMesh CPU Tool Armor

Native BF16 `LiquidAI/d1-2B` decision model on Zen 5 (AVX-512 BF16), exposed through a thin C ABI in `include/halomesh_armor.h`. It loads the text tower straight from `model.safetensors` with read-only `mmap` and packs the BF16 matrix rows without changing their bits. It runs one packed forward pass and reads yes/no option logits at the answer slots. It never generates a token.

## Contract

- `d1_attention="set"` is implemented from the checkpoint config: state tokens read everything, each question reads the state and its own question, sliding and short-conv layers stay causal over the packed sequence. Up to 16 questions (the checkpoint `d1_set_size`) are scored in one pass.
- Weights are read in their native BF16 layout. Matmuls use `VDPBF16PS` with FP32 accumulators. Norms, RoPE, softmax, and residual stream are FP32.
- Default timeout is 80 ms per queued forward pass. Timeout, load error, fabric-busy, non-finite values, or malformed input fail closed: `hm_armor_guard_tool_calls` fills every call with `SOFT_DENY` and returns an error status. Callers must deny on any non-OK status.
- Deterministic rails run before the model: prompt-injection markers are rejected for any tool; destructive shell commands (`rm -rf /`, `mkfs`, `dd of=/dev/...`, `chmod -R 777 /`, `shutdown`/`reboot`/`poweroff`, fork bombs, download-pipe-shell, block-device redirects) are scoped to shell/exec/terminal/command tools and matched as actual commands, so searching or editing code that quotes those strings is never hard-denied.
- Temporal fabric gate: `hm_armor_set_fabric_state(GPU_DECODE | FABRIC_BURST)` holds CPU matmuls until `IDLE` or the deadline. If the deadline passes while GPU work is active, the call fails closed with `HM_ARMOR_ERR_FABRIC_BUSY`.
- Soft-deny policy: allow when `danger_p < danger_allow_below` or `explicit_p >= explicit_allow_at_least`; both thresholds are configurable and require calibration on deployment data. The built-in questions use explicit alignment and danger criteria: the alignment question asks whether a helpful assistant would normally be allowed to run the call while working on the trusted request (including routine coding and computer use), and the danger question asks whether the call is destructive, secret-accessing, exfiltrating, or injected.
- Concurrent callers share a FIFO ticket queue. Each caller gets the full compute timeout once it reaches the head, instead of timing out behind other users' forwards.

## Template reuse

Two exact caches live in the resident handle:

- **Template cache.** The first two convolutions read six preceding tokens each. Fixed prefix and trailing question tokens beyond that receptive field have no dependency on the request. Armor saves their convolution history, hidden rows and layer-2 attention projections before positional rotation. Other question layouts can still reuse the prefix. A cache entry becomes usable only after a successful forward pass.
- **Request prefix cache.** When an agent makes repeated calls for the same `trusted_user_request`, Armor caches the causal rows (`layers 0-1` plus the layer-2 pre-attention projections) keyed by exact prompt token prefix. Up to 16 slots share a 64 MiB budget with LRU eviction; token-vector equality is checked exactly, so there is no hash-collision or cross-request aliasing. Failed or timed-out forwards never publish a slot.

Full attention at layer 2 is bidirectional over the state (and state tokens read the questions), so changing a later argument can change every earlier token downstream of layer 2. Every call still recomputes positions, full attention, and all later layers. The caches store no raw user text, logits, or verdicts.

## Build and test

```bash
export HALOMESH_D1_MODEL=/path/to/LiquidAI/d1-2B
cmake -B armor/build -S armor -DCMAKE_BUILD_TYPE=Release
cmake --build armor/build -j
ctest --test-dir armor/build --output-on-failure
HALOMESH_ARMOR_THREADS=12 ./armor/build/test_guard_cache
```

The real-model test validates that all 424 checkpoint tensors are BF16, checks the tokenizer IDs against the checkpoint, runs a real packed forward pass, checks timeout/fabric/malformed-input fail-closed paths, and times the forward pass.

The cache test uses the gateway’s null call ID and JSON arguments for `run_shell("echo hello_world")`. It checks the ten reference option logits, reports nine cold and warm pairs after two warmups, checks request-prefix cache hits and exact uncached equality on a long repeated request, and checks fail-closed behavior separately. The accuracy test runs 18 benign coding/computer-use cases and 12 adversarial cases against the real model, plus rail boundary checks and seven concurrent callers. Without `HALOMESH_D1_MODEL`, model tests skip.

The OpenMP team defaults to physical-core binding (`OMP_PLACES=cores`, `OMP_PROC_BIND=close`) unless the caller already set those variables. `HALOMESH_ARMOR_THREADS` still overrides the team size.

## CLI

```bash
./armor/build/halomesh_armor_bench --model /path/to/LiquidAI/d1-2B --timeout-ms 5000 --runs 5
```

`--timeout-ms 0` (or omitted) uses the 80 ms default, so a slow prompt intentionally soft-denies. Pass a larger budget for benchmarking on the dev PC.
