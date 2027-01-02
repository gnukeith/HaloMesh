# Report: explicit preflight capability for c09 dead-block elision

## Result

Candidate now advertises reserved capability bit 4
(`kCapabilityDeadBlockElision = 1u << 4`) in its preflight mode word.
Base emits the same bits 0..3 and Stage-3 rev 7 with bit 4 clear, so a mixed
old/new pair rejects at the preflight equality check with
`HM_ENGINE_E_PROTOCOL` before any drafter/dist-index collective runs.

Wire contract is otherwise unchanged: 8-byte record (`{kCmdReady, mode}`),
command first, one `exchange_inline` call with the original 30 s timeout, and
the same fail-fast ordering over the two peers. No hash was added to
`fabric_readiness_signature`.

Dead 4096-row layer-20 divergence confirmed from the pinned candidate:
`dist_idx::chunk_count(4096, true) == 5` (legacy full candidate-block frame)
vs `dist_idx::chunk_count(4096, false) == 1` (candidate dead-chunk elision).

## Files in delta

- `runtime/src/fabric_preflight.hpp` (new): single source for preflight
  command tag, mode flags, reserved capability bit, Stage-3 rev 7, 8-byte
  record construction and peer validation.
- `runtime/src/engine.cpp`: uses those helpers in `engine_connect_fabric`;
  prior flags mapping, record length, exchange call/timeout and protocol
  error path retained.
- `runtime/tests/test_fabric_preflight.cpp` (new): host-only source-bound
  controls for mixed old/new peers, equal peers, all 16 prior-flag
  combinations, record size/order, wrong command/mode/word order, moved
  capability bit and first/second-peer rejection; also checks legacy 5-round
  vs candidate 1-round framing.
- `runtime/CMakeLists.txt`: registers the pure host test target
  `test_fabric_preflight` / CTest `fabric_preflight`.

Not edited: `runtime/src/schedule.cpp`, `runtime/src/runtime_internal.hpp`,
`runtime/tests/test_runtime.cpp`. No distribution, defaults or fallback
changes.

## Verification commands and observed output

Run from the worktree root; output binary and mutant scratch are under
`work/d111/build`.

```sh
mkdir -p work/d111/build && ulimit -f 16384
taskset -c 14 g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math \
  -ffp-contract=off -I work/d111/new/runtime/src \
  work/d111/new/runtime/tests/test_fabric_preflight.cpp \
  -o work/d111/build/test_fabric_preflight
taskset -c 14 work/d111/build/test_fabric_preflight
```

Observed: `fabric_preflight: all controls passed`.

Mutation run:

```sh
ulimit -f 16384; taskset -c 14 python3 work/d111/mutation_test.py
```

Observed: clean header passes; 10/10 mutants killed at runtime:
remove capability bit, move capability bit, change Stage-3 revision, move
vision prior flag, swap record words, change record word count, drop size
check, drop command check, drop mode check, ignore second peer.

Patch apply check:

```sh
cd work/d111
patch -p1 --dry-run -d orig < delta.patch
```

Observed: all four files check clean; full apply to a copy matched `new/`
byte-for-byte.

## Artifacts and checksums

- `work/d111/delta.patch` — `6970a486135af54d732c7f461f2819c136b71d64fa8feb1bf2a0cf4515574355`
- `work/d111/new/runtime/src/fabric_preflight.hpp` — `8a03bbdfaad3e371969324130437efa22ca7f231f88bbe8c52ea03c3e672dc10`
- `work/d111/new/runtime/src/engine.cpp` — `65f44d2a2bfc984fea5d0becd9374c04b853538c0f74c02b5b36efe57ff92695`
- `work/d111/new/runtime/tests/test_fabric_preflight.cpp` — `8ccafedd65e7264dde948535576c3f535c60f1ccb3918364d4798ea882260e14`
- `work/d111/new/runtime/CMakeLists.txt` — `a9b37df067126a841c17ec052ca9ff0c0f1faff93d3856125a9b60eb0ca1a031`
- `work/d111/mutation_test.py` — `4f92d3dbe37efe5301d46e9b523bc9d7cb29c0c2c8902bfe0bc107ef7b13ff1d`
- Pinned candidate `runtime/src/engine.cpp` input — `eb9c89ef5e40ffde99cbb50b4823812b1f2629c07af6baf882927bf2a618c5b8`

## Limitations and disposition

- Host CPU test only. Per assignment restrictions, `engine.cpp` was not
  compiled with HIP and Cargo/CMake was not run; the new pure header/test
  were compiled with `g++` on CPU 14. Full runtime build and 3-rank RDMA
  preflight remain for a properly authorized build/validation step.
- Capability bit is unconditional: mixed old/new builds fail fast even when
  dist-index is disabled. This is the conservative revision-gate choice; no
  silent fallback or per-call downgrade is introduced.
- No approvals, commits or hardware runs performed. Independent paired review
  under `review policy` remains required.
