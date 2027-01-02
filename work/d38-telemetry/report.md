# D38 per-step speculative telemetry: L3 host report

Status: host-level helper tests, JSON validation, patch algebra, and source syntax checks pass. This is L3 at most. No target, GPU, or cluster run was performed. No approval and no speed, overhead, or hardware-limit claim is made.

## Source pins and deliverables

- Base tree: git archive `db0143abed1c91c5c69f984f0cd69f7df934949d` from `/workspace/HaloMesh-dspine2`.
- V8 overlay: `/workspace/HaloMesh/work/cand-c-v8/cand_c_v8_overlay_vs_b8.patch`, SHA-256 `ef64204ebe3bf0d6d8b973dbbb2b15f665b152f182824eb7f21fa6e29b48d748`.
- Prior unverified test was read only and left untouched: `/workspace/HaloMesh/work/lh-dec39-spec-telemetry/test_spec_telemetry.cpp`, SHA-256 `0c95f40f6fe02dfd9e98dca6890d85c352b9844a1640f4aa65c2cfecb30f716f`.
- `hw-runs` was not accessed.

All deliverables are untracked under `work/d38-telemetry/`:

| File | SHA-256 |
|---|---|
| `delta_vs_v8.patch` | `16c4d02fa9db77cd79d3f78ccd3b31346a1484374553222e9529d13186c24588` |
| `full_overlay_vs_b8.patch` | `79d5b38c495fadaea445d8507cf3b24ff76147fe9fdd597ea9f60792408ffcf9` |
| `spec_telemetry.hpp` | `a53ad8482435e7c6588d31bb49c2a788e49bea9862f910e2cdd9cf7739734113` |
| `test_spec_telemetry.cpp` | `7afe11271cb2f5bd85d467de1473ce2a9a1e5c8a3f5774c9c791b5531e4c7824` |
| `validate_telemetry_json.py` | `93b7b31b2c9a5487ad18c6fdad797dce4b531d555c185ea3fdf1e8227e0abec3` |

Tree manifest hashes (sorted path plus file SHA-256):

| Tree | SHA-256 |
|---|---|
| base (b8) | `0a1d7d0f4826cbaa0546b7451b2cd1944d4bd42d1689c391536b84a6361fd0db` |
| v8 | `1a84e442cae68d8e89ced7be2f43700e71705488d1a108f84dab786708958c90` |
| final (v8 + delta, and b8 + full) | `4e9f07779a61c1cf070f9fa58e126df30badab0d1658f9cb4a56b7c1811d3d9f` |

`delta_vs_v8.patch` changes only four files:

- `kernels/runtime/src/spec_telemetry.hpp` (new; byte-identical to the delivered `spec_telemetry.hpp` copy)
- `kernels/runtime/src/runtime_internal.hpp` (include and internal `Engine` member)
- `kernels/runtime/src/engine.cpp` (strict env parse, step lifecycle, periodic, failure, drain)
- `kernels/runtime/src/forward.cpp` (actual DSpine2/runtime drafting, verify, rollback, commit hooks)

No public header, `runtime.map`, CMake file, plan serialization, `SeqState` protocol field, DSpine2 kernel/math source, or exported symbol was changed.

## Implemented contract

- `HALOMESH_SPEC_TELEMETRY=0|1`; unset is off; only exact `"0"` and `"1"` are accepted. Malformed values fail `runtime_options`, which rejects `hm_engine_connect_fabric` through the existing `HM_ENGINE_E_INVALID` path.
- Only rank 0 collects and emits. Disabled calls return before reading clocks, formatting, or writing output. No heap allocation was added. No HIP call, event, stream sync, fabric exchange, or extra launch was added.
- Output is one compact bare JSON object per stderr line with schema `halomesh.spec_telemetry.v1`. No prefix or prose is added.
- Event types: `step` (one line per step with decode, cancel, or failure work; pure successful prefill emits nothing), `periodic` (every 128 incrementing engine steps), and `drain` (once in `engine_release_fabric` after `workspace_free`). Periodic and drain records are cumulative snapshots; step lines are the per-step/per-slot stream. Empty enabled drain emits valid zero-valued JSON.
- Privacy: `run` is a 16-hex splitmix64 hash of boot time and engine address; `step` is the per-run telemetry ordinal; `slot` is the internal KV slot index 0..255. No sequence ID, raw API step ID, token ID, token text, prompt, sequence content, path, host name, or network field is emitted. Synthetic token IDs in the host test do not appear in output.

Metric definitions:

- `proposed`: final `run.count - 1` after DSpine2/runtime proposal resolution (`resolve_drafts` or `propose_batch`), not the pre-resolution offer.
- `accepted`: leading committed draft tokens matching actual proposed tokens, excluding the target bonus or correction token. It is derived from the actual committed `emitted_tokens` and actual `plan.spec_drafts`; a bonus equal to the last draft is not double-counted.
- `committed`: actual `TokenSink::emit` calls after truncation, EOS, or max-token stop.
- Per-position `proposed`/`reached`/`accepted` and conditional survival `accepted_by_pos / reached_by_pos`. Arrays cover positions 0..15; exact per-slot totals and overflow counters cover positions 16 and above.
- Outcomes are distinct: `plain` (K0), `all_accepted` (all K drafts plus target bonus committed), `rejected` (first draft mismatch, exact `reject_depth`), and `truncated` (no rejection, stopped short of the bonus, with `stop` = `eos`, `remaining`, or `other`). `rejection_depth_hist` counts only actual rejections and has a separate overflow counter, so full acceptance and truncation are not conflated with rejection depth.
- `wasted`: verification rows minus committed tokens per completed decode stream. `verify_rows` is the actual decode verification width including the target/anchor row; mixed prefill rows are excluded from `verify_rows` but remain in `plan_rows`. `S` is active decode streams. `K0` records `proposed=0`, `accepted=0`, `committed=1`, `verify_rows=1`.
- Timing is host `steady_clock` wall elapsed only: `draft_ms` covers `resolve_drafts` and `propose_batch` host phases; `verify_ms` covers target forward through verification decisions, rollback, and post-save/seed work before propose; `rollback_ms` covers the rollback restoration block; `wall_ms` covers `run_step` after lock acquisition through snapshot. Existing blocking waits inside those phases are included; no wait was added. `device_elapsed_ms` is always `null` and `timing_scope` is `host_wall_no_added_sync`, so submitted GPU rows are never presented as measured device time.
- Expert traffic is explicitly unavailable: `expert_traffic` is `"unavailable"` because no host-side expert-byte counter exists and reading device routing counts would add a sync. The separate proxy is `row_proxy:"verify_rows_per_committed_tok"` with `row_proxy_value`.
- `committed_per_ms` is committed decode tokens divided by elapsed step wall milliseconds. It is reported per step, per exact `S` in `by_S`, per fixed concurrency bucket, and cumulatively. Each step's wall time is counted once at step level. Per-slot aggregates intentionally omit wall time and rates to avoid double counting.
- Drains, K0, failure, cancel, greedy, and sampled paths are covered in the host helper tests. Runtime hooks record cancels before `seq_reset`, mark incomplete streams failed on step failure, and emit `complete:true|false` on drain.

## Host verification

Everything ran on CPU 14 with core dumps disabled and no parallel build jobs:

```sh
ulimit -c 0
taskset -c 14 g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror \
  -I work/d38-telemetry work/d38-telemetry/test_spec_telemetry.cpp -o /tmp/test
taskset -c 14 /tmp/test --dump-json > /tmp/dump.jsonl
python3 work/d38-telemetry/validate_telemetry_json.py /tmp/dump.jsonl
```

| Check | Result |
|---|---|
| GCC 16.2.1, O2, `-Wall -Wextra -Werror` | 904 checks, 0 failures; JSON validator `OK lines=24 steps=19 periodic=3 drain=2` |
| Clang 23.1.8, O2, `-Wall -Wextra -Werror` | 904 checks, 0 failures; JSON validator passed |
| Clang ASan/UBSan/leak detection | 904 checks, 0 failures; JSON validator passed |
| GCC ASan/UBSan instrumentation, linked with installed Clang ASan/UBSan/vptr runtime | 904 checks, 0 failures; JSON validator passed |
| Mutated truncation classifier (to prove the test can fail) | 4 check failures observed; mutant removed |
| Freshly patched overlay syntax check with `g++ -std=c++20 -fsyntax-only` on `engine.cpp` and `forward.cpp` | Passed |
| Delivered `spec_telemetry.hpp` byte-compared with scratch final and patch addition | Identical (`a53ad848...`) |

JSON validation covers bare single-line compact JSON, schema/event/run/rank, all required keys and types, nonnegative finite values, slot and step count consistency, outcome invariants, position and conditional-survival arrays, rejection histogram sums, per-S and bucket presence, byte privacy key blacklist, and absence of synthetic token IDs.

Patch algebra, checked with `git apply` on fresh copies:

- `git apply delta_vs_v8.patch` on v8 gave the final tree; `git apply full_overlay_vs_b8.patch` on b8 gave the same final tree (manifest `4e9f0777...`).
- Reverse delta on final gave v8 (manifest `1a84e442...`); reverse full on final gave b8 (manifest `0a1d7d0f...`).
- Forward delta was rejected on b8, final, and v8 reapply; reverse delta was rejected on v8 and b8.
- Forward full was rejected on v8 and final; reverse full was rejected on b8 and v8.

GCC's native sanitizer runtime is not installed on this host (`ld.bfd: cannot find /usr/lib64/libasan.so.8.0.0` and `libubsan.so.1.0.0`). The GCC sanitizer row therefore used GCC instrumentation and the installed Clang sanitizer runtime.

## Unverified gaps

- No hipcc compile or link; no gfx1151 build; no GPU, cluster, ssh, network, cargo, or deployment work. `runtime_ops.hip` includes the new header through `runtime_internal.hpp`, but its HIP host/device compilation was not run.
- No live runtime ABI execution of `hm_engine_step_batch`, DSpine2 draft generation, sampled verification, cancel, failure, or drain was run. Env parsing is unit-tested by `parse_flag`; malformed-env rejection at the C ABI boundary is verified by source and syntax checks only.
- No target end-to-end JSON sample, no overhead measurement, no speed claim, and no approval.
- Expert-byte traffic is not measured; only the labeled row proxy is emitted.
- Per-S and bucket aggregates contain counts, timings, and rates, not per-position arrays; position arrays are present in per-step records and the overall cumulative record. Per-slot aggregates omit timing and rate to avoid double counting.
- If `workspace_free` returns false, drain emits `complete:false` once. A later retry would not emit a second completion record because drain emission is idempotent.
- `PERF_LEDGER.md` and tracked documentation were not modified. All new files remain untracked under `work/d38-telemetry/`.
