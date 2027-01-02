# Candidate C v3d Report (Opt-In `HALOMESH_ADAPTIVE_MIXED_ALL=1`)

## Summary

Candidate C v3d stacks a minimal, opt-in Rust-only delta on top of Candidate C v3c (`0807323b012bc85416059808fb52f243e428fa8bbaa1fc2f2e8d5e117d5969c8`) to address `A38` Priority #2: mid-sized (`>= 1,024`-token) mixed prefills bypassing the adaptive `409,600`-token gate and round-robin convoying behind active prose decoders.

The new behavior is strictly gated behind `HALOMESH_ADAPTIVE_MIXED_ALL=1` (parsed via `parse_bool_env` in `control-plane/src/main.rs`, defaulting to `false` / `0`). Invalid env values fail fast at startup. When unset or `0`, scheduling stays byte-identical to `cand-c-v3c`.

Only `control-plane/src/ffi.rs` and `control-plane/src/main.rs` changed (`2 files changed, 814 insertions(+), 15 deletions(-)`: production `+111/-13`, tests `+703/-2`). `kernels/`, `control-plane/core/`, `control-plane/src/http.rs`, and `control-plane/src/scheduler.rs` are untouched and byte-identical to `cand-c-v3c`.

## Artifacts and SHA-256 Hashes

| Artifact | Perms | Bytes | SHA-256 |
|---|---:|---:|---|
| Base input: `cand_c_v3c_overlay_vs_b8.patch` | `0644` | `955031` | `0807323b012bc85416059808fb52f243e428fa8bbaa1fc2f2e8d5e117d5969c8` |
| `cand_c_v3d_delta_vs_cand_c_v3c.patch` | `0644` | `43735` | `9ab18293177d8aac017ef2018897a0a0622a4911fb5377ff8ae8e5efc70b3ea4` |
| `cand_c_v3d_overlay_vs_b8.patch` | `0644` | `992468` | `22cf8b55b8e0180cc4a5825eb85d80c48703c6b2e73a62608df6b5c6509e1389` |

Git tree/blob hashes (base commit `db0143abed1c91c5c69f984f0cd69f7df934949d`):
- `b8` base tree: `e9d427789c4c149b3310e01754f024f99bed0211`
- `cand-c-v3c` tree: `9269e56201e33f1c19559b81893be6f2883cc07e`
- `cand-c-v3d` tree (`b8 + v3c_overlay + v3d_delta` and `b8 + v3d_overlay`): `eb386d12e19a2ad2136259af2bcad513bd703dac`
- `kernels/`: `1dd61b97800bbeb50afd8a3c0de063986eb31a49` (EXACT vs `cand-c-v3c`)
- `control-plane/core/`: `9bb24b4eb4709fa3680c58d24dddaa049c41d6b5` (EXACT vs `cand-c-v3c`)
- `control-plane/src/http.rs`: `e91fed954b34edd4596fbafcd5adb0e070e0d5a5` (EXACT vs `cand-c-v3c`)
- `control-plane/src/scheduler.rs`: `904f0a944bbcb807a775cd1c35c6732f90c6b64f` (EXACT vs `cand-c-v3c`)

Diffstat (`cand-c-v3c` to `cand-c-v3d`):

```text
 control-plane/src/ffi.rs  | 827 +++++++++++++++++++++++++++++++++++++++++++++-
 control-plane/src/main.rs |   2 +
 2 files changed, 814 insertions(+), 15 deletions(-)
```

## Exact Changes (Production `+111/-13`)

1. **Opt-in flag wiring (`control-plane/src/main.rs`, `control-plane/src/ffi.rs`)**
   - Parsed `HALOMESH_ADAPTIVE_MIXED_ALL` with `parse_bool_env(...).unwrap_or(false)` in `main.rs` (rejects malformed values at startup).
   - Added `adaptive_mixed_all: bool` (default `false`) to `LiveRuntimeConfig`, `FfiBackend` (with `with_adaptive_mixed_all`), `WorkerConfig`, and `EngineWorker`.

2. **Lower adaptive threshold with short tool-return priority (`control-plane/src/ffi.rs`)**
   - When `adaptive_mixed_all == true`, `EngineWorker::select_adaptive_primary` admits all unfinished prompts with `total >= SHORT_PREFILL` (`1,024` tokens) instead of `COLD_PREFILL` (`409,600` tokens).
   - In `EngineWorker::choose_prefill` when `has_decode && adaptive_mixed_all`:
     - Prompts with `total < 1,024` stay prioritized ahead of `>= 1,024` prefills whenever the primary adaptive prefill has started (`prefill_offset > 0`), ordered by shortest remaining tokens.
     - `prefill_yoco` continues to take absolute priority.
     - When `adaptive_mixed_all == false`, `oldest_cold` and the exact original `choose_prefill` key tuple are used unchanged.

3. **SRPT + bounded age boost to break round-robin convoys (`control-plane/src/ffi.rs`)**
   - Added `ADAPTIVE_STARVATION_GAP = 10s`.
   - When multiple `>= 1,024`-token prefills queue behind active decoders under `HALOMESH_ADAPTIVE_MIXED_ALL=1`, `select_adaptive_primary` selects:
     1. Any eligible prefill with `now - progress_at >= 10s` first (oldest `progress_at` wins) so older prompts (e.g., a `409,600`-token cold prompt under continuous `5,680`-token arrivals) still receive bounded heartbeat chunks and never starve.
     2. Otherwise, the shortest remaining prefill (`remaining = total - prefill_offset`), tie-broken by already-started (`prefill_offset > 0`), oldest `progress_at`, `seq_id`, and index.
   - `run_mixed_batch` reuses one monotonic `now` read and skips resetting `progress_at` on first mixed-mode entry when `starved` is already `true`, so a waiting sequence cannot lose its starvation clock before executing a chunk.
   - Uses `saturating_duration_since` for `age` in `adaptive_chunk` and `run_mixed_batch` so future/skewed timestamps cannot panic.

4. **Graceful bounded-progress fallback (`control-plane/src/ffi.rs`)**
   - Preserves `cand-c-v3c`'s non-aborting graceful yield (`run_decode_batch` + `record_if_active` when feasible) and `HM_MIXED_PREFILL_CHUNK_MIN = 16`-row bounded-progress floor when `MixedBudget::can_fit_minimum` is `false` (no HTTP 500 aborts).
   - Adds `EngineWorker::adaptive_fallback_cap` for short (`< 1,024`-token) prompts preempting the primary adaptive prefill while `can_fit_minimum` is `false`, capping chunk rows to fit `step_budget_us` (down to `min(16, max_chunk)`) rather than legacy `latency_budget.min_chunk` (`128`). For example, at `70.4 ms / 1,390 us / 4 decoders`, a `1,000`-token tool return gets `123` rows (`248.93 ms <= 250 ms`) instead of `128` rows (`255.88 ms > 250 ms`).

5. **Preserved `LN-REV-CANDC3B` fixes and parity**
   - `http.rs` and `drain_terminals` are untouched (Fix #1: disconnect before Turn-1 park).
   - `run_decode_batch`'s `window.record_if_active` is untouched and verified on `5,680`-token edits under `adaptive_mixed_all = true` (Fix #2).
   - `scheduler.rs` (`MixedBudget::grant` window tool cap) is untouched (Fix #3).
   - No changes to sampling, RNG, greedy token selection, weights, tenant isolation, or `kernels/`.

## Red-to-Green Proof (CPU 2, `CARGO_BUILD_JOBS=1`)

Before enabling the production selection/cap logic (`0 passed; 5 failed`):
1. `ffi::tests::adaptive_mixed_all_eligibility_and_short_priority`: FAILED (`left: None, right: Some((0, false))`)
2. `ffi::tests::adaptive_mixed_all_live_s248_trace_improves_floor_gap_and_first_edit`: FAILED (`max_gap_ms: 315.65, worst_10s_tokens: 40`)
3. `ffi::tests::adaptive_mixed_all_run_mixed_batch_default_off_and_opt_in`: FAILED (`left: [(1, 129), (2, 129), (3, 129), (4, 129)], right: [(1, 16), (1, 16), (1, 16), (1, 16)]`)
4. `ffi::tests::adaptive_mixed_all_srpt_and_bounded_starvation`: FAILED (`left: None, right: Some((0, false))`)
5. `ffi::tests::adaptive_mixed_all_starved_unmixed_keeps_age_until_progress`: FAILED (`left: [(1, 512)], right: [(2, 16)]`)

After enabling the production logic (plus 2 extra tests for `409,600` heartbeat liveness and `5,680` pure-decode yield recovery):
- All `7/7` new `adaptive_mixed_all_` tests pass inside the `123/123` `--lib` suite.

## Modeled S=2/4/8 Simulation Comparison (5,680-Token Edits + Active Prose)

Numbers captured directly from `adaptive_mixed_all_live_s248_trace_improves_floor_gap_and_first_edit` (linear cost model: `elapsed = decode + 2 ms + row * (n_decodes + chunk)`, `step_budget = 250 ms`, legacy `min_chunk = 128`, `max_chunk = 512`):

| EMA (`decode / row`, `tok/step`) | Case | `off` (`=0`) max gap | `on` (`=1`) max gap | `off` worst 10s (tok) | `on` worst 10s (tok) | `off` 1st / last edit (s) | `on` 1st / last edit (s) | `off` / `on` steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `70.4 ms / 1390 us`, `1x` | S=2 (1+1) | `315.65 ms` | `96.03 ms` | `40` | `105` | `11.14 / 11.14` | `34.09 / 34.09` | `44 / 355` |
| `70.4 ms / 1390 us`, `1x` | S=4 (2+2) | `319.82 ms` | `97.42 ms` | `39` | `103` | `22.09 / 22.41` | `34.88 / 69.17` | `88 / 710` |
| `70.4 ms / 1390 us`, `1x` | S=8 (4+4) | `322.60 ms` | `100.20 ms` | `39` | `100` | `44.33 / 45.30` | `36.47 / 142.28` | `176 / 1420` |
| `38.0 ms / 800 us`, `1x` | S=2 (1+1) | `252.80 ms` | `53.60 ms` | `22` (5.44s) | `187` | `5.44 / 5.44` | `19.03 / 19.03` | `22 / 355` |
| `38.0 ms / 800 us`, `1x` | S=4 (2+2) | `253.60 ms` | `54.40 ms` | `40` | `184` | `10.75 / 10.92` | `19.37 / 38.62` | `44 / 710` |
| `38.0 ms / 800 us`, `1x` | S=8 (4+4) | `255.20 ms` | `56.00 ms` | `40` | `179` | `21.38 / 21.98` | `20.05 / 79.52` | `88 / 1420` |
| `10.0 ms / 250 us`, `1x` | S=8 (4+4) | `141.00 ms` | `25.00 ms` | `48` (6.30s) | `410` | `6.23 / 6.30` | `2.97 / 12.09` | `48 / 493` |
| `30.0 ms / 250 us`, `4x` | S=4 (2+2) | `160.50 ms` | `89.50 ms` | `96` (3.62s) | `200` (4.47s) | `3.58 / 3.62` | `2.23 / 4.47` | `24 / 50` |

### Four-Dimensional Trade-Off Disclosure

- **Decode gap & rolling floor improve sharply in every regime:** `max_gap` stays `<= 100.2 ms` (well under `250 ms`), and worst 10s rolling count rises `2.6x-5.4x` (holding `>= 40 tok/s` whenever `can_fit_minimum` is feasible).
- **Convoy breaking:** At `S=8`, SRPT drops `first_edit / last_edit` from `97.3%-98.9%` down to `25.2%-25.6%`, and beats legacy `first_edit` in all four `S=8` / `4x` regimes.
- **Total wall / last-edit TTFT trade-off (important for hardware A/B):** In the infeasible fallback (`can_fit_minimum == false`), clamping cold chunks to `HM_MIXED_PREFILL_CHUNK_MIN = 16` (preserving `cand-c-v3c`'s existing floor) increases step count (`176 -> 1,420` at `S=8` startup EMA). Under a linear model where every step pays fixed decode latency, `last_edit` (4th edit TTFT / total wall) increases (`45.30 -> 142.28 s` at `70.4/1.39`, `21.98 -> 79.52 s` at `38/0.8`). Real 3-node mixed steps did not follow this linear model (`128`-row S=8 took `92.28 s`, ~`520 ms/step`), so `HALOMESH_ADAPTIVE_MIXED_ALL` stays opt-in (default `0`). On hardware A/B with `A38` Priority #1 tracing, measure `16`-row step cost before promoting to default; if fixed MoE sweep cost dominates at `16` rows, a follow-up should expose a tunable infeasible fallback floor (`16/32/64/128`).

## Offline Verification Results (CPU 2, `CARGO_BUILD_JOBS=1`)

| Check | Result |
|---|---|
| `cargo fmt --manifest-path control-plane/Cargo.toml --check` | **PASS** (`FMT_OK`) |
| `cargo clippy --offline --manifest-path control-plane/Cargo.toml --all-targets -- -D warnings` | **PASS** (`CLIPPY_OK`, 0 warnings) |
| `cargo test --offline --manifest-path control-plane/Cargo.toml --lib -- --test-threads=1` | **PASS** (`123 passed; 0 failed; 0 ignored; 0 measured; finished in 13.38s`) |
| `cargo test --offline --manifest-path control-plane/core/Cargo.toml -- --test-threads=1` | **PASS** (`4 passed; 0 failed; 0 ignored; 0 measured; finished in 0.00s`) |
| `cargo test --offline --manifest-path control-plane/Cargo.toml --test cache_and_budget -- --test-threads=1` | **PASS** (`12 passed; 0 failed; 0 ignored; 0 measured; finished in 0.07s`) |
| Forward & reverse `git apply --check -C3 --whitespace=error` on delta | **PASS** (`DELTA_FWD_REV_OK`) |
| Forward & reverse `git apply --check -C3 --whitespace=error` on overlay | **PASS** (`OVERLAY_FWD_REV_OK`) |
| Byte-for-byte `diff -ruN --exclude=.git` of `(b8 + v3c_overlay + v3d_delta)` vs `(b8 + v3d_overlay)` | **PASS** (`DIFF_A_B=EMPTY`) |
| Changed file scope (`git diff --name-only HEAD~1 HEAD`) | **PASS** (`control-plane/src/ffi.rs`, `control-plane/src/main.rs` only) |
| `kernels/`, `control-plane/core/`, `http.rs`, `scheduler.rs` vs `cand-c-v3c` | **PASS** (all 4 hashes EXACT) |

## Static, Litter, Slowdown, and Privacy Scans

- **Litter scan** (`find_litter.py --base HEAD~1`): `Total candidates: 0`.
- **Slowdown red-flag scan** (`perf_redflag_scan.py --base HEAD~1`): `No red flags found`.
- **Privacy / PII / path / secret scan** over all added lines in `cand_c_v3d_delta_vs_cand_c_v3c.patch`: `SCAN_HITS=0`.

## Not Run Here

- `http_gateway` and `revocation_purge_contract` integration tests (require `HALOMESH_TOKENIZER_PATH`, unset in this offline environment).
- Lean/Anneal proof verification (`control-plane/core/` unchanged).
- `kernels/` cross-build (`kernels/` unchanged; `cand-c-v3-cross` binaries remain valid).
- Cluster deployment, `ssh`/`scp`, `hipcc`, GPU execution, or live `S=2/4/8` A/B measurement (strictly prohibited here; pending independent cross-model review).
