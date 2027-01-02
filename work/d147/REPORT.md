# d147 REPORT: Exact W2 live list inside activation (CPU replay)

## Decision
**Yes, an exact W2 live list can be produced in the activation operation without changing arithmetic**, but the useful form is layout-dependent:
- Native unpermuted routed MXFP4 W2 can skip only a whole 32-column block g when all 32 mask bits are zero (plus force/unsafe escalation). For the v3 uniform per-neuron fixture, that saves only `0.000011%` (s=0.70), `0.55%` (s=0.85), `3.43%` (s=0.90) of W2 bytes, not 70 to 90%.
- Per-neuron skipping requires a lossless layout permutation like the supplied v4 layout (nibble chunks keyed by group g, 128-row tile, residue j; scales still shared per (g,row)). Then per-neuron live lists can skip nibble reads, but logical scale loads duplicate across live residues unless L1/L2 absorbs them.
- A single-pass fused entry-owned CTA, a dense-grid mask-only activation epilogue, and a mask-only separate compactor are all bit-exact on the replay. Atomic append without ordering is not exact. Static force bits and `safe_min_exp` escalation are mandatory for exact NaN and signed-zero behavior.
- No hardware/full-model speed is claimed. The strong conditional gate is: with W2 phase fraction f, W2 speedup s, added cost h, total `1/(1-f+f/s+h)`; ≥3x requires `f(1-1/s)-h ≥ 2/3` (and necessarily `f ≥ 2/3+h`).

## Inputs, pin, and limits
- Assigned inputs only: neurons root `*.txt`, `src/`, `manifest.sha256`, and `runs/w1_relu2_fused_v3_bench.txt`. `prior/` and other run logs were not read.
- `manifest.sha256`: 42 assigned entries verified with `sha256sum -c` (all OK). Supplied pin label `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59` is not a local git object in this worktree; source identity therefore rests on the verified manifest hashes, not the pin label.
- CPU only, single writer, core 5, strict IEEE FP32 (`-ffp-contract=off -fno-fast-math -frounding-math`, FTZ/DAZ cleared), executable under `work/d147` only. No HIP build, hardware, network, service, or checkout edit was performed.

## v3 failure reconstruction: real parity vs harness error
Executable: `reconstruct_v3.py` on the assigned v3 log (`v3_reconstruction.log`):
```
V3_LOG result_points=8 special_points=2 parity_points=10 final_parity=FAIL
nonzero_diff_fields=0 speed_fail_points=5 result_fail_lines=5
zero_err_result_points=8 special_bits_ok=2/2
speed_gate_mismatch=0 fused_alias_mismatch=0 saved_mismatch=0
V3_CLASSIFICATION real_output_parity_mismatch=0 harness_failure=speed_folded_into_parity_label
```
Source evidence: `src/w1_relu2_fused_v3/w1_relu2_fused_v3_bench.hip:1332-1335` sets `point_ok = parity_ok && speed_ok` and clears `all_parity_ok` on a speed failure; `:1442-1447` prints and returns `parity=FAIL` from that combined flag. Every observed diff field is zero; SPECIAL `0x0e` matches `kErrScaleNaN|kErrNonFiniteInput|kErrNonFiniteCompute` (`spec.hpp:121-125`, `bench.hip:1414-1417`). The five failures are speed-gate failures (one M=4 near tie at 0.995x; all M=1 at 0.930 to 0.977x), not parity mismatches.
Caveat: v3 still only proves parity among research kernels and a shared spec oracle, not native BF16 activation/MXFP8/native W2 parity.
Negative control: mutating one diff field to `1/0/0` makes `reconstruct_v3.py` exit 1.

## Published implementation vs research kernels, routed MXFP4 vs shared/dense BF16
- **Dense/shared BF16 published activation** (`official-mlp.txt:25-35`): input converted to F32; `clamped = 16 * tanh(x/16)`; `relu = maximum(0, clamped, PropagateNan.ALL)`; `(relu*relu).to(out dtype)`. One BF16 cast after the square. Dense/shared `w2` is BF16 `RowParallelLinear` (`official-mlp.txt:72-108`); no block-32 scale grouping and no supplied sparse BF16 W2 kernel.
- **Routed MXFP4 published path**: `MistralLatentMoE` selects `CLAMPED_RELU2_NO_MUL` with clamp scale 16 (`official-moe.txt:364-365`). The supplied routed activation helper (`official-moe.txt:195-199`) computes F32 tanh, casts clamped to input dtype (BF16), then `relu(...).square()`, a BF16 rounding point before the square. Routed weights are packed E2M1 + per-32 UE8M0 scales (`official-mxfp4_routed_experts.txt:82-94,306-319`), with dynamic MXFP8 activation quantization (`:165`) and padded zero rows/scales (`:93-94,154`). The actual Blackwell FlashInfer CuTe activation/W2 kernel is not in the supplied source; its exact accumulation order, NaN handling, and cache behavior are unknown.
- **Research kernels**: v3/v4 use F32 activation `w1_relu2_f32` (`w1_relu2_fused_v3_spec.hpp:396`) and F32 `mid`, and a lossless permuted MXFP4 v4 layout (`relu2_w2_v4_spec.hpp:14-30,90-109`). They are not the published native path.
- Exhaustive BF16-input replay (`results.log` `ACT_SEMANTICS`): dense vs routed BF16 outputs differ on 448/65536 inputs; both are BF16-zero where research F32 is nonzero on 1024/65536 inputs; native activation never emitted `-0` (0/65536). Examples: `y_bf16=0x3e1f` gives dense `0x3cc50000` vs routed `0x3cc60000`; `y=2^-70` gives dense/routed `+0` vs research F32 `0x00000200`. Feeding native outputs through the list producer gives exact list/consumer parity; at `y=2^-70` native lists exclude the group (count 1) while research F32 lists include it (count 2). Live-list parity alone is insufficient: the same live predicate with the two native rounding points produces different W2 output bits (`0x3cc50000` vs `0x3cc60000`).

## Exact W2 live-list contract
For entry z/expert e, group g in [0,G), residue j in [0,32), active rows t:
- `mask[g]` bit j is force if any W2 output-row weight at (g,j) is non-finite; else active if any token activation is nonzero (`bits & 0x7fffffff != 0`).
- `unsafe[j]` is set if any active nonzero activation has non-finite bits, exponent field 0, or exponent field < `safe_min_exp[e][g*32+j]`. `safe_min_exp` is computed from W2 weight floors (`relu2_w2_v4_spec.hpp:554-578`). `unsafe[j]` forces bit j into every group mask (full replay of neuron j).
- `counts[z][j]` and ascending `glists[z][j][0..count)` list live groups; only the active prefix is semantic. `order[z]` is the deterministic snake-drafted pair order (`relu2_w2_v4_spec.hpp:643-720`).
- W2 consumer replay uses strict `fmaf` over live groups ascending, then fixed 32-neuron tree reduction steps 16,8,4,2,1 (`relu2_w2_v4_spec.hpp:5-8,816-860`).

## Variants compared (all exact unless noted)
| Variant | Where list is produced | List form | Launches | Sync / atomics | Mid reread | Static shared max | Notes |
|---|---|---|---|---|---|---|---|
| Reference / separate from mid (`build_separate_from_mid`) | Extra builder reads `mid` (v4 bridge style, `flash_combined_layer_v4_gfx1151.hip:148-268`) | masks+counts+glists+order | 2 | none; kernel boundary | all `mid` rows | 1,028 B + no LUT | 192 KiB BF16 / 384 KiB F32 reread at 40 active rows |
| Separate mask compactor (`build_separate_mask_compactor`) | Activation writes masks+unsafe; tiny builder reads only them | masks+counts+glists+order | 2 | none; kernel boundary | 0 | 1,028 B | reads 10,944 B instead of 192 to 384 KiB mid |
| Fused entry CTA (`build_fused_entry_cta`, W4/W8) | Same activation op; one CTA owns all G groups, shared `s_masks`, one barrier, 32 threads compact | masks+counts+glists+order | 1 | 1 barrier/CTA; shared atomics only on unsafe | 0 | 3,076 B max (2,352 B at G=75) | Grid only U CTAs (36 vs 675 dense CTAs): occupancy risk unmeasured |
| Fused dense grid masks (`build_fused_dense_grid_masks`) | Dense v3-style grid emits raw masks + per-entry unsafe word | group masks only; W2 scans ascending g | 1 | LUT barrier/CTA; global atomicOr only on unsafe (worst 2,700) | 0 | 2,048 B LUT | Smallest metadata; 675 CTAs; W2 loops over G masks |
| Atomic per-neuron bitset (`build_dense_grid_atomic_bitset`) | Dense grid writes `atomicOr` bit g per live (g,j) | per-neuron bitset + unsafe | 1 | worst 86,400 global atomics | 0 | 2,048 B LUT | Exact via ctz ascending scan or full G for unsafe; contention unmeasured |
| Atomic append descending (`build_atomic_append_descending`) | Negative control | unsorted glist | 1 | global atomics | 0 | n/a | Fails exactness; see controls |

Replay results:
- `VARIANT_PARITY cases=120 all_exact=1`: all exact variants match the reference folded masks, counts, glist active prefix, and order; tail poisoning is ignored.
- `EXHAUSTIVE_LIST_PATTERNS G=6 states=4^6 checked=4096`: all zero/safe-active/unsafe/force patterns exact.
- `CONSUMER_PARITY cases=80 total_bit_diffs=0`: dense W2 vs gated-list vs mask-scan vs bitset-scan W2 outputs bit-exact across all active rows/output rows, including NaN/Inf/subnormal/-0 synthetic inputs.
- Tail prefix test: `prefix_diffs=0 tail_diffs=2 consumer_diffs=0`; active-prefix contract works; whole-array comparison would be a harness error.

## Negative controls (evidence that exactness constraints are real)
1. **Drop force bit** with NaN W2 weight and zero activation: canonical `0x7fc00000` (NaN), mutated `0x00000000` (`finite_lost=1`).
2. **Drop `safe_min_exp`** with subnormal weight `-2^-128`, normal activation `2^-87`, zero group1: canonical `+0` (`0x00000000`), mutated `-0` (`0x80000000`). Signed-zero sign flips even with all weights finite.
3. **Out-of-order atomic append**: ascending `[1, 2^24, -2^24]` gives `0x00000000`; descending append gives `0x3f800000` (1.0), `glist_prefix_diffs=2`.
4. **Poisoned glist tail** to `0xFF` past count: consumer unchanged; prefix exact; whole-tail differs.
5. **Excluded activation mutated** to nonzero: inactive validation clean `0`, mutated `1`, list mask diffs `1`.
6. **v3 parser mutation**: injected nonzero diff field exits 1.

## Costs, passes, resources, layout, and sparsity (full rank geometry U=36, G=75, N_w2=1536)
- W2 per expert per rank: `1,958,400 B` (nibbles `1,843,200` + scales `115,200`); per 32-group `26,112 B` (nibbles 24,576 + scales 1,536); per-neuron nibble chunk `768 B`; per-neuron logical scale load `1,536 B` (`COST_GEOMETRY`).
- Recurring metadata: masks `10,800 B`, unsafe `144 B`, fixed glists `86,400 B`, counts `2,304 B`, order `576 B`; total lists `89,280 B`; uint32 neuron bitset `13,968 B`; uint64 variant `18,576 B`. At U=10/36/40, masks=3,000/10,800/12,000 B and glists=24,000/86,400/96,000 B (`COST_METADATA`, `COST_U_SCALE`).
- Tensor passes: 40 active rows = `192,000 B` BF16 mid or `384,000 B` F32 mid. Separate full builder rereads that; mask-only builder reads `10,944 B`; fused activation/list producers reread mid 0 B. These are pass counts, not measured times (`COST_TENSOR_PASSES`).
- Prefix packing vs fixed stride: fixed glist+counts reaches 88,704 B; prefix-packed + offsets at live density p=0.1 is 13,248 B, at p=0.3 30,528 B, at p=1.0 91,008 B (extra offsets make full density larger). Prefix sum adds 32 prefix operations/entry and offset metadata (`COST_PREFIX`).
- Static shared memory: v3 LUT 2,048 B (`w1_relu2_fused_v3_spec.hpp:101-102`); v4 builder `s_masks[256]` + `s_unsafe` = 1,028 B (`relu2_w2_v4_gfx1151.hip:731-732`); fused entry CTA max 3,076 B (2,352 B dynamic at G=75); no private scratch required. Register pressure not measured on hardware; entry-CTA adds safe-field/classify state and compaction loop registers to the W1/activation wave, and dense-grid mask path adds the same per-element classification but no compaction state.
- Launch/sync/atomics: fused = 1 launch; separate builder = 2 launches; entry CTA = 36 barriers (one per entry); dense mask path = 675 CTA LUT barriers + worst 2,700 global unsafe atomics; bitset = worst 86,400 global atomics. Cleanup: no per-step allocation needed if metadata is fixed-layout; separate builder needs its own launch/error check. Failure cost: outputs must be poisoned or validated and error flags checked; no silent fallback. Native layout inversion/padding and peak pack memory are not included here; any v4-style permutation must invert nibbles+scales exactly and zero-pad native shards (`official-mxfp4_routed_experts.txt:82-94,190-205,306-319`), and packing cost/peak must be charged separately.
- Sparsity (independent per-neuron fixture controlling v3 `s`): native unpermuted block skip probability `s^32` = `0.00001104` / `0.00551322` / `0.03433684` at s=0.70/0.85/0.90. Permuted per-neuron nibble skip + logical scale reload gives total W2 byte speedups `1.181x` / `2.361x` / `3.542x` at s=0.70/0.85/0.90; with ideal cache reuse of shared scales `2.931x` / `5.008x` / `6.626x` (`COST_SPARSITY`). Thus the scale-reload/cache model decides whether per-neuron gating is worth it, and native block gating is near-useless for uniform per-neuron sparsity.

## Performance gate (L1 math; no hardware claim)
- Directive formula: `T = 1/(1-f+f/s+h)`. `T ≥ 3` iff `f(1-1/s)-h ≥ 2/3`.
- Necessary condition: `f ≥ 2/3 + h`. Even an infinitely fast W2 cannot deliver 3x whole-step if W2 is less than two-thirds of the step and list cost is nonnegative. Required `s` at h=0: f=0.75 → ≥9.0x; f=0.8 → ≥6.0x; f=0.9 → ≥3.857x; f=1.0 → ≥3.0x. h=0.01 raises the thresholds (for f=0.9, s ≥ 4.56x).
- For baseline vs candidate commits per step b,c and whole-step ratio r, report `c/(b*r)` including misses; do not assume b=1 for a speculative baseline. No b,c,r, f, or s was measured here.
- Competing explanation for any apparent win: the v3 fixture's per-neuron zeros do not translate into native block-32 skips (`s^32`); apparent speedups may come from omitting scale metadata or misattributing list-build cost, not from avoiding W2 weight reads. The strongest qualified controls are the supplied v4 gated W2 (conceptually) and native CuTe/dense W2, neither runnable here.

## Evidence levels and unknowns
- **L1 math**: 3x conditions, byte/atomic/barrier counts, `s^32` probability.
- **L2 simulation**: exact list predicates, IEEE signed-zero/NaN/underflow negative controls, dense vs routed BF16 rounding boundary search, full-rank cost model.
- **L3 host**: compiled C++20 executable run under strict IEEE; Python v3 log parser run.
- **Not verified / unknown**: native FlashInfer CuTe activation/W2 internals and accumulation order; device tanh rounding (host model uses `std::tanh`, not libdevice); native MXFP8 dynamic quantization scale/tie behavior; cache reuse of shared scales; register allocation/occupancy/spills on gfx1151; actual f, s, h, S=1/2/4/8 concurrency, expert overlap, cold prefill, whole-step/full-model/per-session speed; real checkpoint weights; layout inversion/padding pack runtime and peak memory; failure-path latency; sampled RNG parity. No hardware, weights, or full model supplied.

## Handoff: coordinator E/ME10
Recommended smallest next implementation: add the **exact activation-epilogue masks + unsafe word** (one global unsafe atomicOr per entry only on exceptional inputs) and a **mask-only compactor** that reads 10,944 B metadata instead of mid; keep the separate full builder as control. Before hardware, verify the published CuTe routed activation/W2 activation quantization source and its exact accumulation/tree order, and verify native layout pack/unpack including scales and padded shards. Fused entry-CTA is the single-pass fallback only if measured occupancy/barrier cost is acceptable; atomic append must never be used without ascending-order repair. Retain fail-fast errors and no silent fallback.

## Reproduce
From `work/d147` (run compile/execute serialized with the assigned core 5 lock/taskset and limits):
```
g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -frounding-math \
  -Wall -Wextra -Wpedantic -Wshadow -Werror w2_live_replay.cpp -o w2_live_replay -lm
./w2_live_replay > results.log
python3 reconstruct_v3.py < <assigned-neurons-root>/runs/w1_relu2_fused_v3_bench.txt > v3_reconstruction.log
```
Artifacts: `PLAN.md`, `w2_live_replay.cpp`, `w2_live_replay`, `reconstruct_v3.py`, `results.log`, `v3_reconstruction.log`, `REPORT.md`, `checksums.sha256`.
Largest artifact: `w2_live_replay.cpp` 68.7 KiB (70,354 B); `results.log` 4.4 KiB (4,551 B). Host replay measured `RSS_KB=4692`, `ELAPSED=0.01` under `ulimit -v 460800` (450 MiB) and core-5 serialization. No temp files or services left.
