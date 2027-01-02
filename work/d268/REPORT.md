# D268 REPORT — Y21 reachable caller with the actual verification loop

**Decision to coordinator A.** The portable host caller in `work/d268/caller.hpp` is moved to
the exact pinned Y21 selector (`pinned/y21` manifest
`a52b7fdd24c1ecadf0aaec499d22e0f3a5d6f1506e8d46633e5fa1af31651a17`, patch
`1e60300649ac8ec1f445ba2e8c7e57db80c01cb083722910a0bcaf0cb61f0167`) and actually invokes
the verbatim `verify_one_row` lambda extracted from
`V/runtime/src/forward.cpp:3133-3201`, plus source-extracted
`plan_build_words -> plan_parse_words -> resolve_drafts` and `run_drafts` /
`run_drafts_budgeted` (no mock runner copy). D225's 6542 checks are repeated
(`legacy_checks=6542 failures=0`); the new 409600-history matrix (ordinary,
speculation defaults, explicit K3 active8; S=1,2,3,4,8; greedy/filtered/unfiltered;
accept/first-miss/cancel/EOS/no-effective-proposal) also passes all token, per-token
ring/history, callback, rollback and rank/serial state checks. Final full run:
`checks=20758 failures=0 digest=b52f823964b815c2` (GCC 16.2.1 and Clang 23.1.8 release,
normalized output identical). One explicit obstruction remains, matching A154: Y21's
current verification draw coordinates (`plan.step_id`, `emitted+r`, spec `mix64` seed
vs ordinary `filtered_rng`) do not match consecutive serial ordinary draws; see §5 and
`draw_witness.txt` (failing exit 1, source-bound).

## 1. Inputs, pins, accessibility

Outset verification found no missing referenced input; only designated inputs were read
(`Q/{d225,d247,p8,d230,a154}`, `V=../reference-v8/kernels`,
`H=../reference-v8/control-plane`, `cycle/pinned/{y21,y20}`). `extract.py` verifies
every y21/y20 manifest entry and patch hash, and checks the V runtime files equal the
y21 base manifest entries. `run.sh` verifies `inputs.sha256` (39 read-only paths,
relative to `cycle/`) before and after execution. Observed source pins:

| Source | sha256 |
|---|---|
| y21 candidate `dspine2.cpp` | `eb9aa841fccd49cfe7fef58ad2d3085ec77ed64d0f7531336927298a1e93cb21` |
| y21 candidate `runtime_internal.hpp` | `54b3f2a1798aa1288361a343c1ecd18e9982bb6abc2225b56a131cf6fd3e0026` |
| y21 candidate `engine.cpp` / `forward.cpp` / `spec.cpp` | `eb9c89ef...` / `49c99a73...` / `3c601545...` (identical to V and y20) |
| y20 candidate `dspine2.cpp` control | `32d1685fa78009bb1aa58cce11a5be99acf3ba224972db52615ec23366c75c10` |
| y21 base / V `dspine2.cpp` control | `6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab` |

Artifact hashes are in `manifest.sha256`. `results.txt`
`979c2df86d89046ec40cc120fa20ff7f4443f3c8e346b4f021a4c269794f59e7`;
`draw_witness.txt` `d2922cbd744160ff1d1a84865fd01649a7a182f04cf6b5c58abda71598835462`.

## 2. What changed / how the caller is bound

- **Y21 selector**: `dspine2_mock` calls the extracted y21
  `dspine2_merge_topk(..., false, max_count)` exactly like y21
  `dspine2_allgather_topk` / `dspine2_draft_batch`. Merged cells are poisoned before the
  call; dead rows (`j >= max_count` per block) stay poison and are never read. Extracted
  Y20 (`dspine2_merge_topk_y20`) and original v8/base (`dspine2_merge_topk_v8`) live in
  the same binary as controls.
- **Actual verification**: D225's hand transcription had two source defects corrected
  here: it used forward's `mix64` (with `x += gamma`) instead of spec.cpp `mix64` in the
  lossless verifier, and it omitted the dense-Q branch. `caller.hpp` now binds the
  verbatim lambda lines `forward.cpp:3133-3201` to the exact capture names
  (`r0, batch, sp, plan, s, drafts, count, p_probs, residual`) and invokes it for every
  lossless row; the loop mirrors `forward.cpp:3216-3235` (bonus row, EOS stop, miss
  correction, protocol errors). Direct unit checks exercise sparse accept/correction/
  bonus, invalid `qd` -> `HM_ENGINE_E_PROTOCOL`, and dense-Q accept/bonus.
- **Actual plan/resolve path**: every step calls extracted `plan_build_words` and
  `plan_parse_words` on the wire words; `resolve_drafts` is invoked on spec-verify plans
  (source condition `plan.spec_verify && suffix_limit`) with the extracted `run_drafts`
  path (`&run == &run_drafts`), which calls extracted `run_drafts_budgeted` ->
  `dspine2_draft_batch`; plan words roundtrip including cancel slots is tested.
- **Cancel**: one-slot cancel (`kind=3`, `token_count=0`) is carried through wire plan
  parse/valid_spec_batch and resets the slot on all ranks (releases all prompt pages and
  clears SlotState); source cancel plan roundtrip checked.

## 3. Legacy D225 section (repeat of 6542 checks)

`results.txt` line before new tests: `legacy_checks=6542 failures=0`. All D225 cases run
under Y21 + actual verify_one_row, including the six-to-two wrong-order witness:
stock `ent=1/1/1 status=0/0/0 emitted=2` vs gate `ent=0/0/0 status=9/9/9
inner_rounds=0 gate_rounds=1 gate_bytes=612`; missing-rank gate timeout; sink/callback
controls; agreement-wide 8 rounding modes; merge parity; mode selector/plan rejects;
351 positive steps with sequential oracle rank/state equality. Legacy digest remained
`3b333d6f3bd2a74d` (it hashes tokens/counts; tokens are unchanged in the near-one-hot
mock, while draw words/coordinates are now source-exact).

## 4. Controls and new source-bound evidence

- `merge controls: y21/y20/v8 live parity + dead poison + clamp cells=25536 OK`:
  four shapes (rows 8/16, k 40/1024, depths 1/2/3/8) with finite, sentinel, NaN, ±0,
  subnormal, high-id patterns; live rows exact bit equality across Y21/Y20/v8; Y21 dead
  rows retain `0xDEADBEEF`; depth 0 leaves output untouched; depth 1000 clamps to 8.
- `selector replay controls: y20/v8 vs y21 live stream/state identical OK`: S=2 K3
  filtered accept + first-miss steps identical tokens/events/states across selectors.
- `failure controls: cb-bad and sink-close committed state == serial prefix OK`: on
  callback protocol failure (status 9/9/9) and sink close (term 3), rank-local engine
  KV/history state equals the serial model advanced over the emitted prefix; failure is
  surfaced in status/term, not hidden.
- Full synthetic histories: 8 distinct 409600-token sequences + anchors, FNV digests
  pairwise distinct (`ensure_full_hist` aborts on collision); TokenHistory wrap at 65536
  is exercised through real `TokenHistory::append`; histories are cached once and copied
  for each rank/serial replay (no shortening).

## 5. Workload matrix at 409600 distinct histories

45 configs = {ordinary (flags bit0 clear), spec defaults (adaptive=1,
spec_max_active=3, spec_multi_k=2, dspine2_k=8), explicit K3 active8 (spec_multi_k=3,
spec_max_active=8, dspine2_k=8)} x S={1,2,3,4,8} x mode={greedy, filtered
sparse-lossless, unfiltered sparse-lossless}. Source-derived plan counts all verified:
ordinary 1; spec defaults S1=9, S2/S3=3, S4/S8=1; K3 active8 S1=9 (active<=1 adaptive
bypass), S2/S3/S4/S8=4. Each config forces: accept (2 steps), first miss (draft 0 on
all slots), one-slot cancel (slot 0; cancel plan count 0 vs active slot counts),
EOS at first token (`eos_m=e0`), EOS at bonus row (`eos_m=e0+K`, 24 configs with K>0),
and explicit no-effective-proposal (`no_propose`, plan rows=S, spec_verify=0); 6
spec-defaults configs (S=4,8) also naturally produce no effective proposals.

Aggregated observed (all 45 configs; 294 steps, 1827 committed tokens, 1827 callbacks):

| arm | steps | tokens | verify_one_row calls | rollback rows | draw events | packet bytes (3 ranks) | journal bytes | ring/comps restore bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ordinary | 90 | 309 | 0 | 0 | 206 | 0 | 6,526,080 | 0/0 |
| spec-defaults | 99 | 507 | 186 | 108 | 338 | 19,464,192 | 12,988,800 | 2,280,960 / 884,736 |
| k3-active8 | 105 | 1011 | 638 | 354 | 674 | 60,751,872 | 28,828,800 | 7,476,480 / 2,654,208 |

Every step/rank/slot passed: exact emitted token stream `T`, per-token ring row and
history entry vs incremental serial, full committed state (ring, comp, pages live
content, eng hist, pred, processed/emitted/finished, history end/tail; final full
history vectors and stream) vs incremental serial and across 3 ranks, callback event
order/index/flags/token/step, rollback slot/row/ring/comp counts, plan counts,
spec_verify bit, and cancel page release count (3200 pages per cancelled slot with
409600 prompt). `no_propose` forced = 1 per config; natural no-effective steps = 4
per spec-defaults S4/S8 config.

**Explicit obstruction (source-bound, failing test):** comparing Y21 replay draw
coordinates/words against consecutive serial ordinary draws (A154 contract: token i uses
step `S+i`, emitted `e+i`) gives `DRAW_PARITY tokens=1827 mismatches=712
mode2_unfiltered_words_unknown=609 OBSTRUCTION-FAIL`. Witness (also
`./d268 --serial-draw-test`, exit 1):
`seq=1 step=2 seed=3dfc6e8d4de7f3b8 draws=1 w1=a13a7fc63898cbc6 vs ordinary filtered_rng
step=2 seed=d89958ab331c68c6 draws=1 w1=7c5c5f83d277c74d => FAIL`.
Mechanism: `verify_one_row` hashes `(sp.seed, plan.step_id, seq_id, emitted+r)` with
spec.cpp `mix64` and consumes acceptance/residual draws; ordinary filtered sampling
uses `filtered_rng(sp.seed, step_id, seq_id, emitted+r)` (two forward mix64 calls) and
V unfiltered ordinary uses GPU Gumbel (not modeled on host; 609 words labelled unknown).
Single-token ordinary/no-proposal steps match ordinary filtered coordinates; speculative
multi-token/one-hot/lossless verify steps do not. In this near-one-hot mock both paths
still emit the same deterministic `T` token in all 1827 cases, so state/rollback checks
pass, but A154 already showed tied/near-tied real rows produce different sampled tokens.
Fixing this requires the A154 integration delta (carry serial coordinate, use actual
ordinary sampler in the verification path); not applied here (out of scope, no engine
edits).

## 6. Host cost and unknowns

All timing is host L3 CPU-only, mock device projection (rank-shard top-1024 rows), no
device/weights/HIP. Legacy 351 positive steps (per-rank per-step thread time; overlaps
not additive): propose 1.20us, plan 1.06, plan_wire 1.08, resolve 30.90, gate 66.79,
proj_mock 17.31, packet 235.78, merge 104.22, select 65.35, inner_agree 1928.23,
target_logits 74.76, verify 7967.04, rollback 5.60, commit_cb 6.18; whole-step wall
11.89ms avg (sum 351 steps 4.17s). Legacy mock bytes: packet 249,495,552; hypothetical
trim 79,994,880; plan wire 624,072; gate descriptor 219,348; inner 198,000; journal
94,279,680; ring restore 20,908,800; comp restore 13,639,680.

New 45-config run records per-row copies (total3): projection write, packet copy,
merge output, target-logit fill, journal save, ring restore, comp restore/replay, plan
build, plan parse, history append — example k3-active8 S8 m1: `proj=9,240,576
pkt=36,962,304 merge=3,465,216 tgt=304,066,560 jrnl=12,418,560 ring=3,041,280
comp=1,769,472 plan=12,792 parse=38,376 hist=1,776`; wire bytes for that config:
packet 9,240,576, plan 25,584, gate 10,416, inner 4,248, journal 4,139,520, ring
1,013,760, comp 393,216. Time before first delivered callback event (host mock, rank0
min/avg/max across steps with events) and per completed token (whole-step wall/tokens):
ordinary greedy avg 0.21ms first event, 0.23–0.31ms/token; ordinary filtered avg
1.28–3.05ms first, ~1.86–1.95ms/token; ordinary unfiltered avg 5.2–6.6ms first,
~6.7–7.0ms/token; spec-defaults greedy avg 0.44–0.83ms first, 0.32–0.36ms/token;
K3-active8 greedy avg 1.07–1.50ms first, 0.31–0.34ms/token; sampled spec configs up to
~7.4ms first and ~1.7ms/token (dominated by synthetic full-vocab 129280 sampler loops
and 3-thread rendezvous, not device). Full per-config rows are in `results.txt`.

Unknown / unmeasured (never zero): target GEMM/attention/MoE/head device kernels, target
logit readback and allgather/RDMA wire latency, actual DSpine2 tail GEMM/spine/SWA,
FP32 compression arithmetic, Engram NVMe/IO, HIP launch/sync, tokenizer/text callback
and client receipt, real proposal quality/acceptance distribution, sampled-law
frequency, cancellation/resume races, long-context > window behavior beyond the
synthetic history model, and GPU Gumbel unfiltered ordinary sampling words. No model
speed, hardware gain, or native parity is claimed.

## 7. Reproduction, integration, next test

From `work/d268`: `bash run.sh` (lock 0/core 0, ulimit, output-dir TMPDIR, verifies
inputs before/after, builds g+++clang++ in `mktemp` removed on exit, writes
`results.txt`/`draw_witness.txt`, exits 0). Slowest observed full run ~68s wall
(two compilers, includes legacy + 45-config matrix + witness). Direct witness command:
`./d268 --serial-draw-test` after compiling with the flags in `run.sh` (exit 1 expected).
Portable caller use: run `extract.py <out>` with `CYCLE`, compile including `<out>` and
y21 candidate include dirs, include `caller.hpp`; `Replay::init`/`Replay::step` expose
`StepStats` (stages, copies, wire bytes, event offsets, draws, rollback) and
`SerialModel` supplies incremental serial comparison.

**Integration to A:** replace D225 caller with `caller.hpp` for Y21; keep the failing
draw-parity test as a gate blocker for sampled seeded parity (A154 delta required
before any qualification). **Named next test:** independently review Y21 live-row merge
parity + actual-verify caller on an isolated dev build, then run the D269 ordering
suite and D270 workload arms with real native weights only after A154 sampler-coordinate
fix or an explicit decision to treat draw-coordinate divergence as unresolved; no
target/HIP/device access here.
