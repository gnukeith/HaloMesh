# Y01 REPORT — native-MTP bridge after a corrected token

Lane Y01 (speculative breakthroughs). All artifacts under \`work/y01/\` in this worktree.
No engine file was modified; \`git status\` shows only the untracked \`work/\` directory.
[Local workflow details omitted.]

## 0. Scope deviation (disclosed)

Before I had internalised the input boundary I read four files outside my assignment:
\`cycle/public/params.json\`, \`cycle/public/consolidated.safetensors.index.json\`,
\`cycle/public/ds-stock-model.safetensors.index.json\`, and a directory listing of
\`cycle/public/{flash,gguf}\`. **No conclusion below depends on them.** They were removed
from the artifact set: \`inspect_index.py\` was deleted and replaced by
\`check_native_components.py\`, which reads only \`reference-v8/kernels\` and
\`cycle/public/drafters\`. The consequence is a real gap, stated in section 3.

## 1. Answer to the question asked

A native-MTP bridge after a corrected token is **not implementable in the current
engine, and the blocker is structural rather than a missing feature.**

1. **The proposal is causally ready.** \`DraftGroup::Slot::key()\`
   (runtime_internal.hpp:722-733) reads ring positions \`[pos-n, pos-1]\` and takes the
   anchor row from the block's own values, so a draft anchored on the corrected token
   needs no ring entry at the corrected position. \`k_draft_metadata\`
   (runtime_ops.hip:1972) feeds the anchor to row 0 and \`kNoiseToken\` to rows 1..count-1
   at \`pos+i\`. Post-rejection readiness therefore holds — this is the load-bearing claim
   and it is tested, not assumed (section 4, T1).
2. **The weights are erased by construction.** With a DFly2 or DSpine2 section configured,
   \`load_shards\` deletes every MTP-section tensor and zeroes the section
   (loader.cpp:2056-2060); \`build_model_table\` then sizes \`w.layers\` to \`kLayers\`
   (loader.cpp:1743). \`mtp_seed\` no-ops and \`dspark_draft_batch\` returns
   \`HM_ENGINE_E_INVALID\` when \`w.layers.size() < kLayers + kMtpLayers\` or
   \`mtp_main_proj\` is absent (spec.cpp:252, 355). Every \`mtp_seed\` call site is gated on
   \`!e.w.has_ext_draft()\` (forward.cpp:2992, 3005, 3317).
3. **The two components would collide by name.** The DSpine2 draft checkpoint carries its
   own three stage layers named \`mtp.{0,1,2}.*\` — the same namespace the target's native
   MTP uses — and duplicate tensor names are a hard load failure
   (\`if (!w.tensors.emplace(t.name, tr).second) return load_fail(...)\`, loader.cpp:2242).
   That is almost certainly why the MTP section is erased rather than merely unused.
4. **The hidden-state layout also differs.** \`mtp_seed\` reads \`main_hidden\` at stride
   \`kMtpLayers*kHidden\` (spec.cpp:260), but DSpine2 mode writes the same source layers
   37/38/39 at stride \`kDspine2AuxLayers*kHidden\` with an offset shift
   (forward.cpp:1890-1898). The data is present; the indexing is not compatible. This is a
   stride/offset parameter, not a data gap.

## 2. What the engine already does post-rejection (traced, not assumed)

* Verify: V = K+1 rows in one forward, then \`verify_one_row\` (forward.cpp:3113) — greedy
  compare, one-hot proposal, or exact rejection sampling \`u*q_d < p_d\` with the residual
  \`max(p-q,0)\` normalised, plus a pure-target bonus row.
* \`valid_rows = spec_valid_rows(count, emitted)\` (runtime_internal.hpp:1671), then a
  transactional rollback of window ring, compressor state, pages and engram history
  (forward.cpp:3240-3289), \`s->processed += valid_rows\`, \`observe(count, valid_rows)\`.
* The MTP ring is seeded **only** for committed rows: \`mtp_seed(e, valid_rows, ...)\` on the
  single-run path (forward.cpp:3290) and \`committed_only\` on the multi-slot path
  (forward.cpp:3318, spec.cpp:306-311). This is what keeps the ring clean.
* The next round re-enters the configured drafter (spec.cpp:1134 \`plan_drafts\` →
  \`run_drafts\`/\`run_drafts_budgeted\`), or, when \`backed_off()\`, drafts nothing and probes
  with one draft every \`kDraftProbeSteps\` steps from the same expensive drafter
  (runtime_internal.hpp:626-678).
* There is already a model-free proposer in the same slot: the suffix/n-gram path
  (spec.cpp:1160-1180), which "always wins" for long matches. Any bridge competes with it.

## 3. Native components per checkpoint

Command: \`taskset -c 5 python3 work/y01/check_native_components.py\`

| Checkpoint | Tensors | Loader expects | Native MTP (\`mtp.N\` + \`main_proj\` + \`markov_head\` + \`confidence_head\`) | DSpine2 stage set |
|---|---|---|---|---|
| \`public/drafters/dspine2\` | 2456 | 2456 (loader.cpp:2049) | **absent** (\`mtp.0.main_proj.weight\`, \`mtp.2.markov_head.head.weight\`, \`mtp.2.confidence_head.proj.weight\` all ABSENT) | present: 2449/2450 names the loader binds (the 1 residual is an expander artifact, \`mtp.0.ctx_slot_init.up.\`) |
| \`public/drafters/dfly2\` | 2392 | 2392 | **absent** | n/a — 40-layer trunk \`model.layers\` (2370), \`model.hidden_correction\` (17), \`model.mtp_fusion\` (4), \`model.final_norm\` (1) |

Readings:

* The DSpine2 drafter **is** an MTP-shaped three-stage module: \`mtp.0/1/2\` (816/801/802
  tensors) plus \`aux_hidden_fusion\` and \`selected_prefix_bridge\`. Its stage layers use the
  target's MTP naming, which is the collision in section 1.3.
* The \`mtp_fusion\` in both drafter configs is a **drafter-side** fusion module
  (\`mtp.0.mtp_fusion.*\`, \`mtp.0.slot_conv.*\`, \`mtp.0.ctx_slot_init.*\`, used at
  dspine2.cpp:1572-1645), fed by the target's aux hidden states — not the target's own
  next-n layers. "native MTP" in the drafter configs and "native MTP" in the target
  checkpoint are different components.
* **Gap:** whether a *target* shard ships \`mtp.{0,1,2}\` plus \`main_proj\`/\`markov_head\`/
  \`confidence_head\` cannot be answered from my assigned inputs. It needs the target index,
  which is outside this assignment. The engine requires exactly those names when no draft
  section is configured (\`get()\` failures abort the load, loader.cpp:1747-1900), and
  \`build_model_table\` treats \`main_proj\` and \`markov_head\` as optional — so a target
  without them loads but has no usable native-MTP drafter.

## 4. Prototype

\`work/y01/hm_mtp_bridge.hpp\` (505 lines) + \`work/y01/test_hm_mtp_bridge.cpp\` (642 lines).
CPU-only, no dependencies. It reproduces the proposal/verify/correct/rollback laws with
fixture models; it does not predict real acceptance.

\`\`\`
cd work/y01
taskset -c 5 g++ -std=c++20 -O2 -Wall -Wextra -o test_hm_mtp_bridge test_hm_mtp_bridge.cpp
ulimit -f 16384; taskset -c 5 ./test_hm_mtp_bridge
\`\`\`

Result: **107 checks, 0 failures.**

| Test | What it pins down | Negative control |
|---|---|---|
| T1 readiness | After a forced early rejection (valid=1) and a forced late rejection (valid=5) the ring holds only committed rows: 0 aliased and 0 missing window reads over a 300-round clean run | Seeding the rejected rows produces exactly \`(V-valid) x kMtpStages\` aliased window reads (15 and 3, matching the aliasing arithmetic of \`pos & 127\`) and changes the proposal |
| T3 no altered law | The bridge calls the same \`MtpProposer\` with the same state as a DSpark-only configuration; proposals are bit-reproducible and q is recorded per depth | n/a (identity check) |
| T4 greedy parity | no-spec, block-drafter, DSpark-only and bridge paths are all prefixes of the same 800-token no-spec greedy sequence | A contaminated-ring run is still a prefix: the corruption is confined to the proposal path (7245 aliased reads, parity intact) |
| T5 sampled law | 200k single-row trials: emitted distribution within 1.80 sigma of the target, accept rate 0.4007 vs 0.3989 expected, replay oracle rejects 0 tokens | reuse-accept-uniform 71.6 sigma; misrecorded q 380 sigma; wrong RNG stream 2065/4000 oracle rejections |
| T6 proposer mistakes | q=0 proposal and out-of-vocab proposal both return protocol errors; greedy proposals carry no q, sampled ones carry m rows | n/a (guard checks) |
| T7 causality | The proposal is a pure function of the pre-reveal state and does not move when the target continuation changes | A peeking proposer produces different proposals for two continuations |
| T8 cost | Cost shape and constants from \`cycle/a01/hm_continue.hpp\`; m=0 reduces exactly to the no-spec rate; the two proposers differ only by the per-depth tail step | n/a (identity checks) |
| T9 end-to-end sampled | All three paths run 300 rounds with the law intact and zero aliased ring reads | n/a |

## 5. Cost crossover (structure from source, magnitudes unmeasured)

Constants are a01's Q16 dimensionless values; a01 states "Nothing here is measured". The
native-MTP trunk is a single pass over its rows with **no per-depth tail step**
(\`dspark_draft_batch\` runs \`kMtpStages\` over all rows once, then a cheap sequential
Markov head), so its trunk terms are carried as parameters, not numbers.

| Block drafter (K=5) acceptance | Block rate (tok/unit) | Bridge m=1 break-even | m=2 | m=3 |
|---|---|---|---|---|
| 0.3 | 0.000010 (below the no-spec rate 0.000014) | 0.0000 | 0.0000 | 0.0000 |
| 0.5 | 0.000013 | 0.1361 | 0.2124 | 0.2792 |
| 0.7 | 0.000020 | 0.6973 | 0.5624 | 0.5635 |

Reading: in a01's cost shape the **marginal verify row \`v\` dominates a round**, not the
trunk. The bridge's advantage is therefore mostly a *draft-length* effect — paying 2 verify
rows instead of 6 — not a trunk-cost effect. At equal acceptance a 1-candidate bridge round
costs exactly what a 1-candidate block round costs (\`tail*(m-1) = 0\`); the two only diverge
for m >= 2. The backed-off probe window (three zero-draft rounds plus one drafter round)
scores 0.000015 tok/unit against 0.000018 for a per-round MTP candidate at equal acceptance.

## 6. What is not established

* **Speed is unmeasurable in this lane.** No hardware, no timings, and cross-patch timing
  inference is forbidden. Nothing above is a tok/s figure.
* **Acceptance is synthetic.** Every acceptance number comes from the fixture target or is a
  parameter of the cost model. No real acceptance, and no workload demand, is modelled.
* **The cost constants are a01's offline calibration**, not measurements, and the MTP trunk
  cost relative to the reference drafter is unknown here. The break-even table is a
  sensitivity analysis over that unknown, not a prediction.
* The prototype's RNG is a stand-in. It validates the sampling *law*, not bit-parity with
  the engine's generator.
* For \`temperature > 0\` the bridge changes how many tokens each round emits, so the RNG
  stream derivation (\`s->emitted + r\`) shifts and sampled token sequences differ from the
  drafter path. That is expected; losslessness there is distributional, and T5 tests the
  distribution, not a fixed sequence.

## 7. Smallest next implementation, and blockers

1. Namespace the draft-side stage tensors (for example \`ds2.mtp.N.*\`) so target MTP and
   draft MTP can coexist in \`w.tensors\`; stop erasing the MTP section when a draft section
   is present. This is the enabling change and it is loader-only.
2. Give \`mtp_seed\` an explicit aux stride/offset so it can read the DSpine2-mode
   \`main_hidden\` layout (stride \`kDspine2AuxLayers\`, offsets for layers 37/38/39).
3. Reserve \`mtp_ring\` in ext-draft mode (workspace.cpp:118 allocates it only when
   \`!ext\`) and add a per-slot proposer choice in \`plan_drafts\`/\`run_drafts\` for slots
   that just rejected.
4. Only then measure. The first experiment should be the backed-off probe slot, where the
   alternative today is one full drafter round every four steps.

Dependencies: the target-side availability question (section 3) needs the target index,
which is outside this assignment. Any cluster-side experiment needs owner approval and the
\`ops/AGENTS.md\` pre-deploy review gate; nothing here is deployable.

## 8. Retention and fallback

If a measured acceptance test shows the bridge losing, keep sections 1-3 (they are
source-level facts independent of acceptance) and delete the scheduler. The fallback
experiment is the probe-slot variant in section 7.4, which is the cheapest possible test of
the mechanism and the one with the clearest alternative.

## 9. Artifacts

| File | sha256 |
|---|---|
| \`work/y01/hm_mtp_bridge.hpp\` | 7ad49ff5dd01cbec3cc702756a9df427ed29d3fa421da80e1cbc077a4327a3a8 |
| \`work/y01/test_hm_mtp_bridge.cpp\` | c1de215d578a420937f8046c5e4f8f4ba39837040f37415a46fe4ebc8e1e9c07 |
| \`work/y01/check_native_components.py\` | d5411825545eb5e61c07bb5eee9aff239eba4a96587d25bd111fa8696de80b1e |
| \`work/y01/PLAN.md\` | d3b649c9819037835a1ca868655b2341cf7235a829d9360e29544d0b650e13f7 |

\`test_hm_mtp_bridge\` is a build product and is not part of the deliverable.
