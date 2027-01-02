# E07 plan - architecture integration (sharder admission, names, geometry, bytes)

Lane: E07 only, `work/e07/` in my own worktree. Read-only inputs: `cycle/e05` (gate +
sharder + tests + sanitized bundles), `cycle/public` (ds-stock metadata), `../reference-v8/kernels`.
[Local workflow details omitted.]

## Current full path and cost
1. Published checkpoint (48 safetensors shards, `model.safetensors.index.json`) ->
2. `e05/gate.py` identity/provenance admission (no weights read) ->
3. `e05/shard_model.py` `Checkpoint` header parse -> `build_plan` -> byte copy to 3 ranks +
   Engram NVMe tables -> manifest + `.hmidx`.

Cost that matters here is *bytes*, not time: the pinned target currently cannot pass step 2,
and the byte cost of the target's native precision profile is unquantified.

Observed (this session, `probe_names.py`):
- target bundle = 95,925 names, stock bundle = public ds-stock index = 96,085 names.
- Delta is exactly 160 tensors: `layers.{0..39}.attn.{wq_a,wq_b,wkv,wo_b}.scale`.
  `wo_a.scale` survives (40/40). So the target publishes those four projections in native
  BF16 and keeps `wo_a` FP8.
- `index_metadata.total_size` is 510,286,023,000 in **both** bundles, while the pinned tree
  shard sums are 510,296,712,944 (stock) and 514,015,508,608 (target).
- Gate verdicts: target FAIL on `INDEX_TOTAL_SIZE_INCONSISTENT` only; stock FAIL on lineage only.

## Work to remove
1. The unexplained 3,729,485,608-byte gap between the target's declared `total_size` and its
   pinned shards: prove or disprove that it is *exactly* the native BF16 promotion.
2. The ambiguity about whether the sharder's hardcoded text-layer precision profile
   (`wo_a_fp8=True, other_fp8=False`) matches the target, converts anything, or silently
   accepts a different checkpoint.
3. The absence of a byte-exact, weights-free reconstruction of the published payload.

## Assumptions
- Tensor shapes are fully determined by the published config plus the documented storage
  layout (FP4 routed experts stored as I8 at k/2 columns with F8_E8M0 scales at k/32 columns;
  FP8 attention with 32x32 ue8m0 scales; BF16 elsewhere).
- Safetensors header overhead is the only legitimate gap between shard bytes and tensor bytes.
- The gate is the identity authority; the sharder is the structural authority.

## Conditional opportunity and counterargument
If the gap is exactly the BF16 promotion, the target is a genuine, self-consistent checkpoint
whose *published index metadata field* is stale. Then the correct correction is to make the
gate's index-size check *explanatory* (advisory, with the computed reason) while keeping every
identity check blocking, because a stale size field cannot change a single byte the sharder
writes (it never reads `metadata.total_size`).

Counterargument: a blocking self-inconsistency is a legitimate refusal, and downgrading it
weakens a gate. Mitigation: the downgrade is only allowed when the residual is fully explained
by geometry *and* the index file digest matches the pinned tree; anything unexplained stays
blocking.

## Minimal disproof
Build an independent name -> (dtype, shape) model and require it to reproduce the publisher's
own `total_size` for stock **to the byte** (510,286,023,000). If it cannot, the geometry model
is wrong and the delta explanation collapses. Second disproof: run the real `build_plan` on
synthetic metadata; if it raises, the sharder does not admit the target name set at all.

## Exactness
No conversion: plan dtype must equal checkpoint dtype for every tensor; a scale without an FP8
weight and an FP8 weight without a scale must both be rejected. Byte accounting must be integer
only (no float paths). Engram block packing stays 15 x 272 B slots in 4 KiB blocks.

## Independent validation
- `build_plan` (real sharder code) must accept a synthetic Spellbreak-shaped checkpoint.
- The same model must reproduce stock's published `total_size` exactly.
- 3-rank geometry: slices must tile each source tensor exactly once (or 3x when replicated),
  local lengths must equal local shape x itemsize, and attention groups must follow the
  rotating 2/3/3 rule.
- Negative controls: wrong tokenizer blob, wrong revision, wrong architecture, missing tensor,
  payload length/offset mismatch, stock profile against the target spec.

## Future isolated hardware protocol
Not authorized here. On a dev machine with the real checkpoint: recompute
`sum(tensor bytes)` from the shard headers and compare with the index `metadata.total_size`;
that single number decides whether the published index is stale or the shards are wrong.

## Retention and fallback experiment
Keep `work/e07` only. If the explanation fails, the fallback is to leave the gate blocking and
report the residual as unexplained. No shared input is modified; any patch lives in a scratch
copy with a diff and requires independent review.
