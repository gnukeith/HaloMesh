# E07 report - architecture integration (sharder admission, names, geometry, bytes)

Lane E07, `work/e07/` in my own worktree only. Inputs read: `cycle/e05` (sharder, gate,
their tests, sanitized bundles), `cycle/public` (ds-stock config/index/README),
`../reference-v8/kernels` (runtime sources, transport header). No weights, no network,
[Local workflow details omitted.]

## Outcome

The pinned target checkpoint ("Spellbreak") is admitted by the real sharder and its byte
accounting closes **exactly**; the only thing standing between it and a PASS from the E05
gate is one stale published field, `model.safetensors.index.json` -> `metadata.total_size`,
which is the stock value carried over unchanged. That field is never read by the sharder and
cannot change a byte that ships. A minimal, reviewable correction to the gate's index-size
check is proposed in a scratch copy; it downgrades **only** the fully explained case.

## 1. Names: public -> sharded

| Set | Count |
|---|---|
| public `ds-stock-model.safetensors.index.json` names | 96,085 |
| `stock.json` bundle names | 96,085 (identical set) |
| `target.json` (Spellbreak) names | 95,925 |
| difference | exactly 160 tensors, all `layers.{0..39}.attn.{wq_a,wq_b,wkv,wo_b}.scale` |

- `wo_a.scale` survives on all 40 text layers; `mtp.*` attention keeps all five scales.
- `gate.classify` accepts every Spellbreak name (0 rejected) and every stock name.
- The sharder keeps the public name verbatim in the manifest (no renaming); per-rank output is
  `rank{r}.{text,mtp,vision}.bin`, Engram tables go to `rank{r}.engram.layer{id}.bin`.
- `build_plan(real_target_spec(), ...)` on Spellbreak metadata: 95,921 resident tensors plus
  4 Engram table tensors = 95,925, sections text 93,254 / mtp 2,401 / vision 266.

## 2. Native precision, no implicit conversion

- Dtype census of the Spellbreak checkpoint: BF16 680, F32 387, F8_E4M3 197, F8_E8M0 47,429,
  I8 47,232 (routed experts are FP4 pairs stored as I8 at k/2 columns).
- Scale counts: 47,429 total = 47,232 routed-expert + 129 shared-expert + 63 attention
  (40 `wo_a` + 8 indexer + 15 mtp) + 4 Engram + 1 `main_proj`. Stock has 47,589 (223 attention).
- The 160 promoted projections are native BF16: the plan dtype equals the checkpoint dtype for
  every tensor, `scale_partner` is `None` for them, and the sharder rejects both a scale on a
  BF16 weight and an FP8 weight without a scale. Stock's profile is **rejected**, not converted.
- The v8 runtime derives precision from the loaded dtype
  (`loader.cpp:1757-1761`, `forward.cpp:1026/1040/1047/1052/1490`), so BF16 attention is a
  supported native path. DSpine2 instead *requires* FP8 (`dspine2.cpp:158`).

## 3. Three-rank geometry

Verified on the full 95,921-tensor plan:

- every non-replicated tensor's slices tile the source exactly once and
  `sum(local_lengths) == source_length`; replicated tensors appear 3x;
- `local_length == prod(local_shape) * itemsize` for all 287,763 rank-tensors;
- attention output groups rotate 2/3/3 with `special = layer % 3` (`group_allocation`);
- Engram: each rank owns 8 of 24 columns, local rows sum exactly to the published
  `engram_num_embeddings` (384,006,168 and 384,016,682), blocks are 15 x 272 B in 4 KiB;
- resident payload per rank 103,777,537,570 / 103,792,139,516 / 103,769,891,514 bytes
  (spread 0.02 %).
- Cross-checked against the v8 loader's own layout rules for 20 representative tensors covering
  every split rule (col/row/group/flat/replicated/Engram-column/P-plan kv): all agree, including
  `loader.cpp:485-516` (embed/head/norm/image/aligner/vision), `638-660` (Engram, main_proj,
  markov head) and `593-609` (hc rows, gate rows, shared experts).

## 4. Byte accounting, Spellbreak vs stock

| Quantity | Bytes |
|---|---|
| Independent model, stock payload | 510,286,023,000 |
| Published `metadata.total_size`, stock | 510,286,023,000 (difference **0**) |
| Independent model, Spellbreak payload | 514,004,832,600 |
| `summarize_plan().unique_payload_bytes` (real sharder) | 514,004,832,600 (agrees) |
| Pinned tree shard sum, stock | 510,296,712,944 (header overhead 10,689,944 = 222,707 x 48) |
| Pinned tree shard sum, Spellbreak | 514,015,508,608 (header overhead 10,676,008) |
| Declared `total_size` in the Spellbreak bundle | 510,286,023,000 (**stale by -3,718,809,600**) |

The gap is exactly the native-precision promotion:
160 weights BF16 instead of FP8 = +3,722,444,800, minus the 160 dropped scale tensors
= -3,635,200, net **+3,718,809,600**. Only `text_attention` differs; Engram tables, routed
experts, mtp, vision and every other family are byte-identical. The 13,936-byte header difference
between the two checkpoints is 160 fewer header entries (~87 B each).

## 5. What the stale size metadata changes - exactly

1. It flips the E05 gate verdict for the pinned target from PASS to FAIL. `INDEX_TOTAL_SIZE_INCONSISTENT`
   is the **only** blocking finding; with `gate.CHECK_INDEX_SIZE = False` the same bundle is PASS.
2. It changes nothing else. `shard_model.py` never reads `metadata.total_size` (only
   `weight_map`); `Checkpoint` validates every tensor's length, offsets, holes, overlaps and
   trailing bytes from the real headers, and the manifest records per-tensor lengths and digests.
3. It is not a payload problem: the pinned shards are consistent with the reconstructed payload
   to within ordinary safetensors header overhead.

## 6. Rejections verified (all on real code, no weights)

Gate: wrong tokenizer blob, wrong revision, wrong architecture, missing required tensor, local
digest contradicting the pinned tree, local file outside the pinned tree, the shipped
digest-conflict control, and both drafters. Sharder `build_plan`: stock profile, scale without
FP8 weight, FP8 weight without scale, wrong dtype, missing required tensor, unknown tensor,
wrong-family names, and target/drafter cross-feeding. `Checkpoint` parser: length contradicting
shape, offsets out of range, hole, trailing bytes, unsupported dtype, missing shard, unexpected
shard, index mapping mismatch, incomplete `.part` download.

## 7. Findings

1. **Blocking (admission):** the pinned target fails the gate solely on a stale published size
   field. Severity is a policy choice, but as written the gate cannot admit the checkpoint the
   department intends to shard. Evidence: `test_pinned_target_is_blocked_only_by_the_stale_size_field`.
2. **Medium (portability, not correctness):** the sharder hardcodes the text-layer precision
   profile (`shard_model.py:1375-1376`, `wo_a_fp8=True, other_fp8=False`). It matches Spellbreak
   exactly and the runtime is dtype-driven, so nothing is wrong for the pinned revision - but the
   sharder is stricter than the engine and would reject a stock-shaped checkpoint with a message
   that misdescribes it ("unexpected scale for BF16 wq_a" for an FP8 weight). Deriving the flags
   from the checkpoint would keep `req()` dtype enforcement and remove the false description.
3. **Low (citation drift in the gate):** `DRAFT_TENSOR_COUNT` is cited as `loader.cpp:2046` but
   the constant is at `loader.cpp:2053`; `WORLD_SIZE` is cited as `L:800` but the check is at
   `802`; `GEOM_SRC` says `runtime_internal.hpp:34-101` but `kNoiseToken` (dspark_noise_token_id)
   is at line 104. All values themselves are correct.
4. **Informational:** the v8 loader validates the manifest `scale_partner` string only for
   drafter routed experts (`loader.cpp:911-916`), so the target's `scale_partner: null` entries
   for native BF16 projections are not a load hazard.
5. **Informational:** drafters stay separate - `.dfly` / `.dspine2` manifest suffixes,
   `HMIDX_SECTION_DFLY/DSPINE2`, and both drafters fail the gate on lineage
   (`DRAFTER_TARGET_LINEAGE_MISMATCH`; dspine2 additionally fails the pinned-repo lineage).

## 8. Proposed minimal correction (scratch copy, not applied)

`work/e07/scratch/gate_patched.py`, diff in `work/e07/gate_index_size.patch`: the index-size
check adds the checkpoint's own native-precision delta (computed from `GEOM`, text layers only)
to the declared size before measuring header overhead. When the residual is ordinary overhead and
the delta is non-zero, it emits advisory `INDEX_TOTAL_SIZE_STALE` carrying the exact byte
explanation; anything unexplained keeps the blocking `INDEX_TOTAL_SIZE_INCONSISTENT`.

It does not weaken identity: revision, repo, tokenizer/template/encoding blobs, architecture,
geometry, semantics, required tensors, name grammar and provenance digests are untouched, and
`test_identity_findings_are_unchanged` proves the blocking set is identical minus that one code.
Only two bundle verdicts move: `target.json` FAIL -> PASS and `target_no_revision.json`
FAIL -> UNRESOLVED (it still has an unresolved provenance finding).

## 9. Limitations / not verified

- No weights and no headers for the target checkpoint exist in my inputs, so shapes come from an
  independent model of the published config plus the documented storage layout. It reproduced the
  publisher's own `total_size` for stock **to the byte** on its first evaluation (no value was
  fitted) and the sharder accepts it unchanged, but it is still a model, not a header read.
- Loader agreement was sampled on 20 tensors covering every split rule, not on all 90 name
  patterns.
- The gate's drafter name tables could not be diffed name-by-name against `loader.cpp` (the
  loader composes names from fragments); their counts match the loader's hard requirement exactly
  (2392 / 2456) and they match the published drafter bundles exactly.
- Nothing here is an L-level performance result; no hardware, no timing, no tok/s.
- The proposed gate patch is unreviewed and unapplied; it needs the mandatory independent review.

## 10. Commands

```
taskset -c 11 python3 work/e07/probe_names.py          # names, scale counts, shard sums
taskset -c 11 python3 work/e07/byte_accounting.py      # payload reconstruction and the gap
taskset -c 11 python3 work/e07/test_e07_sharder.py     # synthetic test of the real sharder
taskset -c 11 python3 work/e07/test_gate_patch.py      # the proposed gate correction
taskset -c 11 python3 work/e07/compare_loader_plan.py  # loader rules vs sharder plan
```

Result of the last full run: `test_e07_sharder.py` **40 tests, OK**, 251.0 s on core 11,
max RSS 449.4 MiB (cap 512 MiB). `test_gate_patch.py` **8 tests, OK**, 6.1 s.

## 11. Focused integration recommendation

1. **Do not touch the sharder for the pinned target.** For this checkpoint it is exact: names are
   preserved, dtypes are preserved, the 3-rank geometry tiles every tensor once, and its own
   `unique_payload_bytes` equals the independent reconstruction.
2. **Take the gate index-size correction to independent review** (independent reviewer included, per the brief).
   It is the only change that admits the pinned target, it moves exactly two verdicts, and every
   identity check keeps its blocking severity. Do not apply it without that review.
3. **Keep both drafters unadmitted.** The pinned drafter declares a different base model and the
   proposed one is not even in the pinned track; neither has evidence of compatibility with this
   target. Keep the `.dfly` / `.dspine2` paths separate.
4. **Do not silently widen the sharder's precision profile.** If a second profile is ever needed,
   derive the text-layer FP8 flags from the checkpoint and keep `req()` dtype enforcement, so a
   scale/BF16 mismatch still fails loudly instead of being converted.
5. **Fix the three citation drifts** in `gate.py` so the contract stays auditable.

## 12. Artifacts (relative to `work/e07/`, sha256)

| File | sha256 |
|---|---|
| `PLAN.md` | 37dec927075448fe0ea8c2f4124f8fdd0f1c0f93140aaada7cb45fe93e637ef0 |
| `geom_model.py` | 48d736407b89c50969a842b56f225874212e423b4a472223e3dee869d9c4c38a |
| `byte_accounting.py` | 45ab2657e29874da3e45cbe89ee916716df2cd710cbf0e92eb4b7f1b3e9baee7 |
| `probe_names.py` | 8478179cea7640b2d39912394f5ef0bfdb738062c1b66e4ed6f45eec6bbeee73 |
| `test_e07_sharder.py` | fa5bc5e5d78e243954003e383cfc4942e79385ba1134a0fa78e6d8c2789eb28a |
| `test_gate_patch.py` | ffbe0f57ff9f90528fcef51cc30289554503526db35aef2d3474dfda444aa0e5 |
| `compare_loader_plan.py` | a6405f387377c85b677d34a7b85e79aed81875e5427e8c229f9a99499ab06e3f |
| `gate_index_size.patch` | 161c3325c95cef16a2fb231189ea065b2956d6782212413d44ec0acdb0a25f8c |
| `scratch/gate_patched.py` | b3ddb55bf3d0bd73bcbab6f513ee06de238f956e502726779e0f77a0b10f557f |

`REPORT.md` is this file. No file outside `work/e07/` was created or modified, with one
exception I must record: importing `gate.py` and `shard_model.py` from the read-only
`cycle/e05` made CPython write a `__pycache__/` directory there. I removed it afterwards and
`cycle/e05` is back to its original seven entries; nothing else under `cycle/` or
`../reference-v8/` was written.
