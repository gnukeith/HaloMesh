# D272 PLAN — independent synthetic rank completeness

Owner: `work/d272` only. Lock/core: 4. Coordinator F is integration owner and consumer.
[Local workflow details omitted.]
traces, or production edits.

## Inputs verified at outset (all accessible; none missing)

- `Q = /tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1`
- `Q/d241` manifest rc=0; `Q/d242` manifest rc=0; `Q/md6` manifest rc=0; `Q/d222`
  manifest rc=0.
- `V = /tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`,
  `V/runtime/src` and `V/transport/src|include` readable.
- `cycle/pinned/f20/manifest.sha256` sha256
  `5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a`,
  `sha256sum -c --quiet` rc=0.

## Falsifiable hypothesis and rival

H1 (current code): the pinned f20 candidate's real `inline_pick_batch`
(`collectives.cpp:873-943`) marks a peer rank present from decoded payload bytes
(`local < shard_size && isfinite(score)`) after an aggregate `exchange_inline` status
`HM_ENGINE_OK`; a fake transport returning `HM_ENGINE_OK` without an overwrite leaves
zero bytes that decode as score `+0.0`, local `0`, token `offset[rank]` (43104 or 86208)
and `ranks_present=7`.

H2 (actual transport): from `V/transport/src/rdma_fabric.cpp` `exchange_inline`
(lines 4262-4352) and the inline state helpers (1974-2055), `HM_TRANSPORT_OK` is
returned only after every peer link reports `hm_rdma_inline_ready(state, seq, length)`
for the current sequence and exact `exchange->length`; missing, truncated, stale-seq,
duplicate-seq, wrong-length, or duplicate-peer-identity writes fail before
`HM_ENGINE_OK`. A delivered all-zero 6-byte packet is a legitimate payload and is
byte-identical to an unwritten zero buffer; only completion metadata (sequence, exact
byte length, link identity) distinguishes delivery from absence.

H3 (adapter): requiring affirmative per-exchange transport evidence (fresh completion,
exact expected bytes on both links, distinct mapped peer ranks, consecutive sequence)
before retaining `ranks_present` makes all missing/stale/duplicated/truncated success
cases fail closed while preserving legitimate zero score, valid zero id and score `-0`.

## Falsifiers

- H1 falsified if any adversarial fake-transport success case (missing overwrite,
  stale exchange, duplicated ranks, incorrect count) causes `inline_pick_batch` to
  return an error or leave `ranks_present != 7`; or if a legitimate zero score / zero
  id / `-0` case is rejected.
- H2 falsified if the source-derived transport model returns `HM_TRANSPORT_OK` on a
  missing/truncated/stale/duplicate/wrong-length write, or accepts duplicate peer ids;
  or if a legitimate zero payload with valid completion is rejected.
- H3 falsified if the adapter accepts any invalid-evidence case (returns OK or leaves
  a nonzero `ranks_present`) or rejects any valid-evidence legitimate case.

## Experiment

1. Extract verbatim source slices from the pinned f20 candidate and V transport:
   `inline_pick_batch`, `split32_extents`, tag encode/decode, inline
   init/accept/ready/consume. Bind every input and slice by sha256.
2. Compile the extracted real `inline_pick_batch` with a fake `exchange_inline`
   dispatcher and run all required cases at rank 0 (and reverse link order ranks 1/2):
   legitimate zero score, valid zero id, score `-0`, missing overwrites, stale
   exchange, duplicated ranks, incorrect count, one failed rank, plus conforming
   baseline.
3. Compile the extracted real transport inline state helpers and run a source-derived
   transport model proving what `HM_TRANSPORT_OK` actually guarantees; include
   missing, truncated, stale/duplicate seq, wrong length, zero payload, duplicate peer.
4. Compile and run the smallest synthetic-only adapter (`rank_evidence_adapter.hpp`)
   over the same traces/evidence: valid evidence preserves legitimate zero cases;
   any missing/ambiguous evidence clears trace presence and returns protocol error.
5. Verify with an independent Python verifier that expected vs observed statuses,
   masks, tokens, score bits, evidence logs, and negative controls match; run two-edit
   checks that removing evidence gating flips the negative controls.

## Command and limits

All compile/compute under
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4 taskset -c 4 ...`,
with `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d272/out`,
C++ flags `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
-ffp-contract=off`. Bounded synthetic fixtures only; no output over 1 MiB; total
work under 2 MiB. Run: `bash work/d272/run.sh`.

## Deliverables

`PLAN.md`, `REPORT.md`, `extract_sources.py`, `rank_evidence_adapter.hpp`,
`harness.cpp`, `verify.py`, `run.sh`, `out/` evidence + checksums. Report all byte and
control costs, evidence level (L1 source math / L2 simulation / L3 host), gaps, and
the named next test for coordinator F.
