# D225 PLAN — integrated decode caller, one forced rejection, three ranks

Owner `work/d225`, lock/core 3. Inputs read-only: `Q/{a154,ma13,d197,d179,agreement}`,
`V=reference-v8/kernels`, `H=reference-v8/control-plane`, `cycle/pinned/y20`
(manifest `8d4acbe2ecc0dee8768435ad846d61fd8ce0e0d446a82f07952c72d67cbca1e1`,
patch `f8d396741467082bfa0666b309684136873e8e5e30ee7f44133ab7047cad6bb0`). Mock
projection/device and in-process collector only; no socket, HIP, RDMA or weights.

## Decision

A transplantable host replay of one 3-rank decode step:
H batch (`ffi.rs`) -> production `propose_batch`/`plan_drafts`/`draft_cap` ->
owner `StepPlan` + `plan_build_words` -> peer `plan_parse_words` ->
entry descriptor gate -> `resolve_drafts` -> y20 `dspine2_merge_topk(unordered)` ->
production greedy/sampled length selectors + `dspine2_agree_error_and_payload` ->
production `spec_verify_mode`/`greedy_commit_count`/`verify_one_hot`/sparse-Q verify ->
V rollback (`spec_valid_rows`, window journal, comp snapshot+replay, `SpecPages`,
`eng_hist_rollback`) -> H callback track (`batch_token_callback` + `apply_track` +
`commit_slot_emitted`) -> next anchor. Controls: ordinary sequential and stock
owner-broadcast full-packet.

## Falsifier

1. Any divergence between the integrated caller, ordinary sequential stream/final
   state, or the three ranks (tokens, history, ring bytes, comp bytes, pages, eng
   hist, callback indices/flags/task status) fails the run.
2. Stock must reproduce the original agreement-wide failure (2-lane 15-step
   history `/222231122321212/`, modes {U,U,N}): offers 2/2/1, entered 1/1/0,
   status 0/0/9. The candidate gate must give entries 0/0/0 and 9/9/9 on the same
   fixture, with crossed-rounding assignments checked all 8 ways.
3. One out-of-order slot: stock catches it inside the draft batch (entries 1/1/1,
   status 9/9/9); gate rejects before any batch entry (0/0/0, 9/9/9).
4. Forced nonparticipation: present ranks fail closed inside the gate deadline,
   zero entries, no hang; a local pre-gate error still participates and returns
   identical status on all three.
5. Negative controls: y20 fast merge == base unordered on all projection rows and
   sentinels/NaN/±0/subnormal fallback; wrong descriptor field, missing Q
   (`Missing`), malformed plan, sink close, callback index fault each detected.
6. All accept, single miss at every draft position, EOS at every draft + bonus
   row, ragged counts and max_tokens clip with S=1/2/8, K=2/3, greedy + one-hot
   filtered sampled + sparse-Q unfiltered lossless; full bytes/events and host
   elapsed tracked per stage, unknown device/transport stages printed as unknown.

## Deliverables

`extract.py` (source-bound slice builder), `caller.hpp` (transplantable caller
harness: gate, inner exchange, mock projection/device, state/rollback, H track,
stage counters), `d225.cpp` (matrix/controls), `run.sh`, `PLAN.md`, `REPORT.md`,
`results.txt`, `inputs.sha256`, `manifest.sha256`. Two compilers + deterministic
digest; one optional clang ASan/UBSan pass. No speed claim from host ns.
