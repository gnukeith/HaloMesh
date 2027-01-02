# d132 REPORT — one-leaf alternative through production state dependencies

## BLOCKER HANDOFF — to A (decode lead) and coordinator

**Verdict: BLOCKED.** A one-leaf alternative cannot run through V's production
state dependencies as x08 specifies and reach next-turn parity.

1. **Candidate cannot activate.** x08 fails closed on all 10 `DeviceGaps`
   (`spec_leaf_fork.hpp:173-190`; `spec_leaf_fork.cpp:34-42`;
   `candidate/forward.cpp:2778-2785`) and `pending_alt_valid` is never written by
   any proposer in the candidate patch (`engine.cpp:1932` reads it; no writer).
2. **Even assuming all 10 gaps are closed, production parity is still broken by
   dependencies omitted from x08's gap list:**
   - **Recurrent Engram history (`forward.cpp:2920-2945`, layers 1 and 14):**
     plan rows are consumed in linear order through one `SeqState::eng_hist`.
     The alt row at index `V` therefore hashes the rejected primary sibling as
     its previous token. Swapping only the sibling changes the alt row's exact
     Engram hash and its post-step history, while the serial reference alt hash
     is invariant to the sibling swap.
   - **Layer-20 indexer shared page (`forward.cpp:884-921`, `1300-1304`;
     `hip/index.hip:40-52`):** cr=1 layer 20 packs the primary sibling at page
     group `alt_pos` and the alt row at phantom group `alt_pos+1` before the
     indexer runs. At `alt_pos=512` the alt row has 513 allowed groups
     (`p.n=514` masks phantom group 513) and selects top 512: reference drops
     group 512, fork drops group 0 and includes group 512 from the sibling page.
     The selected key set differs by `{0,512}`; with `value[0]=+1`,
     `value[512]=-1` the projected output differs (`+1` vs `-1`). Swapping the
     sibling mirrors the mismatch; replacing page group 512 with alt data makes
     the selections equal. **x08 has no indexer/top-k fork hook.**
   - **Forward run validation (`forward.cpp:2825-2827`):** x08 relaxes
     `engine.cpp`'s `valid_spec_batch` but leaves `forward_execute`'s run loop
     requiring `row.abs_pos == run.p0 + k - i`. Any alt row at the sibling's
     position returns `HM_ENGINE_E_PROTOCOL`.
   - **Attention tree-mask total-row cap (`hip/attention.hip:385-386`):**
     `p.tree` requires total `p.m <= 16`, not per-slot rows. A batch with two
     V=8 forked slots has 18 rows; six V=2 forked slots have 18; eight V=2
     sessions have 24 -> `HM_INVALID_ARGUMENT`. x08's `kMaxForkRows=16` bounds
     only one slot.
   - **Speculative state (`runtime_internal.hpp:636-655`; `forward.cpp:3293`):**
     for V=2, production `observe(2,2)` censors the EMA at `3.0f`; x08 passes
     `count=V+1=3`, `valid_rows=2` and produces `2.75f`, changing next-turn
     `draft_cap`/`DraftQuota` weights. No hook in x08 passes `V`.
3. **State collisions already named generically in x08's gaps are real and
   next-turn-visible** (witness D): production maps alt row offset `V` to
   `alt_pos+1`, so:
   - ring slot `alt_pos%128` holds the primary sibling, alt lands at
     `(alt_pos+1)%128` (`runtime_ops.hip:991-996`);
   - cr=2 compressor closes pair `(alt_pos, alt_pos+1)` by pooling primary +
     alt (`runtime_ops.hip:1095-1131`, `forward.cpp:1195-1229`), and
     `comp_state` even slot holds primary while the alt branch needs alt; next
     odd position reads that wrong even slot;
   - cr=1 layer 20 packs page group `alt_pos` = primary latent/key and
     `alt_pos+1` = alt latent/key (`runtime_ops.hip:886-899`,
     `forward.cpp:1232-1273`), while reference alt commit needs group `alt_pos`
     = alt.

**Minimum next implementation before retest:** fork-aware Engram history for
both leaves plus selected-history commit; indexer self-group override/tail latent
before top-k; a forward position contract for duplicate leaves; batch-wide tree
mask policy (cap total rows `<=16` or remove `p.tree` dependence); `observe(V,V)`
and keep-set commit/rollback for ring, `comp_state`, pages, dspine2/MTP state;
then proposer/head-walk and the 10 existing gaps. No speed claim follows.

## Inputs / integrity

- `V` = `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`.
  `diff -qr cycle/pinned/x08/base V` = 0 lines: V is exactly x08 base.
- `x08` = `cycle/pinned/x08`; `sha256sum -c manifest.sha256` = OK.
- `x08/manifest.sha256` = `22fd45bb9abb8ecd17c4dc3f1382abb9e70b5ea0a4325f472dc58b6988a1102c`.
- `x08/candidate.patch` = `07ade8777af5247970934f80640b3edf16eb44bc021ae968e8005668a7681132`.
- Per-file V checksums: `work/d132/inputs.sha256`.

## Executable witness and controls

`work/d132/witness.cpp` (standalone host C++17, 26 checks). Reproduce:

```
cd /workspace/HaloMesh
bash work/d132/repro.sh
```

`repro.sh` sets `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`,
`TMPDIR=work/d132`, serializes compile and run with
`flock -x cycle/limits/8 taskset -c 8`, and writes `observed.txt`.
Observed: `SUMMARY checks=26 unexpected=0`, exit 0.

| Check | Result |
|---|---|
| A1/A2/A3 | x08 engine validator accepts V=3 start=510 alt=512 plan; production run loop rejects at row3 (expected 513, actual 512); linear 3-row control passes. |
| B1-B4 | Exact Engram col-0 bigram hash (V constants/formula): fork alt hash `1704665`, reference alt `2902043`; **swap sibling** keeps reference `2902043` but changes fork to `11743198`; post-step fork hist keeps primary `3001` vs reference alt `4001`. |
| C1-C5 | Exact strict top-512 selection over 513 allowed groups: reference drops group 512, fork drops group 0 because page group 512 is sibling; symmetric difference `{0,512}`, projection `+1` vs `-1`; **swap sibling** mirrors mismatch; **remove sibling** control makes sets equal. |
| D1-D5 | Alt row maps to `alt_pos+1=513`; ring slot 512 holds primary; cr=2 pair `(512,513)` mixes primary+alt and `comp_state[slot0]=primary`; cr=1 page group 512=primary, 513=alt. |
| E1-E4 | Tree mask accepts m=16 single-slot max; rejects two V=8 slots (m=18), six V=2 slots (m=18), eight sessions (m=24). |
| F1-F3 | V=2 `observe(V+1,V)` EMA `2.75f` vs production `3.0f`; passing V control restores equality. |
| G1-G2 | Traversal table below: only one of four outcomes eliminates a traversal; all four pay one extra plan row. |

## Traversal accounting (count only eliminated traversals, not saved rows)

For V=2, start=1, alt_pos=2, one draft P, fork-row target token X:

| Outcome | Production target traversals | Fork traversals | Eliminated | Extra plan rows |
|---|---:|---:|---:|---:|
| X = primary P, continuing | 1 | 1 | 0 | 1 |
| X = alt A, A != EOS, continuing | 2 | 1 | 1 | 1 |
| X = alt A = EOS or budget stops after A | 1 | 1 | 0 | 1 |
| X = third token C, continuing | 2 | 2 | 0 | 1 |
| **Total** | **6** | **5** | **1** | **4** |

No row/byte saving is counted as a traversal. One fork attempt can eliminate at
most one later target traversal, and only when the alternative wins and
generation continues. This is L1/L2 host evidence, not hardware speed.

## Exactness and limitations

- Hash and ranking use exact uint64/int arithmetic. Indexer scores are a
  synthetic strict positive instance of the production page-key ranking path
  (gap 1 between boundary scores), not trained model weights; it proves the
  structural shared-page dependency, not a weights-specific divergence rate.
- Only the EMA check uses binary-exact float (`3.0f`, `0.25f`, `2.75f`).
- Upstream x08/HIP code was read, not compiled or executed, per the task
  boundary; no device, network, cluster, model weights, or hardware timing.
- No speed, phase fraction, or L6 claim. The conditional formula
  `1/(1-f+f/s+h)` remains unmeasured; `h` includes one extra row plus all hook
  and fork-aware state work.
- Current candidate's fail-closed rejection is correct and must stay until the
  blockers above have an executable parity witness and independent review.
