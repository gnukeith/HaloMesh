# D148 PLAN — per-token vs expert-union W2 planner (CPU executable)

## Current path / cost
One routed W2 selection per token currently chooses one of:
- **reread**: decode/read the token's own active-neuron bitmask; bytes 769*A_i + 1536*G + 64
  (768 nibble + 1 list byte per active column, 1536*G scales always read/validated, 64 B counts),
  K=2400, G=75, N=1536 => dense 1,958,400 B; 50% mask 1,038,064 B.
- **union subgroup**: OR up to W tokens of the same expert, one launch, bytes 769*A_U + 1536*G + 64.
- **dense**: one launch, all K cols, bytes 768*K + 1536*G = 1,958,400 B, no mask scan/list.
Cost = bytes/(1000*bw_gbps) + launch + scan/list/decode/dot terms. Defaults float in one struct.

Reread loses when masks overlap and arrivals are close (one scale scan + one launch instead of C).
Grouping loses when (a) a late lane is not ready, (b) masks are near-disjoint so union ≈ sum,
(c) a sparse token is dragged into a large union and its deadline/overhead tightens,
(d) union reaches dense and lacks dense's rate, or (e) worst-user overhead cap rejects waiting.
Plan: bounded-subgroup ordered batch DP per expert (C<=8 exact, subsets <=W, start=max(server_free,
max arrival), deadline + worst-user-overhead feasibility, objective sum finish, bytes tie-break).

## Work
Single self-contained C++20 executable `w2_subgroup_planner.cpp`:
- Bitmask ops over K=2400 (38 u64), A/H, cost model, exhaustive ordered-subset DP, pure baselines.
- Tiny canonical MXFP4 W2 oracle (G=8,K=256,N=16) proving dense==reread==union bit-exact in
  fixed neuron lane/group order; validation preserved (all scales read; 255 rejects in dead group;
  non-finite input rejects; mask must equal nonzero bits).
- Scenarios: C=1/2/4/8 x overlap 100/50/0, W=1/2/4/8, late-lane boundary, completion order +
  per-user commit reorder, pre-start/mid-flight cancellation, no-shared-user-slot isolation,
  dense crossover, deadlines + worst-user cap, negative controls.

## Conditional opportunity / counterargument
Union saves (C-1) scale passes + (C-1) launches + shared-nibble overlap; at 2 identical 50% masks
union ~15.0us vs serial reread ~26.5us (~1.8x on that expert action), bytes 1.038M vs 2.076M.
Counter: 30us late 1-col lane + early 2399-col lane grouped finishes at 47.2us vs 35.8us split;
late lane solo 5.8us. Exact boundary for half-mask late gap: union wins makespan for d<11.5us.

## Falsifiers
- Any dense/reread/union bit mismatch on random tiny oracle (0 expected).
- Planner+group-all makespan > reread on late-sparse counterexample (must be true).
- Planner grouping at W=8 better than W=1 on identical 8-token overlap (must be true).
- Mutant skipping dead scale read accepts 255 (must be rejected by real path).
- Mutant sharing slot 0 across users collides (real path keyed by user+slot must not).

## Exactness / validation / order
Per-token output row is independent: slot key=(user,seq,slot,expert). Commit buffer per user emits
seq ascending even when completion order differs. Group validation scans every scale byte and every
activation before dispatch; any failure rejects whole batch first-wins with no dirty slot.
No tolerance, no weight change; FP32 strict fmaf/tree order fixed (off/fast-math flags).

## Deliverables
PLAN.md, w2_subgroup_planner.cpp, run.log, REPORT.md, SHA256SUMS, run command, handoff to B/E.
Only own work/d148; core 6. L2 CPU simulation + tiny L3 kernel parity; no hardware speed claim.
