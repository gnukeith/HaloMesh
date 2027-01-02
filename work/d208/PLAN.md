# D208 PLAN: deterministic shared-expert panel scheduler + assembly price

## Decision
Given a real D187 `Plan` (windows -> per-rank `run_ids` -> `ExpertRun.entries`), can one deterministic
scheduler emit a minimal D189 launch sequence of S=4/S=2 panels + S=1 row residues, survive bitwise
independent replay and slot-order inverse at S=1/2/4/8/16/top10, and still win after charging panel
staging copies, job lists/launch args, LDS traffic and exact sectors/lines? Deliver the scheduler to E.

## Inputs (read-only, pinned)
Q/d187 `d187_router.hpp` (routes/runs/ranks/inverse), Q/d189 `w2_panel_224.hip` (pinned by
`d189-hip.sha256`; host-replayed source), Q/e224 d168 geometry/d169 bridge (read for contract),
Q/public params (top10, E512, R3, N1536,K7168,G224), D187 171/171/170 spans.
Seeds 1371/37 random routes + all-shared / all-disjoint / boundary 170/171/341/342/511 / mixed
partial+padding tokens. Activations: synthetic finite E4M3 codes decoded to f32 (D202 owns real
activation); masks synthetic (independent per slot, ~25% bits + some empty groups); asc positive
power of two; record pool 16 distinct synthetic HMNL bodies (synthetic MFXP4 codes/scales <=134).

## Hypothesis vs rivals
H: rank-major expert-sorted split `C -> [4]*, [2 if rem>=2], [1 if odd]` uses D189 panels on all
C>=2 runs, leaves one-row residues direct (0 staging), preserves per-token arithmetic bits and
slot-order inverse, and saves `(S-1)*10752` scale sectors + duplicate nibble sectors per panel
against independent rows (S=1 list). Rivals: force-row list (same grouping but S=1), per-window
vs plan-merged grouping across windows, plus wrong-route/swap mutants and inverse order mutants.
Assembly charge: mask/asc/act gather copy 2*136*G*S B, panel y AoS 4*N*S B, LDS 2048*S B/block
(98,304*S B traffic), compact descriptor 24+8*S B + 64 B launch args/job, extra union OR
5,505,024*(S-1) lane-ops/panel. Favorable iff saved 32B weight sectors bytes > added staging+list
bytes; S=1/disjoint all-C1 is a tie (0 gain), all-shared is max gain.

## Falsifier / gate
1. One differing result bit, missing/duplicate gslot, wrong expert/rank/local_rec/rec/window,
   non-deterministic rebuild, wrong panel split, inverse != strict token/k order, or dropped
   padding => reject (nonzero).
2. No scenario in the matrix with net positive assembled byte/sector saving => reject as no regime.
3. Negative controls must fail: swapped panel entries/wrong route, wrong record, inverse
   expert/rank/FMA modes on cancellation witness.

## Deliverables in work/d208
`d208_sched.hpp` (scheduler+audit+price), `test_d208.cpp` (HIP replay+independent row+inverse+
matrix+negatives), `run.sh`, `results.txt`, `REPORT.md`, manifest/inputs hashes.
Lock 8/core 8, strict `-std=c++20 -O3 -DNDEBUG -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror`.
