# d134 blind Y15 greedy-tail review plan

Inputs: cycle/pinned/y15 (base+candidate+patch, manifest sha256 36720e...), cycle/compare-v1/y15.patch (72cb19...). Read source only.

1. Pin replay: verify manifest all 255 entries; copy base -> replay; patch -p1; diff replay/candidate=0.
2. Real compile/static: syntax-compile pinned candidate dspine2.cpp with host stubs if possible; extract/compile actual new headers + real dspine2 tail selection/agreement snippets. Note exact compile error ran_mask use-before-declaration and any -Werror.
3. Host differential (3 ranks, exact bits): include actual candidate headers; mock Engine/exchange/allgather/kernel. Compare every step's reconstructed score vector bitwise against stock dense canonical ((p0+p1)+p2) with nonowner +0; edge values (-0,+0,sNaN,NaN,inf,-inf), invalid IDs, gaps, unsorted/disjoint shards, duplicate IDs, active masks/target_k, bs 1..16, k 16/64/1024. Compare owner token/prob/drafts/active masks against stock per-step simulation; verify nonowner no-select descent path; sampled path unchanged.
4. Wire/length/owner: inspect/assert offsets, bytes, total<=65536, zero-count rank, local_src alias/no-copy, slot retire, error precedence; mutants: swap owner, omit zeroing, wrong order, skip invalid, wrong canonical order/sign, stale digest, wrong active test, packed order bug, zero-rank alias.
5. Async race: model kernel completion delayed; show stock sync before reduce vs candidate pack/gather before sync reads stale zero scores -> wrong token; capture missing sync_producer in candidate branch.
6. Dispatch/real code: extract actual candidate tail step loop (or mock harness mirroring exact lines) with both compact/full, head partition split32(kVocab), multi-step until active clears; base allreduce vs candidate gather same outputs; errors (gather failure, E_CAPACITY, E_PROTOCOL digest mismatch, peg failure, bad vote, malformed shape); sampled dispatch never zeroes/uses gather; slot usage/wire bytes.
7. Host overhead: measure candidate pack/count/reconstruct/simulated gather vs stock dense pad/reduce/memcpy over small/medium/large shapes, p50/p99; report conditional speed model only (host phase, no device/link claim).
8. Dead code/gaps: no tests added, unused fields (status/vote?), ABI, cache lifecycle, correction code.

Artifacts in work/d134: extract.py, mocks.hpp, checks.cpp, run.sh, outputs, REPORT.md.
