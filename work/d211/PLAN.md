# D211 PLAN — whole-expert W2 memory issue counts from compiled ISA

## Scope, inputs, skills
[Local workflow details omitted.]
- Pinned inputs read only:
  - `Q/isa224/{w2,dense2,dense,d5}.s` + `manifest.sha256`
  - `Q/e-match/{w2.hip,dense2.hip,dense.hip,d5.hip,d5_75.hip,dense75.hip,dense2.log,dense2.sh,panels.log,panels.sh,matched.cpp,manifest.sha256}`
  - `Q/e224/{w2.hip,dense.hip,d5.hip,d169_bridge.hpp,manifest.sha256}`
  - Cycle briefs: `brief.md`, `wave-b.md`, `wave-c.md`, `events.md`, `frontier.md`, `review policy`; Q=e-match/e224/isa224 relative to parent of dispatch = `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1`.
[Local workflow details omitted.]
- Inputs verified with `sha256sum -c --quiet manifest.sha256`: isa224, e-match, e224 all PASS.

## Decision
Whether compiled `hm_w2_nm_fast8` (w2), `hm_w2_dense2` (dense2), `hm_w2_d5_fast8` (D5; dense_threshold 33 and 16), with `hm_w2_dense` (dense) as the stronger dense competitor, justify choosing dense2 because of its lower register footprint (67 vs 108 VGPR) for whole-expert W2 memory issue work at N=1536, G=224, K=7168. No bandwidth, cache-reuse, occupancy, or timing assumption is permitted; unit is loads/segments per actual W2 slot.

## Baseline, references, rivals
- Original masked competitor: `hm_w2_nm_fast8` (w2.s), 36 VGPR / 40 SGPR / 2048 B LDS, 0 spills, wave32.
- Branchless dense2 challenger: `hm_w2_dense2` (dense2.s), 67 VGPR / 36 SGPR / 2048 B LDS, 0 spills, wave32.
- Strongest dense competitor: `hm_w2_dense` (dense.s), 108 VGPR / 40 SGPR / 4096 B LDS, 0 spills, wave32.
- Packed-layout rival: `hm_w2_d5_fast8` (d5.s), 49 VGPR / 49 SGPR / 2048 B LDS, 0 spills, wave32; test dense_threshold=33 (mask-only) and 16 (adaptive, as used by `matched.cpp` Path::d5_adaptive).
- Observed prior facts: `e-match/dense2.log` and `panels.log` give the VGPR/LDS metadata above; `e-match/matched.cpp` already proves functional bit-exact host replay, not memory counts. No prior qualified full-model baseline exists.

## Hypotheses vs rival
- H1 (challenger): dense2's lower VGPR/LDS footprint reduces whole-expert memory load issue or fetched segments enough to justify it over dense/w2.
- Rival H0: dense2's branchless 64-row tiles issue twice as many wave load instructions and 128B line transactions as dense's 128-row tiles, keep weight/scale sector bytes equal to dense, and cannot skip dead weight loads at any mask density; w2/D5 sparse paths skip dead weight load instructions when a whole group/j is dead (wave-uniform mask), except preserve_zero tiny-input edge and D5 dense-threshold branchless path. Therefore dense2 offers zero weight/scale fetched-byte saving over dense, and lower VGPR footprint cannot justify it without a measured occupancy/timing model.

## Must-modeled cases (from compiled instructions)
- Static compiled inventory from `.s`: load opcodes/widths, counts, loop unroll 8x4=32 j, metadata VGPR/SGPR/LDS/spills/wave32/denorm mode. Exclude scalar kernel-arg `s_load` and output store; error-path atomic/global load excluded for valid runs.
- Actual slot: N=1536, G=224, K=7168, slot=0, U=1; HMNL stride `ss=roundup128(N)=1536`, `cs=roundup128((N+1)/2)=768`, `block_stride=26112`, body 5,849,088 B, record 5,849,216 B (128 B header never loaded). D5 tiled stride 1088 B, F=24 full blocks, slot_stride 5,849,088 B, no header read.
- Wave/block/tile geometry: 8 waves own `g mod 8`; 24 blocks for 64-row kernels, 12 for 128-row dense; G=224 gives 28 groups/wave. Also test wave tail G=75 (3 waves 10 groups, 5 waves 9 groups) and N tails N=1535 (odd tail te=62), N=1537 (odd-only tail), N=1538 (even pair tail), dense2 odd-block pad sibling.
- K tail: last group `used = K_live-32*(G-1)` at used=1,16,31; valid padding x=0.
- Masks: all-dead (x=0 valid), all-live, exact total live-bit densities 1/8 (k=4/group), 1/4 (k=8), 1/2 (k=16); same total live bits clustered across groups (whole live/dead groups) vs scattered per group, and within-group contiguous vs strided j.
- D5 dense_threshold: 33 (never dense) vs 16 (`matched.cpp` adaptive), plus threshold sweep 1..33 where useful; test scattered groups crossing threshold (e.g. 1/2 k=16 triggers dense path) vs clustered groups.
- Preserve-zero edge: valid live j with tiny activation 2^-103 (<25<<23) then dead j with x=0; w2/D5 sparse path must retain weight loads for rest of group. Invalid nonzero-dead is error path, excluded/reported.
- Unaligned inputs: lay base offset sweep 0..127 (key 0 ABI-aligned128, 16 allocator-aligned, 1/31/64/96), plus 4B-aligned and misaligned act/asc/masks offsets; count actual 32B sectors/128B lines touched from byte addresses.
- Lane-level addressing/coalescing: active-lane count, unique 32B sectors, unique 128B lines per wave instruction. D5 tail region2 absent lanes, region0 pair vs region1 odd lane split into separate wave instructions; negative control uncoalesced lane permutation and sparse-lane scatter prove sector counter sensitivity.
- Issued vs theoretical ledger: per slot report `wave_load_insts`, `lane_req`, `lane_B` (active lane x width), `seg32`, `issued32_B=32*seg32`, `seg128`, `issued128_B=128*seg128`, `theory_dense_B` (body 5,849,088 + unique act/asc/mask once), `theory_live_B` (scales N*G + live weight bytes (N/2)*sum popcount + unique shared inputs once), plus per-class breakdown (weight/scale/asc/mask/act). Ratios are transaction amplification, not time/bandwidth.

## Falsifier / disproof
- Fatal falsifier of H0/counter: if aligned dense2 issued weight+scale sectors/bytes were less than dense at equal N/G, or if dense2 skipped any dead weight load in the compiled ISA, H0 is refuted. Conversely, if compiled w2/D5 sparse code does not skip dead weight load issue when live=0 & preserve=false, or if D5(33) differs from w2 on a full-block aligned slot, the model/assembly-to-model mapping is falsified and must be fixed before reporting.
- Negative control: under the synthetic uncoalesced lane permutation, `seg32`/`seg128` must increase while `lane_req` and `lane_B` stay fixed; if not, reject the counter. Under sparse active-lane scatter on a 64B scale load, sectors must rise (1 -> 2) while active lane count is fixed.
- H1 rejection rule: reject dense2 for memory-issue minimization if its branchless issue loads all 32 j weights at every density, issues >=2x dense wave load instructions, and doesn't reduce issued weight/scale segment bytes; lower VGPR alone is insufficient without measured occupancy/timing (excluded by task).

## Executable artifact and command
- Write self-contained C++20 CPU model `work/d211/w2mem.cpp`, `run.sh`, generating `ledger.tsv` and logs.
- Compile/run only under locked core: `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/11 taskset -c 11 bash work/d211/run.sh` with C++ flags `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`, `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=$PWD`.
- Artifact first audits `.s` files (opcode/site counts, wave32, spills=0, private=0, denorm mode3, loop unroll/compare immediates, metadata) and fails if any static expectation or manifest is violated; then runs deterministic counter tests/controls and emits the ledger and SHA-256 hashes.
- Evidence level: L2 static/CPU simulation only (compiled-ISA-grounded deterministic count). NOT L3 target measurement; no HIP build/run, no bandwidth or occupancy claim, no inferred speedup.

## Cost/uncertainty and next decision
- Cost: one CPU compile + <1s deterministic run (to verify), tiny output/scratch (<1 MiB), no network/target/install. Uncertainty: model assumes documented gfx1151 wave32 per-instruction unique 32B/128B segment accounting; no cache reuse across instructions; alignment offsets are sensitivity cases (ABI requires lay 128B aligned, asc/act/mask 4B aligned per e224/d169_bridge.hpp). Actual hardware counter confirmation is not possible here.
- Named next consumer: Coordinator E only. Next test: integrate ledger into E's W2 selection report; if target hardware later becomes authorized, measure compiled instruction/memory transaction counters for w2 vs dense2 vs D5 on the same N=1536/G=224 slot and test the predicted discriminant: w2/D5(33) skip 7/8 of weight load issues at 1/8 density while dense2 stays at 32/group; D5(16) scattered 1/2 doubles weight issues vs D5(33), clustered 1/2 matches; dense2 stays 2x dense wave loads independent of density/alignment.
