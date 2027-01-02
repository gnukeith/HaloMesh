# Cold prefill study, before simulation

Baseline scope is one cold causal stream of 409,647 tokens in reference-v8.
No hardware or real-prompt measurement is authorized. Time, bottleneck share,
sustained bandwidth, effective arithmetic rate and overlap are unknown.
For a fixed exact evaluation DAG, the ideal floor is at least the maximum
of required operations / aggregate sustained rate, compulsory bytes per busy
rank / sustained bandwidth, and ordered dependent latencies. No numeric
hardware floor or waste ratio follows here. Count source work instead.
For deterministic replicated selection with identical inputs and invisible
scratch, one complete selection per distinct query suffices across replicas,
provided delivery preserves the ordered result and errors. Check this
assumption against writers, consumers, ties and rank boundaries before use.

## Preregistered experiment

Scope is a single cold solo text path. Model aligned 8192-token steps,
two 4096 lanes and the 47-row tail. Also vary fragmentation and late-layer
skipping. Assume three ranks with distributed indexing enabled, an explicit
scenario since engine.cpp:1147-59 defaults it off. No actual step trace,
environment flags, additional cuts or hardware samples supplied. The ledger
(runtime/PERF_LEDGER.md:82) and forward.cpp:663-706 show bounded dense
scratch. hip/index.hip:936-1019 already shortlists 513 blocks after writing
all scores. Dense ownership already partitions rows (forward.cpp:756-766).
No credit for redistributing them. Hypothesis is that dense storage, launch
serialization and sending unused IDs cost enough to matter. Score arithmetic
or unrelated layers could dominate entirely.

1. Same-contract primary, token-only peak replay. For long prefill calls on
   2/8/14 (n >= 65536 groups, original chunks all m >= 9), replace the
   table-fill, dense logits and mask with one common validated slot table
   and a row of unpinned eight-key maxima in the 128 MiB logit arena. Keep
   all visible score arithmetic, page checks and errors. Rank just the best
   512 blocks by max then earlier block, write IDs in position order to
   separate scratch. Reuse the now-dead arena for 4096 replay scores per
   query, same v2 arithmetic with indirect key addresses, then stable top
   512 tokens. Four launches per larger chunk. Predict at least 4x fewer
   launches within eligible calls, >90% fewer score stores there, at most
   4096 extra useful scores per eligible row. Do not alter MLA, wire or
   cache state. Arena bound is max(ceil(n/8),4096) words per row.
2. Conditional extension and independent alternative. For layer 20, only
   if all ranks agree on the schedule and NO full compact span at any
   24/28/32/36 intersects this entire physical slice, use token-only frames
   with identical status checks and validators for transmitted fields.
   Otherwise keep existing 2048 pinned blocks and original frames. Measure
   communication separately. Also try frame omission alone with unchanged
   scoring (retain local block outputs), in case replay costs too much.
   Expect about 5x smaller layer-20 payload per omitted row, fewer
   sub-exchanges, no benefit when late layers are fully live. Different
   rank builds must fail closed. This needs protocol agreement.
3. Reject reusing one score across paired queries merely sharing a prefix.
   Independently projected weights, positions and queries can diverge.

Disproof gates before promoting even a prototype include one changed ordered
ID or error, any omitted live consumer, wrong tail length, page alias,
overflow, a mismatched frame plan, changed FP32 association, or the
store/launch predictions failing. Compare full sort, reference pinned
shortlist, replay, and mutations including wrongly retaining the pin with
only 512 slots. Exercise fragmented and hostile maps, endpoints and ties.
No reduction of the first pass of 32 x 128 feature products per visible
score. A second pass may be expensive due to scattered key loads, worse
occupancy, extra barriers and query reloads. No free overlap assumed.

End-to-end estimate is conditional. Let f be baseline exposed time fraction
in replaced calls, r their new/old time including replay and transport, and
d any extra uncovered cost as a fraction of baseline. T'/T = 1-f+fr+d.
For illustration only f=.25, r=.8, d=.01 gives .96, while r=1.2 gives
1.06. No measured value for any of those parameters. Keep research only
if tests pass and counts move. For adoption require identical ISA arithmetic,
ordered picks, sticky errors, persistent cache, logits and greedy/sampled
outputs, and interleaved full-run hardware timing including tails. Reject
regressions even with strong byte savings. Test the independent wire
alternative separately. No hardware work or approval in this study.
