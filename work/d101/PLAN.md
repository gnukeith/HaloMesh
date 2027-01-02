# D101 review plan: causal token replay

## Scope
[Local workflow details omitted.]

## Current full path and cost
[Local workflow details omitted.]
2. `replay.py:public` trims only an incomplete UTF-8 tail, encodes with the pinned gateway tokenizer through `common.Codec`, and resets the proposer state for each independent input.
3. `Driver.freeze` starts `proposer.py` in a separate process and sends one committed token ID at a time. The child returns copy and bound-structure proposals plus four timing fields. Records are indexed by prefix length before the next token.
4. `Predictor.copy` maintains a 16-token suffix-to-follower-position map and returns up to eight ordinary token IDs from a previous occurrence. `Predictor.observe` incrementally decodes committed tokens, updates an A83-style byte session, generates at most 16 draft bytes, and binds up to eight continuation tokens only when full decode equals incremental text.
5. `replay.score` walks each fixed path by variable advances `hit + 1`, counting passes as anchor rows and offered draft tokens as rows even after rejection. `analyze.summarize` prints tokens, passes, offers, matches, waste, advance, proposal CPU time per pass, and normalized `c1/c3/c5` thresholds.
6. Cost scope is proposal-side development CPU nanoseconds plus codec pipe calls. It excludes source tokenization outside freeze, JSON/pipe IPC to the parent, target verification compute, extra speculation, memory traffic, networking, and hardware timing. Fixed-history matches are not sampled acceptance, task completion, or speed.

## Work to remove
No edits to supplied code. Add an independent small exhaustive verifier under `work/d101` over artificial in-memory tokenizers to test:
- causal prefix dependence and a deliberately leaky positive control;
- exact token binding under special markers, partial UTF-8, BPE-like merges, and invalid drafts;
- score accounting against an independent oracle over small exhaustive histories, including terminal tail bias;
- copy behavior on long self-overlaps and special followers;
- dictionary state isolation across resets and chunk boundaries;
- partial-UTF-8 and EOF behavior in incremental text observation;
- cost attribution of copy lookup, structure update/query, and cap-independent freeze timings.

## Assumptions
- An artificial byte-token codec with held incomplete UTF-8 and lossy full decode models the observable control flow of the supplied incremental wrapper. It does not establish the real tokenizer crate's exact behavior for every token.
- Token IDs are ordinary unless an artificial special marker is configured.
- The verifier executes only allowed local Python modules from the supplied code directory, using fake in-memory codec objects. It never constructs `common.Codec`, spawns `proposer.py`, opens `results.jsonl`, reads sources, or invokes the real codec binary.
- Exactness means deterministic equality on artificial token sequences and exact reproduction of the supplied scoring/accounting logic where that logic is being checked. No statistical acceptance inference is made.

## Conditional end-to-end opportunity and counterargument
Conditional opportunity: exact token binding could spend fewer target rows per emitted token if fixed-history consecutive overlap is high and proposal overhead is small relative to target verification. Counterargument: text-level structure requires canonical encode identity, so BPE merges across the prefix boundary, partial UTF-8 token boundaries, and literal special markers suppress proposals; repeated long overlaps can truncate copy proposals to the overlap tail. Even a high fixed-history hit rate cannot establish a 3x or 5x end-to-end gain because target verification batching, extra speculation, communication, and failure cost are unmeasured.

## Minimal disproof and verification gates
- Reject a causal claim if any proposal at a shared prefix changes with future tokens, or if a leaky control is not detected.
- Reject a binding claim if any accepted token sequence fails ordinary-token, UTF-8, strict text-extension, raw-prefix, or canonical-identity checks.
- Reject a scoring claim if `replay.score` differs from an independent oracle over exhaustive small sequences, or if terminal tail tokens are hidden in waste without being reported.
- Reject a copy claim if exhaustive suffix-oracle comparison fails or long overlaps are described as full-horizon proposals when they only repeat committed overlap tokens.
- Reject a cost claim if copy lookup is charged for untouched positions, cap-specific work is charged as full-horizon work, or proposal time is described as end-to-end hardware time.
- Reject a matching/acceptance claim if fixed-history exact token matches are presented as sampled-law acceptance, task success, or speedup.

## Independent validation
Standalone `work/d101/verify_replay.py` will run under `taskset -c 7`, one job, bounded output, with `python3 -B`. It will import supplied pure modules read-only and provide artificial codecs. It will print concise pass/fail counts and counterexamples, including a leakage-positive control. No generated output files are retained. File hashes will be recorded in `REPORT.md`.

## Future isolated hardware protocol
Out of scope for this preliminary review. Any later full-model test must be separately approved, use disjoint fixed histories and genuine target-generated tokens, include greedy and sampled parity checks, per-step telemetry, cold/warm paired full-model comparisons at 1/2/4/8 sessions and 409600 genuine input tokens, and pass all gates before making a performance claim. No hardware, Cargo, model invocation, or service access here.

## Retention and fallback experiment
No retention or fallback implementation is proposed here. If the coordinator keeps this path, report full-horizon and final partial iteration separately, separate tail-unscored offers from rejected offers, separate index update from pass-start query cost, use cap-matched timing, wire an explicit EOF flush or document why it is intentionally absent, add explicit special-marker and partial-UTF-8 controls, and preserve negative findings. Fallback is to reject the path if zero-added-cost 3x is impossible on unseen histories or if binding/admissibility asymmetries dominate.
