# PLAN.md — F1 comparison intake (work/mf1)

Lane F01 correctness. Private development research, isolated worktree, nothing committed.
Inputs used: V=reference-v8/kernels, W=reference-wave8/kernels, cycle/d64 (read only),
cycle/frontier-review/init-logits.patch. No logs, weights, hardware, services, network.

## 1. Current full path and cost
There is no comparison path at all today. The only evidence about stock vs candidate is
aggregate: 864 equal positions (v6 vs v4b) and stock disagreement at cold index 165 and
cached index 120. No matched target logit, activation, RNG state or per-token client tape
exists in the packet. Every downstream statement about *where* or *why* stock diverged is
therefore unfalsifiable today, and the failure mode is silent: an off-by-one, a different
prompt, or a cold-vs-cached pairing all produce a plausible-looking "divergence at N".

## 2. Work to remove
Remove the ability to over-claim. Concretely: (a) an intake that refuses to classify when
the evidence for a stage is absent and names exactly which field is missing; (b) an exact
comparison interface whose verdicts come from a closed vocabulary with no cause field;
(c) controls that reject off-by-one, different prefix and missing state before any stage
is named; (d) a tap plan bound to anchors that actually exist in V and W, so the future
paired run records what this interface requires and nothing else.

## 3. Assumptions
A1: "identical prior IDs" is checkable only from an engine-side per-ordinal digest, because
the host `TokenHistory` is a 65536-entry ring (`at(pos)=tokens[pos%capacity]`) and the
packet's histories are 409600 tokens. A2: `step`/`slot`/`cache_id` are scheduler and
allocator artifacts, so they are presence controls, not equality controls. A3: cache state
must be carried on every stage record, not only on prefill records.

## 4. Conditional end-to-end opportunity
If a future paired run records the fields this intake requires, the first divergence becomes
attributable to a stage (target / decision / delivery) at a named ordinal with identical
priors, instead of an unfalsifiable index. That is a correctness unlock, not a speed claim.
No throughput or latency effect is claimed or measurable here.

## 5. Counterargument
The intake could be too strict to ever return a verdict, and a stricter gate on an already
expensive paired run may never be run at all. Mitigation: every rejection names the exact
missing field and the record it belongs to, so a recorder can be fixed in one pass; and
NO_DIVERGENCE is still returned whenever the whole compared range is verified.

## 6. Minimal disproof
Feed the intake the aggregate facts alone. If it returns a stage, an ordinal cause, or any
causal sentence, the artifact is wrong. Second disproof: if a shifted, re-prefixed or
state-mismatched pair is reported as a divergence instead of a rejection, it is wrong.

## 7. Exactness
Comparison is on recorded integers and digests only, never on floats or wall-clock
differences. Missing values stay unknown and are never coerced to zero. Cross-arm time is
never subtracted; ordinals are the only cross-arm ordering. Greedy and sampled-seeded
replay are separate modes and cannot be mixed; sampled-law comparison needs distribution
evidence that this packet does not contain.

## 8. Independent validation
Two fresh independent reviewers under review policy, blind to each other, on the
[Local workflow details omitted.]
negative controls must fail loudly if any rejection path is removed.

## 9. Future isolated hardware protocol (not run here)
Two arms, identical prompt and seed identity, one recorder per arm gated by the existing
`HALOMESH_DECODE_TELEMETRY` flag, full per-ordinal cadence, state recorded on entry to
each stage, delivery taken from the existing `hm_token_cb_t` event. Any real run is a
separate authorization; this lane only defines what must be recorded.

## 10. Retention and fallback experiment
Keep: intake, comparison interface, replay, controls, tap plan and binder. Fallback if the
tap plan cannot be implemented on the paired run: the intake still returns MISSING_DATA with
the gap list, which is the honest result and blocks any stage claim.
