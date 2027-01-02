# E02 PLAN — native-MTP / drafting metadata-compatibility audit

[Local workflow details omitted.]
shared inputs. Read-only inputs: brief.md, cycle/public/ (metadata only), cycle/upstream/{DeepInfer,
gufo,ktransformers}. Public research allowed (primary model cards, official code, tokenizer/config
metadata only; no weights, no real data).

## Current full path / cost
Native multi-token prediction is the only lossless lever that raises accepted tokens per weight
read without touching weights or the sampled distribution. The four candidates named in the
assignment are: DeepSeek-V4.1-Flash-1214 (HF config carries `num_nextn_predict_layers=3` plus a
`dspark` block), Spellbreak (identity unknown at plan time — to be established from primary
sources), Mistral 5 Flash / NemoChonk Preview (consolidated safetensors + `params.json` `mtp`
block), and an OBLITERATUS NemoChonk Flash GGUF (split GGUF, metadata prefix only).
Cost path today: every draft token costs a full target forward unless a native head exists; a
foreign drafter additionally costs a second model's weights in the same unified-memory budget.
Nothing in the archived Wave-8 numbers establishes a draft acceptance rate, so no speed claim is
made here.

## Work to remove
Remove the guess "a drafter is probably compatible if the vocab size matches". Replace it with a
mechanical, re-runnable contract check over metadata only: tensor inventory and shapes, tokenizer
and detokenization identity, positional (RoPE/YaRN/window) identity, recurrence state identity
(GDP/linear-attention state, conv state), and sampling identity (EOS, noise token, RNG position
encoding). Also remove the ambiguity between "the algorithm may be proposed safely" and "the
drafter reuses live target state", which is a different and much stronger coupling.

## Assumptions (each falsifiable)
A1. A draft proposal is lossless for the target iff the verification step re-derives the target
    distribution from target weights and the accepted prefix is scored with the target's own
    sampler; the drafter only proposes. (Standard rejection-sampling argument; needs the
    target-side check to be the real one.)
A2. Metadata is sufficient to *falsify* compatibility but not to *prove* numerical equivalence.
    A metadata match is a necessary condition, never a sufficient one.
A3. Any checkpoint whose provenance includes weight modification (abliteration) or re-quantization
    is contract-breaking for HaloMesh regardless of metadata agreement.

## Conditional end-to-end opportunity and counterargument
Opportunity (conditional, not measured): if a native MTP head exists in the same checkpoint and its
draft path reuses already-computed target features, each decode step can verify a block of
`block_size` tokens for roughly one target forward plus a small head cost; end-to-end gain is
governed by acceptance, which is unmeasured here.
Counterargument: native heads that consume target hidden states are not "a cheaper model", they
are extra work inside the target's own critical path, and their KV rings occupy the same unified
memory. If acceptance is low or the block is padded with noise tokens, the head can be net-negative
on TTFT and on slowest-stream floor. Public engine sources also show hard runtime bounds on the
draft RNG position hash, which caps usable context length.

## Minimal disproof
A single executable checker that, given two metadata descriptions (candidate drafter, target),
returns MATCH / MISMATCH / UNKNOWN per contract dimension, plus adversarial fixtures that must
each produce MISMATCH on exactly one dimension while agreeing elsewhere. If the checker cannot
distinguish a deliberately corrupted fixture from its clean twin, the checker is not evidence.

## Exactness
No arithmetic on weights. No claim that a metadata match yields identical tokens. Greedy and
temp>0 parity remain target-side obligations; the checker only reports whether the *contracts that
would have to hold* are declared consistent, and refuses to certify anything unknown.

## Independent validation
Deterministic, stdlib-only, single file, runs on core 13 with one job. Fixtures are JSON metadata
(corrupted twins), never weights. Checksums of inputs and outputs recorded in REPORT.md. A blind
reviewer can re-run `run.sh` and must get identical verdicts.

## Future isolated hardware protocol (not authorized now)
On an isolated single node, with the real target and its own native head only: measure accepted
tokens per verified block, slowest-stream floor with 8 sessions, and TTFT delta with the head
enabled versus disabled, at identical sampling settings. Pass only if greedy and sampled outputs
are token-identical with the head on and off. Any second-model drafter needs its own memory
budget line.

## Retention and fallback experiment
Retain: the checker, fixtures, and the per-model contract table. Fallback: if no candidate passes,
the honest result is "no native drafting available under the exactness contract" and the decode
lane must find its 3x elsewhere. Negative findings are preserved.
