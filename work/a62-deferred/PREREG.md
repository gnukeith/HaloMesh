# A62 preregistration, before any experiment run

Can a cache of causal target rows replace future step prediction without changing
the ordinary transcript? Can immediate emission do so? What work survives?

Use only the supplied local A61, D52, J72 and reference-v8 inputs. Run on CPU
3. No engine edits or hardware estimates. One ordinary draw and callback per
scheduled output is the reference. For N reached outputs without prior rows,
this method still needs N target rows and N draws. At depth 3, packing up to
four rows can at best cut decode groups fourfold before misses and stops.
Every discarded row adds work. Count groups per stream, never as hardware passes.

Use seeds 0 through 7, greedy, unfiltered Gumbel and filtered top-k/top-p,
draft perturbations 0, 0.5 and 2. For each, cap streams at 8 outputs each.
A prefill emits first. After A's first decode, B arrives and needs its own
prefill. Use output-dependent order and width when both are ready. Compare
normal completion, cancellation pending after the first A decode token,
forced early A EOS and A sink rejection on the second decode token.
Poll cancellation between batches. Keep the rejected token in engine history,
suppress further sink deliveries and retire the stream. Bound batch steps.

Compare ordinary, immediate first-mismatch block with predicted contiguous
steps and physical callback IDs, and deferred sampling at actual ordinary
steps. Use full-width target sample_row with A61 CPU stand-ins and
prefix-sensitive synthetic logits. Use A61 compact draws only for drafts.
Check delivered and engine tokens separately, ordered callbacks including
index, slot, flags, acceptance and step, actual draw keys per stream,
and the state after each batch including processed inputs and pending token.
Discard speculative suffix on mismatch or termination. Count stale predictions,
hits, discarded rows, drafts, cold ordinary work, and peak row payload.
Force separate misses for eviction, position, prefix, state incarnation,
sampler identity, target vs draft role, and row shape. Reject malformed cache
metadata before sampling. Check red controls by breaking the contract.

Prediction: deferred has zero differences including forced misses, with
positive hits and positive waste. Immediate breaks step/order even when
tokens agree, can over-deliver before cancellation, and can change sampled
tokens. One counterexample refutes universal equivalence. Exact matching
only covers these deterministic schedules and CPU fixtures. No projection,
device arithmetic, real rollback, wall-clock arrivals or speed claims.
