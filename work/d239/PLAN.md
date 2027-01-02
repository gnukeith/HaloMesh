# D239 PLAN: independent terminal observation for F6

Assignment D239, department D, core 8, sole writable destination `work/d239` in the
isolated worktree. Inputs were hash-checked before work: `Q/md5`, `Q/md1`, `Q/a146`
and `cycle/pinned/md5b` manifests all returned OK. No tracked files, other scorers,
pinned inputs, global settings, services, networks, devices or keys are touched.

## 1. Decision

Can an interrupted attempt at the F6 boundary, a seal-only attempt, a replayed
predecessor, a repeated request, a foreign attempt or a spliced arm become eligible
when eligibility requires a distinct observer's terminal close? Under the explicit
trust model below: no. A genuinely completed and observed attempt: yes.

## 2. Falsifier

The fixture and adapter are disproved if any of these happens:

- a local attempt prefix of any length, with or without a torn append, becomes
  eligible while the observer ledger lacks a matching terminal close;
- a seal-only local attempt plus a fabricated local close becomes eligible without
  an observer close;
- an observer ledger prefix or torn append becomes eligible before the terminal
  close record is complete;
- a duplicate open/close/interrupt request, a foreign controller/arm/pin/epoch, a
  replayed prerequisite, a replayed or completed predecessor, a wrong observer id,
  or a spliced local/observer artifact becomes eligible or mutates the observer
  ledger after refusal;
- a valid fresh attempt or a valid epoch-2 recovery from an observed interruption
  is refused.

## 3. Trust model (explicit)

- The controller and local attempt directory are untrusted: they may crash at any
  append boundary, leave torn bytes, fabricate local records including `sealed` and
  `close`, replay old directories, or make repeated requests.
- The observer is a distinct trusted append-only JSONL ledger outside the attempt
  directory. Only the observer writes it. It validates every request against fixed
  original pins, allowed arms and the current hash chain before appending.
- No keys or cryptographic protocol are invented. SHA-256 digests are content
  bindings only. The trust boundary is the separate observer writer, not a secret.
- Eligibility requires: closed valid ledger, matching open and terminal `close`
  records (never `interrupt`), exact local attempt structure and evidence digest,
  exact directory digest bound by the close, matching controller identity, arm,
  original pins, epoch and prerequisite chain, and a predecessor that is an observed
  interruption of epoch-1 for the same arm and pins, consumed at most once.
- A live controller that fabricates a complete local attempt and then asks the
  observer to close is indistinguishable from completion under this model. F6 is
  closed for the interrupted case because a crashed controller cannot request the
  observer close, and the observer refuses to close a seal-only local attempt.

## 4. Artifacts

- `d239_observer_fixture.py`: tiny offline local-attempt builder and distinct
  observer ledger writer with strict chain checks, refusal reasons and torn-tail
  repair.
- `d239_adapter.py`: read-only eligibility adapter. It consumes an attempt directory
  and observer ledger, re-checks every binding and returns eligible or explicit
  refusal reasons. It does not modify other scorers.
- `test_d239.py`: exhaustive append-boundary crash matrix, restore, repeated
  request, foreign attempt, seal-only/fabricated close, replayed predecessor, splice
  and valid observation controls.
- `run.sh`: exclusive core-8 lock, `taskset -c 8`, bounded ulimit, private TMPDIR.

## 5. Cost and evidence

Fixture only, bounded to a few hundred tiny files. Total wall time and case counts
are measured and reported. Evidence level is L2 simulation only. No inference,
weights, hardware, service or speed claim is involved.

## 6. Next named consumer

Coordinator D integrates the adapter with the pinned md4 gate and independent
terminal store, then reruns the a146 F6 probe against that integration. The next
named test is D's integration replay of the sealed-plus-fabricated-close attempt
against the observer close requirement.
