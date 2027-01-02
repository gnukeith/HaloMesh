# md1 PLAN — exact-comparison manifest + local fixture-only controller (D1)

Directive D1, assignment md1. Sole writable destination: `work/md1` in this isolated
worktree. Nothing is committed, deployed, built or executed against a target.

## 1. Current full path and cost

The comparison the department needs is "original vs unchanged-packet Y12 (primary) and
C13 (independent alternative)". Today that comparison exists only as prose: pinned trees,
two patch packets, and a frozen event contract (`cycle/compare-v1/events.md`). What does
not exist is (a) a hash-exact statement of *what* is being compared and (b) any executable
object that runs the mandated protocol and can be shown to discriminate.

Cost of the gap: every downstream claim about Y12 or C13 would rest on an unverified arm
identity and on ad-hoc counting, and a synthetic count could be mistaken for speed.

## 2. Work to remove

1. Arm-identity ambiguity. Remove it by proving, by hash, that the original is exactly
   `reference-v8/kernels` (alias V) and that each pinned candidate is exactly base+patch.
2. Protocol ambiguity. Remove it by freezing the run plan and the change/noise decision
   rules in a file whose hash is recorded before any data is seen.
3. Silent-pass ambiguity. Remove it by making every gate fail loudly and by proving each
   gate fires on a fixture that deliberately violates it.

## 3. Assumptions

- A1. The pinned `base/` entries describe V. Verified, not assumed (see REPORT.md).
- A2. No checkpoint, weights, engine config, build config, target access or per-token
  client tape is supplied. Therefore no real inference, no real timing and no parity
  check is possible here. Everything this assignment produces is fixture-level.
- A3. `events.md` is the event contract. The controller re-implements its required
  accounting; it does not execute `d64/workload_eval.py` (which imports `http.client`).
- A4. Rolling-window and headroom semantics mirror `d64` constants and its
  closed-left/open-right exact minimum-window scan, re-implemented locally.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity: if the controller is correct and discriminating, the department gets a
single object that can run the mandated ten-pair comparison for Y12 and for C13 with arm
identity bound to tree hashes, so no later measurement can be attributed to the wrong
packet.

Counterargument: a controller that passes its own fixtures proves only that it is
self-consistent. It cannot raise evidence above L2, and it cannot say anything about
whether Y12 or C13 is faster. That limit is the point: the deliverable is a measuring
instrument, not a result.

## 5. Minimal disproof

The controller is disproved if any of these hold:

- the negative control (original vs original) reports a change;
- a fixture with a real synthetic difference reports no change;
- any deliberately violating fixture (shared history, cross-arm cache, overlapping arms,
  missing interruption, short headroom, failed restore, censored stream) is accepted;
- a restart over a journal that is not strictly closed is allowed to proceed;
- a fixture is allowed to be reported as primary or as a speed claim.

## 6. Exactness

Arm identity is hash-bound: a fixture tagged as an arm must carry that arm's pinned tree
sha256, and the controller re-checks it against the manifest. Committed tokens are
counted exactly once. Offered, eligible, executed, rejected, discarded, unused, replay,
callback and client counts stay separate. Missing values stay unknown and are never
coerced to zero. Idle and active intervals stay separate.

## 7. Independent validation

The controller ships with a self-test that must fail when the detector is broken
(two-edit check), a negative control, a positive control, and one violating fixture per
gate. Independent review is not performed here: per `review policy` the coordinator
[Local workflow details omitted.]

## 8. Future isolated hardware protocol (not executed here)

Only after a full checkpoint, engine config and target access exist: run the same ten
balanced pairs per arm on the real engine with 409,600-token independent histories plus
headroom, record the events of `events.md`, and feed them to this controller unchanged.
The controller must then refuse to qualify unless every gate passes and the negative
control shows no change.

## 9. Retention and fallback

Retain: `manifest/` (frozen manifest + decision rules), `src/`, `run.sh`, `artifacts/`
outputs. Fallback experiment if the decision rules are judged too strict: keep the same
plan and gates and change only `manifest/decision_rules.json`, which forces a new manifest
hash and therefore a new, separately reviewable run.