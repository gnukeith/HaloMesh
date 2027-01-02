# D325 REPORT — worker agreement before and after the final collective

Critical A engineering · owner `work/d325` · lock/core 8 · L3 host synthetic only.
Decision: **red after the final collective**. The pinned `y23` one-phase gate
(`dspine2_group_gate.hpp`) and the strongest competitor `mb4` two-phase gate both
reject clean mismatches and empty groups symmetrically, and both keep the
known `0/0/9` original failure as a control. But an asymmetric transport return
*after data received* at the resolve terminal gate leaves peers returning OK and
delivering commits/callbacks while the failing rank returns error with no
commit/callback; a late DMA completion at the same point produces the same red.
The next step stays divergent (fatal latch + transport sequence skew). This red
cannot be fixed by narrower record packing; it requires a gateway/worker
protocol change (commit/ack after the final collective before callbacks, or
worker-health/fatal propagation into the commit decision).

## 1. Inputs, pins, reproducibility

All referenced inputs were present and readable at outset and after the run.
Verified with `sha256sum -c --quiet manifest.sha256`:
`Q/d269`, `Q/d305`, `Q/p10`, `cycle/pinned/{mb4,y21,y23}`. All hashes are bound
in `inputs.sha256` (60 paths relative to `cycle`, checked before and after run).

Briefs `cycle/brief.md` and `compare-v1/brief.md` were updated externally at
16:20 UTC during the session (owner decision 16:11 UTC: only the two named
inference targets are authorized; no new checkpoint work). They were re-read;
they add no new requirement to this host-only agreement test and no weights or
checkpoints were touched.

Reproduce (lock 8, core 8, ulimit, TMPDIR=this folder):

    cd work/d325 && bash run.sh

`run.sh` verifies manifests, runs the real-type compile probes, builds
`orig` (pinned y21, no gate), `mb4` (pinned y21 + pinned mb4 patch, the same
strongest-competitor construction as d269), and `y23` (pinned y23) with
g++ 16.2.1 and clang++ 23.1.8 using
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread`,
runs under `flock -x limits/8 taskset -c 8`, compares normalized logs, and
writes `results-{orig,mb4,y23}.txt`. All three arms end `failures=0` and
g++/clang++ normalized logs are identical.

## 2. Real-type fix and source anchors

`ModelWeights::dspine2` is `std::unique_ptr<Dspine2W>`
(`V/runtime/src/runtime_internal.hpp:1042`). The pinned gate line
`pinned/y23/candidate/runtime/src/dspine2_group_gate.hpp:84` and
`pinned/mb4/candidate/runtime/src/dspine2_group_gate.hpp:94` contain
`uint32_t(e.w.dspine2)`, which is ill-formed for that real type. Our extracted
copy in `work/d325` uses `uint32_t(bool(e.w.dspine2))` and mirrors the real type
with `std::unique_ptr<int> dspine2` in `Fixture` (`caller.hpp`). The run includes
`type_probe.cpp` (unpatched expression) and `type_probe_ok.cpp` (bool conversion):
both compilers reject the former and accept the latter (`results-*.txt` header).

Source-bound production slices (extracted by `extract.py` with `#line` anchors):
* Gate: `y23/candidate/runtime/src/dspine2_group_gate.hpp:158-202` (one
  `allgather_equal_bytes` at 175, exact `memcmp` at 189, seal at 198-200,
  ordinal increment at 202) and `:215-218` terminal close.
  MB4: `mb4/.../dspine2_group_gate.hpp:177-247` (header inline at 196, body
  allgather at 226).
* Drafting: `y23/.../spec.cpp:1204-1231` `propose_batch`, `:1236-1444`
  `resolve_drafts` (terminal close at 1444), `:1447-1472` `run_drafts_budgeted`
  (group admit at 1463, `dspine2_draft_batch` at 1471, decline at 1472).
* Group collectives: `y23/.../dspine2.cpp:33-64` `dspine2_allgather_topk`,
  `:471-553` hybrid `exchange_inline`, `:593-605`
  `dspine2_agree_error_and_payload`, `:1730-2285` `dspine2_draft_batch`
  (packet allgather at 2007, agreements at 2029/2086/2281, hybrid at 2103/2123).
* Callback ordering: `V/runtime/src/forward.cpp:2732-2752` `TokenSink::emit`
  invokes the external callback only on rank 0; `:2772` calls `resolve_drafts`
  before target work; `:3296` and `:3347` emit callbacks; `:3036` `finish()`
  calls `propose_batch` after callbacks, at `:3322` and `:3407`.
* Transport ordering modelled from `V/runtime/src/collectives.cpp:720-735,825-830`
  and `V/transport/src/rdma_fabric.cpp:295-303,966-982,4262-4356,4662-4996`:
  per-rank `next_seq`/`next_inline_seq`, per-rank latched `fatal_status`
  (`set_fatal`), `wait_links` poll → ready → deadline, `next_seq++` only after
  validation/copy, `next_inline_seq++` only after peer copy/consume.

## 3. Host transport model and injection

The harness (`caller.hpp`, `d325.cpp`) drives the extracted production gate,
`propose_batch`, `resolve_drafts`, `run_drafts_budgeted`,
`dspine2_agree_error_and_payload`, `dspine2_hybrid_suffix_extend`, and the
packet allgather through one three-rank model: separate AG/INL sequences per
rank, per-rank fatal latch, payload only usable when posted/ready, deadline
checked after ready as in `wait_links`, and semantic call labels
(`gate.group.ag`, `gate.terminal.ag`, `gate.group.hdr`, `gate.group.body`,
`packet`, `agree.k`, `agree.sel`, `hybrid`). Injected faults:

* `asym_after_data`: all three ranks post and receive data, target rank returns
  `HM_ENGINE_E_RDMA` (4) after ready and latches fatal without advancing seq.
* `late_dma`: target rank sees peer data only after deadline; peers complete
  normally; target times out at deadline, latches fatal, does not advance seq.
* `abort_before` / `launch_timeout`: target does not post and returns 4; peers
  wait to deadline and timeout 4.
* `abort_after`: target posts then returns 4.
* `empty_group`: direct empty group span and mixed empty/terminal vs group.

`StepObs` records status, entries, per-rank commits, callbacks/events, tokens,
pre/post `state_hash` per rank/slot, and the first divergence by channel call
ordinal/sequence and gate phase/ordinal/kind. All fault-event lines are printed
sorted deterministically; timing is normalized out for compiler comparison.

## 4. Controls (expected vs observed; all checked)

| control | orig (y21) | mb4 (two-phase) | y23 (one-phase) |
|---|---|---|---|
| `clean_deferred` 2 steps | `0/0/0` ent `1/1/1` cb `6/6/6` state_eq 1 | same, gate_r 4 | same, gate_r 3 |
| `out_of_order_eager` | `0/0/0` ent `1/1/1` cb `2/2/2` (known silent 2) | `9/9/9` ent `0/0/0` cb 0 | `9/9/9` ent `0/0/0` cb 0 |
| `reversed_slot_eager` | `4/4/9` ent `1/1/0` (rank2 9; peers timeout 4) | `9/9/9` ent `0/0/0` | `9/9/9` ent `0/0/0` |
| `mismatch_anchor` | `4/4/9` ent `1/1/0` | `9/9/9` ent `0/0/0` cb 0 | `9/9/9` ent `0/0/0` cb 0 |
| `late_local_error` | **`0/0/9`** ent `1/1/1` commits `2/2/0` cb `6/6/0` state_eq 0 | `9/9/9` ent `1/1/1` cb 0 | `9/9/9` ent `1/1/1` cb 0 |
| `empty_group_integrated` | `4/4/9` ent `1/1/0` | `9/9/9` ent `0/0/0` cb 0 | `9/9/9` ent `0/0/0` cb 0 |
| `DIRECT empty-group` / `mixed-empty` | n/a (no gate) | `9/9/9`, sealed `9/9/9`, rounds 1, ord 0, events 3 | same |

The required `0/0/9` original outcome is preserved by `late_local_error`: all
group collectives complete, then rank 2 returns 9 after data; rank 0/1 commit
and callback (`cb=6/6/0`) while rank 2 does not. Both gated arms turn that into
`9/9/9`, callbacks 0. The original reversed-slot control differs from d269's
partial `GatherBar` result: real allgather makes peers timeout 4 (`4/4/9`),
while rank 2 still fails 9; this is a transport-model correction, not a gate
regression.

## 5. Fault matrix (g++ == clang++; full traces in `results-*.txt`)

### 5.1 Key red after the final collective (y23 and mb4)

`asym_terminal_resolve` (rank 2 target, resolve terminal gate phase 1 ordinal 1,
`asym_after_data`):

| arm | status | entries | commits | cb (rank0/1/2) | tokens | state_eq | gate_r / gate_to | first divergence |
|---|---|---|---|---:|---|---:|---|---|
| y23 | `0/0/4` | `1/1/1` | `2/2/0` | `6/6/0` | `6/6/0` | 0 | 2 / 0 | `AG idx=3 gate.terminal.ag` status `0/0/4`, data `1/1/1`, fault `none/none/asym_after_data` |
| mb4 | `0/0/4` | `1/1/1` | `2/2/0` | `6/6/0` | `6/6/0` | 0 | 3 / 0 | `INL idx=5 gate.terminal.hdr` status `0/0/4`, data `1/1/1`, fault `none/none/asym_after_data` |

Rank 0/1 return OK from `resolve_drafts` and proceed to verification, commit,
and external callbacks (`forward.cpp:3296/3347`); rank 2 returns error after the
same bytes were received and does not commit/callback. Rank-0 external callback
evidence is `cb=6` on rank 0 while rank 2 has `cb=0` and unchanged state.

`asym_terminal_resolve_rank0` (rank 0 target): `4/0/0`, commits `0/2/2`,
cb `0/6/6`, state_eq 0, first divergence at the same terminal call with
`fault=asym_after_data/none/none`. Rank 0 external callbacks are 0 while peers
commit, the opposite partial-commit direction.

`late_dma_terminal_resolve_retry` (rank 2 target, late DMA at resolve terminal):

* Step 1: `0/0/4`, cb `6/6/0`, state_eq 0, red 1; first divergence at
  `gate.terminal.ag`/`.hdr` status `0/0/4`, data `1/1/0`, fault
  `none/none/late_dma_timeout`. Same partial commit/callback red.
* Step 2: `4/4/4`, entries 0, cb 0, state_eq 0 (persists), red 1; first
  divergence at propose terminal gate status `4/4/4`, posted `1/1/0`, fault
  `timeout/timeout/fatal_latched`. The fatal rank cannot post; peers timeout.

`asym_terminal_resolve_retry` (asym after data at resolve terminal):

* Step 1: `0/0/4`, cb `6/6/0`, state_eq 0, red 1.
* Step 2: `4/4/4`, entries 0, cb 0, state_eq 0, red 1; first divergence at
  propose terminal status `4/4/4`, posted `1/1/0`, fault
  `timeout/timeout/fatal_latched`.

### 5.2 Gate admission and group collectives

| scenario (y23 unless noted) | status | entries | cb | state_eq | red | first divergence / disposition |
|---|---|---|---:|---:|---:|---|
| `asym_gate_group` | `4/4/4` | `1/1/0` | 0 | 1 | 1 | `gate.group.ag` idx1 status `0/0/4`, data `1/1/1`, fault `none/none/asym_after_data`; peers enter group work (proj=2, pkt=2), rank2 0 |
| `asym_gate_group` (mb4 header) | `4/4/4` | `0/0/0` | 0 | 1 | 0 | `AG idx=0 missing rank event`; peers timeout in body before work |
| `asym_gate_group_body` (mb4 body) | `4/4/4` | `1/1/0` | 0 | 1 | 1 | `gate.group.body` status `0/0/4`; peers enter group work |
| `late_dma_gate_group` (y23) | `4/4/4` | `1/1/0` | 0 | 1 | 1 | `gate.group.ag` status `0/0/4`, data `1/1/0`, `late_dma_timeout` |
| `abort_gate_group_after` (y23) | `4/4/4` | `1/1/0` | 0 | 1 | 1 | `gate.group.ag` status `0/0/4`, `abort_after`; mb4 header `0/0/0` red 0 |
| `asym_packet` (all arms) | `4/4/4` | `1/1/1` | 0 | 1 | 0 | `packet` status `0/0/4`; rank2 fatal cannot publish terminal; peers timeout before callbacks |
| `asym_agree` (all arms) | `4/4/4` | `1/1/1` | 0 | 1 | 0 | `agree.sel` status `0/0/4`; same fail-stop before callbacks |
| `asym_hybrid` (y23/mb4) | `4/4/4` | `1/1/1` | 0 | 1 | 0 | y23 `gate.terminal.ag` `4/4/4` posted `1/1/0` timeout/fatal; mb4 hybrid `0/0/4` then terminal timeout |
| `asym_hybrid` (orig) | `0/0/4` | `1/1/1` | `6/6/0` | 0 | 1 | `hybrid` status `0/0/4`, data `1/1/1`; no gate, peers commit/callback |

The gated `asym_packet`/`asym_agree`/`asym_hybrid` rows are fail-stop because
the failing rank latches transport fatal and cannot publish the terminal
record; peers timeout at the next collective or terminal gate before any
callback. On the ungated original, the same `asym_hybrid` leaves rank 0/1
committed (`0/0/4`, cb `6/6/0`), showing the gate's value for group-collective
faults but also its limit when the terminal collective itself fails.

### 5.3 Bounded fail-stop controls

* `abort_gate_group_before_retry`: step 1 `4/4/4`, entries 0, cb 0, red 0,
  first divergence `gate.group.*` posted `1/1/0`, fault
  `timeout/timeout/abort_before`; step 2 `4/4/4`, entries 0, cb 0, red 0,
  first divergence `none` (all fatal latched). Bounded symmetric fail-stop.
* `launch_timeout_gate_group_retry`: step 1 `4/4/4`, entries 0, cb 0, red 0,
  fault `timeout/timeout/launch_timeout`; step 2 `4/4/4`, entries 0, cb 0,
  red 0, first divergence `none`. Bounded symmetric fail-stop.
* `abort_hybrid_before` (all arms): `4/4/4`, entries `1/1/1`, cb 0, red 0,
  first divergence `hybrid` posted `1/1/0`, fault
  `timeout/timeout/abort_before`.
* `empty_group` direct/mixed and integrated: `9/9/9`, no entries, cb 0, ordinal
  stays 0, one published record per rank (events=3); a second close on the
  sealed gate returns 9 without another publish. Bounded symmetric refusal.

### 5.4 Propose terminal gate and next-step retry

* `asym_propose_terminal_retry` (fault on step 1 propose terminal phase 0
  ordinal 0): step 1 `4/4/4`, entries 0, cb 0, red 0; first divergence at
  propose terminal `status=0/0/4`, data `1/1/1`, `asym_after_data`. Peers
  proceed to resolve group gate and timeout (`gate_to=2`) before callbacks.
  Step 2 `4/4/4`, entries 0, cb 0, first divergence `none` (all fatal).
* `asym_propose_terminal_after_cb_retry` (same fault skipped once, fires on
  step 2 after step 1 clean callbacks): step 1 clean `0/0/0`, cb `6/6/6`;
  step 2 `4/4/4`, entries 0, cb 0, red 0; first divergence at propose terminal
  `status=0/0/4`, data `1/1/1`, `asym_after_data`; peers timeout at resolve
  group gate (`gate_to=2`). Previous-step callbacks were already equal; the
  fault stops the next step via timeout/fatal rather than creating new
  callback divergence in this model.

## 6. Where a red requires gateway/worker protocol change

1. **Resolve terminal gate red (`asym_terminal_resolve`,
   `late_dma_terminal_resolve`) — requires gateway/worker protocol change.**
   The gate record was byte-equal and the transport returned OK to ranks 0/1;
   only rank 2's local return failed after data arrived. Peers then passed
   `resolve_drafts` (`spec.cpp:1444`) and committed/callbacked
   (`forward.cpp:3296/3347`) while rank 2 did not. No packing/ordering change
   inside the gate can make rank 0/1 learn that rank 2's local call failed
   after the same bytes arrived. Needed: an explicit commit/ack barrier after
   the final collective before any callback/target commit, or rank-0/gateway
   commit gated on worker health/ack from all ranks, with bounded timeout and
   fail-closed behavior. Next-step retry also needs fatal/worker-health
   propagation to avoid peers blocking in the next scope.
2. **Propose terminal gate after callbacks (`asym_propose_terminal_after_cb_retry`)
   — requires gateway/worker admission/health protocol change.** Callbacks of
   the previous step are already delivered equally; the failing rank stops and
   peers time out at the next resolve group gate. A worker-health/fatal
   propagation at step admission (and bounded timeout accounting) is needed to
   fail the step consistently without wasting the next collective wait.
3. **Gate group admission red (`asym_gate_group` y23 / mb4 body,
   `late_dma_gate_group`, `abort_gate_group_after`) — gate/transport admission
   protocol change.** Peers admit the group and execute local projection/packet
   work while rank 2 has already failed; the later timeout prevents callbacks
   but not wasted work or entry divergence. A post-decision confirmation/ack or
   transport error propagation before group entry would close this; without it
   the current design is fail-stop only at a later collective.
4. **Group-collective faults before the terminal gate (`asym_packet`,
   `asym_agree`, `asym_hybrid` gated) — currently fail-stop, no callback red.**
   The failing rank's latched fatal prevents it from publishing the terminal
   record; peers time out at the next collective/terminal gate before
   callbacks. This is a bounded proof for the tested model, at the cost of a
   timeout and lost step; it does not require a callback protocol change, but
   reducing the timeout cost or propagating fatal early would require the same
   worker-health protocol.
5. **Safe bounded controls:** abort-before/launch-timeout/abort-hybrid-before
   and empty-group cases are symmetric fail-stop/refusal in this model; no
   callback/commit divergence was observed.

## 7. Limits, cost, uncertainty, gaps

* L3 host synthetic only: no HIP/ROCm, RDMA hardware, native weights, model
  parity, tokenizer, real client, TTFT or decode tok/s claim. Timings in
  `results-*.txt` are host wall times of the synthetic fixture (clean ~0.1–2 ms,
  timeout cases ~8–9 ms with model timeout 8 ms); they are not device costs.
* The model emulates per-rank `next_seq`/`next_inline_seq`, per-rank fatal
  latch, poll→ready→deadline ordering, no-post aborts/launch timeout, and late
  observer delivery; it does not emulate CQ error codes, multi-QP stripe
  ordering, monitor thread, real 1 s production timeout, or actual
  `hm_rdma_allgather_bytes`/`hm_rdma_engine_exchange_inline` memory ordering.
* `dspine2_mock` replaces device `dspine2_draft_batch` with source-bound
  selector/agreement/packet/hybrid calls; gate, propose/resolve/run_drafts
  budgeted, agreement and hybrid are extracted production code. No D321
  narrower-packing work was read or used.
* `p10` corrected filtered verifier and `d305` active-mask stop/carry were read
  as references; this task does not re-test sampling distribution or stop/carry
  costs.
* Next named test for coordinator A: run this injection matrix against the real
  `hm_rdma_allgather_bytes`/`hm_rdma_engine_exchange_inline` on the isolated
  three-node fabric with controlled completion/deadline skew and injected
  one-sided post-data errors, then test an explicit post-final-collective
  commit/ack (or worker-health gate) for exact callback/state parity.

## 8. Artifacts and hashes

`run.sh` verifies `inputs.sha256`; `local.sha256` binds source artifacts; full
file list in `manifest.sha256`. Source artifact hashes (sha256):

| file | sha256 |
|---|---|
| `PLAN.md` | `e7be78658c6315b3e2c9a6ccc65c38f3bd36ef0753a10c698c1f7876c40e2b8d` |
| `caller.hpp` | `8e3914252663d3ae6dc4b75052e039fad2f6cebce354e34ea7d90dbc5be0104d` |
| `extract.py` | `8ec9312a9d0292c124c91c7b0d1f558addbbe3ec4a8373bc416a3179546f6e36` |
| `d325.cpp` | `82449a46533a130f7cc08e167eecb6c3ea0eacbc1c52e636b57afdad7137741a` |
| `run.sh` | `dd26546fdadea46475b52a0e9ebc0782576f7abf6b0f9e03418416d633eb04c1` |
| `type_probe.cpp` | `ecc4d341ab4b4eb7b75270af018c5bcc4dd636f5323d934cf562d0c0ff0d5be8` |
| `type_probe_ok.cpp` | `f192d9145e4877a8d80f04d89c46ad72226f7b351e74e8fedeb9dad14f452f67` |
| `inputs.sha256` | `8f98db79d6a0836829ac9227529f3b27a01103093befe6fe916b5c373a07b1ad` |
| `results-orig.txt` | `d4b6eb9204be33263fee9a94e37223515d27c372306164e65aaf7dbfaca05e7a` |
| `results-mb4.txt` | `0d14fb0dc9ca7420e7848f48117193adad4df459bfbebf13803ea32fd6b8aa4d` |
| `results-y23.txt` | `182a23d030aa33f702b58c0b7ec64207ff1c5ba831e3d0225e64db549b85e149` |

Digests / checks: `orig digest=8c95e98bf9da1f79 checks=22 failures=0`;
`mb4 digest=22627ab6dd7b4445 checks=66 failures=0`;
`y23 digest=d6282a8367976a6a checks=66 failures=0`; g++ and clang++ normalized
outputs identical for all arms. Commit nothing; no tracked files changed.
