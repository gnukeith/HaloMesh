# D266 PLAN — full-history synthetic identity across prefix lifecycle

Owner `work/d266` only. Lock/core 10. Inputs bound read-only: `cycle/pinned/f20`
(manifest `5f8cee64...`), `V=reference-v8/kernels/runtime/src`, `Q/d241`, `Q/d242`,
`Q/md6`, `Q/d237+supplement`, `Q/*.md`. Patch files allowed: `runtime_internal.hpp`
(history/prefix structs), `prefix.cpp`, `spec.cpp`. Test is CPU source-extracted from
f20 base + patched copies; fixed symbolic rows only; no HIP/Cargo/network/target.

## Decision / falsifier

H1: a minimal opt-in slot-local history tag (`chain_owner + chain_state`) carried in
`PrefixCheckpoint` (128-bit chain over `[0,end)`, not tail) plus a request-local
`PrefixScope` view (`open` flag + `view_until`) and `open_prefix_view`/`consume_prefix_view`
lifecycle fixes both D241 blockers:
(a) restored 33024-token histories with same 32768 tail keep distinct full chains and
continue exactly like a cold full history across live prefill, parked replay, and wrapped
speculative accept/rollback;
(b) after the prefix request's last emit append, `prefix_scan/start/end/cuts/digest` are
zero on decode rows while const parked scope still returns the owner; checkpoints bind
`hist_owner == request.scope`; synthetic-off/unknown-state checkpoints are rejected on
synthetic restore (no tail reconstruction).

Falsifier:
1. Two cold 33024 histories differing only in pre-[256] (restored from saved CP) yield
   different restored chains, each equal to independent `chain_step` over full prompt;
   baseline f20 restore yields equal tail-only chains.
2. After restore + prefill emit, `prefix_scope/start/end/cuts/digest` all 0 on next
   decode row; prefill row had non-zero tuple; `prefix_scope` const (parked) == owner.
3. Parked replay row at `abs_pos=processed` skips duplicate append, new rows append at
   `end`, final chain == cold reference over the full sequence incl parked token.
4. Spec verify beyond 65536 wrap: accepted/committed tokens advance chain; rejected
   drafts do not; rollback beyond wrap leaves chain == cold reference; CP saved after
   wrap restores exact chain/tail.
5. Cross-owner (scope A CP into scope B or key-tampered hist_owner mismatch) and unknown
   origin (hist_valid=0, synth enabled late with nonempty history) restore fail closed
   `HM_ENGINE_E_PROTOCOL`.
6. Ordinary path (synthetic off): chain_lo/hi stay 0, cp hist_valid=0, no chain_step
   executed; per-token append adds one null/bool view check; measured sizeof deltas x
   array cardinality reported.

## Scenarios (fixed symbolic rows `t(i) = (37*i+11)%257`)

cold_33024_ab, live_restore_33024_partial_target, parked_replay, spec_wrap_66048_rollback,
cross_owner, unknown_origin, stale_decode, ordinary_no_chain, checkpoint_roundtrip_wrap,
original_protocol_controls (unpinned/invalid/unpinned request, slot.pos constraints).

## Deliverables

`work/d266/patched/runtime/src/{runtime_internal.hpp,prefix.cpp,spec.cpp}` + `d266.patch`
(diff vs f20 candidate, apply `-p1`), `extract_sources.py`, `host_types.hpp`, `harness.cpp`,
`verify.py`, `run.sh` (harness prints sizes), `out/` extraction+binding+results+checksums,
`REPORT.md` with costs, negative controls, integration, named next test.
