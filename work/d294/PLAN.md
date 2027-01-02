# D294 PLAN — complete synthetic evidence on one integrated path

## Goal / decision
Prove that one synthetic CPU path (D263 framing + D266 history/state + D278 selection/draw
origin + D272 affirmative rank evidence + D289 bitwise full-logit compare) discriminates the
required cases and preserves every component baseline/failure check. Deliver isolated
executable + command + aggregate statuses/bytes/timing, or first conflicting binding witness.

## Seam hypothesis (to falsify)
Real source-extracted step (patched f20 candidate: D263→D278→D266 applied fuzz=0) emits
DecisionRecords (with `smp`) through spec_telemetry frame; per-row history/epoch come from
D266-patched SeqState; rank mask comes from D272 `finalize_pick_batch` over evidence log;
full rows come from D289 `compare_arms` per row. Fixed comparison order:
1 history/state (ordered_inputs → active_mask → epoch per slot → full [0,end) history → mode)
2 affirmative rank evidence (3-bit, split/stride)
3 exact logits (all 3 shards, non-winning incl last shard)
4 selection/draw origin (smp org/path/chosen/sampled/draws/draw_id/rel/acc/flags + pick)
5 commit/cancellation (event flags, callback refusal, cancelled count)
Null/unknown fields compared as unknown, never filled to 0/equality; missing GPU draw =
UNKNOWN at draw_id; rank absent with zero payload = UNKNOWN at rank_evidence, vs legal
all-zero payload + evidence 0b111 = EQUAL. Mixed slots = per-row epoch/history binding (D289
single Epoch/History is the conflicting seam; wrapper binds per row and calls D289 per row).

## Falsifiers / controls (all kept)
- Baseline f20/D263/D266/D278 defects still reproduce (pure-prefill dropped, tail-only chain,
  sampled placeholder/mixed argmax, fake rank present from zero bytes, ordinal-37 non-top
  frame blind) + all D278 C++/tuple checks, D263 64KiB/refusal/clamp, D266 lifecycle,
  D272 fake-transport controls, D289 32 controls.
- Middle-of-long-prefix (33024) token flip -> MISMATCH history local 5+idx; same tail digest.
- Last-shard nonwinner flip (row,2,43071), 40-row ordinal37 local17.
- rank absent (evidence bit missing, zero payload) -> UNKNOWN rank_evidence; legal all-zero
  both arms -> EQUAL (words=129280).
- missing GPU draw (sharded path, draws=0/draw_id=0) -> UNKNOWN selection_draw draw_id;
  null fields never skipped, one-sided known/unknown -> UNKNOWN.
- mixed slots (greedy+sample) equal -> EQUAL; slot1 epoch/scope flip -> MISMATCH epoch(row1).
- rejected callback -> CommitCancel MISMATCH vs accepted (refused count/status/event flag).
- cancel -> CommitCancel mismatch vs no cancel; equal cancels -> EQUAL.
- ordinary disabled config: hostile note ignored, frame bytes == f20 baseline ordinary bytes;
  synthetic-off restore/history leaves chain off.
- two-edit negative controls: removing evidence gate / history compare / smp draw check /
  commit check flips paired control (compile-time -DD294_MUT_*).

## Cost / bounds
Single core lock 2, <450 MiB, bounded fixtures (33024 history, 1-40 rows, chunk 1024 words),
no services/ordinary capture/HIP. Report exact bytes/row (smp legacy 1060→1137), 24 B trace,
frame size, ns/word compare, wall.

## Next consumer
Coordinator F: adopt per-row epoch/history binding + fixed stage order; keep D272 evidence
log assertion and UNKNOWN for sharded draw; next named test: real capture hook feeding this
comparator on unfused/sampled path.
