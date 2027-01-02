# D278 sampling-evidence fixture (integration owner F)

`rows.jsonl` (one per emitted decision, 27 rows) is the stable normalized contract:
- `origin`: `unknown|greedy|sample` (explicit; adapter/forward call site)
- `path`: `greedy_pick|greedy_accept|greedy_correct|greedy_bonus|sample_direct|
  sample_gumbel|sample_accept|sample_correct|sample_residual|sample_bonus|sample_sharded|unknown`
- `chosen_row`: row index used for the emission (== `in.row`)
- `result`: emitted/sampled token (== `out`)
- `draw_id`: 64-bit hex tag of the first draw only (0 for greedy/sharded/unknown);
  no seed or RNG state exported. Formulas: filtered=`Rng(filtered_rng(...)).next()`,
  gumbel=`k_logits_gumbel` splitmix hash for result token, spec=`verify_one_row`
  vrng first `next()`. Recompute in `src/verify.py` (`tag_*`).
- `draws`: 0 greedy/sharded, 1 first draw, 2 reject+residual correction
- `relation`: `equal|unequal|no_pick|partial|unknown` against complete merged pick
  (`prs==7`, all 3 tokens present, winner/winner_rank recomputed). `no_pick` for
  all-sampled prepare early-return; `partial` for missing rank/inconsistent winner
  even if result==winner. Never confident equal on missing choice.
- `accepted_before`, `flags` bit0=explicit, bit1=prefill, bit3=rejected draft
- `pick.complete` tells whether `pick.winner` is usable evidence.

`frames.jsonl` (17 raw v2 frames, schema `halomesh.spec_telemetry.v2`) is the
wire twin; each decision carries `smp:[origin,path,chosen_row,result,draw_hex,
draws,relation,accepted_before,flags]` and unchanged D263 `run/emitted_in_run`.
Legacy records constructed without `smp` evidence omit `smp` entirely (D263
bytes/width unchanged). Order in frames matches `SELECT` order in make_fixture.

Required consumer checks:
- sampled no-pick row: `origin==sample && relation==no_pick`, do not expect prs=7
- mixed row: greedy `origin=greedy,rel=equal`; sampled `origin=sample,rel=unequal,
  pick.winner=88,result=99`
- correction path: `rejected` flag + `draws=2` for `sample_residual`; `draws=1`
  for onehot `sample_correct`; `accepted_before` counts prior accepted drafts
- sharded/unknown draw is 0; never infer equality from placeholder winner
- `cancel_reject` frame has `cancels=1`, `interrupted.refused=1`, decision seq7
  preserved, no decision for cancelled seq9.
