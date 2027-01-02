# d133 plan: paired trial oracle vs pooled and rollback rivals

Decision for MD1/A114: which estimator may declare a speed gain from paired
event trials, and where pooled-token / rollback-credit claims diverge.

Canonical contract (events.md + a114): complete matched work per run
(arrival -> complete, fixed committed target, stop success), canonical client
receipt ticks for full elapsed, every rolling 10 s window with edge t+1,
p99 + max stall including start/end silence, path/observation matched inside
each pair. Speed = matched tokens / complete elapsed. Paired effect:
d_j = ln(speed_c/speed_b), mean + t_{n-1} CI. Gate: n>=5 pairs, n>=10 when
|ratio-1|<2%, every delivery/complete/path check green.

Misleading rivals to expose:
1. naive token pooling: active/engine span, repeated tokens as iid (√N CI),
   ignores cluster/pair correlation, final silence, path mix, truncation.
2. rollback credit: delivered partial + restored prefix tokens over active
   time excluding rollback/restore interval; retries count as fresh credit.
3. mismatched observation/path/work: engine vs client, cold vs warm pair,
   300/400 truncated, spec b=2 vs plain c=1 per-step rate.

Fixtures: interrupted/recovered, missing trailing window, correlated tokens
(10 pairs), truncated work, spec-baseline step rate, observation mismatch,
path mix, rollback skew, plus positive 3x, positive small 10-pair, 5-pair
small underpowered, zero, regression, delivery boundary enumeration.
MD1/A114 discriminating fixture: 10 pair common-mode small win (unpaired
pool misses, paired detects) + false pooled win (paired rejects).

Files: oracle.py (library + CLI), test_oracle.py (controls + fixtures +
write fixture_md1.json/observed.txt), run.sh (pins, core 9 lock, caps).
No model speed claim; L1/L2 host only.
