# D302 PLAN — combined (D259) vs d274 early-reader comparison on one cold calendar

Owner `work/d302` only, lock 5/core 5. Q=compare-v1, V=reference-v8/kernels.
Arms bound from source, no semantic edits:
- `combined` = V + Q/d259/combined_vs_V.patch (D216 retain + D217 upfront),
  `engram_io.cpp` sha256 942a41d4...eee5ab.
- `d274` = Q/d217/upfront + Q/d274/d274.patch (retirement index + upfront),
  `engram_io.cpp` sha256 acda11b1...ff753.
- controls `upfront`, `orig` (Q/d217).

Falsifiers:
F1 (parity): any strict status/order/callback/sink/oracle/cleanup/next-retry diff
   between combined and d274 over the 92-case suite x qd 1/64/128 or the 163-call
   fault matrix (adverse layouts, submit/fault/cancel/timeout/retry).
F2 (metric): time-to-first-chunk (first_consumed_ns + chunk0 vclock) and whole
   (wall/host/vclock) measured on identical fixtures/qd/latency, validation scan
   included in first-submit/first-chunk (also timed alone at 512/8192 so no
   pre-scan/reported-scale split).
F3 (memory): allocations (count+bytes during call), owned vec/page/retire bytes,
   peak RSS, early bytes before first callback (submitted + copied pages/rows).
F4 (hit/cold/alias): cold no-hit 512/8192, cross-chunk alias dup/collide/evict/
   capcross, tier1 hit-pattern mix, qd 1/64/128, L=0 and known L=100us.
F5 (negative control): corrupted `sqe->off` mutant must be caught by oracle/suite.
F6 (decision): if neither arm dominates, return a data-independent online first-
   chunk rule (no new runtime knob) and measure it on the same calendar.

Deliver: PLAN/REPORT, harness, scripts, raw measuring logs, hashes, repro command.
