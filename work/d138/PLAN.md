# d138 plan — c16 independent review

Scope: pinned c16 only (`base`/`candidate`/manifest/patch); CPU-only, core 0, one job.
1. Verify manifest 259 entries, pin hashes, forward/reverse patch replay and exact file scope.
2. Inspect integrated changes: shared page-table index entry, direct mapped frame production/status stamp, dead-chunk block validation/elision, YOCO late_dead, fabric preflight capability bit, CMake registration.
3. Run isolated CPU gates: caller extraction/compile + faults, fabric preflight, yoco/helper tests, random late_dead property, CMake ON/OFF/default/config validation, host compile of mandatory device test.
4. Run negative controls: late_dead always-dead, stamp offset, pin validator, shared off, capability off, plus custom dead-block fault.
5. Record exact pin, commands, raw evidence, conditional perf bounds and residual device-only gates in REPORT.md.
