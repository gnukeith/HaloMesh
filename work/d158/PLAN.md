# d158 plan — blind review of pinned y16

1. Verify pin closure: `manifest.sha256` (f5fa3508…), `candidate.patch` (0a006bcc…), exact forward apply and reverse apply, all 253 manifest lines = 126 base + 126 candidate + patch.
2. Read `candidate/runtime/src/dspine2.cpp` fast/generic merge + every caller (stage pass-1 unordered; core top-16 ordered; tests), transport layout/bounds, and `runtime_internal.hpp` constants.
3. Extract candidate/base units verbatim (`gen.py` → `funcs.inc`); build CPU differential:
   - candidate vs base bit-exact (IDs + float bits), ordered + unordered;
   - independent oracle of documented winner set/threshold/input-order tie rule;
   - edge matrix: signed zeros (incl. duplicate id ±0 at boundary), exceptional NaN/±Inf/UINT32_MAX/id≥2^31 mixed rows, single-rank concentration, duplicate keys, kpr 65..1024, kout 65..2*nvalid, ordered fallback, rows 0..128;
   - 8 source mutants must be caught;
   - single-core ASan/UBSan pass and host timing at caller shapes rows 8/64/128×k1024.
4. Record reproducible commands, checksums, evidence level L1/L3, limits, disposition. No checkout edits/HIP/network/hardware.
