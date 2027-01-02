# D266 REPORT — full history identity + request-local prefix view

Owner `work/d266`; lock/core 10; coordinator F consumer. Inputs read/verified:
`cycle/pinned/f20` manifest `5f8cee64...` (all files), `V=reference-v8/kernels/runtime/src`,
`Q/d241`, `Q/d242`, `Q/md6`, `Q/d237`+`supplement.sha256` (all manifests/sub manifests rc=0).
Patch touches only `runtime_internal.hpp` (history/prefix structs), `prefix.cpp`, `spec.cpp`.

## Decision

**Go.** Minimal opt-in identity + view lifecycle:
- `TokenHistory`: `chain_state {0 unstarted/off, 1 exact [0,end), 2 unknown origin}`,
  `chain_owner` (scope), `view_owner`; `reset_ring()`/`scrub()` reset all; anonymous
  attach removed.
- `PrefixCheckpoint`: `hist_lo/hist_hi/hist_owner/hist_end/hist_valid`; save only when
  synthetic opt-in on, state==1, owner==key owner, end==token_end; restore in synthetic
  mode rejects missing/invalid/owner-mismatched/end-drift (`HM_ENGINE_E_PROTOCOL`).
- `TokenHistory::append` (spec.cpp): chain_step only when `capture_chain`; pos0+empty ->
  state1; late opt-in with any preexisting tokens -> state2, chain zeroed (never tail
  reconstruction); restored tail append uses `capture=false` then copies full identity.
- Request view: `PrefixScope{owner, bool* open}` (mutable read = view, const read = owner)
  + `prefix_view_until/active` + `open_prefix_view/consume_prefix_view`. `restore_prefix`
  opens view (`until = max(target, pos + max(1,count))`), clears prior view/digest;
  `TokenHistory::append` closes view after committed append crosses `until` (last
  restore/prefill emit), zeroing digest/start/end/cuts and making row scope 0 while
  `const` parked scope stays owner. `purge_prefixes` uses persistent owner.

## Observed vs expected (both binaries exit 0)

Command: `bash work/d266/run.sh` (apply patch to temp copy, extract exact f20/patched
slices, compile both with `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
-ffp-contract=off`, `ulimit -c 0 -f 16384`, lock/core 10).

| control | base f20 | patched |
|---|---:|---:|
| checks / failures | 124 / 0 | 146 / 0 |
| same 32768 tail, distinct 33024 pre-history | `same_tail=NO` | `same_tail=YES`, chains == cold refs A/B |
| restore row tuple (scope/start) | 0xAA01 / 33024 | 0xAA01 / 33024 |
| live partial restore 33024->33152 + capture cp | tail-only | full chain ref 0..33152; cp2 hist valid/end/full |
| decode row after emit | `scope=0xA0A0 start=33024` stale | scope/start/end/digest/cuts all **0**; parked const=0xA0A0 |
| parked replay (replay skip + 3 rows + cp@33280) | stale, tail chain | chain == cold ref to 33280, cp roundtrip exact |
| spec wrap (N=66048, T=66176, 3 steps accept {2,0,4}) | stale, tail ref | 9 accepted + **9 rolled**; rejected-draft append flips chain control; ref+cp@66304 exact |
| synthetic-off cp -> synthetic restore | accepted | **REJECT**; off ordinary restore OK/no chain |
| key-tampered owner (key B, hist A) | **ACCEPT** | **REJECT**; key scope A->B both REJECT |
| late opt-in (append @pos128) | PARTIAL chain != full | UNKNOWN, chain 0; fresh empty state1 exact |
| ordinary off (N=256 append/restore/emit) | chain 0, stale remains | chain 0, cp hist_valid 0, view cleared |
| original protocol controls | OK | OK (valid, unpinned, pos/target mismatch, zero pos, no-prefix nonzero pos, dedup) |

Negative controls: baseline actual f20 slices show all D241 defects; rejected drafts in
spec step change independent ref; stale/unknown/cross reject closed; `append` ordinary
leaves `chain_lo/hi=0` (zero `chain_step` executed). Original checks unchanged.

## Cost / memory / zero extra steps

Measured `sizeof` (source-extracted exact structs, base -> patched):
`TokenHistory 104->128 (+24)`, `PrefixCheckpoint 128->168 (+40)`, `PrefixKey 40->48 (+8)`,
`SeqState 296->328 (+32)`. Engine fixed cost: `128*40 = 5120 B`; worst-case active
`256*32 = 8192 B`; **13,312 B (~13.0 KiB)/engine**. No per-token allocation/vector/index
change. Ordinary synthetic-off path: `capture_chain=false` skips chain_step
(one branch), restore/prefix synthetic blocks skipped, append adds one `view_owner`
null/active check until first emit then null; measured host append N=256 20-26 ns across runs (base 20-25 ns; noise; no speed claim). Zero extra plan rows/commits/replay steps:
ordinary live restore/prefill/emit sequence is identical row-for-row; only state
bookkeeping; synthetic chain work only on opt-in.

Run cost: patched 0.01 s wall / max RSS ~53,880 KiB; base 0.01 s / ~41,180 KiB
(both include ~11 MB host prefix buffer; <450 MiB), output ~100 KB, work folder 872 KB.

## Gaps / uncertainty

- No HIP/Cargo/full-model build here; patch dry-run+apply to temp f20 copy exact, extracted
  funcs compile; full coordinator build must compile `snapshot.cpp` aggregate ctor,
  `engine.cpp` `PrefixScope` const/nonconst reads (source-audited: const parked/purge/key
  owner, mutable decision view; `snapshot` `{id,digest}` overload added).
- `engine.cpp:2311` strict-vision-stage owner check uses mutable `prefix.scope`; after view
  close it sees 0 (vision-stage purge edge only; `purge_prefixes` seq path fixed via
  `persistent()`). Named next test: full build + D241 harness rerun (expect blockers 5/6
  cleared; 1/2/3/4/7 untouched) + strict revoke with live vision stage.
- Synthetic identity state is per slot/request; checkpoint is page-aligned (target capture)
  only, as production `reserve_prefix` is; no reconstruction from ring tail.
- Host SHA256 is deterministic 32B stand-in (digest equality only); no native SHA parity claim.

## Artifacts / checksums

`d266.patch` (sha `97f32031...`), `patched/runtime/src/{runtime_internal.hpp,prefix.cpp,
spec.cpp}`, `extract_sources.py`, `host_types.hpp`, `harness.cpp`, `verify.py`, `run.sh`,
`PLAN.md`, `out/{binding.json,inputs.sha256,patched.out,base.out,verify.json,checksums.txt}`.
See `out/checksums.txt` for regenerated hashes; no input modified; no commits.
