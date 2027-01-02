# d240 REPORT — actual arm order and inter-pair journal accounting (core 9, D)

Base: `cycle/pinned/md5b/candidate` (md1 `7ad555b4…0e7d`). Delta touches
`scratch/md1/src/md1_controller.py` only: journal block (`journal_state` + three helpers) and
`run_comparison`. `analyse_arm`/`pair_result`/stream logic untouched (D238 orthogonal).

## Result

- Journal now emits records in **actual execution order** from `res["order"]`: even pair
  `lease_open0, arm_open/close baseline, interruption(arms), arm_open/close candidate,
  lease_close0`; odd pair candidate first then baseline. `arm` is the generated label
  (`original` in negative candidate slot, `candidate_arm` otherwise).
- Every arm record binds `pair, order, slot, arm, epoch, start_ns` (+ `status, end_ns` on close)
  to analysed event extents/status/cache_epoch. `interruption(scope=arms)` binds
  `ns` declared and `delta = second.start_ns - first.end_ns` (= `observed_interruption_ns`).
- Between pairs emits `interruption(scope=pairs,pair=p,next_pair=p+1,ns,delta)` with
  `delta = next_pair_min_start - prev_pair_max_end` (`pairs-1` records) before next lease.
- `journal_state` is a strict state machine: run_open→runs→run_close(run_id match), sequential
  lease epochs, pair parity AB/BA + first-slot order + arm label + epoch `2p+1/2p+2`,
  open/close identity equality, arm/pair delta equal observed extents, `ns>0 && delta>=ns`,
  required pair gap before pair>0, reject forged/missing/redundant/wrong-epoch/post-close/
  partial-start/attempt-interrupted. Minimal existing clean journal (run_open, lease 0 open/
  close, run_close) and back-to-back completed runs remain accepted.
- `journal_expected`/`journal_verify` bind full record list to `results`/`outcome`; `run_comparison`
  compares written bytes (prior runs + current expected) before returning decision.
- Pair cap: real int `1 <= pairs <= rules["plan"]["pairs"]` checked before mkdir/journal/build;
  `0/-1/11/1e6/True` return `void` with no journal and no `evaluate_pair` call.

## Executable checks (core 9 lock, taskset 9)

```
ulimit -c 0 -f 16384; export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
TMPDIR=$PWD/work/d240/artifacts
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/9 taskset -c 9 \
  python3 -B work/d240/test_d240.py work/d240/scratch/md1
```

| Check | Baseline (`7ad555b4`) | Patched (`d3691449`) |
|---|---|---|
| `test_d240.py` 7 tests | 2 pass / 5 fail (order, label, cap, gap, forged) | **7/7 pass** |
| `md1_selftest.py` original 41 | n/a | **41/41 pass** |
| `d188/test_d188.py` original 16 | n/a | **16/16 pass** |
| md4 gate fresh attempt + replay | n/a | improvement, replay identical, advances=False |
| compat: md4_rehearse journal states + sequential runs | n/a | 34-record closed journal, **ok** |

`test_d240` covers: T01 valid AB/BA negative binding/verify; T02 candidate label + closed;
T03 cap before build; T04 every-event prefix (16) + crash/restart at every append boundary
(17 cuts); T05 `interrupt_after` each pair; T06 forged label/order/epoch/delta/status/outcome,
missing arm/pair/run_close, redundant interruption/lease_close, lone/mismatch close,
partial start at 2 offsets, real zero-gap `interruption_ns=0` unclosed; T07 10-pair positive
with 9 gaps and AB/BA first-arm sequence.

Cost: patched `test_d240` ~9 s, md1 41 suite ~8.8 s, d188 16 ~10 s, md4 smoke ~9.4 s; baseline
test ~7 s. L2 fixture/controller only, no hardware/model claim.

## Artifacts / hashes

| File | SHA256 |
|---|---|
| `d240.patch` | `bb8b644f616133b22c72379ddb19af60ae2dcda932ceb2333b01cea071b0bf25` |
| `scratch/md1/src/md1_controller.py` | `d3691449e2f962bbcf0d491a88ac0dc9cf814d78bc5e5e8d5b94f21133f6b319` |
| `baseline/md1/src/md1_controller.py` (= md5b cand) | `7ad555b4a3f446e7ce8e9ee5812db0c888422f343f54621a018f149f10940e7d` |
| `test_d240.py` | `98feb71899f921aeb68d584bb9b1ebd2af488a1f8c545f0a09752052d1feaa7a` |
| `PLAN.md` | `27f399f9e80bf38c182f0f7688418ec7d32baeec56791ad38f6a47a09d66d1f0` |
| `artifacts/d240-patched.log` | `e18b96999dd90acfa29c30c291e5c5afe6b66f3c6fec6dca3a9980b866169c2f` |
| `artifacts/d240-baseline.log` | `8819990f4b0f4e837494c587493ad46b675fc2c4568dddb9b38099ccf2639b14` |
| `artifacts/selftest-patched.log` | `d0c0dbebb9be56fa66b1de6a17154b9975462378c9c8d16ecd1005ed8feb3d92` |
| `artifacts/d188-patched.log` | `ba1ff2cab7350e5c866f5495f1c320e2013c4b086cad543bed095fb84350adef` |
| `artifacts/compat.log` | `7d939f03b0e67752d4ecc06cc81b1abb3edb6e64d7e728c6fa523d0d6f00b9bb` |
| `artifacts/md4-smoke.log` | `5bb536c298efa4c625216cb04863dbc2e02d2a444d70af9d55bf1ff3c1870b62` |

Inputs verified `sha256sum -c --quiet`: md1, d188, md5, a146, pinned/md5b manifests all OK.
Patch roundtrip forward/reverse/forward matched candidate/base/candidate. Only
`src/md1_controller.py` differs from pinned md5b candidate in scratch/md1.

## Integration / next

Apply `patch -p1 --batch --fuzz=0 < d240.patch` inside pinned md5b `scratch/md1` (on top of
md5b). Journal schema consumed by md4_gate structurally (`strict_equal` regenerated journal);
smoke replay matches. Gaps: decision still returns invalid-pair `inconclusive` on zero/negative
gap (d188 contract) while its journal is intentionally not strictly closed; no outer process
terminal state (D239). Named next test for D239: independent observer binds exact
`journal.jsonl` bytes/terminal `run_close` per arm (`negative/`, `candidate/`) before advance.
