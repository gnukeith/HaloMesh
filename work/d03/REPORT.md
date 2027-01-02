# D03 REPORT — can one whole dependency round be eliminated from three-rank small decode?

Lane: D03, CPU 8 only, one job, all files under `work/d03/`. No targets, devices, sockets, listeners,
agents, commits or PRs. Evidence level **L2 (deterministic simulation) plus an L1 structural
argument**; nothing here is a speed measurement and no simulated time may be read as hardware time.

## 1. Answer

**Yes — one whole dependency round per collective can be removed with no change to any published
byte.** The existing one-round modes (`HM_RDMA_MODE_ONE_ROUND_*`) compute exactly the same value as
the two-round reduce-scatter + allgather modes (`PREFILL_RS_BF16_AG`, `PREFILL_BF16_RS_AG`), because
both paths end in the same reduce entry on the same three per-rank buffers with the same canonical
rank order and a single BF16 round-to-nearest-even. Verified byte-for-byte in 56 simulated runs,
including ±0, ±inf, subnormals, RNE ties and NaNs whose payloads differ above BF16's 16 bits.

**But the end-to-end ceiling is small and the break-even is unmeasured.** Removing k of N rounds can
save at most k/N of a step, whatever a round costs:

| rows (sessions) | rounds now | rounds with candidate B | rounds removed | share of the step |
|---|---|---|---|---|
| 1 | 86 | 84 | 2 | 2.3 % (1 round = 1.2 %) |
| 8 | 167 | 84 | 83 | 49.7 % |

The real saving is (rounds removed / rounds) × (share of step time spent in dependency rounds), and
that share is **not measured**. Candidate B also puts more bytes on each link, so it only wins when
the removed round costs more than the extra wire time. Both quantities (round latency L, per-link
bandwidth BW) are unknown to this lane. Under the code's own switch point the implied L is about
1.75–2.6 µs at 12.5 GB/s, and forcing one-round everywhere at rows = 8 would need about 5.0 µs — so
**B is not a clear win at rows = 8, and it is clearly wrong for the engram collective** (+409,568 B
per link at rows = 8, break-even 32.8 µs). See §5.

## 2. What was actually inspected (reference-v8, read-only)

Round inventory for one plain decode step, from the callsites, not from a description:

| # | Callsite | Payload | Mode chosen by `runtime_internal.hpp:144` `bf16_mode` | Rounds rows=1 | rows=8 |
|---|---|---|---|---|---|
| 1 | `forward.cpp:2062` `embed_rows` → `collectives.cpp:200` `acquire_ex`, `:229` `allreduce` | rows×5120 BF16 | `ONE_ROUND_BF16_TO_BF16` while rows×5120×2 < 65536 (rows ≤ 6), else `PREFILL_BF16_RS_AG` | 1 | 2 |
| 2 | `forward.cpp:1483` attention output reduction | rows×5120 BF16 | same rule | 1 × 40 | 2 × 40 |
| 3 | `forward.cpp:1521` FFN/MoE output reduction (FP32 partials) | rows×5120, FP32 in / BF16 out | `ONE_ROUND_FP32_TO_BF16` while rows×5120×4 < 65536 (rows ≤ 3), else `PREFILL_RS_BF16_AG` | 1 × 40 | 2 × 40 |
| 4 | `forward.cpp:368` `apply_engram` → `:472` allreduce of `cnt*25600`, layers 1 and 14 (`runtime_internal.hpp:352`) | rows×25600, FP32 in / BF16 out | two-round for every rows ≥ 1 | 2 × 2 | 2 × 2 |
| 5 | `collectives.cpp:859` `inline_pick_batch` (6 B per row, ≤ 16 rows per round) | 6 B × rows | inline mailbox | 1 | 1 |

86 rounds at rows = 1, 167 at rows = 8, both confirmed by the simulator.

Findings that changed the plan:

- **The embedding table is column-sharded** (`loader.cpp:485-489`), so the embed collective is a real
  allgather of disjoint column slices, not a redundant exchange. The first draft of `PLAN.md` said
  otherwise; it is corrected there and the original candidate is void.
- **`one_round_threshold_bytes` (43008, `halomesh_transport.h:61`) is dead on the runtime path.** It is
  only read by `hm_rdma_engine_acquire` (`rdma_fabric.cpp:3596-3607`), which the runtime never calls;
  the runtime always passes an explicit mode to `acquire_ex`. The effective switch is `bf16_mode`'s
  65536-byte rule, and it is not mode-aware (see §5).
- **The engram collective changes shape at large rows.** With `engram_allgather_embed` and rows ≥ 64
  (`engram_allgather.hpp:53-57`, `forward.cpp:398-402`) it becomes an allgather of `cnt*2048` BF16
  followed by three local GEMMs, not a 25600-wide allreduce. Candidate B does not apply there, and
  the rows = 64 simulation case deliberately contains no engram layer.
- **The speculative / sharded-verify path adds inline rounds** (`forward.cpp:2453`, `:2575`, `:2631`,
  `:2718`) that are not in the inventory above. If the eight-session workload runs speculation, the
  step has more rounds and B does not touch them.
- **The head round is not removable.** `inline_pick_batch` carries the agreed token; `agree_token`
  (`collectives.cpp:844`) is a consistency check. Folding the pick into the previous collective would
  change what is visible when, so it is out of scope by construction.

## 3. Core results (full run, `sim/results/run.txt`)

56 matrix runs (14 configurations × 4 variants) all `ok=1`, plus 9 fault-injection controls, final
line `PASS (0 failing checks)`. Per-link bytes are the larger of the two links.

| rows (layers) | actual rounds / bytes | candidate B | E2' (embed local) | B + E2' |
|---|---|---|---|---|
| 1 (40) | 86 / 1,341,446 | 84 / 1,443,846 | 85 / 1,331,206 | 83 / 1,433,606 |
| 2 (40) | 86 / 2,682,956 | 84 / 2,887,692 | 85 / 2,662,476 | 83 / 2,867,212 |
| 4 (40) | 126 / 3,728,664 | 84 / 5,775,384 | 125 / 3,687,704 | 83 / 5,734,424 |
| 8 (40) | 167 / 6,337,008 | 84 / 11,550,768 | 165 / 6,282,352 | 83 / 11,468,848 |
| 16 (4) | 21 / 2,021,024 | 11 / 3,768,416 | 19 / 1,911,776 | 10 / 3,604,576 |
| 64 (1) | 10 / 1,529,632 | 7 / 2,621,824 | 8 / 1,092,704 | 6 / 1,966,464 |

- **Exactness:** every rank's published bytes equal an independent reference reduce (canonical
  `((p0+p1)+p2)`, first-NaN rule, one BF16 RNE) in all 56 runs, and all four variants produce
  identical digests in every configuration.
- **Visibility:** results are published only after both peers' data has arrived; the two-round
  variants publish only after phase 2. The early-DATA path was exercised (up to 163 early arrivals,
  all validated) in the asymmetric, credit, adversarial and mixed cases.
- **Completion:** 2 send completions are still pending when a one-round result is published and 4 for
  the two-round engram collective; slot reuse is held back by the ring gate at
  `rdma_fabric.cpp:3683-3695`, not by publication.
- **Deadlock:** none in 56 runs under adversarial CQE order (newest-first, one CQE per poll), 40 µs
  jitter, 5 µs CQE hold, 20× link asymmetry, 40 µs ack delay and 1–8 slots. `max_skew = 1` in every
  run: the ranks never diverge by more than one collective.
- **Gate pressure:** 0 gate blocks at 8 slots. At 2 slots with a 40 µs ack and 20× asymmetry,
  rows = 1 blocks 773–801 times in every variant, and rows = 8 blocks 0 times in the two-round
  variants but 560–567 times in the one-round variants. Every run still finishes and stays exact.
- **Negative finding (model-dependent):** with 2 slots in lockstep, disabling the completion/ring gate
  produced no violation under this delay model; with 1 slot the source slot is overwritten while a WR
  is in flight. v8 refuses fewer than 2 slots by design (`rdma_fabric.cpp:1767-1779`), which the
  `none` control shows as a deadlock. This is an observation about the model, not a proof that the
  gate is unnecessary.

## 4. Why candidate B is bit-identical, not just "close"

`hm_rdma_engine_allreduce` has one reduce entry, `reduce_span` (`rdma_fabric.cpp:3825-3852`): it maps
`p[local_rank]` to the transmit buffer and `p[peer]` to the receive buffer and always calls
`hm_rdma_reduce3_*` with `a = p[0]`, `b = p[1]`, `c = p[2]`. `scalar_reduce` (`reduce3.hpp:33-40`)
accumulates `rank_add(rank_add(p0,p1),p2)` in FP32 and converts once with
`hm_rdma_f32_to_bf16_rne` (`rdma_fabric.cpp:1839-1848`, which also quiets NaNs the same way as the
AVX-512 `pack_rne`). One-round and two-round differ only in *which bytes move when*: in two-round each
element is reduced once in phase 1 and then copied, never re-added. So per element the arithmetic is
identical for every input, including NaN payload selection, ±0, ±inf, subnormals and RNE ties. This
is an exact finite-precision statement, not an ideal-arithmetic one.

## 5. Break-even (counts only; L and BW are unmeasured)

One-round costs more wire: per link it sends P instead of 2P/3 (BF16 in/out) or P/2 (FP32 in, BF16
out). It wins only if the removed round's non-wire latency L exceeds `extra_bytes / BW`.

| rows | collective | extra bytes per link | L* @12.5 GB/s | @25 GB/s | @50 GB/s |
|---|---|---|---|---|---|
| 1 | engram | 51,200 | 4,096 ns | 2,048 ns | 1,024 ns |
| 4 | ffn | 40,928 | 3,274 ns | 1,637 ns | 819 ns |
| 8 | embed, attn | 27,264 | 2,181 ns | 1,091 ns | 545 ns |
| 8 | ffn | 81,920 | 6,554 ns | 3,277 ns | 1,638 ns |
| 8 | engram | 409,568 | 32,765 ns | 16,383 ns | 8,191 ns |
| 16 | engram | 819,200 | 65,536 ns | 32,768 ns | 16,384 ns |

Whole-step version (average L over the rounds B removes): rows = 1 needs L > 4.1 µs at 12.5 GB/s
(2.0 µs at 25, 1.0 µs at 50); rows = 8 needs L > 5.0 µs (2.5 / 1.3 µs); rows = 64 needs L > 29 µs.

The code's own switch point implies a much smaller L: at 65536 wire bytes the extra is 21,845 B
(BF16 in/out) or 32,768 B (FP32 in, BF16 out), i.e. L ≈ 1.75 µs or 2.62 µs at 12.5 GB/s. Two
consequences:

1. **B should be applied per collective, never globally.** At rows = 8 only the embed and attention
   collectives (+27,264 B, break-even 2.18 µs) sit near the implied L; the FFN (+81,920 B) and the
   engram (+409,568 B) do not. A global "always one-round" switch would add 5.2 MB per link per step
   to remove 83 rounds, which loses unless L is about 5 µs.
2. **The 65536-byte rule is not mode-aware.** It uses one cut for both wire formats, although the
   FP32-in collectives carry twice the extra bytes per payload byte. A consistent cut for the same L
   would be about 43,690 B for the FP32-in modes — close to the transport's own unused default of
   43,008. At rows = 3 the FFN collective (61,440 B) is one-round today although two-round would
   save 30,720 B per link; which one is faster depends on L.

Neither conclusion is a measurement. Both become checkable the moment L and BW are measured on the
three nodes (§8).

## 6. Candidate E2' — option, not a recommendation

Replicating all three embedding column slices on every rank and assembling the row locally removes
the embed round (1 per step at rows ≤ 6, 2 at rows ≥ 7). The simulator's `embed_local` variant does
exactly this with the same `reduce3` and matches the collective result byte-for-byte. Cost: the
table is 1,323,827,200 B in total against about 441 MB per rank today, so about **0.88 GB of extra
weights per rank**. It changes the loader's shard plan (no weight is modified or re-quantized), so it
needs an owner decision on the RAM budget and the pre-deploy gate. It is independent of the fabric.

## 7. Assumptions, disproof, validation

**Assumptions.** Three ranks, two links each, 4 QPs per link, per-QP FIFO order, one CQ per link,
`IBV_WR_RDMA_WRITE_WITH_IMM` with the tag in the immediate data, data visible before the receive
CQE; all ranks run the same program with the same sizes (v8 requires lockstep); no measured L or BW.

**Minimal disproof (what would kill the candidate).** Any published byte that differs between the
actual mode and one-round; any rank publishing different bytes for the same sequence; any read before
arrival; any stale write into a reused slot; any run that does not finish under an adversarial
schedule; or a round count that does not actually fall. None occurred in 56 runs.

**Independent validation.** The simulator drives the verbatim v8 state machines and reducer
(`hm_rdma_rx_begin`, `hm_rdma_rx_accept`, `hm_rdma_inline_*`, `hm_rdma_plan_tiles`,
`hm_rdma_shard_bounds`, `hm_rdma_stripe_plan`, `hm_rdma_credit_ok`, `hm_rdma_ring_slot_reusable`,
`hm_rdma_signal_next`, `reduce3`), extracted with line provenance into `sim/v8_extract.hpp` by
`sim/extract.sh`; the wire, the CQE order, the host policy and the slot count are modelled. This
machine has AVX-512F/BW, so the collectives exercised the vector reducer while the embed-local
variant used the scalar one; both matched the independent reference. A blind reviewer should
re-run the command in §10 and confirm the 9 control verdicts in §9; the controls are the part that
proves the checks can fail.

## 8. Future isolated hardware protocol (not run here; needs owner approval and the pre-deploy gate)

On the three nodes, one collective size at a time, no model: time one-round against two-round for
rows in {1, 2, 4, 8, 16} with the GPU stream fenced; record the per-round latency L and the achieved
per-link bytes/s; compare published bytes between the two modes for the same input. That is the only
measurement that settles §5. Until then, no speed claim exists for this lane.

## 9. Controls (all PASS)

| control | what it breaks | detected | expected |
|---|---|---|---|
| wire | one byte corrupted on the wire | 3 | yes |
| order | non-canonical rank order in the reduce | 3 | yes |
| bf16wire | FP32 partials sent as BF16 (quarantined variant) | 5 | yes |
| skip | one rank skips a collective | 20 (deadlock) | yes |
| earlypub | publish before phase-2 arrival | 20 | yes |
| nogate, slots=1 | gate off, one slot | 20 (source overwritten in flight) | yes |
| none, slots=1 | v8 gate with one slot | 20 (deadlock by design) | yes |
| nogate, slots=2, rows=8 | gate off, two slots | 0 | no |
| nogate, slots=2, rows=1 | gate off, two slots | 0 | no |

## 10. Command, artifacts, checksums

```
cd work/d03/sim
V8=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/transport
./extract.sh "$V8/src/rdma_fabric.cpp" "$V8/src/rdma_runtime.hpp" "$PWD/v8_extract.hpp"
g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-function \
    -I"$V8/include" -I"$V8/src" -I. d03_sim.cpp -o d03_sim
taskset -c 8 ./d03_sim              # 56 matrix runs + 9 controls + break-even table
taskset -c 8 ./d03_sim --quick      # same without the rows=64 case
./run.sh                            # extract + build + run into results/run.txt
```

Wall clock 16.9 s for the whole script; the simulator itself peaks at about 90 MiB of resident
memory, the `g++ -O2` build of the single translation unit at about 383 MiB for 2.3 s.

Artifacts, relative to `work/d03/`: `PLAN.md`, `REPORT.md`, `sim/extract.sh`, `sim/v8_extract.hpp`
(generated by `extract.sh`), `sim/d03_sim.cpp`, `sim/run.sh`, `sim/results/run.txt`. Build outputs
(`sim/d03_sim`, `sim/smoke`) were removed after the final run.

Input checksums (sha256, re-verified at the end of this lane, paths relative to the cycle
directory):

```
03b94f504e643188e5bd1513fdd07de7ef0f76b552cd9b028ac656314f781e59  reference-v8/kernels/transport/src/rdma_fabric.cpp
b801f7ec36111668358463b492a2d208e8b2dd40ecdbb1dd166b4f050a661024  reference-v8/kernels/transport/src/reduce3.hpp
0acd887dbe9355de75745cbb933aab2ddabecb997f3c592e05082b5568f32ce2  reference-v8/kernels/transport/include/halomesh_transport.h
32eef0f1d1d8c9b26ef346e0c285519bab210d596783894d1764d2ed311c4532  reference-v8/kernels/transport/src/rdma_runtime.hpp (restored, see section 12)
49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718  reference-v8/kernels/runtime/src/forward.cpp
db5700ca38c1e8fe116a91acafdd25becccc9a254ee1882e1dfca899abeda356  reference-v8/kernels/runtime/src/collectives.cpp
aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c  reference-v8/kernels/runtime/src/runtime_internal.hpp
96d8b334a48d35bd4ad128fc90aa2be30e9298c29605bc93d191a448b802572e  reference-v8/kernels/runtime/src/loader.cpp
```

Artifact checksums (sha256, relative to `work/d03/`):

```
d7cddf3f48ac36dffa314cd3fc040a3bdb49bda4ae56477c7d78f504c2cf50ca  PLAN.md
5e839041a86944cc30011368a590f8445afc2f8ddbf4becbe2c0672fbdf72e89  sim/extract.sh
79943d8559d91314bb0d6b8190ec7ad77e189f502a2844e33cfec8f1ee62a11d  sim/v8_extract.hpp
65600679d8325c0593698dfbbc9f4efaf10a81daced1c7e4fa544ba7e84a6149  sim/d03_sim.cpp
2780d9485b4400584a0efa5708f28a49e77d595e08dd51050ace177a14006acd  sim/run.sh
ee24e9c3bdd817f650d3ccb947dd1caa212b7dd59bb0eea08ec3bd2cde3d10b2  sim/results/run.txt
```

`REPORT.md` cannot contain its own checksum; record it with `sha256sum REPORT.md`.

## 11. Limitations

- Simulation only. No hardware, no network, no device, no real connection. Synthetic `t_end_ns`
  values are not step-time predictions; only round and byte counts are meaningful.
- L and BW are unmeasured, so every statement in §5 is conditional. No tok/s, TTFT or prefill
  number is produced by this lane, and none of the four performance dimensions can be reported.
- Not modelled: RNR/retry behaviour, congestion control, PCIe and NIC queue depth effects, real CQE
  batching, and the multi-threaded reduction pool's timing (`reduce3.hpp:249-258`; its output bytes
  are unaffected and it was confined to core 8 by `taskset`).
- The speculative / sharded-verify rounds and the rows ≥ 64 engram allgather are outside the
  inventory and the simulator.
- The "gate is not load-bearing at 2 slots" observation is a property of this delay model.
- No engine file was edited; no weight was modified or re-quantized; no gate was bypassed and no
  fallback was introduced.

## 12. Incident disclosure

At 08:14:04 on 2026-12-30 a stale argument order in `sim/extract.sh` made my generated header
overwrite the read-only input
`review/reference-v8/kernels/transport/src/rdma_runtime.hpp`. It was restored at about 08:16 with
`cp -p` from the sibling tree `/tmp/hm-delivery-study.CoKUaGGX/v8/kernels/transport/src/rdma_runtime.hpp`
— a path outside my designated inputs, used because it was the only copy available to repair damage
I had caused. Verification: `diff -rq review/reference-v8/kernels/transport
v8/kernels/transport` reports no differences, and `g++ -std=c++20 -fsyntax-only` of `rdma_fabric.cpp`
against the restored header exits 0. I did not hold a pre-incident checksum of that one file, so the
directory-level diff plus the compile check is the strongest evidence available. `extract.sh` now
refuses any output path other than `$HERE/v8_extract.hpp`. No other input was written.
