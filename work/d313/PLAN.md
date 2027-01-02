# D313 PLAN — leased W2 responses -> full-width 5632 norm/linear producer -> D304 first projection

Owner `work/d313` only; lock/core 5
(`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/5 taskset -c 5 COMMAND`), one job,
`ulimit -c 0 -f 16384 -v 665600`, `TMPDIR=work/d313/.run`, `PYTHONDONTWRITEBYTECODE=1`.
Strict `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.
Dev CPU only; no HIP/Cargo/network/service/hardware/real payload/upstream execution/delegation/commit.
Evidence L1 math/ordering + L3 host only. **No native parity, checkpoint, or speed claim.**

## Decision / hypothesis

Decision: connect the actual D295 pipeline (D273 lease -> e224 host replay -> D295 tags/wire ->
route inverse -> ME14 1536 norm/up/shared/write -> D262 5632 read norm) to D304's first-head
projection (`head0 x`, 704 BF16 rows, conv channel 0), with top-k=10 synthetic routing at
native width 5632 and 224 groups, and carry epoch, ownership, and live lease pins through the
last consumer.

Hypothesis: with full provenance carried past the 5632 read, every named defect (route swap,
lease invalidation between consumers, wrong width stride, same-stamp wrong payload) is refused
before any D304 output is published; only a bound producer packet reaches D304 scalar/tiled
projection; native/fused undefined paths refuse with exit 2.

Rival explanation: D295's earlier gap (y-row content not tagged while RowStamp/D5Stamp remain
valid) or an unbound 5632 read lets a same-stamp wrong payload reach projection; if so the
hypothesis is falsified. Another rival: top-k=10 routing/lease memory or ordering changes D295
behavior; compare persistent leases against the full-copy control (same order/counts/outputs).

## Inputs verified at outset

All named inputs were accessible and the supplied manifests passed for:
d295, d304, d281, me17, d245, d246, d262, d273, e224. M, P/params.json, and
cycle/neurons/official-{model,wide_residual}.txt exist. No missing referenced input.
Inputs are read-only. Compilation needs pinned transitive build-only headers (D273/D262
dependencies); they are hashed in `buildonly.sha256`, disclosed, and are never used as new
evidence. `inputs.sha256` pins the assigned artifacts used here.

## Current path / cost

- D295: 8 active whole experts, top-k=2, T=1/2/8; produces per-slot 1536 F32 y, rank partials
  `[3][T][1536]`, latent F32, 1536 normed, 5632 routed/shared/streams/read; releases consumer
  pins after D262 read, before any D304 projection. Known guard gap: y-row swap with valid tags
  changes output.
- D304: self-contained conditional proxy for generated head0 weights (704 rows: q 128 + k
  3x128 + v 3x64) and conv channel 0; serial vs tiled FP32/BF16 controls; native/fused modes
  refuse (exit 2). No producer provenance.

New work removes that gap: extend the local D313 driver (copying pinned D295/D304 logic into
`work/d313` only) to top-k=10, add payload digests bound to tags/wire/5632 read, add a guarded
5632 producer descriptor (width/stride/T/dtype/linear alias/epoch/ownership), validate lease
pins before and after the last consumer, and only then run D304 serial and tiled projections.
Pins are released only after the last consumer succeeds or after a refusal cleanup.

## Falsifier / exact checks

The falsifying test is one executable (`work/d313/d313`) with generated synthetic data only:
1. T=1 and T=2, top-k=10, 224 groups, whole experts 171/171/170 on three ranks, e224 host
   replay (masked == dense4 == D5 == D243 oracle), D295 tags/wire/leases, route inverse,
   1536 norm/up/shared/write, 5632 read norm; persistent-lease and full-copy outputs/counts/
   state compared bitwise.
2. Producer descriptor must prove `[T][5632] BF16`, row stride 5632, `linear_input` equal to
   `normed` (official eager `(x,x)` alias) and payload digest match; then and only then run
   D304 scalar (tile=0) and tiled (tiles 16..512) `head0 x` and conv0 for token 0/1; report
   FP32 vs BF16 diffs, first differing row/word, FNV, conv pre-narrow/SiLU/BF16 values.
3. Must-refuse controls (all must publish zero D304 output): swapped route/tag, swapped y rows
   with unchanged stamps, lease invalidated between D295 tail and D304 consumer, wrong width
   stride (activation and weight), same-stamp wrong payload in y, wire partials, and 5632 read,
   plus epoch/ownership mismatch.
4. Executable native/fused refusal exits 2 at the first unavailable field:
   `gdp_projection_body_absent` (and fused `gdp_fused_mxfp8_linear_input_consumer_absent`);
   source labels: `official-model.txt:80,524-528`; `official-wide_residual.txt:514-528` for
   eager `linear_input == normed`; D262 producer proxy stop at `tl.sum` reduction order /
   unsupplied eager RMSNorm body.
5. Unchanged control: D304's own fixture scalar/tiled witnesses (`serial row0 fp 3fbf2de4`,
   `tiled512 3fbf2de0`, both BF16 `3fbf`, conv0 narrow `3d8d`) must reproduce from the linked
   unmodified D304 code.

Exactness: strict FP flags; no tolerance; all tokens/slots, counts, costs, active leases,
second-release rejection, and refusal outputs printed. Negative controls include unguarded
stride/y-swap witnesses to prove the checks are non-vacuous.

## Costs / limits

Bound generated fixtures and scratch (<64 MiB scratch; generated files removed at exit).
Report per-case bytes/ops (records, digest bytes, wire/latent/read/projection loads & mul/adds,
lease metadata vs copy bytes) and whole-run `time` wall_s/maxrss_kb. Peak RSS must stay under
650 MiB; one job on core 5 under the exclusive lock. No timing/speed/TTFT/decode claim.

## Integration / next

Coordinator E owns integration/review. Named next test: on target gfx1151 replay the same
T=1/2 top-k=10 producer-to-D304 chain with real M spans/leasable records and pin the first
unavailable native field (GDP projection body/reduction/cast or conv tap/SiLU) before any
native parity or full-model claim.
