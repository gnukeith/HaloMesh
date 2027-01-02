# F14 plan — durable split framing for spec telemetry

Written after the baseline measurement and the first edit (the measurement came
first; this file records the plan that measurement produced). All work is
offline, CPU only, one job on the assigned core, inside `work/f14`.

## 1. Defect, as measured

Rebuilt F13 exactly (F12 patch then F13 patch, `patch -p1 --fuzz=0`, against a
private copy of the supplied `telemetry-kernels`). Rebuilt header
`sha256 9811986442ee…`. Every designated suite passes; `long_mixed` exits 1:

```
steps=2048 S=1..16 K=8 committed=87030  split=1 summary_bytes=4150 too_long=1
steps=8192 S=1..16 K=8 committed=348153 split=1 summary_bytes=4210 too_long=1
```

Cause: `write_aggregate_summary` renders the full-name form, checks the 4096
bound, and on failure re-renders with compact delivery aliases — and then emits
whatever that second render produced, with no second bound check.

## 2. Whole path, frame by frame (measured, probe)

A split aggregate is: summary, N detail frames, terminator. Sizes at the
reported scenario (probe, `detail_chunks` rendered as 0):

| steps | base full | base compact | buckets inline | summary full | compact | deferred |
|---|---|---|---|---|---|---|
| 512  | 1968 | 1865 | 2145 | 4153 | 4050 | 1918 |
| 2048 | 2015 | 1912 | 2196 | 4251 | 4148 | 1965 |
| 8192 | 2030 | 1927 | 2241 | 4311 | 4208 | 1980 |

Every field has a fixed count, so each frame has a computable ceiling: uint64
counters print at most 20 digits, `ns_to_ms` at most 21 characters,
`rate_per_ms` at most 33, the survival and row-proxy ratios at most 27.

## 3. The ceiling that matters

The bound is a protocol constant (4096 bytes per atomic seqpacket message; the
D90 socket tests use a 4096-byte send buffer). The only split piece that can
reach it is the summary, because it is the only one that carries five whole
bucket groups on top of the run-wide base. Measured worst cases for the other
pieces, with every counter saturated: detail 1131 bytes, terminator 1620.

## 4. Options, ranked by measured reach

| correction | fits up to | note |
|---|---|---|
| compact delivery only (F13 today) | 1 digit | the reported defect |
| + smallest exact bucket encoding in the summary (arrays, no field names) | 7 digits | changes the bucket value shape for old readers |
| + bucket groups moved into ordered, accounted detail (chosen) | 16 digits | one new `kind` value |

The third option is chosen because it is the only one that carries long
counters, it keeps every value in the stream, and it reuses the detail
accounting that already exists for `by_S`, slots and generations.

## 5. Design

Three summary forms, each bound-checked, in order: full names; compact delivery
aliases; compact aliases with the bucket groups deferred to detail frames (the
summary then reports `"buckets":{}` and `detail_chunks` already counts the five
frames). If the third form still does not fit, nothing is emitted: the summary
is dropped as an unbuilt frame, `split.summary_missing` is incremented, the
terminator reports `summary_written:false`, and the drain returns false. The
same gate is applied to every detail frame and to the terminator.

## 6. Assumptions and the counterargument

- Assumption: a reader that already has to read detail frames for `by_S`, slots
  and generations can read one more kind. Counterargument: the D90 validator
  whitelists exactly three kinds, so the fallback frames fail it. This is a real
  cost and is reported, not hidden.
- Assumption: counters above 10^16 are unreachable, so the explicit-failure
  branch is a backstop. Verified by sweep, not assumed.

## 7. Verification gate

Rebuilt F13 and F14 trees; every designated suite on both; a new regression that
checks framing, exactness, accounting and explicit failure; seven negative
mutants; byte-identity of ordinary frames against F13; a per-scale probe.