# PLAN.md — D326: bound cold and warm accounting with the actual reference metrics

Assignment D326, critical D engineering, owner `work/d326` only, lock 9 / core 9.
[Local workflow details omitted.]
network, service, socket, real payload/traffic, hardware or upstream execution.
Evidence: **L1 source reading of H/src + V/runtime/src, L2 exact synthetic state
model + executable witness**, cross-checked by Q/solo-observer `reduce.py` parser.

## 0. Input verification at outset

`Q = cycle/compare-v1`. Checked accessible before work; nothing missing:
`Q/solo-observer/{client,issuer,meter,reduce,test_client,test_meter}.py`,
`Q/d267/{PLAN,REPORT}.md`, `Q/md6/{PLAN,REPORT}.md`, `Q/d310/{PLAN,REPORT}.md`,
`Q/{brief,wave-b,wave-c,events}.md`, `Q/dispatch/d326.md`,
`H = review/reference-v8/control-plane/src/{metrics,http,ffi,scheduler,session,keys,wire,prefix}.rs`,
`V = review/reference-v8/kernels/runtime/src/{prefix,schedule,forward,engine,snapshot,snapshot.hpp,runtime_internal}.hpp`.
Manifests verified: `solo-observer`, `d267`, `md6`, `d310` all exit 0.
No pinned input edited; hashes in `inputs.sha256`.

## 1. Decision

Using only the actual reference `/metrics` render (`H/src/metrics.rs`) and response
usage/headers/timing, can an operator classify (a) **physical prefix reuse**,
(b) **prefill executed**, (c) **queue/admission** and (d) **delivery/completion**
for a text-only one-stream 131072-token request issued after a short unrelated
session on a fresh key, on the same key vs another key, and cold vs warm?
Output: exact counter predicates, an executable positive/negative witness, the
minimal independent operator tuple, and red tests for false claims.

## 2. Hypothesis vs rival

- **H1:** The exact live-mode cold/warm pair is:
  cold `cached_tokens=0`, `executed=131072`, warm `cached_tokens=130944`,
  `executed=128` (engine `prefix_target(N)=((N-1)//128)*128`, matched page multiple
  strictly `<N`); `halomesh_prefix_cache_hits_total` delta equals
  `cached_tokens`; `input_tokens_total` delta stays 131072 both times; live
  `x-halomesh-cached-tokens` is always 0 (ambiguous). Same key after an unrelated
  session gives `first_diff_page_last=0`; another user key gives `-1`; both are
  cold with `hit_ratio_milli_avg=0`. Warm gives `first_diff_last=-1`,
  `hit_ratio=1000`, and a same-user second key also hits (scope = user_id, not key id).
  No metric separates queue from prefill; `lookups_total - requests_total` only
  proves admitted-not-finalized. Delivery needs client terminal frame + metrics finalize.
- **Rival H2 (red):** any of: header cached 0 => cold; hit_ratio 1000 / first_diff -1
  => physical reuse; hit_ratio 0 => cold; input_total => prefill work;
  lookups==requests always; requests_total++ => client delivered; ttft => prefill
  or queue; decode_tps includes prefill; min=avg=max=0 decode => zero rate; per_user
  identifies key; one scrape is a coherent instant; divergence sees whole 131072 prompt.
  Each claimed shortcut is preserved as an executable red test.

## 3. Falsifier (minimal disproof)

H1 is disproved if any witness check fails: exact cold/warm 131072 numbers,
cross-key/per-user split, `26`-page? boundary, shared boilerplate match, or if any
red claim passes, or if any source anchor/hash differs from `inputs.sha256`.

## 4. Exact seams to model

- H `metrics.rs`: `RangeAccum` (min/max/u128 sum/samples floor avg), record order
  (requests -> ranges -> 4 atomics -> per_user -> per_model), `snapshot()` load
  order (ranges -> per_user -> per_model -> prefix_count -> atomics -> sum/count),
  Prometheus render (no samples/HELP/TYPE; milli 3 digits; per_model 64+`__other__`).
- H `http.rs`: `record_prefix_lookup` before backend availability; live cached =
  `result.cache_hit_tokens.min(prompt)`; software = `matched.max(result).min(prompt)`;
  `output=max(1)`; `ttft=max(1ms)` from server start; tps from elapsed at finalize;
  `decode` from first/last token emit; header 0 if live; divergence headers;
  metrics.record after finish/usage/DONE queued; stream usage only with
  `stream_options.include_usage`.
- H `ffi.rs`: live attach condition `len>=129`, granularity 128, matched<=len-1;
  `cache_hit_tokens=prefix_tokens`; live mode = prefix enabled && attach symbol.
- H `prefix.rs`: `PAGE_TOKENS=128`, divergence cap 256 pages / 64 scopes LRU,
  first_diff/ratio rules, purge returns -1/0/0 and clears scope, matched=page count*128.
- H `keys.rs`: key id vs user_id; requested live user_id shares scope; revoke/delete
  purges whole user regardless of remaining active key.
- V `prefix.cpp/forward.cpp/engine.cpp/snapshot.cpp`: `prefix_target`,
  find_prefix `n*128<count`, LRU 128 slots with pinned skip, COW page refcounts +
  share/restore tail copy, spec rollback `SpecPages`, purge live seq prefix reset,
  snapshot preload (64 files/512MiB) / generation retire / purge drain.

## 5. Artifact and controls

`work/d326/d326_witness.py` (stdlib only):
1. verify input hashes + source snippets (line anchors);
2. exact Metrics + Prometheus parser/renderer + solo-observer `reduce.py` parser cross-check;
3. exact divergence tracker + live engine checkpoint/slot/snapshot/COW model + software mode;
4. scenarios: fresh key target; short unrelated then same key; another user key;
   same-user second key; warm repeat; 129/128/1024/1025/131072 boundaries; shared
   boilerplate + system_tools boundary; page-cap alias (change page300); purge/revoke;
   128-slot LRU replacement/pinned; snapshot preload/retire/purge; COW + spec rollback;
   u64 wrap; queue mid-flight scrape; torn snapshot read schedules; red-claim table;
5. predicates + minimal operator field tuple; emit `out/cases.json`, `out/summary.txt`,
   `out/time.txt`; exit nonzero on any failure.

Run under lock 9/core 9, `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`,
`TMPDIR=work/d326/out`: `bash work/d326/run.sh`. Expected <2 s, <100 MiB RSS.

## 6. Deliverables / next

`PLAN.md`, `d326_witness.py`, `run.sh`, `inputs.sha256`, `checksums.txt`, `out/*`,
`REPORT.md`. Named next consumer/test: coordinator D imports `classify_pair` /
predicates into reference capture reducer; add per-request `restored_tokens`,
`executed_prefill_tokens`, `queue_wait_ms`, `prefill_ms`, and range `_sum/_count`
to H usage/metrics, then re-run witness to confirm exact bounds tighten without
changing cold/warm numbers.
