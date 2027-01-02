# F09 REPORT — Tool Armor CPU critical path (Decision model)

[Local workflow details omitted.]
no Cargo, no network, no listeners, no commits, no services, no children. Inputs read: `armor`
(cycle) and `../reference-wave8/control-plane` only.

## Verdict

1. The Decision model's CPU cost is **~2.5–2.8 GFLOP per prompt token row**, dominated by FFN and
   projection GEMM. My test measures that GEMM path at **498–576 GFLOP/s on one Zen 5 core**,
   i.e. ~2 VDPBF16PS per cycle at the effective clock: the path is already at the instruction-issue
   ceiling. There is **no exact-work elimination available inside the GEMM**.
2. The 12 ms target in `armor/AGENTS.md` is unreachable by construction. At the measured rate a
   12 ms budget buys 30–33 token rows on 12 cores, 78–86 rows on 32 cores, 157–173 rows on 64.
   The smallest possible prompt is ~62 rows and a realistic 1-call prompt is ~210 rows, so 12 ms
   needs roughly **24 cores for the smallest prompt and ~80 for a typical one**.
3. The largest category of exactly eliminable work I could justify is the **immutable
   question-block interior through layers 0–1 and the layer-2 qkvg projections**: 268.5 MFLOP/row
   of a 2539–2814 MFLOP/row budget, i.e. **9.5–10.6 % of per-row cost**. The mechanism for it
   already exists and is already exercised for the legacy guard template, but the production
   (consent/Choice) path builds its template with an **empty suffix** (armor.cpp:385-387), so the
   whole block region is recomputed on every call. Measured saving 2.7–8.9 % of a call.
4. Everything else I could find is small or negative. In particular the O(T²) attention key-set
   enumeration is a **negative finding**: measured at 13–1089 µs per attention layer, ≤0.2 % of a
   call even at 16 tool calls. Do not spend effort there.
5. The one decision that would change the ceiling by an order of magnitude is not mine to make: the
   Full-layer mask clause `q < state_len → allow every kv` (model.hpp:65-69) lets **state rows
   attend to question rows**, which is what blocks all reuse deeper than layer 2. See Dissent.

## 1. Reconstructed cost (code-read model, anchored by my own measurements)

Production path: `ffi.rs:5838 hm_armor_guard_tool_calls_ex` (preceded by
`ffi.rs:5900 hm_armor_guard_preflight`) → `consent.cpp:239 prepare_consent_prompt` (normalise,
JSON parse, classify, Fast-DENY rails, order read-before-mutate, render state + one immutable
Choice block per active call, tokenise) → fabric-idle wait → FairMutex → `model.cpp:627
forward_logits` → `consent.cpp:476 score_choice_row` → `hm_armor_decide_choice`.

Shapes are hard-asserted at model.cpp:269: H=2048, I=7680, 24 layers, NH=16, NKV=4, HD=128,
conv L=7. Per token row, per layer:

| Component | Params | MFLOP/row |
|---|---|---|
| FFN (w1+w2+w3), every layer | 47.19 M | 94.37 |
| conv layer: conv_in 3H×H + conv_out H×H | 16.78 M | 33.55 |
| attention layer: qkvg (H+2KV+NH=3088)×H + o_proj H×H | 10.51 M | 21.03 |
| conv layer total | 63.98 M | 127.9 |
| attention layer total | 57.70 M | 115.4 |

Layers 3–21 run over **all T rows** (model.cpp:974, 1056, 1091, 1095, 1096). Layers 0–1 run over
the live region only. Layers 22–23 are already pruned to the causal lag-7 receptive field of the
answer slots (model.cpp:1101-1238). Logits are taken only at answer slots and only at
`choice_option_ids` rows (model.cpp:1244-1261), so there is no full-vocabulary head.

Per-row budget = 22 full layers × 115.4–127.9 = **2539–2814 MFLOP/row** (the layer-type mix for
layers 3–21 is unknown to me: config.json is not an authorised input). Weight bytes streamed per
call ≈ 1.46 G params × 2 B ≈ **2.9 GB, independent of T** — but at T≈210 the call is compute
bound, not bandwidth bound (2.9 GB over ~80 ms ≈ 36 GB/s, far below what 12 cores can pull).

Measured anchor (my test, production shapes, synthetic weights, one Zen 5 core, taskset 5):
`2 conv layers + layer-2 qkvg` = 268.5 MFLOP/row at 465.9–539.5 µs/row = **498–576 GFLOP/s**.
That is 8.97 G dpbf16 instructions/s ≈ 2 per cycle at ~4.5 GHz, i.e. the kernel is at the issue
limit. Extrapolating the same rate over 12 cores:

| Prompt | T (est.) | Call cost, 12 cores | 12 ms budget needs |
|---|---|---|---|
| smallest possible | ~62 | 23–25 ms | ~24 cores |
| 1 call, short authority | ~210 | 77–85 ms | ~77–86 cores |
| 8 calls | ~980 | 360–399 ms | ~360–400 cores |
| 16 calls | ~1365 | 502–555 ms | ~500–560 cores |

T estimates use the block text lengths counted from consent.cpp:60-81 (190 chars read_only, 314
mutating) at ~4 chars/token plus ~8 template tokens per block. They are estimates, not counts.

## 2. Test results (my own runs, dev machine AMD Ryzen 7 9800X3D, taskset core 5, one job)

```
case 0: state=40 block=88  empirical boundary=12  expected>=12  legal=yes  boundary necessary=yes
  reuse path: live rows=52 cached rows=76  full-output h bitwise equal=yes  qkvg bitwise equal=yes
  naive cache (no 12-row margin): output equal=no (must be NO)
case 1: state=24 block=104  empirical boundary=12  expected>=12  legal=yes  boundary necessary=yes
  reuse path: live rows=36 cached rows=92  full-output h bitwise equal=yes  qkvg bitwise equal=yes
  naive cache (no 12-row margin): output equal=no (must be NO)
case 2: state=64 block=64  empirical boundary=12  expected>=12  legal=yes  boundary necessary=yes
  reuse path: live rows=76 cached rows=52  full-output h bitwise equal=yes  qkvg bitwise equal=yes
  naive cache (no 12-row margin): output equal=no (must be NO)
equiv: PASSED (0 failures)
```

```
  M rows    median ms       ns/row        GFLOP/s      MFLOP/row
      64       34.530     539531.0          497.7          268.5
     128       63.602     496890.1          540.4          268.5
     256      122.994     480445.0          558.9          268.5
     512      238.542     465903.1          576.3          268.5
```

```
 calls        T   window      Full us   Sliding us         nk max
     1      170      128         13.7         13.4            170
     8      681      128        212.4        189.4            681
    16     1365      128       1089.1        739.3           1365
```
(mask enumeration, per attention layer; a second run gave 808/777 µs at T=1365, so treat the
16-call row as 0.7–1.1 ms per layer.)

What the equivalence test establishes, at reduced shapes (H=256, I=960) with the **production**
`kernels.cpp` GEMM and packing and model.cpp's rmsnorm/conv/residual order:
- The empirical contamination boundary between two prompts that differ only in the state tokens is
  **exactly 12 rows = 2·history**, matching the `2 * history` term already in model.cpp:663.
- Recomputing rows < boundary and copying rows ≥ boundary from a previous call reproduces the
  **entire** `h_` and `qkvg` arrays of a full recompute bit for bit (memcmp over all T rows).
- Caching the whole block without the 12-row margin is **falsified**: output differs. The margin is
  necessary, not decorative.

## 3. Categories of exactly eliminable work

| # | Category | Size | Evidence |
|---|---|---|---|
| a | Immutable question-block interior through layers 0–1 + layer-2 qkvg. `consent_template` has an empty suffix (armor.cpp:385-387) while `guard_template` gets one (armor.cpp:380-383), so the production path never reuses the block region. | 9.5–10.6 % of per-row cost × block-row share; 2.7 % (1 call) to 8.9 % (16 calls) of a call | **Measured** slice cost + **proved** bitwise legality |
| b | Attention key-set enumeration, T² `attention_allows` calls per layer (model.cpp:838-841), identical for every layer of the same type | ≤0.2 % of a call | **Measured — negative finding** |
| c | Host-side duplication: preflight and guard each run the whole of `prepare_consent_prompt` (JSON parse, rails, render, tokenise). `encode_piece` (tokenizer.cpp:247-270) is an O(n²)-probe merge loop and `plain()` (tokenizer.cpp:215-231) rescans per special token until stable. | ~0.3–1.2 % for normal text; **unbounded tail** for a long unbroken piece (a base64 blob or long path in arguments) | Code-read only, **not measured** — I have no authorised tokenizer.json |
| d | Thread cost: ~193 parallel regions per forward pass (≈8 per layer: gemm, norm/rope, attention, o_proj, 4 in `run_post_op_and_ffn`) → ~386 barrier generations | ~1–2 % (analytic) | Code-read only, **not measured** (my test is single-threaded) |
| e | `k_pack_/v_pack_` rebuilt for rows whose `qkvg` came from the cache (model.cpp:1067-1090) | ~0.1 % | Code-read |

Nothing in this table is a decision cache and nothing drops context: every item either skips rows
whose value is a pure function of immutable text, or removes a recomputation of the same value.

## 4. Why deeper reuse is not justified

The mask (model.hpp:63-76) makes Full layers bidirectional over the state: `if (q < state_len ||
kv < state_len) return true;` means a **state row attends to every question row**. Therefore a
state row's layer-2 output depends on the question blocks, and every downstream layer's K/V for the
state rows depends on them too. Since answer slots attend to all state rows, all rows are needed at
every layer, so no row can be skipped below layer 2's projections. That is exactly what
model.hpp:78-79 and 87-88 already state, and it caps the reuse ceiling at ~10 % of per-row cost.
The request-prefix cache (16 slots, exact token-vector equality, layers 0–1 + layer-2 projections)
is justified as implemented and is already near that ceiling.

## 5. Dissent, dependencies and open questions (not mine to decide)

1. **The mask clause is the whole ballgame.** If the reference `attention.py Sees.rows` semantics
   do *not* let state rows attend to question rows, the state region becomes reusable through every
   layer and the ceiling moves from ~10 % to roughly the state share of T (often 50–90 %), which is
   the only route I can see to 12 ms. The code's own comment says "bidirectional over the state and
   within one question", which reads as state↔state plus question→(state+own question) and does
   **not** obviously include state→question. I cannot check the reference from my authorised
   inputs. This needs an owner decision plus a parity check against the reference implementation;
   changing the mask changes outputs, so it is not a bug fix.
2. **Thread cap mismatch.** `include/halomesh_armor.h:101` documents `0 -> min(hardware_threads/2,
   12)`, but `kernels.cpp:408-420 default_threads()` returns **all** allowed physical cores
   (clamped to 256). `armor/AGENTS.md` requires capping threads so Armor never starves the Rust
   Control Plane. The documented contract and the code disagree.
3. **Serialisation.** `FairMutex` serialises every forward pass, so N concurrent sessions queue N
   deep. At 77–85 ms per 1-call batch and 360–399 ms per 8-call batch, an 8-session burst spends
   0.6–3.2 s in Armor alone, which alone breaks the sub-500 ms tool-continuation goal, and with the
   default 80 ms budget the queued calls fail closed into SOFT_DENY.
4. **Deadline integrity.** In `hm_armor_guard_tool_calls_ex` the deadline is set at armor.cpp:709
   and the first check is at 759/769/786, but `prepare_consent_prompt` (all tokenisation) runs at
   718 — unbudgeted. With the quadratic merge loop this can overrun the whole budget before any
   check fires.
5. **Pruned-tail assumption.** The layer 22/23 pruning assumes layer 22 is Full and layer 23 is Conv
   (model.cpp:956-958). I could not verify the real layer-type array. If the last two layers differ,
   the pruning is either inactive or wrong; worth a config assertion at load.

## 6. Limitations

- No model weights, config.json, calibration.json or tokenizer.json were read (not authorised), so
  the layer-type mix for layers 3–21, the vocabulary size and the exact token counts are unknown.
- All measurements are single-core on a dev machine (Ryzen 7 9800X3D), not on a cluster node; the
  12/32/64-core figures are extrapolations from the measured per-core rate, not measurements.
  They assume the eliminated work scales with cores, which is reasonable because it is compute
  bound at T≥170.
- `cost` mode fills the packed N32_K2 buffers directly with the same generator instead of calling
  the production packer, to stay inside the scratch budget; `equiv` mode uses the production
  kernels. The packer is a pure permutation plus zero pad, so the memory traffic pattern is the
  same.
- Thread-barrier cost (category d) and host-side tokenisation cost (category c) are **not
  measured**.
- I did not run any Rust/Cargo build, did not touch the control plane, and made no engine edit.

## 7. Reproduction

```
cd work/f09
./build.sh equiv          # bitwise equivalence + boundary + falsification
./build.sh cost           # eliminated slice at production shapes, one core
./build.sh mask           # key-set enumeration cost per attention layer
```
Each mode runs under `taskset -c 5`, one job, no network, no listeners. Exit codes: 0 pass,
1 check failed, 2 runtime/setup error, 3 deadline exceeded. Raw output is in `out/`.

sha256:
```
748a335031d541ef526e81d191b0a5cfd72b3606e82082ec7f68e5068a1da576  src/f09_test.cpp
b1a4c6aeab5d2f8a1ddbfef2ac523d28c918342b4c7834b6abc00f36f31fee99  build.sh
9fe4f425da1eb98762d90f926918bc2ac9685bf69b3c3705adc15c1e3ff38bf5  PLAN.md
599b44b0c20792d0c034def387ee3a756c91bf2e85da31ced9a632de1ece6a73  prod_copy/src/kernels.cpp
f8f7e8481cf273d5f76a6afe2742ee141fa071bbec01a5ccb545292863963d76  prod_copy/src/kernels.hpp
21306fce172c4cdeb70267cdeccffa3b1408f0cd898637a2871856720decfca9  prod_copy/src/thread_pool.cpp
6a156da8064f67ab8b92dfa65f8857a3d88286880f63c0401d5f38c8a0af9547  prod_copy/src/thread_pool.hpp
```
`prod_copy/src` is an unmodified private copy of `cycle/armor/src` (kernels + thread pool), used
only so the test executes the production arithmetic. Nothing outside `work/f09/` was written.

Artifacts: `work/f09/PLAN.md`, `work/f09/REPORT.md`, `work/f09/build.sh`,
`work/f09/src/f09_test.cpp`, `work/f09/prod_copy/src/*`, `work/f09/out/{equiv,cost,mask}.txt`.
