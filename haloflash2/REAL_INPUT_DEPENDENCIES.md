# HaloFlash-2 Real Input Dependencies & Guarded Runbook

This package (`haloflash2/`) implements the offline A1 HaloFlash-2 4-layer `K=10..16` speculative drafter model, `DF2TRC2` binary trace codec, exact teacher CE/KL/TV/D-PACE + bilinear selector objectives, zero-OOV `Tied384` vs `TP3Head768` ablation, and immutable `draftguard` launcher.

All cluster capture, local GPU training, lock ownership, and real-weight evaluations are executed exclusively by the operator under the immutable `draftguard` supervisor.

## 1. Required Real Inputs (Never Synthesized)

HaloFlash-2 refuses to fabricate missing real features. Loading `DF2TRC1` traces raises `MissingRealFeaturesError` because `DF2TRC1` lacks Layer 8/14/20 hidden taps and Layer 24 window/top-512 picks.

| Dependency | Format / Contract | Source |
|---|---|---|
| **DF2TRC2 Trace Corpus** (`*.df2trc2`) | 136-byte `DF2TRC2\0` v2 header + SHA-256 checksum over header+payload; `tokens [n]` (`int32`), 4 taps `{8,14,20,39}` `[4, h, 5120]` (`bf16`), Layer-20 YOCO `global_kv [n, 512]` (`bf16`), 4 stages `{24,28,32,36}` rotated `windows [4, w_len, 512]` (`bf16`) and causal `picks [4, c, 512]` (`int32`, `-1` masked), plus captured teacher `teacher_ids [n, K_t]` (`int32`) & `teacher_logp [n, K_t+1]` (`fp32`, `K_t >= 64`, target `64`). | Captured from the exact untouched native primary LLM weights using the Slice-2 `kernels/runtime` `DF2TRC2` capture plumbing (`HALOMESH_DF2TRC2_CAPTURE_ROWS`). |
| **Sealed Dataset Manifest** (`dataset.json`) | `approval.version == 2`, `policy == "halomesh-df2trc2-replay-v2"`, pinned `target`, `tokenizer`, 3 distinct `rank_indices`, full `FORBIDDEN` deny coverage, 80/10/10 (or 85/7.5/7.5) group-hash split with `test` split strictly sealed. | Prepared offline from cluster capture; pinned by 64-hex SHA-256 (`HALOMESH_DF2TRC2_MANIFEST_SHA256`). |
| **Read-Only Target Token Space** *(optional, for `init_mode='target_svd'`)* | `embed.weight` and `head.weight` (`[129280, 5120]` BF16) read-only via `model.safetensors.index.json` + pinned SHA-256 (`HALOMESH_TARGET_INDEX_SHA256`). Released before GPU upload. | Native published target checkpoint directory (`HALOMESH_TARGET_WEIGHTS_DIR`). |
| **Immutable Guard Package** | Unmodified `W/draft15/draftguard` (`56%` / `8 GB` process cap, `>= 4.5 GB` free, `<= 3.0 GB` external, `1.0 s` stale telemetry limit, `< 100 C` thermal ceiling). | `HALOMESH_DRAFTGUARD_DIR`. |
| **PyTorch ROCm Environment** | PyTorch with HIP/ROCm support in the isolated training user environment (not required for pure-NumPy CPU validation). | Host training venv owned by the operator. |

## 2. Corpus Mix & Baseline Anchor

- Recommended real corpus (A1 §3.1): 2,000 to 4,000 trajectories from untouched native weights: 30% multi-file coding/edits, 25% high-effort reasoning/math, 25% tool-call/DSML loops, 20% multi-turn chat (`no-think` + `high-think`), with 25% long-context 8K to 32K prompts carrying real target top-512 picks.
- Prior reload validation anchor: **`early_short02` reload validation `tau = 1.538574`** (`PRIOR_EARLY_SHORT02_VAL_TAU`). Every HaloFlash-2 run logs `delta_vs_early_short02` and `beats_early_short02` from independently reloaded BF16 checkpoints.
- Zero-OOV ablation pair: `full_tied_384` (83.74M params, 167.47 MB/rank, zero RDMA, `1.002 ms` b=1) vs `full_tp3_768` (135.45M params, 138.51 MB/rank, TP3 deterministic top-16 merge, `0.944 ms` b=1 DRAM-KV / `0.933 ms` MALL-KV), plus `shortlist32k` reference (`61.78M`).

## 3. Runnable Commands

### Offline CPU Roofline & Parameter Audit (Zero GPU, No PyTorch Required)
```sh
nice -n15 taskset -c 5 env OMP_NUM_THREADS=1 python3 -B haloflash2/ablate_heads.py --mode audit
```

### Bounded Synthetic CPU Validation (Zero GPU, No PyTorch Required)
```sh
nice -n15 taskset -c 5 env OMP_NUM_THREADS=1 python3 -B -m unittest discover -s haloflash2/tests -p "test_haloflash2_cpu.py" -v
```

### Full PyTorch CPU Validation (For the operator in Training Venv, GPU Hidden)
```sh
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" \
  nice -n15 taskset -c 5 env OMP_NUM_THREADS=1 python3 -B -m unittest discover -s haloflash2/tests -p "test_haloflash2_torch.py" -v
```

## 4. Slice 3 Offline Capture ABI, Build Modes & File Separation

Default runtime builds (`-DHALOMESH_ENABLE_DF2_CAPTURE=OFF`) compile out all capture hooks (`HM_ENABLE_DF2_CAPTURE=0`, zero extra syncs/boundaries/arena bytes) and fail closed on any `HALOMESH_DF2TRC2_*` env var or `hm_engine_df2_*` C ABI call (`HM_ENGINE_E_INVALID`).

### Feature-Only vs Teacher-Enabled Trace Files
- **Feature-only (`*.features.df2trc2`)**: header sets `FLAG_FEATURE_ONLY (1 << 4)`, `teacher_k == 0`, no teacher arrays. Rejected by real distillation loaders unless `allow_feature_only=True`.
- **Teacher-enabled (`*.teacher.df2trc2`)**: header sets `FLAG_TEACHER_ENABLED (1 << 5)`, `teacher_k in [64, 512]` for real production traces (target `64`; synthetic test fixtures may use `>= 32`), includes exact FP64-normalized `teacher_ids [n, K_t]` (`int32`, lower-ID tie break) and `teacher_logp [n, K_t + 1]` (`float32`, cancellation-free residual tail). Live capture stops at the actual target EOS and captures that EOS as the final row with one non-emitting target pass; no synthetic EOS or post-EOS token is stored (EOS before `kMinTail` fails closed; reaching `--gen-len` without EOS is truncation).
- Conflicting flags (`FLAG_FEATURE_ONLY | FLAG_TEACHER_ENABLED`) or filename suffix mismatch on flush fail closed.

### Offline Capture C ABI (`kernels/runtime/include/halomesh_runtime.h`, `runtime.map`)
- `hm_engine_df2_begin_session(hm_engine_t *eng, const hm_df2_session_cfg_t *cfg)` — rank 0 only, opens one isolated offline session bound to `cfg->seq_id`, matching `HALOMESH_DF2TRC2_TEACHER_K`. All non-session serving traffic (unmatched `seq_id`, multi-slot steps, image rows, prefix cache) fails closed with `HM_ENGINE_E_PROTOCOL`.
- `hm_engine_df2_flush_session(hm_engine_t *eng, const hm_df2_flush_req_t *req, hm_df2_flush_out_t *out)` — validates mode suffix, atomically writes (`O_CREAT | O_EXCL | O_NOFOLLOW`, `0600`, file `fsync`, no-clobber `link`/`unlink`, parent dir `fsync`), independently verifies read-back SHA-256, populates `out`, and closes the session.
- `hm_engine_df2_abort_session(hm_engine_t *eng, uint32_t seq_id)` — wipes uncommitted session state without writing any file.

### Build & Offline Simulation Commands (Dev PC, `-j1`)
```sh
# 1. Cross-build HIP kernels for gfx1151:
cmake -S kernels -B build-kernels -G Ninja -DCMAKE_BUILD_TYPE=Release -DTARGET_GPU_ARCH=gfx1151
cmake --build build-kernels --target halomesh_kernels_STATIC halomesh_kernels_SHARED -j 1

# 2. Default serving runtime build (zero capture code/overhead):
cmake -S kernels/runtime -B build-runtime-default -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTARGET_GPU_ARCH=gfx1151 -DHALOMESH_KERNEL_ARCHIVE="$(pwd)/build-kernels/libhalomesh_kernels.a"
cmake --build build-runtime-default --target halomesh_runtime halomesh_worker test_runtime -j 1

# 3. Opt-in offline capture runtime + halomesh_df2_capture executable:
cmake -S kernels/runtime -B build-runtime-capture -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTARGET_GPU_ARCH=gfx1151 -DHALOMESH_ENABLE_DF2_CAPTURE=ON \
  -DHALOMESH_KERNEL_ARCHIVE="$(pwd)/build-kernels/libhalomesh_kernels.a"
cmake --build build-runtime-capture --target halomesh_runtime halomesh_worker halomesh_df2_capture test_runtime -j 1

# 4. Pure-CPU offline simulation (feature-only & teacher-enabled, zero GPU/model/corpus):
./build-runtime-capture/halomesh_df2_capture --simulate-offline --mode feature-only \
  --synthetic-seed 20260410 --prompt-len 8 --gen-len 12 --out /tmp/sim.features.df2trc2
./build-runtime-capture/halomesh_df2_capture --simulate-offline --mode teacher --teacher-k 64 \
  --synthetic-seed 20260410 --prompt-len 8 --gen-len 12 --out /tmp/sim.teacher.df2trc2
```

### Guarded Local GPU Training Launch (the operator Only, Immutable draftguard Supervisor)
```sh
HALOMESH_DRAFTGUARD_DIR="<path-to-parent-of-draftguard>" \
HALOMESH_DF2TRC2_MANIFEST="<path-to-dataset.json>" \
HALOMESH_DF2TRC2_MANIFEST_SHA256="<64-hex-sha256>" \
HALOMESH_TARGET_WEIGHTS_DIR="<read-only-native-weights-dir>" \
HALOMESH_TARGET_INDEX_SHA256="<64-hex-index-sha256>" \
HALOMESH_OUT_ROOT="<private-output-root>" \
python3 -I -m draftguard.supervisor -- \
  python3 -I haloflash2/train_haloflash2_guarded.py hf2_tp3_full 01
```
