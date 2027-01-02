# HaloFlash-2 Real Input Dependencies & Guarded Runbook

This package (`haloflash2/`) implements the offline A1 HaloFlash-2 4-layer `K=10..16` speculative drafter model, `DF2TRC2` binary trace codec, exact teacher CE/KL/TV/D-PACE + bilinear selector objectives, zero-OOV `Tied384` vs `TP3Head768` ablation, and immutable `draftguard` launcher.

All cluster capture, local GPU training, lock ownership, and real-weight evaluations are executed exclusively by the operator under the immutable `draftguard` supervisor.

## 1. Required Real Inputs (Never Synthesized)

HaloFlash-2 refuses to fabricate missing real features. Loading `DF2TRC1` traces raises `MissingRealFeaturesError` because `DF2TRC1` lacks Layer 8/14/20 hidden taps and Layer 24 window/top-512 picks.

| Dependency | Format / Contract | Source |
|---|---|---|
| **DF2TRC2 Trace Corpus** (`*.df2trc2`) | 136-byte `DF2TRC2\0` v2 header + SHA-256 checksum over header+payload; `tokens [n]` (`int32`), 4 taps `{8,14,20,39}` `[4, h, 5120]` (`bf16`), Layer-20 YOCO `global_kv [n, 512]` (`bf16`), 4 stages `{24,28,32,36}` rotated `windows [4, w_len, 512]` (`bf16`) and causal `picks [4, c, 512]` (`int32`, `-1` masked), plus captured teacher `teacher_ids [n, K_t]` (`int32`) & `teacher_logp [n, K_t+1]` (`fp32`, `K_t >= 32`, target `64`). | Captured from the exact untouched native primary LLM weights using the Slice-2 `kernels/runtime` `DF2TRC2` capture plumbing (`HALOMESH_DF2TRC2_CAPTURE_ROWS`). |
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
