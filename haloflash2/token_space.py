"""Train-only CPU token-space calibration and read-only target embed/head extraction for HaloFlash-2.

Never reads validation or test splits, never modifies target weights, and frees all target
CPU tensors before model parameters move to GPU.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .model import HaloFlash2
from .safetensors_io import (
    bf16_u16_to_fp32,
    read_safetensors_selected,
    require,
    sha256_bytes,
)
from .trace_df2trc2 import DEFAULT_SEED, TARGET_HIDDEN_SIZE, TARGET_VOCAB_SIZE, Trace2Data

VALID_INIT_MODES = frozenset({"random", "target_svd", "trace_svd"})
TARGET_INDEX_NAME = "model.safetensors.index.json"


def read_target_token_space_raw(
    target_dir: Path | str,
    *,
    vocab_size: int = TARGET_VOCAB_SIZE,
    hidden_size: int = TARGET_HIDDEN_SIZE,
    expected_index_sha256: str | None = None,
    embed_key: str = "embed.weight",
    head_key: str = "head.weight",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Read-only extraction of target embed.weight and head.weight into CPU FP32 NumPy arrays."""
    root = Path(target_dir)
    require(root.is_dir() and not root.is_symlink(), f"invalid target weights directory {root}")
    root_resolved = root.resolve()

    index_path = root_resolved / TARGET_INDEX_NAME
    single_path = root_resolved / "model.safetensors"

    if index_path.is_file():
        require(not index_path.is_symlink(), "symlinked target index forbidden")
        index_bytes = index_path.read_bytes()
        index_sha = sha256_bytes(index_bytes)
        if expected_index_sha256 is not None:
            require(index_sha == expected_index_sha256, "target index sha256 mismatch")
        doc = json.loads(index_bytes.decode("utf-8"))
        weight_map = doc.get("weight_map")
        require(isinstance(weight_map, dict), "invalid target weight_map")
        require(embed_key in weight_map and head_key in weight_map, "missing embed/head in weight_map")
        shard_to_keys: dict[str, list[str]] = {}
        for key in (embed_key, head_key):
            shard_name = weight_map[key]
            require(
                isinstance(shard_name, str) and Path(shard_name).name == shard_name,
                f"non-local shard filename {shard_name!r}",
            )
            shard_to_keys.setdefault(shard_name, []).append(key)

        loaded = {}
        shards_used: list[str] = []
        for shard_name, keys in sorted(shard_to_keys.items()):
            shard_path = root_resolved / shard_name
            require(
                shard_path.is_file()
                and not shard_path.is_symlink()
                and shard_path.resolve().parent == root_resolved,
                f"invalid target shard {shard_name!r}",
            )
            part, _ = read_safetensors_selected(shard_path, keys)
            loaded.update(part)
            shards_used.append(shard_name)
        source_kind = "sharded_index"
    elif single_path.is_file():
        require(not single_path.is_symlink(), "symlinked target safetensors forbidden")
        index_sha = None
        if expected_index_sha256 is not None:
            require(
                sha256_bytes(single_path.read_bytes()) == expected_index_sha256,
                "target safetensors sha256 mismatch",
            )
        loaded, _ = read_safetensors_selected(single_path, [embed_key, head_key])
        shards_used = [single_path.name]
        source_kind = "single_safetensors"
    else:
        raise ValueError(
            f"target directory {root_resolved} missing both {TARGET_INDEX_NAME} and model.safetensors"
        )

    emb_rt = loaded[embed_key]
    head_rt = loaded[head_key]
    for name, rt in ((embed_key, emb_rt), (head_key, head_rt)):
        require(
            rt.shape == (vocab_size, hidden_size),
            f"unexpected {name} shape {rt.shape}, expected ({vocab_size}, {hidden_size})",
        )
        require(rt.dtype in ("BF16", "F32"), f"unexpected {name} dtype {rt.dtype}")

    return (
        emb_rt.as_fp32(),
        head_rt.as_fp32(),
        {
            "source_kind": source_kind,
            "index_sha256": index_sha,
            "shards_used": shards_used,
            "embed_key": embed_key,
            "head_key": head_key,
            "embed_dtype": emb_rt.dtype,
            "head_dtype": head_rt.dtype,
        },
    )


def read_target_token_space(
    target_dir: Path | str,
    *,
    vocab_size: int = TARGET_VOCAB_SIZE,
    hidden_size: int = TARGET_HIDDEN_SIZE,
    expected_index_sha256: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """PyTorch CPU wrapper over read_target_token_space_raw."""
    emb_np, head_np, audit = read_target_token_space_raw(
        target_dir,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        expected_index_sha256=expected_index_sha256,
    )
    return torch.from_numpy(emb_np), torch.from_numpy(head_np), audit


def _randomized_right_svd(mat: torch.Tensor, rank: int, *, seed: int, n_iter: int = 2) -> torch.Tensor:
    rows, cols = mat.shape
    require(1 <= rank <= cols, f"invalid rank {rank} for cols={cols}")
    if min(rows, cols) <= 512:
        _, _, vt = torch.linalg.svd(mat, full_matrices=False)
        v = vt[:rank].T.contiguous()
        if v.shape[1] < rank:
            g = torch.Generator().manual_seed(seed)
            extra = torch.randn((cols, rank - v.shape[1]), generator=g, dtype=torch.float32)
            extra = extra - v @ (v.T @ extra)
            extra = extra - v @ (v.T @ extra)
            q_ex, _ = torch.linalg.qr(extra, mode="reduced")
            v = torch.cat([v, q_ex[:, : rank - v.shape[1]]], dim=1)
        return v.contiguous()

    g = torch.Generator().manual_seed(seed)
    sketch = min(cols, rank + 16)
    omega = torch.randn((cols, sketch), generator=g, dtype=torch.float32)
    y = mat.T @ (mat @ omega)
    q, _ = torch.linalg.qr(y, mode="reduced")
    for _ in range(n_iter):
        q, _ = torch.linalg.qr(mat.T @ (mat @ q), mode="reduced")
    gram = q.T @ (mat.T @ (mat @ q))
    gram = 0.5 * (gram + gram.T)
    eigvals, eigvecs = torch.linalg.eigh(gram)
    order = torch.argsort(eigvals, descending=True)
    v = q @ eigvecs[:, order[:rank]]
    v, _ = torch.linalg.qr(v, mode="reduced")
    return v[:, :rank].contiguous()


@torch.no_grad()
def calibrate_and_seed_model(
    model: HaloFlash2,
    train_traces: list[Trace2Data],
    *,
    init_mode: str = "random",
    target_embed: torch.Tensor | None = None,
    target_head: torch.Tensor | None = None,
    target_audit: dict[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
    max_calib_rows: int = 2048,
) -> dict[str, Any]:
    """Train-only CPU initialization for HaloFlash-2 (tap bottlenecks + optional target LM head SVD)."""
    require(init_mode in VALID_INIT_MODES, f"bad init_mode {init_mode!r}")
    for t in train_traces:
        require(t.split == "train", f"calibration requires split='train' only, got {t.split!r}")
    if init_mode == "random":
        return {"init_mode": "random"}

    require(
        next(model.parameters()).device.type == "cpu",
        "calibrate_and_seed_model must run on CPU before moving parameters to device",
    )
    cfg = model.cfg

    # Sample causal tap rows strictly from train_traces.
    total_rows = sum(max(0, t.seq_len - t.prompt) for t in train_traces)
    require(total_rows > 0, "no causal rows in train_traces")
    g = torch.Generator().manual_seed(seed)
    n_pick = min(max_calib_rows, total_rows)
    chosen = (
        torch.randperm(total_rows, generator=g)[:n_pick].sort().values.tolist()
        if n_pick < total_rows
        else list(range(total_rows))
    )

    tap_rows: list[list[np.ndarray]] = [[] for _ in range(cfg.n_target_taps)]
    cursor = 0
    p_idx = 0
    for t in train_traces:
        cnt = max(0, t.seq_len - t.prompt)
        end = cursor + cnt
        while p_idx < len(chosen) and chosen[p_idx] < end:
            anchor = t.prompt + (chosen[p_idx] - cursor)
            h_idx = t.causal_hidden_index(anchor)
            for ti in range(cfg.n_target_taps):
                tap_rows[ti].append(bf16_u16_to_fp32(t.taps_bf16[ti, h_idx]))
            p_idx += 1
        cursor = end
        if p_idx >= len(chosen):
            break

    # Seed each tap bottleneck P_j [d_tap_bottleneck, H] from right singular subspace of train tap j.
    tap_rms: list[float] = []
    for ti in range(cfg.n_target_taps):
        mat = torch.from_numpy(np.stack(tap_rows[ti], axis=0)).float()
        mat_u = mat * torch.rsqrt(mat.square().mean(dim=-1, keepdim=True) + 1e-6)
        v_t = _randomized_right_svd(mat_u, cfg.d_tap_bottleneck, seed=seed + ti)
        proj_rms = float((mat_u @ v_t).square().mean().sqrt().clamp_min(1e-6).item())
        model.tap_proj[ti].copy_(v_t.T / proj_rms)
        tap_rms.append(round(proj_rms, 6))

    stats: dict[str, Any] = {
        "init_mode": init_mode,
        "calib_rows": n_pick,
        "tap_proj_rms": tap_rms,
    }
    if init_mode == "trace_svd":
        return stats

    require(
        target_embed is not None and target_head is not None,
        "init_mode='target_svd' requires read-only target_embed and target_head tensors",
    )
    require(
        tuple(target_embed.shape) == (cfg.vocab_size, cfg.hidden_size)
        and tuple(target_head.shape) == (cfg.vocab_size, cfg.hidden_size),
        "target embed/head shape mismatch with HaloFlash2Config",
    )
    require(
        target_embed.device.type == "cpu" and target_head.device.type == "cpu",
        "target_embed and target_head must stay on CPU",
    )

    # Seed compact lm_head (and optional anchor_embed) from read-only target readout geometry.
    if cfg.vocab_mode == "shortlist32k":
        sl = model.shortlist_ids.detach().cpu().long()
        w_head_act = target_head.index_select(0, sl).float()
        w_emb_act = target_embed.index_select(0, sl).float()
        in_sl = torch.zeros(cfg.vocab_size, dtype=torch.bool)
        in_sl[sl] = True
        oov_idx = torch.nonzero(~in_sl, as_tuple=False).squeeze(-1)
        w_head_oov = target_head.index_select(0, oov_idx).float().mean(dim=0) if oov_idx.numel() > 0 else w_head_act.mean(dim=0)
        w_emb_oov = target_embed.index_select(0, oov_idx).float().mean(dim=0) if oov_idx.numel() > 0 else w_emb_act.mean(dim=0)
    else:
        w_head_act = target_head.float()
        w_emb_act = target_embed.float()
        w_head_oov = None
        w_emb_oov = None

    v_head = _randomized_right_svd(w_head_act, cfg.d_head, seed=seed + 11)
    head_proj_act = w_head_act @ v_head
    head_rms = float(head_proj_act.square().mean().sqrt().clamp_min(1e-6).item())
    scale_head = 1.0 / math.sqrt(cfg.d_head) / head_rms
    if cfg.vocab_mode == "shortlist32k":
        model.lm_head[: cfg.shortlist_size].copy_(head_proj_act * scale_head)
        assert w_head_oov is not None
        model.lm_head[cfg.shortlist_size].copy_((w_head_oov @ v_head) * scale_head)
        assert model.anchor_embed is not None and w_emb_oov is not None
        v_emb = _randomized_right_svd(w_emb_act, cfg.d_emb, seed=seed + 13)
        emb_proj_act = w_emb_act @ v_emb
        emb_rms = float(emb_proj_act.square().mean().sqrt().clamp_min(1e-6).item())
        model.anchor_embed[: cfg.shortlist_size].copy_(emb_proj_act / emb_rms)
        model.anchor_embed[cfg.shortlist_size].copy_((w_emb_oov @ v_emb) / emb_rms)
    else:
        model.lm_head.copy_(head_proj_act * scale_head)

    stats["head_svd_rms"] = round(head_rms, 6)
    if target_audit is not None:
        stats["target_audit"] = target_audit
    return stats
