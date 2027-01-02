"""Atomic Safetensors checkpoint writer and SHA-256 verified independent reloader for HaloFlash-2."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any

import torch

from .config import ARCH_VERSION, HaloFlash2Config, is_fp32_export_param
from .guard_bridge import GuardLike, GuardRunner, ensure_guard_runner
from .model import BF, FP, HaloFlash2
from .safetensors_io import (
    as_raw_tensor,
    raw_tensor_to_torch,
    read_safetensors,
    require,
    sha256_file,
    write_json_atomic_file,
    write_safetensors,
)

_DTYPE_NAME_TO_TORCH = {"bf16": BF, "fp32": FP}
_TORCH_TO_DTYPE_NAME = {BF: "bf16", FP: "fp32"}
_DTYPE_NAME_TO_ST = {"bf16": "BF16", "fp32": "F32"}


def dtype_from_name(name: str) -> torch.dtype:
    require(name in _DTYPE_NAME_TO_TORCH, f"unsupported dtype {name!r}; expected 'bf16' or 'fp32'")
    return _DTYPE_NAME_TO_TORCH[name]


def dtype_to_name(dtype: torch.dtype) -> str:
    require(dtype in _TORCH_TO_DTYPE_NAME, f"unsupported dtype {dtype!r}")
    return _TORCH_TO_DTYPE_NAME[dtype]


@torch.no_grad()
def save_checkpoint(
    model: HaloFlash2,
    dest_dir: Path | str,
    *,
    metadata: dict[str, Any] | None = None,
    export_dtype: torch.dtype = BF,
    enforce_size_limit: bool = True,
    vram_guard: GuardLike | GuardRunner = None,
    guard_stage: str = "checkpoint_save",
) -> dict[str, Any]:
    """Atomically save a standalone verified Safetensors HaloFlash-2 checkpoint."""
    require(export_dtype in (BF, FP), "export_dtype must be bfloat16 or float32")
    dest = Path(dest_dir).resolve()
    require(not dest.exists(), f"refusing to overwrite existing checkpoint {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)

    dev = next(model.parameters()).device
    runner = ensure_guard_runner(vram_guard, dev)
    dt_name = dtype_to_name(export_dtype)

    with runner.stage(
        guard_stage,
        needed_extra_bytes=0,
        metadata={"dest": str(dest), "export_dtype": dt_name},
    ):
        export_tensors: dict[str, Any] = {}
        for name, param in model.named_parameters():
            target_dt = FP if is_fp32_export_param(name) else export_dtype
            t = param.detach().to(device="cpu", dtype=target_dt).contiguous()
            require(torch.isfinite(t).all().item(), f"nonfinite parameter {name} at export")
            export_tensors[name] = as_raw_tensor(t)
        if model.shortlist_ids is not None:
            export_tensors["shortlist_ids"] = as_raw_tensor(
                model.shortlist_ids.detach().to(device="cpu", dtype=torch.int32).contiguous()
            )

        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".hf2-ckpt-") as tmp:
            os.chmod(tmp, 0o700)
            stage_dir = Path(tmp) / "ready"
            stage_dir.mkdir(mode=0o700)

            cfg_path = stage_dir / "config.json"
            weights_path = stage_dir / "model.safetensors"
            meta_path = stage_dir / "checkpoint.json"

            write_json_atomic_file(cfg_path, model.cfg.to_dict())
            weights_bytes = write_safetensors(
                weights_path,
                export_tensors,
                metadata={
                    "format": "pt",
                    "arch_version": model.cfg.arch_version,
                    "export_dtype": dt_name,
                    "vocab_mode": model.cfg.vocab_mode,
                },
            )
            per_rank_bytes = model.per_rank_export_bytes(export_dtype=export_dtype)
            if enforce_size_limit:
                require(
                    per_rank_bytes <= model.cfg.max_total_bytes,
                    f"per-rank checkpoint size {per_rank_bytes} B exceeds cap {model.cfg.max_total_bytes} B",
                )

            manifest = {
                "arch_version": model.cfg.arch_version,
                "export_dtype": dt_name,
                "vocab_mode": model.cfg.vocab_mode,
                "total_params": model.parameter_count(),
                "tensor_count": len(export_tensors),
                "model_safetensors_bytes": weights_bytes,
                "model_safetensors_mb": round(weights_bytes / 1e6, 3),
                "per_rank_bytes": per_rank_bytes,
                "per_rank_mb": round(per_rank_bytes / 1e6, 3),
                "sha256": {
                    "config.json": sha256_file(cfg_path),
                    "model.safetensors": sha256_file(weights_path),
                },
                "metadata": metadata or {},
            }
            write_json_atomic_file(meta_path, manifest)
            require(not dest.exists(), "destination appeared during atomic export")
            stage_dir.rename(dest)

    return manifest


@torch.no_grad()
def load_checkpoint(
    ckpt_dir: Path | str,
    *,
    device: torch.device | str = "cpu",
    compute_dtype: torch.dtype | None = None,
    vram_guard: GuardLike | GuardRunner = None,
    guard_stage: str = "checkpoint_reload",
) -> tuple[HaloFlash2, dict[str, Any]]:
    """Independently reload a HaloFlash-2 checkpoint with full SHA-256 and schema verification."""
    src = Path(ckpt_dir).resolve()
    require(src.is_dir() and not src.is_symlink(), f"invalid checkpoint directory {src}")
    meta_path = src / "checkpoint.json"
    cfg_path = src / "config.json"
    weights_path = src / "model.safetensors"
    for p in (meta_path, cfg_path, weights_path):
        require(p.is_file() and not p.is_symlink(), f"missing checkpoint file {p.name}")

    manifest = json.loads(meta_path.read_text(encoding="utf-8"))
    require(manifest.get("arch_version") == ARCH_VERSION, f"arch_version mismatch: {manifest.get('arch_version')!r}")
    expected_bytes = int(manifest["model_safetensors_bytes"])
    require(expected_bytes > 0, "bad checkpoint byte count")

    dev = torch.device(device)
    runner = ensure_guard_runner(vram_guard, dev)
    export_dt = dtype_from_name(manifest["export_dtype"])
    run_dt = export_dt if compute_dtype is None else compute_dtype

    with runner.stage(
        guard_stage,
        needed_extra_bytes=expected_bytes,
        metadata={"src": str(src), "model_bytes": expected_bytes},
    ):
        require(sha256_file(cfg_path) == manifest["sha256"]["config.json"], "config.json sha256 mismatch")
        require(sha256_file(weights_path) == manifest["sha256"]["model.safetensors"], "model.safetensors sha256 mismatch")
        require(weights_path.stat().st_size == expected_bytes, "model.safetensors size mismatch")

        cfg = HaloFlash2Config.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
        require(cfg.arch_version == ARCH_VERSION, "config arch_version mismatch")
        raw_tensors, st_meta = read_safetensors(weights_path)
        require(st_meta.get("arch_version") == ARCH_VERSION, "safetensors metadata arch mismatch")

        shortlist_ids = None
        if cfg.vocab_mode == "shortlist32k":
            require("shortlist_ids" in raw_tensors, "shortlist checkpoint missing shortlist_ids")
            sl_rt = raw_tensors.pop("shortlist_ids")
            require(sl_rt.dtype == "I32", "shortlist_ids must be I32")
            shortlist_ids = raw_tensor_to_torch(sl_rt)
        else:
            require("shortlist_ids" not in raw_tensors, "unexpected shortlist_ids in zero-OOV checkpoint")

        model = HaloFlash2(
            cfg,
            shortlist_ids=shortlist_ids,
            compute_dtype=run_dt,
            enforce_size_limit=False,
        )
        expected_names = {name for name, _ in model.named_parameters()}
        require(
            set(raw_tensors.keys()) == expected_names,
            f"checkpoint tensor keys mismatch: missing={sorted(expected_names - set(raw_tensors))}, "
            f"extra={sorted(set(raw_tensors) - expected_names)}",
        )
        for name, param in model.named_parameters():
            rt = raw_tensors[name]
            require(tuple(rt.shape) == tuple(param.shape), f"shape mismatch for {name}")
            expected_st = "F32" if is_fp32_export_param(name) else _DTYPE_NAME_TO_ST[manifest["export_dtype"]]
            require(rt.dtype == expected_st, f"dtype mismatch for {name}: got {rt.dtype}, expected {expected_st}")
            loaded_t = raw_tensor_to_torch(rt)
            param.data = loaded_t.to(device=dev, dtype=loaded_t.dtype).contiguous()

        model.to(dev)
        if cfg.vocab_mode == "shortlist32k":
            model.rebuild_shortlist_lookup()
        model.eval()

    return model, manifest
