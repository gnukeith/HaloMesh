#!/usr/bin/env python3
"""Guarded HaloFlash-2 training launcher for the operator using immutable W/draft15/draftguard.

Never relaxes any prior guard limit (56% / 8 GB process cap, >=4.5 GB free, <=3.0 GB
external, <100 C thermal ceiling, 256 MB safety reserve, strict phase lifecycle, sealed
test split). Launch ONLY through the external draftguard supervisor:

  python3 -I -m draftguard.supervisor -- \
      python3 -I haloflash2/train_haloflash2_guarded.py <profile> <run_id>

Required environment variables (read-only inputs, no hardcoded private paths):
  HALOMESH_DRAFTGUARD_DIR         directory containing the immutable draftguard package
  HALOMESH_DF2TRC2_MANIFEST       path to sealed DF2TRC2 dataset.json manifest
  HALOMESH_DF2TRC2_MANIFEST_SHA256 pinned 64-hex SHA-256 of dataset.json
  HALOMESH_TOKENIZER_PATH         path to the pinned tokenizer.json for prompt audits
  HALOMESH_OUT_ROOT               private writable output parent directory (0700)
Optional (for target_svd init):
  HALOMESH_TARGET_WEIGHTS_DIR     read-only native published weights directory
  HALOMESH_TARGET_INDEX_SHA256    pinned SHA-256 of model.safetensors.index.json
"""

from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from haloflash2.config import PRIOR_EARLY_SHORT02_VAL_TAU, make_preset_config
from haloflash2.guard_bridge import (
    IMMUTABLE_MAX_TEMP_MC,
    GuardLifecycleAdapter,
    verify_immutable_draftguard_limits,
)

# (preset, k_slots, stage1_epochs, stage2_epochs, init_mode)
PROFILES: dict[str, tuple[str, int, int, int, str]] = {
    "hf2_tp3_smoke": ("full_tp3_768", 15, 1, 0, "trace_svd"),
    "hf2_tied384_smoke": ("full_tied_384", 15, 1, 0, "trace_svd"),
    "hf2_short32k_smoke": ("shortlist32k", 15, 1, 0, "trace_svd"),
    "hf2_tp3_full": ("full_tp3_768", 15, 4, 2, "target_svd"),
    "hf2_tp3_trace": ("full_tp3_768", 15, 4, 2, "trace_svd"),
    "hf2_tied384_full": ("full_tied_384", 15, 4, 2, "target_svd"),
    "hf2_tied384_trace": ("full_tied_384", 15, 4, 2, "trace_svd"),
    "hf2_short32k_full": ("shortlist32k", 15, 4, 2, "target_svd"),
}


def read_gpu_temperature_mc(card_device_path: Path) -> int:
    hw, = (card_device_path / "hwmon").iterdir()
    temps = {
        p.with_name(p.name.replace("input", "label")).read_text(encoding="utf-8").strip(): int(
            p.read_text(encoding="utf-8")
        )
        for p in hw.glob("temp*_input")
    }
    if set(temps) != {"edge", "junction", "mem"} or not all(
        0 < t < IMMUTABLE_MAX_TEMP_MC for t in temps.values()
    ):
        raise RuntimeError(f"thermal limit exceeded or sensor unavailable: {temps!r}")
    return max(temps.values())


def main() -> int:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.umask(0o077)

    if not __debug__ or not sys.flags.isolated or "HALOMESH_DRAFTGUARD_FD" not in os.environ:
        raise RuntimeError("require guarded isolated runtime (-I and HALOMESH_DRAFTGUARD_FD)")
    if len(sys.argv) != 3 or sys.argv[1] not in PROFILES or not re.fullmatch(r"[0-9]{2}", sys.argv[2]):
        raise RuntimeError(f"usage: {sys.argv[0]} <{'|'.join(sorted(PROFILES))}> <00..99>")
    if any(k in os.environ for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")):
        raise RuntimeError("visible-device override env vars are forbidden under draftguard")

    guard_dir_raw = os.environ.get("HALOMESH_DRAFTGUARD_DIR", "")
    manifest_raw = os.environ.get("HALOMESH_DF2TRC2_MANIFEST", "")
    manifest_sha = os.environ.get("HALOMESH_DF2TRC2_MANIFEST_SHA256", "")
    out_root_raw = os.environ.get("HALOMESH_OUT_ROOT", "")
    tokenizer_raw = os.environ.get("HALOMESH_TOKENIZER_PATH", "")
    if not (guard_dir_raw and manifest_raw and manifest_sha and tokenizer_raw and out_root_raw):
        raise RuntimeError(
            "required env vars: HALOMESH_DRAFTGUARD_DIR, HALOMESH_DF2TRC2_MANIFEST, "
            "HALOMESH_DF2TRC2_MANIFEST_SHA256, HALOMESH_TOKENIZER_PATH, HALOMESH_OUT_ROOT"
        )

    guard_parent = Path(guard_dir_raw).resolve()
    if not (guard_parent / "draftguard" / "__init__.py").is_file():
        raise RuntimeError(f"immutable draftguard package not found under {guard_parent}")
    if str(guard_parent) not in sys.path:
        sys.path.insert(0, str(guard_parent))

    from draftguard.guard import DraftGuard
    from draftguard.policy import LIMITS
    from draftguard.runtime import TorchCudaRuntime
    from draftguard.telemetry import TelemetryReader

    verify_immutable_draftguard_limits(LIMITS)

    profile_name, run_id = sys.argv[1], sys.argv[2]
    preset, k_slots, s1_ep, s2_ep, init_mode = PROFILES[profile_name]
    out_dir = Path(out_root_raw).resolve() / f"job-{profile_name}{run_id}"
    if out_dir.exists() or out_dir.is_symlink():
        raise RuntimeError(f"refusing to overwrite output path {out_dir}")

    target_dir = os.environ.get("HALOMESH_TARGET_WEIGHTS_DIR") if init_mode == "target_svd" else None
    target_idx_sha = os.environ.get("HALOMESH_TARGET_INDEX_SHA256") if init_mode == "target_svd" else None
    if init_mode == "target_svd" and not target_dir:
        raise RuntimeError(
            f"profile {profile_name!r} requires read-only HALOMESH_TARGET_WEIGHTS_DIR (no silent fallback)"
        )

    import torch
    from haloflash2.trainer import HaloFlash2TrainConfig, run_training_from_manifest

    if torch.cuda.is_initialized():
        raise RuntimeError("torch.cuda was initialized before DraftGuard bind")

    telemetry = TelemetryReader()
    target_gpu = telemetry.discover()
    card_dev = target_gpu.card_device_path
    runtime_status = (card_dev / "power" / "runtime_status").read_text(encoding="utf-8").strip()
    if runtime_status not in ("active", "suspended"):
        raise RuntimeError(f"unexpected GPU power runtime_status {runtime_status!r}")
    if runtime_status == "active":
        read_gpu_temperature_mc(card_dev)

    with DraftGuard.from_supervisor_fd(runtime=TorchCudaRuntime(torch), telemetry=telemetry) as guard:
        with ExitStack() as stack:
            adapter = GuardLifecycleAdapter(
                guard,
                stack,
                temp_reader=lambda: read_gpu_temperature_mc(card_dev),
                limits_obj=LIMITS,
            )
            adapter.enter("init")
            guard.bind_device(requested_index=0)
            torch.cuda.synchronize()
            adapter.peak_mc = read_gpu_temperature_mc(card_dev)
            guard.checkpoint("active-device")

            model_cfg = make_preset_config(preset, k_slots=k_slots)
            train_cfg = HaloFlash2TrainConfig(
                stage1_epochs=s1_ep,
                stage2_epochs=s2_ep,
                stride=4,
                batch_blocks=4,
                grad_accum=4,
                stage1_lr=5e-4,
                stage2_lr=1e-4,
                teacher_mode="captured_kl_ce",
                init_mode=init_mode,
                head_lr_scale=0.25 if init_mode == "target_svd" else 0.5,
                guard_every_updates=1,
                compute_dtype="bf16",
                export_dtype="bf16",
                enforce_size_limit=True,
            )
            report = run_training_from_manifest(
                model_cfg,
                train_cfg,
                dataset_path=Path(manifest_raw),
                manifest_sha256=manifest_sha,
                tokenizer_path=Path(tokenizer_raw),
                out_dir=out_dir,
                device="cuda:0",
                vram_guard=adapter,
                target_weights_dir=target_dir,
                target_index_sha256=target_idx_sha,
                verbose=True,
            )

            assert report["test_scored"] is False
            audit = report["guard_audit"]
            assert all(r["ok"] and r["verdict"]["ok"] is True for r in audit)
            assert {"init", "train", "eval", "reload"} == set(guard.phases_seen)

            adapter.enter("exit")
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated(0) < 1_000_000
            guard.checkpoint("exit-before-release")
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            assert torch.cuda.memory_reserved(0) < 1_000_000
            guard.checkpoint("exit-synced")
            print(
                json.dumps(
                    {
                        "profile": profile_name,
                        "preset": preset,
                        "n_checks": len(audit),
                        "peak_mc": adapter.peak_mc,
                        "best_epoch": report["chosen_epoch"],
                        "best_val_tau": report["best_val_tau"],
                        "prior_early_short02_val_tau": PRIOR_EARLY_SHORT02_VAL_TAU,
                        "delta_vs_early_short02": report["delta_vs_early_short02"],
                        "result_sha256": hashlib.sha256((out_dir / "result.json").read_bytes()).hexdigest(),
                    }
                ),
                flush=True,
            )
        guard.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
