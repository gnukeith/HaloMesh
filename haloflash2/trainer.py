"""Stage-guarded 2-stage HaloFlash-2 distillation trainer (PyTorch).

Implements A1 §3.1:
- Stage 1: exact partition-pooled top-k teacher KL (0.7) + hard CE (0.3) with D-PACE/CAT
  prefix weighting + exponential per-position decay (gamma=7 at B=16) + bilinear selector pair CE.
- Stage 2: joint trunk + selector optimization with AngelSpec TV / Hybrid-LK acceptance surrogate.
- Fail-closed immutable draftguard checkpoints at every stage, explicit training tensor release
  before independent SHA-256 reload, and best/ selection strictly by reloaded validation tau
  compared against prior early_short02 reload validation tau = 1.538574.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW

from .checkpoint import dtype_from_name, load_checkpoint, save_checkpoint
from .config import (
    PRESETS,
    PRIOR_EARLY_SHORT02_VAL_TAU,
    HaloFlash2Config,
    estimate_haloflash2,
    make_preset_config,
)
from .guard_bridge import (
    GuardLike,
    GuardRunner,
    calibrate_guarded,
    ensure_guard_runner,
    resolve_guard_spec,
)
from .model import HaloFlash2, build_train_shortlist
from .objective import (
    distill_ce_loss,
    distill_kl_loss,
    distill_tv_and_hybrid_lk_loss,
    evaluate_validation,
    exp_decay_pos_weights,
    selector_pair_ce_loss,
)
from .safetensors_io import copy_verified_checkpoint, require
from .token_space import VALID_INIT_MODES, calibrate_and_seed_model, read_target_token_space
from .trace_df2trc2 import (
    DEFAULT_SEED,
    VALID_TAIL_POLICIES,
    Trace2Data,
    Trace2Record,
    audit_df2trc2_manifest,
    build_anchors,
    private_umask,
    verify_disjoint_traces2,
)

VALID_TEACHER_MODES = frozenset({"captured_kl_ce", "captured_hybrid_lk", "captured_tv", "ce"})


@dataclass(frozen=True)
class HaloFlash2TrainConfig:
    stage1_epochs: int = 4
    stage2_epochs: int = 2
    stride: int = 4
    batch_blocks: int = 4
    grad_accum: int = 4
    stage1_lr: float = 5e-4
    stage2_lr: float = 1e-4
    min_lr_ratio: float = 0.05
    warmup_fraction: float = 0.04
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    teacher_mode: str = "captured_kl_ce"
    stage1_kl_weight: float = 0.7
    stage1_ce_weight: float = 0.3
    selector_loss_weight: float = 0.5
    stage2_pure_tv: bool = False
    dpace_alpha: float = 0.5
    exp_decay_gamma: float = 7.0
    partial_tail_policy: str = "skip_and_report"
    init_mode: str = "trace_svd"
    head_lr_scale: float = 0.5
    rotate_anchor_phase: bool = True
    calib_max_rows: int = 2048
    global_shuffle: bool = True
    guard_every_updates: int = 1
    seed: int = DEFAULT_SEED
    compute_dtype: str = "bf16"
    export_dtype: str = "bf16"
    log_every_updates: int = 25
    enforce_size_limit: bool = True

    def __post_init__(self) -> None:
        require(self.stage1_epochs >= 1, "stage1_epochs must be >= 1")
        require(self.stage2_epochs >= 0, "stage2_epochs must be >= 0")
        require(self.stride >= 1, "stride must be >= 1")
        require(self.batch_blocks >= 1 and self.grad_accum >= 1, "batch_blocks and grad_accum must be >= 1")
        require(math.isfinite(self.stage1_lr) and self.stage1_lr > 0.0, "bad stage1_lr")
        require(math.isfinite(self.stage2_lr) and self.stage2_lr > 0.0, "bad stage2_lr")
        require(0.0 <= self.min_lr_ratio <= 1.0, "bad min_lr_ratio")
        require(0.0 < self.warmup_fraction <= 0.5, "bad warmup_fraction")
        require(self.weight_decay >= 0.0 and self.grad_clip > 0.0, "bad weight_decay or grad_clip")
        require(self.teacher_mode in VALID_TEACHER_MODES, f"bad teacher_mode {self.teacher_mode!r}")
        require(self.stage1_kl_weight >= 0.0 and self.stage1_ce_weight >= 0.0, "negative loss weights")
        require(self.stage1_kl_weight + self.stage1_ce_weight > 0.0, "zero total stage1 loss weight")
        require(self.selector_loss_weight >= 0.0, "negative selector_loss_weight")
        require(0.0 <= self.dpace_alpha <= 1.0, "bad dpace_alpha")
        require(self.exp_decay_gamma > 0.0, "exp_decay_gamma must be > 0")
        require(self.partial_tail_policy in VALID_TAIL_POLICIES, "bad partial_tail_policy")
        require(self.init_mode in VALID_INIT_MODES, "bad init_mode")
        require(0.0 < self.head_lr_scale <= 1.0, "head_lr_scale must be in (0, 1]")
        require(self.calib_max_rows >= 1 and self.guard_every_updates >= 1, "bad calib/guard params")
        dtype_from_name(self.compute_dtype)
        dtype_from_name(self.export_dtype)

    @property
    def total_epochs(self) -> int:
        return self.stage1_epochs + self.stage2_epochs

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _log_event(enabled: bool, **data: Any) -> None:
    if enabled:
        print(json.dumps(data, allow_nan=False), flush=True)


def lr_schedule_factor(
    update_idx: int,
    total_updates: int,
    warmup_updates: int,
    min_lr_ratio: float,
) -> float:
    warmup = min(max(1, warmup_updates), max(1, total_updates))
    if update_idx < warmup:
        return float(update_idx + 1) / float(warmup)
    denom = max(1, total_updates - warmup - 1)
    progress = min(1.0, max(0.0, float(update_idx - warmup) / float(denom)))
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _release_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.synchronize(device)
        after = torch.cuda.memory_allocated(device)
        print(json.dumps({"pre_release": before, "post_release": after}), flush=True)
        require(after < 1_000_000, "live training tensors survived across reload boundary")


def _materialize_traces(items: Sequence[Trace2Record | Trace2Data], expected_split: str) -> list[Trace2Data]:
    require(bool(items), f"{expected_split} split must be non-empty")
    out: list[Trace2Data] = []
    for item in items:
        if isinstance(item, Trace2Record):
            require(item.split == expected_split, f"expected split={expected_split!r}, got {item.split!r}")
            out.append(item.load(allow_synthetic=False))
        elif isinstance(item, Trace2Data):
            require(item.split == expected_split, f"expected split={expected_split!r}, got {item.split!r}")
            out.append(item)
        else:
            raise TypeError(f"unsupported trace entry {type(item).__name__}")
    return out


def _make_epoch_schedule(
    train_traces: list[Trace2Data],
    total_epochs: int,
    k_slots: int,
    stride: int,
    *,
    partial_tail_policy: str,
    seed: int,
    global_shuffle: bool,
    rotate_anchor_phase: bool,
) -> tuple[list[list[tuple[int, int]]], int]:
    rng = random.Random(seed)
    skipped_short = 0
    phase_grids: dict[int, list[list[int]]] = {}
    offsets = [ep % stride for ep in range(total_epochs)] if rotate_anchor_phase else [0] * total_epochs
    for offset in sorted(set(offsets)):
        grids_off: list[list[int]] = []
        skipped_here = 0
        for trace in train_traces:
            grid, skipped = build_anchors(
                trace.prompt,
                trace.seq_len,
                k_slots,
                stride,
                partial_tail_policy=partial_tail_policy,
                offset=offset,
            )
            skipped_here += skipped
            grids_off.append(grid)
        if offset == 0:
            skipped_short = skipped_here
        phase_grids[offset] = grids_off

    schedule: list[list[tuple[int, int]]] = []
    indices = list(range(len(train_traces)))
    for ep in range(total_epochs):
        per_trace = phase_grids[offsets[ep]]
        order = list(indices)
        rng.shuffle(order)
        items: list[tuple[int, int]] = []
        for idx in order:
            grid = list(per_trace[idx])
            if not grid:
                continue
            rng.shuffle(grid)
            items.extend((idx, a) for a in grid)
        if global_shuffle:
            rng.shuffle(items)
        require(bool(items), "no training anchors produced; check trace lengths vs k_slots")
        schedule.append(items)
    return schedule, skipped_short


def _collate_microbatch(
    items: list[tuple[int, int]],
    train_traces: list[Trace2Data],
    model_cfg: HaloFlash2Config,
    train_cfg: HaloFlash2TrainConfig,
    device: torch.device,
) -> dict[str, torch.Tensor | None]:
    allow_partial = train_cfg.partial_tail_policy == "mask"
    require_captured = train_cfg.teacher_mode != "ce"

    taps_list: list[np.ndarray] = []
    tok_list: list[int] = []
    skv_list: list[np.ndarray] = []
    smask_list: list[np.ndarray] = []
    label_list: list[np.ndarray] = []
    slot_mask_list: list[np.ndarray] = []
    t_ids_list: list[np.ndarray] = []
    t_logp_list: list[np.ndarray] = []

    for trace_idx, anchor in items:
        sl = train_traces[trace_idx].training_slice(
            anchor,
            model_cfg.k_slots,
            allow_partial=allow_partial,
            require_captured=require_captured,
        )
        taps_list.append(sl["taps"])
        tok_list.append(sl["anchor_token"])
        skv_list.append(sl["shared_kv"])
        smask_list.append(sl["shared_mask"])
        label_list.append(sl["labels"])
        slot_mask_list.append(sl["slot_mask"])
        if require_captured:
            t_ids_list.append(sl["teacher_ids"])
            t_logp_list.append(sl["teacher_logp"])

    anchor_tok_t = torch.tensor(tok_list, dtype=torch.long, device=device)
    labels_t = torch.from_numpy(np.stack(label_list, axis=0)).long().to(device)
    if model_cfg.k_slots > 1:
        prev_tokens = torch.cat([anchor_tok_t.unsqueeze(1), labels_t[:, :-1]], dim=1)
    else:
        prev_tokens = anchor_tok_t.unsqueeze(1)

    batch: dict[str, torch.Tensor | None] = {
        "taps": torch.from_numpy(np.stack(taps_list, axis=0)).to(device),
        "anchor_token": anchor_tok_t,
        "shared_kv": torch.from_numpy(np.stack(skv_list, axis=0)).to(device),
        "shared_mask": torch.from_numpy(np.stack(smask_list, axis=0)).to(device),
        "labels": labels_t,
        "slot_mask": torch.from_numpy(np.stack(slot_mask_list, axis=0)).to(device),
        "prev_tokens": prev_tokens,
    }
    if require_captured:
        batch["teacher_ids"] = torch.from_numpy(np.stack(t_ids_list, axis=0)).long().to(device)
        batch["teacher_logp"] = torch.from_numpy(np.stack(t_logp_list, axis=0)).float().to(device)
    return batch


def _build_optimizer(model: HaloFlash2, lr: float, train_cfg: HaloFlash2TrainConfig) -> AdamW:
    trunk_decay: list[torch.nn.Parameter] = []
    trunk_no_decay: list[torch.nn.Parameter] = []
    head_decay: list[torch.nn.Parameter] = []
    head_no_decay: list[torch.nn.Parameter] = []
    head_lr = lr * train_cfg.head_lr_scale

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = name in ("lm_head", "anchor_embed")
        use_decay = param.ndim >= 2 and name not in ("slot_pos", "depth_alpha", "depth_norm") and not name.endswith(".base_w")
        if is_head and train_cfg.head_lr_scale < 1.0:
            (head_decay if use_decay else head_no_decay).append(param)
        else:
            (trunk_decay if use_decay else trunk_no_decay).append(param)

    groups = []
    if trunk_decay:
        groups.append({"params": trunk_decay, "base_lr": lr, "lr": lr, "weight_decay": train_cfg.weight_decay})
    if trunk_no_decay:
        groups.append({"params": trunk_no_decay, "base_lr": lr, "lr": lr, "weight_decay": 0.0})
    if head_decay:
        groups.append({"params": head_decay, "base_lr": head_lr, "lr": head_lr, "weight_decay": train_cfg.weight_decay})
    if head_no_decay:
        groups.append({"params": head_no_decay, "base_lr": head_lr, "lr": head_lr, "weight_decay": 0.0})
    return AdamW(groups, lr=lr, foreach=False)


def _compute_loss(
    model: HaloFlash2,
    fwd: dict[str, Any],
    batch: dict[str, torch.Tensor | None],
    train_cfg: HaloFlash2TrainConfig,
    pos_weights: torch.Tensor,
    *,
    is_stage2: bool,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    student_logits = fwd["logits"]
    labels = batch["labels"]
    slot_mask = batch["slot_mask"]
    assert labels is not None and slot_mask is not None
    lut = model.vocab_to_shortlist
    sl_size = model.cfg.shortlist_size

    if train_cfg.teacher_mode == "ce":
        trunk_loss, weights = distill_ce_loss(
            student_logits,
            labels,
            vocab_to_shortlist=lut,
            shortlist_size=sl_size,
            slot_mask=slot_mask,
            pos_weights=pos_weights,
            alpha=train_cfg.dpace_alpha,
        )
    else:
        teacher_ids = batch["teacher_ids"]
        teacher_logp = batch["teacher_logp"]
        require(teacher_ids is not None and teacher_logp is not None, "missing captured teacher tensors")
        if is_stage2 or train_cfg.teacher_mode in ("captured_hybrid_lk", "captured_tv"):
            pure_tv = train_cfg.stage2_pure_tv or (train_cfg.teacher_mode == "captured_tv")
            trunk_loss, weights = distill_tv_and_hybrid_lk_loss(
                student_logits,
                teacher_ids,
                teacher_logp,
                labels,
                vocab_to_shortlist=lut,
                shortlist_size=sl_size,
                slot_mask=slot_mask,
                pos_weights=pos_weights,
                alpha=train_cfg.dpace_alpha,
                pure_tv=pure_tv,
            )
        else:
            # Stage 1: 0.7 * top-k KL + 0.3 * hard CE (A1 §3.1).
            kl_loss, weights = distill_kl_loss(
                student_logits,
                teacher_ids,
                teacher_logp,
                labels,
                vocab_to_shortlist=lut,
                shortlist_size=sl_size,
                slot_mask=slot_mask,
                pos_weights=pos_weights,
                alpha=train_cfg.dpace_alpha,
            )
            ce_loss, _ = distill_ce_loss(
                student_logits,
                labels,
                vocab_to_shortlist=lut,
                shortlist_size=sl_size,
                slot_mask=slot_mask,
                pos_weights=pos_weights,
                alpha=train_cfg.dpace_alpha,
            )
            trunk_loss = train_cfg.stage1_kl_weight * kl_loss + train_cfg.stage1_ce_weight * ce_loss

    sel_recall = 0.0
    total_loss = trunk_loss
    if train_cfg.selector_loss_weight > 0.0 and "selector_logits" in fwd:
        sel_loss, sel_recall = selector_pair_ce_loss(
            fwd["selector_logits"],
            fwd["cand_global_ids"],
            labels,
            weights,
            slot_mask=slot_mask,
        )
        total_loss = total_loss + float(train_cfg.selector_loss_weight) * sel_loss
    return total_loss, weights, sel_recall


def run_haloflash2_training(
    model_cfg: HaloFlash2Config,
    train_cfg: HaloFlash2TrainConfig,
    train_inputs: Sequence[Trace2Record | Trace2Data],
    val_inputs: Sequence[Trace2Record | Trace2Data],
    out_dir: Path | str,
    *,
    device: torch.device | str = "cpu",
    vram_guard: GuardLike | GuardRunner = None,
    target_weights_dir: Path | str | None = None,
    target_index_sha256: str | None = None,
    target_embed: torch.Tensor | None = None,
    target_head: torch.Tensor | None = None,
    shortlist_ids: torch.Tensor | None = None,
    extra_report_fields: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run stage-guarded 2-stage HaloFlash-2 training, atomic export, independent reload, and selection."""
    private_umask()
    dev = torch.device(device)
    runner = ensure_guard_runner(vram_guard, dev)
    out = Path(out_dir).resolve()
    require(not out.exists(), f"refusing to overwrite existing output directory {out}")

    compute_dt = dtype_from_name(train_cfg.compute_dtype)
    export_dt = dtype_from_name(train_cfg.export_dtype)
    size_est = estimate_haloflash2(model_cfg)
    if train_cfg.enforce_size_limit:
        require(
            size_est["fits_250mb_per_rank"],
            f"per-rank size {size_est['storage_per_rank_bytes']} B exceeds cap {model_cfg.max_total_bytes} B",
        )

    # 1. Data load & strict split/disjointness audit (sealed test unconditionally rejected).
    with runner.stage("data_load", needed_extra_bytes=0):
        train_traces = _materialize_traces(train_inputs, "train")
        val_traces = _materialize_traces(val_inputs, "val")
        verify_disjoint_traces2(train_traces, val_traces)
        for t in train_traces + val_traces:
            require(t.vocab_size == model_cfg.vocab_size, "trace vocab_size != model_cfg.vocab_size")
            require(t.hidden_size == model_cfg.hidden_size, "trace hidden_size != model_cfg.hidden_size")
            require(t.kv_shared_dim == model_cfg.kv_shared_dim, "trace kv_shared_dim mismatch")
            require(t.k_shared_pos == model_cfg.k_shared_pos, "trace k_shared_pos != model_cfg.k_shared_pos")

    # 2. Optional train-only shortlist build (zero-OOV modes skip).
    shortlist_stats: dict[str, Any] | None = None
    built_shortlist = shortlist_ids
    if model_cfg.vocab_mode == "shortlist32k":
        with runner.stage("shortlist_build", needed_extra_bytes=0, metadata={"shortlist_size": model_cfg.shortlist_size}):
            if built_shortlist is None:
                built_shortlist, shortlist_stats = build_train_shortlist(
                    train_traces, model_cfg.shortlist_size, model_cfg.vocab_size
                )
            else:
                shortlist_stats = {"shortlist_size": model_cfg.shortlist_size, "source": "caller_provided"}
    else:
        require(built_shortlist is None, "shortlist_ids must be None for zero-OOV full-vocab modes")

    # 3. Deterministic epoch schedule.
    schedule, skipped_short = _make_epoch_schedule(
        train_traces,
        train_cfg.total_epochs,
        model_cfg.k_slots,
        train_cfg.stride,
        partial_tail_policy=train_cfg.partial_tail_policy,
        seed=train_cfg.seed,
        global_shuffle=train_cfg.global_shuffle,
        rotate_anchor_phase=train_cfg.rotate_anchor_phase,
    )
    epoch_batches = [
        [ep_items[i : i + train_cfg.batch_blocks] for i in range(0, len(ep_items), train_cfg.batch_blocks)]
        for ep_items in schedule
    ]
    total_blocks = sum(len(ep_items) for ep_items in schedule)
    stage1_updates = sum(
        (len(b) + train_cfg.grad_accum - 1) // train_cfg.grad_accum
        for b in epoch_batches[: train_cfg.stage1_epochs]
    )
    stage2_updates = sum(
        (len(b) + train_cfg.grad_accum - 1) // train_cfg.grad_accum
        for b in epoch_batches[train_cfg.stage1_epochs :]
    )
    total_updates = stage1_updates + stage2_updates
    require(total_blocks > 0 and total_updates > 0, "empty training schedule")

    # 4. Guarded model + train-only CPU calibration + optimizer init.
    init_stats: dict[str, Any] = {"init_mode": train_cfg.init_mode}
    with runner.stage(
        "init",
        needed_extra_bytes=size_est["train_vram_estimate_bytes"],
        metadata={"total_params": size_est["total_params"], "device": str(dev)},
    ):
        torch.manual_seed(train_cfg.seed)
        model = HaloFlash2(
            model_cfg,
            shortlist_ids=built_shortlist,
            compute_dtype=compute_dt,
            enforce_size_limit=train_cfg.enforce_size_limit,
        )
        require(
            model.parameter_count() == size_est["total_params"],
            f"parameter count drift: actual={model.parameter_count()}, est={size_est['total_params']}",
        )
        if train_cfg.init_mode != "random":
            def _calibrate_cpu() -> dict[str, Any]:
                require(all(p.device.type == "cpu" for p in model.parameters()), "calibration requires CPU")
                t_emb = target_embed
                t_head = target_head
                t_audit: dict[str, Any] | None = None
                if train_cfg.init_mode == "target_svd" and (t_emb is None or t_head is None):
                    require(target_weights_dir is not None, "target_svd requires read-only target_weights_dir")
                    t_emb, t_head, t_audit = read_target_token_space(
                        target_weights_dir,
                        vocab_size=model_cfg.vocab_size,
                        hidden_size=model_cfg.hidden_size,
                        expected_index_sha256=target_index_sha256,
                    )
                stats = calibrate_and_seed_model(
                    model,
                    train_traces,
                    init_mode=train_cfg.init_mode,
                    target_embed=t_emb,
                    target_head=t_head,
                    target_audit=t_audit,
                    seed=train_cfg.seed,
                    max_calib_rows=train_cfg.calib_max_rows,
                )
                del t_emb, t_head
                gc.collect()
                return stats

            init_stats = calibrate_guarded(_calibrate_cpu, runner, size_est["train_vram_estimate_bytes"])

        model = model.to(dev)
        opt = _build_optimizer(model, train_cfg.stage1_lr, train_cfg)

    out.mkdir(parents=True, mode=0o700)
    pos_w = exp_decay_pos_weights(model_cfg.k_slots, train_cfg.exp_decay_gamma, device=dev)

    # 5. Export baseline ep0 and score baseline validation.
    ep0_dir = out / "checkpoint-ep0"
    ep0_export = save_checkpoint(
        model,
        ep0_dir,
        metadata={"epoch": 0, "stage": "baseline"},
        export_dtype=export_dt,
        enforce_size_limit=train_cfg.enforce_size_limit,
        vram_guard=runner,
        guard_stage="checkpoint_save_ep0",
    )
    baseline_live = evaluate_validation(
        model,
        val_traces,
        device=dev,
        compute_dtype=compute_dt,
        vram_guard=runner,
        guard_stage="baseline_eval",
    )
    _log_event(verbose, stage="baseline_eval", tau=baseline_live["tau"], tau_full=baseline_live["tau_full"])

    # 6. Two-stage training loop.
    epoch_reports: list[dict[str, Any]] = []
    global_update = 0
    stage_update = 0
    first_step_grad_checked = False
    stage1_warmup = max(1, int(round(stage1_updates * train_cfg.warmup_fraction)))
    stage2_warmup = max(1, int(round(max(1, stage2_updates) * train_cfg.warmup_fraction)))

    for ep in range(1, train_cfg.total_epochs + 1):
        is_stage2 = ep > train_cfg.stage1_epochs
        if ep == train_cfg.stage1_epochs + 1 and train_cfg.stage2_epochs > 0:
            # Stage 2 transition: reset optimizer base LR to stage2_lr.
            stage_update = 0
            for group in opt.param_groups:
                is_head_g = abs(group["base_lr"] - train_cfg.stage1_lr * train_cfg.head_lr_scale) < 1e-12
                group["base_lr"] = train_cfg.stage2_lr * (train_cfg.head_lr_scale if is_head_g else 1.0)
                group["lr"] = group["base_lr"]

        batches = epoch_batches[ep - 1]
        ep_loss_sum = 0.0
        ep_recall_sum = 0.0
        ep_blocks = 0
        ep_t0 = time.monotonic()

        with runner.stage(
            f"train_epoch_{ep}",
            needed_extra_bytes=0,
            metadata={"epoch": ep, "stage": 2 if is_stage2 else 1, "batches": len(batches)},
        ):
            model.train()
            opt.zero_grad(set_to_none=True)
            accum = 0
            accum_loss = 0.0
            accum_blocks = 0

            for batch_idx, items in enumerate(batches):
                batch = _collate_microbatch(items, train_traces, model_cfg, train_cfg, dev)
                fwd = model(
                    batch["taps"],
                    batch["anchor_token"],
                    batch["shared_kv"],
                    batch["shared_mask"],
                    prev_tokens=batch["prev_tokens"],
                    return_aux=True,
                    compute_dtype=compute_dt,
                )
                assert isinstance(fwd, dict)
                student_logits = fwd["logits"]
                if not first_step_grad_checked:
                    student_logits.retain_grad()

                loss, dpace_w, sel_recall = _compute_loss(
                    model, fwd, batch, train_cfg, pos_w, is_stage2=is_stage2
                )
                require(torch.isfinite(loss).item(), f"nonfinite loss at epoch {ep} batch {batch_idx}")

                last_in_epoch = batch_idx == len(batches) - 1
                window_start = (batch_idx // train_cfg.grad_accum) * train_cfg.grad_accum
                window_size = min(train_cfg.grad_accum, len(batches) - window_start)
                (loss / float(window_size)).backward()

                bsz = int(batch["anchor_token"].shape[0])
                loss_val = float(loss.item())
                ep_loss_sum += loss_val * bsz
                ep_recall_sum += sel_recall * bsz
                accum_loss += loss_val * bsz
                ep_blocks += bsz
                accum_blocks += bsz
                accum += 1

                if not first_step_grad_checked:
                    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
                    require(not missing, f"missing gradients on parameters: {missing[:5]}")
                    slot_norms = student_logits.grad.float().norm(dim=(0, 2))
                    require(torch.isfinite(slot_norms).all().item(), "nonfinite slot gradient")
                    first_step_grad_checked = True
                    _log_event(
                        verbose,
                        stage="first_backward",
                        dpace_mean=dpace_w.detach().float().mean(dim=0).cpu().tolist(),
                        slot_grad_norms=[round(v, 6) for v in slot_norms.cpu().tolist()],
                    )

                if accum == train_cfg.grad_accum or last_in_epoch:
                    factor = lr_schedule_factor(
                        stage_update,
                        stage2_updates if is_stage2 else stage1_updates,
                        stage2_warmup if is_stage2 else stage1_warmup,
                        train_cfg.min_lr_ratio,
                    )
                    for group in opt.param_groups:
                        group["lr"] = group["base_lr"] * factor
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), train_cfg.grad_clip, error_if_nonfinite=True
                    )
                    require(
                        torch.isfinite(grad_norm).item() and float(grad_norm.item()) > 0.0,
                        "zero or nonfinite global gradient norm",
                    )
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    global_update += 1
                    stage_update += 1

                    if global_update % train_cfg.guard_every_updates == 0:
                        runner.check(
                            f"train_epoch_{ep}_step_{global_update}",
                            "during",
                            needed_extra_bytes=0,
                            metadata={"epoch": ep, "update": global_update},
                        )
                    if (
                        global_update == 1
                        or global_update % train_cfg.log_every_updates == 0
                        or global_update == total_updates
                    ):
                        _log_event(
                            verbose,
                            epoch=ep,
                            train_stage=2 if is_stage2 else 1,
                            update=global_update,
                            total_updates=total_updates,
                            batch_loss=accum_loss / max(1, accum_blocks),
                            ep_mean_loss=ep_loss_sum / max(1, ep_blocks),
                            selector_topm_recall=round(ep_recall_sum / max(1, ep_blocks), 4),
                            grad_norm=float(grad_norm.item()),
                            seconds=round(time.monotonic() - ep_t0, 3),
                        )
                    accum = 0
                    accum_loss = 0.0
                    accum_blocks = 0

        ep_dir = out / f"checkpoint-ep{ep}"
        ep_export = save_checkpoint(
            model,
            ep_dir,
            metadata={"epoch": ep, "train_stage": 2 if is_stage2 else 1, "train_mean_loss": ep_loss_sum / max(1, ep_blocks)},
            export_dtype=export_dt,
            enforce_size_limit=train_cfg.enforce_size_limit,
            vram_guard=runner,
            guard_stage=f"checkpoint_save_ep{ep}",
        )
        val_live = evaluate_validation(
            model,
            val_traces,
            device=dev,
            compute_dtype=compute_dt,
            vram_guard=runner,
            guard_stage=f"eval_live_ep{ep}",
        )
        epoch_reports.append(
            {
                "epoch": ep,
                "train_stage": 2 if is_stage2 else 1,
                "train_mean_loss": ep_loss_sum / max(1, ep_blocks),
                "selector_topm_recall": round(ep_recall_sum / max(1, ep_blocks), 6),
                "train_blocks": ep_blocks,
                "export": ep_export,
                "checkpoint_dir": str(ep_dir),
                "val_live": val_live,
            }
        )

    # 7. Free ALL training tensors & optimizer state before independent reload.
    del model, opt, group, batch, fwd, student_logits, loss, dpace_w, slot_norms, grad_norm, pos_w
    _release_device_cache(dev)
    runner.check("training_teardown", "after", needed_extra_bytes=0)

    # 8. Independently reload every exported checkpoint and score on val (selector + unary ablation).
    reloaded_ep0, _ = load_checkpoint(
        ep0_dir, device=dev, compute_dtype=export_dt, vram_guard=runner, guard_stage="checkpoint_reload_ep0"
    )
    baseline_reloaded = evaluate_validation(
        reloaded_ep0, val_traces, device=dev, compute_dtype=export_dt, vram_guard=runner, guard_stage="eval_reloaded_ep0"
    )
    del reloaded_ep0
    _release_device_cache(dev)

    best_epoch = 0
    best_tau = float(baseline_reloaded["tau"])
    best_dir = ep0_dir

    for rep in epoch_reports:
        ep = int(rep["epoch"])
        ep_dir = Path(rep["checkpoint_dir"])
        reloaded, _ = load_checkpoint(
            ep_dir, device=dev, compute_dtype=export_dt, vram_guard=runner, guard_stage=f"checkpoint_reload_ep{ep}"
        )
        val_reloaded = evaluate_validation(
            reloaded,
            val_traces,
            device=dev,
            compute_dtype=export_dt,
            use_selector=True,
            vram_guard=runner,
            guard_stage=f"eval_reloaded_ep{ep}",
        )
        val_unary = evaluate_validation(
            reloaded,
            val_traces,
            device=dev,
            compute_dtype=export_dt,
            use_selector=False,
            vram_guard=runner,
            guard_stage=f"eval_reloaded_ep{ep}",
        )
        del reloaded
        _release_device_cache(dev)

        rep["val_reloaded"] = val_reloaded
        rep["val_reloaded_unary_only"] = val_unary
        rep["selector_tau_gain"] = round(float(val_reloaded["tau"]) - float(val_unary["tau"]), 6)
        if float(val_reloaded["tau"]) > best_tau:
            best_tau = float(val_reloaded["tau"])
            best_epoch = ep
            best_dir = ep_dir

    best_out = out / "best"
    best_manifest = copy_verified_checkpoint(best_dir, best_out)

    report = {
        "mode": "haloflash2-a1",
        "device": str(dev),
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "size_and_latency": size_est,
        "shortlist_stats": shortlist_stats,
        "init_stats": init_stats,
        "train_trajectories": len(train_traces),
        "val_trajectories": len(val_traces),
        "skipped_short_train_traces": skipped_short,
        "total_blocks": total_blocks,
        "total_updates": total_updates,
        "baseline_live": baseline_live,
        "baseline_export": ep0_export,
        "baseline_reloaded": baseline_reloaded,
        "epochs": epoch_reports,
        "chosen_epoch": best_epoch,
        "best_dir": str(best_out),
        "best_manifest": best_manifest,
        "best_val_tau": best_tau,
        "prior_early_short02_val_tau": PRIOR_EARLY_SHORT02_VAL_TAU,
        "delta_vs_early_short02": round(best_tau - PRIOR_EARLY_SHORT02_VAL_TAU, 6),
        "beats_early_short02": best_tau > PRIOR_EARLY_SHORT02_VAL_TAU,
        "beat_baseline": best_tau > float(baseline_reloaded["tau"]),
        "test_scored": False,
        "guard_audit": runner.audit_log(),
    }
    if extra_report_fields:
        report.update(extra_report_fields)
    result_path = out / "result.json"
    with result_path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    result_path.chmod(0o600)
    return report


def run_training_from_manifest(
    model_cfg: HaloFlash2Config,
    train_cfg: HaloFlash2TrainConfig,
    *,
    dataset_path: Path | str,
    manifest_sha256: str,
    out_dir: Path | str,
    device: torch.device | str = "cpu",
    vram_guard: GuardLike | GuardRunner = None,
    tokenizer_path: Path | str,
    target_weights_dir: Path | str | None = None,
    target_index_sha256: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    audited = audit_df2trc2_manifest(dataset_path, manifest_sha256, tokenizer_path=tokenizer_path)
    return run_haloflash2_training(
        model_cfg,
        train_cfg,
        audited["train"],
        audited["val"],
        out_dir,
        device=device,
        vram_guard=vram_guard,
        target_weights_dir=target_weights_dir,
        target_index_sha256=target_index_sha256,
        extra_report_fields={
            "manifest_sha256": manifest_sha256,
            "manifest_counts": audited["counts"],
        },
        verbose=verbose,
    )


def main(argv: list[str] | None = None) -> int:
    private_umask()
    parser = argparse.ArgumentParser(description="HaloFlash-2 A1 stage-guarded offline distillation")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="full_tp3_768")
    parser.add_argument("--k-slots", type=int, default=15)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--sha256", type=str, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--guard-spec", type=str)
    parser.add_argument("--stage1-epochs", type=int, default=4)
    parser.add_argument("--stage2-epochs", type=int, default=2)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--batch-blocks", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--stage1-lr", type=float, default=5e-4)
    parser.add_argument("--stage2-lr", type=float, default=1e-4)
    parser.add_argument("--teacher-mode", choices=sorted(VALID_TEACHER_MODES), default="captured_kl_ce")
    parser.add_argument("--init-mode", choices=sorted(VALID_INIT_MODES), default="trace_svd")
    parser.add_argument("--target-weights-dir", type=Path)
    parser.add_argument("--target-index-sha256", type=str)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args(argv)

    torch.set_num_threads(max(1, args.cpu_threads))
    guard = resolve_guard_spec(args.guard_spec) if args.guard_spec else None
    model_cfg = make_preset_config(args.preset, k_slots=args.k_slots)
    train_cfg = HaloFlash2TrainConfig(
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        stride=args.stride,
        batch_blocks=args.batch_blocks,
        grad_accum=args.grad_accum,
        stage1_lr=args.stage1_lr,
        stage2_lr=args.stage2_lr,
        teacher_mode=args.teacher_mode,
        init_mode=args.init_mode,
        seed=args.seed,
    )
    run_training_from_manifest(
        model_cfg,
        train_cfg,
        dataset_path=args.dataset,
        manifest_sha256=args.sha256,
        out_dir=args.out,
        device=args.device,
        vram_guard=guard,
        tokenizer_path=args.tokenizer,
        target_weights_dir=args.target_weights_dir,
        target_index_sha256=args.target_index_sha256,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
