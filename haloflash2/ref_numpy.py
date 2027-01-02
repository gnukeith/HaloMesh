"""Exact pure-NumPy HaloFlash-2 reference, finite-diff-verified gradients, and CPU synthetic ablation.

Shares exact parameter names, tensor shapes, Safetensors checkpoint layout, DF2TRC2 trace
format, TP3 deterministic top-k merge, bilinear path selector, and CE/KL/TV/D-PACE/OneHot
math with haloflash2/model.py and haloflash2/objective.py.
"""

from __future__ import annotations

from collections import Counter
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from .config import (
    ARCH_VERSION,
    PRIOR_EARLY_SHORT02_VAL_TAU,
    HaloFlash2Config,
    estimate_haloflash2,
    is_fp32_export_param,
    split32_extents,
)
from .safetensors_io import (
    RawTensor,
    bf16_round_fp32,
    fp32_to_bf16_u16,
    read_safetensors,
    require,
    sha256_file,
    write_json_atomic_file,
    write_safetensors,
)
from .trace_df2trc2 import (
    N_STAGES,
    N_TAPS,
    Trace2Data,
    build_anchors,
    verify_disjoint_traces2,
)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - lse


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _rms_norm(x: np.ndarray, weight: np.ndarray | None, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    xf = x.astype(np.float32, copy=False)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    unit = xf * inv
    if weight is None:
        return unit, inv
    return unit * weight.astype(np.float32, copy=False), inv


def _rms_norm_backward(
    dy: np.ndarray, x: np.ndarray, weight: np.ndarray | None, inv: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None]:
    xf = x.astype(np.float32, copy=False)
    unit = xf * inv
    if weight is not None:
        dw = np.sum(dy * unit, axis=tuple(range(dy.ndim - 1)))
        du = dy * weight.astype(np.float32, copy=False)
    else:
        dw = None
        du = dy
    dot = np.mean(du * unit, axis=-1, keepdims=True)
    dx = inv * (du - unit * dot)
    return dx, dw


def deterministic_topk_np(logits: np.ndarray, k: int, *, id_offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic top-k breaking exact ties by lower global token ID."""
    c = logits.shape[-1]
    require(1 <= k <= c, f"invalid k={k} for width {c}")
    orig_shape = logits.shape[:-1]
    flat = logits.astype(np.float32, copy=False).reshape(-1, c)
    n_rows = flat.shape[0]
    order = np.argsort(-flat, axis=-1, kind="stable")[:, :k]
    rows = np.arange(n_rows)[:, None]
    vals = flat[rows, order]
    ids = order.astype(np.int64) + int(id_offset)
    return vals.reshape(*orig_shape, k), ids.reshape(*orig_shape, k)


def tp3_sharded_topk_np(
    z: np.ndarray,
    lm_head: np.ndarray,
    topk: int,
    *,
    tp_ranks: int = 3,
    round_bf16: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 3-rank TP3-sharded LM head + deterministic lower-ID top-k cross-rank merge."""
    vocab_size = lm_head.shape[0]
    extents = split32_extents(vocab_size, tp_ranks)
    zf = bf16_round_fp32(z) if round_bf16 else z.astype(np.float32, copy=False)
    wf = bf16_round_fp32(lm_head) if round_bf16 else lm_head.astype(np.float32, copy=False)
    loc_v: list[np.ndarray] = []
    loc_i: list[np.ndarray] = []
    offset = 0
    for ext in extents:
        lg_shard = np.matmul(zf, wf[offset : offset + ext].T)
        v_s, i_s = deterministic_topk_np(lg_shard, min(topk, ext), id_offset=offset)
        loc_v.append(v_s)
        loc_i.append(i_s)
        offset += ext
    mv = np.concatenate(loc_v, axis=-1)
    mi = np.concatenate(loc_i, axis=-1)
    orig_shape = mv.shape[:-1]
    width = mv.shape[-1]
    fv = mv.reshape(-1, width)
    fi = mi.reshape(-1, width)
    rows = np.arange(fv.shape[0])[:, None]
    id_ord = np.argsort(fi, axis=-1, kind="stable")
    fv = fv[rows, id_ord]
    fi = fi[rows, id_ord]
    val_ord = np.argsort(-fv, axis=-1, kind="stable")[:, :topk]
    return fv[rows, val_ord].reshape(*orig_shape, topk), fi[rows, val_ord].reshape(*orig_shape, topk)


def exp_decay_pos_weights_np(k_slots: int, gamma: float = 7.0) -> np.ndarray:
    return np.exp(-np.arange(k_slots, dtype=np.float32) / float(gamma))


def dpace_weights_np(
    confidence: np.ndarray,
    *,
    alpha: float = 0.5,
    slot_mask: np.ndarray | None = None,
) -> np.ndarray:
    require(0.0 <= alpha <= 1.0, "alpha must be in [0, 1]")
    factor = (1.0 - alpha) * confidence.astype(np.float32) + alpha
    if slot_mask is not None:
        factor = np.where(slot_mask, factor, 1.0)
    prefix = np.cumprod(factor, axis=-1)
    if slot_mask is not None:
        prefix = np.where(slot_mask, prefix, 0.0)
    w = np.cumsum(prefix[..., ::-1], axis=-1)[..., ::-1]
    if slot_mask is not None:
        w = np.where(slot_mask, w, 0.0)
    return w.astype(np.float32)


def slot_confidence_np(
    student_logits: np.ndarray,
    labels: np.ndarray,
    *,
    vocab_to_shortlist: np.ndarray | None = None,
    shortlist_size: int = 0,
) -> np.ndarray:
    logp = _log_softmax(student_logits.astype(np.float32), axis=-1)
    b_idx = np.arange(labels.shape[0])[:, None]
    k_idx = np.arange(labels.shape[1])[None, :]
    if vocab_to_shortlist is None:
        return np.exp(logp[b_idx, k_idx, labels]).astype(np.float32)
    mapped = vocab_to_shortlist[labels]
    in_sl = mapped < shortlist_size
    safe = np.minimum(mapped, shortlist_size)
    raw = np.exp(logp[b_idx, k_idx, safe]).astype(np.float32)
    return np.where(in_sl, raw, 0.0).astype(np.float32)


def distill_kl_and_ce_loss_with_grad_np(
    student_logits: np.ndarray,
    labels: np.ndarray,
    *,
    teacher_ids: np.ndarray | None = None,
    teacher_logp: np.ndarray | None = None,
    vocab_to_shortlist: np.ndarray | None = None,
    shortlist_size: int = 0,
    slot_mask: np.ndarray | None = None,
    pos_weights: np.ndarray | None = None,
    alpha: float = 0.5,
    kl_weight: float = 0.7,
    ce_weight: float = 0.3,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact partition-pooled top-k KL + hard CE loss and exact dLoss/dLogits."""
    bsz, k_slots, c_vocab = student_logits.shape
    s = student_logits.astype(np.float32)
    conf = slot_confidence_np(s, labels, vocab_to_shortlist=vocab_to_shortlist, shortlist_size=shortlist_size)
    w = dpace_weights_np(conf, alpha=alpha, slot_mask=slot_mask)
    if pos_weights is not None:
        w = w * pos_weights.reshape(1, k_slots)
    if slot_mask is not None:
        w = np.where(slot_mask, w, 0.0)
    denom = np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-12)
    norm_w = (w / denom) / float(bsz)  # [B, K]

    logq = _log_softmax(s, axis=-1)
    q = np.exp(logq)
    dlogits = np.zeros_like(s, dtype=np.float32)
    total_loss = 0.0

    # 1. Exact hard CE term.
    if ce_weight > 0.0:
        targets = labels if vocab_to_shortlist is None else vocab_to_shortlist[labels]
        b_idx = np.arange(bsz)[:, None]
        k_idx = np.arange(k_slots)[None, :]
        ce_per = -logq[b_idx, k_idx, targets]
        total_loss += float(ce_weight * np.sum(norm_w * ce_per))
        grad_ce = q.copy()
        grad_ce[b_idx, k_idx, targets] -= 1.0
        dlogits += float(ce_weight) * norm_w[:, :, None] * grad_ce

    # 2. Exact partition-pooled captured top-k KL term (matches objective.py exactly).
    if kl_weight > 0.0:
        if teacher_ids is None or teacher_logp is None:
            raise ValueError("KL requires captured teacher_ids and teacher_logp")
        tk = teacher_ids.shape[2]
        p_raw = np.exp(teacher_logp.astype(np.float32))
        kl_per = np.zeros((bsz, k_slots), dtype=np.float32)
        grad_kl = np.zeros_like(s, dtype=np.float32)
        for b in range(bsz):
            for j in range(k_slots):
                if slot_mask is not None and not slot_mask[b, j]:
                    continue
                t_id = teacher_ids[b, j]
                p_row = p_raw[b, j]
                s_row = s[b, j]
                q_row = q[b, j]
                if vocab_to_shortlist is None:
                    mask_top = np.zeros(c_vocab, dtype=bool)
                    mask_top[t_id] = True
                    p_top = p_row[:tk]
                    p_tail = p_row[tk]
                    q_top = q_row[t_id]
                    q_tail = float(np.sum(q_row[~mask_top]))
                    # Exact KL on partition {t_id[0..tk-1], rest}.
                    kl_val = 0.0
                    for m in range(tk):
                        if p_top[m] > 0.0:
                            kl_val += float(p_top[m] * (math.log(max(float(p_top[m]), 1e-12)) - float(logq[b, j, t_id[m]])))
                    if p_tail > 0.0:
                        log_q_tail = float(np.log(max(q_tail, 1e-30)))
                        kl_val += float(p_tail * (math.log(max(float(p_tail), 1e-12)) - log_q_tail))
                    kl_per[b, j] = kl_val
                    # Exact gradient: dKL/ds_i = q_i - p_i for i in top-k; q_i - p_tail * (q_i / q_tail) for i in tail!
                    g_row = q_row.copy()
                    g_row[t_id] -= p_top
                    if q_tail > 1e-30:
                        g_row[~mask_top] -= p_tail * (q_row[~mask_top] / q_tail)
                    grad_kl[b, j] = g_row
                else:
                    mapped = vocab_to_shortlist[t_id]
                    in_mask = mapped < shortlist_size
                    in_bins = mapped[in_mask]
                    p_in = p_row[:tk][in_mask]
                    p_other = float(p_row[tk] + np.sum(p_row[:tk][~in_mask]))
                    mask_top = np.zeros(c_vocab, dtype=bool)
                    mask_top[in_bins] = True
                    q_other = float(np.sum(q_row[~mask_top]))
                    kl_val = 0.0
                    for idx_b, p_val in zip(in_bins, p_in):
                        if p_val > 0.0:
                            kl_val += float(p_val * (math.log(max(float(p_val), 1e-12)) - float(logq[b, j, idx_b])))
                    if p_other > 0.0:
                        kl_val += float(p_other * (math.log(max(float(p_other), 1e-12)) - math.log(max(q_other, 1e-30))))
                    kl_per[b, j] = kl_val
                    g_row = q_row.copy()
                    g_row[in_bins] -= p_in
                    if q_other > 1e-30:
                        g_row[~mask_top] -= p_other * (q_row[~mask_top] / q_other)
                    grad_kl[b, j] = g_row
        total_loss += float(kl_weight * np.sum(norm_w * kl_per))
        dlogits += float(kl_weight) * norm_w[:, :, None] * grad_kl

    return total_loss, dlogits, w


def distill_tv_hybrid_lk_loss_np(
    student_logits: np.ndarray,
    teacher_ids: np.ndarray,
    teacher_logp: np.ndarray,
    labels: np.ndarray,
    *,
    vocab_to_shortlist: np.ndarray | None = None,
    shortlist_size: int = 0,
    slot_mask: np.ndarray | None = None,
    pos_weights: np.ndarray | None = None,
    alpha: float = 0.5,
    pure_tv: bool = False,
) -> float:
    """Exact AngelSpec TV / Hybrid-LK loss matching haloflash2/objective.py."""
    bsz, k_slots, c_vocab = student_logits.shape
    s = student_logits.astype(np.float32)
    conf = slot_confidence_np(s, labels, vocab_to_shortlist=vocab_to_shortlist, shortlist_size=shortlist_size)
    w = dpace_weights_np(conf, alpha=alpha, slot_mask=slot_mask)
    if pos_weights is not None:
        w = w * pos_weights.reshape(1, k_slots)
    if slot_mask is not None:
        w = np.where(slot_mask, w, 0.0)
    denom = np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-12)
    norm_w = (w / denom) / float(bsz)
    p_raw = np.exp(teacher_logp.astype(np.float32))
    tk = teacher_ids.shape[2]
    per = np.zeros((bsz, k_slots), dtype=np.float32)
    for b in range(bsz):
        for j in range(k_slots):
            if slot_mask is not None and not slot_mask[b, j]:
                continue
            s_row = s[b, j]
            t_id = teacher_ids[b, j]
            p_row = p_raw[b, j]
            if vocab_to_shortlist is None:
                mask_top = np.zeros(c_vocab, dtype=bool)
                mask_top[t_id] = True
                other_s = s_row[~mask_top]
                other_lse = float(np.logaddexp.reduce(other_s)) if other_s.size > 0 else -np.inf
                pooled_s = np.concatenate([s_row[t_id], np.array([other_lse], dtype=np.float32)])
                p_pool = p_row
            else:
                mapped = vocab_to_shortlist[t_id]
                in_m = mapped < shortlist_size
                s_pad = np.concatenate([s_row, np.array([-np.inf], dtype=np.float32)])
                sc_idx = np.where(in_m, mapped, shortlist_size + 1)
                mask_rem = np.ones(shortlist_size + 1, dtype=bool)
                mask_rem[mapped[in_m]] = False
                rem_s = s_row[mask_rem]
                other_lse = float(np.logaddexp.reduce(rem_s)) if rem_s.size > 0 else -np.inf
                pooled_s = np.concatenate([s_pad[sc_idx], np.array([other_lse], dtype=np.float32)])
                p_in = np.where(in_m, p_row[:tk], 0.0)
                p_other = float(p_row[tk] + np.sum(np.where(in_m, 0.0, p_row[:tk])))
                p_pool = np.concatenate([p_in, np.array([p_other], dtype=np.float32)])

            logq = _log_softmax(pooled_s, axis=-1)
            q = np.exp(logq)
            tv = float(0.5 * np.sum(np.abs(p_pool - q)))
            if pure_tv:
                per[b, j] = tv
            else:
                act = p_pool > 0.0
                kl = float(
                    np.sum(np.where(act, p_pool * (np.log(np.maximum(p_pool, 1e-12)) - np.where(act, logq, 0.0)), 0.0))
                )
                lam = math.exp(-3.0 * max(0.0, min(1.0, 1.0 - tv)))
                per[b, j] = lam * kl + (1.0 - lam) * tv
    return float(np.sum(norm_w * per))


def verify_one_hot_exact_mc_np(
    target_probs_seq: np.ndarray,
    drafts: list[int],
    *,
    rng: np.random.Generator,
) -> tuple[list[int], int]:
    """Single Monte-Carlo exact OneHot verification draw (matches runtime_internal.hpp:verify_one_hot).

    target_probs_seq: [K + 1, V] exact target distribution rows p_T(. | prefix).
    Returns (emitted_tokens, committed_count) where 1 <= committed_count <= K + 1.
    """
    k_slots = len(drafts)
    emitted: list[int] = []
    for j in range(k_slots):
        p = target_probs_seq[j]
        cdf = np.cumsum(p, dtype=np.float64)
        cdf[-1] = 1.0
        draw = int(np.searchsorted(cdf, float(rng.random()), side="right"))
        draw = min(draw, p.shape[0] - 1)
        emitted.append(draw)
        if draw != drafts[j]:
            return emitted, j + 1
    # All K drafts matched -> draw bonus token from row K.
    p_bonus = target_probs_seq[k_slots]
    cdf = np.cumsum(p_bonus, dtype=np.float64)
    cdf[-1] = 1.0
    bonus = min(int(np.searchsorted(cdf, float(rng.random()), side="right")), p_bonus.shape[0] - 1)
    emitted.append(bonus)
    return emitted, k_slots + 1


def onehot_expected_tau_np(slot_accept_probs: list[float]) -> float:
    tau = 1.0
    surv = 1.0
    for p in slot_accept_probs:
        surv *= float(p)
        tau += surv
    return tau


class HaloFlash2NumPy:
    """Exact NumPy reference implementing HaloFlash-2 with 1-to-1 parameter parity to PyTorch."""

    def __init__(
        self,
        cfg: HaloFlash2Config,
        *,
        shortlist_ids: np.ndarray | None = None,
        seed: int = 20260410,
    ) -> None:
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        d = cfg.d_model
        L = cfg.n_layers
        B = cfg.block_size
        kv_d = cfg.kv_shared_dim
        out_v = cfg.out_vocab
        n_groups = cfg.conv_groups

        p: dict[str, np.ndarray] = {}
        p["tap_proj"] = rng.normal(0.0, 1.0 / math.sqrt(cfg.hidden_size), size=(cfg.n_target_taps, cfg.d_tap_bottleneck, cfg.hidden_size)).astype(np.float32)
        p["fc_fuse"] = rng.normal(0.0, 1.0 / math.sqrt(cfg.n_target_taps * cfg.d_tap_bottleneck), size=(d, cfg.n_target_taps * cfg.d_tap_bottleneck)).astype(np.float32)
        p["fc_norm"] = np.ones((d,), dtype=np.float32)
        p["depth_alpha"] = np.zeros((L, cfg.n_target_taps), dtype=np.float32)
        p["depth_norm"] = np.ones((L, d), dtype=np.float32)

        if not cfg.tie_embeddings:
            p["anchor_embed"] = rng.normal(0.0, 1.0 / math.sqrt(cfg.d_emb), size=(out_v, cfg.d_emb)).astype(np.float32)
        if cfg.d_emb != d:
            p["emb_proj"] = rng.normal(0.0, 1.0 / math.sqrt(cfg.d_emb), size=(d, cfg.d_emb)).astype(np.float32)
        p["slot_pos"] = rng.normal(0.0, 0.02, size=(B, d)).astype(np.float32)

        resid_scale = 1.0 / math.sqrt(2.0 * max(1, L))
        for i in range(L):
            pre = f"layers.{i}"
            p[f"{pre}.attn_norm"] = np.ones((d,), dtype=np.float32)
            p[f"{pre}.ffn_norm"] = np.ones((d,), dtype=np.float32)
            p[f"{pre}.q_proj"] = rng.normal(0.0, 1.0 / math.sqrt(d), size=(d, d)).astype(np.float32)
            p[f"{pre}.o_proj"] = rng.normal(0.0, resid_scale / math.sqrt(d), size=(d, d)).astype(np.float32)
            p[f"{pre}.block_kv_down"] = rng.normal(0.0, 1.0 / math.sqrt(d), size=(kv_d, d)).astype(np.float32)
            p[f"{pre}.kv_k_up"] = rng.normal(0.0, 1.0 / math.sqrt(kv_d), size=(d, kv_d)).astype(np.float32)
            p[f"{pre}.kv_v_up"] = rng.normal(0.0, 1.0 / math.sqrt(kv_d), size=(d, kv_d)).astype(np.float32)
            p[f"{pre}.gate_proj"] = rng.normal(0.0, 1.0 / math.sqrt(d), size=(cfg.d_ff, d)).astype(np.float32)
            p[f"{pre}.up_proj"] = rng.normal(0.0, 1.0 / math.sqrt(d), size=(cfg.d_ff, d)).astype(np.float32)
            p[f"{pre}.down_proj"] = rng.normal(0.0, resid_scale / math.sqrt(cfg.d_ff), size=(d, cfg.d_ff)).astype(np.float32)
            for cname in ("conv_pre_attn", "conv_post_attn", "conv_pre_ffn", "conv_post_ffn"):
                bw = np.zeros((2, d), dtype=np.float32)
                bw[0, :] = 1.0
                p[f"{pre}.{cname}.base_w"] = bw
                p[f"{pre}.{cname}.gate_proj"] = rng.normal(0.0, 1e-3 / math.sqrt(d), size=(2 * n_groups, d)).astype(np.float32)

        p["selector.w_a"] = rng.normal(0.0, 0.05 / math.sqrt(cfg.d_head), size=(cfg.selector_rank, cfg.d_head)).astype(np.float32)
        p["selector.w_b"] = rng.normal(0.0, 0.05 / math.sqrt(cfg.d_head), size=(cfg.selector_rank, cfg.d_head)).astype(np.float32)
        p["selector.w_h"] = rng.normal(0.0, 0.05 / math.sqrt(d), size=(cfg.selector_rank, d)).astype(np.float32)
        p["selector.b_h"] = np.zeros((cfg.selector_rank,), dtype=np.float32)

        p["final_norm"] = np.ones((d,), dtype=np.float32)
        if cfg.d_head != d:
            p["head_proj"] = rng.normal(0.0, 1.0 / math.sqrt(d), size=(cfg.d_head, d)).astype(np.float32)
        p["lm_head"] = rng.normal(0.0, 1.0 / math.sqrt(cfg.d_head), size=(out_v, cfg.d_head)).astype(np.float32)

        self.params = p
        self.shortlist_ids: np.ndarray | None = None
        self.vocab_to_shortlist: np.ndarray | None = None
        if cfg.vocab_mode == "shortlist32k":
            sl = (
                np.arange(cfg.shortlist_size, dtype=np.int32)
                if shortlist_ids is None
                else np.ascontiguousarray(shortlist_ids, dtype=np.int32)
            )
            require(sl.shape == (cfg.shortlist_size,), "shortlist_ids shape mismatch")
            self.shortlist_ids = sl
            lut = np.full((cfg.vocab_size,), cfg.shortlist_size, dtype=np.int64)
            lut[sl.astype(np.int64)] = np.arange(cfg.shortlist_size, dtype=np.int64)
            self.vocab_to_shortlist = lut
        else:
            require(shortlist_ids is None, "shortlist_ids must be None in zero-OOV modes")

    def parameter_count(self) -> int:
        return sum(int(v.size) for v in self.params.values())

    def _map_tokens(self, tokens: np.ndarray) -> np.ndarray:
        tok = tokens.astype(np.int64, copy=False)
        return self.vocab_to_shortlist[tok] if self.vocab_to_shortlist is not None else tok

    def _embed_input(self, tokens: np.ndarray) -> np.ndarray:
        idx = self._map_tokens(tokens)
        table = self.params["lm_head"] if self.cfg.tie_embeddings else self.params["anchor_embed"]
        emb = table[idx]
        if "emb_proj" in self.params:
            emb = np.matmul(emb, self.params["emb_proj"].T)
        return emb

    def _conv2(self, x: np.ndarray, prefix: str) -> tuple[np.ndarray, dict[str, Any]]:
        bsz, seq_len, d = x.shape
        gsize = self.cfg.conv_group_size
        ng = self.cfg.conv_groups
        bw = self.params[f"{prefix}.base_w"]
        gp = self.params[f"{prefix}.gate_proj"]
        deltas = np.matmul(x, gp.T).reshape(bsz, seq_len, 2, ng, 1)
        deltas = np.broadcast_to(deltas, (bsz, seq_len, 2, ng, gsize)).reshape(bsz, seq_len, 2, d)
        k0 = bw[0].reshape(1, 1, d) + deltas[:, :, 0, :]
        k1 = bw[1].reshape(1, 1, d) + deltas[:, :, 1, :]
        x_prev = np.zeros_like(x)
        if seq_len > 1:
            x_prev[:, 1:, :] = x[:, :-1, :]
        y = k0 * x + k1 * x_prev
        return y, {"x": x, "x_prev": x_prev, "k0": k0, "k1": k1}

    def _conv2_backward(self, dy: np.ndarray, cache: dict[str, Any], prefix: str, grads: dict[str, np.ndarray]) -> np.ndarray:
        bsz, seq_len, d = dy.shape
        gsize = self.cfg.conv_group_size
        ng = self.cfg.conv_groups
        x, x_prev, k0, k1 = cache["x"], cache["x_prev"], cache["k0"], cache["k1"]
        dk0 = dy * x
        dk1 = dy * x_prev
        grads[f"{prefix}.base_w"][0] += np.sum(dk0, axis=(0, 1))
        grads[f"{prefix}.base_w"][1] += np.sum(dk1, axis=(0, 1))
        dg0 = np.sum(dk0.reshape(bsz, seq_len, ng, gsize), axis=-1)
        dg1 = np.sum(dk1.reshape(bsz, seq_len, ng, gsize), axis=-1)
        dg = np.stack([dg0, dg1], axis=2).reshape(bsz, seq_len, 2 * ng)
        grads[f"{prefix}.gate_proj"] += np.einsum("bsg,bsd->gd", dg, x)
        dx = dy * k0 + np.matmul(dg, self.params[f"{prefix}.gate_proj"])
        if seq_len > 1:
            dx[:, :-1, :] += (dy * k1)[:, 1:, :]
        return dx

    def forward_with_cache(
        self,
        taps: np.ndarray,
        anchor_token: np.ndarray,
        shared_kv: np.ndarray,
        shared_mask: np.ndarray,
        *,
        prev_tokens: np.ndarray | None = None,
        use_tp3_sharded_topk: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Full exact forward pass with intermediate activations saved for exact reverse-mode backprop."""
        p = self.params
        cfg = self.cfg
        bsz = taps.shape[0]
        L = cfg.n_layers
        d = cfg.d_model
        nh = cfg.n_heads
        hd = cfg.head_dim
        k_shared = cfg.k_shared_pos

        # 1. Four-tap conditioning.
        t_unit, t_inv = _rms_norm(taps, None)
        z_taps = np.einsum("bth,trh->btr", t_unit, p["tap_proj"])  # [B, 4, r_tap]
        z_flat = z_taps.reshape(bsz, -1)
        fc_pre = np.matmul(z_flat, p["fc_fuse"].T)
        c_base, c_inv = _rms_norm(fc_pre, p["fc_norm"])

        layer_conds: list[np.ndarray] = []
        cond_caches: list[dict[str, Any]] = []
        for i in range(L):
            scaled = z_taps * p["depth_alpha"][i].reshape(1, cfg.n_target_taps, 1)
            delta = np.matmul(scaled.reshape(bsz, -1), p["fc_fuse"].T)
            g_pre = c_base + delta
            g_i, g_inv = _rms_norm(g_pre, p["depth_norm"][i])
            layer_conds.append(g_i)
            cond_caches.append({"scaled": scaled, "g_pre": g_pre, "g_inv": g_inv})

        # 2. Block embeddings: row 0 = anchor emb + slot_pos[0] + c_base; rows 1..K = slot_pos[1..K] + c_base.
        anchor_idx = self._map_tokens(anchor_token)
        emb_table = p["lm_head"] if cfg.tie_embeddings else p["anchor_embed"]
        anchor_raw = emb_table[anchor_idx]
        anchor_emb = np.matmul(anchor_raw, p["emb_proj"].T) if "emb_proj" in p else anchor_raw
        x = c_base[:, None, :] + p["slot_pos"][None, :, :]
        x = x.copy()
        x[:, 0, :] += anchor_emb

        layer_caches: list[dict[str, Any]] = []
        for i in range(L):
            pre = f"layers.{i}"
            x_in = x
            h_in = x_in + layer_conds[i][:, None, :]
            an_out, an_inv = _rms_norm(h_in, p[f"{pre}.attn_norm"])
            u, c_pre_a = self._conv2(an_out, f"{pre}.conv_pre_attn")

            blk_kv = np.matmul(u, p[f"{pre}.block_kv_down"].T)
            skv_i = shared_kv[:, i].astype(np.float32, copy=False)
            kv_lat = np.concatenate([skv_i, blk_kv], axis=1)  # [B, k_shared + B_blk, kv_d]
            seq_len = x_in.shape[1]
            tot_kv = k_shared + seq_len

            q = np.matmul(u, p[f"{pre}.q_proj"].T).reshape(bsz, seq_len, nh, hd).transpose(0, 2, 1, 3)
            k = np.matmul(kv_lat, p[f"{pre}.kv_k_up"].T).reshape(bsz, tot_kv, nh, hd).transpose(0, 2, 1, 3)
            v = np.matmul(kv_lat, p[f"{pre}.kv_v_up"].T).reshape(bsz, tot_kv, nh, hd).transpose(0, 2, 1, 3)

            scale = hd**-0.5
            scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * scale
            invalid = ~shared_mask[:, i]  # [B, k_shared]
            scores[:, :, :, :k_shared] = np.where(invalid[:, None, None, :], -1e9, scores[:, :, :, :k_shared])
            probs = _softmax(scores, axis=-1)
            probs[:, :, :, :k_shared] = np.where(invalid[:, None, None, :], 0.0, probs[:, :, :, :k_shared])
            ctx = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(bsz, seq_len, d)
            o_raw = np.matmul(ctx, p[f"{pre}.o_proj"].T)
            attn_out, c_post_a = self._conv2(o_raw, f"{pre}.conv_post_attn")
            x_mid = x_in + attn_out

            fn_out, fn_inv = _rms_norm(x_mid, p[f"{pre}.ffn_norm"])
            f_in, c_pre_f = self._conv2(fn_out, f"{pre}.conv_pre_ffn")
            g_lin = np.matmul(f_in, p[f"{pre}.gate_proj"].T)
            g_act = _silu(g_lin)
            up_lin = np.matmul(f_in, p[f"{pre}.up_proj"].T)
            swiglu = g_act * up_lin
            down_raw = np.matmul(swiglu, p[f"{pre}.down_proj"].T)
            ffn_out, c_post_f = self._conv2(down_raw, f"{pre}.conv_post_ffn")
            x = x_mid + ffn_out

            layer_caches.append(
                {
                    "h_in": h_in,
                    "an_inv": an_inv,
                    "c_pre_a": c_pre_a,
                    "u": u,
                    "kv_lat": kv_lat,
                    "q": q,
                    "k": k,
                    "v": v,
                    "probs": probs,
                    "ctx": ctx,
                    "c_post_a": c_post_a,
                    "x_mid": x_mid,
                    "fn_inv": fn_inv,
                    "c_pre_f": c_pre_f,
                    "f_in": f_in,
                    "g_lin": g_lin,
                    "g_act": g_act,
                    "up_lin": up_lin,
                    "swiglu": swiglu,
                    "c_post_f": c_post_f,
                }
            )

        h_draft_raw = x[:, 1:, :]
        h_draft, final_inv = _rms_norm(h_draft_raw, p["final_norm"])
        z_head = np.matmul(h_draft, p["head_proj"].T) if "head_proj" in p else h_draft
        unary_logits = np.matmul(z_head, p["lm_head"].T)

        valid_v = cfg.valid_vocab
        m_cand = cfg.selector_topk
        if use_tp3_sharded_topk and cfg.vocab_mode == "full_tp3":
            top_vals, cand_global = tp3_sharded_topk_np(z_head, p["lm_head"], m_cand, tp_ranks=cfg.tp_ranks)
            cand_local = cand_global
        else:
            top_vals, cand_local = deterministic_topk_np(unary_logits[..., :valid_v], m_cand, id_offset=0)
            cand_global = (
                self.shortlist_ids[cand_local].astype(np.int64)
                if self.shortlist_ids is not None
                else cand_local
            )

        out: dict[str, Any] = {
            "logits": unary_logits,
            "h_draft": h_draft,
            "z_head": z_head,
            "cand_local_ids": cand_local,
            "cand_global_ids": cand_global,
            "cand_unary_logits": top_vals,
        }
        sel_cache: dict[str, Any] | None = None
        if prev_tokens is not None:
            prev_idx = self._map_tokens(prev_tokens)
            prev_vecs = p["lm_head"][prev_idx]  # [B, K, d_head]
            cand_vecs = p["lm_head"][cand_local]  # [B, K, M, d_head]
            a_vecs = np.matmul(prev_vecs, p["selector.w_a"].T)  # [B, K, r]
            b_vecs = np.matmul(cand_vecs, p["selector.w_b"].T)  # [B, K, M, r]
            h_vecs = np.matmul(h_draft, p["selector.w_h"].T) + p["selector.b_h"].reshape(1, 1, -1)
            ah = a_vecs * h_vecs
            pair = np.einsum("bkr,bkmr->bkm", ah, b_vecs) * (cfg.selector_rank**-0.5)
            out["selector_logits"] = top_vals + pair
            sel_cache = {
                "prev_idx": prev_idx,
                "cand_local": cand_local,
                "prev_vecs": prev_vecs,
                "cand_vecs": cand_vecs,
                "a_vecs": a_vecs,
                "b_vecs": b_vecs,
                "h_vecs": h_vecs,
            }

        cache = {
            "taps": taps,
            "t_unit": t_unit,
            "t_inv": t_inv,
            "z_taps": z_taps,
            "fc_pre": fc_pre,
            "c_inv": c_inv,
            "c_base": c_base,
            "cond_caches": cond_caches,
            "anchor_idx": anchor_idx,
            "anchor_raw": anchor_raw,
            "layer_caches": layer_caches,
            "h_draft_raw": h_draft_raw,
            "final_inv": final_inv,
            "h_draft": h_draft,
            "z_head": z_head,
            "sel_cache": sel_cache,
        }
        return out, cache

    def backward(
        self,
        dlogits: np.ndarray,
        cache: dict[str, Any],
        *,
        dsel_logits: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Exact reverse-mode gradient for every parameter of HaloFlash2NumPy."""
        p = self.params
        cfg = self.cfg
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        bsz, k_slots, _ = dlogits.shape
        d = cfg.d_model
        L = cfg.n_layers
        nh = cfg.n_heads
        hd = cfg.head_dim
        k_shared = cfg.k_shared_pos

        # 5. Head backward (including unary top-M scores flowing into selector_logits).
        dlogits_tot = dlogits.astype(np.float32, copy=True)
        sel_cache = cache["sel_cache"]
        if dsel_logits is not None and sel_cache is not None:
            b_grid = np.arange(bsz)[:, None, None]
            k_grid = np.arange(k_slots)[None, :, None]
            np.add.at(dlogits_tot, (b_grid, k_grid, sel_cache["cand_local"]), dsel_logits)

        z_head = cache["z_head"]
        h_draft = cache["h_draft"]
        grads["lm_head"] += np.einsum("bkv,bkd->vd", dlogits_tot, z_head)
        dz_head = np.matmul(dlogits_tot, p["lm_head"])
        if "head_proj" in p:
            grads["head_proj"] += np.einsum("bkh,bkd->hd", dz_head, h_draft)
            dh_draft = np.matmul(dz_head, p["head_proj"])
        else:
            dh_draft = dz_head

        # 4. Selector bilinear term backward (exact through W_A, W_B, W_H, b_H, h_draft, and lm_head).
        if dsel_logits is not None and sel_cache is not None:
            scale_r = cfg.selector_rank**-0.5
            dpair = dsel_logits * scale_r  # [B, K, M]
            a_vecs = sel_cache["a_vecs"]
            b_vecs = sel_cache["b_vecs"]
            h_vecs = sel_cache["h_vecs"]
            ah = a_vecs * h_vecs
            dah = np.einsum("bkm,bkmr->bkr", dpair, b_vecs)
            db_vecs = np.einsum("bkm,bkr->bkmr", dpair, ah)
            da_vecs = dah * h_vecs
            dh_vecs = dah * a_vecs
            grads["selector.w_a"] += np.einsum("bkr,bkd->rd", da_vecs, sel_cache["prev_vecs"])
            grads["selector.w_b"] += np.einsum("bkmr,bkmd->rd", db_vecs, sel_cache["cand_vecs"])
            grads["selector.w_h"] += np.einsum("bkr,bkd->rd", dh_vecs, h_draft)
            grads["selector.b_h"] += np.sum(dh_vecs, axis=(0, 1))
            dh_draft += np.matmul(dh_vecs, p["selector.w_h"])
            dprev_vecs = np.matmul(da_vecs, p["selector.w_a"])
            dcand_vecs = np.matmul(db_vecs, p["selector.w_b"])
            np.add.at(grads["lm_head"], sel_cache["prev_idx"], dprev_vecs)
            np.add.at(grads["lm_head"], sel_cache["cand_local"], dcand_vecs)

        dh_raw, dfn = _rms_norm_backward(dh_draft, cache["h_draft_raw"], p["final_norm"], cache["final_inv"])
        assert dfn is not None
        grads["final_norm"] += dfn

        dx = np.zeros((bsz, cfg.block_size, d), dtype=np.float32)
        dx[:, 1:, :] = dh_raw

        # 3. Four DFlash-2 layers backward.
        dconds: list[np.ndarray] = [np.zeros((bsz, d), dtype=np.float32) for _ in range(L)]
        for i in range(L - 1, -1, -1):
            pre = f"layers.{i}"
            lc = cache["layer_caches"][i]
            seq_len = dx.shape[1]
            tot_kv = k_shared + seq_len

            # Post-FFN conv + SwiGLU FFN backward.
            ddown = self._conv2_backward(dx, lc["c_post_f"], f"{pre}.conv_post_ffn", grads)
            grads[f"{pre}.down_proj"] += np.einsum("bsd,bsf->df", ddown, lc["swiglu"])
            dswiglu = np.matmul(ddown, p[f"{pre}.down_proj"])
            dup = dswiglu * lc["g_act"]
            dg_act = dswiglu * lc["up_lin"]
            sig = 1.0 / (1.0 + np.exp(-np.clip(lc["g_lin"], -40.0, 40.0)))
            dg_lin = dg_act * (sig * (1.0 + lc["g_lin"] * (1.0 - sig)))
            grads[f"{pre}.up_proj"] += np.einsum("bsf,bsd->fd", dup, lc["f_in"])
            grads[f"{pre}.gate_proj"] += np.einsum("bsf,bsd->fd", dg_lin, lc["f_in"])
            df_in = np.matmul(dup, p[f"{pre}.up_proj"]) + np.matmul(dg_lin, p[f"{pre}.gate_proj"])
            dfn_out = self._conv2_backward(df_in, lc["c_pre_f"], f"{pre}.conv_pre_ffn", grads)
            dx_mid_add, dffn_w = _rms_norm_backward(dfn_out, lc["x_mid"], p[f"{pre}.ffn_norm"], lc["fn_inv"])
            assert dffn_w is not None
            grads[f"{pre}.ffn_norm"] += dffn_w
            dx_mid = dx + dx_mid_add

            # Post-attn conv + non-causal block attention backward.
            do_raw = self._conv2_backward(dx_mid, lc["c_post_a"], f"{pre}.conv_post_attn", grads)
            grads[f"{pre}.o_proj"] += np.einsum("bsd,bsc->dc", do_raw, lc["ctx"])
            dctx = np.matmul(do_raw, p[f"{pre}.o_proj"]).reshape(bsz, seq_len, nh, hd).transpose(0, 2, 1, 3)

            probs, q, k, v = lc["probs"], lc["q"], lc["k"], lc["v"]
            dprobs = np.matmul(dctx, v.transpose(0, 1, 3, 2))
            dv = np.matmul(probs.transpose(0, 1, 3, 2), dctx)
            dot_p = np.sum(dprobs * probs, axis=-1, keepdims=True)
            dscores = probs * (dprobs - dot_p) * (hd**-0.5)
            dq = np.matmul(dscores, k)
            dk = np.matmul(dscores.transpose(0, 1, 3, 2), q)

            dq_flat = dq.transpose(0, 2, 1, 3).reshape(bsz, seq_len, d)
            dk_flat = dk.transpose(0, 2, 1, 3).reshape(bsz, tot_kv, d)
            dv_flat = dv.transpose(0, 2, 1, 3).reshape(bsz, tot_kv, d)

            grads[f"{pre}.q_proj"] += np.einsum("bsd,bse->de", dq_flat, lc["u"])
            du = np.matmul(dq_flat, p[f"{pre}.q_proj"])

            grads[f"{pre}.kv_k_up"] += np.einsum("btd,btk->dk", dk_flat, lc["kv_lat"])
            grads[f"{pre}.kv_v_up"] += np.einsum("btd,btk->dk", dv_flat, lc["kv_lat"])
            dkv_lat = np.matmul(dk_flat, p[f"{pre}.kv_k_up"]) + np.matmul(dv_flat, p[f"{pre}.kv_v_up"])
            dblk_kv = dkv_lat[:, k_shared:, :]
            grads[f"{pre}.block_kv_down"] += np.einsum("bsk,bsd->kd", dblk_kv, lc["u"])
            du += np.matmul(dblk_kv, p[f"{pre}.block_kv_down"])

            dan_out = self._conv2_backward(du, lc["c_pre_a"], f"{pre}.conv_pre_attn", grads)
            dh_in, dat_w = _rms_norm_backward(dan_out, lc["h_in"], p[f"{pre}.attn_norm"], lc["an_inv"])
            assert dat_w is not None
            grads[f"{pre}.attn_norm"] += dat_w
            dx = dx_mid + dh_in
            dconds[i] = np.sum(dh_in, axis=1)

        # 2. Input slot_pos + anchor embedding backward.
        grads["slot_pos"] += np.sum(dx, axis=0)
        dc_base = np.sum(dx, axis=1)
        danchor_emb = dx[:, 0, :]
        if "emb_proj" in p:
            grads["emb_proj"] += np.einsum("bd,be->de", danchor_emb, cache["anchor_raw"])
            danchor_raw = np.matmul(danchor_emb, p["emb_proj"])
        else:
            danchor_raw = danchor_emb
        emb_key = "lm_head" if cfg.tie_embeddings else "anchor_embed"
        np.add.at(grads[emb_key], cache["anchor_idx"], danchor_raw)

        # 1. Four-tap depth-gated conditioning backward.
        z_taps = cache["z_taps"]
        dz_taps = np.zeros_like(z_taps)
        for i in range(L):
            cc = cache["cond_caches"][i]
            dg_pre, ddn = _rms_norm_backward(dconds[i], cc["g_pre"], p["depth_norm"][i], cc["g_inv"])
            assert ddn is not None
            grads["depth_norm"][i] += ddn
            dc_base += dg_pre
            scaled_flat = cc["scaled"].reshape(bsz, -1)
            grads["fc_fuse"] += np.einsum("bd,bf->df", dg_pre, scaled_flat)
            dscaled = np.matmul(dg_pre, p["fc_fuse"]).reshape(bsz, cfg.n_target_taps, cfg.d_tap_bottleneck)
            grads["depth_alpha"][i] += np.sum(dscaled * z_taps, axis=(0, 2))
            dz_taps += dscaled * p["depth_alpha"][i].reshape(1, cfg.n_target_taps, 1)

        dfc_pre, dfn_c = _rms_norm_backward(dc_base, cache["fc_pre"], p["fc_norm"], cache["c_inv"])
        assert dfn_c is not None
        grads["fc_norm"] += dfn_c
        grads["fc_fuse"] += np.einsum("bd,bf->df", dfc_pre, z_taps.reshape(bsz, -1))
        dz_taps += np.matmul(dfc_pre, p["fc_fuse"]).reshape(bsz, cfg.n_target_taps, cfg.d_tap_bottleneck)
        grads["tap_proj"] += np.einsum("btr,bth->trh", dz_taps, cache["t_unit"])
        return grads

    def propose_deterministic(
        self,
        taps: np.ndarray,
        anchor_token: np.ndarray,
        shared_kv: np.ndarray,
        shared_mask: np.ndarray,
        *,
        use_selector: bool = True,
        use_tp3_sharded_topk: bool | None = None,
        selector_mode: str | None = None,
    ) -> dict[str, np.ndarray]:
        sharded = (self.cfg.vocab_mode == "full_tp3") if use_tp3_sharded_topk is None else use_tp3_sharded_topk
        sel_mode = self.cfg.selector_mode if selector_mode is None else selector_mode
        out, _ = self.forward_with_cache(
            taps, anchor_token, shared_kv, shared_mask, use_tp3_sharded_topk=sharded
        )
        cand_local = out["cand_local_ids"]
        cand_global = out["cand_global_ids"]
        top_vals = out["cand_unary_logits"]
        h_draft = out["h_draft"]
        unary_proposals = cand_global[:, :, 0]
        if not use_selector:
            return {"proposals": unary_proposals, "unary_proposals": unary_proposals, "cand_global_ids": cand_global}

        p = self.params
        cfg = self.cfg
        bsz = taps.shape[0]
        k_slots = cfg.k_slots
        m_cand = cfg.selector_topk
        scale_r = cfg.selector_rank**-0.5

        anchor_vec = p["lm_head"][self._map_tokens(anchor_token)]  # [B, d_head]
        cand_vecs = p["lm_head"][cand_local]  # [B, K, M, d_head]

        # Slot 0 scores [B, M].
        a0 = np.matmul(anchor_vec, p["selector.w_a"].T)
        b0 = np.matmul(cand_vecs[:, 0], p["selector.w_b"].T)
        h0 = np.matmul(h_draft[:, 0], p["selector.w_h"].T) + p["selector.b_h"]
        slot0_scores = top_vals[:, 0] + np.einsum("br,bmr->bm", a0 * h0, b0) * scale_r

        # All (K-1) * M * M adjacent pairs in one parallel pass.
        pair_scores = None
        if k_slots > 1:
            ap = np.matmul(cand_vecs[:, :-1], p["selector.w_a"].T)
            bc = np.matmul(cand_vecs[:, 1:], p["selector.w_b"].T)
            hc = np.matmul(h_draft[:, 1:], p["selector.w_h"].T) + p["selector.b_h"].reshape(1, 1, -1)
            pair_scores = top_vals[:, 1:, None, :] + np.einsum("bkar,bkcr->bkac", ap * hc[:, :, None, :], bc) * scale_r

        def pick_best(scores_row: np.ndarray, ids_row: np.ndarray) -> np.ndarray:
            rows = np.arange(scores_row.shape[0])[:, None]
            id_ord = np.argsort(ids_row, axis=-1, kind="stable")
            s_ord = scores_row[rows, id_ord]
            best_pos = np.argmax(s_ord, axis=-1)
            return id_ord[np.arange(scores_row.shape[0]), best_pos]

        if sel_mode == "deterministic_onehot_greedy" or k_slots == 1:
            chosen_local = np.zeros((bsz, k_slots), dtype=np.int64)
            chosen_local[:, 0] = pick_best(slot0_scores, cand_global[:, 0])
            b_idx = np.arange(bsz)
            for t in range(1, k_slots):
                assert pair_scores is not None
                step_s = pair_scores[b_idx, t - 1, chosen_local[:, t - 1], :]
                chosen_local[:, t] = pick_best(step_s, cand_global[:, t])
        elif sel_mode == "deterministic_onehot_viterbi":
            assert pair_scores is not None
            dp = slot0_scores.copy()
            backptr = np.zeros((bsz, k_slots - 1, m_cand), dtype=np.int64)
            b_idx = np.arange(bsz)
            for t in range(1, k_slots):
                total = dp[:, :, None] + pair_scores[:, t - 1, :, :]  # [B, M_prev, M_cur]
                id_ord = np.argsort(cand_global[:, t - 1], axis=-1, kind="stable")
                total_ord = np.take_along_axis(total, id_ord[:, :, None], axis=1)
                best_ord = np.argmax(total_ord, axis=1)  # [B, M_cur]
                backptr[:, t - 1, :] = np.take_along_axis(id_ord, best_ord, axis=1)
                dp = np.take_along_axis(total_ord, best_ord[:, None, :], axis=1)[:, 0, :]
            chosen_local = np.zeros((bsz, k_slots), dtype=np.int64)
            chosen_local[:, k_slots - 1] = pick_best(dp, cand_global[:, k_slots - 1])
            for t in range(k_slots - 2, -1, -1):
                chosen_local[:, t] = backptr[b_idx, t, chosen_local[:, t + 1]]
        else:
            raise ValueError(f"unsupported selector_mode {sel_mode!r}")

        chosen_global = np.take_along_axis(cand_global, chosen_local[:, :, None], axis=2)[:, :, 0]
        return {
            "proposals": chosen_global,
            "unary_proposals": unary_proposals,
            "cand_global_ids": cand_global,
            "chosen_local": chosen_local,
        }

    def propose_for_anchor(
        self,
        trace: Trace2Data,
        anchor: int,
        *,
        use_selector: bool = True,
        use_tp3_sharded_topk: bool | None = None,
    ) -> list[int]:
        inp = trace.causal_anchor_inputs(anchor)
        res = self.propose_deterministic(
            inp["taps"][None, :, :],
            np.array([inp["anchor_token"]], dtype=np.int64),
            inp["shared_kv"][None, :, :, :],
            inp["shared_mask"][None, :, :],
            use_selector=use_selector,
            use_tp3_sharded_topk=use_tp3_sharded_topk,
        )
        return res["proposals"][0].tolist()

    def save_checkpoint(self, dest_dir: Path | str, *, export_dtype: str = "bf16") -> dict[str, Any]:
        dest = Path(dest_dir).resolve()
        require(not dest.exists(), f"refusing to overwrite {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, RawTensor] = {}
        for name, arr in self.params.items():
            if is_fp32_export_param(name) or export_dtype == "fp32":
                tensors[name] = RawTensor("F32", arr.shape, arr.astype(np.float32))
            else:
                tensors[name] = RawTensor("BF16", arr.shape, fp32_to_bf16_u16(arr))
        if self.shortlist_ids is not None:
            tensors["shortlist_ids"] = RawTensor("I32", self.shortlist_ids.shape, self.shortlist_ids)

        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".hf2-np-ckpt-") as tmp:
            os.chmod(tmp, 0o700)
            stage = Path(tmp) / "ready"
            stage.mkdir(mode=0o700)
            cfg_p = stage / "config.json"
            wt_p = stage / "model.safetensors"
            meta_p = stage / "checkpoint.json"
            write_json_atomic_file(cfg_p, self.cfg.to_dict())
            w_bytes = write_safetensors(
                wt_p,
                tensors,
                metadata={
                    "format": "pt",
                    "arch_version": self.cfg.arch_version,
                    "export_dtype": export_dtype,
                    "vocab_mode": self.cfg.vocab_mode,
                },
            )
            manifest = {
                "arch_version": self.cfg.arch_version,
                "export_dtype": export_dtype,
                "vocab_mode": self.cfg.vocab_mode,
                "total_params": self.parameter_count(),
                "tensor_count": len(tensors),
                "model_safetensors_bytes": w_bytes,
                "sha256": {
                    "config.json": sha256_file(cfg_p),
                    "model.safetensors": sha256_file(wt_p),
                },
            }
            write_json_atomic_file(meta_p, manifest)
            stage.rename(dest)
        return manifest

    @classmethod
    def load_checkpoint(cls, ckpt_dir: Path | str) -> tuple[HaloFlash2NumPy, dict[str, Any]]:
        src = Path(ckpt_dir).resolve()
        manifest = json.loads((src / "checkpoint.json").read_text(encoding="utf-8"))
        require(manifest.get("arch_version") == ARCH_VERSION, "arch_version mismatch")
        require(sha256_file(src / "config.json") == manifest["sha256"]["config.json"], "config sha mismatch")
        require(sha256_file(src / "model.safetensors") == manifest["sha256"]["model.safetensors"], "weights sha mismatch")
        cfg = HaloFlash2Config.from_dict(json.loads((src / "config.json").read_text(encoding="utf-8")))
        raw_tensors, _ = read_safetensors(src / "model.safetensors")
        sl = raw_tensors.pop("shortlist_ids").data if cfg.vocab_mode == "shortlist32k" else None
        model = cls(cfg, shortlist_ids=sl, seed=1)
        require(set(raw_tensors.keys()) == set(model.params.keys()), "checkpoint tensor keys mismatch")
        for name in model.params:
            rt = raw_tensors[name]
            require(rt.shape == model.params[name].shape, f"shape mismatch for {name}")
            model.params[name] = rt.as_fp32()
        return model, manifest


class SyntheticYocoTargetLM:
    """Bounded 4-layer causal synthetic target LM producing real 4-tap + Layer-20 KV + 4-stage DF2TRC2 traces.

    Provides genuine multi-token bigram/long-range structure and rare long-tail tokens so
    zero-OOV (Tied384 / TP3Head768) vs Shortlist32K and selector ablations test real behavior.
    """

    def __init__(
        self,
        *,
        vocab_size: int = 96,
        hidden_size: int = 32,
        kv_shared_dim: int = 16,
        k_window: int = 8,
        k_index_topk: int = 16,
        seed: int = 7777,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.kv_shared_dim = kv_shared_dim
        self.k_window = k_window
        self.k_index_topk = k_index_topk
        rng = np.random.default_rng(seed)
        r = min(16, hidden_size // 2)
        u = rng.normal(0.0, 1.0, size=(vocab_size, r)).astype(np.float32)
        v_q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(hidden_size, r)).astype(np.float32))
        self.w_emb = (u @ v_q.T * 0.6 + rng.normal(0.0, 0.12, size=(vocab_size, hidden_size))).astype(np.float32)
        self.w_head = (u @ v_q.T * 0.6 + rng.normal(0.0, 0.12, size=(vocab_size, hidden_size))).astype(np.float32)
        self.w_kv20 = rng.normal(0.0, 1.0 / math.sqrt(hidden_size), size=(kv_shared_dim, hidden_size)).astype(np.float32)
        self.w_win = rng.normal(0.0, 1.0 / math.sqrt(hidden_size), size=(N_STAGES, kv_shared_dim, hidden_size)).astype(np.float32)
        # 4 deterministic causal tap layers + structured bigram transition bias for learnable multi-step chains.
        self.w_layers = [
            rng.normal(0.0, 0.35 / math.sqrt(hidden_size), size=(hidden_size, hidden_size)).astype(np.float32)
            for _ in range(N_TAPS)
        ]
        # Structured next-token table with rare long-tail tokens (indices >= 48) for zero-OOV testing.
        self.next_map = np.zeros(vocab_size, dtype=np.int64)
        for t in range(vocab_size):
            if t < 3:
                self.next_map[t] = 3
            elif t % 5 == 0 and t < vocab_size - 16:
                self.next_map[t] = (t + 47) % (vocab_size - 3) + 3  # jump into long-tail token
            else:
                self.next_map[t] = ((t * 7 + 5) % (vocab_size - 3)) + 3

    def _forward_all(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_len = ids.shape[0]
        x = self.w_emb[ids].copy()
        taps = np.zeros((N_TAPS, t_len, self.hidden_size), dtype=np.float32)
        for li in range(N_TAPS):
            # Causal exponential moving context + residual MLP.
            ctx = np.zeros_like(x)
            acc = np.zeros(self.hidden_size, dtype=np.float32)
            decay = 0.55 + 0.1 * li
            for pos in range(t_len):
                acc = decay * acc + (1.0 - decay) * x[pos]
                ctx[pos] = acc
            x = x + np.tanh(ctx @ self.w_layers[li].T)
            taps[li], _ = _rms_norm(x, None)

        kv20 = taps[2] @ self.w_kv20.T
        wins = np.einsum("th,skh->stk", taps[3], self.w_win)
        logits = (taps[3] @ self.w_head.T) * 1.2
        # Add structured transition signal so a real multi-step pattern exists across K slots.
        for pos in range(t_len):
            cur = int(ids[pos])
            nxt = int(self.next_map[cur])
            alt = ((nxt + 3) % (self.vocab_size - 3)) + 3
            logits[pos, nxt] += 4.2
            logits[pos, alt] += 1.6
        return taps, kv20, wins, logits

    def generate_trace(
        self,
        *,
        prompt_tokens: list[int],
        gen_len: int,
        teacher_k: int = 16,
        split: str = "train",
        category: str = "coding",
        trace_id: str = "syn",
        full: bool = False,
    ) -> Trace2Data:
        p = len(prompt_tokens)
        ids = list(prompt_tokens)
        for _ in range(gen_len):
            _, _, _, lg = self._forward_all(np.array(ids, dtype=np.int64))
            top2 = np.argsort(-lg[-1], kind="stable")[:2]
            pick = int(top2[0]) if int(top2[0]) != 1 else int(top2[1])
            ids.append(pick)
        tokens = np.array(ids, dtype=np.int64)
        n = int(tokens.shape[0])
        c = n - p + 1
        taps_all, kv20_all, wins_all, lg_all = self._forward_all(tokens)
        taps_store = taps_all if full else taps_all[:, p - 1 :, :]
        win_origin = max(p - self.k_window, 0)
        wins_store = wins_all[:, win_origin:, :]

        # Real causal top-k picks scored by dot product with Layer-20 KV keys.
        picks = np.full((N_STAGES, c, self.k_index_topk), -1, dtype=np.int32)
        for idx_c in range(c):
            t_lim = p + idx_c
            cnt = min(t_lim, self.k_index_topk)
            for st in range(N_STAGES):
                if t_lim <= self.k_index_topk:
                    picks[st, idx_c, :cnt] = np.arange(cnt, dtype=np.int32)
                else:
                    q_vec = wins_all[st, t_lim - 1]
                    sc = kv20_all[:t_lim] @ q_vec
                    top_p = np.argsort(-sc, kind="stable")[:cnt].astype(np.int32)
                    picks[st, idx_c, :cnt] = top_p

        logp_all = _log_softmax(lg_all, axis=-1)
        top_vals, top_idx = deterministic_topk_np(logp_all, teacher_k)
        top_mass = np.minimum(np.sum(np.exp(top_vals.astype(np.float64)), axis=-1, keepdims=True), 1.0 - 1e-7)
        tail_logp = np.log(1.0 - top_mass).astype(np.float32)

        trace = Trace2Data(
            prompt=p,
            tokens=tokens,
            taps_bf16=fp32_to_bf16_u16(taps_store),
            global_kv_bf16=fp32_to_bf16_u16(kv20_all),
            windows_bf16=fp32_to_bf16_u16(wins_store),
            picks=picks,
            teacher_ids=top_idx.astype(np.int64),
            teacher_logp=np.concatenate([top_vals.astype(np.float32), tail_logp], axis=-1),
            teacher_full_logits=lg_all.astype(np.float32),
            full=full,
            synthetic=True,
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            kv_shared_dim=self.kv_shared_dim,
            k_window=self.k_window,
            k_index_topk=self.k_index_topk,
            category=category,
            split=split,
            trace_id=trace_id,
        )
        trace.validate(allow_tiny_dims=True)
        return trace


def evaluate_numpy_validation(
    model: HaloFlash2NumPy,
    val_traces: list[Trace2Data],
    *,
    use_selector: bool = True,
    use_tp3_sharded_topk: bool | None = None,
    onehot_temperatures: tuple[float, ...] = (0.6, 1.0),
) -> dict[str, Any]:
    """Deterministic greedy & exact OneHot sampled-acceptance evaluation for HaloFlash2NumPy."""
    k_slots = model.cfg.k_slots
    sl_set = set(model.shortlist_ids.tolist()) if model.shortlist_ids is not None else None
    hist: Counter[int] = Counter()
    full_hist: Counter[int] = Counter()
    par_slots = 0
    par_hits = 0
    par_oov = 0
    oh_sums = {temp: 0.0 for temp in onehot_temperatures}
    oh_cycles = 0

    for trace in val_traces:
        require(trace.split == "val", "evaluate_numpy_validation accepts val split only")
        anchor = trace.prompt
        while (rem := trace.seq_len - 1 - anchor) > 0:
            k_eff = min(k_slots, rem - 1)
            if k_eff > 0:
                drafts = model.propose_for_anchor(
                    trace, anchor, use_selector=use_selector, use_tp3_sharded_topk=use_tp3_sharded_topk
                )[:k_eff]
                truth = trace.tokens[anchor + 1 : anchor + 1 + k_eff].tolist()
                committed = k_eff + 1
                for j, (pr, tr_tok) in enumerate(zip(drafts, truth)):
                    if pr != tr_tok:
                        committed = j + 1
                        break
                for pr, tr_tok in zip(drafts, truth):
                    par_slots += 1
                    if pr == tr_tok:
                        par_hits += 1
                    elif sl_set is not None and tr_tok not in sl_set:
                        par_oov += 1
                if trace.teacher_full_logits is not None:
                    oh_cycles += 1
                    for temp in onehot_temperatures:
                        slot_p = []
                        for j, tok in enumerate(drafts):
                            p_row = _softmax(trace.teacher_full_logits[anchor + j] / float(temp), axis=-1)
                            slot_p.append(float(p_row[tok]))
                        oh_sums[temp] += onehot_expected_tau_np(slot_p)
            else:
                committed = 1
            hist[committed] += 1
            if rem >= k_slots + 1:
                full_hist[committed] += 1
            anchor += committed

    cyc = sum(hist.values())
    f_cyc = sum(full_hist.values())
    tau = sum(c * v for c, v in hist.items()) / max(1, cyc)
    tau_full = (sum(c * v for c, v in full_hist.items()) / f_cyc) if f_cyc > 0 else None
    return {
        "tau": round(tau, 6),
        "tau_full": round(tau_full, 6) if tau_full is not None else None,
        "cycles": cyc,
        "oov_rate": round(par_oov / max(1, par_slots), 6),
        "all_vocab_slot_acc": round(par_hits / max(1, par_slots), 6),
        "onehot_expected_tau": (
            {f"T={temp}": round(oh_sums[temp] / oh_cycles, 6) for temp in onehot_temperatures}
            if oh_cycles > 0
            else None
        ),
    }


def train_haloflash2_numpy(
    model: HaloFlash2NumPy,
    train_traces: list[Trace2Data],
    val_traces: list[Trace2Data],
    *,
    epochs: int = 3,
    lr: float = 1.5e-2,
    stride: int = 3,
    batch_blocks: int = 4,
    kl_weight: float = 0.7,
    ce_weight: float = 0.3,
    selector_weight: float = 0.5,
    seed: int = 20260410,
) -> dict[str, Any]:
    """Bounded CPU NumPy AdamW training with exact reverse-mode gradients for synthetic validation."""
    verify_disjoint_traces2(train_traces, val_traces)
    pos_w = exp_decay_pos_weights_np(model.cfg.k_slots, gamma=7.0)
    rng = np.random.default_rng(seed)

    m_state = {k: np.zeros_like(v) for k, v in model.params.items()}
    v_state = {k: np.zeros_like(v) for k, v in model.params.items()}
    step = 0
    loss_history: list[float] = []

    baseline_val = evaluate_numpy_validation(model, val_traces, use_selector=True)
    for ep in range(epochs):
        items: list[tuple[int, int]] = []
        for idx, tr in enumerate(train_traces):
            grid, _ = build_anchors(tr.prompt, tr.seq_len, model.cfg.k_slots, stride, offset=ep % stride)
            items.extend((idx, a) for a in grid)
        rng.shuffle(items)
        ep_loss = 0.0
        ep_n = 0
        for b0 in range(0, len(items), batch_blocks):
            chunk = items[b0 : b0 + batch_blocks]
            slices = [train_traces[ti].training_slice(a, model.cfg.k_slots, require_captured=True) for ti, a in chunk]
            taps = np.stack([s["taps"] for s in slices], axis=0)
            atoks = np.array([s["anchor_token"] for s in slices], dtype=np.int64)
            skv = np.stack([s["shared_kv"] for s in slices], axis=0)
            smask = np.stack([s["shared_mask"] for s in slices], axis=0)
            labels = np.stack([s["labels"] for s in slices], axis=0)
            slot_m = np.stack([s["slot_mask"] for s in slices], axis=0)
            t_ids = np.stack([s["teacher_ids"] for s in slices], axis=0)
            t_logp = np.stack([s["teacher_logp"] for s in slices], axis=0)
            prev_toks = np.concatenate([atoks[:, None], labels[:, :-1]], axis=1)

            fwd, cache = model.forward_with_cache(taps, atoks, skv, smask, prev_tokens=prev_toks)
            loss_val, dlogits, weights = distill_kl_and_ce_loss_with_grad_np(
                fwd["logits"],
                labels,
                teacher_ids=t_ids,
                teacher_logp=t_logp,
                vocab_to_shortlist=model.vocab_to_shortlist,
                shortlist_size=model.cfg.shortlist_size,
                slot_mask=slot_m,
                pos_weights=pos_w,
                alpha=0.5,
                kl_weight=kl_weight,
                ce_weight=ce_weight,
            )

            # Pairwise selector CE gradient over top-M candidates.
            sel_lg = fwd["selector_logits"]
            cand_g = fwd["cand_global_ids"]
            matches = cand_g == labels[:, :, None]
            present = np.any(matches, axis=-1) & slot_m
            dsel = np.zeros_like(sel_lg)
            if bool(np.any(present)):
                w_sel = np.where(present, weights, 0.0)
                w_tot = float(np.sum(w_sel))
                if w_tot > 0.0:
                    q_sel = _softmax(sel_lg, axis=-1)
                    t_idx = np.argmax(matches, axis=-1)
                    b_i = np.arange(labels.shape[0])[:, None]
                    k_i = np.arange(labels.shape[1])[None, :]
                    sel_ce = -np.log(np.maximum(q_sel[b_i, k_i, t_idx], 1e-12))
                    loss_val += float(selector_weight * np.sum(w_sel * sel_ce) / w_tot)
                    g_sel = q_sel.copy()
                    g_sel[b_i, k_i, t_idx] -= 1.0
                    dsel = float(selector_weight) * (w_sel / w_tot)[:, :, None] * g_sel

            grads = model.backward(dlogits, cache, dsel_logits=dsel)
            # Global grad clip + AdamW step.
            gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            clip = min(1.0, 2.0 / max(gnorm, 1e-8))
            step += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            bc1 = 1.0 - b1**step
            bc2 = 1.0 - b2**step
            for name, param in model.params.items():
                g = grads[name] * clip
                m_state[name] = b1 * m_state[name] + (1.0 - b1) * g
                v_state[name] = b2 * v_state[name] + (1.0 - b2) * (g * g)
                m_hat = m_state[name] / bc1
                v_hat = v_state[name] / bc2
                param -= lr * (m_hat / (np.sqrt(v_hat) + eps))

            ep_loss += loss_val * len(chunk)
            ep_n += len(chunk)
        loss_history.append(round(ep_loss / max(1, ep_n), 6))

    final_val = evaluate_numpy_validation(model, val_traces, use_selector=True)
    final_unary = evaluate_numpy_validation(model, val_traces, use_selector=False)
    return {
        "baseline_val": baseline_val,
        "final_val": final_val,
        "final_val_unary_only": final_unary,
        "selector_tau_gain": round(final_val["tau"] - final_unary["tau"], 6),
        "epoch_losses": loss_history,
        "steps": step,
        "loss_decreased": loss_history[-1] < loss_history[0],
    }


def run_synthetic_head_ablation_numpy(*, seed: int = 20260410, epochs: int = 3) -> dict[str, Any]:
    """Bounded CPU synthetic zero-OOV ablation: Tied384 vs TP3Head768 vs Shortlist32K."""
    target_lm = SyntheticYocoTargetLM(vocab_size=96, hidden_size=32, kv_shared_dim=16, k_window=8, k_index_topk=16, seed=seed)
    rng = np.random.default_rng(seed + 1)
    train_traces: list[Trace2Data] = []
    val_traces: list[Trace2Data] = []
    used: set[tuple[int, ...]] = set()
    for i in range(18):
        while True:
            pr = rng.integers(3, 60, size=(6,)).tolist()
            if tuple(pr) not in used:
                used.add(tuple(pr))
                break
        split = "train" if i < 12 else "val"
        tr = target_lm.generate_trace(
            prompt_tokens=pr,
            gen_len=20,
            teacher_k=12,
            split=split,
            category="coding" if i % 2 == 0 else "chat",
            trace_id=f"ablate-{split}-{i:02d}",
        )
        (train_traces if split == "train" else val_traces).append(tr)

    # Train-only shortlist covering 48 / 96 tokens to demonstrate real OOV vs zero-OOV.
    counts = np.zeros(96, dtype=np.int64)
    for tr in train_traces:
        for tok in tr.tokens[tr.prompt :].tolist():
            counts[tok] += 1
    sl_ids = np.argsort(-counts, kind="stable")[:48].astype(np.int32)

    variants = {
        "Tied384_zero_oov": HaloFlash2Config(
            name="Synthetic-Tied384",
            hidden_size=32, vocab_size=96, k_slots=10, d_model=32, n_layers=4, n_heads=4,
            d_ff=48, d_tap_bottleneck=8, kv_shared_dim=16, k_window=8, k_index_topk=16,
            conv_group_size=8, selector_rank=16, selector_topk=8, d_head=16, d_emb=16,
            vocab_mode="full_replicated", shortlist_size=0, tie_embeddings=True, allow_any_k=False,
        ),
        "TP3Head768_zero_oov": HaloFlash2Config(
            name="Synthetic-TP3Head768",
            hidden_size=32, vocab_size=96, k_slots=10, d_model=32, n_layers=4, n_heads=4,
            d_ff=64, d_tap_bottleneck=8, kv_shared_dim=16, k_window=8, k_index_topk=16,
            conv_group_size=8, selector_rank=16, selector_topk=8, d_head=32, d_emb=32,
            vocab_mode="full_tp3", shortlist_size=0, tie_embeddings=True, allow_any_k=False,
        ),
        "Shortlist_baseline": HaloFlash2Config(
            name="Synthetic-Shortlist48",
            hidden_size=32, vocab_size=96, k_slots=10, d_model=32, n_layers=4, n_heads=4,
            d_ff=64, d_tap_bottleneck=8, kv_shared_dim=16, k_window=8, k_index_topk=16,
            conv_group_size=8, selector_rank=16, selector_topk=8, d_head=24, d_emb=16,
            vocab_mode="shortlist32k", shortlist_size=48, tie_embeddings=False, allow_any_k=False,
        ),
    }

    results: dict[str, Any] = {
        "mode": "synthetic_cpu_numpy_ablation",
        "prior_early_short02_val_tau_real_reference": PRIOR_EARLY_SHORT02_VAL_TAU,
        "variants": {},
    }
    for label, cfg in variants.items():
        sl = sl_ids if cfg.vocab_mode == "shortlist32k" else None
        model = HaloFlash2NumPy(cfg, shortlist_ids=sl, seed=seed)
        est = estimate_haloflash2(cfg)
        require(model.parameter_count() == est["total_params"], f"param drift on {label}")
        train_res = train_haloflash2_numpy(model, train_traces, val_traces, epochs=epochs, seed=seed)
        tp3_exact = None
        if cfg.vocab_mode == "full_tp3":
            v_sharded = evaluate_numpy_validation(model, val_traces, use_selector=True, use_tp3_sharded_topk=True)
            v_unsharded = evaluate_numpy_validation(model, val_traces, use_selector=True, use_tp3_sharded_topk=False)
            tp3_exact = v_sharded == v_unsharded
            require(tp3_exact, "TP3 sharded merge differed from unsharded full-vocab head")
        results["variants"][label] = {
            "total_params": model.parameter_count(),
            "zero_oov": cfg.zero_oov,
            "tp3_merge_exact": tp3_exact,
            **train_res,
        }
    return results
