"""Exact train-only teacher CE, KL, Hybrid-LK/TV, D-PACE, selector pair loss, and OneHot evaluation.

Implements:
- Stage 1: 0.7 * exact partition-pooled top-k KL + 0.3 * hard CE with D-PACE/CAT prefix
  weighting and exponential position decay (gamma=7 at B=16), plus bilinear selector pair CE.
- Stage 2: Joint trunk + selector with AngelSpec total-variation / hybrid LK acceptance surrogate.
- Validation:
  * Exact deterministic greedy rollout (T=0) comparing against early_short02 val tau = 1.538574.
  * Exact deterministic OneHot sampled acceptance at T > 0 where real teacher distributions
    are present (exact at T=1.0 for top-k hits with explicit [lower, upper] bounds for OOV/tail
    without fabricating uncaptured tail logits; exact for any T>0 when full target logits exist).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import math
from typing import Any

import torch
import torch.nn.functional as F

from .config import PRIOR_EARLY_SHORT02_VAL_TAU
from .guard_bridge import GuardLike, GuardRunner, ensure_guard_runner
from .model import HaloFlash2
from .safetensors_io import require
from .trace_df2trc2 import CATEGORIES, Trace2Data


@torch.no_grad()
def exp_decay_pos_weights(k_slots: int, gamma: float = 7.0, *, device: Any = None) -> torch.Tensor:
    """Exponential per-position decay w_j = exp(-j / gamma) from A1 §3.1 (gamma=7 at B=16)."""
    require(k_slots >= 1 and gamma > 0.0, "invalid exp_decay parameters")
    idx = torch.arange(k_slots, dtype=torch.float32, device=device)
    return torch.exp(-idx / float(gamma))


@torch.no_grad()
def dpace_weights(
    confidence: torch.Tensor,
    *,
    alpha: float = 0.5,
    slot_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Detached D-PACE / CAT prefix survival suffix weights generalized to K=10..16."""
    require(0.0 <= alpha <= 1.0, "D-PACE alpha must lie in [0, 1]")
    factor = (1.0 - alpha) * confidence.detach().float() + alpha
    if slot_mask is not None:
        factor = factor.masked_fill(~slot_mask, 1.0)
    prefix = factor.cumprod(dim=-1)
    if slot_mask is not None:
        prefix = prefix.masked_fill(~slot_mask, 0.0)
    weights = prefix.flip(-1).cumsum(dim=-1).flip(-1)
    if slot_mask is not None:
        weights = weights.masked_fill(~slot_mask, 0.0)
    return weights


@torch.no_grad()
def slot_confidence(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    vocab_to_shortlist: torch.Tensor | None = None,
    shortlist_size: int = 0,
) -> torch.Tensor:
    """Honest per-slot probability of hitting exact ground-truth target token (0.0 for OOV)."""
    log_probs = F.log_softmax(student_logits.detach().float(), dim=-1)
    if vocab_to_shortlist is None:
        return log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1).exp()
    mapped = vocab_to_shortlist[labels]
    in_shortlist = mapped < shortlist_size
    safe_idx = mapped.clamp_max(shortlist_size)
    raw = log_probs.gather(-1, safe_idx.unsqueeze(-1)).squeeze(-1).exp()
    return torch.where(in_shortlist, raw, torch.zeros_like(raw))


def _apply_pos_weights(weights: torch.Tensor, pos_weights: torch.Tensor | None) -> torch.Tensor:
    if pos_weights is None:
        return weights
    k = weights.shape[-1]
    require(pos_weights.shape == (k,), f"pos_weights must have shape ({k},)")
    return weights * pos_weights.to(device=weights.device, dtype=weights.dtype).view(
        *([1] * (weights.ndim - 1)), k
    )


def _pool_captured_student_and_teacher(
    student_logits: torch.Tensor,
    teacher_ids: torch.Tensor,
    teacher_logp: torch.Tensor,
    *,
    vocab_to_shortlist: torch.Tensor | None = None,
    shortlist_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact partition pooling of student logits and captured top-k teacher probabilities."""
    s = student_logits.float()
    tk = int(teacher_ids.shape[2])
    if vocab_to_shortlist is None:
        other = s.scatter(-1, teacher_ids, -torch.inf).logsumexp(dim=-1, keepdim=True)
        pooled_s = torch.cat([s.gather(-1, teacher_ids), other], dim=-1)
        p_pool = teacher_logp.detach().float().exp()
        return pooled_s, p_pool

    require(student_logits.shape[-1] == shortlist_size + 1, "shortlist logits must have C == S + 1")
    mapped = vocab_to_shortlist[teacher_ids]
    in_mask = mapped < shortlist_size
    s_pad = F.pad(s, (0, 1), value=-torch.inf)
    scatter_idx = torch.where(in_mask, mapped, torch.full_like(mapped, shortlist_size + 1))
    masked_s = s_pad.scatter(-1, scatter_idx, -torch.inf)[..., : shortlist_size + 1]
    other_logit = masked_s.logsumexp(dim=-1, keepdim=True)
    gathered_s = s_pad.gather(-1, scatter_idx)
    pooled_s = torch.cat([gathered_s, other_logit], dim=-1)

    p_raw = teacher_logp.detach().float().exp()
    p_topk = p_raw[..., :tk]
    p_in = torch.where(in_mask, p_topk, torch.zeros_like(p_topk))
    p_oov_topk = torch.where(in_mask, torch.zeros_like(p_topk), p_topk).sum(dim=-1, keepdim=True)
    p_other = p_raw[..., tk : tk + 1] + p_oov_topk
    return pooled_s, torch.cat([p_in, p_other], dim=-1)


def _weighted_block_mean(
    per_slot: torch.Tensor,
    weights: torch.Tensor,
    slot_mask: torch.Tensor | None,
) -> torch.Tensor:
    w = weights.masked_fill(~slot_mask, 0.0) if slot_mask is not None else weights
    denom = w.sum(dim=-1).clamp_min(1e-12)
    return ((w * per_slot).sum(dim=-1) / denom).mean()


def distill_kl_loss(
    student_logits: torch.Tensor,
    teacher_ids: torch.Tensor,
    teacher_logp: torch.Tensor,
    labels: torch.Tensor,
    *,
    vocab_to_shortlist: torch.Tensor | None = None,
    shortlist_size: int = 0,
    slot_mask: torch.Tensor | None = None,
    pos_weights: torch.Tensor | None = None,
    alpha: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact partition-pooled top-k teacher KL divergence (loss == 0 iff student matches teacher)."""
    conf = slot_confidence(
        student_logits, labels, vocab_to_shortlist=vocab_to_shortlist, shortlist_size=shortlist_size
    )
    weights = _apply_pos_weights(dpace_weights(conf, alpha=alpha, slot_mask=slot_mask), pos_weights)
    pooled_s, p_pool = _pool_captured_student_and_teacher(
        student_logits,
        teacher_ids,
        teacher_logp,
        vocab_to_shortlist=vocab_to_shortlist,
        shortlist_size=shortlist_size,
    )
    logq = F.log_softmax(pooled_s, dim=-1)
    active = p_pool > 0.0
    safe_logq = torch.where(active, logq, torch.zeros_like(logq))
    safe_p = torch.where(active, p_pool, torch.ones_like(p_pool))
    kl = torch.where(active, p_pool * (safe_p.clamp_min(1e-12).log() - safe_logq), torch.zeros_like(p_pool)).sum(
        dim=-1
    )
    return _weighted_block_mean(kl, weights, slot_mask), weights


def distill_tv_and_hybrid_lk_loss(
    student_logits: torch.Tensor,
    teacher_ids: torch.Tensor,
    teacher_logp: torch.Tensor,
    labels: torch.Tensor,
    *,
    vocab_to_shortlist: torch.Tensor | None = None,
    shortlist_size: int = 0,
    slot_mask: torch.Tensor | None = None,
    pos_weights: torch.Tensor | None = None,
    alpha: float = 0.5,
    pure_tv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """AngelSpec Stage-2 TV / Hybrid-LK acceptance surrogate against captured teacher top-k."""
    conf = slot_confidence(
        student_logits, labels, vocab_to_shortlist=vocab_to_shortlist, shortlist_size=shortlist_size
    )
    weights = _apply_pos_weights(dpace_weights(conf, alpha=alpha, slot_mask=slot_mask), pos_weights)
    pooled_s, p_pool = _pool_captured_student_and_teacher(
        student_logits,
        teacher_ids,
        teacher_logp,
        vocab_to_shortlist=vocab_to_shortlist,
        shortlist_size=shortlist_size,
    )
    logq = F.log_softmax(pooled_s, dim=-1)
    q = logq.exp()
    tv = 0.5 * (p_pool - q).abs().sum(dim=-1)
    if pure_tv:
        return _weighted_block_mean(tv, weights, slot_mask), weights

    active = p_pool > 0.0
    safe_logq = torch.where(active, logq, torch.zeros_like(logq))
    safe_p = torch.where(active, p_pool, torch.ones_like(p_pool))
    kl = torch.where(active, p_pool * (safe_p.clamp_min(1e-12).log() - safe_logq), torch.zeros_like(p_pool)).sum(
        dim=-1
    )
    lam = torch.exp(-3.0 * (1.0 - tv).detach().clamp(0.0, 1.0))
    lk = lam * kl + (1.0 - lam) * tv
    return _weighted_block_mean(lk, weights, slot_mask), weights


def distill_ce_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    vocab_to_shortlist: torch.Tensor | None = None,
    shortlist_size: int = 0,
    slot_mask: torch.Tensor | None = None,
    pos_weights: torch.Tensor | None = None,
    alpha: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact teacher-forced cross-entropy weighted by D-PACE + position decay."""
    bsz, k_slots, out_vocab = student_logits.shape
    conf = slot_confidence(
        student_logits, labels, vocab_to_shortlist=vocab_to_shortlist, shortlist_size=shortlist_size
    )
    weights = _apply_pos_weights(dpace_weights(conf, alpha=alpha, slot_mask=slot_mask), pos_weights)
    targets = labels if vocab_to_shortlist is None else vocab_to_shortlist[labels]
    ce = F.cross_entropy(
        student_logits.float().reshape(-1, out_vocab), targets.reshape(-1), reduction="none"
    ).reshape(bsz, k_slots)
    return _weighted_block_mean(ce, weights, slot_mask), weights


def selector_pair_ce_loss(
    selector_logits: torch.Tensor,
    cand_global_ids: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    *,
    slot_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Pairwise selector CE over ground-truth adjacent pairs inside the top-M candidate set.

    Slots where the ground-truth label is absent from the top-M candidates are masked out
    (never fabricated) and the exact top-M recall is returned for honest reporting.
    """
    bsz, k_slots, m_cand = selector_logits.shape
    require(cand_global_ids.shape == (bsz, k_slots, m_cand), "cand_global_ids shape mismatch")
    require(labels.shape == (bsz, k_slots), "labels shape mismatch")
    matches = cand_global_ids == labels.unsqueeze(-1)  # [B, K, M]
    present = matches.any(dim=-1)  # [B, K]
    if slot_mask is not None:
        valid = present & slot_mask
        denom_slots = int(slot_mask.sum().item())
    else:
        valid = present
        denom_slots = bsz * k_slots
    recall = float(valid.sum().item()) / float(max(1, denom_slots))

    target_idx = matches.float().argmax(dim=-1)  # [B, K]
    ce = F.cross_entropy(
        selector_logits.float().reshape(-1, m_cand), target_idx.reshape(-1), reduction="none"
    ).reshape(bsz, k_slots)
    w = weights.detach().float().masked_fill(~valid, 0.0)
    total_w = w.sum()
    if float(total_w.item()) <= 0.0:
        return selector_logits.float().sum() * 0.0, recall
    return (w * ce).sum() / total_w, recall


def acceptance_length(drafts: list[int], truth: list[int], max_k: int) -> int:
    require(len(drafts) == len(truth) and len(drafts) <= max_k, "mismatched proposal lengths")
    for j, (proposed, actual) in enumerate(zip(drafts, truth, strict=True)):
        if proposed != actual:
            return j + 1
    return len(drafts) + 1


def slot_conditional_match_rates(full_hist: Counter[int], k_slots: int) -> list[float | None]:
    rates: list[float | None] = []
    for j in range(1, k_slots + 1):
        reached = sum(full_hist[c] for c in range(j, k_slots + 2))
        matched = sum(full_hist[c] for c in range(j + 1, k_slots + 2))
        rates.append(round(matched / reached, 4) if reached > 0 else None)
    return rates


def onehot_expected_tau_from_probs(slot_accept_probs: list[float]) -> float:
    """Exact expected committed tokens for deterministic OneHot verification.

    E[committed] = 1 + sum_{m=1..K} prod_{j=0..m-1} p_T(d_j | prefix).
    """
    tau = 1.0
    surv = 1.0
    for p in slot_accept_probs:
        surv *= float(p)
        tau += surv
    return tau


def onehot_step_probs_for_trace(
    trace: Trace2Data,
    anchor: int,
    drafts: list[int],
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Exact OneHot acceptance probabilities for deterministic drafts against real target data.

    - If trace.teacher_full_logits is present: exact p_T(d_j) for any temperature > 0.
    - If only captured top-k (teacher_ids, teacher_logp) is present:
      * At temperature == 1.0: exact p_1(d_j) when d_j is in top-k; explicit [0.0, p_tail]
        bounds when d_j is outside top-k (never synthesizes uncaptured tail probabilities).
      * At temperature != 1.0 without full logits: refuses to fabricate uncaptured tail
        partition function Z(T) and marks exact_available=False.
    """
    require(math.isfinite(temperature) and temperature > 0.0, "temperature must be finite > 0")
    k_eff = len(drafts)
    ranks = trace.teacher_draft_ranks(anchor, drafts)
    hits = None if ranks is None else sum(rank >= 0 for rank in ranks)
    if trace.teacher_full_logits is not None:
        require(
            trace.teacher_full_logits.shape == (trace.seq_len, trace.vocab_size),
            "invalid teacher_full_logits shape",
        )
        probs_exact: list[float] = []
        for j, tok in enumerate(drafts):
            row = torch.from_numpy(trace.teacher_full_logits[anchor + j]).float() / float(temperature)
            require(bool(torch.isfinite(row).all()), "nonfinite scaled teacher logits")
            p_row = F.softmax(row, dim=-1)
            probs_exact.append(float(p_row[tok].item()))
        tau_ex = onehot_expected_tau_from_probs(probs_exact)
        return {
            "exact_available": True,
            "mode": "full_logits_exact",
            "temperature": temperature,
            "slot_probs_lower": probs_exact,
            "slot_probs_upper": probs_exact,
            "expected_tau_lower": tau_ex,
            "expected_tau_upper": tau_ex,
            "topk_hit_slots": hits,
            "total_slots": k_eff,
        }

    if ranks is None or trace.teacher_logp is None:
        return {
            "exact_available": False,
            "mode": "missing_teacher_distribution",
            "temperature": temperature,
        }

    if abs(temperature - 1.0) > 1e-9:
        return {
            "exact_available": False,
            "mode": "topk_only_nonunit_temp_requires_full_logits",
            "temperature": temperature,
        }

    p_lo: list[float] = []
    p_hi: list[float] = []
    require(trace.teacher_logp.shape == (trace.seq_len, trace.teacher_k + 1), "misaligned teacher_logp")
    for j, rank in enumerate(ranks):
        logp_row = trace.teacher_logp[anchor + j]
        p_tail = float(math.exp(float(logp_row[-1])))
        if rank >= 0:
            p_tok = float(math.exp(float(logp_row[rank])))
            p_lo.append(p_tok)
            p_hi.append(p_tok)
        else:
            p_min_topk = float(math.exp(float(logp_row[-2]))) if len(logp_row) >= 2 else p_tail
            p_lo.append(0.0)
            p_hi.append(min(p_tail, p_min_topk))
    return {
        "exact_available": True,
        "mode": "captured_topk_t1_exact_bounds",
        "temperature": 1.0,
        "slot_probs_lower": p_lo,
        "slot_probs_upper": p_hi,
        "expected_tau_lower": onehot_expected_tau_from_probs(p_lo),
        "expected_tau_upper": onehot_expected_tau_from_probs(p_hi),
        "topk_hit_slots": hits,
        "total_slots": k_eff,
    }


def replay_trace_greedy(
    trace: Trace2Data,
    propose_fn: Callable[[Trace2Data, int], list[int]],
    k_slots: int,
    *,
    shortlist_set: set[int] | None = None,
) -> dict[str, Any]:
    """Deterministic left-to-right greedy rollout with exact target verification & all-vocab OOV accounting."""
    require(k_slots >= 1, "k_slots must be >= 1")
    anchor = trace.prompt
    total_remaining = trace.seq_len - 1 - trace.prompt
    require(total_remaining > 0, "trace has no completion tokens")

    counts: list[int] = []
    hist: Counter[int] = Counter()
    full_hist: Counter[int] = Counter()

    total_parallel_slots = 0
    parallel_matches = 0
    parallel_oov_targets = 0
    parallel_in_shortlist_misses = 0
    slot_evaluated = [0] * k_slots
    slot_matched = [0] * k_slots
    slot_oov = [0] * k_slots

    onehot_t1_lo_sum = 0.0
    onehot_t1_hi_sum = 0.0
    onehot_t1_cycles = 0
    onehot_t1_topk_hits = 0
    onehot_t1_slots = 0

    while (remaining := trace.seq_len - 1 - anchor) > 0:
        k_eff = min(k_slots, remaining - 1)
        if k_eff > 0:
            drafts = propose_fn(trace, anchor)
            require(len(drafts) >= k_eff, "insufficient proposals from drafter")
            used_drafts = drafts[:k_eff]
            truth = trace.tokens[anchor + 1 : anchor + 1 + k_eff].tolist()
            accepted = acceptance_length(used_drafts, truth, k_slots)

            for j, (pred_tok, true_tok) in enumerate(zip(used_drafts, truth, strict=True)):
                is_oov = (shortlist_set is not None) and (true_tok not in shortlist_set)
                is_hit = pred_tok == true_tok
                require(not (is_oov and is_hit), "OOV target cannot match shortlist proposal")
                total_parallel_slots += 1
                slot_evaluated[j] += 1
                if is_hit:
                    parallel_matches += 1
                    slot_matched[j] += 1
                elif is_oov:
                    parallel_oov_targets += 1
                    slot_oov[j] += 1
                else:
                    parallel_in_shortlist_misses += 1

            oh = onehot_step_probs_for_trace(trace, anchor, used_drafts, temperature=1.0)
            if oh["exact_available"]:
                onehot_t1_lo_sum += float(oh["expected_tau_lower"])
                onehot_t1_hi_sum += float(oh["expected_tau_upper"])
                onehot_t1_cycles += 1
                if oh["topk_hit_slots"] is not None:
                    onehot_t1_topk_hits += int(oh["topk_hit_slots"])
                    onehot_t1_slots += int(oh["total_slots"])
        else:
            accepted = 1

        require(1 <= accepted <= min(k_slots + 1, remaining), "invalid accepted count")
        counts.append(accepted)
        hist[accepted] += 1
        if remaining >= k_slots + 1:
            full_hist[accepted] += 1
        anchor += accepted

    require(sum(counts) == total_remaining, "rollout token conservation violated")
    return {
        "hist": hist,
        "full_hist": full_hist,
        "total_parallel_slots": total_parallel_slots,
        "parallel_matches": parallel_matches,
        "parallel_oov_targets": parallel_oov_targets,
        "parallel_in_shortlist_misses": parallel_in_shortlist_misses,
        "slot_evaluated": slot_evaluated,
        "slot_matched": slot_matched,
        "slot_oov": slot_oov,
        "onehot_t1_lo_sum": onehot_t1_lo_sum,
        "onehot_t1_hi_sum": onehot_t1_hi_sum,
        "onehot_t1_cycles": onehot_t1_cycles,
        "onehot_t1_topk_hits": onehot_t1_topk_hits,
        "onehot_t1_slots": onehot_t1_slots,
    }


def _new_agg(k_slots: int) -> dict[str, Any]:
    return {
        "hist": Counter(),
        "full_hist": Counter(),
        "total_parallel_slots": 0,
        "parallel_matches": 0,
        "parallel_oov_targets": 0,
        "parallel_in_shortlist_misses": 0,
        "slot_evaluated": [0] * k_slots,
        "slot_matched": [0] * k_slots,
        "slot_oov": [0] * k_slots,
        "onehot_t1_lo_sum": 0.0,
        "onehot_t1_hi_sum": 0.0,
        "onehot_t1_cycles": 0,
        "onehot_t1_topk_hits": 0,
        "onehot_t1_slots": 0,
    }


def _merge_agg(dst: dict[str, Any], src: dict[str, Any]) -> None:
    dst["hist"].update(src["hist"])
    dst["full_hist"].update(src["full_hist"])
    for key in (
        "total_parallel_slots",
        "parallel_matches",
        "parallel_oov_targets",
        "parallel_in_shortlist_misses",
        "onehot_t1_lo_sum",
        "onehot_t1_hi_sum",
        "onehot_t1_cycles",
        "onehot_t1_topk_hits",
        "onehot_t1_slots",
    ):
        dst[key] += src[key]
    for key in ("slot_evaluated", "slot_matched", "slot_oov"):
        for idx, val in enumerate(src[key]):
            dst[key][idx] += val


def _summarize_bucket(agg: dict[str, Any], k_slots: int) -> dict[str, Any]:
    hist: Counter[int] = agg["hist"]
    full_hist: Counter[int] = agg["full_hist"]
    all_cycles = sum(hist.values())
    full_cycles = sum(full_hist.values())
    require(all_cycles > 0, "empty validation bucket")

    tau = sum(c * v for c, v in hist.items()) / all_cycles
    tau_full = (sum(c * v for c, v in full_hist.items()) / full_cycles) if full_cycles > 0 else None
    h_full = (full_hist[k_slots + 1] / full_cycles) if full_cycles > 0 else None
    tot_par = agg["total_parallel_slots"]
    par_hits = agg["parallel_matches"]
    par_oov = agg["parallel_oov_targets"]

    oh_cyc = agg["onehot_t1_cycles"]
    oh_summary = (
        {
            "cycles": oh_cyc,
            "tau_t1_lower": round(agg["onehot_t1_lo_sum"] / oh_cyc, 6),
            "tau_t1_upper": round(agg["onehot_t1_hi_sum"] / oh_cyc, 6),
            "topk_hit_rate": (
                round(agg["onehot_t1_topk_hits"] / agg["onehot_t1_slots"], 6)
                if agg["onehot_t1_slots"] else None
            ),
        }
        if oh_cyc > 0
        else None
    )

    return {
        "k_slots": k_slots,
        "cycles": all_cycles,
        "full_cycles": full_cycles,
        "histogram": [hist[i] for i in range(1, k_slots + 2)],
        "full_histogram": [full_hist[i] for i in range(1, k_slots + 2)],
        "tau": round(tau, 6),
        "tau_full": round(tau_full, 6) if tau_full is not None else None,
        "h_full": round(h_full, 6) if h_full is not None else None,
        "delta_vs_early_short02": round(tau - PRIOR_EARLY_SHORT02_VAL_TAU, 6),
        "beats_early_short02": tau > PRIOR_EARLY_SHORT02_VAL_TAU,
        "p_hat_full": slot_conditional_match_rates(full_hist, k_slots),
        "onehot_t1_acceptance": oh_summary,
        "all_vocab_accounting": {
            "parallel_slots_evaluated": tot_par,
            "parallel_matches": par_hits,
            "parallel_oov_misses": par_oov,
            "all_vocab_slot_acc": round(par_hits / tot_par, 6) if tot_par > 0 else None,
            "oov_rate": round(par_oov / tot_par, 6) if tot_par > 0 else 0.0,
            "per_slot_all_vocab_acc": [
                round(m / e, 4) if e > 0 else None
                for m, e in zip(agg["slot_matched"], agg["slot_evaluated"], strict=True)
            ],
        },
    }


@torch.no_grad()
def evaluate_validation(
    model: HaloFlash2,
    val_traces: list[Trace2Data],
    *,
    device: torch.device | str | None = None,
    compute_dtype: torch.dtype | None = None,
    use_selector: bool = True,
    use_tp3_sharded_topk: bool | None = None,
    vram_guard: GuardLike | GuardRunner = None,
    guard_stage: str = "eval",
) -> dict[str, Any]:
    """Deterministic validation rollout (strictly refuses non-val splits)."""
    require(bool(val_traces), "val_traces must be non-empty")
    for t in val_traces:
        require(t.split == "val", f"evaluate_validation accepts split='val' only, got {t.split!r}")
        require(t.vocab_size == model.cfg.vocab_size, "trace vocab_size mismatch")
        require(t.hidden_size == model.cfg.hidden_size, "trace hidden_size mismatch")

    dev = next(model.parameters()).device if device is None else torch.device(device)
    runner = ensure_guard_runner(vram_guard, dev)
    k_slots = model.cfg.k_slots
    sl_set = model.shortlist_set()

    with runner.stage(
        guard_stage,
        needed_extra_bytes=0,
        metadata={"trajectories": len(val_traces), "k_slots": k_slots, "use_selector": use_selector},
    ):
        was_training = model.training
        model.eval()
        try:
            overall = _new_agg(k_slots)
            by_cat: dict[str, dict[str, Any]] = {}
            for trace in val_traces:
                runner.check(guard_stage, "during", needed_extra_bytes=0)
                proposals = 0

                def guarded_propose(t: Trace2Data, a: int) -> list[int]:
                    nonlocal proposals
                    if proposals and proposals % 32 == 0:
                        runner.check(guard_stage, "during", needed_extra_bytes=0)
                    proposals += 1
                    return model.propose_for_anchor(
                        t,
                        a,
                        device=dev,
                        use_selector=use_selector,
                        use_tp3_sharded_topk=use_tp3_sharded_topk,
                        compute_dtype=compute_dtype,
                    )

                res = replay_trace_greedy(trace, guarded_propose, k_slots, shortlist_set=sl_set)
                _merge_agg(overall, res)
                cat_agg = by_cat.setdefault(trace.category, _new_agg(k_slots))
                _merge_agg(cat_agg, res)
        finally:
            if was_training:
                model.train()

    summary = _summarize_bucket(overall, k_slots)
    summary["trajectories"] = len(val_traces)
    summary["vocab_mode"] = model.cfg.vocab_mode
    summary["zero_oov"] = model.cfg.zero_oov
    summary["use_selector"] = use_selector
    summary["prior_early_short02_tau"] = PRIOR_EARLY_SHORT02_VAL_TAU
    summary["by_category"] = {
        cat: _summarize_bucket(cat_agg, k_slots) for cat, cat_agg in sorted(by_cat.items())
    }
    summary["per_category_tau"] = {
        cat: summary["by_category"][cat]["tau"] if cat in summary["by_category"] else None
        for cat in sorted(CATEGORIES)
    }
    return summary
