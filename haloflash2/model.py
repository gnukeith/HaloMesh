"""Real HaloFlash-2 A1 4-layer K=10..16 PyTorch model.

Architecture (reconciled with A1_SPECULATIVE_DECODING.md & A1_roofline.py):
- Four-tap target conditioning ({8, 14, 20, 39}) with 5120 -> 256 per-tap bottleneck,
  W_fc (1024 -> 768), and per-layer depth gates alpha_j^(i).
- Four sparse-shared DFlash-2 layers over B = K + 1 parallel block slots (slot 0 = anchor,
  slots 1..K = learned mask slots):
  * 2-tap dynamic depthwise convolution before/after attention and MLP (16-channel groups)
  * Non-causal block attention over B block slots + 640 fixed target YOCO Layer-20 KV
    positions (128 near window + 512 target indexer picks paired with layers [24,28,32,36])
  * SwiGLU FFN with FP32 sensitive accumulations (RMSNorm, attention softmax, conv mix)
- Compact LM head supporting zero-OOV FullVocab-Tied384, zero-OOV FullVocab-TP3Head768
  (with exact 3-rank deterministic top-16 merge matching split32_extents), and Shortlist32K.
- Parallel bilinear path selector S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)> / sqrt(r)
  with deterministic path walk verified through exact OneHot mode (lossless at any T).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .config import HaloFlash2Config, split32_extents
from .safetensors_io import require
from .trace_df2trc2 import IMAGE_ID, TARGET_VOCAB_SIZE, Trace2Data

BF = torch.bfloat16
FP = torch.float32


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    h = x.float()
    unit = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + eps)
    return (unit * weight.float()).to(x.dtype)


def _linear(x: torch.Tensor, weight: torch.Tensor, work_dtype: torch.dtype) -> torch.Tensor:
    return F.linear(x.to(work_dtype), weight.to(work_dtype))


def build_train_shortlist(
    train_traces: list[Trace2Data],
    shortlist_size: int,
    vocab_size: int,
    *,
    prompt_weight: float = 0.05,
    teacher_mass_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Build deterministic fixed shortlist strictly from train-split traces only."""
    require(bool(train_traces), "train_traces must be non-empty")
    require(0 < shortlist_size < vocab_size, "invalid shortlist_size")
    scores = torch.zeros(vocab_size, dtype=torch.float64)
    completion_counts = torch.zeros(vocab_size, dtype=torch.int64)
    total_completion_tokens = 0

    for t in train_traces:
        require(t.split == "train", f"shortlist builder requires split='train', got {t.split!r}")
        require(t.vocab_size == vocab_size, "trace vocab_size mismatch")
        toks = torch.as_tensor(t.tokens, dtype=torch.long)
        comp = toks[t.prompt :]
        if comp.numel() > 0:
            ones = torch.ones(comp.numel(), dtype=torch.int64)
            completion_counts.scatter_add_(0, comp, ones)
            scores.scatter_add_(0, comp, ones.double())
            total_completion_tokens += int(comp.numel())
        if prompt_weight > 0.0 and t.prompt > 0:
            pr = toks[: t.prompt]
            scores.scatter_add_(0, pr, torch.full((pr.numel(),), float(prompt_weight), dtype=torch.float64))
        if teacher_mass_weight > 0.0 and t.teacher_ids is not None and t.teacher_logp is not None:
            t_ids = torch.as_tensor(t.teacher_ids[t.prompt - 1 : -1], dtype=torch.long).reshape(-1)
            t_probs = (
                torch.as_tensor(t.teacher_logp[t.prompt - 1 : -1, :-1], dtype=torch.float64)
                .exp()
                .reshape(-1)
                * float(teacher_mass_weight)
            )
            scores.scatter_add_(0, t_ids, t_probs)

    if vocab_size == TARGET_VOCAB_SIZE:
        scores[IMAGE_ID] = -1.0

    order = torch.argsort(scores, descending=True, stable=True)
    if vocab_size == TARGET_VOCAB_SIZE:
        order = order[order != IMAGE_ID]
    selected = order[:shortlist_size].to(torch.long).contiguous()
    require(int(selected.numel()) == shortlist_size, "shortlist underflow")
    require(int(selected.unique().numel()) == shortlist_size, "duplicate token in shortlist")

    covered = int(completion_counts[selected].sum().item())
    distinct = int((completion_counts > 0).sum().item())
    return selected, {
        "shortlist_size": shortlist_size,
        "vocab_size": vocab_size,
        "train_traces": len(train_traces),
        "train_completion_tokens": total_completion_tokens,
        "distinct_train_completion_tokens": distinct,
        "covered_train_completion_tokens": covered,
        "train_completion_coverage": round(covered / total_completion_tokens, 6) if total_completion_tokens > 0 else 0.0,
    }


def deterministic_topk(
    logits: torch.Tensor,
    k: int,
    *,
    id_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic top-k with exact lower-global-token-ID tie breaking.

    logits: [..., C] float32. Returns (top_vals [..., k], top_global_ids [..., k] int64).
    """
    c = int(logits.shape[-1])
    require(1 <= k <= c, f"invalid top-k {k} for width {c}")
    orig_shape = logits.shape[:-1]
    flat = logits.detach().float().reshape(-1, c)
    # Sort descending by value, ascending by global ID on exact ties.
    n_rows = flat.shape[0]
    ids = torch.arange(id_offset, id_offset + c, dtype=torch.long, device=logits.device)
    # Stable argsort on negated logits preserves ascending index order on exact ties.
    order = torch.argsort(-flat, dim=-1, stable=True)[:, :k]
    vals_out = flat.gather(-1, order)
    ids_out = ids.unsqueeze(0).expand(n_rows, c).gather(-1, order)
    return vals_out.reshape(*orig_shape, k), ids_out.reshape(*orig_shape, k)


def tp3_sharded_topk(
    z: torch.Tensor,
    lm_head: torch.Tensor,
    topk: int,
    *,
    tp_ranks: int = 3,
    work_dtype: torch.dtype = FP,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 3-rank TP3-sharded LM head + deterministic top-k cross-rank merge.

    Uses split32_extents(vocab_size, tp_ranks) and deterministic lower-ID tie breaking so
    the merged top-k candidates are bit-identical to unsharded full-vocab top-k.
    """
    vocab_size = int(lm_head.shape[0])
    extents = split32_extents(vocab_size, tp_ranks)
    local_vals: list[torch.Tensor] = []
    local_ids: list[torch.Tensor] = []
    offset = 0
    for ext in extents:
        w_shard = lm_head[offset : offset + ext]
        lg_shard = _linear(z, w_shard, work_dtype).float()
        k_loc = min(topk, ext)
        v_loc, id_loc = deterministic_topk(lg_shard, k_loc, id_offset=offset)
        local_vals.append(v_loc)
        local_ids.append(id_loc)
        offset += ext

    merged_vals = torch.cat(local_vals, dim=-1)
    merged_ids = torch.cat(local_ids, dim=-1)
    # Sort by ascending global_id first, then stable-sort by descending score so exact
    # cross-rank ties deterministically pick the lower global token ID.
    orig_shape = merged_vals.shape[:-1]
    width = int(merged_vals.shape[-1])
    flat_v = merged_vals.reshape(-1, width)
    flat_i = merged_ids.reshape(-1, width)
    id_ord = torch.argsort(flat_i, dim=-1, stable=True)
    flat_v = flat_v.gather(-1, id_ord)
    flat_i = flat_i.gather(-1, id_ord)
    val_ord = torch.argsort(-flat_v, dim=-1, stable=True)[:, :topk]
    return (
        flat_v.gather(-1, val_ord).reshape(*orig_shape, topk),
        flat_i.gather(-1, val_ord).reshape(*orig_shape, topk),
    )


class DynamicDepthwiseConv2(nn.Module):
    """DFlash-2 2-tap dynamic depthwise convolution with shared per-group kernel deltas.

    Conv_k(x)_t = (w_0 + dk_{t,0}) * x_t + (w_1 + dk_{t,1}) * x_{t-1},
    with x_{-1} = 0 and dk shared across conv_group_size channels (16 channels/group).
    """

    def __init__(self, d_model: int, conv_group_size: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.conv_group_size = conv_group_size
        self.n_groups = d_model // conv_group_size
        self.base_w = nn.Parameter(torch.empty(2, d_model, dtype=FP))
        self.gate_proj = nn.Parameter(torch.empty(2 * self.n_groups, d_model, dtype=FP))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        with torch.no_grad():
            self.base_w[0].fill_(1.0)
            self.base_w[1].zero_()
            # Small non-zero init preserves near-identity at step 0 while keeping step-1 grads active.
            nn.init.normal_(self.gate_proj, mean=0.0, std=1e-3 / math.sqrt(self.d_model))

    def forward(self, x: torch.Tensor, work_dtype: torch.dtype) -> torch.Tensor:
        # x: [B, S, d]
        bsz, seq_len, d = x.shape
        deltas = _linear(x, self.gate_proj, work_dtype).float()  # [B, S, 2 * n_groups]
        deltas = deltas.view(bsz, seq_len, 2, self.n_groups, 1).expand(
            bsz, seq_len, 2, self.n_groups, self.conv_group_size
        ).reshape(bsz, seq_len, 2, d)
        k0 = self.base_w[0].float().view(1, 1, d) + deltas[:, :, 0, :]
        k1 = self.base_w[1].float().view(1, 1, d) + deltas[:, :, 1, :]
        xf = x.float()
        x_prev = F.pad(xf[:, :-1, :], (0, 0, 1, 0), value=0.0)
        out = k0 * xf + k1 * x_prev
        return out.to(work_dtype)


class HaloFlash2Layer(nn.Module):
    """Single DFlash-2 sparse-shared non-causal block diffusion layer."""

    def __init__(self, cfg: HaloFlash2Config) -> None:
        super().__init__()
        d = cfg.d_model
        kv_d = cfg.kv_shared_dim
        self.d_model = d
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.kv_shared_dim = kv_d

        self.attn_norm = nn.Parameter(torch.ones(d, dtype=FP))
        self.ffn_norm = nn.Parameter(torch.ones(d, dtype=FP))
        self.q_proj = nn.Parameter(torch.empty(d, d, dtype=FP))
        self.o_proj = nn.Parameter(torch.empty(d, d, dtype=FP))
        self.block_kv_down = nn.Parameter(torch.empty(kv_d, d, dtype=FP))
        self.kv_k_up = nn.Parameter(torch.empty(d, kv_d, dtype=FP))
        self.kv_v_up = nn.Parameter(torch.empty(d, kv_d, dtype=FP))

        self.gate_proj = nn.Parameter(torch.empty(cfg.d_ff, d, dtype=FP))
        self.up_proj = nn.Parameter(torch.empty(cfg.d_ff, d, dtype=FP))
        self.down_proj = nn.Parameter(torch.empty(d, cfg.d_ff, dtype=FP))

        self.conv_pre_attn = DynamicDepthwiseConv2(d, cfg.conv_group_size)
        self.conv_post_attn = DynamicDepthwiseConv2(d, cfg.conv_group_size)
        self.conv_pre_ffn = DynamicDepthwiseConv2(d, cfg.conv_group_size)
        self.conv_post_ffn = DynamicDepthwiseConv2(d, cfg.conv_group_size)

        self._reset_parameters(cfg.n_layers)

    def _reset_parameters(self, n_layers: int) -> None:
        d = self.d_model
        kv_d = self.kv_shared_dim
        dff = self.down_proj.shape[1]
        resid_scale = 1.0 / math.sqrt(2.0 * max(1, n_layers))
        nn.init.normal_(self.q_proj, mean=0.0, std=1.0 / math.sqrt(d))
        nn.init.normal_(self.o_proj, mean=0.0, std=resid_scale / math.sqrt(d))
        nn.init.normal_(self.block_kv_down, mean=0.0, std=1.0 / math.sqrt(d))
        nn.init.normal_(self.kv_k_up, mean=0.0, std=1.0 / math.sqrt(kv_d))
        nn.init.normal_(self.kv_v_up, mean=0.0, std=1.0 / math.sqrt(kv_d))
        nn.init.normal_(self.gate_proj, mean=0.0, std=1.0 / math.sqrt(d))
        nn.init.normal_(self.up_proj, mean=0.0, std=1.0 / math.sqrt(d))
        nn.init.normal_(self.down_proj, mean=0.0, std=resid_scale / math.sqrt(dff))

    def forward(
        self,
        x: torch.Tensor,
        cond_i: torch.Tensor,
        shared_kv_i: torch.Tensor,
        shared_mask_i: torch.Tensor,
        work_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Forward pass for one layer.

        x: [B, S, d]
        cond_i: [B, d] depth-gated 4-tap conditioning vector for layer i
        shared_kv_i: [B, K_SHARED_POS, kv_shared_dim] fixed 640 YOCO Layer-20 KV rows
        shared_mask_i: [B, K_SHARED_POS] bool mask (True = valid causal context)
        """
        bsz, seq_len, d = x.shape
        k_shared = int(shared_kv_i.shape[1])

        # Depth-gated conditioning injection + pre-attention dynamic depthwise conv.
        h_in = (x.float() + cond_i.float().unsqueeze(1)).to(work_dtype)
        u = self.conv_pre_attn(rms_norm(h_in, self.attn_norm), work_dtype)

        # Shared 512-d latent KV path: concatenate 640 cached YOCO positions + B block slots.
        block_kv_lat = _linear(u, self.block_kv_down, work_dtype)  # [B, S, kv_d]
        kv_lat = torch.cat([shared_kv_i.to(work_dtype), block_kv_lat], dim=1)  # [B, 640+S, kv_d]

        q = _linear(u, self.q_proj, work_dtype).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = _linear(kv_lat, self.kv_k_up, work_dtype).view(bsz, k_shared + seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = _linear(kv_lat, self.kv_v_up, work_dtype).view(bsz, k_shared + seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Non-causal block attention over all valid shared KV positions + all S block positions.
        scale = self.head_dim**-0.5
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        invalid_shared = (~shared_mask_i).view(bsz, 1, 1, k_shared)
        scores = torch.cat(
            [
                scores[..., :k_shared].masked_fill(invalid_shared, -torch.inf),
                scores[..., k_shared:],
            ],
            dim=-1,
        )
        probs = scores.softmax(dim=-1)
        attn_out = torch.matmul(probs, v.float()).to(work_dtype)
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, d)
        attn_out = self.conv_post_attn(_linear(attn_out, self.o_proj, work_dtype), work_dtype)
        x = (x.float() + attn_out.float()).to(work_dtype)

        # SwiGLU FFN with pre/post dynamic depthwise conv.
        f = self.conv_pre_ffn(rms_norm(x, self.ffn_norm), work_dtype)
        gate = F.silu(_linear(f, self.gate_proj, work_dtype).float())
        up = _linear(f, self.up_proj, work_dtype).float()
        ffn_out = self.conv_post_ffn(_linear((gate * up).to(work_dtype), self.down_proj, work_dtype), work_dtype)
        return (x.float() + ffn_out.float()).to(work_dtype)


class BilinearPathSelector(nn.Module):
    """DFlash-2 parallel bilinear path selector over top-M candidates per slot.

    S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)> / sqrt(rank)
    Scores all K * M * M adjacent pairs in one parallel pass, then runs a deterministic
    path walk (greedy forward or exact Viterbi DP) suitable for exact OneHot verification.
    """

    def __init__(self, cfg: HaloFlash2Config) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.d_head = cfg.d_head
        self.rank = cfg.selector_rank
        self.topk = cfg.selector_topk

        self.w_a = nn.Parameter(torch.empty(self.rank, self.d_head, dtype=FP))
        self.w_b = nn.Parameter(torch.empty(self.rank, self.d_head, dtype=FP))
        self.w_h = nn.Parameter(torch.empty(self.rank, self.d_model, dtype=FP))
        self.b_h = nn.Parameter(torch.zeros(self.rank, dtype=FP))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.w_a, mean=0.0, std=0.05 / math.sqrt(self.d_head))
        nn.init.normal_(self.w_b, mean=0.0, std=0.05 / math.sqrt(self.d_head))
        nn.init.normal_(self.w_h, mean=0.0, std=0.05 / math.sqrt(self.d_model))
        nn.init.zeros_(self.b_h)

    def _h_gate(self, h_slots: torch.Tensor, work_dtype: torch.dtype) -> torch.Tensor:
        # h_slots: [B, K, d_model] -> [B, K, rank] FP32
        return _linear(h_slots, self.w_h, work_dtype).float() + self.b_h.float().view(1, 1, -1)

    def score_slot0(
        self,
        anchor_head_vec: torch.Tensor,
        cand0_head_vecs: torch.Tensor,
        cand0_unary: torch.Tensor,
        h_slot0: torch.Tensor,
        work_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Score slot-0 top-M candidates conditioned on fixed anchor token: [B, M] FP32."""
        a_vec = _linear(anchor_head_vec, self.w_a, work_dtype).float()  # [B, r]
        b_vecs = _linear(cand0_head_vecs, self.w_b, work_dtype).float()  # [B, M, r]
        h_vec = (_linear(h_slot0, self.w_h, work_dtype).float() + self.b_h.float())  # [B, r]
        ah = a_vec * h_vec  # [B, r]
        pair = torch.einsum("br,bmr->bm", ah, b_vecs) * (self.rank**-0.5)
        return cand0_unary.float() + pair

    def score_adjacent_pairs(
        self,
        prev_cand_vecs: torch.Tensor,
        cur_cand_vecs: torch.Tensor,
        cur_unary: torch.Tensor,
        h_slots: torch.Tensor,
        work_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Score ALL (K-1) * M * M adjacent pairs in parallel: [B, K-1, M, M] FP32."""
        a_vecs = _linear(prev_cand_vecs, self.w_a, work_dtype).float()  # [B, K-1, M, r]
        b_vecs = _linear(cur_cand_vecs, self.w_b, work_dtype).float()   # [B, K-1, M, r]
        h_vecs = self._h_gate(h_slots, work_dtype)                      # [B, K-1, r]
        ah = a_vecs * h_vecs.unsqueeze(2)                               # [B, K-1, M, r]
        pair = torch.einsum("bkar,bkcr->bkac", ah, b_vecs) * (self.rank**-0.5)
        return cur_unary.float().unsqueeze(2) + pair

    def score_given_prev(
        self,
        prev_vecs: torch.Tensor,
        cand_vecs: torch.Tensor,
        cand_unary: torch.Tensor,
        h_slots: torch.Tensor,
        work_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Teacher-forced selector logits [B, K, M] given exact previous token vectors [B, K, d_head]."""
        a_vecs = _linear(prev_vecs, self.w_a, work_dtype).float()      # [B, K, r]
        b_vecs = _linear(cand_vecs, self.w_b, work_dtype).float()      # [B, K, M, r]
        h_vecs = self._h_gate(h_slots, work_dtype)                     # [B, K, r]
        ah = a_vecs * h_vecs                                           # [B, K, r]
        pair = torch.einsum("bkr,bkmr->bkm", ah, b_vecs) * (self.rank**-0.5)
        return cand_unary.float() + pair

    @torch.no_grad()
    def walk_deterministic(
        self,
        slot0_scores: torch.Tensor,
        pair_scores: torch.Tensor | None,
        cand_global_ids: torch.Tensor,
        *,
        mode: str = "deterministic_onehot_greedy",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic path selection over top-M candidates with lower-ID tie breaking.

        slot0_scores: [B, M]
        pair_scores: [B, K-1, M, M] or None when K == 1
        cand_global_ids: [B, K, M] int64 global token IDs
        Returns (chosen_global_ids [B, K] int64, chosen_local_idx [B, K] int64).
        """
        bsz, k_slots, m_cand = cand_global_ids.shape
        device = cand_global_ids.device

        def pick_best(scores_row: torch.Tensor, ids_row: torch.Tensor) -> torch.Tensor:
            # Deterministic tie break: higher score first, lower global token ID first.
            id_ord = torch.argsort(ids_row, dim=-1, stable=True)
            s_sorted = scores_row.gather(-1, id_ord)
            best_pos = torch.argmax(s_sorted, dim=-1, keepdim=True)
            return id_ord.gather(-1, best_pos).squeeze(-1)

        if mode == "deterministic_onehot_greedy" or k_slots == 1:
            local_idxs = [pick_best(slot0_scores, cand_global_ids[:, 0, :])]
            if k_slots > 1:
                assert pair_scores is not None
                b_idx = torch.arange(bsz, device=device)
                for t in range(1, k_slots):
                    prev_m = local_idxs[-1]
                    step_scores = pair_scores[b_idx, t - 1, prev_m, :]  # [B, M]
                    local_idxs.append(pick_best(step_scores, cand_global_ids[:, t, :]))
            chosen_local = torch.stack(local_idxs, dim=1)
        elif mode == "deterministic_onehot_viterbi":
            assert pair_scores is not None
            dp = slot0_scores.clone()  # [B, M]
            backptr = torch.zeros((bsz, k_slots - 1, m_cand), dtype=torch.long, device=device)
            for t in range(1, k_slots):
                # total[b, a, c] = dp[b, a] + pair_scores[b, t-1, a, c]
                total = dp.unsqueeze(-1) + pair_scores[:, t - 1, :, :]  # [B, M_prev, M_cur]
                # Break ties deterministically by lower previous candidate global ID.
                prev_ids = cand_global_ids[:, t - 1, :]  # [B, M_prev]
                id_ord = torch.argsort(prev_ids, dim=-1, stable=True)  # [B, M_prev]
                total_ord = total.gather(1, id_ord.unsqueeze(-1).expand(-1, -1, m_cand))
                best_ord = torch.argmax(total_ord, dim=1)  # [B, M_cur]
                best_prev = id_ord.gather(1, best_ord)
                dp = total_ord.gather(1, best_ord.unsqueeze(1)).squeeze(1)
                backptr[:, t - 1, :] = best_prev
            last_m = pick_best(dp, cand_global_ids[:, k_slots - 1, :])
            rev = [last_m]
            b_idx = torch.arange(bsz, device=device)
            for t in range(k_slots - 2, -1, -1):
                rev.append(backptr[b_idx, t, rev[-1]])
            rev.reverse()
            chosen_local = torch.stack(rev, dim=1)
        else:
            raise ValueError(f"unsupported selector walk mode {mode!r}")

        chosen_global = cand_global_ids.gather(2, chosen_local.unsqueeze(-1)).squeeze(-1)
        return chosen_global, chosen_local


class HaloFlash2(nn.Module):
    """Real 4-layer K=10..16 HaloFlash-2 speculative drafter with YOCO Layer-20 KV sharing."""

    def __init__(
        self,
        cfg: HaloFlash2Config,
        *,
        shortlist_ids: torch.Tensor | None = None,
        compute_dtype: torch.dtype = FP,
        enforce_size_limit: bool = True,
    ) -> None:
        super().__init__()
        require(compute_dtype in (BF, FP), "compute_dtype must be bfloat16 or float32")
        self.cfg = cfg
        self.compute_dtype = compute_dtype

        d = cfg.d_model
        L = cfg.n_layers
        B = cfg.block_size
        out_vocab = cfg.out_vocab

        # 1. Four-tap target conditioning ({8, 14, 20, 39}) + bottleneck + per-layer depth gates.
        self.tap_proj = nn.Parameter(torch.empty(cfg.n_target_taps, cfg.d_tap_bottleneck, cfg.hidden_size, dtype=FP))
        self.fc_fuse = nn.Parameter(torch.empty(d, cfg.n_target_taps * cfg.d_tap_bottleneck, dtype=FP))
        self.fc_norm = nn.Parameter(torch.ones(d, dtype=FP))
        self.depth_alpha = nn.Parameter(torch.zeros(L, cfg.n_target_taps, dtype=FP))
        self.depth_norm = nn.Parameter(torch.ones(L, d, dtype=FP))

        # 2. Input token embedding + optional projection + B block slot embeddings.
        if cfg.tie_embeddings:
            self.register_parameter("anchor_embed", None)
        else:
            self.anchor_embed = nn.Parameter(torch.empty(out_vocab, cfg.d_emb, dtype=FP))

        if cfg.d_emb != d:
            self.emb_proj = nn.Parameter(torch.empty(d, cfg.d_emb, dtype=FP))
        else:
            self.register_parameter("emb_proj", None)

        self.slot_pos = nn.Parameter(torch.empty(B, d, dtype=FP))

        # 3. Four sparse-shared DFlash-2 layers.
        self.layers = nn.ModuleList([HaloFlash2Layer(cfg) for _ in range(L)])

        # 4. Parallel bilinear path selector.
        self.selector = BilinearPathSelector(cfg)

        # 5. Compact LM head.
        self.final_norm = nn.Parameter(torch.ones(d, dtype=FP))
        if cfg.d_head != d:
            self.head_proj = nn.Parameter(torch.empty(cfg.d_head, d, dtype=FP))
        else:
            self.register_parameter("head_proj", None)
        self.lm_head = nn.Parameter(torch.empty(out_vocab, cfg.d_head, dtype=FP))

        # Optional shortlist mapping buffer.
        if cfg.vocab_mode == "shortlist32k":
            sl = (
                torch.arange(cfg.shortlist_size, dtype=torch.int32)
                if shortlist_ids is None
                else shortlist_ids.detach().cpu().to(torch.int32).contiguous()
            )
            self.register_buffer("shortlist_ids", sl, persistent=True)
            self.register_buffer(
                "vocab_to_shortlist",
                torch.full((cfg.vocab_size,), cfg.shortlist_size, dtype=torch.long),
                persistent=False,
            )
            self.set_shortlist(sl)
        else:
            require(shortlist_ids is None, "shortlist_ids must be None for zero-OOV full-vocab modes")
            self.register_buffer("shortlist_ids", None, persistent=False)
            self.register_buffer("vocab_to_shortlist", None, persistent=False)

        self._reset_parameters()

        if enforce_size_limit:
            per_rank_bytes = self.per_rank_export_bytes(export_dtype=BF)
            require(
                per_rank_bytes <= cfg.max_total_bytes,
                f"HaloFlash-2 per-rank BF16 size {per_rank_bytes} B exceeds cap {cfg.max_total_bytes} B",
            )

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.tap_proj, mean=0.0, std=1.0 / math.sqrt(self.cfg.hidden_size))
        nn.init.normal_(
            self.fc_fuse,
            mean=0.0,
            std=1.0 / math.sqrt(self.cfg.n_target_taps * self.cfg.d_tap_bottleneck),
        )
        nn.init.ones_(self.fc_norm)
        nn.init.zeros_(self.depth_alpha)
        nn.init.ones_(self.depth_norm)
        if self.anchor_embed is not None:
            nn.init.normal_(self.anchor_embed, mean=0.0, std=1.0 / math.sqrt(self.cfg.d_emb))
        if self.emb_proj is not None:
            nn.init.normal_(self.emb_proj, mean=0.0, std=1.0 / math.sqrt(self.cfg.d_emb))
        nn.init.normal_(self.slot_pos, mean=0.0, std=0.02)
        nn.init.ones_(self.final_norm)
        if self.head_proj is not None:
            nn.init.normal_(self.head_proj, mean=0.0, std=1.0 / math.sqrt(self.cfg.d_model))
        nn.init.normal_(self.lm_head, mean=0.0, std=1.0 / math.sqrt(self.cfg.d_head))

    def set_shortlist(self, shortlist_ids: torch.Tensor) -> None:
        require(self.cfg.vocab_mode == "shortlist32k", "set_shortlist requires shortlist32k mode")
        sl = shortlist_ids.detach().to(device=self.shortlist_ids.device, dtype=torch.int32).contiguous()
        require(sl.shape == (self.cfg.shortlist_size,), "shortlist_ids shape mismatch")
        sl_long = sl.long()
        require(
            (sl_long >= 0).all().item() and (sl_long < self.cfg.vocab_size).all().item(),
            "shortlist_ids out of range",
        )
        require(int(sl_long.unique().numel()) == self.cfg.shortlist_size, "duplicate token in shortlist")
        self.shortlist_ids.copy_(sl)
        self.rebuild_shortlist_lookup()

    def rebuild_shortlist_lookup(self) -> None:
        if self.cfg.vocab_mode != "shortlist32k":
            return
        lut = torch.full(
            (self.cfg.vocab_size,),
            self.cfg.shortlist_size,
            dtype=torch.long,
            device=self.shortlist_ids.device,
        )
        lut[self.shortlist_ids.long()] = torch.arange(
            self.cfg.shortlist_size, dtype=torch.long, device=self.shortlist_ids.device
        )
        self.vocab_to_shortlist.copy_(lut)

    def shortlist_set(self) -> set[int] | None:
        if self.cfg.vocab_mode != "shortlist32k":
            return None
        return set(self.shortlist_ids.detach().cpu().tolist())

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def export_size_bytes(self, export_dtype: torch.dtype = BF) -> int:
        from .config import is_fp32_export_param

        elem_size = torch.tensor([], dtype=export_dtype).element_size()
        total = 0
        for name, param in self.named_parameters():
            total += param.numel() * (4 if is_fp32_export_param(name) else elem_size)
        if self.shortlist_ids is not None:
            total += self.shortlist_ids.numel() * 4
        return total

    def per_rank_export_bytes(self, export_dtype: torch.dtype = BF) -> int:
        total = self.export_size_bytes(export_dtype=export_dtype)
        if self.cfg.vocab_mode != "full_tp3":
            return total
        elem_size = torch.tensor([], dtype=export_dtype).element_size()
        lm_bytes = self.lm_head.numel() * elem_size
        max_shard = max(split32_extents(self.cfg.out_vocab, self.cfg.tp_ranks)) * self.cfg.d_head * elem_size
        return total - lm_bytes + max_shard

    def _map_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        tok = tokens.long()
        if self.cfg.vocab_mode == "shortlist32k":
            return self.vocab_to_shortlist[tok]
        return tok

    def _embed_input_token(self, tokens: torch.Tensor, work_dtype: torch.dtype) -> torch.Tensor:
        idx = self._map_tokens(tokens)
        table = self.lm_head if self.cfg.tie_embeddings else self.anchor_embed
        assert table is not None
        emb = F.embedding(idx, table.to(work_dtype))
        if self.emb_proj is not None:
            emb = _linear(emb, self.emb_proj, work_dtype)
        return emb

    def _head_token_vec(self, tokens: torch.Tensor, work_dtype: torch.dtype) -> torch.Tensor:
        idx = self._map_tokens(tokens)
        return F.embedding(idx, self.lm_head.to(work_dtype))

    def encode_taps(self, taps: torch.Tensor, work_dtype: torch.dtype) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Project 4 target taps {8,14,20,39} -> base c_t [B, d] and per-layer depth-gated g_t^(i)."""
        bsz = taps.shape[0]
        require(
            taps.ndim == 3 and taps.shape[1] == self.cfg.n_target_taps and taps.shape[2] == self.cfg.hidden_size,
            f"expected taps [B, {self.cfg.n_target_taps}, {self.cfg.hidden_size}], got {tuple(taps.shape)}",
        )
        # Per-tap unit RMSNorm (no extra params) -> 5120 -> 256 bottleneck projection.
        tf = taps.float()
        t_unit = (tf * torch.rsqrt(tf.square().mean(dim=-1, keepdim=True) + 1e-6)).to(work_dtype)
        # tap_proj: [4, 256, H]
        z_taps = torch.einsum("bth,trh->btr", t_unit, self.tap_proj.to(work_dtype))  # [B, 4, 256]
        z_flat = z_taps.reshape(bsz, -1)
        c_base = rms_norm(_linear(z_flat, self.fc_fuse, work_dtype), self.fc_norm)

        # Per-layer depth gates: g_t^(i) = RMSNorm(c_base + W_fc(alpha^(i) * z_taps), depth_norm[i]).
        layer_conds: list[torch.Tensor] = []
        for i in range(self.cfg.n_layers):
            scaled = (z_taps.float() * self.depth_alpha[i].float().view(1, self.cfg.n_target_taps, 1)).to(work_dtype)
            delta = _linear(scaled.reshape(bsz, -1), self.fc_fuse, work_dtype)
            g_i = rms_norm((c_base.float() + delta.float()).to(work_dtype), self.depth_norm[i])
            layer_conds.append(g_i)
        return c_base, layer_conds

    def encode_trunk(
        self,
        taps: torch.Tensor,
        anchor_token: torch.Tensor,
        shared_kv: torch.Tensor,
        shared_mask: torch.Tensor,
        *,
        fixed_prefix_tokens: torch.Tensor | None = None,
        fixed_prefix_mask: torch.Tensor | None = None,
        work_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run 4-layer sparse-shared DFlash-2 trunk over B = K + 1 parallel block slots.

        Returns (h_draft [B, K, d_model], z_head [B, K, d_head]).
        """
        bsz = int(taps.shape[0])
        L = self.cfg.n_layers
        k_shared = self.cfg.k_shared_pos
        B = self.cfg.block_size
        require(anchor_token.shape == (bsz,), f"expected anchor_token [{bsz}], got {tuple(anchor_token.shape)}")
        require(
            shared_kv.shape == (bsz, L, k_shared, self.cfg.kv_shared_dim),
            f"expected shared_kv [{bsz}, {L}, {k_shared}, {self.cfg.kv_shared_dim}], got {tuple(shared_kv.shape)}",
        )
        require(
            shared_mask.shape == (bsz, L, k_shared) and shared_mask.dtype == torch.bool,
            "invalid shared_mask shape/dtype",
        )

        c_base, layer_conds = self.encode_taps(taps, work_dtype)

        # Build B-slot block input: row 0 = anchor token emb + slot_pos[0] + c_base;
        # rows 1..K = learned mask slot_pos[1..K] + c_base (plus optional fixed Tier 0/1 prefix tokens).
        x = (c_base.float().unsqueeze(1) + self.slot_pos.float().unsqueeze(0)).to(work_dtype)  # [B, B_blk, d]
        anchor_emb = self._embed_input_token(anchor_token, work_dtype)  # [B, d]
        x = torch.cat(
            [(x[:, 0, :].float() + anchor_emb.float()).unsqueeze(1).to(work_dtype), x[:, 1:, :]],
            dim=1,
        )
        if fixed_prefix_tokens is not None and fixed_prefix_mask is not None:
            require(
                fixed_prefix_tokens.shape == (bsz, self.cfg.k_slots)
                and fixed_prefix_mask.shape == (bsz, self.cfg.k_slots),
                "bad fixed_prefix shape",
            )
            pref_emb = self._embed_input_token(fixed_prefix_tokens, work_dtype)
            m_f = fixed_prefix_mask.unsqueeze(-1).float()
            x_draft = (x[:, 1:, :].float() + m_f * pref_emb.float()).to(work_dtype)
            x = torch.cat([x[:, :1, :], x_draft], dim=1)

        for i, layer in enumerate(self.layers):
            x = layer(x, layer_conds[i], shared_kv[:, i], shared_mask[:, i], work_dtype)

        h_draft = rms_norm(x[:, 1:, :], self.final_norm)  # [B, K, d_model]
        z_head = _linear(h_draft, self.head_proj, work_dtype) if self.head_proj is not None else h_draft
        return h_draft, z_head

    def forward(
        self,
        taps: torch.Tensor,
        anchor_token: torch.Tensor,
        shared_kv: torch.Tensor,
        shared_mask: torch.Tensor,
        *,
        fixed_prefix_tokens: torch.Tensor | None = None,
        fixed_prefix_mask: torch.Tensor | None = None,
        prev_tokens: torch.Tensor | None = None,
        return_aux: bool = False,
        compute_dtype: torch.dtype | None = None,
        use_tp3_sharded_topk: bool = False,
    ) -> torch.Tensor | dict[str, Any]:
        """Forward pass returning FP32 unary logits [B, K, out_vocab] (and optional selector aux)."""
        work_dtype = self.compute_dtype if compute_dtype is None else compute_dtype
        require(work_dtype in (BF, FP), "compute_dtype must be bfloat16 or float32")

        h_draft, z_head = self.encode_trunk(
            taps,
            anchor_token,
            shared_kv,
            shared_mask,
            fixed_prefix_tokens=fixed_prefix_tokens,
            fixed_prefix_mask=fixed_prefix_mask,
            work_dtype=work_dtype,
        )
        unary_logits = _linear(z_head, self.lm_head, work_dtype).float()  # [B, K, out_vocab]
        if not return_aux:
            return unary_logits

        valid_v = self.cfg.valid_vocab
        m_cand = self.cfg.selector_topk
        if use_tp3_sharded_topk and self.cfg.vocab_mode == "full_tp3":
            top_vals, cand_global = tp3_sharded_topk(
                z_head, self.lm_head, m_cand, tp_ranks=self.cfg.tp_ranks, work_dtype=work_dtype
            )
            cand_local = cand_global
        else:
            top_vals, cand_local = deterministic_topk(unary_logits[..., :valid_v], m_cand, id_offset=0)
            cand_global = (
                self.shortlist_ids[cand_local].long()
                if self.cfg.vocab_mode == "shortlist32k"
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

        if prev_tokens is not None:
            bsz = int(taps.shape[0])
            require(prev_tokens.shape == (bsz, self.cfg.k_slots), "prev_tokens shape mismatch")
            # Top-M unary scores & candidate vectors for Stage-1/2 bilinear selector training.
            prev_vecs = self._head_token_vec(prev_tokens, work_dtype)
            cand_vecs = F.embedding(cand_local, self.lm_head.to(work_dtype))
            sel_logits = self.selector.score_given_prev(
                prev_vecs, cand_vecs, top_vals, h_draft, work_dtype
            )
            out["selector_logits"] = sel_logits

        return out

    @torch.no_grad()
    def propose_deterministic(
        self,
        taps: torch.Tensor,
        anchor_token: torch.Tensor,
        shared_kv: torch.Tensor,
        shared_mask: torch.Tensor,
        *,
        use_selector: bool = True,
        use_tp3_sharded_topk: bool | None = None,
        selector_mode: str | None = None,
        compute_dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """Deterministic proposal path for exact OneHot verification (T=0 and T>0).

        Returns dict with:
          proposals: [B, K] int64 global token IDs
          unary_proposals: [B, K] int64 global token IDs (selector ablation baseline)
          c1: [B] float32 slot-0 top-1 confidence (for MoE-Dcut / Sequoia gate telemetry)
          c2: [B] float32 slot-0 top-2 confidence
        """
        work_dtype = self.compute_dtype if compute_dtype is None else compute_dtype
        sharded = (self.cfg.vocab_mode == "full_tp3") if use_tp3_sharded_topk is None else use_tp3_sharded_topk
        sel_mode = self.cfg.selector_mode if selector_mode is None else selector_mode

        h_draft, z_head = self.encode_trunk(
            taps, anchor_token, shared_kv, shared_mask, work_dtype=work_dtype
        )
        valid_v = self.cfg.valid_vocab
        m_cand = self.cfg.selector_topk

        if sharded and self.cfg.vocab_mode == "full_tp3":
            top_vals, cand_global = tp3_sharded_topk(
                z_head, self.lm_head, m_cand, tp_ranks=self.cfg.tp_ranks, work_dtype=work_dtype
            )
            cand_local = cand_global
            # Softmax over top-M for approximate c1/c2 telemetry without full-vocab gather.
            slot0_probs = top_vals[:, 0, :].softmax(dim=-1)
        else:
            unary_logits = _linear(z_head, self.lm_head, work_dtype).float()
            top_vals, cand_local = deterministic_topk(unary_logits[..., :valid_v], m_cand, id_offset=0)
            cand_global = (
                self.shortlist_ids[cand_local].long()
                if self.cfg.vocab_mode == "shortlist32k"
                else cand_local
            )
            full_probs0 = unary_logits[:, 0, :].softmax(dim=-1)
            slot0_probs = full_probs0.gather(-1, cand_local[:, 0, :2])

        unary_proposals = cand_global[:, :, 0]
        c1 = slot0_probs[:, 0]
        c2 = slot0_probs[:, 1] if slot0_probs.shape[-1] > 1 else torch.zeros_like(c1)

        if not use_selector:
            return {
                "proposals": unary_proposals,
                "unary_proposals": unary_proposals,
                "cand_global_ids": cand_global,
                "c1": c1,
                "c2": c2,
            }

        anchor_vec = self._head_token_vec(anchor_token, work_dtype)
        cand_vecs = F.embedding(cand_local, self.lm_head.to(work_dtype))  # [B, K, M, d_head]
        slot0_scores = self.selector.score_slot0(
            anchor_vec, cand_vecs[:, 0], top_vals[:, 0], h_draft[:, 0], work_dtype
        )
        pair_scores = None
        if self.cfg.k_slots > 1:
            pair_scores = self.selector.score_adjacent_pairs(
                cand_vecs[:, :-1], cand_vecs[:, 1:], top_vals[:, 1:], h_draft[:, 1:], work_dtype
            )
        chosen_global, chosen_local = self.selector.walk_deterministic(
            slot0_scores, pair_scores, cand_global, mode=sel_mode
        )
        return {
            "proposals": chosen_global,
            "unary_proposals": unary_proposals,
            "cand_global_ids": cand_global,
            "chosen_local": chosen_local,
            "c1": c1,
            "c2": c2,
        }

    @torch.no_grad()
    def propose_for_anchor(
        self,
        trace: Trace2Data,
        anchor: int,
        *,
        device: torch.device | str | None = None,
        use_selector: bool = True,
        use_tp3_sharded_topk: bool | None = None,
        compute_dtype: torch.dtype | None = None,
    ) -> list[int]:
        dev = next(self.parameters()).device if device is None else torch.device(device)
        inp = trace.causal_anchor_inputs(anchor)
        taps = torch.from_numpy(inp["taps"]).unsqueeze(0).to(dev)
        tok = torch.tensor([inp["anchor_token"]], dtype=torch.long, device=dev)
        skv = torch.from_numpy(inp["shared_kv"]).unsqueeze(0).to(dev)
        smask = torch.from_numpy(inp["shared_mask"]).unsqueeze(0).to(dev)
        res = self.propose_deterministic(
            taps,
            tok,
            skv,
            smask,
            use_selector=use_selector,
            use_tp3_sharded_topk=use_tp3_sharded_topk,
            compute_dtype=compute_dtype,
        )
        return res["proposals"][0].detach().cpu().tolist()
