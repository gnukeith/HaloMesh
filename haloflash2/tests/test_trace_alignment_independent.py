"""Independent P8 QA tests for DF2TRC2 capture, chronology, loss math, guards, and OneHot.

CPU-only and deterministic. Torch is optional; torch-dependent objective/verifier tests are
skipped when torch is unavailable, while stdlib/NumPy math oracles still exercise the exact
codec, reference distillation math, manifest boundaries, and guard fail-closed behavior.
"""

from __future__ import annotations

from collections import Counter
import contextlib
import copy
from fractions import Fraction
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from haloflash2 import config as hf_cfg
from haloflash2 import guard_bridge as gb
from haloflash2 import ref_numpy as rnp
from haloflash2 import trace_df2trc2 as t2
from haloflash2.safetensors_io import (
    bf16_u16_to_fp32,
    fp32_to_bf16_u16,
    sha256_bytes,
    sha256_file,
)

try:  # optional; only the explicitly skipped torch tests need it
    import torch
except Exception:  # pragma: no cover - depends on host venv
    torch = None


@contextlib.contextmanager
def private_temp_dir(prefix: str):
    with tempfile.TemporaryDirectory(prefix=prefix) as d:
        os.chmod(d, 0o700)
        yield Path(d)


def _bf16(arr: np.ndarray) -> np.ndarray:
    return fp32_to_bf16_u16(np.asarray(arr, dtype=np.float32))


def make_tiny_trace(
    *,
    prompt: int = 3,
    n: int = 10,
    seed: int = 1,
    full: bool = False,
    teacher_k: int = 4,
    synthetic: bool = True,
    vocab_size: int = 64,
    hidden_size: int = 4,
    kv_shared_dim: int = 2,
    k_window: int = 3,
    k_index_topk: int = 8,
    sample_temp: float | None = None,
    with_pre_norm: bool = False,
    category: str = "chat",
    split: str = "train",
    trace_id: str = "tiny",
    greedy_teacher: bool = True,
) -> t2.Trace2Data:
    """Small-dimension DF2TRC2 trace with row-coded, finite, non-zero features."""
    rng = np.random.default_rng(seed)
    span = vocab_size - 8
    tokens = np.array([((i * 7 + 5 + seed) % span) + 3 for i in range(n)], dtype=np.int64)
    # Ensure completions never hit EOS (1) and stay inside vocab.
    assert int(tokens.min()) >= 3 and int(tokens.max()) < vocab_size - 1
    c = n - prompt + 1
    h_rows = n if full else c
    win_origin = max(prompt - k_window, 0)
    w_len = n - win_origin

    tap_grid = 1.0 + (np.arange(t2.N_TAPS * h_rows * hidden_size) % 11).reshape(
        t2.N_TAPS, h_rows, hidden_size
    ) * 0.125
    kv_grid = 0.5 + (np.arange(n * kv_shared_dim) % 7).reshape(n, kv_shared_dim) * 0.125
    win_grid = 0.25 + (np.arange(t2.N_STAGES * w_len * kv_shared_dim) % 13).reshape(
        t2.N_STAGES, w_len, kv_shared_dim
    ) * 0.0625

    picks = np.full((t2.N_STAGES, c, k_index_topk), -1, dtype=np.int32)
    for idx in range(c):
        time = prompt + idx
        cnt = min(time, k_index_topk)
        for st in range(t2.N_STAGES):
            picks[st, idx, :cnt] = np.arange(cnt - 1, -1, -1, dtype=np.int32)

    teacher_ids = None
    teacher_logp = None
    if teacher_k > 0:
        assert vocab_size >= teacher_k + 2
        assert teacher_k >= 1
        if teacher_k == 1:
            probs = np.array([0.9], dtype=np.float64)
            tail = 0.1
        else:
            probs = np.array([0.45] + [0.45 / (teacher_k - 1)] * (teacher_k - 1), dtype=np.float64)
            tail = 0.1
        row_logp = np.log(np.concatenate([probs, [tail]])).astype(np.float32)
        assert abs(float(np.logaddexp.reduce(row_logp.astype(np.float64)))) < 2e-5
        teacher_ids = np.zeros((n, teacher_k), dtype=np.int64)
        teacher_logp = np.tile(row_logp, (n, 1))
        for pos in range(n):
            if greedy_teacher and pos + 1 < n:
                top1 = int(tokens[pos + 1])
            elif greedy_teacher:
                top1 = vocab_size - 3
            else:
                top1 = int((tokens[pos] + 5) % (vocab_size - 2)) + 0
                if top1 == 1:
                    top1 = 2
            used = {top1}
            teacher_ids[pos, 0] = top1
            cand = 0
            for j in range(1, teacher_k):
                while cand in used:
                    cand += 1
                teacher_ids[pos, j] = cand
                used.add(cand)
                cand += 1
            assert int(teacher_ids[pos].max()) < vocab_size

    trace = t2.Trace2Data(
        prompt=prompt,
        tokens=tokens,
        taps_bf16=_bf16(tap_grid),
        global_kv_bf16=_bf16(kv_grid),
        windows_bf16=_bf16(win_grid),
        picks=picks,
        pre_norm_bf16=_bf16(np.arange(h_rows * hidden_size).reshape(h_rows, hidden_size) / 8.0)
        if with_pre_norm
        else None,
        teacher_ids=teacher_ids,
        teacher_logp=teacher_logp,
        sample_temp=sample_temp,
        sample_top_p=1.0 if sample_temp is not None else None,
        sample_top_k=0 if sample_temp is not None else None,
        full=full,
        synthetic=synthetic,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        kv_shared_dim=kv_shared_dim,
        k_window=k_window,
        k_index_topk=k_index_topk,
        category=category,
        split=split,
        trace_id=trace_id,
    )
    trace.validate(allow_tiny_dims=True)
    return trace


# ---------------------------------------------------------------------------
# Independent math oracles (not calling the implementation under test)
# ---------------------------------------------------------------------------


def oracle_dpace_weights(
    confidence: np.ndarray,
    *,
    alpha: float = 0.5,
    slot_mask: np.ndarray | None = None,
    pos_weights: np.ndarray | None = None,
) -> np.ndarray:
    conf = np.asarray(confidence, dtype=np.float64)
    factors = (1.0 - alpha) * conf + alpha
    valid = np.ones_like(conf, dtype=bool) if slot_mask is None else np.asarray(slot_mask, dtype=bool)
    factors = np.where(valid, factors, 1.0)  # masked positions must not change survival
    prefix = np.cumprod(factors, axis=-1)
    prefix = np.where(valid, prefix, 0.0)
    weights = np.cumsum(prefix[..., ::-1], axis=-1)[..., ::-1]
    weights = np.where(valid, weights, 0.0)
    if pos_weights is not None:
        weights = weights * np.asarray(pos_weights, dtype=np.float64).reshape(
            (1,) * (weights.ndim - 1) + (weights.shape[-1],)
        )
        if slot_mask is not None:
            weights = np.where(valid, weights, 0.0)
    return weights


def oracle_distill_full(
    student_logits: np.ndarray,
    labels: np.ndarray,
    teacher_ids: np.ndarray,
    teacher_logp: np.ndarray,
    *,
    slot_mask: np.ndarray | None = None,
    pos_weights: np.ndarray | None = None,
    alpha: float = 0.5,
    kl_weight: float = 0.7,
    ce_weight: float = 0.3,
) -> dict[str, np.ndarray | float]:
    s = np.asarray(student_logits, dtype=np.float64)
    bsz, k_slots, vocab = s.shape
    tk = teacher_ids.shape[2]
    z = s - s.max(axis=-1, keepdims=True)
    logq = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    q = np.exp(logq)
    conf = np.exp(
        logq[
            np.arange(bsz)[:, None].repeat(k_slots, axis=1),
            np.arange(k_slots)[None, :].repeat(bsz, axis=0),
            labels,
        ]
    )
    w = oracle_dpace_weights(conf, alpha=alpha, slot_mask=slot_mask, pos_weights=pos_weights)
    denom = np.maximum(w.sum(axis=-1, keepdims=True), 1e-12)
    normw = w / denom / float(bsz)
    p_raw = np.exp(np.asarray(teacher_logp, dtype=np.float64))
    ce = np.zeros((bsz, k_slots), dtype=np.float64)
    kl = np.zeros((bsz, k_slots), dtype=np.float64)
    tv = np.zeros((bsz, k_slots), dtype=np.float64)
    dg = np.zeros_like(s)
    for b in range(bsz):
        for j in range(k_slots):
            q_row = q[b, j]
            ids = teacher_ids[b, j]
            p_top = p_raw[b, j, :tk]
            p_tail = p_raw[b, j, tk]
            q_top = q_row[ids]
            rest = np.ones(vocab, dtype=bool)
            rest[ids] = False
            q_tail = float(q_row[rest].sum())
            p_pool = np.concatenate([p_top, [p_tail]])
            q_pool = np.concatenate([q_top, [q_tail]])
            act = p_pool > 0.0
            kl[b, j] = float(
                np.where(
                    act,
                    p_pool
                    * (np.log(np.maximum(p_pool, 1e-12)) - np.log(np.maximum(q_pool, 1e-30))),
                    0.0,
                ).sum()
            )
            tv[b, j] = 0.5 * float(np.abs(p_pool - q_pool).sum())
            target = int(labels[b, j])
            ce[b, j] = -float(logq[b, j, target])
            g_k = q_row.copy()
            g_k[ids] -= p_top
            if q_tail > 1e-30:
                g_k[rest] -= p_tail * (q_row[rest] / q_tail)
            dg[b, j] += kl_weight * normw[b, j] * g_k
            g_ce = q_row.copy()
            g_ce[target] -= 1.0
            dg[b, j] += ce_weight * normw[b, j] * g_ce
    return {
        "loss": kl_weight * float((normw * kl).sum()) + ce_weight * float((normw * ce).sum()),
        "kl_loss": float((normw * kl).sum()),
        "ce_loss": float((normw * ce).sum()),
        "tv_loss": float((normw * tv).sum()),
        "dlogits": dg,
        "w": w,
        "kl": kl,
        "ce": ce,
        "tv": tv,
        "normw": normw,
    }


def oracle_distill_shortlist(
    student_logits: np.ndarray,
    labels: np.ndarray,
    teacher_ids: np.ndarray,
    teacher_logp: np.ndarray,
    vocab_to_shortlist: np.ndarray,
    shortlist_size: int,
    *,
    slot_mask: np.ndarray | None = None,
    pos_weights: np.ndarray | None = None,
    alpha: float = 0.5,
    kl_weight: float = 0.7,
    ce_weight: float = 0.3,
) -> dict[str, np.ndarray | float]:
    s = np.asarray(student_logits, dtype=np.float64)
    bsz, k_slots, out_vocab = s.shape
    assert out_vocab == shortlist_size + 1
    tk = teacher_ids.shape[2]
    z = s - s.max(axis=-1, keepdims=True)
    logq = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    q = np.exp(logq)
    conf = np.zeros((bsz, k_slots), dtype=np.float64)
    for b in range(bsz):
        for j in range(k_slots):
            mapped = int(vocab_to_shortlist[int(labels[b, j])])
            if mapped < shortlist_size:
                conf[b, j] = float(q[b, j, mapped])
    w = oracle_dpace_weights(conf, alpha=alpha, slot_mask=slot_mask, pos_weights=pos_weights)
    denom = np.maximum(w.sum(axis=-1, keepdims=True), 1e-12)
    normw = w / denom / float(bsz)
    p_raw = np.exp(np.asarray(teacher_logp, dtype=np.float64))
    kl = np.zeros((bsz, k_slots), dtype=np.float64)
    tv = np.zeros((bsz, k_slots), dtype=np.float64)
    ce = np.zeros((bsz, k_slots), dtype=np.float64)
    dg = np.zeros_like(s)
    for b in range(bsz):
        for j in range(k_slots):
            q_row = q[b, j]
            ids = teacher_ids[b, j]
            mapped_ids = vocab_to_shortlist[ids]
            in_mask = mapped_ids < shortlist_size
            p_top = p_raw[b, j, :tk]
            p_tail = p_raw[b, j, tk]
            p_pool = np.where(in_mask, p_top, 0.0)
            p_other = float(p_tail + np.where(~in_mask, p_top, 0.0).sum())
            bins = mapped_ids[in_mask].astype(np.int64)
            q_in = q_row[bins] if bins.size else np.zeros(0, dtype=np.float64)
            q_pool = np.zeros(tk + 1, dtype=np.float64)
            q_pool[:tk][in_mask] = q_in
            q_other = float(1.0 - q_in.sum())
            q_pool[tk] = q_other
            p_full = np.concatenate([p_pool, [p_other]])
            act = p_full > 0.0
            kl[b, j] = float(
                np.where(
                    act,
                    p_full
                    * (np.log(np.maximum(p_full, 1e-12)) - np.log(np.maximum(q_pool, 1e-30))),
                    0.0,
                ).sum()
            )
            tv[b, j] = 0.5 * float(np.abs(p_full - q_pool).sum())
            target = int(vocab_to_shortlist[int(labels[b, j])])
            ce[b, j] = -float(logq[b, j, target])
            g_k = q_row.copy()
            if bins.size:
                g_k[bins] -= p_top[in_mask]
            if q_other > 1e-30:
                rem = np.ones(out_vocab, dtype=bool)
                rem[bins] = False
                g_k[rem] -= p_other * (q_row[rem] / q_other)
            dg[b, j] += kl_weight * normw[b, j] * g_k
            g_ce = q_row.copy()
            g_ce[target] -= 1.0
            dg[b, j] += ce_weight * normw[b, j] * g_ce
    lam = np.exp(-3.0 * np.clip(1.0 - tv, 0.0, 1.0))
    lk = lam * kl + (1.0 - lam) * tv
    return {
        "loss": kl_weight * float((normw * kl).sum()) + ce_weight * float((normw * ce).sum()),
        "kl_loss": float((normw * kl).sum()),
        "ce_loss": float((normw * ce).sum()),
        "tv_loss": float((normw * tv).sum()),
        "lk_loss": float((normw * lk).sum()),
        "dlogits": dg,
        "w": w,
        "kl": kl,
        "ce": ce,
        "tv": tv,
        "lk": lk,
        "normw": normw,
    }


def onehot_oracle(
    remaining: int, eos: int, drafts: list[int], draws: list[int]
) -> tuple[list[int], int, int]:
    out: list[int] = []
    samples = 0
    for i in range(len(drafts) + 1):
        if i >= remaining:
            break
        tok = draws[i]
        samples += 1
        out.append(tok)
        if i == len(drafts) or tok != drafts[i] or (eos and tok == eos):
            break
    return out, samples, len(out)


class ScriptedRng:
    def __init__(self, uniforms: list[float]):
        self._it = iter(uniforms)

    def random(self) -> float:
        return next(self._it)


# ---------------------------------------------------------------------------
# Python codec chronology, alignment, lookahead, K/ragged masks, heldout
# ---------------------------------------------------------------------------


class TraceChronologyAndLeakTests(unittest.TestCase):
    def test_picks_chronology_counts_and_duplicates(self):
        tr = make_tiny_trace()
        # Valid picks boundaries: row idx 0 has time=p and values < p.
        self.assertEqual(int(tr.picks[0, 0, 0]), 2)
        # Noncausal pick == time.
        bad = copy.deepcopy(tr)
        bad.picks[0, 0, 0] = tr.prompt
        with self.assertRaisesRegex(ValueError, "noncausal picks"):
            bad.validate(allow_tiny_dims=True)
        # Missing valid count.
        bad = copy.deepcopy(tr)
        bad.picks[0, 0, 0] = -1
        with self.assertRaisesRegex(ValueError, "missing causal picks"):
            bad.validate(allow_tiny_dims=True)
        # Duplicate valid pick with the expected count preserved.
        bad = copy.deepcopy(tr)
        # Row idx 1 has time=p+1=4 and 4 valid picks; replace last with second.
        bad.picks[0, 1, 3] = bad.picks[0, 1, 2]
        with self.assertRaisesRegex(ValueError, "duplicate picks"):
            bad.validate(allow_tiny_dims=True)
        # -2 rejected, -1 masked accepted.
        bad = copy.deepcopy(tr)
        bad.picks[1, 0, 0] = -2
        with self.assertRaisesRegex(ValueError, "noncausal picks"):
            bad.validate(allow_tiny_dims=True)
        # build_shared_kv_640 refuses a future pick even when called without validate().
        forged = copy.deepcopy(tr)
        forged.picks[0, 1, 0] = 4  # anchor=4 uses pick row idx=1 -> values must be < 4
        with self.assertRaisesRegex(ValueError, "noncausal pick in shared KV gather"):
            forged.build_shared_kv_640(4)

    def test_tap_window_kv_chronology_teacher_slice_and_lookahead(self):
        for full in (False, True):
            tr = make_tiny_trace(full=full, prompt=3, n=12, teacher_k=4, greedy_teacher=False)
            anchor = 6
            idx = tr.causal_hidden_index(anchor)
            self.assertEqual(idx, anchor - 1 if full else anchor - tr.prompt)
            inp = tr.causal_anchor_inputs(anchor)
            expected_taps = bf16_u16_to_fp32(tr.taps_bf16[:, idx, :])
            self.assertTrue(np.array_equal(inp["taps"], expected_taps))
            self.assertEqual(inp["anchor_token"], int(tr.tokens[anchor]))

            shared_kv, shared_mask = inp["shared_kv"], inp["shared_mask"]
            w, tk = tr.k_window, tr.k_index_topk
            self.assertEqual(shared_kv.shape, (t2.N_STAGES, w + tk, tr.kv_shared_dim))
            # Near-window positions are strictly < anchor and right-aligned in the w slots.
            near_count = min(anchor, w)
            self.assertEqual(int(shared_mask[0, :w].sum()), near_count)
            self.assertTrue(not bool(shared_mask[0, : w - near_count].any()))
            for st in range(t2.N_STAGES):
                src_start = (anchor - near_count) - tr.window_origin
                want_near = bf16_u16_to_fp32(
                    tr.windows_bf16[st, src_start : src_start + near_count, :]
                )
                got_near = shared_kv[st, w - near_count : w, :]
                self.assertTrue(np.array_equal(got_near, want_near), (full, st))
                # Picks for anchor live at committed row anchor-1, and every value is < anchor.
                c_idx = anchor - tr.prompt
                pick_row = tr.picks[st, c_idx]
                valid = pick_row >= 0
                self.assertTrue(bool(np.all(pick_row[valid] < anchor)))
                self.assertEqual(int(shared_mask[st, w:].sum()), int(valid.sum()))
                want_picked = bf16_u16_to_fp32(tr.global_kv_bf16[pick_row[valid], :])
                self.assertTrue(np.array_equal(shared_kv[st, w:, :][valid], want_picked))
                self.assertFalse(bool(shared_mask[st, w:, ][~valid].any()))

            # Strictly future mutation must not change causal inputs.
            mut = copy.deepcopy(tr)
            mut.tokens[anchor + 1 :] = (
                (tr.tokens[anchor + 1 :] + 7) % (tr.vocab_size - 8)
            ) + 3
            mut.taps_bf16[:, idx + 1 :, :] = _bf16(
                np.full_like(tr.taps_bf16[:, idx + 1 :, :], 3.0, dtype=np.float32)
            )
            mut.global_kv_bf16[anchor:, :] = _bf16(
                np.full_like(tr.global_kv_bf16[anchor:, :], 3.0, dtype=np.float32)
            )
            win_idx = anchor - tr.window_origin
            mut.windows_bf16[:, win_idx:, :] = _bf16(
                np.full_like(tr.windows_bf16[:, win_idx:, :], 3.0, dtype=np.float32)
            )
            pick_idx = anchor - tr.prompt + 1
            mut.picks[:, pick_idx:, :] = -1
            mut_inp = mut.causal_anchor_inputs(anchor)
            for key in ("taps", "anchor_token", "shared_kv", "shared_mask"):
                self.assertTrue(np.array_equal(inp[key], mut_inp[key]), (full, key))

            # Mutating the used causal tap row must change inputs (proves no off-by-one).
            own = copy.deepcopy(tr)
            own.taps_bf16[:, idx, :] = _bf16(
                (bf16_u16_to_fp32(own.taps_bf16[:, idx, :]) + 0.5)
            )
            self.assertFalse(
                np.array_equal(own.causal_anchor_inputs(anchor)["taps"], inp["taps"])
            )

            # processed == 0 returns zero-context all-False; anchor < prompt fails closed.
            kv0, m0 = tr.build_shared_kv_640(0)
            self.assertEqual(kv0.shape, (t2.N_STAGES, w + tk, tr.kv_shared_dim))
            self.assertFalse(bool(m0.any()))
            with self.assertRaises(ValueError):
                tr.build_shared_kv_640(tr.prompt - 1)
            with self.assertRaises(ValueError):
                tr.causal_anchor_inputs(tr.seq_len)

            # teacher rows consumed at anchor predict anchor+1 and align with labels.
            sl = tr.training_slice(anchor, 3)
            self.assertTrue(np.array_equal(sl["teacher_ids"], tr.teacher_ids[anchor : anchor + 3]))
            self.assertTrue(np.array_equal(sl["teacher_logp"], tr.teacher_logp[anchor : anchor + 3]))
            self.assertTrue(np.array_equal(sl["labels"], tr.tokens[anchor + 1 : anchor + 4]))

    def test_K_slots_ragged_masks_and_teacher_padding(self):
        n = 23
        prompt = 3
        tr = make_tiny_trace(prompt=prompt, n=n, teacher_k=4)
        for k_slots in (10, 15, 16):
            anchor = prompt
            sl = tr.training_slice(anchor, k_slots)
            self.assertTrue(bool(sl["slot_mask"].all()))
            self.assertTrue(np.array_equal(sl["labels"], tr.tokens[anchor + 1 : anchor + 1 + k_slots]))
            self.assertTrue(np.array_equal(sl["teacher_ids"], tr.teacher_ids[anchor : anchor + k_slots]))
            self.assertEqual(sl["teacher_logp"].shape, (k_slots, 5))

        anchor = n - 4  # 3 future tokens available
        sl = tr.training_slice(anchor, 16, allow_partial=True)
        self.assertEqual(sl["labels"].shape, (16,))
        self.assertEqual(int(sl["slot_mask"].sum()), 3)
        self.assertTrue(np.array_equal(sl["labels"][:3], tr.tokens[anchor + 1 :]))
        self.assertTrue(bool(np.all(sl["labels"][3:] == 0)))
        self.assertTrue(np.array_equal(sl["teacher_ids"][:3], tr.teacher_ids[anchor : anchor + 3]))
        self.assertTrue(bool(np.all(sl["teacher_ids"][3:] == 0)))
        # Masked tail is normalized and finite, never NaN.
        self.assertTrue(bool(np.all(np.isfinite(sl["teacher_logp"]))))
        tail_lse = np.logaddexp.reduce(sl["teacher_logp"].astype(np.float64), axis=-1)
        self.assertTrue(bool(np.all(np.abs(tail_lse) < 1e-4)))
        with self.assertRaisesRegex(ValueError, "incomplete K-slot training block"):
            tr.training_slice(anchor, 16, allow_partial=False)

        one = tr.training_slice(n - 2, 4, allow_partial=True)
        self.assertEqual(int(one["slot_mask"].sum()), 1)
        self.assertEqual(int(one["labels"][0]), int(tr.tokens[n - 1]))
        with self.assertRaisesRegex(ValueError, "anchor has no future tokens"):
            tr.training_slice(n - 1, 4, allow_partial=True)

        no_teacher = make_tiny_trace(prompt=prompt, n=n, teacher_k=0)
        with self.assertRaises(t2.MissingRealFeaturesError):
            no_teacher.training_slice(prompt, 4)
        sl = no_teacher.training_slice(prompt, 4, require_captured=False)
        self.assertNotIn("teacher_ids", sl)

        # Non-contiguous mask holes must not corrupt D-PACE prefix factors (see guard math below).

    def test_real_teacher_normalization_greedy_and_missing_features(self):
        tr = make_tiny_trace(
            prompt=3, n=10, vocab_size=80, teacher_k=32, synthetic=False, greedy_teacher=True
        )
        # Greedy replay alignment is enforced for real non-sampled traces.
        bad = copy.deepcopy(tr)
        # 79 is outside both the captured-id candidate range (0..32) and the token range (<75).
        bad.teacher_ids[tr.prompt - 1, 0] = tr.vocab_size - 1
        self.assertNotIn(tr.vocab_size - 1, set(bad.teacher_ids[tr.prompt - 1, 1:].tolist()))
        with self.assertRaisesRegex(ValueError, "greedy replay disagrees"):
            bad.validate(allow_tiny_dims=True)
        # Sampled trajectories may disagree with top-1 and are accepted with sample meta.
        sampled = copy.deepcopy(bad)
        sampled.sample_temp = 0.7
        sampled.sample_top_p = 1.0
        sampled.sample_top_k = 0
        sampled.validate(allow_tiny_dims=True)

        for feature in ("taps_bf16", "global_kv_bf16", "windows_bf16"):
            zero = copy.deepcopy(tr)
            if feature == "taps_bf16":
                zero.taps_bf16[1] = 0
            elif feature == "global_kv_bf16":
                zero.global_kv_bf16[:] = 0
            else:
                zero.windows_bf16[2] = 0
            with self.assertRaises(t2.MissingRealFeaturesError):
                zero.validate(allow_tiny_dims=True)

        short_teacher = copy.deepcopy(tr)
        short_teacher.teacher_ids = tr.teacher_ids[:, :31].copy()
        short_teacher.teacher_logp = tr.teacher_logp[:, :32].copy()
        with self.assertRaises(t2.MissingRealFeaturesError):
            short_teacher.validate(allow_tiny_dims=True)

        # Normalization tolerance: uniform shift of all log-probs shifts logsumexp exactly.
        accepted = copy.deepcopy(tr)
        accepted.teacher_logp = (accepted.teacher_logp + np.float32(1e-6)).astype(np.float32)
        accepted.validate(allow_tiny_dims=True)
        rejected = copy.deepcopy(tr)
        rejected.teacher_logp = (rejected.teacher_logp + np.float32(1e-4)).astype(np.float32)
        with self.assertRaisesRegex(ValueError, "unnormalized teacher_logp"):
            rejected.validate(allow_tiny_dims=True)
        pos = copy.deepcopy(tr)
        pos.teacher_logp[0, 0] = 1e-3
        with self.assertRaisesRegex(ValueError, "positive teacher_logp"):
            pos.validate(allow_tiny_dims=True)
        unsorted = copy.deepcopy(tr)
        unsorted.teacher_logp[0, [0, 1]] = unsorted.teacher_logp[0, [1, 0]]
        with self.assertRaisesRegex(ValueError, "unsorted teacher_logp"):
            unsorted.validate(allow_tiny_dims=True)
        dup = copy.deepcopy(tr)
        dup.teacher_ids[0, 1] = dup.teacher_ids[0, 0]
        with self.assertRaisesRegex(ValueError, "duplicate teacher_id"):
            dup.validate(allow_tiny_dims=True)
        oob = copy.deepcopy(tr)
        oob.teacher_ids[0, 0] = tr.vocab_size
        with self.assertRaisesRegex(ValueError, "out-of-range teacher_ids"):
            oob.validate(allow_tiny_dims=True)
        nonfinite = copy.deepcopy(tr)
        nonfinite.teacher_logp[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite teacher_logp"):
            nonfinite.validate(allow_tiny_dims=True)

    def test_codec_layout_header_roundtrip_tamper_and_boundaries(self):
        # Layout min-tail boundary and dims.
        layout = t2.df2trc2_layout(
            7, 1, 32, has_pre_norm=True, full_hidden=False, has_sampled_meta=False
        )
        names = [x[0] for x in layout]
        self.assertEqual(
            names,
            ["tokens", "taps", "pre_norm", "global_kv", "windows", "picks", "teacher_ids", "teacher_logp"],
        )
        shapes = {n: sh for n, _, sh in layout}
        self.assertEqual(shapes["taps"], (4, 7, t2.TARGET_HIDDEN_SIZE))
        self.assertEqual(shapes["pre_norm"], (7, t2.TARGET_HIDDEN_SIZE))
        self.assertEqual(shapes["picks"], (4, 7, 512))
        self.assertEqual(shapes["teacher_ids"], (7, 32))
        self.assertEqual(shapes["teacher_logp"], (7, 33))
        with self.assertRaises(ValueError):
            t2.df2trc2_layout(6, 1, 32, has_pre_norm=False, full_hidden=False, has_sampled_meta=False)
        with self.assertRaises(ValueError):
            t2.df2trc2_layout(t2.MAX_SEQ_LEN + 1, 1, 32, has_pre_norm=False, full_hidden=False, has_sampled_meta=False)
        with self.assertRaises(ValueError):
            t2.df2trc2_layout(10, 3, t2.MAX_TEACHER_K + 1, has_pre_norm=False, full_hidden=False, has_sampled_meta=False)

        with private_temp_dir("hf2-qa-codec-") as tmp:
            tr = t2.make_synthetic_df2trc2_trace(
                seed=42, prompt=10, generated=14, teacher_k=32, with_pre_norm=True, sample_temp=0.6
            )
            out = t2.write_df2trc2_trace(tmp / "sample.df2trc2", tr)
            self.assertEqual(out.stat().st_mode & 0o777, 0o600)
            raw = out.read_bytes()
            magic, version, flags, n, p, tk, nt, ns, reserved, tid, tokid, check = (
                t2.HEADER_V2.unpack_from(raw)
            )
            self.assertEqual((magic, version, n, p, tk, nt, ns, reserved), (t2.MAGIC_V2, 2, 24, 10, 32, 4, 4, 0))
            self.assertEqual(tid.hex(), t2.TARGET_ID)
            self.assertEqual(tokid.hex(), t2.TOKENIZER_ID)
            self.assertEqual(check, hashlib.sha256(raw[:104] + raw[136:]).digest())
            payload_tokens = np.frombuffer(raw, dtype="<i4", count=n, offset=136)
            self.assertTrue(np.array_equal(payload_tokens.astype(np.int64), tr.tokens))
            loaded = t2.read_df2trc2_trace(
                out, expected_sha=sha256_file(out), allow_synthetic=True, split="val",
                category="coding", trace_id="sample",
            )
            for name in ("tokens", "taps_bf16", "global_kv_bf16", "windows_bf16", "picks"):
                self.assertTrue(np.array_equal(getattr(loaded, name), getattr(tr, name)), name)
            self.assertAlmostEqual(loaded.sample_temp, 0.6, places=6)

            with self.assertRaises(ValueError):
                t2.read_df2trc2_trace(out, expected_sha="0" * 64, allow_synthetic=True)
            with self.assertRaises(ValueError):
                t2.read_df2trc2_trace(out, allow_synthetic=False)
            with self.assertRaises(ValueError):
                t2.read_df2trc2_trace(out, allow_synthetic=True, split="test")
            with self.assertRaises(FileExistsError):
                t2.write_df2trc2_trace(out, tr)  # O_EXCL never overwrites

            tampered = bytearray(raw)
            tampered[-1] ^= 0x01
            tampered_path = tmp / "tampered.df2trc2"
            tampered_path.write_bytes(bytes(tampered))
            with self.assertRaisesRegex(ValueError, "DF2TRC2 checksum mismatch"):
                t2.read_df2trc2_trace(tampered_path, allow_synthetic=True)

            v1_path = tmp / "legacy.df2trc2"
            v1_path.write_bytes(t2.MAGIC_V1 + bytes(200))
            with self.assertRaises(t2.MissingRealFeaturesError):
                t2.read_df2trc2_trace(v1_path, allow_synthetic=True)

            symlink_path = tmp / "link.df2trc2"
            os.symlink(out, symlink_path)
            with self.assertRaisesRegex(ValueError, "symlinked trace forbidden"):
                t2.read_df2trc2_trace(symlink_path, allow_synthetic=True)

            # Target-dimension min tail boundary: n = p + 6 required, p + 5 rejected.
            with self.assertRaisesRegex(ValueError, "bad trace length/prompt"):
                t2.make_synthetic_df2trc2_trace(prompt=1, generated=5, teacher_k=32)
            ok_tail = t2.make_synthetic_df2trc2_trace(prompt=1, generated=6, teacher_k=32)
            self.assertEqual(ok_tail.seq_len, 7)


class HeldoutBoundaryAndManifestTests(unittest.TestCase):
    def test_group_split_distribution_matches_85_7_5_7_5(self):
        # A1_SPECULATIVE_DECODING.md §3.1: group-hash split 85% train / 7.5% val / 7.5% test.
        groups = [hashlib.sha256(f"hf2-split-{i}".encode()).hexdigest() for i in range(4000)]
        counts = Counter(t2.split_for(g) for g in groups)
        self.assertEqual(set(counts), {"train", "val", "test"})
        self.assertEqual(sum(counts.values()), 4000)
        self.assertGreaterEqual(counts["train"] / 4000.0, 0.83)
        self.assertLessEqual(counts["train"] / 4000.0, 0.87)
        self.assertGreaterEqual(counts["val"] / 4000.0, 0.06)
        self.assertLessEqual(counts["val"] / 4000.0, 0.09)
        self.assertGreaterEqual(counts["test"] / 4000.0, 0.06)
        self.assertLessEqual(counts["test"] / 4000.0, 0.09)
        with self.assertRaises(ValueError):
            t2.split_for("not-a-digest")
        with self.assertRaises(ValueError):
            t2.split_for("0" * 63)

    def test_audit_manifest_sealed_test_and_boundaries(self):
        with private_temp_dir("hf2-qa-manifest-") as tmp:
            def make_real(seed, split):
                tr = t2.make_synthetic_df2trc2_trace(
                    seed=seed, prompt=10, generated=10, teacher_k=32, trace_id=f"t{seed}"
                )
                tr.synthetic = False
                tr.split = split
                tr.validate(allow_tiny_dims=False)
                return tr

            train_tr = make_real(11, "train")
            val_tr = make_real(12, "val")
            train_key = t2.prompt_key(train_tr.tokens[: train_tr.prompt])
            val_key = t2.prompt_key(val_tr.tokens[: val_tr.prompt])
            train_path = tmp / f"{train_key}.df2trc2"
            val_path = tmp / f"{val_key}.df2trc2"
            t2.write_df2trc2_trace(train_path, train_tr)
            t2.write_df2trc2_trace(val_path, val_tr)

            def pick_group(want: str) -> str:
                for i in range(10000):
                    g = hashlib.sha256(f"hf2-group-{i}".encode()).hexdigest()
                    if t2.split_for(g) == want:
                        return g
                raise AssertionError(want)

            test_key = t2.prompt_key(np.array([7, 8, 9], dtype="<i4"))
            test_bytes = b"sealed-test-is-never-parsed-as-a-trace"
            (tmp / f"{test_key}.df2trc2").write_bytes(test_bytes)

            rows = [
                {
                    "prompt": train_key,
                    "canonical": sha256_bytes(b"canonical-train"),
                    "category": "chat",
                    "group": pick_group("train"),
                    "split": "train",
                },
                {
                    "prompt": val_key,
                    "canonical": sha256_bytes(b"canonical-val"),
                    "category": "coding",
                    "group": pick_group("val"),
                    "split": "val",
                },
                {
                    "prompt": test_key,
                    "canonical": sha256_bytes(b"canonical-test"),
                    "category": "reasoning",
                    "group": pick_group("test"),
                    "split": "test",
                },
            ]
            traces = {
                train_key: sha256_file(train_path),
                val_key: sha256_file(val_path),
                test_key: sha256_bytes(test_bytes),
            }
            denied = {
                name: [{"chars": 1, "sha256": sha256_bytes(name.encode())}]
                for name in sorted(t2.FORBIDDEN)
            }
            manifest = {
                "approval": {
                    "version": 2,
                    "policy": "halomesh-df2trc2-replay-v2",
                    "target": t2.TARGET_ID,
                    "tokenizer": t2.TOKENIZER_ID,
                    "rank_indices": [
                        sha256_bytes(b"rank0"),
                        sha256_bytes(b"rank1"),
                        sha256_bytes(b"rank2"),
                    ],
                    "denied": denied,
                    "approved": rows,
                },
                "traces": traces,
            }
            manifest_path = tmp / "dataset.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            digest = sha256_file(manifest_path)

            audited = t2.audit_df2trc2_manifest(manifest_path, digest)
            self.assertEqual(len(audited["train"]), 1)
            self.assertEqual(len(audited["val"]), 1)
            self.assertEqual(audited["sealed_test_count"], 1)
            self.assertEqual(audited["counts"]["train"], {"chat": 1})
            self.assertEqual(audited["counts"]["val"], {"coding": 1})
            # Test trace bytes are arbitrary; audit only checks their digest and never loads them.
            rec = t2.Trace2Record(
                path=tmp / f"{test_key}.df2trc2",
                sha=traces[test_key],
                prompt=len([7, 8, 9]),
                length=3,
                category="reasoning",
                split="test",
                trace_id=test_key,
            )
            with self.assertRaisesRegex(ValueError, "test split is sealed"):
                rec.load(allow_synthetic=False)
            self.assertEqual(audited["train"][0].trace_id, train_key)
            self.assertEqual(audited["val"][0].prompt, 10)
            # Boundary: val trace has tail=10; min_eval_tail=11 must fail closed.
            with self.assertRaisesRegex(ValueError, "validation trace too short"):
                t2.audit_df2trc2_manifest(manifest_path, digest, min_eval_tail=11)

            # Manifest digest mismatch.
            with self.assertRaisesRegex(ValueError, "manifest digest mismatch"):
                t2.audit_df2trc2_manifest(manifest_path, "0" * 64)

            # Wrong group split for an approved row.
            bad = copy.deepcopy(manifest)
            bad["approval"]["approved"][0]["split"] = "val"
            bad_path = tmp / "bad_split.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "wrong group split"):
                t2.audit_df2trc2_manifest(bad_path, sha256_file(bad_path))

            # Missing FORBIDDEN deny coverage.
            bad = copy.deepcopy(manifest)
            bad["approval"]["denied"].pop(sorted(t2.FORBIDDEN)[0])
            bad_path = tmp / "bad_deny.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing deny coverage"):
                t2.audit_df2trc2_manifest(bad_path, sha256_file(bad_path))

            # Unexpected extra trace file on disk.
            extra = tmp / "extra.df2trc2"
            extra.write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "unexpected DF2TRC2 trace files"):
                t2.audit_df2trc2_manifest(manifest_path, digest)
            extra.unlink()

            # Tampered train trace digest.
            tampered = bytearray(train_path.read_bytes())
            tampered[-1] ^= 0x01
            train_path.write_bytes(bytes(tampered))
            with self.assertRaisesRegex(ValueError, "trace file digest changed"):
                t2.audit_df2trc2_manifest(manifest_path, digest)

    def test_build_anchors_boundaries_duplicates_and_partial_policies(self):
        prompt = 3
        for k_slots in (10, 15, 16):
            for length in range(prompt + 2, prompt + k_slots + 8):
                for stride in (1, 4, k_slots):
                    for offset in (0, min(2, stride - 1)):
                        grid, skipped = t2.build_anchors(
                            prompt, length, k_slots, stride,
                            partial_tail_policy="mask", offset=offset,
                        )
                        self.assertEqual(skipped, 0)
                        self.assertEqual(grid, sorted(set(grid)))
                        self.assertTrue(all(prompt <= a < length - 1 for a in grid))
                        if length >= prompt + k_slots + 1:
                            self.assertTrue(all(a <= length - k_slots - 1 for a in grid))
                            # Every full anchor has exactly K future label tokens.
                            for anchor in grid:
                                self.assertGreaterEqual(length - 1 - anchor, k_slots)
                        skip_grid, skip_count = t2.build_anchors(
                            prompt, length, k_slots, stride,
                            partial_tail_policy="skip_and_report", offset=offset,
                        )
                        if length >= prompt + k_slots + 1:
                            self.assertEqual(skip_grid, grid)
                            self.assertEqual(skip_count, 0)
                        else:
                            self.assertEqual((skip_grid, skip_count), ([], 1))
                            with self.assertRaises(ValueError):
                                t2.build_anchors(
                                    prompt, length, k_slots, stride,
                                    partial_tail_policy="error", offset=offset,
                                )
        with self.assertRaises(ValueError):
            t2.build_anchors(3, 20, 10, 0)
        with self.assertRaises(ValueError):
            t2.build_anchors(3, 20, 10, 11)
        with self.assertRaises(ValueError):
            t2.build_anchors(3, 20, 10, 4, offset=4)
        with self.assertRaises(ValueError):
            t2.build_anchors(3, 20, 10, 4, partial_tail_policy="bad")

    def test_verify_disjoint_traces2_boundaries(self):
        tr = make_tiny_trace(prompt=3, n=10, seed=1, trace_id="tr-a")
        va = make_tiny_trace(prompt=3, n=11, seed=2, trace_id="va-a")
        va.split = "val"
        t2.verify_disjoint_traces2([tr], [va])
        with self.assertRaises(ValueError):
            t2.verify_disjoint_traces2([], [va])
        with self.assertRaises(ValueError):
            t2.verify_disjoint_traces2([tr], [])

        leak_prompt = copy.deepcopy(va)
        leak_prompt.tokens[:3] = tr.tokens[:3]
        with self.assertRaisesRegex(ValueError, "prompt leakage"):
            t2.verify_disjoint_traces2([tr], [leak_prompt])

        leak_traj = make_tiny_trace(prompt=5, n=10, seed=3, trace_id="va-b")
        leak_traj.tokens = tr.tokens.copy()
        leak_traj.split = "val"
        with self.assertRaisesRegex(ValueError, "trajectory leakage"):
            t2.verify_disjoint_traces2([tr], [leak_traj])

        dup_id = make_tiny_trace(prompt=3, n=11, seed=4, trace_id="tr-a")
        with self.assertRaisesRegex(ValueError, "duplicate train trace_id"):
            t2.verify_disjoint_traces2([tr, dup_id], [va])

        wrong_split = copy.deepcopy(va)
        wrong_split.split = "train"
        with self.assertRaises(ValueError):
            t2.verify_disjoint_traces2([tr], [wrong_split])


# ---------------------------------------------------------------------------
# Distillation objective math, D-PACE masks, full-vocab normalization
# ---------------------------------------------------------------------------


class DistillationMathOracleTests(unittest.TestCase):
    def test_full_vocab_partition_pooling_loss_and_gradient(self):
        rng = np.random.default_rng(123)
        bsz, k_slots, vocab, tk = 2, 3, 12, 5
        raw = rng.normal(0.0, 1.2, size=(bsz, k_slots, vocab)).astype(np.float32)
        logp = rnp._log_softmax(raw, axis=-1)
        top_v, top_i = rnp.deterministic_topk_np(logp, tk)
        top_mass = np.sum(np.exp(top_v.astype(np.float64)), axis=-1, keepdims=True)
        tail = np.log(np.maximum(1.0 - top_mass, 1e-12)).astype(np.float32)
        teacher_logp = np.concatenate([top_v.astype(np.float32), tail], axis=-1)
        labels = top_i[:, :, 0].copy()
        student = rng.normal(0.0, 0.7, size=(bsz, k_slots, vocab)).astype(np.float32)
        slot_mask = np.array([[True, True, True], [True, False, False]])
        pos_w = np.exp(-np.arange(k_slots, dtype=np.float32) / 7.0)

        oracle = oracle_distill_full(
            student, labels, top_i, teacher_logp, slot_mask=slot_mask,
            pos_weights=pos_w, alpha=0.2, kl_weight=0.7, ce_weight=0.3,
        )
        loss_np, dlog_np, w_np = rnp.distill_kl_and_ce_loss_with_grad_np(
            student, labels, teacher_ids=top_i, teacher_logp=teacher_logp,
            slot_mask=slot_mask, pos_weights=pos_w, alpha=0.2, kl_weight=0.7, ce_weight=0.3,
        )
        self.assertAlmostEqual(loss_np, float(oracle["loss"]), delta=1e-5)
        self.assertTrue(np.allclose(w_np, oracle["w"], atol=1e-6))
        self.assertTrue(np.allclose(dlog_np, oracle["dlogits"], atol=1e-5))

        # Zero when student matches the captured partition exactly.
        zero_loss, zero_dlog, _ = rnp.distill_kl_and_ce_loss_with_grad_np(
            raw, labels, teacher_ids=top_i, teacher_logp=teacher_logp,
            slot_mask=slot_mask, pos_weights=pos_w, alpha=0.2, kl_weight=1.0, ce_weight=0.0,
        )
        self.assertLess(abs(zero_loss), 1e-5)
        self.assertLess(float(np.max(np.abs(zero_dlog))), 1e-5)
        tv_match = rnp.distill_tv_hybrid_lk_loss_np(
            raw, top_i, teacher_logp, labels, slot_mask=slot_mask,
            pos_weights=pos_w, alpha=0.2, pure_tv=True,
        )
        lk_match = rnp.distill_tv_hybrid_lk_loss_np(
            raw, top_i, teacher_logp, labels, slot_mask=slot_mask,
            pos_weights=pos_w, alpha=0.2, pure_tv=False,
        )
        self.assertLess(abs(tv_match), 1e-5)
        self.assertLess(abs(lk_match), 1e-5)

        # TV and Hybrid-LK in objective form.
        tv_np = rnp.distill_tv_hybrid_lk_loss_np(
            student, top_i, teacher_logp, labels, slot_mask=slot_mask,
            pos_weights=pos_w, alpha=0.2, pure_tv=True,
        )
        lk_np = rnp.distill_tv_hybrid_lk_loss_np(
            student, top_i, teacher_logp, labels, slot_mask=slot_mask,
            pos_weights=pos_w, alpha=0.2, pure_tv=False,
        )
        self.assertAlmostEqual(tv_np, float(oracle["tv_loss"]), delta=1e-5)
        # Hybrid LK oracle recomputed from per-slot TV/KL.
        lam = np.exp(-3.0 * np.clip(1.0 - oracle["tv"], 0.0, 1.0))
        lk_oracle = float((oracle["normw"] * (lam * oracle["kl"] + (1.0 - lam) * oracle["tv"])).sum())
        self.assertAlmostEqual(lk_np, lk_oracle, delta=1e-5)

    def test_shortlist_partition_pooling_loss_and_gradient(self):
        rng = np.random.default_rng(321)
        bsz, k_slots, shortlist_size, tk, vocab = 2, 3, 6, 5, 12
        lut = np.full(vocab, shortlist_size, dtype=np.int64)
        sl = np.array([0, 2, 4, 6, 8, 10])
        lut[sl] = np.arange(shortlist_size)
        raw = rng.normal(0.0, 1.2, size=(bsz, k_slots, vocab)).astype(np.float32)
        logp = rnp._log_softmax(raw, axis=-1)
        top_v, top_i = rnp.deterministic_topk_np(logp, tk)
        top_mass = np.sum(np.exp(top_v.astype(np.float64)), axis=-1, keepdims=True)
        tail = np.log(np.maximum(1.0 - top_mass, 1e-12)).astype(np.float32)
        teacher_logp = np.concatenate([top_v.astype(np.float32), tail], axis=-1)
        labels = top_i[:, :, 0].copy()
        student = rng.normal(0.0, 0.7, size=(bsz, k_slots, shortlist_size + 1)).astype(np.float32)
        slot_mask = np.array([[True, True, True], [True, False, False]])
        pos_w = np.exp(-np.arange(k_slots, dtype=np.float32) / 7.0)
        oracle = oracle_distill_shortlist(
            student, labels, top_i, teacher_logp, lut, shortlist_size,
            slot_mask=slot_mask, pos_weights=pos_w, alpha=0.2, kl_weight=0.7, ce_weight=0.3,
        )
        loss_np, dlog_np, w_np = rnp.distill_kl_and_ce_loss_with_grad_np(
            student, labels, teacher_ids=top_i, teacher_logp=teacher_logp,
            vocab_to_shortlist=lut, shortlist_size=shortlist_size,
            slot_mask=slot_mask, pos_weights=pos_w, alpha=0.2, kl_weight=0.7, ce_weight=0.3,
        )
        self.assertAlmostEqual(loss_np, float(oracle["loss"]), delta=1e-5)
        self.assertTrue(np.allclose(w_np, oracle["w"], atol=1e-6))
        self.assertTrue(np.allclose(dlog_np, oracle["dlogits"], atol=1e-5))
        tv_np = rnp.distill_tv_hybrid_lk_loss_np(
            student, top_i, teacher_logp, labels, vocab_to_shortlist=lut,
            shortlist_size=shortlist_size, slot_mask=slot_mask, pos_weights=pos_w,
            alpha=0.2, pure_tv=True,
        )
        lk_np = rnp.distill_tv_hybrid_lk_loss_np(
            student, top_i, teacher_logp, labels, vocab_to_shortlist=lut,
            shortlist_size=shortlist_size, slot_mask=slot_mask, pos_weights=pos_w,
            alpha=0.2, pure_tv=False,
        )
        self.assertAlmostEqual(tv_np, float(oracle["tv_loss"]), delta=1e-5)
        self.assertAlmostEqual(lk_np, float(oracle["lk_loss"]), delta=1e-5)

    def test_dpace_weights_masked_slots_excluded_from_prefix(self):
        conf = np.array([[0.8, 0.8, 0.8], [0.4, 0.9, 0.7]], dtype=np.float32)
        pos = np.exp(-np.arange(3, dtype=np.float32) / 7.0)
        # Ragged tail masks match the oracle.
        tail_mask = np.array([[True, True, False], [True, True, True]])
        want_tail = oracle_dpace_weights(conf, alpha=0.5, slot_mask=tail_mask, pos_weights=pos)
        self.assertTrue(np.allclose(rnp.dpace_weights_np(conf, alpha=0.5, slot_mask=tail_mask) * pos, want_tail))
        # Non-contiguous mask holes must not multiply survival by a masked slot's factor.
        hole_mask = np.array([[True, False, True], [True, True, False]])
        want_hole = oracle_dpace_weights(conf, alpha=0.5, slot_mask=hole_mask, pos_weights=pos)
        got_hole = rnp.dpace_weights_np(conf, alpha=0.5, slot_mask=hole_mask) * pos
        self.assertTrue(np.allclose(got_hole, want_hole, atol=1e-6), (got_hole, want_hole))


# ---------------------------------------------------------------------------
# Guard bridge / device allocation fail-closed
# ---------------------------------------------------------------------------


class _MetricsGuard:
    device_index = 0

    def __init__(self, metrics: dict[str, int]):
        self.metrics = dict(metrics)
        self.phases: list[str] = []
        self.checks: list[str] = []

    @contextlib.contextmanager
    def phase(self, name: str):
        self.phases.append(name)
        yield

    def checkpoint(self, name: str):
        self.checks.append(name)
        return types.SimpleNamespace(metrics=dict(self.metrics))


class GuardFailClosedTests(unittest.TestCase):
    def test_guard_runner_rejects_unguarded_gpu_and_denials(self):
        for dev in ("cuda", "cuda:0"):
            with self.assertRaises(gb.VramGuardError):
                gb.GuardRunner(None, dev)
            with self.assertRaises(gb.VramGuardError):
                gb.GuardRunner(None, dev, allow_unguarded_gpu=True)
            with self.assertRaises(gb.VramGuardError):
                gb.ensure_guard_runner(None, dev)
        cpu = gb.GuardRunner(None, "cpu")
        self.assertFalse(cpu.has_guard)
        verdict = cpu.check("data_load", "before", needed_extra_bytes=0)
        self.assertEqual(verdict, {"ok": True, "mode": "cpu_noop"})
        with self.assertRaises(ValueError):
            gb.ensure_guard_runner(gb.GuardRunner(None, "cpu"), "cuda:0")

        denied = gb.GuardRunner(lambda *a, **k: {"ok": False, "reason": "over"}, "cpu")
        with self.assertRaises(gb.VramGuardError):
            denied.check("init", "before", needed_extra_bytes=0)
        self.assertFalse(denied.records[-1].ok)
        denied_false = gb.GuardRunner(lambda *a, **k: False, "cpu")
        with self.assertRaises(gb.VramGuardError):
            denied_false.check("init", "before", needed_extra_bytes=0)
        failed = gb.GuardRunner(lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")), "cpu")
        with self.assertRaises(gb.VramGuardError):
            failed.check("init", "before", needed_extra_bytes=0)
        self.assertFalse(failed.records[-1].ok)

        for bad in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                cpu.check("init", "before", needed_extra_bytes=bad)
        with self.assertRaises(ValueError):
            cpu.check("init", "invalid-phase")
        with self.assertRaises(ValueError):
            cpu.check("", "before")
        ok = gb.GuardRunner(lambda *a, **k: {"ok": True, "extra": 1}, "cpu")
        with ok.stage("init", needed_extra_bytes=7):
            pass
        self.assertIn("init", [r.stage for r in ok.records])
        self.assertEqual([r.phase for r in ok.records], ["before", "after"])

    def test_stage_phase_immutable_limits_and_adapter_thresholds(self):
        for stage, phase in (
            ("init", "init"), ("data_load", "init"), ("shortlist_build", "init"),
            ("checkpoint_save_ep0", "init"), ("baseline_eval", "eval"),
            ("training_teardown", "eval"), ("train_epoch_1", "train"),
            ("train_epoch_12_step_34", "train"), ("checkpoint_save_ep2", "train"),
            ("checkpoint_reload_ep0", "reload"), ("eval_live_ep0", "eval"),
            ("eval_reloaded_ep12", "eval"),
        ):
            self.assertEqual(gb.stage_phase(stage), phase)
        for bad in ("train_epoch_0", "train_epoch_01", "eval_live_ep", "untrusted"):
            with self.assertRaises(ValueError):
                gb.stage_phase(bad)

        exact = types.SimpleNamespace(
            max_process_fraction=Fraction(14, 25),
            max_external_bytes=3_000_000_000,
            min_free_bytes=4_500_000_000,
            stale_telemetry_seconds=1.0,
        )
        gb.verify_immutable_draftguard_limits(exact)
        for field, value in (
            ("max_process_fraction", Fraction(3, 5)),
            ("max_external_bytes", 3_100_000_000),
            ("min_free_bytes", 4_400_000_000),
            ("stale_telemetry_seconds", 1.1),
        ):
            relaxed = types.SimpleNamespace(**vars(exact))
            setattr(relaxed, field, value)
            with self.assertRaises(gb.VramGuardError):
                gb.verify_immutable_draftguard_limits(relaxed)
        with self.assertRaises(gb.VramGuardError):
            gb.verify_immutable_draftguard_limits(types.SimpleNamespace())

        reserve = gb.IMMUTABLE_SAFETY_RESERVE_BYTES
        base_metrics = {
            "process_cap_bytes": 8_000_000_000,
            "process_use_bytes": 1_000_000_000,
            "free_bytes": 10_000_000_000,
            "external_bytes": 1_000_000_000,
        }
        guard = _MetricsGuard(base_metrics)
        with contextlib.ExitStack() as stack:
            adapter = gb.GuardLifecycleAdapter(
                guard, stack, temp_reader=lambda: 60_000, limits_obj=exact
            )
            res = adapter.check("data_load", "before", device="cuda:0", needed_extra_bytes=0)
            self.assertTrue(res["ok"])
            self.assertEqual(adapter.peak_mc, 60_000)
            self.assertIn("init", guard.phases)
            for dev in ("cuda:1", "cpu"):
                with self.assertRaises(gb.VramGuardError):
                    adapter.check("data_load", "before", device=dev)
            with self.assertRaises(gb.VramGuardError):
                adapter.check("data_load", "before", device="cuda:0", needed_extra_bytes=True)
            with self.assertRaises(gb.VramGuardError):
                adapter.check("data_load", "before", device="cuda:0", needed_extra_bytes=-1)
            adapter.check("train_epoch_1", "during", device="cuda:0", needed_extra_bytes=0)
            self.assertIn("train", guard.phases)
            for bad_temp in (100_000, 0):
                temp_guard = _MetricsGuard(base_metrics)
                temp_adapter = gb.GuardLifecycleAdapter(
                    temp_guard, stack, temp_reader=lambda v=bad_temp: v
                )
                with self.assertRaises(gb.VramGuardError):
                    temp_adapter.check("eval_live_ep1", "during", device="cuda:0")

            # Exact budget boundaries.
            def check_with(**overrides):
                m = dict(base_metrics)
                m.update(overrides)
                a = gb.GuardLifecycleAdapter(_MetricsGuard(m), stack, temp_reader=lambda: 50_000)
                return a.check("data_load", "before", device="cuda:0", needed_extra_bytes=0)

            check_with(process_use_bytes=8_000_000_000 - reserve, free_bytes=4_500_000_000 + reserve)
            with self.assertRaises(gb.VramGuardError):
                check_with(process_use_bytes=8_000_000_000 - reserve + 1, free_bytes=10_000_000_000)
            with self.assertRaises(gb.VramGuardError):
                check_with(process_use_bytes=1_000_000_000, free_bytes=4_500_000_000 + reserve - 1)
            check_with(external_bytes=3_000_000_000)
            with self.assertRaises(gb.VramGuardError):
                check_with(external_bytes=3_000_000_001)

            relaxed_adapter = types.SimpleNamespace(
                max_process_fraction=Fraction(3, 5), max_external_bytes=3_000_000_000,
                min_free_bytes=4_500_000_000, stale_telemetry_seconds=1.0,
            )
            with self.assertRaises(gb.VramGuardError):
                gb.GuardLifecycleAdapter(_MetricsGuard(base_metrics), stack, limits_obj=relaxed_adapter)

        for bad_spec in ("", "no_colon", "bad path:x", "pkg:attr:extra"):
            with self.assertRaises((ValueError, TypeError)):
                gb.resolve_guard_spec(bad_spec)


# ---------------------------------------------------------------------------
# Deterministic OneHot verifier distribution (NumPy + compiled C++ template)
# ---------------------------------------------------------------------------


class OneHotDistributionTests(unittest.TestCase):
    def test_expected_tau_formula_and_scripted_exact_verifier(self):
        for probs in (
            [0.5, 0.25, 0.15, 0.10],
            [0.0, 1.0, 0.5],
            [0.9] * 16,
            [1.0, 0.75, 0.2, 0.0, 0.6],
        ):
            tau = 1.0
            surv = 1.0
            for p in probs:
                surv *= p
                tau += surv
            self.assertAlmostEqual(rnp.onehot_expected_tau_np(probs), tau, places=12)

        # Scripted draws let us enumerate every draw path deterministically.
        p_rows = np.array(
            [
                [0.50, 0.30, 0.20],
                [0.20, 0.50, 0.30],
                [0.10, 0.20, 0.70],
                [0.40, 0.40, 0.20],
            ],
            dtype=np.float64,
        )
        drafts = [0, 1, 2]
        k_slots = len(drafts)
        weights_by_outcome: Counter[tuple[int, ...]] = Counter()
        first_tok = Counter()
        committed_hist = Counter()
        for draws in itertools.product(range(3), repeat=k_slots + 1):
            uniforms = []
            for j, draw in enumerate(draws):
                cdf = np.cumsum(p_rows[j], dtype=np.float64)
                cdf[-1] = 1.0
                lo = 0.0 if draw == 0 else float(cdf[draw - 1])
                hi = float(cdf[draw])
                self.assertGreater(hi, lo)
                uniforms.append(lo + 0.5 * (hi - lo))
            emitted, committed = rnp.verify_one_hot_exact_mc_np(
                p_rows, drafts, rng=ScriptedRng(uniforms)
            )
            want_emitted, _, want_committed = onehot_oracle(10, 0, drafts, list(draws))
            self.assertEqual(emitted, want_emitted)
            self.assertEqual(committed, want_committed)
            weight = float(np.prod([p_rows[j][draws[j]] for j in range(k_slots + 1)]))
            weights_by_outcome[tuple(emitted)] += weight
            first_tok[emitted[0]] += weight
            committed_hist[committed] += weight
        self.assertAlmostEqual(sum(weights_by_outcome.values()), 1.0, places=12)
        for tok in range(3):
            self.assertAlmostEqual(first_tok[tok], p_rows[0][tok], places=12)
        expected_tau = rnp.onehot_expected_tau_np([p_rows[j][drafts[j]] for j in range(k_slots)])
        measured_tau = sum(c * w for c, w in committed_hist.items())
        self.assertAlmostEqual(measured_tau, expected_tau, places=12)
        # Target law preserved on rejection: first emitted token law == p_0.
        self.assertAlmostEqual(committed_hist[1], 1.0 - p_rows[0][drafts[0]], places=12)


class CompiledCppQaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        harness_src = REPO_ROOT / ".wave17" / "qa" / "qa_harness.cpp"
        if not harness_src.is_file():
            raise unittest.SkipTest(f"C++ QA harness fixture missing: {harness_src}")
        compiler = shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
        if compiler is None:
            raise unittest.SkipTest("no C++ compiler available for host QA harness")
        cls.tmp = tempfile.TemporaryDirectory(prefix="hf2-qa-cpp-")
        cls.tmp_path = Path(cls.tmp.name)
        includes = [
            f"-I{REPO_ROOT / 'kernels/runtime/include'}",
            f"-I{REPO_ROOT / 'kernels/runtime/src'}",
            f"-I{REPO_ROOT / 'kernels/include'}",
            f"-I{REPO_ROOT / 'kernels/transport/include'}",
        ]
        cxxflags = [
            "-std=c++20", "-O3", "-DNDEBUG", "-Wall", "-Wextra", "-Werror",
            "-fno-fast-math", "-ffp-contract=off",
            "-D__HIP_PLATFORM_AMD__", "-ffunction-sections", "-fdata-sections",
        ]
        obj = cls.tmp_path / "df2_capture.o"
        proc = subprocess.run(
            [
                compiler, *cxxflags, *includes, "-c",
                str(REPO_ROOT / "kernels/runtime/src/df2_capture.cpp"), "-o", str(obj),
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise AssertionError(f"df2_capture.cpp host compile failed:\n{proc.stderr}")
        exe = cls.tmp_path / "qa_harness"
        proc = subprocess.run(
            [
                compiler, *cxxflags, *includes, str(harness_src), str(obj),
                "-Wl,--gc-sections", "-lamdhip64", "-lcrypto", "-lpthread", "-ldl",
                "-o", str(exe),
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise AssertionError(f"QA harness host link failed:\n{proc.stderr}")
        cls.exe = exe

    @classmethod
    def tearDownClass(cls):
        tmp = getattr(cls, "tmp", None)
        if tmp is not None:
            tmp.cleanup()

    def _run(self, *args: str, input_text: str | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(self.exe), *args], input=input_text, capture_output=True, text=True, check=False
        )

    def test_cpp_contracts_and_stage_bytes_arithmetic(self):
        proc = self._run("contracts")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = proc.stdout.strip().splitlines()
        text = "\n".join(lines)
        self.assertIn("CONTRACT tap_layers=8,14,20,39", text)
        self.assertIn("CONTRACT stage_layers=24,28,32,36", text)
        self.assertIn("CONTRACT tap_slot 9=0", text)
        self.assertIn("CONTRACT tap_slot 15=1", text)
        self.assertIn("CONTRACT tap_slot 21=2", text)
        self.assertIn("CONTRACT stage_slot 24=0", text)
        self.assertIn("CONTRACT stage_slot 28=1", text)
        self.assertIn("CONTRACT stage_slot 32=2", text)
        self.assertIn("CONTRACT stage_slot 36=3", text)
        self.assertTrue(all(line.endswith("=1") for line in lines if "stage_bytes_ok" in line))
        def padded(n: int) -> int:
            return (n + 255) & ~255

        sizes: dict[int, int] = {}
        for line in lines:
            if line.startswith("CONTRACT stage_bytes "):
                for token in line.split()[2:]:
                    key, value = token.split("=")
                    sizes[int(key)] = int(value)
        self.assertEqual(sizes.get(0), 0)
        self.assertEqual(
            sizes.get(1),
            padded(4 * 5120 * 2) + padded(512 * 2) + padded(4 * 512 * 2) + padded(4 * 512 * 4),
        )
        self.assertEqual(
            sizes.get(64),
            padded(4 * 64 * 5120 * 2) + padded(64 * 512 * 2)
            + padded(4 * 64 * 512 * 2) + padded(4 * 64 * 512 * 4),
        )

    def test_cpp_capture_export_tap_teacher_alignment_and_codec(self):
        with private_temp_dir("hf2-qa-cpp-trace-") as tmp:
            cpp_path = tmp / "cpp.df2trc2"
            proc = self._run("emit", str(cpp_path))
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("EMIT_OK n=10 p=4 rows=7", proc.stdout)
            tr = t2.read_df2trc2_trace(
                cpp_path, allow_synthetic=False, split="train", category="chat", trace_id="cpp"
            )
            self.assertEqual(tr.seq_len, 10)
            self.assertEqual(tr.prompt, 4)
            self.assertEqual(tr.teacher_k, 32)
            self.assertEqual(tr.tokens.tolist(), [11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
            self.assertEqual(tr.taps_bf16.shape, (4, 7, 5120))
            self.assertEqual(tr.windows_bf16.shape, (4, 10, 512))
            self.assertEqual(tr.picks.shape, (4, 7, 512))

            def bfval(seed: int) -> int:
                return 0x3C00 + (seed % 0x0300)

            # Tap rows exported from committed rows p-1..n-1; tap columns row-coded.
            for t in range(4):
                for row in range(7):
                    want = bfval(t * 100 + (4 - 1) + row)
                    self.assertTrue(bool(np.all(tr.taps_bf16[t, row, :] == np.uint16(want))), (t, row))
            # Windows/global KV rows remain indexed by committed absolute row.
            for r in range(10):
                self.assertTrue(bool(np.all(tr.global_kv_bf16[r, :] == np.uint16(bfval(500 + r)))))
                for st in range(4):
                    self.assertTrue(
                        bool(np.all(tr.windows_bf16[st, r, :] == np.uint16(bfval(600 + st * 20 + r))))
                    )
            # Picks at exported row idx j correspond to committed row r=3+j with time_limit r+1.
            for j in range(7):
                r = 3 + j
                lim = min(r + 1, 512)
                for st in range(4):
                    want = np.full(512, -1, dtype=np.int32)
                    want[:lim] = np.arange(r, r - lim, -1, dtype=np.int32)
                    self.assertTrue(np.array_equal(tr.picks[st, j], want), (j, st))
            # Alignment against teacher: anchor=a consumes tap row a-1, token[a], picks < a,
            # teacher row a (predicts token a+1), and labels tokens[a+1:].
            for anchor in (4, 5):
                sl = tr.training_slice(anchor, 4)
                for t in range(4):
                    self.assertTrue(
                        np.allclose(sl["taps"][t], bf16_u16_to_fp32(np.array([bfval(t * 100 + anchor - 1)], dtype=np.uint16))[0])
                    )
                self.assertEqual(sl["anchor_token"], anchor + 11)
                self.assertTrue(np.array_equal(sl["labels"], tr.tokens[anchor + 1 : anchor + 5]))
                self.assertTrue(np.array_equal(sl["teacher_ids"], tr.teacher_ids[anchor : anchor + 4]))
                self.assertTrue(np.array_equal(sl["labels"], sl["teacher_ids"][:, 0]))
                kv, mask = tr.build_shared_kv_640(anchor)
                for st in range(4):
                    self.assertEqual(int(mask[st, :128].sum()), anchor)
                    self.assertEqual(int(mask[st, 128:].sum()), anchor)
                    for k in range(anchor):
                        near_val = bf16_u16_to_fp32(
                            np.array([bfval(600 + st * 20 + k)], dtype=np.uint16)
                        )[0]
                        self.assertTrue(
                            bool(np.all(kv[st, 128 - anchor + k] == near_val)),
                            (anchor, st, k),
                        )
                        got = kv[st, 128 + k]
                        # Picks row at c_idx=anchor-p is committed row anchor-1: values [anchor-1..0].
                        want = bf16_u16_to_fp32(
                            np.array([bfval(500 + anchor - 1 - k)], dtype=np.uint16)
                        )[0]
                        self.assertTrue(bool(np.all(got == want)), (anchor, st, k))

            # Python-written trace round-trips byte-identically through C++ parse+serialize.
            py_tr = t2.make_synthetic_df2trc2_trace(
                seed=7, prompt=10, generated=14, teacher_k=32, with_pre_norm=True, sample_temp=0.7
            )
            py_path = tmp / "py.df2trc2"
            t2.write_df2trc2_trace(py_path, py_tr)
            rt_path = tmp / "rt.df2trc2"
            proc = self._run("roundtrip", str(py_path), str(rt_path), "1")
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(py_path.read_bytes(), rt_path.read_bytes())
            # Synthetic trace is refused when C++ real mode (allow_synthetic=0) is requested.
            bad_rt = tmp / "bad_rt.df2trc2"
            proc = self._run("roundtrip", str(py_path), str(bad_rt), "0")
            self.assertNotEqual(proc.returncode, 0)
            # Tampered payload is rejected by C++ SHA-256 check.
            tampered = tmp / "tampered.df2trc2"
            raw = bytearray(py_path.read_bytes())
            raw[-1] ^= 0x01
            tampered.write_bytes(bytes(raw))
            proc = self._run("roundtrip", str(tampered), str(tmp / "tampered_rt.df2trc2"), "1")
            self.assertNotEqual(proc.returncode, 0)

    def test_cpp_commit_host_span_rejects_chronology_duplicates_and_incomplete_steps(self):
        proc = self._run("errors")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        results = {}
        for line in proc.stdout.strip().splitlines():
            if not line.startswith("CASE "):
                continue
            parts = line.split()
            results[parts[1]] = parts[2]
        expected_reject = {
            "incomplete_taps", "incomplete_win", "incomplete_picks", "missing_kv",
            "empty_span", "decode_p0_zero", "null_token", "null_kv", "null_tap",
            "nonfinite_tap", "nonfinite_kv", "nonfinite_win", "image_token",
            "vocab_overflow", "duplicate_pick", "noncausal_pick",
            "pick_below_minus_one", "missing_picks", "decode_p0_without_prompt",
            "noncontiguous_second", "duplicate_position_commit", "export_short",
            "prefill_after_decode",
        }
        for name in expected_reject:
            self.assertEqual(results.get(name), "REJECT", f"{name}: {results.get(name)}")
        self.assertEqual(results.get("prefill_ok"), "ACCEPT")
        self.assertEqual(results.get("chunked_prefill"), "ACCEPT")
        self.assertIn("chunked_prefill ACCEPT prompt=4 rows=4", proc.stdout)

    def test_cpp_step_masks_rows_guard_fails_closed(self):
        proc = self._run("rowmask")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = proc.stdout.strip().splitlines()
        values = {line.split()[1].split("=")[0]: line.split("=")[1] for line in lines if "=" in line}
        self.assertEqual(values.get("control"), "ACCEPT")
        # StepMasks.rows is the staged row count; valid_rows beyond it must never be committed,
        # and rows==0 must not act as a wildcard.
        self.assertEqual(values.get("rows1_valid2"), "REJECT")
        self.assertEqual(values.get("rows0_valid1"), "REJECT")

    def test_cpp_onehot_verifier_exact_enumeration_and_target_law(self):
        # Exhaustive draw sequences over a 3-token vocabulary, K=3 drafts.
        drafts = [0, 1, 2]
        p_rows = np.array(
            [
                [0.50, 0.30, 0.20],
                [0.20, 0.50, 0.30],
                [0.10, 0.20, 0.70],
                [0.40, 0.40, 0.20],
            ],
            dtype=np.float64,
        )
        cases = []
        draw_seqs = list(itertools.product(range(3), repeat=4))
        for draws in draw_seqs:
            cases.append((10, 0, drafts, list(draws)))
        cases.extend(
            [
                (2, 0, [0, 1, 2], [0, 1, 2, 2]),
                (1, 0, [0, 1, 2], [0, 1, 2, 2]),
                (0, 0, [0, 1, 2], [0, 1, 2, 2]),
                (10, 1, [2, 1, 0], [2, 1, 0, 0]),
                (10, 1, [2, 1], [1, 0, 0]),
                (5, 0, [], [2]),
                (5, 2, [], [2]),
            ]
        )
        input_lines = [str(len(cases))]
        for remaining, eos, dr, draws in cases:
            input_lines.append(
                " ".join(map(str, [remaining, eos, len(dr), *dr, *draws]))
            )
        proc = self._run("onehot", input_text="\n".join(input_lines) + "\n")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = proc.stdout.strip().splitlines()
        self.assertEqual(len(lines), len(cases))
        first_tok = Counter()
        committed_hist = Counter()
        for idx, (line, case) in enumerate(zip(lines, cases, strict=True)):
            nums = list(map(int, line.split()))
            status, samples, n_emitted = nums[0], nums[1], nums[2]
            emitted = nums[3:]
            remaining, eos, dr, draws = case
            want, want_samples, want_n = onehot_oracle(remaining, eos, dr, draws)
            self.assertEqual(status, 0)
            self.assertEqual(emitted, want, f"case {idx}")
            self.assertEqual(samples, want_samples, f"case {idx}")
            self.assertEqual(n_emitted, want_n, f"case {idx}")
            if remaining == 10 and eos == 0 and dr == drafts:
                weight = float(np.prod([p_rows[j][draws[j]] for j in range(4)]))
                first_tok[emitted[0]] += weight
                committed_hist[len(emitted)] += weight
        self.assertAlmostEqual(sum(committed_hist.values()), 1.0, places=12)
        for tok in range(3):
            self.assertAlmostEqual(first_tok[tok], p_rows[0][tok], places=12)
        expected_tau = rnp.onehot_expected_tau_np([p_rows[j][drafts[j]] for j in range(3)])
        self.assertAlmostEqual(
            sum(c * w for c, w in committed_hist.items()), expected_tau, places=12
        )


# ---------------------------------------------------------------------------
# Torch-only tests (skipped when torch is absent); exercised via NumPy above.
# ---------------------------------------------------------------------------


@unittest.skipUnless(torch is not None, "torch unavailable on this host; NumPy math oracle covers the same math")
class TorchObjectiveAndOneHotTests(unittest.TestCase):
    def test_objective_full_and_shortlist_partition_matches_oracle(self):
        from haloflash2 import objective as hf_obj

        rng = np.random.default_rng(123)
        bsz, k_slots, vocab, tk = 2, 3, 12, 5
        raw = rng.normal(0.0, 1.2, size=(bsz, k_slots, vocab)).astype(np.float32)
        logp = rnp._log_softmax(raw, axis=-1)
        top_v, top_i = rnp.deterministic_topk_np(logp, tk)
        tail = np.log(
            np.maximum(1.0 - np.sum(np.exp(top_v.astype(np.float64)), axis=-1, keepdims=True), 1e-12)
        ).astype(np.float32)
        teacher_logp = np.concatenate([top_v.astype(np.float32), tail], axis=-1)
        labels = top_i[:, :, 0].copy()
        student = rng.normal(0.0, 0.7, size=(bsz, k_slots, vocab)).astype(np.float32)
        slot_mask = np.array([[True, True, True], [True, False, False]])
        pos_w = np.exp(-np.arange(k_slots, dtype=np.float32) / 7.0)
        oracle = oracle_distill_full(
            student, labels, top_i, teacher_logp, slot_mask=slot_mask,
            pos_weights=pos_w, alpha=0.2, kl_weight=0.7, ce_weight=0.3,
        )
        s = torch.from_numpy(student)
        t_ids = torch.from_numpy(top_i)
        t_lp = torch.from_numpy(teacher_logp)
        lbl = torch.from_numpy(labels)
        mask = torch.from_numpy(slot_mask)
        pw = torch.from_numpy(pos_w)
        kl_loss, _ = hf_obj.distill_kl_loss(
            s, t_ids, t_lp, lbl, slot_mask=mask, pos_weights=pw, alpha=0.2
        )
        ce_loss, _ = hf_obj.distill_ce_loss(
            s, lbl, slot_mask=mask, pos_weights=pw, alpha=0.2
        )
        self.assertAlmostEqual(float(kl_loss), float(oracle["kl_loss"]), delta=1e-5)
        self.assertAlmostEqual(float(ce_loss), float(oracle["ce_loss"]), delta=1e-5)
        tv_loss, _ = hf_obj.distill_tv_and_hybrid_lk_loss(
            s, t_ids, t_lp, lbl, slot_mask=mask, pos_weights=pw, alpha=0.2, pure_tv=True
        )
        self.assertAlmostEqual(float(tv_loss), float(oracle["tv_loss"]), delta=1e-5)

    def test_onehot_full_logits_topk_hit_count_is_not_constant(self):
        from haloflash2 import objective as hf_obj

        tr = t2.make_synthetic_df2trc2_trace(
            seed=5, prompt=6, generated=10, teacher_k=8, synthetic=True, vocab_size=48
        )
        # SyntheticYocoTargetLM-style full logits are optional; attach deliberately ordered rows.
        logits = np.full((tr.seq_len, 48), -8.0, dtype=np.float32)
        for row in range(tr.seq_len):
            logits[row, tr.teacher_ids[row, :8]] = np.linspace(4.0, 0.0, 8, dtype=np.float32)
        tr.teacher_full_logits = logits
        anchor = tr.prompt
        drafts = [int(tr.teacher_ids[anchor, 0]), 47, 46]
        oh = hf_obj.onehot_step_probs_for_trace(tr, anchor, drafts, temperature=1.0)
        self.assertTrue(oh["exact_available"])
        self.assertEqual(oh["mode"], "full_logits_exact")
        # Only the first draft token is in the captured top-k; 47/46 are outside it.
        self.assertEqual(oh["topk_hit_slots"], 1)


if __name__ == "__main__":
    unittest.main()
