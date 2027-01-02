"""Real DF2TRC2 binary trace codec and fail-closed dataset manifest auditor.

Byte-exact counterpart to kernels/runtime/src/df2_capture.{hpp,cpp}.
Never synthesizes missing real features: DF2TRC1 files (which lack Layer 8/14/20
hidden taps and Layer 24 window/picks) are explicitly rejected with
MissingRealFeaturesError. Test split traces are unconditionally sealed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import unicodedata
from typing import Any

import numpy as np

from .safetensors_io import (
    bf16_u16_isfinite,
    bf16_u16_to_fp32,
    fp32_to_bf16_u16,
    require,
    sha256_bytes,
    sha256_file,
)

TARGET_VOCAB_SIZE = 129280
TARGET_HIDDEN_SIZE = 5120
TARGET_TAP_LAYERS = (8, 14, 20, 39)
YOCO_KV_LAYER = 20
YOCO_INDEX_LAYERS = (24, 28, 32, 36)
KV_SHARED_DIM = 512
K_WINDOW = 128
K_INDEX_TOPK = 512
K_SHARED_POS = K_WINDOW + K_INDEX_TOPK  # 640 fixed positions
N_TAPS = 4
N_STAGES = 4

TARGET_ID = "b6a7c0e6f72a9aa6748ab428b44f7bb2944496508309ec10cd6df4c23d85a11b"
TOKENIZER_ID = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
IMAGE_ID = 129264
EOS_ID = 1

MAGIC_V1 = b"DF2TRC1\0"
MAGIC_V2 = b"DF2TRC2\0"
HEADER_V2 = struct.Struct("<8s8I32s32s32s")  # 136 bytes, little-endian
assert HEADER_V2.size == 136

FLAG_SYNTHETIC = 1 << 0
FLAG_HAS_PRE_NORM = 1 << 1
FLAG_FULL_HIDDEN = 1 << 2
FLAG_HAS_SAMPLED_META = 1 << 3
FLAG_FEATURE_ONLY = 1 << 4
FLAG_TEACHER_ENABLED = 1 << 5
ALL_FLAGS_MASK = (
    FLAG_SYNTHETIC
    | FLAG_HAS_PRE_NORM
    | FLAG_FULL_HIDDEN
    | FLAG_HAS_SAMPLED_META
    | FLAG_FEATURE_ONLY
    | FLAG_TEACHER_ENABLED
)

SUFFIX_FEATURE_ONLY = ".features.df2trc2"
SUFFIX_TEACHER_ENABLED = ".teacher.df2trc2"

MAX_TRACE_BYTES = 1024 * 1024 * 1024  # 1 GiB safety cap per trace (supports up to 32K seqs)
MAX_SEQ_LEN = 32768
MAX_TEACHER_K = 512
MIN_REAL_TEACHER_K = 32
DEFAULT_SEED = 20260410

FORBIDDEN = frozenset(
    {
        "chat_rdma",
        "chat_t06",
        "reason_sqrt2",
        "code_spsc",
        "nums_60",
        "code_edit",
        "big_edit128",
        "v151_live_bench.jsonl",
        "run_v11_bench.py",
        "verify_v111_live.py",
    }
)
CATEGORIES = frozenset({"chat", "coding", "reasoning", "tool-use", "agentic-edits"})
VALID_TAIL_POLICIES = frozenset({"error", "mask", "skip_and_report"})


class MissingRealFeaturesError(ValueError):
    """Raised fail-closed whenever required real DF2TRC2 features are absent."""


def private_umask() -> None:
    os.umask(0o077)


def is_digest(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdef" for c in value
    )


def prompt_key(ids: np.ndarray) -> str:
    arr = np.ascontiguousarray(ids, dtype="<i4")
    return hashlib.sha256(arr.tobytes(order="C")).hexdigest()


def canonical(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def split_for(group: str) -> str:
    require(is_digest(group), "bad group id")
    bucket = int(group, 16) % 1000
    return "train" if bucket < 850 else "val" if bucket < 925 else "test"


def check_prompt_text(text: str, denied: dict[int, set[str]]) -> None:
    norm = canonical(text)
    require(not any(k.casefold() in norm for k in FORBIDDEN), "protected benchmark identifier")
    for length, banned in denied.items():
        for i in range(len(norm) - length + 1):
            value = hashlib.sha256(norm[i : i + length].encode()).hexdigest()
            require(value not in banned, "protected prompt overlap")


def _check_rank_indices(ranks: Any) -> None:
    require(
        isinstance(ranks, list)
        and len(ranks) == 3
        and all(is_digest(r) for r in ranks)
        and len(set(ranks)) == 3,
        "need three distinct approved rank index hashes",
    )


def _no_duplicate_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(items)
    require(len(out) == len(items), "duplicate manifest key")
    return out


def df2trc2_layout(
    n: int,
    p: int,
    teacher_k: int,
    *,
    has_pre_norm: bool,
    full_hidden: bool,
    has_sampled_meta: bool,
    hidden_size: int = TARGET_HIDDEN_SIZE,
    kv_shared_dim: int = KV_SHARED_DIM,
    k_window: int = K_WINDOW,
    k_index_topk: int = K_INDEX_TOPK,
    n_taps: int = N_TAPS,
    n_stages: int = N_STAGES,
    min_tail: int = 6,
) -> list[tuple[str, np.dtype, tuple[int, ...]]]:
    require(1 <= p <= n - min_tail and n <= MAX_SEQ_LEN, "bad DF2TRC2 sequence/prompt dimensions")
    require(0 <= teacher_k <= MAX_TEACHER_K, "bad DF2TRC2 teacher_k")
    require(n_taps == N_TAPS, f"HaloFlash-2 requires n_taps={N_TAPS}, got {n_taps}")
    require(n_stages == N_STAGES, f"HaloFlash-2 requires n_stages={N_STAGES}, got {n_stages}")
    c = n - p + 1
    h = n if full_hidden else c
    w_len = n - max(p - k_window, 0)
    layout: list[tuple[str, np.dtype, tuple[int, ...]]] = [
        ("tokens", np.dtype("<i4"), (n,)),
        ("taps", np.dtype("<u2"), (n_taps, h, hidden_size)),
    ]
    if has_pre_norm:
        layout.append(("pre_norm", np.dtype("<u2"), (h, hidden_size)))
    layout.extend(
        [
            ("global_kv", np.dtype("<u2"), (n, kv_shared_dim)),
            ("windows", np.dtype("<u2"), (n_stages, w_len, kv_shared_dim)),
            ("picks", np.dtype("<i4"), (n_stages, c, k_index_topk)),
        ]
    )
    if teacher_k > 0:
        layout.append(("teacher_ids", np.dtype("<i4"), (n, teacher_k)))
        layout.append(("teacher_logp", np.dtype("<f4"), (n, teacher_k + 1)))
    if has_sampled_meta:
        layout.append(("sample_temp", np.dtype("<f4"), (1,)))
        layout.append(("sample_top_p", np.dtype("<f4"), (1,)))
        layout.append(("sample_top_k", np.dtype("<i4"), (1,)))
    return layout


@dataclass
class Trace2Data:
    """In-memory DF2TRC2 trace holding all real HaloFlash-2 conditioning and YOCO KV/index features.

    BF16 arrays are stored canonically as little-endian uint16 bit patterns (or FP32 in
    small synthetic tests) so binary serialization is bit-exact across C++ and Python.
    """

    prompt: int
    tokens: np.ndarray           # int64 [n]
    taps_bf16: np.ndarray        # uint16 [4, h, H] (layers 8, 14, 20, 39)
    global_kv_bf16: np.ndarray   # uint16 [n, kv_shared_dim] (Layer-20 YOCO KV latent)
    windows_bf16: np.ndarray     # uint16 [4, w_len, kv_shared_dim] (layers 24, 28, 32, 36)
    picks: np.ndarray            # int32 [4, c, k_index_topk] (-1 masked, strictly causal)
    pre_norm_bf16: np.ndarray | None = None
    teacher_ids: np.ndarray | None = None    # int64 [n, teacher_k]
    teacher_logp: np.ndarray | None = None   # float32 [n, teacher_k + 1]
    teacher_full_logits: np.ndarray | None = None  # optional small-vocab exact logits [n, V] for synthetic tests
    sample_temp: float | None = None
    sample_top_p: float | None = None
    sample_top_k: int | None = None
    full: bool = False
    synthetic: bool = False
    vocab_size: int = TARGET_VOCAB_SIZE
    hidden_size: int = TARGET_HIDDEN_SIZE
    kv_shared_dim: int = KV_SHARED_DIM
    k_window: int = K_WINDOW
    k_index_topk: int = K_INDEX_TOPK
    category: str = "chat"
    split: str = "train"
    trace_id: str = ""

    @property
    def teacher_k(self) -> int:
        if self.teacher_ids is None:
            return 0
        require(self.teacher_ids.ndim == 2, "invalid teacher_ids shape")
        return int(self.teacher_ids.shape[1])

    @property
    def capture_kind(self) -> str:
        return "teacher_enabled" if self.teacher_k > 0 else "feature_only"

    @property
    def seq_len(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def window_origin(self) -> int:
        return max(int(self.prompt) - int(self.k_window), 0)

    @property
    def k_shared_pos(self) -> int:
        return int(self.k_window) + int(self.k_index_topk)

    def validate(self, *, allow_tiny_dims: bool = False, allow_feature_only: bool = False) -> None:
        require(sys.byteorder == "little", "little-endian host required")
        require(self.split != "test", "test split is sealed and forbidden")
        require(self.split in {"train", "val"}, f"invalid split {self.split!r}")
        require(self.category in CATEGORIES, f"invalid category {self.category!r}")
        if not allow_tiny_dims:
            require(
                self.vocab_size == TARGET_VOCAB_SIZE
                and self.hidden_size == TARGET_HIDDEN_SIZE
                and self.kv_shared_dim == KV_SHARED_DIM
                and self.k_window == K_WINDOW
                and self.k_index_topk == K_INDEX_TOPK,
                "real DF2TRC2 trace requires target dimensions (V=129280, H=5120, KV=512, W=128, TopK=512)",
            )

        require(self.tokens.ndim == 1 and np.issubdtype(self.tokens.dtype, np.integer), "invalid tokens")
        n = int(self.tokens.shape[0])
        p = int(self.prompt)
        min_tail = 2 if allow_tiny_dims else 6
        require(1 <= p <= n - min_tail and n <= MAX_SEQ_LEN, "bad trace length/prompt")
        require(int(self.tokens.min()) >= 0 and int(self.tokens.max()) < self.vocab_size, "token out of range")
        if self.vocab_size == TARGET_VOCAB_SIZE:
            require(not bool(np.any(self.tokens == IMAGE_ID)), "image token in text replay")
        require(not bool(np.any(self.tokens[p:-1] == EOS_ID)), "trajectory extends after EOS")

        c = n - p + 1
        h_expected = n if self.full else c
        w_expected = n - self.window_origin

        require(
            self.taps_bf16.shape == (N_TAPS, h_expected, self.hidden_size)
            and self.taps_bf16.dtype == np.uint16,
            f"invalid taps_bf16 shape/dtype: {self.taps_bf16.shape} {self.taps_bf16.dtype}",
        )
        require(bf16_u16_isfinite(self.taps_bf16), "nonfinite taps_bf16")

        if self.pre_norm_bf16 is not None:
            require(
                self.pre_norm_bf16.shape == (h_expected, self.hidden_size)
                and self.pre_norm_bf16.dtype == np.uint16,
                "invalid pre_norm_bf16 shape/dtype",
            )
            require(bf16_u16_isfinite(self.pre_norm_bf16), "nonfinite pre_norm_bf16")

        require(
            self.global_kv_bf16.shape == (n, self.kv_shared_dim)
            and self.global_kv_bf16.dtype == np.uint16,
            "invalid global_kv_bf16 shape/dtype",
        )
        require(bf16_u16_isfinite(self.global_kv_bf16), "nonfinite global_kv_bf16")

        require(
            self.windows_bf16.shape == (N_STAGES, w_expected, self.kv_shared_dim)
            and self.windows_bf16.dtype == np.uint16,
            "invalid windows_bf16 shape/dtype",
        )
        require(bf16_u16_isfinite(self.windows_bf16), "nonfinite windows_bf16")

        require(
            self.picks.shape == (N_STAGES, c, self.k_index_topk)
            and self.picks.dtype == np.int32,
            "invalid picks shape/dtype",
        )
        times = np.arange(p, n + 1, dtype=np.int32)[None, :, None]
        require(bool(np.all((self.picks >= -1) & (self.picks < times))), "noncausal picks detected")
        valid_counts = (self.picks >= 0).sum(axis=-1, keepdims=True)
        expected_counts = np.minimum(times, self.k_index_topk)
        require(bool(np.all(valid_counts == expected_counts)), "missing causal picks")
        sorted_picks = np.sort(self.picks, axis=-1)
        dup = (sorted_picks[..., 1:] == sorted_picks[..., :-1]) & (sorted_picks[..., 1:] >= 0)
        require(not bool(np.any(dup)), "duplicate picks detected")

        # Never allow silently synthesized all-zero taps/KV in real mode.
        if not self.synthetic:
            for tap_i in range(N_TAPS):
                if not bool(np.any(self.taps_bf16[tap_i] != 0)):
                    raise MissingRealFeaturesError(
                        f"real DF2TRC2 tap[{tap_i}] (layer {TARGET_TAP_LAYERS[tap_i]}) is identically zero"
                    )
            if not bool(np.any(self.global_kv_bf16 != 0)):
                raise MissingRealFeaturesError("real DF2TRC2 Layer-20 global_kv is identically zero")
            for st_i in range(N_STAGES):
                if not bool(np.any(self.windows_bf16[st_i] != 0)):
                    raise MissingRealFeaturesError(
                        f"real DF2TRC2 window[{st_i}] (layer {YOCO_INDEX_LAYERS[st_i]}) is identically zero"
                    )

        require((self.teacher_ids is None) == (self.teacher_logp is None), "incomplete teacher capture")
        if self.teacher_full_logits is not None:
            require(self.teacher_full_logits.shape == (n, self.vocab_size), "invalid teacher_full_logits shape")
            require(bool(np.isfinite(self.teacher_full_logits).all()), "nonfinite teacher_full_logits")

        if not self.synthetic and self.teacher_k < MIN_REAL_TEACHER_K and not (
            allow_feature_only and self.teacher_k == 0
        ):
            raise MissingRealFeaturesError(
                f"real teacher-enabled DF2TRC2 requires teacher_k >= {MIN_REAL_TEACHER_K}, got {self.teacher_k}"
            )

        if self.teacher_ids is not None and self.teacher_logp is not None:
            tk = self.teacher_k
            require(0 < tk <= MAX_TEACHER_K, "invalid teacher_k")
            require(
                self.teacher_ids.shape == (n, tk) and np.issubdtype(self.teacher_ids.dtype, np.integer),
                "invalid teacher_ids",
            )
            require(
                self.teacher_logp.shape == (n, tk + 1) and self.teacher_logp.dtype == np.float32,
                "invalid teacher_logp",
            )
            require(bool(np.all(np.isfinite(self.teacher_logp))), "nonfinite teacher_logp")
            require(
                int(self.teacher_ids.min()) >= 0 and int(self.teacher_ids.max()) < self.vocab_size,
                "out-of-range teacher_ids",
            )
            if tk > 1:
                sorted_ids = np.sort(self.teacher_ids, axis=-1)
                require(bool(np.all(np.diff(sorted_ids, axis=-1) > 0)), "duplicate teacher_id")
                require(bool(np.all(np.diff(self.teacher_logp[:, :-1], axis=-1) <= 1e-6)), "unsorted teacher_logp")
            require(bool(np.all(self.teacher_logp <= 1e-6)), "positive teacher_logp")
            lse = np.logaddexp.reduce(self.teacher_logp.astype(np.float64), axis=-1)
            require(bool(np.all(np.abs(lse) < 2e-5)), "unnormalized teacher_logp")
            if not self.synthetic and self.sample_temp is None:
                require(
                    bool(np.array_equal(self.teacher_ids[p - 1 : -1, 0], self.tokens[p:])),
                    "greedy replay disagrees with captured teacher top-1 tokens",
                )

        if self.sample_temp is None:
            require(self.sample_top_p is None and self.sample_top_k is None, "unexpected sample metadata")
        else:
            require(
                math.isfinite(self.sample_temp) and self.sample_temp > 0.0,
                "sample_temp must be finite and > 0",
            )
            require(
                self.sample_top_p is not None and 0.0 < self.sample_top_p <= 1.0,
                "sample_top_p must be in (0, 1]",
            )
            require(
                self.sample_top_k is not None and 0 <= self.sample_top_k <= self.vocab_size,
                "sample_top_k out of range",
            )

    def teacher_draft_ranks(self, anchor: int, drafts: list[int]) -> list[int] | None:
        """Return captured ranks for tokens after anchor, -1 for misses, None without top-k."""
        end = anchor + len(drafts)
        require(self.prompt <= anchor and end < self.seq_len, "draft outside completion")
        require(
            all((type(tok) is int or isinstance(tok, np.integer)) and 0 <= tok < self.vocab_size for tok in drafts),
            "invalid proposal token",
        )
        if self.teacher_ids is None:
            return None
        require(self.teacher_k > 0 and self.teacher_ids.shape[0] == self.seq_len, "misaligned teacher_ids")
        ranks = []
        for row, token in zip(self.teacher_ids[anchor:end], drafts, strict=True):
            matches = np.flatnonzero(row == token)
            ranks.append(int(matches[0]) if matches.size else -1)
        return ranks

    def causal_hidden_index(self, anchor: int) -> int:
        require(self.prompt <= anchor < self.seq_len, "anchor outside completion")
        return (anchor - 1) if self.full else (anchor - self.prompt)

    def build_shared_kv_640(self, anchor: int) -> tuple[np.ndarray, np.ndarray]:
        """Gather exact fixed 640-position YOCO Layer-20 KV + near-window context strictly < anchor.

        Returns:
          shared_kv: float32 [4, k_window + k_index_topk, kv_shared_dim]
          shared_mask: bool [4, k_window + k_index_topk]
        Guarded for processed == 0: returns all-zero context with all-False mask.
        """
        w = int(self.k_window)
        tk = int(self.k_index_topk)
        kv_d = int(self.kv_shared_dim)
        total_pos = w + tk
        shared_kv = np.zeros((N_STAGES, total_pos, kv_d), dtype=np.float32)
        shared_mask = np.zeros((N_STAGES, total_pos), dtype=bool)
        if anchor == 0:
            return shared_kv, shared_mask

        require(self.prompt <= anchor < self.seq_len, "anchor outside completion")

        # 1. Near window: last w positions [max(0, anchor - w) .. anchor - 1] right-aligned in 0..w-1.
        win_start = max(0, anchor - w)
        win_count = anchor - win_start
        src_start = win_start - self.window_origin
        require(src_start >= 0 and src_start + win_count <= self.windows_bf16.shape[1], "window slice OOB")
        dst_start = w - win_count
        shared_kv[:, dst_start:w, :] = bf16_u16_to_fp32(
            self.windows_bf16[:, src_start : src_start + win_count, :]
        )
        shared_mask[:, dst_start:w] = True

        # 2. Target indexer top-k picks from Layer-20 global_kv (positions strictly < anchor).
        c_idx = anchor - self.prompt
        picks_a = self.picks[:, c_idx, :]  # [4, tk]
        require(bool(np.all((picks_a >= -1) & (picks_a < anchor))), "noncausal pick in shared KV gather")
        valid = picks_a >= 0
        if bool(np.any(valid)):
            safe_idx = np.where(valid, picks_a, 0)
            gathered = bf16_u16_to_fp32(self.global_kv_bf16[safe_idx])  # [4, tk, kv_d]
            shared_kv[:, w:, :] = np.where(valid[:, :, None], gathered, 0.0)
            shared_mask[:, w:] = valid

        return shared_kv, shared_mask

    def causal_anchor_inputs(self, anchor: int) -> dict[str, Any]:
        """Return strictly causal HaloFlash-2 inputs at anchor `a` (taps[a-1], token[a], shared KV < a)."""
        idx = self.causal_hidden_index(anchor)
        taps_fp32 = bf16_u16_to_fp32(self.taps_bf16[:, idx, :])  # [4, H]
        shared_kv, shared_mask = self.build_shared_kv_640(anchor)
        return {
            "taps": taps_fp32,
            "anchor_token": int(self.tokens[anchor]),
            "shared_kv": shared_kv,
            "shared_mask": shared_mask,
            "anchor": int(anchor),
        }

    def training_slice(
        self,
        anchor: int,
        k_slots: int,
        *,
        allow_partial: bool = False,
        require_captured: bool = True,
    ) -> dict[str, Any]:
        """Extract strictly causal HaloFlash-2 inputs + K future labels and teacher distributions."""
        require(self.prompt <= anchor < self.seq_len - 1, "anchor has no future tokens")
        require(k_slots >= 1, "k_slots must be >= 1")
        avail = self.seq_len - 1 - anchor
        if not allow_partial:
            require(avail >= k_slots, "incomplete K-slot training block")
        valid_len = min(k_slots, avail)

        base = self.causal_anchor_inputs(anchor)
        labels = np.zeros(k_slots, dtype=np.int64)
        labels[:valid_len] = self.tokens[anchor + 1 : anchor + 1 + valid_len]
        slot_mask = np.zeros(k_slots, dtype=bool)
        slot_mask[:valid_len] = True

        out: dict[str, Any] = {
            **base,
            "labels": labels,
            "slot_mask": slot_mask,
        }

        if require_captured:
            if self.teacher_ids is None or self.teacher_logp is None:
                raise MissingRealFeaturesError(
                    "teacher_mode requires captured teacher_ids and teacher_logp in DF2TRC2 trace"
                )
        if self.teacher_ids is not None and self.teacher_logp is not None:
            tk = self.teacher_k
            t_ids = np.zeros((k_slots, tk), dtype=np.int64)
            t_logp = np.full((k_slots, tk + 1), -20.0, dtype=np.float32)
            t_logp[:, -1] = 0.0
            t_ids[:valid_len] = self.teacher_ids[anchor : anchor + valid_len]
            t_logp[:valid_len] = self.teacher_logp[anchor : anchor + valid_len]
            out["teacher_ids"] = t_ids
            out["teacher_logp"] = t_logp

        if self.teacher_full_logits is not None:
            fl = np.zeros((k_slots, self.vocab_size), dtype=np.float32)
            fl[:valid_len] = self.teacher_full_logits[anchor : anchor + valid_len]
            out["teacher_full_logits"] = fl

        return out


def read_df2trc2_trace(
    path: Path | str,
    *,
    expected_sha: str | None = None,
    split: str = "train",
    category: str = "chat",
    trace_id: str = "",
    allow_synthetic: bool = False,
    allow_feature_only: bool = False,
    expected_target_id: str = TARGET_ID,
    expected_tokenizer_id: str = TOKENIZER_ID,
) -> Trace2Data:
    """Read and fail-closed validate a DF2TRC2 binary trace file.

    Refuses DF2TRC1 files explicitly (never synthesizes missing taps or Layer-24 picks).
    """
    require(sys.byteorder == "little", "little-endian host required")
    require(split != "test", "test split is sealed and forbidden")
    file_path = Path(path)
    require(not file_path.is_symlink(), "symlinked trace forbidden")
    size = file_path.stat().st_size
    require(HEADER_V2.size < size <= MAX_TRACE_BYTES, "invalid DF2TRC2 trace file size")
    data = file_path.read_bytes()
    if expected_sha is not None:
        require(sha256_bytes(data) == expected_sha, "trace file digest changed")

    if data[:8] == MAGIC_V1:
        raise MissingRealFeaturesError(
            f"{file_path.name} is DF2TRC1 (v1), which lacks Layer 8/14/20 hidden taps and "
            "Layer 24 window/top-512 picks; HaloFlash-2 refuses to synthesize missing real features"
        )

    (
        magic,
        version,
        flags,
        n,
        p,
        teacher_k,
        n_taps,
        n_stages,
        reserved,
        target,
        tok,
        check,
    ) = HEADER_V2.unpack_from(data)
    require(magic == MAGIC_V2 and version == 2 and reserved == 0, "bad DF2TRC2 header")
    require((flags & ~ALL_FLAGS_MASK) == 0, f"unknown DF2TRC2 flags 0x{flags:x}")
    require(target.hex() == expected_target_id and tok.hex() == expected_tokenizer_id, "wrong target/tokenizer id")
    require(hashlib.sha256(data[:104] + data[136:]).digest() == check, "DF2TRC2 checksum mismatch")

    is_synth = bool(flags & FLAG_SYNTHETIC)
    has_pre = bool(flags & FLAG_HAS_PRE_NORM)
    is_full = bool(flags & FLAG_FULL_HIDDEN)
    has_sampled = bool(flags & FLAG_HAS_SAMPLED_META)
    flag_feat_only = bool(flags & FLAG_FEATURE_ONLY)
    flag_teacher = bool(flags & FLAG_TEACHER_ENABLED)
    require(not (flag_feat_only and flag_teacher), "conflicting DF2TRC2 feature-only and teacher-enabled flags")
    if flag_feat_only:
        require(teacher_k == 0, "feature-only DF2TRC2 file must have teacher_k == 0")
    if flag_teacher:
        require(teacher_k > 0, "teacher-enabled DF2TRC2 file must have teacher_k > 0")
    if not allow_synthetic:
        require(not is_synth, "synthetic trace forbidden in real mode")
    if not allow_feature_only and not is_synth and teacher_k == 0:
        raise MissingRealFeaturesError(
            f"{file_path.name} is a feature-only DF2TRC2 trace (teacher_k=0); pass allow_feature_only=True "
            "for non-teacher feature inspection or supply a *.teacher.df2trc2 file for distillation"
        )

    layout = df2trc2_layout(
        n,
        p,
        teacher_k,
        has_pre_norm=has_pre,
        full_hidden=is_full,
        has_sampled_meta=has_sampled,
        n_taps=n_taps,
        n_stages=n_stages,
    )
    arrays: dict[str, np.ndarray] = {}
    offset = HEADER_V2.size
    for name, np_dt, shape in layout:
        count = math.prod(shape)
        nbytes = count * np_dt.itemsize
        require(offset + nbytes <= len(data), f"truncated DF2TRC2 payload at {name}")
        arr = np.frombuffer(data, dtype=np_dt, count=count, offset=offset).reshape(shape).copy()
        offset += nbytes
        arrays[name] = arr
    require(offset == len(data), "trailing bytes in DF2TRC2 payload")

    sample_temp = float(arrays["sample_temp"][0]) if has_sampled else None
    sample_top_p = float(arrays["sample_top_p"][0]) if has_sampled else None
    sample_top_k = int(arrays["sample_top_k"][0]) if has_sampled else None

    trace = Trace2Data(
        prompt=int(p),
        tokens=arrays["tokens"].astype(np.int64),
        taps_bf16=arrays["taps"],
        global_kv_bf16=arrays["global_kv"],
        windows_bf16=arrays["windows"],
        picks=arrays["picks"],
        pre_norm_bf16=arrays.get("pre_norm"),
        teacher_ids=arrays["teacher_ids"].astype(np.int64) if "teacher_ids" in arrays else None,
        teacher_logp=arrays.get("teacher_logp"),
        sample_temp=sample_temp,
        sample_top_p=sample_top_p,
        sample_top_k=sample_top_k,
        full=is_full,
        synthetic=is_synth,
        vocab_size=TARGET_VOCAB_SIZE,
        hidden_size=TARGET_HIDDEN_SIZE,
        kv_shared_dim=KV_SHARED_DIM,
        k_window=K_WINDOW,
        k_index_topk=K_INDEX_TOPK,
        category=category,
        split=split,
        trace_id=trace_id or file_path.stem,
    )
    trace.validate(allow_tiny_dims=False, allow_feature_only=allow_feature_only)
    return trace


def write_df2trc2_trace(
    path: Path | str,
    trace: Trace2Data,
    *,
    target_id: str = TARGET_ID,
    tokenizer_id: str = TOKENIZER_ID,
) -> Path:
    """Write a DF2TRC2 binary trace file atomically (O_EXCL + fsync + mode 0600)."""
    trace.validate(allow_tiny_dims=False, allow_feature_only=(trace.teacher_k == 0))
    n, p, tk = trace.seq_len, trace.prompt, trace.teacher_k
    has_pre = trace.pre_norm_bf16 is not None
    has_sampled = trace.sample_temp is not None

    fields: dict[str, np.ndarray] = {
        "tokens": np.ascontiguousarray(trace.tokens, dtype="<i4"),
        "taps": np.ascontiguousarray(trace.taps_bf16, dtype="<u2"),
        "global_kv": np.ascontiguousarray(trace.global_kv_bf16, dtype="<u2"),
        "windows": np.ascontiguousarray(trace.windows_bf16, dtype="<u2"),
        "picks": np.ascontiguousarray(trace.picks, dtype="<i4"),
    }
    if has_pre:
        assert trace.pre_norm_bf16 is not None
        fields["pre_norm"] = np.ascontiguousarray(trace.pre_norm_bf16, dtype="<u2")
    if tk > 0:
        assert trace.teacher_ids is not None and trace.teacher_logp is not None
        fields["teacher_ids"] = np.ascontiguousarray(trace.teacher_ids, dtype="<i4")
        fields["teacher_logp"] = np.ascontiguousarray(trace.teacher_logp, dtype="<f4")
    if has_sampled:
        assert trace.sample_temp is not None and trace.sample_top_p is not None and trace.sample_top_k is not None
        fields["sample_temp"] = np.array([trace.sample_temp], dtype="<f4")
        fields["sample_top_p"] = np.array([trace.sample_top_p], dtype="<f4")
        fields["sample_top_k"] = np.array([trace.sample_top_k], dtype="<i4")

    layout = df2trc2_layout(
        n,
        p,
        tk,
        has_pre_norm=has_pre,
        full_hidden=trace.full,
        has_sampled_meta=has_sampled,
    )
    body_parts: list[bytes] = []
    for name, np_dt, shape in layout:
        arr = fields[name]
        require(arr.dtype == np_dt and tuple(arr.shape) == shape, f"bad shape/dtype for {name}")
        body_parts.append(arr.tobytes(order="C"))
    body = b"".join(body_parts)

    flags = (
        (FLAG_SYNTHETIC if trace.synthetic else 0)
        | (FLAG_HAS_PRE_NORM if has_pre else 0)
        | (FLAG_FULL_HIDDEN if trace.full else 0)
        | (FLAG_HAS_SAMPLED_META if has_sampled else 0)
        | (FLAG_TEACHER_ENABLED if tk > 0 else FLAG_FEATURE_ONLY)
    )
    head_prefix = HEADER_V2.pack(
        MAGIC_V2,
        2,
        flags,
        n,
        p,
        tk,
        N_TAPS,
        N_STAGES,
        0,
        bytes.fromhex(target_id),
        bytes.fromhex(tokenizer_id),
        bytes(32),
    )[:-32]
    digest_bytes = hashlib.sha256(head_prefix + body).digest()
    out_path = Path(path)
    with out_path.open("xb") as f:
        f.write(head_prefix + digest_bytes)
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(out_path, 0o600)
    return out_path


@dataclass(frozen=True)
class Trace2Record:
    path: Path
    sha: str
    prompt: int
    length: int
    category: str
    split: str
    trace_id: str

    def load(self, *, allow_synthetic: bool = False) -> Trace2Data:
        require(self.split != "test", "test split is sealed and forbidden")
        require(self.split in {"train", "val"}, f"invalid split {self.split!r}")
        return read_df2trc2_trace(
            self.path,
            expected_sha=self.sha,
            split=self.split,
            category=self.category,
            trace_id=self.trace_id,
            allow_synthetic=allow_synthetic,
        )


def audit_df2trc2_manifest(
    manifest_path: Path | str,
    expected_sha: str,
    *,
    tokenizer_path: Path | str | None = None,
    min_eval_tail: int = 7,
) -> dict[str, Any]:
    """Audit a sealed DF2TRC2 dataset manifest. Test split stays sealed and unloadable."""
    path = Path(manifest_path).resolve()
    require(path.name not in FORBIDDEN and path.suffix == ".json", "invalid manifest path")
    require(is_digest(expected_sha), "invalid expected manifest sha256")
    raw_bytes = path.read_bytes()
    require(sha256_bytes(raw_bytes) == expected_sha, "manifest digest mismatch")
    doc = json.loads(raw_bytes, object_pairs_hook=_no_duplicate_keys)

    approval = doc["approval"]
    require(
        approval["version"] == 2
        and approval["policy"] in ("halomesh-df2trc2-replay-v2", "halomesh-greedy-text-replay-v2"),
        "unknown DF2TRC2 collection policy",
    )
    require(
        approval["target"] == TARGET_ID and approval["tokenizer"] == TOKENIZER_ID,
        "wrong target or tokenizer identity",
    )
    _check_rank_indices(approval.get("rank_indices"))
    require(set(approval["denied"]) == FORBIDDEN, "missing deny coverage")
    denied: dict[int, set[str]] = {}
    for items in approval["denied"].values():
        require(isinstance(items, list) and len(items) > 0, "empty deny coverage")
        for item in items:
            n_chars, d_sha = item["chars"], item["sha256"]
            require(is_digest(d_sha) and type(n_chars) is int and n_chars > 0, "invalid deny entry")
            denied.setdefault(n_chars, set()).add(d_sha)

    if not tokenizer_path:
        raise ValueError("tokenizer path required for prompt audit")
    tok_path = Path(tokenizer_path).resolve()
    require(sha256_file(tok_path) == TOKENIZER_ID, "tokenizer digest mismatch")
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tok_path))

    approved: dict[str, dict[str, Any]] = {}
    seen_canonical: set[str] = set()
    for row in approval["approved"]:
        key, norm_sha = row["prompt"], row["canonical"]
        require(is_digest(key) and is_digest(norm_sha), "bad prompt hash")
        require(row["category"] in CATEGORIES, "unapproved category")
        require(row["split"] == split_for(row["group"]), "wrong group split")
        require(key not in approved and norm_sha not in seen_canonical, "duplicate prompt")
        seen_canonical.add(norm_sha)
        approved[key] = row
    require(bool(approved), "no approvals")

    traces_map = doc["traces"]
    require(set(traces_map) == set(approved), "missing or additional trace")
    # Capture writes <key>.teacher.df2trc2. Older corpora used <key>.df2trc2.
    trace_files: dict[str, Path] = {}
    for file in path.parent.glob("*.df2trc2"):
        key = file.stem
        if file.name.endswith(SUFFIX_TEACHER_ENABLED):
            key = file.name.removesuffix(SUFFIX_TEACHER_ENABLED)
        require(key in approved and key not in trace_files, "unexpected DF2TRC2 trace files")
        trace_files[key] = file
    require(trace_files.keys() == approved.keys(), "missing DF2TRC2 trace files")

    train_records: list[Trace2Record] = []
    val_records: list[Trace2Record] = []
    sealed_test_count = 0
    seen_files: set[str] = set()
    seen_trajectories: set[str] = set()
    visible_seen: dict[str, str] = {}

    for key, checksum in sorted(traces_map.items()):
        require(is_digest(checksum) and checksum not in seen_files, "duplicate trace file")
        seen_files.add(checksum)
        trace_file = trace_files[key]
        require(not trace_file.is_symlink(), "symlinked trace")
        row = approved[key]
        split = row["split"]
        if split == "test":
            require(sha256_file(trace_file) == checksum, "sealed test trace digest mismatch")
            sealed_test_count += 1
            continue

        t = read_df2trc2_trace(
            trace_file,
            expected_sha=checksum,
            split=split,
            category=row["category"],
            trace_id=key,
            allow_synthetic=False,
            expected_tokenizer_id=approval["tokenizer"],
        )
        require(prompt_key(t.tokens[: t.prompt]) == key, "trace prompt key mismatch")
        ids_list = t.tokens[: t.prompt].tolist()
        text = tokenizer.decode(ids_list, skip_special_tokens=False)
        norm = canonical(text)
        require(bool(norm) and sha256_bytes(norm.encode()) == row["canonical"], "canonical prompt mismatch")
        check_prompt_text(text, denied)
        visible = canonical(tokenizer.decode(ids_list, skip_special_tokens=True))
        require(bool(visible), "empty visible prompt")
        check_prompt_text(visible, denied)
        vis_sha = sha256_bytes(visible.encode())
        require(visible_seen.setdefault(vis_sha, key) == key, "duplicate visible prompt")
        full_list = t.tokens.tolist()
        for skip in (False, True):
            check_prompt_text(tokenizer.decode(full_list, skip_special_tokens=skip), denied)

        traj_key = prompt_key(t.tokens)
        require(traj_key not in seen_trajectories, "duplicate trajectory across dataset")
        seen_trajectories.add(traj_key)
        if split == "val":
            require(t.seq_len >= t.prompt + min_eval_tail, "validation trace too short")

        rec = Trace2Record(
            path=trace_file,
            sha=checksum,
            prompt=t.prompt,
            length=t.seq_len,
            category=row["category"],
            split=split,
            trace_id=key,
        )
        if split == "train":
            train_records.append(rec)
        else:
            val_records.append(rec)

    require(bool(train_records) and bool(val_records), "train and val splits must both be non-empty")
    return {
        "train": train_records,
        "val": val_records,
        "sealed_test_count": sealed_test_count,
        "counts": {
            "train": dict(Counter(r.category for r in train_records)),
            "val": dict(Counter(r.category for r in val_records)),
            "sealed_test_count": sealed_test_count,
        },
    }


def verify_disjoint_traces2(train_traces: list[Trace2Data], val_traces: list[Trace2Data]) -> None:
    """Enforce strict train/val isolation and reject any test split trace."""
    require(bool(train_traces), "train_traces must be non-empty")
    require(bool(val_traces), "val_traces must be non-empty")
    train_ids: set[str] = set()
    train_prompts: set[str] = set()
    train_trajs: set[str] = set()

    for t in train_traces:
        require(t.split == "train", f"expected split='train', got {t.split!r}")
        if t.trace_id:
            require(t.trace_id not in train_ids, f"duplicate train trace_id {t.trace_id!r}")
            train_ids.add(t.trace_id)
        train_prompts.add(prompt_key(t.tokens[: t.prompt]))
        train_trajs.add(prompt_key(t.tokens))

    val_ids: set[str] = set()
    for t in val_traces:
        require(t.split == "val", f"expected split='val', got {t.split!r}")
        if t.trace_id:
            require(t.trace_id not in val_ids, f"duplicate val trace_id {t.trace_id!r}")
            require(t.trace_id not in train_ids, f"train/val trace_id leakage: {t.trace_id!r}")
            val_ids.add(t.trace_id)
        p_key = prompt_key(t.tokens[: t.prompt])
        traj_key = prompt_key(t.tokens)
        require(p_key not in train_prompts, "train/val prompt leakage detected")
        require(traj_key not in train_trajs, "train/val trajectory leakage detected")


def build_anchors(
    prompt: int,
    length: int,
    k_slots: int,
    stride: int,
    *,
    partial_tail_policy: str = "skip_and_report",
    offset: int = 0,
) -> tuple[list[int], int]:
    require(k_slots >= 1, "k_slots must be >= 1")
    require(1 <= stride <= k_slots, f"stride must be in [1, {k_slots}]")
    require(0 <= offset < stride, f"offset must be in [0, {stride})")
    require(partial_tail_policy in VALID_TAIL_POLICIES, f"bad partial_tail_policy {partial_tail_policy!r}")

    if length >= prompt + k_slots + 1:
        last = length - k_slots - 1
        start = min(prompt + offset, last)
        grid = list(range(start, length - k_slots, stride))
        if grid[-1] != last:
            grid.append(last)
        return grid, 0

    if partial_tail_policy == "error":
        raise ValueError(
            f"trace too short for K={k_slots}: prompt={prompt}, length={length} (need >= {prompt + k_slots + 1})"
        )
    if partial_tail_policy == "skip_and_report":
        return [], 1
    if length >= prompt + 2:
        # As with full blocks, clamp only when the requested phase has no viable anchor.
        start = min(prompt + offset, length - 2)
        return list(range(start, length - 1, stride)), 0
    return [], 1


def make_synthetic_df2trc2_trace(
    *,
    seed: int = DEFAULT_SEED,
    prompt: int = 12,
    generated: int = 24,
    teacher_k: int = 64,
    with_pre_norm: bool = False,
    full: bool = False,
    split: str = "train",
    category: str = "chat",
    trace_id: str = "synth-df2trc2",
    sample_temp: float | None = None,
) -> Trace2Data:
    """Create a real-dimension synthetic DF2TRC2 trace for binary codec / schema tests."""
    rng = np.random.default_rng(seed)
    n = prompt + generated
    c = n - prompt + 1
    h = n if full else c
    w_len = n - max(prompt - K_WINDOW, 0)

    tokens = rng.integers(3, TARGET_VOCAB_SIZE - 1024, size=(n,), dtype=np.int64)
    taps_bf16 = fp32_to_bf16_u16(rng.normal(0.0, 0.25, size=(N_TAPS, h, TARGET_HIDDEN_SIZE)).astype(np.float32))
    pre_norm_bf16 = (
        fp32_to_bf16_u16(rng.normal(0.0, 0.4, size=(h, TARGET_HIDDEN_SIZE)).astype(np.float32))
        if with_pre_norm
        else None
    )
    global_kv_bf16 = fp32_to_bf16_u16(rng.normal(0.0, 0.3, size=(n, KV_SHARED_DIM)).astype(np.float32))
    windows_bf16 = fp32_to_bf16_u16(rng.normal(0.0, 0.3, size=(N_STAGES, w_len, KV_SHARED_DIM)).astype(np.float32))

    picks = np.full((N_STAGES, c, K_INDEX_TOPK), -1, dtype=np.int32)
    for idx_c in range(c):
        t_lim = prompt + idx_c
        cnt = min(t_lim, K_INDEX_TOPK)
        for st in range(N_STAGES):
            if t_lim <= K_INDEX_TOPK:
                picks[st, idx_c, :cnt] = np.arange(cnt, dtype=np.int32)
            else:
                picks[st, idx_c, :cnt] = rng.choice(t_lim, size=cnt, replace=False).astype(np.int32)

    teacher_ids = None
    teacher_logp = None
    if teacher_k > 0:
        teacher_ids = np.zeros((n, teacher_k), dtype=np.int64)
        teacher_logp = np.zeros((n, teacher_k + 1), dtype=np.float32)
        raw_logits = np.concatenate(
            [np.linspace(4.0, -1.0, teacher_k, dtype=np.float64), np.array([-2.5], dtype=np.float64)]
        )
        lse = np.logaddexp.reduce(raw_logits)
        row_logp = (raw_logits - lse).astype(np.float32)
        for pos in range(n):
            top1 = int(tokens[pos + 1]) if pos + 1 < n else int(rng.integers(3, 1000))
            cand = rng.integers(3, TARGET_VOCAB_SIZE - 1024, size=(teacher_k * 2,), dtype=np.int64).tolist()
            uniq = [top1]
            seen = {top1}
            for cid in cand:
                if cid not in seen:
                    seen.add(cid)
                    uniq.append(cid)
                    if len(uniq) == teacher_k:
                        break
            teacher_ids[pos] = np.array(uniq, dtype=np.int64)
            teacher_logp[pos] = row_logp

    trace = Trace2Data(
        prompt=prompt,
        tokens=tokens,
        taps_bf16=taps_bf16,
        global_kv_bf16=global_kv_bf16,
        windows_bf16=windows_bf16,
        picks=picks,
        pre_norm_bf16=pre_norm_bf16,
        teacher_ids=teacher_ids,
        teacher_logp=teacher_logp,
        sample_temp=sample_temp,
        sample_top_p=1.0 if sample_temp is not None else None,
        sample_top_k=0 if sample_temp is not None else None,
        full=full,
        synthetic=True,
        vocab_size=TARGET_VOCAB_SIZE,
        hidden_size=TARGET_HIDDEN_SIZE,
        kv_shared_dim=KV_SHARED_DIM,
        k_window=K_WINDOW,
        k_index_topk=K_INDEX_TOPK,
        category=category,
        split=split,
        trace_id=trace_id,
    )
    trace.validate(allow_tiny_dims=False)
    return trace
