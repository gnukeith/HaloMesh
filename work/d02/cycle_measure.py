"""Measure a BF16 tensor the way review/cycle/bf16_codec_compare.py does.

The cycle script's measure() is a pure-Python loop that is too slow for a whole
tensor, so this is a numpy transcription. tests/test_measure.py checks it
against the original function on synthetic data; the Huffman tree builder is
imported from the cycle script rather than copied, because its tie-breaks
decide the code lengths.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

_CYCLE = Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle/bf16_codec_compare.py")


def _cycle():
    """Import the cycle script without running main() or any downloader."""
    if "bf16_codec_compare" in sys.modules:
        return sys.modules["bf16_codec_compare"]
    spec = importlib.util.spec_from_file_location("bf16_codec_compare", _CYCLE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["bf16_codec_compare"] = module
    spec.loader.exec_module(module)
    return module


def huffman(hist):
    return _cycle().huffman(hist)


def align(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def measure(data, k, repeats=1):
    """Return the cycle script's Stats fields for one complete tensor."""
    if not data or not 0 < k <= 65535 or k % 128 or len(data) % (2 * k):
        raise ValueError("expected complete 128-aligned BF16 rows")
    words = np.frombuffer(data, dtype="<u2")
    exp = ((words >> 7) & 0xFF).astype(np.uint8)
    hist = np.bincount(exp, minlength=256).astype(np.int64)
    zero = int((words == 0).sum())
    window = np.convolve(hist, np.ones(7, dtype=np.int64), mode="valid")[:250]
    base = int(np.argmax(window))
    outside = np.ones(256, dtype=bool)
    outside[base:base + 7] = False
    eff = hist.copy()
    eff[0] -= zero
    order = np.argsort(-eff, kind="stable")[:15]
    top = np.zeros(256, dtype=bool)
    top[order] = True
    csr = int(eff[~top].sum())
    other = ~top

    rows = words.size // k
    peak = strips = df = raw = l2 = 0
    used = 0
    lens = None
    if k <= 8192:
        lens, used = huffman([int(c) * repeats for c in hist])
        lens = np.frombuffer(lens, dtype=np.uint8)
    for r in range(rows):
        lo = r * k
        row = exp[lo:lo + k]
        esc = outside[row]
        strips += int(esc.reshape(-1, 8).any(axis=1).sum())
        patch = other[row]
        if zero and not top[0] and (row == 0).any():
            patch = patch & (words[lo:lo + k] != 0)
        pad = -patch.size % 256
        if pad:
            patch = np.concatenate([patch, np.zeros(pad, dtype=bool)])
        peak = max(peak, int(patch.reshape(-1, 256).sum(axis=1).max()))
        if lens is not None:
            lengths = lens[row].astype(np.int64)
            coded = 64 + k + 4 * ((int(lengths.sum()) + 31) // 32)
            df += 4 + min(coded, 2 * k)
            if coded >= 2 * k:
                raw += 1
            else:
                l2 += int((lengths > 8).sum())
    hm = int(exp.size - hist[base:base + 7].sum())
    return {"rows": rows, "zero": zero, "hm": hm, "csr": csr, "strips": strips,
            "peak_tile": peak, "df_rows_bytes": df, "raw_rows": raw, "l2": l2,
            "lut_used": used, "base": base, "top": top}


def sizes(n, k, s):
    """Replicate the cycle script's sizes() for a fully measured tensor.

    The device LUT is not included here, matching the cycle script's sizes();
    its compare() adds 2 * lut_used separately for coded tensors.
    """
    times = n // s["rows"]
    hm = 41 + n * k * 3 // 2 + s["hm"] * times
    csr_start = align(128 + 4 * (n + 1), 16)
    bf = align(csr_start + 4 * s["csr"] * times, 128) + n * align(k, 256) * 3 // 2
    df = min(64 + n * k * 2, 324 + s["df_rows_bytes"] * times) if k <= 8192 else None
    return hm, (bf if bf < 2 ** 32 else None), df


def df11_bytes(n, k, s):
    """DF11 resident bytes including the derived device LUT, as compare() does."""
    df = sizes(n, k, s)[2]
    if df is not None and df < n * k * 2:
        df += 2 * s["lut_used"]
    return df
