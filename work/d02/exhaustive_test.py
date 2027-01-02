"""Exhaustive and hostile checks for the BX16 container.

Nothing here reads a sample, a weight file or the network. Every tensor is
synthesised from numpy so the whole 65536-word BF16 space can be covered.
"""
import sys

import numpy as np

import bx

FAILURES = []


def check(label, words, n_rows, n_cols, expect_kind=None, note=""):
    raw = n_rows * n_cols * 2
    blob = bx.encode(words, n_rows, n_cols)
    back = bx.decode(blob)
    f = bx.parse(blob)
    ok = np.array_equal(np.asarray(words, dtype=np.uint16), back)
    bounded = len(blob) <= raw + 192
    if not ok:
        FAILURES.append(f"{label}: round trip mismatch")
    if not bounded:
        FAILURES.append(f"{label}: container {len(blob)} exceeds raw {raw} + 192")
    if expect_kind is not None and f["kind"] != expect_kind:
        FAILURES.append(f"{label}: kind {f['kind']} != {expect_kind}")
    print(f"|{label}|{n_rows}x{n_cols}|{f['kind']}|{f['bits']}|{f['block']}|"
          f"{f['escapes']}|{raw}|{len(blob)}|{16 * len(blob) / raw:.4f}|"
          f"{'ok' if ok else 'FAIL'}|{note}|")
    return f


def tiles(n_tiles, tile_words, rng, fill=None):
    """n_tiles rows of tile_words each, filled from rng unless fill is given."""
    out = np.empty((n_tiles, tile_words), dtype=np.uint16)
    if fill is None:
        out[:] = rng.integers(0, 65536, size=out.shape, dtype=np.uint16)
    else:
        out[:] = fill
    return out


def main():
    rng = np.random.default_rng(20261230)
    space = np.arange(65536, dtype=np.uint16)

    print("|case|shape|kind|bits|block|escapes|raw B|container B|bpw|"
          "round trip|note|")
    print("|---|---|---|---|---|---|---|---|---|---|---|")

    # 1. every word once, in order, K=512
    check("all words in order", space, 128, 512)

    # 2. every word once, shuffled
    check("all words shuffled", rng.permutation(space), 128, 512)

    # 3. every word once, narrow rows so 128-word blocks dominate
    check("all words, K=128", space, 512, 128)

    # 4. every word rotated through all 8 digit-group positions
    for shift in range(1, 8):
        check(f"all words rotated {shift}", np.roll(space, shift), 128, 512)

    # 5. every word repeated across a whole 128-weight block: forces the
    #    narrowest possible palette per block and exercises block boundaries
    check("each word x128 in one block", np.repeat(space, 128), 65536, 128)

    # 6. every word alone in an otherwise narrow block, so each one has to
    #    become an escape in a different position
    core = np.uint16(120 << 7)
    lonely = np.full((65536, 128), core, dtype=np.uint16)
    lonely[:, 0] = space
    check("each word alone in a clean block", lonely.reshape(-1), 65536, 128)

    # 7. every word as the only escape at the last position of a block
    tail = np.full((65536, 128), core, dtype=np.uint16)
    tail[:, 127] = space
    check("each word at block end", tail.reshape(-1), 65536, 128)

    # 8. hostile tiles
    hostile = {
        "all +0": np.zeros(128 * 512, dtype=np.uint16),
        "all -0": np.full(128 * 512, 0x8000, dtype=np.uint16),
        "alternating +-0": np.tile(np.array([0x0000, 0x8000], dtype=np.uint16),
                                   128 * 256),
        "all +inf": np.full(128 * 512, 0x7F80, dtype=np.uint16),
        "all -inf": np.full(128 * 512, 0xFF80, dtype=np.uint16),
        "all quiet NaN": np.full(128 * 512, 0x7FC0, dtype=np.uint16),
        "all signalling NaN": np.full(128 * 512, 0x7F81, dtype=np.uint16),
        "NaN payload sweep": ((np.arange(65536, dtype=np.int64) + 0x7F81)
                              & 0xFFFF).astype(np.uint16),
        "all subnormal": np.full(128 * 512, 0x0001, dtype=np.uint16),
        "subnormal sweep": (np.arange(65536, dtype=np.uint16) & 0x807F),
        "one exponent, all mantissas": (np.uint16(120) << 7)
        | np.arange(65536, dtype=np.uint16) % 128,
        "every exponent once": (np.arange(65536, dtype=np.uint16) >> 8) << 7,
        "exponent ramp": np.repeat(np.arange(256, dtype=np.uint16), 256) << 7,
        "max escape density": np.concatenate([
            np.full(16384, 120 << 7, dtype=np.uint16),
            (np.arange(49152, dtype=np.uint16) % 256).astype(np.uint16) << 7,
        ]) | (np.arange(65536, dtype=np.uint16) & 0x807F),
        "uniform random": rng.integers(0, 65536, size=128 * 512, dtype=np.uint16),
        "single bit set": (np.int64(1) << (np.arange(65536) % 16)).astype(np.uint16),
        "walking ones in sm": ((np.int64(120) << 7)
                               | (np.int64(1) << (np.arange(65536) % 8))).astype(np.uint16),
    }
    for label, words in hostile.items():
        if words.size % 512:
            words = np.resize(words, 128 * 512)
        check(label, words, 128, 512)

    # 9. shape edge cases: block sizes and the raw fallback
    check("K=32 minimum block", rng.integers(0, 65536, size=4 * 32,
                                             dtype=np.uint16), 4, 32)
    check("K=48 non power of two", rng.integers(0, 65536, size=4 * 48,
                                                dtype=np.uint16), 4, 48)
    check("K=96 no 512 block", rng.integers(0, 65536, size=4 * 96,
                                            dtype=np.uint16), 4, 96)
    check("K=100 raw fallback", rng.integers(0, 65536, size=4 * 100,
                                             dtype=np.uint16), 4, 100,
          expect_kind=bx.KIND_RAW)
    check("single row", rng.integers(0, 65536, size=5632, dtype=np.uint16),
          1, 5632)
    check("wide row K=22528", rng.integers(0, 65536, size=22528,
                                           dtype=np.uint16), 1, 22528)
    check("wide row K=22528 narrow data",
          (np.uint16(120) << 7) | (rng.integers(0, 128, size=22528,
                                                dtype=np.uint16)), 1, 22528)

    # 10. exactness categories, asserted explicitly rather than by coverage
    check("+0 vs -0 distinct",
          np.resize(np.array([0x0000, 0x8000], dtype=np.uint16), 512), 1, 512)
    cats = {
        "signed zeros": [0x0000, 0x8000],
        "infinities": [0x7F80, 0xFF80],
        "quiet NaN": [0x7FC0, 0xFFC0],
        "signalling NaN": [0x7F81, 0xFF81],
        "NaN payloads": list(range(0x7F81, 0x8000)) + list(range(0xFF81, 0x10000)),
        "subnormals": list(range(0x0001, 0x0080)) + list(range(0x8001, 0x8080)),
    }
    for label, values in cats.items():
        words = np.array(values, dtype=np.uint16)
        words = np.resize(words, 512)
        blob = bx.encode(words, 1, 512)
        if not np.array_equal(bx.decode(blob), words):
            FAILURES.append(f"category {label}: round trip mismatch")
        print(f"|category {label}|1x512|{bx.parse(blob)['kind']}|"
              f"{bx.parse(blob)['bits']}|{bx.parse(blob)['block']}|"
              f"{bx.parse(blob)['escapes']}|1024|{len(blob)}|"
              f"{16 * len(blob) / 1024:.4f}|ok|{len(values)} patterns|")

    # 11. corruption must be rejected, not silently mis-decoded
    words = rng.integers(0, 65536, size=8 * 512, dtype=np.uint16)
    blob = bytearray(bx.encode(words, 8, 512))
    rejected = 0
    for pos in range(bx.HEADER, len(blob), max(1, (len(blob) - bx.HEADER) // 64)):
        trial = bytearray(blob)
        trial[pos] ^= 0x01
        try:
            bx.decode(bytes(trial))
        except ValueError:
            rejected += 1
        else:
            FAILURES.append(f"flip at {pos} decoded silently")
    print(f"|corruption sweep|8x512|-|-|-|-|{16 * 8 * 512}|{len(blob)}|-|"
          f"{rejected} of 64 flips rejected|")

    print()
    if FAILURES:
        print("FAILURES")
        for line in FAILURES:
            print("  " + line)
        return 1
    print("all exhaustive and hostile checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
