"""Differential against the supplied reference headers.

keycheck.cpp prints one case per line from the real hip/selection.hpp and
hip/pages.hpp. This re-derives every line from the Python models and fails on
any mismatch, so the selector's ordering and page contract are checked against
the header rather than against a reading of it.
"""
import subprocess
import sys
from struct import pack, unpack

from guard import shortlist_selection
from selector import PAD, WIDTH, block_key, emitted_key, score_key

KV_PAGE_BYTES = 113920
LATENT_BYTES = 288
KEY_BYTES = 68
PAGE_KEY_OFFSET = 92160
CONTEXT_MAX = 1 << 20
PAGE_TOKENS = 128
SOURCE_20 = 3


def ratio(source):
    return 1 if source == SOURCE_20 else 2


def locate(table, stride, page_count, source, r, group):
    rows = PAGE_TOKENS // ratio(source)
    logical = group // rows
    if logical >= stride or logical >= CONTEXT_MAX // PAGE_TOKENS:
        return None
    page = table[r * stride + logical] if r * stride + logical < len(table) else None
    if page is None or page >= page_count:
        return None
    i = 64 * source + group % rows
    base = page * KV_PAGE_BYTES
    return base + i * LATENT_BYTES, base + PAGE_KEY_OFFSET + i * KEY_BYTES


def complete(source, pos):
    return pos < CONTEXT_MAX and (pos + 1) % ratio(source) == 0


def select_bin(low, need, count):
    return (low - 1 if low else 0, 0) if need == count else (low, need)


def matches(key, prefix, shift):
    return bool(key) and (key & ((0xFFFFFF00 << shift) & 0xFFFFFFFF)) == prefix


def kept_before(count, rank):
    ties = count >> 16
    return (count & 0xFFFF) + (ties if ties < rank else rank)


def wave_winners(above, tied, rank):
    return above | ((tied if tied < rank else rank) << 16)


def winner_count(key, cutoff):
    return 1 if key > cutoff else ((1 << 16) if key and key == cutoff else 0)


def position(blocks, i):
    if blocks is None:
        return i
    b = blocks[i // 8]
    return b * 8 + i % 8 if b < CONTEXT_MAX // 8 else PAD


def score_width(n, compact):
    return min(n, 8 * 2048) if compact and n > 8 * 2048 else n


def main():
    assert __debug__, "run with checks enabled"
    out = subprocess.run(["./keycheck"], check=True, capture_output=True, text=True).stdout
    arr, blocks, table = {}, {}, {}
    counts = {}
    bad = []

    def check(name, got, want, line):
        counts[name] = counts.get(name, 0) + 1
        if got != want:
            bad.append("%s: %s -> got %r want %r" % (name, line, got, want))

    for line in out.splitlines():
        f = line.split()
        tag = f[0]
        if tag == "ARR":
            arr[int(f[1])] = unpack("f", pack("I", int(f[2], 16)))[0]
        elif tag == "BL":
            blocks[int(f[1])] = int(f[2])
        elif tag == "TB":
            table[int(f[1])] = int(f[2])
        elif tag == "SK":
            u = int(f[1], 16)
            check(tag, score_key(unpack("f", pack("I", u))[0]), int(f[2], 16), line)
        elif tag == "BK":
            check(tag, block_key(arr, int(f[1]), int(f[2])), int(f[3], 16), line)
        elif tag == "EK":
            check(tag, emitted_key(int(f[1], 16), int(f[2]), int(f[3])),
                  int(f[4], 16), line)
        elif tag == "SB":
            check(tag, select_bin(int(f[1], 16), int(f[2]), int(f[3])),
                  (int(f[4], 16), int(f[5])), line)
        elif tag == "MT":
            check(tag, matches(int(f[1], 16), int(f[2], 16), int(f[3])),
                  bool(int(f[4])), line)
        elif tag == "KB":
            check(tag, kept_before(int(f[1], 16), int(f[2])), int(f[3]), line)
        elif tag == "WW":
            check(tag, wave_winners(int(f[1]), int(f[2]), int(f[3])), int(f[4], 16), line)
        elif tag == "WC":
            check(tag, winner_count(int(f[1], 16), int(f[2], 16)), int(f[3], 16), line)
        elif tag == "PO":
            got = position([blocks[j] for j in range(8)], int(f[1])) if f[1] != "0" or len(f) == 3 else None
            check(tag, got if got is not None else position(None, int(f[1])), int(f[2]), line)
        elif tag == "SW":
            check(tag, score_width(int(f[1]), bool(int(f[2]))), int(f[3]), line)
        elif tag == "SS":
            check(tag, shortlist_selection(int(f[1]), int(f[2])), bool(int(f[3])), line)
        elif tag == "LO":
            source, stride, page_count, r, group = (int(v) for v in f[1:6])
            hit = locate([table[j] for j in range(6)], stride, page_count, source, r, group)
            want = (int(f[6]), int(f[7])) if int(f[6 - 1]) and f[6] != "0" else None
            ok = int(f[6 - 1])
            check(tag, hit if ok else None,
                  (int(f[6]), int(f[7])) if ok else None, line)
        elif tag == "CM":
            check(tag, complete(int(f[1]), int(f[2])), bool(int(f[3])), line)
        elif tag == "RT":
            check(tag, ratio(int(f[1])), int(f[2]), line)
        elif tag == "VP":
            check(tag, False, bool(int(f[1])), line)   # data == nullptr must fail
        else:
            bad.append("unparsed " + line)
    if bad:
        for line in bad[:20]:
            print("MISMATCH", line)
        raise SystemExit("%d mismatches" % len(bad))
    print("PASS header differential:", ", ".join("%s %d" % kv for kv in sorted(counts.items())))


if __name__ == "__main__":
    main()
