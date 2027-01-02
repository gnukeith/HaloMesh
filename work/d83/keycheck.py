"""Bounded streaming differential against the compiled real headers.

keycheck.cpp prints cases from hip/selection.hpp and hip/pages.hpp. This
re-derives every line from selector.py/guard.py models and fails on any
mismatch. Output is consumed line-by-line with hard line/byte caps; the
generator itself is bounded (no unsigned-wrap printing loop).
"""
import subprocess
from collections import Counter
from struct import pack, unpack

from guard import shortlist_selection
from selector import PAD, block_key, emitted_key, score_key

KV_PAGE_BYTES = 113920
LATENT_BYTES = 288
KEY_BYTES = 68
PAGE_KEY_OFFSET = 92160
CONTEXT_MAX = 1 << 20
PAGE_TOKENS = 128
SOURCE_20 = 3
MAX_LINES = 50000
MAX_BYTES = 8 << 20


def ratio(source):
    return 1 if source == SOURCE_20 else 2


def locate(table, stride, page_count, source, r, group):
    rows = PAGE_TOKENS // ratio(source)
    logical = group // rows
    if logical >= stride or logical >= CONTEXT_MAX // PAGE_TOKENS:
        return None
    idx = r * stride + logical
    if idx < 0 or idx >= len(table):
        return None
    page = table[idx]
    if page >= page_count:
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


def valid_pages(data_ok, data_mod2, table_ok, table_mod4, page_count, stride, source):
    return (bool(data_ok) and data_mod2 == 0 and bool(table_ok) and table_mod4 == 0 and
            page_count > 0 and stride > 0 and source <= SOURCE_20)


def main():
    assert __debug__, "run with checks enabled"
    proc = subprocess.Popen(["./keycheck"], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, bufsize=1)
    arr, table = {}, {}
    blocks0 = [0, 3, 17, 129, 1024, 65535, 131071, PAD]
    blocks1 = [131071, 131072, 131073, PAD, 0, 1, 2, 3]
    counts = Counter()
    bad = []
    lines = 0
    total = 0
    saw_end = False

    def check(name, got, want, line):
        counts[name] += 1
        if got != want:
            if len(bad) < 20:
                bad.append("%s: %s -> got %r want %r" % (name, line.strip(), got, want))

    for line in proc.stdout:
        lines += 1
        total += len(line)
        if lines > MAX_LINES or total > MAX_BYTES:
            proc.kill()
            raise SystemExit("keycheck output exceeded cap (%d lines, %d bytes)"
                             % (lines, total))
        f = line.split()
        if not f:
            continue
        tag = f[0]
        if tag == "ARR":
            arr[int(f[1])] = unpack("f", pack("I", int(f[2], 16)))[0]
        elif tag == "SK":
            check(tag, score_key(unpack("f", pack("I", int(f[1], 16)))[0]),
                  int(f[2], 16), line)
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
            check(tag, wave_winners(int(f[1]), int(f[2]), int(f[3])),
                  int(f[4], 16), line)
        elif tag == "WC":
            check(tag, winner_count(int(f[1], 16), int(f[2], 16)),
                  int(f[3], 16), line)
        elif tag in ("PB0", "PB1"):
            got = position(blocks0 if tag == "PB0" else blocks1, int(f[1]))
            check(tag, got, int(f[2]), line)
        elif tag == "PN":
            check(tag, position(None, int(f[1])), int(f[2]), line)
        elif tag == "SW":
            check(tag, score_width(int(f[1]), bool(int(f[2]))), int(f[3]), line)
        elif tag == "SS":
            check(tag, shortlist_selection(int(f[1]), int(f[2])),
                  bool(int(f[3])), line)
        elif tag == "TB":
            table[int(f[1])] = int(f[2])
        elif tag == "LO":
            source, stride, page_count, r, group, ok, lat, key = (
                int(v) for v in f[1:9])
            got = locate([table[j] for j in range(64)], stride, page_count,
                         source, r, group)
            want = (lat, key) if ok else None
            check(tag, got, want, line)
        elif tag == "CM":
            check(tag, complete(int(f[1]), int(f[2])), bool(int(f[3])), line)
        elif tag == "RT":
            check(tag, ratio(int(f[1])), int(f[2]), line)
        elif tag == "VP":
            vals = [int(v) for v in f[1:9]]
            check(tag, valid_pages(*vals[:7]), bool(vals[7]), line)
        elif tag == "END":
            saw_end = True
        else:
            bad.append("unparsed " + line.strip())
    stderr = proc.stderr.read(4096)
    rc = proc.wait()
    if rc != 0:
        raise SystemExit("keycheck exited %d: %s" % (rc, stderr))
    if not saw_end:
        raise SystemExit("keycheck missing END sentinel")
    if bad:
        for item in bad:
            print("MISMATCH", item)
        raise SystemExit("%d mismatches" % len(bad))
    print("PASS header differential: %d lines, %d bytes, %s"
          % (lines, total, ", ".join("%s %d" % kv for kv in sorted(counts.items()))))


if __name__ == "__main__":
    main()
