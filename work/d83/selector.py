"""Exact compact peak-replay selector for dense index rows. CPU only, stdlib only.

Models the ordering rules of reference-v8 hip/selection.hpp and the three
ranking paths (full dense, shipped pinned 2048->513->512 shortlist, and the
proposed unpinned 512-block peak replay), plus the v2 16-row kernel's 64-key
tile page locate/load and sticky first-error semantics.
"""
from math import isfinite
from random import Random
from struct import pack, unpack

K = 512                 # HM_TOP_TOKENS
TOP_BLOCKS = 2048       # HM_TOP_BLOCKS
PAD = 0xFFFFFFFF        # invalid key / padding word
WIDTH = 8               # keys per block
NONFINITE = 3           # HM_NONFINITE
BAD_PAGE = 1            # HM_INVALID_ARGUMENT
CONTEXT_MAX = 1 << 20   # HM_CONTEXT_MAX
PAGE_TOKENS = 128       # HM_PAGE_TOKENS
TILE = 64               # v2 key tile


def ceildiv(n, d):
    return (n + d - 1) // d


def score_key(x):
    """selection.hpp:44. Zero excludes a position, PAD marks an invalid score."""
    u = unpack("I", pack("f", x))[0]
    mag = u & 0x7FFFFFFF
    if u == 0xFF800000:
        return 0
    if mag >= 0x7F800000:
        return PAD
    if not mag:
        return 0x80000000
    return (~u & 0xFFFFFFFF) if u >> 31 else u ^ 0x80000000


class Pages:
    """Checked page mapping for one row, mirroring hm::locate (pages.hpp:84)."""

    def __init__(self, table, page_count, source, ratio, pool, stride=None):
        self.table = table
        self.page_count = page_count
        self.source = source
        self.rows = PAGE_TOKENS // ratio
        self.pool = pool
        self.stride = len(table) if stride is None else stride
        assert 0 <= self.stride <= len(table), (self.stride, len(table))

    def locate(self, group, row=0):
        logical = group // self.rows
        if logical >= self.stride or logical >= CONTEXT_MAX // PAGE_TOKENS:
            return None
        idx = row * self.stride + logical
        if idx < 0 or idx >= len(self.table):
            return None
        page = self.table[idx]
        if page < 0 or page >= self.page_count:
            return None
        return page, 64 * self.source + group % self.rows


class Row:
    """One dense query row: paged scores, raw length, sticky first error."""

    def __init__(self, pages, n, length, bad_groups=()):
        self.pages = pages
        self.n = n
        self.length = length
        self.eff = max(0, min(length, n))
        self.bad_groups = frozenset(bad_groups)
        self.err = 0
        self.key_reads = 0
        self.logit_reads = 0

    def reject(self, code=NONFINITE):
        if not self.err:            # atomicCAS(err, 0, code): first code wins
            self.err = code

    def mask(self, pos):
        return pos < self.eff


def fresh(row, length, bad_groups=()):
    return Row(row.pages, row.n, length, bad_groups)


def block_key(values, i, eff, width=WIDTH):
    """selection.hpp:80. The newest reachable block is pinned to PAD."""
    if eff and i == (eff - 1) // width:
        return PAD
    high = 0
    for j in range(width * i, min(width * (i + 1), eff)):
        key = score_key(values[j])
        if high < key:
            high = key
    return high


def emitted_key(high, block, eff, width=WIDTH):
    """selection.hpp:77."""
    return PAD if eff and block == (eff - 1) // width else high


def dense_pass(row, emit_peaks, pinned, width=WIDTH):
    """Score every tile with a reachable key and emit per-block peak keys.

    Mirrors index_tile16_v2: locate once per 64-key tile at its start; load all
    keys in the tile when located; reject nonfinite/head-group/bad-page only on
    reachable positions (pos < eff); mask positions >= eff to -inf without
    rejecting them. emit_peaks False also returns the dense logits (shipped path).
    """
    n, eff = row.n, row.eff
    blocks = ceildiv(n, width)
    highs = [0] * blocks
    logits = [] if not emit_peaks else None
    if row.length > n:
        row.reject(BAD_PAGE)
    loaded_end = min(n, TILE * ceildiv(eff, TILE)) if eff else 0
    for start in range(0, min(loaded_end, n), TILE):
        if start >= eff:
            break
        cnt = min(TILE, n - start)
        hit = row.pages.locate(start)
        if hit is None:
            row.reject(BAD_PAGE)
            vals = [float("-inf")] * cnt
        else:
            page, slot0 = hit
            vals = []
            for k in range(cnt):
                pos = start + k
                row.key_reads += 1
                val = row.pages.pool[page].get(slot0 + k, float("-inf"))
                if pos < eff:
                    if pos in row.bad_groups or not isfinite(val):
                        row.reject(NONFINITE)
                else:
                    val = float("-inf")
                vals.append(val)
        if logits is not None:
            logits.extend(vals)
        for k, val in enumerate(vals):
            key = score_key(val)
            b = (start + k) // width
            if highs[b] < key:
                highs[b] = key
    if logits is not None and len(logits) < n:
        logits.extend([float("-inf")] * (n - len(logits)))
    if pinned:
        peaks = [emitted_key(h, b, eff, width) for b, h in enumerate(highs)]
    else:
        peaks = highs
    return peaks, logits


def rank(keys, limit):
    """Top `limit` by descending key, earlier index first. Zero is padding."""
    live = [i for i, k in enumerate(keys) if k]
    if len(live) > limit:
        live = sorted(live, key=lambda i: (-keys[i], i))[:limit]
    return sorted(live)


def pick(entries, limit):
    """entries are (key, absolute_position); ties go to earlier position."""
    live = [(k, p) for k, p in entries if k]
    if len(live) > limit:
        live = sorted(live, key=lambda t: (-t[0], t[1]))[:limit]
    return sorted(p for _, p in live)


def padded(positions, limit=K):
    out = list(positions)
    out.extend([-1] * (limit - len(out)))
    return out


def full_from_logits(row, logits, k=K):
    """Fallback dense scan reading the stored logits (index.hip:1000-1040)."""
    entries = []
    for pos in range(row.eff):
        row.logit_reads += 1
        key = score_key(logits[pos])
        if key == PAD:
            row.reject(NONFINITE)
            key = 0
        entries.append((key, pos))
    return padded(pick(entries, k), k)


def select_full(row, k=K):
    """Ground truth: dense peak pass, then rank every reachable position."""
    _, logits = dense_pass(row, emit_peaks=False, pinned=False)
    return full_from_logits(row, logits, k)


def select_shortlist(row, k=K, blocks=TOP_BLOCKS, extra=1, pin=True, width=WIDTH, sound=True):
    """The shipped path: pinned peaks -> blocks -> blocks+extra -> k tokens."""
    assert not sound or (blocks >= k + 1 and extra >= 1)
    peaks, logits = dense_pass(row, emit_peaks=False, pinned=pin, width=width)
    pin = (row.eff - 1) // width if row.eff else PAD
    chosen = rank(peaks, blocks)
    if any(peaks[i] == PAD and i != pin for i in chosen):
        row.reject(NONFINITE)
        return full_from_logits(row, logits, k)
    short = rank([peaks[i] for i in chosen], k + extra)
    short_blocks = [chosen[i] for i in short]
    if not (row.eff and short_blocks):
        return padded([], k)
    if short_blocks[-1] != pin:
        row.reject(NONFINITE)
        return full_from_logits(row, logits, k)
    full_blocks = len(short_blocks) - 1
    span = row.eff - pin * width
    entries, bad = [], False
    for idx in range(full_blocks * width + span):
        slot = idx // width if idx < full_blocks * width else full_blocks
        pos = short_blocks[slot] * width + idx - slot * width
        row.logit_reads += 1
        key = score_key(logits[pos])
        if key == PAD:
            row.reject(NONFINITE)
            bad = True
            key = 0
        entries.append((key, pos))
    if bad:
        return full_from_logits(row, logits, k)
    return padded(pick(entries, k), k)


def select_replay(row, k=K, width=WIDTH):
    """Unpinned peak replay: rank k blocks, gather their 8-key blocks, rank k tokens.

    Peak pass rejects every reachable error. Replay locates each selected block
    once (8-key block never crosses a page row), loads its full block width up
    to n, masks positions >= eff without rejecting them, and repeats sticky
    checks only on reachable positions.
    """
    peaks, _ = dense_pass(row, emit_peaks=True, pinned=False, width=width)
    chosen = rank(peaks, k)
    entries = []
    for b in chosen:
        start = width * b
        if start >= row.n:
            continue
        cnt = min(width, row.n - start)
        hit = row.pages.locate(start)
        if hit is None:
            row.reject(BAD_PAGE)
            vals = [float("-inf")] * cnt
        else:
            page, slot0 = hit
            vals = []
            for j in range(cnt):
                pos = start + j
                row.key_reads += 1
                val = row.pages.pool[page].get(slot0 + j, float("-inf"))
                if pos < row.eff:
                    if pos in row.bad_groups or not isfinite(val):
                        row.reject(NONFINITE)
                else:
                    val = float("-inf")
                vals.append(val)
        for j, val in enumerate(vals):
            pos = start + j
            key = score_key(val)
            if key == PAD:
                row.reject(NONFINITE)
                key = 0
            entries.append((key, pos))
    return padded(pick(entries, k), k), chosen


def valid_row(positions, eff, limit=K):
    """Strictly ascending, in range, then -1 padding, exactly limit entries."""
    if len(positions) != limit:
        return False
    seen = -1
    for i, p in enumerate(positions):
        if p == -1:
            return all(q == -1 for q in positions[i:])
        if p <= seen or p < 0 or p >= eff:
            return False
        seen = p
    return True


# ---------------------------------------------------------------- tests


def build(values, length=None, ratio=2, source=0, table=None, page_count=None,
          bad_groups=()):
    """Pack values into pages as the reference stores projected keys."""
    n = len(values)
    rows = PAGE_TOKENS // ratio
    stride = ceildiv(n * ratio, PAGE_TOKENS)
    pages = ceildiv(n, rows)
    if table is None:
        table = list(range(stride))
    table = list(table)
    if len(table) < stride:
        raise ValueError("short table %d < stride %d" % (len(table), stride))
    if page_count is None:
        page_count = max(pages, 1)
    pool = [{} for _ in range(max(page_count, pages, 1))]
    mapping = Pages(table, page_count, source, ratio, pool, stride=stride)
    for g, v in enumerate(values):
        hit = mapping.locate(g)
        if hit is not None:
            pool[hit[0]][hit[1]] = v
    return Row(mapping, n, n if length is None else length, bad_groups)


def test_pin_counterexample():
    """4097 keys: one winner per full block, a losing newest singleton."""
    values = [1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0] * K + [-1.0]
    want = list(range(0, WIDTH * K, WIDTH))
    assert select_shortlist(build(values, len(values), ratio=1)) == padded(want)
    got, blocks = select_replay(build(values, len(values), ratio=1))
    assert got == padded(want) and blocks == list(range(K))
    pinned = select_shortlist(build(values, len(values), ratio=1),
                              extra=0, sound=False)
    assert pinned != padded(want)


def test_exhaustive_small():
    from itertools import product
    cases = 0
    for n in range(10):
        for vals in product((-1.0, 0.0, 1.0), repeat=n):
            template = build(list(vals), n, ratio=1)
            want = select_full(fresh(template, n), 2)
            assert select_shortlist(fresh(template, n), 2, 3, 1) == want
            assert select_replay(fresh(template, n), 2, 2)[0] == want
            cases += 1
    return cases


def test_production_widths():
    rng = Random(606)
    lengths = (0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 511, 512, 513,
               4095, 4096, 4097, 4104, 8191, 8192, 16384, 16385, 65535, 65536,
               131072, 204800, 204823)
    checked = 0
    for n in lengths:
        vals = [rng.choice((-2.0, -0.0, 0.0, 1.0, 1.0 + 2.0 ** -23))
                for _ in range(n)]
        template = build(vals, n, ratio=1)
        effs = [n]
        if n >= 8:
            effs += [max(0, n - 7), max(0, n // 2)]
        if n >= 4096:
            effs += [max(0, n - 1)]
        for eff in sorted(set(effs)):
            row = fresh(template, eff)
            want = select_full(fresh(template, eff), K)
            assert select_shortlist(fresh(template, eff)) == want, (n, eff)
            got, blocks = select_replay(fresh(template, eff))
            assert got == want, (n, eff)
            assert valid_row(got, eff)
            assert all(blocks[i] < blocks[i + 1] for i in range(len(blocks) - 1))
            checked += 1
    return len(lengths), checked


def test_ties_and_zeros():
    # Both zero signs canonicalize equal; earlier position wins.
    for z in (0.0, -0.0):
        vals = [z] * 1024
        assert select_replay(build(vals, 1024, ratio=1))[0] == padded(list(range(K)))
    # All block peaks equal; earlier block wins and its witness precedes omitted.
    vals = [1.0] * (8 * K + 8)
    assert select_replay(build(vals, len(vals), ratio=1))[0] == padded(list(range(K)))
    assert select_shortlist(build(vals, len(vals), ratio=1)) == padded(list(range(K)))
    # Equal winning peak at the end of each of K blocks, plus a tied loser block.
    vals = [-1.0] * (8 * (K + 1))
    for b in range(K + 1):
        vals[8 * b + 7] = 1.0
    want = padded([8 * b + 7 for b in range(K)])
    assert select_full(build(vals, len(vals), ratio=1)) == want
    assert select_shortlist(build(vals, len(vals), ratio=1)) == want
    assert select_replay(build(vals, len(vals), ratio=1))[0] == want


def test_sticky_errors():
    nan, inf = float("nan"), float("inf")
    nil = float("-inf")
    # Reachable nonfinite loser in an omitted block still rejects.
    vals = [1.0] * (WIDTH * K) + [nan] + [0.0] * 4096
    row = build(vals, len(vals), ratio=1)
    select_replay(row)
    assert row.err == NONFINITE
    shipped = build(vals, len(vals), ratio=1)
    assert select_shortlist(shipped) is not None and shipped.err == NONFINITE
    assert build(vals, len(vals), ratio=1).err == 0
    # Reachable -inf head group rejects even when total is finite.
    row = build([1.0] * (WIDTH * K + 1), WIDTH * K + 1, ratio=1,
                bad_groups={WIDTH * K})
    select_replay(row)
    assert row.err == NONFINITE
    # Unreachable poison never rejects and never exceeds reachable selection.
    vals = [1.0] * 4096 + [nan, inf, nil]
    row = build(vals, 4096, ratio=1)
    assert select_replay(row)[0] == padded(list(range(K)))
    assert row.err == 0
    assert select_shortlist(build(vals, 4096, ratio=1)) == padded(list(range(K)))
    # Production-width reachable prefix with poisoned future at half rate.
    vals = [1.0] * 204823 + [nan, inf, nil]
    row = build(vals, 204823, ratio=2)
    assert select_replay(row)[0] == padded(list(range(K)))
    assert row.err == 0
    # Reachable bad page rejects with BAD_PAGE; unreachable bad page does not.
    good = [1.0] * 4096
    bad = build(good, 4096, ratio=1, table=[0, 32] + list(range(2, 32)),
                page_count=32)
    select_replay(bad)
    assert bad.err == BAD_PAGE
    late = build(good + [1.0] * 128, 4096, ratio=1,
                 table=[0] * 32 + [32], page_count=32)
    assert select_replay(late)[0] == padded(list(range(K))) and late.err == 0
    # Reachable nonfinite last position at production width.
    for badval in (nan, inf, nil):
        row = build([float(i) for i in range(65535)] + [badval], 65536, ratio=1)
        select_replay(row)
        assert row.err == NONFINITE
    # Raw length > n rejects HM_INVALID_ARGUMENT in the peak pass.
    for sel in (select_replay, select_shortlist):
        row = build([1.0] * 1024, 1025, ratio=1)
        sel(row)
        assert row.err == BAD_PAGE, sel
    # Nonfinite in the pinned newest block goes through candidate fallback.
    vals = [1.0] * (8 * K) + [nan]
    old = build(vals, len(vals), ratio=1)
    want = select_full(fresh(old, len(vals)), K)
    assert old.err == 0
    short = build(vals, len(vals), ratio=1)
    assert select_shortlist(short) == want and short.err == NONFINITE
    rep = build(vals, len(vals), ratio=1)
    got, _ = select_replay(rep)
    assert got == want and rep.err == NONFINITE
    # Mixed bad page and nonfinite: both reject; first atomicCAS code races.
    vals = [nan] + [1.0] * 4095
    mixed = build(vals, 4096, ratio=1, table=[0, 32] + list(range(2, 33)),
                  page_count=32)
    select_replay(mixed)
    assert mixed.err in (BAD_PAGE, NONFINITE)


def test_page_permutation_and_reachability():
    rng = Random(7)
    checked = 0
    for ratio, source in ((2, 0), (2, 1), (2, 2), (1, 3)):
        n = 4096 * ratio
        vals = [rng.choice((-1.0, 0.0, 0.5, 2.0)) for _ in range(n)]
        rows = PAGE_TOKENS // ratio
        table = list(range(ceildiv(n, rows)))
        rng.shuffle(table)
        template = build(vals, n, ratio=ratio, source=source, table=table)
        base = select_replay(fresh(template, n))[0]
        assert select_shortlist(fresh(template, n)) == base
        assert select_full(fresh(template, n)) == base
        for eff in (0, 1, 2, 7, 8, 9, 511, 512, 513, n - 1, n):
            if eff < 0:
                continue
            got, blocks = select_replay(fresh(template, eff))
            want = select_full(fresh(template, eff))
            assert got == want and valid_row(got, eff), (ratio, source, eff)
            assert select_shortlist(fresh(template, eff)) == want
            assert all(b < ceildiv(n, WIDTH) for b in blocks)
            checked += 1
    return checked


def test_read_counts():
    """Peak reads plus replay full-block reads stay within 512 blocks."""
    for n, eff, ratio in ((65536, 65536, 2), (204823, 204800, 2),
                          (204823, 204823, 2), (4096, 4096, 1)):
        vals = [float(i % 977) for i in range(n)]
        row = build(vals, eff, ratio=ratio)
        got, blocks = select_replay(row)
        assert len(blocks) <= K
        peak_reads = min(TILE * ceildiv(eff, TILE), n) if eff else 0
        replay_reads = sum(min(WIDTH, n - WIDTH * b) for b in blocks)
        assert row.key_reads == peak_reads + replay_reads, (n, eff)
        assert replay_reads <= WIDTH * K
        assert valid_row(got, eff)
    return True


def main():
    assert __debug__, "run with checks enabled"
    test_pin_counterexample()
    cases = test_exhaustive_small()
    widths, checked = test_production_widths()
    test_ties_and_zeros()
    test_sticky_errors()
    pages = test_page_permutation_and_reachability()
    test_read_counts()
    print("PASS selector: pin counterexample, exhaustive %d small cases, %d widths/%d eff cases, ties, sticky/error codes, page permutations/%d eff, read counts"
          % (cases, widths, checked, pages))


if __name__ == "__main__":
    main()
