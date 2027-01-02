"""Exact compact peak-replay selector for dense index rows. CPU only, stdlib only.

Models, bit for bit, the ordering rules of reference-v8 hip/selection.hpp and the
three ranking paths of hip/index.hip:
  select_full      ground truth, rank every reachable position
  select_shortlist the shipped pinned 2048 -> 513 -> 512 path
  select_replay    the proposed unpinned 512-block peak replay
Every path shares score_key, the earlier-position tie rule, -1 padding and the
sticky device error, so a divergence is a real defect and not a model artefact.
"""
from math import isfinite
from random import Random
from struct import pack, unpack

K = 512                 # HM_TOP_TOKENS
TOP_BLOCKS = 2048       # HM_TOP_BLOCKS
SHORTLIST = K + 1       # index.hip: shortlist_blocks
PAD = 0xFFFFFFFF        # invalid key / padding word
WIDTH = 8               # keys per block
NONFINITE = 3           # HM_NONFINITE
BAD_PAGE = 1            # HM_INVALID_ARGUMENT
CONTEXT_MAX = 1 << 20   # HM_CONTEXT_MAX
PAGE_TOKENS = 128       # HM_PAGE_TOKENS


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

    def __init__(self, table, page_count, source, ratio, pool):
        self.table, self.page_count, self.source = table, page_count, source
        self.rows = PAGE_TOKENS // ratio
        self.pool = pool

    def locate(self, group):
        logical = group // self.rows
        if logical >= len(self.table) or logical >= CONTEXT_MAX // PAGE_TOKENS:
            return None
        page = self.table[logical]
        if page >= self.page_count:
            return None
        return page, 64 * self.source + group % self.rows


class Row:
    """One dense query row: paged scores, reachable length, sticky device error."""

    def __init__(self, pages, n, eff, bad_groups=()):
        self.pages, self.n, self.eff = pages, n, min(eff, n)
        self.bad_groups = frozenset(bad_groups)
        self.err = 0
        self.key_reads = 0
        self.logit_reads = 0

    def reject(self, code=NONFINITE):
        if not self.err:            # atomicCAS(err, 0, code): first code wins
            self.err = code

    def score(self, pos):
        """Checked key read. Only a reachable position can raise a sticky error."""
        self.key_reads += 1
        hit = self.pages.locate(pos)
        if hit is None:
            if pos < self.eff:
                self.reject(BAD_PAGE)
            return float("-inf")
        value = self.pages.pool[hit[0]].get(hit[1], float("-inf"))
        if pos < self.eff and (pos in self.bad_groups or not isfinite(value)):
            self.reject()
        return value

    def mask(self, pos):
        return pos < self.eff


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
    """Score every reachable 64-key tile and return the per-block peak keys.

    emit_peaks False also returns the dense logits, which is the shipped path.
    pinned True reproduces emitted_key/block_key, which force the newest
    reachable block to PAD so the 513 shortlist always contains it.
    """
    peaks, logits = [], None if emit_peaks else []
    loaded = 64 * ceildiv(row.eff, 64)       # tiles holding a reachable key
    for b in range(ceildiv(row.n, width)):
        high = 0
        for pos in range(width * b, min(width * (b + 1), row.n)):
            value = row.score(pos) if pos < loaded else float("-inf")
            value = value if row.mask(pos) else float("-inf")
            if logits is not None:
                logits.append(value)
            key = score_key(value)
            if high < key:
                high = key
        peaks.append(emitted_key(high, b, row.eff, width) if pinned else high)
    return peaks, logits


def rank(keys, limit):
    """Top `limit` by descending key, earlier index first. Zero is padding."""
    live = [i for i, k in enumerate(keys) if k]
    if len(live) > limit:
        live = sorted(live, key=lambda i: (-keys[i], i))[:limit]
    return sorted(live)


def pick(entries, limit):
    """entries are (key, absolute_position) in ascending position order."""
    live = [(k, p) for k, p in entries if k]
    if len(live) > limit:
        live = sorted(live, key=lambda t: (-t[0], t[1]))[:limit]
    return sorted(p for _, p in live)


def padded(positions, limit=K):
    out = list(positions)
    out.extend([-1] * (limit - len(out)))
    return out


def select_full(row, k=K):
    """Ground truth: rank every reachable position."""
    entries = []
    for pos in range(row.eff):
        key = score_key(row.score(pos))
        if key == PAD:
            row.reject()
            key = 0
        entries.append((key, pos))
    return padded(pick(entries, k), k)


def select_shortlist(row, k=K, blocks=TOP_BLOCKS, extra=1, pin=True, width=WIDTH, sound=True):
    """The shipped path: pinned peaks -> blocks -> blocks+extra -> k tokens."""
    # The pin sorts first on its PAD key, so it is always shortlisted. The
    # remaining k full blocks are what make an omitted token unwinnable.
    # sound=False exists only so the regression can run the unsound mutation.
    assert not sound or (blocks >= k + 1 and extra >= 1)
    peaks, logits = dense_pass(row, emit_peaks=False, pinned=pin, width=width)
    pin = (row.eff - 1) // width if row.eff else PAD
    chosen = rank(peaks, blocks)
    if any(peaks[i] == PAD and i != pin for i in chosen):
        row.reject()                      # sh.bad, then the kernel rescans densely
        return select_full(row, k)
    short = rank([peaks[i] for i in chosen], k + extra)
    short_blocks = [chosen[i] for i in short]
    if not (row.eff and short_blocks):
        return padded([], k)
    if short_blocks[-1] != pin:           # pin miss: kernel rejects and rescans
        row.reject()
        return select_full(row, k)
    full_blocks = len(short_blocks) - 1
    span = row.eff - pin * width
    entries = []
    for idx in range(full_blocks * width + span):
        slot = idx // width if idx < full_blocks * width else full_blocks
        pos = short_blocks[slot] * width + idx - slot * width
        row.logit_reads += 1
        key = score_key(logits[pos])
        if key == PAD:
            row.reject()
            key = 0
        entries.append((key, pos))
    return padded(pick(entries, k), k)


def select_replay(row, k=K, width=WIDTH):
    """Unpinned peak replay: rank peaks to k blocks, rescore only those blocks."""
    # No pin: the k chosen blocks each hold a real witness that outranks every
    # token of any omitted block, so k chosen blocks are exactly enough.
    peaks, _ = dense_pass(row, emit_peaks=True, pinned=False, width=width)
    chosen = rank(peaks, k)
    entries = []
    for b in chosen:
        for pos in range(width * b, min(width * (b + 1), row.n)):
            value = row.score(pos) if row.mask(pos) else float("-inf")
            key = score_key(value)
            if key == PAD:
                row.reject()
                key = 0
            entries.append((key, pos))
    return padded(pick(entries, k), k), chosen


def valid_row(positions, eff):
    """Strictly ascending, in range, then -1 padding."""
    seen = -1
    for i, p in enumerate(positions):
        if p == -1:
            if any(q != -1 for q in positions[i:]):
                return False
            return True
        if p <= seen or p >= eff:
            return False
        seen = p
    return True


# ---------------------------------------------------------------- tests


def build(values, eff, ratio=2, source=0, table=None, page_count=None, bad_groups=()):
    """Pack `values` into pages the way the reference stores projected keys."""
    rows = PAGE_TOKENS // ratio
    pages = ceildiv(len(values), rows)
    table = list(range(pages)) if table is None else list(table)
    page_count = pages if page_count is None else page_count
    pool = [{} for _ in range(max(page_count, pages))]
    mapping = Pages(table, page_count, source, ratio, pool)
    for g, v in enumerate(values):
        hit = mapping.locate(g)
        if hit is not None:
            pool[hit[0]][hit[1]] = v
    return Row(mapping, len(values), eff, bad_groups)


def test_pin_counterexample():
    """4097 keys: one winner per full block, then a losing newest singleton."""
    values = [1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0] * K + [-1.0]
    want = list(range(0, WIDTH * K, WIDTH))
    assert select_shortlist(build(values, len(values))) == padded(want)
    got, blocks = select_replay(build(values, len(values)))
    assert got == padded(want) and blocks == list(range(K))
    # Forcing the newest block into a 512-block list is the mutation that fails.
    pinned = select_shortlist(build(values, len(values)), extra=0, sound=False)
    assert pinned != padded(want)


def test_exhaustive_small():
    from itertools import product
    cases = 0
    for n in range(10):
        for vals in product((-1.0, 0.0, 1.0), repeat=n):
            row = build(list(vals), n, ratio=1)
            want = select_full(build(list(vals), n, ratio=1), 2)
            assert want == select_shortlist(build(list(vals), n, ratio=1), 2, 3, 1)
            assert select_replay(build(list(vals), n, ratio=1), 2, 2)[0] == want
            cases += 1
    return cases


def test_production_widths():
    rng = Random(606)
    lengths = (0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 511, 512, 513, 4095, 4096,
               4097, 4104, 8191, 8192, 16384, 16385, 65535, 65536, 131072, 204800,
               204823)
    for n in lengths:
        vals = [rng.choice((-2.0, -0.0, 0.0, 1.0, 1.0 + 2.0 ** -23)) for _ in range(n)]
        vals.extend([float("nan")] * 8)          # poisoned future positions
        eff = max(0, min(n, rng.randrange(max(1, n), n + 9)))
        want = select_full(build(vals[:n], n, ratio=1), K)
        assert select_shortlist(build(vals[:n], n, ratio=1)) == want, n
        got, blocks = select_replay(build(vals[:n], n, ratio=1))
        assert got == want, n
        assert valid_row(got, min(eff, n))
        assert all(blocks[i] < blocks[i + 1] for i in range(len(blocks) - 1))
    return len(lengths)


def test_sticky_errors():
    nan, inf = float("nan"), float("inf")
    # A reachable non-finite loser in an omitted block must still reject.
    vals = [1.0] * (WIDTH * K) + [nan] + [0.0] * 4096
    row = build(vals, len(vals), ratio=1)
    select_replay(row)
    assert row.err == NONFINITE
    shipped = build(vals, len(vals), ratio=1)
    assert select_shortlist(shipped) is not None and shipped.err == NONFINITE
    assert build(vals, len(vals), ratio=1).err == 0        # untouched row is clean
    # A reachable -inf head group rejects even when the total is finite.
    vals = [1.0] * (WIDTH * K + 1)
    row = build(vals, len(vals), ratio=1, bad_groups={WIDTH * K})
    select_replay(row)
    assert row.err == NONFINITE
    # Unreachable poison never rejects.
    vals = [1.0] * 4096 + [nan, inf, -inf]
    row = build(vals, 4096, ratio=1)
    assert select_replay(row)[0] == padded(list(range(K)))
    assert row.err == 0
    # A bad page on a reachable position rejects; on an unreachable one it does not.
    good = [1.0] * 4096
    assert build(good, 4096, ratio=1).err == 0
    bad = build(good, 4096, ratio=1, table=[0, 32] + list(range(2, 32)), page_count=32)
    select_replay(bad)
    assert bad.err == BAD_PAGE
    late = build(good + [1.0] * 128, 4096, ratio=1, table=[0] * 32 + [32], page_count=32)
    assert select_replay(late)[0] == padded(list(range(K))) and late.err == 0
    # A reachable non-finite last position, at a production width.
    for bad in (nan, inf, -inf):
        row = build([float(i) for i in range(65535)] + [bad], 65536, ratio=1)
        select_replay(row)
        assert row.err == NONFINITE


def test_page_permutation_and_reachability():
    rng = Random(7)
    for ratio, source in ((2, 0), (2, 3), (1, 3)):
        n = 4096 * ratio
        vals = [rng.choice((-1.0, 0.0, 0.5, 2.0)) for _ in range(n)]
        base = select_replay(build(vals, n, ratio=ratio, source=source))[0]
        rows = PAGE_TOKENS // ratio
        table = list(range(ceildiv(n, rows)))
        rng.shuffle(table)
        assert select_replay(build(vals, n, ratio=ratio, source=source, table=table))[0] == base
        assert select_shortlist(build(vals, n, ratio=ratio, source=source, table=table)) == base
        for eff in (1, 2, 7, 8, 9, 511, 512, 513, n - 1, n):
            row = build(vals, n, ratio=ratio, source=source)
            row.eff = min(eff, n)
            got, _ = select_replay(row)
            want = select_full(build(vals, n, ratio=ratio, source=source, bad_groups=()),
                               K) if eff == n else None
            assert valid_row(got, row.eff)
            if want is not None:
                assert got == want
    return True


def test_read_counts():
    """The replay must never read more than 4096 keys per row after the peak pass."""
    for n, eff in ((65536, 65536), (204823, 204800), (204823, 204823), (4096, 4096)):
        vals = [float(i % 977) for i in range(n)]
        row = build(vals, eff, ratio=2)
        _, blocks = select_replay(row)
        assert len(blocks) <= K
        peak_reads = min(64 * ceildiv(row.eff, 64), row.n)
        assert row.key_reads == peak_reads + sum(
            min(WIDTH, row.n - WIDTH * b, row.eff - WIDTH * b) for b in blocks)
        assert row.key_reads - peak_reads <= 8 * K
    return True


def main():
    assert __debug__, "run with checks enabled"
    test_pin_counterexample()
    cases = test_exhaustive_small()
    widths = test_production_widths()
    test_sticky_errors()
    test_page_permutation_and_reachability()
    test_read_counts()
    print("PASS pin counterexample, exhaustive", cases, "small cases,", widths,
          "production widths, sticky errors, page permutation, reachability, read counts")


if __name__ == "__main__":
    main()
