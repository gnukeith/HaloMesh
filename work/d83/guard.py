"""Per-call guard for dense peak replay. CPU only: no engine, HIP or RDMA calls.

Source contracts (reference-v8):
  index_stride, index_chunk_rows   runtime_internal.hpp:276-286
  row_words, tile                  hip/index.hip:723-726
  boundary, eligible               runtime/src/dist_index.hpp:88-101
  shortlist_selection              hip/selection.hpp:31
  table_fill_rows used=stride      runtime/src/forward.cpp:673, runtime_ops.hip:861-865
The guard never mutates a call. A rejection runs the original path unchanged
and carries explicit reasons.
"""
from dataclasses import dataclass, field

K = 512                       # HM_TOP_TOKENS
TOP_BLOCKS = 2048             # HM_TOP_BLOCKS
KEY_BYTES = 68                # HM_KEY_BYTES
HEADS = 32                    # kIndexHeads
TILE = 64                     # keys per scoring tile
PAGE_TOKENS = 128             # HM_PAGE_TOKENS
CONTEXT_MAX = 1 << 20         # HM_CONTEXT_MAX
ATTN_BATCH_ROWS = 4096        # kAttnBatchRows
MAX_ROWS = 8192               # kMaxRows
PAGE_TABLE_STRIDE = CONTEXT_MAX // PAGE_TOKENS
SEQ_PAGE_TABLE_TMP_ROWS = 64  # kSeqPageTableTmpRows
SEQ_PAGE_TABLE_TMP_BYTES = SEQ_PAGE_TABLE_TMP_ROWS * PAGE_TABLE_STRIDE * 4
INDEX_LOGITS_BYTES = 128 << 20
INDEX_SCRATCH_BYTES = 36 << 20
HIST_TILE = 1024              # hip::tile
V2_MIN_ROWS = 9               # query_tile picks the 16-row v2 kernel at m >= 9
MIN_GROUPS = 32768            # dist_idx::kMinGroups
PREFILL_MIN_ROWS = 4          # dist_idx::kPrefillMinRows
QW_BYTES = HEADS * (KEY_BYTES + 4)   # query + weight bytes per row per tile
OLD_PER_CHUNK = 3             # table_fill + index + select
NEW_PER_CHUNK = 4             # peak + block rank + replay + token rank
LAUNCH_GATE = 4               # a63's specified dense launch gate
ELIGIBLE_N = 65536            # a63's specified eligibility floor
HALF_LAYERS = (2, 8, 14)      # score replay is a half-rate proposal only


def ceildiv(n, d):
    return (n + d - 1) // d


def index_stride(groups, cr):
    return ceildiv(groups * cr, PAGE_TOKENS)


def row_words(n, compact=False):
    width = min(n, 8 * TOP_BLOCKS) if compact else n
    blocks = ceildiv(n, 8)
    bins = ceildiv(width, HIST_TILE) * 256
    return 2 + (bins if compact else max(bins, blocks + ceildiv(blocks, HIST_TILE) * 256))


def index_chunk_rows(n, compact=False, cr=1):
    """The shipped cap (runtime_internal.hpp:279)."""
    if not n or cr not in (1, 2) or n > CONTEXT_MAX // cr:
        return 0
    width = min(n, 8 * TOP_BLOCKS) if compact else n
    scratch = row_words(n, compact) * 4
    if not scratch:
        return 0
    return min(ATTN_BATCH_ROWS,
               SEQ_PAGE_TABLE_TMP_BYTES // (4 * index_stride(n, cr)),
               INDEX_LOGITS_BYTES // (width * 4),
               INDEX_SCRATCH_BYTES // scratch)


def replay_arena_words(n):
    return max(ceildiv(n, 8), 8 * K)


def replay_chunk_rows(n):
    """Cap for replay: the dead logit arena holds peaks, then replay scores.

    The page-table term is gone because a single-slot call reads the persistent
    slot table at row zero instead of table_fill_rows' per-row copy. Scratch
    holds the 512-ID list; private single-CTA rankings need no histogram scratch.
    """
    if not n or n > CONTEXT_MAX:
        return 0
    return min(ATTN_BATCH_ROWS,
               INDEX_LOGITS_BYTES // (4 * replay_arena_words(n)),
               INDEX_SCRATCH_BYTES // (4 * K))


def chunk_step(count, cap):
    if not count or not cap:
        return 0
    return 1 + (count - 1) // (1 + (count - 1) // cap)


def chunks(count, cap):
    step = chunk_step(count, cap)
    return [min(step, count - i) for i in range(0, count, step)] if step else []


def boundary(rows, i):
    rem = rows % 3
    return (rows // 3) * i + (i if i < rem else rem)


def owners(rows):
    return [boundary(rows, r + 1) - boundary(rows, r) for r in range(3)]


def eligible(enabled, rows, n, compact=False, in_graph=False, is_prefill=True):
    return (enabled and not compact and not in_graph and n >= MIN_GROUPS and
            rows >= (PREFILL_MIN_ROWS if is_prefill else 3) and rows <= MAX_ROWS)


def shortlist_selection(m, n):
    return n > 131072 or (n > 40960 and m >= 2)


def row_delta_parts(n, eff, weight=1.0, cr=2, table_write=True, id_reads=True):
    """Disaggregated OLD-NEW bytes for one row. Positive means replay saves.

    Both paths pay peak-pass key/query/weight reads, peak-word stores and the
    512 position stores; those cancel. OLD-only: 4n dense logit stores,
    ceil(n/8) byte-mask writes, 4*cand candidate logit reads, and
    table_fill_rows' 4*stride per-row write (the source read may hit cache and
    is not credited). NEW-only: write+read of the 512-ID list (8*K bytes),
    4-byte replay score store plus 4-byte token-rank read (8*C), replay key
    reads at scatter weight w (w*68*C), and query/weight reads per replay tile
    (2304*ceil(C/64)). C=8*min(512, reachable_blocks) is the block-gather
    upper bound; the last selected block may load its full 8 keys.
    """
    stride = index_stride(n, cr)
    old = {"dense": 4 * n, "mask": ceildiv(n, 8), "cand": 0,
           "table": 4 * stride if table_write else 0}
    new = {"ids": (8 * K if id_reads else 4 * K), "scores": 0,
           "keys": 0, "qw": 0}
    if eff > 0:
        pin = (eff - 1) // 8
        span = eff - 8 * pin
        short = min(K + 1, pin + 1)
        cand = (short - 1) * 8 + span
        c = 8 * min(K, pin + 1)
        old["cand"] = 4 * cand
        new["scores"] = 8 * c
        new["keys"] = weight * KEY_BYTES * c
        new["qw"] = QW_BYTES * ceildiv(c, TILE)
    old_total, new_total = sum(old.values()), sum(new.values())
    return old_total - new_total, old, new


def row_delta(n, eff, weight=1.0, cr=2, table_write=True, id_reads=True):
    stride = index_stride(n, cr)
    table = 4 * stride if table_write else 0
    ids = 8 * K if id_reads else 4 * K
    if eff <= 0:
        return 4 * n + ceildiv(n, 8) + table - ids
    pin = (eff - 1) // 8
    span = eff - 8 * pin
    short = min(K + 1, pin + 1)
    cand = (short - 1) * 8 + span
    c = 8 * min(K, pin + 1)
    return (4 * n + ceildiv(n, 8) + 4 * cand + table - ids
            - 8 * c - weight * KEY_BYTES * c - QW_BYTES * ceildiv(c, TILE))


def worst_row_delta(n, weight=1.0, cr=2, table_write=True, id_reads=True):
    """Minimum admissible-row delta: span=1, >=513 reachable blocks.

    Any coherent call with rows<=8192 and n>=65536 has every row length
    >= n - 4096 >= 61440 > 4097, and >=8 consecutive rows cover span 1.
    """
    return row_delta(n, 8 * K + 1, weight, cr, table_write, id_reads)


@dataclass
class Call:
    layer: int
    p0: int                    # absolute position of the first row
    rows: int
    n: int                     # groups scored by this call
    cr: int
    distributed: bool = False
    single_slot: bool = False    # batch == nullptr, one slot table for every row
    private_launch: bool = False  # peak/replay may not use public aliased launcher
    sticky_scan: bool = False     # peak pass checks every reachable score
    in_graph: bool = False
    is_prefill: bool = False
    scatter_weight: float = 1.0


@dataclass
class Decision:
    use_replay: bool
    reasons: list = field(default_factory=list)
    old_chunks: int = 0
    new_chunks: int = 0
    old_launches: int = 0
    new_launches: int = 0
    old_scores: int = 0
    new_scores: int = 0
    min_row_delta: int = 0
    sum_row_delta: int = 0
    cap_old: int = 0
    cap_new: int = 0
    min_rank_launch_ratio: float = 0.0


def guard(call):
    """Decide one dense call. Every gate is exact; a rejection keeps the original."""
    d = Decision(False)
    r = d.reasons
    n, rows, cr = call.n, call.rows, call.cr
    if call.layer not in HALF_LAYERS or cr != 2:
        r.append("layer: %d at cr %d is not a half-rate replay call" % (call.layer, cr))
        return d
    if n <= K:
        r.append("eligibility: n %d <= kIndexTopK, identity path" % n)
    if n < ELIGIBLE_N:
        r.append("eligibility: n %d below the specified %d floor" % (n, ELIGIBLE_N))
    if not 1 <= rows <= MAX_ROWS:
        r.append("bounds: rows %d outside 1..%d" % (rows, MAX_ROWS))
    if n > CONTEXT_MAX // cr:
        r.append("bounds: n %d overflows the context bound" % n)
    if call.p0 < 0 or call.p0 + rows > CONTEXT_MAX or n != (call.p0 + rows) // cr:
        r.append("coherence: p0 %d rows %d n %d cr %d" % (call.p0, rows, n, cr))
    if not call.is_prefill:
        r.append("prefill: not a solo prefill call")
    if call.in_graph:
        r.append("graph: graph capture path")
    if not call.single_slot:
        r.append("slot: multi-slot batch, the shared slot table is not valid at row zero")
    if not call.private_launch:
        r.append("launch: no private launch, maxima/replay may not alias p.logits")
    if not call.sticky_scan:
        r.append("sticky: peak pass does not finiteness-check every reachable score")
    d.cap_old = index_chunk_rows(n, False, cr)
    d.cap_new = replay_chunk_rows(n)
    if not d.cap_old or not d.cap_new:
        r.append("capacity: cap_old %d cap_new %d" % (d.cap_old, d.cap_new))
        return d
    arena_words = replay_arena_words(n)
    if d.cap_new * arena_words > 0xFFFFFFFF or d.cap_new * K > 0xFFFFFFFF:
        r.append("overflow: arena or ID-list word count exceeds uint32")
    if d.cap_new * arena_words * 4 > INDEX_LOGITS_BYTES:
        r.append("capacity: arena bytes exceed the 128 MiB logit arena")
    if d.cap_new * K * 4 > INDEX_SCRATCH_BYTES:
        r.append("capacity: 512-ID list exceeds the 36 MiB selection scratch")
    if not (1 <= rows <= MAX_ROWS) or n <= 0 or n > CONTEXT_MAX // cr or \
            call.p0 < 0 or call.p0 + rows > CONTEXT_MAX or n != (call.p0 + rows) // cr:
        return d
    lengths = [(call.p0 + i + 1) // cr for i in range(rows)]
    if any(not 0 <= v <= n for v in lengths):
        r.append("reachability: a row length is outside 0..n")
        return d
    if call.distributed and (rows < PREFILL_MIN_ROWS or n < MIN_GROUPS):
        r.append("distribution: rows %d n %d ineligible for 3-rank ownership" % (rows, n))
    copies = 1 if call.distributed else 3
    rank_loads = owners(rows) if call.distributed else [rows] * 3
    all_old = [m for load in rank_loads for m in chunks(load, d.cap_old)]
    all_new = [m for load in rank_loads for m in chunks(load, d.cap_new)]
    if not all_old or not all_new:
        r.append("capacity: empty chunk plan")
        return d
    d.old_chunks, d.new_chunks = len(all_old), len(all_new)
    d.old_launches = OLD_PER_CHUNK * d.old_chunks
    d.new_launches = NEW_PER_CHUNK * d.new_chunks
    ratios = []
    for load in rank_loads:
        lo = OLD_PER_CHUNK * len(chunks(load, d.cap_old))
        ln = NEW_PER_CHUNK * len(chunks(load, d.cap_new))
        if ln:
            ratios.append(lo / ln)
    d.min_rank_launch_ratio = min(ratios) if ratios else 0.0
    d.old_scores = n * rows * copies
    replay_row = lambda v: 8 * min(K, (v - 1) // 8 + 1) if v > 0 else 0
    d.new_scores = copies * sum(replay_row(v) for v in lengths)
    if min(all_old) < V2_MIN_ROWS or min(all_new) < V2_MIN_ROWS:
        r.append("arithmetic: a chunk has m < %d, so the 4/8-row legacy kernel is in play"
                 % V2_MIN_ROWS)
    deltas = [row_delta(n, v, call.scatter_weight, cr) for v in lengths]
    d.min_row_delta, d.sum_row_delta = min(deltas), copies * sum(deltas)
    if d.min_row_delta <= 0:
        r.append("bytes: worst-row delta %d B is not a saving" % d.min_row_delta)
    if d.old_launches < LAUNCH_GATE * d.new_launches:
        r.append("launches: per-call %d < %dx%d" % (d.old_launches, LAUNCH_GATE,
                                                   d.new_launches))
    d.use_replay = not r
    return d


def _base(**kw):
    args = dict(layer=2, p0=258048, rows=4096, n=131072, cr=2,
                distributed=True, single_slot=True, private_launch=True,
                sticky_scan=True, in_graph=False, is_prefill=True)
    args.update(kw)
    return Call(**args)


def _self_test():
    """Each gate rejects its own counterexample and a clean call accepts."""
    ok = _base()
    d = guard(ok)
    assert d.use_replay and not d.reasons, d
    assert d.min_row_delta > 0 and d.min_rank_launch_ratio >= LAUNCH_GATE, d
    cases = [
        ("layer", _base(layer=20, p0=262144, n=262144, cr=1)),
        ("layer", _base(p0=262144, n=131072, cr=1)),
        ("eligibility", _base(p0=0, n=2048)),
        ("eligibility", _base(p0=118784, n=61440)),
        ("bounds", _base(p0=0, rows=0, n=0)),
        ("bounds", _base(p0=0, n=600000)),
        ("coherence", _base(p0=1, rows=4095)),
        ("prefill", _base(is_prefill=False)),
        ("graph", _base(in_graph=True)),
        ("slot", _base(single_slot=False)),
        ("launch", _base(private_launch=False)),
        ("sticky", _base(sticky_scan=False)),
        ("distribution", _base(p0=262143, rows=1)),
        ("arithmetic", _base(p0=262134, rows=10)),
        ("bytes", _base(p0=126976, n=65536)),
        ("launches", _base(p0=409600, rows=47, n=204823)),
    ]
    for tag, call in cases:
        d = guard(call)
        assert not d.use_replay, (tag, call)
        assert any(x.startswith(tag + ":") for x in d.reasons), (tag, d.reasons)
    # Capacity, arena/ID bounds, stride bound and ownership sweep.
    for n in range(1, CONTEXT_MAX // 2 + 1, 4099):
        cap = replay_chunk_rows(n)
        assert cap <= ATTN_BATCH_ROWS
        assert cap * replay_arena_words(n) * 4 <= INDEX_LOGITS_BYTES, n
        assert cap * K * 4 <= INDEX_SCRATCH_BYTES, n
        assert cap * replay_arena_words(n) <= 0xFFFFFFFF, n
        assert index_stride(n, 2) <= PAGE_TABLE_STRIDE, n
        assert ((n - 1) * 2) // PAGE_TOKENS < index_stride(n, 2), n
        assert index_chunk_rows(n, False, 2) > 0, n
    assert index_chunk_rows(0, False, 2) == 0 and replay_chunk_rows(0) == 0
    assert owners(47) == [16, 16, 15] and owners(4096) == [1366, 1365, 1365]
    # Corrected per-row byte formula options and monotone worst-row break-even.
    parts = row_delta_parts(131072, 131072)
    assert parts[1]["table"] == 4 * index_stride(131072, 2)
    assert parts[2]["ids"] == 8 * K
    assert row_delta(131072, 131072, id_reads=False) == \
        row_delta(131072, 131072) + 4 * K
    assert row_delta(131072, 131072, table_write=False) == \
        row_delta(131072, 131072) - 4 * index_stride(131072, 2)
    assert worst_row_delta(65536) < 0 < worst_row_delta(131072)
    return len(cases)


if __name__ == "__main__":
    assert __debug__, "run with checks enabled"
    print("PASS guard: %d counterexamples, capacity/ownership sweep, byte components"
          % _self_test())
