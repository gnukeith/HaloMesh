"""Per-call guard for dense peak replay. CPU only: no engine, HIP or RDMA calls.

Every quantity comes from reference-v8 source, not from a63's model:
  index_stride, index_chunk_rows   runtime_internal.hpp:276,279
  row_words, tile                  hip/index.hip:723,726 and hip/selection.hpp:8
  boundary, eligible               runtime/src/dist_index.hpp:88,94
  shortlist_selection              hip/selection.hpp:31
The guard never mutates a call. It returns a decision with its reasons, and a
rejection means the caller runs the original path unchanged.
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
SEQ_PAGE_TABLE_TMP_BYTES = 64 * PAGE_TABLE_STRIDE * 4
INDEX_LOGITS_BYTES = 128 << 20
INDEX_SCRATCH_BYTES = 36 << 20
HIST_TILE = 1024              # hip::tile
V2_MIN_ROWS = 9               # query_tile picks the 16-row v2 kernel at m >= 9
MIN_GROUPS = 32768            # dist_idx::kMinGroups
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
    """The shipped cap. At cr=2 the page-table and logit terms coincide."""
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


def replay_chunk_rows(n):
    """Cap for replay: the dead logit arena holds peaks, then replay scores.

    The page-table term is gone because a single-slot call can read the
    persistent slot table at row index zero, which is exactly what
    table_fill_rows copies into every row of seq_page_table_tmp. The scratch
    term is gone because a private single-CTA rank needs no histogram scratch,
    only the 512-ID list.
    """
    if not n or n > CONTEXT_MAX:
        return 0
    blocks = ceildiv(n, 8)
    return min(ATTN_BATCH_ROWS,
               INDEX_LOGITS_BYTES // (4 * max(blocks, 8 * K)),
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
            rows >= (4 if is_prefill else 3) and rows <= MAX_ROWS)


def shortlist_selection(m, n):
    return n > 131072 or (n > 40960 and m >= 2)


def row_delta(n, eff, weight=1.0):
    """OLD minus NEW bytes for one row. Positive means replay saves bytes.

    Cancelled because both paths pay them: the peak-pass key, query and weight
    reads, the peak-word stores and the 512 position stores. Charged to OLD:
    4n dense logit stores, the byte mask and the candidate logit reads.
    Charged to NEW: the 512-ID list, replay score stores and reads, replay key
    reads at the scatter weight and replay query/weight bytes.
    """
    if not eff:
        # No reachable group: replay gathers and ranks nothing, while the
        # shipped path still writes every dense logit and the whole byte mask.
        return 4 * n + ceildiv(n, 8)
    pin = (eff - 1) // 8
    span = eff - 8 * pin
    short = min(K + 1, min(TOP_BLOCKS, pin + 1))
    cand = (short - 1) * 8 + span
    c = 8 * min(K, pin + 1)
    return (4 * n + ceildiv(n, 8) + 4 * cand - 4 * K - 8 * c
            - weight * KEY_BYTES * c - QW_BYTES * ceildiv(c, TILE))


@dataclass
class Call:
    layer: int
    p0: int                    # absolute position of the first row
    rows: int
    n: int                     # groups scored by this call
    cr: int
    distributed: bool = True
    single_slot: bool = True     # batch == nullptr, so one slot table serves every row
    private_launch: bool = True  # peak pass may not alias p.logits
    sticky_scan: bool = True     # peak pass finiteness-checks every reachable score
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
    if not call.single_slot:
        r.append("slot: multi-slot batch, the shared slot table is not valid at row zero")
    if not call.private_launch:
        r.append("launch: no private launch, maxima may not alias p.logits")
    if not call.sticky_scan:
        r.append("sticky: peak pass does not finiteness-check every reachable score")
    d.cap_old = index_chunk_rows(n, False, cr)
    d.cap_new = replay_chunk_rows(n)
    if not d.cap_old or not d.cap_new:
        r.append("capacity: cap_old %d cap_new %d" % (d.cap_old, d.cap_new))
        return d
    arena_words = max(ceildiv(n, 8), 8 * K)
    if d.cap_new * arena_words > 0xFFFFFFFF or d.cap_new * K > 0xFFFFFFFF:
        r.append("overflow: arena or ID-list word count exceeds uint32")
    if d.cap_new * arena_words * 4 > INDEX_LOGITS_BYTES:
        r.append("capacity: arena bytes exceed the 128 MiB logit arena")
    if d.cap_new * K * 4 > INDEX_SCRATCH_BYTES:
        r.append("capacity: 512-ID list exceeds the 36 MiB selection scratch")
    lengths = [(call.p0 + i + 1) // cr for i in range(rows)]
    if any(not 0 <= v <= n for v in lengths):
        r.append("reachability: a row length is outside 0..n")
        return d
    loads = owners(rows) if call.distributed else [rows] * 3
    old = [m for load in loads for m in chunks(load, d.cap_old)]
    new = [m for load in loads for m in chunks(load, d.cap_new)]
    d.old_chunks, d.new_chunks = len(old), len(new)
    d.old_launches = OLD_PER_CHUNK * len(old)
    d.new_launches = NEW_PER_CHUNK * len(new)
    d.old_scores = n * sum(loads)
    d.new_scores = sum(8 * min(K, (v - 1) // 8 + 1) for v in lengths)
    if min(old) < V2_MIN_ROWS or min(new) < V2_MIN_ROWS:
        r.append("arithmetic: a chunk has m < %d, so the 4/8-row legacy kernel is in play"
                 % V2_MIN_ROWS)
    deltas = [row_delta(n, v, call.scatter_weight) for v in lengths]
    d.min_row_delta, d.sum_row_delta = min(deltas), sum(deltas)
    if d.min_row_delta <= 0:
        r.append("bytes: per-row delta %d B is not a saving" % d.min_row_delta)
    if d.old_launches < LAUNCH_GATE * d.new_launches:
        r.append("launches: per-call %d < %dx%d" % (d.old_launches, LAUNCH_GATE,
                                                   d.new_launches))
    d.use_replay = not r
    return d


def _self_test():
    """Each gate must reject its own counterexample and accept a clean call."""
    ok = Call(2, 258048, 4096, 131072, 2)          # lengths 129024..131072
    assert guard(ok).use_replay and not guard(ok).reasons
    cases = [
        ("layer", Call(20, 262144, 4096, 262144, 1)),
        ("layer", Call(2, 262144, 4096, 131072, 1)),
        ("eligibility", Call(2, 0, 4096, 2048, 2)),
        ("eligibility", Call(2, 118784, 4096, 61440, 2)),
        ("bounds", Call(2, 0, 9000, 131072, 2)),
        ("bounds", Call(2, 0, 4096, 600000, 2)),
        ("slot", Call(2, 262144, 4096, 131072, 2, single_slot=False)),
        ("launch", Call(2, 262144, 4096, 131072, 2, private_launch=False)),
        ("sticky", Call(2, 262144, 4096, 131072, 2, sticky_scan=False)),
        ("reachability", Call(2, 0, 4096, 1024, 2)),
        ("arithmetic", Call(2, 262134, 10, 131072, 2)),
        ("bytes", Call(2, 126976, 4096, 65536, 2)),
        ("launches", Call(2, 409600, 47, 204823, 2)),
    ]
    for tag, call in cases:
        d = guard(call)
        assert not d.use_replay, (tag, call)
        assert any(x.startswith(tag + ":") for x in d.reasons), (tag, d.reasons)
    # The capacity and overflow terms hold by construction, so sweep the bound.
    for n in range(1, CONTEXT_MAX // 2 + 1, 4099):
        cap = replay_chunk_rows(n)
        assert cap * max(ceildiv(n, 8), 8 * K) * 4 <= INDEX_LOGITS_BYTES, n
        assert cap * K * 4 <= INDEX_SCRATCH_BYTES, n
        assert cap * max(ceildiv(n, 8), 8 * K) <= 0xFFFFFFFF, n
        assert index_stride(n, 2) <= PAGE_TABLE_STRIDE, n
        assert ((n - 1) * 2) // PAGE_TOKENS < index_stride(n, 2), n
        assert index_chunk_rows(n, False, 2) > 0, n
    assert index_chunk_rows(0, False, 2) == 0 and replay_chunk_rows(0) == 0
    assert owners(47) == [16, 16, 15] and owners(4096) == [1366, 1365, 1365]
    return len(cases)


if __name__ == "__main__":
    assert __debug__, "run with checks enabled"
    print("PASS guard gates", _self_test(), "counterexamples, capacity and ownership sweep")
