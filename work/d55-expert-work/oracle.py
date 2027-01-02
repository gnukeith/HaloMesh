"""CPU-only oracle for MoE expert-work accounting from reference-v8 sources.

Counts logical native weight-layout payloads, never DRAM traffic. No GPU,
runtime edits, or monitoring flags. Default geometry comes from
kernels/runtime/src/runtime_internal.hpp and kernels/hip/*.hpp.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Iterable, Mapping, Sequence

# runtime_internal.hpp: kHidden, kLayers, kMoeInter, kExperts, kTopK
K_HIDDEN = 5120
K_LAYERS = 40
K_MOE_INTER = 2304
K_MOE_HIDDEN = K_MOE_INTER // 3  # do_ffn passes kMoeInter / 3
K_EXPERTS = 384
K_TOPK = 6
# Draft models
K_MTP_LAYERS = 3
K_MTP_EXPERTS = 128
K_MTP_TOPK = 3
# Limits / thresholds
K_GROUPED_MIN_DEFAULT = 65
K_GROUPED_CHUNK = 4096       # kMoeGroupedMaxRows == kAttnBatchRows
K_DEDUP_CHUNK = 64           # kDedupChunkRows
K_SPEC_MAX_DRAFTS = 512
K_SPEC_MAX_ROWS = K_SPEC_MAX_DRAFTS + 1
K_SPEC_BATCH_ROWS = 576
K_DECODE_GRAPH_MAX_ROWS = 16  # kDecodeRows
K_MR_FFN_MAX_ROWS = 64
K_WINDOW = 128
K_CANDIDATE_LAYER = 20


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@dataclass(frozen=True)
class U2Directory:
    """Validated fields from the HMU2 scale directory (loader.cpp:1179).

    pages/records/values are stored counts. empty_page_max_span is the
    largest mask span among pages whose offset is zero (0 if every page is
    nonempty); a full-matrix read touches only that prefix of the reserved
    zero records, not necessarily all min(blocks, 32).
    """

    pages: int = 0
    records: int = 0
    values: int = 0
    empty_page_max_span: int = 0


@dataclass(frozen=True)
class MatrixBytes:
    data: int
    scale_core: int
    scale_aux: int
    lut: int
    header: int
    stored_total: int

    @property
    def logical_read(self) -> int:
        # Payload traversed by one full-matrix read. Header/LUT are loaded at
        # bind or passed in the descriptor, not reread from weight memory.
        return self.data + self.scale_core + self.scale_aux


def matrix_bytes(shape: tuple[int, int], kind: str, u2: U2Directory | None = None) -> MatrixBytes:
    rows, cols = shape
    if rows <= 0 or cols <= 0 or cols % 32:
        raise ValueError(f"invalid matrix shape {shape}")
    scales = rows * (cols // 32)
    if kind == "mxfp4_raw":
        data = rows * (cols // 2)
        return MatrixBytes(data, scales, 0, 0, 0, data + scales)
    if kind == "fp8":
        data = rows * cols
        scale_bytes = ceil_div(rows, 32) * (cols // 32)
        return MatrixBytes(data, scale_bytes, 0, 0, 0, data + scale_bytes)
    if kind == "bf16":
        data = rows * cols * 2
        return MatrixBytes(data, 0, 0, 0, 0, data)
    if kind == "mxfp4_u2":
        if u2 is None:
            u2 = U2Directory()
        data = rows * (cols // 2)
        words = ceil_div(scales, 16)
        codes = words * 4
        blocks = ceil_div(scales, 32)
        empty_records = min(blocks, 32)
        if u2.pages == 0:
            if u2.records or u2.values or u2.empty_page_max_span:
                raise ValueError("directory arrays require pages")
            aux = 0
            stored_blob = 56 + codes
        else:
            expected_pages = ceil_div(scales, 1024)
            if u2.pages != expected_pages:
                raise ValueError("pages must equal ceil(scales/1024)")
            if u2.records < empty_records or u2.records > blocks + empty_records:
                raise ValueError("records outside loader bounds")
            if u2.values < 1 or u2.values > scales + 1:
                raise ValueError("values outside loader bounds")
            if not 0 <= u2.empty_page_max_span <= empty_records:
                raise ValueError("bad empty_page_max_span")
            # unpack_scale2 reads pages[i/1024] and exceptions[page_base+mask]
            # for every scale i. All nonempty page spans are read; only the
            # referenced prefix of the reserved zero page is read for empty pages.
            nonempty_records = u2.records - empty_records
            touched_records = nonempty_records + u2.empty_page_max_span
            touched_values = u2.values - 1  # trailing sentinel is not read
            aux = u2.pages * 4 + touched_records * 8 + touched_values
            stored_blob = 56 + codes + u2.pages * 4 + u2.records * 8 + u2.values
        return MatrixBytes(data, codes, aux, 4, 56, data + stored_blob)
    raise ValueError(f"unknown quant kind {kind}")


@dataclass(frozen=True)
class MoeLayout:
    experts: int = K_EXPERTS
    topk: int = K_TOPK
    k: int = K_HIDDEN
    hidden: int = K_MOE_HIDDEN
    routed_quant: str = "mxfp4_raw"
    shared_quant: str = "fp8"
    u2: U2Directory | None = None

    def matrices(self, shared: bool = False) -> tuple[MatrixBytes, MatrixBytes, MatrixBytes]:
        kind = self.shared_quant if shared else self.routed_quant
        u2 = None if shared else self.u2
        if kind == "bf16" and not shared:
            raise ValueError("bf16 is only a shared-expert representation")
        return (
            matrix_bytes((self.hidden, self.k), kind, u2),  # w1
            matrix_bytes((self.hidden, self.k), kind, u2),  # w3
            matrix_bytes((self.k, self.hidden), kind, u2),  # w2
        )

    @property
    def native_shared(self) -> bool:
        return self.shared_quant == "bf16"


def target_layout(routed_quant: str = "mxfp4_raw", u2: U2Directory | None = None) -> MoeLayout:
    return MoeLayout(K_EXPERTS, K_TOPK, K_HIDDEN, K_MOE_HIDDEN, routed_quant, "fp8", u2)


def draft_layout(routed_quant: str = "mxfp4_raw", u2: U2Directory | None = None,
                 native_shared: bool = False) -> MoeLayout:
    return MoeLayout(K_MTP_EXPERTS, K_MTP_TOPK, K_HIDDEN, K_MOE_HIDDEN, routed_quant,
                     "bf16" if native_shared else "fp8", u2)


@dataclass(frozen=True)
class Routing:
    rows: tuple[tuple[int, ...], ...]

    @property
    def m(self) -> int:
        return len(self.rows)


def make_routing(rows: Sequence[Sequence[int]], experts: int = K_EXPERTS,
                 topk: int = K_TOPK) -> Routing:
    if not rows:
        raise ValueError("routing needs at least one row")
    frozen = []
    for ids in rows:
        if len(ids) != topk:
            raise ValueError("wrong topk")
        if len(set(ids)) != topk:
            raise ValueError("duplicate expert in row is invalid (expert_order rejects)")
        if any(not 0 <= e < experts for e in ids):
            raise ValueError("expert id out of range")
        frozen.append(tuple(ids))
    return Routing(tuple(frozen))


def repeated_routing(count: int, ids: Sequence[int], experts: int = K_EXPERTS,
                     topk: int = K_TOPK) -> Routing:
    return make_routing([tuple(ids)] * count, experts, topk)


def expert_rows(m: int, experts: int) -> int:
    # grouped.hpp:107-110; topk is fixed at 6 for the grouped path.
    if 6 * m <= 16 * experts:
        return 16
    return 32 if 6 * m < 32 * experts else 64


@dataclass(frozen=True)
class DedupVariant:
    M: int
    Size: int
    Limit: int
    Split: bool
    Short: int

    @property
    def label(self) -> str:
        return f"M{self.M}.S{self.Size}.L{self.Limit}.split{int(self.Split)}"


def dedup_variant(m: int, topk: int, native: bool, allow_split: bool = False,
                  policy: str = "nt") -> DedupVariant:
    # linear.hip launch_dedup:2490-2503.
    if m <= 0 or m > 64:
        raise ValueError("dedup m outside runtime range")
    if not native and m >= 9:
        if m <= 16:
            M, Size, Limit = 3, 16, 16
        elif policy == "nt":
            M, Size, Limit = (3, 64, 32) if m <= 32 else (3, 64, 64)
        else:
            raise ValueError("dedup >16 rows only supports Load::nt")
    elif not native and not allow_split and topk == 6 and 5 <= m <= 8:
        M, Size, Limit = 1, 16, 8
    elif m <= 4:
        M, Size, Limit = 4, 16, 16
    elif m <= 8:
        M, Size, Limit = 8, 16, 16
    elif m <= 16:
        M, Size, Limit = 16, 16, 16
    elif policy == "nt":
        M, Size, Limit = 16, 64, 32
    else:
        raise ValueError("dedup >16 rows only supports Load::nt")
    Split = M <= 3
    Short = M if M <= 2 else 3
    return DedupVariant(M, Size, Limit, Split, Short)


@dataclass(frozen=True)
class DispatchWork:
    mode: str
    variant: str
    rows: int
    topk: int
    distinct_experts: int
    routed_reads: int
    shared_reads: int
    per_expert_reads: Mapping[int, int]
    per_expert_real_rows: Mapping[int, int]
    routed_real_rows: int
    routed_capacity: int
    shared_real_rows: int
    shared_capacity: int
    routed_bytes_by_proj: tuple[int, int, int]
    shared_bytes_by_proj: tuple[int, int, int]

    @property
    def logical_bytes(self) -> int:
        return sum(self.routed_bytes_by_proj) + sum(self.shared_bytes_by_proj)

    @property
    def routed_bytes(self) -> int:
        return sum(self.routed_bytes_by_proj)

    @property
    def shared_bytes(self) -> int:
        return sum(self.shared_bytes_by_proj)

    @property
    def padded_row_slots(self) -> int:
        return (self.routed_capacity - self.routed_real_rows +
                self.shared_capacity - self.shared_real_rows)

    def multiplicity_histogram(self) -> dict[int, int]:
        counts = Counter(v for v in self.per_expert_reads.values() if v > 0)
        return dict(sorted(counts.items()))


def _bytes_for(layout: MoeLayout, routed_reads: int,
               shared_reads: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    rw = layout.matrices(shared=False)
    sw = layout.matrices(shared=True)
    return (
        tuple(routed_reads * x.logical_read for x in rw),
        tuple(shared_reads * x.logical_read for x in sw),
    )


def model_dispatch(layout: MoeLayout, routing: Routing, mode: str,
                   variant: DedupVariant | None = None, allow_split: bool = False,
                   policy: str = "nt") -> DispatchWork:
    m = routing.m
    if allow_split:
        raise ValueError("bench-only shared_split is modeled separately")
    if mode == "grouped":
        if layout.topk != 6:
            raise ValueError("grouped path only used for topk=6 target MoE")
        spans = Counter(e for ids in routing.rows for e in ids)
        row_tile = expert_rows(m, layout.experts)
        per_expert_reads = {e: ceil_div(count, row_tile) for e, count in spans.items()}
        routed_reads = sum(per_expert_reads.values())
        shared_reads = ceil_div(m, 64)
        routed_real = 6 * m
        routed_cap = routed_reads * row_tile
        shared_real = m
        shared_cap = shared_reads * 64
        rb, sb = _bytes_for(layout, routed_reads, shared_reads)
        return DispatchWork("grouped", f"Rows{row_tile}", m, 6, len(spans), routed_reads,
                            shared_reads, per_expert_reads, dict(spans), routed_real,
                            routed_cap, shared_real, shared_cap, rb, sb)
    if mode == "dedup":
        if variant is None:
            variant = dedup_variant(m, layout.topk, layout.native_shared, allow_split, policy)
        spans = Counter(e for ids in routing.rows for e in ids)
        per_expert_reads = {e: 1 for e in spans}
        routed_reads = len(spans)
        native = layout.native_shared
        shared_reads = ceil_div(m, variant.M) if native else 1
        routed_real = layout.topk * m
        routed_cap = routed_real
        shared_real = m
        shared_cap = shared_reads * variant.M if native else m
        rb, sb = _bytes_for(layout, routed_reads, shared_reads)
        return DispatchWork("dedup", variant.label, m, layout.topk, len(spans), routed_reads,
                            shared_reads, per_expert_reads, dict(spans), routed_real,
                            routed_cap, shared_real, shared_cap, rb, sb)
    if mode == "m1_persistent":
        if m != 1 or layout.topk != 6:
            raise ValueError("M1 persistent path is target topk=6, one row")
        ids = routing.rows[0]
        per_expert = {e: 1 for e in ids}
        rb, sb = _bytes_for(layout, 6, 1)
        return DispatchWork("m1_persistent", "persistent_fast", 1, 6, len(per_expert), 6, 1,
                            per_expert, {e: 1 for e in ids}, 6, 6, 1, 1, rb, sb)
    if mode == "persistent_strict":
        counts = Counter(e for ids in routing.rows for e in ids)
        routed_real = layout.topk * m
        rb, sb = _bytes_for(layout, routed_real, m)
        return DispatchWork("persistent_strict", "cooperative", m, layout.topk, len(counts),
                            routed_real, m, dict(counts), dict(counts), routed_real,
                            routed_real, m, m, rb, sb)
    raise ValueError(f"unknown dispatch mode {mode}")


@dataclass(frozen=True)
class FfnCall:
    mode: str
    rows: int


def projection_slice_tile(original: int, offset: int, begin: int,
                          width: int = K_DEDUP_CHUNK) -> tuple[int, int]:
    # runtime_internal.hpp ProjectionSlice::tile.
    pos = offset + begin
    block = pos // width * width
    if original <= block:
        raise ValueError("slice tile outside original")
    return min(width, original - block), pos % width


def plan_ffn_calls(rows: int, slice_original: int | None = None, slice_offset: int = 0,
                   grouped_min: int = K_GROUPED_MIN_DEFAULT) -> list[FfnCall]:
    """Mirror do_ffn selection (forward.cpp:1530,1570-1580)."""
    if rows <= 0:
        return []
    if slice_original is None:
        slice_original = rows
    if slice_original >= grouped_min:
        return [FfnCall("grouped", min(K_GROUPED_CHUNK, rows - r0))
                for r0 in range(0, rows, K_GROUPED_CHUNK)]
    calls: list[FfnCall] = []
    r0 = 0
    while r0 < rows:
        tile_orig, tile_off = projection_slice_tile(slice_original, slice_offset, r0)
        cnt = min(tile_orig - tile_off, rows - r0)
        if cnt <= 0:
            raise ValueError("empty tile in dedup loop")
        calls.append(FfnCall("dedup" if tile_orig > 1 else "m1_persistent", cnt))
        r0 += cnt
    return calls


def ffn_layer_work(layout: MoeLayout, routing: Routing, slice_original: int | None = None,
                   slice_offset: int = 0, grouped_min: int = K_GROUPED_MIN_DEFAULT,
                   allow_split: bool = False, policy: str = "nt") -> list[DispatchWork]:
    calls = plan_ffn_calls(routing.m, slice_original, slice_offset, grouped_min)
    out: list[DispatchWork] = []
    pos = 0
    for call in calls:
        sub = Routing(routing.rows[pos:pos + call.rows])
        out.append(model_dispatch(layout, sub, call.mode, allow_split=allow_split, policy=policy))
        pos += call.rows
    if pos != routing.m:
        raise ValueError("dispatch plan did not cover rows")
    return out


def total_logical_bytes(works: Iterable[DispatchWork]) -> int:
    return sum(w.logical_bytes for w in works)


def bench_split_shared_projection_reads(m: int, topk: int = K_TOPK) -> tuple[int, int, int]:
    """Bench-only hm::bench::dedup(split_k=true) shared W1/W3 vs W2 reads.

    With Split (M=3 for m>=9), shared_split reads W1/W3 once per M-row tile
    across two K-disjoint parts; W2 is left to dedup_shared_long entry 0.
    Runtime never sets allow_split.
    """
    variant = dedup_variant(m, topk, native=False, allow_split=True)
    if not variant.Split:
        return (1, 1, 1)
    tiles = ceil_div(m, variant.M)
    return (tiles, tiles, 1)


def per_commit_bytes(total_bytes: int, committed_tokens: int) -> Fraction:
    if committed_tokens <= 0:
        raise ValueError("committed_tokens must be positive")
    return Fraction(total_bytes, committed_tokens)


@dataclass(frozen=True)
class VerifyAttribution:
    active_rows: int
    valid_rows: int
    committed_tokens: int
    active_bytes: int
    accepted_counterfactual_bytes: int

    @property
    def active_per_commit(self) -> Fraction | None:
        if self.committed_tokens <= 0:
            return None
        return per_commit_bytes(self.active_bytes, self.committed_tokens)

    @property
    def accepted_counterfactual_per_commit(self) -> Fraction | None:
        if self.committed_tokens <= 0:
            return None
        return per_commit_bytes(self.accepted_counterfactual_bytes, self.committed_tokens)


def verify_prefix_attribution(layout: MoeLayout,
                              layer_routings: Sequence[Routing],
                              emitted_tokens: int) -> VerifyAttribution:
    """Single-stream speculative verification accounting.

    Active work is for all V rows. The accepted-only counterfactual re-dispatches
    only the first spec_valid_rows(V, emitted) rows from scratch. It is a lower
    bound model, not a decomposition of the actual reads.
    """
    if not layer_routings:
        raise ValueError("need at least one layer")
    active_rows = layer_routings[0].m
    if any(r.m != active_rows for r in layer_routings):
        raise ValueError("all layers need the same verify row count")
    valid_rows = emitted_tokens if emitted_tokens > 0 else 1
    valid_rows = min(active_rows, valid_rows)
    active_bytes = 0
    accepted_bytes = 0
    for routing in layer_routings:
        active_bytes += total_logical_bytes(
            ffn_layer_work(layout, routing, slice_original=active_rows))
        accepted_routing = Routing(routing.rows[:valid_rows])
        accepted_bytes += total_logical_bytes(
            ffn_layer_work(layout, accepted_routing, slice_original=valid_rows))
    return VerifyAttribution(active_rows, valid_rows, emitted_tokens, active_bytes,
                             accepted_bytes)


def yoco_spans(layer: int, base: int, count: int, p0: int, endpoints: Sequence[int],
               candidate_layer: int = K_CANDIDATE_LAYER,
               window: int = K_WINDOW) -> list[tuple[int, int, bool]]:
    """Mirror YocoPlan::spans (schedule.cpp:67) for one layer/batch."""
    if not endpoints or layer <= candidate_layer:
        return [(base, count, False)]

    def begin(endpoint: int) -> int:
        distance = (K_LAYERS - layer) * window
        page = endpoint // window * window
        return page - distance if page > distance else 0

    parts: list[tuple[int, int, bool]] = []

    def add(first: int, stop: int, kv_only: bool) -> None:
        if stop <= first:
            return
        if parts:
            last_first, last_count, last_kv = parts[-1]
            if last_first + last_count >= first and last_kv == kv_only:
                parts[-1] = (last_first, max(last_count, stop - last_first), kv_only)
                return
        parts.append((first, stop - first, kv_only))

    cursor = p0 + base
    last = cursor + count
    for endpoint in sorted(endpoints):
        if cursor >= last:
            break
        end = min(last, endpoint)
        if end <= cursor:
            continue
        full = begin(endpoint)
        window_start = full - (window - 1) if full else 0
        if cursor < full:
            add(max(cursor, window_start) - p0, min(full, end) - p0, True)
        add(max(cursor, full) - p0, end - p0, False)
        cursor = end
    return parts


# --------------------------------------------------------------------------
# Cumulative ledger / graph replay simulation (nonblocking snapshot model)
# --------------------------------------------------------------------------

@dataclass
class CumulativeLedger:
    scalar: Counter = field(default_factory=Counter)
    expert_reads: Counter = field(default_factory=Counter)
    expert_real_rows: Counter = field(default_factory=Counter)

    def add(self, role: str, layer: int, phase: str, work: DispatchWork) -> None:
        key = (role, layer, phase)
        self.scalar[key + ("routed_reads",)] += work.routed_reads
        self.scalar[key + ("shared_reads",)] += work.shared_reads
        self.scalar[key + ("logical_bytes",)] += work.logical_bytes
        self.scalar[key + ("real_rows",)] += work.routed_real_rows + work.shared_real_rows
        self.scalar[key + ("capacity",)] += work.routed_capacity + work.shared_capacity
        self.scalar[key + ("padded",)] += work.padded_row_slots
        for expert, reads in work.per_expert_reads.items():
            self.expert_reads[(role, layer, expert)] += reads
        for expert, rows in work.per_expert_real_rows.items():
            self.expert_real_rows[(role, layer, expert)] += rows

    def snapshot(self) -> tuple[dict, dict, dict]:
        return dict(self.scalar), dict(self.expert_reads), dict(self.expert_real_rows)


def ledger_delta(after: tuple[Mapping, Mapping, Mapping],
                 before: tuple[Mapping, Mapping, Mapping]) -> tuple[Counter, Counter, Counter]:
    scalar = Counter(after[0])
    scalar.subtract(before[0])
    reads = Counter(after[1])
    reads.subtract(before[1])
    rows = Counter(after[2])
    rows.subtract(before[2])
    return +scalar, +reads, +rows


def step_distribution(reads_delta: Mapping[tuple[str, int, int], int],
                      role: str) -> dict[int, int]:
    counts = [v for (r, _layer, _expert), v in reads_delta.items()
              if r == role and v > 0]
    return dict(sorted(Counter(counts).items()))


@dataclass
class GraphMoE:
    """A captured MoE node. Capture stores only fixed constants; replay runs."""
    ledger: CumulativeLedger
    role: str
    layer: int
    phase: str
    layout: MoeLayout
    rows: int
    slice_original: int
    captured: bool = False
    stale_work: DispatchWork | None = None

    def capture(self, capture_routing: Routing | None = None) -> None:
        self.captured = True
        # A host-side/stale-schedule negative control records capture-time work.
        if capture_routing is not None:
            self.stale_work = ffn_layer_work(self.layout, capture_routing,
                                             slice_original=self.slice_original)[0]

    def replay(self, routing: Routing) -> DispatchWork:
        if not self.captured:
            raise RuntimeError("replay before capture")
        if routing.m != self.rows:
            raise ValueError("graph row shape mismatch")
        work = ffn_layer_work(self.layout, routing,
                              slice_original=self.slice_original)[0]
        self.ledger.add(self.role, self.layer, self.phase, work)
        return work

    def replay_stale(self) -> DispatchWork:
        if not self.captured or self.stale_work is None:
            raise RuntimeError("not captured with stale model")
        self.ledger.add(self.role, self.layer, self.phase, self.stale_work)
        return self.stale_work


class BoundarySnapshots:
    """Async boundary copies consumed only after an existing host sync."""
    def __init__(self, ledger: CumulativeLedger):
        self.ledger = ledger
        self.pending: list[tuple[dict, dict, dict]] = []
        self.completed: list[tuple[dict, dict, dict]] = []

    def enqueue_copy(self) -> None:
        self.pending.append(self.ledger.snapshot())

    def existing_sync(self) -> list[tuple[dict, dict, dict]]:
        drained, self.pending = self.pending, []
        self.completed.extend(drained)
        return drained


# --------------------------------------------------------------------------
# Privacy-bounded public summary
# --------------------------------------------------------------------------

def public_summary(work: DispatchWork, committed_tokens: int | None = None) -> dict:
    summary = {
        "mode": work.mode,
        "variant": work.variant,
        "rows": work.rows,
        "topk": work.topk,
        "routed_expert_reads": work.routed_reads,
        "shared_expert_reads": work.shared_reads,
        "distinct_routed_experts": work.distinct_experts,
        "multiplicity_histogram": {str(k): v for k, v in work.multiplicity_histogram().items()},
        "routed_real_rows": work.routed_real_rows,
        "routed_row_capacity": work.routed_capacity,
        "shared_real_rows": work.shared_real_rows,
        "shared_row_capacity": work.shared_capacity,
        "padded_row_slots": work.padded_row_slots,
        "logical_bytes": work.logical_bytes,
        "logical_bytes_by_projection": {
            "w1": work.routed_bytes_by_proj[0] + work.shared_bytes_by_proj[0],
            "w3": work.routed_bytes_by_proj[1] + work.shared_bytes_by_proj[1],
            "w2": work.routed_bytes_by_proj[2] + work.shared_bytes_by_proj[2],
        },
    }
    if committed_tokens is not None:
        ratio = per_commit_bytes(work.logical_bytes, committed_tokens)
        summary["per_commit_logical_bytes"] = {
            "numerator": ratio.numerator,
            "denominator": ratio.denominator,
        }
    return summary
