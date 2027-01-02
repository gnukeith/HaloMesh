#!/usr/bin/env python3
"""E06 placement model: shard records, cost model, peak-memory model.

Mechanisms considered: layer pipeline, whole-expert assignment, aligned ragged
tensor-parallel shards, and replicated components.  Every candidate placement
is emitted as explicit per-tensor shards plus per-block state ownership so an
independent verifier (e06_verify.py) can check it byte for byte.

Nothing here measures hardware.  Costs are bytes per decode step, bytes per
directed link per token, and sequential message counts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from e06_inventory import GIB, Block, Inventory, RowModel, block_state


@dataclass
class Cfg:
    ranks: int = 3
    budget_bytes: int = 128 * GIB          # per rank, before reserves
    sessions: int = 8
    ctx: int = 409600
    draft: int = 3                          # MTP depth
    align_bytes: int = 256                  # shard buffer alignment
    expert_row_align: int = 128             # CuTe MXFP4 scale storage rows
    expert_block_align: int = 128           # CuTe: (K/32) % 4 == 0  => K % 128 == 0
    max_batched_tokens: int = 8192          # prefill chunk driving activation scratch
    residual_elem_bytes: int = 2            # wide-residual stream element width
    gather_workspace_tokens: int = 8192     # sparse-MQA bf16 gather workspace rows
    row_model: str = "fp8_f32scale128"


# Tensors that are resident but not streamed on a text-only decode step: the
# embedding table is row-gathered (a few rows per token) and the vision tower
# only runs on image tokens.
def not_read_each_step(name: str) -> bool:
    return (name == "tok_embeddings.weight"
            or name.startswith(("vision", "patch_merger", "pre_mm_projector",
                                "vision_language_adapter")))


@dataclass(frozen=True)
class Shard:
    """One contiguous slice of one checkpoint tensor on one rank.

    axis == -1 means the whole tensor.  Otherwise [lo, hi) is an absolute
    index range along `axis`; `group`/`group_len` identify the finite-order
    unit (a Householder slot) the slice belongs to.
    """

    tensor: str
    rank: int
    axis: int
    lo: int
    hi: int
    shape: tuple[int, ...]
    nbytes: int
    group: int = 0
    group_len: int = 0


@dataclass
class Placement:
    name: str
    ranks: int
    shards: list[Shard]
    block_owner: dict[int, set[int]]     # block index -> ranks holding its state rows
    mtp_owner: set[int]
    stream_owner: dict[int, set[int]]    # residual stream id -> ranks
    scratch: dict[int, int]
    links: dict[tuple[int, int], int]    # directed link -> bytes per token
    serial_hops: int
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def ragged_split(n: int, parts: int, align: int) -> list[int]:
    """Split n into `parts` pieces, each a multiple of `align`, as equal as
    possible.  Raises when the dimension cannot be split legally."""
    if n % align:
        raise ValueError(f"{n} is not a multiple of align {align}")
    units = n // align
    if units < parts:
        raise ValueError(f"{n} yields {units} align units, fewer than {parts} ranks")
    base, extra = divmod(units, parts)
    sizes = [(base + (1 if i < extra else 0)) * align for i in range(parts)]
    assert sum(sizes) == n
    return sizes


def pad(n: int, align: int) -> int:
    return (n + align - 1) // align * align


def expected_distinct(n_experts: int, draws: int) -> float:
    """Expected distinct experts touched by `draws` uniform draws."""
    return n_experts * (1.0 - (1.0 - 1.0 / n_experts) ** draws)


def is_expert(t: str) -> bool:
    return ".experts." in t and "shared_experts" not in t


def is_shared(t: str) -> bool:
    return ".shared_experts." in t


def expert_id(t: str) -> int:
    return int(t.split(".experts.")[1].split(".")[0])


def block_of_tensor(inv: Inventory, name: str):
    if name.startswith("mtp_layers."):
        return inv.mtp_block
    if not name.startswith("layers."):
        return None
    return inv.blocks[inv.block_of[int(name.split(".")[1])]]


def per_expert_bytes(inv: Inventory, block: Block) -> int:
    ids = [expert_id(t.name) for t in block.tensors if is_expert(t.name)]
    if not ids:
        return 0
    e = min(ids)
    return sum(x.nbytes for x in block.tensors
               if is_expert(x.name) and expert_id(x.name) == e)


def n_experts(block: Block) -> int:
    return sum(1 for t in block.tensors
               if is_expert(t.name) and t.name.endswith(".w1.weight"))


def head_groups(inv: Inventory, block: Block, t) -> tuple[int, int, int] | None:
    """(axis, householder slots, extent per head) for a head-sharded tensor,
    or None when the tensor is not head-sharded.  Verified against the shape."""
    p = inv.params
    rel = t.name.split(".", 2)[2] if t.name.startswith("layers.") else \
        t.name.split(".", 2)[2]
    if block.mixer == "gdp":
        g = p["gdp"]
        n_hh, kd, vd = g["num_householder"], g["qk_head_dim"], g["v_head_dim"]
        table = {
            "attention.wq.weight": (0, 1, kd),
            "attention.wk.weight": (0, n_hh, kd),
            "attention.wv.weight": (0, n_hh, vd),
            "attention.wo_gate.weight": (0, 1, vd),
            "attention.w_beta.weight": (0, n_hh, 1),
            "attention.w_decay.weight": (0, 1, 1),
            "attention.q_conv1d.weight": (0, 1, kd),
            "attention.k_conv1d.weight": (0, n_hh, kd),
            "attention.v_conv1d.weight": (0, n_hh, vd),
            "attention.o_norm.weight": (0, 1, vd),
            "attention.decay.A_log": (0, 1, 1),
            "attention.decay.dt_bias": (0, 1, 1),
            "attention.wo.weight": (1, 1, vd),
        }
        spec = table.get(rel)
        heads = g["n_qk_heads"]
    else:
        hd = p["head_dim"]
        table = {"attention.wq.weight": (0, 1, hd), "attention.wo.weight": (1, 1, hd)}
        spec = table.get(rel)
        heads = p["n_heads"]
    if spec is None:
        return None
    axis, slots, per_head = spec
    if t.shape[axis] != slots * heads * per_head:
        raise ValueError(f"{t.name}: shape {t.shape} does not match "
                         f"{slots} slots x {heads} heads x {per_head}")
    return axis, slots, per_head


# ---------------------------------------------------------------------------
# Cost model (bytes per decode step; no hardware numbers)
# ---------------------------------------------------------------------------


@dataclass
class Cost:
    per_rank: dict[int, int]
    detail: dict[int, dict[str, int]]
    total: int
    max_rank: int
    floor: int


def _row(inv: Inventory, cfg: Cfg) -> RowModel:
    from e06_inventory import ROW_MODELS
    return ROW_MODELS[cfg.row_model]


def step_cost(inv: Inventory, pl: Placement, cfg: Cfg) -> Cost:
    rm = _row(inv, cfg)
    p = inv.params
    topk = p["moe"]["num_experts_per_tok"]
    detail = {r: {"trunk": 0, "experts": 0, "indexer": 0, "kv": 0, "gdp": 0}
              for r in range(pl.ranks)}
    # Trunk bytes and owned-expert counts, indexed by (block, rank).  Weight
    # ownership is read from the shards, state ownership from block_owner, so
    # layouts that split the two (expert parallel) are costed correctly.
    trunk: dict[tuple[int, int], int] = {}
    owned_w1: dict[tuple[int, int], int] = {}
    for s in pl.shards:
        b = block_of_tensor(inv, s.tensor)
        if b is None:                        # globals: lm head, norms, MTP glue
            if not not_read_each_step(s.tensor):
                detail[s.rank]["trunk"] += s.nbytes
            continue
        key = (id(b), s.rank)
        if is_expert(s.tensor):
            if s.tensor.endswith(".w1.weight"):
                owned_w1[key] = owned_w1.get(key, 0) + 1
        elif not not_read_each_step(s.tensor):
            trunk[key] = trunk.get(key, 0) + s.nbytes

    for b in inv.blocks + [inv.mtp_block]:
        owners = pl.mtp_owner if b.is_mtp else pl.block_owner[b.index]
        toks = cfg.sessions * (cfg.draft if b.is_mtp else 1)
        draws = toks * topk
        st = block_state(inv, b, rm)
        pe = per_expert_bytes(inv, b)
        ne = n_experts(b)
        for r in range(pl.ranks):
            detail[r]["trunk"] += trunk.get((id(b), r), 0)
            owned = owned_w1.get((id(b), r), 0)
            if owned and ne:
                touched = (expected_distinct(ne, draws) if owned == ne
                           else owned * (1.0 - (1.0 - 1.0 / ne) ** draws))
                detail[r]["experts"] += int(touched * pe)
        for r in owners:
            if b.mixer == "mqa":
                detail[r]["indexer"] += toks * cfg.ctx * st.indexer_row
                detail[r]["kv"] += toks * p["dsa"]["topk"] * st.kv_row
            else:
                detail[r]["gdp"] += toks * (st.ssm_row + st.conv_row)

    per_rank = {r: sum(detail[r].values()) for r in range(pl.ranks)}
    total = sum(per_rank.values())
    return Cost(per_rank, detail, total,
                max(per_rank, key=per_rank.get), total // pl.ranks)


# ---------------------------------------------------------------------------
# Peak memory
# ---------------------------------------------------------------------------


@dataclass
class Memory:
    static: dict[int, int]
    peak: dict[int, int]
    parts: dict[int, dict[str, int]]


def peak_memory(inv: Inventory, pl: Placement, cfg: Cfg) -> Memory:
    rm = _row(inv, cfg)
    parts = {r: {"weights": 0, "padding": 0, "kv": 0, "indexer": 0, "gdp": 0,
                 "scratch": 0} for r in range(pl.ranks)}
    for s in pl.shards:
        parts[s.rank]["weights"] += s.nbytes
        parts[s.rank]["padding"] += pad(s.nbytes, cfg.align_bytes) - s.nbytes
    tokens = cfg.sessions * cfg.ctx
    slots = cfg.sessions * (1 + cfg.draft)
    for b in inv.blocks + [inv.mtp_block]:
        owners = pl.mtp_owner if b.is_mtp else pl.block_owner[b.index]
        st = block_state(inv, b, rm)
        for r in owners:
            parts[r]["kv"] += st.kv_row * tokens
            parts[r]["indexer"] += st.indexer_row * tokens
            parts[r]["gdp"] += (st.ssm_row + st.conv_row) * slots
    for r in range(pl.ranks):
        parts[r]["scratch"] = pl.scratch.get(r, 0)
    static = {r: sum(v for k, v in parts[r].items() if k != "scratch")
              for r in range(pl.ranks)}
    peak = {r: sum(parts[r].values()) for r in range(pl.ranks)}
    return Memory(static, peak, parts)


def activation_scratch(inv: Inventory, cfg: Cfg, blocks: list[Block]) -> int:
    """Transient buffers for one prefill chunk on one stage (no state, no weights)."""
    p = inv.params
    n = cfg.max_batched_tokens
    e = cfg.residual_elem_bytes
    dim = p["dim"]
    nres = p["residual"]["wide_residual"]["num_residuals"]
    total = nres * dim * e * n                        # wide-residual streams
    total += dim * e * n                              # hidden state
    total += p["moe"]["expert_latent_dim"] * e * n    # latent shortcut
    total += (p["moe"]["expert_hidden_dim"] * e * n    # expert intermediate
              * p["moe"]["num_experts_per_tok"])
    if any(b.mixer == "mqa" for b in blocks):
        total += (p["dsa"]["topk"] * p["head_dim"] * e
                  * cfg.gather_workspace_tokens)       # sparse gather
    return total


def floor_bytes(inv: Inventory, cfg: Cfg) -> dict[str, int]:
    """Placement-independent per-step bytes: what any layout must move at least
    once, with no component replicated.  max_rank >= floor_bytes/ranks always."""
    rm = _row(inv, cfg)
    p = inv.params
    topk = p["moe"]["num_experts_per_tok"]
    out = {"trunk": 0, "experts": 0, "indexer": 0, "kv": 0, "gdp": 0}
    for b in inv.blocks + [inv.mtp_block]:
        toks = cfg.sessions * (cfg.draft if b.is_mtp else 1)
        draws = toks * topk
        out["trunk"] += sum(t.nbytes for t in b.tensors
                            if not is_expert(t.name) and not is_shared(t.name)
                            and not not_read_each_step(t.name))
        out["trunk"] += sum(t.nbytes for t in b.tensors if is_shared(t.name))
        ne = n_experts(b)
        if ne:
            out["experts"] += int(expected_distinct(ne, draws)
                                  * per_expert_bytes(inv, b))
        st = block_state(inv, b, rm)
        if b.mixer == "mqa":
            out["indexer"] += toks * cfg.ctx * st.indexer_row
            out["kv"] += toks * p["dsa"]["topk"] * st.kv_row
        else:
            out["gdp"] += toks * (st.ssm_row + st.conv_row)
    out["trunk"] += sum(t.nbytes for n, t in inv.globals_.items()
                        if not not_read_each_step(n))
    out["total"] = sum(out.values())
    return out
# ---------------------------------------------------------------------------
# Fast per-block aggregates (used by the exhaustive cut search)
# ---------------------------------------------------------------------------


@dataclass
class BlockCost:
    step: dict[str, int]
    weight: int
    state: int


def block_cost_table(inv: Inventory, cfg: Cfg) -> dict[int, BlockCost]:
    """Whole-block aggregates, keyed by block index (len(blocks) for the MTP
    block).  A pipeline stage's cost is a sum of these, so the cut search does
    not need to materialise 77k shards per candidate."""
    rm = _row(inv, cfg)
    p = inv.params
    topk = p["moe"]["num_experts_per_tok"]
    tokens = cfg.sessions * cfg.ctx
    slots = cfg.sessions * (1 + cfg.draft)
    table: dict[int, BlockCost] = {}
    for b in inv.blocks + [inv.mtp_block]:
        toks = cfg.sessions * (cfg.draft if b.is_mtp else 1)
        draws = toks * topk
        st = block_state(inv, b, rm)
        step = {
            "trunk": sum(t.nbytes for t in b.tensors
                         if not is_expert(t.name) and not not_read_each_step(t.name)),
            "experts": int(expected_distinct(n_experts(b), draws)
                           * per_expert_bytes(inv, b)) if n_experts(b) else 0,
            "indexer": toks * cfg.ctx * st.indexer_row if b.mixer == "mqa" else 0,
            "kv": toks * p["dsa"]["topk"] * st.kv_row if b.mixer == "mqa" else 0,
            "gdp": 0 if b.mixer == "mqa" else toks * (st.ssm_row + st.conv_row),
        }
        state = (st.kv_row + st.indexer_row) * tokens + (st.ssm_row + st.conv_row) * slots
        table[b.index] = BlockCost(step, b.nbytes, state)
    return table


def pipeline_eval(inv: Inventory, cfg: Cfg, cuts: list[int], mtp_rank: int,
                  table: dict[int, BlockCost]) -> tuple[dict[int, int], dict[int, int]]:
    """(step bytes per rank, peak bytes per rank) for a pipeline cut, without
    building shards.  Matches step_cost/peak_memory for whole-block pipelines."""
    R = cfg.ranks
    stage = []
    for b in range(len(inv.blocks)):
        s = 0
        for c in cuts:
            if b > c:
                s += 1
        stage.append(min(s, R - 1))
    step = {r: 0 for r in range(R)}
    peak = {r: 0 for r in range(R)}
    for b in inv.blocks:
        r = stage[b.index]
        step[r] += sum(table[b.index].step.values())
        peak[r] += table[b.index].weight + table[b.index].state
    mtp = table[len(inv.blocks)]
    step[mtp_rank] += sum(mtp.step.values())
    peak[mtp_rank] += mtp.weight + mtp.state
    for name, t in inv.globals_.items():
        if name == "tok_embeddings.weight":
            peak[0] += t.nbytes
            if mtp_rank != 0:
                peak[mtp_rank] += t.nbytes
            continue
        owner = R - 1 if name in ("output.weight", "norm.weight",
                                  "wide_residual_readout.read_logit") else mtp_rank
        peak[owner] += t.nbytes
        if not not_read_each_step(name):
            step[owner] += t.nbytes
    peak[0] += sum(t.nbytes for t in inv.vision.values())
    p = inv.params
    base = activation_scratch(inv, cfg, [])
    gather = activation_scratch(inv, cfg, [inv.mtp_block]) - base
    for r in range(R):
        has_mqa = any(b.mixer == "mqa" for b in inv.blocks if stage[b.index] == r)
        peak[r] += base + (gather if has_mqa or r == mtp_rank else 0)
    return step, peak
