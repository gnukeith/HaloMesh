"""ma13_binding -- the missing link: frozen proposal trie + target-only draw
verifier bound to V's real step interfaces.

Nothing here is V code. Every interface is modelled from the cited V source and
driven by a deterministic synthetic target whose law is a function of the
tokens a row is allowed to attend, so a mask error is a token inequality.

Prototype shape ("small real shape first"):
  VOCAB 64, WINDOW 8, PAGE_TOKENS 8 (== WINDOW, as V static_asserts), CTX_MAX 64,
  R = 8 target rows = root + 7 proposal nodes, width 2, depth 3.
"""
import math
from dataclasses import dataclass, field

from ma13_vprim import (M64, Rng, filtered_rng, row_key_lossless_q, sample_logits,
                        build_distribution, sample_distribution, spec_valid_rows,
                        journal_restore_count, SpecPages, eng_hist_step,
                        eng_hist_rollback, UINT32_MAX, HWINDOW_BYTES, KVOCAB,
                        KSPEC_MAX_DRAFTS, mix64_spec)

# ------------------------------------------------------------------- shape
VOCAB = 64
WINDOW = 8
PAGE_TOKENS = 8
CTX_MAX = 4096
PAGE_SLOTS = CTX_MAX // PAGE_TOKENS
SUPPORT = 12          # tokens inside the hot set of the synthetic law
PEAK = 10.0           # max support logit; keeps hot_cut = maxv-18 above FLOOR
FLOOR = -40.0         # non-support logit
SALT_TARGET = 0x7A11E7C0DE5EED01
SALT_DRAFT_A = 0x7A11E7C0DE5EED01   # "aligned": drafter == target law
SALT_DRAFT_B = 0x1234567890ABCDEF   # "miscal": unrelated drafter


# ------------------------------------------------------------- target law
def _fold(ctx, salt):
    h = salt & M64
    for t in ctx:
        h = mix64_spec(h ^ ((t + 1) * 0x100000001B3 & M64))
    return h


def law_logits(ctx, salt, support=SUPPORT, peak=PEAK, exclude=()):
    """Deterministic logits over VOCAB from the attended token tuple."""
    h = _fold(ctx, salt)
    cand = sorted((mix64_spec(h ^ (0xA5A50000 + i)), i) for i in range(VOCAB))
    picked = [(s, i) for (s, i) in cand if i not in exclude][:support]
    logits = [FLOOR] * VOCAB
    for rank, (_, tid) in enumerate(picked):
        u = (mix64_spec(h ^ (0x5A5A0000 + rank)) >> 11) * 2.0 ** -53
        logits[tid] = peak * u
    return logits


def support_of(ctx, salt, support=SUPPORT):
    h = _fold(ctx, salt)
    cand = sorted((mix64_spec(h ^ (0xA5A50000 + i)), i) for i in range(VOCAB))
    return [i for (_, i) in cand[:support]]


def kv_payload(pos, toks):
    h = mix64_spec(0x243F6A8885A308D3 ^ pos)
    for t in toks:
        h = mix64_spec(h ^ (t + 1))
    return h


# ------------------------------------------------------------------ state
@dataclass
class SampleParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 8
    seed: int = 0xC0FFEE1234567
    max_tokens: int = 0
    eos_token_id: int = 0


class TokenHistory:
    """runtime_internal.hpp:469-485, reduced to the fields this study needs."""

    def __init__(self):
        self.tokens = []

    def append(self, token):
        self.tokens.append(token)

    def clone(self):
        h = TokenHistory()
        h.tokens = list(self.tokens)
        return h


class Pages:
    """Physical page pool. s.pages is the per-sequence logical->physical table."""

    def __init__(self, slots=PAGE_SLOTS):
        self.free = list(range(slots - 1, -1, -1))
        self.allocated = set()

    def acquire(self):
        phys = self.free.pop()
        self.allocated.add(phys)
        return phys

    def release(self, phys):
        self.allocated.discard(phys)
        self.free.append(phys)

    def clone(self):
        p = Pages(0)
        p.free = list(self.free)
        p.allocated = set(self.allocated)
        return p


@dataclass
class Seq:
    seq_id: int = 1
    slot: int = 0
    emitted: int = 0
    processed: int = 0
    finished: bool = False
    sp: SampleParams = field(default_factory=SampleParams)
    history: TokenHistory = field(default_factory=TokenHistory)
    input_tokens: list = field(default_factory=list)   # token at absolute position
    ring: list = field(default_factory=lambda: [None] * WINDOW)  # (pos, token, payload)
    pages: list = field(default_factory=lambda: [UINT32_MAX] * PAGE_SLOTS)
    eng_hist: list = field(default_factory=lambda: [-1, -1, -1])
    ring_faults: int = 0

    def clone(self):
        s = Seq(seq_id=self.seq_id, slot=self.slot, emitted=self.emitted,
                processed=self.processed, finished=self.finished, sp=self.sp)
        s.history = self.history.clone()
        s.input_tokens = list(self.input_tokens)
        s.ring = list(self.ring)
        s.pages = list(self.pages)
        s.eng_hist = list(self.eng_hist)
        s.ring_faults = self.ring_faults
        return s

    def anchor(self):
        # The token the row at position `processed` consumes. V re-feeds the
        # last token, so input_tokens[processed] is that anchor and the list is
        # one entry longer than `processed`.
        return self.input_tokens[self.processed]

    def window_tokens(self, p0):
        """Attended history for a row at position p0: recent WINDOW-1 positions
        from the ring (as V does, runtime_ops.hip:1236) and older ones from the
        page-backed token list."""
        toks = []
        lo = max(0, p0 - WINDOW + 1)
        for q in range(0, lo):
            toks.append(self.input_tokens[q])
        for q in range(lo, p0):
            e = self.ring[q % WINDOW]
            if e is None:
                self.ring_faults += 1
                toks.append(self.input_tokens[q] if q < len(self.input_tokens) else 0)
            else:
                if e[0] != q:
                    self.ring_faults += 1
                toks.append(e[1])     # the ring is authoritative, as in V
        return toks


def new_seq(prompt, seq_id=1, sp=None):
    s = Seq(seq_id=seq_id, sp=sp or SampleParams())
    s.input_tokens = list(prompt) + [prompt[-1]]   # position P re-feeds P-1
    s.processed = len(prompt)
    for q, t in enumerate(prompt):
        s.ring[q % WINDOW] = (q, t, kv_payload(q, tuple(prompt[: q + 1])))
    return s


# ------------------------------------------------------------------- trie
@dataclass
class Node:
    token: int
    parent: int          # row index, -1 for the root
    depth: int
    row: int
    children: list = field(default_factory=list)   # row indices, token-sorted


@dataclass
class Trie:
    nodes: list
    child_by_token: list   # per row: {token: child_row}
    shape: tuple
    drafter_contexts: int = 0

    def digest(self):
        h = 0x9E3779B97F4A7C15
        for n in self.nodes:
            h = mix64_spec(h ^ (n.row + 1))
            h = mix64_spec(h ^ ((n.parent + 2) * 0x100000001B3 & M64))
            h = mix64_spec(h ^ (n.token + 1))
            h = mix64_spec(h ^ (n.depth + 1))
        return h


def build_trie(ctx_tokens, anchor, drafter, width, max_depth, budget, row_order="bfs"):
    """Frozen proposal trie. Pure function of the causal history and the
    drafter; no target output is visible here."""
    root = Node(token=anchor, parent=-1, depth=0, row=0)
    nodes = [root]
    frontier = [0]
    contexts = 0
    while frontier and len(nodes) < budget:
        nxt = []
        for r in frontier:
            if len(nodes) >= budget:
                break
            node = nodes[r]
            if node.depth >= max_depth:
                continue
            path = []
            cur = r
            while cur >= 0:
                path.append(nodes[cur].token)
                cur = nodes[cur].parent
            path.reverse()
            logits = drafter(tuple(ctx_tokens) + tuple(path))
            contexts += 1
            order = sorted(range(VOCAB), key=lambda i: (-logits[i], i))
            kids = sorted(order[:width])
            for tok in kids:
                if len(nodes) >= budget:
                    break
                child = Node(token=tok, parent=r, depth=node.depth + 1, row=len(nodes))
                nodes.append(child)
                node.children.append(child.row)
                nxt.append(child.row)
        frontier = nxt
    if row_order == "dfs":
        order = []
        stack = [0]
        while stack:
            r = stack.pop()
            order.append(r)
            for c in reversed(nodes[r].children):
                stack.append(c)
        remap = {old: new for new, old in enumerate(order)}
        nodes = [Node(token=nodes[o].token, parent=remap[nodes[o].parent] if nodes[o].parent >= 0 else -1,
                      depth=nodes[o].depth, row=remap[o],
                      children=[remap[c] for c in nodes[o].children]) for o in order]
        for n in nodes:
            n.children.sort(key=lambda c: nodes[c].token)
    child_by_token = [{nodes[c].token: c for c in n.children} for n in nodes]
    return Trie(nodes=nodes, child_by_token=child_by_token,
                shape=(width, max_depth, budget, row_order), drafter_contexts=contexts)


def validate_trie(trie, anchor, p0):
    """Prior-id and position invariants of a frozen proposal. No target output."""
    errs = []
    n0 = trie.nodes[0]
    if n0.token != anchor:
        errs.append("root token %d != anchor %d" % (n0.token, anchor))
    if n0.parent != -1 or n0.depth != 0:
        errs.append("root is not depth 0 / parentless")
    seen = set()
    for n in trie.nodes:
        if n.row in seen:
            errs.append("duplicate row %d" % n.row)
        seen.add(n.row)
        if n.parent >= 0:
            p = trie.nodes[n.parent]
            if n.depth != p.depth + 1:
                errs.append("row %d depth %d != parent depth+1" % (n.row, n.depth))
            if n.row <= p.row:
                errs.append("row %d not after parent %d" % (n.row, p.row))
            if n.token not in [trie.nodes[c].token for c in p.children]:
                errs.append("row %d not a child of %d" % (n.row, n.parent))
        toks = [trie.nodes[c].token for c in n.children]
        if toks != sorted(set(toks)):
            errs.append("row %d children not token-sorted/unique" % n.row)
        if p0 + n.depth < 0 or p0 + n.depth >= CTX_MAX:
            errs.append("row %d position out of context" % n.row)
    return errs


# --------------------------------------------------------------- plan rows
@dataclass
class RowPlan:
    """runtime_internal.hpp:829-837."""
    seq_id: int
    abs_pos: int
    token_id: int
    kind: int
    slot_index: int
    image_embed_row: int
    flags: int


def tree_rows(trie, p0, seq_id, slot_index):
    """G1: abs_pos = p0 + depth, not p0 + row."""
    return [RowPlan(seq_id=seq_id, abs_pos=p0 + n.depth, token_id=n.token, kind=0,
                    slot_index=slot_index, image_embed_row=UINT32_MAX, flags=3)
            for n in trie.nodes]


def ancestors_of(trie):
    out = []
    for n in trie.nodes:
        chain = []
        cur = n.row
        while cur >= 0:
            chain.append(cur)
            cur = trie.nodes[cur].parent
        out.append(tuple(reversed(chain)))
    return out


def mask_bytes_list(trie, anc):
    return 4 * sum(len(a) for a in anc)


def mask_bytes_bitmatrix(rows):
    return rows * ((rows + 7) // 8)


def tree_mask_words(rows):
    """What V's tree_mask_lo/hi could hold at most: one bit per row."""
    return (rows + 31) // 32, min(rows, 64)


# ------------------------------------------------------------------ charge
@dataclass
class Charge:
    rows: int = 0
    proposal_nodes: int = 0
    traversed: int = 0
    unused_rows: int = 0
    accepted_nodes: int = 0
    rejected_children: int = 0
    discarded: int = 0
    draws: int = 0
    accept_draws: int = 0
    residual_draws: int = 0
    mask_bytes: int = 0
    journal_bytes: int = 0
    packed_bytes: int = 0
    q_bytes: int = 0
    rescatter_rows: int = 0
    restore_positions: int = 0
    compressor_replay_rows: int = 0
    pages_released: int = 0
    reproposal_nodes: int = 0
    commits: int = 0
    drafter_contexts: int = 0

    def as_dict(self):
        return dict(self.__dict__)


# --------------------------------------------------------------- tree step
def tree_step(seq, trie, step_id, pool, *, mask_mode="ancestor",
              restore_mode="position", key_mode="v", context_cap=CTX_MAX):
    """One bound tree step. Returns (emitted tokens, Charge, diagnostics)."""
    p0 = seq.processed
    R = len(trie.nodes)
    rows = tree_rows(trie, p0, seq.seq_id, seq.slot)
    anc = ancestors_of(trie)
    frozen = trie.digest()
    depths = [n.depth for n in trie.nodes]
    max_depth = max(depths)
    span = max_depth + 1
    touched = sorted({p0 + d for d in depths})
    ch = Charge(rows=R, proposal_nodes=R - 1, mask_bytes=mask_bytes_list(trie, anc),
                packed_bytes=R * HWINDOW_BYTES, drafter_contexts=trie.drafter_contexts)

    pages_before = list(seq.pages)
    hist_before = list(seq.eng_hist)

    # G3: position-indexed journal, captured before the first write to a position.
    journal_pos = {pos: seq.ring[pos % WINDOW] for pos in touched}
    journal_row = {}

    # Attention read phase: history from the ring, the step's own positions from
    # the row-indexed packed buffer addressed through the mask.
    packed = [None] * R
    attended = [None] * R
    for r in range(R):
        if mask_mode == "ancestor":
            chain = anc[r]
        elif mask_mode == "chain":
            chain = tuple(range(0, depths[r] + 1))     # V's packed[row0 + j]
        else:
            raise ValueError(mask_mode)
        toks = tuple(seq.window_tokens(p0)) + tuple(rows[c].token_id for c in chain)
        attended[r] = toks
        packed[r] = (p0 + depths[r], rows[r].token_id, kv_payload(p0 + depths[r], toks))

    logits = [law_logits(attended[r], SALT_TARGET) for r in range(R)]

    # Ring scatter phase, in row order: siblings at one depth collide.
    for r in range(R):
        pos = p0 + depths[r]
        journal_row[r] = seq.ring[pos % WINDOW]
        seq.ring[pos % WINDOW] = packed[r]
        pg = pos // PAGE_TOKENS
        if seq.pages[pg] == UINT32_MAX:
            seq.pages[pg] = pool.acquire()

    # Target-only draw walk: one draw per visited node, in path order.
    sp = seq.sp
    remaining = (sp.max_tokens - seq.emitted) if sp.max_tokens else (1 << 30)
    remaining = min(remaining, context_cap - p0)
    emitted = []
    path_rows = []
    r = 0
    draws = 0
    keys = []
    stop = "leaf"
    while True:
        d = depths[r]
        if key_mode == "v":
            rng = filtered_rng(sp.seed, step_id, seq.seq_id, seq.emitted + d)
        elif key_mode == "serial":
            rng = filtered_rng(sp.seed, step_id + d, seq.seq_id, seq.emitted + d)
        elif key_mode == "rowindex":
            rng = filtered_rng(sp.seed, step_id, seq.seq_id, seq.emitted + r)
        else:
            raise ValueError(key_mode)
        keys.append((d, r, rng.state))
        tok, _ = sample_logits(logits[r], sp.temperature, sp.top_k, sp.top_p, rng)
        draws += 1
        emitted.append(tok)
        path_rows.append(r)
        if sp.eos_token_id and tok == sp.eos_token_id:
            stop = "eos"
            break
        if len(emitted) >= remaining:
            stop = "budget"
            break
        child = trie.child_by_token[r].get(tok)
        if child is None:
            stop = "miss" if trie.nodes[r].children else "leaf"
            break
        r = child

    m = len(emitted)
    ch.traversed = m
    ch.unused_rows = R - m
    ch.accepted_nodes = max(0, m - 1)
    last = path_rows[-1]
    ch.rejected_children = len(trie.nodes[last].children) if stop == "miss" else 0
    ch.discarded = ch.proposal_nodes - ch.accepted_nodes - ch.rejected_children
    ch.draws = draws
    ch.commits = m

    # G4/G6: rollback driven by the committed path, not by a row prefix.
    committed_pos = {p0 + depths[x] for x in path_rows}
    if restore_mode == "position":
        ch.restore_positions = 0
        for pos in touched:
            if pos not in committed_pos:
                seq.ring[pos % WINDOW] = journal_pos[pos]
                ch.restore_positions += 1
        for x in path_rows:                      # re-scatter the committed rows
            pos = p0 + depths[x]
            seq.ring[pos % WINDOW] = packed[x]
            ch.rescatter_rows += 1
        ch.journal_bytes = len(touched) * HWINDOW_BYTES
    elif restore_mode == "v":
        valid_rows = spec_valid_rows(R, m)
        rej = R - valid_rows
        for j in range(min(rej, journal_restore_count(rej, WINDOW))):
            rr = valid_rows + j
            pos = p0 + rr                          # V: pos = p0 + row
            seq.ring[pos % WINDOW] = journal_row[rr]
            ch.restore_positions += 1
        ch.journal_bytes = R * HWINDOW_BYTES
    else:
        raise ValueError(restore_mode)

    released = []
    snap = SpecPages(pages_before, p0, span, PAGE_TOKENS)
    if m > 0:
        snap.rollback(seq.pages, m, lambda phys: (released.append(phys), pool.release(phys)))
    ch.pages_released = len(released)

    path_tokens = [rows[x].token_id for x in path_rows]
    eng_hist_rollback(seq.eng_hist, hist_before, path_tokens, [1] * m,
                      list(range(VOCAB)))
    ch.compressor_replay_rows = m

    for j, tok in enumerate(emitted):
        assert len(seq.input_tokens) == p0 + 1 + j, "input token journal out of step"
        seq.input_tokens.append(tok)
        seq.history.append(tok)
        seq.emitted += 1
        if sp.eos_token_id and tok == sp.eos_token_id:
            seq.finished = True
    seq.processed += m
    ch.reproposal_nodes = R - 1

    diag = dict(stop=stop, keys=tuple(keys), frozen_before=frozen,
                frozen_after=trie.digest(),
                path_rows=tuple(path_rows), depths=tuple(depths),
                abs_pos=tuple(x.abs_pos for x in rows),
                touched=tuple(touched), span=span, max_depth=max_depth,
                path_tokens=tuple(path_tokens))
    return emitted, ch, diag


# ------------------------------------------------------- V native q chain
def chain_step(seq, drafts, step_id, pool, drafter, *, mode="q", q_rows=None,
                context_cap=CTX_MAX):
    """V's own speculative step: K drafts, K+1 rows, chain positions.
    mode 'q'      -> forward.cpp:3123-3240 dense lossless-q walk
    mode 'onehot' -> runtime_internal.hpp:1636-1649 verify_one_hot
    """
    p0 = seq.processed
    K = len(drafts)
    R = K + 1
    rows = [RowPlan(seq.seq_id, p0 + j, seq.anchor() if j == 0 else drafts[j - 1],
                    0, seq.slot, UINT32_MAX, 3) for j in range(R)]
    depths = list(range(R))
    touched = [p0 + j for j in range(R)]
    ch = Charge(rows=R, proposal_nodes=K, packed_bytes=R * HWINDOW_BYTES,
                journal_bytes=R * HWINDOW_BYTES, drafter_contexts=K)
    pages_before = list(seq.pages)
    hist_before = list(seq.eng_hist)

    packed = [None] * R
    attended = [None] * R
    for r in range(R):
        toks = tuple(seq.window_tokens(p0)) + tuple(rows[c].token_id for c in range(r + 1))
        attended[r] = toks
        packed[r] = (p0 + r, rows[r].token_id, kv_payload(p0 + r, toks))
    logits = [law_logits(attended[r], SALT_TARGET) for r in range(R)]

    journal_row = {}
    for r in range(R):
        pos = p0 + r
        journal_row[r] = seq.ring[pos % WINDOW]
        seq.ring[pos % WINDOW] = packed[r]
        pg = pos // PAGE_TOKENS
        if seq.pages[pg] == UINT32_MAX:
            seq.pages[pg] = pool.acquire()

    sp = seq.sp
    remaining = (sp.max_tokens - seq.emitted) if sp.max_tokens else (1 << 30)
    remaining = min(remaining, context_cap - p0)
    emitted = []
    stop = "leaf"
    if mode == "q":
        if q_rows is None:
            q_rows = [drafter(attended[r]) for r in range(K)]
        ch.q_bytes = K * VOCAB * 8 + 2 * VOCAB * 8
    r = 0
    while r < R and len(emitted) < remaining:
        if mode == "q":
            vrng = Rng(row_key_lossless_q(sp.seed, step_id, seq.seq_id, seq.emitted + r))
            p = build_distribution(logits[r], sp.temperature, sp.top_k, sp.top_p)
            if r + 1 < R:
                d = drafts[r]
                qd = q_rows[r][d]
                if not (0.0 < qd <= 1.0):
                    raise AssertionError("q out of range")
                u = vrng.uniform01()
                ch.accept_draws += 1
                ch.draws += 1
                if u * qd < p[d]:
                    tok, acc = d, True
                else:
                    resid = [max(p[t] - q_rows[r][t], 0.0) for t in range(VOCAB)]
                    z = 0.0
                    for x in resid:
                        z += x
                    if not (z > 0.0):
                        raise AssertionError("empty residual")
                    tok = sample_distribution(resid, vrng)
                    ch.residual_draws += 1
                    ch.draws += 1
                    acc = False
            else:
                tok = sample_distribution(p, vrng)
                ch.draws += 1
                acc = False
        else:
            rng = filtered_rng(sp.seed, step_id, seq.seq_id, seq.emitted + r)
            tok, _ = sample_logits(logits[r], sp.temperature, sp.top_k, sp.top_p, rng)
            ch.draws += 1
            acc = (r + 1 < R and tok == drafts[r])
        emitted.append(tok)
        if sp.eos_token_id and tok == sp.eos_token_id:
            stop = "eos"
            break
        if r + 1 >= R:
            stop = "leaf"
            break
        if not acc:
            stop = "miss"
            break
        r += 1

    m = len(emitted)
    ch.commits = m
    ch.traversed = m
    ch.unused_rows = R - m
    ch.accepted_nodes = max(0, m - 1)
    ch.rejected_children = 1 if stop == "miss" else 0
    ch.discarded = K - ch.accepted_nodes - ch.rejected_children
    valid_rows = spec_valid_rows(R, m)
    rej = R - valid_rows
    for j in range(min(rej, journal_restore_count(rej, WINDOW))):
        rr = valid_rows + j
        seq.ring[(p0 + rr) % WINDOW] = journal_row[rr]
        ch.restore_positions += 1
    released = []
    snap = SpecPages(pages_before, p0, R, PAGE_TOKENS)
    snap.rollback(seq.pages, valid_rows, lambda phys: (released.append(phys), pool.release(phys)))
    ch.pages_released = len(released)
    eng_hist_rollback(seq.eng_hist, hist_before,
                      [rows[x].token_id for x in range(valid_rows)],
                      [1] * valid_rows, list(range(VOCAB)))
    ch.compressor_replay_rows = valid_rows
    for j, tok in enumerate(emitted):
        assert len(seq.input_tokens) == p0 + 1 + j, "input token journal out of step"
        seq.input_tokens.append(tok)
        seq.history.append(tok)
        seq.emitted += 1
        if sp.eos_token_id and tok == sp.eos_token_id:
            seq.finished = True
    seq.processed += valid_rows
    ch.reproposal_nodes = K
    return emitted, ch, dict(stop=stop, abs_pos=tuple(x.abs_pos for x in rows), span=R,
                             path_rows=tuple(range(valid_rows)))


# --------------------------------------------------------- serial reference
def serial_tokens(seq, count, step_id, pool, context_cap=CTX_MAX):
    """Plain native decoding: one row per step, step_id advancing by one."""
    out = []
    s = seq
    for i in range(count):
        p0 = s.processed
        anchor = s.anchor()
        toks = tuple(s.window_tokens(p0)) + (anchor,)
        logits = law_logits(toks, SALT_TARGET)
        rng = filtered_rng(s.sp.seed, step_id + i, s.seq_id, s.emitted)
        tok, _ = sample_logits(logits, s.sp.temperature, s.sp.top_k, s.sp.top_p, rng)
        s.ring[p0 % WINDOW] = (p0, anchor, kv_payload(p0, toks))
        pg = p0 // PAGE_TOKENS
        if s.pages[pg] == UINT32_MAX:
            s.pages[pg] = pool.acquire()
        eng_hist_step(s.eng_hist, anchor)
        s.input_tokens.append(tok)
        s.history.append(tok)
        s.emitted += 1
        s.processed += 1
        if s.sp.eos_token_id and tok == s.sp.eos_token_id:
            s.finished = True
            out.append(tok)
            break
        out.append(tok)
    return out


# --------------------------------------------------------------- drafter
def make_drafter(kind):
    """Causal drafter: sees only the committed history plus its own proposals."""
    if kind == "aligned":
        return (lambda ctx: _prob(law_logits(ctx, SALT_DRAFT_A)))
    if kind == "stale":
        return (lambda ctx: _prob(law_logits(ctx[-2:], SALT_DRAFT_A)))
    if kind == "skew":
        return (lambda ctx: _prob(_rescale(law_logits(ctx, SALT_TARGET), 0.25)))
    if kind == "sharp":
        return (lambda ctx: _prob(_rescale(law_logits(ctx, SALT_TARGET), 4.0)))
    if kind == "miscal":
        return (lambda ctx: _prob(law_logits(ctx, SALT_DRAFT_B)))
    if kind == "rootmiss":
        return (lambda ctx: _prob(law_logits(ctx, SALT_DRAFT_A,
                                             exclude=tuple(support_of(ctx, SALT_TARGET)))))
    raise ValueError(kind)


def _rescale(logits, k):
    """Order-preserving miscalibration: same ranking, different confidence."""
    return [FLOOR if x <= FLOOR else x * k for x in logits]


def _prob(logits):
    inv = 1.0 / max(1.0, 1e-5)
    m = max(logits)
    w = [math.exp(x * inv - m) if x > FLOOR else 0.0 for x in logits]
    s = sum(w)
    return [x / s for x in w]
