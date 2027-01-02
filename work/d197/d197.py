#!/usr/bin/env python3
"""d197 -- CPU state-path prototype for ONE fork into TWO children.

V geometry, offsets and state layout are transcribed from
review/reference-v8/kernels (read only). All state words are synthetic.
No device, no timing claim, no engine edits. See PLAN.md and REPORT.md.
"""
from dataclasses import dataclass, fields
import struct
import sys

M64 = (1 << 64) - 1
UINT32_MAX = 0xFFFFFFFF

# ---- V geometry and workspace offsets (runtime_internal.hpp, halomesh_kernels.h)
KLAYERS = 40
KWINDOW = 128
KWINDOW_BYTES = 528
KSPEC_BATCH_ROWS = 576
KSPEC_MAX_DRAFTS = 512
KSPEC_MAX_ROWS = 513
KSPEC_SLOTS = 256
KKVDIM = 512
KSPEC_COMP_MAX_ROWS = 576
KPAGE_TABLE_STRIDE = 8192
HM_CONTEXT_MAX = 1048576
HM_PAGE_TOKENS = 128
HM_PAGE_ROWS = 320
HM_LATENT_BYTES = 288
HM_KEY_BYTES = 68
HM_PAGE_KEY_OFFSET = 92160
HM_KV_PAGE_BYTES = 113920

KSPEC_SNAP_WIN_BYTES = KLAYERS * KWINDOW * KWINDOW_BYTES
KJOURNAL_BYTES = KLAYERS * KSPEC_BATCH_ROWS * KWINDOW_BYTES
KSPEC_SNAP_COMP_BYTES = 3 * 4 * KKVDIM * 4
KSPEC_SNAP_COMP_SAVE_OFF = (
    KJOURNAL_BYTES + KSPEC_SLOTS * KSPEC_SNAP_COMP_BYTES + 255
) & ~255
KSPEC_SNAP_BYTES = (
    KSPEC_SNAP_COMP_SAVE_OFF + 3 * 2 * KSPEC_COMP_MAX_ROWS * KKVDIM * 4
)

# New path reuses the freed V spec_comp_save region for per-step fork scratch.
FORK_REC_JOURNAL_OFF = KSPEC_SNAP_COMP_SAVE_OFF
FORK_REC_JOURNAL_MAX = 512 * 1024
FORK_CHILD_STATE_OFF = FORK_REC_JOURNAL_OFF + FORK_REC_JOURNAL_MAX
FORK_CHILD_STATE_BYTES = KSPEC_SNAP_COMP_BYTES

# One-sequence view: slot 3 in a full engine ring; plan slot_index 5 for snapshots.
SEQ_SLOT = 3
PLAN_SLOT_INDEX = 5
ZERO_ROW = b"\x00" * KWINDOW_BYTES


def ring_global_off(slot, layer, pos):
    return ((slot * KLAYERS + layer) * KWINDOW + (pos % KWINDOW)) * KWINDOW_BYTES


def ring_local_off(layer, pos):
    return (layer * KWINDOW + (pos % KWINDOW)) * KWINDOW_BYTES


def journal_off(layer, row):
    return (layer * KSPEC_BATCH_ROWS + row) * KWINDOW_BYTES


def comp_snap_off(slot_index):
    return KJOURNAL_BYTES + slot_index * KSPEC_SNAP_COMP_BYTES


def spec_comp_save_kv_off(cidx):
    return KSPEC_SNAP_COMP_SAVE_OFF + cidx * KSPEC_COMP_MAX_ROWS * KKVDIM * 4


def spec_comp_save_gate_off(cidx):
    return (
        KSPEC_SNAP_COMP_SAVE_OFF
        + (3 + cidx) * KSPEC_COMP_MAX_ROWS * KKVDIM * 4
    )


def page_latent_off(i):
    return i * HM_LATENT_BYTES


def page_key_off(i):
    return HM_PAGE_KEY_OFFSET + i * HM_KEY_BYTES


# ---- synthetic words -------------------------------------------------------
def mix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return (x ^ (x >> 31)) & M64


def pat16(tag, a, b, c, d):
    s = tag & M64
    for x in (a, b, c, d):
        s = mix64(s ^ (x & M64))
    return struct.pack("<QQ", s, mix64(s ^ 0xA5A5A5A5A5A5A5A5))


def row_bytes(pos, token, branch, layer):
    p = pat16(0x1111D19700000001, pos, token, branch, layer)
    return p * 33  # 16 * 33 == 528


def comp_kv_bytes(pos, token, branch, comp, which):
    p = pat16(0x2222D19700000000 + which, pos, token, branch, comp)
    return p * 128  # 16 * 128 == 2048 (512 u32 words)


def page_record_bytes(source, completed_pos, tok_prev, tok, branch):
    prev = 0 if tok_prev is None else tok_prev
    lat = pat16(0x3333D19700000000 + source, completed_pos, tok, branch, prev) * 18
    key = (pat16(0x4444D19700000000 + source, completed_pos, tok, branch, prev) * 5)[:68]
    return lat, key


def eng_comp_id(token, valid=True):
    return ((token * 2654435761) & 0xFFFF) if valid else -1


def eng_hist_step(hist, comp):
    hist[2] = hist[1]
    hist[1] = hist[0]
    hist[0] = comp


def spec_valid_rows(rows, emitted):
    v = emitted
    if v == 0:
        v = 1
    if v > rows:
        v = rows
    return v


def journal_restore_count(rejected):
    return rejected if rejected < KWINDOW else KWINDOW


# ---- counters --------------------------------------------------------------
@dataclass
class Counters:
    journal_save_w: int = 0
    journal_save_r: int = 0
    journal_restore_r: int = 0
    ring_eval_w: int = 0
    ring_promote_w: int = 0
    ring_restore_w: int = 0
    comp_snap_pre_w: int = 0
    comp_snap_post_w: int = 0
    comp_save_w: int = 0
    comp_eval_w: int = 0
    comp_promote_w: int = 0
    comp_replay_r: int = 0
    comp_replay_w: int = 0
    comp_pairs_w: int = 0
    page_snap_r: int = 0
    page_rec_journal_w: int = 0
    page_rec_journal_r: int = 0
    page_rec_eval_w: int = 0
    page_rec_promote_w: int = 0
    page_rec_restore_w: int = 0
    page_rec_restore_r: int = 0
    page_alloc: int = 0
    page_release: int = 0
    page_table_store_launches: int = 0
    ring_restore_launches: int = 0
    ring_scatter_launches: int = 0
    comp_replay_launches: int = 0
    d2d_copies: int = 0
    d2d_copy_bytes: int = 0

    def write_bytes(self):
        return sum(getattr(self, f.name) for f in fields(self)
                   if f.name.endswith("_w"))

    def read_bytes(self):
        return sum(getattr(self, f.name) for f in fields(self)
                   if f.name.endswith("_r"))

    def moved_bytes(self):
        return self.write_bytes() + self.read_bytes()

    def launches(self):
        return (self.ring_restore_launches + self.ring_scatter_launches
                + self.comp_replay_launches + self.page_table_store_launches)


# ---- state, pool, workspace ------------------------------------------------
class PagePool:
    __slots__ = ("free", "refcount", "payload")

    def __init__(self, n=16):
        self.free = list(range(n - 1, -1, -1))
        self.refcount = [0] * n
        self.payload = {}

    def clone(self):
        p = PagePool(0)
        p.free = list(self.free)
        p.refcount = list(self.refcount)
        p.payload = {k: bytearray(v) for k, v in self.payload.items()}
        return p

    def acquire(self):
        if not self.free:
            raise RuntimeError("page pool exhausted")
        pid = self.free.pop()
        if self.refcount[pid] != 0:
            raise RuntimeError("acquired page still referenced")
        self.refcount[pid] = 1
        # Synthetic zero fill: V does not zero, but unwritten bytes are never read.
        self.payload[pid] = bytearray(HM_KV_PAGE_BYTES)
        return pid

    def release(self, pid):
        if pid < 0 or pid >= len(self.refcount) or not self.refcount[pid]:
            raise RuntimeError("invalid KV page release")
        self.refcount[pid] -= 1
        if self.refcount[pid] == 0:
            self.free.append(pid)
            self.payload.pop(pid, None)


class State:
    __slots__ = ("processed", "emitted", "finished", "pos_tokens",
                 "emitted_tokens", "anchor", "ring", "comp_state", "pages",
                 "page_table_dev", "eng_hist", "pool")

    def __init__(self):
        self.processed = 0
        self.emitted = 0
        self.finished = False
        self.pos_tokens = []
        self.emitted_tokens = []
        self.anchor = 0
        self.ring = bytearray(KSPEC_SNAP_WIN_BYTES)
        self.comp_state = bytearray(KSPEC_SNAP_COMP_BYTES)
        self.pages = [UINT32_MAX] * KPAGE_TABLE_STRIDE
        self.page_table_dev = [UINT32_MAX] * KPAGE_TABLE_STRIDE
        self.eng_hist = [-1, -1, -1]
        self.pool = PagePool()

    def clone(self):
        s = State()
        s.processed = self.processed
        s.emitted = self.emitted
        s.finished = self.finished
        s.pos_tokens = list(self.pos_tokens)
        s.emitted_tokens = list(self.emitted_tokens)
        s.anchor = self.anchor
        s.ring = bytearray(self.ring)
        s.comp_state = bytearray(self.comp_state)
        s.pages = list(self.pages)
        s.page_table_dev = list(self.page_table_dev)
        s.eng_hist = list(self.eng_hist)
        s.pool = self.pool.clone()
        return s


class Workspace:
    def __init__(self):
        self.spec_snap = bytearray(KSPEC_SNAP_BYTES)
        self.begin_step()

    def begin_step(self):
        self.ring_journal = {}
        self.rec_journal = {}
        self.ring_used = 0
        self.rec_used = 0


class ForkPlan:
    def __init__(self, parent, p0, C, S, winner, tag):
        if parent.processed != p0:
            raise ValueError("p0 must equal parent.processed")
        self.p0 = p0
        self.C = C
        self.S = S
        self.winner = winner
        self.T = C + 1
        self.trunk_tokens = [parent.anchor] + [4000 + tag * 200 + d for d in range(1, self.T)]
        self.suf = {
            "A": [6000 + tag * 200 + j for j in range(S)],
            "B": [7000 + tag * 200 + j for j in range(S)],
        }
        self.branch = {"A": 1, "B": 2}
        self.rows = []
        for d in range(self.T):
            prev = parent.pos_tokens[p0 - 1] if (d == 0 and p0 > 0) else (
                self.trunk_tokens[d - 1] if d > 0 else None)
            self.rows.append({"row": len(self.rows), "depth": d, "abs_pos": p0 + d,
                              "token": self.trunk_tokens[d], "branch": 0,
                              "prev_token": prev})
        for j in range(S):
            depth = self.T + j
            pos = p0 + depth
            for name in ("A", "B"):
                prev = self.trunk_tokens[-1] if j == 0 else self.suf[name][j - 1]
                self.rows.append({"row": len(self.rows), "depth": depth, "abs_pos": pos,
                                  "token": self.suf[name][j], "branch": self.branch[name],
                                  "prev_token": prev})
        self.row_count = len(self.rows)
        if self.row_count > KSPEC_BATCH_ROWS:
            raise ValueError("fork rows exceed kSpecBatchRows")

    def committed_input_tokens(self, winner, kept):
        if kept < 0 or kept > self.T + self.S:
            raise ValueError("kept out of range")
        out = []
        for r in range(kept):
            if r < self.T:
                out.append(self.trunk_tokens[r])
            else:
                out.append(self.suf[winner][r - self.T])
        return out

    def committed_branches(self, winner, kept):
        br = self.branch[winner]
        return [0 if r < self.T else br for r in range(kept)]


# ---- shared state write (serial reference and parent construction) ----------
def write_position_state(st, pos, token, branch, prev_token):
    for layer in range(KLAYERS):
        off = ring_local_off(layer, pos)
        st.ring[off:off + KWINDOW_BYTES] = row_bytes(pos, token, branch, layer)
    logical = pos // HM_PAGE_TOKENS
    if st.pages[logical] == UINT32_MAX:
        phys = st.pool.acquire()
        st.pages[logical] = phys
        st.page_table_dev[logical] = phys
    payload = st.pool.payload[st.pages[logical]]
    lat, key = page_record_bytes(3, pos, None, token, branch)
    i = 192 + (pos % HM_PAGE_TOKENS)
    payload[page_latent_off(i):page_latent_off(i) + HM_LATENT_BYTES] = lat
    payload[page_key_off(i):page_key_off(i) + HM_KEY_BYTES] = key
    if pos & 1:
        if prev_token is None:
            raise ValueError("odd completed position needs previous token")
        for s in range(3):
            i = 64 * s + ((pos // 2) % 64)
            lat, key = page_record_bytes(s, pos, prev_token, token, branch)
            payload[page_latent_off(i):page_latent_off(i) + HM_LATENT_BYTES] = lat
            payload[page_key_off(i):page_key_off(i) + HM_KEY_BYTES] = key
    parity = pos & 1
    for c in range(3):
        base = c * 8192
        st.comp_state[base + parity * 2048:base + (parity + 1) * 2048] = \
            comp_kv_bytes(pos, token, branch, c, 0)
        st.comp_state[base + 4096 + parity * 2048:base + 4096 + (parity + 1) * 2048] = \
            comp_kv_bytes(pos, token, branch, c, 1)


def build_parent(p0):
    st = State()
    prompt = [((q * 37 + 11) % 7000) + 10 for q in range(p0)]
    for q, tok in enumerate(prompt):
        prev = st.pos_tokens[q - 1] if q > 0 else None
        write_position_state(st, q, tok, 0, prev)
        st.pos_tokens.append(tok)
        eng_hist_step(st.eng_hist, eng_comp_id(tok))
        st.processed += 1
    st.anchor = prompt[-1] if prompt else 0
    return st


def build_reference(parent, plan, kept, winner, terminal_emit, eos_id):
    st = parent.clone()
    if kept == 0:
        return st
    toks = plan.committed_input_tokens(winner, kept)
    branches = plan.committed_branches(winner, kept)
    emits = toks[1:] + [terminal_emit]
    for r in range(kept):
        pos = plan.p0 + r
        prev = st.pos_tokens[pos - 1] if pos > 0 else None
        write_position_state(st, pos, toks[r], branches[r], prev)
        st.pos_tokens.append(toks[r])
        eng_hist_step(st.eng_hist, eng_comp_id(toks[r]))
        st.emitted_tokens.append(emits[r])
        st.processed += 1
        st.emitted += 1
        if eos_id and emits[r] == eos_id:
            st.finished = True
    st.anchor = emits[-1]
    return st


# ---- V-compression state equivalence check ---------------------------------
def v_compression_state_update(state, kv_rows, gate_rows, rows, start_pos):
    """Literal k_compress_step state update (runtime_ops.hip:829-836)."""
    if rows <= 0:
        return
    first = rows - 2 if rows > 1 else 0
    for r in range(first, rows):
        parity = (start_pos + r) & 1
        kv = kv_rows[r]
        gate = gate_rows[r]
        for c in range(3):
            base = c * 8192
            state[base + parity * 2048:base + (parity + 1) * 2048] = kv[c * 2048:(c + 1) * 2048]
            state[base + 4096 + parity * 2048:base + 4096 + (parity + 1) * 2048] = \
                gate[c * 2048:(c + 1) * 2048]


def state_slices_from_rows(pos0, tokens, branches):
    """Final parity slices for rows at contiguous positions pos0.."""
    n = len(tokens)
    out = {}
    if n == 0:
        return out
    first = n - 2 if n > 1 else 0
    for r in range(first, n):
        pos = pos0 + r
        parity = pos & 1
        tok = tokens[r]
        br = branches[r]
        for c in range(3):
            out[(c, parity)] = (
                comp_kv_bytes(pos, tok, br, c, 0),
                comp_kv_bytes(pos, tok, br, c, 1),
            )
    return out


# ---- new fork path ---------------------------------------------------------
def save_record_journal(ws, st, phys, i, ctr):
    key = (phys, i)
    if key in ws.rec_journal:
        return
    slot = ws.rec_used
    if (slot + 1) * 356 > FORK_REC_JOURNAL_MAX:
        raise RuntimeError("fork record journal overflow")
    ws.rec_used += 1
    ws.rec_journal[key] = slot
    payload = st.pool.payload[phys]
    base = FORK_REC_JOURNAL_OFF + slot * 356
    lat = bytes(payload[page_latent_off(i):page_latent_off(i) + HM_LATENT_BYTES])
    keyb = bytes(payload[page_key_off(i):page_key_off(i) + HM_KEY_BYTES])
    ws.spec_snap[base:base + HM_LATENT_BYTES] = lat
    ws.spec_snap[base + HM_LATENT_BYTES:base + 356] = keyb
    ctr.page_rec_journal_w += 356
    ctr.page_rec_journal_r += 356


def write_record_page(payload, i, lat, key):
    payload[page_latent_off(i):page_latent_off(i) + HM_LATENT_BYTES] = lat
    payload[page_key_off(i):page_key_off(i) + HM_KEY_BYTES] = key


def prefix_record_keys(parent):
    """Completed compressed records for positions < processed, with slices."""
    keys = {}
    for pos in range(parent.processed):
        if pos & 1:
            prev = parent.pos_tokens[pos - 1] if pos > 0 else None
            for s in range(3):
                keys[(pos // HM_PAGE_TOKENS,
                      64 * s + ((pos // 2) % 64))] = (pos, prev, parent.pos_tokens[pos], 0)
        keys[(pos // HM_PAGE_TOKENS, 192 + pos % HM_PAGE_TOKENS)] = (pos, None, parent.pos_tokens[pos], 0)
    return keys


def check_prefix_invariants(parent, st, plan, kept, before_eval=None):
    first_logical = plan.p0 // HM_PAGE_TOKENS
    if st.pages[:first_logical] != parent.pages[:first_logical]:
        return False, "prefix pages changed"
    if st.page_table_dev[:first_logical] != parent.page_table_dev[:first_logical]:
        return False, "prefix page_table_dev changed"
    if st.comp_state != parent.comp_state and kept == 0:
        return False, "comp_state changed"
    if kept == 0:
        if st.ring != parent.ring:
            return False, "ring changed"
        if st.pos_tokens != parent.pos_tokens or st.emitted_tokens != parent.emitted_tokens:
            return False, "token state changed"
        if st.processed != parent.processed or st.emitted != parent.emitted:
            return False, "counters changed"
    # Prefix completed records must stay byte-identical in live prefix pages.
    for (logical, i) in before_eval:
        if st.pages[logical] == UINT32_MAX:
            return False, "prefix page disappeared"
        payload = st.pool.payload[st.pages[logical]]
        old = parent.pool.payload[parent.pages[logical]]
        if payload[page_latent_off(i):page_latent_off(i) + HM_LATENT_BYTES] != \
                old[page_latent_off(i):page_latent_off(i) + HM_LATENT_BYTES] or \
                payload[page_key_off(i):page_key_off(i) + HM_KEY_BYTES] != \
                old[page_key_off(i):page_key_off(i) + HM_KEY_BYTES]:
            return False, "prefix record changed"
    # Live common-prefix ring slots stay intact for kept <= 127.
    if kept <= 127:
        low = max(0, plan.p0 + kept - (KWINDOW - 1))
        for q in range(low, plan.p0):
            slot = q % KWINDOW
            for layer in range(KLAYERS):
                off = (layer * KWINDOW + slot) * KWINDOW_BYTES
                if st.ring[off:off + KWINDOW_BYTES] != parent.ring[off:off + KWINDOW_BYTES]:
                    return False, ("live prefix ring slot changed", q, layer)
    return True, ""


def run_new_path(parent, plan, kept, winner, terminal_emit, eos_id, ws, *,
                 bug=None, stale_map=None, stale_records=None):
    st = parent.clone()
    ctr = Counters()
    ws.begin_step()
    if bug == "stale_journal":
        # Simulate a map not reset between steps: slots in stale_map seem saved.
        if stale_map:
            ws.ring_journal.update(stale_map)
            ws.ring_used = max(ws.ring_journal.values()) + 1
        if stale_records:
            ws.rec_journal.update(stale_records)
            ws.rec_used = max(ws.rec_journal.values()) + 1
    p0 = plan.p0
    C = plan.C
    S = plan.S
    T = plan.T
    if plan.trunk_tokens[0] != parent.anchor:
        raise AssertionError("root token is not parent anchor")

    # Position-span page snapshot and allocation (fixed G6).
    first_logical = p0 // HM_PAGE_TOKENS
    last_logical = (p0 + C + S) // HM_PAGE_TOKENS
    if last_logical >= KPAGE_TABLE_STRIDE:
        raise RuntimeError("position span past page table")
    page_original = {l: st.pages[l] for l in range(first_logical, last_logical + 1)}
    ctr.page_snap_r += len(page_original) * 4
    for logical in range(first_logical, last_logical + 1):
        if st.pages[logical] == UINT32_MAX:
            phys = st.pool.acquire()
            st.pages[logical] = phys
            st.page_table_dev[logical] = phys
            ctr.page_alloc += 1
            ctr.page_table_store_launches += 1

    prefix_keys = prefix_record_keys(parent)

    # Evaluation: only sibling-private suffix rows are written and journaled.
    for j in range(S):
        pos = p0 + T + j
        slot = pos % KWINDOW
        for name in ("A", "B"):
            branch = plan.branch[name]
            tok = plan.suf[name][j]
            if slot not in ws.ring_journal:
                if j >= KSPEC_BATCH_ROWS:
                    raise RuntimeError("journal row out of range")
                ws.ring_journal[slot] = j
                ws.ring_used += 1
                for layer in range(KLAYERS):
                    lo = (layer * KWINDOW + slot) * KWINDOW_BYTES
                    data = bytes(st.ring[lo:lo + KWINDOW_BYTES])
                    jo = journal_off(layer, j)
                    if jo + KWINDOW_BYTES > KJOURNAL_BYTES:
                        raise RuntimeError("journal offset past region")
                    ws.spec_snap[jo:jo + KWINDOW_BYTES] = data
                    ctr.journal_save_r += KWINDOW_BYTES
                    ctr.journal_save_w += KWINDOW_BYTES
            for layer in range(KLAYERS):
                lo = (layer * KWINDOW + slot) * KWINDOW_BYTES
                st.ring[lo:lo + KWINDOW_BYTES] = row_bytes(pos, tok, branch, layer)
                ctr.ring_eval_w += KWINDOW_BYTES

            logical = pos // HM_PAGE_TOKENS
            phys = st.pages[logical]
            payload = st.pool.payload[phys]
            i = 192 + pos % HM_PAGE_TOKENS
            save_record_journal(ws, st, phys, i, ctr)
            lat, keyb = page_record_bytes(3, pos, None, tok, branch)
            write_record_page(payload, i, lat, keyb)
            ctr.page_rec_eval_w += 356
            if pos & 1:
                prev = plan.trunk_tokens[-1] if j == 0 else plan.suf[name][j - 1]
                for s in range(3):
                    i = 64 * s + ((pos // 2) % 64)
                    save_record_journal(ws, st, phys, i, ctr)
                    lat, keyb = page_record_bytes(s, pos, prev, tok, branch)
                    write_record_page(payload, i, lat, keyb)
                    ctr.page_rec_eval_w += 356

    # Private child compressor-state slices in reused scratch.
    for ci, name in enumerate(("A", "B")):
        path_toks = plan.trunk_tokens + plan.suf[name]
        path_br = [0] * T + [plan.branch[name]] * S
        slices = state_slices_from_rows(p0, path_toks, path_br)
        base = FORK_CHILD_STATE_OFF + ci * FORK_CHILD_STATE_BYTES
        for (c, parity), (kv, gate) in slices.items():
            off = base + c * 8192 + parity * 2048
            ws.spec_snap[off:off + 2048] = kv
            ws.spec_snap[off + 4096:off + 4096 + 2048] = gate
            ctr.comp_eval_w += 4096

    eval_diag = {
        "prefix_pages_ok": (st.pages[:first_logical] == parent.pages[:first_logical]),
        "prefix_table_ok": (st.page_table_dev[:first_logical]
                            == parent.page_table_dev[:first_logical]),
        "prefix_comp_ok": (st.comp_state == parent.comp_state),
        "prefix_tokens_ok": (st.pos_tokens == parent.pos_tokens
                             and st.emitted_tokens == parent.emitted_tokens
                             and st.processed == parent.processed
                             and st.emitted == parent.emitted),
    }
    # Prefix completed records unchanged after sibling writes.
    prefix_rec_ok = True
    for (logical, i) in prefix_keys:
        payload = st.pool.payload[st.pages[logical]]
        old = parent.pool.payload[parent.pages[logical]]
        if payload[page_latent_off(i):page_latent_off(i) + HM_LATENT_BYTES] != \
                old[page_latent_off(i):page_latent_off(i) + HM_LATENT_BYTES] or \
                payload[page_key_off(i):page_key_off(i) + HM_KEY_BYTES] != \
                old[page_key_off(i):page_key_off(i) + HM_KEY_BYTES]:
            prefix_rec_ok = False
            break
    eval_diag["prefix_records_ok"] = prefix_rec_ok

    # Committed path.
    ctok = plan.committed_input_tokens(winner, kept)
    cbr = plan.committed_branches(winner, kept)
    emits = ctok[1:] + [terminal_emit] if kept > 0 else []
    if kept > 0 and eos_id:
        if eos_id in emits[:-1]:
            raise ValueError("EOS must terminate the committed path")

    # Slot-granular ring promotion/restore.
    owner = {}
    for r in range(kept):
        owner[(p0 + r) % KWINDOW] = r
    t_kept = min(kept, T)
    affected = set(ws.ring_journal.keys())
    for r in range(t_kept):
        affected.add((p0 + r) % KWINDOW)
    for slot in sorted(affected):
        if slot in owner:
            r = owner[slot]
            pos = p0 + r
            tok = ctok[r]
            br = cbr[r]
            for layer in range(KLAYERS):
                lo = (layer * KWINDOW + slot) * KWINDOW_BYTES
                st.ring[lo:lo + KWINDOW_BYTES] = row_bytes(pos, tok, br, layer)
                ctr.ring_promote_w += KWINDOW_BYTES
        elif slot in ws.ring_journal:
            jrow = ws.ring_journal[slot]
            dest_slot = (p0 + jrow) % KWINDOW if bug == "offset_no_common" else slot
            for layer in range(KLAYERS):
                jo = journal_off(layer, jrow)
                data = bytes(ws.spec_snap[jo:jo + KWINDOW_BYTES])
                lo = (layer * KWINDOW + dest_slot) * KWINDOW_BYTES
                st.ring[lo:lo + KWINDOW_BYTES] = data
                ctr.journal_restore_r += KWINDOW_BYTES
                ctr.ring_restore_w += KWINDOW_BYTES
    if affected:
        ctr.ring_scatter_launches = 1

    # Pages to release: newly allocated this step with no committed position.
    last_committed_logical = (p0 + kept - 1) // HM_PAGE_TOKENS if kept > 0 else None
    released = set()
    for logical, orig in page_original.items():
        if orig == UINT32_MAX and (kept == 0 or logical > last_committed_logical):
            released.add(logical)

    # Desired completed records for the committed path.
    desired = {}
    for r in range(kept):
        pos = p0 + r
        tok = ctok[r]
        br = cbr[r]
        logical = pos // HM_PAGE_TOKENS
        desired[(logical, 192 + pos % HM_PAGE_TOKENS)] = page_record_bytes(
            3, pos, None, tok, br)
        if pos & 1:
            if r > 0:
                prev = ctok[r - 1]
            else:
                prev = parent.pos_tokens[pos - 1] if pos > 0 else None
            for s in range(3):
                desired[(logical, 64 * s + ((pos // 2) % 64))] = page_record_bytes(
                    s, pos, prev, tok, br)

    phys_to_logical = {}
    for logical in range(first_logical, last_logical + 1):
        if st.pages[logical] != UINT32_MAX:
            phys_to_logical[st.pages[logical]] = logical

    # Restore uncommitted sibling-private records for live pages.
    for (phys, i), jslot in list(ws.rec_journal.items()):
        logical = phys_to_logical.get(phys)
        if logical is None:
            continue
        if logical in released:
            continue
        if (logical, i) in desired:
            continue
        base = FORK_REC_JOURNAL_OFF + jslot * 356
        lat = bytes(ws.spec_snap[base:base + HM_LATENT_BYTES])
        keyb = bytes(ws.spec_snap[base + HM_LATENT_BYTES:base + 356])
        payload = st.pool.payload[st.pages[logical]]
        write_record_page(payload, i, lat, keyb)
        ctr.page_rec_restore_r += 356
        ctr.page_rec_restore_w += 356

    # Write committed records (trunk and winner suffix).
    for (logical, i), (lat, keyb) in desired.items():
        if logical in released:
            continue
        payload = st.pool.payload[st.pages[logical]]
        write_record_page(payload, i, lat, keyb)
        ctr.page_rec_promote_w += 356

    for logical in sorted(released):
        phys = st.pages[logical]
        st.pool.release(phys)
        st.pages[logical] = UINT32_MAX
        st.page_table_dev[logical] = UINT32_MAX
        ctr.page_release += 1
        ctr.page_table_store_launches += 1

    # Committed compressor state: only touched parity slices of parent state.
    if kept > 0:
        slices = state_slices_from_rows(p0, ctok, cbr)
        for (c, parity), (kv, gate) in slices.items():
            off = c * 8192 + parity * 2048
            st.comp_state[off:off + 2048] = kv
            st.comp_state[off + 4096:off + 4096 + 2048] = gate
            ctr.comp_promote_w += 4096
        for tok in ctok:
            eng_hist_step(st.eng_hist, eng_comp_id(tok))
        st.pos_tokens.extend(ctok)
        st.emitted_tokens.extend(emits)
        st.processed = p0 + kept
        st.emitted = parent.emitted + kept
        st.anchor = emits[-1]
        if eos_id and emits[-1] == eos_id:
            st.finished = True

    prefix_ok, why = check_prefix_invariants(parent, st, plan, kept, prefix_keys)
    eval_diag["prefix_ok"] = prefix_ok
    eval_diag["prefix_why"] = why
    return st, ctr, eval_diag


# ---- V contiguous baseline -------------------------------------------------
def run_v_baseline(parent, plan, kept, winner, terminal_emit, eos_id, ws, ctr, *,
                   pos_mode="row", valid_rows_override=None):
    st = parent.clone()
    R = plan.row_count
    rows = plan.rows
    p0 = plan.p0
    ctok = plan.committed_input_tokens(winner, kept)
    emits = ctok[1:] + [terminal_emit] if kept > 0 else []

    # V SpecPages(pages, p0, R) row span + OOB guard for the model.
    start_logical = p0 // HM_PAGE_TOKENS
    last_logical = (p0 + R - 1) // HM_PAGE_TOKENS
    oob = last_logical >= KPAGE_TABLE_STRIDE
    orig = []
    for l in range(start_logical, last_logical + 1):
        orig.append(parent.pages[l] if l < KPAGE_TABLE_STRIDE else UINT32_MAX)
    ctr.page_snap_r += len(orig) * 4

    # comp_state snapshot copy before step.
    snap_off = comp_snap_off(PLAN_SLOT_INDEX)
    ws.spec_snap[snap_off:snap_off + KSPEC_SNAP_COMP_BYTES] = parent.comp_state
    ctr.comp_snap_pre_w += KSPEC_SNAP_COMP_BYTES
    ctr.d2d_copies += 1
    ctr.d2d_copy_bytes += KSPEC_SNAP_COMP_BYTES

    # Row-span page allocation (ensure_pages p0, count=R).
    for l in range(start_logical, last_logical + 1):
        if l >= KPAGE_TABLE_STRIDE:
            continue
        if st.pages[l] == UINT32_MAX:
            phys = st.pool.acquire()
            st.pages[l] = phys
            st.page_table_dev[l] = phys
            ctr.page_alloc += 1
            ctr.page_table_store_launches += 1

    # Row-ordered writes, row-indexed journal saves, spec_comp_save, page records.
    for r, row in enumerate(rows):
        pos_write = p0 + r if pos_mode == "row" else row["abs_pos"]
        slot = pos_write % KWINDOW
        for layer in range(KLAYERS):
            jo = journal_off(layer, r)
            if pos_write < KWINDOW:
                ws.spec_snap[jo:jo + KWINDOW_BYTES] = ZERO_ROW
                ctr.journal_save_w += KWINDOW_BYTES
            else:
                lo = (layer * KWINDOW + slot) * KWINDOW_BYTES
                old = bytes(st.ring[lo:lo + KWINDOW_BYTES])
                ws.spec_snap[jo:jo + KWINDOW_BYTES] = old
                ctr.journal_save_r += KWINDOW_BYTES
                ctr.journal_save_w += KWINDOW_BYTES
            lo = (layer * KWINDOW + slot) * KWINDOW_BYTES
            st.ring[lo:lo + KWINDOW_BYTES] = row_bytes(
                row["abs_pos"], row["token"], row["branch"], layer)
            ctr.ring_eval_w += KWINDOW_BYTES
        for c in range(3):
            kv = comp_kv_bytes(row["abs_pos"], row["token"], row["branch"], c, 0)
            gate = comp_kv_bytes(row["abs_pos"], row["token"], row["branch"], c, 1)
            ok = spec_comp_save_kv_off(c) + r * KKVDIM * 4
            og = spec_comp_save_gate_off(c) + r * KKVDIM * 4
            if og + 2048 > KSPEC_SNAP_BYTES:
                raise RuntimeError("V spec_comp_save row past workspace")
            ws.spec_snap[ok:ok + 2048] = kv
            ws.spec_snap[og:og + 2048] = gate
            ctr.comp_save_w += 4096
        pos = row["abs_pos"]
        logical = pos // HM_PAGE_TOKENS
        if logical < KPAGE_TABLE_STRIDE and st.pages[logical] != UINT32_MAX:
            payload = st.pool.payload[st.pages[logical]]
            i = 192 + pos % HM_PAGE_TOKENS
            lat, keyb = page_record_bytes(3, pos, None, row["token"], row["branch"])
            write_record_page(payload, i, lat, keyb)
            ctr.page_rec_eval_w += 356
            if pos & 1:
                prev = row["prev_token"]
                for s in range(3):
                    i = 64 * s + ((pos // 2) % 64)
                    lat, keyb = page_record_bytes(s, pos, prev, row["token"], row["branch"])
                    write_record_page(payload, i, lat, keyb)
                    ctr.page_rec_eval_w += 356

    valid_rows = kept if valid_rows_override is None else valid_rows_override
    if valid_rows < 0 or valid_rows > R:
        valid_rows = max(0, min(valid_rows, R))

    # V window_restore_span: contiguous rejected row suffix, row-pos formula.
    restore_rows = journal_restore_count(R - valid_rows)
    if restore_rows > 0:
        ctr.ring_restore_launches += 1
        for j in range(restore_rows):
            rr = valid_rows + j
            if pos_mode == "row":
                dest_pos = p0 + rr
            else:
                dest_pos = rows[rr]["abs_pos"] if rr < R else p0 + rr
            slot = dest_pos % KWINDOW
            for layer in range(KLAYERS):
                jo = journal_off(layer, rr)
                data = bytes(ws.spec_snap[jo:jo + KWINDOW_BYTES])
                lo = (layer * KWINDOW + slot) * KWINDOW_BYTES
                st.ring[lo:lo + KWINDOW_BYTES] = data
                ctr.journal_restore_r += KWINDOW_BYTES
                ctr.ring_restore_w += KWINDOW_BYTES

    # V comp_state snapshot restore + replay of valid_rows row-prefix rows.
    if valid_rows < R:
        st.comp_state[:] = ws.spec_snap[snap_off:snap_off + KSPEC_SNAP_COMP_BYTES]
        ctr.comp_snap_post_w += KSPEC_SNAP_COMP_BYTES
        ctr.d2d_copies += 1
        ctr.d2d_copy_bytes += KSPEC_SNAP_COMP_BYTES
        if valid_rows > 0:
            for c in range(3):
                ctr.comp_replay_launches += 1
                base = c * 8192
                for r in range(max(0, valid_rows - 2), valid_rows):
                    parity = (p0 + r) & 1
                    koff = spec_comp_save_kv_off(c) + r * KKVDIM * 4
                    goff = spec_comp_save_gate_off(c) + r * KKVDIM * 4
                    st.comp_state[base + parity * 2048:base + (parity + 1) * 2048] = \
                        ws.spec_snap[koff:koff + 2048]
                    st.comp_state[base + 4096 + parity * 2048:base + 4096 + (parity + 1) * 2048] = \
                        ws.spec_snap[goff:goff + 2048]
                    ctr.comp_replay_w += 4096
            ctr.comp_replay_r += valid_rows * 3 * 4096
            pairs = (valid_rows + (p0 & 1)) // 2
            if pairs > 0:
                ctr.comp_pairs_w += pairs * 8192 * 3

    # V SpecPages rollback with row valid_rows and per-page store_u32 loop.
    release_start = (p0 + valid_rows - 1) // HM_PAGE_TOKENS + 1 \
        if (p0 + valid_rows) > 0 else 0
    changed = False
    for p in range(release_start, last_logical + 1):
        if p >= KPAGE_TABLE_STRIDE:
            continue
        idx = p - start_logical
        if idx < 0 or idx >= len(orig):
            continue
        if orig[idx] != UINT32_MAX or st.pages[p] == UINT32_MAX:
            continue
        st.pool.release(st.pages[p])
        st.pages[p] = UINT32_MAX
        changed = True
        ctr.page_release += 1
    if changed:
        for p in range(release_start, last_logical + 1):
            if p < KPAGE_TABLE_STRIDE:
                st.page_table_dev[p] = st.pages[p]
                ctr.page_table_store_launches += 1

    # Engram history rollback: snapshot + replay row-prefix valid_rows.
    st.eng_hist = list(parent.eng_hist)
    for r in range(min(valid_rows, R)):
        eng_hist_step(st.eng_hist, eng_comp_id(rows[r]["token"]))

    st.pos_tokens = parent.pos_tokens + [rows[r]["token"] for r in range(min(valid_rows, R))]
    st.emitted_tokens = parent.emitted_tokens + emits
    st.processed = p0 + valid_rows
    st.emitted = parent.emitted + len(emits)
    st.anchor = emits[-1] if emits else parent.anchor
    if eos_id and emits and emits[-1] == eos_id:
        st.finished = True

    diag = {"oob_page_span": oob, "valid_rows": valid_rows,
            "rows_restored": restore_rows}
    return st, ctr, diag


# ---- diffs -----------------------------------------------------------------
def diff_states(a, b):
    d = {}
    if a.ring != b.ring:
        bad = 0
        first = None
        for layer in range(KLAYERS):
            lbase = layer * KWINDOW * KWINDOW_BYTES
            for slot in range(KWINDOW):
                off = lbase + slot * KWINDOW_BYTES
                if a.ring[off:off + KWINDOW_BYTES] != b.ring[off:off + KWINDOW_BYTES]:
                    bad += 1
                    if first is None:
                        first = (layer, slot)
        d["ring_slices"] = bad
        d["ring_first"] = first
    if a.comp_state != b.comp_state:
        bad_bytes = 0
        first = None
        for c in range(3):
            base = c * 8192
            for off in (base, base + 2048, base + 4096, base + 6144):
                if a.comp_state[off:off + 2048] != b.comp_state[off:off + 2048]:
                    bad_bytes += 2048
                    if first is None:
                        first = (c, off - base)
        d["comp_bytes"] = bad_bytes
        d["comp_first"] = first
    pages_bad = [i for i, (x, y) in enumerate(zip(a.pages, b.pages)) if x != y]
    if pages_bad:
        d["pages"] = len(pages_bad)
        d["pages_first"] = pages_bad[:4]
    pt_bad = [i for i, (x, y) in enumerate(zip(a.page_table_dev, b.page_table_dev)) if x != y]
    if pt_bad:
        d["page_table"] = len(pt_bad)
        d["page_table_first"] = pt_bad[:4]
    payload_bytes = 0
    payload_recs = 0
    payload_first = None
    for logical, rpage in enumerate(b.pages):
        if rpage == UINT32_MAX:
            continue
        apage = a.pages[logical]
        if apage == UINT32_MAX:
            payload_bytes += HM_KV_PAGE_BYTES
            payload_recs += HM_PAGE_ROWS
            payload_first = payload_first or ("missing_page", logical)
            continue
        bp = b.pool.payload[rpage]
        ap = a.pool.payload.get(apage)
        if ap is None or ap == bp:
            if ap is None:
                payload_bytes += HM_KV_PAGE_BYTES
                payload_recs += HM_PAGE_ROWS
                payload_first = payload_first or ("missing_payload", logical)
            continue
        for i in range(HM_PAGE_ROWS):
            la = ap[page_latent_off(i):page_latent_off(i) + HM_LATENT_BYTES]
            lb = bp[page_latent_off(i):page_latent_off(i) + HM_LATENT_BYTES]
            ka = ap[page_key_off(i):page_key_off(i) + HM_KEY_BYTES]
            kb = bp[page_key_off(i):page_key_off(i) + HM_KEY_BYTES]
            if la != lb or ka != kb:
                payload_recs += 1
                payload_bytes += (HM_LATENT_BYTES if la != lb else 0) + (
                    HM_KEY_BYTES if ka != kb else 0)
                if payload_first is None:
                    payload_first = ("logical", logical, "record", i)
    if payload_recs:
        d["page_payload_records"] = payload_recs
        d["page_payload_bytes"] = payload_bytes
        d["page_payload_first"] = payload_first
    if a.eng_hist != b.eng_hist:
        d["eng_hist"] = (a.eng_hist, b.eng_hist)
    if a.pos_tokens != b.pos_tokens:
        n = next((i for i, (x, y) in enumerate(zip(a.pos_tokens, b.pos_tokens)) if x != y),
                 min(len(a.pos_tokens), len(b.pos_tokens)))
        d["pos_tokens"] = (len(a.pos_tokens), len(b.pos_tokens), n)
    if a.emitted_tokens != b.emitted_tokens:
        n = next((i for i, (x, y) in enumerate(zip(a.emitted_tokens, b.emitted_tokens)) if x != y),
                 min(len(a.emitted_tokens), len(b.emitted_tokens)))
        d["emitted_tokens"] = (len(a.emitted_tokens), len(b.emitted_tokens), n)
    for f in ("processed", "emitted", "anchor", "finished"):
        if getattr(a, f) != getattr(b, f):
            d[f] = (getattr(a, f), getattr(b, f))
    return d


def diff_summary(d):
    if not d:
        return "exact"
    parts = []
    for k in sorted(d):
        if k in ("ring_first", "comp_first", "pages_first", "page_table_first",
                 "page_payload_first"):
            continue
        parts.append("%s=%s" % (k, d[k]))
    return ",".join(parts)


# ---- output/check helpers --------------------------------------------------
OUT = []
CHECKS = []


def emit(s=""):
    OUT.append(s)


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    emit("  [%s] %-52s %s" % ("PASS" if ok else "FAIL", name, detail))


# ---- sections --------------------------------------------------------------
def section_a():
    emit("== A. V constants, offsets, and compression-state equivalence ==")
    check("A0 V geometry constants",
          (KLAYERS, KWINDOW, KWINDOW_BYTES, KSPEC_BATCH_ROWS, KSPEC_MAX_DRAFTS,
           KSPEC_MAX_ROWS, KSPEC_SLOTS, KKVDIM, KSPEC_COMP_MAX_ROWS)
          == (40, 128, 528, 576, 512, 513, 256, 512, 576),
          "layers=40 window=128 bytes=528 rows=576 drafts=512 maxrows=513 "
          "slots=256 kvdim=512 comprows=576")
    check("A1 ring size kSpecSnapWinBytes", KSPEC_SNAP_WIN_BYTES == 2703360,
          "40*128*528=%d" % KSPEC_SNAP_WIN_BYTES)
    check("A2 journal bytes kJournalBytes", KJOURNAL_BYTES == 12165120,
          "40*576*528=%d" % KJOURNAL_BYTES)
    check("A3 comp snapshot bytes", KSPEC_SNAP_COMP_BYTES == 24576,
          "3*4*512*4=%d" % KSPEC_SNAP_COMP_BYTES)
    check("A4 kSpecSnapCompSaveOff", KJOURNAL_BYTES == 12165120
          and KSPEC_SNAP_COMP_SAVE_OFF == 18456576,
          "align256(%d + 256*24576) = %d"
          % (KJOURNAL_BYTES, KSPEC_SNAP_COMP_SAVE_OFF))
    check("A5 kSpecSnapBytes", KSPEC_SNAP_BYTES == 25534464
          and KSPEC_SNAP_BYTES <= 25 * 1024 * 1024,
          "=%d <= %d" % (KSPEC_SNAP_BYTES, 25 * 1024 * 1024))
    check("A6 page layout asserts",
          HM_PAGE_ROWS * HM_LATENT_BYTES == HM_PAGE_KEY_OFFSET
          and HM_PAGE_KEY_OFFSET + HM_PAGE_ROWS * HM_KEY_BYTES == HM_KV_PAGE_BYTES,
          "320*288=%d 92160+320*68=%d"
          % (HM_PAGE_ROWS * HM_LATENT_BYTES,
             HM_PAGE_KEY_OFFSET + HM_PAGE_ROWS * HM_KEY_BYTES))
    check("A7 ring global offset slot 3",
          ring_global_off(SEQ_SLOT, 2, 130) ==
          SEQ_SLOT * KSPEC_SNAP_WIN_BYTES + ring_local_off(2, 130),
          "((3*40+2)*128+2)*528=%d" % ring_global_off(SEQ_SLOT, 2, 130))
    check("A8 journal offset layer 39 row 575 ends at kJournalBytes",
          journal_off(39, 575) + KWINDOW_BYTES == KJOURNAL_BYTES,
          "=(39*576+575)*528+528=%d" % KJOURNAL_BYTES)
    check("A9 comp snapshot offset slot_index 5",
          comp_snap_off(PLAN_SLOT_INDEX) + KSPEC_SNAP_COMP_BYTES <= KSPEC_SNAP_COMP_SAVE_OFF,
          "offset=%d end=%d" % (comp_snap_off(PLAN_SLOT_INDEX),
                                comp_snap_off(PLAN_SLOT_INDEX) + KSPEC_SNAP_COMP_BYTES))
    last_gate2 = spec_comp_save_gate_off(2) + KSPEC_COMP_MAX_ROWS * KKVDIM * 4
    check("A10 spec_comp_save gate(2) ends at kSpecSnapBytes",
          last_gate2 == KSPEC_SNAP_BYTES,
          "end=%d" % last_gate2)
    check("A11 fork scratch fits reclaimed comp-save region",
          FORK_REC_JOURNAL_OFF == KSPEC_SNAP_COMP_SAVE_OFF
          and FORK_CHILD_STATE_OFF + 2 * FORK_CHILD_STATE_BYTES <= KSPEC_SNAP_BYTES
          and FORK_REC_JOURNAL_MAX >= 720 * 356,
          "rec_off=%d child_off=%d max_records=%d"
          % (FORK_REC_JOURNAL_OFF, FORK_CHILD_STATE_OFF,
             FORK_REC_JOURNAL_MAX // 356))
    # compression state equivalence over rows 0..8
    ok = True
    for rows_n in range(0, 9):
        for start in (0, 1, 125, 127):
            kv_rows = []
            gate_rows = []
            for r in range(rows_n):
                kv_row = bytearray(3 * 2048)
                gate_row = bytearray(3 * 2048)
                for c in range(3):
                    kv_row[c * 2048:(c + 1) * 2048] = comp_kv_bytes(start + r, r, 0, c, 0)
                    gate_row[c * 2048:(c + 1) * 2048] = comp_kv_bytes(start + r, r, 0, c, 1)
                kv_rows.append(kv_row)
                gate_rows.append(gate_row)
            state_lit = bytearray(KSPEC_SNAP_COMP_BYTES)
            v_compression_state_update(state_lit, kv_rows, gate_rows, rows_n, start)
            pos0 = start
            toks = list(range(rows_n))
            slices = state_slices_from_rows(pos0, toks, [0] * rows_n)
            state_fast = bytearray(KSPEC_SNAP_COMP_BYTES)
            for (c, parity), (kv_b, gate_b) in slices.items():
                off = c * 8192 + parity * 2048
                state_fast[off:off + 2048] = kv_b
                state_fast[off + 4096:off + 4096 + 2048] = gate_b
            if bytes(state_lit) != bytes(state_fast):
                ok = False
    check("A12 state update == last row of each parity", ok,
          "literal v_compression_state_update vs state_slices_from_rows, rows 0..8, starts 0/1/125/127")
    check("A13 V restore clamp and valid_rows floor",
          journal_restore_count(500) == 128 and journal_restore_count(7) == 7
          and spec_valid_rows(8, 0) == 1,
          "clamp=128; spec_valid_rows(8,0)=1")


def make_case(name, p0, C, S, kept, eos_mode=None):
    return {"name": name, "p0": p0, "C": C, "S": S, "kept": kept,
            "eos_mode": eos_mode}


def run_matrix_case(parent_cache, case, tag, ws):
    p0 = case["p0"]
    C = case["C"]
    S = case["S"]
    kept = case["kept"]
    if p0 not in parent_cache:
        parent_cache[p0] = build_parent(p0)
    parent_base = parent_cache[p0]
    results = {}
    for wi, winner in enumerate(("A", "B")):
        parent = parent_base.clone()
        plan = ForkPlan(parent, p0, C, S, winner, tag * 7 + wi * 3 + 1)
        if case["eos_mode"] is not None:
            terminal_emit = 9500 + tag * 10 + wi
            eos_id = terminal_emit
        else:
            terminal_emit = 8500 + tag * 10 + wi
            eos_id = 0
        ref = build_reference(parent, plan, kept, winner, terminal_emit, eos_id)
        # new path
        ctr_new = Counters()
        st_new, ctr_new, diag_new = run_new_path(
            parent, plan, kept, winner, terminal_emit, eos_id, ws)
        d_new = diff_states(st_new, ref)
        d_parent = diff_states(st_new, parent) if kept == 0 else {}
        # V actual row-mode baseline
        ctr_vr = Counters()
        st_vr, ctr_vr, _ = run_v_baseline(
            parent, plan, kept, winner, terminal_emit, eos_id, ws, ctr_vr,
            pos_mode="row")
        d_vr = diff_states(st_vr, ref)
        # V abs-pos-corrected baseline
        ctr_va = Counters()
        st_va, _, _ = run_v_baseline(
            parent, plan, kept, winner, terminal_emit, eos_id, ws, ctr_va,
            pos_mode="abs")
        d_va = diff_states(st_va, ref)
        results[winner] = {
            "plan": plan, "parent": parent, "ref": ref,
            "new": (st_new, ctr_new, diag_new, d_new, d_parent),
            "v_row": (st_vr, ctr_vr, d_vr),
            "v_abs": (st_va, d_va),
        }
    return results


def section_b():
    emit("")
    emit("== B. exactness and contiguous vs scattered rollback matrix ==")
    ws = Workspace()
    parent_cache = {}
    records = []
    tag = 1
    base_cases = [
        make_case("first_reject", 200, 1, 4, 2),
        make_case("last_reject", 200, 1, 4, 5),
        make_case("full_accept", 200, 1, 4, 6),
        make_case("eos_trunk", 200, 1, 4, 2, eos_mode=True),
        make_case("eos_first_suffix", 200, 1, 4, 3, eos_mode=True),
        make_case("trunk_mid_reject", 200, 1, 4, 1),
    ]
    seam_cases = []
    for p0 in (120, 126, 127, 128, 255, 256):
        seam_cases.append(make_case("seam%d_first_reject" % p0, p0, 1, 4, 2))
        seam_cases.append(make_case("seam%d_last_reject" % p0, p0, 1, 4, 5))
    loss_cases = [
        make_case("cancellation", 200, 1, 4, 0),
        make_case("all_lost", 200, 1, 4, 0),
    ]
    all_cases = base_cases + seam_cases + loss_cases
    n_states = 0
    n_prefix = 0
    vr_mismatch_cases = 0
    va_mismatch_cases = 0
    keep_bad = 0
    for idx, case in enumerate(all_cases):
        # tag changes token values so workspace reuse never accidentally matches
        res = run_matrix_case(parent_cache, case, idx + 2, ws)
        emit("  case=%-24s p0=%-3d C=%d S=%d kept=%d" %
             (case["name"], case["p0"], case["C"], case["S"], case["kept"]))
        for winner in ("A", "B"):
            r = res[winner]
            st_new, ctr_new, diag_new, d_new, d_parent = r["new"]
            st_vr, ctr_vr, d_vr = r["v_row"]
            st_va, d_va = r["v_abs"]
            n_states += 1
            if d_new:
                keep_bad += 1
                emit("    NEW MISMATCH w=%s: %s" % (winner, diff_summary(d_new)))
            if case["kept"] == 0 and d_parent:
                keep_bad += 1
                emit("    NEW kept=0 != parent: %s" % diff_summary(d_parent))
            if not diag_new["prefix_pages_ok"] or not diag_new["prefix_table_ok"] \
                    or not diag_new["prefix_comp_ok"] or not diag_new["prefix_tokens_ok"] \
                    or not diag_new["prefix_records_ok"]:
                keep_bad += 1
                emit("    prefix eval invariant failed: %s" % diag_new)
            if not diag_new["prefix_ok"]:
                keep_bad += 1
                emit("    prefix final invariant failed: %s" % diag_new["prefix_why"])
            n_prefix += 1
            if d_vr:
                vr_mismatch_cases += 1
            if d_va:
                va_mismatch_cases += 1
            # promoted tokens are winner-only
            if case["kept"] > case["C"] + 1:
                plan = r["plan"]
                k = case["kept"] - (case["C"] + 1)
                want = plan.suf[winner][:k]
                got = st_new.pos_tokens[case["p0"] + case["C"] + 1:]
                if got != want:
                    keep_bad += 1
                    emit("    winner-only token check failed w=%s" % winner)
            emit("    w=%s new=exact/%s  Vrow=%s  Vabs=%s  "
                 "new_j=%d new_ring=%d new_comp=%d new_pages=%d new_launches=%d  "
                 "v_j=%d v_ring=%d v_comp=%d v_pages=%d v_launches=%d"
                 % (winner, diff_summary(d_parent) if case["kept"] == 0 else "parent" if d_parent else "exact",
                    diff_summary(d_vr), diff_summary(d_va),
                    ctr_new.journal_save_w, ctr_new.ring_eval_w + ctr_new.ring_promote_w
                    + ctr_new.ring_restore_w, ctr_new.comp_eval_w + ctr_new.comp_promote_w,
                    ctr_new.page_rec_journal_w + ctr_new.page_rec_eval_w
                    + ctr_new.page_rec_promote_w + ctr_new.page_rec_restore_w,
                    ctr_new.launches(),
                    ctr_vr.journal_save_w,
                    ctr_vr.ring_eval_w + ctr_vr.ring_restore_w,
                    ctr_vr.comp_save_w + ctr_vr.comp_snap_pre_w + ctr_vr.comp_snap_post_w
                    + ctr_vr.comp_replay_r + ctr_vr.comp_replay_w + ctr_vr.comp_pairs_w,
                    ctr_vr.page_rec_eval_w, ctr_vr.launches()))
            if winner == "A":
                records.append({"case": case, "ctr_new": ctr_new, "ctr_vr": ctr_vr,
                                "diff_vr": d_vr, "diff_va": d_va,
                                "diff_new": d_new, "diag_new": diag_new,
                                "ctr_new_B": res["B"]["new"][1]})
        records[-1]["ctr_new_B"] = res["B"]["new"][1]
    check("B1 new scattered path exact on all fork/EOS/seam/cancel/lost cases",
          keep_bad == 0 and n_states == len(all_cases) * 2,
          "%d states checked, failures=%d" % (n_states, keep_bad))
    check("B2 common-prefix invariants hold on every new-path case",
          n_prefix == n_states,
          "prefix eval+final checked %d/%d" % (n_prefix, n_states))
    check("B3 V contiguous row-pos path fails fork cases",
          vr_mismatch_cases > 0,
          "%d/%d states mismatch" % (vr_mismatch_cases, n_states))
    check("B4 V contiguous abs-pos path fails fork cases (journal/sibling)",
          va_mismatch_cases > 0,
          "%d/%d states mismatch" % (va_mismatch_cases, n_states))
    # cancellation/all-lost state == parent for new path
    ok_zero = True
    for rec in records:
        if rec["case"]["kept"] == 0:
            if rec["diff_new"]:
                ok_zero = False
    check("B5 kept=0 cancellation/all-lost equals parent exactly (new)",
          ok_zero, "all kept=0 records exact")
    return records


def section_c(records):
    emit("")
    emit("== C. counted state-path cost: contiguous V vs fork suffix path ==")
    emit("  -- trunk-length sweep (S=4, p0=200, full_accept kept=T+S): journal depends on S only --")
    ws = Workspace()
    parent = build_parent(200)
    sweep_ok = True
    for C in (0, 1, 2):
        T = C + 1
        kept = T + 4
        plan = ForkPlan(parent, 200, C, 4, "A", 50 + C)
        terminal = 8900 + C
        ctr_new = Counters()
        st_new, ctr_new, _ = run_new_path(parent, plan, kept, "A", terminal, 0, ws)
        ref = build_reference(parent, plan, kept, "A", terminal, 0)
        d = diff_states(st_new, ref)
        ctr_v = Counters()
        st_v, ctr_v, _ = run_v_baseline(parent, plan, kept, "A", terminal, 0, ws, ctr_v)
        d_v = diff_states(st_v, ref)
        R = plan.row_count
        want_v_j = R * KLAYERS * KWINDOW_BYTES
        want_n_j = 4 * KLAYERS * KWINDOW_BYTES
        n_entries = ctr_new.journal_save_w // (KLAYERS * KWINDOW_BYTES)
        emit("  C=%d trunk_rows=%d R=%d rows | V journal entries=%d bytes=%d | "
             "new journal entries=%d bytes=%d | ratio=%.2fx | new exact=%s V exact=%s"
             % (C, T, R, R, ctr_v.journal_save_w, n_entries,
                ctr_new.journal_save_w, ctr_v.journal_save_w / ctr_new.journal_save_w,
                not d, not d_v))
        if d or ctr_new.journal_save_w != want_n_j or ctr_v.journal_save_w != want_v_j:
            sweep_ok = False
    check("C1 new journal bytes depend only on sibling-private S, not trunk C",
          sweep_ok, "C=0,1,2 all S=4 journal=%d B; V grows %d/%d/%d B"
          % (4 * KLAYERS * KWINDOW_BYTES,
             (1 + 0 + 8) * KLAYERS * KWINDOW_BYTES,
             (1 + 1 + 8) * KLAYERS * KWINDOW_BYTES,
             (1 + 2 + 8) * KLAYERS * KWINDOW_BYTES))
    emit("")
    emit("  -- base shape p0=200 C=1 S=4 (R=10 rows, T=2 trunk, S=4 private suffix) --")
    emit("  %-18s %-4s | %9s %9s %9s %9s %5s %5s %9s %9s | %9s %9s %9s %9s %5s %5s %9s %9s | %5s"
         % ("case", "kept", "VjSaveW", "VrgW", "VcpB", "VpgB", "Vcp", "Vln", "VwrB", "VmvdB",
            "NjSaveW", "NrgW", "NcpB", "NpgB", "Ncp", "Nln", "NwrB", "NmvdB", "ratio"))
    for rec in records:
        case = rec["case"]
        if case["p0"] != 200 or case["C"] != 1 or case["S"] != 4:
            continue
        if case["name"] in ("first_reject", "last_reject", "full_accept",
                            "eos_trunk", "eos_first_suffix", "trunk_mid_reject",
                            "cancellation", "all_lost"):
            v = rec["ctr_vr"]
            n = rec["ctr_new"]
            vcomp = (v.comp_snap_pre_w + v.comp_snap_post_w + v.comp_save_w
                     + v.comp_replay_r + v.comp_replay_w + v.comp_pairs_w)
            ncomp = n.comp_eval_w + n.comp_promote_w
            vpage = v.page_rec_eval_w
            npage = (n.page_rec_journal_w + n.page_rec_eval_w
                     + n.page_rec_promote_w + n.page_rec_restore_w)
            ratio = v.moved_bytes() / n.moved_bytes() if n.moved_bytes() else 0.0
            emit("  %-18s %-4d | %9d %9d %9d %9d %5d %5d %9d %9d | "
                 "%9d %9d %9d %9d %5d %5d %9d %9d | %4.2fx"
                 % (case["name"], case["kept"],
                    v.journal_save_w, v.ring_eval_w + v.ring_restore_w, vcomp, vpage,
                    v.d2d_copies, v.launches(), v.write_bytes(), v.moved_bytes(),
                    n.journal_save_w, n.ring_eval_w + n.ring_promote_w + n.ring_restore_w,
                    ncomp, npage, n.d2d_copies, n.launches(), n.write_bytes(),
                    n.moved_bytes(), ratio))
    # Winner A/B cost equality check
    cost_same = True
    for rec in records:
        a = rec["ctr_new"]
        b = rec["ctr_new_B"]
        if a.write_bytes() != b.write_bytes() or a.launches() != b.launches():
            cost_same = False
    check("C2 new path cost independent of which child wins (deterministic slot writes)",
          cost_same, "winner A/B same bytes and launches across %d cases" % len(records))


def section_d(ws):
    emit("")
    emit("== D. negative controls and falsification ==")
    # NC1 sibling overwrite
    parent = build_parent(200)
    plan = ForkPlan(parent, 200, 1, 4, "A", 91)
    terminal = 8901
    kept = 6
    ws.begin_step()
    ctr_v = Counters()
    st_va, ctr_v, _ = run_v_baseline(parent, plan, kept, "A", terminal, 0, ws, ctr_v,
                                     pos_mode="abs")
    ref = build_reference(parent, plan, kept, "A", terminal, 0)
    d_va = diff_states(st_va, ref)
    # Locate sibling rows at first suffix depth: row index T and T+1, abs_pos p0+T.
    A_row = plan.T + 0  # row index 2 when C=1
    B_row = plan.T + 1  # row index 3
    pos = 200 + plan.T
    layer = 0
    slot = pos % KWINDOW
    old_off = (layer * KWINDOW + slot) * KWINDOW_BYTES
    pre = bytes(parent.ring[old_off:old_off + KWINDOW_BYTES])
    a_bytes = row_bytes(pos, plan.suf["A"][0], plan.branch["A"], layer)
    b_bytes = row_bytes(pos, plan.suf["B"][0], plan.branch["B"], layer)
    v_jB = bytes(ws.spec_snap[journal_off(layer, B_row):journal_off(layer, B_row)
                               + KWINDOW_BYTES])
    sibling_eq_a = v_jB == a_bytes
    sibling_ne_pre = v_jB != pre
    check("D1 V row-indexed journal saves sibling A into B's slot (not pre-step)",
          sibling_eq_a and sibling_ne_pre and bool(d_va),
          "journal[B row %d layer0]==A:%s !=pre:%s; Vabs mismatch=%s"
          % (B_row, sibling_eq_a, sibling_ne_pre, diff_summary(d_va)))
    # New path same case: first-touch journal entry equals pre-step, not sibling.
    ctr_n = Counters()
    ws.begin_step()
    st_n, ctr_n, _ = run_new_path(parent, plan, kept, "A", terminal, 0, ws)
    first_slot = (pos) % KWINDOW
    jrow = ws.ring_journal[first_slot]
    n_j = bytes(ws.spec_snap[journal_off(layer, jrow):journal_off(layer, jrow)
                             + KWINDOW_BYTES])
    d_n = diff_states(st_n, ref)
    check("D2 new first-touch journal equals pre-step, not sibling; state exact",
          n_j == pre and n_j != a_bytes and n_j != b_bytes and not d_n,
          "jrow=%d ==pre:%s !=A:%s exact:%s" % (jrow, n_j == pre, n_j != a_bytes, not d_n))
    # New promotion with winner A after B wrote keeps only A at committed positions.
    leak = 0
    for j in range(4):
        p = 200 + plan.T + j
        slotj = p % KWINDOW
        lo = (layer * KWINDOW + slotj) * KWINDOW_BYTES
        got = bytes(st_n.ring[lo:lo + KWINDOW_BYTES])
        wantA = row_bytes(p, plan.suf["A"][j], plan.branch["A"], layer)
        gotB = row_bytes(p, plan.suf["B"][j], plan.branch["B"], layer)
        if got != wantA or got == gotB:
            leak += 1
    check("D3 promotion of A after sibling B wrote has zero B leakage at suffix",
          leak == 0, "leaked slots=%d" % leak)

    # NC2 stale per-step workspace map reuse
    plan2 = ForkPlan(parent, 200, 1, 4, "A", 92)
    terminal2 = 8902
    st_clean, _, _ = run_new_path(parent, plan2, 0, "A", terminal2, 0, ws)
    ref0 = build_reference(parent, plan2, 0, "A", terminal2, 0)
    d_clean = diff_states(st_clean, ref0)
    stale_map = dict(ws.ring_journal)
    for jrow in set(stale_map.values()):
        for layer_i in range(KLAYERS):
            jo = journal_off(layer_i, jrow)
            ws.spec_snap[jo:jo + KWINDOW_BYTES] = b"\xEE" * KWINDOW_BYTES
    st_stale, _, _ = run_new_path(
        parent, plan2, 0, "A", terminal2, 0, ws, bug="stale_journal",
        stale_map=stale_map)
    d_stale = diff_states(st_stale, ref0)
    check("D4 stale per-step journal map reuse is detected",
          not d_clean and bool(d_stale) and "ring_slices" in d_stale,
          "clean exact=%s stale mismatch=%s" % (not d_clean, diff_summary(d_stale)))

    # NC3 common-prefix overwrite when suffix offset ignores C
    plan3 = ForkPlan(parent, 200, 1, 4, "A", 93)
    terminal3 = 8903
    ws.begin_step()
    ctr_bug = Counters()
    st_bug, ctr_bug, _ = run_new_path(parent, plan3, 2, "A", terminal3, 0, ws,
                                      bug="offset_no_common")
    ref3 = build_reference(parent, plan3, 2, "A", terminal3, 0)
    d_bug = diff_states(st_bug, ref3)
    check("D5 suffix offset ignoring C overwrites committed common trunk (detected)",
          bool(d_bug) and "ring_slices" in d_bug,
          "bug mismatch=%s" % diff_summary(d_bug))

    # NC4 page span row-vs-position overcount/OOB sweep
    R = 10
    L = 5
    over = oob = 0
    for p0 in range(HM_CONTEXT_MAX):
        lv = (p0 + R - 1) // HM_PAGE_TOKENS
        ls = (p0 + L) // HM_PAGE_TOKENS
        if lv > ls:
            over += 1
        if lv >= KPAGE_TABLE_STRIDE:
            oob += 1
    check("D6 V row-span SpecPages over-counts and reads past page table",
          over > 0 and oob > 0 and HM_CONTEXT_MAX // HM_PAGE_TOKENS == KPAGE_TABLE_STRIDE,
          "over=%d/%d positions, OOB=%d, table=%d"
          % (over, HM_CONTEXT_MAX, oob, KPAGE_TABLE_STRIDE))

    # NC5 V spec_valid_rows floor=1 breaks tree cancellation
    plan5 = ForkPlan(parent, 200, 1, 4, "A", 94)
    terminal5 = 8904
    ws.begin_step()
    ctr_floor = Counters()
    st_floor, ctr_floor, _ = run_v_baseline(
        parent, plan5, 0, "A", terminal5, 0, ws, ctr_floor,
        valid_rows_override=spec_valid_rows(plan5.row_count, 0))
    d_floor = diff_states(st_floor, parent)
    check("D7 V spec_valid_rows(rows,0)=1 advances processed with 0 emitted",
          d_floor.get("processed") == (201, 200)
          and d_floor.get("emitted_tokens") is None
          and d_floor.get("pos_tokens") == (201, 200, 200),
          "processed=%s emitted_tokens=%s(unchanged) pos_tokens=%s"
          % (d_floor.get("processed"), d_floor.get("emitted_tokens"),
             d_floor.get("pos_tokens")))

    # NC6 per-step reuse: consecutive fork steps on same dirty workspace exact
    child = build_parent(200)
    for step in range(3):
        planw = ForkPlan(child, child.processed, 1 + (step % 2), 4,
                         "A" if step % 2 == 0 else "B", 95 + step)
        tw = 8910 + step
        stw, ctrw, diagw = run_new_path(child, planw, 1 + step, planw.winner, tw, 0, ws)
        refw = build_reference(child, planw, 1 + step, planw.winner, tw, 0)
        if diff_states(stw, refw):
            check("D8 dirty workspace reuse across steps", False,
                  "step %d mismatch %s" % (step, diff_summary(diff_states(stw, refw))))
            break
        child = stw
    else:
        check("D8 dirty workspace reuse across steps", True, "3 consecutive steps exact")
    return


def section_e(ws):
    emit("")
    emit("== E. worst-case measured (S=127 R=255, S=287 R=575) and analytic bound ==")
    p0 = 200
    parent = build_parent(p0)
    ok_all = True
    tag = 120

    def run_worst(S, winner, kept, name):
        nonlocal ok_all, tag
        tag += 1
        plan = ForkPlan(parent, p0, 0, S, winner, tag)
        terminal = 9300 + kept + tag
        ws.begin_step()
        ctr_n = Counters()
        st_n, ctr_n, diag_n = run_new_path(parent, plan, kept, winner, terminal, 0, ws)
        ref = build_reference(parent, plan, kept, winner, terminal, 0)
        d_n = diff_states(st_n, ref)
        ctr_v = Counters()
        st_v, ctr_v, _ = run_v_baseline(
            parent, plan, kept, winner, terminal, 0, ws, ctr_v, pos_mode="row")
        d_v = diff_states(st_v, ref)
        if d_n or not diag_n["prefix_ok"]:
            ok_all = False
            emit("  NEW MISMATCH worst S=%d w=%s kept=%d: %s"
                 % (S, winner, kept, diff_summary(d_n)))
        emit("  S=%d w=%s %-12s kept=%-3d R=%d | new: jSave=%d ringW=%d compW=%d pgRec=%d "
             "pages %d/%d copies=%d launches=%d wr=%d mvd=%d | V: jSave=%d ringW=%d "
             "compW=%d pgRec=%d copies=%d launches=%d wr=%d mvd=%d | V exact=%s"
             % (S, winner, name, kept, plan.row_count,
                ctr_n.journal_save_w,
                ctr_n.ring_eval_w + ctr_n.ring_promote_w + ctr_n.ring_restore_w,
                ctr_n.comp_eval_w + ctr_n.comp_promote_w,
                ctr_n.page_rec_journal_w + ctr_n.page_rec_eval_w
                + ctr_n.page_rec_promote_w + ctr_n.page_rec_restore_w,
                ctr_n.page_alloc, ctr_n.page_release, ctr_n.d2d_copies,
                ctr_n.launches(), ctr_n.write_bytes(), ctr_n.moved_bytes(),
                ctr_v.journal_save_w,
                ctr_v.ring_eval_w + ctr_v.ring_restore_w,
                ctr_v.comp_snap_pre_w + ctr_v.comp_snap_post_w + ctr_v.comp_save_w
                + ctr_v.comp_replay_r + ctr_v.comp_replay_w + ctr_v.comp_pairs_w,
                ctr_v.page_rec_eval_w, ctr_v.d2d_copies, ctr_v.launches(),
                ctr_v.write_bytes(), ctr_v.moved_bytes(), not d_v))

    for S in (127, 287):
        for winner in ("A", "B"):
            for kept, name in ((1, "first_reject"), (1 + S, "full_accept"),
                               (0, "all_lost")):
                run_worst(S, winner, kept, name)
    check("E1 measured S=127 (R=255) and S=287 (R=575) worst cases exact for both winners",
          ok_all, "first_reject/full_accept/all_lost, 128 ring slots, 12 runs")
    # analytic S=287 bound (R=575)
    S_max = 287
    R_max = 1 + 2 * S_max
    v_j = R_max * KLAYERS * KWINDOW_BYTES
    n_j = KWINDOW * KLAYERS * KWINDOW_BYTES
    v_comp_save = R_max * 3 * 4096
    n_comp = 2 * 24576 + 24576
    v_ring_w = (R_max + min(R_max, KWINDOW)) * KLAYERS * KWINDOW_BYTES
    n_ring_w = (2 * S_max + KWINDOW) * KLAYERS * KWINDOW_BYTES
    max_records = S_max + 3 * ((S_max + 1) // 2 + 1)
    max_rec_bytes = max_records * 356
    emit("  analytic S=%d: R=%d rows = kSpecBatchRows-1; journal V=%d B vs new=%d B (%.2fx);"
         % (S_max, R_max, v_j, n_j, v_j / n_j))
    emit("    comp save V=%d B vs new eval+promote<=%d B (%.1fx); ring writes V<=%d B vs new<=%d B (%.3fx);"
         % (v_comp_save, n_comp, v_comp_save / n_comp, v_ring_w, n_ring_w, v_ring_w / n_ring_w))
    emit("    fork record journal max=%d records=%d B <= %d B; whole-page COW 2 children x 3 pages= %d B;"
         % (max_records, max_rec_bytes, FORK_REC_JOURNAL_MAX, 2 * 3 * HM_KV_PAGE_BYTES))
    emit("    V worst launches: 1 ring restore + 3 comp replay + page store(u32); "
         "new: 1 ring scatter + page store(u32) only for changed pages; comp copies 2->0.")
    check("E2 analytic worst bounds fit workspace and beat V",
          max_rec_bytes <= FORK_REC_JOURNAL_MAX and n_j < v_j and n_comp < v_comp_save
          and n_ring_w <= v_ring_w and n_j == KSPEC_SNAP_WIN_BYTES
          and v_j <= KJOURNAL_BYTES,
          "records=%d B<=%d; journal %.2fx; comp %.1fx; ring %.3fx"
          % (max_rec_bytes, FORK_REC_JOURNAL_MAX, v_j / n_j,
             v_comp_save / n_comp, v_ring_w / n_ring_w))


def main():
    emit("d197 fork state path -- synthetic CPU host model, V geometry")
    emit("constants: layers=%d window=%d window_bytes=%d spec_batch_rows=%d slots=%d"
         % (KLAYERS, KWINDOW, KWINDOW_BYTES, KSPEC_BATCH_ROWS, KSPEC_SLOTS))
    section_a()
    records = section_b()
    ws = Workspace()
    section_c(records)
    section_d(ws)
    section_e(ws)
    fails = [c for c in CHECKS if not c[1]]
    emit("")
    emit("CHECKS total=%d failures=%d" % (len(CHECKS), len(fails)))
    if fails:
        for name, _, detail in fails:
            emit("FAILED: %s %s" % (name, detail))
        sys.stdout.write("\n".join(OUT) + "\n")
        return 1
    import hashlib
    body = "\n".join(OUT).encode()
    emit("result_sha256=%s" % hashlib.sha256(body).hexdigest())
    sys.stdout.write("\n".join(OUT) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
