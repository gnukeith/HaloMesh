#!/usr/bin/env python3
"""C04 cache/protocol model: v3d gateway prefix cache, v7b backend prefix slots,
parked sessions, and the tool-return driver.

Predicates are transcribed from control-plane/core/src/{tenancy,auth}.rs and the
call sites in prefix.rs / ffi.rs / prefix.cpp.  Hashes use hashlib.blake2b as a
stand-in for BLAKE3: only equality matters to every decision below, and the real
code's hash choice does not change any verdict.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from c04_core import (CHECKPOINT_BYTES, DIVERGENCE_PAGE_CAP, DIVERGENCE_SCOPE_CAP,
                      HM_LIVE_PREFIX_GRANULARITY, HM_LIVE_PREFIX_MIN_TOKENS,
                      K_PREFIX_SLOTS, K_PREFIX_TARGETS, K_WINDOW, PAGE_PAYLOAD_BYTES,
                      PAGE_TOKENS, WARM_TOOL_PIN_LIMIT, prefix_target)

# ---- byte sizes resolved from kernels/runtime/src/runtime_internal.hpp ------
K_LAYERS = 40                 # confirmed by prefix.rs:35 comment
K_WINDOW_BYTES = 528          # confirmed by prefix.rs:35 comment
K_KVDIM = 512                 # runtime_internal.hpp:45
K_HIDDEN = 5120               # runtime_internal.hpp:36
K_INDEX_TOPK = 512            # runtime_internal.hpp:59
K_SPEC_SNAP_WIN_BYTES = K_LAYERS * K_WINDOW * K_WINDOW_BYTES      # :288
K_SPEC_SNAP_COMP_BYTES = 3 * 4 * K_KVDIM * 4                     # :290
K_PREFIX_DRAFT_OFFSET = K_SPEC_SNAP_WIN_BYTES + K_SPEC_SNAP_COMP_BYTES   # :489
K_DFLY_WINDOW_BYTES = 3 * K_WINDOW * K_KVDIM * 2                 # :491
K_PREFIX_DFLY_WINDOW = (K_PREFIX_DRAFT_OFFSET + K_HIDDEN * 2
                        + 3 * K_INDEX_TOPK * 4)                  # :492
K_PREFIX_DFLY_BYTES = (K_PREFIX_DFLY_WINDOW - K_PREFIX_DRAFT_OFFSET
                       + K_DFLY_WINDOW_BYTES)                    # :493
PAGE_TABLE_STRIDE = 8192      # runtime_internal.hpp:136
RESTORE_TAIL_MAX = 32768      # prefix.cpp:728


def digest(*parts: bytes) -> bytes:
    h = hashlib.blake2b(digest_size=32)
    for p in parts:
        h.update(p)
    return h.digest()


def page_digest(tokens: Sequence[int]) -> bytes:
    return digest(b"halomesh-prefix-page-v1",
                  b"".join(int(t).to_bytes(4, "little") for t in tokens))


# ---------------------------------------------------------------------------
# halomesh_core predicates (tenancy.rs / auth.rs), bitwise AND, no early exit
# ---------------------------------------------------------------------------

def page_access_allowed(requester, page_id, stored_owner, stored_model,
                        request_model, page_live, hash_match) -> bool:
    return bool(page_live & hash_match & (stored_owner == requester)
                & (stored_model == request_model)
                & ((page_id >> 32) == requester))


def cache_entry_admit(requester, owner, stored_model, request_model, live,
                      hash_match, tokenizer_match, image_match, purge_pending,
                      key_revoked) -> bool:
    return bool((requester == owner) & (stored_model == request_model) & live
                & hash_match & tokenizer_match & image_match
                & (not purge_pending) & (not key_revoked))


def purge_fence_blocks(purge_pending, key_revoked) -> bool:
    return bool(purge_pending | key_revoked)


def kv_evict_allowed(same_user, victim_over_quota, victim_pinned) -> bool:
    return bool(same_user | (victim_over_quota & (not victim_pinned)))


def dispatch_gate(token_user, seq_owner, key_active, key_revoked) -> bool:
    return bool((token_user == seq_owner) & key_active & (not key_revoked))


def page_id_make(owner: int, slot: int) -> int:
    return (owner << 32) + slot


# ---------------------------------------------------------------------------
# Gateway prefix cache (control-plane/src/prefix.rs)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CacheScope:
    owner: int
    model: int
    tokenizer: bytes


@dataclass
class Page:
    id: int
    owner: int
    model: int
    block_index: int
    tokens: List[int]
    parent_page_id: int
    image_digest: bytes
    tokenizer: bytes = b""
    refcount: int = 1
    live: bool = True


@dataclass
class Checkpoint:
    id: int
    owner: int
    model: int
    tokenizer: bytes
    token_len: int
    tail_len: int
    tokens: List[int]
    pages: List[int]
    image_fingerprint: bytes
    refcount: int = 0
    last_used: int = 0


@dataclass
class PrefixHit:
    checkpoint_id: int
    matched_tokens: int
    cache_hit_tokens: int
    tail_len: int
    page_ids: List[int]


@dataclass
class _Node:
    edge: List[int] = field(default_factory=list)
    children: Dict[int, "_Node"] = field(default_factory=dict)
    checkpoint: Optional[int] = None


class PrefixError(Exception):
    pass


class GatewayPrefixCache:
    def __init__(self, user_quota: int = 1 << 40):
        self.user_quota = user_quota
        self.pages: Dict[int, Page] = {}
        self.page_index: Dict[Tuple, int] = {}
        self.checkpoints: Dict[int, Checkpoint] = {}
        self.trees: Dict[Tuple, _Node] = {}
        self.user_kv_used: Dict[int, int] = {}
        self.warm_pins: Dict[int, List[int]] = {}
        self.pending_purge: set = set()
        self.purge_holds: Dict[int, int] = {}
        self.last_hold = 0
        self.next_page_slot = 1
        self.next_checkpoint_id = 1
        self.clock = 0
        self.divergence: Dict[Tuple, List[bytes]] = {}
        self.divergence_clock = 0

    # -- helpers ----------------------------------------------------------
    def _tick(self) -> int:
        self.clock += 1
        return self.clock

    def is_purge_pending(self, owner: int) -> bool:
        return owner in self.pending_purge

    def set_user_quota(self, quota: int) -> None:
        """prefix.rs:615."""
        self.user_quota = quota

    def _reserve(self, owner: int, delta: int) -> None:
        used = self.user_kv_used.get(owner, 0)
        if used + delta > self.user_quota:
            raise PrefixError("QuotaExceeded")
        self.user_kv_used[owner] = used + delta

    def _release(self, owner: int, delta: int) -> None:
        used = self.user_kv_used.get(owner, 0)
        new = max(0, used - delta)
        if new == 0:
            self.user_kv_used.pop(owner, None)
        else:
            self.user_kv_used[owner] = new

    # -- radix ------------------------------------------------------------
    @staticmethod
    def _common(a: Sequence[int], b: Sequence[int]) -> int:
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n

    def _insert_path(self, node: _Node, tokens: Sequence[int]) -> _Node:
        if not tokens:
            return node
        first = tokens[0]
        child = node.children.get(first)
        if child is not None:
            k = self._common(child.edge, tokens)
            if k == len(child.edge):
                return self._insert_path(child, tokens[k:])
            old = node.children.pop(first)
            old_prefix, old_suffix = old.edge[:k], old.edge[k:]
            old.edge = old_suffix
            mid = _Node(edge=list(old_prefix))
            mid.children[old_suffix[0]] = old
            if k == len(tokens):
                node.children[first] = mid
                return mid
            new_first = tokens[k]
            mid.children[new_first] = _Node(edge=list(tokens[k:]))
            node.children[first] = mid
            return mid.children[new_first]
        leaf = _Node(edge=list(tokens))
        node.children[first] = leaf
        return leaf

    def _find_longest(self, root: _Node, tokens: Sequence[int]) -> Optional[Tuple[int, int]]:
        node = root
        pos = 0
        best = (root.checkpoint, 0) if root.checkpoint is not None else None
        while pos < len(tokens):
            child = node.children.get(tokens[pos])
            if child is None:
                break
            avail = len(tokens) - pos
            k = self._common(child.edge, tokens[pos:pos + min(avail, len(child.edge))])
            if k != len(child.edge):
                break
            pos += k
            node = child
            if node.checkpoint is not None:
                best = (node.checkpoint, pos)
        return best

    # -- insert (prefix.rs:167-308) --------------------------------------
    def insert_checkpoint(self, owner: int, model: int, tokenizer: bytes,
                          tokens: List[int]) -> int:
        if self.is_purge_pending(owner):
            raise PrefixError("AccessDenied")
        if not tokens:
            raise PrefixError("InvalidPage")
        tree_key = (owner, model, tokenizer, b"")
        root = self.trees.setdefault(tree_key, _Node())
        found = self._find_longest(root, tokens)
        if found and found[1] == len(tokens):
            cp = self.checkpoints[found[0]]
            cp.last_used = self._tick()
            return cp.id

        full_blocks = len(tokens) // PAGE_TOKENS
        tail_len = len(tokens) % PAGE_TOKENS

        # preflight page identity in parent order
        plan: List[Tuple[Tuple, Optional[int]]] = []
        parent = 0
        reuse = 0
        for bi in range(full_blocks):
            block = tokens[bi * PAGE_TOKENS:(bi + 1) * PAGE_TOKENS]
            key = (owner, model, tokenizer, parent, bi, tuple(block), b"")
            if len(plan) == reuse:
                existing = self.page_index.get(key)
                if existing is not None and self.pages[existing].live:
                    plan.append((key, existing))
                    reuse += 1
                    parent = existing
                    continue
            plan.append((key, None))
            parent = 0

        new_pages = full_blocks - reuse
        delta = CHECKPOINT_BYTES + new_pages * PAGE_PAYLOAD_BYTES
        self._reserve(owner, delta)
        cp_id = self.next_checkpoint_id
        self.next_checkpoint_id += 1

        page_ids: List[int] = []
        parent = 0
        for index, (key, existing) in enumerate(plan):
            if existing is not None:
                self.pages[existing].refcount += 1
                page_ids.append(existing)
                parent = existing
            else:
                pid = page_id_make(owner, self.next_page_slot)
                self.next_page_slot += 1
                real_key = (owner, model, tokenizer, parent, index,
                            key[5], b"")
                page = Page(id=pid, owner=owner, model=model, block_index=index,
                            tokens=list(key[5]), parent_page_id=parent,
                            image_digest=b"", tokenizer=tokenizer)
                self.page_index[real_key] = pid
                self.pages[pid] = page
                page_ids.append(pid)
                parent = pid

        cp = Checkpoint(id=cp_id, owner=owner, model=model, tokenizer=tokenizer,
                        token_len=full_blocks * PAGE_TOKENS, tail_len=tail_len,
                        tokens=list(tokens), pages=page_ids,
                        image_fingerprint=b"", last_used=self._tick())
        self.checkpoints[cp_id] = cp
        node = self._insert_path(root, tokens)
        node.checkpoint = cp_id
        return cp_id

    # -- acquire (prefix.rs:851-960) -------------------------------------
    def acquire_for_key(self, requester: int, model: int, tokenizer: bytes,
                        tokens: Sequence[int], key_revoked: bool = False
                        ) -> Optional[PrefixHit]:
        pending = self.is_purge_pending(requester)
        if purge_fence_blocks(pending, key_revoked):
            if key_revoked:
                raise PrefixError("AccessDenied")
            return None
        tree_key = (requester, model, tokenizer, b"")
        root = self.trees.get(tree_key)
        if root is None:
            return None
        found = self._find_longest(root, tokens)
        if found is None:
            return None
        cp_id, matched = found
        cp = self.checkpoints.get(cp_id)
        if cp is None:
            return None
        ok = cache_entry_admit(
            requester, cp.owner, cp.model, model,
            cp.id == cp_id and cp.token_len + cp.tail_len == matched,
            list(tokens[:matched]) == cp.tokens,
            cp.tokenizer == tokenizer,
            cp.image_fingerprint == b"",
            pending, key_revoked)
        if not ok:
            raise PrefixError("AccessDenied")
        for pid in cp.pages:
            page = self.pages.get(pid)
            if page is None:
                raise PrefixError("AccessDenied")
            start = page.block_index * PAGE_TOKENS
            # prefix.rs:922-930: token-block equality plus the stored key identity
            hash_match = bool(start + PAGE_TOKENS <= matched
                              and list(tokens[start:start + PAGE_TOKENS]) == page.tokens
                              and page.owner == requester
                              and page.model == model
                              and page.tokenizer == tokenizer)
            if not page_access_allowed(requester, page.id, page.owner, page.model,
                                       model, page.live, hash_match):
                raise PrefixError("AccessDenied")
        cp.refcount += 1
        cp.last_used = self._tick()
        return PrefixHit(checkpoint_id=cp_id, matched_tokens=cp.token_len,
                         cache_hit_tokens=cp.token_len, tail_len=cp.tail_len,
                         page_ids=list(cp.pages))

    def release_checkpoint(self, requester: int, checkpoint_id: int) -> bool:
        cp = self.checkpoints.get(checkpoint_id)
        if cp is None:
            raise PrefixError("PageNotFound")
        if cp.owner != requester:
            raise PrefixError("AccessDenied")
        if cp.refcount == 0:
            return False
        cp.refcount -= 1
        cp.last_used = self._tick()
        # prefix.rs:1004-1010: the last lease drop reclaims under a pending purge
        if cp.refcount == 0 and self.is_purge_pending(cp.owner):
            self.reclaim_purged_owner(cp.owner)
        return True

    # -- warm pins (prefix.rs:988-1050) ----------------------------------
    def pin_warm(self, requester: int, checkpoint_id: int) -> int:
        if self.is_purge_pending(requester):
            raise PrefixError("AccessDenied")
        cp = self.checkpoints.get(checkpoint_id)
        if cp is None:
            raise PrefixError("PageNotFound")
        if cp.owner != requester:
            raise PrefixError("AccessDenied")
        pins = self.warm_pins.setdefault(requester, [])
        already = checkpoint_id in pins
        popped = None
        if already:
            pins.remove(checkpoint_id)
        elif len(pins) >= WARM_TOOL_PIN_LIMIT:
            popped = pins.pop(0)
        if popped is not None and popped in self.checkpoints:
            self.checkpoints[popped].refcount = max(
                0, self.checkpoints[popped].refcount - 1)
        if not already:
            cp.refcount += 1
        cp.last_used = self._tick()
        pins.append(checkpoint_id)
        return checkpoint_id

    def release_warm(self, requester: int, checkpoint_id: int) -> bool:
        pins = self.warm_pins.get(requester)
        if not pins or checkpoint_id not in pins:
            return False
        pins.remove(checkpoint_id)
        cp = self.checkpoints.get(checkpoint_id)
        if cp is not None:
            cp.refcount = max(0, cp.refcount - 1)
        return True

    # -- eviction (prefix.rs:1052-1130) ----------------------------------
    def evict_checkpoint(self, checkpoint_id: int) -> bool:
        cp = self.checkpoints.get(checkpoint_id)
        if cp is None:
            return False
        if cp.refcount > 0:
            return False
        tree_key = (cp.owner, cp.model, cp.tokenizer, cp.image_fingerprint)
        root = self.trees.get(tree_key)
        if root is not None:
            self._remove_tokens(root, cp.tokens)
            if root.checkpoint is None and not root.children:
                self.trees.pop(tree_key, None)
        self.checkpoints.pop(checkpoint_id, None)
        self._release(cp.owner, CHECKPOINT_BYTES)
        for pid in cp.pages:
            page = self.pages.get(pid)
            if page is None:
                continue
            page.refcount = max(0, page.refcount - 1)
            if page.refcount == 0:
                self.pages.pop(pid, None)
                for k, v in list(self.page_index.items()):
                    if v == pid:
                        self.page_index.pop(k, None)
                self._release(cp.owner, PAGE_PAYLOAD_BYTES)
        return True

    def _remove_tokens(self, node: _Node, tokens: Sequence[int]) -> Optional[int]:
        if not tokens:
            removed = node.checkpoint
            node.checkpoint = None
            return removed
        child = node.children.get(tokens[0])
        if child is None:
            return None
        edge_len = len(child.edge)
        if len(tokens) < edge_len or list(tokens[:edge_len]) != child.edge:
            return None
        removed = self._remove_tokens(child, tokens[edge_len:])
        if child.checkpoint is None and not child.children:
            node.children.pop(tokens[0], None)
        return removed

    def evict_lru_for(self, requester: int) -> Optional[int]:
        own = [cp for cp in self.checkpoints.values()
               if cp.refcount == 0 and cp.owner == requester]
        if own:
            victim = min(own, key=lambda c: (c.last_used, c.id))
            self.evict_checkpoint(victim.id)
            return victim.id
        others = []
        for cp in self.checkpoints.values():
            if cp.refcount != 0:
                continue
            same_user = cp.owner == requester
            over_quota = self.user_kv_used.get(cp.owner, 0) > self.user_quota
            pinned = cp.id in self.warm_pins.get(cp.owner, [])
            if kv_evict_allowed(same_user, over_quota, pinned):
                others.append(cp)
        if not others:
            return None
        victim = min(others, key=lambda c: (c.last_used, c.id))
        self.evict_checkpoint(victim.id)
        return victim.id

    # -- purge (prefix.rs:1140-1400) -------------------------------------
    def purge_user(self, owner: int) -> int:
        """prefix.rs:1185-1197: drop warm pins, arm the fence, reclaim."""
        self.divergence = {k: v for k, v in self.divergence.items() if k[0] != owner}
        for cid in self.warm_pins.pop(owner, []):
            cp = self.checkpoints.get(cid)
            if cp is not None:
                cp.refcount = max(0, cp.refcount - 1)
        self.pending_purge.add(owner)
        return self.reclaim_purged_owner(owner)

    def begin_purge_user_token(self, owner: int) -> int:
        """prefix.rs:1200-1229: counted hold across the engine ack."""
        self.purge_holds[owner] = self.purge_holds.get(owner, 0) + 1
        self.purge_user(owner)
        self.pending_purge.add(owner)
        self.last_hold += 1
        return self.last_hold

    def finish_purge_user(self, owner: int, token: int) -> bool:
        """prefix.rs:1352-1384: consume the hold only after reclaim succeeds."""
        self.reclaim_purged_owner(owner)
        if self.purge_holds.get(owner, 0) > 0:
            self.purge_holds[owner] -= 1
            if self.purge_holds[owner] == 0:
                self.purge_holds.pop(owner, None)
        self.reclaim_purged_owner(owner)
        return self.is_purge_pending(owner)

    def reclaim_purged_owner(self, owner: int) -> int:
        """prefix.rs:1140-1183."""
        removed = 0
        for cp_id in [c.id for c in self.checkpoints.values()
                      if c.owner == owner and c.refcount == 0]:
            if self.evict_checkpoint(cp_id):
                removed += 1
        for key in [k for k in self.trees if k[0] == owner]:
            root = self.trees.get(key)
            if root is not None and root.checkpoint is None and not root.children:
                self.trees.pop(key, None)
        pinned = next((c for c in self.checkpoints.values() if c.owner == owner), None)
        pages = any(p.owner == owner for p in self.pages.values())
        holds = self.purge_holds.get(owner, 0)
        complete = (pinned is None and not pages)
        if holds == 0 and complete:
            self.pending_purge.discard(owner)
        return removed

    # -- divergence telemetry (prefix.rs:318-395) ------------------------
    def observe_prefix_divergence(self, owner: int, model: int, tokenizer: bytes,
                                  tokens: Sequence[int],
                                  system_tools_page: Optional[int]):
        key = (owner, model, tokenizer)
        full = min(len(tokens) // PAGE_TOKENS, DIVERGENCE_PAGE_CAP)
        current = [page_digest(tokens[i * PAGE_TOKENS:(i + 1) * PAGE_TOKENS])
                   for i in range(full)]
        self.divergence_clock += 1
        if key not in self.divergence:
            if len(self.divergence) >= DIVERGENCE_SCOPE_CAP:
                oldest = min(self.divergence, key=lambda k: self.divergence[k][1])
                self.divergence.pop(oldest)
            self.divergence[key] = (current, self.divergence_clock)
            return -1, False, 0
        previous = self.divergence[key][0]
        common = min(len(previous), len(current))
        first_diff = None
        for i in range(common):
            if previous[i] != current[i]:
                first_diff = i
                break
        if first_diff is None and len(previous) != len(current):
            first_diff = common
        matched = first_diff if first_diff is not None else len(current)
        ratio = 1000 if not current else (min(matched, len(current)) * 1000) // len(current)
        diverged_before = (first_diff is not None and system_tools_page is not None
                           and first_diff < system_tools_page // PAGE_TOKENS)
        self.divergence[key] = (current, self.divergence_clock)
        return (first_diff if first_diff is not None else -1), diverged_before, ratio


# ---------------------------------------------------------------------------
# Backend prefix slots (kernels/runtime/src/prefix.cpp)
# ---------------------------------------------------------------------------

@dataclass
class PrefixSlot:
    scope: int
    digest: bytes
    pages: List[int] = field(default_factory=list)
    token_end: int = 0
    tail: List[int] = field(default_factory=list)
    used: int = 0
    pinned: bool = False


class BackendPrefixStore:
    def __init__(self):
        self.slots: List[Optional[PrefixSlot]] = [None] * K_PREFIX_SLOTS
        self.clock = 0
        self.kv_page_refcount: Dict[int, int] = {}
        self.next_page = 1

    def _reclaim(self) -> Optional[int]:
        for i, s in enumerate(self.slots):
            if s is None:
                return i
        victim = min(range(K_PREFIX_SLOTS),
                     key=lambda i: (self.slots[i].used, i))
        self.slots[victim] = None
        return victim

    @staticmethod
    def chain_page(digest_in: bytes, page_tokens: Sequence[int]) -> bytes:
        return digest(digest_in, page_digest(page_tokens))

    def find_prefix(self, scope: int, tokens: Sequence[int]) -> Optional[int]:
        """prefix.cpp:700-716.  Longest n-page chain with n*kWindow < count."""
        longest = 0
        for s in self.slots:
            if s is not None and s.scope == scope:
                longest = max(longest, len(s.pages))
        best = None
        key_digest = b""
        for n in range(1, longest + 1):
            if n * K_WINDOW >= len(tokens):
                break
            key_digest = self.chain_page(key_digest,
                                         tokens[(n - 1) * K_WINDOW:n * K_WINDOW])
            for i, s in enumerate(self.slots):
                if s is not None and len(s.pages) == n and s.scope == scope                         and s.digest == key_digest:
                    best = i
                    break
        return best

    def reserve_prefix(self, scope: int, history: Sequence[int]) -> Optional[int]:
        """prefix.cpp:718-741.  Returns None when an identical slot already exists."""
        token_end = len(history)
        key_digest = b""
        for n in range(1, token_end // K_WINDOW + 1):
            key_digest = self.chain_page(key_digest,
                                         history[(n - 1) * K_WINDOW:n * K_WINDOW])
        for i, s in enumerate(self.slots):
            if s is not None and s.scope == scope and s.digest == key_digest                     and s.token_end == token_end:
                s.used = self._tick()
                return None
        idx = self._reclaim()
        if idx is None:
            return None
        first = max(0, token_end - RESTORE_TAIL_MAX)
        self.slots[idx] = PrefixSlot(scope=scope, digest=key_digest,
                                     pages=[], token_end=token_end,
                                     tail=list(history[first:token_end]),
                                     used=self._tick(), pinned=True)
        return idx

    def capture_prefix(self, idx: int, pages: Sequence[int]) -> None:
        """prefix.cpp:743-748 + 802-810: pin pages, mark captured."""
        slot = self.slots[idx]
        slot.pages = list(pages)
        for p in slot.pages:
            self.kv_page_refcount[p] = self.kv_page_refcount.get(p, 0) + 1
        slot.used = self._tick()

    def _tick(self) -> int:
        self.clock += 1
        return self.clock

    def restore(self, idx: int, scope: int, slot_pos: int, target: int,
                processed: int) -> Tuple[bool, str, int]:
        """prefix.cpp:763-800.  Returns (ok, reason, bytes_copied)."""
        if idx >= K_PREFIX_SLOTS or self.slots[idx] is None:
            return False, "no-such-slot", 0
        slot = self.slots[idx]
        if not slot.pinned:
            return False, "not-pinned", 0
        if processed:
            return False, "already-processed", 0
        if not slot_pos:
            return False, "slot-pos-zero", 0
        if slot_pos > target:
            return False, "slot-pos-past-target", 0
        if slot.scope != scope:
            return False, "scope-mismatch", 0
        if len(slot.pages) * K_WINDOW != slot_pos:
            return False, "pages-vs-pos", 0
        if slot.token_end != slot_pos:
            return False, "token-end-vs-pos", 0
        # share_prefix re-appends the tail as HISTORY ONLY (no KV rows)
        bytes_copied = (len(slot.pages) * 4                      # page table H2D
                        + K_SPEC_SNAP_WIN_BYTES                  # window ring
                        + K_SPEC_SNAP_COMP_BYTES                 # compressor
                        + K_PREFIX_DFLY_BYTES)                   # DFly drafter state
        return True, "ok", bytes_copied


# ---------------------------------------------------------------------------
# Parked sessions (control-plane/src/ffi.rs:3075-3149)
# ---------------------------------------------------------------------------

@dataclass
class ParkedSeq:
    scope_hash: int
    owner_key_id: Optional[int]
    armor_enabled: bool
    seq_id: int
    last_pos: int
    total_len: int          # input_len + generated count
    expanded_extra: int
    history_end: int
    emitted_total: int
    state_hash: bytes
    images: List[dict] = field(default_factory=list)
    last_used: int = 0


class SessionHasher:
    """session.rs:74-110 rolling chain over committed tokens."""

    def __init__(self, scope_hash: int):
        self.h = hashlib.blake2b(digest_size=32)
        self.h.update(b"hm-session-v1")
        self.h.update(int(scope_hash).to_bytes(8, "little"))
        self.len = 0

    def extend(self, tokens: Sequence[int]) -> None:
        buf = bytearray()
        for t in tokens:
            buf += int(t).to_bytes(4, "little")
        self.h.update(bytes(buf))
        self.len += len(tokens)

    def hash(self) -> bytes:
        return self.h.digest()


def session_state_hash(scope_hash: int, tokens: Sequence[int]) -> bytes:
    h = SessionHasher(scope_hash)
    h.extend(tokens)
    return h.hash()


def parked_matches(parked: ParkedSeq, request_scope_hash: int,
                   request_tokens: Sequence[int], owner_key_id: Optional[int],
                   armor_enabled: bool, request_images: Sequence[dict] = ()
                   ) -> Tuple[bool, str]:
    """ffi.rs:3075-3149, text path."""
    prefix_len = parked.total_len
    if parked.scope_hash == 0:
        return False, "scope-zero"
    if parked.scope_hash != request_scope_hash:
        return False, "scope-mismatch"
    if parked.owner_key_id != owner_key_id:
        return False, "owner-key-mismatch"
    if parked.armor_enabled != armor_enabled:
        return False, "armor-state-mismatch"
    if prefix_len == 0:
        return False, "prefix-zero"
    if prefix_len >= len(request_tokens):
        return False, "prefix-not-shorter"
    if session_state_hash(request_scope_hash, request_tokens[:prefix_len]) \
            != parked.state_hash:
        return False, "state-hash-mismatch"
    if not parked.images:
        if request_images or parked.expanded_extra != 0:
            return False, "image-mismatch"
        return True, "ok"
    return False, "multimodal-not-modelled"
