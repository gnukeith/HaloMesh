"""Ported reference-wave8 steady-decode draft-depth path (read-only sources).

Cycle alias ../reference-wave8 = v3d control plane + v7b kernels:
  K = kernels/runtime/src/runtime_internal.hpp
  S = kernels/runtime/src/spec.cpp
  E = kernels/runtime/src/engine.cpp
  F = kernels/runtime/src/forward.cpp
  C = control-plane/src/scheduler.rs
  B = control-plane/core/src/budget.rs

Every constant carries its source line; nothing here is tuned or fitted.
"""

from dataclasses import dataclass

# ---- K: runtime_internal.hpp -------------------------------------------------
K_SPEC_BATCH_ROWS = 576                 # K:110
K_SPEC_MAX_DRAFTS = 512                 # K:123
K_SPEC_MAX_ROWS = K_SPEC_MAX_DRAFTS + 1  # K:124
K_SPEC_Q_MAX_HEAD_ROWS = 43104          # K:133
K_SPEC_Q_SLAB_ROWS = 64                 # K:134
K_MAX_DRAFT_BLOCK = 8                   # K:102
K_DSPARK_SLOTS = 64                     # K:131
K_DFLY_SLOTS = 16                       # K:132
K_DFLY_ROWS = 6                         # K:70
K_DSPINE2_SLOTS = 16                    # K:85
K_DSPINE2_ROWS = 8                      # K:72
K_DSPINE2_BLOCK = 8                     # K:71
K_DSPINE2_HYBRID_MAX_ROWS = 16          # K:86
K_MTP_BLOCK = 5                         # K:69
K_MAX_ROWS = 8192                       # K:107 == HM_STEP_PREFILL_RING_TOKENS
K_VOCAB = 129280                        # K:37
K_LAYERS = 40                           # K:40
K_WINDOW = 128                          # K:56
DRAFT_BACKOFF_EMA = 1.25                # K:127
DRAFT_BACKOFF_REJECTS = 3               # K:128
DRAFT_PROBE_STEPS = 4                   # K:129
DEFAULT_SUFFIX_LIMIT = 128              # K:1507
DEFAULT_SUFFIX_MIN = 4                  # K:1507
DEFAULT_DSPARK_K = K_MTP_BLOCK           # K:1508
DEFAULT_DSPINE2_K = K_DSPINE2_BLOCK      # K:1509
DEFAULT_SPEC_MAX_ACTIVE = 3             # K:1512
DEFAULT_SPEC_MULTI_K = 2                # K:1512
DEFAULT_ADAPTIVE = True                 # K:1520
EMA_ACCEPT_INIT = 3.0                   # K:622
# ---- include/halomesh_engine.h ----------------------------------------------
HM_STEP_MAX_SLOTS = 256                 # :16
HM_CONTEXT_MAX = K_WINDOW * 8192        # K:136 kPageTableStride(8192) * HM_PAGE_TOKENS
# ---- C: control-plane/src/scheduler.rs -------------------------------------
MAX_VERIFY_TOKENS_PER_SLOT = 8          # C:34
MAX_VERIFY_TOKENS_PER_BATCH = 512       # C:35
DEFAULT_FAIRNESS_LEAD_CAP = 5           # C:42
DRR_QUANTUM_TOKENS = 256                # C:32
# ---- S: spec.cpp -----------------------------------------------------------
SUFFIX_USE_MIN = 6                      # S:1188 "n >= 6 || (n >= 4 && ema_accept < n)"
NGRAM_GRADED_CAP = ((10, 512), (6, 48), (0, 24))  # S:994 / S:1068


def spec_verify_plan(pending_draft_count, start_pos, emitted, max_tokens):
    """S:202. Returns (rows V, drafts V-1)."""
    k = min(pending_draft_count, K_SPEC_MAX_DRAFTS)
    out_rem = K_SPEC_MAX_ROWS if max_tokens == 0 else (
        max_tokens - emitted if emitted < max_tokens else 0)
    ctx_rem = HM_CONTEXT_MAX - start_pos if start_pos < HM_CONTEXT_MAX else 0
    v = min(k + 1, K_SPEC_MAX_ROWS, ctx_rem, out_rem)
    return v, (v - 1 if v else 0)


def committed_tokens(rows, accepted_prefix, remaining):
    """K:1654 greedy_commit_count semantics: min(accepted+1, rows, remaining)."""
    return max(0, min(accepted_prefix + 1, rows, remaining))


def ngram_graded_cap(match_len):
    """S:994 ngram_draft graded continuation cap."""
    for threshold, cap in NGRAM_GRADED_CAP:
        if match_len >= threshold:
            return cap
    return 24


def valid_spec_batch(token_counts):
    """E:1475 structural subset for a multi-slot spec batch.

    Row flags / draft-token equality are satisfied by the engine's own row
    construction, so only the structural bounds are checked here.
    """
    n = len(token_counts)
    if n < 2 or n > HM_STEP_MAX_SLOTS:
        return False
    if sum(token_counts) > K_SPEC_BATCH_ROWS:
        return False
    for count in token_counts:
        if count < 1 or count > K_SPEC_MAX_ROWS:
            return False
    return True


def plan_rows_ok(n_slots, n_rows):
    """E:1526 plan_parse_words spec_verify bound."""
    if n_slots < 1 or n_rows < 1:
        return False
    return n_rows <= (K_SPEC_MAX_ROWS if n_slots == 1 else K_SPEC_BATCH_ROWS)


def sharded_q_fits(q_rows):
    """S:47 spec_q_reserve: engine-wide 64-row slab, per-sequence count <= 8."""
    return q_rows <= K_SPEC_Q_SLAB_ROWS


def dense_q_bytes(draft_rows):
    """F:3038 dense fallback buffer: (count-1) * kVocab doubles."""
    return max(0, draft_rows) * K_VOCAB * 8


def backed_off(reject_streak, ema_accept):
    """K:626."""
    return (reject_streak >= DRAFT_BACKOFF_REJECTS
            or (reject_streak > 0 and ema_accept < DRAFT_BACKOFF_EMA))


def draft_cap(active, adaptive, max_active, multi_k, suffix_hit, is_backed_off,
              probe_due, ema_accept):
    """K:653 SeqState::draft_cap."""
    if (not adaptive) or active <= 1:
        return K_SPEC_MAX_DRAFTS
    if suffix_hit:
        if is_backed_off:
            return 1 if probe_due else 0
        return K_SPEC_MAX_DRAFTS if active <= max_active else 16
    if active > max_active:
        return 0
    limit = min(K_MAX_DRAFT_BLOCK, multi_k)
    if not limit:
        return 0
    if is_backed_off:
        return 1 if probe_due else 0
    if ema_accept < 1.75:
        return min(limit, 1)
    if ema_accept <= 2.3:
        return min(limit, 2)
    return min(limit, max(2, int(ema_accept * 2)))


@dataclass
class RefSeqState:
    """K:622-673 per-sequence adaptive drafting state."""
    ema_accept: float = EMA_ACCEPT_INIT
    reject_streak: int = 0
    backoff_steps: int = 0
    suffix_hit: bool = False

    def probe_due(self):
        return self.backoff_steps % DRAFT_PROBE_STEPS == DRAFT_PROBE_STEPS - 1

    def is_backed_off(self):
        return backed_off(self.reject_streak, self.ema_accept)

    def observe(self, rows, emitted):
        if rows <= 1:
            if self.is_backed_off() and self.backoff_steps < 65535:
                self.backoff_steps += 1
            return
        accepted_any = emitted > 1
        if accepted_any:
            self.reject_streak = 0
            self.backoff_steps = 0
        else:
            if self.reject_streak < 65535:
                self.reject_streak += 1
            self.backoff_steps = 0
        if rows == 2 and emitted == rows and self.ema_accept > 2.0:
            return
        self.ema_accept += 0.25 * (emitted - self.ema_accept)
        if accepted_any and self.ema_accept < DRAFT_BACKOFF_EMA:
            self.ema_accept = DRAFT_BACKOFF_EMA


def allocate_drafts(limits, weights, budget):
    """S:1105. First draft to every live slot, then argmax weight/(1+granted).

    Ties keep plan order (strict '>' in the reference comparison).
    """
    n = len(limits)
    granted = [0] * n
    if sum(limits) <= budget:
        return list(limits)
    left = budget
    for i in range(n):
        granted[i] = 1 if (limits[i] and left) else 0
        left -= granted[i]
    while left:
        best = -1
        for i in range(n):
            if granted[i] == limits[i]:
                continue
            if best < 0 or weights[i] * (1 + granted[best]) > weights[best] * (1 + granted[i]):
                best = i
        if best < 0:
            break
        granted[best] += 1
        left -= 1
    return granted


def batch_draft_counts(counts_available, weights, n_slots, prefill=0):
    """E:1594 verify-time rebalance for a multi-slot decode step.

    counts_available[i] is already min(available_drafts, draft_cap) folded
    through spec_verify_plan by the caller.  Returns per-slot row counts
    (1 + granted) and whether the step verifies at all.
    """
    quotas = [max(0, c - 1) for c in counts_available]
    if not any(quotas) or prefill + n_slots >= K_SPEC_BATCH_ROWS:
        return [1] * n_slots, False
    granted = allocate_drafts(quotas, weights, K_SPEC_BATCH_ROWS - prefill - n_slots)
    return [1 + g for g in granted], True


def adaptive_k_star(acceptance_permille, max_k):
    """C:315."""
    if acceptance_permille == 0 or max_k == 0:
        return 0
    scaled = (min(acceptance_permille, 1000) * max_k) // 1000
    return max(1, min(max_k, scaled))


def fairness_lead_allow(user_committed, min_committed, lead_cap, offer):
    """B:185."""
    lead = user_committed - min_committed if user_committed > min_committed else 0
    if lead >= lead_cap:
        return 0
    room = lead_cap - lead
    return room if room < offer else offer


def prefill_reserve_floor(rows_left, pending_users, max_floor):
    """B:142."""
    rows = rows_left if rows_left < pending_users else pending_users
    return rows if rows < max_floor else max_floor


# ---- additions for D76 ------------------------------------------------------
def suffix_use_rule(chain_avail, ema_accept):
    """S:1188: `if (n >= 6 || (n >= 4 && ema_accept < float(n)))`."""
    return chain_avail >= SUFFIX_USE_MIN or (
        chain_avail >= DEFAULT_SUFFIX_MIN and ema_accept < float(chain_avail))


def dense_q_rows(sampled_learned, drafts, q_slab=K_SPEC_Q_SLAB_ROWS):
    """First-fit plan-order q-slab reservation (S:47 spec_q_reserve).

    Returns (dense_rows, slab_used, dense_over_block) for one step.  A request
    with count > kMaxDraftBlock (8) fails spec_q_reserve *before* looking at the
    slab, so it goes dense without consuming slab rows.  Otherwise rows occupy
    slab space if they fit, else the whole sequence's q rows go dense.
    """
    free = q_slab
    dense = 0
    over = 0
    for flag, d in zip(sampled_learned, drafts):
        if not flag or d <= 0:
            continue
        if d > K_MAX_DRAFT_BLOCK:
            dense += d
            over += d
        elif d <= free:
            free -= d
        else:
            dense += d
    return dense, q_slab - free, over
