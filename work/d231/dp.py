"""D231: cost-matched DP for chain / two-choice / single-fork / small-tree verification.

CPU-only synthetic math (L1) + deterministic cost-model DP (L2).  No engine execution,
no weights, no timing claim.  Exact rational arithmetic throughout; fixture laws are
reconstructed independently from the a149/d163 definitions.
"""
from fractions import Fraction as F
import math
import struct
import itertools
from functools import lru_cache

# ----------------------------------------------------------------------------- fixtures
def f32(x):
    return struct.unpack('f', struct.pack('f', x))[0]

def soft(head, floor, keep=1024, temp=1, n=1024):
    w = [F(math.exp(f32(x) / f32(temp))) for x in head]
    w += [F(math.exp(floor / f32(temp)))] * (n - len(head))
    w[keep:] = [F(0)] * (n - keep)
    z = sum(w)
    return tuple(x / z for x in w)

def fixture(name):
    peak = [4, 3, 2, 1.2, .6, .2]
    if name == 'flat_top4':
        return soft([], 0), soft([], 0, 4)
    if name == 'flat_oracleQ':
        return soft([], 0), soft([], 0, 1024)
    if name == 'skew_flat8':
        return soft([3.8, 4.7] + [0] * 6, -10), soft([0] * 8, -60, 8)
    if name == 'overconf_sharp':
        return soft(peak, -8), soft(peak, -8, temp=.3)
    if name == 'unfamiliar_disjoint':
        return soft([-60] * 506 + peak, -60), soft(peak, -60)
    if name == 'greedy_spread':
        return (F(0), F(1)) + (F(0),) * 1022, (F(1),) + (F(0),) * 1023
    head = [1.2, 1.1, 1, .9, .8, .7, .6, .5] if name == 'plateau8_trunc' else peak
    keep = 8 if name == 'plateau8_trunc' else 4
    return soft(head, -8), soft(head, -8, keep)

def series(a, rows):
    return sum((a ** j for j in range(rows)), F(0))

# --------------------------------------------------------------------------- routing
K_LAYERS = 40
K_RANKS = 3
K_EXPERTS = 384
K_TOPK = 6
K_SHARED = 1
K_GROUPED_MIN = 65
K_SPEC_BATCH_ROWS = 576
K_SPEC_MAX_ROWS = 513
K_BLOCKS_FIRST = 160
K_BLOCKS_DOWN = 24
K_STEPS_FIRST = 40
K_STEPS_DOWN = 6
K_STEPS_SHARED_FIRST = 80
K_STEPS_SHARED_DOWN = 12
K_KGROUP_PER_TRAV = 2 * K_BLOCKS_FIRST + K_BLOCKS_DOWN  # 344
K_DEDUP_CHUNK_ROWS = 64
K_GROUPED_ROWS_VERIFY = 16

def ceil_div(a, b):
    return (a + b - 1) // b

def make_hist(rows, pattern):
    h = [0] * K_EXPERTS
    for r in range(rows):
        if pattern == 'spread':
            base = (r * K_TOPK) % K_EXPERTS
            for j in range(K_TOPK):
                h[(base + j) % K_EXPERTS] += 1
        elif pattern == 'hot6':
            for j in range(K_TOPK):
                h[j % K_EXPERTS] += 1
        else:
            raise ValueError(pattern)
    return h

def decode_dedup_barriers(m, hist):
    if m < 17 or m > 64:
        return None  # outside d179 modeled domain
    barriers = 4
    limit64 = m > 32
    if not limit64:
        barriers += 41 + 12
    else:
        slabs = 4 if m > 48 else 3
        barriers += (20 * slabs + 1) + (6 * slabs)
    for c in hist:
        if not c:
            continue
        if c <= 3:
            cap = 192 if c == 1 else 64
            chunks = ceil_div(K_BLOCKS_FIRST, cap)
            first = 2 * chunks
            down = 1
        elif not limit64:
            if c <= 16:
                first, down = 10, 1
            else:
                first, down = 41, 12
        else:
            if c <= 7:
                first, down = 6, 1
            elif c <= 16:
                first, down = 10, 3
            else:
                slabs = 2 + (c > 32) + (c > 48)
                first, down = 20 * slabs + 1, 6 * slabs
        barriers += first + down
    return barriers

def grouped_chain_bar_first_routed(L):
    return (2 * K_STEPS_FIRST - 1) + 2 * K_STEPS_FIRST * (L - 1) + (2 * L - 1)

def grouped_chain_bar_down_routed(L):
    return (2 * K_STEPS_DOWN - 1) + 2 * K_STEPS_DOWN * (L - 1)

def grouped_chain_bar_first_shared(L):
    return (2 * K_STEPS_SHARED_FIRST - 1) + 2 * K_STEPS_SHARED_FIRST * (L - 1)

def grouped_chain_bar_down_shared(L):
    return (2 * K_STEPS_SHARED_DOWN - 1) + 2 * K_STEPS_SHARED_DOWN * (L - 1)

class Routing:
    pass

def routing(rows, pattern='spread'):
    r = Routing()
    r.rows = rows
    r.jobs = rows * K_TOPK
    hist = make_hist(rows, pattern)
    r.active = sum(1 for c in hist if c)
    r.grouped = rows >= K_GROUPED_MIN
    if not r.grouped:
        if rows > K_DEDUP_CHUNK_ROWS:
            raise ValueError('dedup rows>64')
        r.traversals = r.active + K_SHARED
        r.lds = decode_dedup_barriers(rows, hist)
        r.launches = 8
        r.memsets = 0
        r.padding = 0
        r.shared_tiles = 0
    else:
        if rows > K_SPEC_BATCH_ROWS:
            raise ValueError('grouped rows>576')
        tiles = 0
        bar_fr = bar_dr = 0
        for c in hist:
            if not c:
                continue
            t = ceil_div(c, K_GROUPED_ROWS_VERIFY)
            tiles += t
            bar_fr += t * grouped_chain_bar_first_routed(1)
            bar_dr += t * grouped_chain_bar_down_routed(1)
        r.shared_tiles = ceil_div(rows, 64)
        r.padding = K_GROUPED_ROWS_VERIFY * tiles - r.jobs
        r.traversals = tiles + r.shared_tiles
        sf = r.shared_tiles * grouped_chain_bar_first_shared(1)
        sd = r.shared_tiles * grouped_chain_bar_down_shared(1)
        r.lds = 5 + 12 * bar_fr + 40 * bar_dr + 12 * sf + 80 * sd
        r.launches = 9
        r.memsets = 1
        r.shared_padding = 64 * r.shared_tiles - rows
    return r

# ------------------------------------------------------------------ cost metric table
METRICS = [
    'age_round', 'age_depth', 'age_branch',
    'prop_nodes', 'prop_branch',
    'prep_q_bytes', 'prep_trie_bytes', 'prep_journal_bytes', 'prep_comp_bytes',
    'prep_page_bytes', 'prep_peak_bytes', 'prep_launches',
    'comm_moe', 'comm_rounds', 'comm_branch',
    'ver_rows', 'ver_grouped', 'ver_launches', 'ver_traversals', 'ver_lds',
    'ver_padding',
    'corr_draws', 'corr_residual_draws', 'corr_state_bytes', 'corr_launches',
    'corr_copies',
    'deliv_tokens', 'deliv_callbacks',
    'clean_rows', 'clean_launches',
]

# Reference dimensionless unit weights (arbitrary, NOT timing).
REF_WEIGHTS = {
    'age_round': F(1, 2), 'age_depth': F(1, 100), 'age_branch': F(1, 2),
    'prop_nodes': F(1, 10), 'prop_branch': F(1, 2),
    'prep_q_bytes': F(1, 100000), 'prep_trie_bytes': F(1, 100000),
    'prep_journal_bytes': F(1, 100000), 'prep_comp_bytes': F(1, 100000),
    'prep_page_bytes': F(1, 100000), 'prep_peak_bytes': F(1, 1000000),
    'prep_launches': F(1, 10),
    'comm_moe': F(1, 100), 'comm_rounds': F(1, 5), 'comm_branch': F(1, 10),
    'ver_rows': F(1), 'ver_grouped': F(1), 'ver_launches': F(1, 100),
    'ver_traversals': F(1, 1000), 'ver_lds': F(1, 1000000),
    'ver_padding': F(1, 100000),
    'corr_draws': F(1, 20), 'corr_residual_draws': F(1, 20),
    'corr_state_bytes': F(1, 1000000), 'corr_launches': F(1, 10),
    'corr_copies': F(1, 10),
    'deliv_tokens': F(1, 10), 'deliv_callbacks': F(1, 10),
    'clean_rows': F(1, 20), 'clean_launches': F(1, 10),
}

REF_SCALE = F(1, 20)
REF_WEIGHTS = {k: v * REF_SCALE for k, v in REF_WEIGHTS.items()}

SPEC_SNAP_COMMON = 25_534_464
UNFILTERED_SLAB_BYTES = 11_034_624

class Config:
    def __init__(self, filtered=True, vocab_n=1024, slots=1, pattern='spread',
                 greedy=False, max_depth=None, mode='oracle', weights=None,
                 token_limit=None):
        self.filtered = filtered
        self.vocab_n = vocab_n
        self.slots = slots
        self.pattern = pattern
        self.greedy = greedy
        self.max_depth = max_depth
        self.mode = mode
        self.w = dict(REF_WEIGHTS if weights is None else weights)
        self.token_limit = token_limit

class Dist:
    """Depth-dependent conditional target law over 8 candidate tokens + EOS + outside.

    pfun(d): 8 unconditional non-EOS token probabilities.
    qprobs(d): 8 unconditional Q probabilities (drafter law over candidate tokens).
    overlap(d): exact total-vocab overlap sum_i min(P_i, Q_i) for exact-Q verification.
    qrank(d): candidate token ids ordered by Q.
    """
    def __init__(self, name, pfun, qrank, overlap, eos_fun=None, qfun=None):
        self.name = name
        self.pfun = pfun
        self.qrank = qrank
        self.overlap = overlap
        self.eos_fun = eos_fun if eos_fun is not None else (lambda d: F(0))
        self.qfun = qfun

    def at(self, d):
        return self.pfun(d), self.eos_fun(d)

    def rank(self, d):
        return self.qrank(d)

def dist_fixture(name):
    P, Q = fixture(name)
    p8 = tuple(P[i] for i in range(8))
    q8 = tuple(Q[i] for i in range(8))
    order = sorted(range(8), key=lambda i: (-q8[i], i))
    ov = sum((min(x, y) for x, y in zip(P, Q)), F(0))
    return Dist(name, lambda d: p8, lambda d: order, lambda d: ov,
                qfun=lambda d: q8)

def dist_skew():
    return dist_fixture('skew_flat8')

def dist_plateau():
    return dist_fixture('plateau8_trunc')

def dist_peaked():
    return dist_fixture('peaked_top4')

def dist_overconf():
    return dist_fixture('overconf_sharp')

def dist_flat_oracle():
    # Reduced 8-token model; full 1024-token anchor is checked analytically.
    p8 = tuple(F(1, 8) for _ in range(8))
    q8 = tuple(F(1, 8) for _ in range(8))
    return Dist('flat_oracle_reduced8', lambda d: p8, lambda d: list(range(8)),
                lambda d: F(1), qfun=lambda d: q8)

def _uniform8_q():
    return lambda d: tuple(F(1, 8) for _ in range(8))

def _overlap_uniform8(p):
    return sum((min(x, F(1, 8)) for x in p), F(0))

def dist_miss_prone_root():
    root = [F(1, 20), F(1, 20)] + [F(9, 60)] * 6
    deep = [F(1, 20), F(9, 10)] + [F(1, 120)] * 6
    assert sum(root) == 1 and sum(deep) == 1
    q8 = tuple(F(1, 8) for _ in range(8))
    return Dist('miss_prone_root',
                lambda d: tuple(root if d == 0 else deep),
                lambda d: list(range(8)),
                lambda d: _overlap_uniform8(root if d == 0 else deep),
                qfun=lambda d: q8)

def dist_late_pivot(pivot):
    pre = [F(19, 20)] + [F(1, 140)] * 7
    post = [F(1, 140), F(19, 20)] + [F(1, 140)] * 6
    assert sum(pre) == 1 and sum(post) == 1
    q8 = tuple(F(1, 8) for _ in range(8))
    return Dist(f'late_pivot_D{pivot}',
                lambda d: tuple(pre if d < pivot else post),
                lambda d: list(range(8)),
                lambda d: _overlap_uniform8(pre if d < pivot else post),
                qfun=lambda d: q8)

def dist_adv_plateau():
    p8 = tuple(F(1, 8) for _ in range(8))
    q8 = tuple(F(1, 8) for _ in range(8))
    return Dist('adv_plateau_uniform8', lambda d: p8, lambda d: list(range(8)),
                lambda d: F(1, 8), qfun=lambda d: q8)

def dist_adv_plateau_mismatch():
    # P uniform over 8 tokens; drafter Q concentrated uniformly on top-2 tokens.
    p8 = tuple(F(1, 8) for _ in range(8))
    q8 = (F(1, 2), F(1, 2)) + (F(0),) * 6
    return Dist('adv_plateau_Qtop2', lambda d: p8, lambda d: list(range(8)),
                lambda d: F(1, 4), qfun=lambda d: q8)

def with_eos(dist, e):
    e = F(e)
    def pfun(d):
        p = dist.at(d)[0]
        return tuple(x * (F(1) - e) for x in p)
    def ovfun(d):
        p = pfun(d)
        q = dist.qfun(d)
        return sum((min(x, y) for x, y in zip(p, q)), F(0))
    return Dist(f'{dist.name}_eos{e}',
                pfun,
                lambda d: dist.rank(d),
                ovfun,
                eos_fun=lambda d: e,
                qfun=dist.qfun)

def greedy_dist(tokens):
    def pfun(d):
        t = tokens[d] if d < len(tokens) else tokens[-1]
        if t is None:
            return tuple(F(0) for _ in range(8))
        return tuple(F(1) if i == t else F(0) for i in range(8))
    def eosfun(d):
        t = tokens[d] if d < len(tokens) else tokens[-1]
        return F(1) if t is None else F(0)
    q8 = tuple(F(1, 8) for _ in range(8))
    return Dist('greedy_path', pfun, lambda d: list(range(8)),
                lambda d: _overlap_uniform8(pfun(d)),
                eos_fun=eosfun, qfun=lambda d: q8)

# -------------------------------------------------------------- scheduled cost model
def scheduled_counts(feat, cfg):
    R, B, height, Smax, n_u2, n_q = feat
    S = cfg.slots
    m = R * S
    rt = routing(m, cfg.pattern)
    if cfg.filtered:
        q_bytes = S * (n_u2 * 8 + n_q * cfg.vocab_n * 8)
    else:
        q_bytes = S * n_u2 * 8 + (UNFILTERED_SLAB_BYTES if n_q > 0 else 0)
    trie_bytes = S * (20 * (R - 1) if B > 0 else 0)
    if B == 0:
        journal = S * 21120 * R
        comp = S * 12288 * R
        page = S * 890 * R
        prep_launches = 0
        corr_state = S * F(136, 100) * (
            21120 * R + 21120 * (F(6, 5) * R + 2) +
            12288 * (2 * R + 8) + 890 * R)
        corr_launches = S * (4 + R // 64)
        copies = S * 2
    else:
        journal = S * 21120 * min(Smax, 128)
        comp = S * 73728 * B
        page = S * 356 * (10 * Smax + 5) * B
        prep_launches = S * ceil_div(Smax, 128)
        # d197 single-fork calibrated; B>1 multi-fork scaling is an explicit unknown.
        corr_state = S * F(117, 100) * (
            21120 * min(Smax, 128) +
            21120 * (2 * Smax + min(128, R // 2 + 1)) +
            73728 * B + 356 * (10 * Smax + 5))
        corr_launches = S * (1 + (R // 2 + 1) // 128)
        copies = 0
    peak = q_bytes + trie_bytes + journal + comp + page + SPEC_SNAP_COMMON
    exactq = (n_u2 + n_q) > 0
    if cfg.filtered:
        comm_rounds = ceil_div(m, 20)
    else:
        comm_rounds = S * (4 if exactq else 2)
    lds = 40 * K_RANKS * rt.lds if rt.lds is not None else 0
    return {
        'age_round': 1, 'age_depth': height, 'age_branch': S * B,
        'prop_nodes': S * (R - 1), 'prop_branch': S * B,
        'prep_q_bytes': q_bytes, 'prep_trie_bytes': trie_bytes,
        'prep_journal_bytes': journal, 'prep_comp_bytes': comp,
        'prep_page_bytes': page, 'prep_peak_bytes': peak,
        'prep_launches': prep_launches,
        'comm_moe': 80, 'comm_rounds': comm_rounds, 'comm_branch': S * B,
        'ver_rows': m, 'ver_grouped': 1 if rt.grouped else 0,
        'ver_launches': 40 * rt.launches + 40 * rt.memsets,
        'ver_traversals': 40 * K_RANKS * rt.traversals,
        'ver_lds': lds, 'ver_padding': 40 * K_RANKS * rt.padding,
        'corr_state_bytes': corr_state, 'corr_launches': corr_launches,
        'corr_copies': copies,
        'deliv_callbacks': S, 'clean_rows': S * R, 'clean_launches': 1,
    }

def sched_cost(feat, cfg):
    sc = scheduled_counts(feat, cfg)
    w = cfg.w
    return sum((F(sc[k]) * w[k] for k in sc), F(0)), sc

def outcome_cost(E, draws, residual, cfg):
    w = cfg.w
    return E * w['deliv_tokens'] + draws * w['corr_draws'] + residual * w['corr_residual_draws']

# -------------------------------------------------------------------------- DP core
class Cand:
    __slots__ = ('m', 'E', 'feat', 'draws', 'resid', 'shape')

    def __init__(self, m, E, feat, draws, resid, shape):
        self.m = m
        self.E = E
        self.feat = feat
        self.draws = draws
        self.resid = resid
        self.shape = shape

def prune_dom(cands):
    """Exact dominance for fixed lambda objective.

    For a fixed lambda only m and feat matter (shape is reporting only).  Keep
    the max-m candidate per feat, then drop feats dominated componentwise.
    scheduled_counts is monotone in feat except corr_copies (chain=2, fork=0),
    so dominance requires the same fork flag.
    """
    best = {}
    for c in cands:
        key = (c.feat, c.feat[1] > 0)
        old = best.get(key)
        if old is None or c.m > old.m:
            best[key] = c
    uniq = sorted(best.values(), key=lambda c: (-c.m, c.feat))
    kept = []
    for c in uniq:
        cf = c.feat
        cfork = cf[1] > 0
        dom = False
        for k in kept:
            if k.m < c.m:
                continue
            kf = k.feat
            if (kf[1] > 0) != cfork:
                continue
            if (kf[0] <= cf[0] and kf[1] <= cf[1] and kf[2] <= cf[2]
                    and kf[3] <= cf[3] and kf[4] <= cf[4] and kf[5] <= cf[5]):
                dom = True
                break
        if not dom:
            kept.append(c)
    return kept

def feat_leaf():
    return (1, 0, 1, 1, 0, 0)

def feat_chain(child, is_u2, is_q):
    R, B, h, Sm, u2, q = child
    nR = 1 + R
    nB = B
    nh = 1 + h
    nSm = Sm if nB > 0 else nR
    return (nR, nB, nh, nSm, u2 + (1 if is_u2 else 0), q + (1 if is_q else 0))

def feat_fork(children_feats, child_heights):
    R = 1
    B = 1
    h = 1 + max(child_heights)
    Sm = max(child_heights)
    u2 = q = 0
    for (cR, cB, ch, cSm, cu2, cq) in children_feats:
        R += cR
        B += cB
        u2 += cu2
        q += cq
        if cB > 0:
            Sm = max(Sm, cSm)
    return (R, B, h, Sm, u2, q)

def solve_lambda(dist, cfg, max_rows, fork_mode, lam, exact_rows=False):
    """DP maximizing E - lam*C (E expected commits, C total expected cost).

    If exact_rows is True, root schedules use exactly max_rows scheduled rows;
    otherwise the best schedule over rows 1..max_rows is returned.
    """
    w = cfg.w
    L = cfg.max_depth if cfg.max_depth is not None else 10**9
    root_fork = {'chain': 0, 'single': 1, 'tree': -1}[fork_mode]
    w_del = w['deliv_tokens']
    w_draw = w['corr_draws']
    w_res = w['corr_residual_draws']

    @lru_cache(maxsize=None)
    def rec(d, b, fork_left):
        if b < 1 or d >= L:
            return ()
        p, eos = dist.at(d)
        rank = dist.rank(d)
        local_draw = F(0) if cfg.greedy else F(1)
        out = []

        def local_m(E, draws, resid):
            V = w_del * E + w_draw * draws + w_res * resid
            return E - lam * V

        def add(E, feat, draws, resid, shape):
            out.append(Cand(local_m(E, draws, resid), E, feat, draws, resid, shape))

        if b == 1:
            add(F(1), feat_leaf(), local_draw, F(0), ('leaf',))
            return tuple(prune_dom(out))

        # chain deterministic child
        ord_toks = sorted(range(8), key=lambda i: (-p[i], i))
        if cfg.token_limit is not None:
            ord_toks = ord_toks[:cfg.token_limit]
        toks = list(rank)[:1] if cfg.mode == 'qrank' else ord_toks
        for c in toks:
            wgt = p[c]
            if wgt == 0:
                continue
            for ch in rec(d + 1, b - 1, fork_left):
                E = F(1) + wgt * ch.E
                draws = local_draw + wgt * ch.draws
                resid = wgt * ch.resid
                feat = feat_chain(ch.feat, False, False)
                add(E, feat, draws, resid, ('det', c, ch.shape))

        # U2 exact-Q law over two candidates
        if cfg.mode == 'oracle':
            pair = tuple(sorted(range(8), key=lambda i: (-p[i], i))[:2])
        else:
            pair = tuple(rank[:2])
        if cfg.token_limit is not None and cfg.mode == 'oracle':
            pair = pair[:cfg.token_limit]
        if len(pair) == 2:
            a = sum((min(p[c], F(1, 2)) for c in pair), F(0))
            if a > 0:
                for ch in rec(d + 1, b - 1, fork_left):
                    E = F(1) + a * ch.E
                    if cfg.greedy:
                        local_d = F(0); local_r = F(0)
                    else:
                        local_r = F(1) - a
                        local_d = F(1) + local_r
                    draws = local_d + a * ch.draws
                    resid = local_r + a * ch.resid
                    feat = feat_chain(ch.feat, True, False)
                    add(E, feat, draws, resid, ('u2', pair, ch.shape))

        # exact-Q with actual frozen Q law
        if not cfg.greedy:
            a = dist.overlap(d)
            if a > 0:
                for ch in rec(d + 1, b - 1, fork_left):
                    E = F(1) + a * ch.E
                    local_r = F(1) - a
                    local_d = F(1) + local_r
                    draws = local_d + a * ch.draws
                    resid = local_r + a * ch.resid
                    feat = feat_chain(ch.feat, False, True)
                    add(E, feat, draws, resid, ('q', ch.shape))

        # fork action(s)
        if fork_left != 0 and b >= 3:
            child_fork = fork_left - 1 if fork_left > 0 else -1
            order = sorted(range(8), key=lambda i: (-p[i], i)) if cfg.mode == 'oracle' else list(rank)
            if cfg.token_limit is not None and cfg.mode == 'oracle':
                order = order[:cfg.token_limit]
            max_k = 2 if fork_mode == 'single' else min(8, b - 1)
            for k in range(2, max_k + 1):
                toks = tuple(order[:k])
                weights = [p[c] for c in toks]
                if sum(weights, F(0)) == 0:
                    continue
                if k == 2:
                    allocs = [(b1, b - 1 - b1) for b1 in range(1, b - 1)]
                else:
                    if 1 + k != b:
                        continue  # wide fork children are leaves
                    allocs = [(1,) * k]
                for alloc in allocs:
                    child_lists = [rec(d + 1, a_i, child_fork) for a_i in alloc]
                    if any(not cl for cl in child_lists):
                        continue
                    for combo in itertools.product(*child_lists):
                        E = F(1)
                        draws = local_draw
                        resid = F(0)
                        cfeats = []
                        cheights = []
                        schild = []
                        for c, wgt, ch in zip(toks, weights, combo):
                            E += wgt * ch.E
                            draws += wgt * ch.draws
                            resid += wgt * ch.resid
                            cfeats.append(ch.feat)
                            cheights.append(ch.feat[2])
                            schild.append((c, ch.shape))
                        feat = feat_fork(cfeats, cheights)
                        add(E, feat, draws, resid, ('fork', tuple(schild)))

        return tuple(prune_dom(out))

    if exact_rows:
        rows_list = [max_rows]
    else:
        rows_list = range(1, max_rows + 1)
    best = None
    for R in rows_list:
        for c in rec(0, R, root_fork):
            sc, _ = sched_cost(c.feat, cfg)
            V = w_del * c.E + w_draw * c.draws + w_res * c.resid
            obj = c.E - lam * (sc + V)
            cand = (obj, c)
            if best is None or obj > best[0]:
                best = cand
    if exact_rows:
        return best[1] if best else None
    return best[1] if best else None

# ----------------------------------------------- scalar chain / single-fork solvers
class ChainSeg:
    __slots__ = ('val', 'E', 'draws', 'resid', 'qcost', 'feat', 'shape')

    def __init__(self, val, E, draws, resid, qcost, feat, shape):
        self.val = val
        self.E = E
        self.draws = draws
        self.resid = resid
        self.qcost = qcost
        self.feat = feat
        self.shape = shape

def qbytes_cost_for_action(kind, cfg):
    w = cfg.w
    if kind == 'u2':
        return F(8) * w['prep_q_bytes']
    if kind == 'q':
        if cfg.filtered:
            return F(cfg.vocab_n * 8) * w['prep_q_bytes']
        return F(0)  # unfiltered slab handled as a step flag below
    return F(0)

def chain_actions_at(dist, cfg, d):
    """Yield (kind, token_or_pair, edge_weight, local_draws, local_resid, qcost)."""
    p, eos = dist.at(d)
    rank = dist.rank(d)
    local_draw = F(0) if cfg.greedy else F(1)
    ord_toks = sorted(range(8), key=lambda i: (-p[i], i))
    if cfg.token_limit is not None:
        ord_toks = ord_toks[:cfg.token_limit]
    toks = list(rank)[:1] if cfg.mode == 'qrank' else ord_toks
    for c in toks:
        wgt = p[c]
        if wgt > 0:
            yield ('det', c, wgt, local_draw, F(0))
    pair = (tuple(sorted(range(8), key=lambda i: (-p[i], i))[:2])
            if cfg.mode == 'oracle' else tuple(rank[:2]))
    if cfg.token_limit is not None and cfg.mode == 'oracle':
        pair = pair[:cfg.token_limit]
    if len(pair) == 2:
        a = sum((min(p[c], F(1, 2)) for c in pair), F(0))
        if a > 0:
            if cfg.greedy:
                ld, lr = F(0), F(0)
            else:
                lr = F(1) - a
                ld = F(1) + lr
            yield ('u2', pair, a, ld, lr)
    if not cfg.greedy:
        a = dist.overlap(d)
        if a > 0:
            lr = F(1) - a
            ld = F(1) + lr
            yield ('q', None, a, ld, lr)

def solve_chain_seg(dist, cfg, lam, d, length, memo=None):
    """Optimal chain segment of exactly `length` nodes starting at depth d.

    Objective: E - lam*(outcome_cost + q_bytes_cost), conditional arrival=1.
    """
    if memo is None:
        memo = {}
    key = (d, length)
    if key in memo:
        return memo[key]
    w = cfg.w
    w_del = w['deliv_tokens']
    w_draw = w['corr_draws']
    w_res = w['corr_residual_draws']
    local_draw_leaf = F(0) if cfg.greedy else F(1)
    if length == 1:
        E = F(1)
        draws = local_draw_leaf
        resid = F(0)
        qcost = F(0)
        V = w_del * E + w_draw * draws + w_res * resid
        seg = ChainSeg(E - lam * (V + qcost), E, draws, resid, qcost,
                       feat_leaf(), ('leaf',))
        memo[key] = seg
        return seg
    child = solve_chain_seg(dist, cfg, lam, d + 1, length - 1, memo)
    best = None
    for kind, tok, a, ld, lr in chain_actions_at(dist, cfg, d):
        qcost = qbytes_cost_for_action(kind, cfg)
        E = F(1) + a * child.E
        draws = ld + a * child.draws
        resid = lr + a * child.resid
        tot_qcost = qcost + a * child.qcost
        val = (F(1) - lam * (w_del + w_draw * ld + w_res * lr + qcost)) + a * child.val
        if kind == 'det':
            feat = feat_chain(child.feat, False, False)
            shape = ('det', tok, child.shape)
        elif kind == 'u2':
            feat = feat_chain(child.feat, True, False)
            shape = ('u2', tok, child.shape)
        else:
            feat = feat_chain(child.feat, False, True)
            shape = ('q', child.shape)
        seg = ChainSeg(val, E, draws, resid, tot_qcost, feat, shape)
        if best is None or seg.val > best.val:
            best = seg
    memo[key] = best
    return best

def solve_chain(dist, cfg, lam, R):
    seg = solve_chain_seg(dist, cfg, lam, 0, R)
    sc, scounts = sched_cost(seg.feat, cfg)
    w = cfg.w
    V = w['deliv_tokens'] * seg.E + w['corr_draws'] * seg.draws + w['corr_residual_draws'] * seg.resid
    # exact total cost (seg.val already includes q bytes; recompute cleanly)
    total_cost = sc + V
    # For filtered mode scalar DP is exact; unfiltered slab/comm flag checked here.
    obj = seg.E - lam * total_cost
    return {'E': seg.E, 'cost': total_cost, 'obj': obj, 'feat': seg.feat,
            'shape': seg.shape, 'draws': seg.draws, 'resid': seg.resid,
            'counts': scounts, 'V': V, 'fork_depth': None, 'l1': 0, 'l2': 0,
            'fork_tokens': None}

def solve_single_fork(dist, cfg, lam, R, fixed_C=None):
    """Best single-fork schedule with exactly R rows (filtered mode exact).

    Fork node at depth C, trunk length C above it, two chain branches l1,l2>=1
    with C+1+l1+l2=R.  Tokens at fork are top-2 Q ranks (qrank) or top-2 P
    tokens (oracle); both branch assignments are tried.
    """
    if R < 3:
        return solve_chain(dist, cfg, lam, R)
    w = cfg.w
    w_del = w['deliv_tokens']
    w_draw = w['corr_draws']
    w_res = w['corr_residual_draws']
    memo = {}
    chrec = solve_chain(dist, cfg, lam, R)
    best = chrec
    C_list = [fixed_C] if fixed_C is not None else list(range(0, R - 2))
    for C in C_list:
        pC, _ = dist.at(C)
        if cfg.mode == 'oracle':
            pair = tuple(sorted(range(8), key=lambda i: (-pC[i], i))[:2])
        else:
            pair = tuple(dist.rank(C)[:2])
        if cfg.token_limit is not None and cfg.mode == 'oracle':
            pair = pair[:cfg.token_limit]
        if len(pair) != 2:
            continue
        rem = R - C - 1
        for l1 in range(1, rem):
            l2 = rem - l1
            seg1 = solve_chain_seg(dist, cfg, lam, C + 1, l1, memo)
            seg2 = solve_chain_seg(dist, cfg, lam, C + 1, l2, memo)
            for (c1, c2) in ((pair[0], pair[1]), (pair[1], pair[0])):
                wt1 = pC[c1]
                wt2 = pC[c2]
                if wt1 == 0 and wt2 == 0:
                    continue
                local_draw = F(0) if cfg.greedy else F(1)
                E_fork = F(1) + wt1 * seg1.E + wt2 * seg2.E
                draws_fork = local_draw + wt1 * seg1.draws + wt2 * seg2.draws
                resid_fork = wt1 * seg1.resid + wt2 * seg2.resid
                qcost_fork = wt1 * seg1.qcost + wt2 * seg2.qcost
                val_fork = (F(1) - lam * (w_del + w_draw * local_draw)) + \
                    wt1 * seg1.val + wt2 * seg2.val
                feat_f = feat_fork([seg1.feat, seg2.feat], [seg1.feat[2], seg2.feat[2]])
                shape_fork = ('fork', ((c1, seg1.shape), (c2, seg2.shape)))
                # trunk backward DP from depth C-1 down to 0
                E_next, draws_next, resid_next, qcost_next = E_fork, draws_fork, resid_fork, qcost_fork
                val_next = val_fork
                shape_next = shape_fork
                feat_next = feat_f
                ok = True
                for d in range(C - 1, -1, -1):
                    bchoice = None
                    for kind, tok, a, ld, lr in chain_actions_at(dist, cfg, d):
                        qcost = qbytes_cost_for_action(kind, cfg)
                        E = F(1) + a * E_next
                        draws = ld + a * draws_next
                        resid = lr + a * resid_next
                        tq = qcost + a * qcost_next
                        val = (F(1) - lam * (w_del + w_draw * ld + w_res * lr + qcost)) + a * val_next
                        if kind == 'det':
                            feat = feat_chain(feat_next, False, False)
                            shape = ('det', tok, shape_next)
                        elif kind == 'u2':
                            feat = feat_chain(feat_next, True, False)
                            shape = ('u2', tok, shape_next)
                        else:
                            feat = feat_chain(feat_next, False, True)
                            shape = ('q', shape_next)
                        cand = (val, E, draws, resid, tq, feat, shape)
                        if bchoice is None or cand[0] > bchoice[0]:
                            bchoice = cand
                    if bchoice is None:
                        ok = False
                        break
                    val_next, E_next, draws_next, resid_next, qcost_next, feat_next, shape_next = bchoice
                if not ok:
                    continue
                sc, scounts = sched_cost(feat_next, cfg)
                V = w_del * E_next + w_draw * draws_next + w_res * resid_next
                total_cost = sc + V
                obj = E_next - lam * total_cost
                rec = {'E': E_next, 'cost': total_cost, 'obj': obj, 'feat': feat_next,
                       'shape': shape_next, 'draws': draws_next, 'resid': resid_next,
                       'counts': scounts, 'V': V, 'fork_depth': C, 'l1': l1, 'l2': l2,
                       'fork_tokens': (c1, c2)}
                if best is None or rec['obj'] > best['obj']:
                    best = rec
    return best


def rec_full_counts(rec, cfg):
    """Full metric count vector for a schedule record (per step, cfg.slots applied)."""
    S = cfg.slots
    sc = scheduled_counts(rec['feat'], cfg)
    counts = {k: F(v) for k, v in sc.items()}
    counts['deliv_tokens'] = S * rec['E']
    counts['corr_draws'] = S * rec['draws']
    counts['corr_residual_draws'] = S * rec['resid']
    return counts

def counts_cost(counts, cfg):
    return sum((counts[k] * cfg.w[k] for k in counts), F(0))

def rec_cost_slots(rec, cfg):
    counts = rec_full_counts(rec, cfg)
    return counts_cost(counts, cfg), counts

def shape_full_counts(shape, dist, cfg):
    E, dr, rs, feat = shape_stats(shape, dist, cfg)
    sc = scheduled_counts(feat, cfg)
    counts = {k: F(v) for k, v in sc.items()}
    S = cfg.slots
    counts['deliv_tokens'] = S * E
    counts['corr_draws'] = S * dr
    counts['corr_residual_draws'] = S * rs
    return E, dr, rs, feat, counts

# ------------------------------------------------------------ shape evaluation tools
def shape_stats(shape, dist, cfg):
    L = cfg.max_depth if cfg.max_depth is not None else 10**9
    def ev(sh, d):
        if d >= L:
            raise ValueError('depth past censoring')
        kind = sh[0]
        p, eos = dist.at(d)
        local_draw = F(0) if cfg.greedy else F(1)
        if kind == 'leaf':
            return F(1), local_draw, F(0), feat_leaf()
        if kind == 'det':
            c, child = sh[1], sh[2]
            E, dr, rs, feat = ev(child, d + 1)
            wgt = p[c]
            return (F(1) + wgt * E, local_draw + wgt * dr, wgt * rs,
                    feat_chain(feat, False, False))
        if kind == 'u2':
            pair = sh[1]
            a = sum((min(p[c], F(1, 2)) for c in pair), F(0))
            child = sh[2]
            E, dr, rs, feat = ev(child, d + 1)
            if cfg.greedy:
                local_d = F(0); local_r = F(0)
            else:
                local_r = F(1) - a
                local_d = F(1) + local_r
            return (F(1) + a * E, local_d + a * dr, local_r + a * rs,
                    feat_chain(feat, True, False))
        if kind == 'q':
            a = dist.overlap(d)
            child = sh[1]
            E, dr, rs, feat = ev(child, d + 1)
            if cfg.greedy:
                local_d = F(0); local_r = F(0)
            else:
                local_r = F(1) - a
                local_d = F(1) + local_r
            return (F(1) + a * E, local_d + a * dr, local_r + a * rs,
                    feat_chain(feat, False, True))
        if kind == 'fork':
            children = sh[1]
            E = F(1)
            dr = local_draw
            rs = F(0)
            feats = []
            heights = []
            for c, child in children:
                cE, cdr, crs, cfeat = ev(child, d + 1)
                wgt = p[c]
                E += wgt * cE
                dr += wgt * cdr
                rs += wgt * crs
                feats.append(cfeat)
                heights.append(cfeat[2])
            feat = feat_fork(feats, heights)
            return E, dr, rs, feat
        raise ValueError(kind)
    E, dr, rs, feat = ev(shape, 0)
    return E, dr, rs, feat

def total_cost_of_shape(shape, dist, cfg):
    E, dr, rs, feat = shape_stats(shape, dist, cfg)
    sc, scounts = sched_cost(feat, cfg)
    vc = outcome_cost(E, dr, rs, cfg)
    return E, sc + vc, dr, rs, feat, scounts

def describe_shape(shape, depth=0):
    kind = shape[0]
    if kind == 'leaf':
        return f'd{depth}:leaf'
    if kind == 'det':
        return f'd{depth}:det({shape[1]})->' + describe_shape(shape[2], depth + 1)
    if kind == 'u2':
        return f'd{depth}:u2({shape[1]})->' + describe_shape(shape[2], depth + 1)
    if kind == 'q':
        return f'd{depth}:q->' + describe_shape(shape[1], depth + 1)
    if kind == 'fork':
        parts = [f'{c}:' + describe_shape(ch, depth + 1) for c, ch in shape[1]]
        return f'd{depth}:fork[' + ','.join(parts) + ']'
    return str(shape)

# --------------------------------------------------------------------- anchor checks
def anchors():
    print('== anchors (a149/d163 exact law reproduction) ==')
    P, Q = fixture('skew_flat8')
    p0, p1 = P[0], P[1]
    overlap = sum((min(x, y) for x, y in zip(P, Q)), F(0))
    u2 = series(min(p0, F(1, 2)) + min(p1, F(1, 2)), 32)
    raw = series(overlap, 32)
    rank2 = series(max(p0, p1), 32)
    # D163 best2 shape (a149 shape(): expand max (q-mass, index) available node,
    # fan=2 tokens 0,1; q is uniform over 8 so mass = 1/8^depth).
    paths = [()]
    mass = [F(1)]
    avail = [0]
    while len(paths) < 32:
        u = max(avail, key=lambda i: (mass[i], i))
        avail.remove(u)
        for i in range(2):
            if len(paths) >= 32:
                break
            avail.append(len(paths))
            paths.append(paths[u] + (i,))
            mass.append(mass[u] * F(1, 8))
    bfs2 = sum((math.prod((p0 if j == 0 else p1 for j in path), start=F(1)) for path in paths), F(0))
    # D163 bfs2 queue order for reference
    paths_b = [()]
    avail_b = [0]
    while len(paths_b) < 32:
        u = avail_b.pop(0)
        for i in range(2):
            if len(paths_b) >= 32:
                break
            paths_b.append(paths_b[u] + (i,))
            avail_b.append(len(paths_b) - 1)
    bfs2q = sum((math.prod((p0 if j == 0 else p1 for j in path), start=F(1)) for path in paths_b), F(0))
    print(f'bfs2_queue={float(bfs2q):.6f}')
    print(f'skew p0={float(p0):.6f} p1={float(p1):.6f} top2={float(p0+p1):.6f} '
          f'overlap={float(overlap):.6f} U2={float(u2):.6f} raw={float(raw):.6f} '
          f'rank2={float(rank2):.6f} bfs2={float(bfs2):.6f}')
    assert f'{float(u2):.4f}' == '4.5066' or abs(float(u2) - 4.506584) < 1e-5
    assert abs(float(bfs2) - 4.647719) < 1e-5
    # plateau exact-q and star
    P, Q = fixture('plateau8_trunc')
    ov = sum((min(x, y) for x, y in zip(P, Q)), F(0))
    exact = series(ov, 32)
    star8 = F(1) + sum(P[:8], F(0))
    star31 = F(1) + sum(P[:31], F(0))
    print(f'plateau8 exactq={float(exact):.6f} star8={float(star8):.6f} star31={float(star31):.6f} '
          f'P(top8)={float(sum(P[:8],F(0))):.6f}')
    assert abs(float(exact) - 24.688050) < 1e-4
    assert abs(float(star31) - 1.982964) < 1e-4
    # peaked exact-q, overconf exact-q, flat oracle
    P, Q = fixture('peaked_top4')
    ov = sum((min(x, y) for x, y in zip(P, Q)), F(0))
    print(f'peaked exactq={float(series(ov,32)):.6f}')
    assert abs(float(series(ov, 32)) - 18.667400) < 1e-3
    P, Q = fixture('overconf_sharp')
    ov = sum((min(x, y) for x, y in zip(P, Q)), F(0))
    print(f'overconf exactq={float(series(ov,32)):.6f}')
    assert abs(float(series(ov, 32)) - 2.863060) < 1e-3
    print(f'flat_oracle exactq={float(series(F(1),32)):.6f} star31={float(F(1)+F(31,1024)):.6f}')
    assert series(F(1), 32) == 32


# ------------------------------------------------------- tree builder / exhaustive
def build_best2_shape(R, p0, p1):
    paths = [()]
    mass = [F(1)]
    avail = [0]
    while len(paths) < R:
        u = max(avail, key=lambda i: (mass[i], i))
        avail.remove(u)
        for i in range(2):
            if len(paths) >= R:
                break
            avail.append(len(paths))
            paths.append(paths[u] + (i,))
            mass.append(mass[u] * F(1, 8))
    pathset = set(paths)

    def build(prefix):
        children = [i for i in (0, 1) if prefix + (i,) in pathset]
        if not children:
            return ('leaf',)
        if len(children) == 1:
            return ('det', children[0], build(prefix + (children[0],)))
        return ('fork', tuple((c, build(prefix + (c,))) for c in children))
    return build(())

def allowed_tokens_at(dist, cfg, d):
    p, _ = dist.at(d)
    rank = dist.rank(d)
    if cfg.mode == 'qrank':
        return list(rank)
    order = sorted(range(8), key=lambda i: (-p[i], i))
    if cfg.token_limit is not None:
        order = order[:cfg.token_limit]
    return order

def enumerate_shapes(dist, cfg, R, fork_mode):
    """All shapes with exactly R rows under the same action/token rules as DP."""
    L = cfg.max_depth if cfg.max_depth is not None else 10**9
    fork_limit = {'chain': 0, 'single': 1, 'tree': 999}[fork_mode]
    memo = {}

    def gen(d, b, forks_used):
        key = (d, b, forks_used)
        if key in memo:
            return memo[key]
        if b < 1 or d >= L:
            return ()
        out = set()
        if b == 1:
            out.add(('leaf',))
            memo[key] = tuple(out)
            return memo[key]
        p, _ = dist.at(d)
        rank = dist.rank(d)
        order = allowed_tokens_at(dist, cfg, d)
        # det
        toks = list(rank)[:1] if cfg.mode == 'qrank' else order
        for c in toks:
            if p[c] == 0:
                continue
            for ch in gen(d + 1, b - 1, forks_used):
                out.add(('det', c, ch))
        # u2
        pair = (tuple(sorted(range(8), key=lambda i: (-p[i], i))[:2])
                if cfg.mode == 'oracle' else tuple(rank[:2]))
        if cfg.token_limit is not None and cfg.mode == 'oracle':
            pair = pair[:cfg.token_limit]
        if len(pair) == 2:
            a = sum((min(p[c], F(1, 2)) for c in pair), F(0))
            if a > 0:
                for ch in gen(d + 1, b - 1, forks_used):
                    out.add(('u2', pair, ch))
        # q
        if not cfg.greedy and dist.overlap(d) > 0:
            for ch in gen(d + 1, b - 1, forks_used):
                out.add(('q', ch))
        # fork
        if forks_used < fork_limit and b >= 3:
            max_k = 2 if fork_mode == 'single' else min(8, b - 1)
            for k in range(2, max_k + 1):
                toks = tuple(order[:k])
                if sum((p[c] for c in toks), F(0)) == 0:
                    continue
                if k == 2:
                    for b1 in range(1, b - 1):
                        b2 = b - 1 - b1
                        for c1, c2 in ((toks[0], toks[1]), (toks[1], toks[0])):
                            for s1 in gen(d + 1, b1, forks_used + 1):
                                for s2 in gen(d + 1, b2, forks_used + 1):
                                    out.add(('fork', ((c1, s1), (c2, s2))))
                else:
                    if 1 + k != b:
                        continue
                    out.add(('fork', tuple((c, ('leaf',)) for c in toks)))
        memo[key] = tuple(out)
        return memo[key]

    return gen(0, R, 0)

def exact_objective_shape(shape, dist, cfg, lam):
    E, dr, rs, feat, counts = shape_full_counts(shape, dist, cfg)
    C = counts_cost(counts, cfg)
    return E - lam * C, E, C, counts, feat

def exhaustive_validate(cases):
    print('\n== exhaustive small enumeration validation ==')
    checks = 0
    for (dname, dist, mode, R, lam, fork_mode) in cases:
        cfg = Config(mode=mode, token_limit=2)
        shapes = enumerate_shapes(dist, cfg, R, fork_mode)
        best = None
        for sh in shapes:
            obj, E, C, counts, feat = exact_objective_shape(sh, dist, cfg, lam)
            if best is None or obj > best[0]:
                best = (obj, E, C, sh)
        if fork_mode == 'chain':
            rec = solve_chain(dist, cfg, lam, R)
            dpobj = rec['E'] - lam * rec_cost_slots(rec, cfg)[0]
        elif fork_mode == 'single':
            rec = solve_single_fork(dist, cfg, lam, R)
            dpobj = rec['E'] - lam * rec_cost_slots(rec, cfg)[0] if rec else None
        else:
            cand = solve_lambda(dist, cfg, R, fork_mode, lam, exact_rows=True)
            if cand is None:
                dpobj = None
            else:
                sc, _ = sched_cost(cand.feat, cfg)
                V = (cfg.w['deliv_tokens'] * cand.E + cfg.w['corr_draws'] * cand.draws
                     + cfg.w['corr_residual_draws'] * cand.resid)
                dpobj = cand.E - lam * (sc + V)
        ok = dpobj is not None and abs(float(dpobj) - float(best[0])) < 1e-9
        print(f'  {dname} {mode} {fork_mode} R={R} lam={float(lam):.3f} '
              f'shapes={len(shapes)} ex_obj={float(best[0]):.6f} dp_obj={float(dpobj):.6f} '
              f'{"PASS" if ok else "FAIL"}')
        assert ok, (dname, mode, fork_mode, R, lam, dpobj, best)
        checks += 1
    print(f'EXHAUSTIVE checks={checks} failures=0')

# ---------------------------------------------------------------- greedy selector
def shape_rows(shape):
    k = shape[0]
    if k == 'leaf':
        return 1
    if k in ('det', 'u2'):
        return 1 + shape_rows(shape[2])
    if k == 'q':
        return 1 + shape_rows(shape[1])
    if k == 'fork':
        return 1 + sum(shape_rows(ch) for _, ch in shape[1])
    raise ValueError(k)

def shape_forks(shape):
    k = shape[0]
    if k == 'leaf':
        return 0
    if k in ('det', 'u2'):
        return shape_forks(shape[2])
    if k == 'q':
        return shape_forks(shape[1])
    if k == 'fork':
        return 1 + sum(shape_forks(ch) for _, ch in shape[1])
    raise ValueError(k)

def replace_at(shape, path, new_node):
    if not path:
        return new_node
    idx = path[0]
    if shape[0] in ('det', 'u2'):
        child = shape[2]
        return (shape[0], shape[1], replace_at(child, path[1:], new_node))
    if shape[0] == 'q':
        return ('q', replace_at(shape[1], path[1:], new_node))
    if shape[0] == 'fork':
        ch = list(shape[1])
        c, sub = ch[idx]
        ch[idx] = (c, replace_at(sub, path[1:], new_node))
        return ('fork', tuple(ch))
    raise ValueError(shape)

def iter_nodes(shape, path=(), depth=0):
    yield path, shape, depth
    k = shape[0]
    if k in ('det', 'u2'):
        yield from iter_nodes(shape[2], path + ('c',), depth + 1)
    elif k == 'q':
        yield from iter_nodes(shape[1], path + ('c',), depth + 1)
    elif k == 'fork':
        for i, (c, sub) in enumerate(shape[1]):
            yield from iter_nodes(sub, path + (i,), depth + 1)

def greedy_build(dist, cfg, lam, R, fork_mode, max_steps=100):
    fork_limit = {'chain': 0, 'single': 1, 'tree': 999}[fork_mode]
    L = cfg.max_depth if cfg.max_depth is not None else 10**9
    shape = ('leaf',)
    def eval_sh(sh):
        obj, E, C, counts, feat = exact_objective_shape(sh, dist, cfg, lam)
        return obj, E, C, feat
    cur_obj, cur_E, cur_C, cur_feat = eval_sh(shape)
    for _ in range(max_steps):
        rows = shape_rows(shape)
        if rows >= R:
            break
        best_mod = None
        for path, node, depth in list(iter_nodes(shape)):
            if depth >= L:
                continue
            k = node[0]
            order = allowed_tokens_at(dist, cfg, depth)
            rank = dist.rank(depth)
            p, _ = dist.at(depth)
            if k == 'leaf':
                # add chain child (adds 1 row)
                if rows + 1 <= R:
                    toks = list(rank)[:1] if cfg.mode == 'qrank' else order
                    for c in toks:
                        if p[c] == 0:
                            continue
                        new = ('det', c, ('leaf',))
                        sh2 = replace_at(shape, path, new)
                        obj2, E2, C2, feat2 = eval_sh(sh2)
                        gain = obj2 - cur_obj
                        if gain > 0:
                            score = gain / 1
                            if best_mod is None or score > best_mod[0]:
                                best_mod = (score, sh2, obj2, E2, C2, feat2)
                    pair = (tuple(sorted(range(8), key=lambda i: (-p[i], i))[:2])
                            if cfg.mode == 'oracle' else tuple(rank[:2]))
                    if cfg.token_limit is not None and cfg.mode == 'oracle':
                        pair = pair[:cfg.token_limit]
                    if len(pair) == 2 and sum((min(p[c], F(1, 2)) for c in pair), F(0)) > 0:
                        new = ('u2', pair, ('leaf',))
                        sh2 = replace_at(shape, path, new)
                        obj2, E2, C2, feat2 = eval_sh(sh2)
                        gain = obj2 - cur_obj
                        if gain > 0:
                            score = gain / 1
                            if best_mod is None or score > best_mod[0]:
                                best_mod = (score, sh2, obj2, E2, C2, feat2)
                    if not cfg.greedy and dist.overlap(depth) > 0:
                        new = ('q', ('leaf',))
                        sh2 = replace_at(shape, path, new)
                        obj2, E2, C2, feat2 = eval_sh(sh2)
                        gain = obj2 - cur_obj
                        if gain > 0:
                            score = gain / 1
                            if best_mod is None or score > best_mod[0]:
                                best_mod = (score, sh2, obj2, E2, C2, feat2)
                # add fork with two leaf children (adds 2 rows)
                if shape_forks(shape) < fork_limit and rows + 2 <= R and depth + 1 < L:
                    toks = order[:2]
                    if len(toks) == 2 and sum((p[c] for c in toks), F(0)) > 0:
                        new = ('fork', ((toks[0], ('leaf',)), (toks[1], ('leaf',))))
                        sh2 = replace_at(shape, path, new)
                        obj2, E2, C2, feat2 = eval_sh(sh2)
                        gain = obj2 - cur_obj
                        if gain > 0:
                            score = gain / 2
                            if best_mod is None or score > best_mod[0]:
                                best_mod = (score, sh2, obj2, E2, C2, feat2)
            elif k in ('det', 'u2', 'q'):
                # equal-row law upgrades
                if rows <= R:
                    alternatives = []
                    if k != 'q' and not cfg.greedy and dist.overlap(depth) > 0:
                        alternatives.append(('q', node[2] if k != 'q' else node[1]))
                    if k != 'u2':
                        pair = (tuple(sorted(range(8), key=lambda i: (-p[i], i))[:2])
                                if cfg.mode == 'oracle' else tuple(rank[:2]))
                        if cfg.token_limit is not None and cfg.mode == 'oracle':
                            pair = pair[:cfg.token_limit]
                        if len(pair) == 2 and sum((min(p[c], F(1, 2)) for c in pair), F(0)) > 0:
                            child = node[2] if k != 'q' else node[1]
                            alternatives.append(('u2', pair, child))
                    if k != 'det':
                        toks = list(rank)[:1] if cfg.mode == 'qrank' else order
                        child = node[2] if k != 'q' else node[1]
                        for c in toks:
                            if p[c] > 0:
                                alternatives.append(('det', c, child))
                    for new in alternatives:
                        sh2 = replace_at(shape, path, new)
                        obj2, E2, C2, feat2 = eval_sh(sh2)
                        gain = obj2 - cur_obj
                        if gain > 0:
                            score = gain  # equal rows
                            if best_mod is None or score > best_mod[0]:
                                best_mod = (score, sh2, obj2, E2, C2, feat2)
                # convert chain node into a fork: existing child + new leaf (adds 1 row)
                if shape_forks(shape) < fork_limit and rows + 1 <= R and depth + 1 < L:
                    child = node[2] if k in ('det', 'u2') else node[1]
                    if k in ('det', 'u2'):
                        old_c = node[1] if k == 'det' else None
                    else:
                        old_c = None
                    toks = order[:2]
                    if len(toks) == 2:
                        # pick two distinct tokens; keep old det token if present
                        if k == 'det':
                            c_old = node[1]
                            c_other = next((c for c in order if c != c_old), None)
                            if c_other is not None:
                                toks = (c_old, c_other)
                        new = ('fork', ((toks[0], child), (toks[1], ('leaf',))))
                        sh2 = replace_at(shape, path, new)
                        obj2, E2, C2, feat2 = eval_sh(sh2)
                        gain = obj2 - cur_obj
                        if gain > 0:
                            score = gain / 1
                            if best_mod is None or score > best_mod[0]:
                                best_mod = (score, sh2, obj2, E2, C2, feat2)
        if best_mod is None:
            break
        _, shape, cur_obj, cur_E, cur_C, cur_feat = best_mod
    return {'shape': shape, 'obj': cur_obj, 'E': cur_E, 'C': cur_C, 'feat': cur_feat,
            'rows': shape_rows(shape), 'forks': shape_forks(shape)}

# ------------------------------------------------------------- reporting helpers
DIMS = {
    'age': ['age_round', 'age_depth', 'age_branch'],
    'proposal': ['prop_nodes', 'prop_branch'],
    'preparation': ['prep_q_bytes', 'prep_trie_bytes', 'prep_journal_bytes',
                    'prep_comp_bytes', 'prep_page_bytes', 'prep_peak_bytes',
                    'prep_launches'],
    'communication': ['comm_moe', 'comm_rounds', 'comm_branch'],
    'verification': ['ver_rows', 'ver_grouped', 'ver_launches', 'ver_traversals',
                     'ver_lds', 'ver_padding'],
    'correction': ['corr_draws', 'corr_residual_draws', 'corr_state_bytes',
                   'corr_launches', 'corr_copies'],
    'delivery': ['deliv_tokens', 'deliv_callbacks'],
    'cleanup': ['clean_rows', 'clean_launches'],
}

def dim_costs(counts, cfg):
    out = {}
    for dim, keys in DIMS.items():
        out[dim] = sum((counts[k] * cfg.w[k] for k in keys), F(0))
    return out

def print_sched(label, rec_or_shape, dist, cfg):
    if isinstance(rec_or_shape, dict) and 'counts' in rec_or_shape and 'E' in rec_or_shape:
        counts = rec_full_counts(rec_or_shape, cfg)
        E = counts['deliv_tokens'] / cfg.slots
        C = counts_cost(counts, cfg)
        feat = rec_or_shape['feat']
        shape = rec_or_shape['shape']
    else:
        E0, dr, rs, feat, counts = shape_full_counts(rec_or_shape, dist, cfg)
        E = E0
        C = counts_cost(counts, cfg)
        shape = rec_or_shape
    dc = dim_costs(counts, cfg)
    parts = ' '.join(f'{d}={float(dc[d]):.4f}' for d in DIMS)
    print(f'{label}: E={float(E):.6f} C={float(C):.6f} E-C={float(E-C):.6f} feat={feat} '
          f'| {parts}')
    print(f'   shape={describe_shape(shape)[:180]}')
    return counts, E, C

def pair_thresholds(labelA, countsA, EA, labelB, countsB, EB, cfg, lam=F(1)):
    print(f'\n-- cost-matched comparison: {labelA} vs {labelB} --')
    dE = EA - EB
    dC = counts_cost(countsA, cfg) - counts_cost(countsB, cfg)
    print(f'dE={float(dE):.6f} dC_ref={float(dC):.6f} '
          f'rate_ratio_E_per_C={float((EA/counts_cost(countsA,cfg))/(EB/counts_cost(countsB,cfg))):.4f}')
    # dimension cost deltas
    dca = dim_costs(countsA, cfg)
    dcb = dim_costs(countsB, cfg)
    print('dimension delta cost (A-B): ' + ' '.join(
        f'{d}={float(dca[d]-dcb[d]):+.4f}' for d in DIMS))
    # per-metric tie threshold with all other weights at reference
    w = cfg.w
    ties = []
    for k in METRICS:
        dc = countsA.get(k, F(0)) - countsB.get(k, F(0))
        if dc == 0:
            continue
        rest = sum(((countsA.get(j, F(0)) - countsB.get(j, F(0))) * w[j]
                    for j in METRICS if j != k), F(0))
        wk = (dE / lam - rest) / dc
        if wk > 0:
            ties.append((k, wk, dc > 0))
    ties.sort(key=lambda x: x[1])
    for k, wk, uses_more in ties[:10]:
        rel = 'A wins below' if uses_more else 'A wins above'
        print(f'  tie w[{k}]={float(wk):.8g} (ref={float(w[k]):.8g}, {rel})')
    # fixed per-step overhead F added to both arms: E/(F+C)
    CA = counts_cost(countsA, cfg)
    CB = counts_cost(countsB, cfg)
    if EA > EB:
        Fstar = (EB * CA - EA * CB) / (EA - EB)
        print(f'  fixed-overhead crossover F*={float(Fstar):.6f} (E_A/(F+C_A) > E_B/(F+C_B) iff F > F*)')
    elif EA < EB:
        Fstar = (EB * CA - EA * CB) / (EA - EB)
        print(f'  fixed-overhead crossover F*={float(Fstar):.6f} (A wins rate iff F < F*)')
    else:
        print('  equal E; rate determined by C only')
    return ties

def pure_det_single_E(dist, R, mode='oracle'):
    """Best pure target-only deterministic single-fork E (no U2/exact-Q)."""
    def chain_best(d, l):
        if l == 1:
            return F(1)
        p, _ = dist.at(d)
        hit = max(p[i] for i in range(8)) if mode == 'oracle' else p[dist.rank(d)[0]]
        return F(1) + hit * chain_best(d + 1, l - 1)

    best = F(0)
    for C in range(0, R - 2):
        pC, _ = dist.at(C)
        pair = (sorted(range(8), key=lambda i: (-pC[i], i))[:2]
                if mode == 'oracle' else list(dist.rank(C)[:2]))
        rem = R - C - 1
        for l1 in range(1, rem):
            l2 = rem - l1
            for c1, c2 in ((pair[0], pair[1]), (pair[1], pair[0])):
                E_fork = F(1) + pC[c1] * chain_best(C + 1, l1) + pC[c2] * chain_best(C + 1, l2)
                acc = F(0)
                prod = F(1)
                for d in range(C):
                    acc += prod
                    p, _ = dist.at(d)
                    hit = max(p[i] for i in range(8)) if mode == 'oracle' else p[dist.rank(d)[0]]
                    prod *= hit
                total = acc + prod * E_fork
                if total > best:
                    best = total
    return best

def sweep_weight_flip(dist, cfg, lam, R, metric, w_lo, w_hi, fork_mode='single'):
    """Bisection: find w[metric] where best single-fork vs chain objective ties."""
    def diff(wk):
        w = dict(REF_WEIGHTS)
        w[metric] = wk
        c = Config(mode=cfg.mode, token_limit=cfg.token_limit, weights=w)
        if fork_mode == 'single':
            sf = solve_single_fork(dist, c, lam, R)
            sfC, _ = rec_cost_slots(sf, c)
            sfo = sf['E'] - lam * sfC
        else:
            sfo = None
        ch = solve_chain(dist, c, lam, R)
        chC, _ = rec_cost_slots(ch, c)
        cho = ch['E'] - lam * chC
        if fork_mode == 'single':
            return sfo - cho
        return -cho
    dlo = diff(w_lo)
    dhi = diff(w_hi)
    if dlo * dhi > 0:
        return None
    lo, hi = w_lo, w_hi
    for _ in range(70):
        mid = (lo + hi) / 2
        if diff(mid) * diff(lo) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

# -------------------------------------------------------------------------- main
def routing_checks():
    print('== routing / V-shape anchors (d179 source formulas) ==')
    table = [
        (32, 'spread', (193, 633, 0)), (63, 'spread', (379, 1243, 0)),
        (64, 'spread', (385, 1261, 0)), (65, 'spread', (386, 545101, 5754)),
        (126, 'spread', (386, 545101, 5388)),
        (32, 'hot6', (7, 375, 0)), (64, 'hot6', (7, 739, 0)),
        (65, 'hot6', (32, 49501, 90)), (126, 'hot6', (50, 74701, 12)),
    ]
    for m, pat, exp in table:
        r = routing(m, pat)
        got = (r.traversals, r.lds, r.padding)
        assert got == exp, (m, pat, got, exp)
        print(f'  m={m:3d} {pat:6s} trav={r.traversals} lds={r.lds} pad={r.padding} '
              f'launches={r.launches} memset={r.memsets} grouped={int(r.grouped)} OK')
    print('  V caps: kSpecMaxRows=513, kSpecBatchRows=576, kSpecMaxDrafts=512, '
          'grouped_min=65, attention tree gate p.m<=16, learned drafter<=9 rows (S=1)/7 (S>1 full).')
    print('  branch/tree: hypothetical at S=1 m<=16 (kernel gate), source-unattainable m>16 '
          '(no tree plan wiring, forward.cpp pa.tree=nullptr).')
    print('  first unattainable requested shapes: S=1 R32 branch; S=1 R32 learned (<=9 rows); '
          'S=4 R32 suffix under default spec_max_active=3 (17 rows); S=8 R73 (>576 rows).')

def main():
    anchors()
    routing_checks()
    d_skew = dist_skew()
    cfg_q = Config(mode='qrank')
    cfg_o = Config(mode='oracle')

    print('\n== core skew_flat8: raw expected commits and reference cost-matched ==')
    print('reference weights scaled by 1/20; lambda=1 objective = E - C_ref (arbitrary units, NOT timing)')
    for R in (8, 12, 16, 32, 63):
        ch0 = solve_chain(d_skew, cfg_q, F(0), R)
        sf0 = solve_single_fork(d_skew, cfg_q, F(0), R)
        ch1 = solve_chain(d_skew, cfg_q, F(1), R)
        sf1 = solve_single_fork(d_skew, cfg_q, F(1), R)
        print(f'R={R:2d} raw(qrank): chain E={float(ch0["E"]):.6f} '
              f'single E={float(sf0["E"]):.6f} forkC={sf0["fork_depth"]} l=({sf0["l1"]},{sf0["l2"]}) '
              f'tok={sf0["fork_tokens"]} | lam1: chain E={float(ch1["E"]):.6f} '
              f'single E={float(sf1["E"]):.6f} forkC={sf1["fork_depth"]}')
    print(f'pure target-only single-fork raw E (no U2): R16={float(pure_det_single_E(d_skew,16)):.6f} '
          f'R32={float(pure_det_single_E(d_skew,32)):.6f}')

    # key records
    ch16 = solve_chain(d_skew, cfg_q, F(0), 16)
    ch32 = solve_chain(d_skew, cfg_q, F(0), 32)
    sf16 = solve_single_fork(d_skew, cfg_q, F(0), 16)
    sf32 = solve_single_fork(d_skew, cfg_q, F(0), 32)
    sf11 = solve_single_fork(d_skew, cfg_q, F(1), 11)
    best2_16 = build_best2_shape(16, 0, 0)
    best2_32 = build_best2_shape(32, 0, 0)
    print('\n== key schedule cost breakdowns (reference weights, S=1, filtered, spread) ==')
    c_ch16, E_ch16, C_ch16 = print_sched('U2 chain R16', ch16, d_skew, cfg_q)
    c_ch32, E_ch32, C_ch32 = print_sched('U2 chain R32', ch32, d_skew, cfg_q)
    c_sf16, E_sf16, C_sf16 = print_sched('single-fork+U2 R16', sf16, d_skew, cfg_q)
    c_sf32, E_sf32, C_sf32 = print_sched('single-fork+U2 R32', sf32, d_skew, cfg_q)
    c_sf11, E_sf11, C_sf11 = print_sched('single-fork+U2 truncated R11', sf11, d_skew, cfg_q)
    c_b16, E_b16, C_b16 = print_sched('D163 best2 tree R16', best2_16, d_skew, cfg_q)
    c_b32, E_b32, C_b32 = print_sched('D163 best2 tree R32', best2_32, d_skew, cfg_q)

    # actual V cap check
    ch513_0 = solve_chain(d_skew, cfg_q, F(0), 513)
    C513_0, _ = rec_cost_slots(ch513_0, cfg_q)
    ch513_1 = solve_chain(d_skew, cfg_q, F(1), 513)
    C513_1, _ = rec_cost_slots(ch513_1, cfg_q)
    print(f'V max chain R=513 (kSpecMaxRows): raw E={float(ch513_0["E"]):.6f} '
          f'C={float(C513_0):.4f}; lam1 E={float(ch513_1["E"]):.6f} C={float(C513_1):.4f}')

    # truncation sweep
    print('\n== truncation sweep under reference lambda=1 ==')
    best_ch = None
    chain_sweep = []
    single_sweep = []
    for R in range(1, 33):
        rec = solve_chain(d_skew, cfg_q, F(1), R)
        C, _ = rec_cost_slots(rec, cfg_q)
        obj = rec['E'] - C
        chain_sweep.append(('chain_R%d' % R, rec['E'], C))
        if best_ch is None or obj > best_ch[0]:
            best_ch = (obj, R, rec['E'], C)
    best_sf = None
    for R in range(3, 33):
        rec = solve_single_fork(d_skew, cfg_q, F(1), R)
        C, _ = rec_cost_slots(rec, cfg_q)
        obj = rec['E'] - C
        single_sweep.append((f"single_R{R}_C{rec['fork_depth']}", rec['E'], C))
        if best_sf is None or obj > best_sf[0]:
            best_sf = (obj, R, rec['E'], C, rec['fork_depth'], rec['l1'], rec['l2'])
    print(f'best chain trunc: R*={best_ch[1]} E={float(best_ch[2]):.6f} '
          f'C={float(best_ch[3]):.6f} E-C={float(best_ch[0]):.6f}')
    print(f'best single trunc: R*={best_sf[1]} E={float(best_sf[2]):.6f} '
          f'C={float(best_sf[3]):.6f} E-C={float(best_sf[0]):.6f} '
          f'forkC={best_sf[4]} l=({best_sf[5]},{best_sf[6]})')
    for R in (4, 8, 11, 16, 32):
        ch = solve_chain(d_skew, cfg_q, F(1), R)
        sf = solve_single_fork(d_skew, cfg_q, F(1), R)
        cc, _ = rec_cost_slots(ch, cfg_q)
        sc, _ = rec_cost_slots(sf, cfg_q)
        print(f'  R={R:2d} chain E={float(ch["E"]):.6f} C={float(cc):.6f} E/C={float(ch["E"]/cc):.4f} | '
              f'single E={float(sf["E"]):.6f} C={float(sc):.6f} E/C={float(sf["E"]/sc):.4f} '
              f'forkC={sf["fork_depth"]}')

    # fork position sweep
    print('\n== fork position sweep R=32 and R=16 (qrank, lambda=0 and lambda=1) ==')
    for R in (16, 32):
        for lam in (F(0), F(1)):
            best_by_C = []
            for C in range(0, R - 2):
                rec = solve_single_fork(d_skew, cfg_q, lam, R, fixed_C=C)
                if rec and rec['fork_depth'] is not None:
                    Cc, _ = rec_cost_slots(rec, cfg_q)
                    best_by_C.append((C, rec['E'], Cc, rec['E'] - lam * Cc, rec['l1'], rec['l2']))
            best_by_C.sort(key=lambda x: x[3], reverse=True)
            top = best_by_C[:3]
            print(f'R={R} lam={int(lam)} best fork depths: ' +
                  '; '.join(f'C={c} E={float(e):.5f} Cst={float(cc):.5f} obj={float(o):.5f} '
                            f'l=({l1},{l2})' for c, e, cc, o, l1, l2 in top))

    # cost-budget (Pareto) selection from collected schedules
    print('\n== cost-matched DP: max E under cost budget B (reference weights) ==')
    cand_pool = list(chain_sweep) + list(single_sweep)
    cand_pool += [('best2_R16', E_b16, C_b16), ('best2_R32', E_b32, C_b32),
                  ('single_R16_raw', E_sf16, C_sf16), ('single_R32_raw', E_sf32, C_sf32)]
    for B in (F(2), F(5, 2), F(3), F(7, 2), F(4), F(5), F(6)):
        feas = [(E, C, lab) for lab, E, C in cand_pool if C <= B]
        if not feas:
            print(f'  B={float(B):.1f}: none')
            continue
        E, C, lab = max(feas, key=lambda x: (x[0], -x[1]))
        print(f'  B={float(B):.1f}: best {lab} E={float(E):.6f} C={float(C):.6f}')

    # thresholds
    print('\n== executable crossover thresholds (reference weights, lambda=1) ==')
    pair_thresholds('single-fork+U2 R32', c_sf32, E_sf32, 'U2 chain R32', c_ch32, E_ch32, cfg_q)
    pair_thresholds('single-fork+U2 R16', c_sf16, E_sf16, 'U2 chain R16', c_ch16, E_ch16, cfg_q)
    pair_thresholds('single-fork+U2 R16', c_sf16, E_sf16, 'D163 best2 R32', c_b32, E_b32, cfg_q)
    pair_thresholds('single-fork+U2 R32', c_sf32, E_sf32, 'D163 best2 R32', c_b32, E_b32, cfg_q)
    pair_thresholds('single-fork+U2 truncated R11', c_sf11, E_sf11, 'U2 chain R32', c_ch32, E_ch32, cfg_q)

    # threshold sweep verification on a metric where single-fork uses more
    print('\n== threshold sweep verification (solver re-run around crossover) ==')
    # compute pair tie for single16 vs chain16 per metric; choose prop_branch (single uses +1)
    dE = E_sf16 - E_ch16
    checked = 0
    for metric in ('prop_branch', 'prep_trie_bytes', 'age_branch', 'comm_branch',
                   'prep_launches', 'corr_draws'):
        dc = c_sf16.get(metric, F(0)) - c_ch16.get(metric, F(0))
        if dc == 0:
            continue
        rest = sum(((c_sf16.get(j, F(0)) - c_ch16.get(j, F(0))) * cfg_q.w[j]
                    for j in METRICS if j != metric), F(0))
        wk = (dE - rest) / dc
        if wk <= 0:
            continue
        flip = sweep_weight_flip(d_skew, cfg_q, F(1), 16, metric, F(0), wk * 3 + F(1))
        ok = flip is not None and abs(float(flip) - float(wk)) < 0.02 * (abs(float(wk)) + 1)
        print(f'  metric={metric} analytic_pair_tie={float(wk):.6f} '
              f'solver_flip={float(flip) if flip is not None else None:.6f} '
              f'{"PASS" if ok else "CHECK"}')
        assert ok
        checked += 1
        if checked >= 2:
            break
    # also verify at fixed schedules directly
    metric = 'prop_branch'
    dc = c_sf16.get(metric, F(0)) - c_ch16.get(metric, F(0))
    rest = sum(((c_sf16.get(j, F(0)) - c_ch16.get(j, F(0))) * cfg_q.w[j]
                for j in METRICS if j != metric), F(0))
    wk = (dE - rest) / dc
    for eps in (F(-1, 1000000), F(1, 1000000)):
        w = dict(REF_WEIGHTS); w[metric] = wk + eps
        c = Config(mode='qrank', weights=w)
        sfC, _ = rec_cost_slots(sf16, c); chC, _ = rec_cost_slots(ch16, c)
        diff = (sf16['E'] - sfC) - (ch16['E'] - chC)
        print(f'  fixed-pair check w[{metric}]={float(wk+eps):.8f} obj_single-chain={float(diff):+.8g}')
        assert (diff > 0) == (eps < 0)

    # multi-slot actual V shapes
    print('\n== multi-slot V shapes / dispatch cliff (S=1,2,4,8; spread) ==')
    for S in (1, 2, 4, 8):
        for R in (16, 32, 63):
            m = S * R
            if m > 576:
                feas = 'row-cap FAIL(>576)'
            else:
                feas = 'rows<=576'
            if R > 513:
                feas += ' per-slot FAIL'
            if S > 1 and R > 17:
                feas += ' default-suffix-cap17(active>3)'
            if R > 16:
                feas += ' branch-unattainable'
            rt = routing(m, 'spread')
            print(f'  S={S} R={R:2d} m={m:3d} {feas} | spread grouped={int(rt.grouped)} '
                  f'trav={rt.traversals} lds={rt.lds} pad={rt.padding}')
    # cost effect of slots for selected chain/single schedules
    for S in (1, 2):
        for R in (16, 32, 63):
            if S * R > 576:
                continue
            cfgS = Config(mode='qrank', slots=S)
            ch = solve_chain(d_skew, cfgS, F(1), R)
            sf = solve_single_fork(d_skew, cfgS, F(1), R) if R <= 16 or S == 1 else None
            chC, _ = rec_cost_slots(ch, cfgS)
            line = f'  S={S} R={R} chain E_step={float(ch["E"]*S):.4f} C_step={float(chC):.4f}'
            if sf:
                sfC, _ = rec_cost_slots(sf, cfgS)
                line += f' | single E_step={float(sf["E"]*S):.4f} C_step={float(sfC):.4f}'
            print(line)

    # adversarial distributions
    print('\n== adversarial prefix-dependent distributions ==')
    advs = [
        ('miss_prone_root', dist_miss_prone_root()),
        ('adv_plateau_Qtop2', dist_adv_plateau_mismatch()),
        ('late_pivot_D2', dist_late_pivot(2)),
        ('late_pivot_D8', dist_late_pivot(8)),
        ('late_pivot_D16', dist_late_pivot(16)),
    ]
    for name, dist in advs:
        print(f'-- {name} --')
        for R in (8, 16, 32):
            for mode, cfg in (('qrank', cfg_q), ('oracle', cfg_o)):
                ch = solve_chain(dist, cfg, F(1), R)
                sf = solve_single_fork(dist, cfg, F(1), R)
                chC, _ = rec_cost_slots(ch, cfg)
                sfC, _ = rec_cost_slots(sf, cfg)
                print(f'  R={R:2d} {mode:6s} chain E={float(ch["E"]):.5f} C={float(chC):.4f} '
                      f'obj={float(ch["E"]-chC):.4f} | single E={float(sf["E"]):.5f} '
                      f'C={float(sfC):.4f} obj={float(sf["E"]-sfC):.4f} '
                      f'forkC={sf["fork_depth"]} l=({sf["l1"]},{sf["l2"]})')
    # late pivot fork position table
    print('-- late pivot fork position tracking (qrank, R=32, lam=1) --')
    for D in (1, 2, 4, 8, 16, 31):
        dist = dist_late_pivot(D)
        rec = solve_single_fork(dist, cfg_q, F(1), 32)
        Cst, _ = rec_cost_slots(rec, cfg_q)
        print(f'  D={D:2d} best forkC={rec["fork_depth"]} l=({rec["l1"]},{rec["l2"]}) '
              f'E={float(rec["E"]):.5f} C={float(Cst):.4f} obj={float(rec["E"]-Cst):.4f}')
    # minimax over late pivot depths for single-fork R=32 (qrank)
    print('-- minimax single-fork R=32 over late_pivot D={1,2,4,8,16,31} (qrank) --')
    Ds = [1, 2, 4, 8, 16, 31]
    distsD = {D: dist_late_pivot(D) for D in Ds}
    cand_shapes = {}
    for D in Ds:
        rec = solve_single_fork(distsD[D], cfg_q, F(1), 32)
        cand_shapes[D] = rec['shape']
    minimax = None
    for sourceD, sh in cand_shapes.items():
        vals = []
        objs = []
        for D in Ds:
            E, _, _, _, counts = shape_full_counts(sh, distsD[D], cfg_q)
            C = counts_cost(counts, cfg_q)
            vals.append(E)
            objs.append(E - C)
        worst = min(objs)
        if minimax is None or worst > minimax[0]:
            minimax = (worst, sourceD, vals, objs)
    print(f'  minimax schedule (from D={minimax[1]}): worst_obj={float(minimax[0]):.5f} '
          f'per_D_E=' + ','.join(f'{float(v):.3f}' for v in minimax[2]) +
          ' per_D_obj=' + ','.join(f'{float(v):.3f}' for v in minimax[3]))
    # hypothetical <=16-row tree DP results
    print('\n== hypothetical <=16-row tree DP (attention gate m<=16, V has no tree plan wiring) ==')
    adv_plat = dist_adv_plateau_mismatch()
    for lam in (F(0), F(1)):
        cand = solve_lambda(adv_plat, cfg_q, 9, 'tree', lam, exact_rows=True)
        E, dr, rs, feat, counts = shape_full_counts(cand.shape, adv_plat, cfg_q)
        C = counts_cost(counts, cfg_q)
        print(f'  adv_plateau_Qtop2 tree R9 lam={int(lam)} E={float(E):.5f} C={float(C):.4f} '
              f'obj={float(E-lam*C):.4f} feat={feat} shape={describe_shape(cand.shape)[:110]}')
    for R in (9, 12):
        for lam in (F(0), F(1)):
            cand = solve_lambda(d_skew, cfg_q, R, 'tree', lam, exact_rows=True)
            E, dr, rs, feat, counts = shape_full_counts(cand.shape, d_skew, cfg_q)
            C = counts_cost(counts, cfg_q)
            print(f'  skew tree R{R} lam={int(lam)} E={float(E):.5f} C={float(C):.4f} '
                  f'obj={float(E-lam*C):.4f} feat={feat}')
    cand = solve_lambda(d_skew, cfg_q, 16, 'tree', F(1), exact_rows=True)
    E, dr, rs, feat, counts = shape_full_counts(cand.shape, d_skew, cfg_q)
    C = counts_cost(counts, cfg_q)
    print(f'  skew tree R16 lam=1 E={float(E):.5f} C={float(C):.4f} obj={float(E-C):.4f} feat={feat}')

    print('-- miss_prone_root truncation sweep (qrank, lam=1) --')
    dmp = dist_miss_prone_root()
    for R in (1, 2, 4, 8, 12, 16):
        ch = solve_chain(dmp, cfg_q, F(1), R)
        sf = solve_single_fork(dmp, cfg_q, F(1), R)
        chC, _ = rec_cost_slots(ch, cfg_q)
        sfC, _ = rec_cost_slots(sf, cfg_q)
        print(f'  R={R:2d} chain E={float(ch["E"]):.5f} C={float(chC):.4f} obj={float(ch["E"]-chC):.4f} '
              f'| single E={float(sf["E"]):.5f} C={float(sfC):.4f} obj={float(sf["E"]-sfC):.4f} '
              f'forkC={sf["fork_depth"]}')

    # EOS cases
    print('\n== EOS cases (skew and miss-prone root) ==')
    for base_name, base in (('skew', d_skew), ('miss_prone_root', dist_miss_prone_root())):
        for e in (F(1, 10), F(3, 10)):
            de = with_eos(base, e)
            for R in (16, 32):
                ch = solve_chain(de, cfg_q, F(1), R)
                sf = solve_single_fork(de, cfg_q, F(1), R)
                chC, _ = rec_cost_slots(ch, cfg_q)
                sfC, _ = rec_cost_slots(sf, cfg_q)
                print(f'  {base_name} eos={float(e):.2f} R={R:2d} chain E={float(ch["E"]):.5f} '
                      f'C={float(chC):.4f} | single E={float(sf["E"]):.5f} C={float(sfC):.4f} '
                      f'forkC={sf["fork_depth"]}')
    # EOS-aware vs no-EOS schedule regret (cost-matched objective under EOS)
    de = with_eos(d_skew, F(1, 10))
    sh_noeos = solve_single_fork(d_skew, cfg_q, F(1), 16)['shape']
    sh_eos = solve_single_fork(de, cfg_q, F(1), 16)['shape']
    E_no, _, _, _, c_no = shape_full_counts(sh_noeos, de, cfg_q)
    E_eo, _, _, _, c_eo = shape_full_counts(sh_eos, de, cfg_q)
    C_no = counts_cost(c_no, cfg_q)
    C_eo = counts_cost(c_eo, cfg_q)
    print(f'  skew eos=0.1 R16: no-EOS schedule under EOS E={float(E_no):.5f} C={float(C_no):.5f} '
          f'obj={float(E_no-C_no):.5f} | EOS-aware E={float(E_eo):.5f} C={float(C_eo):.5f} '
          f'obj={float(E_eo-C_eo):.5f} obj_gain={float((E_eo-C_eo)-(E_no-C_no)):.5f}')
    assert (E_eo - C_eo) >= (E_no - C_no) - F(1, 10**9)
    # censored lengths
    print('\n== censored output lengths L (skew, qrank, lam=1) ==')
    for L in (1, 2, 4, 8, 16, 32):
        cfgL = Config(mode='qrank', max_depth=L)
        Rmax = min(32, L)
        ch = solve_chain(d_skew, cfgL, F(1), Rmax)
        sf = solve_single_fork(d_skew, cfgL, F(1), Rmax)
        chC, _ = rec_cost_slots(ch, cfgL)
        sfC, _ = rec_cost_slots(sf, cfgL)
        print(f'  L={L:2d} rows<=L: chain E={float(ch["E"]):.5f} C={float(chC):.4f} '
              f'| single E={float(sf["E"]):.5f} C={float(sfC):.4f} forkC={sf["fork_depth"]}')
    # uncensored R32 schedule under L=8 cost waste
    cfgL8 = Config(mode='qrank', max_depth=8)
    ch32L8 = solve_chain(d_skew, cfgL8, F(1), 8)
    ch32_full = solve_chain(d_skew, cfg_q, F(1), 32)
    C8, _ = rec_cost_slots(ch32L8, cfgL8)
    C32, _ = rec_cost_slots(ch32_full, cfg_q)
    print(f'  L=8: optimal R8 chain C={float(C8):.4f} E={float(ch32L8["E"]):.5f}; '
          f'uncensored R32 chain C={float(C32):.4f} (wasted rows cost delta={float(C32-C8):.4f})')

    # ordinary greedy cases
    print('\n== ordinary greedy target cases (zero RNG draws, deterministic) ==')
    dg = greedy_dist([1] * 40)
    cfg_g = Config(mode='qrank', greedy=True)
    cfg_go = Config(mode='oracle', greedy=True)
    for R in (8, 16):
        for mode, cfg in (('qrank', cfg_g), ('oracle', cfg_go)):
            ch = solve_chain(dg, cfg, F(1), R)
            sf = solve_single_fork(dg, cfg, F(1), R)
            chC, chcounts = rec_cost_slots(ch, cfg)
            sfC, sfcounts = rec_cost_slots(sf, cfg)
            print(f'  greedy token1-path R={R} {mode}: chain E={float(ch["E"]):.4f} '
                  f'C={float(chC):.4f} draws={float(chcounts["corr_draws"]):.2f} '
                  f'| single E={float(sf["E"]):.4f} C={float(sfC):.4f} forkC={sf["fork_depth"]}')
    assert rec_cost_slots(solve_chain(dg, cfg_go, F(1), 16), cfg_go)[1]['corr_draws'] == 0
    assert rec_cost_slots(solve_chain(d_skew, cfg_q, F(1), 16), cfg_q)[1]['corr_draws'] > 0
    dgp = greedy_dist([0] * 4 + [1] * 40)
    for mode, cfg in (('qrank', Config(mode='qrank', greedy=True)),
                      ('oracle', Config(mode='oracle', greedy=True))):
        ch = solve_chain(dgp, cfg, F(1), 16)
        sf = solve_single_fork(dgp, cfg, F(1), 16)
        print(f'  greedy pivot D=4 R16 {mode}: chain E={float(ch["E"]):.4f} '
              f'single E={float(sf["E"]):.4f} forkC={sf["fork_depth"]}')
    # compare same greedy path under sampled treatment (non-greedy) to show distinctness
    d_same = dist_skew()
    ch_s = solve_chain(d_same, cfg_q, F(0), 16)
    sf_s = solve_single_fork(d_same, cfg_q, F(0), 16)
    print(f'  sampled skew R16 raw: chain E={float(ch_s["E"]):.5f} single E={float(sf_s["E"]):.5f} '
          f'(not a greedy path claim)')

    # greedy selector loser
    print('\n== greedy selector loser (retained case) ==')
    loser = None
    for name, dist in (('skew', d_skew), ('miss_prone_root', dist_miss_prone_root()),
                       ('late_pivot_D2', dist_late_pivot(2)),
                       ('adv_plateau_Qtop2', dist_adv_plateau_mismatch())):
        for mode in ('qrank', 'oracle'):
            cfg = Config(mode=mode, token_limit=2)
            for fork_mode in ('chain', 'single'):
                for R in (8, 10, 12, 16):
                    for lam in (F(1),):
                        g = greedy_build(dist, cfg, lam, R, fork_mode)
                        if fork_mode == 'chain':
                            rec = solve_chain(dist, cfg, lam, R)
                        else:
                            rec = solve_single_fork(dist, cfg, lam, R)
                        C, _ = rec_cost_slots(rec, cfg)
                        dpobj = rec['E'] - lam * C
                        gap = dpobj - g['obj']
                        if gap > 0:
                            dom_both = (rec['E'] >= g['E'] and C <= g['C'])
                            score = (1 if dom_both else 0, gap)
                            if loser is None or score > loser[0]:
                                loser = (score, name, mode, fork_mode, R, lam, g, rec, C, dpobj)
    assert loser is not None
    _, name, mode, fork_mode, R, lam, g, rec, Cdp, dpobj = loser
    print(f'  retained case: dist={name} mode={mode} family={fork_mode} R={R} lam={float(lam)}')
    print(f'  greedy: E={float(g["E"]):.6f} C={float(g["C"]):.6f} obj={float(g["obj"]):.6f} '
          f'rows={g["rows"]} forks={g["forks"]} shape={describe_shape(g["shape"])[:140]}')
    print(f'  DP    : E={float(rec["E"]):.6f} C={float(Cdp):.6f} obj={float(dpobj):.6f} '
          f'forks={shape_forks(rec["shape"])} shape={describe_shape(rec["shape"])[:140]}')
    print(f'  DP dominates greedy: dE={float(rec["E"]-g["E"]):+.6f} dC={float(Cdp-g["C"]):+.6f} '
          f'dobj={float(dpobj-g["obj"]):+.6f}')
    assert rec['E'] >= g['E'] - F(1, 10**9) and Cdp <= g['C'] + F(1, 10**9)

    # exhaustive validation
    print('\n== exhaustive small enumeration validation ==')
    cases = []
    for lam in (F(0), F(1, 10), F(1)):
        cases += [
            ('skew', d_skew, 'qrank', 5, lam, 'chain'),
            ('skew', d_skew, 'qrank', 5, lam, 'single'),
            ('skew', d_skew, 'qrank', 4, lam, 'tree'),
        ]
    for lam in (F(0), F(1)):
        cases += [
            ('skew', d_skew, 'oracle', 6, lam, 'single'),
            ('skew', d_skew, 'oracle', 5, lam, 'tree'),
            ('miss', dist_miss_prone_root(), 'oracle', 5, lam, 'single'),
            ('pivot2', dist_late_pivot(2), 'oracle', 5, lam, 'tree'),
        ]
    exhaustive_validate(cases)

    print('\nALL CHECKS PASSED (L1 math + L2 deterministic cost-model DP; no timing claim)')


if __name__ == '__main__':
    main()
