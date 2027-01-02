#!/usr/bin/env python3
"""LD-DEC34: executable lossless transfer model for 3x gfx1151 HaloMesh.

Baseline is the G6N step_ms(M) roofline with corr=0.45 plus the measured
DSpine draft/save overheads: 40 tok/s solo at M=9 and ~8.8 tok/s/stream at
S=8 fixed M=40. DFlash/DSpine tree verification uses the Sequoia DP recurrence
over top-16 candidate acceptance ranks. Suffix/grammar hit is a mixture over
a deterministic hit chain and the learned fallback. Track 3/4 use the A35/A41
Flash byte model (fragmented target + 3-pass MTP/P) with optional shortlist.

Run: taskset -c 10 python3 -B transfer_cost_model.py
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace, asdict

BW = 243.60          # GB/s measured per rank (THEORY.md:14)
TF = 50.54           # TFLOPS BF16 WMMA probe per rank
LINK = 6.25          # GB/s RDMA proxy (G6N; 51.22 Gb/s duplex / 2 / 3 ranks)
DS_FIXED = 5.170     # GB/step fixed dense/shared/head+index delta G6N
DS_EXPERT = 0.2507   # GB per distinct routed expert / layer block, G6N
EXPERT = 3 * 5120 * 768 * 17 // 32  # 6,266,880 B native U2 expert (A43)


def step_ms(rows: int, ctx: int = 4096, corr: float = 0.45) -> float:
    """G6N step_ms(r): target-only observed-M roofline, milliseconds."""
    u = 1.0 + (rows - 1) * (1.0 - corr)
    eu = 384.0 * (1.0 - (1.0 - 6.0 / 384.0) ** u)
    kv_gb = rows * (min(ctx, 128) * 528 * 40 + min(ctx, 512) * 890) / 1e9
    dram = (DS_FIXED + DS_EXPERT * eu + kv_gb) / BW * 1e3
    comp = rows * 12.031 / TF
    rdma = 0.88 + (rows * 40 * 2 * 5120 * 2 * (2.0 / 3.0) / 1e9) / LINK * 1e3
    return max(dram, comp) + rdma


def child_probs(p1: float, weights=(0.42, 0.21, 0.12, 0.08)):
    """Top-16 acceptance mass split across rank 1..4, tail omitted."""
    return [p1] + [(1.0 - p1) * w for w in weights]


def tree_dp(max_nodes: int, probs, max_children: int = 4):
    """Sequoia T(n,b) DP. G[n] = E[accepted drafts in a tree of n nodes].

    Each child of rank j contributes probs[j] * (1 + G[size_j]) because a
    reached child is accepted with probs[j], then its subtree pays off.
    """
    G = [0.0] * (max_nodes + 1)
    choice = [None] * (max_nodes + 1)
    for n in range(1, max_nodes + 1):
        best = (0.0, None)
        for k in range(1, min(max_children, len(probs), n) + 1):
            dp = [[-1e9] * (n + 1) for _ in range(k + 1)]
            par = [[None] * (n + 1) for _ in range(k + 1)]
            dp[0][0] = 0.0
            for j in range(1, k + 1):
                a = probs[j - 1]
                for m in range(j, n + 1):
                    for x in range(1, m - j + 2):
                        v = dp[j - 1][m - x] + a * (1.0 + G[x])
                        if v > dp[j][m] + 1e-15:
                            dp[j][m] = v
                            par[j][m] = (m - x, x)
            if dp[k][n] > best[0] + 1e-15:
                assigns, m = [], n
                for j in range(k, 0, -1):
                    m, x = par[j][m]
                    assigns.append(x)
                best = (dp[k][n], tuple(reversed(assigns)))
        G[n], choice[n] = best
    return G, choice


def tree_tau(rows: int, p1: float) -> float:
    """Expected commits per target pass: 1 bonus + tree accepted drafts."""
    n = max(0, rows - 1)
    if n == 0:
        return 1.0
    G, _ = tree_dp(n, child_probs(p1))
    return 1.0 + G[n]


def chain_tau(rows: int, p1: float, cap: int | None = None) -> float:
    k = min(rows - 1, rows - 1 if cap is None else cap)
    return 1.0 + sum(p1 ** j for j in range(1, k + 1))


@dataclass(frozen=True)
class Knobs:
    tree: bool = False
    ttt: bool = False          # EAGLE-3 multi-tap + DFlash2 conv/selector
    sam: bool = False          # SAM O(1) + grammar/AST jump-forward
    adaptive: bool = False     # vLLM survival-ranked all-stream budget
    shortlist: bool = False    # hierarchical/head shortlist
    p1_add: float = 0.0
    h_delta: float = 0.0
    l_delta: int = 0
    trim: float = 0.88
    hide: float = 0.65         # DStream/TBO hides this fraction draft+save
    draft_mult: float = 1.0
    short_factor: float = 0.80


def draft_ms(k_avg: float, n_neural: float, track: str, knobs: Knobs) -> float:
    """Calibrated to A43: D solo K8 5.7 ms, S8 K4 ~11.8 ms."""
    ms = (3.5 if track == 'D' else 4.4) + 0.16 * k_avg + n_neural * (0.83 + 0.03 * k_avg)
    if track == 'F':
        ms += 0.12 * n_neural
    if knobs.ttt:
        ms *= 1.15
    if knobs.shortlist:
        ms *= knobs.short_factor
    return ms * knobs.draft_mult


def save_ms(rows_total: int, track: str) -> float:
    if track != 'D':
        return 0.0
    return 0.35 + 0.075 * rows_total


@dataclass
class Workload:
    name: str
    S: int
    h_base: float
    l_base: int
    h_sam: float
    l_sam: int
    cap3: bool


WORKLOADS = {
    'solo_unfam': Workload('solo_unfam', 1, 0.00, 0, 0.25, 10, False),
    'solo_edit': Workload('solo_edit', 1, 0.80, 5, 0.88, 11, False),
    's8_unfam': Workload('s8_unfam', 8, 0.00, 0, 0.28, 14, True),
    's8_agent': Workload('s8_agent', 8, 0.55, 8, 0.58, 20, True),
}


def evaluate(wl_name: str, k: Knobs, track: str = 'D', fixed_rows: int | None = None):
    """Optimize rows/stream for one arm; fixed_rows pins baseline M."""
    W = WORKLOADS[wl_name]
    S = W.S
    if k.sam:
        h = min(0.98, max(0.0, W.h_sam + k.h_delta))
        L = max(1, W.l_sam + k.l_delta)
    else:
        h, L = W.h_base, W.l_base
    p1 = min(0.93, 0.60 + (0.22 if k.ttt else 0.0) + k.p1_add)
    if fixed_rows is not None:
        rows_iter = [fixed_rows]
    else:
        hi = 18 if S == 1 else 38
        rows_iter = range(1, hi + 1)
    best = None
    for r in rows_iter:
        tau_miss = tree_tau(r, p1) if k.tree else chain_tau(r, p1, 2 if (W.cap3 and not k.adaptive) else None)
        if h > 0:
            tau_hit = min(r, 2.5 + 0.97 * L) if L else 1.06
            tau_miss_raw = tau_miss if L else 1.06
            tau_raw = h * tau_hit + (1.0 - h) * tau_miss_raw if L else 1.0
            n_neural = (1.0 - h) * S + 0.5 * h * S if L else min(S, 3.0)
        else:
            tau_raw = tau_miss
            n_neural = float(S)
        rows_tot = S * r
        if W.cap3 and not k.adaptive and not k.sam:
            # fixed all-8 batch: 5 rows each, 3 learned + 5 backoff; slowest=1/step
            tau_eff = (3.0 * tau_raw + 5.0 * 1.06) / 8.0
            n_neural = 3.0
        else:
            tau_eff = tau_raw
        if k.adaptive:
            rows_tot = max(S, round(rows_tot * k.trim))
        tgt = step_ms(rows_tot)
        d = draft_ms(max(0, r - 1), n_neural, track, k)
        sv = save_ms(rows_tot, track)
        step = tgt + (1.0 - k.hide) * (d + sv) if k.adaptive else tgt + d + sv
        # S8 report: per-stream floor. Non-adaptive cap3 slowest is 1.06/step;
        # adaptive/suffix covers all streams, so use effective tau.
        tau_report = tau_raw if (W.cap3 and (k.adaptive or k.sam)) else tau_eff
        rate = 1000.0 * tau_report / step
        rec = dict(rate=rate, tau=tau_report, tau_miss=tau_miss, rows=round(rows_tot / S, 2),
                   rows_tot=rows_tot, step=step, target=tgt, draft=d, save=sv,
                   p1=p1, h=h, L=L)
        if best is None or rec['rate'] > best['rate']:
            best = rec
    return best


ARMS = {
    'baseline': (Knobs(), None),
    '#1 TreeCache': (Knobs(tree=True, p1_add=-0.02), None),
    '#2 TTT+conv': (Knobs(ttt=True), None),
    '#3 SAM/CFG': (Knobs(sam=True), None),
    '#4 Budget+TBO': (Knobs(adaptive=True), None),
    '#5 Head/MTP': (Knobs(shortlist=True), None),
    'STACK': (Knobs(tree=True, ttt=True, sam=True, adaptive=True, shortlist=True), None),
}

# Measured anchors (A43 / PERF_LEDGER V18.5; S8 prose 68.6 agg, slowest 8.8).
BASELINE_ANCHOR = {'solo_unfam': 40.0, 'solo_edit': 91.7, 's8_unfam': 8.8, 's8_agent': 6.2}


def fmt_rows(rows):
    return f"{rows:5.1f} / {rows:5.1f}"


def print_table(header, rows):
    print('| ' + ' | '.join(header) + ' |')
    print('|' + '|'.join(['---'] * len(header)) + '|')
    for r in rows:
        print('| ' + ' | '.join(str(x) for x in r) + ' |')
    print()


def track34():
    """A35/A41 byte model on 3x gfx1151 for Flash 422B/24B MXFP4 + MTP3."""
    V = 262144
    EMB = 5632 * 2
    MT_BLOCK = 532_195_840          # non-expert MTP/P bytes (A12)
    EXP_G = 11_698_176              # 512-expert W1/W2 native MXFP4+scale bytes
    HEAD = V * EMB                  # 2,952,790,016 B
    FIXED_G = 30_866_895_844        # Flash target fixed incl head (A41)
    POOL_G, POOL_P = 512, 512

    def u_union(draws, pool):
        return pool * (1.0 - (1.0 - 10.0 / pool) ** draws)

    def target_ms(S, M):
        draws = S * M
        u = u_union(draws, POOL_G)
        w_gb = (FIXED_G + draws * 11264 + 36 * EXP_G * u) / 1e9
        weights_ms = w_gb * 1e9 / 636e6
        scan = 12 * S * (409600 * 132 + M * (409600 * 24 + 2048 * 8 + 652)) / 636e6
        compute = (draws / 4.0) * (12 * (0.10 + 0.014848) + 40 * 0.035286)
        return weights_ms + scan + compute + 3.0

    def draft_pass_ms(S, tp, head_bytes=HEAD, n_layers_equiv=1.0):
        u = u_union(S, 512)
        gb = (MT_BLOCK + EXP_G * u + head_bytes) / 1e9
        return gb * 1e3 / (tp * 243.6) * n_layers_equiv  # per pass, ms

    def rate(S, M, k, head_bytes, alpha=0.80, suffix_p=0.985, suffix_len=0, hide=0.0, tp_draft=3):
        # k neural MTP depth 0..3, then suffix chain to M-1
        y = 1.0
        survive = 1.0
        for j in range(1, M):
            if j <= k:
                survive *= alpha
            elif j <= k + suffix_len:
                survive *= suffix_p
            else:
                survive = 0.0
            y += survive
        tm = target_ms(S, M)
        dm = draft_pass_ms(S, tp_draft, head_bytes) * max(0, k)
        step = tm + (1.0 - hide) * dm
        return 1000.0 * y / step, y, tm, dm

    rows = []
    # T3 rows (S=1, TP3)
    for name, M, k, hb, alpha, slen in [
        ('T3 G-only M1', 1, 0, 0, .8, 0),
        ('T3 native MTP3 M4', 4, 3, HEAD, .80, 0),
        ('T3 MTP3 + 2K shortlist', 4, 3, HEAD * 2048 // V, .80, 0),
        ('T3 MTP2+suffix M12', 12, 2, HEAD * 2048 // V, .80, 9),
        ('T3 tree/hybrid M24', 24, 2, HEAD * 2048 // V, .86, 18),
        ('T3 tree/hybrid M36', 36, 2, HEAD * 2048 // V, .86, 30),
        ('T3 tree/hybrid M48', 48, 2, HEAD * 2048 // V, .86, 42),
    ]:
        r, y, tm, dm = rate(1, M, k, hb, alpha, .985, slen)
        rows.append((name, M, k, round(y, 2), round(tm, 1), round(dm, 1), round(r, 1)))
    print('### Track 3 (stock Flash TP3, single stream, full head vs 2K cluster shortlist)\n')
    print_table(['Arm', 'M', 'k', 'E[Y]', 'target_ms', 'draft_ms', 'tok/s'], rows)

    rows = []
    # T4 rows (S=1 and S=8; P on TP2 peers, shortlist head)
    hb_short = HEAD * 2048 // V
    for name, S, M, k, hb, alpha, slen, hide in [
        ('T4 G-only M1 S1', 1, 1, 0, 0, .8, 0, 0),
        ('T4 D3 full-head M4 S1', 1, 4, 3, HEAD, .80, 0, 0),
        ('T4 D3 shortlist M4 S1', 1, 4, 3, hb_short, .80, 0, 0),
        ('T4 D3 shortlist+suffix M12 S1', 1, 12, 3, hb_short, .80, 8, 0),
        ('T4 D3 shortlist M12 S8', 8, 12, 3, hb_short, .80, 8, 0),
        ('T4 D3 shortlist+TBO M12 S8', 8, 12, 3, hb_short, .80, 8, 0.65),
        ('T4 D3 shortlist+TBO M36 S8', 8, 36, 3, hb_short, .80, 30, 0.65),
    ]:
        r, y, tm, dm = rate(S, M, k, hb, alpha, .985, slen, hide, tp_draft=2)
        rows.append((name, S, M, round(y, 2), round(tm, 1), round(dm, 1), round(r, 1)))
    print('### Track 4 (OBLITERATUS G + native parent P on TP2 peers, MTP3)\n')
    print_table(['Arm', 'S', 'M', 'E[Y]', 'target_ms', 'draft_ms', 'tok/s/stream'], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    print('## 1. step_ms(M) floor (G6N, ctx=4096, corr=.45)\n')
    print_table(['M', '1', '2', '4', '9', '16', '24', '32', '40', '64', '96', '128', '192', '256'],
                [['step_ms'] + [f'{step_ms(m):.1f}' for m in [1, 2, 4, 9, 16, 24, 32, 40, 64, 96, 128, 192, 256]]])

    print('## 2. Baseline calibration (pinned to measured V18.5 / A43)\n')
    b_solo = evaluate('solo_unfam', Knobs(draft_mult=1.0), fixed_rows=9)
    b_s8 = evaluate('s8_unfam', Knobs(), fixed_rows=5)
    b_edit = evaluate('solo_edit', Knobs(), fixed_rows=12)
    print_table(['Arm', 'rows', 'tau', 'step_ms', 'model tok/s', 'anchor tok/s'],
                [['solo unfam M9', 9, f"{b_solo['tau']:.2f}", f"{b_solo['step']:.1f}", f"{b_solo['rate']:.1f}", 40.0],
                 ['solo edit/suffix M12', 12, f"{b_edit['tau']:.2f}", f"{b_edit['step']:.1f}", f"{b_edit['rate']:.1f}", 91.7],
                 ['S8 unfam M5/stream', 40, f"{b_s8['tau']:.2f}", f"{b_s8['step']:.1f}", f"{b_s8['rate']:.1f}", 8.8]])

    print('## 3. Sequoia DP tree vs chain (top-4 rank mass, 4 children)\n')
    rows = []
    for p1 in [0.60, 0.72, 0.82, 0.88]:
        for n in [8, 15, 23, 31]:
            G, ch = tree_dp(n, child_probs(p1))
            rows.append((f'{p1:.2f}', n, f'{1 + sum(p1**j for j in range(1, n+1)):.2f}',
                         f'{1 + G[n]:.2f}', ch[n]))
    print_table(['p1', 'draft rows', 'chain tau', 'tree tau', 'root split'], rows)

    print('## 4. Top 5 out of the box vs stacked (optimized rows/stream)\n')
    header = ['Workload'] + list(ARMS.keys())
    rows = []
    for wl in WORKLOADS:
        vals = [wl]
        for name, (kn, _) in ARMS.items():
            if name == 'baseline':
                fr = {'solo_unfam': 9, 'solo_edit': 12, 's8_unfam': 5, 's8_agent': 5}[wl]
                rec = evaluate(wl, Knobs(), fixed_rows=fr)
                vals.append(f"{BASELINE_ANCHOR[wl]:.1f} ({rec['rate']:.1f})")
            else:
                rec = evaluate(wl, kn)
                vals.append(f"{rec['rate']:.1f}")
        rows.append(vals)
    print_table(header, rows)
    print('* baseline cell = measured anchor (model); other cells = optimized model.*')
    print()

    print('## 5. Stack with rows/step and low/base/high ranges\n')
    stack_lo = Knobs(tree=True, ttt=True, sam=True, adaptive=True, shortlist=True,
                     p1_add=-0.08, h_delta=-0.12, l_delta=-2, hide=0.45, trim=0.92)
    stack_hi = Knobs(tree=True, ttt=True, sam=True, adaptive=True, shortlist=True,
                     p1_add=0.06, h_delta=0.12, l_delta=2, hide=0.80, trim=0.84)
    rows = []
    for wl in WORKLOADS:
        rec = evaluate(wl, ARMS['STACK'][0])
        lo = evaluate(wl, stack_lo)
        hi = evaluate(wl, stack_hi)
        rows.append((wl, f"{rec['rate']:.1f} [{lo['rate']:.1f}, {hi['rate']:.1f}]",
                     f"{rec['rows']:.1f}/{rec['rows_tot']}", f"{rec['tau']:.2f}",
                     f"{rec['step']:.1f}", f"{rec['target']:.1f}", f"{rec['draft']:.1f}",
                     f"{rec['p1']:.2f}", f"{rec['h']:.2f}"))
    print_table(['Workload', 'tok/s [low, high]', 'rows/stream,total', 'tau', 'step_ms', 'target', 'draft', 'p1', 'suffix h'], rows)

    # S8 unfamiliar frontier: h needed for 40 tok/s at STACK with fixed per-stream rows
    print('## 6. S8 unfamiliar 40 tok/s frontier (stack p1=.82, L=14, trim=.88)\n')
    rows = []
    for r in [8, 16, 24, 32, 40]:
        rows_tot = round(8 * r * 0.88)
        step = step_ms(rows_tot) + 0.35 * (draft_ms(r - 1, 8 * 0.7, 'D', ARMS['STACK'][0]) + save_ms(rows_tot, 'D'))
        tau_req = 40.0 * step / 1000.0
        tau_miss = tree_tau(r, 0.82)
        tau_hit = min(r, 2.5 + 0.97 * 14)
        h_req = max(0.0, min(1.0, (tau_req - tau_miss) / max(1e-9, tau_hit - tau_miss)))
        rows.append((r, rows_tot, round(step, 1), round(tau_req, 1), round(tau_miss, 1), round(tau_hit, 1),
                     f'{h_req:.2f}' if tau_req <= tau_hit else 'impossible'))
    print_table(['rows/str', 'total rows', 'step_ms', 'tau needed', 'tree no-hit tau', 'hit tau', 'hit h needed'], rows)

    print('## 7. Track 3 / Track 4 head + MTP model\n')
    track34()

    # self-checks
    assert abs(b_solo['rate'] - BASELINE_ANCHOR['solo_unfam']) < 4.0, b_solo
    assert abs(b_s8['rate'] - BASELINE_ANCHOR['s8_unfam']) < 1.5, b_s8
    for p in (0.60, 0.82):
        G, _ = tree_dp(24, child_probs(p))
        assert all(G[i] <= G[i + 1] + 1e-9 for i in range(1, 24)), ('dp non-monotone', p)
        assert tree_tau(1, p) == 1.0
        assert tree_tau(9, p) >= chain_tau(9, p) - 1e-9
    assert step_ms(40) > step_ms(9) > step_ms(1)
    print('SELF-CHECK PASS: anchors, tree monotonicity, tree >= chain, step floor')


if __name__ == '__main__':
    main()
