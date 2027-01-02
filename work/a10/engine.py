"""A10 engine: one speculative step loop with exact work accounting.

Every arm runs the same loop; only the (source, K) choice differs. Nothing here
ever changes an output: a draft token is emitted only if it equals the target
token at that position, and every emitted token is a target token.

Accounting per step (all of it counted, offered or not):
  K          draft tokens offered
  rows       verify rows computed in the one batch
  emitted    content tokens produced
  discarded  rows computed and thrown away
  first_mismatch  depth of the first rejected draft token, None if all accepted
Censoring: a depth is labelled only if that depth was actually verified.
"""
from __future__ import annotations

from race import (EOS, KMAX, EV_BINS, NSRC, SID_COPY, SID_NGRAM, SID_PRIOR,
                  SID_NULL, Prefix, CopySource, NgramSource, PriorSource,
                  NullSource, Survival, Race, evidence_bin)

PRIORITY = (SID_COPY, SID_NGRAM, SID_PRIOR, SID_NULL)
SHUFFLE = (1, 2, 3, 0)     # fixed derangement of the evidence bins


def build_sources(prior_table):
    return {SID_COPY: CopySource(), SID_NGRAM: NgramSource(4),
            SID_PRIOR: PriorSource(prior_table), SID_NULL: NullSource()}


def _agree(chains):
    ag = {}
    for ch in chains.values():
        for d, (tok, _s) in enumerate(ch, start=1):
            row = ag.setdefault(d, {})
            row[tok] = row.get(tok, 0) + 1
    return ag


def _blank():
    return dict(steps=0, emitted=0, drafted=0, rows=0, discarded=0,
                steps_drafting=0,
                accepted_drafts=0, eos_steps=0, horizon_steps=0,
                horizon_capped=0, source_underdelivered=0, labels=0,
                censored=0,
                fm=[0] * (KMAX + 2), fm_none=0,
                by_src={s: 0 for s in range(NSRC)},
                by_src_draft={s: 0 for s in range(NSRC)},
                reach=[0] * (KMAX + 1), acc=[0] * (KMAX + 1),
                offered=[0] * (KMAX + 1),
                draft_cost=0.0, verify_cost=0.0, rb_cost=0.0)


def run_request(ids, horizon, arm, cost, frozen, prior_table, srcs=None,
                  trace=None):
    """One request. Returns (stats, emitted_ids).

    If `trace` is a list, one tuple per step is appended:
    (pos, sid, K, rows, emitted, first_mismatch, eos).
    """
    if srcs is None:
        srcs = build_sources(prior_table)
    for s in srcs.values():
        s.reset()
    kind = arm[0]
    use_surv = kind in ("race", "race_shuffle", "adaptive")
    surv = Survival(frozen) if use_surv else None
    race = Race(cost, surv, SHUFFLE if kind == "race_shuffle" else None) \
        if use_surv else None
    st = _blank()
    lam = 1.0 / (cost.c_step + cost.c_v)
    lam_num, lam_den = 1.0, cost.c_step + cost.c_v
    out, pos = [], 0
    while pos < horizon:
        remaining = horizon - pos
        pre = Prefix(ids, pos)
        if kind == "nodraft":
            chains, sid, K = {}, None, 0
        else:
            chains = {s: srcs[s].propose(pre, KMAX) for s in PRIORITY}
            if kind == "fixed":
                sid = arm[1]
                K = min(arm[2], len(chains[sid]))
            elif kind == "cascade":
                sid = next((s for s in PRIORITY if chains.get(s)), None)
                K = min(arm[1], len(chains[sid])) if sid is not None else 0
            elif kind == "adaptive":
                sid, K = race.choose(chains, remaining, lam, restrict=arm[1])
            else:
                sid, K = race.choose(chains, remaining, lam)
        if sid is not None:
            full = min(len(chains[sid]), KMAX)
            if full > remaining:
                st["horizon_capped"] += 1
            if len(chains[sid]) < min(KMAX, remaining):
                st["source_underdelivered"] += 1
        if K > remaining:
            K = remaining
        offered = chains[sid][:K] if sid is not None else []
        K = len(offered)
        chain = [tok for tok, _s in offered]
        rows = K + (1 if K < remaining else 0)

        emitted, eos, fm = 0, False, None
        for j in range(rows):
            i = pos + j
            t = ids[i] if i < len(ids) else EOS
            if j < K:
                if t == EOS:
                    eos, fm = True, j + 1
                    break
                if chain[j] != t:
                    emitted, fm = j + 1, j + 1
                    break
                emitted = j + 1
            else:
                if t == EOS:
                    eos = True
                    break
                emitted = j + 1
        rows_used = emitted + (1 if eos else 0)
        discarded = rows - rows_used

        if use_surv and sid is not None and K > 0:
            ag = _agree(chains)
            verified = K if fm is None else min(fm, K)
            for d in range(1, verified + 1):
                tok, strength = offered[d - 1]
                e = evidence_bin(strength, ag[d][tok])
                if kind == "race_shuffle":
                    e = SHUFFLE[e]
                ok = (fm is None) or (d < fm)
                surv.observe(sid, e, d, ok)
                st["reach"][d] += 1
                if ok:
                    st["acc"][d] += 1
            st["censored"] += K - verified
            st["labels"] += verified
        for d in range(1, K + 1):
            st["offered"][d] += 1
        if fm is None:
            st["fm_none"] += 1
        else:
            st["fm"][fm] += 1
        if sid is not None:
            st["by_src"][sid] += 1
            st["by_src_draft"][sid] += K
        if trace is not None:
            trace.append((pos, sid, K, rows, emitted, fm, eos))
        st["steps"] += 1
        st["emitted"] += emitted
        st["drafted"] += K
        st["rows"] += rows
        st["discarded"] += discarded
        if K:
            st["steps_drafting"] += 1
        st["accepted_drafts"] += K if fm is None else fm - 1
        st["draft_cost"] += 0.0 if K == 0 else (
            cost.c_tr0 + cost.c_tr * K + cost.c_tail * max(0, K - 1))
        st["verify_cost"] += cost.c_step + cost.c_v * rows
        st["rb_cost"] += cost.c_rb * discarded
        if eos:
            st["eos_steps"] += 1
        if pos + emitted >= horizon:
            st["horizon_steps"] += 1
        out.extend(ids[pos:pos + emitted])
        pos += emitted
        if eos:
            break
        if use_surv:
            lam_num += emitted
            lam_den += cost.step_cost(K, rows, discarded)
            lam = lam_num / lam_den
            surv.step()
    return st, out


def merge(dst, src_):
    for k, v in src_.items():
        if isinstance(v, list):
            for i, x in enumerate(v):
                dst[k][i] += x
        elif isinstance(v, dict):
            for i, x in v.items():
                dst[k][i] += x
        else:
            dst[k] += v
    return dst


def run_arm(requests, arm, cost, frozen, prior_table):
    agg = _blank()
    total_out, per_req = [], []
    for r in requests:
        st, out = run_request(r["ids"], r["horizon"], arm, cost, frozen,
                              prior_table)
        merge(agg, st)
        total_out.append(out)
        per_req.append((st["emitted"], st["steps_drafting"], st["drafted"],
                        st["steps"], st["rows"], st["discarded"]))
    return agg, total_out, per_req


def pairs_at_cost(raw, cost):
    """Per-request (emitted, cost) for a cost-independent arm at any cost."""
    out = []
    for em, nd, dr, st, ro, di in raw:
        draft = 0.0 if nd == 0 else (
            cost.c_tr0 * nd + cost.c_tr * dr + cost.c_tail * (dr - nd))
        out.append((em, draft + cost.c_step * st + cost.c_v * ro
                    + cost.c_rb * di))
    return out


def rate_of(agg, cost):
    return agg["emitted"] / (agg["draft_cost"] + agg["verify_cost"]
                             + agg["rb_cost"])


def rate_from_counts(agg, cost):
    """Rate of a cost-independent arm (fixed K, cascade, nodraft) at any cost."""
    n = agg["steps_drafting"]
    draft = 0.0 if n == 0 else (
        cost.c_tr0 * n + cost.c_tr * agg["drafted"]
        + cost.c_tail * (agg["drafted"] - n))
    tot = draft + cost.c_step * agg["steps"] + cost.c_v * agg["rows"] \
        + cost.c_rb * agg["discarded"]
    return agg["emitted"] / tot


def bootstrap_diff(a, b, n=4000, seed=20261230):
    """Percentile bootstrap of rate(a) - rate(b) over requests. Deterministic."""
    import random
    rng = random.Random(seed)
    m = len(a)
    assert m == len(b)
    d = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        ra = sum(a[i][0] for i in idx) / sum(a[i][1] for i in idx)
        rb = sum(b[i][0] for i in idx) / sum(b[i][1] for i in idx)
        d.append(ra - rb)
    d.sort()
    return d[int(0.025 * n)], d[int(0.975 * n)]


def train_survival(requests, prior_table):
    """Frozen (source, evidence bin, depth) survival, measured by verifying every
    source's full chain at every position of every TRAIN request. No policy, no
    held-out file. Returns [[(reach, acc) per depth] per bin] per source."""
    frozen = [[[(0.0, 0.0)] * (KMAX + 1) for _ in range(EV_BINS)]
              for _ in range(NSRC)]
    for r in requests:
        srcs = build_sources(prior_table)
        for s in srcs.values():
            s.reset()
        ids = r["ids"]
        n = len(ids)
        for pos in range(n):
            pre = Prefix(ids, pos)
            chains = {s: srcs[s].propose(pre, KMAX) for s in PRIORITY}
            ag = _agree(chains)
            for sid, ch in chains.items():
                for d, (tok, strength) in enumerate(ch, start=1):
                    if pos + d - 1 >= n:
                        break                      # censored by end of file
                    e = evidence_bin(strength, ag[d][tok])
                    cell = frozen[sid][e][d]
                    frozen[sid][e][d] = (cell[0] + 1.0,
                                         cell[1] + (1.0 if tok == ids[pos + d - 1]
                                                    else 0.0))
    return frozen


def oracle_arm(requests, prior_table, cost):
    """DIAGNOSTIC, NON-CAUSAL. At every position pick the source and K that
    maximise emitted tokens, i.e. a policy that can see the continuation. It is
    an upper bound on any source-selection rule and is never a candidate."""
    agg = _blank()
    for r in requests:
        srcs = build_sources(prior_table)
        for s in srcs.values():
            s.reset()
        ids = r["ids"]
        pos = 0
        while pos < r["horizon"]:
            remaining = r["horizon"] - pos
            pre = Prefix(ids, pos)
            chains = {s: srcs[s].propose(pre, KMAX) for s in PRIORITY}
            best = (None, 0, 0)
            for sid, ch in chains.items():
                m = 0
                for d, (tok, _s) in enumerate(ch, start=1):
                    i = pos + d - 1
                    if i >= len(ids) or tok != ids[i]:
                        break
                    m = d
                if m > best[2]:
                    best = (sid, m, m)
            sid, K = best[0], min(best[1], remaining)
            if sid is None or K == 0:
                K, sid = 0, None
            offered = chains[sid][:K] if sid is not None else []
            K = len(offered)
            chain = [tok for tok, _s in offered]
            rows = K + (1 if K < remaining else 0)
            emitted, eos, fm = 0, False, None
            for j in range(rows):
                i = pos + j
                t = ids[i] if i < len(ids) else EOS
                if j < K:
                    if t == EOS:
                        eos, fm = True, j + 1
                        break
                    if chain[j] != t:
                        emitted, fm = j + 1, j + 1
                        break
                    emitted = j + 1
                else:
                    if t == EOS:
                        eos = True
                        break
                    emitted = j + 1
            discarded = rows - (emitted + (1 if eos else 0))
            if fm is None:
                agg["fm_none"] += 1
            else:
                agg["fm"][fm] += 1
            if sid is not None:
                agg["by_src"][sid] += 1
                agg["by_src_draft"][sid] += K
            agg["steps"] += 1
            agg["emitted"] += emitted
            agg["drafted"] += K
            agg["rows"] += rows
            agg["discarded"] += discarded
            agg["draft_cost"] += 0.0 if K == 0 else (
                cost.c_tr0 + cost.c_tr * K + cost.c_tail * max(0, K - 1))
            agg["verify_cost"] += cost.c_step + cost.c_v * rows
            agg["rb_cost"] += cost.c_rb * discarded
            pos += emitted
            if eos:
                agg["eos_steps"] += 1
                break
            if pos >= r["horizon"]:
                agg["horizon_steps"] += 1
    return agg
