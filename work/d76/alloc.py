"""Exact draft-row allocation over the discrete feasible set, plus an
independent exhaustive oracle.

Objective (fair): lexicographically maximise the ascending vector of
requirement-normalised rates  r_i = E_i(k_i) / (req_i * T(rows)).
Objective (aggregate): maximise sum_i E_i(k_i) / T(rows).

Exactness argument for the fair mode, given concave E_i (survival is
non-increasing in depth) and one common per-row cost:
  * for a fixed total row count the constraint set is a sum constraint plus a
    laminar q-slab constraint, so repeatedly raising the lowest normalised
    value yields the leximin allocation;
  * the outer scan enumerates every feasible total row count and prices T from
    the rows actually used, so no row-count is skipped;
  * the value ordering does not depend on T (a common positive factor), so one
    greedy pass serves every row count.
The oracle below re-derives the optimum by brute force and is used to check it.
"""

import itertools

EPS = 1e-12


def _raise_lowest(tables, req, caps, q_flags, q_slab, max_budget):
    """Snapshots of the allocation after b = 0..max_budget rows."""
    n = len(caps)
    k = [0] * n
    q_used = 0
    seq = [tuple(k)]
    for _ in range(max_budget):
        best, best_val, best_marg = -1, None, None
        for i in range(n):
            if k[i] >= caps[i]:
                continue
            if q_flags[i] and q_used >= q_slab:
                continue
            val = tables[i][k[i]] / req[i]
            marg = tables[i][k[i] + 1] - tables[i][k[i]]
            if (best < 0 or val < best_val - EPS
                    or (abs(val - best_val) <= EPS and marg > best_marg + EPS)):
                best, best_val, best_marg = i, val, marg
        if best < 0:
            break
        k[best] += 1
        if q_flags[best]:
            q_used += 1
        seq.append(tuple(k))
    return seq


def _raise_marginal(tables, caps, q_flags, q_slab, max_budget):
    """Aggregate-favouring order: always take the largest marginal token gain."""
    n = len(caps)
    k = [0] * n
    q_used = 0
    seq = [tuple(k)]
    for _ in range(max_budget):
        best, best_marg = -1, None
        for i in range(n):
            if k[i] >= caps[i]:
                continue
            if q_flags[i] and q_used >= q_slab:
                continue
            marg = tables[i][k[i] + 1] - tables[i][k[i]]
            if best < 0 or marg > best_marg + EPS:
                best, best_marg = i, marg
        if best < 0:
            break
        k[best] += 1
        if q_flags[best]:
            q_used += 1
        seq.append(tuple(k))
    return seq


def allocate(tables, req, caps, q_flags, q_slab, rows_cap, cost_fn, mode="leximin"):
    """Returns {'k', 'rows', 't', 'key'} for the best total row count.

    Preconditions: tables[i] has caps[i]+1 concave entries, req[i] > 0, and
    rows_cap >= n (one anchor row per stream).  Raises otherwise.
    """
    n = len(caps)
    if rows_cap < n:
        raise ValueError(f"rows_cap {rows_cap} < n {n}")
    for i, (t, c) in enumerate(zip(tables, caps)):
        if len(t) != c + 1:
            raise ValueError(f"table {i} length {len(t)} != cap+1 {c+1}")
        if req[i] <= 0:
            raise ValueError(f"req[{i}] must be > 0")
    max_budget = max(0, min(sum(caps), rows_cap - n))
    if mode == "leximin":
        seq = _raise_lowest(tables, req, caps, q_flags, q_slab, max_budget)
    elif mode == "aggregate":
        seq = _raise_marginal(tables, caps, q_flags, q_slab, max_budget)
    else:
        raise ValueError(mode)
    best = None
    for k in seq:
        rows = n + sum(k)
        if rows > rows_cap:
            continue
        t = cost_fn(rows)
        if mode == "leximin":
            key = tuple(sorted(tables[i][k[i]] / (req[i] * t) for i in range(n)))
        else:
            key = (sum(tables[i][k[i]] for i in range(n)) / t,)
        if best is None or key > best[0] or (key == best[0] and rows < best[1]):
            best = (key, rows, t, k)
    return {"k": list(best[3]), "rows": best[1], "t": best[2], "key": best[0]}


def exhaustive(tables, req, caps, q_flags, q_slab, rows_cap, cost_fn, mode="leximin"):
    """Independent brute-force optimum.

    Deliberately re-implements feasibility and search instead of reusing the
    allocator's helpers; it shares only the E tables and the cost model.
    """
    n = len(caps)
    if rows_cap < n:
        raise ValueError(f"rows_cap {rows_cap} < n {n}")
    best = None
    for k in itertools.product(*[range(c + 1) for c in caps]):
        rows = n + sum(k)
        if rows > rows_cap:
            continue
        if sum(k[i] for i in range(n) if q_flags[i]) > q_slab:
            continue
        t = cost_fn(rows)
        if mode == "leximin":
            key = tuple(sorted(tables[i][k[i]] / (req[i] * t) for i in range(n)))
        else:
            key = (sum(tables[i][k[i]] for i in range(n)) / t,)
        if best is None or key > best[0]:
            best = (key, rows, t, k)
    if best is None:
        raise ValueError("no feasible allocation")
    return {"k": list(best[3]), "rows": best[1], "t": best[2], "key": best[0]}
