#!/usr/bin/env python3
"""C03: exactness of prefill parallelism for the GDP (gated delta product) mixer.

Three separated layers:
  mathematics  -> exact rational arithmetic (Fraction), no rounding anywhere
  implementation-> float32 differential test, one fixed inner-product order
  runtime      -> MAC / dependency-depth model

Transcription source: fla-org/flash-linear-attention rev 1fe52b5d05c53601885610fab3d39157647d836d
  fla/ops/gated_delta_product/naive.py                  (strict sequential reference)
  fla/ops/gated_delta_product/chunk.py                  (orchestration)
  fla/ops/gated_delta_product/chunk_deltaproduct_h.py   (state chain)
  fla/ops/gated_delta_product/chunk_deltaproduct_o.py   (readout)
  fla/ops/gated_delta_rule/wy_fast.py                  (W, U)
"""
import argparse, json, sys
from fractions import Fraction
import numpy as np

F32 = np.float32
RCP_LN2 = F32(1.0 / np.log(2.0))
MACS = [0]
BF16 = [False]


def q16(x):
    """Round at a kernel storage/load boundary when emulating the bf16 native path."""
    return to_bf16(x) if BF16[0] else x


def macs_reset():
    MACS[0] = 0


def dot_strict(A, B):
    """A @ B, float32, strict left-to-right accumulation over the contraction axis.
    No FMA: each product is rounded, then added. Holds the inner-product order fixed
    across every scheme so that any bit difference is attributable to composition."""
    A = np.asarray(A, dtype=F32)
    B = np.asarray(B, dtype=F32)
    out = np.zeros((A.shape[0], B.shape[1]), dtype=F32)
    for i in range(A.shape[1]):
        out = (out + (A[:, i:i + 1] * B[i:i + 1, :]).astype(F32)).astype(F32)
    MACS[0] += A.shape[0] * A.shape[1] * B.shape[1]
    return out


def add_strict(a, b):
    return (np.asarray(a, dtype=F32) + np.asarray(b, dtype=F32)).astype(F32)


def to_bf16(x):
    """Round float32 to bfloat16 (round-to-nearest-even), keep float32 container."""
    x = np.ascontiguousarray(x, dtype=F32)
    u = x.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    r = (u + (np.uint32(0x7FFF) + lsb)) & np.uint32(0xFFFF0000)
    return r.view(F32)


def inv_unit_lower(A):
    """(I + A)^-1 for strictly lower triangular A, float32, strict left-to-right."""
    n = A.shape[0]
    X = np.eye(n, dtype=F32)
    for i in range(n):
        for m in range(i):
            seg = X[i, 0:i] - (A[i, m] * X[m, 0:i]).astype(F32)
            X[i, 0:i] = seg.astype(F32)
    MACS[0] += n * n * n // 6
    return X


# ----------------------------------------------------------------- inputs
def gen_inputs(T, K, V, nh, seed, mode="real"):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((T, K))
    k = rng.standard_normal((T * nh, K))
    v = rng.standard_normal((T * nh, V))
    beta = 1.0 / (1.0 + np.exp(-rng.standard_normal(T * nh)))
    a = rng.standard_normal(T)
    A_log, dt_bias = np.log(4.0), -2.2
    g = -np.exp(A_log) * np.log1p(np.exp(a + dt_bias))
    g = np.maximum(g, -20.0)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    k = k / np.linalg.norm(k, axis=1, keepdims=True)
    scale = K ** -0.5
    h0 = rng.standard_normal((K, V)) * 0.5
    if mode == "dyadic":
        e = rng.integers(0, 3, size=T)
        g = -e.astype(np.float64) * np.log(2.0)
    q, k, v, beta, g, h0 = (np.asarray(x, dtype=F32) for x in (q, k, v, beta, g, h0))
    if mode == "cancel":
        v = _cancel_values(q, k, v, beta, g, h0, nh, K, V, T, scale)
    return dict(q=q, k=k, v=v, beta=beta, g=g, h0=h0, scale=F32(scale),
                T=T, K=K, V=V, nh=nh)


def _cancel_values(q, k, v, beta, g, h0, nh, K, V, T, scale):
    """Adversarial: make every delta-rule residual (v - k^T h) sit at rounding level,
    i.e. maximal catastrophic cancellation in the erase term."""
    h = h0.copy()
    out = v.copy()
    for i in range(T):
        h = (h * np.exp(g[i]).astype(F32)).astype(F32)
        for j in range(nh):
            s = i * nh + j
            kk = k[s]
            proj = (h * kk[:, None]).sum(axis=0).astype(F32)      # k^T h
            out[s] = (proj + (proj * F32(3e-7) * np.sign(proj + 1e-30))).astype(F32)
            res = (out[s] - proj).astype(F32)
            h = (h + (res[None, :] * kk[:, None] * beta[s]).astype(F32)).astype(F32)
    return out


# ------------------------------------------------- strict sequential FP32
def seq_ref(inp, per_token_state=False):
    """Transcription of fla naive_recurrent_gated_delta_product (single head)."""
    q, k, v, beta, g, h0 = (inp[x] for x in ("q", "k", "v", "beta", "g", "h0"))
    T, K, V, nh, scale = inp["T"], inp["K"], inp["V"], inp["nh"], inp["scale"]
    qs = (q * scale).astype(F32)                    # naive pre-scales q
    h = h0.astype(F32).copy()
    o = np.zeros((T, V), dtype=F32)
    states = [] if per_token_state else None
    for i in range(T):
        h = (h * np.exp(g[i]).astype(F32)).astype(F32)   # decay first, natural exp
        for j in range(nh):
            s = i * nh + j
            kk, vv, bb = k[s], v[s], beta[s]
            proj = np.zeros(V, dtype=F32)                # k^T h, strict order
            for d in range(K):
                proj = (proj + (h[d, :] * kk[d]).astype(F32)).astype(F32)
            MACS[0] += K * V
            res = (vv - proj).astype(F32)
            h = (h + (res[None, :] * kk[:, None] * bb).astype(F32)).astype(F32)
            MACS[0] += K * V
        out = np.zeros(V, dtype=F32)                    # q^T h, strict order
        for d in range(K):
            out = (out + (h[d, :] * qs[i, d]).astype(F32)).astype(F32)
        MACS[0] += K * V
        o[i] = out
        if per_token_state:
            states.append(h.copy())
    return o, h, states


# --------------------------------------------- native chunked FP32 (one pass)
def _chunk_local_cumsum_log2(x, BT):
    out = np.zeros_like(x, dtype=F32)
    for c in range(0, len(x), BT):
        seg = (x[c:c + BT] * RCP_LN2).astype(F32)
        acc = F32(0.0)
        for i in range(len(seg)):
            acc = F32(acc + seg[i])
            out[c + i] = acc
    return out


def _wy_precompute(inp, BT, gdp_c):
    """S0-independent per-dp-chunk WY factors (A_kk, M, W, U) and decay ratios."""
    k, v, beta = inp["k"], inp["v"], inp["beta"]
    T, K, V, nh = inp["T"], inp["K"], inp["V"], inp["nh"]
    Tdp = T * nh
    NTdp = (Tdp + BT - 1) // BT
    chunks = []
    for j in range(NTdp):
        s0 = j * BT
        s1 = min(s0 + BT, Tdp)
        n = s1 - s0
        Kc, Vc, bc = k[s0:s1], v[s0:s1], beta[s0:s1]
        gc = gdp_c[s0:s1]
        Gam = np.exp2(gc).astype(F32)
        Kg = (Kc * Gam[:, None]).astype(F32)
        Kd = (Kc / Gam[:, None]).astype(F32)
        A = dot_strict(Kg, Kd.T.astype(F32))
        A = (A * bc[:, None]).astype(F32)
        A = np.tril(A, -1).astype(F32)
        M = inv_unit_lower(A)
        W = q16(dot_strict(M, q16((Kg * bc[:, None]).astype(F32))))
        U = q16(dot_strict(M, q16((Vc * bc[:, None]).astype(F32))))
        gl = gc[n - 1]
        r = np.zeros(n, dtype=F32)
        r = np.exp2((gl - gc).astype(F32)).astype(F32)
        chunks.append(dict(s0=s0, s1=s1, n=n, W=W, U=U, K=Kc, r=r,
                           gam=np.exp2(gl).astype(F32)))
    return chunks


def chunk_native(inp, BT=64, bf16=False):
    """One-pass native chunked algorithm: WY factors and state chain interleaved."""
    BF16[0] = bf16
    q, k, beta, g, h0 = (inp[x] for x in ("q", "k", "beta", "g", "h0"))
    T, K, V, nh, scale = inp["T"], inp["K"], inp["V"], inp["nh"], inp["scale"]
    Tdp = T * nh
    gdp = np.zeros(Tdp, dtype=F32)
    gdp[0::nh] = g
    gdp_c = _chunk_local_cumsum_log2(gdp, BT)
    gtok = _chunk_local_cumsum_log2(g, BT)
    chunks = _wy_precompute(inp, BT, gdp_c)
    NTdp = len(chunks)
    NTtok = (T + BT - 1) // BT
    h = h0.astype(F32).copy()
    hsnap = np.zeros((NTtok, K, V), dtype=F32)
    vnew = np.zeros((Tdp, V), dtype=F32)
    for j, c in enumerate(chunks):
        if j % nh == 0:
            hsnap[j // nh] = q16(h)
        t = dot_strict(c["W"], q16(h))
        vn = (c["U"] - t).astype(F32)
        vnew[c["s0"]:c["s1"]] = q16(vn)
        vs = (vn * c["r"][:, None]).astype(F32)
        h = (h * c["gam"]).astype(F32)
        h = add_strict(h, dot_strict(c["K"].T.astype(F32), q16(vs)))
    o = _readout(inp, hsnap, vnew, gtok, BT)
    BF16[0] = False
    return o, h, dict(hsnap=hsnap, vnew=vnew, chunks=chunks, gtok=gtok)


def _readout(inp, hsnap, vnew, gtok, BT, bf16=False):
    q, k, scale = inp["q"], inp["k"], inp["scale"]
    T, K, V, nh = inp["T"], inp["K"], inp["V"], inp["nh"]
    o = np.zeros((T, V), dtype=F32)
    NTtok = (T + BT - 1) // BT
    for c in range(NTtok):
        t0, t1 = c * BT, min((c + 1) * BT, T)
        n = t1 - t0
        qc = q16(q[t0:t1])
        b_g = gtok[t0:t1]
        idx = np.arange(n)
        m = (idx[:, None] >= idx[None, :])
        b_m = np.where(m, np.exp2((b_g[:, None] - b_g[None, :]).astype(F32)), F32(0.0)).astype(F32)
        bo = dot_strict(qc, hsnap[c])
        bo = (bo * np.exp2(b_g)[:, None]).astype(F32)
        for dp in range(nh):
            s0 = (t0 * nh) + dp
            Kd = q16(k[s0:(t1 * nh):nh])
            A = dot_strict(qc, Kd.T.astype(F32))
            A = q16((A * b_m).astype(F32))
            vd = vnew[s0:(t1 * nh):nh]
            bo = add_strict(bo, dot_strict(A, vd))
        o[t0:t1] = (bo * scale).astype(F32)
    return o


# ------------------------------- exact alternative: precompute then native chain
def exact_split(inp, BT=64):
    """Structurally different exact parallelization: every S0-independent quantity is
    computed for all chunks first (embarrassingly parallel), then the state chain and
    readout run in the native order. Same operands, same order, different *time*."""
    q, k, g, h0 = inp["q"], inp["k"], inp["g"], inp["h0"]
    T, K, V, nh = inp["T"], inp["K"], inp["V"], inp["nh"]
    Tdp = T * nh
    gdp = np.zeros(Tdp, dtype=F32)
    gdp[0::nh] = g
    gdp_c = _chunk_local_cumsum_log2(gdp, BT)
    gtok = _chunk_local_cumsum_log2(g, BT)
    chunks = _wy_precompute(inp, BT, gdp_c)                 # phase 1, parallel
    NTtok = (T + BT - 1) // BT
    pre = []                                                # phase 1, parallel
    for c in range(NTtok):
        t0, t1 = c * BT, min((c + 1) * BT, T)
        n = t1 - t0
        qc = q16(q[t0:t1])
        b_g = gtok[t0:t1]
        idx = np.arange(n)
        m = (idx[:, None] >= idx[None, :])
        b_m = np.where(m, np.exp2((b_g[:, None] - b_g[None, :]).astype(F32)), F32(0.0)).astype(F32)
        gq = np.exp2(b_g).astype(F32)
        Ads = []
        for dp in range(nh):
            s0 = (t0 * nh) + dp
            Kd = k[s0:(t1 * nh):nh]
            A = dot_strict(qc, Kd.T.astype(F32))
            Ads.append((A * b_m).astype(F32))
        pre.append(dict(t0=t0, t1=t1, qc=qc, gq=gq, Ads=Ads))
    h = h0.astype(F32).copy()
    hsnap = np.zeros((NTtok, K, V), dtype=F32)
    vnew = np.zeros((Tdp, V), dtype=F32)
    o = np.zeros((T, V), dtype=F32)
    for j, ch in enumerate(chunks):                         # phase 2, serial, native order
        c = j // nh
        if j % nh == 0:
            hsnap[c] = h
        t = dot_strict(ch["W"], h)
        vn = (ch["U"] - t).astype(F32)
        vnew[ch["s0"]:ch["s1"]] = vn
        h = (h * ch["gam"]).astype(F32)
        h = add_strict(h, dot_strict(ch["K"].T.astype(F32),
                                     (vn * ch["r"][:, None]).astype(F32)))
    for c in range(NTtok):                                  # readout; does not feed back into h
        p = pre[c]
        bo = dot_strict(p["qc"], hsnap[c])
        bo = (bo * p["gq"][:, None]).astype(F32)
        for dp in range(nh):
            vd = vnew[p["t0"] * nh + dp:p["t1"] * nh:nh]
            bo = add_strict(bo, dot_strict(p["Ads"][dp], vd))
        o[p["t0"]:p["t1"]] = (bo * inp["scale"]).astype(F32)
    return o, h, dict(hsnap=hsnap, vnew=vnew)


# ------------------------------------------- promising scan: affine prefix scan
def _compose(p1, p2):
    """Affine composition with h as [K,V] and h_new = C @ h + B, so the later
    factor multiplies on the left: (C2 C1, C2 B1 + B2)."""
    C1, B1 = p1
    C2, B2 = p2
    return (dot_strict(C2, C1), add_strict(dot_strict(C2, B1), B2))


def _scan(ps):
    n = len(ps)
    if n == 1:
        return [ps[0]]
    mid = n // 2
    L = _scan(ps[:mid])
    R = _scan(ps[mid:])
    out = list(L)
    last = L[-1]
    for p in R:
        last = _compose(last, p)
        out.append(last)
    return out


def chunk_scan(inp, BT=64):
    """Fully parallel scheme: build each dp chunk's dense affine composite
    h_end = h_start @ A_j + B_j, prefix-scan the affine monoid, then read out."""
    q, g, h0 = inp["q"], inp["g"], inp["h0"]
    T, K, V, nh = inp["T"], inp["K"], inp["V"], inp["nh"]
    Tdp = T * nh
    gdp = np.zeros(Tdp, dtype=F32)
    gdp[0::nh] = g
    gdp_c = _chunk_local_cumsum_log2(gdp, BT)
    gtok = _chunk_local_cumsum_log2(g, BT)
    chunks = _wy_precompute(inp, BT, gdp_c)
    comps = []
    for c in chunks:
        Wr = (c["W"] * c["r"][:, None]).astype(F32)
        Ur = (c["U"] * c["r"][:, None]).astype(F32)
        C = (np.eye(K, dtype=F32) * c["gam"] - dot_strict(c["K"].T.astype(F32), Wr)).astype(F32)
        comps.append((C, dot_strict(c["K"].T.astype(F32), Ur)))
    pref = _scan(comps)
    h = h0.astype(F32).copy()
    hsnap = np.zeros(((T + BT - 1) // BT, K, V), dtype=F32)
    vnew = np.zeros((Tdp, V), dtype=F32)
    hs = [h]
    for j, c in enumerate(chunks):
        if j % nh == 0:
            hsnap[j // nh] = hs[-1]
        t = dot_strict(c["W"], hs[-1])
        vnew[c["s0"]:c["s1"]] = (c["U"] - t).astype(F32)
        A, B = pref[j]
        hs.append(add_strict(dot_strict(A, hs[0]), B))
    o = _readout(inp, hsnap, vnew, gtok, BT)
    return o, hs[-1], dict(hsnap=hsnap, vnew=vnew)


# ------------------------------------------------------------ exact arithmetic
def exact_control(T=10, K=6, V=4, nh=3, BT=6, seed=7):
    import random
    rng = random.Random(seed)
    k = [[Fraction(rng.randint(-3, 3)) for _ in range(K)] for _ in range(T * nh)]
    v = [[Fraction(rng.randint(-3, 3)) for _ in range(V)] for _ in range(T * nh)]
    beta = [Fraction(rng.randint(0, 3), 4) for _ in range(T * nh)]
    q = [[Fraction(rng.randint(-3, 3)) for _ in range(K)] for _ in range(T)]
    elog = [rng.randint(0, 2) for _ in range(T)]
    h0 = [[Fraction(rng.randint(-2, 2)) for _ in range(V)] for _ in range(K)]
    scale = Fraction(1, 2)

    def mdot(A, B):
        return [[sum((A[i][m] * B[m][j] for m in range(len(B))), Fraction(0))
                 for j in range(len(B[0]))] for i in range(len(A))]

    # sequential, exact
    h = [row[:] for row in h0]
    o_seq = []
    for i in range(T):
        al = Fraction(2) ** (-elog[i])
        h = [[x * al for x in row] for row in h]
        for j in range(nh):
            s = i * nh + j
            proj = [sum((h[d][c] * k[s][d] for d in range(K)), Fraction(0)) for c in range(V)]
            res = [v[s][c] - proj[c] for c in range(V)]
            h = [[h[d][c] + res[c] * k[s][d] * beta[s] for c in range(V)] for d in range(K)]
        o_seq.append([sum((h[d][c] * q[i][d] * scale for d in range(K)), Fraction(0)) for c in range(V)])
    h_seq = h

    # chunked, exact, log2-domain chunk-local cumsum (mirrors the kernel structure)
    Tdp = T * nh
    gdp = [Fraction(0)] * Tdp
    for i in range(T):
        gdp[i * nh] = Fraction(-elog[i])
    def ccum(x):
        out = [Fraction(0)] * len(x)
        for c in range(0, len(x), BT):
            acc = Fraction(0)
            for i in range(c, min(c + BT, len(x))):
                acc += x[i]
                out[i] = acc
        return out
    gdp_c = ccum(gdp)
    gtok = ccum([Fraction(-e) for e in elog])
    NTdp = (Tdp + BT - 1) // BT
    chunks = []
    for j in range(NTdp):
        s0, s1 = j * BT, min(j * BT + BT, Tdp)
        n = s1 - s0
        Kc = [k[s] for s in range(s0, s1)]
        Vc = [v[s] for s in range(s0, s1)]
        bc = [beta[s] for s in range(s0, s1)]
        gc = gdp_c[s0:s1]
        Gam = [Fraction(2) ** g for g in gc]
        Kg = [[Kc[i][d] * Gam[i] for d in range(K)] for i in range(n)]
        Kd = [[Kc[i][d] / Gam[i] for d in range(K)] for i in range(n)]
        A = mdot(Kg, [[Kd[r][d] for r in range(n)] for d in range(K)])
        A = [[A[i][r] * bc[i] if r < i else Fraction(0) for r in range(n)] for i in range(n)]
        M = [[Fraction(1 if i == r else 0) for r in range(n)] for i in range(n)]
        for i in range(n):
            for m in range(i):
                for r in range(0, i):
                    M[i][r] -= A[i][m] * M[m][r]
        W = mdot(M, [[Kg[i][d] * bc[i] for d in range(K)] for i in range(n)])
        U = mdot(M, [[Vc[i][c] * bc[i] for c in range(V)] for i in range(n)])
        gl = gc[n - 1]
        r = [Fraction(2) ** (gl - g) for g in gc]
        chunks.append(dict(s0=s0, s1=s1, n=n, W=W, U=U, K=Kc, r=r, gam=Fraction(2) ** gl))
    h = [row[:] for row in h0]
    hsnap = {}
    vnew = [[Fraction(0)] * V for _ in range(Tdp)]
    for j, c in enumerate(chunks):
        if j % nh == 0:
            hsnap[j // nh] = [row[:] for row in h]
        t = mdot(c["W"], h)
        vscaled = []
        for i in range(c["n"]):
            row = [(c["U"][i][cc] - t[i][cc]) for cc in range(V)]
            vnew[c["s0"] + i] = row
            vscaled.append([x * c["r"][i] for x in row])
        h = [[x * c["gam"] for x in row] for row in h]
        kt = [[c["K"][i][d] for i in range(c["n"])] for d in range(K)]
        add = mdot(kt, vscaled)
        h = [[h[d][cc] + add[d][cc] for cc in range(V)] for d in range(K)]
    NTtok = (T + BT - 1) // BT
    o_ch = [[Fraction(0)] * V for _ in range(T)]
    for c in range(NTtok):
        t0, t1 = c * BT, min((c + 1) * BT, T)
        n = t1 - t0
        qc = [q[i] for i in range(t0, t1)]
        bg = gtok[t0:t1]
        bo = mdot(qc, hsnap[c])
        bo = [[bo[i][cc] * Fraction(2) ** bg[i] for cc in range(V)] for i in range(n)]
        for dp in range(nh):
            s0 = t0 * nh + dp
            Kd = [k[s] for s in range(s0, t1 * nh, nh)]
            A = mdot(qc, [[Kd[r][d] for r in range(n)] for d in range(K)])
            A = [[A[i][r] * (Fraction(2) ** (bg[i] - bg[r]) if r <= i else Fraction(0))
                  for r in range(n)] for i in range(n)]
            vd = [vnew[s] for s in range(s0, t1 * nh, nh)]
            add = mdot(A, vd)
            bo = [[bo[i][cc] + add[i][cc] for cc in range(V)] for i in range(n)]
        for i in range(n):
            o_ch[t0 + i] = [bo[i][cc] * scale for cc in range(V)]
    same_o = all(o_seq[i][c] == o_ch[i][c] for i in range(T) for c in range(V))
    same_h = all(h_seq[d][c] == h[d][c] for d in range(K) for c in range(V))
    return dict(T=T, K=K, V=V, nh=nh, BT=BT, outputs_equal=same_o, state_equal=same_h)


# ------------------------------------------------------------- cost model
def cost_model(T=409600, H=40, layers=80, BT=64, K=128, V=64, nh=3):
    Tdp = T * nh
    NTdp = (Tdp + BT - 1) // BT
    NTtok = (T + BT - 1) // BT
    per_dp_indep = BT * BT * K + (BT ** 3) // 6 + BT * BT * K + BT * BT * V
    per_dp_state = BT * K * V + K * BT * V
    per_tok_out = BT * K * V + nh * BT * BT * K + nh * BT * BT * V
    tok_chunk = nh * (per_dp_indep + per_dp_state) + per_tok_out
    serial = nh * per_dp_state + per_tok_out
    indep = nh * per_dp_indep
    scan_comp = K * K * K + V * K * K
    return dict(
        T=T, heads=H, layers=layers, BT=BT, K=K, V=V, nh=nh,
        NT_dp=NTdp, NT_tok=NTtok,
        macs_per_token_head=tok_chunk / BT,
        total_flop=2 * tok_chunk / BT * T * H * layers,
        serial_flop=2 * serial / BT * T * H * layers,
        indep_flop=2 * indep / BT * T * H * layers,
        serial_fraction=serial / tok_chunk,
        indep_fraction=indep / tok_chunk,
        scan_compose_flop_per_chunk=2 * scan_comp,
        scan_total_flop=2 * scan_comp * NTdp * H * layers * 2,
        serial_steps_per_layer=NTdp + NTtok,
        serial_steps_total=(NTdp + NTtok) * layers,
    )


# ------------------------------------------------------------------ comparison
def cmp(a, b):
    a = np.asarray(a, dtype=F32); b = np.asarray(b, dtype=F32)
    ident = bool(a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32)))
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    denom = np.maximum(np.abs(b.astype(np.float64)), 1e-300)
    rel = float(np.max(d / denom)) if d.size else 0.0
    rms = float(np.sqrt(np.mean(b.astype(np.float64) ** 2)))
    return dict(bit_identical=ident, max_abs=float(d.max()), max_rel=rel,
                rel_rms=float(d.max() / rms) if rms > 0 else 0.0,
                n_diff=int(np.count_nonzero(d)), n=int(d.size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["exact", "fp32", "tails", "continuation", "cost", "assoc", "all"])
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--mode", default="real", choices=["real", "dyadic", "cancel"])
    ap.add_argument("--BT", type=int, default=64)
    a = ap.parse_args()
    out = {}

    if a.cmd in ("exact", "all"):
        out["exact_control"] = [exact_control(T=t, seed=s) for t, s in
                                ((10, 7), (11, 8), (12, 9))]

    if a.cmd in ("fp32", "all"):
        inp = gen_inputs(a.T, 128, 64, 3, a.seed, a.mode)
        macs_reset(); o_seq, h_seq, _ = seq_ref(inp); m_seq = MACS[0]
        macs_reset(); o_nat, h_nat, _ = chunk_native(inp, a.BT); m_nat = MACS[0]
        macs_reset(); o_spl, h_spl, _ = exact_split(inp, a.BT); m_spl = MACS[0]
        macs_reset(); o_scn, h_scn, _ = chunk_scan(inp, a.BT); m_scn = MACS[0]
        macs_reset(); o_bf, h_bf, _ = chunk_native(inp, a.BT, bf16=True); m_bf = MACS[0]
        out["fp32"] = dict(
            T=a.T, seed=a.seed, BT=a.BT, mode=a.mode,
            macs=dict(seq=m_seq, chunk_native=m_nat, exact_split=m_spl,
                      chunk_scan=m_scn, chunk_native_bf16=m_bf),
            vs_sequential=dict(
                chunk_native=dict(o=cmp(o_nat, o_seq), h=cmp(h_nat, h_seq)),
                exact_split=dict(o=cmp(o_spl, o_seq), h=cmp(h_spl, h_seq)),
                chunk_scan=dict(o=cmp(o_scn, o_seq), h=cmp(h_scn, h_seq)),
                chunk_native_bf16=dict(o=cmp(o_bf, o_seq), h=cmp(h_bf, h_seq)),
            ),
            vs_chunk_native=dict(
                exact_split=dict(o=cmp(o_spl, o_nat), h=cmp(h_spl, h_nat)),
                chunk_scan=dict(o=cmp(o_scn, o_nat), h=cmp(h_scn, h_nat)),
            ),
        )

    if a.cmd in ("tails", "all"):
        res = []
        for T in (1, 3, 63, 64, 65, 100, 127, 128, 129, 256):
            inp = gen_inputs(T, 128, 64, 3, a.seed, "real")
            o_seq, h_seq, _ = seq_ref(inp)
            o_nat, h_nat, _ = chunk_native(inp, a.BT)
            o_spl, h_spl, _ = exact_split(inp, a.BT)
            o_scn, h_scn, _ = chunk_scan(inp, a.BT)
            res.append(dict(T=T,
                            nat_vs_seq_o=cmp(o_nat, o_seq)["bit_identical"],
                            nat_vs_seq_rel=cmp(o_nat, o_seq)["rel_rms"],
                            split_vs_nat_o=cmp(o_spl, o_nat)["bit_identical"],
                            split_vs_nat_h=cmp(h_spl, h_nat)["bit_identical"],
                            scan_vs_nat_o=cmp(o_scn, o_nat)["bit_identical"],
                            scan_vs_seq_rel=cmp(o_scn, o_seq)["max_rel"]))
        out["tails"] = res

    if a.cmd in ("continuation", "all"):
        res = []
        for T, T1 in ((512, 64), (512, 128), (512, 256), (512, 100), (512, 130)):
            inp = gen_inputs(T, 128, 64, 3, a.seed, "real")
            o_seq, h_seq, _ = seq_ref(inp)
            o_nat, h_nat, _ = chunk_native(inp, a.BT)
            a1 = dict(inp); a1["T"] = T1
            for key in ("q", "k", "v", "beta", "g"):
                a1[key] = inp[key][:T1 * 3 if key in ("k", "v", "beta") else T1]
            o1, h1, _ = chunk_native(a1, a.BT)
            a2 = dict(inp); a2["T"] = T - T1; a2["h0"] = h1
            a2["q"] = inp["q"][T1:]; a2["g"] = inp["g"][T1:]
            a2["k"] = inp["k"][T1 * 3:]; a2["v"] = inp["v"][T1 * 3:]
            a2["beta"] = inp["beta"][T1 * 3:]
            o2, h2, _ = chunk_native(a2, a.BT)
            o_cat = np.concatenate([o1, o2], axis=0)
            # sequential continuation (trivially exact)
            b1 = dict(inp); b1["T"] = T1
            for key in ("q", "k", "v", "beta", "g"):
                b1[key] = inp[key][:T1 * 3 if key in ("k", "v", "beta") else T1]
            so1, sh1, _ = seq_ref(b1)
            b2 = dict(inp); b2["T"] = T - T1; b2["h0"] = sh1
            b2["q"] = inp["q"][T1:]; b2["g"] = inp["g"][T1:]
            b2["k"] = inp["k"][T1 * 3:]; b2["v"] = inp["v"][T1 * 3:]
            b2["beta"] = inp["beta"][T1 * 3:]
            so2, sh2, _ = seq_ref(b2)
            s_cat = np.concatenate([so1, so2], axis=0)
            res.append(dict(T=T, T1=T1, T1_is_multiple_of_BT=(T1 % a.BT == 0),
                            chunked_o=cmp(o_cat, o_nat), chunked_h=cmp(h2, h_nat),
                            sequential_o=cmp(s_cat, o_seq), sequential_h=cmp(sh2, h_seq)))
        out["continuation"] = res

    if a.cmd in ("assoc", "all"):
        # Minimal disproof: the two association trees of a 2-chunk affine chain
        # differ in float32 even for a 1x1 state, so no reassociating scan can be
        # bit-identical to the sequential chain unless the arithmetic is exact.
        rng = np.random.default_rng(3)
        n_bad = 0
        for trial in range(2000):
            s0 = F32(rng.standard_normal())
            A1, A2 = (F32(rng.standard_normal()) for _ in range(2))
            B1, B2 = (F32(rng.standard_normal()) for _ in range(2))
            seq = F32(F32(F32(s0 * A1) + B1) * A2 + B2)
            par = F32(F32(s0 * F32(A1 * A2)) + F32(F32(B1 * A2) + B2))
            if seq.view(np.uint32) != par.view(np.uint32):
                n_bad += 1
        out["assoc"] = dict(trials=2000, mismatching=n_bad)

    if a.cmd in ("cost", "all"):
        out["cost"] = cost_model()

    json.dump(out, sys.stdout, indent=1, default=str)
    print()


if __name__ == "__main__":
    main()
