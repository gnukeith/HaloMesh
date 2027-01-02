#!/usr/bin/env python3
"""Independent D233 oracle: explicit schedule table + a154-style V sampler formulas.
usage: python3 -B oracle.py out.txt
"""
import ctypes, math, re, sys
from struct import pack, unpack

G = 0x9e3779b97f4a7c15
MASK = (1 << 64) - 1
STRIDE = 0x517cc1b727220a95
N = 129280
SEED = 7
logf = ctypes.CDLL(None).logf
logf.restype = ctypes.c_float
logf.argtypes = [ctypes.c_float]


def f(x):
    return unpack('f', pack('f', x))[0]


def final(x):
    x &= MASK
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & MASK
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & MASK
    return x ^ (x >> 31)


def mix(x):
    return final(x + G)


def base_ctr(step, seq, emit):
    base = mix(SEED ^ ((step * G) & MASK) ^ (seq << 32) ^ emit)
    return base, base ^ ((emit * STRIDE) & MASK)


def fkey_word(step, seq, emit):
    key = mix(mix(SEED ^ step) ^ (seq << 32) ^ emit) or G
    return key, mix(key)


def gumbel(step, seq, emit, row):
    base, ctr = base_ctr(step, seq, emit)
    best, bt, wh = -1e30, None, 0
    inv = 1.0
    # only t=0,1 can win: tail -1000+noise is <-900, max noise < 64
    for t in (0, 1):
        h = mix(SEED ^ ((ctr * G) & MASK) ^ t)
        up = h >> 63
        tail = f((float((~h & MASK) if up else h) + 0.5) * 2.0 ** -64)
        if not up:
            g = -logf(-logf(tail))
        else:
            u = f(1.0 - tail)
            g = -logf(tail if u == 1.0 else f(-logf(u) * f(tail / f(1.0 - u))))
        s = f(f(row[t]) * f(1.0 / max(1.0, 1e-5)) + g)
        if s > best or (s == best and (bt is None or t < bt)):
            best, bt, wh = s, t, h
    return bt, base, ctr, wh


def filtered(step, seq, emit, temp, k, p, row):
    base, ctr = base_ctr(step, seq, emit)
    key, word = fkey_word(step, seq, emit)
    inv = 1.0 / max(f(temp), f(1e-5))
    vals = [f(row[t]) * inv for t in (0, 1)]
    mx = max(vals)
    w = [math.exp(v - mx) for v in vals]
    order = sorted((0, 1), key=lambda t: (-f(row[t]), t))
    if k:
        order = order[:k]
    else:
        order = order[:N]
    total = 0.0
    for t in order:
        total += w[t]
    if 0 < p < 1:
        need = f(p) * total
        cum = 0.0
        end = len(order)
        for i, t in enumerate(order, 1):
            cum += w[t]
            if cum >= need:
                end = i
                break
        order = order[:end]
        total = 0.0
        for t in order:
            total += w[t]
    u = ((word >> 11) / 2.0 ** 53) * total
    acc = 0.0
    for t in order:
        acc += w[t]
        if u < acc:
            return t, base, ctr, key, word
    return order[-1], base, ctr, key, word


def row(tok_mode):
    # 0 tie, 1 force1, 2 force0
    if tok_mode == 1:
        return {0: (100.0 if tok_mode == 2 else 0.0), 1: 100.0 if tok_mode == 1 else 0.0}
    if tok_mode == 2:
        return {0: 100.0, 1: 0.0}
    return {0: 0.0, 1: 0.0}


def expected():
    ev = {}
    def put(sc, seq, role, step, slots, rows, rowhint=None, tok_mode=0):
        ev[(sc, seq, role)] = (step, 1 if role == 'decode1' else 0, slots, rows, tok_mode, rowhint)
    for i in range(1, 9):
        put('serial', i, 'final', 100, 1, 1, 'r0/1')
        put('serial', i, 'decode1', 101, 1, 1, 'r0/1')
    put('h_orig', 1, 'final', 100, 1, 1, 'r0/1')
    put('h_orig', 1, 'decode1', 101, 1, 1, 'r0/1')
    put('h_mb7', 1, 'final', 107, 1, 1, 'r0/1')
    put('h_mb7', 1, 'decode1', 108, 8, 1, 'r0/1')
    for i in range(1, 9):
        put('mb8', i, 'final', 792 + i, 1, 1, 'r0/1')
        put('mb8', i, 'decode1', 801, 8, 8)
    put('mb8_late400', 1, 'final', 401, 1, 1, 'r0/1')
    put('mb8_late400', 1, 'decode1', 402, 6, 1, 'r0/1')
    put('mb8_late400', 9, 'final', 403, 2, 2, 'r0/2')
    put('mb8_late400', 9, 'decode1', 404, 2, 2)
    put('mb8_eos1', 1, 'final', 793, 1, 1, 'r0/1', 1)
    for i in range(2, 9):
        put('mb8_eos1', i, 'final', 792 + i, 2 if i == 2 else 1, 1, 'r0/1', 2)
        put('mb8_eos1', i, 'decode1', 801, 7, 7, None, 2)
    put('mb8_eos7', 7, 'final', 799, 1, 1, 'r0/1', 1)
    put('mb8_eos7', 8, 'final', 800, 2, 1, 'r0/1', 2)
    for i in [1, 2, 3, 4, 5, 6]:
        put('mb8_eos7', i, 'final', 792 + i, 1, 1, 'r0/1', 2)
    for i in [1, 2, 3, 4, 5, 6, 8]:
        put('mb8_eos7', i, 'decode1', 801, 7, 7, None, 2)
    for i in range(1, 9):
        put('mb8_eos0', i, 'final', 792 + i, 1, 1, 'r0/1', 2)
        put('mb8_eos0', i, 'decode1', 801, 8, 8, None, 2)
    for i in range(1, 9):
        put('mb8_eos_decode1', i, 'final', 792 + i, 1, 1, 'r0/1', 2)
        put('mb8_eos_decode1', i, 'decode1', 801, 8, 8, None, 1 if i == 1 else 2)
    finals = {1: 844, 3: 845, 4: 846, 5: 847, 6: 848, 7: 849, 8: 850, 9: 851}
    for i, st in finals.items():
        put('mb8_cancel150', i, 'final', st, 1, 1, 'r0/1', 0)
        put('mb8_cancel150', i, 'decode1', 852, 8, 8, None, 0)
    put('mb8_cancel_held793', 1, 'final', 793, 1, 1, 'r0/1', 0)
    for i in range(2, 9):
        put('mb8_cancel_held793', i, 'final', 792 + i, 2 if i == 2 else 1, 1, 'r0/1', 0)
        put('mb8_cancel_held793', i, 'decode1', 801, 7, 7, None, 0)
    return ev


EV_RE = re.compile(
    r'^EV (\S+) (\S+) seq=(\d+) step=(\d+) emit=(\d+) off=(\d+) slots=(\d+) rows=(\d+) row=(\S+) '
    r'base=([0-9a-f]{16}) ctr=([0-9a-f]{16}) fkey=([0-9a-f]{16}) fword=([0-9a-f]{16}) '
    r'g=(\d+)\(gh=([0-9a-f]{16})\) k2=(\d+) p90=(\d+) gr=(\d+)$')


def main(path):
    exp = expected()
    got = {}
    scen = {}
    with open(path) as fh:
        lines = fh.read().splitlines()
    for line in lines:
        if line.startswith('SCEN '):
            toks = line.split()
            name = toks[1]
            d = {}
            for t in toks[2:]:
                if '=' in t:
                    k, v = t.split('=', 1)
                    d[k] = v
            scen[name] = d
        m = EV_RE.match(line)
        if not m:
            continue
        (sc, role, seq, step, emit, off, slots, rows, rowdesc, base, ctr, fkey, fword,
         g, gh, k2, p90, gr) = m.groups()
        k = (sc, int(seq), role)
        assert k not in got, f'dup {k}'
        got[k] = (int(step), int(emit), int(off), int(slots), int(rows), rowdesc,
                  int(base, 16), int(ctr, 16), int(fkey, 16), int(fword, 16),
                  int(g), int(gh, 16), int(k2), int(p90), int(gr))
    assert set(got) == set(exp), (set(got) ^ set(exp))
    for k, e in exp.items():
        sc, seq, role = k
        step, emit, slots, rows, tok_mode, hint = e
        g = got[k]
        exp_off = 1024 if sc == 'mb8_late400' and seq == 9 else 409600
        assert (g[0], g[1], g[2]) == (step, emit, exp_off), (k, g[:3], e)
        assert (g[3], g[4]) == (slots, rows), (k, g[3:5], e)
        if hint and role == 'final':
            assert g[5] == hint, (k, g[5], hint)
        r = row(tok_mode)
        gt, gb, gc, gh = gumbel(step, seq, emit, r)
        kt, kb, kc, kf, kw = filtered(step, seq, emit, 0.75, 2, 1.0, r)
        pt, pb, pc, pf, pw = filtered(step, seq, emit, 0.75, 0, 0.9, r)
        gr = 0 if r[0] >= r[1] else 1
        assert (gb, gc) == (g[6], g[7]), (k, 'base/ctr')
        assert (kf, kw) == (g[8], g[9]), (k, 'fkey/fword')
        assert (gt, gh) == (g[10], g[11]), (k, 'gumbel')
        assert (gt, kt, pt, gr) == (g[10], g[12], g[13], g[14]), (k, 'tokens', (gt, kt, pt, gr), g[10:])
    # Scenario totals and absence of keys for refused requests.
    want = {
        'serial': None,
        'h_orig': (8292, 100, 8191, 0, 7, 0),
        'h_mb7': (8299, 107, 8191, 0, 7, 28672),
        'mb8': (8992, 800, 8191, 0, 0, 0),
        'mb8_late400': (8593, 401, 8189, 2, 7, 1232896),
        'mb8_eos1': (8992, 800, 8191, 0, 0, 0),
        'mb8_eos7': (8992, 800, 8191, 0, 0, 0),
        'mb8_eos0': (8992, 800, 8191, 0, 0, 0),
        'mb8_eos_decode1': (8992, 800, 8191, 0, 0, 0),
        'mb8_cancel150': (9043, 851, 8191, 0, 0, 0),
        'mb8_cancel_held793': (8992, 800, 8191, 0, 0, 0),
    }
    for name, w in want.items():
        d = scen[name]
        if w is not None:
            gotv = tuple(int(d[x]) for x in ('calls', 'pure', 'decode', 'mixed', 'refusals', 'rows_refused'))
            assert gotv == w, (name, gotv, w)
    assert scen['serial']['calls'] == '101_per_request'
    for seq in range(2, 9):
        assert ('h_orig', seq, 'final') not in got and ('h_mb7', seq, 'final') not in got
        assert ('mb8_late400', seq, 'final') not in got
    assert ('mb8_cancel150', 2, 'final') not in got
    assert ('mb8_eos1', 1, 'decode1') not in got
    assert ('mb8_eos7', 7, 'decode1') not in got
    assert ('mb8_cancel_held793', 1, 'decode1') not in got
    print(f'ORACLE OK scenarios={len(scen)} events={len(got)}')
    # witness summary
    for sc in ['h_mb7', 'mb8', 'mb8_late400', 'mb8_cancel150']:
        for role in ('final', 'decode1'):
            a = got[('serial', 1, role)]
            b = got[(sc, 1, role)]
            print(f'first_diff {sc}/{role}/seq1 step {a[0]}->{b[0]} base {a[6]:016x}->{b[6]:016x} '
                  f'ctr {a[7]:016x}->{b[7]:016x} fkey {a[8]:016x}->{b[8]:016x} '
                  f'word {a[9]:016x}->{b[9]:016x} tok g={a[10]}/{b[10]} k2={a[12]}/{b[12]} p90={a[13]}/{b[13]} gr={a[14]}/{b[14]}')


if __name__ == '__main__':
    main(sys.argv[1])
