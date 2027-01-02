#!/usr/bin/env python3
"""Independent exact-rational checks for D72 (stdlib only, one thread).

Mirrors Lean `AdaptiveSpec.lean` without importing it:
  * kernel identity min(p,q)+(p-q)^+ = p
  * finite (draft,uniform) grid 18 cells
  * 2-step adaptive policy (q switches on censored accept flag)
  * counterexamples: naive residual, u-lookahead, retry-till-accept
  * double-precision drift of runtime-style residual (separation from ideal Q)
"""
from fractions import Fraction as F
import math, random, struct

def f32(x): return struct.unpack("f", struct.pack("f", x))[0]

p3 = [F(1,2), F(1,3), F(1,6)]
q3 = [F(1,3), F(1,3), F(1,3)]

def K(p, q, t):
    return min(p[t], q[t]), max(p[t]-q[t], F(0))

# 1. kernel identity + totals
for t in range(3):
    a, r = K(p3, q3, t)
    assert a + r == p3[t], (t, a, r)
assert [K(p3,q3,t) for t in range(3)] == [(F(1,3),F(1,6)),(F(1,3),F(0)),(F(1,6),F(0))]
assert sum(K(p3,q3,t)[1] for t in range(3)) == F(1,6)
print("PASS kernel p3/q3 accepted=", [K(p3,q3,t)[0] for t in range(3)],
      "reject=", [K(p3,q3,t)[1] for t in range(3)])

# 2. exhaustive 18-cell grid: d~q=1/3, u=k/6, accept iff u < p_d/q_d; residual concentrated on 0
grid = [F(0)]*3
accepted = 0
for d in range(3):
    for k in range(6):
        u = F(k,6)
        if u < p3[d]/q3[d]:
            out = d; accepted += 1
        else:
            out = 0
        grid[out] += F(1,18)
assert grid == p3, grid
print("PASS grid18", [str(x) for x in grid], "accepted_cells=", accepted, "/18")

# 3. accepted-only bias / retry-until-accept
acc = [K(p3,q3,t)[0] for t in range(3)]
S = sum(acc)
retry = [a/S for a in acc]
assert retry == [F(2,5),F(2,5),F(1,5)] and retry != p3
print("PASS retry_accept_law", [str(x) for x in retry], "!= p", [str(x) for x in p3])

# 4. adaptive 2-step: state 0 -> onehot 0, accept -> state1(q3), reject->state0; target const p3
def step_mass(q, t):
    return K(p3, q, t)

def trace2(qs, state0, t0, t1):
    # sum a0,a1 of K(p,q(s),t0,a0)*K(p,q(s'),t1,a1); censored adv = accept ? 1 : 0
    total = F(0)
    for a0 in (False, True):
        a, r = K(p3, qs[state0], t0)
        w0 = a if a0 else r
        s1 = 1 if a0 else 0
        a1b, r1b = K(p3, qs[s1], t1)
        total += w0 * (a1b + r1b)
    return total

onehot0 = [F(1),F(0),F(0)]
qs = [onehot0, q3]
for t0 in range(3):
    for t1 in range(3):
        assert trace2(qs, 0, t0, t1) == p3[t0]*p3[t1]
assert trace2(qs, 0, 0, 2) == F(1,12) and trace2(qs, 0, 0, 0) == F(1,4)
print("PASS adaptive2 all 9 pairs = p3 x p3 (spot 0,2=", trace2(qs,0,0,2), ")")

# 5. counterexamples
p2 = [F(1,2),F(1,2)]
q_d = [F(1),F(0)]  # one-hot 0
Z = sum(K(p2,q_d,t)[1] for t in range(2))
naive = [K(p2,q_d,t)[0] + Z*p2[t] for t in range(2)]
assert Z == F(1,2) and naive == [F(3,4),F(1,4)] and naive != p2
# peek at u in {0,1,2,3}/4: d=0 if u<1/2 else d=1; accept iff u<1/2; reject emits residual other token
peek = [F(0),F(0)]
for k in range(4):
    u = F(k,4)
    d = 0 if u < F(1,2) else 1
    if u < F(1,2): out = d
    else: out = 1-d  # residual p minus d
    peek[out] += F(1,4)
assert peek == [F(1),F(0)] and peek != p2
fixed = [F(0),F(0)]  # fixed d=0 on same u grid
for k in range(4):
    out = 0 if F(k,4) < F(1,2) else 1
    fixed[out] += F(1,4)
assert fixed == p2
print("PASS counterexamples naive=", [str(x) for x in naive], "peek=", [str(x) for x in peek],
      "fixed_control=", [str(x) for x in fixed])

# 6. FP separation: (a) softmax double sum drift from float32 logits;
#    (b) strict threshold u*qd < p differs from exact u < p/q on 1 ulp boundary.
logits = [f32(2.0), f32(1.0), f32(0.0)]
m = max(logits)
e = [math.exp(float(x)-m) for x in logits]
p_fp = [x/sum(e) for x in e]
sum_drift = sum(p_fp) - 1.0
assert sum_drift != 0.0
p_py, qd_py = 0.3, 0.7
u = math.nextafter(p_py/qd_py, 0.0)
div_test = u < p_py/qd_py       # exact-ratio style
mul_test = u*qd_py < p_py       # runtime code style (`u * qd < p`)
assert div_test and not mul_test
print(f"PASS fp-separation softmax_sum-1={sum_drift:.3e} "
      f"u={u!r} div_lt={div_test} mul_lt={mul_test}")
