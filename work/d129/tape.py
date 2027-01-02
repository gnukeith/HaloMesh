"""D129: production random-tape indexing for one reject among seven successes.

Independent derivation from V (../reference-v8/kernels runtime/src):
  forward.cpp:496-501  mix64 adds G before splitmix core (verification domain)
  forward.cpp:503-506  filtered_rng (sample_row filtered path; not modeled)
  forward.cpp:550-579  sample_row (gumbel / filtered / generic single-row)
  forward.cpp:2493-2495 sharded lossless verify Rng key (same as dense)
  forward.cpp:3139-3141 dense lossless verify Rng key
  spec.cpp:12-19       mix64 without initial +G (proposal domain)
  spec.cpp:129-130     sharded DFly draft Rng key (same as dense)
  spec.cpp:930-931     dense DFly draft Rng key
  math.cpp:191-199     Rng::next / uniform01 (state += G; splitmix core)
  math.cpp:674-687     sample_distribution cumulative scan
  runtime_internal.hpp:375-381 Rng seed==0 fallback to G
Inputs fixture/claim: compare-v1/a111 (read-only). No a111 code imported.
"""
from fractions import Fraction
from itertools import product
from os import sched_getaffinity

assert __debug__ and sched_getaffinity(0) == {5}

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1
G = 0x9E3779B97F4A7C15
M1 = 0xBF58476D1CE4E5B9
M2 = 0x94D049BB133111EB
DOMAIN = 0xD1B54A32D192ED03

SEED = 77
LANES = 8
HORIZON = 10
POS0 = 409599
W = 128
FAULT_LANE = 0
FAULT_J = 2          # one-based draft position of the reject
FAULT_ROW = FAULT_J - 1
INITIAL_EMITTED = 1
STEP0 = 101


# ---------------------------------------------------------------- production RNG
def core_splitmix(z):
    z &= MASK64
    z = ((z ^ (z >> 30)) * M1) & MASK64
    z = ((z ^ (z >> 27)) * M2) & MASK64
    return (z ^ (z >> 31)) & MASK64


def mix64_forward(x):                       # forward.cpp:496-501
    return core_splitmix((x + G) & MASK64)


def mix64_spec(x):                          # spec.cpp:12-19 (no +G)
    return core_splitmix(x)


class Rng:                                  # runtime_internal.hpp:375-381
    __slots__ = ("state",)

    def __init__(self, seed):
        self.state = (seed & MASK64) if seed != 0 else G

    def next(self):                         # math.cpp:191-196
        self.state = (self.state + G) & MASK64
        return core_splitmix(self.state)

    def uniform01(self):                    # math.cpp:197-199
        return (self.next() >> 11) * (2.0 ** -53)


def verify_state(seed, step_id, seq_id, emitted, r):
    # forward.cpp:3139-3141 and 2493-2495.
    # uint64_t(s->emitted + r) wraps the uint32 addition first; fixture values small.
    emit_index = (emitted + r) & MASK32
    x = ((seed & MASK64) ^ ((step_id * G) & MASK64) ^
         ((seq_id & MASK32) << 32) ^ emit_index ^ DOMAIN)
    return mix64_forward(x)


def propose_state(seed, step_id, seq_id, emitted, depth):
    # spec.cpp:930-931 and 129-130; uint32 arithmetic on emitted*131+1000+depth.
    y = ((seed & MASK64) ^ ((step_id * G) & MASK64) ^
         ((seq_id & MASK32) << 32) ^
         ((emitted * 131 + 1000 + depth) & MASK32))
    return mix64_spec(y)


def filtered_state(seed, step_id, seq_id, position):
    # forward.cpp:503-506 (sample_row filtered path, NOT a111's vkey domain).
    inner = mix64_forward((seed ^ step_id) & MASK64)
    return mix64_forward(inner ^ ((seq_id & MASK32) << 32) ^ (position & MASK64))


def gumbel_seed_counter(seed, step_id, seq_id, emit_index):
    # forward.cpp:554-566; kernel k_logits_gumbel mixes rank and token itself.
    seed_state = mix64_forward(((seed & MASK64) ^ ((step_id * G) & MASK64) ^
                                ((seq_id & MASK32) << 32) ^ (emit_index & MASK32)))
    counter = seed_state ^ ((emit_index * 0x517CC1B727220A95) & MASK64)
    return seed_state, counter


# ---------------------------------------------------------------- a111 formulas
def a111_mix(x):
    x &= MASK64
    x = ((x ^ (x >> 30)) * M1) & MASK64
    x = ((x ^ (x >> 27)) * M2) & MASK64
    return (x ^ (x >> 31)) & MASK64


def a111_uniform(key, n=1):
    return (a111_mix((key or G) + n * G) >> 11) * 2.0 ** -53


def a111_vkey(seq, step, emitted):
    return a111_mix((77 ^ (step * G & MASK64) ^ seq << 32 ^ emitted ^ DOMAIN) + G)


def a111_qkey(seq, step, emitted, j):
    return a111_mix(77 ^ (step * G & MASK64) ^ seq << 32 ^
                    ((emitted * 131 + 1000 + j) & 0xFFFFFFFF))


# ---------------------------------------------------------------- fixture law
def law(t, p, prior, bad=False):
    # a111/recovery.py:58-60, exact dyadic 3/4 + 1/4 support.
    a = 10 + ((t * 13 + p * 17 + prior * 7) % 510) * 4 + 2 * int(bad)
    return ((a, 0.75), (a + 1, 0.25))


def q_half(t, p, prior, bad=False):
    # host-assumption probe: q != p with overlapping support, still exact target law.
    a = 10 + ((t * 13 + p * 17 + prior * 7) % 510) * 4
    return ((a, 0.5), (a + 1, 0.5))


def sample_distribution(dist, u):
    # math.cpp:674-687 cumulative scan.
    total = 0.0
    for _, w in dist:
        total += w
    if not (total > 0.0):
        return 0
    x = u * total
    acc = 0.0
    last = 0
    for tok, w in dist:
        if w > 0.0:
            last = tok
        acc += w
        if x < acc:
            return tok
    return last


def residual_dist(p, q):
    qd = dict(q)
    return tuple((tok, w - qd.get(tok, 0.0))
                 for tok, w in p if w - qd.get(tok, 0.0) > 0.0)


def check_target_law():
    # Exact finite-support identity: sum_d q(d) min(1,p(d)/q(d))
    # + residual normalized on rejection = p. 81 dyadic (p,q) pairs.
    tests = 0
    for p0, q0 in product(range(9), repeat=2):
        p = ((0, Fraction(p0, 8)), (1, Fraction(8 - p0, 8)))
        q = ((0, Fraction(q0, 8)), (1, Fraction(8 - q0, 8)))
        rem = [(t, max(Fraction(0), w - dict(q)[t])) for t, w in p]
        z = sum(w for _, w in rem)
        got = [Fraction(0), Fraction(0)]
        for d, wq in q:
            if wq == 0:
                continue
            pd = p[d][1]
            acc = min(Fraction(1), pd / wq)
            got[d] += wq * acc
            if acc < 1:
                assert z > 0
                for t, wr in rem:
                    got[t] += wq * (1 - acc) * wr / z
        assert got == [p[0][1], p[1][1]]
        tests += 1
    return tests


# ---------------------------------------------------------------- lane / schedule
class Lane:
    __slots__ = ("seq", "pos", "emitted", "history")

    def __init__(self, seq, initial_emitted=INITIAL_EMITTED):
        self.seq = seq
        self.pos = POS0
        self.emitted = initial_emitted
        # a111 initial history: rows at pos-W..pos-1 plus anchor seq+7.
        self.history = [1 + (p + seq) % 997 for p in range(POS0 - W, POS0)] + [seq + 7]


def key_pair(mode, seed, vstep, pstep, seq, slot, emitted, r, depth):
    vseq = slot if mode == "slot_id" else seq
    pseq = slot if mode == "slot_id" else seq
    if mode == "verify_spec_mix":
        emit_index = (emitted + r) & MASK32
        x = ((seed & MASK64) ^ ((vstep * G) & MASK64) ^
             ((vseq & MASK32) << 32) ^ emit_index ^ DOMAIN)
        vstate = mix64_spec(x)
    elif mode == "verify_no_domain":
        emit_index = (emitted + r) & MASK32
        x = ((seed & MASK64) ^ ((vstep * G) & MASK64) ^
             ((vseq & MASK32) << 32) ^ emit_index)
        vstate = mix64_forward(x)
    elif mode == "verify_no_row":
        vstate = verify_state(seed, vstep, vseq, emitted, 0)
    else:
        vstate = verify_state(seed, vstep, vseq, emitted, r)
    d = depth - 1 if mode == "proposal_0based" else depth
    pstate = propose_state(seed, pstep, pseq, emitted, d)
    return vstate, pstate


def make_offers(lane, k, step_id, mode, slot, seed):
    pstep = step_id if mode == "proposal_step_same" else step_id - 1
    offers = []
    anchor = lane.history[-1]
    prior = lane.history[-2]
    t = anchor
    for j in range(1, k + 1):
        q = law(t, lane.pos + j - 1, prior)
        _, pstate = key_pair(mode, seed, step_id, pstep, lane.seq, slot,
                             lane.emitted, 0, j)
        rng = Rng(pstate)
        u = rng.uniform01()
        tok = sample_distribution(q, u)
        offers.append({"token": tok, "q": q, "j": j, "pstep": pstep,
                       "pemitted": lane.emitted, "pstate": pstate, "u": u})
        prior = t
        t = tok
    return offers


def verify_lane(lane, offers, step_id, bad_row, mode, slot, seed):
    k = len(offers)
    T = [lane.history[-1]] + [o["token"] for o in offers]
    out = []
    tape = []
    for r in range(k + 1):
        prior = lane.history[-2] if r == 0 else T[r - 1]
        pdist = law(T[r], lane.pos + r, prior, r == bad_row)
        vstate, _ = key_pair(mode, seed, step_id, step_id, lane.seq, slot,
                             lane.emitted, r, 1)
        rng = Rng(vstate)
        u1 = rng.uniform01()
        emit_index = (lane.emitted + r) & MASK32
        entry = {"pass": None, "step_id": step_id, "emitted": lane.emitted,
                 "r": r, "emit_index": emit_index, "vkey": vstate, "u1": u1,
                 "row_token": T[r], "pos": lane.pos + r, "prior": prior}
        if r < k:
            o = offers[r]
            d = o["token"]
            q = o["q"]
            qd = dict(q).get(d, 0.0)
            pd = dict(pdist).get(d, 0.0)
            entry.update(role="draft", draft=d, q=q, pdist=pdist,
                         proposal_key=o["pstate"], depth=o["j"],
                         proposal_step=o["pstep"], proposal_emitted=o["pemitted"],
                         proposal_u=o["u"])
            if u1 * qd < pd:
                entry.update(token=d, accepted=True, draws=1, u2=None)
                out.append(d)
                tape.append(entry)
                continue
            res = residual_dist(pdist, q)
            u2 = rng.uniform01()
            tok = sample_distribution(res, u2)
            entry.update(token=tok, accepted=False, draws=2, u2=u2, residual=res)
            out.append(tok)
            tape.append(entry)
            break
        entry.update(role="bonus", token=None, accepted=False, draws=1, u2=None)
        tok = sample_distribution(pdist, u1)
        entry.update(token=tok, pdist=pdist)
        out.append(tok)
        tape.append(entry)
        break
    return out, tape


def run_schedule(arm, mode="production", seed=SEED, step0=STEP0,
                 initial_emitted=INITIAL_EMITTED, slot_order=None):
    lanes = [Lane(i + 1, initial_emitted) for i in range(LANES)]
    done = [0] * LANES
    passes = []
    pidx = 0
    while min(done) < HORIZON:
        step_id = step0 + pidx
        live = [i for i in range(LANES) if done[i] < HORIZON]
        widths = {}
        for i in live:
            left = HORIZON - done[i]
            if arm == "K3":
                k = min(3, left - 1)
            elif arm == "recover":
                k = min(3 + (max(done) - done[i]), 5, left - 1)
            else:
                raise ValueError(arm)
            assert 0 <= k <= 5
            widths[i] = k
        order = list(live) if slot_order is None else slot_order(list(live))
        assert sorted(order) == sorted(live)
        slot_of = {i: pos for pos, i in enumerate(order)}
        rows_total = sum(widths[i] + 1 for i in live)
        # valid_spec_batch / DFly bounds from runtime_internal.hpp:110,123-124,750.
        assert len(live) == 8 and 2 <= len(live) <= 8
        assert 0 < rows_total <= 576
        assert all(0 <= widths[i] <= 5 and widths[i] + 1 <= 513 for i in live)
        assert step_id == step0 + pidx
        offers = {i: make_offers(lanes[i], widths[i], step_id, mode, slot_of[i],
                                 seed) for i in live}
        results = {}
        tapes = {}
        for i in order:
            bad_row = FAULT_ROW if (pidx == 0 and i == FAULT_LANE) else None
            out, tape = verify_lane(lanes[i], offers[i], step_id, bad_row,
                                    mode, slot_of[i], seed)
            expected = (bad_row + 1) if bad_row is not None else widths[i] + 1
            assert len(out) == expected, (arm, pidx, i, len(out), expected)
            results[i] = out
            tapes[i] = tape
        for i in live:
            out = results[i]
            lanes[i].history.extend(out)
            lanes[i].emitted += len(out)
            lanes[i].pos += len(out)
            done[i] += len(out)
        passes.append({"step_id": step_id, "widths": widths, "order": order,
                       "rows": rows_total, "outputs": results, "tapes": tapes})
        pidx += 1
        assert pidx < HORIZON
    assert done == [HORIZON] * LANES
    assert len(passes) == 3
    return lanes, passes


def first_diff(a, b):
    diffs = [i + 1 for i in range(min(len(a), len(b))) if a[i] != b[i]]
    return diffs[0] if diffs else None


def lane_tape(passes, lane):
    return tuple(e for p in passes for e in p["tapes"][lane])


def tape_for_output(passes, lane, emit_index):
    for p in passes:
        for entry in p["tapes"][lane]:
            if entry["emit_index"] == emit_index:
                return entry
    raise KeyError(emit_index)


def main():
    print("D129 production random-tape indexing, affinity", sorted(sched_getaffinity(0)))

    # 1. Production key equations vs a111 host equations and ID roles.
    vchecks = 0
    pchecks = 0
    for step in (0, 1, 2, 100, 101, 102, 103, 0xFFFFFFFF):
        for seq in (0, 1, 2, 7, 8, 0xFFFFFFFF):
            for emitted in (0, 1, 2, 3, 5, 6, 409600, 0xFFFFFFFE):
                for r in (0, 1, 3, 5, 512):
                    state = verify_state(SEED, step, seq, emitted, r)
                    # a111 used emitted+r directly; compare in the non-wrapping range.
                    if emitted + r <= MASK32:
                        assert state == a111_vkey(seq, step, emitted + r)
                        rng = Rng(state)
                        assert rng.uniform01() == a111_uniform(state, 1)
                        rng2 = Rng(state)
                        rng2.uniform01()
                        assert rng2.uniform01() == a111_uniform(state, 2)
                        vchecks += 1
                for depth in (1, 2, 3, 4, 5, 512):
                    pstate = propose_state(SEED, step, seq, emitted, depth)
                    assert pstate == a111_qkey(seq, step, emitted, depth)
                    rng = Rng(pstate)
                    assert rng.uniform01() == a111_uniform(pstate, 1)
                    pchecks += 1
    assert Rng(0).uniform01() == a111_uniform(0, 1)
    rng = Rng(0)
    rng.uniform01()
    assert rng.uniform01() == a111_uniform(0, 2)
    print("a111_vkey matches production verify_state", vchecks,
          "tuples; a111_qkey matches production propose_state", pchecks, "tuples")
    assert verify_state(SEED, 102, 1, 3, 3) != filtered_state(SEED, 102, 1, 6)
    gs, gc = gumbel_seed_counter(SEED, 102, 1, 6)
    assert (gs, gc) != (verify_state(SEED, 102, 1, 3, 3), 0)
    print("key domains distinct: verify/domain=0x%016x filtered=0x%016x gumbel_state=0x%016x" %
          (verify_state(SEED, 102, 1, 3, 3), filtered_state(SEED, 102, 1, 6), gs))
    print("gumbel kernel key is splitmix(seed ^ counter*G ^ rank<<48 ^ r<<32 ^ token)")

    # 2. Exact target-law identity.
    law_checks = check_target_law()
    print("exact dyadic target-law mass checks", law_checks)

    # 3. Execute one reject among seven successes under K3 and recovery.
    k3, p3 = run_schedule("K3")
    rec, pr = run_schedule("recover")
    print("K3 widths per pass", [ [p["widths"][i] for i in range(LANES)] for p in p3 ],
          "rows", [p["rows"] for p in p3])
    print("recover widths per pass", [ [p["widths"][i] for i in range(LANES)] for p in pr ],
          "rows", [p["rows"] for p in pr])
    out_k3 = k3[FAULT_LANE].history[-HORIZON:]
    out_rec = rec[FAULT_LANE].history[-HORIZON:]
    peers_same = True
    for i in range(1, LANES):
        if k3[i].history[-HORIZON:] != rec[i].history[-HORIZON:]:
            peers_same = False
        for a, b in zip(p3, pr):
            if a["tapes"][i] != b["tapes"][i]:
                peers_same = False
    d0 = first_diff(out_k3, out_rec)
    print("lane0 K3 outputs", out_k3)
    print("lane0 recover outputs", out_rec)
    print("seven peers histories and tapes equal across schedules", peers_same)
    print("lane0 first unequal output", d0, "a111_claim 6",
          "REPRODUCED" if d0 == 6 else "REFUTED")
    prefix_same = out_k3[:5] == out_rec[:5]
    print("unchanged prefix outputs 1..5 equal", prefix_same)

    # 4. Inspect output 6 (emit index 6; history index 5).
    e6_k3 = tape_for_output(p3, FAULT_LANE, 6)
    e6_rec = tape_for_output(pr, FAULT_LANE, 6)
    print("output6 K3 role", e6_k3["role"], "step", e6_k3["step_id"],
          "emitted_before", e6_k3["emitted"], "r", e6_k3["r"],
          "vkey 0x%016x" % e6_k3["vkey"], "u1 0x%013x" % int(e6_k3["u1"] * 2**53),
          "token", e6_k3["token"], "pdist", e6_k3["pdist"])
    print("output6 recover role", e6_rec["role"], "step", e6_rec["step_id"],
          "emitted_before", e6_rec["emitted"], "r", e6_rec["r"],
          "vkey 0x%016x" % e6_rec["vkey"], "u1 0x%013x" % int(e6_rec["u1"] * 2**53),
          "accepted", e6_rec["accepted"], "token", e6_rec["token"])
    print("output6 recover draft", e6_rec["draft"], "depth", e6_rec["depth"],
          "proposal_step", e6_rec["proposal_step"],
          "proposal_emitted", e6_rec["proposal_emitted"],
          "proposal_key 0x%016x" % e6_rec["proposal_key"],
          "proposal_u 0x%013x" % int(e6_rec["proposal_u"] * 2**53))
    assert e6_k3["vkey"] == e6_rec["vkey"]
    assert e6_k3["pdist"] == e6_rec["pdist"]
    assert e6_k3["role"] == "bonus" and e6_rec["role"] == "draft"
    assert e6_rec["proposal_key"] == propose_state(SEED, 101, 1, 3, 4)
    assert e6_rec["proposal_key"] != e6_rec["vkey"]
    print("output6 target law identical K3/recover:",
          e6_k3["pdist"], e6_rec["pdist"],
          "keys/proposal roles differ -> seed replay only")

    # 5. Negative control with unchanged counters: slot/packing permutation.
    def reverse_order(live):
        return list(reversed(live))

    def rotate_order(live):
        return live[1:] + live[:1]

    k3_rev, p3_rev = run_schedule("K3", slot_order=reverse_order)
    rec_rot, pr_rot = run_schedule("recover", slot_order=rotate_order)
    pack_k3 = (all(k3_rev[i].history[-HORIZON:] == k3[i].history[-HORIZON:]
                   for i in range(LANES)) and
               all(a["tapes"][i] == b["tapes"][i] for a, b in zip(p3, p3_rev)
                   for i in range(LANES)))
    pack_rec = (all(rec_rot[i].history[-HORIZON:] == rec[i].history[-HORIZON:]
                    for i in range(LANES)) and
                all(a["tapes"][i] == b["tapes"][i] for a, b in zip(pr, pr_rot)
                    for i in range(LANES)))
    print("negative control unchanged counters packing permutation:",
          "K3 same", pack_k3, "recover same", pack_rec,
          "lane0 first diff still", first_diff(k3_rev[0].history[-HORIZON:],
                                               rec_rot[0].history[-HORIZON:]))

    # 6. Wrong-ID discrimination.
    k3_repeat, p3_repeat = run_schedule("K3")
    repeat_same = (all(k3_repeat[i].history == k3[i].history for i in range(LANES)) and
                   all(lane_tape(p3_repeat, i) == lane_tape(p3, i)
                       for i in range(LANES)))
    print("determinism control repeated K3 identical:", repeat_same)
    slot_k3, _ = run_schedule("K3", mode="slot_id", slot_order=reverse_order)
    slot_changed = slot_k3[0].history[-HORIZON:] != out_k3
    print("wrong-ID slot_index instead of seq_id changes output under packing:",
          slot_changed, "(packing invariant with production seq_id:", pack_k3, ")")
    wrong_cases = [
        ("verify_no_row", "verify_no_row"),
        ("verify_spec_mix", "verify_spec_mix"),
        ("verify_no_domain", "verify_no_domain"),
        ("proposal_0based", "proposal_0based"),
        ("proposal_step_same", "proposal_step_same"),
    ]
    for label, mode in wrong_cases:
        lx, _ = run_schedule("K3", mode=mode)
        changed = lx[FAULT_LANE].history[-HORIZON:] != out_k3
        dx = first_diff(lx[FAULT_LANE].history[-HORIZON:],
                        run_schedule("recover", mode=mode)[0][FAULT_LANE].history[-HORIZON:])
        print("wrong-ID", label, "changes K3 outputs", changed,
              "cross-schedule first diff", dx)

    # 7. Host-assumption probes.
    # q != p at output 6: same prefix state (d1..d3, prior, pdist), same verify key.
    p0 = law(e6_rec["row_token"], e6_rec["pos"], e6_rec["prior"])
    q0 = q_half(e6_rec["row_token"], e6_rec["pos"], e6_rec["prior"])
    prng = Rng(e6_rec["proposal_key"])
    u_prop = prng.uniform01()
    d_q = sample_distribution(q0, u_prop)
    qd = dict(q0)[d_q]
    pd = dict(p0).get(d_q, 0.0)
    vrng = Rng(e6_rec["vkey"])
    u1 = vrng.uniform01()
    if u1 * qd < pd:
        q_token, q_acc, q_draws = d_q, True, 1
    else:
        q_token = sample_distribution(residual_dist(p0, q0), vrng.uniform01())
        q_acc, q_draws = False, 2
    # exact output law under offer law q0 (2-token support) equals p0.
    qmap = {t: Fraction(w) for t, w in q0}
    pmap = {t: Fraction(w) for t, w in p0}
    exact = {t: Fraction(0) for t in pmap}
    for t, wq in q0:
        wq = Fraction(wq)
        acc = min(Fraction(1), pmap[t] / wq) if wq else Fraction(0)
        exact[t] += wq * acc
        if acc < 1:
            rem = [(u, max(Fraction(0), pmap[u] - qmap[u])) for u in pmap]
            z = sum(w for _, w in rem)
            for u, wr in rem:
                if wr:
                    exact[u] += wq * (1 - acc) * wr / z
    assert exact == pmap
    print("host q!=p probe q=(1/2,1/2): draft", d_q, "u*qd<pd ->", q_acc,
          "draws", q_draws, "token", q_token, "K3 bonus token", e6_k3["token"],
          "exact output law equals p", exact == pmap, exact)
    st_lanes, _ = run_schedule("K3", step0=STEP0 + 1)
    print("host step_id shift +1 changes K3 tape",
          st_lanes[FAULT_LANE].history[-HORIZON:] != out_k3)
    em_lanes, _ = run_schedule("K3", initial_emitted=INITIAL_EMITTED + 1)
    print("host initial emitted+1 changes K3 tape",
          em_lanes[FAULT_LANE].history[-HORIZON:] != out_k3)
    alt_lanes, alt_p3 = run_schedule("K3", seed=SEED + 1)
    alt_rec, alt_pr = run_schedule("recover", seed=SEED + 1)
    print("alternate seed 78 first output diff",
          first_diff(alt_lanes[FAULT_LANE].history[-HORIZON:],
                     alt_rec[FAULT_LANE].history[-HORIZON:]),
          "lane0 tapes differ",
          lane_tape(alt_p3, FAULT_LANE) != lane_tape(alt_pr, FAULT_LANE))

    # 8. Minimal rules the coordinator can lift as a test.
    print("MINIMAL RULES")
    print("verify key = mix64_forward(seed ^ step_id*G ^ seq_id<<32 ^ ((emitted+r)&0xffffffff) ^ 0x%016x)" % DOMAIN)
    print("propose key = mix64_spec(seed ^ prev_step_id*G ^ seq_id<<32 ^ ((emitted*131+1000+j)&0xffffffff))")
    print("Rng: state=seed or G if zero; each draw state+=G then splitmix; uniform=(next>>11)*2^-53")
    print("row r: r+1<count => draft accept if u*q[d]<p[d], else residual with next draw; last row bonus from p")
    print("proposal at end of step S-1 uses step=S-1 and post-emit emitted; verification at step S uses emitted+r")
    print("count==1 (k=0) production verification uses sample_row (filtered/gumbel), not DOMAIN; excluded here")
    print("slot order/packing is not in any key; seq_id, step_id, emitted, r, depth are")


if __name__ == "__main__":
    main()
