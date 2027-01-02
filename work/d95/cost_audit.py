"""D95 independent cost audit of cycle/a79/cost.py against reference-v8 call shapes.

Counts per-rank inline payload bytes (P); score.py uses 6*sum(P) aggregate for 3 ranks
all-to-all (3 ranks * 2 peers). Calls = synchronous exchange_inline rounds.
"""
V, W, INLINE = 129280, 43104, 96

# ---- cost.py model reproduced for exact comparison ----
def score(phases):
    assert all(0 < x <= INLINE for x in phases), phases
    return 6 * sum(phases), len(phases)

def a79_model(s, rejects, path="a79"):
    if path == "a77":
        phases = [4*s, 8*s, 8*s, 8*s, 8*s, 12*s] * 3
    else:
        phases = [4*s, 8*s, 12*s] * 3
    for i in range(0, s, 3):
        b = min(3, s - i)
        h = rejects * b
        phases += [28*b, 32*b]
        if path == "owner":
            phases.append(16*b)
        if path == "a77":
            phases += [32*b, 32*b, 8*(h + b)]
        elif h:
            phases += [8*h]
            if path == "owner":
                phases.append(8*b)
        phases += [4*(b + h)]
    return score(phases)

def device_model(s, rejects):
    phases = [8*s, 8*s] * 3
    for i in range(0, s, 2):
        phases.append(44 * min(s - i, 2))
    if rejects:
        phases.append(4*s)
    return score(phases + [4*s])

# ---- source-faithful device call model (one head chunk; h residual streams) ----
def device_actual(s, h):
    calls = 0; P = 0  # per-rank payload byte sum across calls
    # draft: 3 depths x (softmax stats 8s + sharded samples token/logit 8s)
    for _ in range(3):
        assert 8*s <= INLINE
        calls += 2; P += 16*s
    # target stats: rows per stream [12,12,12,8]; pack rows <=96
    needs = []
    for _ in range(s):
        needs += [12, 12, 12, 8]
    cur = 0; k = 0
    for n in needs:
        if cur + n > INLINE:
            calls += 1; P += cur; cur = 0
        cur += n; k += 1
    if cur:
        calls += 1; P += cur
    # residual sum exchange: packs up to 24 floats/call; one call chunk assumed
    if h > 0:
        assert 4*h <= INLINE
        calls += 1; P += 4*h
    # residual sample token exchange (4 bytes/row)
    if h > 0:
        assert 4*h <= INLINE
        calls += 1; P += 4*h
    # bonus sample token exchange for non-residual streams
    b = s - h
    if b > 0:
        assert 4*b <= INLINE
        calls += 1; P += 4*b
    return 6 * P, calls

print("== device model vs source-faithful calls (single head chunk) ==")
print("s h  cost.py(bytes,calls) actual(bytes,calls) delta(bytes,calls)")
for s in (1, 2, 4, 8):
    for h in sorted({0, 1, max(0, s//2), s}):
        cm = device_model(s, bool(h))
        ac = device_actual(s, h)
        print(s, h, cm, ac, (cm[0]-ac[0], cm[1]-ac[1]))

print("\n== A79 model (all-hit/all-reject per-stream counts) ==")
for s in (1, 2, 4, 8):
    print("s", s, "a79", [a79_model(s, r) for r in (0, 1, 3)],
          "owner", [a79_model(s, r, "owner") for r in (0, 1, 3)],
          "device", [device_model(s, r > 0) for r in (0, 1, 3)],
          "device_actual_allrej", device_actual(s, s))

print("\n== A79 unbatched upper arithmetic ==")
for s in (1, 8):
    base = a79_model(s, 3)
    addP = 3*52 + 44 + 3*60
    upper = (base[0] + 6*s*addP, base[1] + 35*s)
    print("s", s, "base(rej3)", base, "added/stream P", addP,
          "calls", 35, "upper", upper)

print("\n== repair lower-bound phases/bytes per row (exact dense sequential) ==")
# p,q dense sums via 3 ordered all-peer phases, two doubles per phase: 16B/phase
phases_pq = 3; bytes_pq = 3 * 16
# residual replay: z sequential fold 3 phases *8B; scan acc handoff 2*8B; final token/status 4B
phases_res = 3 + 2 + 1; bytes_res = 3*8 + 2*8 + 4
print("accept-repair row: phases", phases_pq + 1, "P", bytes_pq + 4)
print("verify repair + residual replay: phases", phases_pq + phases_res,
      "P", bytes_pq + bytes_res)
print("with separate status vote: phases", phases_pq + phases_res + 1,
      "P", bytes_pq + bytes_res + 4)
print("A79 upper per verify row assumption: phases 5 P 60 (3*60/3), per draft 5 P 52, bonus 5 P 44")
