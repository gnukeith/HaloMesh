#!/usr/bin/env python3
"""Static per-dispatch byte/launch ledger for D169 bridge (K=1536, N_w2=1536)."""
for name, nw1, nw2, g, slots, u in (
    ("rank0/1", 2400, 1536, 75, 40, 25),
    ("rank2  ", 2368, 1536, 74, 20, 15),
):
    ss = ((nw2 + 127) // 128) * 128
    cs = ((nw2 + 255) // 256) * 128
    recb = 128 + g * (ss + 32 * cs)
    union_st = u * g * 4
    rec_map = slots * 4
    blocks = slots * ((nw2 + 63) // 64)
    rec_load = blocks * 4  # uniform cached
    asc_static = slots * g * 4  # one-time alloc, 0/step
    # naive materialized bridge per step: read mid + write act copy, masks expand,
    # asc fill + extra launch (host launch/sync counted separately by owner)
    act_copy_rw = 2 * slots * nw1 * 4
    mask_expand = (2 * u * g + slots * g) * 4
    asc_fill = slots * g * 4
    naive = act_copy_rw + mask_expand + asc_fill
    # weight logical bytes A139: scale bytes all rows + 768*active cols per slot
    # use A=0.3*K illustrative per slot? keep formula input-free
    print(f"{name} G={g} recB={recb} S={slots} U={u}")
    print(f"  W1 fused union store={union_st} B (extra W1 write, 0 launch/read)")
    print(f"  rec H2D={rec_map} B; uniform rec reads<={rec_load} B cached")
    print(f"  asc constant={asc_static} B one-time / {0} B per step (naive fill {asc_fill} B)")
    print(f"  zero-copy act view saves read+write={act_copy_rw} B + mask {mask_expand} B + asc {asc_fill} B = {naive} B + 1 launch")
    print(f"  net step traffic delta vs naive = {naive - union_st - rec_map} B saved (before rec cached loads)")
