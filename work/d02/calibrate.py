"""How much of the BX16 projection rests on a proxy, and how good is it.

The ledger exposes only aggregate counts per sample: hm (weights outside the
best contiguous 7-exponent window), csr (BF12 CSR entries) and strips (8-weight
groups containing at least one hm escape). It does not expose the histogram, so
BX16's projection at b = 3 and b = 4 is exact while every other width, and every
DF11 comparison, needs a synthesised histogram.

This builds a histogram per fully sampled ledger tensor that reproduces hm, csr
and strips exactly, measures the result with the cycle script's own statistics,
and reports how far the reproduced DF11 size lands from the pinned one. A small
residual means the proxy carries the comparison; a large one means BX16 against
DF11 is not decidable from the ledger alone.
"""
import zlib

import numpy as np

import bx
import cycle_measure as cm
import ledger

BASE = 120          # arbitrary window start; hm is invariant to it
WINDOW = 7
SHELF = 8           # exponents just above the window, inside the top 15
TOP15 = WINDOW + SHELF


def synth(rows, k, s, seed):
    """Words whose statistics reproduce this ledger entry's hm, csr and strips."""
    words = rows * k
    rng = np.random.default_rng(seed)
    escapes = s["hm"]
    tail = s["csr"]
    shelf = escapes - tail
    # The ledger gives only the window's total mass, not its shape. Uniform is
    # the maximum-entropy choice inside the window, so it is the conservative
    # assumption for any entropy coder and leaves BX16's b = 3 count untouched.
    exp = np.tile(np.arange(BASE, BASE + WINDOW, dtype=np.uint8),
                  (words + WINDOW - 1) // WINDOW)[:words]
    if not escapes:
        sm = rng.integers(0, 256, size=words, dtype=np.uint8)
        return bx.join(exp, sm)

    # Values to plant: shelf exponents inside the top 15, then a spread tail.
    values = np.concatenate([
        rng.integers(BASE + WINDOW, BASE + TOP15, size=shelf, dtype=np.uint8),
        rng.integers(BASE + TOP15, 256, size=tail, dtype=np.uint8),
    ])
    rng.shuffle(values)

    # Positions: plant them so exactly s["strips"] 8-weight groups are dirty.
    groups = words // 8
    dirty = min(s["strips"], groups)
    chosen = rng.choice(groups, size=dirty, replace=False)
    per, extra = divmod(escapes, dirty)
    slots = []
    for i, g in enumerate(chosen):
        here = min(8, per + (1 if i < extra else 0))
        if here:
            slots.append(g * 8 + rng.choice(8, size=here, replace=False))
    slots = np.concatenate(slots)
    if slots.size < escapes:      # per > 8: fill whole groups, then spill over
        spare = np.setdiff1d(np.arange(words), slots)
        slots = np.concatenate([slots, rng.choice(spare, escapes - slots.size,
                                                  replace=False)])
    slots = slots[:escapes]
    exp[slots] = values[:slots.size]
    sm = rng.integers(0, 256, size=words, dtype=np.uint8)
    return bx.join(exp, sm)


def main():
    samples = ledger.ledger()
    items = ledger.inventory()
    by_name = {t["name"]: t for t in items}
    print("|tensor|shape|ledger hm|synth hm|ledger csr|synth csr|"
          "ledger strips|synth strips|ledger DF11 bpw|synth DF11 bpw|"
          "residual bpw|BX16 bound bpw|synth BX16 bpw|")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    rows = []
    for name, s in sorted(samples.items()):
        t = by_name[name]
        if len(t["shape"]) != 2 or t["shape"][1] % 128 or s["rows"] != t["shape"][0]:
            continue
        n, k = t["shape"]
        data = synth(n, k, s, zlib.crc32(name.encode())).astype("<u2").tobytes()
        m = cm.measure(data, k)
        df = cm.df11_bytes(n, k, m)
        raw = 2 * n * k
        ledger_df = min(raw, min(64 + raw, 324 + s["df_rows_bytes"])
                        + 2 * s["lut_used"])
        blob = bx.encode(np.frombuffer(data, dtype="<u2"), n, k)
        bound = min([bx.raw_size(n, k)] +
                    [bx.layout(n, k, b, 3, s["hm"])["total"]
                     for b in bx.block_candidates(k)])
        rows.append((df, ledger_df, bound, len(blob), raw))
        print(f"|{name}|{n}x{k}|{s['hm']}|{m['hm']}|{s['csr']}|{m['csr']}|"
              f"{s['strips']}|{m['strips']}|{16 * ledger_df / raw:.4f}|"
              f"{16 * df / raw:.4f}|{16 * (df - ledger_df) / raw:+.4f}|"
              f"{16 * bound / raw:.4f}|{16 * len(blob) / raw:.4f}|")
    print()
    print(f"fully sampled tensors calibrated: {len(rows)}")
    if rows:
        resid = [16 * (df - ldf) / raw for df, ldf, _, _, raw in rows]
        gap = [16 * (b - ldf) / raw for _, ldf, b, _, raw in rows]
        gap2 = [16 * (bl - ldf) / raw for _, ldf, _, bl, raw in rows]
        print(f"DF11 residual, synth minus ledger: mean {np.mean(resid):+.4f} bpw, "
              f"worst {np.max(np.abs(resid)):.4f} bpw")
        print(f"BX16 b=3 bound minus ledger DF11: mean {np.mean(gap):+.4f} bpw, "
              f"worst {np.max(np.abs(gap)):.4f} bpw")
        print(f"BX16 on the synth tensor minus ledger DF11: "
              f"mean {np.mean(gap2):+.4f} bpw, worst {np.max(np.abs(gap2)):.4f} bpw")
        print("A positive residual means the synthesised histogram is harder "
              "than the real one, so the proxy is conservative for BX16 too.")


if __name__ == "__main__":
    main()
