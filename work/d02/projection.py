"""Project BX16 onto the pinned ledger and compare with the cycle's codecs.

Only the ledger's aggregate counts are used: rows, zero, hm, csr, strips,
peak_tile and DF11's own measured outputs. No weight or sample byte is read and
no network call is made. Every BX number here is an upper bound, because the
real encoder also tries b = 1,2,5,6,7,8 and frequency-ranked palettes that the
ledger cannot bound.
"""
import json
from collections import defaultdict

import bx
import ledger

BF12_HDR = 128
DF11_KMAX = 8192
SPARSE_KMAX = 7552


def align(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def cycle_sizes(n, k, s):
    """Replicate bf16_codec_compare.sizes() exactly."""
    times = n // s["rows"]
    hm = 41 + n * k * 3 // 2 + s["hm"] * times
    csr_start = align(BF12_HDR + 4 * (n + 1), 16)
    bf = align(csr_start + 4 * s["csr"] * times, 128) + n * align(k, 256) * 3 // 2
    df = min(64 + n * k * 2, 324 + s["df_rows_bytes"] * times) if k <= DF11_KMAX else None
    if df is not None and df < n * k * 2:
        df += 2 * s["lut_used"]
    return hm, (bf if bf < 2 ** 32 else None), df


def bx_sizes(n, k, s):
    """Upper-bound BX16 bytes for this tensor, and the b that achieves it."""
    times = n // s["rows"]
    options = {}
    for bits, escapes in ((3, s["hm"] * times), (4, (s["csr"] + s["zero"]) * times)):
        for block in bx.block_candidates(k):
            options[bits, block] = bx.layout(n, k, block, bits, escapes)["total"]
    best = min(options, key=options.get)
    return min(options[best], bx.raw_size(n, k)), best, options


def clustering(s, k):
    """Dirty 8-weight group rate against the i.i.d. expectation."""
    words = s["rows"] * k
    groups = words // 8
    e7 = s["hm"] / words
    observed = s["strips"] / groups
    iid = 1 - (1 - e7) ** 8
    return e7, observed, iid


def main():
    samples = ledger.ledger()
    items = ledger.inventory()
    out = defaultdict(lambda: defaultdict(int))
    rows = []
    for (scope, role, shape), ts in ledger.groups(items).items():
        matrix = len(shape) == 2 and shape[1] % 128 == 0
        total = defaultdict(int)
        n, k = shape if matrix else (0, 0)
        raw = ts[0]["bytes"]
        for t in ts:
            if not matrix:
                for codec in ("raw", "hm", "bf", "df", "bx", "best", "bx_df11",
                              "bx_min", "bx_wide"):
                    total[codec] += raw
                total["unpacked"] += raw
                continue
            s = samples.get(t["name"], samples[ts[0]["name"]])
            times = n // s["rows"]
            hm, bf, df = cycle_sizes(n, k, s)
            bx_bytes, (bits, block), _ = bx_sizes(n, k, s)
            fixed = min(raw, hm if n >= 64 else raw, bf or raw)
            total["raw"] += raw
            total["hm"] += min(raw, hm) if n >= 64 else raw
            total["bf"] += bf or raw
            total["df"] += df or raw
            total["bx"] += bx_bytes
            total["best"] += min(fixed, df or raw)
            total["bx_df11"] += bx_bytes if df is None else df
            total["bx_min"] += min(bx_bytes, df or raw)
            total["hm_hits"] += s["hm"] * times if n >= 64 else 0
            total["csr"] += s["csr"] * times
            total["df_ineligible"] += 0 if df else raw
            total["bx_wide"] += bx_bytes if df is None else 0
            total["bits3"] += bx_bytes if bits == 3 else 0
            total["bits4"] += bx_bytes if bits == 4 else 0
        out[scope].update({key: out[scope][key] + value for key, value in total.items()})
        if matrix:
            s = samples[ts[0]["name"]]
            e7, observed, iid = clustering(s, k)
            rows.append({"scope": scope, "role": role, "n": n, "k": k,
                         "count": len(ts), "total": total, "e7": e7,
                         "observed": observed, "iid": iid, "peak": s["peak_tile"],
                         "rep": ts[0]["name"]})

    print("## BX16 projection, per role and shape")
    print("|scope|role|N x K|count|raw B|HMZ3 bpw|BF12 bpw|DF11 bpw|BX bpw|"
          "BX bytes|BX bits|b3 B|b4 B|representative|")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in rows:
        scope, role, n, k, total = (row["scope"], row["role"], row["n"],
                                    row["k"], row["total"])

        def bpw(key):
            return f"{16 * total[key] / total['raw']:.4f}" if total["raw"] else "-"
        print(f"|{scope}|{role}|{n}x{k}|{row['count']}|{total['raw']}|{bpw('hm')}|"
              f"{bpw('bf')}|{bpw('df')}|{bpw('bx')}|{total['bx']}|"
              f"{'3' if total['bits3'] else '4'}|{total['bits3']}|{total['bits4']}|"
              f"{row['rep']}|")

    print()
    print("## Totals")
    print("|scope|policy|bytes|bpw|")
    print("|---|---|---:|---:|")
    for scope, total in out.items():
        for codec, label in (("raw", "raw BF16"), ("hm", "HMZ3"),
                             ("bf", "BF12+CSR"), ("df", "DF11"),
                             ("best", "cycle best-of"),
                             ("bx", "BX16 everywhere, upper bound"),
                             ("bx_df11", "DF11 where eligible, BX16 on wide rows"),
                             ("bx_min", "min(DF11, BX16) per tensor")):
            print(f"|{scope}|{label}|{total[codec]}|"
                  f"{16 * total[codec] / total['raw']:.4f}|")

    print()
    print("## Escape clustering from the ledger")
    print("|scope|role|N x K|e7 = hm/W|dirty 8-groups|observed/iid|peak 256-tile|")
    print("|---|---|---|---:|---:|---:|---:|")
    for row in rows:
        scope, role, n, k = row["scope"], row["role"], row["n"], row["k"]
        print(f"|{scope}|{role}|{n}x{k}|{row['e7']:.5f}|{row['observed']:.5f}|"
              f"{row['observed'] / row['iid']:.4f}|{row['peak']}|")

    print()
    print("## DF11 exponent cost as an entropy proxy")
    print("|scope|role|N x K|DF11 bpw|implied exponent bits|")
    print("|---|---|---|---:|---:|")
    for row in rows:
        total = row["total"]
        if total["df"] and total["df"] < total["raw"]:
            bpw = 16 * total["df"] / total["raw"]
            print(f"|{row['scope']}|{row['role']}|{row['n']}x{row['k']}|"
                  f"{bpw:.4f}|{bpw - 8:.4f}|")

    print()
    print("json " + json.dumps({
        scope: {key: int(value) for key, value in total.items()}
        for scope, total in out.items()}, sort_keys=True))


if __name__ == "__main__":
    main()
