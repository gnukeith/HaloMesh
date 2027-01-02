"""Sweep traffic, decode-cost structure and break-even for BX16 against the
cycle's codecs.

No speed is claimed and no hardware number is used. The break-even is expressed
as a function of two unknowns the coordinator can measure later:

  kappa  raw-sweep seconds per extra lane-operation, i.e. how much wall time
         one extra vector ALU op per weight costs when the kernel is otherwise
         bandwidth bound. kappa = B_raw / (2 * R) with B_raw the sustained raw
         byte rate and R the sustained lane-op rate, both unknown here.
  dops   the lane-op difference per weight between two codecs' exponent decode.

Everything else is derived from the container formats and the pinned ledger.
"""
import json

import bx
import ledger
import projection

# Extra vector ALU ops per weight for the exponent decode only. The shared
# BF16->F32 convert, the FMA and the sign/mantissa recomposition are common to
# every packed format and are excluded, so these are directly comparable.
# BX16: v_bfe_u32 at a fixed offset, add the window base, compare against the
# escape code. No table, no cursor, no barrier.
BX_ALU = 3
# DF11: shift, mask, cursor add, refill test, plus one first-level table read
# per weight and 0.0072 second-level reads (REPORT.md). The table read is an
# LDS access, not an ALU op, so it is carried separately.
DF11_ALU = 4
DF11_LDS = 1.0072
# HMZ3: code extract, add base, escape test, plus two popcounts and one rank
# per eight weights (REPORT.md).
HMZ3_ALU = 3 + 3 / 8
# BF12: REPORT.md quotes about 39 scalar-lane vector ops per eight weights,
# covering the nibble LUT and LDS staging. Taken as given.
BF12_ALU = 39 / 8

RECOMPOSE = 5  # (exp<<7) | (sm & 0x7f) | ((sm & 0x80) << 8); common to all packed forms


def sweep_traffic(n, k, bits, block, escapes):
    """Bytes BX16 reads in one full sweep, and its container size."""
    words = n * k
    container = bx.layout(n, k, block, bits, escapes)["total"]
    read = (words * bits // 8 + words + 4 * words // block + escapes
            + bx.HEADER + bx.LUT_BYTES)
    return container, read


def main():
    samples = ledger.ledger()
    items = ledger.inventory()
    agg = {}
    for (scope, role, shape), ts in ledger.groups(items).items():
        if not (len(shape) == 2 and shape[1] % 128 == 0):
            continue
        n, k = shape
        raw = ts[0]["bytes"]
        for t in ts:
            s = samples.get(t["name"], samples[ts[0]["name"]])
            times = n // s["rows"]
            hm, bf, df = projection.cycle_sizes(n, k, s)
            bx_bytes, (bits, block), _ = projection.bx_sizes(n, k, s)
            esc = (s["hm"] if bits == 3 else s["csr"] + s["zero"]) * times
            container, read = sweep_traffic(n, k, bits, block, esc)
            a = agg.setdefault(scope, {"raw": 0, "hm": 0, "bf": 0, "df": 0,
                                       "bx": 0, "bx_read": 0, "bx_container": 0,
                                       "df_eligible_raw": 0, "bx_wide": 0})
            a["raw"] += raw
            a["hm"] += min(raw, hm) if n >= 64 else raw
            a["bf"] += bf or raw
            a["df"] += df or raw
            a["bx"] += bx_bytes
            a["bx_container"] += container
            a["bx_read"] += read
            if df is None:
                a["df_eligible_raw"] += raw
                a["bx_wide"] += bx_bytes
    # Non-matrix items stay raw under every policy; add them so the totals
    # match the cycle's scope.
    fixed = sum(t["bytes"] for t in items
                if not (len(t["shape"]) == 2 and t["shape"][1] % 128 == 0)
                and (t["name"].startswith("mtp_layers.") == (scope == "mtp")))
    for key in ("raw", "hm", "bf", "df", "bx", "bx_container", "bx_read"):
        agg[scope][key] += fixed
    main_ = agg["main"]

    print("## Resident bytes and one-sweep read bytes, main scope")
    print("|policy|resident B|bpw|r = resident/raw|sweep read B|read/resident|")
    print("|---|---:|---:|---:|---:|---:|")
    for key, label in (("raw", "raw BF16"), ("hm", "HMZ3"), ("bf", "BF12+CSR"),
                       ("df", "DF11"), ("bx", "BX16 everywhere")):
        r = main_[key] / main_["raw"]
        read = main_["bx_read"] if key == "bx" else None
        print(f"|{label}|{main_[key]}|{16 * r:.4f}|{r:.5f}|"
              f"{read if read else '-'}|"
              f"{read / main_[key]:.5f}|" if read else
              f"|{label}|{main_[key]}|{16 * r:.4f}|{r:.5f}|-|-|")

    print()
    print("## BX16 read accounting")
    print(f"container bytes {main_['bx_container']}, sweep read bytes "
          f"{main_['bx_read']}, ratio "
          f"{main_['bx_read'] / main_['bx_container']:.5f}")
    print("Every plane is read exactly once at a fixed offset. 8 weights occupy "
          "exactly b digit bytes, and a 512-weight block occupies exactly 64*b "
          "bytes, so a block is a whole number of 64-byte lines for every b in "
          "1..8: no split line, no re-read, no over-request.")

    print()
    print("## Exponent-decode lane ops per weight (structural, not measured)")
    print("|codec|ALU ops|table reads per weight|serial state|barriers|")
    print("|---|---:|---:|---|---|")
    print(f"|BX16, contiguous window|{BX_ALU}|0|1-add escape counter only|none|")
    print(f"|BX16, explicit palette|{BX_ALU + 1}|1|1-add escape counter only|none|")
    print(f"|HMZ3|{HMZ3_ALU:.3f}|0|rank inside a 32-weight prefix|per prefix|")
    print(f"|BF12|{BF12_ALU:.3f}|1|sorted patch cursor|2 per 256-tile|")
    print(f"|DF11|{DF11_ALU}|{DF11_LDS}|full bit cursor per lane|"
          f"2 per 128 columns|")
    print(f"Sign/mantissa recomposition adds {RECOMPOSE} ops to every packed "
          f"format and is excluded above so the rows stay comparable.")

    print()
    print("## Break-even, DF11 against BX16 everywhere")
    r_df = main_["df"] / main_["raw"]
    r_bx = main_["bx"] / main_["raw"]
    print(f"r_DF11 = {r_df:.5f}, r_BX16 = {r_bx:.5f}, "
          f"size gap = {16 * (r_bx - r_df):.4f} bpw")
    print("Break-even needs r_DF11 + dops_DF11*kappa < r_BX16 + dops_BX16*kappa,")
    print("i.e. kappa < (r_BX16 - r_DF11) / (dops_DF11 - dops_BX16).")
    print()
    print("|dops_DF11 - dops_BX16 per weight|kappa* (raw-sweep s per op)|"
          "BX16 time ratio at kappa = kappa*|")
    print("|---:|---:|---:|")
    for d in (0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8):
        if d <= 0:
            continue
        k = (r_bx - r_df) / d
        print(f"|{d}|{k:.6f}|{r_bx / 1.0 + BX_ALU * k:.5f}|")
    print("A negative or zero dops means BX16 loses outright: it is larger and "
          "not cheaper to decode.")

    print()
    print("## Modelled sweep time ratio against raw, at fixed kappa")
    print("time ratio = r + dops*kappa, eta = 1, no separate overhead")
    print("|kappa|raw|HMZ3|BF12|DF11|BX16|")
    print("|---:|---:|---:|---:|---:|---:|")
    for kappa in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08):
        row = [1.0,
               main_["hm"] / main_["raw"] + HMZ3_ALU * kappa,
               main_["bf"] / main_["raw"] + BF12_ALU * kappa,
               r_df + DF11_ALU * kappa,
               r_bx + BX_ALU * kappa]
        print(f"|{kappa}|" + "|".join(f"{v:.5f}" for v in row) + "|")

    print()
    print("## Escape rate at which BX16 would beat the ledger's DF11")
    print("BX16 at width b costs 8 + b + 64/block + 8*e_b bits per weight, and "
          "e_b is fixed by the real histogram, which the ledger does not expose.")
    print("|scope|role|DF11 bpw|b|e_b* needed|top-(2^b-1) mass needed|")
    print("|---|---|---:|---:|---:|---:|")
    for (scope, role, shape), ts in ledger.groups(items).items():
        if not (len(shape) == 2 and shape[1] % 128 == 0) or scope != "main":
            continue
        n, k = shape
        s = samples[ts[0]["name"]]
        df = projection.cycle_sizes(n, k, s)[2]
        if not df:
            continue
        df_bpw = 16 * df / (2 * n * k)
        block = min(projection.bx.block_candidates(k),
                    key=lambda b: bx.layout(n, k, b, 3, 0)["total"])
        over = 64.0 / block
        for b in (1, 2, 3):
            need = (df_bpw - 8 - b - over) / 8
            if need <= 0:
                print(f"|{scope}|{role}|{df_bpw:.4f}|{b}|"
                      f"impossible|never|")
            else:
                print(f"|{scope}|{role}|{df_bpw:.4f}|{b}|{need:.5f}|"
                      f"{1 - need:.5f}|")

    print()
    print("## Predecoded scheduling, the second option in the assignment")
    print("Storing an explicit bit position per symbol is not affordable; the "
          "usable form is a per-group length index.")
    print("|group size G|index bits per group|index bpw|DF11 + index bpw|"
          "BX16 bpw|chain left in BX16|")
    print("|---:|---:|---:|---:|---:|---:|")
    for g in (8, 16, 32, 64, 128):
        index_bits = (g * 16).bit_length()
        print(f"|{g}|{index_bits}|{index_bits / g:.4f}|"
              f"{16 * r_df + index_bits / g:.4f}|{16 * r_bx:.4f}|0|")
    print("DF11's maximum code length is 16, so a group of G symbols spans at "
          "most 16*G bits and the index needs ceil(log2(16*G+1)) bits. BX16 "
          "needs no index at all because every digit sits at a fixed offset.")

    print()
    print("json " + json.dumps({
        "main": {k: int(v) for k, v in main_.items()},
        "bx_alu": BX_ALU, "df11_alu": DF11_ALU, "hmz3_alu": HMZ3_ALU,
        "bf12_alu": BF12_ALU, "recompose": RECOMPOSE}, sort_keys=True))


if __name__ == "__main__":
    main()
