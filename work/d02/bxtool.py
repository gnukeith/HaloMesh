"""BX16 stdin checker.

Reads raw little-endian BF16 tensor bytes from stdin and nothing else: no path
is opened, no network call is made, no sample or weight is fetched. Use it to
check a container against bytes you are already authorised to hold.

    python3 bxtool.py --cols 5632 < tensor.bf16
    python3 bxtool.py --shape 7168x5632 --json < tensor.bf16
    python3 bxtool.py --selftest

Exit status 0 means the round trip was bit-exact for every word.
"""
import argparse
import hashlib
import json
import sys

import numpy as np

import bx
import cycle_measure as cm

KIND = {bx.KIND_WINDOW: "contiguous window", bx.KIND_EXPLICIT: "explicit palette",
        bx.KIND_RAW: "raw fallback"}


def sha(words):
    return hashlib.sha256(np.ascontiguousarray(words, dtype="<u2").tobytes()).hexdigest()


def bx_options(exp, n_rows, n_cols):
    """Every code width BX16 could use, so the size trade is visible."""
    hist = np.bincount(exp, minlength=256).astype(np.int64)
    total = int(hist.sum())
    ranked = [int(e) for e in np.argsort(-hist, kind="stable") if hist[e]]
    out = []
    for bits in range(1, 9):
        room = (1 << bits) - 1
        escapes = total - int(hist[ranked[:room]].sum()) if ranked else total
        best = min((bx.layout(n_rows, n_cols, block, bits, escapes)["total"],
                    block) for block in bx.block_candidates(n_cols))
        out.append({"bits": bits, "palette": room, "escapes": escapes,
                    "bytes": best[0], "block": best[1],
                    "bpw": 16 * best[0] / (2 * n_rows * n_cols)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cols", type=int, help="columns K of the tensor")
    ap.add_argument("--shape", help="NxK, alternative to --cols")
    ap.add_argument("--json", action="store_true", help="emit one JSON object")
    ap.add_argument("--selftest", action="store_true",
                    help="round trip all 65536 BF16 words and exit")
    args = ap.parse_args()

    if args.selftest:
        space = np.arange(65536, dtype=np.uint16)
        for rows, cols in ((128, 512), (512, 128)):
            blob = bx.encode(space, rows, cols)
            if not np.array_equal(bx.decode(blob), space):
                print("SELFTEST FAILED", file=sys.stderr)
                return 1
        print("selftest ok: all 65536 BF16 words round trip bit-exactly")
        return 0

    if args.shape:
        n_rows, n_cols = (int(v) for v in args.shape.lower().split("x"))
    elif args.cols:
        n_cols, n_rows = args.cols, None
    else:
        ap.error("--cols or --shape is required")
    data = sys.stdin.buffer.read()
    if len(data) % 2:
        print("input length is not a whole number of BF16 words", file=sys.stderr)
        return 2
    words = np.frombuffer(data, dtype="<u2")
    if n_rows is None:
        if words.size % n_cols:
            print(f"{words.size} words is not a multiple of {n_cols} columns",
                  file=sys.stderr)
            return 2
        n_rows = words.size // n_cols
    if words.size != n_rows * n_cols:
        print(f"expected {n_rows * n_cols} words, read {words.size}",
              file=sys.stderr)
        return 2

    exp, _ = bx.split(words)
    blob = bx.encode(words, n_rows, n_cols)
    back = bx.decode(blob)
    exact = bool(np.array_equal(words, back))
    f = bx.parse(blob)
    raw = 2 * n_rows * n_cols

    report = {
        "rows": n_rows, "cols": n_cols, "words": int(words.size),
        "raw_bytes": raw, "input_sha256": sha(words),
        "roundtrip_sha256": sha(back), "bit_exact": exact,
        "bx": {"kind": KIND[f["kind"]], "kind_id": f["kind"], "bits": f["bits"],
               "block": f["block"], "escapes": f["escapes"],
               "window_base": f["base"], "bytes": len(blob),
               "bpw": 16 * len(blob) / raw},
        "bx_options": bx_options(exp, n_rows, n_cols),
    }

    if n_cols % 128 == 0 and n_cols >= 128:
        s = cm.measure(data, n_cols)
        hm, bf, _ = cm.sizes(n_rows, n_cols, s)
        df = cm.df11_bytes(n_rows, n_cols, s)
        hist = np.bincount(exp, minlength=256).astype(np.int64)
        e7 = s["hm"] / words.size
        iid = 1 - (1 - e7) ** 8
        report["measured"] = {
            "window_base": s["base"], "hm_escapes": s["hm"], "csr_entries": s["csr"],
            "positive_zeros": s["zero"], "strips": s["strips"],
            "peak_256_tile": s["peak_tile"], "df_raw_rows": s["raw_rows"],
            "df_long_codes": s["l2"], "df_lut_bytes": s["lut_used"],
            "e7": e7, "dirty_groups": s["strips"] / (words.size / 8),
            "dirty_over_iid": (s["strips"] / (words.size / 8)) / iid if iid else None,
            "top15": [int(e) for e in np.flatnonzero(s["top"])],
        }
        report["cycle_codecs"] = {
            "hmz3_bytes": min(raw, hm) if n_rows >= 64 else raw,
            "hmz3_bpw": 16 * (min(raw, hm) if n_rows >= 64 else raw) / raw,
            "bf12_bytes": bf or raw, "bf12_bpw": 16 * (bf or raw) / raw,
            "df11_bytes": df or raw, "df11_bpw": 16 * (df or raw) / raw,
            "df11_eligible": df is not None,
            "best_bytes": min(raw, hm if n_rows >= 64 else raw, bf or raw,
                              df or raw),
        }
    else:
        report["measured"] = None
        report["cycle_codecs"] = None

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"tensor        {n_rows} x {n_cols} = {words.size} BF16 words "
              f"({raw} B)")
        print(f"input sha256  {report['input_sha256']}")
        print(f"round trip    {report['roundtrip_sha256']}  "
              f"{'BIT-EXACT' if exact else 'MISMATCH'}")
        print(f"BX16          {report['bx']['kind']}, b={f['bits']}, "
              f"block={f['block']}, escapes={f['escapes']}, "
              f"{len(blob)} B, {report['bx']['bpw']:.4f} bpw")
        print()
        print("|b|palette|escapes|block|BX16 B|bpw|")
        print("|---:|---:|---:|---:|---:|---:|")
        for o in report["bx_options"]:
            print(f"|{o['bits']}|{o['palette']}|{o['escapes']}|{o['block']}|"
                  f"{o['bytes']}|{o['bpw']:.4f}|")
        if report["cycle_codecs"]:
            c = report["cycle_codecs"]
            m = report["measured"]
            print()
            print("|codec|bytes|bpw|")
            print("|---|---:|---:|")
            print(f"|raw BF16|{raw}|16.0000|")
            print(f"|HMZ3|{c['hmz3_bytes']}|{c['hmz3_bpw']:.4f}|")
            print(f"|BF12+CSR|{c['bf12_bytes']}|{c['bf12_bpw']:.4f}|")
            print(f"|DF11|{c['df11_bytes']}|{c['df11_bpw']:.4f}"
                  f"{'' if c['df11_eligible'] else ' (K > 8192, ineligible)'}|")
            print(f"|BX16|{len(blob)}|{report['bx']['bpw']:.4f}|")
            print(f"|cycle best-of|{c['best_bytes']}|"
                  f"{16 * c['best_bytes'] / raw:.4f}|")
            print()
            print(f"measured: window base {m['window_base']}, HM escapes "
                  f"{m['hm_escapes']} (e7 {m['e7']:.5f}), CSR entries "
                  f"{m['csr_entries']}, +0 words {m['positive_zeros']}, "
                  f"dirty 8-groups {m['dirty_groups']:.5f} "
                  f"(observed/iid {m['dirty_over_iid']}), peak 256-tile "
                  f"{m['peak_256_tile']}, DF11 raw rows {m['df_raw_rows']}, "
                  f"DF11 LUT {m['df_lut_bytes']} B")
    return 0 if exact else 1


if __name__ == "__main__":
    sys.exit(main())
