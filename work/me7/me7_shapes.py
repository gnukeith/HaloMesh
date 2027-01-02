#!/usr/bin/env python3
"""me7 byte accounting at the published geometry, including temporary buffers.

  me7_shapes.py <params.json> <tokens>

Every number is arithmetic from params.json and the E09 ownership rule
(units // ranks, the first units % ranks ranks take one extra unit, contiguous).
None of it is a measurement of time or of device traffic.
"""
import json
import sys


def split(units, ranks):
    base, rem = units // ranks, units % ranks
    out, cursor = [], 0
    for r in range(ranks):
        n = base + (1 if r < rem else 0)
        out.append((cursor, n))
        cursor += n
    return out


def main():
    params = json.load(open(sys.argv[1]))
    tokens = int(sys.argv[2])
    ranks = 3
    D = params["dim"]
    R = params["residual"]["wide_residual"]["num_residuals"]
    heads = params["gdp"]["n_v_heads"]
    vdim = params["gdp"]["v_head_dim"]
    vv = heads * vdim
    units = split(heads, ranks)

    print("published geometry: D=%d R=%d v-heads=%d v_head_dim=%d vv=%d ranks=%d tokens=%d"
          % (D, R, heads, vdim, vv, ranks, tokens))
    print("head-unit split: %s" % ", ".join("r%d cols[%d,%d)" % (r, f * vdim, (f + n) * vdim)
                                             for r, (f, n) in enumerate(units)))
    print("")

    per_token = [
        ("per-head recurrent outputs read (persistent upstream)", vv * 2),
        ("assembled wo input (temporary, harness-side)", vv * 2),
        ("pre-write streams read by the write (persistent)", R * D * 2),
        ("post-write streams written (persistent)", R * D * 2),
        ("post-write streams re-read by the read (persistent)", R * D * 2),
        ("rank-local partial sums (temporary, fp32, per rank)", ranks * D * 4),
        ("reduced update (temporary, bf16)", D * 2),
        ("read mix (temporary, fp32)", D * 4),
        ("normed routed input written (persistent output)", D * 2),
        ("gate vectors (temporary, replicated per rank)", R * 3 * 4),
    ]
    total = 0
    print("%-58s %14s %16s" % ("item", "B/token", "B at %d tokens" % tokens))
    for name, b in per_token:
        print("%-58s %14d %16d" % (name, b, b * tokens))
        total += b
    print("%-58s %14d %16d" % ("total activation and stream traffic", total, total * tokens))
    print("")

    w = [(r, n * vdim * D * 2) for r, (f, n) in enumerate(units)]
    print("%-58s %14s" % ("wo weight bytes per rank per call (read once)", "bytes"))
    for r, b in w:
        print("%-58s %14d" % ("rank %d" % r, b))
    print("%-58s %14d" % ("total wo weight bytes", sum(b for _, b in w)))
    print("")

    print("cross-rank reduce payload per rank per token:")
    print("  fp32 partials on the wire (declared contract)  %10d B" % (D * 4))
    print("  bf16 partials on the wire (alternate)         %10d B" % (D * 2))
    print("  a ring all-reduce moves 2*(R-1)/R of that per rank: %d B fp32, %d B bf16"
          % (2 * (R - 1) * D * 4 // R, 2 * (R - 1) * D * 2 // R))
    print("")
    print("weight bytes dominate the activation bytes by %.1fx at batch 1, so this"
          % (sum(b for _, b in w) / float(total)))
    print("operator cannot move a decode step by itself.  Byte counts, not timings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
