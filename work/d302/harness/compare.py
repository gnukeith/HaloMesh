#!/usr/bin/env python3
"""Compare two mc13 suite outputs.

Always strict (defect if different):
  status, final ready_rows, published ready_rows sequence, cancel flag,
  and oracle_bad == 0 in both arms (absolute check that every scattered slot
  holds row_content(row) for the row id the gather was asked for).

Strict on success paths only (both arms returned HM_TRANSPORT_OK):
  full landing-buffer digest, Tier-1 state digest, every per-chunk digest, and
  the distinct submitted block set.

Informational on early-return paths (cancel / error / poison): the landing
buffer is not part of the contract there, because forward.cpp never consumes
it after a non-OK status. Differences are still counted and reported.
Submitted-read counters are reported as read amplification."""
import sys

def load(p):
    d = {}
    for line in open(p):
        s = line.strip()
        if s.startswith("case="):
            kv = dict(tok.split("=", 1) for tok in s.split() if "=" in tok)
            d.setdefault(kv["case"], {})["main"] = kv
        elif s.startswith("chunks case=") or s.startswith("oracle case="):
            kv = dict(tok.split("=", 1) for tok in s.split() if "=" in tok)
            d.setdefault(kv["case"], {})[s.split()[0]] = kv
    return d

a, b = load(sys.argv[1]), load(sys.argv[2])
na, nb = sys.argv[3], sys.argv[4]
bad = 0
print("%-24s %-6s %-6s %-10s %-11s %s" %
      ("case", na+"_sub", nb+"_sub", "ampl", "distinct", "verdict"))
for k in a:
    if k not in b:
        print("MISSING in %s: %s" % (nb, k)); bad += 1; continue
    x, y = a[k]["main"], b[k]["main"]
    ox, oy = a[k].get("oracle"), b[k].get("oracle")
    cx, cy = a[k].get("chunks"), b[k].get("chunks")
    diffs, notes = [], []
    for f in ("status", "ready", "pub_n", "pub_seq", "cancel",
              "cb_bad", "order_bad"):
        if x[f] != y[f]:
            diffs.append(f)
    for nm, o in (("oracle_" + na, ox), ("oracle_" + nb, oy)):
        if o is None:
            diffs.append(nm + "_missing")
        elif o["bad"] != "0":
            diffs.append("%s=%s" % (nm, o["bad"]))
    sa, sb = int(x["subs"]), int(y["subs"])
    da, db = int(x["distinct"]), int(y["distinct"])
    ampl = (sb - sa) / sa * 100.0 if sa else 0.0
    ok_both = x["status"] == "0" and y["status"] == "0"

    nchunk_diff = 0
    if cx and cy:
        sx, sy = cx["sha"].split(","), cy["sha"].split(",")
        if len(sx) != len(sy):
            diffs.append("chunkcount")
        else:
            for i in range(len(sx)):
                if sx[i] != sy[i]:
                    nchunk_diff += 1
                    if ok_both:
                        diffs.append("chunk%d" % i)
    else:
        diffs.append("nochunkdigest")

    if ok_both:
        if x["sink"] != y["sink"]:
            diffs.append("sink")
        if x["tier1"] != y["tier1"]:
            diffs.append("tier1")
        if da != db:
            diffs.append("distinct")
        if x["offfirst"] != y["offfirst"]:
            diffs.append("submitorder")

    if diffs:
        bad += 1
        v = "DEFECT " + ",".join(diffs)
    else:
        parts = []
        if ok_both:
            parts.append("identical")
        else:
            parts.append("status/error path ok")
            if nchunk_diff:
                parts.append("%d chunks differ (buffer not consumed)" % nchunk_diff)
        if sa != sb:
            parts.append("+%d reads" % (sb - sa))
        if da != db:
            parts.append("distinct %d->%d" % (da, db))
        v = "; ".join(parts)
    print("%-24s %-6d %-6d %-10s %-11s %s" %
          (k, sa, sb, "%+.4f%%" % ampl, "%d/%d" % (da, db), v))
print()
print("cases=%d defects=%d" % (len(a), bad))
sys.exit(1 if bad else 0)
