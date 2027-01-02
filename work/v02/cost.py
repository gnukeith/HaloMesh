#!/usr/bin/env python3
"""v02 accounting at S1/S8 x K3/K8 against the canonical dense cyclic route and the
current device route.

v02 rows are measured: they are parsed from the simulator's own output, so no
number here is retyped. Every baseline row is modelled, not measured. The packet
schedules are A88's and A79's published proposals (cycle/a88/cost.py,
cycle/a79/cost.py), which are schedules rather than implementations, and the
local-work counts follow the reference source as A88 documents it. A modelled
round is one synchronous exchange, never a hardware latency.

Conventions, all from A88 so the columns line up:
  * three ranks, contiguous unfiltered rows, V = 129280, shards A=B=43104, C=43072;
  * one inline exchange posts each rank's fixed-length field and both peers read
    it, so the aggregate payload is 6x the field length and one exchange is one
    synchronous round; fields above 96 bytes are not inline
    (transport/include/halomesh_transport.h:73,526-530);
  * copies are aggregate device-to-host staging bytes;
  * scans are vocabulary element visits, aggregate over ranks;
  * producer waits are counted separately from exchanges; both synchronize.
"""
import os
import re
import subprocess
import sys

V, A, B, C = 129280, 43104, 43104, 43072
INLINE_MAX = 96
HERE = os.path.dirname(os.path.abspath(__file__))


def score(phases):
    """A88's convention for a schedule of fixed-length inline fields."""
    return dict(rounds=len(phases), bytes_rank=sum(phases), bytes_agg=6 * sum(phases),
                inline=sum(1 for n in phases if n <= INLINE_MAX))


def dense(s, k):
    """Canonical dense cyclic route (reference-v8). K draft all-gathers, s target
    all-gathers and s cyclic decision exchanges, 8V bytes per row across the
    fabric, (2k+1)V*4*s aggregate staging and k+s producer waits. Local work is
    A88's count: 3k+4 dense builds and 3k+1 draws per stream, each build four V
    passes (zero, max, exp, fold, rescale) and each draw a V resum plus a scan."""
    rows = 2 * k + 1
    builds, draws = 3 * k + 4, 3 * k + 1
    payload = (rows * V * 8 + 96) * s
    return dict(rounds=k + 2 * s, bytes_rank=0, bytes_agg=payload, inline=0,
                copies=rows * V * 4 * s, exps=builds * V * s,
                scans=(builds * 4 * V + draws * 2 * V) * s, syncs=k + s,
                note="gather, not an inline field")


def device(s, k, rejects):
    """Current device route as A88 schedules it (spec.cpp:91-184,
    collectives.cpp:980-1128): 8 exchanges at s=1 k=3 with no rejection and 9 with
    one. Logits are read twice across (2k+1)V for max and sum, kV floats of Q are
    saved per stream, then owner tiles of at most A positions are scanned for each
    draft and one bonus or correction; a rejection adds a 2V residual reduction and
    a two-row owner scan. A88 published k=3 only; k=8 extrapolates the same shape."""
    phases = [8 * s, 8 * s] * k
    for i in range(0, s, 2):
        phases.append(44 * min(s - i, 2))
    phases += [4 * s] * (1 + int(rejects > 0))
    out = score(phases)
    rows = 2 * k + 1
    out.update(copies=rows * V * 4 * s, exps=rows * V * s,
               scans=(2 * rows * V + k * V + (k + 1) * A + (2 * V + 2 * A if rejects else 0)) * s,
               syncs=(2 * k + 2 + rejects) * s, note="expf, float products")
    return out


def a79(s, k, rejects=0):
    """A79 certificate route, ideal hits (cycle/a79/cost.py). Published for k=3."""
    phases = [4 * s, 8 * s, 12 * s] * k
    for i in range(0, s, 3):
        b = min(3, s - i)
        h = rejects * b
        phases += [28 * b, 32 * b]
        if h:
            phases += [8 * h]
        phases += [4 * (b + h)]
    out = score(phases)
    out.update(copies=(2 * k + 1) * V * 4 * s, exps=(2 * k + 1) * V * s,
               scans=None, syncs=(k + 1) * s, note="local work not published")
    return out


def a88(s, k, route, rejects=0):
    """A88 ordered-fold route (cycle/a88/cost.py), generalized from k=3 to k."""
    def fold(n, first):
        if route == "carry":
            return [n * first, n * 8, n * 8]
        return [n * first, n * 24] + ([n * 8] if route == "miss" else [])
    stages = []
    for i in range(0, s, 4):
        b = min(s - i, 4)
        stages += ([8 * b] + fold(b, 8) + fold(b, 12) + [12 * b]) * k
    stages += ([8 * (k + 1)] + fold(k + 1, 16) + fold(rejects + 1, 12)
               + [4 * (rejects + 1)]) * s
    out = score(stages)
    out.update(copies=(2 * k + 1) * V * 4 * s, exps=(2 * k + 1) * V * s,
               scans=None, syncs=(k + 1) * s, note="local work not published")
    return out


def parse(log):
    """Measured v02 rows, keyed by (s, k, fixture)."""
    out = {}
    for line in log.splitlines():
        m = re.match(r"S(\d+) K(\d+) (hit|rej) (.*)", line)
        if not m:
            continue
        row = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", m.group(4))}
        out[(int(m.group(1)), int(m.group(2)), m.group(3))] = row
    return out


def run_probe():
    proc = subprocess.run(["taskset", "-c", "2", "bash", "run.sh", "normal"],
                          cwd=HERE, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit("probe failed")
    return proc.stdout


def table(title, rows):
    print(title)
    head = ("route", "rounds", "bytes/rank", "bytes agg", "copies", "exps", "scans", "waits")
    widths = [30, 7, 11, 12, 11, 10, 11, 6]
    print("  " + " ".join(h.rjust(w) for h, w in zip(head, widths)))
    for name, r in rows:
        cells = [name, r["rounds"],
                 r["bytes_rank"] or "-", r["bytes_agg"], r.get("copies") or "-",
                 r.get("exps") or "-", r.get("scans") or "-", r.get("syncs") or "-"]
        print("  " + " ".join(str(c).rjust(w) for c, w in zip(cells, widths)))
    print()


def main():
    log = open(sys.argv[1]).read() if len(sys.argv) > 1 else run_probe()
    measured = parse(log)
    if len(measured) != 8:
        raise SystemExit("expected 8 measured rows, got %d" % len(measured))
    for s in (1, 8):
        for k in (3, 8):
            rows = []
            for fixture, label in (("hit", "v02 all accepted (measured)"),
                                   ("rej", "v02 one rejection (measured)")):
                m = measured[(s, k, fixture)]
                rows.append((label, dict(rounds=m["rounds"], bytes_rank=m["bytes_rank"],
                                         bytes_agg=m["bytes_agg"], copies=m["copies"],
                                         exps=m["exps"], scans=m["visits"],
                                         syncs=m["syncs"])))
            rows.append(("dense cyclic (modelled)", dense(s, k)))
            rows.append(("current device h=0 (modelled)", device(s, k, 0)))
            rows.append(("current device h=1 (modelled)", device(s, k, 1)))
            rows.append(("A88 hit (modelled)", a88(s, k, "hit")))
            rows.append(("A88 all miss (modelled)", a88(s, k, "miss")))
            if k == 3:
                rows.append(("A79 hit (modelled)", a79(s, k)))
            table("S%d K%d" % (s, k), rows)
            hit = measured[(s, k, "hit")]
            rej = measured[(s, k, "rej")]
            print("  v02 inline/allgather rounds: hit %d/%d, rej %d/%d"
                  % (hit["inline"], hit["allgather"], rej["inline"], rej["allgather"]))
            print("  v02 certificates: hit %d certified, %d missed, %d repairs, %d packet misses"
                  % (hit["cert_hit"], hit["cert_miss"], hit["repairs"], hit["packet_miss"]))
            print("  scans are aggregate over ranks; the dense route does its work on one rank.")
            print("  A88 and A79 publish no scan count; their copies, exps and waits follow A88's own figures.")
            print()
    print("Falsifiable conditions (measurements, not claims)")
    print("  Let R = cost of one synchronous exchange, B = cost of one aggregate payload")
    print("  byte, E = cost of one host exp and W = cost of one vocabulary element visit,")
    print("  and take the S1 K3 all-accepted row. The route wins on the decision stage iff")
    print("    7*R < (7239776-1176)*B + (13*V-7*V)*E + (72*V-14*V)*W,")
    print("  i.e. the seven extra exchanges cost less than the payload, the host exps and")
    print("  the element visits the dense route pays. Staging is identical on both sides")
    print("  and cancels. A 3x decision-stage win needs the same inequality with the dense")
    print("  side multiplied by 2/3. Nothing here measures R, B, E or W, and no round count")
    print("  above is a hardware latency.")


if __name__ == "__main__":
    main()
