#!/usr/bin/env python3
"""Cross-variant comparison for the c09 reproducer.

Required (counted in FAILURES):
  1. every variant: deferred execution == immediate execution, no stream hazard
  2. every variant agrees with base on return code and fabric_fatal
  3. every variant agrees with base on the stderr line once the chunk index is
     normalised (the chunk index legitimately changes when c05-r2 shrinks the wire)
  4. wire + device arrays agree with the reference for the spec's wire mode
  5. on a clean dead spec, base and c05r2 really do differ (the saving is real)
Informational (reported, not counted): raw stderr differences and the
base-vs-c05r2 normalised-stderr comparison, which c05-r2 alone does not satisfy.
"""
import os, sys

ORDER = ["base", "c05r2", "c08", "combined"]

def parse(path):
    out, spec = {}, None
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("SPEC "):
            spec = line.split()[1]
            out[spec] = {"meta": dict(kv.split("=", 1) for kv in line.split()[2:])}
        elif line.startswith("V "):
            toks = line.split()
            f = dict(kv.split("=", 1) for kv in toks[2:] if "=" in kv)
            i = line.find("errtxt=")
            if i >= 0:
                f["errtxt"] = line[i + 7:]
            out[spec][toks[1]] = f
    return out

def dead_wire(name):
    return name in ("c05r2", "combined") or name.startswith("mut_")

def state(f):
    return (f["wire"], f["wn"], f["topk"], f["cand"])

def rc(f):
    return (f["ret"], f["fatal"])

def main():
    logdir = sys.argv[1]
    logs = {v: parse(os.path.join(logdir, v + ".log")) for v in ORDER}
    specs = list(logs["base"].keys())
    fails, notes = [], []

    def check(ok, what):
        if not ok:
            fails.append(what)
            print("  FAIL " + what)

    print("== per-call joint accounting (summed over 3 ranks, 601 rows) ==")
    print("%-20s %-9s %5s %5s %5s %10s %10s %10s" %
          ("spec", "variant", "sync", "c1", "c2", "d2h", "h2d", "d2d"))
    for sp in specs:
        for v in ORDER:
            f = logs[v][sp][v]
            print("%-20s %-9s %5s %5s %5s %10s %10s %10s" %
                  (sp, v, f["sync"], f["c1"], f["c2"], f["d2h"], f["h2d"], f["d2d"]))
    print()

    print("== required checks ==")
    for sp in specs:
        meta = logs["base"][sp]["meta"]
        dead = meta["dead"] == "1"
        clean = (meta["yoco"] == "1" and dead)
        b = logs["base"][sp]["base"]
        print("-- " + sp)
        for v in ORDER:
            f = logs[v][sp][v]
            check(f["eq"] == "1", f"{sp}/{v}: deferred == immediate")
            check(f["nohaz"] == "1", f"{sp}/{v}: no stream-ordering hazard")
            check(rc(f) == rc(b), f"{sp}/{v}: return code + fabric_fatal == base")
            if v == "c05r2":
                # c05-r2 is an input, not the deliverable. Its diagnostic deviation is
                # reported, not counted as a c09 failure.
                if f["errn"] != b["errn"]:
                    notes.append(f"{sp}: INPUT c05-r2 does not preserve the diagnostic "
                                 f"(its local= field changes); the combined patch does")
            else:
                check(f["errn"] == b["errn"],
                      f"{sp}/{v}: stderr == base (chunk index normalised)")
        for v in ORDER:
            ref = "c05r2" if (dead and dead_wire(v)) else "base"
            check(state(logs[v][sp][v]) == state(logs[ref][sp][ref]),
                  f"{sp}/{v}: wire+device == {ref}")
        if clean:
            check(state(b) != state(logs["c05r2"][sp]["c05r2"]),
                  f"{sp}: base and c05r2 differ on the wire (dead saving is real)")
        c5 = logs["c05r2"][sp]["c05r2"]
        if c5["err"] != b["err"]:
            notes.append(f"{sp}: raw stderr differs between wire modes (chunk index only)")

    print()
    print("== informational ==")
    for n in notes:
        print("  note " + n)
    print()
    print("FAILURES=%d" % len(fails))
    for f in fails:
        print("  " + f)
    return 1 if fails else 0

sys.exit(main())
