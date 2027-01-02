#!/usr/bin/env python3
"""B03 result tables. Logical read counts only; never a speed claim."""
import oracle as o


def fmt(x):
    return f"{x:,}"


def table_decode():
    print("== 1/2/4/8 sessions, plain decode (one row per session per step) ==")
    print(f"{'S':>3} {'mode':<9} {'path':<8} {'routed':>7} {'shared':>7} "
          f"{'reads/tok':>10} {'MiB/rank':>9}")
    for S in (1, 2, 4, 8):
        for mode in ("uniform", "zipf", "skew", "disjoint"):
            rows = list(range(S))
            if mode == "disjoint" and S * o.TOPK > o.EXPERTS:
                continue
            routes = o.gen_routes(S, mode, seed=1)
            plan = o.plan_actual(rows, routes)
            r = o.executed_reads(plan)
            tot = r["routed_reads"] + r["shared_reads"]
            mib = o.read_bytes(r) / 2**20
            print(f"{S:>3} {mode:<9} {plan[0].path:<8} {r['routed_reads']:>7} "
                  f"{r['shared_reads']:>7} {tot / S:>10.2f} {mib:>9.1f}")
    print()


def table_verify():
    print("== 8 sessions with a drafter (rows = 8*(D+1)) ==")
    print(f"{'D':>3} {'rows':>5} {'mode':<9} {'path':<8} {'routed':>7} "
          f"{'shared':>7} {'ESRS routed':>12} {'ESRS shared':>12}")
    for D in (0, 3, 7, 8, 15):
        n = 8 * (D + 1)
        for mode in ("uniform", "skew"):
            rows = list(range(n))
            routes = o.gen_routes(n, mode, seed=1)
            a = o.executed_reads(o.plan_actual(rows, routes))
            e = o.executed_reads(o.plan_esrs(rows, routes, r_max=256))
            path = o.plan_actual(rows, routes)[0].path
            print(f"{D:>3} {n:>5} {mode:<9} {path:<8} {a['routed_reads']:>7} "
                  f"{a['shared_reads']:>7} {e['routed_reads']:>12} "
                  f"{e['shared_reads']:>12}")
    print()


def table_prefill():
    print("== one 4096-row grouped chunk, per rank ==")
    print(f"{'mode':<9} {'R_max':>6} {'routed':>7} {'shared':>7} {'MiB':>9} "
          f"{'vs actual':>10} {'max stage':>10}")
    for mode in ("uniform", "zipf", "skew"):
        rows = list(range(4096))
        routes = o.gen_routes(4096, mode, seed=1)
        a = o.executed_reads(o.plan_actual(rows, routes))
        ab = o.read_bytes(a)
        sk_a = o.block_skew(o.plan_actual(rows, routes))
        print(f"{mode:<9} {'actual':>6} {a['routed_reads']:>7} "
              f"{a['shared_reads']:>7} {ab / 2**20:>9.1f} {'1.00x':>10} "
              f"{sk_a[1]:>10}")
        for rmax in (64, 128, 256, 1024):
            plan = o.plan_esrs(rows, routes, r_max=rmax)
            e = o.executed_reads(plan)
            eb = o.read_bytes(e)
            sk = o.block_skew(plan)
            print(f"{'':<9} {rmax:>6} {e['routed_reads']:>7} "
                  f"{e['shared_reads']:>7} {eb / 2**20:>9.1f} "
                  f"{ab / eb:>9.2f}x {sk[1]:>10}")
    print()


def table_skew_sensitivity():
    print("== grouped routed tile re-reads vs route concentration (4096 rows) ==")
    print(f"{'alpha':>6} {'distinct':>9} {'actual routed':>14} "
          f"{'ESRS-256 routed':>16} {'ratio':>7}")
    for alpha in (0.0, 0.5, 0.8, 1.1, 1.5, 2.0):
        rows = list(range(4096))
        routes = o.gen_routes(4096, "zipf", seed=1, alpha=alpha)
        a = o.executed_reads(o.plan_actual(rows, routes))
        e = o.executed_reads(o.plan_esrs(rows, routes, r_max=256))
        print(f"{alpha:>6.1f} {a['distinct_experts']:>9} "
              f"{a['routed_reads']:>14} {e['routed_reads']:>16} "
              f"{a['routed_reads'] / e['routed_reads']:>6.2f}x")
    print()


if __name__ == "__main__":
    table_decode()
    table_verify()
    table_prefill()
    table_skew_sensitivity()
