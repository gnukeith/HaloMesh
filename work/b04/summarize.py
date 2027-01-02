#!/usr/bin/env python3
"""Print compact tables from the JSON written by ppr_model.py --mode all --json."""
import json
import sys


def row(*cells, widths=None):
    widths = widths or [26, 10, 10, 10, 10, 10, 10, 10, 40]
    out = []
    for c, w in zip(cells, widths):
        s = str(c)
        out.append(s[:w].ljust(w))
    return " ".join(out)


def main(path):
    rep = json.load(open(path))
    c = rep["constants"]
    print("== constants ==")
    for k in sorted(c):
        print(f"  {k:24s} {c[k]}")
    print()
    print("== admission frontier (pool 37701 pages, session = 409600+8192 tokens) ==")
    print(row("policy", "sess", "shared", "admit", "refuse", "done", "midstep", "evict", "violations"))
    for f in rep["frontier"]:
        if "error" in f:
            print(row(f.get("policy", "?"), f.get("sessions", "?"),
                      f.get("shared_prefix_tokens", "?"), "ERR", f["error"], "", "", "", ""))
            continue
        print(row(f["policy"], f["sessions"], f["shared_prefix_tokens"], f["admitted"],
                  f["refused"], f["completed"], f["midstep_failures"], f["cp_evictions"],
                  ",".join(f["violations"]) or "-"))
    print()
    print("== cache pressure: 8 warm sessions retained, then 4 more arrive ==")
    print(row("policy", "free_warm", "admit", "refuse", "done", "midstep", "evict", "evict_pg", "violations"))
    for f in rep["cache_pressure"]:
        print(row(f["policy"], f["free_after_warm"], f["admitted"], f["refused"],
                  f["completed"], f["midstep_failures"], f["cp_evictions"],
                  f["cp_evicted_pages"], ",".join(f["violations"]) or "-"))
    print()
    print("== speculative overhang ==")
    for f in rep["spec_rollback"]:
        print(f"  {f['policy']:22s} mid_ok={f['spec_step_mid_ok']!s:5s} "
              f"edge_ok={f['spec_step_edge_ok']!s:5s} rollback_pages={f['rollback_pages_released']:3d} "
              f"outside_reservation={f['growth_outside_reservation']} "
              f"violations={f['violations'] or '-'}")
    print()
    print("== tail / attach ==")
    for f in rep["tail_attach"]:
        print(f"  {f['policy']:22s} unaligned_admitted={f['unaligned_attach_admitted']!s:5s} "
              f"missing_admitted={f['missing_attach_admitted']!s:5s} "
              f"aligned_admitted={f['aligned_attach_admitted']!s:5s} "
              f"violations={f['violations'] or '-'}")
    print()
    print("== untouched shared prefix ==")
    for f in rep["untouched_prefix"]:
        print(f"  {f['policy']:22s} pending_admitted={f['pending_attach_admitted']!s:5s} "
              f"cp_pages={f['cp_pages']:3d} need_pending={f['need_while_pending']} "
              f"reclaim={f['reclaim_succeeded']!s:5s} alive={f['checkpoint_alive']!s:5s} "
              f"need_after={f['need_after_reclaim']} violations={f['violations'] or '-'}")
    print()
    print("== stale snapshot ==")
    for f in rep["stale_snapshot"]:
        print(f"  {f['policy']:22s} fresh={f['fresh_load']!s:5s} stale={f['stale_load']!s:5s} "
              f"violations={f['violations'] or '-'}")
    print()
    print("== cancellation / reordering ==")
    for f in rep["cancel_reorder"]:
        print(f"  {f['policy']:22s} violations={f['violations'] or '-'}")
    print()
    print("== page-class fragmentation (side-cache class) ==")
    for f in rep["fragmentation"]:
        print(f"  {f['policy']:22s} low_free={f['low_class_free']:5d} high_free={f['high_class_free']:5d} "
              f"exact_load={f['exact_load_ok']!s:5s} other_load={f['other_load_ok']!s:5s} "
              f"violations={f['violations'] or '-'}")
    print()
    print("== asymmetric ranks (37701 / 37701 / 20000) ==")
    for f in rep["asymmetric"]:
        print(f"  two_phase={f['two_phase']!s:5s} admitted={f['admitted']:2d} refused={f['refused']:2d} "
              f"divergent={f['divergent_rank_state']!s:5s} midstep={f['midstep_failures']} "
              f"violations={f['violations'] or '-'}")
    print()
    print("== progress separation ==")
    f = rep["progress_separation"]
    print(f"  {f['policy']}: admitted={f['admitted']} reservation_need_pages={f['reservation_need_pages']} "
          f"rows_granted={f['rows_granted']} stepped={f['stepped']} "
          f"safety_violations={f['safety_violations'] or '-'}")
    print()
    print("== host free RAM separation ==")
    f = rep["host_ram_separation"]
    print(f"  {f['policy']}: admitted={f['admitted']} midstep={f['midstep_failures']} "
          f"failed_sequences={f['sequences_that_failed']} violations={f['violations']}")
    print()
    print("== reclaim hazard (snapshot writer busy) ==")
    for f in rep["reclaim_hazard"]:
        print(f"  {f['policy']:22s} admitted={f['final_sequence_admitted']!s:5s} "
              f"finished={f['final_sequence_finished']!s:5s} "
              f"midstep={f['midstep_failures']} retire_fail={f['retire_failures']} "
              f"fabric_fatal={f['fabric_fatal']!s:5s} evictions={f['cp_evictions']} "
              f"violations={f['violations'] or '-'}")
    print()
    print("== negative controls ==")
    for k, v in sorted(rep["negative_controls"]["controls"].items()):
        print(f"  {k:26s} flagged={v['flagged']!s:5s} midstep={v['midstep_failures']:3d} "
              f"probe={v['probe']:28s} {v['violations']}")
    print("  -- design on the same probes --")
    for k, v in sorted(rep["negative_controls"]["design_on_same_probes"].items()):
        print(f"  {k:32s} midstep={v['midstep_failures']} violations={v['violations'] or '-'}")
    print()
    print("== fuzz (12 trials x 120 ops, pool 256, side_cap 64) ==")
    print(row("policy", "trials", "A3", "midstep", "refused", "oracle_ok", "oracle_bad", "overcommit", "violations"))
    for f in rep["fuzz"]:
        v = f["violations"]
        print(row(f["policy"], f["trials"], v.get("A3_overcommit", 0),
                  f["events"].get("midstep_failures", 0),
                  f["events"].get("admission_refused", 0),
                  f"{f['oracle_checks'] - f['oracle_soundness_failures']}/{f['oracle_checks']}",
                  f["oracle_soundness_failures"],
                  f"{f['oracle_overcommit_failures']}/{f['oracle_overcommit_checks']}",
                  ",".join(sorted(v)) or "-"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
