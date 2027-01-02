#!/usr/bin/env python3
"""Bandwidth-conditioned decode floor from the accounting JSON.

L1 arithmetic only.  A lockstep 3-rank step finishes when the *slowest* rank
finishes, so step time = max(rank bytes) / per-node read bandwidth.  No
latency, no RDMA, no compute, no cache reuse, no kernel efficiency is modelled,
so every speed here is an upper bound, never a measurement.
Usage: python3 decode_floor.py out.json --node-gbs 180
"""
import json
import sys


def main():
    path = sys.argv[1]
    node = float(sys.argv[sys.argv.index("--node-gbs") + 1]) if "--node-gbs" in sys.argv else 180.0
    d = json.load(open(path))
    step = d["per_step"]
    gb = 1e9
    print(f"per-node read bandwidth assumed: {node:g} GB/s x 3 ranks (UNMEASURED)")
    print(f"{'B':>4} {'cluster GB/step':>16} {'max rank GB':>12} {'ms/step':>9} "
          f"{'agg tok/s':>10} {'each tok/s':>11} {'GB/token':>9}")
    rows = {}
    for b in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        cl = step["cluster_bytes_per_step_expected"][str(b)]
        rk = max(step["per_rank_bytes_per_step_expected"][str(b)])
        ms = rk / node / 1e6
        rows[b] = (cl, rk, ms)
        print(f"{b:>4} {cl/gb:>16.2f} {rk/gb:>12.2f} {ms:>9.1f} "
              f"{b*1e3/ms:>10.1f} {1e3/ms:>11.2f} {cl/b/gb:>9.2f}")
    print()
    cl8, rk8, ms8 = rows[8]
    print(f"8 sessions, one token each per step: {ms8:.1f} ms/step -> "
          f"{8e3/ms8:.1f} tok/s aggregate, {1e3/ms8:.2f} tok/s each")
    print(f"  40 tok/s each needs {rk8/0.025/gb:.0f} GB/s per node "
          f"= {rk8/0.025/gb/node:.2f}x the placeholder")
    cl1, rk1, ms1 = rows[1]
    print(f"solo: {ms1:.1f} ms/step -> {1e3/ms1:.2f} tok/s; 100 tok/s needs "
          f"{rk1/0.01/gb:.0f} GB/s per node = {rk1/0.01/gb/node:.2f}x")
    print()
    extra = step["mtp_bytes_per_draft_step_fixed"] * step["mtp_depth"]
    print(f"MTP depth {step['mtp_depth']} adds {extra/gb:.2f} GB/step of fixed "
          f"MTP-block + head re-reads, before any draft expert reads")
    print()
    print("resident per rank (weights + KV only; no scratch, no OS, no RDMA buffers):")
    w = d["three_rank_plan"]["per_rank_static_bytes"][0] / 2 ** 30
    for s in ("1", "2", "4", "8"):
        row = d["sessions"][s]
        print(f"  {s} sessions: weights {w:.2f} GiB + KV {row['kv_fp8']/2**30:.2f} GiB"
              f" = {row['weights_rank0_plus_kv_fp8']/2**30:.2f} GiB"
              f" (with MTP KV {row['weights_rank0_plus_kv_fp8_plus_mtp']/2**30:.2f} GiB)")
    r8 = step["per_rank_bytes_per_step_expected"]["8"]
    print()
    print(f"imbalance: static {d['three_rank_plan']['imbalance_max_over_min']:.4f}x, "
          f"per-step traffic at B=8 {max(r8)/min(r8):.4f}x")


if __name__ == "__main__":
    main()