#!/usr/bin/env python3
"""E06 driver: inventory, exhaustive cut search, verification, controls.

Run:  taskset -c 2 python3 work/e06/e06_run.py [--public DIR] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import sys

from e06_inventory import (
    DEFAULT_ROW_MODEL, GIB, ROW_MODELS, build_inventory, state_bytes,
)
from e06_layouts import (
    layout_ep, layout_pipeline, layout_pipeline_stream_split, layout_tp,
)
from e06_solver import (
    Cfg, block_cost_table, floor_bytes, peak_memory, pipeline_eval, step_cost,
)
from e06_verify import row_model_audit, verify

PUBLIC = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/public"


def hrd(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 66 - len(title)))


def search(inv, cfg: Cfg) -> tuple[int, int, int, dict]:
    tbl = block_cost_table(inv, cfg)
    best = None
    n_feasible = 0
    for c1 in range(len(inv.blocks) - 1):
        for c2 in range(c1 + 1, len(inv.blocks) - 1):
            for mr in range(cfg.ranks):
                step, peak = pipeline_eval(inv, cfg, [c1, c2], mr, tbl)
                if max(peak.values()) > cfg.budget_bytes:
                    continue
                n_feasible += 1
                mx = max(step.values())
                if best is None or mx < best[0]:
                    best = (mx, c1, c2, mr)
    return best + ({"feasible": n_feasible},)


def describe(inv, pl, cfg: Cfg) -> dict:
    c = step_cost(inv, pl, cfg)
    m = peak_memory(inv, pl, cfg)
    return {
        "name": pl.name,
        "legal": None,
        "step_bytes_per_rank": c.per_rank,
        "step_detail": c.detail,
        "step_total": c.total,
        "step_max": max(c.per_rank.values()),
        "static_gib": {r: round(m.static[r] / GIB, 3) for r in m.static},
        "peak_gib": {r: round(m.peak[r] / GIB, 3) for r in m.peak},
        "peak_parts": {r: {k: round(v / GIB, 4) for k, v in m.parts[r].items()}
                       for r in m.parts},
        "link_bytes_per_token": {f"{a}->{b}": v for (a, b), v in sorted(pl.links.items())},
        "link_bytes_per_token_total": sum(pl.links.values()),
        "serial_hops": pl.serial_hops,
        "notes": pl.notes,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", default=PUBLIC)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    inv = build_inventory(args.public)
    out: dict = {"row_model": DEFAULT_ROW_MODEL}

    hrd("1. inventory (headers + params.json only)")
    p = inv.params
    print(f"tensors {len(inv.tensors)}  bytes {inv.total_bytes} "
          f"({inv.total_bytes / GIB:.3f} GiB)")
    print(f"blocks {len(inv.blocks)}  pattern {p['hybrid_layer_pattern']!r}")
    kinds = {}
    for b in inv.blocks:
        kinds[(b.mixer, b.ffn)] = kinds.get((b.mixer, b.ffn), 0) + 1
    for k, v in sorted(kinds.items()):
        print(f"  {k[0]:4s} mixer + {k[1]:5s} ffn : {v:2d} blocks")
    print(f"  MTP block: mixer={inv.mtp_block.mixer} ffn={inv.mtp_block.ffn} "
          f"{inv.mtp_block.nbytes / GIB:.3f} GiB")
    print(f"  globals {len(inv.globals_)} tensors, vision {len(inv.vision)} tensors "
          f"({sum(t.nbytes for t in inv.vision.values()) / GIB:.3f} GiB)")

    hrd("2. per-token / per-sequence state rows (row model audit)")
    cfg0 = Cfg()
    audit = row_model_audit(inv, cfg0, cfg0.sessions, cfg0.ctx)
    for name, d in audit.items():
        flag = "  <-- INVALID CONTROL" if name == "fp8_noscale" else ""
        print(f"  {name:20s} kv_row {d['kv_row_bytes']:5d} B  "
              f"indexer_row {d['indexer_row_bytes']:4d} B  "
              f"state@8x409600 {d['state_gib']:8.3f} GiB{flag}")
    base = audit[DEFAULT_ROW_MODEL]["state_gib"]
    bad = audit["fp8_noscale"]["state_gib"]
    print(f"  omitting the row scales understates the resident state by "
          f"{base - bad:.3f} GiB ({100 * (base - bad) / base:.2f}%) at 8x409600")
    out["row_model_audit"] = audit

    hrd("3. exhaustive three-rank pipeline search (cut pairs x MTP rank)")
    res = {}
    for label, sessions, ctx in (("8x409600", 8, 409600),
                                 ("1x1048576", 1, 1048576),
                                 ("8x1048576", 8, 1048576)):
        cfg = Cfg(sessions=sessions, ctx=ctx)
        mx, c1, c2, mr, meta = search(inv, cfg)
        fl = floor_bytes(inv, cfg)["total"] / cfg.ranks
        print(f"  {label:11s} best cuts [{c1},{c2}] mtp_rank {mr}  "
              f"max step {mx / 1e9:8.3f} GB  floor {fl / 1e9:8.3f} GB  "
              f"efficiency {100 * fl / mx:5.1f}%  feasible cut pairs "
              f"{meta['feasible']}")
        res[label] = {"cuts": [c1, c2], "mtp_rank": mr,
                      "max_step_bytes": mx, "floor_bytes": fl}
    out["search"] = res

    hrd("4. candidate layouts at 8 x 409600 (verified independently)")
    cfg = Cfg()
    floor = floor_bytes(inv, cfg)["total"] / cfg.ranks
    print(f"  placement-independent floor: {floor / 1e9:.3f} GB per rank per step")
    cands = [
        ("pipeline (search winner)", lambda: layout_pipeline(inv, cfg, [19, 34], 1)),
        ("pipeline, MTP streamed embed",
         lambda: layout_pipeline(inv, cfg, [19, 34], 1, "stream")),
        ("pipeline, MTP on rank 2", lambda: layout_pipeline(inv, cfg, [19, 34], 2)),
        ("EP, trunk replicated", lambda: layout_ep(inv, cfg, None, 2)),
        ("EP, trunk pipelined", lambda: layout_ep(inv, cfg, [19, 34], 2)),
        ("TP=3 aligned ragged", lambda: layout_tp(inv, cfg)),
        ("CONTROL TP=3 equal, drop remainder",
         lambda: layout_tp(inv, cfg, align=1, drop_remainder=True)),
        ("CONTROL TP=3 equal, remainder to last",
         lambda: layout_tp(inv, cfg, align=1)),
        ("CONTROL pipeline, 1 stream per rank",
         lambda: layout_pipeline_stream_split(inv, cfg, [19, 34], 1)),
    ]
    table = []
    for label, fn in cands:
        pl = fn()
        d = describe(inv, pl, cfg)
        v = verify(inv, pl, cfg)
        d["legal"] = v.ok
        d["violations"] = len(v.violations)
        d["violation_kinds"] = sorted({m.split()[0] for m in v.violations})
        table.append(d)
        mark = "LEGAL  " if v.ok else "REJECT "
        print(f"  {mark} {label:38s} max {d['step_max'] / 1e9:8.3f} GB  "
              f"eff {100 * floor / d['step_max']:5.1f}%  peak "
              f"{max(d['peak_gib'].values()):7.2f} GiB  hops {d['serial_hops']:4d}  "
              f"link {d['link_bytes_per_token_total'] / 1024:9.1f} KiB/tok  "
              f"viol {d['violations']}")
    out["layouts"] = table

    hrd("5. winning placement detail")
    win = table[0]
    print(f"  {win['name']}")
    for r in range(cfg.ranks):
        d = win["step_detail"][r]
        print(f"  rank {r}: step {win['step_bytes_per_rank'][r] / 1e9:8.3f} GB  "
              + "  ".join(f"{k} {v / 1e9:7.3f}" for k, v in d.items()))
        print(f"          static {win['static_gib'][r]:7.2f} GiB  peak "
              f"{win['peak_gib'][r]:7.2f} GiB  parts "
              + "  ".join(f"{k} {v:7.3f}" for k, v in
                          win['peak_parts'][r].items()))
    print("  links (bytes per token):")
    for k, v in win["link_bytes_per_token"].items():
        print(f"    {k}: {v}")
    print(f"  serial messages per token on the critical path: "
          f"{win['serial_hops']}")
    for n in win["notes"]:
        print(f"  note: {n}")

    hrd("6. per-rank block inventory of the winner")
    stage = []
    for b in range(len(inv.blocks)):
        s = 0
        for c in (19, 34):
            if b > c:
                s += 1
        stage.append(s)
    for r in range(cfg.ranks):
        bs = [b for b in inv.blocks if stage[b.index] == r]
        print(f"  rank {r}: blocks {bs[0].index}..{bs[-1].index} ({len(bs)})  "
              f"mqa {sum(b.mixer == 'mqa' for b in bs)}  "
              f"moe {sum(b.ffn == 'moe' for b in bs)}  "
              f"dense {sum(b.ffn == 'dense' for b in bs)}  "
              f"mixer-only {sum(b.ffn == 'none' for b in bs)}  "
              f"weights {sum(b.nbytes for b in bs) / GIB:.3f} GiB"
              + ("  + MTP block" if r == 1 else ""))

    hrd("7. 1M context")
    for label, sessions, ctx in (("1x1048576", 1, 1048576),
                                 ("8x1048576", 8, 1048576)):
        c2 = Cfg(sessions=sessions, ctx=ctx)
        fl = floor_bytes(inv, c2)["total"] / c2.ranks
        for tag, cuts, mr in (("8x409600 winner", [19, 34], 1),
                              ("re-optimised", res[label]["cuts"],
                               res[label]["mtp_rank"])):
            pl = layout_pipeline(inv, c2, cuts, mr)
            v = verify(inv, pl, c2)
            d = describe(inv, pl, c2)
            print(f"  {label:11s} {tag:18s} cuts {cuts} mtp{mr} legal={v.ok}  "
                  f"max step {d['step_max'] / 1e9:8.3f} GB  eff "
                  f"{100 * fl / d['step_max']:5.1f}%  peak "
                  f"{max(d['peak_gib'].values()):7.2f} GiB  static "
                  f"{max(d['static_gib'].values()):7.2f} GiB")
            if not v.ok:
                for m in v.violations[:3]:
                    print("    ", m)

    hrd("8. activation-scratch sensitivity (the sparse-gather workspace is not "
        "in the supplied excerpts)")
    for gw in (0, 2048, 8192, 32768):
        c3 = Cfg(gather_workspace_tokens=gw)
        pl = layout_pipeline(inv, c3, [19, 34], 1)
        v = verify(inv, pl, c3)
        m = peak_memory(inv, pl, c3)
        print(f"  gather_workspace_tokens {gw:6d}: scratch "
              f"{max(m.parts[r]['scratch'] for r in range(3)) / GIB:7.3f} GiB  "
              f"peak {max(m.peak.values()) / GIB:7.2f} GiB  legal={v.ok}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1, default=str)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
