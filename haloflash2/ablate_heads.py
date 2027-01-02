#!/usr/bin/env python3
"""Zero-OOV Tied384 vs TP3Head768 (and optional Shortlist32K) ablation CLI for HaloFlash-2.

Modes:
  audit          Pure-stdlib roofline, parameter, storage, FLOP, latency & VRAM table across K=10..16.
  synthetic-cpu  Bounded CPU-only head-to-head training & zero-OOV/TP3-merge/selector ablation
                 (uses PyTorch if installed, otherwise the exact NumPy reference implementation).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from haloflash2.config import (
    PRIOR_EARLY_SHORT02_VAL_TAU,
    estimate_haloflash2,
    make_preset_config,
)


def run_audit(k_values: list[int], presets: list[str]) -> dict:
    rows = []
    for preset in presets:
        for k in k_values:
            cfg = make_preset_config(preset, k_slots=k)
            rows.append(estimate_haloflash2(cfg))
    print(
        "| preset | K (B) | zero_oov | params M | storage MB/rank | active MB/rank | "
        "b=1 DRAM-KV ms | b=7 25TF ms | b=7 15TF ms | FP32 AdamW GB | BF16+Master GB |"
    )
    print("|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        b7_15 = r["compute_sensitivity"]["15.00TF"]["b7_base_ms"]
        print(
            f"| {r['name']} | {r['k_slots']} ({r['block_size']}) | "
            f"{'yes' if r['zero_oov'] else 'no'} | {r['total_params_M']:.2f} | "
            f"{r['storage_MB']:.2f} | {r['active_MB']:.2f} | "
            f"{r['est_b1_dram_kv_ms']:.3f} | {r['est_b7_ms']:.3f} | "
            f"{b7_15:.3f} | {r['vram_fp32_GB']:.2f} | {r['vram_bf16_master_GB']:.2f} |"
        )
    return {
        "mode": "audit",
        "prior_early_short02_val_tau": PRIOR_EARLY_SHORT02_VAL_TAU,
        "rows": rows,
    }


def run_synthetic_cpu(seed: int, epochs: int) -> dict:
    from haloflash2.ref_numpy import run_synthetic_head_ablation_numpy

    result = run_synthetic_head_ablation_numpy(seed=seed, epochs=epochs)
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HaloFlash-2 Tied384 vs TP3Head768 zero-OOV ablation")
    parser.add_argument("--mode", choices=("audit", "synthetic-cpu"), default="audit")
    parser.add_argument("--k-slots", type=str, default="10,12,15,16")
    parser.add_argument(
        "--presets",
        type=str,
        default="full_tied_384,full_tp3_768,shortlist32k",
    )
    parser.add_argument("--seed", type=int, default=20260410)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)

    if args.mode == "audit":
        ks = [int(x.strip()) for x in args.k_slots.split(",") if x.strip()]
        ps = [x.strip() for x in args.presets.split(",") if x.strip()]
        payload = run_audit(ks, ps)
    else:
        payload = run_synthetic_cpu(seed=args.seed, epochs=args.epochs)

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
