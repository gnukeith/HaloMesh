#!/usr/bin/env python3
"""Neuron D8: deterministic, observable dense/sparse W2 break-even study.

Own synthetic CPU analysis only. No upstream code is executed. All decisions use
prelaunch observables; timing fields are rejected as decision inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

PIN = "d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59"

MX_N = 1536
MX_K = 2400
MX_G = 75
MX_TOP_K = 10
BF_N = 5632
BF_MIN_K = 128
BF_MAX_K = 7552

TIMING_FIELDS = {
    "dense_ms", "gated_ms", "build_ms", "speedup", "dense_mean",
    "gated_mean", "t_dense_ms", "t_sparse_ms", "t_collect_ms",
    "dense_proj_ms", "gated_proj_ms", "dense_reduce_ms",
    "gated_reduce_ms", "median", "elapsed", "timing", "measured_ms",
    "seconds",
}

ALLOWED_FEATURE_KEYS = {
    "family", "variant", "arithmetic", "N", "K", "G", "U", "M", "T",
    "top_k", "dense_bytes", "sparse_bytes", "zero_frac", "active_union",
    "active_pairs", "active_groups", "imbalance_factor", "wave_work",
    "counts_by_entry", "force_any", "unsafe_any", "replay_risk",
    "all_scales_normal", "builder_error", "route_entries", "token_counts",
    "split_imbalance", "weight_bytes", "payload_invertible",
}


class RuleError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs(root: Path) -> dict:
    manifest = root / "manifest.sha256"
    manifest_hash = sha256_file(manifest)
    if manifest_hash != PIN:
        raise RuleError(f"manifest pin mismatch: {manifest_hash}")
    allowed = []
    excluded_prior = 0
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        rel = rel.strip()
        if rel.startswith("./"):
            rel = rel[2:]
        if rel == "prior" or rel.startswith("prior/"):
            excluded_prior += 1  # excluded by assignment; never opened
            continue
        if not (rel in ("brief.md", "params.json") or
                (rel.endswith(".txt") and "/" not in rel) or
                rel.startswith("src/") or rel.startswith("runs/")):
            raise RuleError(f"unexpected manifest path {rel}")
        actual = sha256_file(root / rel)
        if actual != digest:
            raise RuleError(f"hash mismatch for {rel}")
        allowed.append({"path": rel, "sha256": digest})
    return {
        "manifest_pin": manifest_hash,
        "verified_non_prior_files": len(allowed),
        "excluded_prior_manifest_entries": excluded_prior,
        "files": allowed,
    }


# ---------------------------------------------------------------------------
# Parsing and compatible-control normalization
# ---------------------------------------------------------------------------

KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")


def _num(v: str):
    try:
        if re.fullmatch(r"[+-]?\d+", v):
            return int(v)
        return float(v)
    except ValueError:
        return v


def _kvs(line: str) -> dict:
    out = {}
    for k, v in KV_RE.findall(line):
        out[k] = _num(v)
    return out


def parse_mxfp4_file(path: Path, variant: str, split: str) -> list[dict]:
    text = path.read_text().splitlines()
    header = {}
    for line in text:
        if line.startswith("BENCH_DEVICE"):
            header.update(_kvs(line))
    recs = []
    for line in text:
        if not line.startswith("RESULT "):
            continue
        kv = _kvs(line)
        parity_ok = (
            kv.get("parity_diffs", 1) == 0 and kv.get("err", 1) == 0
            and kv.get("build_err", 0) == 0 and kv.get("verdict") == "PASS"
        )
        dense_ms = float(kv["dense_ms"])
        gated_ms = float(kv["gated_ms"])
        build_ms = float(kv["build_ms"])
        dense_bytes = int(kv["dense_bytes"])
        gated_bytes = int(kv["gated_bytes"])
        rec = {
            "family": "mxfp4",
            "variant": variant,
            "arithmetic": "mxfp4_g_tree_16_8_4_2_1",
            "source": path.name,
            "split": split,
            "M": int(kv["M"]),
            "U": int(kv["U"]),
            "N": int(header.get("N", MX_N)),
            "K": int(header.get("K", MX_K)),
            "G": int(header.get("G", MX_G)),
            "top_k": MX_TOP_K,
            "s": float(kv["s"]),
            "zero_frac": float(kv["zero_frac"]),
            "dense_bytes": dense_bytes,
            "sparse_bytes": gated_bytes,
            "t_dense_ms": dense_ms,
            "t_sparse_kernel_ms": gated_ms,
            "t_collect_ms": build_ms,
            "t_sparse_ms": gated_ms + build_ms,       # charged collection
            "t_dense_mean_ms": float(kv["dense_mean"]),
            "t_sparse_mean_ms": float(kv["gated_mean"]),
            "reported_speedup": float(kv["speedup"]),
            "parity_ok": parity_ok,
            "build_err_recorded": "build_err" in kv,
            "compat": {
                "gated_includes_build": False,
                "collection_charged_on_dense": True,
                "host_sync_charged": False,
                "host_launch_gap_charged": False,
                "host_decision_charged": False,
                "bench_reps": int(header.get("reps", 0)),
                "flush_mb": int(header.get("flush_mb", 0)),
            },
            "raw": kv,
        }
        recs.append(rec)
    return recs


def parse_bf16_v2_file(path: Path, split: str) -> list[dict]:
    text = path.read_text().splitlines()
    header = {}
    for line in text:
        if line.startswith("BENCH_DEVICE"):
            header.update(_kvs(line))
    recs = []
    for line in text:
        if not line.startswith("POINT "):
            continue
        kv = _kvs(line)
        parity_ok = (
            kv.get("dense_vs_gated_diffs", 1) == 0
            and kv.get("oracle_diffs", 1) == 0
            and kv.get("list_diffs", 1) == 0
            and kv.get("build_err", 1) == 0
            and kv.get("parity_err", 1) == 0
            and kv.get("timed_err", 1) == 0
            and kv.get("verdict") == "PASS"
        )
        dense_ms = float(kv["dense_ms"])
        gated_ms = float(kv["gated_ms"])
        build_ms = float(kv["build_ms"])
        dense_bytes = int(kv["dense_bytes"])
        gated_bytes = int(kv["gated_bytes"])
        rec = {
            "family": "bf16",
            "variant": "v2",
            "arithmetic": "bf16_splitk16_tree",
            "source": path.name,
            "split": split,
            "K": int(kv["K"]),
            "N": int(kv["N"]),
            "T": int(kv["T"]),
            "s": float(kv["s"]),
            "rho": float(kv["rho"]),
            "active_union": int(kv["active"]),
            "dense_bytes": dense_bytes,
            "sparse_bytes": gated_bytes,
            "t_dense_ms": dense_ms,
            "t_sparse_ms": gated_ms,                  # includes build
            "t_collect_ms": build_ms,
            "t_sparse_kernel_ms": float(kv["gated_proj_ms"]) + float(kv["gated_reduce_ms"]),
            "t_dense_proj_ms": float(kv["dense_proj_ms"]),
            "t_dense_reduce_ms": float(kv["dense_reduce_ms"]),
            "t_dense_mean_ms": float(kv["dense_mean"]),
            "t_sparse_mean_ms": float(kv["gated_mean"]),
            "reported_speedup": float(kv["speedup"]),
            "parity_ok": parity_ok,
            "build_err_recorded": True,
            "compat": {
                "gated_includes_build": True,
                "collection_charged_on_dense": True,
                "host_sync_charged": False,
                "host_launch_gap_charged": False,
                "host_decision_charged": False,
                "bench_reps": int(header.get("reps", 0)),
                "flush_mb": int(header.get("flush_mb", 0)),
            },
            "raw": kv,
        }
        recs.append(rec)
    return recs


def parse_bf16_v1_file(path: Path, split: str) -> list[dict]:
    text = path.read_text().splitlines()
    recs = []
    for line in text:
        if not (line.startswith("K=") and "medians_ms" in line):
            continue
        kv = _kvs(line)
        K = int(kv["K"])
        active = int(kv["active"])
        dense = float(kv["dense"])
        sparse = float(kv["sparse"])
        rec = {
            "family": "bf16",
            "variant": "v1",
            "arithmetic": "bf16_sequential_k",
            "source": path.name,
            "split": split,
            "K": K,
            "N": BF_N,
            "T": int(kv["T"]),
            "s": float(kv["s"]),
            "rho": float(kv["rho"]),
            "active_union": active,
            "dense_bytes": K * BF_N * 2,
            "sparse_bytes": active * BF_N * 2,
            "t_dense_ms": dense,
            "t_sparse_ms": sparse,                    # includes single-wave builder
            "t_collect_ms": None,                     # not reported separately
            "t_sparse_kernel_ms": None,
            "reported_speedup": dense / sparse,
            "parity_ok": kv.get("diffs", 1) == 0,
            "build_err_recorded": False,
            "compat": {
                "gated_includes_build": True,
                "collection_charged_on_dense": None,  # unknown dense-side collect
                "host_sync_charged": False,           # D2H copy/sync excluded
                "host_launch_gap_charged": False,
                "host_decision_charged": False,
                "bench_reps": 12,
                "flush_mb": 64,
                "note": "different arithmetic (sequential-K); host list copy/sync excluded",
            },
            "raw": kv,
        }
        recs.append(rec)
    return recs


def load_all_records(root: Path) -> tuple[list[dict], dict]:
    specs = [
        ("runs/relu2_bitmask_w2_bench.txt", "mxfp4", "v1", "heldout"),
        ("runs/relu2_w2_v2_bench.txt", "mxfp4", "v2", "fit"),
        ("runs/relu2_w2_v3_bench.txt", "mxfp4", "v3", "heldout"),
        ("runs/relu2_w2_v4_bench.txt", "mxfp4", "v4", "heldout"),
        ("runs/bf16_relu2_w2_v2_bench.txt", "bf16v2", "v2", "split_by_T"),
        ("runs/bf16_relu2_w2_bench.txt", "bf16v1", "v1", "heldout"),
        ("runs/w1_relu2_fused_v3_bench.txt", "w1fused", "v3", "aux"),
    ]
    recs = []
    for rel, kind, variant, split in specs:
        path = root / rel
        if not path.exists():
            raise RuleError(f"missing run file {rel}")
        if kind == "mxfp4":
            recs.extend(parse_mxfp4_file(path, variant, split))
        elif kind == "bf16v2":
            rows = parse_bf16_v2_file(path, split)
            for r in rows:
                r["split"] = "fit" if r["T"] == 1 else "heldout"
            recs.extend(rows)
        elif kind == "bf16v1":
            recs.extend(parse_bf16_v1_file(path, split))
    meta = {"w1fused": count_w1fused(root / specs[-1][0])}
    return recs, meta


def count_w1fused(path: Path) -> dict:
    lines = path.read_text().splitlines()
    n = 0
    fails = 0
    build = []
    saved = []
    for line in lines:
        if line.startswith("RESULT "):
            kv = _kvs(line)
            n += 1
            if kv.get("verdict") != "PASS":
                fails += 1
            if "build_ms" in kv:
                build.append(float(kv["build_ms"]))
            if "saved_ms" in kv:
                saved.append(float(kv["saved_ms"]))
    return {"points": n, "fails": fails,
            "build_ms_min": min(build) if build else None,
            "build_ms_max": max(build) if build else None,
            "saved_ms_min": min(saved) if saved else None,
            "saved_ms_max": max(saved) if saved else None}


# ---------------------------------------------------------------------------
# Exact synthetic generator replay (own reimplementation from supplied source)
# ---------------------------------------------------------------------------

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1


def sm64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def gcd_u32(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def mix_u32(i: int) -> int:
    i &= MASK32
    i ^= i >> 16
    i = (i * 0x7FEB352D) & MASK32
    i ^= i >> 15
    i = (i * 0x846CA68B) & MASK32
    i ^= i >> 16
    return i & MASK32


def make_mid_masks_mxfp4(rows: int, K: int, s: float, seed: int) -> list[bytearray]:
    masks = [bytearray(K) for _ in range(rows)]
    if s >= 1.0:
        active = 0
    elif s > 0.0:
        zeros = int(s * float(K) + 0.5)
        active = 0 if zeros >= K else (K - zeros)
    else:
        active = K
    for r in range(rows):
        h0 = sm64(seed ^ ((r * 0x9E3779B97F4A7C15) & MASK64))
        mult = (h0 & 0x7FFFFFFF) | 1
        while gcd_u32(mult, K) != 1:
            mult += 2
        off = sm64((h0 + 7) & MASK64) % K
        m = masks[r]
        for k in range(K):
            pos = (k * mult + off) % K
            if pos < active:
                m[k] = 1
    return masks


def make_route_mxfp4(M: int, top_k: int = MX_TOP_K) -> list[dict]:
    ids = []
    if M == 1 and top_k == 10:
        ids = list(range(10))
    elif M == 4 and top_k == 10:
        ids = list(range(10)) + list(range(10, 20)) + list(range(20, 30)) + \
              list(range(30, 36)) + list(range(4))
    else:
        raise RuleError(f"unsupported replay route M={M}")
    entries: list[dict] = []
    index: dict[int, int] = {}
    for q, eid in enumerate(ids):
        m, sl = divmod(q, top_k)
        if eid not in index:
            index[eid] = len(entries)
            entries.append({"expert_id": eid, "rows": [], "tokens": []})
        entries[index[eid]]["rows"].append(m * top_k + sl)
        entries[index[eid]]["tokens"].append((m, sl))
    return entries


def mxfp4_wave_work(counts: list[int], variant: str) -> tuple[list[int], int, float]:
    """Per-block wave work for one expert; returns (wave_work, max, factor)."""
    A = sum(counts)
    if variant == "v1":
        # v1 waves own disjoint 32-row output tiles and each executes all 32
        # neuron classes: identical work per wave, so class-skew imbalance is 1.
        return [A, A, A, A], A, 1.0
    if variant == "v2":
        waves = []
        for jj in range(4):
            classes = [jj, jj + 16, jj + 8, jj + 24, jj + 4, jj + 20, jj + 12, jj + 28]
            waves.append(sum(counts[j] for j in classes))
        mw = max(waves)
        factor = (4.0 * mw / A) if A else 1.0
        return waves, mw, max(1.0, factor)
    if variant == "v3":
        c0 = sum(counts[0:16])
        c1 = sum(counts[16:32])
        waves = [c0, c1, c0, c1]
        mw = max(c0, c1)
        factor = (2.0 * mw / A) if A else 1.0
        return waves, mw, max(1.0, factor)
    if variant == "v4":
        pair = [counts[p] + counts[p + 16] for p in range(16)]
        order = sorted(range(16), key=lambda p: (-pair[p], p))
        waves = [pair[order[w]] + pair[order[15 - w]] for w in range(8)]
        mw = max(waves)
        factor = (8.0 * mw / A) if A else 1.0
        return waves, mw, max(1.0, factor)
    raise RuleError(f"unknown mxfp4 variant {variant}")


def mxfp4_features(route: list[dict], row_masks: list[bytearray], K: int,
                   N: int = MX_N, variant: str = "v2",
                   force_masks: list[list[int]] | None = None,
                   unsafe_classes: list[int] | None = None) -> dict:
    G = K // 32
    U = len(route)
    total_zero = 0
    total_elems = len(row_masks) * K
    for m in row_masks:
        total_zero += K - sum(m)
    zero_frac = total_zero / total_elems if total_elems else 0.0
    A_total = 0
    Ag_total = 0
    max_wave_sum = 0
    counts_by_entry = []
    wave_work_all = []
    for z, entry in enumerate(route):
        masks = [0] * G
        for g in range(G):
            word = 0
            base = g * 32
            for j in range(32):
                k = base + j
                row_hit = False
                for o in entry["rows"]:
                    if row_masks[o][k]:
                        row_hit = True
                        break
                if row_hit:
                    word |= 1 << j
            if force_masks is not None:
                word |= force_masks[z][g]
            masks[g] = word
        if unsafe_classes is not None and unsafe_classes[z]:
            ub = unsafe_classes[z]
            for g in range(G):
                masks[g] |= ub
        counts = [0] * 32
        for g in range(G):
            w = masks[g]
            if w:
                Ag_total += 1
                x = w
                while x:
                    lsb = x & -x
                    j = lsb.bit_length() - 1
                    counts[j] += 1
                    x ^= lsb
        A = sum(counts)
        A_total += A
        counts_by_entry.append(counts)
        waves, mw, _ = mxfp4_wave_work(counts, variant)
        wave_work_all.append(waves)
        max_wave_sum += mw
    nwaves = 4 if variant in ("v1", "v2") else (2 if variant == "v3" else 8)
    factor = (nwaves * max_wave_sum / A_total) if A_total else 1.0
    if variant == "v1":
        factor = 1.0  # see mxfp4_wave_work: v1 waves differ only by row tile
    gated_bytes = A_total * (N // 2) + Ag_total * N + U * 64 + A_total
    dense_bytes = U * N * (K // 2 + K // 32)
    return {
        "family": "mxfp4",
        "variant": variant,
        "N": N, "K": K, "G": G, "U": U,
        "M": (max(t[0] for e in route for t in e["tokens"]) + 1) if route else 0,
        "top_k": MX_TOP_K,
        "dense_bytes": dense_bytes,
        "sparse_bytes": gated_bytes,
        "zero_frac": zero_frac,
        "active_pairs": A_total,
        "active_groups": Ag_total,
        "imbalance_factor": factor,
        "counts_by_entry": counts_by_entry,
        "wave_work": wave_work_all,
        "force_any": any(any(words) for words in (force_masks or [])),
        "unsafe_any": any(bool(u) for u in (unsafe_classes or [])),
        "replay_risk": False,
        "builder_error": False,
        "all_scales_normal": True,
        "route_entries": len(route),
        "payload_invertible": True,
    }


def make_route_generic(tokens_experts: list[list[int]], top_k: int = MX_TOP_K) -> list[dict]:
    entries: list[dict] = []
    index: dict[int, int] = {}
    for m, experts in enumerate(tokens_experts):
        if len(experts) != top_k:
            raise RuleError("route token must have top_k experts")
        for sl, eid in enumerate(experts):
            if eid < 0 or eid >= 0xFFFF:
                raise RuleError("expert id range")
            if eid not in index:
                index[eid] = len(entries)
                entries.append({"expert_id": eid, "rows": [], "tokens": []})
            entries[index[eid]]["rows"].append(m * top_k + sl)
            entries[index[eid]]["tokens"].append((m, sl))
    return entries


def bf16_activations_masks(K: int, T: int, s: float, rho: float) -> list[bytearray]:
    if not (1 <= T <= 4 and BF_MIN_K <= K <= BF_MAX_K and K % 128 == 0):
        raise RuleError("bf16 shape")
    if not (0.0 <= s <= 1.0 and 0.0 <= rho <= 1.0):
        raise RuleError("bf16 probability")
    masks = [bytearray(K) for _ in range(T)]
    seed = 187

    def draw() -> float:
        nonlocal seed
        seed = (seed + 1) & MASK32
        return float(mix_u32(seed)) * (2.0 ** -32)

    for k in range(K):
        shared = draw() < rho
        live = draw() >= s
        for t in range(T):
            on = live if shared else (draw() >= s)
            if on:
                _ = draw()  # C++ generator also draws v; affects later masks
                masks[t][k] = 1
    return masks


def bf16_features(masks: list[bytearray], K: int, T: int, N: int = BF_N,
                  force: bytearray | None = None, splits: int = 16) -> dict:
    union = bytearray(K)
    total_live = 0
    token_counts = []
    for m in masks:
        c = sum(m)
        token_counts.append(c)
        total_live += c
        for k in range(K):
            if m[k]:
                union[k] = 1
    if force is not None:
        for k in range(K):
            if force[k]:
                union[k] = 1
    active = sum(union)
    split_len = K // splits
    if split_len * splits != K:
        raise RuleError("K must divide splits")
    per_split = [sum(union[s * split_len:(s + 1) * split_len]) for s in range(splits)]
    factor = (splits * max(per_split) / active) if active else 1.0
    return {
        "family": "bf16",
        "variant": "v2",
        "N": N, "K": K, "T": T,
        "dense_bytes": K * N * 2,
        "sparse_bytes": active * N * 2,
        "zero_frac": 1.0 - total_live / float(T * K),
        "active_union": active,
        "token_counts": token_counts,
        "imbalance_factor": max(1.0, factor),
        "split_imbalance": [splits * x / active if active else 0.0 for x in per_split],
        "force_any": bool(force is not None and any(force)),
        "unsafe_any": False,
        "replay_risk": bool(force is not None and any(force)),
        "builder_error": False,
        "all_scales_normal": None,
        "route_entries": None,
        "payload_invertible": True,
    }


# ---------------------------------------------------------------------------
# Replay existing records and verify reported features
# ---------------------------------------------------------------------------

MX_SVALS = {
    "v1": [0.0, 0.5, 0.7, 0.85, 0.9, 0.95],
    "v2": [0.0, 0.5, 0.7, 0.85, 0.9, 0.95, 1.0],
    "v3": [0.0, 0.5, 0.7, 0.85, 0.9, 0.95, 1.0],
    "v4": [0.0, 0.5, 0.7, 0.85, 0.9, 0.95, 1.0],
}


def attach_features_and_verify(recs: list[dict]) -> dict:
    checks = {"mxfp4_checked": 0, "mxfp4_bytes_mismatch": 0,
              "mxfp4_zero_mismatch": 0, "bf16_checked": 0,
              "bf16_active_mismatch": 0, "bf16_bytes_mismatch": 0,
              "failures": []}
    for rec in recs:
        if rec["family"] == "mxfp4":
            s = rec["s"]
            svals = MX_SVALS[rec["variant"]]
            if s not in svals:
                raise RuleError(f"invalid s {s}")
            si = svals.index(s)
            seed = (0xB0000000 ^ (rec["M"] << 20) ^ ((si * 0x10001) & MASK32)) & MASK64
            route = make_route_mxfp4(rec["M"])
            rows = make_mid_masks_mxfp4(rec["M"] * MX_TOP_K, rec["K"], s, seed)
            feat = mxfp4_features(route, rows, rec["K"], rec["N"],
                                  rec["variant"])
            rec["features"] = feat
            checks["mxfp4_checked"] += 1
            if feat["sparse_bytes"] != rec["sparse_bytes"] or \
                    feat["dense_bytes"] != rec["dense_bytes"]:
                checks["mxfp4_bytes_mismatch"] += 1
                checks["failures"].append(
                    f"{rec['variant']} M={rec['M']} s={s} bytes "
                    f"got={feat['sparse_bytes']}/{feat['dense_bytes']} "
                    f"exp={rec['sparse_bytes']}/{rec['dense_bytes']}")
            if abs(feat["zero_frac"] - rec["zero_frac"]) > 5e-5:
                checks["mxfp4_zero_mismatch"] += 1
                checks["failures"].append(
                    f"{rec['variant']} M={rec['M']} s={s} zero_frac mismatch")
        elif rec["family"] == "bf16":
            masks = bf16_activations_masks(rec["K"], rec["T"], rec["s"], rec["rho"])
            feat = bf16_features(masks, rec["K"], rec["T"], rec["N"])
            feat["variant"] = rec["variant"]
            rec["features"] = feat
            checks["bf16_checked"] += 1
            if feat["active_union"] != rec["active_union"]:
                checks["bf16_active_mismatch"] += 1
                checks["failures"].append(
                    f"bf16 {rec['variant']} K={rec['K']} T={rec['T']} s={rec['s']} "
                    f"rho={rec['rho']} active got={feat['active_union']} "
                    f"exp={rec['active_union']}")
            if feat["sparse_bytes"] != rec["sparse_bytes"]:
                checks["bf16_bytes_mismatch"] += 1
                checks["failures"].append("bf16 bytes mismatch")
            if abs(feat["zero_frac"] - rec["s"]) > 0.02:
                checks["failures"].append(
                    f"bf16 zero_frac differs from s: {feat['zero_frac']} vs {rec['s']}")
    return checks


# ---------------------------------------------------------------------------
# Prelaunch rule implementation (deterministic, observable, no timing inputs)
# ---------------------------------------------------------------------------

def validate_features(features: dict) -> None:
    if not isinstance(features, dict):
        raise RuleError("features must be a mapping")
    bad = sorted(set(features) & TIMING_FIELDS)
    if bad:
        raise RuleError(f"timing fields forbidden as decision inputs: {bad}")
    unknown = sorted(set(features) - ALLOWED_FEATURE_KEYS)
    if unknown:
        raise RuleError(f"unknown feature keys: {unknown}")
    for key in ("family", "dense_bytes", "sparse_bytes", "zero_frac"):
        if key not in features:
            raise RuleError(f"missing feature {key}")


def decide(features: dict, config: dict) -> dict:
    """Pure deterministic decision from prelaunch observables only.

    Supported policies:
      always_dense, always_sparse, zero_threshold, ratio_threshold,
      model_cost, model_robust.
    Returns a decision record; raises RuleError on unsupported/invalid input.
    """
    validate_features(features)
    policy = config.get("policy")
    family = features["family"]
    variant = features.get("variant", "?")
    if features.get("builder_error"):
        return {"status": "FAILED", "arm": None,
                "reason": "builder_error_must_surface_no_fallback",
                "collection_cost_ms": config.get("collection_ms", 0.0),
                "decision_cost_ms": config.get("decision_ms", 0.0)}
    if not features.get("payload_invertible", True):
        return {"status": "UNSUPPORTED", "arm": None,
                "reason": "layout_not_invertible"}
    if policy == "always_dense":
        return {"status": "OK", "arm": "dense", "reason": "control_always_dense"}
    if policy == "always_sparse":
        return {"status": "OK", "arm": "sparse", "reason": "control_always_sparse"}

    if policy == "zero_threshold":
        t = float(config["threshold"])
        arm = "sparse" if features["zero_frac"] >= t else "dense"
        return {"status": "OK", "arm": arm, "reason": f"zero_frac>={t}",
                "observed_zero_frac": features["zero_frac"],
                "collection_cost_ms": config.get("collection_ms", 0.0),
                "decision_cost_ms": config.get("decision_ms", 0.0)}
    if policy == "ratio_threshold":
        r = float(config["threshold"])
        ratio = features["sparse_bytes"] / float(features["dense_bytes"])
        arm = "sparse" if ratio <= r else "dense"
        return {"status": "OK", "arm": arm, "reason": f"byte_ratio<={r}",
                "byte_ratio": ratio,
                "collection_cost_ms": config.get("collection_ms", 0.0),
                "decision_cost_ms": config.get("decision_ms", 0.0)}
    if policy in ("model_cost", "model_robust"):
        params = config.get("params")
        if params is None:
            raise RuleError("model policy requires calibrated params")
        collect_hat = estimate_collect_ms(features, params)
        dense_hat = estimate_dense_ms(features, params)
        sparse_hat = estimate_sparse_kernel_ms(features, params)
        # Special-value/replay risk is explicit, never a silent fallback.
        risk = bool(features.get("force_any") or features.get("unsafe_any")
                    or features.get("replay_risk"))
        special_extra_ms = 0.0
        reason = ""
        if risk:
            # Conservative: charge a dense replay equivalent for the sparse arm.
            special_extra_ms = dense_hat
            sparse_hat_eff = sparse_hat + special_extra_ms
            reason = "special_risk_dense_replay_charged"
        else:
            sparse_hat_eff = sparse_hat
        if policy == "model_robust":
            c_safe = float(config.get("c_safe", 1.0))
            choose_sparse = sparse_hat_eff <= c_safe * dense_hat
        else:
            choose_sparse = sparse_hat_eff < dense_hat
        arm = "sparse" if choose_sparse else "dense"
        if not reason:
            reason = "predicted_sparse_lt_dense" if choose_sparse else "predicted_dense_le_sparse"
        return {
            "status": "OK", "arm": arm, "reason": reason,
            "pred_dense_kernel_ms": dense_hat,
            "pred_sparse_kernel_ms": sparse_hat,
            "pred_collect_ms": collect_hat,
            "pred_sparse_total_ms": collect_hat + sparse_hat_eff,
            "pred_dense_after_collect_ms": collect_hat + dense_hat,
            "special_extra_ms": special_extra_ms,
            "collection_cost_ms": collect_hat,
            "decision_cost_ms": config.get("decision_ms", 0.0),
        }
    raise RuleError(f"unsupported policy {policy!r}")


def linear_fit(xs: list[float], ys: list[float]) -> dict:
    if len(xs) != len(ys) or len(xs) < 2:
        raise RuleError("linear_fit needs >=2 points")
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return {"a": my, "b": 0.0, "n": n, "rmse": 0.0, "x_min": min(xs),
                "x_max": max(xs), "y_min": min(ys), "y_max": max(ys)}
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    res = [y - (a + b * x) for x, y in zip(xs, ys)]
    rmse = math.sqrt(sum(r * r for r in res) / n)
    return {"a": a, "b": b, "n": n, "rmse": rmse,
            "x_min": min(xs), "x_max": max(xs),
            "y_min": min(ys), "y_max": max(ys)}


def fit_params(recs: list[dict]) -> dict:
    fit = [r for r in recs if r["split"] == "fit"]
    mxfp4 = [r for r in fit if r["family"] == "mxfp4"]
    bf16 = [r for r in fit if r["family"] == "bf16"]
    if not mxfp4 or not bf16:
        raise RuleError("fit split missing family")

    def mb(n: int) -> float:
        return n / 1e6

    params = {}
    # Physically anchored MXFP4 gated model: fixed term from the s=1.0
    # zero-work fit points (linear in U), plus a through-origin byte slope on
    # effective (imbalance-weighted) sparse bytes for the remaining fit points.
    zero_work = [r for r in mxfp4 if r["s"] >= 1.0]
    if len(zero_work) < 2:
        zero_work = sorted(mxfp4, key=lambda r: r["sparse_bytes"])[:2]
    fixed_fit = linear_fit([float(r["U"]) for r in zero_work],
                           [r["t_sparse_kernel_ms"] for r in zero_work])
    rest = [r for r in mxfp4 if r not in zero_work]
    xs, ys = [], []
    for r in rest:
        f = r["features"]
        fixed = fixed_fit["a"] + fixed_fit["b"] * float(r["U"])
        xs.append(f["sparse_bytes"] / 1e6 * f["imbalance_factor"])
        ys.append(r["t_sparse_kernel_ms"] - fixed)
    slope = (sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
             if xs and sum(x * x for x in xs) > 0 else 0.0)
    sparse_fit = {
        "fixed_a": fixed_fit["a"], "fixed_b": fixed_fit["b"],
        "slope_ms_per_mb": slope, "anchored_points": len(zero_work),
        "fit_points": len(rest),
    }
    params["mxfp4"] = {
        "dense": linear_fit([mb(r["dense_bytes"]) for r in mxfp4],
                            [r["t_dense_ms"] for r in mxfp4]),
        "sparse_anchored": sparse_fit,
        "sparse_kernel": linear_fit(
            [mb(r["sparse_bytes"]) * r["features"]["imbalance_factor"] for r in mxfp4],
            [r["t_sparse_kernel_ms"] for r in mxfp4]),
        "collect": linear_fit([float(r["U"]) for r in mxfp4],
                              [r["t_collect_ms"] for r in mxfp4]),
    }
    params["bf16"] = {
        "dense": linear_fit([mb(r["dense_bytes"]) for r in bf16],
                            [r["t_dense_ms"] for r in bf16]),
        "sparse_kernel": linear_fit(
            [mb(r["sparse_bytes"]) * r["features"]["imbalance_factor"] for r in bf16],
            [r["t_sparse_kernel_ms"] for r in bf16]),
        "sparse_kernel_bytes_only": linear_fit(
            [mb(r["sparse_bytes"]) for r in bf16],
            [r["t_sparse_kernel_ms"] for r in bf16]),
        "collect": linear_fit([float(r["K"]) for r in bf16],
                              [r["t_collect_ms"] for r in bf16]),
    }
    return params


def _pred(fit: dict, x: float) -> float:
    return max(1e-9, fit["a"] + fit["b"] * x)


def estimate_collect_ms(features: dict, params: dict) -> float:
    fam = features["family"]
    if fam == "mxfp4":
        return _pred(params["mxfp4"]["collect"], float(features["U"]))
    if fam == "bf16":
        return _pred(params["bf16"]["collect"], float(features["K"]))
    raise RuleError(f"unsupported family {fam}")


def estimate_dense_ms(features: dict, params: dict) -> float:
    fam = features["family"]
    x = features["dense_bytes"] / 1e6
    return _pred(params[fam]["dense"], x)


def estimate_sparse_kernel_ms(features: dict, params: dict) -> float:
    fam = features["family"]
    use_imb = not bool(features.get("_ignore_imbalance", False))
    x = features["sparse_bytes"] / 1e6
    if use_imb:
        x *= float(features.get("imbalance_factor", 1.0))
    if fam == "mxfp4":
        sa = params["mxfp4"].get("sparse_anchored")
        if sa is not None and use_imb:
            fixed = sa["fixed_a"] + sa["fixed_b"] * float(features["U"])
            return max(1e-9, fixed + sa["slope_ms_per_mb"] * x)
        fit = params["mxfp4"]["sparse_kernel"]
        return _pred(fit, x)
    fit = params["bf16"].get("sparse_kernel")
    if not use_imb:
        fit = params["bf16"]["sparse_kernel_bytes_only"]
    return _pred(fit, x)


# ---------------------------------------------------------------------------
# Policy evaluation on measured records
# ---------------------------------------------------------------------------

def rec_costs(rec: dict, charged: bool) -> dict:
    """Costs of dense/sparse actions and whether complete."""
    dense = rec["t_dense_ms"]
    sparse = rec["t_sparse_ms"]
    collect = rec["t_collect_ms"]
    out = {
        "dense_only": dense,
        "sparse_total": sparse,
        "oracle": min(dense, sparse),
        "dense_after_collect_complete": collect is not None,
    }
    if charged and collect is not None:
        out["dense_policy"] = dense + collect
        out["sparse_policy"] = sparse
    elif charged and collect is None:
        out["dense_policy"] = None
        out["sparse_policy"] = sparse
    else:  # free collection upper bound (physically invalid for mask-aware policy)
        out["dense_policy"] = dense
        out["sparse_policy"] = sparse
    return out


def eval_records(recs: list[dict], config: dict, charged: bool = True,
                 decision_ms: float = 0.0) -> dict:
    """Evaluate a rule config on records; returns per-point scores and summary."""
    points = []
    for rec in recs:
        feat = rec["features"]
        cfg = dict(config)
        cfg["decision_ms"] = decision_ms
        if "collection_ms" not in cfg or cfg.get("collection_ms") is None:
            cfg["collection_ms"] = rec["t_collect_ms"] if rec["t_collect_ms"] is not None else 0.0
        # For model policies use frozen predicted collection; do not leak actuals.
        if config.get("policy", "").startswith("model"):
            cfg.pop("collection_ms", None)
        dec = decide(feat, cfg)
        costs = rec_costs(rec, charged)
        if dec["arm"] is None:
            points.append({"status": dec["status"], "reason": dec["reason"],
                           "source": rec["source"], "M": rec.get("M"),
                           "T": rec.get("T"), "K": rec["K"], "s": rec["s"],
                           "rho": rec.get("rho"), "variant": rec["variant"]})
            continue
        arm = dec["arm"]
        if config.get("policy") == "always_dense":
            c = costs["dense_only"]
        elif arm == "dense":
            c = costs["dense_policy"]
        else:
            c = costs["sparse_policy"]
        if c is None:
            points.append({"status": "INCOMPLETE_COST", "arm": arm,
                           "complete": False, "source": rec["source"],
                           "variant": rec["variant"], "M": rec.get("M"),
                           "T": rec.get("T"), "K": rec["K"], "s": rec["s"],
                           "rho": rec.get("rho")})
            continue
        chosen = c + (decision_ms if (charged and config.get("policy") not in
                                      ("always_dense", "always_sparse")) else 0.0)
        dense_only = costs["dense_only"]
        oracle = costs["oracle"]
        if charged and decision_ms > 0.0 and config.get("policy") not in (
                "always_dense", "always_sparse"):
            oracle = min(dense_only, costs["sparse_total"] + decision_ms)
        harm = chosen / dense_only - 1.0
        regret = chosen / oracle - 1.0
        points.append({
            "status": "OK", "split": rec["split"], "family": rec["family"],
            "variant": rec["variant"], "arithmetic": rec["arithmetic"],
            "source": rec["source"],
            "M": rec.get("M"), "U": rec.get("U"), "T": rec.get("T"),
            "K": rec["K"], "s": rec["s"], "rho": rec.get("rho"),
            "zero_frac": feat["zero_frac"],
            "ratio": feat["sparse_bytes"] / feat["dense_bytes"],
            "imbalance": feat.get("imbalance_factor", 1.0),
            "arm": arm, "reason": dec["reason"],
            "chosen_ms": chosen, "dense_ms": dense_only,
            "sparse_ms": costs["sparse_total"], "oracle_ms": oracle,
            "harm_vs_dense": harm, "regret_vs_oracle": regret,
            "charged": charged, "decision_ms": decision_ms,
        })
    ok = [p for p in points if p["status"] == "OK"]
    incomplete = [p for p in points if p["status"] == "INCOMPLETE_COST"]
    summary = {
        "policy": config.get("policy"), "threshold": config.get("threshold"),
        "n_records": len(recs), "n_scored": len(ok),
        "n_incomplete": len(incomplete),
    }
    if ok:
        worst_harm = max(ok, key=lambda p: p["harm_vs_dense"])
        worst_regret = max(ok, key=lambda p: p["regret_vs_oracle"])
        summary.update({
            "max_harm_vs_dense": worst_harm["harm_vs_dense"],
            "worst_harm_point": _brief_point(worst_harm),
            "max_regret_vs_oracle": worst_regret["regret_vs_oracle"],
            "worst_regret_point": _brief_point(worst_regret),
            "mean_harm_vs_dense": sum(p["harm_vs_dense"] for p in ok) / len(ok),
            "total_chosen_ms": sum(p["chosen_ms"] for p in ok),
            "total_dense_ms": sum(p["dense_ms"] for p in ok),
            "total_oracle_ms": sum(p["oracle_ms"] for p in ok),
            "n_sparse_chosen": sum(1 for p in ok if p["arm"] == "sparse"),
        })
        if incomplete:
            summary["n_incomplete"] = len(incomplete)
    return {"summary": summary, "points": points}


def _brief_point(p: dict) -> dict:
    keys = ["split", "family", "variant", "arithmetic", "M", "U", "T", "K",
            "s", "rho", "arm", "chosen_ms", "dense_ms", "sparse_ms", "oracle_ms",
            "harm_vs_dense", "regret_vs_oracle", "zero_frac", "ratio",
            "imbalance"]
    return {k: p.get(k) for k in keys if k in p}


def candidate_thresholds(values: list[float]) -> list[float]:
    vals = sorted(set(round(float(v), 12) for v in values))
    if not vals:
        return [0.0]
    out = {0.0, 1.0001}
    out.update(vals)
    return sorted(out)


def fit_threshold(recs: list[dict], feature_key: str, charged: bool = True,
                  decision_ms: float = 0.0) -> dict:
    fit = [r for r in recs if r["split"] == "fit"]
    vals = []
    for r in fit:
        f = r["features"]
        vals.append(f["zero_frac"] if feature_key == "zero_frac"
                    else f["sparse_bytes"] / f["dense_bytes"])
    cands = candidate_thresholds(vals)
    evaluated = []
    for t in cands:
        if feature_key == "zero_frac":
            cfg = {"policy": "zero_threshold", "threshold": t}
        else:
            cfg = {"policy": "ratio_threshold", "threshold": t}
        ev = eval_records(fit, cfg, charged=charged, decision_ms=decision_ms)
        s = ev["summary"]
        evaluated.append({
            "threshold": t,
            "max_harm": s.get("max_harm_vs_dense"),
            "max_regret": s.get("max_regret_vs_oracle"),
            "mean_harm": s.get("mean_harm_vs_dense"),
            "n_sparse": s.get("n_sparse_chosen"),
            "worst_harm": s.get("worst_harm_point"),
        })
    complete = [e for e in evaluated if e["max_harm"] is not None]
    complete.sort(key=lambda e: (round(e["max_harm"], 12),
                                 round(e["max_regret"], 12),
                                 e["threshold"]))
    best = complete[0]
    return {"feature": feature_key, "charged": charged, "decision_ms": decision_ms,
            "candidates": evaluated, "selected": best}


# ---------------------------------------------------------------------------
# Regret-bound theorem (L1) + executable check
# ---------------------------------------------------------------------------

def regret_bound(delta: float, c: float | None = None) -> dict:
    if not (0.0 <= delta < 1.0):
        raise RuleError("delta must be in [0,1)")
    c_safe = (1.0 - delta) / (1.0 + delta)
    cc = c_safe if c is None else c
    if cc <= 0 or cc > 1.0:
        raise RuleError("c must be in (0,1]")
    bound = ((1.0 + delta) / (cc * (1.0 - delta))) - 1.0
    no_slowdown = cc * (1.0 + delta) / (1.0 - delta) <= 1.0 + 1e-15
    return {"delta": delta, "c": cc, "c_safe": c_safe,
            "regret_bound": bound, "sparse_never_slower_guaranteed": no_slowdown}


def verify_regret_bound(delta: float) -> dict:
    """Adversarial grid: true times within relative delta of predictions."""
    c_safe = (1.0 - delta) / (1.0 + delta)
    worst_regret = -1.0
    violations = 0
    for i in range(1, 60):
        ratio = i / 10.0  # predicted S_hat / D_hat from 0.1 .. 5.9
        for sd in (-delta, delta):
            for dd in (-delta, delta):
                # true values consistent with predictions; clamp positive
                D_true = 1.0 / (1.0 + dd)
                S_true = ratio / (1.0 + sd)
                choose_sparse = ratio <= c_safe
                if choose_sparse:
                    if S_true > D_true + 1e-15:
                        violations += 1
                    regret = 0.0
                else:
                    regret = max(0.0, D_true / min(D_true, S_true) - 1.0)
                worst_regret = max(worst_regret, regret)
    bound = ((1.0 + delta) / (1.0 - delta)) ** 2 - 1.0
    # tight boundary example: S_hat just above c_safe*D_hat, true S at low, D at high
    ratio_b = c_safe * (1.0 + 1e-12)
    D_true = 1.0 / (1.0 - delta)
    S_true = ratio_b / (1.0 + delta)
    tight_regret = D_true / S_true - 1.0
    return {"delta": delta, "c_safe": c_safe, "violations": violations,
            "grid_worst_regret": worst_regret, "formula_bound": bound,
            "boundary_example_regret": tight_regret,
            "bound_matches_boundary": abs(tight_regret - bound) < 1e-5}


# ---------------------------------------------------------------------------
# Synthetic irregular mask families and held-out shapes (L2 simulation)
# ---------------------------------------------------------------------------

def masks_iid_exact(rows: int, K: int, s: float, seed: int) -> list[bytearray]:
    return make_mid_masks_mxfp4(rows, K, s, seed)


def masks_shared_pattern_union(route: list[dict], M: int, K: int, s: float,
                               pattern: str) -> list[bytearray]:
    """Build per-row masks with an exact per-element zero rate s, token-shared,
    with the requested union geometry."""
    nrows = M * MX_TOP_K
    zeros = 0 if s <= 0 else (K if s >= 1 else int(s * K + 0.5))
    active = K - zeros
    G = K // 32
    base = bytearray(K)
    if active > 0:
        if pattern == "clustered":
            for k in range(active):
                base[k] = 1
        elif pattern == "spread_groups":
            placed = 0
            offset = 0
            while placed < active:
                for g in range(G):
                    if placed >= active:
                        break
                    k = g * 32 + offset
                    if k < K:
                        base[k] = 1
                        placed += 1
                offset += 1
        elif pattern == "class_concentrated":
            # Fill classes in v2-wave order so the first wave receives most work.
            wave0 = [0, 16, 8, 24, 4, 20, 12, 28]
            order = wave0 + [1, 17, 9, 25, 5, 21, 13, 29,
                             2, 18, 10, 26, 6, 22, 14, 30,
                             3, 19, 11, 27, 7, 23, 15, 31]
            placed = 0
            for j in order:
                for g in range(G):
                    if placed >= active:
                        break
                    base[g * 32 + j] = 1
                    placed += 1
                if placed >= active:
                    break
        elif pattern == "class_balanced":
            # Same active count and same active groups (when active >= G);
            # classes spread round-robin across groups with no duplicates.
            for g in range(G):
                cnt = active // G + (1 if g < active % G else 0)
                for r in range(cnt):
                    if r >= 32:
                        raise RuleError("balanced pattern count exceeds 32")
                    base[g * 32 + ((g + r) % 32)] = 1
        elif pattern == "nine_pairs":
            allowed = list(range(9)) + [j + 16 for j in range(9)]
            for g in range(G):
                cnt = active // G + (1 if g < active % G else 0)
                if cnt > len(allowed):
                    raise RuleError("nine_pairs count exceeds allowed classes")
                for r in range(cnt):
                    base[g * 32 + allowed[(g + r) % len(allowed)]] = 1
        else:
            raise RuleError(f"unknown pattern {pattern}")
    return [bytearray(base) for _ in range(nrows)]


def bf16_masks_split_concentrated(K: int, T: int, s: float,
                                   rho: float) -> list[bytearray]:
    """Permute token live entries jointly into the first A columns.
    Preserves per-token live counts, union active count A, and per-element zero
    fraction, while concentrating active k into the first Split-K split(s)."""
    base = bf16_activations_masks(K, T, s, rho)
    A = sum(1 for k in range(K) if any(m[k] for m in base))
    counts = [sum(m) for m in base]
    out = [bytearray(K) for _ in range(T)]
    remaining = list(counts)
    # Cover every k in [0, A) with at least one token.
    for k in range(A):
        t = max(range(T), key=lambda x: (remaining[x], -x))
        if remaining[t] <= 0:
            raise RuleError("split_concentrated coverage failure")
        out[t][k] = 1
        remaining[t] -= 1
    # Place remaining token live entries inside [0, A).
    for t in range(T):
        need = remaining[t]
        if need:
            for k in range(A):
                if not out[t][k]:
                    out[t][k] = 1
                    need -= 1
                    if need == 0:
                        break
        if need != 0:
            raise RuleError("split_concentrated extra failure")
    return out


def version_calibration(recs: list[dict], family: str, variant: str) -> dict:
    """In-sample bytes/imbalance calibration for a single measured version.
    Used only for L2 geometry counterexamples, never as a held-out rule fit."""
    rows = [r for r in recs if r["family"] == family and r["variant"] == variant]
    if not rows:
        raise RuleError(f"no records for {family}/{variant}")
    x = [r["features"]["sparse_bytes"] / 1e6 *
         r["features"]["imbalance_factor"] for r in rows]
    y = [r["t_sparse_kernel_ms"] for r in rows]
    gfit = linear_fit(x, y)
    dfit = linear_fit([r["dense_bytes"] / 1e6 for r in rows],
                      [r["t_dense_ms"] for r in rows])
    build = [r["t_collect_ms"] for r in rows if r["t_collect_ms"] is not None]
    collect_fit = None
    if build and family == "mxfp4":
        collect_fit = linear_fit([float(r["U"]) for r in rows if r["t_collect_ms"] is not None],
                                 [r["t_collect_ms"] for r in rows if r["t_collect_ms"] is not None])
    elif build:
        collect_fit = linear_fit([float(r["K"]) for r in rows if r["t_collect_ms"] is not None],
                                 [r["t_collect_ms"] for r in rows if r["t_collect_ms"] is not None])
    return {"sparse_kernel": gfit, "dense": dfit,
            "collect_fit": collect_fit,
            "collect_ms_mean": sum(build) / len(build) if build else None,
            "n": len(rows)}


def simulation_suite(recs: list[dict], params: dict, t_fit: float = 0.5) -> dict:
    cal_mx = {v: version_calibration(recs, "mxfp4", v)
              for v in ("v1", "v2", "v3", "v4")}
    out: dict = {"mx_calibration": cal_mx, "counterexamples": []}

    def frozen_arms(feat: dict) -> dict:
        rf = {}
        for k in ("family", "variant", "N", "K", "G", "U", "M", "T", "top_k",
                  "dense_bytes", "sparse_bytes", "zero_frac", "active_pairs",
                  "active_groups", "imbalance_factor", "force_any",
                  "unsafe_any", "replay_risk", "all_scales_normal",
                  "builder_error", "payload_invertible"):
            if k in feat and feat[k] is not None:
                rf[k] = feat[k]
        rf.setdefault("variant", "?")
        rf.setdefault("builder_error", False)
        rf.setdefault("payload_invertible", True)
        z = decide(rf, {"policy": "zero_threshold", "threshold": t_fit})["arm"]
        m = decide(rf, {"policy": "model_robust", "params": params,
                        "c_safe": (1 - 0.20) / (1 + 0.20)})["arm"]
        return {"frozen_zero_fit_arm": z, "frozen_model_robust_arm": m}

    def cal_build(cal: dict, U: int = 10, Kval: int = 2400) -> float:
        cf = cal.get("collect_fit")
        if cf is not None:
            # mxfp4 collect_fit x is U (10..36); bf16 is K (2432..7552).
            if cf["x_min"] >= 1000:
                x = float(Kval)
            else:
                x = float(U)
            return _pred(cf, x)
        return cal.get("collect_ms_mean") or 0.0

    # 1) Same zero_frac/A/Ag/bytes, different wave imbalance (v2).
    route10 = make_route_generic([list(range(10))])
    K, M = 2400, 1
    s = 0.75
    seed = 0xB0000000 ^ (M << 20) ^ (3 * 0x10001)
    iid_rows = make_mid_masks_mxfp4(10, K, s, seed)
    rows_conc = masks_shared_pattern_union(route10, M, K, s, "class_concentrated")
    rows_bal = masks_shared_pattern_union(route10, M, K, s, "class_balanced")
    f_iid = mxfp4_features(route10, iid_rows, K, MX_N, "v2")
    f_conc = mxfp4_features(route10, rows_conc, K, MX_N, "v2")
    f_bal = mxfp4_features(route10, rows_bal, K, MX_N, "v2")
    cal2 = cal_mx["v2"]
    build2 = cal_build(cal2, 10)
    for name, sim in (("iid_perm", f_iid), ("class_concentrated", f_conc),
                      ("class_balanced", f_bal)):
        # predict for v2 using in-sample calibration
        d = _pred(cal2["dense"], sim["dense_bytes"] / 1e6)
        g = _pred(cal2["sparse_kernel"],
                  sim["sparse_bytes"] / 1e6 * sim["imbalance_factor"])
        out["counterexamples"].append({
            "name": f"wave_imbalance_v2_S1_{name}",
            "family": "mxfp4", "variant": "v2", "M": M, "K": K,
            "zero_frac": sim["zero_frac"],
            "active_pairs": sim["active_pairs"],
            "active_groups": sim["active_groups"],
            "sparse_bytes": sim["sparse_bytes"],
            "dense_bytes": sim["dense_bytes"],
            "imbalance_factor": sim["imbalance_factor"],
            "pred_dense_ms": d, "pred_sparse_kernel_ms": g,
            "pred_sparse_total_ms": g + build2,
            "pred_arm": "sparse" if g < d else "dense",
            "charged_arm": "sparse" if g + build2 < d else "dense",
            "evidence": "L2 in-sample v2 calibration",
        })
        out["counterexamples"][-1].update(frozen_arms(sim))

    # 1b) v4 nine-pair snake stress (same bytes as a balanced 9-pair mask).
    route10 = make_route_generic([list(range(10))])
    for s2 in (0.7, 0.85):
        zeros = int(s2 * K + 0.5)
        active = K - zeros
        rows_nine = masks_shared_pattern_union(route10, M, K, s2, "nine_pairs")
        rows_bal2 = masks_shared_pattern_union(route10, M, K, s2, "class_balanced")
        f9 = mxfp4_features(route10, rows_nine, K, MX_N, "v4")
        fb = mxfp4_features(route10, rows_bal2, K, MX_N, "v4")
        cal4 = cal_mx["v4"]
        build4 = cal_build(cal4, 10)
        for name, sim in (("nine_pairs", f9), ("balanced", fb)):
            d = _pred(cal4["dense"], sim["dense_bytes"] / 1e6)
            g = _pred(cal4["sparse_kernel"],
                      sim["sparse_bytes"] / 1e6 * sim["imbalance_factor"])
            out["counterexamples"].append({
                "name": f"snake_stress_v4_S1_s{s2}_{name}",
                "family": "mxfp4", "variant": "v4", "M": M, "K": K,
                "zero_frac": sim["zero_frac"],
                "active_pairs": sim["active_pairs"],
                "active_groups": sim["active_groups"],
                "sparse_bytes": sim["sparse_bytes"],
                "dense_bytes": sim["dense_bytes"],
                "imbalance_factor": sim["imbalance_factor"],
                "pred_dense_ms": d, "pred_sparse_kernel_ms": g,
                "pred_sparse_total_ms": g + build4,
                "pred_arm": "sparse" if g < d else "dense",
                "charged_arm": "sparse" if g + build4 < d else "dense",
                "evidence": "L2 in-sample v4 calibration",
            })
            out["counterexamples"][-1].update(frozen_arms(sim))

    # 1c) v4 M=4/U=36 snake stress: same bytes/zero_frac, geometry flips arm.
    route36 = make_route_generic([
        list(range(10)), list(range(10, 20)), list(range(20, 30)),
        list(range(30, 36)) + list(range(4)),
    ])
    for s2 in (0.5, 0.7, 0.85):
        rows_nine = masks_shared_pattern_union(route36, 4, K, s2, "nine_pairs")
        rows_bal2 = masks_shared_pattern_union(route36, 4, K, s2, "class_balanced")
        f9 = mxfp4_features(route36, rows_nine, K, MX_N, "v4")
        fb = mxfp4_features(route36, rows_bal2, K, MX_N, "v4")
        cal4 = cal_mx["v4"]
        build4 = cal_build(cal4, 36)
        for name, sim in (("nine_pairs", f9), ("balanced", fb)):
            d = _pred(cal4["dense"], sim["dense_bytes"] / 1e6)
            g = _pred(cal4["sparse_kernel"],
                      sim["sparse_bytes"] / 1e6 * sim["imbalance_factor"])
            out["counterexamples"].append({
                "name": f"snake_stress_v4_M4_s{s2}_{name}",
                "family": "mxfp4", "variant": "v4", "M": 4, "K": K,
                "zero_frac": sim["zero_frac"],
                "active_pairs": sim["active_pairs"],
                "active_groups": sim["active_groups"],
                "sparse_bytes": sim["sparse_bytes"],
                "dense_bytes": sim["dense_bytes"],
                "imbalance_factor": sim["imbalance_factor"],
                "pred_dense_ms": d, "pred_sparse_kernel_ms": g,
                "pred_sparse_total_ms": g + build4,
                "pred_arm": "sparse" if g < d else "dense",
                "charged_arm": "sparse" if g + build4 < d else "dense",
                "evidence": "L2 in-sample v4 calibration",
            })
            out["counterexamples"][-1].update(frozen_arms(sim))

    # 2) BF16 T=4 token correlation at fixed per-element zero_frac s=0.5:
    # measured endpoints interpolate with the version's own T=4 fit.
    rows_t4 = [r for r in recs if r["family"] == "bf16" and r["variant"] == "v2"
               and r["T"] == 4]
    bf_dense_fit = linear_fit([r["dense_bytes"] / 1e6 for r in rows_t4],
                              [r["t_dense_ms"] for r in rows_t4])
    bf_gfit = linear_fit(
        [r["features"]["sparse_bytes"] / 1e6 * r["features"]["imbalance_factor"]
         for r in rows_t4],
        [r["t_sparse_kernel_ms"] for r in rows_t4])
    bf_build_fit = linear_fit([float(r["K"]) for r in rows_t4],
                              [r["t_collect_ms"] for r in rows_t4])
    for K2 in (7552, 2432):
        for rho2 in (0.0, 1.0):
            masks = bf16_activations_masks(K2, 4, 0.5, rho2)
            feat = bf16_features(masks, K2, 4)
            d = _pred(bf_dense_fit, feat["dense_bytes"] / 1e6)
            g = _pred(bf_gfit, feat["sparse_bytes"] / 1e6 *
                      feat["imbalance_factor"])
            out["counterexamples"].append({
                "name": f"bf16_T4_s0.5_rho{rho2}_K{K2}",
                "family": "bf16", "variant": "v2", "T": 4, "K": K2,
                "rho": rho2, "zero_frac": feat["zero_frac"],
                "active_union": feat["active_union"],
                "sparse_bytes": feat["sparse_bytes"],
                "dense_bytes": feat["dense_bytes"],
                "imbalance_factor": feat["imbalance_factor"],
                "pred_dense_ms": d, "pred_sparse_kernel_ms": g,
                "pred_sparse_total_ms": g + _pred(bf_build_fit, float(K2)),
                "pred_arm": "sparse" if g < d else "dense",
                "charged_arm": "sparse" if g + _pred(bf_build_fit, float(K2)) < d else "dense",
                "evidence": "L2 in-sample T=4 bf16 v2 calibration",
            })
            out["counterexamples"][-1].update(frozen_arms(feat))

    # 3) BF16 split concentration with identical per-token counts, union count,
    # zero_frac and bytes.
    for K2, T2, s2, rho2 in ((7552, 4, 0.75, 0.85), (2432, 4, 0.85, 0.85)):
        iid_masks = bf16_activations_masks(K2, T2, s2, rho2)
        f_i = bf16_features(iid_masks, K2, T2)
        conc_masks = bf16_masks_split_concentrated(K2, T2, s2, rho2)
        f_c = bf16_features(conc_masks, K2, T2)
        for name, feat in (("iid", f_i), ("split_concentrated", f_c)):
            d = _pred(bf_dense_fit, feat["dense_bytes"] / 1e6)
            g = _pred(bf_gfit, feat["sparse_bytes"] / 1e6 *
                      feat["imbalance_factor"])
            out["counterexamples"].append({
                "name": f"bf16_split_K{K2}_s{s2}_rho{rho2}_{name}",
                "family": "bf16", "variant": "v2", "T": T2, "K": K2,
                "rho": rho2, "zero_frac": feat["zero_frac"],
                "active_union": feat["active_union"],
                "sparse_bytes": feat["sparse_bytes"],
                "dense_bytes": feat["dense_bytes"],
                "imbalance_factor": feat["imbalance_factor"],
                "pred_dense_ms": d, "pred_sparse_kernel_ms": g,
                "pred_sparse_total_ms": g + _pred(bf_build_fit, float(K2)),
                "pred_arm": "sparse" if g < d else "dense",
                "charged_arm": "sparse" if g + _pred(bf_build_fit, float(K2)) < d else "dense",
                "evidence": "L2 in-sample T=4 bf16 v2 calibration",
            })
            out["counterexamples"][-1].update(frozen_arms(feat))

    # 4) MXFP4 unsafe escalation: tiny normal active values set unsafe class
    # bits, which v3 builder ORs into every group. Use M=4/U=36 v3 where
    # full escalation is slower than dense (v4 M=1 has an unusually slow dense
    # baseline and would still win at full bytes).
    route36 = make_route_generic([
        list(range(10)), list(range(10, 20)), list(range(20, 30)),
        list(range(30, 36)) + list(range(4)),
    ])
    s3 = 0.85
    seed3 = 0xB0000000 ^ (4 << 20) ^ (3 * 0x10001)
    rows3 = make_mid_masks_mxfp4(40, K, s3, seed3)
    # mark every class unsafe if any active input occurs for it in each expert
    unsafe_classes = [0] * 36
    for z in range(36):
        bits = 0
        for j in range(32):
            for g in range(75):
                if rows3[z][g * 32 + j] or any(
                        rows3[o][g * 32 + j] for o in range(40)):
                    bits |= 1 << j
                    break
        unsafe_classes[z] = bits
    f_clean = mxfp4_features(route36, rows3, K, MX_N, "v3")
    f_unsafe = mxfp4_features(route36, rows3, K, MX_N, "v3",
                              unsafe_classes=unsafe_classes)
    cal3 = cal_mx["v3"]
    build3 = cal_build(cal3, 36)
    for name, feat in (("clean", f_clean), ("unsafe_escalated", f_unsafe)):
        d = _pred(cal3["dense"], feat["dense_bytes"] / 1e6)
        g = _pred(cal3["sparse_kernel"],
                  feat["sparse_bytes"] / 1e6 * feat["imbalance_factor"])
        out["counterexamples"].append({
            "name": f"unsafe_escalation_v3_M4_s{s3}_{name}",
            "family": "mxfp4", "variant": "v3", "M": 4, "K": K,
            "zero_frac": feat["zero_frac"],
            "active_pairs": feat["active_pairs"],
            "active_groups": feat["active_groups"],
            "sparse_bytes": feat["sparse_bytes"],
            "dense_bytes": feat["dense_bytes"],
            "imbalance_factor": feat["imbalance_factor"],
            "pred_dense_ms": d, "pred_sparse_kernel_ms": g,
            "pred_sparse_total_ms": g + build3,
            "pred_arm": "sparse" if g < d else "dense",
            "charged_arm": "sparse" if g + build3 < d else "dense",
            "evidence": "L2 in-sample v3 calibration; escalation rule from spec",
        })
        out["counterexamples"][-1].update(frozen_arms(feat))

    # 5) Held-out shape scaling (break-even boundary shifts).
    shape_rows = []
    # route patterns with same M per expert overlap: M=1 U=10, M=4 U=10 (C=4),
    # M=2 U=20 disjoint, M=3 U=30 disjoint, M=4 U=40 disjoint, rank2 K=2368.
    route_defs = [
        ("M1_U10_K2400", 1, [list(range(10))], 2400),
        ("M1_U10_K2368_rank2", 1, [list(range(10))], 2368),
        ("M4_U36_K2368_rank2", 4, [
            list(range(10)), list(range(10, 20)), list(range(20, 30)),
            list(range(30, 36)) + list(range(4))], 2368),
        ("M4_U10_C4", 4, [list(range(10)) for _ in range(4)], 2400),
        ("M2_U20", 2, [list(range(10)), list(range(10, 20))], 2400),
        ("M3_U30", 3, [list(range(10)), list(range(10, 20)),
                       list(range(20, 30))], 2400),
        ("M4_U40", 4, [list(range(10)), list(range(10, 20)),
                       list(range(20, 30)), list(range(30, 40))], 2400),
    ]
    for name, M4, toks, K4 in route_defs:
        route = make_route_generic(toks)
        # evaluate at several s using v2 calibration; report predicted
        for s4 in (0.0, 0.5, 0.7, 0.9):
            seed4 = 0xC0000000 ^ (M4 << 20) ^ (int(s4 * 100) << 8) ^ K4
            rows4 = make_mid_masks_mxfp4(M4 * 10, K4, s4, seed4)
            feat = mxfp4_features(route, rows4, K4, MX_N, "v2")
            cal = cal_mx["v2"]
            build_hat = cal_build(cal, feat["U"], K4)
            d = _pred(cal["dense"], feat["dense_bytes"] / 1e6)
            g = _pred(cal["sparse_kernel"],
                      feat["sparse_bytes"] / 1e6 * feat["imbalance_factor"])
            shape_rows.append({
                "shape": name, "M": M4, "U": feat["U"], "K": K4,
                "s": s4, "zero_frac": feat["zero_frac"],
                "active_frac_per_expert_proxy": feat["active_pairs"] /
                max(1, feat["U"] * K4),
                "sparse_bytes": feat["sparse_bytes"],
                "dense_bytes": feat["dense_bytes"],
                "imbalance": feat["imbalance_factor"],
                "pred_dense_ms": d, "pred_sparse_kernel_ms": g,
                "pred_collect_ms": build_hat,
                "pred_sparse_total_ms": g + build_hat,
                "pred_arm": "sparse" if g < d else "dense",
                "charged_policy_arm": "sparse" if g + build_hat < d else "dense",
            })
            shape_rows[-1].update(frozen_arms(feat))
    out["heldout_shapes"] = shape_rows

    # 6) rank2 BF16 shape predictions (no data): K=7424, K=2304, T=2,3.
    bf_shapes = []
    for K5, T5, s5, rho5 in ((7424, 1, 0.75, 0.5), (7424, 4, 0.75, 0.5),
                             (2304, 1, 0.75, 0.5), (2304, 4, 0.75, 0.5),
                             (7552, 2, 0.60, 0.0), (7552, 3, 0.60, 0.0),
                             (7552, 2, 0.60, 1.0), (7552, 3, 0.60, 1.0)):
        masks = bf16_activations_masks(K5, T5, s5, rho5)
        feat = bf16_features(masks, K5, T5)
        d = _pred(params["bf16"]["dense"], feat["dense_bytes"] / 1e6)
        g = _pred(params["bf16"]["sparse_kernel"],
                  feat["sparse_bytes"] / 1e6 * feat["imbalance_factor"])
        c = _pred(params["bf16"]["collect"], float(K5))
        bf_shapes.append({
            "K": K5, "T": T5, "s": s5, "rho": rho5,
            "zero_frac": feat["zero_frac"], "active_union": feat["active_union"],
            "sparse_bytes": feat["sparse_bytes"],
            "dense_bytes": feat["dense_bytes"],
            "imbalance": feat["imbalance_factor"],
            "pred_dense_ms": d, "pred_sparse_kernel_ms": g,
            "pred_collect_ms": c, "pred_sparse_total_ms": g + c,
            "pred_arm": "sparse" if g < d else "dense",
            "charged_policy_arm": "sparse" if g + c < d else "dense",
            "evidence": "L2 frozen-fit extrapolation; unmeasured shape",
        })
        bf_shapes[-1].update(frozen_arms(feat))
    out["bf16_heldout_shapes"] = bf_shapes

    # 7) force-mask floor counterexample (v3 M=4/U=36, all force bits set)
    route36 = make_route_generic([
        list(range(10)), list(range(10, 20)), list(range(20, 30)),
        list(range(30, 36)) + list(range(4)),
    ])
    rows_zero = make_mid_masks_mxfp4(40, K, 0.99, 12345)
    force_masks = [[0xFFFFFFFF for _ in range(75)] for _ in range(36)]
    f_force = mxfp4_features(route36, rows_zero, K, MX_N, "v3",
                             force_masks=force_masks)
    cal3 = cal_mx["v3"]
    build3 = cal_build(cal3, 36)
    d = _pred(cal3["dense"], f_force["dense_bytes"] / 1e6)
    g = _pred(cal3["sparse_kernel"],
              f_force["sparse_bytes"] / 1e6 * f_force["imbalance_factor"])
    out["counterexamples"].append({
        "name": "force_mask_all_nonfinite_v3_M4_zero99",
        "family": "mxfp4", "variant": "v3", "M": 4, "K": K,
        "zero_frac": f_force["zero_frac"],
        "active_pairs": f_force["active_pairs"],
        "active_groups": f_force["active_groups"],
        "sparse_bytes": f_force["sparse_bytes"],
        "dense_bytes": f_force["dense_bytes"],
        "imbalance_factor": f_force["imbalance_factor"],
        "pred_dense_ms": d, "pred_sparse_kernel_ms": g,
        "pred_sparse_total_ms": g + build3,
        "pred_arm": "sparse" if g < d else "dense",
        "charged_arm": "sparse" if g + build3 < d else "dense",
        "evidence": "L2 in-sample v3 calibration; all force bits set",
    })
    out["counterexamples"][-1].update(frozen_arms(f_force))
    return out


# ---------------------------------------------------------------------------
# Rule prototype cost measurement (L3 host, core-pinned by run.sh)
# ---------------------------------------------------------------------------

def measure_decision_cost(features: dict, config: dict, reps: int = 2000) -> dict:
    # warmup
    for _ in range(50):
        decide(features, config)
    t0 = time.perf_counter_ns()
    for _ in range(reps):
        decide(features, config)
    t1 = time.perf_counter_ns()
    ns = (t1 - t0) / float(reps)
    return {"policy": config.get("policy"), "reps": reps,
            "python_decision_ns_per_call": ns,
            "python_decision_ms_per_call": ns / 1e6}


# ---------------------------------------------------------------------------
# Main analysis / artifacts
# ---------------------------------------------------------------------------

def run_analysis(root: Path, out_dir: Path) -> dict:
    ver = verify_inputs(root)
    recs, aux = load_all_records(root)
    checks = attach_features_and_verify(recs)
    if checks["failures"]:
        raise RuleError("replay verification failures: " +
                        "; ".join(checks["failures"][:5]))
    fit_recs = [r for r in recs if r["split"] == "fit"]
    held_recs = [r for r in recs if r["split"] == "heldout"]
    params = fit_params(recs)

    # threshold fitting on fit only
    zero_fit_charged = fit_threshold(recs, "zero_frac", charged=True)
    zero_fit_free = fit_threshold(recs, "zero_frac", charged=False)
    ratio_fit_charged = fit_threshold(recs, "byte_ratio", charged=True)
    ratio_fit_free = fit_threshold(recs, "byte_ratio", charged=False)

    # oracle threshold over all existing records (upper bound, hindsight only)
    def oracle_threshold(feature_key: str, charged: bool) -> dict:
        vals = []
        for r in recs:
            f = r["features"]
            vals.append(f["zero_frac"] if feature_key == "zero_frac"
                        else f["sparse_bytes"] / f["dense_bytes"])
        cands = candidate_thresholds(vals)
        evals = []
        for t in cands:
            cfg = ({"policy": "zero_threshold", "threshold": t}
                   if feature_key == "zero_frac" else
                   {"policy": "ratio_threshold", "threshold": t})
            ev = eval_records(recs, cfg, charged=charged)
            s = ev["summary"]
            evals.append({"threshold": t,
                          "max_harm": s.get("max_harm_vs_dense"),
                          "max_regret": s.get("max_regret_vs_oracle"),
                          "n_sparse": s.get("n_sparse_chosen"),
                          "worst_harm": s.get("worst_harm_point"),
                          "worst_regret": s.get("worst_regret_point")})
        comp = [e for e in evals if e["max_harm"] is not None]
        comp_h = sorted(comp, key=lambda e: (round(e["max_harm"], 12),
                                             round(e["max_regret"], 12),
                                             e["threshold"]))
        comp_r = sorted(comp, key=lambda e: (round(e["max_regret"], 12),
                                             round(e["max_harm"], 12),
                                             e["threshold"]))
        return {"feature": feature_key, "charged": charged,
                "min_max_harm": comp_h[0], "min_max_regret": comp_r[0],
                "candidates": evals}

    oracle_zero_charged = oracle_threshold("zero_frac", True)
    oracle_zero_free = oracle_threshold("zero_frac", False)
    oracle_ratio_charged = oracle_threshold("byte_ratio", True)
    oracle_ratio_free = oracle_threshold("byte_ratio", False)

    # policy evaluations: fit-selected thresholds applied to fit + heldout
    t_fit = zero_fit_charged["selected"]["threshold"]
    r_fit = ratio_fit_charged["selected"]["threshold"]
    policy_eval = {}
    for name, cfg in (
        ("always_dense", {"policy": "always_dense"}),
        ("always_sparse", {"policy": "always_sparse"}),
        ("zero_t_fit_charged", {"policy": "zero_threshold", "threshold": t_fit}),
        ("zero_t_fit_free", {"policy": "zero_threshold", "threshold": t_fit}),
        ("ratio_r_fit_charged", {"policy": "ratio_threshold", "threshold": r_fit}),
        ("model_cost", {"policy": "model_cost", "params": params}),
        ("model_robust_d0.20", {"policy": "model_robust", "params": params,
                                 "c_safe": (1 - 0.20) / (1 + 0.20)}),
    ):
        charged = not name.endswith("_free")
        ev_all = eval_records(recs, cfg, charged=charged)
        ev_fit = eval_records(fit_recs, cfg, charged=charged)
        held_same = [r for r in held_recs
                     if not (r["family"] == "bf16" and r["variant"] == "v1")]
        legacy_v1 = [r for r in held_recs
                     if (r["family"] == "bf16" and r["variant"] == "v1")]
        ev_held = eval_records(held_same, cfg, charged=charged)
        ev_legacy = eval_records(legacy_v1, cfg, charged=charged)
        policy_eval[name] = {
            "all": ev_all["summary"], "fit": ev_fit["summary"],
            "heldout": ev_held["summary"],
            "legacy_bf16_v1_seqk": ev_legacy["summary"],
            "all_points": ev_all["points"],
        }

    # oracle best thresholds applied to all
    t_oracle_charged = oracle_zero_charged["min_max_harm"]["threshold"]
    t_oracle_free = oracle_zero_free["min_max_harm"]["threshold"]
    for name, cfg, charged in (
        ("oracle_zero_charged", {"policy": "zero_threshold", "threshold": t_oracle_charged}, True),
        ("oracle_zero_free", {"policy": "zero_threshold", "threshold": t_oracle_free}, False),
    ):
        ev_all = eval_records(recs, cfg, charged=charged)
        policy_eval[name] = {"all": ev_all["summary"],
                             "all_points": ev_all["points"]}

    # model prediction errors on held-out (frozen fit params)
    pred_err = []
    for r in recs:
        f = r["features"]
        if f["family"] == "bf16" and r["variant"] == "v1":
            continue  # incompatible arithmetic order; not a model-transfer target
        if f["family"] == "mxfp4":
            d_hat = estimate_dense_ms(f, params)
            g_hat = estimate_sparse_kernel_ms(f, params)
            c_hat = estimate_collect_ms(f, params)
            d_act = r["t_dense_ms"]
            g_act = r["t_sparse_kernel_ms"]
            c_act = r["t_collect_ms"]
        else:
            d_hat = estimate_dense_ms(f, params)
            g_hat = estimate_sparse_kernel_ms(f, params)
            c_hat = estimate_collect_ms(f, params)
            d_act = r["t_dense_ms"]
            g_act = r["t_sparse_kernel_ms"]
            c_act = r["t_collect_ms"]
        pred_err.append({
            "split": r["split"], "family": r["family"], "variant": r["variant"],
            "K": r["K"], "M": r.get("M"), "T": r.get("T"), "s": r["s"],
            "dense_pred": d_hat, "dense_act": d_act,
            "dense_rel_err": d_hat / d_act - 1.0,
            "gated_pred": g_hat, "gated_act": g_act,
            "gated_rel_err": g_hat / g_act - 1.0,
            "collect_pred": c_hat, "collect_act": c_act,
            "collect_rel_err": (c_hat / c_act - 1.0) if c_act else None,
        })
    held_err = [e for e in pred_err if e["split"] == "heldout" and
                not (e["family"] == "bf16" and e["variant"] == "v1")]
    max_delta_held = max(max(abs(e["dense_rel_err"]), abs(e["gated_rel_err"]))
                         for e in held_err)
    max_delta_fit = max(max(abs(e["dense_rel_err"]), abs(e["gated_rel_err"]))
                        for e in pred_err if e["split"] == "fit")
    bound_at_held = (regret_bound(min(0.999999, max_delta_held))
                     if max_delta_held < 1.0 else
                     {"applicable": False,
                      "reason": "heldout max relative error >= 1 (prediction off by >2x)"})
    bound_theorem = {
        "pre_registered_delta_0.20": regret_bound(0.20),
        "heldout_max_relative_prediction_error": max_delta_held,
        "fit_max_relative_prediction_error": max_delta_fit,
        "bound_at_heldout_delta": bound_at_held,
        "verification": verify_regret_bound(0.20),
        "verification_small": verify_regret_bound(0.05),
    }

    # Rule implementation decision cost (L3 prototype; truthful for Python only)
    sample_feat = recs[1]["features"]
    cfg_sample = {"policy": "model_robust", "params": params,
                  "c_safe": (1 - 0.20) / (1 + 0.20)}
    decision_cost = measure_decision_cost(sample_feat, cfg_sample)

    # sensitivity: add per-call decision/readback allowance to charged policies
    sens = []
    for q in (0.0, 0.001, 0.005, 0.015, 0.050):
        row = {"decision_ms": q}
        for name, cfg in (
            ("zero_t_fit_charged", {"policy": "zero_threshold", "threshold": t_fit}),
            ("model_robust_d0.20", {"policy": "model_robust", "params": params,
                                     "c_safe": (1 - 0.20) / (1 + 0.20)}),
        ):
            ev = eval_records(recs, cfg, charged=True, decision_ms=q)
            s = ev["summary"]
            row[name] = {"max_harm": s.get("max_harm_vs_dense"),
                         "max_regret": s.get("max_regret_vs_oracle"),
                         "worst_harm": s.get("worst_harm_point"),
                         "worst_regret": s.get("worst_regret_point")}
        sens.append(row)

    # outlier/variance flags from means vs medians
    var_flags = []
    for r in recs:
        if r["family"] == "mxfp4":
            dm = r["raw"].get("dense_mean")
            gm = r["raw"].get("gated_mean")
            if dm and r["t_dense_ms"] > 0 and dm / r["t_dense_ms"] > 1.25:
                var_flags.append({"source": r["source"], "M": r["M"], "s": r["s"],
                                  "kind": "dense_mean_vs_median",
                                  "median_ms": r["t_dense_ms"], "mean_ms": dm})
            if gm and r["t_sparse_kernel_ms"] > 0 and gm / r["t_sparse_kernel_ms"] > 1.25:
                var_flags.append({"source": r["source"], "M": r["M"], "s": r["s"],
                                  "kind": "gated_mean_vs_median",
                                  "median_ms": r["t_sparse_kernel_ms"], "mean_ms": gm})
        elif r["family"] == "bf16" and r["variant"] == "v2":
            dm = r.get("t_dense_mean_ms")
            gm = r.get("t_sparse_mean_ms")
            if dm and r["t_dense_ms"] > 0 and dm / r["t_dense_ms"] > 1.25:
                var_flags.append({"source": r["source"], "K": r["K"], "T": r["T"],
                                  "s": r["s"], "rho": r["rho"],
                                  "kind": "dense_mean_vs_median",
                                  "median_ms": r["t_dense_ms"], "mean_ms": dm})
            if gm and r["t_sparse_ms"] > 0 and gm / r["t_sparse_ms"] > 1.25:
                var_flags.append({"source": r["source"], "K": r["K"], "T": r["T"],
                                  "s": r["s"], "rho": r["rho"],
                                  "kind": "gated_mean_vs_median",
                                  "median_ms": r["t_sparse_ms"], "mean_ms": gm})

    sim = simulation_suite(recs, params, t_fit)

    # Hindsight-only upper bound: per-version in-sample calibrated geometry rule.
    # Not deployable; shows collection tax + anomaly error even with version fit.
    cal_cache: dict[tuple[str, str], dict] = {}
    oracle_version_points = []
    for r in recs:
        if r["family"] == "bf16" and r["variant"] == "v1":
            continue  # incompatible arithmetic
        key = (r["family"], r["variant"])
        if key not in cal_cache:
            cal_cache[key] = version_calibration(recs, r["family"], r["variant"])
        cal = cal_cache[key]
        f = r["features"]
        d_hat = _pred(cal["dense"], f["dense_bytes"] / 1e6)
        g_hat = _pred(cal["sparse_kernel"],
                      f["sparse_bytes"] / 1e6 * f["imbalance_factor"])
        arm = "sparse" if g_hat < d_hat else "dense"
        costs = rec_costs(r, True)
        if arm == "dense":
            if costs["dense_policy"] is None:
                continue
            chosen_ms = costs["dense_policy"]
        else:
            chosen_ms = costs["sparse_policy"]
        oracle_ms = costs["oracle"]
        oracle_version_points.append({
            "family": r["family"], "variant": r["variant"],
            "split": r["split"], "M": r.get("M"), "T": r.get("T"),
            "K": r["K"], "s": r["s"], "rho": r.get("rho"),
            "arm": arm, "chosen_ms": chosen_ms, "dense_ms": r["t_dense_ms"],
            "sparse_ms": r["t_sparse_ms"], "oracle_ms": oracle_ms,
            "harm_vs_dense": chosen_ms / r["t_dense_ms"] - 1.0,
            "regret_vs_oracle": chosen_ms / oracle_ms - 1.0,
            "cal_pred_dense": d_hat, "cal_pred_sparse": g_hat,
        })
    if oracle_version_points:
        wh = max(oracle_version_points, key=lambda p: p["harm_vs_dense"])
        wr = max(oracle_version_points, key=lambda p: p["regret_vs_oracle"])
        oracle_version_summary = {
            "n_scored": len(oracle_version_points),
            "max_harm_vs_dense": wh["harm_vs_dense"],
            "worst_harm": {k: wh.get(k) for k in
                           ("family", "variant", "split", "M", "T", "K", "s",
                            "rho", "arm", "chosen_ms", "dense_ms",
                            "sparse_ms", "oracle_ms")},
            "max_regret_vs_oracle": wr["regret_vs_oracle"],
            "worst_regret": {k: wr.get(k) for k in
                             ("family", "variant", "split", "M", "T", "K", "s",
                              "rho", "arm", "chosen_ms", "dense_ms",
                              "sparse_ms", "oracle_ms")},
            "mean_harm_vs_dense": sum(p["harm_vs_dense"] for p in oracle_version_points)
            / len(oracle_version_points),
        }
    else:
        oracle_version_summary = {"n_scored": 0}

    result = {
        "pin": ver["manifest_pin"],
        "verified_files": ver["verified_non_prior_files"],
        "excluded_prior_manifest_entries": ver.get("excluded_prior_manifest_entries", 0),
        "replay_checks": checks,
        "record_counts": {
            "total": len(recs), "fit": len(fit_recs), "heldout": len(held_recs),
            "aux_w1fused": aux["w1fused"]["points"],
        },
        "fit_params": params,
        "replay_verified_records": [
            {"family": r["family"], "variant": r["variant"],
             "arithmetic": r["arithmetic"], "split": r["split"],
             "source": r["source"], "M": r.get("M"), "U": r.get("U"),
             "T": r.get("T"), "K": r["K"], "s": r["s"], "rho": r.get("rho"),
             "zero_frac": r["features"]["zero_frac"],
             "active_pairs": r["features"].get("active_pairs"),
             "active_groups": r["features"].get("active_groups"),
             "active_union": r["features"].get("active_union"),
             "imbalance": r["features"].get("imbalance_factor"),
             "dense_bytes": r["dense_bytes"],
             "sparse_bytes": r["sparse_bytes"],
             "t_dense_ms": r["t_dense_ms"],
             "t_sparse_ms": r["t_sparse_ms"],
             "t_collect_ms": r["t_collect_ms"],
             "parity_ok": r["parity_ok"],
             "compat": r["compat"]}
            for r in recs
        ],
        "threshold_fits": {
            "zero_charged": zero_fit_charged,
            "zero_free": zero_fit_free,
            "ratio_charged": ratio_fit_charged,
            "ratio_free": ratio_fit_free,
        },
        "oracle_thresholds": {
            "zero_charged": oracle_zero_charged,
            "zero_free": oracle_zero_free,
            "ratio_charged": oracle_ratio_charged,
            "ratio_free": oracle_ratio_free,
        },
        "policy_eval": policy_eval,
        "oracle_version_model_hindsight": oracle_version_summary,
        "prediction_errors": pred_err,
        "regret_bound": bound_theorem,
        "decision_cost_note": (
            "wall-clock Python prototype decision timing is non-deterministic "
            "and is written separately to results/decision_cost.json; "
            "sensitivity uses the fixed q grid above"),
        "decision_cost_sensitivity": sens,
        "mean_median_variance_flags": var_flags,
        "simulation": sim,
        "aux_w1_fused": aux["w1fused"],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "decision_cost.json").write_text(
        json.dumps(decision_cost, indent=1, sort_keys=True) + "\n")
    (out_dir / "analysis.json").write_text(json.dumps(result, indent=1,
                                                      sort_keys=True) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D8 dense/sparse W2 break-even study")
    ap.add_argument("command", choices=["verify", "analyze", "selftest"])
    ap.add_argument("--inputs", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("work/d149/results"))
    args = ap.parse_args(argv)
    if args.command == "verify":
        if args.inputs is None:
            ap.error("--inputs required")
        ver = verify_inputs(args.inputs)
        print(json.dumps({"manifest_pin": ver["manifest_pin"],
                          "verified_non_prior_files": ver["verified_non_prior_files"]},
                         indent=1))
        return 0
    if args.command == "analyze":
        if args.inputs is None:
            ap.error("--inputs required")
        res = run_analysis(args.inputs, args.out)
        dc_path = args.out / "decision_cost.json"
        dc = json.loads(dc_path.read_text()) if dc_path.exists() else {}
        print(json.dumps({
            "pin": res["pin"],
            "replay_checks": res["replay_checks"],
            "record_counts": res["record_counts"],
            "fit_zero_threshold": res["threshold_fits"]["zero_charged"]["selected"],
            "fit_zero_free": res["threshold_fits"]["zero_free"]["selected"],
            "fit_ratio_charged": res["threshold_fits"]["ratio_charged"]["selected"],
            "oracle_zero_charged_min_harm": res["oracle_thresholds"]["zero_charged"]["min_max_harm"],
            "oracle_zero_charged_min_regret": res["oracle_thresholds"]["zero_charged"]["min_max_regret"],
            "oracle_zero_free_min_harm": res["oracle_thresholds"]["zero_free"]["min_max_harm"],
            "oracle_zero_free_min_regret": res["oracle_thresholds"]["zero_free"]["min_max_regret"],
            "policy_summary": {k: v.get("all") for k, v in res["policy_eval"].items()
                               if k in ("always_dense", "always_sparse",
                                        "zero_t_fit_charged", "zero_t_fit_free",
                                        "ratio_r_fit_charged", "model_cost",
                                        "model_robust_d0.20",
                                        "oracle_zero_charged", "oracle_zero_free")},
            "decision_cost_prototype": dc,
            "variance_flags": res["mean_median_variance_flags"],
        }, indent=1, sort_keys=True))
        return 0
    if args.command == "selftest":
        import test_rule  # local tests; run.sh sets PYTHONPATH to work/d149
        return test_rule.run_all(args.inputs)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
