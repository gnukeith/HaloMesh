#!/usr/bin/env python3
"""Strict fail-closed receipt schema + evidence validator for HALO-46.

Validates the machine-readable receipt emitted by `halo_wide_dedup_runner`
(schema halo46-wide-dedup-parity-bench-v1) and, for measured_success, the
per-M evidence sidecars in --evidence-dir.

Hardening (HALO-46 / Zero Two):
- Strict JSON (duplicate keys and NaN/Infinity rejected).
- measured_success is only accepted when every required M/routing/format
  entry is present and bitwise-clean, router bits match, schedule invariants
  hold (recomputed from expert counts), rejections all pass, the M=65 grouped
  divergence witness is present, all counterbalanced timings are complete and
  statistically self-consistent, output hashes cross-check with verification,
  and every evidence sidecar exists with exact byte size, SHA-256, schema and
  matching outputs.
- The status/exit-code contract is enforced: measured_success=0, not_run=2
  (dry-run or wrong-arch), incomplete=3, parity_fail=4, hip_error=5.
- Every M>=2 raw/u2 pair and uniform/hot pair is cross-checked, and U2 must
  differ from raw on at least one fixture.
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

SCHEMA = "halo46-wide-dedup-parity-bench-v1"
CHECKER_VERSION = "halo46-checker-1.0.0"
RUNNER_NAME = "halo_wide_dedup_runner"
RUNNER_VERSION = "1.0.0"
TARGET_ARCH = "gfx1151"
SIDECAR_SCHEMA = "halo46-evidence-sidecar-v1"
REQUIRED_M = [1, 8, 16, 40, 64, 65, 72, 136, 264, 513, 576]
ROUTINGS = ["uniform", "hot"]
FORMATS = ["raw_fp8_shared", "u2_routed_raw_fp8_shared"]
GEOMETRIES = {
    "g-small": {"k": 1024, "hidden": 256, "experts": 16, "topk": 6},
    "g-real": {"k": 5120, "hidden": 768, "experts": 384, "topk": 6},
}
EXIT_CODES = {"measured_success": 0, "not_run": 2, "incomplete": 3,
              "parity_fail": 4, "hip_error": 5}
ADMISSION_FLOOR = (3 << 30) + (64 << 20)   # 3296722944
ADMISSION_MARGIN = 512 << 20               # 536870912
BASE_SEED = 0x48414C4F32364253
HALO28_REF_SHA = "14e67aa54d417c39b9ccc755bd3f3a4aae5d63c6232d6507029899cc753009e6"
PINS = {
    "halo28/dedup_wide.hip": "edb3ec953c3e9ef9e1271f258f5457bcc4b7522f49d96c196e12abfd625d369d",
    "halo28/dedup_wide.h": "dafa6ecc3ce04ac11c1eb733f14d0bf2f3dd8a965dd4dd9f070c7bdda2c32db0",
    "halo28/wide_dedup_helpers.hpp": "f38ad1072ebbc63a96f955ec5fc7f50052e63ee71703e3a053d1fe22cd0ef4a4",
    "kernels/linear.hip": "40bf078d575bcafaef0e01aaaa7f9c74f0195303ffc278c953fd59b156325366",
    "kernels/common.hpp": "6478b37af0fb6afca798a9aadf8d2902fa9e4f4ca89706742bf74d35b80b6081",
    "kernels/formats.hpp": "345477d29bb5c3efbe6d4840e652ce84704443dda711e418a645ca72efadb666",
    "kernels/wave.hpp": "82ba307856708625f38ce023dd2c35e48156122de76a09a1134fdc5dc58d7c0e",
    "kernels/packed.hpp": "87a7ef8e6b0a2f7d018640f0a7defa7b67eedbd72b5683e9d1ea271267d010b2",
    "kernels/grouped.hpp": "61d81dac553af09c2d5c27ab3f94a4638face87310514d7942997d65a4901c25",
    "kernels/selection.hpp": "f6a44f62730e1546659fef958144c93ff25949179695b39da191c8e7cbbf4044",
    "kernels/variants.hpp": "13da32cb966f1ed9d3cd25f1216d0d68bb4a71acd3f0f1d73a85671c1ecd5c82",
    "kernels/router.hpp": "0956bbbc7d4275985bcdb284d29f50eabea4591c907a34b5ccad78ef4e35afe5",
    "kernels/hc.hpp": "21cf58c2ea05e80cf3d95a122f8b9e5c7c827669698722ab6e477afe1da70f88",
    "kernels/ops.hip": "3a47a5833bc16bfa8176fb6685eea48caa3bd892f81d8f3994befb6f9a3d47c9",
    "kernels/include/halomesh_kernels.h": "b301adf819986ef8b029a0c105652cadf5c5b6b53a67005cf32e30ff18d24ac4",
}
REQUIRED_REJECTION_NAMES = [
    "launch_reject_m1", "launch_reject_m577", "launch_reject_topk5",
    "launch_reject_experts385", "launch_reject_native_bf16_shared",
    "launch_reject_unaligned_scratch", "launch_reject_unaligned_x",
    "launch_reject_u2_unaligned_routed", "reject_duplicate_ids",
    "reject_out_of_range_ids", "reject_nonfinite_routes",
]
REQUIRED_SCRATCH_CHECKS = [
    "scratch_g_real_m2", "scratch_g_real_m64", "scratch_g_real_m65",
    "scratch_g_real_m576", "scratch_reject_m0", "scratch_reject_m1",
    "scratch_reject_m577", "scratch_reject_topk5", "scratch_reject_topk7",
    "scratch_reject_experts385", "scratch_reject_experts5", "scratch_reject_k1000",
    "scratch_reject_k0", "scratch_reject_hidden1000", "scratch_reject_hidden0",
    "scratch_formula_matches_geometry",
]
CHECK_KEYS = ["router_bits_all", "schedule_invariants_all", "wide_vs_m1_parity_all",
              "installed_dedup_parity_all", "partial_mid_parity_all", "rejections_all",
              "grouped_boundary_witness_all", "timings_complete_all", "all"]
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX32 = re.compile(r"^0x[0-9a-f]{8}$")
KSLAB = 64
KMAX_SLABS = 438
KMAX_EXPERTS = 384
KMAX_ROWS = 576
GROUP_BYTES = 68


class StrictJSONError(ValueError):
    pass


def _pairs(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise StrictJSONError(f"duplicate key {k!r}")
        d[k] = v
    return d


def _const(name):
    raise StrictJSONError(f"non-standard JSON constant {name}")


def loads_strict(text):
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_const)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_uint(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def is_hex64(v):
    return isinstance(v, str) and HEX64.match(v) is not None


def is_hex32(v):
    return isinstance(v, str) and HEX32.match(v) is not None


def approx(a, b, scale=1.0, rel=1e-8):
    if not is_num(a) or not is_num(b):
        return False
    tol = max(1e-12, rel * max(abs(float(scale)), abs(float(a)), abs(float(b))))
    return abs(float(a) - float(b)) <= tol


# ---------------------------------------------------------------------------
# Geometry / formula replication (matches src/wide_host.cpp)
# ---------------------------------------------------------------------------
def kblocks(g):
    return g["k"] // 32


def hblocks(g):
    return g["hidden"] // 32


def wide_scratch_formula(m, g):
    if m < 2 or m > KMAX_ROWS or g["topk"] != 6 or g["experts"] < 6 or g["experts"] > KMAX_EXPERTS:
        return 0
    if g["k"] <= 0 or g["k"] % 32 or g["k"] > 65536:
        return 0
    if g["hidden"] <= 0 or g["hidden"] % 32 or g["hidden"] > 65536:
        return 0
    jobs = m * (g["topk"] + 1)
    return 21200 + jobs * g["k"] * 2 + ((jobs * g["hidden"] + m * g["k"]) // 32) * GROUP_BYTES


def expert_rows_for_grouped(m, experts):
    if 6 * m <= 16 * experts:
        return 16
    return 32 if 6 * m < 32 * experts else 64


def grouped_scratch_formula(m, g):
    if m <= 0 or m > 65535 or g["k"] <= 0 or g["k"] % 32 or g["k"] > 65536:
        return 0
    if g["hidden"] <= 0 or g["hidden"] % 32 or g["hidden"] > 65536:
        return 0
    if g["experts"] < 6 or g["experts"] > 512:
        return 0
    experts = g["experts"]
    active = min(6 * m, experts)
    rows = expert_rows_for_grouped(m, experts)
    tile_limit = active + (6 * m - active) // rows
    if 6 * m <= 16 * experts:
        tile_cap = tile_limit
    else:
        dense = experts + (6 * m + 31) // 32
        tile_cap = 2 * experts if dense < 2 * experts else dense
    return (m * (2 * (6 * g["k"] + 7 * g["hidden"]) + 4 * (7 * (g["hidden"] // 32) + 7))
            + 4 + tile_cap * 12)


def weight_bytes_routed(g, mat, u2):
    n = g["k"] if mat == 2 else g["hidden"]
    blocks = hblocks(g) if mat == 2 else kblocks(g)
    groups = n * blocks
    if not u2:
        return groups * 16 + groups
    codes = ((groups + 15) // 16) * 4
    pages = (groups + 1023) // 1024
    return groups * 16 + codes + 4 + pages * 4 + pages * 32 * 8 + 1


def weight_bytes_shared(g, mat):
    n = g["k"] if mat == 2 else g["hidden"]
    blocks = hblocks(g) if mat == 2 else kblocks(g)
    groups = n * blocks
    return groups * 32 + ((n + 31) // 32) * blocks


def expected_host_weights_bytes(g, with_u2=True):
    total = 0
    for mat in range(3):
        n = g["k"] if mat == 2 else g["hidden"]
        blocks = hblocks(g) if mat == 2 else kblocks(g)
        groups = n * blocks
        per = groups * 16 + groups
        if with_u2:
            per += ((groups + 15) // 16) * 4 + (groups + 1023) // 1024 * (4 + 32 * 8) + 1
        total += g["experts"] * per + weight_bytes_shared(g, mat)
    return total


def expected_memory_budget(g, max_m):
    host = expected_host_weights_bytes(g, True)
    device = host
    ws = wide_scratch_formula(max_m, g)
    cm = min(max_m, 64)
    sched = 9296 if cm <= 16 else 135440
    jobs = cm * (g["topk"] + 1)
    ds = sched + jobs * g["k"] * 2 + ((jobs * g["hidden"] + cm * g["k"]) // 32) * GROUP_BYTES
    per_row = (kblocks(g) + 7 * hblocks(g)) * GROUP_BYTES + 7 * 4
    m1g = max_m * ((per_row + 255) & ~255)
    gs = grouped_scratch_formula(max_m, g)
    outputs = (4 * max_m * g["k"] * 4 + max_m * g["k"] * 2 + max_m * 6 * 8
               + (max_m * g["experts"] * 4 + g["experts"] * 4)
               + (max_m * 6 * 4 * 2 + (g["experts"] + 1) * 4) + 4 * 1024 * 1024)
    misc = 16 * 1024 * 1024
    hip = 1 << 30
    total = host + device + ws + ds + m1g + gs + outputs + misc + hip
    return {
        "host_weights_bytes": host, "device_weights_bytes": device,
        "wide_scratch_bytes": ws, "dedup_scratch_bytes": ds, "m1_groups_bytes": m1g,
        "grouped_scratch_bytes": gs, "outputs_bytes": outputs, "misc_bytes": misc,
        "hip_overhead_bytes": hip, "total_peak_bytes": total,
        "admission_floor_bytes": ADMISSION_FLOOR,
        "admission_margin_bytes": ADMISSION_MARGIN,
        "admission_required_available_bytes": total + ADMISSION_FLOOR + ADMISSION_MARGIN,
    }


def bandwidth_expected(g, m, path, expert_counts, u2=False):
    shared = sum(weight_bytes_shared(g, mat) for mat in range(3))
    routed_total = 0
    per_expert = sum(weight_bytes_routed(g, mat, u2) for mat in range(3))
    for e, c in enumerate(expert_counts[:g["experts"]]):
        if path == "wide":
            routed_total += ((c + KSLAB - 1) // KSLAB) * per_expert
        elif path == "grouped":
            rows = expert_rows_for_grouped(m, g["experts"])
            routed_total += ((c + rows - 1) // rows) * per_expert
    if path == "wide":
        weights = routed_total + ((m + KSLAB - 1) // KSLAB) * shared
    elif path == "grouped":
        weights = routed_total + ((m + 63) // 64) * shared
    else:
        weights = m * (6 * per_expert + shared)
    x = m * g["k"] * 2
    y = m * g["k"] * 4
    return {"weights_bytes": weights, "x_bytes": x, "y_bytes": y, "total_bytes": weights + x + y}


def gbps_from_bytes(nbytes, ms):
    if not (ms > 0.0) or not math.isfinite(ms):
        return 0.0
    return float(nbytes) / (ms * 1e6)


# ---------------------------------------------------------------------------
# Statistics replication (SplitMix64 bootstrap, matches src/wide_host.cpp)
# ---------------------------------------------------------------------------
MASK64 = (1 << 64) - 1


class SplitMix64:
    def __init__(self, seed):
        self.state = seed & MASK64

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64


def median_sorted(s):
    n = len(s)
    if n == 0:
        return 0.0
    if n & 1:
        return float(s[n // 2])
    return 0.5 * (float(s[n // 2 - 1]) + float(s[n // 2]))


def quantile_sorted(s, q):
    if not s:
        return 0.0
    if len(s) == 1:
        return float(s[0])
    pos = q * float(len(s) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(s[lo])
    frac = pos - float(lo)
    return float(s[lo]) * (1.0 - frac) + float(s[hi]) * frac


_STATS_CACHE = {}


def compute_stats(values, seed=BASE_SEED, resamples=10000):
    key = (tuple(float(v) for v in values), int(seed), int(resamples))
    if key in _STATS_CACHE:
        return _STATS_CACHE[key]
    n = len(values)
    st = {"n": n, "median": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0,
          "stdev": 0.0, "mad": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    if n == 0:
        _STATS_CACHE[key] = st
        return st
    s = sorted(float(v) for v in values)
    st["median"] = median_sorted(s)
    st["min"] = s[0]
    st["max"] = s[-1]
    st["mean"] = sum(float(v) for v in values) / float(n)
    if n > 1:
        ss = sum((float(v) - st["mean"]) ** 2 for v in values)
        st["stdev"] = math.sqrt(ss / float(n - 1))
    dev = sorted(abs(float(v) - st["median"]) for v in values)
    st["mad"] = median_sorted(dev)
    if n == 1 or resamples == 0:
        st["ci95_lo"] = st["median"]
        st["ci95_hi"] = st["median"]
        _STATS_CACHE[key] = st
        return st
    rng = SplitMix64(int(seed) ^ ((n * 0x9E3779B97F4A7C15) & MASK64))
    meds = []
    for _ in range(resamples):
        sample = [float(values[rng.next_u64() % n]) for _ in range(n)]
        sample.sort()
        meds.append(median_sorted(sample))
    meds.sort()
    st["ci95_lo"] = quantile_sorted(meds, 0.025)
    st["ci95_hi"] = quantile_sorted(meds, 0.975)
    _STATS_CACHE[key] = st
    return st


# ---------------------------------------------------------------------------
# Small structural helpers
# ---------------------------------------------------------------------------
def exact_keys(obj, expected, err, label, optional=()):
    if not isinstance(obj, dict):
        err(f"{label}: expected object")
        return False
    got = set(obj.keys())
    want = set(expected) | set(optional)
    missing = set(expected) - got
    extra = got - want
    ok = True
    if missing:
        err(f"{label}: missing keys {sorted(missing)}")
        ok = False
    if extra:
        err(f"{label}: unexpected keys {sorted(extra)}")
        ok = False
    return ok


def need(obj, key, kind, err, label):
    if not isinstance(obj, dict) or key not in obj:
        err(f"{label}: missing key {key!r}")
        return None
    v = obj[key]
    if kind == "uint":
        ok = is_uint(v)
    elif kind == "num":
        ok = is_num(v)
    elif kind == "str":
        ok = isinstance(v, str)
    elif kind == "bool":
        ok = isinstance(v, bool)
    elif kind == "obj":
        ok = isinstance(v, dict)
    elif kind == "list":
        ok = isinstance(v, list)
    elif kind == "hex64":
        ok = is_hex64(v)
    elif kind == "hex32":
        ok = is_hex32(v)
    else:
        raise AssertionError(kind)
    if not ok:
        err(f"{label}.{key}: bad {kind} value {v!r}")
        return None
    return v


def check_status_string(v, allowed, err, label):
    if not isinstance(v, str) or v not in allowed:
        err(f"{label}: bad status {v!r} (expected one of {sorted(allowed)})")
        return False
    return True


# ---------------------------------------------------------------------------
# Section validators
# ---------------------------------------------------------------------------
def validate_runner(r, err, geom):
    label = "runner"
    keys = ["name", "version", "target_arch", "schema", "checker_version", "geometry",
            "m_values", "routing_modes", "formats", "warmup", "rounds",
            "bootstrap_resamples", "output_path", "evidence_dir", "verify_only", "timing"]
    exact_keys(r, keys, err, label)
    if need(r, "name", "str", err, label) != RUNNER_NAME:
        err(f"{label}.name must be {RUNNER_NAME}")
    if need(r, "version", "str", err, label) != RUNNER_VERSION:
        err(f"{label}.version must be {RUNNER_VERSION}")
    if need(r, "target_arch", "str", err, label) != TARGET_ARCH:
        err(f"{label}.target_arch must be {TARGET_ARCH}")
    if need(r, "schema", "str", err, label) != SCHEMA:
        err(f"{label}.schema must be {SCHEMA}")
    if need(r, "checker_version", "str", err, label) != CHECKER_VERSION:
        err(f"{label}.checker_version must be {CHECKER_VERSION}")
    gm = need(r, "geometry", "obj", err, label)
    if isinstance(gm, dict):
        exact_keys(gm, ["name", "k", "hidden", "experts", "topk"], err, f"{label}.geometry")
        gname = need(gm, "name", "str", err, f"{label}.geometry")
        if gname not in GEOMETRIES:
            err(f"{label}.geometry.name: unknown geometry {gname!r}")
        else:
            for k in ("k", "hidden", "experts", "topk"):
                if need(gm, k, "uint", err, f"{label}.geometry") != GEOMETRIES[gname][k]:
                    err(f"{label}.geometry.{k}: mismatch for {gname}")
    ms = need(r, "m_values", "list", err, label)
    if isinstance(ms, list):
        if not ms or any(not is_uint(x) for x in ms):
            err(f"{label}.m_values: must be non-empty list of uints")
        else:
            if ms != sorted(set(ms)):
                err(f"{label}.m_values: must be strictly ascending and unique")
            if any(x < 1 or x > KMAX_ROWS for x in ms):
                err(f"{label}.m_values: values must be in 1..{KMAX_ROWS}")
    if need(r, "routing_modes", "list", err, label) != ROUTINGS:
        err(f"{label}.routing_modes must be {ROUTINGS}")
    if need(r, "formats", "list", err, label) != FORMATS:
        err(f"{label}.formats must be {FORMATS}")
    w = need(r, "warmup", "uint", err, label)
    if isinstance(w, int) and w < 5:
        err(f"{label}.warmup must be >= 5")
    rd = need(r, "rounds", "uint", err, label)
    if isinstance(rd, int):
        if rd < 10:
            err(f"{label}.rounds must be >= 10")
        if rd % 6 != 0:
            err(f"{label}.rounds must be a multiple of 6")
    bs = need(r, "bootstrap_resamples", "uint", err, label)
    if isinstance(bs, int) and bs < 100:
        err(f"{label}.bootstrap_resamples must be >= 100")
    need(r, "output_path", "str", err, label)
    need(r, "evidence_dir", "str", err, label)
    need(r, "verify_only", "bool", err, label)
    t = need(r, "timing", "obj", err, label)
    if isinstance(t, dict):
        exact_keys(t, ["method", "interleaving", "op_only", "outside_timing",
                       "poison_byte", "bandwidth_model"], err, f"{label}.timing")
        if t.get("method") != "hip_events":
            err(f"{label}.timing.method must be hip_events")
        if t.get("interleaving") != "counterbalanced_round_robin":
            err(f"{label}.timing.interleaving must be counterbalanced_round_robin")
        if t.get("op_only") is not True:
            err(f"{label}.timing.op_only must be true")
        ot = t.get("outside_timing")
        if not isinstance(ot, list) or not ot or any(not isinstance(x, str) or not x for x in ot):
            err(f"{label}.timing.outside_timing must be a non-empty list of strings")
        if t.get("poison_byte") != "0xa5":
            err(f"{label}.timing.poison_byte must be 0xa5")
        if not isinstance(t.get("bandwidth_model"), str) or not t.get("bandwidth_model"):
            err(f"{label}.timing.bandwidth_model must be non-empty")
    return geom


def validate_provenance(p, err, require_ok):
    label = "provenance"
    exact_keys(p, ["pinned_sources", "pinned_sources_status", "halo28_reference",
                   "device", "runner_exe_sha256"], err, label)
    pins = need(p, "pinned_sources", "list", err, label)
    seen = set()
    all_match = True
    if isinstance(pins, list):
        if len(pins) != len(PINS):
            err(f"{label}.pinned_sources: expected {len(PINS)} entries, got {len(pins)}")
        for i, pe in enumerate(pins):
            pl = f"{label}.pinned_sources[{i}]"
            if not exact_keys(pe, ["path", "base_dir", "expected_sha256", "actual_sha256",
                                   "present", "match"], err, pl):
                continue
            path = need(pe, "path", "str", err, pl)
            if path in seen:
                err(f"{pl}: duplicate pinned path {path!r}")
            seen.add(path)
            if path not in PINS:
                err(f"{pl}: unknown pinned path {path!r}")
            elif need(pe, "expected_sha256", "hex64", err, pl) != PINS[path]:
                err(f"{pl}: expected_sha256 does not match canonical pin for {path}")
            need(pe, "base_dir", "str", err, pl)
            actual = need(pe, "actual_sha256", "str", err, pl)
            present = need(pe, "present", "bool", err, pl)
            match = need(pe, "match", "bool", err, pl)
            if not (present and match and actual == PINS.get(path)):
                all_match = False
        if seen != set(PINS):
            err(f"{label}.pinned_sources: missing pinned paths {sorted(set(PINS) - seen)}")
    pstat = need(p, "pinned_sources_status", "str", err, label)
    if require_ok:
        if pstat != "pass":
            err(f"{label}.pinned_sources_status must be pass for this status, got {pstat!r}")
        if not all_match:
            err(f"{label}.pinned_sources: not all pins present and matching")
    else:
        if pstat not in ("pass", "skipped"):
            err(f"{label}.pinned_sources_status: bad value {pstat!r}")
    ref = need(p, "halo28_reference", "obj", err, label)
    if isinstance(ref, dict):
        exact_keys(ref, ["libhalo28_wide_so_sha256"], err, f"{label}.halo28_reference")
        if ref.get("libhalo28_wide_so_sha256") != HALO28_REF_SHA:
            err(f"{label}.halo28_reference: unexpected reference SHA")
    dev = need(p, "device", "obj", err, label)
    if isinstance(dev, dict):
        exact_keys(dev, ["status", "gcn_arch", "name", "runtime_version", "driver_version",
                         "total_global_mem_bytes", "wgps", "have_prop"], err, f"{label}.device")
        dstat = need(dev, "status", "str", err, f"{label}.device")
        if dstat not in ("not_run", "ok", "wrong_arch_or_rejected", "hip_error"):
            err(f"{label}.device.status: bad value {dstat!r}")
        need(dev, "gcn_arch", "str", err, f"{label}.device")
        need(dev, "name", "str", err, f"{label}.device")
        need(dev, "runtime_version", "uint", err, f"{label}.device")
        need(dev, "driver_version", "uint", err, f"{label}.device")
        need(dev, "total_global_mem_bytes", "uint", err, f"{label}.device")
        need(dev, "wgps", "uint", err, f"{label}.device")
        need(dev, "have_prop", "bool", err, f"{label}.device")
        if require_ok:
            if dstat != "ok":
                err(f"{label}.device.status must be ok for measured_success, got {dstat!r}")
            arch = dev.get("gcn_arch", "")
            if not isinstance(arch, str) or not arch.startswith(TARGET_ARCH):
                err(f"{label}.device.gcn_arch must start with {TARGET_ARCH}, got {arch!r}")
            if not dev.get("have_prop"):
                err(f"{label}.device.have_prop must be true")
            for k in ("runtime_version", "driver_version", "total_global_mem_bytes", "wgps"):
                if not (is_uint(dev.get(k)) and dev.get(k) > 0):
                    err(f"{label}.device.{k} must be > 0")
    need(p, "runner_exe_sha256", "hex64", err, label)


def validate_memory_budget(mb, err, geom, max_m):
    label = "memory_budget"
    keys = ["host_weights_bytes", "device_weights_bytes", "wide_scratch_bytes",
            "dedup_scratch_bytes", "m1_groups_bytes", "grouped_scratch_bytes",
            "outputs_bytes", "misc_bytes", "hip_overhead_bytes", "total_peak_bytes",
            "admission_floor_bytes", "admission_margin_bytes",
            "admission_required_available_bytes"]
    exact_keys(mb, keys, err, label)
    exp = expected_memory_budget(geom, max_m)
    for k in keys:
        v = need(mb, k, "uint", err, label)
        if isinstance(v, int) and v != exp[k]:
            err(f"{label}.{k}: {v} != expected {exp[k]}")
    if isinstance(mb.get("total_peak_bytes"), int):
        s = sum(mb.get(k, 0) for k in keys[:9] if isinstance(mb.get(k), int))
        if s != mb.get("total_peak_bytes"):
            err(f"{label}: component sum {s} != total_peak_bytes {mb.get('total_peak_bytes')}")
    if isinstance(mb.get("admission_required_available_bytes"), int) and isinstance(mb.get("total_peak_bytes"), int):
        want = mb["total_peak_bytes"] + ADMISSION_FLOOR + ADMISSION_MARGIN
        if mb["admission_required_available_bytes"] != want:
            err(f"{label}.admission_required_available_bytes: {mb['admission_required_available_bytes']} != {want}")


def validate_scratch_contract(sc, err, require_pass):
    label = "verification.scratch_contract"
    if not exact_keys(sc, ["status", "checks", "g_real_exact"], err, label):
        return False
    st = need(sc, "status", "str", err, label)
    gre = need(sc, "g_real_exact", "obj", err, label)
    if isinstance(gre, dict):
        exact_keys(gre, ["m2", "m64", "m65", "m576"], err, f"{label}.g_real_exact")
        for k, want in (("m2", 209168), ("m64", 6036176), ("m65", 6130160), ("m576", 54155984)):
            if need(gre, k, "uint", err, f"{label}.g_real_exact") != want:
                err(f"{label}.g_real_exact.{k}: expected {want}")
    checks = need(sc, "checks", "list", err, label)
    ok = st == "pass"
    if isinstance(checks, list):
        names = {}
        for i, c in enumerate(checks):
            cl = f"{label}.checks[{i}]"
            if not exact_keys(c, ["name", "passed", "detail"], err, cl):
                continue
            nm = need(c, "name", "str", err, cl)
            passed = need(c, "passed", "bool", err, cl)
            need(c, "detail", "str", err, cl)
            names[nm] = passed
        missing = [n for n in REQUIRED_SCRATCH_CHECKS if n not in names]
        if missing:
            err(f"{label}.checks: missing {missing}")
            ok = False
        if any(v is not True for v in names.values()):
            err(f"{label}.checks: failing scratch checks {[n for n, v in names.items() if v is not True]}")
            ok = False
        if st != "pass":
            err(f"{label}.status must be pass, got {st!r}")
    if require_pass and not ok:
        return False
    return ok


def validate_rejections(rej, err, require_pass):
    label = "verification.rejections"
    if not exact_keys(rej, ["status", "checks"], err, label):
        return False
    st = need(rej, "status", "str", err, label)
    checks = need(rej, "checks", "list", err, label)
    if st == "not_run":
        if isinstance(checks, list) and checks:
            err(f"{label}: not_run must have empty checks")
        return not require_pass
    names = {}
    if isinstance(checks, list):
        for i, c in enumerate(checks):
            cl = f"{label}.checks[{i}]"
            if not exact_keys(c, ["name", "passed", "detail"], err, cl):
                continue
            nm = need(c, "name", "str", err, cl)
            passed = need(c, "passed", "bool", err, cl)
            detail = need(c, "detail", "str", err, cl)
            names[nm] = (passed, detail or "")
    ok = True
    if require_pass:
        if st != "pass":
            err(f"{label}.status must be pass, got {st!r}")
            ok = False
        missing = [n for n in REQUIRED_REJECTION_NAMES if n not in names]
        if missing:
            err(f"{label}.checks: missing {missing}")
            ok = False
        for nm in REQUIRED_REJECTION_NAMES:
            if nm not in names:
                continue
            passed, detail = names[nm]
            if passed is not True:
                err(f"{label}.{nm}: passed is not true")
                ok = False
            if nm.startswith("launch_reject_"):
                if "status=HM_INVALID_ARGUMENT" not in detail or "device_error=0" not in detail:
                    err(f"{label}.{nm}: detail missing invalid-argument evidence: {detail!r}")
                    ok = False
            else:
                if ("y_untouched=true" not in detail or "schedule_count=0" not in detail
                        or "jobs_total=0" not in detail):
                    err(f"{label}.{nm}: detail missing untouched/zero-schedule evidence: {detail!r}")
                    ok = False
    else:
        if st not in ("pass", "fail", "not_run"):
            err(f"{label}: bad status {st!r}")
            ok = False
        if st == "fail":
            failing = any(v[0] is not True for v in names.values()) if names else False
            if not failing:
                err(f"{label}: fail status with no failing check")
                ok = False
    return ok


def validate_router(rt, m, err, require_pass, label):
    keys = ["status", "m", "rows", "ids_match", "routes_match", "mismatch_total",
            "ids_sha256", "routes_sha256", "host_ids_sha256", "host_routes_sha256",
            "csr", "router_run", "csr_run", "first_mismatch"]
    if not require_pass and (not isinstance(rt, dict) or not rt or rt.get("status") == "not_run"):
        return True
    if not exact_keys(rt, keys, err, label):
        return False
    st = need(rt, "status", "str", err, label)
    ok = True
    if st == "not_run":
        return not require_pass
    if need(rt, "m", "uint", err, label) != m:
        err(f"{label}.m != {m}")
    need(rt, "rows", "uint", err, label)
    ids_match = need(rt, "ids_match", "bool", err, label)
    routes_match = need(rt, "routes_match", "bool", err, label)
    mismatch = need(rt, "mismatch_total", "uint", err, label)
    ids_sha = need(rt, "ids_sha256", "hex64", err, label)
    routes_sha = need(rt, "routes_sha256", "hex64", err, label)
    h_ids = need(rt, "host_ids_sha256", "hex64", err, label)
    h_routes = need(rt, "host_routes_sha256", "hex64", err, label)
    for runkey in ("router_run", "csr_run"):
        ro = need(rt, runkey, "obj", err, label)
        if isinstance(ro, dict):
            exact_keys(ro, ["status", "api_status", "hip_error", "device_error", "error"], err,
                       f"{label}.{runkey}")
            need(ro, "status", "str", err, f"{label}.{runkey}")
            need(ro, "api_status", "uint", err, f"{label}.{runkey}")
            need(ro, "hip_error", "uint", err, f"{label}.{runkey}")
            need(ro, "device_error", "uint", err, f"{label}.{runkey}")
            need(ro, "error", "str", err, f"{label}.{runkey}")
    csr = need(rt, "csr", "obj", err, label)
    if isinstance(csr, dict):
        exact_keys(csr, ["status", "counts_match", "offsets_match", "job_sets_match",
                         "jobs_order_matches", "mismatch_total", "device_jobs_sha256",
                         "host_jobs_sha256"], err, f"{label}.csr")
        for k in ("counts_match", "offsets_match", "job_sets_match", "jobs_order_matches"):
            need(csr, k, "bool", err, f"{label}.csr")
        need(csr, "mismatch_total", "uint", err, f"{label}.csr")
        need(csr, "device_jobs_sha256", "hex64", err, f"{label}.csr")
        need(csr, "host_jobs_sha256", "hex64", err, f"{label}.csr")
        need(csr, "status", "str", err, f"{label}.csr")
    if require_pass:
        if st != "pass":
            err(f"{label}.status must be pass, got {st!r}")
            ok = False
        if ids_match is not True or routes_match is not True:
            err(f"{label}: ids_match/routes_match must be true")
            ok = False
        if mismatch != 0:
            err(f"{label}.mismatch_total must be 0, got {mismatch}")
            ok = False
        if ids_sha != h_ids:
            err(f"{label}: device ids sha != host ids sha")
            ok = False
        if routes_sha != h_routes:
            err(f"{label}: device routes sha != host routes sha")
            ok = False
        if isinstance(csr, dict):
            if csr.get("status") != "pass" or csr.get("counts_match") is not True \
                    or csr.get("offsets_match") is not True or csr.get("job_sets_match") is not True \
                    or csr.get("mismatch_total") != 0:
                err(f"{label}.csr: CSR check not clean")
                ok = False
        for runkey in ("router_run", "csr_run"):
            ro = rt.get(runkey, {})
            if isinstance(ro, dict) and not (ro.get("status") == "ok" and ro.get("api_status") == 0
                                             and ro.get("hip_error") == 0
                                             and ro.get("device_error") == 0
                                             and ro.get("error") == ""):
                err(f"{label}.{runkey}: run not clean: {ro}")
                ok = False
        if rt.get("first_mismatch") is not None:
            err(f"{label}.first_mismatch must be null when passing")
            ok = False
    else:
        if st == "fail":
            failing = (ids_match is False or routes_match is False or (isinstance(mismatch, int) and mismatch > 0)
                       or (isinstance(csr, dict) and csr.get("status") == "fail")
                       or rt.get("first_mismatch") is not None)
            if not failing:
                err(f"{label}: fail status with no failure evidence")
                ok = False
        elif st not in ("pass", "not_run"):
            err(f"{label}: bad status {st!r}")
            ok = False
    return ok


def validate_schedule(sc, m, geom, err, require_pass, label):
    keys = ["status", "jobs_total", "expected_jobs_total", "slab_count",
            "expected_slab_count", "max_slab_count", "min_slab_count",
            "max_expert_slabs", "slab_count_le_438", "order_matches", "counts_match",
            "jobs_cover", "jobs_ascending", "slabs_cover", "slabs_le_64",
            "no_dummy_rows", "live_rows", "error", "expert_counts"]
    if not require_pass and (not isinstance(sc, dict) or not sc or sc.get("status") == "not_run"):
        return True, None
    if not exact_keys(sc, keys, err, label):
        return False, None
    st = need(sc, "status", "str", err, label)
    if st == "not_run":
        return (not require_pass), None
    ec = need(sc, "expert_counts", "list", err, label)
    counts_ok = True
    exp_slabs = max_exp_slabs = max_slab = min_slab = 0
    if isinstance(ec, list):
        if len(ec) != geom["experts"] or any(not is_uint(x) for x in ec):
            err(f"{label}.expert_counts: expected {geom['experts']} uints")
            counts_ok = False
        else:
            if sum(ec) != m * 6:
                err(f"{label}.expert_counts sum {sum(ec)} != {m * 6}")
                counts_ok = False
            nsl = [(c + KSLAB - 1) // KSLAB for c in ec]
            exp_slabs = sum(nsl)
            max_exp_slabs = max(nsl) if nsl else 0
            slabs = []
            for c in ec:
                if c == 0:
                    continue
                full = c // KSLAB
                rem = c % KSLAB
                slabs.extend([KSLAB] * full)
                if rem:
                    slabs.append(rem)
            max_slab = max(slabs) if slabs else 0
            min_slab = min(slabs) if slabs else 0
    else:
        counts_ok = False
    jt = need(sc, "jobs_total", "uint", err, label)
    ejt = need(sc, "expected_jobs_total", "uint", err, label)
    scount = need(sc, "slab_count", "uint", err, label)
    esc = need(sc, "expected_slab_count", "uint", err, label)
    msc = need(sc, "max_slab_count", "uint", err, label)
    nsc = need(sc, "min_slab_count", "uint", err, label)
    mes = need(sc, "max_expert_slabs", "uint", err, label)
    for k in ("slab_count_le_438", "order_matches", "counts_match", "jobs_cover",
              "jobs_ascending", "slabs_cover", "slabs_le_64", "no_dummy_rows", "live_rows"):
        need(sc, k, "bool", err, label)
    need(sc, "error", "str", err, label)
    ok = counts_ok
    if counts_ok:
        if jt != m * 6 or ejt != m * 6:
            err(f"{label}: jobs_total/expected_jobs_total must be {m * 6}")
            ok = False
        if esc != exp_slabs or scount != exp_slabs:
            err(f"{label}: slab_count {scount} / expected {esc} != recomputed {exp_slabs}")
            ok = False
        if mes != max_exp_slabs:
            err(f"{label}: max_expert_slabs {mes} != recomputed {max_exp_slabs}")
            ok = False
        if msc != max_slab:
            err(f"{label}: max_slab_count {msc} != recomputed {max_slab}")
            ok = False
        if nsc != min_slab:
            err(f"{label}: min_slab_count {nsc} != recomputed {min_slab}")
            ok = False
        if sc.get("slab_count_le_438") is not (1 <= scount <= KMAX_SLABS):
            err(f"{label}: slab_count_le_438 inconsistent with slab_count {scount}")
            ok = False
        if scount > KMAX_SLABS:
            err(f"{label}: slab_count {scount} exceeds {KMAX_SLABS}")
            ok = False
    if require_pass:
        if st != "pass":
            err(f"{label}.status must be pass, got {st!r}")
            ok = False
        for k in ("slab_count_le_438", "order_matches", "counts_match", "jobs_cover",
                  "jobs_ascending", "slabs_cover", "slabs_le_64", "no_dummy_rows", "live_rows"):
            if sc.get(k) is not True:
                err(f"{label}.{k} must be true")
                ok = False
        if sc.get("error") != "":
            err(f"{label}.error must be empty")
            ok = False
    else:
        failing = st == "fail" or any(sc.get(k) is False for k in
                                      ("slab_count_le_438", "order_matches", "counts_match",
                                       "jobs_cover", "jobs_ascending", "slabs_cover",
                                       "slabs_le_64", "no_dummy_rows", "live_rows"))
        if st == "fail" and not failing:
            err(f"{label}: fail status with no failing invariant")
            ok = False
    return ok, (ec if isinstance(ec, list) and counts_ok else None)


def validate_first_mismatch(fm, err, label, require_null=False):
    if require_null:
        if fm is not None:
            err(f"{label}.first_mismatch must be null")
            return False
        return True
    if not isinstance(fm, dict):
        err(f"{label}.first_mismatch must be an object on failure")
        return False
    return True


def validate_m1_format(fe, geom, fmt, err, require_pass, label):
    keys = ["format", "status", "input_sha256", "m1_reference", "dedup_reference",
            "m1_reference_vs_dedup", "outputs", "evidence_sidecar"]
    if not isinstance(fe, dict):
        err(f"{label}: expected object")
        return False
    if not require_pass and (not fe or fe.get("status") == "not_run"):
        if fe.get("format") not in (None, fmt):
            err(f"{label}.format != {fmt}")
            return False
        return True
    if not require_pass:
        keys = [k for k in keys if k in fe]
    exact_keys(fe, keys, err, label)
    if fe.get("format") != fmt:
        err(f"{label}.format != {fmt}")
    st = need(fe, "status", "str", err, label)
    if st == "not_run":
        return not require_pass
    ok = True
    k, hb, kb = geom["k"], hblocks(geom), kblocks(geom)
    inp = need(fe, "input_sha256", "hex64", err, label)
    for rk in ("m1_reference", "dedup_reference"):
        ro = need(fe, rk, "obj", err, label)
        if isinstance(ro, dict):
            exact_keys(ro, ["status", "api_status", "hip_error", "device_error", "error", "calls"],
                       err, f"{label}.{rk}")
            need(ro, "calls", "uint", err, f"{label}.{rk}")
    cmp_ = need(fe, "m1_reference_vs_dedup", "obj", err, label)
    if isinstance(cmp_, dict):
        exact_keys(cmp_, ["status", "output_mismatch_total", "output_elements",
                          "mid_mismatch_total", "mid_bytes", "input_mismatch_total",
                          "input_bytes", "partial_compose_mismatch_total",
                          "partial_elements", "first_mismatch"], err,
                   f"{label}.m1_reference_vs_dedup")
    outs = need(fe, "outputs", "obj", err, label)
    if isinstance(outs, dict):
        exact_keys(outs, ["m1_sha256", "dedup_sha256"], err, f"{label}.outputs")
        for kk in ("m1_sha256", "dedup_sha256"):
            need(outs, kk, "hex64", err, f"{label}.outputs")
    if require_pass:
        if st != "pass":
            err(f"{label}.status must be pass, got {st!r}")
            ok = False
        if not is_hex64(inp):
            ok = False
        for rk, want_calls in (("m1_reference", 1), ("dedup_reference", 1)):
            ro = fe.get(rk, {})
            if isinstance(ro, dict):
                if not (ro.get("status") == "ok" and ro.get("api_status") == 0
                        and ro.get("hip_error") == 0 and ro.get("device_error") == 0
                        and ro.get("error") == "" and ro.get("calls") == want_calls):
                    err(f"{label}.{rk}: run not clean or wrong calls: {ro}")
                    ok = False
        if isinstance(cmp_, dict):
            for kk, want in (("output_mismatch_total", 0), ("output_elements", k),
                             ("mid_mismatch_total", 0), ("mid_bytes", 7 * hb * GROUP_BYTES),
                             ("input_mismatch_total", 0), ("input_bytes", kb * GROUP_BYTES),
                             ("partial_compose_mismatch_total", 0),
                             ("partial_elements", 7 * k)):
                if cmp_.get(kk) != want:
                    err(f"{label}.m1_reference_vs_dedup.{kk}: {cmp_.get(kk)!r} != {want}")
                    ok = False
            if cmp_.get("status") != "pass":
                err(f"{label}.m1_reference_vs_dedup.status must be pass")
                ok = False
            if not validate_first_mismatch(cmp_.get("first_mismatch"), err,
                                           f"{label}.m1_reference_vs_dedup", require_null=True):
                ok = False
        if isinstance(outs, dict):
            if outs.get("m1_sha256") != outs.get("dedup_sha256"):
                err(f"{label}.outputs: m1_sha256 != dedup_sha256 (bitwise parity requires equal hashes)")
                ok = False
    else:
        if st == "fail" and isinstance(cmp_, dict):
            if cmp_.get("status") != "fail":
                err(f"{label}: fail status inconsistent with comparison status")
                ok = False
    return ok


def validate_grouped_boundary(gb, m, geom, outs, err, require_pass, label):
    keys = ["ran", "m", "status", "wide_path_used", "grouped_path_used",
            "wide_avoids_grouped", "is_parity_failure", "grouped_vs_m1_mismatch_total",
            "grouped_vs_wide_mismatch_total", "rows_differing", "grouped_output_sha256",
            "m1_output_sha256", "wide_output_sha256", "first_diff"]
    if not exact_keys(gb, keys, err, label):
        return False
    ok = True
    if need(gb, "ran", "bool", err, label) is not True:
        err(f"{label}.ran must be true")
        ok = False
    if need(gb, "m", "uint", err, label) != m:
        err(f"{label}.m != {m}")
        ok = False
    st = need(gb, "status", "str", err, label)
    if st not in ("diverged", "identical"):
        err(f"{label}.status: bad value {st!r}")
        ok = False
    if gb.get("wide_path_used") != "wide" or gb.get("grouped_path_used") != "grouped":
        err(f"{label}: path labels must be wide/grouped")
        ok = False
    if gb.get("wide_avoids_grouped") is not True:
        err(f"{label}.wide_avoids_grouped must be true")
        ok = False
    if gb.get("is_parity_failure") is not False:
        err(f"{label}.is_parity_failure must be false")
        ok = False
    gvm1 = need(gb, "grouped_vs_m1_mismatch_total", "uint", err, label)
    gvw = need(gb, "grouped_vs_wide_mismatch_total", "uint", err, label)
    rows = need(gb, "rows_differing", "uint", err, label)
    gsha = need(gb, "grouped_output_sha256", "hex64", err, label)
    msha = need(gb, "m1_output_sha256", "hex64", err, label)
    wsha = need(gb, "wide_output_sha256", "hex64", err, label)
    if isinstance(gvm1, int) and isinstance(gvw, int) and gvm1 != gvw:
        err(f"{label}: grouped_vs_wide {gvw} != grouped_vs_m1 {gvm1} (wide and m1 must be bitwise equal)")
        ok = False
    if st == "diverged":
        if not (isinstance(gvm1, int) and gvm1 > 0):
            err(f"{label}: diverged requires grouped_vs_m1_mismatch_total > 0")
            ok = False
        if not (isinstance(rows, int) and 1 <= rows <= m):
            err(f"{label}: rows_differing must be in 1..{m} when diverged")
            ok = False
        fd = gb.get("first_diff")
        if not isinstance(fd, dict):
            err(f"{label}.first_diff must be an object when diverged")
            ok = False
        else:
            exact_keys(fd, ["row", "col", "grouped_hex", "m1_hex", "wide_hex", "xor"], err,
                       f"{label}.first_diff")
            row = need(fd, "row", "uint", err, f"{label}.first_diff")
            col = need(fd, "col", "uint", err, f"{label}.first_diff")
            gh = need(fd, "grouped_hex", "hex32", err, f"{label}.first_diff")
            mh = need(fd, "m1_hex", "hex32", err, f"{label}.first_diff")
            wh = need(fd, "wide_hex", "hex32", err, f"{label}.first_diff")
            xh = need(fd, "xor", "hex32", err, f"{label}.first_diff")
            if isinstance(row, int) and row >= m:
                err(f"{label}.first_diff.row out of range")
                ok = False
            if isinstance(col, int) and col >= geom["k"]:
                err(f"{label}.first_diff.col out of range")
                ok = False
            if is_hex32(gh) and is_hex32(mh) and is_hex32(wh) and is_hex32(xh):
                if gh == mh:
                    err(f"{label}.first_diff: grouped_hex equals m1_hex")
                    ok = False
                if wh != mh:
                    err(f"{label}.first_diff: wide_hex != m1_hex (wide must match m1)")
                    ok = False
                if int(xh, 16) != (int(gh, 16) ^ int(mh, 16)):
                    err(f"{label}.first_diff: xor != grouped ^ m1")
                    ok = False
        if is_hex64(gsha) and is_hex64(msha) and gsha == msha:
            err(f"{label}: diverged but grouped_output_sha256 == m1_output_sha256")
            ok = False
    elif st == "identical":
        if gvm1 != 0:
            err(f"{label}: identical requires grouped_vs_m1_mismatch_total == 0")
            ok = False
        if rows != 0:
            err(f"{label}: identical requires rows_differing == 0")
            ok = False
        if gb.get("first_diff") is not None:
            err(f"{label}.first_diff must be null when identical")
            ok = False
        if is_hex64(gsha) and is_hex64(msha) and gsha != msha:
            err(f"{label}: identical but grouped_output_sha256 != m1_output_sha256")
            ok = False
    if isinstance(msha, str) and isinstance(wsha, str) and msha != wsha:
        err(f"{label}: m1_output_sha256 != wide_output_sha256")
        ok = False
    if isinstance(outs, dict):
        if isinstance(msha, str) and outs.get("m1_sha256") != msha:
            err(f"{label}.m1_output_sha256 != outputs.m1_sha256")
            ok = False
        if isinstance(wsha, str) and outs.get("wide_sha256") != wsha:
            err(f"{label}.wide_output_sha256 != outputs.wide_sha256")
            ok = False
    return ok


def validate_mn_format(fe, m, geom, fmt, err, require_pass, label):
    k, hb, kb = geom["k"], hblocks(geom), kblocks(geom)
    keys = ["format", "status", "scratch_bytes", "input_sha256", "schedule", "wide",
            "m1_reference", "dedup_reference", "wide_vs_m1", "dedup_vs_m1",
            "wide_vs_dedup", "u2_differs_from_raw", "outputs", "evidence_sidecar"]
    if m >= 65:
        keys.append("grouped_boundary")
    if not isinstance(fe, dict):
        err(f"{label}: expected object")
        return False, None, None
    if not require_pass and (not fe or fe.get("status") == "not_run"):
        if fe.get("format") not in (None, fmt):
            err(f"{label}.format != {fmt}")
            return False, None, None
        return True, None, None
    if not require_pass:
        keys = [kk for kk in keys if kk in fe]
    exact_keys(fe, keys, err, label)
    if fe.get("format") != fmt:
        err(f"{label}.format != {fmt}")
    st = need(fe, "status", "str", err, label)
    if st == "not_run":
        return not require_pass, None, None
    ok = True
    sb = need(fe, "scratch_bytes", "uint", err, label)
    if isinstance(sb, int) and sb != wide_scratch_formula(m, geom):
        err(f"{label}.scratch_bytes {sb} != formula {wide_scratch_formula(m, geom)}")
        ok = False
    need(fe, "input_sha256", "hex64", err, label)
    sched_ok, expert_counts = validate_schedule(fe.get("schedule"), m, geom, err, require_pass,
                                                f"{label}.schedule")
    if require_pass and not sched_ok:
        ok = False
    wide = need(fe, "wide", "obj", err, label)
    if isinstance(wide, dict):
        exact_keys(wide, ["status", "api_status", "hip_error", "device_error", "error"], err,
                   f"{label}.wide")
    for rk, want_calls in (("m1_reference", m), ("dedup_reference", (m + 63) // 64)):
        ro = need(fe, rk, "obj", err, label)
        if isinstance(ro, dict):
            exact_keys(ro, ["status", "api_status", "hip_error", "device_error", "error", "calls"],
                       err, f"{label}.{rk}")
    wm = need(fe, "wide_vs_m1", "obj", err, label)
    if isinstance(wm, dict):
        exact_keys(wm, ["status", "output_mismatch_total", "output_elements", "rows_checked",
                        "mid_mismatch_total", "mid_bytes", "input_mismatch_total", "input_bytes",
                        "partial_mismatch_total", "partial_elements",
                        "partial_compose_mismatch_total", "first_mismatch"], err,
                   f"{label}.wide_vs_m1")
    dm = need(fe, "dedup_vs_m1", "obj", err, label)
    if isinstance(dm, dict):
        exact_keys(dm, ["status", "output_mismatch_total", "mid_mismatch_total",
                        "input_mismatch_total", "partial_compose_mismatch_total",
                        "first_mismatch"], err, f"{label}.dedup_vs_m1")
    wd = need(fe, "wide_vs_dedup", "obj", err, label)
    if isinstance(wd, dict):
        exact_keys(wd, ["status", "output_mismatch_total", "mid_mismatch_total",
                        "input_mismatch_total", "partial_mismatch_total", "first_mismatch"],
                   err, f"{label}.wide_vs_dedup")
    if fmt == FORMATS[1] and (require_pass or "u2_differs_from_raw" in fe):
        need(fe, "u2_differs_from_raw", "bool", err, label)
    if fmt == FORMATS[0] and "u2_differs_from_raw" in fe and fe.get("u2_differs_from_raw") is not None:
        err(f"{label}.u2_differs_from_raw must be null for raw format")
        ok = False
    outs = need(fe, "outputs", "obj", err, label)
    if isinstance(outs, dict):
        exact_keys(outs, ["wide_sha256", "m1_sha256", "dedup_sha256", "wide_mid_sha256",
                          "wide_input_sha256", "wide_partial_sha256"], err, f"{label}.outputs")
        for kk in ("wide_sha256", "m1_sha256", "dedup_sha256", "wide_mid_sha256",
                   "wide_input_sha256", "wide_partial_sha256"):
            need(outs, kk, "hex64", err, f"{label}.outputs")
    if require_pass:
        if st != "pass":
            err(f"{label}.status must be pass, got {st!r}")
            ok = False
        if isinstance(wide, dict) and not (wide.get("status") == "ok" and wide.get("api_status") == 0
                                           and wide.get("hip_error") == 0 and wide.get("device_error") == 0
                                           and wide.get("error") == ""):
            err(f"{label}.wide: run not clean: {wide}")
            ok = False
        for rk, want_calls in (("m1_reference", m), ("dedup_reference", (m + 63) // 64)):
            ro = fe.get(rk, {})
            if isinstance(ro, dict) and not (ro.get("status") == "ok" and ro.get("api_status") == 0
                                             and ro.get("hip_error") == 0 and ro.get("device_error") == 0
                                             and ro.get("error") == "" and ro.get("calls") == want_calls):
                err(f"{label}.{rk}: run not clean or wrong calls: {ro}")
                ok = False
        if isinstance(wm, dict):
            for kk, want in (("output_mismatch_total", 0), ("output_elements", m * k),
                             ("rows_checked", m), ("mid_mismatch_total", 0),
                             ("mid_bytes", 7 * m * hb * GROUP_BYTES),
                             ("input_mismatch_total", 0), ("input_bytes", m * kb * GROUP_BYTES),
                             ("partial_mismatch_total", 0),
                             ("partial_elements", 7 * m * k),
                             ("partial_compose_mismatch_total", 0)):
                if wm.get(kk) != want:
                    err(f"{label}.wide_vs_m1.{kk}: {wm.get(kk)!r} != {want}")
                    ok = False
            if wm.get("status") != "pass":
                err(f"{label}.wide_vs_m1.status must be pass")
                ok = False
            validate_first_mismatch(wm.get("first_mismatch"), err, f"{label}.wide_vs_m1",
                                    require_null=True)
        if isinstance(dm, dict):
            for kk in ("output_mismatch_total", "mid_mismatch_total", "input_mismatch_total",
                       "partial_compose_mismatch_total"):
                if dm.get(kk) != 0:
                    err(f"{label}.dedup_vs_m1.{kk}: {dm.get(kk)!r} != 0")
                    ok = False
            if dm.get("status") != "pass":
                err(f"{label}.dedup_vs_m1.status must be pass")
                ok = False
            validate_first_mismatch(dm.get("first_mismatch"), err, f"{label}.dedup_vs_m1",
                                    require_null=True)
        if isinstance(wd, dict):
            for kk in ("output_mismatch_total", "mid_mismatch_total", "input_mismatch_total",
                       "partial_mismatch_total"):
                if wd.get(kk) != 0:
                    err(f"{label}.wide_vs_dedup.{kk}: {wd.get(kk)!r} != 0")
                    ok = False
            if wd.get("status") != "pass":
                err(f"{label}.wide_vs_dedup.status must be pass")
                ok = False
            validate_first_mismatch(wd.get("first_mismatch"), err, f"{label}.wide_vs_dedup",
                                    require_null=True)
        if isinstance(outs, dict):
            if not (outs.get("wide_sha256") == outs.get("m1_sha256") == outs.get("dedup_sha256")):
                err(f"{label}.outputs: wide/m1/dedup output hashes must be equal (bitwise parity)")
                ok = False
        if m >= 65:
            gb_ok = validate_grouped_boundary(fe.get("grouped_boundary"), m, geom, outs, err,
                                              True, f"{label}.grouped_boundary")
            if not gb_ok:
                ok = False
        else:
            if "grouped_boundary" in fe:
                err(f"{label}: grouped_boundary must be absent for M < 65")
                ok = False
    else:
        if st == "fail":
            failing = False
            for cmp_ in (wm, dm, wd):
                if isinstance(cmp_, dict) and (cmp_.get("status") == "fail"
                                               or (isinstance(cmp_.get("output_mismatch_total"), int)
                                                   and cmp_["output_mismatch_total"] > 0)):
                    failing = True
            if isinstance(fe.get("schedule"), dict) and fe["schedule"].get("status") == "fail":
                failing = True
            if isinstance(wide, dict) and wide.get("status") != "ok":
                failing = True
            if not failing:
                err(f"{label}: status fail with no failing comparison")
                ok = False
        elif st == "parity_fail":
            failing = False
            for cmp_ in (wm, dm, wd):
                if isinstance(cmp_, dict) and (cmp_.get("status") == "fail"
                                               or (isinstance(cmp_.get("output_mismatch_total"), int)
                                                   and cmp_["output_mismatch_total"] > 0)):
                    failing = True
            if isinstance(fe.get("schedule"), dict) and fe["schedule"].get("status") == "fail":
                failing = True
            if not failing:
                err(f"{label}: parity_fail with no failing comparison")
                ok = False
    return ok, expert_counts, (outs if isinstance(outs, dict) else None)


def validate_witness(wit, geom, verification, err):
    label = "grouped_boundary_witness"
    if not isinstance(wit, dict):
        err(f"{label}: expected object")
        return False
    keys = ["present", "m", "geometry", "routing", "format", "ran", "status",
            "wide_path_used", "grouped_path_used", "wide_avoids_grouped",
            "is_parity_failure", "divergence_observed", "wide_vs_m1_mismatch_total",
            "grouped_vs_m1_mismatch_total", "grouped_vs_wide_mismatch_total",
            "rows_differing", "grouped_output_sha256", "m1_output_sha256",
            "wide_output_sha256", "first_diff"]
    if not exact_keys(wit, keys, err, label):
        return False
    ok = True
    if wit.get("present") is not True:
        err(f"{label}.present must be true")
        ok = False
    if wit.get("m") != 65:
        err(f"{label}.m must be 65")
        ok = False
    if wit.get("geometry") != geom["name"]:
        err(f"{label}.geometry must be {geom['name']}")
        ok = False
    if wit.get("routing") != "hot":
        err(f"{label}.routing must be hot")
        ok = False
    if wit.get("format") != FORMATS[0]:
        err(f"{label}.format must be {FORMATS[0]}")
        ok = False
    if wit.get("ran") is not True:
        err(f"{label}.ran must be true")
        ok = False
    if wit.get("status") != "diverged":
        err(f"{label}.status must be diverged")
        ok = False
    if wit.get("wide_path_used") != "wide" or wit.get("grouped_path_used") != "grouped":
        err(f"{label}: path labels must be wide/grouped")
        ok = False
    if wit.get("wide_avoids_grouped") is not True:
        err(f"{label}.wide_avoids_grouped must be true")
        ok = False
    if wit.get("is_parity_failure") is not False:
        err(f"{label}.is_parity_failure must be false")
        ok = False
    if wit.get("divergence_observed") is not True:
        err(f"{label}.divergence_observed must be true")
        ok = False
    if wit.get("wide_vs_m1_mismatch_total") != 0:
        err(f"{label}.wide_vs_m1_mismatch_total must be 0")
        ok = False
    gvm1 = wit.get("grouped_vs_m1_mismatch_total")
    gvw = wit.get("grouped_vs_wide_mismatch_total")
    rows = wit.get("rows_differing")
    if not (is_uint(gvm1) and gvm1 > 0):
        err(f"{label}.grouped_vs_m1_mismatch_total must be > 0")
        ok = False
    if gvw != gvm1:
        err(f"{label}: grouped_vs_wide_mismatch_total must equal grouped_vs_m1_mismatch_total")
        ok = False
    if not (is_uint(rows) and 1 <= rows <= 65):
        err(f"{label}.rows_differing must be in 1..65")
        ok = False
    fd = wit.get("first_diff")
    if not isinstance(fd, dict):
        err(f"{label}.first_diff must be an object")
        ok = False
    else:
        exact_keys(fd, ["row", "col", "grouped_hex", "m1_hex", "wide_hex", "xor"], err,
                   f"{label}.first_diff")
        gh, mh, wh, xh = (fd.get("grouped_hex"), fd.get("m1_hex"), fd.get("wide_hex"), fd.get("xor"))
        if not (is_hex32(gh) and is_hex32(mh) and is_hex32(wh) and is_hex32(xh)):
            err(f"{label}.first_diff: bad hex values")
            ok = False
        else:
            if gh == mh:
                err(f"{label}.first_diff: grouped_hex equals m1_hex")
                ok = False
            if wh != mh:
                err(f"{label}.first_diff: wide_hex != m1_hex")
                ok = False
            if int(xh, 16) != (int(gh, 16) ^ int(mh, 16)):
                err(f"{label}.first_diff: xor != grouped ^ m1")
                ok = False
        if not (is_uint(fd.get("row")) and fd["row"] < 65):
            err(f"{label}.first_diff.row out of range")
            ok = False
        if not (is_uint(fd.get("col")) and fd["col"] < geom["k"]):
            err(f"{label}.first_diff.col out of range")
            ok = False
    gsha = wit.get("grouped_output_sha256")
    msha = wit.get("m1_output_sha256")
    wsha = wit.get("wide_output_sha256")
    if not (is_hex64(gsha) and is_hex64(msha) and is_hex64(wsha)):
        err(f"{label}: bad output hashes")
        ok = False
    else:
        if gsha == msha:
            err(f"{label}: grouped_output_sha256 == m1_output_sha256")
            ok = False
        if msha != wsha:
            err(f"{label}: m1_output_sha256 != wide_output_sha256")
            ok = False
    v65 = verification.get("M_65")
    if isinstance(v65, dict):
        rt = v65.get("routing", {})
        hot = rt.get("hot", {}) if isinstance(rt, dict) else {}
        fmts = hot.get("formats", {}) if isinstance(hot, dict) else {}
        raw = fmts.get(FORMATS[0], {}) if isinstance(fmts, dict) else {}
        outs = raw.get("outputs", {}) if isinstance(raw, dict) else {}
        gb = raw.get("grouped_boundary", {}) if isinstance(raw, dict) else {}
        if isinstance(outs, dict) and is_hex64(msha) and outs.get("m1_sha256") != msha:
            err(f"{label}.m1_output_sha256 != M_65 hot raw outputs.m1_sha256")
            ok = False
        if isinstance(gb, dict) and is_hex64(gsha) and gb.get("grouped_output_sha256") != gsha:
            err(f"{label}.grouped_output_sha256 != M_65 hot raw grouped_boundary")
            ok = False
        if isinstance(gb, dict):
            for k in ("m", "status", "wide_path_used", "grouped_path_used",
                      "wide_avoids_grouped", "is_parity_failure",
                      "grouped_vs_m1_mismatch_total", "grouped_vs_wide_mismatch_total",
                      "rows_differing", "first_diff"):
                if gb.get(k) != wit.get(k):
                    err(f"{label}.{k} inconsistent with M_65 hot raw grouped_boundary")
                    ok = False
    else:
        err(f"{label}: M_65 missing from verification")
        ok = False
    return ok


def canonical_schedule(rounds, npaths):
    if npaths == 1:
        return [[0] for _ in range(rounds)]
    if npaths == 2:
        return [[0, 1] if r % 2 == 0 else [1, 0] for r in range(rounds)]
    base = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]
    return [base[r % 6] for r in range(rounds)]


def expected_paths(m):
    if m == 1:
        return ["m1_serial"]
    if m < 65:
        return ["wide", "m1_serial"]
    return ["wide", "m1_serial", "grouped"]


def validate_stats_obj(rep, values, seed, resamples, err, label):
    if not isinstance(rep, dict):
        err(f"{label}: expected stats object")
        return False
    if not exact_keys(rep, ["n", "median", "min", "max", "mean", "stdev", "mad", "ci95"], err, label):
        return False
    st = compute_stats(values, seed, resamples)
    ok = True
    if rep.get("n") != len(values):
        err(f"{label}.n {rep.get('n')!r} != {len(values)}")
        ok = False
    scale = max([abs(float(v)) for v in values] + [1e-9])
    for k in ("median", "min", "max", "mean", "stdev", "mad"):
        if not approx(rep.get(k), st[k], scale=scale):
            err(f"{label}.{k}: {rep.get(k)!r} != recomputed {st[k]!r}")
            ok = False
    ci = rep.get("ci95")
    if not (isinstance(ci, list) and len(ci) == 2 and is_num(ci[0]) and is_num(ci[1])):
        err(f"{label}.ci95: must be [lo, hi] numbers")
        ok = False
    else:
        if not approx(ci[0], st["ci95_lo"], scale=scale):
            err(f"{label}.ci95[0]: {ci[0]!r} != recomputed {st['ci95_lo']!r}")
            ok = False
        if not approx(ci[1], st["ci95_hi"], scale=scale):
            err(f"{label}.ci95[1]: {ci[1]!r} != recomputed {st['ci95_hi']!r}")
            ok = False
    return ok


def validate_benchmarks(benchmarks, runner, geom, verification, err, require_measured):
    label = "benchmarks"
    if not isinstance(benchmarks, dict):
        err(f"{label}: expected object")
        return False, []
    m_values = runner["m_values"]
    expected_keys = {"M_" + str(m) for m in m_values}
    if set(benchmarks.keys()) != expected_keys:
        if require_measured:
            err(f"{label}: keys {sorted(benchmarks.keys())} != {sorted(expected_keys)}")
        else:
            extra = set(benchmarks.keys()) - expected_keys
            if extra:
                err(f"{label}: unexpected keys {sorted(extra)}")
    ok = True
    measured_all = True
    rounds = runner["rounds"]
    warmup = runner["warmup"]
    resamples = runner["bootstrap_resamples"]
    for m in m_values:
        bl = f"{label}.M_{m}"
        bj = benchmarks.get(f"M_{m}")
        if bj is None:
            continue
        paths = expected_paths(m)
        keys = ["m", "warmup", "rounds", "paths", "schedule", "schedule_balance",
                "samples", "stats", "bandwidth", "ratios", "output_check", "status", "error"]
        if not isinstance(bj, dict):
            err(f"{bl}: expected object")
            ok = False
            continue
        if not require_measured:
            # Dry-run skeleton.
            if bj.get("status") == "not_run":
                if bj.get("m") != m:
                    err(f"{bl}.m != {m}")
                    ok = False
                if bj.get("paths") != paths:
                    err(f"{bl}.paths != {paths}")
                    ok = False
                sch = bj.get("schedule")
                if isinstance(sch, list) and len(sch) == rounds:
                    for r, ent in enumerate(sch):
                        if not isinstance(ent, dict) or ent.get("round") != r or ent.get("order") != [paths[i] for i in canonical_schedule(rounds, len(paths))[r]]:
                            err(f"{bl}.schedule[{r}]: not canonical counterbalanced order")
                            ok = False
                            break
                continue
        exact_keys(bj, keys, err, bl)
        if bj.get("m") != m:
            err(f"{bl}.m != {m}")
            ok = False
        if bj.get("warmup") != warmup:
            err(f"{bl}.warmup != {warmup}")
            ok = False
        if bj.get("rounds") != rounds:
            err(f"{bl}.rounds != {rounds}")
            ok = False
        if bj.get("paths") != paths:
            err(f"{bl}.paths != {paths}")
            ok = False
        if require_measured and bj.get("status") != "measured_success":
            err(f"{bl}.status must be measured_success, got {bj.get('status')!r}")
            ok = False
            measured_all = False
        if bj.get("status") == "measured_success" and bj.get("error") != "":
            err(f"{bl}.error must be empty for measured_success")
            ok = False
        if bj.get("status") == "not_run":
            continue
        # schedule + balance
        sch = bj.get("schedule")
        canon = canonical_schedule(rounds, len(paths))
        sched_ok = isinstance(sch, list) and len(sch) == rounds
        if not sched_ok:
            err(f"{bl}.schedule: must be a list of {rounds} rounds")
            ok = False
        else:
            for r, ent in enumerate(sch):
                if not isinstance(ent, dict) or set(ent.keys()) != {"round", "order"}:
                    err(f"{bl}.schedule[{r}]: bad keys")
                    sched_ok = False
                    break
                if ent.get("round") != r:
                    err(f"{bl}.schedule[{r}].round != {r}")
                    sched_ok = False
                want = [paths[i] for i in canon[r]]
                if ent.get("order") != want:
                    err(f"{bl}.schedule[{r}].order {ent.get('order')!r} != canonical {want!r}")
                    sched_ok = False
            if not sched_ok:
                ok = False
        bal = bj.get("schedule_balance")
        if sched_ok and isinstance(bal, dict):
            if not exact_keys(bal, ["samples_per_path", "path_count", "position_counts",
                                    "pair_order_counts", "max_position_imbalance",
                                    "max_pair_imbalance"], err, f"{bl}.schedule_balance"):
                ok = False
            pos = {p: [0] * len(paths) for p in paths}
            pair = {a: {b: 0 for b in paths if b != a} for a in paths}
            for ent in sch:
                order = ent["order"]
                for i, a in enumerate(order):
                    pos[a][i] += 1
                    for b in order[i + 1:]:
                        pair[a][b] += 1
            max_pos = 0
            for a in paths:
                max_pos = max(max_pos, max(pos[a]) - min(pos[a]))
            max_pair = 0
            for a in paths:
                for b in paths:
                    if a != b:
                        max_pair = max(max_pair, abs(pair[a][b] - pair[b][a]))
            if bal.get("samples_per_path") != rounds or bal.get("path_count") != len(paths):
                err(f"{bl}.schedule_balance: samples_per_path/path_count mismatch")
                ok = False
            if bal.get("position_counts") != pos:
                err(f"{bl}.schedule_balance.position_counts != recomputed")
                ok = False
            if bal.get("pair_order_counts") != pair:
                err(f"{bl}.schedule_balance.pair_order_counts != recomputed")
                ok = False
            if bal.get("max_position_imbalance") != max_pos:
                err(f"{bl}.schedule_balance.max_position_imbalance != {max_pos}")
                ok = False
            if bal.get("max_pair_imbalance") != max_pair:
                err(f"{bl}.schedule_balance.max_pair_imbalance != {max_pair}")
                ok = False
            if len(paths) >= 2 and (max_pos != 0 or max_pair != 0):
                err(f"{bl}.schedule: not exactly counterbalanced (pos={max_pos}, pair={max_pair})")
                ok = False
        elif sched_ok:
            err(f"{bl}.schedule_balance missing/not object")
            ok = False
        # samples
        samples = bj.get("samples")
        per_path = {}
        samples_ok = isinstance(samples, dict) and set(samples.keys()) == set(paths)
        if not samples_ok:
            err(f"{bl}.samples: must have keys {paths}")
            ok = False
        else:
            for p in paths:
                arr = samples.get(p)
                if not isinstance(arr, list) or len(arr) != rounds:
                    err(f"{bl}.samples.{p}: must have {rounds} samples")
                    ok = False
                    samples_ok = False
                    continue
                # expected (round, position) sequence for this path from canonical schedule
                seq = []
                for r in range(rounds):
                    seq.append((r, canon[r].index(paths.index(p))))
                got = []
                vals_k, vals_w = [], []
                for i, s in enumerate(arr):
                    sl = f"{bl}.samples.{p}[{i}]"
                    if not isinstance(s, dict) or not exact_keys(s, ["round", "position", "kernel_ms",
                                                                     "wall_ms", "ok", "error"], err, sl):
                        samples_ok = False
                        continue
                    if not (is_uint(s.get("round")) and is_uint(s.get("position"))):
                        err(f"{sl}: round/position must be uints")
                        samples_ok = False
                        continue
                    got.append((s["round"], s["position"]))
                    if not (is_num(s.get("kernel_ms")) and s["kernel_ms"] > 0):
                        err(f"{sl}.kernel_ms must be finite > 0")
                        samples_ok = False
                    if not (is_num(s.get("wall_ms")) and s["wall_ms"] > 0):
                        err(f"{sl}.wall_ms must be finite > 0")
                        samples_ok = False
                    if s.get("ok") is not True:
                        err(f"{sl}.ok must be true")
                        samples_ok = False
                    if s.get("error") != "":
                        err(f"{sl}.error must be empty")
                        samples_ok = False
                    vals_k.append(float(s["kernel_ms"]))
                    vals_w.append(float(s["wall_ms"]))
                if got != seq:
                    err(f"{bl}.samples.{p}: (round, position) sequence {got} != schedule {seq}")
                    samples_ok = False
                per_path[p] = {"kernel_ms": vals_k, "wall_ms": vals_w}
                if not samples_ok:
                    ok = False
        if not samples_ok:
            ok = False
            continue
        # stats
        stats = bj.get("stats")
        stats_ok = isinstance(stats, dict) and set(stats.keys()) == set(paths)
        if not stats_ok:
            err(f"{bl}.stats: must have keys {paths}")
            ok = False
        else:
            for p in paths:
                pi = ["wide", "m1_serial", "grouped"].index(p)
                sp = stats.get(p)
                if not isinstance(sp, dict) or not exact_keys(sp, ["kernel_ms", "wall_ms"], err,
                                                              f"{bl}.stats.{p}"):
                    stats_ok = False
                    continue
                if not validate_stats_obj(sp.get("kernel_ms"), per_path[p]["kernel_ms"],
                                          BASE_SEED ^ (m << 8) ^ pi, resamples, err,
                                          f"{bl}.stats.{p}.kernel_ms"):
                    stats_ok = False
                if not validate_stats_obj(sp.get("wall_ms"), per_path[p]["wall_ms"],
                                          BASE_SEED ^ (m << 8) ^ pi ^ 0x55, resamples, err,
                                          f"{bl}.stats.{p}.wall_ms"):
                    stats_ok = False
        if not stats_ok:
            ok = False
        # bandwidth
        ec = None
        vmj = verification.get(f"M_{m}")
        if m == 1:
            ec = [0] * geom["experts"]
        elif isinstance(vmj, dict):
            try:
                ec = vmj["routing"]["uniform"]["formats"][FORMATS[0]]["schedule"]["expert_counts"]
            except (KeyError, TypeError):
                ec = None
        if not isinstance(ec, list):
            err(f"{bl}: cannot cross-check bandwidth without verification expert_counts")
            ok = False
        else:
            bw = bj.get("bandwidth")
            if not isinstance(bw, dict) or set(bw.keys()) != set(paths):
                err(f"{bl}.bandwidth: must have keys {paths}")
                ok = False
            else:
                for p in paths:
                    bl2 = f"{bl}.bandwidth.{p}"
                    b = bw.get(p)
                    if not isinstance(b, dict) or not exact_keys(
                            b, ["weights_bytes", "x_bytes", "y_bytes", "total_bytes",
                                "median_gbps", "min_gbps", "max_gbps"], err, bl2):
                        ok = False
                        continue
                    exp = bandwidth_expected(geom, m, p, ec, u2=False)
                    for kk in ("weights_bytes", "x_bytes", "y_bytes", "total_bytes"):
                        if b.get(kk) != exp[kk]:
                            err(f"{bl2}.{kk}: {b.get(kk)!r} != expected {exp[kk]}")
                            ok = False
                    ks = stats[p]["kernel_ms"] if isinstance(stats, dict) and isinstance(stats.get(p), dict) else {}
                    for gk, sk in (("median_gbps", "median"), ("min_gbps", "min"), ("max_gbps", "max")):
                        want = gbps_from_bytes(exp["total_bytes"], ks.get(sk, 0.0))
                        if not approx(b.get(gk), want, scale=max(want, 1.0)):
                            err(f"{bl2}.{gk}: {b.get(gk)!r} != expected {want!r}")
                            ok = False
        # ratios
        ratios = bj.get("ratios")
        blocks = []
        if m >= 2:
            blocks.append(("wide_vs_m1_serial", "wide", "m1_serial", "m1"))
        if m >= 65:
            blocks.append(("wide_vs_grouped", "wide", "grouped", "grouped"))
            blocks.append(("grouped_vs_m1_serial", "grouped", "m1_serial", "m1"))
        if not isinstance(ratios, dict):
            err(f"{bl}.ratios: expected object")
            ok = False
        elif set(ratios.keys()) != {b[0] for b in blocks}:
            err(f"{bl}.ratios: keys {sorted(ratios.keys())} != {sorted(b[0] for b in blocks)}")
            ok = False
        else:
            for bname, aname, bname2, bshort in blocks:
                rl = f"{bl}.ratios.{bname}"
                rb = ratios.get(bname)
                if not isinstance(rb, dict) or not exact_keys(rb, ["kernel_ms", "wall_ms"], err, rl):
                    ok = False
                    continue
                for metric in ("kernel_ms", "wall_ms"):
                    ml = f"{rl}.{metric}"
                    mm = rb.get(metric)
                    ab_key = f"paired_{aname}_over_{bshort}"
                    ba_key = f"paired_{bshort}_over_{aname}_speedup"
                    if not isinstance(mm, dict) or not exact_keys(
                            mm, [ab_key, ba_key, f"ratio_of_medians_{aname}_over_{bshort}",
                                 f"speedup_of_medians_{bshort}_over_{aname}"], err, ml):
                        ok = False
                        continue
                    av = per_path[aname][metric]
                    bv = per_path[bname2][metric]
                    ab = [x / y for x, y in zip(av, bv)]
                    ba = [y / x for x, y in zip(av, bv)]
                    if not validate_stats_obj(mm.get(ab_key), ab, BASE_SEED ^ 0x11, resamples, err,
                                              f"{ml}.{ab_key}"):
                        ok = False
                    if not validate_stats_obj(mm.get(ba_key), ba, BASE_SEED ^ 0x22, resamples, err,
                                              f"{ml}.{ba_key}"):
                        ok = False
                    sa = compute_stats(av, BASE_SEED ^ 0x11, resamples)
                    sb = compute_stats(bv, BASE_SEED ^ 0x11, resamples)
                    rom = mm.get(f"ratio_of_medians_{aname}_over_{bshort}")
                    som = mm.get(f"speedup_of_medians_{bshort}_over_{aname}")
                    if not approx(rom, sa["median"] / sb["median"], scale=max(1.0, abs(sa["median"] / sb["median"]))):
                        err(f"{ml}: ratio_of_medians {rom!r} != {sa['median'] / sb['median']!r}")
                        ok = False
                    if not approx(som, sb["median"] / sa["median"], scale=max(1.0, abs(sb["median"] / sa["median"]))):
                        err(f"{ml}: speedup_of_medians {som!r} != {sb['median'] / sa['median']!r}")
                        ok = False
        # output_check
        oc = bj.get("output_check")
        if not isinstance(oc, dict) or not exact_keys(
                oc, ["expected_sha256", "actual_sha256", "match", "path_sha256",
                     "expected_path_sha256"], err, f"{bl}.output_check"):
            ok = False
        else:
            if oc.get("match") is not True:
                err(f"{bl}.output_check.match must be true")
                ok = False
            psha = oc.get("path_sha256")
            epsha = oc.get("expected_path_sha256")
            if not (isinstance(psha, dict) and isinstance(epsha, dict)
                    and set(psha.keys()) == set(paths) and set(epsha.keys()) == set(paths)):
                err(f"{bl}.output_check: path_sha256/expected_path_sha256 keys must be {paths}")
                ok = False
            else:
                for p in paths:
                    if not is_hex64(psha.get(p)) or not is_hex64(epsha.get(p)):
                        err(f"{bl}.output_check: bad hash for {p}")
                        ok = False
                    elif psha.get(p) != epsha.get(p):
                        err(f"{bl}.output_check.{p}: actual {psha.get(p)} != expected {epsha.get(p)}")
                        ok = False
                first_sorted = sorted(paths)[0]
                if oc.get("expected_sha256") != oc.get("actual_sha256") or \
                        oc.get("actual_sha256") != psha.get(first_sorted):
                    err(f"{bl}.output_check: expected_sha256/actual_sha256 must equal {first_sorted} sha")
                    ok = False
                # cross-check against verification
                if isinstance(vmj, dict):
                    try:
                        rawf = vmj["routing"]["uniform"]["formats"][FORMATS[0]]
                    except (KeyError, TypeError):
                        rawf = None
                    if isinstance(rawf, dict):
                        vouts = rawf.get("outputs", {})
                        want = {}
                        if m == 1:
                            want["m1_serial"] = vouts.get("m1_sha256")
                        else:
                            want["wide"] = vouts.get("wide_sha256")
                            want["m1_serial"] = vouts.get("m1_sha256")
                            if m >= 65:
                                gb = rawf.get("grouped_boundary", {})
                                want["grouped"] = gb.get("grouped_output_sha256") if isinstance(gb, dict) else None
                        for p in paths:
                            if epsha.get(p) != want.get(p):
                                err(f"{bl}.output_check.{p}: expected hash != verification output hash")
                                ok = False
                    else:
                        err(f"{bl}: verification M_{m} uniform raw missing for output cross-check")
                        ok = False
                else:
                    err(f"{bl}: verification M_{m} missing for output cross-check")
                    ok = False
    return ok, measured_all


def validate_verification(ver, runner, geom, evidence_dir, err, require_measured):
    """Validate verification section. Returns (ok, info) where info collects cross-check data."""
    info = {"u2_differs_any": False, "input_hashes": {}, "witness": None}
    if not isinstance(ver, dict):
        err("verification: expected object")
        return False, info
    ok = True
    m_values = runner["m_values"]
    if "scratch_contract" not in ver:
        err("verification.scratch_contract missing")
        return False, info
    sc_ok = validate_scratch_contract(ver["scratch_contract"], err, require_measured)
    if require_measured and not sc_ok:
        ok = False
    if "rejections" not in ver:
        err("verification.rejections missing")
        return False, info
    rej = ver["rejections"]
    if require_measured:
        if not validate_rejections(rej, err, True):
            ok = False
    else:
        if not isinstance(rej, dict):
            err("verification.rejections: expected object")
            ok = False
        elif rej.get("status") == "not_run":
            if rej.get("checks") != []:
                err("verification.rejections: not_run checks must be empty")
                ok = False
        else:
            validate_rejections(rej, err, False)
    allowed = {"scratch_contract", "rejections"} | {f"M_{m}" for m in m_values}
    extra = set(ver.keys()) - allowed
    if extra:
        err(f"verification: unexpected keys {sorted(extra)}")
        ok = False
    for m in m_values:
        vl = f"verification.M_{m}"
        vm = ver.get(f"M_{m}")
        if vm is None:
            if require_measured:
                err(f"{vl}: missing")
                ok = False
            continue
        if not isinstance(vm, dict):
            err(f"{vl}: expected object")
            ok = False
            continue
        if require_measured:
            if not exact_keys(vm, ["m", "status", "routing"] + (["wide_rejects_m1"] if m == 1 else []),
                              err, vl):
                ok = False
        if vm.get("m") != m:
            err(f"{vl}.m != {m}")
            ok = False
        vst = vm.get("status")
        if require_measured:
            if vst != "pass":
                err(f"{vl}.status must be pass, got {vst!r}")
                ok = False
        else:
            if not isinstance(vst, str) or vst not in ("pass", "not_run", "parity_fail", "hip_error", "fail"):
                err(f"{vl}.status: bad value {vst!r}")
                ok = False
        if m == 1 and require_measured:
            wr = vm.get("wide_rejects_m1")
            if not isinstance(wr, dict) or not exact_keys(
                    wr, ["scratch_bytes", "launch_status", "launch_status_u2", "device_error", "passed"],
                    err, f"{vl}.wide_rejects_m1"):
                ok = False
            else:
                if wr.get("scratch_bytes") != 0 or wr.get("launch_status") != "HM_INVALID_ARGUMENT" \
                        or wr.get("launch_status_u2") != "HM_INVALID_ARGUMENT" \
                        or wr.get("device_error") != 0 or wr.get("passed") is not True:
                    err(f"{vl}.wide_rejects_m1: M=1 rejection evidence invalid: {wr}")
                    ok = False
        routing = vm.get("routing")
        if not isinstance(routing, dict):
            if require_measured or vst != "not_run":
                err(f"{vl}.routing: expected object")
                ok = False
            continue
        if vst == "not_run" and not require_measured:
            # Dry-run skeleton: check minimal shape.
            for rn in ROUTINGS:
                rj = routing.get(rn)
                if not isinstance(rj, dict):
                    err(f"{vl}.routing.{rn}: missing in not_run receipt")
                    ok = False
                    continue
                rt = rj.get("router")
                if not isinstance(rt, dict) or rt.get("status") != "not_run":
                    err(f"{vl}.routing.{rn}.router: must be not_run")
                    ok = False
                fmts = rj.get("formats")
                if not isinstance(fmts, dict) or set(fmts.keys()) != set(FORMATS):
                    err(f"{vl}.routing.{rn}.formats: must have {FORMATS}")
                    ok = False
                    continue
                for fn in FORMATS:
                    fj = fmts.get(fn)
                    if not isinstance(fj, dict) or fj.get("status") != "not_run":
                        err(f"{vl}.routing.{rn}.formats.{fn}: must be not_run")
                        ok = False
            continue
        if set(routing.keys()) != set(ROUTINGS):
            if require_measured or vst not in ("not_run",):
                err(f"{vl}.routing: keys {sorted(routing.keys())} != {ROUTINGS}")
                ok = False
        hashes_for_m = {}
        ec_by_routing = {}
        for rn in ROUTINGS:
            rl = f"{vl}.routing.{rn}"
            rj = routing.get(rn)
            if not isinstance(rj, dict):
                err(f"{rl}: missing")
                ok = False
                continue
            if require_measured:
                if not exact_keys(rj, ["router", "formats"], err, rl):
                    ok = False
            rt_ok = validate_router(rj.get("router"), m, err, require_measured, f"{rl}.router")
            if require_measured and not rt_ok:
                ok = False
            fmts = rj.get("formats")
            if not isinstance(fmts, dict):
                err(f"{rl}.formats: expected object")
                ok = False
                continue
            if set(fmts.keys()) != set(FORMATS):
                err(f"{rl}.formats: keys {sorted(fmts.keys())} != {FORMATS}")
                ok = False
                continue
            ec_for_routing = {}
            raw_outs = None
            for fn in FORMATS:
                fl = f"{rl}.formats.{fn}"
                fj = fmts.get(fn)
                if not isinstance(fj, dict):
                    err(f"{fl}: expected object")
                    ok = False
                    continue
                if m == 1:
                    fok = validate_m1_format(fj, geom, fn, err, require_measured, fl)
                    if require_measured and not fok:
                        ok = False
                    if require_measured:
                        inp = fj.get("input_sha256")
                        if is_hex64(inp):
                            hashes_for_m.setdefault("input", set()).add(inp)
                        outs = fj.get("outputs")
                        if isinstance(outs, dict):
                            if not is_hex64(outs.get("m1_sha256")) or not is_hex64(outs.get("dedup_sha256")):
                                ok = False
                            if fn == FORMATS[0]:
                                raw_outs = outs
                        if not validate_sidecar_ref(fj, fj.get("outputs"), None, m, geom,
                                                    evidence_dir, err, fl, require_measured):
                            ok = False
                else:
                    fok, ec, outs = validate_mn_format(fj, m, geom, fn, err, require_measured, fl)
                    if require_measured and not fok:
                        ok = False
                    if ec is not None:
                        ec_for_routing[fn] = ec
                    if require_measured:
                        inp = fj.get("input_sha256")
                        if is_hex64(inp):
                            hashes_for_m.setdefault("input", set()).add(inp)
                        if fn == FORMATS[0]:
                            raw_outs = outs
                        elif isinstance(raw_outs, dict) and isinstance(outs, dict):
                            differs = fj.get("u2_differs_from_raw")
                            same_hash = outs.get("wide_sha256") == raw_outs.get("wide_sha256")
                            if differs is True and same_hash:
                                err(f"{fl}: u2_differs_from_raw true but wide_sha256 equals raw")
                                ok = False
                            if differs is False and not same_hash:
                                err(f"{fl}: u2_differs_from_raw false but wide_sha256 differs from raw")
                                ok = False
                            if differs is True:
                                info["u2_differs_any"] = True
                        gb = fj.get("grouped_boundary")
                        if not validate_sidecar_ref(fj, outs, gb, m, geom, evidence_dir, err, fl,
                                                    require_measured):
                            ok = False
            if require_measured and m >= 2 and len(ec_for_routing) == 2:
                if ec_for_routing[FORMATS[0]] != ec_for_routing[FORMATS[1]]:
                    err(f"{rl}: expert_counts differ between raw and u2 formats")
                    ok = False
            ec_by_routing[rn] = ec_for_routing
        if require_measured and m >= 2 and len(ec_by_routing) == 2:
            raw0 = ec_by_routing["uniform"].get(FORMATS[0])
            raw1 = ec_by_routing["hot"].get(FORMATS[0])
            if raw0 is not None and raw1 is not None and raw0 == raw1:
                err(f"{vl}: uniform and hot expert_counts are identical (routing not exercised?)")
                ok = False
        if require_measured:
            # input hash must be identical across routings/formats within M
            inps = hashes_for_m.get("input", set())
            if len(inps) != 1:
                err(f"{vl}: input_sha256 inconsistent across routings/formats: {sorted(inps)}")
                ok = False
            else:
                info["input_hashes"][m] = next(iter(inps))
            # router ids must differ between uniform and hot
            try:
                uid = routing["uniform"]["router"]["ids_sha256"]
                hid = routing["hot"]["router"]["ids_sha256"]
                if uid == hid:
                    err(f"{vl}: uniform and hot router ids_sha256 are identical")
                    ok = False
                uo = routing["uniform"]["formats"][FORMATS[0]]["outputs"]
                ho = routing["hot"]["formats"][FORMATS[0]]["outputs"]
                kk = "m1_sha256" if m == 1 else "wide_sha256"
                if uo.get(kk) == ho.get(kk):
                    err(f"{vl}: uniform and hot {kk} are identical (routing not exercised)")
                    ok = False
            except (KeyError, TypeError):
                pass
    if require_measured:
        if len(set(info["input_hashes"].values())) != len(m_values):
            err("verification: input_sha256 must differ across M values")
            ok = False
        if not info["u2_differs_any"]:
            err("verification: U2 never differs from raw on any fixture")
            ok = False
    return ok, info


def validate_sidecar_ref(fe, outs, gb, m, geom, evidence_dir, err, label, require):
    esc = fe.get("evidence_sidecar")
    if esc is None:
        if require:
            err(f"{label}: missing evidence_sidecar")
            return False
        return True
    if not require:
        return True
    if not isinstance(esc, dict) or not exact_keys(esc, ["file", "bytes", "sha256"], err,
                                                   f"{label}.evidence_sidecar"):
        return False
    if esc.get("file") != f"M_{m}.json":
        err(f"{label}.evidence_sidecar.file must be M_{m}.json")
        return False
    if not is_hex64(esc.get("sha256")) or not is_uint(esc.get("bytes")):
        err(f"{label}.evidence_sidecar: bad bytes/sha256")
        return False
    if not evidence_dir:
        err(f"{label}: missing --evidence-dir for measured_success sidecar validation")
        return False
    path = Path(evidence_dir) / esc["file"]
    if not path.is_file():
        err(f"{label}.evidence_sidecar: missing file {path}")
        return False
    data = path.read_bytes()
    if len(data) != esc["bytes"]:
        err(f"{label}.evidence_sidecar: size {len(data)} != {esc['bytes']}")
        return False
    if sha256_bytes(data) != esc["sha256"]:
        err(f"{label}.evidence_sidecar: sha256 mismatch for {path}")
        return False
    try:
        side = loads_strict(data.decode("utf-8"))
    except (UnicodeDecodeError, StrictJSONError, json.JSONDecodeError) as e:
        err(f"{label}.evidence_sidecar: invalid JSON: {e}")
        return False
    if not isinstance(side, dict) or set(side.keys()) != {"schema", "m", "geometry", "routing"}:
        err(f"{label}.evidence_sidecar: bad top-level keys")
        return False
    if side.get("schema") != SIDECAR_SCHEMA or side.get("m") != m or side.get("geometry") != geom["name"]:
        err(f"{label}.evidence_sidecar: schema/m/geometry mismatch")
        return False
    rt = side.get("routing")
    if not isinstance(rt, dict) or set(rt.keys()) != set(ROUTINGS):
        err(f"{label}.evidence_sidecar: routing keys mismatch")
        return False
    rn = label.split(".")[-3] if False else None
    # Identify routing/format from label: verification.M_m.routing.<rn>.formats.<fn>
    parts = label.split(".")
    try:
        rn = parts[3]
        fn = parts[5]
    except IndexError:
        err(f"{label}: internal label parse error")
        return False
    one = rt.get(rn)
    if not isinstance(one, dict) or set(one.keys()) != set(FORMATS):
        err(f"{label}.evidence_sidecar: formats mismatch for {rn}")
        return False
    f2 = one.get(fn)
    if not isinstance(f2, dict):
        err(f"{label}.evidence_sidecar: missing {rn}/{fn}")
        return False
    if f2.get("outputs") != outs:
        err(f"{label}.evidence_sidecar: outputs do not match receipt")
        return False
    if gb is not None:
        if f2.get("grouped_boundary") != gb:
            err(f"{label}.evidence_sidecar: grouped_boundary does not match receipt")
            return False
    else:
        if "grouped_boundary" in f2:
            err(f"{label}.evidence_sidecar: unexpected grouped_boundary for M < 65")
            return False
    return True


def validate_checks(checks, err, require_pass):
    label = "checks"
    if not isinstance(checks, dict):
        err(f"{label}: expected object")
        return False
    if require_pass:
        if not exact_keys(checks, CHECK_KEYS, err, label):
            return False
        ok = True
        for k in CHECK_KEYS:
            if checks.get(k) != "pass":
                err(f"{label}.{k}: must be pass, got {checks.get(k)!r}")
                ok = False
        return ok
    for k, v in checks.items():
        if k not in CHECK_KEYS:
            err(f"{label}: unexpected key {k!r}")
            return False
        if not isinstance(v, str) or v not in ("pass", "fail", "incomplete", "not_run", "not_applicable"):
            err(f"{label}.{k}: bad value {v!r}")
            return False
    return True


# ---------------------------------------------------------------------------
# Top-level validation
# ---------------------------------------------------------------------------
def validate(receipt, evidence_dir=None, exit_code=None, expect_status=None):
    errs = []
    err = errs.append
    summary = {"status": None, "m_values": None, "geometry": None}

    def fail(msg):
        err(msg)

    TOP = ["schema", "runner", "provenance", "memory_budget", "verification",
           "grouped_boundary_witness", "benchmarks", "checks", "overall_status",
           "overall_reason"]
    if not isinstance(receipt, dict):
        fail("receipt: expected JSON object")
        return errs, summary
    exact_keys(receipt, TOP, err, "receipt", optional=["first_mismatch"])
    if receipt.get("schema") != SCHEMA:
        fail(f"receipt.schema must be {SCHEMA}, got {receipt.get('schema')!r}")
    status = receipt.get("overall_status")
    if status not in EXIT_CODES:
        fail(f"overall_status: bad value {status!r}")
        return errs, summary
    summary["status"] = status
    if expect_status is not None and status != expect_status:
        fail(f"overall_status: expected {expect_status!r}, got {status!r}")
    if exit_code is not None:
        if exit_code != EXIT_CODES[status]:
            fail(f"exit code {exit_code} != required {EXIT_CODES[status]} for status {status}")
    reason = receipt.get("overall_reason")
    if not isinstance(reason, str) or not reason:
        fail("overall_reason: must be a non-empty string")
    runner = receipt.get("runner")
    geom = None
    if not isinstance(runner, dict):
        fail("runner: expected object")
    else:
        validate_runner(runner, err, geom)
        gm = runner.get("geometry")
        if isinstance(gm, dict) and gm.get("name") in GEOMETRIES:
            geom = dict(GEOMETRIES[gm["name"]])
            geom["name"] = gm["name"]
            summary["geometry"] = gm["name"]
        ms = runner.get("m_values")
        if isinstance(ms, list) and all(is_uint(x) for x in ms):
            summary["m_values"] = ms
    prov = receipt.get("provenance")
    if not isinstance(prov, dict):
        fail("provenance: expected object")
    elif geom is not None:
        validate_provenance(prov, err, require_ok=(status == "measured_success"))
    mb = receipt.get("memory_budget")
    if not isinstance(mb, dict):
        fail("memory_budget: expected object")
    elif geom is not None and isinstance(runner, dict) and isinstance(runner.get("m_values"), list) \
            and runner["m_values"] and all(is_uint(x) for x in runner["m_values"]):
        validate_memory_budget(mb, err, geom, max(runner["m_values"]))
    ver = receipt.get("verification")
    wit = receipt.get("grouped_boundary_witness")
    benches = receipt.get("benchmarks")
    checks = receipt.get("checks")
    if status == "measured_success":
        if geom is None or not isinstance(runner, dict) or runner.get("verify_only") is not False:
            fail("measured_success requires valid geometry and verify_only=false")
        if isinstance(runner, dict) and runner.get("m_values") != REQUIRED_M:
            fail(f"measured_success requires m_values == {REQUIRED_M}, got {runner.get('m_values')!r}")
        if evidence_dir is None:
            fail("measured_success requires --evidence-dir to validate sidecars")
        if isinstance(prov, dict) and isinstance(prov.get("device"), dict):
            if prov["device"].get("status") != "ok":
                fail("measured_success requires provenance.device.status == ok")
        if isinstance(ver, dict) and geom is not None and isinstance(runner, dict):
            vok, info = validate_verification(ver, runner, geom, evidence_dir, err, True)
            if not vok:
                pass
            if isinstance(wit, dict):
                if not validate_witness(wit, geom, ver, err):
                    pass
            else:
                fail("grouped_boundary_witness: expected object for measured_success")
        else:
            fail("verification missing for measured_success")
        if isinstance(benches, dict) and isinstance(runner, dict) and geom is not None and isinstance(ver, dict):
            bok, _ = validate_benchmarks(benches, runner, geom, ver, err, True)
            if not bok:
                pass
        else:
            fail("benchmarks missing for measured_success")
        if not validate_checks(checks, err, True):
            pass
        if "first_mismatch" in receipt:
            fail("measured_success must not carry first_mismatch")
    elif status == "not_run":
        if isinstance(prov, dict) and isinstance(prov.get("device"), dict):
            dstat = prov["device"].get("status")
            arch = prov["device"].get("gcn_arch", "")
            if dstat == "not_run":
                if reason != "dry_run":
                    fail("not_run with device.status not_run must have overall_reason == dry_run")
                if geom is None or not isinstance(runner, dict):
                    fail("dry_run receipt missing runner/geometry")
                else:
                    if not isinstance(ver, dict):
                        fail("dry_run verification must be an object")
                    else:
                        validate_verification(ver, runner, geom, evidence_dir, err, False)
                    if isinstance(wit, dict):
                        if wit.get("present") is not False or wit.get("ran") is not False:
                            fail("dry_run witness must have present=false, ran=false")
                    else:
                        fail("dry_run witness must be an object")
                    if isinstance(benches, dict) and isinstance(runner, dict) and geom is not None and isinstance(ver, dict):
                        validate_benchmarks(benches, runner, geom, ver, err, False)
                    else:
                        fail("dry_run benchmarks missing")
                    if not validate_checks(checks, err, False):
                        pass
                    if isinstance(checks, dict) and any(v != "not_run" for v in checks.values()):
                        fail("dry_run checks must all be not_run")
            elif dstat == "wrong_arch_or_rejected":
                if not isinstance(arch, str) or not arch or arch.startswith(TARGET_ARCH):
                    fail(f"wrong_arch receipt must record a non-{TARGET_ARCH} gcn_arch, got {arch!r}")
                if not (reason.startswith("wrong_arch") or reason.startswith("hipGetDeviceCount")
                        or reason.startswith("hipSetDevice") or reason.startswith("hipGetDeviceProperties")
                        or reason == "no_hip_device"):
                    fail(f"wrong_arch receipt has unexpected reason {reason!r}")
                if ver != {} or benches != {} or checks != {} or wit != {}:
                    fail("wrong_arch receipt must have empty verification/benchmarks/checks/witness")
            else:
                fail(f"not_run receipt has unexpected device.status {dstat!r}")
        else:
            fail("not_run receipt missing provenance.device")
        if "first_mismatch" in receipt:
            fail("not_run receipt must not carry first_mismatch")
    elif status == "parity_fail":
        marker = False
        if isinstance(ver, dict):
            sc = ver.get("scratch_contract")
            if isinstance(sc, dict) and sc.get("status") == "fail":
                marker = True
            rj = ver.get("rejections")
            if isinstance(rj, dict) and rj.get("status") == "fail":
                marker = True
            for k, v in ver.items():
                if k.startswith("M_") and isinstance(v, dict):
                    if v.get("status") in ("parity_fail", "fail"):
                        marker = True
                    rt = v.get("routing")
                    if isinstance(rt, dict):
                        for rj2 in rt.values():
                            if isinstance(rj2, dict):
                                rtr = rj2.get("router")
                                if isinstance(rtr, dict) and rtr.get("status") == "fail":
                                    marker = True
                                fmts = rj2.get("formats")
                                if isinstance(fmts, dict):
                                    for fj in fmts.values():
                                        if isinstance(fj, dict):
                                            if fj.get("status") in ("parity_fail", "fail", "hip_error"):
                                                if fj.get("status") != "hip_error":
                                                    marker = True
                                            sch = fj.get("schedule")
                                            if isinstance(sch, dict) and sch.get("status") == "fail":
                                                marker = True
        if isinstance(benches, dict):
            for bj in benches.values():
                if isinstance(bj, dict) and (bj.get("status") == "parity_fail"
                                             or (isinstance(bj.get("output_check"), dict)
                                                 and bj["output_check"].get("match") is False)):
                    marker = True
        if not marker:
            fail("parity_fail receipt has no concrete failing evidence")
        if isinstance(prov, dict) and isinstance(prov.get("device"), dict):
            if prov["device"].get("status") != "ok":
                fail("parity_fail receipt must come from an ok gfx1151 device")
        if not isinstance(checks, dict) or checks.get("all") != "fail":
            fail("parity_fail receipt must have checks.all == fail")
        # Validate structure of present M entries leniently.
        if isinstance(ver, dict) and geom is not None and isinstance(runner, dict):
            validate_verification(ver, runner, geom, evidence_dir, err, False)
        if "first_mismatch" in receipt and not isinstance(receipt["first_mismatch"], dict):
            fail("first_mismatch must be an object")
    elif status == "incomplete":
        if isinstance(ver, dict) and geom is not None and isinstance(runner, dict):
            validate_verification(ver, runner, geom, evidence_dir, err, False)
        if isinstance(checks, dict):
            if checks.get("all") == "fail" or any(v == "fail" for v in checks.values()):
                fail("incomplete receipt must not have failing checks (parity_fail would take precedence)")
            if checks.get("all") != "incomplete":
                fail(f"incomplete receipt must have checks.all == incomplete, got {checks.get('all')!r}")
        else:
            fail("incomplete receipt missing checks")
        # Require an incompleteness marker.
        markers = False
        if isinstance(runner, dict) and runner.get("verify_only") is True:
            markers = True
        if isinstance(checks, dict) and checks.get("timings_complete_all") != "pass":
            markers = True
        if isinstance(checks, dict) and checks.get("grouped_boundary_witness_all") != "pass":
            markers = True
        if isinstance(benches, dict) and any(isinstance(bj, dict) and bj.get("status") != "measured_success"
                                             for bj in benches.values()):
            markers = True
        if isinstance(wit, dict) and wit.get("present") is not True:
            markers = True
        if isinstance(runner, dict) and runner.get("m_values") != REQUIRED_M:
            markers = True
        if not markers:
            fail("incomplete receipt has no incompleteness marker")
    elif status == "hip_error":
        marker = False
        if isinstance(prov, dict) and isinstance(prov.get("device"), dict):
            if prov["device"].get("status") == "hip_error":
                marker = True
        if isinstance(ver, dict):
            for k, v in ver.items():
                if k.startswith("M_") and isinstance(v, dict):
                    if v.get("status") == "hip_error":
                        marker = True
                    rt = v.get("routing")
                    if isinstance(rt, dict):
                        for rj2 in rt.values():
                            if isinstance(rj2, dict):
                                fmts = rj2.get("formats")
                                if isinstance(fmts, dict):
                                    for fj in fmts.values():
                                        if isinstance(fj, dict) and fj.get("status") == "hip_error":
                                            marker = True
        if isinstance(benches, dict):
            for bj in benches.values():
                if isinstance(bj, dict) and bj.get("status") == "hip_error":
                    marker = True
        if isinstance(reason, str) and ("hip" in reason.lower() or "device error" in reason.lower()):
            marker = True
        if not marker:
            fail("hip_error receipt has no HIP error marker")
    return errs, summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--evidence-dir", default=None)
    ap.add_argument("--exit-code", type=int, default=None)
    ap.add_argument("--expect-status", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    path = Path(args.receipt)
    if not path.is_file():
        print(f"RECEIPT SCHEMA CHECK FAIL (missing receipt {path})")
        return 1
    try:
        text = path.read_text()
        receipt = loads_strict(text)
    except (StrictJSONError, json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"RECEIPT SCHEMA CHECK FAIL (invalid strict JSON: {e})")
        return 1
    errs, summary = validate(receipt, evidence_dir=args.evidence_dir,
                             exit_code=args.exit_code, expect_status=args.expect_status)
    if args.json:
        print(json.dumps({"ok": not errs, "status": summary.get("status"),
                          "errors": errs}, indent=2))
    elif errs:
        print(f"RECEIPT SCHEMA CHECK FAIL ({len(errs)} errors; status={summary.get('status')})")
        for e in errs[:60]:
            print("  -", e)
        if len(errs) > 60:
            print(f"  ... and {len(errs) - 60} more")
    else:
        print(f"RECEIPT SCHEMA CHECK PASS (status={summary.get('status')}, "
              f"geometry={summary.get('geometry')}, M={summary.get('m_values')})")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
