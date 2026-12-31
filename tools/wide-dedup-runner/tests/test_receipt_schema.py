#!/usr/bin/env python3
"""Negative-control and acceptance tests for HALO-46 tools.

The measured_success fixture below is a synthetic, self-consistent test fixture
built purely in Python to exercise the validator's accept/reject logic. It is
NOT silicon evidence and is never written to any qualification log or mirror.
"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import check_receipt_schema as chk  # noqa: E402

GEOM_NAME = "g-small"
GEOM = dict(chk.GEOMETRIES[GEOM_NAME])
GEOM["name"] = GEOM_NAME
ROUNDS = 12
WARMUP = 5
RESAMPLES = 100
BASE_SEED = chk.BASE_SEED
M_VALUES = chk.REQUIRED_M
FMT_RAW = chk.FORMATS[0]
FMT_U2 = chk.FORMATS[1]


def hx(s):
    return hashlib.sha256(s.encode()).hexdigest()


def stats_json(values, seed):
    st = chk.compute_stats(values, seed, RESAMPLES)
    return {"n": st["n"], "median": st["median"], "min": st["min"], "max": st["max"],
            "mean": st["mean"], "stdev": st["stdev"], "mad": st["mad"],
            "ci95": [st["ci95_lo"], st["ci95_hi"]]}


def make_counts(m, routing):
    e = GEOM["experts"]
    total = 6 * m
    counts = [0] * e
    if routing == "uniform":
        base, rem = divmod(total, e)
        for i in range(e):
            counts[i] = base + (1 if i < rem else 0)
    else:
        counts[0] = total - (e - 1)
        for i in range(1, e):
            counts[i] = 1
    return counts


def schedule_json(m, routing):
    counts = make_counts(m, routing)
    nsl = [(c + 63) // 64 for c in counts]
    slabs = []
    for c in counts:
        if c == 0:
            continue
        slabs.extend([64] * (c // 64))
        if c % 64:
            slabs.append(c % 64)
    return {
        "status": "pass", "jobs_total": 6 * m, "expected_jobs_total": 6 * m,
        "slab_count": sum(nsl), "expected_slab_count": sum(nsl),
        "max_slab_count": max(slabs) if slabs else 0,
        "min_slab_count": min(slabs) if slabs else 0,
        "max_expert_slabs": max(nsl) if nsl else 0,
        "slab_count_le_438": 1 <= sum(nsl) <= 438,
        "order_matches": True, "counts_match": True, "jobs_cover": True,
        "jobs_ascending": True, "slabs_cover": True, "slabs_le_64": True,
        "no_dummy_rows": True, "live_rows": True, "error": "",
        "expert_counts": counts,
    }


def router_json(m, routing):
    ids_sha = hx(f"ids:{m}:{routing}")
    routes_sha = hx(f"routes:{m}:{routing}")
    return {
        "status": "pass", "m": m, "rows": m, "ids_match": True, "routes_match": True,
        "mismatch_total": 0, "ids_sha256": ids_sha, "routes_sha256": routes_sha,
        "host_ids_sha256": ids_sha, "host_routes_sha256": routes_sha,
        "csr": {"status": "pass", "counts_match": True, "offsets_match": True,
                "job_sets_match": True, "jobs_order_matches": True, "mismatch_total": 0,
                "device_jobs_sha256": hx(f"jobs:{m}:{routing}"),
                "host_jobs_sha256": hx(f"jobs:{m}:{routing}")},
        "router_run": {"status": "ok", "api_status": 0, "hip_error": 0, "device_error": 0,
                       "error": ""},
        "csr_run": {"status": "ok", "api_status": 0, "hip_error": 0, "device_error": 0,
                    "error": ""},
        "first_mismatch": None,
    }


def grouped_boundary_json(m, routing, fmt, outs):
    gsha = hx(f"grouped:{m}:{routing}:{fmt}")
    mm = 17 + m
    rows = min(m, 5)
    return {
        "ran": True, "m": m, "status": "diverged",
        "wide_path_used": "wide", "grouped_path_used": "grouped",
        "wide_avoids_grouped": True, "is_parity_failure": False,
        "grouped_vs_m1_mismatch_total": mm, "grouped_vs_wide_mismatch_total": mm,
        "rows_differing": rows,
        "grouped_output_sha256": gsha,
        "m1_output_sha256": outs["m1_sha256"],
        "wide_output_sha256": outs["wide_sha256"],
        "first_diff": {"row": 0, "col": 1, "grouped_hex": "0x40000000",
                       "m1_hex": "0x3f800000", "wide_hex": "0x3f800000",
                       "xor": "0x7f800000"},
    }


def make_format(m, routing, fmt):
    k, hb, kb = GEOM["k"], chk.hblocks(GEOM), chk.kblocks(GEOM)
    input_sha = hx(f"input:{m}")
    out = hx(f"out:{m}:{routing}:{fmt}")
    ok_run = {"status": "ok", "api_status": 0, "hip_error": 0, "device_error": 0, "error": ""}
    if m == 1:
        m1 = dict(ok_run, calls=1)
        ded = dict(ok_run, calls=1)
        return {
            "format": fmt, "status": "pass", "input_sha256": input_sha,
            "m1_reference": m1, "dedup_reference": ded,
            "m1_reference_vs_dedup": {
                "status": "pass", "output_mismatch_total": 0, "output_elements": k,
                "mid_mismatch_total": 0, "mid_bytes": 7 * hb * 68,
                "input_mismatch_total": 0, "input_bytes": kb * 68,
                "partial_compose_mismatch_total": 0, "partial_elements": 7 * k,
                "first_mismatch": None,
            },
            "outputs": {"m1_sha256": out, "dedup_sha256": out},
        }
    wide = dict(ok_run)
    m1 = dict(ok_run, calls=m)
    ded = dict(ok_run, calls=(m + 63) // 64)
    outs = {
        "wide_sha256": out, "m1_sha256": out, "dedup_sha256": out,
        "wide_mid_sha256": hx(f"mid:{m}:{routing}:{fmt}"),
        "wide_input_sha256": hx(f"winp:{m}:{routing}:{fmt}"),
        "wide_partial_sha256": hx(f"wpart:{m}:{routing}:{fmt}"),
    }
    fe = {
        "format": fmt, "status": "pass", "scratch_bytes": chk.wide_scratch_formula(m, GEOM),
        "input_sha256": input_sha, "schedule": schedule_json(m, routing),
        "wide": wide, "m1_reference": m1, "dedup_reference": ded,
        "wide_vs_m1": {
            "status": "pass", "output_mismatch_total": 0, "output_elements": m * k,
            "rows_checked": m, "mid_mismatch_total": 0, "mid_bytes": 7 * m * hb * 68,
            "input_mismatch_total": 0, "input_bytes": m * kb * 68,
            "partial_mismatch_total": 0, "partial_elements": 7 * m * k,
            "partial_compose_mismatch_total": 0, "first_mismatch": None,
        },
        "dedup_vs_m1": {
            "status": "pass", "output_mismatch_total": 0, "mid_mismatch_total": 0,
            "input_mismatch_total": 0, "partial_compose_mismatch_total": 0,
            "first_mismatch": None,
        },
        "wide_vs_dedup": {
            "status": "pass", "output_mismatch_total": 0, "mid_mismatch_total": 0,
            "input_mismatch_total": 0, "partial_mismatch_total": 0,
            "first_mismatch": None,
        },
        "u2_differs_from_raw": True if fmt == FMT_U2 else None,
        "outputs": outs,
    }
    if m >= 65:
        fe["grouped_boundary"] = grouped_boundary_json(m, routing, fmt, outs)
    return fe


def build_fixture(evidence_dir):
    geom = GEOM
    ev = Path(evidence_dir)
    ev.mkdir(parents=True, exist_ok=True)
    verification = {
        "scratch_contract": {
            "status": "pass",
            "checks": [{"name": n, "passed": True, "detail": "ok"}
                       for n in chk.REQUIRED_SCRATCH_CHECKS],
            "g_real_exact": {"m2": 209168, "m64": 6036176, "m65": 6130160, "m576": 54155984},
        },
        "rejections": {
            "status": "pass",
            "checks": [
                {"name": n, "passed": True,
                 "detail": ("status=HM_INVALID_ARGUMENT device_error=0" if n.startswith("launch_reject_")
                            else "device_error=1 schedule_count=0 jobs_total=0 y_untouched=true")}
                for n in chk.REQUIRED_REJECTION_NAMES
            ],
        },
    }
    for m in M_VALUES:
        routing = {}
        for rn in chk.ROUTINGS:
            fmts = {}
            for fn in chk.FORMATS:
                fmts[fn] = make_format(m, rn, fn)
            routing[rn] = {"router": router_json(m, rn), "formats": fmts}
        vm = {"m": m, "status": "pass", "routing": routing}
        if m == 1:
            vm["wide_rejects_m1"] = {
                "scratch_bytes": 0, "launch_status": "HM_INVALID_ARGUMENT",
                "launch_status_u2": "HM_INVALID_ARGUMENT", "device_error": 0, "passed": True,
            }
        verification[f"M_{m}"] = vm
    # Sidecars.
    for m in M_VALUES:
        side = {"schema": chk.SIDECAR_SCHEMA, "m": m, "geometry": GEOM_NAME, "routing": {}}
        vm = verification[f"M_{m}"]
        for rn in chk.ROUTINGS:
            side["routing"][rn] = {}
            for fn in chk.FORMATS:
                fe = vm["routing"][rn]["formats"][fn]
                one = {"outputs": copy.deepcopy(fe["outputs"])}
                if "grouped_boundary" in fe:
                    one["grouped_boundary"] = copy.deepcopy(fe["grouped_boundary"])
                side["routing"][rn][fn] = one
        text = json.dumps(side, indent=2) + "\n"
        p = ev / f"M_{m}.json"
        p.write_text(text)
        esc = {"file": f"M_{m}.json", "bytes": len(text.encode()),
               "sha256": hashlib.sha256(text.encode()).hexdigest()}
        for rn in chk.ROUTINGS:
            for fn in chk.FORMATS:
                vm["routing"][rn]["formats"][fn]["evidence_sidecar"] = dict(esc)
    witness = copy.deepcopy(verification["M_65"]["routing"]["hot"]["formats"][FMT_RAW]["grouped_boundary"])
    witness.update({"present": True, "geometry": GEOM_NAME, "routing": "hot",
                    "format": FMT_RAW, "divergence_observed": True,
                    "wide_vs_m1_mismatch_total": 0, "is_parity_failure": False})
    # Benchmarks.
    benchmarks = {}
    for m in M_VALUES:
        paths = chk.expected_paths(m)
        canon = chk.canonical_schedule(ROUNDS, len(paths))
        samples = {p: [] for p in paths}
        vals = {p: {"kernel_ms": [], "wall_ms": []} for p in paths}
        for r in range(ROUNDS):
            for pos, idx in enumerate(canon[r]):
                p = paths[idx]
                pi = ["wide", "m1_serial", "grouped"].index(p)
                base = 0.05 * (pi + 1) * (1.0 + m / 128.0)
                kval = base * (1.0 + 0.02 * (((r * 13 + pi * 7) % 11) - 5) / 5.0)
                wval = kval * 1.25 + 0.003
                samples[p].append({"round": r, "position": pos, "kernel_ms": kval,
                                   "wall_ms": wval, "ok": True, "error": ""})
                vals[p]["kernel_ms"].append(kval)
                vals[p]["wall_ms"].append(wval)
        stats = {}
        bw = {}
        if m >= 2:
            ec = verification[f"M_{m}"]["routing"]["uniform"]["formats"][FMT_RAW]["schedule"]["expert_counts"]
        else:
            ec = [0] * GEOM["experts"]
        for p in paths:
            pi = ["wide", "m1_serial", "grouped"].index(p)
            stats[p] = {
                "kernel_ms": stats_json(vals[p]["kernel_ms"], BASE_SEED ^ (m << 8) ^ pi),
                "wall_ms": stats_json(vals[p]["wall_ms"], BASE_SEED ^ (m << 8) ^ pi ^ 0x55),
            }
            exp = chk.bandwidth_expected(GEOM, m, p, ec, u2=False)
            med = stats[p]["kernel_ms"]["median"]
            mn = stats[p]["kernel_ms"]["min"]
            mx = stats[p]["kernel_ms"]["max"]
            bw[p] = {
                "weights_bytes": exp["weights_bytes"], "x_bytes": exp["x_bytes"],
                "y_bytes": exp["y_bytes"], "total_bytes": exp["total_bytes"],
                "median_gbps": chk.gbps_from_bytes(exp["total_bytes"], med),
                "min_gbps": chk.gbps_from_bytes(exp["total_bytes"], mn),
                "max_gbps": chk.gbps_from_bytes(exp["total_bytes"], mx),
            }
        ratios = {}
        blocks = []
        if m >= 2:
            blocks.append(("wide_vs_m1_serial", "wide", "m1_serial", "m1"))
        if m >= 65:
            blocks.append(("wide_vs_grouped", "wide", "grouped", "grouped"))
            blocks.append(("grouped_vs_m1_serial", "grouped", "m1_serial", "m1"))
        for bname, an, bn, bs in blocks:
            rb = {}
            for metric in ("kernel_ms", "wall_ms"):
                av = vals[an][metric]
                bv = vals[bn][metric]
                ab = [x / y for x, y in zip(av, bv)]
                ba = [y / x for x, y in zip(av, bv)]
                sa = chk.compute_stats(av, BASE_SEED ^ 0x11, RESAMPLES)
                sb = chk.compute_stats(bv, BASE_SEED ^ 0x11, RESAMPLES)
                rb[metric] = {
                    f"paired_{an}_over_{bs}": stats_json(ab, BASE_SEED ^ 0x11),
                    f"paired_{bs}_over_{an}_speedup": stats_json(ba, BASE_SEED ^ 0x22),
                    f"ratio_of_medians_{an}_over_{bs}": sa["median"] / sb["median"],
                    f"speedup_of_medians_{bs}_over_{an}": sb["median"] / sa["median"],
                }
            ratios[bname] = rb
        vmj = verification[f"M_{m}"]["routing"]["uniform"]["formats"][FMT_RAW]
        psha = {}
        if m == 1:
            psha["m1_serial"] = vmj["outputs"]["m1_sha256"]
        else:
            psha["wide"] = vmj["outputs"]["wide_sha256"]
            psha["m1_serial"] = vmj["outputs"]["m1_sha256"]
            if m >= 65:
                psha["grouped"] = vmj["grouped_boundary"]["grouped_output_sha256"]
        first = sorted(paths)[0]
        pos_counts = {p: [0] * len(paths) for p in paths}
        pair_counts = {a: {b: 0 for b in paths if b != a} for a in paths}
        for ent in canon:
            for i, a in enumerate(ent):
                pos_counts[paths[a]][i] += 1
                for b in ent[i + 1:]:
                    pair_counts[paths[a]][paths[b]] += 1
        bal = {"samples_per_path": ROUNDS, "path_count": len(paths),
               "position_counts": pos_counts, "pair_order_counts": pair_counts,
               "max_position_imbalance": 0, "max_pair_imbalance": 0}
        benchmarks[f"M_{m}"] = {
            "m": m, "warmup": WARMUP, "rounds": ROUNDS, "paths": paths,
            "schedule": [{"round": r, "order": [paths[i] for i in canon[r]]} for r in range(ROUNDS)],
            "schedule_balance": bal, "samples": samples, "stats": stats, "bandwidth": bw,
            "ratios": ratios,
            "output_check": {"expected_sha256": psha[first], "actual_sha256": psha[first],
                             "match": True, "path_sha256": dict(psha),
                             "expected_path_sha256": dict(psha)},
            "status": "measured_success", "error": "",
        }
    pins = []
    for path, sha in chk.PINS.items():
        pins.append({"path": path, "base_dir": "pinned", "expected_sha256": sha,
                     "actual_sha256": sha, "present": True, "match": True})
    receipt = {
        "schema": chk.SCHEMA,
        "runner": {
            "name": chk.RUNNER_NAME, "version": chk.RUNNER_VERSION,
            "target_arch": chk.TARGET_ARCH, "schema": chk.SCHEMA,
            "checker_version": chk.CHECKER_VERSION,
            "geometry": {"name": GEOM_NAME, "k": GEOM["k"], "hidden": GEOM["hidden"],
                         "experts": GEOM["experts"], "topk": GEOM["topk"]},
            "m_values": list(M_VALUES), "routing_modes": list(chk.ROUTINGS),
            "formats": list(chk.FORMATS), "warmup": WARMUP, "rounds": ROUNDS,
            "bootstrap_resamples": RESAMPLES,
            "output_path": str(ev.parent / "fixture_receipt.json"),
            "evidence_dir": str(ev), "verify_only": False,
            "timing": {"method": "hip_events",
                       "interleaving": "counterbalanced_round_robin", "op_only": True,
                       "outside_timing": ["allocation", "fixture_upload", "output_poison",
                                          "device_error_reset", "event_sync",
                                          "device_error_readback", "output_hash_check",
                                          "json_emission"],
                       "poison_byte": "0xa5",
                       "bandwidth_model": "weights_touched_by_slabs_or_tiles_or_m1_rows + x_bytes + y_bytes"},
        },
        "provenance": {
            "pinned_sources": pins, "pinned_sources_status": "pass",
            "halo28_reference": {"libhalo28_wide_so_sha256": chk.HALO28_REF_SHA},
            "device": {"status": "ok", "gcn_arch": "gfx1151:sramecc+:xnack-",
                       "name": "AMD Radeon 8060S Graphics", "runtime_version": 70253211,
                       "driver_version": 70253211, "total_global_mem_bytes": 123 << 30,
                       "wgps": 40, "have_prop": True},
            "runner_exe_sha256": hx("exe"),
        },
        "memory_budget": chk.expected_memory_budget(GEOM, max(M_VALUES)),
        "verification": verification,
        "grouped_boundary_witness": witness,
        "benchmarks": benchmarks,
        "checks": {k: "pass" for k in chk.CHECK_KEYS},
        "overall_status": "measured_success",
        "overall_reason": "all parity/router/schedule/rejection/witness checks passed and timings measured",
    }
    return receipt


class FixtureBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="halo46_test_", dir=os.environ.get("TMPDIR")))
        cls.ev = cls.tmp / "evidence"
        cls.base = build_fixture(cls.ev)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def fresh(self):
        return copy.deepcopy(self.base)

    def assert_reject(self, receipt, needle=None, exit_code=0, evidence_dir=None, expect_status=None):
        errs, _ = chk.validate(receipt, evidence_dir=str(self.ev) if evidence_dir is None else evidence_dir,
                               exit_code=exit_code, expect_status=expect_status)
        self.assertTrue(errs, f"expected validation errors (needle={needle!r})")
        if needle:
            joined = "\n".join(errs)
            self.assertIn(needle, joined, f"expected {needle!r} in errors:\n{joined}")
        return errs


class TestMeasuredSuccess(FixtureBase):
    def test_valid_fixture_passes(self):
        errs, summary = chk.validate(self.fresh(), evidence_dir=str(self.ev), exit_code=0)
        self.assertEqual(errs, [])
        self.assertEqual(summary["status"], "measured_success")
        self.assertEqual(summary["m_values"], chk.REQUIRED_M)

    def test_requires_evidence_dir(self):
        errs, _ = chk.validate(self.fresh(), evidence_dir=None, exit_code=0)
        self.assertTrue(any("evidence-dir" in e for e in errs), errs)

    def test_exit_code_contract(self):
        self.assert_reject(self.fresh(), "exit code", exit_code=3)
        self.assert_reject(self.fresh(), "exit code", exit_code=4)
        errs, _ = chk.validate(self.fresh(), evidence_dir=str(self.ev), exit_code=0,
                               expect_status="measured_success")
        self.assertEqual(errs, [])

    def test_empty_tables(self):
        for key in ("verification", "benchmarks", "checks"):
            r = self.fresh()
            r[key] = {}
            self.assert_reject(r, needle=None)

    def test_missing_m(self):
        r = self.fresh()
        del r["verification"]["M_264"]
        self.assert_reject(r, "M_264")
        r2 = self.fresh()
        del r2["benchmarks"]["M_264"]
        self.assert_reject(r2, "M_264")

    def test_pin_tamper(self):
        r = self.fresh()
        r["provenance"]["pinned_sources"][0]["match"] = False
        self.assert_reject(r, "pinned_sources")
        r = self.fresh()
        r["provenance"]["pinned_sources"][0]["actual_sha256"] = "0" * 64
        self.assert_reject(r, "pinned_sources")
        r = self.fresh()
        r["provenance"]["pinned_sources_status"] = "skipped"
        self.assert_reject(r, "pinned_sources_status")
        r = self.fresh()
        r["provenance"]["pinned_sources"].pop()
        self.assert_reject(r, "pinned_sources")

    def test_device_not_gfx1151(self):
        r = self.fresh()
        r["provenance"]["device"]["gcn_arch"] = "gfx1201"
        self.assert_reject(r, "gcn_arch")
        r = self.fresh()
        r["provenance"]["device"]["status"] = "wrong_arch_or_rejected"
        self.assert_reject(r, "device.status")

    def test_wide_vs_m1_mismatch(self):
        r = self.fresh()
        r["verification"]["M_8"]["routing"]["uniform"]["formats"][FMT_RAW]["wide_vs_m1"]["output_mismatch_total"] = 1
        self.assert_reject(r, "output_mismatch_total")
        r = self.fresh()
        r["verification"]["M_8"]["routing"]["uniform"]["formats"][FMT_RAW]["wide_vs_m1"]["status"] = "fail"
        self.assert_reject(r, "wide_vs_m1.status")
        r = self.fresh()
        r["verification"]["M_8"]["routing"]["uniform"]["formats"][FMT_RAW]["outputs"]["wide_sha256"] = hx("bogus")
        self.assert_reject(r, "output hashes must be equal")

    def test_dedup_and_partial_mismatch(self):
        r = self.fresh()
        r["verification"]["M_16"]["routing"]["hot"]["formats"][FMT_U2]["dedup_vs_m1"]["mid_mismatch_total"] = 2
        self.assert_reject(r, "dedup_vs_m1.mid_mismatch_total")
        r = self.fresh()
        r["verification"]["M_16"]["routing"]["hot"]["formats"][FMT_U2]["wide_vs_m1"]["partial_mismatch_total"] = 1
        self.assert_reject(r, "partial_mismatch_total")
        r = self.fresh()
        r["verification"]["M_16"]["routing"]["hot"]["formats"][FMT_U2]["wide_vs_dedup"]["status"] = "fail"
        self.assert_reject(r, "wide_vs_dedup.status")

    def test_schedule_corruption(self):
        r = self.fresh()
        r["verification"]["M_64"]["routing"]["uniform"]["formats"][FMT_RAW]["schedule"]["jobs_total"] = 383
        self.assert_reject(r, "jobs_total")
        r = self.fresh()
        r["verification"]["M_64"]["routing"]["uniform"]["formats"][FMT_RAW]["schedule"]["slab_count"] += 1
        self.assert_reject(r, "slab_count")
        r = self.fresh()
        ec = r["verification"]["M_64"]["routing"]["uniform"]["formats"][FMT_RAW]["schedule"]["expert_counts"]
        ec[0] -= 1
        self.assert_reject(r, "expert_counts sum")
        r = self.fresh()
        r["verification"]["M_64"]["routing"]["uniform"]["formats"][FMT_RAW]["schedule"]["order_matches"] = False
        self.assert_reject(r, "order_matches")
        r = self.fresh()
        r["verification"]["M_64"]["routing"]["uniform"]["formats"][FMT_RAW]["schedule"]["slab_count_le_438"] = False
        self.assert_reject(r, "slab_count_le_438")
        r = self.fresh()
        r["verification"]["M_64"]["routing"]["uniform"]["formats"][FMT_RAW]["schedule"]["max_slab_count"] = 1
        self.assert_reject(r, "max_slab_count")
        r = self.fresh()
        r["verification"]["M_64"]["routing"]["uniform"]["formats"][FMT_U2]["schedule"]["expert_counts"][1] += 1
        self.assert_reject(r, None)

    def test_scratch_bytes(self):
        r = self.fresh()
        r["verification"]["M_8"]["routing"]["uniform"]["formats"][FMT_RAW]["scratch_bytes"] += 1
        self.assert_reject(r, "scratch_bytes")

    def test_router_mismatch(self):
        r = self.fresh()
        r["verification"]["M_40"]["routing"]["hot"]["router"]["ids_match"] = False
        self.assert_reject(r, "ids_match")
        r = self.fresh()
        r["verification"]["M_40"]["routing"]["hot"]["router"]["mismatch_total"] = 1
        self.assert_reject(r, "mismatch_total")
        r = self.fresh()
        r["verification"]["M_40"]["routing"]["hot"]["router"]["ids_sha256"] = hx("x")
        self.assert_reject(r, "ids sha")
        r = self.fresh()
        r["verification"]["M_40"]["routing"]["hot"]["router"]["csr"]["counts_match"] = False
        self.assert_reject(r, "CSR")
        r = self.fresh()
        r["verification"]["M_40"]["routing"]["hot"]["router"]["ids_sha256"] = \
            r["verification"]["M_40"]["routing"]["uniform"]["router"]["ids_sha256"]
        r["verification"]["M_40"]["routing"]["hot"]["router"]["host_ids_sha256"] = \
            r["verification"]["M_40"]["routing"]["uniform"]["router"]["host_ids_sha256"]
        self.assert_reject(r, "uniform and hot router ids_sha256 are identical")

    def test_routing_not_exercised(self):
        r = self.fresh()
        r["verification"]["M_8"]["routing"]["hot"]["router"] = copy.deepcopy(
            r["verification"]["M_8"]["routing"]["uniform"]["router"])
        self.assert_reject(r, "uniform and hot router ids_sha256 are identical")

    def test_timing_negative_controls(self):
        r = self.fresh()
        r["benchmarks"]["M_8"]["samples"]["wide"][3]["kernel_ms"] = 0.0
        self.assert_reject(r, "kernel_ms must be finite > 0")
        r = self.fresh()
        r["benchmarks"]["M_8"]["samples"]["wide"][3]["kernel_ms"] = float("nan")
        self.assert_reject(r, "kernel_ms must be finite > 0")
        r = self.fresh()
        r["benchmarks"]["M_8"]["samples"]["wide"].pop()
        self.assert_reject(r, "must have 12 samples")
        r = self.fresh()
        r["benchmarks"]["M_8"]["samples"]["wide"][0]["round"], r["benchmarks"]["M_8"]["samples"]["wide"][1]["round"] = \
            r["benchmarks"]["M_8"]["samples"]["wide"][1]["round"], r["benchmarks"]["M_8"]["samples"]["wide"][0]["round"]
        self.assert_reject(r, "sequence")
        r = self.fresh()
        r["benchmarks"]["M_8"]["samples"]["wide"][0]["ok"] = False
        self.assert_reject(r, "ok must be true")
        r = self.fresh()
        r["benchmarks"]["M_8"]["schedule"][0]["order"] = list(reversed(r["benchmarks"]["M_8"]["schedule"][0]["order"]))
        self.assert_reject(r, "canonical")

    def test_stats_tamper(self):
        r = self.fresh()
        r["benchmarks"]["M_16"]["stats"]["wide"]["kernel_ms"]["median"] *= 1.01
        self.assert_reject(r, "median")
        r = self.fresh()
        r["benchmarks"]["M_16"]["stats"]["wide"]["kernel_ms"]["ci95"][0] -= 0.01
        self.assert_reject(r, "ci95[0]")
        r = self.fresh()
        r["benchmarks"]["M_16"]["stats"]["wide"]["wall_ms"]["n"] = 11
        self.assert_reject(r, "n 11")
        r = self.fresh()
        r["benchmarks"]["M_16"]["stats"]["wide"]["kernel_ms"]["stdev"] += 0.001
        self.assert_reject(r, "stdev")

    def test_balance_tamper(self):
        r = self.fresh()
        r["benchmarks"]["M_16"]["schedule_balance"]["max_position_imbalance"] = 1
        self.assert_reject(r, "max_position_imbalance")
        r = self.fresh()
        r["benchmarks"]["M_16"]["schedule_balance"]["position_counts"]["wide"][0] += 1
        self.assert_reject(r, "position_counts")
        r = self.fresh()
        r["benchmarks"]["M_65"]["schedule_balance"]["pair_order_counts"]["wide"]["grouped"] += 1
        self.assert_reject(r, "pair_order_counts")

    def test_ratios_tamper(self):
        r = self.fresh()
        r["benchmarks"]["M_16"]["ratios"]["wide_vs_m1_serial"]["kernel_ms"]["ratio_of_medians_wide_over_m1"] *= 2
        self.assert_reject(r, "ratio_of_medians")
        r = self.fresh()
        r["benchmarks"]["M_65"]["ratios"]["wide_vs_grouped"]["wall_ms"]["paired_wide_over_grouped"]["median"] *= 1.5
        self.assert_reject(r, "paired_wide_over_grouped")
        r = self.fresh()
        r["benchmarks"]["M_8"]["ratios"]["wide_vs_grouped"] = {}
        self.assert_reject(r, "ratios: keys")

    def test_bandwidth_tamper(self):
        r = self.fresh()
        r["benchmarks"]["M_16"]["bandwidth"]["wide"]["weights_bytes"] += 1
        self.assert_reject(r, "weights_bytes")
        r = self.fresh()
        r["benchmarks"]["M_16"]["bandwidth"]["wide"]["median_gbps"] *= 2
        self.assert_reject(r, "median_gbps")
        r = self.fresh()
        r["benchmarks"]["M_65"]["bandwidth"]["grouped"]["x_bytes"] += 4
        self.assert_reject(r, "x_bytes")

    def test_u2_differs_from_raw(self):
        r = self.fresh()
        for m in M_VALUES:
            vm = r["verification"][f"M_{m}"]
            for rn in chk.ROUTINGS:
                raw = vm["routing"][rn]["formats"][FMT_RAW]["outputs"]
                u2 = vm["routing"][rn]["formats"][FMT_U2]
                if m >= 2:
                    u2["outputs"]["wide_sha256"] = raw["wide_sha256"]
                    u2["outputs"]["m1_sha256"] = raw["m1_sha256"]
                    u2["outputs"]["dedup_sha256"] = raw["dedup_sha256"]
                    u2["u2_differs_from_raw"] = False
                else:
                    u2["outputs"]["m1_sha256"] = raw["m1_sha256"]
                    u2["outputs"]["dedup_sha256"] = raw["dedup_sha256"]
        self.assert_reject(r, "U2 never differs from raw")
        r = self.fresh()
        u2 = r["verification"]["M_8"]["routing"]["uniform"]["formats"][FMT_U2]
        u2["u2_differs_from_raw"] = False
        self.assert_reject(r, "u2_differs_from_raw false")

    def test_witness(self):
        r = self.fresh()
        del r["grouped_boundary_witness"]
        self.assert_reject(r, "grouped_boundary_witness")
        r = self.fresh()
        r["grouped_boundary_witness"]["status"] = "identical"
        r["grouped_boundary_witness"]["grouped_vs_m1_mismatch_total"] = 0
        r["grouped_boundary_witness"]["grouped_vs_wide_mismatch_total"] = 0
        r["grouped_boundary_witness"]["rows_differing"] = 0
        r["grouped_boundary_witness"]["first_diff"] = None
        self.assert_reject(r, "grouped_boundary_witness")
        r = self.fresh()
        r["grouped_boundary_witness"]["divergence_observed"] = False
        self.assert_reject(r, "divergence_observed")
        r = self.fresh()
        r["grouped_boundary_witness"]["wide_avoids_grouped"] = False
        self.assert_reject(r, "wide_avoids_grouped")
        r = self.fresh()
        r["grouped_boundary_witness"]["grouped_vs_m1_mismatch_total"] = 0
        self.assert_reject(r, "grouped_vs_m1_mismatch_total")
        r = self.fresh()
        r["grouped_boundary_witness"]["first_diff"]["grouped_hex"] = "0x3f800000"
        self.assert_reject(r, "grouped_hex equals m1_hex")
        r = self.fresh()
        r["grouped_boundary_witness"]["first_diff"]["xor"] = "0x00000000"
        self.assert_reject(r, "xor")
        r = self.fresh()
        r["grouped_boundary_witness"]["grouped_output_sha256"] = \
            r["grouped_boundary_witness"]["m1_output_sha256"]
        self.assert_reject(r, "grouped_output_sha256 == m1_output_sha256")

    def test_grouped_boundary_not_parity_failure(self):
        r = self.fresh()
        gb = r["verification"]["M_72"]["routing"]["uniform"]["formats"][FMT_RAW]["grouped_boundary"]
        gb["is_parity_failure"] = True
        self.assert_reject(r, "is_parity_failure")
        r = self.fresh()
        gb = r["verification"]["M_72"]["routing"]["uniform"]["formats"][FMT_RAW]["grouped_boundary"]
        gb["grouped_vs_wide_mismatch_total"] += 1
        self.assert_reject(r, "grouped_vs_wide")

    def test_checks_and_rejections(self):
        r = self.fresh()
        r["checks"]["all"] = "fail"
        self.assert_reject(r, "checks.all")
        r = self.fresh()
        del r["checks"]["timings_complete_all"]
        self.assert_reject(r, "timings_complete_all")
        r = self.fresh()
        r["verification"]["rejections"]["checks"][0]["passed"] = False
        self.assert_reject(r, "rejections")
        r = self.fresh()
        r["verification"]["rejections"]["checks"].pop()
        self.assert_reject(r, "rejections")
        r = self.fresh()
        r["verification"]["rejections"]["checks"][8]["detail"] = "device_error=1 schedule_count=0 jobs_total=0 y_untouched=false"
        self.assert_reject(r, "y_untouched")
        r = self.fresh()
        r["verification"]["scratch_contract"]["checks"][0]["passed"] = False
        self.assert_reject(r, "scratch")
        r = self.fresh()
        r["verification"]["scratch_contract"]["g_real_exact"]["m65"] = 6130159
        self.assert_reject(r, "g_real_exact")

    def test_m1_rejects(self):
        r = self.fresh()
        r["verification"]["M_1"]["wide_rejects_m1"]["scratch_bytes"] = 21200
        self.assert_reject(r, "wide_rejects_m1")
        r = self.fresh()
        r["verification"]["M_1"]["wide_rejects_m1"]["launch_status"] = "HM_OK"
        self.assert_reject(r, "wide_rejects_m1")

    def test_memory_budget_tamper(self):
        r = self.fresh()
        r["memory_budget"]["host_weights_bytes"] += 1
        self.assert_reject(r, "host_weights_bytes")
        r = self.fresh()
        r["memory_budget"]["admission_required_available_bytes"] -= 1
        self.assert_reject(r, "admission_required_available_bytes")
        r = self.fresh()
        r["memory_budget"]["admission_floor_bytes"] = (3 << 30)
        self.assert_reject(r, "admission_floor_bytes")

    def test_output_check_tamper(self):
        r = self.fresh()
        r["benchmarks"]["M_8"]["output_check"]["path_sha256"]["wide"] = hx("noop")
        self.assert_reject(r, "output_check")
        r = self.fresh()
        r["benchmarks"]["M_8"]["output_check"]["match"] = False
        self.assert_reject(r, "output_check.match")
        r = self.fresh()
        r["benchmarks"]["M_65"]["output_check"]["expected_path_sha256"]["grouped"] = hx("x")
        self.assert_reject(r, "output_check")

    def test_sidecar_negative_controls(self):
        # Missing file.
        r = self.fresh()
        ev = self.tmp / "ev_missing"
        shutil.copytree(self.ev, ev)
        (ev / "M_8.json").unlink()
        self.assert_reject(r, "missing file", evidence_dir=str(ev))
        # Truncated / wrong bytes.
        r = self.fresh()
        ev = self.tmp / "ev_trunc"
        shutil.copytree(self.ev, ev)
        data = (ev / "M_16.json").read_bytes()
        (ev / "M_16.json").write_bytes(data[:-1])
        self.assert_reject(r, "size", evidence_dir=str(ev))
        # Wrong sha (bytes match reported but sha tampered).
        r = self.fresh()
        r["verification"]["M_40"]["routing"]["uniform"]["formats"][FMT_RAW]["evidence_sidecar"]["sha256"] = "0" * 64
        self.assert_reject(r, "sha256 mismatch")
        # Content tamper with recomputed size/sha: outputs mismatch receipt.
        r = self.fresh()
        ev = self.tmp / "ev_tamper"
        shutil.copytree(self.ev, ev)
        side = json.loads((ev / "M_72.json").read_text())
        side["routing"]["uniform"][FMT_RAW]["outputs"]["wide_sha256"] = hx("tampered")
        text = json.dumps(side, indent=2) + "\n"
        (ev / "M_72.json").write_text(text)
        esc = {"file": "M_72.json", "bytes": len(text.encode()),
               "sha256": hashlib.sha256(text.encode()).hexdigest()}
        for rn in chk.ROUTINGS:
            for fn in chk.FORMATS:
                r["verification"]["M_72"]["routing"][rn]["formats"][fn]["evidence_sidecar"] = dict(esc)
        self.assert_reject(r, "outputs do not match receipt", evidence_dir=str(ev))
        # Wrong m inside sidecar.
        r = self.fresh()
        ev = self.tmp / "ev_m"
        shutil.copytree(self.ev, ev)
        side = json.loads((ev / "M_136.json").read_text())
        side["m"] = 137
        text = json.dumps(side, indent=2) + "\n"
        (ev / "M_136.json").write_text(text)
        esc = {"file": "M_136.json", "bytes": len(text.encode()),
               "sha256": hashlib.sha256(text.encode()).hexdigest()}
        for rn in chk.ROUTINGS:
            for fn in chk.FORMATS:
                r["verification"]["M_136"]["routing"][rn]["formats"][fn]["evidence_sidecar"] = dict(esc)
        self.assert_reject(r, "schema/m/geometry mismatch", evidence_dir=str(ev))
        # Missing evidence_sidecar reference.
        r = self.fresh()
        del r["verification"]["M_8"]["routing"]["hot"]["formats"][FMT_U2]["evidence_sidecar"]
        self.assert_reject(r, "evidence_sidecar")


class TestStatusContracts(FixtureBase):
    def make_parity_fail(self):
        r = self.fresh()
        r["overall_status"] = "parity_fail"
        r["overall_reason"] = "bitwise parity mismatch at M=8 uniform raw_fp8_shared"
        r["checks"]["all"] = "fail"
        r["checks"]["wide_vs_m1_parity_all"] = "fail"
        vm = r["verification"]["M_8"]
        vm["status"] = "parity_fail"
        fe = vm["routing"]["uniform"]["formats"][FMT_RAW]
        fe["status"] = "parity_fail"
        fe["wide_vs_m1"]["status"] = "fail"
        fe["wide_vs_m1"]["output_mismatch_total"] = 1
        fe["wide_vs_m1"]["first_mismatch"] = {"buffer": "output", "index": 3, "row": 0, "col": 3,
                                              "xor": "0x00000001", "bit": 0, "detail": "x"}
        r["first_mismatch"] = {"m": 8, "routing": "uniform", "format": FMT_RAW,
                               "buffer": "output", "row": 0, "col": 3, "index": 3,
                               "xor": "0x00000001", "bit": 0, "detail": "x"}
        return r

    def test_parity_fail_accepts_exit_4(self):
        r = self.make_parity_fail()
        errs, _ = chk.validate(r, evidence_dir=None, exit_code=4)
        self.assertEqual(errs, [])

    def test_parity_fail_contract(self):
        r = self.make_parity_fail()
        self.assert_reject(r, "exit code", exit_code=3)
        r2 = self.make_parity_fail()
        r2["checks"]["all"] = "pass"
        self.assert_reject(r2, "checks.all")
        r3 = self.fresh()
        r3["overall_status"] = "parity_fail"
        r3["checks"]["all"] = "fail"
        self.assert_reject(r3, "no concrete failing evidence", exit_code=4)
        # parity_fail (4) beats incomplete (3): status stays parity_fail with exit 4.
        r4 = self.make_parity_fail()
        r4["benchmarks"] = {}
        errs, _ = chk.validate(r4, evidence_dir=None, exit_code=4)
        self.assertEqual(errs, [])

    def test_incomplete_accepts_exit_3(self):
        r = self.fresh()
        r["overall_status"] = "incomplete"
        r["overall_reason"] = "verify_only: benchmark timings not run"
        r["runner"]["verify_only"] = True
        r["checks"]["timings_complete_all"] = "not_run"
        r["checks"]["all"] = "incomplete"
        r["benchmarks"] = {}
        errs, _ = chk.validate(r, evidence_dir=None, exit_code=3)
        self.assertEqual(errs, [])
        self.assert_reject(r, "exit code", exit_code=0)
        r2 = copy.deepcopy(r)
        r2["checks"]["all"] = "fail"
        self.assert_reject(r2, "parity_fail would take precedence")

    def test_hip_error_accepts_exit_5(self):
        r = self.fresh()
        r["overall_status"] = "hip_error"
        r["overall_reason"] = "HIP/device error during verification or timing"
        r["checks"]["all"] = "incomplete"
        r["verification"]["M_8"]["status"] = "hip_error"
        r["benchmarks"] = {}
        errs, _ = chk.validate(r, evidence_dir=None, exit_code=5)
        self.assertEqual(errs, [])
        self.assert_reject(r, "exit code", exit_code=3)
        r2 = copy.deepcopy(r)
        r2["overall_reason"] = "something else"
        r2["verification"]["M_8"]["status"] = "pass"
        self.assert_reject(r2, "no HIP error marker")

    def test_not_run_dry_run_accepts_exit_2(self):
        r = self.fresh()
        r["overall_status"] = "not_run"
        r["overall_reason"] = "dry_run"
        r["provenance"]["device"] = {"status": "not_run", "gcn_arch": "", "name": "",
                                     "runtime_version": 0, "driver_version": 0,
                                     "total_global_mem_bytes": 0, "wgps": 0, "have_prop": False}
        r["grouped_boundary_witness"] = {"present": False, "m": 65, "status": "not_run", "ran": False}
        r["checks"] = {k: "not_run" for k in chk.CHECK_KEYS}
        for m in M_VALUES:
            vm = r["verification"][f"M_{m}"]
            vm["status"] = "not_run"
            if m == 1:
                vm["wide_rejects_m1"] = {"scratch_bytes": 0, "launch_status": "not_run",
                                         "launch_status_u2": "not_run", "device_error": 0,
                                         "passed": False}
            for rn in chk.ROUTINGS:
                vm["routing"][rn]["router"] = {"status": "not_run", "m": m, "rows": m,
                                               "ids_match": False, "routes_match": False,
                                               "mismatch_total": 0, "first_mismatch": None}
                for fn in chk.FORMATS:
                    vm["routing"][rn]["formats"][fn] = {"format": fn, "status": "not_run"}
            bj = r["benchmarks"][f"M_{m}"]
            r["benchmarks"][f"M_{m}"] = {"m": m, "status": "not_run", "warmup": WARMUP,
                                         "rounds": ROUNDS, "paths": chk.expected_paths(m),
                                         "schedule": bj["schedule"],
                                         "schedule_balance": bj["schedule_balance"],
                                         "samples": {}, "stats": {}, "bandwidth": {},
                                         "ratios": {}, "output_check": {"expected_sha256": "",
                                                                        "actual_sha256": "",
                                                                        "match": False},
                                         "error": "dry_run"}
        errs, _ = chk.validate(r, evidence_dir=None, exit_code=2)
        self.assertEqual(errs, [])
        self.assert_reject(r, "exit code", exit_code=0)
        r2 = copy.deepcopy(r)
        r2["overall_reason"] = "not_dry"
        self.assert_reject(r2, "dry_run")

    def test_not_run_wrong_arch_accepts_exit_2(self):
        r = self.fresh()
        r["overall_status"] = "not_run"
        r["overall_reason"] = "wrong_arch:gfx1201 (runner requires gfx1151)"
        r["provenance"]["device"].update({"status": "wrong_arch_or_rejected", "gcn_arch": "gfx1201"})
        r["verification"] = {}
        r["benchmarks"] = {}
        r["checks"] = {}
        r["grouped_boundary_witness"] = {}
        errs, _ = chk.validate(r, evidence_dir=None, exit_code=2)
        self.assertEqual(errs, [])
        r2 = copy.deepcopy(r)
        r2["provenance"]["device"]["gcn_arch"] = "gfx1151"
        self.assert_reject(r2, "non-gfx1151")

    def test_strict_json(self):
        with self.assertRaises(chk.StrictJSONError):
            chk.loads_strict('{"a": 1, "a": 2}')
        with self.assertRaises(chk.StrictJSONError):
            chk.loads_strict('{"a": NaN}')
        with self.assertRaises(chk.StrictJSONError):
            chk.loads_strict('{"a": Infinity}')


class TestRunnerIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="halo46_int_", dir=os.environ.get("TMPDIR")))
        cls.runner = ROOT / "build" / "halo_wide_dedup_runner"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_runner(self, *args):
        env = dict(os.environ)
        env["TMPDIR"] = str(self.tmp)
        return subprocess.run([str(self.runner), *args], capture_output=True, text=True,
                              cwd=str(ROOT), env=env)

    def test_dry_run_and_wrong_arch(self):
        if not self.runner.is_file():
            self.fail("runner binary not built; run build.sh first")
        out = self.tmp / "dry.json"
        r = self.run_runner("--dry-run", "--output", str(out))
        self.assertEqual(r.returncode, 2, r.stderr)
        v = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "check_receipt_schema.py"),
                            "--receipt", str(out), "--exit-code", "2",
                            "--expect-status", "not_run"], capture_output=True, text=True)
        self.assertEqual(v.returncode, 0, v.stdout + v.stderr)
        out2 = self.tmp / "wrong.json"
        r2 = self.run_runner("--output", str(out2))
        if r2.returncode == 2 and "wrong_arch" in r2.stderr:
            v2 = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "check_receipt_schema.py"),
                                 "--receipt", str(out2), "--exit-code", "2",
                                 "--expect-status", "not_run"], capture_output=True, text=True)
            self.assertEqual(v2.returncode, 0, v2.stdout + v2.stderr)
        else:
            self.assertNotEqual(r2.returncode, 0, "unexpected runner success on dev host")

    def test_tampered_pin_fail_closed(self):
        if not self.runner.is_file():
            self.fail("runner binary not built; run build.sh first")
        pins = self.tmp / "pinned"
        shutil.copytree(ROOT / "pinned", pins)
        with open(pins / "halo28" / "dedup_wide.hip", "ab") as f:
            f.write(b"\n// tampered\n")
        out = self.tmp / "tampered.json"
        r = self.run_runner("--pinned-dir", str(pins), "--output", str(out))
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("SHA-256 mismatch", r.stderr)
        self.assertFalse(out.exists(), "runner must not write a receipt when pins mismatch")
        vp = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "verify_pinned.py"),
                             "--pinned-dir", str(pins)], capture_output=True, text=True)
        self.assertEqual(vp.returncode, 1, vp.stdout)
        self.assertIn("PINNED CHECK FAIL", vp.stdout)
        vp_ok = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "verify_pinned.py"),
                                "--pinned-dir", str(ROOT / "pinned")], capture_output=True, text=True)
        self.assertEqual(vp_ok.returncode, 0, vp_ok.stdout + vp_ok.stderr)

    def test_verify_device_code_negative(self):
        tool = ROOT / "tools" / "verify_device_code.py"
        obj = ROOT / "build" / "dedup_wide.o"
        if not obj.is_file():
            self.fail("dedup_wide.o not built; run build.sh first")
        a = self.tmp / "a.o"
        b = self.tmp / "b.o"
        shutil.copyfile(obj, a)
        shutil.copyfile(obj, b)
        sha = chk.sha256_file(a)
        env = dict(os.environ)
        env["TMPDIR"] = str(self.tmp)
        # positive: distinct copies with pinned shas
        r = subprocess.run([sys.executable, "-I", str(tool), "--ours", str(a), "--ours-sha256", sha,
                            "--ref", str(b), "--ref-sha256", sha], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("RESULT: PASS", r.stdout)
        # same file for ours and ref -> fail
        r = subprocess.run([sys.executable, "-I", str(tool), "--ours", str(a), "--ours-sha256", sha,
                            "--ref", str(a), "--ref-sha256", sha], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 1)
        self.assertIn("same file", r.stdout + r.stderr)
        # wrong ref sha -> fail before disassembly
        r = subprocess.run([sys.executable, "-I", str(tool), "--ours", str(a), "--ours-sha256", sha,
                            "--ref", str(b), "--ref-sha256", "0" * 64], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 1)
        self.assertIn("reference SHA-256 mismatch", r.stdout + r.stderr)
        # wrong ours sha -> fail
        r = subprocess.run([sys.executable, "-I", str(tool), "--ours", str(a), "--ours-sha256", "0" * 64,
                            "--ref", str(b), "--ref-sha256", sha], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 1)
        self.assertIn("ours SHA-256 mismatch", r.stdout + r.stderr)
        # truncated object -> fail closed
        t = self.tmp / "trunc.o"
        t.write_bytes(obj.read_bytes()[:4096])
        tsha = chk.sha256_file(t)
        r = subprocess.run([sys.executable, "-I", str(tool), "--ours", str(a), "--ours-sha256", sha,
                            "--ref", str(t), "--ref-sha256", tsha], capture_output=True, text=True, env=env)
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("RESULT: PASS", r.stdout)
        # empty file -> fail closed
        e = self.tmp / "empty.o"
        e.write_bytes(b"")
        esha = chk.sha256_file(e)
        r = subprocess.run([sys.executable, "-I", str(tool), "--ours", str(a), "--ours-sha256", sha,
                            "--ref", str(e), "--ref-sha256", esha], capture_output=True, text=True, env=env)
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("RESULT: PASS", r.stdout)
        # missing --ref-sha256 -> argparse error
        r = subprocess.run([sys.executable, "-I", str(tool), "--ours", str(a), "--ref", str(b)],
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 2)

    def test_memwatch(self):
        tool = ROOT / "tools" / "memwatch.py"
        log = self.tmp / "mw.jsonl"
        env = dict(os.environ)
        env["TMPDIR"] = str(self.tmp)
        base = [sys.executable, "-I", str(tool), "--admission-samples", "1",
                "--interval", "0.05", "--post-idle-samples", "1", "--log", str(log)]
        r = subprocess.run(base + ["--min-available-bytes", "0", "--post-idle-min-bytes", "0",
                                   "--", "/bin/true"], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = [json.loads(x) for x in log.read_text().splitlines()]
        events = [x["event"] for x in lines]
        self.assertIn("admission", events)
        self.assertIn("sample", events)
        self.assertIn("post_idle", events)
        self.assertIn("summary", events)
        # admission refusal
        r = subprocess.run(base + ["--admission-required-bytes", str(1 << 62), "--", "/bin/true"],
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 10, r.stderr)
        # memory floor breach stops child (exit 12)
        log2 = self.tmp / "mw2.jsonl"
        r = subprocess.run([sys.executable, "-I", str(tool), "--admission-samples", "1",
                            "--interval", "0.05", "--stop-grace", "1", "--log", str(log2),
                            "--min-available-bytes", str(1 << 62), "--post-idle-min-bytes", "0",
                            "--", "/bin/sleep", "5"], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 12, r.stderr)
        # post-run floor not restored
        log3 = self.tmp / "mw3.jsonl"
        r = subprocess.run([sys.executable, "-I", str(tool), "--admission-samples", "1",
                            "--interval", "0.05", "--post-idle-samples", "1",
                            "--post-idle-min-bytes", str(1 << 62), "--min-available-bytes", "0",
                            "--log", str(log3), "--", "/bin/true"],
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 13, r.stderr)
        # hostname mismatch
        log4 = self.tmp / "mw4.jsonl"
        r = subprocess.run(base + ["--expect-hostname", "not-this-host", "--", "/bin/true"],
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 14, r.stderr)

    def test_privacy_scan_clean(self):
        r = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "privacy_scan.py"),
                            str(ROOT / "src"), str(ROOT / "tools"), str(ROOT / "tests")],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
