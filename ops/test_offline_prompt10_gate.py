#!/usr/bin/env python3
"""OFFLINE unit tests for ops/offline_prompt10_gate.py (synthetic fixtures only)."""

from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import offline_prompt10_gate as gate  # noqa: E402

PERF_GATE = Path.home() / ".local/share/halomesh/checks/engine-perf-integrity/scripts/perf_gate.py"
REAL_W = Path.home() / "Projects/HaloMesh/logs/v16-phase0-86b83ac/live-2412"
REAL_FROZEN = REAL_W / "prompt10/frozen.json"


def h(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def build_frozen():
    entries = {}
    for n in gate.LENGTHS:
        entries[f"cold_{n}"] = {
            "digest": h(f"cold-plan-{n}"),
            "body": [h(f"cold-body-{n}")],
            "sizes": [n],
            "cap": 4,
        }
    for n in gate.EDGES:
        entries[f"edge_{n}"] = {
            "digest": h(f"edge-plan-{n}"),
            "body": [h(f"edge-body-{n}")],
            "sizes": [n],
            "cap": 16,
        }
    for n in gate.WARM:
        entries[f"warm_{n}"] = {
            "digest": h(f"warm-plan-{n}"),
            "body": [h(f"warm-body-{n}-0"), h(f"warm-body-{n}-1"), h(f"warm-body-{n}-2")],
            "sizes": [n, n, n + 28],
            "cap": 64,
        }
        entries[f"ref_{n}"] = {
            "digest": h(f"ref-plan-{n}"),
            "body": [h(f"ref-body-{n}")],
            "sizes": [n + 28],
            "cap": 64,
        }
    return entries


def write_frozen(path: Path, frozen=None):
    frozen = build_frozen() if frozen is None else frozen
    raw = (json.dumps(frozen, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(raw)
    return frozen, hashlib.sha256(raw).hexdigest()


def turn_for(test, frozen, scale):
    fixture = frozen[test]
    n = fixture["sizes"][0]
    cap = fixture["cap"]
    start = 100_000
    enqueue = start + 50_000
    first_step = enqueue + 100_000
    total_prefill = int(n * 1_000_000 * scale)
    chunks = []
    remaining = n
    while remaining:
        chunk = min(4096, remaining)
        chunks.append(chunk)
        remaining -= chunk
    batches = {}
    cursor = first_step
    spent = 0
    for index, chunk in enumerate(chunks, start=1):
        if index == len(chunks):
            duration = total_prefill - spent
        else:
            duration = total_prefill * chunk // n
        duration = max(1, duration)
        begin = cursor
        end = begin + duration
        spent += duration
        batches[str(index)] = [begin - 1_000, begin, end, [[1, 1, chunk, 7]]]
        cursor = end + 10
    emitted_start = cursor + 1_000_000
    client_first = emitted_start + 200_000
    emitted = [emitted_start]
    end = client_first + 10_000
    usage = {
        "prompt_tokens": n,
        "completion_tokens": 1,
        "total_tokens": n + 1,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    turn = {
        "start": start,
        "enqueue_ns": enqueue,
        "first_step_ns": first_step,
        "end": end,
        "seq": 1,
        "owner": 0,
        "ordinal": 0,
        "image_count": 0,
        "image_tokens": 0,
        "tools": 0,
        "finish": "length",
        "eos": 0,
        "cached": 0,
        "model_input": fixture["body"][0],
        "visible_sha": h(f"visible-{test}"),
        "token_sha": h(f"token-{test}"),
        "grade": {"ok": True, "correct": 2},
        "guard": [0, 0, 0, 2, 0, 0],
        "usage": usage,
        "emitted_ns": emitted,
        "client_content": [client_first, client_first + 1_000, client_first + 2_000, client_first + 3_000],
    }
    doc = {
        "test": test,
        "clients": 1,
        "start_ns": 1_000_000,
        "skew_ns": 0,
        "window": None,
        "turns": [turn],
        "batches": batches,
    }
    return doc


def make_run(parent: Path, label: str, suite: str, frozen: dict, *, arm_tag="A", scale=1.0,
             settings=None, family=None, pid_seed=0):
    name = "hmprobe-" + h(label)[:16]
    run_dir = parent / name
    run_dir.mkdir(parents=True)
    settings = settings if settings is not None else {"HALOMESH_YOCO_SKIP": "1", "HALOMESH_MIXED_BATCH": "1"}
    source = f"/tmp/offline-source-{arm_tag}"
    tests = gate.SUITE_TESTS[suite]
    plan = {
        "routes": False,
        "arm": "target",
        "dfly": True,
        "vision_wmma": 0,
        "settings": settings,
        "trials": [[test, frozen[test]["digest"]] for test in tests],
    }
    (run_dir / "experiment.json").write_text(json.dumps({"root": f"/var/tmp/{name}", "kind": "gateway", "source": source}))
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2))
    settings_sha = hashlib.sha256(json.dumps(settings).encode()).hexdigest()
    family = family if family is not None else arm_tag
    for host in gate.HOSTS:
        hashes = {
            "node.py": h("node"),
            "settings.json": settings_sha,
            "libhalomesh_runtime.so": h(f"runtime-{family}"),
        }
        if host == "compute-node-1":
            hashes.update({
                "client.py": h("client"),
                "halomesh-control-plane": h(f"control-plane-{family}"),
                "act.py": h("act"),
                "quality.py": h("quality"),
                "world.py": h("world"),
            })
        else:
            hashes["halomesh_worker"] = h(f"worker-{family}")
        (run_dir / f"{host}.sha256").write_text(json.dumps(hashes, sort_keys=True))
        zero = {"meter_errors": 0, "status": [], "error_types": []}
        (run_dir / f"{host}.errors").write_text(json.dumps(zero))
        (run_dir / f"{host}.final-errors").write_text(json.dumps(zero))
    restored = {}
    for index, host in enumerate(gate.HOSTS):
        info = {"rank": index, "pid": 1000 + pid_seed * 10 + index, "ready": True, "valid": True, "staging": False}
        restored[host] = json.dumps(info)
    (run_dir / "restored.json").write_text(json.dumps(restored))
    for index, test in enumerate(tests):
        scale_for_test = scale[test] if isinstance(scale, dict) else scale
        doc = turn_for(test, frozen, scale_for_test)
        (run_dir / f"{index:03d}-{test}.json").write_text(json.dumps(doc))
    return run_dir


def manifest_for(path: Path, kind: str, suite: str, frozen_sha: str, warmup, blocks):
    obj = {
        "kind": kind,
        "suite": suite,
        "frozen_sha256": frozen_sha,
        "warmup": [{"arm": arm, "dir": str(run_dir)} for arm, run_dir in warmup],
        "blocks": [{"runs": [{"arm": arm, "dir": str(run_dir)} for arm, run_dir in block]} for block in blocks],
    }
    path.write_text(json.dumps(obj, indent=2))
    return path


def abba_dirs(arm_dirs):
    # arm_dirs: mapping (block, arm) -> dir. Return ordered block list.
    blocks = []
    for block_index in sorted({b for b, _ in arm_dirs}):
        blocks.append([
            ("A", arm_dirs[(block_index, "A")]),
            ("B", arm_dirs[(block_index, "B")]),
            ("B", arm_dirs[(block_index, "B")]),
            ("A", arm_dirs[(block_index, "A")]),
        ])
    return blocks


class OfflineGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.frozen, cls.frozen_sha = write_frozen(cls.root / "frozen.json")
        cls.perf_gate = PERF_GATE
        assert cls.perf_gate.is_file()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def new_case(self, name):
        case = self.root / name
        case.mkdir()
        frozen, frozen_sha = write_frozen(case / "frozen.json")
        return case, frozen, frozen_sha

    def measured_case(self, case, frozen, frozen_sha, suite="cold", a_scale=1.0, b_scale=1.0,
                      kind="measured", nblocks=3):
        arm_dirs = {}
        for block_index in range(nblocks):
            a_dir = make_run(case, f"{suite}-A-{block_index}", suite, frozen, arm_tag="A", scale=a_scale,
                             family="A", pid_seed=block_index * 2)
            b_dir = make_run(case, f"{suite}-B-{block_index}", suite, frozen, arm_tag="B", scale=b_scale,
                             family="B", pid_seed=block_index * 2 + 1)
            arm_dirs[(block_index, "A")] = a_dir
            arm_dirs[(block_index, "B")] = b_dir
        warm_a = make_run(case, f"{suite}-warm-A", suite, frozen, arm_tag="A", scale=a_scale,
                          family="A", pid_seed=100)
        warm_b = make_run(case, f"{suite}-warm-B", suite, frozen, arm_tag="B", scale=b_scale,
                          family="B", pid_seed=101)
        warmup = [("A", warm_a), ("B", warm_b)]
        manifest = manifest_for(case / "manifest.json", kind, suite, frozen_sha, warmup, abba_dirs(arm_dirs))
        return manifest, arm_dirs

    def test_measured_three_blocks_passes_strict_output_and_per_shape_gate(self):
        case, frozen, frozen_sha = self.new_case("measured-pass")
        manifest, _ = self.measured_case(case, frozen, frozen_sha)
        workdir = case / "work"
        report = gate.analyze(case / "frozen.json", manifest, self.perf_gate, workdir)
        self.assertTrue(report["strict_output_equal"])
        self.assertTrue(report["warmup_complete"])
        self.assertEqual(report["kind"], "measured")
        self.assertFalse(report["synthetic"])
        self.assertTrue(report["qualified"])
        self.assertEqual(report["verdict"], "QUALIFIED_PASS")
        self.assertEqual(report["blocks"], 3)
        self.assertEqual(report["observations_per_arm_per_test"], 6)
        self.assertEqual(report["legal_minimum"]["perf_gate_min_runs"], 6)
        for test in gate.SUITE_TESTS["cold"]:
            result = report["perf_gate_results"][test]
            self.assertEqual(result["exit_code"], 0, result["stderr"])
            self.assertIn("--min-runs", result["argv"])
            self.assertEqual(result["argv"][result["argv"].index("--min-runs") + 1], "6")
            self.assertEqual(result["argv"][result["argv"].index("--max-regression") + 1], "0")
            self.assertEqual(report["metrics"][test]["A"]["client_ttft_ms"]["n"], 6)
            self.assertEqual(report["metrics"][test]["A"]["client_ttft_ms"]["p50"],
                             report["metrics"][test]["A"]["client_ttft_ms"]["p95"])
        text = json.dumps(report)
        self.assertNotIn("client_content", text)
        self.assertNotIn("messages", text)

    def test_measured_regression_fails_perf_gate(self):
        case, frozen, frozen_sha = self.new_case("measured-regression")
        manifest, _ = self.measured_case(case, frozen, frozen_sha, a_scale=1.0, b_scale=1.2)
        report = gate.analyze(case / "frozen.json", manifest, self.perf_gate, case / "work")
        self.assertFalse(report["qualified"])
        self.assertEqual(report["verdict"], "GATE_FAIL")
        exits = {result["exit_code"] for result in report["perf_gate_results"].values()}
        self.assertEqual(exits, {1})
        for result in report["perf_gate_results"].values():
            self.assertIn("FAIL  REGRESSED", result["stdout"])

    def test_synthetic_self_pair_is_labelled_and_never_qualified(self):
        case, frozen, frozen_sha = self.new_case("self-pair")
        a_dir = make_run(case, "self-A", "cold", frozen, arm_tag="A", family="A", scale=1.0)
        b_dir = make_run(case, "self-B", "cold", frozen, arm_tag="A", family="A", scale=1.0)
        manifest = manifest_for(
            case / "manifest.json", "synthetic-self-pair", "cold", frozen_sha,
            [("A", a_dir), ("B", a_dir)],
            [[("A", a_dir), ("B", b_dir), ("B", b_dir), ("A", a_dir)]] * 3,
        )
        report = gate.analyze(case / "frozen.json", manifest, self.perf_gate, case / "work")
        self.assertTrue(report["synthetic"])
        self.assertFalse(report["qualified"])
        self.assertEqual(report["verdict"], "SYNTHETIC_SELF_PAIR_GATE_PASS_NOT_A_QUALIFICATION")
        self.assertTrue(all(result["exit_code"] == 0 for result in report["perf_gate_results"].values()))
        self.assertEqual(report["identity"]["arm_A"]["arm_sha256"], report["identity"]["arm_B"]["arm_sha256"])

    def test_measured_with_identical_arms_rejected(self):
        case, frozen, frozen_sha = self.new_case("measured-self")
        a_dir = make_run(case, "same-A", "cold", frozen, arm_tag="A", family="A")
        manifest = manifest_for(
            case / "manifest.json", "measured", "cold", frozen_sha,
            [("A", a_dir), ("B", a_dir)],
            [[("A", a_dir), ("B", a_dir), ("B", a_dir), ("A", a_dir)]] * 3,
        )
        with self.assertRaisesRegex(gate.GateError, "identical arm identities"):
            gate.analyze(case / "frozen.json", manifest, self.perf_gate, case / "work")

    def test_two_blocks_rejected_below_legal_minimum(self):
        case, frozen, frozen_sha = self.new_case("two-blocks")
        manifest, _ = self.measured_case(case, frozen, frozen_sha, nblocks=2)
        with self.assertRaisesRegex(gate.GateError, "at least 3 ABBA blocks"):
            gate.analyze(case / "frozen.json", manifest, self.perf_gate, case / "work")

    def test_reordered_rows_rejected(self):
        case, frozen, frozen_sha = self.new_case("reordered")
        manifest, arm_dirs = self.measured_case(case, frozen, frozen_sha)
        obj = json.loads(manifest.read_text())
        block0 = obj["blocks"][0]["runs"]
        obj["blocks"][0]["runs"] = [block0[0], block0[3], block0[1], block0[2]]
        manifest.write_text(json.dumps(obj))
        with self.assertRaisesRegex(gate.GateError, "reordered rows"):
            gate.analyze(case / "frozen.json", manifest, self.perf_gate, case / "work")

    def test_incomplete_warmup_missing_arm_rejected(self):
        case, frozen, frozen_sha = self.new_case("warmup-missing-arm")
        manifest, _ = self.measured_case(case, frozen, frozen_sha)
        obj = json.loads(manifest.read_text())
        obj["warmup"] = [entry for entry in obj["warmup"] if entry["arm"] == "A"]
        manifest.write_text(json.dumps(obj))
        with self.assertRaisesRegex(gate.GateError, "incomplete warmup"):
            gate.analyze(case / "frozen.json", manifest, self.perf_gate, case / "work")

    def test_incomplete_warmup_missing_trial_rejected(self):
        case, frozen, frozen_sha = self.new_case("warmup-missing-trial")
        manifest, _ = self.measured_case(case, frozen, frozen_sha)
        obj = json.loads(manifest.read_text())
        warm_a = Path(obj["warmup"][0]["dir"])
        (warm_a / "003-cold_8192.json").unlink()
        with self.assertRaisesRegex(gate.GateError, "trial observations missing"):
            gate.analyze(case / "frozen.json", manifest, self.perf_gate, case / "work")

    def test_incomplete_frozen_warmup_schema_rejected(self):
        case, frozen, _ = self.new_case("warmup-schema")
        broken = json.loads(json.dumps(frozen))
        broken["warm_4096"]["body"] = broken["warm_4096"]["body"][:2]
        write_frozen(case / "broken.json", broken)
        with self.assertRaisesRegex(gate.GateError, "incomplete|invalid body"):
            gate.validate_frozen(case / "broken.json")
        broken = json.loads(json.dumps(frozen))
        del broken["ref_4096"]
        write_frozen(case / "broken2.json", broken)
        with self.assertRaisesRegex(gate.GateError, "key mismatch"):
            gate.validate_frozen(case / "broken2.json")

    def test_mismatching_output_rejected(self):
        case, frozen, frozen_sha = self.new_case("mismatch-output")
        manifest, arm_dirs = self.measured_case(case, frozen, frozen_sha)
        target = arm_dirs[(1, "B")] / "001-cold_4096.json"
        doc = json.loads(target.read_text())
        doc["turns"][0]["token_sha"] = h("mutated-output")
        target.write_text(json.dumps(doc))
        with self.assertRaisesRegex(gate.GateError, "output identity mismatch"):
            gate.analyze(case / "frozen.json", manifest, self.perf_gate, case / "work")

    def test_omitted_observation_file_rejected(self):
        case, frozen, frozen_sha = self.new_case("omitted-file")
        manifest, arm_dirs = self.measured_case(case, frozen, frozen_sha)
        (arm_dirs[(0, "A")] / "001-cold_4096.json").unlink()
        with self.assertRaisesRegex(gate.GateError, "trial observations missing"):
            gate.analyze(case / "frozen.json", manifest, self.perf_gate, case / "work")

    def test_omitted_block_run_rejected(self):
        case, frozen, frozen_sha = self.new_case("omitted-run")
        manifest, _ = self.measured_case(case, frozen, frozen_sha)
        obj = json.loads(manifest.read_text())
        obj["blocks"][1]["runs"] = obj["blocks"][1]["runs"][:3]
        manifest.write_text(json.dumps(obj))
        with self.assertRaisesRegex(gate.GateError, "omitted observation"):
            gate.analyze(case / "frozen.json", manifest, self.perf_gate, case / "work")

    def test_full_identity_binding_rejects_settings_hash_tamper(self):
        case, frozen, frozen_sha = self.new_case("settings-hash")
        manifest, arm_dirs = self.measured_case(case, frozen, frozen_sha)
        path = arm_dirs[(0, "A")] / "compute-node-1.sha256"
        hashes = json.loads(path.read_text())
        hashes["settings.json"] = h("other-settings")
        path.write_text(json.dumps(hashes))
        with self.assertRaisesRegex(gate.GateError, "settings.json hash"):
            gate.analyze(case / "frozen.json", manifest, self.perf_gate, case / "work")

    def test_full_identity_binding_rejects_plan_fixture_mismatch(self):
        case, frozen, frozen_sha = self.new_case("plan-fixture")
        manifest, arm_dirs = self.measured_case(case, frozen, frozen_sha)
        path = arm_dirs[(0, "A")] / "plan.json"
        plan = json.loads(path.read_text())
        plan["trials"][0][1] = h("wrong-fixture")
        path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(gate.GateError, "plan trial"):
            gate.analyze(case / "frozen.json", manifest, self.perf_gate, case / "work")

    def test_full_identity_binding_rejects_arm_change_across_blocks(self):
        case, frozen, frozen_sha = self.new_case("arm-change")
        manifest, arm_dirs = self.measured_case(case, frozen, frozen_sha)
        obj = json.loads(manifest.read_text())
        changed = make_run(case, "changed-A", "cold", frozen, arm_tag="A", family="A2", scale=1.0,
                           settings={"HALOMESH_YOCO_SKIP": "1", "HALOMESH_MIXED_BATCH": "1"}, pid_seed=99)
        obj["blocks"][2]["runs"][0]["dir"] = str(changed)
        obj["blocks"][2]["runs"][3]["dir"] = str(changed)
        manifest.write_text(json.dumps(obj))
        with self.assertRaisesRegex(gate.GateError, "identity changes"):
            gate.analyze(case / "frozen.json", manifest, self.perf_gate, case / "work")

    def test_p50_p95_and_prefill_vs_client_ttft_math(self):
        case, frozen, frozen_sha = self.new_case("percentiles")
        scales = [1.0, 1.0, 1.1, 1.1, 1.2, 1.2]
        arm_dirs = {}
        for block_index in range(3):
            a_dir = make_run(case, f"A-{block_index}", "cold", frozen, arm_tag="A", family="A",
                             scale={test: scales[block_index * 2] for test in gate.SUITE_TESTS["cold"]},
                             pid_seed=block_index * 2)
            b_dir = make_run(case, f"B-{block_index}", "cold", frozen, arm_tag="B", family="B",
                             scale={test: scales[block_index * 2] for test in gate.SUITE_TESTS["cold"]},
                             pid_seed=block_index * 2 + 1)
            arm_dirs[(block_index, "A")] = a_dir
            arm_dirs[(block_index, "B")] = b_dir
        warm_a = make_run(case, "warm-A", "cold", frozen, arm_tag="A", family="A", scale=1.0, pid_seed=100)
        warm_b = make_run(case, "warm-B", "cold", frozen, arm_tag="B", family="B", scale=1.0, pid_seed=101)
        manifest = manifest_for(case / "manifest.json", "measured", "cold", frozen_sha,
                                [("A", warm_a), ("B", warm_b)], abba_dirs(arm_dirs))
        report = gate.analyze(case / "frozen.json", manifest, self.perf_gate, case / "work")
        test = "cold_3975"
        expected_client = []
        for scale in scales:
            # first_step-start 150000 ns, one batch prefill n*1ms*scale, 10 ns inter-batch gap,
            # 1 ms to emitted, 0.2 ms to first client byte
            n = frozen[test]["sizes"][0]
            expected_client.append((150_000 + int(n * 1_000_000 * scale) + 10 + 1_000_000 + 200_000) / 1e6)
        for arm in ("A", "B"):
            summary = report["metrics"][test][arm]["client_ttft_ms"]
            self.assertEqual(summary["n"], 6)
            self.assertAlmostEqual(summary["p50"], statistics.median(expected_client), places=6)
            self.assertAlmostEqual(summary["p95"], max(expected_client), places=6)
        obs = report["observations"][test]["A"][0]
        self.assertAlmostEqual(obs["gpu_prefill_ms"], obs["prefill_ms"], places=12)
        self.assertAlmostEqual(obs["client_engine_gap_ms"], obs["client_ttft_ms"] - obs["engine_ttft_ms"], places=12)
        self.assertAlmostEqual(obs["client_gpu_prefill_gap_ms"], obs["client_ttft_ms"] - obs["gpu_prefill_ms"], places=12)
        self.assertAlmostEqual(obs["prefill_tok_s"], 1e9 * obs["prompt_tokens"] / 1e6 / obs["engine_ttft_ms"], places=6)
        self.assertAlmostEqual(obs["gpu_prefill_tok_s"], 1e9 * obs["rows"] / 1e6 / obs["gpu_prefill_ms"], places=6)

    def test_cli_exit_codes(self):
        case, frozen, frozen_sha = self.new_case("cli")
        manifest, _ = self.measured_case(case, frozen, frozen_sha)
        cmd = [sys.executable, "-B", str(HERE / "offline_prompt10_gate.py"),
               "--frozen", str(case / "frozen.json"), "--manifest", str(manifest),
               "--perf-gate", str(self.perf_gate), "--workdir", str(case / "work")]
        ok = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("OFFLINE ONLY", ok.stdout)
        self.assertIn("VERDICT: QUALIFIED_PASS", ok.stdout)
        case_bad = case / "bad"
        case_bad.mkdir()
        bad, _ = self.measured_case(case_bad, frozen, frozen_sha, a_scale=1.0, b_scale=1.2)
        obj = json.loads(bad.read_text())
        obj["blocks"] = obj["blocks"][:2]
        bad.write_text(json.dumps(obj))
        cmd[cmd.index("--manifest") + 1] = str(bad)
        fail = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        self.assertEqual(fail.returncode, 1)
        self.assertIn("FAIL:", fail.stderr)

    @unittest.skipUnless(REAL_FROZEN.is_file(), "read-only campaign artifacts not present")
    def test_real_read_only_artifacts_validate(self):
        frozen, frozen_sha = gate.validate_frozen(REAL_FROZEN)
        self.assertEqual(frozen_sha, "87926a29768451cb775a1062035d16828f6d8df3ebe18ee9df96c2bcb07cb848")
        cold = gate.validate_run(REAL_W / "results/hmprobe-40eba67e961a7d79", "cold", frozen, frozen_sha, {})
        long = gate.validate_run(REAL_W / "results/hmprobe-bef6b711b22ea7d6", "long", frozen, frozen_sha, {})
        self.assertEqual(cold["arm_identity_sha256"], long["arm_identity_sha256"])
        self.assertEqual(cold["trials"]["cold_3975"]["metrics"]["client_ttft_ms"], 3787.913852)


if __name__ == "__main__":
    unittest.main(verbosity=2)
