import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from matched_harness import cli, schema
from test_helpers import make_record, read_json, require_answer_key_sandbox


def _run(argv):
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def test_version(self):
        code, out, _ = _run(["version"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["schema_version"], "divergence-record/1")
        self.assertEqual(payload["schema_doc_revision"], "2026-12-31T05:45Z")

    def test_answer_keys_selftest(self):
        require_answer_key_sandbox(self)
        code, out, _ = _run(["answer-keys-selftest"])
        self.assertEqual(code, 0)
        self.assertIn("PASS (12/12", out)
        code, out, _ = _run(["answer-keys-selftest", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["passed"], 12)

    def test_export_schema_and_suite_manifest(self):
        with tempfile.TemporaryDirectory(prefix="hm-cli-") as tmp:
            schema_path = Path(tmp) / "schema.json"
            code, out, _ = _run(["export-schema", str(schema_path)])
            self.assertEqual(code, 0)
            payload = read_json(schema_path)
            self.assertEqual(payload["$id"], "urn:halomesh:divergence-record:1")
            self.assertEqual(len(payload["allOf"]), 7)
            self.assertEqual(len(payload["properties"]["sides"]["properties"]["A"]["allOf"]), 2)
            self.assertEqual(json.loads(out)["schema_version"], "divergence-record/1")
            manifest_path = Path(tmp) / "suite.json"
            code, out, _ = _run(["suite-manifest", str(manifest_path)])
            self.assertEqual(code, 0)
            manifest = read_json(manifest_path)
            self.assertEqual(manifest["summary"]["tasks"], 12)
            self.assertEqual(json.loads(out)["tasks"], 12)

    def test_validate_record(self):
        with tempfile.TemporaryDirectory(prefix="hm-cli-") as tmp:
            outdir = Path(tmp) / "study"
            code, out, _ = _run(["synthetic-study", str(outdir), "--workload", "coding_merge_spans", "--pairs", "5", "--resamples", "10"])
            self.assertEqual(code, 0)
            record_path = sorted((outdir / "records").glob("*.json"))[0]
            code, out, _ = _run(["validate-record", str(record_path)])
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(out)["valid"])
            bad = read_json(record_path)
            bad["target"] = "other"
            bad_path = Path(tmp) / "bad.json"
            bad_path.write_text(json.dumps(bad))
            code, _, err = _run(["validate-record", str(bad_path)])
            self.assertEqual(code, 2)
            self.assertIn("RecordError", err)
            contradictory = make_record()
            contradictory["sides"]["B"]["tokens"][1] = 99
            contradiction_path = Path(tmp) / "contradiction.json"
            contradiction_path.write_text(json.dumps(contradictory))
            code, _, err = _run(["validate-record", str(contradiction_path)])
            self.assertEqual(code, 2)
            self.assertIn("RecordError", err)
            bypass = make_record()
            bypass["extras"]["synthetic"] = True
            bypass_path = Path(tmp) / "bypass.json"
            bypass_path.write_text(json.dumps(bypass))
            code, _, err = _run(["validate-record", str(bypass_path)])
            self.assertEqual(code, 2)
            self.assertIn("RecordError", err)

    def test_bridge_capabilities(self):
        code, out, _ = _run(["bridge-capabilities"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertFalse(payload["raw_token_ids"])
        self.assertTrue(payload["single_toggle"]["drafting_off_vs_suffix_only"])
        self.assertFalse(payload["single_toggle"]["suffix_only_vs_learned_dspine2_b8"])

    def test_synthetic_study_greedy_and_positive_temp(self):
        with tempfile.TemporaryDirectory(prefix="hm-cli-") as tmp:
            greedy_dir = Path(tmp) / "greedy"
            code, out, _ = _run(["synthetic-study", str(greedy_dir), "--workload", "coding_merge_spans", "--pairs", "5", "--resamples", "10"])
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(payload["record_count"], 5)
            self.assertTrue(payload["all_four_dimensions_present"])
            self.assertEqual(payload["parity"]["host_fixture"], 5)
            self.assertEqual(payload["parity"]["greedy_exact_match"], 0)
            pt_dir = Path(tmp) / "pt"
            code, out, _ = _run(
                [
                    "synthetic-study",
                    str(pt_dir),
                    "--workload",
                    "coding_merge_spans",
                    "--pairs",
                    "5",
                    "--sampling",
                    "positive_temp",
                    "--samples",
                    "256",
                    "--margin",
                    "0.25",
                    "--permutations",
                    "200",
                    "--bootstrap",
                    "200",
                    "--resamples",
                    "10",
                ]
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(payload["parity"]["host_fixture"], 5)
            self.assertEqual(payload["parity"]["positive_temp_pass"], 0)
            self.assertEqual(payload["parity"]["equivalence_established"], 0)

    def test_synthetic_study_fault_and_invalid_pairing(self):
        with tempfile.TemporaryDirectory(prefix="hm-cli-") as tmp:
            div_dir = Path(tmp) / "div"
            code, out, _ = _run(
                [
                    "synthetic-study",
                    str(div_dir),
                    "--workload",
                    "coding_merge_spans",
                    "--pairs",
                    "5",
                    "--resamples",
                    "10",
                    "--fault",
                    '{"suffix_only": {"kind": "routing", "diverge_at": 1}}',
                ]
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(payload["parity"]["host_fixture"], 5)
            record = read_json(sorted((div_dir / "records").glob("*.json"))[0])
            self.assertEqual(record["record_type"], "host_fixture")
            fixture = record["extras"]["fixture_synthetic_comparison"]
            self.assertEqual(fixture["divergence"]["class"], "routing")
            self.assertEqual(fixture["first_divergent_index"], 1)
            code, _, err = _run(["synthetic-study", str(Path(tmp) / "bad"), "--pairing", "off-vs-learned"])
            self.assertEqual(code, 2)
            self.assertIn("single-toggle", err)
            code, _, _ = _run(["synthetic-study", str(Path(tmp) / "badpairs"), "--pairs", "4"])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
