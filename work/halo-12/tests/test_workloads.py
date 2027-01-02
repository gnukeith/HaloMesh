import hashlib
import json
import tempfile
import unittest

from matched_harness import answer_keys, schema, workloads
from test_helpers import require_answer_key_sandbox


class WorkloadTests(unittest.TestCase):
    def test_suite_shape_and_budgets(self):
        suite = workloads.load_suite()
        self.assertEqual(len(suite), 12)
        subkinds = {}
        budgets = {}
        for workload in suite:
            subkinds[workload.subkind] = subkinds.get(workload.subkind, 0) + 1
            budgets[workload.max_new_tokens] = budgets.get(workload.max_new_tokens, 0) + 1
            self.assertIn(workload.schema_kind, schema.WORKLOAD_KINDS)
            self.assertEqual(workload.tokenizer, workloads.DEV_TOKENIZER)
            self.assertEqual(workload.answer_key_id, workload.id)
            self.assertRegex(workload.answer_key_sha256, r"^[0-9a-f]{64}$")
        self.assertEqual(subkinds, {"coding": 3, "unfamiliar_code": 3, "edits": 3, "prose": 3})
        self.assertEqual(budgets, {512: 6, 256: 3, 128: 3})

    def test_prompt_ids_are_history_plus_instruction_and_hashed(self):
        for index, workload in enumerate(workloads.load_suite()):
            history = workloads.default_history(index)
            self.assertEqual(workload.history_token_ids, history)
            self.assertEqual(workload.prompt_token_ids, history + workload.instruction_token_ids)
            self.assertEqual(workload.prompt_sha256, schema.sha256_token_ids(list(workload.prompt_token_ids)))
            self.assertEqual(workload.history_sha256, schema.sha256_token_ids(list(history)))
            self.assertEqual(workload.instruction_sha256, schema.sha256_token_ids(list(workload.instruction_token_ids)))
            record = workload.record_workload()
            self.assertEqual(
                set(record),
                {
                    "id", "kind", "prompt_sha256", "prompt_token_ids", "prompt_token_count",
                    "prompt_token_ids_file", "prompt_token_ids_file_sha256",
                    "max_new_tokens", "answer_key_id", "answer_key_sha256",
                },
            )
            self.assertEqual(record["prompt_token_ids"], list(workload.prompt_token_ids))
            self.assertEqual(record["prompt_token_count"], len(workload.prompt_token_ids))
            self.assertIsNone(record["prompt_token_ids_file"])
            self.assertIsNone(record["prompt_token_ids_file_sha256"])

    def test_dev_byte_tokenizer(self):
        ids = workloads.dev_byte_tokenize("Hi")
        self.assertEqual(ids, [1, 2 + ord("H"), 2 + ord("i")])
        self.assertEqual(workloads.dev_byte_tokenize(""), [1])
        with self.assertRaises(ValueError):
            workloads.dev_byte_tokenize(b"bytes")
        suite = workloads.load_suite()
        self.assertEqual(workloads.load_suite(), suite)

    def test_pin_suite_with_custom_tokenizer(self):
        calls = []

        def tokenize(text):
            calls.append(text)
            return [7, 8, 9]

        pinned = workloads.pin_suite_with_tokenizer(tokenize, "custom-test-tokenizer")
        self.assertEqual(len(pinned), 12)
        self.assertEqual(len(calls), 12)
        for workload in pinned:
            self.assertEqual(workload.tokenizer, "custom-test-tokenizer")
            self.assertEqual(workload.instruction_token_ids, (7, 8, 9))
            self.assertEqual(workload.prompt_token_ids, tuple(workload.history_token_ids) + (7, 8, 9))
        # default suite is untouched
        self.assertEqual(workloads.load_suite()[0].tokenizer, workloads.DEV_TOKENIZER)
        with self.assertRaises(ValueError):
            workloads.pin_suite_with_tokenizer(tokenize, "")
        with self.assertRaises(ValueError):
            workloads.pin_suite_with_tokenizer("not-callable", "label")

    def test_workload_by_id_and_suite_summary(self):
        workload = workloads.workload_by_id("unfamiliar_crc8")
        self.assertEqual(workload.subkind, "unfamiliar_code")
        with self.assertRaises(KeyError):
            workloads.workload_by_id("missing")
        summary = workloads.suite_summary()
        self.assertEqual(summary["tokenizer"], workloads.DEV_TOKENIZER)
        self.assertEqual(summary["tasks"], 12)
        self.assertEqual(summary["kinds"], {"coding": 3, "unfamiliar_code": 3, "edits": 3, "prose": 3})
        self.assertEqual(summary["budgets"], {"128": 3, "256": 3, "512": 6})
        manifest = workloads.suite_manifest()
        self.assertEqual(manifest["summary"]["suite_sha256"], summary["suite_sha256"])
        self.assertEqual(len(manifest["workloads"]), 12)
        self.assertEqual(manifest["workloads"][0]["reference_source"], answer_keys.TASKS[0]["reference_source"])

    def test_evaluate_workload_reference_sources(self):
        require_answer_key_sandbox(self)
        for workload in workloads.load_suite():
            if workload.schema_kind == "prose":
                result = workloads.evaluate_workload(workload, workload.task["accepted"][0])
            else:
                result = workloads.evaluate_workload(workload, workload.task["reference_source"])
            self.assertTrue(result["correct"], workload.id)

    def test_p5_prefill_cold_workloads_use_file_backed_prompts(self):
        self.assertEqual(workloads.PREFILL_COUNTS, (131072, 262144, 409600))
        for count in workloads.PREFILL_COUNTS:
            workload = workloads.workload_by_id(f"prefill_cold_{count}")
            self.assertEqual(workload.schema_kind, "prefill_cold")
            self.assertEqual(workload.prompt_token_count, count)
            self.assertTrue(workload.file_backed)
            self.assertIsNone(workload.prompt_token_ids)
            self.assertEqual(len(workload.token_ids()), count)
            self.assertEqual(workload.prompt_token_ids_file, f"workloads/prefill_cold_{count}.prompt.json")
            record = workload.record_workload()
            self.assertIsNone(record["prompt_token_ids"])
            self.assertEqual(record["prompt_token_count"], count)
            self.assertEqual(record["prompt_token_ids_file_sha256"], workload.prompt_token_ids_file_sha256)
            self.assertRegex(workload.prompt_sha256, r"^[0-9a-f]{64}$")
            self.assertEqual(record["prompt_sha256"], workload.prompt_sha256)
            self.assertEqual(record["kind"], "prefill_cold")
            self.assertIn("prompt_derived_key", workload.task["evaluator"])
            self.assertTrue(workload.task["accepted"][0].startswith("HM-P5-KEY:"))
            self.assertIn("cold_prefill_target_s", workload.extras()["p5_target"])
            self.assertEqual(workloads.workload_by_id(f"prefill_cold_{count}"), workload)
        with self.assertRaises(ValueError):
            workloads.build_prefill_cold_workload(1024)
        with self.assertRaises(KeyError):
            workloads.workload_by_id("prefill_cold_1024")

    def test_p5_tool_return_warm_workload_and_prompt_file(self):
        workload = workloads.workload_by_id("tool_return_warm_8192")
        self.assertEqual(workload.schema_kind, "tool_return_warm")
        self.assertEqual(workload.prompt_token_count, 8192)
        self.assertTrue(workload.file_backed)
        target = workload.task["p5_target"]
        self.assertEqual(target["warm_prefix_tokens"], 4096)
        self.assertEqual(target["first_visible_target_ms"], 500)
        self.assertTrue(target["guarded_path_required"])
        marker = workload.task["accepted"][0]
        self.assertTrue(workloads.evaluate_workload(workload, marker)["correct"])
        self.assertFalse(workloads.evaluate_workload(workload, marker + " extra")["correct"])
        with tempfile.TemporaryDirectory(prefix="hm-wl-") as tmp:
            path = workload.write_prompt_file(tmp)
            self.assertTrue(path.exists())
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), workload.prompt_token_ids_file_sha256)
            self.assertEqual(json.loads(path.read_text()), list(workload.token_ids()))
        with self.assertRaises(ValueError):
            workloads.build_tool_return_warm_workload(8192, 0)
        with self.assertRaises(ValueError):
            workloads.build_tool_return_warm_workload(8192, 8193)
        with self.assertRaises(ValueError):
            workloads.load_suite()[0].write_prompt_file(".")


if __name__ == "__main__":
    unittest.main()
