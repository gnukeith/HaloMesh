import unittest

from matched_harness import answer_keys
from test_helpers import require_answer_key_sandbox


class AnswerKeyTests(unittest.TestCase):
    def test_task_catalog(self):
        tasks = answer_keys.TASKS
        self.assertEqual(len(tasks), 12)
        self.assertEqual(len({task["id"] for task in tasks}), 12)
        subkinds = {}
        for task in tasks:
            subkinds[task["subkind"]] = subkinds.get(task["subkind"], 0) + 1
            self.assertIn(task["schema_kind"], ("coding", "edits", "prose"))
            self.assertIn(task["max_new_tokens"], (128, 256, 512))
            self.assertTrue(task["prompt"])
        self.assertEqual(subkinds, {"coding": 3, "unfamiliar_code": 3, "edits": 3, "prose": 3})

    def test_self_test_passes_all_reference_and_mutation_checks(self):
        require_answer_key_sandbox(self)
        report = answer_keys.self_test_answer_keys()
        self.assertEqual(report["tasks"], 12)
        self.assertEqual(report["passed"], 12)
        for row in report["rows"]:
            self.assertTrue(row["reference_passed"], row["id"])
            self.assertTrue(row["mutation_rejected"], row["id"])

    def test_pure_python_guard_rejects_unsafe_constructs(self):
        allowed = "def f(x):\n    return x + 1\n"
        ok, reason = answer_keys.validate_pure_python(allowed)
        self.assertTrue(ok, reason)
        forbidden_sources = [
            "import os\ndef f():\n    return 1\n",
            "from math import sqrt\ndef f(x):\n    return sqrt(x)\n",
            "class C:\n    pass\n",
            "def f():\n    yield 1\n",
            "async def f():\n    return 1\n",
            "def f():\n    return __import__('os')\n",
            "def f(x):\n    return open(x).read()\n",
            "def f():\n    return eval('1')\n",
            "def f():\n    return exec('x=1')\n",
            "def f():\n    return (yield from [])\n",
            "def f():\n    return f.__globals__\n",
        ]
        for source in forbidden_sources:
            ok, reason = answer_keys.validate_pure_python(source)
            self.assertFalse(ok, source)
            self.assertTrue(reason)

    def test_pure_python_guard_enforces_size_and_node_limits(self):
        ok, _ = answer_keys.validate_pure_python("def f():\n    return 1\n" + "#" * (answer_keys.MAX_CODE_BYTES + 10))
        self.assertFalse(ok)
        long_expr = "def f():\n    return " + "+".join(["1"] * (answer_keys.MAX_AST_NODES + 10)) + "\n"
        ok, _ = answer_keys.validate_pure_python(long_expr)
        self.assertFalse(ok)
        ok, _ = answer_keys.validate_pure_python("def f(:\n    return 1\n")
        self.assertFalse(ok)

    def test_coding_task_evaluation_reference_and_failures(self):
        require_answer_key_sandbox(self)
        task = next(t for t in answer_keys.TASKS if t["id"] == "coding_merge_spans")
        good = answer_keys.evaluate_task(task, task["reference_source"])
        self.assertTrue(good["correct"])
        mutated = answer_keys.evaluate_task(task, f"def {task['function']}(*args, **kwargs):\n    return None\n")
        self.assertFalse(mutated["correct"])
        syntax = answer_keys.evaluate_task(task, "def broken(:\n")
        self.assertFalse(syntax["correct"])
        fenced = answer_keys.evaluate_task(task, "```python\n" + task["reference_source"] + "\n```\n")
        self.assertTrue(fenced["correct"])
        self.assertFalse(fenced["format_ok"])
        extra = answer_keys.evaluate_task(task, task["reference_source"] + "\nimport os\n")
        self.assertFalse(extra["correct"])

    def test_edit_task_evaluation(self):
        require_answer_key_sandbox(self)
        task = next(t for t in answer_keys.TASKS if t["id"] == "edit_binary_search")
        good = answer_keys.evaluate_task(task, task["reference_source"])
        self.assertTrue(good["correct"])
        mutated = answer_keys.evaluate_task(task, f"def {task['function']}(*args, **kwargs):\n    return None\n")
        self.assertFalse(mutated["correct"])

    def test_prose_task_evaluation_exact_and_fence(self):
        task = next(t for t in answer_keys.TASKS if t["id"] == "prose_active")
        accepted = task["accepted"][0]
        good = answer_keys.evaluate_task(task, accepted)
        self.assertTrue(good["correct"])
        good_fence = answer_keys.evaluate_task(task, "```\n" + accepted + "\n```\n")
        self.assertFalse(good_fence["correct"])
        bad = answer_keys.evaluate_task(task, accepted + " Extra words.")
        self.assertFalse(bad["correct"])
        self.assertEqual(answer_keys.normalize_prose("  A   b \n"), "A b")
        self.assertEqual(answer_keys.strip_single_fence("```\nhello\n```"), ("hello", False))
        self.assertEqual(answer_keys.strip_single_fence("plain"), ("plain", True))
        self.assertEqual(
            answer_keys.strip_single_fence("before\n```\nhello\n```\nafter"),
            ("before\n```\nhello\n```\nafter", False),
        )

    def test_sandbox_timeout_and_result_shape(self):
        result = answer_keys.run_python_cases(
            "def f(n):\n    while True:\n        n += 1\n",
            "f",
            [{"args": [1], "expected": 1}],
            timeout=0.5,
        )
        self.assertEqual(result["passed"], 0)
        self.assertTrue(result["error"])

    def test_answer_key_hashes_are_stable_and_distinct(self):
        hashes = [answer_keys.answer_key_sha256(task) for task in answer_keys.TASKS]
        self.assertEqual(len(set(hashes)), 12)
        for value in hashes:
            self.assertRegex(value, r"^[0-9a-f]{64}$")
        task = answer_keys.TASKS[0]
        self.assertEqual(answer_keys.answer_key_sha256(task), answer_keys.answer_key_sha256(dict(task)))

    def test_sandbox_unavailable_fails_closed(self):
        original = answer_keys._containment_verified
        answer_keys._containment_verified = lambda: False
        try:
            result = answer_keys.run_python_cases("def f(x):\n    return x + 1\n", "f", [{"args": [1], "expect": 2}])
        finally:
            answer_keys._containment_verified = original
        self.assertEqual(result["passed"], 0)
        self.assertIn("sandbox unavailable", result["error"])
        self.assertFalse(result["syntax_ok"])

    def test_sandbox_isolation_arguments_and_probe(self):
        require_answer_key_sandbox(self)
        argv = answer_keys._bwrap_argv(answer_keys._CHILD_RUNNER)
        self.assertIsNotNone(argv)
        self.assertIn("--unshare-all", argv)
        self.assertIn("--clearenv", argv)
        self.assertIn("--tmpfs", argv)
        self.assertIn("-I", argv)
        self.assertIn("-S", argv)
        self.assertTrue(answer_keys._containment_verified())

    def test_sandbox_process_limits_reject_large_allocation(self):
        require_answer_key_sandbox(self)
        result = answer_keys.run_python_cases(
            "def f(n):\n    data = bytearray(n)\n    return len(data)\n",
            "f",
            [{"args": [300 * 1024 * 1024], "expect": 1}],
            timeout=3,
        )
        self.assertEqual(result["passed"], 0)
        self.assertTrue(result["failures"])
        self.assertEqual(result["failures"][0]["error"], "MemoryError")

    def test_valid_code_up_to_max_code_bytes_is_not_truncated(self):
        require_answer_key_sandbox(self)
        base = "def f(x):\n    return x + 1\n"
        code = base + "#" * (answer_keys.MAX_CODE_BYTES - len(base))
        self.assertEqual(len(code.encode("utf-8")), answer_keys.MAX_CODE_BYTES)
        ok, reason = answer_keys.validate_pure_python(code)
        self.assertTrue(ok, reason)
        result = answer_keys.run_python_cases(code, "f", [{"args": [41], "expect": 42}], timeout=3)
        self.assertEqual(result["passed"], 1)
        self.assertIsNone(result["error"])
        self.assertEqual(result["total"], 1)
        too_long = base + "#" * (answer_keys.MAX_CODE_BYTES - len(base) + 1)
        ok, _ = answer_keys.validate_pure_python(too_long)
        self.assertFalse(ok)

    def test_evaluation_result_has_no_visible_digest_field(self):
        task = next(t for t in answer_keys.TASKS if t["id"] == "coding_merge_spans")
        good = answer_keys.evaluate_task(task, task["reference_source"])
        self.assertNotIn("visible_sha256", good)
        self.assertNotIn("visible_digest", good)


if __name__ == "__main__":
    unittest.main()
