import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class DraftVocabulary(unittest.TestCase):
    def build(self, records):
        with tempfile.TemporaryDirectory() as tmp:
            train, out = Path(tmp)/"train.jsonl", Path(tmp)/"ids.bin"
            train.write_text("".join(json.dumps(r) + "\n" for r in records))
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("dfly_vocab.py")),
                 str(train), str(out), "--size", "6"], capture_output=True, text=True, timeout=10)
            return result, out.read_bytes() if out.exists() else None

    def test_frequency_and_ties(self):
        r, ids = self.build([dict(split="train", completion_token_ids=[7, 50000, 90000, 8]),
                             dict(split="train", completion_token_ids=[90000, 50000])])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(ids, struct.pack("<6I", 0, 1, 2, 7, 50000, 90000))
        self.assertIn("5/6", r.stdout)

    def test_reject_invalid_corpus(self):
        for split, tokens in [("val", [3]), ("test", [5]), ("train", [True]), ("train", [-1]),
                              ("train", []), ("train", [129280]), ("train", [5]),
                              ("train", [6, 7, 86208]), ("train", [6, 43104, 86207])]:
            with self.subTest(split=split, tokens=tokens):
                r, ids = self.build([dict(split=split, completion_token_ids=tokens)])
                self.assertNotEqual(r.returncode, 0)
                self.assertIsNone(ids)
                self.assertIn("error:", r.stderr)


if __name__ == "__main__":
    unittest.main()
