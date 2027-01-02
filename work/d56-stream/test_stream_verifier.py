import hashlib
import io
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

from stream_common import (
    DOMAIN_HISTORY,
    DOMAIN_PREFIX,
    SCHEMA_MANIFEST,
    load_manifest,
    validate_manifest,
)
from verify_stream import verify_stream, verdict_json

MAGIC = b"HMSV1\x00\x00\x00"
TOL = 1e-6
TAG_H = 0x48
TAG_P = 0x50
TAG_R = 0x52
TAG_A = 0x41
TAG_S = 0x53
H_ID = "raw-hist-0-SENTINEL"
A0 = "raw-arm-0-SENTINEL"
A1 = "raw-arm-1-SENTINEL"


def framed_history_digest(history_id, tokens):
    idb = history_id.encode("utf-8")
    h = hashlib.sha256()
    h.update(DOMAIN_HISTORY)
    h.update(struct.pack(">I", len(idb)))
    h.update(idb)
    h.update(struct.pack(">Q", len(tokens)))
    if tokens:
        h.update(struct.pack(f">{len(tokens)}I", *tokens))
    return h.hexdigest()


def prefix_keys(history_digest_hex, completion_tokens):
    h = hashlib.sha256()
    h.update(DOMAIN_PREFIX)
    h.update(bytes.fromhex(history_digest_hex))
    keys = []
    for k, token in enumerate(completion_tokens):
        marker = h.copy()
        marker.update(struct.pack(">I", k))
        keys.append(marker.digest())
        h.update(struct.pack(">I", token))
    return keys


def logprobs_from_probs(probs):
    return [math.log(p) for p in probs]


def default_probs(vocab, hot):
    if vocab == 1:
        return [1.0]
    hot %= vocab
    rest = 0.6 / (vocab - 1)
    probs = [rest] * vocab
    probs[hot] = 0.4
    return probs


def build_fixture(
    *,
    histories=(("raw-hist-0-SENTINEL", (0, 1, 2, 3)), ("raw-hist-1-SENTINEL", (1, 2, 3, 0))),
    vocab=4,
    positions=2,
    repeats=2,
    arms=("raw-arm-0-SENTINEL", "raw-arm-1-SENTINEL"),
    completion_overrides=None,
    prob_overrides=None,
    logprob_overrides=None,
    history_ids_in_stream=None,
    history_counts_in_stream=None,
    record_output_counts=None,
):
    completion_overrides = completion_overrides or {}
    prob_overrides = prob_overrides or {}
    logprob_overrides = logprob_overrides or {}
    record_output_counts = record_output_counts or {}

    manifest = {
        "schema": SCHEMA_MANIFEST,
        "vocab_size": vocab,
        "output_positions": positions,
        "repeats": repeats,
        "arms": list(arms),
        "histories": [],
    }
    for history_id, tokens in histories:
        manifest["histories"].append(
            {
                "history_id": history_id,
                "token_count": len(tokens),
                "history_sha256": framed_history_digest(history_id, tokens),
            }
        )

    blocks = [("header", struct.pack(">8s5I", MAGIC, vocab, positions, len(histories), repeats, 2))]

    for h, (history_id, tokens) in enumerate(histories):
        declared_id = history_ids_in_stream[h] if history_ids_in_stream else history_id
        declared_count = (
            history_counts_in_stream[h] if history_counts_in_stream else len(tokens)
        )
        idb = declared_id.encode("utf-8")
        block = (
            struct.pack(">BII", TAG_H, h, len(idb))
            + idb
            + struct.pack(">Q", declared_count)
            + struct.pack(f">{len(tokens)}I", *tokens)
        )
        blocks.append((("history", h), block))

    for h, (_history_id, _tokens) in enumerate(histories):
        digest_hex = manifest["histories"][h]["history_sha256"]
        for repeat in range(repeats):
            blocks.append((("pair", h, repeat), struct.pack(">BII", TAG_P, h, repeat)))
            completions = []
            for arm in (0, 1):
                tokens = completion_overrides.get(
                    (h, repeat, arm),
                    [(h + 3 * repeat + k) % vocab for k in range(positions)],
                )
                if len(tokens) != positions:
                    raise ValueError("completion override length mismatch")
                completions.append(list(tokens))
                declared_count = record_output_counts.get((h, repeat, arm), positions)
                block = (
                    struct.pack(">BIIII", TAG_R, arm, h, repeat, declared_count)
                    + struct.pack(f">{positions}I", *tokens)
                )
                blocks.append((("record", h, repeat, arm), block))
            keys0 = prefix_keys(digest_hex, completions[0])
            keys1 = prefix_keys(digest_hex, completions[1])
            for k in range(positions):
                if keys0[k] == keys1[k]:
                    vectors = []
                    for arm in (0, 1):
                        key = (h, repeat, arm, k)
                        if key in logprob_overrides:
                            values = list(logprob_overrides[key])
                        elif key in prob_overrides:
                            values = logprobs_from_probs(prob_overrides[key])
                        else:
                            hot = (h * 3 + repeat * 5 + k * 7) % vocab
                            values = logprobs_from_probs(default_probs(vocab, hot))
                        if len(values) != vocab:
                            raise ValueError("vector override length mismatch")
                        vectors.append(values)
                    interleaved = []
                    for left, right in zip(vectors[0], vectors[1]):
                        interleaved.extend((left, right))
                    block = struct.pack(
                        ">BIIII", TAG_A, h, repeat, k, vocab
                    ) + struct.pack(f">{2 * vocab}d", *interleaved)
                    blocks.append((("vector_aligned", h, repeat, k), block))
                else:
                    for arm in (0, 1):
                        key = (h, repeat, arm, k)
                        if key in logprob_overrides:
                            values = list(logprob_overrides[key])
                        elif key in prob_overrides:
                            values = logprobs_from_probs(prob_overrides[key])
                        else:
                            hot = (h * 3 + repeat * 5 + k * 7 + arm * 11) % vocab
                            values = logprobs_from_probs(default_probs(vocab, hot))
                        if len(values) != vocab:
                            raise ValueError("vector override length mismatch")
                        block = struct.pack(
                            ">BIIIII", TAG_S, arm, h, repeat, k, vocab
                        ) + struct.pack(f">{vocab}d", *values)
                        blocks.append((("vector_single", h, repeat, k, arm), block))
    return manifest, blocks


def joined(blocks):
    return b"".join(block for _label, block in blocks)


def run(manifest, blocks):
    return verify_stream(validate_manifest(manifest), io.BytesIO(joined(blocks)))


def find(blocks, label):
    for index, (item_label, block) in enumerate(blocks):
        if item_label == label:
            return index, block
    raise AssertionError(f"missing block {label!r}")


def replace(blocks, label, block):
    index, _old = find(blocks, label)
    updated = list(blocks)
    updated[index] = (label, block)
    return updated


def drop(blocks, labels):
    return [(label, block) for label, block in blocks if label not in labels]


class CounterexampleTests(unittest.TestCase):
    def test_balanced_small_shifts_fail_total_variation_even_when_per_entry_passes(self):
        manifest, blocks = build_fixture(
            histories=(("raw-hist-0-SENTINEL", (0, 1, 2, 3)),),
            repeats=1,
            prob_overrides={
                (0, 0, 0, 0): [0.25, 0.25, 0.25, 0.25],
                (0, 0, 1, 0): [0.2500008, 0.2499992, 0.2500008, 0.2499992],
            },
        )
        verdict = run(manifest, blocks)
        self.assertEqual(verdict["status"], "MISMATCH", verdict)
        self.assertIn("conditional_probability_mismatch", verdict["mismatch_reasons"])
        metrics = verdict["metrics"]
        self.assertLessEqual(metrics["max_abs_probability_difference"], TOL)
        self.assertGreater(metrics["max_total_variation_difference"], TOL)
        self.assertEqual(metrics["mismatched_positions"], 1)
        self.assertEqual(metrics["first_mismatch"]["position"], 0)

    def test_per_entry_mismatch_over_limit_fails(self):
        manifest, blocks = build_fixture(
            histories=(("raw-hist-0-SENTINEL", (0, 1, 2, 3)),),
            repeats=1,
            prob_overrides={
                (0, 0, 0, 0): [0.25, 0.25, 0.25, 0.25],
                (0, 0, 1, 0): [0.250002, 0.249998, 0.25, 0.25],
            },
        )
        verdict = run(manifest, blocks)
        self.assertEqual(verdict["status"], "MISMATCH", verdict)
        self.assertGreater(verdict["metrics"]["max_abs_probability_difference"], TOL)

    def test_normalization_failure_is_invalid(self):
        bad = logprobs_from_probs([0.2500025, 0.2500025, 0.25, 0.25])
        manifest, blocks = build_fixture(
            histories=(("raw-hist-0-SENTINEL", (0, 1, 2, 3)),),
            repeats=1,
            logprob_overrides={(0, 0, 0, 0): bad},
        )
        verdict = run(manifest, blocks)
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("invalid_logprob_distribution", verdict["invalid_reasons"])

    def test_positive_and_nonfinite_logprobs_are_invalid(self):
        for value, reason in ((0.1, "invalid_logprob_value"), (math.nan, "non_finite_number")):
            with self.subTest(reason=reason):
                manifest, blocks = build_fixture(
                    histories=(("raw-hist-0-SENTINEL", (0, 1, 2, 3)),),
                    repeats=1,
                    logprob_overrides={
                        (0, 0, 0, 0): [value, math.log(0.25), math.log(0.25), math.log(0.25)]
                    },
                )
                verdict = run(manifest, blocks)
                self.assertEqual(verdict["status"], "INVALID", verdict)
                self.assertIn(reason, verdict["invalid_reasons"])

    def test_missing_vector_is_detected(self):
        manifest, blocks = build_fixture()
        blocks = drop(blocks, {("vector_aligned", 0, 0, 0)})
        verdict = run(manifest, blocks)
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("duplicate_or_reordered_vector", verdict["invalid_reasons"])

    def test_missing_last_vector_is_incomplete(self):
        manifest, blocks = build_fixture()
        blocks = blocks[:-1]
        verdict = run(manifest, blocks)
        self.assertEqual(verdict["status"], "INCOMPLETE", verdict)
        self.assertIn("unexpected_end", verdict["incomplete_reasons"])

    def test_duplicate_vector_is_detected(self):
        manifest, blocks = build_fixture()
        index, vector = find(blocks, ("vector_aligned", 0, 0, 0))
        blocks = blocks[: index + 1] + [(("vector_aligned", 0, 0, 0), vector)] + blocks[index + 1 :]
        verdict = run(manifest, blocks)
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("duplicate_or_reordered_vector", verdict["invalid_reasons"])

    def test_missing_pair_record_and_history_are_detected(self):
        manifest, blocks = build_fixture()
        verdict = run(manifest, drop(blocks, {("pair", 0, 0)}))
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("duplicate_or_reordered_pair", verdict["invalid_reasons"])

        manifest, blocks = build_fixture()
        verdict = run(manifest, drop(blocks, {("record", 0, 0, 0)}))
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("duplicate_or_reordered_record", verdict["invalid_reasons"])

        manifest, blocks = build_fixture()
        verdict = run(manifest, drop(blocks, {("history", 0)}))
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("duplicate_or_reordered_history", verdict["invalid_reasons"])

    def test_reordered_vectors_are_detected(self):
        manifest, blocks = build_fixture()
        first, _ = find(blocks, ("vector_aligned", 0, 0, 0))
        second, _ = find(blocks, ("vector_aligned", 0, 0, 1))
        updated = list(blocks)
        updated[first], updated[second] = updated[second], updated[first]
        verdict = run(manifest, updated)
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("duplicate_or_reordered_vector", verdict["invalid_reasons"])

    def test_reordered_and_duplicated_history_blocks_are_detected(self):
        manifest, blocks = build_fixture()
        first, _ = find(blocks, ("history", 0))
        second, _ = find(blocks, ("history", 1))
        swapped = list(blocks)
        swapped[first], swapped[second] = swapped[second], swapped[first]
        verdict = run(manifest, swapped)
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("duplicate_or_reordered_history", verdict["invalid_reasons"])

        duplicate = blocks[: second + 1] + [(("history", 0), blocks[first][1])] + blocks[second + 1 :]
        verdict = run(manifest, duplicate)
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("duplicate_or_reordered_history", verdict["invalid_reasons"])

    def test_reordered_pairs_and_records_are_detected(self):
        manifest, blocks = build_fixture()
        pair0, _ = find(blocks, ("pair", 0, 0))
        pair1, _ = find(blocks, ("pair", 0, 1))
        swapped = list(blocks)
        swapped[pair0], swapped[pair1] = swapped[pair1], swapped[pair0]
        verdict = run(manifest, swapped)
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("duplicate_or_reordered_pair", verdict["invalid_reasons"])

        manifest, blocks = build_fixture()
        record0, _ = find(blocks, ("record", 0, 0, 0))
        record1, _ = find(blocks, ("record", 0, 0, 1))
        swapped = list(blocks)
        swapped[record0], swapped[record1] = swapped[record1], swapped[record0]
        verdict = run(manifest, swapped)
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("duplicate_or_reordered_record", verdict["invalid_reasons"])

    def test_prefix_group_swap_is_detected(self):
        manifest, blocks = build_fixture()
        _index, block = find(blocks, ("vector_aligned", 0, 0, 0))
        blocks = replace(blocks, ("vector_aligned", 0, 0, 0), bytes([TAG_S]) + block[1:])
        verdict = run(manifest, blocks)
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("prefix_group_mismatch", verdict["invalid_reasons"])

    def test_suffix_divergence_skips_only_unaligned_tail(self):
        divergent = {
            (0, 0, 1): [3, 2],
        }
        manifest, blocks = build_fixture(
            histories=(("raw-hist-0-SENTINEL", (0, 1, 2, 3)),),
            repeats=1,
            completion_overrides=divergent,
            prob_overrides={
                (0, 0, 0, 1): [0.25, 0.25, 0.25, 0.25],
                (0, 0, 1, 1): [0.7, 0.1, 0.1, 0.1],
            },
        )
        verdict = run(manifest, blocks)
        self.assertEqual(verdict["status"], "INCOMPLETE", verdict)
        self.assertIn("unaligned_conditionals", verdict["incomplete_reasons"])
        metrics = verdict["metrics"]
        self.assertEqual(metrics["aligned_pairs_compared"], 1)
        self.assertEqual(metrics["unaligned_pairs_skipped"], 1)
        self.assertEqual(metrics["mismatched_positions"], 0)
        self.assertEqual(metrics["suffix_divergences"], 1)
        self.assertEqual(metrics["first_suffix_divergence"]["token_index"], 0)

    def test_last_token_divergence_leaves_all_conditionals_aligned(self):
        manifest, blocks = build_fixture(
            histories=(("raw-hist-0-SENTINEL", (0, 1, 2, 3)),),
            repeats=1,
            completion_overrides={(0, 0, 1): [0, 3]},
        )
        verdict = run(manifest, blocks)
        self.assertEqual(verdict["status"], "CONDITIONAL_MATCH", verdict)
        metrics = verdict["metrics"]
        self.assertEqual(metrics["aligned_pairs_compared"], 2)
        self.assertEqual(metrics["unaligned_pairs_skipped"], 0)
        self.assertEqual(metrics["suffix_divergences"], 1)
        self.assertEqual(metrics["first_suffix_divergence"]["token_index"], 1)

    def test_observed_mismatch_survives_unaligned_tail(self):
        manifest, blocks = build_fixture(
            histories=(("raw-hist-0-SENTINEL", (0, 1, 2, 3)),),
            repeats=1,
            completion_overrides={(0, 0, 1): [3, 2]},
            prob_overrides={
                (0, 0, 0, 0): [0.25, 0.25, 0.25, 0.25],
                (0, 0, 1, 0): [0.9, 0.1 * 1 / 3, 0.1 * 1 / 3, 0.1 * 1 / 3],
            },
        )
        verdict = run(manifest, blocks)
        self.assertEqual(verdict["status"], "MISMATCH", verdict)
        self.assertIn("conditional_probability_mismatch", verdict["mismatch_reasons"])
        self.assertIn("unaligned_conditionals", verdict["incomplete_reasons"])

    def test_observed_mismatch_survives_truncated_tail(self):
        manifest, blocks = build_fixture(
            repeats=2,
            prob_overrides={
                (0, 0, 0, 0): [0.25, 0.25, 0.25, 0.25],
                (0, 0, 1, 0): [0.7, 0.1, 0.1, 0.1],
            },
        )
        stream = joined(blocks[:-1])
        verdict = verify_stream(validate_manifest(manifest), io.BytesIO(stream))
        self.assertEqual(verdict["status"], "MISMATCH", verdict)
        self.assertIn("conditional_probability_mismatch", verdict["mismatch_reasons"])
        self.assertIn("unexpected_end", verdict["incomplete_reasons"])

    def test_truncated_stream_and_trailing_data(self):
        manifest, blocks = build_fixture()
        raw = joined(blocks)
        for cut in (1, 7, len(raw) - 1):
            with self.subTest(cut=cut):
                verdict = verify_stream(validate_manifest(manifest), io.BytesIO(raw[:cut]))
                self.assertIn(verdict["status"], ("INCOMPLETE", "INVALID"), verdict)
                self.assertNotEqual(verdict["status"], "CONDITIONAL_MATCH")
        verdict = verify_stream(validate_manifest(manifest), io.BytesIO(raw + b"\x00"))
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("unexpected_trailing_data", verdict["invalid_reasons"])

    def test_history_identity_length_digest_and_vocab_binding(self):
        manifest, blocks = build_fixture()
        index, block = find(blocks, ("history", 0))
        id_len = struct.unpack(">I", block[5:9])[0]
        first_id_byte = 9
        changed = bytearray(block)
        changed[first_id_byte] = ord("X") if changed[first_id_byte] != ord("X") else ord("Y")
        verdict = run(manifest, replace(blocks, ("history", 0), bytes(changed)))
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("history_identity_mismatch", verdict["invalid_reasons"])

        manifest, blocks = build_fixture(history_counts_in_stream=[4, 5])
        verdict = run(manifest, blocks)
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("history_length_mismatch", verdict["invalid_reasons"])

        manifest, blocks = build_fixture()
        index, block = find(blocks, ("history", 0))
        header_len = 1 + 4 + 4 + id_len + 8
        changed = bytearray(block)
        token_offset = header_len
        changed[token_offset : token_offset + 4] = struct.pack(">I", 3)
        verdict = run(manifest, replace(blocks, ("history", 0), bytes(changed)))
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("history_digest_mismatch", verdict["invalid_reasons"])

        manifest, blocks = build_fixture()
        index, block = find(blocks, ("history", 0))
        changed = bytearray(block)
        changed[token_offset : token_offset + 4] = struct.pack(">I", 4)
        verdict = run(manifest, replace(blocks, ("history", 0), bytes(changed)))
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("history_token_out_of_vocab", verdict["invalid_reasons"])

    def test_record_and_vector_length_binding(self):
        manifest, blocks = build_fixture(record_output_counts={(0, 0, 0): 3})
        verdict = run(manifest, blocks)
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("record_length_mismatch", verdict["invalid_reasons"])

        manifest, blocks = build_fixture()
        _index, block = find(blocks, ("vector_aligned", 0, 0, 0))
        changed = bytearray(block)
        changed[13:17] = struct.pack(">I", 5)
        verdict = run(manifest, replace(blocks, ("vector_aligned", 0, 0, 0), bytes(changed)))
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("vector_length_mismatch", verdict["invalid_reasons"])

    def test_header_binding_and_bad_magic(self):
        manifest, blocks = build_fixture()
        _index, header = find(blocks, "header")
        changed = bytearray(header)
        changed[8:12] = struct.pack(">I", 5)
        verdict = run(manifest, replace(blocks, "header", bytes(changed)))
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("header_manifest_mismatch", verdict["invalid_reasons"])

        manifest, blocks = build_fixture()
        _index, header = find(blocks, "header")
        verdict = run(manifest, replace(blocks, "header", b"BADMAGIC" + header[8:]))
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("invalid_magic", verdict["invalid_reasons"])

    def test_completion_token_out_of_vocab_is_invalid(self):
        manifest, blocks = build_fixture()
        _index, block = find(blocks, ("record", 0, 0, 0))
        changed = bytearray(block)
        changed[17:21] = struct.pack(">I", 4)
        verdict = run(manifest, replace(blocks, ("record", 0, 0, 0), bytes(changed)))
        self.assertEqual(verdict["status"], "INVALID", verdict)
        self.assertIn("record_token_out_of_vocab", verdict["invalid_reasons"])

    def test_manifest_rejects_duplicate_keys_unknown_fields_and_duplicate_histories(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "manifest.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(
                    '{"schema":"halomesh.stream.manifest.v1","vocab_size":4,'
                    '"vocab_size":4,"output_positions":2,"repeats":1,'
                    '"arms":["a","b"],"histories":[]}'
                )
            with self.assertRaises(Exception) as caught:
                load_manifest(path)
            self.assertEqual(getattr(caught.exception, "reason", None), "duplicate_json_key")

            duplicate = {
                "schema": SCHEMA_MANIFEST,
                "vocab_size": 4,
                "output_positions": 2,
                "repeats": 1,
                "arms": ["a", "b"],
                "histories": [
                    {
                        "history_id": "same-tokens-a",
                        "token_count": 2,
                        "history_sha256": framed_history_digest("same-tokens-a", (0, 1)),
                    },
                    {
                        "history_id": "same-tokens-b",
                        "token_count": 2,
                        "history_sha256": framed_history_digest("same-tokens-b", (0, 1)),
                    },
                ],
            }
            # Same token stream with distinct identities has distinct framed digests.
            self.assertNotEqual(
                duplicate["histories"][0]["history_sha256"],
                duplicate["histories"][1]["history_sha256"],
            )
            duplicate["histories"][1]["history_sha256"] = duplicate["histories"][0][
                "history_sha256"
            ]
            with self.assertRaises(Exception) as caught:
                validate_manifest(duplicate)
            self.assertEqual(getattr(caught.exception, "reason", None), "invalid_manifest")

            unknown = dict(duplicate)
            unknown["histories"] = list(duplicate["histories"])
            unknown["histories"][1] = dict(duplicate["histories"][1])
            unknown["histories"][1]["history_sha256"] = framed_history_digest(
                "same-tokens-b", (0, 1)
            )
            unknown["extra"] = 1
            with self.assertRaises(Exception) as caught:
                validate_manifest(unknown)
            self.assertEqual(getattr(caught.exception, "reason", None), "invalid_manifest")

    def test_verdict_is_scoped_redacted_and_never_global_pass(self):
        manifest, blocks = build_fixture()
        verdict = run(manifest, blocks)
        self.assertEqual(verdict["status"], "CONDITIONAL_MATCH", verdict)
        self.assertEqual(verdict["scope"], "streamed_conditional_vectors_only")
        self.assertEqual(verdict["global_verdict"], "NOT_ISSUED")
        self.assertEqual(verdict["outer_policy_evidence"], "NOT_EVALUATED")
        self.assertEqual(verdict["sampled_law_proof"], "NOT_ASSESSED")
        self.assertTrue(verdict["checked"])
        self.assertTrue(verdict["unassessed"])
        text = verdict_json(verdict)
        self.assertNotIn('"PASS"', text)
        for secret in (H_ID, A0, A1, "raw-hist-1-SENTINEL"):
            self.assertNotIn(secret, text)
        self.assertNotIn(str(HERE), text)
        self.assertNotIn(str(Path(tempfile.gettempdir())), text)

    def test_cli_exit_codes_and_redaction(self):
        verifier = HERE / "verify_stream.py"
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = os.path.join(tmp, "manifest.json")
            stream_path = os.path.join(tmp, "stream.bin")
            manifest, blocks = build_fixture()
            with open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle)
            with open(stream_path, "wb") as handle:
                handle.write(joined(blocks))
            proc = subprocess.run(
                [sys.executable, str(verifier), manifest_path, stream_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
            self.assertEqual(proc.stderr, b"")
            text = proc.stdout.decode("utf-8")
            verdict = json.loads(text)
            self.assertEqual(verdict["status"], "CONDITIONAL_MATCH")
            for secret in (manifest_path, stream_path, tmp, H_ID, A0, A1):
                self.assertNotIn(secret, text)

            usage = subprocess.run(
                [sys.executable, str(verifier)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=30,
            )
            self.assertEqual(usage.returncode, 2)
            self.assertEqual(usage.stderr, b"")
            self.assertEqual(json.loads(usage.stdout)["invalid_reasons"], ["usage"])

            mismatch_manifest, mismatch_blocks = build_fixture(
                histories=((H_ID, (0, 1, 2, 3)),),
                repeats=1,
                prob_overrides={
                    (0, 0, 0, 0): [0.25, 0.25, 0.25, 0.25],
                    (0, 0, 1, 0): [0.7, 0.1, 0.1, 0.1],
                },
            )
            with open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump(mismatch_manifest, handle)
            with open(stream_path, "wb") as handle:
                handle.write(joined(mismatch_blocks))
            mismatch = subprocess.run(
                [sys.executable, str(verifier), manifest_path, stream_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=30,
            )
            self.assertEqual(mismatch.returncode, 1)
            self.assertEqual(json.loads(mismatch.stdout)["status"], "MISMATCH")

            with open(stream_path, "wb") as handle:
                handle.write(b"")
            incomplete = subprocess.run(
                [sys.executable, str(verifier), manifest_path, stream_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=30,
            )
            self.assertEqual(incomplete.returncode, 3)
            self.assertEqual(json.loads(incomplete.stdout)["status"], "INCOMPLETE")

    def test_full_scale_generator_pipe(self):
        generator = HERE / "generate_stream.py"
        verifier = HERE / "verify_stream.py"
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = os.path.join(tmp, "manifest.json")
            manifest_run = subprocess.run(
                [
                    sys.executable,
                    str(generator),
                    "--manifest",
                    manifest_path,
                    "--emit",
                    "manifest",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=120,
            )
            self.assertEqual(manifest_run.returncode, 0, manifest_run.stderr.decode("utf-8", "replace"))
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            self.assertEqual(manifest["vocab_size"], 129280)
            self.assertEqual(manifest["output_positions"], 2)
            self.assertEqual(manifest["repeats"], 2)
            self.assertEqual(len(manifest["arms"]), 2)
            self.assertEqual(len(manifest["histories"]), 8)
            self.assertEqual(len({item["history_sha256"] for item in manifest["histories"]}), 8)
            self.assertTrue(all(item["token_count"] == 409600 for item in manifest["histories"]))

            stream_proc = subprocess.Popen(
                [
                    sys.executable,
                    str(generator),
                    "--manifest",
                    manifest_path,
                    "--emit",
                    "stream",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            verify_run = subprocess.run(
                [sys.executable, str(verifier), manifest_path, "-"],
                stdin=stream_proc.stdout,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=180,
            )
            stream_proc.stdout.close()
            gen_err = stream_proc.stderr.read()
            stream_proc.stderr.close()
            stream_proc.wait(timeout=30)
            self.assertEqual(stream_proc.returncode, 0, gen_err.decode("utf-8", "replace"))
            self.assertEqual(gen_err, b"")
            self.assertEqual(
                verify_run.returncode,
                0,
                verify_run.stderr.decode("utf-8", "replace") + verify_run.stdout.decode("utf-8", "replace"),
            )
            self.assertEqual(verify_run.stderr, b"")
            verdict = json.loads(verify_run.stdout)
            self.assertEqual(verdict["status"], "CONDITIONAL_MATCH", verdict)
            self.assertEqual(verdict["global_verdict"], "NOT_ISSUED")
            metrics = verdict["metrics"]
            self.assertEqual(metrics["histories_verified"], 8)
            self.assertEqual(metrics["distinct_history_digests"], 8)
            self.assertEqual(metrics["history_tokens_streamed"], 3276800)
            self.assertEqual(metrics["pairs_seen"], 16)
            self.assertEqual(metrics["records_seen"], 32)
            self.assertEqual(metrics["vectors_streamed"], 64)
            self.assertEqual(metrics["vector_elements_streamed"], 8273920)
            self.assertEqual(metrics["aligned_pairs_compared"], 32)
            self.assertEqual(metrics["unaligned_pairs_skipped"], 0)
            self.assertEqual(metrics["suffix_divergences"], 0)
            self.assertNotIn("hist-000", verify_run.stdout.decode("utf-8"))
            self.assertNotIn("baseline", verify_run.stdout.decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
