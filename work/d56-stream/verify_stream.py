#!/usr/bin/env python3
"""Streaming verifier for full-size HaloMesh conditional-vector evidence.

This checks only externally bound identities/lengths and complete recorded
conditional vectors under identical prefixes. It never issues a global PASS.
"""

from __future__ import annotations

import array
import json
import math
import struct
import sys

from stream_common import (
    InvalidEvidence,
    KNOWN_TAGS,
    MAGIC,
    MAX_ID_BYTES,
    SCHEMA_VERDICT,
    TAG_ALIGNED,
    TAG_HISTORY,
    TAG_PAIR,
    TAG_RECORD,
    TAG_SINGLE,
    TOLERANCE,
    load_manifest,
    new_history_hasher,
    prefix_key_iter,
)

CHUNK_VALUES = 8192
HISTORY_CHUNK_TOKENS = 8192

EXIT_CODES = {
    "CONDITIONAL_MATCH": 0,
    "MISMATCH": 1,
    "INVALID": 2,
    "INCOMPLETE": 3,
}

CHECKED = [
    "external_manifest_binds_history_identities_lengths_vocab_output_positions_arms_and_repeats",
    "length_framed_sha256_history_digests_verified_and_deduplicated_once",
    "canonical_order_of_histories_pairs_records_and_prefix_grouped_vectors",
    "prefix_hashes_derived_from_verified_history_and_completion_prefixes",
    "every_conditional_vector_element_streamed",
    "finite_nonpositive_logprobs_and_per_vector_normalization_within_1e-6",
    "aligned_max_abs_probability_difference_and_total_variation_within_1e-6",
]

UNASSESSED = [
    "emitted_token_greedy_or_sampled_selection_support",
    "sampling_controls_and_termination",
    "completion_token_identity_and_final_token_identity",
    "batch_traces_and_effective_backend_policy",
    "outer_expected_recipe_and_model_or_tokenizer_identity",
    "full_sampled_law_or_finite_sample_distribution_proof",
]

LIMITATIONS = [
    "streamed recorded-conditional diagnostic only; no global PASS or approval",
    "does not validate emitted-token selection support, sampling controls, termination, usage, traces, batch profiles, model/weights/tokenizer identity, or D53 outer recipe",
    "aligned comparisons require identical verified history and completion prefixes; unaligned suffix vectors are validated but not compared",
    "dense vector order is token-ID order; a simultaneous identical permutation in both arms is not detectable without per-element token IDs",
    "history and prefix binding relies on SHA-256 collision resistance and length framing; raw tokens, logprobs, and identities are never printed",
    "output length is fixed globally by the manifest; a different declared record length is invalid, not suffix divergence",
    "canonical manifest order is required; reordered evidence is rejected rather than buffered or sorted",
    "recorded complete conditional vectors do not prove a full sampling law or engine performance",
]


class TruncatedStream(Exception):
    pass


class _Reader:
    def __init__(self, handle):
        self.handle = handle

    def read_exact(self, size):
        if size == 0:
            return b""
        parts = []
        remaining = size
        while remaining:
            chunk = self.handle.read(remaining)
            if not chunk:
                raise TruncatedStream()
            if not isinstance(chunk, (bytes, bytearray)):
                raise InvalidEvidence("invalid_stream_type")
            chunk = bytes(chunk)
            parts.append(chunk)
            remaining -= len(chunk)
        if len(parts) == 1:
            return parts[0]
        return b"".join(parts)

    def has_more(self):
        chunk = self.handle.read(1)
        if not chunk:
            return False
        if not isinstance(chunk, (bytes, bytearray)):
            raise InvalidEvidence("invalid_stream_type")
        return True


class _CompensatedSum:
    __slots__ = ("total", "correction")

    def __init__(self):
        self.total = 0.0
        self.correction = 0.0

    def add(self, value):
        total = self.total + value
        if abs(self.total) >= abs(value):
            self.correction += (self.total - total) + value
        else:
            self.correction += (value - total) + self.total
        self.total = total

    def value(self):
        return self.total + self.correction


def _new_metrics():
    return {
        "histories_verified": 0,
        "distinct_history_digests": 0,
        "history_tokens_streamed": 0,
        "pairs_seen": 0,
        "records_seen": 0,
        "vectors_streamed": 0,
        "vector_elements_streamed": 0,
        "aligned_pairs_compared": 0,
        "unaligned_pairs_skipped": 0,
        "suffix_divergences": 0,
        "first_suffix_divergence": None,
        "mismatched_positions": 0,
        "first_mismatch": None,
        "max_abs_probability_difference": None,
        "max_total_variation_difference": None,
        "tolerance": TOLERANCE,
    }


def _build_verdict(status, invalid_reasons, mismatch_reasons, incomplete_reasons, metrics):
    invalid = sorted(invalid_reasons)
    mismatch = sorted(mismatch_reasons)
    incomplete = sorted(incomplete_reasons)
    return {
        "schema": SCHEMA_VERDICT,
        "status": status,
        "scope": "streamed_conditional_vectors_only",
        "global_verdict": "NOT_ISSUED",
        "outer_policy_evidence": "NOT_EVALUATED",
        "sampled_law_proof": "NOT_ASSESSED",
        "checked": list(CHECKED),
        "unassessed": list(UNASSESSED),
        "invalid_reasons": invalid,
        "mismatch_reasons": mismatch,
        "incomplete_reasons": incomplete,
        "reasons": sorted(set(invalid) | set(mismatch) | set(incomplete)),
        "metrics": metrics,
        "limitations": list(LIMITATIONS),
    }


def _error_verdict(reason):
    return _build_verdict("INVALID", {reason}, set(), set(), _new_metrics())


def _validate_single(reader, value_count):
    probability_sum = _CompensatedSum()
    remaining = value_count
    while remaining:
        take = min(remaining, CHUNK_VALUES)
        raw = reader.read_exact(take * 8)
        values = struct.unpack(f">{take}d", raw)
        for logprob in values:
            if not math.isfinite(logprob):
                raise InvalidEvidence("non_finite_number")
            if logprob > 0.0:
                raise InvalidEvidence("invalid_logprob_value")
            probability_sum.add(math.exp(logprob))
        remaining -= take
    if abs(probability_sum.value() - 1.0) > TOLERANCE:
        raise InvalidEvidence("invalid_logprob_distribution")


def _compare_aligned(reader, value_count):
    sum_left = _CompensatedSum()
    sum_right = _CompensatedSum()
    difference_sum = _CompensatedSum()
    local_max = 0.0
    remaining = value_count
    while remaining:
        take = min(remaining, CHUNK_VALUES)
        raw = reader.read_exact(take * 16)
        values = struct.unpack(f">{2 * take}d", raw)
        for offset in range(0, 2 * take, 2):
            left = values[offset]
            right = values[offset + 1]
            if not (math.isfinite(left) and math.isfinite(right)):
                raise InvalidEvidence("non_finite_number")
            if left > 0.0 or right > 0.0:
                raise InvalidEvidence("invalid_logprob_value")
            left_probability = math.exp(left)
            right_probability = math.exp(right)
            sum_left.add(left_probability)
            sum_right.add(right_probability)
            difference = abs(left_probability - right_probability)
            difference_sum.add(difference)
            if difference > local_max:
                local_max = difference
        remaining -= take
    if (
        abs(sum_left.value() - 1.0) > TOLERANCE
        or abs(sum_right.value() - 1.0) > TOLERANCE
    ):
        raise InvalidEvidence("invalid_logprob_distribution")
    return local_max, 0.5 * difference_sum.value()


def _wrong_tag(tag, expected, context):
    if tag == expected:
        return
    if tag not in KNOWN_TAGS:
        raise InvalidEvidence("invalid_event")
    if context == "history":
        raise InvalidEvidence("duplicate_or_reordered_history")
    if context == "pair":
        if tag == TAG_HISTORY:
            raise InvalidEvidence("duplicate_or_reordered_history")
        raise InvalidEvidence("duplicate_or_reordered_pair")
    if context == "record":
        raise InvalidEvidence("duplicate_or_reordered_record")
    if context in ("aligned", "single"):
        if tag in (TAG_ALIGNED, TAG_SINGLE):
            raise InvalidEvidence("prefix_group_mismatch")
        raise InvalidEvidence("duplicate_or_reordered_vector")
    raise InvalidEvidence("invalid_event")


def _read_tag(reader):
    return reader.read_exact(1)[0]


def _verify(manifest, handle):
    metrics = _new_metrics()
    invalid_reasons = set()
    mismatch_reasons = set()
    incomplete_reasons = set()
    verified_digests = set()
    reader = _Reader(handle)
    try:
        if array.array("I").itemsize != 4:
            raise InvalidEvidence("internal_error")
        magic = reader.read_exact(8)
        if magic != MAGIC:
            raise InvalidEvidence("invalid_magic")
        header = struct.unpack(">5I", reader.read_exact(20))
        expected_header = (
            manifest.vocab_size,
            manifest.output_positions,
            len(manifest.histories),
            manifest.repeats,
            len(manifest.arms),
        )
        if header != expected_header:
            raise InvalidEvidence("header_manifest_mismatch")

        for history_index, spec in enumerate(manifest.histories):
            tag = _read_tag(reader)
            _wrong_tag(tag, TAG_HISTORY, "history")
            (ordinal,) = struct.unpack(">I", reader.read_exact(4))
            if ordinal != history_index:
                raise InvalidEvidence("duplicate_or_reordered_history")
            (id_length,) = struct.unpack(">I", reader.read_exact(4))
            if not (1 <= id_length <= MAX_ID_BYTES):
                raise InvalidEvidence("history_identity_mismatch")
            id_bytes = reader.read_exact(id_length)
            if id_bytes != spec.id_bytes:
                raise InvalidEvidence("history_identity_mismatch")
            (token_count,) = struct.unpack(">Q", reader.read_exact(8))
            if token_count != spec.token_count:
                raise InvalidEvidence("history_length_mismatch")

            hasher = new_history_hasher(spec.id_bytes, spec.token_count)
            remaining = token_count
            while remaining:
                take = min(remaining, HISTORY_CHUNK_TOKENS)
                raw = reader.read_exact(take * 4)
                tokens = struct.unpack(f">{take}I", raw)
                if max(tokens) >= manifest.vocab_size:
                    raise InvalidEvidence("history_token_out_of_vocab")
                hasher.update(raw)
                metrics["history_tokens_streamed"] += take
                remaining -= take
            if hasher.hexdigest() != spec.history_sha256:
                raise InvalidEvidence("history_digest_mismatch")
            verified_digests.add(spec.history_sha256)
            metrics["histories_verified"] += 1

        for history_index, spec in enumerate(manifest.histories):
            for repeat in range(manifest.repeats):
                tag = _read_tag(reader)
                _wrong_tag(tag, TAG_PAIR, "pair")
                pair_history, pair_repeat = struct.unpack(">II", reader.read_exact(8))
                if pair_history != history_index or pair_repeat != repeat:
                    raise InvalidEvidence("duplicate_or_reordered_pair")
                metrics["pairs_seen"] += 1

                completions = []
                for arm in (0, 1):
                    tag = _read_tag(reader)
                    _wrong_tag(tag, TAG_RECORD, "record")
                    arm_ordinal, record_history, record_repeat, output_count = struct.unpack(
                        ">IIII", reader.read_exact(16)
                    )
                    if (
                        arm_ordinal != arm
                        or record_history != history_index
                        or record_repeat != repeat
                    ):
                        raise InvalidEvidence("duplicate_or_reordered_record")
                    if output_count != manifest.output_positions:
                        raise InvalidEvidence("record_length_mismatch")
                    completion = array.array("I")
                    remaining = output_count
                    while remaining:
                        take = min(remaining, HISTORY_CHUNK_TOKENS)
                        raw = reader.read_exact(take * 4)
                        tokens = struct.unpack(f">{take}I", raw)
                        if max(tokens) >= manifest.vocab_size:
                            raise InvalidEvidence("record_token_out_of_vocab")
                        completion.extend(tokens)
                        remaining -= take
                    completions.append(completion)
                    metrics["records_seen"] += 1

                divergence = None
                for token_index in range(manifest.output_positions):
                    if completions[0][token_index] != completions[1][token_index]:
                        divergence = token_index
                        break
                if divergence is not None:
                    metrics["suffix_divergences"] += 1
                    if metrics["first_suffix_divergence"] is None:
                        metrics["first_suffix_divergence"] = {
                            "history_index": history_index,
                            "repeat": repeat,
                            "token_index": divergence,
                        }

                left_keys = prefix_key_iter(spec.history_sha256, completions[0])
                right_keys = prefix_key_iter(spec.history_sha256, completions[1])
                for position in range(manifest.output_positions):
                    left_key = next(left_keys)
                    right_key = next(right_keys)
                    if left_key == right_key:
                        tag = _read_tag(reader)
                        _wrong_tag(tag, TAG_ALIGNED, "aligned")
                        (
                            vector_history,
                            vector_repeat,
                            vector_position,
                            value_count,
                        ) = struct.unpack(">IIII", reader.read_exact(16))
                        if (
                            vector_history != history_index
                            or vector_repeat != repeat
                            or vector_position != position
                        ):
                            raise InvalidEvidence("duplicate_or_reordered_vector")
                        if value_count != manifest.vocab_size:
                            raise InvalidEvidence("vector_length_mismatch")
                        local_max, total_variation = _compare_aligned(reader, value_count)
                        metrics["vectors_streamed"] += 2
                        metrics["vector_elements_streamed"] += 2 * value_count
                        metrics["aligned_pairs_compared"] += 1
                        if (
                            metrics["max_abs_probability_difference"] is None
                            or local_max > metrics["max_abs_probability_difference"]
                        ):
                            metrics["max_abs_probability_difference"] = local_max
                        if (
                            metrics["max_total_variation_difference"] is None
                            or total_variation
                            > metrics["max_total_variation_difference"]
                        ):
                            metrics["max_total_variation_difference"] = total_variation
                        if local_max > TOLERANCE or total_variation > TOLERANCE:
                            metrics["mismatched_positions"] += 1
                            mismatch_reasons.add("conditional_probability_mismatch")
                            if metrics["first_mismatch"] is None:
                                metrics["first_mismatch"] = {
                                    "history_index": history_index,
                                    "repeat": repeat,
                                    "position": position,
                                    "max_abs_probability_difference": local_max,
                                    "total_variation": total_variation,
                                }
                    else:
                        for arm in (0, 1):
                            tag = _read_tag(reader)
                            _wrong_tag(tag, TAG_SINGLE, "single")
                            (
                                arm_ordinal,
                                vector_history,
                                vector_repeat,
                                vector_position,
                                value_count,
                            ) = struct.unpack(">IIIII", reader.read_exact(20))
                            if (
                                arm_ordinal != arm
                                or vector_history != history_index
                                or vector_repeat != repeat
                                or vector_position != position
                            ):
                                raise InvalidEvidence("duplicate_or_reordered_vector")
                            if value_count != manifest.vocab_size:
                                raise InvalidEvidence("vector_length_mismatch")
                            _validate_single(reader, value_count)
                            metrics["vectors_streamed"] += 1
                            metrics["vector_elements_streamed"] += value_count
                        metrics["unaligned_pairs_skipped"] += 1

        metrics["distinct_history_digests"] = len(verified_digests)
        if reader.has_more():
            raise InvalidEvidence("unexpected_trailing_data")
        if metrics["unaligned_pairs_skipped"]:
            incomplete_reasons.add("unaligned_conditionals")
    except TruncatedStream:
        incomplete_reasons.add("unexpected_end")
    except InvalidEvidence as exc:
        invalid_reasons.add(exc.reason)
    except Exception:
        invalid_reasons.add("internal_error")

    metrics["distinct_history_digests"] = len(verified_digests)
    if invalid_reasons:
        status = "INVALID"
    elif mismatch_reasons:
        status = "MISMATCH"
    elif incomplete_reasons:
        status = "INCOMPLETE"
    else:
        status = "CONDITIONAL_MATCH"
    return _build_verdict(
        status, invalid_reasons, mismatch_reasons, incomplete_reasons, metrics
    )


def verify_stream(manifest, handle):
    return _verify(manifest, handle)


def verify_file(manifest_path, evidence_path):
    try:
        manifest = load_manifest(manifest_path)
    except InvalidEvidence as exc:
        return _error_verdict(exc.reason)
    handle = None
    try:
        if evidence_path == "-":
            handle = sys.stdin.buffer
        else:
            handle = open(evidence_path, "rb")
        return verify_stream(manifest, handle)
    except (OSError, InvalidEvidence) as exc:
        reason = exc.reason if isinstance(exc, InvalidEvidence) else "input_read_error"
        return _error_verdict(reason)
    finally:
        if handle is not None and handle is not sys.stdin.buffer:
            handle.close()


def verdict_json(verdict):
    return json.dumps(verdict, allow_nan=False, sort_keys=True, separators=(",", ":"))


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 2:
        verdict = _error_verdict("usage")
    else:
        try:
            verdict = verify_file(args[0], args[1])
        except Exception:
            verdict = _error_verdict("internal_error")
    try:
        print(verdict_json(verdict))
    except (TypeError, ValueError):
        verdict = _error_verdict("internal_error")
        print(verdict_json(verdict))
    return EXIT_CODES.get(verdict["status"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
