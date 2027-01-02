#!/usr/bin/env python3
"""On-demand synthetic generator for the D56 streaming evidence protocol.

`--emit manifest` writes only the small external manifest. `--emit stream`
regenerates the same histories from the seed and writes binary evidence to
stdout for piping into verify_stream.py. No evidence file is required.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import struct
import sys

from stream_common import (
    InvalidEvidence,
    MAX_HISTORIES,
    MAX_OUTPUT_POSITIONS,
    MAX_REPEATS,
    MAX_TOKENS,
    MAX_VOCAB,
    MAGIC,
    SCHEMA_MANIFEST,
    TAG_ALIGNED,
    TAG_HISTORY,
    TAG_PAIR,
    TAG_RECORD,
    load_manifest,
    new_history_hasher,
    prefix_key_iter,
)

DEFAULT_SEED = 20_261_230
MASK64 = (1 << 64) - 1
CHUNK_TOKENS = 8192
CHUNK_VECTOR = 8192
HOT_LOGS = (math.log(0.5), math.log(0.25), math.log(0.125))


def _mix64(value):
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


def _initial_state(seed, history_index):
    state = _mix64((seed + (history_index + 1) * 0x9E3779B97F4A7C15) & MASK64)
    return state or 0x9E3779B97F4A7C15


def iter_history_chunks(seed, history_index, token_count, vocab_size):
    state = _initial_state(seed, history_index)
    remaining = token_count
    while remaining:
        take = min(remaining, CHUNK_TOKENS)
        values = [0] * take
        for index in range(take):
            state ^= state >> 12
            state ^= (state << 25) & MASK64
            state ^= state >> 27
            values[index] = (((state * 2685821657736338717) & MASK64) >> 16) % vocab_size
        encoded = array.array("I", values)
        if encoded.itemsize != 4:
            raise RuntimeError("platform unsigned int is not 32 bits")
        if sys.byteorder == "little":
            encoded.byteswap()
        yield encoded.tobytes()
        remaining -= take


def _completion_tokens(seed, history_index, repeat, positions, vocab_size):
    tokens = array.array("I")
    for position in range(positions):
        mixed = _mix64(
            (
                seed
                + (history_index + 1) * 0x9E3779B97F4A7C15
                + (repeat + 1) * 0xC2B2AE3D27D4EB4F
                + (position + 1) * 0x165667B19E3779F9
            )
            & MASK64
        )
        tokens.append(mixed % vocab_size)
    return tokens


def _write_aligned_vector(handle, prefix_digest, vocab_size):
    if vocab_size < 4:
        raise SystemExit(2)
    base = int.from_bytes(prefix_digest[:8], "big") % vocab_size
    hot = (
        (base, HOT_LOGS[0]),
        ((base + 1) % vocab_size, HOT_LOGS[1]),
        ((base + 2) % vocab_size, HOT_LOGS[2]),
    )
    rest_logprob = math.log(0.125 / (vocab_size - 3))
    for start in range(0, vocab_size, CHUNK_VECTOR):
        take = min(CHUNK_VECTOR, vocab_size - start)
        values = array.array("d", [rest_logprob, rest_logprob]) * take
        for hot_index, logprob in hot:
            if start <= hot_index < start + take:
                offset = 2 * (hot_index - start)
                values[offset] = logprob
                values[offset + 1] = logprob
        if sys.byteorder == "little":
            values.byteswap()
        handle.write(values.tobytes())


def generate_manifest(args):
    if not (1 <= args.histories <= MAX_HISTORIES):
        raise SystemExit(2)
    if not (1 <= args.tokens <= MAX_TOKENS):
        raise SystemExit(2)
    if not (4 <= args.vocab <= MAX_VOCAB):
        raise SystemExit(2)
    if not (1 <= args.positions <= MAX_OUTPUT_POSITIONS):
        raise SystemExit(2)
    if not (1 <= args.repeats <= MAX_REPEATS):
        raise SystemExit(2)
    if not (0 <= args.seed <= MASK64):
        raise SystemExit(2)

    histories = []
    seen_digests = set()
    for history_index in range(args.histories):
        history_id = f"hist-{history_index:03d}"
        id_bytes = history_id.encode("utf-8")
        hasher = new_history_hasher(id_bytes, args.tokens)
        for chunk in iter_history_chunks(args.seed, history_index, args.tokens, args.vocab):
            hasher.update(chunk)
        digest = hasher.hexdigest()
        if digest in seen_digests:
            raise SystemExit(3)
        seen_digests.add(digest)
        histories.append(
            {
                "history_id": history_id,
                "token_count": args.tokens,
                "history_sha256": digest,
            }
        )

    manifest = {
        "schema": SCHEMA_MANIFEST,
        "vocab_size": args.vocab,
        "output_positions": args.positions,
        "repeats": args.repeats,
        "arms": ["baseline", "candidate"],
        "histories": histories,
    }
    encoded = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        fd = os.open(args.manifest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
    except OSError:
        raise SystemExit(2)


def stream_evidence(args):
    try:
        manifest = load_manifest(args.manifest)
    except InvalidEvidence:
        raise SystemExit(2)
    if manifest.vocab_size < 4 or not (0 <= args.seed <= MASK64):
        raise SystemExit(2)

    out = sys.stdout.buffer
    out.write(
        struct.pack(
            ">8s5I",
            MAGIC,
            manifest.vocab_size,
            manifest.output_positions,
            len(manifest.histories),
            manifest.repeats,
            len(manifest.arms),
        )
    )
    for history_index, spec in enumerate(manifest.histories):
        out.write(
            struct.pack(">BII", TAG_HISTORY, history_index, len(spec.id_bytes))
            + spec.id_bytes
            + struct.pack(">Q", spec.token_count)
        )
        for chunk in iter_history_chunks(
            args.seed, history_index, spec.token_count, manifest.vocab_size
        ):
            out.write(chunk)

    for history_index, spec in enumerate(manifest.histories):
        for repeat in range(manifest.repeats):
            out.write(struct.pack(">BII", TAG_PAIR, history_index, repeat))
            completion = _completion_tokens(
                args.seed,
                history_index,
                repeat,
                manifest.output_positions,
                manifest.vocab_size,
            )
            completion_encoded = array.array("I", completion)
            if sys.byteorder == "little":
                completion_encoded.byteswap()
            completion_bytes = completion_encoded.tobytes()
            for arm in (0, 1):
                out.write(
                    struct.pack(
                        ">BIIII",
                        TAG_RECORD,
                        arm,
                        history_index,
                        repeat,
                        manifest.output_positions,
                    )
                )
                out.write(completion_bytes)
            for position, prefix_key in enumerate(
                prefix_key_iter(spec.history_sha256, completion)
            ):
                out.write(
                    struct.pack(
                        ">BIIII",
                        TAG_ALIGNED,
                        history_index,
                        repeat,
                        position,
                        manifest.vocab_size,
                    )
                )
                _write_aligned_vector(out, prefix_key, manifest.vocab_size)
    out.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--emit", choices=("manifest", "stream"), required=True)
    parser.add_argument("--histories", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=409_600)
    parser.add_argument("--vocab", type=int, default=129_280)
    parser.add_argument("--positions", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    try:
        if args.emit == "manifest":
            generate_manifest(args)
        else:
            stream_evidence(args)
    except BrokenPipeError:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
