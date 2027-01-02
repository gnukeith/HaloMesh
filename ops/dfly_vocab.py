"""Build a sorted list of draft head rows from train completions only."""

import argparse
import json
import os
import struct
from collections import Counter
from pathlib import Path

from shard_model import split32

VOCAB = 129280
PINNED = (0, 1, 2)  # BOS, EOS, PAD


def count_tokens(train, tokenizer):
    counts = Counter()
    rendered = 0
    if tokenizer:
        # Older trace rows omitted the IDs. Use the same DSML renderer as training.
        from data.verify_tokenizer_parity import (
            encode_no_specials, load_hf_tokenizer, render_completion, render_prompt,
        )
        tok = load_hf_tokenizer(tokenizer)
    with train.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("split") != "train":
                raise ValueError(f"line {line_no} is outside the train split")
            ids = row.get("completion_token_ids")
            if ids is None and tokenizer:
                think = row.get("reasoning_content") or ""
                # Match build_capture_batch.py, including its zero-budget default.
                budget = int((row.get("request_config") or {}).get("reasoning_effort_budget") or 100)
                _, opens = render_prompt(row["messages"], row.get("tools") or [],
                                         thinking=bool(think), budget=budget)
                text = render_completion(think, row.get("content") or "", row.get("tool_calls") or [],
                                         opens, include_eos=True)
                ids = encode_no_specials(tok, text)
                rendered += 1
            if not isinstance(ids, list) or not ids or any(
                    type(t) is not int or not 0 <= t < VOCAB for t in ids):
                raise ValueError(f"missing or invalid completion IDs on line {line_no}")
            counts.update(ids)
    return counts, rendered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=32768)
    parser.add_argument("--tokenizer", type=Path, help="render legacy rows with the training project's data package")
    args = parser.parse_args()
    if not len(PINNED) < args.size < VOCAB:
        parser.error("invalid shortlist size")
    try:
        counts, rendered = count_tokens(args.train, args.tokenizer)
        ranked = sorted(counts.keys() - set(PINNED), key=lambda t: (-counts[t], t))
        ids = sorted([*PINNED, *ranked[:args.size - len(PINNED)]])
        if len(ids) != args.size:
            parser.error("too few distinct train tokens")
        start = 0
        for width in split32(VOCAB):
            if not any(start <= token < start + width for token in ids):
                parser.error("shortlist must include at least one token from each target shard")
            start += width
        covered = sum(counts[t] for t in ids)
        with open(args.output, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as out:
            out.write(struct.pack(f"<{len(ids)}I", *ids))
    except (ValueError, OSError, ImportError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"{len(ids)} draft rows, {covered}/{counts.total()} train tokens covered "
          f"({covered/counts.total():.4%}), {rendered} completions retokenized")


if __name__ == "__main__":
    main()
