#!/usr/bin/env python3
"""F06 differential harness.

usage: differential.py <dir-with-replay_gate-and-tests> cases|cost

cases: emits one JSON line per deterministic case (status, reasons, metrics) so
       the published and the fixed gate can be compared line by line.
cost:  times verify() on one large-vocabulary min_p bundle.
"""
import json
import math
import random
import sys
import time

target = sys.argv[1]
mode = sys.argv[2]
sys.path.insert(0, target)
import test_replay_gate as T  # noqa: E402  (imports replay_gate from target)


def set_vector(ev, role, vector):
    for prompt_index in (0, 1):
        for repeat in (0, 1):
            obs = T.obs_for(ev, role, prompt_index, repeat)
            prompt = T.prompt_for(T.run_for(ev, role), prompt_index)
            obs["logprobs"] = {
                "complete": True,
                "vocab_size": len(vector),
                "history_token_ids": list(prompt["prompt_token_ids"])
                + list(obs["response"]["completion_token_ids"]),
                "positions": [
                    {
                        "prefix_offset": len(prompt["prompt_token_ids"]),
                        "logprobs": list(vector),
                    }
                ],
            }


def build(vector, overrides, emitted, kind, right=None):
    ev = T.base_evidence(
        kind=kind,
        vocab_size=len(vector),
        prompt_token_sequences=([0, 1], [1, 0, 1]),
        completion_ids=[emitted],
        sampling_controls=dict(overrides),
    )
    set_vector(ev, "baseline", vector)
    set_vector(ev, "candidate", vector if right is None else right)
    return ev


def cases():
    rng = random.Random(20251230)
    for index in range(400):
        vocab = rng.randint(2, 12)
        probs = [rng.random() for _ in range(vocab)]
        total = math.fsum(probs)
        probs = [value / total for value in probs]
        vector = [math.log(value) for value in probs]
        if rng.random() < 0.35:
            i = rng.randrange(vocab)
            j = rng.randrange(vocab)
            vector[j] = vector[i]
        overrides = {}
        if rng.random() < 0.5:
            overrides["top_k"] = rng.randint(1, vocab)
        if rng.random() < 0.5:
            overrides["top_p"] = rng.choice([0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
        if rng.random() < 0.5:
            overrides["min_p"] = rng.choice([0.01, 0.1, 0.25, 0.5, 0.9])
        emitted = rng.randrange(vocab)
        kind = "deterministic" if rng.random() < 0.3 else "sampled_diagnostic"
        right = None
        if rng.random() < 0.5:
            bump = rng.choice([1e-9, 1e-7, 1e-6, 1e-5])
            right = list(vector)
            right[0] = right[0] + bump
        try:
            verdict = T.verify(build(vector, overrides, emitted, kind, right))
        except Exception as exc:  # keep the harness comparable across versions
            print(json.dumps({"case": index, "error": type(exc).__name__}))
            continue
        check = verdict.get("conditional_check") or {}
        print(
            json.dumps(
                {
                    "case": index,
                    "kind": kind,
                    "vocab": vocab,
                    "emitted": emitted,
                    "overrides": overrides,
                    "status": verdict["status"],
                    "reasons": verdict["reasons"],
                    "max_tv": check.get("max_total_variation_difference"),
                    "max_eff_tv": check.get("max_effective_total_variation_difference"),
                    "max_abs": check.get("max_abs_probability_difference"),
                },
                sort_keys=True,
            )
        )


def cost():
    vocab = 200_000
    probs = [1.0 / vocab] * vocab
    probs[0] = 0.5
    total = math.fsum(probs)
    vector = [math.log(value / total) for value in probs]
    ev = build(vector, {"min_p": 0.1}, 0, "sampled_diagnostic")
    started = time.perf_counter()
    verdict = T.verify(ev)
    elapsed = time.perf_counter() - started
    print(json.dumps({"vocab": vocab, "status": verdict["status"],
                      "seconds": round(elapsed, 4)}))


if mode == "cases":
    cases()
else:
    cost()