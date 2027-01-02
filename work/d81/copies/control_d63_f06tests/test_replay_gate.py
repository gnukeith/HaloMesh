#!/usr/bin/env python3
import copy
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_gate


RAW = {
    "run_b": "raw-run-baseline-SENTINEL",
    "run_c": "raw-run-candidate-SENTINEL",
    "model": "raw-model-SENTINEL",
    "tokenizer": "raw-tokenizer-SENTINEL",
    "scheduler": "raw-scheduler-SENTINEL",
}
WEIGHTS = "a" * 64
TOKENIZER_SHA = "b" * 64
BUILD_SHA = "c" * 64
COMPLETION = [910001, 910002, 910003]
SAMPLED_COMPLETION = [0, 1]


class Evidence(dict):
    pass


def _prompts(kind="deterministic"):
    if kind == "sampled_diagnostic":
        tokens = ([0, 1], [1, 0, 1])
    else:
        tokens = ([810001, 810002], [820001, 820002, 820003])
    return [
        {
            "prompt_id": "raw-prompt-0-SENTINEL",
            "history_id": "raw-history-0-SENTINEL",
            "prompt_token_ids": list(tokens[0]),
        },
        {
            "prompt_id": "raw-prompt-1-SENTINEL",
            "history_id": "raw-history-1-SENTINEL",
            "prompt_token_ids": list(tokens[1]),
        },
    ]


def _sampling(**overrides):
    out = {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "seed": None,
        "max_tokens": 3,
        "stop": [],
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }
    out.update(overrides)
    return out


def _model():
    return {"model_id": RAW["model"], "weights_sha256": WEIGHTS}


def _tokenizer(vocab_size=1_000_000):
    return {
        "tokenizer_id": RAW["tokenizer"],
        "tokenizer_sha256": TOKENIZER_SHA,
        "vocab_size": vocab_size,
    }


def _backend(spec_mode="off", **overrides):
    effective = {
        "spec_mode": spec_mode,
        "spec_max_drafts": 2 if spec_mode == "on" else 0,
        "mixed_batch": False,
        "suffix_max_k": 0,
        "batch_spec_adaptive": False,
        "hip_graphs": False,
        "tier1_fusions": False,
        "scheduler": RAW["scheduler"],
    }
    effective.update(overrides)
    return {"build_sha256": BUILD_SHA, "effective": effective}


def _usage(prompt_len, completion_len):
    return {
        "prompt_tokens": prompt_len,
        "completion_tokens": completion_len,
        "total_tokens": prompt_len + completion_len,
    }


def _logprobs(prompt_ids, completion_ids, p1_values, vocab_size=2, *, offset_delta=0):
    positions = []
    history = list(prompt_ids) + list(completion_ids)
    for index, p1 in enumerate(p1_values):
        p0 = 1.0 - p1
        if vocab_size == 2:
            vector = [math.log(p0), math.log(p1)]
        else:
            rest = max((1.0 - p1) / (vocab_size - 1), 1e-300)
            vector = [math.log(p1)] + [math.log(rest)] * (vocab_size - 1)
        positions.append(
            {
                "prefix_offset": len(prompt_ids) + index + offset_delta,
                "logprobs": vector,
            }
        )
    return {
        "complete": True,
        "vocab_size": vocab_size,
        "history_token_ids": history,
        "positions": positions,
    }


def _step_plan(completion_len, spec_mode):
    if spec_mode == "off":
        return [
            (k, k + 1, ["target_decode"], 0, 0, 0)
            for k in range(completion_len)
        ]
    chunks = []
    position = 0
    while position < completion_len:
        take = min(3, completion_len - position)
        accepted = take - 1
        drafts = accepted
        rejected = 0
        paths = ["target_decode"]
        if drafts > 0:
            paths.extend(["spec_draft", "spec_verify"])
        chunks.append(
            (position, position + take, paths, drafts, accepted, rejected)
        )
        position += take
    return chunks


def _sampling_controls(kind, overrides=None):
    controls = {
        "temperature": 0.0 if kind == "deterministic" else 0.7,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "stop": [],
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }
    if overrides:
        controls.update(overrides)
    return controls


def base_expected(
    kind="deterministic",
    repeats=2,
    intended=(),
    min_repeats=2,
    vocab_size=None,
    prompt_token_sequences=None,
    streams=(1, 1),
    spec_modes=("off", "off"),
    spec_max_drafts=None,
    effective_overrides=None,
    sampling_controls=None,
    completion_ids=None,
    request_policy_overrides=None,
):
    if vocab_size is None:
        vocab_size = 2 if kind == "sampled_diagnostic" else 1_000_000
    prompts = copy.deepcopy(_prompts(kind))
    if prompt_token_sequences is not None:
        for prompt, tokens in zip(prompts, prompt_token_sequences):
            prompt["prompt_token_ids"] = list(tokens)
    if completion_ids is None:
        completion_ids = SAMPLED_COMPLETION if kind == "sampled_diagnostic" else COMPLETION
    completion_ids = list(completion_ids)
    request_policy = {}
    for index, prompt in enumerate(prompts):
        policy = {
            "max_tokens": len(completion_ids),
            "output_length": len(completion_ids),
            "finish_reason": "length",
        }
        if request_policy_overrides and index in request_policy_overrides:
            policy.update(request_policy_overrides[index])
        request_policy[prompt["prompt_id"]] = policy
    effective = {}
    for role, spec_mode in (("baseline", spec_modes[0]), ("candidate", spec_modes[1])):
        overrides = {}
        if spec_max_drafts is not None:
            overrides["spec_max_drafts"] = spec_max_drafts
        if effective_overrides and role in effective_overrides:
            overrides.update(effective_overrides[role])
        effective[role] = _backend(spec_mode, **overrides)["effective"]
    return {
        "kind": kind,
        "intended_differences": list(intended),
        "min_repeats": min_repeats,
        "repeats": repeats,
        "vocab_size": vocab_size,
        "model": _model(),
        "tokenizer": {
            "tokenizer_id": RAW["tokenizer"],
            "tokenizer_sha256": TOKENIZER_SHA,
        },
        "builds": {"baseline": BUILD_SHA, "candidate": BUILD_SHA},
        "repeat_seeds": [
            None if kind == "deterministic" else 7000 + repeat
            for repeat in range(repeats)
        ],
        "prompts": prompts,
        "request_policy": request_policy,
        "stream_counts": {"baseline": streams[0], "candidate": streams[1]},
        "sampling_controls": _sampling_controls(kind, sampling_controls),
        "effective": effective,
    }


def base_evidence(
    kind="deterministic",
    streams=(1, 1),
    repeats=2,
    spec_modes=("off", "off"),
    intended=(),
    with_logprobs=True,
    min_repeats=2,
    vocab_size=None,
    prompt_token_sequences=None,
    spec_max_drafts=None,
    effective_overrides=None,
    sampling_controls=None,
    completion_ids=None,
    request_policy_overrides=None,
):
    if vocab_size is None:
        vocab_size = 2 if kind == "sampled_diagnostic" else 1_000_000
    if completion_ids is None:
        completion_ids = SAMPLED_COMPLETION if kind == "sampled_diagnostic" else COMPLETION
    completion_ids = list(completion_ids)
    recipe = {
        "kind": kind,
        "intended_differences": list(intended),
        "min_repeats": min_repeats,
    }
    expected_doc = base_expected(
        kind=kind,
        repeats=repeats,
        intended=intended,
        min_repeats=min_repeats,
        vocab_size=vocab_size,
        prompt_token_sequences=prompt_token_sequences,
        streams=streams,
        spec_modes=spec_modes,
        spec_max_drafts=spec_max_drafts,
        effective_overrides=effective_overrides,
        sampling_controls=sampling_controls,
        completion_ids=completion_ids,
        request_policy_overrides=request_policy_overrides,
    )
    runs = []
    observations = []
    traces = []
    template_prompts = copy.deepcopy(_prompts(kind))
    if prompt_token_sequences is not None:
        for prompt, tokens in zip(template_prompts, prompt_token_sequences):
            prompt["prompt_token_ids"] = list(tokens)
            if any(token >= vocab_size for token in tokens):
                raise ValueError("fixture prompt sequence exceeds vocab")

    for side_index, (role, stream_count, spec_mode) in enumerate(
        [("baseline", streams[0], spec_modes[0]), ("candidate", streams[1], spec_modes[1])]
    ):
        run_id = RAW["run_b"] if role == "baseline" else RAW["run_c"]
        prompts = copy.deepcopy(template_prompts)
        if stream_count > 1 and len(prompts) != stream_count:
            raise ValueError("fixture concurrent stream_count must equal prompt count")
        run = {
            "run_id": run_id,
            "role": role,
            "stream_count": stream_count,
            "repeats": repeats,
            "model": _model(),
            "tokenizer": _tokenizer(vocab_size),
            "backend": {
                "build_sha256": BUILD_SHA,
                "effective": copy.deepcopy(expected_doc["effective"][role]),
            },
            "prompts": prompts,
        }
        runs.append(run)

        entries = []
        for repeat in range(repeats):
            for prompt_index, prompt in enumerate(prompts):
                policy = expected_doc["request_policy"][prompt["prompt_id"]]
                finish_reason = policy["finish_reason"]
                sampling = {
                    **expected_doc["sampling_controls"],
                    "seed": None if kind == "deterministic" else 7000 + repeat,
                    "max_tokens": policy["max_tokens"],
                }
                request_id = f"raw-request-{side_index}-{repeat}-{prompt_index}-SENTINEL"
                session_id = f"raw-session-{side_index}-{repeat}-{prompt_index}-SENTINEL"
                slot = 0 if stream_count == 1 else prompt_index
                obs = {
                    "run_id": run_id,
                    "request_id": request_id,
                    "session_id": session_id,
                    "prompt_id": prompt["prompt_id"],
                    "history_id": prompt["history_id"],
                    "repeat": repeat,
                    "slot": slot,
                    "sampling": copy.deepcopy(sampling),
                    "response": {
                        "completion_token_ids": list(completion_ids),
                        "finish_reason": finish_reason,
                        "usage": _usage(len(prompt["prompt_token_ids"]), len(completion_ids)),
                        "complete": True,
                        "terminated": True,
                    },
                }
                if kind == "sampled_diagnostic" and with_logprobs:
                    obs["logprobs"] = _logprobs(
                        prompt["prompt_token_ids"],
                        completion_ids,
                        [0.3] * len(completion_ids),
                        vocab_size,
                    )
                observations.append(obs)
                entries.append(
                    {
                        "repeat": repeat,
                        "prompt_index": prompt_index,
                        "prompt": prompt,
                        "obs": obs,
                    }
                )

        chunks = _step_plan(len(completion_ids), spec_mode)
        chunk_count = len(chunks)
        step_indices = {}
        next_solo = 0
        for repeat in range(repeats):
            repeat_entries = [entry for entry in entries if entry["repeat"] == repeat]
            if stream_count == 1:
                for entry in repeat_entries:
                    step_indices[id(entry)] = list(range(next_solo, next_solo + chunk_count))
                    next_solo += chunk_count
            else:
                for entry in repeat_entries:
                    step_indices[id(entry)] = [repeat * chunk_count + k for k in range(chunk_count)]

        for entry in entries:
            repeat = entry["repeat"]
            prompt = entry["prompt"]
            obs = entry["obs"]
            if stream_count == 1:
                order = [obs["request_id"]]
                row = 0
            else:
                batch = [e["obs"] for e in entries if e["repeat"] == repeat]
                batch.sort(key=lambda o: o["slot"])
                order = [o["request_id"] for o in batch]
                row = order.index(obs["request_id"])
            steps = []
            for chunk_index, (start, end, paths, drafts, accepted, rejected) in enumerate(chunks):
                steps.append(
                    {
                        "step": step_indices[id(entry)][chunk_index],
                        "batch_size": len(order),
                        "batch_order": list(order),
                        "row": row,
                        "paths": list(paths),
                        "drafts": drafts,
                        "accepted": accepted,
                        "rejected": rejected,
                        "committed_start": start,
                        "committed_end": end,
                    }
                )
            traces.append(
                {
                    "run_id": run_id,
                    "request_id": obs["request_id"],
                    "session_id": obs["session_id"],
                    "prompt_token_ids": list(prompt["prompt_token_ids"]),
                    "completion_token_ids": list(obs["response"]["completion_token_ids"]),
                    "finish_reason": obs["response"]["finish_reason"],
                    "usage": copy.deepcopy(obs["response"]["usage"]),
                    "complete": True,
                    "terminated": True,
                    "steps": steps,
                }
            )

    ev = Evidence(
        {
            "schema": "halomesh.replay.evidence.v1",
            "recipe": recipe,
            "runs": runs,
            "observations": observations,
            "traces": traces,
        }
    )
    ev.expected = expected_doc
    return ev


def run_for(ev, role):
    return next(r for r in ev["runs"] if r["role"] == role)


def prompt_for(run, index):
    return run["prompts"][index]


def obs_for(ev, role, prompt_index=0, repeat=0):
    run = run_for(ev, role)
    pid = prompt_for(run, prompt_index)["prompt_id"]
    return next(
        o
        for o in ev["observations"]
        if o["run_id"] == run["run_id"] and o["prompt_id"] == pid and o["repeat"] == repeat
    )


def trace_for(ev, obs):
    return next(
        t
        for t in ev["traces"]
        if t["run_id"] == obs["run_id"]
        and t["request_id"] == obs["request_id"]
        and t["session_id"] == obs["session_id"]
    )


def verify(ev, expected=None):
    if expected is None:
        expected = getattr(ev, "expected", None)
    return replay_gate.verify_evidence(ev, expected)


def _resize_trace_steps(trace, completion_len):
    old_steps = trace["steps"]
    if not old_steps:
        return
    has_spec = any(
        step["drafts"] > 0 or "spec_draft" in step["paths"] for step in old_steps
    )
    chunks = _step_plan(completion_len, "on" if has_spec else "off")
    existing = [step["step"] for step in old_steps]
    if len(chunks) <= len(existing):
        indices = existing[: len(chunks)]
    else:
        indices = existing + [
            existing[-1] + 1 + index
            for index in range(len(chunks) - len(existing))
        ]
    template = old_steps[0]
    new_steps = []
    for index, (start, end, paths, drafts, accepted, rejected) in enumerate(chunks):
        step = copy.deepcopy(template)
        step.update(
            {
                "step": indices[index],
                "paths": list(paths),
                "drafts": drafts,
                "accepted": accepted,
                "rejected": rejected,
                "committed_start": start,
                "committed_end": end,
            }
        )
        new_steps.append(step)
    trace["steps"] = new_steps


def set_completion(ev, role, prompt_index, repeat, token_ids, finish_reason):
    obs = obs_for(ev, role, prompt_index, repeat)
    run = run_for(ev, role)
    prompt = prompt_for(run, prompt_index)
    trace = trace_for(ev, obs)
    obs["response"]["completion_token_ids"] = list(token_ids)
    obs["response"]["finish_reason"] = finish_reason
    obs["response"]["usage"] = _usage(
        len(prompt["prompt_token_ids"]), len(token_ids)
    )
    trace["completion_token_ids"] = list(token_ids)
    trace["finish_reason"] = finish_reason
    trace["usage"] = copy.deepcopy(obs["response"]["usage"])
    _resize_trace_steps(trace, len(token_ids))


def serialize_side(ev, role):
    run = run_for(ev, role)
    counter = 0
    for obs in [o for o in ev["observations"] if o["run_id"] == run["run_id"]]:
        trace = trace_for(ev, obs)
        new_steps = []
        for old_step in trace["steps"]:
            step = copy.deepcopy(old_step)
            step["step"] = counter
            step["batch_size"] = 1
            step["batch_order"] = [obs["request_id"]]
            step["row"] = 0
            new_steps.append(step)
            counter += 1
        trace["steps"] = new_steps


def reverse_side_order(ev, role, repeats=(0, 1)):
    run = run_for(ev, role)
    for obs in [o for o in ev["observations"] if o["run_id"] == run["run_id"]]:
        if obs["repeat"] not in repeats:
            continue
        trace = trace_for(ev, obs)
        for step in trace["steps"]:
            if step["batch_size"] > 1:
                step["batch_order"] = list(reversed(step["batch_order"]))
                step["row"] = step["batch_order"].index(obs["request_id"])


def set_observation(
    ev,
    role,
    prompt_index,
    repeat,
    completion_ids,
    p1_values,
    *,
    max_tokens=None,
    finish_reason="length",
    offset_delta=0,
):
    obs = obs_for(ev, role, prompt_index, repeat)
    run = run_for(ev, role)
    prompt = prompt_for(run, prompt_index)
    trace = trace_for(ev, obs)
    if max_tokens is not None:
        obs["sampling"]["max_tokens"] = max_tokens
    obs["response"]["completion_token_ids"] = list(completion_ids)
    obs["response"]["finish_reason"] = finish_reason
    obs["response"]["usage"] = _usage(
        len(prompt["prompt_token_ids"]), len(completion_ids)
    )
    trace["completion_token_ids"] = list(completion_ids)
    trace["finish_reason"] = finish_reason
    trace["usage"] = copy.deepcopy(obs["response"]["usage"])
    if p1_values is not None:
        obs["logprobs"] = _logprobs(
            prompt["prompt_token_ids"],
            completion_ids,
            p1_values,
            run["tokenizer"]["vocab_size"],
            offset_delta=offset_delta,
        )
    _resize_trace_steps(trace, len(completion_ids))


def make_target_only(ev, role):
    run = run_for(ev, role)
    for obs in [o for o in ev["observations"] if o["run_id"] == run["run_id"]]:
        trace = trace_for(ev, obs)
        if not trace["steps"]:
            continue
        old_steps = trace["steps"]
        template = old_steps[0]
        chunks = _step_plan(len(trace["completion_token_ids"]), "off")
        old_base = old_steps[0]["step"] * max(len(old_steps), 1)
        # preserve non-overlap blocks for old indices; multiply original step so
        # solo requests remain disjoint and concurrent requests stay aligned.
        base = template["step"] * len(chunks)
        new_steps = []
        for index, (start, end, paths, drafts, accepted, rejected) in enumerate(chunks):
            step = copy.deepcopy(template)
            step.update(
                {
                    "step": base + index,
                    "paths": list(paths),
                    "drafts": drafts,
                    "accepted": accepted,
                    "rejected": rejected,
                    "committed_start": start,
                    "committed_end": end,
                }
            )
            new_steps.append(step)
        trace["steps"] = new_steps


def run_cli_evidence(ev=None, *, raw_bytes=None, expected=None):
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "evidence.json")
        expected_path = os.path.join(directory, "expected.json")
        if raw_bytes is not None:
            with open(path, "wb") as handle:
                handle.write(raw_bytes)
        else:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(ev, handle)
        if expected is None:
            expected = getattr(ev, "expected", None) if ev is not None else None
        if expected is None:
            expected = base_expected()
        with open(expected_path, "w", encoding="utf-8") as handle:
            json.dump(expected, handle)
        out = io.StringIO()
        with redirect_stdout(out):
            rc = replay_gate.main([path, expected_path])
        text = out.getvalue()
        return rc, json.loads(text), text


class DeterministicGateTests(unittest.TestCase):
    def test_valid_solo_deterministic_passes(self):
        v = verify(base_evidence())
        self.assertEqual(v["status"], "PASS", v)
        self.assertEqual(v["reasons"], [])
        self.assertEqual(v["paired_observations"], 4)
        self.assertEqual(v["divergences"]["paired"]["count"], 0)
        self.assertIsNone(v["divergences"]["paired"]["earliest_token_difference"])
        self.assertIsNone(v["divergences"]["paired"]["earlier_termination"])
        self.assertIsNone(v["conditional_check"])

    def test_valid_concurrent_with_measured_batch_witness_passes(self):
        ev = base_evidence(
            streams=(1, 2),
            intended=("concurrency.stream_count",),
        )
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)
        self.assertEqual(v["measured"]["baseline_max_batch_size"], 1)
        self.assertEqual(v["measured"]["candidate_max_batch_size"], 2)
        self.assertEqual(v["measured"]["candidate_concurrent_witness_steps"], 6)

    def test_same_shape_repeat_divergence_fails(self):
        ev = base_evidence()
        set_completion(ev, "candidate", 0, 1, [910001, 919999, 910003], "length")
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("repeat_divergence", v["reasons"])
        self.assertEqual(
            v["divergences"]["candidate_repeats"]["earliest_token_difference"]["zero_based_index"],
            1,
        )

    def test_token_difference_index_reported_without_raw_ids(self):
        ev = base_evidence()
        set_completion(ev, "candidate", 0, 1, [910001, 919999, 910003], "length")
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        paired = v["divergences"]["paired"]
        self.assertEqual(paired["earliest_token_difference"]["zero_based_index"], 1)
        self.assertIsNone(paired["earlier_termination"])
        self.assertEqual(paired["count"], 1)

    def test_earlier_termination_reported_separately(self):
        ev = base_evidence()
        set_completion(ev, "candidate", 0, 1, [910001], "stop")
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        paired = v["divergences"]["paired"]
        self.assertIsNone(paired["earliest_token_difference"])
        et = paired["earlier_termination"]
        self.assertEqual(et["zero_based_index"], 1)
        self.assertEqual(et["shorter_side"], "candidate")
        self.assertEqual(et["baseline_length"], 3)
        self.assertEqual(et["candidate_length"], 1)
        self.assertGreaterEqual(paired["termination_mismatch_count"], 1)

    def test_cross_side_batch_profile_mismatch_is_inconclusive(self):
        ev = base_evidence(streams=(2, 2))
        for repeat in (0, 1):
            obs0 = obs_for(ev, "candidate", 0, repeat)
            obs1 = obs_for(ev, "candidate", 1, repeat)
            for obs, row in ((obs0, 1), (obs1, 0)):
                step = trace_for(ev, obs)["steps"][0]
                step["batch_order"] = [obs1["request_id"], obs0["request_id"]]
                step["row"] = row
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("batch_profile_mismatch", v["reasons"])

    def test_solo_mismatch_fails_when_repeats_stable(self):
        ev = base_evidence(
            streams=(1, 2),
            intended=("concurrency.stream_count",),
        )
        for repeat in (0, 1):
            set_completion(ev, "candidate", 0, repeat, [910001, 910002, 919999], "length")
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("paired_divergence", v["reasons"])
        self.assertNotIn("repeat_divergence", v["reasons"])
        self.assertEqual(
            v["divergences"]["paired"]["earliest_token_difference"]["zero_based_index"],
            2,
        )

    def test_single_repeat_is_inconclusive(self):
        ev = base_evidence(repeats=1)
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("insufficient_repeats", v["reasons"])

    def test_serialized_fake_concurrency_is_inconclusive(self):
        ev = base_evidence(
            streams=(1, 2),
            intended=("concurrency.stream_count",),
        )
        serialize_side(ev, "candidate")
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("missing_concurrent_batch_witness", v["reasons"])
        self.assertEqual(v["measured"]["candidate_max_batch_size"], 1)
        self.assertEqual(v["measured"]["candidate_concurrent_witness_steps"], 0)

    def test_missing_batch_member_step_is_inconclusive(self):
        ev = base_evidence(
            streams=(1, 2),
            intended=("concurrency.stream_count",),
        )
        trace_for(ev, obs_for(ev, "candidate", 1, 0))["steps"] = []
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("missing_batch_member_step", v["reasons"])

    def test_batch_order_conflict_is_invalid(self):
        ev = base_evidence(
            streams=(1, 2),
            intended=("concurrency.stream_count",),
        )
        obs0 = obs_for(ev, "candidate", 0, 0)
        obs1 = obs_for(ev, "candidate", 1, 0)
        trace_for(ev, obs1)["steps"][0]["batch_order"] = [
            obs1["request_id"],
            obs0["request_id"],
        ]
        trace_for(ev, obs1)["steps"][0]["row"] = 0
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("batch_order_conflict", v["reasons"])

    def test_batch_size_order_mismatch_is_invalid(self):
        ev = base_evidence()
        trace_for(ev, obs_for(ev, "baseline", 0, 0))["steps"][0]["batch_size"] = 2
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("batch_order_mismatch", v["reasons"])

    def test_batch_order_change_across_repeats_is_inconclusive(self):
        ev = base_evidence(
            streams=(1, 2),
            intended=("concurrency.stream_count",),
        )
        obs0 = obs_for(ev, "candidate", 0, 1)
        obs1 = obs_for(ev, "candidate", 1, 1)
        for obs, row in ((obs0, 1), (obs1, 0)):
            step = trace_for(ev, obs)["steps"][0]
            step["batch_order"] = [obs1["request_id"], obs0["request_id"]]
            step["row"] = row
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("unstable_step_profile", v["reasons"])

    def test_solo_shared_batch_measured_fails(self):
        ev = base_evidence()
        obs0 = obs_for(ev, "baseline", 0, 0)
        obs1 = obs_for(ev, "baseline", 1, 0)
        order = [obs0["request_id"], obs1["request_id"]]
        for obs, row in ((obs0, 0), (obs1, 1)):
            step = trace_for(ev, obs)["steps"][-1]
            step["step"] = 99
            step["batch_size"] = 2
            step["batch_order"] = list(order)
            step["row"] = row
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("solo_batch_mismatch", v["reasons"])

    def test_missing_coverage_is_inconclusive(self):
        ev = base_evidence()
        obs = obs_for(ev, "candidate", 1, 1)
        ev["observations"].remove(obs)
        ev["traces"].remove(trace_for(ev, obs))
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("incomplete_coverage", v["reasons"])

    def test_missing_trace_is_inconclusive(self):
        ev = base_evidence()
        obs = obs_for(ev, "candidate", 0, 0)
        ev["traces"].remove(trace_for(ev, obs))
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("trace_missing", v["reasons"])

    def test_trace_join_ambiguity_and_orphans_are_invalid(self):
        ev = base_evidence()
        trace = trace_for(ev, obs_for(ev, "baseline", 0, 0))
        ev["traces"].append(copy.deepcopy(trace))
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("duplicate_trace_key", v["reasons"])

        ev = base_evidence()
        trace = trace_for(ev, obs_for(ev, "baseline", 0, 0))
        trace["session_id"] = "raw-session-wrong-SENTINEL"
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("orphan_trace", v["reasons"])

    def test_duplicate_ids_are_invalid(self):
        ev = base_evidence()
        run = run_for(ev, "candidate")
        run["run_id"] = run_for(ev, "baseline")["run_id"]
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("duplicate_run", v["reasons"])

        ev = base_evidence()
        obs0 = obs_for(ev, "baseline", 0, 0)
        obs1 = obs_for(ev, "baseline", 1, 0)
        obs1["request_id"] = obs0["request_id"]
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("duplicate_request_id", v["reasons"])

        ev = base_evidence()
        obs0 = obs_for(ev, "baseline", 0, 0)
        obs1 = obs_for(ev, "baseline", 1, 0)
        obs1["session_id"] = obs0["session_id"]
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("duplicate_session_id", v["reasons"])

    def test_missing_ids_and_text_only_records_rejected(self):
        ev = base_evidence()
        del obs_for(ev, "baseline", 0, 0)["prompt_id"]
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("missing_field", v["reasons"])

        ev = base_evidence()
        obs = obs_for(ev, "baseline", 0, 0)
        del obs["response"]["completion_token_ids"]
        obs["response"]["content"] = "text-only shadow record"
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("missing_field", v["reasons"])

        ev = base_evidence()
        obs = obs_for(ev, "baseline", 0, 0)
        obs["history_id"] = "raw-history-wrong-SENTINEL"
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("history_mismatch", v["reasons"])

        ev = base_evidence()
        trace = trace_for(ev, obs_for(ev, "baseline", 0, 0))
        trace["prompt_token_ids"] = [1, 2]
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("prompt_definition_mismatch", v["reasons"])

    def test_completion_usage_and_termination_agreement_rejected(self):
        mutations = []

        def usage_mismatch(ev):
            obs = obs_for(ev, "baseline", 0, 0)
            obs["response"]["usage"]["completion_tokens"] = 99

        mutations.append(("usage_mismatch", usage_mismatch))

        def empty_ids(ev):
            obs = obs_for(ev, "baseline", 0, 0)
            obs["response"]["completion_token_ids"] = []
            trace_for(ev, obs)["completion_token_ids"] = []

        mutations.append(("missing_completion_ids", empty_ids))

        def incomplete(ev):
            obs_for(ev, "baseline", 0, 0)["response"]["complete"] = False

        mutations.append(("incomplete_completion", incomplete))

        def unterminated(ev):
            trace_for(ev, obs_for(ev, "baseline", 0, 0))["terminated"] = False

        mutations.append(("unterminated_completion", unterminated))

        def finish_mismatch(ev):
            obs = obs_for(ev, "baseline", 0, 0)
            trace_for(ev, obs)["finish_reason"] = "stop"

        mutations.append(("termination_agreement_mismatch", finish_mismatch))

        def completion_mismatch(ev):
            obs = obs_for(ev, "baseline", 0, 0)
            trace_for(ev, obs)["completion_token_ids"] = [910001, 910002, 919999]

        mutations.append(("completion_id_mismatch", completion_mismatch))

        def trace_empty_ids(ev):
            obs = obs_for(ev, "baseline", 0, 0)
            trace_for(ev, obs)["completion_token_ids"] = []

        mutations.append(("missing_completion_ids", trace_empty_ids))

        def trace_usage_mismatch(ev):
            obs = obs_for(ev, "baseline", 0, 0)
            trace_for(ev, obs)["usage"] = _usage(2, 3)
            trace_for(ev, obs)["usage"]["completion_tokens"] = 4
            trace_for(ev, obs)["usage"]["total_tokens"] = 6

        mutations.append(("usage_mismatch", trace_usage_mismatch))

        def bad_length_reason(ev):
            obs = obs_for(ev, "baseline", 0, 0)
            obs["response"]["finish_reason"] = "length"
            trace_for(ev, obs)["finish_reason"] = "length"
            obs["sampling"]["max_tokens"] = 4

        mutations.append(("length_termination_mismatch", bad_length_reason))

        for reason, mutate in mutations:
            with self.subTest(reason=reason):
                ev = base_evidence()
                mutate(ev)
                v = verify(ev)
                self.assertEqual(v["status"], "INVALID", v)
                self.assertIn(reason, v["reasons"])

    def test_identity_prompt_and_sampling_mismatches_fail(self):
        cases = []

        def model_weights(ev):
            run_for(ev, "candidate")["model"]["weights_sha256"] = "d" * 64

        cases.append((model_weights, "identity_mismatch", "model.weights_sha256"))

        def model_id(ev):
            run_for(ev, "candidate")["model"]["model_id"] = "raw-other-model-SENTINEL"

        cases.append((model_id, "identity_mismatch", "model.model_id"))

        def tokenizer_sha(ev):
            run_for(ev, "candidate")["tokenizer"]["tokenizer_sha256"] = "e" * 64

        cases.append((tokenizer_sha, "identity_mismatch", "tokenizer.tokenizer_sha256"))

        for mutate, reason, field in cases:
            with self.subTest(field=field):
                ev = base_evidence()
                mutate(ev)
                v = verify(ev)
                self.assertEqual(v["status"], "FAIL", v)
                self.assertIn(reason, v["reasons"])
                self.assertIn(field, v["diff_fields"])

    def test_prompt_history_and_prompt_id_mismatches_fail(self):
        ev = base_evidence()
        run = run_for(ev, "candidate")
        old_history = prompt_for(run, 0)["history_id"]
        prompt_for(run, 0)["history_id"] = "raw-history-other-SENTINEL"
        for obs in ev["observations"]:
            if obs["run_id"] == run["run_id"] and obs["history_id"] == old_history:
                obs["history_id"] = "raw-history-other-SENTINEL"
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("prompt_identity_mismatch", v["reasons"])
        self.assertIn("prompts.history_id", v["diff_fields"])

        ev = base_evidence()
        run = run_for(ev, "candidate")
        old_pid = prompt_for(run, 0)["prompt_id"]
        new_pid = "raw-prompt-renamed-SENTINEL"
        prompt_for(run, 0)["prompt_id"] = new_pid
        for obs in ev["observations"]:
            if obs["run_id"] == run["run_id"] and obs["prompt_id"] == old_pid:
                obs["prompt_id"] = new_pid
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("prompt_identity_mismatch", v["reasons"])

        ev = base_evidence()
        run = run_for(ev, "candidate")
        prompt = prompt_for(run, 0)
        old_tokens = list(prompt["prompt_token_ids"])
        new_tokens = [old_tokens[0] + 7, old_tokens[1]]
        prompt["prompt_token_ids"] = new_tokens
        for obs in ev["observations"]:
            if obs["run_id"] == run["run_id"] and obs["prompt_id"] == prompt["prompt_id"]:
                trace = trace_for(ev, obs)
                trace["prompt_token_ids"] = list(new_tokens)
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("prompt_identity_mismatch", v["reasons"])
        self.assertIn("prompts.prompt_token_ids", v["diff_fields"])

    def test_repeat_count_mismatch_fails(self):
        ev = base_evidence()
        run_for(ev, "candidate")["repeats"] = 3
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("unintended_difference", v["reasons"])
        self.assertIn("repeats", v["diff_fields"])

    def test_sampling_control_mismatch_fails(self):
        ev = base_evidence()
        obs = obs_for(ev, "candidate", 0, 0)
        obs["sampling"]["top_p"] = 0.9
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("sampling_mismatch", v["reasons"])
        self.assertIn("sampling.top_p", v["diff_fields"])

    def test_intended_backend_differences_are_exact(self):
        ev = base_evidence()
        run_for(ev, "candidate")["backend"]["build_sha256"] = "f" * 64
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("unintended_difference", v["reasons"])
        self.assertIn("backend.build_sha256", v["diff_fields"])

        ev = base_evidence(intended=("backend.build_sha256",))
        run_for(ev, "candidate")["backend"]["build_sha256"] = "f" * 64
        ev.expected["builds"]["candidate"] = "f" * 64
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)

        ev = base_evidence(intended=("backend.build_sha256",))
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("unrealized_intended_difference", v["reasons"])

        ev = base_evidence(
            intended=("backend.effective.hip_graphs",),
            effective_overrides={"candidate": {"hip_graphs": True}},
        )
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)

    def test_protected_or_unknown_intended_paths_invalid(self):
        for path in ("model.weights_sha256", "sampling.temperature", "backend.effective.nope"):
            with self.subTest(path=path):
                ev = base_evidence(intended=(path,))
                v = verify(ev)
                self.assertEqual(v["status"], "INVALID", v)
                self.assertIn("intended_difference_invalid", v["reasons"])

    def test_spec_mode_path_witness_and_rollback(self):
        intended = ("backend.effective.spec_mode", "backend.effective.spec_max_drafts")
        ev = base_evidence(spec_modes=("off", "on"), intended=intended)
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)
        self.assertTrue(v["measured"]["spec_paths_verified"])

        ev = base_evidence(spec_modes=("off", "on"), intended=intended)
        make_target_only(ev, "candidate")
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("missing_spec_path_witness", v["reasons"])

        ev = base_evidence()
        trace = trace_for(ev, obs_for(ev, "candidate", 0, 0))
        trace["steps"] = [trace["steps"][0]]
        step = trace["steps"][0]
        step["paths"] = ["target_decode", "spec_draft", "spec_verify"]
        step["drafts"] = 2
        step["accepted"] = 2
        step["rejected"] = 0
        step["committed_start"] = 0
        step["committed_end"] = 3
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("spec_path_mode_mismatch", v["reasons"])

        ev = base_evidence(spec_modes=("off", "on"), intended=intended)
        step = trace_for(ev, obs_for(ev, "candidate", 0, 0))["steps"][0]
        step["accepted"] = 1
        step["rejected"] = 1
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("spec_path_count_mismatch", v["reasons"])

        ev = base_evidence(
            spec_modes=("off", "on"),
            intended=intended,
            effective_overrides={"candidate": {"spec_max_drafts": 3}},
        )
        for obs in [o for o in ev["observations"] if o["run_id"] == RAW["run_c"]]:
            step = trace_for(ev, obs)["steps"][0]
            step["drafts"] = 3
            step["accepted"] = 2
            step["rejected"] = 1
            step["paths"] = ["target_decode", "spec_draft", "spec_verify", "spec_rollback"]
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)


class SampledDiagnosticTests(unittest.TestCase):
    def test_valid_aligned_complete_conditionals_passes(self):
        ev = base_evidence(kind="sampled_diagnostic")
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)
        self.assertEqual(v["reasons"], [])
        self.assertEqual(v["paired_observations"], 4)
        cc = v["conditional_check"]
        self.assertEqual(cc["paired_records"], 4)
        self.assertEqual(cc["aligned_positions"], 8)
        self.assertEqual(cc["mismatched_positions"], 0)
        self.assertEqual(cc["unaligned_pairs"], 0)
        self.assertLessEqual(cc["max_abs_probability_difference"], 1e-12)
        self.assertEqual(cc["tolerance"], 1e-6)
        self.assertIn("no finite-sample distribution claim", cc["note"])
        for forbidden in ("p_value", "chi_square", "ks", "permutation"):
            self.assertNotIn(forbidden, cc)
        for forbidden in ("diagnosis", "root_cause", "fixed_batch"):
            self.assertNotIn(forbidden, v)

    def test_missing_logprobs_in_sampled_mode_is_inconclusive(self):
        ev = base_evidence(kind="sampled_diagnostic")
        del obs_for(ev, "candidate", 0, 0)["logprobs"]
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("missing_complete_logprobs", v["reasons"])

    def test_nan_and_inf_logprobs_rejected_quickly(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad):
                ev = base_evidence(kind="sampled_diagnostic")
                obs_for(ev, "candidate", 0, 0)["logprobs"]["positions"][0][
                    "logprobs"
                ][0] = bad
                started = time.monotonic()
                v = verify(ev)
                elapsed = time.monotonic() - started
                self.assertEqual(v["status"], "INVALID", v)
                self.assertIn("non_finite_number", v["reasons"])
                self.assertLess(elapsed, 1.0)

    def test_invalid_or_incomplete_logprobs_rejected(self):
        cases = []

        def missing_candidate(ev):
            obs_for(ev, "candidate", 0, 0)["logprobs"]["positions"][0][
                "logprobs"
            ].pop()

        cases.append((missing_candidate, "invalid_logprob_support"))

        def wrong_support_length(ev):
            obs_for(ev, "candidate", 0, 0)["logprobs"]["positions"][0][
                "logprobs"
            ].append(-50.0)

        cases.append((wrong_support_length, "invalid_logprob_support"))

        def positive(ev):
            obs_for(ev, "candidate", 0, 0)["logprobs"]["positions"][0][
                "logprobs"
            ][0] = 0.1

        cases.append((positive, "invalid_logprob_value"))

        def bad_sum(ev):
            vec = obs_for(ev, "candidate", 0, 0)["logprobs"]["positions"][0][
                "logprobs"
            ]
            vec[0] = -10.0
            vec[1] = -10.0

        cases.append((bad_sum, "invalid_logprob_distribution"))

        def bad_history(ev):
            obs_for(ev, "candidate", 0, 0)["logprobs"][
                "history_token_ids"
            ].append(999999)

        cases.append((bad_history, "invalid_logprob_prefix"))

        def bad_offset(ev):
            obs_for(ev, "candidate", 0, 0)["logprobs"]["positions"][0][
                "prefix_offset"
            ] += 1

        cases.append((bad_offset, "invalid_logprob_offset"))

        def short_positions(ev):
            obs_for(ev, "candidate", 0, 0)["logprobs"]["positions"].pop()

        cases.append((short_positions, "incomplete_logprobs"))

        def incomplete_flag(ev):
            obs_for(ev, "candidate", 0, 0)["logprobs"]["complete"] = False

        cases.append((incomplete_flag, "incomplete_logprobs"))

        def wrong_vocab(ev):
            obs_for(ev, "candidate", 0, 0)["logprobs"]["vocab_size"] = 3

        cases.append((wrong_vocab, "invalid_logprob_support"))

        for mutate, reason in cases:
            with self.subTest(reason=reason):
                ev = base_evidence(kind="sampled_diagnostic")
                mutate(ev)
                v = verify(ev)
                self.assertEqual(v["status"], "INVALID", v)
                self.assertIn(reason, v["reasons"])

    def test_invalid_logprobs_present_in_deterministic_rejected(self):
        ev = base_evidence()
        obs_for(ev, "baseline", 0, 0)["logprobs"] = {
            "complete": False,
            "vocab_size": 2,
            "history_token_ids": [810001, 810002, 910001, 910002, 910003],
            "positions": [],
        }
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("incomplete_logprobs", v["reasons"])

    def test_pooled_marginals_hide_opposite_conditionals_fails(self):
        ev = base_evidence(kind="sampled_diagnostic", completion_ids=[0])
        distributions = {
            ("baseline", 0): [0.1],
            ("baseline", 1): [0.9],
            ("candidate", 0): [0.9],
            ("candidate", 1): [0.1],
        }
        for role in ("baseline", "candidate"):
            for repeat in (0, 1):
                for prompt_index in (0, 1):
                    set_observation(
                        ev,
                        role,
                        prompt_index,
                        repeat,
                        [0],
                        distributions[(role, prompt_index)],
                        max_tokens=1,
                    )
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("conditional_probability_mismatch", v["reasons"])
        cc = v["conditional_check"]
        self.assertEqual(cc["first_mismatch_zero_based_index"], 0)
        self.assertGreaterEqual(cc["mismatched_positions"], 2)
        self.assertGreater(cc["max_abs_probability_difference"], 0.5)

    def test_prefix_divergence_stops_conditional_alignment(self):
        ev = base_evidence(kind="sampled_diagnostic")
        set_observation(
            ev,
            "candidate",
            0,
            0,
            [1, 0],
            [0.3, 0.3],
            max_tokens=2,
        )
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("unaligned_conditionals", v["reasons"])
        cc = v["conditional_check"]
        self.assertEqual(cc["mismatched_positions"], 0)
        self.assertEqual(cc["unaligned_pairs"], 1)
        self.assertEqual(cc["aligned_positions"], 7)

    def test_unequal_completion_lengths_unaligned_inconclusive(self):
        ev = base_evidence(kind="sampled_diagnostic")
        set_observation(
            ev,
            "candidate",
            0,
            0,
            [0],
            [0.3],
            max_tokens=2,
            finish_reason="stop",
        )
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("paired_termination_mismatch", v["reasons"])
        self.assertIn("unaligned_conditionals", v["missing_evidence"])
        self.assertGreater(v["termination_check"]["mismatch_count"], 0)

    def test_diagnostic_does_not_require_finite_sample_token_equality(self):
        ev = base_evidence(kind="sampled_diagnostic", completion_ids=[0])
        for role, token in (("baseline", 0), ("candidate", 1)):
            for repeat in (0, 1):
                for prompt_index in (0, 1):
                    set_observation(
                        ev,
                        role,
                        prompt_index,
                        repeat,
                        [token],
                        [0.3],
                        max_tokens=1,
                    )
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)
        self.assertEqual(v["conditional_check"]["aligned_positions"], 4)
        self.assertEqual(v["conditional_check"]["mismatched_positions"], 0)

    def test_probability_tolerance_boundary(self):
        for delta, expected_status in ((1e-8, "PASS"), (1e-3, "FAIL")):
            with self.subTest(delta=delta):
                ev = base_evidence(kind="sampled_diagnostic")
                obs = obs_for(ev, "candidate", 0, 0)
                run = run_for(ev, "candidate")
                prompt = prompt_for(run, 0)
                obs["logprobs"] = _logprobs(
                    prompt["prompt_token_ids"],
                    obs["response"]["completion_token_ids"],
                    [0.3 + delta, 0.3],
                )
                v = verify(ev)
                self.assertEqual(v["status"], expected_status, v)
                if expected_status == "PASS":
                    self.assertGreater(v["conditional_check"]["max_abs_probability_difference"], 0.0)
                    self.assertLessEqual(
                        v["conditional_check"]["max_abs_probability_difference"], 1e-6
                    )
                else:
                    self.assertIn("conditional_probability_mismatch", v["reasons"])
                    self.assertEqual(
                        v["conditional_check"]["first_mismatch_zero_based_index"], 0
                    )

    def test_sampled_seed_pairing_and_schedule(self):
        ev = base_evidence(kind="sampled_diagnostic")
        obs_for(ev, "candidate", 0, 0)["sampling"]["seed"] = 9999
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("sampling_mismatch", v["reasons"])
        self.assertIn("sampling.seed", v["diff_fields"])

        ev = base_evidence(kind="sampled_diagnostic")
        for obs in ev["observations"]:
            if obs["repeat"] == 1:
                obs["sampling"]["seed"] = 7000
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("sampling_schedule_mismatch", v["reasons"])
        self.assertIn("sampling.seed", v["diff_fields"])

        ev = base_evidence(kind="sampled_diagnostic")
        for obs in ev["observations"]:
            if obs["repeat"] == 1:
                obs["sampling"]["seed"] = None
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("sampling_not_stochastic", v["reasons"])


class CliMalformedAndRedactionTests(unittest.TestCase):
    def test_cli_exit_codes(self):
        rc, verdict, _ = run_cli_evidence(base_evidence())
        self.assertEqual((rc, verdict["status"]), (0, "PASS"))

        ev = base_evidence()
        set_completion(ev, "candidate", 0, 1, [910001, 919999, 910003], "length")
        rc, verdict, _ = run_cli_evidence(ev)
        self.assertEqual((rc, verdict["status"]), (1, "FAIL"))

        rc, verdict, _ = run_cli_evidence(base_evidence(repeats=1))
        self.assertEqual((rc, verdict["status"]), (3, "INCONCLUSIVE"))

        ev = base_evidence()
        del obs_for(ev, "baseline", 0, 0)["prompt_id"]
        rc, verdict, _ = run_cli_evidence(ev)
        self.assertEqual((rc, verdict["status"]), (2, "INVALID"))

    def test_cli_rejects_nan_infinity_duplicate_keys_and_bad_json(self):
        ev = base_evidence()
        obs_for(ev, "baseline", 0, 0)["sampling"]["temperature"] = float("nan")
        started = time.monotonic()
        rc, verdict, _ = run_cli_evidence(ev)
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertEqual((rc, verdict["status"]), (2, "INVALID"))
        self.assertIn("non_finite_number", verdict["reasons"])

        ev = base_evidence()
        obs_for(ev, "baseline", 0, 0)["sampling"]["temperature"] = float("inf")
        rc, verdict, _ = run_cli_evidence(ev)
        self.assertEqual((rc, verdict["status"]), (2, "INVALID"))
        self.assertIn("non_finite_number", verdict["reasons"])

        rc, verdict, _ = run_cli_evidence(
            raw_bytes=b'{"schema":"halomesh.replay.evidence.v1","schema":"halomesh.replay.evidence.v1"}'
        )
        self.assertEqual((rc, verdict["status"]), (2, "INVALID"))
        self.assertIn("duplicate_json_key", verdict["reasons"])

        rc, verdict, _ = run_cli_evidence(raw_bytes=b'{"schema":')
        self.assertEqual((rc, verdict["status"]), (2, "INVALID"))
        self.assertIn("invalid_json", verdict["reasons"])

        rc, verdict, _ = run_cli_evidence(raw_bytes=b"\xff\xfe")
        self.assertEqual((rc, verdict["status"]), (2, "INVALID"))
        self.assertIn("invalid_utf8", verdict["reasons"])

    def test_cli_output_has_no_raw_identifiers_tokens_or_secrets(self):
        ev = base_evidence()
        rc, verdict, raw_text = run_cli_evidence(ev)
        self.assertEqual((rc, verdict["status"]), (0, "PASS"))
        self._assert_redacted(raw_text)

        ev = base_evidence()
        set_completion(ev, "candidate", 0, 1, [910001, 919999, 910003], "length")
        rc, verdict, raw_text = run_cli_evidence(ev)
        self.assertEqual((rc, verdict["status"]), (1, "FAIL"))
        self._assert_redacted(raw_text)

        ev = base_evidence()
        obs_for(ev, "baseline", 0, 0)["history_id"] = "raw-history-other-SENTINEL"
        rc, verdict, raw_text = run_cli_evidence(ev)
        self.assertEqual((rc, verdict["status"]), (2, "INVALID"))
        self._assert_redacted(raw_text)

    def _assert_redacted(self, text):
        for needle in (
            "raw-run-baseline-SENTINEL",
            "raw-run-candidate-SENTINEL",
            "raw-model-SENTINEL",
            "raw-tokenizer-SENTINEL",
            "raw-scheduler-SENTINEL",
            "raw-prompt-0-SENTINEL",
            "raw-prompt-1-SENTINEL",
            "raw-history-0-SENTINEL",
            "raw-history-1-SENTINEL",
            "raw-request-",
            "raw-session-",
            "raw-history-other-SENTINEL",
            "SENTINEL",
            "RAW",
            "810001",
            "810002",
            "820001",
            "910001",
            "910002",
            "910003",
            "919999",
            WEIGHTS,
            TOKENIZER_SHA,
            BUILD_SHA,
        ):
            self.assertNotIn(needle, text)

    def test_token_difference_and_earlier_termination_both_separate(self):
        ev = base_evidence()
        set_completion(ev, "candidate", 0, 1, [910001, 919999], "stop")
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        paired = v["divergences"]["paired"]
        self.assertEqual(paired["earliest_token_difference"]["zero_based_index"], 1)
        et = paired["earlier_termination"]
        self.assertEqual(et["zero_based_index"], 2)
        self.assertEqual(et["shorter_side"], "candidate")
        self.assertEqual(et["baseline_length"], 3)
        self.assertEqual(et["candidate_length"], 2)

    def test_duplicate_coverage_and_slot_instability(self):
        ev = base_evidence()
        obs = copy.deepcopy(obs_for(ev, "baseline", 0, 0))
        obs["request_id"] = "raw-request-extra-SENTINEL"
        obs["session_id"] = "raw-session-extra-SENTINEL"
        ev["observations"].append(obs)
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("duplicate_coverage", v["reasons"])

        ev = base_evidence(streams=(1, 2), intended=("concurrency.stream_count",))
        obs_for(ev, "candidate", 1, 0)["slot"] = 0
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("duplicate_slot", v["reasons"])

        ev = base_evidence(streams=(1, 2), intended=("concurrency.stream_count",))
        obs_for(ev, "candidate", 0, 1)["slot"] = 1
        obs_for(ev, "candidate", 1, 1)["slot"] = 0
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("unstable_slot_assignment", v["reasons"])

    def test_malformed_recipe_runs_and_fields_rejected(self):
        cases = []

        def bad_schema(ev):
            ev["schema"] = "halomesh.replay.evidence.v0"

        cases.append((bad_schema, "schema_unsupported"))

        def unknown_top(ev):
            ev["text"] = "forbidden text shadow"

        cases.append((unknown_top, "unknown_field"))

        def low_min_repeats(ev):
            ev["recipe"]["min_repeats"] = 1

        cases.append((low_min_repeats, "invalid_recipe"))

        def duplicate_prompt(ev):
            ev["runs"][0]["prompts"][1]["prompt_id"] = ev["runs"][0]["prompts"][0]["prompt_id"]

        cases.append((duplicate_prompt, "invalid_prompts"))

        def negative_token(ev):
            ev["runs"][0]["prompts"][0]["prompt_token_ids"][0] = -1

        cases.append((negative_token, "invalid_token_ids"))

        def bool_token(ev):
            ev["runs"][0]["prompts"][0]["prompt_token_ids"][0] = True

        cases.append((bool_token, "invalid_token_ids"))

        def short_digest(ev):
            ev["runs"][0]["model"]["weights_sha256"] = "abc"

        cases.append((short_digest, "invalid_digest"))

        def bad_top_p(ev):
            ev["observations"][0]["sampling"]["top_p"] = 0.0

        cases.append((bad_top_p, "sampling_invalid"))

        def bool_temp(ev):
            ev["observations"][0]["sampling"]["temperature"] = False

        cases.append((bool_temp, "wrong_type"))

        def duplicate_step(ev):
            trace = ev["traces"][0]
            trace["steps"].append(copy.deepcopy(trace["steps"][-1]))

        cases.append((duplicate_step, "duplicate_step"))

        def decreasing_step(ev):
            trace = trace_for(ev, obs_for(ev, "baseline", 1, 0))
            second = copy.deepcopy(trace["steps"][0])
            second["step"] = trace["steps"][0]["step"] - 1
            trace["steps"].append(second)

        cases.append((decreasing_step, "step_order_invalid"))

        def unknown_path(ev):
            ev["traces"][0]["steps"][0]["paths"].append("mystery_path")

        cases.append((unknown_path, "invalid_paths"))

        def missing_target(ev):
            ev["traces"][0]["steps"][0]["paths"] = []

        cases.append((missing_target, "invalid_paths"))

        def bad_row(ev):
            ev["traces"][0]["steps"][0]["row"] = 1

        cases.append((bad_row, "batch_row_mismatch"))

        def unknown_batch_member(ev):
            step = ev["traces"][0]["steps"][0]
            own_request = ev["traces"][0]["request_id"]
            step["batch_size"] = 2
            step["batch_order"] = [own_request, "raw-unknown-member-SENTINEL"]
            step["row"] = 0

        cases.append((unknown_batch_member, "unknown_batch_member"))

        def bad_finish_reason(ev):
            ev["observations"][0]["response"]["finish_reason"] = "mystery"

        cases.append((bad_finish_reason, "invalid_finish_reason"))

        ev = base_evidence(streams=(1, 2), intended=("concurrency.stream_count",))
        candidate = run_for(ev, "candidate")
        removed_prompt = candidate["prompts"].pop()["prompt_id"]
        removed_obs = {
            obs["request_id"]
            for obs in ev["observations"]
            if obs["run_id"] == candidate["run_id"]
            and obs["prompt_id"] == removed_prompt
        }
        ev["observations"] = [
            obs for obs in ev["observations"] if obs["request_id"] not in removed_obs
        ]
        ev["traces"] = [
            trace for trace in ev["traces"] if trace["request_id"] not in removed_obs
        ]
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("concurrent_prompt_count_mismatch", v["reasons"])

        for mutate, reason in cases:
            with self.subTest(reason=reason):
                ev = base_evidence()
                mutate(ev)
                v = verify(ev)
                self.assertEqual(v["status"], "INVALID", v)
                self.assertIn(reason, v["reasons"])

    def test_nonfinite_direct_verification_does_not_hang(self):
        ev = base_evidence()
        obs_for(ev, "baseline", 0, 0)["sampling"]["temperature"] = float("nan")
        started = time.monotonic()
        v = verify(ev)
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("non_finite_number", v["reasons"])

    def test_direct_cli_entrypoint(self):
        with tempfile.TemporaryDirectory() as directory:
            ev = base_evidence()
            path = os.path.join(directory, "evidence.json")
            expected_path = os.path.join(directory, "expected.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(ev, handle)
            with open(expected_path, "w", encoding="utf-8") as handle:
                json.dump(ev.expected, handle)
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay_gate.py")
            proc = subprocess.run(
                [sys.executable, "-B", script, path, expected_path],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        verdict = json.loads(proc.stdout)
        self.assertEqual(verdict["status"], "PASS")
        self.assertEqual(proc.stderr, "")


class ReviewRegressionTests(unittest.TestCase):
    def test_01_sampled_impossible_token_and_fixed_vocab_bound(self):
        ev = base_evidence(kind="sampled_diagnostic")
        set_observation(
            ev, "candidate", 0, 0, [0, 2], [0.3, 0.3], max_tokens=2
        )
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("token_out_of_vocab", v["reasons"])

        ev = base_evidence(kind="sampled_diagnostic")
        for role in ("baseline", "candidate"):
            obs = obs_for(ev, role, 0, 1)
            obs["logprobs"]["vocab_size"] = 3
            for position in obs["logprobs"]["positions"]:
                position["logprobs"].append(-100.0)
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("invalid_logprob_support", v["reasons"])

        ev = base_evidence(kind="sampled_diagnostic")
        for role in ("baseline", "candidate"):
            run_for(ev, role)["tokenizer"]["vocab_size"] = 3
            for obs in ev["observations"]:
                if obs["run_id"] == run_for(ev, role)["run_id"]:
                    obs["logprobs"]["vocab_size"] = 3
                    for position in obs["logprobs"]["positions"]:
                        position["logprobs"].append(-100.0)
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("tokenizer_vocab_mismatch", v["reasons"])
        self.assertIn("tokenizer.vocab_size", v["diff_fields"])

    def test_02_spec_draft_limit_and_step_span_partition(self):
        intended = ("backend.effective.spec_mode", "backend.effective.spec_max_drafts")
        ev = base_evidence(spec_modes=("off", "on"), intended=intended)
        step = trace_for(ev, obs_for(ev, "candidate", 0, 0))["steps"][0]
        step["drafts"] = 100
        step["accepted"] = 2
        step["rejected"] = 98
        step["paths"] = ["target_decode", "spec_draft", "spec_verify", "spec_rollback"]
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("spec_draft_limit_exceeded", v["reasons"])

        ev = base_evidence()
        trace = trace_for(ev, obs_for(ev, "candidate", 0, 0))
        trace["steps"] = [trace["steps"][0]]
        step = trace["steps"][0]
        step["committed_end"] = 3
        step["accepted"] = 0
        step["drafts"] = 0
        step["rejected"] = 0
        step["paths"] = ["target_decode"]
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("committed_span_mismatch", v["reasons"])

        ev = base_evidence()
        trace = trace_for(ev, obs_for(ev, "candidate", 0, 0))
        step = trace["steps"][0]
        step["committed_end"] = 8192
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("committed_span_mismatch", v["reasons"])

        ev = base_evidence()
        trace = trace_for(ev, obs_for(ev, "candidate", 0, 0))
        steps = []
        for index in range(30):
            step = copy.deepcopy(trace["steps"][0])
            step["step"] = trace["steps"][0]["step"] + index
            step["committed_start"] = 0
            step["committed_end"] = 1
            steps.append(step)
        trace["steps"] = steps
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("committed_span_mismatch", v["reasons"])

    def test_03_shape_check_survives_unrelated_setting_and_tracks_drafts(self):
        ev = base_evidence(
            streams=(2, 2),
            intended=("backend.effective.hip_graphs",),
            effective_overrides={"candidate": {"hip_graphs": True}},
        )
        reverse_side_order(ev, "candidate")
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("batch_profile_mismatch", v["reasons"])

        ev = base_evidence(streams=(2, 2), spec_modes=("on", "on"))
        # Change candidate repeat 1 from one 2-draft step to a 1-draft step
        # followed by target-only steps, keeping complete spans.
        for obs in [o for o in ev["observations"] if o["run_id"] == RAW["run_c"] and o["repeat"] == 1]:
            trace = trace_for(ev, obs)
            template = trace["steps"][0]
            row = template["row"]
            order = template["batch_order"]
            first = copy.deepcopy(template)
            first.update(
                {
                    "step": 10,
                    "paths": ["target_decode", "spec_draft", "spec_verify"],
                    "drafts": 1,
                    "accepted": 1,
                    "rejected": 0,
                    "committed_start": 0,
                    "committed_end": 2,
                }
            )
            second = copy.deepcopy(template)
            second.update(
                {
                    "step": 11 + row,
                    "batch_size": 1,
                    "batch_order": [obs["request_id"]],
                    "row": 0,
                    "paths": ["target_decode"],
                    "drafts": 0,
                    "accepted": 0,
                    "rejected": 0,
                    "committed_start": 2,
                    "committed_end": 3,
                }
            )
            trace["steps"] = [first, second]
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("unstable_step_profile", v["reasons"])

    def test_04_concurrent_witness_must_be_speculative_on_all_rows(self):
        ev = base_evidence(
            streams=(2, 2), spec_modes=("on", "on")
        )
        for role in ("baseline", "candidate"):
            for repeat in (0, 1):
                for prompt_index in (0, 1):
                    obs = obs_for(ev, role, prompt_index, repeat)
                    trace = trace_for(ev, obs)
                    template = trace["steps"][0]
                    base = repeat * 3
                    target = copy.deepcopy(template)
                    target.update(
                        {
                            "step": base,
                            "batch_size": 2,
                            "batch_order": list(template["batch_order"]),
                            "row": prompt_index,
                            "paths": ["target_decode"],
                            "drafts": 0,
                            "accepted": 0,
                            "rejected": 0,
                            "committed_start": 0,
                            "committed_end": 1,
                        }
                    )
                    spec = copy.deepcopy(template)
                    spec.update(
                        {
                            "step": base + 1 + prompt_index,
                            "batch_size": 1,
                            "batch_order": [obs["request_id"]],
                            "row": 0,
                            "paths": ["target_decode", "spec_draft", "spec_verify"],
                            "drafts": 1,
                            "accepted": 1,
                            "rejected": 0,
                            "committed_start": 1,
                            "committed_end": 3,
                        }
                    )
                    trace["steps"] = [target, spec]
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("missing_concurrent_spec_witness", v["reasons"])
        self.assertFalse(v["measured"]["spec_paths_verified"])
        self.assertEqual(v["measured"]["candidate_concurrent_spec_witness_steps"], 0)
        self.assertEqual(v["measured"]["candidate_concurrent_witness_steps"], 2)

    def test_04b_spec_coverage_is_per_prompt_and_repeat(self):
        intended = ("backend.effective.spec_mode", "backend.effective.spec_max_drafts")
        ev = base_evidence(streams=(1, 1), spec_modes=("off", "on"), intended=intended)
        candidate = run_for(ev, "candidate")
        prompt1_id = prompt_for(candidate, 1)["prompt_id"]
        for obs in [
            o
            for o in ev["observations"]
            if o["run_id"] == candidate["run_id"] and o["prompt_id"] == prompt1_id
        ]:
            trace = trace_for(ev, obs)
            template = trace["steps"][0]
            base = template["step"] * 3
            chunks = _step_plan(len(trace["completion_token_ids"]), "off")
            trace["steps"] = [
                {
                    **copy.deepcopy(template),
                    "step": base + index,
                    "paths": list(paths),
                    "drafts": drafts,
                    "accepted": accepted,
                    "rejected": rejected,
                    "committed_start": start,
                    "committed_end": end,
                }
                for index, (start, end, paths, drafts, accepted, rejected) in enumerate(chunks)
            ]
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("missing_spec_path_witness", v["reasons"])
        self.assertFalse(v["measured"]["spec_paths_verified"])
        coverage = {entry["prompt_ordinal"]: entry for entry in v["spec_coverage"]["candidate"]}
        self.assertEqual(coverage[0]["missing_repeats"], [])
        self.assertEqual(coverage[1]["missing_repeats"], [0, 1])

    def test_05_solo_lifetimes_and_22_scope(self):
        ev = base_evidence()
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)
        self.assertTrue(v["measured"]["solo_verified"])

        ev = base_evidence()
        candidate = run_for(ev, "candidate")
        prompt1_id = prompt_for(candidate, 1)["prompt_id"]
        obs = next(
            o
            for o in ev["observations"]
            if o["run_id"] == candidate["run_id"]
            and o["prompt_id"] == prompt1_id
            and o["repeat"] == 0
        )
        trace = trace_for(ev, obs)
        for prompt_index, indices in ((0, (0, 2, 4)), (1, (1, 3, 5))):
            pid = prompt_for(candidate, prompt_index)["prompt_id"]
            target_obs = next(
                o
                for o in ev["observations"]
                if o["run_id"] == candidate["run_id"]
                and o["prompt_id"] == pid
                and o["repeat"] == 0
            )
            for step, new_index in zip(trace_for(ev, target_obs)["steps"], indices):
                step["step"] = new_index
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("solo_request_overlap", v["reasons"])
        self.assertFalse(v["measured"]["solo_verified"])

        ev = base_evidence(streams=(2, 2))
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)
        self.assertFalse(v["measured"]["solo_verified"])
        self.assertTrue(any("solo_verified" in item for item in v["limitations"]))

    def test_06_missing_repeat_zero_keeps_later_repeat_divergence(self):
        ev = base_evidence(repeats=3)
        for role in ("baseline", "candidate"):
            set_completion(ev, role, 0, 2, [910001, 919999, 910003], "length")
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("repeat_divergence", v["reasons"])
        self.assertEqual(v["divergences"]["candidate_repeats"]["count"], 1)

        for role in ("baseline", "candidate"):
            trace = trace_for(ev, obs_for(ev, role, 0, 0))
            ev["traces"].remove(trace)
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("repeat_divergence", v["reasons"])
        self.assertIn("trace_missing", v["missing_evidence"])
        self.assertGreaterEqual(v["divergences"]["candidate_repeats"]["count"], 1)
        self.assertEqual(
            v["divergences"]["baseline_repeats"]["earliest_token_difference"]["zero_based_index"],
            1,
        )

    def test_07_external_expected_recipe_inventory_and_repeats(self):
        ev = base_evidence()
        expected = copy.deepcopy(ev.expected)
        removed = prompt_for(run_for(ev, "candidate"), 1)["prompt_id"]
        for role in ("baseline", "candidate"):
            run = run_for(ev, role)
            run["prompts"] = [p for p in run["prompts"] if p["prompt_id"] != removed]
            removed_reqs = {
                o["request_id"]
                for o in ev["observations"]
                if o["run_id"] == run["run_id"] and o["prompt_id"] == removed
            }
            ev["observations"] = [
                o for o in ev["observations"] if o["request_id"] not in removed_reqs
            ]
            ev["traces"] = [t for t in ev["traces"] if t["request_id"] not in removed_reqs]
        v = verify(ev, expected)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("prompt_inventory_mismatch", v["reasons"])

        ev = base_evidence(repeats=3)
        expected = copy.deepcopy(ev.expected)
        for role in ("baseline", "candidate"):
            run = run_for(ev, role)
            run["repeats"] = 2
            keep_reqs = {
                o["request_id"] for o in ev["observations"] if o["repeat"] < 2
            }
            ev["observations"] = [o for o in ev["observations"] if o["repeat"] < 2]
            ev["traces"] = [t for t in ev["traces"] if t["request_id"] in keep_reqs]
        v = verify(ev, expected)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("repeat_count_mismatch", v["reasons"])

        ev = base_evidence()
        expected = copy.deepcopy(ev.expected)
        expected["kind"] = "sampled_diagnostic"
        v = verify(ev, expected)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("recipe_mismatch", v["reasons"])

        v = replay_gate.verify_evidence(base_evidence())
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("missing_expected_recipe", v["reasons"])

    def test_08_bounded_json_small_cases_and_work_cap(self):
        # The checker is a bounded JSON diagnostic for small cases only; it does
        # not claim 409,600-token long-context coverage at realistic vocabulary.
        ev = base_evidence(
            kind="sampled_diagnostic",
            prompt_token_sequences=([0, 1] * 512, [1, 0, 1] * 512),
            completion_ids=[0],
        )
        started = time.monotonic()
        v = verify(ev)
        self.assertLess(time.monotonic() - started, 15.0)
        self.assertEqual(v["status"], "PASS", v)
        self.assertEqual(v["conditional_check"]["aligned_positions"], 4)
        encoded = json.dumps(ev, separators=(",", ":"))
        self.assertLess(len(encoded.encode("utf-8")), 64 * 1024 * 1024)
        self.assertNotIn("prefix_token_ids", encoded)
        limitations = " ".join(v["limitations"])
        self.assertIn("small synthetic cases only", limitations)
        self.assertIn("streaming design that is not implemented", limitations)

        # Exceeding the bounded in-memory work cap is rejected, not streamed.
        huge_sequences = [
            [index & 1 for index in range(1_000_000)],
            [(index + 1) & 1 for index in range(1_000_000)],
        ]
        big = base_evidence(
            kind="sampled_diagnostic",
            prompt_token_sequences=huge_sequences,
            completion_ids=[0],
        )
        started = time.monotonic()
        v_big = verify(big)
        self.assertLess(time.monotonic() - started, 15.0)
        self.assertEqual(v_big["status"], "INVALID", v_big)
        self.assertIn("evidence_too_large", v_big["reasons"])

    def test_09_numeric_underflow_precision_and_domains(self):
        ev = base_evidence(kind="sampled_diagnostic")
        obs_for(ev, "candidate", 0, 0)["sampling"]["temperature"] = 0.123456
        text = json.dumps(ev, separators=(",", ":"))
        needle = '"temperature":0.123456'
        self.assertIn(needle, text)
        raw = text.replace(needle, '"temperature":1e-400', 1).encode("utf-8")
        rc, verdict, _ = run_cli_evidence(raw_bytes=raw)
        self.assertEqual((rc, verdict["status"]), (2, "INVALID"))
        self.assertIn("number_unrepresentable", verdict["reasons"])

        ev = base_evidence(kind="sampled_diagnostic")
        obs_for(ev, "baseline", 0, 0)["sampling"]["frequency_penalty"] = 2 ** 53
        obs_for(ev, "candidate", 0, 0)["sampling"]["frequency_penalty"] = 2 ** 53 + 1
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("sampling_invalid", v["reasons"])

        ev = base_evidence(kind="sampled_diagnostic")
        obs_for(ev, "baseline", 0, 0)["sampling"]["presence_penalty"] = 2 ** 53
        obs_for(ev, "candidate", 0, 0)["sampling"]["presence_penalty"] = 2 ** 53 + 1
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("sampling_invalid", v["reasons"])

        ev = base_evidence(kind="sampled_diagnostic")
        obs_for(ev, "candidate", 0, 0)["sampling"]["temperature"] = 10 ** 400
        started = time.monotonic()
        v = verify(ev)
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("number_unrepresentable", v["reasons"])

        ev = base_evidence(kind="sampled_diagnostic")
        obs_for(ev, "candidate", 0, 0)["sampling"]["frequency_penalty"] = 2.05
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("sampling_invalid", v["reasons"])

    def test_10_sampled_termination_and_unassessed_completion(self):
        ev = base_evidence(kind="sampled_diagnostic")
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)
        self.assertEqual(v["completion_check"]["status"], "unassessed")
        self.assertFalse(v["completion_check"]["assessed"])
        self.assertIsNone(v["completion_check"]["mismatch_count"])
        self.assertEqual(v["termination_check"]["status"], "assessed")
        self.assertEqual(v["termination_check"]["mismatch_count"], 0)

        ev = base_evidence(kind="sampled_diagnostic")
        obs_for(ev, "candidate", 0, 0)["response"]["finish_reason"] = "content_filter"
        trace_for(ev, obs_for(ev, "candidate", 0, 0))["finish_reason"] = "content_filter"
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("paired_termination_mismatch", v["reasons"])
        self.assertEqual(v["completion_check"]["status"], "unassessed")
        self.assertEqual(v["termination_check"]["finish_reason_mismatch_count"], 1)
        self.assertEqual(v["conditional_check"]["mismatched_positions"], 0)
        self.assertEqual(v["conditional_check"]["aligned_positions"], 8)

        ev = base_evidence()
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)
        self.assertIsNone(v["conditional_check"])
        self.assertEqual(v["completion_check"]["status"], "assessed")
        self.assertEqual(v["termination_check"]["status"], "assessed")

    def test_11_per_row_rollback_separates_batch_execution(self):
        ev = base_evidence(
            streams=(2, 2),
            spec_modes=("on", "on"),
            spec_max_drafts=3,
            request_policy_overrides={1: {"max_tokens": 4, "output_length": 4}},
        )
        # row 0 rolls back one draft: drafts=3, accepted=2 (3 tokens);
        # row 1 accepts all drafted tokens and emits a fourth token.
        for role in ("baseline", "candidate"):
            # prompt 0: 3 tokens; prompt 1: 4 tokens
            prompt0_obs_ids = {
                o["request_id"]
                for o in ev["observations"]
                if o["run_id"] == run_for(ev, role)["run_id"]
                and o["prompt_id"] == prompt_for(run_for(ev, role), 0)["prompt_id"]
            }
            for obs in [o for o in ev["observations"] if o["run_id"] == run_for(ev, role)["run_id"]]:
                trace = trace_for(ev, obs)
                if obs["request_id"] in prompt0_obs_ids:
                    obs["sampling"]["max_tokens"] = 3
                    obs["response"]["finish_reason"] = "length"
                    trace["finish_reason"] = "length"
                    step = trace["steps"][0]
                    step["paths"] = [
                        "target_decode",
                        "spec_draft",
                        "spec_verify",
                        "spec_rollback",
                    ]
                    step["drafts"] = 3
                    step["accepted"] = 2
                    step["rejected"] = 1
                    step["committed_start"] = 0
                    step["committed_end"] = 3
                else:
                    obs["sampling"]["max_tokens"] = 4
                    obs["response"]["completion_token_ids"] = [910001, 910002, 910003, 910004]
                    obs["response"]["usage"] = _usage(
                        len(prompt_for(run_for(ev, role), 1)["prompt_token_ids"]), 4
                    )
                    trace["completion_token_ids"] = list(obs["response"]["completion_token_ids"])
                    trace["usage"] = copy.deepcopy(obs["response"]["usage"])
                    step = trace["steps"][0]
                    step["paths"] = ["target_decode", "spec_draft", "spec_verify"]
                    step["drafts"] = 3
                    step["accepted"] = 3
                    step["rejected"] = 0
                    step["committed_start"] = 0
                    step["committed_end"] = 4
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)
        self.assertTrue(v["measured"]["spec_paths_verified"])
        self.assertEqual(v["measured"]["candidate_concurrent_spec_witness_steps"], 2)


class J63RegressionTests(unittest.TestCase):
    def _set_all_completions(self, ev, token_ids, finish_reason, max_tokens=None):
        for role in ("baseline", "candidate"):
            for prompt_index in (0, 1):
                for repeat in (0, 1):
                    if max_tokens is not None:
                        obs_for(ev, role, prompt_index, repeat)["sampling"][
                            "max_tokens"
                        ] = max_tokens
                    set_completion(ev, role, prompt_index, repeat, token_ids, finish_reason)

    def _interleave_repeats(self, ev):
        for role in ("baseline", "candidate"):
            run = run_for(ev, role)
            for obs in [o for o in ev["observations"] if o["run_id"] == run["run_id"]]:
                trace = trace_for(ev, obs)
                for index, step in enumerate(trace["steps"]):
                    step["step"] = 2 * index + obs["repeat"]

    def test_j63_01_expected_recipe_pins_length_termination_and_max_tokens(self):
        for finish, lowered in (
            ("stop", False),
            ("content_filter", False),
            ("length", True),
        ):
            with self.subTest(finish=finish, lowered=lowered):
                ev = base_evidence()
                self._set_all_completions(
                    ev,
                    [910001],
                    finish,
                    max_tokens=1 if lowered else None,
                )
                v = verify(ev)
                self.assertEqual(v["status"], "FAIL", v)
                self.assertIn("completion_length_mismatch", v["reasons"])
                if lowered:
                    self.assertIn("max_tokens_mismatch", v["reasons"])
                else:
                    self.assertIn("termination_policy_mismatch", v["reasons"])

        ev = base_evidence()
        self._set_all_completions(ev, [910001], "stop")
        for policy in ev.expected["request_policy"].values():
            policy["output_length"] = 1
            policy["finish_reason"] = "stop"
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)

    def test_j63_01_expected_recipe_pins_streams_effective_and_sampling(self):
        design = base_evidence(streams=(2, 2), spec_modes=("on", "on"))
        solo = base_evidence()
        v = verify(solo, copy.deepcopy(design.expected))
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("stream_count_mismatch", v["reasons"])
        self.assertIn("effective_recipe_mismatch", v["reasons"])
        self.assertIn("stream_count", v["diff_fields"])
        self.assertIn("backend.effective.spec_mode", v["diff_fields"])
        self.assertIn("backend.effective.spec_max_drafts", v["diff_fields"])

        intended = ("backend.effective.spec_mode", "backend.effective.spec_max_drafts")
        spec_design = base_evidence(
            streams=(1, 1), spec_modes=("off", "on"), intended=intended
        )
        spec_off = base_evidence(streams=(1, 1), intended=intended)
        v = verify(spec_off, copy.deepcopy(spec_design.expected))
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("effective_recipe_mismatch", v["reasons"])
        self.assertIn("backend.effective.spec_mode", v["diff_fields"])

        ev = base_evidence()
        for obs in ev["observations"]:
            obs["sampling"]["top_p"] = 0.9
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("sampling_mismatch", v["reasons"])
        self.assertIn("sampling.top_p", v["diff_fields"])

    def test_j63_01_malformed_expected_recipe_rejected(self):
        cases = []

        def add(name, mutate, reason):
            cases.append((name, mutate, reason))

        def drop_policy(ev):
            del ev.expected["request_policy"]

        add("missing_policy", drop_policy, "missing_field")

        def drop_prompt_policy(ev):
            prompt_id = prompt_for(run_for(ev, "baseline"), 1)["prompt_id"]
            del ev.expected["request_policy"][prompt_id]

        add("missing_prompt_policy", drop_prompt_policy, "invalid_expected")

        def extra_prompt_policy(ev):
            ev.expected["request_policy"]["raw-extra-SENTINEL"] = {
                "max_tokens": 3,
                "output_length": 3,
                "finish_reason": "length",
            }

        add("extra_prompt_policy", extra_prompt_policy, "invalid_expected")

        def output_exceeds_cap(ev):
            prompt_id = prompt_for(run_for(ev, "baseline"), 0)["prompt_id"]
            ev.expected["request_policy"][prompt_id]["output_length"] = 4

        add("output_exceeds_cap", output_exceeds_cap, "invalid_expected")

        def length_not_full(ev):
            prompt_id = prompt_for(run_for(ev, "baseline"), 0)["prompt_id"]
            policy = ev.expected["request_policy"][prompt_id]
            policy["max_tokens"] = 3
            policy["output_length"] = 2

        add("length_not_full", length_not_full, "invalid_expected")

        def zero_streams(ev):
            ev.expected["stream_counts"]["candidate"] = 0

        add("zero_streams", zero_streams, "invalid_expected")

        def missing_control(ev):
            del ev.expected["sampling_controls"]["top_p"]

        add("missing_control", missing_control, "missing_field")

        def bad_control(ev):
            ev.expected["sampling_controls"]["top_p"] = 0.0

        add("bad_control", bad_control, "sampling_invalid")

        def missing_effective_key(ev):
            del ev.expected["effective"]["candidate"]["scheduler"]

        add("missing_effective_key", missing_effective_key, "missing_field")

        def bad_effective_type(ev):
            ev.expected["effective"]["baseline"] = []

        add("bad_effective_type", bad_effective_type, "wrong_type")

        for name, mutate, reason in cases:
            with self.subTest(name=name):
                ev = base_evidence()
                mutate(ev)
                v = verify(ev)
                self.assertEqual(v["status"], "INVALID", v)
                self.assertIn(reason, v["reasons"])

    def test_j63_02_batch_profile_checked_in_sampled_and_inactive_spec_difference(self):
        ev = base_evidence(kind="sampled_diagnostic", streams=(2, 2))
        reverse_side_order(ev, "candidate")
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("batch_profile_mismatch", v["reasons"])

        ev = base_evidence(
            streams=(2, 2),
            intended=("backend.effective.spec_max_drafts",),
            effective_overrides={"candidate": {"spec_max_drafts": 2}},
        )
        reverse_side_order(ev, "candidate")
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("batch_profile_mismatch", v["reasons"])
        self.assertNotIn("unintended_difference", v["reasons"])

        ev = base_evidence(
            streams=(2, 2),
            spec_modes=("off", "on"),
            intended=("backend.effective.spec_mode", "backend.effective.spec_max_drafts"),
        )
        self.assertEqual(verify(ev)["status"], "PASS")
        reverse_side_order(ev, "candidate")
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("batch_profile_mismatch", v["reasons"])

        ev = base_evidence(kind="sampled_diagnostic", streams=(2, 2))
        reverse_side_order(ev, "candidate", repeats=(1,))
        v = verify(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("unstable_step_profile", v["reasons"])

    def test_j63_02_interleaved_repeats_share_slots_fail(self):
        for kind in ("deterministic", "sampled_diagnostic"):
            with self.subTest(kind=kind):
                ev = base_evidence(kind=kind, streams=(2, 2))
                self._interleave_repeats(ev)
                v = verify(ev)
                self.assertEqual(v["status"], "FAIL", v)
                self.assertIn("slot_request_overlap", v["reasons"])

    def test_j63_03_greedy_selection_must_match_argmax(self):
        prompt_tokens = ([0, 1], [1, 0, 1])
        ev = base_evidence(
            kind="deterministic",
            vocab_size=2,
            prompt_token_sequences=prompt_tokens,
            completion_ids=[1, 0, 1],
        )
        obs = obs_for(ev, "candidate", 0, 0)
        prompt = prompt_for(run_for(ev, "candidate"), 0)
        obs["logprobs"] = _logprobs(
            prompt["prompt_token_ids"],
            obs["response"]["completion_token_ids"],
            [0.9, 0.1, 0.9],
            vocab_size=2,
        )
        self.assertEqual(verify(ev)["status"], "PASS")

        ev = base_evidence(
            kind="deterministic",
            vocab_size=2,
            prompt_token_sequences=prompt_tokens,
            completion_ids=[1, 0, 1],
        )
        obs = obs_for(ev, "candidate", 0, 0)
        prompt = prompt_for(run_for(ev, "candidate"), 0)
        obs["logprobs"] = _logprobs(
            prompt["prompt_token_ids"],
            obs["response"]["completion_token_ids"],
            [0.9, 0.9, 0.9],
            vocab_size=2,
        )
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("greedy_selection_mismatch", v["reasons"])

        ev = base_evidence(
            kind="deterministic",
            vocab_size=2,
            prompt_token_sequences=prompt_tokens,
            completion_ids=[1, 0, 1],
        )
        obs = obs_for(ev, "candidate", 0, 0)
        prompt = prompt_for(run_for(ev, "candidate"), 0)
        obs["logprobs"] = _logprobs(
            prompt["prompt_token_ids"],
            obs["response"]["completion_token_ids"],
            [0.5, 0.5, 0.5],
            vocab_size=2,
        )
        self.assertEqual(verify(ev)["status"], "PASS")

    def test_j63_03_sampled_selection_must_lie_in_effective_support(self):
        for controls in ({"top_k": 1}, {"top_p": 0.5}, {"min_p": 0.5}):
            with self.subTest(controls=controls):
                ev = base_evidence(
                    kind="sampled_diagnostic",
                    sampling_controls=controls,
                    completion_ids=[0, 0],
                )
                self.assertEqual(verify(ev)["status"], "PASS")
                set_observation(
                    ev,
                    "candidate",
                    0,
                    0,
                    [0, 1],
                    [0.3, 0.3],
                    max_tokens=2,
                    finish_reason="length",
                )
                v = verify(ev)
                self.assertEqual(v["status"], "INVALID", v)
                self.assertIn("sampled_selection_outside_support", v["reasons"])

    def test_j63_03_total_variation_bound_blocks_balanced_small_shifts(self):
        ev = base_evidence(kind="sampled_diagnostic", vocab_size=4)
        base_probs = [0.25, 0.25, 0.25, 0.25]
        shifted_probs = [0.2500008, 0.2499992, 0.2500008, 0.2499992]
        for role, probs in (
            ("baseline", base_probs),
            ("candidate", shifted_probs),
        ):
            obs = obs_for(ev, role, 0, 0)
            obs["logprobs"]["positions"][0]["logprobs"] = [
                math.log(value) for value in probs
            ]
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("conditional_probability_mismatch", v["reasons"])
        cc = v["conditional_check"]
        self.assertLessEqual(cc["max_abs_probability_difference"], 1e-6)
        self.assertGreater(cc["max_total_variation_difference"], 1e-6)
        self.assertEqual(cc["total_variation_tolerance"], 1e-6)
        self.assertEqual(cc["mismatched_positions"], 1)

    def test_j63_04_missing_trace_preserves_observed_greedy_mismatch(self):
        ev = base_evidence()
        set_completion(ev, "candidate", 0, 1, [910001, 919999, 910003], "length")
        self.assertEqual(verify(ev)["status"], "FAIL")
        ev["traces"].remove(trace_for(ev, obs_for(ev, "candidate", 0, 1)))
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("paired_divergence", v["reasons"])
        self.assertIn("repeat_divergence", v["reasons"])
        self.assertIn("trace_missing", v["missing_evidence"])
        self.assertGreaterEqual(v["divergences"]["paired"]["count"], 1)
        self.assertGreaterEqual(v["divergences"]["candidate_repeats"]["count"], 1)
        self.assertGreaterEqual(v["completion_check"]["mismatch_count"], 1)
        self.assertEqual(v["paired_observations"], 4)

    def test_j63_04_missing_trace_or_unrelated_logprobs_preserves_sampled_mismatch(self):
        ev = base_evidence(kind="sampled_diagnostic")
        set_observation(
            ev,
            "candidate",
            0,
            1,
            [0, 1],
            [0.8, 0.3],
            max_tokens=2,
            finish_reason="length",
        )
        self.assertEqual(verify(ev)["status"], "FAIL")
        ev["traces"].remove(trace_for(ev, obs_for(ev, "candidate", 0, 1)))
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("conditional_probability_mismatch", v["reasons"])
        self.assertIn("trace_missing", v["missing_evidence"])
        cc = v["conditional_check"]
        self.assertEqual(cc["paired_records"], 4)
        self.assertEqual(cc["aligned_positions"], 8)
        self.assertEqual(cc["mismatched_positions"], 1)

        ev = base_evidence(kind="sampled_diagnostic")
        set_observation(
            ev,
            "candidate",
            0,
            0,
            [0, 1],
            [0.8, 0.3],
            max_tokens=2,
            finish_reason="length",
        )
        del obs_for(ev, "candidate", 1, 1)["logprobs"]
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("conditional_probability_mismatch", v["reasons"])
        self.assertIn("missing_complete_logprobs", v["missing_evidence"])
        self.assertGreaterEqual(v["conditional_check"]["mismatched_positions"], 1)


class J71RegressionTests(unittest.TestCase):
    def _set_probs(self, ev, role, prompt_index, repeat, rows):
        obs = obs_for(ev, role, prompt_index, repeat)
        run = run_for(ev, role)
        prompt = prompt_for(run, prompt_index)
        obs["logprobs"] = _logprobs(
            prompt["prompt_token_ids"],
            obs["response"]["completion_token_ids"],
            [0.5] * len(rows),
            run["tokenizer"]["vocab_size"],
        )
        for position, probs in zip(obs["logprobs"]["positions"], rows):
            position["logprobs"] = [math.log(value) for value in probs]

    def _pin_j71_expected(self, ev):
        ev.expected["model"] = {"model_id": RAW["model"], "weights_sha256": WEIGHTS}
        ev.expected["tokenizer"] = {
            "tokenizer_id": RAW["tokenizer"],
            "tokenizer_sha256": TOKENIZER_SHA,
        }
        ev.expected["builds"] = {"baseline": BUILD_SHA, "candidate": BUILD_SHA}
        ev.expected["repeat_seeds"] = [
            None if ev["recipe"]["kind"] == "deterministic" else 7000 + repeat
            for repeat in range(ev.expected["repeats"])
        ]

    def _mixed_schedule(self, ev, role, split):
        for repeat in (0, 1):
            order = [
                obs_for(ev, role, 0, repeat)["request_id"],
                obs_for(ev, role, 1, repeat)["request_id"],
            ]
            base = 20 * repeat
            for prompt_index in (0, 1):
                obs = obs_for(ev, role, prompt_index, repeat)
                trace = trace_for(ev, obs)
                template = trace["steps"][0]
                steps = []
                for position in range(4):
                    concurrent = position < split
                    step = copy.deepcopy(template)
                    step.update(
                        {
                            "step": (
                                base + position
                                if concurrent
                                else base + 4 + 4 * prompt_index + (position - split)
                            ),
                            "batch_size": 2 if concurrent else 1,
                            "batch_order": list(order) if concurrent else [obs["request_id"]],
                            "row": prompt_index if concurrent else 0,
                            "paths": ["target_decode"],
                            "drafts": 0,
                            "accepted": 0,
                            "rejected": 0,
                            "committed_start": position,
                            "committed_end": position + 1,
                        }
                    )
                    steps.append(step)
                trace["steps"] = steps

    def test_j71_01_mixed_schedule_transition_positions_checked(self):
        for kind in ("deterministic", "sampled_diagnostic"):
            with self.subTest(kind=kind):
                ev = base_evidence(
                    kind=kind,
                    streams=(2, 2),
                    completion_ids=[910001, 910002, 910003, 910004] if kind == "deterministic" else [0, 1, 0, 1],
                    intended=("backend.effective.scheduler",),
                    effective_overrides={"candidate": {"scheduler": "raw-scheduler-other-SENTINEL"}},
                )
                self._mixed_schedule(ev, "baseline", 2)
                self._mixed_schedule(ev, "candidate", 1)
                v = verify(ev)
                self.assertEqual(v["status"], "INCONCLUSIVE", v)
                self.assertIn("batch_profile_mismatch", v["reasons"])
                self.assertEqual(v["measured"]["baseline_max_batch_size"], 2)
                self.assertEqual(v["measured"]["candidate_max_batch_size"], 2)

    def test_j71_02_normalize_mass_before_support_and_tv(self):
        base_probs = [0.7840107409977533, 0.0440401974077375, 0.1719490615945092]
        cand_probs = [0.7840112067668252, 0.04403972642130168, 0.1719481427147332]
        ev = base_evidence(
            kind="sampled_diagnostic",
            vocab_size=3,
            completion_ids=[0],
        )
        for role, probs in (("baseline", base_probs), ("candidate", cand_probs)):
            for prompt_index in (0, 1):
                for repeat in (0, 1):
                    self._set_probs(ev, role, prompt_index, repeat, [probs])
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("conditional_probability_mismatch", v["reasons"])
        self.assertGreater(v["conditional_check"]["max_total_variation_difference"], 1e-6)

        ev = base_evidence(
            kind="sampled_diagnostic",
            vocab_size=3,
            completion_ids=[1],
            sampling_controls={"top_p": 0.5},
        )
        probs = [0.4999999, 0.4999998, 0.0000001]
        for role in ("baseline", "candidate"):
            for prompt_index in (0, 1):
                for repeat in (0, 1):
                    self._set_probs(ev, role, prompt_index, repeat, [probs])
        v = verify(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("sampled_selection_outside_support", v["reasons"])

    def test_j71_03_expected_pins_identity_builds_and_seed_schedule(self):
        cases = []

        def both_weights(ev):
            for role in ("baseline", "candidate"):
                run_for(ev, role)["model"]["weights_sha256"] = "d" * 64

        cases.append((both_weights, "artifact_mismatch", "model.weights_sha256"))

        def both_tokenizer(ev):
            for role in ("baseline", "candidate"):
                run_for(ev, role)["tokenizer"]["tokenizer_sha256"] = "e" * 64

        cases.append((both_tokenizer, "artifact_mismatch", "tokenizer.tokenizer_sha256"))

        def both_builds(ev):
            for role in ("baseline", "candidate"):
                run_for(ev, role)["backend"]["build_sha256"] = "f" * 64

        cases.append((both_builds, "build_mismatch", "backend.build_sha256"))

        def both_seed_schedule(ev):
            for obs in ev["observations"]:
                obs["sampling"]["seed"] = 8100 + obs["repeat"]

        cases.append((both_seed_schedule, "sampling_schedule_mismatch", "sampling.seed"))

        ev = base_evidence(kind="sampled_diagnostic")
        self._pin_j71_expected(ev)
        self.assertEqual(verify(ev)["status"], "PASS")
        for mutate, reason, field in cases:
            with self.subTest(field=field):
                ev = base_evidence(kind="sampled_diagnostic")
                self._pin_j71_expected(ev)
                mutate(ev)
                v = verify(ev)
                self.assertEqual(v["status"], "FAIL", v)
                self.assertIn(reason, v["reasons"])
                self.assertIn(field, v["diff_fields"])

    def test_j71_04_incomparable_prompts_excluded_and_external_ordinals(self):
        ev = base_evidence()
        cand = run_for(ev, "candidate")
        prompt0 = prompt_for(cand, 0)
        new_tokens = list(prompt0["prompt_token_ids"])
        new_tokens[0] += 7
        prompt0["prompt_token_ids"] = new_tokens
        prompt0["history_id"] = "raw-history-0-changed-SENTINEL"
        for obs in [
            o
            for o in ev["observations"]
            if o["run_id"] == cand["run_id"] and o["prompt_id"] == prompt0["prompt_id"]
        ]:
            obs["history_id"] = prompt0["history_id"]
            trace_for(ev, obs)["prompt_token_ids"] = list(new_tokens)
        for repeat in (0, 1):
            set_completion(ev, "candidate", 0, repeat, [919999, 910002, 910003], "length")
            set_completion(ev, "candidate", 1, repeat, [910001, 910002, 919999], "length")
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("prompt_identity_mismatch", v["reasons"])
        self.assertIn("paired_divergence", v["reasons"])
        first = v["divergences"]["paired"]["earliest_token_difference"]
        self.assertEqual(first["zero_based_index"], 2)
        self.assertEqual(first["prompt_ordinal"], 1)
        self.assertEqual(v["divergences"]["paired"]["count"], 2)

        ev = base_evidence()
        for repeat in (0, 1):
            set_completion(ev, "candidate", 1, repeat, [910001, 910002, 919999], "length")
        for role in ("baseline", "candidate"):
            run_for(ev, role)["prompts"] = list(reversed(run_for(ev, role)["prompts"]))
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        first = v["divergences"]["paired"]["earliest_token_difference"]
        self.assertEqual(first["zero_based_index"], 2)
        self.assertEqual(first["prompt_ordinal"], 1)

        ev = base_evidence()
        for role in ("baseline", "candidate"):
            run_for(ev, role)["prompts"] = list(reversed(run_for(ev, role)["prompts"]))
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)
        self.assertEqual(
            [entry["prompt_ordinal"] for entry in v["spec_coverage"]["baseline"]],
            [0, 1],
        )

        ev = base_evidence(kind="sampled_diagnostic")
        cand = run_for(ev, "candidate")
        prompt0 = prompt_for(cand, 0)
        prompt0["history_id"] = "raw-history-0-changed-SENTINEL"
        for obs in [
            o
            for o in ev["observations"]
            if o["run_id"] == cand["run_id"] and o["prompt_id"] == prompt0["prompt_id"]
        ]:
            obs["history_id"] = prompt0["history_id"]
        self._set_probs(ev, "baseline", 0, 0, [[0.7, 0.3], [0.7, 0.3]])
        self._set_probs(ev, "candidate", 0, 0, [[0.2, 0.8], [0.7, 0.3]])
        self._set_probs(ev, "baseline", 1, 0, [[0.7, 0.3], [0.7, 0.3]])
        self._set_probs(ev, "candidate", 1, 0, [[0.2, 0.8], [0.7, 0.3]])
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        cc = v["conditional_check"]
        self.assertEqual(cc["paired_records"], 2)
        self.assertEqual(cc["aligned_positions"], 4)
        self.assertEqual(cc["mismatched_positions"], 1)
        self.assertEqual(cc["incomparable_pairs"], 2)
        self.assertEqual(cc["first_mismatch"]["prompt_ordinal"], 1)

    def test_j71_05_short_reference_keeps_later_repeat_divergence_and_witnesses(self):
        ev = base_evidence(repeats=3)
        for role in ("baseline", "candidate"):
            set_completion(ev, role, 0, 0, [910001], "stop")
        set_completion(ev, "candidate", 0, 2, [910001, 919999, 910003], "length")
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("repeat_divergence", v["reasons"])
        cand_first = v["divergences"]["candidate_repeats"]["earliest_token_difference"]
        self.assertEqual(cand_first["zero_based_index"], 1)
        self.assertEqual({cand_first["repeat_a"], cand_first["repeat_b"]}, {1, 2})
        self.assertIsNone(v["divergences"]["baseline_repeats"]["earliest_token_difference"])
        term = v["divergences"]["candidate_repeats"]["earlier_termination"]
        self.assertEqual(term["zero_based_index"], 1)
        self.assertIn("repeat_a", term)
        self.assertIn("repeat_b", term)
        self.assertNotEqual(term["repeat_a"], term["repeat_b"])

    def test_j71_06_empty_and_zero_comparable_are_unassessed(self):
        for kind in ("deterministic", "sampled_diagnostic"):
            with self.subTest(kind=kind):
                ev = base_evidence(kind=kind)
                ev["observations"] = []
                ev["traces"] = []
                v = verify(ev)
                self.assertEqual(v["status"], "INCONCLUSIVE", v)
                self.assertFalse(v["measured"]["solo_verified"])
                self.assertFalse(v["measured"]["spec_paths_verified"])
                self.assertFalse(v["termination_check"]["assessed"])
                self.assertFalse(v["completion_check"]["assessed"])
                if kind == "deterministic":
                    self.assertFalse(v["divergences"]["paired"]["assessed"])
                    self.assertFalse(v["divergences"]["baseline_repeats"]["assessed"])
                    self.assertFalse(v["divergences"]["candidate_repeats"]["assessed"])
                else:
                    self.assertIsNotNone(v["conditional_check"])
                    self.assertFalse(v["conditional_check"]["assessed"])

        ev = base_evidence(kind="sampled_diagnostic")
        cand = run_for(ev, "candidate")
        for prompt_index in (0, 1):
            prompt = prompt_for(cand, prompt_index)
            prompt["history_id"] = f"raw-history-changed-{prompt_index}-SENTINEL"
            for obs in [
                o
                for o in ev["observations"]
                if o["run_id"] == cand["run_id"] and o["prompt_id"] == prompt["prompt_id"]
            ]:
                obs["history_id"] = prompt["history_id"]
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertFalse(v["conditional_check"]["assessed"])
        self.assertEqual(v["conditional_check"]["paired_records"], 0)

    def test_j71_07_postfilter_discontinuity_and_same_prefix_repeat_drift(self):
        ev = base_evidence(
            kind="sampled_diagnostic",
            vocab_size=2,
            completion_ids=[0],
            sampling_controls={"top_k": 1},
        )
        for role, p1, token in (("baseline", 0.4999996, 0), ("candidate", 0.5000004, 1)):
            for prompt_index in (0, 1):
                for repeat in (0, 1):
                    set_observation(
                        ev,
                        role,
                        prompt_index,
                        repeat,
                        [token],
                        [p1],
                        max_tokens=1,
                        finish_reason="length",
                    )
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("effective_distribution_mismatch", v["reasons"])
        cc = v["conditional_check"]
        self.assertEqual(cc["mismatched_positions"], 0)
        self.assertGreaterEqual(cc["effective_mismatched_positions"], 1)
        self.assertGreater(cc["max_effective_total_variation_difference"], 0.9)

        ev = base_evidence(
            kind="sampled_diagnostic",
            vocab_size=3,
            completion_ids=[0],
            sampling_controls={"top_p": 0.5},
        )
        for role, probs in (
            ("baseline", [0.5000003, 0.3, 0.1999997]),
            ("candidate", [0.4999997, 0.3, 0.2000003]),
        ):
            for prompt_index in (0, 1):
                for repeat in (0, 1):
                    self._set_probs(ev, role, prompt_index, repeat, [probs])
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("effective_distribution_mismatch", v["reasons"])

        ev = base_evidence(kind="sampled_diagnostic", vocab_size=2, completion_ids=[0])
        for role in ("baseline", "candidate"):
            for prompt_index in (0, 1):
                for repeat in (0, 1):
                    p1 = 0.3 if repeat == 0 else 0.8
                    self._set_probs(ev, role, prompt_index, repeat, [[1.0 - p1, p1]])
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("conditional_repeat_mismatch", v["reasons"])
        cc = v["conditional_check"]
        self.assertEqual(cc["mismatched_positions"], 0)
        self.assertGreaterEqual(cc["repeat_mismatched_positions"], 4)
        self.assertTrue(cc["repeat_stability_assessed"])


class J76RegressionTests(unittest.TestCase):
    def _set_logprobs(self, ev, role, prompt_index, repeat, vector):
        obs = obs_for(ev, role, prompt_index, repeat)
        run = run_for(ev, role)
        prompt = prompt_for(run, prompt_index)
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

    def _set_rows(self, ev, role, prompt_index, repeat, rows):
        obs = obs_for(ev, role, prompt_index, repeat)
        run = run_for(ev, role)
        prompt = prompt_for(run, prompt_index)
        obs["logprobs"] = _logprobs(
            prompt["prompt_token_ids"],
            obs["response"]["completion_token_ids"],
            [0.5] * len(rows),
            run["tokenizer"]["vocab_size"],
        )
        for position, probs in zip(obs["logprobs"]["positions"], rows):
            position["logprobs"] = [math.log(value) for value in probs]

    def _set_all_logprobs(self, ev, vector_for_role):
        for role in ("baseline", "candidate"):
            for prompt_index in (0, 1):
                for repeat in (0, 1):
                    self._set_logprobs(
                        ev, role, prompt_index, repeat, vector_for_role(role)
                    )

    def _exact_uniform_support_size(self, vocab_size, top_p):
        # Exact rational comparison of uniform mass fractions against the
        # exact binary value of top_p; no epsilon.
        cutoff = Fraction(top_p)
        for size in range(1, vocab_size + 1):
            if Fraction(size, vocab_size) >= cutoff:
                return size
        return vocab_size

    def test_j76_01_top_p_exact_cutoff_perturbation_and_tie_order(self):
        uniform = [math.log(1.0 / 12)] * 12
        for emitted, expected_status in ((5, "PASS"), (6, "INVALID")):
            with self.subTest(emitted=emitted):
                ev = base_evidence(
                    kind="sampled_diagnostic",
                    vocab_size=12,
                    completion_ids=[emitted],
                    sampling_controls={"top_p": 0.5},
                )
                self._set_all_logprobs(ev, lambda role: uniform)
                v = verify(ev)
                self.assertEqual(v["status"], expected_status, v)
                if expected_status == "INVALID":
                    self.assertIn("sampled_selection_outside_support", v["reasons"])

        ev = base_evidence(
            kind="sampled_diagnostic",
            vocab_size=12,
            completion_ids=[0],
            sampling_controls={"top_p": 0.5},
        )
        base_lp = math.log(1.0 / 12)
        raised = [math.log((1.0 / 12) * 1.0000000001)] * 6 + [base_lp] * 6
        self._set_all_logprobs(
            ev, lambda role: uniform if role == "baseline" else raised
        )
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)
        self.assertEqual(v["conditional_check"]["mismatched_positions"], 0)
        self.assertEqual(v["conditional_check"]["effective_mismatched_positions"], 0)

        success_ev = base_evidence(
            kind="sampled_diagnostic",
            vocab_size=3,
            completion_ids=[1],
            sampling_controls={"top_p": 0.75},
        )
        tie_vector = [math.log(0.5), math.log(0.25), math.log(0.25)]
        for role in ("baseline", "candidate"):
            for prompt_index in (0, 1):
                for repeat in (0, 1):
                    self._set_logprobs(
                        success_ev, role, prompt_index, repeat, tie_vector
                    )
        self.assertEqual(verify(success_ev)["status"], "PASS")

        outside_ev = base_evidence(
            kind="sampled_diagnostic",
            vocab_size=3,
            completion_ids=[2],
            sampling_controls={"top_p": 0.75},
        )
        for role in ("baseline", "candidate"):
            for prompt_index in (0, 1):
                for repeat in (0, 1):
                    self._set_logprobs(
                        outside_ev, role, prompt_index, repeat, tie_vector
                    )
        v = verify(outside_ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("sampled_selection_outside_support", v["reasons"])

        above_ev = base_evidence(
            kind="sampled_diagnostic",
            vocab_size=3,
            completion_ids=[2],
            sampling_controls={"top_p": math.nextafter(0.75, 1.0)},
        )
        for role in ("baseline", "candidate"):
            for prompt_index in (0, 1):
                for repeat in (0, 1):
                    self._set_logprobs(
                        above_ev, role, prompt_index, repeat, tie_vector
                    )
        self.assertEqual(verify(above_ev)["status"], "PASS")

    def test_j76_02_ideal_top_p_exhaustive_uniform_grids(self):
        for vocab_size in range(2, 17):
            base_vector = [math.log(1.0 / vocab_size)] * vocab_size
            for k in range(1, vocab_size):
                exact_cutoff = k / vocab_size
                cutoffs = (
                    exact_cutoff,
                    math.nextafter(exact_cutoff, 0.0),
                    math.nextafter(exact_cutoff, 1.0),
                )
                for top_p in cutoffs:
                    if not (0.0 < top_p <= 1.0):
                        continue
                    size = self._exact_uniform_support_size(vocab_size, top_p)
                    checks = [(size - 1, "PASS")]
                    if size < vocab_size:
                        checks.append((size, "INVALID"))
                    for emitted, expected_status in checks:
                        with self.subTest(
                            vocab=vocab_size,
                            k=k,
                            top_p=top_p,
                            emitted=emitted,
                        ):
                            ev = base_evidence(
                                kind="sampled_diagnostic",
                                vocab_size=vocab_size,
                                completion_ids=[emitted],
                                sampling_controls={"top_p": top_p},
                            )
                            for role in ("baseline", "candidate"):
                                for prompt_index in (0, 1):
                                    for repeat in (0, 1):
                                        self._set_logprobs(
                                            ev,
                                            role,
                                            prompt_index,
                                            repeat,
                                            base_vector,
                                        )
                            v = verify(ev)
                            self.assertEqual(v["status"], expected_status, v)
                            if expected_status == "INVALID":
                                self.assertIn(
                                    "sampled_selection_outside_support",
                                    v["reasons"],
                                )

    def test_j76_03_joint_prompt_substitution_excluded_from_localization(self):
        ev = base_evidence()
        for role in ("baseline", "candidate"):
            run = run_for(ev, role)
            prompt = prompt_for(run, 0)
            old_history = prompt["history_id"]
            new_tokens = list(prompt["prompt_token_ids"])
            new_tokens[0] += 7
            prompt["prompt_token_ids"] = new_tokens
            prompt["history_id"] = "raw-history-0-joint-SENTINEL"
            for obs in ev["observations"]:
                if obs["run_id"] == run["run_id"] and obs["history_id"] == old_history:
                    obs["history_id"] = prompt["history_id"]
                    trace_for(ev, obs)["prompt_token_ids"] = list(new_tokens)
        for repeat in (0, 1):
            set_completion(ev, "candidate", 0, repeat, [919999, 910002, 910003], "length")
            set_completion(ev, "candidate", 1, repeat, [910001, 910002, 919999], "length")
        set_completion(ev, "candidate", 0, 1, [919999, 910002, 919999], "length")
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("prompt_inventory_mismatch", v["reasons"])
        self.assertNotIn("repeat_divergence", v["reasons"])
        paired = v["divergences"]["paired"]
        self.assertEqual(paired["count"], 2)
        first = paired["earliest_token_difference"]
        self.assertEqual(first["zero_based_index"], 2)
        self.assertEqual(first["prompt_ordinal"], 1)
        self.assertEqual(v["completion_check"]["incomparable_pairs"], 2)
        self.assertEqual(v["divergences"]["candidate_repeats"]["count"], 0)

        sampled = base_evidence(
            kind="sampled_diagnostic", completion_ids=[0, 1, 0]
        )
        for role in ("baseline", "candidate"):
            run = run_for(sampled, role)
            prompt = prompt_for(run, 0)
            old_history = prompt["history_id"]
            new_tokens = list(reversed(prompt["prompt_token_ids"]))
            prompt["prompt_token_ids"] = new_tokens
            prompt["history_id"] = "raw-history-0-joint-sampled-SENTINEL"
            for obs in sampled["observations"]:
                if obs["run_id"] == run["run_id"] and obs["history_id"] == old_history:
                    obs["history_id"] = prompt["history_id"]
                    trace_for(sampled, obs)["prompt_token_ids"] = list(new_tokens)
                    obs["logprobs"]["history_token_ids"] = list(new_tokens) + list(
                        obs["response"]["completion_token_ids"]
                    )
        base_rows = [[0.7, 0.3], [0.7, 0.3], [0.7, 0.3]]
        prompt0_rows = [[0.4, 0.6], [0.7, 0.3], [0.7, 0.3]]
        prompt1_rows = [[0.7, 0.3], [0.7, 0.3], [0.4, 0.6]]
        for role in ("baseline", "candidate"):
            for prompt_index in (0, 1):
                for repeat in (0, 1):
                    rows = base_rows
                    if role == "candidate":
                        rows = prompt0_rows if prompt_index == 0 else prompt1_rows
                    self._set_rows(sampled, role, prompt_index, repeat, rows)
        v = verify(sampled)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("prompt_inventory_mismatch", v["reasons"])
        cc = v["conditional_check"]
        self.assertEqual(cc["paired_records"], 2)
        self.assertEqual(cc["aligned_positions"], 6)
        self.assertEqual(cc["mismatched_positions"], 2)
        self.assertEqual(cc["incomparable_pairs"], 2)
        self.assertEqual(cc["first_mismatch"]["zero_based_index"], 2)
        self.assertEqual(cc["first_mismatch"]["prompt_ordinal"], 1)

    def test_j76_04_observed_repeats_beyond_expected_seed_schedule(self):
        for kind in ("deterministic", "sampled_diagnostic"):
            with self.subTest(kind=kind):
                ev = base_evidence(kind=kind, repeats=3)
                expected = copy.deepcopy(ev.expected)
                expected["repeats"] = 2
                expected["repeat_seeds"] = expected["repeat_seeds"][:2]
                v = verify(ev, expected)
                self.assertEqual(v["status"], "FAIL", v)
                self.assertIn("repeat_count_mismatch", v["reasons"])
                rc, verdict, _ = run_cli_evidence(ev, expected=expected)
                self.assertEqual(rc, 1, verdict)
                self.assertEqual(verdict["status"], "FAIL", verdict)
                self.assertIn("repeat_count_mismatch", verdict["reasons"])
                self.assertNotIn("internal_error", verdict["reasons"])

    def test_j76_05_external_inventory_reversal_orders_first_termination(self):
        for kind in ("deterministic", "sampled_diagnostic"):
            with self.subTest(kind=kind):
                ev = base_evidence(kind=kind)
                expected = copy.deepcopy(ev.expected)
                expected["prompts"] = list(reversed(expected["prompts"]))
                for prompt_index in (0, 1):
                    obs = obs_for(ev, "candidate", prompt_index, 0)
                    obs["response"]["finish_reason"] = "stop"
                    trace_for(ev, obs)["finish_reason"] = "stop"
                v = verify(ev, expected)
                self.assertEqual(v["status"], "FAIL", v)
                first = v["termination_check"]["first_mismatch"]
                self.assertIsNotNone(first, v)
                self.assertEqual(first["prompt_ordinal"], 0)
                self.assertEqual(first["repeat"], 0)
                self.assertTrue(first["finish_reason_mismatch"])

    def test_j76_06_sampled_repeat_witness_includes_affected_role(self):
        witnesses = {}
        for target_role in ("baseline", "candidate"):
            with self.subTest(role=target_role):
                ev = base_evidence(kind="sampled_diagnostic")
                set_observation(
                    ev, target_role, 0, 0, [0, 1], [0.8, 0.3], max_tokens=2
                )
                v = verify(ev)
                self.assertEqual(v["status"], "FAIL", v)
                cc = v["conditional_check"]
                raw = cc["first_repeat_mismatch"]
                effective = cc["first_repeat_effective_mismatch"]
                self.assertIsNotNone(raw, cc)
                self.assertIsNotNone(effective, cc)
                self.assertEqual(raw["role"], target_role)
                self.assertEqual(effective["role"], target_role)
                self.assertEqual(raw["zero_based_index"], 0)
                self.assertEqual(effective["zero_based_index"], 0)
                witnesses[target_role] = (raw, effective)
        self.assertNotEqual(witnesses["baseline"], witnesses["candidate"])

    def test_j76_07_raw_and_effective_max_tv_tolerances_in_both_comparisons(self):
        tolerance = replay_gate.PROBABILITY_TOLERANCE
        tv_tolerance = replay_gate.TOTAL_VARIATION_TOLERANCE
        self.assertEqual(tolerance, 1e-6)
        self.assertEqual(tv_tolerance, 1e-6)

        for delta, expected_status in ((4e-7, "PASS"), (2e-6, "FAIL")):
            with self.subTest(paired_raw=delta):
                ev = base_evidence(
                    kind="sampled_diagnostic",
                    vocab_size=2,
                    completion_ids=[0],
                )
                for role in ("baseline", "candidate"):
                    probs = (
                        [0.5, 0.5]
                        if role == "baseline"
                        else [0.5 + delta, 0.5 - delta]
                    )
                    for prompt_index in (0, 1):
                        for repeat in (0, 1):
                            obs = obs_for(ev, role, prompt_index, repeat)
                            run = run_for(ev, role)
                            prompt = prompt_for(run, prompt_index)
                            obs["logprobs"] = _logprobs(
                                prompt["prompt_token_ids"],
                                obs["response"]["completion_token_ids"],
                                [probs[1]],
                            )
                v = verify(ev)
                self.assertEqual(v["status"], expected_status, v)
                if expected_status == "FAIL":
                    self.assertIn("conditional_probability_mismatch", v["reasons"])
                    cc = v["conditional_check"]
                    self.assertGreater(
                        cc["max_abs_probability_difference"], tolerance
                    )
                    self.assertGreater(
                        cc["max_total_variation_difference"], tv_tolerance
                    )

        ev = base_evidence(
            kind="sampled_diagnostic",
            vocab_size=4,
            completion_ids=[0],
        )
        base_probs = [0.25] * 4
        shifted_probs = [0.25 + 6e-7, 0.25 - 6e-7, 0.25 + 6e-7, 0.25 - 6e-7]
        for role in ("baseline", "candidate"):
            for prompt_index in (0, 1):
                for repeat in (0, 1):
                    obs = obs_for(ev, role, prompt_index, repeat)
                    run = run_for(ev, role)
                    prompt = prompt_for(run, prompt_index)
                    rows = base_probs if role == "baseline" else shifted_probs
                    obs["logprobs"] = _logprobs(
                        prompt["prompt_token_ids"],
                        obs["response"]["completion_token_ids"],
                        [0.5],
                        vocab_size=4,
                    )
                    obs["logprobs"]["positions"][0]["logprobs"] = [
                        math.log(value) for value in rows
                    ]
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("conditional_probability_mismatch", v["reasons"])
        cc = v["conditional_check"]
        self.assertLessEqual(cc["max_abs_probability_difference"], tolerance)
        self.assertGreater(cc["max_total_variation_difference"], tv_tolerance)
        self.assertLessEqual(
            cc["max_effective_abs_probability_difference"], tolerance
        )
        self.assertGreater(
            cc["max_effective_total_variation_difference"], tv_tolerance
        )
        self.assertGreater(cc["effective_mismatched_positions"], 0)

        ev = base_evidence(
            kind="sampled_diagnostic",
            vocab_size=2,
            completion_ids=[0],
            sampling_controls={"top_k": 1},
        )
        for role, token, p1 in (
            ("baseline", 0, 0.4999996),
            ("candidate", 1, 0.5000004),
        ):
            for prompt_index in (0, 1):
                for repeat in (0, 1):
                    set_observation(
                        ev,
                        role,
                        prompt_index,
                        repeat,
                        [token],
                        [p1],
                        max_tokens=1,
                    )
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("effective_distribution_mismatch", v["reasons"])
        cc = v["conditional_check"]
        self.assertLessEqual(cc["max_abs_probability_difference"], tolerance)
        self.assertLessEqual(
            cc["max_total_variation_difference"], tv_tolerance
        )
        self.assertGreater(
            cc["max_effective_abs_probability_difference"], tolerance
        )
        self.assertGreater(
            cc["max_effective_total_variation_difference"], tv_tolerance
        )

        ev = base_evidence(
            kind="sampled_diagnostic",
            vocab_size=4,
            completion_ids=[0],
        )
        for role in ("baseline", "candidate"):
            for prompt_index in (0, 1):
                for repeat, rows in (
                    (0, base_probs),
                    (1, shifted_probs),
                ):
                    obs = obs_for(ev, role, prompt_index, repeat)
                    run = run_for(ev, role)
                    prompt = prompt_for(run, prompt_index)
                    obs["logprobs"] = _logprobs(
                        prompt["prompt_token_ids"],
                        obs["response"]["completion_token_ids"],
                        [0.5],
                        vocab_size=4,
                    )
                    obs["logprobs"]["positions"][0]["logprobs"] = [
                        math.log(value) for value in rows
                    ]
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("conditional_repeat_mismatch", v["reasons"])
        cc = v["conditional_check"]
        self.assertLessEqual(
            cc["max_repeat_abs_probability_difference"], tolerance
        )
        self.assertGreater(
            cc["max_repeat_total_variation_difference"], tv_tolerance
        )
        self.assertGreater(cc["repeat_mismatched_positions"], 0)
        self.assertGreater(cc["repeat_effective_mismatched_positions"], 0)

        ev = base_evidence(
            kind="sampled_diagnostic",
            vocab_size=2,
            completion_ids=[0],
            sampling_controls={"top_k": 1},
        )
        for role in ("baseline", "candidate"):
            for prompt_index in (0, 1):
                set_observation(
                    ev,
                    role,
                    prompt_index,
                    0,
                    [0],
                    [0.4999996],
                    max_tokens=1,
                )
                set_observation(
                    ev,
                    role,
                    prompt_index,
                    1,
                    [1],
                    [0.5000004],
                    max_tokens=1,
                )
        v = verify(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("effective_repeat_mismatch", v["reasons"])
        cc = v["conditional_check"]
        self.assertLessEqual(
            cc["max_repeat_abs_probability_difference"], tolerance
        )
        self.assertLessEqual(
            cc["max_repeat_total_variation_difference"], tv_tolerance
        )
        self.assertGreater(cc["repeat_effective_mismatched_positions"], 0)

    def test_j76_08_offline_diagnostic_classification_retained(self):
        ev = base_evidence(kind="sampled_diagnostic")
        v = verify(ev)
        self.assertEqual(v["status"], "PASS", v)
        note = v["conditional_check"]["note"]
        self.assertIn("no finite-sample distribution claim", note)
        self.assertIn("offline diagnostic classification", note)
        self.assertIn("not a live sampler contract", note)
        limitations = " ".join(v["limitations"])
        self.assertIn("offline bounded JSON diagnostic only", limitations)
        self.assertIn("does not call a gateway or backend", limitations)
        self.assertIn("top_p", limitations)

class MutationSweepTests(unittest.TestCase):
    def test_single_record_mutations_never_pass(self):
        mutations = []

        def add(name, fn, kinds=("deterministic", "sampled_diagnostic")):
            mutations.append((name, fn, kinds))

        def change_obs_token(ev):
            obs = obs_for(ev, "candidate", 0, 0)
            token = obs["response"]["completion_token_ids"][0]
            obs["response"]["completion_token_ids"][0] = 1 - token

        add("obs_token", change_obs_token)

        def change_trace_token(ev):
            trace = trace_for(ev, obs_for(ev, "candidate", 0, 0))
            token = trace["completion_token_ids"][0]
            trace["completion_token_ids"][0] = 1 - token

        add("trace_token", change_trace_token)

        def change_finish(ev):
            obs = obs_for(ev, "candidate", 0, 0)
            obs["response"]["finish_reason"] = "stop"

        add("obs_finish", change_finish)

        def change_usage(ev):
            obs = obs_for(ev, "baseline", 0, 0)
            obs["response"]["usage"]["completion_tokens"] += 1
            obs["response"]["usage"]["total_tokens"] += 1

        add("obs_usage", change_usage)

        def change_repeat(ev):
            obs = obs_for(ev, "baseline", 0, 0)
            obs["repeat"] = 1

        add("obs_repeat", change_repeat)

        def change_slot(ev):
            ev2 = base_evidence(
                streams=(2, 2),
                spec_modes=("off", "off"),
                kind=ev["recipe"]["kind"]
                if ev["recipe"]["kind"] == "deterministic"
                else "sampled_diagnostic",
            )
            if ev is not ev2:
                obs_for(ev2, "candidate", 1, 0)["slot"] = 0
                v = verify(ev2)
                if v["status"] == "PASS":
                    raise AssertionError("slot mutation passed")
            obs_for(ev, "baseline", 0, 0)

        # handled directly below

        for role in ("baseline", "candidate"):
            for prompt_index in (0, 1):
                for repeat in (0, 1):
                    def make_obs_finish(role=role, pi=prompt_index, rep=repeat):
                        def fn(ev):
                            obs = obs_for(ev, role, pi, rep)
                            obs["response"]["finish_reason"] = "stop"
                        return fn

                    def make_logprob(role=role, pi=prompt_index, rep=repeat):
                        def fn(ev):
                            vec = obs_for(ev, role, pi, rep)["logprobs"]["positions"][0][
                                "logprobs"
                            ]
                            vec[0] = -0.1
                        return fn

                    def make_step_span(role=role, pi=prompt_index, rep=repeat):
                        def fn(ev):
                            step = trace_for(ev, obs_for(ev, role, pi, rep))["steps"][0]
                            step["committed_end"] -= 1
                        return fn

                    mutations.append(
                        (f"finish_{role}_{prompt_index}_{repeat}", make_obs_finish(), ("deterministic", "sampled_diagnostic"))
                    )
                    mutations.append(
                        (f"logprob_{role}_{prompt_index}_{repeat}", make_logprob(), ("sampled_diagnostic",))
                    )
                    mutations.append(
                        (f"span_{role}_{prompt_index}_{repeat}", make_step_span(), ("deterministic", "sampled_diagnostic"))
                    )

                    def make_obs_token(role=role, pi=prompt_index, rep=repeat):
                        def fn(ev):
                            obs = obs_for(ev, role, pi, rep)
                            obs["response"]["completion_token_ids"][0] ^= 1
                        return fn

                    def make_trace_token(role=role, pi=prompt_index, rep=repeat):
                        def fn(ev):
                            trace = trace_for(ev, obs_for(ev, role, pi, rep))
                            trace["completion_token_ids"][0] ^= 1
                        return fn

                    mutations.append(
                        (f"obs_token_{role}_{prompt_index}_{repeat}", make_obs_token(), ("deterministic", "sampled_diagnostic"))
                    )
                    mutations.append(
                        (f"trace_token_{role}_{prompt_index}_{repeat}", make_trace_token(), ("deterministic", "sampled_diagnostic"))
                    )

        def mutate_run_tokenizer(ev):
            run_for(ev, "candidate")["tokenizer"]["vocab_size"] += 1

        add("tokenizer_vocab", mutate_run_tokenizer)

        def mutate_run_model(ev):
            run_for(ev, "candidate")["model"]["model_id"] = "raw-other-model-SENTINEL"

        add("model_id", mutate_run_model)

        def mutate_effective(ev):
            run_for(ev, "candidate")["backend"]["effective"]["tier1_fusions"] = True

        add("effective_unintended", mutate_effective)

        def mutate_expected(ev):
            ev.expected["repeats"] += 1

        add("expected_repeats", mutate_expected)

        def mutate_expected_prompt(ev):
            ev.expected["prompts"][0]["history_id"] = "raw-history-other-SENTINEL"

        add("expected_prompt", mutate_expected_prompt)

        def mutate_recipe_intended(ev):
            ev["recipe"]["intended_differences"] = ["backend.build_sha256"]

        add("recipe_intended", mutate_recipe_intended)

        def mutate_step_paths(ev):
            step = trace_for(ev, obs_for(ev, "candidate", 0, 0))["steps"][0]
            step["paths"] = ["target_decode", "spec_draft"]

        add("step_paths", mutate_step_paths)

        def mutate_step_batch(ev):
            step = trace_for(ev, obs_for(ev, "baseline", 0, 0))["steps"][0]
            step["batch_size"] = 2

        add("step_batch", mutate_step_batch)

        def mutate_step_row(ev):
            step = trace_for(ev, obs_for(ev, "baseline", 0, 0))["steps"][0]
            step["row"] = 1

        add("step_row", mutate_step_row)

        def mutate_step_duplicate(ev):
            trace = trace_for(ev, obs_for(ev, "baseline", 0, 0))
            trace["steps"].append(copy.deepcopy(trace["steps"][-1]))

        add("step_duplicate", mutate_step_duplicate)

        def mutate_logprob_offset(ev):
            obs_for(ev, "candidate", 0, 0)["logprobs"]["positions"][0][
                "prefix_offset"
            ] += 1

        add("logprob_offset", mutate_logprob_offset, ("sampled_diagnostic",))

        def mutate_logprob_history(ev):
            obs_for(ev, "candidate", 0, 0)["logprobs"]["history_token_ids"][-1] = 999

        add("logprob_history", mutate_logprob_history, ("sampled_diagnostic",))

        def mutate_logprob_complete(ev):
            obs_for(ev, "candidate", 0, 0)["logprobs"]["complete"] = False

        add("logprob_complete", mutate_logprob_complete, ("sampled_diagnostic",))

        def mutate_sampling_control(ev):
            obs_for(ev, "candidate", 0, 0)["sampling"]["top_p"] = 0.5

        add("sampling_control", mutate_sampling_control)

        def mutate_sampling_out_of_domain(ev):
            obs_for(ev, "candidate", 0, 0)["sampling"]["frequency_penalty"] = 2.5

        add("sampling_domain", mutate_sampling_out_of_domain)

        checked = 0
        for name, mutate, kinds in mutations:
            for kind in kinds:
                with self.subTest(name=name, kind=kind):
                    ev = base_evidence(kind=kind)
                    mutate(ev)
                    v = verify(ev)
                    self.assertNotEqual(v["status"], "PASS", (name, kind, v))
                    self.assertTrue(v["reasons"], (name, kind, v))
                    checked += 1
        # standalone slot mutation
        for kind in ("deterministic", "sampled_diagnostic"):
            ev = base_evidence(kind=kind, streams=(2, 2))
            obs_for(ev, "candidate", 1, 0)["slot"] = 0
            v = verify(ev)
            self.assertEqual(v["status"], "INVALID", v)
            checked += 1
        self.assertGreater(checked, 100)


class F06NumericalRegressionTests(unittest.TestCase):
    """Adversarial regression tests for three numerical errors of the published
    d63 comparator: normalization that destroys strict rank, a min_p threshold
    decided in rounded log space, and an order-dependent total variation sum.

    Every assertion goes through the public verify path, so this class is red on
    the published file and green on the fixed copy.
    """

    RANK_VECTOR = [-1.0, -0.9999999999999999, -1.330892889761888]
    MIN_P_BASE = [-0.49648450649533293, -1.1896316870552783, -2.4418471603275536]
    TV_A = -0.6931471805599453
    TV_B = -0.6931491805619453
    TV_X = -19.33697147582652
    TV_Y = -19.336971482515377
    TV_Z = -19.33697147582655
    TV_W = -13.831639939856377
    TV_LEFT = [TV_A, TV_B, TV_X, TV_Y, TV_X, TV_Z, TV_W]
    TV_RIGHT = [TV_B, TV_A, TV_Y, TV_X, TV_Z, TV_X, TV_W]

    def _set_vector(self, ev, role, vector):
        for prompt_index in (0, 1):
            for repeat in (0, 1):
                obs = obs_for(ev, role, prompt_index, repeat)
                prompt = prompt_for(run_for(ev, role), prompt_index)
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

    def _finite_probabilities(self, vector):
        """Independent restatement of the gate's finite normalized mass."""
        total = math.fsum(math.exp(value) for value in vector)
        shift = math.log(total)
        return [math.exp(value - shift) for value in vector]

    def _full_controls(self, kind, overrides):
        controls = {
            "temperature": 0.0 if kind == "deterministic" else 0.7,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "stop": [],
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
        }
        controls.update(overrides)
        return controls

    def _oracle_support(self, vector, controls):
        """Exact small-vocabulary oracle over the same binary64 values.

        Ranking uses the recorded logprobs; every threshold is decided with
        Fraction (integer ratio) arithmetic, never with a rounded double.
        """
        probabilities = self._finite_probabilities(vector)
        if controls["temperature"] == 0.0:
            best = max(vector)
            return {min(i for i, value in enumerate(vector) if value == best)}
        order = sorted(range(len(vector)), key=lambda i: (-vector[i], i))
        support = set(range(len(vector)))
        if controls["top_k"] > 0:
            support &= set(order[: controls["top_k"]])
        if controls["top_p"] < 1.0:
            total = Fraction(0)
            for probability in probabilities:
                total += Fraction(probability)
            threshold = Fraction(controls["top_p"]) * total
            prefix = Fraction(0)
            selected = set()
            for index in order:
                selected.add(index)
                prefix += Fraction(probabilities[index])
                if prefix >= threshold:
                    break
            support &= selected
        if controls["min_p"] > 0.0:
            limit = Fraction(controls["min_p"]) * Fraction(max(probabilities))
            support = {i for i in support if Fraction(probabilities[i]) >= limit}
        return support

    def _verdict(self, kind, left, overrides, emitted, right=None):
        ev = base_evidence(
            kind=kind,
            vocab_size=len(left),
            prompt_token_sequences=([0, 1], [1, 0, 1]),
            completion_ids=[emitted],
            sampling_controls=dict(overrides),
        )
        self._set_vector(ev, "baseline", left)
        self._set_vector(ev, "candidate", left if right is None else right)
        return verify(ev)

    def test_f06_01_strict_rank_survives_normalization_greedy(self):
        for emitted, expected in ((1, "PASS"), (0, "INVALID")):
            with self.subTest(emitted=emitted):
                v = self._verdict("deterministic", self.RANK_VECTOR, {}, emitted)
                self.assertEqual(v["status"], expected, v)
                if expected == "INVALID":
                    self.assertIn("greedy_selection_mismatch", v["reasons"])

    def test_f06_02_strict_rank_survives_normalization_top_k_and_top_p(self):
        for overrides in ({"top_k": 1}, {"top_p": 0.1}):
            for emitted, expected in ((1, "PASS"), (0, "INVALID")):
                with self.subTest(overrides=overrides, emitted=emitted):
                    v = self._verdict(
                        "sampled_diagnostic", self.RANK_VECTOR, overrides, emitted
                    )
                    self.assertEqual(v["status"], expected, v)
                    if expected == "INVALID":
                        self.assertIn(
                            "sampled_selection_outside_support", v["reasons"]
                        )

    def test_f06_03_min_p_one_ulp_boundary_matches_integer_ratio_oracle(self):
        raised = list(self.MIN_P_BASE)
        raised[1] = math.nextafter(raised[1], math.inf)
        overrides = {"min_p": 0.5}
        controls = self._full_controls("sampled_diagnostic", overrides)
        base_support = self._oracle_support(self.MIN_P_BASE, controls)
        raised_support = self._oracle_support(raised, controls)
        # The two vectors differ by one ULP and must not share a verdict.
        self.assertNotIn(1, base_support)
        self.assertIn(1, raised_support)
        for name, vector, support in (
            ("base", self.MIN_P_BASE, base_support),
            ("raised", raised, raised_support),
        ):
            for emitted in range(len(vector)):
                with self.subTest(vector=name, emitted=emitted):
                    v = self._verdict(
                        "sampled_diagnostic", vector, overrides, emitted
                    )
                    expected = "PASS" if emitted in support else "INVALID"
                    self.assertEqual(v["status"], expected, v)
                    if expected == "INVALID":
                        self.assertIn(
                            "sampled_selection_outside_support", v["reasons"]
                        )

    def test_f06_04_total_variation_verdict_is_permutation_invariant(self):
        size = len(self.TV_LEFT)
        permutations = [tuple(range(size))]
        for i in range(size):
            for j in range(i + 1, size):
                perm = list(range(size))
                perm[i], perm[j] = perm[j], perm[i]
                permutations.append(tuple(perm))
        permutations.append(tuple(reversed(range(size))))
        left_p = self._finite_probabilities(self.TV_LEFT)
        right_p = self._finite_probabilities(self.TV_RIGHT)
        expected_tv = 0.5 * math.fsum(
            abs(a - b) for a, b in zip(left_p, right_p)
        )
        self.assertGreater(expected_tv, replay_gate.TOTAL_VARIATION_TOLERANCE)
        for perm in permutations:
            with self.subTest(perm=perm):
                left = [self.TV_LEFT[i] for i in perm]
                right = [self.TV_RIGHT[i] for i in perm]
                v = self._verdict("sampled_diagnostic", left, {}, 0, right=right)
                self.assertEqual(v["status"], "FAIL", v)
                self.assertIn("conditional_probability_mismatch", v["reasons"])
                check = v["conditional_check"]
                self.assertEqual(
                    check["max_total_variation_difference"], expected_tv, v
                )
                self.assertEqual(
                    check["max_effective_total_variation_difference"],
                    expected_tv,
                    v,
                )
                self.assertLessEqual(
                    check["max_abs_probability_difference"],
                    replay_gate.PROBABILITY_TOLERANCE,
                    v,
                )

    def test_f06_05_exact_small_vocabulary_oracle(self):
        def log_vector(probabilities):
            return [math.log(value) for value in probabilities]

        cases = (
            (log_vector([0.5, 0.25, 0.25]), {"top_p": 0.75}),
            (log_vector([0.4, 0.3, 0.2, 0.1]), {"top_k": 2}),
            (log_vector([0.4, 0.3, 0.2, 0.1]), {"min_p": 0.5}),
            (log_vector([0.34, 0.33, 0.33]), {"top_p": 0.6, "min_p": 0.5}),
            (log_vector([0.25, 0.25, 0.25, 0.25]), {"top_p": 0.5}),
            (log_vector([0.5, 0.5]), {"top_k": 1}),
            (log_vector([0.7, 0.2, 0.1]), {"top_p": 0.95, "top_k": 3, "min_p": 0.1}),
            (log_vector([0.6, 0.4]), {"min_p": 0.6}),
            (log_vector([0.9, 0.05, 0.03, 0.02]), {"top_p": 0.9, "min_p": 0.2}),
            (self.RANK_VECTOR, {"top_k": 2, "top_p": 0.9}),
        )
        for vector, overrides in cases:
            controls = self._full_controls("sampled_diagnostic", overrides)
            support = self._oracle_support(vector, controls)
            for emitted in range(len(vector)):
                with self.subTest(overrides=overrides, emitted=emitted):
                    v = self._verdict(
                        "sampled_diagnostic", vector, overrides, emitted
                    )
                    expected = "PASS" if emitted in support else "INVALID"
                    self.assertEqual(v["status"], expected, v)
                    if expected == "INVALID":
                        self.assertIn(
                            "sampled_selection_outside_support", v["reasons"]
                        )

if __name__ == "__main__":
    unittest.main(verbosity=2)
