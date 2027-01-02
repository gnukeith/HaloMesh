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


def _prompts():
    return [
        {
            "prompt_id": "raw-prompt-0-SENTINEL",
            "history_id": "raw-history-0-SENTINEL",
            "prompt_token_ids": [810001, 810002],
        },
        {
            "prompt_id": "raw-prompt-1-SENTINEL",
            "history_id": "raw-history-1-SENTINEL",
            "prompt_token_ids": [820001, 820002, 820003],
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


def _tokenizer():
    return {"tokenizer_id": RAW["tokenizer"], "tokenizer_sha256": TOKENIZER_SHA}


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


def _logprobs(prompt_ids, completion_ids, p1_values):
    positions = []
    prefix = list(prompt_ids)
    for p1 in p1_values:
        p0 = 1.0 - p1
        positions.append(
            {
                "prefix_token_ids": list(prefix),
                "candidates": [
                    {"token_id": 0, "logprob": math.log(p0)},
                    {"token_id": 1, "logprob": math.log(p1)},
                ],
            }
        )
        prefix.append(completion_ids[len(positions) - 1])
    return {"complete": True, "vocab_size": 2, "positions": positions}


def _paths_for(spec_mode):
    return ["target_decode", "spec_draft", "spec_verify"] if spec_mode == "on" else ["target_decode"]


def _step_counts(spec_mode):
    if spec_mode == "on":
        return {"drafts": 2, "accepted": 2, "rejected": 0}
    return {"drafts": 0, "accepted": 0, "rejected": 0}


def base_evidence(
    kind="deterministic",
    streams=(1, 1),
    repeats=2,
    spec_modes=("off", "off"),
    intended=(),
    with_logprobs=True,
    min_repeats=2,
):
    recipe = {
        "kind": kind,
        "intended_differences": list(intended),
        "min_repeats": min_repeats,
    }
    runs = []
    observations = []
    traces = []

    for side_index, (role, stream_count, spec_mode) in enumerate(
        [("baseline", streams[0], spec_modes[0]), ("candidate", streams[1], spec_modes[1])]
    ):
        run_id = RAW["run_b"] if role == "baseline" else RAW["run_c"]
        prompts = copy.deepcopy(_prompts())
        if stream_count > 1 and len(prompts) != stream_count:
            raise ValueError("fixture concurrent stream_count must equal prompt count")
        run = {
            "run_id": run_id,
            "role": role,
            "stream_count": stream_count,
            "repeats": repeats,
            "model": _model(),
            "tokenizer": _tokenizer(),
            "backend": _backend(spec_mode),
            "prompts": prompts,
        }
        runs.append(run)

        entries = []
        for repeat in range(repeats):
            for prompt_index, prompt in enumerate(prompts):
                if kind == "deterministic":
                    completion_ids = list(COMPLETION)
                    finish_reason = "length"
                    sampling = _sampling()
                else:
                    completion_ids = [0, 1]
                    finish_reason = "length"
                    sampling = _sampling(temperature=0.7, seed=7000 + repeat, max_tokens=2)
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
                    "sampling": sampling,
                    "response": {
                        "completion_token_ids": completion_ids,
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
                    )
                observations.append(obs)
                entries.append((repeat, prompt_index, prompt, obs))

        for entry in entries:
            repeat, prompt_index, prompt, obs = entry
            if stream_count == 1:
                batch = [obs]
                step_index = repeat * len(prompts) + prompt_index
            else:
                batch = [e[3] for e in entries if e[0] == repeat]
                batch.sort(key=lambda o: o["slot"])
                step_index = repeat
            order = [o["request_id"] for o in batch]
            row = order.index(obs["request_id"])
            step = {
                "step": step_index,
                "batch_size": len(order),
                "batch_order": order,
                "row": row,
                "paths": _paths_for(spec_mode),
                **_step_counts(spec_mode),
            }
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
                    "steps": [step],
                }
            )

    return {
        "schema": "halomesh.replay.evidence.v1",
        "recipe": recipe,
        "runs": runs,
        "observations": observations,
        "traces": traces,
    }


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


def serialize_side(ev, role):
    run = run_for(ev, role)
    prompt_index_by_id = {p["prompt_id"]: i for i, p in enumerate(run["prompts"])}
    for obs in [o for o in ev["observations"] if o["run_id"] == run["run_id"]]:
        trace = trace_for(ev, obs)
        old_step = trace["steps"][0]
        step_index = obs["repeat"] * len(run["prompts"]) + prompt_index_by_id[obs["prompt_id"]]
        trace["steps"] = [
            {
                **copy.deepcopy(old_step),
                "step": step_index,
                "batch_size": 1,
                "batch_order": [obs["request_id"]],
                "row": 0,
            }
        ]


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
            prompt["prompt_token_ids"], completion_ids, p1_values
        )


def run_cli_evidence(ev=None, *, raw_bytes=None):
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "evidence.json")
        if raw_bytes is not None:
            with open(path, "wb") as handle:
                handle.write(raw_bytes)
        else:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(ev, handle)
        out = io.StringIO()
        with redirect_stdout(out):
            rc = replay_gate.main([path])
        text = out.getvalue()
        return rc, json.loads(text), text


class DeterministicGateTests(unittest.TestCase):
    def test_valid_solo_deterministic_passes(self):
        v = replay_gate.verify_evidence(base_evidence())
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
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "PASS", v)
        self.assertEqual(v["measured"]["baseline_max_batch_size"], 1)
        self.assertEqual(v["measured"]["candidate_max_batch_size"], 2)
        self.assertEqual(v["measured"]["candidate_concurrent_witness_steps"], 2)

    def test_same_shape_repeat_divergence_fails(self):
        ev = base_evidence()
        set_completion(ev, "candidate", 0, 1, [910001, 919999, 910003], "length")
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("repeat_divergence", v["reasons"])
        self.assertEqual(
            v["divergences"]["candidate_repeats"]["earliest_token_difference"]["zero_based_index"],
            1,
        )

    def test_token_difference_index_reported_without_raw_ids(self):
        ev = base_evidence()
        set_completion(ev, "candidate", 0, 1, [910001, 919999, 910003], "length")
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "FAIL", v)
        paired = v["divergences"]["paired"]
        self.assertEqual(paired["earliest_token_difference"]["zero_based_index"], 1)
        self.assertIsNone(paired["earlier_termination"])
        self.assertEqual(paired["count"], 1)

    def test_earlier_termination_reported_separately(self):
        ev = base_evidence()
        set_completion(ev, "candidate", 0, 1, [910001], "stop")
        v = replay_gate.verify_evidence(ev)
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
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("batch_profile_mismatch", v["reasons"])

    def test_solo_mismatch_fails_when_repeats_stable(self):
        ev = base_evidence(
            streams=(1, 2),
            intended=("concurrency.stream_count",),
        )
        for repeat in (0, 1):
            set_completion(ev, "candidate", 0, repeat, [910001, 910002, 919999], "length")
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("paired_divergence", v["reasons"])
        self.assertNotIn("repeat_divergence", v["reasons"])
        self.assertEqual(
            v["divergences"]["paired"]["earliest_token_difference"]["zero_based_index"],
            2,
        )

    def test_single_repeat_is_inconclusive(self):
        ev = base_evidence(repeats=1)
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("insufficient_repeats", v["reasons"])

    def test_serialized_fake_concurrency_is_inconclusive(self):
        ev = base_evidence(
            streams=(1, 2),
            intended=("concurrency.stream_count",),
        )
        serialize_side(ev, "candidate")
        v = replay_gate.verify_evidence(ev)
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
        v = replay_gate.verify_evidence(ev)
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
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("batch_order_conflict", v["reasons"])

    def test_batch_size_order_mismatch_is_invalid(self):
        ev = base_evidence()
        trace_for(ev, obs_for(ev, "baseline", 0, 0))["steps"][0]["batch_size"] = 2
        v = replay_gate.verify_evidence(ev)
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
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("unstable_step_profile", v["reasons"])

    def test_solo_shared_batch_measured_fails(self):
        ev = base_evidence()
        obs0 = obs_for(ev, "baseline", 0, 0)
        obs1 = obs_for(ev, "baseline", 1, 0)
        order = [obs0["request_id"], obs1["request_id"]]
        for obs, row in ((obs0, 0), (obs1, 1)):
            step = trace_for(ev, obs)["steps"][0]
            step["step"] = 99
            step["batch_size"] = 2
            step["batch_order"] = list(order)
            step["row"] = row
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("solo_batch_mismatch", v["reasons"])

    def test_missing_coverage_is_inconclusive(self):
        ev = base_evidence()
        obs = obs_for(ev, "candidate", 1, 1)
        ev["observations"].remove(obs)
        ev["traces"].remove(trace_for(ev, obs))
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("incomplete_coverage", v["reasons"])

    def test_missing_trace_is_inconclusive(self):
        ev = base_evidence()
        obs = obs_for(ev, "candidate", 0, 0)
        ev["traces"].remove(trace_for(ev, obs))
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("trace_missing", v["reasons"])

    def test_trace_join_ambiguity_and_orphans_are_invalid(self):
        ev = base_evidence()
        trace = trace_for(ev, obs_for(ev, "baseline", 0, 0))
        ev["traces"].append(copy.deepcopy(trace))
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("duplicate_trace_key", v["reasons"])

        ev = base_evidence()
        trace = trace_for(ev, obs_for(ev, "baseline", 0, 0))
        trace["session_id"] = "raw-session-wrong-SENTINEL"
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("orphan_trace", v["reasons"])

    def test_duplicate_ids_are_invalid(self):
        ev = base_evidence()
        run = run_for(ev, "candidate")
        run["run_id"] = run_for(ev, "baseline")["run_id"]
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("duplicate_run", v["reasons"])

        ev = base_evidence()
        obs0 = obs_for(ev, "baseline", 0, 0)
        obs1 = obs_for(ev, "baseline", 1, 0)
        obs1["request_id"] = obs0["request_id"]
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("duplicate_request_id", v["reasons"])

        ev = base_evidence()
        obs0 = obs_for(ev, "baseline", 0, 0)
        obs1 = obs_for(ev, "baseline", 1, 0)
        obs1["session_id"] = obs0["session_id"]
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("duplicate_session_id", v["reasons"])

    def test_missing_ids_and_text_only_records_rejected(self):
        ev = base_evidence()
        del obs_for(ev, "baseline", 0, 0)["prompt_id"]
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("missing_field", v["reasons"])

        ev = base_evidence()
        obs = obs_for(ev, "baseline", 0, 0)
        del obs["response"]["completion_token_ids"]
        obs["response"]["content"] = "text-only shadow record"
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("missing_field", v["reasons"])

        ev = base_evidence()
        obs = obs_for(ev, "baseline", 0, 0)
        obs["history_id"] = "raw-history-wrong-SENTINEL"
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("history_mismatch", v["reasons"])

        ev = base_evidence()
        trace = trace_for(ev, obs_for(ev, "baseline", 0, 0))
        trace["prompt_token_ids"] = [1, 2]
        v = replay_gate.verify_evidence(ev)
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
                v = replay_gate.verify_evidence(ev)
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
                v = replay_gate.verify_evidence(ev)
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
        v = replay_gate.verify_evidence(ev)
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
        v = replay_gate.verify_evidence(ev)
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
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("prompt_identity_mismatch", v["reasons"])
        self.assertIn("prompts.prompt_token_ids", v["diff_fields"])

    def test_repeat_count_mismatch_fails(self):
        ev = base_evidence()
        run_for(ev, "candidate")["repeats"] = 3
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("unintended_difference", v["reasons"])
        self.assertIn("repeats", v["diff_fields"])

    def test_sampling_control_mismatch_fails(self):
        ev = base_evidence()
        obs = obs_for(ev, "candidate", 0, 0)
        obs["sampling"]["top_p"] = 0.9
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("sampling_mismatch", v["reasons"])
        self.assertIn("sampling.top_p", v["diff_fields"])

    def test_intended_backend_differences_are_exact(self):
        ev = base_evidence()
        run_for(ev, "candidate")["backend"]["build_sha256"] = "f" * 64
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("unintended_difference", v["reasons"])
        self.assertIn("backend.build_sha256", v["diff_fields"])

        ev = base_evidence(intended=("backend.build_sha256",))
        run_for(ev, "candidate")["backend"]["build_sha256"] = "f" * 64
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "PASS", v)

        ev = base_evidence(intended=("backend.build_sha256",))
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("unrealized_intended_difference", v["reasons"])

        ev = base_evidence(intended=("backend.effective.hip_graphs",))
        run_for(ev, "candidate")["backend"]["effective"]["hip_graphs"] = True
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "PASS", v)

    def test_protected_or_unknown_intended_paths_invalid(self):
        for path in ("model.weights_sha256", "sampling.temperature", "backend.effective.nope"):
            with self.subTest(path=path):
                ev = base_evidence(intended=(path,))
                v = replay_gate.verify_evidence(ev)
                self.assertEqual(v["status"], "INVALID", v)
                self.assertIn("intended_difference_invalid", v["reasons"])

    def test_spec_mode_path_witness_and_rollback(self):
        intended = ("backend.effective.spec_mode", "backend.effective.spec_max_drafts")
        ev = base_evidence(spec_modes=("off", "on"), intended=intended)
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "PASS", v)
        self.assertTrue(v["measured"]["spec_paths_verified"])

        ev = base_evidence(spec_modes=("off", "on"), intended=intended)
        for obs in [o for o in ev["observations"] if o["run_id"] == RAW["run_c"]]:
            step = trace_for(ev, obs)["steps"][0]
            step["paths"] = ["target_decode"]
            step["drafts"] = step["accepted"] = step["rejected"] = 0
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("missing_spec_path_witness", v["reasons"])

        ev = base_evidence()
        step = trace_for(ev, obs_for(ev, "candidate", 0, 0))["steps"][0]
        step["paths"] = ["target_decode", "spec_draft", "spec_verify"]
        step["drafts"] = 2
        step["accepted"] = 2
        step["rejected"] = 0
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("spec_path_mode_mismatch", v["reasons"])

        ev = base_evidence(spec_modes=("off", "on"), intended=intended)
        step = trace_for(ev, obs_for(ev, "candidate", 0, 0))["steps"][0]
        step["accepted"] = 1
        step["rejected"] = 1
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("spec_path_count_mismatch", v["reasons"])

        ev = base_evidence(spec_modes=("off", "on"), intended=intended)
        for obs in [o for o in ev["observations"] if o["run_id"] == RAW["run_c"]]:
            step = trace_for(ev, obs)["steps"][0]
            step["accepted"] = 1
            step["rejected"] = 1
            step["paths"] = ["target_decode", "spec_draft", "spec_verify", "spec_rollback"]
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "PASS", v)


class SampledDiagnosticTests(unittest.TestCase):
    def test_valid_aligned_complete_conditionals_passes(self):
        ev = base_evidence(kind="sampled_diagnostic")
        v = replay_gate.verify_evidence(ev)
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
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("missing_complete_logprobs", v["reasons"])

    def test_nan_and_inf_logprobs_rejected_quickly(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad):
                ev = base_evidence(kind="sampled_diagnostic")
                obs_for(ev, "candidate", 0, 0)["logprobs"]["positions"][0][
                    "candidates"
                ][0]["logprob"] = bad
                started = time.monotonic()
                v = replay_gate.verify_evidence(ev)
                elapsed = time.monotonic() - started
                self.assertEqual(v["status"], "INVALID", v)
                self.assertIn("non_finite_number", v["reasons"])
                self.assertLess(elapsed, 1.0)

    def test_invalid_or_incomplete_logprobs_rejected(self):
        cases = []

        def missing_candidate(ev):
            obs_for(ev, "candidate", 0, 0)["logprobs"]["positions"][0][
                "candidates"
            ].pop()

        cases.append((missing_candidate, "invalid_logprob_support"))

        def unsorted_support(ev):
            cands = obs_for(ev, "candidate", 0, 0)["logprobs"]["positions"][0][
                "candidates"
            ]
            cands[0]["token_id"], cands[1]["token_id"] = 1, 0

        cases.append((unsorted_support, "invalid_logprob_support"))

        def positive(ev):
            obs_for(ev, "candidate", 0, 0)["logprobs"]["positions"][0][
                "candidates"
            ][0]["logprob"] = 0.1

        cases.append((positive, "invalid_logprob_value"))

        def bad_sum(ev):
            cands = obs_for(ev, "candidate", 0, 0)["logprobs"]["positions"][0][
                "candidates"
            ]
            cands[0]["logprob"] = -10.0
            cands[1]["logprob"] = -10.0

        cases.append((bad_sum, "invalid_logprob_distribution"))

        def bad_prefix(ev):
            obs_for(ev, "candidate", 0, 0)["logprobs"]["positions"][0][
                "prefix_token_ids"
            ].append(999999)

        cases.append((bad_prefix, "invalid_logprob_prefix"))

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
                v = replay_gate.verify_evidence(ev)
                self.assertEqual(v["status"], "INVALID", v)
                self.assertIn(reason, v["reasons"])

    def test_invalid_logprobs_present_in_deterministic_rejected(self):
        ev = base_evidence()
        obs_for(ev, "baseline", 0, 0)["logprobs"] = {
            "complete": False,
            "vocab_size": 2,
            "positions": [],
        }
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("incomplete_logprobs", v["reasons"])

    def test_pooled_marginals_hide_opposite_conditionals_fails(self):
        ev = base_evidence(kind="sampled_diagnostic")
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
        v = replay_gate.verify_evidence(ev)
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
        v = replay_gate.verify_evidence(ev)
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
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INCONCLUSIVE", v)
        self.assertIn("unaligned_conditionals", v["reasons"])

    def test_diagnostic_does_not_require_finite_sample_token_equality(self):
        ev = base_evidence(kind="sampled_diagnostic")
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
        v = replay_gate.verify_evidence(ev)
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
                v = replay_gate.verify_evidence(ev)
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
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("sampling_mismatch", v["reasons"])
        self.assertIn("sampling.seed", v["diff_fields"])

        ev = base_evidence(kind="sampled_diagnostic")
        for obs in ev["observations"]:
            if obs["repeat"] == 1:
                obs["sampling"]["seed"] = 7000
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "FAIL", v)
        self.assertIn("sampling_schedule_mismatch", v["reasons"])
        self.assertIn("sampling.seed", v["diff_fields"])

        ev = base_evidence(kind="sampled_diagnostic")
        for obs in ev["observations"]:
            if obs["repeat"] == 1:
                obs["sampling"]["seed"] = None
        v = replay_gate.verify_evidence(ev)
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
        v = replay_gate.verify_evidence(ev)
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
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("duplicate_coverage", v["reasons"])

        ev = base_evidence(streams=(1, 2), intended=("concurrency.stream_count",))
        obs_for(ev, "candidate", 1, 0)["slot"] = 0
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("duplicate_slot", v["reasons"])

        ev = base_evidence(streams=(1, 2), intended=("concurrency.stream_count",))
        obs_for(ev, "candidate", 0, 1)["slot"] = 1
        obs_for(ev, "candidate", 1, 1)["slot"] = 0
        v = replay_gate.verify_evidence(ev)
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
            trace["steps"].append(copy.deepcopy(trace["steps"][0]))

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
        v = replay_gate.verify_evidence(ev)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("concurrent_prompt_count_mismatch", v["reasons"])

        for mutate, reason in cases:
            with self.subTest(reason=reason):
                ev = base_evidence()
                mutate(ev)
                v = replay_gate.verify_evidence(ev)
                self.assertEqual(v["status"], "INVALID", v)
                self.assertIn(reason, v["reasons"])

    def test_nonfinite_direct_verification_does_not_hang(self):
        ev = base_evidence()
        obs_for(ev, "baseline", 0, 0)["sampling"]["temperature"] = float("nan")
        started = time.monotonic()
        v = replay_gate.verify_evidence(ev)
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertEqual(v["status"], "INVALID", v)
        self.assertIn("non_finite_number", v["reasons"])

    def test_direct_cli_entrypoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "evidence.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(base_evidence(), handle)
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay_gate.py")
            proc = subprocess.run(
                [sys.executable, "-B", script, path],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        verdict = json.loads(proc.stdout)
        self.assertEqual(verdict["status"], "PASS")
        self.assertEqual(proc.stderr, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
