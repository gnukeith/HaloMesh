#!/usr/bin/env python3
"""OFFLINE ONLY: strict equal-output / regression gate for frozen prompt10 ABBA blocks.

This development-only checker reads the frozen prompt10 fixture schema and read-only
hmprobe result directories (JSON metrics artifacts only). It never runs a model, starts
a service, contacts a node, or reads prompt/response text. It validates complete ABBA
blocks (A,B,B,A), strict output identity, host/build/settings identity, warmup
completeness and per-shape metrics, then invokes the existing engine-perf-integrity
perf_gate.py separately for every homogeneous prompt shape.

Actual qualification needs at least 3 ABBA blocks (6 observations per arm) per shape.
The gate therefore invokes perf_gate.py with --min-runs 6 and --max-regression 0.
Self-pairing a dataset with itself is accepted only when explicitly labelled
"synthetic-self-pair" and is never reported as a qualification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

HOSTS = ("compute-node-1", "compute-node-2", "compute-node-3")
LENGTHS = (3975, 4096, 7925, 8192, 32768, 65536, 69650, 131068)
EDGES = (127, 128, 129, 511, 512, 513, 4095, 4097, 4352, 6529, 8191, 8193, 9000)
WARM = (129, 4096, 8192, 32768)
SUITE_TESTS = {
    "cold": ("cold_3975", "cold_4096", "cold_7925", "cold_8192"),
    "long": ("cold_32768", "cold_65536", "cold_69650"),
}
EXPECTED_FROZEN_KEYS = (
    {f"cold_{n}" for n in LENGTHS}
    | {f"edge_{n}" for n in EDGES}
    | {f"warm_{n}" for n in WARM}
    | {f"ref_{n}" for n in WARM}
)
HASH = re.compile(r"[0-9a-f]{64}\Z")
HMPROBE = re.compile(r"hmprobe-[0-9a-f]{16}\Z")
MIN_BLOCKS = 3
MIN_RUNS_PER_ARM = 2 * MIN_BLOCKS
ARMS = ("A", "B")
BLOCK_ORDER = ("A", "B", "B", "A")
DEFAULT_PERF_GATE = Path.home() / ".local/share/halomesh/checks/engine-perf-integrity/scripts/perf_gate.py"
MATCH_KEYS = "model,quant,batch,prompt_tokens,gen_tokens,cap,suite,test,fixture_digest"
PERF_METRICS = (
    ("client_ttft_ms", "lower"),
    ("engine_ttft_ms", "lower"),
    ("gpu_prefill_ms", "lower"),
    ("client_engine_gap_ms", "lower"),
    ("client_gpu_prefill_gap_ms", "lower"),
    ("prefill_tok_s", "higher"),
    ("gpu_prefill_tok_s", "higher"),
)
REPORT_METRICS = (
    "client_ttft_ms",
    "engine_ttft_ms",
    "gpu_prefill_ms",
    "client_engine_gap_ms",
    "client_gpu_prefill_gap_ms",
    "prefill_tok_s",
    "gpu_prefill_tok_s",
    "queue_ms",
)
TURN_REQUIRED = {
    "client_content", "emitted_ns", "end", "enqueue_ns", "eos", "finish",
    "first_step_ns", "grade", "guard", "image_count", "image_tokens",
    "model_input", "ordinal", "owner", "seq", "start", "token_sha", "tools",
    "usage", "visible_sha",
}
REQUIRED_HOST_KEYS = {
    "compute-node-1": {"act.py", "client.py", "halomesh-control-plane", "libhalomesh_runtime.so",
             "node.py", "quality.py", "settings.json", "world.py"},
    "compute-node-2": {"halomesh_worker", "libhalomesh_runtime.so", "node.py", "settings.json"},
    "compute-node-3": {"halomesh_worker", "libhalomesh_runtime.so", "node.py", "settings.json"},
}


class GateError(Exception):
    """Validation or gate failure (exit 1)."""


def fail(message: str) -> None:
    raise GateError(message)


def is_int(value) -> bool:
    return type(value) is int


def is_hex(value) -> bool:
    return type(value) is str and HASH.fullmatch(value) is not None


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest_json(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_finite(value, where: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        fail(f"non-finite number in {where}")
    if isinstance(value, dict):
        for key, item in value.items():
            _reject_finite(item, where)
    elif isinstance(value, list):
        for item in value:
            _reject_finite(item, where)


def parse_json(raw: bytes, where: str):
    def no_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                fail(f"duplicate JSON key {key!r} in {where}")
            result[key] = value
        return result

    def no_constant(token):
        fail(f"non-finite JSON constant {token!r} in {where}")

    try:
        value = json.loads(raw, object_pairs_hook=no_duplicates, parse_constant=no_constant)
    except GateError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        fail(f"invalid JSON in {where}: {exc}")
    _reject_finite(value, where)
    return value


def load_json(path: Path):
    try:
        raw = path.read_bytes()
    except OSError as exc:
        fail(f"cannot read {path}: {exc}")
    return parse_json(raw, str(path)), hashlib.sha256(raw).hexdigest()


def validate_frozen(path: Path):
    frozen, digest = load_json(path)
    if type(frozen) is not dict:
        fail(f"frozen schema is not an object: {path}")
    missing = sorted(EXPECTED_FROZEN_KEYS - set(frozen))
    extra = sorted(set(frozen) - EXPECTED_FROZEN_KEYS)
    if missing or extra:
        fail(f"frozen schema key mismatch (missing={missing}, extra={extra})")
    for name, entry in frozen.items():
        if type(entry) is not dict or set(entry) != {"body", "cap", "digest", "sizes"}:
            fail(f"frozen entry {name} has invalid fields")
        if not is_hex(entry["digest"]):
            fail(f"frozen entry {name} has invalid digest")
        if not is_int(entry["cap"]) or entry["cap"] <= 0:
            fail(f"frozen entry {name} has invalid cap")
        sizes = entry["sizes"]
        body = entry["body"]
        if type(sizes) is not list or not sizes or any(not is_int(n) or n <= 0 for n in sizes):
            fail(f"frozen entry {name} has invalid sizes")
        if type(body) is not list or len(body) != len(sizes) or any(not is_hex(h) for h in body):
            fail(f"frozen entry {name} has invalid body hashes")
        if name.startswith("cold_"):
            n = int(name.split("_", 1)[1])
            if sizes != [n] or entry["cap"] != 4:
                fail(f"frozen cold entry {name} has unexpected sizes/cap")
        elif name.startswith("edge_"):
            n = int(name.split("_", 1)[1])
            if sizes != [n] or entry["cap"] != 16:
                fail(f"frozen edge entry {name} has unexpected sizes/cap")
        elif name.startswith("warm_"):
            n = int(name.split("_", 1)[1])
            if len(sizes) != 3 or sizes[0] != n or sizes[1] != n or entry["cap"] != 64:
                fail(f"frozen warmup entry {name} is incomplete")
        elif name.startswith("ref_"):
            n = int(name.split("_", 1)[1])
            warm = frozen.get(f"warm_{n}")
            if type(warm) is not dict or len(sizes) != 1 or sizes[0] != warm["sizes"][2] or entry["cap"] != 64:
                fail(f"frozen warmup reference {name} is incomplete")
        else:
            fail(f"unexpected frozen entry {name}")
    if len({entry["digest"] for entry in frozen.values()}) != len(frozen):
        fail("frozen schema digests are not unique")
    return frozen, digest


def validate_batches(batches, where: str):
    if type(batches) is not dict or not batches:
        fail(f"{where}: batches must be a non-empty object")
    for key, item in batches.items():
        if type(item) is not list or len(item) != 4:
            fail(f"{where}: batch {key} must have 4 fields")
        wait, begin, end, slots = item
        if not all(is_int(x) and x >= 0 for x in (wait, begin, end)):
            fail(f"{where}: batch {key} timestamps must be non-negative integers")
        if not wait <= begin <= end:
            fail(f"{where}: batch {key} timestamps are not monotonic")
        if type(slots) is not list:
            fail(f"{where}: batch {key} slots must be a list")
        for slot in slots:
            if type(slot) is not list or len(slot) != 4:
                fail(f"{where}: batch {key} slot must have 4 fields")
            if not all(is_int(x) and x >= 0 for x in slot):
                fail(f"{where}: batch {key} slot fields must be non-negative integers")
            if slot[0] <= 0:
                fail(f"{where}: batch {key} has invalid seq")


def output_identity(turn):
    return {
        "model_input": turn["model_input"],
        "visible_sha": turn["visible_sha"],
        "token_sha": turn["token_sha"],
        "image_count": turn["image_count"],
        "tools": turn["tools"],
        "grade": turn["grade"],
        "finish": turn["finish"],
        "eos": turn["eos"],
        "usage": {k: v for k, v in turn["usage"].items() if k != "prompt_tokens_details"},
        "cached": turn["usage"]["prompt_tokens_details"]["cached_tokens"],
    }


def validate_turn(turn, ordinal: int, n: int, body: str, cap: int, batches, where: str):
    if type(turn) is not dict:
        fail(f"{where}: turn {ordinal} is not an object")
    missing = sorted(TURN_REQUIRED - set(turn))
    if missing:
        fail(f"{where}: turn {ordinal} is missing {missing}")
    if not is_int(turn["ordinal"]) or turn["ordinal"] != ordinal:
        fail(f"{where}: turn ordinal mismatch")
    if not is_int(turn["owner"]) or turn["owner"] != 0:
        fail(f"{where}: turn owner must be 0")
    if not is_int(turn["seq"]) or turn["seq"] <= 0:
        fail(f"{where}: invalid turn seq")
    if turn["model_input"] != body:
        fail(f"{where}: model_input does not match frozen body digest")
    for key in ("visible_sha", "token_sha"):
        if not is_hex(turn[key]):
            fail(f"{where}: invalid {key}")
    if turn["image_count"] != 0 or turn["image_tokens"] != 0 or turn["tools"] != 0:
        fail(f"{where}: cold prompt10 turn must have no images or tools")
    if turn["finish"] not in ("stop", "length"):
        fail(f"{where}: invalid finish")
    if not is_int(turn["eos"]) or turn["eos"] not in (0, 1):
        fail(f"{where}: invalid eos")
    guard = turn["guard"]
    if type(guard) is not list or len(guard) != 6 or any(not is_int(x) for x in guard):
        fail(f"{where}: invalid guard record")
    if guard[2:] != [0, 2, 0, 0]:
        fail(f"{where}: guard record does not match frozen cold shape")
    if type(turn["grade"]) is not dict:
        fail(f"{where}: grade must be an object")

    usage = turn["usage"]
    if type(usage) is not dict:
        fail(f"{where}: usage must be an object")
    required_usage = {"prompt_tokens", "completion_tokens", "total_tokens",
                      "prompt_tokens_details", "completion_tokens_details"}
    if not required_usage.issubset(usage):
        fail(f"{where}: usage is incomplete")
    emitted = turn["emitted_ns"]
    if type(emitted) is not list or not emitted or any(not is_int(x) or x <= 0 for x in emitted):
        fail(f"{where}: emitted_ns must be positive integers")
    if any(not emitted[i] < emitted[i + 1] for i in range(len(emitted) - 1)):
        fail(f"{where}: emitted_ns is not strictly increasing")
    prompt_tokens = usage["prompt_tokens"]
    completion = usage["completion_tokens"]
    total = usage["total_tokens"]
    if not all(is_int(x) for x in (prompt_tokens, completion, total)):
        fail(f"{where}: usage token counts must be integers")
    if prompt_tokens != n or total != prompt_tokens + completion:
        fail(f"{where}: usage token counts mismatch")
    if not (0 < len(emitted) <= completion <= cap) or completion != len(emitted) + turn["eos"]:
        fail(f"{where}: completion count mismatch or cap exceeded")
    details = usage["prompt_tokens_details"]
    if type(details) is not dict or not is_int(details.get("cached_tokens")):
        fail(f"{where}: prompt_tokens_details.cached_tokens missing")
    cached = details["cached_tokens"]
    if cached != 0:
        fail(f"{where}: cold request unexpectedly cached {cached} prompt tokens")
    if type(usage["completion_tokens_details"]) is not dict:
        fail(f"{where}: completion_tokens_details must be an object")

    start = turn["start"]
    enqueue = turn["enqueue_ns"]
    first_step = turn["first_step_ns"]
    end = turn["end"]
    if not all(is_int(x) and x > 0 for x in (start, enqueue, first_step, end)):
        fail(f"{where}: invalid timing fields")
    if not start <= enqueue <= first_step <= emitted[0]:
        fail(f"{where}: timing order is invalid")
    if emitted[-1] > end:
        fail(f"{where}: emission after end")
    client = turn["client_content"]
    if type(client) is not list or not client or any(not is_int(x) or x <= 0 for x in client):
        fail(f"{where}: client_content must be positive timestamps")
    if any(not client[i] <= client[i + 1] for i in range(len(client) - 1)):
        fail(f"{where}: client_content is not monotonic")
    if client[0] <= start:
        fail(f"{where}: non-positive client TTFT")

    validate_batches(batches, where)
    seq = turn["seq"]
    slotrows = []
    for key, batch in batches.items():
        begin, finish, slots = batch[1], batch[2], batch[3]
        if begin < enqueue or begin > emitted[0]:
            continue
        for slot in slots:
            if slot[0] == seq and slot[1] == 1:
                slotrows.append((batch, slot))
    rows = sum(slot[2] for _, slot in slotrows)
    elapsed = sum(batch[2] - batch[1] for batch, _ in slotrows)
    if ordinal == 0 and rows != n:
        fail(f"{where}: cold prefill rows {rows} != prompt tokens {n}")
    if rows <= 0 or elapsed <= 0:
        fail(f"{where}: missing or non-positive prefill span")

    delay = emitted[0] - start
    metrics = {
        "request": n,
        "raw_client_ttft_ms": (client[0] - start) / 1e6,
        "engine_ttft_ms": delay / 1e6,
        "queue_ms": (first_step - enqueue) / 1e6,
        "emitted": len(emitted),
        "cached": cached,
        "rows": rows,
        "prefill_steps": len(slotrows),
        "rate": 1e9 * n / delay,
        "step_rate": 1e9 * rows / elapsed,
        "prefill_ms": elapsed / 1e6,
        "step_shape": [slot[2] for _, slot in slotrows],
    }
    for key, value in metrics.items():
        if isinstance(value, float) and not math.isfinite(value):
            fail(f"{where}: non-finite metric {key}")
    metrics["client_ttft_ms"] = metrics["raw_client_ttft_ms"]
    metrics["gpu_prefill_ms"] = metrics["prefill_ms"]
    metrics["prefill_tok_s"] = metrics["rate"]
    metrics["gpu_prefill_tok_s"] = metrics["step_rate"]
    metrics["client_engine_gap_ms"] = metrics["client_ttft_ms"] - metrics["engine_ttft_ms"]
    metrics["client_gpu_prefill_gap_ms"] = metrics["client_ttft_ms"] - metrics["gpu_prefill_ms"]
    return metrics, output_identity(turn)


def validate_prompt_check(path: Path, suite: str, expected: dict) -> str:
    if not path.exists():
        return ""
    check, digest = load_json(path)
    if type(check) is not dict or set(check) != {"rows", "different"}:
        fail(f"{path}: invalid prompt-check fields")
    if check["different"] != []:
        fail(f"{path}: prompt-check reported differing outputs {check['different']}")
    if type(check["rows"]) is not dict or set(check["rows"]) != set(SUITE_TESTS[suite]):
        fail(f"{path}: prompt-check rows do not match suite")
    for test in SUITE_TESTS[suite]:
        rows = check["rows"][test]
        if type(rows) is not list or len(rows) != 1 or type(rows[0]) is not dict:
            fail(f"{path}: prompt-check row shape mismatch for {test}")
        got = rows[0]
        want = expected[test]
        base_keys = {"request", "raw_client_ttft_ms", "engine_ttft_ms", "queue_ms", "emitted",
                     "cached", "rows", "prefill_steps", "rate", "step_rate", "prefill_ms", "step_shape"}
        if set(got) != base_keys:
            fail(f"{path}: prompt-check fields mismatch for {test}")
        for key in base_keys:
            a, b = got[key], want[key]
            if isinstance(b, float):
                if not isinstance(a, (int, float)) or not math.isfinite(a) or not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9):
                    fail(f"{path}: prompt-check {test}.{key} does not match recomputation")
            elif a != b:
                fail(f"{path}: prompt-check {test}.{key} does not match recomputation")
    return digest


def validate_run(run_dir: Path, suite: str, frozen: dict, frozen_sha: str, cache: dict):
    run_dir = run_dir.resolve()
    key = str(run_dir)
    if key in cache:
        return cache[key]
    if not run_dir.is_dir():
        fail(f"result directory missing: {run_dir}")
    name = run_dir.name
    if HMPROBE.fullmatch(name) is None:
        fail(f"result directory name is not hmprobe-<16 hex>: {run_dir}")

    experiment, experiment_sha = load_json(run_dir / "experiment.json")
    if type(experiment) is not dict or set(experiment) != {"root", "kind", "source"}:
        fail(f"{run_dir}: invalid experiment.json fields")
    if experiment["root"] != f"/var/tmp/{name}" or experiment["kind"] != "gateway":
        fail(f"{run_dir}: experiment root/kind mismatch")
    if type(experiment["source"]) is not str or not Path(experiment["source"]).is_absolute():
        fail(f"{run_dir}: experiment source must be an absolute path string")
    source = experiment["source"]

    plan, plan_sha = load_json(run_dir / "plan.json")
    if type(plan) is not dict or set(plan) != {"routes", "arm", "dfly", "settings", "trials", "vision_wmma"}:
        fail(f"{run_dir}: invalid plan.json fields")
    if plan["routes"] is not False or plan["dfly"] is not True or plan["vision_wmma"] != 0:
        fail(f"{run_dir}: plan routes/dfly/vision_wmma not prompt10 target-only")
    if type(plan["arm"]) is not str or not plan["arm"]:
        fail(f"{run_dir}: plan arm missing")
    settings = plan["settings"]
    if type(settings) is not dict or any(type(k) is not str or type(v) is not str for k, v in settings.items()):
        fail(f"{run_dir}: plan settings must be string pairs")
    settings_sha = hashlib.sha256(json.dumps(settings).encode()).hexdigest()
    tests = SUITE_TESTS[suite]
    trials = plan["trials"]
    if type(trials) is not list or len(trials) != len(tests):
        fail(f"{run_dir}: plan trial count mismatch")
    for index, (test, item) in enumerate(zip(tests, trials)):
        if type(item) is not list or len(item) != 2 or item[0] != test or item[1] != frozen[test]["digest"]:
            fail(f"{run_dir}: plan trial {index} does not match frozen fixture")

    host_hashes = {}
    host_sha_digests = {}
    for host in HOSTS:
        path = run_dir / f"{host}.sha256"
        hashes, sha = load_json(path)
        if type(hashes) is not dict or not REQUIRED_HOST_KEYS[host].issubset(hashes):
            fail(f"{path}: missing required identity hashes")
        if any(type(k) is not str or not is_hex(v) for k, v in hashes.items()):
            fail(f"{path}: invalid identity hash")
        if hashes["settings.json"] != settings_sha:
            fail(f"{path}: settings.json hash does not match plan.json settings")
        host_hashes[host] = hashes
        host_sha_digests[host] = sha
    node_hashes = {host_hashes[h]["node.py"] for h in HOSTS}
    runtime_hashes = {host_hashes[h]["libhalomesh_runtime.so"] for h in HOSTS}
    if len(node_hashes) != 1:
        fail(f"{run_dir}: node.py hash differs across hosts")
    if len(runtime_hashes) != 1:
        fail(f"{run_dir}: runtime hash differs across hosts")
    if host_hashes["compute-node-2"]["halomesh_worker"] != host_hashes["compute-node-3"]["halomesh_worker"]:
        fail(f"{run_dir}: worker hash differs across workers")

    error_digests = {}
    for host in HOSTS:
        for suffix in ("errors", "final-errors"):
            path = run_dir / f"{host}.{suffix}"
            record, sha = load_json(path)
            if type(record) is not dict or set(record) != {"meter_errors", "status", "error_types"}:
                fail(f"{path}: invalid error summary")
            if record["meter_errors"] != 0 or record["status"] != [] or record["error_types"] != []:
                fail(f"{path}: non-zero meter errors or status")
            error_digests[f"{host}.{suffix}"] = sha

    restored, restored_sha = load_json(run_dir / "restored.json")
    if type(restored) is not dict or set(restored) != set(HOSTS):
        fail(f"{run_dir}: restored.json host set mismatch")
    for index, host in enumerate(HOSTS):
        value = restored[host]
        if type(value) is not str:
            fail(f"{run_dir}: restored.json {host} must be a JSON string")
        info = parse_json(value.encode(), f"{run_dir}/restored.json:{host}")
        if type(info) is not dict or not {"rank", "pid", "ready", "valid", "staging"}.issubset(info):
            fail(f"{run_dir}: restored.json {host} fields incomplete")
        if info["rank"] != index or not is_int(info["pid"]) or info["pid"] <= 1:
            fail(f"{run_dir}: restored.json {host} rank/pid mismatch")
        if info["ready"] is not True or info["valid"] is not True or info["staging"] is not False:
            fail(f"{run_dir}: restored.json {host} not ready/valid/restored")

    expected_files = [f"{index:03d}-{test}.json" for index, test in enumerate(tests)]
    found_files = sorted(p.name for p in run_dir.glob("[0-9][0-9][0-9]-*.json"))
    if found_files != expected_files:
        fail(f"{run_dir}: trial observations missing/unexpected: found {found_files}, expected {expected_files}")

    trial_results = {}
    base_metrics = {}
    doc_digests = {}
    for index, test in enumerate(tests):
        fixture = frozen[test]
        n = fixture["sizes"][0]
        cap = fixture["cap"]
        body = fixture["body"][0]
        path = run_dir / expected_files[index]
        doc, doc_sha = load_json(path)
        if type(doc) is not dict or not {"test", "clients", "start_ns", "skew_ns", "window", "turns", "batches"}.issubset(doc):
            fail(f"{path}: incomplete trial document")
        if doc["test"] != test or doc["clients"] != 1 or doc["window"] is not None:
            fail(f"{path}: trial header mismatch")
        if not is_int(doc["start_ns"]) or doc["start_ns"] <= 0 or not is_int(doc["skew_ns"]):
            fail(f"{path}: invalid trial clock fields")
        turns = doc["turns"]
        if type(turns) is not list or len(turns) != len(fixture["sizes"]):
            fail(f"{path}: turn count mismatch")
        metrics, identity = validate_turn(turns[0], 0, n, body, cap, doc["batches"], f"{path}:{test}")
        base = {k: metrics[k] for k in ("request", "raw_client_ttft_ms", "engine_ttft_ms", "queue_ms",
                                        "emitted", "cached", "rows", "prefill_steps", "rate",
                                        "step_rate", "prefill_ms", "step_shape")}
        base_metrics[test] = base
        trial_results[test] = {
            "metrics": metrics,
            "identity": identity,
            "identity_sha256": digest_json(identity),
            "doc_sha256": doc_sha,
        }
        doc_digests[test] = doc_sha

    prompt_check_sha = validate_prompt_check(run_dir / "prompt-check.json", suite, base_metrics)

    arm_identity = digest_json({
        "source": source,
        "settings_sha256": settings_sha,
        "host_sha256": host_hashes,
    })
    run_identity = digest_json({
        "arm_identity": arm_identity,
        "experiment_sha256": experiment_sha,
        "plan_sha256": plan_sha,
        "frozen_sha256": frozen_sha,
        "host_sha_files": host_sha_digests,
        "restored_sha256": restored_sha,
        "error_files": error_digests,
        "trial_docs": doc_digests,
        "prompt_check_sha256": prompt_check_sha,
    })
    result = {
        "dir": str(run_dir),
        "name": name,
        "suite": suite,
        "source": source,
        "settings": settings,
        "settings_sha256": settings_sha,
        "host_sha256": host_hashes,
        "arm_identity_sha256": arm_identity,
        "run_identity_sha256": run_identity,
        "trials": trial_results,
    }
    cache[key] = result
    return result


def load_manifest(path: Path, frozen: dict, frozen_sha: str):
    manifest, manifest_sha = load_json(path)
    if type(manifest) is not dict or set(manifest) != {"kind", "suite", "frozen_sha256", "warmup", "blocks"}:
        fail(f"{path}: invalid manifest fields")
    kind = manifest["kind"]
    if kind not in ("measured", "synthetic-self-pair"):
        fail(f"{path}: manifest kind must be measured or synthetic-self-pair")
    suite = manifest["suite"]
    if suite not in SUITE_TESTS:
        fail(f"{path}: unsupported suite {suite!r}")
    if manifest["frozen_sha256"] != frozen_sha:
        fail(f"{path}: frozen_sha256 does not match {frozen_sha}")

    def resolve_dir(item, label):
        if type(item) is not dict or set(item) != {"arm", "dir"}:
            fail(f"{path}: {label} entry must have arm and dir")
        if item["arm"] not in ARMS:
            fail(f"{path}: {label} arm must be A or B")
        if type(item["dir"]) is not str or not item["dir"]:
            fail(f"{path}: {label} dir must be a non-empty string")
        run_dir = Path(item["dir"])
        if not run_dir.is_absolute():
            run_dir = path.parent / run_dir
        return item["arm"], run_dir

    warmup = manifest["warmup"]
    if type(warmup) is not list or not warmup:
        fail(f"{path}: warmup list is empty")
    cache = {}
    warmup_entries = []
    for index, item in enumerate(warmup):
        arm, run_dir = resolve_dir(item, f"warmup[{index}]")
        run = validate_run(run_dir, suite, frozen, frozen_sha, cache)
        warmup_entries.append({"arm": arm, "run": run})
    for arm in ARMS:
        if not any(entry["arm"] == arm for entry in warmup_entries):
            fail(f"{path}: incomplete warmup: missing warmup observation for arm {arm}")

    blocks = manifest["blocks"]
    if type(blocks) is not list or not blocks:
        fail(f"{path}: blocks list is empty")
    block_entries = []
    for block_index, block in enumerate(blocks):
        if type(block) is not dict or set(block) != {"runs"}:
            fail(f"{path}: block {block_index} must contain runs")
        runs = block["runs"]
        if type(runs) is not list or len(runs) != 4:
            fail(f"{path}: block {block_index} must contain exactly 4 runs (A,B,B,A); omitted observation")
        parsed = []
        for position, item in enumerate(runs):
            arm, run_dir = resolve_dir(item, f"block[{block_index}].runs[{position}]")
            if arm != BLOCK_ORDER[position]:
                fail(f"{path}: block {block_index} order is {[r[0] for r in parsed] + [arm]}; expected A,B,B,A (reordered rows)")
            parsed.append((arm, validate_run(run_dir, suite, frozen, frozen_sha, cache)))
        block_entries.append(parsed)
    if len(block_entries) < MIN_BLOCKS:
        fail(f"{path}: need at least {MIN_BLOCKS} ABBA blocks = {MIN_RUNS_PER_ARM} observations per arm/shape; "
             f"got {len(block_entries)} blocks ({2 * len(block_entries)} observations/arm)")

    all_entries = ([("warmup", index, entry["arm"], entry["run"]) for index, entry in enumerate(warmup_entries)]
                   + [("block", block_index, arm, run) for block_index, block in enumerate(block_entries)
                      for position, (arm, run) in enumerate(block)])
    arm_identities = {}
    for arm in ARMS:
        identities = {run["arm_identity_sha256"] for _, _, entry_arm, run in all_entries if entry_arm == arm}
        if len(identities) != 1:
            fail(f"{path}: arm {arm} identity changes across runs: {sorted(identities)}")
        arm_identities[arm] = identities.pop()
    if kind == "measured" and arm_identities["A"] == arm_identities["B"]:
        fail(f"{path}: measured gate has identical arm identities; label self-pair as synthetic-self-pair")
    if kind == "synthetic-self-pair" and arm_identities["A"] != arm_identities["B"]:
        fail(f"{path}: synthetic-self-pair requires identical arm identities")

    output_identities = {}
    for test in SUITE_TESTS[suite]:
        seen = {}
        for _, _, _, run in all_entries:
            sha = run["trials"][test]["identity_sha256"]
            if sha not in seen:
                seen[sha] = run["dir"]
        if len(seen) != 1:
            fail(f"{path}: output identity mismatch for {test}: {sorted(seen.values())}")
        output_identities[test] = next(iter(seen))

    arm_examples = {}
    for _, _, arm, run in all_entries:
        arm_examples.setdefault(arm, run)
    return {
        "kind": kind,
        "suite": suite,
        "manifest_sha256": manifest_sha,
        "warmup": warmup_entries,
        "blocks": block_entries,
        "all_entries": all_entries,
        "arm_identities": arm_identities,
        "arm_examples": arm_examples,
        "output_identities": output_identities,
        "runs": [run for _, _, _, run in all_entries],
    }


def p95(values):
    ordered = sorted(float(v) for v in values)
    rank = max(1, math.ceil(0.95 * len(ordered)))
    return ordered[rank - 1]


def summarize(values):
    if not values:
        fail("cannot summarize empty observations")
        raise AssertionError
    return {
        "n": len(values),
        "p50": statistics.median(float(v) for v in values),
        "p95": p95(values),
        "min": min(float(v) for v in values),
        "max": max(float(v) for v in values),
    }


def build_rows(parsed, test: str, arm: str, frozen: dict, suite: str):
    fixture = frozen[test]
    rows = []
    for block_index, block in enumerate(parsed["blocks"]):
        for position, (run_arm, run) in enumerate(block):
            if run_arm != arm:
                continue
            metrics = run["trials"][test]["metrics"]
            row = {
                "correct": True,
                "model": "prompt10-frozen",
                "quant": "native",
                "batch": 1,
                "prompt_tokens": fixture["sizes"][0],
                "gen_tokens": fixture["cap"],
                "cap": fixture["cap"],
                "suite": suite,
                "test": test,
                "fixture_digest": fixture["digest"],
                "block": block_index,
                "position": position,
                "arm": arm,
                "arm_identity_sha256": run["arm_identity_sha256"],
                "run_identity_sha256": run["run_identity_sha256"],
                "settings_sha256": run["settings_sha256"],
            }
            for metric in REPORT_METRICS:
                row[metric] = metrics[metric]
            row["raw_client_ttft_ms"] = metrics["raw_client_ttft_ms"]
            row["rate"] = metrics["rate"]
            row["step_rate"] = metrics["step_rate"]
            row["rows"] = metrics["rows"]
            row["prefill_steps"] = metrics["prefill_steps"]
            row["emitted"] = metrics["emitted"]
            row["cached"] = metrics["cached"]
            row["request"] = metrics["request"]
            row["prefill_ms"] = metrics["prefill_ms"]
            row["step_shape"] = metrics["step_shape"]
            rows.append(row)
    return rows


def run_perf_gate(gate: Path, workdir: Path, parsed, frozen: dict):
    if not gate.is_file():
        fail(f"perf_gate.py not found: {gate}")
    results = {}
    all_pass = True
    for test in SUITE_TESTS[parsed["suite"]]:
        files = {}
        for arm in ARMS:
            rows = build_rows(parsed, test, arm, frozen, parsed["suite"])
            if len(rows) < MIN_RUNS_PER_ARM:
                fail(f"row count below legal minimum for {test}/{arm}: {len(rows)} < {MIN_RUNS_PER_ARM}")
            path = workdir / f"{parsed['suite']}-{test}-{arm}.jsonl"
            path.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows))
            files[arm] = path
        cmd = [
            sys.executable, "-IB", str(gate), str(files["A"]), str(files["B"]),
            "--match-keys", MATCH_KEYS,
            "--max-regression", "0",
            "--min-runs", str(MIN_RUNS_PER_ARM),
        ]
        for metric, direction in PERF_METRICS:
            cmd.extend(["--metric", f"{metric}:{direction}"])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        log = workdir / f"{parsed['suite']}-{test}.gate.log"
        log.write_text(proc.stdout + proc.stderr)
        if proc.returncode not in (0, 1, 3):
            fail(f"perf_gate.py input error for {test} (exit {proc.returncode}): {proc.stderr.strip()}")
        verdict_line = next((line for line in proc.stdout.splitlines() if line.startswith("RESULT:")), "")
        results[test] = {
            "exit_code": proc.returncode,
            "argv": cmd,
            "log": str(log),
            "verdict": verdict_line,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
        if proc.returncode != 0:
            all_pass = False
    return results, all_pass


def analyze(frozen_path: Path, manifest_path: Path, gate_path: Path, workdir: Path):
    os.umask(0o077)
    frozen, frozen_sha = validate_frozen(frozen_path)
    parsed = load_manifest(manifest_path, frozen, frozen_sha)
    if not gate_path.is_file():
        fail(f"perf_gate.py not found: {gate_path}")
    gate_sha = digest_file(gate_path)
    workdir.mkdir(parents=True, exist_ok=True)

    metric_summary = {}
    observations = {}
    for test in SUITE_TESTS[parsed["suite"]]:
        per_arm = {}
        for arm in ARMS:
            rows = build_rows(parsed, test, arm, frozen, parsed["suite"])
            observations.setdefault(test, {})[arm] = rows
            per_arm[arm] = {metric: summarize([row[metric] for row in rows]) for metric in REPORT_METRICS}
        metric_summary[test] = per_arm

    gate_results, gates_ok = run_perf_gate(gate_path, workdir, parsed, frozen)
    synthetic = parsed["kind"] == "synthetic-self-pair"
    qualified = (not synthetic) and gates_ok
    if synthetic:
        verdict = "SYNTHETIC_SELF_PAIR_GATE_PASS_NOT_A_QUALIFICATION" if gates_ok else "SYNTHETIC_SELF_PAIR_GATE_FAIL"
    else:
        verdict = "QUALIFIED_PASS" if gates_ok else "GATE_FAIL"

    arm_A = parsed["arm_examples"]["A"]
    arm_B = parsed["arm_examples"]["B"]
    report = {
        "offline_only": True,
        "checker": "ops/offline_prompt10_gate.py",
        "kind": parsed["kind"],
        "synthetic": synthetic,
        "qualified": qualified,
        "verdict": verdict,
        "suite": parsed["suite"],
        "tests": list(SUITE_TESTS[parsed["suite"]]),
        "blocks": len(parsed["blocks"]),
        "observations_per_arm_per_test": 2 * len(parsed["blocks"]),
        "legal_minimum": {
            "blocks": MIN_BLOCKS,
            "observations_per_arm_per_test": MIN_RUNS_PER_ARM,
            "perf_gate_min_runs": MIN_RUNS_PER_ARM,
            "perf_gate_max_regression": 0,
        },
        "perf_gate_protocol": {
            "per_shape": True,
            "match_keys": MATCH_KEYS,
            "metrics": [f"{metric}:{direction}" for metric, direction in PERF_METRICS],
        },
        "frozen": {"path": str(frozen_path), "sha256": frozen_sha},
        "manifest": {"path": str(manifest_path), "sha256": parsed["manifest_sha256"]},
        "perf_gate": {"path": str(gate_path), "sha256": gate_sha},
        "identity": {
            "arm_A": {
                "source": arm_A["source"],
                "settings": arm_A["settings"],
                "settings_sha256": arm_A["settings_sha256"],
                "arm_sha256": parsed["arm_identities"]["A"],
                "host_sha256": arm_A["host_sha256"],
            },
            "arm_B": {
                "source": arm_B["source"],
                "settings": arm_B["settings"],
                "settings_sha256": arm_B["settings_sha256"],
                "arm_sha256": parsed["arm_identities"]["B"],
                "host_sha256": arm_B["host_sha256"],
            },
            "output_sha256": parsed["output_identities"],
            "warmup": [
                {"arm": entry["arm"], "dir": entry["run"]["dir"],
                 "run_identity_sha256": entry["run"]["run_identity_sha256"]}
                for entry in parsed["warmup"]
            ],
            "runs": [
                {"block": block_index, "position": position, "arm": arm,
                 "dir": run["dir"], "run_identity_sha256": run["run_identity_sha256"],
                 "arm_identity_sha256": run["arm_identity_sha256"]}
                for block_index, block in enumerate(parsed["blocks"])
                for position, (arm, run) in enumerate(block)
            ],
        },
        "metrics": metric_summary,
        "observations": observations,
        "perf_gate_results": gate_results,
        "warmup_complete": True,
        "strict_output_equal": True,
    }
    return report


def format_report(report: dict) -> str:
    lines = []
    if report["synthetic"]:
        lines.append("OFFLINE ONLY — SYNTHETIC SELF-PAIR (NOT A QUALIFICATION; math/demo only)")
    else:
        lines.append("OFFLINE ONLY — no live execution, no prompts or response text read")
    lines.append(f"suite={report['suite']} tests={','.join(report['tests'])}")
    lines.append(f"blocks={report['blocks']} observations/arm/test={report['observations_per_arm_per_test']} "
                 f"legal_minimum_blocks={report['legal_minimum']['blocks']} legal_min_runs={report['legal_minimum']['perf_gate_min_runs']}")
    lines.append(f"frozen_sha256={report['frozen']['sha256']} perf_gate_sha256={report['perf_gate']['sha256']}")
    lines.append(f"arm_A={report['identity']['arm_A']['arm_sha256']} arm_B={report['identity']['arm_B']['arm_sha256']}")
    lines.append(f"warmup_complete={report['warmup_complete']} strict_output_equal={report['strict_output_equal']}")
    for test in report["tests"]:
        lines.append(f"{test} (n={report['metrics'][test]['A'][REPORT_METRICS[0]]['n']}/arm):")
        for metric in ("client_ttft_ms", "gpu_prefill_ms", "engine_ttft_ms", "client_engine_gap_ms",
                       "client_gpu_prefill_gap_ms", "prefill_tok_s", "gpu_prefill_tok_s"):
            a = report["metrics"][test]["A"][metric]
            b = report["metrics"][test]["B"][metric]
            lines.append(f"  {metric}: A p50={a['p50']:.6g} p95={a['p95']:.6g} | "
                         f"B p50={b['p50']:.6g} p95={b['p95']:.6g}")
        gate = report["perf_gate_results"][test]
        lines.append(f"  perf_gate exit={gate['exit_code']} {gate['verdict']}")
    lines.append(f"VERDICT: {report['verdict']} qualified={str(report['qualified']).lower()} synthetic={str(report['synthetic']).lower()}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--frozen", required=True, type=Path, help="frozen W/prompt10/frozen.json (read-only)")
    parser.add_argument("--manifest", required=True, type=Path, help="ABBA manifest JSON")
    parser.add_argument("--perf-gate", type=Path, default=DEFAULT_PERF_GATE, help="existing engine-perf-integrity perf_gate.py")
    parser.add_argument("--workdir", required=True, type=Path, help="private output directory for JSONL rows and gate logs")
    parser.add_argument("--json-out", type=Path, help="optional JSON report path")
    args = parser.parse_args(argv)
    try:
        report = analyze(args.frozen, args.manifest, args.perf_gate, args.workdir)
    except GateError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(format_report(report))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    gates_ok = all(result["exit_code"] == 0 for result in report["perf_gate_results"].values())
    return 0 if gates_ok else 1


if __name__ == "__main__":
    sys.exit(main())
