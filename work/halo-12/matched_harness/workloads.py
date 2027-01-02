"""Held-out workload suite with pinned token IDs, histories and answer keys.

Dev qualification pins token IDs with the documented dev-byte-v1 tokenizer.
Before any hardware run the suite must be re-pinned with the authorized
installed tokenizer via pin_suite_with_tokenizer(); the tokenizer label and
hashes are carried into every record.

P5 prefill descriptors (prefill_cold at 131072/262144/409600 tokens and
tool_return_warm) are provided for schema/harness support only; they are not
cleared hardware workloads. Their answer keys are derived from the prompt
sequence only, and their large prompt token IDs are recorded through
prompt_token_ids_file + prompt_token_ids_file_sha256 + prompt_token_count.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

from . import answer_keys
from .schema import canonical_json, sha256_json, sha256_token_ids

DEV_TOKENIZER = "dev-byte-v1"
BOS_TOKEN = 1
BYTE_TOKEN_OFFSET = 2
PREFILL_COUNTS = (131072, 262144, 409600)
PREFILL_TARGET_SECONDS = 60
TOOL_RETURN_TARGET_MS = 500


def dev_byte_tokenize(text: str) -> list[int]:
    """Documented synthetic dev tokenizer: BOS then one token per UTF-8 byte."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return [BOS_TOKEN] + [BYTE_TOKEN_OFFSET + byte for byte in text.encode("utf-8")]


def default_history(index: int) -> tuple[int, ...]:
    """Short pinned synthetic history per workload; always part of prompt_token_ids."""
    return (BOS_TOKEN, 258 + (index % 3), 261 + (index % 5), 266)


@dataclass(frozen=True)
class Workload:
    id: str
    schema_kind: str
    subkind: str
    prompt: str
    prompt_token_ids: tuple[int, ...] | None
    history_token_ids: tuple[int, ...]
    instruction_token_ids: tuple[int, ...]
    max_new_tokens: int
    answer_key_id: str
    answer_key_sha256: str
    tokenizer: str
    task: dict
    prompt_token_count: int = 0
    prompt_token_ids_file: str | None = None
    prompt_token_ids_file_sha256: str | None = None
    prompt_sha256_value: str | None = None
    materialized_token_ids: tuple[int, ...] | None = field(default=None, repr=False)

    @property
    def file_backed(self) -> bool:
        return self.prompt_token_ids_file is not None

    def token_ids(self) -> tuple[int, ...]:
        if self.prompt_token_ids is not None:
            return tuple(self.prompt_token_ids)
        if self.materialized_token_ids is not None:
            return tuple(self.materialized_token_ids)
        raise ValueError(f"workload {self.id} has no materialized prompt token IDs")

    @property
    def prompt_sha256(self) -> str:
        if self.prompt_sha256_value is not None:
            return self.prompt_sha256_value
        return sha256_token_ids(list(self.prompt_token_ids or ()))

    @property
    def history_sha256(self) -> str:
        return sha256_token_ids(list(self.history_token_ids))

    @property
    def instruction_sha256(self) -> str:
        return sha256_token_ids(list(self.instruction_token_ids))

    def record_workload(self) -> dict:
        count = self.prompt_token_count or len(self.token_ids())
        return {
            "id": self.id,
            "kind": self.schema_kind,
            "prompt_sha256": self.prompt_sha256,
            "prompt_token_ids": None if self.file_backed else list(self.prompt_token_ids or ()),
            "prompt_token_count": count,
            "prompt_token_ids_file": self.prompt_token_ids_file,
            "prompt_token_ids_file_sha256": self.prompt_token_ids_file_sha256,
            "max_new_tokens": self.max_new_tokens,
            "answer_key_id": self.answer_key_id,
            "answer_key_sha256": self.answer_key_sha256,
        }

    def extras(self) -> dict:
        count = self.prompt_token_count or len(self.token_ids())
        extras = {
            "subkind": self.subkind,
            "history_token_ids": list(self.history_token_ids),
            "history_sha256": self.history_sha256,
            "instruction_token_ids": list(self.instruction_token_ids),
            "instruction_sha256": self.instruction_sha256,
            "tokenizer": self.tokenizer,
            "prompt_hash_algo": "sha256-json-int-array-v1",
            "answer_key_sha256_algo": "sha256-json-canonical-v1",
            "prompt_token_count": count,
            "prompt_token_ids_file": self.prompt_token_ids_file,
            "prompt_token_ids_file_sha256": self.prompt_token_ids_file_sha256,
        }
        if isinstance(self.task.get("p5_target"), dict):
            extras["p5_target"] = dict(self.task["p5_target"])
        return extras

    def write_prompt_file(self, directory) -> Path:
        if not self.file_backed:
            raise ValueError("workload is not file-backed")
        if self.prompt_token_ids_file_sha256 is None:
            raise ValueError("file-backed workload is missing prompt_token_ids_file_sha256")
        payload = (canonical_json(list(self.token_ids())) + "\n").encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        if digest != self.prompt_token_ids_file_sha256:
            raise ValueError("prompt token file digest mismatch")
        root, target = confined_prompt_path(directory, self.prompt_token_ids_file)
        parent = _ensure_confined_parent(root, target.relative_to(root).parts[:-1])
        final_target = parent / target.name
        if final_target.is_symlink() or final_target.exists():
            raise FileExistsError(f"prompt file already exists or is a symlink: {self.prompt_token_ids_file}")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(final_target, flags, 0o600)
        try:
            view = memoryview(payload)
            while view:
                written = os.write(fd, view)
                view = view[written:]
        finally:
            os.close(fd)
        os.chmod(final_target, 0o600)
        return final_target


def _build(tokenize, tokenizer_label: str) -> tuple[Workload, ...]:
    rows = []
    for index, task in enumerate(answer_keys.TASKS):
        history = default_history(index)
        instruction = tuple(tokenize(task["prompt"]))
        if not instruction:
            raise ValueError(f"empty tokenization for {task['id']}")
        prompt_ids = history + instruction
        rows.append(
            Workload(
                id=task["id"],
                schema_kind=task["schema_kind"],
                subkind=task["subkind"],
                prompt=task["prompt"],
                prompt_token_ids=prompt_ids,
                history_token_ids=history,
                instruction_token_ids=instruction,
                max_new_tokens=task["max_new_tokens"],
                answer_key_id=task["id"],
                answer_key_sha256=answer_keys.answer_key_sha256(task),
                tokenizer=tokenizer_label,
                task=task,
                prompt_token_count=len(prompt_ids),
            )
        )
    return tuple(rows)


def confined_prompt_path(directory, relative) -> tuple[Path, Path]:
    """Validate a relative prompt path inside directory before any mkdir/open/chmod."""
    if not isinstance(relative, str) or not relative:
        raise ValueError("prompt_token_ids_file must be a non-empty relative path")
    rel_path = Path(relative)
    if rel_path.is_absolute() or relative.startswith("/"):
        raise ValueError("prompt_token_ids_file must be relative to the study outdir")
    parts = rel_path.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError("prompt_token_ids_file must not contain traversal segments")
    root_path = Path(directory)
    if not root_path.exists():
        root_path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not root_path.is_dir():
        raise ValueError("prompt file root must be a directory")
    root = root_path.resolve()
    current = root
    for part in parts:
        candidate = current / part
        if candidate.is_symlink():
            raise ValueError("prompt_token_ids_file must not traverse symlinks")
        try:
            candidate.resolve(strict=False).relative_to(root)
        except ValueError as exc:
            raise ValueError("prompt_token_ids_file escapes the outdir root") from exc
        current = candidate
    return root, current


def _ensure_confined_parent(root: Path, parts) -> Path:
    current = root
    for part in parts:
        candidate = current / part
        if candidate.is_symlink():
            raise ValueError("prompt_token_ids_file must not traverse symlinks")
        if candidate.exists():
            if not candidate.is_dir():
                raise ValueError("prompt_token_ids_file parent is not a directory")
        else:
            os.mkdir(candidate, 0o700)
            os.chmod(candidate, 0o700)
        try:
            candidate.resolve().relative_to(root)
        except ValueError as exc:
            raise ValueError("prompt_token_ids_file escapes the outdir root") from exc
        current = candidate
    return current


_SUITE = None
_P5_CACHE: dict[str, Workload] = {}


def load_suite() -> tuple[Workload, ...]:
    global _SUITE
    if _SUITE is None:
        _SUITE = _build(dev_byte_tokenize, DEV_TOKENIZER)
    return _SUITE


def pin_suite_with_tokenizer(tokenize, tokenizer_label: str) -> tuple[Workload, ...]:
    """Re-pin all held-out prompts with an authorized tokenizer callable."""
    if not callable(tokenize) or not isinstance(tokenizer_label, str) or not tokenizer_label:
        raise ValueError("tokenizer callable and non-empty label required")
    return _build(tokenize, tokenizer_label)


def _p5_tokens(count: int, seed: int) -> tuple[int, ...]:
    return tuple(2 + ((index * 131 + seed) % 256) for index in range(count))


def _p5_task(workload_id: str, kind: str, prompt_sha: str, max_new_tokens: int, p5_target: dict) -> dict:
    marker = "HM-P5-KEY:" + prompt_sha[:24]
    return {
        "id": workload_id,
        "schema_kind": kind,
        "subkind": kind,
        "evaluator": "prompt_derived_key",
        "accepted": [marker],
        "prompt": "",
        "function": None,
        "reference_source": None,
        "cases": [],
        "max_new_tokens": max_new_tokens,
        "p5_target": dict(p5_target),
    }


def _build_p5_workload(workload_id: str, kind: str, token_count: int, max_new_tokens: int, p5_target: dict, seed: int) -> Workload:
    sequence = _p5_tokens(token_count, seed)
    prompt_sha = sha256_token_ids(list(sequence))
    file_bytes = (canonical_json(list(sequence)) + "\n").encode("utf-8")
    file_sha = hashlib.sha256(file_bytes).hexdigest()
    file_ref = f"workloads/{workload_id}.prompt.json"
    task = _p5_task(workload_id, kind, prompt_sha, max_new_tokens, p5_target)
    return Workload(
        id=workload_id,
        schema_kind=kind,
        subkind=kind,
        prompt="",
        prompt_token_ids=None,
        history_token_ids=(),
        instruction_token_ids=(),
        max_new_tokens=max_new_tokens,
        answer_key_id=f"{workload_id}-prompt-key",
        answer_key_sha256=answer_keys.answer_key_sha256(task),
        tokenizer=DEV_TOKENIZER,
        task=task,
        prompt_token_count=token_count,
        prompt_token_ids_file=file_ref,
        prompt_token_ids_file_sha256=file_sha,
        prompt_sha256_value=prompt_sha,
        materialized_token_ids=sequence,
    )


def build_prefill_cold_workload(token_count: int, *, max_new_tokens: int = 16) -> Workload:
    if token_count not in PREFILL_COUNTS:
        raise ValueError(f"prefill_cold token_count must be one of {PREFILL_COUNTS}")
    workload_id = f"prefill_cold_{token_count}"
    if workload_id not in _P5_CACHE:
        target = {
            "kind": "prefill_cold",
            "rung_tokens": token_count,
            "standard_rung": True,
            "cold_prefill_target_s": PREFILL_TARGET_SECONDS,
        }
        _P5_CACHE[workload_id] = _build_p5_workload(workload_id, "prefill_cold", token_count, max_new_tokens, target, 7 + token_count % 97)
    return _P5_CACHE[workload_id]


def build_tool_return_warm_workload(prompt_token_count: int = 8192, warm_prefix_tokens: int = 4096, *, max_new_tokens: int = 32) -> Workload:
    if type(prompt_token_count) is not int or prompt_token_count < 2:
        raise ValueError("prompt_token_count must be >= 2")
    if type(warm_prefix_tokens) is not int or not (1 <= warm_prefix_tokens <= prompt_token_count):
        raise ValueError("warm_prefix_tokens must be in [1, prompt_token_count]")
    workload_id = f"tool_return_warm_{prompt_token_count}" if warm_prefix_tokens == prompt_token_count // 2 else f"tool_return_warm_{warm_prefix_tokens}_{prompt_token_count}"
    if workload_id not in _P5_CACHE:
        target = {
            "kind": "tool_return_warm",
            "prompt_token_count": prompt_token_count,
            "warm_prefix_tokens": warm_prefix_tokens,
            "first_visible_target_ms": TOOL_RETURN_TARGET_MS,
            "guarded_path_required": True,
        }
        _P5_CACHE[workload_id] = _build_p5_workload(workload_id, "tool_return_warm", prompt_token_count, max_new_tokens, target, 19 + warm_prefix_tokens % 89)
    return _P5_CACHE[workload_id]


def workload_by_id(workload_id: str) -> Workload:
    for workload in load_suite():
        if workload.id == workload_id:
            return workload
    if workload_id in _P5_CACHE:
        return _P5_CACHE[workload_id]
    if workload_id.startswith("prefill_cold_"):
        suffix = workload_id[len("prefill_cold_") :]
        if suffix.isdigit() and int(suffix) in PREFILL_COUNTS:
            return build_prefill_cold_workload(int(suffix))
    if workload_id.startswith("tool_return_warm_"):
        parts = workload_id[len("tool_return_warm_") :].split("_")
        if len(parts) == 1 and parts[0].isdigit():
            count = int(parts[0])
            return build_tool_return_warm_workload(count, count // 2)
        if len(parts) == 2 and all(part.isdigit() for part in parts):
            return build_tool_return_warm_workload(int(parts[1]), int(parts[0]))
    raise KeyError(workload_id)


def evaluate_workload(workload: Workload, text: str) -> dict:
    return answer_keys.evaluate_task(workload.task, text)


def suite_summary(workloads_list=None) -> dict:
    suite = tuple(workloads_list) if workloads_list is not None else load_suite()
    kinds = {}
    budgets = {}
    for workload in suite:
        kinds[workload.subkind] = kinds.get(workload.subkind, 0) + 1
        budgets[workload.max_new_tokens] = budgets.get(workload.max_new_tokens, 0) + 1
    tokenizers = sorted({w.tokenizer for w in suite})
    return {
        "tokenizer": tokenizers[0] if len(tokenizers) == 1 else tokenizers,
        "tasks": len(suite),
        "kinds": kinds,
        "budgets": {str(k): v for k, v in sorted(budgets.items())},
        "p5_rungs": {
            "prefill_cold": list(PREFILL_COUNTS),
            "tool_return_warm": "tool_return_warm_8192",
            "status": "schema and harness support only; not cleared for hardware",
        },
        "suite_sha256": sha256_json(
            [
                {
                    "id": w.id,
                    "prompt_token_ids": list(w.prompt_token_ids or ()),
                    "max_new_tokens": w.max_new_tokens,
                    "answer_key_sha256": w.answer_key_sha256,
                }
                for w in suite
            ]
        ),
    }


def suite_manifest() -> dict:
    return {
        "tokenizer": DEV_TOKENIZER,
        "summary": suite_summary(),
        "workloads": [
            {
                "id": w.id,
                "schema_kind": w.schema_kind,
                "subkind": w.subkind,
                "max_new_tokens": w.max_new_tokens,
                "prompt_sha256": w.prompt_sha256,
                "prompt_token_count": w.prompt_token_count or len(w.token_ids()),
                "history_sha256": w.history_sha256,
                "instruction_sha256": w.instruction_sha256,
                "answer_key_id": w.answer_key_id,
                "answer_key_sha256": w.answer_key_sha256,
                "history_token_count": len(w.history_token_ids),
                "prompt": w.prompt,
                "reference_source": w.task.get("reference_source"),
                "accepted": w.task.get("accepted"),
            }
            for w in load_suite()
        ],
    }
