#!/usr/bin/env python3
"""Deterministic replay and sampled-parity verification for HaloMesh gateway.

Four tests against /v1/chat/completions:

A: greedy SPEC=0 cross-build bit-exact replay (capture/compare)
B: greedy SPEC=0 vs SPEC=1 bit-exact replay at S=1 (capture/compare)
C: synchronized-barrier S=1 solo vs S=2/4/8 repeats on one build
D: temp>0 multi-seed token/logprob distribution parity (capture/compare)

Exact completion token IDs come from the gateway trace sink JSONL when
--trace-file is supplied (matched by messages/seed/content), else from an
optional response completion_token_ids field, else exact text/chunk fallback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass

SCHEMA = "halomesh.det_replay.v1"
DEFAULT_MODEL = "deepseek-v4.1-flash-1214"

DEFAULT_PROMPTS = [
    {"id": "p0_prose", "prompt": "Explain in 5 bullets why RDMA RoCEv2 PFC and ECN affect all-reduce latency on a 3-node ring."},
    {"id": "p1_edit", "prompt": "Write 12 lines of Rust for an SPSC ring buffer with push and pop. Code only."},
    {"id": "p2_reason", "prompt": "A train leaves at 09:15 and arrives at 11:40. Give the duration and one sanity check."},
    {"id": "p3_list", "prompt": "List five causes of greedy divergence between batch-1 and batch-40 GPU inference."},
    {"id": "p4_code", "prompt": "Implement xorshift32(seed) in Python and return the next state. Code only."},
    {"id": "p5_replay", "prompt": "What must a deterministic replay test assert for greedy decode over 3 repeats?"},
    {"id": "p6_fp8", "prompt": "Why does an FP8 activation quantizer change logits when row count changes from 1 to 4?"},
    {"id": "p7_spec", "prompt": "Give three checks for speculative rollback correctness on KV, window ring, and predecessor state."},
]


class GatewayError(RuntimeError):
    pass


class SchemaError(GatewayError):
    pass


def _sha256_text(reasoning: str, content: str) -> str:
    h = hashlib.sha256()
    h.update(reasoning.encode("utf-8", "surrogatepass"))
    h.update(b"\x00")
    h.update(content.encode("utf-8", "surrogatepass"))
    return h.hexdigest()


def _token_list(value, label: str):
    if value is None:
        return None
    if not isinstance(value, list) or any(
        isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in value
    ):
        raise SchemaError(f"{label} must be a list of non-negative ints")
    return list(value)


def _parse_logprobs(lp, label: str):
    if lp is None:
        return None
    if not isinstance(lp, dict):
        raise SchemaError(f"{label} must be an object")
    content = lp.get("content")
    if content is None:
        return None
    if not isinstance(content, list):
        raise SchemaError(f"{label}.content must be a list")
    out = []
    for i, item in enumerate(content):
        if not isinstance(item, dict):
            raise SchemaError(f"{label}.content[{i}] must be an object")
        tok = item.get("token")
        val = item.get("logprob")
        if not isinstance(tok, str) or isinstance(val, bool) or not isinstance(val, (int, float)):
            raise SchemaError(f"{label}.content[{i}] needs token and logprob")
        top_in = item.get("top_logprobs") or []
        if not isinstance(top_in, list):
            raise SchemaError(f"{label}.content[{i}].top_logprobs must be a list")
        top = []
        for j, cand in enumerate(top_in):
            if not isinstance(cand, dict):
                raise SchemaError(f"{label}.content[{i}].top_logprobs[{j}] must be an object")
            ct, cl = cand.get("token"), cand.get("logprob")
            if not isinstance(ct, str) or isinstance(cl, bool) or not isinstance(cl, (int, float)):
                raise SchemaError(f"{label}.content[{i}].top_logprobs[{j}] malformed")
            top.append({"token": ct, "logprob": float(cl)})
        out.append({"token": tok, "logprob": float(val), "top_logprobs": top})
    return out


def validate_completion(resp, label="response") -> dict:
    if not isinstance(resp, dict):
        raise SchemaError(f"{label} must be a JSON object")
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        raise SchemaError(f"{label}.choices must be non-empty list")
    c0 = choices[0]
    if not isinstance(c0, dict):
        raise SchemaError(f"{label}.choices[0] must be an object")
    msg = c0.get("message")
    if not isinstance(msg, dict):
        raise SchemaError(f"{label}.choices[0].message missing")
    content = msg.get("content")
    if content is not None and not isinstance(content, str):
        raise SchemaError(f"{label}.choices[0].message.content must be string or null")
    reasoning = msg.get("reasoning_content")
    if reasoning is not None and not isinstance(reasoning, str):
        raise SchemaError(f"{label}.reasoning_content must be string or null")
    fr = c0.get("finish_reason")
    if fr is not None and not isinstance(fr, str):
        raise SchemaError(f"{label}.finish_reason must be string or null")
    usage = resp.get("usage")
    if usage is not None and not isinstance(usage, dict):
        raise SchemaError(f"{label}.usage must be an object")
    rid = resp.get("id")
    if rid is not None and not isinstance(rid, str):
        raise SchemaError(f"{label}.id must be string")
    token_ids = _token_list(resp.get("completion_token_ids"), f"{label}.completion_token_ids")
    if token_ids is None:
        token_ids = _token_list(msg.get("token_ids"), f"{label}.message.token_ids")
    if token_ids is None:
        h = resp.get("halomesh")
        if isinstance(h, dict):
            token_ids = _token_list(
                h.get("completion_token_ids"), f"{label}.halomesh.completion_token_ids"
            )
    prompt_ids = _token_list(resp.get("prompt_token_ids"), f"{label}.prompt_token_ids")
    return {
        "request_id": rid,
        "reasoning_content": reasoning or "",
        "content": content or "",
        "finish_reason": fr,
        "usage": usage or {},
        "response_token_ids": token_ids,
        "response_prompt_ids": prompt_ids,
        "logprobs": _parse_logprobs(c0.get("logprobs"), f"{label}.choices[0].logprobs")
        if c0.get("logprobs") is not None
        else None,
    }


class TraceReader:
    """Tail a gateway trace JSONL and match records without relying on response id.

    Gateway trace request_id is generated separately from response id, so match
    unclaimed records on messages + seed + content/reasoning + finish_reason.
    Starts at current EOF so old captures are ignored.
    """

    def __init__(self, path: str | None):
        self.path = path
        self.enabled = bool(path)
        self.lock = threading.Lock()
        self.offset = 0
        self.records = []
        if self.enabled and os.path.exists(path):
            self.offset = os.path.getsize(path)

    def _read_new(self):
        if not self.enabled or not os.path.exists(self.path):
            return
        size = os.path.getsize(self.path)
        if size <= self.offset:
            return
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = f.read()
        if not data:
            return
        if data.endswith(b"\n"):
            usable = data
        else:
            cut = data.rfind(b"\n")
            if cut < 0:
                return
            usable = data[: cut + 1]
        self.offset += len(usable)
        for line in usable.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rec["_claimed"] = False
            self.records.append(rec)

    @staticmethod
    def _matches(rec, messages, seed, content, reasoning, finish_reason):
        if rec.get("_claimed"):
            return False
        if messages is not None and rec.get("messages") is not None:
            if rec.get("messages") != messages:
                return False
        samp = rec.get("sampling") or {}
        if seed is not None:
            if samp.get("seed") != seed:
                return False
        if rec.get("content", "") != content:
            return False
        if rec.get("reasoning_content", "") != reasoning:
            return False
        if finish_reason is not None and rec.get("finish_reason") not in (None, finish_reason):
            return False
        return True

    def claim(self, messages, seed, content, reasoning, finish_reason, timeout):
        if not self.enabled:
            return None
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            with self.lock:
                self._read_new()
                for rec in self.records:
                    if self._matches(rec, messages, seed, content, reasoning, finish_reason):
                        rec["_claimed"] = True
                        return rec
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.01)


class GatewayClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 600.0,
        logprobs_top_k: int = 5,
        logprobs_fallback: bool = True,
        trace_reader: TraceReader | None = None,
        trace_wait: float = 2.0,
    ):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.logprobs_top_k = logprobs_top_k
        self.logprobs_fallback = logprobs_fallback
        self.trace = trace_reader
        self.trace_wait = trace_wait
        self.trace_misses = 0
        self._miss_lock = threading.Lock()

    def _post(self, payload: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
                status = resp.status
        except urllib.error.HTTPError as err:
            try:
                detail = err.read().decode("utf-8", "replace")[:600]
            except Exception:
                detail = ""
            finally:
                err.close()
            raise GatewayError(f"HTTP {err.code}: {detail}") from err
        except urllib.error.URLError as err:
            raise GatewayError(f"transport error: {err}") from err
        if status != 200:
            raise GatewayError(f"HTTP {status}")
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception as err:
            raise SchemaError(f"invalid JSON response: {err}") from err

    def chat(
        self,
        prompt: str | None,
        messages: list | None,
        max_tokens: int,
        temperature: float,
        seed: int | None = None,
        top_p: float = 1.0,
        top_k: int | None = None,
        want_logprobs: bool = True,
        logprobs_top_k: int | None = None,
        metadata: dict | None = None,
    ) -> dict:
        if messages is None:
            messages = [{"role": "user", "content": prompt or ""}]
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stream": False,
        }
        if metadata:
            payload["metadata"] = metadata
        if top_k is not None:
            payload["top_k"] = int(top_k)
        if seed is not None:
            payload["seed"] = int(seed)
        top_k_lp = self.logprobs_top_k if logprobs_top_k is None else logprobs_top_k
        if want_logprobs and top_k_lp > 0:
            payload["logprobs"] = True
            payload["top_logprobs"] = int(top_k_lp)
        t0 = time.monotonic()
        wall0 = int(time.time() * 1000)
        try:
            resp = self._post(payload)
        except GatewayError as err:
            msg = str(err).lower()
            if want_logprobs and self.logprobs_fallback and "logprobs" in msg:
                payload.pop("logprobs", None)
                payload.pop("top_logprobs", None)
                want_logprobs = False
                resp = self._post(payload)
            else:
                raise
        latency_ms = (time.monotonic() - t0) * 1000.0
        parsed = validate_completion(resp)
        tokens = parsed["response_token_ids"]
        prompt_ids = parsed["response_prompt_ids"]
        token_source = "response" if tokens is not None else "none"
        if tokens is None and self.trace is not None and self.trace.enabled:
            rec = self.trace.claim(
                messages,
                seed,
                parsed["content"],
                parsed["reasoning_content"],
                parsed["finish_reason"],
                self.trace_wait,
            )
            if rec is not None:
                tokens = _token_list(rec.get("completion_token_ids"), "trace.completion_token_ids")
                prompt_ids = _token_list(rec.get("prompt_token_ids"), "trace.prompt_token_ids")
                if tokens is not None:
                    token_source = "trace"
            else:
                with self._miss_lock:
                    self.trace_misses += 1
        return {
            "prompt_id": None,
            "prompt": prompt,
            "messages": messages,
            "params": {
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": top_k,
                "seed": seed,
                "logprobs_requested": bool(want_logprobs),
            },
            "request_id": parsed["request_id"],
            "content": parsed["content"],
            "reasoning_content": parsed["reasoning_content"],
            "finish_reason": parsed["finish_reason"],
            "usage": parsed["usage"],
            "completion_token_ids": tokens,
            "prompt_token_ids": prompt_ids,
            "token_source": token_source,
            "text_sha256": _sha256_text(parsed["reasoning_content"], parsed["content"]),
            "logprobs": parsed["logprobs"],
            "latency_ms": round(latency_ms, 3),
            "wall_start_ms": wall0,
        }


def load_prompts(path: str | None, default_max_tokens: int) -> list[dict]:
    if path:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("prompts file must be a JSON list")
        prompts = data
    else:
        prompts = DEFAULT_PROMPTS
    out = []
    seen = set()
    for i, item in enumerate(prompts):
        if isinstance(item, str):
            item = {"id": f"p{i}", "prompt": item}
        if not isinstance(item, dict):
            raise ValueError(f"prompt {i} must be a string or object")
        pid = str(item.get("id") or f"p{i}")
        if pid in seen:
            raise ValueError(f"duplicate prompt id {pid}")
        seen.add(pid)
        prompt = item.get("prompt")
        messages = item.get("messages")
        if messages is None:
            if not isinstance(prompt, str) or not prompt:
                raise ValueError(f"prompt {pid} needs non-empty prompt or messages")
        elif not isinstance(messages, list) or not messages:
            raise ValueError(f"prompt {pid} messages must be non-empty list")
        mt = item.get("max_tokens", default_max_tokens)
        if not isinstance(mt, int) or mt <= 0:
            raise ValueError(f"prompt {pid} max_tokens must be positive int")
        out.append(
            {
                "id": pid,
                "prompt": prompt,
                "messages": messages,
                "max_tokens": mt,
            }
        )
    if not out:
        raise ValueError("prompt set is empty")
    return out


def run_prompt(client: GatewayClient, item: dict, max_tokens=None, temperature=0.0, seed=None,
               top_p=1.0, top_k=None, want_logprobs=True, metadata=None) -> dict:
    mt = item["max_tokens"] if max_tokens is None else max_tokens
    rec = client.chat(
        item.get("prompt"),
        item.get("messages"),
        max_tokens=mt,
        temperature=temperature,
        seed=seed,
        top_p=top_p,
        top_k=top_k,
        want_logprobs=want_logprobs,
        metadata=metadata,
    )
    rec["prompt_id"] = item["id"]
    return rec


def _text_equal(ref: dict, cand: dict) -> bool:
    return (
        ref.get("content", "") == cand.get("content", "")
        and ref.get("reasoning_content", "") == cand.get("reasoning_content", "")
    )


def compare_records(ref: dict, cand: dict) -> dict:
    rt = ref.get("completion_token_ids")
    ct = cand.get("completion_token_ids")
    text_eq = _text_equal(ref, cand)
    token_ids_compared = isinstance(rt, list) and isinstance(ct, list)
    token_ids_exact = None
    first_idx = None
    if token_ids_compared:
        n = min(len(rt), len(ct))
        for i in range(n):
            if rt[i] != ct[i]:
                first_idx = i
                break
        if first_idx is None and len(rt) != len(ct):
            first_idx = n
        token_ids_exact = first_idx is None
        exact = bool(token_ids_exact and text_eq)
    else:
        exact = bool(text_eq)
    div = None
    if not exact:
        if first_idx is not None:
            rlp = None
            clp = None
            rl = ref.get("logprobs")
            cl = cand.get("logprobs")
            if isinstance(rl, list) and first_idx < len(rl):
                rlp = rl[first_idx].get("top_logprobs")
            if isinstance(cl, list) and first_idx < len(cl):
                clp = cl[first_idx].get("top_logprobs")
            div = {
                "unit": "token_id",
                "position": first_idx,
                "ref_token": rt[first_idx] if first_idx < len(rt) else None,
                "cand_token": ct[first_idx] if first_idx < len(ct) else None,
                "ref_len": len(rt),
                "cand_len": len(ct),
                "ref_top_logprobs": rlp,
                "cand_top_logprobs": clp,
            }
        elif token_ids_compared:
            # Token IDs and text disagree without an ID mismatch; report byte diff.
            div = _char_divergence(ref, cand, "token_id_text_mismatch")
        else:
            div = _char_divergence(ref, cand, "char")
    return {
        "bit_exact": exact,
        "text_exact": text_eq,
        "token_ids_compared": token_ids_compared,
        "token_ids_exact": token_ids_exact,
        "first_divergence": div,
    }


def _char_divergence(ref: dict, cand: dict, unit: str) -> dict:
    rs = ref.get("reasoning_content", "") + "\x00" + ref.get("content", "")
    cs = cand.get("reasoning_content", "") + "\x00" + cand.get("content", "")
    n = min(len(rs), len(cs))
    idx = n
    for i in range(n):
        if rs[i] != cs[i]:
            idx = i
            break
    rlp = None
    clp = None
    if isinstance(ref.get("logprobs"), list) and ref["logprobs"]:
        rlp = ref["logprobs"][0].get("top_logprobs")
    if isinstance(cand.get("logprobs"), list) and cand["logprobs"]:
        clp = cand["logprobs"][0].get("top_logprobs")
    return {
        "unit": unit,
        "position_char": idx,
        "ref_len_chars": len(rs),
        "cand_len_chars": len(cs),
        "ref_char": rs[idx] if idx < len(rs) else None,
        "cand_char": cs[idx] if idx < len(cs) else None,
        "ref_top_logprobs_first_token": rlp,
        "cand_top_logprobs_first_token": clp,
    }


def _capture_doc(test: str, meta: dict, records: list) -> dict:
    return {
        "schema": SCHEMA,
        "test": test,
        "captured_at": int(time.time()),
        "meta": meta,
        "records": records,
    }


def _write_json(path: str | None, obj: dict):
    if not path:
        return
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, path)


def _load_baseline(path: str, test: str) -> dict:
    if os.path.isdir(path):
        path = os.path.join(path, f"{test}.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("baseline must be a JSON object")
    if data.get("test") == test and isinstance(data.get("records"), list):
        return data
    if isinstance(data.get(test), dict) and isinstance(data[test].get("records"), list):
        return data[test]
    raise ValueError(f"baseline {path} has no section for test {test}")


def _validate_meta_match(ref_meta: dict, cur_meta: dict, test: str):
    # Prompts and sampling must match; endpoint/build labels may differ.
    rp = ref_meta.get("prompts")
    cp = cur_meta.get("prompts")
    if rp is not None and cp is not None and rp != cp:
        raise ValueError(
            f"prompt set mismatch for test {test}: baseline vs current prompts differ"
        )
    rk = {k: v for k, v in ref_meta.items() if k not in ("captured_at", "base_url", "label")}
    ck = {k: v for k, v in cur_meta.items() if k not in ("captured_at", "base_url", "label")}
    if rk != ck:
        # Let prompt_id alignment catch specifics, but fail on obvious sampler drift.
        for key in ("temperature", "top_p", "max_tokens", "samples", "d_max_tokens", "seed_base"):
            if key in rk and key in ck and rk[key] != ck[key]:
                raise ValueError(
                    f"sampler/config mismatch for test {test}: {key} {rk[key]!r} != {ck[key]!r}"
                )


def run_ab(
    test: str,
    client: GatewayClient,
    prompts: list[dict],
    args,
    baseline_path: str | None,
) -> tuple[dict, dict | None]:
    max_tokens = args.max_tokens
    meta = {
        "base_url": args.base_url,
        "model": args.model,
        "label": args.candidate_label if baseline_path else (args.record_label or test),
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": None,
        "prompts": prompts,
        "test": test,
    }
    records = []
    for item in prompts:
        rec = run_prompt(
            client,
            item,
            max_tokens=max_tokens,
            temperature=0.0,
            seed=None,
            want_logprobs=args.request_logprobs,
        )
        records.append(rec)
    if not baseline_path:
        doc = _capture_doc(test, meta, records)
        verdict = {
            "schema": SCHEMA,
            "test": test,
            "status": "captured",
            "prompts": len(records),
            "bit_exact": len(records),
            "text_exact": len(records),
            "token_ids_compared": sum(
                1 for r in records if isinstance(r.get("completion_token_ids"), list)
            ),
            "token_sources": dict(Counter(r.get("token_source", "none") for r in records)),
            "logprobs_available": any(r.get("logprobs") is not None for r in records),
            "divergences": [],
            "candidate": {"label": meta["label"], "base_url": args.base_url, "model": args.model},
        }
        return verdict, doc
    base = _load_baseline(baseline_path, test)
    _validate_meta_match(base.get("meta", {}), meta, test)
    by_id = {}
    for rec in base["records"]:
        pid = rec.get("prompt_id")
        if pid in by_id:
            raise ValueError(f"baseline has duplicate prompt_id {pid}")
        by_id[pid] = rec
    divs = []
    exact = 0
    text_exact = 0
    token_compared = 0
    sources = Counter()
    logprobs_available = False
    for cur in records:
        pid = cur["prompt_id"]
        if pid not in by_id:
            raise ValueError(f"baseline missing prompt_id {pid}")
        ref = by_id[pid]
        cmp = compare_records(ref, cur)
        sources[ref.get("token_source", "none")] += 1
        sources[cur.get("token_source", "none")] += 1
        if ref.get("logprobs") is not None or cur.get("logprobs") is not None:
            logprobs_available = True
        if cmp["bit_exact"]:
            exact += 1
        if cmp["text_exact"]:
            text_exact += 1
        if cmp["token_ids_compared"]:
            token_compared += 1
        if not cmp["bit_exact"]:
            d = dict(cmp["first_divergence"] or {})
            d.update(
                {
                    "prompt_id": pid,
                    "prompt": cur.get("prompt"),
                    "ref_preview": (ref.get("content") or "")[:240],
                    "cand_preview": (cur.get("content") or "")[:240],
                    "ref_token_ids": ref.get("completion_token_ids"),
                    "cand_token_ids": cur.get("completion_token_ids"),
                    "token_ids_compared": cmp["token_ids_compared"],
                }
            )
            divs.append(d)
    verdict = {
        "schema": SCHEMA,
        "test": test,
        "status": "pass" if not divs else "fail",
        "prompts": len(records),
        "bit_exact": exact,
        "text_exact": text_exact,
        "token_ids_compared": token_compared,
        "token_sources": dict(sources),
        "logprobs_available": logprobs_available,
        "divergences": divs,
        "baseline": {"path": baseline_path, "label": base.get("meta", {}).get("label")},
        "candidate": {"label": meta["label"], "base_url": args.base_url, "model": args.model},
    }
    return verdict, _capture_doc(test, meta, records)


def _result_view(rec: dict) -> dict:
    return {
        "prompt_id": rec.get("prompt_id"),
        "request_id": rec.get("request_id"),
        "completion_token_ids": rec.get("completion_token_ids"),
        "token_source": rec.get("token_source"),
        "text_sha256": rec.get("text_sha256"),
        "content": rec.get("content"),
        "reasoning_content": rec.get("reasoning_content"),
        "finish_reason": rec.get("finish_reason"),
        "latency_ms": rec.get("latency_ms"),
        "logprobs": rec.get("logprobs"),
    }


def _run_barrier(client: GatewayClient, items: list[dict], args) -> tuple[list[dict], float]:
    n = len(items)
    barrier = threading.Barrier(n + 1)
    results: list[dict | None] = [None] * n
    errors: list[BaseException | None] = [None] * n
    t_start = [0.0]

    def worker(idx: int):
        try:
            barrier.wait(timeout=10.0)
            rec = run_prompt(
                client,
                items[idx],
                max_tokens=args.max_tokens,
                temperature=0.0,
                seed=None,
                want_logprobs=args.request_logprobs,
                metadata={"det_replay_streams": n, "det_replay_slot": idx},
            )
            results[idx] = rec
        except BaseException as exc:  # noqa: BLE001
            errors[idx] = exc

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
    for t in threads:
        t.start()
    t0 = time.monotonic()
    barrier.wait(timeout=10.0)
    t_start[0] = t0
    for t in threads:
        t.join(timeout=max(30.0, args.timeout + 5.0))
    wall_ms = (time.monotonic() - t0) * 1000.0
    for i, t in enumerate(threads):
        if t.is_alive():
            raise GatewayError(f"barrier stream {i} did not finish")
        if errors[i] is not None:
            raise GatewayError(f"barrier stream {i} failed: {errors[i]}") from errors[i]
    return [r for r in results if r is not None], wall_ms


def _div_summary(d: dict) -> dict:
    return {
        "position": d.get("position", d.get("position_char")),
        "unit": d.get("unit"),
        "ref_token": d.get("ref_token"),
        "cand_token": d.get("cand_token"),
        "ref_len": d.get("ref_len", d.get("ref_len_chars")),
        "cand_len": d.get("cand_len", d.get("cand_len_chars")),
        "ref_top_logprobs": d.get("ref_top_logprobs"),
        "cand_top_logprobs": d.get("cand_top_logprobs"),
    }


def _first_diff_summary(ref: dict, cand: dict) -> dict | None:
    cmp = compare_records(ref, cand)
    if cmp["bit_exact"]:
        return None
    out = _div_summary(cmp["first_divergence"] or {})
    out["token_ids_compared"] = cmp["token_ids_compared"]
    return out


def run_c(client: GatewayClient, prompts: list[dict], args) -> dict:
    if len(prompts) < max(args.stream_counts):
        raise ValueError(
            f"test C needs at least {max(args.stream_counts)} prompts, got {len(prompts)}"
        )
    solo_runs = []
    for r in range(args.solo_repeats):
        run = {}
        for item in prompts[: max(args.stream_counts)]:
            run[item["id"]] = run_prompt(
                client,
                item,
                max_tokens=args.max_tokens,
                temperature=0.0,
                seed=None,
                want_logprobs=args.request_logprobs,
            )
        solo_runs.append(run)

    solo_repeat_divs = []
    for r in range(1, len(solo_runs)):
        for pid, base in solo_runs[0].items():
            cur = solo_runs[r].get(pid)
            if cur is None:
                continue
            d = _first_diff_summary(base, cur)
            if d is not None:
                d.update({"repeat": r, "prompt_id": pid})
                solo_repeat_divs.append(d)

    conc = []
    for rep in range(args.repeats):
        for s in args.stream_counts:
            items = prompts[:s]
            recs, wall_ms = _run_barrier(client, items, args)
            conc.append(
                {
                    "S": s,
                    "repeat": rep,
                    "wall_ms": round(wall_ms, 3),
                    "streams": [_result_view(r) for r in recs],
                    "_raw": recs,
                }
            )

    # Run-to-run determinism: same S/slot, repeat r vs repeat 0 and r-1.
    same_s_divs = []
    for s in args.stream_counts:
        runs = sorted([x for x in conc if x["S"] == s], key=lambda x: x["repeat"])
        for r in range(1, len(runs)):
            for slot in range(s):
                base = runs[0]["_raw"][slot]
                cur = runs[r]["_raw"][slot]
                d = _first_diff_summary(base, cur)
                if d is not None:
                    d.update(
                        {
                            "S": s,
                            "repeat": r,
                            "slot": slot,
                            "prompt_id": cur["prompt_id"],
                        }
                    )
                    same_s_divs.append(d)

    # Solo parity: synchronized S stream vs S=1 solo reference (same prompt/order).
    solo_divs = []
    for entry in conc:
        s = entry["S"]
        for slot, cur in enumerate(entry["_raw"]):
            ref = solo_runs[0][cur["prompt_id"]]
            d = _first_diff_summary(ref, cur)
            if d is not None:
                d.update(
                    {
                        "S": s,
                        "repeat": entry["repeat"],
                        "slot": slot,
                        "prompt_id": cur["prompt_id"],
                        "solo_ref": _result_view(ref),
                        "concurrent": _result_view(cur),
                    }
                )
                solo_divs.append(d)

    # Cross-S drift for repeat 0 same prompt slots.
    cross_s_divs = []
    counts = sorted(args.stream_counts)
    for i in range(len(counts)):
        for j in range(i + 1, len(counts)):
            sa, sb = counts[i], counts[j]
            ra = [x for x in conc if x["S"] == sa and x["repeat"] == 0][0]
            rb = [x for x in conc if x["S"] == sb and x["repeat"] == 0][0]
            by_pid = {r["prompt_id"]: r for r in rb["_raw"]}
            for r in ra["_raw"]:
                if r["prompt_id"] not in by_pid:
                    continue
                d = _first_diff_summary(r, by_pid[r["prompt_id"]])
                if d is not None:
                    d.update({"S_a": sa, "S_b": sb, "prompt_id": r["prompt_id"]})
                    cross_s_divs.append(d)

    solo_repeat_exact = not solo_repeat_divs
    same_s_exact = not same_s_divs
    solo_parity_exact = not solo_divs
    positions = [
        x["position"] for x in solo_divs if isinstance(x.get("position"), int)
    ]
    diagnosis = []
    if not solo_repeat_exact:
        diagnosis.append("solo_run_to_run_nondeterministic")
    if not same_s_exact:
        diagnosis.append("concurrent_same_S_run_to_run_nondeterministic")
    if solo_repeat_exact and same_s_exact and not solo_parity_exact:
        diagnosis.append("deterministic_batch_size_sensitive")
    if solo_repeat_exact and same_s_exact and solo_parity_exact:
        diagnosis.append("exact_parity")
    gates = {
        "run_to_run_determinism": solo_repeat_exact and same_s_exact,
        "solo_parity": solo_parity_exact,
    }
    passed = gates["run_to_run_determinism"] and (
        solo_parity_exact if args.require_solo_parity else True
    )
    conc_view = []
    for entry in conc:
        conc_view.append(
            {
                "S": entry["S"],
                "repeat": entry["repeat"],
                "wall_ms": entry["wall_ms"],
                "streams": entry["streams"],
            }
        )
    return {
        "schema": SCHEMA,
        "test": "c",
        "status": "pass" if passed else "fail",
        "gates": gates,
        "diagnosis": diagnosis,
        "solo_repeats": args.solo_repeats,
        "repeats": args.repeats,
        "stream_counts": args.stream_counts,
        "solo": [
            {pid: _result_view(rec) for pid, rec in run.items()} for run in solo_runs
        ],
        "concurrent": conc_view,
        "solo_repeat_divergences": solo_repeat_divs,
        "same_S_repeat_divergences": same_s_divs,
        "solo_parity_divergences_count": len(solo_divs),
        "solo_parity_first_divergence_min": min(positions) if positions else None,
        "solo_parity_divergences": solo_divs,
        "cross_S_divergences": cross_s_divs,
        "trace_misses": client.trace_misses,
    }


# ----------------------------- statistics ---------------------------------


def _gammainc_upper(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x)."""
    if a <= 0.0 or x < 0.0:
        raise ValueError("bad gamma args")
    if x == 0.0:
        return 1.0
    eps = 1e-14
    if x < a + 1.0:
        # Series for P(a,x), Q = 1 - P
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(1000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * eps:
                break
        p = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p))
    # Continued fraction for Q(a,x)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if b != 0.0 else 1.0 / tiny
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    q = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return max(0.0, min(1.0, q))


def chi_square_counts(c1: Counter, c2: Counter) -> dict:
    n1 = sum(c1.values())
    n2 = sum(c2.values())
    if n1 == 0 or n2 == 0:
        return {"chi2": 0.0, "df": 0, "p_value": 1.0, "min_expected": 0.0, "cells": 0}
    keys = sorted(set(c1) | set(c2), key=lambda x: (str(type(x)), str(x)))
    n = n1 + n2
    stat = 0.0
    min_exp = float("inf")
    cells = 0
    for k in keys:
        o1 = c1.get(k, 0)
        o2 = c2.get(k, 0)
        e1 = n1 * (o1 + o2) / n
        e2 = n2 * (o1 + o2) / n
        if o1 + o2 == 0:
            continue
        cells += 1
        min_exp = min(min_exp, e1, e2)
        stat += (o1 - e1) ** 2 / e1 + (o2 - e2) ** 2 / e2
    df = max(0, cells - 1)
    p = 1.0 if df <= 0 else _gammainc_upper(df / 2.0, stat / 2.0)
    return {
        "chi2": stat,
        "df": df,
        "p_value": p,
        "min_expected": min_exp if min_exp != float("inf") else 0.0,
        "cells": cells,
        "n1": n1,
        "n2": n2,
    }


def ks_two_sample(c1: Counter, c2: Counter) -> dict:
    n1 = sum(c1.values())
    n2 = sum(c2.values())
    if n1 == 0 or n2 == 0:
        return {"D": 0.0, "p_value": 1.0, "n1": n1, "n2": n2}
    keys = sorted(set(c1) | set(c2), key=lambda x: (str(type(x)), str(x)))
    f1 = f2 = 0.0
    dmax = 0.0
    for k in keys:
        f1 += c1.get(k, 0) / n1
        f2 += c2.get(k, 0) / n2
        dmax = max(dmax, abs(f1 - f2))
    en = math.sqrt(n1 * n2 / (n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * dmax
    p = 0.0
    if dmax == 0.0:
        p = 1.0
    else:
        for k in range(1, 101):
            term = math.exp(-2.0 * (k * k) * lam * lam)
            p += (1.0 if k % 2 == 1 else -1.0) * term
        p = max(0.0, min(1.0, 2.0 * p))
    return {"D": dmax, "p_value": p, "n1": n1, "n2": n2}


def tv_distance(c1: Counter, c2: Counter) -> float:
    n1 = sum(c1.values())
    n2 = sum(c2.values())
    if n1 == 0 or n2 == 0:
        return 0.0
    keys = set(c1) | set(c2)
    return 0.5 * sum(abs(c1.get(k, 0) / n1 - c2.get(k, 0) / n2) for k in keys)


def permutation_test_counts(
    c1: Counter, c2: Counter, kind: str, permutations: int, seed: int
) -> dict:
    n1 = sum(c1.values())
    n2 = sum(c2.values())
    if n1 == 0 or n2 == 0:
        return {"p_value": 1.0, "permutations": 0}
    labels = sorted(set(c1) | set(c2), key=lambda x: (str(type(x)), str(x)))
    comb = [c1.get(k, 0) + c2.get(k, 0) for k in labels]
    if kind == "tv":
        obs = tv_distance(c1, c2)
    elif kind == "chi2":
        obs = chi_square_counts(c1, c2)["chi2"]
    else:
        raise ValueError(kind)
    pool = []
    for i, cnt in enumerate(comb):
        pool.extend([i] * cnt)
    total = len(pool)
    rng = random.Random(seed)
    hits = 0
    for _ in range(permutations):
        rng.shuffle(pool)
        a = Counter(pool[:n1])
        b = Counter(pool[n1:])
        if kind == "tv":
            stat = 0.5 * sum(
                abs((a.get(i, 0) / n1) - (b.get(i, 0) / n2)) for i in range(len(labels))
            )
        else:
            stat = 0.0
            n = n1 + n2
            for i in range(len(labels)):
                o1 = a.get(i, 0)
                o2 = b.get(i, 0)
                c = o1 + o2
                if not c:
                    continue
                e1 = n1 * c / n
                e2 = n2 * c / n
                stat += (o1 - e1) ** 2 / e1 + (o2 - e2) ** 2 / e2
        if stat >= obs - 1e-12:
            hits += 1
    return {
        "p_value": (hits + 1.0) / (permutations + 1.0),
        "permutations": permutations,
        "observed": obs,
    }


def _first_token_counts(records: list[dict], token_pos: int = 0) -> tuple[Counter, str]:
    cnt = Counter()
    kind = "token_id"
    for r in records:
        toks = r.get("completion_token_ids")
        if isinstance(toks, list) and len(toks) > token_pos:
            cnt[toks[token_pos]] += 1
        else:
            kind = "text"
            text = (r.get("content") or "") + (r.get("reasoning_content") or "")
            cnt[text if token_pos == 0 else text[: max(1, token_pos + 1)]] += 1
    return cnt, kind


def _pooled_token_counts(records: list[dict]) -> tuple[Counter, str]:
    cnt = Counter()
    kind = "token_id"
    for r in records:
        toks = r.get("completion_token_ids")
        if isinstance(toks, list) and toks:
            for t in toks:
                cnt[t] += 1
        else:
            kind = "text"
            cnt[(r.get("content") or "") + (r.get("reasoning_content") or "")] += 1
    return cnt, kind


def _logprob_stats(records: list[dict]) -> dict:
    have = [
        r for r in records if isinstance(r.get("logprobs"), list) and r["logprobs"]
    ]
    if not have:
        return {"available": False}
    return {"available": True, "count": len(have)}


def _logprob_vectors(records: list[dict], position: int = 0):
    chosen = []
    maxima = []
    top_maps = []
    for r in records:
        lps = r.get("logprobs")
        if not isinstance(lps, list) or position >= len(lps):
            continue
        item = lps[position]
        chosen.append(float(item.get("logprob", 0.0)))
        top = item.get("top_logprobs") or []
        vals = [float(x.get("logprob", -1e9)) for x in top]
        maxima.append(max(vals) if vals else float(item.get("logprob", 0.0)))
        m = {}
        for x in top:
            tok = x.get("token")
            try:
                p = math.exp(float(x.get("logprob", -1e9)))
            except OverflowError:
                p = 0.0
            m[tok] = m.get(tok, 0.0) + p
        top_maps.append(m)
    return chosen, maxima, top_maps


def _mean_top_distribution(top_maps: list[dict]) -> Counter:
    if not top_maps:
        return Counter()
    union = set()
    for m in top_maps:
        union |= set(m)
    sums = {k: 0.0 for k in union}
    for m in top_maps:
        for k, v in m.items():
            sums[k] += v
    z = sum(sums.values())
    if z <= 0:
        return Counter()
    # Scale by 1e6 integer-ish? Keep floats as counts weighted; stats use
    # Counter sums, so encode probabilities scaled to weights as Fraction-like
    # ints: use scaled ints to stay exact enough for chi2/KS/TV.
    scale = 1_000_000
    return Counter({k: int(round(v / z * scale)) for k, v in sums.items()})


def run_d(
    client: GatewayClient,
    prompts: list[dict],
    args,
    baseline_path: str | None,
) -> tuple[dict, dict | None]:
    d_prompts = prompts[: args.d_prompt_count]
    if not d_prompts:
        raise ValueError("test D has no prompts")
    meta = {
        "base_url": args.base_url,
        "model": args.model,
        "label": args.candidate_label if baseline_path else (args.record_label or "d"),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "samples": args.samples,
        "seed_base": args.seed_base,
        "d_max_tokens": args.d_max_tokens,
        "d_prompt_count": args.d_prompt_count,
        "prompts": d_prompts,
        "test": "d",
    }
    records = []
    for item in d_prompts:
        for i in range(args.samples):
            rec = run_prompt(
                client,
                item,
                max_tokens=args.d_max_tokens,
                temperature=args.temperature,
                seed=args.seed_base + i,
                top_p=args.top_p,
                want_logprobs=args.request_logprobs,
            )
            rec["sample_index"] = i
            rec["seed"] = args.seed_base + i
            records.append(rec)
    if not baseline_path:
        doc = _capture_doc("d", meta, records)
        lp_avail = any(isinstance(r.get("logprobs"), list) and r["logprobs"] for r in records)
        verdict = {
            "schema": SCHEMA,
            "test": "d",
            "status": "captured",
            "biased": False,
            "samples_baseline": len(records),
            "samples_candidate": 0,
            "n_tests": 0,
            "alpha": args.alpha,
            "alpha_bonferroni": 0.0,
            "min_p_value": None,
            "significant_tests": [],
            "logprobs_available": lp_avail,
            "logprobs_note": None,
            "tests": [],
            "candidate": {"label": meta["label"], "base_url": args.base_url, "model": args.model},
        }
        return verdict, doc
    base = _load_baseline(baseline_path, "d")
    _validate_meta_match(base.get("meta", {}), meta, "d")
    ref_records = base["records"]
    if not ref_records:
        raise ValueError("baseline D has no records")

    tests = []

    def add_token_test(name, c_a, c_b, kind_label):
        cs = chi_square_counts(c_a, c_b)
        ks = ks_two_sample(c_a, c_b)
        tv = tv_distance(c_a, c_b)
        perm_tv = (
            permutation_test_counts(c_a, c_b, "tv", args.permutations, args.seed_base + 101)
            if args.permutations > 0
            else None
        )
        tests.append(
            {
                "name": name,
                "kind": kind_label,
                "n_a": sum(c_a.values()),
                "n_b": sum(c_b.values()),
                "chi_square": cs,
                "ks": ks,
                "tv": tv,
                "tv_permutation": perm_tv,
            }
        )

    c1_first, kind1 = _first_token_counts(ref_records, 0)
    c2_first, kind2 = _first_token_counts(records, 0)
    add_token_test("first_token", c1_first, c2_first, kind1 if kind1 == kind2 else "mixed")
    c1_pool, kp1 = _pooled_token_counts(ref_records)
    c2_pool, kp2 = _pooled_token_counts(records)
    add_token_test("pooled_tokens", c1_pool, c2_pool, kp1 if kp1 == kp2 else "mixed")
    for pos in range(1, args.d_max_tokens):
        a, _ = _first_token_counts(ref_records, pos)
        b, _ = _first_token_counts(records, pos)
        if sum(a.values()) and sum(b.values()):
            add_token_test(f"token_position_{pos}", a, b, kind1)

    lp_a = _logprob_stats(ref_records)
    lp_b = _logprob_stats(records)
    logprobs_available = lp_a.get("available", False) and lp_b.get("available", False)
    logprobs_note = None
    if lp_a.get("available") != lp_b.get("available"):
        logprobs_note = "logprobs present on only one side; logprob tests skipped"
    if logprobs_available:
        ca_ch, ma_ch, tma = _logprob_vectors(ref_records, 0)
        cb_ch, mb_ch, tmb = _logprob_vectors(records, 0)
        if ca_ch and cb_ch:
            # Scalar KS on chosen token logprob and max logprob: encode as
            # ordered integer quantized samples? Use exact two-sample KS on
            # sorted float arrays directly.
            ks_ch = _ks_float(ca_ch, cb_ch)
            ks_max = _ks_float(ma_ch, mb_ch)
            tv_top = tv_distance(_mean_top_distribution(tma), _mean_top_distribution(tmb))
            tests.append(
                {
                    "name": "logprob_chosen_scalar_ks",
                    "kind": "float_ks",
                    "n_a": len(ca_ch),
                    "n_b": len(cb_ch),
                    "ks_float": ks_ch,
                    "mean_a": sum(ca_ch) / len(ca_ch),
                    "mean_b": sum(cb_ch) / len(cb_ch),
                }
            )
            tests.append(
                {
                    "name": "logprob_max_scalar_ks",
                    "kind": "float_ks",
                    "n_a": len(ma_ch),
                    "n_b": len(mb_ch),
                    "ks_float": ks_max,
                    "mean_a": sum(ma_ch) / len(ma_ch),
                    "mean_b": sum(mb_ch) / len(mb_ch),
                }
            )
            tests.append(
                {
                    "name": "logprob_topk_tv",
                    "kind": "topk",
                    "tv": tv_top,
                }
            )

    # Count p-values from tests that carry one.
    pvals = []
    for t in tests:
        if "chi_square" in t:
            pvals.append(t["chi_square"]["p_value"])
            pvals.append(t["ks"]["p_value"])
            if t.get("tv_permutation"):
                pvals.append(t["tv_permutation"]["p_value"])
        if "ks_float" in t:
            pvals.append(t["ks_float"]["p_value"])
        if t["name"] == "logprob_topk_tv":
            # Conservative threshold tied to TV; report separately, not a p.
            pass
    n_tests = max(1, len(pvals))
    alpha_adj = args.alpha / n_tests
    significant = []
    for t in tests:
        if "chi_square" in t:
            for label, p in (
                ("chi_square", t["chi_square"]["p_value"]),
                ("ks", t["ks"]["p_value"]),
            ):
                if p < alpha_adj:
                    significant.append(
                        {"test": t["name"], "stat": label, "p_value": p, "alpha": alpha_adj}
                    )
            if t.get("tv_permutation") and t["tv_permutation"]["p_value"] < alpha_adj:
                significant.append(
                    {
                        "test": t["name"],
                        "stat": "tv_permutation",
                        "p_value": t["tv_permutation"]["p_value"],
                        "alpha": alpha_adj,
                    }
                )
        if "ks_float" in t and t["ks_float"]["p_value"] < alpha_adj:
            significant.append(
                {
                    "test": t["name"],
                    "stat": "ks_float",
                    "p_value": t["ks_float"]["p_value"],
                    "alpha": alpha_adj,
                }
            )
    if "logprob_topk_tv" in [t["name"] for t in tests]:
        lt = [t for t in tests if t["name"] == "logprob_topk_tv"][0]
        if lt["tv"] >= args.min_logprob_tv:
            significant.append(
                {
                    "test": "logprob_topk_tv",
                    "stat": "tv",
                    "tv": lt["tv"],
                    "threshold": args.min_logprob_tv,
                }
            )
    biased = bool(significant)
    min_p = min(pvals) if pvals else None
    verdict = {
        "schema": SCHEMA,
        "test": "d",
        "status": "fail" if biased else "pass",
        "biased": biased,
        "samples_baseline": len(ref_records),
        "samples_candidate": len(records),
        "n_tests": n_tests,
        "alpha": args.alpha,
        "alpha_bonferroni": alpha_adj,
        "min_p_value": min_p,
        "significant_tests": significant,
        "logprobs_available": logprobs_available,
        "logprobs_note": logprobs_note,
        "tests": tests,
        "baseline": {"path": baseline_path, "label": base.get("meta", {}).get("label")},
        "candidate": {"label": meta["label"], "base_url": args.base_url, "model": args.model},
    }
    return verdict, _capture_doc("d", meta, records)


def _ks_float(a: list[float], b: list[float]) -> dict:
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return {"D": 0.0, "p_value": 1.0, "n1": n1, "n2": n2}
    sa, sb = sorted(a), sorted(b)
    i = j = 0
    dmax = 0.0
    while i < n1 and j < n2:
        if sa[i] < sb[j]:
            i += 1
        elif sa[i] > sb[j]:
            j += 1
        else:
            v = sa[i]
            while i < n1 and sa[i] == v:
                i += 1
            while j < n2 and sb[j] == v:
                j += 1
        dmax = max(dmax, abs(i / n1 - j / n2))
    en = math.sqrt(n1 * n2 / (n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * dmax
    if dmax == 0.0:
        p = 1.0
    else:
        s = 0.0
        for k in range(1, 101):
            s += (1.0 if k % 2 == 1 else -1.0) * math.exp(-2.0 * k * k * lam * lam)
        p = max(0.0, min(1.0, 2.0 * s))
    return {"D": dmax, "p_value": p, "n1": n1, "n2": n2}


# ---------------------------------- CLI ------------------------------------


def build_client(args, trace_reader) -> GatewayClient:
    api_key = args.api_key or os.environ.get("HALOMESH_API_KEY")
    return GatewayClient(
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        timeout=args.timeout,
        logprobs_top_k=args.top_logprobs,
        logprobs_fallback=not args.no_logprobs_fallback,
        trace_reader=trace_reader,
        trace_wait=args.trace_wait,
    )


def _parse_counts(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        v = int(part)
        if v < 2:
            raise ValueError("stream counts must be >= 2")
        out.append(v)
    if not out:
        raise ValueError("stream counts empty")
    return sorted(set(out))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", choices=["a", "b", "c", "d", "all"], default="a")
    p.add_argument("--base-url", default="http://127.0.0.1:18080")
    p.add_argument("--api-key", default=None)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--prompts-file", default=None)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--baseline", default=None)
    p.add_argument("--record", default=None)
    p.add_argument("--json-out", default=None)
    p.add_argument("--record-label", default=None)
    p.add_argument("--candidate-label", default=None)
    p.add_argument("--trace-file", default=None)
    p.add_argument("--trace-wait", type=float, default=2.0)
    p.add_argument("--top-logprobs", type=int, default=5)
    p.add_argument("--request-logprobs", dest="request_logprobs", action="store_true")
    p.add_argument("--no-request-logprobs", dest="request_logprobs", action="store_false")
    p.set_defaults(request_logprobs=True)
    p.add_argument("--no-logprobs-fallback", action="store_true")
    # Test C
    p.add_argument("--stream-counts", default="2,4,8")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--solo-repeats", type=int, default=2)
    p.add_argument("--require-solo-parity", action="store_true")
    # Test D
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--d-max-tokens", type=int, default=1)
    p.add_argument("--d-prompt-count", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--permutations", type=int, default=400)
    p.add_argument("--min-logprob-tv", type=float, default=0.02)
    args = p.parse_args(argv)
    args.stream_counts = _parse_counts(args.stream_counts)
    if args.repeats < 1 or args.solo_repeats < 1:
        raise SystemExit("repeats and solo-repeats must be >= 1")
    if args.samples < 2:
        raise SystemExit("samples must be >= 2")
    if args.max_tokens < 1 or args.d_max_tokens < 1:
        raise SystemExit("max tokens must be >= 1")
    return args


def _print_verdict(verdict: dict):
    test = verdict.get("test")
    status = verdict.get("status")
    if test in ("a", "b"):
        print(
            f"[{test}] {status}: bit_exact={verdict['bit_exact']}/{verdict['prompts']} "
            f"text_exact={verdict['text_exact']}/{verdict['prompts']} "
            f"token_ids_compared={verdict['token_ids_compared']} "
            f"logprobs={verdict['logprobs_available']}"
        )
        for d in verdict["divergences"][:8]:
            print(
                f"  drift prompt={d['prompt_id']} pos={d.get('position')} "
                f"unit={d.get('unit')} ref={d.get('ref_token')} cand={d.get('cand_token')}"
            )
        if len(verdict["divergences"]) > 8:
            print(f"  ... {len(verdict['divergences']) - 8} more")
    elif test == "c":
        g = verdict["gates"]
        print(
            f"[c] {status}: determinism={g['run_to_run_determinism']} "
            f"solo_parity={g['solo_parity']} diagnosis={','.join(verdict['diagnosis'])} "
            f"solo_divs={verdict['solo_parity_divergences_count']} "
            f"same_S_divs={len(verdict['same_S_repeat_divergences'])} "
            f"min_pos={verdict['solo_parity_first_divergence_min']}"
        )
        for d in verdict["solo_parity_divergences"][:6]:
            print(
                f"  solo-vs-S{d['S']} rep={d['repeat']} slot={d['slot']} "
                f"pid={d['prompt_id']} pos={d.get('position')}"
            )
    elif test == "d":
        print(
            f"[d] {status}: biased={verdict['biased']} "
            f"n={verdict['samples_baseline']}/{verdict['samples_candidate']} "
            f"min_p={verdict['min_p_value']} alpha_adj={verdict['alpha_bonferroni']:.3g} "
            f"logprobs={verdict['logprobs_available']}"
        )
        for s in verdict["significant_tests"][:8]:
            print(f"  significant test={s['test']} stat={s['stat']} p={s.get('p_value')}")
    else:
        print(f"{status}")


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        prompts = load_prompts(args.prompts_file, args.max_tokens)
        trace = TraceReader(args.trace_file) if args.trace_file else None
        client = build_client(args, trace)
        outputs = {}
        record_docs = {}

        tests = ["a", "b", "c", "d"] if args.test == "all" else [args.test]
        for test in tests:
            if test in ("a", "b"):
                baseline = args.baseline
                if baseline is None and args.test == "all":
                    # all without baseline just captures A/B in memory.
                    verdict, doc = run_ab(test, client, prompts, args, None)
                    verdict["note"] = "captured_only_no_baseline"
                else:
                    verdict, doc = run_ab(test, client, prompts, args, baseline)
                outputs[test] = verdict
                record_docs[test] = doc
            elif test == "c":
                outputs["c"] = run_c(client, prompts, args)
            elif test == "d":
                baseline = args.baseline
                if baseline is None and args.test == "all":
                    verdict, doc = run_d(client, prompts, args, None)
                    verdict["status"] = "captured"
                    verdict["note"] = "captured_only_no_baseline"
                else:
                    verdict, doc = run_d(client, prompts, args, baseline)
                outputs["d"] = verdict
                record_docs["d"] = doc

        if args.record:
            if args.test == "all":
                _write_json(args.record, {"schema": SCHEMA, **record_docs})
            else:
                doc = record_docs.get(args.test)
                if doc is not None:
                    _write_json(args.record, doc)
        if args.json_out:
            out = outputs if args.test == "all" else outputs[args.test]
            _write_json(args.json_out, out)
        for test in tests:
            _print_verdict(outputs[test])
        failed = any(outputs[t].get("status") == "fail" for t in tests)
        return 1 if failed else 0
    except (ValueError, GatewayError, SchemaError, KeyError) as exc:
        print(f"det_replay_verify: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
