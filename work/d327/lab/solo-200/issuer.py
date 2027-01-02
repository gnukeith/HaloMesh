#!/usr/bin/env python3
"""Synthetic in-memory issuer for first-solo b8 measurement validity.

Models the pinned b8 control-plane lifecycle without sockets/files/weights/keys:
metrics.rs RangeAccum + Prometheus rendering, live-prefix scope/match/divergence,
http.rs stream/non-stream record order, `.max(1)` clamp, wire role/delta/finish/usage
frames, ffi single-request step/seq ids, forward.cpp RNG coordinate formula
(step_id ^ seq_id ^ emit_index), EOS/Length finish, producer timestamps and a
separate client-delivery clock.  All outputs are deterministic synthetic bytes.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass

MASK64 = (1 << 64) - 1
VOCAB = 256
EOS_ID = 2
PAGE_TOKENS = 128
LIVE_PREFIX_MIN_TOKENS = 129
DEFAULT_SOLO_CHUNK = 8192
MAX_TRACKED_MODELS = 64
SCHEMA = "halomesh.b8.solo.v1"


def mix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


class Rng:
    def __init__(self, seed: int):
        self.state = seed if seed else 0x9E3779B97F4A7C15

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64


def filtered_rng(seed: int, step: int, sequence: int, position: int) -> Rng:
    return Rng(mix64(mix64((seed ^ step) & MASK64) ^ ((sequence << 32) & MASK64) ^ position))


def format_milli(v: int) -> str:
    return f"{v // 1000}.{v % 1000:03d}"


def sanitize_model_key(model: str) -> str:
    out = []
    for ch in model[:128]:
        out.append("_" if ch in "\n\r\0" else ch)
    return "".join(out)


def escape_prometheus_label(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def compute_decode_tps_x1000(output_tokens: int, first_ns: int, last_ns: int) -> int | None:
    if output_tokens <= 1:
        return None
    decode_ns = max(0, last_ns - first_ns)
    if decode_ns == 0:
        return None
    return ((output_tokens - 1) * 1_000_000_000_000) // decode_ns


@dataclass
class Range:
    min: int = 0
    avg: int = 0
    max: int = 0
    samples: int = 0
    _sum: int = 0

    def record(self, value: int) -> None:
        if self.samples == 0:
            self.min = self.max = value
        else:
            self.min = min(self.min, value)
            self.max = max(self.max, value)
        self._sum += value
        self.samples += 1
        self.avg = self._sum // self.samples


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0


class Metrics:
    """Exact scalar + range behavior of control-plane/src/metrics.rs."""

    def __init__(self):
        self.requests = 0
        self.ttft = Range()
        self.tps = Range()
        self.decode = Range()
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_hit_tokens = 0
        self.armor_opt_outs = 0
        self.prefix_lookups = 0
        self.prefix_first_diff_page_last = -1
        self.prefix_diverged_before_system_tools = 0
        self.prefix_hit_ratio_milli_sum = 0
        self.prefix_hit_ratio_milli_count = 0
        self.per_user: dict[int, Usage] = {}
        self.per_model: dict[str, Usage] = {}

    def record_prefix_lookup(self, first_diff_page: int, diverged: bool, hit_ratio_milli: int) -> None:
        self.prefix_lookups += 1
        self.prefix_first_diff_page_last = first_diff_page
        if diverged:
            self.prefix_diverged_before_system_tools += 1
        self.prefix_hit_ratio_milli_sum += hit_ratio_milli
        self.prefix_hit_ratio_milli_count += 1

    def record(self, *, user_id: int, model: str, input_tokens: int, output_tokens: int,
               ttft_ms: int, tps_x1000: int, decode_x1000: int | None,
               cache_hit_tokens: int, armor_opt_out: bool) -> None:
        self.requests += 1
        self.ttft.record(ttft_ms)
        self.tps.record(tps_x1000)
        if decode_x1000 is not None:
            self.decode.record(decode_x1000)
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cache_hit_tokens += cache_hit_tokens
        if armor_opt_out:
            self.armor_opt_outs += 1
        u = self.per_user.setdefault(user_id, Usage())
        u.input_tokens += input_tokens
        u.output_tokens += output_tokens
        u.requests += 1
        key = sanitize_model_key(model)
        if key not in self.per_model and len(self.per_model) >= MAX_TRACKED_MODELS:
            key = "__other__"
        m = self.per_model.setdefault(key, Usage())
        m.input_tokens += input_tokens
        m.output_tokens += output_tokens
        m.requests += 1

    @property
    def prefix_hit_ratio_milli_avg(self) -> int:
        if self.prefix_hit_ratio_milli_count == 0:
            return 0
        return self.prefix_hit_ratio_milli_sum // self.prefix_hit_ratio_milli_count

    def render(self) -> str:
        L = []
        L.append(f"halomesh_requests_total {self.requests}")
        L.append(f"halomesh_ttft_ms_min {self.ttft.min}")
        L.append(f"halomesh_ttft_ms_avg {self.ttft.avg}")
        L.append(f"halomesh_ttft_ms_max {self.ttft.max}")
        for name, r in (
            ("halomesh_tokens_per_second", self.tps),
            ("halomesh_decode_tokens_per_second", self.decode),
        ):
            L.append(f"{name}_min {format_milli(r.min)}")
            L.append(f"{name}_avg {format_milli(r.avg)}")
            L.append(f"{name}_max {format_milli(r.max)}")
        L.append(f"halomesh_input_tokens_total {self.input_tokens}")
        L.append(f"halomesh_output_tokens_total {self.output_tokens}")
        L.append(f"halomesh_prefix_cache_hits_total {self.cache_hit_tokens}")
        L.append(f"halomesh_armor_opt_outs_total {self.armor_opt_outs}")
        L.append(f"halomesh_prefix_lookups_total {self.prefix_lookups}")
        L.append(f"halomesh_prefix_first_diff_page_last {self.prefix_first_diff_page_last}")
        L.append(
            f"halomesh_prefix_diverged_before_system_tools_total "
            f"{self.prefix_diverged_before_system_tools}"
        )
        L.append(f"halomesh_prefix_hit_ratio_milli_avg {self.prefix_hit_ratio_milli_avg}")
        for uid in sorted(self.per_user):
            u = self.per_user[uid]
            L.append(f'halomesh_user_input_tokens_total{{user_id="{uid}"}} {u.input_tokens}')
            L.append(f'halomesh_user_output_tokens_total{{user_id="{uid}"}} {u.output_tokens}')
            L.append(f'halomesh_user_requests_total{{user_id="{uid}"}} {u.requests}')
        for model in sorted(self.per_model):
            u = self.per_model[model]
            esc = escape_prometheus_label(model)
            L.append(f'halomesh_model_input_tokens_total{{model="{esc}"}} {u.input_tokens}')
            L.append(f'halomesh_model_output_tokens_total{{model="{esc}"}} {u.output_tokens}')
            L.append(f'halomesh_model_requests_total{{model="{esc}"}} {u.requests}')
        return "\n".join(L) + "\n"


@dataclass
class Auth:
    user_id: int
    admin: bool = False
    armor_default: bool = True


@dataclass
class Config:
    solo_prefill_chunk: int = DEFAULT_SOLO_CHUNK
    default_max_tokens: int = 32_768
    max_tokens_limit: int = 384_000
    max_prompt_tokens: int = 1_048_576
    max_context_tokens: int = 1_048_576
    vision_enabled: bool = True
    backend_available: bool = True
    live_prefix_cache: bool = True
    # synthetic clocks (ns); client submitted=0, handler starts at server_start_ns
    server_start_ns: int = 1_000_000
    setup_ns: int = 3_000_000
    prefill_step_ns: int = 50_000_000
    decode_gap_ns: int = 10_000_000
    post_decode_ns: int = 5_000_000
    net_delivery_ns: int = 500_000
    frame_gap_ns: int = 1_000
    stream_keepalive_ns: int = 15_000_000_000
    stream_idle_timeout_ns: int = 120_000_000_000
    token_text: str = "tok:{id}"


def _sse(data: str) -> str:
    return f"data: {data}\n\n"


class B8SoloIssuer:
    def __init__(self, *, keys: dict[str, Auth] | None = None, config: Config | None = None,
                 tokenizer_hash: str = "0" * 64):
        self.cfg = config or Config()
        self.keys = keys or {
            "synthetic-admin": Auth(user_id=1, admin=True),
            "synthetic-user": Auth(user_id=7),
            "synthetic-user8": Auth(user_id=8),
        }
        self.tokenizer_hash = tokenizer_hash
        self.metrics = Metrics()
        self.next_step_id = 1
        self.next_seq_id = 1
        self.checkpoints: dict[tuple[int, str, str], list[list[int]]] = {}
        self.divergence: dict[tuple[int, str, str], list[str]] = {}
        self.created = 1_700_000_000

    # ---------------- HTTP auth/admin ----------------
    def _auth(self, header: str | None) -> tuple[Auth | None, int]:
        if not header or not header.startswith("Bearer "):
            return None, 401
        raw = header[len("Bearer "):]
        if not raw or len(raw) > 256:
            return None, 401
        a = self.keys.get(raw)
        if a is None:
            return None, 401
        return a, 200

    def metrics_response(self, auth_header: str | None) -> tuple[int, str]:
        a, code = self._auth(auth_header)
        if a is None:
            return code, ""
        if not a.admin:
            return 403, ""
        return 200, self.metrics.render()

    # ---------------- prefix cache (runtime find_prefix + divergence) ----------------
    @staticmethod
    def _model_scope(model: str) -> str:
        return hashlib.sha256(model.encode()).hexdigest()[:16]

    def _scope(self, user_id: int, model: str) -> tuple[int, str, str]:
        return (user_id, self._model_scope(model), self.tokenizer_hash)

    def _observe_divergence(self, scope: tuple[int, str, str], tokens: list[int]) -> tuple[int, bool, int]:
        pages = [hashlib.sha256(struct.pack(f"<{PAGE_TOKENS}I", *tokens[i:i + PAGE_TOKENS])).hexdigest()
                 for i in range(0, len(tokens) - len(tokens) % PAGE_TOKENS, PAGE_TOKENS)]
        prev = self.divergence.get(scope)
        self.divergence[scope] = pages
        if prev is None:
            return -1, False, 0
        common = min(len(prev), len(pages))
        first = next((i for i in range(common) if prev[i] != pages[i]), None)
        if first is None and len(prev) != len(pages):
            first = common
        first_diff = -1 if first is None else first
        matched = first if first is not None else len(pages)
        ratio = 1000 if not pages and not prev else (0 if not pages else matched * 1000 // len(pages))
        return first_diff, False, ratio

    def _engine_match(self, scope: tuple[int, str, str], tokens: list[int]) -> int:
        if len(tokens) < LIVE_PREFIX_MIN_TOKENS:
            return 0
        best = 0
        for cp in self.checkpoints.get(scope, []):
            max_n = min(len(cp) // PAGE_TOKENS, (len(tokens) - 1) // PAGE_TOKENS)
            n = 1
            while n <= max_n and tokens[:n * PAGE_TOKENS] == cp[:n * PAGE_TOKENS]:
                best = max(best, n * PAGE_TOKENS)
                n += 1
        return best

    # ---------------- request validation / prompt ----------------
    @staticmethod
    def _err(status: int, kind: str, message: str) -> tuple[int, dict]:
        return status, {"error": {"message": message, "type": kind, "code": status}}

    def _prompt_tokens(self, req: dict) -> list[int]:
        if "prompt_token_ids" in req:
            return list(req["prompt_token_ids"])
        positions = int(req.get("prompt_positions", 131_072))
        seed = int(req.get("prompt_seed", 0))
        return [int(mix64(seed ^ (i * 0x9E3779B97F4A7C15)) % (VOCAB - 1)) for i in range(positions)]

    def _sampled_token(self, seed: int, step_id: int, seq_id: int, emit_index: int,
                       prompt_word: int, eos_avoid: bool) -> int:
        # b8 forward.cpp sample_row / verify: step_id and seq_id enter the RNG state.
        word = mix64((seed ^ ((step_id * 0x9E3779B97F4A7C15) & MASK64)
                      ^ ((seq_id << 32) & MASK64) ^ emit_index) & MASK64)
        counter = word ^ ((emit_index * 0x517CC1B727220A95) & MASK64)
        tok = mix64(counter ^ prompt_word ^ (emit_index * 0x94D049BB133111EB)) % VOCAB
        if eos_avoid and tok == EOS_ID:
            tok = (tok + 1) % VOCAB
        return tok

    @staticmethod
    def _greedy_token(prompt_word: int, emit_index: int) -> int:
        tok = mix64((prompt_word ^ (emit_index * 0xD1B54A32D192ED03)) & MASK64) % VOCAB
        if tok == EOS_ID:
            tok = (tok + 1) % VOCAB
        return tok

    # ---------------- main synthetic HTTP handler ----------------
    def chat(self, req: dict, auth_header: str | None = None) -> dict:
        cfg = self.cfg
        a, code = self._auth(auth_header)
        if a is None:
            status, body = self._err(code, "authentication_error", "invalid or revoked API key")
            return {"status": status, "headers": {"content-type": "application/json"},
                    "body_raw": json.dumps(body, separators=(",", ":")), "frames": [], "eof": True,
                    "timing": None, "truth": None}

        model = req.get("model", "synthetic-model")
        if not isinstance(model, str):
            status, body = self._err(400, "invalid_request_error", "model")
            return {"status": status, "headers": {}, "body_raw": json.dumps(body), "frames": [],
                    "eof": True, "timing": None, "truth": None}
        trimmed = model.strip()
        if not trimmed or len(trimmed) > 128 or not all((32 <= ord(c) <= 126) for c in trimmed):
            status, body = self._err(400, "invalid_request_error", "model name")
            return {"status": 400, "headers": {}, "body_raw": json.dumps(body), "frames": [],
                    "eof": True, "timing": None, "truth": None}

        mt_a, mt_b = req.get("max_tokens"), req.get("max_completion_tokens")
        if mt_a is not None and mt_b is not None and mt_a != mt_b:
            status, body = self._err(400, "invalid_request_error", "max_tokens disagree")
            return {"status": status, "headers": {}, "body_raw": json.dumps(body), "frames": [],
                    "eof": True, "timing": None, "truth": None}
        max_tokens = mt_b if mt_b is not None else (mt_a if mt_a is not None else cfg.default_max_tokens)
        if not isinstance(max_tokens, int) or max_tokens <= 0 or max_tokens > cfg.max_tokens_limit:
            status, body = self._err(400, "invalid_request_error", "max_tokens")
            return {"status": status, "headers": {}, "body_raw": json.dumps(body), "frames": [],
                    "eof": True, "timing": None, "truth": None}

        temperature = float(req.get("temperature", 1.0))
        top_p = float(req.get("top_p", 1.0))
        top_k = int(req.get("top_k", 0))
        seed_raw = req.get("seed")
        if not math.isfinite(temperature) or not (0.0 <= temperature <= 2.0):
            return {"status": 400, "headers": {}, "body_raw": json.dumps({"error": "temperature"}),
                    "frames": [], "eof": True, "timing": None, "truth": None}
        if not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
            return {"status": 400, "headers": {}, "body_raw": json.dumps({"error": "top_p"}),
                    "frames": [], "eof": True, "timing": None, "truth": None}
        if not isinstance(top_k, int) or top_k < 0 or top_k > 129_280:
            return {"status": 400, "headers": {}, "body_raw": json.dumps({"error": "top_k"}),
                    "frames": [], "eof": True, "timing": None, "truth": None}
        seed = int(seed_raw) if seed_raw is not None else 0
        seed &= MASK64

        tokens = self._prompt_tokens(req)
        prompt_len = len(tokens)
        if prompt_len == 0 or prompt_len > cfg.max_prompt_tokens:
            return {"status": 400, "headers": {}, "body_raw": json.dumps({"error": "prompt"}),
                    "frames": [], "eof": True, "timing": None, "truth": None}
        image_count = int(req.get("image_count", 0))
        if image_count > 0 and not cfg.vision_enabled:
            return {"status": 400, "headers": {}, "body_raw": json.dumps({"error": "vision"}),
                    "frames": [], "eof": True, "timing": None, "truth": None}
        image_extra = image_count * 1024
        if prompt_len + image_extra + max_tokens > cfg.max_context_tokens:
            return {"status": 400, "headers": {}, "body_raw": json.dumps({"error": "context"}),
                    "frames": [], "eof": True, "timing": None, "truth": None}

        stream = bool(req.get("stream", False))
        include_usage = bool((req.get("stream_options") or {}).get("include_usage", False))
        opt_out = bool(req.get("armor_opt_out", False))
        requested_user_id = req.get("requested_user_id")
        target_user = int(requested_user_id) if requested_user_id is not None else a.user_id
        if a.user_id != target_user and not a.admin:
            return {"status": 403, "headers": {}, "body_raw": json.dumps({"error": "armor"}),
                    "frames": [], "eof": True, "timing": None, "truth": None}

        prompt_word = int.from_bytes(hashlib.sha256(struct.pack("<I", prompt_len)).digest()[:8], "little")
        for t in tokens[:8]:
            prompt_word = mix64(prompt_word ^ (t + 0x9E3779B9))
        prompt_digest = hashlib.sha256(b"".join(struct.pack("<I", t) for t in tokens)).hexdigest()

        scope = self._scope(a.user_id, model)
        first_diff, diverged, ratio = self._observe_divergence(scope, tokens)
        self.metrics.record_prefix_lookup(first_diff, diverged, ratio)
        if not cfg.backend_available:
            status, body = self._err(503, "service_unavailable", "model backend is not available")
            return {"status": status, "headers": {}, "body_raw": json.dumps(body), "frames": [],
                    "eof": True, "timing": None, "truth": None}

        matched = 0
        if cfg.live_prefix_cache and image_count == 0:
            matched = self._engine_match(scope, tokens)
            if matched >= prompt_len or matched % PAGE_TOKENS:
                matched = 0
        cached_tokens = min(prompt_len, matched)

        # Admission/step coordinates. Fresh engine starts next_step_id=1, next_seq_id=1.
        seq_id = self.next_seq_id
        self.next_seq_id = (self.next_seq_id + 1) & 0xFFFFFFFF or 1
        start_step = self.next_step_id
        effective = prompt_len - matched
        prefill_steps = max(1, (effective + cfg.solo_prefill_chunk - 1) // cfg.solo_prefill_chunk)
        last_prefill_step = start_step + prefill_steps - 1
        self.next_step_id = start_step + prefill_steps

        eos_at = req.get("eos_at")
        force_zero = bool(req.get("force_zero_output", False))
        if force_zero:
            raw_count = 0
            eos_at = None
        elif eos_at is not None:
            eos_at = int(eos_at)
            if not (0 <= eos_at < max_tokens):
                return {"status": 400, "headers": {}, "body_raw": json.dumps({"error": "eos_at"}),
                        "frames": [], "eof": True, "timing": None, "truth": None}
            raw_count = eos_at + 1
        else:
            raw_count = max_tokens

        token_ids: list[int] = []
        token_steps: list[int] = []
        token_texts: list[str] = []
        greedy = temperature <= 0.0
        for i in range(raw_count):
            if i == 0:
                step = last_prefill_step
            else:
                step = last_prefill_step + i
                self.next_step_id = step + 1
            if eos_at is not None and i == eos_at:
                tok = EOS_ID
                text = ""  # forward.cpp skips tokenizer_text for EOS
            else:
                tok = (self._greedy_token(prompt_word, i) if greedy
                       else self._sampled_token(seed, step, seq_id, i, prompt_word, True))
                text = cfg.token_text.format(id=tok)
            token_ids.append(tok)
            token_steps.append(step)
            token_texts.append(text)
        if raw_count == 0:
            self.next_step_id = start_step + prefill_steps

        displayed = max(1, raw_count)
        setup_and_prefill = cfg.setup_ns + prefill_steps * cfg.prefill_step_ns
        first_emit_ns = setup_and_prefill if raw_count > 0 else None
        last_emit_ns = (first_emit_ns + (raw_count - 1) * cfg.decode_gap_ns) if raw_count > 0 else None
        decode_ns = (last_emit_ns - first_emit_ns) if raw_count > 0 else None
        finish_core_ns = (last_emit_ns if last_emit_ns is not None else setup_and_prefill)
        finish_ns = finish_core_ns + cfg.post_decode_ns
        elapsed_ms = max(1, finish_ns // 1_000_000)
        if first_emit_ns is not None:
            ttft_ms = max(1, first_emit_ns // 1_000_000)
        else:
            ttft_ms = elapsed_ms
        tps_x1000 = (displayed * 1_000_000) // elapsed_ms
        decode_x1000 = (compute_decode_tps_x1000(displayed, first_emit_ns, last_emit_ns)
                        if first_emit_ns is not None and last_emit_ns is not None else None)

        if eos_at is not None:
            finish_reason, finish_kind = "stop", "eos"
        elif force_zero:
            finish_reason, finish_kind = "stop", "zero_output"
        else:
            finish_reason, finish_kind = "length", "length"

        # metrics.record happens after finish/usage/DONE are queued and before bytes leave.
        self.metrics.record(
            user_id=a.user_id, model=model, input_tokens=prompt_len, output_tokens=displayed,
            ttft_ms=ttft_ms, tps_x1000=tps_x1000, decode_x1000=decode_x1000,
            cache_hit_tokens=cached_tokens, armor_opt_out=opt_out,
        )
        cps = self.checkpoints.setdefault(scope, [])
        cps.append(tokens)
        del cps[:-4]

        cid = f"chatcmpl-synth-{self.metrics.requests}"
        usage = {
            "prompt_tokens": prompt_len,
            "completion_tokens": displayed,
            "total_tokens": prompt_len + displayed,
            "prompt_tokens_details": {"cached_tokens": min(cached_tokens, prompt_len)},
            "completion_tokens_details": {"reasoning_tokens": 0},
        }
        s0 = cfg.server_start_ns
        timing: dict[str, int] = {"submitted": 0}
        frames: list[dict] = []
        body_raw = ""
        headers: dict[str, str] = {}

        def json_frame(obj: dict) -> str:
            return _sse(json.dumps(obj, separators=(",", ":")))

        if stream:
            meta = {"id": cid, "object": "chat.completion.chunk", "created": self.created,
                    "model": model}
            role = dict(meta)
            role["choices"] = [{"index": 0, "delta": {"role": "assistant", "content": ""},
                                "finish_reason": None}]
            if include_usage:
                role["usage"] = None
            headers_at = s0 + cfg.setup_ns + cfg.net_delivery_ns
            frames.append({"at_ns": headers_at, "raw": json_frame(role)})
            timing["headers"] = headers_at
            first_visible_at = None
            last_visible_at = None
            for i in range(raw_count):
                if not token_texts[i]:
                    continue
                at = s0 + setup_and_prefill + i * cfg.decode_gap_ns + cfg.net_delivery_ns
                assert at > frames[-1]["at_ns"]
                chunk = dict(meta)
                chunk["choices"] = [{"index": 0, "delta": {"content": token_texts[i]},
                                     "finish_reason": None}]
                if include_usage:
                    chunk["usage"] = None
                frames.append({"at_ns": at, "raw": json_frame(chunk)})
                if first_visible_at is None:
                    first_visible_at = at
                last_visible_at = at
            finish_at = s0 + finish_ns + cfg.net_delivery_ns
            fin = dict(meta)
            fin["choices"] = [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
            if include_usage:
                fin["usage"] = None
            frames.append({"at_ns": finish_at, "raw": json_frame(fin)})
            if first_visible_at is None:
                first_visible_at = finish_at
            last_visible_at = finish_at
            prev_at = finish_at
            if include_usage:
                usg = dict(meta)
                usg["choices"] = []
                usg["usage"] = usage
                prev_at += cfg.frame_gap_ns
                frames.append({"at_ns": prev_at, "raw": json_frame(usg)})
            prev_at += cfg.frame_gap_ns
            frames.append({"at_ns": prev_at, "raw": "data: [DONE]\n\n"})
            timing["first_visible"] = first_visible_at
            timing["last_visible"] = last_visible_at
            timing["done"] = prev_at
            headers = {
                "content-type": "text/event-stream; charset=utf-8",
                "cache-control": "no-cache",
                "x-accel-buffering": "no",
                "x-halomesh-cached-tokens": "0" if cfg.live_prefix_cache else str(matched),
                "x-halomesh-prefix-first-diff-page": str(first_diff),
                "x-halomesh-system-tools-page": "0",
            }
        else:
            body = {
                "id": cid,
                "object": "chat.completion",
                "created": self.created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant",
                                "content": "".join(token_texts) if token_texts else None,
                                "tool_calls": None},
                    "finish_reason": finish_reason,
                }],
                "usage": usage,
                "halomesh": {
                    "armor_decision": 1 if opt_out else 2,
                    "armor_opt_out": opt_out,
                    "cache_hit_tokens": cached_tokens,
                },
            }
            body_raw = json.dumps(body, separators=(",", ":"))
            body_at = s0 + finish_ns + cfg.net_delivery_ns
            timing.update(headers=body_at, first_visible=body_at, last_visible=body_at,
                          done=body_at + cfg.frame_gap_ns)
            headers = {
                "content-type": "application/json",
                "x-halomesh-prefix-first-diff-page": str(first_diff),
                "x-halomesh-system-tools-page": "0",
            }

        step_digest = hashlib.sha256(
            b"".join(struct.pack("<Q", s) for s in token_steps)
        ).hexdigest()
        token_digest = hashlib.sha256(
            b"".join(struct.pack("<I", t) for t in token_ids)
        ).hexdigest()
        truth = {
            "status": 200,
            "raw_committed_tokens": raw_count,
            "displayed_completion_tokens": displayed,
            "emitted_token_ids": token_ids,
            "token_digest": token_digest,
            "prompt_positions": prompt_len,
            "prompt_digest": prompt_digest,
            "expanded_positions": prompt_len if image_count == 0 else (prompt_len + 502 * image_count),
            "cached_tokens": cached_tokens,
            "matched_tokens": matched,
            "seq_id": seq_id,
            "prefill_steps": prefill_steps,
            "step_id_first_emit": token_steps[0] if token_steps else None,
            "step_id_last_emit": token_steps[-1] if token_steps else None,
            "step_ids_digest": step_digest,
            "first_emit_ns": first_emit_ns,
            "last_emit_ns": last_emit_ns,
            "decode_ns": decode_ns,
            "finish_ns": finish_ns,
            "handler_elapsed_ms": elapsed_ms,
            "ttft_ms": ttft_ms,
            "tps_x1000": tps_x1000,
            "decode_tps_x1000": decode_x1000,
            "eos_token_id": EOS_ID,
            "eos_emitted_at": eos_at,
            "finish_kind": finish_kind,
            "finish_reason": finish_reason,
            "armor_opt_out": opt_out,
            "server_started_from_submitted_ns": s0,
            "server_finished_from_submitted_ns": s0 + finish_ns,
            "decode_samples_before": 0,
        }
        # Fill sample counters from the metrics ranges (hidden in Prometheus text).
        truth["ttft_samples_after"] = self.metrics.ttft.samples
        truth["tps_samples_after"] = self.metrics.tps.samples
        truth["decode_samples_after"] = self.metrics.decode.samples
        res = {
            "status": 200,
            "headers": headers,
            "frames": frames,
            "body_raw": body_raw,
            "eof": True,
            "timing": timing,
            "truth": truth,
            "request_norm": {
                "stream": stream,
                "include_usage": include_usage,
                "model": model,
                "authenticated_user_id": a.user_id,
                "requested_user_id": requested_user_id,
                "target_user_id": target_user,
                "armor_opt_out": opt_out,
                "image_count": image_count,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed_raw,
                "effective_seed": seed,
                "prompt_positions": prompt_len,
                "prompt_digest": prompt_digest,
            },
        }
        return res

    # ---------------- evidence wrapper ----------------
    def issue_evidence(self, req: dict, *, user_key: str = "synthetic-user",
                       admin_key: str = "synthetic-admin", warmup: dict | None = None) -> dict:
        """Optionally run one warmup request, then snapshot admin_before/after around req."""
        user_header = f"Bearer {user_key}"
        if warmup is not None:
            wr = self.chat(warmup, user_header)
            if wr["status"] != 200:
                raise ValueError(f"warmup failed: {wr['status']} {wr['body_raw']}")
        before_code, before = self.metrics_response(f"Bearer {admin_key}")
        if before_code != 200:
            raise ValueError("admin metrics denied")
        before_samples = {
            "ttft_samples_before": self.metrics.ttft.samples,
            "tps_samples_before": self.metrics.tps.samples,
            "decode_samples_before": self.metrics.decode.samples,
        }
        res = self.chat(req, user_header)
        after_code, after = self.metrics_response(f"Bearer {admin_key}")
        if after_code != 200:
            raise ValueError("admin metrics denied")
        if res["truth"] is None:
            tnorm = self._fallback_norm(req, user_key)
            truth = {"status": res["status"], "error": res["body_raw"]}
        else:
            tnorm = res["request_norm"]
            truth = res["truth"]
            truth.update(before_samples)
        return {
            "schema": SCHEMA,
            "request": tnorm,
            "admin_before": before,
            "admin_after": after,
            "client": {
                "http_status": res["status"],
                "headers": res["headers"],
                "frames": res["frames"],
                "body_raw": res["body_raw"],
                "eof": res["eof"],
            },
            "client_timing_ns": res["timing"],
            "issuer_truth": truth,
        }

    def _fallback_norm(self, req: dict, user_key: str = "synthetic-user") -> dict:
        auth = self.keys.get(user_key) or Auth(user_id=-1)
        try:
            tokens = self._prompt_tokens(req)
        except Exception:
            tokens = []
        prompt_digest = hashlib.sha256(b"".join(struct.pack("<I", t) for t in tokens)).hexdigest()
        seed_raw = req.get("seed")
        return {
            "stream": bool(req.get("stream", False)),
            "include_usage": bool((req.get("stream_options") or {}).get("include_usage", False)),
            "model": req.get("model", "synthetic-model"),
            "authenticated_user_id": auth.user_id,
            "requested_user_id": req.get("requested_user_id"),
            "image_count": int(req.get("image_count", 0)),
            "armor_opt_out": bool(req.get("armor_opt_out", False)),
            "max_tokens": int(req.get("max_tokens", self.cfg.default_max_tokens)),
            "temperature": float(req.get("temperature", 1.0)),
            "top_p": float(req.get("top_p", 1.0)),
            "top_k": int(req.get("top_k", 0)),
            "seed": seed_raw,
            "effective_seed": (int(seed_raw) if seed_raw is not None else 0) & MASK64,
            "prompt_positions": len(tokens),
            "prompt_digest": prompt_digest,
        }

    def first_solo(self, measured_req: dict, warmup_req: dict | None = None, **kw) -> dict:
        warmup_req = kw.pop("warmup", warmup_req)
        return self.issue_evidence(measured_req, warmup=warmup_req, **kw)
