#!/usr/bin/env python3
"""C04 core: constants, synthetic tokenizer, wire.rs framing replica, DSML parser replica.

Every constant and every framing rule below was read out of the read-only v3d
snapshot (../reference-wave8/control-plane/src). File:line citations are given so a
reviewer can check them without trusting this file.

This is an L2 simulation. It decides *how many* tokens a path must prefill and
*whether* a cached state is admissible. It never predicts model output quality and
its timings are never converted into hardware speed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 1. Constants read from source
# ---------------------------------------------------------------------------

# control-plane/src/prefix.rs:32-51
PAGE_TOKENS = 128
PAGE_PAYLOAD_BYTES = 113_920
RING_STATE_BYTES = 528 * 40 * 128          # prefix.rs:35
RING_ALIGNMENT_BYTES = 1_966               # prefix.rs:37
COMPRESSOR_STATE_BYTES = 24_576            # prefix.rs:41
CHECKPOINT_BYTES = RING_STATE_BYTES + RING_ALIGNMENT_BYTES + COMPRESSOR_STATE_BYTES
WARM_TOOL_PIN_LIMIT = 32                   # prefix.rs:44
IMAGE_TOKEN_ID = 129_264                   # prefix.rs:47
DIVERGENCE_SCOPE_CAP = 64                  # prefix.rs:50
DIVERGENCE_PAGE_CAP = 256                 # prefix.rs:51

# kernels/runtime/src/runtime_internal.hpp:56,483-484
K_WINDOW = 128
K_PREFIX_SLOTS = 128
K_PREFIX_TARGETS = 8

# control-plane/src/ffi.rs:98-99
HM_LIVE_PREFIX_GRANULARITY = 128
HM_LIVE_PREFIX_MIN_TOKENS = 129

# control-plane/src/session.rs:118-121
DEFAULT_SESSION_TTL_SECS = 300
DEFAULT_MAX_PARKED_SESSIONS = 128


def prefix_target(count: int) -> int:
    """Backend capture target (runtime_internal.hpp:575-577): largest page
    boundary strictly inside the prompt."""
    return ((count - 1) // K_WINDOW) * K_WINDOW if count > 1 else 0


# control-plane/src/wire.rs:18-27
IMG = "<\uff5cdeepseek_image\uff5c>"
DSML = "\uff5cDSML\uff5c"
BOS = "<\uff5cbegin\u2581of\u2581sentence\uff5c>"
EOS = "<\uff5cend\u2581of\u2581sentence\uff5c>"
SYSTEM_TOKEN = "<\uff5cSystem\uff5c>"
USER_TOKEN = "<\uff5cUser\uff5c>"
ASSISTANT_TOKEN = "<\uff5cAssistant\uff5c>"
LATEST_REMINDER_TOKEN = "<\uff5clatest_reminder\uff5c>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

# Special tokens are always split out by the tokenizer; they are the only
# boundaries treated as merge-proof here.
#
# Correction made from real evidence, not assumption: the read-only parity
# fixture (control-plane/tests/fixtures/tokenizer_parity.json) encodes
#   "<think>reason</think><|DSML| calls>"  ->  [128821, 86512, 128822, 30, 128825, 10699, 32]
# i.e. <think>, </think> and |DSML| are each a single added-token id, so the
# thinking-open boundary and the DSML markers are merge-proof in the real
# tokenizer.  The first draft of this model treated them as ordinary text and
# would have reported a boundary break that does not exist.
SPECIAL_TOKENS = [BOS, EOS, SYSTEM_TOKEN, USER_TOKEN, ASSISTANT_TOKEN,
                  LATEST_REMINDER_TOKEN, IMG, THINK_OPEN, THINK_CLOSE, DSML]
SPECIAL_IDS = {tok: 1000 + i for i, tok in enumerate(SPECIAL_TOKENS)}


# ---------------------------------------------------------------------------
# 2. Synthetic tokenizer
# ---------------------------------------------------------------------------

class SyntheticTokenizer:
    """Byte-level longest-match tokenizer with hard special-token splits.

    Why longest-match and not trained BPE: real BPE applies merges in learned
    order, longest-match applies them greedily.  Longest-match merges MORE
    aggressively across a segment boundary, so any boundary-stability result
    here is conservative: it can over-report breakage, never hide it.
    The vocabulary is grown from a real corpus (the 500-string DeepSeek-V4.1
    parity fixture plus DSML framing strings) so token density is in range.
    """

    def __init__(self, max_piece: int = 16):
        self.max_piece = max_piece
        self.vocab: Dict[bytes, int] = {}
        self.inv: Dict[int, bytes] = {}
        self._next = 0
        for b in range(256):
            self._add(bytes([b]))

    def _add(self, piece: bytes) -> int:
        if piece not in self.vocab:
            self.vocab[piece] = self._next
            self.inv[self._next] = piece
            self._next += 1
        return self.vocab[piece]

    def train(self, texts: Sequence[str]) -> None:
        counts: Dict[bytes, int] = {}
        for text in texts:
            for piece in self._split_special(text):
                raw = piece.encode("utf-8")
                for n in range(2, min(self.max_piece, len(raw)) + 1):
                    for i in range(0, len(raw) - n + 1):
                        sub = raw[i:i + n]
                        counts[sub] = counts.get(sub, 0) + 1
        for sub, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if len(sub) >= 2:
                self._add(sub)

    @staticmethod
    def _split_special(text: str) -> List[str]:
        out: List[str] = []
        i = 0
        while i < len(text):
            hit = None
            for tok in SPECIAL_TOKENS:
                if text.startswith(tok, i):
                    hit = tok
                    break
            if hit is not None:
                out.append(hit)
                i += len(hit)
            else:
                j = i + 1
                while j < len(text) and not any(text.startswith(t, j) for t in SPECIAL_TOKENS):
                    j += 1
                out.append(text[i:j])
                i = j
        return out

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        for piece in self._split_special(text):
            if piece in SPECIAL_IDS:
                ids.append(SPECIAL_IDS[piece])
                continue
            raw = piece.encode("utf-8")
            i = 0
            n = len(raw)
            while i < n:
                take = min(self.max_piece, n - i)
                while take > 1 and raw[i:i + take] not in self.vocab:
                    take -= 1
                ids.append(self.vocab[raw[i:i + take]])
                i += take
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        out = []
        for i in ids:
            for tok, tid in SPECIAL_IDS.items():
                if tid == i:
                    out.append(tok)
                    break
            else:
                out.append(self.inv[i].decode("utf-8", errors="replace"))
        return "".join(out)

    def encode_verified_boundaries(self, text: str, byte_ends: Sequence[int]) -> Tuple[List[int], List[int]]:
        """Mirror tokenizer.rs:81.  The real implementation guarantees a byte
        offset maps to an exact token index; here the property is checked and
        -1 is reported when it does not hold."""
        ids = self.encode(text)
        idx: List[int] = []
        for byte_end in byte_ends:
            found = -1
            acc = 0
            for k, tok_id in enumerate(ids):
                if acc == byte_end:
                    found = k
                    break
                acc += self._piece_len(tok_id)
            idx.append(found)
        return ids, idx

    def _piece_len(self, tok_id: int) -> int:
        for tok, tid in SPECIAL_IDS.items():
            if tid == tok_id:
                return len(tok.encode("utf-8"))
        return len(self.inv[tok_id])


# ---------------------------------------------------------------------------
# 3. wire.rs to_json replica (wire.rs:443-468)
# ---------------------------------------------------------------------------

def to_json(value) -> str:
    """Python json.dumps(value, ensure_ascii=False) compatible formatting.
    The ", " and ": " separators are what make non-string tool parameters
    round-trip lossy."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _number_to_string(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(to_json(v) for v in value) + "]"
    if isinstance(value, dict):
        parts = [json.dumps(k, ensure_ascii=False) + ": " + to_json(v)
                 for k, v in value.items()]
        return "{" + ", ".join(parts) + "}"
    raise TypeError(type(value))


def _number_to_string(value) -> str:
    if isinstance(value, int):
        return str(value)
    if value == int(value) and abs(value) < 1e16:
        return str(int(value))
    return repr(value)


# ---------------------------------------------------------------------------
# 4. Message model + build_prompt replica (wire.rs:1076-1614)
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str          # raw JSON string exactly as the parser produced it


@dataclass
class Msg:
    role: str
    content: str = ""
    reasoning: Optional[str] = None
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    content_blocks: Optional[List[dict]] = None
    task: Optional[str] = None
    wo_eos: bool = False
    tools: Optional[List[dict]] = None


@dataclass
class PromptPlan:
    tokens: List[int]
    canonical: str
    system_tools_page: Optional[int]
    prefix_boundaries: List[int]


def normalize_arguments(raw: str) -> dict:
    """wire.rs:647-665 with serde_json preserve_order (Cargo.toml:24), so the
    insertion order of the client's JSON string is what comes back out."""
    trimmed = raw.strip()
    if not trimmed:
        return {}
    parsed = json.loads(trimmed)
    if not isinstance(parsed, dict):
        raise ValueError("tool call arguments must be a JSON object")
    return parsed


def render_tools(tools: List[dict]) -> str:
    """wire.rs:587-639, header text plus opaque schema bodies."""
    head = (
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. "
        "You can invoke tools by writing a \"<" + DSML + " calls>\" block like the following:\n\n"
        "<" + DSML + " calls>\n<" + DSML + " invoke name=\"$TOOL_NAME\">\n"
        "<" + DSML + " parameter name=\"$PARAMETER_NAME\" string=\"true|false\">"
        "$PARAMETER_VALUE</" + DSML + " parameter>\n...\n</" + DSML + " invoke>\n"
        "</" + DSML + " calls>\n\n"
        "String parameters should be specified as is and set string=\"true\". "
        "For all other types (numbers, booleans, arrays, objects), pass the value in JSON "
        "format and set string=\"false\".\n\n"
        "### Available Tool Schemas\n\n"
    )
    body = "".join(json.dumps(t, ensure_ascii=False, sort_keys=True) + "\n" for t in tools)
    return head + body


def build_prompt(tokenizer: SyntheticTokenizer, messages: List[Msg],
                 thinking: bool, tools: Optional[List[dict]] = None,
                 budget: int = 50) -> PromptPlan:
    # 1. merge (wire.rs:1131-1240)
    merged: List[Msg] = []
    for m in messages:
        if m.role == "tool":
            block = {"type": "tool_result",
                     "tool_use_id": m.tool_call_id or "",
                     "content": m.content}
            if merged and merged[-1].role == "user":
                merged[-1].content_blocks = (merged[-1].content_blocks or []) + [block]
            else:
                merged.append(Msg(role="user", content="", content_blocks=[block]))
        elif m.role == "user":
            blocks = m.content_blocks or [{"type": "text", "text": m.content}]
            if merged and merged[-1].role == "user" and merged[-1].task is None:
                merged[-1].content_blocks = (merged[-1].content_blocks or []) + blocks
            else:
                merged.append(Msg(role="user", content=m.content,
                                  content_blocks=blocks, reasoning=m.reasoning,
                                  tool_calls=list(m.tool_calls), task=m.task,
                                  wo_eos=m.wo_eos, tools=m.tools))
        else:
            merged.append(Msg(role=m.role, content=m.content,
                              content_blocks=m.content_blocks,
                              reasoning=m.reasoning, tool_calls=list(m.tool_calls),
                              task=m.task, wo_eos=m.wo_eos, tools=m.tools))

    if tools:
        if merged and merged[0].role == "system":
            merged[0].tools = tools
        else:
            merged.insert(0, Msg(role="system", content="", tools=tools))

    # 3. last_user / has_tools (wire.rs:1339-1372)
    last_user = -1
    has_tools = False
    for index, m in enumerate(merged):
        starts_turn = m.role == "system" and index > 0
        if m.role == "user":
            blocks = m.content_blocks or []
            found = (not blocks) or any(
                b.get("type") in ("text", "image", "image_url") for b in blocks)
            starts_turn = found
        if starts_turn:
            last_user = index
        if m.tools:
            has_tools = True
    effective_drop = (not has_tools)

    # 4. render (wire.rs:1374-1557)
    prompt = BOS
    system_tools_byte_end: Optional[int] = None
    for index, m in enumerate(merged):
        if index == 0:
            if thinking or m.role == "system":
                prompt += SYSTEM_TOKEN
            if thinking:
                prompt += (f"Reasoning Effort: {budget} (range 1-100, the higher the value, "
                           "the more thorough the reasoning)\n\n")
        if m.role == "system":
            if index > 0:
                prompt += SYSTEM_TOKEN
            prompt += m.content
            if m.tools:
                prompt += "\n\n" + render_tools(m.tools)
        elif m.role == "user":
            prompt += USER_TOKEN
            parts: List[str] = []
            for block in (m.content_blocks or []):
                btype = block.get("type")
                if btype == "text":
                    parts.append(block.get("text", ""))
                elif btype == "tool_result":
                    content = block.get("content", "")
                    if isinstance(content, list):
                        sub = []
                        for s in content:
                            if s.get("type") == "text":
                                sub.append(s.get("text", ""))
                            else:
                                sub.append("[Unsupported %s]" % s.get("type"))
                        rendered = "\n\n".join(sub)
                    elif content is None:
                        rendered = ""
                    elif isinstance(content, str):
                        rendered = content
                    else:
                        rendered = json.dumps(content, ensure_ascii=False)
                    parts.append("<tool_result>%s</tool_result>" % rendered)
                else:
                    parts.append("[Unsupported %s]" % btype)
            prompt += "\n\n".join(parts)
        elif m.role == "latest_reminder":
            prompt += LATEST_REMINDER_TOKEN + m.content
        elif m.role == "assistant":
            prev_has_task = index > 0 and merged[index - 1].task is not None
            if thinking and not prev_has_task and (not effective_drop or index > last_user):
                if m.reasoning:
                    prompt += m.reasoning
                prompt += THINK_CLOSE
            prompt += m.content
            if m.tool_calls:
                calls = []
                for call in m.tool_calls:
                    args = normalize_arguments(call.arguments)
                    params = []
                    for key, value in args.items():
                        is_string = isinstance(value, str)
                        rendered = value if is_string else to_json(value)
                        params.append(
                            "<%s parameter name=\"%s\" string=\"%s\">%s</%s parameter>"
                            % (DSML, key, "true" if is_string else "false",
                               rendered, DSML))
                    calls.append("<%s invoke name=\"%s\">\n%s\n</%s invoke>"
                                 % (DSML, call.name, "\n".join(params), DSML))
                prompt += ("\n\n<%s calls>\n%s\n</%s calls>"
                           % (DSML, "\n".join(calls), DSML))
            if not m.wo_eos:
                prompt += EOS
        else:
            raise ValueError("Unknown role: %s" % m.role)

        if m.role == "system" and all(p.role == "system" for p in merged[:index + 1]):
            system_tools_byte_end = len(prompt.encode("utf-8"))

        transition = (index + 1 == len(merged)
                      or merged[index + 1].role in ("assistant", "latest_reminder"))
        if transition and m.task is None:
            if m.role == "user" or (m.role == "system" and index > 0):
                prompt += ASSISTANT_TOKEN
                if thinking and (not effective_drop or index >= last_user):
                    prompt += THINK_OPEN
                else:
                    prompt += THINK_CLOSE

    tokens: List[int] = []
    indices: List[int] = []
    if system_tools_byte_end and 0 < system_tools_byte_end < len(prompt.encode("utf-8")):
        tokens, indices = tokenizer.encode_verified_boundaries(prompt, [system_tools_byte_end])
    else:
        tokens = tokenizer.encode(prompt)
    if not tokens:
        raise ValueError("prompt produced zero tokens")

    # wire.rs:1593-1597
    system_tools_page = None
    if indices and indices[0] >= 0:
        system_tools_page = (indices[0] // PAGE_TOKENS) * PAGE_TOKENS
    prefix_boundaries = ([system_tools_page]
                         if system_tools_page and 0 < system_tools_page < len(tokens)
                         else [])
    return PromptPlan(tokens=tokens, canonical=prompt,
                      system_tools_page=system_tools_page,
                      prefix_boundaries=prefix_boundaries)


# ---------------------------------------------------------------------------
# 5. OutputParser replica (wire.rs:1694-2085)
# ---------------------------------------------------------------------------

@dataclass
class ParsedToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class ParsedOutput:
    reasoning: str = ""
    content: str = ""
    tool_calls: List[ParsedToolCall] = field(default_factory=list)


_CALLS_OPEN = "<%s calls>" % DSML
_CALLS_CLOSE = "</%s calls>" % DSML
_INVOKE_OPEN = "<%s invoke name=\"" % DSML
_PARAM_OPEN = "<%s parameter name=\"" % DSML
_PARAM_CLOSE = "</%s parameter>" % DSML
_INVOKE_CLOSE = "</%s invoke>" % DSML


def parse_output(text: str) -> ParsedOutput:
    """Streaming parser reduced to its committed end state.

    Faithful to the parts that matter for exact reuse:
      * a string parameter value is JSON-escaped into the arguments string
        (wire.rs:2003-2006);
      * a non-string parameter value is kept as the model's RAW TRIMMED TEXT
        (wire.rs:2007-2012);
      * fragments are joined with no space after ':' or ',' (wire.rs:2013-2020);
      * duplicate parameter names are rejected (wire.rs:2062-2064).
    """
    out = ParsedOutput()
    calls_at = text.find(_CALLS_OPEN)
    if calls_at < 0:
        out.content = text
        return out
    head = text[:calls_at]
    # wire.rs:1852-1856: the parser strips exactly ONE trailing "\n\n" before
    # the calls marker, because build_prompt re-adds it.  That single trim is
    # what makes the canonical round trip byte-exact, and it is also why a
    # single trailing newline is NOT repaired.
    if head.endswith("\n\n"):
        head = head[:-2]
    close = text.find(_CALLS_CLOSE, calls_at)
    body = text[calls_at + len(_CALLS_OPEN): close if close >= 0 else len(text)]
    out.content = head

    pos = 0
    while True:
        i = body.find(_INVOKE_OPEN, pos)
        if i < 0:
            break
        j = body.find('"', i + len(_INVOKE_OPEN))
        if j < 0:
            break
        name = body[i + len(_INVOKE_OPEN):j]
        end = body.find(_INVOKE_CLOSE, j)
        seg = body[j:end if end >= 0 else len(body)]
        args_buf = ""
        first = True
        seen = set()
        p = 0
        while True:
            a = seg.find(_PARAM_OPEN, p)
            if a < 0:
                break
            b = seg.find('"', a + len(_PARAM_OPEN))
            pname = seg[a + len(_PARAM_OPEN):b]
            if pname in seen:
                raise ValueError("duplicate DSML parameter name: %s" % pname)
            seen.add(pname)
            rest = seg[b + 1:].lstrip()
            if not rest.startswith('string="'):
                raise ValueError('DSML parameter requires an explicit string="true|false"')
            raw_attr = rest[len('string="'):]
            q = raw_attr.find('"')
            attr = raw_attr[:q]
            if attr not in ("true", "false"):
                raise ValueError("invalid DSML string attribute: %s" % attr)
            gt = seg.find(">", b)
            c = seg.find(_PARAM_CLOSE, gt)
            if c < 0:
                raise ValueError("unterminated DSML parameter")
            raw_value = seg[gt + 1:c]
            if attr == "true":
                value = json.dumps(raw_value, ensure_ascii=False)
            else:
                trimmed = raw_value.strip()
                json.loads(trimmed)          # validated, NOT re-serialised
                value = trimmed
            name_json = json.dumps(pname, ensure_ascii=False)
            args_buf += ("{%s:%s" if first else ",%s:%s") % (name_json, value)
            first = False
            p = c + len(_PARAM_CLOSE)
        args_buf += "}" if not first else "{}"
        out.tool_calls.append(ParsedToolCall(id="call_%d" % len(out.tool_calls),
                                             name=name, arguments=args_buf))
        pos = end + len(_INVOKE_CLOSE) if end >= 0 else len(body)
    return out
