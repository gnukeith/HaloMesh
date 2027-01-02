#!/usr/bin/env python3
"""Fixed source-bound grouped_tile work counter and LDS hazard library.

Lifted from the interrupted q06_counter.py and corrected: else-if and nested
unbraced control parsing, standalone blocks, return/ternary reachability,
peaks declaration/write regexes, false WAW hazards, and scoped checks.  The
CLI validation is tests/validate_q06.py; CONFIGS/main from the prior partial
counter were replaced by ragged metadata-driven coverage there.
"""
import os
import re

class Unknown(Exception):
    pass


# --------------------------------------------------------------------------
# expression evaluator (C++ subset: ints, bools, comparisons, &&, ||, !, ?:)
# --------------------------------------------------------------------------
TOK = re.compile(r"""\s*(?:
    (?P<num>0[xX][0-9a-fA-F]+|\d+)[uUlLfF]*
  | (?P<id>[A-Za-z_]\w*(?:::\w+)*)
  | (?P<op><=|>=|==|!=|&&|\|\||<<|>>|[+\-*/%<>!?:(),])
)""", re.X)


def tokenize(text):
    toks, i = [], 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        m = TOK.match(text, i)
        if not m:
            raise Unknown("tokenize %r" % text[i:i + 24])
        if m.group("num"):
            toks.append(("num", int(m.group("num"), 0)))
        elif m.group("id"):
            toks.append(("id", m.group("id")))
        else:
            toks.append(("op", m.group("op")))
        i = m.end()
    return toks


class Parser:
    def __init__(self, toks):
        self.toks, self.i = toks, 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else ("op", "")

    def take(self):
        t = self.peek()
        self.i += 1
        return t

    def expect(self, op):
        t = self.take()
        if t != ("op", op):
            raise Unknown("expected %s got %r" % (op, t))

    def parse(self):
        v = self.ternary()
        if self.i != len(self.toks):
            raise Unknown("trailing tokens")
        return v

    def ternary(self):
        c = self.binary(0)
        if self.peek() == ("op", "?"):
            self.take()
            a = self.ternary()
            self.expect(":")
            b = self.ternary()
            return a if c else b
        return c

    LEVELS = [["||"], ["&&"], ["==", "!="], ["<", ">", "<=", ">="],
              ["+", "-"], ["*", "/", "%"]]

    def binary(self, level):
        if level == len(self.LEVELS):
            return self.unary()
        v = self.binary(level + 1)
        while self.peek()[0] == "op" and self.peek()[1] in self.LEVELS[level]:
            op = self.take()[1]
            r = self.binary(level + 1)
            if op == "&&":
                v = bool(v) and bool(r)
            elif op == "||":
                v = bool(v) or bool(r)
            elif op == "==":
                v = v == r
            elif op == "!=":
                v = v != r
            elif op == "<":
                v = v < r
            elif op == ">":
                v = v > r
            elif op == "<=":
                v = v <= r
            elif op == ">=":
                v = v >= r
            elif op == "+":
                v = v + r
            elif op == "-":
                v = v - r
            elif op == "*":
                v = v * r
            elif op == "/":
                v = v // r
            else:
                v = v % r
        return v

    def unary(self):
        t = self.peek()
        if t == ("op", "!"):
            self.take()
            return not bool(self.unary())
        if t == ("op", "-"):
            self.take()
            return -self.unary()
        return self.primary()

    def primary(self):
        t = self.take()
        if t[0] == "num":
            return t[1]
        if t[0] == "id":
            name = t[1]
            if self.peek() == ("op", "("):
                self.take()
                args = []
                if self.peek() != ("op", ")"):
                    args.append(self.ternary())
                    while self.peek() == ("op", ","):
                        self.take()
                        args.append(self.ternary())
                self.expect(")")
                if name == "min":
                    return min(args)
                if name == "max":
                    return max(args)
                raise Unknown("call %s" % name)
            if name == "true":
                return True
            if name == "false":
                return False
            raise Unknown("identifier %s" % name)
        if t == ("op", "("):
            v = self.ternary()
            self.expect(")")
            return v
        raise Unknown("primary %r" % (t,))


def evaluate(expr, env):
    """Evaluate a C++ expression subset. Raises Unknown when it cannot."""
    for name, value in env.items():
        if re.search(r"\b%s\b" % re.escape(name), expr):
            expr = re.sub(r"\b%s\b" % re.escape(name), str(int(value)) if isinstance(value, bool) else str(value), expr)
    return Parser(tokenize(expr)).parse()


def guard(expr, env):
    """True/False, or None when the condition cannot be decided."""
    try:
        return bool(evaluate(expr, env))
    except Exception:
        return None


# --------------------------------------------------------------------------
# source utilities
# --------------------------------------------------------------------------
def strip_comments(src):
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i = src.find("*/", i + 2)
            i = n if i < 0 else i + 2
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1])
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def match_pair(text, i, opener, closer):
    depth, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if c == opener:
            depth += 1
        elif c == closer:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise Unknown("unbalanced %s%s" % (opener, closer))


def function_body(src, signature):
    at = src.find(signature)
    if at < 0:
        raise Unknown("missing %s" % signature)
    brace = src.find("{", at)
    end = match_pair(src, brace, "{", "}")
    return src[brace + 1:end]


CONST_RE = re.compile(r"constexpr\s+(?:unsigned|bool|int)\s+(\w+)\s*=\s*([^;]+);")
TEMPLATE_CONST_RE = re.compile(
    r"template\s*<([^>]*)>\s*constexpr\s+(?:unsigned|bool|int)\s+(\w+)\s*=\s*([^;]+);")
PANEL_ENUM_RE = re.compile(r"enum\s+class\s+Panel\s*\{([^}]*)\}")


class Variant:
    """One source revision: constexpr table, lambdas, grouped_tile body."""

    def __init__(self, name, path):
        self.name = name
        self.path = path
        self.raw = open(path, encoding="utf-8").read()
        self.text = strip_comments(self.raw)
        self.consts = {}
        self.template_consts = {}
        for params, cname, expr in TEMPLATE_CONST_RE.findall(self.text):
            names = [p.strip().split()[-1] for p in params.split(",")]
            self.template_consts[cname] = (names, " ".join(expr.split()))
        for cname, expr in CONST_RE.findall(self.text):
            self.consts[cname] = " ".join(expr.split())
        self.body = function_body(self.text, "__device__ __forceinline__ void grouped_tile(")
        self.local_consts = dict(self.consts)
        for cname, expr in CONST_RE.findall(self.body):
            self.local_consts[cname] = " ".join(expr.split())
        self.lambdas = {}
        self.collect_lambdas(self.body)
        self.schedule = function_body(self.text, "__global__ void grouped_schedule(")

    def collect_lambdas(self, text):
        for m in re.finditer(r"auto\s+(\w+)\s*=\s*\[[^\]]*\]\s*(?:<([^>]*)>)?\s*\(", text):
            name, tparams = m.group(1), m.group(2)
            paren = text.index("(", m.end() - 1)
            close = match_pair(text, paren, "(", ")")
            brace = text.index("{", close)
            end = match_pair(text, brace, "{", "}")
            self.lambdas[name] = (text[brace + 1:end], tparams.strip().split()[-1] if tparams else None)


# --------------------------------------------------------------------------
# simulator
# --------------------------------------------------------------------------
EVENTS = [
    ("fetch", r"\bfetch_weight\s*<", (), ()),
    ("stage", r"\bstage_weight\s*<", (), ("weights",)),
    ("act", r"\bload<Eight>\s*\(", (), ()),
    ("ascale", r"\bscales\[i\]", (), ()),
    ("stage_a", r"\ba\[b\]\.data\.put_strip", (), ("a",)),
    ("stage_a", r"\ba\[b\]\.scale\[[^\]]*\]\[[^\]]*\]\s*=", (), ("a",)),
    ("read_a", r"a\[b\]\.data\.get\(", ("a",), ()),
    ("read_a", r"&a\[b\]\.scale\[", ("a",), ()),
    ("wmma", r"\bgrouped_(?:columns2|dot)\s*<", ("a", "weights"), ()),
    ("barrier", r"\bsync_lds\s*\(", (), ()),
    ("jobs", r"\bp\.jobs\[", (), ()),
    ("tile", r"\bs\.tiles\[", (), ()),
    ("chain_len", r"\bchain_length\s*\(", (), ()),
    ("peaks_w", r"\bpeaks\[[^\]]*\]\[[^\]]*\]\s*=", (), ("peaks",)),
    ("peaks_r", r"(?<!float )\bpeaks\[[^\]]*\]\[[^\]]*\](?!\s*[;=])", ("peaks",), ()),
]
EVENT_RE = [(k, re.compile(p), r, w) for k, p, r, w in EVENTS]

LAMBDA_CALL_RE = re.compile(r"\b(\w+)\s*(?:\.template\s+operator\(\)\s*<([^>]*)>)?\s*\(")
CHAIN_VISIT_RE = re.compile(r"chain_visit\s*<\s*0\s*,\s*Chain\s*>\s*\(\s*length\s*,\s*(\w+)")
FOR_INIT_RE = re.compile(r"^(?:(?:unsigned|int|size_t|auto|const)\s+)*(\w+)\s*=\s*(.+)$", re.S)
MAX_ITER = 100000


class Sim:
    def __init__(self, variant, cfg, chain, length, panel_values):
        self.v = variant
        self.cfg = cfg
        self.env = self.resolve_env(panel_values)
        self.env["Chain"] = chain
        self.env["length"] = length
        self.env["blocks"] = (cfg["k"] if cfg["First"] else cfg["hidden"]) // 32
        self.events = []
        self.region = "pre"

    # -- constexpr resolution -------------------------------------------------
    def resolve_env(self, panel_values):
        env = {"First": bool(self.cfg["First"]), "Shared": bool(self.cfg["Shared"]),
               "Rows": int(self.cfg["Rows"]), "UINT32_MAX": 4294967295}
        for name, value in panel_values.items():
            env["Panel::" + name] = value
        env["Layout"] = panel_values[self.cfg["Layout"]]
        # Runtime lane state: one representative lane that takes every guarded
        # path, so the model over-approximates rather than under-approximates.
        env.update({"t": 0, "row": 0, "strip": 0, "lane": 0, "half": 0, "wave": 0,
                    "base": 0, "bc": 0, "col": 0, "n": 1 << 30, "start": 0, "index": 0,
                    "weight_row": 0, "c": 0, "i": 0, "b": 0, "active_wave": 1})
        for name in sorted(self.v.local_consts):
            try:
                self.const(name, env)
            except Unknown:
                pass
        return env

    def const(self, name, env, depth=0):
        if name in env:
            return env[name]
        if depth > 24:
            raise Unknown("constexpr cycle at %s" % name)
        expr = self.v.local_consts.get(name) or self.v.consts.get(name)
        if expr is None:
            raise Unknown("no constexpr %s" % name)
        value = self.eval_const(expr, env, depth)
        env[name] = value
        return value

    def eval_const(self, expr, env, depth):
        m = re.match(r"^WeightPanel<([^,]+),\s*([^>]+)>::depth$", expr)
        if m:
            eight = self.eval_const(m.group(1), env, depth + 1)
            lanes = self.eval_const(m.group(2), env, depth + 1)
            rule = self.v.panel_depth_rule
            return evaluate(rule, {"EightBit": eight, "Lanes": lanes})
        m = re.match(r"^(\w+)<([^>]*)>$", expr)
        if m and m.group(1) in self.v.template_consts:
            names, body = self.v.template_consts[m.group(1)]
            args = [self.eval_const(a, env, depth + 1) for a in m.group(2).split(",")]
            sub = dict(zip(names, args))
            for key, value in sub.items():
                body = re.sub(r"\b%s\b" % key, str(int(value)) if isinstance(value, bool) else str(value), body)
            return self.eval_const(body, env, depth + 1)
        local = dict(env)
        for ident in re.findall(r"\b[A-Za-z_]\w*\b", expr):
            if ident in local or ident in ("min", "max", "true", "false"):
                continue
            if ident in self.v.local_consts or ident in self.v.consts:
                local[ident] = self.const(ident, local, depth + 1)
        return evaluate(expr, local)

    # -- walking --------------------------------------------------------------
    def emit(self, kind, reads, writes):
        self.events.append({"kind": kind, "region": self.region, "reads": reads, "writes": writes})

    def mask_ternaries(self, text):
        while True:
            depth, qpos = 0, None
            i = 0
            while i < len(text):
                ch = text[i]
                if ch in "\"'":
                    j = i + 1
                    while j < len(text) and text[j] != ch:
                        j += 2 if text[j] == "\\" else 1
                    i = j + 1
                    continue
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth -= 1
                elif ch == "?" and depth == 0:
                    qpos = i
                    break
                i += 1
            if qpos is None:
                return text
            depth, k = 0, qpos - 1
            while k >= 0:
                ch = text[k]
                if ch in ")]}":
                    depth += 1
                elif ch in "([{":
                    if depth == 0:
                        break
                    depth -= 1
                elif depth == 0 and ch == "=":
                    if k > 0 and text[k - 1] in "=!<>":
                        k -= 1
                        continue
                    break
                elif depth == 0 and ch == ";":
                    break
                k -= 1
            cond_start = k + 1
            cond = text[cond_start:qpos].strip()
            if cond.startswith("return "):
                offset = text[cond_start:qpos].find("return")
                cond_start += offset + len("return")
                cond = cond[7:].strip()
            taken = guard(cond, self.env)
            depth, tern, colon, j = 0, 1, None, qpos + 1
            while j < len(text):
                ch = text[j]
                if ch in "\"'":
                    t = j + 1
                    while t < len(text) and text[t] != ch:
                        t += 2 if text[t] == "\\" else 1
                    j = t + 1
                    continue
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth -= 1
                elif ch == "?" and depth == 0:
                    tern += 1
                elif ch == ":" and depth == 0:
                    if j + 1 < len(text) and text[j + 1] == ":":
                        j += 2
                        continue
                    if j > 0 and text[j - 1] == ":":
                        j += 1
                        continue
                    tern -= 1
                    if tern == 0:
                        colon = j
                        break
                j += 1
            if colon is None or taken is None:
                return text
            chosen = text[qpos + 1:colon] if taken else text[colon + 1:]
            text = text[:cond_start] + chosen

    def statement(self, text):
        text = self.mask_ternaries(text)
        m = CHAIN_VISIT_RE.search(text)
        if m:
            for at in range(int(self.env["length"])):
                self.expand(m.group(1), str(at))
            return
        hits = []
        for kind, rx, reads, writes in EVENT_RE:
            for m in rx.finditer(text):
                hits.append((m.start(), kind, reads, writes))
        for _, kind, reads, writes in sorted(hits, key=lambda h: h[0]):
            self.emit(kind, reads, writes)
        for name, targ in LAMBDA_CALL_RE.findall(text):
            if name == "chain_visit":
                continue
            if name in self.v.lambdas:
                self.expand(name, targ)

    def expand(self, name, targ):
        body, tparam = self.v.lambdas[name]
        if tparam is None or targ == "":
            self.block(body)
            return
        value = evaluate(targ, self.env)
        saved = self.env.get(tparam)
        self.env[tparam] = value
        self.block(body)
        if saved is None:
            self.env.pop(tparam, None)
        else:
            self.env[tparam] = saved

    def skip_layout(self, text, pos):
        n = len(text)
        while pos < n:
            c = text[pos]
            if c.isspace():
                pos += 1
            elif c == "#":
                nl = text.find("\n", pos)
                pos = n if nl < 0 else nl + 1
            else:
                break
        return pos

    def statement_end(self, text, pos):
        """Index just past one statement, including nested unbraced controls."""
        pos = self.skip_layout(text, pos)
        n = len(text)
        if pos >= n:
            return pos
        if text[pos] == "{":
            return match_pair(text, pos, "{", "}") + 1
        m = re.match(r"if\s*(constexpr\s*)?\(", text[pos:])
        if m:
            close = match_pair(text, pos + m.end() - 1, "(", ")")
            end = self.statement_end(text, close + 1)
            k = self.skip_layout(text, end)
            if k < n and text.startswith("else", k) and (
                    k + 4 >= n or not (text[k + 4].isalnum() or text[k + 4] == "_")):
                end = self.statement_end(text, k + 4)
            return end
        m = re.match(r"(?:for|while)\s*\(", text[pos:])
        if m:
            close = match_pair(text, pos + m.end() - 1, "(", ")")
            return self.statement_end(text, close + 1)
        depth, i = 0, pos
        while i < n:
            ch = text[i]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                if depth == 0:
                    break
                depth -= 1
            elif ch == ";" and depth == 0:
                return i + 1
            i += 1
        return i

    def body_at(self, text, pos):
        start = self.skip_layout(text, pos)
        end = self.statement_end(text, start)
        if start < len(text) and text[start] == "{":
            return text[start + 1:end - 1], end
        return text[start:end], end

    def if_chain(self, text, i):
        """Parse an if/else-if/else chain starting at text[i].

        Returns (branches, end) with branches as (cond, body, is_else).
        """
        branches = []
        pos = i
        while True:
            m = re.match(r"if\s*(constexpr\s*)?\(", text[pos:])
            if not m:
                raise Unknown("if expected %r" % text[pos:pos + 32])
            close = match_pair(text, pos + m.end() - 1, "(", ")")
            cond = text[pos + m.end():close]
            body, end = self.body_at(text, close + 1)
            branches.append((cond, body, False))
            k = self.skip_layout(text, end)
            if k < len(text) and text.startswith("else", k) and (
                    k + 4 >= len(text) or not (text[k + 4].isalnum() or text[k + 4] == "_")):
                k = self.skip_layout(text, k + 4)
                if re.match(r"if\s*(constexpr\s*)?\(", text[k:]):
                    pos = k
                    continue
                body, end = self.body_at(text, k)
                branches.append((None, body, True))
                return branches, end
            return branches, end

    def block(self, text):
        i, n = 0, len(text)
        while i < n:
            c = text[i]
            if c.isspace():
                i += 1
                continue
            if c == "#":
                j = text.find("\n", i)
                i = n if j < 0 else j + 1
                continue
            if c == "}":
                return "normal"
            if c == "{":
                end = match_pair(text, i, "{", "}")
                signal = self.block(text[i + 1:end])
                if signal != "normal":
                    return signal
                i = end + 1
                continue
            m = re.match(r"auto\s+(\w+)\s*=\s*\[[^\]]*\]\s*(?:<([^>]*)>)?\s*\(", text[i:])
            if m:
                paren = text.index("(", i + m.end() - 1)
                close = match_pair(text, paren, "(", ")")
                brace = text.index("{", close)
                end = match_pair(text, brace, "{", "}")
                i = text.index(";", end) + 1
                continue
            m = re.match(r"if\s*(constexpr\s*)?\(", text[i:])
            if m:
                branches, j = self.if_chain(text, i)
                chosen = None
                definite = False
                for cond, branch_text, is_else in branches:
                    if is_else:
                        chosen, definite = branch_text, True
                        break
                    taken = guard(cond, self.env)
                    if taken is True:
                        chosen, definite = branch_text, True
                        break
                    if taken is None:
                        chosen, definite = branch_text, False
                        break
                if chosen:
                    signal = self.block(chosen)
                    if signal != "normal":
                        if definite or signal != "return":
                            return signal
                i = j
                continue
            m = re.match(r"for\s*\(", text[i:])
            if m:
                paren = text.index("(", i + m.end() - 1)
                close = match_pair(text, paren, "(", ")")
                header = text[paren + 1:close]
                body, j = self.body_at(text, close + 1)
                signal = self.loop(header, body)
                if signal == "break":
                    return "break"
                if signal == "return":
                    return "return"
                i = j
                continue
            depth, j = 0, i
            while j < n:
                ch = text[j]
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth -= 1
                elif ch == ";" and depth == 0:
                    break
                j += 1
            stripped = text[i:j].strip()
            if stripped == "break":
                return "break"
            if stripped == "return" or stripped.startswith("return "):
                return "return"
            self.statement(text[i:j])
            i = j + 1
        return "normal"

    def loop(self, header, body):
        init, cond, incr = [p.strip() for p in header.split(";")]
        m = FOR_INIT_RE.match(init)
        if not m:
            raise Unknown("for init %r" % init)
        var, start = m.group(1), m.group(2)
        self.env[var] = evaluate(start, self.env)
        is_k = bool(re.search(r"\bz\s*<\s*blocks\b", cond))
        saved = self.region
        if is_k:
            self.region = "k"
        steps = 0
        while guard(cond, self.env) is not False:
            if steps >= MAX_ITER:
                raise Unknown("loop runaway")
            signal = self.block(body)
            if signal == "break":
                break
            if signal == "return":
                self.region = saved
                return "return"
            if incr.startswith("++"):
                self.env[var] += 1
            elif incr.endswith("++"):
                self.env[var] += 1
            elif "+=" in incr:
                self.env[var] += evaluate(incr.split("+=", 1)[1], self.env)
            elif "-=" in incr:
                self.env[var] -= evaluate(incr.split("-=", 1)[1], self.env)
            else:
                raise Unknown("for incr %r" % incr)
            steps += 1
        self.region = saved
        return "normal"

    def run(self):
        self.block(self.v.body)
        return self.events


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
COUNTS = ["tile", "chain_len", "head", "fetch", "stage", "jobs", "act", "ascale",
          "stage_a", "barrier", "wmma"]


def hazards(events):
    reads, writes, found = {}, {}, []
    for index, ev in enumerate(events):
        if ev["kind"] == "barrier":
            reads.clear()
            writes.clear()
            continue
        for region in ev["writes"]:
            if reads.get(region):
                found.append(("WAR", ev["kind"], region, index))
            writes.setdefault(region, []).append(index)
        for region in ev["reads"]:
            if writes.get(region):
                found.append(("RAW", ev["kind"], region, index))
            reads.setdefault(region, []).append(index)
    return found


def summarize(events, length):
    total = {k: 0 for k in COUNTS}
    for ev in events:
        if ev["kind"] in total:
            total[ev["kind"]] += 1
    per_tile = {k: v / float(length) for k, v in total.items()}
    return total, per_tile


def panel_values(pinned):
    src = open(os.path.join(pinned, "candidate/hip/variants.hpp"), encoding="utf-8").read()
    m = PANEL_ENUM_RE.search(strip_comments(src))
    if not m:
        raise Unknown("Panel enum not found")
    names = [n.strip() for n in m.group(1).split(",") if n.strip()]
    return {n: i for i, n in enumerate(names)}


def panel_depth_rule(pinned):
    src = open(os.path.join(pinned, "candidate/hip/formats.hpp"), encoding="utf-8").read()
    m = re.search(r"struct\s+WeightPanel\s*\{[^}]*depth\s*=\s*([^;]+);", strip_comments(src), re.S)
    if not m:
        raise Unknown("WeightPanel depth rule not found")
    return " ".join(m.group(1).split())


def chain_for(variant, cfg, panel):
    """Instantiated Chain for this configuration, from the launch rule."""
    if "grouped_chain" not in variant.consts:
        return 1
    rule = variant.consts.get("chain")
    if rule is None:
        return int(variant.consts["grouped_chain"])
    env = {"grouped_chain": int(variant.consts["grouped_chain"]),
           "Layout": panel[cfg["Layout"]]}
    for name, value in panel.items():
        env["Panel::" + name] = value
    return int(evaluate(rule, env))


