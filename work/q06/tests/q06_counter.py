#!/usr/bin/env python3
"""q06 source-bound work counter and LDS hazard model.

Reads the actual HIP source of three variants of hip/linear.hip (stock, q05,
q06), extracts grouped_tile, and *simulates* its control structure with the
real guards, real constexpr values and the real chain_visit expansion. It
reports, per tile over the whole K loop:

  metadata   ExpertTile records read from s.tiles, chain_length scans,
             chain_head stamps in grouped_schedule
  fetch      fetch_weight executions (packed weight global loads)
  stage      stage_weight executions (decode + LDS panel write)
  jobs       p.jobs[...] lookups inside the K loop
  act        activation global loads
  barrier    sync_lds() workgroup barriers

It also runs a conservative single-wave LDS hazard model over the emitted
event order and a set of discriminating assertions, including two
intentionally faulty q06 variants that must be caught.

This is a static work count. It is not a speed measurement.
"""
import argparse
import hashlib
import json
import os
import re
import sys

UNKNOWN = "unknown"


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
    ("peaks_r", r"\bpeaks\[", ("peaks",), ()),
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

    def statement(self, text):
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
                paren = text.index("(", i + m.end() - 1)
                close = match_pair(text, paren, "(", ")")
                cond = text[paren + 1:close]
                j = close + 1
                while j < n and text[j].isspace():
                    j += 1
                if text[j] == "{":
                    end = match_pair(text, j, "{", "}")
                    then_text, j = text[j + 1:end], end + 1
                else:
                    end = text.index(";", j)
                    then_text, j = text[j:end + 1], end + 1
                else_text = None
                k = j
                while k < n and text[k].isspace():
                    k += 1
                if text[k:k + 4] == "else":
                    k += 4
                    while k < n and text[k].isspace():
                        k += 1
                    if text[k] == "{":
                        end = match_pair(text, k, "{", "}")
                        else_text, j = text[k + 1:end], end + 1
                    else:
                        end = text.index(";", k)
                        else_text, j = text[k:end + 1], end + 1
                taken = guard(cond, self.env)
                chosen = then_text if taken is not False else else_text
                if chosen:
                    signal = self.block(chosen)
                    if signal != "normal":
                        return signal
                i = j
                continue
            m = re.match(r"for\s*\(", text[i:])
            if m:
                paren = text.index("(", i + m.end() - 1)
                close = match_pair(text, paren, "(", ")")
                header = text[paren + 1:close]
                j = close + 1
                while j < n and text[j].isspace():
                    j += 1
                if text[j] == "{":
                    end = match_pair(text, j, "{", "}")
                    body, j = text[j + 1:end], end + 1
                else:
                    end = text.index(";", j)
                    body, j = text[j:end + 1], end + 1
                if self.loop(header, body) != "normal":
                    return "break"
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
            if text[i:j].strip() == "break":
                return "break"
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
            if self.block(body) == "break":
                break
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
            if writes.get(region):
                found.append(("WAW", ev["kind"], region, index))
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


def schedule_metadata(variant):
    body = variant.schedule
    return {
        "expert_tile_sites": len(re.findall(r"\bexpert_tile\s*\(", body)),
        "chain_head_sites": len(re.findall(r"\bchain_head\s*\(", body)),
        "jobs_sites": len(re.findall(r"\bp\.jobs\[", body)),
        "has_head_field": "head" in variant.text and "chain_head" in variant.text,
    }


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


CONFIGS = [
    ("routed first  rows64 padded  (phased)", dict(First=True, Shared=False, Rows=64, Layout="padded")),
    ("routed first  rows32 padded", dict(First=True, Shared=False, Rows=32, Layout="padded")),
    ("routed second rows32 padded", dict(First=False, Shared=False, Rows=32, Layout="padded")),
    ("shared first  rows64 padded", dict(First=True, Shared=True, Rows=64, Layout="padded")),
    ("shared second rows64 padded", dict(First=False, Shared=True, Rows=64, Layout="padded")),
    ("routed first  rows64 compact", dict(First=True, Shared=False, Rows=64, Layout="compact_bk128")),
    ("shared first  rows64 compact", dict(First=True, Shared=True, Rows=64, Layout="compact_bk128")),
]


def faulty_variants(q06_text):
    """Two deliberately broken q06 variants, derived from the real source."""
    out = {}
    marker = "                if (z) sync_lds(); // retire the previous K step's panel reads\n"
    if marker not in q06_text:
        raise Unknown("faulty barrier anchor missing")
    out["q06-faulty-barrier"] = q06_text.replace(marker, "", 1)
    head = "            if constexpr (C == 0) {\n"
    if head not in q06_text:
        raise Unknown("faulty staging anchor missing")
    out["q06-faulty-stage"] = q06_text.replace(head, "            {\n", 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", default="/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/q05")
    ap.add_argument("--q06", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "hip", "linear.hip"))
    ap.add_argument("--scratch", default=None, help="directory for the faulty variants")
    ap.add_argument("--k", type=int, default=5120)
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    pin = args.pin
    panel = panel_values(pin)
    rule = panel_depth_rule(pin)
    paths = {
        "stock": os.path.join(pin, "base/hip/linear.hip"),
        "q05": os.path.join(pin, "candidate/hip/linear.hip"),
        "q06": os.path.abspath(args.q06),
    }
    variants = {}
    for name, path in paths.items():
        v = Variant(name, path)
        v.panel_depth_rule = rule
        variants[name] = v

    scratch = args.scratch or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build")
    os.makedirs(scratch, exist_ok=True)
    q06_text = open(paths["q06"], encoding="utf-8").read()
    for name, text in faulty_variants(q06_text).items():
        path = os.path.join(scratch, name + ".hip")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        v = Variant(name, path)
        v.panel_depth_rule = rule
        variants[name] = v

    failures = []
    report = {"shape": {"k": args.k, "hidden": args.hidden}, "configs": {}}

    for label, cfg in CONFIGS:
        cfg = dict(cfg, k=args.k, hidden=args.hidden)
        entry = {"cfg": {k: v for k, v in cfg.items() if k != "k" and k != "hidden"}}
        for name, v in variants.items():
            chain = chain_for(v, cfg, panel)
            length = min(chain, 2)
            sim = Sim(v, cfg, chain, length, panel)
            events = sim.run()
            total, per_tile = summarize(events, length)
            entry[name] = {
                "chain": chain,
                "length": length,
                "per_tile": per_tile,
                "per_cta": total,
                "hazards": hazards(events),
                "phased": bool(sim.env["phased_weights"]),
                "steps": -(-sim.env["blocks"] // int(sim.env["depth"])),
                "projections": int(sim.env["projections"]),
                "loads": int(sim.env["loads"]),
                "depth": int(sim.env["depth"]),
            }
        report["configs"][label] = entry

        s, q5, q6 = entry["stock"], entry["q05"], entry["q06"]
        fb, fs = entry["q06-faulty-barrier"], entry["q06-faulty-stage"]
        phased = q6["phased"]

        def check(cond, msg):
            if not cond:
                failures.append("%s: %s" % (label, msg))

        check(chain_for(variants["q05"], cfg, panel) == chain_for(variants["q06"], cfg, panel),
              "chain instantiation differs between q05 and q06")
        check(not s["hazards"], "stock has LDS hazards %s" % s["hazards"][:3])
        check(not q5["hazards"], "q05 has LDS hazards %s" % q5["hazards"][:3])
        check(not q6["hazards"], "q06 has LDS hazards %s" % q6["hazards"][:3])
        check(fb["hazards"], "faulty barrier variant was not detected")
        check(fs["hazards"], "faulty staging variant was not detected")
        check(fs["per_tile"]["stage"] == q5["per_tile"]["stage"],
              "faulty staging variant did not regress the staging count")
        check(q6["per_tile"]["jobs"] == s["per_tile"]["jobs"],
              "q06 job lookups %s != stock %s" % (q6["per_tile"]["jobs"], s["per_tile"]["jobs"]))
        check(q5["per_tile"]["jobs"] > s["per_tile"]["jobs"],
              "q05 job lookups are not above stock")
        check(q6["per_tile"]["fetch"] == q5["per_tile"]["fetch"],
              "q06 changed the packed fetch count")
        check(q6["per_tile"]["barrier"] == q5["per_tile"]["barrier"],
              "q06 changed the barrier count")
        check(q6["per_tile"]["act"] == q5["per_tile"]["act"] == s["per_tile"]["act"],
              "activation loads changed")
        if q6["chain"] == 1:
            check(q6["per_tile"]["stage"] == q5["per_tile"]["stage"] == s["per_tile"]["stage"],
                  "compact path staging changed")
            check(q6["per_tile"]["fetch"] == q5["per_tile"]["fetch"] == s["per_tile"]["fetch"],
                  "compact path fetch changed")
        elif phased:
            check(q6["per_tile"]["stage"] == q5["per_tile"]["stage"] == s["per_tile"]["stage"],
                  "phased panel staging must stay unchanged")
        else:
            check(abs(q6["per_tile"]["stage"] * 2 - q5["per_tile"]["stage"]) < 1e-9,
                  "q06 staging %s is not half of q05 %s" % (q6["per_tile"]["stage"], q5["per_tile"]["stage"]))
            check(abs(q5["per_tile"]["fetch"] * 2 - s["per_tile"]["fetch"]) < 1e-9,
                  "q05 fetch is not half of stock")

    meta = {name: schedule_metadata(v) for name, v in variants.items()}
    report["schedule_metadata"] = meta
    if meta["q06"]["chain_head_sites"] != 1 or meta["q06"]["expert_tile_sites"] != 1:
        failures.append("schedule metadata call sites changed")

    print("%-38s %-22s %8s %8s %8s %8s %8s %8s" %
          ("configuration", "variant", "chain", "stage", "fetch", "jobs", "barrier", "act"))
    for label, entry in report["configs"].items():
        for name in ("stock", "q05", "q06", "q06-faulty-barrier", "q06-faulty-stage"):
            d = entry[name]
            print("%-38s %-22s %8s %8.1f %8.1f %8.1f %8.1f %8.1f%s" %
                  (label, name, "%d/%d" % (d["chain"], d["length"]),
                   d["per_tile"]["stage"], d["per_tile"]["fetch"], d["per_tile"]["jobs"],
                   d["per_tile"]["barrier"], d["per_tile"]["act"],
                   "  HAZARDS=%d" % len(d["hazards"]) if d["hazards"] else ""))
        print()
    print("metadata per tile (grouped_schedule call sites): %s" % json.dumps(meta["q06"]))
    print("q06 hazards: %s" % {l: len(e["q06"]["hazards"]) for l, e in report["configs"].items()})
    print("faulty barrier hazards: %s" %
          {l: len(e["q06-faulty-barrier"]["hazards"]) for l, e in report["configs"].items()})

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"report": report, "failures": failures}, fh, indent=1, default=str)

    if failures:
        print("\nFAIL (%d)" % len(failures))
        for f in failures:
            print("  - " + f)
        return 1
    print("\nPASS: q06 halves decode+staging per tile outside the phased panel, restores the\n"
          "      stock job-lookup count, keeps fetch/barrier/activation counts, and both\n"
          "      intentionally faulty variants are detected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
