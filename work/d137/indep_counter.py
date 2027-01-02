#!/usr/bin/env python3
"""Independent source-bound work + LDS/W-register hazard model for grouped_tile.

Parses the real C++ control flow of hip/linear.hip grouped_tile (stock, q05, q06
or mutant text), binds template/runtime lambdas properly, expands chain_visit,
evaluates guards with concrete shape/tile params, emits an ordered event trace
per CTA, checks LDS WAR/RAW/WAW + next_w register lifetime, and counts work.

Not a speed measurement: reports issued ops per thread, active-thread CTA totals,
and LDS/global payload bytes.
"""
import argparse, hashlib, json, os, re, sys

# ---------------------------------------------------------------- lexer/utils
def strip_comments(src):
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n": i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2); i = n if j < 0 else j + 2
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c: j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1]); i = j + 1
        else:
            out.append(c); i += 1
    return "".join(out)

def no_pragmas(text):
    return "".join(l for l in text.splitlines(True) if not l.lstrip().startswith("#"))

def match_pair(text, i, op, cl):
    d, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c: j += 2 if text[j] == "\\" else 1
            i = j + 1; continue
        if c == op: d += 1
        elif c == cl:
            d -= 1
            if d == 0: return i
        i += 1
    raise ValueError("unbalanced %s%s near %r" % (op, cl, text[max(0, i - 80):i + 1]))

def split_top(text, sep):
    parts, d, last, i, n = [], 0, 0, 0, len(text)
    while i < n:
        c = text[i]
        if c in "([{": d += 1
        elif c in ")]}": d -= 1
        elif c == sep and d == 0:
            parts.append(text[last:i]); last = i + 1
        i += 1
    parts.append(text[last:])
    return parts

# ---------------------------------------------------------------- expr eval
_PP_CACHE = {}
IDENT_OR_PANEL = re.compile(r"^[A-Za-z_]\w*(?:::\w+)*$")
TOK = re.compile(r"""\s*(?:
    (?P<num>0[xX][0-9a-fA-F]+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)[uUlLfF]*
  | (?P<id>[A-Za-z_]\w*(?:::\w+)*)
  | (?P<op><=|>=|==|!=|&&|\|\||<<|>>|\+\+|--|[+\-*/%<>!?:(),&|^~])
)""", re.X)
class Unk(Exception): pass

def tokenize(s):
    out, i = [], 0
    while i < len(s):
        if s[i].isspace(): i += 1; continue
        m = TOK.match(s, i)
        if not m: raise Unk("tok %r" % s[i:i + 16])
        g = m.group("num")
        if g is not None:
            out.append(("num", float(g) if ("." in g or "e" in g.lower()) else int(g, 0)))
        elif m.group("id"): out.append(("id", m.group("id")))
        else: out.append(("op", m.group("op")))
        i = m.end()
    return out

class P:
    LV = [["||"], ["^^"], ["&&"], ["|"], ["^"], ["&"], ["==", "!="],
          ["<", ">", "<=", ">="], ["<<", ">>"], ["+", "-"], ["*", "/", "%"]]
    def __init__(self, t): self.t, self.i = t, 0
    def pk(self): return self.t[self.i] if self.i < len(self.t) else ("op", "")
    def tk(self): x = self.pk(); self.i += 1; return x
    def ex(self, op):
        x = self.tk()
        if x != ("op", op): raise Unk("expect %s got %r" % (op, x))
    def parse(self):
        v = self.tern()
        if self.i != len(self.t): raise Unk("trail")
        return v
    def tern(self):
        c = self.bin(0)
        if self.pk() == ("op", "?"):
            self.tk(); a = self.tern(); self.ex(":"); b = self.tern()
            return a if c else b
        return c
    def bin(self, lv):
        if lv == len(self.LV): return self.unary()
        v = self.bin(lv + 1)
        while self.pk()[0] == "op" and self.pk()[1] in self.LV[lv]:
            op = self.tk()[1]; r = self.bin(lv + 1)
            if op == "||": v = bool(v) or bool(r)
            elif op == "&&": v = bool(v) and bool(r)
            elif op == "==": v = v == r
            elif op == "!=": v = v != r
            elif op == "<": v = v < r
            elif op == ">": v = v > r
            elif op == "<=": v = v <= r
            elif op == ">=": v = v >= r
            elif op == "+": v = v + r
            elif op == "-": v = v - r
            elif op == "*": v = v * r
            elif op == "/": v = v // r if isinstance(v, int) and isinstance(r, int) else v / r
            elif op == "%": v = v % r
            elif op == "<<": v = int(v) << int(r)
            elif op == ">>": v = int(v) >> int(r)
            elif op == "&": v = int(v) & int(r)
            elif op == "|": v = int(v) | int(r)
            elif op == "^": v = int(v) ^ int(r)
        return v
    def unary(self):
        t = self.pk()
        if t == ("op", "!"): self.tk(); return not bool(self.unary())
        if t == ("op", "-"): self.tk(); return -self.unary()
        if t == ("op", "+"): self.tk(); return self.unary()
        return self.prim()
    def prim(self):
        t = self.tk()
        if t[0] == "num": return t[1]
        if t[0] == "id":
            nm = t[1]
            if self.pk() == ("op", "("):
                self.tk(); args = []
                if self.pk() != ("op", ")"):
                    args.append(self.tern())
                    while self.pk() == ("op", ","): self.tk(); args.append(self.tern())
                self.ex(")")
                if nm == "min": return min(args)
                if nm == "max": return max(args)
                raise Unk("call " + nm)
            if nm == "true": return True
            if nm == "false": return False
            raise Unk("id " + nm)
        if t == ("op", "("):
            v = self.tern(); self.ex(")"); return v
        raise Unk("prim %r" % (t,))

def preprocess_expr(e, env):
    e = e.strip()
    e = re.sub(r"\bchain\[(\w+)\]\.rows\b",
               lambda m: str(env.get("chain_rows", {}).get(env.get(m.group(1)), 0)), e)
    e = re.sub(r"\btile\.rows\b", str(env.get("tile_rows", 0)), e)
    e = e.replace("p.m", str(env.get("m", 0))).replace("p.k", str(env.get("k", 0)))
    e = e.replace("p.hidden", str(env.get("hidden", 0))).replace("p.experts", str(env.get("experts", 0)))
    e = re.sub(r"\bsize_t\(([^()]*)\)", r"(\1)", e)
    # one-pass substitution, cached per identifier-name tuple
    names = sorted([k for k in env if IDENT_OR_PANEL.match(k) and k not in ("true", "false")],
                   key=len, reverse=True)
    key = tuple(names)
    rx = _PP_CACHE.get(key)
    if rx is None:
        rx = re.compile(r"(?<![\w.])(?:%s)\b" % "|".join(re.escape(x) for x in names))
        if len(_PP_CACHE) < 512:
            _PP_CACHE[key] = rx
    if rx.groups == 0 and names:
        # use dict lookup via match group 0
        def sub(m):
            val = env[m.group(0)]
            return ("true" if val else "false") if isinstance(val, bool) else str(val)
        e = rx.sub(sub, e)
    return e
    return e

def ev(e, env):
    return P(tokenize(preprocess_expr(e, env))).parse()

def guard(e, env):
    e = e.strip()
    if re.match(r"^requires\s*\{", e):
        return bool(env.get("u2_scale_codes", False))
    try:
        return bool(ev(e, env))
    except Exception:
        return None

# ---------------------------------------------------------------- variant
class Variant:
    def __init__(self, name, path=None, raw=None):
        self.name = name; self.path = path
        self.raw = raw if raw is not None else open(path).read()
        t = no_pragmas(strip_comments(self.raw))
        self.text = t
        self.consts = {}
        for n, e in re.findall(r"(?:^|\n)\s*constexpr\s+(?:unsigned|bool|int)\s+(\w+)\s*=\s*([^;]+);", t):
            self.consts[n] = " ".join(e.split())
        # body
        at = t.find("__device__ __forceinline__ void grouped_tile(")
        if at < 0: raise ValueError("no grouped_tile")
        b0 = t.find("{", at); b1 = match_pair(t, b0, "{", "}")
        self.body = t[b0 + 1:b1]
        self.local_consts = dict(self.consts)
        for n, e in re.findall(r"(?:^|\n)\s*constexpr\s+(?:unsigned|bool|int)\s+(\w+)\s*=\s*([^;]+);", self.body):
            self.local_consts[n] = " ".join(e.split())
        # launcher chain rule
        m = re.search(r"constexpr\s+unsigned\s+chain\s*=\s*([^;]+);", t)
        self.chain_rule = " ".join(m.group(1).split()) if m else "1"

def path_of_linear():
    pass

# shapes
def grouped_threads(Rows, Layout):
    return 128 if (Rows <= 32 and Layout != 0) else 256
def grouped_bn(First, Shared, Rows, Layout):
    return 128 if ((not First) and Layout == 0 and Rows <= 32) else 64
def weight_depth(Shared, loaders):
    return loaders // 2 if Shared else loaders
def struct_bytes(Rows, loaders):
    # BfTile=Rows*64, scale=Rows*4, padding = padded 32 else CompactTile(no pad)
    return Rows * 68

PY_LAYOUTS = {"padded": 0, "compact_bk128": 1, "compact_bk64": 2}

class Scope:
    def __init__(self, parent=None):
        self.d = {}; self.parent = parent
    def lookup(self, n):
        s = self
        while s:
            if n in s.d: return s.d[n]
            s = s.parent
        return None

class Lam:
    def __init__(self, body, tparams, params, scope):
        self.body = body; self.tparams = tparams; self.params = params; self.scope = scope

EVENT_RES = [
    ("fetch", re.compile(r"\bfetch_weight\s*<")),
    ("stage", re.compile(r"\bstage_weight\s*<")),
    ("unpack", re.compile(r"\bunpack_scale2\s*\(")),
    ("act", re.compile(r"\bload<Eight>\s*\(")),
    ("ascale", re.compile(r"\bscales\[\s*i\s*\]")),
    ("stage_a_strip", re.compile(r"\ba\[b\]\.data\.put_strip\s*\(")),
    ("stage_a_scale", re.compile(r"\ba\[b\]\.scale\[[^\]]*\]\[[^\]]*\]\s*=")),
    ("read_a", re.compile(r"a\[b\]\.data\.get\s*\(|&a\[b\]\.scale\[")),
    ("wmma", re.compile(r"\bgrouped_(?:columns2|dot)\s*<")),
    ("jobs", re.compile(r"\bp\.jobs\[")),
    ("tile", re.compile(r"\bs\.tiles\[")),
    ("chain_len", re.compile(r"\bchain_length\s*\(")),
    ("peaks_w", re.compile(r"\bpeaks\[[^\]]*\]\[[^\]]*\]\s*=(?!=)")),
    ("peaks_r", re.compile(r"\bpeaks\[")),
    ("store_global", re.compile(r"\bstore\s*\(|s\.mid\[[^\]]*\]\s*=|s\.mid_scale\[|\bstore\(s\.out")),
    ("sync", re.compile(r"\bsync_lds\s*\(")),
]

LAM_CALL = re.compile(r"(?<![\w.])(\w+)\s*(?:\.\s*template\s+operator\s*\(\s*\)\s*<([^>]*)>|\s*<\s*([^<>]*)>)?\s*\(")
CHAIN_VIS = re.compile(r"chain_visit\s*<\s*0\s*,\s*Chain\s*>\s*\(([^()]*)\)")

class Run:
    def __init__(self, v, cfg, length, rows, panel, u2=False, chain=None):
        self.v = v; self.cfg = cfg; self.length = length; self.rows = rows
        self.chain = chain if chain is not None else max(1, length)
        self.panel = panel; self.u2 = u2
        self.events = []   # ordered semantic events for hazard + counts
        self.trace = []    # arithmetic op order per C (for parity)
        self.region = "pre"
        self.scope = Scope()
        self.MaxIter = 20000
        self.iter = 0
        self.ctxC = 0
        self.cur_epi_C = 0
        self.env = self.base_env()

    def base_env(self):
        cfg = self.cfg
        First, Shared, Rows, Layout = cfg["First"], cfg["Shared"], cfg["Rows"], cfg["Layout"]
        loaders = 2 if ((not Shared) and Layout == 2) else 4
        depth = weight_depth(Shared, loaders)
        workers = grouped_threads(Rows, Layout)
        bn = grouped_bn(First, Shared, Rows, Layout)
        loads = (bn * loaders + workers - 1) // workers
        columns = (bn // 16) if bn == 128 else (1 if (((Rows == 16 and Layout != 0) or (First and not Shared and Layout == 0 and Rows <= 32))) else 2)
        env = {
            "First": First, "Shared": Shared, "Rows": Rows, "Layout": Layout,
            "Panel::padded": 0, "Panel::compact_bk128": 1, "Panel::compact_bk64": 2,
            "Chain": self.chain, "length": self.length, "total": cfg.get("total", 2),
            "index": cfg.get("index", 0), "start": cfg.get("start", 0),
            "m": cfg["m"], "k": cfg["k"], "hidden": cfg["hidden"], "experts": cfg["experts"],
            "t": 0, "row": 0, "strip": 0, "lane": 0, "half": 0, "wave": 0,
            "base": 0, "bc": 0, "col": 0, "weight_row": 0, "active_wave": 1,
            "n": cfg["hidden"] if First else cfg["k"],
            "blocks": (cfg["k"] if First else cfg["hidden"]) // 32,
            "phased_weights": bool(First and (not Shared) and Layout == 0 and Rows == 64),
            "chain_rows": {i: self.rows[i] for i in range(len(self.rows))},
            "tile_rows": self.rows[0],
            "projections": 2 if First else 1,
            "loaders": loaders, "depth": depth, "workers": workers, "loads": loads,
            "columns": columns, "bn": bn, "wide_n": bn == 128,
            "narrow": Rows == 16 and Layout != 0,
            "split_first": First and (not Shared) and Layout == 0 and Rows <= 32,
            "planes": 1 if (First and (not Shared) and Layout == 0 and Rows == 64) else (2 if First else 1),
            "u2_scale_codes": self.u2,
            "TMP": 0,
        }
        # resolve local constexprs that are evaluable
        for name, expr in sorted(self.v.local_consts.items()):
            if name in env: continue
            try: env[name] = ev(expr, env)
            except Exception: pass
        # derived bc/col/base for wave=0
        try: env["bc"] = ev(env.get("bc_expr", "0"), env)
        except Exception: pass
        return env

    # ------------------------------------------------------------ lambda parse
    def parse_lambda_at(self, text, i):
        # i at 'auto'
        m = re.match(r"auto\s+(\w+)\s*=\s*\[", text[i:])
        if not m: return None
        name = m.group(1)
        j = i + m.end() - 1
        close = match_pair(text, j, "[", "]")
        j = close + 1
        while j < len(text) and text[j].isspace(): j += 1
        tparams = []
        if text[j] == "<":
            c2 = match_pair(text, j, "<", ">")
            for p in split_top(text[j + 1:c2], ","):
                toks = p.strip().split()
                if toks: tparams.append(toks[-1])
            j = c2 + 1
            while j < len(text) and text[j].isspace(): j += 1
        if text[j] != "(": raise ValueError("lambda no params at %r" % text[i:i + 80])
        c2 = match_pair(text, j, "(", ")")
        params = []
        for p in split_top(text[j + 1:c2], ","):
            p = p.strip()
            if p:
                toks = re.sub(r"=.*", "", p).split()
                params.append(toks[-1])
        j = c2 + 1
        while j < len(text) and text[j].isspace(): j += 1
        if text[j] != "{": raise ValueError("lambda no body %r" % text[i:i + 100])
        b1 = match_pair(text, j, "{", "}")
        # advance past ;
        k = b1 + 1
        while k < len(text) and text[k].isspace(): k += 1
        if k < len(text) and text[k] == ";": k += 1
        return name, Lam(text[j + 1:b1], tparams, params, self.scope), k

    # ------------------------------------------------------------ emitter
    def emit(self, kind, **kw):
        e = {"kind": kind, "region": self.region}
        e.update(kw)
        self.events.append(e)

    def weights_idx(self, stmt, env):
        m = re.search(r"weights\[\s*([^\]]+)\s*\]\[", stmt)
        if not m: return 0
        try: return int(ev(m.group(1), env))
        except Exception: return 0

    def do_simple_stmt(self, s, env):
        st = s.strip()
        if not st or st in (";", "{}"): return
        # declaration with assignment: evaluate RHS and store scalar
        m = re.match(r"^(?:const\s+)?(?:unsigned|int|size_t|bool|float|auto|Acc|Eight|float4|ExpertTile)\s+(\w+)\s*=\s*(.+);$", st, re.S)
        if m:
            try: env[m.group(1)] = ev(m.group(2), env)
            except Exception: pass
        else:
            m = re.match(r"^(\w+)\s*=\s*(.+);$", st)
            if m:
                try: env[m.group(1)] = ev(m.group(2), env)
                except Exception: pass
        # chain_visit first
        mv = CHAIN_VIS.search(st)
        if mv:
            args = [a.strip() for a in split_top(mv.group(1), ",")]
            lam = self.scope.lookup(args[1])
            if not lam: raise ValueError("no chain_visit lambda " + args[1])
            extra = [ev(a, env) if not re.match(r"^\w+$", a) or a in env else a for a in args[2:]]
            for at in range(int(env["length"])):
                saved = self.region
                if args[1] in ("step", "tile_body"): self.region = "k"
                elif args[1] == "stage_chain": self.region = "pre"
                else: self.region = "epi"
                self.call_lam(lam, [str(at)], extra, env)
                self.region = saved
            return
        # gather events + lambda calls in order
        items = []
        for kind, rx in EVENT_RES:
            for m in rx.finditer(st):
                # peaks_r should not double count writes
                if kind == "peaks_r":
                    seg = st[m.start():m.start() + 80]
                    if re.match(r"peaks\[[^\]]*\]\[[^\]]*\]\s*=(?!=)", seg): continue
                    if "__shared__" in st: continue
                items.append((m.start(), 1, "ev", kind, m))
        for m in LAM_CALL.finditer(st):
            nm = m.group(1)
            if nm in ("if", "for", "while", "return", "min", "max", "chain_visit"): continue
            targ = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else "")
            if self.scope.lookup(nm):
                items.append((m.start(), 0, "call", nm, m, targ))
        items.sort(key=lambda x: (x[0], x[1]))
        for it in items:
            if it[2] == "ev":
                kind = it[3]
                if kind == "act":
                    self.emit("act")
                elif kind == "ascale":
                    self.emit("ascale")
                elif kind == "fetch":
                    self.emit("fetch")
                elif kind == "stage":
                    self.emit("stage")
                elif kind == "unpack":
                    self.emit("unpack")
                elif kind == "stage_a_strip":
                    self.emit("stage_a", what="strip")
                elif kind == "stage_a_scale":
                    self.emit("stage_a", what="scale")
                elif kind == "read_a":
                    self.emit("read_a", buf="A")
                elif kind == "wmma":
                    wi = self.weights_idx(st, env)
                    self.emit("wmma", buf="W%d" % wi, is_cols=("columns2" in it[4].group(0)), C=self.ctxC,
                              Q=self.weights_idx(st, env), q=env.get("q", env.get("Q", 0)), b=env.get("b", 0),
                              z=env.get("z", 0))
                elif kind == "jobs":
                    self.emit("jobs")
                elif kind == "tile":
                    self.emit("tile")
                elif kind == "chain_len":
                    self.emit("chain_len")
                elif kind == "peaks_w":
                    self.emit("peaks_w", buf="P")
                elif kind == "peaks_r":
                    self.emit("peaks_r", buf="P")
                elif kind == "store_global":
                    self.emit("store")
                elif kind == "sync":
                    self.emit("barrier")
            else:
                nm, m, targ = it[3], it[4], it[5]
                lam = self.scope.lookup(nm)
                # parse runtime args
                p0 = m.end() - 1
                p1 = match_pair(st, p0, "(", ")")
                arg_txt = st[p0 + 1:p1]
                args = []
                if arg_txt.strip():
                    for a in split_top(arg_txt, ","):
                        try: args.append(ev(a, env))
                        except Exception:
                            try: args.append(int(re.search(r"\d+", a).group(0)))
                            except Exception: args.append(a.strip())
                targs = [x.strip() for x in targ.split(",") if x.strip()] if targ else []
                self.call_lam(lam, targs, args, env)

    def call_lam(self, lam, targs, args, env):
        newenv = dict(env)
        for k, v in zip(lam.tparams, targs):
            if v in env: newenv[k] = env[v]
            else:
                try: newenv[k] = ev(v, env)
                except Exception: newenv[k] = v
        for k, v in zip(lam.params, args):
            newenv[k] = v
        oldscope = self.scope
        self.scope = Scope(oldscope)
        # synthetic events on entry
        nm = None
        for key, val in oldscope.d.items() if False else []:
            pass
        # identify by identity / body signature via stored name on lam
        name = getattr(lam, "name", "")
        if name == "stage_plane":
            q = newenv.get("q", 0); plane = newenv.get("plane", 0); z = newenv.get("z", 0)
            self.emit("panel_write", buf="W%s" % plane, q=q, z=z)
        elif name == "fetch_plane":
            q = newenv.get("q", 0); z = newenv.get("z", 0)
            self.emit("panel_fetch", q=q, z=z)
        elif name == "stage_activations":
            self.emit("act_write", buf="A")
        elif name in ("narrow_epilogue", "epilogue"):
            self.cur_epi_C = newenv.get("C", 0)
            newenv["tile_rows"] = env.get("chain_rows", {}).get(newenv.get("C", 0), 0)
        oldC = self.ctxC
        if "C" in newenv: self.ctxC = newenv["C"]
        try:
            self.exec_region(lam.body, 0, len(lam.body), newenv, stop_on_brace=True)
        finally:
            self.ctxC = oldC
            self.scope = oldscope

    # ------------------------------------------------------------ parser exec
    def find_stmt_end(self, text, i):
        d, n = 0, len(text)
        while i < n:
            c = text[i]
            if c == "(": d += 1
            elif c == ")": d -= 1
            elif c == "{": d += 1
            elif c == "}":
                if d == 0: return i
                d -= 1
            elif c == ";" and d == 0: return i + 1
            elif c in "\"'":
                q = c; i += 1
                while i < n and text[i] != q: i += 2 if text[i] == "\\" else 1
            i += 1
        return n

    def exec_stmt(self, text, i, env, stop_brace=True):
        n = len(text)
        while i < n and text[i].isspace(): i += 1
        if i >= n: return i, "normal"
        if text[i] == "}": return i, "normal"
        if text[i] == "{":
            close = match_pair(text, i, "{", "}")
            _, sig = self.exec_region(text, i + 1, close, env, True)
            return close + 1, sig
        if re.match(r"auto\s+\w+\s*=\s*\[", text[i:]):
            nm, lam, k = self.parse_lambda_at(text, i)
            lam.name = nm
            self.scope.d[nm] = lam
            return k, "normal"
        if re.match(r"if\b", text[i:]):
            m = re.match(r"if\s*(constexpr\s*)?\(", text[i:])
            p0 = i + m.end() - 1; p1 = match_pair(text, p0, "(", ")")
            cond = text[p0 + 1:p1]
            took = guard(cond, env)
            j = p1 + 1
            if took is not False:
                j, sig = self.exec_stmt(text, j, env, stop_brace)
                if sig in ("break", "continue", "return"): return j, sig
            else:
                j, _ = self.skip_stmt(text, j)
            k = j
            while k < n and text[k].isspace(): k += 1
            if text[k:k + 4] == "else" and not re.match(r"\w", text[k + 4:k + 5]):
                k += 4
                if took is True:
                    k, _ = self.skip_stmt(text, k)
                else:
                    k, sig = self.exec_stmt(text, k, env, stop_brace)
                    if sig in ("break", "continue", "return"): return k, sig
            return k, "normal"
        if re.match(r"for\b", text[i:]):
            m = re.match(r"for\s*\(", text[i:])
            p0 = i + m.end() - 1; p1 = match_pair(text, p0, "(", ")")
            parts = split_top(text[p0 + 1:p1], ";")
            if len(parts) != 3: raise ValueError("for header " + text[p0 + 1:p1])
            init, cond, incr = [p.strip() for p in parts]
            # init may declare multiple comma vars
            for dcl in split_top(init, ","):
                dcl = dcl.strip()
                mm = re.match(r"^(?:(?:unsigned|int|size_t|auto|const)\s+)*(\w+)\s*=\s*(.+)$", dcl)
                if mm:
                    try: env[mm.group(1)] = ev(mm.group(2), env)
                    except Exception: env.setdefault(mm.group(1), 0)
            bstart = p1 + 1
            kk = bstart
            while kk < len(text) and text[kk].isspace(): kk += 1
            if text[kk] == "{":
                body_end = match_pair(text, kk, "{", "}") + 1
            else:
                body_end = self.find_stmt_end(text, kk)
            is_k = bool(re.search(r"\bz\s*<\s*blocks\b", cond))
            saved_region = self.region
            if is_k: self.region = "k"
            iters = 0
            while True:
                self.iter += 1
                if self.iter > self.MaxIter: raise ValueError("runaway")
                g = guard(cond, env)
                if g is False: break
                _, sig = self.exec_stmt(text, p1 + 1, env, stop_brace)
                
                if sig == "break": break
                if sig == "return": self.region = saved_region; return body_end, "return"
                # increment
                if incr.startswith("++"): env[incr[2:]] = env.get(incr[2:], 0) + 1
                elif incr.endswith("++"): env[incr[:-2]] = env.get(incr[:-2], 0) + 1
                elif incr.startswith("--"): env[incr[2:]] = env.get(incr[2:], 0) - 1
                elif incr.endswith("--"): env[incr[:-2]] = env.get(incr[:-2], 0) - 1
                elif "+=" in incr:
                    v, e = [x.strip() for x in incr.split("+=", 1)]; env[v] = env.get(v, 0) + ev(e, env)
                elif "-=" in incr:
                    v, e = [x.strip() for x in incr.split("-=", 1)]; env[v] = env.get(v, 0) - ev(e, env)
                elif "=" in incr:
                    v, e = [x.strip() for x in incr.split("=", 1)]; env[v] = ev(e, env)
                else: raise ValueError("incr " + incr)
                iters += 1
            self.region = saved_region
            return body_end, "normal"
        # simple statement
        end = self.find_stmt_end(text, i)
        st = text[i:end]
        if st.strip().startswith("return"):
            return end, "return"
        if st.strip().startswith("break"):
            return end, "break"
        if st.strip().startswith("continue"):
            return end, "continue"
        self.do_simple_stmt(st, env)
        return end, "normal"

    def skip_stmt(self, text, i):
        n = len(text)
        while i < n and text[i].isspace(): i += 1
        if text[i] == "{": return match_pair(text, i, "{", "}") + 1, "normal"
        if re.match(r"(if|for)\b", text[i:]):
            # parse and skip using a throwaway env clone
            j, _ = self.exec_stmt(text, i, dict(self.env), True)
            return j, "normal"
        return self.find_stmt_end(text, i), "normal"

    def exec_region(self, text, i, end, env, stop_on_brace=True):
        while i < end:
            while i < end and text[i].isspace(): i += 1
            if i >= end: break
            if text[i] == "}":
                i += 1; break
            j, sig = self.exec_stmt(text, i, env, True)
            i = j
            if sig in ("return", "break", "continue"):
                # propagate to caller loop/if; region returns signal
                return i, sig
        return i, "normal"

    def run(self):
        self.display_name = "step"
        self.exec_region(self.v.body, 0, len(self.v.body), self.env, False)
        return self.events

    # ------------------------------------------------------------ analysis
    def hazards(self):
        # LDS regions: A, W{plane}, P(peaks). Barriers clear. next_w regs tracked.
        rd, wr, hz = {}, {}, []
        loaded = {}
        for ix, e in enumerate(self.events):
            k = e["kind"]
            if k == "barrier":
                rd.clear(); wr.clear(); continue
            if k == "panel_fetch":
                q, z = e["q"], e["z"]
                prev = loaded.get(q)
                if prev is not None:
                    pz, pused = prev
                    if not pused:
                        hz.append(("REG_OVERWRITE_UNUSED", "fetch_plane", q, pz, z, ix))
                    elif z <= pz:
                        hz.append(("REG_FETCH_ORDER", "fetch_plane", q, pz, z, ix))
                loaded[q] = (z, False)
            elif k == "panel_write":
                q, z = e["q"], e["z"]
                pv = loaded.get(q)
                if pv is None:
                    hz.append(("REG_MISSING_FETCH", "stage_plane", q, z, ix))
                elif pv[0] != z:
                    hz.append(("REG_WRONG_STEP", "stage_plane", q, pv[0], z, ix))
                else:
                    loaded[q] = (pv[0], True)
                b = e["buf"]
                if rd.get(b): hz.append(("LDS_WAR", "stage_plane", b, ix))
                if wr.get(b): hz.append(("LDS_WAW", "stage_plane", b, ix))
                wr[b] = {k}; rd.pop(b, None)
            elif k in ("act_write", "peaks_w"):
                b = e["buf"]
                if rd.get(b): hz.append(("LDS_WAR", k, b, ix))
                if wr.get(b) and not (k == "peaks_w" and wr.get(b) == {"peaks_w"}):
                    hz.append(("LDS_WAW", k, b, ix))
                wr[b] = wr.get(b, set()) | {k} if k == "peaks_w" else {k}
                rd.pop(b, None) if k == "act_write" else None
            elif k in ("read_a", "wmma", "peaks_r"):
                bs = [e.get("buf")] if e.get("buf") else ["A"]
                if k == "wmma": bs = [e["buf"], "A"]
                for b in bs:
                    if wr.get(b): hz.append(("LDS_RAW", k, b, ix))
                    rd[b] = rd.get(b, set()) | {k}
        return hz, loaded

    def counts(self):
        c = {}
        def inc(k, n=1): c[k] = c.get(k, 0) + n
        for e in self.events:
            k = e["kind"]
            if k == "fetch": inc("fetch_weight")
            elif k == "stage": inc("stage_weight")
            elif k == "unpack": inc("unpack_scale2")
            elif k == "act": inc("act_load")
            elif k == "ascale": inc("act_scale_load")
            elif k == "stage_a":
                inc("act_strip_write" if e["what"] == "strip" else "act_scale_write")
            elif k == "read_a": inc("act_read")
            elif k == "wmma":
                inc("wmma_call")
                inc("wmma_ops", 4 if e.get("is_cols") else 2)
            elif k == "jobs": inc("jobs_" + e["region"])
            elif k == "tile": inc("tile_read")
            elif k == "chain_len": inc("chain_len")
            elif k == "barrier": inc("barrier")
            elif k == "peaks_w": inc("peaks_write")
            elif k == "peaks_r": inc("peaks_read")
            elif k == "store": inc("global_store_site")
            elif k == "panel_write": inc("stage_plane_call")
            elif k == "panel_fetch": inc("fetch_plane_call")
            elif k == "act_write": inc("stage_act_call")
        # per-tile normalise by length for per-CTA chain; report CTA totals
        return c

def chain_rule_eval(v, cfg, length_override=None):
    if "grouped_chain" not in v.consts: return 1
    env = {"grouped_chain": int(ev(v.consts["grouped_chain"], {})),
           "Layout": cfg["Layout"], "Panel::padded": 0, "Panel::compact_bk128": 1,
           "Panel::compact_bk64": 2}
    try: return int(ev(v.chain_rule, env))
    except Exception: return 1

def expert_rows_py(m, experts):
    if 6 * m <= 16 * experts: return 16
    return 32 if 6 * m < 32 * experts else 64

def shape_matrix():
    out = []
    def add(label, First, Shared, Rows, Layout, m, k, hidden, experts, length=None, u2=False, tail=None):
        cfg = dict(First=First, Shared=Shared, Rows=Rows, Layout=Layout, m=m, k=k,
                   hidden=hidden, experts=experts, total=2, index=0)
        if tail is not None: cfg["tail_rows"] = tail
        if not Shared:
            assert expert_rows_py(m, experts) == Rows, (label, Rows, expert_rows_py(m, experts))
        else:
            assert Rows == 64 and Layout in (0, 1), label  # Shared launches bk64 never reachable
        if (not Shared) and (u2 or Layout == 0):
            pass
        out.append((label, cfg, length, u2))
    # reachable (m, experts) => Rows: m=16/24/129 with experts=6
    add("routed F r16 padded tailK", True, False, 16, 0, 16, 160, 96, 6, tail=5)
    add("routed F r32 padded split", True, False, 32, 0, 24, 5120, 4096, 6, tail=13)
    add("routed S r16 padded wide1", False, False, 16, 0, 16, 4096, 5120, 6, tail=5)
    add("routed S r32 padded wide2", False, False, 32, 0, 24, 160, 5120, 6, tail=13)
    add("routed F r64 padded phased", True, False, 64, 0, 129, 5120, 4096, 6, tail=37)
    add("routed F r64 padded phased tailK", True, False, 64, 0, 129, 160, 96, 6, tail=37)
    add("routed S r64 padded", False, False, 64, 0, 129, 4096, 5120, 6, tail=37)
    add("routed F r16 compact128 narrow", True, False, 16, 1, 16, 160, 96, 6, tail=5)
    add("routed F r32 compact128", True, False, 32, 1, 24, 5120, 4096, 6, tail=13)
    add("routed F r32 compact64", True, False, 32, 2, 24, 5120, 4096, 6, tail=13)
    add("routed S r16 compact64", False, False, 16, 2, 16, 4096, 5120, 6, tail=5)
    add("routed F r64 compact64 (guard)", True, False, 64, 2, 129, 160, 96, 6, tail=37)
    add("routed S r64 compact128", False, False, 64, 1, 129, 4096, 5120, 6, tail=37)
    add("routed F r64 padded u2", True, False, 64, 0, 129, 160, 96, 6, u2=True, tail=37)
    add("shared F r64 padded rowtail", True, True, 64, 0, 65, 160, 96, 6)
    add("shared F r64 padded full", True, True, 64, 0, 128, 5120, 4096, 6)
    add("shared S r64 padded rowtail", False, True, 64, 0, 65, 4096, 5120, 6)
    add("shared F r64 compact128", True, True, 64, 1, 65, 160, 96, 6)
    add("shared S r64 compact128", False, True, 64, 1, 65, 4096, 5120, 6)
    add("shared F r64 padded len1", True, True, 64, 0, 1, 160, 96, 6, length=1)
    return out

def rows_for(cfg, length):
    m = cfg["m"]
    if cfg["Shared"]:
        return [min(64, m - 64 * i) for i in range(length)]
    # routed representative tail tile of a chain; test full + tail variants
    base = cfg["Rows"]
    tail = min(base, max(1, cfg.get("tail_rows", base)))
    return [base for _ in range(max(0, length - 1))] + [tail]

def run_variant(name, path=None, raw=None, shapes=None):
    v = Variant(name, path=path, raw=raw)
    results = {}
    for label, cfg, force_len, u2 in (shapes or shape_matrix()):
        chain = chain_rule_eval(v, cfg)
        target = force_len if force_len is not None else (2 if cfg["Layout"] == 0 else 1)
        length = target if v.name != "stock" else target
        norm = 1 if v.name == "stock" else length
        rows = rows_for(cfg, length)
        for tail_tag, rr in (("full", [cfg["Rows"]] * length),
                             ("tail", rows)):
            r = Run(v, cfg, length, rr, None, u2=u2, chain=target)
            evs = r.run()
            hz, regstate = r.hazards()
            c = r.counts()
            key = label + (" /" + tail_tag if length > 1 else "")
            results[key] = {"chain": target, "rule_chain": chain, "length": length,
                            "norm": norm, "rows": rr, "u2": u2, "cfg": cfg,
                            "counts": c, "hazards": hz,
                            "reg_unused": [str(k) for k, val in regstate.items() if val is not None and not val[1]]}
    return results

def unhandled_trace(v): pass

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock"); ap.add_argument("--q05"); ap.add_argument("--q06")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    base = os.path.dirname(os.path.abspath(__file__))
    stock = a.stock or os.path.join(base, "base_linear.hip")
    q05 = a.q05 or os.path.join(base, "q05_linear.hip")
    q06 = a.q06 or os.path.join(base, "cand_linear.hip")
    allr = {}
    for nm, p, raw in [("stock", stock, None), ("q05", q05, None), ("q06", q06, None)]:
        allr[nm] = run_variant(nm, path=p)
    # mutants from q06 text
    q06txt = open(q06).read()
    muts = {}
    def mut(name, old, new):
        assert old in q06txt, name
        muts[name] = q06txt.replace(old, new, 1)
    mut("q06-no-retire-panel", "                if (z) sync_lds(); // retire the previous K step's panel reads\n", "")
    mut("q06-no-retire-act", "            if (C) sync_lds(); // retire the previous entry's activation reads\n", "")
    mut("q06-no-publish", "            stage_activations(next_x, next_scale);\n            sync_lds();\n", "            stage_activations(next_x, next_scale);\n")
    mut("q06-stage-every-entry", "            if constexpr (C == 0) {\n", "            {\n")
    mut("q06-fetch-before-stage", "                if (z) sync_lds(); // retire the previous K step's panel reads\n#pragma unroll\n                for (unsigned q = 0; q < projections; ++q) stage_plane(q, q, z);\n                if (z + depth < blocks) fetch_panel(z + depth);\n",
        "                if (z + depth < blocks) fetch_panel(z + depth);\n                if (z) sync_lds(); // retire the previous K step's panel reads\n#pragma unroll\n                for (unsigned q = 0; q < projections; ++q) stage_plane(q, q, z);\n")
    mut("q06-jobs-in-loop", "    auto load_activations = [&]<unsigned C>(unsigned z, Eight *next_x, float *next_scale) {\n#pragma unroll\n        for (unsigned b = 0; b < depth; ++b) {\n",
        "    auto load_activations = [&]<unsigned C>(unsigned z, Eight *next_x, float *next_scale) {\n        if constexpr (First && !Shared) if (row < chain[C].rows) src[C] = p.jobs[chain[C].begin + row] / 6;\n#pragma unroll\n        for (unsigned b = 0; b < depth; ++b) {\n")
    for nm, raw in muts.items():
        allr[nm] = run_variant(nm, raw=raw)

    out = {"variants": allr}
    print("== key work counts per CTA ==")
    cols = ["stage_plane_call", "stage_weight", "fetch_plane_call", "fetch_weight", "unpack_scale2",
            "act_load", "act_strip_write", "stage_act_call", "barrier", "wmma_call", "wmma_ops",
            "jobs_k", "jobs_pre", "jobs_epi", "tile_read", "chain_len"]
    print("%-44s %-6s %-3s %s" % ("case", "var", "len", " ".join("%8s" % c[:8] for c in cols)))
    keys = list(allr["stock"].keys())
    for k in keys:
        for nm in ("stock", "q05", "q06"):
            d = allr[nm][k]; c = d["counts"]; Ln = d["norm"]
            hz = len(d["hazards"])
            print("%-44s %-6s %d   %s%s" % (k[:44], nm, Ln,
                  " ".join("%8.1f" % (c.get(col, 0) / Ln) for col in cols),
                  "  HZ=%d" % hz if hz else ""))
    # mutant summary
    print("\n== mutants (deltas vs q06) ==")
    for nm in muts:
        diffs = 0; hz_total = 0; first = None
        for k in keys:
            a0 = allr["q06"][k]; m = allr[nm][k]
            if a0["counts"] != m["counts"] or len(a0["hazards"]) != len(m["hazards"]):
                diffs += 1
                if first is None:
                    first = (k, {x: (a0["counts"].get(x, 0), m["counts"].get(x, 0))
                                 for x in set(a0["counts"]) | set(m["counts"])
                                 if a0["counts"].get(x, 0) != m["counts"].get(x, 0)},
                             m["hazards"][:2])
            hz_total += len(m["hazards"])
        print("%-24s cases_changed=%2d/%2d hazards=%d first=%s" % (nm, diffs, len(keys), hz_total, first))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=str)
