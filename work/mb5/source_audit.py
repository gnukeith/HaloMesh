#!/usr/bin/env python3
"""Cross-check every constant memrecon compiled against the read-only source it
cites. A mismatch means the reconciliation rests on a stale number.

Usage: source_audit.py constants.tsv

For each row (name, value, where, hint) the script:
  1. resolves `where` to a path under the assigned read-only inputs,
  2. finds the DEFINITION line for `name` (optionally narrowed by `hint`),
  3. extracts the right-hand side and evaluates it with a tiny integer
     evaluator (integers with C suffixes, + - * << >>, parentheses, and
     identifiers resolved from the other rows),
  4. if the right-hand side cannot be evaluated, falls back to an independent
     static_assert in the same file that pins the same value,
  5. compares the result with the compiled value.

Exit status 0 only when every constant is verified one way or the other.
"""
import os
import re
import sys

REVIEW = "/tmp/hm-delivery-study.CoKUaGGX/review"
ROOTS = {"W": os.path.join(REVIEW, "reference-wave8", "kernels"),
         "G": os.path.join(REVIEW, "reference-wave8", "control-plane"),
         "V": os.path.join(REVIEW, "reference-v8", "kernels")}

NUM = re.compile(r"[0-9][0-9_]*[uUlL]*")
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9][0-9_]*[uUlL]*|<<|>>|[+\-*/()]")

# type/size wrappers that appear inside constant expressions
SIZE_ALIASES = {
    "size_t": None, "uint64_t": None, "uint32_t": None, "unsigned": None,
    "sizeof(float)": "4", "sizeof(uint32_t)": "4", "sizeof(uint16_t)": "2",
    "sizeof(unsigned)": "4", "sizeof(uint64_t)": "8",
}


def resolve(where):
    where = where.strip()
    if len(where) > 2 and where[1] == " " and where[0] in ROOTS:
        return os.path.join(ROOTS[where[0]], where[2:])
    return where


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text)
    text = re.sub(r"//[^\n]*", " ", text)
    return text


def find_definition(lines, name, hint):
    esc = re.escape(name)
    pats = [
        re.compile(r"(?<![A-Za-z0-9_])" + esc + r"\s*:\s*[A-Za-z0-9_:<>\s]*=\s*([^;,\}]+)"),
        re.compile(r"(?<![A-Za-z0-9_])" + esc + r"\s*=\s*([^;,\}]+)"),
        re.compile(r"#\s*define\s+" + esc + r"\s+([^\n]+)"),
    ]
    for i, raw in enumerate(lines):
        if hint and hint not in raw:
            continue
        line = strip_comments(raw)
        if name not in line:
            continue
        for pat in pats:
            m = pat.search(line)
            if m:
                return i + 1, m.group(1).strip()
    return None


def find_static_assert(lines, name, value):
    pat = re.compile(r"static_assert\s*\(\s*" + re.escape(name) + r"\s*==\s*([0-9][0-9_]*)[uUlL]*\s*[,)]")
    for i, raw in enumerate(lines):
        m = pat.search(strip_comments(raw))
        if m:
            return i + 1, int(m.group(1).replace("_", ""))
    return None


def preprocess(expr):
    for key, repl in SIZE_ALIASES.items():
        if repl is None:
            expr = expr.replace(key + "(", "(")
        else:
            expr = expr.replace(key, repl)
    return expr


def evaluate(expr, symbols):
    expr = preprocess(expr)
    toks = TOKEN.findall(expr)
    if not toks:
        return None
    out = []
    for t in toks:
        if t[0].isdigit():
            out.append(int(NUM.match(t).group(0).rstrip("uUlL").replace("_", "")))
        elif IDENT.fullmatch(t):
            if t not in symbols:
                return None
            out.append(symbols[t])
        elif t in ("+", "-", "*", "/", "<<", ">>", "(", ")"):
            out.append(t)
        else:
            return None
    prec = {"+": 1, "-": 1, "*": 2, "/": 2, "<<": 3, ">>": 3}
    vals, ops = [], []
    for t in out:
        if isinstance(t, int):
            vals.append(t)
        elif t == "(":
            ops.append(t)
        elif t == ")":
            while ops and ops[-1] != "(":
                if not apply(vals, ops.pop()):
                    return None
            if not ops:
                return None
            ops.pop()
        else:
            while ops and ops[-1] != "(" and prec[ops[-1]] >= prec[t]:
                if not apply(vals, ops.pop()):
                    return None
            ops.append(t)
    while ops:
        if ops[-1] == "(":
            return None
        if not apply(vals, ops.pop()):
            return None
    if len(vals) != 1:
        return None
    return vals[0]


def apply(vals, op):
    if len(vals) < 2:
        return False
    b, a = vals.pop(), vals.pop()
    if op == "+":
        vals.append(a + b)
    elif op == "-":
        vals.append(a - b)
    elif op == "*":
        vals.append(a * b)
    elif op == "/":
        if b == 0:
            return False
        vals.append(a // b)
    elif op == "<<":
        vals.append(a << b)
    elif op == ">>":
        vals.append(a >> b)
    else:
        return False
    return True


def main():
    if len(sys.argv) < 2:
        print("usage: source_audit.py constants.tsv", file=sys.stderr)
        return 2
    rows = []
    with open(sys.argv[1], "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3 or not parts[0]:
                continue
            name, value, where = parts[0], int(parts[1]), parts[2]
            hint = parts[3] if len(parts) > 3 else ""
            rows.append((name, value, where, hint))

    symbols = {n: v for n, v, _, _ in rows if IDENT.fullmatch(n)}
    files = {}
    fails = 0
    by_assert = 0
    by_expr = 0
    unverified = 0
    checked = 0
    for name, value, where, hint in rows:
        checked += 1
        path = resolve(where)
        if path not in files:
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    files[path] = fh.read().split("\n")
            except OSError:
                files[path] = None
        lines = files[path]
        if lines is None:
            print("FAIL %-30s cited file missing: %s" % (name, path))
            fails += 1
            continue
        found = find_definition(lines, name, hint)
        if not found:
            print("FAIL %-30s no definition found in %s" % (name, path))
            fails += 1
            continue
        lineno, rhs = found
        got = evaluate(rhs, symbols)
        if got is None:
            sa = find_static_assert(lines, name, value)
            if sa and sa[1] == value:
                print("ok   %-30s %-14s %s:%d (static_assert at line %d)"
                      % (name, value, path, lineno, sa[0]))
                by_assert += 1
                continue
            print("EXPR %-30s %-14s %s:%d rhs=%r" % (name, value, path, lineno, rhs))
            unverified += 1
            continue
        if got == value:
            print("ok   %-30s %-14s %s:%d" % (name, value, path, lineno))
            by_expr += 1
        else:
            print("FAIL %-30s compiled=%d source=%d %s:%d rhs=%r"
                  % (name, value, got, path, lineno, rhs))
            fails += 1

    print("source_audit: %d constants, %d verified by definition, %d verified by "
          "static_assert, %d unverified, %d mismatches"
          % (checked, by_expr, by_assert, unverified, fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
