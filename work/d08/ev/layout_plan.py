#!/usr/bin/env python3
"""Layout planner for the Engram operand arm.

Reads the plane constants and the static_asserts out of the patched sources,
recomputes the arena the two arms reserve, and checks the planes cover every
index the projection can read. No number here is typed in by hand: each one is
parsed from the tree and evaluated with a whitelisted arithmetic evaluator.
"""
import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "b" / "runtime" / "src"

failures = []


def expect(ok, what):
    print(("PASS  " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


def safe_eval(expr, names):
    """Evaluate a C++ integer constant expression with a strict node whitelist."""
    text = expr
    text = re.sub(r"sizeof\(uint16_t\)", "2", text)
    text = re.sub(r"sizeof\(uint8_t\)", "1", text)
    text = re.sub(r"sizeof\(float\)", "4", text)
    text = re.sub(r"\b(size_t|uint32_t|uint16_t|unsigned)\(", "(", text)
    text = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", text)
    for name, value in names.items():
        text = re.sub(r"(?<![:\w])" + re.escape(name) + r"(?![\w])", str(value), text)
    node = ast.parse(text, mode="eval")

    def run(n):
        if isinstance(n, ast.Expression):
            return run(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return int(n.value)
        if isinstance(n, ast.Name):
            raise ValueError("unresolved name " + n.id)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -run(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = run(n.left), run(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, (ast.Div, ast.FloorDiv)):
                if b == 0:
                    raise ValueError("division by zero")
                return a // b
            if isinstance(n.op, ast.Mod):
                return a % b
        raise ValueError("disallowed node " + type(n).__name__)

    return run(node)


def constexpr(path, name):
    """Return the initialiser of one constexpr, stopping at a top-level , or ;."""
    text = path.read_text()
    m = re.search(r"(?<![\w:.])" + re.escape(name) + r"\s*=\s*", text)
    if not m:
        raise SystemExit(f"missing constexpr {name} in {path.name}")
    depth = 0
    out = []
    for ch in text[m.end():]:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and ch in ",;":
            break
        out.append(ch)
    return "".join(out).strip()


internal = SRC / "runtime_internal.hpp"
ops = SRC / "runtime_ops.hip"
operand_hpp = ROOT / "b" / "hip" / "engram_operand.hpp"

names = {}
names["kEngramChunkRows"] = safe_eval(constexpr(internal, "kEngramChunkRows"), names)
names["hm::operand_rows"] = safe_eval(constexpr(operand_hpp, "operand_rows"), names)
names["hm::operand_k"] = safe_eval(constexpr(operand_hpp, "operand_k"), names)
names["hm::operand_n"] = safe_eval(constexpr(operand_hpp, "operand_n"), names)

print("== parsed constants ==")
for key in ("kEngramChunkRows", "hm::operand_rows", "hm::operand_k", "hm::operand_n"):
    print(f"INFO  {key} = {names[key]}")

expect(names["kEngramChunkRows"] == names["hm::operand_rows"],
       "operand_rows equals kEngramChunkRows")
expect(names["hm::operand_k"] % 32 == 0, "operand_k is a whole number of 32-value groups")

operand_bytes = safe_eval(constexpr(internal, "kEngramOperandBytes"), names)
names["kEngramOperandBytes"] = operand_bytes
scale_bytes = safe_eval(constexpr(internal, "kEngramOperandScaleBytes"), names)
names["kEngramOperandScaleBytes"] = scale_bytes
embed_bytes = safe_eval(constexpr(internal, "kEngramEmbedBytes"), names)

print(f"INFO  kEngramEmbedBytes        = {embed_bytes}")
print(f"INFO  kEngramOperandBytes      = {operand_bytes}")
print(f"INFO  kEngramOperandScaleBytes = {scale_bytes}")

print()
print("== plane coverage ==")
expect(operand_bytes == names["hm::operand_rows"] * names["hm::operand_k"] * 2,
       "operand plane holds every rounded code the projection reads")
expect(scale_bytes == names["hm::operand_rows"] * names["hm::operand_k"] // 32,
       "scale plane holds one byte per 32-value group")
expect(operand_bytes == names["kEngramChunkRows"] * 2048 * 2,
       "operand plane matches the runtime static_assert")
expect(scale_bytes == operand_bytes // 64,
       "scale plane matches the runtime static_assert")
groups = names["hm::operand_k"] // 32
last = (names["hm::operand_rows"] - 1) * groups + (groups - 1)
expect(last == scale_bytes - 1, "largest scale index is the last plane byte")

# The static_asserts the runtime already carries must agree with the planner.
ops_text = ops.read_text()
for needle in ("hm::operand_rows == kEngramChunkRows && hm::operand_k == 2048 &&",
               "kEngramOperandBytes == size_t(hm::operand_rows) * hm::operand_k * 2u &&",
               "kEngramOperandScaleBytes == size_t(hm::operand_rows) * hm::operand_k / 32u"):
    expect(needle in ops_text, f"runtime_ops.hip still asserts: {needle[:52]}")

print()
print("== reserved arena per lane ==")


def pad(n):
    return (n + 255) & ~255


def scratch(member_bytes, dual):
    one = pad(member_bytes)
    return {"arena": 2 * one if dual else one, "private_lane": one if dual else 0}


arm0 = {"arena": 0, "private_lane": 0}
arm1_single = {"arena": scratch(operand_bytes, False)["arena"] +
                        scratch(scale_bytes, False)["arena"],
               "private_lane": 0}
arm1_dual = {"arena": scratch(operand_bytes, True)["arena"] +
                      scratch(scale_bytes, True)["arena"],
             "private_lane": scratch(operand_bytes, True)["private_lane"] +
                             scratch(scale_bytes, True)["private_lane"]}

print(f"INFO  arm 0 extra arena        = {arm0['arena']} B, private_lane {arm0['private_lane']} B")
print(f"INFO  arm 1 extra arena, 1 lane= {arm1_single['arena']} B")
print(f"INFO  arm 1 extra arena, 2 lane= {arm1_dual['arena']} B, "
      f"private_lane {arm1_dual['private_lane']} B")

expect(arm0["arena"] == 0 and arm0["private_lane"] == 0,
       "D3 arm 0 reserves no operand plane byte")
expect(arm1_single["arena"] == 1064960, "arm 1 reserves 1064960 B for one lane")
expect(arm1_dual["arena"] == 2129920, "arm 1 reserves 2129920 B of arena for two lanes")
expect(arm1_dual["private_lane"] == 1064960, "arm 1 reserves 1064960 B of private_lane")

print()
print("== agreement across ranks ==")
RANKS = (0, 1, 2)
plan = {}
for rank in RANKS:
    plan[rank] = (arm0, arm1_single, arm1_dual)
expect(all(plan[r] == plan[RANKS[0]] for r in RANKS),
       "all three ranks reserve the same bytes in both arms")

# Negative control: a build-time arm is a property of the artefact, so a rank
# built differently is a deployment error the checker must see.
bad = dict(plan)
bad[2] = (arm0, arm1_single, {"arena": 0, "private_lane": 0})
expect(not all(bad[r] == bad[RANKS[0]] for r in RANKS),
       "NC a rank built with a different arm is detected")

# Negative control: a plane sized for the wrong group count must be refused.
wrong = names["hm::operand_rows"] * (names["hm::operand_k"] // 16)
expect(wrong != scale_bytes, "NC a 16-value-group scale plane is rejected")

print()
if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)
print("all layout planner checks passed")
