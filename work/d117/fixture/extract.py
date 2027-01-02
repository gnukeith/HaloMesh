#!/usr/bin/env python3
"""Extract the actual Engram operand test bodies for the CPU fixture."""
import pathlib
import sys

START = "static void engram_operand_slot("
END = "static void test_spin_sync()"


def extract(path: pathlib.Path) -> str:
    text = path.read_text()
    start = text.index(START)
    end = text.index(END, start)
    return text[start:end].rstrip() + "\n"


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: extract.py <old_src> <new_src> <out.inc>", file=sys.stderr)
        return 2
    old_src, new_src, out = map(pathlib.Path, sys.argv[1:4])
    old_body = extract(old_src)
    new_body = extract(new_src)
    if "static void test_engram_operand_differential()" not in old_body:
        raise SystemExit("old test body not found")
    if "static void test_engram_operand_differential()" not in new_body:
        raise SystemExit("new test body not found")
    with out.open("w") as f:
        f.write("namespace old_body {\nusing namespace hmrt;\n")
        f.write(old_body)
        f.write("void run() { test_engram_operand_differential(); }\n}\n")
        f.write("namespace new_body {\nusing namespace hmrt;\n")
        f.write(new_body)
        f.write("void run() { test_engram_operand_differential(); }\n}\n")
    print(f"extracted old={len(old_body)} bytes new={len(new_body)} bytes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
