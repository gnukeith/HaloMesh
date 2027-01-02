#!/usr/bin/env python3
"""Copy named top-level definitions out of a source file, verbatim.

The host harness compiles the production kernel bodies instead of a
re-implementation, so a mapping bug cannot hide behind a rewritten copy.
"""
import sys


def extract(text, name):
    key = " " + name + "("
    at = text.find("\n" + key)
    if at < 0:
        at = text.find(key)
        if at < 0:
            raise SystemExit("missing definition: " + name)
        at += 1
    start = text.rfind("\n", 0, at) + 1
    # Walk back over any leading qualifiers on the same declaration line.
    while start > 0 and text[start - 1] != "\n":
        start -= 1
    depth = 0
    seen = False
    i = at
    while i < len(text):
        c = text[i]
        if c == "{":
            depth += 1
            seen = True
        elif c == "}":
            depth -= 1
            if seen and depth == 0:
                end = i + 1
                while end < len(text) and text[end] == "\n":
                    end += 1
                return text[start:end]
        i += 1
    raise SystemExit("unterminated definition: " + name)


def main():
    src, out = sys.argv[1], sys.argv[2]
    names = sys.argv[3:]
    text = open(src, encoding="utf-8").read()
    with open(out, "w", encoding="utf-8") as f:
        f.write("// Generated from " + src + ". Do not edit.\n")
        for n in names:
            f.write(extract(text, n))
            f.write("\n")


if __name__ == "__main__":
    main()
