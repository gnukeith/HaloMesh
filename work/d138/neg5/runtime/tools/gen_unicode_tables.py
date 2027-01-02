#!/usr/bin/env python3
"""Emit UTF-8 code point range tables used by the DeepSeek pre-tokenizer."""
import sys
import unicodedata


def ranges(pred):
    out = []
    start = None
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            ok = False
        else:
            ok = pred(cp)
        if ok and start is None:
            start = cp
        elif not ok and start is not None:
            out.append((start, cp - 1))
            start = None
    if start is not None:
        out.append((start, 0x10FFFF))
    return out


def emit(name, rs, out):
    out.append(f"static const uint32_t k{name}[] = {{")
    line = []
    for lo, hi in rs:
        line.append(f"0x{lo:x},0x{hi:x},")
        if len(line) == 8:
            out.append("    " + "".join(line))
            line = []
    if line:
        out.append("    " + "".join(line))
    out.append("};")


def main():
    path = sys.argv[1]
    cats = {}
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            cats[cp] = "Cs"
        else:
            cats[cp] = unicodedata.category(chr(cp))
    groups = [
        ("L", ranges(lambda cp: cats[cp][0] == "L")),
        ("M", ranges(lambda cp: cats[cp][0] == "M")),
        ("N", ranges(lambda cp: cats[cp][0] == "N")),
        ("P", ranges(lambda cp: cats[cp][0] == "P")),
        ("S", ranges(lambda cp: cats[cp][0] == "S")),
        ("WS", ranges(lambda cp: cats[cp] != "Cs" and chr(cp).isspace())),
    ]
    out = ["/* Generated from Python unicodedata; do not edit. */"]
    for name, rs in groups:
        emit(name, rs, out)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
