#!/usr/bin/env python3
"""Extract dspine2_allgather_topk verbatim so its patched signature can be
compile-checked (with -Wall -Wextra -Werror) without a HIP toolchain.

usage: extract_allgather.py <patched dspine2.cpp> <out.inc>
"""
import sys


def main():
    if len(sys.argv) != 3:
        sys.stderr.write("usage: extract_allgather.py <dspine2.cpp> <out.inc>\n")
        sys.exit(2)
    lines = open(sys.argv[1], "r", encoding="utf-8").read().split("\n")
    starts = [i for i, ln in enumerate(lines)
              if ln.startswith("hm_engine_status_t dspine2_allgather_topk(")]
    if len(starts) != 1:
        sys.stderr.write("expected exactly 1 allgather definition, found %d\n" % len(starts))
        sys.exit(2)
    i = starts[0]
    j = i
    while lines[j] != "}":
        j += 1
    open(sys.argv[2], "w", encoding="utf-8").write("\n".join(lines[i:j + 1]) + "\n")
    sys.stderr.write("extract_allgather.py: %d lines\n" % (j - i + 1))


main()
