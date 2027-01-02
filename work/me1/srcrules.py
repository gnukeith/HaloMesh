"""Source-backed rule extraction for the ME1 checkpoint coverage test.

Read-only.  Nothing here executes upstream code: sources are parsed as text and
every extracted rule carries a file:line citation so a reviewer can check it.
"""
from __future__ import annotations

import os
import re


class Source:
    """A read-only source file with line-addressable text."""

    def __init__(self, path: str):
        self.path = path
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            self.text = fh.read()
        self.lines = self.text.split("\n")

    def cite(self, needle: str, limit: int = 4) -> list:
        out = []
        for i, ln in enumerate(self.lines):
            if needle in ln:
                out.append("%s:%d" % (self.path, i + 1))
                if len(out) >= limit:
                    break
        return out

    def first_line(self, needle: str):
        for i, ln in enumerate(self.lines):
            if needle in ln:
                return i
        return None

    def region(self, start_needle: str, end_needle: str, start_from: int = 0):
        """Return (start_index, end_index) line indices, end exclusive."""
        s = None
        for i in range(start_from, len(self.lines)):
            if start_needle in self.lines[i]:
                s = i
                break
        if s is None:
            raise KeyError("start needle not found: %r in %s" % (start_needle, self.path))
        e = None
        for i in range(s + 1, len(self.lines)):
            if end_needle in self.lines[i]:
                e = i
                break
        if e is None:
            raise KeyError("end needle not found: %r in %s" % (end_needle, self.path))
        return s, e + 1

    def literals(self, pattern: str, lo: int = 0, hi=None):
        """Return [(lineno, literal)] for a regex with one capture group."""
        hi = len(self.lines) if hi is None else hi
        out = []
        for i in range(lo, min(hi, len(self.lines))):
            for m in re.finditer(pattern, self.lines[i]):
                out.append((i + 1, m.group(1)))
        return out

    def const_int(self, name: str):
        """Return (value, lineno) for a C++ constexpr int/uint32_t constant."""
        pat = re.compile(r"\bconstexpr\s+(?:int|unsigned|uint32_t|size_t|uint64_t)\s+"
                         + re.escape(name) + r"\s*=\s*([0-9]+)u?\s*;")
        for i, ln in enumerate(self.lines):
            m = pat.search(ln)
            if m:
                return int(m.group(1)), i + 1
        return None, None

    def const_array(self, name: str):
        """Return (values, lineno) for a one-line constexpr array initialiser."""
        pat = re.compile(r"\bconstexpr\s+[A-Za-z_0-9:<>\s]*?" + re.escape(name)
                         + r"\s*(?:\[[^\]]*\])?\s*=\s*\{([^}]*)\}")
        for i, ln in enumerate(self.lines):
            m = pat.search(ln)
            if m:
                vals = [int(x) for x in re.findall(r"([0-9]+)u?", m.group(1))]
                return vals, i + 1
        return None, None

    def define_int(self, name: str):
        pat = re.compile(r"^\s*#define\s+" + re.escape(name) + r"\s+([0-9]+)u?\b")
        for i, ln in enumerate(self.lines):
            m = pat.search(ln)
            if m:
                return int(m.group(1)), i + 1
        return None, None


def cstr(s: str) -> str:
    return s


def rel(p: str, root: str) -> str:
    try:
        return os.path.relpath(p, root)
    except ValueError:
        return p
