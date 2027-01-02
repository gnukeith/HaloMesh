#!/usr/bin/env python3
"""Source-bound CPU check for the A85 shared row0-only index API.

The coverage block is extracted verbatim from the delivered tests/test_v16.cpp
and run against a CPU backend whose host-side validation, dispatch and row
policy are taken from the pinned kernel source. The same block must pass on the
pinned source and fail on a wrong-row, fallback, rejected or no-op entry.
"""
import os
import re
import shutil
import subprocess
import sys

PINNED = sys.argv[1] if len(sys.argv) > 1 else \
    "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/a85/candidate"
HERE = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(HERE)
BUILD = os.path.join(HERE, "build")
SRC = os.path.join(BUILD, "src")
TEST = os.path.join(LANE, "candidate", "tests", "test_v16.cpp")
MODEL = os.path.join(HERE, "model_backend.inc")

BEGIN = "// >>> shared index coverage"
END = "// <<< shared index coverage"


def strip_code(text):
    """Return text with comments and literals blanked out, same length."""
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
        elif c == "/" and i + 1 < n and text[i + 1] == "*":
            while i < n and not (text[i] == "*" and i + 1 < n and text[i + 1] == "/"):
                if text[i] != "\n":
                    out[i] = " "
                i += 1
            for j in range(i, min(i + 2, n)):
                out[j] = " "
            i += 2
        elif c in "\"'":
            quote = c
            out[i] = " "
            i += 1
            while i < n and text[i] != quote:
                if text[i] == "\\":
                    out[i] = " "
                    i += 1
                if i < n and text[i] != "\n":
                    out[i] = " "
                i += 1
            if i < n:
                out[i] = " "
            i += 1
        else:
            i += 1
    return "".join(out)


def match_delim(masked, start, open_ch, close_ch):
    depth = 0
    for i in range(start, len(masked)):
        if masked[i] == open_ch:
            depth += 1
        elif masked[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    raise SystemExit("unbalanced %s%s from %d" % (open_ch, close_ch, start))


def extract_function(text, signature, with_template=False):
    masked = strip_code(text)
    at = masked.find(signature)
    if at < 0:
        raise SystemExit("source shape changed: %r not found" % signature)
    start = at
    if with_template:
        head = text.rfind("template", 0, at)
        if head < 0 or text.count("\n", head, at) > 2:
            raise SystemExit("source shape changed: no template line before %r" % signature)
        start = head
    brace = masked.find("{", at)
    end = match_delim(masked, brace, "{", "}")
    return text[start:end + 1]


def mutate_in(text, signature, old, new):
    body = extract_function(text, signature)
    if old not in body:
        raise SystemExit("mutation target %r not inside %s" % (old, signature))
    at = text.index(body)
    return text[:at] + body.replace(old, new) + text[at + len(body):]


def split_args(arg_text):
    masked = strip_code(arg_text)
    parts, depth, last = [], 0, 0
    for i, c in enumerate(masked):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(arg_text[last:i].strip())
            last = i + 1
    parts.append(arg_text[last:].strip())
    return parts


def locate_row_expressions(text):
    """Every locate(p.pages, <row>, ...) argument with its enclosing kernel."""
    masked = strip_code(text)
    anchors = []
    for name in ("void index_iu8(", "void index_tile_legacy(", "void index_tile16_v2("):
        at = masked.find(name)
        if at < 0:
            raise SystemExit("source shape changed: %r not found" % name)
        anchors.append((at, name.split("(")[0].split()[-1]))
    anchors.sort()
    found = {}
    for m in re.finditer(r"locate\(p\.pages,", masked):
        open_at = masked.index("(", m.start() + len("locate"))
        close_at = match_delim(masked, open_at, "(", ")")
        args = split_args(text[open_at + 1:close_at])
        owner = None
        for at, name in anchors:
            if at <= m.start():
                owner = name
        if owner is None:
            raise SystemExit("locate() outside a known kernel")
        found.setdefault(owner, []).append(args[1])
    for owner, exprs in found.items():
        if len(exprs) != 1:
            raise SystemExit("expected one locate() row argument in %s, saw %d" % (owner, len(exprs)))
    return {k: v[0] for k, v in found.items()}


def rewrite_launches(text):
    masked = strip_code(text)
    out, pos = [], 0
    while True:
        at = masked.find("<<<", pos)
        if at < 0:
            out.append(text[pos:])
            break
        boundary = max(text.rfind(";", 0, at), text.rfind("{", 0, at), text.rfind("}", 0, at))
        callee = text[boundary + 1:at].strip()
        close = masked.find(">>>", at)
        if close < 0:
            raise SystemExit("unterminated launch configuration")
        cfg = text[at + 3:close].strip()
        open_at = masked.index("(", close + 3)
        args_end = match_delim(masked, open_at, "(", ")")
        args = text[open_at + 1:args_end]
        out.append(text[pos:boundary + 1])
        out.append("%s::launch(%s, %s)" % (callee, cfg, args))
        pos = args_end + 1
    return "".join(out)


def common_helpers(text):
    wanted = ["inline bool aligned(", "inline bool overlaps(", "inline bool valid(",
              "inline hipStream_t stream(", "inline hm_status_t launched()"]
    body = []
    for signature in wanted:
        masked = strip_code(text)
        at = masked.find(signature)
        if at < 0:
            raise SystemExit("common.hpp shape changed: %r not found" % signature)
        brace = masked.find("{", at)
        end = match_delim(masked, brace, "{", "}")
        body.append(text[at:end + 1])
    return "\n".join(body)


def section_of_test(path):
    text = open(path).read()
    begin = text.find(BEGIN)
    end = text.find(END)
    if begin < 0 or end < 0:
        raise SystemExit("coverage markers not found in %s" % path)
    return text[begin:end + len(END)]


SHIMS = """
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};

struct C11Launch {
    unsigned tiles = 0, rows = 0, waves = 0;
    bool legacy = false, compact = false, emit = false, shared = false, maxima = false;
    dim3 grid;
};
C11Launch c11_launch;

struct index_iu8 {
    template <class... A>
    static void launch(dim3 grid, unsigned, unsigned, hipStream_t, A...) {
        c11_launch.legacy = true;
        c11_launch.grid = grid;
    }
};

template <unsigned Rows, bool Compact, bool Emit, unsigned MinWaves, bool Shared = false>
struct index_tile {
    template <class... A>
    static void launch(dim3 grid, unsigned, unsigned, hipStream_t, A... a) {
        c11_launch.tiles++;
        c11_launch.rows = Rows;
        c11_launch.compact = Compact;
        c11_launch.emit = Emit;
        c11_launch.waves = MinWaves;
        c11_launch.shared = Shared;
        c11_launch.grid = grid;
        c11_launch.maxima = sizeof...(a) > 1;
    }
};
"""


def policy_inc(index_text, strict=True):
    rows = locate_row_expressions(index_text)
    for owner in ("index_tile_legacy", "index_tile16_v2", "index_iu8"):
        if owner not in rows:
            raise SystemExit("source shape changed: no locate() in %s" % owner)
    if strict and "index_tile<Rows, false, true, MinWaves, Shared>" not in index_text:
        raise SystemExit("source shape changed: the maxima dispatch no longer forwards Shared")
    query_tile = extract_function(index_text, "unsigned query_tile(")
    launch = extract_function(index_text, "hm_status_t launch_index(", with_template=True)
    entries = []
    for signature in ("hm_status_t hm_index_iu8(hm_context c, hm_index p)",
                      "hm_status_t hm_index_iu8_with_maxima(",
                      "hm_status_t hm_index_iu8_shared_with_maxima("):
        entries.append(extract_function(index_text, signature))
    if strict and "launch_index<true>" not in entries[2]:
        raise SystemExit("source shape changed: the shared entry no longer asks for Shared")
    host = "\n\n".join([query_tile, launch])
    host = rewrite_launches(host)
    entry_text = rewrite_launches("\n\n".join(entries))
    helpers = common_helpers(open(os.path.join(PINNED, "hip", "common.hpp")).read())
    row_fns = []
    for owner, expr in sorted(rows.items()):
        short = {"index_tile_legacy": "legacy", "index_tile16_v2": "v2",
                 "index_iu8": "single"}[owner]
        row_fns.append(
            "static unsigned c11_row_index_%s(bool Shared, unsigned row) {\n"
            "    unsigned r = row;\n"
            "    (void)Shared; (void)row; (void)r;\n"
            "    return %s;\n}\n" % (short, expr))
    return (SHIMS + "\nnamespace hm {\n" + helpers + "\n} // namespace hm\n\n"
            "namespace {\nusing namespace hm;\n\n" + host + "\n} // namespace\n\n"
            "namespace c11_entry {\n" + entry_text + "\n} // namespace c11_entry\n\n"
            + "\n".join(row_fns))


PRELUDE = """// Generated by work/c11/check/run_check.py - do not edit.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "halomesh_kernels.h"
#include "../hip/pages.hpp"
#include "../hip/selection.hpp"
#include "oracle.hpp"
#include "bench_check.hpp"

typedef void *hipStream_t;
enum hipError_t { hipSuccess = 0 };
inline hipError_t hipGetLastError() { return hipSuccess; }

#include "generated_policy.inc"

"""


def build(variant, index_text, section, model):
    tests_dir = os.path.join(SRC, "tests")
    os.makedirs(tests_dir, exist_ok=True)
    policy = policy_inc(index_text, strict=(variant == "pinned"))
    open(os.path.join(tests_dir, "generated_policy.inc"), "w").write(policy)
    main = PRELUDE + section + "\n" + model + \
        '\nint main() {\n    shared_index::coverage();\n    std::puts("{\\"correct\\": true}");\n}\n'
    open(os.path.join(tests_dir, "c11_model.cpp"), "w").write(main)
    binary = os.path.join(BUILD, "c11_model_" + variant)
    compile_cmd = ["bash", "-c",
                   "ulimit -f 16384; ulimit -v 786432; exec taskset -c 13 g++ -std=c++20 -O2 "
                   "-Wall -Wextra -ffp-contract=off -I %s %s -o %s"
                   % (os.path.join(SRC, "include"), os.path.join(tests_dir, "c11_model.cpp"),
                      binary)]
    done = subprocess.run(compile_cmd, capture_output=True, text=True)
    if done.returncode != 0:
        return ("BUILD-FAIL", done.stderr.strip().splitlines()[:14])
    run_cmd = ["bash", "-c", "ulimit -f 16384; ulimit -v 786432; exec taskset -c 13 " + binary]
    done = subprocess.run(run_cmd, capture_output=True, text=True)
    message = [line for line in done.stderr.splitlines() if line.strip()]
    return ("PASS" if done.returncode == 0 else "FAIL", message[:3])


MUTATIONS = [
    ("pinned", lambda t: t),
    ("wrong_row", lambda t: t.replace("Shared ? 0u : row", "row")),
    ("wrong_row_legacy", lambda t: mutate_in(t, "void index_tile_legacy(",
                                            "Shared ? 0u : row", "row")),
    ("wrong_row_v2", lambda t: mutate_in(t, "void index_tile16_v2(",
                                         "Shared ? 0u : row", "row")),
    ("fallback_per_row", lambda t: t.replace(
        "return launch_index<true>(c, p, maxima, query_tile(p.m, false), true);",
        "return launch_index(c, p, maxima, query_tile(p.m, false), true);")),
    ("disabled_reject", lambda t: re.sub(
        r"hm_status_t hm_index_iu8_shared_with_maxima\(hm_context c, hm_index p, uint32_t \*maxima\) \{.*?\n\}",
        "hm_status_t hm_index_iu8_shared_with_maxima(hm_context c, hm_index p, uint32_t *maxima) {\n"
        "    (void)c; (void)p; (void)maxima;\n    return HM_INVALID_ARGUMENT;\n}",
        t, flags=re.S)),
    ("disabled_noop", lambda t: re.sub(
        r"hm_status_t hm_index_iu8_shared_with_maxima\(hm_context c, hm_index p, uint32_t \*maxima\) \{.*?\n\}",
        "hm_status_t hm_index_iu8_shared_with_maxima(hm_context c, hm_index p, uint32_t *maxima) {\n"
        "    (void)c; (void)p; (void)maxima;\n    return HM_OK;\n}",
        t, flags=re.S)),
    ("wrapper_weakened", lambda t: t.replace(
        "if (p.keys || p.candidates || p.candidate_ids || !aligned(maxima, 4)) return HM_INVALID_ARGUMENT;",
        "if (p.candidates || p.candidate_ids || !aligned(maxima, 4)) return HM_INVALID_ARGUMENT;")),
]


def prepare_tree():
    """Link the pinned headers the generated model compiles against."""
    tests_dir = os.path.join(SRC, "tests")
    os.makedirs(tests_dir, exist_ok=True)
    for name in os.listdir(os.path.join(PINNED, "tests")):
        if name == "test_v16.cpp":
            continue
        link = os.path.join(tests_dir, name)
        if not os.path.lexists(link):
            os.symlink(os.path.join(PINNED, "tests", name), link)
    for name in ("hip", "include"):
        link = os.path.join(SRC, name)
        if not os.path.lexists(link):
            os.symlink(os.path.join(PINNED, name), link)


def main():
    prepare_tree()
    index_path = os.path.join(PINNED, "hip", "index.hip")
    original = open(index_path).read()
    section = section_of_test(TEST)
    model = open(MODEL).read()
    lines = ["variant,result,first message"]
    for name, mutate in MUTATIONS:
        text = mutate(original)
        if name != "pinned" and text == original:
            raise SystemExit("mutation %s did not change the source" % name)
        result, message = build(name, text, section, model)
        lines.append("%s,%s,%s" % (name, result, " | ".join(message).replace(",", ";")))
        print("%-18s %-10s %s" % (name, result, " | ".join(message)[:1500]), flush=True)
    out = os.path.join(HERE, "results.txt")
    open(out, "w").write("\n".join(lines) + "\n")
    print("wrote", out)


main()
